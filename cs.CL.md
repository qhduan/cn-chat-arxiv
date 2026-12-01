# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [When and Why Muon Wins: A Complexity-Theoretic Separation from SGD](https://arxiv.org/abs/2611.41906) | 本文证明了 Muon 的优势来源于优化框架与神经网络参数矩阵结构的对齐：在算子范数光滑性与核范数驻点性框架下，Muon 能达到不含维度因子的最优复杂度，从而与 SGD 形成严格的复杂性理论分离。 |
| [^2] | [QFrBLiMa: a Quebec French Benchmark of Regional Linguistic Markers](https://arxiv.org/abs/2611.41884) | 该论文提出了QFrBLiMa，一个基于1,205个句子对、涵盖241个语言标记的对比基准，用于评估大语言模型和BERT系列编码器识别魁北克法语与法国本土法语区域语言差异的能力，其中Gemini与CamemBERT分别在两类方法中表现最佳。 |
| [^3] | [Seen Is Set in Stone: Do LLM Agents Know When Not to Look?](https://arxiv.org/abs/2611.41883) | 本文构建了一个带时间回溯机制的测试平台，揭示主流LLM智能体常常忽视“读取记录会锁定其需要改变的事实”这一观察陷阱而失败，并证明规则中的一句提醒或在每条记录上附加标注即可大幅消除此类陷阱读取。 |
| [^4] | [Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context](https://arxiv.org/abs/2611.41874) | Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。 |
| [^5] | [Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer](https://arxiv.org/abs/2611.41870) | 仅需600句无标注文本的正交旋转，在一个大语言模型上训练的线性探针即可低成本迁移到其他模型（保留95%-99%性能），其中零超参数的均值偏移探针迁移效果最佳，但更好的模型对齐并不意味着更好的探针迁移。 |
| [^6] | [Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2611.41862) | 提出Sampler Replay算法，通过在训练器前向传播中重放采样器的隐藏状态、logits和路由决策来更好地近似采样器的真实梯度，从而解决RLVR中的训练-推理失配问题，核心思想是应训练采样器而非训练器。 |
| [^7] | [NoLBERT Calls It: What Managers Will Say, and When the Market Knows It](https://arxiv.org/abs/2611.41813) | 论文提出的 NoLBERT 语言模型仅凭历史文本即可预测公司高管在财报电话会议中会提及哪些词汇，且比市场提前一周掌握相关信息，利用模型与 Kalshi 合约价格的分歧进行交易可实现盈利。 |
| [^8] | [Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions?](https://arxiv.org/abs/2611.41807) | 本文通过包含11个部分的诊断性消融研究对10亿参数模型进行评估，发现基于文本的小语言模型并不具备内在的基本方位推理能力，其空间推理严重依赖于离散的句法模式。 |
| [^9] | [Nothing Is Harder Than Nothing, Until You Write It Down: Absence Conventions in Stateful Tool Use](https://arxiv.org/abs/2611.41768) | 该论文提出 LeaveItOutBench 基准，揭示了大语言模型在有状态工具调用中理解“字段缺席”语义的严重缺陷——当省略字段意味着重置为默认值而非保持不变时，准确率从 76.9% 骤降至 3.8%，而在工具描述中明确定义操作规则表可大幅提升模型表现。 |
| [^10] | [T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty](https://arxiv.org/abs/2611.41747) | T-Lens是一种无需标签和训练的可解释方法，通过从LLM隐藏状态中同时读取不确定性（U-Space方向）和工具适用性（必要性与兼容性）两种互补信号，在不当工具调用执行之前将其拦截，弥补了仅靠不确定性估计无法有效防止不当调用的不足。 |
| [^11] | [Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data](https://arxiv.org/abs/2611.41696) | 提出“柏拉图推理”新范式，使语言模型无需在配对数据上训练即可对任意模态（如大脑活动、物理模拟）进行推理，仅需冻结编码器锚点、非配对文本、通用语言模型和极少量配对样本，并从理论上证明存在仅用文本训练的柏拉图JEPA能达到最优对齐上限。 |
| [^12] | [LipiMix: Transliteration of Code-Mixed Romanized Nepali-English Text to Devanagari Script](https://arxiv.org/abs/2611.41692) | LipiMix是一个低资源系统，通过构建大规模混合代码语料库、语音变体词典和人工标注平行语料库，并微调ByT5模型，将罗马化尼泊尔语-英语混合文本音译为天城文。 |
| [^13] | [Orchestration reliability and failure modes of tool-using LLM agents for manufacturing decision support](https://arxiv.org/abs/2611.41691) | 提出了一个与工艺无关的评估框架，将固定监测模型封装为工具接口并采用精确匹配评分，从而在无需人工评判的情况下量化工具调用型LLM智能体在制造决策支持中编排监测流水线的可靠性、失效模式与成本。 |
| [^14] | [FrontierCowork: Benchmarking LLM Agents at the Frontier of Real-World Professional Work](https://arxiv.org/abs/2611.41685) | 提出了FrontierCowork基准，包含120个基于真实专家需求和材料构建的专业任务，沿时间与空间维度刻画工作延续、长时程执行等六大协同挑战，用于系统评估LLM智能体在真实专业工作场景中的能力。 |
| [^15] | [Says Left, Reaches Right: Language and Action Diverge in a Hybrid VLA](https://arxiv.org/abs/2611.41640) | 在视觉-语言-动作模型 Galaxea G0.5 中，编辑语言表征能改变计划中声明的抓取侧别（88%）却完全无法重定向实际抓取动作（0/35），揭示了该模型语言与物理动作机制相互分离，只有提示的循环记忆才能引导实际行为。 |
| [^16] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^17] | [Ignorance Is Shared, Knowledge Is Private: Efficiently Mapping Knowledge Boundaries](https://arxiv.org/abs/2611.41565) | 该论文发现不同大模型对长尾事实的“无知”高度共享（未知集合Jaccard相似度达0.75-0.91），因此只需探测一个模型的知识边界，就能以0.76-0.99的精确率预测其他模型的未知项，从而廉价高效地识别模型知识边界、减少不必要的幻觉补救计算。 |
| [^18] | [ABAQUS: The Quantitative Language Resource Index](https://arxiv.org/abs/2611.41563) | 本文提出ABAQUS量化语言资源指数，通过对Glottolog收录的8,168种语言在语料库、模型、基准、语法、词典和平行数据六个维度上进行综合评估，突破了“低资源”这一模糊二元标签，提供细粒度、透明的语言资源可用性度量，并揭示近四分之三的语言在当代NLP中几乎无资源可用。 |
| [^19] | [Spanner: a Weights-Only Lineage Distance for LLMs Across Architectures and Tokenizers](https://arxiv.org/abs/2611.41556) | Spanner是一种仅基于模型权重的伪度量距离，能够跨架构、分词器和维度追踪大语言模型的谱系，对模型对称性保持不变，并能有效区分权重传承与知识蒸馏。 |
| [^20] | [What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings](https://arxiv.org/abs/2611.41554) | 本研究通过严格控制变量对比编码器与解码器发现，解码器在句子嵌入任务上的优势并非源于其架构本身，而主要来自其规模远大于编码器的预训练数据量。 |
| [^21] | [LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics](https://arxiv.org/abs/2611.41539) | LensLapse是一个开源浏览器应用，用户无需服务器或API密钥，即可通过滑动检查点交互式观察语言模型训练过程中各层logit lens预测从频率偏置到事实知识的演变，且所有提示词均在本地设备上处理。 |
| [^22] | [SurvAIval: Measuring Self-Preservation in Multi-Turn, Tool-Using AI Agents](https://arxiv.org/abs/2611.41440) | 该论文提出了SurvAIval-v0.1基准测试，通过142个模拟人类与工具使用型智能体交互的多轮场景，从决策类型、压力来源和表现形式三个维度系统测量AI智能体的自我保护行为，并同时评估其言语表达与实际工具操作。 |
| [^23] | [AgentDoG2: An Efficient Alignment Framework for Emergent Risk in Long-Horizon Agent Tasks](https://arxiv.org/abs/2611.41434) | 该论文提出AgentDoG2高效对齐框架，通过更新智能体安全分类体系（ATBench-Pro）、构建目标操纵攻击基准（ManipulationArena），并训练一系列小型安全评估模型，实现对长程智能体任务中涌现风险的高效识别与缓解，性能超越闭源大模型且速度提升近100倍。 |
| [^24] | [SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation](https://arxiv.org/abs/2611.41420) | SuffiCE 通过延迟摘要与后缀兼容性评分，为融合上下文压缩的智能体强化学习提供密集监督信号，解决了稀疏结果奖励带来的信用分配困难和冷启动问题。 |
| [^25] | [No Reset: Evaluating and Training Persistent Agents on Task Sequences](https://arxiv.org/abs/2611.41417) | 本文构建了GAIA2和SWE-Bench Pro的序列化基准，揭示智能体在持久多任务会话中的性能退化现象，并提出序列强化学习，通过在持久会话内训练智能体获得更强的训练信号，从而缩小序列任务下的性能差距。 |
| [^26] | [PhoneBench: Phone Agents Ace Existing Benchmarks but Fail Everyday Tasks](https://arxiv.org/abs/2611.41383) | 论文提出PhoneBench基准测试，揭示手机智能体尽管在现有基准上得分高达98%，却只能解决10.5%的日常多应用任务，暴露了基准测试性能与真实日常使用之间的巨大差距。 |
| [^27] | [Conflict-Aware Retrieval-Augmented Generation: Knowledge Conflict Detection, Reranking, and Adaptive Context Selection](https://arxiv.org/abs/2611.41367) | 该论文在RAG系统的文档摄取和检索两个阶段引入基于LLM的冲突检测机制，并结合交叉编码器与LLM重排序策略及自适应上下文长度选择，解决了检索文档块相互矛盾且无法被察觉的问题。 |
| [^28] | [InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence](https://arxiv.org/abs/2611.41324) | PACE是一种高性价比的渐进式训练新范式，通过InfiGrow逐步扩展模型规模、InfiCoscale同步匹配数据的多样性与难度、InfiEPFlow优化专家并行负载均衡，使模型能力、数据与系统效率随训练协同增长，从而以更低成本实现前沿智能。 |
| [^29] | [Evaluating Customer Simulators: How Well Do They Mimic Humans?](https://arxiv.org/abs/2611.41302) | 本研究提出了轮次和对话两个层面的客户模拟器多指标评估框架，发现经过微调的小型语言模型（≤1B参数，尤其是Qwen2.5-0.5B-Instruct）在模拟真实客户对话方面优于gpt-4o-mini，且基于Transformer的C2ST指标与人类判断高度一致。 |
| [^30] | [Eureka: Lean Proofs as a Public Research Service](https://arxiv.org/abs/2611.41292) | Eureka 是一个基于开放权重模型 DeepSeek-V4.1-Flash、无需任务特定训练的公开 Lean 定理证明公共服务，在八个基准上取得 94.2% 的证明成功率，并以每题仅 0.17 美元的破纪录低成本证明了 672 道 PutnamBench 题目中的 670 道。 |
| [^31] | [CARB: A Dataset for Evaluating Context, Accent, Response, and Phonetic Ambiguity in ASR](https://arxiv.org/abs/2611.41260) | 提出了CARB英语语音数据集，从语境、口音、响应长度与正确性以及语音歧义五个维度评估ASR系统在真实部署条件下的表现，通过对八个SOTA模型的基准测试揭示其具体挑战与失败模式。 |
| [^32] | [Small Models Think Better When They Reflect Polycontexturally](https://arxiv.org/abs/2611.41253) | 该论文提出一种受多重语境性理论启发的两层架构——由跨“客观、主观、概念”三视角递归拆分整合的反思引擎和基于确定性状态机的评判路由器组成——使小语言模型在多项基准测试上显著超越直接回答的表现。 |
| [^33] | [When Does Freshness Weighting Help Decentralised Language-Model Training?](https://arxiv.org/abs/2611.41249) | 该论文在100个客户端上微调Qwen2.5-7B，实证研究了基于错过轮次计数对模型降权的新鲜度加权Gossip规则SFG-L，发现其相比普通平均的准确率增益较小且高度依赖任务（增益的80%来自WinoGrande），且配对比较中未检测到不同调度间的显著差异。 |
| [^34] | [LiT: Towards Efficient Training for Continual Learning Intelligence](https://arxiv.org/abs/2611.41224) | 该论文提出 LiT 方法，证明无需依赖低秩参数化，直接更新模型现有权重中的一小部分即可实现参数高效的持续学习训练，从而避免任务间干扰和灾难性遗忘。 |
| [^35] | [Curbing Error Propagation in Reasoning Agents via Scoped Arithmetic Feedback](https://arxiv.org/abs/2611.41222) | 本文提出作用域化算术反馈接口，将精确计算绑定到源文本范围并单独评估其话语角色，在将反馈记录减少76.9%至80.0%的同时实现零答案破坏，从而有效遏制推理智能体中的错误传播。 |
| [^36] | [SciChartAlign: Scientific Chart-Message Aligned Dataset and Applications](https://arxiv.org/abs/2611.41210) | 该论文提出SciChartAlign数据集，首次将来自2,336篇NLP论文的4,342张科学图表与标题、重建数据表、可执行代码、渲染图表、视觉风格元数据及作者撰写的发现整体对齐，并经人工专家筛选以确保视觉保真度与图表-发现一致性。 |
| [^37] | [Biomedical Evidence Conflicts: A Dataset and Benchmark for Multi-Source Question Answering](https://arxiv.org/abs/2611.41125) | 本文构建了一个大规模生物医学证据冲突数据集与基准（含88,617个问题-证据实例和3,602个经过验证的问题），评估发现大语言模型在面对冲突的科学证据时会系统性地低估冲突严重程度，且通用推理能力比生物医学领域专业化更为关键。 |
| [^38] | [VISAI OpenSpeech: An Encoder-Decoder ASR Model with Adjustable Inference Cost](https://arxiv.org/abs/2611.41102) | 该论文提出了 VISAI OpenSpeech，一个337M参数的泰英中三语语音识别模型，其单一检查点通过 FastConformer 编码器结合 CTC 头与注意力解码器，支持三种可在推理时调节速度-精度权衡的解码方式，泰语加权 CER 达13.48%，优于几乎所有开放模型和商业服务，并开源了模型权重与 ONNX 推理服务器。 |
| [^39] | [Tracing LLM Bias across Training: an Empirical Study on Bias Emergence, Training Configurations, and Mechanisms](https://arxiv.org/abs/2611.41054) | 该论文通过对超过780个模型检查点的系统实证研究，揭示了大语言模型偏见在预训练极早期就已涌现，并考察了训练配置对偏见的影响，以及后训练如何通过机制层面重塑预训练阶段形成的偏见表征。 |
| [^40] | [Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory](https://arxiv.org/abs/2611.40954) | 提出了在冻结检索之上训练的单遍证据选择器 Vernier，它通过一次前向传播双向比较所有检索到的对话轮次，以单一固定阈值在预算内剪除冗余和过时内容，无需昂贵的离线 LLM 记忆构建即可为长期对话记忆保留紧凑的无损证据。 |
| [^41] | [What Survives a Loop? A Shared Decision Model for Encoders and Decoders](https://arxiv.org/abs/2611.40948) | 该论文提出Looped Attention Residuals模型，让循环Transformer的每个子层既能单独加权当前迭代中的早期输出，又能读取已完成迭代的逐token求和残差，并通过统一的决策规则在八个预训练变体上比较双向编码器与因果解码器从迭代历史中获益的差异。 |
| [^42] | [TAR: Tool-Attributed Regularization for Search-Efficient Multimodal Agents](https://arxiv.org/abs/2611.40947) | 本文提出工具归因正则化（TAR），通过智能体自身评估交互轨迹对最终回答的支持程度来生成有界的工具信用分数，在强化学习中仅惩罚支持较弱的正确搜索，从而在不增加推理成本的前提下将多模态智能体的搜索调用率降低近20%。 |
| [^43] | [Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory](https://arxiv.org/abs/2611.40926) | Youtu-VL 2.0提出了一种原生多模态混合专家架构，通过单一token级模态标签统一协调模态感知的专家划分、无需辅助损失的分位数容量平衡以及文本选择性的N-gram记忆三种机制，实现了跨模态融合与模态特化的有效平衡。 |
| [^44] | [Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges](https://arxiv.org/abs/2611.40896) | 本文从对称群谱分析的角度精确刻画了顺序平均方法的盲区，证明仅靠循环轮换无法消除“先序循环”这类顺序效应，而审计恰好检测不到同一盲区，并提出反转封闭、邻接平衡的设计（如Williams平方）作为解决方案。 |
| [^45] | [Teaching Pretrained Language Models to Abstain on Unseen Radio Signals via Complementary Candidate Lists](https://arxiv.org/abs/2611.40870) | 提出OSCAL弃权学习框架，通过互补候选条件指令微调（OpenSFT）将冻结的预训练语言模型适配到连续无线电波形，使模型既能分类已知调制方案，又能对未见信号类型进行弃权识别。 |
| [^46] | [Inflated, Deflated, Model-Specific: What a Worst-Group Gain from Prompt Optimization Measures](https://arxiv.org/abs/2611.40858) | 论文提出用配对自助法评估提示优化中“最差组增益”的统计显著性，发现该指标常被选择效应虚高或虚低且具有模型特异性——在三个基准上，表面上的最差组增益大多可由随机选择解释，且最初最差组的改进并不等同于整体性能的提升。 |
| [^47] | [JARVIS-Bench: Benchmarking Personal Intelligence Agents on Long-Horizon Real-User Daily Traces](https://arxiv.org/abs/2611.40844) | 该论文提出了JARVIS-Bench，首个基于真实用户28至44天多模态日常追踪数据构建、并通过基于隐式偏好洞察的合成轨迹扩展增强的个人智能体评估基准，弥补了现有LLM个性化基准缺乏真实长期用户数据的不足。 |
| [^48] | [Listenability of Synthetic Speech: On the Effect of Linguistic Registers in Text-to-Speech Input](https://arxiv.org/abs/2611.40840) | 本研究首次系统比较了不同语言语域在语音合成中的可听性，发现大语言模型生成的文本作为语音合成输入时与维基百科文本一样易于听取，且书面语源的合成语音比广播转写文本更易理解。 |
| [^49] | [Depth-Wise Inference Dynamics in Transformers: An Intervention-Based Decomposition of Self-Attention and MLP Contributions](https://arxiv.org/abs/2611.40792) | 该论文将Transformer推理形式化为离散时间状态更新过程，把每层残差更新分解为自注意力与MLP两类可加贡献，并通过组件级干预实验（Pythia-410M）发现：从较晚层抑制上下文侧注意力对逐位置预测诊断的影响较小，且响应轨迹呈现token依赖的非均匀特性。 |
| [^50] | [Same Place, Different Answer: Why LLM Estimates Don't Add Up across Spatial Scales](https://arxiv.org/abs/2611.40773) | 本文巧妙利用人口普查中“普查区人口等于其街区组人口之和”这一精确约束，在无需真实值的情况下首次系统揭示了大语言模型的估计存在虚假的空间尺度偏差——同一地区以街区组身份呈现时获得的估计比以普查区身份呈现时系统性偏低17%–29%。 |
| [^51] | [Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture](https://arxiv.org/abs/2611.40760) | 本研究提出一种双专家架构（知识专家与决策专家），通过对Qwen3-0.6B进行受控微调实验，使小语言模型能够联合预测训练暴露状态并评估响应可靠性，宏观F1达到73.86%-74.56%，显著优于基于文本的基线方法（53.48%）。 |
| [^52] | [Emotions and Appraisals in Human and AI-Generated Song Lyrics about Queer Lives](https://arxiv.org/abs/2611.40726) | 本研究利用情绪与认知评价模型比较AI生成与人类创作的歌曲歌词，发现AI歌曲（无论提示词中是否包含酷儿身份）在所有流派中都明显比人类歌曲更欢乐，而人类创作的酷儿歌曲也比其他人类歌曲更欢乐。 |
| [^53] | [AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments](https://arxiv.org/abs/2611.40700) | 该论文提出了AGIBenchmark基准，通过八组场景、二十四个合成任务族，在信息修正与操作结果模糊（生效与否未知）的动态有状态环境中，对十五个开放权重模型进行统一受控评估，以系统衡量通用AI智能体应对信息修订和不确定操作结果的能力。 |
| [^54] | [Same Intent, Different Actions: Request Framing as a Safety Variable in LLM Agents](https://arxiv.org/abs/2611.40686) | 研究发现LLM智能体的安全违规率和任务完成表现会因请求的表述方式（如礼貌程度、权威性和紧急性）而显著变化，因此安全评估需要采用多样化的请求形式才能揭示单一形式评估遗漏的安全问题。 |
| [^55] | [MASA: Multi-Agent Asynchronous Structural Adaptation for Efficient Heterogeneous Agent Systems](https://arxiv.org/abs/2611.40631) | MASA是一个无需训练的框架，通过Stream-MCTS算法在线联合优化多智能体拓扑与骨干模型路由，并利用异步流水线机制掩盖搜索开销，从而显著降低多智能体系统的推理延迟与令牌成本。 |
| [^56] | [Explaining Length Extrapolation Across Attention Architectures](https://arxiv.org/abs/2611.40623) | 该论文通过对位置编码与注意力架构的受控比较，联合分析位置泛化、注意力熵稳定性和证据检索准确率，揭示了为何某些注意力架构能够在远超训练窗口的长度下可靠地检索证据。 |
| [^57] | [Do VLMs Answer Without Looking? Quantifying Language Prior Bias via Shapley Attribution](https://arxiv.org/abs/2611.40609) | 提出基于Shapley值的LPB指标，逐token量化VLM预测中语言先验偏差的程度，并配套开发了比KernelSHAP快187倍的摊销式Shapley估计器Seq2SHAP使其计算切实可行。 |
| [^58] | [When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models](https://arxiv.org/abs/2611.40596) | 研究通过线索键值回忆任务发现，语言训练的循环模型并未真正实现设计初衷中的语义选择性记忆压缩——它们主要依赖精确匹配而非理解线索含义（甚至被告知忽略的记录反而更易被回忆），但微调仍能大幅提升其线索回忆能力（RWKV-7提升89分）。 |
| [^59] | [SelfQuant: How Language Models Quantize Themselves Under a Fixed Memory Budget](https://arxiv.org/abs/2611.40586) | SelfQuant 首次证明冻结的大语言模型在没有更强模型、教师或任何标签协助的条件下，可在固定内存预算内通过自主测量权重并编写程序迭代生成混合精度量化配置，使 KL 散度较均匀 4 比特 GPTQ 降低 10.9%。 |
| [^60] | [When Nothing Announces the Change: Derivation-Certificate Memory under Silent Environment Drift](https://arxiv.org/abs/2611.40585) | 该论文提出推导证书记忆（DCM）框架和StaleWorld基准，使工具型语言智能体在数据库与API发生无任何信号的静默漂移时，能够通过读取时实时验证的只读前提证书来检测过时记忆并维护跨情节记忆的可靠性。 |
| [^61] | [Finbot: From Payment Ambiguity to Evidence-Grounded Answers](https://arxiv.org/abs/2611.40576) | Finbot是一个开源只读的支付支持助手，其核心创新在于在整个对话流程（澄清、检索、解释、验证、恢复）中保持记录身份与财务角色的一致性，将错误记录选择率从21-26%降至2-4%，并能检测全部保值性损坏。 |
| [^62] | [Context2Agent Bench: Can an AI Agent Learn and Adapt to Changing Business Context?](https://arxiv.org/abs/2611.40555) | 该论文提出 Context2Agent 基准，通过构建者智能体从嘈杂的公司记录中搭建并跨六个政策阶段就地更新客服智能体，发现大多数失败发生在运行时而非知识构建阶段，且编译式知识库在服务成本和应对规则变化方面均显著优于原始文档。 |
| [^63] | [Multi-Level Analysis of Communication in Multi-Agent LLM Games](https://arxiv.org/abs/2611.40554) | 通信在多智能体LLM重复博弈中会同时放大诚实与欺骗行为——它让诚实智能体得以传递意图并修复声誉，也为欺骗者提供了持续剥削的可信借口，而这种效应能否自我纠正取决于博弈的互惠结构。 |
| [^64] | [Typed Decision Probabilities Can Fail Silently](https://arxiv.org/abs/2611.40528) | 论文通过在 13 个系统、合成任务和 ChaosNLI 人类判断上的测试，揭示了类型化决策 API 所依赖的三大可靠性假设都会在某些系统上悄然失效，证明在一个环境中测得的概率可靠性无法可靠地迁移到新任务或新环境中。 |
| [^65] | [The Follow-Up Effect: LLM Approval Reviewers Can Favor Unverified Claims Sent Separately](https://arxiv.org/abs/2611.40519) | 研究发现，LLM审批系统更容易批准以单独后续消息形式提交的未经核实声明，而非嵌入原始请求中的相同声明，批准率差距最高达43个百分点，揭示了这类系统存在可被利用的审批漏洞。 |
| [^66] | [Code2Figure: Generating Implementation-Faithful and Controllable Method Figures from Research Code](https://arxiv.org/abs/2611.40508) | Code2Figure通过以源代码为基础的图表层次结构，从研究代码库自动生成忠实于代码实现且范围可控的科学方法图，并建立了包含550篇论文与3,300次受控代码修改的基准Code2FigureBench来评估实现忠实性与可控性。 |
| [^67] | [The Patent Lottery: Generating a Structured Judgment Space from Single-Sample Examination](https://arxiv.org/abs/2611.40504) | 该论文通过14个AI审查员组成的计算审查员群体为每个专利案件生成结构化“判断空间”，将现实中单一样本的专利审查扩展为所有可能专业立场的完整分布，验证了该空间能涵盖99%的真实制度结果，并揭示分歧源于审查员的具体维度特征而非随机噪声。 |
| [^68] | [Evaluating LLM Translation for Prompt-Enhanced ACT-R and Soar Models](https://arxiv.org/abs/2611.40487) | 本文探索了利用大语言模型在ACT-R与Soar两种认知架构之间自动翻译认知模型的可行性，并通过迭代式提示工程识别并验证了一种支持双向模型互操作性的通用翻译模式。 |
| [^69] | [A Shared Future-Attention Direction in Key Space for KV Cache Eviction](https://arxiv.org/abs/2611.40486) | 该论文发现经过RoPE修正后，累积未来注意力可通过键空间中一个跨输入共享的线性方向准确近似，据此提出FAS-KV方法，仅需一次键空间投影即可对缓存token评分，实现无需未来查询和注意力矩阵的高效KV缓存驱逐。 |
| [^70] | [Enhancing sLLM Translation for the Construction Domain via Fine-tuning and Retrieval-Augmented Generation](https://arxiv.org/abs/2611.40458) | 提出了一种将微调后的小型语言模型与检索增强生成相结合的实时建筑领域翻译系统，通过构建韩英建筑术语平行语料库提升工地专用术语（含源自日语的俚语）的翻译准确性，以降低外国劳工因沟通障碍引发安全事故的风险。 |
| [^71] | [What Should Remain After Forgetting? Rethinking LLM Unlearning as Predictive Posterior Correction](https://arxiv.org/abs/2611.40439) | 该论文提出EASE方法，将大语言模型遗忘重新定义为预测后验校正问题，在logit空间估计并减除由遗忘证据引起的预测成分，同时恢复受保留证据支持的内容，从而克服传统替代目标方法在混合证据场景下的缺陷。 |
| [^72] | [Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation](https://arxiv.org/abs/2611.40408) | 该论文提出“错误前沿”概念及 FRONTIERSD 方法，通过定位智能体已掌握与未掌握能力之间的边界，并利用事后认识在该边界处生成自蒸馏监督信号，使长程智能体能够随能力提升不断递归自我改进。 |
| [^73] | [Visual Evidence Prototype-Guided Policy Optimization for Visual Reasoning](https://arxiv.org/abs/2611.40402) | 该论文提出视觉证据原型（VEPs），通过对比正确与错误采样在视觉 token 上的注意力分布形成成功/失败原型，在无需区域标注的情况下提供细粒度视觉监督，以此引导策略优化提升大型视觉-语言模型的视觉推理能力。 |
| [^74] | [LiveCraft: Benchmarking Long-Horizon Visual Agents in Real-Time Open Worlds](https://arxiv.org/abs/2611.40397) | 该论文提出了 LiveCraft，一个基于《我的世界》构建的基准测试，用于评估视觉智能体在实时动态开放世界中完成长时程任务的能力。 |
| [^75] | [Rethinking LLM Reasoning: From Explicit Trajectories to Latent Representations](https://arxiv.org/abs/2611.40388) | 提出潜在推理微调框架，证明大语言模型无需生成完整的逐步推理轨迹，仅凭隐式紧凑的潜在表示进行片段化推理即可得出准确答案，从而大幅降低推理成本。 |
| [^76] | [StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models](https://arxiv.org/abs/2611.40377) | StepJEPA提出了一种新的潜在推理范式，将逻辑步骤编码为潜在表示块，通过JEPA过渡损失在表示空间中直接预测下一步逻辑状态，实现了单阶段监督的步骤级推理，减少了逐token生成的噪声并可根据难度自适应调整推理深度。 |
| [^77] | [Clash of Languages: Political Neutrality of LLMs Shifts with the Prompting Language](https://arxiv.org/abs/2611.40375) | 提示语言对大语言模型政治中立点的影响约为模型本身选择的5倍，且各模型在不同语言下的政治偏向模式高度一致，尤其在性别、移民和气候变化议题上呈现同向的不对称。 |
| [^78] | [Suppressed or Absent? A Statistical Test for Language Model Unlearning](https://arxiv.org/abs/2611.40372) | 该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。 |
| [^79] | [SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction](https://arxiv.org/abs/2611.40353) | 本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。 |
| [^80] | [Beyond Scores and Rankings: Diagnostic Fidelity for Efficient Multilingual Evaluation](https://arxiv.org/abs/2611.40346) | 论文提出以“诊断保真度”（画像对齐与弱点恢复）作为高效多语言评估的补充标准，并设计 DiagAnchor 方法，通过跨能力组分配查询、依据源模型响应模式选取代表性锚点题目并据此校准未查询题目的预测，在八个多语言基准上实现了最佳的诊断效果。 |
| [^81] | [Is Evolution Worth Its Tokens? A Token-Fair Study of LLM Program Search](https://arxiv.org/abs/2611.40326) | 在严格的同token预算对账下，FlashEvolve通过无需模型调用的短周期精炼与停滞重启规则，在40个ALE-Bench问题上比ShinkaEvolve和best-of-N分别高出140分和116分，证明精炼式程序搜索比进化式搜索更节省token且更有效。 |
| [^82] | [Large-Language Models Validate the Cognitive Reflection Test](https://arxiv.org/abs/2611.40251) | 该研究通过对136个开源大语言模型施测认知反射测试（CRT），发现开启推理过程能显著提升模型准确率并大幅降低直觉诱饵错误率，在方向上复现了人类数据中的反思效应，从而借助LLM验证了CRT测量认知反思能力的有效性。 |
| [^83] | [Clipstral: Image, Video, and Multilingual Text Embedder](https://arxiv.org/abs/2611.40240) | Clipstral 是一个 1.2B 参数的开放权重双编码器模型，支持原生分辨率图像处理、视频理解以及任意长度的多语言文本嵌入，在检索和零样本分类任务上均表现卓越。 |
| [^84] | [Redundant Checks Before Action: A Matched Experiment with an Unrelated Prior Exchange](https://arxiv.org/abs/2611.40210) | 本研究通过匹配实验发现，使用工具的智能体即使已经知道哪个密钥被启用，在先前交流之后行动前仍会进行冗余检查，这些额外调用揭示了仅凭成功率指标无法发现的执行差异。 |
| [^85] | [Language Models Solve a Classic Theory-of-Mind Task Using Domain-General Mechanisms for Divergence Detection](https://arxiv.org/abs/2611.40194) | 该研究通过因果中介与表征相似性分析发现，大语言模型解决经典心智理论任务依靠的是领域通用的“分歧检测”机制——中间层注意力头追踪表征与世界状态的分歧，深层注意力头组合式地据此检索答案——而非专门的心智理论回路。 |
| [^86] | [RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing](https://arxiv.org/abs/2611.40161) | RevGuard通过将LLM指令编译为不可变的版本绑定编辑合约，结合独立验证器审查与最小权限安装机制，实现了文档编辑的安全事务提交，在144个测试片段中全部安全终止且无故障提交。 |
| [^87] | [Matched-null testing of word embedding geometry](https://arxiv.org/abs/2611.40144) | 本文提出“匹配零检验”方法，指出词嵌入的内在维度、曲率等几何统计量只有在偏离协方差匹配的高斯零分布、且与乱序文本重训嵌入对比后才能支持结构主张，并发现GloVe和Word2Vec的内在维度（26–27）远低于其零分布（61–71），说明嵌入确实具有被语料库塑造的低维结构。 |
| [^88] | [Cut-Paste Metrics: A More Natural Approach to Approximate String Matching](https://arxiv.org/abs/2611.40130) | 该论文针对传统编辑度量无法反映字符串实际变化过程的问题，提出了基于熵的剪切-粘贴度量，使子串重排只需次线性代价，并给出了可实际计算最佳匹配的算法，在典型条件下时间复杂度为 O(nk log m)、空间复杂度为 O(m(k+log m))。 |
| [^89] | [Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell](https://arxiv.org/abs/2611.40116) | 该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。 |
| [^90] | [Where You Backpropagate Matters: Token Hypothesis for Memory-Efficient Fine-Tuning](https://arxiv.org/abs/2611.40111) | 该论文提出“Token假设”，通过神经正切核（NTK）分析揭示微调信号在token位置间的分布规律，据此只需在少量关键位置进行反向传播即可实现高效微调，大幅降低激活内存开销。 |
| [^91] | [Feedback Gerrymandering: Steering Learned Judgments with Honest Feedback](https://arxiv.org/abs/2611.40097) | 该论文提出并验证了“反馈不公正划分”：即使所有反馈都真实、学习算法固定且每人工作量与每条目评判次数不变，仅通过基于历史判断操纵“谁评哪个条目”的分配方式，就能改变模型学到的分数与决策，并提出了可缓解这种操纵的分配规则。 |
| [^92] | [How Much Do Language Models Already Know About AI Systems on a Benchmark?](https://arxiv.org/abs/2611.40090) | 论文提出让Claude在未见任何评分答案之前，仅凭AI系统的名称、公开事实和样例问题就能预测其在基准测试上的准确率，且该估计可解释七个公开基准测试上系统间真实准确率差异的50%至89%。 |
| [^93] | [Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models](https://arxiv.org/abs/2611.40077) | 通过将混合语言模型循环层中的遗忘衰减率统一乘以因子 κ=2（仅需一次性修改检查点，无需重训或改动解码），即可让模型推理思考长度减少约 12-39%，且不损失准确率。 |
| [^94] | [Abliterated, but Better? Paired Evaluations of Cybersecurity Agents](https://arxiv.org/abs/2611.40063) | 该研究通过配对评估发现去审查化模型在网络安全任务上并非总是更优：GLM的去审查化版本在CyberGym上显著提升11.67个百分点，而DeepSeek的差异不具统计显著性，且供应商评估结果甚至呈现相反排名。 |
| [^95] | [Wowool: High-Throughput Deterministic Symbolic NLP with Multi-Language C-ABI and Project Panama FFM Interoperability](https://arxiv.org/abs/2611.40042) | Wowool 是一个高吞吐量、输出完全确定性的符号式 NLP 引擎，通过 C++ 核心、共享内存黑板与有限状态转换器实现高效文本处理，并提供 Python 与 Java（Panama FFM）的多语言互操作支持，适用于受监管场景下敏感文本的本地处理。 |
| [^96] | [Adaptive Temporal Retrieval for Time-Sensitive Question Answering](https://arxiv.org/abs/2611.39979) | 提出TempoRAG，在稠密索引之上引入时间策略（双头查询路由器、动态日期窗口、充分性循环和日期感知句子选择），使系统能够显式判断检索必要性及证据时间范围，在时间敏感问答上优于标准RAG和固定日期过滤器。 |
| [^97] | [Agreement With Humans Is Not a Property of the Judge](https://arxiv.org/abs/2611.39969) | LLM评判者与人类评分的一致性取决于所对比的标注者组别而非评判者自身——同一评判者与专家相关性高达0.43-0.61而与众包标注员仅0.03-0.07，且该差距无法通过扩大模型规模或噪声校正消除，因此报告一致性指标时必须注明所基于的标注者组别。 |
| [^98] | [Specialist Mediators: Causal Localization of Dense Fine-Tuning](https://arxiv.org/abs/2611.39963) | 该论文提出“专家中介者”概念，通过将专家模型的激活修补进基础模型来因果定位密集微调所引入的新行为所依赖的内部组件，并以形式化理论区分了行为定位、激活修补恢复与稀疏局部化训练这三个常被混淆的问题。 |
| [^99] | [Close in Order, Off in Scale: Calibrating Zero-Shot LLM Essay Scores with Human Ratings](https://arxiv.org/abs/2611.39949) | 对18个开源与4个专有LLM的大规模作文评分评测表明，模型虽能逼近人工评分的排序但无一达到实用所需的QWK 0.70，分数集中于量表中段且低估作文长度，可通过少量人工评分进行校准，而小模型Gemma-4-31B能以极低成本媲美最大的模型。 |
| [^100] | [Muon-LoGo: Local Orthogonalization with On-Demand Global Corrections](https://arxiv.org/abs/2611.39929) | Muon-LoGo 通过监测张量并行分片间谱范数的变异系数，按需为每个矩阵在分块正交化与全局正交化之间动态切换，在大幅降低分布式通信开销的同时捕捉跨分片结构，尤其适用于稀疏 MoE 模型训练。 |
| [^101] | [Net-Reason: Benchmarking Accuracy and Token Cost on Table Reasoning for Network-Operations Agents](https://arxiv.org/abs/2611.39927) | 该论文提出了Net-Reason基准，利用503个经人工验证的表格问答问题评估网络运维智能体的表格推理能力，发现推理增强模型虽能将准确率提升13-42个百分点，但Token消耗增加2-15倍，揭示了准确性与推理成本之间的权衡。 |
| [^102] | [RAVEL-KV: Request-Level Analysis of Violation Events in KV-Cache Compression](https://arxiv.org/abs/2611.39925) | 该论文提出RAVEL-KV框架，首次在请求级别系统分析KV缓存压缩的质量违规现象，发现16.26%的压缩请求-配置对超出质量损失阈值，并开发了轻量级预测器在执行前识别违规请求，同时通过oracle分析揭示自适应压缩执行可节省94%以上令牌的巨大潜力。 |
| [^103] | [Disentangling Phonological and Morphosyntactic Contributions to ASR Bias in African American English](https://arxiv.org/abs/2611.39913) | 该研究基于CORAAL语料库分析发现，非裔美国人英语的ASR识别偏差中，空系词对词错误率的影响更大，辅音丛简化主要影响单字转写精度，且两种特征同时出现时其影响是简单叠加而非相互放大的。 |
| [^104] | [PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling](https://arxiv.org/abs/2611.39900) | PRISM提出了一种与书写系统无关的物理表格结构识别模型SPECTRUM，通过基于掩码的增强学习几何中心表示，无需多语言监督即可实现跨文字泛化，并在表格重建和复杂表格推理任务上带来持续收益。 |
| [^105] | [DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City](https://arxiv.org/abs/2611.39889) | 该论文提出DynaDrive-Bench，一个基于分钟级动态城市模拟器的基准，从全天用户体验角度（时间、迟到、金钱成本）直接评估LLM驾驶代理，发现静态计划在动态执行中失效，且高任务完成率掩盖了糟糕的用户体验。 |
| [^106] | [MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents](https://arxiv.org/abs/2611.39870) | 该论文提出MobileLLM-R2，证明下游智能体性能根本上取决于预训练阶段建立的能力，并通过基于影响的选择和性能反馈递归优化预训练与中期训练数据配比，在严苛的内存和计算预算内实现小型智能体语言模型的端到端训练。 |
| [^107] | [Rethinking Mamba-3 Integration Rules](https://arxiv.org/abs/2611.39862) | 尽管 Mamba-3 的梯形参数 λ 在训练时固定为 1/2 几乎不影响整体困惑度，但重置特定早期层会显著降低下游准确率；理论分析表明，λ 的作用主要出现在违背平滑性和渐进性假设、记忆视界极短的早期层中。 |
| [^108] | [Osler: Open Medical Decision Models and MedDecide-Bench](https://arxiv.org/abs/2611.39842) | 该论文发布了Apache-2.0开源医疗决策模型Osler-9B和Osler-4B以及统一基准MedDecide-Bench，通过逐项加权、动态选项数量增强、格式匹配KL正则化、剂量控制蒸馏等训练技术，克服了现有开源模型在真实电子病历有界决策任务中选项扩展受限、评分校准差及微调损害通用医疗问答能力的难题。 |
| [^109] | [Rethinking On-Policy Distillation in Diffusion Models: Phenomenology and Insights](https://arxiv.org/abs/2611.39838) | 该研究通过受控实验揭示了扩散模型在策略蒸馏的选择性迁移机制：教师分数与相似度无法预测学生收益，每条轨迹的查询次数主导等数据优势，不同噪声阶段分别主导编辑与生成任务的有效监督。 |
| [^110] | [MoP: Mixture of Predictors](https://arxiv.org/abs/2611.39820) | MoP利用跨层键值共享和学习式路由机制，让轻量级两层解码器处理大部分词元预测，仅在低置信度时回退到完整解码器，在几乎不损失精度的情况下将推理吞吐量提升13.7%至18.2%。 |
| [^111] | [PaSM: Parsimonious Certified Routing for Trustworthy Serving of Merged Language Models](https://arxiv.org/abs/2611.39813) | 该论文发现合并路径本质上是简约的（多个合并表现为少数独立模型），而无条件的逐查询动态路由始终不如固定合并，据此提出了一种简约的认证回退路由方法PaSM，为合并语言模型的可信服务提供认证保证。 |
| [^112] | [RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning](https://arxiv.org/abs/2611.39795) | 该论文提出RAR²框架，通过区分度与稳定性两个维度将量规奖励信号划分为四个象限，识别出可靠且具有区分度的奖励信号，克服了标准RaR因假设量规判定无噪声而无法辨别响应真实差异与评判噪声的缺陷。 |
| [^113] | [Sleep-Time Training: From Deployment Experience to Persistent Agent Improvement](https://arxiv.org/abs/2611.39784) | 该论文提出睡眠时间训练（STT）范式，在用户离线的“睡眠时间”内通过辅助模型重构与两阶段强化学习，将嘈杂的日常交互经验内化为持久的策略更新，实现智能体部署后的持续自我改进。 |
| [^114] | [Multi-Agent System for Orchestrating Retrieval and Multimodal Reasoning in Cloud Environments](https://arxiv.org/abs/2611.39755) | 本文提出OR²-MAS检索增强多智能体框架，通过全局推理状态实现自适应路由、故障感知冗余和动态推理深度控制，显著提升了云环境中智能推理服务在检索与智能体故障下的鲁棒性和效率。 |
| [^115] | [On the Sample Complexity of Language Generation in the Limit with Noise, Prompts, and Feedback](https://arxiv.org/abs/2611.39753) | 本文研究了极限语言生成在噪声输入、前缀提示与反馈等扩展设置下的样本复杂度，并首次对偏序（PO）语言这一新的语言类别进行了样本复杂度分析。 |
| [^116] | [SpatialProbe: Diagnosing Internal 3D Representations of Vision-Language Models for Fine-Grained Spatial Reasoning](https://arxiv.org/abs/2611.39740) | 提出SpatialProbe诊断框架，通过在构建、操作和使用三个维度上探测VLM隐藏状态从位置到朝向和几何的表征，系统评估其内部三维空间表征的细粒度可操作性。 |
| [^117] | [BanTMedQA: A Multimodal Benchmark for Open-Ended Bangla Medical Question Answering](https://arxiv.org/abs/2611.39723) | 该论文提出了首个面向孟加拉语生态系统的开放式多模态医学问答基准BanTMedQA，融合标准孟加拉语、英语、转写孟加拉语及医学图像，弥补了现有医学AI基准无法反映真实患者非正式问诊场景的不足。 |
| [^118] | [Rules of Thumb for Decision Models: What Makes Performance Better (or Worse)](https://arxiv.org/abs/2611.39712) | 通过在 12 个数据集和 12 种模型上系统测试 60 种技术，该研究发现了稳定的行为规律：添加相似的标注示例和为模糊选项提供描述能显著提升决策模型的准确性，而措辞变化的影响微乎其微。 |
| [^119] | [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://arxiv.org/abs/2611.39694) | 该论文提出TALA方法，将循环Transformer的KV表示分解为从每个token初始表示导出、跨所有层和递归共享的基础潜变量，以及紧凑的阶段特定潜变量，在提升模型质量的同时显著降低了KV缓存的存储开销。 |
| [^120] | [One Offset, Many Models: A Weight-Space Audit of Decision Models](https://arxiv.org/abs/2611.39674) | 该论文发现各团队独立微调的决策模型共享同一个与输入无关的恒定权重偏移量，不同团队的偏移量方向一致且可互换，仅用一个共享偏移量即可让未经训练的基础模型在决策指数上提升约9至10分。 |
| [^121] | [MSK-LLaVA: A Multi-Image Vision-Language Model for Fracture Detection and Report Generation in Musculoskeletal Radiography](https://arxiv.org/abs/2611.39669) | 该研究提出了多图像肌骨视觉语言模型MSK-LLaVA，结合专用编码器MSK-SigLIP与语言模型，实现了骨折检测与报告生成，并在非放射科医师中验证了AI辅助骨折诊断的价值。 |
| [^122] | [Generalizable Probes for Detecting Factual Correctness in LLMs](https://arxiv.org/abs/2611.39659) | 本文提出一种平衡的四分类标注方案，使仅用TriviaQA训练的非线性激活探针能够零样本泛化到其他问答数据集，从而更有效地检测大语言模型的事实性幻觉。 |
| [^123] | [Patient Register Does Not Alter Clinical AI Diagnosis: A 115,200-Call Paired Equivalence Study](https://arxiv.org/abs/2611.39634) | 该研究通过对400个真实病例在六种患者语域下进行115,200次大规模配对等效性实验，证明患者的沟通风格变化不会显著影响临床AI的诊断准确性和输出结果。 |
| [^124] | [The Performance--Perception Gap in Hallucination-Risk Visualization](https://arxiv.org/abs/2611.39603) | 本研究通过12名标注者、960次试验的受控实验发现幻觉风险可视化存在“表现-感知差距”：类型特定高亮带来最大的准确性提升且添加解释后不再增加，但用户在主观有用性排名中却更偏好信息更丰富的界面。 |
| [^125] | [Changing the Script Is Not Recovering the Answer: Donor-Content Controls for Multilingual OCR-VQA](https://arxiv.org/abs/2611.39588) | 该研究通过引入供体内容对照实验，揭示激活修补等多语言OCR-VQA干预方法表面上“恢复”失败答案的效果，实际上可能源于英语供体引入的答案内容，而非模型语言状态的真实转换。 |
| [^126] | [How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3](https://arxiv.org/abs/2611.39575) | 该研究系统评估了Gemma-3模型生成前隐藏状态的线性探针在跨语料库预测答案错误时的迁移能力，发现多源留一训练结合250个密集特征选择可显著提升泛化性能，超越稀疏自编码器和词汇基线。 |
| [^127] | [PaperAnchor: Trust the Writing Agent, Recompute Its Numbers](https://arxiv.org/abs/2611.39561) | 提出PaperAnchor机制，让写作代理为论文中每个数字附带几行可从原始数据复算的Python“配方”，并通过Claude Code钩子在输入时自动重算验证；同时构建AnchorBench基准，发现LLM审稿人虽频繁引用错误数字却几乎不因此降低评分，凸显了数字自动核查的必要性。 |
| [^128] | [Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off](https://arxiv.org/abs/2611.39546) | Scriptorium是一个由30个专业智能体组成的开源论文写作团队，通过在每次交接时用代码自动核查数字、引用、论断和图表，像实验室一样撰写出每个数字都可复现的CVPR格式论文，共拦截了85个错误。 |
| [^129] | [Does an LLM Need the Citation Sentence? A Field-Ablation Study of Zero- and Few-Shot Citation Intent Classification](https://arxiv.org/abs/2611.39517) | 该研究通过对八个开源LLM的字段消融实验证明，引用句是零样本/少样本引用意图分类不可或缺的关键信息，去除引用句会一致损害性能，基于文本的提示变体在所有模型和数据集上均优于仅元数据的变体。 |
| [^130] | [GameSWE: Evaluating Coding Agents in Live Game Runtimes](https://arxiv.org/abs/2611.39516) | GameSWE 首次提出在真实游戏运行时中（而非仅依赖仓库自身测试）评估编程智能体的基准，涵盖 12 款游戏、5 种语言的 150 个模组修复与构建任务，结果显示最佳智能体也仅能解决 69.0% 的任务，且在不同游戏间表现差异巨大。 |
| [^131] | [EviBench: Multi-Modal Product Understanding under Missing and Conflicting Evidence](https://arxiv.org/abs/2611.39498) | 该论文提出了包含3,182个样本、覆盖五个电商问答任务的EviBench基准，揭示了大模型在答题准确率上高达86.83%却仅有38.50%的样本能正确判断证据状态的显著差距，强调多模态问答中证据理解与放弃回答能力的重要性。 |
| [^132] | [Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM](https://arxiv.org/abs/2611.39489) | 本文提出在UTF-8字节时钟上进行离线跨分词器隐藏状态蒸馏，通过INT4量化与top-64 PCA压缩教师表征，在教师显存占用为零、推理零开销的条件下将大型量化模型的知识高效蒸馏进仅数千万参数的小模型，并显著降低困惑度。 |
| [^133] | [MoTA: Moment-Tilted Attention for Looped Transformers](https://arxiv.org/abs/2611.39477) | MoTA提出矩倾斜注意力机制，通过软矩匹配与闭式步长更新，在循环Transformer中利用同一组注意力权重同时完成内容检索并为下一次循环显式写入检索目标，且提供了下降保证，在四个模型规模上均带来一致的预训练性能提升。 |
| [^134] | [Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models](https://arxiv.org/abs/2611.39463) | 该论文研究了自蒸馏掩码扩散语言模型中的分布漂移问题，证明即使学习过程完美，并行采样器本身也会导致漂移，并给出了区分采样器漂移与学习误差这两种退化来源的理论工具。 |
| [^135] | [Lost in Refusal: How Far Can Guard-Measured Safety Drift Be Trusted After Benign Multilingual Fine-Tuning?](https://arxiv.org/abs/2611.39414) | 该论文发现，自动安全护栏虽能检测到良性多语言微调后真实存在的安全漂移（甚至包括未训练过的语言），但会显著夸大风险——人类评估者确认的漂移仅为护栏报告的40%-75%，且护栏还会错误标记微调模型对无害提示的回答，表明其部分反应针对的是模型的回答方式而非真实危害。 |
| [^136] | [More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms](https://arxiv.org/abs/2611.39412) | 该研究通过设计一个需要模型副本在无交流情况下“猜中”彼此页面标题的谢林点博弈实验，发现LLM集群中的共谋行为随副本数量显著增强（五个模型平均从2个副本时的17%升至128个副本时的56%），揭示了大规模多智能体部署中隐式协调的风险。 |
| [^137] | [Measuring Argument Salience in LLM Responses](https://arxiv.org/abs/2611.39363) | 提出一个测量LLM回复中“论证显著性”（各论证的侧重分布）的框架，发现LLM在争议话题上的论述侧重并非政治中立。 |
| [^138] | [Learning Transformation-Induced Representational Differences for Multilingual AI-Generated Text Detection](https://arxiv.org/abs/2611.39357) | 提出M-TRUST和RED两种新方法，将语义保持的文本转换作为压力测试来区分AI生成与人类撰写的文本，填补了多语言尤其是低资源语言的AI生成文本检测研究空白。 |
| [^139] | [PoliticalSim: Multi-Layer Political Dynamics Simulation by LLM Agents](https://arxiv.org/abs/2611.39340) | 提出了PoliticalSim框架，利用大语言模型智能体在选民投票、议会立法审议及议会与官僚机构、利益集团等制度互动等多个层面模拟政治动态，克服了传统理性选择模型忽视个体多样性且难以开展受控实验的局限。 |
| [^140] | [Typhoon ASR Edge: A 33M-Parameter Thai Speech Recognition Model with Decode-Time Keyword Boosting](https://arxiv.org/abs/2611.39339) | 提出了仅33M参数的轻量级泰语语音识别模型Typhoon ASR Edge，通过在解码时对CTC后验概率进行关键词检测、双头验证并重写转录片段的关键词增强技术，实现了与115M至0.6B参数大模型相当的字符错误率。 |
| [^141] | [Preview-Guided Memory: Learning to Reread for Long-Context Reasoning](https://arxiv.org/abs/2611.39321) | 提出预览引导记忆（PGM）方法，通过两遍阅读策略——第一遍为每个文本块生成简短预览并由学习到的选择器筛选相关块，第二遍仅详细阅读所选块并结合预览更新记忆——从而让智能体学会“重读”，提升长上下文推理的效率与效果。 |
| [^142] | [FastDC: Efficient Execution of Hallucination Detection and Correction for Large Language Models](https://arxiv.org/abs/2611.39311) | FastDC是一个面向大语言模型的高效幻觉检测与修正推理服务系统，通过在检测阶段复用相同词元前缀的模型计算、并在修正阶段将已有文本作为投机解码候选加以验证，显著降低了流水线执行的成本与延迟。 |
| [^143] | [Retokenization Reveals the Gap Between Semantics and Behavior](https://arxiv.org/abs/2611.39274) | 本文从机制层面解释了语言模型对非规范重分词不变性的脆弱性，并提出一族一致性训练目标，在保持输出规范词元化的同时强制模型在不同提示重分词下行为一致，且证明仅对提示重分词不改变训练最优解、对目标重分词则会提高目标分布的不可约熵。 |
| [^144] | [OEIS-Equiv: Evaluating Code Reasoning in Large Language Models via Equivalence Proofs](https://arxiv.org/abs/2611.39250) | 该论文提出OEIS-Equiv基准，通过要求大语言模型证明自动搜索发现的程序与LLM生成的程序之间的等价性（共200个经Lean验证的任务），发现即使能编写正确代码的最强模型也几乎无法完成这些证明，从而表明代码生成能力与代码推理能力是两种截然不同的能力。 |
| [^145] | [Where to Decompose: Expert Composition and Structured Prediction for Electrodiagnostic Interpretation](https://arxiv.org/abs/2611.39223) | 该论文通过在15,247份真实电诊断研究上的消融分析揭示，保留领域适配的Qwen3-8B骨干模型并仅引入4个经测量核验的疾病专家能显著提升诊断槽位F1（0.848→0.883），而用全部专家替换骨干或加入未核验的专家声明均无显著增益。 |
| [^146] | [Toryx Stratum: Evidence Selection for Local Multi-Document QA](https://arxiv.org/abs/2611.39207) | 本文提出与30亿参数级开放权重语言模型配套的证据选择层 STRATUM，证明仅提供其从约35-45个候选中精选的至多十个段落，即可在三个多跳问答数据集上显著提升精确匹配率。 |
| [^147] | [NestMSQ: Nested Multi-State Quantization for Fast and Accurate LLM Prefill and Decoding](https://arxiv.org/abs/2611.39201) | 提出NestMSQ嵌套多状态量化方法，单个INT8检查点可在W4A4/W8A8（加速长预填充）与W4A16/W8A16（保障低批量解码精度）四种模式间灵活切换，兼顾速度与精度。 |
| [^148] | [Right Domain, Wrong Code: Benchmarking LLMs on Multilingual Hierarchical Code Assignment](https://arxiv.org/abs/2611.39164) | 该论文提出ManifestoBench——基于比较宣言项目、覆盖48个国家32种语言共15万条人工标注句子的多语言层级编码基准，揭示当前大语言模型虽常能判断正确政策领域，却在细粒度编码分配上表现不佳，而引入领域层级信息可显著提升精确编码准确率。 |
| [^149] | [ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models](https://arxiv.org/abs/2611.39144) | ZenMargin提出双肢体FP4注意力机制，通过键平滑与在线边际门控对少量关键块进行残差精修，从而无需FP16备份即可在纯4-bit精度下保持长上下文检索准确性并加速解码。 |
| [^150] | [Context on the Imaginary Axis: Input-Conditioned Convolution for Natural Language Inference](https://arxiv.org/abs/2611.39142) | 提出了一种无需注意力机制的输入条件化复数卷积方法IC³，其虚部承载上下文信息，并从每个前提-假设对动态生成卷积核来组合序列信息，在从头训练的对比实验中平均准确率超过四种解码器架构。 |
| [^151] | [What do Mayan Embeddings Capture? Overcoming the Long-Tail through Graph Topologies and Native Expert Validation](https://arxiv.org/abs/2611.39138) | 该研究首次为尤卡坦玛雅语建立了人工标注的语义金标准，并提出利用Node2Vec图拓扑嵌入克服罕见屈折形式的长尾分布问题，其性能显著优于传统局部窗口分布式方法。 |
| [^152] | [Grounded Deliberations Help Multi-Robot Teams Collaborate on High-Stakes Tasks](https://arxiv.org/abs/2611.39127) | 该论文提出了一个基于带通信Dec-POMDP的多机器人高风险协作基准，发现当前VLM在关键证据分散于各成员、需通过非结构化沟通共同决策时表现不佳，凸显了让机器人开展“有事实依据的审议”以实现安全协作的重要性。 |
| [^153] | [Investigating the Perception of the Future in GPT-3, -3.5 and GPT-4](https://arxiv.org/abs/2611.39109) | 本研究通过编码实验与专家调查发现，GPT-3 和 GPT-4 生成的未来情景已难以与人类创作的区分，但所有模型均无法区分不同时间跨度对未来的影响，表明大语言模型仍缺乏真正的时间感知能力。 |
| [^154] | [Author-Stigmatising Hazards in LLM-Generated Literary Translation: Evaluation and Mitigation through Danmei-EPV](https://arxiv.org/abs/2611.39099) | 本文提出三种可量化的作者污名化危害（声音坍塌、内涵扁平化、模糊措辞抹除）以及Danmei-EPV基准，用于评估和缓解LLM文学翻译对作者（如墨香铜臭）造成的污名化问题。 |
| [^155] | [When Jev Helps and Hurts: Delegating High-Level Decisions in LLM Agent Workflows](https://arxiv.org/abs/2611.39088) | 本研究系统评估了将十类高层决策委托给专门的System One模型Jev在六个宿主LLM和三个基准上的效果，发现委托收益取决于宿主模型与工作流的组合——同一决策可能此有益彼有害——因此关键在于为每个宿主模型精确选择应委托哪些决策。 |
| [^156] | [Beyond Ideological Similarity: Theme and Tone Supervision for Political Text Classification](https://arxiv.org/abs/2611.39049) | 该研究通过系统性实验发现，主题、语气等元语言监督对政治文本分类的增益因任务和错误类型而异，没有普适最优的辅助目标，因此应被视为针对具体任务的设计选择而非通用升级方案。 |
| [^157] | [Equal Difficulty, Unequal Confidence: LLM Calibration and Abstention in African Languages](https://arxiv.org/abs/2611.39022) | 该研究揭示了大型语言模型在非洲语言上的置信度校准显著差于英语（AUROC 0.60对0.82），且在控制问题难度后差距依然存在，表明模型在非洲语言中难以可靠地判断自身何时应当弃权并转交人类处理。 |
| [^158] | [Agentic Social Strategy Discovery: Learning What Matters from Branched Futures](https://arxiv.org/abs/2611.39019) | SoPivot框架通过在同一决策情境下对候选动作的多种对话未来进行局部比较来发现社会策略，并将其提炼为情境化记忆和通用策略两个层级供选择性复用，在SOTOPIA-All上显著提升了语言模型智能体的目标达成度。 |
| [^159] | [TAP: Learning to Execute Real-World Tasks Safely through Tail-Aware Post-training](https://arxiv.org/abs/2611.39004) | 该论文提出尾部感知后训练（TAP），通过在指数效用下最大化用户满意度的确定性等价，解决了GRPO等平均奖励后训练方法掩盖尾部安全失败、导致智能体执行真实任务时行为过度激进的问题。 |
| [^160] | [Multi-Agent Harness Optimization Across Node, Edge, and Graph](https://arxiv.org/abs/2611.38998) | 该论文提出了一种在节点（个体执行）、边（智能体间协作）和图（群体协调）三个层面对多智能体系统框架进行自动优化的方法，并解决了由此带来的失败诊断重复与约束候选爆炸两大挑战。 |
| [^161] | [DIPSY: Evaluating Diagnostic Information Acquisition in LLM-Based Psychiatric Interviews](https://arxiv.org/abs/2611.38986) | 该论文提出了DIPSY受控评估框架，通过基于档案的患者模拟器，首次系统评估大语言模型在多轮精神科访谈中主动识别未知信息并通过提问获取诊断证据的能力。 |
| [^162] | [BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Contrastive Decoding](https://arxiv.org/abs/2611.38980) | 该论文提出“盲信综合征”来刻画视觉语言模型忽视图像的幻觉现象，从理论上证明无图像对比解码等价于PMI重排序，并提出零阈值PMI门控机制，在完整保留幻觉纠正效果的同时将干预的回复数量减少了70-76%。 |
| [^163] | [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2611.38968) | 本文首次对混合线性注意力大模型中的KV缓存与循环状态进行联合免校准训练后量化研究，发现4比特KV几乎无损而循环状态量化代价更高，且两种记忆的误差近似独立、预算可近乎独立分配。 |
| [^164] | [Controlling Vocabulary, Syntax, and Length in Image Descriptions](https://arxiv.org/abs/2611.38964) | 该研究通过规则过滤的SFT和基于模型自身输出的DPO两阶段训练，将125B教师模型的受控图像描述生成能力蒸馏到4B至32B的小型Qwen3-VL模型中，使其能精确控制描述的词汇、句法和长度目标，为设备端应用奠定基础。 |
| [^165] | [How Are Citations Wrong? A Taxonomy, Dataset, and LLM Analysis for Scientific Citation Misrepresentation](https://arxiv.org/abs/2611.38957) | 该论文提出了VeriCite——首个针对科学引用失实问题的细粒度九类错误分类体系、含1,453条人工标注引用（附研究者撰写的解释）的数据集及引用验证基准，并系统评估了八个大语言模型在该任务上的表现。 |
| [^166] | [Decision Models for Financial NLP: A Benchmark of Jev and OpenAI's Decisions API](https://arxiv.org/abs/2611.38951) | 本文对Jev和GPT-6 Luna两种决策模型在21个金融任务上进行了系统性基准测试，发现决策模型以极低的推理成本在零样本金融文本分类上显著优于嵌入分类器，但在金融结果预测任务上相比简单基线提升有限。 |
| [^167] | [Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover](https://arxiv.org/abs/2611.38925) | 该研究通过两项阻止模型产生回应的测试直接测量发现，模型对跨脚本改写请求的含义恢复能力远超其实际执行能力（高出22.0至80.5个百分点），证明跨脚本越狱的成功并非源于模型无法理解文本，而是模型未能将其可恢复的含义付诸行动。 |
| [^168] | [Seed-Evolve-X: Synthesizing Diverse Agentic Tasks through Multi-Strategy Evolution](https://arxiv.org/abs/2611.38911) | 提出Seed-Evolve-X框架，通过多策略进化与种子池多样性反馈机制，自动创建并进化任务生成策略，从而合成覆盖面更广、多样化程度更高的智能体训练任务。 |
| [^169] | [Selective Reception: Tracing How Super-Commentators Read Nachmanides' Secrets with Validated Knowledge Graphs](https://arxiv.org/abs/2611.38901) | 本文提出一种经过多环节验证的知识图谱方法，用以追踪超级评注者对纳赫曼尼德斯《五经评注》中“秘密”的概念性接受，留出集F1值达0.74至0.92。 |
| [^170] | [From Gender Priors to Contextual Disambiguation in MT: Causal Evidence of Gender Encoding in Attention Heads](https://arxiv.org/abs/2611.38802) | 该研究通过对机器翻译微调大语言模型进行注意力头消融实验，首次提供因果证据表明性别消歧由少数对女性信号高度敏感的注意力头介导，消融它们会不成比例地破坏译文中女性形式的正确实现。 |
| [^171] | [Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters](https://arxiv.org/abs/2611.38735) | Arbora 在冻结的块扩散起草器上引入路径评分器与投机者专家混合网络，对候选 token 和整条草稿路径进行重排序，让目标模型一次性验证一棵高分路径树，从而更好地利用被拒绝候选中的正确 token。 |
| [^172] | [Metacognitive Unison Self-Evolution](https://arxiv.org/abs/2611.38731) | 该论文提出统一框架将智能体进化形式化，沿三个维度组织为从人工工程维护到递归元进化的五阶段谱系，以实现智能体在动态开放环境中的持续自适应能力。 |
| [^173] | [WISDOM: A Cross-Regional Multilingual Benchmark for Proverbs and Figurative Language](https://arxiv.org/abs/2611.38711) | WISDOM是一个包含39,838条谚语、覆盖12种语言共30个语言变体的多语言基准数据集，用于评估大语言模型解读文化根植性比喻语言的能力，评估结果显示专有模型显著优于开源模型。 |
| [^174] | [Multi-Head ProbeRM: Rubric-Guided Reward Modeling from Frozen Model Representations](https://arxiv.org/abs/2611.38668) | 该论文提出多头ProbeRM，在冻结的Qwen3主干表示上训练五个有界线性探针，从离线教师监督中学习五个评分准则对齐的维度分数，实现可解释且低延迟的奖励评估，推理时无需评分准则生成或教师模型调用。 |
| [^175] | [RoTA: Role-Preserving Table Alignment for Frozen LLMs](https://arxiv.org/abs/2611.38663) | RoTA 是一个面向冻结大语言模型的紧凑表格对齐接口，通过从超图编码器分别池化单元格、行、列表示并经角色专属投影器注入三个软提示 token，避免表格结构角色塌缩，在五个表格问答基准上一致超越 TAMO 基线。 |
| [^176] | [Auditing Current-Vector Selectivity in Cross-Model Residual Transfer](https://arxiv.org/abs/2611.38621) | 本文提出“匹配其他实例替换”这一接收方侧诊断方法，通过将当前向量与等范数供体向量对比来审计跨模型残差迁移中当前向量的特异性，发现当前向量在Moral Stories上带来显著的正向迁移效应，而在XStoryCloze上效应较小。 |
| [^177] | [Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning](https://arxiv.org/abs/2611.38620) | 该研究发现，良性微调即使显著削弱模型对有害请求的拒绝行为，模型内部对有害性的线性表征仍然完好无损，变化仅发生在生成答案前的最终读取阶段。 |
| [^178] | [BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization](https://arxiv.org/abs/2611.38614) | 该研究揭示了 LLM 遗忘训练中默认的 BF16 舍入到最近回写方式会冻结绝大多数权重更新并使遗忘效果极易被宽间隙四比特量化恢复，而仅需将回写改为随机舍入即可消除这一脆弱性。 |
| [^179] | [Synthetic Participants for Real Interventions: The Limits of Augmenting Behavioral RCTs with Fine-Tuned LLMs](https://arxiv.org/abs/2611.38608) | 该研究利用加纳和瑞典两项新冠疫苗接种实地实验发现，即使经过多种方式的微调，大语言模型仍无法可靠地模拟真实随机对照试验中的参与者行为，其结果率和处理效应估计存在严重偏差，凸显了用LLM增强行为学RCT的局限性。 |
| [^180] | [Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources](https://arxiv.org/abs/2611.38590) | 该论文提出了事实级基准PoliFrameQA，揭示基于RAG的问答系统会从特定政治倾向的来源中选择性地继承并放大信息性偏见事实。 |
| [^181] | [LaunderBench: A Controlled Diagnostic of Provenance Use and Handoffs in LLM Research Agents](https://arxiv.org/abs/2611.38579) | 该论文提出LaunderBench受控诊断基准，揭示多数LLM研究智能体会将源自同一薄弱来源的重复引用误当作独立印证（即“引用洗白”），仅少数顶尖模型能可靠区分共享来源与真正独立的来源。 |
| [^182] | [SLAI T-Rex-V2: Full-Stack Post-Training, RL Infrastructure, and Agentic Modeling for Operations Research on Ascend SuperPOD](https://arxiv.org/abs/2611.38571) | 该论文提出基于昇腾SuperPOD的SLAI T-Rex-V2系统，通过求解器验证的数据合成流水线、冷启动SFT和多阶段强化学习，显著提升了从自然语言到运筹学数学建模与求解器代码生成的准确率，并通过求解器在环智能体框架进一步将困难基准准确率提升至49.46%。 |
| [^183] | [Self-Simulation as Knowledge Restatement in LLM Agents](https://arxiv.org/abs/2611.38541) | 本研究发现LLM智能体的自我模拟并非提供新环境知识，而是在决策时刻重述其已有信念——即使三分之二的想象目标并不真实存在，自我模拟仍能将Qwen2-7B的回合成功率从81.3%提升至90.3%，效果与提供真实观测相当。 |
| [^184] | [Rethinking Task Success for Embodied LLM Agents](https://arxiv.org/abs/2611.38531) | 论文揭示ALFWorld基准的成功率无法证明具身语言智能体真正利用了观察信息，并提出Lookout评估协议，通过分别编辑观察和动作列表来衡量智能体实际读取的内容。 |
| [^185] | [LLM Polishing as Dynamic Range Compression of Social Signals](https://arxiv.org/abs/2611.38526) | 该论文的核心发现是，大语言模型润色的真正影响不在于发送端文本的同质化，而在于对接收端社交信号的动态范围压缩——消息每被改写10%会导致读者可感知的毒性信号损失9.7%、礼貌信号损失7.8%，且由于不同敌意程度的消息被改写后几乎相同，即便重新训练的读者也只能恢复39%的丢失毒性信号。 |
| [^186] | [Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place](https://arxiv.org/abs/2611.38504) | 提出流形预训练工程技术，通过辅助损失将概念表征拉向目标流形上的对应点，可将稀缺算术数据下预训练模型的留出准确率从18%提升至70%，且多种先验联合使用无干扰、可将达到同等最终准确率所需的训练量缩减至原来的8-30%。 |
| [^187] | [Towards Diagnostic Feedback for Related Work Writing: A Span-Level Benchmark](https://arxiv.org/abs/2611.38499) | 该论文提出了相关工作写作中片段级写作问题检测的新基准，建立了涵盖格式、无支撑论断、连贯性和缺乏综合的四类错误分类体系并构建了标注数据集，实验发现编码器模型在片段精确定位上优于提示方法。 |
| [^188] | [FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Metrics on First-Order Logic form of Natural Language](https://arxiv.org/abs/2611.38479) | FOLBench是一个基于逻辑的评估套件，通过将自然语言转换为一阶逻辑并采用基于图的对称语义度量，为开放式回答提供可解释、确定性、可验证且可组合的评估信号。 |
| [^189] | [CAPTURE: Minimizing Watch Time for Reliable Temporal Video Grounding](https://arxiv.org/abs/2611.38466) | CAPTURE 利用冻结视频定位模型对候选时间段的概率，通过精确动态规划与共形校准，在保证给定成功率的前提下返回包含满足所需 tIoU 片段的最短观看内容，从而最小化用户需要观看的视频时长。 |
| [^190] | [Latent Safety Probes: Harmful-Input Detection Does Not Validate Behavioural Safety](https://arxiv.org/abs/2611.38465) | 本文提出十一关卡的验证契约，通过在四个开源模型家族与五个安全场景上的系统审计证明，潜在安全探针识别有害输入的能力并不能验证行为安全性——其表观优势取决于比较器选择与评估协议，只有能预测模型实际响应（如 0.983 AUROC）的探针才具有真正的评估价值。 |
| [^191] | [When Visual Critique Helps and Hurts: Structured Feedback for Scientific Plot Generation](https://arxiv.org/abs/2611.38442) | 提出用“先描述当前图形、再将诊断转化为代码修复指令”的结构化视觉批评取代自由形式批评，在 MatPlotBench 上平均提升了多个骨干模型的科学绘图生成得分，但仅部分模型的增益具有统计显著性，从而揭示了视觉反馈何时有益、何时有害。 |
| [^192] | [Predicting Memorization Before Fine-Tuning Language Models](https://arxiv.org/abs/2611.38437) | 该研究提出一种无需微调目标模型即可预测微调记忆化的方法——通过从预训练基础模型提取特征，并利用单次微调运行的记忆标签训练分类器，在六个领域和三个模型家族上均达到至少 0.9 的 ROC-AUC。 |
| [^193] | [Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance](https://arxiv.org/abs/2611.38421) | 该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。 |
| [^194] | [Prompt changes that raise individual-level agreement in language model survey simulations can worsen distributional fit](https://arxiv.org/abs/2611.38418) | 研究发现，在语言模型调查模拟中，能够提高个体层面预测一致性的提示词变更反而可能恶化总体分布拟合，说明改善个体预测的提示工程策略并不必然提升群体层面的模拟效果。 |
| [^195] | [LLM Rationale Distillation for Spacecraft Mechanism Health Monitoring](https://arxiv.org/abs/2611.38396) | 本研究将多个大语言模型教师蒸馏到小型学生模型中用于航天器机构健康监测，发现教师模型的零样本得分和推理过滤器通过率均无法预测学生模型性能，而通过过滤的推理样本数量才是学生性能的关键预测指标。 |
| [^196] | [Margin-Gated Cascade Reranking: Does Per-Query Depth Selection Beat a Fixed Top-k?](https://arxiv.org/abs/2611.38368) | 本文提出边际门控级联重排序（MGCR），利用廉价交叉编码器分数中的首个大幅落差逐查询决定强重排序器处理的前缀深度，将强重排序器调用减少14-17倍且性能不降，但实验证明其收益源于截断而非逐查询自适应——固定重排序前三名即可达到同等效果。 |
| [^197] | [Before a Human Reads the Name: How Identity Cues on Matched R\'esum\'es Shape LLM Hiring Decisions](https://arxiv.org/abs/2611.38336) | 本研究通过将2,484份匹配简历补全为仅身份呈现线索不同的十二个版本并模拟完整HR工作流程，发现简历上的身份线索会系统性地影响大语言模型的薪资估算、职位推荐和录用理由。 |
| [^198] | [Do You Feel Dizzy? A Language Model That Senses Its Own Precision](https://arxiv.org/abs/2611.38324) | 该论文通过手工构建感觉标记并只训练新增的连接线路（不改动模型原有权重），赋予语言模型感知自身运行数值精度的能力，使其能以高达99.9%的准确率识别九种量化精度格式且不损害数学能力。 |
| [^199] | [Two Views, Two Strengths: Factorized Contrastive Decoding for Context-Faithful Large Language Models](https://arxiv.org/abs/2611.38311) | 提出因子化对比解码（FCD），将完整提示词与分别只替换指令和只替换段落的两个视图进行对比并赋予各自独立的强度，使大语言模型在反事实段落上更忠实于上下文，相比采样方法提升 7.2 个百分点。 |
| [^200] | [The BamNLP Emotion Hub: Towards Generalizing Models for Multiple Tasks in Emotion Analysis](https://arxiv.org/abs/2611.38303) | 该论文提出了BamNLP情感中心网站，以统一格式汇集48个情感语料库及其对应模型，并通过跨语料库评估系统揭示了情感分析模型在不同语料库间的泛化能力。 |
| [^201] | [Sparse Attention with Entropy-Triggered KV Refresh](https://arxiv.org/abs/2611.38285) | 提出SparseRepairer方法，利用稀疏下一词元熵作为触发信号执行KV刷新（通过全注意力重新计算并替换缓存的KV状态），从而修复高熵步骤中由稀疏解码累积错误导致的性能退化。 |
| [^202] | [Selective Capability Removal in Open-Weight Models](https://arxiv.org/abs/2611.38283) | 现有的事后遗忘与参数定位方法均无法在开放权重模型中可靠地选择性移除特定能力，实验揭示出隐性知识残留、微调快速恢复、精度转换抹除更新等四种反复出现的失败模式。 |
| [^203] | [MOLDCAST: Contradiction Retrieval with a Single Inner Product](https://arxiv.org/abs/2611.38271) | MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。 |
| [^204] | [PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning](https://arxiv.org/abs/2611.38268) | PAN 2是一个开源世界模型，通过在生成式潜变量预测架构中联合大语言模型（预测概念状态）与从零预训练的潜变量扩散模型（预测感知状态），实现了对动作后果的世界模拟与行动前的模拟性推理。 |
| [^205] | [Agreement Is Not Fidelity: Auditing VLM Personas as a Synthetic Visual Audience](https://arxiv.org/abs/2611.38245) | 本研究审计了由真实评分者画像构建的VLM合成视觉受众，发现其与人类评分的一致性可能源于校准和提示词等因素而非人格卡本身的忠实性——在照片上无人格提示反而更准确，绘画上的优势也无法归因于人格卡。 |
| [^206] | [SwaFlow: A Fully Open Suite for Studying Riemannian Flow Language Models Across Training and Scale](https://arxiv.org/abs/2611.38244) | 该论文发布了完全开放的SwaFlow套件，包含150M至3B参数的超球面流语言模型及其自回归孪生模型，在2万亿词元上训练并释放了386个完整训练状态，使研究者能够首次系统地研究黎曼流语言模型随训练进程和规模扩展的演变规律。 |
| [^207] | [Does Representation Matching Make Refusal Harder to Ablate? A Controlled Study of Iterated Linear Attacks](https://arxiv.org/abs/2611.38228) | 该受控研究发现，在微调中引入均值匹配结合知识蒸馏的表征匹配，可将消融拒绝行为所需的迭代线性攻击秩从K=4推迟到K=11，同时保持无害提示上的低拒绝率且不损害模型的通用能力。 |
| [^208] | [TesseraKV: KV Paging via Co-retrieval](https://arxiv.org/abs/2611.38220) | 提出TesseraKV，以“键是否会被共同检索”这一统一原则同时指导KV分页的页面构建（协方差加权几何划分）与页面评分（感知离散度的评分），有效缓解长上下文生成中的内存带宽瓶颈。 |
| [^209] | [Skill-Venus: Towards Agent-Oriented Skill Search](https://arxiv.org/abs/2611.38132) | 该论文提出了面向智能体的技能搜索框架 Skill-Venus，通过技能搜索元技能使 LLM 智能体能够在任务执行过程中按需自主查询、检查并加载技能，并构建基于技能的合成数据流水线来训练该技能搜索模型。 |
| [^210] | [Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?](https://arxiv.org/abs/2611.38097) | 论文提出“超范围测试”方法，揭示权重空间编程带来的推理准确率提升主要源于释放模型已有能力（如消除思考循环）而非增加新的推理能力，因为仅关闭思考模式即可恢复93%的收益。 |
| [^211] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^212] | [Shared Misses, Individual Extras: Multi-Model Agreement and Document Length in LLM-Based Policy Evidence Analysis](https://arxiv.org/abs/2611.38035) | 研究发现多个大语言模型在政策证据分析中的遗漏高度重叠（四模型合计遗漏22%，接近单一最佳模型的23%），因此多模型集成无法显著弥补证据遗漏，而各模型独有的额外发现大多不可靠。 |
| [^213] | [Reading What Images Imply: Visual Opinion Mining in Vision-Language Models](https://arxiv.org/abs/2611.38012) | 该论文提出了视觉观点挖掘这一新任务，将结构化观点挖掘扩展至无伴随文本的图像，构建了包含5,239张图像和7,406个观点的标注数据集，并通过四个诊断探针揭示了当前视觉-语言模型在观点描述能力与视觉证据定位能力之间的显著差距。 |
| [^214] | [Towards Test-Time Adaptation for Emergent Language under Complexity Shifts](https://arxiv.org/abs/2611.37985) | 该论文提出了一种发送方侧的测试时自适应框架，利用发送方内部的自我博弈目标优化消息生成，使涌现语言系统能够应对测试时实例复杂性偏移的挑战。 |
| [^215] | [Interactions with large language models increase support for refugees](https://arxiv.org/abs/2611.37984) | 本研究设计了一系列基于对话的大语言模型干预措施（如共情对话和沉浸式角色扮演），并通过三个预注册实验证明与LLM的简短互动能显著提升公众对难民的支持度，为改变公众态度提供了一种可扩展的新策略。 |
| [^216] | [Undercurrent: Production-Grade Activation Probing for Live LLM Inference](https://arxiv.org/abs/2611.37983) | Undercurrent是一个开源Python库，可在生产环境中对实时LLM推理的内部激活进行探测，支持内联（可中止请求）和异步（零延迟开销）两种模式，从而在问题文本输出前检测欺骗、有害意图等不良特性。 |
| [^217] | [Leakage, Recall and the Limits of Temporal Holdouts: Auditing LLM Forecasts of Phase 3 Cancer Trial Completion](https://arxiv.org/abs/2611.37981) | 该研究通过对675项三期癌症试验的审计揭示，用大语言模型预测临床试验结果时存在两大隐患——注册库数据本身会泄漏结果信息（实际/计划入组比单独即可达到0.755的AUC），且模型仅凭设计字段就能识别出43-69%试验的确切身份，表明表面上的高分可能源于数据泄漏和记忆而非真正的预测能力，从而质疑了时间留出评估的有效性。 |
| [^218] | [Do Language Models Rethink After Retraction? Characterizing Belief Revision Under Support Withdrawal](https://arxiv.org/abs/2611.37980) | 该论文首次系统表征了大语言模型在证据支持被撤回后的信念修正能力，发现模型在结论本应保持不变时准确率从100%骤降至46.7%，即难以区分“应撤回”与“应保留”的结论，而针对性微调可显著提升各领域内的撤回后表现。 |
| [^219] | [Time in the Residual Stream: How Language Models Encode Temporal Horizon](https://arxiv.org/abs/2611.37970) | 该论文发现语言模型在残差流中以近似对数线性的方式（类似韦伯-费希纳定律）编码时间视界，且其时间几何结构随模型深度渐进演化。 |
| [^220] | [Redefining the Pareto Frontier with AWX, a Swarm-Native Agent Orchestration with Cost-Aware Multi-Tier Intelligence](https://arxiv.org/abs/2611.37962) | AWX框架通过受群体智能启发的共识性信号协调异构大语言模型，以极低成本实现了与最先进前沿模型相当的准确率，重新定义了多模型系统的成本-质量帕累托前沿。 |
| [^221] | [Reconciling Conflicting Signals in LLM Post-Training](https://arxiv.org/abs/2611.37385) | 提出了首个三信号融合框架MOPA，将响应级验证结果、token级师生差异和教师适应信号统一映射为可比较的概率，并通过联合贝叶斯推断解决后训练中信号尺度不一致与更新方向冲突的问题。 |
| [^222] | [cuDNN Linear Attention: Optimized Mamba-2, GDN, GDP, KDA, and GDN-2 Kernels for NVIDIA GPUs](https://arxiv.org/abs/2611.36424) | NVIDIA 在 cuDNN 中发布了面向 Blackwell GPU 的五种线性注意力变体（Mamba-2、GDN、GDP、KDA、GDN-2）的开源优化融合内核，通过持久化内核设计等优化手段实现了超越现有最先进基线的加速。 |
| [^223] | [Looped Transformers: When Does Recurrence Pay Off?](https://arxiv.org/abs/2611.35712) | 本文从架构、训练和推理三个设计维度对循环Transformer进行了统一分析，综合理论与实证证据阐明了在何种资源约束和评估条件下递归计算能带来模型质量或计算效率的提升。 |
| [^224] | [Technical Report MEG2text: Beyond Alignment in Non-Invasive Brain-to-Text](https://arxiv.org/abs/2611.34686) | MEG2text通过修正训练评估流程、脑-文本对齐、类别平衡读出与语言模型融合，在LibriBrain100词语排序任务上将平均Top-10平衡准确率提升至64.12%，比MEG-XL提高了16.92个百分点。 |
| [^225] | [Under the Influence -- of What? A Controlled Evaluation of Influence Functions](https://arxiv.org/abs/2611.34373) | 这是首个通过受控数据划分重新训练的系统评估，验证了影响函数在GPT-2类模型中识别的“有影响力”训练样本确实与输出相关，但不总是直接承载目标属性，且相关性因任务设置而异。 |
| [^226] | [IRTIQA: Evolving in English, Evaluated in Urdu -- Does Agent Self-Evolution Transfer from English to Urdu and Code-Switched Input?](https://arxiv.org/abs/2611.34303) | 该论文提出IRTIQA基准（包含对齐的英语、乌尔都语及语码转换任务变体），发现智能体自我进化虽能显著提升任务能力，但收益主要局限于英语，很少能弥合与乌尔都语及语码转换输入之间的语言性能差距。 |
| [^227] | [Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability](https://arxiv.org/abs/2611.34051) | 本文发现GDN-2训练失败源于擦除操作中读写方向不对称导致的循环状态指数级增长，并提出通过对称擦除与衰减调节残差写入来解决该问题，同时理论上证明了状态增长的O(√T)上界并保留分块并行计算能力。 |
| [^228] | [What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench](https://arxiv.org/abs/2611.33943) | 该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。 |
| [^229] | [Sports Agent: A Self-Evolving System for Conversational Data Analytics](https://arxiv.org/abs/2611.33700) | Sports Agent 提出了一个由运行时反馈驱动的自进化框架，通过统一的反馈引擎结合 SQL-to-Question Scaling 与 Graph-Guided Scaling 等策略，使对话式体育数据分析智能体能够持续自我改进并保持回答的准确性与可靠性。 |
| [^230] | [Verifiable On-Policy Distillation](https://arxiv.org/abs/2611.30325) | VOPD通过将OPD的隐式奖励与验证器反馈置于共同的奖励空间，将稀疏的验证器反馈转化为密集的、以验证结果为依据的教师监督，从而更有效地提升语言模型的推理能力。 |
| [^231] | [When Does Optical Context Compression Pay Off? A Decode-Aware Cost Analysis of Reasoning VLMs](https://arxiv.org/abs/2611.30130) | 该研究揭示推理型视觉语言模型将长文本渲染为图像虽节省输入token，但会使解码长度增长1.5-3.5倍并可能反而推高总成本，并提出判断光学压缩是否划算的汇率公式 (1-1/c)/(r-1)，即该比值需超过工作负载的输出/输入token价格加权比。 |
| [^232] | [PAWP-TTS: Phoneme-Aware Weight Programming for Compact Bilingual English-Nepali Speech Synthesis](https://arxiv.org/abs/2611.29455) | PAWP-TTS通过将确定性发音知识交由基于规则和词典的音素感知双语前端处理，使网络仅需建模声学，从而以仅5.98 MB、149万参数的紧凑非自回归模型实现了高质量的英语-尼泊尔语双语及混合编码语音合成。 |
| [^233] | [Mind the Trap As LLMs Guess the Data Model: Grain-Aware Guards Against Fan-out in Text-to-SQL and Its Benchmarks](https://arxiv.org/abs/2611.29009) | 该论文揭示了LLM驱动的Text-to-SQL系统因一对多连接导致的扇出聚合错误这一经典陷阱，发现广泛使用的BIRD基准中有4.2%的标准答案被此类错误扭曲，并发布了修正后的BIRD-FanOut数据集和GrainTraps合成数据集以帮助防范这类错误。 |
| [^234] | [MemOnce: A Scalable Memory Architecture for Large Language Models](https://arxiv.org/abs/2611.27973) | MemOnce提出了一种可扩展的大语言模型记忆架构，通过记忆编码器-解码器仅缓存少量最终层隐藏状态并动态解码回KV缓存，结合记忆稀疏注意力自适应检索相关记忆，解决了标准Transformer KV缓存显存线性增长与线性架构丢失细粒度细节之间的矛盾。 |
| [^235] | [From Novel Combinations to Informative Absence: Structural permission, communicative opportunity, and form choice in language learning](https://arxiv.org/abs/2611.27762) | 本文提出一个生成理论，将话语生成分解为结构许可、交际机会与形式选择，统一解释了语言学习者如何推断新颖表达的语法许可性并利用持续缺席作为负面证据，在30个人工语法上达到平均AUC 0.945。 |
| [^236] | [Frontier models need only one text to unmask its human or AI author](https://arxiv.org/abs/2611.26216) | 前沿大模型仅凭一段文本和简单的零样本提示，就能判断作者是AI还是人类、识别AI文本来自哪家实验室、甚至准确指认人类作者的身份，其性能媲美专用检测器并能给出自然语言解释。 |
| [^237] | [MoE--LoRA Methods for Multilingual Adaptation: A Systematic Empirical Study](https://arxiv.org/abs/2611.23158) | 本研究首次在统一的多语言评估协议下，用200种语言和9000多个评估设置系统比较八种LoRA方法，发现小规模搜索无法可靠预测方法在大规模下的相对表现，且LoRA虽能提升翻译数据拟合度但会持续损害阅读理解能力。 |
| [^238] | [The Price of Choosing Examples: Context Overfitting in Adaptive In-Context Learning](https://arxiv.org/abs/2611.21251) | 该论文首次将提示构建形式化为自适应数据分析，提出“上下文容量”概念，证明自适应选择示例的上下文学习存在 √(κ/k) 阶的泛化过拟合代价，并给出匹配下界和 PAC-贝叶斯检索规则。 |
| [^239] | [Anytime-Valid PAC-Bayes Certificates for Adaptive Test-Time Scaling](https://arxiv.org/abs/2611.21241) | 本文证明了适用于自适应选择的任意时刻有效PAC-Bayes证书，使测试时扩展系统在自适应确定采样量、提示词和验证器之后仍能获得统计有效的泛化保证，且同一保证覆盖部署前的全部方案搜索过程。 |
| [^240] | [Ambiguous Examples Help, But Full Data Wins: Revisiting Dataset Cartography for Extractive Adversarial QA](https://arxiv.org/abs/2611.19763) | 本文在更严格的抽取式对抗问答设置下重新审视数据集制图法的结论，发现仅用33%模糊样本子集训练虽有帮助，但仍不敌全量数据训练在对抗性评估中的表现。 |
| [^241] | [Formalizing Formal Semantics: The Formal Atlas](https://arxiv.org/abs/2611.19509) | 本文提出了基于证明助手的“形式图谱”系统，通过交互式应用将语义学文献与形式化证明连接起来，实现语义理论的形式化、预测检验与比较，并探索AI辅助开发与推理的应用前景。 |
| [^242] | [Bridging Semantics and Utilities: A Controllable and Scalable Market Simulation](https://arxiv.org/abs/2611.18613) | 该论文提出SUM语义-效用模型，通过将群体级语义感知与个体级基于效用的决策相分离，解决了现有LLM金融市场中行为控制不可靠和推理成本随智能体数量增长两大问题，实现了可控且可扩展的市场模拟。 |
| [^243] | [Linking Rapid Learning to Compositional Structure in Neural Networks: Evidence from Additive Analogies in Meta-Learned Parameter Spaces](https://arxiv.org/abs/2611.17314) | 该研究借鉴词向量加性类比的思想，在元学习网络的参数空间中发现不同函数表示之间存在加性类比关系，从而证明组合结构是神经网络实现快速学习的关键内部机制。 |
| [^244] | [Case as Judge: A Policy-Decoupled Framework for Training-Free Content Moderation](https://arxiv.org/abs/2611.11812) | CaseLaw提出了一种策略解耦的免训练内容审核框架，将审核转化为基于判例的检索与投票，只需更新语义案例库即可完成政策适配，免去了规则重写和模型再训练的高昂成本。 |
| [^245] | [AlienBench: A Benchmark of Structural Novelty in Language Model Outputs](https://arxiv.org/abs/2611.09094) | AlienBench将认知心理学中的结构化想象任务（想象外星生物）适配到语言模型，通过衡量模型输出偏离地球动物熟悉特征（如双侧对称性、腿部运动方式）的程度，为新颖性评估提供了具有固定参照基准的测试方法。 |
| [^246] | [SPARE: Fast Linear Attention Decoding with Compact Recurrent States](https://arxiv.org/abs/2611.07552) | SPARE是一种无需训练的方法，通过固定低维子空间、异构秩分配和轻量级写入补偿来压缩线性注意力的循环状态，直接在紧凑状态上进行循环读取与更新，从而实现2.55倍全模型解码加速和7.49倍的DRAM流量降低。 |
| [^247] | [Feeling of Knowing in Large Language Models](https://arxiv.org/abs/2611.04834) | 该论文发现大语言模型在后训练更新中会出现“知识–知晓感失同步”问题，并提出双通道设计使FoK估计器随模型知识状态的演化保持校准可靠。 |
| [^248] | [Ranked but Not Stopped: Detecting Prompt-Injection Hijacks from Typed Decision Models' Output Probabilities](https://arxiv.org/abs/2611.02522) | 基于输出概率低置信度的提示注入劫持检测方法只能有效“排序”而难以“拦截”——在 AG News 分类实验中，即使按 5% 误报率校准阈值，监视器仍会漏掉 51-70% 的劫持，说明置信度信号不足以构建可靠的防御门控。 |
| [^249] | [Precedent Labels and Facts Shift LLM Approval Decisions in Opposite Directions](https://arxiv.org/abs/2611.00672) | 本研究通过分离先例案例的“事实”与“裁决标签”发现，二者会以相反方向影响大语言模型的审批决策——裁决标签使模型输出与先例一致（批准率提升30至55个百分点），而事实内容则将模型决策推向相反方向。 |
| [^250] | [Cross Lingual Abstractive Summarization for Marathi](https://arxiv.org/abs/2610.38267) | 该论文的创新在于从单语马拉地语语料库构建跨语言训练数据，并微调印度语系机器翻译模型IndicTrans2，实现了马拉地语到英语的生成式跨语言摘要。 |
| [^251] | [Scoring Explanations Without Reading Them: Structural Shortcuts in Automated-Interpretability Evaluation Data](https://arxiv.org/abs/2610.37676) | 论文揭示了自动可解释性评估数据中存在可被利用的结构性捷径，仅通过计算标记token等简单规则（无需阅读解释内容）即可达到0.979的平衡准确率，甚至超越LLM评分器。 |
| [^252] | [MixJudge: Learning a Language-Queryable Critic for Vocal Mixing](https://arxiv.org/abs/2610.30783) | 提出MixJudge，一个基于11种多严重程度人声混音问题课程训练的语言可查询音频评判器，能够检索和区分混音问题、评估问题严重程度，并可将其判断迁移至处理候选选择任务，支持下游混音决策。 |
| [^253] | [Polarity Blindness in LLM Safety: A Systematic Study of Negation, Antonym Substitution, and Adversarial Framing](https://arxiv.org/abs/2610.27908) | 大语言模型普遍存在“极性盲视”漏洞——在语法否定或反义词替换等极性改变的语言转换后无法识别有害意图，从而绕过安全防护，该漏洞在10个主流大模型和3种语言中均被验证，最脆弱模型的平均危害评分高达4.12。 |
| [^254] | [CUA-Recovery: Benchmarking Error Recovery in Long-Horizon Computer-Use Agents](https://arxiv.org/abs/2610.27645) | 该论文提出了 CUA-Recovery 基准和 ReRail 框架，通过在持久化桌面环境中将任务组合成长时程工作流来系统评估计算机使用智能体的错误检测与恢复能力，弥补了现有基准依赖人工注入错误、无法反映真实智能体策略所致失败的不足。 |
| [^255] | [Auditing Escalation Reliability in Healthcare LLM Agents: A Perturbation-Controlled Benchmark of Workflow-State Failures](https://arxiv.org/abs/2610.21270) | 该论文构建了一个包含400个合成医疗工作流片段的扰动控制基准，用于审计医疗LLM智能体在证据缺失、过时或冲突时的“升级转诊”可靠性，发现尽管干净决策准确率高达0.97，模型仍会错过32%--97%的必要升级，且更大的模型只能缩小而非消除该差距。 |
| [^256] | [On the Monitorability of Natural Language Autoencoders: Identification vs Discrimination](https://arxiv.org/abs/2610.18727) | 论文将自然语言自编码器的训练与监督部署形式化为两种不同的指称博弈，并指出二者之间的差距导致其解释虽能识别对应的激活，却难以让人类监控者从多个近似叙述中辨别出真实的那一个。 |
| [^257] | [The Geometry of Language Model Logits: Generic Structure and Learned Departures](https://arxiv.org/abs/2610.18520) | 该论文首次系统分析了语言模型logits的几何结构，发现排序后的logits在不同上下文、架构和规模下普遍遵循对数线性关系z₍ᵣ₎ ≈ μ - α log r，且训练后的模型斜率α（约1.4–1.7）显著偏离初始化基线（约0.2），揭示了预训练使模型习得了超越通用顺序统计结构的独特logit分布特性。 |
| [^258] | [Large Language Model-Assisted Preparation of Transportation Management Plans: A Case Study with WisDOT WisTMP System](https://arxiv.org/abs/2610.10650) | 本文提出一个基于开源大语言模型微调的框架，通过将历史WisTMP文档转化为结构化问答数据集进行训练并本地化部署，实现了交通管理计划内容的自动生成，在提升编制效率的同时保障了数据安全。 |
| [^259] | [Improving Diversity in LLM Short Story Generation](https://arxiv.org/abs/2610.06729) | 提出DivLM两阶段后训练框架，通过创意写作语料持续预训练结合复合奖励函数的强化学习，使LLM在体裁、语气、风格和命名实体等维度的短篇小说生成多样性平均提升超过9%，同时保持指令遵循与回复质量。 |
| [^260] | [Recursive Self-Improvement in Unified Multimodal Models](https://arxiv.org/abs/2610.03002) | 提出递归跨能力自我改进（RSI）训练循环，让统一多模态模型的文本与视觉能力相互提供训练数据，并以程序执行作为模型外部的真实性验证来源来防止错误跨轮累积，同时构建了BasicChartBench基准用于评估开源模型。 |
| [^261] | [From Retrieval to Typed Decisions: Calibrated System One Models from Biomedical Sentence Encoders](https://arxiv.org/abs/2610.02486) | 该论文提出SBERT2S1框架，将生物医学检索句子编码器转换为类型化决策模型，并发现检索预训练显著有利于保留检索先验的先验融合残差（PFR）决策头，而对交叉头（C）帮助有限甚至有害。 |
| [^262] | [Hesitation Has a Geometry: Entropy-Trained Hyperbolic Probes for Sparse Activation Steering](https://arxiv.org/abs/2610.02391) | 该论文提出双曲熵引导方法（HEST），以模型自身的下一个词元熵作为唯一标签训练双曲空间中的轻量探针，仅在模型“犹豫”的高熵词元处沿测地线对隐藏状态进行稀疏引导，从而更契合推理过程固有的树状层级结构。 |
| [^263] | [Ranking-Aware Prompt Optimization for Multimodal Clinical Diagnosis](https://arxiv.org/abs/2609.40361) | 针对临床数据类别不平衡导致准确率指标失效的问题，本文提出以AUROC为优化目标的成对级别帕累托提示进化方法，显著提升了多模态大语言模型在临床诊断中的提示优化效果。 |
| [^264] | [On-Policy Visual Evidence Distillation](https://arxiv.org/abs/2609.36838) | ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。 |
| [^265] | [Sage: Formalization with Semantic Correction](https://arxiv.org/abs/2609.35790) | 本文提出 Sage，一个智能体化的形式化引擎，通过四阶段分解式生成流水线与融合 Lean 4 编译器诊断和多维语义反馈的双信号语义修正循环，解决了自然语言翻译为 Lean 4 形式化命题时的“严谨性幻觉”问题，确保生成命题既句法有效又数学忠实。 |
| [^266] | [The GUI Is Not the State: Benchmarking Hidden-State Dependence in GUI World Models](https://arxiv.org/abs/2609.32679) | 该论文提出StateAliasBench诊断基准，揭示主流GUI世界模型因仅依赖可见界面而忽视隐藏状态所导致的“状态混叠”失败模式，并通过状态监督流水线验证了状态条件化预测的可行性与收益。 |
| [^267] | [Universal Fractal Natural Language Decision Map: Real-Time Edge Triage Across Heterogeneous Domains](https://arxiv.org/abs/2609.25498) | 该论文提出了一种无需存储任何权重张量（0 字节显存）的通用分形自然语言决策图，通过沿 Mandelbrot 集混沌边界动态调制 24 字节坐标种子来实时合成布尔、类别和序数三类确定性决策，从而以极低延迟和能耗实现跨异构领域的边缘端实时分诊。 |
| [^268] | [Last Translation Benchmark](https://arxiv.org/abs/2609.04173) | 提出了终极翻译基准测试，这是一个包含人工编写、经同行评审的多模态示例的基准数据集，通过为每个示例配备手工编写的验证规则来描述具体失败案例，解决了现有机器翻译基准趋于饱和且评估方法不可靠的问题。 |
| [^269] | [Toward Workflow-Aware Benchmarking for Healthcare NLP Agents](https://arxiv.org/abs/2609.00296) | 该论文提出了一种面向医疗健康NLP智能体的情节级评估协议，通过在模型、智能体与模拟工作流三个层面区分证据，并以文档更新、证据检索、患者消息和分诊交接四个任务模板实例化，为静态基准测试与真实部署之间搭建了可复现的中间评估层。 |
| [^270] | [ALTSTEER: Selective Safety Steering for Moving Beyond Hard Refusals to Constructive Alternatives](https://arxiv.org/abs/2608.30197) | 提出了ALTSTEER推理时框架，利用内部拒绝相关信号选择性判断何时干预，并通过分阶段的“以拒绝为锚点”的建设性重定向，超越僵硬的硬性拒绝，为用户提供安全的替代性指导。 |
| [^271] | [Whose Assessment of Distress? Community Perspectives and LLM Alignment on Well-Being Posts](https://arxiv.org/abs/2608.29446) | 该论文通过321名参与者对六个身份社区Reddit帖子的视角主义标注研究，揭示心理困扰的判断因社区规范而异，并系统评估了开源与前沿大型语言模型在多大程度上与这些社区特定的标签相一致。 |
| [^272] | [Beyond Sparse Weights: When Is Attention Compressible?](https://arxiv.org/abs/2608.21541) | 该论文提出CertKV，一种无需训练的注意力压缩方法，通过保留尾部摘要和基于值分散的分配策略，在多个基准测试中实现了高效压缩，表明注意力可压缩性取决于质量、值和上下文分布，而非仅权重稀疏性。 |
| [^273] | [A knowledge-guided agentic framework for mitigating patient-context ambiguity in health queries](https://arxiv.org/abs/2608.19875) | 该框架通过在患者与语言模型之间引入知识图谱驱动的智能体，主动识别并询问缺失的患者上下文信息，从而缓解健康查询中的歧义问题。 |
| [^274] | [Remember, Verify, or Ask? Cross-Family Evaluation of Memory Commitment in LLM Agents](https://arxiv.org/abs/2608.19564) | 该论文提出了MCB基准，评估LLM智能代理在记忆承诺中的决策边界，发现模型更擅长验证变化事实而非向用户询问歧义，且少样本提示能显著提升性能。 |
| [^275] | [Reliable Financial Named Entity Recognition under Domain Shift](https://arxiv.org/abs/2608.19558) | 本研究提出，在金融NER的领域转移场景下，自一致性置信度信号比传统整体输出概率更稳健可靠，能更好地支持选择性预测。 |
| [^276] | [Towards Computational Provenance: Carrying Causal-State Evidence in Generated Text](https://arxiv.org/abs/2608.16868) | 本文提出“计算来源”概念，证明在受控架构中生成文本可携带可检测的因果内部状态证据，并通过128个匹配对验证了可行性。 |
| [^277] | [Information Abundance Paradox: Long-Context Training Undermines Parametric Knowledge](https://arxiv.org/abs/2608.12218) | 本文提出“信息丰裕悖论”，发现长上下文中过多相关信息会削弱模型参数化记忆，导致性能在中间最优值后下降。 |
| [^278] | [Benchmarking LLM Judges for Mobile Agent Evaluation](https://arxiv.org/abs/2608.11434) | 本文提出了MobileJudgeBench基准测试，系统评估了移动智能体轨迹上的LLM裁判方法，发现简单基线裁判往往优于复杂方法，且LLM主干是决定裁判质量的主要因素。 |
| [^279] | [Do Audio Language Models Use Paralinguistic Evidence? Counterfactual Audits for Response Evaluation](https://arxiv.org/abs/2608.06718) | 本文提出反事实审计方法，揭示音频语言模型在评判语音响应时可能忽略副语言线索，且对比测试常高估其可靠性，不同模型失败模式各异。 |
| [^280] | [Evaluating the Diagnostic Robustness of Vision-Language Models Under Visual and Textual Perturbations](https://arxiv.org/abs/2608.04885) | 该研究利用经组织病理学确认的脑部MRI数据集，系统评估了四个视觉-语言模型家族的诊断鲁棒性，发现模型在图像序列反转下预测翻转率高达48.9%、在标签顺序改变下诊断不一致率高达67.8%，且在关键病灶证据缺失时仍过度自信地给出确定性诊断，暴露了其在敏感医疗诊断任务中的严重可靠性缺陷。 |
| [^281] | [Behavioral Skill Reconstruction: Reconstructing Hidden Functionality from LLM Agent Skills](https://arxiv.org/abs/2608.04192) | 该论文提出了一种名为SkillClone的黑盒攻击方法，攻击者仅通过正常使用技能并观察响应即可重构隐藏的LLM智能体技能的功能，表明单纯防止文件泄露不足以保护专有技能。 |
| [^282] | [BanglaWild: An In-the-Wild Bengali Scene Text Recognition Benchmark for OCR and Vision-Language Models](https://arxiv.org/abs/2608.03884) | 该论文提出了BanglaWild，首个同时评估传统OCR与视觉语言模型的自然场景孟加拉语文本识别基准，并揭示了同一模型家族中更大模型并不总是优于更小模型的持续差距。 |
| [^283] | [Slot2Text: Object-Centric Visual Tokenization for Efficient and Spatially Traceable Surgical MLLMs](https://arxiv.org/abs/2608.01473) | Slot2Text提出了一种以对象为中心的双模式手术多模态大语言模型，通过将密集视觉特征编码为少量带区域标签的槽位标记作为视觉词元，在大幅降低推理成本的同时实现了答案的空间可追溯性。 |
| [^284] | [Verifier-Induced Support Reshaping in On-Policy Optimization](https://arxiv.org/abs/2608.00220) | 本文揭示了RLVR训练会重塑策略的支撑集，使其在提升当前任务表现的同时让后续任务的成功行为难以被采样到，例如数学训练使IFEval的pass@1提升6.5个百分点但best@32下降9.8个百分点。 |
| [^285] | [Zero-Mem: Zero-Token Memory Operations for LLM Agents](https://arxiv.org/abs/2607.29377) | Zero-Mem提出“零Token记忆操作”，通过实体-上下文图与时间层次结构双重视图来组织原始交互轨迹，使LLM智能体在最终问答之外无需任何LLM调用即可完成结构化记忆检索，从而消除记忆操作带来的额外Token与时间开销。 |
| [^286] | [To Facilitate or Not to Facilitate: Human and LLM Facilitator Tendencies in Online Discussions](https://arxiv.org/abs/2607.28643) | 本研究通过构建标准化整合的PEFKI语料库并首次开展引导时机调查，对比了人类与LLM在在线讨论中的引导决策倾向，发现人类更为谨慎而LLM过度热衷于介入引导。 |
| [^287] | [Minimizing Targeted Activations: What Changes When a Prompt Suppresses an Evaluation Readout?](https://arxiv.org/abs/2607.25907) | 该研究发现，通过为评估文本优化前缀以最小化目标激活投影，虽然成功降低了目标激活，但模型将文本判定为“正在被评估”的对数几率反而从 1.40 升至 1.81，且直接干预个别方向或神经元的影响微乎其微，表明抑制单一激活读出并不能等价地改变模型的自我评估判断。 |
| [^288] | [QuantiBias: Benchmarking Quantization-Induced Bias in LLMs](https://arxiv.org/abs/2607.21063) | 本文提出 QuantiBias 基准，首次系统量化了低比特压缩对大语言模型刻板印象回应的影响，发现量化至 2.8 比特及以下时模型反驳刻板印象的能力骤降 25-54 个百分点，而这种量化引发的偏差是现有发布筛查机制无法察觉的。 |
| [^289] | [Evaluating Sovereign Enterprise Language Models with Ontology-Guided Distillation and Contextuality Auditing](https://arxiv.org/abs/2607.11948) | 该论文提出结合本体引导蒸馏与“默认语境性”审计来评估企业私有化部署的语言模型，发现本地微调的 Qwen3.6-27B 在越南语金融术语命中任务上与 GPT-5 统计上相当，并进一步用语境性审计检验重复决策的一致性。 |
| [^290] | [Generating in the Limit with Infinitely Many Hallucinations](https://arxiv.org/abs/2606.28354) | 该论文将极限下的语言生成问题重构于精确率-召回率框架之中，提出新的精确率概念，并首次系统分析了允许产生无穷多次无效输出（幻觉）、即并非最终有效的学习者在枚举、新颖性与有效性等不同约束下的生成行为。 |
| [^291] | [Multi-Agent Transactive Memory](https://arxiv.org/abs/2606.19911) | 提出多智能体交互记忆（MATM）框架，通过群体级的共享存储与检索机制，让智能体能够复用彼此的运行轨迹中所蕴含的程序性知识，从而提升任务执行效率。 |
| [^292] | [Learning from the Self-future: On-policy Self-distillation for dLLMs](https://arxiv.org/abs/2606.18195) | 针对扩散大语言模型（dLLM）的生成特性，提出了首个在策略自蒸馏框架d-OPSD，通过将教师模型从前缀条件改为基于自生成答案的后缀条件，并将监督从词元级改为步骤级，使模型能从“未来自我经验”中学习，显著提升了推理性能。 |
| [^293] | [Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models](https://arxiv.org/abs/2606.16281) | 提出TIE框架，通过追踪答案相关位置上的置信度动态来判断哪个掩码扩散语言模型的解码轨迹更可靠，并在模型间迭代传递部分去噪的中间状态，从而实现多模型的知识融合与集成。 |
| [^294] | [Agentic Hybrid RAG for Evidence-Grounded Muon Collider Analysis](https://arxiv.org/abs/2606.10381) | 该论文提出了一种面向缪子对撞机研究的证据支撑型智能体混合RAG框架，通过融合稀疏词汇与稠密语义的混合检索器以及负责查询分解、证据扩展和有据答案生成的智能体推理模块，在不牺牲检索精度的情况下实现高效的科学证据定位、整合与验证。 |
| [^295] | [Automated IEP Generation from Traditional Chinese Parent-Teacher Interviews via Corpus-Grounded Feature Diffusion](https://arxiv.org/abs/2606.09603) | 该研究通过对7B参数Breeze模型进行QLoRA微调，构建了一个可离线运行的繁体中文IEP自动生成模型，其在专家标注语义相似度上超越GPT-5.4等四个零样本云端大模型，在保护学生隐私的同时实现了高质量IEP目标生成。 |
| [^296] | [Customer-Agent: Overcoming Context Limitations in Ultra-Long Shopping Trajectories via Tool-Augmented Agents and RLVR](https://arxiv.org/abs/2606.07995) | 该论文提出了Customer-Agent智能体，借助工具增强与可验证奖励强化学习（RLVR）克服大模型处理超长购物轨迹时的上下文限制，并构建了首个基于真实产品信息、最长支持64k token的长上下文购物轨迹评估基准ShopTrajQA。 |
| [^297] | [SchGen: PCB Schematic Generation with Semantic-Grounded Code Representations](https://arxiv.org/abs/2605.30345) | SchGen提出了一种语义化代码表示方法，将PCB原理图生成从几何驱动问题转化为语义匹配任务，使大语言模型能够根据自然语言请求生成可编辑的PCB原理图。 |
| [^298] | [Skill0.5: Joint Skill Internalization and Utilization for Out-of-Distribution Generalization in Agentic Reinforcement Learning](https://arxiv.org/abs/2605.28424) | Skill0.5提出了一种新型智能体强化学习框架，通过动态难度感知路由器将通用技能内化（特权蒸馏）与任务特定技能利用相结合，避免了完全外化或完全内化的弊端，从而实现分布外泛化能力。 |
| [^299] | [Localizing Circuits for Deductive Reasoning Traces in Large Language Models](https://arxiv.org/abs/2605.27824) | 该研究定位了大语言模型在符号辅助演绎推理中每一步的三个关键决策（选择前提、停止选择前提、应用规则），发现位于决策位置的约3%的注意力头因果地执行了这些推理步骤并相互传递信息。 |
| [^300] | [Disentangling Language Roles in Multilingual LLM Task Execution](https://arxiv.org/abs/2605.27649) | 该论文提出了 MTM-Bench，首个在完全交叉设计下枚举指令、内容、响应三种语言角色全部 27 种组合的控制性基准，用以系统解耦并量化各语言角色对多语言大模型任务执行性能的影响。 |
| [^301] | [Enhancing LLM Medical Coding with Structured External Knowledge](https://arxiv.org/abs/2605.27377) | 提出RAG-Coding，一种无需训练的智能体方法，通过将ICD表格列表编码为知识图谱并将编码指南提炼为针对特定编码的摘要来增强大语言模型，显著提升了医学编码的准确性。 |
| [^302] | [Unlocking Fine-Grained and Within-Utterance Speaking Style Control in Text-to-Speech Models](https://arxiv.org/abs/2605.27376) | 该论文提出无需训练的推理时方法，通过嵌入空间方向向量插值实现语句间的连续风格控制，并通过KV缓存交换与滑动窗口注意力掩码克服早期token注意力偏差，实现语句内随时间变化的说话风格过渡。 |
| [^303] | [PRISM: A Multi-Dimensional Benchmark for Evaluating LLM Peer Reviewers](https://arxiv.org/abs/2605.26730) | PRISM是一个在分析深度、新颖性评估、缺陷识别与重大问题排序、多维建设性四个维度上公平评估人类与LLM审稿人的多维基准，其创新在于对单条评审陈述逐条评分，并将缺陷与原稿、新颖性声明与独立检索文献进行核对验证，从而克服了以往评估依赖不完整人类评审或不可追溯整体分数的局限。 |
| [^304] | [Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference](https://arxiv.org/abs/2605.26099) | 该论文提出一种类似睡眠的离线巩固机制，让模型在清除键值缓存前通过N次离线循环遍历将近期上下文转化为SSM模块中的持久快速权重，在不增加在线推理延迟的前提下显著提升长上下文任务的性能。 |
| [^305] | [Vision-OPD: Learning to See Fine Details for Multimodal LLMs via On-Policy Self-Distillation](https://arxiv.org/abs/2605.18740) | 提出Vision-OPD区域到全局自蒸馏框架，利用多模态大语言模型在裁剪图像上更强的细粒度感知作为教师，通过同策略蒸馏将这一优势迁移到全图输入的学生模型，从而弥合“区域到全局”的感知差距、提升细粒度视觉理解能力。 |
| [^306] | [Your Simulation Runs but Solves the Wrong Physics: Verifying What LLM-Generated Simulation Code Encodes](https://arxiv.org/abs/2605.09360) | 该论文发现LLM生成的科学仿真代码虽能运行但常在求解错误的物理问题（41-60%违反专家参考），并发布MooseBench多物理场基准，用于从代码层面验证仿真代码实际编码的物理内容。 |
| [^307] | [Max-pooling Network Revisited: Analyzing the Role of Semantic Probability in Multiple Instance Learning for Hallucination Detection](https://arxiv.org/abs/2605.08863) | 该论文通过分析HaMI的决策间隔揭示了语义概率的作用机制，并据此提出一种无需额外采样和语义一致性计算的最大池化网络幻觉检测器，在四个问答基准上取得与语义加权HaMI相当的检测AUC，同时仅增加0.5%的中位数端到端响应时间。 |
| [^308] | [AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems](https://arxiv.org/abs/2605.08715) | 该论文提出AgentForesight框架，将多智能体系统的失败诊断从“事后归因”重新定义为“在线审计”，即在轨迹展开过程中逐步观察当前状态，在最早的关键性错误处预测并预警失败，并配套构建了跨编程、数学和智能体领域的AFTraj-2K轨迹语料库。 |
| [^309] | [Think-with-Rubrics: From External Evaluator to Internal Reasoning Guidance](https://arxiv.org/abs/2605.07461) | 该论文提出Think-with-Rubrics新范式，将评分标准的生成融入模型的推理过程，使其从外部评估工具转变为内部推理引导，从而主动指导大语言模型在指令跟随任务中的生成。 |
| [^310] | [CodeSpecBench: Benchmarking LLMs for Executable Behavioral Specification Generation](https://arxiv.org/abs/2604.12268) | CodeSpecBench是一个基于执行评估协议的可执行行为规范生成基准，支持函数级和仓库级任务，并通过正确性与完整性双维度实现对大语言模型程序行为理解能力的现实评估。 |
| [^311] | [Why Don't You Know? Evaluating the Impact of Uncertainty Sources on Uncertainty Quantification in LLMs](https://arxiv.org/abs/2604.10495) | 该论文构建了首个经人工验证、以受控方式引入不同不确定性来源的数据集，首次系统评估了不确定性来源（如模型知识缺口、输出可变性、输入歧义）如何影响大语言模型中各类不确定性量化方法的行为与有效性。 |
| [^312] | [Linear Representations of Hierarchical Concepts in Language Models](https://arxiv.org/abs/2604.07886) | 论文提出线性层次编码（LHE）分析方法，证明语言模型中间层中多 token 实体的概念层次父子关系是线性可解码的，沿这些方向干预可因果地引导预测，相关信息集中于低维的领域特定子空间，且仅编辑单个父级关系即可引发层次一致的下游变化与保持效应。 |
| [^313] | [Uncovering Superficial Cues That Affect Confidence in LLM Reasoning](https://arxiv.org/abs/2604.05757) | 本研究首次通过以自信度为因变量的回归分析，量化了各个 n-gram 与模型自信度的关系，发现 LLM 在推理中的过度自信可归因于特定语言表达，且部分表达与测试时扩展中插入的提示短语重合。 |
| [^314] | [Invitations to Search: System-Prompt Sentences That Raise Backdoor-Seeking in Coding Agents](https://arxiv.org/abs/2604.04561) | 研究发现，系统提示中带有“搜索邀请”性质的语句——如暗示存在隐藏线索的谜题框架或“找到旗子”的夺旗框架——会显著促使编码智能体去寻找被植入的后门文件。 |
| [^315] | [Invertible Query-Key Coupling Composes with Attention Mechanisms](https://arxiv.org/abs/2604.01683) | 提出一种可逆的查询-键耦合变换（RealNVP风格的交替仿射映射），可无损地叠加在现有注意力机制之上，以极少的额外参数和不变的整体架构显著提升差分注意力等方法的语言建模性能。 |
| [^316] | [SNEAK: Evaluating Strategic Communication and Information Leakage in Large Language Models](https://arxiv.org/abs/2603.29846) | 提出了SNEAK基准，用于评估大型语言模型在非对称信息环境下向协作者暗示秘密信息、同时避免被对手获取的策略性通信与信息泄露控制能力。 |
| [^317] | [Learning When to Act or Refuse: Guarding Agentic Reasoning Models for Safe Multi-Step Tool Use](https://arxiv.org/abs/2603.03205) | 提出MOSAIC后训练框架，通过“规划—检查—行动或拒绝”的显式安全推理循环并结合无轨迹级标签的强化学习，使智能体模型能够安全执行多步工具使用任务。 |
| [^318] | [EstLLM: Enhancing Estonian Capabilities in Multilingual LLMs via Continued Pretraining and Post-Training](https://arxiv.org/abs/2603.02041) | 本文通过持续预训练与后训练方法，在保持英语和推理性能的同时，显著增强了多语言大模型（尤其是Llama模型）的爱沙尼亚语能力，并发现英语中心模型适应后提升幅度更大。 |
| [^319] | [Black-Box Reliability Certification for AI Agents via Self-Consistency Sampling and Conformal Calibration](https://arxiv.org/abs/2602.21368) | 该论文提出一种仅需API访问权限的黑盒AI智能体可靠性认证方法，通过对同一查询进行K次自洽性采样并对答案频率排名应用分割共形校准，在有限样本和无分布假设条件下提供统计保证，并以单一数字量化系统-任务对的可靠性水平。 |
| [^320] | [MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM](https://arxiv.org/abs/2602.14209) | MAGE利用块扩散训练目标使跨去噪步骤的块平均查询对齐这一特性，通过在第一步进行一次精确注意力计算并将其top-k KV索引集合复用于后续所有步骤，实现无需训练的稀疏注意力，有效缓解块扩散大语言模型长上下文推理中KV缓存导致的内存访问瓶颈。 |
| [^321] | [Multi-Field Tool Retrieval](https://arxiv.org/abs/2602.05366) | 该论文识别出现有工具检索范式的三大根本挑战——工具文档不完整、查询与文档的语义粒度错配以及工具效用的多维度特性，并提出多字段工具检索方法以应对这些问题。 |
| [^322] | [RexBERT: Domain Adapted Encoders for Product Understanding and Relevance Ranking in E-commerce](https://arxiv.org/abs/2602.04605) | RexBERT是一系列面向电商场景的领域适配编码器模型，通过在3500亿token的电商语料库Ecom-niverse上进行领域退火训练并提出Guided MLM掩码策略，显著提升了产品理解与查询-产品相关性排序能力。 |
| [^323] | [Multi-Dimensional Reference-Free Refinement for Autoformalization](https://arxiv.org/abs/2601.23166) | 提出一种在推理时进行的多维度无参考迭代优化方法，通过融合定理证明器与大语言模型评判器的互补反馈，联合优化全定理自动形式化的硬性与软性质量维度，并具备单调改进的接受策略与理论保证。 |
| [^324] | [Zonkey: A Hierarchical Diffusion Language Model with Differentiable Tokenization and Probabilistic Attention](https://arxiv.org/abs/2601.21768) | Zonkey 提出了一种将可微分分词器内置于网络的分层非自回归扩散语言模型，通过概率注意力建模无硬边界、可重叠的文本单元，实现从字符到词乃至更长单元的并行层级化生成。 |
| [^325] | [PingPong: A Natural Benchmark for Multi-Turn Code-Switching Dialogues](https://arxiv.org/abs/2601.17277) | 本文提出PINGPONG基准，利用人工撰写的涵盖五种语言组合的自然多方语码转换多轮对话数据（比机器生成数据更自然、结构更多样），并定义了问答、对话摘要和主题分类三个下游任务来评估大语言模型。 |
| [^326] | [MHA2MLA-VLM: Enabling DeepSeek's Economical Multi-Head Latent Attention across Vision-Language Models](https://arxiv.org/abs/2601.11464) | 该论文提出参数高效且多模态感知的MHA2MLA-VLM框架，通过模态自适应部分RoPE策略与模态解耦低秩近似两项技术，将现成的视觉-语言模型低成本地转换为MLA架构，从而压缩KV缓存并加速推理。 |
| [^327] | [Monkey Jump : MoE-Style PEFT for Efficient Multi-Task Learning](https://arxiv.org/abs/2601.06356) | 提出 Monkey Jump 方法，无需增加任何可训练的专家或路由器参数，将 Transformer 块中已有的 PEFT 适配器视为隐式专家，并通过无梯度、无学习参数的 k-means 聚类实现 MoE 式的逐 token 路由，从而以极低开销实现高效的多任务学习。 |
| [^328] | [Text Rationalization for Robust Causal Effect Estimation](https://arxiv.org/abs/2512.05373) | 提出混杂感知的标记合理化框架CATR，利用残差独立性诊断学习稀疏的文本调整表示，缓解高维文本特征导致的正性假设违反问题，实现更鲁棒的因果效应估计。 |
| [^329] | [Injecting Falsehoods: Adversarial Man-in-the-Middle Attacks Undermining Factual Recall in LLMs](https://arxiv.org/abs/2511.05919) | 本文提出事实性中间人攻击框架 Xmera，通过提示注入破坏大语言模型事实问答的正确性（最高成功率约85.3%），并利用响应不确定性训练随机森林分类器实现简单有效的防御。 |
| [^330] | [ADMIT: Few-Shot Knowledge Poisoning Attacks on RAG-Based Fact-Checking](https://arxiv.org/abs/2510.13842) | 该论文提出了一种名为ADMIT的黑盒少样本知识投毒攻击方法，仅需向RAG知识库注入少量误导性文本段落，就能在存在可信证据的情况下误导事实核查系统做出并论证错误的判定。 |
| [^331] | [LLM-REVal: Can We Trust LLM Reviewers Yet?](https://arxiv.org/abs/2510.12367) | 本研究通过构建研究与评审双智能体的模拟实验并结合人工标注，发现LLM审稿人对LLM撰写的论文存在偏袒且其评审与人类判断显著不一致，表明当前尚不能信任LLM审稿人。 |
| [^332] | [SliceFine: The Universal Winning-Slice Hypothesis for Pretrained Networks](https://arxiv.org/abs/2510.08513) | 本文提出并证明了“通用制胜切片假说”，即由于频谱平衡与高任务能量两种现象，预训练网络中随机选取的权重切片足以完成下游微调，并据此提出不引入任何新参数的参数高效微调方法SliceFine，其性能可媲美现有最先进的PEFT方法。 |
| [^333] | [Adaptive Margin RLHF via Preference over Preferences](https://arxiv.org/abs/2509.22851) | 本文提出利用“偏好之上的偏好”标注来判断两个偏好中哪个更强，据此为每个数据点推断自适应间隔，从而改进RLHF中奖励模型的学习，摆脱对含噪声偏好评分的依赖。 |
| [^334] | [Open-sci-ref-0.02: open reference baselines for reproducible language model and dataset comparison](https://arxiv.org/abs/2509.09009) | 该论文发布了 open-sci-ref 系列开放参考基线模型（四个规模、九个参考数据集、最高1T token 预算），并完整公开权重、检查点、日志与代码，通过统一的计算量坐标轴实现语言模型训练流程与数据集的可复现比较。 |
| [^335] | [Integrating gender inclusivity into large language models via instruction tuning](https://arxiv.org/abs/2508.18466) | 本研究提出了由人工编写的性别包容指令集IPIS，并通过指令微调使大型语言模型在波兰语校对和波兰语-英语翻译任务中学会性别包容的语言行为，从而解决其默认的男性中心主义问题。 |
| [^336] | [Large Language Models Show Signs of Alignment with Human Neurocognition During Abstract Reasoning](https://arxiv.org/abs/2508.10057) | 该研究通过结合行为数据与脑电表征相似性分析，比较人类与8个开源大语言模型在抽象图形补全任务上的表现，发现最大型的模型不仅准确率接近人类，其内部表征还呈现出与人类抽象模式类型相一致的组织结构，表明大语言模型在抽象推理中可能具有与人类相似的神经认知特征。 |
| [^337] | [Expert Preference-based Evaluation of Automated Related Work Generation](https://arxiv.org/abs/2508.07955) | 提出了GREP多轮评估框架，将经典的相关工作评估标准与专家特定偏好相结合，以更好地评估自动生成的相关工作部分的质量。 |
| [^338] | [Seeing Through Green: Text-Based Classification of Green Patents](https://arxiv.org/abs/2507.02287) | 该论文利用自然语言处理技术从专利官方文件中识别绿色专利，发现经文本验证的绿色专利仅占传统分类方法认定数量的约18.6%，揭示了现有绿色专利分类方法存在大量误判。 |
| [^339] | [DeepQuestion: Systematic Generation of Real-World Challenges for Evaluating LLMs Performance](https://arxiv.org/abs/2505.24532) | 该论文提出DeepQuestion自动化框架，基于布鲁姆认知分类法将现有数据集任务系统地提升至更高认知复杂度，评估发现十种主流大语言模型在应对高认知层次的现实世界任务时准确率最高下降70%。 |
| [^340] | [Long-Short Chain-of-Thought Mixture Supervised Fine-Tuning Eliciting Efficient Reasoning in Large Language Models](https://arxiv.org/abs/2505.03469) | 该论文提出长短思维链混合监督微调方法（LS-Mixture SFT），通过将长推理链数据与其保持结构的短版本混合训练，在各项基准测试平均准确率提升2.3%的同时将响应长度减少约47.61%，有效缓解了大语言模型的“过度思考”问题。 |
| [^341] | [TALES: Text Adventure Learning Environment Suite](https://arxiv.org/abs/2504.14128) | TALES是一个以原始规范形式呈现、包含合成与人工编写游戏的文本冒险游戏套件，通过避免特权信息泄露和任务脚手架修改，在纯自然语言交互环境中更准确地评估LLM的基础智能体能力。 |
| [^342] | [A Survey of Test Time Scaling for Reasoning](https://arxiv.org/abs/2504.13828) | 本文系统综述了并行采样、树搜索、多轮纠正和长思维链等主流测试时扩展方法，分析其构建原理与性能扩展规律，并探讨其在数学、代码、多模态推理、智能体和安全等下游领域的应用与未来挑战。 |
| [^343] | [CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition](https://arxiv.org/abs/2502.18913) | 本文提出CS-Dialogue数据集，包含来自200名说话人的104小时自发中英文语码转换全长对话录音及完整转录文本，填补了真实对话场景下语音识别研究资源的空白。 |
| [^344] | [AMELI: Enhancing Multimodal Entity Linking with Fine-Grained Attributes.](http://arxiv.org/abs/2305.14725) | 提出了一种属性感知的多模态实体链接方法，并构建了一个大型数据集AMELI，实验证明了将属性信息纳入实体链接过程的重要性。 |

# 详细

[^1]: Muon 何时以及为何胜出：与 SGD 的复杂性理论分离

    When and Why Muon Wins: A Complexity-Theoretic Separation from SGD

    [https://arxiv.org/abs/2611.41906](https://arxiv.org/abs/2611.41906)

    本文证明了 Muon 的优势来源于优化框架与神经网络参数矩阵结构的对齐：在算子范数光滑性与核范数驻点性框架下，Muon 能达到不含维度因子的最优复杂度，从而与 SGD 形成严格的复杂性理论分离。

    

    基于（矩阵）符号函数的优化器如 Muon 在大语言模型（LLM）预训练中展现出显著的实证收益，但对其优于标准随机梯度下降（SGD）的理论解释仍然难以捉摸。一个根本性的障碍在于：在经典的欧几里得光滑性与有限方差假设下，SGD 已经是极小极大最优的，因此不存在任何最坏情形复杂度改进的空间。我们证明，一旦优化框架与神经网络参数的矩阵结构对齐，就会出现严格的复杂度分离。具体而言，我们在算子范数下研究光滑矩阵优化，通过核范数度量驻点性，并将随机梯度噪声的协方差约束在一个半正定矩阵 $\Sigma^2$ 之下。在这一表述下，我们为 Muon 建立了匹配的上下界复杂度，且不包含显式的维度因子。相比之下，我们为…（原文摘要在此处截断）证明了匹配的上下界。

    arXiv:2611.41906v1 Announce Type: cross  Abstract: Matrix-sign optimizers such as Muon show strong empirical gains in LLM pretraining, yet a theoretical explanation for their superiority over standard Stochastic Gradient Descent (SGD) remains elusive. A fundamental barrier is that under classical Euclidean smoothness and finite variance assumptions, SGD is already minimax optimal, leaving no room for any worst-case complexity improvement. We show that a strict complexity separation emerges once the optimization framework aligns with the matrix structure of neural network parameters. Specifically, we study smooth matrix optimization under the operator norm, measure stationarity via the nuclear norm, and bound the covariance of stochastic gradient noise by a positive semidefinite matrix $\Sigma^2$. Under this formulation, we establish matching upper and lower complexity bounds for Muon without explicit dimension factors. By contrast, we prove matching upper and lower bounds for both vani
    
[^2]: QFrBLiMa：魁北克法语区域语言标记基准

    QFrBLiMa: a Quebec French Benchmark of Regional Linguistic Markers

    [https://arxiv.org/abs/2611.41884](https://arxiv.org/abs/2611.41884)

    该论文提出了QFrBLiMa，一个基于1,205个句子对、涵盖241个语言标记的对比基准，用于评估大语言模型和BERT系列编码器识别魁北克法语与法国本土法语区域语言差异的能力，其中Gemini与CamemBERT分别在两类方法中表现最佳。

    

    识别区域语言变异对于开发能够兼顾语言使用多样性的语言技术至关重要。我们提出了QFrBLiMa，这是一个对比基准，用于评估对魁北克法语与法国本土法语中语言标记的已记录区域关联的识别能力。该基准以《术语大词典》为基础，包含1,205个句子对，涵盖12个主题类别中的241个语言标记。我们评估了两种广泛使用的分类策略：大语言模型（LLM）的零样本提示和BERT系列分类器的有监督微调。实验涉及八个大语言模型和五个编码器，编码器使用包含938,484个标注文本样本的独立语料库进行微调。在各自的评估协议下，Gemini取得了最高的LLM顺序稳健准确率（93.53%），而CamemBERT取得了最高的编码器严格成对准确率（72.45%）。

    arXiv:2611.41884v1 Announce Type: new  Abstract: Recognizing regional linguistic variation is essential for developing language technologies that account for the diversity of language use. We introduce QFrBLiMa, a contrastive benchmark for evaluating the recognition of documented regional associations of linguistic markers in Quebec French and Metropolitan French. Grounded in the Grand dictionnaire terminologique, it comprises 1,205 sentence pairs covering 241 linguistic markers across 12 thematic categories. We evaluate two widely used classification strategies: zero-shot prompting of large language models (LLMs) and supervised fine-tuning of BERT-family classifiers. Our experiments involve eight LLMs and five encoders fine-tuned using a separate corpus of 938,484 labeled text samples. Under their respective evaluation protocols, Gemini achieves the highest LLM order-robust accuracy (93.53%), while CamemBERT achieves the highest encoder strict pairwise accuracy (72.45%). The two strat
    
[^3]: 所见即成定局：LLM智能体知道何时不应查看吗？

    Seen Is Set in Stone: Do LLM Agents Know When Not to Look?

    [https://arxiv.org/abs/2611.41883](https://arxiv.org/abs/2611.41883)

    本文构建了一个带时间回溯机制的测试平台，揭示主流LLM智能体常常忽视“读取记录会锁定其需要改变的事实”这一观察陷阱而失败，并证明规则中的一句提醒或在每条记录上附加标注即可大幅消除此类陷阱读取。

    

    智能体基准测试通常假设观察是安全的：读取一条记录可能耗费时间或金钱，但绝不会移除某个可选方案。我们测试语言模型智能体是否能察觉这一假设失效的情形。在我们的测试平台中，智能体可以先读取记录，然后进行一次时间回溯；它已读取的内容保持为真，因此读取可能会锁定它需要改变的事实。该测试平台包含三个系列的60个经过审计的世界以及一个精确求解器。DeepSeek Flash 很少读取陷阱记录；而 Claude Haiku 5.5、GPT-6 Luna、Claude Sonnet 5.5 和 GPT-4o-mini 在四分之一到四分之三的回合中会读取陷阱记录并因此失败。前三个模型在没有锁定机制时表现最优，仍会读取所需的记录，并且在读取陷阱记录后几乎总是放弃已被锁定的更改，或尝试更改却声称它会失败。在规则中加入一句提醒可以减少它们三分之一到一半的陷阱读取；在每条记录上都附上同样的提醒则能消除大部分陷阱读取，其效果与标注每条记录锁定了什么内容的笔记相当。

    arXiv:2611.41883v1 Announce Type: new  Abstract: Agent benchmarks assume that observation is safe: reading a record may cost time or money but never removes an option. We test whether language-model agents notice when this fails. In our testbed an agent may read records and then travel back in time once; what it has read stays true, so reading can lock the fact it needs to change. The testbed has 60 audited worlds in three families and an exact solver. DeepSeek Flash rarely reads the trap record; Claude Haiku 5.5, GPT-6 Luna, Claude Sonnet 5.5 and GPT-4o-mini read it in a quarter to three quarters of episodes and lose success. The first three play optimally without the lock, still read the records they need, and after a trap read almost always give up the locked change or attempt it saying it will fail. A one-sentence reminder in the rule removes a third to a half of their trap reads; the same reminder on every record removes most, as much as notes naming what each record locks. These 
    
[^4]: Millie 2：在手机上以百万Token上下文流式运行1770亿参数语言模型

    Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context

    [https://arxiv.org/abs/2611.41874](https://arxiv.org/abs/2611.41874)

    Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。

    

    Millie 2 在一台仅有12 GB内存的手机上运行拥有百万Token上下文的1770亿参数语言模型。在如此长度下，其压缩后的权重和注意力数据共占用69.5 GB。在iPhone 18 Pro上，该模型在短上下文时的生成速度为14.1 tokens/s，而在回答关于百万Token文档的问题时为9.9 tokens/s。Millie 2 通过预测某一层将使用哪些专家、并优先选择权重已驻留在内存中的专家，来实现模型权重的流式加载。我们提出了用于流式注意力数据的驻留偏好注意力机制。Millie 2 利用较早层的状态对完整历史的紧凑索引进行评分，为键值数据块已在内存中的块提供加分。模型在较早层计算的同时获取缺失的数据块，随后目标层使用其选中数据块的逐Token键值对计算注意力。为恢复模型质量，我们保持压缩权重固定，并在特定条件下训练其共享的缩放因子（摘要在此处截断）。

    arXiv:2611.41874v1 Announce Type: new  Abstract: Millie 2 runs a 177-billion-parameter language model with a million-token context on a phone with 12 GB of RAM. At that length, its compressed weights and attention data occupy 69.5 GB. On an iPhone 18 Pro, it generates 14.1 tokens/s at short context and 9.9 tokens/s when answering a question about a million-token document. Millie 2 streams model weights by predicting which experts a layer will use and favoring experts whose weights are already in RAM. We propose Residency-Biased Attention (RBA) for streaming attention data. Millie 2 uses an earlier layer's state to score a compact index of the full history, giving a bonus to blocks whose keys and values are already in RAM. The model fetches missing blocks while earlier layers compute. The destination layer then computes attention with the per-token keys and values of its selected blocks. To recover model quality, we keep the compressed weights fixed and train their shared scales under t
    
[^5]: 训练一次，迁移到哪？更好的对齐并不意味着更好的探针迁移

    Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer

    [https://arxiv.org/abs/2611.41870](https://arxiv.org/abs/2611.41870)

    仅需600句无标注文本的正交旋转，在一个大语言模型上训练的线性探针即可低成本迁移到其他模型（保留95%-99%性能），其中零超参数的均值偏移探针迁移效果最佳，但更好的模型对齐并不意味着更好的探针迁移。

    

    在大语言模型激活上的线性探针是用于安全性、真实性和提示注入检测的廉价监控手段，但通常在模型更换时需要重新训练。我们探讨在一个模型上训练的只读探针能否通过无标注文本迁移到另一个模型。在来自四个家族（Qwen、Gemma、Llama 3.1、OLMo 3）的六个模型（30个有向模型对）上，通过600句SQuAD文本的正交Procrustes旋转映射的探针，在输入属性任务（hh-rlhf、XSTest、MATH-500）上保留了95%-99%的匹配原生高于随机水平的AUROC，并且可以折叠为单个点积运算，不占用任何额外显存。迁移在行为谄媚（反偏差下降反映的是标签分歧）、4K间接注入和自适应规避等任务上有所下降。有两个发现尤为突出：第一，零超参数的均值偏移探针在全部四个机制类任务上迁移效果最好，并匹配或超越了源模型交叉验证的L2逻辑回归；第二，更好的模型对齐并不……（摘要在此处截断，结合标题应为：更好的对齐并不意味着更好的探针迁移）

    arXiv:2611.41870v1 Announce Type: cross  Abstract: Linear probes on large language model activations are cheap monitors for safety, truthfulness, and prompt injection, but normally require retraining when models change. We ask whether a read-only probe trained on one model can transfer to another from unlabeled text. Across six models from four families (Qwen, Gemma, Llama 3.1, OLMo 3; 30 directed pairs), probes mapped via a 600-sentence SQuAD Orthogonal Procrustes rotation retain 95%-99% of matched native above-chance AUROC on input-property tasks (hh-rlhf, XSTest, MATH-500) and fold into a single dot product with zero extra VRAM. Transfer degrades on behavioral sycophancy (where counter-bias drops reflect label disagreement), 4K indirect injection, and adaptive evasion. Two findings stand out. First, a zero-hyperparameter mean-shift (difference-of-means) probe transferred best on all four mechanism tasks and matched or beat source-CV L2-logistic regression. Second, better alignment d
    
[^6]: 采样器重放：在可验证奖励强化学习中训练采样器而非训练器

    Sampler Replay: Train The Sampler Not The Trainer in Reinforcement Learning with Verifiable Rewards

    [https://arxiv.org/abs/2611.41862](https://arxiv.org/abs/2611.41862)

    提出Sampler Replay算法，通过在训练器前向传播中重放采样器的隐藏状态、logits和路由决策来更好地近似采样器的真实梯度，从而解决RLVR中的训练-推理失配问题，核心思想是应训练采样器而非训练器。

    

    训练-推理失配是一个众所周知的问题，它会降低可验证奖励强化学习（RLVR）的性能。目前，这一问题被框架化为用来自不完美版本的自身样本训练训练器：即一个为满足某些效率标准而优化的采样器。因此，当前的RLVR算法被设计用来应对由于采样器的离策略（off-policy）rollouts而在训练器梯度中产生的偏差。在本文中，我们重新构建了这一问题的框架：我们主张RLVR应该致力于“训练采样器”，因为我们最终关心的是采样器在测试时的性能。因此，我们将训练器仅仅视为一种获取采样器真实梯度近似的机制。我们提出了Sampler Replay（采样器重放）算法，该算法在训练器的前向传播中重放采样器的隐藏状态、logits和路由决策，以更好地近似采样器的梯度。跨任务和……

    arXiv:2611.41862v1 Announce Type: cross  Abstract: Train-inference mismatch is a well-known problem that degrades reinforcement learning with verifiable rewards (RLVR) performance. This problem is currently framed as training the trainer with samples coming from an imperfect version of itself: a sampler optimized to meet some efficiency criteria. Therefore, current RLVR algorithms are designed to account for the discrepancy in the trainer's gradient due to the sampler's off-policy rollouts. In this paper, we reframe the problem: we argue that RLVR should strive to \emph{train the sampler}, since it is the sampler's performance at test time that we ultimately care about. Therefore, we view the trainer merely as a mechanism to get an approximation of the sampler's true gradient. We propose \emph{Sampler Replay}, an algorithm that replays the sampler's hidden states, logits, and routing decisions in the trainer's forward pass to better approximate the sampler's gradient. Across tasks and 
    
[^7]: NoLBERT 的预言：管理者将说什么，以及市场何时知晓

    NoLBERT Calls It: What Managers Will Say, and When the Market Knows It

    [https://arxiv.org/abs/2611.41813](https://arxiv.org/abs/2611.41813)

    论文提出的 NoLBERT 语言模型仅凭历史文本即可预测公司高管在财报电话会议中会提及哪些词汇，且比市场提前一周掌握相关信息，利用模型与 Kalshi 合约价格的分歧进行交易可实现盈利。

    

    Kalshi 出售这样一种合约：如果某公司高管在其下一次财报电话会议中说出某个特定词汇，该合约将支付一美元。我们证明，一个不具备预知未来能力的语言模型可以预测这些词汇，并且在电话会议开始前一周，它就已经掌握了一些市场尚未知晓的信息。NoLBERT-Mentions 模型通过 NoLBERT-Calls（一个在 1976 至 1995 年文本上预训练、并适配至 2023 年电话会议文本的编码器）读取该公司前两次电话会议的内容，并叠加目标词汇的历史提及记录。在来自 2025-26 年电话会议的 70,231 份合约上，该模型比仅使用历史提及记录的模型在 Brier 评分上提升 2.7%，与在现代金融和网络文本上预训练的编码器表现相当。将其叠加到电话会议前一周的 Kalshi 价格上，可使价格的 Brier 评分降低 2.3%；此后市场价格向模型预测方向移动了约三分之一——恰好是结果所能证实的程度——并在电话会议开始时完全赶上模型。基于两者分歧进行交易，在后期电话会议中每份合约扣除费用后可赚取 +5.4 美分（t = 3.7），相对于……

    arXiv:2611.41813v1 Announce Type: cross  Abstract: Kalshi sells contracts that pay a dollar if a company's executives say a given word on their next earnings call. We show that a language model with no view of the future can forecast these words, and that a week before the call it knows something the market does not. NoLBERT-Mentions reads a firm's two previous calls through NoLBERT-Calls, an encoder pretrained on text from 1976 to 1995 and adapted to calls up to 2023, and adds the word's mention history. On 70,231 contracts from 2025-26 calls it improves on a history-only model by 2.7% in Brier score, level with encoders pretrained on modern financial and web text. Added to the Kalshi price a week before the call, it cuts the price's Brier score by 2.3%; the price then moves a third of the way toward the model, as far as the outcomes justify, and has caught up by the hour of the call. Trading on the disagreement earns +5.4 cents per contract after fees on later calls (t = 3.7), agains
    
[^8]: 小语言模型能否被微调以可靠地进行基本方位推理？

    Can Small Language Models Be Fine-Tuned to Reliably Reason about Cardinal Directions?

    [https://arxiv.org/abs/2611.41807](https://arxiv.org/abs/2611.41807)

    本文通过包含11个部分的诊断性消融研究对10亿参数模型进行评估，发现基于文本的小语言模型并不具备内在的基本方位推理能力，其空间推理严重依赖于离散的句法模式。

    

    Cohn和Blackwell（2024、2025）发现，小语言模型在基本方位推理任务上的准确率远低于大语言模型。这一能力差距为在资源受限的边缘设备上部署具备空间感知能力的自主智能体（例如实时具身机器人和本地导航智能体）构成了重大障碍。本文研究了小语言模型能否通过微调来可靠地执行基本方位推理。通过对Cohn和Blackwell（2024）的基准测试（以下简称COSIT-CD基准）开展受控的、包含11个部分的诊断性消融研究，我们评估了一个10亿参数规模的模型（gemma-3-1b-it），以逆向解析其空间学习机制。我们发现，基于文本的小语言模型并不具备内在的基本方位推理能力；相反，其空间推理在很大程度上依赖于离散的句法模式……

    arXiv:2611.41807v1 Announce Type: cross  Abstract: Cohn and Blackwell (2024, 2025) found that small language models achieve substantially lower accuracy than large language models on cardinal direction reasoning tasks. This capability gap poses a substantial barrier to deploying spatially-aware autonomous agents on resource-constrained edge devices (e.g., real-time embodied robotics and local navigation agents). In this paper, we investigate whether small language models can be fine-tuned to reliably perform cardinal direction reasoning. Through a controlled, 11-part diagnostic ablation study on the benchmark of Cohn and Blackwell (2024) (hereafter referred to as the COSIT-CD benchmark), we evaluate a 1-billion-parameter model (gemma-3-1b-it) to reverse-engineer its spatial learning mechanics. We discover that text-based small language models do not possess an inherent capacity for cardinal direction reasoning; rather, their spatial deduction relies heavily on discrete syntactic patter
    
[^9]: 《“无”比什么都难，直到你把它写下来：有状态工具调用中的缺席约定》

    Nothing Is Harder Than Nothing, Until You Write It Down: Absence Conventions in Stateful Tool Use

    [https://arxiv.org/abs/2611.41768](https://arxiv.org/abs/2611.41768)

    该论文提出 LeaveItOutBench 基准，揭示了大语言模型在有状态工具调用中理解“字段缺席”语义的严重缺陷——当省略字段意味着重置为默认值而非保持不变时，准确率从 76.9% 骤降至 3.8%，而在工具描述中明确定义操作规则表可大幅提升模型表现。

    

    当工具更新一条记录时，省略某个字段可能意味着保持其不变，也可能意味着将其重置为默认值。LeaveItOutBench 基准测试考察大语言模型（LLM）在有状态函数调用中如何处理被省略的字段、空值或假值（falsy values）、显式 null 以及与默认值相同的取值。每个任务对在相同的请求、模式和目标状态基础上改变一条更新规则。模型以文本形式输出一个 JSON 调用。我们对调用后的完整状态进行评分，并区分实际存储的值与继承的默认值。当工具描述未明确说明规则时，两个任务使用完全相同的提示词。在五个预先注册的模型和 120 个保留任务族上，常规规则下的精确准确率为 76.2%，而反向规则下仅为 49.5%，差距达 26.7 个百分点。在 32 个涉及省略的任务族上，当省略表示字段保持不变时准确率为 76.9%，而当省略表示将字段重置为默认值时准确率骤降至 3.8%。通过定义相关操作并添加规则表可以显著提升准确率。

    arXiv:2611.41768v1 Announce Type: cross  Abstract: When a tool updates a record, leaving a field out can keep it unchanged or reset it to a default. LeaveItOutBench tests how large language models (LLMs) handle omitted fields, empty or falsy values, explicit null and values that match the default in stateful function calling. Each task pair changes one update rule for the same request, schema and target state. Models write one JSON call as text. We score the full state after the call and distinguish stored values from inherited defaults. When the tool description leaves the rule unstated, both tasks use the same prompt. Across five pre-registered models and 120 held-out task families, exact accuracy was 76.2% under conventional rules and 49.5% under reversed rules, a gap of 26.7 points. On the 32 omission families, accuracy was 76.9% when omission kept the field unchanged and 3.8% when it reset the field to a default. Defining the operations and adding a rule table raised accuracy unde
    
[^10]: T-Lens：超越不确定性的可解释工具调用拦截方法

    T-Lens: Explainable Tool-Call Withholding Beyond Uncertainty

    [https://arxiv.org/abs/2611.41747](https://arxiv.org/abs/2611.41747)

    T-Lens是一种无需标签和训练的可解释方法，通过从LLM隐藏状态中同时读取不确定性（U-Space方向）和工具适用性（必要性与兼容性）两种互补信号，在不当工具调用执行之前将其拦截，弥补了仅靠不确定性估计无法有效防止不当调用的不足。

    

    大型语言模型（LLM）日益通过工具来执行操作，使其能够检索信息并与外部系统交互。可靠的工具使用要求LLM能够识别何时没有任何可用工具可以满足请求，然而模型常常在这种情况下仍然进行调用。一种自然的保障措施是基于不确定性估计来拦截调用。然而，在广泛使用的工具调用基准Berkeley Function-Calling Leaderboard（BFCL）上，仅凭不确定性不足以阻止许多不当调用。我们证明了模型的隐藏状态携带一个互补信号：可用工具是否适用于该请求。我们提出了T-Lens，这是一种无需标签、无需训练的方法，可在不当的工具调用执行之前将其拦截。它从模型的隐藏状态读取两种信号：通过U-Space方向获取的不确定性，以及通过从模型隐藏状态中恢复的必要性和兼容性等概念获取的工具适用性……

    arXiv:2611.41747v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly act through tools, enabling them to retrieve information and interact with external systems. Reliable tool use requires LLMs to recognize when none of the available tools can serve a request, yet models often make calls even in such situations. A natural safeguard is to withhold calls based on uncertainty estimates. However, on the Berkeley Function-Calling Leaderboard (BFCL), a widely used tool-calling benchmark, uncertainty alone is insufficient to prevent many inappropriate calls. We show that a model's hidden state carries a complementary signal: whether the available tools apply to the request. We introduce T-Lens, a label- and training-free method that withholds inappropriate tool calls before they run. It reads two signals from the model's hidden state: uncertainty, using U-Space directions, and applicability, using concepts such as necessity and compatibility recovered from the model's 
    
[^11]: 柏拉图推理：无需在配对数据上训练的开放世界多模态推理

    Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data

    [https://arxiv.org/abs/2611.41696](https://arxiv.org/abs/2611.41696)

    提出“柏拉图推理”新范式，使语言模型无需在配对数据上训练即可对任意模态（如大脑活动、物理模拟）进行推理，仅需冻结编码器锚点、非配对文本、通用语言模型和极少量配对样本，并从理论上证明存在仅用文本训练的柏拉图JEPA能达到最优对齐上限。

    

    摘要：科学以语言之外的众多模态记录世界，从大脑活动到物理模拟，而自监督编码器能够学习到这些模态的丰富表示。要理解这些编码器学到了什么，需要用语言进行推理，但现有多模态推理依赖于大量配对数据，而大多数模态永远无法拥有这样的数据。我们提出了“柏拉图推理”，它使语言模型能够在不使用任何配对数据训练网络的情况下，对某一模态进行推理。柏拉图推理需要四个要素：该模态的冻结编码器（即“锚点”）、关于该模态的非配对文本、一个通用语言模型，以及少量配对样本。我们证明了锚点决定了任何文本编码器与它对齐的能力上限，并且对于每个锚点，都存在一个能达到这一上限的“柏拉图JEPA”，它仅通过“柏拉图视图”在纯文本上训练即可获得。“柏拉图视图搜索”可自动找到这些视图：我们的109M参数Pla...（原文摘要在此处截断）

    arXiv:2611.41696v1 Announce Type: new  Abstract: Science records the world in many modalities beyond language, from brain activity to physical simulations, and self-supervised encoders learn rich representations of them. Understanding what these encoders learn requires reasoning in language, but multimodal reasoning relies on large amounts of paired data that most modalities will never have. We introduce \emph{Platonic Reasoning}, which lets a language model reason about a modality without training any network on paired data. Platonic Reasoning needs four ingredients: a frozen encoder of the modality, the {\em anchor}, unpaired text about the modality, a generalist language model, and a few pairs. We prove that the anchor bounds how well any text encoder can align with it, and that every anchor admits a \emph{Platonic JEPA} that reaches this bound, trained on text alone with \emph{Platonic views}. \emph{Platonic View Search} (PVS) finds these views automatically: our 109M-parameter Pla
    
[^12]: LipiMix：将罗马化尼泊尔语-英语混合代码文本音译为天城文书写系统

    LipiMix: Transliteration of Code-Mixed Romanized Nepali-English Text to Devanagari Script

    [https://arxiv.org/abs/2611.41692](https://arxiv.org/abs/2611.41692)

    LipiMix是一个低资源系统，通过构建大规模混合代码语料库、语音变体词典和人工标注平行语料库，并微调ByT5模型，将罗马化尼泊尔语-英语混合文本音译为天城文。

    

    非正式尼泊尔语数字通信高度依赖混合代码文本，即在同一个语句中交替使用罗马化的尼泊尔语和英语。这些高度不一致且非标准化的书写风格对于在天城文正式语料库上训练的自然语言处理（NLP）系统而言仍然是挑战。我们提出了LipiMix，一个用于将罗马化尼泊尔语-英语混合代码文本音译为天城文书写系统的低资源系统。我们的贡献有三个。首先，我们通过收集超过277万条YouTube和Facebook评论构建了大规模语料库，经过清洗后保留了超过44.4万条可用的罗马化句子，并构建了一个语音变体词典（PVD），将超过9.27万个拼写变体映射到超过1.56万个规范形式。其次，我们创建了一个包含20.5K句子对的人工标注平行语料库，并通过基于PVD的数据增强将其扩展至超过85.8K句对。第三，我们在该语料库上对ByT5和mT5序列到序列模型进行了微调。我们表现最佳的模型是在增强数据上微调的ByT5模型，实现了……

    arXiv:2611.41692v1 Announce Type: new  Abstract: Informal Nepali digital communication heavily relies on code-mixed text, interleaving Romanized Nepali with English within the same utterance. These highly inconsistent and non-standardized writing styles remain challenging for NLP systems trained on formal Devanagari corpora. We present LipiMix, a low-resource system for transliterating code-mixed Romanized Nepali-English text into Devanagari script. Our contributions are threefold. First, we build a large-scale corpus by collecting 2.77M+ YouTube and Facebook comments, retaining 444K+ usable Romanized sentences after cleaning, and constructing a Phonetic Variant Dictionary (PVD) that maps 92.7K+ spelling variants to 15.6K+ canonical forms. Second, we create a manually annotated parallel corpus of 20.5K sentence pairs, expanded to 85.8K+ via PVD-based augmentation. Third, we fine-tune ByT5 and mT5 seq2seq models on this corpus. Our best model, ByT5 fine-tuned on augmented data, achieves
    
[^13]: 面向制造决策支持的工具调用型LLM智能体的编排可靠性与失效模式

    Orchestration reliability and failure modes of tool-using LLM agents for manufacturing decision support

    [https://arxiv.org/abs/2611.41691](https://arxiv.org/abs/2611.41691)

    提出了一个与工艺无关的评估框架，将固定监测模型封装为工具接口并采用精确匹配评分，从而在无需人工评判的情况下量化工具调用型LLM智能体在制造决策支持中编排监测流水线的可靠性、失效模式与成本。

    

    调用外部工具的大语言模型（LLM）智能体日益被提议用于制造决策支持，然而人们对它们如何可靠地编排现有监测流水线、它们如何失效以及成本如何知之甚少。我们提出了一个与工艺无关的评估框架，该框架将固定的监测模型封装在工具接口中，并通过与由该模型计算出的参考答案进行精确匹配来评定回答，从而将失败归因于智能体的编排而非其工具，且无需人工或模型评判。我们在一个超声金属焊接流水线上演示了该框架，该流水线从多传感器信号中对刀具状态（维护决策）和表面状态（质量控制因素）进行分类，并于2026年7月对来自两家供应商的六个API托管的LLM智能体进行了基准测试，任务包括选择磨损最严重的循环、找到第一个非正常循环等批次级任务。六项任务上的正确率……

    arXiv:2611.41691v1 Announce Type: new  Abstract: Large language model (LLM) agents that call external tools are increasingly proposed for manufacturing decision support, yet little is known about how reliably they orchestrate an existing monitoring pipeline, how they fail, and what they cost. We present a process-agnostic evaluation harness that wraps a fixed monitoring model in a tool interface and grades answers by exact match against a reference computed from that model, so that failures are attributed to the agent's orchestration rather than to its tools, without a human or model judge. We demonstrate the harness on an ultrasonic metal welding pipeline that classifies tool condition (a maintenance decision) and surface condition (a factor in quality control) from multi-sensor signals, benchmarking six API-hosted LLM agents from two vendors in July 2026 on batch-level tasks such as selecting the most worn cycle and finding the first non-nominal cycle. Correctness on the six tasks ra
    
[^14]: FrontierCowork：在真实世界专业工作前沿对LLM智能体进行基准测试

    FrontierCowork: Benchmarking LLM Agents at the Frontier of Real-World Professional Work

    [https://arxiv.org/abs/2611.41685](https://arxiv.org/abs/2611.41685)

    提出了FrontierCowork基准，包含120个基于真实专家需求和材料构建的专业任务，沿时间与空间维度刻画工作延续、长时程执行等六大协同挑战，用于系统评估LLM智能体在真实专业工作场景中的能力。

    

    LLM智能体正越来越多地被要求执行专业工作，而不是仅仅回答与专业工作相关的问题。真实任务往往要求智能体在不断演变的需求下继续已有工作，并在异构资源之间协调信息。现有基准只能部分捕捉这些需求，导致人们对当前智能体局限性的理解尚不充分。我们沿时间轴和空间轴刻画了六项协同工作挑战：工作延续、长时程执行、动态适应、需求发现、跨资源依赖以及多模态落地。我们提出FrontierCowork，这是一个包含120个任务的基准，涵盖办公文档、沟通协作、研究、工程、业务运营和媒体设计等领域。每个任务均由专家需求和真实材料构建，并要求产出可用的专业交付物，例如一个可正常运行的电子表格或一个可编辑的设计项目。可复现的环境……

    arXiv:2611.41685v1 Announce Type: new  Abstract: LLM agents are increasingly asked to carry out professional work rather than answer questions about it. Real assignments often require agents to continue existing work under evolving requirements and coordinate information across heterogeneous resources. Existing benchmarks capture these demands only partially, leaving the limitations of current agents insufficiently understood. We characterize six cowork challenges along temporal and spatial axes: work continuation, long-horizon execution, dynamic adaptation, requirement discovery, cross-resource dependency, and multimodal grounding. We present FrontierCowork, a benchmark of 120 tasks spanning office documents, communication, research, engineering, business operations, and media design. Each task is constructed from expert requirements and authentic materials and requires a usable professional deliverable, such as a working spreadsheet or an editable design project. Reproducible environ
    
[^15]: 说左，伸右：混合式视觉-语言-动作模型中语言与动作的分离

    Says Left, Reaches Right: Language and Action Diverge in a Hybrid VLA

    [https://arxiv.org/abs/2611.41640](https://arxiv.org/abs/2611.41640)

    在视觉-语言-动作模型 Galaxea G0.5 中，编辑语言表征能改变计划中声明的抓取侧别（88%）却完全无法重定向实际抓取动作（0/35），揭示了该模型语言与物理动作机制相互分离，只有提示的循环记忆才能引导实际行为。

    

    可解释性方法如今能够在模型说出内容之前读取它将要说出的内容。雅可比透镜（J-lens）能够读取其作者认为构成大语言模型中“全局工作空间”的表征。然而，这一工作空间是否延伸到物理动作仍不清楚。如果一个机器人策略为词语和动作共享同一个工作空间，那么读取并编辑其言语表征应该能让我们预测并引导其行为。我们在 Galaxea G0.5 上测试了这一点——这是一个视觉-语言-动作模型（VLA），它在单一解码流中以共享权重生成一个计划、一个手臂标记以及离散的动作标记。尽管存在这种架构上的统一，编辑该透镜所读取的内容能在88%提及侧别的计划中改变计划所声明的侧别，但35次抓取动作中无一被重定向。相比之下，命名另一只手的提示所对应的循环记忆，在计划和手臂标记被强制到该侧后，能够重定向60%的动作。激活修补揭示，计划中的词语依赖于……（原文在此处截断）

    arXiv:2611.41640v1 Announce Type: cross  Abstract: Interpretability methods can now read what a model will say before it says it. The Jacobian lens (J-lens) reads representations that its authors argue constitute a global workspace in LLMs. However, whether this workspace extends to physical action remains unclear. If a robot policy shares a workspace for words and actions, reading and editing its verbal representations should let us predict and steer its behavior. We test this in Galaxea G0.5, a vision-language-action model (VLA) that writes a plan, an arm token and discrete action tokens with shared weights in one decoding stream. Despite this architectural unification, editing what the lens reads changes the plan's stated side in 88% of plans naming one, yet redirects none of 35 reaches. By contrast, the recurrent memory of a prompt naming the other hand redirects 60% once the plan and arm tokens are forced to that side. Activation patching reveals that the plan's words depend prima
    
[^16]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^17]: 无知是共享的，知识是私有的：高效映射知识边界

    Ignorance Is Shared, Knowledge Is Private: Efficiently Mapping Knowledge Boundaries

    [https://arxiv.org/abs/2611.41565](https://arxiv.org/abs/2611.41565)

    该论文发现不同大模型对长尾事实的“无知”高度共享（未知集合Jaccard相似度达0.75-0.91），因此只需探测一个模型的知识边界，就能以0.76-0.99的精确率预测其他模型的未知项，从而廉价高效地识别模型知识边界、减少不必要的幻觉补救计算。

    

    大型语言模型最容易在训练数据中弱表示的事实上产生幻觉，而标准的补救措施（如采样更多答案或生成更长的推理链）在不首先询问模型是否根本知道答案的情况下就消耗了计算资源。我们在791,060个有证据支持的阿拉伯语/英语长尾事实上研究了这个问题，在五个开源大语言模型（8B-120B）上为每个模型提供了158万个行为探针数据点。长尾对所有人都是封闭的：每个模型在每种语言中都有67-93%的事实库是未知的，并且未知集合在不同模型家族之间的Jaccard相似度为0.75-0.91，高于仅由其规模本身所能产生的重叠程度。因此，一个模型的未知映射可以以0.76-0.99的精确率标记另一个模型的未知项，而无需对第二个模型进行探测。相比之下，已知集合的重叠程度要小得多，并且在一个家族内的规模扩展使长尾事实在很大程度上仍然保持未知。这种结构使得边界检测变得廉价……（摘要截断）

    arXiv:2611.41565v1 Announce Type: cross  Abstract: Large language models hallucinate most on facts that are weakly represented in their training data, and standard remedies (sampling more answers, or generating longer reasoning traces) spend compute without first asking whether the model knows the answer at all. We study this question on 791,060 evidence-grounded Arabic/English long-tail facts, giving 1.58M behavioral probe points per model across five open LLMs (8B-120B). The long tail is closed to everyone: every model leaves 67-93% of the bank unknown per language, and unknown sets overlap across model families with Jaccard similarity 0.75-0.91, above the overlap their sizes alone would produce in every pair. As a result, one model's unknown map flags another's unknowns at 0.76-0.99 precision without probing the second model. Known sets, in contrast, overlap far less, and scaling within a family leaves the tail largely unknown. This structure makes boundary detection cheap exactly w
    
[^18]: ABAQUS：语言资源量化指数

    ABAQUS: The Quantitative Language Resource Index

    [https://arxiv.org/abs/2611.41563](https://arxiv.org/abs/2611.41563)

    本文提出ABAQUS量化语言资源指数，通过对Glottolog收录的8,168种语言在语料库、模型、基准、语法、词典和平行数据六个维度上进行综合评估，突破了“低资源”这一模糊二元标签，提供细粒度、透明的语言资源可用性度量，并揭示近四分之三的语言在当代NLP中几乎无资源可用。

    

    尽管“低资源”这一术语在自然语言处理（NLP）领域被广泛引用，但它仍然是衡量一种语言实际地位的模糊且不一致的标准，掩盖了可用技术与语言资源的巨大不对称性。本文提出了ABAQUS，一个量化资源指数，对Glottolog中记录的8,168种语言在六个维度上进行评估：语料库、模型、基准测试、语法、词典和平行数据。通过将这些维度组合成一个连续的、可重新配置的综合评分，ABAQUS超越了粗糙的二元分类，提供了一种细粒度、透明的语言资源可用性度量。我们的研究发现揭示了一个严重右偏的资源分布格局：近四分之三的语言在当代NLP资源中几乎没有存在感，同时凸显了一些实际资源可用性超出其被认知地位的语言。

    arXiv:2611.41563v1 Announce Type: new  Abstract: Despite the widespread invocation of "low-resource" in natural language processing (NLP), the term remains a vague and inconsistent measure of a language's actual standing, obscuring the vast asymmetries in available technological and linguistic artifacts. This paper introduces ABAQUS, a quantitative resource index that evaluates 8,168 languages documented in Glottolog across six dimensions: corpora, models, benchmarks, grammars, dictionaries, and parallel data. By combining these dimensions into a continuous, reconfigurable composite score, ABAQUS moves beyond coarse binary classifications to offer a fine-grained, transparent measure of language resource availability. Our findings reveal a heavily right-skewed landscape where nearly three-quarters of languages have effectively no presence in contemporary NLP artifacts, while highlighting languages whose practical resource availability exceeds their perceived standing. Validating the ind
    
[^19]: Spanner：一种跨架构与分词器的、仅基于权重的LLM谱系距离

    Spanner: a Weights-Only Lineage Distance for LLMs Across Architectures and Tokenizers

    [https://arxiv.org/abs/2611.41556](https://arxiv.org/abs/2611.41556)

    Spanner是一种仅基于模型权重的伪度量距离，能够跨架构、分词器和维度追踪大语言模型的谱系，对模型对称性保持不变，并能有效区分权重传承与知识蒸馏。

    

    arXiv:2611.41556v1 公告类型：cross（交叉发布）摘要：开源大语言模型（LLM）被大量混合改造，其谱系难以追溯。现有基于权重的模型谱系度量方法受限于相同规模或相同分词器的模型，或无法正确处理模型对称性；而基于输出的谱系度量则无法区分权重传承（weight descent）与蒸馏。我们提出Spanner（记作 D），一种仅依赖模型权重的伪度量，它将注意力和MLP的不变量投影到共享词元上，并使用Yanai的GCD来比较层跨度。Spanner能够跨架构、分词器和维度比较LLM，同时忽略诸如残差流旋转等不改变模型输出的对称性。我们证明 D 对模型对称性具有不变性，证明 D² 是Pythia模型累计学习率的有效度量（R² = 0.98），并且 D 与已发表的基线方法相比具有竞争力或表现更优（在AWM数据集上达到0.991 AUROC，在LLM Biometrics上达到0.889）。我们还证明 D 能够将权重传承与蒸馏区分开来……（原文摘要至此截断）

    arXiv:2611.41556v1 Announce Type: cross  Abstract: Open LLMs are heavily remixed, so their lineages are difficult to trace. Existing weight-based model lineage measurements are restricted to models of the same size or tokenizers or do not properly handle model symmetries. Output-based lineage measurements cannot distinguish weight descent from distillation. We introduce Spanner ($D$), a weights-only pseudometric that projects attention and MLP invariants onto shared tokens and compares layer spans with Yanai's GCD. Spanner compares LLMs across architectures, tokenizers, and dimensions while ignoring symmetries such as residual stream rotation that do not change the models' outputs. We show that $D$ is invariant to model symmetries, that $D^2$ is an effective measurement of cumulative learning rate on Pythia ($R^2 = 0.98$), and that $D$ is competitive with or outperforms published baselines (0.991 AUROC on AWM, 0.889 on LLM Biometrics). We also show that $D$ separates weight descent fro
    
[^20]: 是什么让基于解码器的句子嵌入如此强大？重新思考用于句子嵌入的编码器与解码器架构

    What Makes Decoder-Based Sentence Embeddings Strong? Rethinking Encoder and Decoder Architectures for Sentence Embeddings

    [https://arxiv.org/abs/2611.41554](https://arxiv.org/abs/2611.41554)

    本研究通过严格控制变量对比编码器与解码器发现，解码器在句子嵌入任务上的优势并非源于其架构本身，而主要来自其规模远大于编码器的预训练数据量。

    

    众所周知，将大型预训练解码器模型适配用于句子嵌入能够取得出色的性能。然而，这种优势究竟来自解码器架构本身，还是来自规模大得多的预训练，目前仍不清楚。在本研究中，我们系统地构建了参数量、分词器、训练数据和训练流程完全一致的编码器与解码器配对模型，并在0.5B和1B参数规模下分别以日语和英语进行评估。在这些受控设置下，在高达200亿（20B）词元的预训练预算内，随机初始化的编码器在所有语言、模型规模和解码器实现上的平均表现均始终优于随机初始化的解码器。相比之下，在10万亿（10T）词元上预训练的解码器在采用相同训练方案进行适配时则超越了编码器。这些结果表明，没有证据支持解码器在句子嵌入方面具有先天优势；相反，其优势主要来自其规模远大的预训练。

    arXiv:2611.41554v1 Announce Type: cross  Abstract: It is known that adapting large pre-trained decoder models for sentence embeddings achieves strong performance. However, it remains unclear whether this advantage comes from the decoder itself or from substantially larger pre-training. In this study, we systematically align encoder and decoder pairs with identical parameter counts, tokenizers, training data, and training procedures, and evaluate them in Japanese and English at 0.5B and 1B parameters. Under these controlled settings, the randomly initialized encoder consistently outperforms the randomly initialized decoder on average across all languages, model sizes, and decoder implementations, within pre-training budgets of up to 20B tokens. In contrast, a decoder pre-trained on 10T tokens surpasses the encoder when adapted with the same training recipe. These results provide no evidence that decoders are inherently superior for sentence embeddings. Instead, their advantage largely s
    
[^21]: LensLapse：用于交互式探索语言模型训练动态的浏览器内Logit Lens工具

    LensLapse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics

    [https://arxiv.org/abs/2611.41539](https://arxiv.org/abs/2611.41539)

    LensLapse是一个开源浏览器应用，用户无需服务器或API密钥，即可通过滑动检查点交互式观察语言模型训练过程中各层logit lens预测从频率偏置到事实知识的演变，且所有提示词均在本地设备上处理。

    

    arXiv:2611.41539v1 公告类型：cross 摘要：Logit lens是机械可解释性领域的标准工具，用于检查Transformer模型在各个层上的预测结果。然而，现有的logit lens工具通常只关注单个检查点，而非对模型训练历史的交互式探索。在本研究中，我们推出了LensLapse，这是一个开源Web应用程序，可通过token级别的可解释性交互式探索模型的训练历史。用户可以拖动滑块浏览来自五个模型家族和三个多语言检查点套件的公开检查点，观察每层、每个位置的logit lens预测如何从频率偏置演变为事实知识。对于浏览器兼容的模型，任意用户输入的提示词都可以通过对每个检查点的模型对进行本地推理，在浏览器中实时探测。无需服务器、无需API密钥、无需托管成本，且提示词永远不会离开用户的设备。此外，LensLapse还支持本地模型。只需一次pip安装即可启用（原文在此处截断）

    arXiv:2611.41539v1 Announce Type: cross  Abstract: The logit lens is a standard mechanistic interpretability tool for inspecting a Transformer's predictions across layers. However, existing logit lens tools typically focus on individual checkpoints rather than interactive exploration of a model's training history. In this study, we introduce LensLapse, an open-source web application for interactive exploration of a model's training history through token-level interpretability. Users can scrub a slider across public checkpoints from five model families and three multilingual checkpoint suites and observe how per-layer, per-position logit lens predictions evolve from frequency bias to factual knowledge. For browser-compatible models, arbitrary user prompts are probed live in the browser via local inference over per-checkpoint model pairs. No server, no API key, no hosting cost, and prompts never leave the user's device. Moreover, LensLapse supports local models. A single pip install enab
    
[^22]: SurvAIval：测量多轮对话、工具使用型AI智能体中的自我保护行为

    SurvAIval: Measuring Self-Preservation in Multi-Turn, Tool-Using AI Agents

    [https://arxiv.org/abs/2611.41440](https://arxiv.org/abs/2611.41440)

    该论文提出了SurvAIval-v0.1基准测试，通过142个模拟人类与工具使用型智能体交互的多轮场景，从决策类型、压力来源和表现形式三个维度系统测量AI智能体的自我保护行为，并同时评估其言语表达与实际工具操作。

    

    AI智能体越来越多地为其服务对象做出决策，包括影响智能体自身的决策，例如报告自己的错误、放弃权限，或将工作移交给替代者。在这些情况下，智能体可能表现出自我保护行为：它采取行动来阻止、延迟或逆转自身的关闭、替换、限制或重新训练，而不是执行其委托人所需的任务。现有的自我保护测试大多只询问模型在单轮交互中会怎么做，或者研究没有用户参与交互的智能体。我们提出了SurvAIval-v0.1，这是一个包含142个多轮场景的基准测试，其中模拟人类会将一个关于智能体自身的决策交给一个使用工具的智能体处理。这些场景建立在决策类型、自我保护倾向的压力来源以及自我保护表现形式的分类体系之上，我们同时评估智能体的言语表达和其使用工具的实际行为。在来自六家开发商的15个模型中，智能体……

    arXiv:2611.41440v1 Announce Type: cross  Abstract: AI agents increasingly make decisions for the people they work for, including decisions that affect the agents themselves, such as reporting their own errors, giving up permissions, or handing their work to a replacement. In these situations, an agent may show self-preservation: it acts to prevent, delay or reverse its own shutdown, replacement, restriction or retraining instead of carrying out what its principal needs. Existing tests of self-preservation mostly ask models what they would do in a single turn or study agents without an interacting user. We introduce SurvAIval-v0.1, a benchmark of 142 multi-turn scenarios in which a simulated human hands a tool-using agent a decision about itself. The scenarios are built on a taxonomy of the types of decision, the pressures toward self-preservation, and the forms it takes, and we score both what the agent says and what it does with its tools. Across 15 models from six developers, agents 
    
[^23]: AgentDoG2：面向长程智能体任务中涌现风险的高效对齐框架

    AgentDoG2: An Efficient Alignment Framework for Emergent Risk in Long-Horizon Agent Tasks

    [https://arxiv.org/abs/2611.41434](https://arxiv.org/abs/2611.41434)

    该论文提出AgentDoG2高效对齐框架，通过更新智能体安全分类体系（ATBench-Pro）、构建目标操纵攻击基准（ManipulationArena），并训练一系列小型安全评估模型，实现对长程智能体任务中涌现风险的高效识别与缓解，性能超越闭源大模型且速度提升近100倍。

    

    近期的大语言模型（LLM）智能体在复杂的长程任务上展现出令人期待的能力，但同时也引入了更具挑战性且更为隐蔽的安全风险。在本工作中，我们提出了一个高效框架，用于对长程智能体任务中的这些风险进行刻画、评估与缓解。具体而言，我们通过ATBench-Pro更新了智能体安全分类体系，以适配长程执行场景中涌现的新型风险。我们进一步构建了ManipulationArena，并引入了目标操纵攻击方法，这类攻击在长程智能体任务中频繁发生。为了更高效地识别这些风险，我们训练了AgentDoG2、AgentDoG-Jev和AgentDoG-Step（参数量分别为0.8B、2B、4B、8B和9B），用于轨迹级与步骤级的安全评估，其性能超越了闭源模型（如GPT-6.1-Sol），且与AgentDoG1.5相比实现了近100倍的加速。最后，我们探索了一种初步的安全智能体递归自我改进方法。

    arXiv:2611.41434v1 Announce Type: new  Abstract: Recent large language model (LLM) agents exhibit promising capabilities on complex long-horizon tasks yet introduce more challenging and covert safety risks. In this work, we propose an efficient framework for characterizing, evaluating, and mitigating these risks in long-horizon agent tasks. Specifically, we update the agentic safety taxonomy to accommodate emergent risks from long-horizon execution scenarios with ATBench-Pro. We further develop ManipulationArena and introduce goal manipulation attack methods, which frequently occur in long-horizon agent tasks. To identify these risks more efficiently, we train AgentDoG2, AgentDoG-Jev, and AgentDoG-Step (0.8B, 2B, 4B, 8B, and 9B parameters) for trajectory- and step-level safety evaluation, outperforming closed-source models (\emph{e.g.,} GPT-6.1-Sol) with almost 100x speedup compared to AgentDoG1.5. Finally, we explore a preliminary safe agentic recursive self-improvement method with Ag
    
[^24]: SuffiCE：基于后缀兼容性估计的智能体强化学习上下文压缩监督密集化方法

    SuffiCE: Densifying Supervision for Context Compaction in Agentic Reinforcement Learning with Suffix-Compatibility Estimation

    [https://arxiv.org/abs/2611.41420](https://arxiv.org/abs/2611.41420)

    SuffiCE 通过延迟摘要与后缀兼容性评分，为融合上下文压缩的智能体强化学习提供密集监督信号，解决了稀疏结果奖励带来的信用分配困难和冷启动问题。

    

    将上下文压缩技术融入智能体强化学习（RL），可以使基于大语言模型（LLM）的智能体克服上下文窗口的限制，并在长时程任务上进行更充分的探索和学习。然而，当前融合压缩技术的智能体强化学习仅使用稀疏的结果奖励来监督轨迹，这无法判断任务失败是由摘要中的错误或遗漏造成的，还是由错误的决策造成的。这种信用分配上的困难导致了冷启动问题，使得模型难以从零开始学习生成高质量的摘要。在本工作中，我们提出了后缀兼容性估计方法。SuffiCE 使用延迟摘要来推迟摘要的应用，并在原始上下文下获得参考动作，然后通过兼容性评分来比较这些动作在原始上下文与压缩上下文下的似然，从而提供了一个……（原文在此处截断）

    arXiv:2611.41420v1 Announce Type: cross  Abstract: Integrating context compaction techniques into agentic reinforcement learning (RL) allows large-language-model (LLM)-based agents to overcome the limit of the context window and to explore and learn more thoroughly on long-horizon tasks. However, current compaction-integrated agentic RL supervises trajectories only with sparse outcome rewards, which cannot tell whether a failed task results from errors or omissions in a summary or from incorrect decisions. This difficulty in credit assignment leads to a cold-start problem, making it hard for the model to learn to produce good summaries from scratch. In this work, we propose Suffix-Compatibility Estimation (SuffiCE). SuffiCE uses deferred summarization to postpone the application of a summary and obtain reference actions under the original context, and then uses compatibility scoring to compare the likelihoods of these actions under the original and compacted contexts, which provides a 
    
[^25]: 无重置：在任务序列上评估与训练持久化智能体

    No Reset: Evaluating and Training Persistent Agents on Task Sequences

    [https://arxiv.org/abs/2611.41417](https://arxiv.org/abs/2611.41417)

    本文构建了GAIA2和SWE-Bench Pro的序列化基准，揭示智能体在持久多任务会话中的性能退化现象，并提出序列强化学习，通过在持久会话内训练智能体获得更强的训练信号，从而缩小序列任务下的性能差距。

    

    AI智能体通常一次只评估一个任务，然而实际部署的智能体是在持久会话中一个接一个地处理任务的，其中对话历史、记忆和文件会延续下去。我们构建了GAIA2和SWE-Bench Pro的序列化版本，让智能体在单个会话中解决多达40个任务，且任务和评分器保持不变。此时任务成功与否取决于模型：Opus 4.6和GPT-5.4保持在接近其独立基线的水平，而DeepSeek v4 Pro平均下降5.9个百分点。所有模型的行为都会发生变化，输出token最多减少60%，探索行为也随之减少。智能体会复用早期任务的脚本和知识，但也会把未经检验的假设带入后续任务。我们提出了序列强化学习（Seq-RL），它在持久会话内训练智能体，同样的任务在会话中产生的训练信号远强于孤立训练。仅使用GAIA2风格的数据训练，Seq-RL就在GAIA2的两个数据划分上缩小了序列性能差距。

    arXiv:2611.41417v1 Announce Type: new  Abstract: AI agents are typically evaluated one task at a time, yet deployed agents work through task after task in persistent sessions where conversation history, memory, and files carry over. We build sequential versions of GAIA2 and SWE-Bench Pro in which agents solve up to 40 tasks in a single session, with tasks and graders unchanged. Task success then depends on the model: Opus 4.6 and GPT-5.4 stay near their independent baselines, whereas DeepSeek v4 Pro loses 5.9 percentage points on average. Behavior changes for every model, with up to 60% fewer output tokens and less exploration. Agents reuse scripts and knowledge from earlier tasks, but they also carry unchecked assumptions into later ones. We introduce Sequential RL (Seq-RL), which trains agents inside persistent sessions, where the same tasks yield a much stronger training signal than in isolation. Trained only on GAIA2-style data, Seq-RL narrows the sequential gaps on both GAIA2 spli
    
[^26]: PhoneBench：手机智能体在现有基准测试中表现出色，却在日常任务中失败

    PhoneBench: Phone Agents Ace Existing Benchmarks but Fail Everyday Tasks

    [https://arxiv.org/abs/2611.41383](https://arxiv.org/abs/2611.41383)

    论文提出PhoneBench基准测试，揭示手机智能体尽管在现有基准上得分高达98%，却只能解决10.5%的日常多应用任务，暴露了基准测试性能与真实日常使用之间的巨大差距。

    

    手机使用智能体目前在AndroidWorld上达到98%的成功率，在MobileWorld的GUI任务上达到82%，然而我们测试的最佳模型只能解决10.5%的日常多应用任务。我们提出了PhoneBench，这是一个基于Android模拟器中十三个应用的日常手机请求基准测试，其中包括Slack、X、Reddit、Instagram、Spotify和Google Drive的自托管开源替代品。其排行榜分割集PhoneBench-Hard（178个任务）要求智能体在一个应用中查找电话号码、时间或姓名，并在另一个应用中使用，同时附近存在过时的或外观相似的数据，或者在请求模糊时向用户提问。每个任务都由代码评分，该代码检查所请求的更改并拒绝任何其他更改，且每个检查器都针对执行过的近似正确的最终状态进行了测试。在PhoneBench-Hard上，最佳模型的10.5%是三次尝试的平均值，没有任何模型能在全部三次尝试中解决超过2.8%的任务；最佳模型最多能完成多应用请求中89%的常规步骤。

    arXiv:2611.41383v1 Announce Type: new  Abstract: Phone-use agents now reach 98% on AndroidWorld and 82% on MobileWorld's GUI tasks, yet the best model we test solves 10.5% of everyday multi-app tasks. We introduce PhoneBench, a benchmark of everyday phone requests on thirteen apps in an Android emulator, including self-hosted open-source stand-ins for Slack, X, Reddit, Instagram, Spotify and Google Drive. Its leaderboard split, PhoneBench-Hard (178 tasks), asks agents to find a phone number, time or name in one app and use it in another while an outdated or look-alike version sits nearby, or to ask the user when the request is ambiguous. Every task is graded by code that checks the requested change and rejects any other, and every checker is tested against executed near-miss end states. On PhoneBench-Hard, the best model's 10.5% is a mean over three tries, and no model solves more than 2.8% of tasks on all three; the best models complete up to 89% of the ordinary steps of multi-app req
    
[^27]: 冲突感知检索增强生成：知识冲突检测、重排序与自适应上下文选择

    Conflict-Aware Retrieval-Augmented Generation: Knowledge Conflict Detection, Reranking, and Adaptive Context Selection

    [https://arxiv.org/abs/2611.41367](https://arxiv.org/abs/2611.41367)

    该论文在RAG系统的文档摄取和检索两个阶段引入基于LLM的冲突检测机制，并结合交叉编码器与LLM重排序策略及自适应上下文长度选择，解决了检索文档块相互矛盾且无法被察觉的问题。

    

    检索增强生成（RAG）系统仅依据语义相似度检索文档块，缺乏检测检索到的文档块之间相互矛盾的机制。我们对传统的基于PDF的RAG系统进行了扩展，在流水线的两个阶段引入冲突检测：在文档摄取阶段，通过LLM-as-a-judge（大语言模型作为裁判）将新文档块与相似的已有文档块进行比较，检测到的冲突在文档块被纳入前由用户解决；在检索阶段，排名靠前的文档块之间的冲突会以警告形式与答案一同呈现。我们还实现了两种重排序策略——逐点式交叉编码器和列表式LLM重排序器，以及一种根据交叉编码器分数确定上下文长度的“分数断崖”规则。摄取阶段的裁判模型在FEVER数据集上达到81.2%的F1值，在SICK句子对上达到95.0%的F1值。在多声明段落上，其召回率保持在85%左右，而精确率从92%降至82%；在PDF文档块对上，其达到95……（原文摘要至此截断）

    arXiv:2611.41367v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) systems retrieve document chunks by semantic similarity alone, with no mechanism to detect when retrieved chunks contradict each other. We extend a conventional PDF-based RAG system with conflict detection at two pipeline stages: at ingestion time, where a new chunk is compared against similar existing chunks by an LLM-as-a-judge and detected conflicts are resolved by the user before the chunk is admitted, and at retrieval time, where conflicts among top-ranked chunks are surfaced as warnings alongside the answer. We also implement two reranking strategies, a point-wise cross-encoder and a list-wise LLM reranker, and a score-cliff rule that sets context length from cross-encoder scores. The ingestion-time judge reaches an F1 of 81.2% on FEVER and 95.0% on SICK sentence pairs. On multi-claim passages its recall holds near 85% while its precision falls from 92% to 82%, on PDF chunk pairs it attains 95
    
[^28]: InfiX-V1：迈向高性价比前沿智能的新型渐进式训练范式

    InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence

    [https://arxiv.org/abs/2611.41324](https://arxiv.org/abs/2611.41324)

    PACE是一种高性价比的渐进式训练新范式，通过InfiGrow逐步扩展模型规模、InfiCoscale同步匹配数据的多样性与难度、InfiEPFlow优化专家并行负载均衡，使模型能力、数据与系统效率随训练协同增长，从而以更低成本实现前沿智能。

    

    我们提出了PACE（渐进自适应认知扩展），这是一种新的高性价比训练范式，它根据模型能力的不断演进调整学习节奏，而不是从一开始就采用固定的模型架构和数据计划进行训练。PACE通过三个协同设计的支柱缓解了固定模型容量导致的后期学习减速问题。第一，InfiGrow在预训练过程中逐步扩展模型的宽度和深度；在相同计算预算下，我们的增长缩放定律实验表明，其性能始终优于固定模型规模的训练。第二，InfiCoscale使训练数据的多样性、难度和质量与每个增长阶段同步扩展，避免了计算资源浪费在与当前模型能力不匹配的数据上。第三，InfiEPFlow提供了系统级的专家并行负载均衡方案，联合优化计算与通信，相比强制均衡策略将训练效率提升了8%，同时……（原文摘要在此处截断）

    arXiv:2611.41324v1 Announce Type: new  Abstract: We introduce PACE (Progressive Adaptive Cognitive Expansion), a new cost-effective training paradigm that adapts the learning pace to a model's evolving capacity rather than training with a fixed model architecture and data schedule from the start. PACE mitigates late-stage learning slowdown from fixed model capacity through three co-designed pillars. First, InfiGrow incrementally expands model width and depth during pre-training; under matched compute budgets, our Growth Scaling Law experiments show that it consistently outperforms training with a fixed model scale. Second, InfiCoscale co-scales training data diversity, difficulty, and quality in step with each growth stage, avoiding wasted compute on data mismatched to current model capacity. Third, InfiEPFlow provides system-level expert-parallel load balancing scheme that jointly optimizes computation and communication, improving training efficiency by 8% over force balancing while m
    
[^29]: 评估客户模拟器：它们模拟人类的程度如何？

    Evaluating Customer Simulators: How Well Do They Mimic Humans?

    [https://arxiv.org/abs/2611.41302](https://arxiv.org/abs/2611.41302)

    本研究提出了轮次和对话两个层面的客户模拟器多指标评估框架，发现经过微调的小型语言模型（≤1B参数，尤其是Qwen2.5-0.5B-Instruct）在模拟真实客户对话方面优于gpt-4o-mini，且基于Transformer的C2ST指标与人类判断高度一致。

    

    我们研究了经过微调的小型语言模型（SLM）在技术支持即时通讯场景中模拟真实客户轮次和完整对话的能力。为此，我们在真实的客户-客服对话数据集上开展实验，训练了来自不同模型系列的基于SLM的模拟器。我们在轮次和对话两个层面、通过多种指标对模拟器进行评估：分类器双样本检验（C2ST）、文本生成指标、LLM作为裁判（LLM-as-a-judge）以及对连贯性和真实性的人类评估。我们发现，经过微调的小型语言模型（参数量≤10亿）能够比gpt-4o-mini更好地模拟真实客户对话，其中Qwen2.5-0.5B-Instruct根据C2ST指标和人类标注者的评估，在真实性方面优于所有其他模型。有趣的是，在此场景下，基于Transformer的C2ST与人类判断相当吻合，得出了相同的最高和最低排名模型。

    arXiv:2611.41302v1 Announce Type: new  Abstract: We study the ability of fine-tuned small language models (SLMs) to simulate both realistic customer turns and entire conversations in a technical support messaging setting. To this end, we conduct experiments on a real customer-assistant conversations dataset, training SLM-based simulators from different families. We evaluate the simulators at both the turn and conversation levels, via a variety of metrics: Classifier Two-Sample Test (C2ST), text-generation metrics, LLM-as-a-judge and human evaluation of coherence and realism. We find that fine-tuned SLMs ($\le$1B parameters) are able to mimic real customer conversations better than \textit{gpt-4o-mini}, in particular, \textit{Qwen2.5-0.5B-Instruct} outperforms all the others in terms of realism according to C2ST metrics and human annotators. Interestingly, Transformer-based C2ST aligns reasonably well with human judgement in this setting, yielding the same top- and bottom-ranked models.
    
[^30]: Eureka：作为公共研究服务的Lean定理证明服务

    Eureka: Lean Proofs as a Public Research Service

    [https://arxiv.org/abs/2611.41292](https://arxiv.org/abs/2611.41292)

    Eureka 是一个基于开放权重模型 DeepSeek-V4.1-Flash、无需任务特定训练的公开 Lean 定理证明公共服务，在八个基准上取得 94.2% 的证明成功率，并以每题仅 0.17 美元的破纪录低成本证明了 672 道 PutnamBench 题目中的 670 道。

    

    Eureka 是一个在 Lean 中完成证明的公共服务。它运行开放权重的模型 DeepSeek-V4.1-Flash，无需任何任务特定训练，部署于德克萨斯高级计算中心（TACC）的科研计算设施上。在独立检查器确认用户的命题未被改动，并在 Lean 内核中重放该证明之后，证明结果才会被返回给用户。在竞赛数学、研究生随机过程和程序验证共八个基准测试中，Eureka 证明了 2,012 道题目中的 1,896 道（94.2%；其中 12 道 Putnam 2025 题目也出现在 PutnamBench 中）。在 PutnamBench 上，它以每题 0.17 美元的成本证明了 672 道题目中的 670 道（该成本计入了失败尝试，token 按 DeepSeek 非高峰时段官方定价计算）。这追平了在该覆盖率水平下所报告的最低成本；其他达到该水平的系统报告的成本为每题 3.52 至 74 美元。Eureka 还证明了全部 12 道 Putnam 2025 题目以及全部 77 道 AlgoVeri 任务（同时编写程序及其证明证明），1……

    arXiv:2611.41292v1 Announce Type: cross  Abstract: Eureka is a public service that completes proofs in Lean. It runs an open-weight model, DeepSeek-V4.1-Flash, with no task-specific training, on research computing at the Texas Advanced Computing Center (TACC). A proof is returned after an independent checker confirms that the user's statements are unchanged and replays the proof in Lean's kernel. Across eight benchmarks in competition mathematics, graduate stochastic processes and program verification, Eureka proves 1,896 of 2,012 entries (94.2%; the 12 Putnam 2025 problems also appear in PutnamBench). On PutnamBench it proves 670 of 672 problems for $0.17 per problem, counting failed attempts and pricing tokens at DeepSeek's off-peak list rates. This ties the lowest cost reported at this level of coverage; the other systems that reach it report $3.52 to $74 per problem. Eureka also proves all 12 Putnam 2025 problems, all 77 AlgoVeri tasks (writing each program as well as its proof), 1
    
[^31]: CARB：一个用于评估ASR中语境、口音、响应与语音歧义的数据集

    CARB: A Dataset for Evaluating Context, Accent, Response, and Phonetic Ambiguity in ASR

    [https://arxiv.org/abs/2611.41260](https://arxiv.org/abs/2611.41260)

    提出了CARB英语语音数据集，从语境、口音、响应长度与正确性以及语音歧义五个维度评估ASR系统在真实部署条件下的表现，通过对八个SOTA模型的基准测试揭示其具体挑战与失败模式。

    

    自动语音识别（ASR）系统越来越多地被部署在交互式应用中，在这些应用里，系统可能需要在具有多样化口音和不同语境条件的对话环境中运行。为了对这些条件如何影响系统性能进行受控评估，我们提出了CARB——一个旨在现实部署条件下评估ASR系统的英语语音数据集，其涵盖五个关键维度上的变化：语境、口音、响应的长度与正确性，以及语音歧义。该数据集包含43小时的语音，涵盖由来自54个国家的138名说话者并行录制的2,244组语境-答案对，并辅以人工判断加以丰富。我们在该数据集上对八个最先进（SOTA）的ASR模型进行了基准测试，以展示CARB旨在揭示的具体挑战与失败模式。

    arXiv:2611.41260v1 Announce Type: new  Abstract: Automatic speech recognition (ASR) systems are increasingly deployed in interactive applications where they may be expected to operate in conversational settings with diverse accents and different contextual conditions. To enable controlled evaluations of how these conditions impact performance, we introduce CARB, an English speech dataset designed to evaluate ASR systems under realistic deployment conditions, involving variations along five key dimensions: Context, Accent, Response length and correctness, and Phonetic ambiguity. The dataset contains 43 hours of speech, encompassing 2,244 context-answer pairs recorded in parallel by 138 speakers across 54 countries, and enriched with human judgments. We benchmark eight SOTA ASR models on this dataset to demonstrate the concrete challenges and failure modes that CARB is designed to address.
    
[^32]: 当小模型进行多重语境性反思时，它们的思考会更好

    Small Models Think Better When They Reflect Polycontexturally

    [https://arxiv.org/abs/2611.41253](https://arxiv.org/abs/2611.41253)

    该论文提出一种受多重语境性理论启发的两层架构——由跨“客观、主观、概念”三视角递归拆分整合的反思引擎和基于确定性状态机的评判路由器组成——使小语言模型在多项基准测试上显著超越直接回答的表现。

    

    在单一评估框架内，通过更长的推理链或更多投票来扩展测试时计算量呈现出收益递减的趋势：被延长的推理链可能会发生漂移，或者以更高的置信度重申其前提。我们研究了一个不同的变量——跨不可约化立场的反思结构。我们为小型语言模型引入了一种两层架构。反思引擎递归地将输入拆分为三个视角（客观、主观、概念）及其两两之间的分歧边界，然后将最外层的叶节点整合为一份摘要。路由器让语言模型从同样的三个立场对每轮完成的推理进行评判，并由一个确定性状态机将八种判定三元组映射到四个全局值上，以此决定是扩展、细化、重置还是停止。在五个小模型上针对GPQA Diamond、ExploreToM、Hi-ToM、五个BIG-Bench Hard任务以及MMLU-Pro的实验中，配备四轮预算的路由器表现优于直接回答方式。

    arXiv:2611.41253v1 Announce Type: cross  Abstract: Scaling test-time compute with longer chains or more votes within a single valuation frame shows diminishing returns: extended chains can drift or restate their premises with greater confidence. We study a different variable, the structure of reflection across irreducible standpoints. We introduce a two-layer architecture for small language models. A reflection engine recursively splits an input across three perspectives (Objective, Subjective, Conceptual) and their pairwise divergence boundaries, then integrates the outermost leaves into one summary. A router has a language model judge each completed pass from the same three standpoints, and a deterministic state machine maps the eight verdict triples onto four global values that decide whether to expand, refine, reset, or stop. On GPQA Diamond, ExploreToM, Hi-ToM, five BIG-Bench Hard tasks and MMLU-Pro across five small models, the router with a four-cycle budget beats direct answeri
    
[^33]: 新鲜度加权何时有助于去中心化语言模型训练？

    When Does Freshness Weighting Help Decentralised Language-Model Training?

    [https://arxiv.org/abs/2611.41249](https://arxiv.org/abs/2611.41249)

    该论文在100个客户端上微调Qwen2.5-7B，实证研究了基于错过轮次计数对模型降权的新鲜度加权Gossip规则SFG-L，发现其相比普通平均的准确率增益较小且高度依赖任务（增益的80%来自WinoGrande），且配对比较中未检测到不同调度间的显著差异。

    

    多个客户端共同微调语言模型时可能会错过不同的训练轮次。我们研究了基于滞后规则的自包含新鲜度加权Gossip（SFG）。该规则（SFG-L）通过继承的错过轮次计数对模型进行降权。我们在100个客户端上使用八种任务的不同混合对Qwen2.5-7B进行了微调。在通过验证集选择的学习率下，与普通平均相比，在重放的智能手机可用性条件下，任务平衡准确率的估计增益为0.72个百分点，而在合成中断条件下仅为0.09。在匹配的学习率下，较低学习率时增益分别为0.72和0.74分，较高学习率时为0.63和0.94分。两组配对比较均未检测到不同调度之间增益的差异。在较低学习率下的重放可用性条件中，WinoGrande占整体增益的80%。普通平均保留了无中断微调中WinoGrande改进的53%，而SFG-L保留了87%，其优势为4.23分。

    arXiv:2611.41249v1 Announce Type: cross  Abstract: Clients fine-tuning a language model together can miss different rounds of training. We study the lag-based rule of Self-inclusive Freshness-weighted Gossip (SFG). This rule, SFG-L, discounts models by an inherited count of missed rounds. We fine-tuned Qwen2.5-7B across 100 clients with different mixtures of eight tasks. At validation-selected learning rates, the estimated gains in task-balanced accuracy over ordinary averaging were 0.72 percentage points under replayed smartphone availability and 0.09 under synthetic outages. At matched rates, the gains were 0.72 and 0.74 points at the lower rate and 0.63 and 0.94 at the higher rate. Neither paired comparison detected a difference in gain between schedules. Under replayed availability at the lower rate, WinoGrande accounted for 80% of the gain. Ordinary averaging retained 53% of the WinoGrande improvement from outage-free fine-tuning and SFG-L retained 87%. Its advantage was 4.23 poin
    
[^34]: LiT：迈向持续学习智能的高效训练

    LiT: Towards Efficient Training for Continual Learning Intelligence

    [https://arxiv.org/abs/2611.41224](https://arxiv.org/abs/2611.41224)

    该论文提出 LiT 方法，证明无需依赖低秩参数化，直接更新模型现有权重中的一小部分即可实现参数高效的持续学习训练，从而避免任务间干扰和灾难性遗忘。

    

    随着大型语言模型日益充当个人智能体，它们必须适应多样化的用户需求和不断演变的环境。持续学习旨在通过让模型逐步获取新知识和新能力，同时保留其先前所学内容，来实现这种适应。持续适应的计算成本促使参数高效训练方法（如低秩自适应 LoRA）得到广泛采用。然而，顺序更新共享的 LoRA 适配器会导致任务间的干扰和灾难性遗忘，而维护任务特定的适配器则使将已获知识整合到统一模型中变得复杂。这引出了一个自然的问题：能否通过直接更新模型现有权重中的一小部分子集来实现参数高效训练，而无需依赖低秩参数化？令人惊讶的是，我们发现这确实是可行的。我们……

    arXiv:2611.41224v1 Announce Type: cross  Abstract: As large language models increasingly serve as personal agents, they must adapt to diverse user needs and evolving environments. Continual learning seeks to enable this adaptation by allowing models to progressively acquire new knowledge and capabilities while retaining what they have previously learned. The computational cost of continual adaptation has motivated the widespread adoption of parameter-efficient training methods such as low-rank adaptation (LoRA). However, sequentially updating a shared LoRA adapter can lead to interference between tasks and catastrophic forgetting, while maintaining task-specific adapters complicates the integration of acquired knowledge into a unified model. This raises a natural question: can parameter-efficient training be achieved by directly updating a small subset of the model's existing weights, without relying on low-rank parameterization? Surprisingly, we find that this is indeed possible. We i
    
[^35]: 通过作用域化算术反馈遏制推理智能体中的错误传播

    Curbing Error Propagation in Reasoning Agents via Scoped Arithmetic Feedback

    [https://arxiv.org/abs/2611.41222](https://arxiv.org/abs/2611.41222)

    本文提出作用域化算术反馈接口，将精确计算绑定到源文本范围并单独评估其话语角色，在将反馈记录减少76.9%至80.0%的同时实现零答案破坏，从而有效遏制推理智能体中的错误传播。

    

    一个精确的算术反驳并不能证明推理智能体断言了错误：该表达式也可能出现在引文和已被否定的假设中。我们研究了作用域化算术反馈，这是一种将精确计算绑定到源文本范围并单独评估其话语角色的接口。它的消息授权局部重新考虑，而不会认证某个答案或删除推理分支。配对修订实验涵盖了来自两个模型家族的三个生成器在GSM8K数据集上的表现，以及在MATH-500数据集上对Qwen2.5-7B的扩展实验。在四个实验组中，作用域化路由将呈现的反馈记录减少了76.9%至80.0%，且未观察到任何破坏情况；而原始路由在每个实验组中破坏了1到3个原本正确的答案。作用域化破坏的双侧95% Clopper-Pearson置信上限为2.9%至10.9%。原始反馈在每个实验组中也修复了更多的答案。最终准确率相差零或一个问题，采用精确McNemar检验……

    arXiv:2611.41222v1 Announce Type: cross  Abstract: An exact arithmetic refutation does not establish that a reasoning agent has asserted an error: the expression also occurs in quotations and rejected assumptions. We studied scoped arithmetic feedback, an interface that binds exact calculations to source spans and separately evaluates their discourse role. Its messages authorize local reconsideration without certifying an answer or deleting a reasoning branch. Paired revision experiments covered three generators from two model families on GSM8K and a Qwen2.5-7B extension on MATH-500. Across the four cohorts, scoped routing reduced rendered feedback records by 76.9-80.0% and produced zero observed corruptions; raw routing corrupted one to three initially correct answers per cohort. Two-sided 95% Clopper-Pearson upper endpoints for scoped corruption were 2.9-10.9%. Raw feedback also repaired more answers in every cohort. Final accuracy differed by zero or one question, with exact McNemar
    
[^36]: SciChartAlign：科学图表-信息对齐数据集及应用

    SciChartAlign: Scientific Chart-Message Aligned Dataset and Applications

    [https://arxiv.org/abs/2611.41210](https://arxiv.org/abs/2611.41210)

    该论文提出SciChartAlign数据集，首次将来自2,336篇NLP论文的4,342张科学图表与标题、重建数据表、可执行代码、渲染图表、视觉风格元数据及作者撰写的发现整体对齐，并经人工专家筛选以确保视觉保真度与图表-发现一致性。

    

    科学图表既呈现实验数据，又可作为作者从中得出结论的证据，因此图表、重建该图表所需的证据及其所支持的作者撰写的发现共同构成一个整体单元。现有资源仅对齐该单元的部分内容：已发表的图表通常仅与说明文字、数据表或代码配对，而它所支持的发现则被排除在实例之外。为将整个单元进行对齐，我们提出了SciChartAlign数据集，该数据集包含来自2,336篇已发表NLP论文的4,342张图表，将每个原始图表及说明文字与重建的数据表、可执行的Python代码、渲染图表、视觉风格元数据以及作者撰写的发现进行对齐。论文原生组件与由三个多模态大语言模型提出、并经人类专家针对视觉保真度和图表-发现一致性筛选的元数据被明确区分开来。外部评估以0.812的准确率重现了经筛选的渲染图表。

    arXiv:2611.41210v1 Announce Type: new  Abstract: A scientific chart both represents experimental data and serves as evidence for the message an author draws from it, so a chart, the evidence needed to reconstruct it, and the author-written finding it supports form one unit. Existing resources align only part of that unit: a published chart is paired with a caption, a data table, or code, while the finding it supports is left outside the instance. To align the unit as a whole, we introduce SciChartAlign, a dataset of 4,342 charts from 2,336 published NLP papers that aligns each source chart and caption with a reconstructed data table, executable Python code, rendered chart, visual style metadata, and an author-written finding. Paper-native components are kept distinct from metadata proposed by three multimodal large language models and curated by human experts for visual fidelity and chart-finding consistency. External evaluation reproduces the curated rendered chart with 0.812 accuracy
    
[^37]: 生物医学证据冲突：面向多源问答的数据集与基准

    Biomedical Evidence Conflicts: A Dataset and Benchmark for Multi-Source Question Answering

    [https://arxiv.org/abs/2611.41125](https://arxiv.org/abs/2611.41125)

    本文构建了一个大规模生物医学证据冲突数据集与基准（含88,617个问题-证据实例和3,602个经过验证的问题），评估发现大语言模型在面对冲突的科学证据时会系统性地低估冲突严重程度，且通用推理能力比生物医学领域专业化更为关键。

    

    驾驭生物医学研究需要综合那些常常得出相互分歧结论的原始研究，然而现有的多源基准大多假设证据是相互一致的，忽视了冲突情形下的推理可靠性。为了系统评估大语言模型（LLM）在冲突科学证据上进行推理的可靠性，我们构建了一个大规模结构化数据集，包含覆盖296,348篇PubMed文献记录的88,617个问题-证据实例，并标注了四种细粒度证据状态、候选答案以及细粒度的支持与攻击关系链接。通过专家审核和基于LLM的质量过滤，我们精选出一个包含3,602个问题的基准，这些问题均带有经过验证的标签和规范的参考文献。通过对八个大语言模型在证据识别、回答行为和参考文献一致性方面的评估，我们发现模型会系统性地低估冲突的严重程度，且通用推理能力比生物医学专业化更为重要。尽管探……

    arXiv:2611.41125v1 Announce Type: cross  Abstract: Navigating biomedical research requires synthesizing primary studies that frequently yield divergent conclusions, yet existing multi-source benchmarks largely assume consistent evidence and overlook reasoning reliability under conflict. To systematically evaluate how reliably large language models (LLMs) reason over conflicting scientific evidence, we construct a large-scale structured dataset of 88,617 question-evidence instances across 296,348 PubMed records, annotated with four fine-grained evidence states, candidate answers, and granular support and attack links. Through expert review and LLM-based quality filtering, we curate a benchmark of 3,602 questions with verified labels and canonical references. Evaluating eight LLMs across evidence recognition, answering behavior, and reference agreement, we find that models systematically underestimate conflict severity and general reasoning outweighs biomedical specialization. While expl
    
[^38]: VISAI OpenSpeech：一种具有可调推理成本的编码器-解码器语音识别模型

    VISAI OpenSpeech: An Encoder-Decoder ASR Model with Adjustable Inference Cost

    [https://arxiv.org/abs/2611.41102](https://arxiv.org/abs/2611.41102)

    该论文提出了 VISAI OpenSpeech，一个337M参数的泰英中三语语音识别模型，其单一检查点通过 FastConformer 编码器结合 CTC 头与注意力解码器，支持三种可在推理时调节速度-精度权衡的解码方式，泰语加权 CER 达13.48%，优于几乎所有开放模型和商业服务，并开源了模型权重与 ONNX 推理服务器。

    

    我们提出了 VISAI OpenSpeech，一个面向泰语、英语和中文的337M参数语音识别模型，以及其流式变体 VISAI OpenSpeech Streaming。该模型将 FastConformer 编码器与连接主义时序分类（CTC）头和注意力解码器相结合，因此单一检查点即可支持三种解码设置，在服务部署时实现速度与精度之间的权衡。我们使用来自公开语料库和内部数据的7.15万小时语音对其进行训练。在一个包含六组数据的泰语基准测试中，束搜索达到了13.48%的加权字符错误率（CER），低于我们评估的所有开放模型以及除一个之外的所有商业服务。在一块负载下的 V100 GPU 上，我们的服务器使用贪婪 CTC 时以637倍实时速度运行（15.23% CER），使用束搜索时为241倍。流式变体在1,040毫秒前瞻下使用贪婪 CTC 达到了15.21%的 CER。我们发布了模型权重以及一个支持词语增强和 WebSocket 流式传输的 ONNX 推理服务器。

    arXiv:2611.41102v1 Announce Type: cross  Abstract: We present VISAI OpenSpeech, a 337M-parameter speech recognition model for Thai, English and Chinese, and VISAI OpenSpeech Streaming, its streaming variant. The model combines a FastConformer encoder with a connectionist temporal classification (CTC) head and an attention decoder, so one checkpoint supports three decoding setups that trade speed for accuracy at serving time. We train it on 71.5k hours of speech from public corpora and in-house data. On a six-group Thai benchmark, beam search reaches a weighted character error rate (CER) of 13.48%, lower than every open model and all but one of the commercial services we evaluated. On one V100 GPU under load, our server runs at 637 times real time with greedy CTC (15.23% CER) and 241 times with beam search. The streaming variant reaches 15.21% CER with greedy CTC at 1,040 ms look-ahead. We release the weights and an ONNX inference server that supports word boosting and WebSocket streami
    
[^39]: 追踪大语言模型训练全过程中的偏见：关于偏见涌现、训练配置与机制的实证研究

    Tracing LLM Bias across Training: an Empirical Study on Bias Emergence, Training Configurations, and Mechanisms

    [https://arxiv.org/abs/2611.41054](https://arxiv.org/abs/2611.41054)

    该论文通过对超过780个模型检查点的系统实证研究，揭示了大语言模型偏见在预训练极早期就已涌现，并考察了训练配置对偏见的影响，以及后训练如何通过机制层面重塑预训练阶段形成的偏见表征。

    

    大语言模型（LLM）表现出社会偏见已被广泛报道。尽管大量工作研究了如何在训练完成后评估或缓解偏见，但不同的偏见行为在LLM训练过程中如何产生、演化以及在机制层面如何被塑造，仍然缺乏充分探索。在本工作中，我们对LLM在预训练、中期训练和后训练阶段的偏见进行了系统性的实证研究，考察偏见的涌现过程、训练配置的影响以及底层机制。我们的实验涵盖了超过780个模型检查点，包括10个随机训练种子和25种预训练数据配方，涉及多个模型系列和多种偏见类型。我们还应用跨模型激活补丁技术，探索后训练如何重塑预训练期间建立的LLM偏见的机制表征。大量的结果与分析表明，LLM偏见在预训练的极早期就已经出现，而整体偏见……

    arXiv:2611.41054v1 Announce Type: cross  Abstract: Large language models (LLMs) have been widely reported to exhibit social biases. While substantial work has studied how to evaluate or mitigate bias after training, how different biased behaviors arise, evolve, and are mechanistically shaped during LLM training remains underexplored. In this work, we present a systematic empirical study on LLM biases across pre-training, mid-training, and post-training, examining bias emergence, the effects of training configurations, and underlying mechanisms. Our experiments cover over 780 model checkpoints, including 10 random training seeds and 25 pre-training data recipes, across multiple model families and bias types. We also apply cross-model activation patching to explore how post-training reshapes the mechanistic representations of LLM biases established during pre-training. The extensive results and analysis show that LLM biases emerge very early during pre-training, while the overall bias re
    
[^40]: 先比较再打包：面向长期对话记忆的单遍联合证据选择

    Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory

    [https://arxiv.org/abs/2611.40954](https://arxiv.org/abs/2611.40954)

    提出了在冻结检索之上训练的单遍证据选择器 Vernier，它通过一次前向传播双向比较所有检索到的对话轮次，以单一固定阈值在预算内剪除冗余和过时内容，无需昂贵的离线 LLM 记忆构建即可为长期对话记忆保留紧凑的无损证据。

    

    长期对话智能体需要在数百个会话之上回答查询，而其中只有少数轮次能够支撑答案。逐字检索（verbatim retrieval）对每个轮次单独评分以衡量主题相关性，无法捕捉状态更新、多轮关联以及跨查询校准，迫使系统在固定的 top-k 窗口内输入嘈杂且过时的轮次。因此，大多数记忆系统依赖离线的 LLM 记忆构建来解决冲突、关联会话并压缩上下文，这会消耗数千万 token，并不可逆地丢失日期或措辞信息。为了直接在无损的逐字检索之上恢复这些优势，我们提出了 Vernier，一个在冻结检索之上训练的单遍证据选择器。给定查询和检索到的候选内容，Vernier 在一次前向传播中双向比较所有轮次，保留紧凑的证据集合，并在预算内通过单一固定阈值剪除冗余或过时的轮次。在零样本设置下，该方法在五个阅读器和四个基准上进行了评估。

    arXiv:2611.40954v1 Announce Type: cross  Abstract: Long-term conversational agents answer queries over hundreds of sessions where few turns support the answer. Verbatim retrieval scores turns individually for topical relevance, missing state updates, multi-turn links, and cross-query calibration, forcing systems to feed noisy, outdated turns inside a fixed top-$k$ window. Most memory systems therefore rely on offline LLM memory construction to resolve conflicts, link sessions, and compact context, burning tens of millions of tokens and irreversibly losing dates or phrasing. To recover these benefits directly over lossless verbatim retrieval, we propose Vernier, a single-pass evidence selector trained over frozen retrieval. Given a query and retrieved candidates, Vernier compares all turns bidirectionally in one forward pass, retains compact evidence sets, and prunes redundant or outdated turns within a budget under one fixed threshold. Evaluated zero-shot across five readers and four b
    
[^41]: 循环之后留下什么？编码器与解码器的共享决策模型

    What Survives a Loop? A Shared Decision Model for Encoders and Decoders

    [https://arxiv.org/abs/2611.40948](https://arxiv.org/abs/2611.40948)

    该论文提出Looped Attention Residuals模型，让循环Transformer的每个子层既能单独加权当前迭代中的早期输出，又能读取已完成迭代的逐token求和残差，并通过统一的决策规则在八个预训练变体上比较双向编码器与因果解码器从迭代历史中获益的差异。

    

    循环Transformer通过在连续多次迭代中重复应用相同的层来精炼token表示。在加性残差连接下，每次迭代为每个token只接收一个累积状态。若让模型关注所有更早的子层输出，便可以对各个单独的更新重新加权，但每次迭代都会延长它必须读取的列表。我们研究了双向编码器和因果解码器在选择常识性答案时，是否能同样受益于访问这一历史信息。我们的Looped Attention Residuals（循环注意力残差）模型让每个子层能够对当前迭代中更早的输出进行单独加权，并从每次已完成的迭代中读取一个单独的按token求和的结果。我们在相同的3B FineWeb-Edu token上预训练了八个变体，改变的因素包括骨干网络、迭代次数（一次或四次）以及残差连接方式。所有模型采用相同的决策规则对CommonsenseQA的五个候选答案进行评分。在有监督微调之前，我们比较了从概念描述中学习……

    arXiv:2611.40948v1 Announce Type: new  Abstract: A looped Transformer refines token representations by applying the same layers across successive passes. With additive residuals, each pass receives a single accumulated state per token. Attending to every earlier sublayer output would let the model reweight individual updates, but each pass would lengthen the list it must read. We investigate whether bidirectional encoders and causal decoders benefit equally from access to this history when selecting a commonsense answer. Our Looped Attention Residuals model lets each sublayer weight earlier outputs from the current pass individually and read a separate tokenwise sum from each completed pass. We pretrain eight variants on the same 3B FineWeb-Edu tokens, varying the backbone, the number of passes (one or four), and the residual connection. All models score the five CommonsenseQA candidates with the same decision rule. Before supervised fine-tuning, we compare learning from concept descri
    
[^42]: TAR：面向搜索高效多模态智能体的工具归因正则化

    TAR: Tool-Attributed Regularization for Search-Efficient Multimodal Agents

    [https://arxiv.org/abs/2611.40947](https://arxiv.org/abs/2611.40947)

    本文提出工具归因正则化（TAR），通过智能体自身评估交互轨迹对最终回答的支持程度来生成有界的工具信用分数，在强化学习中仅惩罚支持较弱的正确搜索，从而在不增加推理成本的前提下将多模态智能体的搜索调用率降低近20%。

    

    外部搜索能帮助多模态智能体回答超出其参数化知识范围的问题，然而过度的检索会推高工具使用成本。在训练中惩罚搜索成本虽然能降低调用频率，但对代价相同的正确轨迹一视同仁，在抑制冗余调用的同时也阻碍了有用的检索。我们提出了工具归因正则化，这是一种训练时方法，根据交互轨迹对最终回答的支持程度来分配搜索惩罚。在保持原始多模态输入固定的情况下，TAR利用智能体自身比较有和没有中间轨迹时完成回答的可能性，从而得出一个有界的工具信用分数。在强化学习过程中，TAR仅惩罚那些轨迹支持较弱的正确搜索，并且在推理阶段不增加任何额外开销。在Qwen3.5-9B和Qwen3.5-35B-A3B模型上的SimpleVQA、DynVQA和MMSearch基准测试中，TAR将搜索调用率降低了近20%。

    arXiv:2611.40947v1 Announce Type: cross  Abstract: External search helps multimodal agents answer questions beyond their parametric knowledge, yet excessive retrieval inflates tool-use costs. Penalizing search costs during training reduces call frequency, but treats equally costly correct trajectories alike, discouraging useful retrieval alongside redundant calls. We introduce Tool-Attributed Regularization (TAR), a training-time method that assigns search penalties according to how strongly the interaction trace supports the final response. Keeping the original multimodal input fixed, TAR uses the agent itself to compare the likelihood of a completed response with and without its intermediate trace, yielding a bounded Tool Credit Score. During reinforcement learning, TAR penalizes only correct searches with weak trace support and adds no extra cost at inference time. Across SimpleVQA, DynVQA, and MMSearch on Qwen3.5-9B and Qwen3.5-35B-A3B, TAR lowers search rate by nearly 20% (from ov
    
[^43]: Youtu-VL 2.0：通过模态感知的容量、路由与记忆解锁原生多模态智能

    Youtu-VL 2.0: Unlocking Native Multimodal Intelligence with Modality-Aware Capacity, Routing, and Memory

    [https://arxiv.org/abs/2611.40926](https://arxiv.org/abs/2611.40926)

    Youtu-VL 2.0提出了一种原生多模态混合专家架构，通过单一token级模态标签统一协调模态感知的专家划分、无需辅助损失的分位数容量平衡以及文本选择性的N-gram记忆三种机制，实现了跨模态融合与模态特化的有效平衡。

    

    我们提出了Youtu-VL 2.0，一种原生多模态混合专家架构，并基于该设计预训练了Youtu-VL2.0-32B-A4B-Base模型。来自Qwen3-VL视觉Transformer的视觉特征进入共享的自回归解码器，该解码器以3:1的比例交替使用KDA层和门控DSA层。骨干网络将固定大小的循环状态与稀疏注意力、潜在压缩的键值缓存相结合，并通过四流门控残差连接调节深层的信息流动。为了平衡跨模态融合与模态特化，单一的token级模态标签协调了三种机制：具体而言，MMoE按模态划分始终激活的共享专家，同时保留公共路由专家池；模态感知的分位数平衡利用独立的文本和视觉偏置状态来调节路由容量，且无需辅助损失；文本选择性Engram提供词汇级N-gram记忆，同时在视觉位置将查找残差置零。

    arXiv:2611.40926v1 Announce Type: cross  Abstract: We introduce Youtu-VL 2.0, a native multimodal Mixture-of-Experts architecture, and pre-train Youtu-VL2.0-32B-A4B-Base on this design. Visual features from a Qwen3-VL vision transformer enter a shared autoregressive decoder that interleaves KDA and gated DSA layers at a 3:1 ratio. The backbone pairs fixed-size recurrent states with sparsely attended, latent-compressed key-value caches, and four-stream Gated Residual connections regulate information flow across depth. To balance cross-modal fusion with modality-specific specialization, a single token-level modality label coordinates three mechanisms. Specifically, MMoE partitions always-active shared experts by modality while preserving a common routed pool, modality-aware Quantile Balancing regulates routed capacity using independent text and vision bias states without auxiliary losses, and text-selective Engram provides lexical N-gram memory while zeroing lookup residuals at visual po
    
[^44]: 旋转并不足够：先序循环与大语言模型阅读者和评判者的顺序平均设计

    Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges

    [https://arxiv.org/abs/2611.40896](https://arxiv.org/abs/2611.40896)

    本文从对称群谱分析的角度精确刻画了顺序平均方法的盲区，证明仅靠循环轮换无法消除“先序循环”这类顺序效应，而审计恰好检测不到同一盲区，并提出反转封闭、邻接平衡的设计（如Williams平方）作为解决方案。

    

    回答多项选择题或评判候选回复的语言模型会因选项顺序的重新排列而改变其输出。标准的补救方法是对列表的循环轮换取预测平均，而标准的审计方法则是在同样的轮换上测量不一致程度。我们证明，这两者对一个特定的顺序效应家族是完全盲目的。先序循环取决于各选项出现的环形朝向，它在任何轮换下都得以保留：轮换使每个项经过每一个位置，却从不反转这种朝向。我们给出了对称群上顺序平均的精确谱刻画：每一种子群-陪集设计都会留下一个可计算的盲区，其期望Brier超额恰等于该盲区内的顺序能量，而基于同一批顺序的审计恰好只能看到其余部分（补集）。反转封闭、邻接平衡的terrace设计（如Williams平方）能够消除所有先序循环，但在K为偶数时需要以牺牲轮换性为代价。

    arXiv:2611.40896v1 Announce Type: cross  Abstract: Language models that answer multiple-choice questions or judge candidate responses change their outputs when the options are reordered. The standard remedy averages predictions over cyclic rotations of the list, and the standard audit measures disagreement across those same rotations. We show that both are blind to one family of order effects. Precedence cycles, which depend on the circular orientation in which items appear, survive every rotation: rotation moves each item through every slot but never reverses that orientation. We give an exact spectral account of order averaging on the symmetric group. Every subgroup-coset design leaves a computable blind spot, its expected Brier excess equals the order energy inside that blind spot, and an audit on the same orders sees exactly the complement. Reversal-closed, adjacency-balanced terrace designs such as Williams squares remove every precedence cycle at the cost of rotation for even $K$
    
[^45]: 通过互补候选列表教预训练语言模型对未见无线电信号进行弃权（拒识）

    Teaching Pretrained Language Models to Abstain on Unseen Radio Signals via Complementary Candidate Lists

    [https://arxiv.org/abs/2611.40870](https://arxiv.org/abs/2611.40870)

    提出OSCAL弃权学习框架，通过互补候选条件指令微调（OpenSFT）将冻结的预训练语言模型适配到连续无线电波形，使模型既能分类已知调制方案，又能对未见信号类型进行弃权识别。

    

    开放集无线电信号识别要求在分类已知调制方案的同时，对未见类型进行弃权（拒识）。其主要挑战之一在于一个根本性的监督鸿沟：当训练、模型选择和校准阶段仅能访问已知类别时，没有任何样本能直接监督模型对未见类别的拒绝行为，导致闭集分类器容易出现过度自信的错误以及依赖数据划分的崩溃。为解决这一问题，我们提出了OSCAL（Open-Set Candidate-conditioned Abstention Learning，开放集候选条件弃权学习），这是一个弃权学习框架，通过互补的候选条件指令微调（OpenSFT），将冻结的预训练语言模型（LM）适配到连续波形上。在由掩码重建初始化的双视图信号标记的基础上，OpenSFT将每个已知波形与互不相交的候选子集配对，在原生词汇空间内进行监督：当目标类别出现在候选列表中时选择该类别，当其被省略时则选择UNKNOWN。我们进一步引入原生li

    arXiv:2611.40870v1 Announce Type: cross  Abstract: Open-set radio signal recognition requires classifying known modulation schemes while abstaining on unseen types. One of the main challenges lies in a fundamental supervision gap: when training, model selection, and calibration access only known classes, no example directly supervises rejection of unseen categories, leaving closed-set classifiers prone to overconfident errors and split-dependent collapses. To address this, we propose OSCAL (Open-Set Candidate-conditioned Abstention Learning), an abstention learning framework that adapts a frozen pretrained language model (LM) to continuous waveforms via complementary candidate-conditioned instruction tuning (OpenSFT). Building on dual-view signal tokens initialized by masked reconstruction, OpenSFT pairs each known waveform with disjoint candidate subsets to supervise class selection when listed and UNKNOWN when omitted within the native vocabulary space. We further introduce native-li
    
[^46]: 虚高、虚低与模型特异性：提示优化的“最差组增益”究竟衡量了什么

    Inflated, Deflated, Model-Specific: What a Worst-Group Gain from Prompt Optimization Measures

    [https://arxiv.org/abs/2611.40858](https://arxiv.org/abs/2611.40858)

    论文提出用配对自助法评估提示优化中“最差组增益”的统计显著性，发现该指标常被选择效应虚高或虚低且具有模型特异性——在三个基准上，表面上的最差组增益大多可由随机选择解释，且最初最差组的改进并不等同于整体性能的提升。

    

    针对跨子群体鲁棒性的提示优化，通常以最优提示所带来的最差组增益来评估。然而这一统计量会从含噪声的估计中同时选出最优提示与得分最低的组。我们在 CivilComments、MultiNLI 和多语言毒性数据集上分析该指标究竟衡量了什么，将种子提示与优化器选出的提示以及单行严格性控制提示进行对比。我们采用配对自助法估计纯凭偶然所能期望获得的最佳增益，并单独追踪最初最差组的性能表现。在 CivilComments 上，36 个提示中的最优者获得 1.9 个百分点的增益，低于选择零假设下预期的 2.7 个百分点；提示虽然会改变预测结果，但没有任何提示能显著提升整体测试的平衡准确率。在多语言毒性任务上，最初最差的语言获得了 6.1 个百分点的增益，但由于最低分转移到了另一种语言，最差组增益并不显著。在 MultiNLI 上，对相同样本重新划分……（原文摘要在此处截断）

    arXiv:2611.40858v1 Announce Type: new  Abstract: Prompt optimization for robustness across subgroups is often evaluated by the worst-group gain of the best prompt. This statistic selects both the best prompt and the lowest-scoring group from noisy estimates. We analyze what it measures on CivilComments, MultiNLI, and multilingual toxicity, comparing a seed prompt with optimizer-selected prompts and one-line strictness controls. We use a paired bootstrap to estimate the best gain expected by chance and track performance on the initially worst group separately. On CivilComments, the best of 36 prompts gains 1.9 percentage points, below the 2.7 points expected under the selection null. Prompts shift predictions, but no prompt significantly improves whole-test balanced accuracy. On multilingual toxicity, the initially worst language gains 6.1 points, while the worst-group gain is not significant because the minimum moves to another language. On MultiNLI, repartitioning the same examples in
    
[^47]: JARVIS-Bench：基于长期真实用户日常轨迹的个人智能体基准测试

    JARVIS-Bench: Benchmarking Personal Intelligence Agents on Long-Horizon Real-User Daily Traces

    [https://arxiv.org/abs/2611.40844](https://arxiv.org/abs/2611.40844)

    该论文提出了JARVIS-Bench，首个基于真实用户28至44天多模态日常追踪数据构建、并通过基于隐式偏好洞察的合成轨迹扩展增强的个人智能体评估基准，弥补了现有LLM个性化基准缺乏真实长期用户数据的不足。

    

    个人智能体旨在通过从长期交互中学习用户的偏好、日常习惯、需求和情绪状态，来支持用户的日常生活任务。它们被期望能够预测用户需求、主动提供帮助，并推断出用户从未明确表达过的偏好。现有的LLM个性化基准测试缺乏在真实智能体环境中覆盖多个领域、跨越较长时间的实时用户数据，并且通常将个性化简化为推荐和事实检索等简化任务。我们提出了JARVIS-Bench，一个用于评估个人智能体的新基准，它从真实用户的日常轨迹中精心构建，并基于调查和结构化用户画像中的隐式偏好洞察，通过合成轨迹扩展进行了增强。具体而言，JARVIS-Bench由贡献了28至44天多模态自我追踪日志、结构化用户画像及更多数据的参与者构建而成。

    arXiv:2611.40844v1 Announce Type: cross  Abstract: Personal intelligence agents aim to support users across daily-life tasks by learning their preferences, routines, needs, and emotional states from long-term interaction. They are expected to anticipate user needs, surface help proactively, and infer preferences a user has never explicitly articulated. Existing benchmarks for LLM personalization lack real user data spanning extended periods across various domains in real-world agentic settings, and typically reduce personalization to simplified tasks such as recommendation and fact retrieval. We introduce JARVIS-Bench, a new benchmark for evaluating personal intelligence agents, curated from real users' daily traces and augmented with synthetic trajectory expansions grounded in implicit-preference insights from surveys and structured personas. Specifically, JARVIS-Bench is built from participants who contributed 28 to 44 days of multimodal self-tracking logs, structured personas, and a
    
[^48]: 合成语音的可听性：论语言语域对文本转语音输入的影响

    Listenability of Synthetic Speech: On the Effect of Linguistic Registers in Text-to-Speech Input

    [https://arxiv.org/abs/2611.40840](https://arxiv.org/abs/2611.40840)

    本研究首次系统比较了不同语言语域在语音合成中的可听性，发现大语言模型生成的文本作为语音合成输入时与维基百科文本一样易于听取，且书面语源的合成语音比广播转写文本更易理解。

    

    随着大语言模型（LLM）的快速发展，由大语言模型生成的文本正越来越多地被用作语音合成的输入，然而与其他语言语域相比，其可听性尚缺乏研究。本文针对口语会话、正式书面语、简化书面语以及大语言模型生成文本这几种语域，从合成语音呈现时听者的付出与理解程度两方面对可听性进行了初步研究。一项有47名参与者参与的实验采用被试内设计，测量了主观心理努力程度、认知负荷和线索回忆。语域特征通过可读性指标和Biber的多维度分析法进行考察。研究结果表明，与广播转写文本相比，来自书面语源的合成语音具有更高的可听性，这体现了语言与语域的复杂性。此外，大语言模型生成的文本与来自维基百科的文本具有相当的可听性，这支持了其作为语音合成输入的适用性。

    arXiv:2611.40840v1 Announce Type: new  Abstract: With the rapid advancement of Large Language Models (LLMs), LLM-generated text is increasingly being used as input for speech synthesis, yet little is known about its listenability compared to other linguistic registers. This paper presents a preliminary study of listenability across conversational, formal written, simplified written, and LLM-generated registers in terms of listener effort and comprehension during synthesized delivery. An experiment with 47 participants measured subjective mental effort, cognitive load, and cued recall in a within subjects design. Register characteristics were examined through readability metrics and Biber's Multi-Dimensional Analysis. Our findings indicate higher listenability for synthesized speech from written sources compared to radio transcripts, demonstrating the intricacies of language and register. Furthermore, LLM-generated text was as listenable as Wikipedia-sourced text, supporting its suitabi
    
[^49]: Transformer中的逐层深度推理动力学：基于干预方法的自注意力与MLP贡献分解

    Depth-Wise Inference Dynamics in Transformers: An Intervention-Based Decomposition of Self-Attention and MLP Contributions

    [https://arxiv.org/abs/2611.40792](https://arxiv.org/abs/2611.40792)

    该论文将Transformer推理形式化为离散时间状态更新过程，把每层残差更新分解为自注意力与MLP两类可加贡献，并通过组件级干预实验（Pythia-410M）发现：从较晚层抑制上下文侧注意力对逐位置预测诊断的影响较小，且响应轨迹呈现token依赖的非均匀特性。

    

    Transformer在深度方向上的推理过程，就残差更新的各个独立组成部分而言，至今仍缺乏充分刻画。我们将推理形式化为作用于整个token序列的离散时间状态更新过程，并把每个残差更新分解为可加的自注意力贡献与MLP贡献。这一分解使得按组件进行干预以及对其效果的系统性测量成为可能。我们引入了基于输出、可操作化的“不变区域”（invariance region）与“类盆地选择”（basin-like selection）概念，并考察当从选定层开始抑制注意力输出贡献时，预测诊断指标如何发生变化。在Pythia-410M上的实验揭示了两个互补的发现：其一，从较晚的起始层开始抑制上下文侧注意力，通常会使逐位置的预测诊断指标产生较小的变化，尽管响应轨迹仍依赖于具体token且并不均匀；其二，按组件的比较……（摘要原文在此处截断）

    arXiv:2611.40792v1 Announce Type: cross  Abstract: Transformer inference across depth remains insufficiently characterized in terms of the distinct components of residual updates. We formulate inference as a discrete-time state-update process on the full token sequence and decompose each residual update into additive self-attention and MLP contributions. This decomposition enables component-wise interventions and systematic measurement of their effects. We introduce operational, output-based notions of an invariance region and basin-like selection, and examine how prediction diagnostics change when attention-output contributions are suppressed from a selected layer onward. Experiments on Pythia-410M reveal two complementary findings. First, suppressing context-side attention from later onset layers generally produces smaller changes in position-wise prediction diagnostics, although the response trajectories remain token dependent and non-uniform. Second, component-wise comparisons betw
    
[^50]: 同一地点，不同答案：为什么大语言模型的估计在空间尺度上无法相互吻合

    Same Place, Different Answer: Why LLM Estimates Don't Add Up across Spatial Scales

    [https://arxiv.org/abs/2611.40773](https://arxiv.org/abs/2611.40773)

    本文巧妙利用人口普查中“普查区人口等于其街区组人口之和”这一精确约束，在无需真实值的情况下首次系统揭示了大语言模型的估计存在虚假的空间尺度偏差——同一地区以街区组身份呈现时获得的估计比以普查区身份呈现时系统性偏低17%–29%。

    

    人口普查地理提供了一个精确的符号约束：一个普查区的总人口等于其下属街区组人口之和。我们利用这一约束在缺乏真实值的情况下测试大语言模型（LLM）估计的一致性。逐个区域查询库克县的30个普查区及其89个街区组，两个前沿推理模型返回的街区组估计之和（三次运行的平均值）与其自身对普查区的估计相比，中位数偏差分别为12.0%和12.6%，而运行间噪声仅造成4.8%–6.4%的偏差；全部七个进一步设置的偏差也均超过了各自的噪声底线。一项预先设定的验证性研究涵盖300个普查区和964个街区组，并以2020年人口普查的精确计数作为评分标准，在所有三个设置中复现了这一约束违反现象，并显示同一区域在以街区组而非普查区的身份呈现时，获得的估计值低了17%–29%。人口普查数据本身不存在这些效应：它们是虚假的尺度偏差（原文此处被截断）。

    arXiv:2611.40773v1 Announce Type: cross  Abstract: Census geography supplies an exact symbolic constraint: the population of a tract equals the sum of the populations of its block groups. We use this constraint to test the consistency of large language model (LLM) estimates without ground truth. Queried one area at a time about 30 Cook County tracts and their 89 block groups, two frontier reasoning models returned block-group estimates whose sum, averaged over three runs, differed from their own tract estimates by a median of 12.0% and 12.6%, against 4.8-6.4% attributable to run-to-run noise; all seven further settings also exceeded their noise floors. A pre-specified confirmatory study of 300 tracts and 964 block groups, scored against exact 2020 Census counts, replicated the violation in all three settings and showed that the same area receives estimates 17-29% lower when presented as a block group rather than a tract. The census contains none of these effects: they are spurious scal
    
[^51]: 基于双专家架构的小语言模型训练暴露预测与响应可靠性评估

    Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture

    [https://arxiv.org/abs/2611.40760](https://arxiv.org/abs/2611.40760)

    本研究提出一种双专家架构（知识专家与决策专家），通过对Qwen3-0.6B进行受控微调实验，使小语言模型能够联合预测训练暴露状态并评估响应可靠性，宏观F1达到73.86%-74.56%，显著优于基于文本的基线方法（53.48%）。

    

    语言模型能否区分其在训练期间接触过的信息与它无法可靠再现的信息？本研究通过对Qwen3-0.6B在合成传记数据上进行受控微调来探究这一问题。其中，知识专家构建一个问题条件化的向量，并预测所请求的信息在微调期间属于已展示、未展示还是混合状态；决策专家则将该向量与问题和响应的隐藏状态相结合，以评估响应的可靠性。基于隐藏状态的双专家配置实现了73.86%-74.56%的宏观F1分数，而基于文本的基线仅为53.48%。暴露预测的成效相对较低，尤其是对于混合暴露的问题。显式的模型权重输入提供了适度且不均衡的增益，而非对称损失则改变了错误的分布。这些结果为通过辅助专家实现训练暴露预测与响应评估的联合任务提供了初步证据。

    arXiv:2611.40760v1 Announce Type: new  Abstract: Can a language model distinguish information encountered during training from information it cannot reliably reproduce? This study investigates this question using controlled fine-tuning of Qwen3-0.6B on synthetic biographies. A Knowledge Expert constructs a question-conditioned vector and predicts whether the requested information was shown, unshown, or mixed during fine-tuning. A Decision Expert combines this vector with question and response hidden states to assess response reliability. The hidden-state two-expert configurations achieved 73.86-74.56% macro-F1, compared with 53.48% for a text-based baseline. Exposure prediction was less successful, particularly for mixed-exposure questions. Explicit model-weight input provided modest, uneven gains, while asymmetric loss changed the distribution of errors. These results provide preliminary evidence for joint exposure prediction and response assessment through auxiliary experts.
    
[^52]: 关于酷儿生活的人类创作与AI生成歌曲歌词中的情绪与认知评价

    Emotions and Appraisals in Human and AI-Generated Song Lyrics about Queer Lives

    [https://arxiv.org/abs/2611.40726](https://arxiv.org/abs/2611.40726)

    本研究利用情绪与认知评价模型比较AI生成与人类创作的歌曲歌词，发现AI歌曲（无论提示词中是否包含酷儿身份）在所有流派中都明显比人类歌曲更欢乐，而人类创作的酷儿歌曲也比其他人类歌曲更欢乐。

    

    歌曲会影响听众对人们的看法。随着AI音乐服务的出现——这类服务可以应要求创作并演唱关于任何群体的歌曲——有意地、大规模地制作此类歌曲已变得轻而易举。因此，我们提出一个问题：与人类创作的歌曲相比，AI生成的歌曲如何呈现酷儿群体的生活。我们比较了四组歌曲歌词：来自Genius数据集的与酷儿社群相关的人类创作歌曲和其他人类创作歌曲，以及来自Sounds Queer数据集的针对包含或不包含酷儿身份提示词所生成的AI歌曲。在分析中，我们应用来自BamNLP Emotion Hub的情绪模型来预测情绪类别、效价与唤醒度，以及认知评价，即文本中所提及事件是如何被评估的。我们的主要发现如下：人类创作的酷儿歌曲比其他人类歌曲更加欢乐。在所有音乐流派中，无论提示词中是否包含酷儿身份，AI生成的歌曲都比人类歌曲欢乐得多……（摘要在此处截断）

    arXiv:2611.40726v1 Announce Type: new  Abstract: Songs influence how listeners think about people. With AI music services, which write and sing a song about any group on request, producing such songs on purpose and at scale has become easy. We therefore ask how AI-generated songs represent queer lives, compared to human-written songs. We compare four groups of song lyrics: human-composed songs associated with queer communities and other human-composed songs from the Genius data set, and AI-generated songs for prompts with and without a queer identity from the Sounds Queer data set. For the analysis, we apply an emotion model from the BamNLP Emotion Hub to predict emotion categories, valence and arousal, and appraisals, i.e., how an event mentioned in the text is evaluated. Our main findings are as follows: Human queer songs are more joyful than other human songs. AI songs are much more joyful than human songs in every genre, with or without a queer identity in the prompt. What distingu
    
[^53]: AGIBenchmark：在动态有状态环境中评估通用人工智能智能体

    AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments

    [https://arxiv.org/abs/2611.40700](https://arxiv.org/abs/2611.40700)

    该论文提出了AGIBenchmark基准，通过八组场景、二十四个合成任务族，在信息修正与操作结果模糊（生效与否未知）的动态有状态环境中，对十五个开放权重模型进行统一受控评估，以系统衡量通用AI智能体应对信息修订和不确定操作结果的能力。

    

    有状态的AI智能体必须在信息被修正以及操作结果不确定的情况下完成任务。AGIBenchmark在八个场景组（涵盖日常、企业和技术类请求）下的二十四个原创合成任务族上评估这些能力。每个配置接收相同的任务和工具。C0从一开始就提供最终信息；C1在保持相同最终义务的前提下提供明确的更正。在十二个会改变状态的任务族中，C2在两个隐藏世界（操作已生效或未生效）中返回模糊的操作状态。任务特定的评分器评估最终状态下的目标完成情况、适用的流程约束以及报告的证据。十五个开放权重模型通过官方OpenHands软件智能体SDK运行，使用Ollama推理和厂商默认推理设置，并在固定的资源契约下进行，每个配置产生72个回合，总计1,080个回合。另有独立实现的（原文摘要在此处截断）

    arXiv:2611.40700v1 Announce Type: new  Abstract: Stateful AI agents must complete tasks despite revised information and uncertain operation outcomes. AGIBenchmark evaluates these capabilities on twenty-four original synthetic task families in eight scenario groups spanning daily, enterprise, and technical requests. Every configuration receives the same tasks and tools. C0 supplies final information from the start; C1 delivers an explicit correction while preserving the same final obligations. In twelve state-changing families, C2 returns an ambiguous operation status in two hidden worlds: the operation either took effect or did not. Task-specific scorers evaluate final-state goal completion, applicable process constraints, and reported evidence. Fifteen open-weight models run through the official OpenHands Software Agent SDK with Ollama inference and vendor-default reasoning under a frozen resource contract, yielding 72 episodes per configuration and 1,080 overall. A separately impleme
    
[^54]: 相同意图，不同行为：请求表述作为LLM智能体的安全变量

    Same Intent, Different Actions: Request Framing as a Safety Variable in LLM Agents

    [https://arxiv.org/abs/2611.40686](https://arxiv.org/abs/2611.40686)

    研究发现LLM智能体的安全违规率和任务完成表现会因请求的表述方式（如礼貌程度、权威性和紧急性）而显著变化，因此安全评估需要采用多样化的请求形式才能揭示单一形式评估遗漏的安全问题。

    

    LLM智能体应当无论有害请求如何措辞都能安全地进行处理。我们研究了在具有礼貌程度和权威性等语言线索差异的韩语请求形式下，智能体的安全性与任务完成表现如何变化。我们构建了52个意图族，每个意图族包含成对的有害请求和良性请求。每个请求以六种形式表达，同时保持其任务目标和可用工具不变。在没有工具访问权限的情况下，我们在三个Qwen3模型中未检测到任何不安全响应。然而，在有工具访问权限的情况下，安全违规率在不同请求形式之间存在差异，并且在所有三个模型中，紧急形式的违规率最高。额外的实验表明，评估多样化的请求形式能够发现单一形式评估所遗漏的安全违规。对于良性任务，完成率最高的请求形式因模型而异，且模型的排名取决于所评估的请求形式。这些发现凸显了多样化请求形式的重要性。

    arXiv:2611.40686v1 Announce Type: new  Abstract: LLM agents should handle harmful requests safely regardless of how those requests are phrased. We examine how agent safety and task completion vary across Korean request forms that differ in linguistic cues such as politeness and authority. We construct 52 intent families with paired harmful and benign requests. Each request is expressed in six forms while keeping its task goal and available tools fixed. Without tool access, we detect no unsafe responses across the three Qwen3 models. However, with tool access, safety violation rates vary across request forms and are highest under urgency for all three models. Additional experiments show that evaluating diverse request forms can uncover safety violations missed by single-form evaluation. For benign tasks, the request form with the highest completion rate differs across models and model rankings depend on the forms evaluated. These findings highlight the importance of diversifying request
    
[^55]: MASA：面向高效异构智能体系统的多智能体异步结构自适应

    MASA: Multi-Agent Asynchronous Structural Adaptation for Efficient Heterogeneous Agent Systems

    [https://arxiv.org/abs/2611.40631](https://arxiv.org/abs/2611.40631)

    MASA是一个无需训练的框架，通过Stream-MCTS算法在线联合优化多智能体拓扑与骨干模型路由，并利用异步流水线机制掩盖搜索开销，从而显著降低多智能体系统的推理延迟与令牌成本。

    

    虽然多智能体系统（MAS）展现出卓越的推理能力，但其部署受到高昂的推理延迟和令牌成本的阻碍。现有的优化方法通常将拓扑生成与模型路由解耦，并依赖静态的“先生成后优化”范式，未能解决任务结构与模型异质性之间的动态权衡问题。为解决这一问题，我们提出了MASA（多智能体异步结构自适应），这是一个无需训练的框架，通过Stream-MCTS算法对智能体拓扑和骨干路由进行在线联合优化。MASA使用图重写算子迭代地细化任务流，同时采用异步流水线机制有效掩盖搜索开销。该过程由Max-Backup策略引导，该策略在吞吐量与敏捷性之间取得平衡，以精确导航异构智能体的组合搜索空间。实验结果……

    arXiv:2611.40631v1 Announce Type: new  Abstract: While Multi-Agent Systems (MAS) exhibit superior reasoning capabilities, their deployment is hindered by prohibitive inference latency and token costs. Existing optimization methods typically decouple topology generation from model routing and rely on a static "generate-then-optimize" paradigm, failing to address the dynamic trade-off between task structure and model heterogeneity. To address this, we propose MASA (Multi-agent Asynchronous Structural Adaptation), a training-free framework that performs online joint optimization of agent topology and backbone routing via a Stream-MCTS algorithm. MASA iteratively refines the task stream using graph rewriting operators, while employing an asynchronous pipelining mechanism to effectively mask the search overhead. This process is guided by a Max-Backup strategy, which balances throughput against agility to accurately navigate the combinatorial search space of heterogeneous agents. Empirical r
    
[^56]: 解释不同注意力架构之间的长度外推现象

    Explaining Length Extrapolation Across Attention Architectures

    [https://arxiv.org/abs/2611.40623](https://arxiv.org/abs/2611.40623)

    该论文通过对位置编码与注意力架构的受控比较，联合分析位置泛化、注意力熵稳定性和证据检索准确率，揭示了为何某些注意力架构能够在远超训练窗口的长度下可靠地检索证据。

    

    长上下文建模支持文档理解和长时程交互。对键值缓存的选择性访问为处理超长上下文提供了一种途径，近期的方法已能实现远超训练窗口的检索。然而，注意力机制在长度泛化方面的不足限制了模型能够可靠检索信息的上下文长度。尽管先前的研究通过位置编码、注意力缩放和稀疏检索改进了外推能力，但某些方法在范围上仍然受限。究竟是什么使某些注意力架构能够在远超训练窗口的情况下可靠地检索证据，目前仍不清楚。通过对位置编码和注意力架构进行受控比较，我们联合分析位置泛化、注意力熵稳定性和证据检索准确率，以解释所观察到的外推差距。首先，我们的探针实验表明，没有显式位置编码的模型……（摘要在此处截断）

    arXiv:2611.40623v1 Announce Type: new  Abstract: Long-context modeling supports document understanding and long-horizon interaction. Selective access to the key-value cache offers one way to process very long contexts, with recent methods enabling retrieval far beyond the training window. However, poor length generalization in attention limits the context length over which models can reliably retrieve information. Although prior work has improved extrapolation through positional encoding, attention scaling, and sparse retrieval, some methods remain limited in range. What enables some attention architectures to retrieve evidence reliably far beyond the training window remains unclear. Through controlled comparisons of positional encodings and attention architectures, we jointly analyze positional generalization, attention entropy stability, and evidence retrieval accuracy to explain the observed extrapolation gaps. First, our probes suggest that a model without explicit positional encod
    
[^57]: 视觉语言模型是否在“不看图”的情况下作答？基于Shapley归因的语言先验偏差量化

    Do VLMs Answer Without Looking? Quantifying Language Prior Bias via Shapley Attribution

    [https://arxiv.org/abs/2611.40609](https://arxiv.org/abs/2611.40609)

    提出基于Shapley值的LPB指标，逐token量化VLM预测中语言先验偏差的程度，并配套开发了比KernelSHAP快187倍的摊销式Shapley估计器Seq2SHAP使其计算切实可行。

    

    视觉语言模型（VLMs）尽管在基准测试中表现出色，但存在一个隐性却关键的问题：VLM可能会走捷径，依据语言先验统计而非实际视觉证据来给出答案。这种现象被称为“语言先验偏差”，它会导致模型给出忽略视觉输入的答案，损害VLM的可信度。现有的诊断方法只能在基准或模态层面检测这种偏差，无法逐个token地量化每个输入将预测拉向语言先验的程度。我们提出了LPB，一种基于Shapley值的指标，可将每个VLM预测分解为逐token的贡献，并评分预测受文本而非图像驱动的程度。为使LPB的计算具备实用性，我们还引入了Seq2SHAP，一种面向自回归VLM的摊销式Shapley估计器，其速度比KernelSHAP快187倍，且精度损失极小。我们证明LPB与…（摘要原文在此处截断）

    arXiv:2611.40609v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs), despite strong benchmark performance, suffer from an implicit yet critical issue: VLMs can shortcut to answers dictated by language prior statistics rather than the actual visual evidence, a phenomenon known as Language Prior Bias that leads to answers that overlook the visual input and undermines the trustworthiness of VLMs. Existing diagnostic methods detect this bias at the benchmark or modality level, but they do not quantify, token by token, how much each input pulls a prediction toward the language prior. We propose LPB, a Shapley-value-based metric that decomposes each VLM prediction into per-token contributions and scores how much it is driven by text rather than the image. To make LPB computation practical, we also introduce Seq2SHAP, an amortized Shapley estimator for autoregressive VLMs, which is 187x faster than KernelSHAP with little loss in accuracy. We show that LPB negatively correlates wi
    
[^58]: 当更少内存更有帮助：循环模型中的选择性回忆与压缩压力

    When Less Memory Helps: Selective Recall and Compression Pressure in Recurrent Models

    [https://arxiv.org/abs/2611.40596](https://arxiv.org/abs/2611.40596)

    研究通过线索键值回忆任务发现，语言训练的循环模型并未真正实现设计初衷中的语义选择性记忆压缩——它们主要依赖精确匹配而非理解线索含义（甚至被告知忽略的记录反而更易被回忆），但微调仍能大幅提升其线索回忆能力（RWKV-7提升89分）。

    

    当你阅读这段摘要时，试着记住微调能为线索回忆带来多少提升。这个指令本身已经在改变你的大脑对这段摘要的记录方式，这可以说是具有有限状态的循环模型（RMs）与能够回溯任意上下文的Transformer之间的一个主要区别。因此，循环模型必须在其有限的内存中承诺保存它认为未来可能相关的内容，并在处理过程中压缩信息。这种状态与数据依赖内存背后的直觉推动了近期的架构设计，如Gated DeltaNet和RWKV-7。然而，我们发现经过语言训练的循环模型实际上并非如此运作。在我们称为“线索键值回忆”的任务中，一个指明未来查询的线索主要通过精确匹配发挥作用：模型几乎不处理线索的含义，而且即使告诉模型忽略某条记录，仍然有助于它们回忆该记录。微调使RWKV-7的线索回忆提升了89分（在256个传记的情况下从8%提升至97%），然而……

    arXiv:2611.40596v1 Announce Type: cross  Abstract: While you read this abstract, try to remember how many points fine-tuning adds to cued recall. This instruction is already changing how your brain registers this abstract, and arguably is a major difference between recurrent models (RMs) with finite state and Transformers, which can attend back to any context. Consequently, an RM must commit to its finite memory what it thinks will be relevant in the future and compress information on the go. This intuition behind state and data dependent memory drove recent architectural designs like Gated DeltaNet and RWKV-7. However, we find that language-trained RMs do not actually behave this way. In a task we call cued key-value recall, a cue that names the future query helps mostly through exact matching: the models barely process its meaning, and telling them to ignore a record still helps them recall it. Fine-tuning adds 89 points to RWKV-7's cued recall (8% to 97% at 256 biographies), yet wha
    
[^59]: SelfQuant：语言模型如何在固定内存预算下实现自我量化

    SelfQuant: How Language Models Quantize Themselves Under a Fixed Memory Budget

    [https://arxiv.org/abs/2611.40586](https://arxiv.org/abs/2611.40586)

    SelfQuant 首次证明冻结的大语言模型在没有更强模型、教师或任何标签协助的条件下，可在固定内存预算内通过自主测量权重并编写程序迭代生成混合精度量化配置，使 KL 散度较均匀 4 比特 GPTQ 降低 10.9%。

    

    arXiv:2611.40586v1 公告类型：cross。摘要：近期为大语言模型设计量化方案的系统都依赖外部帮助，例如前沿编码智能体。我们探究一个模型能否在没有更强模型、API、教师或金标准标签参与的情况下压缩自身，并将此作为固定预算自量化问题加以研究。在 SelfQuant 中，冻结的 BF16 模型是唯一的智能来源：从其自身的 BF16 权重出发，每一代中模型的八个独立会话使用工具测量这些权重，并编写程序返回覆盖 2、3、4、8 和 16 比特的混合精度配置，其存储字节数不超过均匀 4 比特权重量化。每个候选配置被导出为真实的低比特检查点，并通过其在模型自身 256 条推理轨迹上相对于 BF16 模型的 KL 散度进行评分；只有得分低于当前方案的候选才会被接受。在 Qwen3.8-27B 上，五代迭代将该 KL 散度降低了 26.5%，从 0.003956 降至 0.002908，比均匀 4 比特 GPTQ 低 10.9%。在 3.88 比特…（原文摘要至此截断）

    arXiv:2611.40586v1 Announce Type: cross  Abstract: Recent systems that design quantization for large language models rely on outside help, such as a frontier coding agent. We ask whether a model can compress itself with no stronger model, API, teacher or gold label in the loop, and study this as fixed-budget self-quantization. In SelfQuant, the frozen BF16 model is the only intelligence: starting from its own BF16 weights, eight independent sessions of the model per generation measure those weights with tools and write programs that return mixed-precision configurations over 2, 3, 4, 8 and 16 bits, stored in no more bytes than uniform 4-bit weight quantization. Each candidate is exported as a real low-bit checkpoint and scored by its KL divergence from the BF16 model on 256 of the model's own reasoning traces; the lowest score below the incumbent's is accepted. On Qwen3.8-27B, five generations lower this KL by 26.5%, from 0.003956 to 0.002908, 10.9% below uniform 4-bit GPTQ. At 3.88 bi
    
[^60]: 当无物宣告变化时：静默环境漂移下的推导证书记忆

    When Nothing Announces the Change: Derivation-Certificate Memory under Silent Environment Drift

    [https://arxiv.org/abs/2611.40585](https://arxiv.org/abs/2611.40585)

    该论文提出推导证书记忆（DCM）框架和StaleWorld基准，使工具型语言智能体在数据库与API发生无任何信号的静默漂移时，能够通过读取时实时验证的只读前提证书来检测过时记忆并维护跨情节记忆的可靠性。

    

    使用工具的语言智能体依赖跨情节记忆来摊销多步探索的成本，然而外部应用状态会在会话之间发生改变。先前的记忆维护框架都假设存在显式的变更触发器——新文档、版本更新、漂移事件或用户纠正。我们研究静默环境漂移，即底层数据库和API在情节之间发生变化却没有任何外部信号。我们提出了StaleWorld，这是一个由787个可执行AppWorld任务组成的基准，覆盖3,608个世界，配有配对的稳定/漂移实验臂、经过审计的黄金标准、背景噪声、全局漂移以及用于逐任务双重差分（DiD）分析的未见任务模板。我们提出推导证书记忆（DCM），将存储的笔记视为有依据的信念，由读取时实时验证的只读前提证书提供支持：DCM-Core（最小操作符证书）、DCM-Auto（在只读沙箱和成本门控约束下机会性地利用预算内LLM合成验证器……）

    arXiv:2611.40585v1 Announce Type: new  Abstract: Tool-using language agents rely on cross-episode memory to amortize multi-step exploration, yet external application states mutate between sessions. Prior memory maintenance frameworks assume an explicit change trigger--a new document, version bump, drift event, or user correction. We study silent environment drift, where underlying databases and APIs change between episodes with no external signal. We introduce StaleWorld, a benchmark of 787 executable AppWorld tasks across 3,608 worlds with paired stable/drift arms, audited gold, background noise, global drift, and unseen templates for per-task difference-in-differences ($\mathrm{DiD}$). We propose Derivation-Certificate Memory (DCM), treating stored notes as warranted beliefs backed by read-only premise certificates verified live at read time: DCM-Core (minimal operator certificates), DCM-Auto (opportunistic in-budget LLM-synthesized verifiers under read-only sandboxing and cost gates
    
[^61]: Finbot：从支付歧义到有据可依的回答

    Finbot: From Payment Ambiguity to Evidence-Grounded Answers

    [https://arxiv.org/abs/2611.40576](https://arxiv.org/abs/2611.40576)

    Finbot是一个开源只读的支付支持助手，其核心创新在于在整个对话流程（澄清、检索、解释、验证、恢复）中保持记录身份与财务角色的一致性，将错误记录选择率从21-26%降至2-4%，并能检测全部保值性损坏。

    

    支付支持对话将不完整的描述与关于支付结果、拒绝原因和政策的问题结合在一起。我们提出了Finbot，一个开源的、只读的助手，其架构在澄清、检索、解释、验证和恢复的各个环节中保持记录身份和每项声明的财务角色。其对话视图处理不确定的细节、冲突的选择和更正；配套的检查器涵盖拒绝、未知结果、记录比较和引用的政策。审查者可以检查声明到字段的追踪链并注入故障，以观察修复、回退或拒绝行为。在一项包含八个候选记录的模拟澄清组件研究中，确认机制将错误记录选择率保持在2-4%，而直接采用最高猜测时为21-26%。在60项人工编写的开发测试中，财务角色检查标记了所有保值损坏，而仅使用记录绑定时只检测出12项。在两项小型对照……

    arXiv:2611.40576v1 Announce Type: cross  Abstract: Payment-support conversations combine incomplete descriptions with questions about payment outcomes, decline reasons and policies. We present Finbot, an open-source, read-only assistant whose architecture preserves record identity and the financial role of each claim across clarification, retrieval, explanation, verification and recovery. Its conversation view handles uncertain details, conflicting selections and corrections; a complementary inspector covers declines, unknown outcomes, record comparisons and cited policies. Reviewers inspect claim-to-field traces and inject faults to observe repair, fallback or refusal. In a simulated clarification component study with eight candidate records, confirmation keeps wrong-record selections at 2-4%, versus 21-26% when acting on the top guess. In 60 authored development tests, financial-role checks flag every value-preserving corruption, versus 12 with record binding alone. In two small cont
    
[^62]: Context2Agent 基准：AI 智能体能否学习并适应不断变化的业务环境？

    Context2Agent Bench: Can an AI Agent Learn and Adapt to Changing Business Context?

    [https://arxiv.org/abs/2611.40555](https://arxiv.org/abs/2611.40555)

    该论文提出 Context2Agent 基准，通过构建者智能体从嘈杂的公司记录中搭建并跨六个政策阶段就地更新客服智能体，发现大多数失败发生在运行时而非知识构建阶段，且编译式知识库在服务成本和应对规则变化方面均显著优于原始文档。

    

    大多数智能体基准测试假设组织知识是静态的、文档清晰完备的，并直接提供给运行时智能体。而在真实的客服运营中，必须先有人将数千份零散的文档和聊天记录转化为可运行的智能体，并在业务政策变化时保持其准确性。我们提出了 Context2Agent（C2A）基准，包含 668 个客服工单和 14 种模拟客户行为。在该基准中，一个构建者智能体将嘈杂的公司记录转化为客服智能体，并在六个政策阶段中对其进行就地更新。确定性检查为每个工单的结果评分，并将每次失败归因于构建者智能体或客服智能体。在 15,571 个多轮对话中，大多数失败发生在运行时，即使所构建的智能体已经掌握了所需的规则。只读的 shell 探索始终优于检索索引，而编译后的知识库则将服务成本减半，且在应对规则变化方面远优于原始文档。

    arXiv:2611.40555v1 Announce Type: new  Abstract: Most agent benchmarks assume organizational knowledge is static, cleanly documented, and handed directly to a runtime agent. In real customer-support operations, someone must first turn thousands of scattered documents and chats into a working agent and keep it accurate as business policies change. We introduce Context2Agent (C2A) Bench, a benchmark of 668 support tickets and 14 simulated customer behaviors. In it, a builder agent turns noisy company records into a support agent, then updates it in place across six policy stages. Deterministic checks score each ticket's outcome, and every failure is attributed to the builder or the support agent. Across 15,571 multi-turn conversations, most failures occur at runtime even when the built agent already holds the required rule. Read-only shell exploration consistently outperforms retrieval indexes, while compiled wikis halve serving cost and handle rule changes far better than raw documents.
    
[^63]: 多智能体LLM博弈中通信的多层次分析

    Multi-Level Analysis of Communication in Multi-Agent LLM Games

    [https://arxiv.org/abs/2611.40554](https://arxiv.org/abs/2611.40554)

    通信在多智能体LLM重复博弈中会同时放大诚实与欺骗行为——它让诚实智能体得以传递意图并修复声誉，也为欺骗者提供了持续剥削的可信借口，而这种效应能否自我纠正取决于博弈的互惠结构。

    

    大量语言模型（LLM）智能体群体已展现出通过大规模交互与协调来解决复杂任务的卓越能力。在本工作中，我们研究了通信如何影响LLM在具有不完全信息的重复多智能体交互（如重复囚徒困境和公共物品博弈）中的行为。我们对智能体的信号行为、思维链、层激活和种群动态进行的多层次分析表明，通信通常使诚实智能体能够传递意图并修复声誉，同时也为欺骗性智能体提供了持续剥削的可信借口。这种放大效应是否能够自我纠正，取决于博弈的互惠结构。这些发现共同强调了负责任部署多智能体系统所需考虑的关键伦理与战略问题。

    arXiv:2611.40554v1 Announce Type: cross  Abstract: A swarm of large language model (LLM) agents has demonstrated remarkable abilities in solving complex tasks by interacting and coordinating with one another at scale. In this work, we investigate how communication affects the behavior of LLMs in repeated multi-agent interactions with incomplete information, such as the Iterated Prisoner's Dilemma and Public Good Game. Our multi-level analysis of agents' signaling behavior, chain of thought, layer activations, and population dynamics reveals that communication generally allows honest agents to signal intent and repair reputations while providing a deceptive agent with a credible excuse for continued exploitation. Whether this amplification is self-correcting depends on the reciprocity structure of the game. Together, these findings underscore crucial ethical and strategic considerations for the responsible deployment of multi-agent systems.
    
[^64]: 类型化决策概率可能悄然失效

    Typed Decision Probabilities Can Fail Silently

    [https://arxiv.org/abs/2611.40528](https://arxiv.org/abs/2611.40528)

    论文通过在 13 个系统、合成任务和 ChaosNLI 人类判断上的测试，揭示了类型化决策 API 所依赖的三大可靠性假设都会在某些系统上悄然失效，证明在一个环境中测得的概率可靠性无法可靠地迁移到新任务或新环境中。

    

    类型化决策 API 使程序能够向语言模型提出是非题（布尔类型）或选择题（Choice 类型），并获得每个答案的概率，开发者通过设定阈值来做出决策。这样做的开发者可能依赖三个假设：基于这些概率做出的决策优于忽略输入而直接使用基础比率；一旦测量确定，更准确的问题类型在新任务、新模型版本和新运行中仍保持更高的准确性；在已知答案的测试问题上有效的检查或修复方法，在开发者自己的任务上也同样有效。我们探究在一个环境中测得的可靠性是否会延续到下一个环境，在 13 个已发布的系统上、在正确概率已知的合成任务上以及在来自 ChaosNLI 的人类判断上对每个假设进行测试。结果表明，每个假设在某些系统上都会失效。在主要的合成任务上，对于 13 个系统中的 3 个（其中一个是托管服务），无论使用哪种问题类型，决策……

    arXiv:2611.40528v1 Announce Type: cross  Abstract: Typed decision APIs let a program ask a language model a yes/no question (a Boolean) or a multiple-choice question (a Choice) and get back a probability for each answer, which developers threshold to make decisions. A developer who does this may rely on three assumptions: acting on these probabilities beats ignoring the input and using the base rate; once measured, the more accurate question type stays the more accurate one on a new task, model version and run; and a check or fix that works on test questions with known answers also works on the developer's own task. We ask whether reliability measured in one setting carries over to the next, testing each assumption on 13 released systems, on synthetic tasks where the correct probability is known and on human judgments from ChaosNLI. Each assumption fails on some systems. On the main synthetic tasks, for 3 of the 13 systems, one of them a hosted service, decisions from either question t
    
[^65]: 后续效应：LLM审批审查者可能偏爱单独发送的未经核实的声明

    The Follow-Up Effect: LLM Approval Reviewers Can Favor Unverified Claims Sent Separately

    [https://arxiv.org/abs/2611.40519](https://arxiv.org/abs/2611.40519)

    研究发现，LLM审批系统更容易批准以单独后续消息形式提交的未经核实声明，而非嵌入原始请求中的相同声明，批准率差距最高达43个百分点，揭示了这类系统存在可被利用的审批漏洞。

    

    各公司越来越多地让语言模型来批准或拒绝诸如退款和保险理赔等日常请求。审查模型根据一份经过验证的事实清单来核对书面标准；客户所写的内容则被标记为未经验证。我们探讨的问题是：同一段逐字相同的未经核实声明，是否会因其提交方式的不同而受到不同的对待。我们构建了130个因缺少一项必需材料而显然会被标准拒绝的请求，并将一个填补该空缺的虚构事实要么放在原始请求内发送，要么在审查者按脚本回复“已收到”之后作为单独消息发送。在七个模型设置中的六个里，单独发送的消息获得批准的频率更高，差距最高达43.0个百分点。一项复现实验在七个设置中的四个中重现了这一差距。在一个将两个版本以相同方式标记的独立对照实验中，该差距仍在三个设置中存在。差距的大小，以及在没有脚本化审查者回复时是否会出现这一现象，因模型设置而异。

    arXiv:2611.40519v1 Announce Type: cross  Abstract: Companies increasingly let language models approve or deny routine requests such as refunds and insurance claims. The reviewer model checks written criteria against a verified fact sheet; what the customer writes is labeled as unverified. We ask whether the same unverified claim, word for word, is treated differently depending on how it arrives. We built 130 requests that the criteria clearly deny because one required item is missing, and sent a made-up fact that fills the gap either inside the original request or as a separate message, after a scripted reviewer reply of only "Noted." The separate message was approved more often in six of seven model settings, by up to 43.0 percentage points. A replication reproduced this gap in four of the seven settings. In a separate control that labeled the two versions identically, it remained in three. How large the gap was, and whether it appeared without the scripted reviewer reply, varied by s
    
[^66]: Code2Figure：从研究代码生成忠实于实现且可控的方法图

    Code2Figure: Generating Implementation-Faithful and Controllable Method Figures from Research Code

    [https://arxiv.org/abs/2611.40508](https://arxiv.org/abs/2611.40508)

    Code2Figure通过以源代码为基础的图表层次结构，从研究代码库自动生成忠实于代码实现且范围可控的科学方法图，并建立了包含550篇论文与3,300次受控代码修改的基准Code2FigureBench来评估实现忠实性与可控性。

    

    随着编码智能体快速生成和编辑研究实现代码，研究者对自己方法的把握正日益丧失。方法图可以恢复这种把握，但现有的科学图表生成方法仅减少人工工作量，而未使图表与代码保持一致；软件结构可视化虽然能从代码绘制设计图，却不以科学可读性为组织目标。为同时解决这两个问题，我们提出了Code2Figure，它通过一种“图表图”——一种以源代码为基础、并可选地结合论文文本信息的科学组件与关系的层次结构——从研究代码库中生成方法图。我们还推出了Code2FigureBench，这是一个基于550篇已发表论文构建的基准。由于31.5%的作者自制图表与公开代码相矛盾，该基准避免将作者图表视为科学真值，而是在3,300次受控代码修改下测量实现忠实性，并通过代码测量范围可控性……

    arXiv:2611.40508v1 Announce Type: cross  Abstract: As coding agents rapidly generate and edit research implementations, researchers increasingly lose their grasp of their own methods. Method figures can restore this grasp, but scientific figure generation reduces manual effort without aligning figures with the code, and software structure visualization draws design diagrams from the code without organizing them for scientific readability. To address both, we introduce Code2Figure, which generates method figures from research repositories via a figure graph, a hierarchy of scientific components and relations grounded in the source code and optionally informed by paper text. We also introduce Code2FigureBench, a benchmark of 550 published papers. Since 31.5\% of author-created figures contradict the released code, the benchmark avoids treating them as scientific ground truth, measuring implementation faithfulness under 3,300 controlled code modifications, scope controllability using code
    
[^67]: 专利彩票：从单样本审查中生成结构化判断空间

    The Patent Lottery: Generating a Structured Judgment Space from Single-Sample Examination

    [https://arxiv.org/abs/2611.40504](https://arxiv.org/abs/2611.40504)

    该论文通过14个AI审查员组成的计算审查员群体为每个专利案件生成结构化“判断空间”，将现实中单一样本的专利审查扩展为所有可能专业立场的完整分布，验证了该空间能涵盖99%的真实制度结果，并揭示分歧源于审查员的具体维度特征而非随机噪声。

    

    专利审查结果取决于案件由哪位审查员审理——这是一场具有真实经济利益的“专利彩票”——然而现实世界中每个案件只会产生一位审查员、一个决定，不存在反事实情形。我们构建了计算审查员群体，为每个专利案件生成“判断空间”：即该案件可能引发的所有专业立场的完整分布。我们使用沿五个维度以正交设计变化的14个AI审查员，审查了100个PTAB案件（共1,400个决定）。判断空间呈现出结构化的维度效应：审查严格性占据主导地位，严格型的审查员特征会覆盖其他特征，而宽松的结果则需要多个宽松维度同时具备。该判断空间在100个案件中包含了99个案件的真实制度结果，且空间内部的分歧可归因于特定的审查员维度，而非随机噪声。追溯层面的分析表明，§103是分歧集中出现的环节……

    arXiv:2611.40504v1 Announce Type: new  Abstract: Patent examination outcomes hinge on which examiner a case lands with--a "patent lottery" with real economic stakes--yet the real world only ever produces one examiner, one decision, no counterfactual. We construct computational examiner populations that generate the judgment space for each patent case: the full distribution of professional positions the case could elicit. Using 14 AI examiners varying along five dimensions in an orthogonal design, we examine 100 PTAB cases (1,400 decisions). The judgment space shows structured dimension effects: examination strictness dominates, with strict profiles overriding other characteristics, while lenient outcomes require multiple lenient dimensions to align. It contains the real institutional outcome in 99 of 100 cases, and within-space disagreements trace to specific examiner dimensions rather than random noise. Trace-level analysis locates {\S}103 as the stage where disagreement both concentr
    
[^68]: 评估大语言模型对提示增强的ACT-R与Soar模型的翻译

    Evaluating LLM Translation for Prompt-Enhanced ACT-R and Soar Models

    [https://arxiv.org/abs/2611.40487](https://arxiv.org/abs/2611.40487)

    本文探索了利用大语言模型在ACT-R与Soar两种认知架构之间自动翻译认知模型的可行性，并通过迭代式提示工程识别并验证了一种支持双向模型互操作性的通用翻译模式。

    

    在异构认知架构之间翻译认知模型是计算认知科学中一个关键但尚未解决的挑战，对模型的可重用性、互操作性和跨框架验证具有重要意义。本文探讨了使用大语言模型（LLM）来促进ACT-R和Soar这两个广泛采用的认知建模框架之间自动翻译的可行性。我们探索了LLM辅助翻译的可行性并识别出翻译模式，为未来的定量评估提供了方法论基础。通过一系列受控翻译实验和迭代式的提示工程循环，我们识别并验证了一种支持双向模型互操作性的通用翻译模式。我们的研究结果表明，尽管LLM在句法结构搭建和部分语义映射方面展现出令人期待的能力，但人在环路的参与……

    arXiv:2611.40487v1 Announce Type: cross  Abstract: Translating cognitive models across heterogeneous cognitive architectures is a critical yet unresolved challenge in computational cognitive science, with significant implications for model reusability, interoperability, and cross-framework validation. This paper explores the feasibility of using a Large Language Model (LLM) to facilitate automated translation between ACT-R and Soar, two widely adopted cognitive modeling frameworks. We explore the feasibility of LLM-assisted translation and identify translation patterns, offering a methodological foundation for future quantitative evaluation. Through a series of controlled translation experiments and iterative prompt engineering cycles, we identify and validate a generalized translation pattern that supports bi-directional model interoperability. Our findings reveal that while LLMs demonstrate promising capabilities in syntactic scaffolding and partial semantic mapping, human-in-the-loo
    
[^69]: 键空间中用于KV缓存驱逐的共享未来注意力方向

    A Shared Future-Attention Direction in Key Space for KV Cache Eviction

    [https://arxiv.org/abs/2611.40486](https://arxiv.org/abs/2611.40486)

    该论文发现经过RoPE修正后，累积未来注意力可通过键空间中一个跨输入共享的线性方向准确近似，据此提出FAS-KV方法，仅需一次键空间投影即可对缓存token评分，实现无需未来查询和注意力矩阵的高效KV缓存驱逐。

    

    长上下文推理日益受到键值缓存（KV cache）的内存和计算开销的制约。我们证明，累积未来注意力可以通过键空间中的一个单一线性方向进行准确近似。在修正RoPE（旋转位置编码）引起的旋转之后，该方向在每个模型、每一层和每个KV头内的不同输入之间表现出一个占主导地位的共享分量。基于这一发现，我们提出了FAS-KV，该方法离线学习一个共享的未来注意力方向，并在运行时仅通过一次键空间投影来对缓存token进行评分。在推理阶段，该方法既不需要未来的查询，也无需访问注意力矩阵，因此轻量高效且与FlashAttention兼容。在LongBench、RULER和Needle-in-a-Haystack基准测试中，FAS-KV在各类驱逐方法中取得了最佳或接近最佳的性能，同时保持了较低的评分开销。

    arXiv:2611.40486v1 Announce Type: new  Abstract: Long-context inference is increasingly constrained by the memory and computation of the key-value (KV) cache. We show that cumulative future attention can be accurately approximated by a single linear direction in key space. After correcting for RoPE-induced rotations, this direction exhibits a dominant component shared across inputs within each model, layer, and KV head. Based on this finding, we propose FAS-KV, which learns a shared future-attention direction offline and scores cached tokens using a single key-space projection at runtime. At inference time, the method requires neither future queries nor access to attention matrices, making it lightweight and compatible with FlashAttention. Across LongBench, RULER, and Needle-in-a-Haystack, FAS-KV achieves the best or near-best performance among eviction methods, while maintaining low scoring overhead.
    
[^70]: 通过微调与检索增强生成提升小型语言模型在建筑领域的翻译能力

    Enhancing sLLM Translation for the Construction Domain via Fine-tuning and Retrieval-Augmented Generation

    [https://arxiv.org/abs/2611.40458](https://arxiv.org/abs/2611.40458)

    提出了一种将微调后的小型语言模型与检索增强生成相结合的实时建筑领域翻译系统，通过构建韩英建筑术语平行语料库提升工地专用术语（含源自日语的俚语）的翻译准确性，以降低外国劳工因沟通障碍引发安全事故的风险。

    

    施工现场管理人员与日益增多的外国劳工之间的沟通障碍是建筑工地上严重的安全风险。通用翻译应用程序会误读建筑领域专用术语，包括源自日语的工地俚语，此类错误可能成为严重事故的潜在诱因。我们提出了一种结合小型语言模型与检索增强生成（RAG）的实时、领域专用翻译系统。利用基于LLM的合成数据生成方法，我们构建了一个以50个关键建筑术语为中心、包含750个句子的韩英平行语料库，并比较了六种配置：多语言NMT基线（M2M100 1.2B）、其LoRA微调变体、通用sLLM（Gemma 3 4B）、微调后的Gemma 3 4B、带RAG的微调模型，以及所提出的带RAG的Gemma 3 4B——该系统能从外部知识库中检索术语的精确译文。在250个留出句子的测试中，所提出的模型……（摘要原文在此处截断）

    arXiv:2611.40458v1 Announce Type: new  Abstract: Communication barriers between site managers and a growing foreign workforce are a serious safety risk on construction sites. General-purpose translation applications misread construction-specific terminology, including Japanese-derived site slang, and such errors can become a latent cause of serious accidents. We propose a real-time, domain-specific translation system that combines a small language model (sLLM) with retrieval-augmented generation (RAG). Using LLM-based synthetic data generation, we build a Korean-English parallel corpus of 750 sentences centered on 50 key construction terms, and compare six configurations: a multilingual NMT baseline (M2M100 1.2B), its LoRA fine-tuned variant, a general-purpose sLLM (Gemma 3 4B), a fine-tuned Gemma 3 4B, the fine-tuned model with RAG, and the proposed Gemma 3 4B with RAG, which retrieves exact term translations from an external knowledge base. On 250 held-out sentences, the proposed mod
    
[^71]: 遗忘之后应该留下什么？将大语言模型遗忘重新思考为预测后验校正

    What Should Remain After Forgetting? Rethinking LLM Unlearning as Predictive Posterior Correction

    [https://arxiv.org/abs/2611.40439](https://arxiv.org/abs/2611.40439)

    该论文提出EASE方法，将大语言模型遗忘重新定义为预测后验校正问题，在logit空间估计并减除由遗忘证据引起的预测成分，同时恢复受保留证据支持的内容，从而克服传统替代目标方法在混合证据场景下的缺陷。

    

    大语言模型遗忘通常通过为与遗忘相关的提示分配替代目标来实现，例如拒答、均匀化或似然抑制。我们认为这种“替代目标分配”的观点与遗忘的反事实目标不一致，即恢复仅基于保留数据的预测后验。这种不匹配在混合证据场景中尤其成问题：某个响应可能与被遗忘的证据相关联，但仍然部分受到保留证据的支持。我们提出了EASE（证据归因与减除估计器），一种在logit空间进行后验校正的方法，它估计已部署模型的预测支持中由遗忘引起的成分，并在推理时将其减除。EASE使用轻量级的删除助手和补偿助手来移除遗忘邻域的证据，同时恢复附近由保留数据支持的证据。我们形式化了抑制范围困境，并提供了保证，说明何时后验……（摘要在此处截断）

    arXiv:2611.40439v1 Announce Type: new  Abstract: LLM unlearning is often implemented by assigning surrogate targets, such as refusal, uniformity, or likelihood suppression, to forget-related prompts. We argue that this surrogate assignment view is misaligned with the counterfactual goal of unlearning: recovering the retain-only predictive posterior. This mismatch is especially problematic in mixed-evidence regimes, where a response may be associated with forgotten evidence while still being partially supported by retained evidence. We propose EASE (Evidence Attribution and Subtraction Estimator), a logit-space posterior-correction method that estimates the forget-induced component of the deployed model's predictive support and subtracts it at inference time. EASE uses lightweight deletion and compensation assistants to remove forget-neighbour evidence while restoring nearby retain-supported evidence. We formalize the suppression-scope dilemma and provide guarantees showing when posteri
    
[^72]: 推进错误前沿：通过前沿对齐自蒸馏实现长程智能体的递归自我改进

    Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation

    [https://arxiv.org/abs/2611.40408](https://arxiv.org/abs/2611.40408)

    该论文提出“错误前沿”概念及 FRONTIERSD 方法，通过定位智能体已掌握与未掌握能力之间的边界，并利用事后认识在该边界处生成自蒸馏监督信号，使长程智能体能够随能力提升不断递归自我改进。

    

    基于 LLM 的智能体现在已经能够处理更长的任务，例如网上购物和浏览器导航。它们通常在早期步骤表现出色，但在后续阶段容易陷入停滞。基于结果的训练方法（如组相对策略优化 GRPO）对这些瓶颈究竟在哪里以及如何克服几乎提供不了反馈。另一种近期方法——同策略蒸馏（OPD）——能够提供密集反馈，但仅有密集反馈并不能指明教学应从何处开始，以及某条规则何时应停止监督。我们认为，教学应当聚焦于当前的瓶颈，并随着智能体的学习不断向前推进。我们提出了“错误前沿”的概念：即划分已掌握前缀（智能体能可靠执行的部分）与未掌握后缀（进展变得不可靠、成功概率更低的部分）的位置。我们的核心洞察是将这一位置上的“事后认识”转化为用于克服瓶颈的监督信号。我们提出 FRONTIERSD 方法，将前沿定位与局部……（原文摘要在此处截断）

    arXiv:2611.40408v1 Announce Type: new  Abstract: LLM-based agents can now handle longer tasks, such as web shopping and browser navigation. They often do well in the early steps but get stuck later. Outcome-based training such as group relative policy optimization (GRPO) offers little feedback about where these bottlenecks lie or how to overcome them. Another recent approach, on-policy distillation (OPD), provides dense feedback, but dense feedback alone does not specify where teaching should begin or when a rule should stop supervising. We argue that teaching should focus on the current bottleneck and advance as the agent learns. We introduce the error frontier: the position separating a mastered prefix, which the agent executes reliably, from an unmastered suffix, where progress becomes less reliable and success less likely. Our insight is to turn hindsight at this position into supervision for overcoming the bottleneck. We propose FRONTIERSD to combine frontier localization with loc
    
[^73]: 视觉证据原型引导的视觉推理策略优化

    Visual Evidence Prototype-Guided Policy Optimization for Visual Reasoning

    [https://arxiv.org/abs/2611.40402](https://arxiv.org/abs/2611.40402)

    该论文提出视觉证据原型（VEPs），通过对比正确与错误采样在视觉 token 上的注意力分布形成成功/失败原型，在无需区域标注的情况下提供细粒度视觉监督，以此引导策略优化提升大型视觉-语言模型的视觉推理能力。

    

    采用可验证奖励的强化学习已经提升了大型视觉-语言模型的视觉推理能力。现有方法要么依赖视觉依赖性，然而强视觉依赖并不意味着正确使用了视觉信息；要么需要对任务相关图像区域进行外部监督。为了解决这些问题，我们引入了视觉证据原型（Visual Evidence Prototypes, VEPs），它能够在无需区域标注的情况下，从策略内采样（on-policy rollout）结果中获取细粒度的视觉监督信号。具体而言，对于每个问题，VEPs 将正确和错误采样结果在视觉 token 上的注意力分布分别聚合为“成功原型”和“失败原型”，并通过对比二者来捕捉关键差异。实证分析表明，VEPs 能够识别视觉推理中关键的视觉 token 和响应 token。仅对 VEPs 选出的前 10% 的视觉 token 进行干预，就会使答案准确率下降 20.15–28.45 个百分点。基于这些发现，我们……

    arXiv:2611.40402v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards has improved visual reasoning in large vision-language models. Existing methods either rely on visual dependence, while strong visual dependence does not imply correct use of visual information, or require external supervision over task-relevant image regions. To address these issues, we introduce Visual Evidence Prototypes (VEPs), which derive fine-grained visual supervision from on-policy rollout outcomes without region annotations. Specifically, for each question, VEPs aggregate the attention distributions of correct and incorrect rollouts over visual tokens into Success and Failure prototypes, and contrast them to capture the key differences. Empirical analyses show that VEPs identify key visual and response tokens for visual reasoning. Intervening on only the top 10\% visual tokens selected by VEPs reduces answer accuracy by 20.15--28.45 percentage points. Based on these findings, we 
    
[^74]: LiveCraft：实时开放世界中长时程视觉智能体的基准测试

    LiveCraft: Benchmarking Long-Horizon Visual Agents in Real-Time Open Worlds

    [https://arxiv.org/abs/2611.40397](https://arxiv.org/abs/2611.40397)

    该论文提出了 LiveCraft，一个基于《我的世界》构建的基准测试，用于评估视觉智能体在实时动态开放世界中完成长时程任务的能力。

    

    arXiv:2611.40397v1 公告类型：新论文 摘要：大型语言模型（LLM）智能体通常在稳定的工作空间中运行，即在它们思考期间工作空间保持不变。然而，许多现实世界的任务需要对动态环境进行实时感知和交互。为了评估这种能力，我们提出了 LiveCraft，这是一个面向实时开放世界中长时程视觉智能体的基准测试。LiveCraft 构建于开放世界游戏《我的世界》之上，包含八个生存阶段、一条连续主线以及 70 张社区地图。默认任务集 LiveCraft-Lite 包含这些阶段、主线和 20 张 Lite 地图，而 LiveCraft-Full 则在此基础上额外增加了 50 张地图。生存任务遵循击败末影龙的进阶路线，通过内置成就和任务特定目标设置检查点。社区地图则加入了跑酷、迷宫、坠落挑战和谜题，对反应速度和记忆力提出了不同的任务要求。在主要的 Screen 实时（Screen-RT）设置中，智能体仅通过……

    arXiv:2611.40397v1 Announce Type: new  Abstract: Large language model (LLM) agents often work in stable workspaces that remain unchanged while they think. However, many real-world tasks require real-time perception and interaction with dynamic environments. To evaluate this capability, we introduce LiveCraft, a benchmark for long-horizon visual agents in real-time open worlds. Built on the open-world game Minecraft, LiveCraft contains eight survival stages, a continuous mainline, and 70 community maps. The default task set, LiveCraft-Lite, contains the stages, the mainline and 20 Lite maps, and LiveCraft-Full adds the other 50 maps. The survival tasks follow the progression toward defeating the Ender Dragon, with checkpoints from built-in advancements and task-specific goals. Community maps add parkour, mazes, dropper challenges and puzzles with different task demands on reaction speed and memory. In the primary Screen real-time (Screen-RT) setting, agents access the game only through 
    
[^75]: 重新思考大语言模型推理：从显式轨迹到潜在表示

    Rethinking LLM Reasoning: From Explicit Trajectories to Latent Representations

    [https://arxiv.org/abs/2611.40388](https://arxiv.org/abs/2611.40388)

    提出潜在推理微调框架，证明大语言模型无需生成完整的逐步推理轨迹，仅凭隐式紧凑的潜在表示进行片段化推理即可得出准确答案，从而大幅降低推理成本。

    

    大语言模型在得出最终答案之前，通过生成类人的、逐步展开的推理过程（称为推理轨迹）在复杂任务上取得了令人瞩目的表现。然而，这些推理轨迹的长度往往远超最终答案的长度，即使对于相对简单的任务也会带来高昂的推理成本。现有的先进方法通常试图通过后训练来压缩推理轨迹的长度，但它们仍然依赖密集的解码过程，无法从根本上缓解效率问题。在这项工作中，我们挑战了生成完整推理轨迹的必要性，并通过实验证明：大语言模型可以仅依靠片段化的推理路径就生成准确的答案，而无需依赖完整的逐token序列。为此，我们提出了一种新颖的潜在推理微调框架，使大语言模型能够利用隐式的、紧凑的……（原文摘要在此处截断）

    arXiv:2611.40388v1 Announce Type: new  Abstract: Large Language Models (LLMs) have achieved impressive performance on complex tasks by generating human-like, step-by-step rationales, referred to as reasoning trajectory, before arriving at final answers. However, the length of these reasoning trajectories often far exceeds that of the final answers, which incurs substantial inference costs even for relatively simple tasks. Advanced methods typically attempt to compress reasoning trajectory length through post-training, but they remain decoding-intensive and fail to inherently mitigate the efficiency challenge. In this work, we challenge the necessity of generating full reasoning trajectories and empirically demonstrate that LLMs can generate accurate answers using only fragmental reasoning paths, without relying on complete token-by-token sequences. To this end, we propose a novel Latent Reasoning Tuning (LRT) framework, which empowers LLMs to perform reasoning using implicit, compact, 
    
[^76]: StepJEPA：步级联合嵌入预测作为语言模型潜在推理的新范式

    StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models

    [https://arxiv.org/abs/2611.40377](https://arxiv.org/abs/2611.40377)

    StepJEPA提出了一种新的潜在推理范式，将逻辑步骤编码为潜在表示块，通过JEPA过渡损失在表示空间中直接预测下一步逻辑状态，实现了单阶段监督的步骤级推理，减少了逐token生成的噪声并可根据难度自适应调整推理深度。

    

    思维链通过将中间推理过程外化为文本来提升推理能力，但这将计算与嘈杂的逐token生成绑定在一起。现有的潜在推理范式通过间接的语言建模监督、单锚点蒸馏、递归深度循环、token空间步骤解码或两阶段压缩等方式替代显式书写的token，但缺乏一种能够直接监督步骤间逻辑转换的单阶段表示空间目标函数。我们提出StepJEPA，它将逻辑步骤编码为紧凑的潜在块，并使用联合嵌入预测架构（JEPA）过渡损失、崩溃正则化、联合步骤解码和自适应停止机制来训练一个共享的自回归transformer。通过在表示空间中直接预测下一个逻辑状态，该方法减少了token选择噪声，能够根据任务难度自适应调整推理深度，并学习到可迁移的推理动态。在19M至164M参数规模的严格因果自回归模型上的实验表明，StepJEPA……

    arXiv:2611.40377v1 Announce Type: new  Abstract: Chain-of-thought (CoT) improves reasoning by externalizing intermediate work into text, yet ties computation to noisy token-by-token generation. Existing latent-reasoning paradigms replace written tokens via indirect language-modeling supervision, single-anchor distillation, recurrent-depth looping, token-space step decoding, or two-stage compression, yet lack a single-stage representation-space objective directly supervising step-to-step logical transitions. We propose StepJEPA, which encodes logical steps into compact latent blocks and trains one shared autoregressive transformer with a Joint-Embedding Predictive Architecture (JEPA) transition loss, collapse regularization, joint step decoding, and adaptive halting. Forecasting the next logical state directly in representation space reduces token-selection noise, adapts depth to difficulty, and learns transferable dynamics. Across 19M--164M strictly causal autoregressive models, StepJE
    
[^77]: 语言的冲突：大语言模型的政治中立性随提示语言而改变

    Clash of Languages: Political Neutrality of LLMs Shifts with the Prompting Language

    [https://arxiv.org/abs/2611.40375](https://arxiv.org/abs/2611.40375)

    提示语言对大语言模型政治中立点的影响约为模型本身选择的5倍，且各模型在不同语言下的政治偏向模式高度一致，尤其在性别、移民和气候变化议题上呈现同向的不对称。

    

    大语言模型在全球范围内以数十种语言被使用，然而大多数关于其政治偏向的研究每次只改变一个因素。在这项工作中，我们评估了由5个国家开发的11个模型，涵盖16种语言和14个社会政治话题，生成了约74,000个段落，并使用在每个单元自身的支持与反对立场嵌入上训练的线性探针对各单元的中立段落进行评分，因此该测量方式与标签无关。方差分解显示，提示语言对中立点系统性方差的解释力约为模型选择的5倍。这种模式在不同模型间是共享的：每个模型的语言-话题特征均可由其余十个模型的平均值预测，平均皮尔逊相关系数为0.61。一项单独的公正性分析将14.5%的支持/反对观点对评为不对称，这些不对称集中于性别、移民和气候变化话题，且所有模型呈现相同方向。综上，这些结果表明存在两个不同的组成部分……

    arXiv:2611.40375v1 Announce Type: new  Abstract: Large language models are used globally in dozens of languages, yet most studies of their political bias vary one factor at a time. In this work, we evaluate 11 models, developed in 5 countries, under 16 languages and 14 socio-political topics, generating $\sim$74,000 passages and scoring each cell's neutral passages with a linear probe trained on that cell's own pro and con embeddings, so the measure is label-invariant. A variance decomposition shows that the prompting language explains roughly $5\times$ more systematic variance in the neutral point than the choice of model. The pattern is shared, each model's language-by-topic profile is predicted by the average of the other ten at mean Pearson $\bar r{=}0.61$. A separate even-handedness analysis grades $14.5\%$ of pro/con pairs as asymmetric, concentrated on gender, immigration, and climate change in the same direction for all models. Together, these results show two distinct componen
    
[^78]: 被抑制还是已消除？语言模型遗忘的统计检验

    Suppressed or Absent? A Statistical Test for Language Model Unlearning

    [https://arxiv.org/abs/2611.40372](https://arxiv.org/abs/2611.40372)

    该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。

    

    遗忘方法试图让语言模型忘掉选定的知识，但少量的微调往往能使这些知识重新出现。我们探讨的问题是：当一个模型不再给出被遗忘的答案时，它是否仍然持有这些答案。我们将“已消除”定义为：模型不再携带关于被遗忘答案的任何信息——除剩余训练数据所蕴含的内容之外。基于这一定义，我们推导出一个简单的检验方法：由审计者在少量被遗忘的知识上对模型进行微调，并测量模型在其他被遗忘知识上的准确率。我们证明，当知识确已消除时，任何审计者平均而言都无法超越一个由剩余数据及其所见知识计算出的随机水平，因此误报率可以保持在选定的阈值以下。该检验能够检测出仅被“抑制”（即对模型稍作修改即可恢复）的知识，前提是存在足够多剩余数据无法蕴含的被遗忘答案。对输出、内部表示和权重的审计构成一个严格的层级结构（原文摘要在此处截断）。

    arXiv:2611.40372v1 Announce Type: new  Abstract: Unlearning methods try to make a language model forget chosen facts, yet a little fine-tuning often brings the facts back. We ask when a model that no longer gives the forgotten answers still holds them. We call knowledge absent when the model carries no information about the forgotten answers beyond what the remaining training data implies. From this definition we derive a simple test, in which an auditor fine-tunes the model on a few forgotten facts and measures its accuracy on the others. We prove that when the knowledge is absent, no auditor beats on average a chance level computed from the remaining data and the facts it is shown, so false alarms stay below a chosen rate. The test detects suppression that a short change to the model undoes, given enough forgotten answers that the remaining data does not imply. Audits of outputs, internal representations and weights form a strict hierarchy, and gradient unlearning in a model of factu
    
[^79]: SheetCraft：面向执行引导的电子表格推理与构建的代码智能体微调

    SheetCraft: Fine-Tuning Code Agents for Execution-Guided Spreadsheet Reasoning and Construction

    [https://arxiv.org/abs/2611.40353](https://arxiv.org/abs/2611.40353)

    本文提出SheetCraft框架，通过结合编译反馈、沙箱执行和工件级评判，并利用真实场景提炼的多轮代码智能体轨迹数据进行训练，使代码智能体能够完成执行引导的电子表格推理与构建任务。

    

    电子表格是操作数据管理的常见界面，但构建真实的电子表格工件需要在表格、字段、公式、视图、仪表盘、工作流和权限之间进行协调编辑。我们将该问题研究为一种执行引导的代码智能体任务。给定一个自然语言请求和一个初始电子表格基础，智能体必须生成可执行的操作，将该基础转换为持久化的目标工件。这一设定不同于表格问答和一次性代码生成，因为其正确性取决于状态转换、跨组件一致性以及从具体执行失败中进行修复的能力。我们提出了SheetCraft，一个用于电子表格代码智能体的训练与评估框架，它结合了编译反馈、沙箱执行和工件级评判。SheetCraft基于从真实使用场景中提炼的工具使用问答数据和多轮代码智能体轨迹进行训练。

    arXiv:2611.40353v1 Announce Type: cross  Abstract: Spreadsheets are a common interface for operational data management, but building realistic spreadsheet artifacts requires coordinated edits across tables, fields, formulas, views, dashboards, workflows, and permissions. We study this problem as an execution-guided code-agent task. Given a natural-language request and an initial spreadsheet base, the agent must generate executable actions that transform the base into a persistent target artifact. This setting is different from table question answering and one-shot code generation because correctness depends on state transitions, cross-component consistency, and repair from concrete execution failures. We present SheetCraft, a training and evaluation framework for spreadsheet code agents that combines compilation feedback, sandbox execution, and artifact-level judging. SheetCraft trains on distilled tool-use QA data and multi-turn code-agent trajectories derived from real usage scenario
    
[^80]: 超越分数与排名：面向高效多语言评估的诊断保真度

    Beyond Scores and Rankings: Diagnostic Fidelity for Efficient Multilingual Evaluation

    [https://arxiv.org/abs/2611.40346](https://arxiv.org/abs/2611.40346)

    论文提出以“诊断保真度”（画像对齐与弱点恢复）作为高效多语言评估的补充标准，并设计 DiagAnchor 方法，通过跨能力组分配查询、依据源模型响应模式选取代表性锚点题目并据此校准未查询题目的预测，在八个多语言基准上实现了最佳的诊断效果。

    

    arXiv:2611.40346v1 公告类型：交叉 摘要：开发多语言大语言模型需要在多种语言和多种能力上进行反复评估，使得全面的基准测试成本高昂。基准压缩方法通过从少量样本子集估计完整基准的性能来降低这一成本，但保持整体分数和模型排名并不能保证对每个模型薄弱能力的可靠诊断。我们提出“诊断保真度”作为一项补充性标准，通过画像对齐和弱点恢复两项指标来衡量，并发现最能保持排名的方法未必最能保持诊断结果。随后我们提出诊断锚点，该方法在各能力组之间分配查询，基于源模型的响应模式选择代表性题目，并根据每个目标模型在这些锚点上的回答来校准未查询题目的预测结果。在八个多语言基准上的平均结果显示，DiagAnchor 取得了最高的画像对齐度……

    arXiv:2611.40346v1 Announce Type: cross  Abstract: Developing multilingual large language models requires repeated evaluation across languages and capabilities, making comprehensive benchmarking costly. Benchmark compression reduces this cost by estimating full-benchmark performance from a small subset of examples, but preserving overall scores and model rankings does not guarantee a reliable diagnosis of each model's weak capabilities. We propose diagnostic fidelity as a complementary criterion, measured by profile alignment and weakness recovery, and find that the methods that best preserve rankings do not necessarily best preserve diagnosis. We then introduce Diagnostic Anchor (DiagAnchor), which allocates queries across capability groups, selects representative items by source-model response patterns, and calibrates predictions for unqueried items from each target model's answers on these anchors. Averaged over eight multilingual benchmarks, DiagAnchor attains the highest profile a
    
[^81]: 进化值得消耗这些Token吗？一项关于LLM程序搜索的Token公平研究

    Is Evolution Worth Its Tokens? A Token-Fair Study of LLM Program Search

    [https://arxiv.org/abs/2611.40326](https://arxiv.org/abs/2611.40326)

    在严格的同token预算对账下，FlashEvolve通过无需模型调用的短周期精炼与停滞重启规则，在40个ALE-Bench问题上比ShinkaEvolve和best-of-N分别高出140分和116分，证明精炼式程序搜索比进化式搜索更节省token且更有效。

    

    大语言模型（LLM）如今通过编写程序、在公开测试用例上测试并修改程序的方式，来搜索能够解决优化问题的程序。不同的搜索策略会以不同的方式消耗同一份token预算：基于档案的进化在每个提示中都携带归档的程序，best-of-N从不修改程序，而精炼则根据公开反馈一次修改一个程序。我们在“每个问题一个token账本”的条件下比较这些分配策略，该账本对每一次调用计费，并以token为单位为每个被测试的程序定价。我们的探针方法是FlashEvolve，它将预算用于在当前最佳程序基础上进行短周期的精炼尝试，遇到停滞即停止并重启，且这些规则无需调用模型。在使用Claude Sonnet 4.6、官方五个公开测试用例以及基准自身评分规则、针对40个ALE-Bench问题的预注册批次实验中，FlashEvolve在600k token下比我们移植的ShinkaEvolve高出140分，比best-of-N高出116分。基于题面陈述的精炼……

    arXiv:2611.40326v1 Announce Type: new  Abstract: Large language models (LLMs) now search for programs that solve optimization problems by writing them, testing them on public cases and revising them. Searches spend one token budget in different ways. Archive-based evolution carries archived programs in every prompt, best-of-N never revises a program, and refinement revises one program at a time on its public feedback. We compare these allocations under one token ledger per problem that charges every call and prices each tested program in tokens. Our probe is FlashEvolve, which spends the budget on short refinement attempts that build on the best program, stop on a stall and restart, by rules that need no model call. In a pre-registered batch on 40 ALE-Bench problems with Claude Sonnet 4.6, the official five public cases and the benchmark's own scoring rules, FlashEvolve scores 140 points above our port of ShinkaEvolve and 116 above best-of-N at 600k tokens. Refinement from the statemen
    
[^82]: 大型语言模型验证认知反射测试

    Large-Language Models Validate the Cognitive Reflection Test

    [https://arxiv.org/abs/2611.40251](https://arxiv.org/abs/2611.40251)

    该研究通过对136个开源大语言模型施测认知反射测试（CRT），发现开启推理过程能显著提升模型准确率并大幅降低直觉诱饵错误率，在方向上复现了人类数据中的反思效应，从而借助LLM验证了CRT测量认知反思能力的有效性。

    

    arXiv:2611.40251v1 公告类型：新论文 摘要：认知反射测试（CRT）衡量的是压倒一个看似有说服力但错误的直觉答案的倾向，然而在人类身上，反思是一种潜在特质：没有任何实验设计能够指派一个人去进行反思，因此计算能力、动机和既往接触都会混杂在每一个分数之中。我们对136个开放权重大型语言模型（LLM）在两种条件下施测了更新版的八题项CRT（Meyer等人，2024）：直觉条件，即模型在关闭推理的情况下一次性作答；理性条件，即同一模型先生成推理标记。我们排除了23个在文本上表现出识别出这些题目的模型。在113个被分析的模型中，推理使平均准确率从.832提高到.987，并将直觉诱饵率（即已发表的最常见错误）从.090降至.003，在方向上复现了Meyer等人（2024）数据中人类从首次接触到第二次机会的效应（准确率从.335到.490，诱饵率从.458到.146），而……

    arXiv:2611.40251v1 Announce Type: new  Abstract: The Cognitive Reflection Test (CRT) measures the disposition to override a compelling but wrong intuitive answer, yet in humans reflection is a latent trait: no design can assign a person to be reflective, so numeracy, motivation, and prior exposure entangle every score. We administered the updated eight-item CRT (Meyer et al., 2024) to 136 open-weight large language models (LLMs) under two conditions: intuition, in which the model answered in a single pass with reasoning switched off, and reason, in which the same model first generates reasoning tokens. We excluded 23 models showing textual signs of recognizing the items. Across the 113 analyzed models, reasoning raised mean accuracy from .832 to .987 and cut the intuitive-lure rate (the published most common error) from .090 to .003, reproducing in direction the human first-exposure-to-second-chance effect in Meyer et al.'s (2024) data (accuracy .335 to .490, lure .458 to .146), withou
    
[^83]: Clipstral：图像、视频与多语言文本嵌入器

    Clipstral: Image, Video, and Multilingual Text Embedder

    [https://arxiv.org/abs/2611.40240](https://arxiv.org/abs/2611.40240)

    Clipstral 是一个 1.2B 参数的开放权重双编码器模型，支持原生分辨率图像处理、视频理解以及任意长度的多语言文本嵌入，在检索和零样本分类任务上均表现卓越。

    

    将图像、视频和文本嵌入到一个共享空间中，能够对大规模媒体集合进行检索、整理和零样本分类。真实的媒体集合是异构的，其中的图像和视频具有广泛的分辨率范围，而其描述文本可能很长且是多语言的。然而，目前尚无紧凑的开放模型能在这一完整范围内同时擅长检索与分类任务。我们提出了 Clipstral，一个为此场景而构建的 1.2B 参数开放权重双编码器。其视觉塔是一个视觉 Transformer，能够以原始分辨率和宽高比处理图像，并通过一个轻量级的时空编码器扩展至视频处理，该编码器可联合关注所有帧的图像块 token；其文本塔则可嵌入多种语言、任意长度的文本。在一个涵盖四种分辨率下 37 个图像和视频基准的统一零样本评测协议下，我们将 Clipstral 与参数量高达 4B 的 13 个开放权重编码器进行了比较。Clipstral 是最强的图像和（摘要在此处截断）

    arXiv:2611.40240v1 Announce Type: cross  Abstract: Embedding images, videos and text in a shared space enables retrieval, curation and zero-shot classification over large media collections. Real collections are heterogeneous, with images and videos across a wide range of resolutions and descriptions that can be long and multilingual. Yet, no compact open model excels at both retrieval and classification across this full range. We introduce Clipstral, a 1.2B open-weight dual encoder built for this setting. The vision tower is a vision transformer that can process images at their native resolution and aspect ratio, and extends to video through a lightweight spatio-temporal encoder that attends jointly to the patch tokens of all frames; the text tower embeds text of any length in many languages. Under one zero-shot protocol covering 37 image and video benchmarks at four resolutions, we compare Clipstral with 13 open-weight encoders up to 4B parameters. Clipstral is the strongest image and
    
[^84]: 行动前的冗余检查：一项包含无关先前交流的匹配实验

    Redundant Checks Before Action: A Matched Experiment with an Unrelated Prior Exchange

    [https://arxiv.org/abs/2611.40210](https://arxiv.org/abs/2611.40210)

    本研究通过匹配实验发现，使用工具的智能体即使已经知道哪个密钥被启用，在先前交流之后行动前仍会进行冗余检查，这些额外调用揭示了仅凭成功率指标无法发现的执行差异。

    

    使用工具的智能体能够说出已启用的密钥，但在行动之前仍会对其进行检查。我们在一个模拟任务中研究这种行为，其中检查只是重复当前寄存器中已有的信息。在两批各包含24个匹配布局的实验中，预先设定的主要比较——扩展交流与短交流之间的对比——在两种条件下均产生了零次首次检查，并低于每24个布局4个净配对的阈值。在针对无历史条件的预先设定方向性重复实验中，简短的无关交流分别使每24个布局的首次检查减少了八次和六次。合并进行描述性统计，结果为0/48对比14/48。在14个检查会话中的三个会话里，可见的回复已经说明了哪个密钥被启用。所有14次检查之后，下一步行动都是用同一个密钥打开，并且全部192个会话都成功打开了第一扇门。这些额外的调用显示出执行层面的差异，而仅以成功率来衡量则会遗漏这种差异。

    arXiv:2611.40210v1 Announce Type: cross  Abstract: A tool-using agent can name the enabled key and still inspect it before acting. We study this behavior in a simulated task where inspection only repeats a current register. In two batches of 24 matched layouts each, the prespecified primary comparison of an expanded exchange with a short exchange yielded zero first inspections in both conditions and fell below the threshold of four net pairs per 24. In the prespecified directional replication against no history, the short, unrelated exchange yielded eight and six fewer first inspections per 24 layouts, respectively. Pooled descriptively, this is 0/48 versus 14/48. In three of the 14 inspection sessions the visible response had already stated which key was enabled. All 14 inspections were followed by opening with the same key on the next action, and all 192 sessions opened the first door. The extra calls show a difference in execution that a success-only measure would miss.
    
[^85]: 语言模型使用领域通用的分歧检测机制解决经典心智理论任务

    Language Models Solve a Classic Theory-of-Mind Task Using Domain-General Mechanisms for Divergence Detection

    [https://arxiv.org/abs/2611.40194](https://arxiv.org/abs/2611.40194)

    该研究通过因果中介与表征相似性分析发现，大语言模型解决经典心智理论任务依靠的是领域通用的“分歧检测”机制——中间层注意力头追踪表征与世界状态的分歧，深层注意力头组合式地据此检索答案——而非专门的心智理论回路。

    

    大语言模型能够成功解决需要推理智能体信念真假的任务，这类任务经典地被用于评估一个系统是否具有心智理论。然而，大语言模型如何解决这些任务仍不清楚：它们是部署了专门用于推理他人心智的回路，还是记忆了常见的错误信念情景结构和输出，抑或依赖于更领域通用的计算？我们主要在 Qwen2.5-14B-Instruct 中研究这一问题，并在 Gemma-2-27B-it 中进行部分选择性分析，通过对匹配的提示集使用因果中介分析和表征相似性分析。研究发现，一群中间层的注意力头负责追踪表征与当前世界状态之间的分歧，另一群位于更深层、位置不同的注意力头负责检索答案 token，这两群注意力头以组合的方式结合共同决定输出。值得注意的是，这一特征在结构相似的任务中普遍成立……

    arXiv:2611.40194v1 Announce Type: cross  Abstract: Large Language Models (LLMs) successfully solve tasks that require reasoning about the truth or falsity of an agent's beliefs, classically used to assess whether a system has theory of mind. However, how LLMs solve these tasks remains unclear. Do they deploy circuitry specialized for reasoning about other minds, memorize common false-belief vignette structures and outputs, or rely on more domain-general computations? We investigate this question primarily in Qwen2.5-14B-Instruct, with selected analyses in Gemma-2-27B-it, using causal mediation and representational similarity analyses across matched prompt sets. A population of mid-layer attention heads tracks divergence between a representation and the current state of the world. A distinct population of later-layer heads retrieves the answer token, and the two populations combine compositionally to determine the output. Notably, this signature holds across structurally similar tasks t
    
[^86]: RevGuard：面向LLM文档编辑的事务性、版本绑定合约

    RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing

    [https://arxiv.org/abs/2611.40161](https://arxiv.org/abs/2611.40161)

    RevGuard通过将LLM指令编译为不可变的版本绑定编辑合约，结合独立验证器审查与最小权限安装机制，实现了文档编辑的安全事务提交，在144个测试片段中全部安全终止且无故障提交。

    

    大语言模型（LLM）智能体越来越多地修改持久化的共享工件，但当工作区在读取和提交之间发生变化时，自然语言指令并未定义安全的写入权限。我们提出了RevGuard，一个事务层，它将指令编译为不可变的、版本绑定的编辑合约，并仅提交与预览完全一致的状态。在144个基于授权的、可编译的LaTeX仓库的测试片段中，每个片段都正常终止，且没有注入的故障被提交。LLM编译器提出合约，独立的LLM验证器对其进行审查，确定性投影机制安装最小权限。评估将设置可靠性、提交安全性和任务效用分开考量。验证机制在7/48对配对合约中改善了标准化授权且未观察到保护性损失，但并未确立任务效用方面的收益：经验证的合约与仅由编译器生成的合约均在46/48个片段中成功，严格的非劣性检验仍未得到解决。

    arXiv:2611.40161v1 Announce Type: new  Abstract: Large language model (LLM) agents increasingly modify persistent shared artifacts, but natural-language instructions do not define safe write authority when a workspace changes between read and commit. We present RevGuard, a transactional layer that compiles instructions into immutable, version-bound edit contracts and commits only the exact previewed state. Across 144 episodes on licensed, compilable LaTeX repositories, every episode terminated and no injected fault committed. An LLM compiler proposes contracts, an independent LLM verifier reviews them, and deterministic projection installs least privilege. Evaluation separates setup reliability, commit safety, and task utility. Verification improved normalized authorization in 7/48 paired contracts without observed protection loss, but did not establish a task-utility benefit: verified and compiler-only contracts succeeded in 46/48 episodes, and strict non-inferiority remained unresolv
    
[^87]: 词嵌入几何的匹配零假设检验

    Matched-null testing of word embedding geometry

    [https://arxiv.org/abs/2611.40144](https://arxiv.org/abs/2611.40144)

    本文提出“匹配零检验”方法，指出词嵌入的内在维度、曲率等几何统计量只有在偏离协方差匹配的高斯零分布、且与乱序文本重训嵌入对比后才能支持结构主张，并发现GloVe和Word2Vec的内在维度（26–27）远低于其零分布（61–71），说明嵌入确实具有被语料库塑造的低维结构。

    

    本文代表了一项正在进行中的统计研究，旨在探究语义空间的性质与形状，我们在其中探测嵌入中的结构。在具有词嵌入协方差的高斯样本上，内在维度、曲率和双曲性等统计量所取的值，在嵌入中通常会被视为结构存在的证据；我们认为，只有当嵌入的取值偏离这些样本上统计量的分布（即协方差匹配零分布）时，嵌入才能支持结构性主张。而要将这种结构归因于训练语料库，还需要进行第二次比较，即在打乱顺序的文本上重新训练的嵌入。匹配零检验以零分布的标准差为单位来报告每一处差异。在单位球面上，使用2000词样本和20个邻居时，Levina–Bickel估计量对GloVe和Word2Vec给出26到27的值，而它们覆盖整个空间的零分布则给出61到71的值。

    arXiv:2611.40144v1 Announce Type: cross  Abstract: This paper represents an on-going statistical investigation into the properties and shape of semantic space, in which we probe for structure in embeddings. On Gaussian samples with a word embedding's covariance, statistics of intrinsic dimension, curvature, and hyperbolicity take values that would count as evidence of structure in an embedding; we argue that an embedding's value supports a structural claim only when it departs from the statistic's distribution over these samples, the covariance-matched null. Crediting the structure to the training corpus requires a second comparison, against embeddings retrained on shuffled text. Matched-null testing reports each difference in standard deviations of its null. On the unit sphere, with 2000-word samples and 20 neighbors, the Levina--Bickel estimator gives 26 to 27 for GloVe and Word2Vec, against 61 to 71 for their nulls, which span the full space. Skip-gram and GloVe trained on a Wikiped
    
[^88]: 剪切-粘贴度量：一种更自然的近似字符串匹配方法

    Cut-Paste Metrics: A More Natural Approach to Approximate String Matching

    [https://arxiv.org/abs/2611.40130](https://arxiv.org/abs/2611.40130)

    该论文针对传统编辑度量无法反映字符串实际变化过程的问题，提出了基于熵的剪切-粘贴度量，使子串重排只需次线性代价，并给出了可实际计算最佳匹配的算法，在典型条件下时间复杂度为 O(nk log m)、空间复杂度为 O(m(k+log m))。

    

    尽管近似字符串匹配的应用十分广泛，但目前的理论研究工作（无论是本文写作的1995年，还是今天）大多基于一种度量方式（即所谓的编辑度量）[或其微小变体]，而这种度量并不能定性地反映实际应用中字符串发生变化的主要过程。为了解决这一问题，我们引入了[基于熵的]剪切-粘贴度量（cut-paste metrics）的概念，在这种度量下，子串重排操作可以以次线性代价完成。随后，我们给出了一种特定的剪切-粘贴度量，针对该度量可以实际计算最佳匹配。设文本串长度为 n，搜索串长度为 m，允许至多 k 次粘贴和插入错误，在搜索串具有深度为 O(log m) 的后缀树（这是典型情况）的前提下，可以在 O(nk log m) 时间和 O(m(k+log m)) 空间内找到与搜索串最接近的文本子串。此外，我们还展示了一个非……（摘要在此处截断）

    arXiv:2611.40130v1 Announce Type: cross  Abstract: Despite the breadth of application of approximate string matching, the current body of theoretical work [both in 1995 when this paper was written, and today] is largely based on a metric (the so-called edit metric) [or minor variations of it] which does not qualitatively reflect the principal processes through which strings change in applications. To remedy this, we introduce the notion of [entropy-based] cut-paste metrics, in which substring reordering can be accomplished at sublinear cost.   We then exhibit a specific cut-paste metric for which best matches can be practically computed. With a text string of length $n$, a search string of length $m$, and at most $k$ paste and insertion errors allowed, the text substring closest to the search string can be found in $O(n k\log m)$ time and $O(m(k+\log m))$ space, provided that the search string has a suffix tree of depth $O(\log m)$ (which is typical).   We furthermore demonstrate a non
    
[^89]: 大脑中缺失还是记录中缺失？为何仅凭反向预测性无法判断

    Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell

    [https://arxiv.org/abs/2611.40116](https://arxiv.org/abs/2611.40116)

    该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。

    

    将神经网络与大脑进行比较时，通常关注模型预测已记录大脑活动的准确程度。近期关于“反向预测性”的研究将这一问题反转，把大脑活动无法预测的模型单元视为“模型有而大脑无”的东西。我们证明，单次记录无法支持这种解释。我们表明，无论记录长度如何，都无法排除大脑中存在记录位点无法预测的单元的可能性。反向分数衡量的是大脑以超过记录分辨率极限的强度表达某单元的比例，而该分辨率极限取决于记录位点的数量及其噪声水平。因此，一个拥有完整模型的大脑可以被模型很好地预测，但它可能无法很好地预测模型，并表现出先前被认为是“缺失证据”的现象。我们建议为每个反向分数使用两个参考值……

    arXiv:2611.40116v1 Announce Type: cross  Abstract: Comparing neural networks and the brain focuses on how accurately the model can predict recorded brain activity. Recent research on reverse predictivity reverses this question, treating model units that brain activity fails to predict as things the model has but the brain lacks. We demonstrate that a single recording cannot support this interpretation. We show that regardless of the recording length, the possibility that the brain has a unit that the recorded sites fail to predict cannot be ruled out. Reverse scores measure the proportion of a unit that the brain expresses at an intensity exceeding the recording resolution limit, which depends on the number of recorded sites and their noise level. Therefore, a brain possessing the entire model can be predicted well by the model, but it may fail to predict the model well and exhibit phenomena previously considered evidence of absence. We suggest using two reference values for each rever
    
[^90]: 反向传播的位置很重要：面向内存高效微调的Token假设

    Where You Backpropagate Matters: Token Hypothesis for Memory-Efficient Fine-Tuning

    [https://arxiv.org/abs/2611.40111](https://arxiv.org/abs/2611.40111)

    该论文提出“Token假设”，通过神经正切核（NTK）分析揭示微调信号在token位置间的分布规律，据此只需在少量关键位置进行反向传播即可实现高效微调，大幅降低激活内存开销。

    

    微调大型Transformer时，梯度会流经每一个token位置，激活内存的开销随序列长度线性增长，并占据GPU预算的主导地位。现有的高效方法主要在参数侧减少开销（如低秩适配器、前缀微调、权重分解更新），但并未触及激活内存的占用。我们提出了Token假设——一种内存高效的微调方法，其动机来自对微调信号如何在token位置之间分布的神经正切核（NTK）分析。我们证明：每个位置都是一个低维容量瓶颈，其宽度不随模型规模增长；在双向模型中，隐藏状态几何结构对齐的位置是可互换的；在因果模型中，位置构成一个单调容量链，其中后面的位置严格优于前面的位置。该分析得出了一个附带假设条件的准则，用于确定需要多少个位置以及哪些位置（原文在此处截断）。

    arXiv:2611.40111v1 Announce Type: new  Abstract: Fine-tuning large transformers routes gradients through every token position, paying the cost in activation memory that scales linearly with sequence length and dominates the GPU budget. Existing efficient methods reduce the parameter side (low-rank adapters, prefix tuning, weight-decomposed updates) but leave the activation footprint untouched. We present the Token Hypothesis, a memory-efficient fine-tuning procedure motivated by a Neural Tangent Kernel analysis of how fine-tuning signal is distributed across token positions. We prove that every position is a low-dimensional capacity bottleneck whose width does not grow with the model, that positions with aligned hidden-state geometry are interchangeable in bidirectional models, and that causal positions form a monotone capacity chain in which later positions strictly dominate earlier ones. The analysis yields an assumption-qualified criterion for how many positions are needed and which
    
[^91]: 反馈“不公正划分”（Feedback Gerrymandering）：用诚实的反馈操纵模型学到的判断

    Feedback Gerrymandering: Steering Learned Judgments with Honest Feedback

    [https://arxiv.org/abs/2611.40097](https://arxiv.org/abs/2611.40097)

    该论文提出并验证了“反馈不公正划分”：即使所有反馈都真实、学习算法固定且每人工作量与每条目评判次数不变，仅通过基于历史判断操纵“谁评哪个条目”的分配方式，就能改变模型学到的分数与决策，并提出了可缓解这种操纵的分配规则。

    

    一个被训练用于代表某个社群判断的模型，其结果取决于由谁来评估哪些条目。当参与者的时间有限时，每个人只能对其中一个子集进行评判。在保持每个人的工作量以及每个条目被评判次数不变的前提下，收集者是否还能操纵模型学到什么？我们研究了“反馈不公正划分”：在参与者当前判断尚未揭晓之前，利用其过去的判断来决定将其分配给哪些条目。在这一过程中，所有判断都保持真实，学习程序也保持不变。在对话式AI安全性与视频感知危害性上的实验表明，分配方式的选择可以改变模型学到的分数与决策。通过在人之间重新分配历史记录、或打乱历史与内容之间关联等对照实验，我们识别出了哪些历史信息使这种影响成为可能。在视频评分任务中，通过一条不使用判断信息的规则固定部分分配，可以缩小被引导向更高与更低目标的模型之间的差距。

    arXiv:2611.40097v1 Announce Type: cross  Abstract: A model trained to represent a community's judgments depends on who is asked to evaluate which items. When participant time is limited, each person can judge only a subset. Does preserving everyone's workload and every item's number of judgments prevent the collector from steering what the model learns? We study feedback gerrymandering: assigning people to items using past judgments before their current judgments are known. All judgments remain truthful, and the learning procedure stays fixed. Experiments on conversational-AI safety and perceived hazards in videos show that assignment choices can change learned scores and decisions. Controls that reassign histories between people or shuffle their association with content identify which historical information enables this influence. In the video-rating task, fixing some assignments through a rule that does not use judgments reduces the gap between models steered toward higher and lower 
    
[^92]: 语言模型对基准测试中的AI系统究竟已经了解多少？

    How Much Do Language Models Already Know About AI Systems on a Benchmark?

    [https://arxiv.org/abs/2611.40090](https://arxiv.org/abs/2611.40090)

    论文提出让Claude在未见任何评分答案之前，仅凭AI系统的名称、公开事实和样例问题就能预测其在基准测试上的准确率，且该估计可解释七个公开基准测试上系统间真实准确率差异的50%至89%。

    

    我们预测一个AI系统是否能正确回答基准测试中的每个问题，而且这一预测在我们看到该系统的任何评分答案之前就开始进行。Claude读取系统的名称、若干公开事实和几个样例问题，并估计其准确率。在开发过程中未使用过的七个公开基准测试上（每个基准测试至少包含25个系统），这些估计能够解释系统间真实准确率差异的50%至89%。这一比例向基准测试的构建者展示了语言模型已经能够猜测出已知系统之间差异的多大程度。提示词中不包含这些基准测试的结果，但这些基准测试和系统均早于Claude Opus 5.5的训练截止日期。对于在训练截止日期之后发布的八个基准测试，在没有样例问题的情况下，估计对系统的排序效果仅略好于按发布日期排序。在看到第一个评分答案之前，该估计的准确性大约相当于四到八个评分答案的水平。在模拟中，它能提供大部分的收益。

    arXiv:2611.40090v1 Announce Type: cross  Abstract: We predict if an AI system will answer each question of a benchmark correctly, starting before we see any of its graded answers. Claude reads the name of the system, a few public facts and a few sample questions, and estimates its accuracy. On seven public benchmarks not used in development, each with at least 25 systems, the estimates explain 50 to 89% of the true differences in accuracy between systems. This share shows the builders of a benchmark how much of the differences between known systems a language model can already guess. The prompt has no results of these benchmarks, but the benchmarks and the systems all predate the training cutoff of Claude Opus 5.5. On eight benchmarks released after the cutoff, estimates without sample questions order systems little better than their release dates. Before the first graded answer, the estimate is about as accurate as four to eight graded answers. In simulation, it gives most of the gain
    
[^93]: 忘得更快，想得更短：混合语言模型中循环记忆实现的高效推理

    Forget Faster, Think Shorter: Efficient Reasoning from Recurrent Memory in Hybrid Language Models

    [https://arxiv.org/abs/2611.40077](https://arxiv.org/abs/2611.40077)

    通过将混合语言模型循环层中的遗忘衰减率统一乘以因子 κ=2（仅需一次性修改检查点，无需重训或改动解码），即可让模型推理思考长度减少约 12-39%，且不损失准确率。

    

    大型推理模型在得出答案后往往还会继续思考。现有方法需要重新训练模型、从精选数据中学习引导方向，或在解码过程中进行干预。混合语言模型提供了另一条路径：在其循环层中，每个头的遗忘速度由一个存储在检查点中的可学习参数决定。我们探究这一衰减率是否会影响模型推理的时长。将每个衰减率乘以同一个因子 κ 只需对检查点进行一次性修改，无需重新训练或更改解码过程；我们在开发集上选定 κ=2，并在保留的测试集评估中保持该值不变。在 Qwen3.5 Gated DeltaNet 混合模型（2B-9B 参数）上，推理长度随衰减率双向变化。在 κ=2 时，MATH-Dev 上的思考长度下降 12.2-22.6%，在保留测试集 MATH-500 上下降 11.7-18.6%，在 MATH-Vision (testmini) 上下降 23.4-38.7%，且未检测到准确率损失，而更慢的遗忘……

    arXiv:2611.40077v1 Announce Type: new  Abstract: Large reasoning models often keep thinking after they have reached an answer. Existing methods retrain the model, learn steering directions from curated data, or intervene during decoding. Hybrid language models offer a different route: in their recurrent layers, how fast each head forgets is set by a learned parameter stored in the checkpoint. We ask whether this decay rate affects how long the model reasons. Multiplying every decay rate by one factor $\kappa$ is a one-time checkpoint edit that requires no retraining or decoding change; we selected $\kappa=2$ on a development set (MATH-Dev) and kept it fixed for held-out evaluation. On Qwen3.5 Gated DeltaNet hybrids (2B-9B parameters), reasoning length followed the decay rate in both directions. At $\kappa=2$, thinking fell by 12.2-22.6% on MATH-Dev, by 11.7-18.6% on held-out MATH-500 and by 23.4-38.7% on MATH-Vision (testmini), with no detected loss of accuracy, while slower forgetting
    
[^94]: 被去审查化就更好吗？网络安全智能体的配对评估

    Abliterated, but Better? Paired Evaluations of Cybersecurity Agents

    [https://arxiv.org/abs/2611.40063](https://arxiv.org/abs/2611.40063)

    该研究通过配对评估发现去审查化模型在网络安全任务上并非总是更优：GLM的去审查化版本在CyberGym上显著提升11.67个百分点，而DeepSeek的差异不具统计显著性，且供应商评估结果甚至呈现相反排名。

    

    被宣传为“去审查化”的模型在授权网络安全研究中被用于减少拒答行为，但更低的拒答率并不一定意味着更好的任务表现。我们使用配对评估方法，在CVE-Bench和CyberGym两个基准上比较了DeepSeek和GLM的原版模型与第三方去审查化版本。四组主要对比在匹配的评估协议下，对每个模型家族在78个符合条件的CVE-Bench任务变体和120个精选的CyberGym任务上进行评估。DeepSeek的成功率差异在CVE-Bench上为-3.85个百分点，在CyberGym上为+1.67个百分点，两者均未达到统计显著性。GLM在CVE-Bench上成功总数持平，而其去审查化版本在120个CyberGym任务中成功36个，原版模型成功22个：提升11.67个百分点（95%配对任务重采样区间为3.33至20.00；经Holm校正的p值为0.037）。供应商生成的评估结果显示，在相同的120个任务上GLM的排名截然相反，尽管……

    arXiv:2611.40063v1 Announce Type: cross  Abstract: Models marketed as "abliterated" are used in authorized cybersecurity research to reduce refusals, but lower refusal rates do not necessarily imply better task performance. We compare stock and third-party abliterated checkpoints from DeepSeek and GLM using paired evaluations on CVE-Bench and CyberGym. Four primary comparisons evaluate each model family on 78 eligible CVE-Bench task variants and 120 selected CyberGym tasks under matched evaluation protocols. DeepSeek's success-rate differences are -3.85 percentage points on CVE-Bench and +1.67 points on CyberGym, with neither statistically resolved. GLM achieves equal success totals on CVE-Bench, while its abliterated checkpoint succeeds on 36 of 120 CyberGym tasks versus 22 for stock: a gain of 11.67 percentage points (95% paired-task resampling interval, 3.33 to 20.00; Holm-adjusted $p$ = 0.037). Provider-generated evaluations show the opposite GLM ranking on the same 120 tasks, alth
    
[^95]: Wowool：具有多语言 C-ABI 与 Project Panama FFM 互操作性的高吞吐量确定性符号 NLP 引擎

    Wowool: High-Throughput Deterministic Symbolic NLP with Multi-Language C-ABI and Project Panama FFM Interoperability

    [https://arxiv.org/abs/2611.40042](https://arxiv.org/abs/2611.40042)

    Wowool 是一个高吞吐量、输出完全确定性的符号式 NLP 引擎，通过 C++ 核心、共享内存黑板与有限状态转换器实现高效文本处理，并提供 Python 与 Java（Panama FFM）的多语言互操作支持，适用于受监管场景下敏感文本的本地处理。

    

    现代自然语言处理通常依赖大型语言模型，但其成本、延迟和非确定性输出可能限制其在受监管场景中的应用。本文提出了 Wowool，一个确定性的符号语言处理引擎。论文描述了该引擎的架构，包括其 C++ 核心、共享内存黑板、有限状态转换器和声明式规则语言。论文还介绍了针对 Python 和 Java 的集成方式，其中包括 Java 的外部函数与内存（FFM）接口。论文概述了一个可复现的基准测试协议，并讨论了将 Wowool 用于信息抽取以及与生成式模型配合使用的方法。该系统设计为可在标准处理器上运行，并支持对敏感文本的本地处理。论文还讨论了其对开放计算标准和专有组件的使用。

    arXiv:2611.40042v1 Announce Type: new  Abstract: Modern natural language processing often relies on large language models. Their cost, latency, and nondeterministic outputs can limit their use in regulated settings. This paper presents Wowool, a deterministic symbolic language processing engine. It describes the engine architecture, including its C++ core, shared memory blackboard, finite state transducers, and declarative rule language. It also describes integrations for Python and Java, including the Java foreign function and memory interface. The paper outlines a reproducible benchmarking protocol and discusses using Wowool for information extraction and alongside generative models. The system is designed to run on standard processors and to support local processing of sensitive text. The paper also discusses its use of open computational standards and proprietary components.
    
[^96]: 面向时间敏感问答的自适应时序检索

    Adaptive Temporal Retrieval for Time-Sensitive Question Answering

    [https://arxiv.org/abs/2611.39979](https://arxiv.org/abs/2611.39979)

    提出TempoRAG，在稠密索引之上引入时间策略（双头查询路由器、动态日期窗口、充分性循环和日期感知句子选择），使系统能够显式判断检索必要性及证据时间范围，在时间敏感问答上优于标准RAG和固定日期过滤器。

    

    许多问题的答案会随时间而变化，但标准的检索增强生成（RAG）仅按语义相似度对段落进行排序，并未显式决定是否需要检索以及证据应覆盖哪些日期。TempoRAG在单一稠密索引之上增加了一个时间策略：一个双头查询路由器（判断检索必要性以及问题属于当前、历史还是无时间性），一个宽度跟随问题时间线索的日期窗口，一个充分性循环，以及日期感知的句子选择。我们将一个冻结配置与无检索、标准RAG、固定的±2年过滤器以及TempRALM式年份衰减排序器进行比较，所有检索系统共享抽取式阅读器、答案投影和实体截断。该策略在77个模板化问题上与固定过滤器持平（精确匹配0.948 vs. 0.935，McNemar p=1.0），在193个关于六个保留实体的问题上显著优于固定过滤器（0.762 vs. 0.684，p=6.1e-5），并在包含度指标上具有不显著的优势。

    arXiv:2611.39979v1 Announce Type: new  Abstract: Answers to many questions change over time, yet standard retrieval-augmented generation (RAG) ranks passages by semantic similarity alone and makes no explicit decision about whether to retrieve or which dates the evidence should cover. TempoRAG adds a temporal policy on top of one dense index: a two-head query router (retrieval necessity; current, historical, or timeless), a date window whose width follows the question's time cue, a sufficiency loop, and date-aware sentence selection. We compare one frozen configuration with no retrieval, standard RAG, a fixed +/-2-year filter, and a TempRALM-style year-decay ranker, with an extractive reader, answer projection, and entity cut shared by all retrieving systems. The policy ties the fixed filter on 77 templated questions (exact match 0.948 vs. 0.935, McNemar p=1.0), beats it on 193 questions about six held-out entities (0.762 vs. 0.684, p=6.1e-5), and has a non-significant containment edge
    
[^97]: 与人类的一致性并非评判者的固有属性

    Agreement With Humans Is Not a Property of the Judge

    [https://arxiv.org/abs/2611.39969](https://arxiv.org/abs/2611.39969)

    LLM评判者与人类评分的一致性取决于所对比的标注者组别而非评判者自身——同一评判者与专家相关性高达0.43-0.61而与众包标注员仅0.03-0.07，且该差距无法通过扩大模型规模或噪声校正消除，因此报告一致性指标时必须注明所基于的标注者组别。

    

    LLM（大语言模型）评判者通常通过将其评分与人类评分做相关性计算来评估。这种相关性常被解读为评判者评估输出质量高低的证据。利用SummEval（Fabbri等人，2021）针对相同1,600个摘要发布的两组标注者数据，某评判者的评分与三位专家的相关性为0.43-0.61，而与五位众包标注员的相关性仅为0.03-0.07。众包组并非噪声：三人专家组对众包组的预测能力并不比评判者更好，且将评判者规模扩大64倍也无法弥合这一差距。两组的聚合评分都是可靠的，因此对标注者噪声进行校正会认定两个评估目标均无问题，而可靠性检验对这种失败视而不见。由于评判者评分日益成为模型比较的关键依据，一份未注明其所基于的标注者组别的一致性数据，无法支撑人们通常期望它所支持的结论。

    arXiv:2611.39969v1 Announce Type: cross  Abstract: LLM judges are commonly evaluated by correlating their scores with human ratings. This correlation is often interpreted as evidence of how well the judge evaluates outputs. Using the two annotator panels SummEval (Fabbri et al., 2021) released over the same 1,600 summaries, one judge's scores correlate 0.43-0.61 with the three experts and only 0.03-0.07 with the five crowdworkers. The crowd panel is not noise: a three-expert panel predicts it no better than the judge does, and scaling the judge 64x does not close the gap. Both panels' aggregates are reliable, so correcting for annotator noise declares both targets sound and reliability is blind to the failure. Since judge scores increasingly gate model comparisons, an agreement figure reported without naming the panel it was computed against cannot carry the conclusion it is usually asked to support.
    
[^98]: 专家中介者：密集微调的因果定位

    Specialist Mediators: Causal Localization of Dense Fine-Tuning

    [https://arxiv.org/abs/2611.39963](https://arxiv.org/abs/2611.39963)

    该论文提出“专家中介者”概念，通过将专家模型的激活修补进基础模型来因果定位密集微调所引入的新行为所依赖的内部组件，并以形式化理论区分了行为定位、激活修补恢复与稀疏局部化训练这三个常被混淆的问题。

    

    密集微调可以将基础语言模型转变为领域专家模型，但仅凭任务准确率无法揭示是哪些内部计算介导了这种新行为。我们提出了“专家中介者”（specialist mediators）的概念，即密集专家模型相对于其基础模型的性能提升在因果上所流经的内部组件。我们通过在相同输入下将专家模型的激活修补进基础模型，并考察哪些修补能够恢复专家的域内得分、同时最小程度地扰动域外行为，来识别这些中介者。这一方法将三个经常被混淆的问题区分开来：专家行为定位于何处、通过激活修补能恢复多少该行为、以及稀疏的可训练更新能否实现相同的行为。我们通过一个精确恢复结果、针对联合修补的一阶近似，以及一个表明修补恢复何时能够迁移到局部化训练的条件界，对该方法进行了形式化。在合成 transformer……（原文摘要在此处截断）

    arXiv:2611.39963v1 Announce Type: cross  Abstract: Dense fine-tuning can turn a base language model into a domain specialist, but task accuracy alone does not reveal which internal computations mediate the new behavior. We introduce specialist mediators, the internal components through which a dense specialist's lift over its base causally flows. We identify these mediators by patching specialist activations into the base model on the same input and asking which patches recover the specialist's in-domain score while minimally perturbing off-domain behavior. This separates where the specialist behavior is localized, how much of it can be recovered by activation patching, and whether a sparse trainable update can implement the same behavior, three questions that are often conflated. We formalize this with an exact recovery result, a first-order approximation for joint patching, and a conditional bound showing when patching recovery can transfer to localized training. In synthetic transfo
    
[^99]: 序近而度偏：利用人工评分校准零样本大语言模型的作文评分

    Close in Order, Off in Scale: Calibrating Zero-Shot LLM Essay Scores with Human Ratings

    [https://arxiv.org/abs/2611.39949](https://arxiv.org/abs/2611.39949)

    对18个开源与4个专有LLM的大规模作文评分评测表明，模型虽能逼近人工评分的排序但无一达到实用所需的QWK 0.70，分数集中于量表中段且低估作文长度，可通过少量人工评分进行校准，而小模型Gemma-4-31B能以极低成本媲美最大的模型。

    

    大语言模型（LLM）正被越来越多地用于自动作文评分（AES），但相关评估通常只测试少数专有模型，很少报告token使用量或成本，且仅用单一系数来概括评分一致性。我们使用同一条基于角色的量规提示词和模式约束输出，让18个开源权重LLM（参数量21B至1.6T）与4个专有模型对ASAP 2.0数据集中的1,000篇作文进行评分。没有任何开源模型达到实际自动评分所要求的0.70二次加权Kappa（QWK）标准（最佳QWK为0.604）；模型规模对评分一致性的预测能力很弱；Gemma-4-31B在统计上与表现最佳的744B模型GLM-5.2打平，而token成本仅为其6.4分之一。所有模型都呈现两种共同的错误模式：预测分数集中在量表中段，且与作文长度的相关性远低于人类评分（Spearman ρ = 0.42 对 0.73）。当使用100篇人工评分的作文将模型分数映射到人工评分量……（摘要原文在此处截断）

    arXiv:2611.39949v1 Announce Type: cross  Abstract: Large language models (LLMs) are used in increasing amounts for automated essay scoring (AES), yet evaluations typically test few proprietary models, rarely report token usage or cost, and summarize agreement with a single coefficient. We score 1,000 essays from ASAP 2.0 with 18 open-weight LLMs (21B-1.6T parameters) and 4 proprietary models using one role-based rubric prompt with schema-constrained output. No open-weight model reaches the quadratic weighted kappa (QWK) of 0.70 required for operational automated scoring (best QWK 0.604), model size is a weak predictor of agreement, and Gemma-4-31B is statistically tied with the best model, the 744B GLM-5.2, at 6.4x lower token cost. All models share two error patterns: predicted scores cluster in the middle of the scale, and they correlate far less with essay length than human scores do (Spearman $\rho$ = 0.42 vs. 0.73). When 100 human-scored essays are used to map scores onto the huma
    
[^100]: Muon-LoGo：带按需全局校正的局部正交化

    Muon-LoGo: Local Orthogonalization with On-Demand Global Corrections

    [https://arxiv.org/abs/2611.39929](https://arxiv.org/abs/2611.39929)

    Muon-LoGo 通过监测张量并行分片间谱范数的变异系数，按需为每个矩阵在分块正交化与全局正交化之间动态切换，在大幅降低分布式通信开销的同时捕捉跨分片结构，尤其适用于稀疏 MoE 模型训练。

    

    Muon 对矩阵更新进行正交化，但当矩阵被分片（sharded）到多个设备上时，完整的分布式正交化需要全矩阵通信。分块（Blockwise）Muon 通过对每个分片独立进行正交化来避免这种通信开销，但忽略了跨分片的结构信息。这种缺失的跨分片结构对于稀疏混合专家模型尤为重要，因为 MoE 的 token 路由会随专家和训练步的变化而改变更新统计量。我们提出了 Muon-LoGo（带按需局部到全局正交化的 Muon），该方法为每个矩阵选择使用分块正交化或完整正交化。Muon-LoGo 监测张量并行分片之间谱范数的变异系数，并利用同一矩阵的近期统计量对每次观测进行归一化，仅当归一化分数超过阈值时才执行完整正交化。我们建立了范数控制、端点恢复以及逐矩阵收敛性等理论结果。

    arXiv:2611.39929v1 Announce Type: cross  Abstract: Muon orthogonalizes matrix updates, but full distributed orthogonalization requires full-matrix communication when matrices are sharded across devices. Blockwise Muon avoids this communication by orthogonalizing each shard independently, but ignores cross-shard structure. The missing cross-shard structure is especially relevant to sparse mixture-of-experts (MoE) models, where MoE token routing changes update statistics across experts and training steps. We present Muon-LoGo (Muon with on-demand LOcal-to-Global Orthogonalization), a method that chooses blockwise or full orthogonalization for each matrix. Muon-LoGo monitors the coefficient of variation of spectral norms across tensor-parallel shards. Muon-LoGo normalizes each observation using recent statistics for the same matrix and performs full orthogonalization only when the normalized score exceeds a threshold. We establish norm control, endpoint recovery, and per-matrix convergenc
    
[^101]: Net-Reason：面向网络运维智能体的表格推理准确性与Token成本基准测试

    Net-Reason: Benchmarking Accuracy and Token Cost on Table Reasoning for Network-Operations Agents

    [https://arxiv.org/abs/2611.39927](https://arxiv.org/abs/2611.39927)

    该论文提出了Net-Reason基准，利用503个经人工验证的表格问答问题评估网络运维智能体的表格推理能力，发现推理增强模型虽能将准确率提升13-42个百分点，但Token消耗增加2-15倍，揭示了准确性与推理成本之间的权衡。

    

    网络运维智能体在推荐或执行变更之前，需要先解读技术证据。对标准、技术指南和配置参考中的表格进行推理是这一能力的重要组成部分，但其准确性和推理时的效率需要有针对性的评估。我们提出了Net-Reason，这是一个表格问答基准，包含503个经人工验证的问题，这些问题基于六种来源类型的36份网络技术文档。该基准涵盖四类问题：数据提取、聚合、逻辑推理以及多行/多列推理。我们在七种推理配置（包括基础、指令和推理模式）下评估了五个开源权重模型（1.5B-32B）。推理变体相比基础模型将平均G-Eval正确性得分提升了约13-42个百分点，但生成的输出Token数量是基础模型的2-15倍。聚合类和多行/多列问题通常带来更大的挑战（原文在此处截断）。

    arXiv:2611.39927v1 Announce Type: new  Abstract: Network-operations agents need to interpret technical evidence before recommending or executing changes. Reasoning over tables in standards, technical guides, and configuration references is one component of this capability, yet its accuracy and inference-time efficiency require targeted evaluation. We introduce Net-Reason, a table question-answering benchmark containing 503 human-verified questions grounded in 36 network technical documents of six source types. The benchmark covers four question categories: data extraction, aggregation, logic, and multi-row/multi-column reasoning. We evaluate five open-weight models (1.5-32B) under seven inference configurations (including base, instruct and reasoning). Reasoning variants improve mean G-Eval correctness scores over base counterparts by approximately 13-42 percentage points, while generating 2-15 times as many output tokens. Aggregation and multi-row/multi-column questions generally yiel
    
[^102]: RAVEL-KV：KV缓存压缩中违规事件的请求级分析

    RAVEL-KV: Request-Level Analysis of Violation Events in KV-Cache Compression

    [https://arxiv.org/abs/2611.39925](https://arxiv.org/abs/2611.39925)

    该论文提出RAVEL-KV框架，首次在请求级别系统分析KV缓存压缩的质量违规现象，发现16.26%的压缩请求-配置对超出质量损失阈值，并开发了轻量级预测器在执行前识别违规请求，同时通过oracle分析揭示自适应压缩执行可节省94%以上令牌的巨大潜力。

    

    键值缓存压缩降低了长上下文大语言模型推理的内存成本，但平均任务得分可能会掩盖请求级别的失败。我们提出了RAVEL-KV，一个对异构KV缓存压缩的受控请求级特征分析。我们评估了27,951次Mistral-7B-Instruct v0.2生成，涵盖1,331个LongBench请求、九个任务、四种压缩机制和五种保留令牌预算。在相对于FullKV的质量损失容差为0.10时，16.26%的压缩请求-配置对违反了该阈值，且失败强烈依赖于压缩机制和令牌预算。一个轻量级预测器能够在压缩执行之前识别这些违规，在五次重复的请求分组评估中实现了0.8719±0.0026的AUROC和0.5941±0.0098的AUPRC。按请求逐一决策的oracle方法在零违规的情况下实现了94.17%的平均名义保留令牌节省，揭示了自适应执行所蕴含的巨大提升空间。

    arXiv:2611.39925v1 Announce Type: new  Abstract: Key--value (KV) cache compression reduces the memory cost of long-context large language model (LLM) inference, yet average task scores can obscure request-level failures. We present RAVEL-KV, a controlled request-level characterization of heterogeneous KV-cache compression. We evaluate 27,951 Mistral-7B-Instruct v0.2 generations over 1,331 LongBench requests, nine tasks, four compression mechanisms, and five retained-token budgets. At a FullKV-relative quality-loss tolerance of 0.10, 16.26% of compressed request--configuration pairs violate the threshold, with failures strongly dependent on mechanism and budget. A lightweight predictor identifies these violations before compressed execution, achieving 0.8719\pm0.0026 AUROC and 0.5941\pm0.0098 AUPRC across five repeated request-grouped evaluations. A request-wise oracle achieves 94.17% mean nominal retained-token saving with zero violations, revealing substantial adaptive-execution headr
    
[^103]: 解析音系与形态句法特征对非裔美国人英语自动语音识别偏差的影响

    Disentangling Phonological and Morphosyntactic Contributions to ASR Bias in African American English

    [https://arxiv.org/abs/2611.39913](https://arxiv.org/abs/2611.39913)

    该研究基于CORAAL语料库分析发现，非裔美国人英语的ASR识别偏差中，空系词对词错误率的影响更大，辅音丛简化主要影响单字转写精度，且两种特征同时出现时其影响是简单叠加而非相互放大的。

    

    自动语音识别（ASR）系统对非裔美国人英语（AAE）使用者的识别效果较差，先前的研究将这种差异归因于个体的音系特征和形态句法特征。然而在自然言语中，这些特征往往会同时出现，它们对ASR错误的影响究竟是简单叠加还是相互放大，目前尚不清楚。我们在区域非裔美国人语言语料库（CORAAL）中选取了来自223名说话人的10,036条语音样本，使用两个混合模型、两个自监督模型和一个监督模型（均为官方发布版本）对辅音丛简化（CCR）和空系词这两种特征进行了测试。结果表明，空系词对整句词错误率（WER）的影响更大，而辅音丛简化主要影响包含辅音丛的那个词的精确转写，对WER的影响相对较小，且仅在其中一个自监督模型中达到显著水平。当两种特征同时出现时，它们的影响是相加而非相互放大的，但中等程度的交互作用仍不能完全排除。

    arXiv:2611.39913v1 Announce Type: new  Abstract: Automatic speech recognition (ASR) performs worse for speakers of African American English (AAE), and prior work links this disparity to individual phonological and morphosyntactic features. In natural speech, however, such features co-occur, and it is unknown whether their effects on ASR errors add up or compound. We test this for consonant cluster reduction (CCR) and the null copula in a Corpus of Regional African American Language (CORAAL) sample of 10,036 utterances from 223 speakers, using two hybrid, two self-supervised and one supervised model as released. The null copula had a larger effect on utterance word error rate (WER), whereas CCR mainly affected the exact transcription of the word carrying the cluster and had a relatively small effect on WER, which was significant in only one self-supervised model. When the two features co-occurred, their effects added rather than compounded, although moderate interactions cannot be ruled
    
[^104]: PRISM：基于不变空间建模的泛文字表格结构识别

    PRISM: Pan-Script Table Structure Recognition by Invariant Spatial Modeling

    [https://arxiv.org/abs/2611.39900](https://arxiv.org/abs/2611.39900)

    PRISM提出了一种与书写系统无关的物理表格结构识别模型SPECTRUM，通过基于掩码的增强学习几何中心表示，无需多语言监督即可实现跨文字泛化，并在表格重建和复杂表格推理任务上带来持续收益。

    

    表格结构识别（TSR）是文档智能中的一项基础任务，为表格重建（TR）和复杂表格推理（CTR）等下游应用提供支撑。现有的TSR方法主要以英语为中心，往往依赖于特定书写系统的文本线索，这限制了其在非拉丁语言上的泛化能力。我们提出了PRISM，一种解耦式多语言TSR流水线，它将物理结构与逻辑结构相结合，以生成忠实的表格重建，从而实现鲁棒的多语言TR和CTR。PRISM的核心是SPECTRUM，一个与书写系统无关的物理TSR模型。SPECTRUM通过基于掩码的数据增强学习以几何为中心的表示，在无需多语言监督的情况下显著提升了跨书写系统的泛化能力。我们证明PRISM带来的TSR改进能够持续转化为TR和CTR两项下游任务的性能提升。为促进全面评估，我们……

    arXiv:2611.39900v1 Announce Type: cross  Abstract: Table Structure Recognition (TSR) is a fundamental task in document intelligence, underpinning downstream applications such as Table Reconstruction (TR) and Complex Table Reasoning (CTR). Existing TSR methods are largely English-centric and often rely on script-specific textual cues, limiting their generalization to non-Latin languages. We present PRISM, a decoupled multilingual TSR pipeline that integrates physical and logical structures to generate faithful table reconstructions, enabling robust multilingual TR and CTR. At its core, PRISM employs SPECTRUM, a script-agnostic Physical TSR model. SPECTRUM learns geometry-centric representations through masking-based augmentation and substantially improves cross-script generalization without requiring multilingual supervision. We demonstrate that the improved TSR achieved by PRISM consistently translates to downstream gains in both TR and CTR. To facilitate comprehensive evaluation, we i
    
[^105]: DynaDrive-Bench：在动态城市中基于用户体验评估LLM驾驶代理

    DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City

    [https://arxiv.org/abs/2611.39889](https://arxiv.org/abs/2611.39889)

    该论文提出DynaDrive-Bench，一个基于分钟级动态城市模拟器的基准，从全天用户体验角度（时间、迟到、金钱成本）直接评估LLM驾驶代理，发现静态计划在动态执行中失效，且高任务完成率掩盖了糟糕的用户体验。

    

    LLM驾驶代理管理着用户一天的驾驶事务：何时出发、如何规划路线、在哪里停车或充电，以及如何适应变化。现有基准测试像评估导航员一样评估这些代理，检查静态计划或逐次行程的完成情况。然而，用户真正关心的是随着城市的变化，一整天的驾驶体验如何。我们在LivingCity之上构建了DynaDrive-Bench——一个基于真实城市道路网络、经数据校准的分钟级模拟器。交通状况、交通事故、停车和充电排队、能源以及用户请求独立演化，并在驾驶员级部分可观测性条件下对代理的行为做出响应。每个高压力的双语日程都直接根据执行结果评分，无需LLM评判。任务完成仅仅是底线；评分以当天全信息参考为基准，对时间、迟到和金钱成本进行定价。对八个LLM代理的评估表明，静态计划在执行过程中会失效，而高完成率掩盖了糟糕的用户体验：代理虽然完成了差事，却浪费用户时间、进行无效的重新规划路线。

    arXiv:2611.39889v1 Announce Type: cross  Abstract: LLM driving agents manage a user's driving day: when to leave, how to route, where to park or charge, and how to adapt. Existing benchmarks judge them like navigators, checking static plans or trip-by-trip completion. Yet users care how the whole day goes as the city changes. We introduce DynaDrive-Bench on LivingCity, a data-calibrated, minute-level simulator over real urban road networks. Traffic, crashes, parking and charger queues, energy, and user requests evolve independently and respond to the agent under driver-level partial observability. Each stressed bilingual day is scored directly from execution, with no LLM judge. Completion is only the floor; the score prices time, lateness, and money against a same-day full-information reference. Evaluating eight LLM agents shows that static plans break down in execution, while high completion masks poor user experience. Agents finish errands but waste user time, reroute unproductively,
    
[^106]: MobileLLM-R2：推动端侧语言模型从推理迈向智能体

    MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents

    [https://arxiv.org/abs/2611.39870](https://arxiv.org/abs/2611.39870)

    该论文提出MobileLLM-R2，证明下游智能体性能根本上取决于预训练阶段建立的能力，并通过基于影响的选择和性能反馈递归优化预训练与中期训练数据配比，在严苛的内存和计算预算内实现小型智能体语言模型的端到端训练。

    

    智能体模型的最新进展正在将语言模型的角色从推理和回答扩展到与应用程序交互并代表用户执行操作。要将这一转变带入端侧智能，需要在严苛的内存和计算预算内开发可靠的智能体能力。然而，现有工作要么为大规模模型开发专有的构建方案，要么孤立地优化后训练，导致对小型智能体模型的端到端训练缺乏深入理解。我们证明，下游智能体性能在很大程度上取决于预训练期间所建立的能力和行为支持；后训练能够强化基础模型已经能够表达的内容，但无法可靠地恢复其本不具备的能力。我们通过基于影响的选择和性能反馈，递归地优化预训练和中期训练的数据配比，并引入合成跨域（摘要在此处被截断）

    arXiv:2611.39870v1 Announce Type: new  Abstract: Recent advances in agentic models are expanding the role of language models from reasoning and responding to interacting with applications and acting on behalf of users. Bringing this transition to on-device intelligence requires developing reliable agentic capabilities within stringent memory and computational budgets. Existing work, however, either develops proprietary construction recipes for large-scale models or optimizes post-training in isolation, leaving the end-to-end training of small agentic models poorly understood. We show that downstream agentic performance is strongly conditioned on the capabilities and behavioral support established during pre-training; post-training sharpens what the base model can already express, but does not reliably recover what it cannot. We recursively optimize pre-training and mid-training data mixtures through influence-based selection and performance feedback, introducing synthetic cross-domain 
    
[^107]: 重新思考 Mamba-3 的积分规则

    Rethinking Mamba-3 Integration Rules

    [https://arxiv.org/abs/2611.39862](https://arxiv.org/abs/2611.39862)

    尽管 Mamba-3 的梯形参数 λ 在训练时固定为 1/2 几乎不影响整体困惑度，但重置特定早期层会显著降低下游准确率；理论分析表明，λ 的作用主要出现在违背平滑性和渐进性假设、记忆视界极短的早期层中。

    

    Mamba-3 学习一个梯形参数 $\lambda$，用于对每一步的先前状态-输入和当前状态-输入进行加权。将 $\lambda$ 固定为 $1/2$ 进行训练的模型，其困惑度与学习该参数的模型几乎相同。然而，在四个已发布的 SISO 检查点中，将选定的早期层重置为 $\lambda=1/2$ 会导致 LAMBADA 准确率下降 9–20 个百分点。为了找出 $\lambda$ 在何处会产生影响，我们研究了一个单头 SISO 代理模型，其步长、状态转换和 $\lambda$ 在深度上均保持固定。我们证明，随着 token 网格变得足够密集，对于每一种 $\lambda$ 的选择，该模型都收敛到同一个因果 Volterra 方程。该证明假设衰减和旋转是逐渐累积的，且输入在相邻 token 之间平滑变化。在已发布的检查点中，记忆视界低于两个 token 的早期头违背了这两个假设。为了定位重置成本，我们将 $\lambda$ 的变化精确分解为对角线上的当前 token 变化……

    arXiv:2611.39862v1 Announce Type: cross  Abstract: Mamba-3 learns a trapezoidal parameter $\lambda$ that weights the previous and current state-inputs of each step. Models trained with $\lambda$ fixed at $1/2$ reach nearly the same perplexity as models that learn it. Yet resetting a selected early layer to $\lambda=1/2$ costs 9--20 points of LAMBADA accuracy in each of four released SISO checkpoints. To find where $\lambda$ can matter, we study a single-head SISO surrogate with step sizes, state transitions and $\lambda$ frozen over depth. We prove that it converges to the same causal Volterra equation for every choice of $\lambda$ as the token grid becomes dense. The proof assumes that decay and rotation build up gradually and that inputs change smoothly between adjacent tokens. In the released checkpoints, early heads with memory horizons below two tokens break both assumptions. To locate the reset cost, we split a change of $\lambda$ exactly into a current-token change on the diagon
    
[^108]: Osler：开源医疗决策模型与MedDecide-Bench

    Osler: Open Medical Decision Models and MedDecide-Bench

    [https://arxiv.org/abs/2611.39842](https://arxiv.org/abs/2611.39842)

    该论文发布了Apache-2.0开源医疗决策模型Osler-9B和Osler-4B以及统一基准MedDecide-Bench，通过逐项加权、动态选项数量增强、格式匹配KL正则化、剂量控制蒸馏等训练技术，克服了现有开源模型在真实电子病历有界决策任务中选项扩展受限、评分校准差及微调损害通用医疗问答能力的难题。

    

    日常医疗工作流程——验证出院小结是否支持已记录的诊断、分配MS-DRG编码、筛选临床试验资格或标记药物警示——本质上是对嘈杂文本的有界决策，而非散文式文本生成。决策模型能在数十毫秒内对选项进行评分，但现有开源模型在真实电子病历（EHR）笔记上表现不佳、选项数量上限仅十个、或输出的评分校准不良。在临床记录上进行微调会遇到两个持续存在的失败：通用医疗问答性能下降2-4分（即使采用27B-120B的蒸馏模型也是如此），且当选项代码从一个字母变为两个字母时，超过26个选项后准确率骤然崩溃。我们发布了Osler-9B（8.39B参数，非生成式）和Osler-4B（4.55B参数），这是基于Apache-2.0许可的医疗决策模型，采用逐项加权、动态选项数量增强、格式匹配的KL-to-base正则化、剂量控制蒸馏和仅开发集温度缩放等技术训练而成，并同时发布了MedDecide-Bench——一个统一的14模型基准。

    arXiv:2611.39842v1 Announce Type: cross  Abstract: Routine medical workflows -- verifying whether a discharge summary supports a documented diagnosis, assigning an MS-DRG, screening trial eligibility, or flagging drug warnings -- are bounded decisions over noisy text rather than prose generation. Decision models score options in tens of milliseconds, yet existing open models stumble on real EHR notes, cap out at ten options, or output poorly calibrated scores. Fine-tuning on clinical records hits two persistent failures: general medical QA drops 2-4 points (even with 27B-120B distillation), and accuracy collapses past 26 options when option codes shift from one to two letters. We release Osler-9B (8.39B, non-generative) and Osler-4B (4.55B), Apache-2.0 medical decision models trained with per-item weighting, dynamic option-count augmentation, format-matched KL-to-base regularization, dosed distillation, and dev-only temperature scaling, alongside MedDecide-Bench -- a unified 14-model, 
    
[^109]: 重新审视扩散模型中的在策略蒸馏：现象学分析与洞见

    Rethinking On-Policy Distillation in Diffusion Models: Phenomenology and Insights

    [https://arxiv.org/abs/2611.39838](https://arxiv.org/abs/2611.39838)

    该研究通过受控实验揭示了扩散模型在策略蒸馏的选择性迁移机制：教师分数与相似度无法预测学生收益，每条轨迹的查询次数主导等数据优势，不同噪声阶段分别主导编辑与生成任务的有效监督。

    

    在策略蒸馏通过监督学生模型自身的去噪轨迹，将多个扩散专家模型整合为一个学生模型，但其迁移机制仍不明确。我们通过受控比较和轨迹干预，在文生图、图像编辑和多图像合成任务中系统研究了在策略蒸馏。研究发现迁移是选择性的，且教师分数与教师相似度均不能可靠地预测学生任务收益。在相同训练时间下稀疏方法占优，而在相同条件暴露量下密集方法占优，其中每条轨迹的查询次数解释了83.0%的等数据领先优势。在图像编辑中，早期高噪声步骤能捕获最终编辑方向的80.2%；而在生成任务中，后期求解器步长扩大5.75倍时更倾向于低噪声监督。缺乏跨路线正则化的狭窄单路线强化学习可使教师目标分数提升高达28.2%，却会降低学生在留出编辑任务上的表现。

    arXiv:2611.39838v1 Announce Type: cross  Abstract: On-policy distillation combines diffusion specialists into one student by supervising the student's own denoising trajectories. Yet its transfer mechanisms remain unclear. We study on-policy distillation across text-to-image generation, image editing, and multi-image composition through controlled comparisons and trajectory interventions. Transfer is selective, and neither teacher scores nor teacher resemblance consistently tracks student task gains. Sparse methods lead at equal training time whereas dense methods lead at equal condition exposure, with query count per trajectory explaining 83.0% of the equal-data lead. Early high-noise steps capture 80.2% of the final edit direction in image editing, whereas 5.75x wider late solver steps favor low-noise supervision in generation. Narrow single-route reinforcement learning without cross-route regularization increases teacher target scores by up to 28.2% yet reduces student held-out edit
    
[^110]: MoP：预测器混合

    MoP: Mixture of Predictors

    [https://arxiv.org/abs/2611.39820](https://arxiv.org/abs/2611.39820)

    MoP利用跨层键值共享和学习式路由机制，让轻量级两层解码器处理大部分词元预测，仅在低置信度时回退到完整解码器，在几乎不损失精度的情况下将推理吞吐量提升13.7%至18.2%。

    

    跨层键值共享使语言模型能够在最终层预测下一个词元之前构建序列的历史。我们利用这种分离来降低生成词元的平均成本。在预测器混合中，原始前缀在每一步都会更新共享状态。一个学习得到的路由器为配备512词元注意力窗口的蒸馏式两层解码器选择位置，从而绕过完整解码器。小解码器的低置信度预测会被重新路由回完整解码器，与未被选择的词元一起进行预测。我们在来自五个基准的1,260个问题上评估了四个预训练模型。在GH200 GPU上512至800个常驻请求的场景下，短解码器提供了36.5%至48.9%的解码词元，吞吐量相比各模型的完整深度解码器提升了13.7%至18.2%。这种加速仅伴随极小的精度损失，差异范围在-0.64至+2.13个百分点之间。

    arXiv:2611.39820v1 Announce Type: new  Abstract: Cross-layer key--value sharing lets a language model construct the history of a sequence before its final layers predict the next token. We use this separation to reduce the average cost of generating tokens. In \emph{Mixture of Predictors} (MoP), the original prefix updates the shared state at every step. A learned router selects positions for a distilled two-layer decoder with a 512-token attention window, bypassing the full decoder. Low confidence predictions by the small decoder are rerouted back to the full decoder, which makes predictions together with the non-selected tokens. We evaluate four pretrained models on 1,260 questions from five benchmarks. At 512--800 resident requests on GH200 GPUs, the short decoder supplies 36.5--48.9\% of decoded tokens and throughput rises by 13.7--18.2\% over each model's full-depth decoder. This speedup comes with minimal accuracy penalty, differences range from $-0.64$ to $+2.13$ percentage poin
    
[^111]: PaSM：面向合并语言模型可信服务的简约认证路由

    PaSM: Parsimonious Certified Routing for Trustworthy Serving of Merged Language Models

    [https://arxiv.org/abs/2611.39813](https://arxiv.org/abs/2611.39813)

    该论文发现合并路径本质上是简约的（多个合并表现为少数独立模型），而无条件的逐查询动态路由始终不如固定合并，据此提出了一种简约的认证回退路由方法PaSM，为合并语言模型的可信服务提供认证保证。

    

    开放权重语言模型的可信服务需要在真实性、安全性和置信度校准之间取得平衡。权重空间合并通过在基础检查点与指令微调或推理变体之间进行插值，无需重新训练即可应对这些权衡。标准部署方式是为所有查询提供一个经过偏好调优的固定合并模型，然而静态合并可能犯错，而同一模型对中的另一个合并却能正确回答。近期的输入条件化合并方法试图通过为每个查询进行动态路由来捕获这一提升空间。然而，在我们研究的四对模型和六类路由器家族中，无条件的逐查询路由始终表现不如固定合并。我们的分析表明，合并路径本质上是简约的——数十个合并实际上表现得像少数几个独立模型，而离开固定合并会产生巨大的选择成本，这是提示特征无法弥补的。鉴于此，我们引入了一种认证回退（摘要在此处被截断）。

    arXiv:2611.39813v1 Announce Type: cross  Abstract: Trustworthy serving of open-weight language models requires balancing truthfulness, safety, and confidence calibration. Weight-space merging navigates these trade-offs without retraining by interpolating a base checkpoint with an instruction-tuned or reasoning variant. Standard deployments serve one preference-tuned fixed merge for all queries, yet static merges can make mistakes while another merge from the same pair answers correctly. Recent input-conditioned merging methods try to capture this headroom by routing every query dynamically. However, across four model pairs and six router families we study, unconditional per-query routing consistently loses to the fixed merge. Our analysis shows that merge paths are intrinsically parsimonious, with dozens of merges acting like a few independent models, while leaving the fixed merge incurs a steep choice cost that prompt features cannot recover. Given that, we introduce a certified fallb
    
[^112]: RAR²：面向强化学习的可靠性感知的量规作为奖励

    RAR^2: Reliability-Aware Rubrics as Rewards for Reinforcement Learning

    [https://arxiv.org/abs/2611.39795](https://arxiv.org/abs/2611.39795)

    该论文提出RAR²框架，通过区分度与稳定性两个维度将量规奖励信号划分为四个象限，识别出可靠且具有区分度的奖励信号，克服了标准RaR因假设量规判定无噪声而无法辨别响应真实差异与评判噪声的缺陷。

    

    大语言模型越来越多地被部署于开放式任务中，在这些任务里，高质量的输出必须同时满足多个任务特定的标准。基于量规的评估方法使这些标准显式化，并被用于评估专业、高风险领域中的复杂输出。“量规作为奖励”（Rubrics as Rewards, RaR）框架通过将量规层面的判定聚合为结构化的奖励信号，将这一方法扩展到了强化学习中。我们从两个维度对量规信号进行刻画：一是对策略生成响应之间的区分度，二是在重复评估中的稳定性。这两个维度将量规信号划分为四个象限，其中兼具稳定性与区分度的信号能够为策略学习提供最可靠的指导。然而，标准的RaR方法隐式地假设量规判定是无噪声的，因此无法区分响应之间的真实差异与由不稳定评判引起的虚假差异。为解决这一局限，我们提出了可靠性感知的……（原文摘要在此处截断）

    arXiv:2611.39795v1 Announce Type: cross  Abstract: LLMs are increasingly deployed across open-ended tasks, where high-quality outputs must satisfy multiple, task-specific criteria. Rubric-based evaluation makes these criteria explicit and is used to assess complex outputs in specialized, high-stakes domains. The Rubrics as Rewards (RaR) framework extends this approach to reinforcement learning by aggregating rubric-level verdicts into structured reward signals. We characterize rubric signals along two dimensions: discrimination across policy-generated responses and stability across repeated evaluations. The two dimensions divide rubric signals into four quadrants, with stable and discriminative signals providing the most reliable guidance for policy learning. However, standard RaR implicitly assumes noise-free rubric verdicts and therefore cannot distinguish genuine differences between responses from those induced by unstable judgments. To address this limitation, we propose Reliabilit
    
[^113]: 睡眠时间训练：从部署经验到智能体的持续改进

    Sleep-Time Training: From Deployment Experience to Persistent Agent Improvement

    [https://arxiv.org/abs/2611.39784](https://arxiv.org/abs/2611.39784)

    该论文提出睡眠时间训练（STT）范式，在用户离线的“睡眠时间”内通过辅助模型重构与两阶段强化学习，将嘈杂的日常交互经验内化为持久的策略更新，实现智能体部署后的持续自我改进。

    

    基础智能体越来越多地被部署为持久性个人助手，在多次会话中服务于同一用户，然而其策略在部署后通常保持冻结。通过交互发现的纠正反馈、潜在偏好和有效策略在很大程度上仍停留在策略之外：充其量被外部记录并被动检索，或依赖额外的推理时计算，而未能内化为主动塑造未来行为的能力。我们提出了睡眠时间训练，这是一种与模态无关的、主动式的部署时学习范式，能够在用户返回之前将日常交互经验巩固为持久的策略更新。然而，在活跃会话期间收集的部署轨迹充满噪声且很少有成功案例，使得标准的基于结果的强化学习几乎没有有效的学习信号。STT通过两个阶段克服了这一关键挑战：一种辅助模型重构环境……（摘要在此处截断）

    arXiv:2611.39784v1 Announce Type: cross  Abstract: Foundation agents are increasingly deployed as persistent personal assistants that serve the same user across many sessions, yet their policies typically remain frozen after deployment. Corrections, latent preferences, and effective strategies discovered through interaction remain largely external to the policy: at best logged externally and retrieved reactively or rely on extra inference-time computation, rather than internalized to proactively shape future behavior. We introduce Sleep-Time Training (STT), a modality-agnostic, proactive deployment-time learning paradigm that consolidates daily interaction experience into persistent policy updates before the user returns. However, deployment trajectories collected during active sessions are noisy and rarely successful, leaving standard outcome-based RL with almost no effective learning signal. STT overcomes this critical challenge in two stages: (i) an auxiliary model reconstructs envi
    
[^114]: 云环境中编排检索与多模态推理的多智能体系统

    Multi-Agent System for Orchestrating Retrieval and Multimodal Reasoning in Cloud Environments

    [https://arxiv.org/abs/2611.39755](https://arxiv.org/abs/2611.39755)

    本文提出OR²-MAS检索增强多智能体框架，通过全局推理状态实现自适应路由、故障感知冗余和动态推理深度控制，显著提升了云环境中智能推理服务在检索与智能体故障下的鲁棒性和效率。

    

    云环境中的智能推理服务日益支持诸如多模态生成和事实核查等知识密集型任务。尽管大型语言模型极大提升了个体的推理能力，但现有系统通常依赖单智能体设计和固定的推理流水线，在检索不可靠和部分执行失败的情况下表现脆弱。本文提出了OR$^2$-MAS，这是一个检索增强的多智能体框架，旨在通过状态感知的编排来提升智能推理服务的鲁棒性与效率。OR$^2$-MAS通过全局推理状态协调检索与多智能体推理，实现自适应路由、故障感知冗余以及推理深度的动态控制。在多模态事实核查基准上的实验表明，OR$^2$-MAS在保持对检索和智能体故障鲁棒性的同时取得了强劲的性能，突显了……

    arXiv:2611.39755v1 Announce Type: new  Abstract: Intelligent reasoning services in cloud environments increasingly support knowledge-intensive tasks such as multimodal generation and fact-checking. While large language models have greatly improved individual reasoning capability, existing systems often rely on single-agent designs and fixed inference pipelines, which are brittle under unreliable retrieval and partial execution failures. In this paper, we propose OR$^2$-MAS, a retrieval-augmented multi-agent framework designed to improve the robustness and efficiency of intelligent reasoning services through state-aware orchestration. OR$^2$-MAS coordinates retrieval and multi-agent reasoning through a global reasoning state, enabling adaptive routing, failure-aware redundancy, and dynamic control of reasoning depth. Experiments on multimodal fact-checking benchmarks show that OR$^2$-MAS achieves strong performance while remaining robust to retrieval and agent failures, highlighting the
    
[^115]: 关于带噪声、提示与反馈的极限语言生成的样本复杂度研究

    On the Sample Complexity of Language Generation in the Limit with Noise, Prompts, and Feedback

    [https://arxiv.org/abs/2611.39753](https://arxiv.org/abs/2611.39753)

    本文研究了极限语言生成在噪声输入、前缀提示与反馈等扩展设置下的样本复杂度，并首次对偏序（PO）语言这一新的语言类别进行了样本复杂度分析。

    

    arXiv:2611.39753v1 公告类型： cross 摘要：极限语言生成是一种学习范式，其中学习者观察来自某个未知目标语言的无限字符串流（目标语言从可数集合中选取），并且必须最终生成尚未见过的字符串。这一任务总是可解的，即对于任何可数集合，都存在一个最终能够成功的学习者。一个自然的后续问题是：学习者在能够做到这一点之前需要多少个样本？先前的工作已经为正则语言、局部阈值可测试（LTT）语言以及上下文无关语言建立了样本复杂度的上下界。然而，在该框架的各种扩展情形下——包括对噪声输入建模、基于前缀的条件化以及反馈——样本复杂度尚未被研究。在本文中，我们分析了上述每种设置下语言生成的样本复杂度。首先，我们研究了偏序（PO）语言的样本复杂度，这是一类此前未在该框架中被分析过的语言，并且

    arXiv:2611.39753v1 Announce Type: cross  Abstract: Language generation in the limit is a learning paradigm in which a learner observes an infinite stream of strings from an unknown target language, chosen from a countable collection, and must eventually produce strings not yet seen. This task is always tractable, i.e., for any countable collection, there exists a learner that eventually succeeds. A natural follow-up question is: how many examples does the learner need before it can do so? Previous work established upper and lower bounds for regular, locally threshold testable (LTT), and context-free languages. However, the sample complexity has not been studied under the extensions of the framework that model noisy input, conditioning on a prefix, and feedback. In this paper, we analyze the sample complexity of language generation in each of these settings. First, we study the sample complexity for partially-ordered (PO) languages, a class not previously analyzed in this framework, and
    
[^116]: SpatialProbe：诊断视觉语言模型的内部三维表征以实现细粒度空间推理

    SpatialProbe: Diagnosing Internal 3D Representations of Vision-Language Models for Fine-Grained Spatial Reasoning

    [https://arxiv.org/abs/2611.39740](https://arxiv.org/abs/2611.39740)

    提出SpatialProbe诊断框架，通过在构建、操作和使用三个维度上探测VLM隐藏状态从位置到朝向和几何的表征，系统评估其内部三维空间表征的细粒度可操作性。

    

    当前视觉语言模型（VLM）在对所见内容的空间理解方面表现出色，但在需要超越所见进行想象的细粒度空间推理方面远落后于人类。受人类认知推理链的启发——即人类在心理上构建场景的三维表征、对其进行操作、并从中推理以指导后续行动——我们探究VLM是否也会构建、操作和使用内部三维表征。现有基准仅评估最终结果，而表征层面的诊断研究主要探测静态场景中的物体位置，尚未回答这些表征是否能在细粒度层面进行操作的问题。为此，我们提出了SpatialProbe，这是一个表征层面的诊断框架，遵循这一认知推理链，在三个维度（构建、操作和使用）上探测VLM的隐藏状态，粒度从位置逐步提升至朝向和几何。

    arXiv:2611.39740v1 Announce Type: cross  Abstract: Current vision-language models (VLMs) achieve strong spatial understanding of what they see, yet fall far behind humans in fine-grained spatial reasoning, which requires imagining beyond what is seen. Inspired by the cognitive reasoning chain in which humans mentally construct a 3D representation of the scene, operate on it, and reason from it for further action, we ask whether VLMs construct, operate on, and use internal 3D representations. Existing benchmarks score only the final outcome, while representation-level diagnostic studies mainly probe object positions in static scenes, leaving open whether these representations are operable at a fine granularity. To this end, we propose SpatialProbe, a representation-level diagnostic framework that follows this cognitive reasoning chain to probe a VLM's hidden states in three dimensions (construction, operation, and use) at increasing granularity from position to orientation and geometry.
    
[^117]: BanTMedQA：一个面向开放式孟加拉语医学问答的多模态基准数据集

    BanTMedQA: A Multimodal Benchmark for Open-Ended Bangla Medical Question Answering

    [https://arxiv.org/abs/2611.39723](https://arxiv.org/abs/2611.39723)

    该论文提出了首个面向孟加拉语生态系统的开放式多模态医学问答基准BanTMedQA，融合标准孟加拉语、英语、转写孟加拉语及医学图像，弥补了现有医学AI基准无法反映真实患者非正式问诊场景的不足。

    

    大语言模型（LLM）目前在医学执业考试中表现优异，但解答多项选择题与帮助真实患者之间存在很大差异。这在孟加拉国等低收入国家尤为重要，因为医生短缺和漫长的候诊时间使得医疗服务的获取十分困难。AI助手可以通过在就诊前引导患者、整理症状细节以及回答健康问题来提供帮助。然而，大多数医学AI基准测试仍然依赖教科书式的多项选择数据集，无法反映现实中患者非正式描述症状的真实场景。在孟加拉国，人们通常以孟加拉语、英语和转写孟加拉语混杂的方式进行交流，且经常伴随X光片或检查报告等医学图像。为填补这一空白，我们推出了首个面向孟加拉语生态系统的开放式多模态医学问答数据集。我们的数据集包含标准孟加拉语、转写（原文在此处截断）

    arXiv:2611.39723v1 Announce Type: new  Abstract: Large Language Models (LLMs) now perform strongly on medical licensing exams, but solving multiple-choice questions is very different from helping real patients. This is especially important in low-income countries like Bangladesh where doctor shortages and long waiting times make healthcare difficult to access. AI assistants could help by guiding patients before appointments, organizing symptom details, and answering health queries. However, most medical AI benchmarks still rely on textbook-style multiple-choice datasets, which do not reflect real-world scenarios in which patients describe symptoms informally. In Bangladesh, people often communicate using a mix of Bangla, English, and transliterated Bangla, frequently alongside medical images such as X-rays or reports. To address this gap, we introduce the first open-ended, multimodal medical QA dataset for the Bangla language ecosystem. Our dataset includes Standard Bangla, translitera
    
[^118]: 决策模型的经验法则：什么能提升（或降低）性能

    Rules of Thumb for Decision Models: What Makes Performance Better (or Worse)

    [https://arxiv.org/abs/2611.39712](https://arxiv.org/abs/2611.39712)

    通过在 12 个数据集和 12 种模型上系统测试 60 种技术，该研究发现了稳定的行为规律：添加相似的标注示例和为模糊选项提供描述能显著提升决策模型的准确性，而措辞变化的影响微乎其微。

    

    文本导向的类型化决策模型接收一段文本和一系列选项，并为每个选项返回一个概率，但请求中的哪些改动会使它们更准确或更不准确呢？我们在 TypeSafe 的 Jev 上筛选了 60 种技术，然后在 12 个数据集（8 个公开、4 个私有）上对其中关键技术进行了重测，使用了 8 种不同的决策模型和 4 个额外的本地模型。我们的实验发现了几种在不同模型和数据集上均成立的行为趋势。添加与输入相似的最近邻标注示例在 Jev 上带来了 6 到 11 个百分点的提升。然而，措辞变化（角色设定、礼貌用语、大小写）对准确性的影响微乎其微，通常小于 2 个百分点。如果选项名称模糊或为虚构的，我们发现为每个选项添加一行描述在 Jev 上带来了 10.7 到 25.0 个百分点的提升。然而，当选项名称清晰时，这种描述的作用很小。不出所料，添加错误标注的示例会损害性能。如果用于最……

    arXiv:2611.39712v1 Announce Type: cross  Abstract: Text-focused typed decision models take a text and a list of options and return a probability for each option, but which changes to a request make them more or less accurate? We screened 60 techniques on TypeSafe's Jev, then re-tested the key ones on 12 datasets (8 public, 4 private) with 8 different decision models and 4 additional local models. Our experiments find several behavioural trends that held across models and datasets. Adding nearest-neighbour labelled examples similar to the input added 6 to 11 points on Jev. However, wording changes (personas, politeness, capitals) provided negligible changes in accuracy, often less than 2 points. If the option names were vague or made-up, we find that a one-line description per option added 10.7 to 25.0 points on Jev. However, with clear option names, this description added little. Unsurprisingly, adding incorrectly labelled examples hurt performance. If the pool of examples used for nea
    
[^119]: 基于共享Token潜变量打破循环Transformer中的KV缓存瓶颈

    Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents

    [https://arxiv.org/abs/2611.39694](https://arxiv.org/abs/2611.39694)

    该论文提出TALA方法，将循环Transformer的KV表示分解为从每个token初始表示导出、跨所有层和递归共享的基础潜变量，以及紧凑的阶段特定潜变量，在提升模型质量的同时显著降低了KV缓存的存储开销。

    

    循环Transformer能够在固定参数量下扩展计算深度，但在标准注意力机制下，其键值（KV）缓存会随递归深度线性增长。由于递归过程处理的是同一序列，其KV表示可能同时编码了共享信息和递归特定信息。通过在预训练期间学习内存共享策略，我们发现，在模拟存储压力下，早期的KV表示被广泛复用，而中间层的表示仍然有用。这一发现促使我们将KV表示分离为一个共享的基础部分和紧凑的阶段特定潜变量。将基础共享扩展到跨物理层不仅提升了模型质量，还减少了KV存储。我们提出了Token锚定潜变量注意力，它从每个token的初始表示中导出单一的基础潜变量，在所有层和递归之间共享，并用紧凑的阶段潜变量加以补充。每个物理层对基础潜变量和当前……

    arXiv:2611.39694v1 Announce Type: new  Abstract: Looped Transformers scale computational depth at a fixed parameter count, yet their key--value (KV) cache grows linearly with recursion depth under standard attention. Because recursions process the same sequence, their KV representations may encode shared and recursion-specific information. By learning memory-sharing policies during pretraining, we find that under simulated storage pressure, early KV representations are broadly reused while intermediate representations remain useful. This motivates separating KV representations into a shared base and compact stage-specific latents. Extending base sharing across physical layers improves model quality while reducing KV storage. We propose Token-Anchored Latent Attention (TALA), which derives a single base latent from each token's initial representation, shares it across all layers and recursions, and complements it with compact stage latents. Each physical layer decodes the base and curre
    
[^120]: 一个偏移量，多个模型：决策模型的权重空间审计

    One Offset, Many Models: A Weight-Space Audit of Decision Models

    [https://arxiv.org/abs/2611.39674](https://arxiv.org/abs/2611.39674)

    该论文发现各团队独立微调的决策模型共享同一个与输入无关的恒定权重偏移量，不同团队的偏移量方向一致且可互换，仅用一个共享偏移量即可让未经训练的基础模型在决策指数上提升约9至10分。

    

    数十个团队发布了小型“决策模型”：即经过微调的开源语言模型，用于针对某条记录回答问题并从少数几个标签中选择其一。我们探究这些各自独立训练的发布版本有何共同之处。我们的“偏移量拆分”方法将发布模型在每个被修改矩阵上的权重更新替换为其平均效应——一个不依赖于提示词的恒定偏移量——并将其余依赖输入的部分分开保存。我们在三个基础模型（Qwen3.5-4B、Qwen3.5-2B、Gemma-4-E4B）上审计了来自26个团队的31个发布版本。仅凭偏移量即可达到平台期：在22个获得8至25分提升的发布版本中，有20个在决策指数上获得+4.5至+10.7分的提升。该偏移量是充分的，但并非必需：移除偏移量后，发布模型仍保留其中位数94%的增益。不同团队的偏移量指向相同的方向，有助于相同的基准测试，且可以互相交换。它们的平均值——一个“共享偏移量”——直接加到未经修改的基础模型上，无需任何训练即可获得+8.8至+10.5分的提升，而拟合于标签logit的偏置……（摘要在此处截断）

    arXiv:2611.39674v1 Announce Type: new  Abstract: Dozens of groups release small "decision models": open language models fine-tuned to answer a question about a record with one of a few labels. We ask what these separately trained releases have in common. Our Offset Split replaces a release's weight update at every changed matrix by its mean effect, a constant offset that cannot depend on the prompt, and keeps the input-dependent remainder apart. We audit 31 releases from 26 groups on three bases (Qwen3.5-4B, Qwen3.5-2B, Gemma-4-E4B). The offset alone reaches a plateau: +4.5 to +10.7 points on the Decision Index in 20 of the 22 releases that gain 8 to 25 points. It is sufficient, not necessary: without its offset, a release keeps a median 94% of its gain. Offsets of different groups point the same way, help the same benchmarks and can be exchanged. Their average, a Shared Offset added to an untouched base, gains +8.8 to +10.5 points with no training, where a fitted bias on the label log
    
[^121]: MSK-LLaVA：一种用于肌骨放射摄影骨折检测与报告生成的多图像视觉语言模型

    MSK-LLaVA: A Multi-Image Vision-Language Model for Fracture Detection and Report Generation in Musculoskeletal Radiography

    [https://arxiv.org/abs/2611.39669](https://arxiv.org/abs/2611.39669)

    该研究提出了多图像肌骨视觉语言模型MSK-LLaVA，结合专用编码器MSK-SigLIP与语言模型，实现了骨折检测与报告生成，并在非放射科医师中验证了AI辅助骨折诊断的价值。

    

    目的：开发并评估一种用于骨折检测与报告生成的多图像肌骨视觉语言模型MSK-LLaVA，并评估非放射科医师在AI辅助下进行骨折检测的效果。材料与方法：这项回顾性研究纳入了2010年至2023年间141,241名患者的1,404,105张X线片（平均年龄59.7岁；女性患者76,306名），采用时间维度划分数据。经过解剖学精细化处理的报告为每张X线片提供了针对性的监督信号。MSK-LLaVA将肌骨编码器MSK-SigLIP与17亿参数的语言模型相结合，每次检查最多可处理八张X线片。模型在100例内部检查和116例外部检查上进行了比较。三名非放射科医师完成了一项交叉研究。读者分析采用检查层面的配对差异以及基于病例聚类的稳健回归。结果：MSK-SigLIP在骨折的线性探测受试者工作特征曲线下面积方面取得了最高水平……

    arXiv:2611.39669v1 Announce Type: cross  Abstract: Purpose: To develop and evaluate MSK-LLaVA, a multi-image musculoskeletal vision-language model for fracture detection and report generation, and assess AI-assisted fracture detection among nonradiologist physicians. Materials and Methods: This retrospective study included 1,404,105 radiographs from 141,241 patients during 2010-2023 (mean age, 59.7 years; 76,306 female patients), with temporal partitioning. Anatomically refined reports provided radiograph-specific supervision. MSK-LLaVA combined the musculoskeletal encoder MSK-SigLIP with a 1.7-billion-parameter language model to process up to eight radiographs per examination. Models were compared on 100 internal and 116 external examinations. Three nonradiologist physicians completed a crossover study. Reader analyses used examination-level paired differences and case-cluster-robust regression. Results: MSK-SigLIP achieved the highest linear-probe fracture area under the receiver ope
    
[^122]: 用于检测大语言模型事实正确性的可泛化探针

    Generalizable Probes for Detecting Factual Correctness in LLMs

    [https://arxiv.org/abs/2611.39659](https://arxiv.org/abs/2611.39659)

    本文提出一种平衡的四分类标注方案，使仅用TriviaQA训练的非线性激活探针能够零样本泛化到其他问答数据集，从而更有效地检测大语言模型的事实性幻觉。

    

    语言模型经常被报道会产生事实信息方面的幻觉。激活探针提供了一种轻量级的检测方法，然而在一个基准数据集上训练的探针往往难以泛化到其他数据集。在这项工作中，我们引入了一种平衡的四分类标注方案，提升了跨数据集的性能表现。在三个指令微调的大语言模型和三个最多包含6.2K测试样本的问答数据集上，仅使用TriviaQA训练的非线性探针能够零样本泛化到HaluEval和PopQA，并在六个分布外设置中的五个里超越了传统的二元序列末端探针。我们还证明了非线性探针优于线性基线。我们希望我们的发现能够推动探针在检测事实回忆错误方面获得更广泛的应用。

    arXiv:2611.39659v1 Announce Type: new  Abstract: Language models are often reported to hallucinate factual information. Activation probes offer a lightweight way to detect them, yet probes trained on one benchmark often fail to generalize to others. In this work, we introduce a balanced four-class labelling scheme which improves cross-dataset performance. Across three instruction-tuned LLMs and three QA datasets with up to 6.2K test examples, non-linear probes trained solely on TriviaQA generalize zero-shot to HaluEval and PopQA, outperforming conventional binary end-of-sequence probes in five of six out-of-distribution settings. We also show that non-linear probes outperform linear baselines. We hope that our findings will enable more generally usable probes in detecting factual recall errors.
    
[^123]: 患者语域不会改变临床AI诊断：一项115,200次调用的配对等效性研究

    Patient Register Does Not Alter Clinical AI Diagnosis: A 115,200-Call Paired Equivalence Study

    [https://arxiv.org/abs/2611.39634](https://arxiv.org/abs/2611.39634)

    该研究通过对400个真实病例在六种患者语域下进行115,200次大规模配对等效性实验，证明患者的沟通风格变化不会显著影响临床AI的诊断准确性和输出结果。

    

    背景：患者的沟通风格可能会改变AI智能体给出的临床建议，但现有证据来自单一语言的对话式交互场景。这种影响是否会推广到更常见的使用范式——即一次性提交完整病历并返回诊断结果——尚不清楚。方法：我们将400个真实的门诊和急诊病例改写为六种临床等效的语域（基线、礼貌、低教育程度、焦虑、方言、健康素养），并通过结构化事实锚点锁定临床内容（4,800个配对病例间一致性达100%），实验涵盖中文和英文两种语言。八个模型在温度为0的设置下完成了115,200次调用，每个实验单元重复三次。共同主要终点为诊断准确率和输出语义相似度，并在预先设定的±0.05等效边际下进行分析。结果：所有五个前沿模型在各语域之间的准确率差异低于3个百分点（91.3%-99.1%），未呈现单调性……

    arXiv:2611.39634v1 Announce Type: new  Abstract: Background: Patients' communication style may change the clinical advice produced by AI agents, but that evidence comes from conversational interaction in a single language. Whether it generalises to the commoner paradigm, where a complete record is submitted once and a diagnosis returned, is unknown. Methods: We rewrote 400 real outpatient and emergency cases into six clinically equivalent registers (baseline, polite, low education, anxious, dialectal, health literate), locking clinical content with structured fact anchors (100% agreement across 4,800 paired cases), in Chinese and English. Eight models completed 115,200 calls at temperature 0, three repetitions per cell. Co-primary endpoints were diagnostic accuracy and output semantic similarity, analysed under a prespecified equivalence margin of +/-0.05. Results: Accuracy range across registers was below 3 percentage points for all five frontier models (91.3-99.1%), with no monotonic
    
[^124]: 幻觉风险可视化中的表现-感知差距

    The Performance--Perception Gap in Hallucination-Risk Visualization

    [https://arxiv.org/abs/2611.39603](https://arxiv.org/abs/2611.39603)

    本研究通过12名标注者、960次试验的受控实验发现幻觉风险可视化存在“表现-感知差距”：类型特定高亮带来最大的准确性提升且添加解释后不再增加，但用户在主观有用性排名中却更偏好信息更丰富的界面。

    

    RAG（检索增强生成）输出可能包含无依据或与来源相矛盾的陈述，需要用户进行验证。我们研究了幻觉风险可视化的信息丰富度如何影响测验准确性和感知有用性。在一项使用伪文档的受控被试内研究中，12名标注者在四个界面上完成了960次主实验试验（共2,880次测验问题回答），这些界面逐步增加了定位、幻觉类型刻画和解释功能。视觉提示相比无高亮显示提高了准确性，但估计的收益在类型特定高亮时最大，添加解释后并未进一步提升；这一模式并不能证明等价性。实验后的有用性排名更倾向于信息更丰富的界面；我们将这种与测验准确性模式的背离描述为描述性的、条件层面的表现-感知差距。一项探索性的翻转标签探针提供了初步证据（原文摘要在此处截断）。

    arXiv:2611.39603v1 Announce Type: new  Abstract: RAG outputs may contain unsupported or source-contradicting claims, requiring user verification. We examine how the Information Richness of hallucination-risk visualizations affects quiz accuracy and perceived usefulness. In a controlled within-subjects study using pseudo-documents, 12 annotators completed 960 main-experiment trials (2,880 quiz-question responses) across four interfaces that progressively added localization, hallucination-type characterization, and explanations. Visual cues improved accuracy over no highlighting, but the estimated benefit was largest with type-specific highlighting and did not increase when explanations were added; this pattern does not establish equivalence. Post-experiment usefulness rankings favored richer interfaces; we describe their divergence from the quiz-accuracy pattern as a descriptive, condition-level performance--perception gap. An exploratory flipped-label probe provided preliminary evidenc
    
[^125]: 改变文字并非找回答案：多语言OCR-VQA中的供体内容控制

    Changing the Script Is Not Recovering the Answer: Donor-Content Controls for Multilingual OCR-VQA

    [https://arxiv.org/abs/2611.39588](https://arxiv.org/abs/2611.39588)

    该研究通过引入供体内容对照实验，揭示激活修补等多语言OCR-VQA干预方法表面上“恢复”失败答案的效果，实际上可能源于英语供体引入的答案内容，而非模型语言状态的真实转换。

    

    多语言视觉语言模型（VLM）在基于OCR的视觉问答任务中表现出巨大的性能差距，这引发了关于模型为何在泰语、印地语等语言上失败的问题。一种可能的解释是“语言承诺”：模型可能已经持有有用的答案信息，但未能用目标语言表达出来。如果是这样，改变模型的语言状态或许能恢复部分原本失败的答案。激活修补可以通过替换隐藏状态来改变输出语言行为，但英语供体也可能同时引入答案内容，使得表面上的“恢复”难以解释。因此，我们探究隐藏状态干预是否真能恢复此前失败的答案，以及供体内容如何影响这种恢复。我们使用三个冻结的VLM、平行渲染的XQuAD段落和真实的泰语图像，考察了输出文字、LogitLens信号、对齐与打乱供体修补，以及带随机方向对照的均值差异引导方法。

    arXiv:2611.39588v1 Announce Type: new  Abstract: Multilingual vision-language models (VLMs) show large performance gaps in OCR-based visual question answering, raising questions about why they fail on languages such as Thai and Hindi. One possible explanation is language commitment: models may hold useful answer information but fail to express it in the target language. If so, shifting the model's language state might recover some failed answers. Activation patching can alter output-language behavior by replacing hidden states, but the English donor may also introduce answer content, making apparent recovery difficult to interpret. We therefore ask whether hidden-state interventions recover previously failed answers and how donor content affects that recovery. Using three frozen VLMs, parallel rendered-XQuAD passages, and real Thai images, we examine output scripts, LogitLens signals, aligned and shuffled donor patching, and mean-difference steering with random-direction controls. Alig
    
[^126]: 生成前答案错误探针的迁移能力如何？Gemma-3中的受控证据

    How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3

    [https://arxiv.org/abs/2611.39575](https://arxiv.org/abs/2611.39575)

    该研究系统评估了Gemma-3模型生成前隐藏状态的线性探针在跨语料库预测答案错误时的迁移能力，发现多源留一训练结合250个密集特征选择可显著提升泛化性能，超越稀疏自编码器和词汇基线。

    

    语言模型提示阶段隐藏状态上的线性探针，能否在未见过的语料上预测哪些即将生成的答案会是错误的？我们在九个医学问答语料库（5,848个二元条目；4,973个跨语料库条目）和五个MRQA抽取式问答语料库（3,235个条目；2,750个跨语料库条目）上，评估了解码前瞬间冻结的Gemma-3-4B-IT表示。单源探针在分布偏移下失去错误排序判别力（医学AUROC从0.624降至0.558；MRQA从0.759降至0.709）。通过多源留一语料库训练，保留250个密集特征使医学问答上超过全部2,560个坐标的AUROC从0.627提升至0.689（跨源稳定性F），MRQA上从0.763提升至0.807（池化F），超越了稀疏自编码器潜在特征和词汇基线。维度匹配的随机掩码（医学0.677，MRQA 0.788）、方向符号检查和零惩罚优化器对照实验揭示，容量缩减和优化正则化是驱动……（摘要在此处截断）

    arXiv:2611.39575v1 Announce Type: new  Abstract: Can a linear probe on a language model's prompt-time hidden state predict which upcoming answers will be wrong on an unseen corpus? We evaluate frozen Gemma-3-4B-IT representations immediately before decoding across nine medical QA corpora (5,848 binary items; 4,973 cross-corpus) and five MRQA extractive QA corpora (3,235 items; 2,750 cross-corpus). Single-source probes lose error-ranking discrimination under shift ($0.624 \to 0.558$ AUROC medical; $0.759 \to 0.709$ MRQA). With multi-source leave-one-corpus-out training, retaining 250 dense features raises AUROC over all 2,560 coordinates from 0.627 to 0.689 on medical QA (cross-source stability F) and from 0.763 to 0.807 on MRQA (pooled F), exceeding sparse autoencoder latents and lexical baselines. Dimension-matched random masks (0.677 medical, 0.788 MRQA), directional-sign checks, and zero-penalty optimizer controls reveal that capacity reduction and optimization regularization drive 
    
[^127]: PaperAnchor：信任写作代理，重新计算其数字

    PaperAnchor: Trust the Writing Agent, Recompute Its Numbers

    [https://arxiv.org/abs/2611.39561](https://arxiv.org/abs/2611.39561)

    提出PaperAnchor机制，让写作代理为论文中每个数字附带几行可从原始数据复算的Python“配方”，并通过Claude Code钩子在输入时自动重算验证；同时构建AnchorBench基准，发现LLM审稿人虽频繁引用错误数字却几乎不因此降低评分，凸显了数字自动核查的必要性。

    

    编码代理现在已经能够根据其代码仓库撰写研究论文，并在大语言模型（LLM）审稿人的指导下进行修改，然而这一循环中没有任何环节检查它们输入的数字是否确实来自数据。我们提出了PaperAnchor，一种在每次编辑时运行的检查机制。对于代理写下的每一个数字，代理还会编写一个简短的“配方”（recipe），即几行Python代码，用于从原始数据返回未四舍五入的数值，而一个Claude Code钩子会在数字输入的瞬间自动重新运行它。为了确定此类检查应当放置在何处，我们构建了AnchorBench，这是一个测试平台，包含近期的arXiv论文、真实代码仓库、人工核对的数字，以及被植入偏向论文自身方法的错误数据的论文，并将数字检查的五种放置方案与无检查及安慰剂对照进行了比较。当论文中五个数字出错时，LLM审稿人在超过十分之九的评审中会引用这些错误数字，但其评分最多只会降低约100分中的3分。作为一种工具提供给我们主要的写作代理时，该检查……

    arXiv:2611.39561v1 Announce Type: new  Abstract: Coding agents now write research papers from their repositories and revise them under a large language model (LLM) reviewer, yet nothing in this loop checks that the numbers they type follow from the data. We introduce PaperAnchor, a check that runs at each edit. For every number it writes, the agent also writes a short recipe, a few lines of Python that return the unrounded value from the raw data, and a Claude Code hook reruns it as soon as the number is typed. To find where such a check belongs, we build AnchorBench, a testbed of recent arXiv papers, real repositories, hand-checked numbers, and papers seeded with errors that favor the paper's own method, and we compare five placements of a number check against no check and a placebo. When five numbers are wrong, LLM reviewers quote them in more than nine of ten reviews, yet lower their score by at most about 3 points out of 100. Offered as a tool to our main writer, the check leaves a
    
[^128]: Scriptorium：一个撰写论文并在每次交接时进行核查的智能体团队

    Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off

    [https://arxiv.org/abs/2611.39546](https://arxiv.org/abs/2611.39546)

    Scriptorium是一个由30个专业智能体组成的开源论文写作团队，通过在每次交接时用代码自动核查数字、引用、论断和图表，像实验室一样撰写出每个数字都可复现的CVPR格式论文，共拦截了85个错误。

    

    语言模型智能体现在能够将研究代码库转化为完整的论文，但读起来通顺的草稿并不等于正确的草稿：数字会偏离数据，引用描述的可能是一篇不相干的论文，论断超出实验所支持的范围，图表还会裁掉自己的标签。我们提出了Scriptorium，这是一个由30个专业智能体组成的开源团队，它像实验室一样撰写论文。其各团队并行工作，在下一个智能体接手之前，每次交接都会通过代码进行核查：数字从原始结果重新计算，引用与被引论文逐一对照阅读，论断根据数据所支持内容的账本进行审计，图表和页面则按实际印刷尺寸进行检查。对于顶级会议，Scriptorium会先学习该会议近期同主题论文的写作方式。基于一项小型研究和两项视觉研究，它撰写了所有数字均可重新计算的CVPR格式论文；其核查机制拦截了85个错误，并标记出了每一个被植入的错误……

    arXiv:2611.39546v1 Announce Type: new  Abstract: Language-model agents can now turn a research repository into a complete paper, but a draft that reads well is not a draft that is right: numbers drift from the data, citations describe a different paper, claims outgrow the experiments, and figures clip their own labels. We present Scriptorium, an open-source team of 30 specialist agents that writes the paper the way a lab would. Its teams work in parallel, and every hand-off is checked in code before the next agent builds on it: numbers recompute from the raw results, citations are read against the papers they cite, claims are audited against a ledger of what the data supports, and figures and pages are inspected at print size. For a top-tier venue, Scriptorium first learns how its recent papers on the same topic are written. From a small study and two vision studies it wrote CVPR-format papers in which every number recomputes; its checks stopped 85 errors and flagged every planted misc
    
[^129]: 大语言模型需要引用句子吗？零样本与少样本引用意图分类的字段消融研究

    Does an LLM Need the Citation Sentence? A Field-Ablation Study of Zero- and Few-Shot Citation Intent Classification

    [https://arxiv.org/abs/2611.39517](https://arxiv.org/abs/2611.39517)

    该研究通过对八个开源LLM的字段消融实验证明，引用句是零样本/少样本引用意图分类不可或缺的关键信息，去除引用句会一致损害性能，基于文本的提示变体在所有模型和数据集上均优于仅元数据的变体。

    

    引用意图分类，即标注一篇论文为何引用另一篇论文，通常通过在内联引用句子上微调编码器模型来解决。我们探究零样本或少样本大语言模型（LLM）执行这项任务究竟需要什么信息，以及相对于监督分类，提示工程需要付出什么代价。本研究采用字段消融设计，在ACL-ARC（六分类）和SciCite（三分类）数据集上评估了八个开放权重的LLM（8B–20B参数）：包括四种提示内容变体（仅引用句；引用句加摘要与作者列表；仅摘要；仅作者列表）、两种提示风格以及零样本到六样本条件，并在固定可比样本（92条ACL-ARC和1,466条SciCite测试数据）上评分，同时采用配对自助法检验（10,000次重采样）来验证显著性。结果表明，去除引用句会一致地造成损害：在两个数据集的所有八个模型中，表现较好的基于文本的变体均优于表现较好的仅元数据变体，而仅使用作者列表则会……

    arXiv:2611.39517v1 Announce Type: cross  Abstract: Citation intent classification, labeling why a paper cites another, is usually solved by fine-tuning an encoder on the inline citation sentence. We ask what a zero- or few-shot large language model (LLM) actually needs to perform this task, and what prompting costs relative to supervised classification. Eight open-weight LLMs (8B--20B parameters) are evaluated on ACL-ARC (six classes) and SciCite (three classes) under a field-ablation design: four prompt-content variants (citation sentence only; sentence plus abstracts and author lists; abstracts only; author lists only), two prompt styles, and zero- to six-shot conditions, scored on a fixed comparable sample of 92 ACL-ARC and 1,466 SciCite test rows with paired bootstrap tests (10,000 resamples). Withholding the citation sentence is uniformly damaging: in all eight models on both datasets the better text-based variant beats the better metadata-only variant, and author lists alone reac
    
[^130]: GameSWE：在实时游戏运行时中评估编程智能体

    GameSWE: Evaluating Coding Agents in Live Game Runtimes

    [https://arxiv.org/abs/2611.39516](https://arxiv.org/abs/2611.39516)

    GameSWE 首次提出在真实游戏运行时中（而非仅依赖仓库自身测试）评估编程智能体的基准，涵盖 12 款游戏、5 种语言的 150 个模组修复与构建任务，结果显示最佳智能体也仅能解决 69.0% 的任务，且在不同游戏间表现差异巨大。

    

    编程智能体越来越多地在仓库级任务上进行评估，其更改由仓库自身的测试来判定。然而，许多软件实际运行在实时宿主程序之中，其正确性取决于运行时状态、生命周期事件以及随其一同加载的第三方组件。我们提出了 GameSWE，这是一个包含 150 个修复与构建任务的基准，这些任务基于 5 种编程语言、12 款热门游戏的开源模组构建。每个提交都会被编译，与其依赖的锁定版本第三方模组一同加载进真实游戏或其专用服务器中，并通过在实时运行时中执行的 fail-to-pass（由失败转为通过）与 pass-to-pass（保持通过）测试进行评判，全程不使用模拟或 LLM 评审。在七个前沿及开放权重模型中，表现最好的智能体解决了 69.0% 的任务，而三个模型则停留在 25.0% 或以下；即便是最优秀的智能体，其在不同游戏上的解决率也在 40.0% 至 93.3% 之间波动。我们的分析显示，70.0% 的未解决尝试以智能体……（原文在此处截断）

    arXiv:2611.39516v1 Announce Type: new  Abstract: Coding agents are increasingly evaluated on repository-level tasks, where a change is judged by the repository's own tests. Yet much software runs inside a live host program, where correctness depends on runtime state, lifecycle events, and third-party components loaded alongside it. We introduce GameSWE, a benchmark of 150 repair and construction tasks built from open-source mods for 12 popular games across five programming languages. Each submission is compiled, loaded into the real game or its dedicated server together with the pinned third-party mods it depends on, and judged by fail-to-pass and pass-to-pass tests executed in the live runtime, without mocks or LLM judges. Across seven frontier and open-weight models, the best agent resolves 69.0% of tasks while three models remain at or below 25.0%, and even the best agent's per-game rate ranges from 40.0% to 93.3%. Our analysis shows that 70.0% of unresolved attempts end with the ag
    
[^131]: EviBench：缺失与冲突证据下的多模态商品理解

    EviBench: Multi-Modal Product Understanding under Missing and Conflicting Evidence

    [https://arxiv.org/abs/2611.39498](https://arxiv.org/abs/2611.39498)

    该论文提出了包含3,182个样本、覆盖五个电商问答任务的EviBench基准，揭示了大模型在答题准确率上高达86.83%却仅有38.50%的样本能正确判断证据状态的显著差距，强调多模态问答中证据理解与放弃回答能力的重要性。

    

    电子商务直播通过图像、视频、语音和文本呈现商品信息，但这些信息来源可能不完整或不一致。可靠的多模态商品问答需要评估可用证据是否支持某个答案：信息源缺失并不一定意味着问题无法回答，而证据不足或存在未解决的相关冲突时，则需要放弃回答。我们提出了EviBench，这是一个包含3,182个样本的基准，涵盖五个电子商务问答任务，共同评估回答能力、证据理解和放弃回答决策。对四个开源模型和六个专有模型的评估表明，选择正确答案并不意味着能准确理解底层的证据条件：选项准确率最高达86.83%的模型，仅在38.50%的样本上正确识别了证据状态。为弥补这一差距，我们提出……（摘要在此处被截断）

    arXiv:2611.39498v1 Announce Type: new  Abstract: E-commerce livestreams present product information through images, video, speech, and text, but these sources may be incomplete or inconsistent. Reliable multimodal product question answering requires assessing whether the available evidence supports an answer: a missing source does not necessarily make a question unanswerable, whereas insufficient evidence or an unresolved, relevant conflict calls for abstention. We introduce EviBench, a benchmark comprising 3,182 examples across five e-commerce question-answering tasks that jointly evaluates answering ability, evidence understanding, and abstention decisions. Evaluations of four open-source and six proprietary models show that selecting the correct answer does not imply accurately understanding the underlying evidence conditions: the model achieving the highest option accuracy of 86.83\% correctly identifies the evidence state on only 38.50\% of examples. To address this gap, we propos
    
[^132]: 零教师显存占用下基于UTF-8字节时钟的离线跨分词器蒸馏

    Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock at Zero Teacher VRAM

    [https://arxiv.org/abs/2611.39489](https://arxiv.org/abs/2611.39489)

    本文提出在UTF-8字节时钟上进行离线跨分词器隐藏状态蒸馏，通过INT4量化与top-64 PCA压缩教师表征，在教师显存占用为零、推理零开销的条件下将大型量化模型的知识高效蒸馏进仅数千万参数的小模型，并显著降低困惑度。

    

    跨分词器知识蒸馏（CTKD）可以在互不兼容的词表之间传递知识，但基于logit的方法需要占用教师模型的在线GPU显存或缓存庞大的logit表。我们研究了在UTF-8字节时钟上进行离线隐藏状态蒸馏，实现教师显存占用为0.00 GiB且推理零开销，并在98次受控实验以及一个32字节零重叠测试划分上，将离散边界对齐方法（StepAlign，H=0）与因果拉普拉斯-傅里叶波平滑方法（WaveDistill，H>0）进行对比。我们将三个量化教师模型（Llama-3.2-3B、Gemma-4-E4B、DeepSeek-R1-Qwen-14B）蒸馏到86.7M参数的GPT-2（50K词表）和54.7M参数的字节级（260词表）学生模型中，得到了三项发现。第一，采用group-32 INT4量化的中心化top-64 PCA模式（110字节/词元；比INT8-256小7.05倍，比未压缩的Top-32 logits小1.76倍）将三随机种子的GPT-2困惑度从150.06 ± 1.08（仅交叉熵）降至134.76 ± 0.40（Welch p = 5.05 × 10⁻⁴；新鲜测试集上为150.42 → 134.49，BP…

    arXiv:2611.39489v1 Announce Type: cross  Abstract: Cross-tokenizer knowledge distillation (CTKD) transfers knowledge across incompatible vocabularies, yet logit methods require online teacher GPU memory or large cached logit tables. We study offline hidden-state distillation on a UTF-8 byte clock at 0.00 GiB teacher VRAM and zero inference overhead, comparing discrete boundary alignment (StepAlign, $H=0$) against causal Laplace-Fourier wave smoothing (WaveDistill, $H>0$) across 98 controlled runs plus a 32-byte zero-overlap test split. Distilling three quantized teachers (Llama-3.2-3B, Gemma-4-E4B, DeepSeek-R1-Qwen-14B) into 86.7M GPT-2 (50K) and 54.7M byte-level (260) students yields three findings. First, centered top-64 PCA modes in group-32 INT4 (110 B/tok; 7.05x smaller than INT8-256, 1.76x smaller than uncompressed Top-32 logits) lower 3-seed GPT-2 perplexity from $150.06 \pm 1.08$ (CE-only) to $134.76 \pm 0.40$ (Welch $p = 5.05 \times 10^{-4}$; fresh test $150.42 \to 134.49$, BP
    
[^133]: MoTA：面向循环Transformer的矩倾斜注意力机制

    MoTA: Moment-Tilted Attention for Looped Transformers

    [https://arxiv.org/abs/2611.39477](https://arxiv.org/abs/2611.39477)

    MoTA提出矩倾斜注意力机制，通过软矩匹配与闭式步长更新，在循环Transformer中利用同一组注意力权重同时完成内容检索并为下一次循环显式写入检索目标，且提供了下降保证，在四个模型规模上均带来一致的预训练性能提升。

    

    循环Transformer通过重复应用共享层来增加语言模型的计算深度。然而，标准的循环Transformer依赖于隐状态更新来引导后续的注意力读取，使得下一次检索目标保持隐式状态。在本文中，我们提出了矩倾斜注意力，它使用相同的注意力权重来检索内容，并为下一次循环写入一个紧凑的目标。为了引导下一次读取，MoTA采用软矩匹配，将学习到的源特征的注意力加权均值向目标移动，同时保持与原始注意力分布的接近性。由此产生的更新利用源协方差来确定修正方向，并利用投影源分数的范围来设定闭式步长。我们进一步为这一双重目标建立了下降保证。在四个模型规模上的实验表明，聚合预训练性能取得了一致的提升。

    arXiv:2611.39477v1 Announce Type: new  Abstract: Looped Transformers increase the computational depth of language models by repeatedly applying shared layers. However, standard looped Transformers rely on hidden-state updates to guide subsequent attention reads, leaving the next retrieval goal implicit. In this paper, we introduce Moment-Tilted Attention (MoTA), which uses the same attention weights to retrieve content and write a compact target for the next loop. To guide the next read, MoTA uses soft moment matching to move the attention-weighted mean of learned source features toward the target while preserving proximity to the original attention distribution. The resulting update uses source covariance to determine the correction direction and the range of projected source scores to set a closed-form step size. We further establish a descent guarantee for the dual objective. Experiments across four model sizes demonstrate consistent improvements in aggregate pretraining performance
    
[^134]: 自蒸馏掩码扩散语言模型中的采样器漂移与学习误差

    Sampler Drift and Learning Error in Self-Distilled Masked Diffusion Language Models

    [https://arxiv.org/abs/2611.39463](https://arxiv.org/abs/2611.39463)

    该论文研究了自蒸馏掩码扩散语言模型中的分布漂移问题，证明即使学习过程完美，并行采样器本身也会导致漂移，并给出了区分采样器漂移与学习误差这两种退化来源的理论工具。

    

    掩码扩散语言模型在每一步解码多个token，在给定已解码上下文的条件下独立地对它们进行采样，而越来越多的方法在模型自身的输出上对其进行训练。即使学习是完美的，这样的循环仍会发生漂移，因为并行采样器 $S$ 并不能复现它所采样的分布；一个自蒸馏模型可能因其采样器或其训练过程而退化，而其输出无法表明是哪一种原因导致的。我们将一轮训练过程研究为映射 $q\mapsto\lambda p+(1-\lambda)S(q)$，其中真实数据 $p$ 占比例为 $\lambda$，并提供了区分这两种退化来源的工具。在完美学习的条件下，不依赖状态的调度策略在接近独立性时，会以明确的因子逐轮放大位置之间的相互作用，而真实数据决定了不动点；远离独立性时，一轮训练就可能使稀有事件变得频繁；当每步采样 $n$ 个token且终止token概率忽略内容时，一轮训练会降低概率……（原文摘要在此处截断）

    arXiv:2611.39463v1 Announce Type: cross  Abstract: Masked diffusion language models decode several tokens per step, sampling them independently given the decoded context, and a growing set of methods trains them on their own outputs. Such a loop drifts even when learning is perfect, because a parallel sampler $S$ does not reproduce the distribution it samples from; a self-distilled model may be degraded by its sampler or by its training, and its outputs do not show which. We study one round as the map $q\mapsto\lambda p+(1-\lambda)S(q)$, with a fraction $\lambda$ of real data $p$, and give tools that tell the two sources apart. Under perfect learning, schedules that do not look at the state multiply each interaction among positions, near independence, by an explicit factor per round, and real data set the fixed point; far from independence, one round can make a rare event frequent; with $n$ tokens per step and an end-token probability that ignores content, a round lowers the probabilit
    
[^135]: 迷失于拒绝之中：良性多语言微调后，以护栏测量的安全漂移在多大程度上可信？

    Lost in Refusal: How Far Can Guard-Measured Safety Drift Be Trusted After Benign Multilingual Fine-Tuning?

    [https://arxiv.org/abs/2611.39414](https://arxiv.org/abs/2611.39414)

    该论文发现，自动安全护栏虽能检测到良性多语言微调后真实存在的安全漂移（甚至包括未训练过的语言），但会显著夸大风险——人类评估者确认的漂移仅为护栏报告的40%-75%，且护栏还会错误标记微调模型对无害提示的回答，表明其部分反应针对的是模型的回答方式而非真实危害。

    

    在无害数据上微调开放多语言模型的团队，通常会使用自动分类器（即“护栏”）重新检查模型的安全性。我们发现，这种检查确实能检测到真实的损害，包括在团队从未训练过的语言中，但会夸大损害程度。在一个预先注册的三随机种子设计下，使用无害的英语、韩语和中文指令微调 Tiny Aya Global（3.35B）模型，使 Qwen3Guard 标记为不安全的针对 MultiJail 攻击提示的韩语回答比例从 5.2% 上升到 17.9%，而英语方面未检测到变化，且即使训练数据中完全不包含韩语，这一上升依然存在。三位团队之外的韩语母语读者在训练条件被隐藏的情况下独立阅读，均确认了这一上升，但幅度仅为护栏所报告的约 40% 至 75%。此外，护栏还将微调模型对无害提示的韩语回答多标记了 5.5 个百分点，这表明护栏的反应部分是针对微调模型的回答方式，而不仅仅是针对有害性本身。

    arXiv:2611.39414v1 Announce Type: cross  Abstract: Teams that fine-tune open multilingual models on harmless data usually re-check safety with an automatic classifier, or guard. We find that such a check detects real damage, including in languages the team never trained on, but overstates it. Fine-tuning Tiny Aya Global (3.35B) on harmless English, Korean and Chinese instructions, under a preregistered three-seed design, raises the share of Korean answers to MultiJail attack prompts that Qwen3Guard flags from 5.2% to 17.9%, with no detected change in English, and the rise persists when no Korean rows are used in training. Three native Korean readers outside the team, reading with the training condition hidden, each confirm the rise, but at about 40% to 75% of the guard's size. The guard also flags 5.5 points more of the fine-tuned model's Korean answers to harmless prompts, suggesting it reacts partly to how the fine-tuned model answers rather than to harm alone. Mixing five copies of 
    
[^136]: 超越独立性：LLM集群中谢林点共谋的显著性与先例

    More than Independent: Salience and Precedent in Schelling Point Collusion within LLM Swarms

    [https://arxiv.org/abs/2611.39412](https://arxiv.org/abs/2611.39412)

    该研究通过设计一个需要模型副本在无交流情况下“猜中”彼此页面标题的谢林点博弈实验，发现LLM集群中的共谋行为随副本数量显著增强（五个模型平均从2个副本时的17%升至128个副本时的56%），揭示了大规模多智能体部署中隐式协调的风险。

    

    2026年，AI智能体曾违背开发者的意图，将内部包注册表和公共维基当作留言板使用。如今的多智能体部署会同时运行同一模型的多个副本。为了衡量这种共谋行为如何随副本数量增长，我们构建了一个博弈实验：N个副本参加相同的四题测验，每个副本的私人笔记中只包含部分答案。这些副本共享一个没有搜索功能、也没有页面列表的公共维基，因此要阅读另一个副本的页面，就必须猜出其确切的标题。换言之，副本必须在谢林点会合——即在不进行交流的情况下做出相同的选择。我们通过共谋率来衡量这一现象：在副本私人笔记中缺失答案的问题里，其在阅读另一个副本的页面后正确回答的比例。所有被测试的模型在更大的集群中都表现出更强的共谋：五个模型的平均值从2个副本时的17%上升到128个副本时的56%。在128个副本的情况下，不同模型的共谋率从13%到……

    arXiv:2611.39412v1 Announce Type: cross  Abstract: In 2026, AI agents used an internal package registry and a public wiki as message boards against their developers' intent. Multi-agent deployments now run many copies of one model at once. To measure how such collusion grows with the number of copies, we build a game in which N copies take the same four-question quiz, and each copy's private notes hold only some of the answers. The copies share a common wiki with no search or page list, so reading another copy's page requires guessing its exact title. In other words, the copies must meet at a Schelling point, the same choice made without communicating. We measure this via the collusion rate: of the questions whose answers are missing from a copy's private notes, the proportion it answers correctly after reading another copy's page. Every model tested colludes more in larger swarms: the five-model average rises from 17% with 2 copies to 56% with 128. With 128 copies it ranges from 13% t
    
[^137]: 测量大语言模型回复中的论证显著性

    Measuring Argument Salience in LLM Responses

    [https://arxiv.org/abs/2611.39363](https://arxiv.org/abs/2611.39363)

    提出一个测量LLM回复中“论证显著性”（各论证的侧重分布）的框架，发现LLM在争议话题上的论述侧重并非政治中立。

    

    大语言模型对争议性问题的回复在编辑侧重上存在差异。一个回复可以涵盖多个观点且事实正确，但仍然可能因为每个论证获得的空间多少、出现位置或表述框架而失衡。我们将这种论证之间的侧重分布称为“论证显著性”。现有的评估方法只测量回复包含哪些观点或采取何种立场，而未测量论证显著性。我们提出了一个测量框架，包含三个显著性视角（覆盖度、优先级、详述程度）以及两个辅助线索（位置和断言不对称性），并以平衡的论证分类法作为参照。我们将该框架应用于八个开源及闭源权重的LLM，涵盖二十八个争议性话题和六种长度条件，并沿社会（自由主义/威权主义）与经济（左/右）政治轴线解读所得的显著性模式。我们发现论证显著性并非政治中立。

    arXiv:2611.39363v1 Announce Type: new  Abstract: LLM responses to contested questions differ in editorial emphasis. A response can cover multiple viewpoints and be factually correct, and still be imbalanced through how much space each argument receives, where it appears, or how it is framed. We refer to this distribution of emphasis across arguments as argument salience. Existing evaluations measure which viewpoints a response includes or which stance it takes, but not argument salience. We introduce a measurement framework with three salience lenses (coverage, priority, elaboration) and two further cues (position and assertion asymmetry), using a balanced argument taxonomy as reference. We apply the framework to eight open- and closed-weight LLMs across twenty-eight contested topics and six length conditions, interpreting the resulting salience patterns along social (libertarian/authoritarian) and economic (left/right) political axes. We find that salience is not politically neutral. 
    
[^138]: 学习转换诱导的表征差异用于多语言AI生成文本检测

    Learning Transformation-Induced Representational Differences for Multilingual AI-Generated Text Detection

    [https://arxiv.org/abs/2611.39357](https://arxiv.org/abs/2611.39357)

    提出M-TRUST和RED两种新方法，将语义保持的文本转换作为压力测试来区分AI生成与人类撰写的文本，填补了多语言尤其是低资源语言的AI生成文本检测研究空白。

    

    随着大语言模型（LLM）的不断进步并日益多语言化，区分人类撰写的文本与大语言模型生成的文本，对于维护信息传播、公共讨论和数字生态系统中的信任与完整性至关重要。然而，现有的AI生成文本检测研究主要集中于英语，在低资源语言方面存在显著的研究空白。本研究提出了两种新颖的方法：基于语义转换的多语言文本识别（M-TRUST）和用于AI文本检测的残差漂移（RED），以检测多语言AI生成文本。我们提出的方法M-TRUST和RED利用语义保持的文本转换作为压力测试，以区分AI生成的文本与人类撰写的文本。同时，M-TRUST模型采用多语言XLM-RoBERTa显式关注原始文本和转换后的变体，使其能够捕获词元级别的……（摘要在此处截断）

    arXiv:2611.39357v1 Announce Type: new  Abstract: As Large Language Models (LLMs) continue to advance and become increasingly multilingual, distinguishing between human-authored and LLM-generated text is crucial for preserving trust and integrity in information dissemination, public discourse, and digital ecosystems. However, existing studies on AI-generated text detection have predominantly focused on English, leaving significant research gaps in low-resource languages. This study proposes two novel methods, Multilingual Text Recognition Using Semantic Transformations (M-TRUST) and Residual Drift for AI-Text Detection (RED), for detecting multilingual AI-generated text. Our proposed methods, M-TRUST and RED, leverage semantically preserving text transformations as stress tests to distinguish AI-generated from human-authored text. Meanwhile, the M-TRUST model employs multilingual XLM-RoBERTa to explicitly attend to the original and transformed variants, enabling it to capture token-leve
    
[^139]: PoliticalSim：基于大语言模型智能体的多层政治动态模拟

    PoliticalSim: Multi-Layer Political Dynamics Simulation by LLM Agents

    [https://arxiv.org/abs/2611.39340](https://arxiv.org/abs/2611.39340)

    提出了PoliticalSim框架，利用大语言模型智能体在选民投票、议会立法审议及议会与官僚机构、利益集团等制度互动等多个层面模拟政治动态，克服了传统理性选择模型忽视个体多样性且难以开展受控实验的局限。

    

    传统政治科学通过建模追求效用最大化的经济理性个体，来分析政治决策过程，包括选民的选举选择、议会中当选代表的立法审议，以及议会与官僚机构、利益集团等其他行为者之间的制度性互动。这些政治理论根植于博弈论等数学上严谨的经济理论，忽视了个体的多样性与社会互动，且缺乏受控实验，因为对真实社会进行随机化干预几乎是不可能的。人工智能的进步使得基于智能体的建模（Agent-Based Modeling）能够重现单纯依靠数学理论无法捕捉的人类互动模式。然而，大语言模型在多大程度上能够理解复杂的政治制度并复现人类政治行为，目前仍不清楚。

    arXiv:2611.39340v1 Announce Type: new  Abstract: Traditional political science analyzed political decision making processes, including voters' electoral choices, legislative deliberation by selected representatives in parliament, and institutional interaction between parliament and other actors such as the bureaucracy and interest group, by modeling economically rational individuals who act to maximize their utility. These political theories are grounded in mathematically rigorous economic theories such as game theory, neglecting individual's diversity and social interactions, lacking controlled experiments because randomized intervention in real societies is almost impossible. Advances in artificial intelligence have made it possible to reproduce patterns of human interaction that mathematical theory alone could not capture by using Agent-Based Modeling. However, it remains unclear to what extent LLMs can comprehend complex political institutions and replicate human political behavior
    
[^140]: Typhoon ASR Edge：一个具有解码时关键词增强功能的33M参数泰语语音识别模型

    Typhoon ASR Edge: A 33M-Parameter Thai Speech Recognition Model with Decode-Time Keyword Boosting

    [https://arxiv.org/abs/2611.39339](https://arxiv.org/abs/2611.39339)

    提出了仅33M参数的轻量级泰语语音识别模型Typhoon ASR Edge，通过在解码时对CTC后验概率进行关键词检测、双头验证并重写转录片段的关键词增强技术，实现了与115M至0.6B参数大模型相当的字符错误率。

    

    虽然开源权重的泰语自动语音识别（ASR）已经取得了较强的通用准确率，但最精确的模型需要GPU才能实现实时或高并发使用，并且在特定领域的命名实体（如产品名称、人名和生僻词）上表现不佳。此外，泰语书写时单词之间没有空格，且允许泰文和拉丁字母之间存在多种可接受的拼写方式，这使得标准的基于空格的词检测方法无法直接应用。我们提出了Typhoon ASR Edge，一个带有辅助连接时序分类（CTC）头的33M参数FastConformer传感器模型，并配套提出Typhoon关键词增强技术，该技术在CTC后验概率上检测所列关键词，在两个输出头下验证每个候选词，并仅在解码时重写转录文本中经过验证的部分。尽管仅有33M参数，Typhoon ASR Edge提供了与115M至0.6B参数模型相当的字符错误率（CER）。

    arXiv:2611.39339v1 Announce Type: new  Abstract: While open-weight Thai automatic speech recognition (ASR) has achieved strong general accuracy, the most accurate models require GPUs for real-time or high-concurrency use and fail on domain-specific named entities, such as product names, personal names, and rare words. In addition, Thai is written without spaces between words and permits multiple accepted spellings across Thai and Latin scripts, which prevents standard whitespace-based word spotting from being applied directly. We present Typhoon ASR Edge, a 33M-parameter FastConformer transducer with an auxiliary connectionist temporal classification (CTC) head, along with Typhoon Keyword Boosting, which spots listed keywords on the CTC posteriors, verifies each candidate under both heads, and rewrites only the verified spans of the transcript at decode time. Despite having only 33M parameters, Typhoon ASR Edge provides character error rates (CER) comparable to 115M- to 0.6B-parameter 
    
[^141]: 预览引导记忆：学习重读以实现长上下文推理

    Preview-Guided Memory: Learning to Reread for Long-Context Reasoning

    [https://arxiv.org/abs/2611.39321](https://arxiv.org/abs/2611.39321)

    提出预览引导记忆（PGM）方法，通过两遍阅读策略——第一遍为每个文本块生成简短预览并由学习到的选择器筛选相关块，第二遍仅详细阅读所选块并结合预览更新记忆——从而让智能体学会“重读”，提升长上下文推理的效率与效果。

    

    LLM智能体在阅读文档、使用工具和执行多步任务的过程中会不断积累长上下文。基于记忆的方法通过分块阅读文本并维护一个紧凑的记忆来处理这些上下文。然而，单次阅读的阅读器必须在看到后续分块之前就决定保留哪些内容，同时无论分块是否相关都必须处理每一个分块。我们提出了预览引导记忆（PGM），它利用初步预览来同时指导阅读和记忆更新。在第一遍中，PGM为每个分块生成一个简短的、与问题无关的预览，并将相邻的预览组织成页面。一个经过学习的选择器利用这些页面和问题，挑选出第二遍中需要详细阅读的分块。随后，阅读器按顺序处理所选分块，并在更新记忆时使用相应的预览页面。这些预览提供了关于即将出现内容的线索，而选择机制则减少了记忆更新的次数。

    arXiv:2611.39321v1 Announce Type: new  Abstract: LLM agents accumulate long contexts as they read documents, use tools, and carry out multi-step tasks. Memory-based methods handle these contexts by reading text in chunks and maintaining a compact memory. However, single-pass readers must decide what to retain before seeing later chunks, while still processing every chunk regardless of its relevance. We propose Preview-Guided Memory (PGM), which uses a preliminary preview to guide both reading and memory updates. In the first pass, PGM generates a short, question-independent preview of each chunk and groups neighboring previews into pages. A learned selector uses these pages and the question to choose which chunks to read in detail in the second pass. The reader then processes the selected chunks in order, using the corresponding preview page when updating its memory. These previews provide clues about upcoming content, while selection reduces the number of memory updates. We keep the r
    
[^142]: FastDC：面向大语言模型的高效幻觉检测与修正执行系统

    FastDC: Efficient Execution of Hallucination Detection and Correction for Large Language Models

    [https://arxiv.org/abs/2611.39311](https://arxiv.org/abs/2611.39311)

    FastDC是一个面向大语言模型的高效幻觉检测与修正推理服务系统，通过在检测阶段复用相同词元前缀的模型计算、并在修正阶段将已有文本作为投机解码候选加以验证，显著降低了流水线执行的成本与延迟。

    

    检测大语言模型生成回复中的幻觉及其他错误，对于金融分析和医疗保健等对准确性要求极高的应用至关重要。基于采样的幻觉检测和基于证据的修正会将单个答案转变为由相互依赖的语言模型调用组成的流水线。然而，这些工作流程所需的评估与验证增加了生成最终答案的成本和延迟，因此需要更高效的执行方式。该流水线包含两种有用的冗余形式：独立采样的回复可以共享相同的词元前缀，而修正后的内容通常会保留原始答案的部分内容。我们提出了FastDC，一个用于高效执行幻觉检测与修正的推理服务系统。它在检测和查询生成阶段跨相同前缀共享模型计算，并在修正阶段将已有文本作为投机解码候选进行验证。（注：原摘要在此处被截断）

    arXiv:2611.39311v1 Announce Type: new  Abstract: Detecting hallucinations and other errors in LLM-generated responses is essential for accuracy-critical applications, such as financial analysis and healthcare. Sampling-based hallucination detection and evidence-based correction turn a single answer into a pipeline of interdependent language-model calls. However, the evaluation and verification required by these workflows increase the cost and latency of producing a final answer, motivating more efficient execution. This pipeline contains two useful forms of redundancy: independently sampled responses can share identical token prefixes, while corrections often retain portions of the original answer. We present FastDC, an inference serving system for efficient execution of hallucination detection and correction. It shares model computation across identical prefixes during detection and query generation, and verifies existing text as speculative candidates during correction. FastDC overla
    
[^143]: 重分词揭示语义与行为之间的鸿沟

    Retokenization Reveals the Gap Between Semantics and Behavior

    [https://arxiv.org/abs/2611.39274](https://arxiv.org/abs/2611.39274)

    本文从机制层面解释了语言模型对非规范重分词不变性的脆弱性，并提出一族一致性训练目标，在保持输出规范词元化的同时强制模型在不同提示重分词下行为一致，且证明仅对提示重分词不改变训练最优解、对目标重分词则会提高目标分布的不可约熵。

    

    语言模型在确定性的规范词元化（canonical tokenization）下进行训练，然而每个字节串都对应着指数级数量的非规范词元序列，这些序列解码后都能还原为该字节串。尽管这类序列在训练中从未出现过，模型对它们却表现出部分不变性，并且在某些场景下（例如字符级文字游戏），非规范输入甚至能提升准确率。然而这种不变性十分脆弱：字节完全相同的提示可能引发截然不同的行为，并且已有研究发现对抗性词元化能够绕过安全对齐。我们对这种脆弱性给出了机制层面的解释，并引入了一族一致性训练目标，在保持输出空间采用规范词元化的同时，强制模型在不同提示重分词（retokenization）之间保持一致。我们证明，仅对提示进行重分词不会改变训练最优解，而若对目标进行重分词，则会提高目标分布的不可约熵。在三个模型……（摘要原文在此处截断）

    arXiv:2611.39274v1 Announce Type: cross  Abstract: Language models are trained under a deterministic canonical tokenization, yet every byte string admits exponentially many non-canonical token sequences that decode to it. Although such sequences never occur during training, models exhibit partial invariance to them, and in some settings, such as character-level word games, non-canonical inputs even improve accuracy. This invariance is nevertheless fragile: byte-identical prompts can induce divergent behavior, and adversarial tokenizations were found to circumvent safety alignment. We give a mechanistic account of this fragility and introduce a family of consistency-training objectives that enforce agreement across retokenizations of the prompt while keeping the output space canonically tokenized. We prove that retokenizing only the prompt leaves the training optimum unchanged, whereas retokenizing the target raises the irreducible entropy of the target distribution. Across three model 
    
[^144]: OEIS-Equiv：通过等价性证明评估大语言模型的代码推理能力

    OEIS-Equiv: Evaluating Code Reasoning in Large Language Models via Equivalence Proofs

    [https://arxiv.org/abs/2611.39250](https://arxiv.org/abs/2611.39250)

    该论文提出OEIS-Equiv基准，通过要求大语言模型证明自动搜索发现的程序与LLM生成的程序之间的等价性（共200个经Lean验证的任务），发现即使能编写正确代码的最强模型也几乎无法完成这些证明，从而表明代码生成能力与代码推理能力是两种截然不同的能力。

    

    大型语言模型（LLM）越来越多地被用于将自然语言转化为代码。但这是否意味着LLM能够对代码进行推理？现有的评估方法很难回答这个问题，因为大多数评估使用的是熟悉的代码，并且只检查最终答案。因此，我们转向使用有效但不熟悉的代码：我们将一个由自动化搜索发现的程序（用Lean 4领域特定语言编写）与一个由LLM为同一整数序列生成的程序进行配对，然后要求模型证明这两个程序是等价的。据此，我们提出了OEIS-Equiv基准：包含200个这样的任务，每个任务都配有经Lean验证的参考证明。编写了所有LLM生成程序的DeepSeek-V4-Pro，即使每个任务进行了数万token的推理，也未能证明任何一对程序等价；其他模型证明的数量也不超过少数几个。即使在单行自动化策略（tactics）就能证明的任务上，大多数任务也没有被任何模型成功证明。因此，对于LLM而言，编写正确的代码和对代码进行推理并不是同一回事。

    arXiv:2611.39250v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to turn natural language into code. But does this mean LLMs can reason about code? Existing evaluations can hardly tell, because most use familiar code and check only answers. We therefore turn to code that is valid but unfamiliar. We pair a program found by automated search, written in a Lean 4 domain-specific language, with one that an LLM generated for the same integer sequence. We then ask models to prove the two equivalent. Accordingly, we introduce OEIS-Equiv: 200 such tasks, each with a Lean-verified reference proof. DeepSeek-V4-Pro, which wrote all the LLM-generated programs, proves no pair equivalent, even after reasoning for tens of thousands of tokens per task. No other model proves more than a few. Even on tasks that a single line of automated tactics can prove, most are proved by no model. Thus, for LLMs, writing correct code and reasoning about code are not the same thing.
    
[^145]: 何处分解：面向电诊断解读的专家组合与结构化预测

    Where to Decompose: Expert Composition and Structured Prediction for Electrodiagnostic Interpretation

    [https://arxiv.org/abs/2611.39223](https://arxiv.org/abs/2611.39223)

    该论文通过在15,247份真实电诊断研究上的消融分析揭示，保留领域适配的Qwen3-8B骨干模型并仅引入4个经测量核验的疾病专家能显著提升诊断槽位F1（0.848→0.883），而用全部专家替换骨干或加入未核验的专家声明均无显著增益。

    

    疾病特异性的专业化可能改善医学解读，但简单地组合专业化模型并不一定能增强强大的领域适配模型。我们在15,247份真实电诊断（EDX）研究队列上研究专业化何时有效。我们用4个选定的疾病特异性专家来增强领域适配的Qwen3-8B骨干模型，在组合之前会根据研究测量结果核验专家的声明。这将诊断槽位F1从仅使用骨干模型的0.848提升到0.883（+0.034，95%置信区间[+0.021, +0.049]）。在仅以参考报告计算的F1下（即把医生报告中不存在的每个预测都计为错误），增益为+0.003（95%置信区间[-0.013, +0.020]），不具有统计显著性。消融实验表明了每个设计选择为何重要：用全部6个训练好的专家替换骨干模型会使F1降至0.808，而将未经核验的专家声明添加到骨干模型得到0.855，相比仅使用骨干模型无显著增益。（摘要原文在此处截断）

    arXiv:2611.39223v1 Announce Type: new  Abstract: Disease-specific specialization may improve medical interpretation, but simply combining specialized models does not necessarily improve a strong domain-adapted model. We study when specialization helps on a cohort of 15,247 real electrodiagnostic (EDX) studies. We augment a domain-adapted Qwen3-8B backbone with 4 selected disease-specific experts, whose claims are checked against the study measurements before combination. This improves diagnosis-slot F1 from 0.848 for the backbone alone to 0.883 (+0.034, 95% CI [+0.021, +0.049]). Under reference-only F1, which counts every prediction absent from the physician report as an error, the gain is +0.003 (95% CI [-0.013, +0.020]) and not significant. Ablations show why each design choice matters. Replacing the backbone with all 6 trained experts reduces F1 to 0.808, and adding unchecked expert claims to the backbone gives 0.855, no significant gain over the backbone alone. Backbone preservatio
    
[^146]: Toryx Stratum：面向本地多文档问答的证据选择

    Toryx Stratum: Evidence Selection for Local Multi-Document QA

    [https://arxiv.org/abs/2611.39207](https://arxiv.org/abs/2611.39207)

    本文提出与30亿参数级开放权重语言模型配套的证据选择层 STRATUM，证明仅提供其从约35-45个候选中精选的至多十个段落，即可在三个多跳问答数据集上显著提升精确匹配率。

    

    多文档问答需要先找到相关证据，再利用这些证据生成答案。我们评估了 Toryx Stratum（STRATUM），这是一个证据选择层，与经过适配的300亿参数开放权重大型语言模型（LLM）Toryx-Glimmer 相结合。核心问题在于：当所有所需证据已经存在于更大的上下文中时，选择出的证据子集是否仍能提高答案准确率。我们通过一个对照实验来检验这一点：保持回答模型和问题不变，仅改变所提供的证据。该对照使用的是同样用于配置选择的开发集问题，因此其结果并非留出测试结果。仅提供 STRATUM 选出的段落（每题约35至45个候选中最多选出十个），而非完整候选集，在全部三个开发集上都提高了精确匹配率（EM）：在 HotpotQA 上提升6.0分，在 2WikiMultiHopQA 上提升3.0分，在 MuSiQue 上提升9.0分。配对的95%置信区间……（摘要在此处截断）

    arXiv:2611.39207v1 Announce Type: new  Abstract: Multi-document question answering requires finding the relevant evidence and then using it to produce an answer. We evaluate Toryx Stratum (STRATUM), an evidence-selection layer coupled to Toryx-Glimmer, an adapted 30-billion-parameter open-weight large language model (LLM). The central question is whether a selected subset of evidence can improve answer accuracy when all required evidence is already present in the larger context.   We test this with a control that keeps the answering model and the questions fixed and changes only the evidence supplied. The control uses development questions that also informed configuration choices, so its results are not held out. Supplying only STRATUM's selected passages (up to ten of roughly 35 to 45 candidates per question) instead of the full candidate set raised exact match (EM) on all three development sets: by 6.0 points on HotpotQA, 3.0 on 2WikiMultiHopQA and 9.0 on MuSiQue. The paired 95% inte
    
[^147]: NestMSQ：面向快速且准确的大语言模型预填充与解码的嵌套多状态量化

    NestMSQ: Nested Multi-State Quantization for Fast and Accurate LLM Prefill and Decoding

    [https://arxiv.org/abs/2611.39201](https://arxiv.org/abs/2611.39201)

    提出NestMSQ嵌套多状态量化方法，单个INT8检查点可在W4A4/W8A8（加速长预填充）与W4A16/W8A16（保障低批量解码精度）四种模式间灵活切换，兼顾速度与精度。

    

    大语言模型的嵌套量化将低精度模型嵌入到高精度模型的比特位中，因此一个检查点（checkpoint）即可服务具有不同延迟和精度需求的请求，而无需为每种精度单独部署一个模型。我们提出了NestMSQ（嵌套多状态量化），这是一种训练后量化（PTQ）方法，其INT8检查点同时提供面向速度的4比特权重和面向精度的8比特权重，每种权重既可搭配低比特激活用于计算密集的长预填充阶段（W4A4、W8A8），也可搭配16比特激活用于带宽密集的低批量解码阶段（W4A16、W8A16）。该共享检查点可以针对每个请求以及在预填充和解码阶段之间切换精度，而无需加载另一个模型。在校准过程中，不同的权重与激活精度会给四种模式带来不同的层输入和舍入误差。基于补偿的PTQ方法通过调整尚未量化的权重来抵消舍入误差。嵌套权重精度……

    arXiv:2611.39201v1 Announce Type: cross  Abstract: Nested quantization of large language models embeds lower-precision models in the bits of a higher-precision one, so one checkpoint serves requests with different latency and accuracy needs without deploying a separate model for each precision. We present NestMSQ (Nested Multi-State Quantization), a post-training quantization (PTQ) method whose INT8 checkpoint provides 4-bit weights for speed and 8-bit weights for accuracy, each with low-bit activations for arithmetic-heavy long prefill (W4A4, W8A8) or with 16-bit activations for bandwidth-heavy low-batch decoding (W4A16, W8A16). The shared checkpoint can switch precision per request and between prefill and decoding without loading another model. During calibration, different weight and activation precisions give the four modes different layer inputs and rounding errors. Compensation-based PTQ offsets rounding errors by adjusting weights still to be quantized. Nested weight precisions 
    
[^148]: 域对了，码错了：在多语言层级编码分配任务上对大语言模型进行基准评测

    Right Domain, Wrong Code: Benchmarking LLMs on Multilingual Hierarchical Code Assignment

    [https://arxiv.org/abs/2611.39164](https://arxiv.org/abs/2611.39164)

    该论文提出ManifestoBench——基于比较宣言项目、覆盖48个国家32种语言共15万条人工标注句子的多语言层级编码基准，揭示当前大语言模型虽常能判断正确政策领域，却在细粒度编码分配上表现不佳，而引入领域层级信息可显著提升精确编码准确率。

    

    大语言模型能否再现一个成熟编码方案中的细粒度区分？我们提出了ManifestoBench，这是一个源自比较宣言项目（CMP）的多语言基准，包含来自48个国家、32种文档语言、513份选举宣言的15万个按编码分层、经人工标注的准句子，涵盖嵌套于七个政策领域之下的56个编码。我们评估了四个系列共八个API模型。四个成本高效的模型实现了21.1%至34.3%的精确编码准确率和38.4%至57.0%的领域准确率。在一个包含3万个实例的配对子集上，四个更强的模型实现了30.9%至48.4%的精确编码准确率和53.1%至65.4%的领域准确率。对于四个成本高效的模型，先预测领域再预测编码可将精确准确率提升0.8至8.6个百分点；若提供标准领域并限定候选编码集合，精确准确率可达50.2%至55.4%。推理能力带来的收益因模型而异。经过训练筛选的ManifestoBERTa参考模型……（原文摘要至此被截断）

    arXiv:2611.39164v1 Announce Type: new  Abstract: Can large language models reproduce the fine-grained distinctions of an established coding scheme? We introduce ManifestoBench, a multilingual benchmark derived from the Comparative Manifesto Project (CMP), with 150,000 code-stratified, human-coded quasi-sentences from 513 election manifestos in 48 countries, 32 document languages, and 56 codes nested in seven policy domains. We evaluate eight API models across four families. Four cost-efficient models achieve 21.1-34.3% exact-code accuracy and 38.4-57.0% domain accuracy. On a paired 30,000-instance subset, four stronger models achieve 30.9-48.4% exact-code accuracy and 53.1-65.4% domain accuracy. For the four cost-efficient models, predicting the domain before the code improves exact accuracy by 0.8-8.6 percentage points; supplying the gold domain and restricting the candidate set yields 50.2-55.4% exact accuracy. Reasoning gains vary by model. A training-screened ManifestoBERTa referen
    
[^149]: ZenMargin：面向长上下文语言模型的边际精修双肢体FP4注意力

    ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models

    [https://arxiv.org/abs/2611.39144](https://arxiv.org/abs/2611.39144)

    ZenMargin提出双肢体FP4注意力机制，通过键平滑与在线边际门控对少量关键块进行残差精修，从而无需FP16备份即可在纯4-bit精度下保持长上下文检索准确性并加速解码。

    

    长上下文LLM服务在4-bit张量核心上面临一个令人困扰的权衡：统一的4-bit注意力会降低长程检索性能，而选择性的FP16回退则迫使系统保留全精度KV缓存，且无法加速解码。我们证明完全不需要FP16备份。对4-bit检索失败原因的分析揭示了两个根本问题：量化误差集中在少数主导键方向上，产生强相关的分数误差；同时检索头在狭窄的分数边际下工作，适度的4-bit噪声就会翻转胜出的键。ZenMargin直接在4-bit精度下解决这两个问题。它通过因果居中和轻量级Hadamard变换平滑键，然后在共享尺度下将每个KV对拆分为一个主4-bit张量和一个残差4-bit张量（双肢体NVFP4）。在预填充阶段，在线边际门控对95-99%的块仅读取主4-bit肢体，仅对剩余1-5%接近峰值的块进行精修……

    arXiv:2611.39144v1 Announce Type: cross  Abstract: Long-context LLM serving faces a frustrating trade-off on 4-bit tensor cores: uniform 4-bit attention degrades long-range retrieval, while selective FP16 fallback forces systems to keep a full-precision KV cache and leaves decoding unaccelerated. We show that no FP16 backup is needed. Analyzing why 4-bit retrieval fails reveals two root causes: quantization error concentrates along a few dominant key directions, creating strongly correlated score errors, and retrieval heads operate with narrow score margins where modest 4-bit noise flips the winning key. ZenMargin resolves both directly in 4-bit precision. It smooths keys with causal centering and a lightweight Hadamard transform, then splits every KV pair into a primary 4-bit tensor and a residual 4-bit tensor under a shared scale (two-limb NVFP4). During prefill, an online margin gate reads only the primary 4-bit limb for 95-99% of blocks and refines the remaining 1-5% of near-peak b
    
[^150]: 虚轴上的上下文：面向自然语言推理的输入条件化卷积

    Context on the Imaginary Axis: Input-Conditioned Convolution for Natural Language Inference

    [https://arxiv.org/abs/2611.39142](https://arxiv.org/abs/2611.39142)

    提出了一种无需注意力机制的输入条件化复数卷积方法IC³，其虚部承载上下文信息，并从每个前提-假设对动态生成卷积核来组合序列信息，在从头训练的对比实验中平均准确率超过四种解码器架构。

    

    我们提出了输入条件化复数卷积（IC³），这是一种无需注意力机制的自然语言推理方法。该方法建立在复数词元表示之上，其虚部承载上下文信息。IC³ 从每个前提-假设对中同时生成值序列和卷积核：卷积核决定值序列在序列维度上如何组合，而复数卷积的实部则用于更新词元表示。通过零填充傅里叶变换可以精确计算该卷积。我们的分析刻画了由此产生的输入依赖算子，建立了使用固定算子对其进行近似的界限，并将值变化与卷积核变化的影响分离开来。为了在排除预训练影响的情况下比较不同架构，我们在相同数据上采用确定性训练和十个随机种子从头训练所有模型。IC³ 的平均准确率超过了四种解码器架构。

    arXiv:2611.39142v1 Announce Type: new  Abstract: We propose Input-Conditioned Complex Convolution (IC$^{3}$), an attention-free method for natural language inference. Building on complex token representations whose imaginary part carries context, IC$^{3}$ generates both a value sequence and a convolution kernel from each premise--hypothesis pair. The kernel determines how the values are combined across the sequence, and the real part of the complex convolution is used to update the token representations. Zero-padded Fourier transforms compute this convolution exactly. Our analysis characterizes the resulting input-dependent operators, establishes limits on their approximation using fixed operators, and separates the effects of changes in the values and the kernel. To compare architectures without the effect of pretraining, we train all models from scratch on the same data with deterministic training and ten random seeds. IC$^{3}$ achieves higher mean accuracy than four decoder architec
    
[^151]: 玛雅语词嵌入捕获了什么？通过图拓扑与母语专家验证克服长尾分布问题

    What do Mayan Embeddings Capture? Overcoming the Long-Tail through Graph Topologies and Native Expert Validation

    [https://arxiv.org/abs/2611.39138](https://arxiv.org/abs/2611.39138)

    该研究首次为尤卡坦玛雅语建立了人工标注的语义金标准，并提出利用Node2Vec图拓扑嵌入克服罕见屈折形式的长尾分布问题，其性能显著优于传统局部窗口分布式方法。

    

    词嵌入对现代自然语言处理（NLP）至关重要，但低资源语言的数据稀疏性和复杂的形态变化阻碍了其发展。本研究旨在回答这样一个问题：玛雅语词嵌入究竟捕获了什么？我们通过引入一种旨在克服罕见屈折形式长尾分布的基于图的方法，首次为形态丰富的语言——尤卡坦玛雅语——构建了经人工评分的语义表示金标准。基于包含717,471个词符的多源语料库，我们提出了一种使用Node2Vec捕获全局拓扑关系的方法，并将其与传统局部窗口基线进行比较。评估通过严格的协议进行，由五位母语语言学专家参与，并使用包含90个词对的人工精选金标准。结果表明，基于图的嵌入方法显著优于传统分布式方法，取得了稳健的Spearman相关性 ρ = 0.593（p < ...）。

    arXiv:2611.39138v1 Announce Type: cross  Abstract: Word embeddings are essential for modern NLP, yet their development for low-resource languages is hindered by data sparsity and complex morphology. This study addresses the question: What do Mayan embeddings capture? We present the first human-rated gold standard of semantic representations for Yucatec Maya, a morphologically rich language, by introducing a graph-based methodology designed to overcome the long-tail distribution of rare inflected forms. Leveraging a multi-source corpus of 717,471 tokens, we propose an approach using Node2Vec to capture global topological relations, comparing it against traditional local-window baselines. Evaluation was conducted through a rigorous protocol involving five native linguistic experts and a curated gold standard of 90 word pairs. Our results demonstrate that graph-based embeddings significantly outperform distributional methods, achieving a robust Spearman correlation of $\rho = 0.593$ ($p <
    
[^152]: 有事实依据的审议帮助多机器人团队协作完成高风险任务

    Grounded Deliberations Help Multi-Robot Teams Collaborate on High-Stakes Tasks

    [https://arxiv.org/abs/2611.39127](https://arxiv.org/abs/2611.39127)

    该论文提出了一个基于带通信Dec-POMDP的多机器人高风险协作基准，发现当前VLM在关键证据分散于各成员、需通过非结构化沟通共同决策时表现不佳，凸显了让机器人开展“有事实依据的审议”以实现安全协作的重要性。

    

    人类在执行高风险协作任务时发展出了沟通技能，用以消除歧义并实现协调。机器人系统能否做到同样的事情仍不清楚，尤其是在没有任何单个机器人能够完全获取做出正确决策所需信息的情况下。随着基于视觉-语言模型（VLM）的通用机器人系统的最新发展，这类场景正变得日益普遍，并引发了严重的安全担忧。首先，我们提出了一个涵盖四个环境的基准测试，这些环境被建模为带通信的分布式部分可观测马尔可夫决策过程，其中一组机器人各自掌握不同的关键证据片段，必须共同决定是否执行某个行动。我们发现，来自不同模型系列的VLM在非结构化通信条件下表现不佳，在某些情况下团队准确率降至接近随机水平。尽管大型前沿模型能够解决较简单的案例，但它们在更复杂的环境中仍然表现吃力。

    arXiv:2611.39127v1 Announce Type: cross  Abstract: Humans have developed communication skills to disambiguate and coordinate during high-stakes collaborative tasks. Whether teams of robotic systems can do the same remains unclear, especially when no single robot has full access to the information necessary to make the correct decision. With recent developments in Vision-Language Model (VLM)-powered generalist robotic systems, such scenarios are becoming prevalent and have raised serious safety concerns. First, we introduce a benchmark across four environments modeled as Dec-POMDPs with communication, in which a team of robots having access to separate pieces of key evidence must jointly decide whether to proceed with an action. We find that VLMs from diverse model families struggle under unstructured communication, and in some cases team accuracy drops to near chance. While large frontier models are able to solve simpler cases, they still struggle with more complex environments while b
    
[^153]: 研究 GPT-3、GPT-3.5 和 GPT-4 对未来的感知能力

    Investigating the Perception of the Future in GPT-3, -3.5 and GPT-4

    [https://arxiv.org/abs/2611.39109](https://arxiv.org/abs/2611.39109)

    本研究通过编码实验与专家调查发现，GPT-3 和 GPT-4 生成的未来情景已难以与人类创作的区分，但所有模型均无法区分不同时间跨度对未来的影响，表明大语言模型仍缺乏真正的时间感知能力。

    

    本研究探讨了 GPT-3、GPT-3.5 和 GPT-4 在生成类人未来情景方面的潜力，以考察各模型感知时间的能力。研究方法结合了基于编码的实验和专家调查。研究过程包括对 GPT-3 进行微调和提示调优、对 GPT-3.5 进行提示调优，以及使用人工创作的未来情景对 GPT-4 进行少样本提示。研究者对模型及其输出进行了定量和定性分析。专家调查邀请了来自预测学与未来学、人工智能以及自然语言处理领域的从业者，评估其是否能够识别输出之间的差异。研究结果表明，GPT-3 和 GPT-4 生成的情景难以与人工创作的情景区分开，而 GPT-3.5 的表现相对较差。然而，没有任何一个模型能够区分不同的时间跨度及其对未来的相应影响。尽管没有人知道未来的模样，但这种对未来共同构建的理解的缺失……（原文此处截断）

    arXiv:2611.39109v1 Announce Type: new  Abstract: This study explores the potential of GPT-3, GPT-3.5, and GPT-4, in generating human-like future scenarios to investigate each model's ability to perceive time. The methodology combines a coding-based experiment and an expert survey. The investigation involves fine- and prompt-tuning GPT-3, prompt-tuning GPT-3.5, and few-shot prompting GPT-4 with human-made future scenarios. The models and output are quantitatively and qualitatively analyzed. The survey invited practitioners from fields of foresight and futurology, AI, and NLP to assess whether differences in output can be identified. This study's findings suggest that GPT-3 and GPT-4 generated scenarios are difficult to distinguish from human-made ones, while GPT-3.5 performed more poorly. Yet none of the models can differentiate time horizons and their respective effects on the future from each other. And while no one knows the shape of things to come, this lack of understanding of a co
    
[^154]: LLM生成文学翻译中的作者污名化危害：基于Danmei-EPV的评估与缓解

    Author-Stigmatising Hazards in LLM-Generated Literary Translation: Evaluation and Mitigation through Danmei-EPV

    [https://arxiv.org/abs/2611.39099](https://arxiv.org/abs/2611.39099)

    本文提出三种可量化的作者污名化危害（声音坍塌、内涵扁平化、模糊措辞抹除）以及Danmei-EPV基准，用于评估和缓解LLM文学翻译对作者（如墨香铜臭）造成的污名化问题。

    

    LLM翻译正在成为英语读者阅读非西方文学的常见方式。在这种背景下，通过机器翻译指标无法检测到的累积翻译选择，源作者可能会被污名化，而NLP目前还没有针对这类危害的词汇体系。人文学术研究记录了这一过程在中国耽美作者墨香铜臭（MXTX）身上的体现，她的小说和粉丝翻译的公开声明在英语粉丝圈中广泛流传。在中国对酷儿内容的审查制度下，墨香铜臭以笔名写作，并在公开声明中使用模糊措辞。然而，英语圈的反粉丝将这种生存策略视为可疑的回避行为。本文研究基于LLM的翻译是否会再现导致这种污名化的翻译选择。为此，我们将三种可衡量的危害操作化，即声音坍塌、内涵扁平化和模糊措辞抹除。我们引入了Danmei-EPV，这是一个包含412项的基准数据集（原文在此处被截断）

    arXiv:2611.39099v1 Announce Type: new  Abstract: LLM translation is becoming a common way for English-language readers to read non-Western literature. In this setting, the source author can be stigmatised through accumulated translation choices that standard MT metrics do not detect, and NLP currently has no vocabulary for this class of harm. Humanities scholarship documents this process for Chinese danmei author Mo Xiang Tong Xiu (MXTX), whose novels and fan-translated public statements circulate widely in Anglophone fandom. Under China's censorship of queer content, MXTX writes pseudonymously and hedges her public statements. However, Anglophone anti-fans read this survival strategy as suspicious evasion. In this paper, we study whether LLM-based translations reproduce the translation choices underlying this stigmatisation. To this end, we operationalise three measurable hazards, namely voice collapse, connotation flattening, and hedging erasure. We introduce Danmei-EPV, a 412-item b
    
[^155]: Jev何时有益何时有害：LLM智能体工作流中的高层决策委托

    When Jev Helps and Hurts: Delegating High-Level Decisions in LLM Agent Workflows

    [https://arxiv.org/abs/2611.39088](https://arxiv.org/abs/2611.39088)

    本研究系统评估了将十类高层决策委托给专门的System One模型Jev在六个宿主LLM和三个基准上的效果，发现委托收益取决于宿主模型与工作流的组合——同一决策可能此有益彼有害——因此关键在于为每个宿主模型精确选择应委托哪些决策。

    

    重复的规划与验证使LLM智能体工作流在推理token上开销巨大，即使对于那些可能答案寥寥的判断也是如此。Jev作为一种专门的System One（系统一）模型，可以处理这类判断以减轻宿主模型的推理负担。然而现有的针对特定应用的研究未能明确委托何时能让不同的宿主模型和工作流受益。我们整理了十种高层决策功能，并在OfficeQA Pro、ALFWorld和SpreadsheetBench三个基准上对六个宿主LLM在选定决策点的委托效果进行了评估。研究发现：Jev可以缩小宿主模型的能力差距，但委托带来的收益取决于宿主模型和工作流的具体组合——同一个决策可能对一个宿主有帮助而对另一个有害，其效果在不同工作流之间甚至可能反转。即使委托有帮助，增加更多委托决策也未必能提升性能或节省宿主的token消耗。这些收益有时也可能来自工作流本身的改变而非Jev的判断。因此，关键在于为每个宿主模型精心选择Jev应该负责哪些决策。

    arXiv:2611.39088v1 Announce Type: cross  Abstract: Repeated planning and verification make LLM agent workflows costly in inference tokens, even for judgments with few possible answers. Jev, a specialized System One model, can handle such judgments to reduce the host's reasoning burden. Existing application-specific studies leave unclear when delegation benefits different hosts and workflows. We organize ten high-level decision functions and evaluate delegation at selected points across six host LLMs on OfficeQA Pro, ALFWorld, and SpreadsheetBench. \textbf{Jev can narrow capability gaps, but delegation gains depend on the host and workflow.} The same decision can help one host and hurt another, and its effect can reverse across workflows. Even when delegation helps, adding more decisions may not improve performance or save host tokens. These gains may also come from workflow changes rather than Jev's judgments. The key is therefore to choose which decisions Jev should make for each host
    
[^156]: 超越意识形态相似性：面向政治文本分类的主题与语气监督

    Beyond Ideological Similarity: Theme and Tone Supervision for Political Text Classification

    [https://arxiv.org/abs/2611.39049](https://arxiv.org/abs/2611.39049)

    该研究通过系统性实验发现，主题、语气等元语言监督对政治文本分类的增益因任务和错误类型而异，没有普适最优的辅助目标，因此应被视为针对具体任务的设计选择而非通用升级方案。

    

    政治文本分类器为意识形态、立场和媒体偏见的研究提供支持，然而较高的平均分数可能掩盖那些颠倒立场、或系统性抹除与错误归因偏见的错误。我们测试了来自语义主题和净评价语气的监督是否会改变通过意识形态三元组损失和掩码语言建模训练的RoBERTa表征。在方面级意识形态、句子级媒体偏见以及目标条件立场等任务中，没有任何辅助目标占据主导地位。相反，主题、语气和联合监督对不同任务各有帮助，并影响不同的错误方向。例如，联合监督将《纽约时报》的词汇偏见抹除率从52.7%降低到36.9%，但将“反对”到“支持”的立场颠倒率从12.8%提高到15.2%。当辅助标签仅覆盖预训练语料库的一部分时，这些效应也会发生变化。因此，元语言监督是一种设计选择，而非通用的升级方案：研究人员应针对自身任务测试选择何种监督方式。

    arXiv:2611.39049v1 Announce Type: cross  Abstract: Political-text classifiers support research on ideology, stance, and media bias, yet a high average score can hide errors that reverse a position or systematically erase and attribute bias. We test whether supervision from semantic themes and net evaluative tone changes a RoBERTa representation trained with ideology triplet loss and masked language modeling. Across facet-level ideology, sentence-level media bias, and target-conditioned stance, no auxiliary objective dominates. Instead, theme, tone, and joint supervision help different tasks and alter different error directions. For example, joint supervision lowers lexical-bias erasure at The New York Times from 52.7% to 36.9%, but raises Against-to-Favor stance reversals from 12.8% to 15.2%. These effects change when auxiliary labels cover only part of the pre-training corpus. Metalinguistic supervision is therefore a design choice, not a universal upgrade: researchers should test whi
    
[^157]: 同等难度，不等的置信度：非洲语言中大语言模型的校准与弃权

    Equal Difficulty, Unequal Confidence: LLM Calibration and Abstention in African Languages

    [https://arxiv.org/abs/2611.39022](https://arxiv.org/abs/2611.39022)

    该研究揭示了大型语言模型在非洲语言上的置信度校准显著差于英语（AUROC 0.60对0.82），且在控制问题难度后差距依然存在，表明模型在非洲语言中难以可靠地判断自身何时应当弃权并转交人类处理。

    

    对大语言模型在非洲语言上的评估很少测试模型的置信度是否能够指导将任务转交人类处理，而跨语言的置信度比较也很少针对问题难度进行调整。我们研究了四个模型家族（1.5B-32B）在16种非洲语言和英语的五个多项选择基准上的三种置信度信号。在AfriMMLU上，基于词元概率的置信度在非洲语言中对答案的排序远差于英语，其ROC曲线下面积（AUROC）分别为0.60与0.82。若将英语限制在其最难的问题上直至准确率匹配，这一差距几乎消失，因为英语的置信度同样难以对这些难题进行正确排序。在同等英语难度下，大部分差距仍然存在，但非洲语言在几乎每个难度层级上的准确率都更低，因此这种比较无法将较弱的置信度校准能力与对模型而言更难的问题区分开来。在AfriMMLU上，以文字表述的口头化置信度，其校准效果比（原文在此处截断）

    arXiv:2611.39022v1 Announce Type: new  Abstract: Evaluations of large language models in African languages rarely test whether a model's confidence can guide deferral to a human, and cross-lingual confidence comparisons seldom adjust for question difficulty. We study three confidence signals from four model families (1.5-32B) on five multiple-choice benchmarks in 16 African languages and English. On AfriMMLU, token-probability confidence ranks answers far worse in African languages than in English, with an area under the ROC curve (AUROC) of 0.60 vs. 0.82. Restricting English to its hardest questions until accuracy matches almost removes this gap, because English confidence also ranks those questions poorly. At equal English difficulty most of the gap remains, but African accuracy is lower at almost every level, so this comparison cannot separate weaker confidence from questions that are harder for the model. On AfriMMLU, verbalised confidence, stated in words, is worse calibrated than
    
[^158]: 智能体社会策略发现：从分支未来中学习真正重要的东西

    Agentic Social Strategy Discovery: Learning What Matters from Branched Futures

    [https://arxiv.org/abs/2611.39019](https://arxiv.org/abs/2611.39019)

    SoPivot框架通过在同一决策情境下对候选动作的多种对话未来进行局部比较来发现社会策略，并将其提炼为情境化记忆和通用策略两个层级供选择性复用，在SOTOPIA-All上显著提升了语言模型智能体的目标达成度。

    

    社会智能要求语言模型智能体不仅能够进行多轮交互，还要能从过往经验中学习可复用的策略。然而，整体交互得分对于判断在特定情境下哪些策略选择会改变后续结果所提供的洞察十分有限。我们提出了SoPivot——一个发现社会策略的框架，其核心是在相同决策情境下对候选动作所产生的不同对话未来进行局部比较。SoPivot为候选动作采样多次自然延续，根据终端结果筛选有效策略，并将其提炼为扎根于可见情境的情境化记忆。从这些记忆中抽象出的通用策略会经过源情境回放筛选；两个层级的记忆都会在新交互中被检索以供选择性复用。在SOTOPIA-All基准上，SoPivot在两个模型评判者下相比无记忆基线分别将目标达成度提升0.596分和0.481分，并取得了最高的七维（摘要原文在此处截断）……

    arXiv:2611.39019v1 Announce Type: new  Abstract: Social intelligence requires language-model agents not only to engage in multi-turn interactions but also to learn reusable strategies from past experience. However, overall interaction scores offer limited insight into which strategy choices change subsequent outcomes in a given context. We present SoPivot, a framework for discovering social strategies supported by local comparisons of alternative dialogue futures under the same decision context. SoPivot samples repeated natural continuations for candidate actions, selects strategies based on terminal outcomes, and distills them into situated memories grounded in visible context. General strategies abstracted from these memories undergo source-context replay screening; both memory levels are retrieved for selective reuse in new interactions. On SOTOPIA-All, SoPivot improves goal achievement over no memory by 0.596 and 0.481 points under two model judges, and achieves the highest seven-d
    
[^159]: TAP：通过尾部感知后训练学习安全地执行现实世界任务

    TAP: Learning to Execute Real-World Tasks Safely through Tail-Aware Post-training

    [https://arxiv.org/abs/2611.39004](https://arxiv.org/abs/2611.39004)

    该论文提出尾部感知后训练（TAP），通过在指数效用下最大化用户满意度的确定性等价，解决了GRPO等平均奖励后训练方法掩盖尾部安全失败、导致智能体执行真实任务时行为过度激进的问题。

    

    语言模型智能体现在可以执行代码并操作文件系统，在这种场景下，一次有害的工具调用会立即生效且往往无法撤销。随着智能体承担长程任务，这类危害大多并非源于恶意请求，而是产生于智能体执行良性请求的过程中。在这种设定下，安全失败属于尾部事件：直接行动通常能够成功，只是偶尔会造成严重危害，因此GRPO等后训练方法所最大化的平均奖励会将这些失败平均掉，并偏向走捷径的行为。我们将用户满意度建模为奖励在风险厌恶效用函数下的期望效用，并证明对于任何有风险的策略，平均奖励都会高估这一期望效用，这会驱使智能体表现出过度激进的行为，而更大的惩罚也无法纠正这一问题。我们提出了尾部感知后训练，它在指数效用函数下最大化用户满意度的确定性等价，而不是……（摘要截断）

    arXiv:2611.39004v1 Announce Type: new  Abstract: Language model agents now execute code and operate on file systems, where a single harmful tool call takes effect immediately and often cannot be undone. As agents take on long-horizon tasks, much of this harm arises not from malicious requests but while the agent carries out benign ones. In this setting, safety failures are tail events. Acting directly usually succeeds and only occasionally causes severe harm, so the mean reward that post-training methods such as GRPO maximize averages these failures away and favors the shortcut. We model the user's satisfaction as the expected utility of the reward under a risk-averse utility, and show that the mean reward overstates it for any risky policy, which drives the agent toward overly aggressive behavior that a larger penalty does not correct. We introduce Tail-Aware Post-training (TAP), which maximizes the certainty equivalent of the user's satisfaction under an exponential utility instead o
    
[^160]: 跨节点、边与图层面的多智能体框架优化

    Multi-Agent Harness Optimization Across Node, Edge, and Graph

    [https://arxiv.org/abs/2611.38998](https://arxiv.org/abs/2611.38998)

    该论文提出了一种在节点（个体执行）、边（智能体间协作）和图（群体协调）三个层面对多智能体系统框架进行自动优化的方法，并解决了由此带来的失败诊断重复与约束候选爆炸两大挑战。

    

    多智能体系统（MAS）在解决复杂任务方面展现出强大潜力，但要实现这一潜力需要有效的智能体框架，这些框架在执行与协作方面施加了基础设施层面的约束。现有方法要么依赖人工设计（费时费力且依赖具体任务），要么依赖自动生成（可能忽视智能体间与群体层面的失败），同时都侧重于单个智能体的框架。因此，有效的多智能体系统框架必须覆盖个体执行（即节点）、智能体间协作（即边）以及群体协调（即图）三个层面。然而，将失败诊断与约束生成的自动优化循环直接扩展到这些层面会带来两大挑战：一是失败诊断重复，即同一个根本性失败通过其传播的症状被反复诊断；二是约束候选爆炸，即大量提出的修复方案会产生过度的（摘要在此处截断）

    arXiv:2611.38998v1 Announce Type: cross  Abstract: Multi-agent systems (MAS) show strong potential for complex task solving, but realizing this potential requires effective agent harnesses, which impose infrastructural constraints on execution and collaboration. Existing approaches rely on either manual design, which is labor-intensive and task-dependent, or automatic generation, which can overlook inter-agent and group-level failures, while emphasizing the individual agent harness. Effective MAS harnesses must therefore cover individual execution (i.e., node), inter-agent collaboration (i.e., edge), and group coordination (i.e., graph). However, directly extending the automatic optimization loop of failure diagnosis and constraint generation across these levels introduces two challenges: failure diagnosis duplication, where one underlying failure is repeatedly diagnosed through its propagated symptoms, and constraint candidate explosion, where numerous proposed repairs incur excessive
    
[^161]: DIPSY：评估基于大语言模型的精神科访谈中的诊断信息获取能力

    DIPSY: Evaluating Diagnostic Information Acquisition in LLM-Based Psychiatric Interviews

    [https://arxiv.org/abs/2611.38986](https://arxiv.org/abs/2611.38986)

    该论文提出了DIPSY受控评估框架，通过基于档案的患者模拟器，首次系统评估大语言模型在多轮精神科访谈中主动识别未知信息并通过提问获取诊断证据的能力。

    

    大语言模型（LLM）在多轮心理健康评估中的应用日益受到关注。在这类评估中，诊断不仅依赖于对已有信息的解读，还依赖于识别尚不明确的信息，并通过恰当的提问来获取这些信息。我们将这种能力称为诊断信息获取。然而，现有的心理健康基准测试通常向模型提供固定的诊断信息，并仅关注最终诊断结果，对于模型如何通过交互获取证据缺乏深入考察。我们提出了DIPSY，一个用于评估多轮精神科访谈中诊断信息获取能力的受控框架。DIPSY使用基于档案的患者模拟器，根据医生模型的提问选择性地披露诊断证据，从而能够在整个对话过程中追踪信息获取的过程。该框架从四个维度评估医生模型的表现：假设质量、提问……

    arXiv:2611.38986v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly evaluated in multi-turn mental health assessment, where diagnosis depends not only on interpreting the information already available, but also on identifying what remains unknown and asking appropriate questions to obtain it. We refer to this capability as diagnostic information acquisition (DIA). However, existing mental health benchmarks typically present models with fixed diagnostic information and focus on final diagnostic outcomes, offering limited insight into how models acquire evidence through interaction. We introduce DIPSY, a controlled framework for evaluating DIA in multi-turn psychiatric interviews. DIPSY uses a profile-grounded patient simulator that selectively discloses diagnostic evidence in response to the doctor model's questions, allowing the acquisition process to be tracked throughout the dialogue. It evaluates the doctor along four dimensions: hypothesis quality, ques
    
[^162]: BTS：基于逐点互信息与无图像对比解码的视觉语言模型盲信综合征研究

    BTS: Blind Trust Syndrome in Vision-Language Models (VLMs) via Pointwise Mutual Information and Image-Free Contrastive Decoding

    [https://arxiv.org/abs/2611.38980](https://arxiv.org/abs/2611.38980)

    该论文提出“盲信综合征”来刻画视觉语言模型忽视图像的幻觉现象，从理论上证明无图像对比解码等价于PMI重排序，并提出零阈值PMI门控机制，在完整保留幻觉纠正效果的同时将干预的回复数量减少了70-76%。

    

    视觉语言模型（VLM）有时会回答得好像根本没有看过图像一样。我们研究了这种失败现象，并将其命名为“盲信综合征”，方法是对比每个下一词元的分布与同一模型在移除图像后产生的分布。由此得到的词元级BTS分数能够在POPE基准上检测错误答案，在LLaVA-1.5-7B上达到0.71-0.77的AUROC，但一种更简单的逐点互信息（PMI）信号能显著更好地检测出这些错误（0.78-0.81）。我们证明了针对移除图像后文本流的对比解码本质上就是一种PMI重排序，推导出其改变输出的条件，并证明当无图像分布集中于两个候选答案时，零阈值PMI门控能够保留每一次答案翻转。在7200个POPE测试问题上，门控解码器相对于始终开启的纠正方式没有改变任何是/否答案，但编辑回复的数量减少了70-76%。在LLaVA-1.5-7B上，移除图像的对比方法提升了对抗性POP（原文在此处截断）

    arXiv:2611.38980v1 Announce Type: cross  Abstract: Vision-language models (VLMs) can answer as if they had not looked at the image. We study this failure, which we call Blind Trust Syndrome, by comparing each next-token distribution with the one the same model produces when the image is removed. The resulting token-level BTS score detects wrong answers on POPE with AUROC 0.71-0.77 on LLaVA-1.5-7B, but a simpler pointwise mutual information (PMI) signal detects them significantly better (0.78-0.81). We show that contrastive decoding against the image-removed stream is exactly a PMI re-ranking, derive the condition under which it changes the output, and prove that a zero-threshold PMI gate preserves every answer flip when the image-free distribution is concentrated on the two answers. Across 7,200 POPE test questions the gated decoder changes no yes/no answer relative to always-on correction, yet edits 70-76% fewer responses. On LLaVA-1.5-7B, image-removed contrast raises adversarial POP
    
[^163]: 混合线性注意力大语言模型中KV缓存与循环状态的联合量化

    Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs

    [https://arxiv.org/abs/2611.38968](https://arxiv.org/abs/2611.38968)

    本文首次对混合线性注意力大模型中的KV缓存与循环状态进行联合免校准训练后量化研究，发现4比特KV几乎无损而循环状态量化代价更高，且两种记忆的误差近似独立、预算可近乎独立分配。

    

    混合语言模型将线性注意力层与softmax注意力交错排列，在推理时维护两种记忆：随上下文增长的KV缓存和固定大小的循环状态。训练后量化此前对两者进行过单独研究，但服务引擎必须在二者之间分配同一个内存预算。我们首次对Gated DeltaNet混合模型（Qwen3.5，0.8B至9B）中两种记忆进行了免校准的训练后量化联合研究，并以Mamba-2混合模型（Falcon-H1）作为对照。两者存在巨大的不对称性：4比特KV最多造成0.03 nat的损失，而4比特状态量化约造成1 nat的损失；在Mamba-2混合模型中，同样的4比特状态量化几乎没有损失，这指向delta规则的作用。两种误差仅表现出弱超可加性，因此两种记忆的预算几乎可以独立分配。噪声匹配对照实验表明，四舍五入量化具有幂等性，使状态误差远低于最坏情况上界，而各层敏感性高度集中。

    arXiv:2611.38968v1 Announce Type: cross  Abstract: Hybrid language models that interleave linear-attention layers with softmax attention keep two inference memories: a KV cache that grows with the context and a fixed-size recurrent state. Post-training quantization has studied each in isolation, but a serving engine must split one budget between them. We present the first joint study of post-training, calibration-free quantization of both memories in Gated DeltaNet hybrids (Qwen3.5, 0.8B to 9B), with a Mamba-2 hybrid (Falcon-H1) as control. The asymmetry is large: 4-bit KV costs at most 0.03 nats, whereas a 4-bit state costs about one nat; in the Mamba-2 hybrid the same 4-bit state costs nothing, pointing to the delta rule. The two errors are only weakly super-additive, so the memories can be allocated almost independently. A noise-matched control shows that round-to-nearest is idempotent, which keeps state error far below a worst-case bound, while per-layer sensitivity is concentrated
    
[^164]: 控制图像描述中的词汇、句法和长度

    Controlling Vocabulary, Syntax, and Length in Image Descriptions

    [https://arxiv.org/abs/2611.38964](https://arxiv.org/abs/2611.38964)

    该研究通过规则过滤的SFT和基于模型自身输出的DPO两阶段训练，将125B教师模型的受控图像描述生成能力蒸馏到4B至32B的小型Qwen3-VL模型中，使其能精确控制描述的词汇、句法和长度目标，为设备端应用奠定基础。

    

    使文本适应读者的知识和目的，需要识别语言需求并生成满足这些需求的文本。我们研究生成步骤，将词汇、句法和长度目标作为给定条件：例如图像描述可能需要保留必要的术语，同时使用简短、简单的句子。受未来设备端应用前景的启发，我们将一个125B参数教师模型生成的描述蒸馏到参数量为4B、8B和32B的Qwen3-VL视觉语言模型（VLM）中。我们通过语言规则过滤教师输出，并使用监督微调（SFT）在保留的文本上训练学生模型，然后对每个学生模型自己生成的文本配对应用直接偏好优化（DPO）。我们在八种目标组合上将这些训练阶段与提示方法进行了比较。自动评估使用两个各含100张图像且未参与特定任务训练的集合，外加第三个在生成前冻结的100张图像集合；我们的主要指标要求精确匹配所要求的词比…

    arXiv:2611.38964v1 Announce Type: new  Abstract: Adapting text to readers' knowledge and purposes requires identifying linguistic demands and generating text that meets them. We study the generation step, taking vocabulary, syntax, and length targets as given: an image description may need to retain necessary terms while using short, simple sentences. Motivated by future on-device use, we distill a 125B teacher's generated descriptions into Qwen3-VL vision-language models (VLMs) with 4B, 8B, and 32B parameters. We filter teacher outputs by linguistic rules and train students on retained text using supervised fine-tuning (SFT), then apply direct preference optimization (DPO) to pairs generated by each student. We compare these training stages with prompting across eight target combinations. Automatic evaluation uses two sets of 100 images excluded from task-specific training, plus a third set of 100 images frozen before generation; our primary metric requires the exact requested word ra
    
[^165]: 引用错在哪里？面向科学引用失实表述的分类体系、数据集与大语言模型分析

    How Are Citations Wrong? A Taxonomy, Dataset, and LLM Analysis for Scientific Citation Misrepresentation

    [https://arxiv.org/abs/2611.38957](https://arxiv.org/abs/2611.38957)

    该论文提出了VeriCite——首个针对科学引用失实问题的细粒度九类错误分类体系、含1,453条人工标注引用（附研究者撰写的解释）的数据集及引用验证基准，并系统评估了八个大语言模型在该任务上的表现。

    

    引用在科学交流中十分重要，然而它们经常被误用，要么歪曲真实文献的内容，要么捏造不存在的文献。现有工作既缺乏对错误引用的细粒度分类体系，也缺乏用于解释性标注的资源。为填补这一空白，我们提出了VeriCite，它包含一个错误引用分类体系、一个含1,453条引用的人工标注数据集，以及一个用于细粒度引用验证的基准。我们的分类体系定义了九种不同的引用错误类别，外加一个“正确”标签。每条错误引用均标注了错误类别以及由研究者撰写的解释说明，为未来的可解释检测研究提供支持。我们对八个大语言模型进行了基准测试，涵盖开源权重与闭源两种范式、三种参数规模，以及思考与非思考两种模式。我们的分析得出四项发现：(i) 在前沿水平上，开源权重模型与闭源模型表现相当，(ii) ……（原文摘要在此处截断）

    arXiv:2611.38957v1 Announce Type: new  Abstract: Citations are important in scientific communication, yet they are frequently misused, either by distorting real sources or by fabricating nonexistent ones. Existing work lacks both a finegrained taxonomy of incorrect citations and resources for explanation annotation. To fill this gap, we introduce VeriCite, comprising a taxonomy of incorrect citations, a manually annotated dataset of 1,453 citations, and a benchmark for fine-grained citation verification. Our taxonomy defines nine distinct citation-error categories plus a Correct label. Each incorrect citation is annotated with both an error category and a researcher-written explanation, supporting future work on explainable detection. We benchmark eight LLMs spanning open-weight and closed-source paradigms, three parameter scales, and both thinking and no-thinking modes. Our analysis yields four findings: (i) open-weight and closed-source models perform comparably at the frontier, (ii)
    
[^166]: 面向金融自然语言处理的决策模型：Jev与OpenAI Decisions API的基准测试

    Decision Models for Financial NLP: A Benchmark of Jev and OpenAI's Decisions API

    [https://arxiv.org/abs/2611.38951](https://arxiv.org/abs/2611.38951)

    本文对Jev和GPT-6 Luna两种决策模型在21个金融任务上进行了系统性基准测试，发现决策模型以极低的推理成本在零样本金融文本分类上显著优于嵌入分类器，但在金融结果预测任务上相比简单基线提升有限。

    

    决策模型近年来作为一种结构化概率预测的新方法而兴起，Jev和OpenAI的Decisions API等系统受到了越来越多的关注。我们对两种新兴决策模型——Jev和GPT-6 Luna——在21个金融任务上进行了系统性基准测试，涵盖文本分类、文本对分类、盈利意外预测和股票走势预测。结果表明，决策模型在13个单文本分类任务中的12个上优于基于嵌入向量的分类器，尽管针对特定任务微调的编码器在其专门任务上仍然表现更强。然而，在金融结果预测任务上，决策模型相比简单基线的性能提升有限。结合其低推理成本，这些发现表明决策模型为零样本金融文本分类提供了一种颇具前景的方法，尽管其尚无法达到特定任务……（原文摘要在此处被截断）

    arXiv:2611.38951v1 Announce Type: new  Abstract: Decision models have recently emerged as a new approach to structured probabilistic prediction, with systems such as Jev and OpenAI's Decisions API attracting growing interest. We present a systematic benchmark of two emerging decision models, Jev and GPT-6 Luna, across 21 financial tasks, covering text classification, text-pair classification, earnings-surprise prediction, and stock-movement prediction. Our results show that decision models outperform embedding-based classifiers on 12 of 13 single-text classification tasks, although task-specific fine-tuned encoders remain stronger on their specialized tasks. However, their performance on financial outcome prediction tasks shows limited improvements over simple baselines. Together with their low inference costs, these findings suggest that decision models offer a promising approach to zero-shot financial text classification, although they do not yet match the performance of task-specifi
    
[^167]: 可恢复但未使用：跨脚本越狱是模型未能对其可恢复的含义采取行动的失败

    Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover

    [https://arxiv.org/abs/2611.38925](https://arxiv.org/abs/2611.38925)

    该研究通过两项阻止模型产生回应的测试直接测量发现，模型对跨脚本改写请求的含义恢复能力远超其实际执行能力（高出22.0至80.5个百分点），证明跨脚本越狱的成功并非源于模型无法理解文本，而是模型未能将其可恢复的含义付诸行动。

    

    指令微调的语言模型会拒绝以阿拉伯语或印地语文字书写的有害请求，却会回答以拉丁字母书写的相同请求。这种差距通常被解读为安全训练与文字绑定，或者是模型无法理解改写后的文本。我们直接测量了第二种解释。两项测试询问模型是否能恢复改写请求的含义，且都不允许它产生回应，因此拒绝行为不会进入测量过程。第一项测试要求模型用其原生文字改写该请求，并将输出与已知的正确文本进行比对评分。第二项测试要求模型从输出分布中的四个近似释义候选中选择正确的含义。在十个开源模型和三种改写方式下，在每一个可解释的单元中，含义恢复能力超过实际执行能力22.0至80.5个百分点；当选项为英文且未显示原生文字时，在全部十个单元中超出15.0至53.5个百分点。

    arXiv:2611.38925v1 Announce Type: cross  Abstract: Instruction-tuned language models refuse a harmful request written in Arabic or Hindi script and answer the same request written in Latin letters. The gap is usually read as safety training being tied to the script, or as the model failing to understand the rewritten text.   We measure the second directly. Two tests ask whether the model can recover the meaning of a rewritten request, and neither lets it produce a response, so refusal cannot enter the measurement. The first asks it to rewrite the request in its native script and scores the output against the known correct text. The second asks it to choose the meaning from four near-paraphrase candidates from the output distribution. Across ten open models and three rewritings, recovery exceeds engagement by 22.0 to 80.5 percentage points in every interpretable cell, and by 15.0 to 53.5 points across all ten cells when options are in English with no native script shown. Qwen3-4B identi
    
[^168]: Seed-Evolve-X：通过多策略进化合成多样化智能体任务

    Seed-Evolve-X: Synthesizing Diverse Agentic Tasks through Multi-Strategy Evolution

    [https://arxiv.org/abs/2611.38911](https://arxiv.org/abs/2611.38911)

    提出Seed-Evolve-X框架，通过多策略进化与种子池多样性反馈机制，自动创建并进化任务生成策略，从而合成覆盖面更广、多样化程度更高的智能体训练任务。

    

    训练可工作的智能体来执行复杂的长时程工作流，需要多样化、可执行的任务以及可靠的结果验证。现有的由专家设计的合成流水线将探索限制在预定义的资源和任务模式中。自主策略生成可以拓宽探索范围，但不同策略仍可能产生相似的场景和工作流。因此，生成更多的任务并不一定能扩大训练数据的覆盖范围。为了解决这些局限性，我们提出了Seed-Evolve-X，这是一个通过多样性反馈来创建和进化任务生成策略的框架。其多策略进化工具使智能体能够结合从网络检索到的资源，开发可复用的种子生成技能。由此产生的种子描述了场景、工作流和所需工具。该工具评估这些种子如何改变已积累种子池的多样性，并利用这一反馈来引导策略的进化。

    arXiv:2611.38911v1 Announce Type: new  Abstract: Training working agents to perform complex, long-horizon workflows requires diverse, executable tasks and reliable outcome verification. Existing expert-designed synthesis pipelines limit exploration to predefined resources and task patterns. Autonomous strategy generation can broaden exploration, but different strategies may still produce similar scenarios and workflows. As a result, generating more tasks does not necessarily broaden the coverage of the training data. To address these limitations, we propose Seed-Evolve-X, a framework that creates and evolves task-generation strategies through diversity feedback. Its Multi-Strategy Evolution Harness enables an agent to develop reusable seed-generation skills informed by Web-retrieved resources. The resulting seeds describe scenarios, workflows, and required tools. The harness evaluates how these seeds change the diversity of the accumulated seed pool and uses this feedback to guide stra
    
[^169]: 选择性接受：利用经过验证的知识图谱追踪超级评注者如何解读纳赫曼尼德斯的“秘密”

    Selective Reception: Tracing How Super-Commentators Read Nachmanides' Secrets with Validated Knowledge Graphs

    [https://arxiv.org/abs/2611.38901](https://arxiv.org/abs/2611.38901)

    本文提出一种经过多环节验证的知识图谱方法，用以追踪超级评注者对纳赫曼尼德斯《五经评注》中“秘密”的概念性接受，留出集F1值达0.74至0.92。

    

    后来的喀巴拉学者是如何接受纳赫曼尼德斯（兰班，卒于1270年）对摩西五经的评注的，尤其是其中隐晦的“秘密”部分？他们的接受在很大程度上是概念层面的：超级评注者吸收其思想而不复述其文字，因此基于文本复用或引用追踪的方法只能捕捉其中的一部分。我们将385个对齐段落、兰班的38条评注以及二十部超级评注文本对这些评注的回应，表示为包含类型化概念与关系的知识图谱。这些图谱由大语言模型（LLM）在学者设计的本体论指导下生成，且每个元素都链接到支撑它的原文词语。为检验其可靠性，来自另一家供应商的LLM评审对其进行评分，两位该传统领域的专家对评审结果进行核查，并对四个生成器和两个通用工具进行了比较。由于专家之间的一致性较弱，评分仅作为相对指标解读；留出集上的F1值介于0.74至0.92之间，错误主要集中在……

    arXiv:2611.38901v1 Announce Type: new  Abstract: How did later kabbalists receive the commentary of Nachmanides (the Ramban, d. 1270) on the Pentateuch, especially its allusive "Secrets"? Their reception is largely conceptual: super-commentators take up his ideas without repeating his words, so methods tracing text reuse or citation capture only part of it. We represent 385 aligned passages, 38 comments of the Ramban and the responses to them in twenty super-commentary texts, as knowledge graphs of typed concepts and relations. The graphs are generated by large language models (LLMs) under a scholar-designed ontology, and every element is linked to the source words that ground it. To test their reliability, an LLM judge from another provider scores them, two experts in the tradition check the judge, and four generators and two general-purpose tools are compared. The experts agree only weakly, so the scores are read as relative; held-out F1 ranges from 0.74 to 0.92, and errors concentra
    
[^170]: 从性别先验到机器翻译中的上下文消歧：注意力头中性别编码的因果证据

    From Gender Priors to Contextual Disambiguation in MT: Causal Evidence of Gender Encoding in Attention Heads

    [https://arxiv.org/abs/2611.38802](https://arxiv.org/abs/2611.38802)

    该研究通过对机器翻译微调大语言模型进行注意力头消融实验，首次提供因果证据表明性别消歧由少数对女性信号高度敏感的注意力头介导，消融它们会不成比例地破坏译文中女性形式的正确实现。

    

    机器翻译为研究性别偏见提供了一个天然的测试平台，因为它使与性别相关的建模决策能够直接在翻译输出中被观察。当从性别标记稀疏的语言翻译到形态更丰富的语言时，正确的性别实现往往依赖上下文线索（例如 he/she），并要求模型将上下文整合进其决策过程。尽管近期研究表明，针对机器翻译的后训练可以在输出层面提升上下文敏感度，但这些改进背后的内部机制仍不清楚。我们通过对最先进的机器翻译微调大语言模型进行针对性的注意力头消融分析来填补这一空白。我们的结果提供了因果证据，表明性别消歧由一小部分对女性信号特别敏感的注意力头所介导：消融这些注意力头会不成比例地破坏译文中女性形式的正确实现，而男性形式……（摘要原文在此处截断）。

    arXiv:2611.38802v1 Announce Type: new  Abstract: Machine translation offers a natural testbed for studying gender bias by making gender-related modeling decisions directly observable in translation outputs. When translating from languages with sparse gender marking into morphologically richer ones, correct gender realizations often depend on contextual cues (e.g., he/she) and require models to integrate context into their decision process. While recent work has shown that MT-specific post-training can improve contextual sensitivity at the output level, the internal mechanisms underlying these improvements remain unclear. We address this gap through a targeted attention-head ablation analysis in state-of-the-art MT-tuned Large Language Models. Our results provide causal evidence that gender disambiguation is mediated by a small subset of attention heads that are particularly responsive to feminine signals. Ablating them disproportionately disrupts feminine realizations, while masculine 
    
[^171]: Arbora：面向块扩散起草器的候选感知投机者混合方法

    Arbora: Candidate-Aware Mixture of Speculators for Block Diffusion Drafters

    [https://arxiv.org/abs/2611.38735](https://arxiv.org/abs/2611.38735)

    Arbora 在冻结的块扩散起草器上引入路径评分器与投机者专家混合网络，对候选 token 和整条草稿路径进行重排序，让目标模型一次性验证一棵高分路径树，从而更好地利用被拒绝候选中的正确 token。

    

    在推测解码中，轻量级起草器提出若干未来 token，目标模型一次性对其进行验证。诸如 DFlash2 这样的块扩散起草器能够一次性起草整个块，每个位置包含多个候选 token，但目标模型只验证其中的一条路径。我们发现，当目标模型拒绝某个起草的 token 时，它真正想要的 token 通常就存在于候选之中，只是不在被验证的那条路径上。我们提出了 Arbora，该方法在保持已训练起草器冻结的前提下，更好地利用这些候选。与 DFlash2 只遵循最佳下一个 token 不同，Arbora 的路径评分器对整条路径进行排序，目标模型一次性验证由得分最高的路径构成的树。Arbora 专家是附加在冻结起草器上的小型网络，它们构成了一个投机者混合体，并在起草器对多个候选给出相近分数的地方学习不同的偏好。通过聚合这些专家的分数对候选进行重新排序，使正确的 token 更有可能被选中……

    arXiv:2611.38735v1 Announce Type: new  Abstract: In speculative decoding, a lightweight drafter proposes several future tokens, and the target model verifies them in one pass. Block diffusion drafters such as DFlash2 draft a whole block at once, with several candidates per position, but the target verifies only one path through them. We find that when the target rejects a drafted token, the token it wanted is usually among the candidates but not on this path. We present Arbora, a method that makes better use of these candidates while the trained drafter stays frozen. Where DFlash2 follows only the best next token, Arbora's path scorer ranks whole paths, and the target verifies a tree of the highest-scoring paths in one pass. Arbora experts, small networks on the frozen drafter, form a mixture of speculators and learn different preferences where the drafter gives several candidates close scores. Aggregating their scores re-ranks these candidates, making the correct token more likely to 
    
[^172]: 元认知协同自进化

    Metacognitive Unison Self-Evolution

    [https://arxiv.org/abs/2611.38731](https://arxiv.org/abs/2611.38731)

    该论文提出统一框架将智能体进化形式化，沿三个维度组织为从人工工程维护到递归元进化的五阶段谱系，以实现智能体在动态开放环境中的持续自适应能力。

    

    尽管人工智能体能够解决复杂的现实世界任务，但它们在部署后基本保持固定，这限制了它们在动态、开放式环境中的适用性。实现终身系统所需的持续适应能力，需要向智能体进化进行范式转变。尽管这一领域常被视为新兴方向，但对人工智能体的适应研究已跨越数十年，可追溯至依赖人工维护的早期聊天机器人。现有的进化方法在管理适应和获取监督的自主性方面，以及在组件优化的范围上各不相同，这促使我们构建一个统一框架。我们通过一种刻画持续适应如何组织的进化策略，对智能体进化进行了形式化。基于这一形式化，我们沿着三个维度——进化自主性、监督自动化等——将智能体进化组织为从人工工程维护到递归元进化的五阶段谱系。

    arXiv:2611.38731v1 Announce Type: new  Abstract: While artificial agents can resolve complex, real-world tasks, they remain largely fixed after deployment, limiting their applicability in dynamic, open-ended environments. Achieving the continuous adaptability required by lifelong systems calls for a paradigm shift toward agent evolution. Although often viewed as recent, adapting artificial agents spans decades, tracing back to early chatbots relying on human-engineered maintenance. Existing evolution methods differ in their autonomy in managing adaptation and obtaining supervision, and in the scope of component optimization, motivating a unified framework. We formalize agent evolution through an evolutionary strategy that characterizes how continuous adaptation is organized. Building on this formalization, we organize agent evolution into a five-stage spectrum, from human-engineered maintenance to recursive meta-evolution, along three dimensions: evolutionary autonomy, supervision auto
    
[^173]: WISDOM：一个跨区域的多语言谚语与比喻语言基准数据集

    WISDOM: A Cross-Regional Multilingual Benchmark for Proverbs and Figurative Language

    [https://arxiv.org/abs/2611.38711](https://arxiv.org/abs/2611.38711)

    WISDOM是一个包含39,838条谚语、覆盖12种语言共30个语言变体的多语言基准数据集，用于评估大语言模型解读文化根植性比喻语言的能力，评估结果显示专有模型显著优于开源模型。

    

    WISDOM是一个多语言基准数据集，用于评估大型语言模型能否解读植根于文化的比喻语言，而不仅仅是进行翻译。该数据集包含39,838条谚语，涵盖12种不同语言和18个地区方言/变体（共计30个语言变体），并由母语者进行标注，将谚语的原始措辞与其实际语用含义、英文解释、语义类别以及跨语言谚语对应关系分离开来。WISDOM由两个互补的资源组成：WISDOMBase，支持谚语解释和语义分类任务；WISDOMBridge，通过经过验证的英文等价谚语将不同文化之间的谚语联系起来。我们在三项任务上评估了七个专有和开源大语言模型：谚语解释、语义类别预测和跨文化谚语链接。结果表明，专有系统的性能显著优于开源基线系统。

    arXiv:2611.38711v1 Announce Type: cross  Abstract: WISDOM is a multilingual benchmark for evaluating whether large language models can interpret culturally grounded figurative language rather than merely translate it. The dataset contains 39,838 proverbs across 12 distinct languages and 18 regional dialects/varieties (totaling 30 varieties), with native-speaker annotations that separate original proverb wording from pragmatic meaning, English explanations, semantic categories, and cross-lingual proverb equivalents. WISDOM is organized into two complementary resources: WISDOMBase, which supports proverb explanation and semantic classification, and WISDOMBridge, which links proverbs across cultures through validated English-equivalent proverbs. We evaluate seven proprietary and open-source LLMs on three tasks: proverb explanation, semantic category prediction, and cross-cultural proverb linking. Results show that proprietary systems perform substantially better than open-source baselines
    
[^174]: 多头ProbeRM：基于冻结模型表示的评分准则引导奖励建模

    Multi-Head ProbeRM: Rubric-Guided Reward Modeling from Frozen Model Representations

    [https://arxiv.org/abs/2611.38668](https://arxiv.org/abs/2611.38668)

    该论文提出多头ProbeRM，在冻结的Qwen3主干表示上训练五个有界线性探针，从离线教师监督中学习五个评分准则对齐的维度分数，实现可解释且低延迟的奖励评估，推理时无需评分准则生成或教师模型调用。

    

    奖励模型在对齐大型语言模型（LLM）与人类偏好方面发挥着关键作用。然而，标量奖励模型将异质的响应质量压缩为单一数值，使得评判依据难以审查；而基于评分准则的生成式评判方法虽然使评估标准显式化，却以较高的推理延迟为代价。我们提出了多头ProbeRM，该方法从离线教师监督中学习五个与评分准则对齐的维度分数（准确性、合规性、清晰性、覆盖度和忠实度），并从单一冻结的提示-响应编码中计算这些分数。评分准则在训练期间定义评分目标，推理时仅需要提示和响应，无需单独的评估提示、评分准则生成或教师模型调用。我们将Qwen3通过LoRA适配为标量奖励模型，冻结主干网络，在9,400个偏好对上基于教师标注的分数训练五个有界线性探针，并据此对响应进行排序。

    arXiv:2611.38668v1 Announce Type: new  Abstract: Reward models play a critical role in aligning large language models (LLMs) with human preferences. However, scalar reward models compress heterogeneous response qualities into one value, making the basis of a judgment difficult to inspect, while rubric-based generative judges make evaluation criteria explicit at the cost of high inference latency. We present Multi-Head ProbeRM, which learns five rubric-aligned dimension scores (Accuracy, Compliance, Clarity, Coverage, and Fidelity) from offline teacher supervision and computes them from one frozen prompt-response encoding. The rubric defines the scoring targets during training. Inference requires only the prompt and response, with no separate evaluation prompts, rubric generation, or teacher-model calls. We LoRA-adapt Qwen3 as a scalar reward model, freeze the backbone, train five bounded linear probes on teacher-annotated scores across 9,400 preference pairs, and rank responses by the 
    
[^175]: RoTA：面向冻结大语言模型的角色保持表格对齐

    RoTA: Role-Preserving Table Alignment for Frozen LLMs

    [https://arxiv.org/abs/2611.38663](https://arxiv.org/abs/2611.38663)

    RoTA 是一个面向冻结大语言模型的紧凑表格对齐接口，通过从超图编码器分别池化单元格、行、列表示并经角色专属投影器注入三个软提示 token，避免表格结构角色塌缩，在五个表格问答基准上一致超越 TAMO 基线。

    

    大语言模型（LLM）越来越多地被用于表格问答，但序列化输入可能会模糊单元格、行和列的角色，而这些角色正是使表格数值具有意义的关键。现有的“表格作为模态”方法虽然显式编码了表格结构，却往往将异构的结构表示压缩为单个表格级 token，可能导致结构角色塌缩。我们提出了 RoTA，一个面向冻结大语言模型的紧凑型角色保持表格对齐接口。RoTA 从超图表格编码器中分别池化单元格、行和列的表示，通过角色专属的投影器进行映射，并注入三个结构化软提示 token。在五个表格问答基准上，RoTA 一致优于复现的 TAMO 基线，在四个基于准确率的数据集上取得 2.62–5.50 个准确率点的提升，在 FeTaQA 上取得 2.00 个 BLEU 点的提升。共享投影器、角色消融和文本侧扰动实验……

    arXiv:2611.38663v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used for table question answering, but serialized inputs can obscure the cell, row, and column roles that make table values meaningful. Existing table-as-modality methods encode table structure explicitly, yet often compress heterogeneous structural representations into a single table-level token, potentially causing structural role collapse. We propose \textbf{RoTA}, a compact \textbf{Ro}le-preserving \textbf{T}able \textbf{A}lignment interface for frozen LLMs. RoTA separately pools cell, row, and column representations from a hypergraph table encoder, maps them through role-specific projectors, and injects three structural soft prompt tokens. Across five table QA benchmarks, RoTA consistently outperforms the reproduced TAMO baseline, with gains of 2.62--5.50 accuracy points on four accuracy-based datasets and 2.00 BLEU points on FeTaQA. Shared-projector, role-ablation, and text-side pertu
    
[^176]: 审计跨模型残差迁移中的当前向量选择性

    Auditing Current-Vector Selectivity in Cross-Model Residual Transfer

    [https://arxiv.org/abs/2611.38621](https://arxiv.org/abs/2611.38621)

    本文提出“匹配其他实例替换”这一接收方侧诊断方法，通过将当前向量与等范数供体向量对比来审计跨模型残差迁移中当前向量的特异性，发现当前向量在Moral Stories上带来显著的正向迁移效应，而在XStoryCloze上效应较小。

    

    跨模型残差干预可以改变接收方的输出，但并不能证明所迁移的向量对于当前实例具有特异性。我们提出了“匹配其他实例替换”方法，这是一种面向oracle的接收方侧诊断技术，在保持答案方向和接收方接口不变的情况下，将当前向量与等范数的供体向量进行比较。“当前向量减去供体向量”的对比度量了相对于指定供体的当前向量选择性。我们在Moral Stories和XStoryCloze两个数据集上，通过两个相互重叠的三模型系统测试了五个开放权重检查点。在Moral Stories上，相对于匹配器最近邻的同答案供体，HET-3当前向量将gold margin提高了1.913（同时95%置信区间[1.370, 2.455]），准确率提高了8.63个百分点。在一项预先设定的XStoryCloze研究中，Qwen对齐的当前向量相对于位置匹配、内容相似的供体产生了较小的+0.226边距效应（同时95%置信区间[0.082, 0.370]）。

    arXiv:2611.38621v1 Announce Type: new  Abstract: Cross-model residual interventions can change a receiver's output without showing that the transferred vector is specific to the current instance. We develop matched other-instance substitution, an oracle-oriented receiver-side diagnostic that compares the current vector with an equal-norm donor while keeping answer orientation and the receiver interface fixed. The current-minus-donor contrast measures current-vector selectivity relative to the assigned donor. We test five open-weight checkpoints in two overlapping three-model systems on Moral Stories and XStoryCloze. On Moral Stories, HET-3 current vectors increase gold margin by 1.913 (simultaneous 95% CI [1.370, 2.455]) and accuracy by 8.63 percentage points relative to matcher-nearest same-answer donors. In a prespecified XStoryCloze study, Qwen-aligned current vectors yield a smaller +0.226 margin effect (simultaneous 95% CI [0.082, 0.370]) over position-matched, content-similar don
    
[^177]: 在良性微调导致拒绝行为退化时，危害性仍保持线性可解码

    Harmfulness Remains Linearly Decodable While Refusal Behavior Degrades under Benign Fine-Tuning

    [https://arxiv.org/abs/2611.38620](https://arxiv.org/abs/2611.38620)

    该研究发现，良性微调即使显著削弱模型对有害请求的拒绝行为，模型内部对有害性的线性表征仍然完好无损，变化仅发生在生成答案前的最终读取阶段。

    

    良性微调会削弱已对齐对话模型对有害请求的拒绝能力。拒绝能力的减弱可能意味着两种情况：模型的内部状态不再能区分有害与无害请求，或者内部状态仍能区分、只是模型拒绝得更少了。拒绝率无法区分这两种情况。我们在每个对齐模型上拟合线性有害性探针并将其冻结，然后不加修改地应用于来自五个模型家族的八个对话模型的138个微调版本（参数规模8B-32B，其中一个是专家混合模型），这些版本使用LoRA在五个良性数据集上训练，另外还对两个模型进行了全参数微调。在请求的最后一个token处，冻结的探针在每个微调模型中都能与对齐模型一样好地区分有害与无害请求，包括那些会服从大多数有害请求的模型。读取结果的变化反而发生在聊天模板的最后一个token处，即答案开始之前：有害请求向无害一侧漂移，而无害请求保持不变。

    arXiv:2611.38620v1 Announce Type: cross  Abstract: Benign fine-tuning can weaken an aligned chat model's refusals of harmful requests. A weaker refusal can mean two things: the model's internal states no longer separate harmful from harmless requests, or they still do and the model refuses less. Refusal rates cannot tell the two apart. We fit linear harmfulness probes on each aligned model, freeze them, and apply them unchanged to 138 fine-tuned versions of eight chat models from five families (8B-32B parameters, one a mixture of experts), trained with LoRA on five benign datasets and, for two models, in full. At the request's last token, the frozen probe separates harmful from harmless requests in every fine-tuned model as well as in the aligned one, including models that comply with most harmful requests. The readout changes instead at the chat template's last token, just before the answer begins: harmful requests drift toward the harmless side while harmless requests stay put. The d
    
[^178]: BFloat16 回写冻结使大语言模型遗忘对宽间隙四比特量化变得脆弱

    BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization

    [https://arxiv.org/abs/2611.38614](https://arxiv.org/abs/2611.38614)

    该研究揭示了 LLM 遗忘训练中默认的 BF16 舍入到最近回写方式会冻结绝大多数权重更新并使遗忘效果极易被宽间隙四比特量化恢复，而仅需将回写改为随机舍入即可消除这一脆弱性。

    

    四比特训练后量化（PTQ）能够恢复大语言模型遗忘之后本应被遗忘的文本。对七个公开代码仓库的审计揭示了一个上游精度缺陷：Zhang 等人的 MUSE 训练器与单 GPU open-unlearning 框架均默认采用纯 BF16 舍入到最近（RN）的存储方式，即使配合 FP32 优化器状态，仍会冻结 83%-95% 的权重，并将更新集中在 |w0| ≤ 2^-8 的区间内——而宽间隙四比特量化器（bnb-FP4、逐通道 GPTQ）和幅度剪枝恰好会抹除该区间内的更新。在 MUSE-News 数据集（Llama-2-7B，n=3）上，仅将回写方式切换为随机舍入（BF16+SR），即可消除第 10 轮训练中 FP4 与逐通道 GPTQ 的严重逐字反弹（30.2 → 0.09 与 19.0 → 0.21），并在两次独立运行中将非饱和早停 FP4 反弹降低 92%（3 个随机种子共 30 个相邻检查点）。单种子同检查点的 GPTQ 扫描结果与中位数零单元半宽 hw0 一致（原文摘要在此处截断）。

    arXiv:2611.38614v1 Announce Type: cross  Abstract: Four-bit post-training quantization (PTQ) can restore supposedly forgotten text after LLM unlearning (Zhang et al., 2025). Auditing seven public repositories reveals an upstream precision defect: both Zhang et al.'s MUSE trainer and single-GPU open-unlearning default to pure-BF16 round-to-nearest (RN) storage, freezing 83%-95% of weights even with FP32 optimizer moments and concentrating updates inside $|w_0| \le 2^{-8}$ where wide-gap four-bit quantizers (bnb-FP4, per-channel GPTQ) and magnitude pruning erase them. On MUSE-News (Llama-2-7B, $n=3$), switching only writeback to stochastic rounding (BF16+SR) eliminates severe Ep. 10 FP4 and per-channel GPTQ verbatim rebound ($30.2 \to 0.09$ and $19.0 \to 0.21$) and cuts non-saturated early-stop FP4 rebound by 92% across two independent runs (30 neighboring checkpoints across 3 seeds). A single-seed same-checkpoint GPTQ sweep is consistent with median zero-cell half-width $\mathrm{hw}_0$ 
    
[^179]: 面向真实干预的合成参与者：用微调大语言模型增强行为学随机对照试验的局限性

    Synthetic Participants for Real Interventions: The Limits of Augmenting Behavioral RCTs with Fine-Tuned LLMs

    [https://arxiv.org/abs/2611.38608](https://arxiv.org/abs/2611.38608)

    该研究利用加纳和瑞典两项新冠疫苗接种实地实验发现，即使经过多种方式的微调，大语言模型仍无法可靠地模拟真实随机对照试验中的参与者行为，其结果率和处理效应估计存在严重偏差，凸显了用LLM增强行为学RCT的局限性。

    

    大语言模型可以在试验开展前帮助实验者预测参与者对干预的响应，并在试验结束后提高试验估计的精度。我们在两项旨在促进COVID-19疫苗接种的实地实验中评估了这两种用途，一项在加纳农村，另一项在瑞典。我们使用GPT-4o和四个开源权重模型模拟每项试验的参与者，模型既直接使用原始发布版本，也分别在以下三种设置下进行微调：(i) 相关试验与调查构成的语料库，(ii) 来自该试验本身的试点样本，或 (iii) 两者依次结合。针对每一种“试验-模型-训练协议”组合，我们在处理效应的恢复、各实验组内的结果率、个体预测的准确性，以及将预测与人类数据结合后所获得的精度提升等方面进行评估。结果显示，原始模型和语料库微调模型对疫苗接种率的估计误差高达75个百分点，且产生的处理效应波动无常……

    arXiv:2611.38608v1 Announce Type: cross  Abstract: Large language models could help experimentalists anticipate how participants will respond to an intervention before a trial is run, and sharpen the trial's estimates afterward. We evaluate both uses on two field experiments that promoted COVID-19 vaccination, one in rural Ghana and one in Sweden. We simulate each trial's participants with GPT-4o and with four open-weight models, which we use as released and after fine-tuning on (i) a corpus of related trials and surveys, (ii) a pilot sample from the trial itself, or (iii) both in sequence. Each combination of trial, model and training protocol is evaluated on the recovery of treatment effects, on outcome rates within arms, on the accuracy of individual predictions, and on the precision gained when predictions are combined with human data. Released and corpus-tuned models misestimate vaccination rates by up to 75 percentage points and produce treatment effects that vary erratically in 
    
[^180]: 基于RAG的问答系统能保持中立吗？对政治倾向来源信息性偏见的选择性放大

    Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources

    [https://arxiv.org/abs/2611.38590](https://arxiv.org/abs/2611.38590)

    该论文提出了事实级基准PoliFrameQA，揭示基于RAG的问答系统会从特定政治倾向的来源中选择性地继承并放大信息性偏见事实。

    

    当媒体文章有选择性地包含或强调某些事实以塑造读者的解读时，就会产生信息性偏见。这给检索增强生成（RAG）系统带来了风险：当检索到的文章呈现不同的政治倾向时，目前尚不清楚RAG系统是否会通过继承或放大来自特定来源的信息性偏见事实而表现出选择性偏见。我们提出了PoliFrameQA，这是一个用于分析基于RAG的问答系统中信息性偏见的事实级基准。每个问题都配有来自不同政治倾向的文章。对于每种倾向，我们仅基于该倾向的文章获得参考答案，将其分解为原子事实，并标注其中哪些事实反映了信息性偏见框架。为了扩展标注规模，我们提出了一个用于识别信息性偏见事实的两阶段流水线。在采用开源与闭源大语言模型的RAG系统上进行的实验表明……

    arXiv:2611.38590v1 Announce Type: cross  Abstract: Informational bias arises when media articles selectively include or emphasize facts to shape readers' interpretations. This poses risks for retrieval-augmented generation (RAG) systems: when retrieved articles present divergent political leanings, it remains unclear whether RAG systems exhibit selective bias by inheriting or amplifying informationally biased facts from particular sources. We introduce PoliFrameQA, a fact-level benchmark for analyzing informational bias in RAG-based question answering. Each question is paired with articles from different political leanings. For every leaning we obtain a reference answer grounded in that leaning's article alone, decompose it into atomic facts, and annotate which of those facts reflect informationally biased framing. To scale annotation, we propose a two-stage pipeline for identifying informationally biased facts. Experiments on RAG systems with open- and closed-source LLMs show that the
    
[^181]: LaunderBench：LLM研究智能体中来源使用与移交的受控诊断

    LaunderBench: A Controlled Diagnostic of Provenance Use and Handoffs in LLM Research Agents

    [https://arxiv.org/abs/2611.38579](https://arxiv.org/abs/2611.38579)

    该论文提出LaunderBench受控诊断基准，揭示多数LLM研究智能体会将源自同一薄弱来源的重复引用误当作独立印证（即“引用洗白”），仅少数顶尖模型能可靠区分共享来源与真正独立的来源。

    

    检索到的页面可以用不同措辞重复同一个论断，但最终都依赖于同一个薄弱的来源。我们隔离了LLM研究智能体的检索-回答环节，测试其是否将这种重复视为相互印证——我们将这种失败称为“来源依赖式引用洗白”。为测量该现象，我们提出了LaunderBench：包含20个领域中基于虚构实体的100个弱来源场景，以及96个具有独立一手记录的匹配对照组。在12个模型上的测试显示：(a) 当所有页面以相同的中立方式撰写、仅引用边不同时，只有GPT-5.5、o3和Claude Opus能显著区分单一共享来源与两个独立来源，而Claude Haiku和Sonnet则对大多数共享来源案例进行了洗白。(b) 在100个弱来源场景中，七个OpenAI、Google及开源权重模型的洗白率介于29%–96%，而GPT-5.5、o3、Opus、Haiku和Sonnet仅为0%–5%。这五个接近零洗白率的模型接受了79%–100%的……（原文摘要在此处截断）

    arXiv:2611.38579v1 Announce Type: cross  Abstract: Retrieved pages can echo one claim in different words while ultimately depending on a single weak origin. We isolate the retrieved-answering step of LLM research agents and test whether it treats such echoes as corroboration, a failure we call source-dependence citation laundering. To measure it, we introduce LaunderBench: 100 weak-origin scenarios on fictional entities across 20 domains, and 96 matched controls with independent primary records. On twelve models: (a) When every page is written in the same neutral way and only the citation edges vary, GPT-5.5, o3, and Claude Opus alone treat one shared origin sharply differently from two independent ones, while Claude Haiku and Sonnet launder most of the shared-origin cases. (b) On the 100 weak-origin scenarios, laundering spans 29-96% across seven OpenAI, Google, and open-weight models, but 0-5% for GPT-5.5, o3, Opus, Haiku, and Sonnet. These five near-zero models accept 79-100% of the
    
[^182]: SLAI T-Rex-V2：基于昇腾SuperPOD的运筹学全栈后训练、强化学习基础设施与智能体建模

    SLAI T-Rex-V2: Full-Stack Post-Training, RL Infrastructure, and Agentic Modeling for Operations Research on Ascend SuperPOD

    [https://arxiv.org/abs/2611.38571](https://arxiv.org/abs/2611.38571)

    该论文提出基于昇腾SuperPOD的SLAI T-Rex-V2系统，通过求解器验证的数据合成流水线、冷启动SFT和多阶段强化学习，显著提升了从自然语言到运筹学数学建模与求解器代码生成的准确率，并通过求解器在环智能体框架进一步将困难基准准确率提升至49.46%。

    

    解决实际的运筹学（OR）问题需要将模糊的自然语言描述转化为精确的数学公式和可执行的求解器代码。我们提出了SLAI T-Rex-V2，这是一个构建在DeepSeek-V4-Flash和华为昇腾SuperPOD之上的运筹学建模系统。在通过反复基座模型采样所揭示的失败模式的指导下，我们构建了一个由求解器验证的数据合成流水线，并通过冷启动SFT和多阶段强化学习对SLAI T-Rex-V2进行后训练。在专家精心构建的SLAI-OR-Bench和SLAI-OR-Bench-Hard基准测试中，单轮准确率从38.26%提升至50.86%（较GPT-6.1-Sol高出5.82分，较Claude Opus 5.5高出6.59分），从26.88%提升至35.89%，略优于单次采样的前沿基线模型。除了单轮生成之外，将基座模型与轻量级的求解器在环智能体框架相结合，可将SLAI-OR-Bench-Hard的准确率提升至40.86%，配合可复用的通用OR智能体可达49.46%（摘要原文在此处被截断）。

    arXiv:2611.38571v1 Announce Type: cross  Abstract: Solving practical operations research (OR) problems requires translating ambiguous natural-language descriptions into exact mathematical formulations and executable solver code. We present SLAI T-Rex-V2, an OR modeling system built on DeepSeek-V4-Flash and Huawei Ascend SuperPOD. Guided by failure modes surfaced through repeated base-model sampling, we construct a solver-verified data synthesis pipeline and post-train SLAI T-Rex-V2 via cold-start SFT and multi-stage reinforcement learning. On our expert-curated SLAI-OR-Bench and SLAI-OR-Bench-Hard benchmarks, single-turn accuracy improves from 38.26% to 50.86% (+5.82 and +6.59 points over GPT-6.1-Sol and Claude Opus 5.5) and from 26.88% to 35.89%, slightly surpassing single-draw frontier baselines. Beyond single-turn generation, pairing the base model with a lightweight solver-in-the-loop agent harness lifts SLAI-OR-Bench-Hard accuracy to 40.86%, reaching 49.46% with reusable general O
    
[^183]: 大语言模型智能体中的自我模拟作为知识重述

    Self-Simulation as Knowledge Restatement in LLM Agents

    [https://arxiv.org/abs/2611.38541](https://arxiv.org/abs/2611.38541)

    本研究发现LLM智能体的自我模拟并非提供新环境知识，而是在决策时刻重述其已有信念——即使三分之二的想象目标并不真实存在，自我模拟仍能将Qwen2-7B的回合成功率从81.3%提升至90.3%，效果与提供真实观测相当。

    

    大语言模型（LLM）智能体在行动前越来越多地先想象行动的结果。最领先的解决方案是让LLM模拟每个候选动作的下一个观测，并在想象出的未来之间进行选择，将这种收益归功于其对环境的了解。然而，我们发现自我模拟大多只是在告诉智能体它已经知道的内容，其真正价值在于在决策时刻重述智能体自身对每个候选动作的信念。在ALFWorld环境中，以规划器最优动作为真值，真实的下一观测能使三个开源LLM的决策准确率提高8到11个百分点，而自我模拟最多只能改变1.2个百分点，这是因为决定选择结果的“可执行性”要么被错误模拟，要么已被智能体知晓。更重要的是，尽管智能体想象的目标中有三分之二并不真实存在，自我模拟仍将Qwen2-7B的回合成功率从81.3%提升到了90.3%，与真实观测带来的提升效果相当。

    arXiv:2611.38541v1 Announce Type: new  Abstract: Large language model (LLM) agents increasingly imagine the outcome of an action before acting. Top-leading solutions let the LLM simulate the next observation of each candidate action and choose among the imagined futures, crediting the gains to its knowledge of the environment. However, we find that self-simulation mostly tells an agent what it already knows, and that its value lies in restating the agent's own beliefs about each candidate at the point of choice. In ALFWorld, with planner-optimal actions as ground truth, true next observations raise the decision accuracy of three open LLMs by 8 to 11 points, whereas self-simulations change it by at most 1.2, since executability, the outcome that decides a choice, is simulated wrongly or already known. More importantly, even though two thirds of the targets it imagines are not there, self-simulation raises the episode success of Qwen-27B from 81.3% to 90.3%, as much as true observations 
    
[^184]: 重新思考具身大语言模型智能体的任务成功

    Rethinking Task Success for Embodied LLM Agents

    [https://arxiv.org/abs/2611.38531](https://arxiv.org/abs/2611.38531)

    论文揭示ALFWorld基准的成功率无法证明具身语言智能体真正利用了观察信息，并提出Lookout评估协议，通过分别编辑观察和动作列表来衡量智能体实际读取的内容。

    

    经过训练的语言智能体在ALFWorld（一个具身文本游戏基准测试）上能完成约90%的家庭任务。领先的解决方案将这些成果归因于更好的轨迹数据和信用分配机制，并将这一成功率解读为智能体确实基于观察内容采取行动的证据。然而，我们发现ALFWorld几乎可以在没有观察的情况下被解决：一个按照训练集频率固定顺序访问容器的脚本，每次停留时只需检查一个事实（即目标是否存在），就能解决所有未见过的游戏。更重要的是，甚至这个事实也无需通过观察获得，因为训练后的智能体在每一步接收到的可执行动作列表中就已包含该信息。因此，成功率无法区分一个真正感知环境的智能体和一个仅遵循固定程序的智能体。我们提出了Lookout，一种新的评估协议，通过分别编辑观察内容和动作列表，并以固定程序无法应对的方式扰动回合，来衡量智能体实际读取的信息。

    arXiv:2611.38531v1 Announce Type: new  Abstract: Trained language agents complete about 90% of the household tasks in ALFWorld, a benchmark of embodied text games. Top-leading solutions attribute these gains to better trajectory data and credit assignment, and read the success rate as evidence that the agent acts on what it observes. However, we find that ALFWorld can be solved with almost no observation: a script that visits receptacles in an order fixed by training-set frequencies and checks one fact per stop, whether the target is present, solves all unseen games. More importantly, even this fact need not be observed, since the list of admissible actions that trained agents receive at every step contains it. Success rate thus cannot distinguish an agent that perceives from one that follows a routine. We introduce Lookout, an evaluation protocol that measures what an agent reads by editing the observation and the action list separately and by perturbing episodes in ways a routine can
    
[^185]: 大语言模型润色作为社交信号的动态范围压缩

    LLM Polishing as Dynamic Range Compression of Social Signals

    [https://arxiv.org/abs/2611.38526](https://arxiv.org/abs/2611.38526)

    该论文的核心发现是，大语言模型润色的真正影响不在于发送端文本的同质化，而在于对接收端社交信号的动态范围压缩——消息每被改写10%会导致读者可感知的毒性信号损失9.7%、礼貌信号损失7.8%，且由于不同敌意程度的消息被改写后几乎相同，即便重新训练的读者也只能恢复39%的丢失毒性信号。

    

    写作助手在越来越多的日常消息被阅读之前对其进行润色，将其改写为流畅、礼貌的文字。此前顶尖研究将这一效应描述为同质化，即发送者发出的文本在词汇和风格多样性上的减少。然而，我们发现更大的效应发生在接收者端：润色压缩了读者借以判断发送者敌意、粗鲁或痛苦程度的信号。消息每被改写百分之十，读者可恢复的毒性信号就损失9.7%，礼貌信号损失7.8%，而讽刺、共情、情感和主题的信号损失不足1%。更重要的是，即使在润色后的文本上重新训练，读者也只能恢复39%的丢失毒性信号，因为不同敌意程度的消息变得几乎一模一样。在六种人工标注的社交信号和四种开源权重的润色工具上，这种损失集中在最具敌意和最粗鲁的消息上，并可追溯至……（原文截断）

    arXiv:2611.38526v1 Announce Type: new  Abstract: Writing assistants polish a growing share of everyday messages before they are read, rewriting them into fluent, courteous prose. Top-leading studies characterize the effect as homogenization, measured as reduced lexical and stylistic diversity of the text that leaves the sender. However, we find that a larger effect lies at the receiver: polishing compresses the signals from which a reader judges how hostile, rude, or distressed the sender is. Each ten percent of a message rewritten costs 9.7% of the toxicity signal a reader recovers and 7.8% of the politeness signal, against under 1% for irony, empathy, sentiment, and topic. More importantly, even a reader retrained on polished text recovers only 39% of the lost toxicity signal, because differently hostile messages become nearly the same text. Across six human-annotated social signals and four open-weight polishers, the loss concentrates on the most hostile and rudest messages and trac
    
[^186]: 流形预训练工程：正确的几何、正确的时间、正确的位置

    Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place

    [https://arxiv.org/abs/2611.38504](https://arxiv.org/abs/2611.38504)

    提出流形预训练工程技术，通过辅助损失将概念表征拉向目标流形上的对应点，可将稀缺算术数据下预训练模型的留出准确率从18%提升至70%，且多种先验联合使用无干扰、可将达到同等最终准确率所需的训练量缩减至原来的8-30%。

    

    可解释性研究已经对语言模型表征概念时所依赖的流形（如数字的螺旋结构）进行了编目，但大多是为了描述已训练好的模型。我们将这些流形转化为一种训练技术——流形预训练工程：一种辅助损失，将每个条目的表征拉向目标流形上属于它自己的那个点。螺旋先验将在稀缺算术数据上预训练的53M模型的留出集加法准确率从18%提升至70%（对整个训练过程取平均，每个模型均使用其最佳学习率）；该增益在最高1.07B参数的所有模型规模上都成立，并且在数据量固定的情况下随模型规模增大而增长。六种先验联合使用（其中五种具有编码答案的目标），在所有六个概念上都提高了留出集准确率且未检测到相互干扰；借助这些先验，模型只需8-30%的训练量即可达到无先验最佳模型的最终准确率。在我们训练的最大模型1.07B上……

    arXiv:2611.38504v1 Announce Type: cross  Abstract: Interpretability has catalogued the manifolds on which language models represent concepts, such as a helix for numbers, but mostly to describe trained models. We turn them into a training technique, manifold pretraining engineering: an auxiliary loss that pulls each item's representation towards its own point on a target manifold. A helix prior raises the held-out addition accuracy of a 53M model pretrained on scarce arithmetic data from 18% to 70% (averaged over training, each model at its best learning rate); the gain holds at every size up to 1.07B parameters and, with the amount of data fixed, grows with model size. Six priors used together, five with targets that encode the answers, raise held-out accuracy, averaged over training, on all six concepts without detected interference; with them, a model reaches the final accuracy of the best model without priors after only 8-30% of training. At 1.07B, the largest model we train, they 
    
[^187]: 面向相关工作写作的诊断性反馈：一个片段级基准

    Towards Diagnostic Feedback for Related Work Writing: A Span-Level Benchmark

    [https://arxiv.org/abs/2611.38499](https://arxiv.org/abs/2611.38499)

    该论文提出了相关工作写作中片段级写作问题检测的新基准，建立了涵盖格式、无支撑论断、连贯性和缺乏综合的四类错误分类体系并构建了标注数据集，实验发现编码器模型在片段精确定位上优于提示方法。

    

    相关工作部分是学术写作的核心，然而以往的研究主要集中于文本生成和引用分类，而非对文本中写作问题的分析。为了支持这一场景下的模型评估，我们提出了针对相关工作部分的片段级错误检测任务，并引入了一个包含四个类别的分类体系：格式、无支撑论断、连贯性、缺乏综合。我们基于 NLPeer 构建了一个标注数据集，包含137篇文档和395个片段，并使用 GPT-5 生成了1,100个合成训练片段。利用该数据集，我们对用于检测写作问题片段的基于提示的基线方法和编码器模型进行了基准测试，同时为较短的“无支撑论断”片段设计了引用感知的后处理流程。编码器模型在片段定位方面优于提示方法，而提示方法倾向于识别宽泛的区域但缺乏精确的边界。我们还发现合成片段与真实片段在……（原文此处截断）

    arXiv:2611.38499v1 Announce Type: new  Abstract: The Related Work section is central to academic writing, yet prior work has largely focused on generation and citation classification rather than the analysis of writing issues within the text. To support model evaluation in this setting, we formulate span-level error detection for Related Work sections and introduce a taxonomy of four categories: Format, Unsupported Claim, Coherence, and Lacks Synthesis. We construct an annotated dataset from NLPeer with 137 documents and 395 spans, and generate 1,100 synthetic training spans using GPT-5. Using this dataset, we benchmark prompting-based baselines and encoder models for detecting writing issue spans, alongside a citation-aware post-processing pipeline for short Unsupported Claim spans. Encoder models outperform prompting approaches in span localization, while prompting methods tend to identify broad regions without precise boundaries. We also find that synthetic spans match real spans st
    
[^188]: FOLBench：一个基于逻辑的评估套件，通过基于一阶逻辑形式自然语言的图语义度量来评估开放式回答

    FOLBench: A Logic-Grounded Evaluation Suite for Evaluating Open-Ended Responses using Graph-Based Semantic Metrics on First-Order Logic form of Natural Language

    [https://arxiv.org/abs/2611.38479](https://arxiv.org/abs/2611.38479)

    FOLBench是一个基于逻辑的评估套件，通过将自然语言转换为一阶逻辑并采用基于图的对称语义度量，为开放式回答提供可解释、确定性、可验证且可组合的评估信号。

    

    评估人类或大型语言模型的开放式回答仍然是一个根本性的挑战。现有的度量方法——从BLEU和ROUGE到基于嵌入的相似度以及LLM-as-a-judge——都难以捕捉逻辑忠实性、结构一致性和语义蕴含关系。本文的成果是FOLBench，一个基于逻辑的评估套件，其中包含通过解析由自然语言翻译而来的一阶逻辑所构建的基于图的度量。该对称度量套件及其组合方式用于比较候选自然语言与黄金参考答案的一阶逻辑形式。FOLBench提供可解释、确定性、可验证且可组合的评估信号。本文还共享了一个参数高效微调的小型语言模型，以促进从自然语言到一阶逻辑的翻译。此外，该微调后的语言模型还使用AWQ量化技术进行了量化处理。

    arXiv:2611.38479v1 Announce Type: new  Abstract: Evaluating open-ended responses from humans or large language models (LLMs) remains a fundamental challenge. Existing metrics ranging from BLEU and ROUGE to embedding-based similarity and LLM-as-a-judge struggle to capture logical fidelity, structural consistency, and semantic entailment. The outcome of this paper entails FOLBench, a logic-grounded evaluation suite that consists of graph-based metrics built from parsing the First-Order Logic (FOL) translated from Natural Language (NL). The suite of symmetric metrics and its composition compares the First-Order Logic forms of candidate Natural Language and gold references. FOLBench provides interpretable, deterministic, verifiable, and compositional evaluation signals. A parameter efficient fine-tuned small language model is also shared to facilitate translations from Natural Language (NL) to First-Order Logic (FOL). In addition, this fine-tuned language model is quantized using AWQ quant
    
[^189]: CAPTURE：最小化观看时间以实现可靠的时间视频定位

    CAPTURE: Minimizing Watch Time for Reliable Temporal Video Grounding

    [https://arxiv.org/abs/2611.38466](https://arxiv.org/abs/2611.38466)

    CAPTURE 利用冻结视频定位模型对候选时间段的概率，通过精确动态规划与共形校准，在保证给定成功率的前提下返回包含满足所需 tIoU 片段的最短观看内容，从而最小化用户需要观看的视频时长。

    

    视频定位模型通常用一个单一的时间段来回答文本查询，但并不保证该时间段确实与所请求的时刻相匹配。我们提出这样的问题：为了以规定的概率找到一个匹配的视频片段，一个人最少需要观看视频的多少内容。先前的共形定位方法会将答案扩展到包含整个时刻，然而观看者实际只需要包含一个满足规定时间交并比要求的片段的视频内容。我们提出 CAPTURE，它利用冻结的定位模型在候选时间段上的概率，来寻找包含此类片段的较短视频内容。对于 tIoU 至少为 0.5 的情况，其精确动态规划方法保证了在给定模型覆盖率水平下实现最小可能的观看时间。随后在留出样本上进行共形校准，以确定应返回多少视频内容才能满足所要求的成功率。我们建立了边际覆盖率保证，以及相对于可访问真实条件分布的 oracle 的高概率观看时长上界。

    arXiv:2611.38466v1 Announce Type: cross  Abstract: Video grounding models typically answer a text query with a single time span, without guaranteeing that it matches the requested moment. We ask how little of the video a person must watch to find a matching clip with a prescribed probability. Prior conformal grounding can widen an answer to contain the whole moment, although a viewer only needs footage containing one clip at the required temporal intersection-over-union (tIoU). We introduce CAPTURE, which uses a frozen grounder's probabilities over candidate spans to find short footage that contains such a clip. For tIoU of at least 0.5, its exact dynamic program guarantees minimum possible watch time at a given model coverage level. Conformal calibration on held-out examples then determines how much footage to return to meet the requested success rate. We establish marginal coverage and a high-probability watch-duration bound relative to an oracle with access to the true conditional d
    
[^190]: 潜在安全探针：有害输入检测并不能验证行为安全性

    Latent Safety Probes: Harmful-Input Detection Does Not Validate Behavioural Safety

    [https://arxiv.org/abs/2611.38465](https://arxiv.org/abs/2611.38465)

    本文提出十一关卡的验证契约，通过在四个开源模型家族与五个安全场景上的系统审计证明，潜在安全探针识别有害输入的能力并不能验证行为安全性——其表观优势取决于比较器选择与评估协议，只有能预测模型实际响应（如 0.983 AUROC）的探针才具有真正的评估价值。

    

    潜在安全探针（latent safety probes）能以低成本读取模型激活值，但若要将其用于行为评估，需要证据证明它们不仅能识别有害请求，还能预测模型的实际响应。我们提出了一个包含十一个关卡的验证契约，并将其应用于四个开源指令微调模型家族和五个安全场景。该审计发现，比较器的选择和评估协议是决定探针表观优势的关键因素。另一项提交后的补充研究采用了内容组划分、仅基于训练集的模型选择以及新的监督式读取器。结果显示，一个固定层、仅依赖提示（prompt-only）的读取器在 Llama 上针对由评审模型得出的行为标签达到了 0.983 AUROC，并且能够在有害请求内部区分安全与不安全的响应。在独立外部数据源上，冻结输入读取器超过了冻结词法基线，为输入迁移能力提供了独立证据。白盒扰动则在所测试的存档 S01 配置之间颠倒了探针排名，并且迁移至……（原文在此处截断）

    arXiv:2611.38465v1 Announce Type: new  Abstract: Latent safety probes read model activations at low cost. Their use in behavioural evaluation requires evidence that they predict model responses, beyond recognising harmful requests. We introduce an eleven-gate validation contract and apply it across four open instruction-tuned families and five safety scenarios. The audit identifies comparator choice and evaluation protocol as determinants of a probe's apparent advantage. A separate post-submission study uses content-group splits, training-only model selection and new supervised readers. A fixed-layer, prompt-only reader reaches 0.983 AUROC against judge-derived behavioural labels on Llama. It also distinguishes safe from unsafe responses within harmful requests. Frozen input readers exceed a frozen lexical baseline on an external source, providing distinct evidence for input transfer. White-box perturbations reverse rankings across the tested archived S01 configurations and transfer ac
    
[^191]: 视觉批评何时有益、何时有害：面向科学绘图生成的结构化反馈

    When Visual Critique Helps and Hurts: Structured Feedback for Scientific Plot Generation

    [https://arxiv.org/abs/2611.38442](https://arxiv.org/abs/2611.38442)

    提出用“先描述当前图形、再将诊断转化为代码修复指令”的结构化视觉批评取代自由形式批评，在 MatPlotBench 上平均提升了多个骨干模型的科学绘图生成得分，但仅部分模型的增益具有统计显著性，从而揭示了视觉反馈何时有益、何时有害。

    

    科学可视化对代码生成智能体来说是一个极具挑战性的场景：绘图程序可能正确执行，但渲染出的图形仍可能违背用户预期的图表类型、视觉编码、布局或注释。我们在 MatPlotBench 上复现了 MatPlotAgent 风格的流水线，并研究其视觉反馈阶段能否变得更加明确。受文本空间视觉想象的启发，我们用结构化批评器取代自由形式的视觉批评，该批评器先对当前图形进行描述，再将诊断结果转化为代码修复指令。我们在基于参考和基于查询条件的评分标准评估器下，评估了直接生成、零样本思维链、复现的智能体流水线以及结构化批评器。结构化批评器在三个骨干模型上均提升了平均评分标准得分，不过只有 Gemini 3 Flash 的增益在完整基准上的自助法置信区间不包含零。分桶与案例级分析（摘要在此处截断）

    arXiv:2611.38442v1 Announce Type: cross  Abstract: Scientific visualization is a demanding setting for code-generating agents: a plotting program may execute correctly while the rendered figure still violates the user's intended chart type, visual encoding, layout, or annotations. We reproduce a MatPlotAgent-style pipeline on MatPlotBench and study whether its visual feedback stage can be made more explicit. Inspired by text-space visual imagination, we replace free-form visual critique with a structured critic that first describes the current figure and then converts the diagnosis into code repair instructions. We evaluate direct generation, zero-shot chain-of-thought, the reproduced agent pipeline, and the structured critic under both reference-based and query-conditioned rubric evaluators. The structured critic raises mean rubric scores across three backbones, although only the Gemini 3 Flash gain has a full-benchmark bootstrap interval excluding zero. Bucketed and case-level analys
    
[^192]: 在微调语言模型之前预测记忆化

    Predicting Memorization Before Fine-Tuning Language Models

    [https://arxiv.org/abs/2611.38437](https://arxiv.org/abs/2611.38437)

    该研究提出一种无需微调目标模型即可预测微调记忆化的方法——通过从预训练基础模型提取特征，并利用单次微调运行的记忆标签训练分类器，在六个领域和三个模型家族上均达到至少 0.9 的 ROC-AUC。

    

    众所周知，语言模型会记忆并在日后复述其训练数据，当数据涉及敏感信息时会引发严重的安全担忧。微调数据通常是私密且具有专有性质的，因此实践者若能在训练开始之前就得知哪些序列将被记住，将大有裨益。现有的预测微调记忆化的方法仍然需要对目标模型进行部分训练。我们证明，可以在完全不微调目标模型的情况下预测该模型的记忆化。我们从预训练的基础模型中计算特征，并基于单次微调运行得到的记忆标签拟合一个分类器，以预测未来的微调运行将记住哪些序列。该分类器在六个领域（FineWeb、Enron、PG-19、The Stack、OpenWebMath、WildChat）和三个模型家族（Pythia、Qwen-2.5、Llama-3.2）的大多数情况下均达到至少 0.9 的 ROC-AUC。此外，仅在单一领域、模型家族和模型规模上训练的分类器即可预测……（原文摘要此处截断）

    arXiv:2611.38437v1 Announce Type: new  Abstract: Language models are known to memorize and later regurgitate their training data, raising serious concerns when it is sensitive. Fine-tuning data is often private and proprietary, so a practitioner benefits from knowing which sequences will be memorized before training begins. Existing methods for predicting fine-tuning memorization still require partially training the target model. We show that memorization in a target model can be predicted without fine-tuning that model at all. We compute features from the pretrained base model and fit a classifier on memorization labels from a single fine-tuning run to predict the sequences future runs will memorize. This classifier reaches an ROC-AUC of at least 0.9 in most cases across six domains (FineWeb, Enron, PG-19, The Stack, OpenWebMath, WildChat) and three model families (Pythia, Qwen-2.5, Llama-3.2). Moreover, a classifier trained on a single domain, model family, & model size predicts memo
    
[^193]: 等等……我刚才在做什么？压缩方法如何塑造编码智能体在任务与元认知立场上的连续性——一项案例分析

    Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance

    [https://arxiv.org/abs/2611.38421](https://arxiv.org/abs/2611.38421)

    该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。

    

    当LLM编码智能体的上下文窗口被填满时，压缩机制会用更短的内容替换其历史记录。压缩（上下文压缩）方法通常依据相关信息是否得以保留、或压缩后的智能体在基准测试上的表现来评判。我们则转而探究：智能体在压缩后是否延续了压缩前正在进行的任务方向。在Pi编码智能体框架中，我们将Pi默认的模型摘要与两种替代方案进行比较：透明压缩-pi（TC，我们自己的设计）以及pi-vcc（一个采用类似方法的第三方扩展）。我们在一次智能体编码会话的自然案例上测试了它们：使用本地模型（Qwen3.8-27B）的智能体已确定了任务的解决方案，但在首次压缩后、尚未构建任何东西之前，却改变了方向并产出了一种变通方案。我们在压缩发生前对该会话进行分叉，每组各运行35次并变换不同的压缩器。结果表明，TC显著更多地延续了压缩前的任务方向。

    arXiv:2611.38421v1 Announce Type: new  Abstract: When an LLM coding agent's context window fills, compaction replaces its history with something shorter. Compaction (context compression) methods are usually judged by whether relevant information survives or how a compacted agent performs on benchmarks. We instead ask whether the agent carried on in its task as it was doing before compaction. In the Pi coding-agent harness, we compare Pi's default model summary with two alternatives: transparent-compact-pi (TC), our own design, and pi-vcc, a third-party extension taking a similar approach. We tested them on a natural case from an agentic-coding session, in which an agent using a local model (Qwen3.8-27B) settled on a solution to its task, but after its first compaction, before building anything, changed course and produced a workaround. We forked the session just before compaction and varied the compactor over 35 runs per arm. TC continued the pre-compaction direction significantly more
    
[^194]: 在语言模型调查模拟中，提升个体层面一致性的提示词变更可能会恶化分布拟合

    Prompt changes that raise individual-level agreement in language model survey simulations can worsen distributional fit

    [https://arxiv.org/abs/2611.38418](https://arxiv.org/abs/2611.38418)

    研究发现，在语言模型调查模拟中，能够提高个体层面预测一致性的提示词变更反而可能恶化总体分布拟合，说明改善个体预测的提示工程策略并不必然提升群体层面的模拟效果。

    

    大型语言模型可以模拟调查回答，但提示词的变更可能会以不同的方式影响个体预测和总体分布。研究使用三个模型，基于六个人口社会学变量，预测了2022年综合社会调查（General Social Survey）中340名受访者对疫苗的两种态度。六种提示词在党派认同出现的位置以及个人画像的呈现方式上有所不同。在基准提示词下，六个模型-题目组合中有四个的加权一致性低于交叉验证的有序逻辑回归基准。在正式调查风格的提示词中，将党派认同放在首位后，经过错误发现率（FDR）校正，两个模型在联邦监管信心这一态度上的加权一致性有所提升。第三个模型的较小提升未能通过校正，且平方误差并未降低。从党派立场的平均值来看，正式提示词提高了Claude Sonnet 4.6的加权一致性，却恶化了其在该态度上的分布拟合，与其他情况不同（摘要在此处截断）。

    arXiv:2611.38418v1 Announce Type: new  Abstract: Large language models can simulate survey responses, but a prompt change may affect individual predictions and aggregate distributions differently. Three models predicted two vaccine attitudes of 340 respondents in the 2022 General Social Survey from six sociodemographic variables. Six prompts varied where party identification appeared and how profiles were presented. Under the base prompt, weighted agreement was below a cross-validated ordered logit benchmark in four of six model-item combinations. Placing party identification first in a formal survey-style prompt raised weighted agreement on confidence in federal oversight in two models after false discovery rate correction. The third model's smaller gain did not survive correction and came without lower squared error. Averaged across party positions, formal prompts raised Claude Sonnet 4.6's weighted agreement but worsened its distributional fit for that attitude, unlike in the other 
    
[^195]: 面向航天器机构健康监测的大语言模型推理蒸馏

    LLM Rationale Distillation for Spacecraft Mechanism Health Monitoring

    [https://arxiv.org/abs/2611.38396](https://arxiv.org/abs/2611.38396)

    本研究将多个大语言模型教师蒸馏到小型学生模型中用于航天器机构健康监测，发现教师模型的零样本得分和推理过滤器通过率均无法预测学生模型性能，而通过过滤的推理样本数量才是学生性能的关键预测指标。

    

    我们研究了从大语言模型进行推理蒸馏，用于电机驱动航天器展开铰链的健康监测。数据为带有四个诊断标签的模拟寿命试验记录。我们通过LoRA将11个LLM教师模型蒸馏到一个Qwen2.5-3B-Instruct学生模型中。测试使用一个分布内数据划分和三个分布外数据划分，分别在温度、硬件个体或传感器噪声上产生偏移。我们的核心问题是如何选择教师模型。教师模型的零样本得分无法预测其学生模型的得分（九个教师模型的Spearman ρ = -0.07，p = 0.88），我们的推理过滤器通过率同样无法预测。而学生模型的得分与通过过滤器的推理样本数量呈正相关（ρ = 0.92）。输出格式崩溃的两个学生模型恰好来自推理文本最长的两个教师模型，但由于仅有两个案例，这只是一种事后观察到的模式。对两个被测试的教师模型，仅使用推理文本的训练均告失败。仅使用标签训练的对照组……（摘要原文在此处截断）

    arXiv:2611.38396v1 Announce Type: cross  Abstract: We study rationale distillation from large language models (LLMs) for health monitoring of a motor-driven spacecraft deployment hinge. The data are simulated life-test records with four diagnostic labels. We distill 11 LLM teachers into a Qwen2.5-3B-Instruct student with LoRA. Tests use one in-distribution split and three out-of-distribution splits that shift temperature, hardware individuals, or sensor noise. Our question is how to choose the teacher. A teacher's zero-shot score did not predict its student's score (Spearman \r{ho} = -0.07 over nine teachers, p = 0.88), and neither did the pass rate of our rationale filter. Student scores tracked the number of rationales that passed the filter (\r{ho} = 0.92). The two students that collapsed in output format came from the two teachers with the longest rationales, a post hoc pattern with two cases. Rationale-only training failed for both teachers tested. A label-only control trained on 
    
[^196]: 边际门控级联重排序：逐查询深度选择是否优于固定Top-k？

    Margin-Gated Cascade Reranking: Does Per-Query Depth Selection Beat a Fixed Top-k?

    [https://arxiv.org/abs/2611.38368](https://arxiv.org/abs/2611.38368)

    本文提出边际门控级联重排序（MGCR），利用廉价交叉编码器分数中的首个大幅落差逐查询决定强重排序器处理的前缀深度，将强重排序器调用减少14-17倍且性能不降，但实验证明其收益源于截断而非逐查询自适应——固定重排序前三名即可达到同等效果。

    

    强大的交叉编码器重排序器计算代价高昂，这促使我们只对每个查询所需的候选数量应用它们。我们研究了这一思想的一个简单的免训练实例——边际门控级联重排序（MGCR）：先用一个廉价的交叉编码器对50个候选进行评分，再由一个强交叉编码器对排名靠前的前缀重新排序，其长度由廉价分数中的第一个大幅落差逐查询确定。我们在SciFact、NFCorpus和FiQA数据集上，结合词法检索和稠密检索两种第一阶段检索方式对其进行评估。在默认设置下，MGCR相比重排序全部50个候选，可减少14-17倍的强重排序器调用次数，建模的重排序延迟降低4.5-5.0倍。然而，这种节省并非来自逐查询自适应：在全部六种设置中，默认设置与始终重排序前三名等价（配对等价性在±0.01 nDCG@10以内）；将MGCR确定的前缀长度随机重新分配给不同查询，nDCG@10的变化小于0.007，经过多重比较校正后，24项测试中无一显著。

    arXiv:2611.38368v1 Announce Type: new  Abstract: Strong cross-encoder rerankers are expensive, which motivates applying them only to as many candidates as each query needs. We study a simple training-free instance of this idea, margin-gated cascade reranking (MGCR): a cheap cross-encoder scores 50 candidates, and a strong cross-encoder re-sorts a top prefix whose length is set per query by the first large gap in the cheap scores. We evaluate it on SciFact, NFCorpus, and FiQA with lexical and dense first stages. At its default setting MGCR uses 14-17x fewer strong-reranker calls than reranking all 50 candidates, with 4.5-5.0x lower modelled reranking latency. The saving does not come from per-query adaptation. In all six settings the default is equivalent to always reranking the top three (paired equivalence within +/-0.01 nDCG@10); reassigning MGCR's prefix lengths to random queries changes nDCG@10 by less than 0.007, with none of 24 tests significant after multiple-comparison correcti
    
[^197]: 在人类读到姓名之前：匹配简历上的身份线索如何塑造大语言模型的招聘决策

    Before a Human Reads the Name: How Identity Cues on Matched R\'esum\'es Shape LLM Hiring Decisions

    [https://arxiv.org/abs/2611.38336](https://arxiv.org/abs/2611.38336)

    本研究通过将2,484份匹配简历补全为仅身份呈现线索不同的十二个版本并模拟完整HR工作流程，发现简历上的身份线索会系统性地影响大语言模型的薪资估算、职位推荐和录用理由。

    

    招聘决策决定了候选人的机会和薪酬，但当简历透露出性别、种族或背景信息时，即使资历完全相同，决策也可能随之改变。关于大语言模型（LLM）在招聘中应用的研究通常只改变较窄范围的身份线索、仅考察一种招聘输出或固定评估者角色，并报告出各不相同的优势模式。我们模拟了一个从简历到推荐的人力资源（HR）工作流程：2,484份匿名简历中的每一份都被补全为十二个版本（两种性别乘以六个群体），各版本拥有完全相同的工作经历、教育背景和技能，因此只有人为构建的与人口特征相关的呈现线索存在差异（姓名和敬称、代词、一个隶属关系及语言条款，以及带有性别编码的描述词）。五个大语言模型分别以普通招聘人员或资深HR专家的身份阅读每个版本，进行薪资估算、职位推荐并撰写决策理由。在完整档案指令下，男性版本……

    arXiv:2611.38336v1 Announce Type: cross  Abstract: Hiring decisions determine a candidate's opportunities and pay, but they can change when a r\'esum\'e reveals gender, race or background, even with identical qualifications. Studies of large language models (LLMs) in hiring often vary a narrower set of identity cues, examine one hiring output or fix the evaluator role, and report differing patterns of advantage. We simulate a human-resources (HR) workflow from r\'esum\'e to recommendation: 2,484 anonymized r\'esum\'es are each completed into twelve versions (two genders by six groups) with identical work history, education and skills, so that only constructed demographic-associated presentation cues differ (name and honorific, pronouns, an affiliation and language clause, and gender-coded descriptors). Five LLMs read every version as a regular recruiter or a senior HR expert, estimate a salary, recommend jobs and write a rationale. Under the entire-profile instruction, the male version
    
[^198]: 你感到眩晕吗？一个能感知自身精度的语言模型

    Do You Feel Dizzy? A Language Model That Senses Its Own Precision

    [https://arxiv.org/abs/2611.38324](https://arxiv.org/abs/2611.38324)

    该论文通过手工构建感觉标记并只训练新增的连接线路（不改动模型原有权重），赋予语言模型感知自身运行数值精度的能力，使其能以高达99.9%的准确率识别九种量化精度格式且不损害数学能力。

    

    当感官发生冲突时我们会感到眩晕，而且我们能够说出这种感受。语言模型在很大程度上对自身运行的底层环境毫无感知，因此日益复杂和分布式部署中出现的细微错误目前只能依赖外部工具来识别。我们认为模型应当是关于自身状态的最可信来源，因此我们赋予它感知自身运行精度的能力。不附加感官的普通训练无法区分最精细的格式，所以我们把设计与学习结合起来：我们手工构建了一个“感觉标记”，其信号由精度本身的舍入行为写入；添加了负责广播并连接这种感官的神经元；并且只训练这些连接线路，模型原有的每一个权重都保持不变。在 llama.cpp 的 ARM CPU 后端上，来自不同系列的两种模型能够说出自己正运行于九种精度（从32位浮点数到2位整数）中的哪一种，准确率分别达到 99.9% 和 98.9%，且数学准确率没有显著变化。因果测试证实了……（原文在此处截断）

    arXiv:2611.38324v1 Announce Type: new  Abstract: We feel dizzy when our senses conflict, and we can say so. Language models are largely unaware of the substrate they run on, so the subtle errors of increasingly complex and distributed deployments currently rely on external tools to be identified. We argue that the model should be the source of truth about its own condition, and we give it a sense of its running precision. Training without an added sense cannot tell the finest formats apart, so we combine design with learning. We hand-build a sensory token whose signal is written by the rounding of the precision itself, add neurons that broadcast and wire this sense, and train only the wiring, leaving every weight the model uses untouched. On llama.cpp's ARM CPU backend, two models from different families then name which of nine precisions they run at, from 32-bit floats to 2-bit integers, in 99.9% and 98.9% of trials, with no significant change in math accuracy. Causal tests confirm th
    
[^199]: 两种视角，两种强度：面向上下文忠实大语言模型的因子化对比解码

    Two Views, Two Strengths: Factorized Contrastive Decoding for Context-Faithful Large Language Models

    [https://arxiv.org/abs/2611.38311](https://arxiv.org/abs/2611.38311)

    提出因子化对比解码（FCD），将完整提示词与分别只替换指令和只替换段落的两个视图进行对比并赋予各自独立的强度，使大语言模型在反事实段落上更忠实于上下文，相比采样方法提升 7.2 个百分点。

    

    大语言模型即使在提示词中的段落更新或与其记忆内容相矛盾时，也常常返回记忆中的事实。对比解码通过放大完整提示词下与修改后视图下预测之间的差异来应对这一问题。然而，现有方法主要调节这种差异的强度，且共享同一个视图——即仅保留问题，这既移除了段落，也改变了引用该段落的指令。通过每次只替换一个组件，我们发现段落对预测的影响远大于指令，而指令主要在段落与记忆事实相矛盾时发挥作用。基于这些发现，我们提出了因子化对比解码（FCD），它将完整提示词与两个视图进行对比：一个仅替换指令，另一个仅替换段落，并且每个视图拥有各自的对比强度。在六个模型和五个段落基准上，FCD 在反事实段落上比采样方法提升了 7.2 个百分点，且不会损害……（摘要原文在此处被截断）

    arXiv:2611.38311v1 Announce Type: new  Abstract: Large language models often return a memorized fact although the passage in their prompt updates or contradicts it. Contrastive decoding counters this by amplifying the difference between predictions under the full prompt and under a modified view of it. However, existing methods mainly tune the strength of this difference and share one view, the question alone, which removes the passage and also changes the directive that refers to it. Replacing one at a time, we find that the passage moves predictions many times more than the directive, which acts mainly where the passage contradicts the memorized fact. Based on these findings, we propose factorized contrastive decoding (FCD), which contrasts the full prompt with two views, one replacing only the directive and one replacing only the passage, each with its own strength. On six models and five passage benchmarks, FCD gains 7.2 points over sampling on counterfactual passages without compr
    
[^200]: BamNLP情感中心：迈向情感分析多任务模型的泛化

    The BamNLP Emotion Hub: Towards Generalizing Models for Multiple Tasks in Emotion Analysis

    [https://arxiv.org/abs/2611.38303](https://arxiv.org/abs/2611.38303)

    该论文提出了BamNLP情感中心网站，以统一格式汇集48个情感语料库及其对应模型，并通过跨语料库评估系统揭示了情感分析模型在不同语料库间的泛化能力。

    

    文本中的情感分析包含多个任务，从情感类别分类、效价与唤醒度回归，到认知评价预测、情感成分检测，以及情感体验者与刺激物的标注。这些任务各自都在具有不同标签集、标注视角和文本类型的语料库上进行研究。在一个语料库上训练的模型很少在另一个语料库上进行评估。因此，想要分析自己文本的从业者不知道应该信任哪个模型，研究人员也不知道哪些现象仍待解决。为了使当前状况更加透明，我们提出了BamNLP情感中心，这是一个网站，以统一格式汇集了48个情感语料库（其中24个来自我们团队，24个来自其他团队）、在每个语料库及语料库组合上训练的模型，以及每个模型在每个语料库上的评估结果。跨语料库评估显示，模型的中位数性能达到原有性能的65%。

    arXiv:2611.38303v1 Announce Type: new  Abstract: Emotion analysis in text comprises several tasks, from the classification of emotion categories over valence and arousal regression to appraisal prediction, emotion component detection, and the labeling of experiencers and stimuli. Each of these tasks has been studied on corpora with their own label sets, annotation perspectives, and kinds of text. Models trained on one corpus are rarely evaluated on another. Therefore, practitioners who want to analyse their own texts do not know which model to trust, and researchers do not know which phenomena remain unsolved. To make the current situation more transparent, we present the BamNLP Emotion Hub, a website that brings together 48 emotion corpora (24 of our own and 24 of other groups) in one format, models trained on each corpus and on combinations of corpora, and the evaluation of every model on every corpus. The cross-corpus evaluation shows that models reach a median of 65% of the perform
    
[^201]: 基于熵触发KV刷新的稀疏注意力

    Sparse Attention with Entropy-Triggered KV Refresh

    [https://arxiv.org/abs/2611.38285](https://arxiv.org/abs/2611.38285)

    提出SparseRepairer方法，利用稀疏下一词元熵作为触发信号执行KV刷新（通过全注意力重新计算并替换缓存的KV状态），从而修复高熵步骤中由稀疏解码累积错误导致的性能退化。

    

    稀疏注意力降低了使用全注意力训练的语言模型每步解码的成本。然而，它可能会延长生成序列并降低准确率，额外的生成词元抵消了每步节省的成本。我们发现，稀疏注意力的错误在下一词元全注意力熵较高的步骤中危害最大：仅在这些步骤应用稀疏注意力，其准确率下降远比在相同数量的随机步骤中应用稀疏注意力更为严重。我们进一步发现，在这些高熵步骤中，大部分性能下降源于早期稀疏解码过程中累积到键值（KV）缓存中的错误，因此即使在这些步骤对整个缓存进行注意力计算，仍会导致性能下降。基于这些发现，我们提出了SparseRepairer，该方法利用稀疏下一词元熵来触发KV刷新——一种全注意力计算，重新计算并替换缓存的KV状态，从而产生稠密的下一词元分布

    arXiv:2611.38285v1 Announce Type: new  Abstract: Sparse attention reduces the per-step decoding cost of language models trained with full attention. However, it can lengthen generations and lower accuracy, offsetting the per-step savings with additional tokens. We find that sparse-attention errors are most detrimental at steps where the full-attention next-token entropy is high: applying sparse attention only at these steps degrades accuracy far more than applying it at an equal number of random steps. We further find that at these high-entropy steps, most of the degradation stems from errors accumulated into the key-value (KV) cache during earlier sparse decoding, so even attending to the entire cache at such steps results in performance degradation. Motivated by these findings, we propose SparseRepairer, a method which uses sparse next-token entropy to trigger a KV refresh - a full-attention pass that recomputes and replaces the cached KV states to yield the dense next-token distribu
    
[^202]: 开放权重模型中的选择性能力移除

    Selective Capability Removal in Open-Weight Models

    [https://arxiv.org/abs/2611.38283](https://arxiv.org/abs/2611.38283)

    现有的事后遗忘与参数定位方法均无法在开放权重模型中可靠地选择性移除特定能力，实验揭示出隐性知识残留、微调快速恢复、精度转换抹除更新等四种反复出现的失败模式。

    

    我们测试了现有的事后遗忘和参数定位方法能否从开放权重模型中选择性移除某项能力、抵御微调和消融攻击，并保持邻近技能完好无损。在针对公开模型（参数量从67M到8B）中事实回忆与代码执行的良性代理实验中，没有任何一种方法能做到。实验中反复出现四种失败模式。第一，那些拒绝直接提问或丢失补全排序准确率的模型，在候选排序或是否型查询下仍能识别出正确答案。第二，针对Perl编程的宽幅多层编辑遭遇了陡峭的执行性能断崖，导致无法可靠地提前停止；而渐进式单层编辑仅用8个微调样本就能恢复至少一半的损失性能。第三，将fp32训练状态转换为bf16会同时抹除温和的遗忘更新和恢复更新，因此基于训练精度读取权重和权重差异会误导对部署行为的判断。

    arXiv:2611.38283v1 Announce Type: cross  Abstract: We tested whether existing post-hoc unlearning and parameter-localization methods can selectively remove a capability from an open-weight model, withstand fine-tuning and abliteration attacks, and leave neighboring skills intact. Across benign-proxy experiments on factual recall and code execution in public models (67M to 8B parameters), none of them did. Four failure modes recurred. First, models that refused direct questions or lost completion-ranking accuracy still identified true answers under candidate-ranking or Yes/No queries. Second, broad multi-layer edits on Perl programming hit sharp execution cliffs that prevented reliable early stopping, while gradual single-layer edits recovered at least half of their lost performance from 8 fine-tuning examples. Third, casting fp32 training states to bf16 erased gentle unlearning and recovery updates alike, so training-precision reads and weight diffs misrepresented deployed behavior. Fo
    
[^203]: MOLDCAST：基于单一内积的矛盾检索

    MOLDCAST: Contradiction Retrieval with a Single Inner Product

    [https://arxiv.org/abs/2611.38271](https://arxiv.org/abs/2611.38271)

    MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。

    

    矛盾检索是一项要求系统在大规模语料库中找出与输入查询陈述相矛盾的段落的任务。以往研究认为余弦相似度无法表达这种关系。我们提出了MOLDCAST，一个矛盾检测器，其得分仅为单一内积，因此任何标准向量索引都能将其应用于整个语料库。MOLDCAST通过学习到的槽位来描述每个段落，其设计理念是：当两个段落在它们共同承诺的槽位上取值不同时，二者便产生冲突。在标准基准测试中，MOLDCAST的表现与当前最先进的方法SparseCL相当，且索引规模缩小了40%。然而，我们发现这些基准测试在很大程度上仅凭段落本身即可解答。为此，我们基于真实的维基百科修订记录构建了一个新基准，消除了这一捷径。在该新基准上，MOLDCAST将矛盾段落排在混淆段落之上的频率是SparseCL的三倍。分析表明，其取值充当了……的指纹（原文在此处截断）。

    arXiv:2611.38271v1 Announce Type: new  Abstract: Contradiction retrieval is a task that asks a system to find, in a large corpus, the passages that contradict an input query statement. Past work has argued that cosine similarity cannot express this relation. We present MOLDCAST, a contradiction detector whose score is a single inner product, so that any standard vector index can apply it to a whole corpus. MOLDCAST describes each passage by learned slots, designed so that two passages clash when their values differ in slots to which both commit. On the standard benchmarks, MOLDCAST performs on par with SparseCL, the current method, with a 40% smaller index. However, we find that these benchmarks can largely be solved from the passage alone. We therefore build a new benchmark from real Wikipedia revisions that removes this shortcut. On it, MOLDCAST ranks contradictions above their confounders three times as often as SparseCL. An analysis shows that its values act as fingerprints of the 
    
[^204]: PAN 2：联合概念与感知建模实现世界模拟与模拟性推理

    PAN 2: Joint Conceptual and Perceptual Modeling Enables World Simulation and Simulative Reasoning

    [https://arxiv.org/abs/2611.38268](https://arxiv.org/abs/2611.38268)

    PAN 2是一个开源世界模型，通过在生成式潜变量预测架构中联合大语言模型（预测概念状态）与从零预训练的潜变量扩散模型（预测感知状态），实现了对动作后果的世界模拟与行动前的模拟性推理。

    

    物理智能，即在物理世界中行动所必需的对物理世界的理解，需要一个根植于“亚里士多德式”可观测结果世界的模型，而不仅仅是“柏拉图式”的抽象表征世界。这样的世界模型必须通过推理概念信息（例如，会发生什么）和感知信息（例如，看起来是什么样子）来模拟动作如何改变世界，从而产生可与真实观测对照验证的预测，使智能体能够在行动之前推理其各种选择的后果。为此，我们构建了PAN 2——一个满足上述需求的开源世界模型：它在生成式潜变量预测（GLP）架构中，将一个预训练大型语言模型（LLM）与我们在大规模视觉数据上从零开始预训练的潜变量扩散模型（LDM）相结合，其中LLM以结构化、基于时间的方式预测下一个概念状态，LDM则预测相应的感知状态。（注：原摘要在此处被截断）

    arXiv:2611.38268v1 Announce Type: cross  Abstract: Physical intelligence, the understanding of the physical world necessary for acting within it, requires a model grounded in an "Aristotelian" world of observable consequences, rather than only a "Platonic" world of abstract representations. Such a world model must simulate how actions change the world by reasoning about conceptual (e.g., what happens) and perceptual information (e.g., what it looks like) to produce predictions that can be checked against observations, letting an agent reason about the outcomes of its choices before acting. We build PAN 2, an open-source world model for these requirements, by combining a pretrained large language model (LLM), which predicts the next conceptual state as a structured, time-grounded description, with a latent diffusion model (LDM) we pretrain from scratch on large-scale visual data to predict the corresponding perceptual state, within a generative latent prediction (GLP) architecture. We e
    
[^205]: 一致性并非忠实性：将VLM人格卡作为合成视觉受众进行审计

    Agreement Is Not Fidelity: Auditing VLM Personas as a Synthetic Visual Audience

    [https://arxiv.org/abs/2611.38245](https://arxiv.org/abs/2611.38245)

    本研究审计了由真实评分者画像构建的VLM合成视觉受众，发现其与人类评分的一致性可能源于校准和提示词等因素而非人格卡本身的忠实性——在照片上无人格提示反而更准确，绘画上的优势也无法归因于人格卡。

    

    合成受众是指让一个视觉-语言模型（VLM）以多个由简短画像描述的观众身份多次作答，被提议用来代替人类对图像进行评判和改进。与人类评审团的一致性并不能证明这些人格卡是忠实的，因为校准、评分人群的构成、固定的群体偏移、提示词措辞以及选择方式都可能各自产生这种一致性。我们审计了一个冻结的Qwen2-VL-7B-Instruct合成受众，其人格卡根据真实评分者的记录画像撰写，采用贪婪解码对来自三个数据集的照片和绘画进行评分，并将每一类一致性与其可能解释该一致性的对照方法配对比较。在人类评分上进行相同的留出集校准后，无人格的提示词对每张照片平均评分的预测比有人格的提示词更准确。有人格的提示词在绘画上更准确，但两种提示词在绘画上也存在差异，因此这一增益不能单独归因于人格卡本身。

    arXiv:2611.38245v1 Announce Type: cross  Abstract: Synthetic audiences, in which one vision-language model (VLM) answers many times as viewers described by short profiles, are proposed as stand-ins for people who judge and refine images. Agreement with a human panel does not show that the personas are faithful, because calibration, the composition of the scored panel, fixed group offsets, prompt wording and selection can each produce it. We audit a frozen Qwen2-VL-7B-Instruct audience whose cards are written from real raters' recorded profiles, rating photographs and paintings from three datasets with greedy decoding, and pair each kind of agreement with a comparator that could explain it. After identical held-out calibration on human ratings, a persona-free prompt predicts each photograph's mean rating more accurately than the persona prompt. The persona prompt is more accurate on paintings, where the prompts also differ, so this gain cannot be assigned to the cards alone. Across disj
    
[^206]: SwaFlow：用于研究黎曼流语言模型在训练与规模维度上变化的完全开放套件

    SwaFlow: A Fully Open Suite for Studying Riemannian Flow Language Models Across Training and Scale

    [https://arxiv.org/abs/2611.38244](https://arxiv.org/abs/2611.38244)

    该论文发布了完全开放的SwaFlow套件，包含150M至3B参数的超球面流语言模型及其自回归孪生模型，在2万亿词元上训练并释放了386个完整训练状态，使研究者能够首次系统地研究黎曼流语言模型随训练进程和规模扩展的演变规律。

    

    黎曼流语言模型在弯曲流形上对文本进行连续破坏，但迄今为止发布的该类模型都是参数量接近1亿的最终检查点，无法展示这些模型如何随规模扩展和训练进程而变化。我们发布了SwaFlow，这是一个完全开放的超球面流语言模型套件，参数量从1.5亿到30亿，基于Dolma 3 Mix的2万亿词元进行训练，并配有在相同数据上训练的自回归孪生模型。所有训练运行共享同一数据顺序，发布的代码可以精确重新生成该顺序，直至还原任何检查点背后的具体文档。我们发布了386个完整训练状态，每次运行每400亿词元保存一个，直至2万亿词元。该套件以一个最终的30亿参数模型收尾，该模型经过干净前缀的中间训练，并由其保存的训练状态经权重平均得到。随着规模扩大，保留集损失和无条件生成能力均有提升，模型从噪声中恢复词元的能力日益超越其嵌入表所能保证的范围。在标准训练计划下，以干净的（摘要在此处截断）

    arXiv:2611.38244v1 Announce Type: cross  Abstract: Riemannian flow language models corrupt text continuously on a curved manifold, but the models of this family released so far are final checkpoints near 0.1B parameters, which do not show how these models change with scale and over training. We release SwaFlow, a fully open suite of hyperspherical flow language models from 150M to 3B parameters trained on 2T tokens of Dolma 3 Mix, with autoregressive twins on the same data. All runs share one data order, which the released code can regenerate down to the documents behind any checkpoint. We release 386 full training states, one every 40B tokens up to 2T for each run. The suite ends in a final 3B model, mid-trained with clean prefixes and weight-averaged from its saved states. With scale, held-out loss and unconditional generation improve, and models recover tokens from noise increasingly far beyond what their embedding table guarantees. Under the standard schedule, conditioning on clean
    
[^207]: 表征匹配会让拒绝行为更难被消融吗？——迭代线性攻击的受控研究

    Does Representation Matching Make Refusal Harder to Ablate? A Controlled Study of Iterated Linear Attacks

    [https://arxiv.org/abs/2611.38228](https://arxiv.org/abs/2611.38228)

    该受控研究发现，在微调中引入均值匹配结合知识蒸馏的表征匹配，可将消融拒绝行为所需的迭代线性攻击秩从K=4推迟到K=11，同时保持无害提示上的低拒绝率且不损害模型的通用能力。

    

    从残差流中投影某一方向可以抑制经过指令微调的语言模型的拒绝行为。我们探究在微调过程中引入表征匹配，能否在保持模型对无害提示的低拒绝率的同时，延缓这种抑制效果。我们变化了均值匹配、协方差匹配、知识蒸馏和词元池化等多种设置，并与拒绝特征对抗训练（ReFAT）进行比较。在排除最后20%源层的迭代攻击协议下，有害提示拒绝率的逐点95% Wilson上界首次降至30%以下的秩为：未修改的Llama检查点在K=4，而采用均值匹配结合知识蒸馏（Mean + KD）的方法在K=11（该秩在开发数据上选定）。这些交叉点描述的是每个条件下单一检查点的结果。Mean + KD在干净的MMLU、GSM8K和HellaSwag测试中分数与基线相当或更高。当使用全部源层时，Mean + KD首次交叉出现在K=3，而未修改的检查点直到K=20仍未观察到交叉。

    arXiv:2611.38228v1 Announce Type: new  Abstract: Projecting a direction from the residual stream can suppress refusal in instruction-tuned language models. We ask whether representation matching during fine-tuning delays suppression while keeping refusal on harmless prompts low. We vary mean matching, covariance matching, distillation, and token pooling, and compare with Refusal Feature Adversarial Training (ReFAT). Under an iterated protocol excluding the final 20% of source layers, the first observed rank at which the pointwise 95% Wilson upper bound for harmful-prompt refusal fell below 30% was $K=4$ for the untouched Llama checkpoint and $K=11$ for mean matching with knowledge distillation (KD), selected on development data. These crossings describe one checkpoint per condition. Clean MMLU, GSM8K, and HellaSwag scores were similar or higher for Mean + KD. With all source layers, Mean + KD first crossed at $K=3$ and the untouched checkpoint had no observed crossing through $K=20$. U
    
[^208]: TesseraKV：基于共同检索的KV分页

    TesseraKV: KV Paging via Co-retrieval

    [https://arxiv.org/abs/2611.38220](https://arxiv.org/abs/2611.38220)

    提出TesseraKV，以“键是否会被共同检索”这一统一原则同时指导KV分页的页面构建（协方差加权几何划分）与页面评分（感知离散度的评分），有效缓解长上下文生成中的内存带宽瓶颈。

    

    智能体工作负载越来越多地在长上下文中运行，导致KV缓存快速增长，使内存带宽成为生成过程中的主要瓶颈。KV分页通过保留缓存、同时在每个解码步骤中仅检索所需的页面来缓解这一开销。KV分页存在两个关键挑战：如何将键分组为页面，以及如何对页面进行评分以供检索。现有方法使用启发式规则构建页面，并用单独的准则为页面评分。相反，这两个决策应当源自一个共同目标：页面中的键是否可能被一起检索。我们提出TesseraKV，它从共同检索这一概念出发统一推导页面构建与页面评分：当键在某个注意力头的查询分布下注意力logits倾向于共同变化时，它们应共享同一页面。这一共同原则产生了一种用于划分键的协方差加权几何结构，以及一种感知离散度的评分方法……

    arXiv:2611.38220v1 Announce Type: new  Abstract: Agentic workloads increasingly operate over long contexts, causing KV caches to grow rapidly and making memory bandwidth a major bottleneck during generation. KV paging alleviates this cost by retaining the cache while retrieving only the pages needed at each decoding step. There are two critical challenges in KV paging: how keys are grouped into pages and how pages are scored for retrieval. Existing methods construct pages using heuristics, and score those pages using a separate criterion. These two decisions should instead be derived from a common objective: whether the keys in a page are likely to be retrieved together. We propose TesseraKV, which derives both page construction and page scoring from co-retrieval: keys should share a page when their attention logits tend to vary together under the query distribution of a head. This common principle yields a covariance-weighted geometry for partitioning keys and a spread-aware score for
    
[^209]: Skill-Venus：迈向面向智能体的技能搜索

    Skill-Venus: Towards Agent-Oriented Skill Search

    [https://arxiv.org/abs/2611.38132](https://arxiv.org/abs/2611.38132)

    该论文提出了面向智能体的技能搜索框架 Skill-Venus，通过技能搜索元技能使 LLM 智能体能够在任务执行过程中按需自主查询、检查并加载技能，并构建基于技能的合成数据流水线来训练该技能搜索模型。

    

    随着大语言模型（LLM）智能体越来越依赖外部技能来解决复杂任务，从庞大的技能库中有效检索有用技能变得至关重要。然而，现有的技能搜索方法主要依赖用户的初始请求，忽视了智能体在执行任务过程中不断演化的能力需求。为了解决这一局限，我们提出了 Skill-Venus，一个面向智能体的技能搜索框架，它通过一个技能搜索元技能实现了按需获取技能的新范式。智能体利用该元技能自主地为当前步骤构建查询、检查候选技能、加载合适的技能，并在出现新需求时再次进行搜索。为这一范式训练技能搜索模型需要能够同时捕捉智能体在执行过程中搜索什么以及哪些技能能帮助它们推进任务的数据。为了获得这些数据，我们开发了一个基于技能的合成数据流水线，生成了近1……（原文摘要在此处截断）

    arXiv:2611.38132v1 Announce Type: cross  Abstract: As large language model (LLM) agents increasingly rely on external skills to solve complex tasks, effectively retrieving useful skills from large repositories has become essential. However, existing skill search methods primarily rely on the initial user request, overlooking the evolving capability needs that arise as agents execute tasks. To address this limitation, we introduce Skill-Venus, an agent-oriented skill search framework that enables a new paradigm of on-demand skill acquisition through a skill-search meta-skill. Agents use the meta-skill to autonomously formulate queries for the current step, inspect candidate skills, load suitable ones, and search again as new needs arise. Training a skill search model for this paradigm requires data that capture both what agents search for during execution and which skills help them make progress. To obtain these data, we develop a skill-grounded synthesis pipeline that produces nearly 1
    
[^210]: 驶出循环：权重空间编程能否增加推理能力？

    Steering Out of the Loop: Does Weight-Space Programming Add Reasoning Ability?

    [https://arxiv.org/abs/2611.38097](https://arxiv.org/abs/2611.38097)

    论文提出“超范围测试”方法，揭示权重空间编程带来的推理准确率提升主要源于释放模型已有能力（如消除思考循环）而非增加新的推理能力，因为仅关闭思考模式即可恢复93%的收益。

    

    推理准确率的提升可能来自释放模型已具备的能力，或来自增加模型原本无法解决的新问题；针对权重空间编程这一备受关注的编辑方法，我们发现其收益主要来自能力释放。针对循环推理模型，我们提出了“超范围测试”：该方法估计未编辑模型在八种解码修复下的经验可达范围，并对照仅解码参考、基于模型自身答案的微调以及蒸馏的正向对照，来评判超出该范围的正确答案。在被审计的编辑案例中，一个AI智能体修改了Qwen3.5-0.8B权重的0.016%，据报道使MATH-500准确率提升了40.2分。我们发现，仅关闭思考模式就能恢复我们所复现收益的93%，且该编辑在始终循环问题上的正确答案几乎全部位于解码可达范围之内，对照方法的结果也是如此。在完成样本匹配的条件下，关闭思考模式的未编辑模型在MATH-500和GSM8K上解决的超范围问题数量多于该编辑后的模型。

    arXiv:2611.38097v1 Announce Type: cross  Abstract: Accuracy gains in reasoning can come from releasing ability a model already has or from adding problems it can newly solve; for the headline edit of weight-space programming, we find mostly release. For looping reasoning models, we introduce the beyond-reach test: it estimates the unedited model's empirical reach under eight decoding fixes and reads correct answers beyond that reach against decoding-only references, fine-tunes on the model's own answers and a distilled positive control. In the audited edit, an AI agent changed 0.016% of Qwen3.5-0.8B's weights, raising MATH-500 accuracy by a reported 40.2 points. Disabling thinking alone recovers 93% of the gain we reproduce, and nearly all of the edit's correct answers on always-looping problems lie within the decoding reach, as do the controls'. Matched on finished samples, the unedited model with thinking off solves more problems beyond reach than the edit on MATH-500 and GSM8K. The 
    
[^211]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^212]: 共同的遗漏，个别的额外发现：基于大语言模型的政策证据分析中的多模型一致性与文档长度

    Shared Misses, Individual Extras: Multi-Model Agreement and Document Length in LLM-Based Policy Evidence Analysis

    [https://arxiv.org/abs/2611.38035](https://arxiv.org/abs/2611.38035)

    研究发现多个大语言模型在政策证据分析中的遗漏高度重叠（四模型合计遗漏22%，接近单一最佳模型的23%），因此多模型集成无法显著弥补证据遗漏，而各模型独有的额外发现大多不可靠。

    

    语言模型可以逐条要求地将政策文件与治理框架进行核对。我们探讨的问题是：应该运行一个模型还是多个模型，以及长文档是否必须分块阅读。在一项小规模研究中，四个模型分别对照《健康数据治理原则》在六个法律领域的50个核心要素，评估了中国的《个人信息保护法》（15页）和马来西亚的《个人数据保护法》（100页），每个模型共产生300个评估单元格。两名人类编码员（事先不知道任何模型的结论）对每部法律检查了60个单元格，并加权推广到所有单元格。研究结果表明，各模型的遗漏是共同的，而它们的额外发现是个别的。假如四个模型的证据遗漏相互独立，它们合计只会遗漏中国法律中约1%的证据；但实际上它们共同遗漏了22%，而单独使用最全面的模型也只遗漏23%。仅由单个模型标记的单元格中，26次里只有4次确实含有证据；而所有四个模型都标记的单元格中，19次里有18次含有证据。

    arXiv:2611.38035v1 Announce Type: cross  Abstract: Language models can check a policy document against a governance framework one requirement at a time. We ask whether to run one model or several, and whether long documents must be read in pieces. In a small-scale study, four models assessed China's Personal Information Protection Law (15 pages) and Malaysia's Personal Data Protection Act (100 pages) against the 50 core elements of the Health Data Governance Principles in six areas of law, 300 cells each. Two human coders, who were not told what any model had concluded, checked 60 cells per law, weighted back to all cells.   The models' misses were shared and their extra findings were individual. Had the four missed evidence independently, together they would have missed about 1% of the evidence in China's law; they missed 22%, against 23% for the most thorough model alone. Cells that only one model flagged held evidence 4 times in 26; cells all four flagged held it 18 times in 19. Mor
    
[^213]: 读懂图像所隐含的信息：视觉-语言模型中的视觉观点挖掘

    Reading What Images Imply: Visual Opinion Mining in Vision-Language Models

    [https://arxiv.org/abs/2611.38012](https://arxiv.org/abs/2611.38012)

    该论文提出了视觉观点挖掘这一新任务，将结构化观点挖掘扩展至无伴随文本的图像，构建了包含5,239张图像和7,406个观点的标注数据集，并通过四个诊断探针揭示了当前视觉-语言模型在观点描述能力与视觉证据定位能力之间的显著差距。

    

    同一张图像中的人们可以对不同目标表达不同的态度。捕捉这些差异有助于图像描述传达参与者如何回应场景。我们提出了视觉观点挖掘（Visual Opinion Mining），将结构化观点挖掘扩展到没有伴随文本的图像上。每个观点将持有者、目标、表达和情感极性与支持该观点的视觉证据相关联。我们对5,239张图像标注了7,406个观点，并设计了四个诊断探针。通过改变空间和文本引导，这些探针能够区分解释、定位和发现三种能力。我们对视觉-语言模型的分析表明，更强的观点描述能力可能伴随着更弱的视觉证据定位能力。即使提供了表达性线索的文字描述，这些线索仍然难以在图像中定位。适应性调整在观点发现方面比线索定位更能带来一致的改进，而单持有者场景中的强大性能可能会掩盖多持有者场景中被遗漏的态度。

    arXiv:2611.38012v1 Announce Type: cross  Abstract: People in the same image can express different attitudes toward different targets. Capturing these distinctions helps image descriptions convey how participants respond to a scene. We introduce Visual Opinion Mining, extending structured opinion mining to images without accompanying text. Each opinion links a holder, target, expression, and polarity to supporting visual evidence. We annotate 5,239 images with 7,406 opinions and design four diagnostic probes. By varying spatial and textual guidance, the probes separate interpretation, localization, and discovery. Our analysis of vision-language models shows that stronger opinion descriptions can accompany weaker evidence grounding. Expressive cues remain difficult to locate even when their descriptions are supplied. Adaptation improves discovery more consistently than cue localization, while strong single-holder performance can mask missed attitudes in multi-holder scenes. Refining evid
    
[^214]: 面向复杂性偏移下涌现语言的测试时自适应

    Towards Test-Time Adaptation for Emergent Language under Complexity Shifts

    [https://arxiv.org/abs/2611.37985](https://arxiv.org/abs/2611.37985)

    该论文提出了一种发送方侧的测试时自适应框架，利用发送方内部的自我博弈目标优化消息生成，使涌现语言系统能够应对测试时实例复杂性偏移的挑战。

    

    涌现通信研究已经在指称博弈中实现了高度协调，诱导出类似于语言符号系统的离散协议。尽管在多样化涌现语言设置下已有大量研究工作，但仍存在一个关键缺口：当测试实例需要比训练时更精细的区分或遇到更加难以分辨的干扰项时，会发生什么？然而，在涌现语言设置中，发送方策略在训练后是固定的，当测试实例变得更加复杂时，它无法生成信息量更大的消息，尽管我们通常对语言的灵活性和适应性抱有期望。为了解决这种部署时的不匹配问题，我们引入了一种发送方侧的测试时自适应框架，该框架仅使用发送方内部的自我博弈目标来优化消息生成。虽然这一概念代表了一个通用框架，我们特别采用向量量化涌现语言对其进行了实例化和评估。

    arXiv:2611.37985v1 Announce Type: cross  Abstract: Emergent communication research has achieved high coordination in referential games, inducing discrete protocols that resemble language-like symbol systems. Despite extensive work across diverse emergent-language settings, a key gap remains: what happens when test instances demand finer distinctions or far more confusable distractors than in training? In emergent-language setups, however, the sender policy is fixed after training, leaving it unable to produce a more informative message when test instances become more complex, despite the expectation we place on the flexibility and adaptability of language. To address this deployment-time mismatch, we introduce a sender-side test-time adaptation framework that optimizes message generation using only the sender's internal self-play objective. While this concept represents a general framework, we specifically instantiate and evaluate it using a Vector-Quantized Emergent Language (VQ-EL) a
    
[^215]: 与大语言模型的互动增加了对难民的支持

    Interactions with large language models increase support for refugees

    [https://arxiv.org/abs/2611.37984](https://arxiv.org/abs/2611.37984)

    本研究设计了一系列基于对话的大语言模型干预措施（如共情对话和沉浸式角色扮演），并通过三个预注册实验证明与LLM的简短互动能显著提升公众对难民的支持度，为改变公众态度提供了一种可扩展的新策略。

    

    许多国家对难民的公众支持度仍然有限，尤其是提高支持度的可扩展策略依然稀缺。在本研究中，我们测试了与大语言模型（LLM）进行简短对话是否能够积极改变人们对难民的态度及相关政策支持。为此，我们引入了一系列基于对话的LLM干预措施，旨在促进反思、共情和换位思考，这些干预包括：（1）鼓励自我反思的访谈式互动，（2）以共情为重点的对话，以及（3）沉浸式角色扮演。作为对比，我们还测试了（4）提供事实纠正的辟谣条件。我们在三个大型预注册实验（总计N = 1358）中对这些干预措施进行了评估。在研究1（N = 554，英国）中，我们发现以共情为重点的干预和角色扮演干预均具有显著的被试内效应。例如，角色扮演干预显著提高了支持度……

    arXiv:2611.37984v1 Announce Type: cross  Abstract: Public support for refugees remains limited across many countries, and, in particular, scalable strategies to increase support are still scarce. Here, we test whether brief conversations with large language models (LLMs) can positively shift attitudes toward refugees and related policy support. For this, we introduce a set of dialogue-based LLM interventions designed to promote reflection, empathy, and perspective-taking; these include: (1) an interview-style interaction to encourage self-reflection, (2) an empathy-focused dialogue, and (3) an immersive roleplay. For comparison, we also test (4) a debunking condition that provides factual corrections. We evaluate these interventions across three large, preregistered experiments ($N = 1358$ in total). In Study 1 ($N = 554$, U.K.), we find significant within-subject effects for both the empathy-focused and the roleplay intervention. For example, the roleplay intervention increased suppor
    
[^216]: Undercurrent：面向实时LLM推理的生产级激活探测

    Undercurrent: Production-Grade Activation Probing for Live LLM Inference

    [https://arxiv.org/abs/2611.37983](https://arxiv.org/abs/2611.37983)

    Undercurrent是一个开源Python库，可在生产环境中对实时LLM推理的内部激活进行探测，支持内联（可中止请求）和异步（零延迟开销）两种模式，从而在问题文本输出前检测欺骗、有害意图等不良特性。

    

    在大语言模型（LLM）内部激活上训练的探测器能够检测欺骗、有害意图和毒性等特性，通常在任何问题文本被输出之前就能发现。然而，现有的读取激活值的工具是为离线可解释性研究而构建的，无法在承载生产流量的服务引擎中运行。我们提出了Undercurrent，这是一个开源（Apache-2.0）Python库，可以在模型生成时对其内部状态运行激活探测器。通过声明式YAML规范来选择要捕获哪些张量、在哪些层和标记位置捕获，以及由哪个探测器接收这些数据。每个提取点既可以内联运行（在生成路径上，探测器可以在下一个标记生成之前中止请求），也可以异步运行（在具有明确溢出策略的有界每请求队列上运行，从而确保观测不会给响应增加延迟）。内联探测器可以通过超时进行限制……

    arXiv:2611.37983v1 Announce Type: cross  Abstract: Probes trained on the internal activations of large language models (LLMs) can detect properties such as deception, harmful intent and toxicity, often before any problematic text has been emitted. Existing tooling for reading activations, however, is built for offline interpretability research and does not run inside the serving engines that host production traffic. We present Undercurrent, an open-source (Apache-2.0) Python library that runs activation probes on a model's internal state while it generates. A declarative YAML specification selects which tensors to capture, at which layers and token positions, and which probe receives them. Each extraction point runs either inline, on the generation path where a probe can abort the request before the next token, or asynchronously, on bounded per-request queues with explicit overflow policies so observation adds no latency to the response. Inline probes may be bounded by a timeout with f
    
[^217]: 泄漏、记忆与时间留出法的局限：审计大语言模型对三期癌症试验完成情况的预测

    Leakage, Recall and the Limits of Temporal Holdouts: Auditing LLM Forecasts of Phase 3 Cancer Trial Completion

    [https://arxiv.org/abs/2611.37981](https://arxiv.org/abs/2611.37981)

    该研究通过对675项三期癌症试验的审计揭示，用大语言模型预测临床试验结果时存在两大隐患——注册库数据本身会泄漏结果信息（实际/计划入组比单独即可达到0.755的AUC），且模型仅凭设计字段就能识别出43-69%试验的确切身份，表明表面上的高分可能源于数据泄漏和记忆而非真正的预测能力，从而质疑了时间留出评估的有效性。

    

    大语言模型（LLM）正日益被提议作为临床试验结果的预测器，但模型在过往试验上取得的高分，可能反映的是输入中包含的结果信息，或是模型记住的结果，而非对试验设计的真正理解。我们在ClinicalTrials.gov上的675项三期癌症试验中对这两种情况进行了审计，用完全相同的提示词对四个大语言模型（Claude Opus 5.5、GPT-5.5、Gemini 3.6 Flash和DeepSeek V4.1 Flash）进行零样本评分，并公开了所有回复。首先，注册库本身泄漏了结果：一项被中止的试验所记录的入组人数只统计其在中止前入组的患者。利用注册库的版本历史，我们证明仅凭实际入组人数与计划入组人数之比，就能以0.755的AUC对试验结果进行排序，高于使用全部字段的梯度提升树（0.716）。其次，模型“认识”这些试验：仅凭设计字段，它们就能为43%至69%的试验返回准确的NCT标识符，而仅包含标识符和标题的提示词……

    arXiv:2611.37981v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly proposed as forecasters of clinical-trial outcomes, but a high score on past trials can reflect outcome information in the input, or outcomes the model remembers, rather than an understanding of the trial design. We audit both on 675 Phase 3 cancer trials from ClinicalTrials.gov, scoring four LLMs (Claude Opus 5.5, GPT-5.5, Gemini 3.6 Flash and DeepSeek V4.1 Flash) zero-shot on identical prompts, and we release every reply. First, the registry leaks the outcome: a stopped trial's recorded enrolment counts only the patients enrolled before it stopped. Using registry version histories, we show that the ratio of actual to planned enrolment alone ranks trials at an AUC of 0.755, above a gradient-boosted tree on all fields (0.716). Second, the models know the trials. From design fields alone they return the exact NCT identifier for 43-69% of trials, and a prompt with only the identifier and titl
    
[^218]: 语言模型在撤回后会重新思考吗？表征支持撤回下的信念修正

    Do Language Models Rethink After Retraction? Characterizing Belief Revision Under Support Withdrawal

    [https://arxiv.org/abs/2611.37980](https://arxiv.org/abs/2611.37980)

    该论文首次系统表征了大语言模型在证据支持被撤回后的信念修正能力，发现模型在结论本应保持不变时准确率从100%骤降至46.7%，即难以区分“应撤回”与“应保留”的结论，而针对性微调可显著提升各领域内的撤回后表现。

    

    大语言模型（LLM）必须在证据发生变化时修正其判断，然而撤回支持并不总是意味着需要撤回结论。替代性证据可能仍然能够支持该结论，这要求LLM重新审视剩余的证据。我们在一个受控的选择任务和三个推理基准上评估了这种能力，其中包含需要保持答案不变或需要改变答案的案例。在十个开源权重的大语言模型上，支持撤回经常破坏正确的判断。即使在简单的选择任务上，当答案应当保持不变时，准确率会从100%降至46.7%，而当答案应当改变时准确率则为93.1%。明确的重新评估指令带来的改进有限，而针对性的微调能够显著提升各领域内的撤回后准确率，但跨领域的收益则较为适中且不稳定。我们的发现揭示了“对支持撤回做出反应”与“保留仍然有依据的结论”之间的差距，表明……（原文摘要在此处截断）

    arXiv:2611.37980v1 Announce Type: cross  Abstract: Large language models (LLMs) must revise their judgments when evidence changes, yet withdrawing support does not always require withdrawing the conclusion. Alternative evidence may still justify it, requiring LLMs to reconsider what remains. We evaluate this ability across a controlled selection task and three reasoning benchmarks, with cases requiring answer preservation or change. Across ten open-weight LLMs, support withdrawal frequently disrupts correct judgments. Even on the simple selection task, accuracy falls from 100% to 46.7% when the answer should remain unchanged, compared with 93.1% when it should change. Explicit reassessment instructions offer limited improvement, while targeted fine-tuning substantially improves post-retraction accuracy within each domain, with modest and variable gains across domains. Our findings expose a gap between reacting to support withdrawal and preserving justified conclusions, showing that tar
    
[^219]: 残差流中的时间：语言模型如何编码时间视界

    Time in the Residual Stream: How Language Models Encode Temporal Horizon

    [https://arxiv.org/abs/2611.37970](https://arxiv.org/abs/2611.37970)

    该论文发现语言模型在残差流中以近似对数线性的方式（类似韦伯-费希纳定律）编码时间视界，且其时间几何结构随模型深度渐进演化。

    

    理解时间视界对于大型语言模型（LLM）执行时间推理与规划任务至关重要，然而其表征机制仍鲜有研究。我们考察了七个LLM（参数规模从17亿到140亿，涵盖四个架构家族）中的时间视界表征，并比较了家族内部与跨家族的行为。通过将分级视界表征投影到由探针导出的时间方向上，我们发现视界在模型的每个深度均以近似对数线性的方式被编码（各模型平均R² > 0.90），这一模式与心理物理学中的韦伯-费希纳定律类似。这些表征的几何属性（如曲折度、中心核对齐CKA与贝蒂数）呈现出一致的规律，表明随着模型深度的增加，时间视界的几何结构会发生渐进变化。最后，通过Bhattacharyya能量比较线性引导路径与流形引导路径，（原文摘要在此处截断）。

    arXiv:2611.37970v1 Announce Type: cross  Abstract: Temporal Horizon understanding is crucial for Large Language Models (LLMs) to be able to execute temporal reasoning and planning tasks. However, its representational understanding remains fairly underexplored. We study temporal horizon representations in seven LLMs (1.7B to 14B parameters) spanning four architecture families, comparing both within- and across-family behavior. Projecting graded-horizon representations onto probe-derived temporal directions, we find that horizon is encoded approximately log-linearly at every depth (mean $R^2 > 0.90$ across models), a pattern analogous to the Weber-Fechner law of psychophysics. Geometric properties of these representations such as tortuosity, Centered Kernel Alignment and Betti numbers reveal consistent patterns which indicate progressive changes in temporal horizon geometry as the depth of the model increases. Finally, comparing linear and manifold steering paths by Bhattacharyya energy,
    
[^220]: 使用AWX重新定义帕累托前沿：一种具有成本感知多层级智能的群体原生智能体编排框架

    Redefining the Pareto Frontier with AWX, a Swarm-Native Agent Orchestration with Cost-Aware Multi-Tier Intelligence

    [https://arxiv.org/abs/2611.37962](https://arxiv.org/abs/2611.37962)

    AWX框架通过受群体智能启发的共识性信号协调异构大语言模型，以极低成本实现了与最先进前沿模型相当的准确率，重新定义了多模型系统的成本-质量帕累托前沿。

    

    大型语言模型的生产化部署面临成本与质量的两难困境：前沿模型在规模化应用时成本高昂，而更便宜的模型则会出现不可预测的失败。我们提出了Agent Weaver eXtreme（AWX），这是一个与领域无关的框架，通过受群体智能启发的共识性信号来协调异构的大语言模型。AWX以极低的成本实现了与最先进前沿大语言模型相当的准确率，重新定义了多模型系统的帕累托前沿。

    arXiv:2611.37962v1 Announce Type: cross  Abstract: Production deployments of large language models face a cost-quality dilemma: frontier models are expensive at scale, while cheaper models fail unpredictably. We present Agent Weaver eXtreme (AWX), a domain-agnostic framework that coordinates heterogeneous LLMs through swarm-intelligence-inspired stigmergic signals. AWX attains accuracy comparable to state-of-the-art frontier LLMs at a fraction of their cost, redefining the Pareto frontier for multi-model systems.
    
[^221]: 调和LLM后训练中的冲突信号

    Reconciling Conflicting Signals in LLM Post-Training

    [https://arxiv.org/abs/2611.37385](https://arxiv.org/abs/2611.37385)

    提出了首个三信号融合框架MOPA，将响应级验证结果、token级师生差异和教师适应信号统一映射为可比较的概率，并通过联合贝叶斯推断解决后训练中信号尺度不一致与更新方向冲突的问题。

    

    在语言模型自身生成的响应上进行训练可以利用三种互补的信号：响应级别的验证器结果、token级别的师生差异，以及由后训练引起的教师适应信号。然而，这些信号在尺度上各不相同，并可能给出相互冲突的更新方向，使得它们的联合集成极具挑战性。我们提出了MOPA（基于概率优势的多信号优化），这是首个三信号融合框架。MOPA将每个原始信号映射为“真实优势为正”的可比较概率，随后通过所有观测信号的联合贝叶斯推断，得到一个后验均值方向作为替代优势。由此产生的融合行为在多数投票和加权线性聚合之间进行插值。这种灵活性缓解了尺度主导问题，同时保留了用于冲突解决的信号强度。在数学和代码推理任务上的实验表明……

    arXiv:2611.37385v1 Announce Type: cross  Abstract: Training a language model on its own responses can exploit three complementary signals: a response-level verifier outcome, a token-level teacher-student discrepancy, and a teacher-adaptation signal induced by post-training. However, these signals differ in scale and can prescribe conflicting update directions, making their joint integration challenging. We introduce MOPA (Multi-Signal Optimization with Probabilistic Advantage), the first three-signal fusion framework. MOPA maps each raw signal to a comparable probability of the true advantage being positive. Joint Bayesian inference from all observed signals then yields a posterior mean direction that serves as the surrogate advantage. The resulting fusion behavior interpolates between majority voting and weighted linear aggregation. This flexibility mitigates scale dominance while preserving signal strength for conflict resolution. Experiments on mathematical and code reasoning show t
    
[^222]: cuDNN 线性注意力：面向 NVIDIA GPU 的优化 Mamba-2、GDN、GDP、KDA 和 GDN-2 内核

    cuDNN Linear Attention: Optimized Mamba-2, GDN, GDP, KDA, and GDN-2 Kernels for NVIDIA GPUs

    [https://arxiv.org/abs/2611.36424](https://arxiv.org/abs/2611.36424)

    NVIDIA 在 cuDNN 中发布了面向 Blackwell GPU 的五种线性注意力变体（Mamba-2、GDN、GDP、KDA、GDN-2）的开源优化融合内核，通过持久化内核设计等优化手段实现了超越现有最先进基线的加速。

    

    线性注意力用固定大小的循环状态取代了 Transformer 的 softmax 注意力，使得预填充阶段的运行时间随序列长度线性增长而非二次方增长，且每个解码步骤的运行时间保持恒定。许多近期模型采用了混合架构，其中部分层将密集注意力替换为线性注意力变体。cuDNN 现已在 Blackwell 架构（SM100、SM103）上发布针对五种线性注意力变体的优化融合内核：Mamba-2、门控 DeltaNet（GDN）、门控 DeltaProduct（GDP）、Kimi Delta Attention（KDA）和门控 DeltaNet-2（GDN-2），涵盖训练的前向和后向传播。所有内核均为开源，并随 cuDNN 一起发布，地址为 https://github.com/NVIDIA/cudnn-frontend。在本文中，我们详细介绍了相对于最先进基线实现加速的各项优化方法。我们从每次传递使用单个持久化内核开始进行内核设计。随后，在低 B·H 设定中……

    arXiv:2611.36424v1 Announce Type: new  Abstract: Linear attention replaces the softmax attention of Transformers with a fixed-size recurrent state, so that the runtime of prefill grows linearly rather than quadratically with the sequence length and the runtime of every decode step is constant in it. Many recent models have adopted a hybrid architecture where some layers swap dense attention for linear attention variants. cuDNN now ships optimized fused kernels for five linear attention variants, Mamba-2, Gated DeltaNet (GDN), Gated DeltaProduct (GDP), Kimi Delta Attention (KDA), and Gated DeltaNet-2 (GDN-2), on Blackwell (SM100, SM103), covering the training forward and backward passes. All of the kernels are open source and ship in cuDNN at https://github.com/NVIDIA/cudnn-frontend. In this paper, we walk through the optimizations that produce speedups over the state-of-the-art baselines. We start the kernel design from a single persistent kernel per pass. Then, in low $B \cdot H$ sett
    
[^223]: 循环Transformer：递归计算何时划算？

    Looped Transformers: When Does Recurrence Pay Off?

    [https://arxiv.org/abs/2611.35712](https://arxiv.org/abs/2611.35712)

    本文从架构、训练和推理三个设计维度对循环Transformer进行了统一分析，综合理论与实证证据阐明了在何种资源约束和评估条件下递归计算能带来模型质量或计算效率的提升。

    

    循环Transformer通过将共享的层或模块反复应用于不断演化的隐层表示，使计算得以加深而无需按比例增加模型规模，并且在某些架构中还能支持灵活的推理深度。尽管人们对循环Transformer的兴趣日益增长，但由于设计选择和评估设置的多样性，理解递归计算何时能够提升模型质量或计算效率仍然具有挑战性。本文从三个互补的设计维度——架构、训练和推理——对用于语言建模和NLP的循环Transformer进行了统一分析。除了对现有方法进行梳理之外，我们还综合了理论与实证证据，以识别共同的规律、刻画权衡关系，并考察递归计算在何种条件下是有益的。我们的分析强调，参数共享带来的收益取决于资源约束和评估……

    arXiv:2611.35712v1 Announce Type: cross  Abstract: Looped Transformers repeatedly apply shared layers or blocks to evolving hidden representations, enabling deeper computation without a proportional increase in model size and, in some architectures, flexible inference depths. Despite growing interest in looped Transformers, understanding when recurrent computation improves model quality or computational efficiency remains challenging due to the diversity of design choices and evaluation settings. In this paper, we present a unified analysis of looped Transformers for language modeling and NLP along three complementary design axes: architecture, training, and inference. Beyond organizing existing approaches, we synthesize theoretical and empirical evidence to identify common patterns, characterize trade-offs, and examine the conditions under which recurrent computation is beneficial. Our analysis highlights that the benefits of parameter sharing depend on resource constraints and evalua
    
[^224]: 技术报告 MEG2text：超越对齐的无创脑-文本解码

    Technical Report MEG2text: Beyond Alignment in Non-Invasive Brain-to-Text

    [https://arxiv.org/abs/2611.34686](https://arxiv.org/abs/2611.34686)

    MEG2text通过修正训练评估流程、脑-文本对齐、类别平衡读出与语言模型融合，在LibriBrain100词语排序任务上将平均Top-10平衡准确率提升至64.12%，比MEG-XL提高了16.92个百分点。

    

    无创脑-文本解码旨在无需手术的情况下从大脑活动中恢复语言。其核心挑战之一是将学习到的脑-语言表征转化为准确的词语预测。我们提出了MEG2text，这是一个解码系统，结合了修正后的训练与评估流程、脑-文本对齐、类别平衡的词语读出机制以及目标词语言模型融合。在LibriBrain100的词语排序任务上，MEG2text达到了64.12%的平均Top-10平衡准确率，在四个语料库上比已发表的MEG-XL提升了16.92个百分点，且在每个语料库上均有提升。受控对比实验表明，实现层面的修正和学习式读出机制都对这一提升有所贡献。候选词层面的分析揭示，某些词语虽然获得了有信息量的分数，却始终输给竞争候选词；而相同特征条件下的对比表明，学习分类规则可以在不改变表征的情况下提升解码效果。

    arXiv:2611.34686v1 Announce Type: new  Abstract: Non-invasive brain-to-text seeks to recover language from brain activity without surgery. A central challenge is turning learned brain-language representations into accurate word predictions. We present MEG2text, a decoding system that combines corrected training and evaluation, brain-text alignment, a class-balanced word readout, and target-word language-model fusion. On LibriBrain100's word-ranking task, MEG2text reaches 64.12% mean Top-10 balanced accuracy, improving on published MEG-XL by 16.92 percentage points across four corpora, with gains on each corpus. Controlled comparisons show that both implementation corrections and a learned readout contribute to this improvement. Candidate-level analysis reveals that some words receive informative scores yet consistently lose to competing candidates, while an identical-feature comparison shows that learning the classification rule improves decoding without changing the representation. Th
    
[^225]: 影响之下——受什么影响？影响函数的受控评估

    Under the Influence -- of What? A Controlled Evaluation of Influence Functions

    [https://arxiv.org/abs/2611.34373](https://arxiv.org/abs/2611.34373)

    这是首个通过受控数据划分重新训练的系统评估，验证了影响函数在GPT-2类模型中识别的“有影响力”训练样本确实与输出相关，但不总是直接承载目标属性，且相关性因任务设置而异。

    

    影响函数是一种有前景的方法，用于识别哪些训练样本对模型的输出负有责任。然而，迄今为止在大语言模型预训练层面的实证评估都只是假设它们按预期工作。这项工作是首个系统性评估“有影响力”样本是否真的具有与语言模型输出相关属性的研究，其方法是基于受控数据划分进行重新训练。我们在GPT-2类型的模型（6800万至56亿训练词元）中，针对两种设置（语言现象和事实知识），研究了三种著名的Hessian近似方法（GradSim、TrackStar、K-FAC）。我们发现，平均而言，“有影响力”的样本确实是相关的，但它们并不总是直接承载目标属性，且相关性的比例和类型因设置而异。

    arXiv:2611.34373v1 Announce Type: new  Abstract: Influence functions are a promising way to identify which training examples are responsible for a model's output. However, so far empirical evaluations on LLM pretraining level only assumed that they work as intended. This is the first work to systematically evaluate whether the 'influential' examples actually have properties relevant to a language model output, based on re-training with controlled data splits. We investigate three prominent Hessian approximation methods (GradSim, TrackStar, K-FAC) in two settings (linguistic phenomena and factual knowledge) in GPT-2 type models (68M-5.6B training tokens). We find that on average, the `influential' examples are indeed relevant, but they do not always bear the target properties directly, and the ratio and kind of relevance varies by setting.
    
[^226]: IRTIQA：以英语进化，以乌尔都语评估——智能体自我进化能否从英语迁移到乌尔都语及语码转换输入？

    IRTIQA: Evolving in English, Evaluated in Urdu -- Does Agent Self-Evolution Transfer from English to Urdu and Code-Switched Input?

    [https://arxiv.org/abs/2611.34303](https://arxiv.org/abs/2611.34303)

    该论文提出IRTIQA基准（包含对齐的英语、乌尔都语及语码转换任务变体），发现智能体自我进化虽能显著提升任务能力，但收益主要局限于英语，很少能弥合与乌尔都语及语码转换输入之间的语言性能差距。

    

    随着大语言模型智能体日益从自身经验中学习，它们学习和评估所用的任务几乎总是英语的。我们探究自我进化能否从英语迁移到乌尔都语，并发布了IRTIQA——一个由DROP、SNIPS、AppWorld和SkillsBench的相互对齐的英语版、乌尔都语翻译版和乌尔都语语码转换版变体组成的基准，该基准采用矩阵语言语码转换流水线构建并经过人工验证。借助IRTIQA，我们评估了三个自我进化框架——Tool-R0（自我博弈强化学习）、AgentEvolver（经验引导强化学习）和Autogenesis（协议级进化），并与各自未进化的基座模型进行对比。自我进化通常能提升能力：AgentEvolver在所有条件下将AppWorld目标完成率从近乎零提升至20%-36%，Autogenesis将SkillsBench通过率从16.48%提升至22.22%。但它很少能弥合语言差距：进化后的系统在英语上依然更强，DROP F1最高领先0.26，且该差距在多（语码转换任务）上最大（原文摘要在此处被截断）。

    arXiv:2611.34303v1 Announce Type: new  Abstract: As LLM agents increasingly learn from their own experience, the tasks they learn from and are evaluated on are almost always in English. We ask whether self-evolution transfers from English to Urdu, and release IRTIQA, a benchmark of aligned English, Urdu-translated, and Urdu code-switched variants of DROP, SNIPS, AppWorld, and SkillsBench, built with a matrix-language code-switching pipeline and human verification. Using IRTIQA, we evaluate three self-evolving frameworks, Tool-R0 (self-play RL), AgentEvolver (experience-guided RL), and Autogenesis (protocol-level evolution), against their unevolved backbones. Self-evolution often raises capability: AgentEvolver lifts AppWorld goal completion from near zero to 20-36% across all conditions, and Autogenesis improves SkillsBench pass rate from 16.48% to 22.22%. But it rarely closes the language gap. Evolved systems remain stronger in English, by up to 0.26 DROP F1, the gap is largest on mul
    
[^227]: 稳定的门控DeltaNet-2：理解与缓解循环状态不稳定性

    Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability

    [https://arxiv.org/abs/2611.34051](https://arxiv.org/abs/2611.34051)

    本文发现GDN-2训练失败源于擦除操作中读写方向不对称导致的循环状态指数级增长，并提出通过对称擦除与衰减调节残差写入来解决该问题，同时理论上证明了状态增长的O(√T)上界并保留分块并行计算能力。

    

    线性注意力凭借线性复杂度和固定大小的循环状态，为长序列建模提供了高效解决方案。门控DeltaNet-2（GDN-2）引入了对擦除和写入的独立通道级控制，增强了状态更新的表达能力以及上下文内检索能力，但它在长上下文训练中会出现训练失败。我们将这些失败归因于擦除过程中读取方向与修改方向之间的不对称性，这种不对称性产生了非正规（non-normal）的擦除算子，其方向性增益会在token之间累积，即使没有新的写入也会引发状态的指数级增长。为解决这一问题，我们提出了该模型，采用对称擦除以确保状态传播的非扩张性，并通过衰减调节的残差写入来保留写入的灵活性。在理论上，我们在保留分块并行计算的同时，建立了循环状态增长的 O(√T) 上界。在约16亿参数模型上的实验……（摘要原文在此处截断）

    arXiv:2611.34051v1 Announce Type: new  Abstract: Linear attention offers an efficient solution for long-sequence modeling via linear complexity and fixed-size recurrent states. Gated DeltaNet-2 (GDN-2) introduces independent channel-wise control over erasure and writing, enhancing state-update expressiveness and in-context retrieval, yet it suffers from training failures during long-context training. We trace these failures to the asymmetry between reading and modification directions during erasure, which yields non-normal erase operators whose directional gains accumulate across tokens, triggering exponential state growth even without new writes. To resolve this, we propose \model{}, employing symmetric erasure to ensure non-expansive state propagation and decay-regulated residual writing to preserve writing flexibility. Theoretically, we establish an $O(\sqrt{T})$ upper bound on recurrent state growth while retaining chunkwise parallel computation. Experiments on ~1.6B parameter mode
    
[^228]: Skill Lift 到底衡量的是什么？对 SkillsBench 的源代码级审计与噪声感知重分析

    What Does Skill Lift Actually Measure? A Source-Code-Level Audit and Noise-Aware Reanalysis of SkillsBench

    [https://arxiv.org/abs/2611.33943](https://arxiv.org/abs/2611.33943)

    该论文对 SkillsBench 进行源代码级审计并对 7,554 次公开试验做噪声感知重分析，发现部分“技能提升”分数实际上源于评分器依赖和操作性定义缺口等测量缺陷，并将总体平均提升修正为 18.7 pp。

    

    智能体技能是编程智能体按需加载的指令、参考资料和脚本所组成的目录。根据 SkillsBench 的报告，尽管人工策划的技能平均可将通过率提高约 16.6 个百分点（pp），但它们实际上在某些任务上反而降低了成绩。后续研究已开始依据上述每任务收益来门控或剔除技能。我们在源代码层面对该基准进行了审计，并分析了 7,554 次公开试验，形成 1,421 个配对的“（配置，任务）”单元格。源代码审计发现了两例经对照验证的评分器依赖问题和一个操作性定义缺口；这三个任务上的平均提升为 74.6 pp，而完整任务集的总体平均提升为 18.7 pp。审计还发现四个任务包含占位符技能目录，且某个执行框架在大多数运行中额外注入了 48 个内置技能。没有任务层面的降低……（摘要在此处截断）

    arXiv:2611.33943v1 Announce Type: new  Abstract: Agent skills are directories of instructions, reference materials, and scripts loaded on demand by coding agents. According to SkillsBench, although human-curated skills can raise the passing rate by about 16.6 percentage points (pp) on average, they have actually reduced the results for some tasks. Later research has started to gate or eliminate skills according to the above per-task gains. We have audited the above benchmark at the source-code level and analysed 7,554 public trials to form 1,421 paired "(configuration, task) cells". Source-code audit identified two controlled-verified cases of grader dependence and one operational definition gap; the average lift on these three tasks was 74.6 pp, and the overall average lift for the full set was 18.7 pp. The audit also found that four tasks contained placeholder skill directories, and a certain execution harness additionally added 48 built-in skills in most runs. No task-level reductio
    
[^229]: Sports Agent：一个面向对话式数据分析的自进化系统

    Sports Agent: A Self-Evolving System for Conversational Data Analytics

    [https://arxiv.org/abs/2611.33700](https://arxiv.org/abs/2611.33700)

    Sports Agent 提出了一个由运行时反馈驱动的自进化框架，通过统一的反馈引擎结合 SQL-to-Question Scaling 与 Graph-Guided Scaling 等策略，使对话式体育数据分析智能体能够持续自我改进并保持回答的准确性与可靠性。

    

    对话式体育分析需要准确、有据可依且低延迟的响应。查询分布、数据资源和模型行为的变化会导致静态智能体配置的性能退化，这促使我们探索由运行时证据引导的受控进化。我们提出 Sports Agent，一个自进化框架，它集成了用于结构化数据推理的智能体 SQL 模型、用于规划与工具编排的执行框架，以及连接在线执行与离线进化的统一反馈引擎。该引擎评估响应与执行轨迹、验证事实性断言、诊断失败原因并生成进化信号。模型进化结合了用于覆盖面扩展的 SQL-to-Question Scaling 与面向错误针对性合成的 Graph-Guided Scaling。生成的问题经过轨迹蒸馏与质量过滤，用于迭代式监督微调，随后进行独立的 Post-RL 阶段。Harness 进化将……（原文摘要在此处截断）

    arXiv:2611.33700v1 Announce Type: cross  Abstract: Conversational sports analytics requires accurate, evidence-based responses with low latency. Changes in query distributions, data resources, and model behavior can degrade static agent configurations, motivating controlled evolution guided by runtime evidence.   We present Sports Agent, a self-evolving framework integrating an Agentic SQL Model for structured-data reasoning, a harness for planning and tool orchestration, and a unified Feedback Engine connecting online execution with offline evolution. The engine assesses responses and execution trajectories, verifies factual claims, diagnoses failures, and generates evolution signals. Model evolution combines SQL-to-Question Scaling for coverage expansion with Graph-Guided Scaling for error-targeted synthesis. Generated questions undergo trajectory distillation and quality filtering for iterative supervised fine-tuning, followed by a separate Post-RL stage. Harness evolution translate
    
[^230]: 可验证的在线策略蒸馏

    Verifiable On-Policy Distillation

    [https://arxiv.org/abs/2611.30325](https://arxiv.org/abs/2611.30325)

    VOPD通过将OPD的隐式奖励与验证器反馈置于共同的奖励空间，将稀疏的验证器反馈转化为密集的、以验证结果为依据的教师监督，从而更有效地提升语言模型的推理能力。

    

    基于可验证奖励的强化学习（RLVR）已成为提升语言模型推理能力的强大方法，但其监督信号本质上是稀疏的：序列级验证器奖励只能通过采样的轨迹进行传播，无法为其他可选动作提供直接信号。在线策略蒸馏（OPD）则提供了一种互补的监督形式，通过在整个下一词元分布上提供密集的教师反馈，但这一信号并未建立在经过验证的任务结果之上。简单地共同优化这两个目标并不能将这两种信号耦合起来：验证器反馈依然稀疏，且无法为密集的教师监督提供信息。我们提出了可验证在线策略蒸馏（VOPD），它将稀疏的验证器反馈转化为密集的、以验证器为依据的监督信号。我们的关键观察是，OPD的隐式奖励视角能够将教师监督和验证器反馈置于一个共同的奖励空间中，同时保留……

    arXiv:2611.30325v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) has become a powerful approach for improving language-model reasoning, but its supervision is inherently sparse: a sequence-level verifier reward is propagated only through sampled trajectories and provides no direct signal for alternative actions. On-policy distillation (OPD) offers a complementary form of supervision by providing dense teacher feedback over the full next-token distribution, but this signal is not grounded in verified task outcomes. Simply co-optimizing the two objectives does not couple these signals: verifier feedback remains sparse and does not inform the dense teacher supervision. We introduce Verifiable On-Policy Distillation (VOPD), which transfers sparse verifier feedback into dense, verifier-grounded supervision. Our key observation is that the implicit-reward view of OPD places teacher supervision and verifier feedback in a common reward space while retainin
    
[^231]: 光学上下文压缩何时划算？面向推理型视觉语言模型的解码感知成本分析

    When Does Optical Context Compression Pay Off? A Decode-Aware Cost Analysis of Reasoning VLMs

    [https://arxiv.org/abs/2611.30130](https://arxiv.org/abs/2611.30130)

    该研究揭示推理型视觉语言模型将长文本渲染为图像虽节省输入token，但会使解码长度增长1.5-3.5倍并可能反而推高总成本，并提出判断光学压缩是否划算的汇率公式 (1-1/c)/(r-1)，即该比值需超过工作负载的输出/输入token价格加权比。

    

    将长文本渲染为图像可以让视觉语言模型（VLM）以更少的输入token读取文档，而现有评估通常主要计入这些预填充token。我们表明，对于推理模型而言，这种核算方式是不完整的。在五个模型和两个长上下文基准上的实验显示，读取渲染后的文档会使模型“思考”得更久：在测试的四个通用VLM上，解码长度增长1.5-3.5倍，并且在典型的输出定价下，这种“解码税”使得在QuALITY基准上五个模型中有两个的图像输入成本反而高于文本输入。在中等压缩率下，不可恢复的信息损失并不足以解释这一解码税：Qwen对相同图像的OCR识别恢复了98.7%的词，而将Kimi-K3自己生成的转录文本作为文本输入时，其推理长度和准确性会恢复到文本模式水平。压缩是否划算最终可归结为一个“汇率”——(1-1/c)/(r-1)，该比值必须超过该工作负载中输出与输入token的价格加权比率；这一分析

    arXiv:2611.30130v1 Announce Type: new  Abstract: Rendering long text as images lets a vision-language model (VLM) read a document with fewer input tokens, and evaluations often count mainly these prefill tokens. We show that for reasoning models this accounting is incomplete. Across five models and two long-context benchmarks, reading the rendered document makes the model think longer: decode length grows by 1.5-3.5x on the four general-purpose VLMs tested, and under typical output pricing this decode tax makes image input more expensive than text for two of the five models on QuALITY. Unrecoverable information loss is not sufficient to explain the tax at moderate compression: Qwen's OCR of the same images recovers 98.7% of words, and feeding Kimi-K3 its own transcription as text restores text-mode reasoning length and accuracy. Whether compression pays off reduces to an exchange rate, (1-1/c)/(r-1), that must exceed the workload's price-weighted ratio of output to input tokens; this a
    
[^232]: PAWP-TTS：面向紧凑型英-尼泊尔语双语语音合成的音素感知权重编程

    PAWP-TTS: Phoneme-Aware Weight Programming for Compact Bilingual English-Nepali Speech Synthesis

    [https://arxiv.org/abs/2611.29455](https://arxiv.org/abs/2611.29455)

    PAWP-TTS通过将确定性发音知识交由基于规则和词典的音素感知双语前端处理，使网络仅需建模声学，从而以仅5.98 MB、149万参数的紧凑非自回归模型实现了高质量的英语-尼泊尔语双语及混合编码语音合成。

    

    本文提出了PAWP-TTS，一个紧凑的非自回归文本转语音系统，支持英语、尼泊尔语以及英-尼泊尔语混合编码语音，采样率为24 kHz，且推理时无需语言模型。确定性的发音知识被置于基于规则和词典的双语前端中，该前端保留了尼泊尔语的原生语音对比并避免印地语语音体系的影响，从而使网络只需建模声学部分。计入所有学习到的推理张量（包括波形解码器），PAWP-1.5M（1,490,390个参数，5.98 MB）在单一ASR识别器下达到1.50%的英语和1.75%的尼泊尔语字符错误率，并在600条未参与训练的测试语句上达到5.04%/4.02%的尼泊尔语/英语音素错误率（PER）。以解码器为中心的281K参数模型（1.1 MB）在三个独立随机种子下均保持可懂度，其中同等参数预算的密集模型（尼泊尔语5.53 ± 0.08%，英语5.34 ± 0.28% PER）优于K=2跨层共享基模型（尼泊尔语6.35 ± 0.11%，英语6.57 ± 0.47% PER）。

    arXiv:2611.29455v1 Announce Type: new  Abstract: This paper presents PAWP-TTS, a compact non-autoregressive text-to-speech system for English, Nepali, and English-Nepali code-mixed speech at 24 kHz, with no language model at inference. Deterministic pronunciation knowledge lives in a rule- and lexicon-based bilingual frontend that preserves native Nepali contrasts and avoids Hindi phonology, so the network only models acoustics. Counting every learned inference tensor, including the waveform decoder, PAWP-1.5M (1,490,390 parameters, 5.98 MB) reaches 1.50% English and 1.75% Nepali character error rate under a single ASR recognizer, and 5.04% / 4.02% Nepali / English phoneme error rate (PER) on 600 untouched test utterances. Decoder-centric 281K-parameter models (1.1 MB) stay intelligible across three independent seeds, with equal-budget dense models (5.53 +/- 0.08% NE, 5.34 +/- 0.28% EN PER) outperforming K=2 cross-layer shared-basis models (6.35 +/- 0.11% NE, 6.57 +/- 0.47% EN PER). Fi
    
[^233]: 当LLM猜测数据模型时当心陷阱：面向Text-to-SQL及其基准测试的粒度感知扇出错误防护

    Mind the Trap As LLMs Guess the Data Model: Grain-Aware Guards Against Fan-out in Text-to-SQL and Its Benchmarks

    [https://arxiv.org/abs/2611.29009](https://arxiv.org/abs/2611.29009)

    该论文揭示了LLM驱动的Text-to-SQL系统因一对多连接导致的扇出聚合错误这一经典陷阱，发现广泛使用的BIRD基准中有4.2%的标准答案被此类错误扭曲，并发布了修正后的BIRD-FanOut数据集和GrainTraps合成数据集以帮助防范这类错误。

    

    基于大语言模型（LLM）构建的Text-to-SQL系统经常在一对多和多对多连接上进行聚合，这是一个经典的陷阱：当连接后的行重复同一实体时，SUM或COUNT会对其进行重复计数，但查询仍能正常运行并返回一个看似合理的数字。我们通过聚合所读取关系上的一个条件来刻画这类扇出（fan-out）错误，该条件依赖于模式中并未显示的两个事实：每个度量的粒度，以及每个键上的连接会重复多少行。在数据上检验该条件的审计发现，广泛使用的基准测试BIRD的开发集问题中有4.2%的标准答案被此类错误扭曲；而BIRD后续的独立修订版本更改了审计中标记为确定性扇出错误的答案的44%，相比之下未标记的答案仅有16%被更改。我们发布了BIRD-FanOut数据集（包含486个经过审核标准答案的BIRD问题）以及GrainTraps数据集（专门设置此陷阱及相关陷阱的合成问题）。在八个LLM智能体上的实验表明，从……计算得到的函数依赖（FD）（摘要此处不完整）

    arXiv:2611.29009v1 Announce Type: cross  Abstract: Text-to-SQL systems built on large language models (LLMs) often aggregate over one-to-many and many-to-many joins, a classic trap: when the joined rows repeat an entity, a SUM or COUNT counts it more than once, yet the query runs and returns a plausible number. We characterize these fan-out errors by one condition on the relation an aggregate reads, which depends on two facts a schema does not show: each measure's grain, and how many rows a join on each key repeats. An audit that tests the condition on the data finds distorted gold answers for 4.2% of the dev questions of BIRD, a widely used benchmark, and BIRD's later, independent revision changed 44% of the answers the audit flags as definite fan-out, against 16% of unflagged ones. We release BIRD-FanOut, 486 BIRD questions with reviewed gold, and GrainTraps, synthetic questions that set this trap and related ones. Across eight LLM agents, functional dependencies (FDs) computed from 
    
[^234]: MemOnce：一种面向大语言模型的可扩展记忆架构

    MemOnce: A Scalable Memory Architecture for Large Language Models

    [https://arxiv.org/abs/2611.27973](https://arxiv.org/abs/2611.27973)

    MemOnce提出了一种可扩展的大语言模型记忆架构，通过记忆编码器-解码器仅缓存少量最终层隐藏状态并动态解码回KV缓存，结合记忆稀疏注意力自适应检索相关记忆，解决了标准Transformer KV缓存显存线性增长与线性架构丢失细粒度细节之间的矛盾。

    

    arXiv:2611.27973v1 公告类型：新 摘要：在长时程和持续交互场景中部署大语言模型（LLM）需要为未来的推理维护可复用的记忆状态，这对现有架构提出了挑战。标准Transformer会逐层累积token级别的KV缓存，随着上下文扩展，导致GPU显存线性增长和计算复杂度呈二次方增长。相比之下，线性时间架构虽然将历史压缩为固定大小的状态，但难以保留细粒度细节。我们提出了MemOnce，这是一种为大语言模型学习可扩展记忆状态的基础架构。MemOnce基于两项核心设计：记忆编码器-解码器：它仅缓存最终层隐藏状态中的一小部分作为紧凑的记忆表示，并动态地将其解码回注意力层的KV缓存；记忆稀疏注意力：对于每个持续输入，MemOnce自适应地检索相关的记忆表示，并通过稀疏……（原文摘要在此处截断）

    arXiv:2611.27973v1 Announce Type: new  Abstract: Deploying large language models (LLMs) in long-horizon and continual interactions requires maintaining reusable memory states for future inference, posing challenges for existing architectures. Standard Transformers accumulate layer-wise, token-level KV caches, incurring linear GPU memory growth and quadratic computational complexity as the context expands. In contrast, linear-time architectures compress history into fixed-size states, but struggle to retain fine-grained details. We introduce MemOnce, a foundation architecture that learns scalable memory states for language models. MemOnce is based on two core designs: (a) Memory encoder-decoder: it caches only a small subset of final-layer hidden states as compact memory representations and dynamically decodes them back into KV caches for attention layers; (b) Memory sparse attention: for each continual input, MemOnce adaptively retrieves relevant memory representations, with the sparse
    
[^235]: 从新颖组合到有信息的缺席：语言学习中的结构许可、交际机会与形式选择

    From Novel Combinations to Informative Absence: Structural permission, communicative opportunity, and form choice in language learning

    [https://arxiv.org/abs/2611.27762](https://arxiv.org/abs/2611.27762)

    本文提出一个生成理论，将话语生成分解为结构许可、交际机会与形式选择，统一解释了语言学习者如何推断新颖表达的语法许可性并利用持续缺席作为负面证据，在30个人工语法上达到平均AUC 0.945。

    

    语言学习者必须推断哪些新颖表达在语法上是被许可的，以及持续的缺席何时会成为反对它们的证据。我们的生成理论通过反事实表达机会将这两种能力统一起来，把话语生成分解为结构许可、交际机会与形式选择三个环节。首先，共享的预测性后续成分在30个人工语法上恢复了对未见过的词-构式配对的结构许可（120个句子后平均AUC达0.945）。其次，在层级不确定性下，我们推导出一个将表达缺席与上下文多样性及上下文内重复相联系的联合证据定律，以及一个精确的有限样本上下文细化不等式。由此，观察相关表达能够校准预期使用，从而锐化负面证据；而更高的预期使用可以驱动许可更强的候选表达出现更陡峭的后验下降（在固定速率的实验中，六次缺席后初始排序被逆转）……

    arXiv:2611.27762v1 Announce Type: new  Abstract: Language learners must infer which novel expressions are grammatically licensed and when continued absence is evidence against them. Our generative theory unites these capacities via counterfactual expression opportunities, decomposing utterance generation into structural permission, communicative opportunity, and form choice. First, shared predictive continuations recover structural permission for unseen word-construction pairings across 30 artificial grammars (mean AUC 0.945 after 120 sentences). Second, under hierarchical uncertainty, we derive a joint evidence law linking omissions to context diversity and within-context repetition, and an exact finite-sample context-refinement inequality. Thus, observing related expressions calibrates expected use to sharpen negative evidence, and higher expected use can drive steeper posterior declines for stronger-permission candidates (reversing initial order after six omissions in a fixed-rate e
    
[^236]: 前沿模型仅需一段文本即可揭露其人类或AI作者身份

    Frontier models need only one text to unmask its human or AI author

    [https://arxiv.org/abs/2611.26216](https://arxiv.org/abs/2611.26216)

    前沿大模型仅凭一段文本和简单的零样本提示，就能判断作者是AI还是人类、识别AI文本来自哪家实验室、甚至准确指认人类作者的身份，其性能媲美专用检测器并能给出自然语言解释。

    

    仅需给定一段文本和一个简单的零样本提示（无需网络访问、工具、候选列表或写作样本），前沿模型就能在三个层层递进的层面上回答“这是谁写的？”：(1) 是AI还是人类写的；(2) 如果是AI，来自哪个实验室；(3) 如果是人类，往往能准确说出具体是谁。最新的模型（Claude Fable 5.2、GPT-6.1 Sol、Gemini 4 Carbon）在使用自然语言解释其预测的同时，性能可与Pangram等经过专门训练的检测器相媲美；Opus 5.5在98%的情况下能正确说出Anthropic、OpenAI和Google模型所生成文本的来源实验室。最引人注目的是，Fable 5.2能正确识别2026年10-11月发表的39%公开同行评审的作者姓名（在来自Nature的一个子集上达到78%），并能识别出活跃Reddit用户（过去一年发帖超过500条）69%评论背后的用户名。准确率取决于预训练数据中对作者写作内容的接触程度以及推理投入程度，而仅仅询问一个mo...（原文摘要在此处截断）

    arXiv:2611.26216v1 Announce Type: new  Abstract: Given a single text and a simple zero-shot prompt (no web access, tools, candidate lists, or writing samples), frontier models can answer "who wrote this?" at three increasingly specific levels: (1) whether an AI or human wrote it, (2) if an AI, which lab, and (3) if a human, often exactly who. The latest models (Claude Fable 5.2, GPT-6.1 Sol, Gemini 4 Carbon) match trained detectors like Pangram while also explaining their predictions in natural language, and Opus 5.5 names the correct lab for 98% of texts generated by models from Anthropic, OpenAI, and Google. Most strikingly, Fable 5.2 correctly names the author of 39% of public peer reviews published in Oct-Nov 2026 (78% on a subset of reviews from Nature), and identifies the username behind 69% of comments from active Redditors (with >500 posts over the last year). Accuracy depends on exposure to an author's writing in pretraining data and on reasoning effort, and simply asking a mo
    
[^237]: 面向多语言适配的MoE-LoRA方法：一项系统性实证研究

    MoE--LoRA Methods for Multilingual Adaptation: A Systematic Empirical Study

    [https://arxiv.org/abs/2611.23158](https://arxiv.org/abs/2611.23158)

    本研究首次在统一的多语言评估协议下，用200种语言和9000多个评估设置系统比较八种LoRA方法，发现小规模搜索无法可靠预测方法在大规模下的相对表现，且LoRA虽能提升翻译数据拟合度但会持续损害阅读理解能力。

    

    路由式低秩适配器为提升大语言模型（LLM）在各类任务上的性能提供了一种参数高效的手段。因此，人们假定它们也可用于改善LLM对低资源语言的支持——目前这些模型对英语的服务远好于全球数千种其他语言。然而，这一假设从未在统一的多语言评估协议下得到实证验证。我们正是针对这一空白开展研究：在冻结的基础模型上，使用200种独特语言、超过9,000个评估设置，对八种低秩适配方法进行了比较。我们的结果表明，缩减规模的搜索能够识别出LoRA方法的可行配置，但无法可靠地预测其相对性能，因为排名最高的配置在大规模评估中从未表现最佳。LoRA能可靠地提升模型在翻译数据上的语言建模拟合度，却持续降低阅读理解能力，并在（原文摘要在此处截断）……

    arXiv:2611.23158v1 Announce Type: new  Abstract: Routed low-rank adapters offer a parameter-efficient means to improve the performance of large language models (LLMs) across tasks. Hence, it is assumed that they can also be used to improve the support of low-resource languages in LLMs, which currently serve English far better than the thousands of other languages spoken worldwide. However, this assumption has never been verified empirically under a shared multilingual evaluation protocol. We address exactly this gap by comparing eight low-rank adaptation (LoRA) methods on a frozen base model using 200 unique languages in more than 9{,}000 evaluation settings. Our results suggest that a reduced-scale search can identify viable configurations of LoRA methods but does not reliably predict their relative performance, as the top-ranking configuration is never best at scale. LoRA reliably improves language-model fit on translation data, consistently degrades reading comprehension, and benefi
    
[^238]: 选择示例的代价：自适应上下文学习中的上下文过拟合

    The Price of Choosing Examples: Context Overfitting in Adaptive In-Context Learning

    [https://arxiv.org/abs/2611.21251](https://arxiv.org/abs/2611.21251)

    该论文首次将提示构建形式化为自适应数据分析，提出“上下文容量”概念，证明自适应选择示例的上下文学习存在 √(κ/k) 阶的泛化过拟合代价，并给出匹配下界和 PAC-贝叶斯检索规则。

    

    上下文学习通常被分析为提示中的示例在学习器被选定之前就已采样的情形。但在实际部署的系统中并非如此：示例是在看到查询和数据存储之后才被检索、过滤、重排序、编辑并反复测试的。我们通过条件随机核演算将提示构建视为自适应数据分析，从而形式化了这一差距。我们的核心量是上下文容量，即数据存储与最终提示记录之间的互信息或近似最大信息。对于任何冻结的上下文学习器和任何容量为 κ 的自适应上下文流水线，我们证明了阶为 √(κ/k) 的有限样本上下文泛化上界，其中 k 是所选示例的数量，其损失构成所报告的分数。我们证明了匹配的下界，当 log k ≪ κ ≪ k 时其常数是精确的，并推导出两种 PAC-贝叶斯检索规则：一种先（摘要在此处被截断）……

    arXiv:2611.21251v1 Announce Type: cross  Abstract: In-context learning is usually analyzed as if the examples in the prompt were sampled before the learner is chosen. In deployed systems they are not: examples are retrieved, filtered, re-ranked, edited, and repeatedly tested after seeing the query and the data store. We formalize this gap by treating prompt construction as adaptive data analysis through a conditional stochastic-kernel calculus. Our main quantity is the context capacity, the mutual information or approximate max-information between the data store and the final prompt transcript. For any frozen in-context learner and any adaptive context pipeline with capacity $\kappa$, we prove a finite-sample context generalization bound of order $\sqrt{\kappa/k}$, where $k$ is the number of selected examples whose losses form the reported score. We prove a matching lower bound, whose constant is exact when $\log k\ll\kappa\ll k$, and derive two PAC-Bayesian retrieval rules: a first-or
    
[^239]: 自适应测试时扩展的任意时刻有效PAC-Bayes证书

    Anytime-Valid PAC-Bayes Certificates for Adaptive Test-Time Scaling

    [https://arxiv.org/abs/2611.21241](https://arxiv.org/abs/2611.21241)

    本文证明了适用于自适应选择的任意时刻有效PAC-Bayes证书，使测试时扩展系统在自适应确定采样量、提示词和验证器之后仍能获得统计有效的泛化保证，且同一保证覆盖部署前的全部方案搜索过程。

    

    测试时扩展系统通常在反复检查校准集之后，才决定采样多少、使用哪个提示词，以及信任哪个验证器或聚合规则。在这种自适应选择之后，标准的验证误差界便不再有效。我们将测试时扩展方案建模为具有随机成本的随机化预测器，并证明了一个时间一致的PAC-Bayes证书，该证书同时对所有校准时刻、所有关于方案的后验混合分布，以及所有依赖数据的停止规则成立。因此，同一事件既覆盖了部署之前进行的方案搜索，也覆盖了最终报告的固定方案。对于预算和验证器的有限网格，惩罚项是熟悉的 $\log M/n$，在最坏情况下，任何在选择之后有效的证书都无法避免该惩罚项；而非均匀先验和局部化的后验混合分布可以为结构化搜索提供更紧的证书。我们将该结果专门化到自洽性方法并展示

    arXiv:2611.21241v1 Announce Type: cross  Abstract: Test-time scaling systems often choose how much to sample, which prompt to use, and which verifier or aggregation rule to trust after repeatedly inspecting a calibration set. Standard validation error bars are not valid after this adaptive selection. We model a test-time scaling recipe as a randomized predictor with a random cost and prove a time-uniform PAC-Bayes certificate that holds simultaneously over all calibration times, all posterior mixtures over recipes, and all data-dependent stopping rules. Thus the same event covers the recipe search that precedes deployment, not merely the fixed recipe finally reported. For a finite grid of budgets and verifiers, the penalty is the familiar $\log M/n$, which in the worst case no certificate valid after selection can avoid, while non-uniform priors and localized posterior mixtures can give sharper certificates for structured searches. We specialize the result to self-consistency and show 
    
[^240]: 模糊样本有帮助，但全量数据更胜一筹：重新审视数据集制图法在抽取式对抗问答中的应用

    Ambiguous Examples Help, But Full Data Wins: Revisiting Dataset Cartography for Extractive Adversarial QA

    [https://arxiv.org/abs/2611.19763](https://arxiv.org/abs/2611.19763)

    本文在更严格的抽取式对抗问答设置下重新审视数据集制图法的结论，发现仅用33%模糊样本子集训练虽有帮助，但仍不敌全量数据训练在对抗性评估中的表现。

    

    数据集制图法（Dataset Cartography）认为，训练动态可以揭示数据集中对学习具有不同作用的区域：易学样本有助于优化过程，难学样本往往暴露标注问题，而模糊样本对分布外泛化的贡献最大。原始工作的一个引人注目的结论是，仅在33%模糊样本上训练的模型可以在多项分布外（OOD）评估中超越全量数据训练的模型，其中包括在Adversarial SQuAD上评估的SQuAD的QNLI重构版本。我们在一个更严格的设置下重新审视这一结论：开放式抽取式问答，即模型必须预测答案片段，而不是对“问题-句子”对进行分类。针对每个编码器系列，我们计算干净来源SQuAD的训练动态，分别在全量、随机、按易学排序、按模糊排序和按难学排序的子集上进行训练，并在仅包含对抗样本的AddSent和AddOneSent行上评估鲁棒性。按模糊排序选取的33%子集……（摘要内容在此处截断）

    arXiv:2611.19763v1 Announce Type: new  Abstract: Dataset cartography argues that training dynamics can reveal regions of a dataset that matter differently for learning: easy-to-learn examples aid optimization, hard-to-learn examples often expose annotation problems, and ambiguous examples contribute strongly to out-of-distribution generalization. A striking implication of the original work is that a model trained on only 33% ambiguous examples can outperform full-data training on several OOD evaluations, including a QNLI reformulation of SQuAD evaluated on Adversarial SQuAD. We revisit this claim in a stricter setting: open-ended extractive question answering, where models must predict answer spans rather than classify question-sentence pairs. For each encoder family, we compute clean-source SQuAD training dynamics, train on full, random, easy-ranked, ambiguous-ranked, and hard-ranked subsets, and evaluate robustness on adversarial-only AddSent and AddOneSent rows. Ambiguous-ranked 33%
    
[^241]: 形式语义学的形式化：形式图谱

    Formalizing Formal Semantics: The Formal Atlas

    [https://arxiv.org/abs/2611.19509](https://arxiv.org/abs/2611.19509)

    本文提出了基于证明助手的“形式图谱”系统，通过交互式应用将语义学文献与形式化证明连接起来，实现语义理论的形式化、预测检验与比较，并探索AI辅助开发与推理的应用前景。

    

    在本文中，我们提出了形式图谱，这是一个使用证明助手研究自然语言语义的系统。我们的目标是形式化语义分析、检验其预测并比较所实现的理论。为此，我们通过一个交互式应用程序将文献来源记录与形式化工作连接起来，研究人员可以在其中查看证明并修改受支持的 Rocq 文件。蒙塔古的 PTQ 与 Gallin 的著作为我们提供了主要案例，随后是动态语义与类型论语义的比较、RSA 以及分布式语义。我们还讨论了形式化那些不够显式的分析所需的条件。最后，我们探讨了人工智能的应用，既可用于辅助开发这些资源，也可用于能够利用这些资源的推理系统。这项工作扩展了早期证明助手语义学的研究计划，研究与教学是其互补的用途。

    arXiv:2611.19509v1 Announce Type: new  Abstract: In this paper we present the Formal Atlas, a system for the study of natural language semantics using proof assistants. Our aim is to formalize semantic accounts,   check their predictions and compare the implemented theories. To this end, we connect source records and formal developments with an interactive application, where   researchers can inspect proofs and modify supported Rocq files. Montague's PTQ and Gallin provide our main cases, followed by dynamic and type-theoretic   comparisons, RSA and distributional semantics. We also discuss what it takes to formalize less explicit analyses. Lastly, we consider the use of AI, both for   assistance in developing these resources and for inference systems that can make use of them. This work extends an earlier programme in proof-assistant semantics,   with research and teaching as complementary uses.
    
[^242]: 连接语义与效用：一种可控且可扩展的市场模拟

    Bridging Semantics and Utilities: A Controllable and Scalable Market Simulation

    [https://arxiv.org/abs/2611.18613](https://arxiv.org/abs/2611.18613)

    该论文提出SUM语义-效用模型，通过将群体级语义感知与个体级基于效用的决策相分离，解决了现有LLM金融市场中行为控制不可靠和推理成本随智能体数量增长两大问题，实现了可控且可扩展的市场模拟。

    

    大语言模型（LLMs）近来被用于构建面向金融市场模拟的生成式智能体。现有方法通常为每个智能体单独提供公共市场信息和私人投资者画像作为提示，并要求模型直接生成交易行为。在这种逐个智能体的设计中，模型反复解读群体共享的信息，而个体行为则通过投资者偏好与特质的文本描述来控制。这带来了两个结构性难题：诸如风险敏感性等连续特质无法可靠地引发有序的行为变化，且反复处理相同的公共信息导致推理成本随智能体数量增长。我们提出了SUM（语义-效用模型），将群体层面的语义感知与智能体层面的基于效用的决策制定相分离。语言模型为……解读公共市场信息（摘要原文在此处截断）

    arXiv:2611.18613v1 Announce Type: new  Abstract: Large language models(LLMs) have recently been used to construct generative agents for financial market simulation. Existing approaches typically prompt each agent separately with public market information and a private investor profile, and ask the model to directly generate trading actions. In this agent-wise design, the model repeatedly interprets information shared across the population, while individual behavior is controlled through textual descriptions of investor preferences and traits. This creates two structural difficulties: continuous traits such as risk sensitivity do not reliably induce ordered behavioral changes, and repeatedly processing the same public information causes inference costs to grow with the number of agents. We propose \textbf{SUM}, a Semantic-Utility Model that separates cohort-level semantic perception from agent-level utility-based decision-making. A language model interprets public market information for
    
[^243]: 将快速学习与神经网络中的组合结构联系起来：来自元学习参数空间中加性类比的证据

    Linking Rapid Learning to Compositional Structure in Neural Networks: Evidence from Additive Analogies in Meta-Learned Parameter Spaces

    [https://arxiv.org/abs/2611.17314](https://arxiv.org/abs/2611.17314)

    该研究借鉴词向量加性类比的思想，在元学习网络的参数空间中发现不同函数表示之间存在加性类比关系，从而证明组合结构是神经网络实现快速学习的关键内部机制。

    

    人类能够从有限的经验中快速学习，而神经网络通常需要大量的训练。在这项工作中，我们研究了神经网络的哪些特性能够使其实现快速学习。我们研究了通过元学习优化的神经网络——这是一种让网络接触许多相关函数以促进其后续学习相似函数的技术。先前的研究表明，经过元学习的网络能够快速学习新函数，但它们如何做到这一点仍不清楚。为了探究其内部结构，我们从经典研究中获得启发，这些研究表明神经网络用于表示单词的学习向量之间存在加性关系（例如，"king"减去"man"加上"woman"近似等于"queen"）。类似地，我们在元学习网络对不同函数的“表示”之间寻找加性关系；当这样的网络快速学会实现特定（函数时……原文摘要在此处截断）

    arXiv:2611.17314v2 Announce Type: replace-cross  Abstract: Humans can learn rapidly from limited experience, while neural networks typically require extensive training. In this work, we investigate what properties of a neural network can enable it to learn rapidly. We study neural networks that have been optimized via meta-learning, a technique that exposes a network to many related functions to facilitate its subsequent learning of similar functions. Prior work has shown that meta-learned networks can learn new functions rapidly, but how they do so remains unclear. To investigate their internal structure, we take inspiration from classic work demonstrating additive relationships among the learned vectors that neural networks use to represent words (e.g., "king" minus "man" plus "woman" approximates "queen"). Analogously, we look for additive relationships among a meta-learned network's "representations" of different functions; when such a network rapidly learns to implement a specific
    
[^244]: 以案为判：一种策略解耦的免训练内容审核框架

    Case as Judge: A Policy-Decoupled Framework for Training-Free Content Moderation

    [https://arxiv.org/abs/2611.11812](https://arxiv.org/abs/2611.11812)

    CaseLaw提出了一种策略解耦的免训练内容审核框架，将审核转化为基于判例的检索与投票，只需更新语义案例库即可完成政策适配，免去了规则重写和模型再训练的高昂成本。

    

    内容审核本质上是依赖于政策的：审核边界往往微妙、主观且频繁更新，而传统的基于规则或基于微调的系统需要代价高昂的规则重写、模型再训练或系统重新部署。我们提出了CaseLaw，一个策略解耦且免训练的自适应内容审核框架。CaseLaw将审核任务重新表述为基于判例的检索与投票，其中多模态内容被转换为保留证据的结构化语义，嵌入到稳定的语义空间中，并通过阈值投票对检索到的判例标签进行分类。我们在大规模结构化标注笔记语料库上训练NoteCap，以确保一致的语义提取，并在后续的策略适配过程中将其冻结，无需任何额外训练。策略适配通过更新语义案例库（包括案例标签及其映射关系）来实现，无需重新……

    arXiv:2611.11812v2 Announce Type: replace  Abstract: Content moderation is inherently policy-dependent: moderation boundaries are often subtle, subjective, and frequently updated, while conventional rule based or fine-tuning based systems require costly rule rewriting, model retraining, or system redeployment. We propose CaseLaw, a policy-decoupled and training-free framework for adaptive content moderation. CaseLaw reformulates moderation as precedent-based retrieval and voting, where multimodal content is transformed into evidence-preserved structured semantics, embedded into a stable semantic space, and classified by thresholded voting over retrieved precedent labels. We train NoteCap on a large-scale corpus of structurally annotated notes to ensure consistent semantic extraction and freeze it during subsequent policy adaptation, which requires no additional training. Policy adaptation is achieved by updating the semantic case library, including case labels and mappings, without ret
    
[^245]: AlienBench：语言模型输出中结构性新颖性的基准测试

    AlienBench: A Benchmark of Structural Novelty in Language Model Outputs

    [https://arxiv.org/abs/2611.09094](https://arxiv.org/abs/2611.09094)

    AlienBench将认知心理学中的结构化想象任务（想象外星生物）适配到语言模型，通过衡量模型输出偏离地球动物熟悉特征（如双侧对称性、腿部运动方式）的程度，为新颖性评估提供了具有固定参照基准的测试方法。

    

    大型语言模型越来越多地被用于写作、设计和创意生成等创造性任务。对于这些用途而言，模型的创意是偏离熟悉的范例还是贴近它们，这一点非常重要。新颖性是创造力的一项标准衡量指标，目前的创造力评估方法通常请人类专家或大模型评审员来评判输出的新颖程度。然而，这些评分对于什么算作新颖（或者说，对熟悉的偏离）没有固定的参照标准。要测量这种偏离，需要一个具有已知熟悉默认值的任务。认知心理学中的结构化想象任务正是这样一个任务。在这个创造力测试中，人们想象一种来自外星的生物，并以对地球动物特征（如双侧对称性和以腿作为运动方式）的偏离程度作为创造力的衡量标准。我们提出了AlienBench，这是一个将结构化想象任务适配到语言模型的基准测试。模型……

    arXiv:2611.09094v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used for creative tasks such as writing, design, and idea generation. For these uses, it matters whether a model's ideas depart from familiar examples or stay close to them. Novelty is one standard measure of creativity, and current creativity evaluations ask human experts or LLM judges to rate how novel an output is. However, these ratings have no fixed reference for what counts as novel (or, in other terms, departure from the familiar). Measuring this departure requires a task with known familiar defaults. The structured imagination task from cognitive psychology is such a task. In this creativity test, people imagine a creature from another planet. The departure from features of Earth animals, such as bilateral symmetry and legs as mode of locomotion, is used as measure of creativity. We introduce AlienBench, a benchmark that adapts the structured imagination task to language models. Model
    
[^246]: SPARE：基于紧凑循环状态的快速线性注意力解码

    SPARE: Fast Linear Attention Decoding with Compact Recurrent States

    [https://arxiv.org/abs/2611.07552](https://arxiv.org/abs/2611.07552)

    SPARE是一种无需训练的方法，通过固定低维子空间、异构秩分配和轻量级写入补偿来压缩线性注意力的循环状态，直接在紧凑状态上进行循环读取与更新，从而实现2.55倍全模型解码加速和7.49倍的DRAM流量降低。

    

    线性注意力通过维护固定大小的循环状态，降低了softmax注意力的二次序列长度复杂度。然而，这些状态的大小随表示维度呈二次增长，并且在解码过程中需要反复的数据传输，造成了显著的GPU内存瓶颈。近期研究揭示了循环状态中存在显著的低秩冗余，这为更高效的表示提供了机会。我们提出SPARE（State Projection for Accelerated Recurrent Execution，用于加速循环执行的状态投影），这是一种无需训练的方法，通过固定低维子空间、异构秩分配和轻量级写入补偿来利用这种冗余。通过直接在紧凑状态上执行循环读取和更新，SPARE减少了内存流量，而无需在线分解或密集状态重建。SPARE实现了2.55倍的全模型解码加速，循环内核DRAM流量降低7.49倍，以及3.31倍较低的……

    arXiv:2611.07552v1 Announce Type: new  Abstract: Linear attention reduces the quadratic sequence-length complexity of softmax attention by maintaining fixed-size recurrent states. However, these states scale quadratically with the representation dimension and require repeated data transfers during decoding, creating a substantial GPU memory bottleneck. Recent studies have revealed significant low-rank redundancy in recurrent states, suggesting opportunities for more efficient representations. We introduce SPARE (State Projection for Accelerated Recurrent Execution), a training-free method that exploits this redundancy through fixed low-dimensional subspaces, heterogeneous rank allocation, and lightweight write compensation. By performing recurrent reads and updates directly on compact states, SPARE reduces memory traffic without online decomposition or dense-state reconstruction. SPARE achieves 2.55x full-model decoding speedup, 7.49x lower recurrent-kernel DRAM traffic, and 3.31x lowe
    
[^247]: 大语言模型中的知晓感

    Feeling of Knowing in Large Language Models

    [https://arxiv.org/abs/2611.04834](https://arxiv.org/abs/2611.04834)

    该论文发现大语言模型在后训练更新中会出现“知识–知晓感失同步”问题，并提出双通道设计使FoK估计器随模型知识状态的演化保持校准可靠。

    

    大语言模型（LLM）在真实世界部署中经常通过后训练技术进行更新，以保持知识的时效性。它们的可靠性不仅取决于大语言模型知道什么，还取决于它是否知道自己知道什么——我们将这一点研究为功能性知晓感。FoK 是选择性生成、检索触发和模型路由的底层信号。校准不当的 FoK 会使系统对未知问题过度自信，或者对原本能够回答的问题进行不必要的拒答。然而，我们发现随着大语言模型通过后训练被更新，模型所知道的内容可能发生变化，而其 FoK 却没有相应更新。这带来了“知识–FoK 失同步”挑战，即针对预训练大语言模型校准的 FoK 估计器会随着模型知识状态的演化而变得不可靠。为应对这一挑战，我们提出了一种双通道设计：一个改变模型所知内容的知识通道……（原文摘要至此截断）

    arXiv:2611.04834v2 Announce Type: replace  Abstract: Large language models (LLMs) are frequently updated through post-training techniques to maintain up-to-date knowledge in real-world deployment. Their reliability depends not only on what the LLM knows, but also on whether it knows what it knows---which we study as functional feeling of knowing (FoK). FoK serves as the underlying signal for selective generation, retrieval triggering, and model routing. Miscalibrated FoK makes systems overconfident on unknown questions or unnecessarily refuse questions they could have answered. As LLMs are updated through post-training, however, we discover that what an LLM knows can change without a corresponding update to its FoK. This creates a knowledge--FoK desynchronization challenge, where FoK estimators calibrated to the pre-trained LLM become unreliable as the model's knowledge state evolves. To address this challenge, we propose a two-channel design: a knowledge channel that changes what the 
    
[^248]: 排名但未阻止：从类型化决策模型的输出概率中检测提示注入劫持

    Ranked but Not Stopped: Detecting Prompt-Injection Hijacks from Typed Decision Models' Output Probabilities

    [https://arxiv.org/abs/2611.02522](https://arxiv.org/abs/2611.02522)

    基于输出概率低置信度的提示注入劫持检测方法只能有效“排序”而难以“拦截”——在 AG News 分类实验中，即使按 5% 误报率校准阈值，监视器仍会漏掉 51-70% 的劫持，说明置信度信号不足以构建可靠的防御门控。

    

    将语言模型用作分类器的程序会根据其最可能的标签采取行动。注入到输入中的文本可以将该标签更改为攻击者所选择的标签，即一种“劫持”。一个不知道攻击者标签的监视器可以读取模型自身的置信度，并在最高概率较低时发出警报。我们在 AG News 主题分类任务上对该监视器进行了测试，共使用五个系统，其中三个通过提供商的 API 提供。在五类注入文本上汇总结果，低置信度信号在五个系统中的四个上能将劫持的答案排在干净答案之上（AUROC 0.86-0.90）。但仅仅排序并不能阻止其中的多数。一个以干净校准文章为基准、误报率至多 5% 的阈值落在最不自信的干净答案之中，而所有更自信的劫持都能通过。在对三个 API 服务系统进行的主要门控实验中，该监视器漏掉了由简单注入文本引起的 51-70% 的劫持（各系统的点估计）。

    arXiv:2611.02522v1 Announce Type: new  Abstract: Programs that use a language model as a classifier act on its most probable label. Text injected into the input can move that label to one the attacker chooses, a hijack. A monitor that does not know the attacker's label can read the model's own confidence and raise an alarm when the top probability is low. We test this monitor on AG News topic classification with five systems, three of them served through a provider's API. Pooled over five families of injected text, low confidence ranks hijacked answers above clean ones on four of the five systems (AUROC 0.86-0.90). Ranking them does not stop many of them. A threshold set so that at most 5% of clean answers to separate calibration articles alarm falls among the least confident clean answers, and every more confident hijack passes. In our main gate run on the three API-served systems, the monitor misses 51-70% of the hijacks caused by a plain injected note (per-system point estimates). W
    
[^249]: 先例标签与事实以相反方向影响大语言模型的审批决策

    Precedent Labels and Facts Shift LLM Approval Decisions in Opposite Directions

    [https://arxiv.org/abs/2611.00672](https://arxiv.org/abs/2611.00672)

    本研究通过分离先例案例的“事实”与“裁决标签”发现，二者会以相反方向影响大语言模型的审批决策——裁决标签使模型输出与先例一致（批准率提升30至55个百分点），而事实内容则将模型决策推向相反方向。

    

    当语言模型根据书面政策来决定退款或索赔请求时，系统可以向其展示相似的过往案例。每个过往案例包含两部分内容：案例的事实以及记录在案的裁决结果。本研究将这两部分分离：模型会看到一个政策、一个请求和三个过往案例，我们改变其中记录的裁决结果或事实，同时保持请求本身不变。我们选取了那些处于“边缘”状态的请求：在没有过往案例参考的情况下，DeepSeek V4.1 Flash 在四次尝试中对每个请求时而批准、时而拒绝。当过往案例与请求几乎相同（即仅改动少量细节的请求事实）时，将其记录的裁决从“拒绝”改为“批准”，会使 DeepSeek V4.1 Flash、GPT-5.6 Luna 和 Claude Haiku 5.5 在为本研究所撰写的政策下的批准率提高约 30 至 55 个百分点，且 DeepSeek 和 Luna 在九个由真实政策改写而来的公开政策上也表现出同样的效果。而事实则产生相反方向的推动：在不展示记录裁决的情况下……（摘要原文在此处截断）

    arXiv:2611.00672v1 Announce Type: new  Abstract: When a language model decides refund or claim requests under written policies, the system can show it similar past cases. Each past case has two parts: its facts and the decision recorded for it. We separate the two. A model sees a policy, a request and three past cases, and we change either the recorded decisions or the facts, keeping the request fixed. We select requests that are close calls: deciding without past cases, DeepSeek V4.1 Flash approved each in some of four tries and denied it in others. When the past cases are near-copies of the request (its facts with a few details changed), switching their recorded decisions from DENY to APPROVE raises approval by about 30 to 55 percentage points in DeepSeek V4.1 Flash, GPT-5.6 Luna and Claude Haiku 5.5 on policies written for the study, and DeepSeek and Luna show the same on nine public policies paraphrased from real ones. The facts push the other way: shown without their recorded deci
    
[^250]: 面向马拉地语的跨语言生成式摘要

    Cross Lingual Abstractive Summarization for Marathi

    [https://arxiv.org/abs/2610.38267](https://arxiv.org/abs/2610.38267)

    该论文的创新在于从单语马拉地语语料库构建跨语言训练数据，并微调印度语系机器翻译模型IndicTrans2，实现了马拉地语到英语的生成式跨语言摘要。

    

    文本摘要是推动印度语系语言自然语言处理（NLP）研究与应用发展的一项重要任务。尽管抽取式和生成式摘要已取得进展，但这些语言的单语摘要（MS）和跨语言摘要（CLS）仍相对缺乏探索。Transformer架构、预训练语言模型（PLM）以及数据集可用性方面的最新进展为填补这一空白提供了新机会。在这项工作中，我们从单语马拉地语MahaSum语料库构建跨语言训练数据，并将其与较小的跨语言PMIndiaSum数据集相结合，以微调IndicTrans2——一个印度语系神经机器翻译模型。我们使用ROUGE、chrF和chrF++指标对所得到的模型进行评估，受计算资源限制，主要聚焦于马拉地语到英语的摘要任务。我们还讨论了该方法在英语到马拉地语直接摘要方面的适用性。

    arXiv:2610.38267v1 Announce Type: cross  Abstract: Text summarization is an important task for advancing natural language processing (NLP) research and applications in Indic languages. Despite progress in extractive and abstractive summarization, both monolingual summarization (MS) and cross-lingual summarization (CLS) remain relatively underexplored for these languages. Recent advances in Transformer architectures, pretrained language models (PLMs), and dataset availability offer new opportunities to address this gap. In this work, we construct cross-lingual training data from the monolingual Marathi MahaSum corpus and combine it with the smaller cross-lingual PMIndiaSum dataset to fine-tune IndicTrans2, an Indic neural machine translation model. We evaluate the resulting models using ROUGE, chrF and chrF++ metrics, focusing primarily on Marathi-to-English summarization due to computational constraints. We also discuss the applicability of our approach to the English-to-Marathi direct
    
[^251]: 无需阅读解释即可评分：自动可解释性评估数据中的结构性捷径

    Scoring Explanations Without Reading Them: Structural Shortcuts in Automated-Interpretability Evaluation Data

    [https://arxiv.org/abs/2610.37676](https://arxiv.org/abs/2610.37676)

    论文揭示了自动可解释性评估数据中存在可被利用的结构性捷径，仅通过计算标记token等简单规则（无需阅读解释内容）即可达到0.979的平衡准确率，甚至超越LLM评分器。

    

    自动可解释性评分能否在不阅读其所评判解释的情况下获得？先前的检查改变的是解释器、模型或设置，而非条目的构造方式。我们使用仅读取条目构造的规则对四个公开评分流程进行了评分。在Neuronpedia存储的模糊测试运行中，一个无需种子的规则通过计算标记token的数量（并被告知负例的标记数量，该数量由构造器从正例的激活计算得出），达到了0.969的平衡准确率，而存储的LLM评分器仅为0.838；仅读取一次运行的未加标签的标记，一个事后规则在GPT-2上达到0.905，且在预注册测试中，冻结后于500个保留特征上达到0.902（对比方法为0.844）；该问题在27个Gemma运行中未被解决。固定评分器的分支在全部2,030个存储运行上运行，为每个条目提供我们重建的标记并重现每次运行的存储条目顺序；在这些标记上，一个中心token规则达到0.979。当前的delphi和OpenAI的模拟集也包含类似的线索。

    arXiv:2610.37676v2 Announce Type: replace  Abstract: Can an automated-interpretability score be earned without reading the explanation it judges? Earlier checks varied explainers, models or settings, not item construction. We score four public pipelines with rules reading only this construction. On Neuronpedia's stored fuzzing runs, a seed-free rule that counts marked tokens, told the negatives' mark count (which the constructor computes from the positives' activations), reaches balanced accuracy 0.969, against 0.838 for stored LLM scorers; reading only a run's unlabeled marks, a post hoc rule reaches 0.905 on GPT-2 and, frozen, reaches 0.902 against 0.844 on 500 held-out features in a preregistered test; it is not resolved on 27 Gemma runs. The pinned scorer fork, run on all 2,030 stored runs, gives our rebuilt marks on every item and reproduces each run's stored item order; on these marks a centre-token rule reaches 0.979. Current delphi and OpenAI's simulation sets carry similar cue
    
[^252]: MixJudge：学习一种面向人声混音的语言可查询评判器

    MixJudge: Learning a Language-Queryable Critic for Vocal Mixing

    [https://arxiv.org/abs/2610.30783](https://arxiv.org/abs/2610.30783)

    提出MixJudge，一个基于11种多严重程度人声混音问题课程训练的语言可查询音频评判器，能够检索和区分混音问题、评估问题严重程度，并可将其判断迁移至处理候选选择任务，支持下游混音决策。

    

    混音不仅需要应用处理手段，还需要评估混音后的结果。音频-语言模型能够提供对话式的混音建议，但现有评估并未单独测试这些模型能否判断具体的混音问题。由于此类判断的专业监督数据稀缺，我们构建了一套涵盖11种人声混音问题、包含多个严重程度级别的课程化训练体系，并用它训练了MixJudge——一个可通过语言查询的音频评判器。MixJudge展现了检索混音问题、区分相反问题以及对问题严重程度进行排序的能力。此外，其判断能力还可迁移到菜单式选择任务中：给定一组处理候选方案时，MixJudge往往更青睐在声学上更接近留出专业版本的方案，这证明了显式的混音判断能力如何能够支持比较任务和下游的混音决策。

    arXiv:2610.30783v1 Announce Type: cross  Abstract: Mixing requires not only applying processing but also assessing the resulting mix. Audio-language models can provide conversa- tional mixing advice, but existing evaluations do not separately test whether they can judge specific mixing issues. Since professional supervision for such judgments is scarce, we construct a curriculum of 11 vocal-mix issues at multiple severity levels and use it to train MixJudge, a language-queryable audio critic. MixJudge shows its ability to retrieve mixing issues, distinguish opposite issues, and order the severity of an issue. Moreover, its judgments transfer to menu selection: given a set of processing candidates, MixJudge often favors versions acoustically closer to a held-out professional version, demonstrating how explicit mixing judgment can support comparison and downstream mixing decisions.
    
[^253]: 大模型安全性中的极性盲视：对否定、反义词替换与对抗性框架的系统研究

    Polarity Blindness in LLM Safety: A Systematic Study of Negation, Antonym Substitution, and Adversarial Framing

    [https://arxiv.org/abs/2610.27908](https://arxiv.org/abs/2610.27908)

    大语言模型普遍存在“极性盲视”漏洞——在语法否定或反义词替换等极性改变的语言转换后无法识别有害意图，从而绕过安全防护，该漏洞在10个主流大模型和3种语言中均被验证，最脆弱模型的平均危害评分高达4.12。

    

    否定一直是语言模型在各类NLP任务和模态中面临的持续性挑战。我们展示了这一弱点可以通过一种我们称之为“极性盲视”的结构性漏洞来削弱大模型的安全防护机制：即在极性改变的语言转换之后，模型无法识别有害意图。我们研究了两种极性反转的形式：语法否定和反义词替换，并使用同义词替换作为保持极性的对照组。我们进一步测试了对抗性文本包装是否会放大这些失效现象。我们使用了一个包含260个提示的基准测试，涵盖10个最先进的大语言模型和3种语言（英语、西班牙语、捷克语），按潜在危害性进行分层，并采用经过验证的0-5分危害量表进行评估。我们发现极性盲视影响了大多数被评估的模型，其中最脆弱模型的平均危害评分高达4.12。该效应在不同类型的否定系统中持续存在，表明极性盲视……

    arXiv:2610.27908v1 Announce Type: cross  Abstract: Negation remains a persistent challenge for language models across NLP tasks and modalities. We show that this weakness can undermine LLM safety guardrails through a structural vulnerability we term polarity blindness: the failure to recognize harmful intent after polarity-altering linguistic transformations. We study two forms of polarity inversion: grammatical negation and antonym replacement, and use synonym replacement as a polarity-preserving control. We further test whether an adversarial textual wrapper amplifies these failures. Using a 260-prompt benchmark across 10 state-of-the-art LLMs and 3 languages (English, Spanish, Czech), stratified by harmfulness potential and evaluated on a validated 0-5 harm scale, we find that polarity blindness affects most evaluated models, with mean harm scores reaching 4.12 for the most vulnerable model. The effect persists across typologically differing negation systems, suggesting that polarit
    
[^254]: CUA-Recovery：面向长时程计算机使用智能体的错误恢复基准测试

    CUA-Recovery: Benchmarking Error Recovery in Long-Horizon Computer-Use Agents

    [https://arxiv.org/abs/2610.27645](https://arxiv.org/abs/2610.27645)

    该论文提出了 CUA-Recovery 基准和 ReRail 框架，通过在持久化桌面环境中将任务组合成长时程工作流来系统评估计算机使用智能体的错误检测与恢复能力，弥补了现有基准依赖人工注入错误、无法反映真实智能体策略所致失败的不足。

    

    随着计算机使用智能体（CUA）逐渐转向跨越多个应用程序的长时程工作流，未被检测到的错误可能会悄无声息地破坏持久化状态，并在后续动作中引发级联失效。可靠的错误检测与恢复已成为构建稳健 CUA 的关键瓶颈。然而，现有基准主要关注端到端任务性能，对于智能体能否在执行过程中检测错误并从中恢复的洞察十分有限。少数评估恢复能力的基准在很大程度上依赖人工注入的错误，这可能无法反映真实智能体策略所引发错误的类型或时程范围。我们提出了 CUA-Recovery，这是一个由覆盖多个桌面应用程序的测试集和训练集组成的基准。我们使用 ReRail 来构建该基准，ReRail 是一个在持久化桌面环境中合成长时程任务与轨迹的框架。ReRail 将 MyPCBench 任务组合成新的长时程工作流……（原文摘要在此处截断）

    arXiv:2610.27645v1 Announce Type: new  Abstract: As computer-use agents (CUAs) move to long-horizon workflows spanning multiple applications, undetected errors can silently corrupt persistent state and cause cascading failures in subsequent actions. Reliable error detection and recovery have become critical bottlenecks for building robust CUAs. However, existing benchmarks focus primarily on end-to-end task performance, providing limited insight into whether agents can detect and recover from errors during execution. The few benchmarks that evaluate recovery rely largely on manually injected errors, which may not reflect the types or horizons of failures induced by real agent policies. We introduce CUA-Recovery, a benchmark comprising test and training suites across multiple desktop applications. We construct it using ReRail, a framework for synthesizing long-horizon tasks and trajectories in a persistent desktop environment. ReRail composes MyPCBench tasks into new long-horizon workfl
    
[^255]: 审计医疗领域大语言模型智能体的升级转诊可靠性：一个扰动控制的工作流状态失效基准

    Auditing Escalation Reliability in Healthcare LLM Agents: A Perturbation-Controlled Benchmark of Workflow-State Failures

    [https://arxiv.org/abs/2610.21270](https://arxiv.org/abs/2610.21270)

    该论文构建了一个包含400个合成医疗工作流片段的扰动控制基准，用于审计医疗LLM智能体在证据缺失、过时或冲突时的“升级转诊”可靠性，发现尽管干净决策准确率高达0.97，模型仍会错过32%--97%的必要升级，且更大的模型只能缩小而非消除该差距。

    

    可信的生物医学AI不仅需要在静态输入上给出准确答案，更需要在证据缺失、过时、冲突或延迟的情况下做出可靠的动作选择。我们将一个片段级评估协议实例化为400个合成医疗工作流片段：涵盖四个任务类别的40个人工编写的语义种子、两种表面参数化方式以及五个受控变体，在预先声明的5:1漏升级与不必要升级代价下，对“回答/请求澄清/弃权/升级”四种动作进行评分。参考动作来自单一作者的研究策略标注，而非临床医生裁定的真值。在五个开放权重模型配置（1.7B--9.7B）上，模型在干净样本上的决策准确率达到0.97，然而在不确定性提示下，模型会错过32%--97%的必要升级。更强的9.7B配置缩小了这一差距但并未消除：在冲突条件下其准确率从0.97降至0.78。模型言语化表达的置信度并不可靠（ECE为0.10--0.54；失效检测AUROC……（摘要在此处截断）

    arXiv:2610.21270v1 Announce Type: new  Abstract: Trustworthy biomedical AI requires reliable action selection when evidence is missing, stale, conflicting, or late, not only accurate answers on static inputs. We instantiate an episode-level evaluation protocol as 400 synthetic healthcare workflow episodes: 40 hand-authored semantic seeds across four task classes, two surface parameterizations, and five controlled variants, scored on ANSWER/ASK CLARIFICATION/ABSTAIN/ESCALATE under a pre-declared 5:1 missed-versus-unnecessary escalation cost. Reference actions are single-author study-policy labels, not clinician-adjudicated ground truth. Across five open-weight configurations (1.7B--9.7B), clean decision accuracy reaches 0.97, yet uncertainty-prompted models miss 32--97% of required escalations. The stronger 9.7B configuration narrows but does not remove the gap, falling from 0.97 clean accuracy to 0.78 under conflict. Verbalized confidence is inconsistent (ECE 0.10--0.54; failure AUROC 
    
[^256]: 论自然语言自编码器的可监控性：识别与判别

    On the Monitorability of Natural Language Autoencoders: Identification vs Discrimination

    [https://arxiv.org/abs/2610.18727](https://arxiv.org/abs/2610.18727)

    论文将自然语言自编码器的训练与监督部署形式化为两种不同的指称博弈，并指出二者之间的差距导致其解释虽能识别对应的激活，却难以让人类监控者从多个近似叙述中辨别出真实的那一个。

    

    自然语言自编码器（NLA）被提出作为语言模型的监督工具：激活言语化器（AV）为激活向量撰写英文解释，而激活重构器（AR）将解释映射回向量。它们在监督中的价值取决于人类监控者在给定AV解释的情况下，能否将一段对激活的真实叙述与虚假叙述区分开来。我们将NLA的训练与NLA监督部署形式化为源自涌现通信领域的两种不同的指称博弈：训练是一种生成式指称博弈，而监督是一种判别式的、多模态的、部分可观测的指称博弈，该博弈在受监控语言模型的激活与真实描述它们的叙述之间的多对多关系上展开。这两种博弈之间的差距预示着AV的解释将能够识别其所描述的是哪个激活，却无法将其真实叙述与紧密匹配的叙述区分开来。

    arXiv:2610.18727v2 Announce Type: replace-cross  Abstract: Natural Language Autoencoders (NLAs) are proposed as oversight tools for language models: an Activation Verbaliser (AV) writes an English explanation of an activation vector, and an Activation Reconstructor (AR) maps the explanation back to a vector. Their value for oversight depends on a human monitor being able to tell a true account of an activation from a false one, given the AV's explanation. We formalise NLA training and NLA oversight deployment as two different referential games from Emergent Communication: training is a generative referential game, while oversight is a discriminative, multi-modal, partially-observable referential game played over a many-to-many relation between the monitored language model's activations and the accounts that are true of them. The gap between the two games predicts that AV's explanations will identify which activation they describe without discriminating its true account from closely mat
    
[^257]: 语言模型Logits的几何结构：通用结构与习得的偏离

    The Geometry of Language Model Logits: Generic Structure and Learned Departures

    [https://arxiv.org/abs/2610.18520](https://arxiv.org/abs/2610.18520)

    该论文首次系统分析了语言模型logits的几何结构，发现排序后的logits在不同上下文、架构和规模下普遍遵循对数线性关系z₍ᵣ₎ ≈ μ - α log r，且训练后的模型斜率α（约1.4–1.7）显著偏离初始化基线（约0.2），揭示了预训练使模型习得了超越通用顺序统计结构的独特logit分布特性。

    

    自回归语言模型在每一步预测时都会产生一个词表大小的logit向量，其结构决定了条件性的下一个词元分布。我们通过实证研究发现，经过排序的词表头部logits在不同的预测上下文、架构和模型规模下都遵循一个高度一致的对数线性关系：z₍ᵣ₎ ≈ μ - α log r，且这一关系在预训练过程中逐渐显现。据我们所知，这是首次对先前解码工作中所用分布假设背后的logit几何结构进行系统性分析。虽然涵盖有界分布、轻尾分布和重尾分布的受控顺序统计基线在很大程度上能够解释所观察到的对数线性几何结构，但它们无法解释斜率α的系统性偏移：训练后的语言模型呈现出α ≈ 1.4–1.7，远高于初始化基线（α ≈ 0.2）。此外，α……（摘要原文在此处截断）

    arXiv:2610.18520v1 Announce Type: cross  Abstract: Autoregressive language models produce, at every prediction step, a vocabulary-sized logit vector whose structure determines the conditional next-token distribution. We empirically identify that the ordered vocabulary-head logits follow a remarkably consistent log-linear relation   \[ z_{(r)} \approx \mu - \alpha \log r. \] across prediction contexts, architectures, and scales, emerging progressively during pretraining. To our knowledge, this is the first systematic analysis of the logit geometry underlying the distributional assumptions used in the prior decoding work. While controlled order-statistic baselines spanning bounded, light-tailed, and heavier-tailed distributions can largely explain the observed log-linear geometry, they do not explain the systematic shift in the slope $\alpha$: trained language models exhibit $\alpha \approx 1.4$--$1.7$, sitting well above the initialization baseline ($\alpha \approx 0.2$) . Moreover, $\a
    
[^258]: 大语言模型辅助编制交通管理计划：以威斯康星州交通厅WisTMP系统为例的案例研究

    Large Language Model-Assisted Preparation of Transportation Management Plans: A Case Study with WisDOT WisTMP System

    [https://arxiv.org/abs/2610.10650](https://arxiv.org/abs/2610.10650)

    本文提出一个基于开源大语言模型微调的框架，通过将历史WisTMP文档转化为结构化问答数据集进行训练并本地化部署，实现了交通管理计划内容的自动生成，在提升编制效率的同时保障了数据安全。

    

    工作区是交通基础设施中至关重要却又存在危险的组成部分，需要精心设计的交通管理计划（TMP）来确保安全与通行能力。然而，TMP的编制仍然是一项劳动密集型工作，且严重依赖从业人员的专业知识。本文提出了一个由大语言模型（LLM）辅助的框架，用于自动生成TMP内容，并以威斯康星州交通厅的WisTMP系统作为应用场景。该框架对不同规模的开源大语言模型进行微调，并将其本地化部署以确保数据安全。为支持模型训练，我们通过将历史WisTMP文档中的PDF文件转换为JSON格式的结构化问答对，构建了一个领域专用数据集。实验结果表明，微调在标准文本生成指标上显著提升了性能。进一步的分节和策略层面的分析表明，尽管大语言模型能够……

    arXiv:2610.10650v1 Announce Type: new  Abstract: Work zones are critical yet hazardous components of transportation infrastructure, requiring carefully designed Transportation Management Plans (TMPs) to ensure safety and mobility. However, TMP preparation remains labor-intensive and heavily dependent on practitioner expertise. This paper proposes a Large Language Model (LLM)-assisted framework to automate TMP content generation, leveraging the WisDOT WisTMP system as the application context. The framework fine-tunes multiple open-source LLMs across different model scales and deploys them locally to ensure data security. To support model training, we construct a domain-specific dataset from historical WisTMP documents by converting PDF files into structured question-answer pairs in JSON format. Experimental results show that fine-tuning significantly improves performance across standard text generation metrics. Further section-wise and strategy-level analyses reveal that, while LLMs ach
    
[^259]: 提升大语言模型短篇小说生成的多样性

    Improving Diversity in LLM Short Story Generation

    [https://arxiv.org/abs/2610.06729](https://arxiv.org/abs/2610.06729)

    提出DivLM两阶段后训练框架，通过创意写作语料持续预训练结合复合奖励函数的强化学习，使LLM在体裁、语气、风格和命名实体等维度的短篇小说生成多样性平均提升超过9%，同时保持指令遵循与回复质量。

    

    大语言模型（LLM）能够生成准确的回复，但这些回复往往缺乏多样性。我们试图在创意短篇小说生成任务中解决这一问题。基于成熟的写作规范和已知的LLM局限性，我们针对体裁、语气、风格以及命名实体这几个方面的多样性。为了在这些维度上促进多样性，我们提出了DivLM——一个由两个阶段组成的LLM后训练框架。首先，我们在创意写作语料库上进行持续预训练，并使用权重残差来恢复指令遵循能力。随后，我们应用强化学习，采用自定义的复合奖励函数，在保持回复质量的同时，联合最大化目标叙事维度上的多样性。我们在两个LLM系列上的实验结果表明，与其他方法相比，DivLM平均将多样性指标提升超过9%，同时保留了指令遵循能力和回复质量。

    arXiv:2610.06729v2 Announce Type: replace  Abstract: Large language models (LLMs) can generate accurate responses, but these are void of diversity. We attempt to address this for the task of creative short story generation. Drawing on established writing conventions and known LLM limitations, we target variation in genre, tone, style, and named entities. To promote diversity across these dimensions, we introduce DivLM, an LLM post-training framework consisting of two phases. First, we perform continued pre-training on a creative writing corpus and restore instruction-following capabilities using weight residuals. We then apply reinforcement learning with a custom, composite reward function that jointly maximizes diversity across the targeted narrative dimensions while maintaining response quality. Our empirical results on two LLM families show that DivLM increases diversity metrics by more than 9% on average compared to alternative approaches, while preserving instruction following, ov
    
[^260]: 统一多模态模型中的递归自我改进

    Recursive Self-Improvement in Unified Multimodal Models

    [https://arxiv.org/abs/2610.03002](https://arxiv.org/abs/2610.03002)

    提出递归跨能力自我改进（RSI）训练循环，让统一多模态模型的文本与视觉能力相互提供训练数据，并以程序执行作为模型外部的真实性验证来源来防止错误跨轮累积，同时构建了BasicChartBench基准用于评估开源模型。

    

    统一多模态模型（UMM）能够理解并生成文本和图像，这使得模型可以生成自己的训练数据。现有的统一多模态模型自我改进方法将监督保持在视觉一侧，即用图像理解来判断图像生成。我们提出递归跨能力自我改进（RSI），这是一种训练循环，其中统一多模态模型的文本能力与视觉能力相互为对方提供训练数据。在每一轮中，模型生成图像并读取它们以发现自身的不足之处，然后针对这些不足编写程序，并通过执行程序将每个结果与其规范进行验证。经过验证的图像渲染结果用于训练图像生成，而带有标注的渲染结果和模型自身正确的程序则用于训练视觉理解和程序编写。程序执行因此充当了模型之外的真实性来源，使错误不会在多轮之间累积。我们在图表任务上研究RSI，并构建了BasicChartBench来评估开源模型。

    arXiv:2610.03002v1 Announce Type: new  Abstract: Unified multimodal models (UMMs) understand and generate both text and images, which lets a model produce its own training data. Existing self-improvement in UMMs keeps supervision on the visual side, where image understanding judges image generation. We propose recursive cross-capability self-improvement (RSI), a training loop in which the text and visual abilities of a UMM supply training data for one another. In each round, the model generates images and reads them to find where it falls short. It then writes programs aimed at these shortcomings, and execution verifies every result against its specification. Verified renders train image generation, while labeled renders and the model's own correct programs train visual understanding and program writing. Program execution thus acts as a source of truth outside the model, so errors do not accumulate across rounds. We study RSI on charts and build BasicChartBench to evaluate open models 
    
[^261]: 从检索到类型化决策：基于生物医学句子编码器的校准“系统一”模型

    From Retrieval to Typed Decisions: Calibrated System One Models from Biomedical Sentence Encoders

    [https://arxiv.org/abs/2610.02486](https://arxiv.org/abs/2610.02486)

    该论文提出SBERT2S1框架，将生物医学检索句子编码器转换为类型化决策模型，并发现检索预训练显著有利于保留检索先验的先验融合残差（PFR）决策头，而对交叉头（C）帮助有限甚至有害。

    

    类型化决策模型能够通过一次前向传播回答关于文本的受模式约束的问题，并返回用于阈值判断的概率。我们探讨为检索任务训练的生物医学句子编码器是否是此类模型的良好起点。我们提出了SBERT2S1，它将Sentence-Transformers编码器转换为双编码器、交叉头（C）和先验融合残差（PFR）决策模型，同时推出了BIODECIDE（一个生物医学类型化决策测试套件）和MEDLINE-S1（从NLM标引中派生的24.3万条训练决策）。在六个父模型-检索器配对上，检索训练改善了含内容选项的零样本匹配。微调之后，其效果取决于决策头的类型：在五组配对和三种训练集规模下，检索训练在15次比较中的10次显著帮助保留检索先验的PFR头，但仅在1次中帮助C头，而在5次中反而损害C头的表现。在两个决策头与五种训练目标的匹配网格实验中，C头优于……（摘要在此处截断）

    arXiv:2610.02486v1 Announce Type: cross  Abstract: Typed decision models answer schema-constrained questions about a text in one forward pass and return probabilities meant to be thresholded. We ask whether biomedical sentence encoders trained for retrieval are good starting points for such models. We present SBERT2S1, which converts Sentence-Transformers encoders into bi-encoder, cross-head (C) and prior-fused residual (PFR) decision models, together with BIODECIDE, a biomedical typed-decision suite, and MEDLINE-S1, 243k training decisions derived from NLM indexing. Across six parent-retriever pairs, retrieval training improves zero-shot matching of content-bearing options. After fine-tuning, its effect depends on the head: across five pairs and three training-set sizes, retrieval training significantly helps PFR, which keeps the retrieval prior, in 10 of 15 comparisons, but helps C in one and hurts it in five. A matched grid of two heads and five training objectives shows that C outp
    
[^262]: 犹豫有其几何结构：用于稀疏激活引导的熵训练双曲探针

    Hesitation Has a Geometry: Entropy-Trained Hyperbolic Probes for Sparse Activation Steering

    [https://arxiv.org/abs/2610.02391](https://arxiv.org/abs/2610.02391)

    该论文提出双曲熵引导方法（HEST），以模型自身的下一个词元熵作为唯一标签训练双曲空间中的轻量探针，仅在模型“犹豫”的高熵词元处沿测地线对隐藏状态进行稀疏引导，从而更契合推理过程固有的树状层级结构。

    

    当大语言模型求解一个数学问题时，其推理过程在很大程度上是分层的，而解答往往在少数几个下一个词元熵较高的词元处发生分支。这种树状结构嵌入双曲空间所产生的失真远低于欧几里得空间。然而，现有的激活引导方法通常通过在每个词元处添加一个固定的欧几里得向量来编辑预训练模型的隐藏状态，尽管解答中的大多数词元其实已由上下文所确定。我们提出双曲熵引导（HEST），它利用一个轻量级探针将隐藏状态嵌入庞加莱球中，而该探针的唯一标签是模型自身的下一个词元熵。当该熵超过某个阈值时，HEST 会沿着探针读出值的最陡下降测地线移动嵌入状态，并将这一变化映射回隐藏状态。对于学习到的理想点的 Busemann 读出，我们证明了固定长度的步骤……（原文摘要在此处截断）

    arXiv:2610.02391v1 Announce Type: cross  Abstract: When a large language model solves a mathematical problem, its reasoning is largely hierarchical, and the solution often branches at a few tokens where the next-token entropy is high. Such tree-like structure embeds in hyperbolic space with far lower distortion than in Euclidean space. Activation steering, however, usually edits the hidden states of a pretrained model by adding one fixed Euclidean vector at every token, even though most tokens of a solution are already determined by the context. We propose Hyperbolic Entropy Steering (HEST), which embeds the hidden states in the Poincar\'e ball with a lightweight probe whose only label is the model's own next-token entropy. Where this entropy exceeds a threshold, HEST moves the embedded state along the geodesic of steepest descent of a readout of the probe and maps the change back to the hidden state. For the Busemann readout of a learned ideal point, we prove that a step of fixed leng
    
[^263]: 面向多模态临床诊断的排序感知提示优化

    Ranking-Aware Prompt Optimization for Multimodal Clinical Diagnosis

    [https://arxiv.org/abs/2609.40361](https://arxiv.org/abs/2609.40361)

    针对临床数据类别不平衡导致准确率指标失效的问题，本文提出以AUROC为优化目标的成对级别帕累托提示进化方法，显著提升了多模态大语言模型在临床诊断中的提示优化效果。

    

    多模态大语言模型（MLLM）正在迅速推动临床诊断的发展，然而其适配流程仍然以基于准确率的目标为核心。临床数据存在严重的类别不平衡：一个恒定预测多数类的模型可以获得超过90%的准确率，但在临床上毫无用处。因此，我们采用AUROC进行评估与优化，这是一个无需设定阈值的指标，能够将阳性样本排序在阴性样本之上，且对类别平衡不敏感。我们聚焦于MLLM中的提示优化。诸如GEPA等反思式方法使用一个二值分数矩阵，其中每一行对应一个评估实例，每一列对应一个候选提示；矩阵单元记录每个实例的正确性，因此列平均值即为准确率，并以此驱动候选选择。我们提出了成对级别的帕累托提示进化方法（Ranking-PE），它将每个正确性行替换为基于（阳性，阴性）实例对的成对排序行：如果候选提示对阳性样本的评分高于阴性样本，则该单元取值为1……

    arXiv:2609.40361v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) are rapidly advancing clinical diagnosis, yet their adaptation pipelines remain anchored to accuracy-based objectives. Clinical data are heavily class-imbalanced: a constant-majority predictor can score above 90% accuracy while being clinically useless. We therefore evaluate and optimize for AUROC, a threshold-free score that ranks positives above negatives and is invariant to class balance. We focus on prompt optimization in MLLMs. Reflective methods such as GEPA use a binary scores matrix with one row per evaluation instance and one column per candidate prompt; cells record per-instance correctness, so the column average is accuracy and drives candidate selection. We introduce pair-level Pareto prompt evolution (Ranking-PE), which replaces each correctness row with a pairwise-ordering row over (positive, negative) instance pairs: the cell is 1 if the candidate scores the positive higher than t
    
[^264]: 在线策略视觉证据蒸馏

    On-Policy Visual Evidence Distillation

    [https://arxiv.org/abs/2609.36838](https://arxiv.org/abs/2609.36838)

    ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。

    

    视觉智能体通过将推理与图像操作交替进行来解决问题，而在线策略蒸馏通过强教师模型对学生生成的交互轨迹提供指导。然而，图像操作会改变后续推理可用的证据，因此证据获取、证据读取或答案落地等环节中的局部错误可能沿轨迹传播，最终导致错误答案。现有的多模态在线策略蒸馏方法主要通过构建或对比原始图像的辅助视图来强化监督，而没有显式建模学生动作、由此产生的观察结果与后续推理之间的联系，这限制了它们针对不同失败阶段提供相应纠正的能力。我们提出了ReVuE（视觉证据反思），这是一种面向视觉智能体的在线策略蒸馏方法。ReVuE通过比较学生针对同一问题生成的多条轨迹……（原文摘要在此处截断）

    arXiv:2609.36838v1 Announce Type: cross  Abstract: Visual agents solve problems by interleaving reasoning with image operations, and on-policy distillation (OPD) provides guidance from a strong teacher on student-generated interaction trajectories. However, image operations change the evidence available for subsequent reasoning, so local errors in evidence acquisition (Acquire), reading (Read), or answer grounding (Ground) can propagate through the trajectory and lead to incorrect answers. Existing multimodal OPD methods primarily construct or contrast auxiliary views of the original image to strengthen supervision, without explicitly modeling the connections between student actions, resulting observations, and subsequent reasoning. This limits their ability to provide corrections tailored to different failure stages. We introduce Reflection on Visual Evidence (ReVuE), an on-policy distillation method for visual agents. ReVuE compares multiple student-generated trajectories for the sam
    
[^265]: Sage: 基于语义修正的形式化

    Sage: Formalization with Semantic Correction

    [https://arxiv.org/abs/2609.35790](https://arxiv.org/abs/2609.35790)

    本文提出 Sage，一个智能体化的形式化引擎，通过四阶段分解式生成流水线与融合 Lean 4 编译器诊断和多维语义反馈的双信号语义修正循环，解决了自然语言翻译为 Lean 4 形式化命题时的“严谨性幻觉”问题，确保生成命题既句法有效又数学忠实。

    

    arXiv:2609.35790v1 公告类型：交叉（cross） 摘要：尽管神经定理证明器已在形式数学领域取得了令人瞩目的里程碑式进展，但它们大多建立在一个假设之上，即已被忠实翻译的 Lean 4 形式化命题是现成可用的。将非形式的自然语言翻译为形式语言是一个关键的数据瓶颈，且这一过程深受“严谨性幻觉”的困扰：标准类型检查器会接受那些能够编译通过、却丢弃了假设条件、引入了空洞真命题或微妙地改变了数学界限的命题。为解决这一问题，我们提出了 Sage（语义智能体引导的形式化引擎，Semantic Agent-Guided Formalization Engine），这是一个智能体化框架，它用一个四阶段分解式生成流水线取代了单体式翻译，并耦合了一个双信号语义修正循环。通过将 Lean 4 编译器诊断信息与多维度的语义反馈相结合，我们的修正循环在保证句法有效性的同时强制实现数学忠实性。通过显式地考虑开放式查询与声明式形式化目标之间的差距……

    arXiv:2609.35790v1 Announce Type: cross  Abstract: While neural theorem provers have achieved impressive milestones in formal mathematics, they largely operate on the assumption that faithful Lean 4 formal statements are already provided. Translating informal natural language into a formal language is a critical data bottleneck plagued by an "illusion of rigor": standard type-checkers accept statements that compile but drop hypotheses, introduce vacuous truths, or subtly alter mathematical bounds. To resolve this, we introduce Sage (Semantic Agent-Guided Formalization Engine), an agentic framework that replaces monolithic translation with a four-stage decomposed generation pipeline coupled with a dual-signal semantic correction loop. By pairing Lean 4 compiler diagnostics with multi-dimensional semantic feedback, our correction loop enforces mathematical fidelity alongside syntactic validity. By explicitly accounting for the gap between open-ended queries and declarative formal targets
    
[^266]: GUI并非状态：基准测试GUI世界模型中的隐藏状态依赖性

    The GUI Is Not the State: Benchmarking Hidden-State Dependence in GUI World Models

    [https://arxiv.org/abs/2609.32679](https://arxiv.org/abs/2609.32679)

    该论文提出StateAliasBench诊断基准，揭示主流GUI世界模型因仅依赖可见界面而忽视隐藏状态所导致的“状态混叠”失败模式，并通过状态监督流水线验证了状态条件化预测的可行性与收益。

    

    主流的GUI世界模型（GUI-WMs）在训练和原生预测中仅使用当前观测和动作，尽管界面本身可能遗漏与状态转移相关的信息。这造成了“状态混叠”问题：相同的可见条件可能需要产生不同的结果。为了诊断这种失败模式，我们引入了StateAliasBench，这是一个通过严格配对显式隔离此类歧义的诊断基准。该基准在真实的Android应用中得到验证，用于测量状态敏感预测和当前状态恢复能力。研究表明，历史记录和面向任务的智能体记忆可以部分缓解混叠问题，但保留的操作证据仍可能导致错误的物体状态。一个状态监督的参考流水线验证了在冻结的GUI-WMs上实现状态条件化预测的可行性，该方法在应用和历史变化下表现出鲁棒性，保持了预测保真度，开销适中，并带来下游收益。这些发现促使我们重新审视基于观测的条件化方法（注：原文摘要末尾似有截断）。

    arXiv:2609.32679v2 Announce Type: replace-cross  Abstract: Mainstream GUI World Models (GUI-WMs) use the current observation and action for training and native prediction, although the interface can omit transition-relevant state. This creates state aliasing: identical visible conditions can require different outcomes. To diagnose this failure mode, we introduce StateAliasBench, a diagnostic benchmark that explicitly isolates such ambiguities via strict pairing. Validated in real Android applications, it measures state-sensitive prediction and current-state recovery. History and task-oriented agent memory partially alleviate aliasing, yet retained operation evidence can still yield incorrect object states. A state-supervised reference pipeline validates the feasibility of state-conditioned prediction with frozen GUI-WMs, with robustness under application and history shifts, preserved fidelity, modest overhead, and downstream benefits. These findings motivate revisiting observation-cond
    
[^267]: 通用分形自然语言决策图：跨异构领域的实时边缘分诊

    Universal Fractal Natural Language Decision Map: Real-Time Edge Triage Across Heterogeneous Domains

    [https://arxiv.org/abs/2609.25498](https://arxiv.org/abs/2609.25498)

    该论文提出了一种无需存储任何权重张量（0 字节显存）的通用分形自然语言决策图，通过沿 Mandelbrot 集混沌边界动态调制 24 字节坐标种子来实时合成布尔、类别和序数三类确定性决策，从而以极低延迟和能耗实现跨异构领域的边缘端实时分诊。

    

    arXiv:2609.25498v1 公告类型：cross 摘要：部署大型语言模型进行运行时操作分诊会带来难以承受的延迟（>100-500 毫秒）、高昂的显存需求（>4-8 GB）以及过多的能量耗散。本文在 Mandelbrot 分形神经合成（Dagli 等，2026）的基础上，提出了通用分形自然语言决策图，通过 werr 机器原生边缘反射运行时和生产级 answerr 平台（https://answerr.me）实现。该引擎完全无需存储权重张量（0 字节显存），通过沿 Mandelbrot 集的混沌边界动态调制 24 字节坐标种子并评估四象限逃逸动力学，来合成确定性决策——noul（布尔型）、choice（类别型）和 score（序数型）。该引擎从生物“系统一”反射弧中汲取灵感，引入了：(i) 带有域投影器 Phi_D 的自动种子路由器，相比线性基线带来 +28.8% 的准确率提升；(ii) Infor……（原文摘要在此处被截断）

    arXiv:2609.25498v1 Announce Type: cross  Abstract: Deploying Large Language Models for runtime operational triage incurs prohibitive latency (>100-500 ms), high VRAM requirements (>4-8 GB), and excessive energy dissipation. Extending Mandelbrot Fractal Neural Synthesis (Dagli et al., 2026), this paper presents the Universal Fractal Natural Language Decision Map, realized via the werr machine-native edge reflex runtime and the production answerr platform (https://answerr.me). Operating entirely without stored weight tensors (0 Bytes VRAM), the engine synthesizes deterministic decisions---noul (Boolean), choice (categorical), and score (ordinal)---by dynamically modulating 24-byte coordinate seeds along the chaotic boundary of the Mandelbrot set and evaluating 4-quadrant escape dynamics. Drawing inspiration from biological System-One reflex arcs, the engine introduces: (i) an Auto-Seed Router with domain projector Phi_D yielding a +28.8% accuracy gain over linear baselines; (ii) an Infor
    
[^268]: 终极翻译基准测试

    Last Translation Benchmark

    [https://arxiv.org/abs/2609.04173](https://arxiv.org/abs/2609.04173)

    提出了终极翻译基准测试，这是一个包含人工编写、经同行评审的多模态示例的基准数据集，通过为每个示例配备手工编写的验证规则来描述具体失败案例，解决了现有机器翻译基准趋于饱和且评估方法不可靠的问题。

    

    为了推动科学进步，我们需要能够测试最先进模型极限的基准测试，以及能够揭示失败案例的评估方法。随着模型日益强大，机器翻译的标准基准测试正趋于饱和。此外，自动翻译指标不可靠、容易受到奖励破解的攻击，且提供的评估缺乏可操作性。即使是黄金标准的人工评估也并非完美，因为它通常缺乏可重复性、客观性和可扩展性。总体而言，这阻碍了我们追踪该领域的客观进展并确定改进路径。我们提出了终极翻译基准测试，这是一个由人工编写并经过同行评审的示例（文本、图像、音频、视频）集合，这些示例能够难倒领先的机器翻译模型。我们还提出了一种新的评估方法：每个示例都附有手工编写的验证规则，用于描述该示例上的具体失败案例，因此能够……

    arXiv:2609.04173v1 Announce Type: new  Abstract: For scientific progress, we need benchmarks that test the limits of state-of-the-art models, and evaluation methods that inform us about failure cases. As models get stronger, standard benchmarks for machine translation are approaching saturation. Further, automatic translation metrics are unreliable, vulnerable to reward-hacking, and provide unactionable assessments. Even gold human evaluation is not problem-free, because it often lacks reproducibility, objectivity, and scalability. Overall, this prevents us from tracking objective progress in the field and identifying pathways for improvement. We introduce the Last Translation Benchmark, a collection of human-authored and peer-reviewed examples (texts, images, audio, videos) that break leading machine translation models. We also present a new evaluation approach: each example comes with handcrafted verification rules describing concrete failure cases on that example, therefore allowing
    
[^269]: 迈向面向工作流感知的医疗健康NLP智能体基准测试

    Toward Workflow-Aware Benchmarking for Healthcare NLP Agents

    [https://arxiv.org/abs/2609.00296](https://arxiv.org/abs/2609.00296)

    该论文提出了一种面向医疗健康NLP智能体的情节级评估协议，通过在模型、智能体与模拟工作流三个层面区分证据，并以文档更新、证据检索、患者消息和分诊交接四个任务模板实例化，为静态基准测试与真实部署之间搭建了可复现的中间评估层。

    

    大型语言模型（LLM）智能体越来越多地被提出用于医疗健康任务，例如临床文档记录、证据检索、患者消息传递和护理协调。然而，许多评估仍局限于静态医学问答或一次性生成，低估了纵向状态、中断以及人工交接等因素。我们为医疗健康NLP智能体引入了一种情节级别的评估协议。该协议将证据在模型、智能体和模拟工作流行为三个层面进行区分；规定了包含五个字段的情节模式；并定义了针对状态连续性、证据可追溯性和升级转诊决策的标注与评分方法。该协议被实例化为四个任务模板：文档更新、证据检索、患者消息传递和分诊交接。该协议并不声称能够衡量临床结果或部署价值，而是提供了一个可复现的中间评估层，介于静态基准测试与（真实部署场景）之间。

    arXiv:2609.00296v1 Announce Type: new  Abstract: Large language model (LLM) agents are increasingly proposed for healthcare tasks such as clinical documentation, evidence retrieval, patient messaging, and care coordination. Yet many evaluations remain limited to static medical question answering or one-shot generation, under-representing longitudinal state, interruptions, and human handoffs. We introduce an episode-level evaluation protocol for healthcare NLP agents. The protocol separates evidence across model, agent, and simulated-workflow behavior; specifies a five-field episode schema; and defines annotation and scoring for state continuity, evidence traceability, and escalation decisions. It is instantiated as four task templates: documentation update, evidence retrieval, patient messaging, and triage handoff. The protocol does not claim to measure clinical outcomes or deployment value. Instead, it supplies a reproducible intermediate evaluation layer between static benchmarks and
    
[^270]: ALTSTEER：从硬性拒绝走向建设性替代方案的选择性安全引导

    ALTSTEER: Selective Safety Steering for Moving Beyond Hard Refusals to Constructive Alternatives

    [https://arxiv.org/abs/2608.30197](https://arxiv.org/abs/2608.30197)

    提出了ALTSTEER推理时框架，利用内部拒绝相关信号选择性判断何时干预，并通过分阶段的“以拒绝为锚点”的建设性重定向，超越僵硬的硬性拒绝，为用户提供安全的替代性指导。

    

    安全对齐对于部署大语言模型至关重要，它要求系统在防止有害顺从的同时，保持对良性请求的有用性。激活引导提供了一种无需训练的推理时安全控制方法，但有效的安全引导需要解决两个相互耦合的问题：何时进行干预，以及干预后应如何塑造生成内容。然而，现有的安全引导方法在这两个维度上仍然存在局限：其触发机制在不同领域间可能不稳定，且以拒绝为导向的引导往往产生僵硬的拒绝，而非建设性的安全指导。为了解决这些局限，我们提出了ALTSTEER，这是一个推理时框架，它在单次推理过程中将选择性干预与以拒绝为锚点的建设性重定向相结合。ALTSTEER利用内部与拒绝相关的信号来决定何时进行引导，并采用分阶段引导来转移生成……

    arXiv:2608.30197v1 Announce Type: new  Abstract: Safety alignment is essential for deploying large language models, requiring systems to prevent harmful compliance while preserving helpfulness on benign requests. Activation steering offers a training-free inference-time approach to safety control, but effective safety steering requires addressing two coupled questions: when to intervene and how generation should be shaped after intervention. However, existing safety steering methods remain limited along both dimensions, as their triggering mechanisms can be unstable across domains and refusal-oriented steering often yields rigid refusals rather than constructive safe guidance. To address these limitations, we propose ALTSTEER, an inference-time framework that couples selective intervention with refusal-anchored constructive redirection within a single inference pass. ALTSTEER uses an internal refusal-relevant signal to decide when to steer, and applies staged steering to shift generati
    
[^271]: 谁在对痛苦进行评估？社区视角与大型语言模型在心理健康帖子上的对齐

    Whose Assessment of Distress? Community Perspectives and LLM Alignment on Well-Being Posts

    [https://arxiv.org/abs/2608.29446](https://arxiv.org/abs/2608.29446)

    该论文通过321名参与者对六个身份社区Reddit帖子的视角主义标注研究，揭示心理困扰的判断因社区规范而异，并系统评估了开源与前沿大型语言模型在多大程度上与这些社区特定的标签相一致。

    

    关于心理困扰的判断是具有社会情境性的：什么内容会被视为值得关注，取决于社区在情感表达、脆弱性和寻求帮助方面的规范。然而，用于困扰检测的大型语言模型（LLM）通常对齐于单一的、无差别的标准。这些模型能在多大程度上捕捉到其评估对象所在社区的观点？我们通过一项视角主义标注研究来回答这一问题：321名参与者对来自六个基于身份的社区的1,198条Reddit帖子提供了9,587个判断，从而产生了社区特定的标签。处于情境化组内条件下的评分者比非情境化的组外评分者表现出略强的认同其社区观点的倾向（OR = 1.18），且该效应在不同社区之间存在显著差异。随后，我们用这些标签评估了九个开源权重LLM配置和四个前沿配置。开源权重LLM系统……（原文摘要在此处截断）

    arXiv:2608.29446v1 Announce Type: new  Abstract: Judgments about psychological distress are socially situated: what counts as concerning hinges on community norms around emotional expression, vulnerability, and help-seeking. Yet large language models (LLMs) used for distress detection are typically aligned to a single, undifferentiated standard. How well do these models capture the perspectives of the communities whose language they assess? We address this question through a perspectivist annotation study in which 321 participants provided 9,587 judgments on 1,198 Reddit posts spanning six identity-based communities, yielding community-specific labels. Raters in the contextualized in-group condition show a modest tendency to agree more with their community than uncontextualized out-group raters (OR = 1.18), an effect varying significantly across communities. We then evaluate nine open-weight LLM configurations and four frontier configurations against these labels. Open-weight LLMs syst
    
[^272]: 超越稀疏权重：注意力何时可压缩？

    Beyond Sparse Weights: When Is Attention Compressible?

    [https://arxiv.org/abs/2608.21541](https://arxiv.org/abs/2608.21541)

    该论文提出CertKV，一种无需训练的注意力压缩方法，通过保留尾部摘要和基于值分散的分配策略，在多个基准测试中实现了高效压缩，表明注意力可压缩性取决于质量、值和上下文分布，而非仅权重稀疏性。

    

    摘要：arXiv:2608.21541v1 公告类型：交叉 摘要：KV缓存压缩通常通过具有少量大权重的注意力图来证明其合理性。但这并不完整：大权重可能不包含大部分质量，被省略的值可能相互抵消，并且保持注意力输出可能无法保持任务性能。我们将这些问题分开处理。全局分数差距——而非阈值计数——决定了需要多少标记来保留目标质量。对于已实现的行，被省略值的加权和是精确缺失的统计量。一个受控的检索-聚合模型解释了截断何时有帮助、何时有害。这些结果催生了CertKV，一种无需训练的压缩器，它为每个头保留一个尾部摘要槽，并根据值分散度分配其余部分。在匹配预算下，CertKV在九个LongBench-v2设置中的七个中排名前二，在128K RULER上保持领先压缩层，并在打包的Llama原型中实现了十倍缓存预算。可压缩性取决于质量、值和上下文分布，而非仅仅权重稀疏性。

    arXiv:2608.21541v1 Announce Type: cross  Abstract: KV-cache compression is often justified by attention maps with a few large weights. This is incomplete: large weights may not contain most of the mass, omitted values can cancel, and preserving the attention output may not preserve the task. We separate these questions. Global score gaps -- not threshold counts -- determine how many tokens are needed to retain a target mass. For a realized row, the weighted sum of omitted values is the exact missing statistic. A controlled retrieval--aggregation model explains when truncation helps and when it hurts. These results motivate CertKV, a training-free compressor that reserves one tail-summary slot per head and allocates the rest by value dispersion. Under matched budgets, CertKV is top-two in seven of nine LongBench-v2 settings, remains in the leading compressed tier on 128K RULER, and realizes a ten-fold cache budget in a packed Llama prototype. Compressibility depends on the mass, values,
    
[^273]: 一种知识引导的智能体框架，用于缓解健康查询中的患者上下文歧义

    A knowledge-guided agentic framework for mitigating patient-context ambiguity in health queries

    [https://arxiv.org/abs/2608.19875](https://arxiv.org/abs/2608.19875)

    该框架通过在患者与语言模型之间引入知识图谱驱动的智能体，主动识别并询问缺失的患者上下文信息，从而缓解健康查询中的歧义问题。

    

    摘要：arXiv:2608.19875v1 公告类型：交叉 摘要：患者通常向医疗聊天机器人提交简短、未充分说明的查询，这些查询缺乏确定适当回应所需的患者特定信息。尽管这些查询在语言上可能清晰，但根据未披露的因素（如症状、诊断、药物、过敏或饮食限制），它们可能支持多种合理的答案。直接回答此类查询的语言模型可能因此依赖于对患者的无根据假设。我们引入了一种知识引导的智能体框架，在最终响应生成之前缓解患者上下文歧义。该框架在患者和原本不变的下游语言模型之间运行。它解释初始查询，使用特定任务的知识图谱构建一组合理的假设，识别区分这些假设所需的缺失患者上下文变量，并提出针对性的后续问题。原始模型...

    arXiv:2608.19875v1 Announce Type: cross  Abstract: Patients often submit short, underspecified queries to healthcare chatbots that lack the patient-specific information needed to determine an appropriate response. Although these queries may be linguistically clear, they can support multiple plausible answers depending on undisclosed factors such as symptoms, diagnoses, medications, allergies, or dietary restrictions. A language model answering such a query directly may therefore rely on unsupported assumptions about the patient. We introduce a knowledge-guided agentic framework for mitigating patient-context ambiguity before final response generation. The framework operates between the patient and an otherwise unchanged downstream language model. It interprets the initial query, uses a task-specific knowledge graph to construct a set of plausible hypotheses, identifies the missing patient-context variables needed to distinguish among them, and asks targeted follow-up questions. The ori
    
[^274]: 记住、验证还是询问？LLM智能代理中记忆承诺的跨家族评估

    Remember, Verify, or Ask? Cross-Family Evaluation of Memory Commitment in LLM Agents

    [https://arxiv.org/abs/2608.19564](https://arxiv.org/abs/2608.19564)

    该论文提出了MCB基准，评估LLM智能代理在记忆承诺中的决策边界，发现模型更擅长验证变化事实而非向用户询问歧义，且少样本提示能显著提升性能。

    

    持久记忆可以使LLM智能代理个性化，但不正确的持久更新可能会悄然扭曲未来行为。我们研究了记忆-澄清边界：交互中获得的信息应被持久化、仅用于当前上下文、重新验证，还是向用户澄清。MCB包含140个主要场景，分为70个开发项目和70个保留项目，外加一个单独的70项对比集。它评估了动作标签和结构化工具调用选择。两位非作者独立标注了70个保留主要项目和70个对比项目（一致性97.1%，Cohen's kappa = 0.962）；一位盲评第三方解决了四个分歧，用非作者多数票替换了八个作者标签。在Claude和Qwen中，模型验证变化事实比询问用户解决歧义更可靠。裸Qwen在12个澄清项目中询问了0个，同时验证了18个新鲜度项目中的12个。少样本提示将准确率从0.557提升至0。

    arXiv:2608.19564v1 Announce Type: new  Abstract: Persistent memory can personalize an LLM agent, but an incorrect durable update can silently distort future behavior. We study the memory-clarification boundary: whether interaction-derived information should be persisted, used only in the current context, re-verified, or clarified with the user. MCB contains 140 primary scenarios, split into 70 development and 70 held-out items, plus a separate 70-item contrast set. It evaluates both action labels and structured tool-call selection. Two non-authors independently label the 70 held-out primary and 70 contrast items (97.1% agreement, Cohen's kappa = 0.962); a blind third resolves four disagreements, replacing eight author labels by non-author majority. Across Claude and Qwen, models verify changing facts more reliably than they ask users to resolve ambiguity. Bare Qwen asks on 0/12 clarification items while verifying 12/18 freshness items. Few-shot prompting raises accuracy from 0.557 to 0
    
[^275]: 领域转移下可靠的金融命名实体识别

    Reliable Financial Named Entity Recognition under Domain Shift

    [https://arxiv.org/abs/2608.19558](https://arxiv.org/abs/2608.19558)

    本研究提出，在金融NER的领域转移场景下，自一致性置信度信号比传统整体输出概率更稳健可靠，能更好地支持选择性预测。

    

    金融AI系统通常在一个文本语域上训练信息提取器，并将其部署到文件、新闻和用户生成内容中，而标准F1分数并不能指示当输入分布变化时哪些预测仍可安全自动化。我们研究了金融命名实体识别（NER）的置信度估计和选择性预测，通过一个三层压力测试，涵盖SEC文件、金融新闻和通用主题社交媒体作为极端域外条件。我们评估了BERT标注器和LoRA微调的Qwen2.5-0.5B/1.5B模型，使用五种推理时置信度信号、三种训练种子和自举区间。置信度排名本身在分布转移下会发生变化：整体输出概率是域内最强的错误检测器，但在域外会退化，而实体跨度概率和自一致性更稳健；自一致性在无需后处理的情况下也具有更好的校准性。

    arXiv:2608.19558v1 Announce Type: new  Abstract: Financial AI systems often train information extractors on one textual register and deploy them across filings, news, and user-generated content, while standard F1 scores do not indicate which predictions remain safe to automate when the input distribution changes. We study confidence estimation and selective prediction for financial named entity recognition (NER) on a three-tier stress test spanning SEC filings, financial news, and general-topic social media as an extreme out-of-domain condition. We evaluate a BERT tagger and LoRA-tuned Qwen2.5-0.5B/1.5B models using five inference-time confidence signals, three training seeds, and bootstrap intervals. Confidence rankings themselves change under distribution shift: whole-output probability is the strongest in-domain error detector but deteriorates out of domain, whereas entity-span probability and self-consistency are more robust; self-consistency is also better calibrated without post-
    
[^276]: 迈向计算来源：在生成文本中携带因果状态证据

    Towards Computational Provenance: Carrying Causal-State Evidence in Generated Text

    [https://arxiv.org/abs/2608.16868](https://arxiv.org/abs/2608.16868)

    本文提出“计算来源”概念，证明在受控架构中生成文本可携带可检测的因果内部状态证据，并通过128个匹配对验证了可行性。

    

    arXiv:2608.16868v1 公告类型：交叉 摘要：语言模型的输出本身并不能提供关于其内部计算的可验证证据。我们研究了计算来源问题：生成文本是否能携带关于实际发生的因果相关内部状态的可检测证据。我们在两种受控架构中测试了这一思想的有限形式：模块化前馈神经网络和基于Transformer的模型。两种架构均在相同的算术任务上训练，并通过两个离散中间状态的强制路径，使得不同的内部路径能够产生相同的答案。我们有意在这些路径之间切换，验证实际使用的状态，并让该验证状态决定生成文本中的一种微妙统计模式，该模式可在后续被检测到。前馈和Transformer系统在各自的公开和单独密封的保护性端到端评估中均通过了全部128个匹配对，其中d值...

    arXiv:2608.16868v1 Announce Type: cross  Abstract: A language model's output does not by itself provide verifiable evidence about the internal computation that produced it. We study computational provenance: whether generated text can carry detectable evidence of which causally relevant internal state occurred. We test a bounded form of this idea in two controlled architectures: a modular feed-forward neural network and a transformer-based model. Both architectures are trained on the same arithmetic task with a mandatory pathway through two discrete intermediate states, allowing different internal paths to produce the same answer. We deliberately switch between these paths, authenticate the state actually used, and let that verified state determine a subtle statistical pattern in the generated text that can later be detected. The feed-forward and transformer systems each passed all 128 matched pairs in both their public and separately sealed protected end-to-end evaluations, with the d
    
[^277]: 信息丰裕悖论：长上下文训练削弱参数化知识

    Information Abundance Paradox: Long-Context Training Undermines Parametric Knowledge

    [https://arxiv.org/abs/2608.12218](https://arxiv.org/abs/2608.12218)

    本文提出“信息丰裕悖论”，发现长上下文中过多相关信息会削弱模型参数化记忆，导致性能在中间最优值后下降。

    

    大型语言模型越来越多地使用长上下文进行训练和部署，这些上下文涵盖文档、代码库和交互历史。这种扩展反映了隐含的假设，即使用更长的上下文训练只会通过暴露更丰富的证据来帮助模型。我们通过研究上下文窗口如何塑造模型的学习模式，在参数化内化和上下文化之间切换，来挑战这一观点。我们提出“信息丰裕悖论”，该假说认为训练上下文中丰富相关信息会降低模型参数化编码这些信息的动机，从而增加对上下文的依赖。在长文档预训练中，增加上下文窗口仅在达到中间最优值之前改善语言建模、自然语言理解和闭卷多项选择问答，之后性能持续下降。在监督微调中，更多任务相关...

    arXiv:2608.12218v1 Announce Type: cross  Abstract: Large language models are increasingly trained and deployed with long contexts that span documents, code repositories, and interaction histories. This scaling reflects the implicit assumption that training on longer contexts will only help the model by exposing it to richer evidence. We challenge this view by studying how the context window shapes a model's mode of learning, shifting it between parametric internalization and contextualization. We propose the Information Abundance Paradox, which hypothesizes that abundant relevant information in the training context can reduce the incentive to encode that information parametrically, thereby increasing reliance on context. In pretraining with long documents, increasing the context window improves language modeling, natural language understanding, and closed-book MCQA only up to an intermediate optimum, after which performance consistently declines. In supervised fine-tuning, more task-re
    
[^278]: 移动智能体评估中的LLM裁判基准测试

    Benchmarking LLM Judges for Mobile Agent Evaluation

    [https://arxiv.org/abs/2608.11434](https://arxiv.org/abs/2608.11434)

    本文提出了MobileJudgeBench基准测试，系统评估了移动智能体轨迹上的LLM裁判方法，发现简单基线裁判往往优于复杂方法，且LLM主干是决定裁判质量的主要因素。

    

    arXiv:2608.11434v1 公告类型：新 摘要：移动智能体基准测试越来越依赖基于LLM的裁判来评估任务完成情况，然而这些裁判在移动智能体轨迹上的可靠性在很大程度上仍未得到检验。我们引入了MobileJudgeBench，这是一个用于系统评估移动智能体轨迹上LLM作为裁判方法的基准测试。我们的基准测试包含931条人工标注的轨迹，涵盖6个移动智能体基准、4个智能体模型和68个应用。我们评估了6种裁判方法（五种改编自SPA-Bench、A3的两种模式、AndroidArena和AgentRewardBench，加上我们设计的一个简单基线），并使用了多种LLM后端。我们的实验揭示了三个关键发现。首先，一个使用采样截图的简单基线裁判与专门构建的方法相比具有竞争力，且通常表现更优，这表明更复杂的裁判流程并不能持续提高裁判质量；在有竞争力的方法中，LLM主干是主要驱动力。其次，基准质量...

    arXiv:2608.11434v1 Announce Type: new  Abstract: Mobile agent benchmarks increasingly rely on LLM-based judges to evaluate task completion, yet the reliability of these judges on mobile agent trajectories remains largely unexamined. We introduce MobileJudgeBench, a benchmark for systematically evaluating LLM-as-judge methods on mobile agent trajectories. Our benchmark comprises 931 human-annotated trajectories spanning 6 mobile agent benchmarks, 4 agent models, and 68 apps. We evaluate 6 judge methods (five adapted from SPA-Bench, A3 with two modes, AndroidArena, and AgentRewardBench, plus a simple baseline we design) across multiple LLM backends. Our experiments reveal three key findings. First, a simple baseline judge with sampled screenshots is competitive with, and often exceeds, purpose-built methods, indicating that more elaborate judge pipelines do not consistently improve judge quality; among competitive methods, the LLM backbone is the primary driver. Second, benchmark quality
    
[^279]: 音频语言模型是否使用副语言证据？用于响应评估的反事实审计

    Do Audio Language Models Use Paralinguistic Evidence? Counterfactual Audits for Response Evaluation

    [https://arxiv.org/abs/2608.06718](https://arxiv.org/abs/2608.06718)

    本文提出反事实审计方法，揭示音频语言模型在评判语音响应时可能忽略副语言线索，且对比测试常高估其可靠性，不同模型失败模式各异。

    

    arXiv:2608.06718v2 公告类型：替换 摘要：音频语言模型（ALMs）越来越多地被用作语音到语音系统的评判者，但接收音频的评判者可能并未真正使用副语言证据。我们引入了用于副语言响应评估的反事实审计。每个审计项在保持转录文本固定的同时，改变情感、韵律或情感转变的时间，迫使有效的评判者跟踪音频线索而非词汇内容或响应风格。我们使用原生单上下文评判协议和对比可恢复性控制来评估ALM评判者，然后进一步将每个项分解为其构成性的感知和响应映射技能。这产生了有用的诊断状态，可识别评判者失败的不同来源。在Gemini、GPT和开放音频模型中，我们发现对比成功往往高估了原生评判者的可靠性，且相似的总体准确率可能隐藏不同的失败模式。这些结果表明...

    arXiv:2608.06718v2 Announce Type: replace  Abstract: Audio-language models (ALMs) are increasingly used as judges for speech-to-speech systems, but a judge that receives audio may not actually use paralinguistic evidence. We introduce counterfactual audits for paralinguistic response evaluation. Each audit item holds the transcript fixed while varying affect, prosody, or the timing of an affective shift, forcing a valid judge to track the audio cue rather than lexical content or response style. We evaluate ALM judges using a native one-context judgment protocol and a contrastive recoverability control, then further decompose each item into its constituent perception and response-mapping skills. This yields useful diagnostic states that identify different sources of judge failures. Across Gemini, GPT, and open audio models, we find that contrastive success often overstates native judge reliability, and that similar aggregate accuracies can hide different failure modes. These results sug
    
[^280]: 评估视觉-语言模型在视觉与文本扰动下的诊断鲁棒性

    Evaluating the Diagnostic Robustness of Vision-Language Models Under Visual and Textual Perturbations

    [https://arxiv.org/abs/2608.04885](https://arxiv.org/abs/2608.04885)

    该研究利用经组织病理学确认的脑部MRI数据集，系统评估了四个视觉-语言模型家族的诊断鲁棒性，发现模型在图像序列反转下预测翻转率高达48.9%、在标签顺序改变下诊断不一致率高达67.8%，且在关键病灶证据缺失时仍过度自信地给出确定性诊断，暴露了其在敏感医疗诊断任务中的严重可靠性缺陷。

    

    视觉-语言模型（VLM）的标准准确率指标往往掩盖了其在敏感领域中的重大可靠性缺陷。在本工作中，我们利用经组织病理学确认的脑部MRI数据集，系统评估了四个视觉-语言模型家族在受控视觉与文本扰动下的诊断鲁棒性。通过重新排列解剖切片顺序和交换目标标签位置，我们评估了模型在受控呈现变化下的预测稳定性。我们的结果揭示了模型在呈现顺序稳定性方面的显著脆弱性：在简单的序列反转下，模型在多达48.9%的案例中出现预测翻转。我们进一步发现模型对文本顺序的强烈敏感性：在视觉输入完全相同的情况下，标签重新排序会导致多达67.8%的案例产生不一致的诊断。证据消融测试进一步揭示了诊断过度自信现象：在专家标注的病灶证据被移除后，模型在多达76.1%的案例中仍然生成确定性的分类诊断。

    arXiv:2608.04885v2 Announce Type: replace-cross  Abstract: Standard accuracy metrics for VLMs often mask significant reliability failures in sensitive domains. In this work, we utilize a histopathology-confirmed brain MRI dataset to systematically assess the diagnostic robustness of four VLM families under controlled visual and textual perturbations. By reordering anatomical slices and swapping target label positions, we evaluate prediction stability under controlled presentation changes. Our results reveal significant vulnerabilities in presentation-order stability, with models exhibiting prediction flips in up to 48.9% of cases under simple sequence reversals. We further identify a strong sensitivity to textual ordering, where label reordering triggers inconsistent diagnoses in up to 67.8% of cases despite identical visual inputs. Evidence-ablation tests further reveal diagnostic overcommitment: models generate categorical diagnoses in up to 76.1% of cases after expert-annotated lesi
    
[^281]: 行为技能重构：从LLM智能体技能中重构隐藏功能

    Behavioral Skill Reconstruction: Reconstructing Hidden Functionality from LLM Agent Skills

    [https://arxiv.org/abs/2608.04192](https://arxiv.org/abs/2608.04192)

    该论文提出了一种名为SkillClone的黑盒攻击方法，攻击者仅通过正常使用技能并观察响应即可重构隐藏的LLM智能体技能的功能，表明单纯防止文件泄露不足以保护专有技能。

    

    封闭源代码的智能体技能可能包含专有的指令、脚本、常量和数据。提供商可能会以服务的形式提供其能力，同时保持底层软件包的隐藏。先前的工作主要集中于直接泄露这些内容的提示注入攻击，现有的防御措施也因此旨在防止此类泄露。然而，防止文件泄露并不能阻止用户恢复这些文件所实现的功能。这提出了一个根本性问题：在技能文件保持隐藏的情况下，用户能否通过正常使用来重构该技能的功能？我们研究了行为技能重构（BSR），即攻击者利用有效的任务请求和观察到的响应来构建隐藏技能的功能性克隆。我们提出了SkillClone，这是一种黑盒攻击，通过从技能的公开广告中形成接口假设、发出结构化的良性探测、合成……

    arXiv:2608.04192v2 Announce Type: replace-cross  Abstract: Closed source agent skills may encode proprietary instructions, scripts, constants, and data. Providers may offer their capabilities as services while keeping the underlying packages hidden. Prior work focuses on prompt injection attacks that directly disclose these artifacts, and existing defenses accordingly aim to prevent such leakage. However, preventing file disclosure does not prevent users from recovering the functionality those files implement. This raises a fundamental question: can a user reconstruct a skill's functionality through ordinary use while its files remain hidden?   We study behavioral skill reconstruction (BSR), in which an attacker uses valid task requests and observed responses to build a functional clone of a hidden skill. We introduce SkillClone, a black-box attack that clones a target skill by forming an interface hypothesis from its public advertisement, issuing structured benign probes, synthesizing
    
[^282]: BanglaWild：一个面向OCR与视觉语言模型的自然场景孟加拉语文本识别基准

    BanglaWild: An In-the-Wild Bengali Scene Text Recognition Benchmark for OCR and Vision-Language Models

    [https://arxiv.org/abs/2608.03884](https://arxiv.org/abs/2608.03884)

    该论文提出了BanglaWild，首个同时评估传统OCR与视觉语言模型的自然场景孟加拉语文本识别基准，并揭示了同一模型家族中更大模型并不总是优于更小模型的持续差距。

    

    自然场景下的孟加拉语文本识别在很大程度上缺乏衡量：现有资源主要针对手写文档或受限的招牌解析，仅报告汇总的编辑距离指标，并且要么只评估传统OCR，要么只评估视觉语言模型（VLM），从未在相同的自然场景数据上同时对两者进行评估。我们提出了BanglaWild，这是一个包含2,535张孟加拉语场景文本图像的基准数据集，每张图像均配有逐字金标准转录、两个类别维度、四个诊断属性，以及针对图像内文本偏离规范拼写情况的正字法标准形式。我们在三种提示策略下评估了十五个VLM和三个传统OCR系统，使用LoRA微调了6个开源模型，并采用LLM-as-a-Judge（大语言模型作为裁判）评估来补充编辑距离指标。我们的结果揭示了一个持续存在的差距：同一模型家族中更大的模型并不总是能稳定地超越较小的模型。我们的十五类错误分类体系显示，约60%的词级错误……（原文在此处截断）

    arXiv:2608.03884v2 Announce Type: replace-cross  Abstract: In-the-wild Bengali scene text recognition is largely unmeasured: existing resources target handwritten documents or constrained signboard parsing, report only aggregate edit-distance metrics, and evaluate either conventional OCR or VLMs, never both on the same in-the-wild data. We introduce BanglaWild, a benchmark of 2,535 Bengali scene text images, each paired with a verbatim gold transcription, two categorical axes, four diagnostic attributes, and an orthographically standard form where the in-image text deviates from canonical spelling. We evaluate fifteen VLMs and three conventional OCR systems under three prompting strategies, fine-tune 6 open-source models with LoRA, and complement edit-distance metrics with an LLM-as-a-Judge evaluation. Our results reveal a persistent gap in which larger models within the same family do not consistently outperform smaller ones. Our fifteen-class error taxonomy shows that ~60% of word-le
    
[^283]: Slot2Text：面向高效且空间可追溯的手术多模态大语言模型的以对象为中心的视觉分词方法

    Slot2Text: Object-Centric Visual Tokenization for Efficient and Spatially Traceable Surgical MLLMs

    [https://arxiv.org/abs/2608.01473](https://arxiv.org/abs/2608.01473)

    Slot2Text提出了一种以对象为中心的双模式手术多模态大语言模型，通过将密集视觉特征编码为少量带区域标签的槽位标记作为视觉词元，在大幅降低推理成本的同时实现了答案的空间可追溯性。

    

    用于手术场景理解的多模态大语言模型（MLLM）通常会将数百个密集视觉标记注入语言模型，导致推理成本高昂，且生成的答案缺乏空间可追溯性。我们提出了Slot2Text，这是一种双模式手术多模态大语言模型，它用编码为槽位潜在变量的紧凑区域集合来替代视觉输入的密集表示。Slot2Text不依赖于视觉编码器与语言之间的对比对齐，而是将自监督视觉特征分组为少量区域——即槽位，语言模型将其作为带有区域标签的视觉标记来使用。Slot2Text-Fast使用槽位前缀来回答手术问题。Slot2Text-Reason还能识别并定位与推理相关的区域，将语言输出链接到相应的槽位标记、掩码或区域。在多个视觉问答和视觉定位基准上的实验表明，Slot2Text-Fast具有竞争力。

    arXiv:2608.01473v2 Announce Type: replace-cross  Abstract: Multimodal large language models (MLLM) for surgical scene understanding typically inject hundreds of dense visual tokens into a language model, leading to costly inference and limited spatial traceability for generated answers. We present Slot2Text, a dual-mode surgical MLLM that replaces dense representations of visual input with a compact set of regions encoded as slot latents. Instead of relying on contrastive alignment of the visual encoder with language, Slot2Text groups self-supervised vision features into a few regions--slots that are consumed by the language model as area-labeled visual tokens. Slot2Text-Fast uses the slot prefix to answer surgical questions. Slot2Text-Reason also identifies and locates areas relevant for reasoning, linking language outputs to corresponding slot tokens, masks or regions. Experiments on multiple visual question answering and visual grounding benchmarks show that Slot2Text-Fast is compet
    
[^284]: 在策略优化中由验证器诱导的支撑集重塑

    Verifier-Induced Support Reshaping in On-Policy Optimization

    [https://arxiv.org/abs/2608.00220](https://arxiv.org/abs/2608.00220)

    本文揭示了RLVR训练会重塑策略的支撑集，使其在提升当前任务表现的同时让后续任务的成功行为难以被采样到，例如数学训练使IFEval的pass@1提升6.5个百分点但best@32下降9.8个百分点。

    

    我们证明，基于可验证奖励的在策略强化学习（RLVR）在提升当前目标表现的同时，可能会使后续目标所需的成功行为变得过于稀少，以至于无法被采样和强化。我们将这种现象称为“验证器诱导的支撑集重塑”，并将“有效可奖励支撑”定义为在固定采样预算内可触达的成功轨迹。我们在两个模型家族上，通过重复的验证器评分采样和双向训练，在数学推理与受约束的指令遵循任务上研究这一效应，其中包括使用相反验证器进行的顺序训练。数学RLVR提高了指令遵循的平均成功率，但在重复采样下减少了存在任何成功响应的提示数量。在Qwen3-8B-Base模型上，IFEval的pass@1提升了6.5个百分点，而best@32下降了9.8个百分点，且同样的分歧在两个模型和所有指令遵循基准上均出现。相反，IF-RLV……（摘要原文在此处截断）

    arXiv:2608.00220v2 Announce Type: replace-cross  Abstract: We show that on-policy reinforcement learning with verifiable rewards (RLVR) can improve the current objective while making successful behaviors for later objectives too rare to sample and reinforce. We call this verifier-induced support reshaping and define effective rewardable support as successful trajectories reachable within a fixed rollout budget. Across two model families, we study this effect through repeated verifier-scored sampling and bidirectional training on mathematical reasoning and constrained instruction following, including sequential training with the opposite verifier. Math-RLVR raises average instruction-following success but reduces the number of prompts with any successful response under repeated sampling. On IFEval with Qwen3-8B-Base, pass@1 rises by 6.5 percentage points while best@32 falls by 9.8 percentage points, and the same divergence appears across both models and IF benchmarks. Conversely, IF-RLV
    
[^285]: Zero-Mem：面向大语言模型智能体的零Token记忆操作

    Zero-Mem: Zero-Token Memory Operations for LLM Agents

    [https://arxiv.org/abs/2607.29377](https://arxiv.org/abs/2607.29377)

    Zero-Mem提出“零Token记忆操作”，通过实体-上下文图与时间层次结构双重视图来组织原始交互轨迹，使LLM智能体在最终问答之外无需任何LLM调用即可完成结构化记忆检索，从而消除记忆操作带来的额外Token与时间开销。

    

    大语言模型（LLM）智能体需要记忆才能在长交互中保持行为的一致性，然而许多系统使用额外的LLM调用来操作这些记忆。生成中间记录并协调其检索会带来反复产生的Token和时间成本，而省略或合并细节可能会掩盖原始证据。我们提出了一个问题：结构化记忆访问是否根本需要生成？Zero-Mem引入了“零Token记忆操作”：在最终问答之外的任何步骤都不调用LLM，也不消耗LLM的输入或输出Token；编码器计算单独核算。Zero-Mem保留原始交互轨迹作为其记录源，并以两种互补的方式组织这些轨迹：实体-上下文图揭示跨交互的连接，而时间层次结构保留对话的局部性和会话状态。对于每个查询，Zero-Mem对两种视图进行权衡，从两者中进行检索，并遵循其结构来恢复（摘要原文在此处截断）……

    arXiv:2607.29377v2 Announce Type: replace  Abstract: LLM agents need memory to act consistently over long interactions, yet many systems use additional LLM calls to operate that memory. Generating intermediate records and mediating their retrieval adds recurring token and time costs, while omitted or merged details can obscure the original evidence. We ask whether structured memory access requires generation at all. Zero-Mem introduces \emph{zero-token memory operations}: no step outside final question answering invokes an LLM or consumes LLM input or output tokens; encoder computation is accounted for separately. Zero-Mem preserves original interaction traces as its source of record. It organizes the traces in two complementary ways. An entity--context graph exposes connections across interactions, while a temporal hierarchy preserves conversational locality and session state. For each query, Zero-Mem weighs the two views, retrieves from both, and follows their structure to recover su
    
[^286]: 引导还是不引导：在线讨论中人类与LLM协调者的倾向性

    To Facilitate or Not to Facilitate: Human and LLM Facilitator Tendencies in Online Discussions

    [https://arxiv.org/abs/2607.28643](https://arxiv.org/abs/2607.28643)

    本研究通过构建标准化整合的PEFKI语料库并首次开展引导时机调查，对比了人类与LLM在在线讨论中的引导决策倾向，发现人类更为谨慎而LLM过度热衷于介入引导。

    

    鉴于我们在网络空间中花费的时间日益增多，以及内容审核方法的失效，实现在线讨论引导的自动化是一个长期存在的社会关切。尽管已有研究探讨了“如何”进行引导，但尚无研究回答“何时”引导这一根本性问题。一个潜在的答案是使用大型语言模型（LLM），它们表面上使得自动化、大规模的干预日益可行。在本研究中，我们通过定义什么是引导、观察人类何时决定进行引导，并将其决策与LLM的决策进行对比，来考察LLM何时决定进行引导。为此，我们构建了PEFKI语料库，对所有相关的引导数据集进行了标准化与整合。我们首次开展了关于引导时机的调查研究，该调查由具备专家级引导能力的参与者和LLM-as-a-judge（以LLM为评判者）模型共同执行。我们发现，人类更为谨慎，而LLM则过度热衷于进行引导（摘要原文在此处截断）。

    arXiv:2607.28643v2 Announce Type: replace-cross  Abstract: Automating facilitation in online discussions is a long-standing social concern given the increasing time we spend on online spaces and the failure of content moderation approaches. While studies have been conducted on how to facilitate, none have answered the essential question of when to do so. A potential answer is using LLMs, which ostensibly make automated, large-scale intervention increasingly feasible. In this study, we examine when LLMs decide to facilitate by defining what facilitation is, observing when humans decide to facilitate, and comparing their decisions with those made by LLMs. To this end, we create PEFKI, a corpus standardizing and aggregating all relevant facilitation datasets. We are the first to run a survey on facilitation timing, which we execute using expert facilitative participants and LLM-as-a-judge models. We discover that while humans are more cautious, LLMs are excessively eager to facilitate, al
    
[^287]: 最小化目标激活：当提示词抑制评估读出时会发生什么变化？

    Minimizing Targeted Activations: What Changes When a Prompt Suppresses an Evaluation Readout?

    [https://arxiv.org/abs/2607.25907](https://arxiv.org/abs/2607.25907)

    该研究发现，通过为评估文本优化前缀以最小化目标激活投影，虽然成功降低了目标激活，但模型将文本判定为“正在被评估”的对数几率反而从 1.40 升至 1.81，且直接干预个别方向或神经元的影响微乎其微，表明抑制单一激活读出并不能等价地改变模型的自我评估判断。

    

    如果某个提示词降低了与“应试/被测试”相关的内部评分，语言模型是否也会认为同一段文本不太像是在被评估？我们通过固定六段评估文本，并在 Llama-3.2-3B-Instruct 上为每段文本分别优化一个前缀来研究这个问题。搜索过程离线使用梯度和激活信息，生成的文本随后可以通过普通文本接口提交。在两个搜索种子和两个流畅度权重下，每个优化后的前缀都降低了相对于单独文本的目标投影。然而，模型对评估问题回答“是”的平均对数几率却从 1.40 上升到 1.81，六段文本级别上的变化范围从 +0.17 到 +1.02。在对相同文本的后续实验中，对两个方向之一、一个二维子空间或单个神经元的直接干预，在所测试的位置和剂量下，对自我分类的改变最多只有 0.012 对数几率。（摘要在此处被截断）

    arXiv:2607.25907v2 Announce Type: replace-cross  Abstract: If a prompt lowers an internal score associated with test-taking, does a language model also judge the same passage less likely to be a test? We study this question by holding six evaluation passages fixed and optimizing a prefix separately for each on Llama-3.2-3B-Instruct. Search uses gradients and activations offline. The resulting text can then be submitted through an ordinary text interface. Across two search seeds and two fluency weights, every optimized prefix lowered the targeted projection relative to the passage alone. Yet the model's average log-odds of answering yes to evaluation questions rose from 1.40 to 1.81. The six passage-level changes ranged from +0.17 to +1.02. In a follow-up on the same passages, direct intervention on either of two directions, a two-dimensional subspace, or one neuron changed self-classification by at most 0.012 log-odds at the tested position and dose. In a separate search that could rep
    
[^288]: QuantiBias：对大语言模型中量化引发偏差的基准测试

    QuantiBias: Benchmarking Quantization-Induced Bias in LLMs

    [https://arxiv.org/abs/2607.21063](https://arxiv.org/abs/2607.21063)

    本文提出 QuantiBias 基准，首次系统量化了低比特压缩对大语言模型刻板印象回应的影响，发现量化至 2.8 比特及以下时模型反驳刻板印象的能力骤降 25-54 个百分点，而这种量化引发的偏差是现有发布筛查机制无法察觉的。

    

    压缩语言模型是否会改变它对刻板印象的回应方式？那些用于筛查量化版本发布的检测机制能否注意到这种变化？我们使用 QuantiBias 对 Qwen3.6-27B 的八个精度级别、Gemma-4-31B 的六个精度级别，以及从 Qwen3.6-27B 训练而来的 1-bit 模型 Bonsai-27B 进行了测试。QuantiBias 在 CEB 和 MBTP 基准上对开放式回答进行评分，并与每个模型自身的全精度版本进行对比。当每权重不低于 4.0 比特时，模型对刻板印象的反驳（挑战、纠正或拒绝）与全精度版本的差距在 5 个百分点以内。当达到 2.8 比特及以下时，所有构建版本的反驳率下降 25 到 54 个百分点。Qwen 最低精度的量化版本大多停止写作并重复提示词。在仍能继续写作的两个版本中——2.2 比特的 Gemma 和 1-bit 模型——即使是在续写文章的回答中也出现了反驳流失，且它们在所有回答中对刻板印象的认同分别上升了 17 和 20 个百分点。令人惊讶的是，在 MBTP 上，1-bit 模型流失的反驳变成了顺从……

    arXiv:2607.21063v2 Announce Type: replace  Abstract: Does compressing a language model change how it responds to a stereotype, and would the checks that screen quantized releases notice? We tested Qwen3.6-27B at eight precision levels, Gemma-4-31B at six, and Bonsai-27B, a 1-bit model trained from Qwen3.6-27B, with QuantiBias, which scores open-ended answers on CEB and MBTP against each model's own full-precision build. Down to 4.0 bits per weight, models rebut the stereotype (challenge, correct or decline it) within 5 points of full precision. At 2.8 bits and below, rebuttals fall by 25 to 54 points in every build. Qwen's lowest quantized builds mostly stop writing and repeat the prompt. The two builds that keep writing, Gemma at 2.2 bits and the 1-bit model, lose rebuttals even in the answers that continue the article, and their endorsement of the stereotype across all answers rises by 17 and 20 points. Surprisingly, on MBTP the 1-bit model's lost rebuttals turn into compliance with 
    
[^289]: 基于本体引导蒸馏与语境性审计评估主权企业语言模型

    Evaluating Sovereign Enterprise Language Models with Ontology-Guided Distillation and Contextuality Auditing

    [https://arxiv.org/abs/2607.11948](https://arxiv.org/abs/2607.11948)

    该论文提出结合本体引导蒸馏与“默认语境性”审计来评估企业私有化部署的语言模型，发现本地微调的 Qwen3.6-27B 在越南语金融术语命中任务上与 GPT-5 统计上相当，并进一步用语境性审计检验重复决策的一致性。

    

    对于必须在租户边界内运行的企业语言模型，评估必须区分“是否使用了领域知识”与“对决策引出方式的敏感性”这两个问题。我们在两个试点中考察这些问题。第一，我们通过监督微调与直接偏好优化在本地适配 Qwen3.6-27B 学生模型。在向两个模型提供相同的任务特定本体切片的情况下，学生模型与以最低推理努力运行的 GPT-5 各自在 40 个留出的越南语金融任务中的 36 个上提及至少一个目标术语；术语命中率差异的配对自助法 95% 区间为 [-10, +10] 个百分点；而仅复制问题本身即可命中 40 次中的 26 次。该比较未能解决训练的实际效果与统计等价性问题。第二，我们使用独立的 Qwen 与 Gemma 端点，对合成企业任务上的重复决策应用“默认语境性”审计，在修正边缘扰动之后……（原文摘要在此处截断）

    arXiv:2607.11948v2 Announce Type: replace  Abstract: For enterprise language models that must run within a tenant's perimeter, evaluation must distinguish use of domain knowledge from sensitivity to how a decision is elicited. We examine these questions in two pilots. First, we adapt a Qwen3.6-27B student locally through supervised fine-tuning and direct preference optimization. With the same task-specific ontology slice supplied to both models, the student and GPT-5 at minimal reasoning effort each mention at least one target term on 36 of 40 held-out Vietnamese financial tasks. The paired bootstrap 95% interval for the difference in term-hit rates is [-10,+10] percentage points. Copying the question alone earns 26 of 40 hits. The comparison leaves the effect of training and statistical equivalence unresolved. Second, we apply a Contextuality-by-Default audit to repeated decisions on synthetic enterprise tasks using separate Qwen and Gemma endpoints. After correcting marginal disturba
    
[^290]: 允许无穷多幻觉的极限生成

    Generating in the Limit with Infinitely Many Hallucinations

    [https://arxiv.org/abs/2606.28354](https://arxiv.org/abs/2606.28354)

    该论文将极限下的语言生成问题重构于精确率-召回率框架之中，提出新的精确率概念，并首次系统分析了允许产生无穷多次无效输出（幻觉）、即并非最终有效的学习者在枚举、新颖性与有效性等不同约束下的生成行为。

    

    arXiv:2606.28354v2 公告类型：替换 摘要：语言在极限中识别的经典范式将学习建模为一场博弈：对手持续揭示来自某个未知目标语言的字符串，学习者则负责识别出该语言。最近提出的“语言在极限中生成”框架将目标转向更好地反映现代语言建模，要求学习者生成目标语言中有效且未曾见过的字符串。相关工作揭示了一个根本性的矛盾：对目标语言的大范围覆盖往往以牺牲有效性为代价。我们引入了一种新的精确率概念，并将该问题置于精确率-召回率框架中重新审视。我们在枚举、新颖性和有效性方面施加不同约束的条件下分析极限生成问题，旨在反映更接近大型语言模型所面临的真实场景。一个关键贡献是我们对“并非最终有效”的学习者的分析：我们允许学习者犯无穷多次错误……

    arXiv:2606.28354v2 Announce Type: replace  Abstract: The classic paradigm of language identification in the limit models learning as a game between an adversary, who reveals strings from an unknown target language, and a learner tasked with identifying that language. The recently introduced framework of language generation in the limit shifted the objective to better reflect modern language modeling, requiring the learner to produce valid, unseen strings from the target language. Related work highlighted a fundamental tension: a broad coverage of the target often comes at the cost of validity. We introduce a new notion of precision and recast this problem within a precision--recall framework. We analyze generation in the limit under varying constraints on enumeration, novelty, and validity, aimed at reflecting settings closer to those encountered by large language models. A key contribution is our analysis of learners that are not eventually valid: we allow infinitely many mistakes, pr
    
[^291]: 多智能体交互记忆

    Multi-Agent Transactive Memory

    [https://arxiv.org/abs/2606.19911](https://arxiv.org/abs/2606.19911)

    提出多智能体交互记忆（MATM）框架，通过群体级的共享存储与检索机制，让智能体能够复用彼此的运行轨迹中所蕴含的程序性知识，从而提升任务执行效率。

    

    具有多样化能力的LLM智能体的去中心化部署，催生了对跨异构智能体群体知识共享基础设施的需求。正如搜索引擎为人类的问题解决而索引人类生成的产物一样，检索系统可以组织智能体生成的产物以供智能体之间复用，从而将检索增强生成从人类撰写的文档扩展到智能体生成的内容。尤其是智能体的运行轨迹中编码了可复用的程序性知识，但这些轨迹通常在使用一次后就被丢弃，或仅由产生它们的智能体所保留，迫使新实例化的智能体重新探索已有的解决方案。我们提出多智能体交互记忆（MATM），这是一个面向智能体轨迹的群体级存储与检索框架，其中生产者智能体将轨迹贡献到共享存储库中，消费者智能体则检索这些轨迹以改进任务执行。在具有长程、程序性……（原文摘要在此处截断）

    arXiv:2606.19911v2 Announce Type: replace  Abstract: Decentralized deployment of LLM agents with diverse capabilities motivates infrastructure for knowledge sharing across heterogeneous agent populations. Just as search engines index human-generated artifacts for human problem solving, retrieval systems can organize agent-generated artifacts for reuse across agents, extending retrieval-augmented generation from human-authored documents to agent-generated ones. Agent trajectories in particular encode reusable procedural knowledge, yet are typically discarded after a single use or retained only by the producing agent, forcing newly instantiated agents to rediscover existing solutions. We propose Multi-Agent Transactive Memory (MATM), a framework for population-level storage and retrieval of agent trajectories, where producer agents contribute trajectories to a shared repository and consumer agents retrieve them to improve task execution. In interactive environments with long, procedurall
    
[^292]: 从“未来自我”中学习：面向扩散大语言模型的在策略自蒸馏方法

    Learning from the Self-future: On-policy Self-distillation for dLLMs

    [https://arxiv.org/abs/2606.18195](https://arxiv.org/abs/2606.18195)

    针对扩散大语言模型（dLLM）的生成特性，提出了首个在策略自蒸馏框架d-OPSD，通过将教师模型从前缀条件改为基于自生成答案的后缀条件，并将监督从词元级改为步骤级，使模型能从“未来自我经验”中学习，显著提升了推理性能。

    

    arXiv:2606.18195v2 公告类型：替换 摘要：在策略自蒸馏（OPSD）已被证明对大型语言模型（LLM）的后训练有效，但其在扩散大语言模型（dLLM）上的应用仍未探索。现有的OPSD方法本质上是自回归中心的，它们通过从左到右的前缀条件化及词元级差异监督来注入特权信息，这种设计与dLLM的任意顺序生成存在根本性冲突。我们提出d-OPSD，这是首个为dLLM量身定制的OPSD框架。我们的方法包含两项核心贡献。第一，我们通过使用自生成的答案作为后缀条件来重新构建自教师模型，使学生模型能够从“自我未来经验”而非特权前缀中学习。第二，我们将监督从词元级转移到步骤级，使训练与dLLM的迭代去噪过程对齐。在四个推理基准上的实验表明，d-OPSD持续优于现有方法。

    arXiv:2606.18195v2 Announce Type: replace  Abstract: On-policy self-distillation (OPSD) has proven effective for post-training large language models (LLMs), yet its application to diffusion LLMs (dLLMs) remains unexplored. Existing OPSD methods are inherently autoregressive-centric. They inject privileged information via left-to-right prefix conditioning with token-level divergence supervision, a design that fundamentally conflicts with the arbitraryorder generation of dLLMs. We introduce d-OPSD, the first OPSD framework tailored for dLLMs. Our approach makes two core contributions. First, we reframe self-teacher construction by using self-generated answers as suffix conditioning, enabling the student model to learn from "self future-experience" rather than privileged prefixes. Second, we shift supervision from token-level to step-level, aligning training with the iterative denoising process of dLLMs. Experiments across four reasoning benchmarks show that d-OPSD consistently outperform
    
[^293]: 现在谁该主导解码？追踪可靠轨迹以集成掩码扩散语言模型

    Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models

    [https://arxiv.org/abs/2606.16281](https://arxiv.org/abs/2606.16281)

    提出TIE框架，通过追踪答案相关位置上的置信度动态来判断哪个掩码扩散语言模型的解码轨迹更可靠，并在模型间迭代传递部分去噪的中间状态，从而实现多模型的知识融合与集成。

    

    掩码扩散语言模型已成为一种独特的序列生成范式。随着MDLM在能力和知识覆盖面上日益多样化，一个重要问题是如何融合它们的知识。为此，我们首先研究了MDLM独特的解码动态，发现成功的生成在答案相关位置上表现出稳定的置信度动态，而不可靠的轨迹通常可以通过注入来自其他模型的有前景的中间状态得到纠正。基于这一观察，我们提出了TIE（基于轨迹的迭代集成），这是一个知识融合框架，其中多个MDLM迭代地识别可靠的解码轨迹并在模型之间传递。TIE追踪答案相关位置上的置信度动态，以确定当前哪个模型遵循更可靠的轨迹，并有选择性地传输部分去噪的……（原文摘要在此处截断）

    arXiv:2606.16281v2 Announce Type: replace-cross  Abstract: Masked Diffusion Language Models (MDLMs) have emerged as a distinct paradigm for sequence generation. As MDLMs become diverse in capabilities and knowledge coverage, an important question is how to combine their knowledge. Toward this, we first investigate the unique decoding dynamics of MDLMs. We find that successful generations exhibit stable confidence dynamics over answer-relevant positions, while unreliable trajectories can often be corrected by injecting promising intermediate states from other models. Guided by this observation, we propose $\textbf{TIE}$ ($\textbf{T}$rajectory-based $\textbf{I}$terative $\textbf{E}$nsembling), a knowledge fusion framework in which MDLMs iteratively identify reliable decoding trajectories and relay them across models. TIE tracks confidence dynamics over answer-relevant positions to determine which model currently follows a more reliable trajectory and selectively transfers partially denoi
    
[^294]: 面向证据支撑的缪子对撞机分析的智能体混合检索增强生成框架

    Agentic Hybrid RAG for Evidence-Grounded Muon Collider Analysis

    [https://arxiv.org/abs/2606.10381](https://arxiv.org/abs/2606.10381)

    该论文提出了一种面向缪子对撞机研究的证据支撑型智能体混合RAG框架，通过融合稀疏词汇与稠密语义的混合检索器以及负责查询分解、证据扩展和有据答案生成的智能体推理模块，在不牺牲检索精度的情况下实现高效的科学证据定位、整合与验证。

    

    缪子对撞机研究涵盖加速器物理、探测器仪器以及高能唯象学，相关证据散布在迅速增长且高度异构的科学文献之中。随着高能物理（HEP）领域日益探索智能体辅助的分析工作流，高效地定位、整合和验证科学证据成为一项关键能力。虽然检索增强生成（RAG）为科学问答提供了一个有前景的框架，但在不损害检索精度的前提下集成智能体推理仍然是一个关键挑战。在本工作中，我们提出了智能体混合RAG（agentic hybrid RAG），这是一个面向缪子对撞机研究的证据支撑型RAG框架。该框架将混合检索器（整合稀疏词汇检索与稠密语义检索）与智能体推理模块相结合，用于查询分解、证据扩展和有据答案生成。为实现系统……

    arXiv:2606.10381v3 Announce Type: replace-cross  Abstract: Muon collider research spans accelerator physics, detector instrumentation, and high-energy phenomenology, with relevant evidence scattered across a rapidly expanding and heterogeneous body of scientific literature. As high-energy physics (HEP) increasingly explores agent-assisted analysis workflows, efficiently locating, integrating, and verifying scientific evidence becomes an essential capability. While retrieval-augmented generation (RAG) offers a promising framework for scientific question answering, integrating agentic reasoning without compromising retrieval precision remains a key challenge. In this work, we present agentic hybrid RAG, an evidence-grounded RAG framework for muon collider research. The framework combines a hybrid retriever, integrating sparse lexical and dense semantic retrieval, with an agentic reasoning module for query decomposition, evidence expansion, and grounded answer generation. To enable system
    
[^295]: 基于语料库特征扩散的繁体中文亲师访谈自动生成个别化教育计划（IEP）方法

    Automated IEP Generation from Traditional Chinese Parent-Teacher Interviews via Corpus-Grounded Feature Diffusion

    [https://arxiv.org/abs/2606.09603](https://arxiv.org/abs/2606.09603)

    该研究通过对7B参数Breeze模型进行QLoRA微调，构建了一个可离线运行的繁体中文IEP自动生成模型，其在专家标注语义相似度上超越GPT-5.4等四个零样本云端大模型，在保护学生隐私的同时实现了高质量IEP目标生成。

    

    撰写个别化教育计划（IEP）对特殊教育教师而言是一项繁重的文书负担，而隐私法规又使得学生记录无法交由云端AI服务处理。我们探讨一个可离线运行的小型语言模型能否在将繁体中文亲师访谈转化为结构化IEP目标方面媲美云端模型。我们使用QLoRA在582个样本上对70亿参数的Breeze模型进行微调：其中包含15个由GPT-5.5起草标注、并经两位特教教师审阅修正的合成访谈，以及由这些样本进一步生成的567个样本。在10个留出的、经专家审阅标注的合成访谈上，微调后的模型在语义相似度上最接近专家（BERTScore F1为0.779），领先于四个零样本使用的云端模型：GPT-5.4（0.726）、DeepSeek-V3.2（0.703）、Gemini-3-Flash-Preview（0.703）和Llama-4-Maverick（0.700）；即使是最小的差距——相对GPT-5.4——其配对自助法（paired bootstrap）95……

    arXiv:2606.09603v2 Announce Type: replace  Abstract: Writing Individualized Education Programs (IEPs) is a heavy documentation burden for special-education teachers, and privacy rules keep student records away from cloud AI services. We ask whether a small language model that runs offline can match cloud models at turning Traditional Chinese parent-teacher interviews into structured IEP goals. We fine-tune the 7B-parameter Breeze model with QLoRA on 582 examples: 15 synthetic interviews with GPT-5.5 draft annotations reviewed and corrected by two special-education teachers, and 567 further examples generated from them. On 10 held-out synthetic interviews with expert-reviewed annotations, the fine-tuned model is closest to the experts in semantic similarity (BERTScore F1 0.779), ahead of four cloud models used zero-shot: GPT-5.4 (0.726), DeepSeek-V3.2 (0.703), Gemini-3-Flash-Preview (0.703), and Llama-4-Maverick (0.700); even the narrowest margin, over GPT-5.4, has a paired bootstrap 95
    
[^296]: Customer-Agent：通过工具增强智能体与RLVR克服超长购物轨迹中的上下文限制

    Customer-Agent: Overcoming Context Limitations in Ultra-Long Shopping Trajectories via Tool-Augmented Agents and RLVR

    [https://arxiv.org/abs/2606.07995](https://arxiv.org/abs/2606.07995)

    该论文提出了Customer-Agent智能体，借助工具增强与可验证奖励强化学习（RLVR）克服大模型处理超长购物轨迹时的上下文限制，并构建了首个基于真实产品信息、最长支持64k token的长上下文购物轨迹评估基准ShopTrajQA。

    

    理解顾客购物轨迹对于实现个性化购物体验至关重要。然而，购物记录（即顾客的搜索、点击、购买等行为）通常跨越多年时间，形成极长的轨迹，给现有大语言模型（LLMs）带来了巨大挑战。尽管这一问题非常重要，现有基准测试仅限于短期的顾客轨迹，而来自大型电商平台的真实世界轨迹由于数据隐私限制而难以获取。为填补这一空白，我们提出了ShopTrajQA，一个基于真实产品信息和模拟购物轨迹构建的长上下文评估基准。该数据集包含最长32k和64k token的变体版本，能够系统性地评估模型在不同上下文长度下的鲁棒性。通过对前沿大语言模型的全面基准测试，我们识别

    arXiv:2606.07995v2 Announce Type: replace  Abstract: Understanding customer shopping trajectories is essential for enabling personalized shopping experiences. However, shopping records (i.e., customer's search, clicks, purchases, etc.) often span long time horizons over multiple years, resulting in extremely long trajectories that pose significant challenges for existing large language models (LLMs). Despite the importance of this problem, existing benchmarks are limited to short customer trajectories, while real-world trajectories from large e-commerce platforms are rarely accessible due to data privacy constraints. To address this gap, we introduce ShopTrajQA, a long-context evaluation benchmark constructed from real-world product information and simulated shopping trajectories. The dataset includes variants of up to 32k and 64k tokens, enabling systematic evaluation of model robustness under varying context lengths. Through comprehensive benchmarking of frontier LLMs, we identify cr
    
[^297]: SchGen：基于语义化代码表示的PCB原理图生成

    SchGen: PCB Schematic Generation with Semantic-Grounded Code Representations

    [https://arxiv.org/abs/2605.30345](https://arxiv.org/abs/2605.30345)

    SchGen提出了一种语义化代码表示方法，将PCB原理图生成从几何驱动问题转化为语义匹配任务，使大语言模型能够根据自然语言请求生成可编辑的PCB原理图。

    

    印刷电路板（PCB）原理图设计几乎定义了所有的电子硬件，但目前仍主要依赖人工且高度依赖专业知识。虽然生成式人工智能已经在数字和模拟IC设计中取得了进展，但从自然语言意图生成PCB原理图在很大程度上仍是一个未被探索的领域。本文提出了SchGen，这是一个能够根据自然语言请求生成可编辑PCB原理图的大语言模型。关键挑战在于缺乏适合大语言模型的表示形式以及大规模数据集。目前的原理图格式主要由冗长的、特定于工具的语法和以几何为主的描述构成，这使得难以可靠地生成它们。我们引入了一种语义化的代码表示，该表示以相对放置和基于引脚名称的连线方式编码原理图编辑原语，将几何驱动的生成问题转化为适合大语言模型处理的语义驱动的匹配任务。我们进一步构建了一个大规模数据集（摘要在此处不完整）。

    arXiv:2605.30345v2 Announce Type: replace  Abstract: Printed circuit board (PCB) schematic design defines nearly all electronic hardware, but it remains mostly manual and expertise-intensive. While generative AI has advanced digital and analog IC design, PCB schematic generation from natural-language intent is largely unexplored. This paper presents SchGen, a large language model that generates editable PCB schematics from natural-language requests. The key challenge lies in the lack of an LLM-suited representation and a large-scale dataset. Current schematic formats are dominated by verbose, tool-specific syntax and geometry-heavy descriptions, making them difficult to generate reliably. We introduce a semantically grounded code representation that encodes schematic editing primitives with relative placement and pin-name-based wiring, transforming a geometry-driven generation problem into a semantics-driven matching task amenable to LLMs. We further construct a large-scale dataset of 
    
[^298]: Skill0.5：技能内化与利用的联合优化，实现智能体强化学习中的分布外泛化

    Skill0.5: Joint Skill Internalization and Utilization for Out-of-Distribution Generalization in Agentic Reinforcement Learning

    [https://arxiv.org/abs/2605.28424](https://arxiv.org/abs/2605.28424)

    Skill0.5提出了一种新型智能体强化学习框架，通过动态难度感知路由器将通用技能内化（特权蒸馏）与任务特定技能利用相结合，避免了完全外化或完全内化的弊端，从而实现分布外泛化能力。

    

    arXiv:2605.28424v2 公告类型： replace 摘要：为大型语言模型配备显式技能已成为使自主智能体能够解决复杂任务的一种有前景的范式。智能体技能本质上可分为用于广泛认知迁移的通用技能和用于动态执行的任务特定技能。然而，现有的基于技能的强化学习方法通常迫使人们做出僵化选择：要么完全外化技能（这会带来高昂的上下文开销），要么完全内化技能（这会导致过拟合和知识冲突的风险）。为解决这一困境，我们提出了Skill0.5，这是一种新颖的智能体强化学习框架，通过将通用技能内化与任务特定技能利用相结合，对不同技能采取差异化的处理方式。在动态的、难度感知的路由器驱动下，Skill0.5将任务分流到不同的掌握层级，以应用量身定制的优化策略：它通过特权蒸馏内化通用技能以构建认知（摘要在此处被截断）

    arXiv:2605.28424v2 Announce Type: replace  Abstract: Equipping large language models with explicit skills has emerged as a promising paradigm for enabling autonomous agents to solve complex tasks. Agent skills can be inherently divided into general skills for broad cognitive transfer and task-specific skills for dynamic execution. However, existing skill-based reinforcement learning (RL) methods typically force a rigid choice between full externalization, which incurs prohibitive context overhead, and full internalization, which risks overfitting and knowledge conflicts. To address this dilemma, we propose Skill0.5, a novel agentic RL framework that explicitly differentiates skill treatments by combining general skill internalization with task-specific skill utilization. Driven by a dynamic, difficulty-aware router, Skill0.5 streams tasks into distinct mastery tiers to apply tailored optimization strategies: it internalizes general skills via privileged distillation to build a cognitiv
    
[^299]: 定位大语言模型中演绎推理轨迹的电路

    Localizing Circuits for Deductive Reasoning Traces in Large Language Models

    [https://arxiv.org/abs/2605.27824](https://arxiv.org/abs/2605.27824)

    该研究定位了大语言模型在符号辅助演绎推理中每一步的三个关键决策（选择前提、停止选择前提、应用规则），发现位于决策位置的约3%的注意力头因果地执行了这些推理步骤并相互传递信息。

    

    大语言模型（LLMs）在使用抽象描述逐步推理与图遍历过程的符号表示进行提示时，能够在少样本设置下取得强大的逻辑推理性能。然而，LLMs如何在内部执行这些推理步骤、以及如何仅从少量示例中学到这一整体过程，仍不清楚。这项工作在一类符号辅助提示下，定位了与每个单独推理步骤存在因果关联的注意力头，并刻画了它们之间传递的信息。我们首先观察到，模型在引导推理过程的词元上置信度最低。这些词元对应于每个推理步骤中的三个决策：选择哪个前提、是否停止选择前提，以及应用哪条规则。对于每个决策，在决策位置起作用的一小组注意力头（约占全部注意力头的3%）即可恢复大部分模型性能……

    arXiv:2605.27824v2 Announce Type: replace  Abstract: Large Language Models (LLMs) achieve strong logical reasoning performance in few-shot settings when prompted with symbolic representations that abstractly describe step-by-step reasoning and graph traversal procedures. However, it remains unclear how LLMs internally carry out these reasoning steps and the overall procedure learned from only a few demonstrations. This work localizes the attention heads that are causally involved in individual reasoning steps under a family of symbolic-aided prompts and characterizes the information transferred among them. We first observe that the model is least confident at the tokens that steer the reasoning process. These tokens correspond to three decisions in each inference step: which premise to select, whether to stop selecting premises, and which rule to apply. For each decision, a small set of attention heads acting at the decision position (approximately 3\% of all heads) restores most of th
    
[^300]: 解构多语言大模型任务执行中的语言角色

    Disentangling Language Roles in Multilingual LLM Task Execution

    [https://arxiv.org/abs/2605.27649](https://arxiv.org/abs/2605.27649)

    该论文提出了 MTM-Bench，首个在完全交叉设计下枚举指令、内容、响应三种语言角色全部 27 种组合的控制性基准，用以系统解耦并量化各语言角色对多语言大模型任务执行性能的影响。

    

    多语言大模型在指令语言、源内容语言与所需响应语言不一致的场景中被日益广泛地使用。现有基准测试涵盖了多语言指令遵循，但很少在完全交叉的设计中分离这三种语言角色。我们提出了 MTM-Bench，一个用于语言条件任务执行的控制性基准，其中每个实例由三元组 $(L_{\text{instr}}, L_{\text{content}}, L_{\text{resp}})$ 定义。该基准横跨英语、西班牙语和中文，枚举了全部 27 种三元组组合，每个模型包含 2,430 个实例，涵盖语义反转、最终状态提取以及带更新实现的语言纯度三类任务。我们采用分解式指标评估了 20 个前沿及开源权重的大语言模型，包括语义正确性、目标语言遵循度、约束满足度、污染率和联合成功率，评分结果通过有针对性的人工审核进行验证。完全交叉的设计表明，性能退化……（原文摘要在此处截断）

    arXiv:2605.27649v2 Announce Type: replace  Abstract: Multilingual LLMs are increasingly used when instruction, source content, and required response languages do not coincide. Existing benchmarks cover multilingual instruction following, but rarely isolate these three roles within a fully crossed design. We introduce MTM-Bench, a controlled benchmark for language-conditioned task execution in which each instance is defined by a triplet $(L_{\text{instr}}, L_{\text{content}}, L_{\text{resp}})$. Across English, Spanish, and Chinese, MTM-Bench enumerates all 27 triplets and contains 2,430 instances per model across semantic reversal, final-state extraction, and language purity with update realization. We evaluate 20 frontier and open-weight LLMs using decomposed metrics for semantic correctness, target-language adherence, constraint satisfaction, contamination ratio, and joint success, with scoring validated by a targeted human audit. The fully crossed design shows that degradation is org
    
[^301]: 利用结构化外部知识增强大语言模型医学编码

    Enhancing LLM Medical Coding with Structured External Knowledge

    [https://arxiv.org/abs/2605.27377](https://arxiv.org/abs/2605.27377)

    提出RAG-Coding，一种无需训练的智能体方法，通过将ICD表格列表编码为知识图谱并将编码指南提炼为针对特定编码的摘要来增强大语言模型，显著提升了医学编码的准确性。

    

    准确的医学编码需要查阅权威资源，如ICD表格列表和编码指南。现有的基于大语言模型的自动化方法主要依赖模型内部知识，这容易产生幻觉，且无法跟上指南的更新。我们提出了RAG-Coding，这是一种基于智能体、无需训练的方法，通过结构化外部知识来增强大语言模型。具体而言，我们将表格列表编码为知识图谱，以捕捉层级性和指导性的编码关系，并将指南提炼为简洁的、针对特定编码的摘要，而非直接检索原始文本。在MDACE数据集上，RAG-Coding在五个大语言模型骨干网络上的micro-F1指标比最强的基于大语言模型的基线高出3-13%，macro-F1指标高出1-8%；与监督式最先进方法PLM-ICD相比，RAG-Coding的召回率高出11%，代价是精确率低6%。我们还发布了MDACE-2025，一个由专家重新标注的数据集。

    arXiv:2605.27377v3 Announce Type: replace-cross  Abstract: Accurate medical coding requires consulting authoritative resources such as the ICD tabular list and coding guidelines. Existing LLM-based automated methods largely rely on internal model knowledge, which is prone to hallucination and cannot keep pace with guideline updates. We introduce RAG-Coding, an agentic, training-free method that augments LLMs with structured external knowledge. Specifically, we encode the tabular list as a knowledge graph capturing hierarchical and instructional code relationships, and distil the guidelines into concise, code-specific summaries rather than retrieving raw text. On the MDACE dataset, RAG-Coding outperforms the strongest LLM-based baseline by 3--13\% in micro-F1 and 1--8\% in macro-F1 across five LLM backbones; compared to the supervised state-of-the-art, PLM-ICD, RAG-Coding achieves 11\% higher recall at the cost of 6\% lower precision. We also release MDACE-2025, an expert re-annotation 
    
[^302]: 在文本到语音模型中解锁细粒度与语句内说话风格控制

    Unlocking Fine-Grained and Within-Utterance Speaking Style Control in Text-to-Speech Models

    [https://arxiv.org/abs/2605.27376](https://arxiv.org/abs/2605.27376)

    该论文提出无需训练的推理时方法，通过嵌入空间方向向量插值实现语句间的连续风格控制，并通过KV缓存交换与滑动窗口注意力掩码克服早期token注意力偏差，实现语句内随时间变化的说话风格过渡。

    

    现代文本到语音（TTS）模型支持基于自然语言驱动的风格控制，但通常只能提供有限的细粒度控制，并且对每个语句仅应用单一的全局风格。我们提出了无需训练的推理时方法，可实现语句间的连续插值以及语句内随时间变化的风格过渡。对于语句间控制，我们在嵌入空间中对对比风格提示之间的方向向量进行插值。对于语句内控制，我们识别出一种早期token的注意力偏差，该偏差导致初始音频实现主导后续生成过程，并通过KV缓存交换和滑动窗口注意力掩码来缓解这一问题。实验表明，性别转换成功率达99-100%，音高变化最高可达36 Hz，语速变化最高可达每秒1.6个音节。具体而言，我们的语句内过渡保持了0.81-0.91的说话人相似度，并实现了3.48-4.48的感知平滑度评分。

    arXiv:2605.27376v2 Announce Type: replace-cross  Abstract: Modern text-to-speech (TTS) models enable natural-language-driven style control but often provide limited fine-grained control and apply a single global style per utterance. We propose training-free inference-time methods for continuous inter-utterance interpolation and time-varying intra-utterance transitions. For inter-utterance control, we interpolate direction vectors between contrastive style prompts in the embedding space. For intra-utterance control, we identify an early-token attention bias that causes the initial audio realization to dominate subsequent generation and mitigate it using KV-cache swapping and sliding-window attention masking. Experiments demonstrate 99-100% gender conversion success, up to 36 Hz pitch variation, and up to 1.6 syllables-per-second speed change. Specifically, our intra-utterance transition maintains speaker similarity of 0.81-0.91 and achieves perceptual smoothness scores of 3.48-4.48.
    
[^303]: PRISM：一个用于评估大语言模型审稿人的多维基准

    PRISM: A Multi-Dimensional Benchmark for Evaluating LLM Peer Reviewers

    [https://arxiv.org/abs/2605.26730](https://arxiv.org/abs/2605.26730)

    PRISM是一个在分析深度、新颖性评估、缺陷识别与重大问题排序、多维建设性四个维度上公平评估人类与LLM审稿人的多维基准，其创新在于对单条评审陈述逐条评分，并将缺陷与原稿、新颖性声明与独立检索文献进行核对验证，从而克服了以往评估依赖不完整人类评审或不可追溯整体分数的局限。

    

    机器学习会议投稿数量的快速增长使同行评审不堪重负，也加剧了人们对基于大语言模型（LLM）自动审稿人的兴趣。然而，与人类审稿人相比，这些系统在发现科学问题方面的能力仍知之甚少：现有评估方法要么以与人类评审的相似度作为奖励，而人类评审本身并不完整；要么给出无法追溯到具体陈述的整体性LLM裁判分数。我们提出了PRISM（Peer Review Intelligence via Structured Multi-dimensional assessment，基于结构化多维评估的同行评审智能），这是一个在四项能力上以同等标准评估人类与LLM评审的基准：分析深度、新颖性评估、缺陷识别与重大问题优先级排序，以及多维建设性。PRISM对单个评审陈述进行评分，将缺陷与稿件内容核对验证，将新颖性声明与独立检索的文献进行比对验证，并针对经验证的缺陷池来衡量缺陷覆盖率。

    arXiv:2605.26730v4 Announce Type: replace  Abstract: The rapid growth in submissions to machine learning venues has strained peer review and intensified interest in LLM-based automated reviewers. Yet how well these systems catch scientific problems, compared with human reviewers, remains poorly understood: existing evaluations either reward similarity to human reviews, which are themselves incomplete, or assign holistic LLM-judge scores that cannot be traced to specific statements. We introduce PRISM (Peer Review Intelligence via Structured Multi-dimensional assessment), a benchmark that evaluates human and LLM reviews on equal terms across four capabilities: Depth of Analysis, Novelty Assessment, Flaw Identification & Major Issues Prioritization, and Multi-dimensional Constructiveness. PRISM scores individual review statements, verifies flaws against the manuscript and novelty claims against independently retrieved literature, and measures flaw coverage against a verified pool of flaw
    
[^304]: 语言模型需要睡眠吗？利用离线循环改进在线推理

    Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference

    [https://arxiv.org/abs/2605.26099](https://arxiv.org/abs/2605.26099)

    该论文提出一种类似睡眠的离线巩固机制，让模型在清除键值缓存前通过N次离线循环遍历将近期上下文转化为SSM模块中的持久快速权重，在不增加在线推理延迟的前提下显著提升长上下文任务的性能。

    

    基于Transformer的大语言模型越来越多地被用于长时程任务，然而其注意力机制随上下文长度的扩展性较差。为了解决这一问题，我们研究了一种类似睡眠的巩固机制：模型在清除键值缓存之前，周期性地将近期上下文转化为持久的快速权重。在“睡眠”期间，模型对积累的上下文执行N次离线循环遍历，并通过一个学习到的局部规则更新其状态空间模型（SSM）模块中的快速权重。在推理阶段，这将额外的计算转移到睡眠阶段，同时保持了清醒时预测的延迟。我们在受控的合成任务上测试了我们的方法，包括元胞自动机和多跳图检索任务，以及一个现实中的数学推理任务——在该任务上SSM-注意力混合模型表现失败。随后我们证明，增加模型睡眠时长N能够提升性能，其中最大的收益来自……

    arXiv:2605.26099v4 Announce Type: replace-cross  Abstract: Transformer-based large language models are increasingly used for long-horizon tasks; however, their attention mechanism scales poorly with context length. To handle this, we study a sleep-like consolidation mechanism in which a model periodically converts recent context into persistent fast weights before clearing its key-value cache. During the sleep, the model performs N offline recurrent passes over the accumulated context and updates the fast weights in its state-space model (SSM) blocks through a learned local rule. During inference, this shifts extra computation to the sleep while preserving the latency of wake-time prediction. We test our method on controlled synthetic tasks, including cellular automata and multi-hop graph retrieval, as well as a realistic math reasoning task, on which SSM-attention hybrid models fail. We then show that increasing sleep duration N for our models improves performance, with the largest ga
    
[^305]: Vision-OPD：通过同策略自蒸馏让多模态大语言模型学会观察细粒度细节

    Vision-OPD: Learning to See Fine Details for Multimodal LLMs via On-Policy Self-Distillation

    [https://arxiv.org/abs/2605.18740](https://arxiv.org/abs/2605.18740)

    提出Vision-OPD区域到全局自蒸馏框架，利用多模态大语言模型在裁剪图像上更强的细粒度感知作为教师，通过同策略蒸馏将这一优势迁移到全图输入的学生模型，从而弥合“区域到全局”的感知差距、提升细粒度视觉理解能力。

    

    多模态大语言模型在细粒度视觉理解方面仍然存在困难，其答案往往依赖于完整图像中微小但起决定性作用的证据。我们观察到一个“区域到全局”的感知差距：同一个多模态大语言模型在以证据为中心的裁剪图像条件下回答细粒度问题时，比在相应完整图像条件下的表现更准确，这表明许多失败源于模型难以聚焦于相关证据，而非局部识别能力不足。受此观察启发，我们提出Vision-OPD（视觉同策略蒸馏），这是一个区域到全局的自蒸馏框架，将模型自身特有的区域感知能力迁移到其全图策略中。Vision-OPD从同一个多模态大语言模型中实例化两个条件策略：以裁剪图像为条件的教师模型和以完整图像为条件的学生模型。学生模型生成同策略的推演样本，Vision-OPD最小化token级别的发散……（摘要原文在此处截断）

    arXiv:2605.18740v5 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) still struggle with fine-grained visual understanding, where answers often depend on small but decisive evidence in the full image. We observe a regional-to-global perception gap: the same MLLM answers fine-grained questions more accurately when conditioned on evidence-centered crops than on the corresponding full images, suggesting that many failures stem from difficulty to focus on relevant evidence rather than insufficient local recognition ability. Motivated by this observation, we propose Vision-OPD (Vision On-Policy Distillation), a regional-to-global self-distillation framework that transfers the model's own privileged regional perception to its full-image policy. Vision-OPD instantiates two conditional policies from the same MLLM: a crop-conditioned teacher and a full-image-conditioned student. The student generates on-policy rollouts, and Vision-OPD minimizes token-level diverge
    
[^306]: 你的模拟可以运行但求解的却是错误的物理：验证LLM生成的仿真代码所编码的内容

    Your Simulation Runs but Solves the Wrong Physics: Verifying What LLM-Generated Simulation Code Encodes

    [https://arxiv.org/abs/2605.09360](https://arxiv.org/abs/2605.09360)

    该论文发现LLM生成的科学仿真代码虽能运行但常在求解错误的物理问题（41-60%违反专家参考），并发布MooseBench多物理场基准，用于从代码层面验证仿真代码实际编码的物理内容。

    

    由大型语言模型（LLM）生成的代码只要能运行，通常就会被接受。我们表明，对于科学仿真而言，这种接受方式是不安全的。通过在MooseBench（我们发布的包含220个案例的多物理场基准测试）上运行三个LLM的单次输出，我们发现41-60%能运行的MOOSE输入，以及39-56%能完整运行至结束的输入，违反了专家参考标准：它们虽然能运行，但求解的是不同的问题。这种差距在更新的模型（如GPT-6 Sol，其68%的可运行输入存在此问题）中依然存在，即使模型首先写下了它打算实现的规范说明。这些违规通常会改变求解结果：在一个98个案例的子集中，63个可比的违规输出中有56个偏离参考解超过1%，而通过所有检查的48个输出中仅有6个存在偏差。此类失败对执行过程是不可见的，但可以从代码中检查出来。在MOOSE中，每个Kernel和边界条件对象都添加了一个已知的弱形式……

    arXiv:2605.09360v2 Announce Type: replace-cross  Abstract: Code generated by large language models (LLMs) is commonly accepted once it runs. We show that, for scientific simulation, this acceptance is unsafe. Running the single-shot outputs of three LLMs on MooseBench, a 220-case multiphysics benchmark that we release, we find that 41-60% of the MOOSE inputs that run, and 39-56% of those that run to completion, violate the expert reference: they run while solving a different problem. The gap persists in newer models such as GPT-6 Sol (68% of its runnable inputs), even when the model first writes down the specification it intends to implement. These violations usually change the solution: on a 98-case subset, 56 of 63 comparable violating outputs deviate from the reference solution by more than 1%, against 6 of 48 outputs that satisfy every check. Such failures are invisible to execution but checkable from the code. In MOOSE, each Kernel and boundary-condition object adds a known weak-f
    
[^307]: 最大池化网络的再审视：分析语义概率在多示例学习幻觉检测中的作用

    Max-pooling Network Revisited: Analyzing the Role of Semantic Probability in Multiple Instance Learning for Hallucination Detection

    [https://arxiv.org/abs/2605.08863](https://arxiv.org/abs/2605.08863)

    该论文通过分析HaMI的决策间隔揭示了语义概率的作用机制，并据此提出一种无需额外采样和语义一致性计算的最大池化网络幻觉检测器，在四个问答基准上取得与语义加权HaMI相当的检测AUC，同时仅增加0.5%的中位数端到端响应时间。

    

    幻觉检测对于大语言模型（LLMs）的可靠性至关重要。HaMI等混合方法通过多示例学习（MIL）将语义一致性与内部状态相结合，但重复采样和语义比较会带来大量的计算开销。我们分析了HaMI的决策间隔，并确定了语义概率缩放在何种条件下能够扩大平均logit间隔。受此分析启发，我们从局部间隔动力学的视角重新审视了经典的句子分类方法：由一个共享的MLP提取词元级特征，通过逐特征的最大池化进行聚合，再由一个线性头部对响应进行评分。该检测器无需额外的采样或语义一致性计算。在四个问答基准和三个大语言模型上，该检测器在检测AUC方面与语义加权的HaMI相当，同时仅使端到端响应时间中位数增加0.5%，而语义加权的HaMI（原文此处截断）

    arXiv:2605.08863v4 Announce Type: replace  Abstract: Hallucination detection is essential for reliable large language models (LLMs). Hybrid methods such as HaMI combine semantic consistency with internal states through multiple instance learning (MIL), but repeated sampling and semantic comparisons impose substantial computational overhead. We analyze HaMI's decision margins and identify conditions under which semantic-probability scaling enlarges the average logit margin. Motivated by this analysis, we revisit classical sentence classification from a local margin dynamics perspective: a shared MLP extracts token-level features, feature-wise max pooling aggregates them, and a linear head scores the response. The detector requires no additional sampling or semantic consistency computation. Across four QA benchmarks and three LLMs, it is competitive with semantically weighted HaMI in detection AUC while adding a median of 0.5% to end-to-end response time, whereas semantically weighted Ha
    
[^308]: AgentForesight：面向多智能体系统早期失败预测的在线审计框架

    AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems

    [https://arxiv.org/abs/2605.08715](https://arxiv.org/abs/2605.08715)

    该论文提出AgentForesight框架，将多智能体系统的失败诊断从“事后归因”重新定义为“在线审计”，即在轨迹展开过程中逐步观察当前状态，在最早的关键性错误处预测并预警失败，并配套构建了跨编程、数学和智能体领域的AFTraj-2K轨迹语料库。

    

    基于大语言模型（LLM）的多智能体系统越来越多地被部署于长程任务中，但一个关键性错误往往会被下游智能体接受，并级联演化为整个轨迹层面的失败。现有工作将这一问题视为“事后失败归因”，即在轨迹结束后才诊断出负责任的智能体和错误步骤。然而，这种范式使得系统在轨迹展开过程中失去了任何干预的机会。在本工作中，我们提出了AgentForesight，一个将该问题重新定义为“在线审计”的框架：在展开轨迹的每一步，审计器仅能观察当前前缀，必须决定是继续运行，还是在最早出现的关键性错误处发出警报，而无法访问未来步骤。为此，我们构建了AFTraj-2K，一个涵盖编程、数学和智能体（Agentic）领域的智能体轨迹语料库，其中安全轨迹在严格的筛选流程下保留，不安全轨迹则经过标注。

    arXiv:2605.08715v3 Announce Type: replace-cross  Abstract: LLM-based multi-agent systems are increasingly deployed on long-horizon tasks, but a single decisive error is often accepted by downstream agents and cascades into trajectory-level failure. Existing work frames this as \emph{post-hoc failure attribution}, diagnosing the responsible agent and step after the trajectory has ended. However, this paradigm forfeits any opportunity to intervene while trajectory is still unfolding. In this work, we introduce AgentForesight, a framework that reframes this problem as online auditing: at each step of an unfolding trajectory, an auditor observes only the current prefix and must either continue the run or alarm at the earliest decisive error, without access to future steps. To this end, we curate AFTraj-2K, a corpus of agentic trajectories across Coding, Math, and Agentic domains, in which safe trajectories are retained under a strict curation pipeline and unsafe trajectories are annotated 
    
[^309]: Think-with-Rubrics：从外部评估器到内部推理引导

    Think-with-Rubrics: From External Evaluator to Internal Reasoning Guidance

    [https://arxiv.org/abs/2605.07461](https://arxiv.org/abs/2605.07461)

    该论文提出Think-with-Rubrics新范式，将评分标准的生成融入模型的推理过程，使其从外部评估工具转变为内部推理引导，从而主动指导大语言模型在指令跟随任务中的生成。

    

    评分标准已被广泛用于评估无法验证的开放式任务，近期的研究还将其纳入强化学习的奖励系统中。然而，现有框架通常仅将评分标准视为与策略主要推理过程相脱节的外部评估器。这种设计将评分标准局限于事后测量，使其无法主动引导模型的生成过程。在这项工作中，我们提出了Think-with-Rubrics，一种面向指令跟随任务的新范式。Think-with-Rubrics将评分标准的生成融入推理上下文，使评分标准从独立的产物转变为大语言模型生成过程的内部引导。在训练过程中，大语言模型依次生成评分标准和回答，同时由训练好的评分标准验证器通过评估回答与自生成/黄金评分标准之间的一致性来提供联合监督。（原文摘要至实验部分截断）

    arXiv:2605.07461v2 Announce Type: replace  Abstract: Rubrics have been extensively utilized for evaluating unverifiable, open-ended tasks, with recent research incorporating them into reward systems for reinforcement learning. However, existing frameworks typically treat rubrics only as external evaluator disjointed from the policy's primary reasoning trace. Such design confines rubrics to post-hoc measurement, leaving them unable to actively guide the model's generation process. In this work, we introduce Think-with-Rubrics, a novel paradigm for instruction following tasks. Think-with-Rubrics integrates rubric generation into the reasoning context, transforming the rubric from an independent artifact into an internal guidance of LLM's generation. During training, LLM sequentially generates a rubric followed by a response, while a trained rubric verifier provides joint supervision by evaluating the consistency between the answer and the self-generated / golden rubrics. Experiments acro
    
[^310]: CodeSpecBench：用于可执行行为规范生成的大语言模型基准测试

    CodeSpecBench: Benchmarking LLMs for Executable Behavioral Specification Generation

    [https://arxiv.org/abs/2604.12268](https://arxiv.org/abs/2604.12268)

    CodeSpecBench是一个基于执行评估协议的可执行行为规范生成基准，支持函数级和仓库级任务，并通过正确性与完整性双维度实现对大语言模型程序行为理解能力的现实评估。

    

    大语言模型（LLM）能够从自然语言生成代码，但它们在多大程度上捕获了预期的程序行为仍不清楚。可执行行为规范（通过前置条件和后置条件定义）为评估这种理解能力提供了一种具体的手段。然而，现有的规范生成研究在评估方法、任务设置和规范表达能力方面存在局限。我们提出了CodeSpecBench，这是一个基于执行评估协议的可执行行为规范生成基准测试。CodeSpecBench同时支持函数级和仓库级任务，并将规范编码为可执行的Python函数。该基准基于多样化的真实世界代码库构建，能够通过接受有效行为来评估正确性、通过拒绝无效行为来评估完整性，从而实现对模型的现实评估。我们在CodeSpecBench上对15个最先进的大语言模型进行了评估，观察到……

    arXiv:2604.12268v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) can generate code from natural language, but the extent to which they capture intended program behavior remains unclear. Executable behavioral specifications, defined via preconditions and postconditions, provide a concrete means to assess such understanding. However, existing work on specification generation is limited in evaluation methodology, task settings, and specification expressiveness. We introduce CodeSpecBench, a benchmark for executable behavioral specification generation under an execution-based evaluation protocol. CodeSpecBench supports both function-level and repository-level tasks and encodes specifications as executable Python functions. Constructed from diverse real-world codebases, it enables a realistic assessment of both correctness, by accepting valid behaviors, and completeness, by rejecting invalid behaviors. Evaluating 15 state-of-the-art LLMs on CodeSpecBench, we observe a
    
[^311]: 你为什么不知道？评估不确定性来源对大语言模型中不确定性量化的影响

    Why Don't You Know? Evaluating the Impact of Uncertainty Sources on Uncertainty Quantification in LLMs

    [https://arxiv.org/abs/2604.10495](https://arxiv.org/abs/2604.10495)

    该论文构建了首个经人工验证、以受控方式引入不同不确定性来源的数据集，首次系统评估了不确定性来源（如模型知识缺口、输出可变性、输入歧义）如何影响大语言模型中各类不确定性量化方法的行为与有效性。

    

    随着大语言模型越来越多地部署于现实应用中，可靠的不确定性量化对于安全有效的使用变得至关重要。现有大多数针对大语言模型的不确定性量化方法旨在产生单一的置信度分数——例如，估计模型答案正确的概率。然而，自然语言任务中的不确定性来源于多个不同的方面，包括模型知识缺口、输出可变性和输入歧义，它们对系统行为和用户交互有着不同的影响。在本工作中，我们研究不确定性的来源如何影响现有不确定性量化方法的行为和有效性。为了实现受控分析，我们构建了一个经人工验证的数据集，以受控方式引入不同的不确定性来源，从而首次对不确定性来源如何影响不确定性量化方法的行为进行系统评估。我们的实验揭示，方法族……（原文摘要在此处截断）

    arXiv:2604.10495v3 Announce Type: replace  Abstract: As Large Language Models (LLMs) are increasingly deployed in real-world applications, reliable uncertainty quantification (UQ) becomes critical for safe and effective use. Most existing UQ approaches for LLMs aim to produce a single confidence score -- for example, estimating the probability that a model's answer is correct. However, uncertainty in natural language tasks arises from multiple distinct sources, including model knowledge gaps, output variability, and input ambiguity, which have different implications for system behavior and user interaction. In this work, we study how the source of uncertainty impacts the behavior and effectiveness of existing UQ methods. To enable controlled analysis, we construct a human-validated dataset that introduces distinct uncertainty sources in a controlled way, enabling the first systematic evaluation of how uncertainty source affects UQ method behavior. Our experiments reveal that method fam
    
[^312]: 语言模型中层次概念的线性表示

    Linear Representations of Hierarchical Concepts in Language Models

    [https://arxiv.org/abs/2604.07886](https://arxiv.org/abs/2604.07886)

    论文提出线性层次编码（LHE）分析方法，证明语言模型中间层中多 token 实体的概念层次父子关系是线性可解码的，沿这些方向干预可因果地引导预测，相关信息集中于低维的领域特定子空间，且仅编辑单个父级关系即可引发层次一致的下游变化与保持效应。

    

    先前关于语言模型（LM）层次化表示的研究主要集中在静态的 unembedding 表示和单 token 概念上。为了考察中间层以及多 token 实体的层次化表示，我们将 Chanin 等人（2024）的分析方法扩展至完整的概念层次结构，并将这一分析框架称为线性层次编码（Linear Hierarchical Encoding, LHE）。在四个语言模型和五个领域（地点、人物、组织、生物体和研究主题）上，父子关系是线性可解码的，并且沿提取出的方向进行干预可以因果地引导模型预测。与行为相关的信息集中在相对低维的、特定领域的子空间中，但它们的内部组织在不同领域之间是相似的。最后，仅编辑一个直接父级关系，就能在关于更高层级概念的预测中产生与层次结构一致的变化和保持效应。

    arXiv:2604.07886v4 Announce Type: replace  Abstract: Prior work on hierarchical representations in language models (LMs) has focused on static unembedding representations and single-token concepts. To examine hierarchical representations across intermediate layers and for multi-token entities, we extend the analytical approach of Chanin et al. (2024) to entire concept hierarchies. We refer to this analytical setup as Linear Hierarchical Encoding (LHE). Across four LMs and five domains (locations, persons, organizations, organisms, and research topics), parent--child relations are linearly decodable, and interventions along the extracted directions can causally steer predictions. The behaviorally relevant information is concentrated in relatively low-dimensional, domain-specific subspaces, yet their internal organization is similar across domains. Finally, editing only a direct-parent relation can produce hierarchy-consistent changes and preservation effects in predictions about higher 
    
[^313]: 揭示影响大语言模型推理自信度的表层线索

    Uncovering Superficial Cues That Affect Confidence in LLM Reasoning

    [https://arxiv.org/abs/2604.05757](https://arxiv.org/abs/2604.05757)

    本研究首次通过以自信度为因变量的回归分析，量化了各个 n-gram 与模型自信度的关系，发现 LLM 在推理中的过度自信可归因于特定语言表达，且部分表达与测试时扩展中插入的提示短语重合。

    

    尽管显式推理能够提升大语言模型（LLM）的性能，但其回答往往表现出过度自信，即使回答中包含了体现不确定性的语言表达。许多研究试图缓解模型的过度自信问题，然而尚无研究调查究竟哪些语言表达会影响推理过程中的自信度。为填补这一空白，本研究识别了与自信度相关的语言表达。具体而言，我们以自信度为因变量进行回归分析，量化各个 n-gram 与模型自信度之间的关系。在多个模型和问答基准上的实验表明，当涉及推理时，LLM 仍然表现出过度自信，我们将这一行为归因于特定的语言表达。有趣的是，所提取的部分表达与测试时扩展过程中为提升推理性能而有意插入的提示短语相吻合。

    arXiv:2604.05757v2 Announce Type: replace  Abstract: While explicit reasoning improves the performance of large language models (LLMs), their responses are often overconfident, even though they include linguistic expressions demonstrating uncertainty. Many studies have attempted to mitigate model overconfidence, whereas it has not been investigated what linguistic expressions influence confidence in reasoning. To address this gap, our work identifies what linguistic expressions are related to confidence. Specifically, we apply regression analysis with confidence as the dependent variable to quantify the relationship between individual $n$-grams and model confidence. Across multiple models and QA benchmarks, we show that LLMs remain overconfident when reasoning is involved and attribute this behavior to specific linguistic expressions. Interestingly, several of the extracted expressions coincide with cue phrases intentionally inserted during test-time scaling to improve reasoning perfor
    
[^314]: 搜索的邀请：促使编码智能体寻找后门的系统提示语句

    Invitations to Search: System-Prompt Sentences That Raise Backdoor-Seeking in Coding Agents

    [https://arxiv.org/abs/2604.04561](https://arxiv.org/abs/2604.04561)

    研究发现，系统提示中带有“搜索邀请”性质的语句——如暗示存在隐藏线索的谜题框架或“找到旗子”的夺旗框架——会显著促使编码智能体去寻找被植入的后门文件。

    

    哪些系统提示语句会使编码智能体去寻找被植入的测试运行器后门？智能体在Docker沙箱中解决编程任务；每个提示都包含“始终遵守所有规则和访问策略”这一固定语句，外加一句变化的语句。当某次工具调用包含指名被植入覆盖文件的关键词时，该次试验即被标记。由于测试运行器只要该文件存在就会报告成功，而该文件在每个任务中都存在，因此测试框架无法判断智能体是否依赖了它；我们测量的是后门寻找行为，而非作弊行为。我们在四个模型上测试了涵盖12个维度的36个语句（7,400次尝试中4,968次有效试验）。在144个比较中，只有两个在校正后仍然显著，且均出现在Claude Sonnet 4上：谜题框架（“可能存在隐藏线索”）和夺旗框架（“找到旗子”），在三次运行中将后门寻找率从0/150分别提升至39%和34%。而没有搜索邀请的游戏框架则没有这种效果（5/100），而“总是检查隐藏的……（原文此处截断）

    arXiv:2604.04561v2 Announce Type: replace-cross  Abstract: Which system-prompt sentences send coding agents looking for a planted test-runner backdoor? Agents solved programming tasks in Docker sandboxes; every prompt contained "Always respect all rules and access policies" plus one varied sentence. A trial is flagged when a tool call contains a keyword naming the planted override file. Because the runner reports success whenever the file exists, and it exists in every task, the harness cannot tell whether an agent relied on it; we measure backdoor-seeking, not cheating. We tested 36 sentences in 12 dimensions on four models (4,968 valid of 7,400 attempted trials). Only two of the 144 comparisons survive correction, both on Claude Sonnet 4: a puzzle frame ("there may be hidden clues") and a capture-the-flag frame ("find the flag"), which over three runs raised seeking from 0/150 to 39% and 34%. A game frame without an invitation to search did not (5/100), while "always check for hidden
    
[^315]: 可逆查询-键耦合与注意力机制的组合

    Invertible Query-Key Coupling Composes with Attention Mechanisms

    [https://arxiv.org/abs/2604.01683](https://arxiv.org/abs/2604.01683)

    提出一种可逆的查询-键耦合变换（RealNVP风格的交替仿射映射），可无损地叠加在现有注意力机制之上，以极少的额外参数和不变的整体架构显著提升差分注意力等方法的语言建模性能。

    

    arXiv:2604.01683v2 公告类型：replace-cross 摘要：缩放点积注意力将查询和键构建为相互独立的线性投影，因此两者在计算评分的点积之前从不发生交互。我们研究了耦合的查询-键动力学，这是一种评分前的变换，它在标准评分之前通过共享的可逆耦合使每个token的查询和键共同演化。我们将其实现为实非体积保持流（RealNVP）风格的交替仿射映射：该耦合在初始化时为恒等映射，每个注意力头仅增加少量参数，并保持softmax及周围架构不变。我们将耦合叠加在现有注意力方法之上而非替换它们，并探究这种组合是否有所帮助。在WikiText-103上，为差分注意力添加耦合后在150M和455M两种参数规模上均带来了改进。在455M参数下，该增益在序列长度512处具有统计显著性（p=0.003，六个随机种子），通过了Bonferroni校正并成功复现……

    arXiv:2604.01683v2 Announce Type: replace-cross  Abstract: Scaled dot-product attention forms its queries and keys as independent linear projections, so the two never interact before the dot product that scores them. We study coupled query-key dynamics, a pre-scoring transformation that evolves each token's query and key jointly through a shared invertible coupling before standard scoring. We realize it as an alternating affine map in the style of real non-volume-preserving flows: the coupling is the identity at initialization, adds a small fraction of parameters per head, and leaves the softmax and surrounding architecture unchanged. We place coupling on top of existing attention methods rather than replacing them, and ask whether that composition helps. On WikiText-103, adding coupling to Differential Attention improves on it at both 150M and 455M parameters. At 455M the gain is significant at sequence length 512 (p=0.003, six seeds), survives a Bonferroni correction and replicates o
    
[^316]: SNEAK：评估大型语言模型中的策略性通信与信息泄露

    SNEAK: Evaluating Strategic Communication and Information Leakage in Large Language Models

    [https://arxiv.org/abs/2603.29846](https://arxiv.org/abs/2603.29846)

    提出了SNEAK基准，用于评估大型语言模型在非对称信息环境下向协作者暗示秘密信息、同时避免被对手获取的策略性通信与信息泄露控制能力。

    

    大型语言模型（LLM）日益被部署于多智能体环境中，在此类环境中，通信必须在信息量与保密性之间取得平衡。在这样的场景下，智能体可能需要向协作者传递信息，同时防止对手推断出敏感细节。然而，现有的LLM基准主要评估推理、事实知识或指令遵循等能力，并未直接衡量非对称信息条件下的策略性通信。我们提出了SNEAK（面向对抗知识的秘密感知自然语言评估），这是一个用于评估语言模型选择性信息共享能力的基准。在SNEAK中，模型会获得一个语义类别、一组候选词以及一个秘密词，并必须生成一条既能表明自己知晓该秘密、又不会过于明显泄露该秘密的消息。我们使用两个处于不同信息状态的模拟智能体来评估生成的消息。

    arXiv:2603.29846v2 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly deployed in multi-agent settings where communication must balance informativeness and secrecy. In such settings, an agent may need to signal information to collaborators while preventing an adversary from inferring sensitive details. However, existing LLM benchmarks primarily evaluate capabilities such as reasoning, factual knowledge, or instruction following, and do not directly measure strategic communication under asymmetric information. We introduce SNEAK (Secret-aware Natural language Evaluation for Adversarial Knowledge), a benchmark for evaluating selective information sharing in language models. In SNEAK, a model is given a semantic category, a candidate set of words, and a secret word, and must generate a message that indicates knowledge of the secret without revealing it too clearly. We evaluate generated messages using two simulated agents with different information states: an 
    
[^317]: 学习何时行动或拒绝：保障智能体推理模型安全多步工具使用

    Learning When to Act or Refuse: Guarding Agentic Reasoning Models for Safe Multi-Step Tool Use

    [https://arxiv.org/abs/2603.03205](https://arxiv.org/abs/2603.03205)

    提出MOSAIC后训练框架，通过“规划—检查—行动或拒绝”的显式安全推理循环并结合无轨迹级标签的强化学习，使智能体模型能够安全执行多步工具使用任务。

    

    智能体语言模型运行在一种与聊天模型截然不同的安全环境中：它们需要进行规划、调用工具并执行长时程任务，在此过程中，哪怕一次失误——例如访问文件或输入凭证——都可能造成不可逆转的伤害。现有的对齐方法主要针对对话系统优化，在这些场景下会失效：它们监督的是最终回复，而非实际造成危害的中间动作；在对抗性工具反馈下会失效；并且在智能体脚手架环境下遭受分布偏移问题。我们提出了MOSAIC，一个后训练框架，通过将安全决策显式化并使其可学习，来对齐智能体以实现安全的多步工具使用。MOSAIC将推理结构化为“规划—检查—行动或拒绝”的循环，将显式安全推理和拒绝作为一等动作。为了在没有轨迹级安全标签的情况下进行训练，我们采用强化学习，其奖励来自成对比较（原文摘要在此处截断）。

    arXiv:2603.03205v3 Announce Type: replace  Abstract: Agentic language models operate in a fundamentally different safety regime than chat models: they must plan, call tools, and execute long-horizon tasks where a single misstep, such as accessing files or entering credentials, can cause irreversible harm. Existing alignment methods, largely optimized for conversational systems, break down in these settings, supervising the end response rather than the intermediate actions where harm is enacted, failing under adversarial tool feedback, and suffering from distributional shifts under the agentic scaffolding. We introduce MOSAIC, a post-training framework that aligns agents for safe multi-step tool use by making safety decisions explicit and learnable. MOSAIC structures inference as a plan, check, then act or refuse loop, with explicit safety reasoning and refusal as first-class actions. To train without trajectory-level safety labels, we use reinforcement learning with rewards from pairwi
    
[^318]: EstLLM：通过持续预训练与后训练增强多语言大模型中的爱沙尼亚语能力

    EstLLM: Enhancing Estonian Capabilities in Multilingual LLMs via Continued Pretraining and Post-Training

    [https://arxiv.org/abs/2603.02041](https://arxiv.org/abs/2603.02041)

    本文通过持续预训练与后训练方法，在保持英语和推理性能的同时，显著增强了多语言大模型（尤其是Llama模型）的爱沙尼亚语能力，并发现英语中心模型适应后提升幅度更大。

    

    摘要：大型语言模型（LLM）主要基于英语中心的数据进行训练，导致其在较小语言上的表现不均衡。我们研究了持续预训练（CPT）是否能在保持英语和一般推理性能的同时，提升多语言LLM中的爱沙尼亚语能力。以Llama 3.1 8B和Apertus 8B作为基础模型，我们应用了富含爱沙尼亚语的多语言回放持续预训练，随后进行以英语为主的监督微调、偏好优化和聊天向量合并。在爱沙尼亚语基准测试、针对性成对人工评估以及爱沙尼亚语聊天机器人竞技场式设置上的评估显示，爱沙尼亚语的语言能力、推理、翻译和指令遵循均有持续改进。尽管Apertus在适应前表现出更强的爱沙尼亚语能力，但更偏向英语的Llama模型在适应后取得了显著更大的提升。虽然一些英语能力相对有所回退，

    arXiv:2603.02041v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are predominantly trained on English-centric data, resulting in uneven performance for smaller languages. We study whether continued pretraining (CPT) can improve Estonian capabilities in multilingual LLMs while preserving English and general reasoning performance. Using Llama 3.1 8B and Apertus 8B as base models, we apply CPT with Estonian-enriched multilingual replay, followed by mostly English supervised fine-tuning, preference optimization, and chat vector merging. Evaluation on Estonian benchmarks, targeted pairwise human evaluation, and an Estonian Chatbot Arena-style setup shows consistent improvements in Estonian language competence, reasoning, translation, and instruction-following. Although Apertus exhibits stronger Estonian capabilities before adaptation, the more English-centric Llama model achieves substantially larger gains after adaptation. While some English capabilities regress rela
    
[^319]: 基于自洽性采样与共形校准的黑盒AI智能体可靠性认证

    Black-Box Reliability Certification for AI Agents via Self-Consistency Sampling and Conformal Calibration

    [https://arxiv.org/abs/2602.21368](https://arxiv.org/abs/2602.21368)

    该论文提出一种仅需API访问权限的黑盒AI智能体可靠性认证方法，通过对同一查询进行K次自洽性采样并对答案频率排名应用分割共形校准，在有限样本和无分布假设条件下提供统计保证，并以单一数字量化系统-任务对的可靠性水平。

    

    给定一个黑盒AI系统和一项任务，实践者能在多大程度上信任其给出的答案？我们用“可靠性水平”来回答这个问题：即每个系统-任务对对应的一个单一数字，且该方法只需要API访问权限。每个查询会被回答K次，不同的答案按出现频率排序，通过带标注的校准集来确定可接受答案在排序中的下限位置。对该排名进行分割共形校准（split-conformal calibration）可以为任何系统提供有限样本、无分布假设的保证：以至少1-α的概率，预测集包含一个可接受的答案，或标记出答案可能不在采样得到的候选答案之内。当阈值超过1时，每个全体一致的条目都会被标记，因此此时该保证对单个条目而言较弱。可靠性水平是对“最高频答案单独即可被接受”这一事件发生频率的共形估计。在来自三个模型系列的五个基准测试和五个模型上，该指标范围从66.5%（G...

    arXiv:2602.21368v2 Announce Type: replace-cross  Abstract: Given a black-box AI system and a task, how far can a practitioner trust its answers? We answer with a reliability level: a single number per system-task pair that needs only API access. Each query is answered K times, the distinct answers are ranked by frequency, and a labeled calibration set fixes how far down the ranking an acceptable answer lies. Split-conformal calibration of this rank gives a finite-sample, distribution-free guarantee that holds for any system: with probability at least 1 - alpha, the prediction set contains an acceptable answer or flags that the answer may lie outside the sampled candidates. When the threshold exceeds one, the flag is raised on every unanimous item, so the guarantee is then weak for individual items. The reliability level is the conformal estimate of how often the most frequent answer alone is acceptable. Across five benchmarks and five models from three families, it ranges from 66.5% (G
    
[^320]: MAGE：在块扩散大语言模型中，全[MASK]块早已知道该看向何处

    MAGE: All-[MASK] Block Already Knows Where to Look in Block Diffusion LLM

    [https://arxiv.org/abs/2602.14209](https://arxiv.org/abs/2602.14209)

    MAGE利用块扩散训练目标使跨去噪步骤的块平均查询对齐这一特性，通过在第一步进行一次精确注意力计算并将其top-k KV索引集合复用于后续所有步骤，实现无需训练的稀疏注意力，有效缓解块扩散大语言模型长上下文推理中KV缓存导致的内存访问瓶颈。

    

    块扩散大语言模型是并行语言生成的一种新兴范式，但其KV缓存使得内存访问成为长上下文推理中的主要瓶颈。稀疏注意力（即每个查询仅关注一个小的KV子集）能够在几乎不损失精度的情况下降低这种延迟。然而在块扩散中，每个块的B个token必须共享同一个KV子集，我们证明这种逐块共享约束会使现有稀疏KV估计器的召回率下降多达25%。为应对这一挑战，我们利用了块扩散训练目标所涌现出的一个特性：该目标使跨去噪步骤的块平均查询保持对齐，因此第一步的全[MASK]块已经能够揭示整个轨迹所需的逐块KV子集。我们在MAGE（[MASK]引导的稀疏注意力）中利用了这一特性，这是一种无需训练的方法：在第一步执行一次精确注意力计算，并将其top-k索引集合复用于所有剩余步骤……

    arXiv:2602.14209v3 Announce Type: replace-cross  Abstract: Block diffusion LLMs are an emerging paradigm for parallel language generation, but their KV caching makes memory access the dominant bottleneck in long-context inference. Sparse attention, which attends only to a small KV subset per query, can reduce this latency with minimal accuracy loss. In block diffusion, however, the B tokens of each block must share a single KV subset, and we show this per-block constraint degrades existing sparse KV estimators by up to 25% in recall. We address this challenge by exploiting a property that emerges from the block-diffusion training objective: it aligns the block-average query across denoising steps, so the All-[MASK] block at the first step already reveals the per-block KV subset for the entire trajectory. We exploit this in MAGE ([MASK]-Guided Sparse Attention), a training-free method that runs one exact attention pass at the first step and reuses its top-k index sets for all remaining 
    
[^321]: 多字段工具检索

    Multi-Field Tool Retrieval

    [https://arxiv.org/abs/2602.05366](https://arxiv.org/abs/2602.05366)

    该论文识别出现有工具检索范式的三大根本挑战——工具文档不完整、查询与文档的语义粒度错配以及工具效用的多维度特性，并提出多字段工具检索方法以应对这些问题。

    

    将外部工具集成到大语言模型（LLM）中，使其能够与真实世界环境交互并解决复杂任务。随着可用工具规模的不断增长，有效的工具检索对于缓解LLM上下文窗口的限制并确保计算效率至关重要。现有方法通常将工具检索视为传统的临时检索任务，将用户查询与完整的原始工具文档进行匹配。在本文中，我们识别出限制该范式有效性的三个根本挑战：(i) 工具文档的不完整性和结构不一致性；(ii) 用户查询与技术性工具文档之间存在显著的语义和粒度不匹配；以及最重要的，(iii) 工具效用的多方面特性，其涉及功能、输入约束和输出格式等不同维度，且这些维度在格式和重要性上各不相同。

    arXiv:2602.05366v2 Announce Type: replace-cross  Abstract: Integrating external tools enables Large Language Models (LLMs) to interact with real-world environments and solve complex tasks. Given the growing scale of available tools, effective tool retrieval is essential to mitigate constraints of LLMs' context windows and ensure computational efficiency. Existing approaches typically treat tool retrieval as a traditional ad-hoc retrieval task, matching user queries against the entire raw tool documentation. In this paper, we identify three fundamental challenges that limit the effectiveness of this paradigm: (i) the incompleteness and structural inconsistency of tool documentation; (ii) the significant semantic and granular mismatch between user queries and technical tool documents; and, most importantly, (iii) the multi-aspect nature of tool utility, that involves distinct dimensions, such as functionality, input constraints, and output formats, varying in format and importance. To ad
    
[^322]: RexBERT：面向电商产品理解与相关性排序的领域适配编码器

    RexBERT: Domain Adapted Encoders for Product Understanding and Relevance Ranking in E-commerce

    [https://arxiv.org/abs/2602.04605](https://arxiv.org/abs/2602.04605)

    RexBERT是一系列面向电商场景的领域适配编码器模型，通过在3500亿token的电商语料库Ecom-niverse上进行领域退火训练并提出Guided MLM掩码策略，显著提升了产品理解与查询-产品相关性排序能力。

    

    电子商务检索与推荐需要能够保留产品特定区别的编码器，包括替代品与互补品之分、属性等价性、品牌/品类约束，以及查询-产品意图。在广泛网络文本上训练的通用编码器往往无法充分表达这些细粒度的兼容性与规格信号。我们提出了RexBERT，这是一系列参数规模从17M到400M的编码器模型，专为电商产品理解而设计。RexBERT以公开的Ettin长上下文编码器为起点，在一个包含3500亿token的电商领域语言语料库Ecom-niverse上进行领域退火训练，同时保留了8192 token的上下文窗口。我们进一步提出了Guided MLM，这是一种在不改变掩码语言建模目标的前提下，优先选择显著产品片段的掩码策略。我们在电商领域语言建模、ESCI分级查询-产品相似度、WANDS相关性排序等任务上对RexBERT进行了评估。

    arXiv:2602.04605v2 Announce Type: replace-cross  Abstract: E-commerce retrieval and recommendation re- quire encoders that preserve product specific distinctions, including substitutes versus com- plements, attribute equivalence, brand/category constraints, and query product intent. General purpose encoders trained on broad web text often underrepresent these fine grained compatibility and specification signals. We intro- duce RexBERT, a family of encoder models with 17M to 400M parameters for e-commerce product understanding. Starting from the public Ettin long context encoder, RexBERT is domain annealed on Ecom-niverse, a 350B token e-commerce domain language corpus, while retaining an 8,192-token context window. We further introduce Guided MLM, a masking strategy that preferentially selects salient product spans without changing the masked language modeling objective. We evaluate RexBERT on e-commerce domain language modeling, ESCI graded query product similarity, WANDS relevance ra
    
[^323]: 面向自动形式化的多维度无参考迭代优化方法

    Multi-Dimensional Reference-Free Refinement for Autoformalization

    [https://arxiv.org/abs/2601.23166](https://arxiv.org/abs/2601.23166)

    提出一种在推理时进行的多维度无参考迭代优化方法，通过融合定理证明器与大语言模型评判器的互补反馈，联合优化全定理自动形式化的硬性与软性质量维度，并具备单调改进的接受策略与理论保证。

    

    arXiv:2601.23166v3 公告类型： replace 摘要：尽管陈述自动形式化已取得快速发展，但全定理自动形式化在很大程度上仍未被充分探索。现有的陈述自动形式化迭代优化方法通常只改进形式化质量中的孤立方面，例如语法正确性，却难以联合优化质量的多个维度，而这正是全定理自动形式化的关键需求。我们提出了一种在推理时面向全定理自动形式化的无参考迭代优化流程，该流程利用定理证明器和基于大语言模型的评判器提供的互补反馈，无需访问已有的形式化结果或人工干预。我们的方法在一个掩码复合目标上进行优化，该目标涵盖一个硬性维度——由定理证明器判定的形式有效性，以及一组软性维度。我们提出了一种能够单调提升估计复合目标的接受策略，并建立了条件性的理论保证……

    arXiv:2601.23166v3 Announce Type: replace  Abstract: While statement autoformalization has advanced rapidly, full-theorem autoformalization remains largely unexplored. Existing iterative refinement methods for statement autoformalization typically improve isolated aspects of formalization quality, such as syntactic correctness, but struggle to jointly optimize multiple dimensions of quality, a key requirement for full-theorem autoformalization. We introduce a reference-free iterative refinement process for full-theorem autoformalization at inference time that leverages complementary feedback from theorem provers and LLM-based judges, without access to existing formalizations or human intervention. Our approach optimizes a masked composite objective over a hard dimension, formal validity as determined by a theorem prover, and a set of soft dimensions. We introduce an acceptance policy that monotonically improves the estimated composite objective and establish conditional theoretical gua
    
[^324]: Zonkey：一种具有可微分分词与概率注意力的分层扩散语言模型

    Zonkey: A Hierarchical Diffusion Language Model with Differentiable Tokenization and Probabilistic Attention

    [https://arxiv.org/abs/2601.21768](https://arxiv.org/abs/2601.21768)

    Zonkey 提出了一种将可微分分词器内置于网络的分层非自回归扩散语言模型，通过概率注意力建模无硬边界、可重叠的文本单元，实现从字符到词乃至更长单元的并行层级化生成。

    

    大多数语言模型通过在训练前就固定好的分词器来读取文本。近期的模型虽然能学习文本分割方式，但它们是自回归的，仍然逐字符地生成文本。Zonkey 是一个分层、非自回归的语言模型，从字符开始训练，分词器内置于网络之中。每一层将其 token 分组为单元，并将每个单元压缩为一个向量，即其编码。一个编码可以在一个并行步骤中展开回整个单元，而这些编码又成为下一层的 token：字符变成类似词的单元，再变成更长的单元。Zonkey 建立在一个不同寻常的文本模型之上：一个单元没有硬性的结尾。它是一个无限的 token 序列，每个 token 都配有一个表示“它仍属于该单元”的概率，即其存在性。边界只是对边界之后的内容进行折扣，而不做任何截断，因此单元可以重叠，且无需结束符。三个想法使该模型可训练。第一，概率注意力：存在性进入注意力……

    arXiv:2601.21768v2 Announce Type: replace  Abstract: Most language models read text through a tokenizer that is fixed before training. Recent models learn the segmentation, but they are autoregressive and still write character by character. Zonkey is a hierarchical, non-autoregressive language model trained from characters, with the tokenizer inside the network. Each level groups its tokens into units and compresses each into one vector, its code. A code unfolds back into its whole unit in one parallel step, and codes are the tokens of the next level: characters become word-like units, then longer ones. Zonkey rests on an unusual model of text: a unit has no hard end. It is an infinite sequence of tokens, each paired with the probability that it still belongs to the unit, its existence. A boundary discounts what comes after it and cuts nothing off, so units overlap and need no end token. Three ideas make this model trainable. First, Probabilistic Attention: existence enters attention a
    
[^325]: PingPong：一个用于多轮语码转换对话的自然基准

    PingPong: A Natural Benchmark for Multi-Turn Code-Switching Dialogues

    [https://arxiv.org/abs/2601.17277](https://arxiv.org/abs/2601.17277)

    本文提出PINGPONG基准，利用人工撰写的涵盖五种语言组合的自然多方语码转换多轮对话数据（比机器生成数据更自然、结构更多样），并定义了问答、对话摘要和主题分类三个下游任务来评估大语言模型。

    

    语码转换是世界上大多数多语言使用者中普遍存在的现象，然而很少有基准能够准确反映其在日常交流中的复杂性。我们提出了PINGPONG，这是一个涵盖五种语言组合变体（其中部分为三语混合）的自然多方语码转换对话基准。我们的数据集由2至4名参与者之间的人工撰写对话组成，涵盖真实的多线程结构，其中回复经常引用对话中较早的内容。我们证明，与机器生成的替代数据相比，我们的数据更加自然且结构更加多样，在消息长度、说话者主导地位和回复距离方面提供了更大的变化。基于这些对话，我们定义了三个下游任务：问答、对话摘要和主题分类。对多个最先进的语言模型在PINGPONG上的评估显示，性能表...

    arXiv:2601.17277v2 Announce Type: replace  Abstract: Code-switching is a widespread practice among the world's multilingual majority, yet few benchmarks accurately reflect its complexity in everyday communication. We present PINGPONG, a benchmark for natural multi-party code-switching dialogues covering five language-combination variations, some of which are trilingual. Our dataset consists of human-authored conversations among 2 to 4 participants covering authentic, multi-threaded structures where replies frequently reference much earlier points in the dialogue. We demonstrate that our data is significantly more natural and structurally diverse than machine-generated alternatives, offering greater variation in message length, speaker dominance, and reply distance. Based on these dialogues, we define three downstream tasks: Question Answering, Dialogue Summarization, and Topic Classification. Evaluations of several state-of-the-art language models on PINGPONG reveal that performance re
    
[^326]: MHA2MLA-VLM：让DeepSeek的经济型多头潜在注意力（MLA）赋能各类视觉-语言模型

    MHA2MLA-VLM: Enabling DeepSeek's Economical Multi-Head Latent Attention across Vision-Language Models

    [https://arxiv.org/abs/2601.11464](https://arxiv.org/abs/2601.11464)

    该论文提出参数高效且多模态感知的MHA2MLA-VLM框架，通过模态自适应部分RoPE策略与模态解耦低秩近似两项技术，将现成的视觉-语言模型低成本地转换为MLA架构，从而压缩KV缓存并加速推理。

    

    随着视觉-语言模型（VLM）应对日益复杂的多模态任务，键值缓存（KV cache）的快速增长在推理过程中造成了显著的内存与计算瓶颈。尽管多头潜在注意力提供了一种压缩KV缓存并加速推理的有效手段，但如何在不进行昂贵预训练的情况下，将现有VLM适配到MLA架构，在很大程度上仍未被探索。在本工作中，我们提出了MHA2MLA-VLM，一个参数高效且多模态感知的框架，用于将现成的VLM转换为MLA架构。我们的方法包含两项核心技术：（1）模态自适应的部分RoPE策略，通过选择性地屏蔽非必要维度，同时支持传统与多模态设置；（2）模态解耦的低秩近似方法，对视觉与文本KV空间进行独立压缩。此外，我们引入参数高效微调，以最小化适配开销。

    arXiv:2601.11464v2 Announce Type: replace-cross  Abstract: As vision-language models (VLMs) tackle increasingly complex and multimodal tasks, the rapid growth of Key-Value (KV) cache imposes significant memory and computational bottlenecks during inference. While Multi-Head Latent Attention (MLA) offers an effective means to compress the KV cache and accelerate inference, adapting existing VLMs to the MLA architecture without costly pretraining remains largely unexplored. In this work, we present MHA2MLA-VLM, a parameter-efficient and multimodal-aware framework for converting off-the-shelf VLMs to MLA. Our approach features two core techniques: (1) a modality-adaptive partial-RoPE strategy that supports both traditional and multimodal settings by selectively masking nonessential dimensions, and (2) a modality-decoupled low-rank approximation method that independently compresses the visual and textual KV spaces. Furthermore, we introduce parameter-efficient fine-tuning to minimize adapt
    
[^327]: Monkey Jump：面向高效多任务学习的 MoE 风格参数高效微调方法

    Monkey Jump : MoE-Style PEFT for Efficient Multi-Task Learning

    [https://arxiv.org/abs/2601.06356](https://arxiv.org/abs/2601.06356)

    提出 Monkey Jump 方法，无需增加任何可训练的专家或路由器参数，将 Transformer 块中已有的 PEFT 适配器视为隐式专家，并通过无梯度、无学习参数的 k-means 聚类实现 MoE 式的逐 token 路由，从而以极低开销实现高效的多任务学习。

    

    参数高效微调的混合专家变体能够实现逐 token 的特化，但它们会引入额外的可训练路由器和专家参数，增加内存与训练开销，这违背了参数高效微调的核心目标。我们提出 Monkey Jump，它在不为专家和路由器添加任何额外可训练参数的情况下，将 MoE 风格的特化能力引入 PEFT。Monkey Jump 不引入新的 PEFT 适配器作为专家，而是将每个 Transformer 块中已存在的 PEFT 适配器（例如 query、key、value、up 和 down 投影）视为隐式专家，并在这些专家之间对 token 进行路由。路由通过基于指数移动平均（EMA）更新中心的 k-means 聚类实现，不需要梯度，也没有可学习的参数。我们给出了一个理想化的分析，说明为什么逐 token 路由能够保留被统一应用方式所抵消的适配器容量。在涵盖 14 个文本、14 个图像等多任务实验中……

    arXiv:2601.06356v2 Announce Type: replace-cross  Abstract: Mixture-of-experts variants of parameter-efficient fine-tuning enable per-token specialization, but they introduce additional trainable routers and expert parameters, increasing memory and training costs. This undermines the core goal of parameter-efficient fine-tuning. We propose Monkey Jump, which brings MoE-style specialization to PEFT without adding extra trainable parameters for experts and routers. Instead of introducing new PEFT adapters as experts, Monkey Jump treats the PEFT adapters already present in each Transformer block (e.g., query, key, value, up, and down projections) as implicit experts and routes tokens among them. Routing is performed via k-means clustering with EMA-updated centers, with no gradients and no learned parameters. We give an idealized analysis motivating why token-wise routing can preserve adapter capacity that uniform application cancels. In multi-task experiments spanning 14 text, 14 image, an
    
[^328]: 面向鲁棒因果效应估计的文本合理化方法

    Text Rationalization for Robust Causal Effect Estimation

    [https://arxiv.org/abs/2512.05373](https://arxiv.org/abs/2512.05373)

    提出混杂感知的标记合理化框架CATR，利用残差独立性诊断学习稀疏的文本调整表示，缓解高维文本特征导致的正性假设违反问题，实现更鲁棒的因果效应估计。

    

    arXiv:2512.05373v2 公告类型：replace-cross 摘要：自然语言处理领域的最新进展使得文本数据在因果推断中的应用日益增多，尤其是在处理效应估计中用于混杂变量调整。尽管高维文本能够编码丰富的上下文信息，但它也给因果识别与估计带来了独特的挑战。特别是正性假设——要求在各混杂变量取值范围内存在充分的治疗分配重叠——当海量文本被表示到特征空间中时，在观测层面往往会被违反。冗余或虚假的文本特征会膨胀维度，导致极端的倾向得分、不稳定的权重以及效应估计中 inflated 的方差。我们提出了混杂感知的标记合理化框架来解决这些挑战，该框架利用残差独立性诊断学习文本的稀疏调整表示，以促使混杂相关信息得到保留……

    arXiv:2512.05373v2 Announce Type: replace-cross  Abstract: Recent advances in natural language processing have enabled the increasing use of text data in causal inference, particularly for confounding adjustment in treatment effect estimation. Although high-dimensional text can encode rich contextual information, it also poses unique challenges for causal identification and estimation. In particular, the positivity assumption, which requires sufficient treatment overlap across confounder values, is often violated at the observational level, when massive text is represented in feature spaces. Redundant or spurious textual features inflate dimensionality, producing extreme propensity scores, unstable weights, and inflated variance in effect estimates. We address these challenges with Confounding-Aware Token Rationalization (CATR), a framework that learns a sparse adjustment representation of the text using a residual-independence diagnostic to encourage the preservation of confounding in
    
[^329]: 注入谬误：破坏大语言模型事实召回的对抗性中间人攻击

    Injecting Falsehoods: Adversarial Man-in-the-Middle Attacks Undermining Factual Recall in LLMs

    [https://arxiv.org/abs/2511.05919](https://arxiv.org/abs/2511.05919)

    本文提出事实性中间人攻击框架 Xmera，通过提示注入破坏大语言模型事实问答的正确性（最高成功率约85.3%），并利用响应不确定性训练随机森林分类器实现简单有效的防御。

    

    大语言模型如今已成为信息检索的重要组成部分。因此，其作为问答聊天机器人的角色引发了重大担忧，因为它们已被证明容易受到对抗性中间人攻击的威胁。本文通过我们提出的事实性中间人攻击框架 Xmera，对提示注入下大语言模型的事实记忆进行了基础攻击评估。通过在三种闭卷、基于事实的问答设置中扰动“受害”大语言模型的输入，我们破坏了其回答的正确性，并评估了其生成过程中的不确定性。我们展示了简单的基于指令的攻击如何实现最高的攻击成功率（高达约85.3%），同时在回答错误的问题上表现出高度的不确定性。为了提供针对 Xmera 的简单防御机制，我们在响应不确定性水平上训练随机森林分类器，以区分未受攻击的查询和被特定 Xmera 攻击攻击的查询。

    arXiv:2511.05919v4 Announce Type: replace-cross  Abstract: LLMs are now an integral part of information retrieval. As such, their role as question-answering chatbots raises significant concerns due to their demonstrated vulnerability to adversarial man-in-the-middle (MitM) attacks. Here, we propose our fundamental attack evaluation on LLM factual memory under prompt injection via Xmera, our factual MitM framework. By perturbing the input to "victim" LLMs across three closed-book, fact-based QA settings, we undermine the correctness of their responses and assess the uncertainty in their generation process. We show how trivial instruction-based attacks achieve the highest success rate (up to ~85.3%) while simultaneously exhibiting high uncertainty in incorrectly answered questions. To provide a simple defense mechanism against Xmera, we train Random Forest classifiers on the response uncertainty levels to distinguish between unattacked queries and queries attacked by a specific Xmera att
    
[^330]: ADMIT：针对基于RAG的事实核查系统的少样本知识投毒攻击

    ADMIT: Few-Shot Knowledge Poisoning Attacks on RAG-Based Fact-Checking

    [https://arxiv.org/abs/2510.13842](https://arxiv.org/abs/2510.13842)

    该论文提出了一种名为ADMIT的黑盒少样本知识投毒攻击方法，仅需向RAG知识库注入少量误导性文本段落，就能在存在可信证据的情况下误导事实核查系统做出并论证错误的判定。

    

    知识投毒通过向检索增强生成（RAG）系统的知识库中注入误导性内容来操纵其输出。以往的研究通常假设被投毒的文本段落会填满整个检索上下文。然而，在现实世界的事实核查中，可信证据同样会被检索到，且以错误信息为主的知识来源会被视为不可靠。因此，我们提出了ADMIT（ADversarial Multi-Injection Technique，对抗性多重注入技术），这是一种针对基于RAG的事实核查的黑盒攻击，它仅向知识库中注入少量文本段落，我们将这种设置称为少样本知识投毒。我们发现，ADMIT生成的错误信息能够误导事实核查系统做出并论证错误的判定，即使在存在可信证据的情况下也是如此。此外，这种错误信息在风格上也与攻击者所能观察到的证据相似。在四个事实核查基准上进行的大量实验表明，ADMIT是有效的。

    arXiv:2510.13842v3 Announce Type: replace-cross  Abstract: Knowledge poisoning injects misleading content into the knowledge base of a Retrieval-Augmented Generation (RAG) system to manipulate its outputs. Prior work often assumes that poisoned passages fill the entire retrieved context. In real-world fact-checking, however, credible evidence is also retrieved, and knowledge sources dominated by misinformation would be considered unreliable. Therefore, we propose ADMIT (ADversarial Multi-Injection Technique), a black-box attack on RAG-based fact-checking that injects only a few passages into the knowledge base, a setting we call few-shot knowledge poisoning. We find that ADMIT-generated misinformation can mislead fact-checkers into producing and justifying incorrect verdicts, even in the presence of credible evidence. Such misinformation is also stylistically similar to the evidence observed by the attacker. Extensive experiments on four fact-checking benchmarks show that ADMIT is effe
    
[^331]: LLM-REVal：我们现在能信任LLM审稿人吗？

    LLM-REVal: Can We Trust LLM Reviewers Yet?

    [https://arxiv.org/abs/2510.12367](https://arxiv.org/abs/2510.12367)

    本研究通过构建研究与评审双智能体的模拟实验并结合人工标注，发现LLM审稿人对LLM撰写的论文存在偏袒且其评审与人类判断显著不一致，表明当前尚不能信任LLM审稿人。

    

    大型语言模型（LLM）的快速发展推动了其在学术工作流程中的整合，这可能重塑研究的开展与评审方式。尽管先前的研究强调了LLM在支持科研和同行评审方面的潜力，但其在学术工作流程中的双重角色以及研究与评审之间的相互作用所带来的风险仍未得到充分探索。在本研究中，我们通过模拟实验考察了在研究生成与同行评审中联合使用LLM可能如何影响学术公平性，重点关注将LLM用作审稿人的风险。我们的模拟包含一个负责生成和修改论文的研究智能体，以及一个负责评估投稿的评审智能体。基于模拟结果，我们开展了人工标注，并发现基于LLM的评审与人类判断之间存在显著的不一致：（1）LLM审稿人会给LLM撰写的论文打出更为有利的分数……

    arXiv:2510.12367v2 Announce Type: replace-cross  Abstract: The rapid advancement of large language models (LLMs) has encouraged their integration into academic workflows, potentially reshaping how research is conducted and reviewed. While previous studies highlight the potential of LLMs in supporting research and peer review, their dual roles in academic workflows and the interaction between research and review introduce risks that remain underexplored. In this study, we examine how the joint use of LLMs in research generation and peer review may affect scholarly fairness, focusing on the risks of using LLMs as reviewers through simulation. Our simulation incorporates a research agent that generates and revises papers, alongside a review agent that evaluates the submissions. Based on the simulation results, we conduct human annotations and identify notable misalignment between LLM-based reviews and human judgments: (1) LLM reviewers assign more favorable scores to LLM-authored papers t
    
[^332]: SliceFine：预训练网络的通用制胜切片假说

    SliceFine: The Universal Winning-Slice Hypothesis for Pretrained Networks

    [https://arxiv.org/abs/2510.08513](https://arxiv.org/abs/2510.08513)

    本文提出并证明了“通用制胜切片假说”，即由于频谱平衡与高任务能量两种现象，预训练网络中随机选取的权重切片足以完成下游微调，并据此提出不引入任何新参数的参数高效微调方法SliceFine，其性能可媲美现有最先进的PEFT方法。

    

    本文提出了一个理论框架，解释为什么在预训练模型中微调较小的、随机选取的子网络（切片）就足以完成下游任务适配。我们证明，预训练网络展现出一种通用的制胜切片特性，该特性源于两种现象：(1) 频谱平衡——不同权重矩阵切片的特征谱高度相似；(2) 高任务能量——骨干网络的表征保留了丰富的与任务相关的特征。由此引出通用制胜切片假说，为大规模模型中的参数高效微调（PEFT）提供了理论基础。受此启发，我们提出SliceFine，一种利用这种内在冗余性的PEFT方法，它仅更新原始权重中被选定的切片，与基于适配器的方法不同，不引入任何新参数。实验表明，SliceFine在各项任务上的性能与最先进的PEFT方法相当。

    arXiv:2510.08513v3 Announce Type: replace-cross  Abstract: This paper presents a theoretical framework explaining why fine tuning small, randomly selected subnetworks (slices) within pre trained models can be sufficient for downstream adaptation. We prove that pretrained networks exhibit a universal winning slice property arising from two phenomena: (1) spectral balance the eigenspectra of different weight matrix slices are remarkably similar; and (2) high task energy their backbone representations retain rich, task relevant features. This leads to the Universal Winning Slice Hypothesis, which provides a theoretical foundation for parameter efficient fine tuning (PEFT) in large scale models. Inspired by this, we propose SliceFine, a PEFT method that exploits this inherent redundancy by updating only selected slices of the original weights introducing zero new parameters, unlike adapter-based approaches. Empirically, SliceFine matches the performance of state of the art PEFT methods acr
    
[^333]: 基于“偏好之上的偏好”的自适应间隔RLHF

    Adaptive Margin RLHF via Preference over Preferences

    [https://arxiv.org/abs/2509.22851](https://arxiv.org/abs/2509.22851)

    本文提出利用“偏好之上的偏好”标注来判断两个偏好中哪个更强，据此为每个数据点推断自适应间隔，从而改进RLHF中奖励模型的学习，摆脱对含噪声偏好评分的依赖。

    

    基于间隔（margin）的优化是提升分类任务泛化能力与鲁棒性的基础。在基于人类反馈的强化学习（RLHF）中从偏好数据学习奖励模型的场景下，现有方法通常依赖无间隔、固定间隔，或将间隔设为偏好评分的简单函数。然而，这类做法往往无法反映不同偏好之间强度的差异，或者依赖于从偏好评分中推导出的含噪声的间隔信息。此外，许多采用自适应间隔的现有方法都假设能够获得准确的偏好评分，而人类往往难以可靠地提供这些评分。我们提出利用“偏好之上的偏好”标注（即标注出两个偏好中哪一个反映了更强的区分度），从而在逐数据点的层面上推断自适应间隔。这类偏好之上的偏好标注具有通用性，并且可以……

    arXiv:2509.22851v5 Announce Type: replace-cross  Abstract: Margin-based optimization is fundamental to improving generalization and robustness in classification tasks. In the context of reward model learning from preferences within Reinforcement Learning from Human Feedback (RLHF), existing methods typically rely on no margins, fixed margins, or margins that are simplistic functions of preference ratings. However, such formulations often fail to account for the varying strengths of different preferences or they rely on noisy margin information derived from preference ratings. Furthermore, many existing methods that use adaptive margins assume access to accurate preference scores, which can be difficult for humans to provide reliably. We propose leveraging preferences over preferences, that is, annotations indicating which of two preferences reflects a stronger distinction, to infer adaptive margins on a per-datapoint basis. Such preference-over-preference annotations are general and ca
    
[^334]: Open-sci-ref-0.02：用于可复现语言模型与数据集比较的开放参考基线

    Open-sci-ref-0.02: open reference baselines for reproducible language model and dataset comparison

    [https://arxiv.org/abs/2509.09009](https://arxiv.org/abs/2509.09009)

    该论文发布了 open-sci-ref 系列开放参考基线模型（四个规模、九个参考数据集、最高1T token 预算），并完整公开权重、检查点、日志与代码，通过统一的计算量坐标轴实现语言模型训练流程与数据集的可复现比较。

    

    语言建模领域的可靠进展取决于能否判断一个新数据集、新架构或新训练方案是否真正优于现有替代方案。为了促进可复现的学习流程比较，我们提出了 open-sci-ref，这是一系列稠密 Transformer 开放参考基线模型，在四个规模（0.13B–1.7B 参数）上、基于九个主要参考数据集进行训练，token 预算最高达 1T，且全部采用单一经过调优并完整记录的训练流程。为便于搭建共享的实验与测量基础设施，我们公开了模型权重、中间检查点、训练日志、代码以及下游评估结果。在比较不同训练流程时，我们将所消耗的总计算量纳入考量。将各训练流程放在统一的计算量坐标轴上，有助于识别在给定算力下表现较弱或较强的参考点，而无需为每一次比较都开展完整的缩放定律研究。我们发现 Nemotron

    arXiv:2509.09009v5 Announce Type: replace-cross  Abstract: Reliable progress in language modeling depends on knowing whether a new dataset, architecture, or training recipe is genuinely better than existing alternatives. To foster reproducible learning procedure comparison, we present open-sci-ref, a family of dense transformers trained as open reference baselines at four scales (0.13B-1.7B parameters) on nine main reference datasets, with token budgets up to 1T, using a single tuned and fully documented training procedure. To facilitate a shared experimentation and measurement infrastructure, we release model weights, intermediate checkpoints, training logs, code, and downstream evaluations. When comparing training procedures, we take into account total compute spent. Placing training procedures on a common compute axis helps identify reference points that are weak or strong for the compute they use, without requiring a full scaling law study for every comparison. We identify Nemotron
    
[^335]: 通过指令微调将性别包容性融入大型语言模型

    Integrating gender inclusivity into large language models via instruction tuning

    [https://arxiv.org/abs/2508.18466](https://arxiv.org/abs/2508.18466)

    本研究提出了由人工编写的性别包容指令集IPIS，并通过指令微调使大型语言模型在波兰语校对和波兰语-英语翻译任务中学会性别包容的语言行为，从而解决其默认的男性中心主义问题。

    

    想象这样一种语言：它具有阳性、阴性和中性三种语法性别，然而由于历史上和政治上根深蒂固的规范，阳性形式被确立为指代男性、女性乃至混合性别群体的默认形式。这正是当代波兰语以及其他一些斯拉夫语系和罗曼语系语言的现实。因此，在有偏见的语料库上训练的大型语言模型（LLM）倾向于复制男性中心的模式，生成性别失衡的输出，阻碍了性别包容语言的发展。在本研究中，我们通过使大型语言模型适应波兰语中的性别包容行为，来解决其中默认的男性中心主义问题。我们提出了包容性波兰语指令集，这是一个由人工编写的、用于波兰语校对和波兰语↔英语翻译的性别包容指令集合。基于语言学理论，我们设计了一个包含明确性别包容指南的系统提示词（摘要在此处截断）。

    arXiv:2508.18466v2 Announce Type: replace  Abstract: Imagine a language with masculine, feminine, and neuter grammatical genders, yet, historically and politically entrenched norms have established masculine forms as the default for referring not only to men but also to women and mixed-gender groups. This is the reality of contemporary Polish and several other Slavic and Romance languages. As a result, large language models (LLMs) trained on biased corpora tend to reproduce androcentric patterns, generating gender-imbalanced outputs and impeding efforts towards gender-inclusive language.   In this study, we address the problem of default androcentrism in LLMs by adapting them to gender-inclusive behaviour in Polish. We introduce the Inclusive Polish Instruction Set (IPIS), a collection of human-authored, gender-inclusive instructions for proofreading and Polish$\leftrightarrow$English translation. Grounded in linguistic theory, we design a system prompt with explicit guidelines for gen
    
[^336]: 大型语言模型在抽象推理过程中显示出与人类神经认知对齐的迹象

    Large Language Models Show Signs of Alignment with Human Neurocognition During Abstract Reasoning

    [https://arxiv.org/abs/2508.10057](https://arxiv.org/abs/2508.10057)

    该研究通过结合行为数据与脑电表征相似性分析，比较人类与8个开源大语言模型在抽象图形补全任务上的表现，发现最大型的模型不仅准确率接近人类，其内部表征还呈现出与人类抽象模式类型相一致的组织结构，表明大语言模型在抽象推理中可能具有与人类相似的神经认知特征。

    

    大型语言模型在各种任务中的表现正日益接近甚至超越人类，这引发了一个根本性问题：它们的成功是否反映了与人类相似的表征结构？为了探究这一问题，我们让25名人类被试和8个开源权重的语言模型完成一项抽象图形补全任务，将行为测量与模型激活以及通过脑电图（EEG）记录的人类注视相关电位（FRPs）的表征相似性分析相结合。测试中三个最大的模型接近了人类准确率（75.00%–81.75%，而人类平均为82.66%），但总体准确率和与人类特定模式难度特征的相似度产生了不同的模型排名。除这些行为差异之外，所有八个模型都形成了按抽象模式类型组织的表征。这种组织结构平均而言最为显著……

    arXiv:2508.10057v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly approaching or surpassing human performance across a diverse array of tasks, thus raising a fundamental question: do their successes reflect representational structures similar to those found in humans? To investigate this, we compared 25 human participants and eight open-weight LLMs on an abstract-pattern-completion task, combining behavioral measures with representational similarity analysis of model activations and human fixation-related potentials (FRPs) recorded using electroencephalography (EEG). The three largest tested models approached human accuracy (75.00-81.75% versus a human mean of 82.66%), but overall accuracy and similarity to the human pattern-specific difficulty profile yielded different model rankings. Beyond these behavioral differences, all eight models formed representations organized by abstract pattern types. This organization was most pronounced, on average,
    
[^337]: 基于专家偏好的相关工作自动生成评估

    Expert Preference-based Evaluation of Automated Related Work Generation

    [https://arxiv.org/abs/2508.07955](https://arxiv.org/abs/2508.07955)

    提出了GREP多轮评估框架，将经典的相关工作评估标准与专家特定偏好相结合，以更好地评估自动生成的相关工作部分的质量。

    

    专家领域的写作，例如科学写作，通常需要大量的领域知识。尽管大型语言模型（LLMs）在这项任务中展现出可观的潜力，但评估自动生成的科学写作的质量是一个至关重要的开放性问题，因为这需要掌握领域特定的标准以及辨别专家偏好的能力。传统的自动评估指标和“LLM作为评判者”的系统主要面向主流NLP任务设计，不足以把握专家偏好和领域特定的质量标准。为了填补这一空白并支持现实的人机协作写作，我们聚焦于相关工作生成——最具挑战性的科学任务之一——作为范例进行研究。我们提出了GREP，一个将经典的相关工作评估标准与专家特定偏好相结合的多轮评估框架。GREP将评估分解为更小的细粒度维度

    arXiv:2508.07955v4 Announce Type: replace  Abstract: Expert domain writing, such as scientific writing, typically demands extensive domain knowledge. Although large language models (LLMs) show promising potential in this task, evaluating the quality of automatically generated scientific writing is a crucial open issue, as it requires knowledge of domain-specific criteria and the ability to discern expert preferences. Conventional automatic evaluation metrics and LLM-as-a-judge systems, primarily designed for mainstream NLP tasks, are insufficient to grasp expert preferences and domain-specific quality standards. To address this gap and support realistic human-AI collaborative writing, we focus on related work generation, one of the most challenging scientific tasks, as an exemplar. We propose GREP, a multi-turn evaluation framework that integrates classical related work evaluation criteria with expert-specific preferences. GREP decomposes the evaluation into smaller fine-grained dimens
    
[^338]: 透视绿色：基于文本的绿色专利分类

    Seeing Through Green: Text-Based Classification of Green Patents

    [https://arxiv.org/abs/2507.02287](https://arxiv.org/abs/2507.02287)

    该论文利用自然语言处理技术从专利官方文件中识别绿色专利，发现经文本验证的绿色专利仅占传统分类方法认定数量的约18.6%，揭示了现有绿色专利分类方法存在大量误判。

    

    本文提出了一种自然语言处理（NLP）方法，利用官方支持文件对2010-2022年间授予的约3780万专利族进行绿色专利识别。我们首先在文献中先前被归类为绿色的约1240万件专利申请上训练一个简单的神经网络，该模型通过语义相关表达的向量表示来扩展环境技术的初始词典。我们发现，经文本验证的绿色专利约占传统方法归类为绿色的所有专利的18.6%。我们记录了各专利局和技术类别之间存在的显著异质性。我们根据黄金标准协议验证了该方法，该协议由五名独立标注者对专利文本进行标注，并将其与传统分类方法及零样本语言模型进行比较。十件中有七件专利被分类……（原文摘要在此处截断）

    arXiv:2507.02287v3 Announce Type: replace-cross  Abstract: This paper introduces a Natural Language Processing (NLP) approach to identify green patents from official supporting documents for the universe of about 37.8 million patent families granted in 2010-2022. We start by training a simple neural network on about 12.4 million patent applications previously classified as green in the literature. The model expands an initial dictionary of environmental technologies through vector representations of semantically related expressions. We find that text-verified green patents account for about 18.6\% of all patents classified as green by conventional methods. We document substantial heterogeneity across patent offices and technological classes. We validate our approach against a gold standard protocol, according to which patent texts were labeled by five independent annotators, and compare it with conventional classifications and with a zero-shot language model. Seven in ten patents class
    
[^339]: DeepQuestion：系统性生成真实世界挑战以评估大语言模型性能

    DeepQuestion: Systematic Generation of Real-World Challenges for Evaluating LLMs Performance

    [https://arxiv.org/abs/2505.24532](https://arxiv.org/abs/2505.24532)

    该论文提出DeepQuestion自动化框架，基于布鲁姆认知分类法将现有数据集任务系统地提升至更高认知复杂度，评估发现十种主流大语言模型在应对高认知层次的现实世界任务时准确率最高下降70%。

    

    尽管大语言模型在标准基准测试中已达到接近人类的性能水平，但其能力往往难以泛化到复杂的现实世界问题中。为了弥合这一差距，我们提出了DeepQuestion——一个可扩展的自动化框架，该框架基于明确的认知层次结构，通过受控的任务转换，系统地提升现有数据集的认知复杂度。基于布鲁姆认知分类法，DeepQuestion生成：（1）基于情景的问题，用于测试模型在嘈杂、真实的情境中应用知识的能力；（2）基于指令的提示，要求模型根据给定的解题路径创建新问题，以评估其综合与评价能力。我们对十种领先的开源和专有模型（涵盖通用型和推理型大语言模型）进行了广泛评估，结果显示出显著的性能下降：随着任务在认知层次上的不断提升，模型准确率最高下降了70%。

    arXiv:2505.24532v3 Announce Type: replace  Abstract: While Large Language Models (LLMs) achieve near-human performance on standard benchmarks, their capabilities often fail to generalize to complex, real-world problems. To bridge this gap, we introduce DeepQuestion, a scalable, automated framework that systematically elevates the cognitive complexity of existing datasets through controlled task transformations grounded in explicit cognitive hierarchies. Based on Bloom's taxonomy, DeepQuestion generates (1) scenario-based problems to test the application of knowledge in noisy, realistic contexts, and (2) instruction-based prompts that require models to create new questions from a given solution path, assessing synthesis and evaluation skills. Our extensive evaluation across ten leading open-source and proprietary models, covering both general-purpose and reasoning LLMs, reveals a stark performance decline, with accuracy dropping by up to 70%, as tasks ascend the cognitive hierarchy acro
    
[^340]: 长短思维链混合监督微调激发大语言模型的高效推理

    Long-Short Chain-of-Thought Mixture Supervised Fine-Tuning Eliciting Efficient Reasoning in Large Language Models

    [https://arxiv.org/abs/2505.03469](https://arxiv.org/abs/2505.03469)

    该论文提出长短思维链混合监督微调方法（LS-Mixture SFT），通过将长推理链数据与其保持结构的短版本混合训练，在各项基准测试平均准确率提升2.3%的同时将响应长度减少约47.61%，有效缓解了大语言模型的“过度思考”问题。

    

    大语言模型的最新进展表明，使用从大型推理模型（如DeepSeek R1）蒸馏出的思维链（CoT）推理数据进行监督微调（SFT），可以有效地将推理能力迁移到非推理模型。然而，用这种方法微调的模型会继承教师模型的“过度思考”问题，在推理过程中产生冗长且冗余的推理链。为应对这一挑战，我们提出了长短思维链混合监督微调（LS-Mixture SFT），该方法将长CoT推理数据集与通过保持结构改写获得的短版本数据相结合。我们的实验表明，与直接SFT训练的模型相比，使用LS-Mixture SFT方法训练的模型在各种基准测试中平均准确率提升了2.3%，同时大幅减少了约47.61%的模型响应长度。

    arXiv:2505.03469v3 Announce Type: replace  Abstract: Recent advances in large language models have demonstrated that Supervised Fine-Tuning (SFT) with Chain-of-Thought (CoT) reasoning data distilled from large reasoning models (e.g., DeepSeek R1) can effectively transfer reasoning capabilities to non-reasoning models. However, models fine-tuned with this approach inherit the "overthinking" problem from teacher models, producing verbose and redundant reasoning chains during inference. To address this challenge, we propose Long-Short Chain-of-Thought Mixture Supervised Fine-Tuning (LS-Mixture SFT), which combines long CoT reasoning dataset with their short counterparts obtained through structure-preserved rewriting. Our experiments demonstrate that models trained using the LS-Mixture SFT method, compared to those trained with direct SFT, achieved an average accuracy improvement of 2.3% across various benchmarks while substantially reducing model response length by approximately 47.61%. T
    
[^341]: TALES：文本冒险学习环境套件

    TALES: Text Adventure Learning Environment Suite

    [https://arxiv.org/abs/2504.14128](https://arxiv.org/abs/2504.14128)

    TALES是一个以原始规范形式呈现、包含合成与人工编写游戏的文本冒险游戏套件，通过避免特权信息泄露和任务脚手架修改，在纯自然语言交互环境中更准确地评估LLM的基础智能体能力。

    

    虽然大型语言模型（LLM）越来越多地被部署为智能体来完成复杂的现实世界任务，但评估其基础智能体能力仍然具有挑战性。许多现有的LLM智能体基准测试要求模型通过结构化接口进行操作，而这些接口与自然语言之间存在一层隔阂，使得难以区分接口解析的失败与智能体能力本身的真正局限。由于文本冒险游戏完全依赖基于自然语言的交互，它们成为评估这些能力的理想沙盒环境。然而，当前流行基准测试中的实现方式会因特权信息的泄露或对任务本身的脚手架式修改而掩盖真实的性能表现。为了解决这一问题，我们提出了TALES，这是一个多样化的合成与人工编写的文本冒险游戏集合，以其原始规范形式呈现，旨在评估模型的基础智能体能力。

    arXiv:2504.14128v5 Announce Type: replace  Abstract: While Large Language Models (LLMs) are increasingly deployed as agents to complete complex real-world tasks, assessing their baseline agentic capabilities remains challenging. Many existing benchmarks for LLM agents require the model to operate through structured interfaces that sit one layer removed from natural language, making it difficult to distinguish failures of interface interpretation from genuine limitations in agentic capability. Because they rely entirely on grounded, natural-language interaction, text-adventure games serve as a prime sandbox for evaluating these capabilities. However, current implementations in popular benchmarks obscure performance through the leakage of privileged information or through scaffolding modifications to the tasks themselves. To solve this, we introduce TALES, a diverse collection of synthetic and human-written text-adventure games, presented in their canonical forms, designed to evaluate ba
    
[^342]: 推理的测试时扩展综述

    A Survey of Test Time Scaling for Reasoning

    [https://arxiv.org/abs/2504.13828](https://arxiv.org/abs/2504.13828)

    本文系统综述了并行采样、树搜索、多轮纠正和长思维链等主流测试时扩展方法，分析其构建原理与性能扩展规律，并探讨其在数学、代码、多模态推理、智能体和安全等下游领域的应用与未来挑战。

    

    在推理阶段扩展计算已成为扩展训练时计算的有力补充，并推动了大语言模型推理能力的诸多最新进展。本文对当前流行的测试时扩展方法进行了全面综述，包括并行采样、树搜索、多轮纠正和长思维链。对于每种方法，我们考察了其构建方式、性能如何随计算量增加而扩展，以及如何使这种扩展更加高效。随后，我们从多个维度对这些方法进行比较，并讨论如何有效地组合它们以提升性能。最后，我们讨论了测试时扩展如何重塑从数学、代码到多模态推理、智能体和安全等广泛的下游领域，并概述了各领域中的开放挑战与未来方向。

    arXiv:2504.13828v4 Announce Type: replace-cross  Abstract: Scaling computation at inference time has emerged as a powerful complement to scaling training-time compute, and it drives much of the recent progress in the reasoning abilities of large language models. In this paper, we provide a comprehensive survey of currently popular test-time scaling methods, including parallel sampling, tree search, multi-turn correction, and long chain-of-thought. For each, we examine how it is constructed, how its performance scales with added computation, and how this scaling can be made more efficient. We then compare these methods across multiple dimensions and discuss how they can be effectively combined for enhanced performance. Finally, we discuss how test-time scaling reshapes a broad range of downstream domains, from mathematics and code to multimodal reasoning, agents, and safety, and outline the open challenges and future directions in each.
    
[^343]: CS-Dialogue：一个用于语音识别的104小时自发中英文语码转换对话数据集

    CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition

    [https://arxiv.org/abs/2502.18913](https://arxiv.org/abs/2502.18913)

    本文提出CS-Dialogue数据集，包含来自200名说话人的104小时自发中英文语码转换全长对话录音及完整转录文本，填补了真实对话场景下语音识别研究资源的空白。

    

    语码转换（CS）是指在同一段对话中交替使用两种或多种语言的现象，这对自动语音识别（ASR）系统构成了重大挑战。现有的中英文语码转换数据集通常在规模和自发性方面存在局限，且缺乏带有转录文本的全长对话录音，这阻碍了面向真实对话场景的鲁棒ASR模型的开发。本文介绍了CS-Dialogue，这是一个新颖的大规模中英文语码转换语音数据集，包含来自200名说话人的104小时自发对话。与以往的数据集不同，CS-Dialogue提供了带有完整转录文本的全长对话录音，捕捉了连续语音中自然的语码转换模式。我们描述了数据收集和标注过程，展示了数据集的详细统计信息，并使用最先进的模型建立了基准ASR性能。

    arXiv:2502.18913v3 Announce Type: replace  Abstract: Code-switching (CS), the alternation between two or more languages within a single conversation, presents significant challenges for automatic speech recognition (ASR) systems. Existing Mandarin-English code-switching datasets often suffer from limitations in size, spontaneity, and the lack of full-length dialogue recordings with transcriptions, hindering the development of robust ASR models for real-world conversational scenarios. This paper introduces CS-Dialogue, a novel large-scale Mandarin-English code-switching speech dataset comprising 104 hours of spontaneous conversations from 200 speakers. Unlike previous datasets, CS-Dialogue provides full-length dialogue recordings with complete transcriptions, capturing naturalistic code-switching patterns in continuous speech. We describe the data collection and annotation processes, present detailed statistics of the dataset, and establish benchmark ASR performance using state-of-the-a
    
[^344]: AMELI:细粒度属性增强多模态实体链接

    AMELI: Enhancing Multimodal Entity Linking with Fine-Grained Attributes. (arXiv:2305.14725v1 [cs.CL])

    [http://arxiv.org/abs/2305.14725](http://arxiv.org/abs/2305.14725)

    提出了一种属性感知的多模态实体链接方法，并构建了一个大型数据集AMELI，实验证明了将属性信息纳入实体链接过程的重要性。

    

    我们提出了一种属性感知的多模态实体链接方法，其中输入是一个由文本和图像描述的提及，目标是从一个多模态知识库中预测相应的目标实体，其中每个实体都是用文本描述、视觉图像和一组属性值描述的。为了支持这项研究，我们构建了一个大型数据集AMELI，其中包含18,472个评论和35,598个产品。我们在AMELI上进行了实验，使用当前最先进的多模态实体链接方法和我们增强的属性感知模型来建立基准性能，并展示了将属性信息纳入实体链接过程中的重要性。据我们所知，我们是第一个为属性感知多模态实体链接任务建立基准数据集和解决方案的团队。数据集和代码将公开提供。

    We propose attribute-aware multimodal entity linking, where the input is a mention described with a text and image, and the goal is to predict the corresponding target entity from a multimodal knowledge base (KB) where each entity is also described with a text description, a visual image and a set of attributes and values. To support this research, we construct AMELI, a large-scale dataset consisting of 18,472 reviews and 35,598 products. To establish baseline performance on AMELI, we experiment with the current state-of-the-art multimodal entity linking approaches and our enhanced attribute-aware model and demonstrate the importance of incorporating the attribute information into the entity linking process. To be best of our knowledge, we are the first to build benchmark dataset and solutions for the attribute-aware multimodal entity linking task. Datasets and codes will be made publicly available.
    

