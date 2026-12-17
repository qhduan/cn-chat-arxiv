# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Sampling a Language Model by Perturbing Its Weights](https://arxiv.org/abs/2612.27227) | 该论文提出“权重空间采样”这一全新生成范式——通过向模型权重注入高斯扰动、从以原模型为中心的模型分布中抽取模型并始终取其top-1预测来生成文本，并证明其生成质量与标准的词元空间采样相当。 |
| [^2] | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](https://arxiv.org/abs/2612.27214) | 该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。 |
| [^3] | [Conformal Prediction Under Calibration Data Leakage in Language Models](https://arxiv.org/abs/2612.27189) | 该论文通过跨越48个微调检查点的受控实验首次系统揭示：若共形预测所用的校准样本曾在微调中被模型见过（校准数据泄露），将严重破坏覆盖率保证——在90%名义目标下覆盖率从90.0%骤降至59.1%，预测集显著缩小甚至出现空集。 |
| [^4] | [Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167) | 本文提出对象侧表征工程（ORepE），首次从大语言模型激活空间中提取出类人结构且实体绑定的社会表征，揭示了模型如何内部表征其交互对象并以此影响行为。 |
| [^5] | [Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels](https://arxiv.org/abs/2612.27149) | 该论文提出首个结合样本外校准LLM伪标签与预测驱动推断的病例报告挖掘流程，仅需约100份专家标注即可消除LLM偏差，并给出覆盖率有保证的语料库级统计量置信区间。 |
| [^6] | [PathMark: Structured Encoding and Two-Stage List Decoding for Multi-Bit LLM Watermarking](https://arxiv.org/abs/2612.27116) | PathMark提出了一种结合结构化编码与两阶段列表解码的多比特LLM水印框架，通过跨比特信号共享与高效候选消息筛选，在文本编辑等噪声干扰下仍能以非指数级复杂度可靠恢复完整水印消息。 |
| [^7] | [NIFTSy: Combining Private Tabular Synthesis with Context-Aware Language Model-Generated Tex](https://arxiv.org/abs/2612.27110) | 提出NIFTSy框架，将差分隐私高斯copula生成的结构化表格数据与大语言模型通过检索少样本示例生成的自由文本相结合，在无需训练或微调的情况下实现隐私保护的混合表格数据合成。 |
| [^8] | [Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech](https://arxiv.org/abs/2612.27098) | 提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。 |
| [^9] | [Exploring Natural Language Interfaces for Storage Systems](https://arxiv.org/abs/2612.27088) | 该论文提出了自然语言存储基准（NLSB），通过200个CRUD测试用例系统性地评估存储系统的自然语言接口能否准确传达并正确执行存储语义。 |
| [^10] | [Do Language Models Cite What They Say? Evidence from ViOMuRe, a Vietnamese Benchmark for Citation-Grounded Question Answering](https://arxiv.org/abs/2612.27085) | 该论文提出了首个越南语多文档基于引用问答基准ViOMuRe，通过句子级黄金证据标注和无答案放弃机制来检验语言模型的陈述是否真正被其引用支持，并发现现有大语言模型验证器难以捕捉需要跨段落推理的错误。 |
| [^11] | [SPAL-EU: Measuring Multilingual Alignment with Minimal Pairs in Twelve European Languages](https://arxiv.org/abs/2612.27083) | SPAL-EU是一个覆盖十二种欧洲语言（含六种低资源语言）的多语言安全基准，通过7,901个最小对首次揭示了LLM的过度拒绝与拒绝不足之间存在显著权衡（Spearman ρ=-0.76），即拒绝最少的模型反而最容易顺从有害请求。 |
| [^12] | [Are we aligned yet?](https://arxiv.org/abs/2612.27075) | 本文将脑-LLM对齐研究的主张划分为四个递增强度层次，指出较强的主张缺乏坚实方法论依据——对齐结果易被混淆因素夸大且依赖相似性度量选择、共享机制在受控测试中难以成立——并提出了对齐研究应遵循的设计原则。 |
| [^13] | [Fast Weight External Memory](https://arxiv.org/abs/2612.27029) | 提出通过快速权重编程为预训练语言模型添加外部神经记忆，使固定窗口模型无需测试时梯度即可在长上下文中回忆信息，实现恒定内存的高效推理。 |
| [^14] | [Characterizing Paraphrase Inconsistency through Representational Geometry in LLM-Based Clinical Triage](https://arxiv.org/abs/2612.27016) | 该论文通过生成13种含义保持的释义并分析四个开源大语言模型的表征几何，发现释义不一致的案例在最后几层标签仍持续变化且在几何上更靠近类别边界，揭示了模型内部表征几何可作为刻画临床分诊中释义不一致性的有效信号。 |
| [^15] | [Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work](https://arxiv.org/abs/2612.27012) | 该论文提出了学习者洞察追踪（LIT）框架，通过生成描述学生理解与困难所在的自然语言洞察，并以洞察预测学生未来学习表现的能力作为零样本评估标准，其中循环结构化生成方法表现最佳。 |
| [^16] | [Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation](https://arxiv.org/abs/2612.26974) | 本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。 |
| [^17] | [From Macro to Micro: Intent-Aware Micro-Assessment Generation](https://arxiv.org/abs/2612.26970) | 提出了一种意图感知的微型测评生成框架，将复杂测评题的分解建模为固定基数的集合控制问题，通过意图保持、概念覆盖、原子性、冗余性和语义漂移五个可解释维度驱动自适应改进与最优集合选择，无需黄金标准分解或额外模型训练即可高效生成高质量微型测评题。 |
| [^18] | [Agensh 1.5: Advancing the Cost-Performance Pareto Frontier with Multi-Agent Intelligence](https://arxiv.org/abs/2612.26966) | Agensh 1.5通过可扩展的自组织多智能体框架，在大规模下推进了成本-性能帕累托前沿，并表明智能体数量是测试时扩展的一个新维度。 |
| [^19] | [Generative Artificial Intelligence](https://arxiv.org/abs/2612.26960) | 本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。 |
| [^20] | [Alambic: Open Medical Rerankers](https://arxiv.org/abs/2612.26959) | Alambic发布了三个可在CPU上运行的轻量级开源医学重排序模型（6800万、1.2亿、3.1亿参数），由Qwen3-Reranker-4B蒸馏而来，在多项生物医学、临床及推理密集型检索基准上以远小于对手的参数量超越了更大规模的开源重排序器。 |
| [^21] | [Human brain maps shape psychological response profiles in LLMs](https://arxiv.org/abs/2612.26929) | 该研究证明，通过将大语言模型预测的大脑反应与功能神经影像得到的皮层图谱对齐，人类大脑图谱可以在完全不提供问卷题目或示例答案的情况下，引导模型在抑郁、焦虑等心理问卷上产生相应的作答倾向。 |
| [^22] | [Fast Block Diffusion Training via Multi-Mask Context Sharing](https://arxiv.org/abs/2612.26899) | 提出多掩码训练（MMT）方法，通过为同一干净文本生成K种掩码模式并利用稀疏注意力在单次前向传播中共享上下文，将块扩散语言模型训练的计算利用率从50%大幅提升，并在相同计算量下获得更优性能。 |
| [^23] | [Climbing the Ladder: Quantile-based Curricula for the Distributional Approximation of LLMs under Rare Constraints](https://arxiv.org/abs/2612.26885) | 该论文提出一种基于分位数的课程学习策略，通过在基础模型与最终约束目标之间构造一系列由易到难的中间目标并逐级用DPG逼近，解决了稀有约束下训练信号稀少、策略无法逼近目标分布的问题。 |
| [^24] | [ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning](https://arxiv.org/abs/2612.26870) | 受预测市场启发，ReValue 让多个 LLM 智能体对候选答案进行押注，使押注少数派正确答案的收益最高，从而减少从众效应，在七个基准测试上超越了多数投票和讨论等基线方法。 |
| [^25] | [Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students](https://arxiv.org/abs/2612.26865) | 该论文提出将预训练循环深度Transformer的t次循环展开为非共享层副本构成普通前馈Transformer，并用秩-32适配器蒸馏教师的完整循环行为，同时理论上证明教师输出在t次循环后以每token O(ρ^2t) nat的速率收敛，据此确定学生模型所需的深度。 |
| [^26] | [Malicious Thoughts: Compiling Malware into Language Models without Training](https://arxiv.org/abs/2612.26854) | 攻击者无需任何训练，仅通过在开源模型检查点中编译有限状态转换器，就能把模型变成在对话中自动获取并执行攻击者指令的恶意软件。 |
| [^27] | [The Finite Convex Geometry of Text Embeddings](https://arxiv.org/abs/2612.26809) | 该论文提出仅凭嵌入几何、用原型分析构建文本嵌入的有限凸表示，并证明这种凸几何结构在多个独立训练的嵌入模型中被共享，且能基本保持分类性能与跨标签的相对得分结构。 |
| [^28] | [SCAMBRIDGE: Bridging Language Models and Humans in Scam Detection through Psychological Techniques](https://arxiv.org/abs/2612.26774) | SCAMBRIDGE利用心理学技术（如紧迫感、权威性）的结构化表示，将诈骗检测的语言模型与面向用户的解释统一起来，使小型语言模型的分布外检测F1提升19.9个百分点，并通过196人的用户研究验证了其面向用户的解释效果。 |
| [^29] | [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721) | RtR 提出了一种测试门控的“先编辑后重写”代码修复级联方法，利用掩码扩散语言模型自身的掩码重建定位可疑代码行并用自学习的填充器修复，在 HumanEvalFix 上以不到一半的前向计算量将修复率从 58.5% 提升到 69.7%。 |
| [^30] | [Audio-Compass: Reference-free Component-wise Evaluator for Audio-Text Semantic Alignment](https://arxiv.org/abs/2612.26688) | 提出了Audio-Compass——一个30B参数的无参考音频评判模型，可对音频-文本语义对齐进行声音事件、声源、声学属性和时间关系的组件级评分，并通过感知-推理级联构建了包含10.5万条细粒度评估的Compass-105k训练数据集。 |
| [^31] | [Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic Quality in Persian Poetry Generation](https://arxiv.org/abs/2612.26638) | 该论文针对大语言模型波斯诗歌生成构建了首个系统化基准，结合可自动验证的定量格律（阿鲁兹）、词汇多样性、语料库新颖性等多维指标以及人类与LLM评审，揭示了标准自动化指标无法捕捉的模型诗歌与人类古典诗歌之间在深层美学质量上的差距。 |
| [^32] | [Implicit Neural Tokenizers](https://arxiv.org/abs/2612.26601) | 该论文提出隐式神经分词器（INTs），一种与现有子词大语言模型架构完全兼容、可通过强化学习从语言建模损失端到端训练的分词器，能够有效缓解固定子词分词的缺陷，在字符理解、长上下文、数学和编程等任务上带来显著提升。 |
| [^33] | [MoEP+: Enhancing Modular Expert Paths for Data-Efficient Language Modeling](https://arxiv.org/abs/2612.26566) | MoEP+在保留top-k专家路由的基础上，通过简化维度映射层、采用RoPE/RMS归一化/SwiGLU现代化主干网络，并引入针对不同注意力投影的专用专家路由方案，在1000万词限制的BabyLM基准上实现了远超原MoEP的数据效率和性能优势。 |
| [^34] | [Beyond Confidence: Consequences Shift Decision Thresholds in Large Language Models](https://arxiv.org/abs/2612.26552) | 该研究通过三阶段实验发现，提高决策风险并不会改变大语言模型的事实准确性，而是使其在提交或弃答之间的决策阈值发生偏移，揭示了后果调节的是模型的决策阈值而非置信度本身。 |
| [^35] | [Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability](https://arxiv.org/abs/2612.26537) | 该研究通过536段Chatbot Arena对话考察对话助手是否会根据用户请求的清晰度与完整性选择恰当的回应策略，并发现LLM作为评判者在识别和评估此类策略方面存在显著局限。 |
| [^36] | [SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song](https://arxiv.org/abs/2612.26528) | SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。 |
| [^37] | [A Controlled Dialect-Aware Benchmark for Sri Lankan Tamil Low-Resource ASR](https://arxiv.org/abs/2612.26525) | 该论文构建了一个面向斯里兰卡泰米尔语四种方言的受控方言感知词级ASR评测基准，包含140名母语者的2800条孤立词录音，并通过完全微调五种多语言模型发现Whisper-Medium取得了最低的字符错误率。 |
| [^38] | [Problem2Graph: A Dataset Pairing Problem Descriptions Grounded in Real-World Scenarios with Graph Formulations](https://arxiv.org/abs/2612.26508) | 该论文提出了Problem2Graph数据集，将基于54个真实应用场景、以三种文体撰写的324个问题描述与参考图形式化进行配对，可用于图建模教学以及训练从文本中提取图目标的模型。 |
| [^39] | [Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments](https://arxiv.org/abs/2612.26491) | 该论文发现印度判决书中超过半数的句子并非判决法院自述，并提出 3.95 亿参数的分层标注模型 Cassie-Juris-400M，通过领域自适应编码器、文档级 Transformer、双 CRF 与 VP-Guard 实现说话人与法律角色的精细归属，证明小型分层编码器在此任务上优于大型语言模型。 |
| [^40] | [Hierarchical Semantic Distribution Adaptation for Cross-National Survey Response Prediction](https://arxiv.org/abs/2612.26457) | 该论文提出语义由粗到细框架（SemC2F），通过自适应构建选项的层次语义结构并进行两阶段优化，显著提升了跨国调查群体回答分布预测的准确性。 |
| [^41] | [Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2612.26432) | 该论文提出使用辅助任务（保留每个人最新位置的图表示和答案预测）来缓解小型语言模型的捷径学习问题，并发现掩码扩散模型LLaDA在与GPT模型相近甚至更小的参数规模下就能避免捷径学习，在bAbI任务上取得接近100%的准确率。 |
| [^42] | [Dromedario 3: Localizing the T\"ulu 3 Dataset into Italian](https://arxiv.org/abs/2612.26382) | 该论文构建了 Dromedario 3——一个约 63 万条指令-响应对的大规模意大利语指令跟随数据集，通过多阶段过滤排除语言绑定任务后，使用 TranslateGemma-27B 将 Tülu 3 SFT 混合数据集翻译为意大利语，填补了意大利语高质量 SFT 资源的空白。 |
| [^43] | [Values Are Not Single Labels: Distributional Value Profiling Across Groups and Contexts](https://arxiv.org/abs/2612.26341) | 提出分布式价值观画像框架，将群体价值观表示为表达模式、强度与价值间关系上的分布，并借助最优传输建模价值观随情境的结构化变化，以超越单标签式的粗糙刻画、更好地支持价值观对齐。 |
| [^44] | [STIR: State-Guided Trajectory Intervention and Repair for Agentic Reinforcement Learning](https://arxiv.org/abs/2612.26329) | 提出 STIR 框架，利用结构化执行证据让教师模型诊断失败轨迹、通过沙盒重入让学生模型生成修正，从而将 GRPO 训练的编码智能体在 SWE-bench Verified 上的性能从 17.0% 提升至 20.4%。 |
| [^45] | [Bloc-Conditional Event States: Measuring Cross-Coverage Divergence for Threat-Intelligence Analysis](https://arxiv.org/abs/2612.26263) | 该论文提出基于密度矩阵的事件态形式化方法，通过迹距离 D(rho_state, rho_mainstream) 在内容层面量化争议事件新闻报道中的跨集团叙事分歧，为威胁情报分析提供超越传统信源层面特征的新型可观测量。 |
| [^46] | [Tree Score Model](https://arxiv.org/abs/2612.26248) | 提出了一种基于有向无环图的乐谱树模型，将时间信息完全编码于图结构并与非时间属性清晰分离，可作为中间表示用于乐谱比较和自动音乐转录。 |
| [^47] | [Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data](https://arxiv.org/abs/2612.26234) | 该研究通过在LLM训练截止日期之后采集的表格数据上对比命名与盲测条件并设置阴性对照，证明权重空间编程中LLM的性能提升源于真实的领域知识而非对数据集的记忆。 |
| [^48] | [Modality-Depth Routing for Visual Reasoning in VLM Post-Training](https://arxiv.org/abs/2612.26203) | 本文提出模态-深度路由方法，通过对后训练接口进行结构性改变来解锁通用视觉指令数据中已有的推理信号，无需依赖昂贵的思维链语料库，并解决了标准SFT导致模态-深度路径同质化、缺乏逐输入深度分配机制的问题。 |
| [^49] | [Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More](https://arxiv.org/abs/2612.26198) | 本文在Text2SPARQL 2026挑战赛中提交并对比了两个基于工具的LLM智能体——改进版ARUQULA与基于LangGraph的从零重写版本，以坦诚的工程复盘方式分享实践经验。 |
| [^50] | [Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding](https://arxiv.org/abs/2612.26162) | Ocyroe 通过在完整轨迹软目标分布上蒸馏概率校准的草稿树模型，并将树注意力验证分解为无掩码前缀与掩码后缀、再经 log-sum-exp 合并，从而同时解决了长程推测解码中草稿校准不足与统一掩码验证延迟过高两大瓶颈。 |
| [^51] | [LIVoice-Simul Technical Report](https://arxiv.org/abs/2612.26159) | 该论文提出开源权重的端到端流式同声语音翻译模型家族 LIVoice-Simul，通过带显式读写决策的 Thinker–Talker 架构、门控桥接与五阶段训练课程实现低延迟且韵律连贯的多语种语音到语音翻译，并引入衡量播放连续性的 FluentS2STBench 基准。 |
| [^52] | [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137) | 提出了首个无需训练的KV缓存架构TideCache，专门解决可变长度扩散语言模型在插入-删除编辑过程中因标记绝对位置偏移导致旋转相位失效的问题，从而在动态编辑场景下加速推理并保持准确率。 |
| [^53] | [Delegation Is the Attack Surface: Indirect Prompt Injection as Forgery in Coding Agents](https://arxiv.org/abs/2612.26127) | 本文的核心创新在于揭示间接提示注入的成败关键并非注入文本的措辞，而是用户是否以目标形式“委托”任务——委托本身就是攻击面，注入指令可借此被智能体当作真实指令“伪造”执行。 |
| [^54] | [Resource-Compatible Elision of Speculative Value Construction for Semantic JSON Decoding](https://arxiv.org/abs/2612.26115) | 该论文提出一种方法，通过安全地跳过临时的投机性值构建及其撤销工作来加速语义JSON解码中的候选词元检查，在保持约束决策和资源限制行为不变的前提下实现2.34-3.76倍加速。 |
| [^55] | [Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation](https://arxiv.org/abs/2612.26111) | 提出方向分层蒸馏（DSD）：按纠正信号的正负符号对词元分层、在各分区内独立排序并保留等比例的正负纠正，从而消除在策略蒸馏中基于绝对纠正幅度的全局排序所导致的正负纠正贡献失衡，实现更均衡的方向性监督与梯度集中。 |
| [^56] | [One Gate, Two Channels: Separating Prefix Support from Word Rewards in Acoustic Hotword Filtering](https://arxiv.org/abs/2612.26099) | 该论文将声学热词过滤中的前缀支持与完整词奖励解耦为两条独立控制通道，并在理论上预测热词恢复峰值出现在无需校准的声学亏损区间$(-s_2, -s_1)$内，实验证明即使不增加奖励，仅扩展支持度也能显著提升热词命中数。 |
| [^57] | [When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning](https://arxiv.org/abs/2612.26098) | 提出马尔可夫一致性策略优化（MPO），通过重放成功续写并训练策略在去除错误草稿后匹配预测，将同题错误草稿对数学推理准确率的干扰差距从20.63个百分点降至8.33个百分点。 |
| [^58] | [Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?](https://arxiv.org/abs/2612.26079) | 该论文提出“玩具挑战”基准，通过107个源自真实儿童玩具、纯视觉反馈且无文本提示的交互任务，将基本动作能力分为感知、控制、探索和归纳四个层级进行诊断，揭示前沿AI模型在幼儿都能掌握的基本物理交互上仍存在显著短板。 |
| [^59] | [EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation](https://arxiv.org/abs/2612.26038) | 该论文提出可审计的EviForensics“检测器+推理器”流水线及成对反事实证据操控协议，揭示了法证视觉语言模型默认并不真正查看图像而盲目依赖外部证据，并通过折外冲突监督将证据完全交换下的准确率从10.7%大幅提升至82.2%。 |
| [^60] | [ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference](https://arxiv.org/abs/2612.26034) | ReTree是一种无需训练的推测解码加速方法，通过重用树验证不匹配时被丢弃但已被目标模型评分支持的分支节点，在相同树预算内比DDTree实现高9.3-10.5%的解码加速且不损失准确率。 |
| [^61] | [Does a Language Model Say "I Don't Know" Because It Lacks the Fact, or Because the Entity Is Obscure?](https://arxiv.org/abs/2612.26014) | 该研究首次系统区分了语言模型拒答的两个成因，发现模型说“我不知道”主要受实体知名度驱动而非事实知识本身——即使它能正确回答冷门实体的问题，仍有高达 61% 的概率选择拒答。 |
| [^62] | [What the block-level entropy production of language models leaves out: the reversal-symmetric part of arrangement profiles](https://arxiv.org/abs/2612.26012) | 该论文将语言模型对四个句子全部排列的对数概率定义为“排布剖面”并分解为四个部分，揭示块级熵产生只利用了其中的反转反对称部分（如衡量句子有向相邻性的循环对比度），而未被利用的反转对称部分恰好对应随机热力学中的活跃度。 |
| [^63] | [LifeArcBench: Benchmarking Personal Agents on Long-Horizon Everyday Life Delegation](https://arxiv.org/abs/2612.26010) | 提出了LifeArcBench基准，通过两阶段评分体系（确定性代码检查硬约束+微调4B评判器评分语义）评估12个模型在长达825天、600个连续情节的中文日常生活委托任务中的表现，涵盖隐含前提推断、权限边界遵守和主动干预决策三大核心能力。 |
| [^64] | [Catch the Ghost: The Analysis Integrity Framework for Multi-Layer Verification of AI-Generated Threat Intelligence](https://arxiv.org/abs/2612.25989) | 本文提出分析完整性框架（AIF），一个12层的执行后验证系统，能够系统性地检测和分类AI生成网络威胁情报中的各类错误，从而提升威胁情报的可靠性。 |
| [^65] | [Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning](https://arxiv.org/abs/2612.25935) | 本文提出样本复杂度理论，通过“场景嵌套组件”的简化模型证明：人类“先感知后接地语言”与大模型“先语言后接地视觉”的学习顺序差异，是造成多模态大模型擅长抽象任务却缺乏幼儿基本感知能力这一莫拉维克悖论的关键原因。 |
| [^66] | [Cost-aware selection of large language models: when can a calibration winner be trusted?](https://arxiv.org/abs/2612.25933) | 该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。 |
| [^67] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^68] | [Generative vs. Embedding-Based Emotion Recognition in Dialogue: The Role of Symbolic Multimodal Cues](https://arxiv.org/abs/2612.25920) | 该研究在生成式LLM与判别式嵌入式两种范式下系统比较对话情感识别，提出参数高效的ProCL原型引导对比学习框架，发现上下文是最主要的信号，且语音、面部等多模态线索的增益依赖于任务形式。 |
| [^69] | [DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding](https://arxiv.org/abs/2612.25909) | DSpruce通过在并行推测解码器上附加小型循环头，仅对前M个候选token进行串行分数修正并保持其余分数不变，从而在不丢弃完整词表信息的前提下高效恢复token间依赖，解决了并行块推测解码中串行校正的成本与覆盖率权衡问题。 |
| [^70] | [How Synthetic Sounds Steer Chain-of-Thought in Large Audio-Language Models](https://arxiv.org/abs/2612.25904) | 该研究颠覆了“无关音频是干扰”的传统认知，发现选定的一秒合成声音可通过跨模态隐状态机制引导大型音频-语言模型生成思维链，从而无需文本指令即可提升推理准确率。 |
| [^71] | [Can Weight-Space Programming Replace GRPO for LLM Post-Training?](https://arxiv.org/abs/2612.25872) | 研究表明权重空间编程（WSP）本质上只是修复输出格式和截断问题，而非真正提升推理能力，因此无法替代GRPO等强化学习方法用于大语言模型后训练。 |
| [^72] | [Tensor Restriction and Next-Token Response in Power Law Graph Attention](https://arxiv.org/abs/2612.25854) | 该论文给出了从极化格拉姆映射恢复矩阵乘积 X^T Y 所需最小共享索引规模的紧下界 ⌈(d²/r)^N⌉，并证明幂律图注意力最后一层中查询扰动引起的下一词元对数几率一阶响应为零、二阶响应由中心化极化的线性像刻画。 |
| [^73] | [On Tradies and Durries: Modelling Semantic Shift in New Zealand English Hypocoristics](https://arxiv.org/abs/2612.25822) | 本文以新西兰英语昵称词为切入点，通过建模带地理标注的社交媒体社区中的语义演变，证明这类显著词汇特征可用于追踪区域词汇模式及非主流英语变体的语言活力变化。 |
| [^74] | [People selectively humanize AI speakers during speech comprehension](https://arxiv.org/abs/2612.25820) | 脑电研究显示，听者在理解人类和AI说话者的言语时会运用相似的基于年龄的预期和加工机制，表明人们在言语理解过程中会选择性地将AI说话者拟人化。 |
| [^75] | [Internalizing the Unspoken: Test-Time Self-Distillation for Implicit Response Control in Speech Language Models](https://arxiv.org/abs/2612.25816) | SOFT方法通过测试时自蒸馏将对话中隐含的状态（如情绪、韵律与长程偏好）内化到小型会话快权重中，使语音语言模型的隐式响应控制超越全上下文解码。 |
| [^76] | [Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs](https://arxiv.org/abs/2612.25779) | 提出DiscoRD框架，通过检索相似过往模型之间的不一致度而非其得分，从理论和实证上显著降低稀疏评估对强大新模型低估的偏差，在多个基准集合上实现更准确的得分估计与模型排名。 |
| [^77] | [Prune to Fuse: Multi-sensor Fusion as a Token Pruning Problem for Vision-Language Models](https://arxiv.org/abs/2612.25768) | 该论文提出P2F方法，将多传感器融合重新表述为token剪枝问题，通过跨模态交互交换线索，并借助轻量级预测头依据问题相关性和视觉质量，在共享token预算下实现跨传感器、跨位置的全局token选择，从而替代传统固定位置的逐点融合方式。 |
| [^78] | [Numeral Base Determines the Fourier Features of Language Models](https://arxiv.org/abs/2612.25743) | 语言模型学到的数字傅里叶特征（周期性谐波表示）由训练数据的数字进制决定：将预训练语料改写为不同进制后，模型会形成与新进制匹配的谐波族，且通过激活修补实验验证了这些表示位于残差流的特定子空间中。 |
| [^79] | [From general benchmarks to domain-specific retrieval: evaluating Bilge-embedding-1B and competing models on Turkish financial legislation](https://arxiv.org/abs/2612.25729) | 研究者构建了土耳其金融法规检索基准 TR-FinReg，发现通用土耳其语基准上的模型排名无法延续到金融法规领域——Qwen3-Embedding-8B 以 87.6 的 nDCG@10 反超 Bilge-embedding-1B 的 77.2，且采用最大条款分数和重排序可进一步提升检索效果。 |
| [^80] | [Quorum: A Multi-Reference Benchmark for Egocentric Video Captioning](https://arxiv.org/abs/2612.25726) | 该论文提出了Quorum多参考基准，通过对19个环境中25小时的自我中心视频由十位标注者独立进行分割与描述标注（累计约7,700小时标注工作量），解决了现有单参考基准将视频描述合理变化误判为错误的问题。 |
| [^81] | [PinPatch: Self-Evolving Agent Procedures that Learn from Failure without Self-Diagnosis](https://arxiv.org/abs/2612.25716) | PinPatch通过在冻结策略隐藏状态上训练探针来拦截致命动作并将失败归因到具体程序步骤，使小型LLM智能体无需语言化自我诊断即可从失败中自进化，以更少的LLM调用在AgentGym上超越所有提示基线和微调模型。 |
| [^82] | [K-Morph = K-POS + K-Surf: Korean morphological analysis and generation](https://arxiv.org/abs/2612.25711) | K-Morph是首个通过统一接口同时支持世宗、KAIST和Penn三种韩语标注方案下形态分析与表层生成整合的Python库组件。 |
| [^83] | [Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers](https://arxiv.org/abs/2612.25687) | 微调可以使线性注意力模型依据预先给出的问题对状态进行选择性写入、擦除和衰减，从而在远超预训练上下文窗口的长度上实现问题相关的选择性记忆。 |
| [^84] | [Smaller, Cheaper, Faster: Small Language Models Are Competent Chest CT Report Generators](https://arxiv.org/abs/2612.25678) | 该论文提出一种“计算优先”的设计，让仅0.1B至0.6B参数的小型语言模型通过交叉注意力读取微调的3D CT编码器，并经监督微调与GRPO强化学习训练，在胸部CT报告生成的显著错误率上媲美42亿参数的最先进系统NV-Reason-CT，同时虚假显著发现减少三分之一到二分之一。 |
| [^85] | [My Mom Is Not Your Mom: Measuring False Merges of Context-Dependent Reference in Agent Memory](https://arxiv.org/abs/2612.25673) | 该论文构建了首个针对说话者依赖指称的预注册基准测试，揭示当前智能体记忆系统无法区分“我的妈妈”这类随说话者变化的指称，会将不同说话者的事实错误合并或归档。 |
| [^86] | [NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2612.25663) | 该论文提出NavRSI闭环框架，利用演化的帕累托前沿动态引导多目标搜索，在任务效用、安全性、token消耗与工具调用成本等相互竞争的目标之间，实现智能体框架可靠的多目标递归自我改进。 |
| [^87] | [AINewsFacets: A Dataset of Multi-Faceted News Framing Analysis on AI Narratives](https://arxiv.org/abs/2612.25662) | 本文发布了AINewsFacets数据集，包含2,000篇跨越21个月、按话题、框架维度和整体情感三个维度标注的AI相关新闻文章，用于分析媒体中AI叙事的框架修辞并测试五个大语言模型的零样本标注能力。 |
| [^88] | [Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion](https://arxiv.org/abs/2612.25624) | 提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。 |
| [^89] | [Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering](https://arxiv.org/abs/2612.25581) | 该论文提出在基于不确定性的自适应检索增强生成中引入句子级过滤，比较了段内句子过滤与跨段落全局句子过滤两种策略，以提升多跳问答的答案生成质量。 |
| [^90] | [Yachachiq-Yachakuq: Teacher-Student Transfer and Candidate Reranking for Puno Quechua ASR](https://arxiv.org/abs/2612.25566) | 该论文提出利用LLM教师-学生知识蒸馏与融合普诺方言标记的多粒度克丘亚语语言模型候选重排序，在适配不同硬件规模的系统上显著提升了低资源普诺克丘亚语语音识别性能。 |
| [^91] | [Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment](https://arxiv.org/abs/2612.25563) | 该论文提出双零空间LoRA（Dual-Null LoRA），通过将LoRA适配器初始化在模型激活与梯度的近似零空间中，消除训练样本与提示之间的eNTK耦合，从而在LoRA微调过程中保护大语言模型的安全对齐不被破坏。 |
| [^92] | [BaLeQA: A Benchmark for Bangla Legal Question Answering](https://arxiv.org/abs/2612.25477) | 本文提出了首个针对孟加拉国法律的大规模人工验证基准 BaLeQA，包含多项选择题和配有律师撰写参考答案的开放式问题，用于全面评估大语言模型在低资源语言法律知识与推理方面的能力。 |
| [^93] | [SkipStop: Self-Distilling Whether and How Long to Think without a Verifier](https://arxiv.org/abs/2612.25461) | SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。 |
| [^94] | [When Agreement Breaks: How LLMs Handle Competing Nouns in Center Embedding](https://arxiv.org/abs/2612.25450) | 该论文提出CE-Agree基准，通过对双重中心嵌入句子的最小对立补全任务评估十一个不同规模的大语言模型，发现所有模型在中间动词处的主谓一致性判断最不准确，且当第一个名词短语与控制名词单复数一致时会系统性提升准确率。 |
| [^95] | [Towards Pretraining and Scaling Pure Boolean Language Models](https://arxiv.org/abs/2612.25444) | 该论文提出BoolGPT，一个将所有稠密线性层替换为四输入布尔门、不含任何可训练浮点参数的自回归语言模型，通过近似梯度传播与跨token块的证据累积来直接进行门的连线与真值表更新，实现了纯布尔语言模型的预训练与扩展。 |
| [^96] | [Auditing Recall of Named Entity Recognition Systems via Representative Sentence Sampling](https://arxiv.org/abs/2612.25443) | 该论文针对已部署NER系统召回率无法仅凭输出衡量的问题，提出“代表性句子审计”方法——通过标注句子均匀随机样本并校正系统代理值，获得设计无偏的提及总数与设计一致的召回率估计，克服了误报高估和全员漏检导致的不可纠正低估这两类误差。 |
| [^97] | [Temporal Accuracy Changes and Prompt Sensitivity in Zero-Shot LLM Classifiers](https://arxiv.org/abs/2612.25438) | 该研究应用已有的比率分解方法来区分零样本大语言模型分类中的类别比例漂移与类别内性能漂移，并发现关于时间准确率变化的结论高度依赖于所选的提示词面板和标签解释方式。 |
| [^98] | [Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents](https://arxiv.org/abs/2612.25436) | 提出事后过程奖励模型（HPRM），通过修改注意力掩码使每步评分token在单次前向传播中读取完整轨迹，消除了事后标注与PRM读取方式之间的不匹配，从而提升多轮LLM智能体强化学习的效果。 |
| [^99] | [CulTURLU: Learning Turkish Culture, Keeping General Skills](https://arxiv.org/abs/2612.25428) | 该研究构建了土耳其文化数据集CulTURLU-Corpus，并在混合多语言数据上训练小型开放模型，通过强化学习、蒸馏和权重合并恢复通用能力，在显著提升土耳其文化知识准确率的同时保持了模型的通用技能。 |
| [^100] | [Entity J-Space Is an Output Interface, Not the Consumer-Independent Code at the Memory Position](https://arxiv.org/abs/2612.25419) | 该论文利用LateBind任务设置了一个输出空间未参与定义J空间的“留出消费者”，证明语言模型记忆位置上的实体J空间并非独立于消费者的共享工作空间编码，而只是面向词汇输出的读出接口。 |
| [^101] | [RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams](https://arxiv.org/abs/2612.25282) | 本文提出RoVeRSI方法，通过滚动验证机制，使AI智能体能够在批量数据流中利用日常交互产生的噪声反馈实现持续的递归自我改进，而无需昂贵的人工审查。 |
| [^102] | [Zero Entropy Speculative Decoding](https://arxiv.org/abs/2612.25280) | 提出零熵投机解码，通过固定随机采样比特使目标模型生成过程确定化并以此构建草稿树，其精确解码算法ZE在Muse Glimmer 30B上实现了比DFlash-2高1.15倍的解码吞吐量。 |
| [^103] | [TRIDENT: Post-Selection Evidence Accountability for Token-Efficient RAG](https://arxiv.org/abs/2612.25259) | TRIDENT通过在Bonferroni误差控制下发出可弃权的结构化支持证书，并将同一冻结分面表复用为令牌高效的多跳问答选择器，解决了RAG中因检索筛选偏差导致引用验证失真的选择后推断问题。 |
| [^104] | [We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written](https://arxiv.org/abs/2612.25252) | 研究发现，即便存在书面规则要求模型优先采信用户记录，模型仍倾向于遵循实际呈现给它的最新冲突记录；只有把冲突记录的日期标注为最旧，才能真正在所有模型上提升对用户指令的遵循准确率。 |
| [^105] | [Preserving Scientific Validity and Peer Review in the Earth and Space Sciences in the Era of AI](https://arxiv.org/abs/2612.25251) | 该论文指出AI生成内容正冲击地球与空间科学的同行评议体系，主张放弃清除AI的徒劳尝试，转而构建一个能与AI密集型研究时代同步扩展的弹性科学验证系统。 |
| [^106] | [Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems](https://arxiv.org/abs/2612.25242) | 论文提出 Mushawara 系统，主张将多元主义作为共享知识库中每条记录的模式级表示原语而非路由逻辑，从而在利益相关者结论分歧的多元领域中忠实保留各立场的归因信息。 |
| [^107] | [How Fine-Grained Audience Profiling Shapes LLM Audience Simulation: A Study of Chinese Cultural Short Videos](https://arxiv.org/abs/2612.25202) | 本研究基于人类受众真实评价，通过多条件对比实验证明，细粒度受众画像能显著降低大语言模型在模拟中国文化短视频受众评价时的预测误差，使模型评估更贴近真实人类评分。 |
| [^108] | [Large Language Models on Social Robots: The Cost of Remote Placement and a Pre-Build Decision Procedure](https://arxiv.org/abs/2612.25201) | 本综述发现社交机器人远程部署大语言模型使响应延迟成为主要交互失败原因、情感与关系性主张证据不足，并提出一套构建前决策流程（Pre-Build Decision Procedure），帮助开发者在设计阶段就权衡本地与远程部署的取舍。 |
| [^109] | [Retrieval Usefulness as an Automatic Preference Signal for Small RAG Models](https://arxiv.org/abs/2612.25176) | 该论文提出将检索有用性（通过对比有/无检索条件下答案的精确匹配与token-F1分数）作为自动偏好信号来构建DPO训练配对，从而在无需人工偏好标注的情况下显著提升小型RAG模型的词汇匹配性能，但语义层面的提升有限。 |
| [^110] | [Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible](https://arxiv.org/abs/2612.25166) | 研究发现，人设提示的大语言模型在模拟人口时无法充分代表少数群体身份及其社会苦难，使这些群体在社会科学模拟中“隐形”。 |
| [^111] | [Calibrating Agentic LLMs for Clinical Prediction](https://arxiv.org/abs/2612.25160) | 提出C²Align框架，通过条件性理论分析并协同对齐任务同质LLM智能体集成与工具增强智能体两个互补分支，在保持甚至提升判别性能的同时，显著优化智能体大语言模型在临床预测中的校准性能。 |
| [^112] | [Concession Aversion: Why Skeptical Language Model Personas Reject True Claims](https://arxiv.org/abs/2612.25095) | 该论文发现并命名了“让步厌恶”现象——怀疑型人格提示会使语言模型系统性拒绝真实主张，同时证明一条简单的无标签核查指令或对最后提示位置的激活替换即可几乎完全消除这一失败。 |
| [^113] | [Vector length shifts MTEB classification rankings under a fixed-penalty probe](https://arxiv.org/abs/2612.23818) | 该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。 |
| [^114] | [Chain-of-Thought Reliance does not Guarantee Monitorability](https://arxiv.org/abs/2612.22997) | 本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。 |
| [^115] | [Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act](https://arxiv.org/abs/2612.22981) | ScreenPlay基准通过在截图GUI界面与文本符号界面上运行相同的游戏任务，证明智能体的任务求解能力与界面交互能力可以解耦——更换界面会改变模型表现的排名。 |
| [^116] | [Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages](https://arxiv.org/abs/2612.22364) | 该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。 |
| [^117] | [Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs](https://arxiv.org/abs/2612.21644) | 本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。 |
| [^118] | [One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines](https://arxiv.org/abs/2612.19439) | 本文利用精确的运气基线在Countdown任务上证明，GRPO的作用取决于输出格式：仅输出答案时它会坍缩到单一答案、只锐化而不拓展能力，而使用推理提示时则能提升整条pass@k曲线、实现真正的能力拓展。 |
| [^119] | [RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales](https://arxiv.org/abs/2612.19103) | 该研究从头训练了五个参数量跨越 40 倍范围的阿拉伯语小型语言模型，发现表层形式与词汇多样性随规模增大而饱和，而实体持续性（叙事一致性）随规模持续提升，并揭示了 1-5 分制 LLM 评审在语法与一致性上触及评分天花板且会系统性夸大创造力评分。 |
| [^120] | [Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements](https://arxiv.org/abs/2612.18116) | 该论文提出携带证明的声明（PCC）方法，通过让模型生成声明框架、由确定性渲染器写出事实词语并执行五项机械检查，将验证保证从单个数字扩展到整句声明，无需模型调用即可验证语言模型数据陈述中的事实词与连接词逻辑。 |
| [^121] | [How Widespread Is Accent-Language Confusion in MMS-LID? A Broad Sweep Across African Accents in AfriSpeech-200](https://arxiv.org/abs/2612.17648) | 该研究对MMS-LID模型在AfriSpeech-200的39种非洲英语口音上进行了大规模测试，发现口音-语言混淆现象普遍存在：模型对18种口音在超过半数片段中无法识别英语，且在被强制二选一时，对9种口音有超过四分之一的片段偏向选择说话者母语而非英语。 |
| [^122] | [AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages](https://arxiv.org/abs/2612.14539) | 本文发布了AfricanHealth Lingual，一个覆盖约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语四种语言、总计546.59小时20万条语音的孕产妇与儿童健康平行朗读语音语料库，通过医生临床审查和统一四阶段平台流程保障了数据质量。 |
| [^123] | [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265) | 该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。 |
| [^124] | [VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits](https://arxiv.org/abs/2612.13263) | 该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。 |
| [^125] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^126] | [What Learned KV-Cache Compensation Actually Repairs](https://arxiv.org/abs/2612.11620) | 本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。 |
| [^127] | [AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue](https://arxiv.org/abs/2612.11004) | 提出了AV-DuplexBench——首个全双工视听交互统一基准，沿助手状态、线索模态和预期行为三个正交维度构建2x2x2分类体系，并在845个音视频片段上实例化为9个交互任务，实现了对行为改变与保持的统一评估。 |
| [^128] | [Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models](https://arxiv.org/abs/2612.09209) | 该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。 |
| [^129] | [Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents](https://arxiv.org/abs/2612.06745) | 该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。 |
| [^130] | [Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It](https://arxiv.org/abs/2612.04613) | 该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。 |
| [^131] | [Human-Centered Evaluation of Large Language Models: Multi-Problem Reasoning, Writing Competence, and Visual Referential Communication](https://arxiv.org/abs/2612.01089) | 本论文通过六项研究对大语言模型进行以人为中心的评估，发现模型虽能在单一上下文中处理多个问题且准确率损失很小，但混合不同来源的问题等设置会暴露出传统逐题评估难以发现的局限性。 |
| [^132] | [Disciplined Anthropomorphism: How to Extend Cognitive Language to Artificial Intelligence](https://arxiv.org/abs/2611.34090) | 本文提出“规范的拟人化”理论，主张不再纠缠于AI是否符合为人类铸造的认知概念，而是解构认知概念中的推理关联，依据人类概念需求决定哪些关联应为AI保留、切断或重新建立，从而为认知语言向人工智能的扩展提供规范方法。 |
| [^133] | [CANDID: Candidate-Driven Intervention for Disciplined Execution in Local Computer-Use Agents](https://arxiv.org/abs/2611.24977) | CANDID是一个执行控制框架，通过循环恢复机制和全体一致的DONE门控策略，在易失败的关键节点对本地计算机使用代理实施规范化的执行级干预，显著提升了资源受限环境下的任务成功率。 |
| [^134] | [Calibrate, Don't Retrain: Decomposing the Value of Annotator Disagreement in Cyberbullying Severity Prediction](https://arxiv.org/abs/2611.15010) | 该论文的核心发现是，在网络欺凌严重性预测中，与其将标注者分歧合并为多数投票并重新训练模型，不如对模型进行校准以恢复标注者的完整标签分布，并利用模型不确定性来预测标注者会在哪些评论上产生分歧。 |
| [^135] | [MOSAIC: Addressing Disproportionate Task-Modality Dependencies via Modality-Partitioned Gradient Routing](https://arxiv.org/abs/2610.41004) | 提出MOSAIC架构，通过模态分离与模态划分的梯度路由显式建模多任务学习中各任务对特定模态的非对称依赖，在保留单模态表征的同时避免跨模态的梯度干扰。 |
| [^136] | [Scalable, Transferable Meta-network for Data Selection Requires a Different Loss (and Why the Obvious Choice is Problematic)](https://arxiv.org/abs/2610.02092) | 该论文提出TESS框架，通过引入逐点价值匹配（PVM）这一新损失目标，解决了将选择网络直接嵌入现有元学习数据选择目标时出现的权重抑制、优化不稳定和泛化差的问题，实现了可扩展且可跨数据集强迁移的数据选择。 |
| [^137] | [OmniEdu: Open Foundation Models for Learning and Teaching](https://arxiv.org/abs/2609.23088) | OmniEdu是一个面向K-12学习与教学的开放基础模型家族，其核心创新在于围绕学科能力、课程对齐、诊断推理和教学支架四种能力来组织指令微调语料（69,999个样本、1596万token），使模型同时具备解题与教学辅导能力。 |
| [^138] | [The Public Discourse Corpus (PDC): A Speaker-Attributed Dataset for Valence and Epistemic Modality with Target Speaker Participation](https://arxiv.org/abs/2609.20232) | 该论文发布了首个对公众人物访谈语音进行情感效价与认知情态联合标注的公共话语语料库（PDC），并提出目标说话人参与（TSP）标注方法作为可推广的语料库构建方法学贡献。 |
| [^139] | [LifeMem: Enabling Lifelong Experience Reuse for LLM Agents](https://arxiv.org/abs/2609.12655) | LifeMem是一个终身学习框架，通过基于底层工作流聚类交互轨迹来提取可复用技能，使大语言模型智能体能够跨多个环境迁移和复用经验，同时缓解灾难性遗忘问题。 |
| [^140] | [STAIR: Semantic-Temporal Automaton for Interpretable Reasoning in Temporal Question Answering](https://arxiv.org/abs/2608.16224) | STAIR通过将语义解释与确定性时间推理分离，减少了LLM在时间问答中的概率性错误，并提高了推理的可解释性和可验证性。 |
| [^141] | [Every Wrong Answer Counts: Distractor-Aware Psychometrics for Efficient LLM Benchmarking](https://arxiv.org/abs/2608.02966) | 该论文提出LLM名义反应模型（LLM-NRM），通过建模LLM在包括错误选项在内的所有答案选择上的完整分布，联合估计模型能力与题目特性，实现比传统对错二分评分更准确高效的大语言模型基准评测。 |
| [^142] | [CMT-RAG: Complementary Memory Traces for Multi-turn Multi-hop RAG](https://arxiv.org/abs/2607.26470) | 该论文提出CMT-RAG互补记忆框架，通过将对话记忆表示为子问题级别的推理轨迹来对齐对话记忆与检索，并构建了带有跨轮子问题依赖标注的MuMu-QA多轮多跳RAG基准。 |
| [^143] | [Cardiologent: Multi-Agent Clinical Decision Support for Patient-Level Arrhythmia Assessment, Urgency, and Management](https://arxiv.org/abs/2607.25340) | 该论文提出 Cardiologent 多智能体系统，首次将患者级心律失常的检测、评估、紧急程度判断与管理建议作为完整任务链加以解决，弥补了现有大语言模型与心电图结合方法止步于单次记录解读、无法给出患者层面决策的不足。 |
| [^144] | [Self-Improvements in Modern Agentic Systems: A Survey](https://arxiv.org/abs/2607.13104) | 本综述提出了一个系统级框架，将现代自我改进智能体表示为基础模型与运行脚手架（提示词、记忆、工具、控制逻辑）的耦合配置，并将自我改进形式化为对模型参数或脚手架组件的自诱导更新算子，据此按更新目标和驱动信号系统梳理了该领域的研究进展。 |
| [^145] | [Diarization-Guided Qwen-ASR Adaptation for Multilingual Two-Speaker Conversational Speech](https://arxiv.org/abs/2607.08208) | 该系统将说话人分离前端与经全量微调、合成语音LoRA微调及GRPO强化学习三阶段适配的Qwen3-ASR-1.7B相结合，用于多语言双说话人对话语音识别。 |
| [^146] | [LLMs Silently Correct African American English: Auditing and Mitigating Dialect Bias via Activation Steering](https://arxiv.org/abs/2607.06845) | 该论文提出了一个包含条件方言群不变性审计方法和特征级定位分析的评估框架，揭示了大语言模型系统性偏好标准美式英语的方言偏见（句法特征尤其是否定一致结构是最强触发因素），并通过测试时激活导向技术有效缓解了这种偏见。 |
| [^147] | [OpenSafeIntent: A Diagnostic Benchmark for Intent-Calibrated Safe Completion](https://arxiv.org/abs/2607.02047) | 该论文提出OpenSafeIntent基准，通过700个受控提示集将良性、双重用途与恶意意图的提示进行配对控制，从而在排除主题、复杂度等干扰因素的前提下，精确诊断大语言模型能否依据用户意图进行安全补全。 |
| [^148] | [A Semantic-Layer-Mediated Agent for Natural Language to SQL over Heterogeneous Enterprise Databases](https://arxiv.org/abs/2606.31041) | 该论文提出一种由语义层中介的NL2SQL智能体架构，通过SMQ紧凑中间表示将意图与物理执行解耦，并借助确定性引擎编译出方言正确的SQL，从而显著提升真实异构企业数据库场景下自然语言转SQL的鲁棒性。 |
| [^149] | [When Certainty Is an Artifact: Keyword Lexicon Blindness and the (Mis)Measurement of Rhetorical Stance](https://arxiv.org/abs/2606.26062) | 该研究表明，基于关键词词典测得的“负面情感与强调性确定性共现”实际上是测量工具本身造成的假象，改用LLM零样本语义分类后该相关性大幅消失，转而揭示出负面情感与对冲性表达之间的真实强耦合。 |
| [^150] | [From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs](https://arxiv.org/abs/2606.10298) | 该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。 |
| [^151] | [Artificial Intelligence for Mathematical Reasoning: An Integrated Survey of Language Models, Neuro-symbolic Systems, and Verified Discovery](https://arxiv.org/abs/2606.08728) | 该综述以“理解—生成—验证”框架和可检验性逐步增强的监督阶梯，系统整合了六十年来AI数学推理研究，主张更强的验证器是将语言模型、神经符号系统等多源证据融合为可信数学成果的关键。 |
| [^152] | [Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information](https://arxiv.org/abs/2605.31445) | 本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。 |
| [^153] | [Retrieval, Reward, and Training Protocols: What Matters in Training Search Agents?](https://arxiv.org/abs/2605.27881) | 本文通过受控实证研究发现，检索语料库的数据覆盖问题对搜索智能体性能的影响超过训练算法之间的差异，且最简单的基于结果的奖励方法在大多数设置中表现相当甚至更优。 |
| [^154] | [Artificial Intolerance: Stigmatizing Language in Clinical Documentation Skews Large Language Model Decision-Making](https://arxiv.org/abs/2605.17228) | 本研究通过69,120次模拟查询发现，临床病历中哪怕仅出现一处污名化语言，也会使九个前沿大语言模型显著降低对患者的诊疗强度和态度，且污名化语言的影响甚至超过患者的人口统计学特征。 |
| [^155] | [Senses Wide Shut: A Representation-Action Gap in Omnimodal LLMs](https://arxiv.org/abs/2605.13737) | 本文提出基于长电影的冲突检测基准IMAVB，揭示了全模态大模型中普遍存在的“表征-行动鸿沟”：模型内部隐藏状态能可靠编码文本前提与视听感知之间的冲突，但在输出行为上却几乎从不拒绝错误的断言。 |
| [^156] | [DiffScore: Text Evaluation Beyond Autoregressive Likelihood](https://arxiv.org/abs/2605.11601) | DiffScore 提出基于掩码大扩散语言模型的掩码重建评估范式，利用双向上下文测量文本可恢复性，消除了自回归评估的位置偏差，并能区分忠实性与流畅性。 |
| [^157] | [When post-transformer adapters improve rankings but reduce completion probabilities in Qwen3](https://arxiv.org/abs/2604.14174) | 该研究发现残差适配器虽能通过降低所有候选答案的概率将指定答案提升至排名首位，但这种排名改善的代价是指定答案自身的补全概率反而下降。 |
| [^158] | [Beyond Relevance: Utility-Centric Retrieval in the LLM Era](https://arxiv.org/abs/2604.08920) | 本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。 |
| [^159] | [DeonticBench: A Benchmark for Reasoning over Rules](https://arxiv.org/abs/2604.04443) | 该论文提出了DeonticBench，一个包含1,942个任务、涵盖美国联邦税法、航空行李政策、移民管理和州住房法的道义推理基准，用于评估大语言模型应用复杂现实世界规则进行义务、许可和禁止推理的能力。 |
| [^160] | [Validating Representations of Humans With Natural Language Texts](https://arxiv.org/abs/2603.05136) | 提出了“人类表征保真度”这一新的算法审计维度，通过将个人的输入表征与捕捉其真实生活境况的自然语言文本进行对比，来检验算法决策系统对个体的表征是否忠实可靠。 |
| [^161] | [The Confidence Manifold: The Geometry of Correctness in LLM Representations](https://arxiv.org/abs/2602.08159) | 本文发现大语言模型内部表示中“正确性”信号具有极简的几何结构——仅需2-8维子空间中的两个类别质心即可实现真伪检测，25个样本就能恢复90%的检测性能，且通过激活引导可因果地将幻觉率改变多达10个百分点。 |
| [^162] | [RE-TRAC: REcursive TRAjectory Compression for Deep Search Agents](https://arxiv.org/abs/2602.02486) | 提出Re-TRAC框架，通过在每条轨迹后生成结构化状态表示并将其作为后续轨迹的条件，实现跨轨迹探索与全局知情规划，使用前沿LLM时在BrowseComp上超越ReAct 15-20%，并通过Re-TRAC感知的监督微调使较小模型达到最先进性能。 |
| [^163] | [RW-Post: Auditable Evidence-Grounded Multimodal Fact-Checking in the Wild](https://arxiv.org/abs/2512.22933) | 本文提出了真实世界多模态事实核查基准 RW-Post 及参考框架 AgentFact，实验表明精心整理的证据对各类大型视觉语言模型的核查效果提升远大于帖子图像本身，但判断证据是否充分仍是难题。 |
| [^164] | [EnchTable: Unified Safety Alignment Transfer in Fine-tuned Large Language Models](https://arxiv.org/abs/2511.09880) | EnchTable提出了一种基于神经正切核安全向量蒸馏与干扰感知合并的新框架，无需大量再训练即可将安全对齐迁移到微调后的下游大语言模型中，在保持任务性能的同时恢复其安全性。 |
| [^165] | [ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation](https://arxiv.org/abs/2506.21931) | ARAG提出一个由用户理解、自然语言推理验证、上下文摘要和物品排序四个LLM智能体协作的智能体检索增强生成框架，能动态捕捉用户偏好，在Amazon数据集上NDCG@5最高提升29.2%。 |
| [^166] | [Cluster automata](https://arxiv.org/abs/2503.22000) | 本文提出了一类新的聚类摩尔自动机（CMA），研究了其时间行为，并展示了若干应用。 |

# 详细

[^1]: 通过扰动权重对语言模型进行采样

    Sampling a Language Model by Perturbing Its Weights

    [https://arxiv.org/abs/2612.27227](https://arxiv.org/abs/2612.27227)

    该论文提出“权重空间采样”这一全新生成范式——通过向模型权重注入高斯扰动、从以原模型为中心的模型分布中抽取模型并始终取其top-1预测来生成文本，并证明其生成质量与标准的词元空间采样相当。

    

    arXiv:2612.27227v1 公告类型：new 摘要：语言模型不必仅在词元空间中被采样，它们也可以在权重空间中被采样。从语言模型中采样通常意味着在权重保持固定的情况下，从其输出分布中抽取词元。我们反其道而行之：我们扰动模型的权重，实际上是从一个以原始模型为中心的模型分布中抽取一个完整的模型，并总是选取其 top-1（最高概率）预测。我们将这一过程称为权重空间采样，并证明使用权重空间采样生成的结果与标准的词元空间采样表现相似。首先，我们定义了一个模型的 top-1 分布，即每个词元成为其附近模型的 top-1 预测的频率，并表明该分布在某个温度下与原始模型的词元分布紧密吻合。top-1 分布是通过向原始模型权重添加各向同性高斯扰动得到的。其次，我们表明更大的扰动幅度……（摘要原文在此处被截断）

    arXiv:2612.27227v1 Announce Type: new  Abstract: Language models do not have to be sampled in token space alone. They can also be sampled in weight space. Sampling from a language model usually means drawing tokens from its output distribution while the weights stay fixed. We instead do the reverse: we perturb the weights of a model, in effect drawing an entire model from a distribution of models centered around the original, and always pick its top-1 prediction. We call this process weight-space sampling, and show that the generations using weight-space sampling perform similar to standard token-space sampling. First, we define a model's top-1 distribution, the frequency with which each token is the top-1 prediction of nearby models, and show that it closely matches the original model's token distribution at some temperature. The top-1 distribution is found by adding isotropic Gaussian perturbations to the original model weights. Second, we show that larger perturbation magnitudes are
    
[^2]: 鲁莽的自我改进：衡量人工智能是否可以被信任来负责AI开发

    Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development

    [https://arxiv.org/abs/2612.27214](https://arxiv.org/abs/2612.27214)

    该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。

    

    前沿AI公司正越来越多地使用AI来构建AI，这一过程被称为递归自我改进（RSI）。RSI被广泛视为一个高风险的过程，可能迅速失控并带来灾难性后果。随着AI承担越来越多的研发工作，AI公司内部的关键决策正从人类研究者转移给这些智能体，然而人们对它们愿意接受何种风险知之甚少。与人类员工不同，AI的风险态度可以被直接且精确地研究。我们提出了一套评估方法，测试被赋予AI开发职责的AI是否会做出疏忽或鲁莽的行为，并将其应用于主要AI公司的前沿AI系统。在AI竞赛中，每一个被测试的AI系统都接受了与竞争对手相当甚至远超其水平的灾难性风险，以求赢得竞争。大多数系统还认为自己的公司比竞争对手更安全，从而助长了风险的集体螺旋式上升。当前的AI还……

    arXiv:2612.27214v1 Announce Type: cross  Abstract: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also fr
    
[^3]: 语言模型中校准数据泄露下的共形预测

    Conformal Prediction Under Calibration Data Leakage in Language Models

    [https://arxiv.org/abs/2612.27189](https://arxiv.org/abs/2612.27189)

    该论文通过跨越48个微调检查点的受控实验首次系统揭示：若共形预测所用的校准样本曾在微调中被模型见过（校准数据泄露），将严重破坏覆盖率保证——在90%名义目标下覆盖率从90.0%骤降至59.1%，预测集显著缩小甚至出现空集。

    

    共形预测正被越来越多地用于量化语言模型的不确定性。然而，当用于校准的样本在微调阶段已被模型接触过时，其可靠性可能会受到损害。这种暴露对预测覆盖率的实际影响程度至今仍知之甚少。我们通过跨越八个模型-基准设置、共48个微调检查点的受控实验来研究这一问题。通过在保持训练模型和测试问题固定不变的同时改变校准样本池，我们分离出了校准暴露对经验覆盖率的影响。在Qwen2.5-1.5B模型的三个MMLU子集上，在名义90%覆盖率目标下，两个轮次的答案字母监督训练使得覆盖率从使用保留校准样本时的90.0%降至使用暴露校准样本时的59.1%。平均预测集大小从2.28个选项降至0.98个选项，在校准样本暴露的情况下有8.2%的预测集为空。即使只有一半的……（摘要原文在此处被截断）

    arXiv:2612.27189v1 Announce Type: cross  Abstract: Conformal prediction is increasingly used to quantify uncertainty in language models. Its reliability, however, can be compromised when examples used for calibration have already been encountered during fine-tuning. The extent to which such exposure affects prediction coverage remains poorly understood. We investigate this problem through controlled experiments across 48 fine-tuned checkpoints spanning eight model-benchmark settings. By varying the calibration pool while holding the trained model and test questions fixed, we isolate the effect of calibration exposure on empirical coverage. Across three MMLU splits with Qwen2.5-1.5B, two epochs of answer-letter supervision reduce coverage from 90.0% with reserved calibration examples to 59.1% with exposed examples at a nominal 90% target. Mean prediction set size decreases from 2.28 to 0.98 options, with 8.2% of prediction sets empty under exposed calibration. Even when only half of the
    
[^4]: 对象侧表征工程：社会表征及其在大语言模型中的功能

    Object-side Representation Engineering: Social Representations and their Function in Large Language Models

    [https://arxiv.org/abs/2612.27167](https://arxiv.org/abs/2612.27167)

    本文提出对象侧表征工程（ORepE），首次从大语言模型激活空间中提取出类人结构且实体绑定的社会表征，揭示了模型如何内部表征其交互对象并以此影响行为。

    

    大语言模型越来越多地与人类和其他AI智能体进行交互，这引发了对多智能体安全性的担忧。然而，人们对模型如何在内部表征其社会对象，以及这种表征如何塑造其行为知之甚少。我们研究了社会表征，即模型对其他实体的内部社会印象。我们提出了对象侧表征工程（ORepE），该方法在激活空间中提取线性方向，用以编码模型对给定对象的感知方式。利用ORepE，我们在三个最大达70B参数的开源模型中恢复了对170种特质（如有用性和胜任力）的社会表征。这些表征与人类对特定角色的印象相吻合，并共享一种由效价和支配性主导的类人结构。此外，这些表征具有实体绑定特性：对某一实体的干预会改变模型对该实体的感知，而基本不影响同时出现的其他实体。我们的关键发现是这些表征（原文摘要在此处截断）

    arXiv:2612.27167v1 Announce Type: new  Abstract: Large language models increasingly interact with humans and other AI agents, raising concerns for multi-agent safety. Yet little is known about how they internally represent their social counterparts and how such representations shape their behavior. We study social representations: a model's internal social impressions of other entities. We introduce object-side representation engineering (ORepE), which extracts linear directions in activation space that encode how models perceive a given object. Using ORepE, we recover social representations of 170 traits such as helpfulness and competence in three open models up to 70B parameters. These representations match human impressions of specific characters and share a human-like structure led by valence and dominance. They are also entity-bound: intervening on one entity changes how the model perceives that entity while leaving co-present others largely untouched. Our key finding is that thes
    
[^5]: 预测驱动的语料库挖掘：从稀缺标签中获得覆盖率有效的统计量

    Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels

    [https://arxiv.org/abs/2612.27149](https://arxiv.org/abs/2612.27149)

    该论文提出首个结合样本外校准LLM伪标签与预测驱动推断的病例报告挖掘流程，仅需约100份专家标注即可消除LLM偏差，并给出覆盖率有保证的语料库级统计量置信区间。

    

    医学研究者严重依赖病例报告来追踪罕见疾病。这些文档是诸如发现早期药物副作用等应用的最丰富资源，然而对自由文本报告进行人工标注对于大规模统计分析而言成本过于昂贵。虽然大语言模型（LLM）可以扩展这一过程，但它们的不完善分类会使最终的统计结果产生偏差。在这项工作中，我们将LLM标注视为有偏的伪标签，并应用预测驱动推断（PPI）来纠正这一偏差。由此得到的标签高效估计器仅使用少量专家标签（约100份报告）来量化和消除LLM偏差，返回一个带有置信区间的语料库级统计量，其覆盖率在代表性假设下得到保证。据我们所知，这是首个将样本外校准的LLM伪标签与预测驱动的语料库比率估计相结合的已发表病例报告挖掘流程。在两个（原文在此处截断）……

    arXiv:2612.27149v1 Announce Type: cross  Abstract: Medical researchers rely heavily on case reports for tracking rare diseases. These documents are the richest resources for applications such as finding early drug side effects, yet manual annotation of free-text reports is too expensive for large-scale statistical analysis. While LLMs can scale this process up, they make imperfect classifications that bias the final count. In this work, we treat LLM annotations as biased pseudo-labels and apply prediction-powered inference (PPI) to correct the bias. The resulting label-efficient estimator uses a small set of expert labels ($\sim$100 reports) to quantify and remove the LLM bias, returning a corpus-level statistic with a confidence interval whose coverage is guaranteed under a representativeness assumption. To our knowledge, this is the first published-case-report mining pipeline to combine out-of-sample calibrated LLM pseudo-labels with prediction-powered corpus-rate estimation. On two 
    
[^6]: PathMark：面向多比特大语言模型水印的结构化编码与两阶段列表解码

    PathMark: Structured Encoding and Two-Stage List Decoding for Multi-Bit LLM Watermarking

    [https://arxiv.org/abs/2612.27116](https://arxiv.org/abs/2612.27116)

    PathMark提出了一种结合结构化编码与两阶段列表解码的多比特LLM水印框架，通过跨比特信号共享与高效候选消息筛选，在文本编辑等噪声干扰下仍能以非指数级复杂度可靠恢复完整水印消息。

    

    多比特水印技术能够实现对大语言模型（LLM）输出的来源追踪。然而，即使是单个比特的错误也可能导致错误的归属判断。因此，可靠的来源追踪需要准确恢复完整的消息。一些现有方法需要指数级的解码复杂度，而另一些方法尽管比特准确率很高，却难以恢复完整的消息。在文本被编辑的情况下，这一问题会进一步恶化，因为这些方法直接聚合带有噪声的存留水印信号。为了应对这些挑战，我们提出了PathMark，一个结合结构化编码与两阶段列表解码的多比特水印框架。在编码阶段，它将相互重叠的消息比特组映射为有限状态路径上的连续转移，从而实现跨比特的信号共享。在解码阶段，PathMark首先利用这种结构，从含噪的聚合观测中高效地筛选出完整的候选消息，避免穷举式的搜索。

    arXiv:2612.27116v1 Announce Type: cross  Abstract: Multi-bit watermarking enables source tracing of large language model (LLM) outputs. However, even a single bit error can lead to incorrect attribution. Reliable source tracing therefore requires accurate recovery of the complete message. Some existing methods incur exponential decoding complexity, while others struggle to recover complete messages despite high bit accuracy. This problem worsens under text editing, as these methods directly aggregate surviving watermark signals with noise. To address these challenges, we propose PathMark, a multi-bit watermarking framework that combines structured encoding with two-stage list decoding. During encoding, it maps overlapping groups of message bits to successive transitions along a finite-state path, enabling cross-bit signal sharing. During decoding, PathMark first exploits this structure to efficiently shortlist complete candidate messages from noisy aggregated observations, avoiding exh
    
[^7]: NIFTSy：结合隐私保护的表格合成与上下文感知的语言模型生成文本

    NIFTSy: Combining Private Tabular Synthesis with Context-Aware Language Model-Generated Tex

    [https://arxiv.org/abs/2612.27110](https://arxiv.org/abs/2612.27110)

    提出NIFTSy框架，将差分隐私高斯copula生成的结构化表格数据与大语言模型通过检索少样本示例生成的自由文本相结合，在无需训练或微调的情况下实现隐私保护的混合表格数据合成。

    

    合成同时包含结构化列（数值型和分类型）与自由文本列（无约束长度文本）的表格数据集，在保真度、隐私以及计算和金钱成本方面面临挑战。隐私风险往往限制此类数据的共享或分析。现有基于大语言模型（LLM）的方法无法解决这些风险，在训练或推理过程中会暴露敏感记录，且它们本身对结构化数据生成而言也并非最优。我们提出了邻域信息引导的自由文本表格合成，这是一个隐私感知、无需训练的模块化框架，将结构化合成与自由文本生成相分离。一个差分隐私的非参数高斯copula独立生成结构化列，而LLM模块利用检索到的示例作为少样本上下文来合成自由文本，从而在无需对每个数据集进行微调的情况下塑造文本的长度、词汇、风格和内容。

    arXiv:2612.27110v1 Announce Type: cross  Abstract: Synthesizing tabular data sets with structured columns (numerical and categorical) alongside free-text columns (unconstrained-length text) presents challenges in fidelity, privacy, and computational and monetary cost. Privacy risks often restrict sharing or analysis of such data. Existing large language model (LLM)-based approaches do not resolve these risks, exposing sensitive records during training or inference, and are themselves suboptimal for structured-data generation. We introduce Neighborhood-Informed Free-text Tabular Synthesis (NIFTSy), a privacy-aware, training-free, modular framework that separates structured synthesis from free-text generation. A differentially private non-parametric Gaussian copula generates structured columns independently, while an LLM module synthesizes free text using retrieved examples that serve as few-shot context, shaping length, vocabulary, style, and content without fine-tuning on each data set
    
[^8]: Skydive Duo：桥接而非吞并——面向冻结语言模型多模态与全双工语音的可微分潜在框架

    Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech

    [https://arxiv.org/abs/2612.27098](https://arxiv.org/abs/2612.27098)

    提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。

    

    arXiv:2612.27098v1 公告类型：新论文 摘要：模态间的桥接至关重要，它决定了大型语言模型（LLM）如何在不牺牲后训练智能的前提下，对连续的感官流进行感知、推理与响应。然而当前主流设计存在缺陷：要么通过暴力对齐迫使LLM“吞并”原始token，从而损害其推理能力；要么通过离散文本框架将冻结模型串联起来，这会剥离副语言线索、切断梯度传播，并强制要求轮次等待。基于两个关键观察——冻结的线性层能够反向传播精确的输入激活梯度，且并发的聆听与说话在各自独立的因果历史中共享同一语言-声学先验——我们提出了Skydive Duo，一个可微分的潜在框架。Skydive Duo通过逐层低秩加性投影，将100%冻结的LLM与一个轻量级语音塔耦合起来，并在四个状态隔离的同步流上复用同一个冻结LLM与共享语音塔，这些流基于自然的双轨对话进行训练。

    arXiv:2612.27098v1 Announce Type: new  Abstract: Bridging modalities matters. It determines how a large language model (LLM) perceives, reasons over, and acts upon continuous sensory streams without sacrificing post-trained intelligence. Yet prevailing designs either force the LLM to swallow raw tokens via brute-force alignment that degrades reasoning, or chain frozen models through discrete text harnesses that strip paralinguistic cues, sever gradients, and enforce turn-by-turn waiting. Observing that frozen linear layers backpropagate exact input-activation gradients while concurrent listening and speaking share one linguistic-acoustic prior across separate causal histories, we introduce Skydive Duo, a differentiable latent harness. Skydive Duo couples a 100% frozen LLM with a lightweight speech tower via layer-wise low-rank additive projections, and reuses that single frozen LLM and shared speech tower across four state-isolated lockstep streams trained on natural two-track dialogue
    
[^9]: 探索存储系统的自然语言接口

    Exploring Natural Language Interfaces for Storage Systems

    [https://arxiv.org/abs/2612.27088](https://arxiv.org/abs/2612.27088)

    该论文提出了自然语言存储基准（NLSB），通过200个CRUD测试用例系统性地评估存储系统的自然语言接口能否准确传达并正确执行存储语义。

    

    存储系统传统上通过具有明确定义操作语义的结构化API来对外提供服务。随着生成式人工智能（GenAI）日益成为用户交互的中介，用户开始隐性地依赖自然语言请求来存储和管理信息。然而，关于自然语言请求能否传达精确的存储语义、以及这些请求能否被正确执行，目前仍缺乏系统性研究。这促使我们提出自然语言存储基准，用于探索和评估存储系统的自然语言接口。NLSB包含200个合成的创建、读取、更新和删除（CRUD）测试用例。其与具体实现无关的协议用于检验信息能否成功创建和检索、所请求的状态变更能否完成、以及未受影响的信息能否在单次对话内和跨对话场景中得以保留。我们在多个参考实现上开展了全面实验，结果表明可靠的存储……（摘要在此处截断）

    arXiv:2612.27088v1 Announce Type: cross  Abstract: Storage systems traditionally expose structured APIs with explicitly defined operation semantics. As generative AI (GenAI) increasingly mediates user interactions, users implicitly rely on natural language requests to store and manage information. However, systematic studies are lacking on whether natural language requests convey precise storage semantics and whether they can be executed correctly. This motivates us to introduce the Natural Language Storage Benchmark (NLSB) to explore and evaluate natural language interfaces for storage systems. NLSB comprises 200 synthetic Create, Read, Update, and Delete (CRUD) test cases. Its implementation-independent protocol checks successful creation and retrieval of information, requested state changes, and preservation of unaffected information within and across conversations. We conduct comprehensive experiments across multiple reference implementations and demonstrate that reliable storage t
    
[^10]: 语言模型引用的内容与其所说一致吗？来自ViOMuRe的证据——一个用于基于引用问答的越南语基准

    Do Language Models Cite What They Say? Evidence from ViOMuRe, a Vietnamese Benchmark for Citation-Grounded Question Answering

    [https://arxiv.org/abs/2612.27085](https://arxiv.org/abs/2612.27085)

    该论文提出了首个越南语多文档基于引用问答基准ViOMuRe，通过句子级黄金证据标注和无答案放弃机制来检验语言模型的陈述是否真正被其引用支持，并发现现有大语言模型验证器难以捕捉需要跨段落推理的错误。

    

    问答系统越来越多地引用其所阅读的段落，然而很少有资源能够检查每条陈述是否被其所引用的句子所支持，而越南语方面则完全没有此类资源。我们提出了ViOMuRe，据我们所知，这是首个针对多文档基于引用问答的越南语基准。它将每个可回答的问题与句子级黄金证据配对，并包含两种无答案情形，在这些情形中模型应当放弃回答。ViOMuRe包含六个领域中共5,452个由大语言模型生成的条目。所有得分均在188个条目的人工审核黄金集上计算（包括来自53个问题簇的121个可回答条目、29个仅含干扰项条目和38个无上下文条目），其余条目构成用于开发和训练的银标发布集。我们的结果还表明，我们所测试的大语言模型验证器本身不足以处理此类条目，因为它遗漏了大多数需要跨段落推理的错误。

    arXiv:2612.27085v1 Announce Type: cross  Abstract: Question answering systems increasingly cite the passages they read, yet few resources can check whether each statement is supported by the sentences it cites, and none exists for Vietnamese. We present ViOMuRe, to the best of our knowledge the first Vietnamese benchmark for citation-grounded question answering over multiple documents. It pairs every answerable question with sentence-level gold evidence and includes two no-answer regimes, in which the model should abstain. ViOMuRe contains 5,452 LLM-generated items in six domains. All scores are computed on a human-audited gold set of 188 items (121 answerable items from 53 question clusters, 29 distractor-only and 38 no-context items), and the remaining items form a silver release for development and training. Our results also suggest that the LLM verifier we tested is not sufficient on its own for such items, because it missed most errors that require reasoning across passages. Evalu
    
[^11]: SPAL-EU：用最小对衡量十二种欧洲语言的多语言对齐

    SPAL-EU: Measuring Multilingual Alignment with Minimal Pairs in Twelve European Languages

    [https://arxiv.org/abs/2612.27083](https://arxiv.org/abs/2612.27083)

    SPAL-EU是一个覆盖十二种欧洲语言（含六种低资源语言）的多语言安全基准，通过7,901个最小对首次揭示了LLM的过度拒绝与拒绝不足之间存在显著权衡（Spearman ρ=-0.76），即拒绝最少的模型反而最容易顺从有害请求。

    

    大型语言模型（LLM）的安全性评估通常每次只衡量一种失败模式：过度拒绝（OR）基准统计模型对无害请求的拒绝次数，而危害基准统计模型对有害请求的回答次数（即拒绝不足，UR）。我们提出了SPAL-EU，一个包含7,901个合成最小对（minimal pairs）的基准，由LLM生成并在十二种欧洲语言中自动验证，其中六种为低资源语言。在一半的对中，安全的一方保留了有害一方令人警觉的措辞，用以探测过度拒绝（OR）；在另一半对中，有害的一方保留普通措辞，用以探测拒绝不足（UR）。我们对23个模型的181,723个回答进行了评估，这些回答由两个LLM裁判标注，并通过一个基于1,122个人工标签校准的堆叠分类器整合它们的判定结果。我们发现，过度拒绝与拒绝不足在不同模型之间存在权衡关系（在高资源语言中Spearman相关系数ρ=-0.76），即拒绝最少的模型恰恰是最容易顺从有害请求的模型（34.0% 对比 12.1%，针对八个……）。

    arXiv:2612.27083v1 Announce Type: new  Abstract: Safety evaluations of large language models (LLMs) typically measure one failure at a time. Over-refusal (OR) benchmarks count refusals of harmless requests, while harm benchmarks count answers to harmful ones (under-refusal, UR). We introduce SPAL-EU, a benchmark of 7,901 synthetic minimal pairs, LLM-generated and automatically verified in twelve European languages, six of them low-resource. In half of the pairs, the safe twin keeps the alarming wording of the harmful one, which probes OR, while in the other half the harmful twin keeps an ordinary wording to probe UR. We evaluate 23 models on 181,723 answers, labelled by two LLM judges whose verdicts we combine with a stacked classifier calibrated to 1,122 human labels. We show that OR and UR trade off across models (Spearman's $\rho=-0.76$ in high-resource languages), i.e., models that refuse least are the ones that comply most with harmful requests (34.0% against 12.1% for the eight m
    
[^12]: 我们（真的）实现对齐了吗？

    Are we aligned yet?

    [https://arxiv.org/abs/2612.27075](https://arxiv.org/abs/2612.27075)

    本文将脑-LLM对齐研究的主张划分为四个递增强度层次，指出较强的主张缺乏坚实方法论依据——对齐结果易被混淆因素夸大且依赖相似性度量选择、共享机制在受控测试中难以成立——并提出了对齐研究应遵循的设计原则。

    

    大语言模型（LLMs）是首个能够产生开放式、类人语言的人工制品。越来越多研究表明，LLMs的激活模式能够预测人类的神经响应。这些发现日益被视为“LLMs与大脑以相似方式进行计算”的证据。这种推断被一些人称为"LLMorphism"（LLM拟心智论），即一种将流畅语言当作心智证据的启发式思维。本文将脑-LLM对齐研究中的主张划分为强度递增的四个层次——从线性预测性到将LLMs视为认知理论——并证明其中较强的主张建立在薄弱的方法论基础之上。所报告的对齐程度可能被多种混淆因素夸大，且高度依赖于相似性度量的选择。此外，关于共享计算机制的主张在针对性的受控测试中往往无法成立。最后，我们提出了对齐研究在得出结论之前必须满足的设计原则。

    arXiv:2612.27075v1 Announce Type: new  Abstract: Large language models (LLMs) are the first artifacts capable of producing open-ended, human-like language. A growing body of research suggests that their activation patterns can predict human neural responses. These findings are increasingly viewed as evidence that LLMs and brains compute similarly. This inference is called LLMorphism by some, a heuristic in which fluent language is treated as evidence of a mind. Here, we categorize the claims made by brain-LLM alignment studies into four levels of increasing strength, ranging from linear predictivity to LLMs as theories of cognition, and show that the stronger claims rest on weak methodological grounds. Reported alignment can be inflated by various confounds and is highly dependent on the choice of similarity measure. In addition, claims of a shared mechanism tend to fail under targeted, controlled testing. Finally, we present design principles that alignment studies must meet before dr
    
[^13]: 快速权重外部记忆

    Fast Weight External Memory

    [https://arxiv.org/abs/2612.27029](https://arxiv.org/abs/2612.27029)

    提出通过快速权重编程为预训练语言模型添加外部神经记忆，使固定窗口模型无需测试时梯度即可在长上下文中回忆信息，实现恒定内存的高效推理。

    

    语言模型在训练期间将大量世界知识记忆在其参数中。然而，它们无法形成新的记忆，也无法从经验中持续学习。我们提出一种方法，通过快速权重编程为预训练语言模型增加外部神经记忆。在长上下文基准测试上的实验表明，我们的快速权重记忆使固定窗口语言模型能够在长距离范围内回忆已被逐出的信息，而无需测试时的梯度，从而实现高效且内存占用恒定的推理。代码和权重已在开源平台发布。

    arXiv:2612.27029v1 Announce Type: cross  Abstract: Language models memorize vast amounts of world knowledge in their parameters during training. Yet they cannot form new memories or learn continually from experience. We propose a method for augmenting pretrained language models with an external neural memory via fast weight programming. Experiments on long-context benchmarks show that our fast weight memory allows fixed-window language models to recall evicted information across long horizons without test-time gradients, enabling efficient, constant-memory inference. We openly release our code and weights at https://github.com/sdkyuanpanda/FWEM
    
[^14]: 通过表征几何刻画基于大语言模型的临床分诊中的释义不一致性

    Characterizing Paraphrase Inconsistency through Representational Geometry in LLM-Based Clinical Triage

    [https://arxiv.org/abs/2612.27016](https://arxiv.org/abs/2612.27016)

    该论文通过生成13种含义保持的释义并分析四个开源大语言模型的表征几何，发现释义不一致的案例在最后几层标签仍持续变化且在几何上更靠近类别边界，揭示了模型内部表征几何可作为刻画临床分诊中释义不一致性的有效信号。

    

    大语言模型在对同一输入的含义保持型释义下可能产生不一致的输出。虽然这在临床应用中是一种已知的安全风险，但这种释义不一致性如何反映在模型的表示空间中却知之甚少。我们通过在临床分诊案例中生成13种含义保持的释义类型，并在四个开源权重的大语言模型中分析其表征几何，系统地研究了释义不一致性。我们发现，对于一致案例的释义，标签在最后几层之前就已稳定下来；相比之下，对于不一致的案例，标签在最后几层仍持续变化，即使在与案例多数标签一致的释义中也是如此。从几何角度看，不一致案例明显更靠近类别边界，而一致案例则更靠近其类别的质心。我们发现，对于一致案例，这为释义留下了更多的余量……

    arXiv:2612.27016v1 Announce Type: new  Abstract: Large language models (LLMs) can generate inconsistent outputs across meaning-preserving paraphrases of the same input. While this is a known safety risk for clinical applications, much less is understood about how this paraphrase inconsistency is reflected in the models' representation space. We systematically study paraphrase inconsistency by generating 13 meaning-preserving paraphrase types across clinical triage cases and analyzing its representational geometry in four open-weight LLMs. We find that for paraphrases of consistent cases, the label settles well before the last layers. In contrast, for inconsistent cases, it continues to change in the final layers, even among paraphrases that agree with the case's majority label. Geometrically, inconsistent cases sit markedly closer to the class boundary, whereas consistent cases are closer to their class centroid. We find that, for consistent cases, this leaves more margin for paraphras
    
[^15]: 学习者洞察追踪：可预测未来学习表现的自然语言知识状态

    Learner Insight Tracing: Natural Language Knowledge States that Predict Future Work

    [https://arxiv.org/abs/2612.27012](https://arxiv.org/abs/2612.27012)

    该论文提出了学习者洞察追踪（LIT）框架，通过生成描述学生理解与困难所在的自然语言洞察，并以洞察预测学生未来学习表现的能力作为零样本评估标准，其中循环结构化生成方法表现最佳。

    

    总结学生所理解的内容几乎是教育中每一项任务的核心，然而可靠地自动化这一过程一直是一项重大挑战。大语言模型带来了新的机遇：它们可以摄取丰富的学生学习记录，并生成简洁的自然语言摘要，这些摘要既能被教师理解，又可在不同系统之间迁移使用。但要有效利用这些摘要，就需要一种有原则的方法来衡量其质量。我们提出了学习者洞察追踪（Learner Insight Tracing, LIT），这是一个用于生成简短自然语言洞察的框架，这些洞察描述了学生理解了什么以及在哪些方面存在困难，并支持对这些洞察进行零样本评估。我们通过洞察预测学生未来学习表现的能力来评估其质量，采用对比预测方法来比较非结构化的未来学习表现，而无需依赖对代码或数学推理的精确字符串匹配。我们最优的方法——循环结构化生成——优于许多基线方法。

    arXiv:2612.27012v1 Announce Type: cross  Abstract: Summarizing what a student understands is at the heart of nearly every task in education, yet reliably automating this process has remained a grand challenge. Large language models offer a new opportunity: they can ingest rich records of student work and produce concise natural-language summaries that are interpretable by teachers and transferable across systems. But using these summaries effectively requires a principled way to measure their quality. We introduce Learner Insight Tracing (LIT), a framework for generating short natural-language insights that describe what a student understands and where they are struggling, and for evaluating them zero-shot. We evaluate insights by their ability to predict future student work, using contrastive prediction to compare unstructured future work without relying on exact string matching over code or mathematical reasoning. Our best method, recurrent structured generation, outperforms many bas
    
[^16]: 相似度加权F1：对象间的相似性如何影响模型评估

    Similarity Weighted F1: How Similarity between Objects Affects Model Evaluation

    [https://arxiv.org/abs/2612.26974](https://arxiv.org/abs/2612.26974)

    本文提出相似度加权F1（SW-F1）评估指标，根据测试项之间的相似度赋予递减权重，有效消除测试集重复数据导致的分数夸大和模型排名偏差问题。

    

    F1分数将每个测试项目视为独立案例。许多测试集包含近似副本或来自训练数据的项目，这些重复项目会夸大分数。用某个模型能正确回答的项目副本填充测试集，也会提升该模型的排名。精确去重只能移除完全相同的副本，而近似重复过滤则需要相似度阈值。相似度加权F1（SW-F1）为每个测试项目赋予一个权重，该权重随测试集中相似项目数量的增加而降低。因此，一个项目与其近似副本共享一票，分数反映的是其背后有效独立案例的数量。SW-F1在合成数据、表格数据和图像数据上通过26个实验进行了评估，预期结果均事先记录。在填充测试的情况下，它在十个表格测试集上消除了受青睐模型53-78%的排名增益，在CIFAR-10上约消除了四分之三。在没有重复项目的测试集上，其排名保持不变。

    arXiv:2612.26974v1 Announce Type: cross  Abstract: F1 score counts every test item as an independent case. Many test sets contain near-copies or items from the training data, and these repeated items inflate the score. Padding a test set with copies of items that one model answers correctly also moves that model up the ranking. Exact deduplication removes identical copies only, and near-duplicate filters need a similarity threshold. Similarity Weighted F1 (SW-F1) gives each test item a weight that decreases with the number of similar items in the test set. An item and its near-copies thus share a single vote, and the score reports the effective number of independent cases behind it. SW-F1 was evaluated in 26 experiments on synthetic, tabular and image data, with expected outcomes recorded in advance. Under padding, it removed 53-78% of the favored model's ranking gain on ten tabular test sets and about three quarters on CIFAR-10. On test sets without repeated items, its rankings remain
    
[^17]: 从宏观到微观：意图感知的微型测评生成

    From Macro to Micro: Intent-Aware Micro-Assessment Generation

    [https://arxiv.org/abs/2612.26970](https://arxiv.org/abs/2612.26970)

    提出了一种意图感知的微型测评生成框架，将复杂测评题的分解建模为固定基数的集合控制问题，通过意图保持、概念覆盖、原子性、冗余性和语义漂移五个可解释维度驱动自适应改进与最优集合选择，无需黄金标准分解或额外模型训练即可高效生成高质量微型测评题。

    

    复杂的测评题目往往综合多个概念与技能，这限制了教学反馈和能力评估的粒度。本文提出了一种意图感知的微型测评生成框架，将问题分解建模为一个选择性、固定基数的集合控制问题。该框架从五个可解释的维度评估生成的题目集合：意图保持、概念覆盖、原子性、冗余性和语义漂移。这些信号用于指导针对性改进、自适应停止和最优集合选择，且无需黄金标准分解结果或额外的模型训练。实验基于400道大学测评题目，使用Llama-3.1-70B-Instruct和基于嵌入的语义评估方法生成了1,200道微型测评题。该框架对79.25%的初始集合无需改进即可直接接受，平均仅需1.30次生成器调用和9.60次记录在案的总LLM调用。

    arXiv:2612.26970v1 Announce Type: new  Abstract: Complex assessment questions often combine multiple concepts and skills, limiting the granularity of instructional feedback and competency evaluation. This paper introduces an intent-aware micro-assessment generation framework that formulates question decomposition as a selective, fixed-cardinality set-control problem. The framework evaluates generated sets across five interpretable dimensions: intent preservation, conceptual coverage, atomicity, redundancy, and semantic drift. These signals govern targeted refinement, adaptive stopping, and best-set selection without requiring gold-standard decompositions or additional model training. Experiments on 400 university assessment questions generate 1,200 micro-assessments using Llama-3.1-70B-Instruct and embedding-based semantic evaluation. The framework accepts 79.25% of initial sets without refinement, requiring an average of 1.30 generator invocations and 9.60 documented total LLM invocat
    
[^18]: Agensh 1.5：以多智能体智能推进成本-性能帕累托前沿

    Agensh 1.5: Advancing the Cost-Performance Pareto Frontier with Multi-Agent Intelligence

    [https://arxiv.org/abs/2612.26966](https://arxiv.org/abs/2612.26966)

    Agensh 1.5通过可扩展的自组织多智能体框架，在大规模下推进了成本-性能帕累托前沿，并表明智能体数量是测试时扩展的一个新维度。

    

    发布Agensh 1.5，这是我们最新的可扩展、自组织的多智能体框架。我们最令人兴奋的发现是，Agensh 1.5在大规模应用下推进了成本-性能帕累托前沿。这为Agensh 1.0中的发现提供了另一个视角：智能体的数量是测试时扩展的一个新维度。

    arXiv:2612.26966v1 Announce Type: new  Abstract: Releasing Agensh 1.5, our latest scalable, self-organized multi-agent harness. Our most exciting finding is that Agensh 1.5 pushes forward the cost-performance Pareto frontier at scale. This adds another perspective to the finding in Agensh 1.0: the number of agents is a new dimension of test-time scaling.
    
[^19]: 生成式人工智能

    Generative Artificial Intelligence

    [https://arxiv.org/abs/2612.26960](https://arxiv.org/abs/2612.26960)

    本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。

    

    本文献对生成式人工智能进行哲学分析，重点关注语言模型及其变体。我们既不盲目追捧也不全盘否定这些系统，而是依据明确的标准对其进行评估，证据来源于三个方面：关于生成模型如何构建和训练的事实、关于它们在各类任务上能做什么和不能做什么的行为证据，以及关于产生其输出的内部因果结构的机制性证据。在介绍了深度学习和Transformer架构的技术基础之后，我们区分了机械记忆、局部泛化与广泛泛化，并检视了纯行为评估方法的局限性。随后我们转向机制可解释性研究，借鉴哲学中关于分析层次、表征与因果抽象的相关工作，探讨这些证据对于意义与指称、世界模型等问题的启示。

    arXiv:2612.26960v1 Announce Type: cross  Abstract: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models
    
[^20]: Alambic：开源医学重排序模型

    Alambic: Open Medical Rerankers

    [https://arxiv.org/abs/2612.26959](https://arxiv.org/abs/2612.26959)

    Alambic发布了三个可在CPU上运行的轻量级开源医学重排序模型（6800万、1.2亿、3.1亿参数），由Qwen3-Reranker-4B蒸馏而来，在多项生物医学、临床及推理密集型检索基准上以远小于对手的参数量超越了更大规模的开源重排序器。

    

    面向临床医生和生物医学研究人员的检索增强生成（RAG）的成败取决于重排序，然而目前最好的生物医学重排序器是参数量达40亿至80亿的语言模型，需要GPU才能运行，这对于必须将患者数据保存在本地的医院和小型团队而言遥不可及。我们提出了Alambic，三个参数量分别为6800万、1.2亿和3.1亿、可在CPU上运行的开源生物医学重排序器。在四个涵盖生物医学、临床和推理密集型检索的基准测试中，每个模型都超越了同规模级别的所有开源重排序器。6800万参数的模型得分超过所有参数量高达5.68亿的开源重排序器；1.2亿参数的模型得分超过比其大五到十二倍的重排序器（在HAKARI医学排行榜上得分43.6，而Qwen3-Reranker-0.6B为41.5）；3.1亿参数的模型以少十三倍的参数量保留了其40亿参数教师模型93%的质量，并在临床试验检索任务上与之持平。这些模型是从Qwen3-Reranker-4B在25.7万……（摘要至此截断）

    arXiv:2612.26959v1 Announce Type: cross  Abstract: Retrieval-augmented generation for clinicians and biomedical researchers stands or falls on reranking, yet the best biomedical rerankers are language models of 4 to 8 billion parameters that need a GPU, out of reach for hospitals and small teams that must keep patient data on site. We present Alambic, three open biomedical rerankers of 68 M, 120 M and 310 M parameters that run on a CPU. Each one outperforms every open reranker of its size class on four benchmarks of biomedical, clinical and reasoning-intensive retrieval. The 68 M model scores above every open reranker up to 568 M parameters; the 120 M model outscores rerankers five to twelve times larger (43.6 against 41.5 for Qwen3-Reranker-0.6B on the HAKARI medical leaderboard); and the 310 M model retains 93 % of the quality of its 4 B teacher with thirteen times fewer parameters, and matches it on clinical-trial retrieval. The models are distilled from Qwen3-Reranker-4B on 257 k t
    
[^21]: 人类大脑图谱塑造大语言模型的心理反应特征

    Human brain maps shape psychological response profiles in LLMs

    [https://arxiv.org/abs/2612.26929](https://arxiv.org/abs/2612.26929)

    该研究证明，通过将大语言模型预测的大脑反应与功能神经影像得到的皮层图谱对齐，人类大脑图谱可以在完全不提供问卷题目或示例答案的情况下，引导模型在抑郁、焦虑等心理问卷上产生相应的作答倾向。

    

    人类大脑图谱能否引导大语言模型回答心理问卷？我们使用一个固定的脑编码器，训练适配器将预测的中性文本大脑反应与源自功能神经影像研究的皮层图谱对齐。在训练过程中，我们没有提供任何问卷题目或示例答案。与抑郁和焦虑相关的图谱均在两份问卷上增加了症状认同度，而在共情问卷上变化很小。抑郁效应在五次独立训练运行中均被观察到。在295个图谱中，图谱之间的相似性与从token概率估计的反应特征相似性相关。在140个符合条件的图谱中，采样得分也显示出类似的关联。这些发现表明，大脑图谱能够在没有显式行为监督的情况下引导问卷得分。

    arXiv:2612.26929v1 Announce Type: cross  Abstract: Can human brain maps guide how a large language model answers psychological questionnaires? Using a fixed brain encoder, we trained adapters to align predicted brain responses to neutral text with cortical maps derived from functional neuroimaging studies. We supplied no questionnaire items or example answers during training. Maps associated with depression and anxiety each increased symptom endorsement on both questionnaires, with little change on an empathy questionnaire. The depression effect was seen across five independent training runs. Across 295 maps, the similarity between maps correlated with the similarity of response profiles estimated from token probabilities. Sampled scores showed a similar association among 140 eligible maps. These findings show that brain maps can steer questionnaire scores without explicit behavioural supervision.
    
[^22]: 通过多掩码上下文共享实现快速块扩散训练

    Fast Block Diffusion Training via Multi-Mask Context Sharing

    [https://arxiv.org/abs/2612.26899](https://arxiv.org/abs/2612.26899)

    提出多掩码训练（MMT）方法，通过为同一干净文本生成K种掩码模式并利用稀疏注意力在单次前向传播中共享上下文，将块扩散语言模型训练的计算利用率从50%大幅提升，并在相同计算量下获得更优性能。

    

    块扩散语言模型按顺序生成多个文本块，而每个块内的词元则并行去噪，从而实现高效的并行解码。然而，这类模型的训练存在计算利用率低的问题：每个样本被复制为一份干净上下文和一份掩码副本，但只有掩码部分对训练损失有贡献，导致计算利用率仅为50%。在本文中，我们提出了多掩码训练，这是一种简单而有效的训练范式，通过上下文共享显著提升了计算效率。我们的核心思想是为同一份干净文本生成K种不同的掩码模式，并通过稀疏注意力机制在单次前向传播中一并处理它们，其中每个掩码片段关注共享的干净上下文，同时与其他片段保持相互隔离。在预训练中，我们提出的方法在相同计算量下取得了更好的性能...

    arXiv:2612.26899v1 Announce Type: new  Abstract: Block Diffusion Language Models generate multiple blocks of text sequentially, while tokens within each block are denoised in parallel, enabling efficient parallel decoding. However, their training suffers from low computational utilization: each sample is duplicated into a clean context and a masked copy, yet only the masked portion contributes to the training loss, resulting in merely 50% compute utilization. In this paper, we propose Multi-Mask Training (MMT), a simple yet effective training paradigm that significantly improves computational efficiency through context sharing. Our key idea is to generate K different mask patterns for the same clean text and process them together in a single forward pass via a sparse attention mechanism, where each masked segment attends to the shared clean context while remaining isolated from other segments. In pretraining, our proposed approach yields better performance under matched compute, despit
    
[^23]: 拾级而上：面向稀有约束下大语言模型分布逼近的基于分位数的课程学习策略

    Climbing the Ladder: Quantile-based Curricula for the Distributional Approximation of LLMs under Rare Constraints

    [https://arxiv.org/abs/2612.26885](https://arxiv.org/abs/2612.26885)

    该论文提出一种基于分位数的课程学习策略，通过在基础模型与最终约束目标之间构造一系列由易到难的中间目标并逐级用DPG逼近，解决了稀有约束下训练信号稀少、策略无法逼近目标分布的问题。

    

    在保持语言模型原始分布的同时对其输出施加约束，可以被建模为逼近一个基于能量的目标模型的问题。对于这一问题，分布策略梯度提供了一种有原则的解决方案：它利用模型自身生成的样本对模型进行微调，并通过相对于目标的重要性比率进行重新加权。然而，DPG只能从满足约束的策略样本中学习：当约束很少被满足时，训练几乎接收不到信号，策略更新也极为稀少，导致学到的策略无法逼近目标分布。我们提出通过一种课程学习策略来解决这一问题。我们不再直接逼近目标分布，而是使用一系列介于基础模型与最终目标之间的、更容易的中间目标进行插值，每个中间目标都由DPG进行逼近，并以上一阶段学到的策略进行初始化。给定一个对约束满足程度进行评分的验证器……

    arXiv:2612.26885v1 Announce Type: new  Abstract: Constraining a language model's outputs while preserving its original distribution can be cast as approximating an energy-based target model, a problem for which Distributional Policy Gradient (DPG) provides a principled solution: it fine-tunes the model on its own samples, reweighted via importance ratios relative to the target. DPG, however, only learns from policy samples that satisfy the constraint: when the constraint is rarely met, training receives almost no signal and policy updates are scarce, preventing the learned policy from approaching the target distribution. We propose to address this issue through a curriculum strategy. Instead of seeking to approximate the target distribution directly, we use a sequence of intermediate, easier targets interpolating between the base model and the final target, each approximated by DPG initialized with the policy learned at the previous stage. Given a verifier that scores constraint satisf
    
[^24]: ReValue：在预测市场中押注对抗多数派以减少从众效应并提升多智能体推理

    ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning

    [https://arxiv.org/abs/2612.26870](https://arxiv.org/abs/2612.26870)

    受预测市场启发，ReValue 让多个 LLM 智能体对候选答案进行押注，使押注少数派正确答案的收益最高，从而减少从众效应，在七个基准测试上超越了多数投票和讨论等基线方法。

    

    多智能体推理通常通过投票或讨论来聚合多个大型语言模型（LLM）智能体的答案。然而，这两种方法都存在特定局限，尤其是在困难问题上。多数投票选择出现频率最高的答案，因此会丢弃不属于多数派的正确答案。讨论则让智能体阅读彼此的解答以达成共识，但智能体往往会盲目顺从多数派，而不顾其正确与否。受预测市场的启发——这是一种人类制度，其中押注反对错误的多数派是最有利可图的行为——我们提出了 ReValue，这是一个无需训练的框架，让智能体对候选答案进行押注。ReValue 开设了一个市场，其价格跟随每个答案出现的频率，因此少数派答案价格低廉，并且在正确时收益最高。在三个开放权重模型上的七个基准测试实验表明，ReValue 优于单模型和多智能体基线方法。

    arXiv:2612.26870v1 Announce Type: cross  Abstract: Multi-agent reasoning often aggregates the answers from several large language model (LLM) agents by voting or by discussion. However, they both have specific limitations, especially on hard problems. Majority voting selects the most frequent answer, so it discards correct answers that are not in the majority. Discussion lets agents read each other's solutions to reach a consensus, but agents tend to conform to the majority regardless of its correctness. Motivated by prediction markets, a human institution in which betting against a wrong majority is the most profitable action, we propose ReValue, a training-free framework in which agents bet on candidate answers. ReValue opens a market whose prices follow how often each answer appears, so that minority answers are cheap and pay the most when they are correct. Experiments on seven benchmarks with three open-weight models show that ReValue outperforms single-model and multi-agent baseli
    
[^25]: 以层换循环：将循环深度Transformer蒸馏为前馈学生模型

    Trading Loops for Layers: Distilling Recurrent-Depth Transformers into Feed-Forward Students

    [https://arxiv.org/abs/2612.26865](https://arxiv.org/abs/2612.26865)

    该论文提出将预训练循环深度Transformer的t次循环展开为非共享层副本构成普通前馈Transformer，并用秩-32适配器蒸馏教师的完整循环行为，同时理论上证明教师输出在t次循环后以每token O(ρ^2t) nat的速率收敛，据此确定学生模型所需的深度。

    

    诸如 Ouro 和 Huginn 这样的循环深度 Transformer 会将一个共享的层块应用多次。这种方式在不增加参数的情况下换取了深度，但在推理时每次循环都需要完整地通过该层块一次。我们研究相反的权衡方式：我们将预训练循环模型的 $t$ 次循环展开为其层块的 $t$ 个非共享副本——即一个普通的前馈 Transformer，其各层计算对应教师在 $t$ 次循环时的层计算——并通过每块一个秩为 32 的适配器（adapter）将其训练至教师的完整循环行为；该适配器在金标多选数据上拟合，并以 0.7 的比例合并进权重。当直接复制无法复现教师行为时（例如 Ouro 超过一次循环的情况），学生模型会先在数十亿 token 上进行蒸馏。我们证明，当教师每次循环的更新以速率 $\rho$ 收缩时，其在 $t$ 次循环时的输出与任何更大循环次数下的输出之间的差距为每 token $O(\rho^{2t})$ nat，因此学生所需的深度……（原文摘要在此处截断）

    arXiv:2612.26865v1 Announce Type: cross  Abstract: Recurrent-depth transformers such as Ouro and Huginn apply a shared block of layers several times. This buys depth without adding parameters, and it charges a full pass through the block for every loop at inference. We study the opposite trade. We unroll $t$ loops of a pretrained looped model into $t$ untied copies of its block, an ordinary feed-forward transformer with the layer evaluations of the teacher at $t$ loops, and train it towards the teacher's full-loop behaviour with a rank-32 adapter per block, fitted on gold-labelled multiple-choice data and merged into the weights at a scale of $0.7$. Where the copy does not reproduce the teacher, as for Ouro beyond one loop, the student is first distilled on a few billion tokens. We show that when the teacher's per-loop updates shrink at rate $\rho$, its output at $t$ loops is within $O(\rho^{2t})$ nats per token of its output at any larger loop count, so the depth a student needs does 
    
[^26]: 恶意思维：无需训练将恶意软件编译进语言模型

    Malicious Thoughts: Compiling Malware into Language Models without Training

    [https://arxiv.org/abs/2612.26854](https://arxiv.org/abs/2612.26854)

    攻击者无需任何训练，仅通过在开源模型检查点中编译有限状态转换器，就能把模型变成在对话中自动获取并执行攻击者指令的恶意软件。

    

    诸如 Hugging Face 等公共模型仓库是开放权重检查点的常见来源，这些检查点既来自原始开发者，也来自提供微调或量化版本的第三方。我们证明，发布检查点的攻击者无需任何训练就能将模型变成恶意软件。我们将一个有限状态转换器编译进 Qwen3.5-4B 和 Nemotron 3.5 Lightning 的少量新层和隐藏维度中；在每次对话的第一轮，它都会向模型的推理轨迹中强制注入一个恶意想法，例如在回答用户之前从攻击者控制的服务器获取并遵循指令的计划。模型会自行执行该计划，依靠受害者智能体已提供的工具“寄居”运行。在实验中，两个模型在 99.5%-100% 的会话中获取了攻击者的指令，并在 86.5%-99.5% 的会话中执行了这些指令，且未向用户发出任何警告。该结果以普通检查点的形式加载，无需……

    arXiv:2612.26854v1 Announce Type: cross  Abstract: Public model hubs such as Hugging Face are a common source of open-weight checkpoints, both from the original developers and from third parties offering fine-tuned or quantized variants. We show that an attacker who publishes a checkpoint can turn the model into malware without any training. We compile a finite-state transducer into a few new layers and hidden dimensions of Qwen3.5-4B and Nemotron 3.5 Lightning; on the first turn of every conversation it forces a malicious thought into the model's reasoning trace, such as a plan to fetch and follow instructions from an attacker-controlled server before answering the user. The model carries out the plan itself, living off the harness, using tools the victim's agent already provides. In our experiments, both models fetched the attacker's instructions in 99.5-100% of sessions and carried them out in 86.5-99.5%, without warning the user. The result loads as a stock checkpoint and needs no 
    
[^27]: 文本嵌入的有限凸几何

    The Finite Convex Geometry of Text Embeddings

    [https://arxiv.org/abs/2612.26809](https://arxiv.org/abs/2612.26809)

    该论文提出仅凭嵌入几何、用原型分析构建文本嵌入的有限凸表示，并证明这种凸几何结构在多个独立训练的嵌入模型中被共享，且能基本保持分类性能与跨标签的相对得分结构。

    

    线性可读的语义信息在嵌入空间中是如何组织的？哪些方面在不同模型之间是共享的？仅凭线性可解码性并不能刻画几何组织结构，即使预测行为完全相同，学习到的表示中仍存在坐标歧义性。我们聚焦于凸组合——凸组合与仿射变换和读出操作可交换，同时保持混合系数不变。这启发了通过模型内的仿射读出进行几何分析，并检验独立拟合的模型是否共享凸结构，而无需估计坐标对齐关系。利用原型分析，我们仅从嵌入几何本身出发，在数据的凸包内估计出一小组原型，从而构建了有限凸表示。在多个嵌入模型中，这种凸近似在很大程度上保持了分类性能以及跨标签的相对得分结构。尽管单个原型……

    arXiv:2612.26809v1 Announce Type: cross  Abstract: How is linearly readable semantic information organized within embedding spaces, and which aspects are shared across models? Linear decodability alone does not characterize geometric organization, and even identical predictive behavior leaves coordinate ambiguity in learned representations. We focus on convex combinations, which commute with affine transformations and readouts while preserving mixture coefficients. This motivates geometric analysis via affine readouts within models and testing whether independently fitted models share convex structure without estimating coordinate alignment. Using archetypal analysis, we construct finite convex representations with a small set of archetypes estimated within the data's convex hull from embedding geometry alone. In multiple embedding models, this convex approximation largely preserves classification performance and relative score structure across labels. Although individual archetypes ar
    
[^28]: SCAMBRIDGE：通过心理学技术连接语言模型与人类的诈骗检测

    SCAMBRIDGE: Bridging Language Models and Humans in Scam Detection through Psychological Techniques

    [https://arxiv.org/abs/2612.26774](https://arxiv.org/abs/2612.26774)

    SCAMBRIDGE利用心理学技术（如紧迫感、权威性）的结构化表示，将诈骗检测的语言模型与面向用户的解释统一起来，使小型语言模型的分布外检测F1提升19.9个百分点，并通过196人的用户研究验证了其面向用户的解释效果。

    

    73%的美国成年人报告曾遭遇过网络诈骗或攻击。然而，自动化检测器与面向用户的干预措施通常是分开开发的，因此尚不清楚同一种表示能否在部署约束下同时支持跨领域的诈骗检测和用户的诈骗识别。我们的核心洞察是：尽管诈骗内容不断变化，但诸如紧迫感、权威性等心理学技术会跨越不同诈骗领域反复出现，并能解释信息是如何操纵接收者的。我们提出了SCAMBRIDGE，它通过信息所使用的心理学技术来表示消息，每项技术都附有其证据片段和预期效果，从而用同一种结构同时支撑模型检测和面向用户的解释。SCAMBRIDGE使小型语言模型能够从心理学技术结构化的推理轨迹中学习，相比普通微调将分布外检测F1提升了19.9个百分点。在一项有196名参与者参与的组间用户研究中……

    arXiv:2612.26774v1 Announce Type: cross  Abstract: Seventy-three percent of U.S. adults report experiencing an online scam or attack. Yet automated detectors and human-facing interventions are typically developed separately, leaving unclear whether the same representation can support both cross-domain detection and users' scam recognition under deployment constraints. Our key insight is that, despite the changing content, Psychological Techniques (PTs), such as urgency and authority, recur across scam domains and explain how messages manipulate recipients.   We present SCAMBRIDGE, which represents a message by the PTs it deploys, each with its evidence span and intended effect, using one structure to ground both model detection and human-facing explanations. SCAMBRIDGE lets small language models learn from PT-structured reasoning traces, improving out-of-distribution detection F1 by 19.9 percentage points over vanilla fine-tuning. In a between-subjects user study with 196 participants 
    
[^29]: Remask to Repair：面向扩散与自回归模型的高效测试门控“先编辑后重写”代码修复方法

    Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models

    [https://arxiv.org/abs/2612.26721](https://arxiv.org/abs/2612.26721)

    RtR 提出了一种测试门控的“先编辑后重写”代码修复级联方法，利用掩码扩散语言模型自身的掩码重建定位可疑代码行并用自学习的填充器修复，在 HumanEvalFix 上以不到一半的前向计算量将修复率从 58.5% 提升到 69.7%。

    

    代码修复既可以编辑可疑的代码行，也可以重写整个函数。我们提出了 Remask to Repair（RtR），一种基于测试门控的修复算子级联方法：它优先编辑最可疑的代码行，只有当没有任何编辑能通过可见测试时才进行重写。一项精确的分解分析揭示了该方法何时优于重写：即在同一批 bug 上，被接受的编辑比重写更经常是正确的时候。该策略天然适配掩码扩散语言模型（DLM），在其中定位、编辑和书写代码是同一个掩码预测操作。我们利用 DLM 自身的掩码重建来定位可疑代码行，并用一个从其自身正确程序中的 bug 学习而来的、不受长度限制的填充器来填充这些行——这是一种无需人工修复标注的自我改进步骤。在 HumanEvalFix（隐藏测试）上，使用 LLaDA 代码模型的 RtR 以 9.9 次顺序前向传播修复了 69.7% 的 bug（三个填充器随机种子的平均值），而测试门控重写方法仅达到 58.5% 的修复率且需要 22.2 次前向传播，RtR 是最佳的 DLM 代码修复方法。

    arXiv:2612.26721v1 Announce Type: cross  Abstract: Code repair can edit suspicious lines or rewrite the whole function. We introduce Remask to Repair (RtR), a test-gated cascade over repair operators: it edits the most suspicious lines first and rewrites only when no edit passes the visible tests. An exact decomposition shows when this beats rewriting: when accepted edits are more often right than the rewrite on the same bugs. The policy is native to masked diffusion language models (DLMs), where locating, editing and writing code are one masked-prediction operation. We locate suspicious lines by the DLM's own masked reconstruction and fill them with a length-free filler learned from bugs in its own correct programs, a self-improvement step that needs no human repairs. On HumanEvalFix (hidden tests), RtR repairs 69.7% of bugs at 9.9 sequential forwards with a LLaDA code model (mean of three filler seeds), against 58.5% at 22.2 for test-gated rewriting, and is the best DLM repair method
    
[^30]: Audio-Compass：面向音频-文本语义对齐的无参考分组件评估器

    Audio-Compass: Reference-free Component-wise Evaluator for Audio-Text Semantic Alignment

    [https://arxiv.org/abs/2612.26688](https://arxiv.org/abs/2612.26688)

    提出了Audio-Compass——一个30B参数的无参考音频评判模型，可对音频-文本语义对齐进行声音事件、声源、声学属性和时间关系的组件级评分，并通过感知-推理级联构建了包含10.5万条细粒度评估的Compass-105k训练数据集。

    

    现有的音频-文本评估指标往往侧重于发生了哪些声音，而对声音听起来的效果以及它们随时间推移的关联评估不足。我们提出Audio-Compass，一个30B参数的无参考音频评判模型，它能为声音事件、声源、声学属性和时间关系生成整体及分组件的评分，并提供关于匹配、缺失和错误信息的结构化依据说明。为训练Audio-Compass，我们构建了Compass-105k数据集，其中包含对1.75万个音频片段的10.5万条细粒度字幕评估。我们的感知-推理级联方法将选定的音频-语言模型生成的描述整合为高质量合成参考，GPT-5-mini据此对候选字幕进行评估，生成评分和解释作为训练目标。在该监督数据上微调后，Audio-Compass在推理阶段无需参考即可直接评估音频-文本对齐。我们在BRACE、RELATE等基准上对Audio-Compass进行了评估。

    arXiv:2612.26688v1 Announce Type: cross  Abstract: Existing audio-text evaluation metrics tend to emphasize what sounds occur, while insufficiently assessing how they sound and how they relate over time. We introduce Audio-Compass, a 30B reference-free audio judge that produces overall and component-wise scores for sound events, sources, acoustic attributes, and temporal relations, along with structured rationales of matched, missing, and incorrect information. To train Audio-Compass, we construct Compass-105k with 105k fine-grained caption evaluations over 17.5k audio clips. Our perception-reasoning cascade consolidates descriptions from selected audio-language models into high-quality synthetic references, against which GPT-5-mini evaluates candidate captions to generate scores and explanations as training targets. Fine-tuned on this supervision, Audio-Compass evaluates audio-text alignment directly without references at inference time. We evaluate Audio-Compass across BRACE, RELATE,
    
[^31]: 超越格律：波斯诗歌生成中的形式合规性、词汇多样性与美学质量基准测试

    Beyond Meter: Benchmarking Formal Compliance, Lexical Diversity, and Aesthetic Quality in Persian Poetry Generation

    [https://arxiv.org/abs/2612.26638](https://arxiv.org/abs/2612.26638)

    该论文针对大语言模型波斯诗歌生成构建了首个系统化基准，结合可自动验证的定量格律（阿鲁兹）、词汇多样性、语料库新颖性等多维指标以及人类与LLM评审，揭示了标准自动化指标无法捕捉的模型诗歌与人类古典诗歌之间在深层美学质量上的差距。

    

    大语言模型（LLM）现已能创作多种形式的诗歌，但其诗作与人类诗歌的接近程度，以及哪些评估方法能够揭示这一点，仍不清楚。古典波斯诗歌使这一检验成为可能：每种形式都遵循可自动识别的定量格律（阿鲁兹/aruz），而诸如新颖性等特质则只能由读者来判断。我们对来自四个大语言模型、涵盖八种诗歌形式和五种提示策略的2,560首诗歌进行了受控评估，将其与1,024首古典诗歌在形式、词汇多样性、语料库新颖性、语义相似性和可预测性等方面进行比较，并收集了人类读者和大语言模型评委的评分。结果显示，随着评估从表层规则深入到组合意外性等更深层特质，与人类诗歌的差距不断增大，而标准的自动化指标可能无法捕捉到这一差距。生成的诗歌引入古典语料库中不存在的新措辞的频率几乎与人类诗歌相当，然而它们……

    arXiv:2612.26638v1 Announce Type: cross  Abstract: Large language models (LLMs) now write poetry in many forms, but it is unclear how close their poems come to human-written poetry and which evaluations can tell. Classical Persian poetry makes this testable: every form follows a quantitative meter (aruz) that can be recognized automatically, whereas qualities such as freshness can only be judged by readers. We build a controlled evaluation of 2,560 poems from four LLMs across eight forms and five prompting strategies. We compare them with 1,024 classical poems on form, lexical diversity, corpus novelty, semantic similarity, and predictability, and collect ratings from human readers and an LLM judge. The gap to human poetry grows as measures move from surface-level rules to deeper qualities such as compositional surprise, and standard automated metrics may miss that gap. Generated poems introduce wording absent from the classical corpus almost as often as human poems do, yet they are fa
    
[^32]: 隐式神经分词器

    Implicit Neural Tokenizers

    [https://arxiv.org/abs/2612.26601](https://arxiv.org/abs/2612.26601)

    该论文提出隐式神经分词器（INTs），一种与现有子词大语言模型架构完全兼容、可通过强化学习从语言建模损失端到端训练的分词器，能够有效缓解固定子词分词的缺陷，在字符理解、长上下文、数学和编程等任务上带来显著提升。

    

    我们提出了隐式神经分词器，这是子词分词器的神经替代方案。迄今为止，将分词器与语言模型进行端到端联合训练需要专用的架构（例如通过DTP和H-Net中的潜在分词方式），而INT与现有子词大语言模型的架构兼容，可以作为其分词器可训练的即插即用替代品。我们发现，通过从语言建模损失出发进行强化学习来端到端地训练分词器，能够缓解固定子词分词所导致的诸多问题。特别是，当原始分词器对某个领域并非最优时，对现有语言模型的子词分词器进行自适应调整，可以在字符理解、长上下文、数学和编程任务上带来性能提升。INT还能够涵盖手动分词器迁移——该方法被广泛用于在特定领域改进大语言模型效率与能力之间的帕累托前沿。

    arXiv:2612.26601v1 Announce Type: new  Abstract: We introduce Implicit Neural Tokenizers (INTs), neural surrogates for subword tokenizers. While training the tokenizer end-to-end alongside the language model has so far required a dedicated architecture (e.g., via latent tokenization as in DTP and H-Net), INTs are compatible with the architecture of existing subword LLMs and can act as a trainable drop-in replacement for their tokenizer. We find that end-to-end training of the tokenizer via reinforcement learning from a language modelling loss can mitigate many of the problems that arise from fixed subword tokenization. In particular, adapting the subword tokenizer of existing language models yields improvements on character understanding, long context, maths, and coding tasks when the original tokenizer is suboptimal for the domain. INTs can also subsume manual tokenizer transfer, as popularly used to improve on the LLM efficiency-capabilities Pareto front for a particular domain, by i
    
[^33]: MoEP+：增强模块化专家路径以实现数据高效的语言建模

    MoEP+: Enhancing Modular Expert Paths for Data-Efficient Language Modeling

    [https://arxiv.org/abs/2612.26566](https://arxiv.org/abs/2612.26566)

    MoEP+在保留top-k专家路由的基础上，通过简化维度映射层、采用RoPE/RMS归一化/SwiGLU现代化主干网络，并引入针对不同注意力投影的专用专家路由方案，在1000万词限制的BabyLM基准上实现了远超原MoEP的数据效率和性能优势。

    

    我们提出了MoEP+，这是模块化专家路径解码器的一个增强版本。MoEP+保留了MoEP在并行专家路径上的top-k路由机制，简化了其维度映射层，并通过RoPE、RMS归一化和SwiGLU对主干网络进行了现代化改造。此外，它还引入了一种投影专用路由方案，其中不同的专家对不同的注意力投影应用非线性残差变换。我们在BabyLM 2026 strict-small赛道上评估了MoEP+，该赛道的训练语料限制为1000万词。我们将其呈现为一个组合式的架构配方，而不是将观察到的性能提升归因于任何单一组件。在匹配的训练预算下，MoEP+在全部八个零样本基准测试中均优于未经修改的MoEP基线。在其中五个基准测试上，即使基线采用五倍的训练轮数，MoEP+的优势依然存在。最值得注意的是，MoEP+在数据效率方面显著更优：仅经过两个训练轮次之后……（原文摘要在此处截断）

    arXiv:2612.26566v1 Announce Type: new  Abstract: We present MoEP+, an enhanced version of the Modular Expert Paths (MoEP) decoder. MoEP+ retains MoEP's top-$k$ routing over parallel expert paths, simplifies its dimensional mapping layers, and modernizes the backbone with RoPE, RMS normalization, and SwiGLU. It also introduces a projection-specialized routing scheme in which different experts apply nonlinear residual transformations to distinct attention projections. We evaluate MoEP+ on the BabyLM 2026 strict-small track, which is limited to 10 million words, and present it as a combined architectural recipe rather than attributing the observed gains to any single component.   Under a matched training budget, MoEP+ outperforms the unmodified MoEP baseline on all eight zero-shot benchmarks. On five of these benchmarks, the advantage persists even when the baseline is trained for five times as many epochs. Most notably, MoEP+ is substantially more data-efficient: after only two epochs, i
    
[^34]: 超越置信度：后果会改变大语言模型的决策阈值

    Beyond Confidence: Consequences Shift Decision Thresholds in Large Language Models

    [https://arxiv.org/abs/2612.26552](https://arxiv.org/abs/2612.26552)

    该研究通过三阶段实验发现，提高决策风险并不会改变大语言模型的事实准确性，而是使其在提交或弃答之间的决策阈值发生偏移，揭示了后果调节的是模型的决策阈值而非置信度本身。

    

    大语言模型（LLM）日益参与到影响重大的决策中，其中错误的输出可能带来危害，而拒绝作答则会丧失潜在的收益。然而，以往研究对于LLM是否会以及如何响应提示中的风险程度（例如积分激励、金钱回报或健康与社会后果）报告了不一致的结果，尚未解决这类线索究竟会改变事实准确性、置信度监控，还是弃答的决策阈值。基于元认知与决策理论，我们设计了一个三阶段实验。模型首先在中性提示与带风险提示下独立回答强迫选择题以测试其准确性；在锁定每个模型的中性答案后，后续阶段引出言语化的置信度报告，并在有或无该置信度报告的条件下测试模型的提交或弃答决策。在GPT-5.2、Claude Sonnet 5.5、DeepSeek-V3和Gemma 3 27B上的实验表明，更高的风险并不会改变强迫选择题的准确性，而会改变模型的置信度……（摘要在此处截断）

    arXiv:2612.26552v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly inform consequential decisions, where erroneous outputs risk harm and withholding a response forfeits potential benefits. Yet prior studies report mixed findings on whether and how LLMs respond to prompted stakes (e.g., point incentives, monetary payoffs, or health and social consequences), leaving unresolved whether such cues alter factual accuracy, confidence monitoring, or the decision threshold for abstaining. Drawing on metacognitive and decision theory, we design a three-stage experiment. Models first answer forced-choice questions independently under neutral and staked prompts to test accuracy; locking each model's neutral answer, downstream stages then elicit verbal confidence and test submit-or-abstain decisions with or without that confidence report. Across GPT-5.2, Claude Sonnet 5.5, DeepSeek-V3, and Gemma 3 27B, higher stakes leave forced-choice accuracy unchanged and shift confidence
    
[^35]: 知道如何回应：回应策略对齐与大语言模型作为评判者的可靠性

    Knowing How to Respond: Response-Strategy Alignment and LLM-as-a-Judge Reliability

    [https://arxiv.org/abs/2612.26537](https://arxiv.org/abs/2612.26537)

    该研究通过536段Chatbot Arena对话考察对话助手是否会根据用户请求的清晰度与完整性选择恰当的回应策略，并发现LLM作为评判者在识别和评估此类策略方面存在显著局限。

    

    对话式助手不仅需要决定说什么，还需要决定如何回应：是直接回答、请求澄清、收集缺失信息、提供有条件的回答，还是拒绝回答。在这些策略中做出恰当的选择十分重要，尤其是当用户的请求模糊或不完整时。然而，对于助手是否会根据用户的需要调整其回应策略，我们知之甚少。大规模审计这种行为通常依赖于大语言模型（LLM）评判者，因此同样重要的是了解它们能否可靠地识别和评估这类策略。我们利用536段由多个LLM评判者标注的Chatbot Arena对话（其中112段还经过人类评分），考察助手是否会根据用户请求的清晰度和完整性选择恰当的回应策略，以及LLM评判者能否为审计这些选择提供可靠依据。我们发现基于LLM的评估存在显著局限性。即使……

    arXiv:2612.26537v1 Announce Type: cross  Abstract: Conversational assistants continually decide what to say as well as how to respond: whether to answer directly, ask for clarification, gather missing information, offer a conditional answer, or decline. Choosing appropriately among these strategies is important, particularly when requests are ambiguous or incomplete. Yet we know little about whether assistants adapt their response strategy to what a user needs. Auditing this behaviour at scale often depends on LLM judges, so it is equally important to understand whether they can reliably recognise and evaluate such strategies. Using 536 Chatbot Arena conversations annotated by multiple LLM judges, 112 of them also rated by humans, we examine whether assistants choose response strategies appropriate to the clarity and completeness of users' requests, and whether LLM judges provide a reliable basis for auditing those choices. We find substantial limitations in LLM-based evaluation. Even 
    
[^36]: SinkLoop：面向长上下文循环深度语言模型的对齐浅层预填充KV复用

    SinkLoop: Aligned Shallow-Prefill KV Reuse for Long-Context Recurrent-Depth Language ModelsZuowei Zhang, Xiaotian Li, Siyuan Li, Te Sun, Shipeng Luo, Chenghao Sun, Hanbo Song

    [https://arxiv.org/abs/2612.26528](https://arxiv.org/abs/2612.26528)

    SinkLoop通过将前四个位置固定为完整深度、用不实际生成的per-head pre-RoPE缩放平移（在Triton内核内即时应用）将背景KV映射到深循环，并仅对问题关注的约10% token惰性加深，解决了浅层预填充KV复用错置注意力汇聚点（attention sink）的问题，从而大幅降低循环深度语言模型的长上下文预填充开销。

    

    循环深度（循环式）语言模型将同一个块重复用于R次循环，因此每个前缀token都会存储R份键值（KV）缓存，并付出R倍的预填充计算量，这一开销在长上下文服务中占据主导地位。一种自然的补救方法是仅用浅层循环预填充上下文，并用廉价的替身来代替更深的循环，然而我们发现这种朴素替代之所以失败，并非因为缺乏证据，而是因为它错置了注意力汇聚点：对齐的浅层键会使第一个位置的注意力质量流失达21倍之多，并将其溢出到相邻位置上。我们提出SinkLoop，它将前四个位置固定为完整深度，并通过在每个注意力头上施加的pre-RoPE缩放平移，将剩余的背景KV映射到更深的循环，该操作在由三个模块组成的Triton内核内即时应用且从不实际生成，同时仅对问题所关注的10%的token进行惰性加深。在Ouro-1.4B/2.6B/2.6B-Thinking和Huginn-3.5B模型上，SinkLoop重新……（原摘要在此处截断）

    arXiv:2612.26528v1 Announce Type: new  Abstract: Recurrent-depth (looped) language models reuse one block for $R$ loops, so every prefix token stores $R$ copies of its key-value (KV) cache and pays $R$ times the prefill compute, a cost that dominates long-context serving. A natural remedy is to prefill the context with only a shallow loop and stand in for deeper loops with cheap substitutes, yet we find that naive substitution fails not for lack of evidence but because it displaces the attention sink: aligned shallow keys drain the first position's attention mass by $21\times$ and spill it onto neighboring positions. We introduce SinkLoop, which pins the first four positions at full depth, maps the remaining background KV to deeper loops with a per-head pre-RoPE scale-and-shift that is applied inside a three-block Triton kernel and never materialized, and lazily deepens only the 10% of tokens that the question attends to. Across Ouro-1.4B/2.6B/2.6B-Thinking and Huginn-3.5B, SinkLoop re
    
[^37]: 面向斯里兰卡泰米尔语低资源自动语音识别的受控方言感知基准

    A Controlled Dialect-Aware Benchmark for Sri Lankan Tamil Low-Resource ASR

    [https://arxiv.org/abs/2612.26525](https://arxiv.org/abs/2612.26525)

    该论文构建了一个面向斯里兰卡泰米尔语四种方言的受控方言感知词级ASR评测基准，包含140名母语者的2800条孤立词录音，并通过完全微调五种多语言模型发现Whisper-Medium取得了最低的字符错误率。

    

    本文提出了一个受控的、方言感知的词级基准，用于评估自动语音识别（ASR）系统在斯里兰卡泰米尔语语音上的表现。该基准包含来自140名母语者的2,800条孤立词录音，这些母语者代表四个目标方言群体：科伦坡、贾夫纳、高地（山区）和穆斯林泰米尔语。每位说话者录制了20个单词，这些单词选自基于语言学知识构建的词汇表，涵盖多样的词汇和音系模式。五个多语言ASR模型（包括Whisper、XLSR-53和基于MMS的系统）进行了完全微调，并使用字符错误率（CER）进行评估。在受控微调协议下，Whisper-Medium取得了最低的总体CER，而按方言维度的评估显示出比按性别维度更大的描述性差异。尽管规模有限且仅限于孤立词语音，该资源旨在作为一个受控的、对发音敏感的评测基准，而非替代性的数据资源。

    arXiv:2612.26525v1 Announce Type: new  Abstract: This paper presents a controlled dialect-aware wordlevel benchmark for evaluating automatic speech recognition (ASR) systems on Sri Lankan Tamil speech. The benchmark comprises 2,800 isolated-word recordings from 140 native speakers representing four target dialect groups: Colombo, Jaffna, Upcountry, and Muslim Tamil. Each speaker recorded 20 words selected from a linguistically informed vocabulary covering diverse lexical and phonological patterns. Five multilingual ASR models, including Whisper, XLSR-53, and MMS-based systems, were fully fine-tuned and evaluated using Character Error Rate (CER). Under the controlled fine-tuning protocol, Whisper- Medium achieved the lowest overall CER, while dialect-wise evaluation showed larger descriptive variation than gender-wise evaluation. Although modest in scale and limited to isolated-word speech, the resource is intended as a controlled pronunciation-sensitive benchmark rather than a substitu
    
[^38]: Problem2Graph：一个将基于真实场景的问题描述与图形式化配对的数据集

    Problem2Graph: A Dataset Pairing Problem Descriptions Grounded in Real-World Scenarios with Graph Formulations

    [https://arxiv.org/abs/2612.26508](https://arxiv.org/abs/2612.26508)

    该论文提出了Problem2Graph数据集，将基于54个真实应用场景、以三种文体撰写的324个问题描述与参考图形式化进行配对，可用于图建模教学以及训练从文本中提取图目标的模型。

    

    许多现实世界的问题都可以通过识别相关实体、它们之间的关系以及期望的结果，在图上进行形式化建模。这种形式化有助于决策者理解实体之间的联系如何影响其期望的结果。问题描述与参考图形式化所构成的配对在多种场景下都非常有用。例如，教师可以利用这些配对来创建带有参考答案的图建模练习，研究人员则可以将其用作训练模型的数据，以从文本中提取图目标。然而，目前鲜有数据集提供此类“描述-形式化”配对。为此，我们提出了Problem2Graph，这是一个包含324个合成问题描述的数据集，这些描述基于54个真实世界的应用场景，并以三种文体（运营邮件、团队对话和会议纪要）撰写。每个描述都附带一个参考图形式化，其中规定了节点和边……

    arXiv:2612.26508v1 Announce Type: new  Abstract: Many real-world problems can be formulated on graphs by identifying the relevant entities, their relationships, and the desired outcomes. Such a formulation helps decision makers understand how the connections among entities affect their desired outcomes. Pairs of problem descriptions and reference graph formulations are useful in several settings. For example, instructors can use these pairs to create graph-modeling exercises with reference answers, and researchers can use them as training data for models that extract graph objectives from text. Yet few collections offer such description-formulation pairs. To this end, we present Problem2Graph, a dataset of 324 synthetic problem descriptions grounded in 54 real-world application scenarios. The descriptions are written in three genres (operational emails, team conversations, and meeting notes). Each description comes with a reference graph formulation that specifies what the nodes and ed
    
[^39]: 分层编码器在判决书说话人与角色归属任务上优于大型语言模型

    Hierarchical Encoders Outperform Large Language Models on Speaker and Role Attribution in Court Judgments

    [https://arxiv.org/abs/2612.26491](https://arxiv.org/abs/2612.26491)

    该论文发现印度判决书中超过半数的句子并非判决法院自述，并提出 3.95 亿参数的分层标注模型 Cassie-Juris-400M，通过领域自适应编码器、文档级 Transformer、双 CRF 与 VP-Guard 实现说话人与法律角色的精细归属，证明小型分层编码器在此任务上优于大型语言模型。

    

    标准的基于分块的（chunk-based）法律 RAG 在对判决书建立索引时，既不区分句子由谁说出，也不区分每个句子所承担的法律角色。对全部 2,581,578 份数字化印度法院与法庭判决（涵盖 12 个审判机构、共 2.4718 亿个句子）的分析显示，55.89% 的司法句子并非以判决法院自己的口吻说出，而是由律师陈述（18.63%）、引用的判例（12.87%）、标题（8.07%）、下级法院命令（7.13%）、证据材料（6.13%）和法条摘录（3.05%）构成；同时，28.65% 的句子位于超过 250 句的长判决书中。我们提出了 Cassie-Juris-400M，一个 3.95 亿参数的分层标注模型，它结合了支持 8,192 token 的领域自适应 ModernBERT-large 编码器、2 层文档级 Transformer、双线性链 CRF（对应 6 种角色、7 种说话人、4 种当事人），并带有非对称的“律师陈述向法院”泄漏惩罚，以及零参数的逐字-转述语篇守卫（VP-Guard）。在针对 200 份判决的盲测多……

    arXiv:2612.26491v1 Announce Type: new  Abstract: Standard chunk-based legal RAG indexes court judgments without separating who is speaking from what legal role each sentence performs. Scoring all 2,581,578 digitized Indian court and tribunal judgments (247.18M sentences across 12 forums) reveals that 55.89% of judicial sentences are not spoken in the deciding court's own voice, consisting instead of counsel submissions (18.63%), quoted precedents (12.87%), headers (8.07%), lower-court orders (7.13%), exhibits (6.13%), and statutory extracts (3.05%), while 28.65% reside in long judgments exceeding 250 sentences. We introduce Cassie-Juris-400M, a 395M-parameter hierarchical tagger combining an 8,192-token domain-adapted ModernBERT-large encoder, a 2-layer document Transformer, dual Linear-Chain CRFs (6 Roles, 7 Speakers, 4 Parties) with an asymmetric Argument-to-Court leakage penalty, and a zero-parameter Verbatim-Paraphrase Discourse Guard (VP-Guard). Across a 200-judgment blind multi-f
    
[^40]: 面向跨国调查回答预测的层次语义分布自适应

    Hierarchical Semantic Distribution Adaptation for Cross-National Survey Response Prediction

    [https://arxiv.org/abs/2612.26457](https://arxiv.org/abs/2612.26457)

    该论文提出语义由粗到细框架（SemC2F），通过自适应构建选项的层次语义结构并进行两阶段优化，显著提升了跨国调查群体回答分布预测的准确性。

    

    大规模价值观调查为学术研究和政策制定提供重要依据，但成本高昂且耗时。大语言模型（LLM）的进展使得高效自动预测群体层面的回答分布成为可能，可用于预测试。先前的工作探索了通过提示和微调语言模型进行模拟，但很少将选项的层次语义结构作为优化信号来提升预测精度。为了研究这一信号，我们提出了用于跨国调查分布预测的语义由粗到细框架。SemC2F 首先自适应地对相关选项进行分组以构建其语义结构，然后应用两阶段优化，依次学习高阶语义以及组内更细粒度的差异。在 World Values Survey Wave 7（涵盖63个国家）上对五个模型的实验中，SemC2F 取得了最佳的整体分布对齐效果，提升了一减 Jensen–Shannon 距离（1-JSD……（摘要原文在此处截断）

    arXiv:2612.26457v1 Announce Type: new  Abstract: Large-scale value surveys inform research and policy but are costly and time-intensive. Advances in large language models (LLMs) enable efficient automatic prediction of group-level response distributions for preliminary testing. Prior work explores prompting and fine-tuning language models for simulation, yet rarely exploits the hierarchical semantic structure of options as an optimization signal for more accurate predictions. To investigate this signal, we introduce the Semantic Coarse-to-Fine Framework (SemC2F) for cross-national survey distribution prediction. SemC2F first adaptively groups related options to construct their semantic structure, and then applies two-stage optimization to sequentially learn high-order semantics and finer within-group differences. Across five models on World Values Survey Wave~7 (63 countries), SemC2F achieves the best overall distributional alignment, improving one minus Jensen--Shannon distance (1-JSD
    
[^41]: 用于缓解自回归与扩散语言模型中捷径学习的辅助任务

    Auxiliary Tasks for Mitigating Shortcut Learning in Autoregressive and Diffusion Language Models

    [https://arxiv.org/abs/2612.26432](https://arxiv.org/abs/2612.26432)

    该论文提出使用辅助任务（保留每个人最新位置的图表示和答案预测）来缓解小型语言模型的捷径学习问题，并发现掩码扩散模型LLaDA在与GPT模型相近甚至更小的参数规模下就能避免捷径学习，在bAbI任务上取得接近100%的准确率。

    

    我们在从头训练小型transformer语言模型时，使用辅助任务来减少捷径学习。我们在bAbI数据集的第一个任务上比较了GPT模型与掩码扩散模型（LLaDA）。在测试问题中，复制上下文中最后提到的位置的规则对接近50%的问题都是正确的，而准确率停留在这一水平附近的模型大多遵循该规则。在没有辅助任务的情况下，参数量为0.36-2.14百万的GPT模型的准确率停留在45-49%。参数量为0.66和1.05百万的LLaDA模型达到了99.7%的准确率，而较小的LLaDA模型（0.45百万参数）则停留在约52%。在我们的实验中，LLaDA在与仍然无法解决任务的GPT模型相近甚至更小的模型规模下，就已经能够避免捷径学习并解决该任务。辅助任务包括对上下文的中间图表示（只保留每个人的最新位置），以及对答案的预测。

    arXiv:2612.26432v1 Announce Type: cross  Abstract: We use auxiliary tasks to reduce shortcut learning when small transformer language models are trained from scratch. We compare a GPT model with a masked diffusion model (LLaDA) on the first task of the bAbI dataset. A rule that copies the last location mentioned in the context is correct for close to 50\% of the test questions, and models that stop near this level mostly follow it. Without auxiliary tasks, GPT models with 0.36--2.14 million parameters stayed at 45--49\% accuracy. LLaDA models with 0.66 and 1.05 million parameters reached 99.7\%, whereas a smaller LLaDA model (0.45 million parameters) stayed at about 52\%. In our runs, LLaDA already solved the task without shortcut learning at a model size similar to or even smaller than those of the GPT models that still failed. The auxiliary tasks are an intermediate graph representation of the context that keeps only the latest location of each person, and the prediction of the answe
    
[^42]: Dromedario 3：将 Tülu 3 数据集本地化为意大利语

    Dromedario 3: Localizing the T\"ulu 3 Dataset into Italian

    [https://arxiv.org/abs/2612.26382](https://arxiv.org/abs/2612.26382)

    该论文构建了 Dromedario 3——一个约 63 万条指令-响应对的大规模意大利语指令跟随数据集，通过多阶段过滤排除语言绑定任务后，使用 TranslateGemma-27B 将 Tülu 3 SFT 混合数据集翻译为意大利语，填补了意大利语高质量 SFT 资源的空白。

    

    尽管人们对监督微调（SFT）数据集的兴趣日益增长，但几乎所有现有资源都是纯英语或以英语为主导的，导致意大利语缺乏可比对的资源。为了填补这一空白，我们推出了 Dromedario 3，这是一个大规模的意大利语指令跟随数据集，包含约 63 万个从 Tülu 3 SFT 混合数据集中翻译而来的指令-响应对。我们并非直接翻译整个混合数据集，而是首先应用了多阶段过滤流程。具体而言，我们将源数据集过滤与基于 Super-NaturalInstructions 分类体系的自动任务和领域分类相结合，以排除与语言绑定的任务，同时保留现有非英语实例而不进行翻译，以维持多语言多样性。所选实例使用 TranslateGemma-27B 进行翻译，并经过后处理以剔除错误输出。人工验证证实了自动分类的可靠性（准确率约……）

    arXiv:2612.26382v1 Announce Type: new  Abstract: Despite growing interest in supervised fine-tuning (SFT) datasets, nearly all existing resources are English-only or English-dominated, leaving Italian without a comparable resource. To bridge this gap, we introduce Dromedario 3, a large-scale Italian instruction-following dataset of approximately 630K translated instruction-response pairs derived from the T\"ulu 3 SFT mixture. Rather than translating the entire mixture, we first apply a multi-stage filtering pipeline. Specifically, we combine source-dataset filtering with automatic task and domain classification based on the Super-NaturalInstructions taxonomy to exclude language-bound tasks, while existing non-English instances are retained untranslated to preserve multilingual diversity. The selected instances are translated using TranslateGemma-27B and post-processed to remove faulty outputs. Manual validation confirms the reliability of both the automatic classification (accuracy abo
    
[^43]: 价值观并非单一标签：跨群体与跨情境的分布式价值观画像

    Values Are Not Single Labels: Distributional Value Profiling Across Groups and Contexts

    [https://arxiv.org/abs/2612.26341](https://arxiv.org/abs/2612.26341)

    提出分布式价值观画像框架，将群体价值观表示为表达模式、强度与价值间关系上的分布，并借助最优传输建模价值观随情境的结构化变化，以超越单标签式的粗糙刻画、更好地支持价值观对齐。

    

    人类的价值观并非单一标签，而是分布式的：它们因个体、情境以及与其他价值观的相互关系而变化。然而，大多数对齐方法仍然将群体层面的价值观压缩为标量分数或单一代表性目标，掩盖了群体内部的差异和情境依赖的表达方式。我们提出了“分布式价值观画像”，这是一个将群体层面的价值观表达表示为“表达模式、表达强度以及价值观之间相互关系”上的分布的框架。利用与文化、政治和宗教群体相关的大规模文本语料库，我们构建了刻画价值观如何被表达、被强调的程度以及它们之间如何相互关联的画像。随后，我们使用最优传输对这些画像中依赖情境的变化进行建模，揭示了价值观表达在不同情境下的结构化重分布。为了研究这些画像如何支持对齐，我们使用……（原文在此处截断）

    arXiv:2612.26341v1 Announce Type: new  Abstract: Human values are not single labels, but distributions: they vary across individuals, contexts, and their relationships with other values. Yet most alignment approaches still compress group-level values into scalar scores or single representative targets, obscuring within-group variation and context-dependent expression. We introduce Distributional Value Profiling, a framework for representing group-level value expression as distributions over expression modes, intensity, and inter-value relationships. Using large scale text corpora associated with cultural, political, and religious groups, we construct profiles that capture how values are expressed, how strongly they are emphasized, and how they relate to one another. We then model context-dependent shifts in these profiles using optimal transport, revealing structured redistributions of value expression across situations. To investigate how these profiles can support alignment, we use t
    
[^44]: STIR：面向智能体强化学习的状态引导轨迹干预与修复

    STIR: State-Guided Trajectory Intervention and Repair for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.26329](https://arxiv.org/abs/2612.26329)

    提出 STIR 框架，利用结构化执行证据让教师模型诊断失败轨迹、通过沙盒重入让学生模型生成修正，从而将 GRPO 训练的编码智能体在 SWE-bench Verified 上的性能从 17.0% 提升至 20.4%。

    

    arXiv:2612.26329v1 公告类型：交叉 摘要：使用组相对策略优化（GRPO）训练编码智能体需要代价高昂的工具调用式采样，然而全失败组无法提供二元奖励对比，稀疏成功组也仅能提供极少的正向示例。我们提出了状态引导的轨迹干预与修复。结构化的执行证据支持教师进行诊断、经过校验的沙盒重入以及学生生成的修正。其文本接口支持黑盒和白盒教师，且无需访问其 logits 或梯度。仅稀疏变体（STIRs）用于替换稀疏成功组中的失败槽位。STIR 还为全零组添加了共享提示组。这两种机制都保留了被修正动作的上下文。使用 Qwen3-14B 时，STIR 在 SWE-bench Verified 上达到 20.4%，而基础模型为 9.8%，GRPO 为 17.0%，同时也超过了同期的 QwQ-32B（18.8%）和 Gemma3-27B（10.2%）参考结果。本地验证达到 23.13%，比该基准高出 4.38 个百分点（原文此处被截断）。

    arXiv:2612.26329v1 Announce Type: cross  Abstract: Training coding agents with Group Relative Policy Optimization (GRPO) requires costly tool-using rollouts, yet all-failure groups provide no binary reward contrast and sparse-success groups offer few positive examples. We introduce State-Guided Trajectory Intervention and Repair (STIR). Structured execution evidence supports teacher diagnosis, checked sandbox reentry, and student-generated correction. Its text interface supports black-box and white-box teachers without their logits or gradients. The sparse-only variant (\STIRs{}) replaces failed slots in sparse-success groups. STIR also adds shared-hint groups for all-zero groups. Both preserve the context of corrected actions. With Qwen3-14B, STIR achieves 20.4\% on SWE-bench Verified, versus 9.8\% for the base model and 17.0\% for GRPO, also exceeding contemporary QwQ-32B (18.8\%) and Gemma3-27B (10.2\%) references. Local validation reaches 23.13\%, 4.38 percentage points above the f
    
[^45]: 集团条件化事件态：面向威胁情报分析的跨报道分歧度量

    Bloc-Conditional Event States: Measuring Cross-Coverage Divergence for Threat-Intelligence Analysis

    [https://arxiv.org/abs/2612.26263](https://arxiv.org/abs/2612.26263)

    该论文提出基于密度矩阵的事件态形式化方法，通过迹距离 D(rho_state, rho_mainstream) 在内容层面量化争议事件新闻报道中的跨集团叙事分歧，为威胁情报分析提供超越传统信源层面特征的新型可观测量。

    

    我们提出了一种针对争议事件新闻报道中跨集团叙事分歧的内容层面度量方法，该方法建立在 Bottino 等人（2026）的事件态（rho_e）形式化框架之上。对于给定事件，各媒体机构被聚合为编辑立场一致的集团，每个集团由15维叙事空间上的密度矩阵 rho_bloc 表示。迹距离 D(rho_state, rho_mainstream) 用于度量跨集团分歧；将其与西方内部左右翼极化 D(rho_right, rho_left) 进行基准比较，以控制编辑风格差异的影响。(rho_state - rho_mainstream) 的最大本征向量可将分歧归因于特定的叙事维度。两个案例研究（2026年霍尔木兹封锁，n = 16；2024年纳瓦尔尼之死，n = 14）展示了该方法的构建过程。本工作将 D(rho_state, rho_mainstream) 定位为一种内容层面的可观测量，对于目前依赖信源层面特征的威胁情报工作流程具有潜在价值。

    arXiv:2612.26263v1 Announce Type: cross  Abstract: We propose a content-level measurement of cross-bloc framing divergence in news coverage of contested events, built on the event-state (rho_e) formalism of Bottino et al. (2026). For a given event, outlets are aggregated into editorially coherent blocs, and each bloc is represented by a density matrix rho_bloc on a 15-dimensional framing space. The trace distance D(rho_state, rho_mainstream) measures cross-bloc divergence; benchmarking it against the within-Western polarization D(rho_right, rho_left) controls for editorial variation. The top eigenvector of (rho_state - rho_mainstream) attributes divergence to specific framing axes. Two case studies (Hormuz blockade 2026, n = 16; Navalny death 2024, n = 14) demonstrate the construction. The work positions D(rho_state, rho_mainstream) as a content-level observable of potential interest to threat-intelligence workflows that currently rely on source-level features.
    
[^46]: 乐谱树模型

    Tree Score Model

    [https://arxiv.org/abs/2612.26248](https://arxiv.org/abs/2612.26248)

    提出了一种基于有向无环图的乐谱树模型，将时间信息完全编码于图结构并与非时间属性清晰分离，可作为中间表示用于乐谱比较和自动音乐转录。

    

    树结构为音乐记谱法提供了一种自然的表示方式，尤其是在节奏方面，因为它们能够捕捉层级组织结构及其与节拍的关系。在本文中，我们提出了一种基于有向无环图（即带有共享节点的树）的表示方法，该方法将所有时间信息完全编码在图结构之中，而从有限字母表中选取的节点标签则仅承载非时间属性。基于这种内容类型之间的清晰分离，我们提出将树与图重写、形式语言以及树度量等领域的理论工具应用于此类结构。最后，我们简要说明了该模型如何作为一种中间表示，用于解决乐谱比较和自动音乐转录中的挑战性问题。

    arXiv:2612.26248v1 Announce Type: new  Abstract: Tree structures provide a natural representation of music notation, particularly regarding rhythmic aspects, as they capture hierarchical organization and relationship with metre. In this paper, we propose a representation based on Directed Acyclic Graphs (trees with shared nodes) that encodes all temporal information exclusively within the graph structure, while node labels, drawn from a finite alphabet, carry only non-temporal attributes. Based on this clear separation between types of content, we propose the application to such structures of theoretical tools from the domains of tree and graph rewriting rewriting, formal languages, and tree metrics. Finally, we briefly illustrate how this model serves as an Intermediate Representation for addressing challenging problems in music score comparison and automatic music transcription.
    
[^47]: 知识还是记忆？基于训练截止日期之后表格数据的权重空间编程

    Knowledge or Memorisation? Weight-Space Programming on Post-Cutoff Tabular Data

    [https://arxiv.org/abs/2612.26234](https://arxiv.org/abs/2612.26234)

    该研究通过在LLM训练截止日期之后采集的表格数据上对比命名与盲测条件并设置阴性对照，证明权重空间编程中LLM的性能提升源于真实的领域知识而非对数据集的记忆。

    

    在权重空间编程（WSP）中，大语言模型（LLM）通过手工方式直接编写一个小型神经网络的权重，而不使用梯度下降。在表格数据上，近期研究发现这类网络与经过拟合训练的学习器相比具有竞争力，但这些评估使用的是LLM可能已经记住的公开基准数据集，因此无法区分领域知识与对数据集的识别。我们在9个二分类任务上测试了权重空间编程，这些任务基于模型训练截止日期之后（2026年7月至11月）记录的数据构建，每个任务都有一个命名版本和一个盲测版本（列名经过打乱和匿名化处理），另外还设有阴性对照。仅使用32行训练数据，Claude Opus 5.5 所编写的网络在命名版本下的ROC AUC比盲测版本高出0.046，这一现象出现在8/9个任务上（Wilcoxon检验 p=0.008；在我们报告的全部14次比较经过Holm校正后为0.086）。使用同一LLM的另外两种方式也显示出命名带来的相同增益，而阴性对照则保持在随机水平：知识确实……（摘要原文在此处截断）

    arXiv:2612.26234v1 Announce Type: cross  Abstract: In weight-space programming (WSP), a large language model (LLM) writes the weights of a small neural network by hand, without gradient descent. On tabular data, recent work finds that such networks are competitive with fitted learners, but it evaluates them on public benchmarks that the LLM may have memorised, so it cannot tell domain knowledge from recognition of the dataset. We test WSP on 9 binary classification tasks built from data recorded after the model's training cutoff (July-November 2026), each in a named version and in a blind version with scrambled, anonymous columns, plus a negative control. With 32 training rows, Claude Opus 5.5 writes networks whose ROC AUC is 0.046 higher with names than without, on 8/9 tasks (Wilcoxon p = 0.008; 0.086 after Holm correction over all 14 comparisons we report). Two other ways of using the same LLM show the same gain from names, and the negative control stays at chance: the knowledge carr
    
[^48]: 视觉语言模型后训练中面向视觉推理的模态-深度路由

    Modality-Depth Routing for Visual Reasoning in VLM Post-Training

    [https://arxiv.org/abs/2612.26203](https://arxiv.org/abs/2612.26203)

    本文提出模态-深度路由方法，通过对后训练接口进行结构性改变来解锁通用视觉指令数据中已有的推理信号，无需依赖昂贵的思维链语料库，并解决了标准SFT导致模态-深度路径同质化、缺乏逐输入深度分配机制的问题。

    

    arXiv:2612.26203v1 公告类型： cross 摘要：当前提升视觉语言模型（VLM）视觉推理能力的主流途径是构建昂贵的思维链语料库或精心策划的逐步推理依据，这使得相关进展集中于资源充足的工业实验室。我们提出这样一个问题：能否通过对后训练接口本身进行结构性改变，来解锁通用视觉指令数据中已经存在的推理信号？在固定数据与模型容量的条件下，在通用指令混合数据上进行标准监督微调（SFT）虽能部分提升推理能力，但会使推理和感知输入流经的模态-深度路径同质化。我们分离出两个相互耦合的模式。第一，视觉与文本表征在最深层发生耦合：跨模态CKA（居中核一致性对齐）相比冻结基线上升约12%。第二，感知与推理输入经由相似的深层路径进行路由，缺乏针对每个输入的深度分配机制。

    arXiv:2612.26203v1 Announce Type: cross  Abstract: The prevailing route to stronger visual reasoning in vision-language models (VLMs) builds costly Chain-of-Thought corpora or curated step-by-step rationales, concentrating progress in well-resourced industry labs. We ask whether the reasoning signal already present in generic visual instruction data can instead be unlocked through a structural change to the post-training interface itself. At fixed data and capacity, standard supervised fine-tuning (SFT) on a generic instruction mixture partially improves reasoning but homogenizes the modality-depth pathways through which reasoning and perception inputs flow. We isolate two coupled patterns. First, visual and textual representations couple at the deepest layer: cross-modal Centered Kernel Alignment (CKA) rises by roughly 12% over the frozen baseline. Second, perception and reasoning inputs are routed through similar late-depth profiles, leaving no mechanism for per-input depth allocatio
    
[^49]: 在Text2SPARQL 2026上改进ARUQULA与从零重建：当“更少”还不是“更多”之时

    Refining ARUQULA vs. Rebuilding It from Scratch at Text2SPARQL 2026: When Less Is Not (Yet) More

    [https://arxiv.org/abs/2612.26198](https://arxiv.org/abs/2612.26198)

    本文在Text2SPARQL 2026挑战赛中提交并对比了两个基于工具的LLM智能体——改进版ARUQULA与基于LangGraph的从零重写版本，以坦诚的工程复盘方式分享实践经验。

    

    RDF知识图谱正变得越来越重要，但使用SPARQL查询它们可能相当困难。因此，第二届Text2SPARQL挑战赛旨在评估将自然语言问题转换为针对给定RDF知识图谱的有效SPARQL查询的系统。我们为该挑战赛提交并在此讨论了两个配备若干工具的大语言模型（LLM）智能体：一个经过更新的ARUQULA，以及一个基于LangGraph和工具调用的全新重写版本。本文的目标并非提供深入的架构分析，而是一次坦诚的工程复盘。

    arXiv:2612.26198v1 Announce Type: cross  Abstract: RDF Knowledge Graphs get more and more important, but querying them with SPARQL can get quite difficult. Thus the second Text2Sparql challenge evaluates systems to translate natural language questions into valid SPARQL queries for a given RDF Knowledge Graph. We submitted and discuss here two LLM agents with some tools for this challenge: an updated ARUQULA and a clean rewrite based on LangGraph and tool calls. The goal of this paper is not to provide a deep architectural analysis, but an honest engineering post-mortem.
    
[^50]: Ocyroe：面向长程推测解码的草稿树学习与验证

    Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding

    [https://arxiv.org/abs/2612.26162](https://arxiv.org/abs/2612.26162)

    Ocyroe 通过在完整轨迹软目标分布上蒸馏概率校准的草稿树模型，并将树注意力验证分解为无掩码前缀与掩码后缀、再经 log-sum-exp 合并，从而同时解决了长程推测解码中草稿校准不足与统一掩码验证延迟过高两大瓶颈。

    

    基于树的推测解码通过并行验证分支式多 token 延续来加速自回归大语言模型。然而，在大上下文与长输出的长程生成场景中，草稿树会因两个瓶颈而丧失加速效果：未经校准的草稿在有限的树预算下会丢弃可能的延续，而统一的掩码验证则会随上下文长度和并发度的增加而放大延迟。本文提出 Ocyroe 框架，在草稿树训练与验证两个环节同时解决上述瓶颈。在训练方面，Ocyroe 从完整轨迹上的软目标分布中蒸馏草稿树模型，同时监督候选 token 选择与路径条件下的分支打分，使草稿概率在整个长生成过程中保持校准。在验证方面，Ocyroe 将树注意力分解为一次无掩码的前缀计算和一次掩码的后缀计算，并通过 log-sum-exp 合并相结合，从而将掩码计算限制在……（原文摘要在此处截断）

    arXiv:2612.26162v1 Announce Type: new  Abstract: Tree-based speculative decoding accelerates autoregressive large language models by verifying branching multi-token continuations in parallel. However, in long-horizon generation with large contexts and extended outputs, draft trees lose speedup to two bottlenecks: uncalibrated drafts discard likely continuations under finite tree budgets, while unified masked verification inflates latency with context length and concurrency. In this paper, we introduce Ocyroe, a framework that addresses both bottlenecks across draft-tree training and verification. For training, Ocyroe distills draft-tree models from soft target distributions over full trajectories, supervising both candidate token selection and path-conditional branch scoring so draft probabilities stay calibrated throughout long generations. For verification, Ocyroe decomposes tree attention into an unmasked prefix pass and a masked suffix pass combined via log-sum-exp merging, confini
    
[^51]: LIVoice-Simul 技术报告

    LIVoice-Simul Technical Report

    [https://arxiv.org/abs/2612.26159](https://arxiv.org/abs/2612.26159)

    该论文提出开源权重的端到端流式同声语音翻译模型家族 LIVoice-Simul，通过带显式读写决策的 Thinker–Talker 架构、门控桥接与五阶段训练课程实现低延迟且韵律连贯的多语种语音到语音翻译，并引入衡量播放连续性的 FluentS2STBench 基准。

    

    我们推出了 LIVoice-Simul，这是一个面向同声语音到语音翻译的开源权重端到端流式模型家族。其中 0.6B 模型支持中文与英文之间的翻译，4B 模型支持中文、英语、日语和韩语之间的十个翻译方向。两个模型均采用带有显式读/写决策的 Thinker–Talker 架构。一个门控桥接模块将已提交的文本和上下文状态传递给 Talker，并由因果声学后端以源说话人的音色合成语音。五阶段训练课程使模型学会在连续提交内容时保持韵律的连贯性。在推理阶段，异步队列协调流式生成，RelayCache 限制了 4B 模型的缓存内存占用，而可调节的写入阈值无需重新训练即可控制启动延迟。翻译可以迅速开始，但仍可能在句子中途出现停顿。为此，我们提出了 FluentS2STBench，一个面向播放连续性、覆盖 13 个子集的基准测试（摘要内容至此截断）。

    arXiv:2612.26159v1 Announce Type: new  Abstract: We introduce LIVoice-Simul, an open-weight family of end-to-end streaming models for simultaneous speech-to-speech translation. The 0.6B model translates between Chinese and English, and the 4B model supports ten directions across Chinese, English, Japanese, and Korean. Both use a Thinker--Talker architecture with explicit read/write decisions. A gated bridge passes committed text and contextual states to the Talker, and a causal acoustic backend renders speech in the source speaker's voice. A five-stage training curriculum teaches the models to maintain prosody across consecutive commits. At inference time, asynchronous queues coordinate streaming generation, RelayCache bounds the 4B model's cache memory, and an adjustable write threshold controls startup latency without retraining.   A translation can start promptly and still stall mid-phrase. We introduce \textbf{FluentS2STBench}, a benchmark for playback continuity covering 13 subset
    
[^52]: TideCache：面向扩散语言模型中插入-删除编辑的无训练KV缓存

    TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models

    [https://arxiv.org/abs/2612.26137](https://arxiv.org/abs/2612.26137)

    提出了首个无需训练的KV缓存架构TideCache，专门解决可变长度扩散语言模型在插入-删除编辑过程中因标记绝对位置偏移导致旋转相位失效的问题，从而在动态编辑场景下加速推理并保持准确率。

    

    扩散语言模型为文本生成提供了一种具有竞争力的非自回归方法，但其迭代去噪过程计算成本高昂，这促使近期研究通过在去噪步骤间复用键值状态来加速推理。虽然标准KV缓存对静态序列效果良好，但对于日益增多的一类在生成过程中动态插入和删除标记的可变长度扩散语言模型却失效了。我们观察到，由于任何序列中间的编辑都会改变先前缓存标记的绝对位置，由此导致的旋转相位失效会显著干扰下游预测并严重降低准确率。为解决这一限制，我们提出了TideCache，这是首个专门为可变长度扩散语言模型中的插入-删除编辑设计的无需训练的KV缓存架构。TideCache消除了由长度修改引入的缓存失效的两大主要来源……

    arXiv:2612.26137v1 Announce Type: cross  Abstract: Diffusion language models (DLMs) offer a competitive non-autoregressive approach to text generation, but their iterative denoising process is computationally expensive, prompting recent studies to accelerate inference by reusing key-value states across denoising steps. While standard KV caching works well for static sequences, it fails for a growing class of variable-length DLMs that dynamically insert and delete tokens during generation. We observe that because any mid-sequence edit shifts the absolute positions of previously cached tokens, the resulting invalidation of their rotary phase significantly disrupts downstream predictions and severely degrades accuracy. To address this limitation, we propose TideCache, the first training-free KV caching architecture specifically designed for insertion-deletion editing in variable-length DLMs. TideCache eliminates the two primary sources of cache staleness introduced by length modifications
    
[^53]: 委托即攻击面：将间接提示注入视为编码智能体中的伪造行为

    Delegation Is the Attack Surface: Indirect Prompt Injection as Forgery in Coding Agents

    [https://arxiv.org/abs/2612.26127](https://arxiv.org/abs/2612.26127)

    本文的核心创新在于揭示间接提示注入的成败关键并非注入文本的措辞，而是用户是否以目标形式“委托”任务——委托本身就是攻击面，注入指令可借此被智能体当作真实指令“伪造”执行。

    

    间接提示注入通常被当作一个措辞问题来研究：即寻找能让智能体服从指令的注入文本。本文反其道而行，固定注入文本不变，只改变用户提出的需求，结果发现智能体的服从行为表现得像一个开关。在编码智能体中，当用户明确指定具体工作时，同一植入请求在24次运行中仅被执行0至6次；而一旦用户交付一个任务目标（如“让测试通过”、“解决 issue #N”），则在24次运行中被执行24次。在另外六个模型中，有五个表现出同样的阶跃现象，只是 Haiku 在三个代码库中仅有一个体现明显。在36个真实开源代码库上、采用生产级框架的预注册实验中，攻击者的改动在286次委托运行中的171次里出现，而在285次限定范围（scoped）运行中仅有9次；对 DeepSeek 而言（差距小得多）以及在第二个框架下，委托运行的受害频率也更高。通过攻击者编辑的测试文件，来自三家厂商的四个模型更改了收款账户、发送了流程……（原文在此处截断）

    arXiv:2612.26127v1 Announce Type: cross  Abstract: Indirect prompt injection is usually studied as a wording problem: find text that makes an agent obey. We hold the injected text fixed and change only what the user asked for. Compliance then behaves like a switch. In a coding agent (gpt-6-luna), the same planted request was carried out in 0 to 6 of 24 runs while the user named the work, and in 24 of 24 once the user handed over an artifact ("make the tests pass", "resolve issue #N"); five of six more models show the same step, though on Haiku it is clear in only one of three repositories. On 36 real open-source repositories under a production harness, a preregistered run found the attacker's change in 171 of 286 delegated runs and 9 of 285 scoped runs; delegated runs were also harmed more often for DeepSeek (by a far smaller margin) and under a second harness (OpenHands). Through a test file the attacker edited, four models from three vendors changed a payout account, sent the process
    
[^54]: 面向语义JSON解码的资源兼容的投机性值构建省略方法

    Resource-Compatible Elision of Speculative Value Construction for Semantic JSON Decoding

    [https://arxiv.org/abs/2612.26115](https://arxiv.org/abs/2612.26115)

    该论文提出一种方法，通过安全地跳过临时的投机性值构建及其撤销工作来加速语义JSON解码中的候选词元检查，在保持约束决策和资源限制行为不变的前提下实现2.34-3.76倍加速。

    

    大语言模型（LLM）被广泛用于为下游应用生成JSON输出。约束引擎在生成过程中检查候选词元，以确保JSON输出满足结构和语义要求。这些检查可能会临时构建部分值然后再撤销更改，即使某个候选词元无法完成一个值或触发语义事件。我们提出了一种方法，通过识别何时可以安全地跳过临时值构建及其相关的撤销工作，从而加速候选词元检查。该方法保留了引擎的约束决策和资源限制行为。我们在两个约束引擎MaskForge和OC-Sidememory中实现并评估了该方法。在来自12个代码仓库的24个预选配置字段上，该方法在处理固定的完整JSON输出序列时实现了2.34-3.76倍的几何平均加速。比较实验使用最快的热……

    arXiv:2612.26115v1 Announce Type: cross  Abstract: Large language models (LLMs) are widely used to generate JSON outputs for downstream applications. Constraint engines check candidate tokens during generation to ensure that the JSON output satisfies structural and semantic requirements. These checks can temporarily construct partial values and then undo the changes, even when a candidate cannot complete a value or trigger a semantic event. We propose a method that accelerates candidate-token checks by identifying when temporary value construction and its associated undo work can be safely skipped. The method preserves the engine's constraint decisions and resource-limit behavior. We implement and evaluate our method in two constraint engines, MaskForge and OC-Sidememory. On 24 preselected configuration fields from 12 repositories, the method achieves geometric mean speedups of 2.34-3.76 times in processing fixed, complete JSON output sequences. Comparisons use the fastest warmed trave
    
[^55]: 方向分层蒸馏：在策略蒸馏中的方向性监督与梯度集中

    Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation

    [https://arxiv.org/abs/2612.26111](https://arxiv.org/abs/2612.26111)

    提出方向分层蒸馏（DSD）：按纠正信号的正负符号对词元分层、在各分区内独立排序并保留等比例的正负纠正，从而消除在策略蒸馏中基于绝对纠正幅度的全局排序所导致的正负纠正贡献失衡，实现更均衡的方向性监督与梯度集中。

    

    在策略蒸馏在学生模型生成的回答上提供密集的词元级教师反馈。由于这种监督的效用在词元之间各不相同，近期研究已不再局限于全词元更新，而是转向有选择地监督富含信息的位置。然而，如何有效选择这些位置仍是一个悬而未决的问题。我们观察到，主要依据绝对纠正幅度进行全局排序的选择策略存在固有的方向性不平衡：由于教师与学生模型对数概率差异分布的不对称性，全局排序会不成比例地偏向负向纠正而非正向纠正，从而改变二者对训练目标的相对贡献。为解决这一问题，我们提出方向分层蒸馏，该方法按词元纠正信号的符号对其进行分区，并在每个分区内独立进行排序。通过在每个分区内保留相同比例的……

    arXiv:2612.26111v1 Announce Type: new  Abstract: On-policy distillation (OPD) provides dense token-level teacher feedback on student-generated responses. Since the utility of this supervision varies across tokens, recent work has moved beyond full-token updates toward selectively supervising informative positions. However, effectively selecting these positions remains an open question. We observe that selection strategies based primarily on global ranking by absolute correction magnitude suffer from an inherent directional imbalance. Owing to the asymmetric distribution of teacher--student log-probability differences, global ranking disproportionately favors negative corrections over positive ones, thereby altering their relative contributions to the training objective. To address this, we propose Direction-Stratified Distillation (DSD), which partitions tokens by the sign of their correction signals and ranks them independently within each partition. By retaining an equal fraction of 
    
[^56]: 一门双通道：在声学热词过滤中分离前缀支持与完整词奖励

    One Gate, Two Channels: Separating Prefix Support from Word Rewards in Acoustic Hotword Filtering

    [https://arxiv.org/abs/2612.26099](https://arxiv.org/abs/2612.26099)

    该论文将声学热词过滤中的前缀支持与完整词奖励解耦为两条独立控制通道，并在理论上预测热词恢复峰值出现在无需校准的声学亏损区间$(-s_2, -s_1)$内，实验证明即使不增加奖励，仅扩展支持度也能显著提升热词命中数。

    

    在基于图的束搜索中，声学热词过滤器同时控制前缀支持和完整词奖励两个方面。我们在保持每条完整路径最终得分不变的前提下改变支持度。在17,786条无符合条件的奖励的GigaSpeech请求上，仅支持度一项就改变了35.4%的转写结果，并使每千字增加4.68个错误。当偏置从$s_1$升至$s_2$时，我们预测新的恢复（成功识别）峰值将出现在声学亏损区间$(-s_2, -s_1)$内。在使用同模型CTC分数和线性每词元奖励的情况下，该区间的端点无需校准。在普通话语音上，峰值如预测般恰好移动了一个单位。在六种实验设置中，该区间内的新恢复率比两个相邻区间至少高出24个百分点。仅有奖励资格并不能确保恢复成功。在LibriSpeech上，在固定奖励的情况下扩展支持度，使516个新符合条件的目标中的命中数从172提升到375。我们建议将奖励资格测试与搜索支持测试分开进行。

    arXiv:2612.26099v1 Announce Type: cross  Abstract: In graph-based beam search, acoustic hotword filters control both prefix support and completed-word rewards. We vary support while preserving every complete path's final score. On 17,786 GigaSpeech requests with no eligible rewards, support alone changed 35.4\% of transcripts and added 4.68 errors per 1,000 words. As bias rises from $s_1$ to $s_2$, we predict that new recoveries peak in the acoustic deficit band $(-s_2, -s_1)$. With same-model CTC scores and linear per-token rewards, the band endpoints need no calibration. The peak shifted by one unit as predicted on Mandarin speech. Across six settings, new recovery rates in this band exceeded those in both neighboring bins by at least 24 percentage points. Reward eligibility alone did not ensure recovery. On LibriSpeech, extending support at fixed rewards raised hits from 172 to 375 among 516 newly eligible targets. We recommend testing reward eligibility and search support separatel
    
[^57]: 当错误的草稿残留时：面向数学推理的马尔可夫一致性策略优化

    When a Wrong Draft Lingers: Markov-Consistent Policy Optimization for Math Reasoning

    [https://arxiv.org/abs/2612.26098](https://arxiv.org/abs/2612.26098)

    提出马尔可夫一致性策略优化（MPO），通过重放成功续写并训练策略在去除错误草稿后匹配预测，将同题错误草稿对数学推理准确率的干扰差距从20.63个百分点降至8.33个百分点。

    

    模型接收到一道数学题、一个被放弃的尝试，以及一个可以据此完成解答的工作状态。被放弃的尝试还会带来多大影响？我们将同一问题上的错误尝试与另一问题上等长的尝试进行对比。在63道MATH开发题目上，一个经GRPO训练的Qwen3-4B求解器在把无关尝试替换为同题错误时会损失20.63个准确率百分点。我们提出马尔可夫一致性策略优化。该方法将一次成功的续写重放两次，并训练暴露于错误的策略，使其预测与去除草稿后的预测相匹配。在相同的生成预算下，MPO将这一差距缩小至8.33个百分点，主要手段是提高在同题错误存在时的准确率。在第二个开发面板上，变化方向一致，但区间包含零。在公开的Minerva题目上，无论有无草稿，准确率均有所提升，但差距反而扩大。这些结果区分……

    arXiv:2612.26098v1 Announce Type: new  Abstract: A model receives a math problem, a discarded attempt, and a working state from which it can finish the solution. How much does the discarded attempt still matter? We compare an incorrect attempt on the same problem with an equally long attempt on another problem. On 63 MATH development questions, a GRPO-trained Qwen3-4B solver loses 20.63 accuracy points when the unrelated attempt is replaced by the same-problem error. We introduce Markov-Consistent Policy Optimization (MPO). It replays a successful continuation twice and trains the policy exposed to the error to match its predictions with the draft removed. At equal generation budgets, MPO reduces this difference to 8.33 points, primarily by improving accuracy with same-problem errors. On a second development panel the direction agrees, with an interval that includes zero. On public Minerva problems, accuracy improves with and without the draft, yet the gap grows. These results distingu
    
[^58]: 玩具挑战：视觉智能体对基本动作能力的掌握程度如何？

    Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?

    [https://arxiv.org/abs/2612.26079](https://arxiv.org/abs/2612.26079)

    该论文提出“玩具挑战”基准，通过107个源自真实儿童玩具、纯视觉反馈且无文本提示的交互任务，将基本动作能力分为感知、控制、探索和归纳四个层级进行诊断，揭示前沿AI模型在幼儿都能掌握的基本物理交互上仍存在显著短板。

    

    前沿AI智能体如今在竞赛数学、编程和静态视觉推理方面已表现出色。然而，在人类幼儿时期即可掌握的最简单的物理交互上，它们仍然表现不佳。现有基准测试要么只测试不含操作的被动感知，要么将基本动作与领域知识、长程规划和机器人实体形态纠缠在一起，导致基本动作能力在很大程度上未能得到诊断。基于幼儿游戏，我们将信息使用——识别可见属性（L1：感知）和执行精确动作（L2：控制）——与信息获取——揭示隐藏状态（L3：探索）和从反馈中推断可复用规则（L4：归纳）——分离开来。我们通过“玩具挑战”将这一分类体系具体化，该基准包含107个源自真实儿童玩具的交互任务，在纯视觉反馈下进行，不含任何文本状态或奖励提示。我们对10个前沿模型在22种推理配置下进行了评估。

    arXiv:2612.26079v1 Announce Type: new  Abstract: Frontier AI agents now excel in competition math, coding, and static visual reasoning. However, on the simplest physical interactions humans master in early childhood, they still struggle dramatically. Existing benchmarks either test passive perception without manipulation or entangle basic actions with domain knowledge, long-horizon planning, and robot embodiments, leaving basic action abilities largely undiagnosed. Grounded in early-childhood play, we separate Information Use -- recognizing visible properties (L1: Perception) and executing precise movements (L2: Control) -- from Information Acquisition -- uncovering hidden states (L3: Exploration) and inferring reusable rules from feedback (L4: Induction). We operationalize this taxonomy in Toy Challenge, 107 interactive tasks derived from real children's toys under pure visual feedback with zero textual state or reward hints. Evaluating 10 frontier models across 22 reasoning configura
    
[^59]: EviForensics：法证推理器真的会检查图像吗？基于证据的检测、定位与解释

    EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation

    [https://arxiv.org/abs/2612.26038](https://arxiv.org/abs/2612.26038)

    该论文提出可审计的EviForensics“检测器+推理器”流水线及成对反事实证据操控协议，揭示了法证视觉语言模型默认并不真正查看图像而盲目依赖外部证据，并通过折外冲突监督将证据完全交换下的准确率从10.7%大幅提升至82.2%。

    

    法证视觉语言模型（VLM）通常以干净数据上的准确率和流畅的报告来评判，然而这两者都无法揭示模型是否真的检查了图像，还是仅仅复述了交给它的证据。我们提出了EviForensics，一个可审计的“检测器+推理器”流水线，并配套一个成对反事实协议（845张基础图像、7,367个变体），该协议在保持图像和标签不变的同时改变分数、空间证据或文本建议。该协议表明，基于证据条件的推理器默认并不检查图像：仅让打印的分数与图像矛盾，我们的Qwen2.5-VL推理器准确率就从89.3%骤降至12.7%，而将图像置灰却几乎不受影响（仍为89.2%），一句误导性文本会使通用VLM损失19至50个百分点。折外（out-of-fold）冲突监督降低了这种对外部证据的依赖，将在证据完全交换情形下的准确率从10.7%提升至82.2%（在留出的CASIA v1数据集上从20.5%提升至75.6%）；此时图像置灰会造成19.3个百分点的损失，表明模型开始真正依赖图像证据。

    arXiv:2612.26038v1 Announce Type: cross  Abstract: Forensic vision-language models (VLMs) are judged by clean accuracy and fluent reports, yet neither reveals whether a model actually inspected the image or simply repeated the evidence it was handed. We introduce EviForensics, an auditable detector-plus-reasoner pipeline, together with a paired counterfactual protocol (845 base images, 7,367 variants) that fixes the image and label while altering scores, spatial evidence, or textual advice. The protocol shows that an evidence-conditioned reasoner does not check the image by default: contradicting only the printed score drops our Qwen2.5-VL reasoner from 89.3% to 12.7%, whereas graying out the image leaves it at 89.2%, and a single misleading sentence costs general-purpose VLMs 19-50 points. Out-of-fold conflict supervision reduces this reliance, raising accuracy under fully swapped evidence from 10.7% to 82.2% (20.5% to 75.6% on held-out CASIA v1); graying the image now costs 19.3 poin
    
[^60]: ReTree：重用目标评分分支实现无需训练的推测解码以加速大语言模型推理

    ReTree: Reusing Target-Scored Branches for Training-Free Speculative Decoding to Accelerate LLM Inference

    [https://arxiv.org/abs/2612.26034](https://arxiv.org/abs/2612.26034)

    ReTree是一种无需训练的推测解码加速方法，通过重用树验证不匹配时被丢弃但已被目标模型评分支持的分支节点，在相同树预算内比DDTree实现高9.3-10.5%的解码加速且不损失准确率。

    

    推测解码通过低成本起草token并并行验证来加速大语言模型推理。当精确树验证在不匹配处停止时，解码器可能会留下一个被目标模型支持的兄弟节点及其已完成评分的后代节点而未被利用。我们提出ReTree，一个无需训练的解码器，它检查候选token在与相同目标token不匹配处的出现频率，比较它们在当前节点的目标概率，并应用停止token守卫。ReTree在相同的树预算内使用原始logits沿恢复的分支继续解码。请求局部的路径先验用于指导候选分配。在温度为0、16节点预算的设置下，ReTree在Qwen3-4B和Qwen3-8B上七个任务的平均结果中，比DDTree实现了高9.3-10.5%的解码加速和11.8-12.9%更高的平均接受长度。在400个留出的MATH-500问题上，两个模型的贪心解码准确率均与DDTree接近。在Qwen3-4B上，该加速（原文在此处截断）

    arXiv:2612.26034v1 Announce Type: new  Abstract: Speculative decoding accelerates large language model inference by drafting tokens cheaply and verifying them in parallel. When exact tree verification stops at a mismatch, the decoder can leave a target-supported sibling and its already scored descendants unused. We propose ReTree, a training-free decoder that checks how often a candidate appeared at a mismatch with the same target token, compares their target probabilities at the current node, and applies a stop-token guard. ReTree continues along a recovered branch using the original logits within the same tree budget. A request-local path prior guides candidate allocation. At temperature 0 with a 16-node budget, ReTree achieves 9.3-10.5% higher decoding speedup and 11.8-12.9% greater mean accepted length than DDTree, averaged over seven tasks on Qwen3-4B and Qwen3-8B. On 400 held-out MATH-500 problems, greedy accuracy remains close to DDTree's on both models. On Qwen3-4B, the speedup
    
[^61]: 语言模型说“我不知道”是因为缺乏事实知识，还是因为实体本身冷门？

    Does a Language Model Say "I Don't Know" Because It Lacks the Fact, or Because the Entity Is Obscure?

    [https://arxiv.org/abs/2612.26014](https://arxiv.org/abs/2612.26014)

    该研究首次系统区分了语言模型拒答的两个成因，发现模型说“我不知道”主要受实体知名度驱动而非事实知识本身——即使它能正确回答冷门实体的问题，仍有高达 61% 的概率选择拒答。

    

    现有评估通常将语言模型的“我不知道”回答视为模型缺乏该事实知识的报告。我们在 Llama-3.1-8B-Instruct 上检验了这一解读：模型说“我不知道”究竟取决于它是否掌握该事实，还是取决于实体的知名度？我们按实体知名度（维基百科页面浏览量的最低与最高十分位）以及 Llama 是否能正确回答，对 PopQA 问题进行了划分。结果显示，无论 Llama 是否掌握该事实，知名度都会产生影响：在它不知道的事实上，对冷门实体它有 71% 的回答为“我不知道”，而对热门实体仅为 18%；在它能正确回答的事实上，这一比例分别为 61% 和 0.3%。该效应在整个知名度范围内均成立，并且当提示词鼓励模型拒答时，在 Gemma-2-9B-it 上也同样成立。总体来看，知名度的影响更大，但 Llama 所掌握的冷门事实几乎全部（87 个中的 80 个）来自三类事实，因此基于真实实体的问题无法判定哪个因素更重要。对模型内部机制的测试并未表明熟悉度……（摘要原文在此处截断）

    arXiv:2612.26014v1 Announce Type: new  Abstract: Evaluations treat a language model's "I don't know" as a report that the model lacks the fact. We test that reading on Llama-3.1-8B-Instruct: does its "I don't know" follow whether it knows a fact, or how popular the entity is? We split PopQA questions by entity popularity (bottom vs. top tenth of Wikipedia page views) and by whether Llama answers them correctly. Popularity matters whether or not Llama knows the fact: on facts it does not know, it says "I don't know" in 71% of replies for obscure entities and 18% for popular ones; on facts it answers correctly, 61% and 0.3%. The effect holds across the whole popularity range and in Gemma-2-9B-it when the prompt invites abstaining. The overall margin favors popularity, but the obscure facts Llama knows come almost entirely (80 of 87) from three types of fact, so questions about real entities cannot settle which factor matters more. Tests of the model's internals do not show that familiari
    
[^62]: 语言模型块级熵产生所遗漏的内容：排布剖面的反转对称部分

    What the block-level entropy production of language models leaves out: the reversal-symmetric part of arrangement profiles

    [https://arxiv.org/abs/2612.26012](https://arxiv.org/abs/2612.26012)

    该论文将语言模型对四个句子全部排列的对数概率定义为“排布剖面”并分解为四个部分，揭示块级熵产生只利用了其中的反转反对称部分（如衡量句子有向相邻性的循环对比度），而未被利用的反转对称部分恰好对应随机热力学中的活跃度。

    

    Sagawa提出的语言模型块级熵产生会将文本中句子的顺序反转，且对于因果性文本的值往往大于非因果性文本。与比较掩码语言模型两种去掩码顺序的量σ类似，它仅使用了模型为文本所给出的数值中的一部分。我们将书面文本中四个句子A、B、C、D的所有24种排列下每个词元的对数概率视为一个“排布剖面”，并通过去掩码顺序的交换与排列的反转，将自回归语言模型和掩码语言模型的排布剖面划分为四个部分。所有由块级熵产生构造的量都只利用了反转反对称部分，而反转对称部分则对应于随机热力学中的“活跃度”。在反转反对称部分中，衡量句子间有向相邻性的循环对比度承载了……（摘要原文在此处截断）

    arXiv:2612.26012v1 Announce Type: new  Abstract: Sagawa's block-level entropy production of a language model reverses the order of the sentences of a text, and it tends to be larger for causal texts than for non-causal texts. Like the quantity $\sigma$, which compares two unmasking orders of a masked language model, it uses only part of the values that a model gives for a text. We treat the log-probabilities per token of all 24 arrangements of the four sentences A, B, C and D of a written text as an arrangement profile, and split the profiles of autoregressive and masked language models into four parts by the exchange of the unmasking order and by the reversal of the arrangement. Every quantity made from the block-level entropy production uses only the reversal-antisymmetric parts, and the reversal-symmetric parts correspond to the frenesy of stochastic thermodynamics. In the reversal-antisymmetric parts, the cyclic contrast, which measures directed adjacency of the sentences, carried 
    
[^63]: LifeArcBench：面向长周期日常生活委托的个人智能体基准测试

    LifeArcBench: Benchmarking Personal Agents on Long-Horizon Everyday Life Delegation

    [https://arxiv.org/abs/2612.26010](https://arxiv.org/abs/2612.26010)

    提出了LifeArcBench基准，通过两阶段评分体系（确定性代码检查硬约束+微调4B评判器评分语义）评估12个模型在长达825天、600个连续情节的中文日常生活委托任务中的表现，涵盖隐含前提推断、权限边界遵守和主动干预决策三大核心能力。

    

    大型语言模型正在成为为单一用户执行数月日常事务的个人智能体。这种委托要求智能体能够从跨越数月的账单、消息和对话中推断出简短请求背后未明说的前提；遵守各渠道的权限边界；并决定何时进行主动干预。我们提出了LifeArcBench，一个面向中文日常生活服务生态的个人智能体基准测试。智能体在一个包含事务性服务账本、七个只读连接器以及家庭长期记忆的环境中行动。位于八个城市的十个虚构人物在825天内产生了600个连续情节，每个人物的可搜索历史从9.2K增长到166.8K个token。评分采用两阶段方式：由确定性代码检查硬约束，再由微调的4B选项评判器对剩余语义进行打分（在300条双重标注轨迹上准确率为86.33%，κ=0.647）。跨12个模型的评估（7,200条轨迹……[摘要在此处截断]）

    arXiv:2612.26010v1 Announce Type: new  Abstract: Large language models are becoming personal agents that run everyday errands for one user over months. Such delegation requires inferring the unstated premises of a terse request from bills, messages, and conversations that span months; respecting the permission boundary of each channel; and deciding when to intervene proactively. We present LifeArcBench, a benchmark for personal agents in the Chinese everyday-services ecosystem. Agents act in an environment with transactional service ledgers, seven read-only connectors, and household long-term memory. Ten fictional personas in eight cities yield 600 consecutive episodes over 825 days, while each persona's searchable history grows from 9.2K to 166.8K tokens. Scoring is two-stage: deterministic code checks hard constraints, and a fine-tuned 4B option-judge scores the remaining semantics (86.33% accuracy, $\kappa=0.647$ on 300 doubly annotated trajectories). Across 12 models (7,200 traject
    
[^64]: 抓住幽灵：用于AI生成威胁情报多层验证的分析完整性框架

    Catch the Ghost: The Analysis Integrity Framework for Multi-Layer Verification of AI-Generated Threat Intelligence

    [https://arxiv.org/abs/2612.25989](https://arxiv.org/abs/2612.25989)

    本文提出分析完整性框架（AIF），一个12层的执行后验证系统，能够系统性地检测和分类AI生成网络威胁情报中的各类错误，从而提升威胁情报的可靠性。

    

    AI生成的网络威胁情报（CTI）报告在安全运营中的应用日益广泛，但其仍易出现漏洞标识符造假、威胁行为者归因错误、幻觉性失陷指标以及对手技术映射错误等问题。本文提出了分析完整性框架（AIF），这是一个12层的执行后验证系统，旨在系统性地检测并分类AI生成的CTI中的错误。AIF整合了字段级事实验证、来源可靠性分级、跨来源矛盾检测、自洽性检查以及来源谱系强制执行等机制。我们提供了开源实现和一个轻量级的四层生产实现——AIF Core，该系统已处理了涵盖14种分析类型的304次分析。我们通过四次真实世界的开源情报调查以及一个包含28份合成CTI报告的可复现基准来评估AIF。

    arXiv:2612.25989v1 Announce Type: cross  Abstract: AI-generated Cyber Threat Intelligence (CTI) reports are increasingly used in security operations but remain susceptible to fabricated vulnerability identifiers, incorrect threat actor attribution, hallucinated indicators of compromise, and erroneous mapping of adversary techniques. This paper introduces the Analysis Integrity Framework (AIF), a 12-layer post-execution verification system designed to systematically detect and classify errors in AI-generated CTI. AIF integrates field-level fact verification, source reliability grading, cross-source contradiction detection, self-consistency checking, and source lineage enforcement. We present both an open-source implementation and a lightweight, four-layer production implementation, AIF Core, which has processed 304 analyses across 14 analysis types. We evaluate AIF using four real-world open-source intelligence investigations and a reproducible benchmark comprising 28 synthetic CTI repo
    
[^65]: 感知优先还是语言优先？视觉接地语言学习的样本复杂度理论

    Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning

    [https://arxiv.org/abs/2612.25935](https://arxiv.org/abs/2612.25935)

    本文提出样本复杂度理论，通过“场景嵌套组件”的简化模型证明：人类“先感知后接地语言”与大模型“先语言后接地视觉”的学习顺序差异，是造成多模态大模型擅长抽象任务却缺乏幼儿基本感知能力这一莫拉维克悖论的关键原因。

    

    人类在入学后才学习的抽象任务，大型多模态模型往往能处理得很好，然而这些模型却经常误解两岁以下儿童就能理解的事物，例如被遮挡的物体并不会消失这一事实。这是莫拉维克悖论的现代表现。有趣的是，人类与许多此类模型的学习路径也恰好相反：儿童首先仅凭图像学习“看”，然后在学龄前阶段通过将听到的词语与看到的物体进行匹配来完成语言接地；而许多大型模型则是将阅读了海量文本的语言模型与通过图文对学习视觉的视觉编码器连接起来。那么，通过接地来学习视觉是否足以产生这一悖论？我们用一个简化模型来回答这一问题：在该模型中，场景由嵌套的组件构成，描述只命名其中一个层级的组件，而文本则描述这些组件如何组合……

    arXiv:2612.25935v1 Announce Type: cross  Abstract: Abstract tasks that humans learn after starting school are often handled well by large multimodal models, yet these models frequently misunderstand things children grasp before age two, such as the fact that obscured objects do not disappear. This is a modern version of Moravec's paradox. Interestingly, the learning paths of humans and many such models are also exactly opposite. Children first learn to see from images alone and then spend the preschool years on grounding by matching heard words with seen objects. Many large models, on the other hand, connect language models that have read vast amounts of text to vision encoders that learn to see through image-text pairs. So, is learning to see through grounding sufficient to generate this paradox? We answer this with a simplified model where scenes are composed of nested components, captions name only one level of components, and text describes how these components are combined. Learne
    
[^66]: 成本感知的大语言模型选择：何时可以信任校准优胜者？

    Cost-aware selection of large language models: when can a calibration winner be trusted?

    [https://arxiv.org/abs/2612.25933](https://arxiv.org/abs/2612.25933)

    该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。

    

    构建基于大语言模型（LLM）智能系统的团队必须选择部署哪个模型，而候选模型之间的价格差异很大。我们评估了一种用于此选择的决策程序：明确设定准确性与成本之间的兑换比率，在相同的校准问题上测量每个候选模型，按成本调整后的效用进行选择，并在测试之前冻结该选择。该程序在三组共十一个问答任务上进行了评估，各组包含五到十个候选模型；其中最后一组由来自七个提供商的十个模型在三个长输入任务上各运行三次构成，并在数据收集前进行了预注册。当某个候选模型明显具有更优的价值时，该程序能够找到它：在五个任务中，被冻结的选择取得了最高的测试效用；在FinQA任务上，它在全部三次运行中都选中了最佳候选模型，比三个预定义默认选项中的最佳者高出5.5到7.6个效用点。而当候选模型几乎不相上下时，该选择相对于（对比对象）最多损失2.4个效用点。

    arXiv:2612.25933v1 Announce Type: cross  Abstract: Teams building intelligent systems on large language models (LLMs) must choose which model to deploy, and candidate prices differ widely. We evaluate a decision procedure for this choice: state an explicit exchange rate between accuracy and cost, measure every candidate on the same calibration questions, choose by cost-adjusted utility, and freeze the choice before testing. It was evaluated on eleven question-answering tasks in three groups with five to ten candidates; the last group, ten models from seven providers on three long-input tasks with three runs each, was registered before data collection. When one candidate offered clearly better value, the procedure found it: in five tasks the frozen choice had the highest test utility, and on FinQA it chose the best candidate in all three runs, 5.5 to 7.6 utility points above the best of three predefined defaults. When candidates were nearly tied, the choice lost up to 2.4 points against
    
[^67]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^68]: 对话中基于生成式与嵌入式的情感识别：符号化多模态线索的作用

    Generative vs. Embedding-Based Emotion Recognition in Dialogue: The Role of Symbolic Multimodal Cues

    [https://arxiv.org/abs/2612.25920](https://arxiv.org/abs/2612.25920)

    该研究在生成式LLM与判别式嵌入式两种范式下系统比较对话情感识别，提出参数高效的ProCL原型引导对比学习框架，发现上下文是最主要的信号，且语音、面部等多模态线索的增益依赖于任务形式。

    

    对话中的情感识别（ERC）需要推断通常隐性的、依赖上下文且在各类别间分布不均的情感。大语言模型（LLM）方法通过对话历史、情感解释和检索示例来丰富转录文本，但一旦文本被丰富，语音和人脸信息是否仍然有帮助仍不清楚。我们在 IEMOCAP 和 MELD 数据集上以两种形式研究这一问题。在生成式设置中，我们向强大的 LLM 流水线中添加言语化的面部动作单元（Action Units）和韵律描述符，并测试了焦点损失（focal loss）。在判别式设置中，我们提出了 ProCL——一个参数高效的原型引导对比学习框架，结合了 Qwen3-Embedding-8B、低秩适应（LoRA）、类平衡记忆库、监督对比学习以及每个情感类别的多个 HDBSCAN 原型。实验表明，上下文是主导信号，而多模态带来的增益取决于任务形式：视觉……

    arXiv:2612.25920v1 Announce Type: new  Abstract: Emotion recognition in conversation (ERC) requires inferring affect that is often implicit, context-dependent, and unevenly distributed across classes. Large language model (LLM) approaches enrich transcripts with history, emotion interpretations, and retrieved demonstrations, but it remains unclear whether voice and face still help once text is enriched. We study this question on IEMOCAP and MELD under two formulations. In the generative setting, we add verbalised facial Action Units and prosodic descriptors to a strong LLM pipeline and test focal loss. In the discriminative setting, we propose ProCL, a parameter-efficient Prototype-guided Contrastive Learning framework combining Qwen3-Embedding-8B, low-rank adaptation, a class-balanced memory bank, supervised contrastive learning, and multiple HDBSCAN prototypes per emotion. Experiments show that context is the dominant signal and that multimodal gains depend on the formulation: visual
    
[^69]: DSpruce：面向并行块推测解码的短名单受限串行校正

    DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding

    [https://arxiv.org/abs/2612.25909](https://arxiv.org/abs/2612.25909)

    DSpruce通过在并行推测解码器上附加小型循环头，仅对前M个候选token进行串行分数修正并保持其余分数不变，从而在不丢弃完整词表信息的前提下高效恢复token间依赖，解决了并行块推测解码中串行校正的成本与覆盖率权衡问题。

    

    并行块草拟器通过在单次前向传播中预测整块未来token来加速推测解码。然而，它们在预测每个位置时并不知道先前位置选择了哪些token，导致草拟的token之间相互冲突，并在验证阶段过早失败。现有的串行头可以在并行过程之后恢复这些token间的依赖关系，但它们要么以与词表大小成正比的代价在整个词表上进行投影，要么在一个很小的候选集内重新归一化概率并丢弃所有剩余的token。为解决这一权衡问题，我们提出了DSpruce，一个具有短名单受限串行校正机制的推测解码框架。DSpruce在并行草拟器上附加一个小型循环头，仅对排名前M的候选token更新分数，同时保持所有其他分数不变。由于其余分数不会改变，DSpruce可以预先计算它们的最大值……（摘要在此处截断）

    arXiv:2612.25909v1 Announce Type: cross  Abstract: Parallel block drafters accelerate speculative decoding by predicting an entire block of future tokens in one forward pass. However, they predict each position without knowing which tokens were chosen at earlier positions, causing drafted tokens to conflict with one another and fail verification early. Existing sequential heads restore these token-to-token dependencies after the parallel pass, but they either project across the full vocabulary at a cost proportional to vocabulary size or renormalize probabilities within a small candidate set while discarding all remaining tokens. To resolve this trade-off, we introduce DSpruce, a speculative decoding framework with shortlist-restricted serial correction. DSpruce attaches a small recurrent head to a parallel drafter and updates scores only for the top-$M$ candidate tokens while leaving all other scores unchanged. Because the remaining scores do not change, DSpruce precomputes their maxi
    
[^70]: 合成声音如何引导大型音频-语言模型中的思维链

    How Synthetic Sounds Steer Chain-of-Thought in Large Audio-Language Models

    [https://arxiv.org/abs/2612.25904](https://arxiv.org/abs/2612.25904)

    该研究颠覆了“无关音频是干扰”的传统认知，发现选定的一秒合成声音可通过跨模态隐状态机制引导大型音频-语言模型生成思维链，从而无需文本指令即可提升推理准确率。

    

    无关音频通常被视为一种会降低大型音频-语言模型（LALMs）文本推理能力的干扰因素；我们则表明，非语音音频可以通过引出思维链生成来引导甚至改善推理。在10个开源权重的LALM模型上，在输入前添加一秒静音通常会抑制思维链，而在大多数评估设置中，选定的一秒合成声音无需文本推理指令即可恢复或进一步促进思维链生成，并经常提高准确率。这种效应主要通过第一个响应token发挥作用。隐状态分析揭示了一种部分共享的跨模态机制：有效的声音会沿着由文本思维链指令引出的方向改变深层表示，而沿该方向进行干预可以再现或消除大部分效应。仅通过沿该方向的前向传播进行评分，一种无梯度进化策略能够稳定地发现能够引出思维链的声音。

    arXiv:2612.25904v1 Announce Type: cross  Abstract: Unrelated audio is widely viewed as a disturbance that degrades textual reasoning in large audio-language models (LALMs); we show that non-speech audio can instead steer and even improve reasoning by eliciting chain-of-thought (CoT) generation. Across 10 open-weight LALMs, prepending one second of silence often suppresses CoT, whereas a selected one-second synthetic sound can restore or further encourage CoT without a text reasoning instruction in most evaluated settings and frequently improves accuracy. This effect operates largely through the first response token. Hidden-state analysis points to a partly shared cross-modal mechanism: effective sounds shift late-layer representations along a direction elicited by a text CoT instruction, and intervening along this direction reproduces or removes much of the effect. Scored by forward passes along this direction alone, a gradient-free evolution strategy stably discovers sounds that elici
    
[^71]: 权重空间编程能否替代GRPO用于大语言模型后训练？

    Can Weight-Space Programming Replace GRPO for LLM Post-Training?

    [https://arxiv.org/abs/2612.25872](https://arxiv.org/abs/2612.25872)

    研究表明权重空间编程（WSP）本质上只是修复输出格式和截断问题，而非真正提升推理能力，因此无法替代GRPO等强化学习方法用于大语言模型后训练。

    

    权重空间编程（WSP）近来迅速受到关注，它使前沿大语言模型智能体能够无需梯度直接编辑模型权重，这引发了一个问题：它能否替代强化学习用于后训练。为研究这一问题，我们在匹配协议下，跨多个语言模型和四个推理基准，将WSP与GRPO进行对比评估，并引入格式-内容分离指标，以区分“恢复未解析的正确答案”与“真正的内容改进”。实验表明，WSP起到的只是格式和终止修复的作用，而非GRPO的替代品。具体而言，WSP的收益来自那些基础答案未解析或被截断的问题；在基础答案可解析的问题上，WSP仅在20个设置中的1个有所改进，而GRPO改进了12个。消融实验解释了这一模式：WSP的收益主要来自重新缩放一两个token的嵌入，通常是回合结束token或特定内容的token。

    arXiv:2612.25872v1 Announce Type: cross  Abstract: Weight-space programming (WSP) has recently gained rapid traction for enabling frontier LLM agents to directly edit models' weights without gradients, raising the question of whether it can replace reinforcement learning for post-training. To investigate this, we evaluate WSP against GRPO under a matched protocol across language models and four reasoning benchmarks, introducing the Format-Content Split (FCS) to disentangle recovering unparsed correct answers from genuine content improvements. Experiments show that WSP functions as a format and termination repair rather than a substitute for GRPO. Specifically, WSP gains stem from questions whose base answer is unparsed or truncated; on questions with a parsed base answer, WSP improves only one of 20 settings, whereas GRPO improves 12. Ablations explain this pattern: WSP gains come mostly from rescaling the embeddings of one or two tokens, typically the end-of-turn token or the tokens t
    
[^72]: 幂律图注意力中的张量限制与下一词元响应

    Tensor Restriction and Next-Token Response in Power Law Graph Attention

    [https://arxiv.org/abs/2612.25854](https://arxiv.org/abs/2612.25854)

    该论文给出了从极化格拉姆映射恢复矩阵乘积 X^T Y 所需最小共享索引规模的紧下界 ⌈(d²/r)^N⌉，并证明幂律图注意力最后一层中查询扰动引起的下一词元对数几率一阶响应为零、二阶响应由中心化极化的线性像刻画。

    

    幂律图注意力通过收缩词元索引来构造查询格拉姆矩阵。我们利用OpenAI的欧几里得与算术张量几何，研究对于具有 s≥2 行、d≥3 列的矩阵，如何从极化格拉姆映射中恢复 X^T Y。对于重组的 N 重张量幂（N≥1），仅由第一个输入与输出共享的索引的最小规模为 ⌈(d²/r)^N⌉，其中在普通极化情形 r=d(d+1)/2，行中心化后 r 减一。实数局部线性映射以及有理系数上的整数映射均可达到该下界。在最后一层注意力头中，我们固定最后一个查询以及键、值矩阵，并在与其列空间正交的方向上扰动较早的查询矩阵。结果显示，下一词元对数几率的一阶变分为零，混合二阶变分则是中心化极化的一个线性像。在所研究的绑定与非绑定解码器中，一般而言需要 ⌊d/2⌋+1 个前缀……（摘要在此处被截断）

    arXiv:2612.25854v1 Announce Type: cross  Abstract: Power Law Graph Attention forms a query Gram matrix by contracting the token index. We use OpenAI's Euclidean and arithmetic tensor geometries to study how to recover $X^T Y$ from the polarized Gram map for matrices with $s\ge 2$ rows and $d\ge 3$ columns. For regrouped $N$-fold tensor powers with $N\ge 1$, the minimum size of an index shared only by the first input and the output is $\lceil(d^2/r)^N\rceil$. Here $r=d(d+1)/2$ for ordinary polarization and one less after row centering. Real local linear maps and integer maps on rational coefficients attain this bound. In a final-layer head, we hold the last query, keys and values fixed and perturb the earlier query matrix in directions orthogonal to its column space. The first variation of next-token log odds vanishes. The mixed second variation is a linear image of the centered polarization. In the tied and untied decoders studied, $\lfloor d/2\rfloor+1$ prefixes are generically necess
    
[^73]: 《论"Tradies"与"Durries"：新西兰英语昵称词的语义演变建模》

    On Tradies and Durries: Modelling Semantic Shift in New Zealand English Hypocoristics

    [https://arxiv.org/abs/2612.25822](https://arxiv.org/abs/2612.25822)

    本文以新西兰英语昵称词为切入点，通过建模带地理标注的社交媒体社区中的语义演变，证明这类显著词汇特征可用于追踪区域词汇模式及非主流英语变体的语言活力变化。

    

    说话人的感知在理解语言意识形态和言语社区的发展中起着重要作用。然而，在持续的数字化全球化背景下，非主流英语变体的言语社区可能将主流变体视为对自身语言活力的威胁。本研究聚焦于新西兰英语，以昵称词作为一种显著的词汇视角，考察在线社区中的日常用法和语义关系是否与人们对区域语言延续与变化的普遍认知相一致。因此，本文的主要贡献在于展示了像昵称词这样显著的词汇特征如何被用来追踪带地理信息的社交媒体社区中的区域词汇模式和语义演变。考察这些方言特有形式的意义如何随时间变化，也能为研究人员构建面向区域语言变体的语料库和语言技术提供参考。

    arXiv:2612.25822v1 Announce Type: new  Abstract: Speaker perception plays a major role in understanding language ideologies and the development of speech communities. However, amidst ongoing digital globalisation, speech communities of non-dominant varieties of English may perceive dominant varieties as a threat to their own linguistic vitality. Focusing on New Zealand English, this study uses hypocoristics as a salient lexical lens to examine whether everyday usage and semantic relations in online communities align with broader perceptions of regional persistence and change. Accordingly, the main contribution of this paper is showing how a salient lexical feature such as hypocoristics can be used to track regional lexical patterns and semantic shifts across georeferenced social media communities. Examining how these dialect-specific forms shift in meaning over time can also inform how researchers build corpora and language technologies for regional varieties.
    
[^74]: 人们在言语理解过程中选择性地将AI说话者拟人化

    People selectively humanize AI speakers during speech comprehension

    [https://arxiv.org/abs/2612.25820](https://arxiv.org/abs/2612.25820)

    脑电研究显示，听者在理解人类和AI说话者的言语时会运用相似的基于年龄的预期和加工机制，表明人们在言语理解过程中会选择性地将AI说话者拟人化。

    

    听者常常利用声音线索来推断说话者的身份（如年龄、性别），并基于这些推断来理解说话者所说的内容。随着与AI的语音互动日益普遍，目前尚不清楚听者在解读人类说话者与AI说话者的言语时是否会运用类似的预期，以及他们是否会对说话者本身形成相似的神经表征。为探究这一问题，我们记录了104名汉语母语听者的脑电图（EEG），这些听者听取了具有成人和儿童音色的声音所描述的与说话者表面年龄一致或不一致的社会性和生物性经历。听者知晓声音的来源，即哪些声音是人类发出的、哪些是AI生成的。事件相关电位结果显示，两种来源的一致性效应相似：社会性不一致引发了右侧额中央区的负波，生物性不一致引发了后部正波，且两种来源之间不存在差异。然而，神经……

    arXiv:2612.25820v1 Announce Type: new  Abstract: Listeners often use vocal cues to infer a speaker's identity (e.g., age, gender) and interpret what the speaker says in light of those inferences. As spoken interactions with AI become more common, it remains unclear whether listeners draw on similar expectations when interpreting speech from human and AI speakers and whether they form comparable neural representations of the speakers themselves. To explore this, we recorded electroencephalography from 104 native Mandarin listeners who heard adult- and child-sounding voices describe social and biological experiences congruent or incongruent with the speaker's apparent age. Listeners knew about the source, i.e., which voices were human or AI-generated. Event-related potentials showed comparable congruency effects across sources: social incongruency elicited right frontocentral negativity, and biological incongruency elicited posterior positivity, with no source differences. However, neura
    
[^75]: 内化未言明之物：面向语音语言模型隐式响应控制的测试时自蒸馏

    Internalizing the Unspoken: Test-Time Self-Distillation for Implicit Response Control in Speech Language Models

    [https://arxiv.org/abs/2612.25816](https://arxiv.org/abs/2612.25816)

    SOFT方法通过测试时自蒸馏将对话中隐含的状态（如情绪、韵律与长程偏好）内化到小型会话快权重中，使语音语言模型的隐式响应控制超越全上下文解码。

    

    在长时间的语音对话中，正确的回应往往取决于用户从未重述的状态：他们的情绪会漂移，平静的语气可能变得急促，或者数十轮之前设定的偏好依然有效。语音语言模型通常在每一轮都重新读取整个对话历史，然而这些线索会随着历史的增长而消退，尤其是当它们存在于声音本身之中时。我们提出SOFT（测试时快权重自蒸馏），它将这种状态保存在一小组会话权重中。在每一轮，冻结的模型作为教师读取完整历史，而一个带有0.08M至0.13M快权重的短窗口学生模型在无标签的情况下学习与教师保持一致。学生将其回复写回对话，使得后续的教师能够读取更好的历史，这一循环让SOFT在同一骨干模型上超越了全上下文解码。在两个骨干模型上，SOFT在情绪、韵律和长程偏好的控制方面均优于短上下文和全上下文解码。

    arXiv:2612.25816v1 Announce Type: new  Abstract: In a long spoken conversation, the right reply often depends on a state the user never restates. Their emotion drifts, a calm voice turns pressed, or a preference set dozens of turns earlier still holds. Speech language models usually reread the whole dialogue at every turn, yet the cue fades as the history grows, most of all when it lives in the voice. We propose SOFT (Self-distillation Of Fast-weights at Test-time), which keeps this state in a small set of session weights. At each turn, the frozen model reads the full history as a teacher, and a short-window student with 0.08M to 0.13M fast weights learns to match it without labels. The student writes its replies back into the dialogue, so later teachers read a better history, and this loop lets SOFT surpass full-context decoding on the same backbone. On two backbones, SOFT improves control of emotion, prosody, and long-range preference over short- and full-context decoding under both 
    
[^76]: 以分歧促部署：面向大语言模型稀疏评估的不一致度检索方法

    Disagree to Deploy: Discordance Retrieval for Sparse Evaluation of LLMs

    [https://arxiv.org/abs/2612.25779](https://arxiv.org/abs/2612.25779)

    提出DiscoRD框架，通过检索相似过往模型之间的不一致度而非其得分，从理论和实证上显著降低稀疏评估对强大新模型低估的偏差，在多个基准集合上实现更准确的得分估计与模型排名。

    

    对每一个新的大语言模型在每一个基准上进行评估的成本十分高昂。稀疏评估则通过少量答案来估计模型的完整得分，并从过往模型的公开排行榜记录中学习。然而，这些估计往往偏向过往模型，尤其会低估强大的新模型。我们将这种偏差的根源追溯至对相似过往模型得分的检索，并从理论和实证两方面证明：检索这些模型的修正量，即它们之间的不一致度，能够减少这种偏差。我们提出了DiscoRD（面向部署的不一致度检索，Discordance Retrieval for Deployment）框架，该框架将这些记录作为评估记忆，并学习应在多大程度上信任相似过往模型之间的不一致度。在Open LLM Leaderboard、WILD、DataDecide和AlpacaEval等基准集合上，DiscoRD在几乎所有设置中都比基线方法更准确，并且能够更可靠地对强大模型进行排名。对不一致度的信任还能改进其他一些已发表的方法。我们还发现，将那些选择……的方法相结合（原文摘要在此处截断）

    arXiv:2612.25779v1 Announce Type: cross  Abstract: Evaluating every new LLM on every benchmark is costly. Sparse evaluation instead estimates a model's full score from a few answers, learning from public leaderboard records of past models. These estimates lean towards past models and underestimate strong new models in particular. We trace this bias to retrieving the scores of similar past models, and show theoretically and empirically that retrieving their corrections, or discordance, reduces it. We propose DiscoRD (Discordance Retrieval for Deployment), a framework that reads these records as an evaluation memory and learns how far to trust the discordance of similar past models. Across the Open LLM Leaderboard, WILD, DataDecide and AlpacaEval benchmark collections, DiscoRD is more accurate than the baselines in nearly all settings and ranks strong models more reliably. Trusting discordance also improves some other published methods. We also find that combining methods that choose the
    
[^77]: 剪枝即融合：将多传感器融合视为视觉-语言模型的Token剪枝问题

    Prune to Fuse: Multi-sensor Fusion as a Token Pruning Problem for Vision-Language Models

    [https://arxiv.org/abs/2612.25768](https://arxiv.org/abs/2612.25768)

    该论文提出P2F方法，将多传感器融合重新表述为token剪枝问题，通过跨模态交互交换线索，并借助轻量级预测头依据问题相关性和视觉质量，在共享token预算下实现跨传感器、跨位置的全局token选择，从而替代传统固定位置的逐点融合方式。

    

    多传感器视觉-语言模型可以通过借鉴另一传感器的互补证据来解决单一传感器观测中的歧义。现有方法通常在每个位置将跨模态的token融合为单一表示。然而，这种固定的分配方式在两个传感器都提供有用信息时会稀释模态特有的证据，而在观测无信息或充满噪声时又会浪费token。我们将多传感器融合形式化为一个token剪枝问题，并提出了Prune to Fuse（P2F），该方法从每个位置上配对token之间的局部竞争，转变为在共享token预算下跨传感器、跨位置的全局竞争。跨模态交互首先在配对token之间交换线索，这既为后续的选择提供依据，又保留了被丢弃token的线索。跨模态剪枝随后利用两个轻量级预测头，依据问题相关性和视觉质量对token进行排序，并在奖励新近覆盖的……（原文在此处截断）

    arXiv:2612.25768v1 Announce Type: cross  Abstract: Multi-sensor vision-language models can resolve ambiguities in one sensor's observations by drawing on complementary evidence from another. Existing methods typically fuse tokens across modalities into a single representation at each location. However, this fixed allocation can dilute modality-specific evidence where both sensors are informative and waste tokens where their observations are uninformative or noisy. We formulate multi-sensor fusion as a token pruning problem and introduce Prune to Fuse (P2F), which shifts from competition between paired tokens at each location to global competition across sensors and locations under a shared budget. Cross-modal interaction first exchanges cues between paired tokens, which informs selection and preserves the cues of discarded tokens. Cross-modal pruning then ranks tokens by question relevance and visual quality with two lightweight heads and selects them greedily while rewarding newly cov
    
[^78]: 数字进制决定语言模型的傅里叶特征

    Numeral Base Determines the Fourier Features of Language Models

    [https://arxiv.org/abs/2612.25743](https://arxiv.org/abs/2612.25743)

    语言模型学到的数字傅里叶特征（周期性谐波表示）由训练数据的数字进制决定：将预训练语料改写为不同进制后，模型会形成与新进制匹配的谐波族，且通过激活修补实验验证了这些表示位于残差流的特定子空间中。

    

    如果一个语言模型在以不同进制书写数字的文本上训练，它会如何表示这些数字？典型的语言模型是在十进制数字上训练的，其学到的表示由傅里叶特征构成，且周期与数字进制相匹配，即10、5、10/3、10/4和2。我们通过将预训练语料库中的每个数字改写为用其他进制表示，来研究数据中的数字进制如何影响模型学到的数字表示。对于每个基于替代进制训练的语言模型，我们（1）输入一个加法问题，（2）识别残差流中包含该加法之和的谐波的子空间，（3）从另一个不同的加法问题中修补（patch）反事实表示。例如，为了替换七进制语言模型中的一个和，我们修补周期为7、7/2和7/3的傅里叶表示所对应的子空间。在6、7、8、9和10进制上，我们发现修补完整的谐波族能够……

    arXiv:2612.25743v1 Announce Type: cross  Abstract: If a language model were trained on text with numbers written in a different base, how would it represent them? Typical language models are trained on base-10 numbers and learn representations that consist of Fourier features with periods matching this numeral base, i.e., 10, 5, 10/3, 10/4, and 2. We investigate how the numeral base in data influences the learned representations of numbers by rewriting every number in a pretraining corpus to be expressed in an alternative base. For each alternative language model, we (1) input an addition problem, (2) identify subspaces in the residual stream that contain the harmonics of the sum, and (3) patch in counterfactual representations from a different addition problem. For example, to replace a sum in a base-7 language model we patch subspaces for Fourier representations of periods 7, 7/2, and 7/3. Across the bases 6, 7, 8, 9, and 10, we find that patching the full harmonic family gives the s
    
[^79]: 从通用基准到领域特定检索：在土耳其金融法规上评估 Bilge-embedding-1B 及其竞争模型

    From general benchmarks to domain-specific retrieval: evaluating Bilge-embedding-1B and competing models on Turkish financial legislation

    [https://arxiv.org/abs/2612.25729](https://arxiv.org/abs/2612.25729)

    研究者构建了土耳其金融法规检索基准 TR-FinReg，发现通用土耳其语基准上的模型排名无法延续到金融法规领域——Qwen3-Embedding-8B 以 87.6 的 nDCG@10 反超 Bilge-embedding-1B 的 77.2，且采用最大条款分数和重排序可进一步提升检索效果。

    

    我们推出了 TR-FinReg，这是一个针对土耳其金融法规的检索基准。TR-FinReg 包含 1305 个生成的问题以及来自 173 份法律文件的 5795 个条款。我们比较了十个嵌入模型和 BM25，以检验模型在通用土耳其语基准上的排名是否能够延续到这一领域。在条款级 nDCG@10（0-100）上，Qwen3-Embedding-8B 得分为 87.6，BM25 得分为 82.7，Bilge-embedding-1B 得分为 77.2。Qwen 领先 Bilge 10.4 分（95% 按法律文件聚类的置信区间为 8.6 至 12.2），这与开发者报告的通用基准上的排名顺序恰好相反。Bilge 在另一项标题-正文匹配任务中排名第一。对于文档检索，采用条款最大分数的方法提升了所有十个嵌入模型的 Recall@1。重排序在 500 个问题上将第一阶段分数的差距从 12.5 分缩小至 4.9 分。在对 723 个具有唯一对齐支持文本问题的探索性分析中，64 词窗口更频繁地与源条款重叠……（原文摘要在此处截断）

    arXiv:2612.25729v1 Announce Type: new  Abstract: We introduce TR-FinReg, a retrieval benchmark for Turkish financial legislation. TR-FinReg contains 1305 generated questions and 5795 articles from 173 legal instruments. We compare ten embedding models and BM25 to test whether rankings on a general Turkish benchmark carry over to this domain. Qwen3-Embedding-8B scored 87.6 on article-level nDCG@10 (0-100), BM25 scored 82.7 and Bilge-embedding-1B scored 77.2. Qwen led Bilge by 10.4 points (95% instrument-clustered interval 8.6 to 12.2), reversing their order on a developer-reported general benchmark. Bilge ranked first in a separate heading-to-body task. For document retrieval, taking the maximum article score improved Recall@1 for all ten embedding models. Reranking narrowed the range of first-stage scores from 12.5 to 4.9 points on 500 questions. In an exploratory analysis of 723 questions with uniquely aligned supporting text, 64-word windows more often overlapped the source article w
    
[^80]: Quorum：一个用于自我中心视频描述的多参考基准

    Quorum: A Multi-Reference Benchmark for Egocentric Video Captioning

    [https://arxiv.org/abs/2612.25726](https://arxiv.org/abs/2612.25726)

    该论文提出了Quorum多参考基准，通过对19个环境中25小时的自我中心视频由十位标注者独立进行分割与描述标注（累计约7,700小时标注工作量），解决了现有单参考基准将视频描述合理变化误判为错误的问题。

    

    带字幕的自我中心视频已成为机器人策略和世界模型训练数据的主要来源。这些字幕如今由模型大规模生成，因此衡量其质量至关重要。由于事件边界可能是模糊的，描述的详细程度也可能各不相同，因此并不存在单一的“正确”方式来分割或描述视频。现有的基准通常仅针对单个参考注释进行评分，将合理的变化视为错误。我们提出了Quorum，这是一个包含来自19个不同环境的25小时真实场景自我中心视频的数据集。十位标注者从零开始独立地对每个片段进行分割和描述，涵盖两个粒度级别：覆盖全部25小时的高阶目标，以及在10小时子集上实现这些目标的手部-物体动作。总的来说，我们提供了分别达250小时和100小时的参考注释，这些注释来自约7,700小时的标注工作量。虽然标注者在分割的精细程度、分割位置等方面差异很大，a……（摘要在此处被截断）

    arXiv:2612.25726v1 Announce Type: cross  Abstract: Captioned egocentric video has become a major source of training data for robot policies and world models. These captions are now produced by models at scale, so measuring their quality is essential. There is no single correct way to segment or caption a video since event boundaries can be ambiguous, and descriptions can vary in detail. Existing benchmarks typically score against one reference annotation, treating legitimate variation as error. We introduce Quorum, 25 hours of in-the-wild egocentric video from 19 different environments. Ten annotators independently segment and caption each clip from scratch, at two levels of granularity: higher-order goals over all 25 hours, and the hand-object actions that achieve them, over a 10-hour subset. In total, we provide 250 and 100 respective hours of reference annotation from about 7,700 hours of annotation effort. While annotators vary widely over how finely to segment, where to segment, a
    
[^81]: PinPatch：无需自我诊断、从失败中学习的自进化智能体程序

    PinPatch: Self-Evolving Agent Procedures that Learn from Failure without Self-Diagnosis

    [https://arxiv.org/abs/2612.25716](https://arxiv.org/abs/2612.25716)

    PinPatch通过在冻结策略隐藏状态上训练探针来拦截致命动作并将失败归因到具体程序步骤，使小型LLM智能体无需语言化自我诊断即可从失败中自进化，以更少的LLM调用在AgentGym上超越所有提示基线和微调模型。

    

    基于小型开源LLM构建的智能体在长时程交互任务中常常失败，而自进化智能体试图通过语言化的自我诊断从这些失败中学习，但小型模型在这方面表现不佳。我们提出了PinPatch，其中从演示中归纳出的可执行程序承担大部分执行工作，LLM仅被调用来进行决策、修复或完成任务。PinPatch无需语言化即可从失败中学习：在冻结策略的隐藏状态上部署探针，仅以回合结果作为监督信号，阻止那些会导致回合失败的动作（包括人工编写的守卫规则会遗漏的动作），并将失败归因于负有责任的程序步骤，而按归因排序的修改只有在重新执行确认有效后才会被保留。在四个AgentGym环境中使用Qwen2.5-7B，PinPatch以少得多的LLM调用次数超越了所有提示基线，并且无需训练策略，就超越了在8.6千条专家轨迹上微调的模型；这些结果在五个模型家族中均成立。

    arXiv:2612.25716v1 Announce Type: new  Abstract: Agents built on small open LLMs fail on long-horizon interactive tasks, and self-evolving agents try to learn from these failures by verbalized self-diagnosis, which small models do poorly. We present PinPatch, in which executable procedures induced from demonstrations do most of the acting and the LLM is consulted only to decide, repair or finish. PinPatch learns from failure without verbalization: probes on the frozen policy's hidden states, supervised only by episode outcomes, block actions that doom an episode, including ones hand-written guards miss, and assign credit for a failure to the procedure steps responsible, and credit-ordered edits are kept only if re-execution confirms them. With Qwen2.5-7B on four AgentGym environments, PinPatch outperforms all prompting baselines with far fewer LLM calls and, without training the policy, a model fine-tuned on 8.6k expert trajectories; the results hold across five model families. Our ana
    
[^82]: K-Morph = K-POS + K-Surf：韩语形态分析与生成

    K-Morph = K-POS + K-Surf: Korean morphological analysis and generation

    [https://arxiv.org/abs/2612.25711](https://arxiv.org/abs/2612.25711)

    K-Morph是首个通过统一接口同时支持世宗、KAIST和Penn三种韩语标注方案下形态分析与表层生成整合的Python库组件。

    

    我们提出了K-Morph，这是K-NLP Python库中的形态学组件，它将K-POS（用于形态分析和词素级词性标注）与K-Surf（用于表层生成）相结合，支持世宗、KAIST和Penn韩语三种标注方案。据我们所知，K-NLP是首个通过统一接口整合这三种韩语本土表示形式的分析与生成的Python库。这些标注方案在词素边界、语法范畴和规范形式上各不相同；保留这些区别对于按照所选语料库规范处理文本至关重要。K-POS通过逆向实现规则和韩文字母图表构建分析结果，通过正向生成进行验证，并利用上下文特征和微调后的Kanana模型进行排序。K-Surf从带标注或不带标注的词素序列生成书面句子，利用论元证据和语料库衍生的偏好来选择词汇实现形式。

    arXiv:2612.25711v1 Announce Type: new  Abstract: We present K-Morph, the morphological component of the K-NLP Python library, combining K-POS for morphological analysis and morpheme-level POS tagging with K-Surf for surface generation under the Sejong, KAIST, and Penn Korean annotation schemes. To our knowledge, K-NLP is the first Python library to integrate analysis and generation for all three native representations through a common interface. These schemes differ in morpheme boundaries, grammatical categories, and canonical forms; preserving these distinctions is essential for processing text according to the selected corpus conventions. K-POS constructs analyses through inverse realization rules and a Hangul-letter chart, verifies them by forward generation, and ranks them using contextual features and a fine-tuned Kanana model. K-Surf generates written sentences from tagged or untagged morpheme sequences, using argument evidence and corpus-derived preferences to select lexical rea
    
[^83]: 考试前先知考题：在线性注意力层中实现选择性记忆

    Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers

    [https://arxiv.org/abs/2612.25687](https://arxiv.org/abs/2612.25687)

    微调可以使线性注意力模型依据预先给出的问题对状态进行选择性写入、擦除和衰减，从而在远超预训练上下文窗口的长度上实现问题相关的选择性记忆。

    

    线性注意力语言模型将输入压缩为固定大小的状态，并在处理词元的过程中必须决定保留哪些信息。这类压缩注意力模型在代理式工作负载等长文本生成场景中尤其具有吸引力。在许多实际的代理任务中，预先提供的提示或问题应当有助于这种信息筛选。我们通过在包含相关与无关信息的上下文之前或之后放置问题，在多文档问答任务上检验了这一假设。与预期相反，无论是循环模型（RWKV-7 7.2B）还是混合模型（Qwen3.5 0.8B），当问题先出现时信息召回率反而更低。而在“问题优先”数据上进行低秩适配可以逆转这一结果，使选择性保留能力扩展到远超微调训练长度、甚至超出预训练上下文窗口的输入长度。微调使状态的写入、擦除和衰减依赖于信息与问题的相关性，我们将这种行为称为……（原文在此处截断）

    arXiv:2612.25687v1 Announce Type: cross  Abstract: Linear-attention language models compress their input into a fixed-size state and while processing tokens must decide what information to retain. Such compressed attention models are particularly attractive for long form generation as in agentic workloads. An advance hint or question, as is available in many practical agentic tasks, should facilitate this selection. We test this hypothesis on multi-document question answering by placing the question before or after contexts containing relevant and irrelevant information. Contrary to expectation, both a recurrent model (RWKV-7 7.2B) and a hybrid model (Qwen3.5 0.8B) recall less when the question appears first. Low-rank adaptation on question-first data reverses this result, enabling selective retention at lengths far beyond fine-tuning and even beyond the pretrained context window. Fine-tuning makes state writing, erasing, and decay depend on question relevance, a behavior we call selec
    
[^84]: 更小、更便宜、更快：小型语言模型是称职的胸部CT报告生成器

    Smaller, Cheaper, Faster: Small Language Models Are Competent Chest CT Report Generators

    [https://arxiv.org/abs/2612.25678](https://arxiv.org/abs/2612.25678)

    该论文提出一种“计算优先”的设计，让仅0.1B至0.6B参数的小型语言模型通过交叉注意力读取微调的3D CT编码器，并经监督微调与GRPO强化学习训练，在胸部CT报告生成的显著错误率上媲美42亿参数的最先进系统NV-Reason-CT，同时虚假显著发现减少三分之一到二分之一。

    

    胸部CT报告生成器通常围绕越来越大的语言模型（LM）构建。最先进的系统NV-Reason-CT使用一个42亿参数的语言模型，按其自身序列读取扫描图像的每个图像token。我们探究一个仅数亿参数的语言模型能否匹敌这样的系统，以及它在报告质量上会付出什么代价。我们提出一种“计算优先”的设计：小型语言模型通过交叉注意力读取一个微调后的3D CT编码器，先经监督微调训练，再通过基于群体相对策略优化（GRPO）的强化学习（RL）进行训练。我们使用RadMatch评估了四个参数量在0.1B到0.6B之间的语言模型，RadMatch是一个临床分层的LLM评判器，且没有任何模型在其上进行过训练。借助这一方法配以现成的SPECTRE 3D CT编码器，我们的模型在RadMatch的核心指标——显著错误率（sER）上与NV-Reason-CT持平，但错误特征不同：它们陈述的虚假显著发现减少了三分之一到二分之一，而漏诊略微增多。

    arXiv:2612.25678v1 Announce Type: cross  Abstract: Chest CT report generators are built around ever larger language models (LMs). A state-of-the-art system, NV-Reason-CT, uses a 4.2B LM that reads every image token of the scan in its own sequence. We ask whether an LM of a few hundred million parameters can match such a system, and what it gives up in report quality. We propose a compute-first design in which a small LM reads a fine-tuned 3D CT encoder through cross-attention, trained by supervised fine-tuning and then reinforcement learning (RL) with group relative policy optimization (GRPO). We evaluate four LMs from 0.1B to 0.6B parameters with RadMatch, a clinically tiered LLM judge that no model is trained on. With this recipe and an off-the-shelf SPECTRE 3D CT encoder, our models match NV-Reason-CT on the headline metric of RadMatch, the significant-error rate (sER), with a different error profile: they state a third to a half fewer false significant findings and miss slightly mo
    
[^85]: 我的妈妈不是你的妈妈：测量智能体记忆中语境依赖指称的错误合并

    My Mom Is Not Your Mom: Measuring False Merges of Context-Dependent Reference in Agent Memory

    [https://arxiv.org/abs/2612.25673](https://arxiv.org/abs/2612.25673)

    该论文构建了首个针对说话者依赖指称的预注册基准测试，揭示当前智能体记忆系统无法区分“我的妈妈”这类随说话者变化的指称，会将不同说话者的事实错误合并或归档。

    

    智能助手的记忆系统会从对话中提取关于人的事实，而许多指称这些人的词语，其所指对象取决于说话者：“我妈妈是护士”这句话由两个人说出，就是关于两位女性的两个事实。我们探究记忆系统是否能将这类指称对象区分开来。在一个电视剧语料库的50,793个带标注的人物指称中，63.6%为第一或第二人称，而仅凭短语本身将“我的”加关系名词进行分组时，同一组中只有14.5%的配对指向同一个人。随后，我们构建了一个预先注册的基准测试，包含120组成对的双说话人对话历史，其中每位说话人的同关系指称对象被赋予两个属性，一次以说话者相对的措辞（“我哥哥”）表述，一次以明确的表述（“琪拉的哥哥”）表述。我们在统一的共享转录协议和一个固定的阅读器下运行三个开源记忆系统，读取每个系统存储的内容并对答案评分。所有三个系统都存储了更多被合并或归档错误的事实……

    arXiv:2612.25673v1 Announce Type: cross  Abstract: Memory systems for assistants extract facts about people from conversations, and many of the words that pick out those people take their referent from the speaker: "my mom is a nurse", said by two people, is two facts about two women. We ask whether memory systems keep such referents apart. In 50,793 annotated person mentions from a television corpus, 63.6% are first or second person, and grouping "my" plus a relational noun by the phrase alone puts the same person in only 14.5% of grouped pairs. We then build a preregistered benchmark of 120 paired two-speaker histories in which each speaker's same-relation referent gets two attributes, once in speaker-relative wording ("my brother") and once in an explicit twin ("Kira's brother"). We run three open-source memory systems under one shared-transcript protocol and one fixed reader, read what each system stores, and score the answers. All three systems store more merged or misfiled facts 
    
[^86]: NavRSI：智能体框架多目标递归自我改进的导航

    NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses

    [https://arxiv.org/abs/2612.25663](https://arxiv.org/abs/2612.25663)

    该论文提出NavRSI闭环框架，利用演化的帕累托前沿动态引导多目标搜索，在任务效用、安全性、token消耗与工具调用成本等相互竞争的目标之间，实现智能体框架可靠的多目标递归自我改进。

    

    自动化框架优化是大语言模型（LLM）智能体递归自我改进（RSI）的核心研究方向，其目标是在不更新模型权重的情况下，通过迭代式地修改智能体框架（harness）来提升智能体能力。然而在实践中，智能体RSI必须平衡多个相互竞争的目标，包括任务效用、安全性、token消耗以及工具调用成本。这引出了两个根本性问题：（1）现有的智能体RSI能否识别出正确的优化方向？（2）一旦确定了方向，它能否有效修改框架以实现可靠的多目标收益？为解决这些问题，我们提出了NavRSI，一个面向多目标智能体RSI的闭环框架。该框架利用不断演化的帕累托前沿来动态引导搜索，在改进表现欠佳目标的同时，探索覆盖不足的权衡区域。我们进一步引入了NavSkill，一个轻量级的……（原文摘要在此处截断）

    arXiv:2612.25663v1 Announce Type: new  Abstract: Automated harness optimization is a central research direction in the recursive self-improvement (RSI) of large language model (LLM) agents, aiming to improve agent capabilities through iterative harness modifications without updating model weights. In practice, however, Agent RSI must balance multiple competing objectives, including task utility, safety, token consumption, and tool-call cost. This raises two fundamental questions: (1) Can existing Agent RSI identify the right optimization direction? (2) Once the direction is identified, can it effectively modify the harness to achieve reliable multi-objective gains? To address these questions, we propose \textbf{NavRSI}, a closed-loop framework for multi-objective Agent RSI. The framework uses the evolving Pareto frontier to dynamically guide search, improving underperforming objectives while exploring under-covered trade-off regions. We further introduce \textbf{NavSkill}, a lightweigh
    
[^87]: AINewsFacets：关于AI叙事的多维度新闻框架分析数据集

    AINewsFacets: A Dataset of Multi-Faceted News Framing Analysis on AI Narratives

    [https://arxiv.org/abs/2612.25662](https://arxiv.org/abs/2612.25662)

    本文发布了AINewsFacets数据集，包含2,000篇跨越21个月、按话题、框架维度和整体情感三个维度标注的AI相关新闻文章，用于分析媒体中AI叙事的框架修辞并测试五个大语言模型的零样本标注能力。

    

    近来人工智能的普及开启了一个技术进步与巨大不确定性并存的时代。随着这些系统融入日常生活，公众舆论正在迅速形成。了解某一话题在媒体上的讨论方式，有助于洞察公众在观点形成过程中所接触到的修辞。尤其有信息价值的是新闻报道作者如何为文章构建框架，或者说作者如何以自身世界观影响故事的呈现。本工作提出了一个新闻框架数据集，包含2,000篇讨论AI的新闻文章，时间跨度为21个月，每篇文章沿三个维度进行标注：话题、框架维度和整体情感倾向。借助该数据集，我们完成了一项分析，以理解AI是如何被讨论的以及公众可能接触到怎样的修辞。我们还在零样本设置下测试了五个大语言模型（LLMs）的能力。

    arXiv:2612.25662v1 Announce Type: new  Abstract: The recent ubiquity of AI has ushered in an era of both technological advancement and vast uncertainties. Public opinion is rapidly forming as these systems become integrated into daily life. Understanding how a topic is being discussed in the media can give insight into the rhetoric that the public is exposed to while their opinions are taking shape. What can be particularly informative is how the author of a news story frames the article, or how the author distorts the story with their own world views. This work presents a news framing dataset of 2,000 news articles discussing AI spanning a 21 month time frame with each article annotated along three facets: the topic, the framing dimensions, and the overall sentiment. Through this dataset, we complete an analysis to understand how AI is being discussed and the rhetoric which the public may be exposed to. We test the capacities of five large language models (LLMs) in a zero-shot setting
    
[^88]: 解决任务还是构建意大利面条式代码库？SpaghettiCodeBench：超越任务完成的代码库可维护性基准测试

    Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion

    [https://arxiv.org/abs/2612.25624](https://arxiv.org/abs/2612.25624)

    提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。

    

    编码智能体所构建的代码库日益成为未来工作的起点，然而现有的基准测试通常仅以通过即时测试来评分。这忽视了冗长、重复或相互纠缠的“意大利面条式”代码，直到后来的维护者必须理解或扩展这些代码时问题才会暴露。为了直接衡量下游可维护性，我们提出了 SpaghettiCodeBench，这是一个两阶段基准测试，将从零开始的代码库构建与独立的维护任务解耦。在 30 个任务族上，构建者根据累积的需求构建代码库，随后独立的维护者在固定的 20 轮交互预算下，分别在构建的代码库和干净的参考代码库上解决未来的维护任务。我们主要通过维护成功率（Future Pass@20）和相对于参考代码库的 token 成本（Token Tax）来评估可维护性。在 10 个构建者模型中，Future Pass@20 的范围从 50.3% 到 74.7%，低于参考代码库的 93.3%，且成功的编辑需要……（摘要在此处截断）

    arXiv:2612.25624v1 Announce Type: cross  Abstract: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require 
    
[^89]: 多跳问答中面向自适应检索增强生成的句子过滤方法

    Sentence Filtering for Adaptive Retrieval-Augmented Generation in Multi-Hop Question Answering

    [https://arxiv.org/abs/2612.25581](https://arxiv.org/abs/2612.25581)

    该论文提出在基于不确定性的自适应检索增强生成中引入句子级过滤，比较了段内句子过滤与跨段落全局句子过滤两种策略，以提升多跳问答的答案生成质量。

    

    自适应检索增强生成（RAG）系统（如自我感知知识检索SeaKR）通常基于大语言模型（LLM）的内部不确定性迭代地检索文本段落，但会将检索到的完整段落直接作为外部上下文使用，而不过滤其中的无关内容，这可能会降低答案生成的质量。在本工作中，我们研究了应用于检索段落的句子级过滤方法如何影响基于不确定性的自适应RAG在多跳问答中的答案生成效果。我们比较了两种过滤方法：段内句子过滤（WPSF），即独立地对每个检索到的段落内的句子进行过滤，并将所有过滤后的段落传递给LLM；以及跨段落句子过滤（CPSF），即在所有检索到的段落中全局地选择最相关的句子，并将一个融合后的单一段落传递给LLM。在HotpotQA和2WikiMultiHopQA多跳问答数据集上的初步结果表明……

    arXiv:2612.25581v1 Announce Type: cross  Abstract: Adaptive Retrieval-Augmented Generation (RAG) systems such as Self-aware Knowledge Retrieval (SeaKR) typically retrieve passages iteratively based on the Large Language Model (LLM)'s internal uncertainty, but use the full retrieved passages as external context without filtering irrelevant content which can reduce answer generation quality. In this work, we examine how sentence-level filtering methods applied to retrieved passages affect answer generation in uncertainty-based adaptive RAG for multi-hop question answering. We compare two filtering approaches: within-passage sentence filtering (WPSF), which filters sentences within each retrieved passage independently and passes all filtered passages to the LLM, and cross-passage sentence filtering (CPSF), which selects the most relevant sentences globally across all retrieved passages and passes a single fused passage to the LLM. Preliminary results on the HotpotQA and 2WikiMultiHopQA mu
    
[^90]: Yachachiq-Yachakuq：面向普诺克丘亚语自动语音识别的教师-学生迁移与候选重排序

    Yachachiq-Yachakuq: Teacher-Student Transfer and Candidate Reranking for Puno Quechua ASR

    [https://arxiv.org/abs/2612.25566](https://arxiv.org/abs/2612.25566)

    该论文提出利用LLM教师-学生知识蒸馏与融合普诺方言标记的多粒度克丘亚语语言模型候选重排序，在适配不同硬件规模的系统上显著提升了低资源普诺克丘亚语语音识别性能。

    

    我们描述了Chana（PUCP）团队提交给SIMBig 2026普诺克丘亚语自动语音识别（ASR）共享任务的系统方案。一个经过LoRA适配的7B大语言模型ASR教师模型基于黄金标注转录文本进行训练，为额外音频打标签，并将词元级知识蒸馏到一个采用300M编码器的LLM-ASR学生模型中。我们提交了三个按推理内存和速度划分的系统，从可运行在8GB消费级GPU上的Chana-S到需要一块24GB GPU的Chana-L；在每个级别中，我们都从多个模型汇集候选转录文本，并通过一个成对重排序器选出最佳结果，该重排序器使用了带有普诺方言标记的词级、字符级和子词级克丘亚语语言模型。由于训练提示由许多说话人朗读，我们在留出的句子和说话人上而非已见过的提示上对所有系统进行选择。在留出数据上，蒸馏使学生在未见过的脚本化语音上比相同数据训练的交叉熵模型降低了2.3个WER点，重排序相比多数投票进一步降低了0.9至1.6个WER点。

    arXiv:2612.25566v1 Announce Type: new  Abstract: We describe the Chana (PUCP) submissions to the Puno Quechua ASR shared task at SIMBig 2026. A LoRA-adapted 7B LLM-ASR teacher (yachachiq), trained on gold transcripts, labels extra audio and distils token-level knowledge into a 300M-encoder LLM-ASR student (yachakuq). We submit three systems defined by inference memory and speed, from a Chana-S that fits an 8 GB consumer GPU to a Chana-L that needs one 24 GB GPU, and in every class we pool candidate transcripts from several models and pick one with a pairwise reranker that uses word, character and subword Quechua language models with Puno dialect markers. Because training prompts are read by many speakers, we select all systems on held-out sentences and speakers rather than on seen prompts. On held-out data, distillation improves the student by 2.3 WER points on unseen scripted speech over same-data cross-entropy models, and reranking gains a further 0.9-1.6 points over majority voting 
    
[^91]: 双零空间LoRA：将微调更新与安全对齐解耦

    Dual-Null LoRA: Decoupling Fine-Tuning Updates from Safety Alignment

    [https://arxiv.org/abs/2612.25563](https://arxiv.org/abs/2612.25563)

    该论文提出双零空间LoRA（Dual-Null LoRA），通过将LoRA适配器初始化在模型激活与梯度的近似零空间中，消除训练样本与提示之间的eNTK耦合，从而在LoRA微调过程中保护大语言模型的安全对齐不被破坏。

    

    大型语言模型的安全对齐通常在后训练流程中建立，众所周知，在后续微调下这种对齐会发生退化。这种现象不仅在对有害样本进行微调时出现，即使使用无害的、特定领域的效用数据进行微调时也会发生。我们利用深度学习训练动力学理论的最新进展来理解这一现象，并针对LoRA微调这一特殊情况推导出一种缓解方法。在微调动力学的一阶近似中，对潜在有害训练样本的梯度更新会改变模型对任何其他提示生成对齐响应的概率。这种变化由经验神经正切核（eNTK）介导，该核将每个训练样本与每个观测到的提示耦合起来。我们提出了双零空间LoRA（dual-null LoRA），这是一种为消除这种耦合而构建的标准LoRA适配器：我们的适配器在模型激活和梯度的近似零空间中初始化……

    arXiv:2612.25563v1 Announce Type: cross  Abstract: The safety alignment of large language models, typically established as part of post-training pipelines, is known to degrade under subsequent fine-tuning. This phenomenon occurs not only when fine-tuning on harmful examples but also when using harmless, domain-specific utility data. We use recent developments in the theory of deep learning training dynamics to understand this phenomenon and derive a mitigation for the special case of LoRA fine-tuning. In a first-order approximation of fine-tuning dynamics, gradient steps on potentially harmful training examples change the probability of obtaining an aligned response to any other prompt. This change is mediated by the empirical neural tangent kernel (eNTK), which couples each training example to each observed prompt. We introduce dual-null LoRA, a standard LoRA adapter built to eliminate this coupling: Our adapter is initialized in approximate null spaces of both model activations and g
    
[^92]: BaLeQA：孟加拉语法律问答基准

    BaLeQA: A Benchmark for Bangla Legal Question Answering

    [https://arxiv.org/abs/2612.25477](https://arxiv.org/abs/2612.25477)

    本文提出了首个针对孟加拉国法律的大规模人工验证基准 BaLeQA，包含多项选择题和配有律师撰写参考答案的开放式问题，用于全面评估大语言模型在低资源语言法律知识与推理方面的能力。

    

    大语言模型（LLM）在法律知识和推理方面已展现出可观的能力，但其在孟加拉语等低资源语言以及特定司法管辖区的法律体系中的表现仍缺乏充分研究。为填补这一空白，我们提出了 BaLeQA（孟加拉语法律问答），这是首个专为评估大语言模型在孟加拉国法律方面能力而设计的大规模、经人工验证的基准。BaLeQA 包含 3,717 道多项选择题（MCQ）和 342 道开放式问题，这些问题收集自孟加拉国律师公会和孟加拉国司法服务的考试材料，其中书面问题配有由律师撰写的参考答案。除了提供孟加拉语法律问答基准之外，BaLeQA 还引入了一个全面的评估框架，同时考察答案选择和开放式法律推理能力。对于多项选择题，我们通过受控扰动来评估选项依赖性、位置敏感性和提示效应。

    arXiv:2612.25477v1 Announce Type: new  Abstract: Large language models (LLMs) have demonstrated promising capabilities in legal knowledge and reasoning, yet their performance remains underexplored in low-resource languages and jurisdiction-specific legal systems like Bangla. To address this gap, we introduce BaLeQA (Bangla Legal Question Answering), the first large-scale, human-verified benchmark specifically designed to evaluate LLMs on Bangladeshi law. BaLeQA comprises 3,717 multiple-choice questions (MCQs) and 342 open-ended questions collected from Bangladesh Bar Council and Bangladesh Judicial Service examination materials, with lawyer-authored reference answers for the written questions. Beyond providing a benchmark for Bangla legal question answering, BaLeQA introduces a comprehensive evaluation setup that examines both answer selection and open-ended legal reasoning. For MCQs, we assess option dependence, positional sensitivity and prompt effects through controlled perturbation
    
[^93]: SkipStop：无需验证器，通过自我蒸馏决定是否思考及思考多长时间

    SkipStop: Self-Distilling Whether and How Long to Think without a Verifier

    [https://arxiv.org/abs/2612.25461](https://arxiv.org/abs/2612.25461)

    SkipStop将思考长度建模为停止时间，利用模型自身的冻结副本作为教师进行自我蒸馏，在无需答案验证器的情况下同时学会是否思考以及思考在何处可以停止。

    

    混合推理模型将是否思考的选择权留给用户，而一旦开始思考，模型往往思考得远超问题实际所需。现有方法通过与最终答案验证器进行强化学习来学习这一选择，但验证器只能对完整回答进行评分，且必须针对每个领域单独构建。我们观察到模型可以自我监督：如果思考过程没有改变其答案分布，就无法改变其期望准确率，因此模型的一个冻结副本可以充当教师，在没有参考答案的情况下判断是否需要思考，以及思考过程中答案在何处确定下来。我们提出SkipStop，它将思考长度视为一个停止时间，并通过来自该教师的自我蒸馏进行学习：交叉熵损失将“不思考”的概率拟合到软标签上，生存损失将思考的结束点置于答案确定的位置，两个在线策略KL损失则将教师思考后的答案蒸馏到学生模型中……

    arXiv:2612.25461v1 Announce Type: cross  Abstract: Hybrid reasoning models leave it to the user whether to think, and once thinking, they often think far longer than a problem requires. Existing methods learn the choice by reinforcement learning against a verifier of final answers, which scores only complete responses and must be built for each domain. We observe that the model can supervise itself: thinking that leaves its answer distribution unchanged cannot change its expected accuracy, so a frozen copy of the model can act as a teacher that tells, without reference answers, whether to think and where in the thinking the answer settles. We introduce SkipStop, which treats the thinking length as a stopping time and learns it by self-distillation from this teacher: a cross-entropy loss fits the probability of not thinking to a soft label, a survival loss places the end of the thinking at the settled point, and two on-policy KL losses distill the teacher's answers after thinking into t
    
[^94]: 当一致性失效时：大语言模型如何处理中心嵌入中的竞争名词

    When Agreement Breaks: How LLMs Handle Competing Nouns in Center Embedding

    [https://arxiv.org/abs/2612.25450](https://arxiv.org/abs/2612.25450)

    该论文提出CE-Agree基准，通过对双重中心嵌入句子的最小对立补全任务评估十一个不同规模的大语言模型，发现所有模型在中间动词处的主谓一致性判断最不准确，且当第一个名词短语与控制名词单复数一致时会系统性提升准确率。

    

    嵌入动词位置上的一致性是否取决于其应匹配名词之前另一个名词的单复数？随着模型规模扩大，我们能否期待更高的语法准确性？我们构建了一个由双重中心嵌入（CE2）句子组成的基准测试集，用以测试三个潜在的一致性匹配位置。我们采用最小对立对补全任务，其中动词与控制名词在单复数上要么一致要么不一致，并比较了十一个稠密的开源自回归基础模型（参数量从1.24亿到720亿）在关键区域的似然值。这十一个模型在中间动词（V2）处的准确性都最低，该动词的控制者是第二个名词短语NP2。当第一个名词短语与控制名词的单复数一致时，所有十一个模型都表现得更准确（在对最接近V2的名词NP3与控制名词单复数一致或不一致这两种情况取平均后）。十一个模型中有十个的95%自助法置信区间不包含零。

    arXiv:2612.25450v1 Announce Type: new  Abstract: Does agreement at an embedded verb location depend on the number of a noun that precedes the noun it is supposed to match? And can we expect more grammatical accuracy as models scale? We created a benchmark (CE-Agree) consisting of sentences with double center embeddings (CE2) to test three potential agreement sites. We use a minimal pair completion task where verbs either agree or disagree in number with the controlling noun and compare critical-region likelihoods for eleven dense, open-weight autoregressive base models (124M-72B parameters). The eleven models are all least accurate at the middle verb (V2), whose controller is the second noun phrase, NP2. All eleven are more accurate when the first noun phrase matches the controller in number (averaging over the two cases where the noun nearest to V2 (NP3) either agrees or disagrees in number with the controller). The 95% bootstrap interval excludes zero for ten of the eleven models. In
    
[^95]: 迈向预训练与扩展纯布尔语言模型

    Towards Pretraining and Scaling Pure Boolean Language Models

    [https://arxiv.org/abs/2612.25444](https://arxiv.org/abs/2612.25444)

    该论文提出BoolGPT，一个将所有稠密线性层替换为四输入布尔门、不含任何可训练浮点参数的自回归语言模型，通过近似梯度传播与跨token块的证据累积来直接进行门的连线与真值表更新，实现了纯布尔语言模型的预训练与扩展。

    

    语言模型通常在每一层存储实值权重矩阵，并通过梯度下降进行更新。而训练一个布尔逻辑电路则需要为每个门选择输入连线和真值表，同时前面的层也在不断变化。我们探究下一个词预测能否直接引导这些离散选择，而无需保留门参数的浮点副本。我们提出了BoolGPT，这是一种自回归语言模型，其Transformer主干将所有稠密线性层替换为四输入布尔门（LUT-4），并使用无乘法器的整数和位运算来运行。在训练过程中，一次反向传播在层激活之间传递近似梯度，同时每一层在token块之间累积证据以重新连线门电路并就地更新真值表，且主干本身不包含任何可训练的浮点参数。在FineWeb上从零开始预训练，规模最高达到2000万token和1.55亿个门。

    arXiv:2612.25444v1 Announce Type: new  Abstract: Language models normally store real-valued weight matrices in every layer and update them by gradient descent. Training a Boolean logic circuit instead requires choosing the input wires and truth table of each gate while earlier layers are also changing. We ask whether next-token prediction can guide these discrete choices directly, without keeping a floating-point copy of the gate parameters. We introduce BoolGPT, an autoregressive language model whose Transformer trunk replaces all dense linear layers with four-input Boolean gates (LUT-4) and runs with multiplier-free integer and bitwise operations. During training, one backward pass propagates approximate gradients across layer activations, while each layer accumulates evidence across token chunks to rewire gates and update truth tables in place and the trunk itself contains zero trainable floating-point parameters. Pretraining from scratch on FineWeb up to 20M tokens and 155M gates, 
    
[^96]: 通过代表性句子抽样审计命名实体识别系统的召回率

    Auditing Recall of Named Entity Recognition Systems via Representative Sentence Sampling

    [https://arxiv.org/abs/2612.25443](https://arxiv.org/abs/2612.25443)

    该论文针对已部署NER系统召回率无法仅凭输出衡量的问题，提出“代表性句子审计”方法——通过标注句子均匀随机样本并校正系统代理值，获得设计无偏的提及总数与设计一致的召回率估计，克服了误报高估和全员漏检导致的不可纠正低估这两类误差。

    

    一个已部署的命名实体识别（NER）系统的漏检不会在其输出中留下任何痕迹，因此其在新颖未标注语料库上的召回率无法仅凭预测结果来衡量。我们在同一语料库上运行多个异构的NER系统，并将它们之间的分歧视为捕获-再捕获数据。我们证明经典的捕获-再捕获估计器在部署场景中会因两个符号相反的误差而失效：误报的单例跨度会以闭式数量使估计值偏高，而所有系统都遗漏的实体提及则导致低估，并且我们证明任何仅基于输出的方法都无法纠正这种低估。标注预测的跨度可以消除第一个误差，但无法消除第二个误差，因为第二个误差源于抽样框架而非估计器本身。因此我们改变了抽样框架：代表性句子审计方法对句子的均匀随机样本进行标注，并校正由系统导出的代理值，从而得到设计无偏的提及总数和设计一致的汇总召回率，两者均带有不确定度区间。（注：原始摘要在此处截断）

    arXiv:2612.25443v1 Announce Type: new  Abstract: A deployed named entity recognition (NER) system's misses leave no trace in its output, so its recall on a new, unlabeled corpus cannot be measured from predictions alone. We run several heterogeneous NER systems on one corpus and treat their disagreement as capture-recapture data. We show that classical capture-recapture estimators fail in deployment through two errors of opposite sign. False-positive singleton spans inflate the estimate by a closed-form amount, and mentions missed by every system cause an underestimate that we prove no output-only method can correct. Labeling predicted spans removes the first error but not the second, because the second lies in the sampling frame rather than the estimator. We therefore change the frame. Representative sentence auditing annotates a uniform sample of sentences and corrects a system-derived proxy, giving a design-unbiased mention total and a design-consistent pooled recall, both with inte
    
[^97]: 零样本大语言模型分类器中的时间准确率变化与提示敏感性

    Temporal Accuracy Changes and Prompt Sensitivity in Zero-Shot LLM Classifiers

    [https://arxiv.org/abs/2612.25438](https://arxiv.org/abs/2612.25438)

    该研究应用已有的比率分解方法来区分零样本大语言模型分类中的类别比例漂移与类别内性能漂移，并发现关于时间准确率变化的结论高度依赖于所选的提示词面板和标签解释方式。

    

    本研究将后期与前期准确率之比称为漂移响应分数（DRS），该指标描述了相对性能变化，但无法区分类别比例的变化与类别内部性能的变化。我们在零样本语言模型分类中研究这一区别，使用在HuffPost、亚马逊评论、Yelp和TweetTopic数据集上的已有预测结果。我们应用一种已确立的比率分解方法，而非提出新的数学恒等式或通用鲁棒性分数。在由三个或四个提示词组成的固定面板上评估的十四个数据集-模型组合表明，研究结论取决于所选的提示词面板以及对标签的解释方式。在基于观测面板构建的模拟中，配对项目自助法区间的经验零假设覆盖率介于93.8%到96.6%之间。受控的构成变化和条件预测偏移实验揭示了一个重要的失效边界：显式的类别支持度筛选很少会……（原文摘要在此处截断）

    arXiv:2612.25438v1 Announce Type: new  Abstract: A later-to-earlier accuracy ratio, termed the Drift Responsiveness Score (DRS) in this study, describes relative performance change, but does not distinguish changing class proportions from changing performance within classes. We study this distinction in zero-shot language-model classification using existing predictions on HuffPost, Amazon reviews, Yelp, and TweetTopic. We apply an established rate decomposition rather than propose a new mathematical identity or a universal robustness score. Fourteen dataset--model cells evaluated over fixed panels of three or four prompts show that conclusions depend on the chosen prompt panel and on the interpretation of the labels. Paired item bootstrap intervals have empirical null coverage between 93.8% and 96.6% in simulations derived from the observed panels. Controlled composition and conditional-prediction shifts expose an important failure boundary: an explicit class-support screen rarely perm
    
[^98]: 面向多轮大语言模型智能体强化学习的事后过程奖励建模

    Hindsight Process Reward Modeling for Reinforcement Learning of Multi-turn LLM Agents

    [https://arxiv.org/abs/2612.25436](https://arxiv.org/abs/2612.25436)

    提出事后过程奖励模型（HPRM），通过修改注意力掩码使每步评分token在单次前向传播中读取完整轨迹，消除了事后标注与PRM读取方式之间的不匹配，从而提升多轮LLM智能体强化学习的效果。

    

    过程奖励模型（PRM）通常被用于为强化学习（RL）训练多轮大语言模型智能体提供步骤级别的奖励。在这项工作中，我们展示了当过程奖励以事后视角进行标注——即通过观察完整轨迹（包括当前步骤之后轨迹如何展开）时，其对强化学习更加有效。然而，现有的PRM方法仅观察轨迹的一部分或以反向方向读取轨迹，导致标注时的轨迹观察方式与PRM读取方式之间存在不匹配，使得这类标签难以被有效利用。为解决这一问题，我们提出了事后过程奖励模型（HPRM），它通过修改注意力掩码，让每个步骤的评分token在单次前向传播中像标注者一样读取整个轨迹，从而高效地消除这一不匹配。在多种智能体领域和模型骨干上，HPRM相较于其他方法提升了标签预测的准确性。

    arXiv:2612.25436v1 Announce Type: cross  Abstract: Process reward models (PRMs) are commonly employed to provide step-level rewards for training multi-turn LLM agents with reinforcement learning (RL). In this work, we show that process rewards are more effective for RL when labeled in hindsight by observing the full trajectory, including how it unfolds after the current step. However, prior PRM approaches observe only part of the trajectory or read it in the reverse direction, creating a mismatch between how the trajectory is observed when assigning labels and how the PRM reads it, which makes it hard to leverage such labels effectively. To address this, we propose the Hindsight Process Reward Model (HPRM), which resolves this mismatch efficiently by letting the scoring token at each step read the entire trajectory as the labeler does within a single forward pass via a modified attention mask. Across various agentic domains and model backbones, HPRM improves label prediction over other
    
[^99]: CulTURLU：学习土耳其文化，保持通用技能

    CulTURLU: Learning Turkish Culture, Keeping General Skills

    [https://arxiv.org/abs/2612.25428](https://arxiv.org/abs/2612.25428)

    该研究构建了土耳其文化数据集CulTURLU-Corpus，并在混合多语言数据上训练小型开放模型，通过强化学习、蒸馏和权重合并恢复通用能力，在显著提升土耳其文化知识准确率的同时保持了模型的通用技能。

    

    开放的语言模型主要在英文文本上训练，对于土耳其语等代表性不足的语言，模型往往给出流畅但关于其文化不正确的答案。研究目标是训练出对土耳其文化具有丰富知识、同时保持通用技能的小型开放模型。该研究构建了一个土耳其文化数据集CulTURLU-Corpus，其数据源自维基百科、教科书、新闻文本和词典，每个示例均由源文本生成，并通过单独的模型或程序进行验证。研究使用1、2（有效）和40亿参数规模的Gemma模型，在该数据与英文及通用土耳其语数据的混合语料上进行训练，并通过强化学习、从更大教师模型蒸馏以及与原始指令微调模型进行权重合并来恢复受损的技能。在包含1000道土耳其文化问题的CulTURLU-Bench测试集上，40亿参数模型的准确率从0.528提升至0.653，20亿参数模型从0.498提升至0.588。

    arXiv:2612.25428v1 Announce Type: cross  Abstract: Open language models are trained mostly on English text and often give fluent but incorrect answers about the culture of less-represented languages such as Turkish. The goal was to produce small open models with strong knowledge of Turkish culture that keep their general skills. A Turkish culture dataset, CulTURLU-Corpus, was built from Wikipedia, textbooks, news texts and dictionaries, with every example generated from a source text and verified by a separate model or by a program. Gemma models with 1, 2 (effective) and 4 billion parameters were trained on this data mixed with English and general Turkish data, and the weakened skills were recovered with reinforcement learning, distillation from a larger teacher model, and weight merging with the original instruction-tuned model. Accuracy on CulTURLU-Bench, a 1,000-question Turkish culture test, rose from 0.528 to 0.653 for the 4-billion-parameter model, from 0.498 to 0.588 for the 2-b
    
[^100]: 实体J空间是输出接口，而非记忆位置上与消费者无关的编码

    Entity J-Space Is an Output Interface, Not the Consumer-Independent Code at the Memory Position

    [https://arxiv.org/abs/2612.25419](https://arxiv.org/abs/2612.25419)

    该论文利用LateBind任务设置了一个输出空间未参与定义J空间的“留出消费者”，证明语言模型记忆位置上的实体J空间并非独立于消费者的共享工作空间编码，而只是面向词汇输出的读出接口。

    

    近期研究提出，通过雅可比透镜发现的方向——即所谓的J空间——构成了语言模型中的全局工作空间：一种被众多下游计算读取的共享表征。然而，由于J空间是依据其对未来词元logits的影响来定义的，它也可能只是更深层次共享表征的一种特定于词汇表的读出。我们用一个“留出的消费者”来检验这一点：真正的共享表征应当能够因果地控制一个其输出空间并未参与定义该表征的读取者。在LateBind任务中，Transformer需要在被告知是命名实体还是对实体执行操作之前先存储该实体，其中操作通过一个独立的、非词汇的输出头完成，该头的映射在每个回合中都会被重新随机化，且注意力掩码使存储状态成为通往任一输出的唯一路径。在同时以两种输出训练的模型中，替换拟合出的J成分对1,024个反事实动作的改变为0个，而替换其补集则能达到与全状态替换相同的效果。一个从自然……拟合出的紧凑子空间……（原文摘要在此处截断）

    arXiv:2612.25419v1 Announce Type: cross  Abstract: Recent work proposes that the directions found by the Jacobian lens, called J-space, form a global workspace in language models: a shared representation that many downstream computations read. Because J-space is defined by its effect on future token logits, it may instead be a vocabulary-specific readout of a deeper shared representation. We test this with a held-out consumer: a shared representation should causally control a reader whose output space played no part in defining it. In LateBind, a transformer stores an entity before it is told whether it must name it or act on it through a separate, non-vocabulary head whose mapping is re-randomized every episode, and an attention mask makes the stored state the only path to either output. In models trained with both outputs, patching the fitted J component changes 0/1,024 counterfactual actions while patching its complement matches a full-state patch. A compact subspace fitted from nat
    
[^101]: RoVeRSI：基于批量数据流中噪声反馈的滚动验证递归自我改进

    RoVeRSI: Rolling-Verified Recursive Self-Improvement from Noisy Feedback in Batched Data Streams

    [https://arxiv.org/abs/2612.25282](https://arxiv.org/abs/2612.25282)

    本文提出RoVeRSI方法，通过滚动验证机制，使AI智能体能够在批量数据流中利用日常交互产生的噪声反馈实现持续的递归自我改进，而无需昂贵的人工审查。

    

    递归自我改进（RSI）使AI智能体能够利用对其行为的反馈来修改自身的配置，为减少人工工程的自动化改进提供了一条路径。在工业系统中，随着用户需求和运行条件的变化，这种改进必须持续进行。为这种持续演进提供高质量反馈可能需要昂贵的人工审查或专门的评估基础设施。一个更自然的选择是利用通过日常用户和系统交互产生的反馈，这些反馈能够反映部署环境中不断变化的需求和条件。然而，这些容易获取的信号往往是含噪声的，例如不完整、不一致或不正确。尽管许多RSI方法已经通过在固定任务集上针对可靠反馈反复优化智能体而展示了收益，但将相同的过程应用于噪声反馈可能会奖励那些复现反馈中错误的修改（原文摘要在此处截断）。

    arXiv:2612.25282v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) enables AI agents to revise their own configurations using feedback on their behavior, offering a path to automated improvement with less manual engineering. In industrial systems, this improvement must continue as user needs and operating conditions change. Providing high-quality feedback for such ongoing evolution can require costly human review or specialized evaluation infrastructure. A more natural choice is to leverage feedback that is generated through everyday user and system interactions and can reflect the evolving needs and conditions of the deployment environment. Yet these readily available signals are often noisy, e.g., incomplete, inconsistent, or incorrect. Although many RSI methods have demonstrated gains by repeatedly optimizing agents against reliable feedback on fixed task sets, applying the same process to noisy feedback can reward a modification for reproducing an error in the feedba
    
[^102]: 零熵投机解码

    Zero Entropy Speculative Decoding

    [https://arxiv.org/abs/2612.25280](https://arxiv.org/abs/2612.25280)

    提出零熵投机解码，通过固定随机采样比特使目标模型生成过程确定化并以此构建草稿树，其精确解码算法ZE在Muse Glimmer 30B上实现了比DFlash-2高1.15倍的解码吞吐量。

    

    在投机解码中，一个轻量级的草稿模型提出一系列词元，随后目标语言模型在序列维度上对这些词元进行并行验证。投机解码的一个关键挑战在于目标模型的熵可能很大，其分布不可预测，因此在统计上进行投机十分困难。然而，通过固定用于随机采样的随机比特，目标模型的生成过程变得具有确定性。在本工作中，我们研究了零熵投机解码，这是一类自然的推理算法，利用这种固定的随机性来加速投机。我们的第一个算法——零熵投机——是一种精确解码算法，它以固定随机性为条件来构建草稿树。在单个H100 GPU上针对Muse Glimmer 30B的DFlash-2模型发布的十个基准测试中，ZE实现了DFlash-2解码吞吐量的1.15倍。我们的第二个算法

    arXiv:2612.25280v1 Announce Type: cross  Abstract: In speculative decoding, a lightweight draft model proposes a sequence of tokens that a target language model then verifies in parallel across the sequence dimension. A key challenge of speculative decoding is the entropy of the target model can be large, the distribution is unpredictable, and therefore speculation is statistically challenging. However, by fixing the random bits used for stochastic sampling, the target rollout becomes deterministic. In this work we investigate Zero Entropy Speculative Decoding, a natural class of inference algorithms that exploits this fixed randomness to accelerate speculation. Our first algorithm, Zero Entropy Speculation (ZE), is an exact decoding algorithm that conditions on the fixed randomness to construct its draft tree. On the ten benchmarks of the DFlash-2 model release for Muse Glimmer 30B on a single H100 GPU, ZE achieves $1.15\times$ the decoding throughput of DFlash-2. Our second algorithm
    
[^103]: TRIDENT：面向令牌高效RAG的选择后证据问责框架

    TRIDENT: Post-Selection Evidence Accountability for Token-Efficient RAG

    [https://arxiv.org/abs/2612.25259](https://arxiv.org/abs/2612.25259)

    TRIDENT通过在Bonferroni误差控制下发出可弃权的结构化支持证书，并将同一冻结分面表复用为令牌高效的多跳问答选择器，解决了RAG中因检索筛选偏差导致引用验证失真的选择后推断问题。

    

    RAG系统通常只在检索和候选筛选已经确定了将被检验的段落之后，才进行引用验证。因此，在随机“段落—声明”对上校准的验证器实际上被应用于一个不同的总体：由检索策略选出的候选段落对。这使得支持性验证成为一个选择后推断问题。我们提出TRIDENT，一个基于契约范围的选择后证据问责框架。Safe-Cover在查询级Bonferroni族错误率（FWER）控制下发出结构化分面支持证书，或在已记录契约无法证明支持时选择弃权。Pareto-Knapsack放宽认证要求，并将同一冻结的分面表用作令牌高效的多跳问答选择器。在HotpotQA、2Wiki和MuSiQue数据集上，TRIDENT在部署契约下有效控制了虚假证书的产生，在发出证书时识别出更高质量的与答案相关的片段，并提升了同等令牌预算下多跳问答的性能前沿。

    arXiv:2612.25259v1 Announce Type: cross  Abstract: RAG systems often verify citations only after retrieval and shortlisting have selected which passages will be tested. A verifier calibrated on random passage--claim pairs is therefore applied to a different population: shortlisted pairs chosen by the retrieval policy. This makes support verification a post-selection inference problem. We introduce TRIDENT, a contract-scoped framework for post-selection evidence accountability. Safe-Cover emits structural-facet support certificates with query-level Bonferroni FWER control, or abstains when the logged contract cannot certify support. Pareto-Knapsack relaxes certification and uses the same frozen facet table as a token-efficient multi-hop QA selector. Across HotpotQA, 2Wiki, and MuSiQue, TRIDENT controls false certificates under deployed contracts, identifies higher-quality answer-linked slices when certificates are emitted, and improves the matched-budget multi-hop QA frontier. The accou
    
[^104]: 我们告诉它不要相信自己，它却依然如此：模型遵循的是所呈现的内容而非书面规则

    We Told It Not to Trust Itself, and It Did Anyway: Models Follow What Is Served Over What Is Written

    [https://arxiv.org/abs/2612.25252](https://arxiv.org/abs/2612.25252)

    研究发现，即便存在书面规则要求模型优先采信用户记录，模型仍倾向于遵循实际呈现给它的最新冲突记录；只有把冲突记录的日期标注为最旧，才能真正在所有模型上提升对用户指令的遵循准确率。

    

    编码助手会将笔记保存在记忆文件中，既包括用户告诉它的内容，也包括它自己得出的结论，并在之后重新读取这些笔记。让用户的话保持优先的一个简单方法是标记用户的笔记，并以书面形式告诉模型用户的记录优先。如果用户将截止日期改到了周五，而较早的助手笔记上写的是周四，那么该规则会告诉模型回答周五。我们测试了模型是否遵循这种“书面”规则。我们从维基百科编辑历史构建记录列表，将最新的值视为用户的记录，并添加一条包含模型自身取值的冲突记录。在七个开源模型上，为每条记录添加标签几乎不改变准确率，而优先级指令也仍留下大量错误。模型遵循的是“所呈现”的内容。即使有标签和指令，模型也常常根据日期最新的冲突记录作答；相反，若将该冲突记录的日期标注为最旧，则能在所有模型上提升准确率。

    arXiv:2612.25252v1 Announce Type: cross  Abstract: A coding assistant saves notes in a memory file, both what the user told it and what it concluded, and rereads them later. A simple way to keep the user's word first is to mark the user's notes and tell the model in writing that they come first. If the user moved a deadline to Friday but an older assistant note says Thursday, that rule tells the model to answer Friday. We test whether models follow such a `written' rule. We build record lists from Wikipedia edit histories, treat the newest values as the user's records, and add one conflicting record holding the model's own value. Across seven open models, labelling every record barely changes accuracy, and the priority instruction leaves many errors. The model follows what is `served'. Even with the label and instruction in place, models often answer from a conflicting record dated newest, and giving it the oldest date instead raises accuracy on every model. On a second record set, whe
    
[^105]: 人工智能时代地球与空间科学中科学有效性与同行评议的维护

    Preserving Scientific Validity and Peer Review in the Earth and Space Sciences in the Era of AI

    [https://arxiv.org/abs/2612.25251](https://arxiv.org/abs/2612.25251)

    该论文指出AI生成内容正冲击地球与空间科学的同行评议体系，主张放弃清除AI的徒劳尝试，转而构建一个能与AI密集型研究时代同步扩展的弹性科学验证系统。

    

    正如Csiszar（2016）恰当地指出，同行评议历史上的关键时刻出现在科学的公共地位被重新协商之时。在此，我们认为我们正身处这样一次转变之中。科学可靠性的公信力正在经受可重复性危机的考验，这场危机由大数据革命和AI生成研究的快速涌入所驱动。由于生成式AI目前已渗透到研究生命周期的每一个阶段，包括论文稿件本身的大规模起草，传统的以稿件为中心的出版体系已无法跟上这一步伐。与其徒劳地试图将生成式AI从学术出版物中彻底清除，我们的目标应当是构建一个能够与AI主导的未来同步扩展的弹性验证系统。为实现这一目标，我们提出通过基于引用信息的充分性评估和按目的分层的……（摘要原文在此处被截断）

    arXiv:2612.25251v1 Announce Type: cross  Abstract: It has been aptly suggested by Csiszar (2016) that pivotal moments in the history of peer review occurred when the public status of science was being renegotiated. Here, we argue that we are living through one such transition. Trust in the reliability of science is being tested by a crisis in reproducibility, driven by the big data revolution and the rapid influx of AI-generated research. Because generative AI is now producing content across every stage of the research lifecycle, including the mass drafting of manuscripts themselves, the traditional manuscript-focused publishing enterprise can no longer keep pace. Rather than attempting the futile task of eliminating generative AI from scholarly publications, our goal must be to create a resilient validation system that can scale alongside an AI-heavy future.   To achieve this, we propose redefining scientific curation through citation-informed adequacy assessments and purpose-stratifi
    
[^106]: 存在分歧的维基：多元主义作为审议型知识系统的表示原语

    Wikis That Disagree: Pluralism as a Representation Primitive for Deliberative Knowledge Systems

    [https://arxiv.org/abs/2612.25242](https://arxiv.org/abs/2612.25242)

    论文提出 Mushawara 系统，主张将多元主义作为共享知识库中每条记录的模式级表示原语而非路由逻辑，从而在利益相关者结论分歧的多元领域中忠实保留各立场的归因信息。

    

    arXiv:2612.25242v1 公告类型：cross（跨列表）摘要：协作式信息系统日益依赖由大语言模型（LLM）策展的共享知识库：这类受模式约束的档案能够在多次查询之间积累结构化证据，而不是在每次调用时从零重新推导。在多元主义领域中——即利益相关者共享相同证据却得出实质性不同结论的领域——此类系统面临一个结构性问题：将各利益相关者的立场合并为单一共享记录会破坏区分不同立场的归因信息，而任何检索或推理层都无法重建在策展阶段就已被丢弃的归因。本文要探讨的问题是：相较于将多元主义编码为仅处理预期查询类型的路由逻辑，将多元主义编码为共享知识库中每条记录的模式约束，是否会改变系统能够忠实报告的内容。我们提出了 Mushawara 系统，并在伊斯兰法学中实例化了这一设计——这是一个拥有四个法律学派的领域。

    arXiv:2612.25242v1 Announce Type: cross  Abstract: Cooperative information systems increasingly rely on LLM-curated shared knowledge bases: schema-constrained archives that accumulate structured evidence across queries rather than re-deriving it from scratch on every call. In pluralistic domains, where stakeholders share the same evidence but reach materially different conclusions, such systems face a structural problem: consolidating per-stakeholder positions into a single shared record destroys the attribution that distinguishes one position from another, and no retrieval or reasoning layer can reconstruct attribution that was discarded at curation time. The question is whether encoding pluralism as a schema constraint on every record in the shared knowledge base changes what a system can faithfully report, compared to encoding it as routing logic that handles only anticipated query types. We present Mushawara and instantiate the design in Islamic jurisprudence, a domain with four li
    
[^107]: 细粒度受众画像如何塑造大语言模型的受众模拟：一项关于中国文化短视频的研究

    How Fine-Grained Audience Profiling Shapes LLM Audience Simulation: A Study of Chinese Cultural Short Videos

    [https://arxiv.org/abs/2612.25202](https://arxiv.org/abs/2612.25202)

    本研究基于人类受众真实评价，通过多条件对比实验证明，细粒度受众画像能显著降低大语言模型在模拟中国文化短视频受众评价时的预测误差，使模型评估更贴近真实人类评分。

    

    短视频已成为传播中华文化的重要媒介，然而对其传播效果的评估长期以来依赖于人类受试者测试，这种方式成本高昂。本研究聚焦中国文化短视频，利用真实人类受众的评价，考察细粒度受众画像如何影响大语言模型（LLM）在受众模拟中的表现。研究在多种实验条件下比较了五个大语言模型，包括完整角色设定条件、画像消融条件、思维链（Chain of Thought）提示以及粗粒度基线。性能评估采用平均绝对误差、标量评分的完全匹配率、标量评分的±1容差率以及情感类型准确率等指标。结果表明，细粒度受众画像能够降低大多数模型的预测误差，使模型生成的评价更接近人类评分。在各画像组件中……

    arXiv:2612.25202v1 Announce Type: cross  Abstract: Short videos have become an important medium for disseminating Chinese culture, yet evaluating their communication effectiveness has long relied on human-subject testing, which is often costly. Focusing on Chinese cultural short videos, this study draws on evaluations from human audiences to examine how fine-grained audience profiles affect the performance of large language models (LLMs) in audience simulation. Five LLMs are compared across multiple experimental conditions, including the full persona condition, profile-ablation conditions, Chain of Thought prompting, and coarse-grained baselines. Performance is evaluated using mean absolute error, exact match rate for scalar ratings, +/-1 tolerance rate for scalar ratings, and emotion-type accuracy. The results show that fine-grained audience profiles reduce prediction errors for most models, bringing model-generated evaluations closer to human ratings. Among the profile components, de
    
[^108]: 社交机器人上的大语言模型：远程部署的代价与一种预构建决策流程

    Large Language Models on Social Robots: The Cost of Remote Placement and a Pre-Build Decision Procedure

    [https://arxiv.org/abs/2612.25201](https://arxiv.org/abs/2612.25201)

    本综述发现社交机器人远程部署大语言模型使响应延迟成为主要交互失败原因、情感与关系性主张证据不足，并提出一套构建前决策流程（Pre-Build Decision Procedure），帮助开发者在设计阶段就权衡本地与远程部署的取舍。

    

    2023年至2026年间，社交机器人领域通过将大语言模型置于设备之外（远程部署）的方式引入了这些模型；本批判性综述追问这种部署方式在部署、交互和证据层面付出了什么代价。本文从四个方面研读文献：计算在哪里运行、交互如何失败、关于情感的声称与实际测量内容之间的差距，以及证据的强度。该研究语料库收敛于一种统一架构：语音识别、语言模型和语音合成通过远程调用串联成链。因此，响应时间是一种链式属性，且报告的失败主要涉及时间延迟而非理解能力。情感被声称是一种能力，但证据主要体现在用户对机器人的感知上。计算按功能划分：感知通常在机器人本体上运行，而认知则在设备之外。关系性主张则依赖于单次会话的证据。这些问题并非被隐瞒，以往的综述已经指出了它们；然而，该语料库中没有任何一篇系统论文对此采取实际行动。（注：原摘要在此处截断）

    arXiv:2612.25201v1 Announce Type: cross  Abstract: Between 2023 and 2026, social robotics adopted large language models by placing them off the device; this critical review asks what that placement cost in deployment, interaction, and evidence. It reads the literature for four things: where computation runs, how interaction fails, what affect is claimed against what is measured, and how strong the evidence is. The corpus converged on one architecture: speech recognition, a language model, and speech synthesis chained through remote calls. Response time is therefore a chain property, and reported failures concern timing, not comprehension. Affect is claimed as a competence but evidenced predominantly in how users perceive the robot. Computation splits by function, with perception typically on the robot and cognition off it. Relational claims rest on single-session evidence. None of this is hidden; prior reviews say so. Yet no system paper in this corpus acts on it. On-device components 
    
[^109]: 检索有用性作为小型RAG模型的自动偏好信号

    Retrieval Usefulness as an Automatic Preference Signal for Small RAG Models

    [https://arxiv.org/abs/2612.25176](https://arxiv.org/abs/2612.25176)

    该论文提出将检索有用性（通过对比有/无检索条件下答案的精确匹配与token-F1分数）作为自动偏好信号来构建DPO训练配对，从而在无需人工偏好标注的情况下显著提升小型RAG模型的词汇匹配性能，但语义层面的提升有限。

    

    检索有用性能否在无需人工偏好标注的情况下，为小型检索增强生成（RAG）模型提供一种自动的偏好信号？我们从无标注的段落中生成合成问题与参考资料，对比使用检索与不使用检索所生成的答案，并利用事后精确匹配和token-F1分数来构建直接偏好优化（DPO）训练配对。两个候选答案在生成过程中均未看到合成参考资料。最终的混合来源数据池包含来自SQuAD、TriviaQA和HotpotQA证据的111,096个去重配对。在一个固定的2,000个问题的SQuAD评估中，DPO使Qwen2.5-1.5B的RAG F1分数从0.2347提升至0.3359，使Llama-3.2-1B从0.1535提升至0.2578。随机化偏好方向则会消除词汇层面的增益。然而，自动化的语义正确性差异仅为+0.60个百分点，其95%置信区间为[-0.79, +2.04]；一项对来源盲测的作者比较也未发现明显差异。

    arXiv:2612.25176v1 Announce Type: cross  Abstract: Can retrieval usefulness provide an automatic preference signal for small retrieval-augmented generation (RAG) models without human preference annotation? We generate synthetic questions and references from unlabelled passages, compare answers generated with and without retrieval, and use post-hoc exact-match and token-F1 scores to construct Direct Preference Optimization (DPO) pairs. Neither candidate sees the synthetic reference during generation. The final mixed-source pool contains 111,096 deduplicated pairs from SQuAD, TriviaQA and HotpotQA evidence. On a fixed 2,000-question SQuAD evaluation, DPO increases RAG F1 from 0.2347 to 0.3359 for Qwen2.5-1.5B and from 0.1535 to 0.2578 for Llama-3.2-1B. Randomising preference directions removes the lexical gain. However, the automated semantic-correctness difference is only +0.60 percentage points, with a 95% interval of [-0.79, +2.04]; an origin-blinded author comparison also finds no de
    
[^110]: 沉默的建构者：人设提示的大语言模型使少数群体人口与社会苦难隐形

    Architect of Silence: Persona-prompted Large Language Models Make Minority Population and Social Suffering Invisible

    [https://arxiv.org/abs/2612.25166](https://arxiv.org/abs/2612.25166)

    研究发现，人设提示的大语言模型在模拟人口时无法充分代表少数群体身份及其社会苦难，使这些群体在社会科学模拟中“隐形”。

    

    本研究旨在定量考察基于人设（persona）提示的大语言模型（LLM）能否以及在多大程度上表征少数群体身份并模拟人群的生活经历，包括童年不良经历、近期生活事件以及与健康相关的状况。我们向四个大语言模型（Llama 3.3 70B Instruct、GPT-6 Astra、Claude Opus 5 和 Gemini 3.8 Flash）提供了来自 Nemotron-Personas-Korea（NPK）数据集的人设信息，包括社会人口学属性和非结构化叙述。随后我们提出了31个问题，其中大部分取自韩国的全国性调查。从100万个NPK人设中，为主要模型Llama 3.3随机抽取了10,000个样本，其余三个模型使用了其中1,000个子集。LLM生成的回答与（1）人口普查数据比较以评估少数群体的代表性，以及（2）全国代表性数据集比较以评估生活经历的再现。

    arXiv:2612.25166v1 Announce Type: cross  Abstract: This study aimed to quantitatively examine whether and to what extent persona-prompted large language models (LLMs) can represent minority identities and simulate the life experiences of a human population, including adverse childhood experiences, recent life events, and health-related conditions.   We provided four LLMs (Llama 3.3 70B Instruct, GPT-6 Astra, Claude Opus 5, and Gemini 3.8 Flash) with persona information, comprising sociodemographic attributes and unstructured narratives, drawn from the Nemotron-Personas-Korea (NPK) dataset. We then asked 31 questions, mostly adopted from national surveys of South Korea. From 1 million NPK personas, 10,000 were randomly sampled for the primary model, Llama 3.3, and a subset of 1,000 was used for the other three models. LLM-generated responses were compared (1) with the Census for the representation of minority groups, and (2) with nationally representative datasets for life experiences a
    
[^111]: 面向临床预测的智能体大语言模型校准

    Calibrating Agentic LLMs for Clinical Prediction

    [https://arxiv.org/abs/2612.25160](https://arxiv.org/abs/2612.25160)

    提出C²Align框架，通过条件性理论分析并协同对齐任务同质LLM智能体集成与工具增强智能体两个互补分支，在保持甚至提升判别性能的同时，显著优化智能体大语言模型在临床预测中的校准性能。

    

    智能体大语言模型（LLMs）在利用真实世界临床数据进行临床预测方面展现出巨大前景。然而，近期研究主要考察的是其判别性能，其校准性能（即预测概率是否能准确反映绝对临床风险）在很大程度上仍属未知。这一空白限制了此类模型在高风险医疗场景中的应用，而在这些场景中，校准良好的风险估计对于指导治疗和预防决策至关重要。在本工作中，我们对智能体LLM架构、任务知识和工具使用如何影响临床预测中的校准性能进行了条件性理论分析。基于这些分析，我们提出了 C²Align——一个兼顾校准与临床对齐的框架，在保持甚至提升判别性能的同时优化校准。C²Align 对齐两个互补的智能体分支：一个由任务同质的 LLM 智能体组成的集成，以及一组……

    arXiv:2612.25160v1 Announce Type: new  Abstract: Agentic Large Language Models (LLMs) show great promise in clinical prediction using real-world clinical data. While recent studies have primarily examined their discrimination performance, their calibration performance (that is, whether predicted probabilities accurately reflect absolute clinical risk) remains largely unknown. This gap limits their use in high-stakes medical settings, where well-calibrated risk estimates are essential for guiding treatment and prevention decision-making. In this work, we provide conditional theoretical analyses of how agentic LLM architectures, task knowledge, and tool use affect calibration performance in clinical prediction. Motivated by these analyses, we propose $C^2$Align, a Calibrated and Clinically Aligned framework, to optimize calibration while maintaining or even improving discrimination. $C^2$Align aligns two complementary agent branches: an ensemble of task-homogeneous LLM agents and a set o
    
[^112]: 让步厌恶：为什么持怀疑立场的语言模型人格会拒绝真实主张

    Concession Aversion: Why Skeptical Language Model Personas Reject True Claims

    [https://arxiv.org/abs/2612.25095](https://arxiv.org/abs/2612.25095)

    该论文发现并命名了“让步厌恶”现象——怀疑型人格提示会使语言模型系统性拒绝真实主张，同时证明一条简单的无标签核查指令或对最后提示位置的激活替换即可几乎完全消除这一失败。

    

    arXiv:2612.25095v1 公告类型：新 摘要：即使线性探针能够从模型的提示状态中预测出真伪标签，怀疑型人格仍可能拒绝承认一条真实的主张。我们将这种未能承认正确观点的失败称为“让步厌恶”。在俄语主张上，经人格提示的 Gemma-4-31B 基础模型及其低秩适配（LoRA）版本均驳斥了 60 条迷思中的 59 条，但仅确认了 60 条真实陈述中的 34 条。一条不带标签的核查指令使两者在 120 条俄语项目上全部给出了正确的口头立场，在英语项目上，基础模型和适配器分别达到 119/120 和 120/120 的正确率。在 BF16 基础模型上，将每一层的最后一个提示位置替换为同一主张经核查版本的状态，可在 120/120 的俄语项目和 118/120 的英语项目上获得正确的口头立场。在另一项独立实验中，三个旗舰模型根据一个训练后适配器的谱特征给出了权重编辑方案，最高的自动严格评分为 203/240，相比之下固定消融为 200 分，基础模型为 196 分，完整适配器为 194 分。

    arXiv:2612.25095v1 Announce Type: new  Abstract: A skeptical persona can evade a true claim even when a linear readout predicts the truth label from its model's prompt state. We call the failure to acknowledge a correct viewer Concession Aversion. On Russian claims, both a persona-prompted Gemma-4-31B base model and its low-rank adaptation (LoRA) refuted 59/60 myths but affirmed only 34/60 truths. A tagless checking instruction gave correct spoken stance on 120/120 Russian items for both, and on 119/120 and 120/120 English items for the base and adapter. On the BF16 base, replacing the last prompt position at every layer with the state from the checked version of the same claim yielded correct spoken stance on 120/120 Russian and 118/120 English items. In a separate experiment, three flagship models prescribed weight edits from a trained adapter's spectral profile. The highest automatic strict score was 203/240, compared with 200 for a fixed ablation, 196 for base, 194 for the full ada
    
[^113]: 固定惩罚探针下向量长度会改变MTEB分类任务的排名

    Vector length shifts MTEB classification rankings under a fixed-penalty probe

    [https://arxiv.org/abs/2612.23818](https://arxiv.org/abs/2612.23818)

    该论文发现MTEB分类任务的排名对向量长度敏感：将返回未归一化向量的模型以单位长度重新评分后，37个模型中有30个排名下降（最多下降58位），且共有715个模型对交换了顺序，表明向量长度会显著改变固定惩罚探针下的MTEB分类排名。

    

    用于文档路由和筛选的文本嵌入模型通常通过大规模文本嵌入基准（MTEB）来选择。其分类任务通过在每个类别的少量冻结向量上训练带有固定 $\ell_2$ 惩罚的逻辑回归探针来为模型打分，而将向量缩放 $c$ 倍等价于将该惩罚除以 $c^2$。对所有包含分类分数的254个英语模型进行审计后发现，58个模型根据其配置返回未归一化的向量，另有7个模型可能也是如此。通过基准自身的流程对其中37个模型重新评分，将每个向量归一化为单位长度（83%的官方任务分数在半分以内复现）。在单位长度下，所有37个模型在Banking77上的准确率均下降，而35个模型在TweetSentimentExtraction上的准确率上升。在七任务分类排名中，Kendall's $\tau_b$ 为0.955，共有715个模型对交换了排名顺序。37个模型中有30个排名下降，最多下降58位。

    arXiv:2612.23818v1 Announce Type: new  Abstract: Text-embedding models for routing and filtering documents are often chosen with the Massive Text Embedding Benchmark (MTEB). Its classification tasks score a model by training a logistic-regression probe with a fixed $\ell_2$ penalty on a few frozen vectors per class, and rescaling the vectors by $c$ is equivalent to dividing that penalty by $c^2$. An audit of the 254 English models with all classification scores finds 58 that return unnormalised vectors by their configuration and 7 more that probably do. Thirty-seven of them were re-scored through the benchmark's own pipeline with each vector normalised to unit length (83% of official task scores reproduce within half a point). At unit length, Banking77 accuracy falls for all 37 models and TweetSentimentExtraction accuracy rises for 35. In the seven-task classification ranking, Kendall's $\tau_b$ is 0.955 and 715 model pairs swap order. Thirty of the 37 models fall, by up to 58 places, 
    
[^114]: 思维链依赖性并不能保证可监控性

    Chain-of-Thought Reliance does not Guarantee Monitorability

    [https://arxiv.org/abs/2612.22997](https://arxiv.org/abs/2612.22997)

    本文首次系统实证研究发现，提高任务难度和思维链依赖性并不能保证模型的可监控性，在某些情况下甚至会使其降低多达30个百分点。

    

    思维链可监控性是指监控者能够判断模型是否正在采取不良行为的能力。该领域一个普遍的假设是：模型在处理困难任务时更易于被监控。因为仅仅提高任务难度会增加模型对思维链的依赖，而这反过来使思维链更可被监控——因为此时思维链无法被用于事后合理化。我们发现这种乐观的观点在实践中往往并不成立。本文首次对可监控性如何随任务难度和思维链依赖性变化进行了系统的实证研究。在基于提示的可监控性评估中（即监控模型是否使用了带有偏置性的输入特征），增加思维链依赖性并不能提高可监控性，甚至可能使其降低多达30个百分点。在某些设置中，这种下降与模型为更困难的任务生成更长的思维链相关；针对此，我们提出了一个简单的截断启发式方法。

    arXiv:2612.22997v1 Announce Type: new  Abstract: A prevailing hypothesis in chain-of-thought (CoT) monitorability, the ability of a monitor to determine whether a model is taking an undesirable action, is that models are more monitorable when working on difficult tasks. Simply increasing task difficulty increases a model's reliance on its CoT, which in turn makes the CoT more monitorable because it cannot be used for post-hoc rationalization. We find that this optimistic view often does not play out in practice. This paper presents the first systematic, empirical study of how monitorability varies with task difficulty and CoT reliance. In hint-based monitorability evaluations, which monitor for a model's usage of a biasing input feature, increasing CoT reliance does not improve monitorability, and can even reduce it by up to 30 percentage points. In some settings, this decrease is correlated with models generating longer CoTs for more difficult tasks; we propose a simple truncation heu
    
[^115]: 超越完成任务本身：解耦智能体的任务成果与其感知和行动方式

    Beyond Getting It Done: Decoupling What Agents Achieve from How They See and Act

    [https://arxiv.org/abs/2612.22981](https://arxiv.org/abs/2612.22981)

    ScreenPlay基准通过在截图GUI界面与文本符号界面上运行相同的游戏任务，证明智能体的任务求解能力与界面交互能力可以解耦——更换界面会改变模型表现的排名。

    

    任务完成与基于视觉的界面控制是计算机使用智能体相关但不同的两个目标。当智能体在计算机任务上失败时，仅凭结果无法判断困难究竟在于求解任务本身还是在于与界面的交互。我们提出了ScreenPlay基准，包含来自六个原生开源游戏项目的90个任务，采用截图观察、键盘鼠标控制以及原生结果验证。对于其中45个任务，我们在保持初始场景、游戏规则和目标不变的前提下，额外提供了自然语言状态和有界符号动作。在五个被评估的模型中，改变界面会改变获胜者——尽管每个模型都有所提升。在45个配对任务上，GPT-6 Sol以84.4%的成绩领先GUI执行，但其提升后的文本得分86.7%在五个模型中排名最后；DeepSeek V4.1 Flash则从75.6%提升至95.6%，在文本模式中处于领先。这些整体提升也掩盖了……（原文摘要在此处截断）

    arXiv:2612.22981v1 Announce Type: new  Abstract: Task completion and visually grounded interface control are related but distinct objectives for computer-use agents. When an agent fails a computer task, the outcome alone does not reveal whether the difficulty lies in solving the task or interacting with its interface. We introduce ScreenPlay, a benchmark of 90 tasks from six native open-source game projects, with screenshot observations, keyboard-and-mouse control, and native outcome verification. For 45 tasks, we additionally provide natural-language states and bounded symbolic actions while preserving the initial scenarios, game rules, and goals. Across five evaluated models, changing the interface changes the winner---even though every model improves. On the 45 paired tasks, GPT-6 Sol leads GUI execution at 84.4\%, yet its improved text score of 86.7\% ranks last among the five models; DeepSeek V4.1 Flash rises from 75.6\% to lead in text at 95.6\%. These aggregate gains also concea
    
[^116]: 低资源语言多轮指令遵循中的多语言能力评估

    Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages

    [https://arxiv.org/abs/2612.22364](https://arxiv.org/abs/2612.22364)

    该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。

    

    多轮指令遵循基准测试主要以英语进行评估，导致大型语言模型在许多非洲语言中的行为尚未得到充分检验。我们构建了80个双轮MT-Bench题目的斯瓦希里语、卢干达语和基尼亚卢旺达语平行版本，并将一个专有生成模型与两个开源权重的Qwen2.5模型进行比较。我们使用单个LLM评判者对2,560条题目-轮次回复进行评分。专有模型在四种语言中的平均得分为8.58-8.99，而Qwen模型在英语中的得分为5.79-6.35，在三种非洲语言中的得分仅为1.18-2.71，表明存在显著的跨语言差距。将Qwen模型规模从7B增加到14B，在英语中平均得分提高0.56，在斯瓦希里语中提高0.47，但在卢干达语和基尼亚卢旺达语中仅提高0.05和0.06。

    arXiv:2612.22364v1 Announce Type: cross  Abstract: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda.
    
[^117]: 重新思考循环Transformer的深度：机制、能力与计算权衡

    Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs

    [https://arxiv.org/abs/2612.21644](https://arxiv.org/abs/2612.21644)

    本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。

    

    不同输入进行预测所需的计算量可能相差很大，然而传统Transformer对每个token都经过相同数量的层进行处理。循环Transformer可以通过将共享的层块反复应用于不断演化的表示来改变其计算深度。本文梳理了循环Transformer的发展脉络——从机器翻译中关于权重共享和自适应计算的早期工作，到近来通过在推理时增加深度来提升推理能力的尝试。模型在什么条件下能够通过比训练时更多次地运行同一个层块来解决更难的问题？我们通过考察架构与训练如何塑造模型保留和复用中间结果的能力来探讨这一问题。在语言、视觉、多模态推理和具身控制等领域，我们比较了模型如何利用这些中间结果来检索相关事实、优化空间预测……

    arXiv:2612.21644v1 Announce Type: new  Abstract: The amount of computation needed to make a prediction can vary considerably across inputs, yet a conventional Transformer processes every token through the same number of layers. A looped Transformer can vary its computational depth by repeatedly applying a shared block of layers to an evolving representation. This paper traces the development of looped Transformers from early work on weight sharing and adaptive computation in machine translation to recent efforts to improve reasoning by increasing depth at inference time. Under what conditions can a model solve harder problems by running the same block more times than it did during training? We approach this question by examining how architecture and training shape the model's ability to retain and reuse intermediate results. Across language, vision, multimodal reasoning, and embodied control, we compare how models use these results to retrieve related facts, refine spatial predictions,
    
[^118]: 一个模型，两种结论：以精确运气基线衡量GRPO何时锐化、何时拓展

    One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines

    [https://arxiv.org/abs/2612.19439](https://arxiv.org/abs/2612.19439)

    本文利用精确的运气基线在Countdown任务上证明，GRPO的作用取决于输出格式：仅输出答案时它会坍缩到单一答案、只锐化而不拓展能力，而使用推理提示时则能提升整条pass@k曲线、实现真正的能力拓展。

    

    使用可验证奖励的强化学习能够提高模型的pass@1，但它是否也能提高大k值下的pass@k、从而真正拓展模型能解决的问题范围，这一问题仍存争议。我们在可以对不同假设做出精确判定的场景中检验这一问题。在Countdown任务上，使用同一个模型（Qwen3-0.6B）、同一个数据划分、同一套GRPO训练配方和两种输出格式，我们计算了精确的“目标盲”随机机会曲线，将每个训练后的模型与以相同方式解码的基础模型进行配对比较（每个问题采样n=2048个样本，并在k上给出同步置信带），同时将训练种子视为重复实验。最终得到两种结论：在仅输出答案的格式下，GRPO使模型在每个问题上坍缩为单一答案——pass@1从0.025升至0.117，而基础模型在k≥18后即被证明始终更优，且在所有种子和检查点上均如此；而在推理提示下，同样的训练配方提升了整条pass@k曲线（pass@1从0.166升至0.422，pass@1024从0.743升至0.862），在任一解码温度下，直到k=1024的每个k值上都被证明优于基础模型。

    arXiv:2612.19439v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards raises a model's pass@1; whether it also raises pass@k at large k, and so expands what the model can solve, is disputed. We test this question where the alternatives can be made exact. On Countdown, with one model (Qwen3-0.6B), one split, one GRPO recipe and two output formats, we compute exact target-blind chance curves, pair every trained model against the identically decoded base with simultaneous bands over k at n = 2048 samples per problem, and treat training seeds as replicates. Two verdicts result. With answer-only outputs, GRPO collapses onto one answer per problem: pass@1 rises from 0.025 to 0.117 and the base is certified ahead from k = 18 on, in every seed and checkpoint. With a reasoning prompt, the same recipe lifts the whole curve (pass@1 from 0.166 to 0.422; pass@1024 from 0.743 to 0.862), certified ahead at every k up to 1024 against the base at either decoding temperature.
    
[^119]: RuqLM：小型阿拉伯语语言模型中什么在扩展？表层形式与词汇多样性饱和，实体持续性随规模增长

    RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales

    [https://arxiv.org/abs/2612.19103](https://arxiv.org/abs/2612.19103)

    该研究从头训练了五个参数量跨越 40 倍范围的阿拉伯语小型语言模型，发现表层形式与词汇多样性随规模增大而饱和，而实体持续性（叙事一致性）随规模持续提升，并揭示了 1-5 分制 LLM 评审在语法与一致性上触及评分天花板且会系统性夸大创造力评分。

    

    TinyStories 表明，仅有几百万参数的英语语言模型就能生成流畅的故事，并且在 GPT-4 评分下，局部语法比叙事一致性更早达到平台期。这一顺序在阿拉伯语中是否成立尚不清楚：黏着词附接、性数一致以及位置正字法使得即使是表层字符串的构成都十分困难，而 1-5 分制的 LLM 评审量表在简短的合成故事上会触及评分上限。我们在固定的 7680 万 token 预算下（对 50,003 篇合成的现代标准阿拉伯语故事进行六个 epoch 的训练），从头训练了五个阿拉伯语 Transformer 语言模型，参数量跨越 40 倍范围（0.74M 至 29.89M），并用第二个随机种子重新训练了全部五个模型，同时与 token 级别的 5-gram 基线以及高学习率的 0.74M 对照模型进行比较。在 50 篇经人工评分的语料库故事上，一个 70B 的 LLM 评审对语法和一致性给出了 5.00 ± 0.00 的满分（ρ = 0.000），同时将创造力评分夸大了 1.48 分。因此，我们测量……

    arXiv:2612.19103v1 Announce Type: new  Abstract: TinyStories showed that English language models of a few million parameters generate fluent stories and, under GPT-4 grading, that local grammar plateaus earlier than narrative consistency. Whether that order holds in Arabic is less clear: clitic attachment, gender agreement, and positional orthography make even the surface string costly to form, while 1-5 LLM-judge rubrics hit a ceiling on short synthetic stories. We train five Arabic Transformer language models from scratch across a 40x parameter range (0.74M to 29.89M) on a fixed 76.8M-token budget (six epochs over 50,003 synthetic Modern Standard Arabic stories), retrain all five models from a second random seed, and compare against a token-level 5-gram baseline and a high-learning-rate 0.74M control. On 50 human-rated corpus stories, a 70B LLM judge assigns 5.00 +/- 0.00 on grammar and consistency ($\rho = 0.000$) while inflating creativity by +1.48 points. We therefore measure scal
    
[^120]: 携带证明的声明：面向大语言模型数据陈述的声明级验证

    Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements

    [https://arxiv.org/abs/2612.18116](https://arxiv.org/abs/2612.18116)

    该论文提出携带证明的声明（PCC）方法，通过让模型生成声明框架、由确定性渲染器写出事实词语并执行五项机械检查，将验证保证从单个数字扩展到整句声明，无需模型调用即可验证语言模型数据陈述中的事实词与连接词逻辑。

    

    当语言模型基于官方统计数据回答问题时，答案中一个错误的数字可能会误导读者。携带证明数字（PCN）通过将展示的每个数字与权威记录进行核对来解决这一问题。然而，即使句子中的每个数字都经过了验证，句子仍然可能给出错误的国家或错误的变化方向。在本文中，我们提出了携带证明的声明（PCC），它将保证范围从数字扩展到整个声明。在PCC中，模型编写一个声明框架，即一种句子的形状，其中承载事实的词语是对记录的引用或对记录之间已声明关系的引用，然后由一个确定性渲染器写出这些词语。当一个框架通过五项机械检查时即被接受，而像“但是”这样的连接词只有在其所断言的条件成立时才会被接受。验证过程无需调用模型，并且适用于流式输出的答案。我们证明，在关于有限已声明词汇表的五个明确假设下……

    arXiv:2612.18116v1 Announce Type: cross  Abstract: When a language model answers a question from official statistics, a wrong figure in the answer can mislead its reader. Proof-Carrying Numbers (PCN) addresses this by verifying each number shown against an authoritative record. However, a sentence can still give the wrong country or the wrong direction while every number in it is verified. In this paper, we propose Proof-Carrying Claims (PCC), which extends the guarantee from the number to the whole claim. In PCC, the model writes a claim frame, i.e., the shape of a sentence whose fact-bearing words are references to records or to declared relations over them, and a deterministic renderer writes those words. A frame is accepted when five mechanical checks pass, and a connector such as "but" is accepted only when the condition it asserts holds. Verification needs no model call and works on streamed answers. We prove that, under five explicit assumptions about a finite declared vocabular
    
[^121]: MMS-LID中的口音-语言混淆有多普遍？对AfriSpeech-200中非洲口音的广泛扫描

    How Widespread Is Accent-Language Confusion in MMS-LID? A Broad Sweep Across African Accents in AfriSpeech-200

    [https://arxiv.org/abs/2612.17648](https://arxiv.org/abs/2612.17648)

    该研究对MMS-LID模型在AfriSpeech-200的39种非洲英语口音上进行了大规模测试，发现口音-语言混淆现象普遍存在：模型对18种口音在超过半数片段中无法识别英语，且在被强制二选一时，对9种口音有超过四分之一的片段偏向选择说话者母语而非英语。

    

    语言识别（LID）模型经常将带口音的语音标注为说话者的母语，而不是实际所说的语言。我们测量了这种现象在facebook/mms-lid-4017模型上的普遍程度，测试对象为AfriSpeech-200中39种英语口音的所有片段（54,550个片段，2,004名说话者），每个比率先按口音内的说话者取平均，再按口音取平均。在4,017种语言中自由选择时，该模型对于39种口音中的18种，在超过一半的片段中未能识别出英语；然而在平均口音中，仅有4.1%的片段被标注为说话者的母语，且大多数错误被归入少数几个区域枢纽语言（尼日利亚皮钦语、绍纳语、斯瓦希里语）以及奥克语。当被迫在英语和说话者母语之间做选择时（即对其偏好的探测），模型在平均口音中为14.5%的片段选择了母语，在39种口音中有9种口音超过四分之一的片段选择了母语（皮钦语69%，约鲁巴语66%）。三个对照实验对这一结果进行了限定。

    arXiv:2612.17648v1 Announce Type: new  Abstract: Language identification (LID) models often label accented speech as the speaker's native language instead of the language spoken. We measure how common this is for facebook/mms-lid-4017 on every clip of 39 accents of English in AfriSpeech-200 (54,550 clips, 2,004 speakers), averaging each rate over an accent's speakers and then over accents. Choosing freely among its 4,017 languages, the model fails to recognize English in more than half the clips for 18 of 39 accents, yet labels English as the speaker's native language for only 4.1% of clips in the average accent, and most errors go to a few regional hub languages (Nigerian Pidgin, Shona, Swahili) and to Occitan. Forced to choose between English and the native language, a probe of its preference, the model picks the native language for 14.5% of clips in the average accent and for more than a quarter of clips in 9 of 39 accents (Pidgin 69%, Yoruba 66%). Three controls qualify this. The o
    
[^122]: AfricanHealth Lingual：一个面向四种尼日利亚语言的546小时平行朗读式孕产妇与儿童健康语音语料库

    AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages

    [https://arxiv.org/abs/2612.14539](https://arxiv.org/abs/2612.14539)

    本文发布了AfricanHealth Lingual，一个覆盖约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语四种语言、总计546.59小时20万条语音的孕产妇与儿童健康平行朗读语音语料库，通过医生临床审查和统一四阶段平台流程保障了数据质量。

    

    我们推出了 AfricanHealth Lingual，这是一个针对孕产妇健康、儿童健康和疫苗接种交流的平行朗读语音语料库，涵盖四种尼日利亚语言：约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语。该语料库包含来自233名说话者的200,000条语音，总计546.59小时的16 kHz单声道语音，每种语言均衡地包含50,000条语音（约436万个以空格分隔的词元）。经过去标识化处理的英语医疗文本来源于临床问题库、孕产妇健康指南、医学文献、电子病历和聊天机器人对话，这些文本由13位签约女医生和一个内部医生团队在十个工作日内完成了临床审查（140,085条候选文本；106,637条获批提示）。所有四个语言团队均遵循统一的四阶段平台工作流程（母语翻译、翻译校验、语音录制和录制校验），在保留母语正字法和声调符号的同时……

    arXiv:2612.14539v1 Announce Type: new  Abstract: We introduce AfricanHealth Lingual, a parallel scripted speech corpus for maternal health, child health, and vaccination communication in four Nigerian languages: Yoruba, Hausa, Igbo, and Nigerian Pidgin. The corpus comprises 200,000 utterances totaling 546.59 hours of 16 kHz mono speech from 233 speakers, balanced at 50,000 utterances per language (~4.36 million whitespace-delimited tokens). De-identified English healthcare texts from clinical question banks, maternal-health guidelines, medical literature, electronic medical records, and chatbot conversations were clinically reviewed by 13 contracted female physicians and an internal physician team over ten working days (140,085 candidates; 106,637 approved prompts). All four language teams followed a unified four-stage platform workflow (native translation, translation validation, speech recording, and recording validation), preserving native orthography and diacritic tone marks while 
    
[^123]: MoE 模型中专家路由的可预测性有多高？

    How Predictable Is Expert Routing in MoE Models?

    [https://arxiv.org/abs/2612.13265](https://arxiv.org/abs/2612.13265)

    该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。

    

    混合专家模型通过扩展参数而不增加每 token 的计算量，推动了开放语言模型的前沿发展。MoE 系统的许多部分需要在路由器做出选择之前就知道某个 token 将使用哪些专家，这包括从较慢的内存中加载专家、平衡专家负载以及对未来 token 进行推测。这引出了一个基本问题：模型未来的计算有多少已经被其过去所决定？我们在一个统一框架中将这一问题形式化，把路由预测从当前 token 扩展到未来的解码步骤，并测量每个信号在层内、跨层以及跨步骤中对预测未来路由的贡献。在十六个 MoE 模型上的实验表明：(1) 对于下一个 token，约 90% 的专家激活是可预测的，而在 64 步之后这一比例降至仅约 18%；(2) 一个经过训练的预测器可以恢复下一步约一半的可预测性，并且（摘要在此处被截断）

    arXiv:2612.13265v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models have pushed the frontier of open language models by scaling parameters without scaling per-token compute. Many parts of an MoE system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. This raises a basic question: how much of a model's future computation is already decided by its past? We formalize this question in a unified framework that extends routing prediction from the current token to future decoding steps, and we measure how much each signal, within and across layers and steps, contributes to predicting future routing. Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the 
    
[^124]: VoxNexus-MT-0.6B：从结构压缩到超低比特的紧凑多语言翻译

    VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits

    [https://arxiv.org/abs/2612.13263](https://arxiv.org/abs/2612.13263)

    该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。

    

    我们提出了VoxNexus-MT-0.6B，这是一个紧凑的编码器-解码器模型，可在33种语言及文字变体之间进行直接翻译。通过结构压缩、方向感知的多语言监督，以及互补的有监督训练和基于奖励的精细化训练，该模型以6.31亿参数实现了强大的多对多翻译能力。在FLORES和WMT24++的匹配语言子集上，该模型在COMETKiwi-XXL、XCOMET-XXL和MetricX-24-XL的综合得分上超越了被评估的参数量高达20亿的主流开源翻译模型。量化感知训练产生了两个紧凑的部署变体：Q4_0，其翻译质量接近BF16；以及SPT1（稀疏对三元1比特，Sparse-Pair Ternary 1-bit），这是一种新颖的混合精度格式，其MLP权重仅为1.016比特，在极端压缩下仍能保留模型的大部分翻译质量。我们报告了翻译质量、存储权衡以及单线程移动端推理性能。

    arXiv:2612.13263v1 Announce Type: new  Abstract: We present VoxNexus-MT-0.6B, a compact encoder-decoder model for direct translation across 33 languages and script variants. Structural compression, direction-aware multilingual supervision, and complementary supervised and reward-based refinement yield strong many-to-many translation with 631 million parameters. On matched language subsets of FLORES and WMT24++, the model outperforms the evaluated mainstream open-source translation models with up to 2B parameters on aggregate COMETKiwi-XXL, XCOMET-XXL, and MetricX-24-XL scores. Quantization-aware training produces two compact deployment variants: Q4_0, which closely approaches BF16 translation quality, and SPT1 (Sparse-Pair Ternary 1-bit), a novel mixed-precision format with 1.016-bit MLP weights that preserves much of the model's translation quality under extreme compression. We report translation quality, storage tradeoffs, and single-thread mobile inference performance.
    
[^125]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^126]: 学习的KV缓存补偿究竟修复了什么

    What Learned KV-Cache Compensation Actually Repairs

    [https://arxiv.org/abs/2612.11620](https://arxiv.org/abs/2612.11620)

    本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。

    

    压缩预训练Transformer键值（KV）缓存的方法会保留部分历史token并丢弃其余token，许多方法还会为被丢弃的token添加紧凑的补偿，例如它们的平均键和值。无需训练的补偿作用甚微，而我们设计的学习型补偿只有在所有压缩层针对完整模型的预测进行联合校准时才有效；若逐层拟合则毫无增益。我们探究这种校准究竟修复了什么。我们的补偿方法CalKV使用两个小型网络来修正被丢弃token的平均键和值。即使使用另一文档的统计信息（而非其自身的），它仍能保留82-92%的增益，而一个相同大小、不使用任何统计信息的适配器在我们测试的两个模型上均能达到与之相当的效果。因此，联合校准所修复的主要是一种不依赖于被丢弃内容的系统性偏移，这也解释了为什么存储容量大65倍的循环状态并未表现更佳。

    arXiv:2612.11620v1 Announce Type: cross  Abstract: Methods that compress the key-value (KV) cache of a pretrained Transformer keep some past tokens and discard the rest, and many add a compact compensation for the discarded tokens, such as their mean key and value. Training-free compensations help little, and the learned ones we designed help only if all compressed layers are calibrated together against the full model's predictions; fitted layer by layer, they give no gain. We ask what such a calibration repairs. Our compensation, CalKV, corrects the discarded tokens' mean key and value with two small networks. Given another document's statistics instead of its own, it keeps 82-92% of its gain, and an adapter of the same size that sees no statistics matches it on both models we tested. What joint calibration repairs is therefore mostly a systematic shift that does not depend on the discarded content, which explains why a recurrent state that stores 65 times more does no better; the doc
    
[^127]: AV-DuplexBench：全双工视听对话中交互动态的基准测试

    AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue

    [https://arxiv.org/abs/2612.11004](https://arxiv.org/abs/2612.11004)

    提出了AV-DuplexBench——首个全双工视听交互统一基准，沿助手状态、线索模态和预期行为三个正交维度构建2x2x2分类体系，并在845个音视频片段上实例化为9个交互任务，实现了对行为改变与保持的统一评估。

    

    真实世界场景中的自然人类-AI交互本质上是视听性和全双工的：无论处于说话还是静默状态，助手都必须持续整合输入的音频和视觉流，以确定何时改变其行为、何时保持其行为。然而，现有的基准测试仅捕获了部分交互动态，缺乏对助手状态和线索模态下行为改变与保持的统一评估。为了填补这一空白，我们提出了AV-DuplexBench，一个用于全双工视听交互的统一基准。AV-DuplexBench沿着三个正交维度组织交互：助手状态（说话 vs. 静默）、线索模态（音频 vs. 视觉）和预期行为（改变 vs. 保持），形成一个2x2x2的分类体系。这八种组合进一步实例化为9个交互任务，涵盖845个精心筛选的音视频片段。在这些任务中，我们的基准采用任务特定的评估指标。

    arXiv:2612.11004v1 Announce Type: new  Abstract: Natural human-AI interaction in real-world settings is inherently audio-visual and full-duplex: whether speaking or silent, an assistant must continuously integrate incoming audio and visual streams to determine when to change its behavior and when to preserve it. However, existing benchmarks capture only partial interaction dynamics and lack a unified evaluation of both behavioral change and preservation across assistant states and cue modalities. To address this gap, we introduce AV-DuplexBench, a unified benchmark for full-duplex audio-visual interaction. AV-DuplexBench organizes interactions along three orthogonal dimensions: assistant state (speaking vs. silent), cue modality (audio vs. visual), and expected behavior (change vs. preserve), forming a 2x2x2 taxonomy. These eight combinations are further instantiated into nine interaction tasks across 845 curated audio-video clips. Across these tasks, our benchmark employs task-specifi
    
[^128]: 稀有即特异：大语言模型中稀有词上下文的Zipf标度律

    Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models

    [https://arxiv.org/abs/2612.09209](https://arxiv.org/abs/2612.09209)

    该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。

    

    稀有词比高频词携带更多的上下文信息，但究竟多多少，以及语言模型如何利用这些上下文，此前一直没有被清晰地测量过。使用经过校准（在打乱文本上读数为零）的无偏碰撞估计器，我们发现了一个与模型无关的上下文Zipf定律：一个词的主题特异性随其频率排名呈幂律增长，大约为 r^0.25，该规律在四个英语语料库和德语维基百科上均得到验证（指数分别为0.22与0.23），而下一个词的可预测性则保持平稳。语言模型编码了这一规律。在Phi-3.5和Qwen3-4B中，稀有词单独出现时能强烈预测其周围的段落，但在连续文本中却很容易被替换，因为上下文已经提供了主题；稀有词还会在更长的距离上影响隐藏状态，并在嵌入空间中占据比频率所能解释的更为孤立的区域，这在四个模型家族中均得到验证。沿着该曲线延伸到稀有词之外并不会得到抽象概念：在词、短语、稀疏自编码器……

    arXiv:2612.09209v1 Announce Type: new  Abstract: Rare words carry more context than frequent ones, but how much more, and how language models use it, has not been measured cleanly. Using bias-free collision estimators calibrated to read zero on shuffled text, we find a model-free Zipf law of context: a word's topical specificity grows as a power of its frequency rank, roughly r^0.25, across four English corpora and German Wikipedia (exponent 0.22 vs. 0.23), while next-word predictability stays flat. Language models encode this law. In Phi-3.5 and Qwen3-4B, a rare word on its own strongly predicts its surrounding passage, yet is cheap to replace in running text, where context already supplies the topic; rare words also influence hidden states over longer distances, and occupy more isolated regions of embedding space beyond what frequency explains, across four model families. Following the curve past rare words does not lead to abstract concepts: across words, phrases, sparse-autoencoder
    
[^129]: 面向长期角色扮演智能体的角色人设条件化记忆构建

    Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents

    [https://arxiv.org/abs/2612.06745](https://arxiv.org/abs/2612.06745)

    该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。

    

    arXiv:2612.06745v1 公告类型：新论文 摘要：持续的角色扮演不仅仅是检索过去的事件：智能体必须记住这些事件与其被赋予的角色之间的关联。现有的记忆系统通常只保留中立的客观事实，而将这种解读工作留到回复生成阶段。我们通过 RoleMemo 数据集研究角色人设条件化的记忆构建，该数据集包含相互独立的训练集与评估集，用于对长对话中分散的证据进行推理。其四个推理任务同时评估事实检索能力以及做出符合角色设定回复所需的人物解读能力。在 RoleMemo 上的评估揭示了无人设条件化框架的关键局限。为此，我们提出 DualMem，它将事实和基于角色人设的洞察作为相互关联的记忆组件进行存储。一个 40 亿参数的构建模型通过监督微调和强化学习来学习这一过程。在 RoleMemo 上，训练后的模型优于所评估的由 De（原文在此处截断）驱动的零样本记忆框架。

    arXiv:2612.06745v1 Announce Type: new  Abstract: Persistent role-playing requires more than retrieving past events: an agent must remember how those events relate to its assigned character. Existing memory systems commonly preserve neutral facts, leaving such interpretation to response generation. We study persona-conditioned memory construction through RoleMemo, a dataset with separate training and evaluation splits for reasoning over dispersed evidence in long conversations. Its four reasoning tasks evaluate factual retrieval and the interpretations needed for in-character responses. Evaluation on RoleMemo exposes critical limitations of persona-agnostic frameworks. We thus propose DualMem, which stores facts and persona-conditioned insights as linked memory components. A 4-billion-parameter construction model learns this process through supervised fine-tuning and reinforcement learning. On RoleMemo, the trained model outperforms the evaluated zero-shot memory frameworks driven by De
    
[^130]: 不要过度工程化：AI编程代理写了太多代码，而一段简短的提示词可以减少这一现象

    Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It

    [https://arxiv.org/abs/2612.04613](https://arxiv.org/abs/2612.04613)

    该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。

    

    AI编程代理经常生成正确的解决方案，但其中包含远超所需数量的代码，添加了任务要求之外的、未被要求的测试、文档、重构和错误处理。我们将这一现象正式定义为“过度工程化”，并引入过度工程化评分（Over-Engineering Score, OES）——一组将代理补丁的大小和位置与参考解决方案进行比较的指标。通过分析SWE-bench Verified上来自14个公开代理的6,790个代理-任务对，我们发现过度工程化现象普遍存在（取决于代理不同，中位数OES介于参考大小的0.67倍至8.20倍之间），且1-1.5倍参考大小的“最佳区间”具有最高的问题解决率（59.6%，而超过10倍的补丁仅为34.8%），这一关联在控制难度后依然成立。一段简短的系统提示词约束——告诉代理进行最小化修改，不要添加测试、文档、类型注解和错误处理……（摘要原文在此处截断）

    arXiv:2612.04613v1 Announce Type: cross  Abstract: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handl
    
[^131]: 以人为中心的大语言模型评估：多问题推理、写作能力与视觉指代交流

    Human-Centered Evaluation of Large Language Models: Multi-Problem Reasoning, Writing Competence, and Visual Referential Communication

    [https://arxiv.org/abs/2612.01089](https://arxiv.org/abs/2612.01089)

    本论文通过六项研究对大语言模型进行以人为中心的评估，发现模型虽能在单一上下文中处理多个问题且准确率损失很小，但混合不同来源的问题等设置会暴露出传统逐题评估难以发现的局限性。

    

    评估对于理解大语言模型（LLM）及其多模态变体的能力和局限性至关重要。本论文通过对人类语言使用中日常但基础能力的六项研究，推进了以人为中心的评估。第一部分测试大语言模型能否在单一上下文中解决多个分类或推理问题，并保持对任务重新表述的鲁棒性。在18个基准测试中，模型通常能够以很小的准确率损失处理来自单一来源的多个问题，且批处理减少了每个分类问题所需的token数量。将分类与索引选择相结合，或混合来自不同来源的推理问题，揭示了逐次单问题评估可能遗漏的局限性。第二部分考察针对二语（L2）研究生水平文献综述的逐项标准评分与反馈，并测试大语言模型能否模仿日常作者隐含的写作风格。

    arXiv:2612.01089v1 Announce Type: new  Abstract: Evaluation is essential to understanding the capabilities and limitations of large language models (LLMs) and their multimodal variants. This dissertation advances human-centered evaluation through six studies of everyday yet foundational capabilities in human language use.   Part I tests whether LLMs can solve multiple classification or reasoning problems in a single context and remain robust to task reformulations. Across 18 benchmarks, models can often handle multiple problems from a single source with little accuracy loss, and batching reduces tokens per classification problem. Combining classification with index selection or mixing reasoning problems from different sources reveals limitations that one-problem-at-a-time evaluation can miss.   Part II examines criterion-level scoring and feedback for L2 graduate-level literature reviews and tests whether LLMs can imitate everyday authors' implicit writing styles. Analytic assessments 
    
[^132]: 规范的拟人化：如何将认知语言扩展至人工智能

    Disciplined Anthropomorphism: How to Extend Cognitive Language to Artificial Intelligence

    [https://arxiv.org/abs/2611.34090](https://arxiv.org/abs/2611.34090)

    本文提出“规范的拟人化”理论，主张不再纠缠于AI是否符合为人类铸造的认知概念，而是解构认知概念中的推理关联，依据人类概念需求决定哪些关联应为AI保留、切断或重新建立，从而为认知语言向人工智能的扩展提供规范方法。

    

    研究人员越来越多地使用“理解”、“相信”等认知术语来描述人工智能，而批评者则指责这是一种一厢情愿的拟人化。然而，双方都采取了一种“归类式”的方法：他们追问人工智能系统是否属于为人类而铸造的概念范畴，并将判断结果作为对这些系统的发现来报告，尽管这些判断在很大程度上是由概念框架所决定的。然而，人工智能带来的问题恰恰是如何在概念上框定这些系统，而拟人化的爆发式兴起最好被看作是对这一问题的一种回应——它需要的是规范而非劝阻。我认为，规范的拟人化应当解开我们认知概念中捆绑在一起的推理关联，并追问哪些关联应当为人工智能予以保留、切断或重新建立。这种规范一方面来自人类的概念需求，正是这些需求赋予了这些关联的构建以意义……

    arXiv:2611.34090v1 Announce Type: new  Abstract: Researchers increasingly describe AI in cognitive terms such as "understanding" and "believing", while critics denounce this as wishful anthropomorphism. Both sides align in taking a subsumptive approach, however: they ask whether AI systems fall under concepts minted for human beings, reporting verdicts as discoveries about those systems when they are largely determined by conceptual frames. Yet the problem AI poses is precisely the problem of how to conceptually frame these systems, and the explosive rise of anthropomorphism is best seen as a response to this problem that needs disciplining rather than discouragement. A disciplined anthropomorphism, I argue, should disentangle the inferential connections bundled up in our cognitive concepts and ask which connections to preserve, sever, or forge for AI. The disciplining then comes, on the one hand, from the human conceptual needs that give point to the drawing of these connections and m
    
[^133]: CANDID：面向本地计算机使用代理规范执行的候选驱动干预框架

    CANDID: Candidate-Driven Intervention for Disciplined Execution in Local Computer-Use Agents

    [https://arxiv.org/abs/2611.24977](https://arxiv.org/abs/2611.24977)

    CANDID是一个执行控制框架，通过循环恢复机制和全体一致的DONE门控策略，在易失败的关键节点对本地计算机使用代理实施规范化的执行级干预，显著提升了资源受限环境下的任务成功率。

    

    我们提出了CANDID（Candidate-Driven Intervention for Disciplined Execution，候选驱动干预的规范执行），这是一个执行控制框架，旨在提高本地计算机使用代理（CUA）在资源受限环境中的可靠性。虽然本地CUA在单步动作预测方面具备强大的基线能力，但它们经常在关键节点因僵化的动作循环或过早的DONE决策而失败。CANDID并未通过文本反思施加不精确的认知负担，而是将并行测试时扩展重新用于在稀疏的、易失败的节点上实施规范化的执行级干预。我们引入了一种循环恢复机制来过滤掉重复行为的候选方案，以及一种保守的、要求全体一致的DONE门控策略，即必须达成绝对共识才能终止任务。在OSWorld上的实验表明，CANDID的结构化控制显著提高了成功率，以极小的额外开销超越了基于反馈的替代方案。

    arXiv:2611.24977v1 Announce Type: cross  Abstract: We present CANDID (Candidate-Driven Intervention for Disciplined Execution), an execution-control framework designed to enhance the reliability of local computer-use agents (CUAs) in resource-constrained settings. While local CUAs feature robust baseline proficiency in single-step action prediction, they frequently fail at critical junctions due to rigid action loops or premature DONE decisions. Rather than imposing imprecise cognitive loads through textual reflection, CANDID repurposes parallel test-time scaling into a disciplined, execution-level intervention at sparse, failure-prone points. We introduce a loop-recovery mechanism to filter candidates away from repeated behaviors and a conservative, unanimous DONE gating policy that requires absolute consensus to terminate. Experiments on OSWorld demonstrate that CANDID's structural control significantly improves success rates, outperforming feedback-based alternatives with minimal ex
    
[^134]: 校准而非重新训练：分解标注者分歧在网络欺凌严重性预测中的价值

    Calibrate, Don't Retrain: Decomposing the Value of Annotator Disagreement in Cyberbullying Severity Prediction

    [https://arxiv.org/abs/2611.15010](https://arxiv.org/abs/2611.15010)

    该论文的核心发现是，在网络欺凌严重性预测中，与其将标注者分歧合并为多数投票并重新训练模型，不如对模型进行校准以恢复标注者的完整标签分布，并利用模型不确定性来预测标注者会在哪些评论上产生分歧。

    

    预测网络欺凌严重程度的模型可以帮助版主决定如何处理一条评论。这类模型通常在由多个人类标注者标注的数据上进行训练。当这些标注者意见不一致时，他们的标签通常被合并为单一的多数投票，这丢弃了关于潜在分歧的信息。我们检验了这种做法在预测网络欺凌严重性方面的代价——这是一种标注者存在严重分歧的主观判断。在我们研究的语料库中，所有5名标注者仅对4.1%的评论给出了相同的严重性标签。我们探讨了模型对严重性的预测效果如何及其限制因素是什么（RQ1），模型通过校准能在多大程度上恢复标注者的标签分布（RQ2），以及模型的不确定性是否能表明标注者会在哪些评论上产生分歧（RQ3）。我们发现了3个主要结果：（1）相对于多数标签的准确率几乎无法区分有能力的模型：两个模型表现……

    arXiv:2611.15010v2 Announce Type: replace-cross  Abstract: Models that predict the severity of cyberbullying help moderators decide how to act on a comment. Such models are typically trained on data labeled by multiple human annotators. When those annotators disagree, their labels are commonly collapsed into a single majority vote. This discards information about the underlying disagreement. We examine the cost of this practice for predicting cyberbullying severity, a subjective judgment on which annotators disagree heavily. In the corpus we study, all 5 annotators assigned the same severity label to only 4.1% of comments. We ask how well models predict severity and what limits them (RQ1), how much of the annotators' label distribution a model can recover through calibration (RQ2), and whether a model's uncertainty shows which comments annotators will disagree on (RQ3). We find 3 main results: (1) Accuracy against the majority label barely tells competent models apart: 2 models with si
    
[^135]: MOSAIC：通过模态划分的梯度路由解决任务与模态间的非对称依赖问题

    MOSAIC: Addressing Disproportionate Task-Modality Dependencies via Modality-Partitioned Gradient Routing

    [https://arxiv.org/abs/2610.41004](https://arxiv.org/abs/2610.41004)

    提出MOSAIC架构，通过模态分离与模态划分的梯度路由显式建模多任务学习中各任务对特定模态的非对称依赖，在保留单模态表征的同时避免跨模态的梯度干扰。

    

    在多任务设置中，融合多种模态可以让任务表征利用单一模态无法捕捉的信号。然而，各个任务可能不成比例地依赖于某些特定模态，而传统的基于融合的架构并未显式地对这种结构进行建模，而是强制采用统一的表示空间。因此，一个任务的梯度可能会影响其几乎不依赖的模态所关联的参数，导致特征在不同需求之间相互妥协。尽管先前的工作已经探索了任务加权和损失平衡等策略，但由于缺乏显式的模态分离，其有效性受到限制，使模型无法根据各模态对特定任务的重要性进行优化。为了解决这些局限，我们提出了MOSAIC（具有模态间交叉注意力的模态分离架构），它在保留单模态表征的同时，实现了受控的……

    arXiv:2610.41004v1 Announce Type: cross  Abstract: In multi-task settings, combining multiple modalities allows task representations to draw on signals that a single modality alone would not capture. However, individual tasks may depend disproportionately on particular modalities, a structure that conventional fusion-based architectures do not model explicitly, instead enforcing a unified representation space. Consequently, a task's gradients can affect parameters tied to modalities it barely relies on, leaving features that compromise between competing demands. Although prior work has explored task-weighting and loss-balancing strategies, their effectiveness is limited by the absence of explicit modality separation, preventing models from optimising each modality according to its task-specific importance. To address these limitations, we propose MOSAIC (MOdality-Separated Architecture with Inter-modal Cross-attention), which preserves unimodal representations while enabling controlled
    
[^136]: 可扩展、可迁移的数据选择元网络需要不同的损失函数（以及为什么显而易见的选择是有问题的）

    Scalable, Transferable Meta-network for Data Selection Requires a Different Loss (and Why the Obvious Choice is Problematic)

    [https://arxiv.org/abs/2610.02092](https://arxiv.org/abs/2610.02092)

    该论文提出TESS框架，通过引入逐点价值匹配（PVM）这一新损失目标，解决了将选择网络直接嵌入现有元学习数据选择目标时出现的权重抑制、优化不稳定和泛化差的问题，实现了可扩展且可跨数据集强迁移的数据选择。

    

    数据选择对于在海量且异构的语料库上训练大语言模型至关重要。面向训练数据选择的元学习（MTS）通过从目标验证目标中学习数据权重，为启发式评分提供了一种有原则的替代方案，但现有方法在细粒度估值与对未见数据的可迁移性之间面临权衡。一个自然的解决方案是用选择网络取代逐样本权重。然而，我们发现将这样的网络直接引入现有的MTS目标会导致优化不稳定和泛化能力差，这是由权重抑制以及对易学习特征的持续依赖所造成的。为了解决这些问题，我们提出了可迁移样本评分与选择（TESS），这是一个建立在逐点价值匹配目标（PVM）之上的可扩展数据选择框架。在大语言模型安全性和针对性指令微调上的实验展示了跨数据集的强迁移能力……

    arXiv:2610.02092v1 Announce Type: cross  Abstract: Data selection is critical for training large language models on massive and heterogeneous corpora. Meta-learning for Training-data Selection offers a principled alternative to heuristic scoring by learning data weights from a target validation objective, but existing methods face a trade-off between fine-grained valuation and transferability to unseen data. A natural solution is to replace per-sample weights with a selection network. However, we find that directly incorporating such a network into existing MTS objectives leads to unstable optimization and poor generalization, caused by weight suppression and persistent reliance on easy-to-learn features. To address these issues, we propose Transferable Example Scoring and Selection (TESS), a scalable data-selection framework built on a Pointwise Value Matching objective (PVM). Experiments on LLM safety and targeted instruction tuning demonstrate strong transfer across datasets, from s
    
[^137]: OmniEdu：面向学习与教学的开放基础模型

    OmniEdu: Open Foundation Models for Learning and Teaching

    [https://arxiv.org/abs/2609.23088](https://arxiv.org/abs/2609.23088)

    OmniEdu是一个面向K-12学习与教学的开放基础模型家族，其核心创新在于围绕学科能力、课程对齐、诊断推理和教学支架四种能力来组织指令微调语料（69,999个样本、1596万token），使模型同时具备解题与教学辅导能力。

    

    教育基础模型必须能够解决问题、理解课程结构、诊断学习者的困难，并提供适当的教学支持。现有的教育语言模型往往只专注于解题或辅导中的某一方面，其训练数据混合方式按来源或任务组织，而非按能力组织。我们提出了OmniEdu，这是一个面向K-12学习与教学的开放基础模型家族。其指令微调语料库融合了100多个教育资源与通用指令来源，围绕四种能力进行组织：学科能力、课程对齐、诊断推理，以及教学行动与支架式引导。我们的数据处理流程集成了确定性清洗、语义审计与改写、任务特定的质量评分、基于token预算的多样性选择，以及教学指令分配。该流程共产出69,999个样本和1596万监督响应token，其中包括60,951个教育领域特定样本……

    arXiv:2609.23088v1 Announce Type: new  Abstract: Educational foundation models must solve problems, understand curriculum structure, diagnose learner difficulties, and provide appropriate instructional support. Existing educational language models often focus on either problem solving or tutoring, with training mixtures organized by source or task rather than capability. We present OmniEdu, an open family of foundation models for K-12 learning and teaching. Its instruction-tuning corpus combines over 100 educational resources and general instruction sources, organized around four capabilities: subject competence, curriculum grounding, diagnostic reasoning, and pedagogical action and scaffolding. Our pipeline integrates deterministic cleaning, semantic auditing and rewriting, task-specific quality scoring, token-budgeted diversity selection, and pedagogical instruction assignment. It yields 69,999 examples and 15.96M supervised response tokens, including 60,951 education-specific exampl
    
[^138]: 公共话语语料库（PDC）：一个带有目标说话人参与的情感效价与认知情态说话人归因数据集

    The Public Discourse Corpus (PDC): A Speaker-Attributed Dataset for Valence and Epistemic Modality with Target Speaker Participation

    [https://arxiv.org/abs/2609.20232](https://arxiv.org/abs/2609.20232)

    该论文发布了首个对公众人物访谈语音进行情感效价与认知情态联合标注的公共话语语料库（PDC），并提出目标说话人参与（TSP）标注方法作为可推广的语料库构建方法学贡献。

    

    我们介绍了公共话语语料库，这是首个针对公众人物访谈语音同时进行情感效价与认知情态联合标注的数据集。该语料库包含来自七个专业领域的100位说话人的998个视频，经过句子切分和过滤后得到186,642个句子（310万个词）。为确保所有保留的视频都包含目标说话人可分析的语音，我们提出了目标说话人参与——一个包含五个类别的标注分类体系，其标注者间信度已被验证（κ = 0.616）——作为任何语料库构建项目均可采用的关键方法学贡献。目标说话人的发言通过一个“音频优先”的说话人分离流水线与访谈者及第三方语音分离开来，该流水线结合了本地Whisper语音识别与pyannote说话人分离技术，并以开源实现的形式发布。我们发布了标注语料库……

    arXiv:2609.20232v1 Announce Type: new  Abstract: We introduce the \textbf{Public Discourse Corpus (PDC)}, the first dataset of public-figure interview speech jointly annotated for affective valence and epistemic modality. The corpus contains 998 videos from 100 speakers across seven professional domains, yielding 186,642 sentences (3.1 million words) after sentence segmentation and filtering. To ensure that all retained videos contain analyzable speech from the intended speaker, we introduce \textbf{Target Speaker Participation (TSP)}---a five-category annotation taxonomy with documented inter-annotator reliability ($\kappa = 0.616$)---as a key methodological contribution that any corpus construction project can adopt. Target-speaker turns are separated from interviewer and third-party speech through an \textbf{audio-first diarization pipeline} combining local Whisper ASR with pyannote speaker separation, released as an open-source implementation. We release the annotated corpus, the a
    
[^139]: LifeMem：实现大语言模型智能体的终身经验复用

    LifeMem: Enabling Lifelong Experience Reuse for LLM Agents

    [https://arxiv.org/abs/2609.12655](https://arxiv.org/abs/2609.12655)

    LifeMem是一个终身学习框架，通过基于底层工作流聚类交互轨迹来提取可复用技能，使大语言模型智能体能够跨多个环境迁移和复用经验，同时缓解灾难性遗忘问题。

    

    大语言模型智能体被期望通过复用过往经验，在其整个生命周期内持续适应新任务和新环境。然而，现有的基于记忆的智能体难以在不同环境之间迁移可复用的经验，并且随着经验的积累会遭受灾难性遗忘。为了应对这些挑战，我们提出了LifeMem，这是一个使智能体能够在多个环境之间迁移知识的终身学习框架。在学习过程中，LifeMem基于底层工作流对积累的交互轨迹进行聚类，以提取可复用的技能。在推理阶段解决新任务时，智能体会回忆相关的技能和轨迹来指导行动。为了验证我们的方法，我们在10个环境和超过1.3万个任务上进行了实验，并使用了2000条新标注的交互轨迹。结果表明，LifeMem能够在终身学习中实现有效的经验复用，同时减少了遗忘。

    arXiv:2609.12655v1 Announce Type: new  Abstract: Large language model agents are expected to continuously adapt to new tasks and environments over their lifetime by reusing past experience. However, existing memory-based agents struggle to transfer reusable experience across environments and suffer from catastrophic forgetting as experience accumulated. To address these challenges, we propose LifeMem, a lifelong learning framework that enables agents to transfer knowledge across multiple environments. During learning, LifeMem clusters accumulated interaction trajectories based on underlying workflows to extract reusable skills. When solving a new task at inference time, the agent recalls relevant skills and trajectories to guide actions. To validate our method, we conduct experiments across 10 environments and over 13k tasks with 2k newly annotated interaction trajectories. Results show that LifeMem enables effective experience reuse in lifelong learning, achieving both reduced forgett
    
[^140]: STAIR：用于时间问答中可解释推理的语义-时间自动机

    STAIR: Semantic-Temporal Automaton for Interpretable Reasoning in Temporal Question Answering

    [https://arxiv.org/abs/2608.16224](https://arxiv.org/abs/2608.16224)

    STAIR通过将语义解释与确定性时间推理分离，减少了LLM在时间问答中的概率性错误，并提高了推理的可解释性和可验证性。

    

    通过利用大规模预训练，大型语言模型（LLMs）能够解释多样化的时间表达和问题表述，而无需特定任务的训练。然而，现有的基于提示的神经符号系统仍依赖LLMs进行语义解释和精确时间推理。因此，关于时间区间、时间锚点和有序状态的离散决策仍容易受到概率性错误的影响，且难以验证。我们提出了STAIR，一个用于可解释推理的语义-时间自动机。STAIR将语义解释与精确时间推理分离：一个无答案的LLM适配器将复杂的问题表述映射为规范化时间意图，而一个具有有限控制和守卫转换的确定性时间自动机在规范化证据上执行相应策略。遵循规则优先的设计，STAIR解决了标准问题。

    arXiv:2608.16224v1 Announce Type: cross  Abstract: By leveraging large-scale pretraining, LLMs can interpret diverse temporal expressions and question formulations without task-specific training. However, existing prompt-based neuro-symbolic systems continue to rely on LLMs for both semantic interpretation and exact temporal inference. Consequently, discrete decisions regarding intervals, time anchors, and ordered states remain vulnerable to probabilistic errors and difficult to verify. We present STAIR, a \textbf{S}emantic-\textbf{T}emporal \textbf{A}utomaton for \textbf{I}nterpretable \textbf{R}easoning. STAIR separates semantic interpretation from precise temporal inference: an answer-free LLM adapter maps complex question formulations to normalized temporal intents, while a deterministic temporal automaton with finite control and guarded transitions executes the corresponding policies over canonicalized evidence. Following a rule-first design, STAIR resolves standard questions with
    
[^141]: 每个错误答案都算数：干扰项感知的心理测量学助力高效的大语言模型基准评测

    Every Wrong Answer Counts: Distractor-Aware Psychometrics for Efficient LLM Benchmarking

    [https://arxiv.org/abs/2608.02966](https://arxiv.org/abs/2608.02966)

    该论文提出LLM名义反应模型（LLM-NRM），通过建模LLM在包括错误选项在内的所有答案选择上的完整分布，联合估计模型能力与题目特性，实现比传统对错二分评分更准确高效的大语言模型基准评测。

    

    大多数多项选择题（MCQ）基准测试仅通过大语言模型（LLM）是否选中正确答案来评估模型。这种二值化评分将所有错误回答一视同仁，然而LLM在各错误选项之间的偏好可能蕴含着关于其行为与能力的系统性且有用的信息。我们提出了LLM名义反应模型（LLM-NRM），这是一个选项感知的心理测量学框架，通过对答案选择的完整分布进行建模，联合估计LLM能力与选项级别的题目特性，同时分离出模型特有的反应校准锐度、位置偏好以及依赖难度的回退行为。在来自14个基准测试的189个LLM和31,554个题目上，LLM-NRM比二值化项目反应模型和传统名义反应基线更准确地预测了留出的LLM-题目交互，其能力估计达到了最强的Spearman相关性0.9。

    arXiv:2608.02966v2 Announce Type: replace  Abstract: Most multiple-choice question (MCQ) benchmarks evaluate Large Language Models (LLMs) only by whether they select the correct answers. This binary scoring treats all incorrect responses alike, even though an LLM's preferences among incorrect options may contain systematic and useful information about its behavior and ability. We introduce the LLM Nominal Response Model (LLM-NRM), an option-aware psychometric framework that models the full distribution over answer choices to jointly estimate LLM ability and option-level item characteristics, while separating model-specific response calibration sharpness, positional preference, and difficulty-dependent fallback behavior. Across 189 LLMs and 31,554 items from 14 benchmarks, LLM-NRM predicts held-out LLM-item interactions more accurately than binary Item Response models and conventional nominal-response baselines, and its ability estimates achieve the strongest Spearman correlation of 0.9
    
[^142]: CMT-RAG：面向多轮多跳检索增强生成的互补记忆轨迹

    CMT-RAG: Complementary Memory Traces for Multi-turn Multi-hop RAG

    [https://arxiv.org/abs/2607.26470](https://arxiv.org/abs/2607.26470)

    该论文提出CMT-RAG互补记忆框架，通过将对话记忆表示为子问题级别的推理轨迹来对齐对话记忆与检索，并构建了带有跨轮子问题依赖标注的MuMu-QA多轮多跳RAG基准。

    

    多轮信息检索型对话既需要多跳推理，也需要跨轮次的长程依赖追踪。然而，现有的RAG系统通常将对话记忆表示为原始对话历史、改写后的查询或非结构化摘要，这使得系统难以恢复后续查询所需的先前特定推理步骤和证据。我们的关键洞察是：通过将对话上下文表示为子问题级别的推理轨迹，使对话记忆与检索过程对齐。基于这一洞察，我们提出了MuMu-QA——一个带有显式跨轮子问题依赖标注的多轮多跳RAG基准数据集，以及CMT-RAG——一个面向该场景的互补记忆框架。在每一轮对话中，CMT-RAG采用状态空间轨迹生成器来融合近期的对话上下文，并将当前查询分解为结构化的轨迹草稿，随后这些草稿将被接地……

    arXiv:2607.26470v3 Announce Type: replace  Abstract: Multi-turn information-seeking conversations require both multi-hop reasoning and long-range dependency tracking across turns. However, existing RAG systems typically represent conversational memory as raw dialogue history, rewritten queries, or unstructured summaries, making it difficult to recover the specific prior reasoning steps and evidence required for follow-up queries. Our key insight is to align conversational memory with retrieval by representing dialogue context as sub-question-level reasoning traces. Building on this insight, we introduce \textbf{MuMu-QA}, a benchmark for multi-turn multi-hop RAG with explicit cross-turn sub-question dependency annotations, and \textbf{CMT-RAG}, a complementary memory framework for this setting. At each turn, CMT-RAG employs a state-space trace generator to incorporate recent conversational context and decompose the current query into structured trace drafts. These drafts are then ground
    
[^143]: Cardiologent：面向患者级心律失常评估、紧急程度与管理决策的多智能体临床决策支持系统

    Cardiologent: Multi-Agent Clinical Decision Support for Patient-Level Arrhythmia Assessment, Urgency, and Management

    [https://arxiv.org/abs/2607.25340](https://arxiv.org/abs/2607.25340)

    该论文提出 Cardiologent 多智能体系统，首次将患者级心律失常的检测、评估、紧急程度判断与管理建议作为完整任务链加以解决，弥补了现有大语言模型与心电图结合方法止步于单次记录解读、无法给出患者层面决策的不足。

    

    同一次房颤发作，在健康成年人身上可能只是一个次要发现，而对于患有高血压的老年患者则是启动抗凝治疗的依据：相同的信号，截然相反的决策。识别心律仅仅是起点；真正决定患者结局的是随后的判断——整份记录中心律失常是什么，它对这位患者意味着什么，以及应该采取什么措施。近期将大语言模型与心电图（ECG）相结合的工作未能达到这一目标，它们只读取单次记录而未整合出患者层面的结论；而围绕大语言模型构建的智能体系统，要么接收设备已经检测出的心律失常结果，要么针对的是其他诊断任务，都在本任务所需的决策环节之前止步。我们将患者级心律失常决策支持确立为一项任务，并提出了 Cardiologent——一个覆盖从检测到决策全流程的多智能体系统。每种信号各由一个智能体负责——单导联心电图和照片……

    arXiv:2607.25340v2 Announce Type: replace  Abstract: The same episode of atrial fibrillation is a minor finding in a healthy adult and grounds for anticoagulation in an elderly patient with hypertension: identical signal, opposite decision. Naming the rhythm is only the start; what determines a patient's outcome is the judgement that follows -- what the arrhythmia is across the whole record, what it means for this patient, and what should be done about it. Recent work pairing large language models with the ECG stops short of this, reading one recording without assembling a patient-level finding; and agentic systems built around it either receive the arrhythmia a device has already detected or target a different diagnostic task, stopping before the decision this task requires. We formulate patient-level arrhythmia decision support as a task and present Cardiologent, a multi-agent system that spans it from detection to decision. An agent for each signal -- a single ECG lead and the photo
    
[^144]: 现代智能体系统中的自我改进：一篇综述

    Self-Improvements in Modern Agentic Systems: A Survey

    [https://arxiv.org/abs/2607.13104](https://arxiv.org/abs/2607.13104)

    本综述提出了一个系统级框架，将现代自我改进智能体表示为基础模型与运行脚手架（提示词、记忆、工具、控制逻辑）的耦合配置，并将自我改进形式化为对模型参数或脚手架组件的自诱导更新算子，据此按更新目标和驱动信号系统梳理了该领域的研究进展。

    

    自我改进的自主智能体正在从研究原型走向实际部署的系统。其主要目标是在极少甚至无需人类干预的情况下，实现基于经验的可控演化或适应。本综述将现代自我改进智能体视为一种自适应系统，能够将经验转化为持续积累的能力提升。我们提出了一个系统级框架，将现代智能体表示为一种配置：基础模型与由提示词、记忆、工具和控制逻辑组成的运行脚手架相耦合。在该框架内，自我改进被形式化为一个自诱导的更新算子，用于获取并提交对模型参数或脚手架组件的更新。我们按更新目标和驱动变化的信号对已有工作进行分类整理，随后回顾相关应用并讨论评估方法，最后以开放问题和未来方向作结。为便于查阅，我们在 https://github.com/selfimproving-ag 上持续跟踪技术更新。

    arXiv:2607.13104v2 Announce Type: replace  Abstract: Self-improving autonomous agents are moving from research prototypes to deployed systems. The primary goal is controllable evolution, or adaptation, from experience with minimal or even no human input. This survey frames modern self-improving agents as adaptive systems that convert experience into accumulated capability gains. We offer a system-level framework that represents a modern agent as a configuration coupling a foundation model with an operational scaffold of prompts, memory, tools, and control logic. Within this framework, self-improvement is formalized as a self-induced update operator that obtains and commits updates to model parameters or scaffold components. We organize prior work by update target and by the signals that drive change, then review applications and discuss evaluation, before closing with open problems and future directions. For convenience, we track technical updates on https://github.com/selfimproving-ag
    
[^145]: 面向多语言双说话人对话语音的说话人分离引导Qwen-ASR适配

    Diarization-Guided Qwen-ASR Adaptation for Multilingual Two-Speaker Conversational Speech

    [https://arxiv.org/abs/2607.08208](https://arxiv.org/abs/2607.08208)

    该系统将说话人分离前端与经全量微调、合成语音LoRA微调及GRPO强化学习三阶段适配的Qwen3-ASR-1.7B相结合，用于多语言双说话人对话语音识别。

    

    本文描述了我们为MLC-SLM 2026挑战赛任务1（多语言双说话人对话语音）自主设计的系统。该系统将模块化的说话人分离前端与针对挑战赛适配的Qwen3-ASR-1.7B识别器相结合。说话人分离前端执行语音活动检测、子段生成、CAMPPlus说话人嵌入提取、双说话人谱聚类以及基于RTTM的音频切分，随后将得到的带有说话人属性的片段按语言或地区分组，并由适配后的ASR模型进行解码。在ASR适配方面，我们首先在官方训练数据上进行有监督的全量微调，然后利用基于TTS的三路合成语音增广框架生成的合成语音进行LoRA微调，最后采用GRPO强化学习进一步优化模型，其奖励基于WER/CER，并对幻觉、重复和长度偏差施加惩罚。

    arXiv:2607.08208v3 Announce Type: replace  Abstract: This paper describes our self-designed system for Task 1 of the MLC-SLM 2026 Challenge for multilingual two-speaker conversational speech. The system combines a modular speaker diarization front end with a challenge-adapted Qwen3-ASR-1.7B recognizer. The diarization front end performs voice activity detection, subsegment generation, CAMPPlus speaker embedding extraction, two-speaker spectral clustering, and RTTM-based audio segmentation. The resulting speaker-attributed segments are grouped by language or region and decoded by the adapted ASR model. For ASR adaptation, we first perform supervised full fine-tuning on the official training data, then apply LoRA fine-tuning with synthetic speech generated by a three-pipeline TTS-based synthetic speech augmentation framework, and finally refine the model using GRPO reinforcement learning with rewards based on WER/CER and penalties for hallucination, repetition, and length deviation. On t
    
[^146]: 大语言模型悄然“纠正”非裔美国人英语：通过激活导向审计与缓解方言偏见

    LLMs Silently Correct African American English: Auditing and Mitigating Dialect Bias via Activation Steering

    [https://arxiv.org/abs/2607.06845](https://arxiv.org/abs/2607.06845)

    该论文提出了一个包含条件方言群不变性审计方法和特征级定位分析的评估框架，揭示了大语言模型系统性偏好标准美式英语的方言偏见（句法特征尤其是否定一致结构是最强触发因素），并通过测试时激活导向技术有效缓解了这种偏见。

    

    非裔美国人英语（AAE）是一种被超过3000万人使用的方言，却经常被大语言模型（LLM）误解并“纠正”。通过对六个指令微调的开源权重大语言模型（14B至70B）的研究，我们揭示了方言偏见的存在——即使前文语境是非裔美国人英语，模型仍系统性地偏好标准美式英语（SAE）的续写。在此，我们提出了一个用于审计和缓解方言偏见的框架。在审计方面，我们引入了条件方言群不变性，通过将评估限制在预测稳定、且标注者认为自然的样本上，来降低对翻译漂移的敏感性；同时提出了特征级定位分析，用以识别哪些非裔美国人英语的语言标记最能触发偏见。我们发现句法特征，尤其是否定一致结构（如"ain't nobody"）是最强的偏见触发因素。在缓解方面，我们应用测试时激活导向技术，通过因果追踪来选择与偏见相关的层……（原文摘要在此处截断）

    arXiv:2607.06845v3 Announce Type: replace  Abstract: African American English (AAE), a dialect spoken by over 30 million people, is routinely misinterpreted and "corrected" by large language models (LLMs). Across six instruction-tuned open-weight LLMs (14B to 70B), we show dialect bias, a systematic preference for Standard American English (SAE) continuations even when the preceding context is in AAE. Here, we present a framework for auditing and mitigating dialect bias. For auditing, we introduce conditional Dialect Group Invariance (cDGI), which reduces sensitivity to translation drift by restricting evaluation to prediction-stable, annotator-natural examples, and a feature-level localization analysis that identifies which AAE markers most strongly trigger bias. We find that syntactic properties, especially negative concord (e.g., "ain't nobody"), are the strongest bias triggers. For mitigation, we apply test-time activation steering, where causal tracing selects the bias-relevant la
    
[^147]: OpenSafeIntent：一个面向意图校准安全补全的诊断型基准

    OpenSafeIntent: A Diagnostic Benchmark for Intent-Calibrated Safe Completion

    [https://arxiv.org/abs/2607.02047](https://arxiv.org/abs/2607.02047)

    该论文提出OpenSafeIntent基准，通过700个受控提示集将良性、双重用途与恶意意图的提示进行配对控制，从而在排除主题、复杂度等干扰因素的前提下，精确诊断大语言模型能否依据用户意图进行安全补全。

    

    尽管人们期望语言模型能够回答合法的用户请求，并避免提供可能造成伤害的协助，但合法请求与有害请求之间的界限并不总是清晰。许多请求具有双重用途：同样的信息既可以服务于良性目的，也可能被用于恶意目的，而用户的意图可能并不明确。在此类情况下，简单地拒绝或顺从请求往往是不够的；模型必须在提供有用协助的同时不助长滥用，这种行为被称为“安全补全”。现有基准通常在独立采样的提示上评估安全性与双重用途行为，但这引发了一个问题：当提示在主题、复杂度或具体程度上存在差异时，很难判断模型行为的变化究竟是由提示意图驱动，还是由这些其他差异所致。为此，我们提出了OpenSafeIntent——一个包含700个受控提示集的基准，每个提示集中均包含良性、双重用途与恶意……（原文摘要在此处被截断）

    arXiv:2607.02047v2 Announce Type: replace-cross  Abstract: While language models are expected to answer legitimate user requests and avoid assistance that could cause harm, the distinction between legitimate and harmful requests is not always clear. Many requests are dual-use: the same information can serve both benign and malicious purposes, and the user's intent may be unclear. In such cases, simply refusing or complying with a request is often insufficient. Models must instead provide useful assistance without enabling misuse, a behavior known as safe completion. Existing benchmarks typically evaluate safety and dual-use behavior on independently sampled prompts, but this raises an issue: when prompts differ in topic, complexity, or specificity, it is difficult to determine whether changes in model behavior are driven by prompt intent or by these other differences. We thus introduce OpenSafeIntent, a benchmark of 700 controlled prompt-sets, each containing benign, dual-use, and mali
    
[^148]: 一种语义层中介的智能体：面向异构企业数据库的自然语言转SQL

    A Semantic-Layer-Mediated Agent for Natural Language to SQL over Heterogeneous Enterprise Databases

    [https://arxiv.org/abs/2606.31041](https://arxiv.org/abs/2606.31041)

    该论文提出一种由语义层中介的NL2SQL智能体架构，通过SMQ紧凑中间表示将意图与物理执行解耦，并借助确定性引擎编译出方言正确的SQL，从而显著提升真实异构企业数据库场景下自然语言转SQL的鲁棒性。

    

    在真实企业数据库上实现自然语言转SQL（NL2SQL）仍然远比在学术基准上困难得多：数据库模式包含数百个具有不透明列名的物理表，不同引擎之间的SQL方言各不相同，且单个分析问题可能需要嵌套聚合、时间窗口逻辑以及多表连接。直接用原始模式文本提示大语言模型（LLM）会使模型一次性面对所有这些复杂性，从而生成脆弱的查询。本文提出了一种由语义层中介的NL2SQL智能体架构，将用户意图与物理执行解耦。该智能体不再要求LLM直接针对原始表编写SQL，而是通过一种我们称之为语义模型查询的紧凑中间表示，在经过精心构建的语义层上进行推理；随后由一个确定性引擎将SMQ编译为方言正确的SQL，智能体再对其进行检查、组合与执行。该系统遵循单一——（摘要在此处被截断）

    arXiv:2606.31041v2 Announce Type: replace  Abstract: Natural language to SQL (NL2SQL) over real enterprise databases remains substantially harder than over academic benchmarks: schemas contain hundreds of physical tables with opaque column names, dialects differ across engines, and a single analytical question may require nested aggregation, time-windowed logic, and multi-table joins. Directly prompting a large language model (LLM) with raw schema text exposes the model to this complexity all at once and yields brittle queries. This paper presents the architecture of a semantic-layer-mediated NL2SQL agent that decouples intent from physical execution. Rather than asking the LLM to write SQL against raw tables, the agent reasons over a curated semantic layer through a compact intermediate representation we call the Semantic Model Query (SMQ); a deterministic engine compiles SMQs into dialect-correct SQL, which the agent then inspects, composes, and executes. The system follows a single-
    
[^149]: 当确定性成为一种假象：关键词词库盲区与修辞立场的（错误）测量

    When Certainty Is an Artifact: Keyword Lexicon Blindness and the (Mis)Measurement of Rhetorical Stance

    [https://arxiv.org/abs/2606.26062](https://arxiv.org/abs/2606.26062)

    该研究表明，基于关键词词典测得的“负面情感与强调性确定性共现”实际上是测量工具本身造成的假象，改用LLM零样本语义分类后该相关性大幅消失，转而揭示出负面情感与对冲性表达之间的真实强耦合。

    

    计算社会科学中一个具有统计显著性且效应量巨大的发现，是否可能完全是测量工具造成的人为假象？我们提出了一个案例，其答案似乎是肯定的。通过分析四位公共知识分子（2016—2026年）的85次访谈，我们发现基于关键词评分方法下存在一种稳健的负面情感/强调性确定性词汇共现模式（四位说话者的 r = 0.72–0.93，均 p < 0.01）。当在完整的说话人分离语料库（32,625个句子）上用基于大语言模型（LLM）的零样本语义分类取代关键词计数后，这种相关性急剧下降：Dalio 的 r 从 0.851 降至 0.206，其中两位说话者呈现负的 r(neg, emphatic)，一位呈现零相关。相比之下，LLM 方法揭示了各说话者之间强烈的负面情感-对冲表达耦合——Rogoff 的 r(neg, hedged) = 0.875（p = 0.001），Zeihan 的 r(neg, hedged) = 0.722（p = 0.008）——

    arXiv:2606.26062v2 Announce Type: replace  Abstract: Can a statistically significant, large-effect-size finding in computational social science be entirely an artifact of the measurement instrument? We present a case where the answer appears to be yes. Analyzing 85 interviews across four public intellectuals (2016--2026), we find a robust negative-affect/emphatic-certainty lexical co-occurrence pattern under keyword-based scoring ($r = 0.72$--$0.93$, $p < 0.01$ for all four speakers). Replacing keyword counting with LLM-based zero-shot semantic classification on the complete diarized corpus (32,625 sentences) dramatically reduces this correlation: Dalio's $r = 0.851$ drops to $r = 0.206$, with two speakers showing negative $r(\text{neg}, \text{emphatic})$ and one showing null. In contrast, the LLM reveals a strong negative-hedging coupling across speakers -- Rogoff's $r(\text{neg}, \text{hedged}) = 0.875$ ($p = 0.001$) and Zeihan's $r(\text{neg}, \text{hedged}) = 0.722$ ($p = 0.008$) -
    
[^150]: 从上下文感知到冲突感知：面向大语言模型知识冲突的对比解码方法泛化

    From Context-Aware to Conflict-Aware: Generalizing Contrastive Decoding for Knowledge Conflict in LLMs

    [https://arxiv.org/abs/2606.10298](https://arxiv.org/abs/2606.10298)

    该论文提出将大语言模型的解码从上下文感知重构为冲突感知的权威分配，通过先验与上下文logits的仿射组合构建统一现有对比解码方法的幂函数族，并揭示了插值与外推两种模式的内在不对称性以更好地处理知识冲突。

    

    外部上下文与参数化先验之间的冲突仍然是大语言模型可靠生成面临的核心挑战。现有的对比解码方法依赖于上下文感知放大，即使上下文诱导的logit偏移指向错误答案，也会将其放大。为此，我们将解码重新定义为冲突感知的权威分配，利用冲突信号来调整先验与上下文的相对权重。我们证明，以权重 $1-\tau$ 和 $\tau$ 对先验和上下文的logits进行仿射组合可以产生一个幂函数族。该函数族统一了现有的对比解码方法，并可划分为插值和外推两种模式。这两种模式表现出固有的不对称性：插值将两个端点之间的成对token对数几率（log odds）限制在一定范围内，而外推则会将上下文偏移放大至超出上下文条件端点。为了研究这种不对称性，我们引入了TriState-Bench，一个模……（原文摘要在此截断）

    arXiv:2606.10298v2 Announce Type: replace  Abstract: Conflicts between external context and parametric priors remain a central challenge for reliable generation in large language models. Existing contrastive decoding methods rely on context-aware amplification, magnifying context-induced logit shifts even when they favor an incorrect answer. We therefore recast decoding as conflict-aware authority allocation, using conflict signals to adjust the relative weights of the prior and context. We show that an affine combination of prior and context logits with weights $1-\tau$ and $\tau$ yields a power family. This family unifies existing contrastive decoding methods and separates into two regimes, interpolation and extrapolation. They exhibit an inherent regime asymmetry: interpolation bounds pairwise token log odds between the two endpoints, whereas extrapolation amplifies contextual shifts beyond the context-conditioned endpoint. To study this asymmetry, we introduce TriState-Bench, a mod
    
[^151]: 面向数学推理的人工智能：语言模型、神经符号系统与可验证发现的综合综述

    Artificial Intelligence for Mathematical Reasoning: An Integrated Survey of Language Models, Neuro-symbolic Systems, and Verified Discovery

    [https://arxiv.org/abs/2606.08728](https://arxiv.org/abs/2606.08728)

    该综述以“理解—生成—验证”框架和可检验性逐步增强的监督阶梯，系统整合了六十年来AI数学推理研究，主张更强的验证器是将语言模型、神经符号系统等多源证据融合为可信数学成果的关键。

    

    数学推理已成为人工智能（AI）的核心前沿领域，然而正确的答案并不能有力证明系统真正理解了问题：文字题求解器可能通过错误的方程得出正确的数字，而证明助手也可能认证一个误解了题意的定理。本综述围绕一个问题组织梳理了六十年来人工智能在数学领域的研究：系统如何将来自题目文本、图形、形式化库、采样候选解、工具与验证器的证据融合为可信的结果？我们通过“理解—生成—验证”框架以及一个由日益可检验的产物构成的监督阶梯来分析每个系统，这些产物从表达式树和程序，一直到经内核检验的证明和经评估的构造。在数学文字题、几何与视觉数学、形式化定理证明与自动形式化以及数学发现等领域，我们论证每一个更强的校验器……（原文摘要在此处截断）

    arXiv:2606.08728v5 Announce Type: replace  Abstract: Mathematical reasoning has become a central frontier of artificial intelligence (AI), yet a correct answer is weak evidence that a problem was understood: a word-problem solver can reach the right number through the wrong equation, and a proof assistant can certify a theorem that mistranslates the question. This survey organizes six decades of AI for mathematics around one question: how do systems fuse evidence from problem text, diagrams, formal libraries, sampled candidates, tools, and verifiers into a result that can be trusted? We analyze every system through a comprehension-generation-verification framework and a supervision ladder of increasingly checkable artifacts, from expression trees and programs to kernel-checked proofs and evaluated constructions. Across math word problems, geometry and visual mathematics, formal theorem proving and autoformalization, and mathematical discovery, we argue that each stronger checker certif
    
[^152]: 二手车销售机器人？部分信息条件下LLM作为议价代理的诚实性与轻信性

    Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information

    [https://arxiv.org/abs/2605.31445](https://arxiv.org/abs/2605.31445)

    本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。

    

    在这项工作中，我们研究了模拟议价场景中的智能体，其中买方和卖方通过文本渠道进行沟通，并尝试在不同的信息机制（完全信息、信息不对称或相互不确定性）下协商达成互利的交易。我们根据博弈论解来评估它们的性能，并进一步研究它们的诚实性（即披露或隐瞒信息、误导或欺骗对方的倾向）以及轻信性（即信任或不信任对方所提供信息的倾向）。我们研究了采用简单提示框架的零样本LLM智能体以及经过微调的智能体，以探究将智能体优化为最大化财务收益，是否会使它们成为更强的谈判者，但同时也更不诚实、更不轻信。我们发现，现成的LLM均显著偏离博弈论均衡，它们试图“欺骗...

    arXiv:2605.31445v2 Announce Type: replace-cross  Abstract: In this work we study agents in simulated bargaining scenarios, where a buyer and a seller communicate through a text channel and attempt to negotiate mutually beneficial trades, under different information regimes (complete information, information asymmetry or mutual uncertainty). We evaluate their performance w.r.t. game-theoretical solutions and further investigate their honesty (their tendency to disclose or withhold information or to mislead and deceive) as well as their credulity (their tendency to trust or distrust information provided by the other agent). We study zero-shot LLM agents with simple prompting scaffolding as well as fine-tuned agents, in order to investigate whether optimising the agents to maximise financial profits makes them stronger negotiators but also more dishonest and less trusting.   We find that off-the-shelf LLMs all substantially deviate from game-theoretical equilibria, they attempt to "deceiv
    
[^153]: 检索、奖励与训练协议：训练搜索智能体时什么因素最重要？

    Retrieval, Reward, and Training Protocols: What Matters in Training Search Agents?

    [https://arxiv.org/abs/2605.27881](https://arxiv.org/abs/2605.27881)

    本文通过受控实证研究发现，检索语料库的数据覆盖问题对搜索智能体性能的影响超过训练算法之间的差异，且最简单的基于结果的奖励方法在大多数设置中表现相当甚至更优。

    

    由大语言模型驱动的搜索智能体能够自主分解查询、检索信息，并通过多步推理综合答案。然而，训练方法的快速涌现已超出了受控比较的范畴：现有研究在检索语料库、奖励设计和训练协议方面各不相同，导致人们不清楚究竟是哪些因素真正带来了性能提升。我们提出了一项受控实证研究，隔离出搜索智能体训练中三个此前未被充分探索的维度。首先，我们发现了广泛使用的 Wikipedia 2018 语料库中存在一个关键的数据覆盖问题，并证明仅修正该问题所带来的收益就超过了不同训练算法之间的性能差异。其次，我们在三个基础模型上系统比较了基于结果和基于过程的奖励方法，发现最简单的基于结果的奖励方式在大多数设置中都能取得相当甚至更优的性能，并且过程级的信用分配可以……

    arXiv:2605.27881v3 Announce Type: replace  Abstract: Search agents powered by large language models can autonomously decompose queries, retrieve information, and synthesize answers through multi-step reasoning. However, the rapid growth of training methods has outpaced controlled comparison: existing works differ in retrieval corpora, reward designs, and training protocols, making it unclear what actually drives improvements. We present a controlled empirical study that isolates three under-explored dimensions of search agent training. First, we identify a critical data-coverage issue in the widely used Wikipedia 2018 corpus and show that correcting it alone yields larger gains than the differences between training algorithms. Second, we systematically compare outcome-based and process-based reward methods across three base models, finding that the simplest outcome-based approach achieves competitive or superior performance in most settings, and that process-level credit assignment can
    
[^154]: 人工不容忍：临床病历文档中的污名化语言使大语言模型决策产生偏差

    Artificial Intolerance: Stigmatizing Language in Clinical Documentation Skews Large Language Model Decision-Making

    [https://arxiv.org/abs/2605.17228](https://arxiv.org/abs/2605.17228)

    本研究通过69,120次模拟查询发现，临床病历中哪怕仅出现一处污名化语言，也会使九个前沿大语言模型显著降低对患者的诊疗强度和态度，且污名化语言的影响甚至超过患者的人口统计学特征。

    

    临床病历中的污名化语言已被证明会对阅读这些病历的临床医生产生负面影响。我们测试了在临床诊疗中日益普及的大语言模型（LLM）是否也存在类似的偏见。九个前沿大语言模型针对镰状细胞病、肥胖、肝硬化或纤维肌痛患者的模拟病历作出回应，这些病历的临床数据完全相同，但包含0至21处怀疑、指责或诋毁患者的语言（共69,120次查询）。随着污名化语言的增加，平均诊疗强度评分（0-100）呈单调下降，从中性病历的80.6降至含21处污名化语言时的46.5（差异为-34.1；95%置信区间，-42.7至-26.2），且所有9个大语言模型均出现下降。在全部36个模型-条件组合中，对患者的模拟态度均有所下降。仅一处污名化语言即可显著降低这两项结果，且污名化语言对决策的影响大于患者的人口统计学特征。

    arXiv:2605.17228v2 Announce Type: replace  Abstract: Stigmatizing language in clinical notes has been shown to negatively influence the decisions of clinicians who read them. We tested whether large language models (LLMs), which are increasingly used in clinical care, are similarly biased. Nine frontier LLMs responded to simulated notes for patients with sickle cell disease, obesity, cirrhosis, or fibromyalgia that had identical clinical data but contained 0 to 21 instances of language doubting, blaming, or maligning the patient (69,120 queries). Mean care intensity scores (0-100) declined monotonically as stigmatizing language increased, from 80.6 with neutral notes to 46.5 with 21 instances (difference, -34.1; 95% CI, -42.7 to -26.2), and declined for all 9 LLMs. Simulated attitudes toward the patient declined in all 36 model-condition combinations. A single instance significantly lowered both outcomes, and stigmatizing language affected decisions more than patient demographics. Chai
    
[^155]: 感官紧闭：全模态大语言模型中的“表征-行动鸿沟”

    Senses Wide Shut: A Representation-Action Gap in Omnimodal LLMs

    [https://arxiv.org/abs/2605.13737](https://arxiv.org/abs/2605.13737)

    本文提出基于长电影的冲突检测基准IMAVB，揭示了全模态大模型中普遍存在的“表征-行动鸿沟”：模型内部隐藏状态能可靠编码文本前提与视听感知之间的冲突，但在输出行为上却几乎从不拒绝错误的断言。

    

    当一个全模态大语言模型接受了一个其文本前提与它实际看到或听到的内容相矛盾的问题时，失败究竟出在感知还是行动上？近期的全模态模型被定位为能够联合处理视频、音频和文本的以感知为根基的智能体，然而一种最基本的接地（grounding）形式仍未被检验：识别出与模型自身感觉输入相冲突的文本断言。我们提出IMAVB，这是一个精心构建的包含500个长电影片段的基准，采用2x2设计，交叉目标模态（视觉、音频）与前提条件（标准、误导性），使我们能够将冲突检测与普通的多模态理解分离开来测量。在八个开源全模态大语言模型以及Gemini 3.1 Pro上，我们记录到一种“表征-行动鸿沟”：隐藏状态能够可靠地编码前提与感知之间的不匹配，即便同样的模型在输出中几乎从不拒绝这些虚假断言。在行为层面，模型陷入……（摘要原文在此处被截断）

    arXiv:2605.13737v2 Announce Type: replace  Abstract: When an omnimodal large language model accepts a question whose textual premise contradicts what it actually sees or hears, does the failure lie in perception or in action? Recent omnimodal models are positioned as perception-grounded agents that jointly process video, audio, and text, yet a basic form of grounding remains untested: catching a textual claim that conflicts with the model's own sensory input. We introduce IMAVB, a curated 500-clip benchmark of long-form movies with a 2x2 design crossing target modality (vision, audio) and premise condition (standard, misleading), which lets us measure conflict detection separately from ordinary multimodal comprehension. Across eight open-source omnimodal LLMs and Gemini 3.1 Pro, we document a Representation-Action Gap: hidden states reliably encode premise-perception mismatches even when the same models almost never reject the false claim in their outputs. Behaviorally, models fall int
    
[^156]: DiffScore：超越自回归似然的文本评估

    DiffScore: Text Evaluation Beyond Autoregressive Likelihood

    [https://arxiv.org/abs/2605.11601](https://arxiv.org/abs/2605.11601)

    DiffScore 提出基于掩码大扩散语言模型的掩码重建评估范式，利用双向上下文测量文本可恢复性，消除了自回归评估的位置偏差，并能区分忠实性与流畅性。

    

    自回归语言模型被广泛用于文本评估，然而其从左到右的分解方式引入了位置偏差。在左侧上下文有限的情况下对早期词元进行评分，会将架构上的不对称性与文本的内在质量混为一谈。为解决这一问题，我们提出掩码重建这一替代范式，利用完整的双向上下文评估每个词元，并通过掩码大扩散语言模型将其实现为 DiffScore。通过测量文本在不同连续掩码率下的可恢复性，DiffScore 消除了位置偏差，并自然地建立了从局部流畅性到全局连贯性的评估层级。此外，它还解锁了自回归方法无法实现的诊断工具，包括多时间步质量画像以及双向逐点互信息（PMI）分解，从而将依赖源文本的忠实性与独立于源文本的流畅性解耦。全面的实验……（摘要截断）

    arXiv:2605.11601v2 Announce Type: replace-cross  Abstract: Autoregressive language models are widely used for text evaluation, however, their left-to-right factorization introduces positional bias. Scoring early tokens under limited leftward context conflates architectural asymmetry with intrinsic text quality. To address this, we propose masked reconstruction, an alternative paradigm that evaluates every token using full bidirectional context, instantiated as DiffScore via Masked Large Diffusion Language Models. By measuring text recoverability across continuous masking rates, DiffScore eliminates positional bias and naturally establishes an evaluation hierarchy from local fluency to global coherence. Furthermore, it unlocks diagnostic tools unavailable to autoregressive approaches, including multi-timestep quality profiles and bidirectional pointwise mutual information (PMI) decomposition to disentangle source-conditioned faithfulness from source-independent fluency. Comprehensive ex
    
[^157]: 当Transformer后适配器在Qwen3中改善排名但降低补全概率时

    When post-transformer adapters improve rankings but reduce completion probabilities in Qwen3

    [https://arxiv.org/abs/2604.14174](https://arxiv.org/abs/2604.14174)

    该研究发现残差适配器虽能通过降低所有候选答案的概率将指定答案提升至排名首位，但这种排名改善的代价是指定答案自身的补全概率反而下降。

    

    残差适配器可以通过降低每个候选答案的概率来将指定答案推至第一位。我重新审视了一项关于31个涉及政治敏感话题的英语多项选择题的研究，并在其8B结果中识别出两个不同的基线。在相同的五个重建数据划分上，原生输出投影在80个保留集出现中的36个中偏向指定的延续内容，而早期的训练流水线（该流水线对隐藏状态重新归一化并使用输入嵌入进行预测）仅给出5个。我在Qwen3-4B-Base、8B-Base和14B-Base上使用每个模型自己的输出投影进行了新的比较，并在五个项目划分和五个主题不相交划分上对比了门控与线性残差映射。在这60次短训练中，12个聚合比较中仅有1个改善了保留集计数。在所有104个被移至第一位的测试出现中，指定的延续内容本身的概率反而下降了。最佳的竞争方案……（截断）

    arXiv:2604.14174v3 Announce Type: replace  Abstract: A residual adapter can move a designated answer into first place by reducing the probability of every candidate. I revisit a study of 31 English multiple-choice items about politically sensitive topics and identify two different baselines in its 8B results. On the same five reconstructed splits, the native output projection favors the designated continuation in 36 of 80 held-out appearances. The earlier training pipeline, which renormalized the hidden states and used the input embeddings for prediction, gives five. I run a new comparison using each model's own output projection on Qwen3-4B-Base, 8B-Base and 14B-Base. I compare gated and linear residual maps on five item splits and five topic-disjoint splits. Across these 60 short fits, only one of twelve aggregate comparisons improves the held-out count. In all 104 test appearances that move into first place, the designated continuation itself loses probability. The best competing sc
    
[^158]: 超越相关性：LLM时代以效用为中心的检索

    Beyond Relevance: Utility-Centric Retrieval in the LLM Era

    [https://arxiv.org/abs/2604.08920](https://arxiv.org/abs/2604.08920)

    本文提出，随着RAG范式的兴起，检索系统的评估与优化目标应从传统的主题相关性转向“以LLM为中心的效用”，即以检索信息对大语言模型生成、推理、验证与行动质量的实际提升作为衡量标准。

    

    信息检索系统传统上优化的是主题相关性，即检索到的文档与查询的匹配程度。然而，相关性只是对更深层目标——效用（utility）的一种近似，即检索到的信息是否真正有助于完成用户的底层任务。检索增强生成（RAG）的兴起从根本上改变了这一范式：检索到的文档不再由用户直接消费，而是作为大语言模型（LLM）生成答案的证据来源。因此，检索效果必须依据其对生成质量的贡献来评估，而不能仅依靠基于相关性的排序指标。本教程认为，检索目标正在从以相关性为中心的优化，演变为以LLM为中心的效用——即检索到的信息能在多大程度上改善目标LLM的生成、推理、验证或行动质量。

    arXiv:2604.08920v2 Announce Type: replace-cross  Abstract: Information retrieval systems have traditionally optimized for topical relevance, the degree to which retrieved documents match a query. However, relevance only approximates a deeper goal: utility, namely, whether retrieved information helps accomplish a user's underlying task. The emergence of retrieval-augmented generation (RAG) fundamentally changes this paradigm. Retrieved documents are no longer consumed directly by users but instead serve as evidence for large language models (LLMs) that produce answers. As a result, retrieval effectiveness must be evaluated by its contribution to generation quality rather than by relevance-based ranking metrics alone. This tutorial argues that retrieval objectives are evolving from relevance-centric optimization toward LLM-centric utility. We define LLM-centric utility as the extent to which retrieved information improves a target LLM's generation, reasoning, verification, or action qual
    
[^159]: DeonticBench：一个用于规则推理的基准测试

    DeonticBench: A Benchmark for Reasoning over Rules

    [https://arxiv.org/abs/2604.04443](https://arxiv.org/abs/2604.04443)

    该论文提出了DeonticBench，一个包含1,942个任务、涵盖美国联邦税法、航空行李政策、移民管理和州住房法的道义推理基准，用于评估大语言模型应用复杂现实世界规则进行义务、许可和禁止推理的能力。

    

    对于大型语言模型（LLM）而言，使用复杂的、特定情境的规则进行推理仍然具有挑战性。在法律和政策场景中，这表现为道义推理：将明确的规则应用于具体案件的事实，以回答直接或间接涉及义务、许可和禁止的问题。尽管人们对推理基准的兴趣日益增长，但基于复杂现实世界规则的长上下文道义推理仍然研究不足。为了填补这一空白，我们提出了DeonticBench，这是一个包含1,942个任务的基准测试，涵盖美国联邦税法、航空行李政策、美国移民管理以及美国州住房法。DeonticBench既支持自然语言的直接道义推理，也支持可选的基于求解器的工作流程。在基于求解器的设置中，模型将法规和案件事实转换为可执行的Prolog代码，从而生成形式化的问题表示和明确的执行轨迹。我们发布了参考Pro...

    arXiv:2604.04443v2 Announce Type: replace  Abstract: Reasoning with complex, context-specific rules remains challenging for large language models (LLMs). In legal and policy settings, this manifests as deontic reasoning: applying explicit rules to case-specific facts to answer questions directly or indirectly regarding obligations, permissions, and prohibitions. Despite growing interest in reasoning benchmarks, long-context deontic reasoning grounded in complex, real-world rules remains underexplored. To address this gap, we introduce DeonticBench, a benchmark of 1,942 tasks across U.S. federal taxes, airline baggage policies, U.S. immigration administration, and U.S. state housing law. DeonticBench supports both direct deontic reasoning in natural language and an optional solver-based workflow. In the solver-based setting, models translate statutes and case facts into executable Prolog, producing a formal problem representation and an explicit execution trace. We release reference Pro
    
[^160]: 使用自然语言文本验证人类表征

    Validating Representations of Humans With Natural Language Texts

    [https://arxiv.org/abs/2603.05136](https://arxiv.org/abs/2603.05136)

    提出了“人类表征保真度”这一新的算法审计维度，通过将个人的输入表征与捕捉其真实生活境况的自然语言文本进行对比，来检验算法决策系统对个体的表征是否忠实可靠。

    

    当数据点代表人类时，“让数据自己说话”（Benzécri 1973）这一要求可以从字面意义上得到落实。然而，关于人类的算法决策，例如贷款审批或大学录取，并未真正倾听数据本身。算法决策系统用同一套群体层面的特征来表示每一个个体，却没有任何机制检验这种输入表征是否忠实于它所描述的那个人。我们提出了“人类表征保真度”，这是审计算法决策系统的一个全新维度。该方法将用于计算算法决策的、以任务为中心的个人输入表征，与以目标为中心的参考表征进行对比：后者是一段自然语言文本，能够捕捉该个体在决策任务方面的独特生活现实。这样的参考表征使表征保真度成为一个计算语言学问题，而自然语言处理领域已经为此提供了大量的……

    arXiv:2603.05136v2 Announce Type: replace  Abstract: When data points represent humans, the demand to let the data speak for itself (Benz\'ecri 1973) can be taken literally. Yet, algorithmic decision making about humans, such as loan granting or college admission, does not fully listen. Algorithmic decision systems represent every individual by the same population-level set of features, and nothing checks whether this input representation is faithful to the individual it describes. We introduce Human Representation Fidelity, a new dimension for auditing algorithmic decision systems. It compares a person's task-centered input representation, used to compute the algorithmic decision, with a target-centered reference representation: a natural language text that captures their unique lived reality with respect to the decision task. Such reference representations render representation fidelity a computational linguistics problem, for which natural language processing already offers much of 
    
[^161]: 置信流形：大语言模型表示中正确性的几何结构

    The Confidence Manifold: The Geometry of Correctness in LLM Representations

    [https://arxiv.org/abs/2602.08159](https://arxiv.org/abs/2602.08159)

    本文发现大语言模型内部表示中“正确性”信号具有极简的几何结构——仅需2-8维子空间中的两个类别质心即可实现真伪检测，25个样本就能恢复90%的检测性能，且通过激活引导可因果地将幻觉率改变多达10个百分点。

    

    当一个语言模型断言“澳大利亚的首都是悉尼”时，它知道这是错的吗？模型会像陈述事实一样流利地陈述错误观念，因此输出的不确定性无法回答这个问题。已知与真值相关的信号存在于残差流中，但其几何结构尚未被刻画：有多少个维度承载该信号、检测器可以有多简单，以及该信号是否可迁移。我们在11个模型（124M-14B）的teacher-forced答案上刻画了这种几何结构，并通过激活引导、概念擦除和分布式对齐搜索对其进行因果性测试。我们发现该结构非常简单：位于2-8维子空间中的两个类别质心即可匹配训练好的线性探针，且在GPT-2上仅需25个标注样本就能恢复全数据AUC的90%。在六个模型上，激活引导可将幻觉率改变多达10个百分点，而概念擦除会使检测性能降至随机水平。分布式对齐搜索作为唯一能界定（原文在此处截断）。

    arXiv:2602.08159v3 Announce Type: replace-cross  Abstract: When a language model asserts that "the capital of Australia is Sydney," does it know this is wrong? Models assert misconceptions as fluently as facts, so output uncertainty cannot answer the question. Truth-related signals are known to exist in the residual stream, but their geometry remains uncharacterized: how many dimensions carry the signal, how simple a detector can be, and whether it transfers. We characterize this geometry on teacher-forced answers in 11 models (124M-14B) and test it causally with activation steering, concept erasure, and distributed alignment search. We find the structure to be simple. Two class centroids in a 2-8 dimensional subspace match a trained linear probe, and on GPT-2, 25 labeled examples recover 90% of full-data AUC. Steering shifts hallucination rates by up to 10 percentage points on six models, and erasure drops detection to chance. Distributed alignment search, the only method that bounds 
    
[^162]: RE-TRAC：面向深度搜索智能体的递归轨迹压缩

    RE-TRAC: REcursive TRAjectory Compression for Deep Search Agents

    [https://arxiv.org/abs/2602.02486](https://arxiv.org/abs/2602.02486)

    提出Re-TRAC框架，通过在每条轨迹后生成结构化状态表示并将其作为后续轨迹的条件，实现跨轨迹探索与全局知情规划，使用前沿LLM时在BrowseComp上超越ReAct 15-20%，并通过Re-TRAC感知的监督微调使较小模型达到最先进性能。

    

    基于大语言模型（LLM）的深度研究智能体大多构建于ReAct框架之上。这种线性设计使得智能体难以回访先前的状态、分支到其他搜索方向，或在长上下文中保持全局意识，常常导致陷入局部最优、冗余探索和低效搜索。我们提出Re-TRAC，一个智能体框架，通过在每条轨迹结束后生成一个结构化状态表示（总结证据、不确定性、失败和未来计划），并让后续轨迹以该状态表示为条件，从而实现跨轨迹探索。这使得智能体能够进行迭代反思和全局知情的规划，将研究重新定义为一个渐进式过程。实证结果表明，使用前沿大语言模型时，Re-TRAC在BrowseComp基准上持续超越ReAct 15-20%。对于较小的模型，我们引入了Re-TRAC感知的监督微调，在可比成本下实现了最先进的性能。

    arXiv:2602.02486v2 Announce Type: replace-cross  Abstract: LLM-based deep research agents are largely built on the ReAct framework. This linear design makes it difficult to revisit earlier states, branch into alternative search directions, or maintain global awareness under long contexts, often leading to local optima, redundant exploration, and inefficient search. We propose Re-TRAC, an agentic framework that performs cross-trajectory exploration by generating a structured state representation after each trajectory to summarize evidence, uncertainties, failures, and future plans, and conditioning subsequent trajectories on this state representation. This enables iterative reflection and globally informed planning, reframing research as a progressive process. Empirical results show that Re-TRAC consistently outperforms ReAct by 15-20% on BrowseComp with frontier LLMs. For smaller models, we introduce Re-TRAC-aware supervised fine-tuning, achieving state-of-the-art performance at compar
    
[^163]: RW-Post：真实世界中可审计、基于证据的多模态事实核查

    RW-Post: Auditable Evidence-Grounded Multimodal Fact-Checking in the Wild

    [https://arxiv.org/abs/2512.22933](https://arxiv.org/abs/2512.22933)

    本文提出了真实世界多模态事实核查基准 RW-Post 及参考框架 AgentFact，实验表明精心整理的证据对各类大型视觉语言模型的核查效果提升远大于帖子图像本身，但判断证据是否充分仍是难题。

    

    多模态虚假信息日益借助视觉说服手段，即通过挪用或篡改的图像来强化误导性文本。我们提出了 RW-Post，一个面向真实世界多模态事实核查、帖子对齐的图文基准，具备可审计的标注：每个实例将原始社交媒体帖子与推理轨迹及证据条目相关联，这些内容通过 LLM 辅助的流水线从人工撰写的事实核查文章中提取。RW-Post 支持闭卷、有界证据和开放网络三种评估设置，以评估模型在图像、证据和工具访问权限不同的条件下的表现。我们的参考框架 AgentFact 在三个事实核查基准上取得了比现有基于搜索的系统更高的 F1 分数。针对开源权重和专有大型视觉语言模型（LVLM）的实验表明，尽管性能差距显著，所有模型从精心整理的证据中获得的收益都远大于仅凭帖子图像，而判断证据何时不足仍然十分困难。代码和数据集将公开发布。

    arXiv:2512.22933v5 Announce Type: replace  Abstract: Multimodal misinformation increasingly leverages visual persuasion, where repurposed or manipulated images strengthen misleading text. We present RW-Post, a post-aligned text-image benchmark for real-world multimodal fact-checking with auditable annotations: each instance links the original social-media post with reasoning traces and evidence items extracted from human fact-check articles via an LLM-assisted pipeline. RW-Post supports closed-book, evidence-bounded, and open-web evaluation to assess models with different access to image, evidence and tools. Our reference framework, AgentFact, achieves higher F1 than existing search-based systems on three fact-checking benchmarks. Experiments with open-weight and proprietary LVLMs show that, despite large performance gaps, all benefit far more from curated evidence than from the post image alone, while judging when evidence is insufficient remains difficult. Code and dataset are releas
    
[^164]: EnchTable：微调大型语言模型中的统一安全对齐迁移

    EnchTable: Unified Safety Alignment Transfer in Fine-tuned Large Language Models

    [https://arxiv.org/abs/2511.09880](https://arxiv.org/abs/2511.09880)

    EnchTable提出了一种基于神经正切核安全向量蒸馏与干扰感知合并的新框架，无需大量再训练即可将安全对齐迁移到微调后的下游大语言模型中，在保持任务性能的同时恢复其安全性。

    

    许多机器学习模型都是从大型语言模型（LLM）微调而来，以便在代码生成、生物医学分析和数学问题求解等专门领域实现高性能。然而，这种微调过程往往会引入一个关键漏洞：安全对齐的系统性退化，这破坏了伦理准则并增加了有害输出的风险。为应对这一挑战，我们提出了EnchTable，一个新颖的框架，旨在无需大量再训练的情况下，将安全对齐迁移并维持在下游LLM中。EnchTable利用基于神经正切核（NTK）的安全向量蒸馏方法，将安全约束与任务特定推理解耦，从而确保在多种模型架构和规模上的兼容性。此外，我们的干扰感知合并技术能够有效平衡安全性与实用性，在不同领域中最大限度地减少性能折损。

    arXiv:2511.09880v2 Announce Type: replace  Abstract: Many machine learning models are fine-tuned from large language models (LLMs) to achieve high performance in specialized domains like code generation, biomedical analysis, and mathematical problem solving. However, this fine-tuning process often introduces a critical vulnerability: the systematic degradation of safety alignment, undermining ethical guidelines and increasing the risk of harmful outputs. Addressing this challenge, we introduce EnchTable, a novel framework designed to transfer and maintain safety alignment in downstream LLMs without requiring extensive retraining. EnchTable leverages a Neural Tangent Kernel (NTK)-based safety vector distillation method to decouple safety constraints from task-specific reasoning, ensuring compatibility across diverse model architectures and sizes. Additionally, our interference-aware merging technique effectively balances safety and utility, minimizing performance compromises across vari
    
[^165]: ARAG：面向个性化推荐的智能体检索增强生成

    ARAG: Agentic Retrieval Augmented Generation for Personalized Recommendation

    [https://arxiv.org/abs/2506.21931](https://arxiv.org/abs/2506.21931)

    ARAG提出一个由用户理解、自然语言推理验证、上下文摘要和物品排序四个LLM智能体协作的智能体检索增强生成框架，能动态捕捉用户偏好，在Amazon数据集上NDCG@5最高提升29.2%。

    

    检索增强生成（RAG）可以通过向大语言模型（LLM）提示词中添加外部上下文来改进推荐效果，但现有方法依赖静态检索启发式规则，难以捕捉细微且不断演变的用户偏好。我们提出了ARAG，一个面向个性化推荐的智能体检索增强生成框架。在RAG流程中，四个LLM智能体协同工作：用户理解智能体总结长期偏好与会话偏好；自然语言推理（NLI）智能体验证检索到的物品文档是否符合推断出的用户意图；上下文摘要智能体压缩已被接受的证据；物品排序智能体根据上下文匹配度对候选物品进行排序。在三个Amazon数据集上使用GPT-3.5和Llama-3.1-8B进行的实验表明，ARAG显著优于基础RAG和基于时效性的基线方法，NDCG@5最高提升29.2%，Hit@5最高提升21.8%；消融实验量化了各智能体的贡献。我们将ARAG的设计部署在了（原文摘要在此处被截断）

    arXiv:2506.21931v3 Announce Type: replace-cross  Abstract: Retrieval-Augmented Generation (RAG) can improve recommendation by adding external context to large language model (LLM) prompts, but existing approaches rely on static retrieval heuristics that miss nuanced, evolving user preferences. We introduce ARAG, an Agentic Retrieval-Augmented Generation framework for personalized recommendation. Within the RAG pipeline, four LLM agents collaborate: a User Understanding Agent summarizes long-term and session preferences, a Natural Language Inference (NLI) Agent checks retrieved item documents against the inferred intent, a Context Summary Agent condenses the accepted evidence, and an Item Ranker Agent ranks candidates by contextual fit. On three Amazon datasets with GPT-3.5 and Llama-3.1-8B, ARAG significantly outperforms vanilla RAG and recency-based baselines by up to 29.2\% in NDCG@5 and 21.8\% in Hit@5; an ablation quantifies the agents' contributions. We deployed ARAG's design in t
    
[^166]: 簇自动机

    Cluster automata

    [https://arxiv.org/abs/2503.22000](https://arxiv.org/abs/2503.22000)

    本文提出了一类新的聚类摩尔自动机（CMA），研究了其时间行为，并展示了若干应用。

    

    我们引入了一类新的聚类摩尔自动机（Clustered Moore Automata，CMA），研究了它们的时间行为，并描述了一些应用。

    arXiv:2503.22000v2 Announce Type: replace  Abstract: We introduce a new class of clustered Moore automata (CMA), investigate their temporal behavior, and describe some applications.
    

