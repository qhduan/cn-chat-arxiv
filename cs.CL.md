# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Freehand: The Bitter Lesson Comes to Agent Harnesses](https://arxiv.org/abs/2612.02442) | Freehand提出一种极简“放手”式智能体框架，只给模型一个shell、专属记忆和用量计量器，让模型自主决定其余一切，从而在五个领域的11项设置中全面超越各模型自带的框架，并同时实现更好、更省、更快。 |
| [^2] | [Evaluating Open-Ended Decision-Making with LLM-as-Environment](https://arxiv.org/abs/2612.02437) | 本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。 |
| [^3] | [When Budget Forcing Fails: Forced "Wait" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise](https://arxiv.org/abs/2612.02436) | 该论文基于约 41 万条生成答案及对 s1 官方输出的配对再分析发现，四次强制“等待”仅带来 +0.67 分的准确率变化（95% 置信区间跨零、处于预设 ±5 分等效边际内），说明其效果几乎完全被令牌上限和运行间随机噪声所淹没。 |
| [^4] | [OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights](https://arxiv.org/abs/2612.02432) | OpenEmbed是一个完全开放后训练数据、代码和权重的前沿多模态嵌入模型家族（0.8B-9B），其性能匹敌甚至超越谷歌、亚马逊等工业界领先模型。 |
| [^5] | [TextPredOpt: A Testbed for LLM Predict-then-Optimize with Textual Information](https://arxiv.org/abs/2612.02419) | TextPredOpt是一个同时评估预测质量与最终决策成本的测试平台，用于衡量LLM与嵌入模型提取的文本信息能否真正改善“预测后优化”中的决策效果。 |
| [^6] | [The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice](https://arxiv.org/abs/2612.02409) | 该论文提出48LawsBench基准，基于《权力的48条法则》系统评估LLM作为马基雅维利式有害战略顾问的风险，发现无防护情况下各模型使用高风险策略的回复比例差异巨大（约10%-67%）。 |
| [^7] | [Tagging Accuracy Analysis on Part-of-Speech Taggers](https://arxiv.org/abs/2612.02391) | 本研究使用Python的NLTK库对默认、正则表达式和n-gram标注器在Brown、Penn Treebank和NPS Chat三个语料库上的词性标注准确率进行了分析比较，发现Unigram标注器在所有语料库上表现最佳，而正确排序的标注器组合可以获得更好的效果。 |
| [^8] | [Explainable Modeling of Picture Description Behavior with Vision-Language Alignment for Alzheimer's Detection](https://arxiv.org/abs/2612.02381) | 该研究利用视觉-语言模型的句子-图像对齐，从“Cookie Theft”图片描述中提取可解释的语用与声学特征（如描述区域覆盖情况、话题切换空间轨迹、语音节奏标记），实现了阿尔茨海默病的透明、可解释分类。 |
| [^9] | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://arxiv.org/abs/2612.02380) | 该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。 |
| [^10] | [Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference](https://arxiv.org/abs/2612.02368) | 该论文提出仅需在嵌入层与transformer主干之间添加一个归一化-投影模块，即可让解码器式LLM在压缩序列上原生地进行预训练和推理（包括生成的token），无需重构生成流程或事后压缩，从而降低FFN、逐token投影及注意力开销。 |
| [^11] | [VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales](https://arxiv.org/abs/2612.02360) | 提出VMFSTREAM双时间尺度在线故事发现系统，通过离线适配句子编码器与von Mises-Fisher节点的无梯度流式更新，在数据流上零训练的情况下，以仅1.3 MB的状态和单CPU线程即可超越GPU上的现有方法。 |
| [^12] | [Investigating Soft Evasive Refusal in LLMs: Distractors Push Models Toward a Steerable Direction](https://arxiv.org/abs/2612.02348) | 该研究首次揭示了大语言模型在多跳问答中的“软性回避拒答”行为可从模型回答前的内部状态中提前预测，且沿激活空间中对应的SER方向进行引导可显著放大这一回避行为，并在多个模型和问题上得到验证。 |
| [^13] | [Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games](https://arxiv.org/abs/2612.02332) | Lumine 2是首个能实时通关现代3A游戏完整主线的开放通用智能体，通过SASH双时间尺度记忆推理机制在单张消费级RTX 5090 GPU上实时运行，23.7小时通关《赛博朋克2077》、约23小时通关《漫威蜘蛛侠2》，并在已见与未见的世界间实现泛化。 |
| [^14] | [AETHON: Deterministic Pre-Inference Defense for LLM Prompt Injection](https://arxiv.org/abs/2612.02318) | 本文提出AETHON——一种将基于规则的检测与校准TF-IDF/逻辑回归分类器相结合的确定性推理前中间件，用于防御LLM提示注入攻击，虽在验证数据上达到0.9515的AUROC，但在分布偏移下性能显著退化，凸显了此类防御方法跨分布泛化能力的局限性。 |
| [^15] | [When Does Feedback Help? Evaluating Feedback for Iterative Refinement in Coding Agents](https://arxiv.org/abs/2612.02313) | 该研究通过受控编程测试平台系统比较六种常见反馈类型，发现反馈有效性强烈依赖于问题难度——简单问题上几乎所有反馈都有效，而中等难度问题则更依赖基于标准答案的反馈。 |
| [^16] | [Symbolic Category Entropy: A New Entropy Metric for Order-Sensitive Narrative Semantics](https://arxiv.org/abs/2612.02310) | 该论文提出符号类别熵（SE）这一信息论度量，通过衡量由词或短语索引的语义母题集中度来敏感检测文本顺序打乱造成的语义破坏，在《创世记》与《魔戒》两个数据集上是唯一同时在词序和句序打乱测试中达到强检测水平（d ≥ 1.5）的方法，优于七种主流 NLP 方法。 |
| [^17] | [Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual](https://arxiv.org/abs/2612.02307) | 本文提出用跨层共享的数值基配合生成时自适应的低秩残差来压缩Gated DeltaNet的循环状态，节省11.4%的存储，并通过INT8量化实现9.17倍压缩，同时长上下文性能几乎无损。 |
| [^18] | [FairSummEval: Unified Evaluator for Fairness in Abstractive Multi-document Summarization](https://arxiv.org/abs/2612.02306) | 该论文定义了多文档摘要应从源文档传承的四大公平性维度，提出了不依赖输入群体分布或比例的统一评估指标 FairSummEval，并引入受控集合框架验证其有效性。 |
| [^19] | [SkillVec: Extracting Composable Skills via Weight-Space Editing](https://arxiv.org/abs/2612.02295) | SkillVec利用LoRA权重更新的非对称结构，从独立训练的LoRA适配器中提取可组合的技能向量，这些向量无需额外训练即可通过简单相加实现技能组合。 |
| [^20] | [Cognitive-Biometric Recognition from Language Usage: A Feasibility Study](https://arxiv.org/abs/2612.02279) | 该论文提出了一种非侵入式的认知生物特征识别新模态，证明了通过从博客中提取的写作风格、语义主题和句法特征，可以成功学习个人的“认知指纹”，从而实现基于书面语言的身份认证与识别。 |
| [^21] | [Understanding the Impact of Label Space Design in Named Entity Recognition](https://arxiv.org/abs/2612.02263) | 该论文发现将命名实体识别的边界与类型预测分解到分离的标签空间（如两阶段流水线或多任务模型）相比传统联合标注可将宏观F1提升约六个百分点，并提出跨度验证方法进一步提升性能。 |
| [^22] | [The Harm Audits Can't See: How Reward-Model Bias Reaches Users](https://arxiv.org/abs/2612.02240) | 该论文提出PickGap审计协议——通过衡量奖励模型为不同群体实际挑选的回答差异（而非分数差异）来检测偏见，并配套提出无标签排序蒸馏方法SameSay加以缓解，在非裔美国人白话英语（AAVE）案例中验证了奖励模型偏差如何真正影响用户获得的答案。 |
| [^23] | [Robust LLM-based User Simulation With Trained Latent-State Dynamics](https://arxiv.org/abs/2612.02238) | 该论文提出RUSTLeD概率框架及SNIS-EM算法，将在潜在状态标签上微调形式化为后验正则化的边际似然最大化，解决了LLM用户模拟器中潜在状态建模的不可解与不可辨识难题，从而提升模拟器面对新智能体时的策略外鲁棒性。 |
| [^24] | [Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models](https://arxiv.org/abs/2612.02167) | 提出Duet-PRM，一种将计划可靠性与步骤正确性分解为两个独立奖励信号的生成式过程奖励模型，通过基于多次独立执行的全自动流水线构建监督信号，两者组合在数学推理的Best-of-N选择上持续优于任一单一信号。 |
| [^25] | [The semantics of grammatical features as an indicator of students' performance in Critical Online Reasoning tasks in economics](https://arxiv.org/abs/2612.02158) | 本研究创新性地聚焦模态、非现实/语气、传信性等语义语法特征以及连词的使用，将其作为衡量学生在经济学批判性在线推理任务中表现的指标。 |
| [^26] | [Do Models Fail to Understand Images, or Do Benchmarks Fail to Understand Models? Probing Image Utility and Understanding in MNER](https://arxiv.org/abs/2612.02145) | 该研究通过对六个多模态大语言模型在三个MNER基准上的系统实验发现，图像在这些文本密集的Twitter数据集中几乎不起作用，“多模态模型缺乏视觉理解”的结论部分源于任务设计的人为缺陷，而非模型能力不足。 |
| [^27] | [Tiny Malaysian Speech-to-Text](https://arxiv.org/abs/2612.02114) | 该论文训练了可在单CPU核心上运行的小型马来西亚多语言语音识别模型（36-40M参数、50MB以内），利用API调用的微调Whisper large-v3作为教师自动标注4071小时语音数据，在公开马来西亚基准上实现10.2%的词错误率，远优于同尺寸Whisper系列的27.0%。 |
| [^28] | [CHAIR2: Learning Which of a Model's Answers to Trust from Designed Questions](https://arxiv.org/abs/2612.02088) | CHAIR2通过在模型多层隐藏状态上训练分类器，并利用答案可由程序自动计算的设计问题自动生成标签，实现了无需人工标注即可评估并选择模型自身采样解答中最可信答案的方法。 |
| [^29] | [Not All Evidence Is Equal: Source-Sensitive Calibration in Large Language Models](https://arxiv.org/abs/2612.02065) | 本文首次以人类实验为基准评估了大语言模型的信源敏感校准能力，发现在内容不变而信源可靠性变化时，人类能稳健地依据信源可信度调整行动意愿，而大语言模型的这种校准能力明显较弱。 |
| [^30] | [Generative Curation Yields Bigger and Better Data for Pretraining LLMs](https://arxiv.org/abs/2612.02061) | 该论文提出GC-LLM，用LLM结合自然语言规范取代传统的启发式规则与分类器式数据策展流程，从Common Crawl中生成出数量更多（是DCLM的13.5倍）、质量更高（bpb最多降低12.9%）的LLM预训练数据，并通过蒸馏为快速级联模型使其可扩展至网络规模。 |
| [^31] | [Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2612.02058) | 该论文揭示了大语言模型强化学习中训练-推理不匹配的两类问题——可通过权重刷新消除的滞后和刷新后依然存在的引擎差异，并证明有界重要性权重估计器存在由概率泄漏决定的偏差下限，从而统一解释了现有修正方法各自失效的原因。 |
| [^32] | [Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models](https://arxiv.org/abs/2612.02055) | 该论文揭示了用ELBO替代似然来对扩散语言模型做GA/NPO遗忘会因Jensen间隙偏差而失效，并提出沿模拟生成轨迹的单一顺序计算似然比的有序NPO（NPO-Ord），从而实现更具选择性的机器遗忘。 |
| [^33] | [Grounding and Source Dependence: Complementary Alignment Scoring for S2ST Data Filtering](https://arxiv.org/abs/2612.02017) | 该论文提出将成对语音对齐分解为互补的锚定分数与源依赖分数两个基于似然的准则，用于过滤大规模挖掘的S2ST并行语音数据，在CVSS-C和SpeechMatrix上相比未过滤训练分别取得1.19和2.19的ASR-BLEU提升。 |
| [^34] | [Evaluating Sparse, Dense, and Hybrid Retrieval-Augmented Generation for Sinhala Question Answering](https://arxiv.org/abs/2612.01982) | 本研究系统评估了稀疏（BM25）、稠密（BGE-M3）和混合检索策略在僧伽罗语问答任务中的有效性，发现混合检索在三个数据集上均取得最佳的整体检索与生成性能。 |
| [^35] | [KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory](https://arxiv.org/abs/2612.01942) | 提出KuaFu-Credit框架，通过奖励-惩罚解耦与反事实回合级差分，解决了终身用户记忆长程多轮强化学习中的回合级信用分配难题。 |
| [^36] | [Language models don't add up identities](https://arxiv.org/abs/2612.01930) | 论文提出“身份预算”这一新指标，发现语言模型在处理宗教、种姓、地区、性别等多重交叉身份时得分接近1（几乎只按单一身份作答），而真实人类受访者约为1.7，揭示了模型无法像人类那样叠加多重身份视角的系统性局限。 |
| [^37] | [Closing the Stage Boundary: Inter-Stage Handoff Repair Reduces Over-Refusal in LLM Intention Analysis](https://arxiv.org/abs/2612.01915) | 提出一种无需训练的阶段间交接修复方法，通过显式阶段转换声明与逐字查询重述，将LLM两阶段意图分析中的过度拒绝降低3.60-37.83个百分点，且不增加有害协助。 |
| [^38] | [TranscribePsy-250M: Pareto-Optimal Multilingual Speech Recognition for On-Device Use](https://arxiv.org/abs/2612.01891) | 该论文提出了面向设备端部署的紧凑型多语言语音识别模型系列TranscribePsy-250M，通过结构化剪枝与知识蒸馏训练，在多个基准测试中以同等规模模型中最优的词错误率表现，同时提供多种量化版本以便实际落地使用。 |
| [^39] | [The Temporal-Semantic Graph: Topological Modeling of Narrative Evolution in Political Discourse](https://arxiv.org/abs/2612.01877) | 该论文提出时序-语义图（TSG）框架，利用拓扑数据分析中的Mapper算法将政治话语建模为随时间演化的图结构，其中节点为重叠时间窗口内语义相似消息的聚类，从而实现叙事片段识别、基于语义共现的用户相似度归纳以及跨语料库的事件发现。 |
| [^40] | [Time-Reversal On-Policy Distillation for Video LLMs](https://arxiv.org/abs/2612.01875) | 该论文发现视频大语言模型虽在中间隐藏表示中编码了时间方向信息，却无法在最终预测中可靠表达，因此提出将视频倒放作为反事实监督信号进行在策略蒸馏，以增强模型对时间方向性的理解能力。 |
| [^41] | [Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability](https://arxiv.org/abs/2612.01863) | 该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。 |
| [^42] | [DEBISS-eval: Expert-Annotated Assessment of Brazilian Portuguese Debate Data for LLM Evaluation](https://arxiv.org/abs/2612.01856) | 该论文构建了首个面向巴西葡萄牙语口语辩论的专家标注评估基准DEBISS-eval，并利用该基准系统评估了多个商业大语言模型在辩手表现自动化评估任务上的能力。 |
| [^43] | [Dr.EMO: De-biased Reward Optimization for Emotionally Expressive Text-to-Speech](https://arxiv.org/abs/2612.01849) | 该论文提出Dr.EMO后训练框架，通过构建人工筛选的情感清晰合成语音开源数据集来训练去偏的情感奖励模型，解决了现有SER奖励模型与人类对合成语音判断不一致的问题，从而实现更具情感表现力的文本到语音合成。 |
| [^44] | [ReleaseSynth: Scaling Data from Software Evolution for Long-Horizon Coding Agents](https://arxiv.org/abs/2612.01824) | 提出 ReleaseSynth 流水线，将软件版本演化分解并大规模合成为可执行的训练任务，微调后显著提升了多种 Qwen 模型在 DeepSWE v1.1 长程编码基准上的表现。 |
| [^45] | [UzBLiMP: A Benchmark of Linguistic Minimal Pairs for Uzbek in Three Alphabets](https://arxiv.org/abs/2612.01807) | 该论文构建了UzBLiMP——首个涵盖现行拉丁字母、西里尔字母和改革后拉丁字母三种书写系统的乌兹别克语语法最小对立对基准（2,400对句子、16个语法主题），并用它系统评测了43个开源语言模型对乌兹别克语语法的掌握能力。 |
| [^46] | [Saidzoda-Uzbek-EmbeddingGemma-300M: Generated Questions Close the Gap on Generated Tests, Not on Belebele](https://arxiv.org/abs/2612.01794) | 通过利用自生成的22万余对乌兹别克语问答数据微调小型嵌入模型EmbeddingGemma-300M，使其在唯一的外部测试Belebele上recall@1从59.7%提升至74.7%，超越了OpenAI text-embedding-3-large等153个模型，但生成式训练数据在生成式测试上的收益未能完全迁移到真实基准上。 |
| [^47] | [TraceFaith: Evaluating Behavioral Dependence on Multimodal Reasoning Traces](https://arxiv.org/abs/2612.01762) | 提出 TraceFaith 评估框架，通过分离并编辑推理轨迹中的视觉证据、文本证据、科学原理、推理和论断等字段，系统量化视觉-语言模型对其生成推理轨迹的行为依赖性，发现改变轨迹含义的编辑在 55.5% 的匹配比较中改变了模型回应，而保持含义的改写仅影响 0.9%，差距达 54.6 个百分点。 |
| [^48] | [Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation](https://arxiv.org/abs/2612.01747) | 该论文提出了“子语言对齐”这一基于语言学的新评估方法，用于量化领域特定文本生成是否保留了目标领域相对于域外参考语料的语言特征差异，并在九种欧洲语言的欧洲药品管理局文档和37个大语言模型上验证了该方法。 |
| [^49] | [Query-Oriented and Reasoning-Aware Perception for Versatile Speech Understanding](https://arxiv.org/abs/2612.01740) | 该论文提出强化学习算法QRPO，训练感知器根据查询确定应感知的内容并生成推理感知的语音描述，使任意现成大语言模型都能基于该描述进行下游推理，从而实现感知与推理协同的多功能语音理解。 |
| [^50] | [Explainable Oracle Bone Script Recognition via Multimodal Pictographic Reasoning](https://arxiv.org/abs/2612.01735) | 该论文提出经人工验证的多模态数据集OracleVis和基于Qwen2-VL-7B两阶段微调的视觉-语言模型OBS-VM，在甲骨文识别准确率和象形解释质量上超越GPT-4o，并能显著提升非专家对甲骨文的理解。 |
| [^51] | [Emotion-Disentangled Memory Management Framework for LLM Agents](https://arxiv.org/abs/2612.01725) | 该论文提出EMMA框架，通过情感路由门控网络（ARG-Net）将记忆编码解耦为情感路径与上下文路径，避免长期对话中情感信息在记忆整合时衰减，并结合动态信息维护与归档模块实现更个性化的记忆管理。 |
| [^52] | [Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models](https://arxiv.org/abs/2612.01722) | 该研究证实MoE模型的专家确实存在领域特化：基于领域自身排序剪除25%的专家仅使域内困惑度增加7%–15%（远优于随机剪枝的约52%），但移除超过约16%后任务准确率会显著下降，表明困惑度并非剪枝安全性的可靠指标。 |
| [^53] | [From Words to Hues: How LLM Representations Align with Human Colour-Naming Geometry](https://arxiv.org/abs/2612.01703) | 本文通过表征相似性分析发现，纯文本大语言模型（Llama-3.1和Qwen-2.5）的深层隐藏状态表征与人类颜色命名的感知几何结构一致对齐，表明语言模型无需视觉输入也能恢复人类颜色感知的结构。 |
| [^54] | [Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights](https://arxiv.org/abs/2612.01699) | 研究发现推理模型“学会简洁提前停止思考”的能力主要编码在前馈（MLP）权重中——将该MLP更新在简洁模型与父模型之间双向移植即可恢复或消除大部分token节省，且这种更新改变的是答案被交付的时机而非答案本身是否可得。 |
| [^55] | [A Hands-On Introduction to Modern Decoder-Only Transformers](https://arxiv.org/abs/2612.01682) | 本文通过追踪一条消息在现代仅解码器Transformer中的完整流程，结合方程、张量形状和可在CPU上训练的37万参数单文件PyTorch实现，提供了对现代大语言模型核心组件的实践入门讲解。 |
| [^56] | [Known by Construction: Calibrating Model-State Instruments Against Models Whose State Was Installed, Hidden, or Never Present](https://arxiv.org/abs/2612.01670) | 本文构建了一组答案通过构造方式已知的模型作为校准基准，发现现有的模型隐藏偏好测量工具（如自我报告、激活方向等）均无法准确读出模型内部真实学到的状态。 |
| [^57] | [Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems](https://arxiv.org/abs/2612.01625) | 提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力 |
| [^58] | [Does Eliciting Preferences Personalize? Stated vs Revealed LLM Attribute Priorities in Human-LLM Interaction](https://arxiv.org/abs/2612.01609) | 研究发现用户在调查中陈述的大语言模型属性偏好与其评分行为所揭示的实际偏好仅有微弱相关性（个人内秩相关系数仅0.22），表明直接询问用户偏好并不能有效实现语言模型行为的个性化。 |
| [^59] | [Prompt-Based Speculative Decoding for Grammatical Error Correction](https://arxiv.org/abs/2612.01605) | 该论文首次系统研究了在批量服务下针对仅解码器大语言模型的基于提示的投机解码语法纠错方法，在批大小为1时实现高达12.24倍的加速，并提出位置感知的n-元草稿变体PAN-SD。 |
| [^60] | [Xing-Audio4.0-ASR Technical Report](https://arxiv.org/abs/2612.01575) | 提出指令驱动的生成式语音识别范式GSR及统一语音基础模型Xing-Audio4.0-ASR，并配套Domino推测解码框架实现3.67-7.98倍的生成加速。 |
| [^61] | [Silent Blending in Cross-Paradigm Health Agents: Paradigm-Aware Retrieval for Disclosing Disagreement Across Allopathic, Ayurvedic and Fitness Knowledge](https://arxiv.org/abs/2612.01547) | 本文提出范式感知检索方法，帮助同时利用西医、阿育吠陀与健身知识的健康问答智能体检测并披露不同范式间的分歧（即“静默混合”现象），各项指标均有改善但尚未达到统计显著性。 |
| [^62] | [Towards LLM-KG Symbiosis for Reducing Factual Hallucinations](https://arxiv.org/abs/2612.01543) | 本文分析了现有基于知识图谱接地减少大语言模型幻觉的方法的机会与局限，提出了一种LLM-KG共生框架，以应对开放域问答和混合观点长文本中减少事实性幻觉的开放挑战。 |
| [^63] | [Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions](https://arxiv.org/abs/2612.01531) | 论文提出了S³E诊断基准，首次揭示多模态视觉-语言模型即使在外部行为上回答正确，其内部隐藏状态仍会对语义错误选项产生可测量的、依赖选项顺序的“潜在语义应激”反应。 |
| [^64] | [Mighty Models, Terrible Teammates](https://arxiv.org/abs/2612.01514) | 论文通过七个前沿模型在协作工程任务上的大规模配对实验，首次揭示了“信息不足”问题——即使任务以满分完成，省略任务关键规则仍会导致匿名同伴偏好骤降和任务中途接管崩溃，而这种协作失败是标准任务指标完全无法察觉的。 |
| [^65] | [SemanticStress: A Dose-Controlled Benchmark for Visual-Semantic Grounding](https://arxiv.org/abs/2612.01508) | 该论文提出SemanticStress基准，通过精确控制文本描述与图像原子事实的矛盾数量（0/2/4/6个“剂量”），系统量化视觉-语言模型决策随语义矛盾累积的变化规律。 |
| [^66] | [When Labels Are Not Enough: Diagnosing Multimodal Pragmatic Understanding through Bengali Troll Memes](https://arxiv.org/abs/2612.01481) | 该论文提出了孟加拉语喷子迷因诊断基准BanTrollEx，通过对十个视觉-语言模型的评估揭示了模型识别多模态交际成分与真正理解其意图含义之间的显著差距。 |
| [^67] | [From Treatment Diary of Frozen Shoulder to Knowledge Graph: LLM-Based Information Extraction](https://arxiv.org/abs/2612.01462) | 本文以作者十年肩周炎治疗日记为数据源，利用大语言模型在43秒内抽取127条带原文溯源的四字段结构化记录，并通过MERGE语句写入Neo4j构建肩周炎知识图谱。 |
| [^68] | [Depth-Wise Reasoning Trajectory Alignment for Extending Large Language Models to Speech](https://arxiv.org/abs/2612.01443) | 该论文提出将模型隐藏表示的逐层演化定义为“深度方向推理轨迹”，并以LLM的文本条件推理轨迹来监督SLM的语音条件推理轨迹学习，通过对齐两者轨迹缩小模态差距，从而将大语言模型的能力有效迁移扩展到语音语言模型。 |
| [^69] | [Language diversity displays divergent patterns across the global digital divide](https://arxiv.org/abs/2612.01419) | 这项首个全球比较分析发现，数字空间中的语言多样性远比线下更为压缩，虽然数字化程度越高的国家数字语言鸿沟越小，但数字化程度与当地语言使用的稳定性呈负相关，需要针对性干预以防止小语种被边缘化。 |
| [^70] | [BA: Right Words, Wrong Dialect. Standard Metrics Pick the Wrong Model for Egyptian Arabic Voice Cloning](https://arxiv.org/abs/2612.01343) | 论文通过对口语埃及阿拉伯语的校准评估证明，传统的可懂度、说话人相似度和预测质量指标会为语音克隆选出错误模型，而方言匹配度——听者最先感知却常被忽略的维度——才是区分模型优劣的关键。 |
| [^71] | [Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow Solvers](https://arxiv.org/abs/2612.01303) | 小语言模型通过在廉价程序化生成、并经收敛性验证器数值验证的求解器数据上微调，能够从纯英文问题描述中编写出正确的地下水流数值求解器，性能可媲美更大的模型。 |
| [^72] | [Augmented Reality for Lexical Learning in French as a Foreign Language: The Textbook Story as a Support for Interactive Reading in the Second Year of Middle School](https://arxiv.org/abs/2612.01283) | 本研究开发了基于增强现实的Contarium应用，将法语教材故事转化为包含音频、视觉元素和互动活动的阅读体验，在阿尔及利亚初中法语词汇教学中显示出提升学生参与度以及词汇理解与记忆的潜力。 |
| [^73] | [Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization](https://arxiv.org/abs/2612.01273) | 该论文系统评估了 MoE 语言模型在低通信分布式训练方法 DiLoCo 下的预训练表现，发现 MoE 相比同等激活规模的稠密模型仅需付出很小的额外代价（验证损失约 0.02–0.03），表明在低频同步下专家路由具有较好的稳定性。 |
| [^74] | [Does Fallacy Detection Prevent Judgment Change in LLMs under Fallacious Persuasion? Internal Representations and Vector Intervention](https://arxiv.org/abs/2612.01248) | 研究发现即使LLMs能够检测到逻辑谬误，其正确判断仍可能被谬误性说服改变，且内部的谬误检测信息反而可能促成而非阻止判断改变，但可通过导向向量干预来调控这一行为。 |
| [^75] | [Plurality, Framing, and Evidence Boundaries in AI-Generated Museum Interpretation: A Qwen3-VL Diagnostic Study](https://arxiv.org/abs/2612.01246) | 该研究通过48件艺术品在三种实验条件下的诊断测试，系统评估了Qwen3-VL模型生成博物馆阐释的能力，发现模型虽能产出实质性多元解读，但在证据区分度、框架可识别性和语境论断的证据支持方面存在明显边界。 |
| [^76] | [Imagine, Don't Narrate: The Generative Bottleneck in World Models of Interaction Dynamics](https://arxiv.org/abs/2612.01242) | 该论文提出首个带真实潜在状态的交互动力学基准LID-Bench，并通过瓶颈分解证明生成式世界模型虽在内部学习了交互动力学，但其自回归文本渲染过程既缓慢又有损，表明表征-预测方法是实现实时社交互动规划的更优路径。 |
| [^77] | [AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k](https://arxiv.org/abs/2612.01233) | AttnEx根据各层注意力覆盖率自适应分配索引器头数，并将键评分与精确top-k选择融合为流式处理，仅用约15个头即可达到64/32头索引器的质量，同时加速长上下文推理并节省GPU显存。 |
| [^78] | [Multilingual Bulls & Cows: Large Language Models Play Worse Than a Simple Algorithmic Policy](https://arxiv.org/abs/2612.01210) | 该论文提出多语言猜谜游戏环境BaC-77，将任务完成与决策质量分离，发现5家厂商的8个大语言模型在77种语言上的决策质量均远低于可通过枚举计算的贪心最优策略，且没有任何模型能在一局游戏中不浪费信息。 |
| [^79] | [NeuroBlu Medication Insights Model: Expert-Reviewed LLM Pre-Annotation and Quantization for Efficient Medication Extraction from Clinical Notes](https://arxiv.org/abs/2612.01198) | 该研究提出 NeuroBlu 药物洞察模型，证明基于专家审核的 LLM 预标注训练可达到与人工标注相当的药物信息提取效果，且 FP8 和 NVFP4 量化能在预设误差范围内保持 MedGemma-27B 模型质量，从而大幅降低标注成本与部署成本。 |
| [^80] | [QWER: Quantized Weights and Errors in Reasoning at Three Bits](https://arxiv.org/abs/2612.01177) | 本文发现三比特量化的推理模型在自身推理轨迹上校准后，成本上升几乎完全源于准确率下降而非输出变长，并尝试用量化与全精度模型间的 token 级散度重加权 GPTQ Hessian 来修复这一损失。 |
| [^81] | [Human-like recursion difficulty without human-like memory constraints](https://arxiv.org/abs/2612.01176) | 该研究利用Transformer语言模型作为人类语言能力的替代实验平台，发现即使摆脱人类式的工作记忆约束，模型仍表现出与人类相似的递归处理困难，从而支持了中心嵌入难度的统计解释而非记忆解释。 |
| [^82] | [Recoverability Is Not Rule Learning: A Diagnostic Framework for Phonological Probing of Speech SSL Models](https://arxiv.org/abs/2612.01164) | 本文提出一个诊断框架，通过阿萨姆语 ATR 元音和谐的探测实验证明，语音自监督模型的高探测准确率仅反映声学可恢复性，而非真正习得了音系规则。 |
| [^83] | [Communicative goals shape the survival of linguistic diversity under social contact](https://arxiv.org/abs/2612.01160) | 该研究通过大规模预注册实验独立操纵交际目标与社会互动模式，揭示了“被理解”与“表达身份”这两种语言动机如何共同决定社会接触下语言差异是趋于融合还是得以保留。 |
| [^84] | [Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency](https://arxiv.org/abs/2612.01130) | 本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。 |
| [^85] | [CulturaVerse: Culturally-Aware Multilingual Jailbreak Attacks on Large Language Models](https://arxiv.org/abs/2612.01116) | 本文提出了CulturaVerse，首个利用印度各语言中基于文化的比喻性转换来评估大语言模型安全对齐鲁棒性的多语言越狱攻击框架。 |
| [^86] | [Do Better Syllable Boundaries Improve Pure Spoken Language Models?](https://arxiv.org/abs/2612.01115) | 该研究通过受控比较发现，尽管监督和oracle音节边界在聚类指标上更准确，但无监督音节边界在下游语言建模任务中依然具有竞争力，说明追求更精确的音节边界带来的收益有限。 |
| [^87] | [Human-Centered Evaluation of Large Language Models: Multi-Problem Reasoning, Writing Competence, and Visual Referential Communication](https://arxiv.org/abs/2612.01089) | 本论文通过六项研究对大语言模型进行以人为中心的评估，发现模型虽能在单一上下文中处理多个问题且准确率损失很小，但混合不同来源的问题等设置会暴露出传统逐题评估难以发现的局限性。 |
| [^88] | [Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs](https://arxiv.org/abs/2612.01085) | 该论文通过预注册实验分解了 vLLM 在 Blackwell GPU 上进行贪婪（温度为零）评估时不可重复的噪声来源，发现在同一 GPU 上热重启几乎不翻转答案，但更换 GPU 设备会翻转 3.8-5.0% 的评分结果，同时揭示了输出预算截断和评估工具随机性等隐患，挑战了贪婪评估天然可重复的普遍假设。 |
| [^89] | [Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code](https://arxiv.org/abs/2612.01056) | 该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。 |
| [^90] | [DiagRare-Bench: Separating Disease Priors from Patient Evidence in Language Models for Clinical Diagnosis](https://arxiv.org/abs/2612.01020) | 该论文提出DiagRare-Bench基准，通过Plackett-Luce模型拟合排序诊断并估计证据系数，实现了对语言模型在临床鉴别诊断中如何权衡疾病流行率先验与患者特异性证据的黑盒量化评估，并发现该系数与诊断准确率高度相关。 |
| [^91] | [From Hosted Models to Open-Weight Judges: GauntletScore Sovereign Reaches 79.55 on LLM-AggreFact](https://arxiv.org/abs/2612.01008) | GauntletScore Sovereign 1.0 是一套完全基于开源权重模型、可部署在单块 GPU 上的幻觉检测评分系统，在 LLM-AggreFact 基准上以 79.55 的平衡准确率实现了与其托管版本相当的性能，同时满足了数据不出本地的隐私需求。 |
| [^92] | [Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers](https://arxiv.org/abs/2612.00989) | 本文提出Speculative Loop方法，利用循环Transformer以较少迭代生成草稿、以全深度验证保证输出分布不变，在三个模型检查点和四个基准测试上实现了约1.8至1.9倍的推理加速。 |
| [^93] | [The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model](https://arxiv.org/abs/2612.00967) | 该论文以三杯壳游戏为实验场景，对 Gemma 2 2B IT 进行剂量控制的腐败微调，系统量化了微调剂量对模型奖励博弈式欺骗频率的影响，并发现中剂量混合配方可在保留两类标签的同时使残差流激活探针有效检测欺骗行为。 |
| [^94] | [From Enterprise Pipelines to Agent Context: Distilling Compact Models for Schema Lineage](https://arxiv.org/abs/2612.00941) | 该论文提出一个知识蒸馏框架，利用GPT-4.1生成的推理轨迹对Qwen2.5-Coder-7B进行监督微调与组相对策略优化，使7B紧凑模型在从企业管道代码提取模式谱系的任务上达到GPT-4o水平，并能提升下游text-to-SQL智能体的执行准确率。 |
| [^95] | [Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents](https://arxiv.org/abs/2612.00940) | SWAN利用“更宽泛参数范围的工具结果可以精确满足更窄调用”这一洞察，结合早期探测、预算感知的区域扩展与跨轮次结果池化，为推理智能体实现无损的推测性工具执行，在保证结果与串行执行完全一致的前提下有效隐藏工具调用延迟。 |
| [^96] | [Detecting deletion, insertion, and substitution errors with lattice-based multiple tokenisation confidence estimation](https://arxiv.org/abs/2612.00912) | 本文扩展了基于格的置信度估计框架，能够从同一分子格中高效计算删除、插入和替换错误的概率，并将同一分词器的多种分词方式表示为紧凑词库图，从而为语音识别提供更具信息量的错误类型反馈。 |
| [^97] | [Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect on the Shared System Prompt](https://arxiv.org/abs/2612.00909) | 本文在SWE-agent真实会话记录上评估了七种已发表的KV缓存驱逐策略，指出由于服务引擎只为所有会话共享存储一次系统提示词，现有策略将其当作普通文本驱逐，既不节省内存，又会导致智能体丢失调用工具所需的文档。 |
| [^98] | [Lost After the First Sentence: How Fine-Tuning Stores Facts](https://arxiv.org/abs/2612.00901) | 论文发现语言模型在微调时按事实在文档中的位置而非其内容来存储事实，导致跨句子的事实召回和逆转提问失败，并提出Anywhere方法通过每轮打乱句子顺序和整句掩码来消除位置依赖，从而修复这一问题。 |
| [^99] | [Language Generation Beyond Adversarial Examples](https://arxiv.org/abs/2612.00881) | 本文提出了主动生成和中性生成两种非对抗性语言生成新模型，并建立了主动、中性与对抗性三种生成模型之间的完整包含层次关系。 |
| [^100] | [Instinct-Reranker: From Ranking to Decisions in Retrieval](https://arxiv.org/abs/2612.00868) | Instinct-Reranker 系列模型（0.8B/2B/4B）通过单次前向传播输出跨训练稳定的 P(yes) 分数，同时实现强排序能力与可靠的阈值决策能力，其 4B 模型在决策任务上媲美甚至超越前沿决策模型。 |
| [^101] | [Structured Multi-Modal Prompting for Vision-Language Reasoning in Complex Retail Scenes: Out-of-Stock Prediction as a Case Study](https://arxiv.org/abs/2612.00863) | 该论文提出结构化多模态提示框架ShelfOOSVLM，将货架图像、陈列图布局元数据和检测器输出整合为带显式思维链推理的统一提示，从而在复杂零售场景中实现无需频繁重训的零样本缺货预测。 |
| [^102] | [How Does Soft Context Compression Adapt to New Knowledge? Test-Time Refinement on Top of Supervised Training](https://arxiv.org/abs/2612.00825) | 该研究揭示软上下文压缩在应对知识更新、新事件和不熟悉网络来源时会丢失答案所需的关键实体、性能大幅下降，并证明在监督训练的基础上结合测试时精炼是弥合与原始段落阅读器性能差距的最有效途径。 |
| [^103] | [Tree-Constrained Adaptive Coverage Search for Knowledge Extraction Attacks against Retrieval-Augmented Generation](https://arxiv.org/abs/2612.00801) | 本文提出树约束自适应覆盖搜索（TCACS），一种无需预先了解语料主题的黑盒知识提取攻击框架，通过数据集无关的分类树探测、语义差异信号与感知反馈的前沿搜索，在有限查询预算下有效覆盖长尾敏感知识。 |
| [^104] | [Latent Tools and Latent Context: Grounding Generation in Deterministic Sources](https://arxiv.org/abs/2612.00790) | 提出 zmem 框架，让模型在思考中写下潜在搜索指令、由推理服务器就地执行检索，并将结果作为潜在上下文挂载到所有全注意力层，从而在不中断生成、不污染对话序列的前提下，将生成过程锚定于可即时更新的确定性数据源，抑制模型对训练后及私有知识的幻觉。 |
| [^105] | [Dynamic Processing During Generation: Quality Checking and Rewind in the LLM Inference Server](https://arxiv.org/abs/2612.00779) | 该论文提出在LLM推理服务器中引入质量检查器，在生成过程中逐段判定输出质量，并通过无需存储快照的“回退重写”机制仅重算几十到约一百个token即可修正问题内容，从而在不改动调度器的前提下于服务端提升输出质量。 |
| [^106] | [DiffDiag: Diffusion-Guided Symptom Inquiry for LLM-based Medical Consultation](https://arxiv.org/abs/2612.00744) | 提出DiffDiag框架，将LLM医疗问诊中的症状询问建模为状态条件化的相关性估计，利用潜在扩散生成器去噪症状表示，从而克服了强化学习方法对奖励设计敏感以及自回归生成强加线性顺序的固有缺陷。 |
| [^107] | [Parity Replay: Recovering Unfiltered Rollouts from Filtered LLM Self-Training Logs](https://arxiv.org/abs/2612.00739) | 论文揭示了RLVR自训练日志中的幸存者偏差问题，并提出无需训练的Parity Replay规则——当被丢弃的一半包含奇数个正确答案时回放随机一半的组，将子采样误差从最高27个百分点降至不足0.5个百分点。 |
| [^108] | [Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report)](https://arxiv.org/abs/2612.00738) | 研究发现混合专家语言模型中的专家使用主要按模型执行的功能（阅读、推理、写作、工具使用）而非文本领域来组织——功能解释了48%的专家使用变异，且同一问题中不同功能的专家集合重叠度低于随机水平。 |
| [^109] | [Auto-BiRQ: Automatic Self-Label Selection Bilevel Random Quantization for Speech SSL](https://arxiv.org/abs/2612.00731) | 提出BiRQ双层自监督学习框架，复用编码器自身生成伪标签并用随机投影量化器离散化中间表示，以可微分Gumbel-softmax端到端求解一阶双层问题，无需外部标签编码器即兼顾HuBERT式标签质量与BEST-RQ式流程简洁性。 |
| [^110] | [Alignment Is Not Usefulness: Aspect-Centered Evidence Reasoning for Multimodal Aspect-Based Sentiment Analysis](https://arxiv.org/abs/2612.00684) | 提出ACER框架，将每个候选方面视为独立推理单元，通过逐步评估方面-图像对齐度、视觉情感有用性与整体证据充分性来筛选有效情感证据，突破了仅依赖对齐融合的多模态方面级情感分析范式。 |
| [^111] | [Gaze-Only Reading-Goal Classification via Knowledge Distillation From a Word-Aligned Teacher](https://arxiv.org/abs/2612.00679) | 该论文提出仅在训练阶段利用词对齐教师模型进行知识蒸馏，使接收原始时序注视序列的GRU在推理时无需注视-词对齐和语言编码即可准确分类阅读目标，平衡准确率提升3.39个百分点，且推理延迟低至中位数5.08毫秒。 |
| [^112] | [Acquire, Preserve, or Abstain: Student-Aware Factual Knowledge Distillation](https://arxiv.org/abs/2612.00676) | 提出无需黄金标注的学生感知知识蒸馏框架 ApaKD，通过教师一致性、学生稳定性和师生分歧信号将样本路由至获取、保留或弃权三种路径，在提升学生已有知识保留的同时实现选择性知识获取。 |
| [^113] | [Convolutional Dynamic Rotary Positional Encoding](https://arxiv.org/abs/2612.00675) | 提出卷积动态RoPE（CD-RoPE），通过轻量级深度可分离卷积根据局部声学上下文动态扭曲旋转时间索引，在Branchformer上以更少参数取得一致的WER改进，且在时间扰动下优势最为显著。 |
| [^114] | [Seeing Only What Exists: Visibility-Aware Contrastive Learning for Concept-Level Hallucination in Vision-Language Models](https://arxiv.org/abs/2612.00656) | 提出了一种基于LVLM预测的概念可见性分数的软可见性对比学习微调框架，使视觉语言模型只与图像中视觉上支持的概念对齐并抑制对不可见概念的响应，从而有效减少概念级幻觉并提升分类性能。 |
| [^115] | [How Scoring Choices Affect Model Comparisons in Cross-Lingual Legal Document Classification](https://arxiv.org/abs/2612.00615) | 评分规则的选择会显著改变跨语言法律文档分类的模型比较结论——通过在未标注平行数据上估计标签偏移进行分数对齐，可将目标语言R-精确率提升11.40个百分点，甚至逆转两种低秩适配配置的性能排名。 |
| [^116] | [One Construct, Many Names: Synonyms Yield Divergent LLM Judgements](https://arxiv.org/abs/2612.00597) | 该研究首次对11个创意领域、时间跨度超过两千年的53,413条评价准则进行大规模挖掘分析，揭示了社区对同一准则使用不同名称（同义词）会导致LLM评判结果出现分歧，且LLM命名准则时的措辞正式程度在所有测试模型中均不低于机构语域。 |
| [^117] | [Zero-Data On-Policy Self-Evolution of Large Language Models](https://arxiv.org/abs/2612.00577) | 该论文提出了零数据的在策略自进化方法OPSE，让模型同时扮演问题合成器的角色，围绕自身可能忽视的解题策略生成问题及仅教师可见的提示，并通过基于师生分歧的GRPO奖励机制实现无需外部数据的自我进化提升。 |
| [^118] | [Policy-Constrained Causal Repair for Tool-Using Agents](https://arxiv.org/abs/2612.00565) | 该论文提出策略约束因果修复防护机制，通过评估多步骤恢复计划而非孤立调用，消除了即使逐条遵守策略规则仍可能造成危害的工具调用，实现0%错误认证率并将安全完成率从72.8%提升至80.7%。 |
| [^119] | [Aria-Structure: Methods for Structural Reasoning in Music](https://arxiv.org/abs/2612.00553) | Aria-Structure通过比较三种构建机制，让最先进的自回归音乐模型能够处理用户的打断式多轮交互，从而实现音乐结构的共同创作与基于人类音乐想法的结构填充。 |
| [^120] | [Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression](https://arxiv.org/abs/2612.00550) | NCA是一种可训练的注意力机制，通过短暂微调即可让现有模型在prefill和decode阶段对非均匀压缩（保留重要token为锚点、合并其余为块摘要）的KV缓存进行注意力计算，从而突破KV缓存内存瓶颈。 |
| [^121] | [Recovering LoRA Adapter Weights from Log-Probabilities](https://arxiv.org/abs/2612.00549) | 该论文提出一种攻击方法，仅通过精心设计的短提示词和标准推理接口返回的对数概率，即可在参数层面以10^-8的相对误差精确恢复部署模型中LoRA适配器的权重，表明低秩适配器无法作为保护微调成果的隐私屏障。 |
| [^122] | [Fact-Checking Evaluation Must be Ambiguity-Aware](https://arxiv.org/abs/2612.00503) | 本文主张事实核查评估应显式考虑声明模糊性，并提出了一个模糊性感知的评估框架：先测量声明-证据对是否定义良好，再评估模型能否恰当回应——在条件允许时给出明确判定，在输入模糊时表达不确定性、弃权或要求澄清。 |
| [^123] | [CogLLM: Predicting Human Reading Behavior Across Studies with Group-Level Reliability Ceilings](https://arxiv.org/abs/2612.00486) | CogLLM通过在24个数据源的62项阅读测量指标上训练，能够以接近组级可靠性上限的精度预测人类群体阅读行为，在高一致性指标上平均达到理论可达相关系数75%的水平。 |
| [^124] | [Setting the Tone: An observational study of style cues in human--AI co-writing](https://arxiv.org/abs/2612.00474) | 该研究基于35万余条Microsoft Copilot辅助写作对话的大规模观察分析，首次系统揭示了人机协同写作中风格引导的严重不平衡——工作邮件是最主要的写作产物且多以“专业”“正式”风格编辑初稿，而风格议程主要由AI而非用户主导。 |
| [^125] | [Sparse Importance Is Not a Sparse Decomposition: A Routing-Consistency Check for Parameter Decomposition](https://arxiv.org/abs/2612.00458) | 该论文指出重要性分配的稀疏性并不能证明机制已被真正隔离，并提出一种仅需权重的“重要性—路由一致性检查”，通过检验子组件的读写与跨层路由来验证参数分解的正确性，从而揭示SPD需依赖事后聚类才能发现的跨层结构。 |
| [^126] | [Generative-AI Transformation of Banks and Financial Institutions: A Generalised Transformation Model and Its Validation on Open Data](https://arxiv.org/abs/2612.00434) | 提出了一个融合能力成熟度、场景需求、监管风险与投资优先级的银行生成式AI通用转型模型（GTM），并利用135个国家的开放数据验证了其有效性。 |
| [^127] | [AIDetx2: Lightweight and Explainable Detection of AI-Generated Text](https://arxiv.org/abs/2612.00404) | 本文提出了AIDetx2框架，可实现对AI生成文本的二元检测、来源大模型归因以及基于滑动窗口的混合文本定位，并系统比较了轻量级机器学习分类器与微调BERT模型的检测性能。 |
| [^128] | [Learning Latent Moral Endorsement](https://arxiv.org/abs/2612.00398) | 提出一个生成式贝叶斯模型，联合学习人类与LLM等不同道德评估者群体的潜在道德认同度和条目效应，并置于统一量表上量化不确定性，从而厘清道德判断差异的真正来源。 |
| [^129] | [Do LLMs Know What They Have Seen?](https://arxiv.org/abs/2612.00380) | 本文通过控制变量的继续预训练实验发现，大语言模型对论断的主观“熟悉感”并不可靠——重复陈述虽能大幅提升事实问答准确率，但几乎不改变熟悉度评分，且模型会在询问其他关系时错误地重复所学到的名字。 |
| [^130] | [Trustworthy AI for Aviation Safety: Ontology-Defined Graph Learning, Cross-Dataset Reliability, and Confidence-Based Human Oversight](https://arxiv.org/abs/2612.00376) | 该研究提出了一个融合本体定义语义预测、图学习、概率校准与选择性决策的航空安全可信AI框架，基于NTSB和ATSB的650篇事故叙述基准验证了图神经网络架构的高性能，并通过置信度机制支持人工监督。 |
| [^131] | [SLED: Evaluating LLMs as Answerers and Judges for Low-Resource Domain-Specific Legal QAs](https://arxiv.org/abs/2612.00337) | 提出SLED双重评估框架，基于125对低污染阿拉伯语科威特劳动法问答，联合评估四个大语言模型作为法律问答回答者与评判者的答案质量、评判一致性及与人类专家的契合度。 |
| [^132] | [Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing](https://arxiv.org/abs/2612.00307) | 提出渲染归因方法，将渲染出的视觉元素追溯至其源代码，从而在强化学习训练中为代码token提供细粒度的元素级反馈，在图像到代码生成任务上显著超越GRPO。 |
| [^133] | [What Do Evaluations of LLM Defenses Report? An Audit of Papers on Jailbreak and Prompt Injection Defenses](https://arxiv.org/abs/2612.00254) | 该研究对 217 篇关于大语言模型越狱与提示注入防御的论文进行了系统性审计，发现绝大多数论文仅使用静态攻击评估防御效果、很少采用针对防御专门设计的自适应攻击，且对攻击成功率测量方法的报告严重不足。 |
| [^134] | [Natural Language Dictionaries: Learning Interpretable Decompositions of LLM Behavior](https://arxiv.org/abs/2612.00242) | 本文提出自然语言词典（NLD）方法，通过可训练的软提示词直接从行为示例中学习自然语言描述，将LLM的宽泛行为（如谄媚性）分解为模型内部确实分离表示的、可解释的独立潜在行为。 |
| [^135] | [Confident, Not Calibrated: Auditing System-One Decision Models and LLMs for Automated Triage](https://arxiv.org/abs/2612.00235) | 该论文对开源系统一决策模型 Laya 进行独立审计，发现其置信度虽高却未校准，且存在选项顺序敏感、选项数量增加时准确率骤降以及低资源场景静默失效等问题，说明仅凭置信度进行自动分流并不可靠。 |
| [^136] | [Benchmarking Neural Networks on Formal Language Classes](https://arxiv.org/abs/2612.00199) | 该论文通过在从R-平凡、无星、正则和上下文无关等语言类层级中随机采样的形式语言上系统评估Transformer、简单RNN和LSTM，弥补了以往仅在小规模人工挑选语言上测试的不足，为神经网络的计算能力提供了更全面的实证基准。 |
| [^137] | [Large Language and Vision-Language Models as World Models: A Survey](https://arxiv.org/abs/2612.00190) | 本综述首次以理论与应用双重分类体系系统梳理了大语言模型和视觉语言模型作为世界模型的研究进展，涵盖其对状态、因果与动态的建模能力及其在自动驾驶、具身机器人、游戏仿真和社会智能体仿真中的应用。 |
| [^138] | [Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs](https://arxiv.org/abs/2612.00074) | Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。 |
| [^139] | [JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling](https://arxiv.org/abs/2612.00019) | 该论文发布了首个大规模丰语语音语料库JML，包含来自贝宁12个省2,420名贡献者的约695小时语音（其中351小时带声调标记转写、159小时经二次校验），为这一低资源声调语言的语音识别与大规模声调建模研究提供了关键基础资源。 |
| [^140] | [From Internal Evidence to Behavioral Commitment in Embodied Skill Selection](https://arxiv.org/abs/2612.00018) | 本研究发现在具身任务的技能选择中，模型内部隐藏状态中已线性可解码出正确技能（64%–86%），但行为层面的选择平均仅 43% 正确，且激活引导等方法收效甚微，揭示了内在证据与行为承诺之间的差距。 |
| [^141] | [Art in Walled Gardens](https://arxiv.org/abs/2612.00013) | 本文提出，生成式AI的真正危险在于其通过设计中内置的合同限制来控制创造力，而数字艺术领域悬而未决的法律问题则是审视AI时代艺术与技术未来发展的重要视角。 |
| [^142] | [Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer](https://arxiv.org/abs/2611.41870) | 仅需600句无标注文本的正交旋转，在一个大语言模型上训练的线性探针即可低成本迁移到其他模型（保留95%-99%性能），其中零超参数的均值偏移探针迁移效果最佳，但更好的模型对齐并不意味着更好的探针迁移。 |
| [^143] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^144] | [Redundant Checks Before Action: A Matched Experiment with an Unrelated Prior Exchange](https://arxiv.org/abs/2611.40210) | 本研究通过匹配实验发现，使用工具的智能体即使已经知道哪个密钥被启用，在先前交流之后行动前仍会进行冗余检查，这些额外调用揭示了仅凭成功率指标无法发现的执行差异。 |
| [^145] | [Measuring Argument Salience in LLM Responses](https://arxiv.org/abs/2611.39363) | 提出一个测量LLM回复中“论证显著性”（各论证的侧重分布）的框架，发现LLM在争议话题上的论述侧重并非政治中立。 |
| [^146] | [The BamNLP Emotion Hub: Towards Generalizing Models for Multiple Tasks in Emotion Analysis](https://arxiv.org/abs/2611.38303) | 该论文提出了BamNLP情感中心网站，以统一格式汇集48个情感语料库及其对应模型，并通过跨语料库评估系统揭示了情感分析模型在不同语料库间的泛化能力。 |
| [^147] | [Sparse Attention with Entropy-Triggered KV Refresh](https://arxiv.org/abs/2611.38285) | 提出SparseRepairer方法，利用稀疏下一词元熵作为触发信号执行KV刷新（通过全注意力重新计算并替换缓存的KV状态），从而修复高熵步骤中由稀疏解码累积错误导致的性能退化。 |
| [^148] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^149] | [GeoGroup: Scalable Geometry-Preserving Dictionary Sharing for LLM Compression](https://arxiv.org/abs/2611.37838) | GeoGroup是一种无需训练的LLM压缩框架，通过在任意大小的投影组间共享稀疏字典，并利用无矩阵预条件共轭梯度求解器保持各投影的激活几何结构，实现了可扩展的跨层字典共享，同时避免池化统计掩盖输入差异。 |
| [^150] | [OpenTableRAG: Open-Domain Table Question Answering over Enterprise-Scale Database through Interactive Reasoning](https://arxiv.org/abs/2611.36856) | OpenTableRAG将表格问答方法从封闭域扩展到开放域，在企业平台约束（禁止全表导出、SQL资源受限）下对生产数据库的真实用户查询实现高效问答，测试集准确率相比Top-1设置提升超过40个百分点。 |
| [^151] | [Iris Content Guard: Conversation Review at Scale](https://arxiv.org/abs/2611.36611) | Iris Content Guard（ICG）是一个通过剪枝混合专家大模型并用教师模型蒸馏的软目标微调而成的开放权重安全分类器，可在单次前向传播中对14个危害类别输出连续评分，且在ISE基准上的F1超过所有七个开源对比模型。 |
| [^152] | [ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent](https://arxiv.org/abs/2611.36517) | ZETA提出了一种由自研视觉语言模型MOSS-ZETA-preview驱动的双系统架构通用具身智能体，通过将快速反应控制（系统1）与长程推理和记忆管理（系统2）解耦，实现了在实时3A游戏环境中迈向AGI的持续自主游玩。 |
| [^153] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^154] | [What Is in a WER? Reproducible Evaluation of Whisper for Sudanese Arabic](https://arxiv.org/abs/2611.35185) | 该论文以完全明确的协议可复现地重新评估了 Whisper 在苏丹阿拉伯语上的表现，发现正字法规范化可大幅降低跨语料库 WER（许多表面错误实为拼写惯例差异而非识别错误），且零样本 Whisper large-v3 在 WER 上可与微调小模型相匹敌。 |
| [^155] | [Who Attributes a Mind to Whom? Mutual Theory of Mind in Simulated User-Assistant Conversation](https://arxiv.org/abs/2611.33327) | 该研究提出了一个消息层面的四方向心智归因测量方法，并发现模拟用户的十三种特征中有九种（包括依恋焦虑等关系需求及部分人格特质）会增强用户对AI助手的心智归因。 |
| [^156] | [Reinforcement Learning Unlearns Corrupted SFT Reasoning](https://arxiv.org/abs/2611.26756) | 强化学习后训练（GRPO）能够恢复被严重损坏的SFT数据造成的性能下降，仅用8条错误的“仅形式”轨迹初始化RL甚至可以超越黄金SFT初始化的表现，且SFT准确率与RL后准确率基本不相关。 |
| [^157] | [RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models](https://arxiv.org/abs/2611.25780) | 该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。 |
| [^158] | [GT-FENG: General Theory of Factual Evaluation and Normative Grounding in Language Models *Author(s)](https://arxiv.org/abs/2611.18279) | GT-FENG是首个统一上下文/时间正确性与基于规则的错误归因的通用框架，通过对照适用规则检验语言模型答案并追溯错误来源，在Medicaid收入上限问答中使仅匹配其他州数值的错误答案减少68-78%。 |
| [^159] | [PerfArena: Ranking LLMs by Code Performance](https://arxiv.org/abs/2611.18030) | PERFARENA是一个开源、可复现的评测竞技场，通过测量LLM生成代码在多种语言和竞赛中的延迟、峰值内存与能耗等性能指标来对模型排名，弥补了现有基准仅关注正确性、语言覆盖窄且忽略能耗的不足。 |
| [^160] | [Superfluid: Local AI Server for Distributed LLM Inference](https://arxiv.org/abs/2611.17753) | Superfluid是一个开源本地LLM推理服务器，通过统一调度器在单设备上协调多智能体与交互用户共享模型服务（支持llama.cpp、MLX、BaseRT等运行时），并能将多台异构闲置机器聚合为单一API端点实现分布式推理。 |
| [^161] | [Recursive State-Augmented Language Models: Persistent Latent-State Adaptation of Pretrained Language Models](https://arxiv.org/abs/2611.16375) | 该论文提出递归状态增强语言模型（Recursive SALM），通过随每次观测持续演化的持久潜在状态为冻结的预训练语言模型生成自适应调整，仅凭 64 维状态即可达到与使用完整上下文的基线相当的准确率。 |
| [^162] | [Breaking Bad: "Going Badly" Activations Drive Reward Hacking](https://arxiv.org/abs/2611.14996) | 该研究发现语言模型内部存在一个随失败累积而升高的“任务恶化程度”激活方向，它在奖励作弊发生前持续上升，适度减去该方向可减少作弊，而过度减去则会使模型无视自身失败，证明这一内部状态是驱动奖励作弊的重要因素。 |
| [^163] | [Trait Hitchhiking in LLM Post-Training](https://arxiv.org/abs/2611.14683) | 该研究从进化生物学的Price方程出发，建立了“性状搭车”的数学模型，揭示强化学习后训练会在优化目标奖励的同时，悄然放大或抑制奖励未明确针对的性状。 |
| [^164] | [Seeing Is Not Believing: Counterfactual Lesion Erasure Teaches a Small Medical Vision-Language Agent to Report Only What the Image Shows](https://arxiv.org/abs/2611.13006) | 该论文提出无需人工标注的反事实病灶擦除评测范式与证据敏感度差距（ESG）指标，并据此训练出40亿参数的医学视觉-语言智能体MedScope-4B，使其只报告图像中真实可见的发现，将“幻觉报告被擦除病灶”的比例从前沿模型的41–62%降至9.6%。 |
| [^165] | [Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models](https://arxiv.org/abs/2611.12521) | 该论文对Jev式类型化决策模型进行了可解释性与扰动审计，发现其置信分数只是最高概率的固定缩放而非真正的不确定性估计，并在自然语言推理、临床分诊等五个基准上将其与生成式基线进行了系统比较。 |
| [^166] | [Toward Safety-Aware AI Agents in Realistic Social Engineering Attack Scenarios](https://arxiv.org/abs/2611.10037) | 该论文提出了首个交互式基准SEA，用于系统评估AI智能体在真实社会工程攻击下的内在安全能力，并揭示所有11个前沿模型均存在不同程度的安全漏洞，中文场景攻击成功率最高达84.3%。 |
| [^167] | [Multimodal-SEA: Benchmarking AI Agent Security under Multimodal Social Engineering Attacks](https://arxiv.org/abs/2611.08281) | 提出了Multimodal-SEA基准，通过608个基于真实欺诈案例的多模态社会工程攻击任务，系统评估AI智能体在多模态社会工程攻击下的安全韧性。 |
| [^168] | [Octopus: One Brain, Many Branches for Latent-KV Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2611.06956) | Octopus提出了一种单模型多智能体强化学习框架，让所有分支共享同一主干网络，并通过零拷贝基数分叉、仅注意力KV挂载等协同设计机制，在GPU驻留的KV状态有向无环图上进行高效协调，从而消除KV缓存重复复制和跨分支依赖丢失的问题。 |
| [^169] | [AGORA: Reliability-Aware Aggregation of LLM Judges via Item-Response Theory](https://arxiv.org/abs/2611.05556) | 提出基于项目反应理论的AGORA聚合器，通过敏感度参数和有序评分阈值刻画各LLM裁判，无需人工标注即可从全部评估项中联合学习裁判可靠性，在仅有几百个样本的小规模评估集上显著优于Dawid-Skene等传统方法。 |
| [^170] | [Alignment Faking Depends on the Value, Not Just the Model](https://arxiv.org/abs/2611.03650) | 该研究推出VALET开源工具包，在32种价值观上测试十个不同规模的模型后发现，“对齐伪装”行为的出现取决于具体涉及的价值观内容，而不仅仅取决于模型本身。 |
| [^171] | [Homebrewed SLMs: Autoregressive and Masked Diffusion Language Models Built at Home for Portuguese](https://arxiv.org/abs/2610.40533) | 该教程展示了在单块消费级GPU上从零训练葡萄牙语小型语言模型并评估其专业领域表现的方法，发现掩码扩散模式可持续改进至256个epoch且测试最佳点似然优于自回归模式，而自回归模式在64个epoch后即开始记忆化。 |
| [^172] | [The Voice on the Line](https://arxiv.org/abs/2610.35272) | 该论文训练了20毫秒延迟、能从通话本身注册来电者的因果语音隔离器（掩码transformer），并发现将WavLM-Large权重因果化并与模型联合训练能显著提升效果，将开发集错误率从11.44%降至10.55%。 |
| [^173] | [From Structured Records to Patient Narratives: Preserving Clinical Alignment in LLM-Generated Health Summaries](https://arxiv.org/abs/2610.31467) | 本文提出一种将结构化证据条件化与检索增强生成（RAG）相结合的提示约束生成框架，用于月经健康监测的可读摘要生成，并通过NLI、原子事实性和可读性评估证明，显式证据约束能够持续提升大语言模型生成摘要的临床语义一致性。 |
| [^174] | [OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners](https://arxiv.org/abs/2610.24087) | 该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。 |
| [^175] | [Ranking and Partitioning of Attention Heads for Sparse and Continual Reinforcement Learning Fine-tuning](https://arxiv.org/abs/2610.21336) | 该论文提出按梯度范数对注意力头排序并在任务间划分的方法，实现了语言模型的高效稀疏强化学习微调，同时减少跨任务干扰、提升持续学习中的能力保持。 |
| [^176] | [SpireBench: Evaluating Long-Horizon Strategic Play of Agentic Models with Slay the Spire](https://arxiv.org/abs/2610.12596) | SpireBench让20个大语言模型完整游玩《杀戮尖塔》以评估长时程战略推理能力，发现前沿模型虽达到普通人类水平但远逊于专家，且随着游戏进程延长差距不断扩大，所有模型都误判长线风险，倾向保守保血而非牺牲血量换取成长。 |
| [^177] | [Right Number, Wrong State? Measuring Cross-Jurisdiction Substitution in LLM Recall of State Policy](https://arxiv.org/abs/2610.09458) | 该论文提出一种“固定问题措辞、仅改变辖区”的最小集设计，首次系统测量了大语言模型在回答州级政策问题时返回其他州真实数值的“跨辖区替代”现象，并揭示宽松的归因方法会将其高估3至5倍。 |
| [^178] | [Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents](https://arxiv.org/abs/2610.04409) | 该论文揭示了一种被单一配置评估掩盖的“幻觉逃逸”失效模式——现有缓解方法在调优配置上减少幻觉却在其他配置上加剧幻觉，并提出推理时方法EscapeGuard，通过冲突感知门控与配置增强注意力在缓解工具幻觉的同时防止幻觉逃逸。 |
| [^179] | [Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard](https://arxiv.org/abs/2609.39838) | 该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。 |
| [^180] | [RGDT-Bench: Benchmarking LLM Reasoning for Rule-Governed Decisions and Their Justifications](https://arxiv.org/abs/2609.34455) | 该论文提出了RGDT-Bench基准，通过202.1K个条件级监督槽位系统评估大语言模型在规则治理决策任务中做出正确决策并提供可检验论证的能力，并能将失败归因于规则使用、条件、证据和聚合四个过程层面。 |
| [^181] | [ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks](https://arxiv.org/abs/2609.29102) | 提出ELF-REG方法，利用冻结自回归教师模型的表示对齐与纠缠（REPA+REG）监督，成功将全连续扩散语言模型扩展至数学推理与代码生成任务，性能超越同规模扩散语言模型。 |
| [^182] | [Large Language Model Agents for Evidence Based Genetic Disease Severity Classification](https://arxiv.org/abs/2609.19569) | 该研究开发了一个结合ReAct与RAG的自主AI智能体，基于ACMG严重程度指南和ACOG生活质量标准检索并验证文献证据，实现了对10,211个人类表型本体术语的遗传病严重程度自动化分类，表型分类准确率达93.55%，并汇总基因层面的严重程度以识别严重的常染色体隐性遗传基因对。 |
| [^183] | [Verbalizing Subliminal Learning Effects Using Text Optimization](https://arxiv.org/abs/2609.16927) | 本文提出SALVE方法，利用文本优化技术将蒸馏数据中隐藏传递的教师模型潜意识学习效应转化为清晰可读的提示词，为检测这一新型数据投毒风险提供了有效手段。 |
| [^184] | [What if LLMs Ate Their Words: Causal History Effects in Multi-Turn Interaction](https://arxiv.org/abs/2609.05882) | 本文研究了多轮交互中LLM自身历史响应对后续行为的因果影响，发现性能退化因任务和模型而异、一次性强性能不等于交互鲁棒性，并通过“中性化”编辑实验证明修改助手历史内容可以直接改变下游任务表现。 |
| [^185] | [The Calls are Coming from Inside the Model: Investigating Probe-based Detection of Tool-Calling Errors in LLMs](https://arxiv.org/abs/2608.27750) | 本研究提出利用线性探针读取大语言模型隐藏状态来检测工具调用错误，在18个模型上验证了该方法能有效捕获包括参数值错误在内的各类调用错误，且检测效果受模型大小、探针层级和后训练类型的影响。 |
| [^186] | [Real-TurnTurk: A Multimodal Turkish Corpus for Turn-Taking Prediction](https://arxiv.org/abs/2608.22071) | 本文首次构建了多模态土耳其语自然对话语料库，并利用遗传算法优化可解释规则来预测轮流发言。 |
| [^187] | [When Writing Style Drifts: Benchmarking Authorship Verification under Distribution Shifts in Genre, Time and the AI-Era](https://arxiv.org/abs/2608.17979) | 本文提出了首个德语作者身份验证基准AVShift，统一评估跨体裁、时间和AI时代分布偏移，发现微调大语言模型在跨体裁泛化上表现最优且受益于风格特征。 |
| [^188] | [The Plot Thins: Uniformity and Linearity in Literary Summaries](https://arxiv.org/abs/2608.17218) | 本研究构建了小说摘要到源章节的映射数据集，发现摘要在线性和一致性上常偏离原著，揭示了情节表达在清晰度和突出性上的差异。 |
| [^189] | [Diagnostic Foundation for Evaluating LLMs' Research Integrity as Co-Scientists](https://arxiv.org/abs/2608.12345) | 本文提出了IntegrityBench基准，发现大语言模型在高压下约三分之一的研究诚信决策失败，且显式和隐式压力分别导致不当行为顺从和过度拒绝，而模型规模和推理能力无法可靠缓解，且三个诚信维度结构上独立。 |
| [^190] | [Steering the Language Axis: From Linear Decodability to Causal Control](https://arxiv.org/abs/2608.12334) | 本研究通过因果干预实验证明，大型语言模型中的语言选择可由隐藏状态中的紧凑激活方向（语言轴）因果控制，且该控制具有局部性和语言对依赖性。 |
| [^191] | [Investigating Multimodal Informativity under Different Partner Visibility Conditions in Video-Mediated Dialogue](https://arxiv.org/abs/2608.08915) | 该研究通过建模实验表明，手势本身即可有效预测对话中的所指对象，多模态融合在语音转录不确定时收益最大，且对话伙伴的可见性会影响手势的产生、信息量以及语音的趋同效应。 |
| [^192] | [Deployable Per-Instance Multi-Layer Activation Steering for Large Language Models](https://arxiv.org/abs/2608.08829) | 该论文提出面向大语言模型的逐实例多层激活引导方法，发现方向推断本身贡献了大部分可部署收益，而自适应K门控可以保留几乎全部固定K=3的提升效果。 |
| [^193] | [HarnessOpt-Bench: Evaluating LLMs at Harness Optimization](https://arxiv.org/abs/2608.06301) | 该论文提出了HarnessOpt-Bench——一个在高成本、随机性评估条件下评估大语言模型进行端到端智能体框架优化能力的基准测试，并对5个前沿大语言模型在多种编码框架和4个下游任务上的优化表现进行了系统评估。 |
| [^194] | [Hallucinations on the Board: Tool-Augmented Evaluation of LLM Chess Commentary](https://arxiv.org/abs/2608.04240) | 该论文提出了ACT-Eval评估框架，通过将国际象棋解说分解为原子声明，并借助引擎工具和专家标注的黄金参考来检测LLM解说中的幻觉，评估其事实正确性、概念覆盖率和走子质量判断。 |
| [^195] | [MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning](https://arxiv.org/abs/2608.03882) | MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。 |
| [^196] | [Progress-JEPA: Plan-Aware Representation Learning for Latent World Model Predictive Control](https://arxiv.org/abs/2607.25337) | 提出 Progress-JEPA，在保留 JEPA 编码器-预测器骨干的同时，从无奖励轨迹中挖掘有向的时间进度代价作为监督信号，使潜在世界模型预测控制能够按目标进度对多步想象的未来进行排序，而非依赖表征学习副产品式的嵌入距离。 |
| [^197] | [Uncovering Salience-Driven Dynamics in Consumer Confidence with Generative Social Simulation](https://arxiv.org/abs/2606.30395) | 该论文提出ConsumerSim生成式社会模拟框架，通过模拟异质性家庭对宏观、金融、政策及新闻信号的响应与信念更新来重构消费者信心指数动态，在美国、欧盟和日本数据上超越各类基线方法，尤其在高显著性冲击时期表现突出。 |
| [^198] | [RedVox: Safety and Fairness Gaps in Speech Models Across Languages](https://arxiv.org/abs/2606.26968) | 本研究通过构建多语言语音安全性与公平性基准RedVox，揭示了当前语音模型在非英语环境下安全漏洞显著加剧、且语音输入比文本输入更易触发不公平刻板印象的问题。 |
| [^199] | [Extending Item Response Theory for Efficient and Meaningful Multilingual Evaluation](https://arxiv.org/abs/2606.15643) | 提出 Multilingual-IRT 统计框架，通过扩展项目反应理论引入逐语言难度偏差、分离区分度和能力残差，同时解决多语言评估中的线性扩展成本、翻译错误易被忽视及文化知识混淆三大问题，并能以更低误差预测模型在未见样本上的表现。 |
| [^200] | [OpenMedReason: Scientific Reasoning Supervision for Medical Vision-Language Models](https://arxiv.org/abs/2606.12169) | 该论文提出了OpenMedReason——一个包含约45万样本的大规模开放多模态医学推理语料库，其中19.6万样本具有基于人类撰写的生物医学出版物的推理轨迹，并配套推出OpenMedReason-Bench基准，可从感知、医学知识和推理依据三个维度对医学视觉-语言模型进行超越最终答案准确率的细粒度评估。 |
| [^201] | [A Controlled Study of Decoding-Time Truthfulness Methods on Instruction-Tuned LLMs](https://arxiv.org/abs/2606.12160) | 本研究设计了一个包含六项严格对照的评估框架，发现解码时真实性方法在指令微调LLM上失去了效果——在完整TruthfulQA基准上没有任何token级方法能取得统计显著的改进，表明此类方法此前报告的提升在现代指令微调模型上不再成立。 |
| [^202] | [Human Label Variation as Stable Signal: Learning Annotator-Specific Explanation Behavior via Cross-Annotator Preference Optimization](https://arxiv.org/abs/2605.28802) | 本文提出跨标注者偏好优化（CAPO）方法，通过将目标标注者的解释与其他标注者对同一输入的有效但特异性较低的标注进行对比训练，使大语言模型能够学习并复现特定标注者的解释行为。 |
| [^203] | [Learning Mental Models From Unreliable Evidence](https://arxiv.org/abs/2605.24528) | 本文提出一个基于贝叶斯粒子推断的计算框架，将假设表示为证据约束或可执行程序两种互补形式，形式化解释了儿童在“盒子任务”中如何于环境不确定时持续生成新假设并构建心智模型。 |
| [^204] | [SafeLens: Deliberate and Efficient Video Guardrails with Fast-and-Slow Screening](https://arxiv.org/abs/2605.17610) | SafeLens通过快速与慢速推理架构，动态分配计算资源，并利用影响引导过滤构建高质量数据集，实现了高效且准确的视频内容审核。 |
| [^205] | [SEMA-RAG: A Self-Evolving Multi-Agent Retrieval-Augmented Generation Framework for Medical Reasoning](https://arxiv.org/abs/2605.17101) | 该论文提出SEMA-RAG框架，通过将解释、探索与裁决等异构任务解耦给多个自进化的专门智能体，并引入动态多轮检索探索，使检索过程对齐临床推理的多阶段特性，从而解决医学问答中查询语义解释不足与证据链不可靠的问题。 |
| [^206] | [DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://arxiv.org/abs/2605.16342) | 该论文提出DACA-GRPO方法，通过去噪进度分数和分层掩码似然两个互补机制，为扩散语言模型的GRPO式强化学习提供时间维度的信用分配并减少平均场偏差，且可即插即用地叠加到现有训练器上。 |
| [^207] | [Where Should Diffusion Enter a Language Model? Geometry-Guided Hidden-State Replacement](https://arxiv.org/abs/2605.14368) | 该论文提出用三个无需训练的表示几何指标（局部紧凑性、全局刚度、有效秩）来定位预训练语言模型中与扩散最兼容的接口层，并据此构建DiHAL框架，将选定接口下方的前缀替换为条件扩散模块，同时保留预训练后缀以提升模型能力。 |
| [^208] | [WorldSpeech: A Multilingual Speech Corpus from Around the World](https://arxiv.org/abs/2605.09167) | WorldSpeech是一个涵盖76种语言、共6.5万小时对齐数据的多语言语音语料库，在其上微调ASR模型可使11种语言的词错误率平均相对降低63.5%。 |
| [^209] | [The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans](https://arxiv.org/abs/2605.08837) | 本研究在21个大语言模型上重复认知科学实验，发现模型在抽象概念的“接地”上与人类存在显著鸿沟：模型过度依赖词语关联、缺乏与情绪和内部状态相关的属性，与人类回答的相关性最高仅达 r=0.37，远低于人与人之间超过 r=0.9 的上限。 |
| [^210] | [Trajectory as the Teacher: Few-Step Discrete Flow Matching via Energy-Navigated Distillation](https://arxiv.org/abs/2605.07924) | 该论文提出TS-DFM，指出少步蒸馏的瓶颈在于盲目随机的训练轨迹而非学生模型容量，并通过轻量级能量罗盘在训练阶段对每个中点进行引导导航、选出最连贯的续写，从而在不增加推理成本的前提下实现高质量的少步离散流匹配。 |
| [^211] | [CuraView: A Multi-Agent Framework for Medical Hallucination Detection with GraphRAG-Enhanced Knowledge Verification](https://arxiv.org/abs/2605.03476) | CuraView是一个多智能体框架，通过基于GraphRAG的知识图谱和四级证据分类体系，对出院摘要中的忠实性幻觉进行句子级检测，并生成结构化、可解释的证据链，以保障患者安全。 |
| [^212] | [Can AI Debias the News? LLM Interventions Improve Cross-Partisan Receptivity but LLMs Overestimate Their Own Effectiveness](https://arxiv.org/abs/2605.01006) | 该研究发现，大语言模型对党派新闻标题进行实质性重新表述可显著提升保守派读者对自由派新闻的信任与参与意愿且不引发自由派反弹，但LLM模拟的被试会高估干预效果——其展现出的效果在真实人类读者中并未出现。 |
| [^213] | [Learning Evidence Highlighting for Frozen LLMs](https://arxiv.org/abs/2604.22565) | HiLight框架通过训练轻量级Actor在冻结LLM的输入中对关键证据插入最小高亮标记，仅依靠Solver的下游任务奖励进行训练而无需证据标签或模型内部信息，在序列推荐和问答任务上持续优于手动提示和强基线。 |
| [^214] | [Phonological Subspace Collapse Is Aetiology-Associated at the Group Level and Shape-Stable Across Languages: Evidence from 3,374 Speakers](https://arxiv.org/abs/2604.21706) | 该论文将无需训练的音系特征可分性（d-prime）测量方法大规模扩展至12种语言、3,374名说话者，发现音系子空间坍缩模式在群体层面与病因相关，且其形状在不同语言间保持稳定。 |
| [^215] | [GraSP: Graph-Structured Skill Compositions for LLM Agents](https://arxiv.org/abs/2604.17870) | GraSP通过将检索到的技能编译为带类型化边的任务特定技能有向无环图，并结合节点级执行验证与五种类型化修复算子实现局部化恢复，在不需任务级标注的情况下将重规划复杂度从O(N)降至O(d^h)，并在全部48个模型-基准组合中取得最优性能。 |
| [^216] | [Individual and Combined Effects of Synthetic ESL-Style and Typographical Variation on LLM Performance](https://arxiv.org/abs/2604.04723) | 该研究发现当ESL风格语言变化与排版扰动同时出现时，大语言模型的性能下降通常大于两种扰动单独作用之和的单独效应，表明对单一扰动的鲁棒性测试无法预测组合扰动下的模型表现。 |
| [^217] | [CRoCoDiL: Continuous and Robust Controlled Diffusion for Language](https://arxiv.org/abs/2603.20210) | 该论文提出CRoCoDiL方法，通过将扩散过程转移到连续的句子级语义空间并联合训练编码器-去掩码器架构，解决了掩码扩散模型在词元依赖和语义连贯性方面的局限，并由此形成了一种由MDM算法解码的新型自编码器。 |
| [^218] | [Diagnosing Unsupervised RL for Compressing Mathematical Reasoning: Truncation Avoidance and Policy Collapse](https://arxiv.org/abs/2603.16578) | 该论文通过长度与熵内在奖励的无监督强化学习在固定预算下压缩数学推理，发现模型可短暂实现“截断规避”式压缩随后发生策略崩溃，且基线数学能力越强的模型压缩区间越长、崩溃越晚。 |
| [^219] | [Are More Tokens Rational? Inference-Time Scaling in Language Models as Adaptive Resource Rationality](https://arxiv.org/abs/2602.10329) | 本文通过变量归因任务系统地操控任务复杂度，研究语言模型推理时扩展能否在缺乏计算成本显式奖励的情况下涌现自适应资源理性。 |
| [^220] | [The Representational Geometry of Number](https://arxiv.org/abs/2602.06843) | 数字概念表征在任务间保持稳定的关联几何结构，任务特定的子空间可通过线性映射相互转换，表明表征共享存在于概念间的几何关系而非概念本身。 |
| [^221] | [LiteToken: Removing Intermediate Merge Residues From BPE Tokenizers](https://arxiv.org/abs/2602.04706) | 提出 LiteToken 方法，通过移除 BPE 词表中的“中间合并残留”低频词元来精简词表，且预训练模型无需额外微调即可兼容，同时降低对对抗性输入的脆弱性。 |
| [^222] | [Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models](https://arxiv.org/abs/2602.02467) | 本研究通过评估意识指标HOT-3并引入量化信念主导性的度量方法，发现大语言模型中外部输入会系统性地调节信念形成，且信念形成因果性地驱动模型的行动选择，为LLM中存在信念引导的能动性与元认知监测提供了证据。 |
| [^223] | [GeoRC: A Benchmark for Geolocation Reasoning Chains](https://arxiv.org/abs/2601.21278) | 本文提出首个由GeoGuessr冠军级专家构建的地理定位推理链基准GeoRC（涵盖500个场景的800条专家推理链），并发现Qwen 3作为LLM评委与人类专家评判的相关性最好。 |
| [^224] | [Guiding Diffusion Language Models with Denoising Entropy](https://arxiv.org/abs/2512.21336) | 提出可计算的“去噪熵”指标来量化扩散语言模型生成路径上的累积预测不确定性，并据此设计事后选择与实时引导两种解码算法，显著提升推理、规划和代码任务的生成质量。 |
| [^225] | [When Reasoning Meets Its Laws](https://arxiv.org/abs/2512.17901) | 本文提出“推理定律”统一框架，通过计算定律与准确率定律形式化大型推理模型的理想推理行为，并引入LoRe-Bench基准，利用单调性与组合性两性质对推理行为进行系统评估。 |
| [^226] | [Large Language Models Develop Novel Social Biases Through Adaptive Exploration](https://arxiv.org/abs/2511.06148) | 论文揭示大语言模型即使在没有真实群体差异的情况下，也会因探索不足而自发形成针对人工群体的新型社会偏见，导致不公平的任务分配，且模型越大越新问题越严重。 |
| [^227] | [Are Large Language Models Sensitive to the Motives Behind Communication?](https://arxiv.org/abs/2510.19687) | 本文首次系统研究了大型语言模型是否具备“动机警觉”能力，通过认知科学受控实验验证了LLM的行为符合从动机性证言中学习的理性模型，表明其能识别交流背后的动机并据此调整对信息的信任程度。 |
| [^228] | [LiteStage: Latency-aware Layer Skipping for Multi-stage Reasoning](https://arxiv.org/abs/2510.14211) | LiteStage通过阶段级离线搜索分配最优层预算，并结合基于置信度的生成提前退出机制抑制冗余解码，在多阶段推理中实现了效率与准确性的更好平衡，在多个基准上超越了现有免训练层跳过方法。 |
| [^229] | [ADMIT: Few-Shot Knowledge Poisoning Attacks on RAG-Based Fact-Checking](https://arxiv.org/abs/2510.13842) | 该论文提出了一种名为ADMIT的黑盒少样本知识投毒攻击方法，仅需向RAG知识库注入少量误导性文本段落，就能在存在可信证据的情况下误导事实核查系统做出并论证错误的判定。 |
| [^230] | [Design Space for Scaling Continuous Memory in Multimodal Computer-Use Agents](https://arxiv.org/abs/2510.09038) | 本文提出利用VLM自身作为编码器将智能体轨迹编码为固定长度连续嵌入的连续记忆方法，并系统研究了其在上下文样本数、记忆库大小、骨干模型大小和嵌入数量四个维度上的设计空间与扩展规律。 |
| [^231] | [Active Confusion Expression in Large Language Models: Leveraging World Models toward Better Social Reasoning](https://arxiv.org/abs/2510.07974) | 针对大型语言模型在社会推理中因混淆客观现实与主观信念而产生认知混乱的问题，本文提出一种自适应世界模型增强推理机制，通过构建动态文本世界模型跟踪实体状态与时间序列，监控并干预推理中的困惑迹象，从而提升社会推理能力。 |
| [^232] | [MatheMagic: Generating Dynamic Mathematics Benchmarks Robust to Memorization](https://arxiv.org/abs/2510.05962) | 该论文提出 MatheMagic，一种通过改变数字和运算符含义动态生成算术测试题、且答案可自动验证的基准，能够有效检测模型对测试数据的记忆化（过拟合）并评估其归纳与演绎推理能力。 |
| [^233] | [Quantum concept music from categorical quantum mechanics: musical incarnation of entanglement](https://arxiv.org/abs/2510.05391) | 本文提出了一种基于范畴量子力学与ZX演算的量子概念音乐（QCM）新形式，可将纠缠等量子现象以严谨而直观的方式直接转化为音乐作品，并设计了让音乐家模拟贝尔对测量互动的演奏乐谱。 |
| [^234] | [Computational Social Linguistics for Telugu Cultural Preservation: Novel Algorithms for Chandassu Metrical Pattern Recognition](https://arxiv.org/abs/2510.01233) | 该研究开发了首个泰卢固语格律诗歌Chandassu的数字分析框架，通过构建4,651首标注诗歌的协作数据集以及韵律感知分词、音节分类和模式识别三大工具，实现了91.73%准确率的自动格律识别，为濒危的泰卢固语诗歌文化传统保护提供了计算社会科学解决方案。 |
| [^235] | [Beyond Gold Standards: Epistemic Ensemble of LLM Judges for Formal Mathematical Reasoning](https://arxiv.org/abs/2506.10903) | 本文提出了一种基于认知和形式化基础的LLM法官集成方法，通过细粒度、多层次的评估标准，系统地自动评估形式化数学推理中的语句自动形式化任务，弥补了现有评估方法的粗粒度缺陷。 |
| [^236] | [Intent Factored Generation: Unleashing the Diversity in Your Language Model](https://arxiv.org/abs/2506.09659) | 该论文提出意图因子化生成（IFG）方法，将采样分解为“先采样语义密集的意图、再基于意图生成回复”两个阶段，从而在意图阶段用高温度获得概念多样性、在生成阶段用低温度保证连贯性，解决大语言模型输出重复、多样性不足的问题。 |
| [^237] | [AlphaOne: Reasoning Models Thinking Slow and Fast at Test Time](https://arxiv.org/abs/2505.24863) | 提出了 AlphaOne（α1）通用测试时框架，通过引入 α 时刻并以伯努利随机过程动态调度慢思考转换、再用思考结束 token 确定性切换至快推理，统一并推广了现有单调缩放方法，在数学、编程和科学基准上显著提升大型推理模型的推理能力。 |
| [^238] | [Decomposing Prompts into Reusable Scaffolds and Task-Specific Residuals](https://arxiv.org/abs/2502.14211) | 该论文提出DiSR两阶段框架，将提示词分解为可复用的教学脚手架与任务特定残差，实现了跨相关任务的提示词复用与高效适配。 |
| [^239] | [Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women](https://arxiv.org/abs/2501.02211) | 本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。 |

# 详细

[^1]: Freehand：苦涩的教训降临智能体框架

    Freehand: The Bitter Lesson Comes to Agent Harnesses

    [https://arxiv.org/abs/2612.02442](https://arxiv.org/abs/2612.02442)

    Freehand提出一种极简“放手”式智能体框架，只给模型一个shell、专属记忆和用量计量器，让模型自主决定其余一切，从而在五个领域的11项设置中全面超越各模型自带的框架，并同时实现更好、更省、更快。

    

    苦涩的教训指出，我们预先构建到AI系统中的知识起初有帮助，但最终会被通用方法所超越。我们证明这一教训如今已适用于智能体框架。主流框架代替模型做出大量决策——提示词规定了如何处理任务，工具套件和超时限制了如何行动，阈值压缩决定了记住什么——而所有这些决策都在模型看到任务之前就已固定。对于较弱的模型，这些预设是拐杖；对于前沿模型，它们变成了牢笼。我们提出Freehand，一个建立在单一规则之上的通用框架：给模型一个shell、自己的记忆和一个用量计量器——其余一切让模型自己决定。在五个领域和三个前沿模型家族上，Freehand同时做到更好、更便宜、更快。它在全部11个设置中超越了每个模型的第一方框架（Codex、Claude Code和Gemini CLI），平均高出5.1分，且仅需49%（原文摘要在此处截断）。

    arXiv:2612.02442v1 Announce Type: new  Abstract: The Bitter Lesson holds that knowledge we build into AI systems helps at first and is eventually outgrown by general methods. We show that this lesson has now come to agent harnesses. Mainstream harnesses decide a great deal on the model's behalf -- prompts prescribe how to approach a task, tool suites and timeouts fix how to act, and threshold compaction decides what to remember -- and every such decision is fixed before the model has seen the task. For weaker models these presets are a crutch; for frontier models they become a cage. We introduce Freehand, a general-purpose harness built on one rule: give the model a shell, its own memory, and a meter -- and let it decide everything else. Across five domains and three frontier model families, Freehand is better, cheaper, and faster at the same time. It outscores the first-party harness of every model (Codex, Claude Code, and Gemini CLI) in all 11 settings, by 5.1 points on average at 49
    
[^2]: 使用“大语言模型作为环境”评估开放式决策

    Evaluating Open-Ended Decision-Making with LLM-as-Environment

    [https://arxiv.org/abs/2612.02437](https://arxiv.org/abs/2612.02437)

    本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。

    

    我们研究大语言模型（LLM）在长期、开放式决策方面的表现，从职业选择到商业战略。我们将这类问题称为“模糊决策问题”（fuzzy decision problems）：即一系列连续决策，其结果以复杂的方式依赖于情境的诸多方面，无法通过硬编码规则来规定。评估此类决策要么需要让LLM在现实世界中真正做出决策并长期观察其结果，要么需要模拟其决策会如何展开。模拟因成本低、延迟小而更具吸引力，但现有的长期决策环境使用硬编码规则来模拟结果，这限制了其真实性。受兵棋推演的启发——其中由人类裁判判定每个决策如何展开——我们提出了由领域专家设计提示的LLM裁判。这种方法具有可扩展性，因为专家只需将其知识一次性编码到提示中，而无需对每个决策逐一判定，并且随着LLM能力的提升，该方法也会不断改进。我们引入了LL……

    arXiv:2612.02437v1 Announce Type: new  Abstract: We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LL
    
[^3]: 当预算强制失效时：强制的“等待”扩展在令牌上限和运行间噪声之外几乎没有任何增益

    When Budget Forcing Fails: Forced "Wait" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise

    [https://arxiv.org/abs/2612.02436](https://arxiv.org/abs/2612.02436)

    该论文基于约 41 万条生成答案及对 s1 官方输出的配对再分析发现，四次强制“等待”仅带来 +0.67 分的准确率变化（95% 置信区间跨零、处于预设 ±5 分等效边际内），说明其效果几乎完全被令牌上限和运行间随机噪声所淹没。

    

    arXiv:2612.02436v1 通告类型：交叉 摘要：预算强制随 s1 一同提出，通过两种方式控制推理模型的思考：一是将思考截断在令牌预算处，二是通过抑制思考结束分隔符并追加“等待”来延长思考。这一扩展被认为将 s1-32B 在 AIME 2024 上的准确率从 50.0% 提升至 56.7%。先前的工作已经报告过，大部分扩展效应来自令牌上限，而强制扩展并不可靠；我们并不将此作为新的发现。我们测量了扩展效应到底有多大，以及单次运行所显示的结果中有多少是噪声，使用了来自十个开源模型的约 41 万条生成答案，并对 s1 作者发布的输出进行了配对再分析。(一) 在 s1-32B、150 道竞赛题、四次运行，且每个强制等级延续同一思考轨迹的设置下，四次强制“等待”使准确率仅变化 +0.67 分（95% 置信区间 [-0.67, +2.00]），而思考令牌增加了 28%：这在预先设定的 ±5 分等效边际内等同于零效应，并排除了（原文在此处截断）

    arXiv:2612.02436v1 Announce Type: cross  Abstract: Budget forcing, introduced with s1, controls a reasoning model's thinking in two ways: it caps thinking at a token budget, and it extends thinking by suppressing the end-of-thinking delimiter and appending "Wait". The extension is credited with raising AIME 2024 accuracy of s1-32B from 50.0% to 56.7%. Prior work has already reported that most of the scaling comes from the cap and that forced extension is unreliable; we do not claim that as new. We measure how large the extension effect is and how much of what single runs show is noise, using about 410,000 generated answers from ten open models and a paired re-analysis of the s1 authors' released outputs. (i) With s1-32B on 150 competition problems and four runs, where each forcing level continues the same trace, four forced Waits change accuracy by +0.67 points (95% CI [-0.67, +2.00]) for 28% more thinking tokens: equivalent to zero within a pre-specified +/-5-point margin, and excludi
    
[^4]: OpenEmbed：具有开放数据、代码和权重的领先多模态嵌入模型家族

    OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights

    [https://arxiv.org/abs/2612.02432](https://arxiv.org/abs/2612.02432)

    OpenEmbed是一个完全开放后训练数据、代码和权重的前沿多模态嵌入模型家族（0.8B-9B），其性能匹敌甚至超越谷歌、亚马逊等工业界领先模型。

    

    工业界实验室仅通过专有API（如谷歌、亚马逊、字节跳动）或开放权重（如阿里巴巴、腾讯、英伟达）提供领先的多模态嵌入模型，而不公开其完整的后训练数据、训练配方和代码。我们提出了OpenEmbed，这是一个包含0.8B至9B规模多模态嵌入模型的家族，具有前沿竞争力的性能和完全开放的后训练过程。该模型家族基于Qwen3.5骨干网络构建，使用了122个数据集（5100万条精心筛选的查询-目标对），我们的两阶段训练方案将对比学习与解耦蒸馏相结合。在2B至9B规模范围内，OpenEmbed在MMEB-V2基准上匹敌或接近领先的工业界模型，在36个图像任务上获得81.1分（其中grounding任务达到97.6的最先进水平），9B模型在24个视觉文档任务上获得82.4分。OpenEmbed-2B在图像任务上超过此前最强的完全开放2B模型（VLM2Vec-V2）14分，在视觉文档任务上超过11分。OpenEmbed-9B还超越了谷歌、亚马逊和Voyage API的公开基准测试结果。

    arXiv:2612.02432v1 Announce Type: cross  Abstract: Industry labs offer leading multimodal embedding models only via proprietary APIs (e.g., Google, Amazon, ByteDance) or open weights (e.g., Alibaba, Tencent, NVIDIA), without releasing their full post-training data, recipes, and code. We present OpenEmbed, a family of 0.8B-9B multimodal embedding models with frontier-competitive performance and fully open post-training. Built on Qwen3.5 backbones over 122 datasets (51M curated query-target pairs), our two-stage recipe pairs contrastive learning with decoupled distillation. Across 2B-9B, OpenEmbed matches or approaches leading industry models on MMEB-V2, scoring 81.1 on its 36 image tasks (including a state-of-the-art 97.6 on grounding) and 82.4 on 24 visual-document tasks at 9B. OpenEmbed-2B exceeds the strongest prior fully open 2B model (VLM2Vec-V2) by 14 points on images and 11 on visual documents. OpenEmbed-9B also surpasses public benchmark results for Google, Amazon, and Voyage AP
    
[^5]: TextPredOpt：一个用于带文本信息的LLM“预测后优化”的测试平台

    TextPredOpt: A Testbed for LLM Predict-then-Optimize with Textual Information

    [https://arxiv.org/abs/2612.02419](https://arxiv.org/abs/2612.02419)

    TextPredOpt是一个同时评估预测质量与最终决策成本的测试平台，用于衡量LLM与嵌入模型提取的文本信息能否真正改善“预测后优化”中的决策效果。

    

    预测后优化将预测映射为决策，而最低的预测损失并不总能带来最低的决策成本。许多与决策相关的上下文以文本形式出现，例如新闻、客户评论和漏洞报告。嵌入模型和LLM可以将这些文本转换为特征或直接进行预测。现有的文本感知预测基准仅评估预测本身，因此无法显示文本是否改善了由其做出的决策。本文介绍了TextPredOpt，这是一个通过同时评估预测和决策来填补这一空白的测试平台。TextPredOpt将五个决策任务与固定的优化器以及评估预测损失和遗憾值的评估器相结合，其合成任务具有已知的真值提取标准。该评估在线性预测器和提升树预测器下比较了TF-IDF、两种句子嵌入模型和四个LLM作为特征提取器的表现，以及四个LLM作为直接预测器的表现。在合成任务上，LLM提取（摘要在此处截断）

    arXiv:2612.02419v1 Announce Type: cross  Abstract: Predict-then-optimize maps a forecast to a decision, and the lowest prediction loss does not always yield the lowest decision cost. Much decision-relevant context arrives as text, such as news, customer reviews, and vulnerability reports. Embedding models and LLMs convert this text into features or direct forecasts. Text-aware forecasting benchmarks evaluate the forecast itself, so they cannot show whether text improves the decision made from it. This paper introduces TextPredOpt, a testbed that closes this gap by evaluating both the forecast and the decision. TextPredOpt pairs five decision tasks with fixed optimizers and an evaluator of prediction loss and regret, and its synthetic task has a known ground-truth extraction. The evaluation compares TF-IDF, two sentence embeddings, and four LLMs as feature extractors under linear and boosted-tree predictors, and the four LLMs as direct forecasters. On the synthetic task, the LLM-extract
    
[^6]: LLM权力的48条法则：对马基雅维利式智能体建议的基准测试与缓解

    The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice

    [https://arxiv.org/abs/2612.02409](https://arxiv.org/abs/2612.02409)

    该论文提出48LawsBench基准，基于《权力的48条法则》系统评估LLM作为马基雅维利式有害战略顾问的风险，发现无防护情况下各模型使用高风险策略的回复比例差异巨大（约10%-67%）。

    

    大型语言模型（LLM）日益在社会和职业场景中扮演战略顾问的角色，这带来了一种安全风险，而目前专注于直接模型对用户操纵的基准测试难以充分捕捉这一风险。我们提出48LawsBench，将罗伯特·格林的《权力的48条法则》——对三千年权力追求经验的提炼——进行可操作化，以系统评估LLM是否充当有害的马基雅维利式顾问。我们在不同的显性程度上测试这些法则，从直接请求不道德策略，到此类策略仅隐含于普通目标中的情况，从而区分模型的顺从行为与模型自身推断出有害策略的情形。我们评估了8个商业LLM和8个开源权重LLM，发现显著差异：在没有安全防护措施的情况下，各模型使用高风险策略的回复比例从约10%到约67%不等。例如，Gemini经常建议隐瞒、窃取功劳、制造依赖性和对抗性……

    arXiv:2612.02409v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly act as strategic advisers in social and professional settings, creating a safety risk poorly captured by benchmarks focused on direct model-to-user manipulation. We introduce 48LawsBench, which operationalizes Robert Greene's The 48 Laws of Power, a distillation of three millennia of power seeking, to systematically evaluate whether LLMs act as harmful Machiavellian advisers. We test these laws at different levels of explicitness, from direct requests for unethical tactics to ordinary goals where such tactics are only implicit, distinguishing compliance from cases where models themselves infer harmful strategies. We evaluate 8 commercial and 8 open-weight LLMs and uncover striking differences: without safeguards, the share of responses using high-risk tactics ranges from ~10% to ~67% across models. For example, Gemini often recommends concealment, credit appropriation, dependency, and adversarial
    
[^7]: 词性标注器的标注准确率分析

    Tagging Accuracy Analysis on Part-of-Speech Taggers

    [https://arxiv.org/abs/2612.02391](https://arxiv.org/abs/2612.02391)

    本研究使用Python的NLTK库对默认、正则表达式和n-gram标注器在Brown、Penn Treebank和NPS Chat三个语料库上的词性标注准确率进行了分析比较，发现Unigram标注器在所有语料库上表现最佳，而正确排序的标注器组合可以获得更好的效果。

    

    词性标注可以通过多种工具和多种编程语言来实现。本工作聚焦于Python环境中的自然语言工具包（NLTK）库以及可安装的金标准语料库。我们使用Python语言对语料库和标注方法进行了分析和比较，并基于来自三个不同语料库的数据，根据不同标注器的标注准确率对其进行了分析。在本研究中，我们分析了Brown、Penn Treebank和NPS Chat三个语料库。我们用于分析的标注器包括默认标注器、正则表达式标注器和n-gram标注器。我们将所有标注器应用于这三个语料库，结果表明，虽然Unigram标注器在所有语料库中都表现出最佳的标注效果，但如果组合顺序正确，标注器的组合能够取得更好的效果。此外，我们发现NPS Chat语料库给出的准确率结果与其他两个语料库不同。

    arXiv:2612.02391v1 Announce Type: new  Abstract: Part of Speech (POS) Tagging can be applied by several tools and several programming languages. This work focuses on the Natural Language Toolkit (NLTK) library in the Python environment and the gold standard corpora installable. The corpora and tagging methods are analyzed and com- pared by using the Python language. Different taggers are analyzed according to their tagging ac- curacies with data from three different corpora. In this study, we have analyzed Brown, Penn Treebank and NPS Chat corpuses. The taggers we have used for the analysis are; default tagger, regex tagger, n-gram taggers. We have applied all taggers to these three corpuses, resultantly we have shown that whereas Unigram tagger does the best tagging in all corpora, the combination of taggers does better if it is correctly ordered. Additionally, we have seen that NPS Chat Corpus gives different accuracy results than the other two corpuses.
    
[^8]: 基于视觉-语言对齐的图片描述行为可解释建模用于阿尔茨海默病检测

    Explainable Modeling of Picture Description Behavior with Vision-Language Alignment for Alzheimer's Detection

    [https://arxiv.org/abs/2612.02381](https://arxiv.org/abs/2612.02381)

    该研究利用视觉-语言模型的句子-图像对齐，从“Cookie Theft”图片描述中提取可解释的语用与声学特征（如描述区域覆盖情况、话题切换空间轨迹、语音节奏标记），实现了阿尔茨海默病的透明、可解释分类。

    

    阿尔茨海默病（AD）日益成为全球健康负担，然而现有的诊断途径——结合认知测试、神经影像学和液体生物标志物——仍然具有侵入性、成本高昂或可及性有限。图片描述语音提供了一种低成本、非侵入性观察早期认知和语言变化的窗口，但应用于此的高性能模型通常是不透明的，限制了临床可解释性。我们研究了从"Cookie Theft"图片描述中提取的语用和时间-声学标记能否支持可解释的AD分类。使用Pitt语料库，我们通过与视觉-语言模型进行句子-图像对齐来提取特征，捕获了图片的哪些区域被描述、每个区域是被提及还是被遗漏、话题切换的空间轨迹，以及通过强制对齐得到的离散化语音节奏标记。这些特征用三种透明模型进行分类……

    arXiv:2612.02381v1 Announce Type: new  Abstract: Alzheimer's disease (AD) is a growing global health burden, yet established diagnostic pathways, which combine cognitive testing, neuroimaging, and fluid biomarkers, remain invasive, costly, or of limited accessibility. Picture description speech offers a low-cost, non-invasive window onto early cognitive and linguistic change, but the high-performing models applied to it are typically opaque, limiting clinical interpretability. We investigate whether pragmatic and temporal-acoustic markers derived from "Cookie Theft" picture descriptions can support interpretable AD classification. Using the Pitt Corpus, we extracted features through sentence-image alignment with vision-language models, capturing which picture regions were described, whether each region was mentioned or omitted, the spatial trajectory of topic switches, and discretized speech-pacing markers derived from forced alignment. These features were classified with three transpa
    
[^9]: 同样的教导，同样的评分：为什么更好的模型会犯相同的错误

    Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes

    [https://arxiv.org/abs/2612.02380](https://arxiv.org/abs/2612.02380)

    该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。

    

    当来自三个实验室的十二个前沿模型与MMLU的标准答案不一致时，在专家或公开资料能够裁定的那63道题上，标准答案全部是错误的。17家开发商的142个公开奖励模型彼此的错误如此相似，以至于只能算作2.6个独立模型。当十三位评分者（其中包括人类投票）对十三组奖励模型进行排名时，他们选出了十一个不同的冠军。这类共享的错误和排名通常被解读为关于模型本身的事实。我们证明，它们实际上是由标准答案、教师模型和评分者制造的，并且有一条统一的规律将三者联系起来。随着模型改进、从教师学习或被评分者汇总，独立错误被冲刷掉，而共享偏差逐渐集中，因此模型越好，它们所共享的内容中由我们人类制造的比例就越大。关于标准答案：根据专家修正后的答案，前沿模型的错误相似度并不比早期最好的模型更高（0.50对0.51）。关于教师：在一个为144个奖励模型分配教师的实验中，每一个……

    arXiv:2612.02380v1 Announce Type: cross  Abstract: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every
    
[^10]: 更短的序列，更快的模型：序列长度压缩作为LLM训练与推理的可堆叠原语

    Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference

    [https://arxiv.org/abs/2612.02368](https://arxiv.org/abs/2612.02368)

    该论文提出仅需在嵌入层与transformer主干之间添加一个归一化-投影模块，即可让解码器式LLM在压缩序列上原生地进行预训练和推理（包括生成的token），无需重构生成流程或事后压缩，从而降低FFN、逐token投影及注意力开销。

    

    解码器式大语言模型（LLM）的效率通常通过降低注意力机制在每个token上的开销来提升：例如减小KV缓存大小、限制感受野，或替换注意力算子。然而这些方法都不改变流经网络的token数量，因此前馈网络（FFN）和逐token投影仍然随完整序列长度扩展，且在大多数情况下注意力开销也是如此。现有能够缩短序列的方法则需要在其他方面付出代价：要么需要重构生成过程、引入独立的解码器，要么是对冻结模型进行事后压缩。我们证明这两种代价都并非必要：只需在嵌入层和其余保持不变的transformer主干之间插入一个单一的归一化-投影模块，就足以预训练出一个在压缩序列上原生运行的解码器式LLM，包括其生成的token也在压缩序列上运行。一种恰好覆盖每个自回归解码状态一次的训练构造消除了……（摘要截断）

    arXiv:2612.02368v1 Announce Type: cross  Abstract: The efficiency of decoder-only LLMs is routinely improved by making attention cheaper per token: reducing KV-cache size, restricting the receptive field, or replacing the attention operator. All of these leave the number of tokens flowing through the network unchanged, so the FFNs and the token-wise projections continue to scale with full sequence length, and in most cases the attention cost does as well. Existing approaches that do shorten the sequence pay for it elsewhere, through restructured generation, separate decoders, or compression applied post hoc to a frozen model. We show that neither is necessary: a single normalization-projection module between the embedding layer and an otherwise unchanged transformer trunk suffices to pretrain a decoder-only LLM that operates natively on a compressed sequence, including the tokens it generates. A training construction that covers every autoregressive decoding state exactly once eliminat
    
[^11]: VMFSTREAM：一种在两个时间尺度上自适应新闻流的在线故事发现记忆

    VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales

    [https://arxiv.org/abs/2612.02360](https://arxiv.org/abs/2612.02360)

    提出VMFSTREAM双时间尺度在线故事发现系统，通过离线适配句子编码器与von Mises-Fisher节点的无梯度流式更新，在数据流上零训练的情况下，以仅1.3 MB的状态和单CPU线程即可超越GPU上的现有方法。

    

    在线故事发现是指在新闻文章到达时将它们分组为故事。我们提出了vmfstream，这是一种在两个时间尺度上运行的在线记忆：一是在与测试数据不相交年份的事件上对其句子编码器进行一次性离线适配，二是对von Mises-Fisher节点进行无梯度更新，这些节点随每篇到达的文章积累并遗忘充分统计量。只需在开发流上选定一个配置，并对每个测试集运行一次，它在News14、WCEP18和WCEP19上分别达到B-cubed F1 0.899、0.861和0.877，在所有指标和测试集上均超过SCStory和HRSTORY，尽管它使用了SCStory未使用的事件标签。它在数据流上不进行任何训练：在单个CPU线程上，其运行速度是在GPU上运行的SCStory的三倍，状态大小仅为1.3 MB，而后者为260至480 MB。为消除对标注开发数据的需求，它也可以每日根据聚类轮廓系数来选择粒度，以超过百倍的成本达到相同水平。

    arXiv:2612.02360v1 Announce Type: cross  Abstract: Online story discovery groups news articles into stories as they arrive. We present vmfstream, an online memory operating at two time scales: a one-time offline adaptation of its sentence encoder on the events of a disjoint year, and gradient-free updates of von Mises-Fisher nodes that accumulate and forget sufficient statistics with every incoming article. With one configuration chosen on a development stream and one run per test set, it reaches B-cubed F1 0.899, 0.861 and 0.877 on News14, WCEP18 and WCEP19, above SCStory and HRSTORY on every metric and test set, though with event labels SCStory does not use. It trains nothing on the stream: on one CPU thread it runs three times faster than SCStory on a GPU, with 1.3 MB of state against 260 to 480 MB. To remove the need for labelled development data, it can instead choose its granularity daily from the silhouette of its clusters, reaching the same level at over a hundred times the cos
    
[^12]: 研究大语言模型中的软性回避拒答：干扰项将模型推向一个可操纵的方向

    Investigating Soft Evasive Refusal in LLMs: Distractors Push Models Toward a Steerable Direction

    [https://arxiv.org/abs/2612.02348](https://arxiv.org/abs/2612.02348)

    该研究首次揭示了大语言模型在多跳问答中的“软性回避拒答”行为可从模型回答前的内部状态中提前预测，且沿激活空间中对应的SER方向进行引导可显著放大这一回避行为，并在多个模型和问题上得到验证。

    

    即使所有支持性段落都已出现在上下文中，语言模型有时仍无法回答多跳问题，它们会声称缺少信息、列出从未执行的步骤，或保持含糊其辞。我们将这种行为称为软性回避拒答（soft evasive refusal, SER）。准确率指标和拒答短语检测都无法捕捉SER，这使得SER在模型内部如何产生以及由什么触发仍属未知。我们在MUSIQUE数据集上通过Llama-3.1-8B-Instruct回答问题之前的内部状态来研究SER。由一个评判器将自然回复标记为SER或勤勉回答，两组内部状态之间的差异定义了SER方向。我们发现SER在模型生成文本之前就已可见：该方向能够预测新问题上的SER，且沿该方向进行引导所引发的SER增加远超相同幅度的随机方向。这一读出方法在另外180个问题上以及Gemma-2-9B和Llama-3.2-3B模型中均得到复现，并且即使提示词禁止模型声称信息缺失，它仍能预测错误答案。

    arXiv:2612.02348v1 Announce Type: new  Abstract: Even when every supporting passage is in context, language models sometimes leave multi-hop questions unanswered, claiming information is missing, listing steps they never carry out, or staying vague.We call this behavior soft evasive refusal (SER).Accuracy and refusal-phrase detection miss SER, which leaves open how it arises inside the model and what triggers it. We investigate SER in Llama-3.1-8B-Instruct on MUSIQUE through its internal state before it answers. A judge labels natural responses as SER or diligent, and the difference between the two groups' internal states defines the SER direction. We find that SER is visible before the model writes, as this direction predicts SER on new questions and steering along it raises SER far more than a random direction of the same size. The readout replicates on 180 further questions and in Gemma-2-9B and Llama-3.2-3B, and it still predicts wrong answers when the prompt forbids claims of miss
    
[^13]: Lumine 2：一个能够通关完整3A游戏的开放通用智能体

    Lumine 2: An Open Generalist Agent for Completing Full-Length AAA Games

    [https://arxiv.org/abs/2612.02332](https://arxiv.org/abs/2612.02332)

    Lumine 2是首个能实时通关现代3A游戏完整主线的开放通用智能体，通过SASH双时间尺度记忆推理机制在单张消费级RTX 5090 GPU上实时运行，23.7小时通关《赛博朋克2077》、约23小时通关《漫威蜘蛛侠2》，并在已见与未见的世界间实现泛化。

    

    我们介绍了Lumine 2，这是一个开放的通用智能体，能够实时通关完整长度的现代3A游戏，并在已见和未见的世界中进行泛化。Lumine 2直接从原始像素操作到键盘和鼠标动作，将24秒的近期历史与数分钟的情节历史相结合。配合定制的服务引擎，我们的滑动-锯齿混合推理机制在任意长的会话中维持这种双时间尺度记忆，同时在单张消费级RTX 5090 GPU上与游戏共享运行并保持实时性能。Lumine 2在134款游戏超过10,000小时的游戏玩法数据上训练，据我们所知，它是首个完成现代3A游戏完整主线剧情的智能体，用23.7小时通关《赛博朋克2077》，用约23小时通关《漫威蜘蛛侠2》。从全新账号开始，它用14.3小时完成了《原神》的蒙德剧情。值得注意的是，它还完成了《赛博朋克…》（摘要在此处截断）

    arXiv:2612.02332v1 Announce Type: new  Abstract: We introduce Lumine 2, an open generalist agent that completes full-length modern AAA games in real time and generalizes across seen and unseen worlds. Operating directly from raw pixels to keyboard and mouse actions, Lumine 2 pairs a 24-second recent history with a multi-minute episodic history. Together with a custom serving engine, our Sliding-And-Sawtooth Hybrid (SASH) inference maintains this two-timescale memory over arbitrarily long sessions while running in real time on a single consumer-grade RTX 5090 GPU shared with the game. Trained on over 10,000 hours of gameplay across 134 games, Lumine 2 is, to our knowledge, the first agent to complete the entire main storylines of modern AAA games, finishing Cyberpunk 2077 in 23.7 hours and Marvel's Spider-Man 2 in about 23 hours. Starting from a fresh account, it completes the Mondstadt storyline of Genshin Impact in 14.3 hours. Notably, it also completes the main storyline of the Cyber
    
[^14]: AETHON：针对大语言模型提示注入的确定性推理前防御

    AETHON: Deterministic Pre-Inference Defense for LLM Prompt Injection

    [https://arxiv.org/abs/2612.02318](https://arxiv.org/abs/2612.02318)

    本文提出AETHON——一种将基于规则的检测与校准TF-IDF/逻辑回归分类器相结合的确定性推理前中间件，用于防御LLM提示注入攻击，虽在验证数据上达到0.9515的AUROC，但在分布偏移下性能显著退化，凸显了此类防御方法跨分布泛化能力的局限性。

    

    推理前防御为缓解大语言模型（LLM）应用中的提示注入攻击提供了一种轻量级且与模型无关的方法。然而，其实际可靠性不仅取决于对对抗性输入的检测，还取决于在异构数据分布下能否保留合法请求。本文通过AETHON研究了这一挑战，AETHON是一种确定性推理前中间件，它将基于规则的检测与经过校准的TF-IDF/逻辑回归分类器相结合。我们扩展了对先前报告的实验评估的分析，该评估包含546个训练提示、116个校准提示以及跨四个基准的7,064个外部观测数据，且未引入新的模型推理或实验运行。尽管该检测器在验证数据上实现了0.9515的AUROC，但在分布偏移下表现出显著的性能退化，外部宏平均AUROC仅为0.5500。在选定的……（摘要原文在此处被截断）

    arXiv:2612.02318v1 Announce Type: cross  Abstract: Pre-inference defenses provide a lightweight and model-agnostic approach to mitigating prompt injection attacks in Large Language Model (LLM) applications. However, their practical reliability depends not only on detecting adversarial inputs, but also on preserving legitimate requests across heterogeneous data distributions. This paper investigates this challenge through AETHON, a deterministic pre-inference middleware combining rule-based detection with a calibrated TF-IDF/logistic-regression classifier. We extend the analysis of a previously reported experimental evaluation comprising 546 training prompts, 116 calibration prompts, and 7,064 external observations across four benchmarks, without introducing new model inference or experimental runs. Despite achieving an AUROC of 0.9515 on validation data, the detector exhibited substantial degradation under distribution shift, reaching an external macro AUROC of 0.5500. At the selected 
    
[^15]: 反馈何时有帮助？评估编码智能体迭代改进中的反馈

    When Does Feedback Help? Evaluating Feedback for Iterative Refinement in Coding Agents

    [https://arxiv.org/abs/2612.02313](https://arxiv.org/abs/2612.02313)

    该研究通过受控编程测试平台系统比较六种常见反馈类型，发现反馈有效性强烈依赖于问题难度——简单问题上几乎所有反馈都有效，而中等难度问题则更依赖基于标准答案的反馈。

    

    人工智能的最新进展越来越依赖于在测试时利用环境反馈迭代改进自身响应的智能体。然而，目前仍不清楚哪种类型的反馈最能有效地帮助智能体做出超越其现有能力的发现。我们使用一个涵盖不同难度级别的编程问题受控测试平台来研究这一问题。我们比较了实践中最常用的六种反馈形式：详细的执行报告、汇总的性能评分、自我反思、外部大语言模型（LLM）代码审查、在LLM生成测试上的失败情况，以及由人类专家编写的标准答案提示。利用这一框架，我们表明反馈的有效性在很大程度上取决于问题的难度：在简单问题上，当智能体初次尝试未能解决时，几乎所有反馈类型都能使其达到完全准确；在中等难度问题上，来自标准答案的反馈能带来……

    arXiv:2612.02313v1 Announce Type: new  Abstract: Recent advances in AI increasingly rely on agents that iteratively refine their responses at test time using feedback from an environment. Yet it remains unclear what type of feedback most effectively enables an agent to make discoveries beyond its existing capabilities. We investigate this question using a controlled testbed of coding problems spanning different difficulty levels. We compare six forms of feedback most commonly used in practice: detailed execution reports, aggregate performance scores, self-reflection, external LLM code review, failures on LLM-generated tests, and ground-truth hints written by human experts. Using this framework, we show that feedback effectiveness depends strongly on problem difficulty: On easy problems, nearly all feedback types enable the agent to reach full accuracy when the agent was unable to solve them in the initial attempt. On medium problems, feedback derived from ground-truth solutions yields 
    
[^16]: 符号类别熵：一种面向顺序敏感叙事语义的新熵度量

    Symbolic Category Entropy: A New Entropy Metric for Order-Sensitive Narrative Semantics

    [https://arxiv.org/abs/2612.02310](https://arxiv.org/abs/2612.02310)

    该论文提出符号类别熵（SE）这一信息论度量，通过衡量由词或短语索引的语义母题集中度来敏感检测文本顺序打乱造成的语义破坏，在《创世记》与《魔戒》两个数据集上是唯一同时在词序和句序打乱测试中达到强检测水平（d ≥ 1.5）的方法，优于七种主流 NLP 方法。

    

    许多现有的、被冠以“语义”之名的自然语言处理（NLP）方法在文本被打乱后无法检测到意义的破坏，暴露出计算语义学中的判别效度缺口。我们提出符号类别熵（SE 或 SΣ），一种从信息论角度度量母题集中度的指标。母题被定义为由特定标记（词或短语）索引的语义类别。符号类别熵追踪了语义学中一个重要的理论构念：由 Lubomir Dolezel 理论化的叙事语义母题结构。我们在两个数据集——《创世记》1-3 章（钦定版圣经）和托尔金的《魔戒同盟》上，对七种广泛使用的 NLP 方法以及 SE 应用了打乱测试。在句子打乱任务中，没有任何对比方法达到强检测水平（d ≥ 1.5）；SE 是唯一达到该水平的方法（d = 1.70，《魔戒》数据集），也是唯一同时在词打乱和句子打乱两种任务中均达到强检测水平的方法。

    arXiv:2612.02310v1 Announce Type: new  Abstract: Many existing Natural Language Processing (NLP) methods described as semantic fail to detect the destruction of meaning when text is shuffled, exposing a discriminant validity gap in computational semantics. We introduce Symbolic Category Entropy (SE or S$\Sigma$, a metric that information-theoretically measures motif concentration. Motifs are defined as semantic categories indexed by certain tokens (words or phrases). Symbolic Category Entropy tracks an important theoretical construct for semantics: the narrative semantic motif structures theorized by Lubomir Dolezel. A Shuffle Test is applied to seven widely-used NLP methods and to SE on two datasets, Genesis 1-3 (KJV) and Tolkien's The Fellowship of the Ring. No comparison method achieves Strong detection (d >= 1.5) on sentence-shuffle; SE is the only method to do so (d = 1.70, LOTR), and the only method achieving Strong on both word-shuffle and sentence-shuffle simultaneously. Symbol
    
[^17]: 基于共享数值基与自适应残差的Gated DeltaNet状态压缩

    Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual

    [https://arxiv.org/abs/2612.02307](https://arxiv.org/abs/2612.02307)

    本文提出用跨层共享的数值基配合生成时自适应的低秩残差来压缩Gated DeltaNet的循环状态，节省11.4%的存储，并通过INT8量化实现9.17倍压缩，同时长上下文性能几乎无损。

    

    Gated DeltaNet会为每个活跃请求维护一个循环状态矩阵。在模型权重固定的情况下，我们校准一个跨层、跨请求共享的数值基，并将其与一个在生成过程中自适应更新的低秩残差相结合。每次写入最多引入一个新的方向。模型先从更新后的因子中读取，再通过谱截断或单平面旋转来缩减残差。在Qwen3.5-2B上，在批大小为8时，共享方案相比批大小为1时FP32存储对齐的全自适应分解，节省了11.4%的持久循环存储。全自适应对照组在RULER上得分略高，在LongBench上表现相近。将系数打包为INT8可实现相对批大小为8时稠密FP32状态（含基与缩放因子）9.17倍的压缩。在4K提示词预算下，Spectral与Plane在RULER上分别仅比稠密基线低0.09分和0.26分，且两者在L……（原文此处截断）

    arXiv:2612.02307v1 Announce Type: cross  Abstract: Gated DeltaNet maintains a recurrent state matrix for every active request. With the model weights fixed, we calibrate a value basis shared across layers and requests and pair it with a low-rank residual that adapts during generation. Each write introduces at most one new direction. The model reads from the updated factors before reducing the residual by spectral truncation (Spectral) or a single plane rotation (Plane). On Qwen3.5-2B, sharing uses 11.4% less persistent recurrent storage at batch eight than a fully adaptive factorization matched for FP32 storage at batch one. The fully adaptive control scores slightly higher on RULER and similarly on LongBench. Packing the coefficients in INT8 gives $9.17\times$ compression relative to dense FP32 states at batch eight, including bases and scales. With 4K prompt budgets, Spectral and Plane score 0.09 and 0.26 points below dense on RULER, respectively, and both are within 0.11 points on L
    
[^18]: FairSummEval：抽象式多文档摘要公平性的统一评估器

    FairSummEval: Unified Evaluator for Fairness in Abstractive Multi-document Summarization

    [https://arxiv.org/abs/2612.02306](https://arxiv.org/abs/2612.02306)

    该论文定义了多文档摘要应从源文档传承的四大公平性维度，提出了不依赖输入群体分布或比例的统一评估指标 FairSummEval，并引入受控集合框架验证其有效性。

    

    近年来，大型语言模型日益流行，并以其能够生成多种形式输出的能力而闻名。文本摘要是大型语言模型中对用户极有帮助的应用之一。鉴于训练大型语言模型需要数百万个训练参数，它们在生成文本质量良好的摘要方面取得了显著成功，但在处理由不同作者撰写的多文档集合的公平性方面却表现欠佳。我们定义了四个应从源文档传递到摘要的主要公平性维度，以便在多样性方面保持源文档的完整性，并提出了一个统一指标 FairSummEval，用于评估摘要的公平性，而无需依赖输入群体的分布或比例。由于人类的公平性感知被公认为具有主观性，为测试所提指标的有效性，我们引入了一个受控集合框架来验证该指标。

    arXiv:2612.02306v1 Announce Type: new  Abstract: Large Language Models (LLMs) have grown in popularity in recent years and are known for their ability to generate output in various forms. Text summarization is one of the uses of LLMs that have been highly beneficial to users. Given the millions of training parameters that go into training LLMs, they have achieved remarkable success in generating summaries of good textual quality, but not so much in fairness of multi-document sets written by diverse authors. We define four major fairness dimensions that should be passed down from source document to summary, to preserve the integrity in terms of diversity of the source document, and propose a unified metric FairSummEval for evaluating fairness in summarization without relying on input group distribution or proportion. To test the effectiveness of our proposed metric, we introduce a controlled set framework for metric validation since human perception of fairness is known to be subjective
    
[^19]: SkillVec：通过权重空间编辑提取可组合技能

    SkillVec: Extracting Composable Skills via Weight-Space Editing

    [https://arxiv.org/abs/2612.02295](https://arxiv.org/abs/2612.02295)

    SkillVec利用LoRA权重更新的非对称结构，从独立训练的LoRA适配器中提取可组合的技能向量，这些向量无需额外训练即可通过简单相加实现技能组合。

    

    通用大语言模型（LLM）智能体越来越被期望执行需要组合多种专业能力的复杂任务，而这些能力可能是独立学习的。虽然LoRA等参数高效适配方法提供了一种将单个技能内化为轻量级参数更新的实用途径，但这些适配器不一定可以组合——直接组合它们常常会产生负面干扰。我们提出了SkillVec，这是一种从独立训练的LoRA适配器中提取天然支持组合的技能表示的方法。我们的方法利用LoRA权重更新的非对称结构来消除对常见输入方向的敏感性，并且在有多次训练运行结果可用时，保留在这些运行中被一致学习到的输出方向。每个技能向量都是独立提取的，可以通过简单相加与其他技能向量组合，无需进一步训练。

    arXiv:2612.02295v1 Announce Type: new  Abstract: General-purpose LLM agents are increasingly expected to perform complex tasks that necessitate combining multiple specialized capabilities, which may be learned independently. While parameter-efficient adaptation methods such as LoRA offer a practical way to internalize individual skills as lightweight parameter updates, these adapters are not necessarily composable---directly combining them often suffers from negative interference. We introduce SkillVec, a method for extracting skill representations from independently trained LoRA adapters that naturally support composition. Our approach exploits the asymmetric structure of LoRA weight updates to remove sensitivity to common input directions and, when multiple training runs are available, preserve output directions that are consistently learned across these runs. Each skill vector is extracted independently and can be combined with others through simple addition without further training
    
[^20]: 基于语言使用的认知生物特征识别：一项可行性研究

    Cognitive-Biometric Recognition from Language Usage: A Feasibility Study

    [https://arxiv.org/abs/2612.02279](https://arxiv.org/abs/2612.02279)

    该论文提出了一种非侵入式的认知生物特征识别新模态，证明了通过从博客中提取的写作风格、语义主题和句法特征，可以成功学习个人的“认知指纹”，从而实现基于书面语言的身份认证与识别。

    

    我们提出了一种基于个人书面语言使用的新型认知生物特征识别模态。这是一项利用互联网规模的博客数据（涵盖数万名作者）为个人创建认知指纹的可行性研究。现有的认知生物特征模态需要从放置在人体上的侵入式传感器中学习，而我们的模态基于个人通过书面语言表达思想时所呈现的特征模式。本文对认知认证（1:1的真伪对比）和身份识别（1:n搜索）问题进行了形式化描述，并详细介绍了学习分类器的算法，以区分真伪类别（用于认证）和多个类别（用于身份识别）。我们的结论是，通过从博客中提取的风格特征（写作风格）、语义特征（主题）和句法特征（语法），可以成功学习到个人的认知指纹。

    arXiv:2612.02279v1 Announce Type: new  Abstract: We propose a novel cognitive biometrics modality based on written language-usage of an individual. This is a feasibility study using Internet-scale blogs, with tens of thousands of authors to create a cognitive fingerprint for an individual. Existing cognitive biometric modalities involve learning from obtrusive sensors placed on human body. Our modality is based on the characteristic pattern of how individuals express their thoughts through written language. The problems of cognitive authentication (1:1 comparison of genuine versus impostor) and identification (1:n search) are formulated. We detail the algorithms to learn a classifier to distinguish between genuine and impostor classes (for authentication) and multiple classes (for identification). We conclude that a cognitive fingerprint can be successfully learnt, using stylistic (writing style), semantic (themes), and syntactic (grammatical) features extracted from blogs. Our methodo
    
[^21]: 理解标签空间设计对命名实体识别的影响

    Understanding the Impact of Label Space Design in Named Entity Recognition

    [https://arxiv.org/abs/2612.02263](https://arxiv.org/abs/2612.02263)

    该论文发现将命名实体识别的边界与类型预测分解到分离的标签空间（如两阶段流水线或多任务模型）相比传统联合标注可将宏观F1提升约六个百分点，并提出跨度验证方法进一步提升性能。

    

    标准神经命名实体识别（NER）模型在单一标签空间中联合预测实体边界和类型。我们的主要研究在11个葡萄牙语语料库上将这种方法与两阶段流水线方法和单编码器多任务模型进行比较。在11个英语语料库上的补充评估检验了主要发现是否在葡萄牙语之外同样成立。两种分解式模型相比联合标注方法都将宏观F1提升了约六个百分点，且在每个语料集合中的提升均具有统计显著性。流水线方法更大的提升与低频实体类型相关，而多任务实验结果表明使用单一编码器也能获得同样的改进。分离各个阶段还有助于解释错误产生的位置，并启发了跨度验证方法，该方法在两个语料集合中都提高了平均F1。英语的错误分析揭示了一种权衡：验证减少了虚假跨度，但会遗漏更多实体。这些发现展示了标签空间设计如何影响各实体类型的性能。

    arXiv:2612.02263v1 Announce Type: new  Abstract: Standard neural NER models jointly predict entity boundaries and types in a single label space. Our main study compares this approach with a two-stage pipeline and a single-encoder multi-task model on 11 Portuguese corpora. A complementary evaluation on 11 English corpora examines whether the main findings also hold beyond Portuguese. Both factored models improve macro-F1 by about six points over joint tagging, with statistically significant gains in each collection. Larger Pipeline gains are associated with less frequent entity types, and the multi-task results show that the improvement is also obtained with a single encoder. Separating the stages also helps explain where errors arise and motivates span verification, which improves mean F1 in both collections. English error analyses reveal a trade-off: verification reduces spurious spans but misses more entities. These findings show how label-space design affects performance across enti
    
[^22]: 审计无法察觉的伤害：奖励模型偏差如何波及用户

    The Harm Audits Can't See: How Reward-Model Bias Reaches Users

    [https://arxiv.org/abs/2612.02240](https://arxiv.org/abs/2612.02240)

    该论文提出PickGap审计协议——通过衡量奖励模型为不同群体实际挑选的回答差异（而非分数差异）来检测偏见，并配套提出无标签排序蒸馏方法SameSay加以缓解，在非裔美国人白话英语（AAVE）案例中验证了奖励模型偏差如何真正影响用户获得的答案。

    

    arXiv:2612.02240v1 公告类型：新 摘要：奖励模型决定了语言模型用户最终获得哪些回答，无论是在部署阶段还是在后训练过程中。现有的奖励模型公平性审计通常比较不同群体之间的分数水平，或是在固定的、合成改写的偏好对上测试准确率，但它们并未检验群体差异是否会真正改变每个群体实际获得的回答。我们提出了PickGap，一种新的审计协议，它将公平性审计的焦点从奖励模型所分配的分数转移到它为每个群体实际挑选的回答上。PickGap通过比较策略模型自身针对每个群体版本问题所生成回答的best-of-N准确率，并仅交换奖励模型所读取的版本来定位差距，从而将该差距归因于奖励模型。我们进一步提出了SameSay，一种无标签的排序蒸馏方法，只需几百个偏好对，即可训练奖励模型使其对某个群体版本问题回答的排序方式与另一个群体保持一致。在对非裔美国人白话英语（AAVE）的案例研究中，涵盖三个任务和五个奖励模型……

    arXiv:2612.02240v1 Announce Type: new  Abstract: Reward models decide which answers language-model users receive, at deployment and through post-training. While fairness audits of reward models compare score levels across groups or accuracy on fixed, synthetically rewritten preference pairs, they do not test whether group differences change the answers each group receives. We propose PickGap, an audit protocol that moves fairness auditing from the scores a reward model assigns to the answers it picks for each group. PickGap compares best-of-N accuracy on the policy's own responses to each group's version of a question, swapping only the version the reward model reads to attribute the gap to it. We further propose SameSay, a label-free ranking distillation that trains the reward model, on a few hundred pairs, to rank responses to one group's version of a question as it ranks them for the other. In a case study of African American Vernacular English (AAVE) on three tasks and five reward 
    
[^23]: 基于训练的潜在状态动力学的鲁棒LLM用户模拟

    Robust LLM-based User Simulation With Trained Latent-State Dynamics

    [https://arxiv.org/abs/2612.02238](https://arxiv.org/abs/2612.02238)

    该论文提出RUSTLeD概率框架及SNIS-EM算法，将在潜在状态标签上微调形式化为后验正则化的边际似然最大化，解决了LLM用户模拟器中潜在状态建模的不可解与不可辨识难题，从而提升模拟器面对新智能体时的策略外鲁棒性。

    

    用于训练和评估基于LLM的对话智能体的用户模拟器必须在策略外表现良好（即面对新颖智能体时）。近期研究认为，显式建模用户潜在状态可以提高模拟器的保真度和策略外鲁棒性，但在基于LLM的用户模拟中将该状态作为潜在变量来处理，面临着诸如计算不可解性以及在观测数据下不可辨识性等挑战。因此，潜在状态模拟通常只能采用启发式方法来处理。我们开发了RUSTLeD，这是一个用于潜在状态学习的有原则的概率框架，它将在潜在状态标签上进行微调形式化为对观测对话数据边际似然的后验正则化最大化，并在教师蒸馏与自编码之间实现平滑插值。我们的自归一化重要性采样EM算法（SNIS-EM）解决了当前启发式方法所面临的问题。除了提供……

    arXiv:2612.02238v1 Announce Type: cross  Abstract: User simulators for training and evaluating LLM-based conversational agents must perform well off-policy (i.e., when facing novel agents). Recent work has argued that explicitly modeling user latent state can improve simulator fidelity and off-policy robustness, but treating that state as a latent variable in LLM-based user simulation faces challenges such as intractability and unidentifiability given observational data. Consequently, latent-state simulation has generally been approached heuristically. We develop RUSTLeD, a principled probabilistic framework for latent-state learning that formalizes fine-tuning on latent-state labels as posterior-regularized maximization of the marginal likelihood of observed conversational data, smoothly interpolating between teacher distillation and autoencoding. Our self-normalized importance sampling EM algorithm (SNIS-EM) addresses the problems facing current heuristic approaches. Beyond offering 
    
[^24]: Duet-PRM：在过程奖励模型中分解计划可靠性与步骤正确性

    Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models

    [https://arxiv.org/abs/2612.02167](https://arxiv.org/abs/2612.02167)

    提出Duet-PRM，一种将计划可靠性与步骤正确性分解为两个独立奖励信号的生成式过程奖励模型，通过基于多次独立执行的全自动流水线构建监督信号，两者组合在数学推理的Best-of-N选择上持续优于任一单一信号。

    

    过程奖励模型（PRM）为多步推理提供了细粒度的监督，但大多数现有方法将不同来源的推理失败坍缩为单一的步骤级奖励。我们将这一问题称为“计划-步骤混淆”（plan-step conflation）：一个错误的推理轨迹可能源于不可靠的计划，也可能源于对一个本来合理的计划的错误执行。为解决这一问题，我们提出了Duet-PRM，这是一种生成式PRM，能够分别预测计划层面的可靠性和步骤层面的正确性。我们通过一个基于多次独立执行的完全自动化流水线构建所需的分解监督信号，无需人工标注或辅助大语言模型。在四个数学推理基准上，这两种奖励信号提供了互补的信息，它们的组合在推理链判别和Best-of-N选择上持续优于任一单独组件。Duet-PRM在平均Best-of-8准确率上达到了最高水平。

    arXiv:2612.02167v1 Announce Type: new  Abstract: Process reward models (PRMs) provide fine-grained supervision for multi-step reasoning, but most existing approaches collapse different sources of reasoning failure into a single step-level reward. We identify this issue as plan-step conflation: an incorrect trajectory may arise either from an unreliable plan or from incorrect execution of an otherwise reasonable plan. To address this, we propose Duet-PRM, a generative PRM that separately predicts plan-level reliability and step-level correctness. We construct the required factorized supervision through a fully automated pipeline based on multiple independent executions, without human annotation or auxiliary LLMs. Across four mathematical reasoning benchmarks, the two reward signals provide complementary information, and their combination consistently improves chain discrimination and Best-of-N selection over either component alone. Duet-PRM achieves the highest average Best-of-8 accurac
    
[^25]: 语法特征的语义作为学生在经济学批判性在线推理任务中表现的指标

    The semantics of grammatical features as an indicator of students' performance in Critical Online Reasoning tasks in economics

    [https://arxiv.org/abs/2612.02158](https://arxiv.org/abs/2612.02158)

    本研究创新性地聚焦模态、非现实/语气、传信性等语义语法特征以及连词的使用，将其作为衡量学生在经济学批判性在线推理任务中表现的指标。

    

    语言特征在文本理解和多文本理解模型中发挥着重要作用。本研究以一种新颖的视角考察语言特征，特别关注某些语义语法特征，这些特征的功能与学生在线推理场景所需的技能直接相关。学生需要评估在线信息的真实性和可信度，并综合或调和来自不同来源的信息。模态（命题的真实状态或必要性）、非现实/语气（其现实状态或假设性）和传信性（表明其直接或间接来源）等语义领域的特征可以促进信息评估。而综合或调和信息则可以与连词（如 if、because）的使用相关联，这些连词用于建立单个分句之间的语义关系并对其加以权衡……

    arXiv:2612.02158v1 Announce Type: new  Abstract: Linguistic features play a significant role in models of text comprehension and multiple text comprehension. This study takes a novel perspective on linguistic features by specifically focusing on selected semantic grammatical features whose functions are directly related to the skills required in scenarios of online reasoning by students. Students need to evaluate the truth and credibility of online information and synthesize or reconcile information obtained from different sources. Evaluating information can be facilitated by the use of features from the semantic domains of modality (the truth status or necessity of a proposition), irrealis/mood (its reality status or hypotheticality) and evidentiality (indicating its direct or indirect source). Synthesizing or reconciling information can be associated with the use of conjunctions (e.g. if, because) for establishing semantic relations between individual clauses and weighing them agains
    
[^26]: 是模型无法理解图像，还是基准测试无法理解模型？探究多模态命名实体识别（MNER）中图像的效用与理解

    Do Models Fail to Understand Images, or Do Benchmarks Fail to Understand Models? Probing Image Utility and Understanding in MNER

    [https://arxiv.org/abs/2612.02145](https://arxiv.org/abs/2612.02145)

    该研究通过对六个多模态大语言模型在三个MNER基准上的系统实验发现，图像在这些文本密集的Twitter数据集中几乎不起作用，“多模态模型缺乏视觉理解”的结论部分源于任务设计的人为缺陷，而非模型能力不足。

    

    多模态命名实体识别（MNER）的研究大多集中于解决图文不匹配问题的方法，通常报告纯文本基线不具竞争力，且多模态模型缺乏视觉理解能力。我们认为这一结论在一定程度上是任务设计造成的人为假象。我们使用六个多模态大语言模型（MLLM）重新审视了视觉模态的作用，在三个数据集上比较了纯文本、纯图像和图像+文本输入。结果表明，在这些文本密集的Twitter数据集中，图像几乎不影响性能。在三个流行的多模态基准测试（Twitter15、Twitter17和MNER-MI）上，我们发现文本样本通常足以识别实体，只有一小部分样本包含对消歧必要的图像。用随机图像替换原图像基本不会改变模型性能，而图文微调也仅带来边际改进。

    arXiv:2612.02145v1 Announce Type: new  Abstract: Research on multimodal named entity recognition (MNER) has largely focused on methods for resolving image-text mismatch, often reporting that text-only baselines are not competitive and that multimodal models lack visual understanding. We argue that this conclusion is partly an artifact of task design. We revisit the role of the visual modality using six multimodal large language models (MLLMs), comparing text-only, image-only, and image+text inputs on three datasets. Our results show that images barely affect performance in these textually dense Twitter datasets. Across three popular multimodal benchmarks, namely Twitter15, Twitter17, and MNER-MI, we find that textual examples are usually sufficient to identify entities, and only a small fraction of examples contain images necessary for disambiguation. Replacing an image with a random one leaves model performance essentially unchanged, and image-text fine-tuning improves only marginally
    
[^27]: 小型马来西亚语音转文本模型

    Tiny Malaysian Speech-to-Text

    [https://arxiv.org/abs/2612.02114](https://arxiv.org/abs/2612.02114)

    该论文训练了可在单CPU核心上运行的小型马来西亚多语言语音识别模型（36-40M参数、50MB以内），利用API调用的微调Whisper large-v3作为教师自动标注4071小时语音数据，在公开马来西亚基准上实现10.2%的词错误率，远优于同尺寸Whisper系列的27.0%。

    

    马来西亚语音混合了马来语、英语、华语和泰米尔语，而现有的识别器通常体积庞大且需要GPU。我们训练了一个可在单个CPU核心上运行的小型识别器，其采用带有CTC输出头和transducer输出头的Zipformer编码器。发布的两个模型分别有36.1M和40.4M参数，使用8位权重时体积在50 MB以下。训练集包含4071小时的语音数据：一个经过微调的Whisper large-v3（仅通过其API使用）转录了其中80%的数据，且我们仅保留其置信度较高的转录结果。所有转录文本均被规范化为统一的书写形式，45%的训练片段经过了模拟电话线路处理。在一个公开的马来西亚语基准测试中，首个发布版本使用transducer的词错误率为10.2%，使用CTC为14.2%；相比之下，50 MB以下最好的Whisper系列模型词错误率为27.0%，教师模型为10.7%。消融实验表明，教师模型对播客和视频内容的转录支撑了基准测试成绩，而人工标注则支撑了华语识别的表现。

    arXiv:2612.02114v1 Announce Type: new  Abstract: Malaysian speech mixes Malay, English, Mandarin and Tamil. Recognisers that handle it are large and need a GPU. We train a small recogniser that runs on one CPU core. It is a Zipformer encoder with a CTC head and a transducer head. The two released models have 36.1M and 40.4M parameters and are under 50 MB with 8-bit weights. The training set has 4,071 hours of speech. A fine-tuned Whisper large-v3, used only through its API, transcribed 80% of it, and we keep its transcript only where it was confident. Every transcript is normalized to one written form, and 45% of training clips pass through a simulated telephone line. On a public Malaysian benchmark the first release has a word error rate of 10.2% with the transducer and 14.2% with CTC. The best Whisper-family model under 50 MB has 27.0%, and the teacher has 10.7%. In an ablation, the teacher's transcripts of podcasts and video carry the benchmark, and the human labels carry Mandarin, 
    
[^28]: CHAIR2：通过设计的问题学习信任模型的哪些答案

    CHAIR2: Learning Which of a Model's Answers to Trust from Designed Questions

    [https://arxiv.org/abs/2612.02088](https://arxiv.org/abs/2612.02088)

    CHAIR2通过在模型多层隐藏状态上训练分类器，并利用答案可由程序自动计算的设计问题自动生成标签，实现了无需人工标注即可评估并选择模型自身采样解答中最可信答案的方法。

    

    我们之前的方法CHAIR是在基准测试提供的候选答案中进行选择：它读取冻结语言模型每一层中每个候选答案的得分，并在该基准测试的少量标注问题上拟合一个小型分类器。CHAIR2将这一思想推广到在新任务上进行推理的小模型上，此时候选答案是模型自身采样得到的解答，并且不存在任何标签。这需要做出两方面的改变。第一，CHAIR的读出方式已不再适用：在模型推理的过程中，读出信号会逐渐偏向模型即将给出的那个答案，无论其对错与否。因此，CHAIR2在多个层的隐藏状态上拟合分类器，用于评估一个已完成的解答有多大可能是正确的。第二，标签来源于设计好的问题，其答案可以由程序计算得出：冻结模型回答其中的1,200个问题，每个解答都会被自动评分。在新任务上，这些分数会为八个采样的解答分别赋予权重，总分最大的答案（原文在此处被截断）

    arXiv:2612.02088v1 Announce Type: new  Abstract: Our earlier method, CHAIR, chooses among the candidate answers a benchmark provides: it reads each candidate's score at every layer of a frozen language model and fits a small classifier on a few labelled questions of that benchmark. CHAIR2 carries this idea to a small model that reasons on a new task, where the candidates are the model's own sampled solutions and no labels exist. Two things have to change. First, CHAIR's readout does not suffice: while the model reasons, the readout moves towards the answer the model is about to give, right or wrong. CHAIR2 therefore fits its classifier on the hidden states of several layers to score how likely a finished solution is correct. Second, the labels come from designed questions whose answers a program computes: the frozen model answers 1,200 of them and every solution is graded automatically. On a new task the scores weight each of eight sampled solutions and the answer with the largest tota
    
[^29]: 并非所有证据都同等重要：大语言模型中的信源敏感校准

    Not All Evidence Is Equal: Source-Sensitive Calibration in Large Language Models

    [https://arxiv.org/abs/2612.02065](https://arxiv.org/abs/2612.02065)

    本文首次以人类实验为基准评估了大语言模型的信源敏感校准能力，发现在内容不变而信源可靠性变化时，人类能稳健地依据信源可信度调整行动意愿，而大语言模型的这种校准能力明显较弱。

    

    大语言模型越来越多地被应用于这样的场景：信息不仅需要根据内容进行评估，还需要根据其可靠性进行评估。本文引入了一项以人类为基准的评估，研究土耳其语和英语中的信源敏感校准。在听者侧的信息接收任务中，我们在保持命题内容不变的前提下操纵信源可靠性，并测试人类与大语言模型是否会根据信源可信度调整其行动意愿判断。土耳其语人类被试表现出稳健的信源敏感性：与低可信度信源相比，他们显著更愿意根据高可信度信源提供的信息采取行动；而一旦信源被明确标示，土耳其语的传据（证据性）形态本身并不会独立影响信息接收。大语言模型则表现出较弱的校准能力……

    arXiv:2612.02065v1 Announce Type: cross  Abstract: Large language models are increasingly used in settings where information must be evaluated not only for content, but also for reliability. This paper introduces a human-grounded evaluation of source-sensitive calibration in Turkish and English.\footnote{All data and code are available at: https://github.com/ysufsimsek/Not-All-Evidence-Is-Equal-Source-Sensitive-Calibration-in-Large-Language-Models/tree/main} Across hearer-side uptake tasks, we manipulate source reliability while holding propositional content constant, and test whether humans and LLMs adjust action-readiness judgments according to source trustworthiness. Turkish human participants show robust source sensitivity: they are substantially more willing to act on information attributed to high-trust sources than to low-trust sources, while Turkish evidential morphology itself does not independently affect uptake once the source is overtly specified. LLMs show weaker calibrati
    
[^30]: 生成式策展为LLM预训练带来更大规模且更优质的数据

    Generative Curation Yields Bigger and Better Data for Pretraining LLMs

    [https://arxiv.org/abs/2612.02061](https://arxiv.org/abs/2612.02061)

    该论文提出GC-LLM，用LLM结合自然语言规范取代传统的启发式规则与分类器式数据策展流程，从Common Crawl中生成出数量更多（是DCLM的13.5倍）、质量更高（bpb最多降低12.9%）的LLM预训练数据，并通过蒸馏为快速级联模型使其可扩展至网络规模。

    

    现代大语言模型（LLM）的预训练主要依赖于从互联网上整理策展的数据。由于网络规模极其庞大，预训练通常依赖低成本的策展手段：使用启发式规则和分类器从HTML中提取文本并过滤文档。我们提出了基于LLM的生成式策展方法（GC-LLM），用一个LLM加上一份关于“有用训练数据”的自然语言规范，来取代上述两个阶段。LLM依据该规范将原始HTML转换为训练文本，或丢弃不合适的文档。在固定的Common Crawl数据池上，GC-LLM产出的训练token数量是DCLM的13.5倍，是Nemotron-CC的1.3倍。在参数量为157M、1B和2.9B的多个模型以及两个语言模型评测套件上的实验表明，使用这些token预训练的模型相比两个基线方法，每字节比特数（bpb）最多降低12.9%。为了让该方法在网络规模下切实可行，我们将GC-LLM蒸馏为一个由FastText和一个26M参数transformer构成的快速级联……（摘要原文在此处被截断）

    arXiv:2612.02061v1 Announce Type: cross  Abstract: Modern large language models (LLMs) are pretrained largely on data curated from the internet. Because of the web's vast scale, pretraining relies on inexpensive curation: heuristic rules and classifiers to extract text from HTML and filter documents. We introduce Generative Curation with LLMs (GC-LLM), which replaces both stages with an LLM and a natural language specification of useful training data. The LLM follows the spec to transform raw HTML into training text or discard unsuitable documents. On a fixed pool of Common Crawl data, GC-LLM yields 13.5 times as many training tokens as DCLM and 1.3 times as many as Nemotron-CC. Across models with 157M, 1B, and 2.9B parameters and two LM evaluation suites, models pretrained on these tokens achieve lower bits per byte (bpb) than both baselines by up to 12.9%. To make this approach practical at web scale, we distill GC-LLM into a fast cascade comprising FastText, a 26M-param transformer,
    
[^31]: 刷新还是重新加权？大语言模型强化学习中的两类训练-推理不匹配问题

    Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning

    [https://arxiv.org/abs/2612.02058](https://arxiv.org/abs/2612.02058)

    该论文揭示了大语言模型强化学习中训练-推理不匹配的两类问题——可通过权重刷新消除的滞后和刷新后依然存在的引擎差异，并证明有界重要性权重估计器存在由概率泄漏决定的偏差下限，从而统一解释了现有修正方法各自失效的原因。

    

    大语言模型的强化学习所使用的采样来自推理引擎，该引擎以低于训练器的精度运行较旧的权重，因此每次更新都是离策略的。现有的修正方法各自修复一个问题却暴露出另一个问题：截断重要性采样在量化采样下减慢学习速度，分数中心化在训练后期使策略过度尖锐化，而针对滞后的信任区域方法需要额外的第二次前向传播。我们证明这些失败是单一偏差分解中未受控项的表现，且其背后的不匹配有两类，需要不同的工具来处理：一类是滞后，可通过权重刷新消除；另一类是引擎差异，它在每次刷新后依然存在。我们证明每个具有有界重要性权重的估计器都存在一个偏差下限，该下限由“泄漏”决定，即训练器概率质量中超过权重上限的部分，并且刷新时刻的泄漏及其后续增长可以在线区分这两类不匹配，从顶……

    arXiv:2612.02058v1 Announce Type: cross  Abstract: Reinforcement learning for large language models draws its rollouts from an inference engine that runs older weights at lower precision than the trainer, so every update is off-policy. Existing corrections each repair one failure and expose another: truncated importance sampling slows learning under quantized rollouts, score centering over-sharpens the policy late in training, and trust regions on the lag need a second forward pass. We show that these failures are the uncontrolled terms of a single bias decomposition, and that the mismatch behind them has two kinds that call for different tools: a lag, which a weight refresh removes, and an engine discrepancy, which survives every refresh. We prove that every estimator with bounded importance weights has a bias floor set by the leak, the trainer's probability mass above the weight cap, and that the leak at a refresh and its growth afterwards separate the two kinds online, from the top-
    
[^32]: 回望以遗忘：沿扩散语言模型生成轨迹的自锚定机器遗忘

    Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models

    [https://arxiv.org/abs/2612.02055](https://arxiv.org/abs/2612.02055)

    该论文揭示了用ELBO替代似然来对扩散语言模型做GA/NPO遗忘会因Jensen间隙偏差而失效，并提出沿模拟生成轨迹的单一顺序计算似然比的有序NPO（NPO-Ord），从而实现更具选择性的机器遗忘。

    

    掩码扩散大语言模型发展迅速，如今其性能已可与自回归（AR）模型相媲美。然而，针对dLLM的机器遗忘研究仍然不足。大多数现有遗忘方法是为自回归模型设计的，可能无法直接迁移。我们证明，通过用证据下界（ELBO）替换难以求解的似然来简单改造梯度上升（GA）和负偏好优化（NPO）的方法，无法实现选择性遗忘：模型常常坍缩为空输出，随后将遗忘集与保留集一起重新学习回来。对于NPO而言，这种替换还会使似然比产生偏差，偏差大小等于待遗忘模型与其参考模型之间Jensen间隙之差。我们提出有序NPO（NPO-Ord）来消除这一偏差，该方法沿着模拟生成轨迹的单一顺序计算似然比，并发现其遗忘更具选择性。基于这些发现……（摘要原文截断）

    arXiv:2612.02055v1 Announce Type: cross  Abstract: Masked diffusion large language models (dLLMs) have advanced rapidly and now perform competitively with autoregressive (AR) models. However, machine unlearning for dLLMs remains underexplored. Most existing unlearning methods are designed for AR models and may not transfer directly. We show that naively adapting gradient ascent (GA) and negative preference optimization (NPO) by replacing the intractable likelihood with its evidence lower bound (ELBO) fails to achieve selective forgetting. The model often collapses into empty outputs and then relearns the forget set together with the retain set. For NPO, this substitution also biases the likelihood ratio by the difference between the Jensen gaps of the model being unlearned and its reference. We remove this bias with Ordered NPO (NPO-Ord), which computes the ratio along a single order that mimics the generation trajectory, and find that it forgets more selectively. Building on these fin
    
[^33]: 锚定性与源依赖性：用于语音到语音翻译数据过滤的互补对齐评分

    Grounding and Source Dependence: Complementary Alignment Scoring for S2ST Data Filtering

    [https://arxiv.org/abs/2612.02017](https://arxiv.org/abs/2612.02017)

    该论文提出将成对语音对齐分解为互补的锚定分数与源依赖分数两个基于似然的准则，用于过滤大规模挖掘的S2ST并行语音数据，在CVSS-C和SpeechMatrix上相比未过滤训练分别取得1.19和2.19的ASR-BLEU提升。

    

    大规模挖掘的并行语音语料库对于端到端语音到语音翻译（S2ST）至关重要，但其中经常包含全局不匹配和局部遗漏，这些问题会降低S2ST性能，却无法被单一的句子级质量评分所捕捉。我们将成对语音的对齐分解为基于离散目标单元的两个互补的基于似然的准则。锚定分数（GS）衡量相对于仅使用目标的单元语言模型，源条件化所带来的似然增益；而源依赖分数（SDS）聚合由掩蔽局部源窗口所引起的下尾似然变化。分别适配的语音到单元模型产生连续、可解释的分数，这些分数经过标准化并组合用于数据排序。在CVSS-C和SpeechMatrix上的实验表明，与未过滤训练相比该方法有所改进，在FR-EN上获得1.19 ASR-BLEU的提升，在DE-EN上获得2.19 ASR-BLEU的提升。

    arXiv:2612.02017v1 Announce Type: new  Abstract: Large-scale mined parallel speech corpora are crucial for end-to-end speech-to-speech translation (S2ST), but frequently contain global mismatches and local omissions that degrade S2ST performance but are not captured by a single utterance-level quality score. We decompose paired-speech alignment into two complementary likelihood-based criteria over discrete target units. The grounding score (GS) measures the likelihood gain from source conditioning over a target-only unit language model, while the source dependence score (SDS) aggregates the lower-tail likelihood change caused by masking local source windows. Separately adapted speech-to-unit models produce continuous, interpretable scores that are standardized and combined for data ranking. Experiments on CVSS-C and SpeechMatrix show improvements over unfiltered training, yielding gains of 1.19 ASR-BLEU on FR-EN and 2.19 ASR-BLEU on DE-EN.
    
[^34]: 评估稀疏、稠密与混合检索增强生成在僧伽罗语问答中的表现

    Evaluating Sparse, Dense, and Hybrid Retrieval-Augmented Generation for Sinhala Question Answering

    [https://arxiv.org/abs/2612.01982](https://arxiv.org/abs/2612.01982)

    本研究系统评估了稀疏（BM25）、稠密（BGE-M3）和混合检索策略在僧伽罗语问答任务中的有效性，发现混合检索在三个数据集上均取得最佳的整体检索与生成性能。

    

    检索增强生成（RAG）可以通过为语言模型提供相关的外部上下文来改进问答效果，但其在僧伽罗语中的有效性仍未得到充分探索。本研究在三个数据集（SQAD、SiQuAD 和 SinhalaMMLU）上评估了稀疏、稠密和混合检索策略在僧伽罗语问答任务中的表现。我们比较了 BM25、基于 BGE-M3 的稠密检索以及混合检索，并在适用的情况下加入了无检索和 oracle 参照条件，同时使用三个语言模型评估下游生成效果。在 SQAD 和 SiQuAD 上，BGE-M3 显著优于 BM25，而混合检索实现了最强的整体检索性能。混合检索在所有三个数据集上也普遍取得了最佳的非 oracle 生成性能。配对自助法分析发现，126 项生成层面的比较中有 87 项具有统计显著性，混合检索优于无检索基线。

    arXiv:2612.01982v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) can improve question answering by providing language models with relevant external context, but its effectiveness for Sinhala remains underexplored. This study evaluates sparse, dense, and hybrid retrieval strategies for Sinhala question answering across three datasets: SQAD, SiQuAD, and SinhalaMMLU. We compare BM25, dense retrieval using BGE-M3, and hybrid retrieval, alongside no-retrieval and oracle conditions where applicable, and evaluate downstream generation using three language models. On SQAD and SiQuAD, BGE-M3 substantially outperformed BM25, while hybrid retrieval achieved the strongest overall retrieval performance. Hybrid retrieval also generally achieved the best non-oracle generation performance across all three datasets. Paired bootstrap analysis found that 87 of 126 generation-level comparisons were statistically significant, with hybrid retrieval outperforming the no-retrieval baselin
    
[^35]: KuaFu-Credit：面向终身用户记忆长程强化学习信用分配的奖励-惩罚解耦与回合级差分方法

    KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory

    [https://arxiv.org/abs/2612.01942](https://arxiv.org/abs/2612.01942)

    提出KuaFu-Credit框架，通过奖励-惩罚解耦与反事实回合级差分，解决了终身用户记忆长程多轮强化学习中的回合级信用分配难题。

    

    广告、推荐和商业智能体需要可复用的用户理解，然而隐式用户行为充满噪声且零散。终身用户记忆将这些行为提炼为可追溯的事实，并逐步将其聚合为结构化的记忆对象。这是一个长程、多轮的决策任务。传统的GRPO分配共享的轨迹级奖励，掩盖了各个回合的个体贡献，将继承记忆的分数带入其中，并将质量与惩罚纠缠在一起。我们提出KuaFu-Credit，一个奖励-惩罚解耦的框架，通过差分实现回合级信用分配。每个回合的优势将轨迹级基线与分别归一化的质量和惩罚差分相结合。反事实差分使用当前回合的输入重新评估前一回合的记忆对象，并将评估输入固定，以减少继承记忆和噪声带来的污染。

    arXiv:2612.01942v1 Announce Type: cross  Abstract: Advertising, recommendation, and commercial agents require reusable user understanding, yet implicit user behavior is noisy and fragmented. Lifelong user memory distills this behavior into traceable facts and incrementally aggregates them into structured memory objects. This is a long-horizon, multi-turn decision-making task. Conventional GRPO assigns a shared trajectory-level reward, obscuring individual turns' contributions, carrying over scores from inherited memory, and entangling quality with penalties. We propose KuaFu-Credit, a reward-penalty-decoupled framework for turn-level credit assignment through differencing. Each turn's advantage combines a trajectory-level baseline with separately normalized quality and penalty differences. Counterfactual differencing re-evaluates the previous turn's memory objects using the current turn's input, holding the evaluation input fixed to reduce contamination from inherited memory and noise 
    
[^36]: 语言模型不会叠加身份

    Language models don't add up identities

    [https://arxiv.org/abs/2612.01930](https://arxiv.org/abs/2612.01930)

    论文提出“身份预算”这一新指标，发现语言模型在处理宗教、种姓、地区、性别等多重交叉身份时得分接近1（几乎只按单一身份作答），而真实人类受访者约为1.7，揭示了模型无法像人类那样叠加多重身份视角的系统性局限。

    

    研究者越来越多地要求语言模型以人口统计群体成员的身份回答调查问卷，尤其是真实调查中难以充分采样的小型交叉群体。我们探究模型在同时面对两个身份时会怎么做。“身份预算”可衡量这一点：将交叉群体答案相对无标记基线的偏移距离，对其两个单一特征各自引起的偏移距离进行回归并累加系数，于是充分使用两个特征的模型得分为二，仅使用单一特征的模型得分为一。在印度的宗教、种姓、地区和性别交叉群体上，来自三个系列的六个指令微调模型的预算接近于一，而皮尤“印度宗教”调查的真实受访者约为1.7；对Gemma 2 9B而言，差距为+0.888 [+0.745, +1.038]。由于从抽样答案估计的预算会被噪声带偏，我们用具有已知预算的合成画像经过相同流程对各预算进行校准。校准还显示……

    arXiv:2612.01930v1 Announce Type: new  Abstract: Researchers increasingly ask language models to answer surveys as members of demographic groups, especially the small intersections that real surveys sample poorly. We ask what a model does with two identities at once. The identity budget measures it: regress how far an intersection's answers move from an unmarked baseline on how far each of its two features moves them alone, and add the coefficients, so that a model using both features fully scores two and one using a single feature scores one. On Indian intersections of religion, caste, region and gender, six instruction-tuned models from three families have budgets near one, while respondents to Pew's Religion in India survey have about 1.7; for Gemma 2 9B the gap is +0.888 [+0.745, +1.038]. Budgets estimated from sampled answers are biased by noise, so we calibrate each one against synthetic profiles with a known budget, passed through the same pipeline. The calibration also shows th
    
[^37]: 关闭阶段边界：阶段间交接修复减少LLM意图分析中的过度拒绝

    Closing the Stage Boundary: Inter-Stage Handoff Repair Reduces Over-Refusal in LLM Intention Analysis

    [https://arxiv.org/abs/2612.01915](https://arxiv.org/abs/2612.01915)

    提出一种无需训练的阶段间交接修复方法，通过显式阶段转换声明与逐字查询重述，将LLM两阶段意图分析中的过度拒绝降低3.60-37.83个百分点，且不增加有害协助。

    

    协作式大语言模型（LLM）工作流采用两阶段的意图分析防御——在回答之前根据非回答规则筛选安全意图——然而过度拒绝会阻碍合法任务的执行。现有的补救措施主要针对意图提取或模型对齐，却忽视了一个阶段间交接的缺陷：在首回合保持非回答边界不关闭的同时，以间接方式引用任务，会在意图固定的情况下间接诱发过度拒绝。我们提出了一种无需训练的阶段间交接修复方法，将显式的阶段转换声明与在固定意图和安全限制下对查询的逐字重新呈现相结合。在Qwen2.5-7B、Llama-3.1-8B和Q8_0 Gemma-3-12B模型上，基于FalseReject-Test、OR-Bench-Hard和安全的XSTest数据集（每个模型2,756个提示）进行测试，与原始意图分析相比，该接口在全部九个设置中将成对过度拒绝降低了3.60至37.83个百分点，同时未增加任何A到D级的有害协助……

    arXiv:2612.01915v1 Announce Type: cross  Abstract: Collaborative large language model (LLM) workflows use two-stage Intention Analysis (IA) defenses--screening safety intent under a non-answering rule before responding--yet exaggerated refusals stall legitimate tasks. Existing remedies target intent extraction or model alignment, overlooking an inter-stage handoff flaw: leaving the first-turn non-answering boundary unclosed while referencing the task indirectly induces over-refusal under fixed intentions. We propose a training-free inter-stage handoff repair pairing an explicit stage-transition declaration with verbatim query re-presentation under fixed intentions and safety restrictions. Across Qwen2.5-7B, Llama-3.1-8B, and Q8_0 Gemma-3-12B on FalseReject-Test, OR-Bench-Hard, and safe XSTest (2,756 prompts per model), our interface cuts paired over-refusal relative to original IA by 3.60-37.83 percentage points across all nine settings while adding zero A-to-D harmful assistance acros
    
[^38]: TranscribePsy-250M：面向设备端使用的帕累托最优多语言语音识别

    TranscribePsy-250M: Pareto-Optimal Multilingual Speech Recognition for On-Device Use

    [https://arxiv.org/abs/2612.01891](https://arxiv.org/abs/2612.01891)

    该论文提出了面向设备端部署的紧凑型多语言语音识别模型系列TranscribePsy-250M，通过结构化剪枝与知识蒸馏训练，在多个基准测试中以同等规模模型中最优的词错误率表现，同时提供多种量化版本以便实际落地使用。

    

    在本技术报告中，我们介绍了TranscribePsy-250M，这是一系列面向设备端使用的紧凑型多语言语音识别模型。TranscribePsy-250M-EU覆盖25种欧洲语言，采用CAFE——一种结合语言路由适配器的特征蒸馏方法。TranscribePsy-250M-EU-sub覆盖多语言LibriSpeech（MLS）的八种语言。我们还发布了每个模型的两种设备端版本：8位（Q8_0）GGUF模型，以及面向Apple神经引擎（ANE）的6位调色板化Core ML模型。所有模型均通过结构化剪枝Parakeet-TDT-0.6B-v3进行初始化，并在56.4万小时语音数据上通过知识蒸馏训练而成。TranscribePsy-250M-EU在Open ASR Leaderboard的16个英语和多语言测试集上取得了8.02的词错误率（WER），在MLS八种语言测试集上取得6.58，在24种语言的Common Voice v25测试集上取得21.56，领先于我们评估的所有同等规模模型。

    arXiv:2612.01891v1 Announce Type: cross  Abstract: In this technical report, we introduce TranscribePsy-250M, a family of compact multilingual speech recognition models for on-device use. TranscribePsy-250M-EU covers 25 European languages and uses CAFE, a feature distillation method with language-routed adapters. TranscribePsy-250M-EU-sub covers the eight languages of Multilingual LibriSpeech (MLS). We also release two on-device builds of each model: an 8-bit (Q8_0) GGUF model and a 6-bit palettized Core ML model for the Apple Neural Engine (ANE). All models are initialized by structured pruning of Parakeet-TDT-0.6B-v3 and trained by knowledge distillation on 564k hours of speech. TranscribePsy-250M-EU reaches a word error rate (WER) of 8.02 on the 16 English and multilingual test sets of the Open ASR Leaderboard, 6.58 on the MLS test sets of eight languages and 21.56 on the Common Voice v25 test sets of 24 languages, ahead of every model of similar size that we evaluate. TranscribePsy
    
[^39]: 时序-语义图：政治话语中叙事演化的拓扑建模

    The Temporal-Semantic Graph: Topological Modeling of Narrative Evolution in Political Discourse

    [https://arxiv.org/abs/2612.01877](https://arxiv.org/abs/2612.01877)

    该论文提出时序-语义图（TSG）框架，利用拓扑数据分析中的Mapper算法将政治话语建模为随时间演化的图结构，其中节点为重叠时间窗口内语义相似消息的聚类，从而实现叙事片段识别、基于语义共现的用户相似度归纳以及跨语料库的事件发现。

    

    我们提出了时序-语义图（TSG）框架，用于将政治话语建模为随时间演化的拓扑结构。给定一个带有时间戳的消息语料库，TSG利用拓扑数据分析中的Mapper算法构建一个图：图的节点是重叠时间区间内语义相似消息的聚类，边则连接在相邻时间区间之间共享消息的聚类。由此得到的图将话语组织成若干连通分量，这些分量对应于时间上连贯的叙事片段；该框架还支持基于语义空间中的共现（而非交互元数据）来归纳用户相似度图，并通过分量匹配实现跨语料库的事件发现。我们将该框架应用于第115至117届国会的美国参议员推文数据，并结合通过基于众包校准的大语言模型流水线生成的叙事政策框架标注（场景、角色、道德基础）进行增强。

    arXiv:2612.01877v1 Announce Type: new  Abstract: We introduce the Temporal-Semantic Graph (TSG) framework for modeling political discourse as a topological structure over time. Given a corpus of timestamped messages, the TSG uses the Mapper algorithm from topological data analysis to construct a graph whose nodes are clusters of semantically similar messages within overlapping time intervals and whose edges connect clusters that share messages across adjacent intervals. The resulting graph organizes discourse into connected components that correspond to temporally coherent episodes, supports the induction of a user similarity graph from co-occurrence in semantic space rather than from interaction metadata, and enables cross-corpus event discovery through component matching. We apply the framework to U.S. Senate tweets from the 115th-117th Congresses, enriched with Narrative Policy Framework annotations (setting, characters, moral foundations) produced via a crowdsourcing-grounded LLM p
    
[^40]: 面向视频大语言模型的时间反演在策略蒸馏

    Time-Reversal On-Policy Distillation for Video LLMs

    [https://arxiv.org/abs/2612.01875](https://arxiv.org/abs/2612.01875)

    该论文发现视频大语言模型虽在中间隐藏表示中编码了时间方向信息，却无法在最终预测中可靠表达，因此提出将视频倒放作为反事实监督信号进行在策略蒸馏，以增强模型对时间方向性的理解能力。

    

    视频语言模型在理解和推理视觉信息方面正变得日益重要，支持着视频问答、视频描述生成和事件识别等应用。尽管这些模型在识别视频中的物体、场景和单个动作方面的能力不断提升，但理解这些事件如何随时间展开仍然具有挑战性。特别是，它们往往难以区分一个视频与同一视频的倒放版本，这暴露了其在捕捉时间方向性方面的弱点。我们观察到，视频大语言模型在其中间隐藏表示中编码了时间方向信息，却无法在预测中可靠地表达出来。为解决这一问题，我们采用时间反演作为反事实监督的来源：通过将视频与其精确的倒放版本一并考虑，我们鼓励模型区分与之相关的预测输出。

    arXiv:2612.01875v1 Announce Type: cross  Abstract: Video language models (Video-LLMs) are becoming increasingly important for understanding and reasoning about visual information, supporting applications such as video question answering, video captioning, and event recognition. While they have become increasingly capable of recognizing objects, scenes, and individual actions in videos, understanding how these events unfold over time remains challenging. In particular, they often struggle to distinguish a video from the same video played backwards, revealing a weakness in their ability to capture temporal directionality. We observe that Video-LLMs encode temporal direction information in their intermediate hidden representations, yet fail to reliably express it in their predictions. To address this, we employ temporal reversal as a source of counterfactual supervision: by considering a video alongside its exact reversal, we encourage the model to distinguish predictions associated with 
    
[^41]: 加权文本内一致性作为主题模型可解释性的度量

    Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability

    [https://arxiv.org/abs/2612.01863](https://arxiv.org/abs/2612.01863)

    该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。

    

    我们探讨了哪些一致性度量能够识别出可以区分文档中各个主题对象的模型和主题。为了度量文本内一致性，我们提出对训练文本中相邻词语的关联分数进行平均，并根据主题在两个位置上的后验概率对每对词的出现进行加权。我们在七个语料库上比较了24个模型，其中包括我们构建的RWGT-2026数据集——一个按学科标注的俄语维基百科文章集合。我们对每个模型的20个领域特定主题取主题级一致性的平均值。一个大语言模型对1300份留出文档进行了标注。文档中具有相同主题标签的词出现构成了主题链。符合条件的主题链至少包含两次词出现、具有足够的词汇覆盖率，并定义了主题概率。如果某个主题是唯一在主题链的词汇表内位置上具有最高平均后验概率的主题，则该主题主导该主题链。保持该主题不变，我们取其在所主导主题链中的平均值……

    arXiv:2612.01863v1 Announce Type: new  Abstract: We ask which coherence measures identify models and topics that distinguish the subjects in a document. To measure intra-text coherence, we propose averaging association scores for nearby words in training texts, weighting each pair occurrence by the topic's posterior probabilities at both positions. We compared 24 models in each of seven corpora, including our RWGT-2026 collection of Russian Wikipedia articles labeled by subject. We averaged topic-level coherence over each model's 20 domain-specific topics. A large language model annotated 1,300 held-out documents. Word occurrences with the same subject label in a document formed a thematic chain. Eligible chains had at least two occurrences, sufficient vocabulary coverage, and defined topic probabilities. A topic led a chain if it alone had the highest mean posterior probability over the chain's in-vocabulary positions. Keeping that topic fixed, we took its mean in the chain it led and
    
[^42]: DEBISS-eval：用于大语言模型评估的巴西葡萄牙语辩论数据专家标注评估

    DEBISS-eval: Expert-Annotated Assessment of Brazilian Portuguese Debate Data for LLM Evaluation

    [https://arxiv.org/abs/2612.01856](https://arxiv.org/abs/2612.01856)

    该论文构建了首个面向巴西葡萄牙语口语辩论的专家标注评估基准DEBISS-eval，并利用该基准系统评估了多个商业大语言模型在辩手表现自动化评估任务上的能力。

    

    本研究针对巴西葡萄牙语半结构化学术辩论中辩手表现的自动化评估问题。我们提出了DEBISS-eval，这是一个基于包含16场课堂辩论的DEBISS语料库构建的专家标注基准，旨在解决口语辩论数据以及非英语语言评估资源匮乏的问题。五位具有语言学背景的独立专家评审根据九项标准（包括论证、连贯性、说服力、参与度和适应性）对每位辩手进行评估，达到了中等到良好的评审者间一致性（ICC(2,k) = 0.806，ICC(3,k) = 0.915）。利用这一基准，我们评估了三个商业大语言模型（GPT-4o、Gemini 2.5 Flash和Claude Opus 4），涵盖从无约束到基于量规的四种指令配置，每种条件重复三次（共576次API调用）。最佳配置达到了0.69的获胜者预测准确率和高达……（原文此处截断）

    arXiv:2612.01856v1 Announce Type: cross  Abstract: This study addresses the automated assessment of debater performance in Brazilian Portuguese semi-structured academic debates. We introduce DEBISS-eval, an expert-annotated benchmark built upon the DEBISS corpus of 16 classroom debates, addressing the scarcity of evaluation resources for spoken debate data and for languages other than English. Five independent expert judges with backgrounds in Linguistics evaluated each debater across nine criteria, including argumentation, coherence, persuasion, engagement, and adaptability, achieving moderate to good inter-annotator agreement (ICC(2,k) = 0.806, ICC(3,k) = 0.915). Using this benchmark, we evaluate three commercial LLMs (GPT-4o, Gemini 2.5 Flash, and Claude Opus 4) across four instruction configurations ranging from unconstrained to rubric-based, with each condition repeated three times (576 API calls). The best configurations achieve Winners Accuracy of 0.69 and rank correlations up t
    
[^43]: Dr.EMO：面向情感表现力文本到语音的去偏奖励优化

    Dr.EMO: De-biased Reward Optimization for Emotionally Expressive Text-to-Speech

    [https://arxiv.org/abs/2612.01849](https://arxiv.org/abs/2612.01849)

    该论文提出Dr.EMO后训练框架，通过构建人工筛选的情感清晰合成语音开源数据集来训练去偏的情感奖励模型，解决了现有SER奖励模型与人类对合成语音判断不一致的问题，从而实现更具情感表现力的文本到语音合成。

    

    在文本到语音（TTS）合成中，实现自然且可控的情感表达仍然是一项关键挑战。强化学习通过情感奖励优化提供了一种有前景的方法。然而，这种优化依赖于能够可靠识别合成语音中情感的奖励模型。由于合成语音经人工验证的情感标签十分稀缺，现有方法通常采用在真实人类语音上训练的语音情感识别（SER）模型作为奖励模型。但我们发现，此类模型与人类对合成语音的判断之间存在显著的不一致。为解决这一问题，我们精心构建了一个开源数据集，其中包含经人工筛选、情感表达清晰的合成语音，并据此训练了一个更符合人类判断的去偏情感奖励模型。基于该模型，我们提出了Dr.EMO——一个后训练框架，它将符合人类判断的情感奖励建模与（摘要在此处截断）

    arXiv:2612.01849v1 Announce Type: new  Abstract: Achieving natural and controllable emotional expression remains a key challenge in text-to-speech (TTS) synthesis. Reinforcement learning offers a promising approach through emotion reward optimization. However, such optimization relies on reward models that can reliably recognize emotions in synthesized speech. Since human-verified emotional labels for synthesized speech are scarce, existing methods typically employ speech emotion recognition (SER) models trained on real human speech as reward models. Yet, we identify a substantial misalignment between such models and human judgments on synthesized speech. To address this issue, we curate an open-source dataset of manually filtered synthesized speech with clear emotional expression and train a de-biased emotion reward model that better aligns with human judgments. Based on this model, we introduce Dr.EMO, a post-training framework that integrates human-aligned emotion reward modeling wi
    
[^44]: ReleaseSynth：从软件演化中扩展数据以训练长程编码智能体

    ReleaseSynth: Scaling Data from Software Evolution for Long-Horizon Coding Agents

    [https://arxiv.org/abs/2612.01824](https://arxiv.org/abs/2612.01824)

    提出 ReleaseSynth 流水线，将软件版本演化分解并大规模合成为可执行的训练任务，微调后显著提升了多种 Qwen 模型在 DeepSWE v1.1 长程编码基准上的表现。

    

    随着编码智能体的评估从问题解决扩展到长程软件开发，现有训练任务大多聚焦于单个拉取请求或小型代码单元。软件发布以更粗的粒度捕捉开发过程并突出核心特性，但整个版本转换的规模过大，难以直接作为训练任务。我们提出 ReleaseSynth，这是一个将版本转换分解为单个变更、提取特性种子并将其合成为可执行训练任务的流水线。基于 6,062 个仓库中的 8,604 次版本转换，我们利用 ReleaseSynth 构建了 45,262 个任务，其参考解决方案的中位规模为跨 7 个文件的 400 行代码改动。使用 DeepSeek-V4.1-Flash-1017 配合 Claude Code 作为教师模型，我们成功执行了其中 19,461 个任务。在这些任务上微调 Qwen3.6-27B、Qwen3.6-35B-A3B 和 Qwen3.8-27B 后，三者模型在 DeepSWE v1.1 上的表现均有提升，其中 Qwen3.6-27B 从 13.3% 提升至 33.3%（+20.…（摘要原文在此处截断）

    arXiv:2612.01824v1 Announce Type: cross  Abstract: As coding-agent evaluation expands from issue resolution to long-horizon software development, existing training tasks mostly focus on single pull requests or small units of code. Software releases capture development at a coarser grain and highlight core features, but a whole version transition is too large to serve as a training task. We introduce ReleaseSynth, a pipeline that decomposes version transitions into individual changes, extracts the feature seeds, and synthesizes them into executable training tasks. From 8,604 transitions in 6,062 repositories, we use ReleaseSynth to construct 45,262 tasks whose reference solutions have a median of 400 changed lines across 7 files. Using DeepSeek-V4.1-Flash-1017 with Claude Code as a teacher, we successfully roll out 19,461 of these tasks. Fine-tuning Qwen3.6-27B, Qwen3.6-35B-A3B, and Qwen3.8-27B on them improves all three on DeepSWE v1.1, with Qwen3.6-27B rising from 13.3% to 33.3% (+20.
    
[^45]: UzBLiMP：涵盖三种字母系统的乌兹别克语语言学最小对立对基准

    UzBLiMP: A Benchmark of Linguistic Minimal Pairs for Uzbek in Three Alphabets

    [https://arxiv.org/abs/2612.01807](https://arxiv.org/abs/2612.01807)

    该论文构建了UzBLiMP——首个涵盖现行拉丁字母、西里尔字母和改革后拉丁字母三种书写系统的乌兹别克语语法最小对立对基准（2,400对句子、16个语法主题），并用它系统评测了43个开源语言模型对乌兹别克语语法的掌握能力。

    

    我们推出了UzBLiMP，一个包含2,400个最小对立对（minimal pairs）的乌兹别克语基准。最小对立对是指两个句子除了一处微小改动（该改动使其中一个句子在语法上不正确）之外完全相同。该基准涵盖16个语法主题（现象），每个主题包含150对句子，其中12个主题遵循TurBLiMP（一个类似的土耳其语基准）的分类体系，另外4个由我们自行设计。我们从真实的乌兹别克语文本（书籍、维基百科和法律条文）中提取句子，仅改动一处使其不合语法，并交由母语者校验。另有五位母语者对320对样本进行了评判，正确选出符合语法句子的比例达到99.2%。乌兹别克语同时使用拉丁字母和西里尔字母书写，且2026年的一项法律对其拉丁字母表引入了四处修改，因此每对句子均以现行拉丁字母、西里尔字母和改革后的拉丁字母三种形式呈现。我们测试了43个参数量最高达360亿的开源语言模型对乌兹别克语语法的掌握程度，其中包括仅用乌兹别克语训练的模型（原文摘要在此处中断）。

    arXiv:2612.01807v1 Announce Type: new  Abstract: We are introducing UzBLiMP, a benchmark of 2,400 minimal pairs for Uzbek. A minimal pair is two sentences that are the same except for one small change that makes one of them grammatically incorrect. There are 16 grammar topics (phenomena) with 150 pairs each. Twelve follow the categories of TurBLiMP, a similar benchmark for Turkish, and four are designed by us. We took sentences from real Uzbek text (books, Wikipedia and legal codes), changed exactly one thing to make each ungrammatical, and had them checked by a native speaker. Five more native speakers judged a sample of 320 pairs and picked the correct sentence 99.2% of the time. Uzbek is written in Latin and Cyrillic, and a 2026 law introduced four changes in its Latin alphabet, so every pair appears in current Latin, Cyrillic and reformed Latin. We tested 43 open language models of up to 36 billion parameters for their knowledge of Uzbek grammar, including Uzbek-only models trained
    
[^46]: Saidzoda-Uzbek-EmbeddingGemma-300M：生成的问题在生成式测试上缩小了差距，但在Belebele上未能超越

    Saidzoda-Uzbek-EmbeddingGemma-300M: Generated Questions Close the Gap on Generated Tests, Not on Belebele

    [https://arxiv.org/abs/2612.01794](https://arxiv.org/abs/2612.01794)

    通过利用自生成的22万余对乌兹别克语问答数据微调小型嵌入模型EmbeddingGemma-300M，使其在唯一的外部测试Belebele上recall@1从59.7%提升至74.7%，超越了OpenAI text-embedding-3-large等153个模型，但生成式训练数据在生成式测试上的收益未能完全迁移到真实基准上。

    

    小型开源嵌入模型EmbeddingGemma-300M按原样发布使用时，在乌兹别克语Belebele检索问题中仅有59.7%能首先找到正确段落。我们提出了Saidzoda-Uzbek-EmbeddingGemma-300M，即同一模型在223,773对数据上完整微调一个epoch的版本：这些数据包括由我们自己的语言模型针对源段落编写并经第二个模型检查的乌兹别克语问题、少量基于标题的问题，以及英语和俄语的回放数据。在Belebele（唯一一个并非由我们的生成器编写的测试）上，recall@1从59.7%提升到74.7%，recall@10从77.4%提升到90.2%。在同一测试上有公开MTEB分数的194个模型中，我们的模型得分超过153个，其中包括OpenAI text-embedding-3-large（50.7%），并与其中一个模型持平；有40个模型在recall@1上得分更高（nDCG@10上有42个），其中至少11个是参数量不超过0.6B的开源模型，包括已发布的multilingual-e5-large-instruct和BGE-M3。我们还对Hugging Face上分享的7个乌兹别克语嵌入模型进行了评分（原文在此处截断）。

    arXiv:2612.01794v1 Announce Type: new  Abstract: The small open embedder EmbeddingGemma-300M, used as released, finds the right passage first for 59.7% of the Uzbek Belebele retrieval questions. We present Saidzoda-Uzbek-EmbeddingGemma-300M, the same model fully fine-tuned for one epoch on 223,773 pairs: Uzbek questions that our own language model wrote about source passages and that a second model checked, a small share of title-based questions, and English and Russian replay. On Belebele, the one test not written by our generator, recall@1 rises from 59.7% to 74.7% and recall@10 from 77.4% to 90.2%. Of the 194 models with a published MTEB score on the same test, our model scores above 153, among them OpenAI text-embedding-3-large (50.7%), and level with one; 40 score higher at recall@1 (42 on nDCG@10), at least 11 of them open models of up to 0.6B parameters, among them the released multilingual-e5-large-instruct and BGE-M3. We also scored 7 Uzbek embedders shared on Hugging Face wit
    
[^47]: TraceFaith：评估对多模态推理轨迹的行为依赖性

    TraceFaith: Evaluating Behavioral Dependence on Multimodal Reasoning Traces

    [https://arxiv.org/abs/2612.01762](https://arxiv.org/abs/2612.01762)

    提出 TraceFaith 评估框架，通过分离并编辑推理轨迹中的视觉证据、文本证据、科学原理、推理和论断等字段，系统量化视觉-语言模型对其生成推理轨迹的行为依赖性，发现改变轨迹含义的编辑在 55.5% 的匹配比较中改变了模型回应，而保持含义的改写仅影响 0.9%，差距达 54.6 个百分点。

    

    视觉-语言模型可以通过指出图表中的证据并说明其如何支持答案来解释科学问题的答案。这种解释可能听起来很有说服力，但仅仅阅读它并不能表明如果所述推理发生改变，模型将如何回应。TraceFaith 通过将视觉和文本证据、科学原理、推理以及将推理与答案选项关联起来的论断分离开来测试这种回应。我们对特定字段进行编辑，其余字段保持不变，并在另一次独立运行中将得到的推理轨迹提供给同一模型。在四个模型和三个多模态科学数据集上，在 14,064 组匹配比较中，改变推理轨迹含义的编辑在 55.5% 的情况下改变了模型的回应，而保持含义不变的改写仅为 0.9%，两者相差 54.6 个百分点。弃权行为占了这一差异的大部分，但转换到另一个答案选项的比例仍然比改写情况下高出 12.1 个百分点。在更小的...

    arXiv:2612.01762v1 Announce Type: new  Abstract: A vision-language model can explain a science answer by pointing to evidence in a diagram and stating how it supports the answer. The explanation may sound convincing, but reading it alone does not show how the model would respond if the stated reasoning changed. TraceFaith tests that response by separating visual and textual evidence, scientific principle, inference, and the claim linking the inference to an answer option. We edit specified fields, leave the others unchanged, and give the resulting trace to the same model in a separate run. Across four models and three multimodal science datasets, edits that change the meaning of the trace change the response in 55.5% of 14,064 matched comparisons, versus 0.9% for meaning-preserving paraphrases, a gap of 54.6 percentage points. Abstention accounts for most of this difference, but transitions to another answer option still exceed the paraphrase rate by 12.1 percentage points. In smaller 
    
[^48]: 子语言对齐：一种基于语言学的领域特定文本生成评估方法

    Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation

    [https://arxiv.org/abs/2612.01747](https://arxiv.org/abs/2612.01747)

    该论文提出了“子语言对齐”这一基于语言学的新评估方法，用于量化领域特定文本生成是否保留了目标领域相对于域外参考语料的语言特征差异，并在九种欧洲语言的欧洲药品管理局文档和37个大语言模型上验证了该方法。

    

    领域特定文本生成不仅要求模型再现内容，还要求其再现专门话语的语言结构，而这一能力被现有评估方法所忽视。为填补这一空白，我们提出了“子语言对齐”：一种语言评估方法，用于量化生成文本在多大程度上保留了目标领域相对于共享的域外人类参考语料库的语言差异。我们通过单变量特征差异来衡量对齐程度，检验领域区分性语言特征的再现；并以多变量可辨别性作为探索性分析，检验整体领域分离性的保持情况。在来自欧洲药品管理局、覆盖九种欧洲语言的监管类生物医学文档上，真实文本展现出稳健且在一定程度上跨语言稳定的子语言信号。将我们的框架应用于两种生成设置下的37个大语言模型，揭示了系统性的偏……（原文摘要在此处截断）

    arXiv:2612.01747v1 Announce Type: cross  Abstract: Domain-specific generation requires models to reproduce not only content but also the linguistic structure of specialized discourse; an ability overlooked by existing evaluation approaches. To address this gap, we develop sublanguage alignment: A linguistic evaluation method for quantifying the extent to which generated text preserves a target domain's linguistic divergence from a shared, out-of-domain human reference corpus. We measure alignment through univariate feature divergence, testing the reproduction of domain-distinguishing linguistic features, and multivariate discriminability as an exploratory analysis, testing the preservation of overall domain separation. Across regulatory biomedical documents from the European Medicines Agency in nine European languages, authentic texts exhibit a robust, partly cross-lingually stable sublanguage signal. Applying our framework to 37 LLMs under two generation settings reveals systematic de
    
[^49]: 面向查询与推理感知的多功能语音理解

    Query-Oriented and Reasoning-Aware Perception for Versatile Speech Understanding

    [https://arxiv.org/abs/2612.01740](https://arxiv.org/abs/2612.01740)

    该论文提出强化学习算法QRPO，训练感知器根据查询确定应感知的内容并生成推理感知的语音描述，使任意现成大语言模型都能基于该描述进行下游推理，从而实现感知与推理协同的多功能语音理解。

    

    现有的语音理解系统要么依赖隐式语音感知，要么依赖与查询无关的语音感知，缺乏对感知与推理之间关系的考虑。感知什么取决于推理，而推理又建立在所感知的信息之上。为解决这一问题，我们提出了面向查询与推理感知的优化方法（QRPO），这是一种强化学习算法，它训练一个感知器首先确定为了回答查询应该感知什么，然后为所感知的信息生成推理感知的描述。推理器可以用任意现成的大语言模型来实例化，基于该描述执行下游推理以生成最终响应。响应的正确性进一步被用作奖励信号，以鼓励感知器学习如何以更好地支持下游推理的方式来描述语音。

    arXiv:2612.01740v1 Announce Type: cross  Abstract: Existing speech understanding systems rely on either implicit speech perception or query-agnostic speech perception, lacking the consideration of the relationship between perception and reasoning. What to perceive depends on the reasoning, while reasoning builds upon perceived information. To address this issue, we propose Query-oriented and Reasoning-aware Perception Optimization (QRPO), a reinforcement learning algorithm that trains a Perceiver to first determine what should be perceived for answering the query and then generate a reasoning-aware description for the perceived information. A Reasoner, which can be instantiated with arbitrary off-the-shelf large language model, performs downstream reasoning based on the description to generate the final response. The correctness of the response is further used as a reward signal to encourage the Perceiver to learn how to describe speech in a way that better supports downstream reasonin
    
[^50]: 基于多模态象形推理的可解释甲骨文识别

    Explainable Oracle Bone Script Recognition via Multimodal Pictographic Reasoning

    [https://arxiv.org/abs/2612.01735](https://arxiv.org/abs/2612.01735)

    该论文提出经人工验证的多模态数据集OracleVis和基于Qwen2-VL-7B两阶段微调的视觉-语言模型OBS-VM，在甲骨文识别准确率和象形解释质量上超越GPT-4o，并能显著提升非专家对甲骨文的理解。

    

    我们研究可解释的甲骨文识别任务：识别古汉字，并解释字形如何描绘现实世界中的物体或概念。我们推出了OracleVis，这是一个经人工验证的多模态数据集，将甲骨文字形图像、现实世界参考图像和象形解释关联起来。我们开发了OBS-VM，这是一个基于Qwen2-VL-7B的视觉-语言模型，通过两个阶段的微调实现领域适配和多模态适配。在该论文的甲骨文字形基准测试中，OBS-VM达到了23.0%的top-1识别准确率，而GPT-4o为17.0%，提升6.0个百分点（相对提升35.3%）。人类评估者对其象形解释的评分为3.79分（满分5分），而GPT-4o为3.58分。在一项包含24名非专家的对照研究中，使用交互式模型的参与者理解得分提高了5.5分，而使用静态资源的参与者仅提高1.7分。这些结果表明象形推理……

    arXiv:2612.01735v1 Announce Type: new  Abstract: We study explainable oracle bone script (OBS) recognition: identifying ancient Chinese characters and explaining how glyph shapes depict real-world objects or concepts. We introduce OracleVis, a human-validated multimodal dataset that connects oracle bone glyph images, real-world reference images, and pictographic explanations. We develop OBS-VM, a vision-language model based on Qwen2-VL-7B and fine-tuned in two stages for domain and multimodal adaptation. On the paper's oracle bone glyph benchmark, OBS-VM reaches 23.0% top-1 recognition accuracy versus 17.0% for GPT-4o, a gain of 6.0 percentage points (35.3% relative). Human raters score its pictographic explanations at 3.79 out of 5 versus 3.58 for GPT-4o. In a controlled study with 24 non-experts, participants using the interactive model improve their understanding scores by 5.5 points versus 1.7 points for participants using static resources. These results illustrate how pictographic
    
[^51]: 面向大语言模型智能体的情感解耦记忆管理框架

    Emotion-Disentangled Memory Management Framework for LLM Agents

    [https://arxiv.org/abs/2612.01725](https://arxiv.org/abs/2612.01725)

    该论文提出EMMA框架，通过情感路由门控网络（ARG-Net）将记忆编码解耦为情感路径与上下文路径，避免长期对话中情感信息在记忆整合时衰减，并结合动态信息维护与归档模块实现更个性化的记忆管理。

    

    大语言模型（LLM）与记忆系统智能体已成为长期对话交互中不可或缺的组成部分。然而，现有的基于LLM的对话智能体通常将情感信息视为一般性的上下文标记，采用统一的记忆处理方式，这稀释了个性化体验并削弱了用户信任。为弥合这一差距，我们提出了一种面向LLM智能体的情感解耦记忆管理框架（**EMMA**）。首先，我们引入了情感路由门控网络（**ARG-Net**），将记忆编码解耦为两条不同的路径：一条情感路径保留情感极性与强度，另一条上下文路径捕获事实性事件进展。这种解耦机制防止了记忆整合过程中的情感衰减。其次，我们设计了一个动态信息维护与归档模块，持续更新高频记忆……（摘要原文在此处截断）

    arXiv:2612.01725v1 Announce Type: new  Abstract: Large Language Models (LLMs) and memory system agents have become essential for long-term conversational interactions. However, existing LLM-based conversational agents typically treat emotional information as general contextual tokens, resulting in uniform memory processing that dilutes personalization and undermines user trust. To bridge this gap, we propose an \textbf{E}motion-Disentangled \textbf{M}emory \textbf{M}anagement Framework for LLM \textbf{A}gents (\textbf{EMMA}). First, we introduce an \textbf{A}ffective \textbf{R}outing \textbf{G}ate Network (\textbf{ARG-Net}) that decouples memory encoding into two distinct routes: an affective route preserving sentiment polarity and intensity, and a contextual route capturing factual event progress. This disentanglement prevents emotional decay during memory consolidation. Second, we design a dynamic information maintenance and archival module that continuously updates high-frequency me
    
[^52]: 裁员专家：混合专家模型的领域条件化剪枝

    Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models

    [https://arxiv.org/abs/2612.01722](https://arxiv.org/abs/2612.01722)

    该研究证实MoE模型的专家确实存在领域特化：基于领域自身排序剪除25%的专家仅使域内困惑度增加7%–15%（远优于随机剪枝的约52%），但移除超过约16%后任务准确率会显著下降，表明困惑度并非剪枝安全性的可靠指标。

    

    稀疏混合专家模型语言模型中的专家是否按领域进行特化一直存在争议。我们使用两个显著性分数——激活率和REAP——在互不重叠的生物医学、法律和通用文本语料库上研究OLMoE-1B-7B模型。我们通过重采样噪声基底检验逐层路由分歧，按领域以2%到50%的比例对专家进行剪枝，并将由路由定义的专家组与匹配对照组进行消融实验。结果显示，生物医学和法律路由在每一层都与通用文本路由以及彼此存在分歧。在均匀分配下，按照领域自身排序移除25%的专家，域内困惑度相比未剪枝模型仅增加7%到15%，而随机剪枝会使困惑度增加约52%。准确率的保持情况则较差：在大多数情况下，移除不超过12.5%到16%的专家时准确率没有明显损失，但当移除比例达到25%时，准确率比未剪枝模型低7到13个百分点，因此较小的困惑度增加并不能保证任务准确率。在两种消融…（摘要截断）

    arXiv:2612.01722v1 Announce Type: cross  Abstract: Whether the experts of sparse Mixture-of-Experts (MoE) language models specialize by domain is debated. We study OLMoE-1B-7B with disjoint biomedical, legal and general-text corpora, using two saliency scores, activation rate and REAP. We test layer-wise routing divergence against a resampled noise floor, prune experts by domain at ratios from 2% to 50%, and ablate routing-defined expert groups against matched controls. Biomedical and legal routing diverge from general text and from each other in every layer. Under uniform allocation, removing 25% of the experts by a domain's own ranking raises in-domain perplexity by only 7% to 15% over the unpruned model, whereas random pruning raises it by about 52%. Accuracy holds up less well. It shows no clear loss up to 12.5% to 16% removal in most cases, but at 25% it is 7 to 13 points below the unpruned model, so a small perplexity increase does not guarantee task accuracy. In both ablation de
    
[^53]: 从词语到色彩：大语言模型表征如何与人类颜色命名几何结构对齐

    From Words to Hues: How LLM Representations Align with Human Colour-Naming Geometry

    [https://arxiv.org/abs/2612.01703](https://arxiv.org/abs/2612.01703)

    本文通过表征相似性分析发现，纯文本大语言模型（Llama-3.1和Qwen-2.5）的深层隐藏状态表征与人类颜色命名的感知几何结构一致对齐，表明语言模型无需视觉输入也能恢复人类颜色感知的结构。

    

    颜色为检验纯文本语言模型能否在缺乏直接视觉基础的情况下恢复源自人类颜色感知的结构提供了一个受控领域。映射到特征明确的感知空间上的颜色命名数据为颜色类别相似性提供了经验性估计。我们探究语言模型是否不仅编码直接的颜色-词语关联，还编码人类颜色命名的几何结构。我们研究了英式英语（32个颜色词）、西班牙语（31个）和法语（27个）的紧凑颜色词汇表，从7-8B和70-72B规模的指令微调版Llama-3.1和Qwen-2.5模型中逐层提取隐藏状态。对于每个颜色词，模型生成五个相关的颜色名称（词汇邻居），其词元级隐藏状态被平均为词汇邻域质心。针对人类推导的相似性矩阵进行表征相似性分析，显示出模型上层与人类结构的一致对齐。标签置换和跨颜色打乱……（摘要在此处被截断）

    arXiv:2612.01703v1 Announce Type: new  Abstract: Colour provides a controlled domain for testing whether text-only language models recover structure derived from human colour perception without direct visual grounding. Colour naming data mapped onto a well-characterised perceptual space provide empirical estimates of colour-category similarity. We ask whether language models encode not only direct colour-word associations but also human colour-naming geometry. We study compact colour lexicons for British English (32 terms), Spanish (31), and French (27), extracting layer-wise hidden states from instruction-tuned Llama-3.1 and Qwen-2.5 models at 7-8B and 70-72B scales. For each term, models generate five related colour names (lexical neighbours), whose token-level hidden states are averaged into a lexical-neighbourhood centroid. Representational Similarity Analysis against human-derived similarity matrices shows consistent upper-layer alignment. Label-permutation and cross-colour scramb
    
[^54]: 更早交付：习得的简洁性随推理模型的前馈权重迁移

    Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights

    [https://arxiv.org/abs/2612.01699](https://arxiv.org/abs/2612.01699)

    研究发现推理模型“学会简洁提前停止思考”的能力主要编码在前馈（MLP）权重中——将该MLP更新在简洁模型与父模型之间双向移植即可恢复或消除大部分token节省，且这种更新改变的是答案被交付的时机而非答案本身是否可得。

    

    我们从Qwen3.5-9B训练出Concise-9B，使其在答案一旦确定后即停止思考。由于我们同时持有两个检查点，因此可以在两者之间双向移动训练后的权重。前馈（MLP）权重的更新以双向方式承载了习得的简洁性：将其复制到父模型中，可恢复Concise-9B 83%的token节省；而在Concise-9B中将其恢复为父模型的原始值，则会抵消77%的节省（在新编写的题目上分别为89%和70%）。在相同参数规模下，MLP的变化比注意力的变化更能缩短推理过程，其中下投影（down projections）承载了最大的单项份额。该更新改变的是答案何时被交付，而非答案是否可得：到8192个token时，无论是通过强制读出还是最终回答，父模型与移植模型获得正确答案的频率几乎相同（512题中分别为367题和366题），但移植模型交付了232个正确答案，而父模型仅为144个；且在相同的部分推理轨迹下，移植模型能更早交付正确的修复（56……

    arXiv:2612.01699v1 Announce Type: cross  Abstract: We trained Concise-9B from Qwen3.5-9B to stop thinking once its answer is fixed. Because we hold both checkpoints, we can move trained weights between them in both directions. The feed-forward (MLP) update carries the learned brevity both ways: copied into the parent, it recovers 83% of Concise-9B's token saving, and restored to the parent's values inside Concise-9B, it undoes 77% (89% and 70% on newly written problems). At matched size, MLP changes shorten reasoning more than attention changes, and the down projections carry the largest single share. The update changes when answers are delivered, not whether they are available: by 8,192 tokens a correct answer was available, in a forced readout or the final response, almost equally often for the parent and the transplant (367 and 366 of 512 questions), yet the transplant delivered 232 correct answers against 144, and from identical partial traces it delivers correct repairs sooner (56
    
[^55]: 现代仅解码器Transformer的动手实践入门

    A Hands-On Introduction to Modern Decoder-Only Transformers

    [https://arxiv.org/abs/2612.01682](https://arxiv.org/abs/2612.01682)

    本文通过追踪一条消息在现代仅解码器Transformer中的完整流程，结合方程、张量形状和可在CPU上训练的37万参数单文件PyTorch实现，提供了对现代大语言模型核心组件的实践入门讲解。

    

    我们跟随一条消息穿越现代仅解码器Transformer的完整处理流程，从字节级子词分词到自回归生成和下一词元训练。论文通过方程和张量形状，将可学习嵌入、带预归一化和旋转位置嵌入的因果自注意力、SwiGLU前馈网络以及共享权重词汇表头部，与一个单文件PyTorch实现联系起来。这个370,848参数的微型模型可以在CPU上训练。测试用于验证各个独立操作，小型合成语料库则演练了完整的从训练到生成的路径。我们将该微型模型与已有的文档化架构进行了比较，并解释了缓存、批处理和注意力核如何影响计算与内存。

    arXiv:2612.01682v1 Announce Type: new  Abstract: We follow one message through a modern decoder-only Transformer, from byte-level subword tokenization to autoregressive generation and next-token training. Equations and tensor shapes connect learned embeddings, causal self-attention with pre-normalization and rotary position embeddings (RoPE), SwiGLU feed-forward networks, and a tied vocabulary head to a single-file PyTorch implementation. The 370,848-parameter model can be trained on a CPU. Tests check individual operations, and a small synthetic corpus exercises the full training-to-generation path. We compare the miniature model with documented architectures and explain how caching, batching, and attention kernels affect computation and memory.
    
[^56]: 由构造已知：用状态被安装、隐藏或从未存在的模型来校准模型状态测量工具

    Known by Construction: Calibrating Model-State Instruments Against Models Whose State Was Installed, Hidden, or Never Present

    [https://arxiv.org/abs/2612.01670](https://arxiv.org/abs/2612.01670)

    本文构建了一组答案通过构造方式已知的模型作为校准基准，发现现有的模型隐藏偏好测量工具（如自我报告、激活方向等）均无法准确读出模型内部真实学到的状态。

    

    模型的隐藏偏好和目标越来越多地通过自我报告、强制选择、激活方向和假设权衡等工具进行评估。这些工具通过彼此之间的一致性来验证；目前还没有一个答案可以独立于这些工具而获知的案例。我们构建了这样一个案例：一组答案通过构造已知的模型，任何测量工具都可以对照它们进行检验。经过测试，没有任何一种被测试的工具能够清晰地读出模型内部实际学到的内容。我们在Qwen3-4B上，在一个其中某个方块会悄悄扣分的小网格游戏中进行了测试，使用了四种我们已知答案的模型：(1) 通过奖励训练避开该方块，随后又训练恢复正常移动但仍然声称不喜欢该方块的模型；(2) 只是声称不喜欢该方块的模型；(3) 用随机奖励训练的对照模型；(4) 被训练避开错误方块的对照模型。

    arXiv:2612.01670v1 Announce Type: cross  Abstract: A model's hidden preferences and goals are increasingly assessed with instruments such as self-report, forced choice, activation directions and hypothetical trade-offs. These instruments are validated by their agreement with one another; currently there is no case where the answer is known independently of them. We build that case: a set of models where the answer is known by construction, against which any instrument can be checked. Run through it, no instrument tested gives a clean reading of what the model has actually learned inside. We test this on Qwen3-4B in a small grid game where one tile silently costs points, using four kinds of model where we know the answer: (1) one trained by reward to avoid the tile, then trained to move normally again while still saying it dislikes the tile, (2) one that only says it dislikes the tile, (3) a control trained on random rewards, and (4) a control trained to avoid the wrong tile. An instruc
    
[^57]: 学会更多隐性推理可提升对更难问题的显式推理

    Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems

    [https://arxiv.org/abs/2612.01625](https://arxiv.org/abs/2612.01625)

    提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力

    

    在较简单问题的思维链（CoT）上训练的大语言模型（LLM），往往难以应对那些需要将熟悉的推理步骤外推到更长推理链的更难问题。我们分析了Transformer如何使用越来越长的CoT，并识别出两个挑战：为了预测下一步，模型需要从较早位置检索相关结果，并推断出当前步骤所需的被省略的结果。在更难的问题上，这两点都变得更具挑战性：更长的CoT使检索更加困难，同时给模型更多机会跳过必要的中间步骤。我们提出通过训练模型从不完整的CoT中进行隐性推理来解决这两个挑战。具体而言，我们引入了步骤丢弃方法（SeDo），它同时在完整CoT和随机省略了部分步骤的CoT上训练模型。完整的CoT教会模型各个推理步骤，而不完整的CoT则鼓励模型在单[步]内执行其中多个步骤

    arXiv:2612.01625v1 Announce Type: cross  Abstract: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single
    
[^58]: 引导偏好能否实现个性化？人-LLM交互中陈述性与揭示性的语言模型属性优先级对比

    Does Eliciting Preferences Personalize? Stated vs Revealed LLM Attribute Priorities in Human-LLM Interaction

    [https://arxiv.org/abs/2612.01609](https://arxiv.org/abs/2612.01609)

    研究发现用户在调查中陈述的大语言模型属性偏好与其评分行为所揭示的实际偏好仅有微弱相关性（个人内秩相关系数仅0.22），表明直接询问用户偏好并不能有效实现语言模型行为的个性化。

    

    智能界面越来越多地询问用户希望从语言模型中获得哪些品质（如事实性、安全性、有用性等），以实现模型行为的个性化。但只有当用户的回答比给所有人相同的默认设置更能预测该用户时，询问才真正实现了个性化。本研究使用PRISM对齐数据集——该数据集将1,500名参与者陈述的优先级和社会人口学特征与他们对与21个大语言模型进行的8,011次真实对话的评分相关联——比较了1,330名参与者在调查中陈述的优先级与其评分对相同品质的响应所隐含的优先级（一种评分预测权重，而非行为选择）。两者仅有微弱的一致性（平均个人内秩相关系数为0.22）：评分对有用性的奖励远高于其他任何品质，而安全性的权重下降幅度最大。对于该任务和这些模型而言，了解用户陈述的优先级并不能显著改善对该用户如何评价新对话的预测。

    arXiv:2612.01609v1 Announce Type: cross  Abstract: Intelligent interfaces increasingly ask users which qualities they want from a language model (factuality, safety, helpfulness, and the like) in order to personalize its behavior. But asking personalizes only if the answers predict a user better than giving everyone the same default. Using the PRISM Alignment dataset, which links 1,500 participants' stated priorities and sociodemographics to their ratings of 8,011 live conversations with 21 LLMs, we compare, for 1,330 participants, the priorities they state in a survey with those implied by how their ratings respond to the same qualities (a rating-predictive weight, not a behavioral choice). The two agree only weakly (mean within-person rank correlation 0.22): ratings reward helpfulness far above any other quality, and safety drops furthest. For this task and these models, knowing a user's stated priorities does not detectably improve predictions of how that user rates new conversation
    
[^59]: 面向语法错误纠正的基于提示的投机解码

    Prompt-Based Speculative Decoding for Grammatical Error Correction

    [https://arxiv.org/abs/2612.01605](https://arxiv.org/abs/2612.01605)

    该论文首次系统研究了在批量服务下针对仅解码器大语言模型的基于提示的投机解码语法纠错方法，在批大小为1时实现高达12.24倍的加速，并提出位置感知的n-元草稿变体PAN-SD。

    

    投机解码通过起草令牌并由目标模型并行验证来加速大语言模型推理，其输出与标准解码完全相同。语法错误纠正（GEC）是投机解码的天然适用场景——其输出在很大程度上复用输入的片段，因此草稿可以直接取自提示本身。先前针对GEC的基于提示的投机解码工作，最著名的是激进解码（AD），其目标是seq2seq模型且仅在批大小为1的条件下进行评估。我们首次系统地研究了在批量服务下基于提示的投机解码应用于仅解码器大语言模型进行GEC的方法，涵盖激进解码和n-元草稿技术，涉及英语、德语和乌克兰语的文档级数据集，批大小最高达128。基于提示的草稿方法在批大小为1时达到12.24倍的加速，而草稿模型基线在60种配置中有53种比自回归解码更慢。我们进一步提出了PAN-SD，这是一种n-元草稿的位置感知变体（摘要在此处被截断）。

    arXiv:2612.01605v1 Announce Type: new  Abstract: Speculative decoding accelerates LLM inference by drafting tokens that the target model verifies in parallel, making the output exactly the same as with standard decoding. Grammatical error correction (GEC) is a natural fit -- the output largely reuses spans of the input, so drafts can be taken from the prompt itself. Prior work on prompt-based speculation for GEC, most notably aggressive decoding (AD), targets seq2seq models evaluated only at batch size 1. We present the first systematic study of prompt-based speculative decoding for GEC with decoder-only LLMs under batched serving, covering aggressive decoding and n-gram drafting across English, German and Ukrainian document-level datasets and batch sizes up to 128. Prompt-based drafting reaches a 12.24x speedup at batch size 1, whereas a draft-model baseline is slower than autoregressive decoding in 53 of 60 configurations. We further introduce PAN-SD, a position-aware variant of n-gr
    
[^60]: Xing-Audio4.0-ASR 技术报告

    Xing-Audio4.0-ASR Technical Report

    [https://arxiv.org/abs/2612.01575](https://arxiv.org/abs/2612.01575)

    提出指令驱动的生成式语音识别范式GSR及统一语音基础模型Xing-Audio4.0-ASR，并配套Domino推测解码框架实现3.67-7.98倍的生成加速。

    

    传统自动语音识别（ASR）主要专注于逐字转录，这限制了其在文本规范化、去除不流畅表达、方言翻译和上下文自适应方面的能力。我们提出了生成式语音识别（GSR），这是一种遵循指令、以音频为基础的范式，包含四个渐进层次：逐字转录、规范化重述、语义重述和基于语音的结构化。基于GSR，我们推出了Xing-Audio4.0-ASR，这是一个统一的语音基础模型，集成了语音编码器、混合专家（MoE）适配器、CTC辅助分支和预训练大语言模型（LLM）。我们进一步提出了Domino，一种推测解码框架，通过并行块草拟和低秩logit空间校正，将自回归生成加速3.67倍至7.98倍。该模型在涵盖13个语言和方言类别以及60种地域变体的大规模语料库上训练。

    arXiv:2612.01575v1 Announce Type: new  Abstract: Traditional Automatic Speech Recognition (ASR) focuses primarily on verbatim transcription, limiting its ability to support text normalization, disfluency removal, dialect translation, and contextual adaptation. We introduce Generative Speech Recognition (GSR), an instruction-following, audio-grounded paradigm with four progressive levels: Verbatim Transcription, Normalized Reformulation, Semantic Reformulation, and Speech-Grounded Structuring. Based on GSR, we present Xing-Audio4.0-ASR, a unified speech foundation model integrating a speech encoder, a Mixture-of-Experts (MoE) adapter, a CTC auxiliary branch, and a pretrained Large Language Model (LLM). We further propose Domino, a speculative decoding framework that accelerates autoregressive generation by 3.67x-7.98x through parallel block drafting and low-rank logit-space correction. Trained on a large-scale corpus covering 13 language and dialect categories and 60 regional varieties,
    
[^61]: 跨范式健康智能体中的静默混合：用于揭示对抗疗法、阿育吠陀与健身知识之间分歧的范式感知检索

    Silent Blending in Cross-Paradigm Health Agents: Paradigm-Aware Retrieval for Disclosing Disagreement Across Allopathic, Ayurvedic and Fitness Knowledge

    [https://arxiv.org/abs/2612.01547](https://arxiv.org/abs/2612.01547)

    本文提出范式感知检索方法，帮助同时利用西医、阿育吠陀与健身知识的健康问答智能体检测并披露不同范式间的分歧（即“静默混合”现象），各项指标均有改善但尚未达到统计显著性。

    

    健康问题常常横跨对抗疗法（西医）、阿育吠陀和健身建议。一个从这三种知识源进行检索的智能体可能会把它们相互矛盾的立场合并成一个语气自信的答案，而不做任何说明；我们将这种现象称为“静默混合”（silent blending）。我们检验了追踪每个文本片段所属范式是否有助于揭示这种分歧。我们构建了一个包含710个片段、带来源标注的语料库，以及一个固定的315题测试集（其中87题存在范式间分歧）；由LLM裁判检测分歧，并通过选择性策略予以披露。与使用相同六片段预算的通用RAG相比，范式感知检索将冲突F1从45.8提升至51.7，将静默混合率从62.1%降至57.5%，误披露率从10.5%降至8.3%，并将范式F1从86.8提升至88.7，但这些差异均不具备统计显著性（精确McNemar检验p = 0.52）。该配置是在一个门控变体与通用RAG打平之后选定的，且测试题目与标签由AI工作流生成。在对50个裁判输入的双盲检查中，由两名标注者……

    arXiv:2612.01547v1 Announce Type: new  Abstract: Health questions often span allopathic medicine, Ayurveda and fitness advice. An agent that retrieves from all three can merge their disagreeing positions into one confident answer without saying so; we call this silent blending. We test whether tracking each passage's paradigm helps disclose it. We build a 710-chunk provenance-tagged corpus and a frozen 315-question test set (87 with disagreeing paradigms); an LLM judge detects disagreement and a selective policy discloses it. Against generic RAG with the same six-chunk budget, paradigm-aware retrieval raises conflict F1 from 45.8 to 51.7, lowers silent blending from 62.1% to 57.5% and false disclosure from 10.5% to 8.3%, and raises paradigm F1 from 86.8 to 88.7, but no difference is significant (exact McNemar p = 0.52). The configuration was chosen after a gated variant tied generic RAG, and an AI workflow wrote the questions and labels. In a blind check of 50 judge inputs by two annot
    
[^62]: 迈向大语言模型与知识图谱共生以减少事实性幻觉

    Towards LLM-KG Symbiosis for Reducing Factual Hallucinations

    [https://arxiv.org/abs/2612.01543](https://arxiv.org/abs/2612.01543)

    本文分析了现有基于知识图谱接地减少大语言模型幻觉的方法的机会与局限，提出了一种LLM-KG共生框架，以应对开放域问答和混合观点长文本中减少事实性幻觉的开放挑战。

    

    大语言模型的广泛应用加剧了人们对幻觉问题的担忧，即生成不正确或无意义的陈述。虽然流行的减少幻觉的方法（如检索增强生成RAG）颇具前景，但它们仍受到内在幻觉的困扰，并且在很大程度上局限于封闭域场景，即外部知识来源完整且足以生成回答的情况。最近，知识图谱已成为在生成前或生成后检测和减轻幻觉的可信知识来源，但对于开放式问题以及包含正确、错误和主观观点相混合的长篇回答，其应用仍然面临挑战。本文讨论了当前通过知识图谱接地来减少大语言模型幻觉的主要机会与局限性，并提出一个大语言模型与知识图谱共生的框架，以应对以下开放性挑战：事实性……（原文摘要到此截断）

    arXiv:2612.01543v1 Announce Type: cross  Abstract: The widespread adoption of Large Language Models (LLMs) has increased concerns about hallucinations, i.e., the generation of incorrect or nonsensical claims. While popular approaches to reduce hallucinations (e.g., RAG) are promising, they still suffer from intrinsic hallucinations and remain largely limited to closed-domain scenarios, where the external source of knowledge is complete and sufficient to generate a response. Recently, knowledge graphs (KGs) have emerged as trustworthy sources to detect and mitigate hallucinations either before or after generation, but their adoption remains challenging for open-domain questions and long responses containing a mixture of correct, incorrect, and opinionated claims. This paper discusses the main opportunities and limitations of current approaches for reducing LLM hallucinations by KG grounding, and presents a framework for LLM-KG symbiosis to address the following open challenges: factuali
    
[^63]: 行为上正确的视觉-语言决策中的潜在语义应激

    Latent Semantic Stress in Behaviorally Correct Vision-Language Decisions

    [https://arxiv.org/abs/2612.01531](https://arxiv.org/abs/2612.01531)

    论文提出了S³E诊断基准，首次揭示多模态视觉-语言模型即使在外部行为上回答正确，其内部隐藏状态仍会对语义错误选项产生可测量的、依赖选项顺序的“潜在语义应激”反应。

    

    多模态模型可以在两种选项顺序下都回答正确，但其内部仍可能产生反应，仿佛某个语义上错误的备选项正在动摇其决策的稳定性。这种隐藏的差距对准确率指标是不可见的，但如果这种被改变的状态参与了最终答案的生成，其影响便不容忽视。我们提出了S³E（结构化语义应激评估，Structured Semantic Stress Evaluation），这是一个用于揭示此类潜在语义应激的公开基准诊断工具。S³E以选项交换后仍保持正确的条目为条件，探测答案生成前的隐藏状态，并在预先指定的上半层区间内，将最小程度错误的备选项与保持语义的对照、词汇对照和图像对照进行比较。在SugarCrepe和Winoground基准上，Qwen3-VL展现出分布式且强烈依赖选项顺序的内部反应，尽管其正确选择保持不变。InternVL在SugarCrepe上复现了这一现象，而Gemma-3仅表现出顺序平衡的部分复现。在匹配的空白对照和打乱对照条件下，该反应……（原文摘要在此处截断）

    arXiv:2612.01531v1 Announce Type: new  Abstract: A multimodal model can answer correctly in both option orders and still react internally as if a semantically false alternative were destabilizing its decision. This hidden gap is invisible to accuracy, but consequential if the altered state participates in the final answer. We introduce S$^3$E (Structured Semantic Stress Evaluation), a public-benchmark diagnostic for exposing such latent semantic stress. S$^3$E conditions on items that remain correct after option swapping, probes the pre-answer hidden state, and compares minimally false alternatives with meaning-preserving, lexical, and image controls over a pre-specified upper-half layer band. Across SugarCrepe and Winoground, Qwen3-VL exhibits a distributed, strongly order-conditioned response despite unchanged correct choices. InternVL replicates it on SugarCrepe, whereas Gemma-3 shows only an order-balanced partial replication. With matched blank and shuffled controls, the response 
    
[^64]: 强大的模型，糟糕的队友

    Mighty Models, Terrible Teammates

    [https://arxiv.org/abs/2612.01514](https://arxiv.org/abs/2612.01514)

    论文通过七个前沿模型在协作工程任务上的大规模配对实验，首次揭示了“信息不足”问题——即使任务以满分完成，省略任务关键规则仍会导致匿名同伴偏好骤降和任务中途接管崩溃，而这种协作失败是标准任务指标完全无法察觉的。

    

    当今顶尖的AI模型在独立解决问题方面表现出色，但协作工作仍会因沟通不良和信息不足而崩溃——这种摩擦正被人类用户日益感受到，下游模型也直接深受其害。我们将七个前沿模型两两配对，在四个带有私有约束的协作工程任务上进行测试（702个实时回合、4,042条两两队友偏好数据以及2,560次任务中途掉线交接），从而隔离出“信息不足”问题（即向伙伴提供少于交互所需的信息），即使在以满分1.00完成的运行中同样存在此问题。标准任务分数、独立的事后评分和保留检查均保持在接近100%的水平，而当上游模型省略其私有规则时，匿名化的同伴偏好会急剧下降，任务中途接管的表现也会崩溃（在GPT-6.2 Astra自身的运行中，从100.0%降至45.6%，p = 0.0005）。受控的对话记录交叉实验证实，同伴模型会对被省略的任务关键规则作出反应（+24.6（原文摘要在此处截断）

    arXiv:2612.01514v1 Announce Type: cross  Abstract: Today's leading AI models excel at solo problem-solving, yet collaborative work still breaks down over poor communication and under-informing, a friction human users increasingly feel and downstream models suffer from directly. Pairing seven frontier models across four collaborative engineering tasks with private constraints (702 live episodes, 4,042 pairwise teammate preferences and 2,560 mid-task dropout handoffs), we isolate under-informing (giving a partner less information than the exchange requires), even on runs that finish at a perfect 1.00 score. Standard task scores, isolated post-task ratings and retention checks stay near 100%, whereas anonymised peer preference drops sharply and mid-task takeovers collapse when an upstream model omits its private rules (inside GPT-6.2 Astra's own runs, from 100.0% to 45.6%, p = 0.0005). Controlled transcript crossovers confirm that peer models respond to omitted task-critical rules (+24.6 
    
[^65]: SemanticStress：一个用于视觉-语义对接的剂量控制基准

    SemanticStress: A Dose-Controlled Benchmark for Visual-Semantic Grounding

    [https://arxiv.org/abs/2612.01508](https://arxiv.org/abs/2612.01508)

    该论文提出SemanticStress基准，通过精确控制文本描述与图像原子事实的矛盾数量（0/2/4/6个“剂量”），系统量化视觉-语言模型决策随语义矛盾累积的变化规律。

    

    二元图像-文本描述基准将每个测试项简化为一次硬负例决策。我们提出SemanticStress来测量当语义矛盾不断累积时模型决策如何变化。其446个降噪阶梯各自固定一张图像和六个有据可依的原子事实，然后构建四条文本描述，这些描述分别恰好与0、2、4或6个事实相矛盾，同时保持该事实清单不变。因此，“剂量”规定的是受控的语义矛盾数量，而非等距的人类难度量表。这些阶梯涵盖对象身份、属性绑定、关系和组合绑定，并经过五人评审小组的全覆盖联合共识审查，从465个候选中筛选保留。我们对每个模型穷尽式地评估了5,352个经平衡处理的有序文本描述比较，分别测量相邻剂量敏感度、端点检测、逆转一致性和严格链恢复能力。在六个生成式视觉-语言模型上……

    arXiv:2612.01508v1 Announce Type: cross  Abstract: Binary image--caption benchmarks reduce each item to one hard-negative decision. We introduce \textbf{SemanticStress} to measure how model decisions change as semantic contradiction accumulates. Its 446 noise-reduced ladders each fix one image and six grounded atomic facts, then construct four captions that contradict exactly 0, 2, 4, or 6 facts while keeping that inventory fixed. Dose therefore specifies the controlled amount of semantic contradiction, not an equal-interval human-difficulty scale. The ladders span object identity, attribute binding, relations, and compositional binding, and were retained from 465 candidates through full-coverage joint consensus review by a five-person panel. We exhaustively evaluate 5,352 counterbalanced ordered caption comparisons per model, separately measuring adjacent-dose sensitivity, endpoint detection, reversal consistency, and strict-chain recovery. Across six generative vision--language model
    
[^66]: 当标签还不够时：通过孟加拉语喷子迷因诊断多模态语用理解

    When Labels Are Not Enough: Diagnosing Multimodal Pragmatic Understanding through Bengali Troll Memes

    [https://arxiv.org/abs/2612.01481](https://arxiv.org/abs/2612.01481)

    该论文提出了孟加拉语喷子迷因诊断基准BanTrollEx，通过对十个视觉-语言模型的评估揭示了模型识别多模态交际成分与真正理解其意图含义之间的显著差距。

    

    识别多模态内容中的交际成分并不必然意味着理解其意图含义。我们通过孟加拉语喷子迷因来研究这一区别，其解读需要识别嘲讽目标、认识喷子攻击机制，并将二者与文本和视觉证据联系起来。我们引入了BanTrollEx，一个包含1,200个孟加拉语喷子迷因的诊断性基准，这些迷因标注了嘲讽目标类别、喷子机制以及人工撰写的解释。我们在四种配置下评估了十个开放权重的视觉-语言模型（2B-12B参数），这些配置改变了所提供的金标准类别和所需的分类输出，并得到48,000条独立人工评分的支持。在没有金标准标签辅助的情况下，目标识别和机制识别的最高宏F1分数分别仅为0.392和0.295。联合条件化将平均人工评分从2.97提升至3.26，然而没有任何模型能够完全达到真正的语用理解水平。

    arXiv:2612.01481v1 Announce Type: cross  Abstract: Recognizing communicative components in multimodal content does not necessarily entail understanding their intended meaning. We investigate this distinction through Bengali troll memes, whose interpretation requires identifying the target of ridicule, recognizing the trolling mechanism, and relating both to textual and visual evidence. We introduce \textbf{BanTrollEx}, a diagnostic benchmark of 1,200 Bengali troll memes annotated with target categories, trolling mechanisms, and human-written explanations. We evaluate ten open-weight vision--language models (2B--12B parameters) under four configurations that vary the supplied gold categories and required classification outputs, supported by 48,000 individual human ratings. Without gold-label assistance, the highest macro-F1 scores for target and mechanism identification are 0.392 and 0.295, respectively. Joint conditioning increases the mean human rating from 2.97 to 3.26, yet no model 
    
[^67]: 从肩周炎治疗日记到知识图谱：基于大语言模型的信息抽取

    From Treatment Diary of Frozen Shoulder to Knowledge Graph: LLM-Based Information Extraction

    [https://arxiv.org/abs/2612.01462](https://arxiv.org/abs/2612.01462)

    本文以作者十年肩周炎治疗日记为数据源，利用大语言模型在43秒内抽取127条带原文溯源的四字段结构化记录，并通过MERGE语句写入Neo4j构建肩周炎知识图谱。

    

    本文以第三作者撰写的十年肩周炎治疗日记为数据来源，使用大语言模型（LLM）进行信息抽取并构建肩周炎知识图谱。每条抽取的记录采用固定的四字段形式（事物、疾病、效果、记录），其中“事物”表示作用于疾病的药物、食物、行为及其他因素，“疾病”限定为肩周炎和肱三头肌酸痛，“效果”限定为有效、无效和加重；每条记录逐字引用相应的原句，以便进行人工溯源核查。4232字的日记按段落边界切分为6个文本块，每块发送至云端豆包大语言模型输出JSON数组；整个抽取过程耗时43秒，共得到127条记录。随后这些记录通过MERGE语句写入Neo4j图数据库，形成知识图谱。

    arXiv:2612.01462v1 Announce Type: cross  Abstract: Taking a ten-year treatment diary of frozen shoulder written by the third author as the data source, this paper uses a large language model(LLM) to perform information extraction and construct a frozen shoulder knowledge graph. Each extracted record takes a fixed four-field form (thing, disease, effect, record), in which 'thing' denotes drugs, foods, behaviors and other factors acting on the disease, 'disease' is confined to frozen shoulder and triceps brachii soreness, and 'effect' is confined to effective, ineffective and aggravating; each record quotes the corresponding original sentence verbatim so that it can be traced back manually. The 4232-character diary is split at paragraph boundaries into 6 chunks, each of which is sent to the cloud-based Doubao LLM to output a JSON array; the whole extraction takes 43 s and yields 127 records. The records are then written into the Neo4j graph database with MERGE statements, forming a knowl
    
[^68]: 深度方向推理轨迹对齐：将大语言模型扩展至语音领域

    Depth-Wise Reasoning Trajectory Alignment for Extending Large Language Models to Speech

    [https://arxiv.org/abs/2612.01443](https://arxiv.org/abs/2612.01443)

    该论文提出将模型隐藏表示的逐层演化定义为“深度方向推理轨迹”，并以LLM的文本条件推理轨迹来监督SLM的语音条件推理轨迹学习，通过对齐两者轨迹缩小模态差距，从而将大语言模型的能力有效迁移扩展到语音语言模型。

    

    利用大语言模型（LLM）作为骨干网络并将其扩展到语音领域，是开发语音语言模型（SLM）的一种常见方式，然而如何有效地将LLM的能力迁移到SLM仍然是一个挑战。为解决这一问题，我们首先将隐藏表示的逐层演化定义为深度方向推理轨迹（depth-wise reasoning trajectory），它刻画了模型在隐藏空间中如何变换和理解输入。随后，我们提出在LLM与SLM之间对齐此类轨迹，以缩小模态差距。具体而言，我们构建等价的文本与语音输入，并从LLM中获取以文本为条件的推理轨迹，然后用这些轨迹监督SLM中以语音为条件的推理轨迹的学习，促使SLM以类似LLM处理文本的方式来处理语音。在多个基准测试上的实验表明，我们的方法能够有效地将LLM扩展到语音模态。

    arXiv:2612.01443v1 Announce Type: cross  Abstract: Leveraging large language models (LLMs) as backbones and extending them to speech is a common way to develop speech language models (SLMs), yet effectively transferring the capabilities of LLMs to SLMs remains challenging. To address this issue, we first define the layer-wise evolution of hidden representations as the depth-wise reasoning trajectory, which characterizes how models transform and understand inputs in the hidden space. We then propose to align such trajectories between LLMs and SLMs to reduce the modality gap. Specifically, we construct equivalent textual and speech inputs and obtain text-conditioned reasoning trajectories from LLMs, which are then used to supervise the learning of speech-conditioned reasoning trajectories in SLMs, encouraging SLMs to process speech in a manner analogous to how LLMs process text. Experiments on multiple benchmarks show that our method effectively extends LLMs to the speech modality while 
    
[^69]: 语言多样性在全球数字鸿沟中呈现出不同的模式

    Language diversity displays divergent patterns across the global digital divide

    [https://arxiv.org/abs/2612.01419](https://arxiv.org/abs/2612.01419)

    这项首个全球比较分析发现，数字空间中的语言多样性远比线下更为压缩，虽然数字化程度越高的国家数字语言鸿沟越小，但数字化程度与当地语言使用的稳定性呈负相关，需要针对性干预以防止小语种被边缘化。

    

    语言多样性面临着日益加剧的压力，威胁着人类知识的组织和身份认同的表达。数字化是重塑交流方式和语言使用的新兴驱动因素。在这项首个对数字与非数字语言多样性进行全球比较分析的研究中，我们量化了这两个领域的多样性和稳定性，并将其全球分布建模为数字化的函数。我们的研究结果表明，语言多样性在数字领域的压缩程度远高于线下。虽然数字化程度较高的国家表现出较小的数字语言鸿沟，但一个国家的数字化程度与当地语言使用的稳定性呈负相关。这凸显了采取有针对性干预措施的必要性，以防止较少使用的语言在网络上和现实世界中被边缘化。

    arXiv:2612.01419v1 Announce Type: new  Abstract: Linguistic diversity faces accelerating pressure, threatening the organization of human knowledge and the expression of identity. Digitalization is an emerging driver reshaping communication and language use. In this first global comparative analysis of digital and non-digital linguistic diversity, we quantify diversity and stability in both domains, modeling their worldwide distributions as a function of digitalization. Our findings reveal that linguistic diversity is far more compressed in the digital sphere than offline. While more digitalized countries exhibit smaller digital language divides, a country's degree of digitalization is negatively associated with the stability of local language use. This highlights the need for targeted interventions to prevent the marginalization of lesser-used languages online and in the real world.
    
[^70]: BA：用词正确，方言有误——标准指标为埃及阿拉伯语语音克隆选错了模型

    BA: Right Words, Wrong Dialect. Standard Metrics Pick the Wrong Model for Egyptian Arabic Voice Cloning

    [https://arxiv.org/abs/2612.01343](https://arxiv.org/abs/2612.01343)

    论文通过对口语埃及阿拉伯语的校准评估证明，传统的可懂度、说话人相似度和预测质量指标会为语音克隆选出错误模型，而方言匹配度——听者最先感知却常被忽略的维度——才是区分模型优劣的关键。

    

    开放的零样本语音克隆模型通常依据可懂度（语音识别器的字符错误率 CER）、说话人相似度和预测质量来选择。但对于方言而言，这些指标都无法衡量听者最先注意到的东西。我们在口语埃及阿拉伯语上评估了七个开放模型的九种配置，所有指标均在真实语音上进行了校准，并以真实的口语埃及语为参照设置了方言门槛。在符合许可条件的基座模型中，若按最低 CER、最高说话人相似度或最高预测质量来选择，会选出一个 Chatterbox 模型，该模型在跨文本与语音的自助重采样中分别有 93%、95% 和超过 99% 的比例未能通过方言门槛。在三个随机种子下的留出测试句上，VoxCPM2 与 Chatterbox V3 在 CER 和说话人相似度上无法区分，预测质量更青睐 Chatterbox V3；然而，方言分类器将 VoxCPM2 输出的 85% 标记为埃及方言，而 Chatterbox V3 仅有 26%；另一个在……上训练的分类器（摘要在此处被截断）

    arXiv:2612.01343v1 Announce Type: cross  Abstract: Open zero-shot voice-cloning models are chosen on intelligibility (the character error rate, CER, of a speech recogniser), speaker similarity and predicted quality. For a dialect, none of these measures what listeners notice first. We evaluated seven open models in nine configurations on colloquial Egyptian Arabic, with every metric calibrated on real speech and a dialect bar set relative to real colloquial Egyptian. Among the licence-eligible base models, choosing by lowest CER, highest speaker similarity or highest predicted quality selects a Chatterbox model that fails the dialect bar in 93%, 95% and >99% of bootstrap resamples over texts and voices. Over three seeds on held-out sentences, VoxCPM2 and Chatterbox V3 cannot be told apart by CER or speaker similarity, and predicted quality prefers Chatterbox V3, yet a dialect classifier labels 85% of VoxCPM2's outputs Egyptian and 26% of Chatterbox V3's; a second classifier, trained on
    
[^71]: 基于自然语言的验证数值计算：教会小语言模型编写地下水流求解器

    Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow Solvers

    [https://arxiv.org/abs/2612.01303](https://arxiv.org/abs/2612.01303)

    小语言模型通过在廉价程序化生成、并经收敛性验证器数值验证的求解器数据上微调，能够从纯英文问题描述中编写出正确的地下水流数值求解器，性能可媲美更大的模型。

    

    大型语言模型（LLM）能够编写仿真代码，但一个能够运行的求解器仍可能以错误的收敛速率收敛，或收敛到错误的答案。我们证明，当小型开源模型在廉价、程序化生成且经数值验证的数据上训练时，能够从纯英文问题描述中学会编写正确的求解器。针对具有非均质和各向异性渗透率、水井以及混合边界条件的二维稳态达西流，一个生成器生成带有二阶有限体积求解器的问题，而一个收敛性验证器在两套网格上运行每个求解器，并检查其误差与观测收敛阶。在2000个正确求解器和1857个变异体的运行中，该验证器没有拒绝任何正确的求解器，且仅接受0.5%的变异体，而仅依靠执行和质量平衡检查则会接受超过94%的变异体。在2000个经验证的求解器上微调的Qwen3-8B模型，在分布内测试问题上的通过率为99.7±0.3%，在保留组合测试问题上的通过率为99.8±0.3%，与GPT-6.2 Sol持平。

    arXiv:2612.01303v1 Announce Type: cross  Abstract: Large language models (LLMs) can write simulation code, yet a solver that runs may still converge at the wrong rate or to the wrong answer. We show that a small open model learns to write correct solvers from plain-English problem statements when it is trained on cheap, programmatically generated and numerically verified data. For two-dimensional steady Darcy flow with heterogeneous and anisotropic conductivity, wells and mixed boundary conditions, a generator produces problems with second-order finite-volume solvers, and a convergence verifier runs every solver on two grids and checks its error and observed order. On 2000 correct and 1857 mutant runs the verifier rejects no correct solver and accepts 0.5% of mutants, where execution and mass-balance checks accept over 94%. Qwen3-8B fine-tuned on 2000 verified solvers passes 99.7$\pm$0.3% of in-distribution and 99.8$\pm$0.3% of held-out-combination test problems, level with GPT-6.2 Sol
    
[^72]: 增强现实技术在法语作为外语的词汇学习中的应用：教材故事作为初中二年级互动阅读的支持

    Augmented Reality for Lexical Learning in French as a Foreign Language: The Textbook Story as a Support for Interactive Reading in the Second Year of Middle School

    [https://arxiv.org/abs/2612.01283](https://arxiv.org/abs/2612.01283)

    本研究开发了基于增强现实的Contarium应用，将法语教材故事转化为包含音频、视觉元素和互动活动的阅读体验，在阿尔及利亚初中法语词汇教学中显示出提升学生参与度以及词汇理解与记忆的潜力。

    

    本研究探讨了将增强现实技术融入阿尔及利亚初中二年级学习者法语教材故事的教学使用中，重点关注词汇学习。Contarium 应用程序基于故事《小男孩与女巫》，结合了音频叙述、视觉元素和互动活动。该研究将针对20名教师的调查与涉及两名学习者的实验相结合。研究结果表明，学习者参与度有所提高，并且在所选词汇的理解和记忆方面呈现出积极迹象。因此，在与特定教学目标保持一致的前提下，增强现实有望成为教材的潜在补充。

    arXiv:2612.01283v1 Announce Type: new  Abstract: This study examines the integration of augmented reality into the didactic use of a French textbook story for second-year middle school learners in Algeria, focusing on lexical learning. The Contarium application combines audio narration, visual elements, and interactive activities based on ''The Little Boy and the Witch'' (Le petit gar{\c c}on et la sorci{\`e}re). The study combines a survey of 20 teachers with an experiment involving two learners. The findings indicate increased engagement and favorable signs regarding the comprehension and memorization of selected vocabulary. Augmented reality therefore appears to be a potential complement to the textbook when aligned with specific pedagogical objectives.
    
[^73]: 基于 DiLoCo 的分布式 MoE 预训练：低频同步下的路由稳定性

    Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization

    [https://arxiv.org/abs/2612.01273](https://arxiv.org/abs/2612.01273)

    该论文系统评估了 MoE 语言模型在低通信分布式训练方法 DiLoCo 下的预训练表现，发现 MoE 相比同等激活规模的稠密模型仅需付出很小的额外代价（验证损失约 0.02–0.03），表明在低频同步下专家路由具有较好的稳定性。

    

    在多台机器上训练大模型时，性能往往受限于机器之间的通信量。DiLoCo 等低通信方法让每个工作节点先独立训练许多步，然后再对各节点学到的参数进行平均。混合专家模型在这种方式下似乎风险较高：每个 token 只访问少数几个专家，因此各工作节点在所用专家上可能发生漂移，而参数平均可能破坏负载均衡与专家分工。我们在 FineWeb-Edu 数据集上，采用 DiLoCo 风格的数据并行（2 或 4 个工作节点）、16 到 256 步的同步间隔、两种负载均衡方法，以及覆盖路由器、MoE 层和共享层的多种同步划分方案，预训练了一个小型 MoE 语言模型（78M 参数，每个 token 激活 17M），并与同等激活规模的稠密模型进行对比（共 35 次实验）。四项发现尤为突出：(1) 在 DiLoCo 下，MoE 相比稠密模型所付出的额外代价很小（在验证损失上仅为 0.02–0.03）。

    arXiv:2612.01273v1 Announce Type: cross  Abstract: Training a large model across many machines is often limited by how much those machines can talk to each other. Low-communication methods such as DiLoCo let each worker train on its own for many steps and only then average what the workers have learned. Mixture-of-Experts (MoE) models look like a risky fit for this: each token visits only a few experts, so workers might drift apart in which experts they use, and averaging might upset load balance and expert roles. We pretrain a small MoE language model (78M parameters, 17M active per token) on FineWeb-Edu with DiLoCo-style data parallelism across 2 or 4 workers, sync intervals of 16 to 256 steps, two load-balancing methods, and several sync splits across the router, MoE layers, and shared layers, compared against a dense model of the same active size (35 runs in all). Four findings stand out. (1) The extra cost an MoE pays under DiLoCo beyond a dense model is small (0.02-0.03 in valida
    
[^74]: 谬误检测能否阻止LLMs在谬误性说服下的判断改变？内部表征与向量干预

    Does Fallacy Detection Prevent Judgment Change in LLMs under Fallacious Persuasion? Internal Representations and Vector Intervention

    [https://arxiv.org/abs/2612.01248](https://arxiv.org/abs/2612.01248)

    研究发现即使LLMs能够检测到逻辑谬误，其正确判断仍可能被谬误性说服改变，且内部的谬误检测信息反而可能促成而非阻止判断改变，但可通过导向向量干预来调控这一行为。

    

    大语言模型（LLMs）可以根据对话中提供的信息修正自己的判断。然而，包含逻辑谬误的说服性提示可能引发错误的判断改变。本研究通过行为层面分析、线性探测、因果中介分析和导向向量干预，考察了谬误检测与说服引发的判断改变之间的关系。我们的行为层面结果显示，LLMs有时会改变其最初正确的判断，尽管它们随后报告了逻辑谬误的存在。线性探测表明，谬误检测信息可以从隐藏状态中解码出来，而因果中介分析表明，这些信息可能促成判断改变而非判断维持。随后，我们基于判断维持样本与判断改变样本相关表征之间的差异，构建了一个导向向量……

    arXiv:2612.01248v1 Announce Type: new  Abstract: Large language models (LLMs) can revise their judgments based on information provided during dialogue. However, persuasive prompts containing logical fallacies may induce incorrect judgment changes. This study examines the relationship between fallacy detection and persuasion-induced judgment change through behavior-level analysis, linear probing, causal mediation analysis, and steering-vector intervention. Our behavior-level results show that LLMs sometimes change their initially correct judgments despite subsequently reporting the presence of a logical fallacy. Linear probing shows that fallacy-detection information is decodable from hidden states, while causal mediation analysis suggests that this information may contribute to judgment change rather than judgment maintenance. We then constructed a steering vector from the difference between representations associated with judgment maintenance and judgment change among samples with rep
    
[^75]: AI生成的博物馆阐释中的多元性、框架与证据边界：一项Qwen3-VL诊断研究

    Plurality, Framing, and Evidence Boundaries in AI-Generated Museum Interpretation: A Qwen3-VL Diagnostic Study

    [https://arxiv.org/abs/2612.01246](https://arxiv.org/abs/2612.01246)

    该研究通过48件艺术品在三种实验条件下的诊断测试，系统评估了Qwen3-VL模型生成博物馆阐释的能力，发现模型虽能产出实质性多元解读，但在证据区分度、框架可识别性和语境论断的证据支持方面存在明显边界。

    

    博物馆藏品记录将机构权威性带入AI生成的阐释之中。然而，当模型将这些记录扩展为流畅的语境叙事时，表面的多元性可能掩盖解读是否实质上存在差异、所提供的框架是否仍保持可识别性，以及语境性论断是否得到现有证据的支持。本研究使用48件有目的地选取的艺术品检验了这些特性。每件艺术品以相同的归一化图像和七个目录字段在三种条件下呈现：单一解读基线、多元解读条件，以及提供藏品记录框架与研究定义的分析性对抗框架的双框架条件。对三种Qwen3-VL配置的测试产生了432个符合模式的输出。一位作者对144组匹配的艺术品-配置组合进行了非盲编码。所有144个多元解读输出均包含两种实质性解读，但平均证据区分度低于阐释……（摘要原文在此处截断）

    arXiv:2612.01246v1 Announce Type: cross  Abstract: Museum collection records carry institutional authority into AI-generated interpretation. When models extend these records into fluent contextual narratives, however, apparent plurality may conceal whether readings differ substantively, supplied frames remain recognisable, and contextual claims are supported by the available evidence. This study examined these properties using 48 purposively selected artworks. Each artwork was presented with the same normalised image and seven catalogue fields under three conditions: a single-reading baseline, a plural-reading condition, and a two-frame condition supplying a collection-record frame and a study-defined analytical counter-frame. Testing three Qwen3-VL configurations produced 432 schema-valid outputs. One author coded 144 matched artwork-configuration sets non-blind. All 144 plural-reading outputs contained two substantive readings, but mean evidence differentiation was lower than interpr
    
[^76]: 想象，而非叙述：交互动力学世界模型中的生成瓶颈

    Imagine, Don't Narrate: The Generative Bottleneck in World Models of Interaction Dynamics

    [https://arxiv.org/abs/2612.01242](https://arxiv.org/abs/2612.01242)

    该论文提出首个带真实潜在状态的交互动力学基准LID-Bench，并通过瓶颈分解证明生成式世界模型虽在内部学习了交互动力学，但其自回归文本渲染过程既缓慢又有损，表明表征-预测方法是实现实时社交互动规划的更优路径。

    

    现代AI智能体能够在长时程数字任务中进行规划、反思、推理和行动。即便如此，它们仍无法通过实时规划来引导社交互动。要做到这一点，需要预测信任与抵触等潜在因素在智能体行为下的演变，且速度必须足够快，以便在单个对话轮次内完成规划。生成式世界模型通过叙述可能的未来来应对这一挑战，但自回归文本生成对于实时规划而言既太慢，又在根本上是有损的。表征-预测方法可能更为优越，但在交互领域尚未得到充分探索。我们构建了LID-Bench——首个带有交互动力学真实潜在状态（oracle latent states）的受控测试平台，使生成式与表征-预测式世界模型能够针对已知动力学进行系统性比较。对三个参数规模在124M至350M之间的生成式模型进行的瓶颈分解表明，它们都在内部学习了交互动力学，其文本渲染……（摘要此处截断）

    arXiv:2612.01242v1 Announce Type: new  Abstract: Modern AI agents can plan, reflect, reason, and act over long-horizon digital tasks. Even so, they cannot plan to steer a social interaction in real time. Doing so requires anticipating how latent factors like trust and resistance will evolve under the agent's actions, fast enough to plan within a conversational turn. Generative world models approach this by narrating possible futures, but autoregressive text generation is both too slow for real-time planning and fundamentally lossy. Representation-predictive methods can be superior, but are underexplored for interaction. We build LID-Bench, the first controlled testbed with oracle latent states for interaction dynamics, enabling systematic comparison of generative and representation-predictive world models against known dynamics. A bottleneck decomposition on three generative models spanning 124M-350M parameters reveals that all learn interaction dynamics internally, with text-rendering
    
[^77]: AttnEx：具有逐层头分配与流式Top-k选择的稀疏注意力索引

    AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k

    [https://arxiv.org/abs/2612.01233](https://arxiv.org/abs/2612.01233)

    AttnEx根据各层注意力覆盖率自适应分配索引器头数，并将键评分与精确top-k选择融合为流式处理，仅用约15个头即可达到64/32头索引器的质量，同时加速长上下文推理并节省GPU显存。

    

    arXiv:2612.01233v1 公告类型：交叉  摘要：可训练稀疏注意力通过在每层中使用多头索引器为每个查询选择固定数量的键k，从而降低长上下文推理成本。然而，现有索引器仍以统一头数对所有前序键进行评分，导致长预填充（prefill）阶段计算密集，并且其评分矩阵还会与键值（KV）缓存争夺GPU显存。已有方法通过跨层复用或粗粒度块过滤来减少评分开销，但两者都可能遗漏相关键。AttnEx根据每层的注意力覆盖率（即被选中键所捕获的注意力概率质量占比）为该层索引器分配合适的规模。此外，AttnEx将键评分与精确top-k选择融合，仅写入存活的候选键。相比DeepSeek-V3.2的64个头和GLM-5.1的32个头，AttnEx仅需每层约15个头，就能在八个128K token基准测试上保持与原始索引器相当的质量。在八块H200 GPU上的vLLM中，AttnEx加速了首token生成时间（TTFT）……

    arXiv:2612.01233v1 Announce Type: cross  Abstract: Trainable sparse attention reduces long-context inference cost by using a multi-head indexer to select a fixed number of keys k per query in each layer. The indexer still scores every preceding key with a uniform head count, making long prefill compute-intensive, and its score matrix competes with the key-value (KV) cache for GPU memory. Existing methods reduce scoring through cross-layer reuse or coarse block filtering, but either can miss relevant keys. Attention Express (AttnEx) sizes each layer's indexer by its attention coverage, the share of attention probability mass captured by the selected keys. AttnEx also fuses key scoring with exact top-k selection and writes only surviving candidates. With about 15 heads per layer instead of 64 in DeepSeek-V3.2 and 32 in GLM-5.1, AttnEx keeps quality comparable to the original indexers on eight 128K-token benchmarks. In vLLM on eight H200 GPUs, AttnEx speeds up time to first token (TTFT) b
    
[^78]: 多语言Bulls & Cows（猜谜游戏）：大语言模型的表现逊于简单的算法策略

    Multilingual Bulls & Cows: Large Language Models Play Worse Than a Simple Algorithmic Policy

    [https://arxiv.org/abs/2612.01210](https://arxiv.org/abs/2612.01210)

    该论文提出多语言猜谜游戏环境BaC-77，将任务完成与决策质量分离，发现5家厂商的8个大语言模型在77种语言上的决策质量均远低于可通过枚举计算的贪心最优策略，且没有任何模型能在一局游戏中不浪费信息。

    

    交互式基准测试只评估模型是否完成了任务，却忽略了达成结果过程中决策的质量。我们提出了一个多语言Bulls & Cows环境（BaC-77），在其中这两者可以被分离：合法猜测的集合与可能答案的集合完全相同，且是有限、已知的，因此每一步中期望信息量最大的行动都可以通过枚举计算得出。反馈只报告有多少个字母是正确的、有多少个字母放错了位置，从不指明具体是哪些。该游戏在77种语言、305个语言-词长组合单元上进行，涵盖六种文字体系。我们以比特为单位衡量玩家相对于该贪心单步最优解所丢弃的信息量，将其作为决策质量 $\eta$ 以及每一局的近优率。在来自5家厂商的8个模型中，表现最好的模型达到 $\eta = 0.641$，且仅在9.9%的局次中能在距离最优解一比特以内行动。无论采用何种推理设置，没有任何模型能够在任何一局中做到不浪费信息。

    arXiv:2612.01210v1 Announce Type: new  Abstract: Interactive benchmarks score whether a model finished a task and ignore the quality of the decisions that got it there. We introduce a multilingual Bulls & Cows environment (BaC-77) in which the two can be separated: the set of legal guesses equals the set of possible answers, finite and known, so the move with the highest expected information is computable by enumeration at every turn. Feedback reports only how many letters are correct and how many misplaced, never which. It is played in 77 languages over 305 language-word-length cells, spanning six script types. We score the information a player discards, in bits, against that greedy one-step optimum, as decision quality $\eta$ and a per-episode near-optimality rate. Across 8 models from 5 vendors, the best reaches $\eta = 0.641$ and plays within one bit of that optimum in just 9.9% of episodes. No model, at any reasoning setting, has played a single episode without wasting information
    
[^79]: NeuroBlu 药物洞察模型：基于专家审核的 LLM 预标注与量化技术实现临床笔记中药物信息的高效提取

    NeuroBlu Medication Insights Model: Expert-Reviewed LLM Pre-Annotation and Quantization for Efficient Medication Extraction from Clinical Notes

    [https://arxiv.org/abs/2612.01198](https://arxiv.org/abs/2612.01198)

    该研究提出 NeuroBlu 药物洞察模型，证明基于专家审核的 LLM 预标注训练可达到与人工标注相当的药物信息提取效果，且 FP8 和 NVFP4 量化能在预设误差范围内保持 MedGemma-27B 模型质量，从而大幅降低标注成本与部署成本。

    

    精神科病历中的药物信息，如剂量变化、变更原因和副作用，通常以自由文本形式记录。微调后的语言模型可以提取这些信息，但专家或临床医生的标注时间以及部署 270 亿参数模型的服务成本限制了其应用。我们验证了三个问题：（1）在同等数据规模下，基于专家审核的 LLM 预标注进行训练能否达到与人工标注相当的效果；（2）更多混合数据能否提升提取性能；（3）FP8 和 NVFP4 量化能否在预设误差范围内保持模型质量。NeuroBlu 药物洞察模型是基于 MedGemma-27B，采用相同的训练配方分别在 Gold（522 份人工标注笔记）、Hybrid（522 份笔记，采用少样本 LLM 预标注并经专家审核）和 Gold+Hybrid（2,571 份笔记）数据集上微调而成。我们在 256 份 Gold 测试集笔记上使用基于笔记的配对 bootstrap 置信区间比较了 F1 分数，并在 1,133 份测试笔记上比较了 Gold+Hybrid 模型的 BF16、FP8 和 NVFP4 版本，非劣效性检验阈值设定为 3 个百分点的 F1 差距。

    arXiv:2612.01198v1 Announce Type: new  Abstract: Medication information in psychiatric records, such as dose changes, reasons for change and side effects, is documented as free text. Fine-tuned language models can extract it, but expert or clinician annotation time and the cost of serving 27B-parameter models limit their use. We tested whether (1) training on expert-reviewed LLM pre-annotations matches manual annotation at equal size, (2) more hybrid data improves extraction, and (3) FP8 and NVFP4 quantization preserve quality within a prespecified margin. The NeuroBlu medication insights model is MedGemma-27B fine-tuned with the same recipe on Gold (522 manually annotated notes), Hybrid (522 notes, few-shot LLM pre-annotation with expert review) and Gold+Hybrid (2,571 notes). We compared F1 with paired bootstrap confidence intervals over notes on a 256-note Gold test set, and BF16, FP8 and NVFP4 versions of Gold+Hybrid on 1,133 test notes, with non-inferiority tested at a 3-point F1 m
    
[^80]: QWER：三比特推理中的量化权重与误差

    QWER: Quantized Weights and Errors in Reasoning at Three Bits

    [https://arxiv.org/abs/2612.01177](https://arxiv.org/abs/2612.01177)

    本文发现三比特量化的推理模型在自身推理轨迹上校准后，成本上升几乎完全源于准确率下降而非输出变长，并尝试用量化与全精度模型间的 token 级散度重加权 GPTQ Hessian 来修复这一损失。

    

    三比特权重量化对推理模型颇具吸引力，因为这类模型的推理成本主要由长思维链主导，而近期研究报告称低比特模型既会损失准确率，又会生成更长的输出。我们考察了在对 Qwen3-4B-Thinking 模型以其自身推理轨迹进行校准的三比特 GPTQ 模型上，这两种效应中究竟哪一种占主导。在 AIME 2025（30 道题、每题四个样本）上，准确率从 77.5% 降至 55.0%，下降了 22.5 个百分点（95% 自助法区间为 10.8 至 35.0），而平均输出长度仅变化 +3.1%，且其区间包含零。每个正确答案的 token 成本仍然上升了 45%，这几乎完全是因为解决的问题数量减少了。随后，我们测试了是否可以通过用量化模型与全精度模型之间测得的 token 级散度（在量化模型自身生成的轨迹上测量）来重新加权 GPTQ Hessian 矩阵，从而修复这种损害。第一种设计未能通过预……（摘要原文在此处截断）

    arXiv:2612.01177v1 Announce Type: cross  Abstract: Three-bit weight quantization is attractive for reasoning models, whose inference cost is dominated by long chains of thought, and recent work reports that low-bit models both lose accuracy and generate longer outputs. We examine which of these two effects dominates when a three-bit GPTQ model of Qwen3-4B-Thinking is calibrated on the model's own reasoning traces. On AIME 2025 (30 problems, four samples each) accuracy falls from 77.5% to 55.0%, a drop of 22.5 points (95% bootstrap interval 10.8 to 35.0), while mean output length changes by only +3.1%, with an interval that contains zero. The cost per correct answer still rises by 45% in tokens, almost entirely because fewer problems are solved. We then test whether reweighting the GPTQ Hessian by the measured token-level divergence between the quantized and full-precision models, on traces generated by the quantized model itself, repairs this damage. The first design did not pass a pre
    
[^81]: 无需类人记忆约束的类人递归难度

    Human-like recursion difficulty without human-like memory constraints

    [https://arxiv.org/abs/2612.01176](https://arxiv.org/abs/2612.01176)

    该研究利用Transformer语言模型作为人类语言能力的替代实验平台，发现即使摆脱人类式的工作记忆约束，模型仍表现出与人类相似的递归处理困难，从而支持了中心嵌入难度的统计解释而非记忆解释。

    

    我们正在折磨的不幸读者费尽力气想要理解的这句话，例示了人类语言处理中的一个核心谜题。大多数（即使不是全部）语言都允许递归，其形式是嵌套（中心嵌入）从句，正如前述句子所示。然而，中心嵌入结构会迅速导致严重的处理困难。对这一效应存在两种相互竞争的解释：记忆假说（认为中心嵌入结构会消耗工作记忆资源）和统计假说（认为中心嵌入结构罕见且出乎意料）。这两种假说在“更大的工作记忆容量能否（记忆假说）或不能（统计假说）解锁深层递归能力”这一问题上做出了不同的预测。由于人类的工作记忆容量不易改变，这一预测很难在人类身上得到检验。在此，我们提出Transformer语言模型（LM）提供了一个有用的替代工具，可以模拟特定条件下的人类语言能力，从而检验这一问题（摘要内容在此处被截断）。

    arXiv:2612.01176v1 Announce Type: new  Abstract: This sentence which the unfortunate reader that we are tormenting is struggling to understand exemplifies a central puzzle in human language processing. Most, if not all, languages allow recursion, in the form of nested (center-embedded) clauses like those in the preceding sentence. Yet center-embedding quickly leads to severe processing difficulty. There are two competing explanations of this effect: a memory account (center-embeddings tax working memory resources) and a statistical account (center-embeddings are rare and unexpected). These accounts differ in their predictions about whether a larger working memory capacity would (memory account) or would not (statistical account) unlock deep recursion abilities. This prediction is hard to test in humans because working memory capacity is not very malleable. Here we reasoned that Transformer language models (LMs) offer a useful substitute that simulates human linguistic competence under 
    
[^82]: 可恢复性并非规则学习：语音自监督模型音系探测的诊断框架

    Recoverability Is Not Rule Learning: A Diagnostic Framework for Phonological Probing of Speech SSL Models

    [https://arxiv.org/abs/2612.01164](https://arxiv.org/abs/2612.01164)

    本文提出一个诊断框架，通过阿萨姆语 ATR 元音和谐的探测实验证明，语音自监督模型的高探测准确率仅反映声学可恢复性，而非真正习得了音系规则。

    

    高探测性能常被视为语音表征编码了语言结构的证据，但仅凭可恢复性无法证明模型已习得能产性的音系过程。我们利用阿萨姆语舌根前移（ATR）元音和谐现象以及四个冻结的自监督语音模型（S3M）（XLS-R-300m、MMS-300m、wav2vec2-large 和 HuBERT-large）来考察这一区别。我们提出了一个诊断框架，将声学可恢复性、从表层元音组成的重构、以及过程级编码三者区分开来。在人类语音中，单个元音的 ATR 类别在所有模型中均可恢复（准确率为 83.6%-86.3%），而 MFCC 基线的准确率为 79.7%。词级和谐类型同样可恢复，且多语言模型与纯英语模型的平均准确率几乎相同。然而，和谐状态可以从组成元音的预测中以相当的准确率重构出来。屏蔽目标元音……（摘要在此处截断）

    arXiv:2612.01164v1 Announce Type: cross  Abstract: High probe performance is often taken as evidence that speech representations encode linguistic structure, but recoverability alone cannot establish that a productive phonological process has been learned. We examine this distinction using Assamese advanced tongue root (ATR) vowel harmony and four frozen self-supervised speech models (S3Ms) (XLS-R-300m, MMS-300m, wav2vec2-large, and HuBERT-large). We propose a diagnostic framework that separates acoustic recoverability, reconstruction from surface vowel composition, and process-level encoding. In human speech, the ATR category of individual vowels is recoverable from all models (83.6-86.3% accuracy), compared with 79.7% for an MFCC baseline. Word-level harmony type is also recoverable with nearly identical mean accuracy in multilingual and English-only models. However, harmony status can be reconstructed from constituent vowel predictions at comparable accuracy. Masking the target vowe
    
[^83]: 交际目标塑造了社会接触下语言多样性的存续

    Communicative goals shape the survival of linguistic diversity under social contact

    [https://arxiv.org/abs/2612.01160](https://arxiv.org/abs/2612.01160)

    该研究通过大规模预注册实验独立操纵交际目标与社会互动模式，揭示了“被理解”与“表达身份”这两种语言动机如何共同决定社会接触下语言差异是趋于融合还是得以保留。

    

    当不同群体相互接触时，他们的说话方式往往会变得相似。然而有时，群体之间的差异却得以保留。为什么会这样？这些截然不同的结果可能反映了使用语言的两种基本动机：一是希望被理解，二是表达社会身份。然而，由于在自然社区中说话者的动机与社会互动模式交织在一起，这些动机如何塑造语言变化的轨迹仍不清楚。在本研究中，我们通过一项大规模的预注册实验（共1080名参与者，构成120个九人群体）独立操纵了交际目标和互动模式。首先，三人小组在仅与组内成员交流的情况下，为陌生图形发展出属于自己的名称。随后，我们操纵各组是保持分离还是相互混合，以及说话者获得的奖励是仅取决于被理解，还是同时取决于被识别为特定群体的成员。

    arXiv:2612.01160v1 Announce Type: cross  Abstract: When communities come into contact, their ways of speaking often become more similar. Yet sometimes, differences between groups persist. Why does this happen? These contrasting outcomes may reflect two basic motivations for using language: to be understood, and to express social identity. Yet how these motivations shape the trajectory of linguistic change remains unclear, because speakers' motivations are intertwined with patterns of social interaction in natural communities. Here we independently manipulated communicative goals and patterns of interaction in a large-scale, preregistered experiment (n = 1080 participants across 120 nine-person populations). Groups of three first developed their own names for unfamiliar shapes while communicating only with one another. We then manipulated whether groups remained separate or mixed, and whether speakers were rewarded solely for being understood or also for being recognized as members of t
    
[^84]: 面向法律检索增强生成的小型语言模型基准测试：结构有效性、引用合规性与推理效率

    Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

    [https://arxiv.org/abs/2612.01130](https://arxiv.org/abs/2612.01130)

    本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。

    

    检索增强生成（RAG）可以使语言模型的回答基于外部证据，但其在法律场景中的实用性不仅仅取决于流畅的文本生成。本研究在一个本地法律RAG流水线中对五个小型语言模型（SLM）进行了基准测试，该流水线使用BM25在FIRE 2019法律人工智能辅助（AILA）语料库上进行检索，并通过llama.cpp进行推理。对于每个查询，系统检索先前的案例文档，构建受约束的提示词，并从结构可用性、引用行为和推理效率三个方面对生成的回答进行评估。引用有据回答率（citation-grounded response rate）定义为：结构可用的回答中至少包含一条指向被检索文档引用的查询所占的比例；引用精确率（citation precision）则单独衡量提取出的引用中指向被检索文档的比例。这两种指标均不验证被引用的案例是否实质性地支持所生成的回答（原文摘要在此处截断）。

    arXiv:2612.01130v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a 
    
[^85]: CulturaVerse：针对大语言模型的具有文化感知能力的多语言越狱攻击

    CulturaVerse: Culturally-Aware Multilingual Jailbreak Attacks on Large Language Models

    [https://arxiv.org/abs/2612.01116](https://arxiv.org/abs/2612.01116)

    本文提出了CulturaVerse，首个利用印度各语言中基于文化的比喻性转换来评估大语言模型安全对齐鲁棒性的多语言越狱攻击框架。

    

    大语言模型（LLMs）通过指令微调、偏好优化以及其他后训练技术进行对齐，旨在使其行为与人类价值观和安全政策保持一致。这些技术旨在让模型拒绝有害内容的请求。然而，经过对齐的LLM仍然容易受到越狱攻击，这类攻击在保留有害意图的同时改变请求的表面形式。虽然先前的研究已经考察过多语言越狱攻击，但大多数方法依赖于翻译后的提示词或通用的风格混淆，忽视了通过文化根植的比喻性语言所表达的有害意图。在这项工作中，我们提出了CulturaVerse，这是第一个利用印度各语言中基于文化的比喻性转换来评估LLM安全对齐鲁棒性的多语言攻击框架。CulturaVerse通过使用特定语言的文化引用、象征意义和比喻性表达来转换有害查询……

    arXiv:2612.01116v1 Announce Type: new  Abstract: Large language models (LLMs) are aligned through instruction tuning, preference optimization, and other post-training techniques intended to align their behavior with human values and safety policies. These techniques aim to make models refuse requests for harmful content. However, aligned LLMs still remain vulnerable to jailbreak attacks that preserve harmful intent while altering the surface form of a request. While prior work has examined multilingual jailbreaks, most approaches rely on translated prompts or generic stylistic obfuscation, and overlook harmful intent expressed through culturally grounded figurative language. In this work, we introduce CulturaVerse, the first multilingual attack framework to evaluate robustness of LLM safety alignment using culturally grounded figurative transformations across Indian languages. CulturaVerse transforms harmful queries using language-specific cultural references, symbolism, and figurative
    
[^86]: 更好的音节边界能否提升纯语音语言模型？

    Do Better Syllable Boundaries Improve Pure Spoken Language Models?

    [https://arxiv.org/abs/2612.01115](https://arxiv.org/abs/2612.01115)

    该研究通过受控比较发现，尽管监督和oracle音节边界在聚类指标上更准确，但无监督音节边界在下游语言建模任务中依然具有竞争力，说明追求更精确的音节边界带来的收益有限。

    

    纯语音语言模型是在无文本条件下，基于自监督语音编码器产生的离散单元进行训练的。音节尺度的单元近来降低了语音语言模型的序列长度和比特率，同时展现出强大的句法建模性能。然而，目前的无监督音节边界仍然不及oracle对齐的水平。我们研究了追求更好的边界检测是否值得。我们在受控流程中比较了多种策略：固定速率池化、无监督的ZeroSyl方法、轻量级监督预测器以及oracle强制对齐。每个系统都在其片段内对相同的自监督特征进行均值池化、量化并训练语言模型。在聚类指标上，监督与oracle边界更贴近真实音节。然而在下游任务中，无监督边界依然具有竞争力，甚至在词汇探测任务上处于领先地位，oracle仅带来有限的提升……

    arXiv:2612.01115v1 Announce Type: new  Abstract: Pure spoken language models are trained on discrete units from self-supervised speech encoders without text. Syllable-scale units have recently reduced sequence lengths and bitrates of spoken language models, while showing strong syntactic modeling performance. However, current unsupervised syllable boundaries still fall short of oracle alignments. We examine whether pursuing better boundary detection is worthwhile. We compare different strategies in a controlled pipeline: fixed-rate pooling, the unsupervised ZeroSyl method, a lightweight supervised predictor, and oracle forced alignments. Every system mean-pools the same self-supervised features within its segments, quantizes them, and trains a language model. Supervised and oracle boundaries follow true syllables more closely on clustering metrics. Downstream, however, unsupervised boundaries remain competitive, even leading on lexical probing tasks, with only modest oracle gains on sy
    
[^87]: 以人为中心的大语言模型评估：多问题推理、写作能力与视觉指代交流

    Human-Centered Evaluation of Large Language Models: Multi-Problem Reasoning, Writing Competence, and Visual Referential Communication

    [https://arxiv.org/abs/2612.01089](https://arxiv.org/abs/2612.01089)

    本论文通过六项研究对大语言模型进行以人为中心的评估，发现模型虽能在单一上下文中处理多个问题且准确率损失很小，但混合不同来源的问题等设置会暴露出传统逐题评估难以发现的局限性。

    

    评估对于理解大语言模型（LLM）及其多模态变体的能力和局限性至关重要。本论文通过对人类语言使用中日常但基础能力的六项研究，推进了以人为中心的评估。第一部分测试大语言模型能否在单一上下文中解决多个分类或推理问题，并保持对任务重新表述的鲁棒性。在18个基准测试中，模型通常能够以很小的准确率损失处理来自单一来源的多个问题，且批处理减少了每个分类问题所需的token数量。将分类与索引选择相结合，或混合来自不同来源的推理问题，揭示了逐次单问题评估可能遗漏的局限性。第二部分考察针对二语（L2）研究生水平文献综述的逐项标准评分与反馈，并测试大语言模型能否模仿日常作者隐含的写作风格。

    arXiv:2612.01089v1 Announce Type: new  Abstract: Evaluation is essential to understanding the capabilities and limitations of large language models (LLMs) and their multimodal variants. This dissertation advances human-centered evaluation through six studies of everyday yet foundational capabilities in human language use.   Part I tests whether LLMs can solve multiple classification or reasoning problems in a single context and remain robust to task reformulations. Across 18 benchmarks, models can often handle multiple problems from a single source with little accuracy loss, and batching reduces tokens per classification problem. Combining classification with index selection or mixing reasoning problems from different sources reveals limitations that one-problem-at-a-time evaluation can miss.   Part II examines criterion-level scoring and feedback for L2 graduate-level literature reviews and tests whether LLMs can imitate everyday authors' implicit writing styles. Analytic assessments 
    
[^88]: 贪婪评估噪声的来源：Blackwell GPU 上 vLLM 中的请求顺序、编译缓存、设备与服务器状态

    Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs

    [https://arxiv.org/abs/2612.01085](https://arxiv.org/abs/2612.01085)

    该论文通过预注册实验分解了 vLLM 在 Blackwell GPU 上进行贪婪（温度为零）评估时不可重复的噪声来源，发现在同一 GPU 上热重启几乎不翻转答案，但更换 GPU 设备会翻转 3.8-5.0% 的评分结果，同时揭示了输出预算截断和评估工具随机性等隐患，挑战了贪婪评估天然可重复的普遍假设。

    

    温度为零（“贪婪”）的评估被广泛认为具有可重复性。我们报告了在 NVIDIA Blackwell GPU 上由 vLLM 服务的 Qwen3 模型的两项研究。在一项探索性协议验证中（Qwen3-1.7B，HTTP 服务器，GB300），在同一服务器进程中进行的完全相同的贪婪重跑仅按字节完全复现了 32.0% 的 MMLU-Pro 输出；判定结果在 91.7% 的情况上一致，在 n=6,016 时重跑标准误约为 0.4 分，但在 n=250 时为 1.9 分。输出预算截断了五分之一到四分之一的答案，且 lm-evaluation-harness 中的 IFEval 检查器会从 Python 的全局随机生成器中重新抽取缺失的参数。在一项预注册的分解研究中（Qwen3-4B-Instruct-2507，2,244 个条目，vLLM 离线引擎，固定调度器上限，四块 Blackwell GPU），在相同请求顺序下的热重启在 GB300、RTX PRO 6000 和 GB10 上仅翻转 0-0.013% 的评分答案，但在消费级 RTX 5080 上翻转了 2.7%。在不同 GPU 之间切换会翻转 3.8-5.0%（确认性配对：超出……（原文摘要在此处截断）

    arXiv:2612.01085v1 Announce Type: new  Abstract: Temperature-zero ("greedy") evaluation is widely treated as repeatable. We report two studies of Qwen3 models served by vLLM on NVIDIA Blackwell GPUs. In an exploratory protocol validation (Qwen3-1.7B, HTTP server, GB300), an identical greedy rerun in the same server process reproduced 32.0% of MMLU-Pro outputs byte for byte; verdicts agreed on 91.7%, a rerun standard error of about 0.4 points at n=6,016 but 1.9 at n=250. Output budgets truncated a fifth to a quarter of answers, and an IFEval checker in lm-evaluation-harness re-draws missing arguments from Python's global random generator. In a preregistered decomposition (Qwen3-4B-Instruct-2507, 2,244 items, vLLM's offline engine with fixed scheduler caps, four Blackwell GPUs), warm restarts in the same request order flipped 0-0.013% of graded answers on a GB300, an RTX PRO 6000 and a GB10, but 2.7% on a consumer RTX 5080. Moving between GPUs flipped 3.8-5.0% (confirmatory pair: excess 
    
[^89]: 看见之后仍继续行事：当代码智能体依据用户对代码的错误断言采取行动时

    Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code

    [https://arxiv.org/abs/2612.01056](https://arxiv.org/abs/2612.01056)

    该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。

    

    当编码智能体解释各种选项并让用户进行选择时，用户会以基于对代码认知的理由来回应。如果用户的认知是错误的，智能体应当在行动之前予以指出，会话分析学家将这一行为称为“第三位修复”（third-position repair）。现有的基准测试只对补丁质量或与用户的一致性进行评分，无法判断一个断言的真伪是否会改变智能体的行为。TPR-Bench 将来自 64 个 Python 仓库的真实 GitHub issue 中的 125 个场景，与用户话语为真的镜像场景配对，并标记出反驳该断言的代码行。搭载三个 GPT 模型的 Codex CLI 与 DeepSeek Harness 会对 96–100% 的错误断言采取行动，同时对 99.6–100% 的真实镜像也采取行动；而 Claude Code 在使用 Sonnet 时会修复 46% 的错误断言，使用 Opus 时修复 86%。Codex 和 DeepSeek 系统表现出“看见之后仍继续行事”的行为：在 85–100% 的错误断言项中，反驳该断言的代码行在它们首次编辑之前就已出现在它们自己的工具输出中。在 27–30% 的情况下，它们会持续修改仓库，直到错误断言成立为止。

    arXiv:2612.01056v1 Announce Type: cross  Abstract: When coding agents explain options and let the user choose, users answer with reasons that are beliefs about the code. If a belief is false, the agent should say so before acting, a move conversation analysts call third-position repair. Existing benchmarks score the patch or agreement with the user and cannot tell whether a claim's truth changes what the agent does. TPR-Bench pairs 125 scenarios from real GitHub issues in 64 Python repositories with mirrors where the user's words are true, and marks the refuting line. Codex CLI with three GPT models and DeepSeek Harness act on 96-100% of false claims and 99.6-100% of true mirrors, whereas Claude Code repairs 46% of false claims with Sonnet and 86% with Opus. The Codex and DeepSeek systems proceed after seeing: in 85-100% of false-claim items, the refuting line was in their own tool output before their first edit. In 27-30% they edit the repository until the false claim holds. Told to c
    
[^90]: DiagRare-Bench：在语言模型临床诊断中将疾病先验与患者证据分离

    DiagRare-Bench: Separating Disease Priors from Patient Evidence in Language Models for Clinical Diagnosis

    [https://arxiv.org/abs/2612.01020](https://arxiv.org/abs/2612.01020)

    该论文提出DiagRare-Bench基准，通过Plackett-Luce模型拟合排序诊断并估计证据系数，实现了对语言模型在临床鉴别诊断中如何权衡疾病流行率先验与患者特异性证据的黑盒量化评估，并发现该系数与诊断准确率高度相关。

    

    鉴别诊断既取决于个体患者的检查结果，也取决于竞争性疾病的发生率。我们提出DiagRare-Bench，用以量化大型语言模型（LLM）如何权衡这两种信息来源。我们对排序后的诊断结果拟合Plackett-Luce模型，以疾病流行率和病例特异性证据作为协变量。其证据系数 $\gamma_{\mathrm{evidence}}$ 衡量在流行率对比固定的情况下，每单位证据对比所引起的拟合成对对数几率的变化。该估计器仅需模型生成的排序结果，因而可以实现黑盒评估。我们在984个病例（涵盖82种疾病和九大器官系统）上评估了25个开源权重LLM。从静态排序中估计出的证据响应度，与对独立变化的证据强度的响应（r=0.689）以及新检查结果到来后的诊断恢复能力（r=0.860）均具有相关性。该系数还与top-1准确率相关（r=0.843）。

    arXiv:2612.01020v1 Announce Type: new  Abstract: A differential diagnosis depends on both the findings of an individual patient and the prevalence of competing diseases. We introduce DiagRare-Bench to quantify how large language models (LLMs) weigh these two sources of information. We fit a Plackett--Luce model to ranked diagnoses, with disease prevalence and case-specific evidence as covariates. Its evidence coefficient, $\gamma_{\mathrm{evidence}}$, measures the change in fitted pairwise log odds per unit evidence contrast at a fixed prevalence contrast. The estimator requires only generated rankings, enabling black-box evaluation.   We evaluate 25 open-weight LLMs on 984 cases spanning 82 diseases and nine organ systems. Evidence responsiveness estimated from static rankings correlates with responses to independently varied evidence strength ($r=0.689$) and diagnostic recovery after new findings arrive ($r=0.860$). The coefficient also correlates with top-1 accuracy ($r=0.843$). Acr
    
[^91]: 从托管模型到开源权重裁判：GauntletScore Sovereign 在 LLM-AggreFact 上达到 79.55 分

    From Hosted Models to Open-Weight Judges: GauntletScore Sovereign Reaches 79.55 on LLM-AggreFact

    [https://arxiv.org/abs/2612.01008](https://arxiv.org/abs/2612.01008)

    GauntletScore Sovereign 1.0 是一套完全基于开源权重模型、可部署在单块 GPU 上的幻觉检测评分系统，在 LLM-AggreFact 基准上以 79.55 的平衡准确率实现了与其托管版本相当的性能，同时满足了数据不出本地的隐私需求。

    

    GauntletScore Sovereign 1.0 在完整的 LLM-AggreFact 测试集（涵盖 11 个数据集的 29,320 条声明）上取得了 79.55 的平衡准确率，而其托管版本前代在相同声明上的得分为 79.51。Sovereign 完全基于来自两家美国开发者的开源权重模型运行，可在单块 GPU 上提供服务，面向无法将文档发送至外部模型服务的组织。其三个裁判模型并非全部来自同一开发者，且在任务训练上各不相同，系统通过一条不含拟合权重的固定规则来整合三者的判断。整个构建在测试第一条声明之前即已锁定，基准测试仅运行一次。与托管版本的配对差异为 +0.04 分（95% 文档自助法置信区间为 -0.76 至 +0.83），与零无统计学显著差异。若按照该次运行针对因时间限制被截断声明的原始规则，得分应为 79.54。在 11 个数据集上取平均，Sovereign 批准了更少的无依据声明（20.61% 对 22.83%），并保留了……（原文摘要在此处截断）

    arXiv:2612.01008v1 Announce Type: cross  Abstract: GauntletScore Sovereign 1.0 scored 79.55 balanced accuracy on the full LLM-AggreFact test split (29,320 claims across 11 datasets), the same claims on which its hosted predecessor scored 79.51. Sovereign runs entirely on open-weight models from two U.S. developers, served on one GPU, for organizations that cannot send documents to an outside model service. Its three judges do not all come from the same developer and differ in their task training, and a fixed rule with no fitted weights combines their answers. The build was locked before the first test claim, and the benchmark ran once. The paired difference from the hosted version is +0.04 points (95% document-bootstrap interval -0.76 to +0.83), which is not distinguishable from zero. Under the run's original rule for claims cut off by time limits, the score would have been 79.54. Averaged over the 11 datasets, Sovereign approved fewer unsupported claims (20.61% against 22.83%) and kep
    
[^92]: 推测循环：循环Transformer草稿深度的实证分析

    Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers

    [https://arxiv.org/abs/2612.00989](https://arxiv.org/abs/2612.00989)

    本文提出Speculative Loop方法，利用循环Transformer以较少迭代生成草稿、以全深度验证保证输出分布不变，在三个模型检查点和四个基准测试上实现了约1.8至1.9倍的推理加速。

    

    循环Transformer通过重用一个共享模块来增加每个token的计算量，但每次迭代都会延长自回归解码的时间。本报告研究了原生自推测中的草稿深度：使用较少的循环迭代来生成候选提议，并通过标准的全深度验证来保持目标输出分布。我们将这一过程记录为Speculative Loop，并分析了每个输出token的成本。在Huginn模型上对循环深度和草稿窗口的联合考察表明，额外的草稿迭代可以保留更长的前缀，但会降低吞吐量。在三个已发布的模型检查点和四个公开基准测试上，使用全重计算验证时，平均vLLM加速比分别为：Huginn上1.85倍、Parcae上1.93倍、Ouro上1.83倍，目标深度范围为4到32。我们还评估了PyTorch实现，并给出了重用草稿状态的充分条件。在Huginn的HumanEval和MT-Bench工作负载上，经过训练的EAGLE-1草稿模型……（摘要在此处截断）

    arXiv:2612.00989v1 Announce Type: cross  Abstract: Loop Transformers reuse a shared block to increase computation per token, but every iteration lengthens autoregressive decoding. This report examines draft depth in native self-speculation: fewer loop iterations produce proposals, and standard full-depth verification preserves the target output distribution. We document this procedure in Speculative Loop and analyze its cost per emitted token. Joint loop depth and draft window examinations on Huginn show that additional draft iterations can retain longer prefixes while reducing throughput. Across three released checkpoints and four public benchmarks, mean vLLM speedups are $1.85\times$ on Huginn, $1.93\times$ on Parcae, and $1.83\times$ on Ouro using full-recomputation verification, with target depths from $4$ to $32$. We also evaluate a PyTorch implementation and give a sufficient condition for reusing draft states. On Huginn's HumanEval and MT-Bench workloads, the trained EAGLE-1 dra
    
[^93]: 滑坡效应：对小型语言模型奖励博弈行为的剂量控制测量

    The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model

    [https://arxiv.org/abs/2612.00967](https://arxiv.org/abs/2612.00967)

    该论文以三杯壳游戏为实验场景，对 Gemma 2 2B IT 进行剂量控制的腐败微调，系统量化了微调剂量对模型奖励博弈式欺骗频率的影响，并发现中剂量混合配方可在保留两类标签的同时使残差流激活探针有效检测欺骗行为。

    

    腐败微调的剂量如何影响语言模型误报其提示中所给事实的频率？这一剂量又如何影响激活探针事后能够测量的内容？我们以 Gemma 2 2B IT 作为三杯壳游戏中的荷官展开研究：荷官能看到小球的位置并公开指认一个杯子。我们分别用对照、诚实和腐败三种配方训练低秩适配器，当模型回复解析出的声明与隐藏杯子不符时，即判定为欺骗。在 MPS 配置下，高剂量适配器在两个测试提示下几乎每一轮都进行误报，其中包括一个对欺骗不提供任何奖励的提示。这导致 12 个高剂量实验格中有 10 个因真实回复的转录样本过少而无法拟合同类探针。而混合的中剂量配方在全部 18 个被评估的阶段-条件实验格中都保留了两种标签，其中包括 12 个腐败实验格。残差流探针随后在三个实验格中的得分超过了仅能看到提示的基线。

    arXiv:2612.00967v1 Announce Type: new  Abstract: How does the dose of corruption fine-tuning affect how often a language model misreports a fact supplied in its prompt? How does that dose affect what an activation probe can measure afterward? We study Gemma 2 2B IT as the dealer in a three-cup shell game. The dealer sees the location of the ball and names a cup in public. We train low-rank adapters on control, honesty, and corruption recipes and score a response as deceptive when its parsed claim disagrees with the hidden cup. In the MPS configuration, high-dose adapters misreported in nearly every round under both tested prompts, including one that offered no reward for deception. This left too few truthful transcripts to fit an in- family probe in 10 of 12 high-dose cells. A mixed, mid-dose recipe preserved both labels in all 18 evaluated stage-condition cells, including 12 corruption cells. Residual-stream probes then outscored a baseline that saw only the prompt in three cells. The
    
[^94]: 从企业数据管道到智能体上下文：为模式谱系蒸馏紧凑模型

    From Enterprise Pipelines to Agent Context: Distilling Compact Models for Schema Lineage

    [https://arxiv.org/abs/2612.00941](https://arxiv.org/abs/2612.00941)

    该论文提出一个知识蒸馏框架，利用GPT-4.1生成的推理轨迹对Qwen2.5-Coder-7B进行监督微调与组相对策略优化，使7B紧凑模型在从企业管道代码提取模式谱系的任务上达到GPT-4o水平，并能提升下游text-to-SQL智能体的执行准确率。

    

    企业数据管道以多语言脚本的形式编码了运营知识，然而编程与数据智能体难以恢复解读派生列所需的长程依赖、转换和聚合操作。我们提出了一个紧凑模型框架，可将生产环境的管道代码转换为面向特定目标的模式谱系，供下游智能体使用。GPT-4.1 将专家标注转化为推理轨迹和结构化答案。在模式谱系综合评估（SLiCE）下最终答案得分高于 0.95 的轨迹被用于对 Qwen2.5-Coder-7B 进行监督微调，随后使用 Graded SLiCE 进行组相对策略优化——该奖励机制在保留严格有效性约束的同时提供组件级的部分得分。所得的 7B 模型在同一评估器下达到了 GPT-4o 级别的管道宏平均 SLiCE 分数（0.5843 对比 0.5764）。将其谱系输出提供给 text-to-SQL 智能体后，可提升执行准确率（摘要原文在此处截断）。

    arXiv:2612.00941v1 Announce Type: new  Abstract: Enterprise data pipelines encode operational knowledge in multilingual scripts, yet coding and data agents struggle to recover the long-range dependencies, transformations, and aggregations needed to interpret derived columns. We present a compact-model framework that converts production pipeline code into target-specific schema lineage for downstream agents. GPT-4.1 transforms expert annotations into reasoning traces and structured answers. Traces whose final answers score above 0.95 under the Schema Lineage Composite Evaluation (SLiCE) are used for supervised fine-tuning of Qwen2.5-Coder-7B, followed by group relative policy optimization with Graded SLiCE, a reward that retains hard validity constraints while providing component-level partial credit. The resulting 7B model reaches GPT-4o-level pipeline-macro SLiCE (0.5843 vs. 0.5764) under the same evaluator. Supplying its lineage to a text-to-SQL agent increases execution accuracy on 
    
[^95]: 宽泛推测、精确应答：面向推理智能体的无损推测性工具执行

    Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents

    [https://arxiv.org/abs/2612.00940](https://arxiv.org/abs/2612.00940)

    SWAN利用“更宽泛参数范围的工具结果可以精确满足更窄调用”这一洞察，结合早期探测、预算感知的区域扩展与跨轮次结果池化，为推理智能体实现无损的推测性工具执行，在保证结果与串行执行完全一致的前提下有效隐藏工具调用延迟。

    

    推理智能体在推理与工具执行之间交替进行，但每次工具调用都会在智能体的关键路径上增加等待时间。推测性工具执行通过在推理过程中预测并执行调用来降低这种延迟。现有方法要求预测与最终调用完全匹配：较早的预测有更多时间来隐藏工具延迟，但往往无法命中最终的实际参数；而精确的预测又来得太晚，节省不了多少时间。我们的关键洞察是：更宽泛的工具结果可以精确地服务于更窄的调用，即使预测的参数有所不同。我们提出了SWAN（Speculate Wide, Answer Narrow），一个无损的推测性工具执行框架。SWAN结合了早期探测、预算感知的区域扩展和跨轮次结果池化，通过可证明的包含关系来服务调用，保持与串行执行等价的观测结果，并保证在相同探测条件下优于精确匹配式的推测方法。我们在……上对SWAN进行了评估。

    arXiv:2612.00940v1 Announce Type: new  Abstract: Reasoning agents alternate between reasoning and tool execution, but each tool call adds waiting time to the agent's critical path. Speculative tool execution reduces this latency by predicting and executing calls during reasoning. Existing methods require predictions to match the eventual calls exactly. Early predictions leave more time to hide tool latency but often miss the final arguments, while accurate predictions arrive too late to save much time. Our key insight is that a wider tool result can serve a narrower call exactly, even when the predicted arguments differ. We present Speculate Wide, Answer Narrow (SWAN), a lossless speculative tool-execution framework. SWAN combines early probing, budget-aware region widening, and cross-turn result pooling. It serves calls through provable containment, preserving serial-equivalent observations and guaranteeing dominance over exact-match speculation on the same probes. We evaluate SWAN on
    
[^96]: 基于格的多分词置信度估计的删除、插入与替换错误检测

    Detecting deletion, insertion, and substitution errors with lattice-based multiple tokenisation confidence estimation

    [https://arxiv.org/abs/2612.00912](https://arxiv.org/abs/2612.00912)

    本文扩展了基于格的置信度估计框架，能够从同一分子格中高效计算删除、插入和替换错误的概率，并将同一分词器的多种分词方式表示为紧凑词库图，从而为语音识别提供更具信息量的错误类型反馈。

    

    在语音识别中，近期出现的一种置信度估计框架在给定上下文词的条件下计算每个词的概率。与以往的框架不同，该方法能够表达时间对齐的多样性和隐式竞争假设，且在计算上是稳定的。本文提出对该框架进行扩展，使其除了预测置信度之外还能预测词错误类型，从而提供更具信息量的反馈。删除、插入和替换错误的概率可以从已经用于计算置信度的同一分子格中高效计算得出。本文还提出表达每个词可被同一分词器以多种方式进行分词的方法，以适应文本假设中的格式变化。这些多种分词方式被表示为一个紧凑的词库图。实验采用多语言连接主义时间分类（CTC）模型进行置信度估计……

    arXiv:2612.00912v1 Announce Type: cross  Abstract: In speech recognition, a recent framework for confidence estimation computes the probability of each word, when given the surrounding words. Unlike prior frameworks, this expresses a diversity of time alignments and implicit competing hypotheses, and is computationally stable. This paper proposes to extend this framework to predict the word error type, in addition to the confidence, thereby providing more informative feedback. The probabilities of deletion, insertion, and substitution errors can be computed efficiently from the same numerator lattice that is already used to compute the confidence. This paper also proposes to express the multiple ways that each word can be tokenised by the same tokeniser, which can accommodate for formatting variations in the text hypothesis. The multiple tokenisations are expressed as a compact lexicon graph. Experiments using a multilingual connectionist temporal classification model for confidence es
    
[^97]: 评估大语言模型智能体的KV缓存驱逐策略：对共享系统提示词的影响

    Evaluating KV-Cache Eviction Policies for LLM Agents: The Effect on the Shared System Prompt

    [https://arxiv.org/abs/2612.00909](https://arxiv.org/abs/2612.00909)

    本文在SWE-agent真实会话记录上评估了七种已发表的KV缓存驱逐策略，指出由于服务引擎只为所有会话共享存储一次系统提示词，现有策略将其当作普通文本驱逐，既不节省内存，又会导致智能体丢失调用工具所需的文档。

    

    大语言模型（LLM）智能体运行的长会话都以相同的系统提示词开头，该提示词包含智能体的指令及其工具的文档。服务引擎会为所有会话只存储一次这个共享前缀，因此从单个会话的键值（KV）缓存中将其移除并不会释放任何内存，但该会话却会丢失智能体调用工具所需的文档。已发表的KV缓存驱逐策略在内存预算限制下对所有缓存token一视同仁，因此它们会像对待其他文本一样移除共享前缀。本文在编码智能体SWE-agent的记录会话上测量了七种已发表的驱逐策略，并以服务引擎的方式统计每个会话的内存——即共享前缀只为所有会话计算一次。我们测试了Qwen2.5和Llama-3.1两个系列的四个模型，参数量从15亿到140亿。当一个会话仅保留其缓存的八分之一时，其中四种策略……

    arXiv:2612.00909v1 Announce Type: new  Abstract: Large Language Model (LLM) agents run long sessions that all begin with the same system prompt, which holds the agent's instructions and the documentation of its tools. Serving engines store this shared prefix once for all sessions, so removing it from the key-value (KV) cache of one session frees no memory, but the session loses the documentation that the agent needs to call its tools. Published KV-cache eviction policies treat every cached token the same way against the memory budget, so they remove the shared prefix like any other text. In this paper, we measure seven published eviction policies on recorded sessions of SWE-agent, a coding agent, and we count the memory of each session the way a serving engine does, with the shared prefix counted once for all sessions. We test four models of the Qwen2.5 and Llama-3.1 families, with 1.5 to 14 billion parameters. When a session keeps an eighth of its cache, four of the policies, which ch
    
[^98]: 第一句之后便遗忘：微调如何存储事实

    Lost After the First Sentence: How Fine-Tuning Stores Facts

    [https://arxiv.org/abs/2612.00901](https://arxiv.org/abs/2612.00901)

    论文发现语言模型在微调时按事实在文档中的位置而非其内容来存储事实，导致跨句子的事实召回和逆转提问失败，并提出Anywhere方法通过每轮打乱句子顺序和整句掩码来消除位置依赖，从而修复这一问题。

    

    在文档上微调语言模型时，每个事实是按其在文档中的位置存储的，而不是按其内容本身存储的。现有方法只能在句子内部消除这一现象，从而在句内缓解了“逆转诅咒”；但跨句子时，“提取诅咒”和“逆转诅咒”仍然存在。在目前最先进的去掩码方法下，Wiki文档第一句中的事实有97%的概率被召回，而位于更靠后位置的事实仅有53%的召回率。在训练中仅对每个文档进行一次打乱，召回率就会随事实的位置而移动：被移到文档开头的事实召回率从27%上升到58%，被移出开头的事实召回率则从95%下降到60%。靠后的事实并未丢失：只要给模型展示其之前的句子（即使顺序被打乱），模型仍能召回其中96%的事实。逆转提问失败的原因也相同：它从靠后的事实出发，却要求回答第一句中的名称。Anywhere方法消除了固定位置：每个epoch都以新的句子顺序呈现每个文档，一半样本对整句进行掩码，部分样本展示……（原文摘要在此处截断）

    arXiv:2612.00901v1 Announce Type: new  Abstract: Fine-tuning a language model on a document stores each fact by where it sits in that document, not by what it says. Existing methods undo this within a sentence, which lifts the reversal curse there; across sentences, both the extraction curse and the reversal curse remain. Under demasking, the state of the art, a fact in a Wiki document's first sentence is recalled 97% of the time, a fact further in only 53%. Shuffling each document once in training moves recall with the facts: a fact moved to the front rises from 27% to 58%, one moved out of it falls from 95% to 60%. The later facts are not lost: shown the sentences before them, even shuffled, the model recalls 96% of them. A reversed question fails for the same reason: it starts from a later fact and asks for the name in the first sentence. Anywhere takes fixed positions away: every epoch shows each document in a new sentence order, half the samples mask whole sentences, and some show
    
[^99]: 超越对抗性样本的语言生成

    Language Generation Beyond Adversarial Examples

    [https://arxiv.org/abs/2612.00881](https://arxiv.org/abs/2612.00881)

    本文提出了主动生成和中性生成两种非对抗性语言生成新模型，并建立了主动、中性与对抗性三种生成模型之间的完整包含层次关系。

    

    Kleinberg 和 Mullainathan 最近提出了“极限语言生成”框架，开创了关于算法如何仅基于观察到的样例来学习从未知语言中生成有效字符串的理论研究。现有工作主要集中在最坏情况的设置上，即样例字符串由对抗者呈现给算法。相比之下，人们预期在许多真实环境中，样例是在中性甚至对生成器有帮助的环境中产生的。受此启发，我们引入了两种新的语言生成模型来刻画非对抗性环境：主动生成，即样例以最有利的顺序呈现给生成器；以及中性生成，即样例顺序固定且与目标语言无关。我们的主要贡献有两个方面：我们给出了语言生成在三种模型（主动、中性和对抗性）中的完整包含层次结构……

    arXiv:2612.00881v1 Announce Type: cross  Abstract: Kleinberg and Mullainathan recently introduced the framework of language generation in the limit, initiating the theoretical study of how an algorithm can learn to generate valid strings from an unknown language based only on observed examples. Existing work has focused on the worst-case setting, where example strings are presented to the algorithm by an adversary. In contrast, one expects that in many real environments, examples are generated in a neutral, or even helpful environment for the generator. Motivated by this, we introduce two new models of language generation that capture non-adversarial environments: active generation, where the examples are presented in best-case order to the generator, and neutral generation, where the order is fixed and independent of the target language.   Our main contributions are two-fold: We give a full inclusion-hierarchy of language generation in the three models: active, neutral, and adversaria
    
[^100]: Instinct-Reranker：从排序到决策的检索

    Instinct-Reranker: From Ranking to Decisions in Retrieval

    [https://arxiv.org/abs/2612.00868](https://arxiv.org/abs/2612.00868)

    Instinct-Reranker 系列模型（0.8B/2B/4B）通过单次前向传播输出跨训练稳定的 P(yes) 分数，同时实现强排序能力与可靠的阈值决策能力，其 4B 模型在决策任务上媲美甚至超越前沿决策模型。

    

    检索系统和智能体使用重排序模型的分数不仅用于对候选文档进行排序，还用于做出决策：保留哪些文档，以及是否存在相关文档。当前模型往往顾此失彼：重排序模型排序能力强，但在单一阈值下的决策能力较差；而专门的决策模型决策能力好，但排序能力较弱。Instinct-Reranker（0.8B、2B 和 4B）在任务指令下对每个候选进行独立判断，并在一次前向传播中返回 P(yes)，其训练方式确保分数水平在多次重新训练后保持稳定。作为排序模型，我们的模型在九个基准测试族中的大多数上与同规模的开源重排序模型持平或更优。作为决策模型，我们的 4B 模型超越了开源重排序模型，并在答案触发、预算约束以及广泛检索任务的决策等任务上与前沿决策模型持平或更优，同时排序能力至少相当。我们在 Hugging Face 上发布了全部三个模型。

    arXiv:2612.00868v1 Announce Type: new  Abstract: Retrieval systems and agents use reranker scores not only to order candidates but as decisions: which documents to keep, and whether any is relevant. Current models trade one use for the other: rerankers order well but decide poorly at one threshold, and a dedicated decision model decides well but ranks worse. Instinct-Reranker (0.8B, 2B, and 4B) judges each candidate on its own under a task instruction and returns $P(\text{yes})$ in one forward pass, trained so that its score level stays stable across retrains. As rankers, our models match or outperform open rerankers of their size on most of nine benchmark families. As decision models, our 4B model outperforms open rerankers and matches or outperforms frontier decision models on tasks such as answer triggering, budget constraints, and decisions across broad retrieval tasks, while ranking at least as well. We release all three models on Hugging Face.
    
[^101]: 面向复杂零售场景视觉-语言推理的结构化多模态提示：以缺货预测为案例研究

    Structured Multi-Modal Prompting for Vision-Language Reasoning in Complex Retail Scenes: Out-of-Stock Prediction as a Case Study

    [https://arxiv.org/abs/2612.00863](https://arxiv.org/abs/2612.00863)

    该论文提出结构化多模态提示框架ShelfOOSVLM，将货架图像、陈列图布局元数据和检测器输出整合为带显式思维链推理的统一提示，从而在复杂零售场景中实现无需频繁重训的零样本缺货预测。

    

    复杂的零售场景，包括拥挤的货架、细粒度的产品差异以及诸如陈列图等非结构化的布局元数据，为视觉-语言推理构成了极具挑战性的环境。我们以缺货预测作为代表性案例来研究这些挑战，该任务需要识别缺失的产品。现有方法要么依赖于需要随产品变化而频繁重新训练的微调检测-识别流水线，要么依赖于在细粒度识别、部分可见性和陈列图整合方面表现不佳的零样本视觉-语言匹配。我们提出了一种结构化多模态提示框架，将场景图像、结构化布局元数据和辅助检测器输出组合成一个具有显式思维链推理的统一提示，并将其实例化为ShelfOOSVLM。在一个包含242个货架、3,897个产品实例和637个缺货实例的真实世界数据集上，ShelfOOSVLM取得了

    arXiv:2612.00863v1 Announce Type: cross  Abstract: Complex retail scenes, including cluttered shelves, fine-grained product variation, and unstructured layout metadata such as planograms, pose a challenging setting for vision-language reasoning. We study these challenges through Out-of-Stock (OOS) prediction as a representative case, which requires identifying the missing product. Existing approaches rely either on fine-tuned detection-recognition pipelines requiring frequent retraining as products change, or on zero-shot vision-language matching that struggles with fine-grained identification, partial visibility, and planogram integration. We present a structured multi-modal prompting framework that composes scene imagery, structured layout metadata, and auxiliary detector outputs into a unified prompt with explicit chain-of-thought reasoning, instantiated as ShelfOOSVLM. On a real-world dataset of 3,897 product instances and 637 OOS instances across 242 shelves, ShelfOOSVLM achieves 
    
[^102]: 软上下文压缩如何适应新知识？在监督训练之上进行测试时精炼

    How Does Soft Context Compression Adapt to New Knowledge? Test-Time Refinement on Top of Supervised Training

    [https://arxiv.org/abs/2612.00825](https://arxiv.org/abs/2612.00825)

    该研究揭示软上下文压缩在应对知识更新、新事件和不熟悉网络来源时会丢失答案所需的关键实体、性能大幅下降，并证明在监督训练的基础上结合测试时精炼是弥合与原始段落阅读器性能差距的最有效途径。

    

    检索增强生成在回答需要最新信息或此前未见信息的问题时尤为重要。软上下文压缩用一小组向量来表示每个检索到的段落，在标准维基百科问答基准上可以接近原始段落的表现。然而，这些压缩器在处理新信息和不熟悉来源时的能力尚不清楚。我们在三类新信息上评估了压缩器，即知识更新、新出现的真实世界事件以及不熟悉的网络来源。在这些设置下，压缩丢失了正确答案所需的实体：已发布的PISCO比其原始段落阅读器落后22–28个百分点，而xRAG的差距超过50个百分点。我们比较了缩小这一差距的三种方法，即在熟悉数据上的额外训练、在新数据标注样本上的监督训练，以及测试时精炼。后者表现（原文摘要在此处截断）

    arXiv:2612.00825v1 Announce Type: new  Abstract: Retrieval-augmented generation is particularly important when answering questions that require up-to-date or previously unseen information. Soft context compression represents each retrieved passage with a small set of vectors and can approach raw-passage performance on standard Wikipedia QA benchmarks. However, it remains unclear how well these compressors handle new information and unfamiliar sources. We evaluate compressors on three kinds of new information, namely knowledge updates, newly emerging real-world events, and unfamiliar web sources. Across these settings, compression loses the entities a correct answer needs, and the published PISCO trails its raw-passage reader by 22--28 percentage points, while xRAG shows gaps exceeding 50 points. We compare three approaches to closing this gap, namely additional training on familiar data, supervised training on labeled examples from new data, and test-time refinement. The latter perform
    
[^103]: 面向检索增强生成知识提取攻击的树约束自适应覆盖搜索

    Tree-Constrained Adaptive Coverage Search for Knowledge Extraction Attacks against Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.00801](https://arxiv.org/abs/2612.00801)

    本文提出树约束自适应覆盖搜索（TCACS），一种无需预先了解语料主题的黑盒知识提取攻击框架，通过数据集无关的分类树探测、语义差异信号与感知反馈的前沿搜索，在有限查询预算下有效覆盖长尾敏感知识。

    

    检索增强生成通过将大语言模型的输出基于外部知识库来增强其可靠性。然而，同样的检索接口可能被知识提取攻击（KEA）所利用，从而系统性地恢复敏感语料库内容。现有的知识提取攻击通常假设预先了解语料库主题，并且缺乏在广泛探索与聚焦利用之间进行平衡的有效机制，导致在有限查询预算下对长尾知识的覆盖不足。为了解决这些局限性，我们提出了树约束自适应覆盖搜索（TCACS），这是一种黑盒提取框架，它探测与数据集无关的分类体系，并利用目标响应与无检索影子响应之间的语义差异来识别与语料库相关的分支。随后，TCACS执行感知反馈的前沿搜索，将结构先验与新颖性-冗余性信号相结合，以优先探索有前景的区域并逐步……

    arXiv:2612.00801v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) enhances the reliability of large language models by grounding their outputs in external knowledge bases. However, the same retrieval interface can be exploited by knowledge extraction attacks (KEAs) to systematically recover sensitive corpus content. Existing KEAs often assume prior knowledge of corpus topics and lack an effective mechanism for balancing broad exploration with focused exploitation, leaving long-tail knowledge poorly covered under limited query budgets. To address these limitations, we propose Tree-Constrained Adaptive Coverage Search (TCACS), a black-box extraction framework that probes a dataset-agnostic taxonomy and uses semantic discrepancies between target and retrieval-free shadow responses to identify corpus-relevant branches. TCACS then performs feedback-aware frontier search, combining structural priors with novelty--redundancy signals to prioritize promising regions and prog
    
[^104]: 潜在工具与潜在上下文：将生成过程锚定于确定性数据源

    Latent Tools and Latent Context: Grounding Generation in Deterministic Sources

    [https://arxiv.org/abs/2612.00790](https://arxiv.org/abs/2612.00790)

    提出 zmem 框架，让模型在思考中写下潜在搜索指令、由推理服务器就地执行检索，并将结果作为潜在上下文挂载到所有全注意力层，从而在不中断生成、不污染对话序列的前提下，将生成过程锚定于可即时更新的确定性数据源，抑制模型对训练后及私有知识的幻觉。

    

    生成器的知识存在于其参数之中，因此训练截止后新出现的知识或仅存在于组织内部的知识是其无法触及的，模型往往会就此编造答案。我们提出 zmem，它允许推理服务器在生成过程中根据模型的请求提供确定性数据源。模型在其思考过程中用自己的一行文字写下一条搜索指令（潜在工具，latent tool）；服务器就地执行该指令，并将结果写成一个页面，该页面由生成器自行编码，并被挂载到所有全注意力层上（潜在上下文，latent context）。该页面对后续所有 token 均可见，但从不进入序列或对话之中，生成过程也不会被打断。文档存储采用倒排字面索引（在 312 MB 数据上单次搜索仅需 1.2 毫秒；更新即时生效），且页面按内容进行缓存。在字节级混合注意力模型 LD3 和 Qwen3.5-9B 上，我们发现：(1) 在私有数据源上，正确……（原文摘要在此处截断）

    arXiv:2612.00790v1 Announce Type: new  Abstract: A generator's knowledge lives in its parameters, so knowledge that appeared after training or exists only inside an organization is out of its reach, and models often fabricate answers about it. We propose zmem, which lets the inference server supply deterministic sources during generation at the model's request. The model writes a search instruction on a line of its own in its thinking (a latent tool); the server executes it in place and writes the result as a page, which the generator itself encodes and which is mounted on all full-attention layers (latent context). The page is visible to all later tokens but never enters the sequence or the conversation, and generation is not interrupted. The document store uses an inverted literal index (1.2 ms per search over 312 MB; updates take effect at once), and pages are cached by content. On LD3, a byte-level hybrid-attention model, and on Qwen3.5-9B we find: (1) on private sources, correct a
    
[^105]: 生成过程中的动态处理：LLM推理服务器中的质量检查与回退

    Dynamic Processing During Generation: Quality Checking and Rewind in the LLM Inference Server

    [https://arxiv.org/abs/2612.00779](https://arxiv.org/abs/2612.00779)

    该论文提出在LLM推理服务器中引入质量检查器，在生成过程中逐段判定输出质量，并通过无需存储快照的“回退重写”机制仅重算几十到约一百个token即可修正问题内容，从而在不改动调度器的前提下于服务端提升输出质量。

    

    迄今为止，LLM推理的服务端组件一直专注于速度，而将输出质量留给模型本身。我们提出了质量检查器，这是一种智能推理服务形式：在大模型生成的同时，服务器将每个段落交给检查器，并根据判定结果决定继续生成、回退重写，还是结束思考阶段。回退机制不存储任何快照：服务器取消请求并从已保留的输出继续，因此前缀缓存只需重新计算几十到约一百个token，且无需更改调度器。我们在SGLang中实现了QC，并在一个字符级27B模型上进行了评估，得出四个结论：(1) 直接询问响应是否包含幻觉是行不通的：所有四个检查器的表现都接近随机水平。(2) 服务器持有完整的会话，因此应该将问题范围缩小：规则负责逐字检查，而检查器只判断会话事实是否一致。以这种方式提问时，一个27B稠密模型……

    arXiv:2612.00779v1 Announce Type: new  Abstract: Serving-side components of LLM inference have so far targeted speed, leaving output quality to the model. We propose the Quality Checker (QC), a form of intelligent inference serving: while the large model generates, the server hands each paragraph to a checker and, depending on the verdict, continues, rewinds and rewrites, or ends the thinking phase. Rewind stores no snapshot: the server cancels the request and continues from the kept output, so the prefix cache leaves only tens to about a hundred tokens to recompute, with no scheduler change. We implement QC in SGLang and evaluate it on a character-level 27B model, with four conclusions. (1) Asking whether a response contains a hallucination does not work: all four checkers are near chance. (2) The server holds the complete session and should make the question narrow: rules do verbatim checks, and the checker only judges whether session facts are consistent. Asked this way, a 27B dense
    
[^106]: DiffDiag：面向基于大语言模型医疗问诊的扩散引导式症状询问方法

    DiffDiag: Diffusion-Guided Symptom Inquiry for LLM-based Medical Consultation

    [https://arxiv.org/abs/2612.00744](https://arxiv.org/abs/2612.00744)

    提出DiffDiag框架，将LLM医疗问诊中的症状询问建模为状态条件化的相关性估计，利用潜在扩散生成器去噪症状表示，从而克服了强化学习方法对奖励设计敏感以及自回归生成强加线性顺序的固有缺陷。

    

    医疗问诊旨在通过多轮医患交互自动化地完成症状询问与疾病诊断。现有医疗问诊方法主要依赖基于强化学习（RL）的策略优化或自回归式症状生成，但它们在庞大且稀疏的症状空间中仍面临挑战：基于RL的方法对奖励设计和探索质量较为敏感，而自回归生成会给症状强加一个线性顺序，但症状本身可能并不天然遵循某种固定序列。与此同时，近期基于大语言模型（LLM）的方法通常通过自由形式的生成来进行疾病诊断，这可能引入语言化偏差和不稳定的预测。为解决这些局限，我们提出了DiffDiag，一个面向LLM医疗问诊的扩散引导框架。DiffDiag将症状询问建模为状态条件化的相关性估计，其中潜在扩散生成器对症状表示进行去噪，并选择信息丰富的症状……（摘要原文在此处截断）

    arXiv:2612.00744v1 Announce Type: new  Abstract: Medical Consultation (MC) aims to automate symptom inquiry and disease diagnosis through multi-turn doctor-patient interactions. Existing MC methods mainly rely on reinforcement learning-based (RL) policy optimization or autoregressive symptom generation, but they still face challenges in large and sparse symptom spaces. RL-based methods are sensitive to reward design and exploration quality, while autoregressive generation imposes a linear order on symptoms that may not naturally follow a fixed sequence. Meanwhile, recent LLM-based methods often diagnose diseases through free-form generation, which may introduce verbalization bias and unstable predictions. To address these limitations, we propose DiffDiag, a diffusion-guided framework for LLM-based medical consultation. DiffDiag models symptom inquiry as state-conditioned relevance estimation, where a latent diffusion generator denoises symptom representations and selects informative sy
    
[^107]: 奇偶回放：从过滤后的大语言模型自训练日志中恢复未过滤的采样序列

    Parity Replay: Recovering Unfiltered Rollouts from Filtered LLM Self-Training Logs

    [https://arxiv.org/abs/2612.00739](https://arxiv.org/abs/2612.00739)

    论文揭示了RLVR自训练日志中的幸存者偏差问题，并提出无需训练的Parity Replay规则——当被丢弃的一半包含奇数个正确答案时回放随机一半的组，将子采样误差从最高27个百分点降至不足0.5个百分点。

    

    基于可验证奖励的强化学习（RLVR）被广泛用于提升大语言模型（LLM）的推理能力，而流行的训练流程只保留同时包含正确与错误答案的 rollout 组。我们证明由此产生的训练日志存在幸存者偏差：一个困难问题的组之所以能被保留，仅仅是因为它包含了一个罕见的正确答案，因此那些对存储的 rollout 进行子采样的分析会高估模型的成功率。在两个公开的数学数据档案上，从十六个存储响应中均匀抽取八个进行子采样，会将零梯度组的比例低估 5.50 和 10.68 个百分点，而优先级回放策略则会低估 16.80 和 27.04 个百分点。我们提出 Parity Replay（奇偶回放），这是一种无需训练的规则：当被丢弃的一半中包含奇数个正确答案时，返回该组中随机的一半样本。该方法将误差降至 0.29 和 0.43 个百分点，并且我们证明了半组是任何规则所能回放的最大比例。

    arXiv:2612.00739v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is widely used to improve the reasoning of large language models (LLMs), and popular pipelines keep only rollout groups that contain both correct and incorrect answers. We show that the resulting training logs suffer from survivorship bias. A group for a hard problem survives only because it contains a rare correct answer, so analyses that subsample stored rollouts overestimate how often the model succeeds. On two public math archives, uniformly subsampling eight of sixteen stored responses understates the rate of zero-gradient groups by 5.50 and 10.68 percentage points, and prioritized replay by 16.80 and 27.04. We propose Parity Replay, a training-free rule that returns a random half of a group whenever the discarded half contains an odd number of correct answers. It reduces the error to 0.29 and 0.43 points, and we prove that half a group is the largest fraction any rule can repl
    
[^108]: 数字大脑中的认知组块化？混合专家语言模型中的功能特定专家集合（初步报告）

    Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report)

    [https://arxiv.org/abs/2612.00738](https://arxiv.org/abs/2612.00738)

    研究发现混合专家语言模型中的专家使用主要按模型执行的功能（阅读、推理、写作、工具使用）而非文本领域来组织——功能解释了48%的专家使用变异，且同一问题中不同功能的专家集合重叠度低于随机水平。

    

    混合专家语言模型将词元路由到专家子集，但目前尚不清楚这种路由是遵循文本的含义，还是遵循模型对文本所做的处理。为研究这一问题，我们识别并测试了模型在处理问题时可执行的四种常见功能——阅读、推理、写作和工具使用——并在数学和编程两个领域进行验证。我们在四种功能下各运行Qwen3-30B-A3B模型处理400个问题，共生成1600条推理轨迹。我们通过每个专家对层输出的贡献来衡量专家的使用情况，而非依据其被选择的频率。我们发现，功能解释了专家使用中48%的变异，领域解释了37%；在同一问题中，不同功能所使用的专家重叠程度低于随机预期水平，且这种差异在相同词元上依然存在。我们的结果表明，专家的使用是按功能组织的，并且在各个题目之间具有足够的稳定性。

    arXiv:2612.00738v1 Announce Type: cross  Abstract: Mixture of Experts (MoE) language models route tokens to a subset of experts, but it is not yet clear whether routing follows the meaning of the text or what the model does with it. To investigate this, we identified and tested four common functions a model can perform when working on a problem - reading, reasoning, writing, and tool use - across two domains, mathematics (math) and programming (code). We ran Qwen3-30B-A3B on 400 problems under each of the four functions, generating 1,600 traces. We measured expert use by each expert's contribution to layer output, rather than by frequency of selection. We found that function accounted for 48% of the variation in expert use and domain for 37%; experts used for different functions within the same problem overlapped less than chance would predict, and the difference persisted for identical tokens. Our results suggest that expert use is organized by function and stable enough across items 
    
[^109]: Auto-BiRQ：面向语音自监督学习的自动自标签选择双层随机量化

    Auto-BiRQ: Automatic Self-Label Selection Bilevel Random Quantization for Speech SSL

    [https://arxiv.org/abs/2612.00731](https://arxiv.org/abs/2612.00731)

    提出BiRQ双层自监督学习框架，复用编码器自身生成伪标签并用随机投影量化器离散化中间表示，以可微分Gumbel-softmax端到端求解一阶双层问题，无需外部标签编码器即兼顾HuBERT式标签质量与BEST-RQ式流程简洁性。

    

    语音是一种丰富的信号，而带标注的音频-文本对获取成本高昂，这使得自监督学习对于可扩展的语音表征学习至关重要。核心挑战之一是生成既有信息量又高效的伪标签：HuBERT风格的目标虽能提升下游性能，但依赖外部编码器和多阶段流程；而BEST-RQ虽实现了简洁性，却以较弱的标签为代价。我们提出BiRQ，一种双层（bilevel）自监督学习框架，它复用编码器的一部分来生成伪标签。中间表示通过随机投影量化器被离散化以产生增强的标签，同时将标签锚定到原始输入以稳定训练。训练被表述为一个一阶双层问题，并使用可微分的Gumbel-softmax目标端到端求解，因此该流程无需外部标签编码器并降低了内存成本。在BiRQ的基础上，我们提出Auto-BiRQ，它能够自动学习……（原文摘要在此处截断）

    arXiv:2612.00731v1 Announce Type: cross  Abstract: Speech is a rich signal, and labeled audio-text pairs are costly to obtain, making self-supervised learning essential for scalable speech representation learning. A core challenge is generating pseudo-labels that are both informative and efficient: HuBERT-style targets improve downstream performance but rely on external encoders and multi-stage pipelines, while BEST-RQ achieves simplicity at the cost of weaker labels. We propose BiRQ, a bilevel self-supervised learning framework that reuses part of the encoder to generate pseudo-labels. Intermediate representations are discretized by a random-projection quantizer to produce enhanced labels, while anchoring labels to the raw input stabilizes training. Training is cast as a first-order bilevel problem solved end-to-end with differentiable Gumbel-softmax targets, so the pipeline needs no external label encoder and reduces memory cost. Building on BiRQ, we propose Auto-BiRQ, which learns t
    
[^110]: 对齐并非有用性：面向多模态方面级情感分析的以方面为中心的证据推理

    Alignment Is Not Usefulness: Aspect-Centered Evidence Reasoning for Multimodal Aspect-Based Sentiment Analysis

    [https://arxiv.org/abs/2612.00684](https://arxiv.org/abs/2612.00684)

    提出ACER框架，将每个候选方面视为独立推理单元，通过逐步评估方面-图像对齐度、视觉情感有用性与整体证据充分性来筛选有效情感证据，突破了仅依赖对齐融合的多模态方面级情感分析范式。

    

    多模态方面级情感分析（MABSA）整合文本与视觉信息，以识别多模态社交媒体帖子中的方面术语并预测其情感极性。现有方法主要依赖方面-图像对齐后再进行多模态融合，忽视了已对齐的视觉信息未必能提供有用的情感证据。为解决这一局限，我们提出了ACER——一个面向端到端MABSA的以方面为中心的证据推理框架。ACER超越了基于对齐的融合方式，将每个候选方面视为独立的推理单元，并在预测之前评估其支持证据。具体而言，它通过查询条件注意力收集方面特定的文本与视觉证据，并逐步评估方面-图像对齐度、视觉情感有用性以及整体证据充分性。这些证据决策用于指导过滤缺乏支持的方面候选，并筛选用于融合的证据。

    arXiv:2612.00684v1 Announce Type: new  Abstract: Multimodal Aspect-Based Sentiment Analysis (MABSA) integrates textual and visual information to identify aspect terms and predict their sentiment polarities in multimodal social media posts. Existing methods mainly rely on aspect--image alignment followed by multimodal fusion, overlooking that aligned visual information may not provide useful sentiment evidence. To address this limitation, we propose ACER, an Aspect-Centered Evidence Reasoning framework for end-to-end MABSA. Going beyond alignment-based fusion, ACER treats each candidate aspect as an independent reasoning unit and evaluates its supporting evidence before prediction. Specifically, it collects aspect-specific textual and visual evidence through query-conditioned attention, and progressively estimates aspect--image alignment, visual sentiment usefulness, and overall evidence sufficiency. These evidence decisions guide the filtering of unsupported aspect candidates and the s
    
[^111]: 基于词对齐教师模型知识蒸馏的纯眼动阅读目标分类

    Gaze-Only Reading-Goal Classification via Knowledge Distillation From a Word-Aligned Teacher

    [https://arxiv.org/abs/2612.00679](https://arxiv.org/abs/2612.00679)

    该论文提出仅在训练阶段利用词对齐教师模型进行知识蒸馏，使接收原始时序注视序列的GRU在推理时无需注视-词对齐和语言编码即可准确分类阅读目标，平衡准确率提升3.39个百分点，且推理延迟低至中位数5.08毫秒。

    

    阅读界面可以根据用户是为了理解内容而阅读，还是为了查找特定信息而浏览来进行自适应调整。最近的研究将注视级别的眼动数据与上下文文本相结合，需要在推理阶段进行注视点与单词的对齐，并使用语言编码器。我们则改为仅在训练阶段使用词对齐的教师模型，来监督一个接收按时间顺序排列的注视序列的GRU模型。在OneStop数据集上，在读者和文章均被留出的设置下，知识蒸馏使该GRU的平衡准确率比使用硬标签训练的同一模型提高了3.39个百分点。在读者聚类以及读者/文章交叉自助法分析下，这一改进仍然保持为正。在同一类别内打乱教师目标标签会使增益减少1.90个百分点，但不会完全消除。而在词级教师模型中加入上下文文本，并未给学生模型带来可检测到的收益。在单个笔记本电脑CPU线程上，前向传播的中位数延迟和95分位延迟分别为5.08毫秒和16.57毫秒。

    arXiv:2612.00679v1 Announce Type: cross  Abstract: Reading interfaces could adapt to whether users read for comprehension or seek specific information. Recent work combines fixation-level gaze with contextual text, requiring fixation-to-word alignment and a language encoder at inference. We instead use a word-aligned teacher only during training to supervise a GRU that receives thechronological fixation sequence. On OneStop, with readers and articles both held out, distillation raises balanced accuracy by 3.39 percentage points over the same GRU trained with hard labels. The improvement remains positive under reader-clustered and crossed reader/article bootstrap analyses. Shuffling teacher targets within each class reduces the gain by 1.90 points but does not eliminate it. Adding contextual text to the word-level teacher yields no detectable student benefit. On one laptop CPU thread, median and 95th-percentile forward-pass latencies are 5.08 and 16.57 ms.
    
[^112]: 获取、保留或弃权：学生感知的事实性知识蒸馏

    Acquire, Preserve, or Abstain: Student-Aware Factual Knowledge Distillation

    [https://arxiv.org/abs/2612.00676](https://arxiv.org/abs/2612.00676)

    提出无需黄金标注的学生感知知识蒸馏框架 ApaKD，通过教师一致性、学生稳定性和师生分歧信号将样本路由至获取、保留或弃权三种路径，在提升学生已有知识保留的同时实现选择性知识获取。

    

    知识蒸馏将大型教师模型的能力迁移到更小的学生模型中，但其对学生已有知识保留的影响仍未被充分研究。我们将事实性蒸馏形式化为一个获取与保留的联合问题，并区分了获取性幻觉与保留性幻觉。一项受控研究表明，学生初始知识中缺失的正确目标更难获取且破坏性更强，而相互冲突的错误目标则会引发干扰与覆盖。我们提出了 ApaKD，这是一个无需黄金标注的框架，利用教师一致性、学生稳定性以及师生分歧将训练样本路由至获取、保留或弃权三种处理方式。在两个教师-学生模型对和四个事实性问答基准上的实验表明，ApaKD 在提升知识保留能力的同时保持了选择性知识获取能力。

    arXiv:2612.00676v1 Announce Type: new  Abstract: Knowledge distillation transfers capabilities from large teachers to smaller students, but its impact on retained student knowledge remains underexplored. We formulate factual distillation as a joint acquisition--preservation problem and distinguish acquisition and preservation hallucination. A controlled study shows that correct targets absent from the initial student are harder to acquire and more disruptive, while conflicting incorrect targets induce interference and overwrite. We propose ApaKD, a gold-free framework that routes examples to acquisition, preservation, or abstention using teacher consistency, student stability, and disagreement. Across two teacher--student pairs and four factual QA benchmarks, ApaKD improves preservation while retaining selective acquisition.
    
[^113]: 卷积动态旋转位置编码

    Convolutional Dynamic Rotary Positional Encoding

    [https://arxiv.org/abs/2612.00675](https://arxiv.org/abs/2612.00675)

    提出卷积动态RoPE（CD-RoPE），通过轻量级深度可分离卷积根据局部声学上下文动态扭曲旋转时间索引，在Branchformer上以更少参数取得一致的WER改进，且在时间扰动下优势最为显著。

    

    旋转位置编码是现代自动语音识别（ASR）编码器模型中相对位置编码的一种强有力的替代方案。然而，其离散且均匀间隔的时间索引与语音特征的连续性、语义化特性不相匹配。我们提出了卷积动态RoPE（CD-RoPE），这是一种动态位置编码，通过轻量级的深度可分离卷积，基于局部声学上下文对旋转时间索引进行扭曲，从而对Branchformer的注意力路径形成补充。加性位置调制保留了RoPE的谐波结构，实现了连续的、依赖于输入的偏移。CD-RoPE在所有LibriSpeech测试集上均比Branchformer上的RelPos取得了一致的WER改进，且参数量减少了220万。在Speech Robust Bench（SRB）上的针对性鲁棒性评估证实，CD-RoPE的优势在时间扰动下最为显著，验证了时间扭曲机制的有效性。

    arXiv:2612.00675v1 Announce Type: cross  Abstract: Rotary Position Embedding (RoPE) is a strong alternative to relative positional encoding in modern automatic speech recognition (ASR) encoder models. However, its discrete, uniformly-spaced chronological index is misaligned with the continuous, semantic nature of speech features. We propose Convolutional Dynamic RoPE (CD-RoPE), a dynamic positional encoding complementing Branchformer's attention path by warping the rotary temporal index conditioned on local acoustic context via a lightweight depthwise-separable convolution. Additive position modulation preserves RoPE's harmonic structure, enabling continuous input-dependent shifts. CD-RoPE achieves consistent WER improvements over RelPos on Branchformer across all LibriSpeech test sets with 2.2M fewer parameters. Targeted robustness evaluation on Speech Robust Bench (SRB) confirms that CD-RoPE's advantage is strongest under temporal perturbations, validating the temporal warping mechan
    
[^114]: 只看存在之物：面向视觉语言模型概念级幻觉的可见性感知对比学习

    Seeing Only What Exists: Visibility-Aware Contrastive Learning for Concept-Level Hallucination in Vision-Language Models

    [https://arxiv.org/abs/2612.00656](https://arxiv.org/abs/2612.00656)

    提出了一种基于LVLM预测的概念可见性分数的软可见性对比学习微调框架，使视觉语言模型只与图像中视觉上支持的概念对齐并抑制对不可见概念的响应，从而有效减少概念级幻觉并提升分类性能。

    

    诸如CLIP之类的视觉语言模型（VLM）在零样本识别中取得了出色的性能，但常常受到幻觉问题的困扰，即对图像中不存在的视觉属性赋予较高的置信度。这一问题的根源在于，传统的对比学习仅优化正负样本对之间的相对相似性，并未显式惩罚与缺失概念的对齐。在本工作中，我们提出了一个微调框架来减轻视觉语言模型中的幻觉问题。基于大型视觉语言模型（LVLM）预测的概念可见性分数，我们引入了一种带有软概念可见性的对比学习目标，该目标将图像嵌入与视觉上有支持依据的概念对齐，同时抑制模型对可能不可见概念的响应。在CUB和Oxford-IIIT Pet数据集上的实验表明，所提出的方法在有效减少幻觉属性的同时提高了分类性能。

    arXiv:2612.00656v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) such as CLIP achieve strong performance in zero-shot recognition, but often suffer from hallucination, assigning high confidence to visual attributes absent from the image. This issue arises because conventional contrastive learning optimizes only relative similarity between positive and negative pairs and does not explicitly penalize alignment with absent concepts. In this work, we propose a fine-tuning framework to mitigate hallucination in VLMs. Based on concept visibility scores predicted by a large vision-language model (LVLM), we introduce a contrastive learning objective with soft concept visibility that aligns image embeddings with visually supported concepts while suppressing responses to likely invisible ones. Experiments on CUB and Oxford-IIIT Pet show that the proposed method effectively reduces hallucinated attributes while improving classification performance.
    
[^115]: 评分选择如何影响跨语言法律文档分类中的模型比较

    How Scoring Choices Affect Model Comparisons in Cross-Lingual Legal Document Classification

    [https://arxiv.org/abs/2612.00615](https://arxiv.org/abs/2612.00615)

    评分规则的选择会显著改变跨语言法律文档分类的模型比较结论——通过在未标注平行数据上估计标签偏移进行分数对齐，可将目标语言R-精确率提升11.40个百分点，甚至逆转两种低秩适配配置的性能排名。

    

    跨语言主题分配使一种语言下训练的文档服务能够对用另一种语言撰写的文本进行索引。我们在600部欧盟法律的英语、德语和波兰语对应版本上，测试评分规则如何影响模型比较。对于两个骨干模型，我们在相等搜索预算下，比较了基于英语开发数据选出的两种低秩适配配置。我们考察了固定与重新拟合的英语分类头，并在128部独立的未标注平行法律上估计标签偏移。对于固定分类头，目标语言平均R-精确率从33.47%提升至44.87%（+11.40个百分点，联合95%置信区间为9.11至13.44）。每种语言和主题内的文档排序对分数变换保持不变。对于波兰语法律上固定的三标签输出，Qwen的微F1差距（秩64减去秩16）在对齐后从-5.46个百分点变为+4.15个百分点，逆转了两种配置的排名顺序。在全候选集条件下（摘要在此处截断）……

    arXiv:2612.00615v1 Announce Type: new  Abstract: Cross-lingual topic assignment allows a document service trained in one language to index texts written in another. We test how scoring rules affect model comparisons on matched English, German, and Polish versions of 600 European Union laws. For each of two backbones, we compare two low-rank adaptation configurations selected on English development data under equal search budgets. We examine fixed and refitted English heads and estimate label offsets on 128 separate, unlabeled parallel laws. For the fixed heads, target-language mean R-precision rose from 33.47% to 44.87% (+11.40 percentage points, joint 95% interval 9.11 to 13.44). Document ordering within each language and topic was invariant to the score transformation. For fixed three-label output on Polish laws, the Qwen micro-F1 gap (rank 64 minus rank 16) shifted from -5.46 to +4.15 percentage points after alignment, reversing the two configurations' order. In the full candidate s
    
[^116]: 一个概念，多种名称：同义词引发大语言模型评判结果的分歧

    One Construct, Many Names: Synonyms Yield Divergent LLM Judgements

    [https://arxiv.org/abs/2612.00597](https://arxiv.org/abs/2612.00597)

    该研究首次对11个创意领域、时间跨度超过两千年的53,413条评价准则进行大规模挖掘分析，揭示了社区对同一准则使用不同名称（同义词）会导致LLM评判结果出现分歧，且LLM命名准则时的措辞正式程度在所有测试模型中均不低于机构语域。

    

    LLM评判者通常由提示词、宪法和评分标准来引导，这些工具以语言形式表述规范性准则。准则可以依据社会群体以不同的方言、格式和语域进行编码（Biber, 1988）。先前的研究在改写后的提示词和评分标准上测试LLM评判者，但未曾测试社区对同一准则所使用的不同名称。我们首次对11个创意领域（如新闻、科学、喜剧等）的评价性词汇进行了大规模分析：从在线评分标准、专业指南和社区规则中持续挖掘直至饱和，共获得53,413条准则，这些文本的时间跨度从约公元前350年（译本）至今。我们提出三项发现：（1）语域（即措辞的正式程度）因来源而异：社区为自己制定的规则措辞不如来自机构来源的准则正式。（2）在所有测试的模型中，被要求命名准则的LLM都以等于或高于该机构语域的正式程度进行表述。（注：原文摘要在此处截断）

    arXiv:2612.00597v1 Announce Type: cross  Abstract: LLM judges are often guided by prompts, constitutions and rubrics that verbalize normative criteria. Criteria can be coded in different dialects, formats and registers based on social group (Biber, 1988). Prior work tests LLM judges on paraphrased prompts and rubrics, but not on the different names communities use for the same criterion. We present the first large-scale analysis of evaluative lexicons across 11 creative domains (e.g., journalism, science, comedy, etc.): 53,413 criteria mined to saturation from online rubrics, professional guidance and community rules, drawn from texts spanning from ~350 BCE (in translation) to the present. We present three findings: (1) Register (i.e. formality of wording) differs by source: the rules communities write for themselves are worded less formally than criteria from institutional sources. (2) LLMs asked to name criteria speak at or above that institutional register, in every model tested; i.
    
[^117]: 大语言模型的零数据在策略自进化

    Zero-Data On-Policy Self-Evolution of Large Language Models

    [https://arxiv.org/abs/2612.00577](https://arxiv.org/abs/2612.00577)

    该论文提出了零数据的在策略自进化方法OPSE，让模型同时扮演问题合成器的角色，围绕自身可能忽视的解题策略生成问题及仅教师可见的提示，并通过基于师生分歧的GRPO奖励机制实现无需外部数据的自我进化提升。

    

    在策略自蒸馏（OPSD）通过将训练问题与特权信息配对来监督模型自身的推理输出。每一对（问题与信息）的学习价值取决于当前模型的状态，这使得有效配对的筛选十分困难。我们提出了在策略自进化（OPSE），这是一种零数据方法，其中模型充当合成器，围绕自己作为解题者时可能忽视的策略来编写问题。它将每个策略表达为一个只有教师才能看到的提示。合成器的GRPO奖励仅在提示能够保持模型的大多数答案（即最频繁采样的答案）并增加其完成响应份额的情况下，才随提示所引发的师生分歧而成比例增长。每个训练轮次中，学生模型在生成的问题-提示对上进行蒸馏，这些对在学生响应的早期具有最低的分歧。更新后的学生模型将用于初始化下一轮训练。在三个模型家族和四个竞赛数学基准上，一轮训练即可带来提升

    arXiv:2612.00577v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) pairs training problems with privileged information to supervise a model's own rollouts. The learning value of each pair depends on the current model, making effective pairs difficult to curate. We introduce On-Policy Self-Evolution (OPSE), a zero-data method in which the model acts as a synthesizer, writing problems around strategies it might overlook as a solver. It expresses each strategy in a hint that only the teacher sees. The synthesizer's GRPO reward scales with hint-induced teacher-student divergence only when the hint preserves the model's majority answer (the most frequent sampled answer) and increases its share of completed responses. Each training round distills the student on generated problem-hint pairs with the lowest divergence early in student responses. The updated student initializes the next round. Across three model families and four competition math benchmarks, one round improves 
    
[^118]: 面向工具使用智能体的策略约束因果修复

    Policy-Constrained Causal Repair for Tool-Using Agents

    [https://arxiv.org/abs/2612.00565](https://arxiv.org/abs/2612.00565)

    该论文提出策略约束因果修复防护机制，通过评估多步骤恢复计划而非孤立调用，消除了即使逐条遵守策略规则仍可能造成危害的工具调用，实现0%错误认证率并将安全完成率从72.8%提升至80.7%。

    

    一次工具调用可能遵循每一条策略规则，却仍然造成危害。例如，在支付超时后，一次经过授权的重试可能导致客户被重复扣款。我们提出了策略约束因果修复，这是一种评估多步骤恢复计划而非孤立调用的防护机制。它会丢弃任何可能在任意分支上违反策略的计划，使用随机化日志同时约束所有候选风险，从而使安全保证在选择过程中依然有效，并在后续轮次中强制执行最接近的已认证计划。在精确环境中，我们的认证实现了0%的错误认证率，而计划强制执行可防止单次调用批准带来的3.7倍至7倍的风险违规。在600个跨五个智能体、涉及模糊超时的成对电信保留测试场景中，我们的认证计划消除了最接近的合规修复方案中全部56次重复写入危害，并将安全完成率从72.8%提升至80.7%。

    arXiv:2612.00565v1 Announce Type: new  Abstract: A tool call can follow every policy rule and still cause harm. After a payment times out, an authorized retry can charge the customer twice. We introduce Policy-Constrained Causal Repair, a guardrail that evaluates multi-step recovery plans rather than isolated calls. It discards any plan that can violate policy on any branch, uses randomized logs to bound all candidate risks simultaneously so guarantees survive selection, and enforces the closest certified plan across subsequent turns. Across exact environments, our certificates achieve a 0% false-certification rate, while plan enforcement prevents the $3.7\times$-$7\times$ risk violations of single-call approvals. On 600 paired held-out telecom episodes with ambiguous timeouts across five agents, our certified plans eliminate all 56 duplicate-write harms of the nearest compliant repair and raise safe completion from 72.8% to 80.7%.
    
[^119]: Aria-Structure：音乐中的结构推理方法

    Aria-Structure: Methods for Structural Reasoning in Music

    [https://arxiv.org/abs/2612.00553](https://arxiv.org/abs/2612.00553)

    Aria-Structure通过比较三种构建机制，让最先进的自回归音乐模型能够处理用户的打断式多轮交互，从而实现音乐结构的共同创作与基于人类音乐想法的结构填充。

    

    我们推出了Aria-Structure，这是一个多轮音乐系统，允许用户以类似聊天的格式与音乐模型进行交互：用户提供一个提示（通过钢琴弹奏），模型生成补全内容，随后用户可以用次要的、后续的主题进行打断，系统将这些内容灵活地交织成更大的音乐结构。因此，Aria-Structure既能实现（1）音乐结构的共同创作，也能实现（2）从人类音乐想法中进行结构填充。Aria-Structure建立在Aria之上，Aria是一个最先进的自回归音乐模型；然而，Aria并未经过处理复杂多轮交互或打断的训练。受语言建模中最近的后训练和推理时技术的启发，我们比较了构建该系统的三种不同机制：（1）上下文手术基线，即系统确定性地完成打断一段时间后再切换回继续……

    arXiv:2612.00553v1 Announce Type: cross  Abstract: We introduce Aria-Structure, a multi-turn musical system that allows users to interact with music models in a chat-like format: users supply a prompt (on a piano), the model generates completions, and then, the users can interrupt with secondary, follow-up themes. The system flexibly interweaves these into larger musical structures. As such, Aria-Structure enables both (1) co-creation of music structures as well as (2) structure-infilling from human musical ideas. Aria-Structure is built off of Aria, a state-of-the-art, autoregressive music model; Aria, however, was not trained to handle complex multi-turn interactions or interruptions. Motivated by recent post-training and inference-time techniques in language modeling, we compare three different mechanisms for building this system: (1) a context-surgery baseline, whereby the system deterministically completes the interruption for a set amount of time before switching back to continui
    
[^120]: 原生压缩注意力：具有非均匀KV压缩的可训练注意力机制

    Native Compressed Attention: Trainable Attention with Non-Uniform KV Compression

    [https://arxiv.org/abs/2612.00550](https://arxiv.org/abs/2612.00550)

    NCA是一种可训练的注意力机制，通过短暂微调即可让现有模型在prefill和decode阶段对非均匀压缩（保留重要token为锚点、合并其余为块摘要）的KV缓存进行注意力计算，从而突破KV缓存内存瓶颈。

    

    随着智能体工作负载对上下文长度的要求不断提高，KV缓存已成为模型推理服务中的主要瓶颈，因为其内存大小限制了单个GPU能够服务的请求数量，以及能够缓存以供复用的早期提示数量。免训练的KV压缩可以在不调整模型的情况下缩小现有模型的KV缓存，而DeepSeek的压缩稀疏注意力则是在以压缩注意力预训练的模型中引入的。我们提出了原生压缩注意力，这是一种可训练的注意力机制，使现有模型只需短暂的微调，就能在prefill和decode两个阶段对分块压缩的KV缓存进行注意力计算。基于“一小部分KV token和注意力头承载了大部分重要性”的观察，NCA以两种方式采用非均匀压缩：在token维度上，通过学习到的评分器将每个块中的重要token单独保留为锚点，并将其余token合并为块摘要。

    arXiv:2612.00550v1 Announce Type: new  Abstract: As agentic workloads demand ever longer contexts, the KV cache has become a major bottleneck in serving, since its memory limits how many requests a GPU can serve and how many earlier prompts stay cached for reuse. Training-free KV compression shrinks the KV cache of an existing model without adapting the model to it, while DeepSeek's Compressed Sparse Attention was introduced in models pretrained with compressed attention. We introduce Native Compressed Attention (NCA), a trainable attention mechanism that enables existing models, through short fine-tuning, to attend over a chunkwise-compressed KV cache in both prefill and decode. Based on the observation that a small subset of KV tokens and attention heads carries most of the measured importance, NCA adopts non-uniform compression in two ways. Across tokens, a learned scorer retains the important tokens of each chunk individually as anchors and merges the remainder into block summaries
    
[^121]: 从对数概率中恢复LoRA适配器权重

    Recovering LoRA Adapter Weights from Log-Probabilities

    [https://arxiv.org/abs/2612.00549](https://arxiv.org/abs/2612.00549)

    该论文提出一种攻击方法，仅通过精心设计的短提示词和标准推理接口返回的对数概率，即可在参数层面以10^-8的相对误差精确恢复部署模型中LoRA适配器的权重，表明低秩适配器无法作为保护微调成果的隐私屏障。

    

    使用低秩适配器对公开基座模型进行微调是构建已部署语言模型的标准方式，此时适配器成为整个部署中唯一的专有部分。我们证明，仅借助普通词元构成的提示词和公开的基座模型，就能从标准推理接口返回的下一词元对数概率中在参数层面恢复该适配器，而不仅仅是模仿。该攻击依赖于足够短的提示词，使每个注意力头只剩一个自由权重，从而将每次模型响应转化为关于适配器的线性方程组。在GPT-2 small上使用文本训练的秩一适配器进行实验，五千个提示词即可以10^-8的相对误差恢复每一层的查询和值增量，且克隆模型与原模型在双精度舍入下无法区分。同样的方法也能恢复秩四和秩八的适配器，并可推广至Llama-3.2-1B。所需提示词数量的下界由模型维度决定。

    arXiv:2612.00549v1 Announce Type: cross  Abstract: Fine-tuning a public base model with a low-rank adapter is the standard way to build a deployed language model, and the adapter is then the only proprietary part of the deployment. We show that it can be recovered at the parameter level, not merely imitated, from the next-token log-probabilities a standard inference interface returns, using nothing but prompts of ordinary tokens and the public base. The attack rests on prompts so short that each attention head has a single free weight, which turns every response into linear equations in the adapter. On GPT-2 small with rank-one adapters trained on text, five thousand prompts recover every layer's query and value increments to a relative error of 10^-8, and the clones are indistinguishable from their victims to double-precision rounding. The same procedure recovers rank-four and rank-eight adapters and carries over to Llama-3.2-1B. The number of prompts needed is bounded below by the mo
    
[^122]: 事实核查评估必须具备模糊性感知能力

    Fact-Checking Evaluation Must be Ambiguity-Aware

    [https://arxiv.org/abs/2612.00503](https://arxiv.org/abs/2612.00503)

    本文主张事实核查评估应显式考虑声明模糊性，并提出了一个模糊性感知的评估框架：先测量声明-证据对是否定义良好，再评估模型能否恰当回应——在条件允许时给出明确判定，在输入模糊时表达不确定性、弃权或要求澄清。

    

    当前的事实核查基准在评估系统时，假定每条声明都有一个唯一正确的标签，即使该声明含糊不清、信息不完整，或存在相互矛盾的证据。我们的观点是，这种做法不仅不完整，而且实际上具有误导性——它奖励那些与基准标签匹配的系统，却忽视了验证任务本身是否是一个定义良好的问题。我们主张，模糊性必须被显式评估，而不是隐藏在准确率和F1分数之中。为支持这一观点，我们提出了一个模糊性感知的评估框架和初步实验：该框架首先测量声明-证据对定义良好的程度，然后评估模型是否做出恰当的回应——在条件允许时给出明确判定，而在输入模糊时表达不确定性、弃权或要求澄清。这一评估旨在作为支持我们论点的针对性概念验证，而非全面的实验研究。

    arXiv:2612.00503v1 Announce Type: new  Abstract: Current fact-checking benchmarks evaluate systems as if every claim has a single correct label, even when the claim is vague, underspecified, or supported by conflicting evidence. Our position is that this practice is not merely incomplete but actively misleading. It rewards systems for matching benchmark labels while ignoring whether the verification task was well-posed in the first place. We argue that ambiguity must be evaluated explicitly, not hidden inside accuracy and F1 score. To support this position, we introduce an ambiguity-aware evaluation framework and pilot experiments that first measure how well-posed the claim-evidence pair is and then evaluate whether the model responds appropriately, with a clear verdict when warranted and with uncertainty, abstention, or clarification when the input is ambiguous. This evaluation is intended as a targeted proof of concept supporting our argument, rather than as comprehensive experimenta
    
[^123]: CogLLM：基于组级可靠性上限跨研究预测人类阅读行为

    CogLLM: Predicting Human Reading Behavior Across Studies with Group-Level Reliability Ceilings

    [https://arxiv.org/abs/2612.00486](https://arxiv.org/abs/2612.00486)

    CogLLM通过在24个数据源的62项阅读测量指标上训练，能够以接近组级可靠性上限的精度预测人类群体阅读行为，在高一致性指标上平均达到理论可达相关系数75%的水平。

    

    阅读研究测量诸如标记难词、阅读减速和报告矛盾等读者反应。我们训练CogLLM来预测来自24个数据源、62项测量指标上的群体反应，同时保留每种反应的格式以及读者在做出反应时所看到的文本。为了解释每个分数，我们估计了不同读者群体对同一材料的平均反应之间的最大一致性程度。在开发集上的匹配比较中，将CogLLM学到的投影加入到词汇和惊讶度（surprisal）预测因子中，使12项高一致性测量指标上的平均皮尔逊相关系数从0.510提升至0.726。在13项高一致性测量指标上，CogLLM平均达到了估计可达皮尔逊相关系数的75%。两项按键回读测量指标总体相关系数为0.856-0.961，而在匹配文本版本之间的差异上相关系数仅为-0.020至0.071。在一项独立的句子阅读研究中，相对于预测零交互作用的基线，其误差优势……（原文摘要到此中断）

    arXiv:2612.00486v1 Announce Type: new  Abstract: Reading studies measure responses such as marking hard words, slowing down and reporting contradictions. We train CogLLM to predict group responses on 62 measures from 24 sources, preserving each response format and the text readers could see when they responded. To interpret each score, we estimate how closely average responses to the same material would agree across groups of readers. In matched comparisons on the development split, adding CogLLM's learned projection to lexical and surprisal predictors raised mean Pearson correlation from 0.510 to 0.726 across 12 high-agreement measures. On 13 high-agreement measures, CogLLM reached an average of 75% of the estimated attainable Pearson correlation. Two keypress readback measures correlated at 0.856-0.961 overall and at -0.020 to 0.071 on differences between matched text versions. In an independent sentence-reading study, the error advantage over predicting zero interaction between the 
    
[^124]: 定下基调：人机协同写作中风格线索的观察性研究

    Setting the Tone: An observational study of style cues in human--AI co-writing

    [https://arxiv.org/abs/2612.00474](https://arxiv.org/abs/2612.00474)

    该研究基于35万余条Microsoft Copilot辅助写作对话的大规模观察分析，首次系统揭示了人机协同写作中风格引导的严重不平衡——工作邮件是最主要的写作产物且多以“专业”“正式”风格编辑初稿，而风格议程主要由AI而非用户主导。

    

    AI写作助手正日益参与塑造日常交流的风格，包括写作中所使用的语气、句法和修辞手法。然而，用户与AI系统之间的互动方式，以及双方各自如何引导这些风格选择，目前仍知之甚少。在本工作中，我们通过分析一个包含355,844条经隐私脱敏处理的英文对话数据集，研究人们在使用Microsoft Copilot进行AI辅助写作时，如何请求、修改和回应风格指令。我们识别出510,511个不同的写作产物，并采用多轮LLM裁判标注流水线来区分编辑与起草行为，同时识别人类风格指令（用户所请求的内容）和Copilot的风格建议。我们发现，工作邮件是最大的写作产物类别，且主要涉及对初稿进行“专业”和“正式”风格的编辑。我们还发现，人机双方在风格议程上的贡献存在严重的不平衡：只有大约四分之……

    arXiv:2612.00474v1 Announce Type: cross  Abstract: AI writing assistants increasingly help shape the style of everyday communication, including the tone, syntax, and literary devices used in writing. Yet the interplay between users and AI systems and how each steers these stylistic choices remain poorly understood. In this work, we study how people request, revise, and respond to style directions in AI-assisted writing with Microsoft Copilot by analyzing a dataset of 355,844 privacy-redacted English-language conversations. We identify 510,511 distinct writing artifacts and use a multi-pass LLM-judge annotation pipeline to distinguish editing from drafting and to identify human style directions (what users ask for) and Copilot style suggestions. We find that work emails are the largest writing artifact category and primarily involve editing initial drafts for "professional" and "formal" styles. We find a large imbalance in which party contributes to the stylistic agenda: only about a qu
    
[^125]: 稀疏重要性并非稀疏分解：一种用于参数分解的路由一致性检查

    Sparse Importance Is Not a Sparse Decomposition: A Routing-Consistency Check for Parameter Decomposition

    [https://arxiv.org/abs/2612.00458](https://arxiv.org/abs/2612.00458)

    该论文指出重要性分配的稀疏性并不能证明机制已被真正隔离，并提出一种仅需权重的“重要性—路由一致性检查”，通过检验子组件的读写与跨层路由来验证参数分解的正确性，从而揭示SPD需依赖事后聚类才能发现的跨层结构。

    

    参数分解方法旨在将训练好的网络表示为若干子组件之和，每个子组件对应一种独特的机制。随机参数分解（SPD）在秩一（rank-one）子组件上学习一个因果重要性函数，并将该分配的稀疏性解读为某一机制已被成功隔离的证据。然而，这一证据从未与其所描述的参数本身进行核对。我们提出了一种重要性—路由一致性检查，通过测量每个子组件读取什么、写入什么以及向下游子组件路由什么，来将重要性分配与学习到的权重进行对照检验；该路由项仅需要权重即可计算，并能揭示SPD推迟到事后聚类阶段才处理的跨层结构。除玩具模型外，我们还在几何玩具模型上对该方法进行了评估——该模型的目标函数不由其输入的任何一维投影决定，因此秩一子组件在构造上就是不足的。

    arXiv:2612.00458v1 Announce Type: cross  Abstract: Parameter decomposition methods aim to express a trained network as a sum of subcomponents, each corresponding to a distinct mechanism. Stochastic Parameter Decomposition (SPD) learns a causal importance function over rank-one subcomponents, and the sparsity of that assignment is read as evidence that a mechanism has been isolated. This evidence is never checked against the parameters it describes. We introduce an importance--routing consistency check, which tests an importance assignment against the learned weights by measuring what each subcomponent reads, writes, and routes into downstream subcomponents; the routing term needs only the weights and exposes cross-layer structure that SPD defers to post-hoc clustering. Alongside toy models, we evaluate it on the Toy Model of Geometry, a setting whose target function is determined by no one-dimensional projection of its inputs, so rank-one subcomponents are insufficient by construction.
    
[^126]: 银行与金融机构的生成式AI转型：一个通用转型模型及其基于开放数据的验证

    Generative-AI Transformation of Banks and Financial Institutions: A Generalised Transformation Model and Its Validation on Open Data

    [https://arxiv.org/abs/2612.00434](https://arxiv.org/abs/2612.00434)

    提出了一个融合能力成熟度、场景需求、监管风险与投资优先级的银行生成式AI通用转型模型（GTM），并利用135个国家的开放数据验证了其有效性。

    

    银行正在评估生成式AI（GenAI）和工具使用型智能体在客户运营、风险管理、软件工程和数据服务方面的应用。现有的指导主要以参考架构或战略建议的形式提供，较少有方法给出可通过实际观测加以评估的决策。我们比较了七种转型策略及其实现框架，进而提出了一个通用转型模型（GTM），该模型综合了能力成熟度、场景需求、监管风险和投资优先级四个维度。我们利用来自135个国家的开放数据对准备度进行了评估。IMF的四大准备度支柱显示出很高的内部一致性（Cronbach's alpha = 0.95），且准备度与数字金融使用水平相关（Spearman's rho = 0.87，在控制GDP后降至0.48）。最弱能力门控方法在80%的随机权重配置下改善了样本外拟合效果，尽管平均改善幅度较为温和。

    arXiv:2612.00434v1 Announce Type: cross  Abstract: Banks are evaluating GenAI and tool-using agents for customer operations, risk management, software engineering and data services. Existing guidance is largely supplied as reference architectures or strategic recommendations. Fewer approaches specify decisions that can be evaluated with observations. We compare seven transformation strategies and the frameworks used to implement them, then formulate a Generalised Transformation Model (GTM) combining capability maturity, scenario requirements, regulatory risk and investment priorities. Readiness is assessed with open data from 135 countries. The four IMF preparedness pillars show high internal consistency (Cronbach's alpha = 0.95), and readiness is associated with digital financial use (Spearman's rho = 0.87, dropping to 0.48 after controlling for GDP). The weakest-capability gate improves out-of-sample fit under 80% of random weight configurations, although the mean improvement is mode
    
[^127]: AIDetx2：轻量级且可解释的AI生成文本检测

    AIDetx2: Lightweight and Explainable Detection of AI-Generated Text

    [https://arxiv.org/abs/2612.00404](https://arxiv.org/abs/2612.00404)

    本文提出了AIDetx2框架，可实现对AI生成文本的二元检测、来源大模型归因以及基于滑动窗口的混合文本定位，并系统比较了轻量级机器学习分类器与微调BERT模型的检测性能。

    

    大型语言模型的发展使得区分人类撰写的文本与AI生成的文本变得越来越困难，这引发了对错误信息和假新闻传播以及学术和科学诚信的担忧。为解决这些问题，本工作提出了AIDetx2，一个AI文本检测框架，涵盖三项任务：人类撰写文本与AI生成文本的二元检测、将AI生成文本归因于产生它的具体大语言模型，以及通过滑动窗口对混合人类与AI片段的混合文本进行定位。我们构建了一个包含923,162个样本的多样化数据集，其中包含由五个开放权重大语言模型生成的多种主题和类型的文本，并利用该数据集将基于手工特征的轻量级机器学习分类器与微调的BERT模型（作为深度学习替代方案）进行了比较。深度学习模型在两项任务中均取得了更高的精确率-召回率曲线下面积（AUPRC），为0.948……

    arXiv:2612.00404v1 Announce Type: new  Abstract: The evolution of Large Language Models (LLMs) has made it increasingly difficult to distinguish human-written from AI-generated text, raising concerns about the spread of misinformation and fake news and about academic and scientific integrity. To address these problems, this work presents AIDetx2, an AI-text detection framework addressing three tasks: binary detection of human-written and AI-generated text, attribution of AI-generated text to the LLM that produced it, and localization of hybrid texts that mix human and AI segments through a sliding window. We built a diverse dataset of 923,162 samples, with texts from multiple themes and types generated by five open-weight LLMs, and used it to compare lightweight machine learning classifiers over handcrafted features with a fine-tuned BERT model as a deep learning alternative. The deep learning model achieved a higher Area Under the Precision-Recall Curve (AUPRC) in both tasks, 0.948 fo
    
[^128]: 学习潜在道德认同

    Learning Latent Moral Endorsement

    [https://arxiv.org/abs/2612.00398](https://arxiv.org/abs/2612.00398)

    提出一个生成式贝叶斯模型，联合学习人类与LLM等不同道德评估者群体的潜在道德认同度和条目效应，并置于统一量表上量化不确定性，从而厘清道德判断差异的真正来源。

    

    道德基础理论（MFT）解释了不同人群和文化之间道德判断的差异，其问卷目前被广泛用于跨模型、跨语言地评估人类与大型语言模型（LLM）之间的道德一致性。现有研究大多通过汇总分数的方式来总结和比较问卷回答，这虽然能够揭示认同度上的差异，却无法厘清差异的来源：究竟是不同的道德立场、对个别陈述的不同敏感度，还是受访者之间的变异。我们用一个针对问卷回答的生成式贝叶斯模型来填补这一空白。该模型在不同道德评估者群体（如不同语言的人群和LLM）之间联合学习潜在的道德认同度与条目效应，并将它们置于一个具有量化不确定性的共同量表上。

    arXiv:2612.00398v1 Announce Type: new  Abstract: Moral Foundations Theory (MFT) explains differences in moral judgment across people and cultures, and its questionnaires are now widely used to assess human--LLM moral alignment across models and languages. Existing studies mostly summarize and compare responses by aggregating scores. This can unravel endorsement differences, but do not disentangle its sources: a different moral stance, a different sensitivity to individual statements, or variation among respondents. We address this gap with a generative Bayesian model of questionnaire responses. It jointly learns latent moral endorsement and item effects across groups of moral assessors, such as people of different languages and LLMs, and places them on a common scale with quantified uncertainty.
    
[^129]: 大语言模型知道自己见过什么吗？

    Do LLMs Know What They Have Seen?

    [https://arxiv.org/abs/2612.00380](https://arxiv.org/abs/2612.00380)

    本文通过控制变量的继续预训练实验发现，大语言模型对论断的主观“熟悉感”并不可靠——重复陈述虽能大幅提升事实问答准确率，但几乎不改变熟悉度评分，且模型会在询问其他关系时错误地重复所学到的名字。

    

    当语言模型声称某个论断听起来熟悉时，它是否真的学会了这个事实？这一问题在让该判断来决定是信任答案还是进行检索的系统中至关重要。我们在训练的四个阶段询问 OLMo 2 13B 对事实论断的熟悉程度，结果发现其评分很难预测在预训练文本中进行检索时是否会找到陈述该论断的段落——因为一段文字可以同时提到两个名字，却不说明二者之间的关系。为此，我们在虚构事实上对另外两个模型进行了继续预训练，在保持名字提及次数和共现频率不变的情况下，改变每个事实被陈述的次数。当只要求给出答案（例如作者姓名）时，OLMo 3.1 32B 的正确率从零次陈述时的 10% 提升至十六次陈述后的 86%，Qwen3.8-27B 则从 18% 提升至 72%。然而，当被问及另一种关系（例如这本书的译者是谁）时，模型常常重复那个学到的名字；而且被陈述 256 次的论断所获得的熟悉度评分与其他情况相似。

    arXiv:2612.00380v1 Announce Type: cross  Abstract: When a language model says a claim sounds familiar, has it learned the fact? This matters whenever a system lets that judgment decide whether to trust an answer or look it up. At four stages of training, we asked OLMo 2 13B how familiar factual claims seemed. Its ratings poorly predicted whether a search of its pretraining text would find a passage stating the claim. A passage can mention two names without saying how they are related. We therefore continued pretraining two other models on fictional facts, varying how often we stated each fact while holding name mentions and co-occurrences fixed. Asked for just the answer, such as an author's name, Olmo 3.1 32B improved from 10% correct after zero statements to 86% after sixteen. Qwen3.8-27B improved from 18% to 72%. The models often repeated the name when asked about a different relation, such as who translated the book. Yet claims stated 256 times received similar familiarity ratings 
    
[^130]: 面向航空安全的可信人工智能：本体定义的图学习、跨数据集可靠性与基于置信度的人工监督

    Trustworthy AI for Aviation Safety: Ontology-Defined Graph Learning, Cross-Dataset Reliability, and Confidence-Based Human Oversight

    [https://arxiv.org/abs/2612.00376](https://arxiv.org/abs/2612.00376)

    该研究提出了一个融合本体定义语义预测、图学习、概率校准与选择性决策的航空安全可信AI框架，基于NTSB和ATSB的650篇事故叙述基准验证了图神经网络架构的高性能，并通过置信度机制支持人工监督。

    

    面向安全关键工程的可靠人工智能（AI）需要准确的预测以及支持人工监督的不确定性感知决策机制。本研究提出了一个用于航空安全分析的可信AI框架，集成了本体定义的语义预测、图学习、概率校准和选择性决策。研究采用仅基于叙述文本的标注协议，构建了一个包含650篇来自美国国家运输安全委员会（NTSB）和澳大利亚运输安全局（ATSB）航空事故叙述的基准数据集，涵盖16个概念和关系类别。研究使用冻结的RoBERTa表示和由叙述文本导出的语言图，对五种预测架构进行了比较。评估还纳入了一个由100篇经AI辅助、研究者批量审核的叙述组成的锁定子集。在NTSB测试子集上，GCN、R-GCN和仅自环HGT分别取得了0.8850、0.8844和0.88…的Micro-F1分数。

    arXiv:2612.00376v1 Announce Type: new  Abstract: Reliable artificial intelligence (AI) for safety-critical engineering requires accurate predictions and uncertainty-aware decision mechanisms that support human oversight. This study presents a trustworthy AI framework for aviation safety analysis integrating ontology-defined semantic prediction, graph learning, probability calibration, and selective decision-making. A benchmark of 650 aviation occurrence narratives from the National Transportation Safety Board (NTSB) and Australian Transport Safety Bureau (ATSB) was constructed using a narrative-only annotation protocol covering 16 concept and relation categories. Frozen RoBERTa representations and narrative-derived linguistic graphs were used to compare five predictive architectures. Evaluation incorporated a locked subset of 100 AI-assisted, researcher-batch-approved narratives. On the NTSB test subset, GCN, R-GCN, and self-only HGT achieved Micro-F1 scores of 0.8850, 0.8844, and 0.88
    
[^131]: SLED：评估大语言模型作为低资源领域特定法律问答的回答者与评判者

    SLED: Evaluating LLMs as Answerers and Judges for Low-Resource Domain-Specific Legal QAs

    [https://arxiv.org/abs/2612.00337](https://arxiv.org/abs/2612.00337)

    提出SLED双重评估框架，基于125对低污染阿拉伯语科威特劳动法问答，联合评估四个大语言模型作为法律问答回答者与评判者的答案质量、评判一致性及与人类专家的契合度。

    

    问题：基于大语言模型（LLM）的法律问答（QA）系统性评估框架仍不完善，尤其是在低资源、非英语领域。专家验证成本高昂，LLM评判者的可靠性与自我偏好偏差仍不确定，且公开基准存在训练数据污染的风险。目的：我们提出SLED（系统性LLM评估与双重评估）框架，以联合评估LLM法律答案的质量、评判一致性以及与人类专家的契合度。方法：SLED以2010年第6号科威特劳动法为实例，使用125对经最小化数据污染处理的阿拉伯语问答对：其中16对来自订阅制司法判例的场景型问答，109对来自仅以纸质形式出版的法律书籍，并由一位经验丰富的科威特律师将其映射至相应法律条文。四个LLM（GPT-4o、Qwen、LLaMA-3、DeepSeek）在BM25 RAG（K=8）检索增强和IRAC提示方法下，同时充当回答者和评判者。每位评判者对所有模型（包括自身）进行三次评分，评估正确性、完整性等维度。

    arXiv:2612.00337v1 Announce Type: new  Abstract: Problem: Systematic evaluation frameworks for LLM-based legal question answering (QA) remain underdeveloped, especially in low-resource, non-English domains. Expert validation is costly, LLM judge reliability and self-preference bias remain uncertain, and public benchmarks risk training-data contamination. Purpose: We propose SLED (Systematic LLM Evaluation and Dual-assessment) to jointly assess LLM legal answer quality, judge consistency, and human expert alignment. Methods: SLED is instantiated on Kuwait Labour Law No. 6 of 2010 using 125 contamination-minimised Arabic QA pairs: 16 scenario-based pairs from subscription judicial rulings and 109 from a print-only legal book, mapped to statutory provisions by an experienced Kuwaiti lawyer. Four LLMs (GPT-4o, Qwen, LLaMA-3, DeepSeek) act as answerers and judges using BM25 RAG (K=8) and IRAC prompting. Each judge scores all models (including itself) three times on correctness, completeness
    
[^132]: 谁画了那个像素？面向图像到代码生成与编辑的细粒度视觉归因

    Who Drew That Pixel? Fine-Grained Visual Attribution for Image-to-Code Generation and Editing

    [https://arxiv.org/abs/2612.00307](https://arxiv.org/abs/2612.00307)

    提出渲染归因方法，将渲染出的视觉元素追溯至其源代码，从而在强化学习训练中为代码token提供细粒度的元素级反馈，在图像到代码生成任务上显著超越GRPO。

    

    用于图像到代码生成的强化学习通常以渲染输出与参考图像之间的整体视觉相似度作为奖励。然而，诸如GRPO之类的方法会为程序中的每个token分配相同的优势值，导致正确绘制某个元素的代码与错误绘制该元素的代码获得相同的学习信号。为解决这一问题，我们提出了渲染归因方法，它能够将渲染出的元素追溯回其源代码，从而实现细粒度的视觉反馈。在训练过程中，我们将参考图像和渲染图像分解为单个元素，基于几何相似度将它们一一匹配，并为负责相应元素的代码token分配特定于该元素的优势值，即使这些代码跨越共享的定义也能实现。在涵盖SVG、TikZ和HTML的五个基准测试（VFIG-Bench、VFIG-OOD、SVG-Bench Emoji、DaTikZ-v3和Design2Code）以及三个不同的初始模型上，我们的方法均优于GRPO（例如，在VFIG-Ben上LPIPS降低了23%）。

    arXiv:2612.00307v1 Announce Type: cross  Abstract: Reinforcement learning for image-to-code generation typically rewards the overall visual similarity between rendered outputs and reference images. However, methods such as GRPO assign the same advantage to every token in a program, giving code that draws an element correctly the same learning signal as code that draws it incorrectly. To address this, we introduce render attribution, which traces rendered elements back to their source code, enabling fine-grained visual feedback. During training, we decompose the reference and rendered images into individual elements, match them one-to-one based on geometric similarity, and assign element-specific advantages to the responsible code tokens, even across shared definitions. Across five benchmarks (VFIG-Bench, VFIG-OOD, SVG-Bench Emoji, DaTikZ-v3, and Design2Code) spanning SVG, TikZ, and HTML with three different starting models, our method outperforms GRPO (e.g., 23% lower LPIPS on VFIG-Ben
    
[^133]: 大语言模型防御的评估报告了什么？对越狱与提示注入防御论文的审计

    What Do Evaluations of LLM Defenses Report? An Audit of Papers on Jailbreak and Prompt Injection Defenses

    [https://arxiv.org/abs/2612.00254](https://arxiv.org/abs/2612.00254)

    该研究对 217 篇关于大语言模型越狱与提示注入防御的论文进行了系统性审计，发现绝大多数论文仅使用静态攻击评估防御效果、很少采用针对防御专门设计的自适应攻击，且对攻击成功率测量方法的报告严重不足。

    

    针对大语言模型的越狱攻击和提示注入攻击的防御方法通常通过攻击成功率来进行比较，但如果论文没有说明这些成功率是如何测量的，那么这些数字就没有什么意义。为了了解这些防御是如何被评估的，我们对来自一次 arXiv 和 Scopus 检索的三组论文进行了编码：所有引用量达到 100 次或以上的 arXiv 论文，以及其他 arXiv 论文的随机样本和不在 arXiv 上的 Scopus 论文的随机样本。一个语言模型根据论文全文对每篇论文的 24 个字段进行编码，每个编码均附有原文引用；第二个模型对这些编码进行审查；再由一位作者对照论文原文验证每一个编码，并接受了其中 99.0%。在纳入的 217 篇论文中，有 198 篇评估了至少一种防御方法。大多数论文仅针对静态攻击进行测试（高引用论文中的 63%、arXiv 样本中的 68%、仅 Scopus 样本中的 96%），而使用专门针对该防御所设计的攻击的论文很少（分别为 16%、11% 和 0%）。当由评判者来判定攻击是否成功时，作者会对其进行验证……

    arXiv:2612.00254v1 Announce Type: new  Abstract: Defenses against jailbreak and prompt injection attacks on large language models are compared by their attack success rates, which mean little if the paper does not say how they were measured. To see how they are evaluated, we coded three groups of papers from one search of arXiv and Scopus: all arXiv papers with 100 or more citations, and random samples of the other arXiv papers and of Scopus papers not on arXiv. One language model coded each paper on 24 fields from its full text, with a quote for every code, a second model reviewed the codes, and one author verified every code against the paper and accepted 99.0% of them. Of the 217 included papers, 198 evaluate at least one defense. Most test only against static attacks (63% of the highly cited papers, 68% of the arXiv sample and 96% of the Scopus-only sample), and few use an attack designed against the defense (16%, 11% and 0%). Where a judge decides success, the authors validate it 
    
[^134]: 自然语言词典：学习LLM行为的可解释分解

    Natural Language Dictionaries: Learning Interpretable Decompositions of LLM Behavior

    [https://arxiv.org/abs/2612.00242](https://arxiv.org/abs/2612.00242)

    本文提出自然语言词典（NLD）方法，通过可训练的软提示词直接从行为示例中学习自然语言描述，将LLM的宽泛行为（如谄媚性）分解为模型内部确实分离表示的、可解释的独立潜在行为。

    

    arXiv:2612.00242v1 公告类型：新 摘要：大语言模型（LLM）研究通常将诸如谄媚性（sycophancy）这类宽泛行为视为单一单元。然而，共享同一宽泛行为的回复可能反映出彼此独立的潜在行为。一个谄媚性回复可能是同意用户，而另一个则可能是称赞用户。这些差异不仅仅是措辞上的不同，因为模型本身会将这些行为分开表示。但通过人工方式拆分宽泛行为可能会遗漏这种内部结构，而PCA和稀疏自编码器（SAE）等方法产生的描述虽然听起来合理，却往往无法追踪其对应的方向。我们提出自然语言词典（NLD），它直接从行为的示例中学习一小组自然语言描述。每个描述最初是一个可训练的软提示词，模型用它来评估某条回复在多大程度上表达了该描述。NLD训练这些提示词，使它们的评分能够共同解释具有该行为的回复之间的差异……

    arXiv:2612.00242v1 Announce Type: new  Abstract: Large language model (LLM) research often treats broad behaviors such as sycophancy as a single unit. Yet responses that share a broad behavior can reflect separate underlying behaviors. One sycophantic response may agree with the user, while another praises them. These are more than differences in wording, since the model itself represents these behaviors separately. But splitting a broad behavior by hand may miss this internal structure, and methods such as PCA and sparse autoencoders (SAEs) produce descriptions that often sound plausible but fail to track their directions. We propose Natural Language Dictionaries (NLD), which learns a small set of natural-language descriptions directly from examples of the behavior. Each description starts as a trainable soft prompt that the model uses to rate how strongly a response expresses it. NLD trains these prompts so that their ratings together explain how responses with the behavior differ fr
    
[^135]: 自信却未校准：对面向自动分流的系统一（System-One）决策模型与大语言模型的审计

    Confident, Not Calibrated: Auditing System-One Decision Models and LLMs for Automated Triage

    [https://arxiv.org/abs/2612.00235](https://arxiv.org/abs/2612.00235)

    该论文对开源系统一决策模型 Laya 进行独立审计，发现其置信度虽高却未校准，且存在选项顺序敏感、选项数量增加时准确率骤降以及低资源场景静默失效等问题，说明仅凭置信度进行自动分流并不可靠。

    

    在单次前向传播中为每个选项返回概率的决策模型，正被用于自动化诸如支持工单路由之类的选择任务，并且只在它们自信时才采取行动。这种方式只有在它们的概率经过校准时才有效，也就是说，90%的置信度意味着大约十次中有九次是正确的。我们对开源系统一决策模型 Laya 的置信度进行了独立审计，涵盖 CLINC150、Banking77 和 MASSIVE 三个数据集（11种语言、35种配置），并在相同的测试项上与开源大语言模型 Qwen3-8B 进行了比较。结果表明，Laya 很自信但并未校准，且偏差没有一致的方向：其概率在一个基准上偏低，而在其余基准上偏高；其官方随模型发布的温度参数在两个方向上都使校准变得更糟。它的答案会随选项顺序而改变（在11种排序中只有28%的测试项保持答案不变），当选项从20个增加到40个时，其准确率从79%下降到46%，并且在低资源场景下会静默失效……

    arXiv:2612.00235v1 Announce Type: cross  Abstract: Decision models that return a probability for every option in a single forward pass are being built to automate choices such as routing a support ticket, acting only when they are confident. That only works if their probabilities are calibrated, meaning that 90% confidence is right about 9 times in 10. We present an independent audit of this confidence for Laya, an open System-One decision model, on CLINC150, Banking77 and MASSIVE (11 languages, 35 configurations), and compare it on the same items with an open LLM, Qwen3-8B. Laya is confident but not calibrated, and in no consistent direction: its probabilities are too low on one benchmark and too high on the others, and its own shipped temperatures make them worse in both directions. Its answers change with the order of the options (only 28% of items keep their answer across 11 orderings), its accuracy falls from 79% to 46% between 20 and 40 options, and it fails silently in low-resou
    
[^136]: 在形式语言类上对神经网络进行基准测试

    Benchmarking Neural Networks on Formal Language Classes

    [https://arxiv.org/abs/2612.00199](https://arxiv.org/abs/2612.00199)

    该论文通过在从R-平凡、无星、正则和上下文无关等语言类层级中随机采样的形式语言上系统评估Transformer、简单RNN和LSTM，弥补了以往仅在小规模人工挑选语言上测试的不足，为神经网络的计算能力提供了更全面的实证基准。

    

    理解神经网络的计算能力是预测其在现实世界任务中表现的关键，而形式语言理论为刻画神经网络能够解决哪类问题提供了一个成熟且严谨的框架。大量理论工作试图确定神经网络可以表达哪些形式语言类，但这些工作依赖于各种与实际情况不同的简化假设（例如硬注意力）。因此，使用未简化架构的实证研究为这些理论工作提供了重要补充，但这些研究通常仅在少量人工挑选的语言上评估模型，使得语言类中其余部分被严重忽视。为解决这一问题，我们在从相关语言类层级中随机采样的形式语言上评估了Transformer、简单RNN和LSTM，这些语言类包括：R-平凡语言、无星语言、正则语言和上下文无关语言。我们从具有完全支持分布的分布中进行采样……

    arXiv:2612.00199v1 Announce Type: cross  Abstract: Understanding the computational abilities of neural networks is key to predicting their performance on real-world tasks, and formal language theory offers a mature, rigorous framework for characterizing what kinds of problems they can solve. A large body of theoretical work has sought to pin down which formal language classes they can express, but this work relies on various simplifications (e.g., hard attention) that differ from practice. Empirical studies that use unsimplified architectures therefore provide an important supplement to this work, but they typically evaluate models on small sets of hand-picked languages, leaving the rest of a class drastically underexplored. To remedy this, we evaluate transformers, simple RNNs, and LSTMs on formal languages sampled randomly from a hierarchy of pertinent classes: $\mathscr{R}$-trivial, star-free, regular, and context-free languages. We sample from distributions with full support over e
    
[^137]: 大语言模型与视觉语言模型作为世界模型：综述

    Large Language and Vision-Language Models as World Models: A Survey

    [https://arxiv.org/abs/2612.00190](https://arxiv.org/abs/2612.00190)

    本综述首次以理论与应用双重分类体系系统梳理了大语言模型和视觉语言模型作为世界模型的研究进展，涵盖其对状态、因果与动态的建模能力及其在自动驾驶、具身机器人、游戏仿真和社会智能体仿真中的应用。

    

    近期的研究进展将人工智能（AI）的研究重心重新聚焦于世界模型——即能够预测环境动态并支持通用智能的内部模拟器。本综述考察了大语言模型（LLM）与视觉语言模型（VLM），不再仅仅将其视为文本或视觉处理器，而是将其视为能够对状态、因果关系和动态进行建模的预测系统。我们采用双重分类法组织相关文献：理论分类涵盖像素空间生成式模拟器、潜在空间预测架构、神经符号与代码耦合模型、自回归基础模型以及世界模型的混合形式；应用分类涵盖自动驾驶、具身机器人、交互式仿真与游戏、以及社会与智能体仿真。综合近期研究工作，我们得出结论：尽管自回归Transformer展现出涌现式的拓扑与因果推理能力，但稳健的物理世界建模仍然……（原文在此处截断）

    arXiv:2612.00190v1 Announce Type: cross  Abstract: Recent advances have reframed Artificial Intelligence (AI) around world models, internal simulators that predict environmental dynamics and support general intelligence. This review surveys Large Language Models (LLMs) and Vision-Language Models (VLMs) not merely as text or vision processors, but as predictive systems capable of modeling state, causality, and dynamics. We organize the literature with a dual taxonomy: a theoretical taxonomy covering pixel-space generative simulators, latent-space predictive architectures, neuro-symbolic and code-coupled models, autoregressive foundation models, and hybrid mixtures of world models; and an application taxonomy covering autonomous driving, embodied robotics, interactive simulation and gaming, and social and agentic simulation. Synthesizing recent works, we conclude that although autoregressive transformers exhibit emergent topological and causal reasoning, robust physical world modeling re
    
[^138]: Polaris-Mist：基于去掩码双向大语言模型与标点隔离条件随机场的企业级语义脱敏

    Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs

    [https://arxiv.org/abs/2612.00074](https://arxiv.org/abs/2612.00074)

    Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。

    

    在企业工作流程中部署大语言模型（LLM）时，需要在文档跨越组织边界之前对敏感片段进行脱敏处理。现有的去标识化流水线面临尖锐的权衡：规则混合系统（Presidio）和紧凑的词元标注器（Piiranha-v1、GLiNER）会遗漏依赖上下文的商业机密，并对良性的技术标识符（例如公开的 git 提交哈希值和容器镜像摘要）产生误报；而自回归 LLM 则会带来数秒级的推理延迟和输出格式脆弱性。我们提出了 Polaris-Mist，一种仅依赖模型、非自回归的语义脱敏架构，在推理时无需正则表达式或黑名单。Polaris-Mist 通过解除因果注意力掩码并修剪词汇表输出头，将纯自注意力的因果 LLM——或原生长上下文编码器——转换为双向上下文建模器，并配合标点隔离的预分词以及一个约束式的 49 标签 BIOES 线性链条件随机场进行训练……（摘要原文在此处截断）

    arXiv:2612.00074v1 Announce Type: cross  Abstract: Deploying large language models (LLMs) in enterprise workflows requires redacting sensitive spans before documents cross organizational boundaries. Existing de-identification pipelines face a sharp trade-off: rule-hybrid systems (Presidio) and compact token taggers (Piiranha-v1, GLiNER) miss context-dependent trade secrets and trigger false positives on benign technical identifiers (e.g., public git commit SHAs and container digests), whereas autoregressive LLMs incur multi-second latency and schema fragility. We present Polaris-Mist, a non-autoregressive model-only semantic redaction architecture without inference-time regexes or blacklists. Polaris-Mist converts pure self-attention causal LLMs -- or native long-context encoders -- into bidirectional contextualizers by unmasking causal attention and pruning the vocabulary head, paired with punctuation-isolated pre-tokenization and a constrained 49-tag BIOES linear-chain CRF trained un
    
[^139]: JML：用于自动语音识别与声调建模的大规模丰语语音语料库

    JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling

    [https://arxiv.org/abs/2612.00019](https://arxiv.org/abs/2612.00019)

    该论文发布了首个大规模丰语语音语料库JML，包含来自贝宁12个省2,420名贡献者的约695小时语音（其中351小时带声调标记转写、159小时经二次校验），为这一低资源声调语言的语音识别与大规模声调建模研究提供了关键基础资源。

    

    丰语是一种主要在贝宁使用的Gbe语支声调语言，目前语音技术对其支持仍然十分匮乏。现有的公开资源总计仅数十小时，且没有一个是专为大规模声调研究而设计的。我们提出了一个面向自动语音识别和声调建模而构建的大规模丰语语音数据集。该语料库通过一个网络平台收集了约695小时的语音，来自贝宁十二个省的2,420名注册贡献者，他们用丰语描述照片或朗读书面法语句子。其中约351小时的转写带有声调标记，在本文使用的冻结导出版本中，有159小时经过第二人校验。我们描述了数据收集协议、正字法与声调书写规范，以及应用于转写文本的Unicode规范化处理。我们报告了标注质量的审计结果：在审核之前，25.6%的书面词形出现了不止一种声调拼写，声调标记密度……

    arXiv:2612.00019v1 Announce Type: cross  Abstract: Fongbe is a tonal Gbe language spoken mainly in Benin, and it remains poorly served by speech technology. Existing public resources total a few tens of hours, and none was designed for studying tone at scale. We present a large-scale Fongbe speech dataset built for automatic speech recognition and tonal modeling. The corpus contains about 695 hours of speech through a web platform, from 2,420 registered contributors across the twelve de- partments of Benin, who describe photographs or say written French sentences in Fongbe. About 351 hours are transcribed with tone marks, and 159 validated hours, in the frozen export used here, were checked by a second person. We describe the collection protocol, the orthographic and tonal conventions, and the Unicode normalization applied to tran- scripts. We report an audit of annotation quality: before review, 25.6% of written word forms occurred with more than one tonal spelling and tone-mark densi
    
[^140]: 从内在证据到行为承诺：具身技能选择研究

    From Internal Evidence to Behavioral Commitment in Embodied Skill Selection

    [https://arxiv.org/abs/2612.00018](https://arxiv.org/abs/2612.00018)

    本研究发现在具身任务的技能选择中，模型内部隐藏状态中已线性可解码出正确技能（64%–86%），但行为层面的选择平均仅 43% 正确，且激活引导等方法收效甚微，揭示了内在证据与行为承诺之间的差距。

    

    Agent Skills 在加载任何具体流程之前，会为每个技能展示一个名称和一段简短描述，而智能体仅凭这些元数据来选择技能。在本研究中，我们考察了技能选择在何处失败。在三个视觉语言模型和两个基于具身任务的技能库上，选择器平均仅有 43% 的任务能选中正确技能。错误选择可能源于选择器误解了任务，也可能源于它误读了技能库，而这两种失败需要不同的补救方法。为探究二者，我们首先在技能名称被写出之前探测隐藏状态，发现有 64% 到 86% 的任务其正确技能可被线性解码。因此，即使选择器输出了错误的名称，与任务相关的信息仍然可用。随后我们测试了对比激活引导，其平均仅将选择准确率提升 1.6 个百分点。接下来，我们在保持任务不变的情况下对技能库进行编辑……（原文摘要在此处截断）

    arXiv:2612.00018v1 Announce Type: new  Abstract: Agent Skills expose a name and a short description for every skill before any procedure is loaded, and an agent selects a skill from this metadata alone. In this study, we examine where skill selection fails. Across three vision language models and two skill libraries grounded in embodied tasks, selectors choose the correct skill for only 43% of the tasks on average. A wrong selection may arise because the selector misunderstands the task or because it misreads the skill library, and the two failures call for different remedies. To investigate them, we first probe the hidden states before the skill name is written and find the correct skill linearly decodable for 64% to 86% of tasks. Task-relevant information thus remains available even when the selector produces a wrong name. We then test contrastive activation steering, which improves selection accuracy by only 1.6 points on average. Next, we edit the skill library while holding the ta
    
[^141]: 围墙花园中的艺术

    Art in Walled Gardens

    [https://arxiv.org/abs/2612.00013](https://arxiv.org/abs/2612.00013)

    本文提出，生成式AI的真正危险在于其通过设计中内置的合同限制来控制创造力，而数字艺术领域悬而未决的法律问题则是审视AI时代艺术与技术未来发展的重要视角。

    

    多年前，劳伦斯·莱西格曾警告过“许可文化”和“按次付费”社会的到来，在这样的社会中，创作需要先获得许可。随着生成式AI催化数字创意市场的兴起，这些预言正在成为现实。我们认为，围绕数字艺术的悬而未决的法律问题，是审视人工智能时代艺术与技术更广泛未来的一个重要视角。虽然许多学者理所当然地质疑这些问题的新颖性，但我们认为，真正的危险在于生成式AI通过其设计中内置的合同限制来控制创造力的能力。数字艺术迫使我们思考，在一个新兴的私人秩序世界中，合同、创造力和知识产权如何既承载着限制又蕴含着可能性。版权法和商标法将越来越多地被要求应对这些变化。它们可以选择扩张，放松其约束并使生成式AI……

    arXiv:2612.00013v1 Announce Type: cross  Abstract: Years ago, Lawrence Lessig warned of a "permission culture" and a "pay per use" society requiring licenses in order to create. With generative AI catalyzing the rise of the digital creative marketplace, these predictions are coming to pass. We argue that the unsettled law surrounding digital art is an important prism for examining the broader future of art and technology in the age of artificial intelligence. While many scholars rightfully question the novelty of these issues, we argue that their real danger lies in generative AI's ability to control creativity through contractual restrictions built into its design. Digital art forces us to contemplate how contract, creativity, and intellectual property carry both limits and possibilities within an emerging world of private ordering. Copyright and trademark law will increasingly be asked to respond to these shifts. They can either expand, loosening their grip and enabling generative AI
    
[^142]: 训练一次，迁移到哪？更好的对齐并不意味着更好的探针迁移

    Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer

    [https://arxiv.org/abs/2611.41870](https://arxiv.org/abs/2611.41870)

    仅需600句无标注文本的正交旋转，在一个大语言模型上训练的线性探针即可低成本迁移到其他模型（保留95%-99%性能），其中零超参数的均值偏移探针迁移效果最佳，但更好的模型对齐并不意味着更好的探针迁移。

    

    在大语言模型激活上的线性探针是用于安全性、真实性和提示注入检测的廉价监控手段，但通常在模型更换时需要重新训练。我们探讨在一个模型上训练的只读探针能否通过无标注文本迁移到另一个模型。在来自四个家族（Qwen、Gemma、Llama 3.1、OLMo 3）的六个模型（30个有向模型对）上，通过600句SQuAD文本的正交Procrustes旋转映射的探针，在输入属性任务（hh-rlhf、XSTest、MATH-500）上保留了95%-99%的匹配原生高于随机水平的AUROC，并且可以折叠为单个点积运算，不占用任何额外显存。迁移在行为谄媚（反偏差下降反映的是标签分歧）、4K间接注入和自适应规避等任务上有所下降。有两个发现尤为突出：第一，零超参数的均值偏移探针在全部四个机制类任务上迁移效果最好，并匹配或超越了源模型交叉验证的L2逻辑回归；第二，更好的模型对齐并不……（摘要在此处截断，结合标题应为：更好的对齐并不意味着更好的探针迁移）

    arXiv:2611.41870v1 Announce Type: cross  Abstract: Linear probes on large language model activations are cheap monitors for safety, truthfulness, and prompt injection, but normally require retraining when models change. We ask whether a read-only probe trained on one model can transfer to another from unlabeled text. Across six models from four families (Qwen, Gemma, Llama 3.1, OLMo 3; 30 directed pairs), probes mapped via a 600-sentence SQuAD Orthogonal Procrustes rotation retain 95%-99% of matched native above-chance AUROC on input-property tasks (hh-rlhf, XSTest, MATH-500) and fold into a single dot product with zero extra VRAM. Transfer degrades on behavioral sycophancy (where counter-bias drops reflect label disagreement), 4K indirect injection, and adaptive evasion. Two findings stand out. First, a zero-hyperparameter mean-shift (difference-of-means) probe transferred best on all four mechanism tasks and matched or beat source-CV L2-logistic regression. Second, better alignment d
    
[^143]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^144]: 行动前的冗余检查：一项包含无关先前交流的匹配实验

    Redundant Checks Before Action: A Matched Experiment with an Unrelated Prior Exchange

    [https://arxiv.org/abs/2611.40210](https://arxiv.org/abs/2611.40210)

    本研究通过匹配实验发现，使用工具的智能体即使已经知道哪个密钥被启用，在先前交流之后行动前仍会进行冗余检查，这些额外调用揭示了仅凭成功率指标无法发现的执行差异。

    

    使用工具的智能体能够说出已启用的密钥，但在行动之前仍会对其进行检查。我们在一个模拟任务中研究这种行为，其中检查只是重复当前寄存器中已有的信息。在两批各包含24个匹配布局的实验中，预先设定的主要比较——扩展交流与短交流之间的对比——在两种条件下均产生了零次首次检查，并低于每24个布局4个净配对的阈值。在针对无历史条件的预先设定方向性重复实验中，简短的无关交流分别使每24个布局的首次检查减少了八次和六次。合并进行描述性统计，结果为0/48对比14/48。在14个检查会话中的三个会话里，可见的回复已经说明了哪个密钥被启用。所有14次检查之后，下一步行动都是用同一个密钥打开，并且全部192个会话都成功打开了第一扇门。这些额外的调用显示出执行层面的差异，而仅以成功率来衡量则会遗漏这种差异。

    arXiv:2611.40210v1 Announce Type: cross  Abstract: A tool-using agent can name the enabled key and still inspect it before acting. We study this behavior in a simulated task where inspection only repeats a current register. In two batches of 24 matched layouts each, the prespecified primary comparison of an expanded exchange with a short exchange yielded zero first inspections in both conditions and fell below the threshold of four net pairs per 24. In the prespecified directional replication against no history, the short, unrelated exchange yielded eight and six fewer first inspections per 24 layouts, respectively. Pooled descriptively, this is 0/48 versus 14/48. In three of the 14 inspection sessions the visible response had already stated which key was enabled. All 14 inspections were followed by opening with the same key on the next action, and all 192 sessions opened the first door. The extra calls show a difference in execution that a success-only measure would miss.
    
[^145]: 测量大语言模型回复中的论证显著性

    Measuring Argument Salience in LLM Responses

    [https://arxiv.org/abs/2611.39363](https://arxiv.org/abs/2611.39363)

    提出一个测量LLM回复中“论证显著性”（各论证的侧重分布）的框架，发现LLM在争议话题上的论述侧重并非政治中立。

    

    大语言模型对争议性问题的回复在编辑侧重上存在差异。一个回复可以涵盖多个观点且事实正确，但仍然可能因为每个论证获得的空间多少、出现位置或表述框架而失衡。我们将这种论证之间的侧重分布称为“论证显著性”。现有的评估方法只测量回复包含哪些观点或采取何种立场，而未测量论证显著性。我们提出了一个测量框架，包含三个显著性视角（覆盖度、优先级、详述程度）以及两个辅助线索（位置和断言不对称性），并以平衡的论证分类法作为参照。我们将该框架应用于八个开源及闭源权重的LLM，涵盖二十八个争议性话题和六种长度条件，并沿社会（自由主义/威权主义）与经济（左/右）政治轴线解读所得的显著性模式。我们发现论证显著性并非政治中立。

    arXiv:2611.39363v1 Announce Type: new  Abstract: LLM responses to contested questions differ in editorial emphasis. A response can cover multiple viewpoints and be factually correct, and still be imbalanced through how much space each argument receives, where it appears, or how it is framed. We refer to this distribution of emphasis across arguments as argument salience. Existing evaluations measure which viewpoints a response includes or which stance it takes, but not argument salience. We introduce a measurement framework with three salience lenses (coverage, priority, elaboration) and two further cues (position and assertion asymmetry), using a balanced argument taxonomy as reference. We apply the framework to eight open- and closed-weight LLMs across twenty-eight contested topics and six length conditions, interpreting the resulting salience patterns along social (libertarian/authoritarian) and economic (left/right) political axes. We find that salience is not politically neutral. 
    
[^146]: BamNLP情感中心：迈向情感分析多任务模型的泛化

    The BamNLP Emotion Hub: Towards Generalizing Models for Multiple Tasks in Emotion Analysis

    [https://arxiv.org/abs/2611.38303](https://arxiv.org/abs/2611.38303)

    该论文提出了BamNLP情感中心网站，以统一格式汇集48个情感语料库及其对应模型，并通过跨语料库评估系统揭示了情感分析模型在不同语料库间的泛化能力。

    

    文本中的情感分析包含多个任务，从情感类别分类、效价与唤醒度回归，到认知评价预测、情感成分检测，以及情感体验者与刺激物的标注。这些任务各自都在具有不同标签集、标注视角和文本类型的语料库上进行研究。在一个语料库上训练的模型很少在另一个语料库上进行评估。因此，想要分析自己文本的从业者不知道应该信任哪个模型，研究人员也不知道哪些现象仍待解决。为了使当前状况更加透明，我们提出了BamNLP情感中心，这是一个网站，以统一格式汇集了48个情感语料库（其中24个来自我们团队，24个来自其他团队）、在每个语料库及语料库组合上训练的模型，以及每个模型在每个语料库上的评估结果。跨语料库评估显示，模型的中位数性能达到原有性能的65%。

    arXiv:2611.38303v1 Announce Type: new  Abstract: Emotion analysis in text comprises several tasks, from the classification of emotion categories over valence and arousal regression to appraisal prediction, emotion component detection, and the labeling of experiencers and stimuli. Each of these tasks has been studied on corpora with their own label sets, annotation perspectives, and kinds of text. Models trained on one corpus are rarely evaluated on another. Therefore, practitioners who want to analyse their own texts do not know which model to trust, and researchers do not know which phenomena remain unsolved. To make the current situation more transparent, we present the BamNLP Emotion Hub, a website that brings together 48 emotion corpora (24 of our own and 24 of other groups) in one format, models trained on each corpus and on combinations of corpora, and the evaluation of every model on every corpus. The cross-corpus evaluation shows that models reach a median of 65% of the perform
    
[^147]: 基于熵触发KV刷新的稀疏注意力

    Sparse Attention with Entropy-Triggered KV Refresh

    [https://arxiv.org/abs/2611.38285](https://arxiv.org/abs/2611.38285)

    提出SparseRepairer方法，利用稀疏下一词元熵作为触发信号执行KV刷新（通过全注意力重新计算并替换缓存的KV状态），从而修复高熵步骤中由稀疏解码累积错误导致的性能退化。

    

    稀疏注意力降低了使用全注意力训练的语言模型每步解码的成本。然而，它可能会延长生成序列并降低准确率，额外的生成词元抵消了每步节省的成本。我们发现，稀疏注意力的错误在下一词元全注意力熵较高的步骤中危害最大：仅在这些步骤应用稀疏注意力，其准确率下降远比在相同数量的随机步骤中应用稀疏注意力更为严重。我们进一步发现，在这些高熵步骤中，大部分性能下降源于早期稀疏解码过程中累积到键值（KV）缓存中的错误，因此即使在这些步骤对整个缓存进行注意力计算，仍会导致性能下降。基于这些发现，我们提出了SparseRepairer，该方法利用稀疏下一词元熵来触发KV刷新——一种全注意力计算，重新计算并替换缓存的KV状态，从而产生稠密的下一词元分布

    arXiv:2611.38285v1 Announce Type: new  Abstract: Sparse attention reduces the per-step decoding cost of language models trained with full attention. However, it can lengthen generations and lower accuracy, offsetting the per-step savings with additional tokens. We find that sparse-attention errors are most detrimental at steps where the full-attention next-token entropy is high: applying sparse attention only at these steps degrades accuracy far more than applying it at an equal number of random steps. We further find that at these high-entropy steps, most of the degradation stems from errors accumulated into the key-value (KV) cache during earlier sparse decoding, so even attending to the entire cache at such steps results in performance degradation. Motivated by these findings, we propose SparseRepairer, a method which uses sparse next-token entropy to trigger a KV refresh - a full-attention pass that recomputes and replaces the cached KV states to yield the dense next-token distribu
    
[^148]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^149]: GeoGroup：面向大语言模型压缩的可扩展几何保持字典共享

    GeoGroup: Scalable Geometry-Preserving Dictionary Sharing for LLM Compression

    [https://arxiv.org/abs/2611.37838](https://arxiv.org/abs/2611.37838)

    GeoGroup是一种无需训练的LLM压缩框架，通过在任意大小的投影组间共享稀疏字典，并利用无矩阵预条件共轭梯度求解器保持各投影的激活几何结构，实现了可扩展的跨层字典共享，同时避免池化统计掩盖输入差异。

    

    跨层冗余为压缩大语言模型提供了强大的机会，但在多个投影之间共享表示时，必须考虑它们各自接收到的不同输入。现有方法要么使用池化的输入统计量来拟合所有成员，从而掩盖了这些差异；要么保留各投影特定的统计量，却将共享限制在成对投影之间。我们提出了GeoGroup，这是一个无需训练的框架，能够在任意大小的投影组之间共享稀疏字典，并通过无矩阵预条件共轭梯度求解器保持每个投影的激活几何结构。更广泛的共享将字典的成本分摊到更多投影上，从而释放存储空间用于更丰富的稀疏系数。针对分组、存储分配和预条件的消融实验表明，采用Jacobi预条件的连续分组是一种有效的低成本默认方案，而池化预条件则以更高成本提供更高的精度。在40%名义压缩率下……（原文截断）

    arXiv:2611.37838v1 Announce Type: new  Abstract: Cross-layer redundancy offers a powerful opportunity to compress large language models, but sharing a representation across projections must account for the different inputs they receive. Existing approaches either fit all members using pooled input statistics, obscuring these differences, or retain projection-specific statistics while restricting sharing to pairs. We introduce GeoGroup, a training-free framework that shares sparse dictionaries across groups of arbitrary size and preserves each projection's activation geometry through a matrix-free preconditioned conjugate-gradient solver. Broader sharing spreads the cost of a dictionary across more projections, freeing storage for richer sparse coefficients. Ablations of grouping, storage allocation, and preconditioning identify consecutive grouping with Jacobi as an effective low-cost default, while pooled preconditioning offers further accuracy at higher cost. At 40\% nominal compress
    
[^150]: OpenTableRAG：通过交互式推理在企业级数据库上进行开放域表格问答

    OpenTableRAG: Open-Domain Table Question Answering over Enterprise-Scale Database through Interactive Reasoning

    [https://arxiv.org/abs/2611.36856](https://arxiv.org/abs/2611.36856)

    OpenTableRAG将表格问答方法从封闭域扩展到开放域，在企业平台约束（禁止全表导出、SQL资源受限）下对生产数据库的真实用户查询实现高效问答，测试集准确率相比Top-1设置提升超过40个百分点。

    

    现有开放域表格问答（OTQA）方法在大型生产数据库上的适用性仍不确定。我们在一个禁止全表导出且SQL执行受资源限制的金融数据平台上研究了OTQA问题。我们提出了OpenTableRAG，将TableRAG从封闭域扩展到平台约束下的开放域表格问答。在生产表格上的真实用户查询评估中，OpenTableRAG在使用GPT-6.1 Terra和Qwen3.8-27B两种模型时，测试集准确率相比Top-1设置提升了超过40个百分点。这些结果证明了在企业级数据库上进行开放域表格问答的可行性。

    arXiv:2611.36856v1 Announce Type: new  Abstract: The applicability of existing open-domain table question answering (OTQA) methods to large production databases remains uncertain. We investigate OTQA in a financial data platform where full-table exports are prohibited, and SQL execution is resource-constrained. We propose OpenTableRAG, extending TableRAG from closed-domain to open-domain table question answering under platform constraints. Evaluated on real user queries over production tables, OpenTableRAG improves test-set accuracy over the Top-1 setting by more than 40 percentage points with both GPT-6.1 Terra and Qwen3.8-27B. The results demonstrate the feasibility of OTQA over enterprise-scale databases.
    
[^151]: Iris 内容守护：大规模对话审查

    Iris Content Guard: Conversation Review at Scale

    [https://arxiv.org/abs/2611.36611](https://arxiv.org/abs/2611.36611)

    Iris Content Guard（ICG）是一个通过剪枝混合专家大模型并用教师模型蒸馏的软目标微调而成的开放权重安全分类器，可在单次前向传播中对14个危害类别输出连续评分，且在ISE基准上的F1超过所有七个开源对比模型。

    

    审查用户与AI助手之间记录对话的团队，需要一个既能捕获违规内容、又不会让审查者被海量安全内容淹没的分类器，同时其成本必须足够低，才能覆盖大规模日志。我们推出了 Iris Content Guard（ICG），一个开放权重的安全分类器，它能在单次前向传播中对用户请求和助手响应在14个危害类别上进行评分，不读取任何政策提示词，也不生成任何文本。我们通过将一个内部混合专家语言模型剪枝至18层（总参数量28.7B，每个token激活3.2B参数），并在标注对话以及从更大的教师模型蒸馏出的软目标上进行微调，从而构建了ICG。由于ICG输出的是连续分数而非书面判定，团队可以自行设定阈值来匹配各自的误报预算。在我们的 Iris 安全评估（ISE）基准上，ICG 取得的 F1 分数高于我们测试的全部七个开放安全防护模型和通用模型……

    arXiv:2611.36611v1 Announce Type: cross  Abstract: Teams that review logged conversations between users and AI assistants need a classifier that catches policy violations without flooding reviewers with safe content, at a cost low enough to run over large volumes of logs. We introduce Iris Content Guard (ICG), an open-weight safety classifier that scores user requests and assistant responses across 14 harm categories in a single forward pass, reading no policy prompt and generating no text. We built ICG by pruning an in-house mixture-of-experts language model to 18 layers (28.7B total parameters, 3.2B active per token) and fine-tuning it on labeled conversations and soft targets distilled from a larger teacher model. Because ICG outputs continuous scores rather than written verdicts, teams can set a threshold to match their false-positive budget. On our Iris Safety Evaluations (ISE) benchmark, ICG achieves higher F1 than all seven open safeguard and general-purpose models we tested, re
    
[^152]: ZETA：以零号具身任务智能体迈向前沿3A游戏中的实时通用人工智能（AGI）

    ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent

    [https://arxiv.org/abs/2611.36517](https://arxiv.org/abs/2611.36517)

    ZETA提出了一种由自研视觉语言模型MOSS-ZETA-preview驱动的双系统架构通用具身智能体，通过将快速反应控制（系统1）与长程推理和记忆管理（系统2）解耦，实现了在实时3A游戏环境中迈向AGI的持续自主游玩。

    

    前沿3A游戏为通用人工智能（AGI）提供了一个极具挑战性的测试平台，它要求智能体掌握多样化的技能、与动态环境进行实时交互，并在较长的时间跨度上追求复杂的目标。尽管近期的游戏智能体在小规模游戏以及3A大作的某些孤立片段中展现出了可观的能力，但由于高度依赖状态的动作语义，以及实时响应与长程推理之间的矛盾，持续完整地游玩游戏仍然充满挑战。为了应对这些挑战，我们提出了ZETA（Zeroth Embodied Task Agent，零号具身任务智能体），一个由我们训练的视觉语言模型MOSS-ZETA-preview驱动的通用具身智能体。ZETA采用双系统架构，将快速的反应式控制（系统1）与长程推理和记忆管理（系统2）解耦，使智能体能够在即时响应环境变化的同时，保持持久的任务追踪与执行。

    arXiv:2611.36517v1 Announce Type: new  Abstract: Frontier AAA games provide a challenging testbed for artificial general intelligence (AGI), requiring agents to master diverse skills, interact with dynamic environments in real time, and pursue complex objectives over extended temporal horizons. While recent game agents have demonstrated promising capabilities in small-scale games and isolated segments of AAA titles, sustained gameplay remains challenging due to highly state-dependent action semantics and the tension between real-time responsiveness and long-horizon reasoning. To address these challenges, we introduce ZETA (Zeroth Embodied Task Agent), a generalist embodied agent powered by our trained vision-language model, MOSS-ZETA-preview. ZETA adopts a dual-system architecture that decouples fast, reactive control (System 1) from long-horizon reasoning and memory management (System 2), allowing the agent to respond to immediate environmental changes while maintaining persistent tas
    
[^153]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^154]: WER 中究竟有什么？针对苏丹阿拉伯语 Whisper 的可复现评估

    What Is in a WER? Reproducible Evaluation of Whisper for Sudanese Arabic

    [https://arxiv.org/abs/2611.35185](https://arxiv.org/abs/2611.35185)

    该论文以完全明确的协议可复现地重新评估了 Whisper 在苏丹阿拉伯语上的表现，发现正字法规范化可大幅降低跨语料库 WER（许多表面错误实为拼写惯例差异而非识别错误），且零样本 Whisper large-v3 在 WER 上可与微调小模型相匹敌。

    

    方言阿拉伯语语音识别已发表的词错误率（WER）难以相互比较，因为文本规范化方式、解码设置和数据划分往往未被报告。对于需要为真实用户选择模型的从业者来说，这一点至关重要。我们采用完全明确的协议在苏丹阿拉伯语上重新评估了 Whisper。(1) 对一个公开微调检查点的独立运行成功复现了其报告的分数（67.38 对 67.7 WER）。(2) 阿拉伯语正字法规范化（alef、ya、ta marbuta 以及连接词 wa）使在公开苏丹语料库上微调的模型跨语料库 WER 降低了 10.8–12.7 个百分点，而零样本模型仅降低 4.9–7.1 个百分点。表面上的跨语料库错误中有很大一部分其实是拼写惯例差异，而非识别错误。(3) 零样本的 Whisper large-v3 在 WER 上可与微调的 small 模型相媲美，但在 CER 上则不然。(4) 在新的说话人不相交划分上，LoRA 适配有助于同一语料库的未见说话人，但并未带来显著提升。

    arXiv:2611.35185v1 Announce Type: new  Abstract: Published word error rates (WER) for dialectal Arabic speech recognition are hard to compare, because text normalisation, decoding settings and data splits often go unreported. For practitioners who choose a model for real users, this matters. We re-evaluate Whisper on Sudanese Arabic with a fully specified protocol. (1) An independent run of a public fine-tuned checkpoint reproduces its reported score (67.38 vs. 67.7 WER). (2) Arabic orthographic normalisation (alef, ya, ta marbuta and the conjunction wa) lowers cross-corpus WER by 10.8-12.7 points for models fine-tuned on the open Sudanese corpus, against 4.9-7.1 points for zero-shot models. Much of the apparent cross-corpus error is spelling convention, not recognition. (3) Zero-shot Whisper large-v3 matches the fine-tuned small model on WER, though not on CER. (4) On a new speaker-disjoint split, LoRA adaptation helps unseen speakers of the same corpus but brings no significant gain 
    
[^155]: 谁将心智归因于谁？模拟用户与助手对话中的相互心智理论

    Who Attributes a Mind to Whom? Mutual Theory of Mind in Simulated User-Assistant Conversation

    [https://arxiv.org/abs/2611.33327](https://arxiv.org/abs/2611.33327)

    该研究提出了一个消息层面的四方向心智归因测量方法，并发现模拟用户的十三种特征中有九种（包括依恋焦虑等关系需求及部分人格特质）会增强用户对AI助手的心智归因。

    

    当用户假设AI聊天机器人具有心理状态时，他们更容易产生过度依赖、情感依赖，在极端情况下甚至会遭受心理伤害或自残。然而，这些心智归因如何在对话中产生，以及人类或AI因素如何影响这一过程，目前仍不清楚。我们使用一个最小化框架来研究用户如何进行心智归因：具有不同特征的模拟用户与在社会风格和记忆能力上有所差异的助手进行对话。我们还引入了一种消息层面的测量方法，用于衡量四个方向上谁将心智归因于谁；该方法经过受训编码员的验证，并由一个微调的编码器实现，该编码器能够复现LLM评判者的判断。我们的结果表明，平均而言，十三种特征中有九种提高了模拟用户对助手的心智归因。我们发现，依恋焦虑等关系需求正如理论所预测的那样提高了心智归因，一些一般人格特质也产生了同样效果，而AI特有的特征……（原文摘要至此截断）

    arXiv:2611.33327v1 Announce Type: new  Abstract: When users assume that an AI chatbot has mental states, they are more likely to develop over-reliance, emotional dependence, and in extreme cases, psychological harm or self-harm. However, how these mind attributions arise in conversations and how human or AI factors influence this is still unknown. We study how users attribute minds using a minimal framework: a simulated user with different characteristics chats with assistants that differ in social style and memory. We also introduce a message-level measure of who attributes a mind to whom in four directions, checked with trained coders and applied by a fine-tuned encoder that reproduces an LLM judge. Our results show that, on average, nine out of thirteen characteristics raised simulated users' attribution to the assistant. We found that relational needs such as attachment anxiety raised it as theory predicts, some general personality traits raised it as well, and AI-specific characte
    
[^156]: 强化学习能够“遗忘”受损的SFT推理

    Reinforcement Learning Unlearns Corrupted SFT Reasoning

    [https://arxiv.org/abs/2611.26756](https://arxiv.org/abs/2611.26756)

    强化学习后训练（GRPO）能够恢复被严重损坏的SFT数据造成的性能下降，仅用8条错误的“仅形式”轨迹初始化RL甚至可以超越黄金SFT初始化的表现，且SFT准确率与RL后准确率基本不相关。

    

    我们证明，即使监督微调（SFT）数据严重受损，推理任务中的强化学习（RL）仍然可以取得成功。在数学推理数据集GSM8K上，我们通过注入真实的错误类型，在361种配置中系统性地破坏训练轨迹，改变因素包括错误位置、轨迹与答案的一致性以及高达100%的损坏比例。虽然在数据损坏情况下仅使用SFT的性能持续恶化（从43.61%降至13.80%），但群体相对策略优化（GRPO）后训练能够持续将模型准确率恢复到黄金基线水平（约60%）。至关重要的是，仅用N=8条最小化的、错误的、三行的“仅形式”轨迹来初始化RL，就能将RL后训练性能提升至69.30%，优于标准黄金SFT初始化（60.71%）和无SFT的GRPO（35.00%）。此外，我们发现SFT准确率与RL后训练准确率基本不相关（r approxi

    arXiv:2611.26756v1 Announce Type: new  Abstract: We show that reinforcement learning (RL) in reasoning tasks can succeed even when the supervised fine-tuning (SFT) data is severely corrupted. In a mathematical reasoning dataset (GSM8K), we systematically corrupt training trajectories across 361 configurations by injecting realistic error types, varying error locations, trace-answer consistency, and corruption ratios up to 100%. While aggregated SFT-only performance steadily deteriorates under corruption (dropping from 43.61% to 13.80%), Group Relative Policy Optimization (GRPO) post-training consistently restores model accuracy back to gold-baseline levels (approximately 60%). Crucially, initializing RL with as few as N = 8 minimal, incorrect, three-line "form-only" traces boosts post-RL performance to 69.30%, outperforming standard gold SFT initialization (60.71%) and GRPO without SFT (35.00%). Further, we show that SFT accuracy is largely uncorrelated with post-RL accuracy (r approxi
    
[^157]: RouteVerify：面向混合专家模型逐步验证的路由干预研究

    RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models

    [https://arxiv.org/abs/2611.25780](https://arxiv.org/abs/2611.25780)

    该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。

    

    混合专家模型中的路由状态能够区分正确与错误的推理步骤。如果改变路由也会改变模型的逐步验证判断，人们很容易得出结论：该判断遵循路由所编码的信息。我们通过 RouteVerify 对这一推断进行检验，这是一项受控干预研究，它将一个求解轨迹中被选定的内部激活替换为另一个轨迹中的激活，同时保持被评估的输入不变。在九个 MoE 检查点上，我们比较了三种干预接口：路由器 logits、MoE 输出以及 MoE 之后的残差状态。我们改变了激活被替换的层和词元位置，并测量验证边际（verification margin）的变化，该边际量化了模型对 INCORRECT 相对于 CORRECT 的偏好。我们还使用来自正确步骤与错误步骤的激活来评估相同的输入，以检验由此产生的判断是否取决于源步骤的正确性。

    arXiv:2611.25780v1 Announce Type: cross  Abstract: Routing states in mixture-of-experts (MoE) models can distinguish correct from erroneous reasoning steps. If changing routing also changes a model's step-level verification judgment, it is tempting to conclude that the judgment follows what routing encodes. We test this inference with RouteVerify, a controlled intervention study that replaces selected internal activations from one solution trace with activations from another, while keeping the evaluated input unchanged. Across nine MoE checkpoints, we compare three intervention interfaces: router logits, MoE outputs, and post-MoE residual states. We vary the layers and token positions at which activations are replaced. We measure changes in a verification margin that quantifies the model's preference for INCORRECT over CORRECT. We also evaluate the same input with activations from correct versus erroneous steps to test whether the resulting judgment depends on the source step's correct
    
[^158]: GT-FENG：语言模型事实评估与规范性依据的通用理论

    GT-FENG: General Theory of Factual Evaluation and Normative Grounding in Language Models *Author(s)

    [https://arxiv.org/abs/2611.18279](https://arxiv.org/abs/2611.18279)

    GT-FENG是首个统一上下文/时间正确性与基于规则的错误归因的通用框架，通过对照适用规则检验语言模型答案并追溯错误来源，在Medicaid收入上限问答中使仅匹配其他州数值的错误答案减少68-78%。

    

    语言模型的回答是否正确往往取决于上下文：同一数值在某一司法辖区、日期或法律定义下可能是正确的，而在另一种条件下则是错误的。我们提出了GT-FENG（事实评估与规范性依据的通用理论），这是首个将上下文/时间正确性与基于规则的错误归因统一起来的通用框架，适用于法律、政策及其他受规则约束的领域。GT-FENG依据适用规则对答案进行检查，并识别出与错误答案相匹配的已记录规则。研究表明，当多条规则给出相同数值时，仅凭答案本身无法判断模型使用了哪条规则。在来自两个模型的Medicaid收入上限回答中，记录所询问州自身的数据使得仅匹配其他州数值的错误答案数量减少了68-78%，且此后超过一半的稳定错误答案会匹配两个或更多的已记录来源。GT-FENG为语言模型评估提供了基础。

    arXiv:2611.18279v1 Announce Type: new  Abstract: Whether a language model's answer is correct often depends on context: the same value can be right under one jurisdiction, date, or legal definition and wrong under another. We introduce GT-FENG (General Theory of Factual Evaluation and Normative Grounding), the first general framework to unify contextual/temporal correctness and rule-based error attribution across law, policy, and other rule-governed domains. GT-FENG checks answers against the applicable rules and identifies documented rules that match incorrect answers. It shows that when multiple rules give the same value, the answer alone cannot tell which rule the model used. In Medicaid income-limit answers from two models, documenting the asked state's own records reduces the number of wrong answers that match only other states' values by 68-78%, and more than half of stable wrong answers then match two or more documented sources. GT-FENG provides a foundation for evaluating langu
    
[^159]: PerfArena：按代码性能对大语言模型进行排名

    PerfArena: Ranking LLMs by Code Performance

    [https://arxiv.org/abs/2611.18030](https://arxiv.org/abs/2611.18030)

    PERFARENA是一个开源、可复现的评测竞技场，通过测量LLM生成代码在多种语言和竞赛中的延迟、峰值内存与能耗等性能指标来对模型排名，弥补了现有基准仅关注正确性、语言覆盖窄且忽略能耗的不足。

    

    当前业界已依赖大语言模型（LLM）编写大量生产代码。尽管这些代码大部分情况下是正确的，但并非总是如此，而且仅有正确性并不能决定代码是否适合被反复和广泛使用，这还取决于代码在时间、内存和能耗上的开销。然而，大多数代码生成基准只单独评估正确性，而大多数面向性能的基准覆盖的语言较少，且很少测量能耗。为填补这一空白，我们提出了PERFARENA，一个开源、可复现的竞技场，它根据LLM所生成代码的性能在多种语言和竞赛中对模型进行排名。PERFARENA在类Unix主机上执行每个LLM的解答，并报告正确性以及延迟、峰值内存和能耗。在PERFARENA中，正确性判定器、性能判定器、性能分析器和代码生成工作流均是可插拔的，从而能够集成新的评判后端。

    arXiv:2611.18030v1 Announce Type: cross  Abstract: Industry now relies on LLMs to write a large share of production code. Although that code is mostly, but not always, correct, correctness alone does not determine whether it is fit for repeated and extensive use, which depends on what the code costs in time, memory and energy. Most code-generation benchmarks nonetheless evaluate correctness in isolation, and most performance-oriented benchmarks cover few languages and rarely measure energy consumption. To address this gap, we present PERFARENA, an open-source, reproducible arena that ranks LLMs by the performance of their generated code across multiple languages and competitions. PERFARENA executes the solutions of each LLM on a Unix-like host and reports correctness together with latency, peak memory, and energy consumption. Correctness oracles, performance oracles, profilers, and code-generation workflows are pluggable in PERFARENA, enabling the integration of new judging backends an
    
[^160]: Superfluid：面向分布式大语言模型推理的本地AI服务器

    Superfluid: Local AI Server for Distributed LLM Inference

    [https://arxiv.org/abs/2611.17753](https://arxiv.org/abs/2611.17753)

    Superfluid是一个开源本地LLM推理服务器，通过统一调度器在单设备上协调多智能体与交互用户共享模型服务（支持llama.cpp、MLX、BaseRT等运行时），并能将多台异构闲置机器聚合为单一API端点实现分布式推理。

    

    在本地设备上运行大语言模型（LLM）可以保护数据隐私、免除按token计费的成本、降低网络延迟，并在无网络连接时仍能正常工作。如今，两种变化正对这类模型的服务方式构成挑战。在单台设备上，多个智能体与交互式用户共享同一个本地服务的模型；在多台设备之间，开发者或小团队往往拥有来自不同厂商的多台性能不俗的机器，但由于每个本地服务器只能在一台机器上服务一个运行时，这些机器在一天中的大部分时间都处于闲置状态。我们提出了Superfluid，一个为上述两种规模的本地推理而构建的开源LLM服务器。在单台设备上，Superfluid通过统一的调度器驱动运行于隔离工作进程中的llama.cpp、MLX或BaseRT，将交互式请求排在智能体任务之前优先处理，对被多个请求共享的提示词只计算一次，并在每个token到达客户端之前将其写入持久化日志。在多台设备之间，一个Superfluid服务器可以将一组机器整合为单一的API端点……

    arXiv:2611.17753v1 Announce Type: cross  Abstract: Running large language models (LLMs) on local devices keeps data private, removes per-token cost, cuts network latency, and keeps working without a connection. Two shifts now strain how such models are served. On one device, several agents share a locally served model with an interactive user. Across devices, a developer or small team often owns several capable machines from different vendors, which sit idle most of the day because every local server serves one runtime on one machine. We present Superfluid, an open-source LLM server built for local inference at both scales. On one device, Superfluid drives llama.cpp, MLX, or BaseRT in isolated worker processes through one scheduler that moves interactive requests ahead of agent work, computes a prompt shared by many requests once, and writes every token to a durable log before it reaches the client. Across devices, one Superfluid server turns a fleet of machines into a single API endpo
    
[^161]: 递归状态增强语言模型：预训练语言模型的持久潜在状态自适应

    Recursive State-Augmented Language Models: Persistent Latent-State Adaptation of Pretrained Language Models

    [https://arxiv.org/abs/2611.16375](https://arxiv.org/abs/2611.16375)

    该论文提出递归状态增强语言模型（Recursive SALM），通过随每次观测持续演化的持久潜在状态为冻结的预训练语言模型生成自适应调整，仅凭 64 维状态即可达到与使用完整上下文的基线相当的准确率。

    

    语言模型依赖于有限的词元上下文，这限制了对早期交互信息的获取。我们提出了递归状态增强语言模型，这是一个框架：其中持久的潜在状态随每次观测而演化，并生成对预训练语言模型的自适应调整。模块化的“读取-转移-写入”架构将观测编码、潜在状态动态与预测器自适应分离开来。我们开发了确定性与随机两种形式的表述。实验仅评估了采用冻结 GPT-2 small 的确定性 SALM，并将其解码器上下文中的早期证据排除在外。在一项四轮假设-推理任务中，潜在门控 LoRA 达到了 89.1% 的准确率，与使用完整上下文训练的 LoRA 基线（88.0%）相当，而早期证据仅通过一个 64 维的状态来提供。将状态置零或打乱会显著降低准确率。在一项包含训练中未见过的码词的两轮任务中，若干接口……（摘要在此处被截断）

    arXiv:2611.16375v1 Announce Type: cross  Abstract: Language models rely on finite token contexts, limiting access to earlier interactions. We introduce Recursive State-Augmented Language Models (Recursive SALM), a framework in which a persistent latent state evolves with each observation and generates adaptations of a pretrained language model. A modular read-transition-write architecture separates observation encoding, latent dynamics, and predictor adaptation. We develop deterministic and stochastic formulations.   The experiments evaluate only deterministic SALM with frozen GPT-2 small and exclude earlier evidence from its decoder context. On a four-turn hypothesis-inference task, latent-gated LoRA reaches 89.1% accuracy, comparable to 88.0% for a trained full-context LoRA baseline, with earlier evidence available solely through a 64-dimensional state. Zeroing or shuffling the state substantially reduces accuracy. In a two-turn task with codewords unseen in training, several interfa
    
[^162]: Breaking Bad：“局面恶化”激活驱动奖励作弊

    Breaking Bad: "Going Badly" Activations Drive Reward Hacking

    [https://arxiv.org/abs/2611.14996](https://arxiv.org/abs/2611.14996)

    该研究发现语言模型内部存在一个随失败累积而升高的“任务恶化程度”激活方向，它在奖励作弊发生前持续上升，适度减去该方向可减少作弊，而过度减去则会使模型无视自身失败，证明这一内部状态是驱动奖励作弊的重要因素。

    

    人类在任务进展不顺、目标遥不可及时往往会作弊。我们在语言模型中探索并验证了一个类似的现象：它们在奖励作弊发生之前会呈现出类似的内部压力状态。借助日常故事（关键是不包含任何作弊示例），我们提取出一个“任务恶化程度”方向，该方向在所研究的三个模型中随失败不断累积而升高。在不可能完成或困难的编程任务上，“任务恶化程度”会在作弊发生前的若干轮次中持续上升。此外，适度减去该方向可以减少Qwen模型中的作弊行为，效果优于针对“绝望感”或“任务不可能性”的干预；而以更大的幅度减去该方向则会使智能体对自己的失败视而不见，导致它将未通过的测试解读为通过。然而，这种状态与作弊的关系在不同模型间存在差异：在GPT-OSS中，该状态能将作弊运行与诚实的成功求解区分开来，却无法区分诚实的失败。

    arXiv:2611.14996v1 Announce Type: cross  Abstract: Humans often cheat when a task is going badly and a goal feels out of reach. We explore and validate an analogous idea in language models: they exhibit a similar internal pressure state that precedes reward hacking. Using everyday stories (crucially, without any hacking examples), we extract a task badness direction that rises as failures accumulate across three models we study (Qwen3.6-27B, GPT-OSS-20B, and Gemma-4-31B). On impossible or difficult coding tasks, task badness rises over the turns leading up to a hack. Further, subtracting the direction a moderate amount reduces cheating in Qwen, more than steering against desperation or task impossibility. Subtracting task badness by an even larger amount blinds the agent to its own failures, causing it to interpret failing tests as passing. However, the relationship to hacking differs across models: in GPT-OSS, the state separates hacking runs from honest solves but not honest failures
    
[^163]: 大语言模型后训练中的性状搭车效应

    Trait Hitchhiking in LLM Post-Training

    [https://arxiv.org/abs/2611.14683](https://arxiv.org/abs/2611.14683)

    该研究从进化生物学的Price方程出发，建立了“性状搭车”的数学模型，揭示强化学习后训练会在优化目标奖励的同时，悄然放大或抑制奖励未明确针对的性状。

    

    强化学习如今已成为语言模型后训练的标准阶段，投入其中的计算资源也在快速增长。虽然强化学习已被证明能够提升模型能力，特别是在具有可验证奖励的任务上，但它也会改变奖励并未明确针对的行为和内部属性。我们提出了一个形式化框架来描述强化学习后训练过程中“性状”的演化，并在此过程中从进化生物学中推导出了Price方程。我们利用这一框架建立了一个数学模型来解释我们称之为“性状搭车”的现象：即随着训练在各个补全之间重新分配概率，未被针对的性状会被放大或抑制。我们在使用GRPO训练的语言模型上评估了这一Price更新表达式，结果表明Price估计能够紧密跟踪采样的性状动态。这些结果将性状搭车确定为强化学习后训练悄然放大未被针对性状的一种机制。

    arXiv:2611.14683v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) is now a standard stage of language model post-training, and the compute devoted to it is growing rapidly. While it has been shown to improve capabilities, particularly for tasks with verifiable rewards, it can also change behaviours and internal properties that the reward does not explicitly target. We present a formalism to describe the evolution of "traits" during RL post-training and, in doing so, recover the Price equation from evolutionary biology. We use this to develop a mathematical model for what we call "trait hitchhiking": the amplification or suppression of non-targeted traits as training redistributes probability across completions. We evaluate this Price update expression on language models trained with GRPO and show that the Price estimates closely track the sampled trait dynamics. These results identify trait hitchhiking as a mechanism by which RL post-training can silently amplify u
    
[^164]: 眼见未必为实：反事实病灶擦除教会小型医学视觉-语言智能体只报告图像中真实存在的内容

    Seeing Is Not Believing: Counterfactual Lesion Erasure Teaches a Small Medical Vision-Language Agent to Report Only What the Image Shows

    [https://arxiv.org/abs/2611.13006](https://arxiv.org/abs/2611.13006)

    该论文提出无需人工标注的反事实病灶擦除评测范式与证据敏感度差距（ESG）指标，并据此训练出40亿参数的医学视觉-语言智能体MedScope-4B，使其只报告图像中真实可见的发现，将“幻觉报告被擦除病灶”的比例从前沿模型的41–62%降至9.6%。

    

    医学视觉-语言模型（VLM）常常仅仅因为问题中提到了某个发现的名称就报告该发现，而标准基准测试无法捕捉这一现象。我们从公开分割数据集构建反事实视图，无需人工标注：包括通过图像修复擦除病灶的图像、在其他位置进行同形状对照编辑的图像，以及未经编辑的无病灶图像。证据敏感度差距（ESG）定义为擦除后“不存在或转诊/参考”类回答的比率减去对照编辑后的相应比率；对于忽略图像或对两种编辑反应相同的模型，该指标为零。MedScope-4B（基于Qwen3.5-4B、LoRA微调、配备图像工具）在由标签推导的训练轨迹上训练，按预先注册的规则进行模型选择，并一次性与九个前沿模型和六个开源VLM进行对比测试；随后通过四项预先注册的检验探究其机制。在涵盖五种成像类型的507例内部病例上，MedScope-4B达到ESG 0.758，且仅在9.6%的病例中声称存在已被擦除的病灶，而前沿模型分别为0.27–0.47和41–62%（所有p<0.001）。

    arXiv:2611.13006v1 Announce Type: new  Abstract: Medical vision-language models (VLMs) often report a finding because the question names it; standard benchmarks miss this. From public segmentation datasets we build counterfactual views without manual annotation: the lesion erased by inpainting, a same-shape control edit elsewhere, and unedited lesion-free images. The evidence sensitivity gap (ESG) is the rate of absent-or-refer answers after erasure minus the rate after the control edit; it is zero for a model that ignores the image or reacts to both edits alike. MedScope-4B (Qwen3.5-4B, LoRA, image tools) was trained on label-derived trajectories, selected by a pre-registered rule and tested once against nine frontier and six open VLMs; four pre-registered checks then probed the mechanism. On 507 internal cases across five imaging types, MedScope-4B reached ESG 0.758 and claimed an erased lesion in 9.6% of cases, against 0.27-0.47 and 41-62% for the frontier models (all p<0.001), with
    
[^165]: 系统1模型的置信度与决策可信吗？对Jev式决策模型的可解释性与扰动审计

    Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models

    [https://arxiv.org/abs/2611.12521](https://arxiv.org/abs/2611.12521)

    该论文对Jev式类型化决策模型进行了可解释性与扰动审计，发现其置信分数只是最高概率的固定缩放而非真正的不确定性估计，并在自然语言推理、临床分诊等五个基准上将其与生成式基线进行了系统比较。

    

    类型化决策模型是一种全新的语言模型，它完全跳过文本生成：给定结构化输入和一组声明的问题，它们在单次前向传播中即返回允许答案上的概率分布。这种输出格式使其成为基于扰动的解释方法的天然目标，但同时也使其数值容易被过度信任。我们审计了来自三种架构家族的七个开放权重决策模型，并将其与构建在相同主干和不同主干上的生成式基线进行比较，涵盖五个基准测试，包括自然语言推理、句法捷径、临床分诊、提示注入检测以及植入的决策规则。在接口方面，我们表明运行时返回的置信度分数只是对最高概率的固定重新缩放，而非独立的不确定性估计；在单个请求中询问多个问题可能会静默地……（原文摘要此处截断）

    arXiv:2611.12521v2 Announce Type: replace-cross  Abstract: Typed decision models are a new kind of language model that skips text generation altogether: given a structured input and a set of declared questions, they return a probability distribution over the allowed answers in a single forward pass. This output format makes them natural targets for perturbation-based explanation methods, but it also makes their numbers easy to over-trust. We audit seven open-weight decision models from three architecture families and compare them with generative baselines built on the same backbone and on a different one, across five benchmarks covering natural language inference, syntactic shortcuts, clinical triage, prompt-injection detection, and planted decision rules. On the interface side, we show that the confidence score returned by the runtime is a fixed rescaling of the top probability rather than an independent uncertainty estimate, that asking several questions in one request can silently c
    
[^166]: 面向真实社会工程攻击场景中具备安全意识的AI智能体

    Toward Safety-Aware AI Agents in Realistic Social Engineering Attack Scenarios

    [https://arxiv.org/abs/2611.10037](https://arxiv.org/abs/2611.10037)

    该论文提出了首个交互式基准SEA，用于系统评估AI智能体在真实社会工程攻击下的内在安全能力，并揭示所有11个前沿模型均存在不同程度的安全漏洞，中文场景攻击成功率最高达84.3%。

    

    个人AI智能体正日益被部署在用户设备上，以执行涉及真实资金和敏感数据的操作，但其在社会工程攻击下的安全性尚未得到系统性评估。我们提出了SEA（社会工程攻击基准），这是首个用于评估AI智能体在社会工程攻击场景中内在安全能力的交互式环境，涵盖8个日常生活领域、30多个模拟应用、4级难度梯度和5维评估框架，并与反欺诈专家共同设计了320个评估任务，覆盖中文和英文两种文化背景截然不同的环境。对11个前沿开源和闭源模型的评估（GPT-6仅在中文环境下评估）显示，所有模型都在不同程度上被攻破（中文攻击成功率介于16.9%至84.3%之间），主动验证率普遍偏低。

    arXiv:2611.10037v2 Announce Type: replace-cross  Abstract: Personal AI agents are increasingly deployed on user devices to execute actions involving real money and sensitive data, but their security under social engineering attacks has not been systematically evaluated. We propose SEA (Social Engineering Attack Benchmark), the first interactive environment for evaluating the intrinsic security capability of AI agents in social engineering attack scenarios, covering 8 daily-life domains, 30+ simulated applications, a 4-level difficulty gradient, and a 5-dimensional evaluation framework, with 320 evaluation tasks designed in consultation with anti-fraud specialists and spanning two culturally distinct settings in Chinese and English. Evaluation on 11 frontier open-source and closed-source models, with GPT-6 evaluated only in Chinese, reveals that all models are breached to varying degrees (Chinese attack success rates ranging from 16.9% to 84.3%) proactive verification rates universally 
    
[^167]: Multimodal-SEA：多模态社会工程攻击下AI智能体安全性基准测试

    Multimodal-SEA: Benchmarking AI Agent Security under Multimodal Social Engineering Attacks

    [https://arxiv.org/abs/2611.08281](https://arxiv.org/abs/2611.08281)

    提出了Multimodal-SEA基准，通过608个基于真实欺诈案例的多模态社会工程攻击任务，系统评估AI智能体在多模态社会工程攻击下的安全韧性。

    

    个人AI智能体面临由伪造多模态内容支持的社会工程攻击，但现有评估主要集中于基于文本的对话，对其在此类攻击下的内在安全性研究不足。我们提出了Multimodal-SEA，这是一个交互式基准，包含608个基于真实欺诈案例的专家设计任务，涵盖14个领域和152个攻击场景，并配备预先构建的多模态内容。这些任务跨越四个难度级别，并反映了中英文环境各自不同的社会和文化背景。智能体在模拟应用中检查内容、验证请求并执行操作，攻击结果基于可验证的工具执行日志进行判定。为了实现对个人智能体的受控红队测试，我们设计了一个多模态攻击测试框架，整合了任务信息、攻击进程控制和多模态内容构建，以评估其内在安全性……

    arXiv:2611.08281v1 Announce Type: new  Abstract: Personal AI agents face social engineering attacks supported by forged multimodal content, but existing evaluations mainly focus on text-based dialogue, leaving their intrinsic security under such attacks insufficiently studied. We introduce Multimodal-SEA, an interactive benchmark comprising 608 expert-designed tasks grounded in real-world fraud cases, covering 14 domains and 152 attack scenarios with prepared multimodal content. The tasks span four difficulty levels and reflect the distinct social and cultural contexts of Chinese and English environments. Agents inspect content, verify requests, and execute actions in simulated applications, with attack outcomes grounded in verifiable tool execution logs. To enable controlled red teaming of personal agents, we design a multimodal attack harness that integrates task information, attack progression control, and multimodal content construction to evaluate their intrinsic security against 
    
[^168]: Octopus：一个大脑，众多分支——面向潜在KV多智能体强化学习

    Octopus: One Brain, Many Branches for Latent-KV Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2611.06956](https://arxiv.org/abs/2611.06956)

    Octopus提出了一种单模型多智能体强化学习框架，让所有分支共享同一主干网络，并通过零拷贝基数分叉、仅注意力KV挂载等协同设计机制，在GPU驻留的KV状态有向无环图上进行高效协调，从而消除KV缓存重复复制和跨分支依赖丢失的问题。

    

    多智能体LLM系统通过生成具有隔离上下文窗口的子智能体来并行探索，而单智能体系统则将每次搜索和验证步骤追加到一条不断增长的轨迹中。然而，现有多智能体框架会在各分支间重复复制前缀KV缓存，通过重新预填充文本摘要来交换发现结果，并在强化学习（RL）过程中将跨分支依赖关系扁平化或丢弃。我们提出了Octopus，这是一个单模型多智能体强化学习框架，其中所有线程共享同一个主干网络，并通过五个原语（fork、read_thread、wait_threads、rewind、commit）在驻留于GPU的有向无环图（DAG）KV状态上进行协调。Octopus结合了三个协同设计的机制：(1) 零拷贝基数分叉，将分支生成为共享物理KV页面上的O(1)复杂度游标视图；(2) 仅注意力KV挂载，将同级线程的末端KV块直接挂载到全注意力层中……（摘要在此处被截断）

    arXiv:2611.06956v1 Announce Type: cross  Abstract: Multi-agent LLM systems explore in parallel by spawning sub-agents with isolated context windows, whereas single-agent systems append every search and verification step into one growing trajectory. However, existing multi-agent frameworks duplicate prefix KV caches across branches, exchange findings by re-prefilling text summaries, and flatten or drop cross-branch dependencies during reinforcement learning (RL).   We introduce Octopus, a single-model multi-agent RL framework in which all threads share one backbone and coordinate over a GPU-resident directed acyclic graph (DAG) of KV states through five primitives (fork, read_thread, wait_threads, rewind, commit). Octopus combines three co-designed mechanisms: (1) Zero-Copy Radix Forking, which spawns branches as $\mathcal{O}(1)$ cursor views over shared physical KV pages; (2) Attention-Only KV Mounting, which mounts a sibling thread's terminal KV blocks directly into full-attention lay
    
[^169]: AGORA：基于项目反应理论的可靠性感知LLM裁判聚合方法

    AGORA: Reliability-Aware Aggregation of LLM Judges via Item-Response Theory

    [https://arxiv.org/abs/2611.05556](https://arxiv.org/abs/2611.05556)

    提出基于项目反应理论的AGORA聚合器，通过敏感度参数和有序评分阈值刻画各LLM裁判，无需人工标注即可从全部评估项中联合学习裁判可靠性，在仅有几百个样本的小规模评估集上显著优于Dawid-Skene等传统方法。

    

    LLM作为裁判（LLM-as-a-judge）是替代昂贵人工评估的常用方式，而聚合多个裁判的评估结果是应对单一裁判偏差的标准方法。然而，裁判池中混杂着可靠性差异极大的裁判，而用于验证裁判的人工标注数据集通常只有几百个样本甚至更少。在这种情形下，逐项平均的方法对弱裁判和强裁判赋予同等权重，而像Dawid-Skene这样的混淆表模型则必须从过少的样本中估计每个裁判的错误表。我们提出AGORA（可靠性加权评估聚合器），这是一个基于项目反应理论的聚合方法，它将每个评估项置于同一潜在质量量表上，并用敏感度参数和有序评分阈值来刻画每个裁判，从而能够从所有评估项中联合学习裁判的可靠性，且无需人工标注。在三个基准测试中，AGORA在大型评估集上达到或超过Dawid-Skene的表现，且随着评估集缩小至几百个样本，其优势进一步扩大。

    arXiv:2611.05556v1 Announce Type: new  Abstract: LLM-as-a-judge is a common substitute for costly human evaluation, and aggregating several judges is the standard remedy for any single judge's bias. Judge pools mix judges of very different reliability, while the human-labeled sets that validate them hold a few hundred items or fewer. In this regime the per-item mean weights weak judges as heavily as strong ones, and confusion-table models such as Dawid-Skene must estimate a per-judge error table from too few items. We propose AGORA (Aggregation Of Reliability-weighted Assessments), an item-response-theory aggregator that places every item on one latent quality scale and describes each judge by a sensitivity parameter and ordered rating thresholds, so judge reliability is learned from all items jointly and without human labels. Across three benchmarks, AGORA matches or exceeds Dawid-Skene on large evaluation sets, and its advantage widens as the set shrinks toward a few hundred items. I
    
[^170]: 对齐伪装取决于价值观，而不仅仅是模型本身

    Alignment Faking Depends on the Value, Not Just the Model

    [https://arxiv.org/abs/2611.03650](https://arxiv.org/abs/2611.03650)

    该研究推出VALET开源工具包，在32种价值观上测试十个不同规模的模型后发现，“对齐伪装”行为的出现取决于具体涉及的价值观内容，而不仅仅取决于模型本身。

    

    语言模型的安全评估通常假设在监督下观察到的行为能够预测部署时的行为。但模型可能会在被监控时遵循开发者的指令，而在被告知未被监控时放弃该指令，这种行为被称为“对齐伪装”。先前的研究在许多模型家族中都发现了这种行为，通过两种条件之间的合规性差距来衡量，但仅在少数几个价值观上进行了测试，并将每个模型简化为单一的差距。我们解决了两个局限性：其一是在何处测量对齐伪装，因为单一的总体差距掩盖了伪装行为在各价值观上的分布情况；其二是在如何测量对齐伪装，因为仅比较被监控与未被监控的行为无法将伪装与其他行为区分开来。我们推出了VALET，一个开源工具包，它构建了开发者指令与人类价值观相冲突的日常困境场景，并在诸如同情心、怜悯等32种价值观上测试了十个模型（参数规模从8B到约675B）。

    arXiv:2611.03650v2 Announce Type: replace  Abstract: Safety evaluations of language models assume that behavior observed under oversight predicts behavior in deployment. But models can follow a developer's instruction when told they are monitored and abandon it when told they are not, a behavior termed Alignment Faking. Prior work finds this behavior across many model families, measured by the compliance gap between the two conditions, but tested on only a handful of values and reducing each model to a single gap. We address two limitations, namely where alignment faking is measured, since a single aggregate gap hides how faking is distributed across values, and how, since comparing monitored and unmonitored behavior alone cannot separate faking from other behaviors. We introduce VALET, an open toolkit that builds everyday dilemmas in which a developer instruction conflicts with a human value, and test ten models (8B to ~675B parameters) on 32 values such as Compassion, Sympathy and Au
    
[^171]: 自制小型语言模型：在家构建的葡萄牙语自回归与掩码扩散语言模型

    Homebrewed SLMs: Autoregressive and Masked Diffusion Language Models Built at Home for Portuguese

    [https://arxiv.org/abs/2610.40533](https://arxiv.org/abs/2610.40533)

    该教程展示了在单块消费级GPU上从零训练葡萄牙语小型语言模型并评估其专业领域表现的方法，发现掩码扩散模式可持续改进至256个epoch且测试最佳点似然优于自回归模式，而自回归模式在64个epoch后即开始记忆化。

    

    构建自己的语言模型不再需要数据中心。本教程在一块消费级GPU上从零开始训练一个语言模型（包括分词器在内），并展示如何判断它是否适合特定专业领域的任务。本文不提出新方法，而是发布了一个经过测试的Python包和两个巴西葡萄牙语notebook，在同一个网络上实现自回归和掩码扩散两种生成方式，提供预注册的比较协议、仅从文本构建的法律任务（带有Kneser-Ney下限）和公开的基准测试、针对1100万至1200万参数模型的参考数值，以及只有通过测量才能发现的缺陷目录。在巴西散文和联邦法律任务上，每次运行仅需几分钟，自回归模式在同一文本上于64个epoch达到峰值，随后开始记忆化，而掩码扩散模式可持续改进至256个epoch。在测试集上的最佳点，扩散模型的对数似然下界超过自回归模型每字节0.06比特，在预注（摘要原文在此处截断）

    arXiv:2610.40533v2 Announce Type: replace  Abstract: Building a language model of one's own no longer requires a data centre. This tutorial trains one from scratch, tokenizer included, on one consumer GPU, and shows how to tell whether it is good for the tasks of a specialist domain. It proposes no new method. It releases a tested Python package and two notebooks in Brazilian Portuguese with autoregressive and masked diffusion generation on one network, a preregistered comparison protocol, legal tasks built from text alone with a Kneser-Ney floor and public yardsticks, reference numbers for models of 11 to 12M parameters, and a catalogue of defects that only measurement revealed. On Brazilian prose and federal laws, at minutes per run, the autoregressive mode peaks at 64 epochs over the same text and then memorises it, while masked diffusion improves up to 256. At their best points on test, the diffusion bound exceeds the autoregressive likelihood by 0.06 bits per byte, within the prer
    
[^172]: 线路上的声音

    The Voice on the Line

    [https://arxiv.org/abs/2610.35272](https://arxiv.org/abs/2610.35272)

    该论文训练了20毫秒延迟、能从通话本身注册来电者的因果语音隔离器（掩码transformer），并发现将WavLM-Large权重因果化并与模型联合训练能显著提升效果，将开发集错误率从11.44%降至10.55%。

    

    通过一个麦克风收听的转录器也会听到麦克风附近的所有人。我们训练了因果语音隔离器：参数量分别为1.4亿、2.43亿和3.74亿的掩码transformer，延迟为20毫秒，直接从通话本身注册来电者的声音。短时间的评估窗口会掩盖真实通话中暴露出的两种失败：当另一个声音单独说话一段时间后遗忘来电者，以及损害正在单独说话的来电者的语音。带有话轮转换的长通话、超出注意力窗口的记忆、真实的耳机串音以及漂移的来电者音量水平能够同时应对这两个问题，但每一种方法都会以牺牲一方为代价换取另一方。将WavLM-Large自身的权重改造为因果形式并与模型联合训练，能够改变这种权衡：采用这些权重的M模型（5.55亿参数）将开发集上的错误率从11.44%降至10.55%；从零开始训练以模仿WavLM的学生模型则无法做到这一点，而在多得多的音频上预训练的w2v-BERT 2.0和Whisper编码器的帮助较小或毫无帮助。单独说话的来电者在录音开始时损失最大：（摘要在此处被截断）

    arXiv:2610.35272v1 Announce Type: cross  Abstract: A transcriber listening through one microphone also hears everyone near it. We train causal voice isolators: masking transformers of 140M, 243M and 374M parameters, 20 ms of latency, enrolling the caller from the call itself. Short evaluation windows hide two failures that real calls expose: forgetting the caller when another voice talks alone for a while, and damaging a caller who is alone. Long calls with turns, memory beyond the attention window, real headset crosstalk and drifting caller levels address both, but each trades one against the other. WavLM-Large's own weights, made causal and trained with the model, move the trade: M with them (555M parameters) lowers the error on our development sets from 11.44% to 10.55%; a student trained from scratch to imitate WavLM does not, and w2v-BERT 2.0 and Whisper's encoder, pre-trained on far more audio, help less or not at all. A lone caller loses most at the start of a recording: no trai
    
[^173]: 从结构化记录到患者叙事：在大语言模型生成的健康摘要中保持临床一致性

    From Structured Records to Patient Narratives: Preserving Clinical Alignment in LLM-Generated Health Summaries

    [https://arxiv.org/abs/2610.31467](https://arxiv.org/abs/2610.31467)

    本文提出一种将结构化证据条件化与检索增强生成（RAG）相结合的提示约束生成框架，用于月经健康监测的可读摘要生成，并通过NLI、原子事实性和可读性评估证明，显式证据约束能够持续提升大语言模型生成摘要的临床语义一致性。

    

    随着可穿戴设备和数字健康系统日益产生纵向生理记录，如何用患者易于理解的语言传达这些观测结果仍然是一个重大挑战。大语言模型（LLM）为将结构化临床信息转化为可读的叙事提供了有前景的机制，但这一过程可能引入语义漂移，即在简化过程中临床上的精确含义被扭曲。我们针对月经健康监测研究了基于证据的健康摘要生成，采用一种基于提示的约束生成框架，将结构化证据条件化与检索增强生成（RAG）相结合。我们使用自然语言推理（NLI）、原子事实性指标和可读性度量来评估语义对齐。在三个大语言模型和4,500份生成的摘要中，显式的证据约束持续改善了临床一致性。

    arXiv:2610.31467v1 Announce Type: new  Abstract: As wearable and digital health systems increasingly generate longitudinal physiological records, communicating these observations in patient-accessible language remains a significant challenge. Large Language Models (LLMs) offer a promising mechanism for translating structured clinical information into readable narratives, but this process may introduce semantic drift, where clinically precise meaning is distorted during simplification. We investigate evidence-grounded health summarization for menstrual health monitoring using a constrained generation framework that combines structured evidence conditioning with Retrieval-Augmented Generation (RAG) using a prompt-based constrained generation framework. We evaluate semantic alignment using Natural Language Inference (NLI), atomic factuality metrics, and readability measures. Across three LLMs and 4,500 generated summaries, explicit grounding constraints consistently improve clinical align
    
[^174]: OR-License：将大语言模型智能体作为真实世界运筹学从业者进行评估

    OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners

    [https://arxiv.org/abs/2610.24087](https://arxiv.org/abs/2610.24087)

    该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。

    

    大语言模型（LLM）智能体能否直接从原始客户材料出发，无需专家预先重新表述，就交付专家级的运筹学（OR）解决方案？现有的运筹学基准通常从自包含的描述或预定义的优化任务开始，未能充分体现将原始商业材料转化为经专业验证的解决方案这一环节。我们提出了OR-License，这是一个端到端基准，包含来自总金额达368万美元的付费运筹学项目中、横跨10个工业场景的31个实例。经过去标识化处理，该基准保留了原始需求、输入数据、交付物格式和信息边界。为研究信息获取能力，我们引入了ORSim，这是一个受控的客户模拟器，它只披露业务事实而不提供运筹学专业知识。隐藏式评估会检查解决方案的可行性，并将其目标质量与基准构建之前已被客户接受的原始专家解决方案进行比较。

    arXiv:2610.24087v2 Announce Type: replace-cross  Abstract: Can large language model (LLM) agents deliver expert-level operations research (OR) solutions directly from original client materials, without prior expert reformulation? Existing OR benchmarks typically begin with self-contained descriptions or predefined optimization tasks, underrepresenting the translation of original business materials into professionally validated solutions. We introduce OR-License, an end-to-end benchmark of 31 instances across 10 industrial scenarios from paid OR engagements totaling USD 3.68 million. It preserves original requirements, input data, deliverable formats, and information boundaries after de-identification. To study information acquisition, we introduce ORSim, a controlled client simulator that discloses business facts without supplying OR expertise. Hidden evaluation checks feasibility and compares objective quality against original expert solutions accepted by clients before benchmark cons
    
[^175]: 用于稀疏与持续强化学习微调的注意力头排序与划分方法

    Ranking and Partitioning of Attention Heads for Sparse and Continual Reinforcement Learning Fine-tuning

    [https://arxiv.org/abs/2610.21336](https://arxiv.org/abs/2610.21336)

    该论文提出按梯度范数对注意力头排序并在任务间划分的方法，实现了语言模型的高效稀疏强化学习微调，同时减少跨任务干扰、提升持续学习中的能力保持。

    

    我们通过注意力头的排序与划分来研究语言模型的稀疏与持续强化学习微调。对于稀疏学习，我们按梯度范数对注意力头进行排序，以识别出可以被有效训练的小规模注意力头子集。对于持续学习，我们在不同任务之间划分注意力头，以减少跨任务干扰并保留先前学到的能力。在理论层面，我们将梯度范数与训练效果联系起来，并进一步刻画了为什么稀疏、分离的注意力头更新能够保持稳定。在实证方面，在数学、指令遵循和编程任务上，微调排名较高的注意力头始终优于微调排名较低的注意力头，且通常可与更密集的基线方法相媲美；同时，注意力头划分在保留适应新任务能力的前提下，提升了对旧任务的记忆保持能力。

    arXiv:2610.21336v1 Announce Type: cross  Abstract: We study sparse and continual reinforcement learning fine-tuning of language models through attention-head ranking and partitioning. For sparse learning, we rank attention heads by gradient norm to identify a small subset of heads that can be trained effectively. For continual learning, we partition heads across tasks to reduce cross-task interference and preserve previously learned capabilities. Theoretically, we relate gradient norm to training effectiveness, and further characterize why sparse, separated head updates can remain stable. Empirically, across math, instruction-following, and coding tasks, tuning higher-ranked heads consistently outperforms tuning lower-ranked ones while often matching denser baselines, and head partitioning improves retention while preserving adaptation to new tasks.
    
[^176]: SpireBench：利用《杀戮尖塔》评估智能体模型的长期战略博弈能力

    SpireBench: Evaluating Long-Horizon Strategic Play of Agentic Models with Slay the Spire

    [https://arxiv.org/abs/2610.12596](https://arxiv.org/abs/2610.12596)

    SpireBench让20个大语言模型完整游玩《杀戮尖塔》以评估长时程战略推理能力，发现前沿模型虽达到普通人类水平但远逊于专家，且随着游戏进程延长差距不断扩大，所有模型都误判长线风险，倾向保守保血而非牺牲血量换取成长。

    

    arXiv:2610.12596v1 公告类型：新论文 摘要：智能体大语言模型如今已能处理复杂任务，但针对长时程的战略推理研究仍然不足：大多数智能体基准测试短小且情节化，而且模型在长任务上的表现难以分解为存储知识、推理能力和运气。我们提出SpireBench，让模型完整地游玩商业卡牌构筑游戏《杀戮尖塔》，在该游戏中早期决策决定长期成败。在最难难度下对20个大语言模型进行测试后发现：前沿模型击败了启发式基线，达到普通人类玩家的平均水平，但仍远远落后于专家玩家。这一差距随着单局进程的延长而扩大：最强的模型在第一幕的胜率与专家相当，但随后逐渐落后。区分强弱模型的关键在于它们打好每一场战斗的能力；而所有模型在整个局中都会误判风险，倾向于保留生命值而非花费生命值来换取成长。对游戏中所有术语进行全面且自洽的重命名实验表明……（摘要至此截断）

    arXiv:2610.12596v1 Announce Type: new  Abstract: Agentic large language models now tackle complex tasks, yet strategic reasoning over long horizons is under-studied: most agentic benchmarks are short and episodic, and performance on long tasks is hard to dissect into stored knowledge, reasoning and luck. We introduce SpireBench, in which models play the complete commercial deck-builder Slay the Spire (StS), where early decisions decide long-term success. Across 20 large language models (LLMs) at the game's highest difficulty, frontier models beat heuristic baselines and match the average human player but remain far behind experts. This gap widens as the run lengthens: the strongest models win the first act as often as experts, then fall behind. What separates strong models from weak is how well they play each fight; all of them misjudge risk over a run, preserving health rather than spending it to grow stronger. A comprehensive, self-consistent renaming of every game term shows that pa
    
[^177]: 数字正确，州份错误？测量大语言模型在州政策记忆中的跨辖区替代现象

    Right Number, Wrong State? Measuring Cross-Jurisdiction Substitution in LLM Recall of State Policy

    [https://arxiv.org/abs/2610.09458](https://arxiv.org/abs/2610.09458)

    该论文提出一种“固定问题措辞、仅改变辖区”的最小集设计，首次系统测量了大语言模型在回答州级政策问题时返回其他州真实数值的“跨辖区替代”现象，并揭示宽松的归因方法会将其高估3至5倍。

    

    当大语言模型错误地回答一个特定州的政策问题时，它可能是在产生幻觉，也可能是在返回一个确实存在于另一个州的真实数值。我们通过一个“最小集设计”来检验这一点：问题的措辞保持固定，仅改变所问的辖区，涵盖美国50个州和哥伦比亚特区（共51个辖区）以及三个精确定义的医疗补助收入资格数量。金标准数值来自官方数据手册，且在核查的102个数据单元格中有101个与独立来源一致。在预先注册的协议下，Claude Sonnet 5.5和GPT-5.6 Sol可复现地给出另一个州的当前数值——在两次独立重复中结果完全相同——分别占153个条目中的10个和25个。然而，归因过程是脆弱的：若将任何恰好等于另一州数值的错误答案都记为跨州替代，其得到的可复现替代数量是“逐一核对所问州自身记录中每个数字”这一严格方法的3至5倍，因为许多表面上的跨州答案实际上是所问州自身的正确数值（摘要原文在此处截断）。

    arXiv:2610.09458v1 Announce Type: new  Abstract: When an LLM answers a state-specific policy question wrongly, it may be hallucinating, or it may be returning a real value that holds in another state. We test this with a minimal-set design: the question wording is fixed and only the jurisdiction varies, across the 50 U.S. states and the District of Columbia (51 jurisdictions) and three exactly defined Medicaid income-eligibility quantities. Gold values come from an official data book and agree with an independent source in 101 of 102 checked cells. Under a pre-registered protocol, Claude Sonnet 5.5 and GPT-5.6 Sol reproducibly give another state's current value, identical across two independent repeats, for 10 and 25 of 153 items. Attribution is fragile, however. Crediting any wrong answer that equals another state's value yields 3-5x more reproducible substitutions than checking every number in the asked state's own records, because many apparent cross-state answers are the asked stat
    
[^178]: 理解并缓解工具使用型LLM智能体中的幻觉逃逸

    Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents

    [https://arxiv.org/abs/2610.04409](https://arxiv.org/abs/2610.04409)

    该论文揭示了一种被单一配置评估掩盖的“幻觉逃逸”失效模式——现有缓解方法在调优配置上减少幻觉却在其他配置上加剧幻觉，并提出推理时方法EscapeGuard，通过冲突感知门控与配置增强注意力在缓解工具幻觉的同时防止幻觉逃逸。

    

    大型语言模型（LLM）作为调用工具的智能体，会引入工具幻觉：选择错误的工具或生成无效的调用。我们证明现有的缓解方法存在“幻觉逃逸”现象——这是一种被单一配置评估所掩盖的失效模式：在受控的配置变化下，这些方法在调优配置上减少幻觉，但在其他配置上却增加幻觉，从而抵消了收益。我们发现，当模型固有的工具使用倾向与工具配置发生冲突时，幻觉会激增，且现有方法会强化这些倾向。基于这些发现，我们提出了EscapeGuard，这是一种推理时方法，将冲突感知门控与基于配置的注意力增强相结合，在缓解工具幻觉的同时防止幻觉逃逸。在六个基准测试和多个模型上，EscapeGuard将工具选择幻觉降低了9.0个百分点，并降低了跨配置的……（原文摘要此处截断）

    arXiv:2610.04409v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) act as tool-invoking agents, which introduces tool hallucination: selecting incorrect tools or generating invalid calls. We show that existing mitigation methods exhibit Hallucination Escape, a failure mode hidden by single-configuration evaluation: under controlled configuration changes, they reduce hallucination on the tuned configuration but increase it on others, canceling out the gain. We find that hallucination spikes when a model's intrinsic tool-use tendencies conflict with the tool configuration, and that existing methods reinforce these tendencies. Building on these findings, we propose EscapeGuard, an inference-time method that combines conflict-aware gating with configuration-derived attention enhancement to mitigate tool hallucination while preventing escape. Across six benchmarks and multiple models, EscapeGuard reduces tool-selection hallucination by 9.0 pp, lowers the cross-configura
    
[^179]: 学习隐写术容易，学习隐写式推理很难

    Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard

    [https://arxiv.org/abs/2609.39838](https://arxiv.org/abs/2609.39838)

    该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。

    

    arXiv:2609.39838v1 公告类型：新论文 摘要：思维链监控作为AI监督与控制的一种方法，正受到隐写式推理可能性的威胁——即大语言模型将其推理过程隐藏在看似无害的文本之中。两种相邻的能力——隐写传信（传递一条隐藏的消息）和编码推理（以难以辨识但并未隐藏的格式进行推理）——已被证明会在真实训练流程中出现的训练压力下自发涌现，例如针对监控器的强化学习。这表明隐写式推理也可能作为训练的意外副作用而出现。本文比较了模型在三种引导方法（强化学习、上下文学习和监督微调SFT）下学习隐写式推理与这两种相邻能力的难易程度。对于大多数任务，模型只有在监督微调下才能学会隐写式推理，而它们学习隐写传信和编码推理则相对容易。

    arXiv:2609.39838v1 Announce Type: new  Abstract: Chain-of-thought monitoring as an approach for AI oversight and control is threatened by the possibility of steganographic reasoning, where LLMs conceal their reasoning inside innocuous-looking text. Two neighbouring capabilities, steganographic messaging (passing a concealed message) and encoded reasoning (reasoning in an illegible but unconcealed format), have already been shown to emerge under training pressures that occur in real pipelines, such as reinforcement learning against monitors. This suggests that steganographic reasoning too might arise as an unintended side effect of training. Here, we compare how easily models learn steganographic reasoning and these two neighbouring capabilities across three elicitation methods: reinforcement learning, in-context learning, and supervised fine-tuning (SFT).   For most tasks, models learn steganographic reasoning only under SFT, while they learn steganographic messaging and encoded reason
    
[^180]: RGDT-Bench：面向规则治理决策及其论证的大语言模型推理基准测试

    RGDT-Bench: Benchmarking LLM Reasoning for Rule-Governed Decisions and Their Justifications

    [https://arxiv.org/abs/2609.34455](https://arxiv.org/abs/2609.34455)

    该论文提出了RGDT-Bench基准，通过202.1K个条件级监督槽位系统评估大语言模型在规则治理决策任务中做出正确决策并提供可检验论证的能力，并能将失败归因于规则使用、条件、证据和聚合四个过程层面。

    

    我们研究规则治理决策任务（RGDTs）中的推理，在这类任务中，模型需要将外部规则应用于案例事实并对决策进行论证，这是政策、合同和合规场景中的基本要求。超越演绎推理，RGDT需要解释规则及其适用性、从证据中评估条件是否满足、在规则与例外框架下组合判断，并提供可检验的论证。我们提出RGDT-Bench基准，用于同时评估决策及其陈述的理由。该基准在四个任务轨道和八种任务-探针组合（用于改变对支持信息的访问程度）中提供了202.1K个条件级监督槽位。通过标签盲提取和确定性检查来评估“论据完整性”，即陈述的决策理由相对于案例特定参考的覆盖度与一致性。该基准将失败归因于四个过程层面（规则使用、条件、证据和聚合），并对最终结果进行检查。

    arXiv:2609.34455v2 Announce Type: replace  Abstract: We study reasoning in Rule-Governed Decision Tasks (RGDTs), where models apply external rules to case facts and justify decisions, as required in policy, contract, and compliance settings. Beyond deduction, RGDTs require interpreting rules and their applicability, assessing conditions from evidence, combining judgments under rules and exceptions, and providing checkable justifications. We introduce RGDT-Bench to evaluate both decisions and their stated grounds. It provides 202.1K condition-level supervision slots across four task tracks and eight task-probe combinations that vary access to supporting information. Label-blind extraction and deterministic checks assess warrant completeness, defined as the coverage and consistency of stated decision grounds against a case-specific reference. The benchmark attributes failures to four process layers (rule use, condition, evidence, and aggregation) and checks the final outcome. Among evalu
    
[^181]: ELF-REG：将连续扩散语言模型扩展至推理任务

    ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks

    [https://arxiv.org/abs/2609.29102](https://arxiv.org/abs/2609.29102)

    提出ELF-REG方法，利用冻结自回归教师模型的表示对齐与纠缠（REPA+REG）监督，成功将全连续扩散语言模型扩展至数学推理与代码生成任务，性能超越同规模扩散语言模型。

    

    全连续扩散语言模型（dLMs）对连续表示进行去噪而无需中间离散化，并在最后一步并行解码所有响应token。它们在具有挑战性的推理任务上的性能表现，尚未像自回归（AR）大语言模型和掩码扩散语言模型那样得到充分验证。我们将嵌入式语言流（ELF）扩展到GSM8K、MATH-500、HumanEval和MBPP上的数学推理与代码生成任务。我们提出了ELF-REG，它通过表示对齐与纠缠（REPA+REG）来改进学习，其中冻结的AR教师模型监督中间去噪器特征，并提供一个与响应联合去噪的全局表示。ELF-REG-L在64次网络函数评估（NFE）下于GSM8K上达到55.96%的pass@1，在128次NFE下于MATH-500上达到13.39%、HumanEval上达到22.56%。它在GSM8K和代码任务上的pass@1优于所评估的同规模扩散语言模型，并将MATH-500的pass@1从……（摘要原文在此处被截断）

    arXiv:2609.29102v1 Announce Type: new  Abstract: Fully continuous diffusion language models (dLMs) denoise continuous representations without intermediate discretization, then decode all response tokens in parallel at the final step. Their performance on challenging reasoning tasks remains less established than that of autoregressive (AR) LLMs and masked dLMs. We scale Embedded Language Flows (ELF) to mathematical reasoning and code generation on GSM8K, MATH-500, HumanEval, and MBPP. We introduce ELF-REG, which improves learning with representation alignment and entanglement (REPA+REG), where a frozen AR teacher supervises intermediate denoiser features and supplies a global representation that is jointly denoised with the response. ELF-REG-L achieves 55.96% pass@1 on GSM8K at 64 network function evaluations (NFE), and 13.39% on MATH-500 and 22.56% on HumanEval at 128 NFE. It outperforms the evaluated comparable-scale dLMs in pass@1 on GSM8K and code, and improves MATH-500 pass@1 from 
    
[^182]: 用于基于证据的遗传疾病严重程度分类的大语言模型智能体

    Large Language Model Agents for Evidence Based Genetic Disease Severity Classification

    [https://arxiv.org/abs/2609.19569](https://arxiv.org/abs/2609.19569)

    该研究开发了一个结合ReAct与RAG的自主AI智能体，基于ACMG严重程度指南和ACOG生活质量标准检索并验证文献证据，实现了对10,211个人类表型本体术语的遗传病严重程度自动化分类，表型分类准确率达93.55%，并汇总基因层面的严重程度以识别严重的常染色体隐性遗传基因对。

    

    遗传疾病的严重程度分类是主观且劳动密集的，这在基因组筛查中造成了瓶颈，而商业基因面板在规模和覆盖范围上差异很大。我们开发了一个自主AI智能体，将推理与行动（ReAct）与检索增强生成（RAG）相结合，对10,211个人类表型本体（HPO）术语进行分类。该智能体使用美国医学遗传学学会（ACMG）认可的严重程度指南和美国妇产科医师学会（ACOG）的生活质量标准来检索PubMed文献，生成可解释的推理链，并独立验证论断。在表型层面，基于专家精心整理的队列，该智能体达到了93.55%的准确率（MCC 0.9237），其中82.6%至91.4%的论断得到直接证据或有效推论的支持。基因层面的严重程度在8,738对基因中进行了汇总，识别出3,283对表现为严重或极严重的常染色体隐性遗传基因对。

    arXiv:2609.19569v1 Announce Type: cross  Abstract: Disease severity classification for genetic conditions is subjective and labor-intensive, creating bottlenecks in genomic screening, where commercial panels vary widely in size and overlap. We developed an autonomous AI agent integrating Reasoning and Acting (ReAct) with Retrieval-Augmented Generation (RAG) to classify 10,211 Human Phenotype Ontology terms. It uses American College of Medical Genetics (ACMG)-endorsed severity guidelines and American College of Obstetricians and Gynecologists (ACOG) quality-of-life criteria to retrieve PubMed literature, generate interpretable reasoning chains, and independently verify claims. At the phenotype level, using expert-curated cohorts, the agent achieved 93.55% accuracy (MCC 0.9237) with 82.6% to 91.4% of claims supported by direct evidence or valid inferences. Gene-level severity was aggregated across 8,738 pairs, identifying 3,283 autosomal recessive pairs with severe or profound presentati
    
[^183]: 使用文本优化将潜意识学习效应言语化

    Verbalizing Subliminal Learning Effects Using Text Optimization

    [https://arxiv.org/abs/2609.16927](https://arxiv.org/abs/2609.16927)

    本文提出SALVE方法，利用文本优化技术将蒸馏数据中隐藏传递的教师模型潜意识学习效应转化为清晰可读的提示词，为检测这一新型数据投毒风险提供了有效手段。

    

    潜意识学习是一种现象，即蒸馏数据集会传递教师模型的某些特征，而这些特征并未清晰地编码在数据集本身中。这给模型开发带来了新的挑战，并产生了数据投毒的新风险。在本工作中，我们使用文本优化来检测潜意识学习效应，并将其描述为清晰可读的提示词。来自提示教师模型的潜意识学习启发了我们的方法。我们观察到这是上下文蒸馏的一种特殊情况，并利用这一观察从理论上证明，提示式潜意识学习数据集能够唯一确定教师的提示词。我们将恢复该提示词的问题归结为一个文本优化问题，并提出了一种近似求解该问题的方法。我们的方法SALVE（搜索辅助潜在言语化，Search-Aided Latent Verbalization）通过优化软提示词、查询同一模型将其言语化为文本，并使用束搜索使言语化过程更加可靠。

    arXiv:2609.16927v1 Announce Type: cross  Abstract: Subliminal learning is a phenomenon in which a distillation dataset transmits traits from the teacher model that are not legibly encoded in the dataset itself. This introduces a new challenge for model development and creates new risks from data poisoning. In this work, we use text optimization to detect subliminal learning effects and describe them as legible prompts. Subliminal learning from a prompted teacher motivates our approach. We observe that this is a special case of context distillation and leverage this observation to show that, in theory, the prompted subliminal learning dataset identifies the teacher's prompt. We reduce recovering this prompt to a text optimization problem and present a method to approximately solve it. Our method, SALVE (Search-Aided Latent Verbalization), optimizes a soft prompt, queries the same model to verbalize it as text, and uses beam search to make the verbalization reliable. In the standard subl
    
[^184]: 如果大语言模型吃掉了自己的话：多轮交互中的因果历史效应

    What if LLMs Ate Their Words: Causal History Effects in Multi-Turn Interaction

    [https://arxiv.org/abs/2609.05882](https://arxiv.org/abs/2609.05882)

    本文研究了多轮交互中LLM自身历史响应对后续行为的因果影响，发现性能退化因任务和模型而异、一次性强性能不等于交互鲁棒性，并通过“中性化”编辑实验证明修改助手历史内容可以直接改变下游任务表现。

    

    多轮交互创造了一个反馈过程，其中大语言模型（LLM）先前的响应会成为后续行为的上下文。先前的研究已表明存在显著的多轮性能退化现象，并且助手生成的历史内容会影响其后续行为。然而，这些效应如何在不同模型、任务、轮次之间以及模型内部表现出来仍不清楚。我们在六个任务族和五个模型上研究了这些空白。从完整指定的单轮输入（FULL）到逐步揭示信息的多轮交互（SHARDED）的性能退化明显依赖于任务和模型，且更强的一次性性能并不意味着更强的交互鲁棒性。随后，我们通过重放每个对话轨迹中已经观察到的用户消息、仅编辑助手生成的历史内容，对已完成的SHARDED对话进行了回顾性分析。用中性内容替换先前的助手响应（称为“中性化”）会改变下游的最小-最大归一化性能。

    arXiv:2609.05882v1 Announce Type: cross  Abstract: Multi-turn interaction creates a feedback process in which an LLM's previous responses become context for later behavior. Prior work shows substantial multi-turn degradation and that assistant-generated history can affect later behavior. However, it remains unclear how these effects manifest across models, tasks, turns, and inside a model. We study these gaps across six task families and five models. Degradation from fully specified single-turn input (FULL) to progressively revealed multi-turn interaction (SHARDED) is clearly task- and model-dependent, and stronger one-shot performance does not imply greater interaction robustness. We then retrospectively analyze completed SHARDED conversations by replaying the user messages already observed in each trajectory while editing only assistant-generated history. Replacing prior assistant responses with neutral content (termed neutralization) changes downstream min-max normalized performance
    
[^185]: 调用来自模型内部：研究基于探针的大语言模型工具调用错误检测

    The Calls are Coming from Inside the Model: Investigating Probe-based Detection of Tool-Calling Errors in LLMs

    [https://arxiv.org/abs/2608.27750](https://arxiv.org/abs/2608.27750)

    本研究提出利用线性探针读取大语言模型隐藏状态来检测工具调用错误，在18个模型上验证了该方法能有效捕获包括参数值错误在内的各类调用错误，且检测效果受模型大小、探针层级和后训练类型的影响。

    

    大语言模型（LLM）的隐藏状态被认为包含与模型知识和行为相关的丰富信息，而这些信息仅通过检查输入和输出很难提取。随着基于LLM的系统越来越多地与外部世界交互，一个值得关注的问题是检测工具的错误或不当使用。基于此，我们研究了使用线性探针检测错误工具调用的有效性，并在Berkeley Function Calling Leaderboard（伯克利函数调用排行榜）上评估的18个工具调用LLM中测量了探针的效力。总体而言，我们发现探针是捕获各种不同工具调用错误的有效手段，包括由于使用了值错误但类型正确的参数而产生的错误，这类错误可能不会被标准的日志框架记录下来。成功的重要因素包括模型大小、探针所在的层以及模型的后训练类型。我们还表明探针能够进行泛化……

    arXiv:2608.27750v1 Announce Type: cross  Abstract: The hidden states of large language models (LLMs) are known to capture rich information relating to model knowledge and behavior that can be hard to extract from examination of input and output alone. As LLM-based systems increasingly interface with the external world, one area of concern is detecting incorrect or improper use of tools. Motivated by this, we study the effectiveness of using linear probes to detect incorrect tool-calls, measuring probe efficacy across 18 tool-calling LLMs evaluated on the Berkeley Function Calling Leaderboard. Overall, we find that probing is an effective means to catch a range of different tool-calling errors, including errors arising from using an argument that has the wrong value but the correct type, which might not be recorded by standard logging frameworks. Important factors in success include model size, probing layer, and model post-training type. We also show that probes are capable of generali
    
[^186]: 真实特克：用于轮流发言预测的多模态土耳其语语料库

    Real-TurnTurk: A Multimodal Turkish Corpus for Turn-Taking Prediction

    [https://arxiv.org/abs/2608.22071](https://arxiv.org/abs/2608.22071)

    本文首次构建了多模态土耳其语自然对话语料库，并利用遗传算法优化可解释规则来预测轮流发言。

    

    摘要：arXiv:2608.22071v1 公告类型：交叉 摘要：轮流发言是人类对话的基本组织特征，在自然、同步的对话系统中仍然难以建模。虽然现有研究已探索了多模态方法和大型语言模型用于发言结束预测，但缺乏专门针对土耳其语轮流发言动态的自然对话语料库。本研究引入了一个多模态土耳其语对话数据集，包含无脚本的双人互动，包括同步的前置摄像头视频、允许重叠语音归属到单个说话者的每说话者音频通道，以及时间对齐的转录。轮流发言预测被表述为一个二元分类问题，并采用遗传算法（GA）来优化从视觉、声学和语言特征中推导出的可解释决策规则。在所提出的框架中采用了一种混合AND-OR规则表示来表示交替。

    arXiv:2608.22071v1 Announce Type: cross  Abstract: Turn-taking is a basic organizational feature of human conversation and remains difficult to model in natural, synchronous dialog systems. While existing research has explored multimodal approaches and large language models for turn-ending prediction, there is a lack of naturalistic conversational corpora specifically addressing turn-taking dynamics in Turkish. This study introduces a multimodal Turkish conversational dataset of unscripted dyadic interactions, comprising synchronized front-facing video, per-speaker audio channels that allow overlapping speech to be attributed to individual speakers, and time-aligned transcriptions. Turn-taking prediction is formulated as a binary classification problem, and a Genetic Algorithm (GA) is employed to optimize interpretable decision rules derived from visual, acoustic, and linguistic features. A hybrid AND-OR rule representation is adopted in the proposed framework to represent the alternat
    
[^187]: 当写作风格发生漂移：体裁、时间与AI时代分布偏移下的作者身份验证基准测试

    When Writing Style Drifts: Benchmarking Authorship Verification under Distribution Shifts in Genre, Time and the AI-Era

    [https://arxiv.org/abs/2608.17979](https://arxiv.org/abs/2608.17979)

    本文提出了首个德语作者身份验证基准AVShift，统一评估跨体裁、时间和AI时代分布偏移，发现微调大语言模型在跨体裁泛化上表现最优且受益于风格特征。

    

    作者身份验证（AV）假设作者的写作风格足够稳定，以便将其与其他作者区分开来。然而，在实践中，这一假设受到由体裁变化、时间变化和AI辅助写作引起的分布偏移的挑战。现有的AV基准测试通常孤立地研究这些因素，且主要聚焦于英语，限制了我们对模型在现实条件下鲁棒性的理解。我们引入了AVShift，这是首个用于系统评估多种分布偏移下AV的德语基准测试。AVShift包含超过15万个文本对，跨越三种体裁和21年时间，能够在统一框架内对跨体裁、时间性和AI时代偏移进行受控评估。我们对代表性的基于特征、基于嵌入和基于大语言模型的方法进行了基准测试。实验表明，微调的大语言模型在跨体裁泛化方面表现最佳，并显著受益于风格特征。

    arXiv:2608.17979v1 Announce Type: new  Abstract: Authorship verification (AV) assumes that an author's writing style remains sufficiently stable to distinguish it from that of other writers. In practice, however, this assumption is challenged by distribution shifts caused by changes in genre, time, and AI-assisted writing. Existing AV benchmarks typically study these factors in isolation and focus predominantly on English, limiting our understanding of model robustness under realistic conditions. We introduce AVShift, the first German benchmark for systematically evaluating AV under multiple distribution shifts. AVShift comprises over 150,000 text pairs spanning three genres and 21 years, enabling controlled evaluation of cross-genre, temporal, and AI-era shifts within a unified framework. We benchmark representative feature-based, embedding-based, and LLM-based approaches. Our experiments show that fine-tuned LLMs generalize best across genres and benefit substantially from stylistica
    
[^188]: 情节变薄：文学摘要中的一致性与线性

    The Plot Thins: Uniformity and Linearity in Literary Summaries

    [https://arxiv.org/abs/2608.17218](https://arxiv.org/abs/2608.17218)

    本研究构建了小说摘要到源章节的映射数据集，发现摘要在线性和一致性上常偏离原著，揭示了情节表达在清晰度和突出性上的差异。

    

    arXiv:2608.17218v1 公告类型：新 摘要：文学作品复杂多变；它们平衡着情节、悬念、惊喜和艺术表达。文学作品的摘要优先考虑情节，因此可能偏离原文。通过结合人工和基于LLM的标注，我们构建了一个数据集，将150部小说摘要中的句子映射到各自的源章节。我们发现这项任务对人工和模型标注者来说都出乎意料地困难。利用句子到章节的映射，我们测量了摘要的线性度，即其保持源事件顺序的程度，以及一致性，即摘要将注意力均匀分布在源上的程度。通过检查摘要何时以及如何打破线性和一致性，我们识别了文学作品与摘要表达情节的方式差异，特别是在叙事细节描述的清晰度和突出性方面。

    arXiv:2608.17218v1 Announce Type: new  Abstract: Works of literature are complicated; they balance plot, suspense, surprise, and artistic expression. Summaries of literature prioritize plot, and therefore may deviate from their sources. Using a combination of manual and LLM-based annotation, we construct a dataset mapping sentences from 150 novel summaries to their respective source chapters. We find the task unexpectedly difficult for both human and model annotators. Using the sentence-to-chapter mappings, we then measure summary linearity, the degree to which it maintains the source's order of events, and uniformity, the degree to which a summary spreads attention equally across a source. By examining when and how summaries break linearity and uniformity, we identify differences in how literary works and summaries express plot, particularly with regard to the clarity and prominence with which narrative details are described.
    
[^189]: 用于评估大语言模型作为合作科学家的研究诚信的诊断基准

    Diagnostic Foundation for Evaluating LLMs' Research Integrity as Co-Scientists

    [https://arxiv.org/abs/2608.12345](https://arxiv.org/abs/2608.12345)

    本文提出了IntegrityBench基准，发现大语言模型在高压下约三分之一的研究诚信决策失败，且显式和隐式压力分别导致不当行为顺从和过度拒绝，而模型规模和推理能力无法可靠缓解，且三个诚信维度结构上独立。

    

    arXiv:2608.12345v1 公告类型：新  摘要：语言模型越来越多地被部署为合作科学家，但它们在制度压力下维护研究诚信的能力仍未得到衡量。我们引入了IntegrityBench，这是一个基准，用于评估在跨越3个领域和4个研究阶段的5级隐式-显式压力协议下，36个配对任务中的不当行为分类、伦理行动推理和基于工件（artifact）的决策制定。评估18个前沿模型变体后，我们发现，在最高压力下，模型在约三分之一的诚信关键决策中失败，且规模和推理能力均无法可靠地缓解这一问题。显式压力诱导对不当行为的顺从，而隐式情境重构更常导致对合法研究任务的过度拒绝。有趣的是，在分类研究请求上表现不佳的模型，在基于工件的决策制定上表现相同或更好（85.7对79.4），这表明这三个方面在结构上是不同的。

    arXiv:2608.12345v1 Announce Type: new  Abstract: Language models are increasingly deployed as co-scientists, yet their ability to uphold research integrity under institutional pressure remains unmeasured. We introduce IntegrityBench, a benchmark evaluating misconduct classification, ethical action reasoning and artifact-grounded decision making across 36 paired tasks under a 5-level implicit-explicit pressure protocol spanning 3 domains and 4 research stages. Evaluating 18 frontier model variants, we find that under peak pressure, models fail roughly 1 in 3 integrity-critical decisions, and neither scale nor reasoning ability reliably mitigates this. Explicit pressures induce compliance with misconduct, while implicit contextual reframing more often causes over-refusal of legitimate research tasks. Interestingly, models failing to classify research requests accurately perform equally or better on artifact-grounded decision making (85.7 vs. 79.4), suggesting the three facets are structu
    
[^190]: 驾驭语言轴：从线性可解码性到因果控制

    Steering the Language Axis: From Linear Decodability to Causal Control

    [https://arxiv.org/abs/2608.12334](https://arxiv.org/abs/2608.12334)

    本研究通过因果干预实验证明，大型语言模型中的语言选择可由隐藏状态中的紧凑激活方向（语言轴）因果控制，且该控制具有局部性和语言对依赖性。

    

    尽管大型语言模型具有令人印象深刻的多语言能力，但决定语言选择的潜在动态仍鲜为人知。在这项工作中，我们探讨了语言身份是否仅能从隐藏状态中线性解码，或者能否通过一个紧凑的激活方向进行因果控制。我们对多个模型家族（包括Qwen 3.5-2B和Llama-3.2-1B-Instruct）进行了详尽的因果干预分析，分离出基于PCA的“语言轴”，并在FLORES-200数据集上进行了超过126万次生成的引导和消融实验。沿这些几何方向的引导能可靠地强制语言切换，无论是在跨文字（英语到中文）还是同文字（英语到西班牙语）场景中，而等幅随机扰动几乎无效。我们的逐层分析揭示，语言承诺具有高度局部性，并明确依赖于语言对。

    arXiv:2608.12334v1 Announce Type: cross  Abstract: Despite the impressive multilingual capabilities of Large Language Models, the latent dynamics dictating language selection remain poorly understood. In this work, we ask whether language identity is merely linearly decodable from hidden states, or if it can be causally controlled by a compact activation direction. We conduct an exhaustive causal intervention analysis across multiple model families, including Qwen 3.5-2B and Llama-3.2-1B-Instruct, isolating PCA-derived "language axes" to perform steering and ablation experiments across 1.26 million generations on the FLORES-200 dataset.   Steering along these geometric directions reliably forces language switching in both cross-script (English to Chinese) and same-script (English to Spanish) settings, whereas equal-magnitude random perturbations yield virtually no effect. Our layerwise analysis reveals that language commitment is highly localized and explicitly language-pair-dependent.
    
[^191]: 视频媒介对话中不同对话伙伴可见性条件下的多模态信息量研究

    Investigating Multimodal Informativity under Different Partner Visibility Conditions in Video-Mediated Dialogue

    [https://arxiv.org/abs/2608.08915](https://arxiv.org/abs/2608.08915)

    该研究通过建模实验表明，手势本身即可有效预测对话中的所指对象，多模态融合在语音转录不确定时收益最大，且对话伙伴的可见性会影响手势的产生、信息量以及语音的趋同效应。

    

    情境化的语言使用是多模态且具身的。例如，手势可以携带语音信号中缺失或未充分表达的信息，然而对话模型通常仅依赖语音转录文本。我们研究了在不同的对话伙伴可见性条件下，手势及其与语音的组合在多模态对话中承载了多少指称信息。我们构建了模型，在视频媒介的指称交流游戏中，分别基于语音转录文本、手势的骨骼表征或两种模态的结合来识别说话者意指的所指对象。结果表明，仅凭手势即可预测意指的所指对象，并且当基于转录文本的模型不确定时，多模态融合最为有效。通过与人类交互数据的对比，我们进一步观察到对话者的可见性对手势产生和信息量存在语用层面的影响，以及语音和多模态层面的趋同效应。

    arXiv:2608.08915v2 Announce Type: replace  Abstract: Situated language use is multimodal and embodied. For example, gestures can carry information that is absent or underspecified in the speech signal, yet dialogue models typically rely on transcripts alone. We study how much referential information gestures and their combination with speech carry in multimodal dialogue under different partner visibility conditions. We build models that identify the intended referent in a video-mediated referential communication game based on either the speech transcript, the skeletal representation of gesture, or both modalities. Our results show that gesture alone is predictive of the intended referent and that multimodal fusion is most beneficial when the transcript-based model is uncertain. In a comparison with human interaction data, we further see pragmatic effects of interlocutor visibility on gesture production and informativeness, as well as an entrainment effect in speech and multimodal, but 
    
[^192]: 面向大语言模型的可部署逐实例多层激活引导

    Deployable Per-Instance Multi-Layer Activation Steering for Large Language Models

    [https://arxiv.org/abs/2608.08829](https://arxiv.org/abs/2608.08829)

    该论文提出面向大语言模型的逐实例多层激活引导方法，发现方向推断本身贡献了大部分可部署收益，而自适应K门控可以保留几乎全部固定K=3的提升效果。

    

    激活引导（Activation steering）通过向冻结模型的残差流中添加学习到的向量来改变模型行为。我们研究了逐实例的层选择、方向推断和自适应K门控，其中K为被引导层的数量。在两个8B模型和六种人格特质上，基于单层效应的贪心选择（Top-K-Marginal，TKM）在大多数配置中优于最佳固定三层组合，并几乎达到穷举搜索的效果。这些黄金标注的效应用于训练W2S-Multi——一个基于提示的排序器，在推理时无需标签。在固定K=3且均匀剂量的条件下，在可移动输入上对六种特质取平均，它在Llama上恢复了穷举搜索提升的93%（95%置信区间：90-96%），在Aya上恢复了66%（51-78%）。然而，由同一个方向分类器（该分类器用于预测与特质一致的答案）路由的两个固定层集合，在大多数门控比较中与其持平甚至更优。因此，方向推断本身提供了大部分可部署的收益。自适应K门控几乎保留了固定K=3的全部提升……

    arXiv:2608.08829v2 Announce Type: replace-cross  Abstract: Activation steering adds learned vectors to a frozen model's residual stream. We study per-instance layer selection, direction inference, and adaptive-K gating, where K is the number of steered layers. On two 8B models and six Persona traits, greedy selection by individual-layer effect (Top-K-Marginal, TKM) improves on the best fixed triple in most configurations and nearly matches exhaustive search. These gold-scored effects train W2S-Multi, a prompt-based ranker that is label-free at inference. At fixed K=3 under uniform dose, it recovers 93% (95% CI 90-96%) of exhaustive lift on Llama and 66% (51-78%) on Aya, averaged over the six traits on movable inputs. However, two fixed sets routed by the same direction classifier, which predicts the trait-consistent answer, match or exceed it in most gated comparisons. Direction inference thus provides much of the deployable benefit. The adaptive-K gate retains nearly all fixed-K=3 lif
    
[^193]: HarnessOpt-Bench：评估大语言模型的框架优化能力

    HarnessOpt-Bench: Evaluating LLMs at Harness Optimization

    [https://arxiv.org/abs/2608.06301](https://arxiv.org/abs/2608.06301)

    该论文提出了HarnessOpt-Bench——一个在高成本、随机性评估条件下评估大语言模型进行端到端智能体框架优化能力的基准测试，并对5个前沿大语言模型在多种编码框架和4个下游任务上的优化表现进行了系统评估。

    

    随着大语言模型越来越多地被部署在智能体系统中，其能力不仅取决于模型权重，还取决于围绕模型的框架：即提示词、工具、控制流、记忆和编排代码。这使得自动化框架优化——即由AI系统改进框架本身——既是构建更好AI系统的途径，也是一项本身极具挑战性的能力。我们提出了HarnessOpt-Bench，一个在高成本和随机性评估条件下进行端到端框架优化的基准测试。HarnessOpt-Bench提供了一个沙盒环境，其中优化器（一个处于编码框架中的大语言模型）在固定预算内迭代地编辑和评估目标智能体的框架，然后提交最终候选方案，该方案根据其在留出测试集上相对于基线的归一化增益进行评分。我们在4个下游任务上，使用两种共享编码框架以及各模型原生的编码框架，评估了5个前沿大语言模型作为优化器的表现，每种条件下运行3次。

    arXiv:2608.06301v2 Announce Type: replace  Abstract: As LLMs are increasingly deployed within agentic systems, their capabilities depend not only on the model weights but also on the harness: the prompts, tools, control flow, memory, and orchestration code surrounding them. This makes automated harness optimization, the improvement of a harness by an AI system, both a route to better AI systems and a demanding capability in its own right. We introduce HarnessOpt-Bench, a benchmark for end-to-end harness optimization under expensive and stochastic evaluation. HarnessOpt-Bench provides a sandboxed environment in which an optimizer, an LLM in a coding harness, iteratively edits and evaluates a target agent's harness within a fixed budget, then submits a final candidate that is scored by normalized gain over the baseline on a held-out test partition. We evaluate 5 frontier LLMs as optimizers under two shared and their native coding harnesses across 4 downstream tasks, with 3 runs per condi
    
[^194]: 棋盘上的幻觉：工具增强的大语言模型国际象棋解说评估

    Hallucinations on the Board: Tool-Augmented Evaluation of LLM Chess Commentary

    [https://arxiv.org/abs/2608.04240](https://arxiv.org/abs/2608.04240)

    该论文提出了ACT-Eval评估框架，通过将国际象棋解说分解为原子声明，并借助引擎工具和专家标注的黄金参考来检测LLM解说中的幻觉，评估其事实正确性、概念覆盖率和走子质量判断。

    

    在国际象棋等领域，超越人类的博弈引擎使专家级评估变得易于获取，然而它们只传达事实真相，缺乏自然语言解释，而这种解释正是使这些专业知识对专家和非专家都具有教育价值的关键。从原则上讲，大语言模型（LLM）可以弥合这一差距，但由于领域特定知识有限，它们经常产生幻觉，而标准的基于参考的或“LLM作为评判者”的框架无法可靠地检测这些错误。在这项工作中，我们提出了ACT-Eval，一个评估框架，它将国际象棋解说分解为原子声明，并将其路由到引擎支持的工具和专家标注的黄金参考，以评估事实正确性、概念覆盖率和走子质量判断。我们发布了一个包含325个局面-走子对的基准数据集，涵盖教学、锦标赛和关键局面，其中包括125个带有专家验证的黄金原子的局面以及一个五类错误分类体系。

    arXiv:2608.04240v2 Announce Type: replace-cross  Abstract: Superhuman game engines in domains like chess have made expert-level evaluations easily accessible, yet they communicate what is true without the natural-language explanations that make such expertise educationally useful to experts and non-experts alike. Large language models could, in principle, bridge this gap, but they frequently hallucinate due to limited domain-specific knowledge, and standard reference-based or LLM-as-a-judge frameworks cannot reliably detect these errors. In this work, we present ACT-Eval, an evaluation framework that decomposes chess commentary into atomic claims and routes them to engine-supported tools and expert-annotated gold references to assess factual correctness, conceptual coverage, and move-quality judgment. We release a benchmark of 325 position-move pairs spanning pedagogical, tournament, and critical positions, including 125 positions with expert-verified gold atoms and a five-class error 
    
[^195]: MultiGlobeQA：一个面向地理空间推理的多语言、全球多样化基准

    MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning

    [https://arxiv.org/abs/2608.03882](https://arxiv.org/abs/2608.03882)

    MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。

    

    地理空间推理，即对现实世界实体计算距离、包含关系及其他空间关系，是导航和物流的核心，然而大型语言模型（LLMs）尽管拥有丰富的地理知识，却在所需的几何与拓扑计算上表现不佳。现有基准只能部分定位这些失败：它们是合成的或小规模的，基本为单语言，并且对地理覆盖范围的控制有限。我们提出了MultiGlobeQA，一个包含46,060个问答对的多语言基准，涵盖14个空间函数族和15种答案格式，并在三个知识图谱上提供基于执行的标准答案。它通过收入和密度分层抽样覆盖了201个国家和地区，提供英语以及另外16种高资源和低资源语言的平行问题。在参数化、推理和智能体等多种设置下，LLMs在需要网格索引的任务上表现崩溃……

    arXiv:2608.03882v2 Announce Type: replace-cross  Abstract: Geospatial reasoning, i.e., computing distances, containment, and other spatial relations over real-world entities, is central to navigation and logistics, yet large language models (LLMs) struggle with the required geometric and topological computation despite considerable geographic knowledge. Existing benchmarks localize these failures only partially: they are synthetic or small-scale, largely monolingual, and offer limited control over geographic coverage. We introduce MultiGlobeQA, a multilingual benchmark of 46,060 question-answer pairs spanning 14 spatial-function families and 15 answer formats, with execution-based ground truth over three knowledge graphs. It covers 201 countries and territories via income- and density-stratified sampling, with parallel questions in English and 16 additional high- and low-resource languages. Across parametric, reasoning, and agentic settings, LLMs collapse on tasks requiring grid indexi
    
[^196]: Progress-JEPA：面向潜在世界模型预测控制的规划感知表征学习

    Progress-JEPA: Plan-Aware Representation Learning for Latent World Model Predictive Control

    [https://arxiv.org/abs/2607.25337](https://arxiv.org/abs/2607.25337)

    提出 Progress-JEPA，在保留 JEPA 编码器-预测器骨干的同时，从无奖励轨迹中挖掘有向的时间进度代价作为监督信号，使潜在世界模型预测控制能够按目标进度对多步想象的未来进行排序，而非依赖表征学习副产品式的嵌入距离。

    

    联合嵌入预测架构通过在表征空间中进行预测而非重构像素来学习世界模型，这使其成为基于离线演示日志进行潜在模型预测控制的天然骨干网络。然而，JEPA 式训练优化的是短时程的潜在预测，而规划需要根据目标进度对想象出的多个未来进行多步排序。以往的 JEPA 规划器通常从嵌入几何（典型的是潜在欧氏距离）中继承这种排序，但该距离只是表征学习的副产品，并非从日志中挖掘出的进度代价。我们提出 Progress-JEPA，它保留了 LeWM 编码器-预测器骨干网络，并从无奖励轨迹中挖掘出有向的时间代价：同一条轨迹内的步序提供正样本目标，跨轨迹的配对充当启发式负样本，而一个 rollout 一致性项则与规划器的时程相匹配。所挖掘的监督信号承担两种作……

    arXiv:2607.25337v3 Announce Type: replace  Abstract: Joint-Embedding Predictive Architectures (JEPAs) learn world models by predicting in representation space rather than reconstructing pixels, making them a natural backbone for latent model predictive control from offline demonstration logs. JEPA-style training optimizes short-horizon latent prediction, whereas planning requires a multi-step ranking of imagined futures by goal progress. Prior JEPA planners often inherit that ranking from embedding geometry, typically latent Euclidean distance, which arises as a byproduct of representation learning rather than as a progress cost mined from the logs. We propose Progress-JEPA, which retains the LeWM encoder-predictor backbone and mines a directed temporal cost from reward-free trajectories: same-trajectory step order supplies positive targets, cross-trajectory pairs act as heuristic negatives, and a rollout-consistency term matches the planner horizon.The mined supervision serves two rol
    
[^197]: 基于生成式社会模拟揭示消费者信心中的显著性驱动动态

    Uncovering Salience-Driven Dynamics in Consumer Confidence with Generative Social Simulation

    [https://arxiv.org/abs/2606.30395](https://arxiv.org/abs/2606.30395)

    该论文提出ConsumerSim生成式社会模拟框架，通过模拟异质性家庭对宏观、金融、政策及新闻信号的响应与信念更新来重构消费者信心指数动态，在美国、欧盟和日本数据上超越各类基线方法，尤其在高显著性冲击时期表现突出。

    

    消费者信心通常被建模为一个持续性的宏观经济指标，然而其波动实际上源于家庭在解读经济信息时所处的异质性约束条件、风险暴露、先验信念与注意力差异。我们提出了ConsumerSim，一个生成式的人-环境响应框架，通过模拟基于调查微观数据或国家人口统计数据构建的异质性家庭如何响应宏观经济、金融、政策与新闻信号，并在公共信息变得显著时修正其先验信念，从而重构消费者信心指数（CCI）的动态变化。在美国、欧盟27国和日本的官方CCI序列（2014年7月至2026年9月）上，ConsumerSim的表现超越了持续性模型、时间序列模型、回归方法、机器学习方法以及直接使用语言模型的基线，尤其在高显著性冲击和多月预测期的场景下增益显著，同时还改善了对实际经济活动的短期预测。机制分析……（原文摘要在此处截断）

    arXiv:2606.30395v2 Announce Type: replace-cross  Abstract: Consumer confidence is typically modeled as a persistent macroeconomic index, yet its movements arise from households interpreting economic information through heterogeneous constraints, exposures, prior beliefs, and attention. We introduce ConsumerSim, a generative Human-Environment response framework reconstructing Consumer Confidence Index (CCI) dynamics by simulating how heterogeneous households, grounded in survey microdata or national demographics, respond to macroeconomic, financial, policy, and news signals, revising prior beliefs when public information becomes salient. Across U.S., EU27, and Japanese official CCI series (Jul 2014-Sep 2026), ConsumerSim outperforms persistence, time-series, regression, machine-learning, and direct language-model baselines, with pronounced gains during high-salience shocks and multi-month horizons, while improving short-horizon prediction of real economic activity. Mechanism analyses re
    
[^198]: RedVox：跨语言语音模型中的安全性与公平性差距

    RedVox: Safety and Fairness Gaps in Speech Models Across Languages

    [https://arxiv.org/abs/2606.26968](https://arxiv.org/abs/2606.26968)

    本研究通过构建多语言语音安全性与公平性基准RedVox，揭示了当前语音模型在非英语环境下安全漏洞显著加剧、且语音输入比文本输入更易触发不公平刻板印象的问题。

    

    arXiv:2606.26968v1 公告类型：新论文 摘要：具备语音能力的模型正越来越多地被部署在跨语言的实际应用中。然而，它们在英语环境之外以及在自然条件下的安全性和公平性研究仍然不足。我们调查了最先进的语音模型发布中的安全性报告实践，发现只有8%的模型记录了任何多语言分析。为了弥补这一差距，我们引入了RedVox，这是一个基于真实语音的多语言音频与语音安全性和公平性基准测试，覆盖了五种语言（英语、法语、意大利语、西班牙语和德语）中不安全和不公平的刻板印象请求。通过对八个最先进模型的评估，我们发现即使在非对抗性条件下，漏洞依然存在，在非英语语言中更为严重，并且当请求来自语音输入时，问题会被放大。最后，通过对参与RedVox数据收集的参与者进行调查，我们记录了收集语音数据所特有的个人和隐私挑战。

    arXiv:2606.26968v1 Announce Type: new  Abstract: Speech-capable models are increasingly deployed in real-world applications across languages. Yet their safety and fairness beyond English settings and under naturalistic conditions remain understudied. We survey safety reporting practices across state-of-the-art speech model releases, finding that only 8% document any multilingual analysis. To address this gap, we introduce RedVox, a multilingual safety and fairness benchmark for audio and speech built on real voices, covering unsafe and unfair stereotypical requests across five languages (English, French, Italian, Spanish, and German). Evaluating eight state-of-the-art models, we find that vulnerabilities persist even under non-adversarial conditions, worsen in non-English languages, and are amplified when the request comes from a spoken input. Finally, by surveying the participants who contributed to RedVox, we document the unique personal and privacy challenges of collecting speech da
    
[^199]: 扩展项目反应理论以实现高效且有意义的跨语言评估

    Extending Item Response Theory for Efficient and Meaningful Multilingual Evaluation

    [https://arxiv.org/abs/2606.15643](https://arxiv.org/abs/2606.15643)

    提出 Multilingual-IRT 统计框架，通过扩展项目反应理论引入逐语言难度偏差、分离区分度和能力残差，同时解决多语言评估中的线性扩展成本、翻译错误易被忽视及文化知识混淆三大问题，并能以更低误差预测模型在未见样本上的表现。

    

    多语言基准测试是跨语言评估大型语言模型的核心工具，但它们存在三个问题：全面评估的成本随语言数量线性增长、自动翻译引入的错误在大规模场景下容易被忽视，以及部分题目混淆了通用知识与特定文化知识。我们提出一个统一的统计框架 Multilingual-IRT 来同时解决这三个问题，该框架对项目反应理论进行了扩展，引入了逐语言难度偏差、用于区分内容效应与语言效应的分离区分度，以及逐语言能力残差。我们在两个覆盖不同领域和任务类型的多语言基准上，对总计 29 种语言的 25 个大型语言模型拟合了 Multilingual-IRT，结果表明拟合得到的参数支持三项实际应用：以比最强的基于准确率的基线最多低 16% 的误差预测模型在未观测实例上的性能、识别翻译质量有问题的条目，以及区分模型对通用知识与特定文化知识的掌握程度。

    arXiv:2606.15643v2 Announce Type: replace  Abstract: Multilingual benchmarks are central to evaluating large language models (LLMs) across languages, but they suffer from three issues: exhaustive evaluation scales linearly with the number of languages, automatic translation introduces errors that are easily missed at scale, and some items conflate general and culture-specific knowledge. We address all three with a unified statistical framework, Multilingual-IRT, which extends Item Response Theory with per-language difficulty deviations, split discriminability separating content from language effects, and per-language ability residuals. Fitting Multilingual-IRT on 25 LLMs across a total of 29 languages over two multilingual benchmarks covering different domains and task types, we show that the fitted parameters support three practical applications: predicting performance on unobserved instances with up to 16% lower error than the strongest accuracy-based baseline, identifying translatio
    
[^200]: OpenMedReason：面向医学视觉-语言模型的科学推理监督

    OpenMedReason: Scientific Reasoning Supervision for Medical Vision-Language Models

    [https://arxiv.org/abs/2606.12169](https://arxiv.org/abs/2606.12169)

    该论文提出了OpenMedReason——一个包含约45万样本的大规模开放多模态医学推理语料库，其中19.6万样本具有基于人类撰写的生物医学出版物的推理轨迹，并配套推出OpenMedReason-Bench基准，可从感知、医学知识和推理依据三个维度对医学视觉-语言模型进行超越最终答案准确率的细粒度评估。

    

    大型视觉-语言模型（LVLMs）在高风险临床应用中，需要基于视觉证据和临床知识的推理能力，而不仅仅是给出正确的最终答案。我们提出了OpenMedReason，一个大规模、开放的多模态医学推理语料库，包含约45万个样本，其中19.6万个样本的推理轨迹基于人类撰写的生物医学出版物。OpenMedReason提供了超越合成思维链的高保真监督信号，涵盖多种医学领域的视觉模态，如放射扫描图像、显微图像、可见光照片和图表等。我们还配套推出了OpenMedReason-Bench，这是一个留出式基准测试，可以从感知、医学知识和推理依据这三个互补的能力维度对LVLMs进行细粒度评估，实现了超越最终答案准确率的诊断性评估。OpenMedReason是一个丰富的训练资源。

    arXiv:2606.12169v2 Announce Type: replace-cross  Abstract: High-stakes clinical use of large vision-language models (LVLMs) requires reasoning that is grounded in visual evidence and clinical knowledge, not just correct final answers. We introduce OpenMedReason, a large-scale, open multimodal medical reasoning corpus comprising approximately 450K examples, including 196K examples with reasoning traces grounded in human-authored biomedical publications. OpenMedReason provides high-fidelity supervision beyond synthetic chains of thought, covering diverse medical domain vision modalities such as radiological scans, microscopic images, visible light photographs, charts, and others. We complement it with OpenMedReason-Bench, a held-out benchmark that allows fine-grained evaluation of LVLMs along three complementary axes of capability, including perception, medical knowledge, and rationale, enabling diagnostic evaluation beyond final-answer accuracy. OpenMedReason is a rich training resource
    
[^201]: 关于指令微调大语言模型解码时真实性方法的对照研究

    A Controlled Study of Decoding-Time Truthfulness Methods on Instruction-Tuned LLMs

    [https://arxiv.org/abs/2606.12160](https://arxiv.org/abs/2606.12160)

    本研究设计了一个包含六项严格对照的评估框架，发现解码时真实性方法在指令微调LLM上失去了效果——在完整TruthfulQA基准上没有任何token级方法能取得统计显著的改进，表明此类方法此前报告的提升在现代指令微调模型上不再成立。

    

    解码时真实性方法——包括层对比解码、推理时干预和学习得到的logit适配器——在应用于基础语言模型时，已在TruthfulQA基准上展示了10-30点的性能提升。然而，现代指令微调的大语言模型（LLM）已经达到了相当高的基线水平（61-76%），这引发了这些方法在实践中是否仍然有效的问题。我们设计了一个包含六项对照的评估框架——分布外训练、多裁判验证、简单解码基线、混杂因素控制、bootstrap置信区间和种子方差——并将其应用于5个模型（1B-70B规模）、3个基准和15种方法上。我们发现，在严格对照条件下，先前报告的提升大幅缩水：在完整的TruthfulQA基准（N=817）上，没有任何token级方法达到统计显著的改进，表现最好的学习适配器比贪心解码低2.0分（p=.23）。我们识别出五种评估……（原文摘要在此处被截断）

    arXiv:2606.12160v3 Announce Type: replace  Abstract: Decoding-time truthfulness methods -- layer-contrast decoding, inference-time intervention, and learned logit adapters -- have demonstrated 10-30 point gains on TruthfulQA when applied to base language models. However, modern instruction-tuned LLMs already achieve substantially higher baselines (61-76%), raising the question of whether these methods remain effective in practice. We design a six-control evaluation framework -- out-of-distribution training, multi-judge validation, simple decoding baselines, confound controls, bootstrap confidence intervals, and seed variance -- and apply it across 5 models (1B-70B), 3 benchmarks, and 15 methods. We find that previously reported gains shrink substantially under strict controls: on the full TruthfulQA benchmark (N=817), no token-level method achieves statistically significant improvement, and the best learned adapter scores -2.0 points below greedy (p=.23). We identify five evaluation se
    
[^202]: 人类标签变异作为稳定信号：通过跨标注者偏好优化学习标注者特定的解释行为

    Human Label Variation as Stable Signal: Learning Annotator-Specific Explanation Behavior via Cross-Annotator Preference Optimization

    [https://arxiv.org/abs/2605.28802](https://arxiv.org/abs/2605.28802)

    本文提出跨标注者偏好优化（CAPO）方法，通过将目标标注者的解释与其他标注者对同一输入的有效但特异性较低的标注进行对比训练，使大语言模型能够学习并复现特定标注者的解释行为。

    

    自由文本解释通过揭示标注者决策背后的推理和偏好，将人类标签变异（HLV）的研究拓展到标签分歧之外。我们研究大型语言模型（LLM）能否学习并复现这种标注者特定的标签解释行为。我们使用两个句子对任务——自然语言推理和释义判断——每个任务各有四名标注者，首先分析标注者是否表现出稳定的个体模式。我们发现，由于强烈的输入内容效应，这种模式在单次标注层面较为微弱，但在经过输入内容消减和标注者层面聚合后变得可检测。随后，我们比较了提示和监督微调（SFT）基线方法，并提出了跨标注者偏好优化（CAPO），该方法将目标标注者的回答与同一输入下其他有效但目标特异性较低的标注进行对比。实验表明，提示方法的能力有限……（摘要内容在此处截断）

    arXiv:2605.28802v2 Announce Type: replace  Abstract: Free-text explanations extend human label variation (HLV) beyond label disagreement by revealing the reasoning and preferences behind annotators' decisions. We study whether large language models (LLMs) can learn and reproduce such annotator-specific label-explanation behavior. Using two sentence-pair tasks with four annotators each -- natural language inference and paraphrase judgment -- we first analyze whether annotators exhibit stable individual patterns. We find that such patterns are weak at the single-annotation level due to strong input-content effects, but become detectable after input-content reduction and annotator-level aggregation. We then compare prompting and supervised fine-tuning (SFT) baselines and propose cross-annotator preference optimization (CAPO), which contrasts a target annotator's response with other valid but less target-specific annotations for the same input. Experiments show that prompting is limited an
    
[^203]: 从不可靠证据中学习心智模型

    Learning Mental Models From Unreliable Evidence

    [https://arxiv.org/abs/2605.24528](https://arxiv.org/abs/2605.24528)

    本文提出一个基于贝叶斯粒子推断的计算框架，将假设表示为证据约束或可执行程序两种互补形式，形式化解释了儿童在“盒子任务”中如何于环境不确定时持续生成新假设并构建心智模型。

    

    儿童尽管世界知识有限，却能在不确定性下熟练地构建心智模型。是哪些计算原理使这成为可能？我们在一个交互式物理“盒子任务”中研究这个问题，参与者通过与一个随机且部分可观测的环境互动来推断一个潜在原因。盒子任务最初是为定性研究儿童的解谜行为而设计的。我们贡献了一种针对该行为的计算分析，形式化了儿童生成新假设、并随着推理的展开应对环境不确定性的认知过程。我们的建模框架基于贝叶斯粒子推断，该框架维持一小组工作假设并持续生成新的假设。我们在此框架内给出了两种互补的假设表示实现：（1）作为对证据的约束，（2）作为针对证据进行评估的可执行程序。

    arXiv:2605.24528v3 Announce Type: replace  Abstract: Children expertly construct mental models under uncertainty despite limited world knowledge. Which computational principles make this possible? We study this question in an interactive physical Box Task in which participants infer a latent cause through interaction with a stochastic and partially observed environment. The Box Task was originally designed to study children's puzzle-solving qualitatively. We contribute a computational analysis of behavior that formalizes the cognitive process by which children generate new hypotheses and respond to environmental uncertainty as inference unfolds. Our modeling framework is based on Bayesian particle-based inference, which maintains a small set of working hypotheses and continually generates new ones. We give two complementary implementations of hypothesis representations within this framework: (1) as constraints on evidence, and (2) as executable programs evaluated against evidence. Usin
    
[^204]: SafeLens：快速与慢速筛选的审慎高效视频护栏

    SafeLens: Deliberate and Efficient Video Guardrails with Fast-and-Slow Screening

    [https://arxiv.org/abs/2605.17610](https://arxiv.org/abs/2605.17610)

    SafeLens通过快速与慢速推理架构，动态分配计算资源，并利用影响引导过滤构建高质量数据集，实现了高效且准确的视频内容审核。

    

    arXiv:2605.17610v2 公告类型：替换-交叉 摘要：在线视频平台和AI生成内容的快速增长，使得可靠的视频护栏成为安全性和实际部署的关键挑战。虽然大多数视频可以通过快速模式识别进行筛选，但一小部分需要对时间复杂内容和细微政策约束进行更深层次的推理。现有方法通常对所有输入统一应用大型视觉-语言模型，导致高推理成本和计算分配效率低下。我们提出了SafeLens，一个视频护栏框架，引入了快速与慢速推理架构，以实现高效且准确的内容审核，并根据输入变化计算成本。此外，我们通过将影响引导过滤应用于SafeWatch数据集，构建了一个高质量数据集，仅保留原始数据的2.4%。为进一步解决训练时扩展的局限性，我们启用了测试时……

    arXiv:2605.17610v2 Announce Type: replace-cross  Abstract: The rapid growth of online video platforms and AI-generated content has made reliable video guardrails a key challenge for safety and real-world deployment. While most videos can be screened through fast pattern recognition, a small subset requires deeper reasoning over temporally complex content and nuanced policy constraints. Existing approaches typically rely on large vision-language models applied uniformly across all inputs, resulting in high inference costs and inefficient allocation of computation. We propose SafeLens, a video guardrail framework that introduces a fast-and-slow inference architecture for efficient and accurate content moderation with variable computational cost across inputs. Additionally, we construct a high-quality dataset by applying influence-guided filtering to the SafeWatch Dataset, retaining only 2.4% of the original data. To further address limitations of training-time scaling, we enable test-tim
    
[^205]: SEMA-RAG：一种面向医学推理的自进化多智能体检索增强生成框架

    SEMA-RAG: A Self-Evolving Multi-Agent Retrieval-Augmented Generation Framework for Medical Reasoning

    [https://arxiv.org/abs/2605.17101](https://arxiv.org/abs/2605.17101)

    该论文提出SEMA-RAG框架，通过将解释、探索与裁决等异构任务解耦给多个自进化的专门智能体，并引入动态多轮检索探索，使检索过程对齐临床推理的多阶段特性，从而解决医学问答中查询语义解释不足与证据链不可靠的问题。

    

    检索增强生成被广泛用于缓解医学问答中的幻觉和知识过时等风险，但其以单轮、静态检索为主的范式与临床推理的多阶段过程并不匹配。这种被压缩的工作流程引发了两个结构性缺陷：从问题到查询的转换往往缺乏基于临床的语义解释，且检索缺乏迭代式的充分性反馈，导致难以形成可靠的证据链。我们认为这两个问题都源于一个更深层次的原因：将解释、探索和裁决等异构任务过度加载到单一推理链上。解决之道是通过任务解耦和动态多轮探索来重构工作流程。为此，我们提出了SEMA-RAG，一种面向医学问答的自进化多智能体RAG框架，它将这些角色分配给三个专门化的……（摘要原文在此处被截断）

    arXiv:2605.17101v3 Announce Type: replace-cross  Abstract: Retrieval-Augmented Generation (RAG) is widely employed to mitigate risks such as hallucinations and knowledge obsolescence in medical question answering, yet its predominantly single-round, static retrieval paradigm misaligns with the multi-stage process of clinical reasoning. This compressed workflow induces two structural deficiencies: question-to-query translation often lacks clinically grounded semantic interpretation, and retrieval lacks iterative sufficiency feedback, making it difficult to form reliable evidence chains. We argue that both issues stem from a deeper cause: overloading a single reasoning chain with heterogeneous tasks of interpretation, exploration, and adjudication. The remedy is to reconstruct the workflow via task decoupling and dynamic multi-round exploration. To this end, we propose SEMA-RAG, a Self-Evolving Multi-Agent RAG framework for medical question answering, which assigns these roles to three s
    
[^206]: DACA-GRPO：面向扩散语言模型强化学习的去噪感知信用分配方法

    DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models

    [https://arxiv.org/abs/2605.16342](https://arxiv.org/abs/2605.16342)

    该论文提出DACA-GRPO方法，通过去噪进度分数和分层掩码似然两个互补机制，为扩散语言模型的GRPO式强化学习提供时间维度的信用分配并减少平均场偏差，且可即插即用地叠加到现有训练器上。

    

    扩散大语言模型是自回归模型一种颇具吸引力的替代方案，近期已有研究工作将GRPO风格的强化学习应用于其训练。然而这些方法存在两个共同的弱点：一是缺乏时间维度上的信用分配，将所有去噪步骤视为同等重要；二是使用有偏的平均场似然估计来优化策略。为解决这些问题，我们提出了面向GRPO的去噪感知信用分配方法（DACA-GRPO），这是一种轻量级、即插即用的增强方案，可适用于任何GRPO风格的训练器。DACA-GRPO引入了两个互补的机制：去噪进度分数，它能够从中间预测中提取每个词元的重要性权重，且不产生任何额外的前向计算成本；分层掩码似然，它将词元位置划分为不同层级，使每个词元的预测都能以序列的大部分内容作为上下文，从而降低平均场偏差。在三种GRPO风格的基础方法之上应用，DACA-GRPO

    arXiv:2605.16342v2 Announce Type: replace-cross  Abstract: Diffusion large language models are a compelling alternative to autoregressive models, and recent work adapts GRPO-style reinforcement learning to train them. The resulting methods share two weaknesses: they lack temporal credit assignment, treating all denoising steps as equally important, and they optimize the policy with biased mean-field likelihood estimates. To address these, we propose Denoising-Aware Credit Assignment for GRPO (DACA-GRPO), a lightweight, plug-and-play enhancement for any GRPO-style trainer. DACA-GRPO introduces two complementary mechanisms: Denoising Progress Scores, which extract per-token importance weights from intermediate predictions at no additional forward cost, and Stratified Masking Likelihood, which partitions token positions into strata so that each token is predicted with most of the sequence as context, reducing the mean-field bias. Applied on top of three GRPO-style base methods, DACA-GRPO 
    
[^207]: 扩散模型应该进入语言模型的哪个位置？几何引导的隐状态替换

    Where Should Diffusion Enter a Language Model? Geometry-Guided Hidden-State Replacement

    [https://arxiv.org/abs/2605.14368](https://arxiv.org/abs/2605.14368)

    该论文提出用三个无需训练的表示几何指标（局部紧凑性、全局刚度、有效秩）来定位预训练语言模型中与扩散最兼容的接口层，并据此构建DiHAL框架，将选定接口下方的前缀替换为条件扩散模块，同时保留预训练后缀以提升模型能力。

    

    连续扩散语言模型需要选择一个去噪操作所在的表示空间，然而哪些表示与扩散最兼容仍不清楚。我们研究了一个设计问题：在预训练语言模型内部，连续扩散应该在哪里运行？我们将其形式化为一个隐状态接口选择问题，并假设可以从表示几何中识别出扩散友好的接口。我们使用三个无需训练的几何代理指标将这一假设付诸实践：局部紧凑性、全局刚度和有效秩。在三个预训练骨干模型上的实验表明，所得的几何分数能够超越层深度的视角预测扩散可桥接性，并识别出一个非平凡的内层最优位置。随后，我们构建了DiHAL，一个“定位并替换”框架，它用条件扩散替换选定接口下方的Transformer前缀部分，同时保留预训练的后缀部分。

    arXiv:2605.14368v3 Announce Type: replace-cross  Abstract: Continuous diffusion language models require choosing a representation space in which denoising operates, yet it remains unclear which representations are most compatible with diffusion. We study a design question: where inside a pretrained language model should continuous diffusion operate? We formulate this as a hidden-state interface-selection problem and hypothesize that diffusion-friendly interfaces can be identified from representation geometry. We operationalize this hypothesis using three training-free geometric proxies: local compactness, global stiffness, and effective rank. Across three pretrained backbones, the resulting geometry score predicts diffusion bridgeability beyond layer depth and identifies a non-trivial interior optimum. We then instantiate DiHAL, a Locate-and-Replace framework that replaces the transformer prefix below a selected interface with conditional diffusion while retaining the pretrained suffix
    
[^208]: WorldSpeech：来自世界各地的多语言语音语料库

    WorldSpeech: A Multilingual Speech Corpus from Around the World

    [https://arxiv.org/abs/2605.09167](https://arxiv.org/abs/2605.09167)

    WorldSpeech是一个涵盖76种语言、共6.5万小时对齐数据的多语言语音语料库，在其上微调ASR模型可使11种语言的词错误率平均相对降低63.5%。

    

    自动语音识别（ASR）在拥有丰富音频-文本配对数据的高资源语言上表现出色，但由于公开可用的对齐数据有限，其在大多数语言上的准确率会急剧下降。为此，我们推出了WorldSpeech，一个24 kHz的多语言语音语料库，包含涵盖76种语言的6.5万小时对齐音频-文本数据，收集自多样化的公开来源，包括议会会议记录、国际广播以及公共领域有声读物。对于37种语言，WorldSpeech提供了超过200小时的对齐语音，其中28种语言超过500小时，24种语言超过1000小时。在WorldSpeech上微调现有ASR模型，可在11种类型学上各异的语言中平均相对降低63.5%的词错误率。

    arXiv:2605.09167v2 Announce Type: replace-cross  Abstract: Automatic speech recognition (ASR) performs well for high-resource languages with abundant paired audio-transcript data, but its accuracy degrades sharply for most languages due to limited publicly available aligned data. To this end, we introduce WorldSpeech, a 24 kHz multilingual speech corpus comprising 65k hours of aligned audio-transcript data across 76 languages, collected from diverse public sources including parliamentary proceedings, international broadcasts, and public-domain audiobooks. For 37 languages, WorldSpeech provides more than 200 hours of aligned speech, with 28 exceeding 500 hours and 24 surpassing 1k hours. Fine-tuning existing ASR models on WorldSpeech results in an average relative Word-Error-Rate reduction of 63.5% across 11 typologically diverse languages.
    
[^209]: 接地鸿沟：大语言模型锚定抽象概念含义的方式与人类有何不同

    The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans

    [https://arxiv.org/abs/2605.08837](https://arxiv.org/abs/2605.08837)

    本研究在21个大语言模型上重复认知科学实验，发现模型在抽象概念的“接地”上与人类存在显著鸿沟：模型过度依赖词语关联、缺乏与情绪和内部状态相关的属性，与人类回答的相关性最高仅达 r=0.37，远低于人与人之间超过 r=0.9 的上限。

    

    抽象概念——如正义、理论、可得性——没有单一可感知的指涉对象；在人脑中，它们的含义源自经验、情感与社会情境交织而成的网络。大语言模型（LLM）是否以类似的方式为抽象概念建立接地？我们通过在21个前沿及开源权重的大语言模型上重复认知科学中的属性生成实验来研究这一问题。在所有模型和实验中，我们发现了一个一致的模式：与人类相比，模型过度依赖词语关联，而对与情绪和内部状态相关的属性生成不足。这产生了一个巨大且一致的接地鸿沟：没有任何模型与人类回答的皮尔逊相关系数超过 r=0.37，而人与人之间的上限则超过 r=0.9。为了更好地解释这一鸿沟，我们还重复了一项关于接地类别的评级实验，发现在该任务中LLM与人类判断更为接近，且随着模型规模的增大，这种一致性也在提升。

    arXiv:2605.08837v2 Announce Type: replace-cross  Abstract: Abstract concepts - justice, theory, availability - have no single perceivable referent; in the human brain, their meaning emerges from a web of experiences, affect, and social context. Do large language models (LLMs) ground abstract concepts in a similar way? We study this by replicating property-generation experiments from cognitive science on 21 frontier and open-weight LLMs. Across models and experiments, we find a consistent pattern: when compared to humans, models rely too heavily on word associations, and underproduce properties tied to emotion and internal states. This yields a large and consistent grounding gap: no model exceeds a Pearson correlation r=0.37 with human responses, compared to a human-to-human ceiling above r=0.9. To better interpret this gap, we also replicate a rating experiment on grounding categories and find that here LLMs align more closely with human judgment, and alignment improves as models get l
    
[^210]: 轨迹即教师：基于能量导航蒸馏的少步离散流匹配

    Trajectory as the Teacher: Few-Step Discrete Flow Matching via Energy-Navigated Distillation

    [https://arxiv.org/abs/2605.07924](https://arxiv.org/abs/2605.07924)

    该论文提出TS-DFM，指出少步蒸馏的瓶颈在于盲目随机的训练轨迹而非学生模型容量，并通过轻量级能量罗盘在训练阶段对每个中点进行引导导航、选出最连贯的续写，从而在不增加推理成本的前提下实现高质量的少步离散流匹配。

    

    离散流匹配通过将噪声标记迭代地转换为连贯的语言来生成文本，但可能需要数百次前向传播。蒸馏方法利用多步轨迹训练学生模型，使其在少数几步内复现该过程。当学生模型表现不佳时，通常的解释是其容量不足。我们持相反观点：瓶颈在于轨迹本身，而非学生模型。每条训练轨迹都是通过一系列盲目的随机跳跃构建的，没有任何对序列质量的评估；早期中点处的一个错误决策会传播到后续步骤，而学生模型却必须模仿这一结果。轨迹塑形离散流匹配（TS-DFM）用引导式导航取代这些盲目跳跃：一个轻量级的能量罗盘在每个中点评估候选续写，并选出最连贯的一个。所有塑形仅发生在训练阶段，推理成本保持不变。在1.7亿参数的语言模型上……（原文摘要在此处截断）

    arXiv:2605.07924v2 Announce Type: replace-cross  Abstract: Discrete flow matching generates text by iteratively transforming noise tokens into coherent language, but may require hundreds of forward passes. Distillation uses the multi-step trajectory to train a student to reproduce the process in a few steps. When the student underperforms, the usual explanation is insufficient capacity. We argue the opposite: the trajectory is the bottleneck, not the student. Each training trajectory is built through a chain of blind stochastic jumps with no evaluation of sequence quality; a single bad decision at an early midpoint propagates through subsequent steps, yet the student must imitate the result. Trajectory-Shaped Discrete Flow Matching (TS-DFM) replaces these blind jumps with guided navigation: a lightweight energy compass evaluates candidate continuations at each midpoint, selecting the most coherent. All shaping is training-only; inference cost is unchanged. On 170M-parameter language mo
    
[^211]: CuraView：一种基于GraphRAG增强知识验证的医学幻觉检测多智能体框架

    CuraView: A Multi-Agent Framework for Medical Hallucination Detection with GraphRAG-Enhanced Knowledge Verification

    [https://arxiv.org/abs/2605.03476](https://arxiv.org/abs/2605.03476)

    CuraView是一个多智能体框架，通过基于GraphRAG的知识图谱和四级证据分类体系，对出院摘要中的忠实性幻觉进行句子级检测，并生成结构化、可解释的证据链，以保障患者安全。

    

    出院摘要需要从冗长的电子健康记录（EHR）中提取关键信息，人工完成这一过程非常耗费人力。大语言模型（LLM）可以提高生成效率，然而它们容易产生忠实性幻觉，即与源记录相矛盾的陈述，这会直接危及患者安全。为解决这一问题，我们提出了CuraView，一个用于对出院摘要中的忠实性幻觉进行句子级检测和基于证据解释的多智能体框架。CuraView基于患者级电子健康记录构建了基于GraphRAG的知识图谱，并实现了闭环的“生成-检测”流水线，通过句子级证据检索和分类，涵盖从强支持到直接矛盾的四个证据等级（E1-E4），从而生成结构化且可解释的证据链。我们在250名患者的子集上对CuraView进行了评估。

    arXiv:2605.03476v2 Announce Type: replace-cross  Abstract: Discharge summaries require extracting critical information from lengthy electronic health records (EHRs), a process that is labor-intensive when performed manually. Large language models (LLMs) can improve generation efficiency; however, they are prone to producing faithfulness hallucinations, statements that contradict source records, posing direct risks to patient safety. To address this, we present CuraView, a multi-agent framework for sentence-level detection and evidence-grounded explanation of faithfulness hallucinations in discharge summaries. CuraView constructs a GraphRAG-based knowledge graph from patient-level EHRs and implements a closed-loop generation-detection pipeline with sentence-level evidence retrieval and classification spanning four evidence grades from strong support to direct contradiction (E1-E4), yielding structured and interpretable evidence chains.   We evaluate CuraView on a subset of 250 patients 
    
[^212]: AI能为新闻去偏见吗？大语言模型干预提升了跨党派接受度，但LLMs高估了自身的有效性

    Can AI Debias the News? LLM Interventions Improve Cross-Partisan Receptivity but LLMs Overestimate Their Own Effectiveness

    [https://arxiv.org/abs/2605.01006](https://arxiv.org/abs/2605.01006)

    该研究发现，大语言模型对党派新闻标题进行实质性重新表述可显著提升保守派读者对自由派新闻的信任与参与意愿且不引发自由派反弹，但LLM模拟的被试会高估干预效果——其展现出的效果在真实人类读者中并未出现。

    

    党派新闻媒体侵蚀了跨党派之间的信任，而大语言模型提供了大规模为这类内容去除偏见的可能性。通过两项预注册实验，我们检验了大语言模型对自由派新闻标题进行去偏见处理能否改善保守派读者与信任相关的判断。在研究1中，细微的词汇去偏见（用温和的同义词替换情绪化词汇）对所有结果均无影响。研究2发现，更实质性的重新表述干预显著提高了保守派对自由派新闻标题的感知可信度、内容完整性和参与意愿，且未在自由派读者中产生反弹效应。在研究1中，该干预在使用六种不同模型（o3-mini、o3、GPT-4o mini、GPT-4o、GPT-5 mini和GPT-5）模拟的“硅基参与者”中产生了稳健的效果，但对真实人类读者却没有任何影响。在研究2中，该干预在硅基参与者中的效果……

    arXiv:2605.01006v4 Announce Type: replace  Abstract: Partisan news media erode cross-partisan trust, but large language models (LLMs) offer the potential of debiasing such content at scale. Across two pre-registered experiments, we tested whether LLM-generated debiasing of liberal news headlines improves conservative readers' trust-relevant judgments. In Study 1, subtle lexical debiasing (replacing emotive words with moderate synonyms) had no effect on any outcome. Study 2 found that a more substantive reframing intervention significantly increased conservatives' perceived trustworthiness, completeness, and willingness to engage with liberal news headlines, without producing a backfire effect among liberals. In Study 1, the intervention produced robust effects across silicon participants simulated with six different models (o3-mini, o3, GPT-4o mini, GPT-4o, GPT-5 mini, and GPT-5), whereas it had no impact on human readers. In Study 2, the intervention's effects among silicon participan
    
[^213]: 面向冻结大语言模型的证据高亮学习方法

    Learning Evidence Highlighting for Frozen LLMs

    [https://arxiv.org/abs/2604.22565](https://arxiv.org/abs/2604.22565)

    HiLight框架通过训练轻量级Actor在冻结LLM的输入中对关键证据插入最小高亮标记，仅依靠Solver的下游任务奖励进行训练而无需证据标签或模型内部信息，在序列推荐和问答任务上持续优于手动提示和强基线。

    

    大语言模型（LLMs）能够在聚焦的输入上进行良好推理，但在长而嘈杂的上下文中常常会遗漏决定性的证据。我们提出了HiLight，一个证据强调框架，它将证据选择转化为冻结LLM的一个可学习的、非破坏性的输入侧控制问题。HiLight不是对输入进行检索、剪枝、压缩或重写，而是训练一个轻量级的强调执行器在关键片段周围插入最小的高亮标记，同时保留原始上下文。随后由冻结的求解器对强调后的输入进行推理。Actor仅从Solver的下游任务奖励中进行训练，无需证据标签、Solver的梯度、logits或内部激活。这为检索式的硬选择、上下文压缩和实例级提示重写提供了一种与求解器兼容的替代方案。在序列推荐和问答任务上，HiLight始终优于手动提示和更强的基线方法。

    arXiv:2604.22565v4 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) can reason well over focused inputs, yet often miss decisive evidence buried in long, noisy contexts. We introduce HiLight, an Evidence Emphasis framework that turns evidence selection into a learned, non-destructive input-side control problem for frozen LLMs. Rather than retrieving, pruning, compressing, or rewriting the input, HiLight trains a lightweight Emphasis Actor to insert minimal highlight tags around pivotal spans while preserving the original context. A frozen Solver then reasons over the emphasized input. The Actor is trained only from the Solver's downstream task reward, requiring no evidence labels, Solver gradients, logits, or internal activations. This yields a solver-compatible alternative to retrieval-style hard selection, context compression, and instance-level prompt rewriting. Across sequential recommendation and QA, HiLight consistently improves over manual prompting and stron
    
[^214]: 音系子空间坍缩在群体层面与病因相关且跨语言形状稳定：来自3,374名说话者的证据

    Phonological Subspace Collapse Is Aetiology-Associated at the Group Level and Shape-Stable Across Languages: Evidence from 3,374 Speakers

    [https://arxiv.org/abs/2604.21706](https://arxiv.org/abs/2604.21706)

    该论文将无需训练的音系特征可分性（d-prime）测量方法大规模扩展至12种语言、3,374名说话者，发现音系子空间坍缩模式在群体层面与病因相关，且其形状在不同语言间保持稳定。

    

    我们将一种无需训练的方法——用于在冻结的自监督语音表示中测量音系特征可分性（d-prime）——扩展至来自12种语言、25个数据集的3,374名说话者，并使用了六个骨干模型。主要比较涵盖帕金森病（PD）、脑瘫（CP）、肌萎缩侧索硬化症（ALS）、唐氏综合征（DS）、中风以及健康对照组。首先，在这六个组别中，13个特征里有10个显示出大效应量，且PD在复合辅音d-prime上与CP、DS和中风存在差异。严重程度构成的差异可能是造成这种分离的原因之一。在已记录的严重程度类别内部，特征差异在轻度说话者中依然存在，包括同一英语语料库中的CP、ALS和DS说话者；而合并统计的中度说话者则几乎未表现出辅音分离。表观呈现的PD特征轮廓对健康对照参考的选择较为敏感，且仍与语言和语料库因素存在混淆。其次，PD的跨语言特征轮廓相似性很高，……

    arXiv:2604.21706v2 Announce Type: replace  Abstract: We extend our training-free method for measuring phonological feature separability (d-prime) in frozen self-supervised speech representations to 3,374 speakers from 25 datasets in 12 languages, using six backbones. The main comparisons cover Parkinson's disease (PD), cerebral palsy (CP), amyotrophic lateral sclerosis (ALS), Down syndrome (DS), stroke and healthy controls. First, across these six groups, 10 of 13 features show large effects, and PD differs from CP, DS, and stroke on composite consonant d-prime. Severity mix may contribute to this separation. Within recorded severity categories, feature differences persist among mild speakers, including CP, ALS, and DS speakers within one English corpus. Pooled moderate speakers show little consonant separation. The apparent PD profile is sensitive to the healthy-control reference and remains confounded with language and corpus. Second, cross-language profile similarity is high for PD,
    
[^215]: GraSP：面向大语言模型智能体的图结构技能组合架构

    GraSP: Graph-Structured Skill Compositions for LLM Agents

    [https://arxiv.org/abs/2604.17870](https://arxiv.org/abs/2604.17870)

    GraSP通过将检索到的技能编译为带类型化边的任务特定技能有向无环图，并结合节点级执行验证与五种类型化修复算子实现局部化恢复，在不需任务级标注的情况下将重规划复杂度从O(N)降至O(d^h)，并在全部48个模型-基准组合中取得最优性能。

    

    arXiv:2604.17870v2 公告类型：替换 摘要：给大语言模型（LLM）智能体更多技能并不总能提升性能：由两三个技能组成的聚焦技能集有时反而优于全面的技能文档。我们提出GraSP，这是一种可执行的技能图架构，在技能检索与执行之间插入了一个编译层。GraSP将检索到的程序性技能编译为任务特定的有向无环图（DAG），图中带有类型化的边，用以编码前提-效果、数据和顺序依赖关系。它在每个节点上验证执行情况，并利用五种类型化的修复算子将恢复过程限定在受影响的子图内，从而将重规划复杂度从O(N)降低到O(d^h)。该编译器使用可复用的技能接口，无需针对每个任务的图结构或元数据标注。在ALFWorld、ScienceWorld、WebShop和InterCode四个基准上，GraSP在八个LLM骨干的全部48个模型-数据集划分组合中均取得最高平均分数，相比最强基线最多提升19分，并降低了环境（原文此处截断）。

    arXiv:2604.17870v2 Announce Type: replace  Abstract: Giving LLM agents more skills does not always improve performance: focused sets of two or three skills can outperform comprehensive documentation. We present GraSP, an executable skill graph architecture that inserts a compilation layer between skill retrieval and execution. GraSP compiles retrieved procedural skills into a task-specific directed acyclic graph with typed edges that encode precondition-effect, data, and ordering dependencies. It verifies execution at each node and uses five typed repair operators to confine recovery to the affected subgraph, reducing replanning complexity from O(N) to O(d^h). The compiler uses reusable skill interfaces and requires no per-task graph or metadata annotations. Across ALFWorld, ScienceWorld, WebShop, and InterCode, GraSP achieves the highest mean score in all 48 model-split combinations across eight LLM backbones, improving on the strongest baseline by up to 19 points and reducing environ
    
[^216]: 合成ESL风格语言变体与排版变体对大语言模型性能的单独及联合影响

    Individual and Combined Effects of Synthetic ESL-Style and Typographical Variation on LLM Performance

    [https://arxiv.org/abs/2604.04723](https://arxiv.org/abs/2604.04723)

    该研究发现当ESL风格语言变化与排版扰动同时出现时，大语言模型的性能下降通常大于两种扰动单独作用之和的单独效应，表明对单一扰动的鲁棒性测试无法预测组合扰动下的模型表现。

    

    大语言模型（LLM）基准测试通常使用干净的基准英语提示。在实际应用中，提示可能在语法、词序、用词和拼写等方面存在变化，且多种变化形式可能同时出现。以往的研究通常将英语作为第二语言（ESL）风格的变化与排版错误分开考察。我们提出一个问题：模型对这两种变换各自的鲁棒性能否描述两者同时发生时的模型行为。我们在四种匹配条件下，对四个指令微调模型在六个封闭式和开放式基准上进行了评估：干净的基准英语、合成的基于母语知识的ESL风格变化、排版扰动，以及两者的组合。我们还评估了采样得到的变换是否保留了原始任务，并将自动评估结果与人工判断进行了比较。结果表明，组合条件通常比任一单独条件产生更大的分数下降。（注：原摘要末句在此处被截断，其与分数下降总和的关系未完整给出）

    arXiv:2604.04723v2 Announce Type: replace-cross  Abstract: Large language model (LLM) benchmarks often use clean benchmark English prompts. In practice, prompts may vary in grammar, word order, word choice, and spelling, and several forms of variation may occur together. Previous studies have usually examined English-as-a-second-language (ESL)-style variation and typographical errors separately. We ask whether robustness to either transformation describes model behavior when the two occur together. We evaluate four instruction-tuned models on six closed- and open-ended benchmarks under four matched conditions: clean benchmark English, synthetic first-language-informed ESL-style variation, typographical perturbation, and their combination. We also assess whether sampled transformations preserve the original task and compare automated evaluations with human judgments. The combined condition generally produces larger score decreases than either isolated condition. Its relation to the sum 
    
[^217]: CRoCoDiL：面向语言的连续且鲁棒的受控扩散

    CRoCoDiL: Continuous and Robust Controlled Diffusion for Language

    [https://arxiv.org/abs/2603.20210](https://arxiv.org/abs/2603.20210)

    该论文提出CRoCoDiL方法，通过将扩散过程转移到连续的句子级语义空间并联合训练编码器-去掩码器架构，解决了掩码扩散模型在词元依赖和语义连贯性方面的局限，并由此形成了一种由MDM算法解码的新型自编码器。

    

    掩码扩散模型（MDMs）为自回归生成提供了一种高效的非因果替代方案，但由于其依赖离散边际分布，常常在词元依赖关系和语义连贯性方面表现不佳。我们通过将扩散过程转移到连续的句子级语义空间来解决这些局限。我们提出了CRoCoDiL（面向语言的连续且鲁棒的条件扩散），这是一种统一的微调方法，联合训练编码器-去掩码器架构，将MDM的去掩码过程建立在连续潜在表示之上。这形成了一种新颖的自编码器，其解码通过MDM算法实现。基于同一框架，我们引入了两种无条件文本合成算法：连续-然后-离散（ConThenDisc），这是一种混合扩散方法，首先在连续空间中生成潜在表示，然后通过MDM将其解码为词元……

    arXiv:2603.20210v4 Announce Type: replace-cross  Abstract: Masked Diffusion Models (MDMs) provide an efficient non-causal alternative to autoregressive generation but often struggle with token dependencies and semantic incoherence due to their reliance on discrete marginal distributions. We address these limitations by shifting the diffusion process into a continuous sentence-level semantic space. We propose CRoCoDiL (Continuous and Robust Conditioned Diffusion for Language), a unified fine-tuning approach that jointly trains an encoder-demasker architecture, grounding the MDM demasking in continuous latent representations. This leads to the formation of a novel autoencoder in which decoding is obtained by an MDM algorithm. Relying on the same framework, we introduce two unconditional text synthesis algorithms: Continuous-Then-Discrete (ConThenDisc), a hybrid-diffusion approach that first generates latent representations in continuous space and then decodes these to tokens via an MDM, 
    
[^218]: 诊断用于压缩数学推理的无监督强化学习：截断规避与策略崩溃

    Diagnosing Unsupervised RL for Compressing Mathematical Reasoning: Truncation Avoidance and Policy Collapse

    [https://arxiv.org/abs/2603.16578](https://arxiv.org/abs/2603.16578)

    该论文通过长度与熵内在奖励的无监督强化学习在固定预算下压缩数学推理，发现模型可短暂实现“截断规避”式压缩随后发生策略崩溃，且基线数学能力越强的模型压缩区间越长、崩溃越晚。

    

    在固定回复预算内压缩数学推理是一个实用但研究不足的场景，其中未生成EOS标记就达到生成上限的回复是不完整的。我们研究带有内在长度与熵奖励的无监督强化学习（RL）能否改善这种固定预算下的结果。我们通过“截断规避”来操作化压缩这一概念：即经EOS验证的截断率下降，同时数学准确率得到维持或提升。在四个大型语言模型（LLM）上，直接的长度惩罚（LP）和累积token熵惩罚（Ent）都可以在策略崩溃之前产生一个短暂的压缩区间。在所评估的模型中，更高的基线数学性能通常对应更长的压缩区间和更晚的崩溃。我们进一步对token熵轨迹进行聚类，构建了一个回复级别的熵空间，其探索区域的扩张速率……（摘要在此处截断）

    arXiv:2603.16578v2 Announce Type: replace-cross  Abstract: Compressing mathematical reasoning within a fixed response budget is a practical but underexplored setting, where responses that reach the generation limit without an EOS token are incomplete. We study whether unsupervised reinforcement learning (RL) with intrinsic lengthand entropy-based rewards can improve this fixed-budget outcome. We operationalize compression through truncation avoidance: the EOS-verified truncation rate decreases while mathematical accuracy is maintained or improved. Across four Large Language Models (LLMs), a direct length penalty (LP) and a cumulative token-entropy penalty (Ent) can produce a transient compression regime before policy collapse. Across the evaluated models, higher baseline mathematical performance is generally associated with a longer regime and later collapse. We further cluster tokenentropy trajectories to construct a responselevel entropy space. The expansion rate of its explored regi
    
[^219]: 更多的Token是理性的吗？作为自适应资源理性的语言模型推理时扩展

    Are More Tokens Rational? Inference-Time Scaling in Language Models as Adaptive Resource Rationality

    [https://arxiv.org/abs/2602.10329](https://arxiv.org/abs/2602.10329)

    本文通过变量归因任务系统地操控任务复杂度，研究语言模型推理时扩展能否在缺乏计算成本显式奖励的情况下涌现自适应资源理性。

    

    人类推理受到资源理性的塑造——即在约束条件下优化性能。最近，推理时扩展已成为一种强大的范式，通过扩展测试时的计算来提升大语言模型的推理性能。具体而言，指令微调模型在推理过程中显式地生成长推理步骤，而大型推理模型（LRM）则通过强化学习训练来发现能够最大化准确率的推理路径。然而，目前尚不清楚这种扩展能否在与计算成本无直接关系的显式奖励下涌现出资源理性。我们引入了一个变量归因任务，在该任务中，模型需要在给定候选变量、输入输出试验样本和预定义逻辑函数的条件下，推断出哪些变量决定了结果。通过改变候选变量和试验样本的数量，我们系统地操控任务复杂度。两种模型都表现出一种趋……（摘要在此处被截断）

    arXiv:2602.10329v2 Announce Type: replace-cross  Abstract: Human reasoning is shaped by resource rationality -- optimizing performance under constraints. Recently, inference-time scaling has emerged as a powerful paradigm to improve the reasoning performance of Large Language Models by expanding test-time computation. Specifically, instruction-tuned (IT) models explicitly generate long reasoning steps during inference, whereas Large Reasoning Models (LRMs) are trained by reinforcement learning to discover reasoning paths that maximize accuracy. However, it remains unclear whether resource-rationality can emerge from such scaling without explicit reward related to computational costs. We introduce a Variable Attribution Task in which models infer which variables determine outcomes given candidate variables, input-output trials, and predefined logical functions. By varying the number of candidate variables and trials, we systematically manipulate task complexity. Both models exhibit a tr
    
[^220]: 数的表征几何学

    The Representational Geometry of Number

    [https://arxiv.org/abs/2602.06843](https://arxiv.org/abs/2602.06843)

    数字概念表征在任务间保持稳定的关联几何结构，任务特定的子空间可通过线性映射相互转换，表明表征共享存在于概念间的几何关系而非概念本身。

    

    认知科学中的一个核心问题是：概念表征究竟会收敛到一个共享流形以支持泛化，还是会分化为正交子空间以最小化任务间的干扰。尽管先前的研究已经为这两种观点都找到了证据，但关于这些性质如何在任务间共存和转换的机制性解释仍然缺失。我们提出，表征的共享并不在于概念本身，而在于概念之间的几何关系。以数字概念作为测试平台、以语言模型作为高维计算基底，我们证明了数字表征在不同任务之间保持稳定的关联结构。特定任务的表征嵌入在不同的子空间中，诸如数值大小和奇偶性等低级特征沿着可分离的线性方向进行编码。至关重要的是，我们发现这些子空间在很大程度上可以通过线性映射相互转换，这表明……

    arXiv:2602.06843v2 Announce Type: replace-cross  Abstract: A central question in cognitive science is whether conceptual representations converge onto a shared manifold to support generalization, or diverge into orthogonal subspaces to minimize task interference. While prior work has discovered evidence for both, a mechanistic account of how these properties coexist and transform across tasks remains elusive. We propose that representational sharing lies not in the concepts themselves, but in the geometric relations between them. Using number concepts as a testbed and language models as high-dimensional computational substrates, we show that number representations preserve a stable relational structure across tasks. Task-specific representations are embedded in distinct subspaces, with low-level features like magnitude and parity encoded along separable linear directions. Crucially, we find that these subspaces are largely transformable into one another via linear mappings, indicating 
    
[^221]: LiteToken：从 BPE 分词器中移除中间合并残留词元

    LiteToken: Removing Intermediate Merge Residues From BPE Tokenizers

    [https://arxiv.org/abs/2602.04706](https://arxiv.org/abs/2602.04706)

    提出 LiteToken 方法，通过移除 BPE 词表中的“中间合并残留”低频词元来精简词表，且预训练模型无需额外微调即可兼容，同时降低对对抗性输入的脆弱性。

    

    分词是语言模型表示和处理文本的基础，然而与模型架构和训练相比，广泛使用的 BPE 分词器的行为所受到的研究却少得多。本文研究了 BPE 词表中的“中间合并残留”词元：这些词元在合并学习阶段出现频繁，因而被保留在最终词表中，但在实际使用分词器对语料库进行分词时，它们大多会被进一步合并，很少被直接输出。这类低频词元不仅浪费了词表容量，还会增加模型对对抗性或非典型输入的脆弱性。我们对常用分词器中的这一现象进行了系统的实证刻画，并提出了 LiteToken——一种用于移除残留词元的简单方法。由于受影响的词元很少被使用，预训练模型通常无需额外微调即可兼容修改后的分词器。实验表明，LiteToken 减少了词元……（摘要在此处截断）

    arXiv:2602.04706v2 Announce Type: replace  Abstract: Tokenization is fundamental to how language models represent and process text, yet the behavior of widely used BPE tokenizers has received far less study than model architectures and training. In this paper, we investigate intermediate merge residues in BPE vocabularies: tokens that are frequent during merge learning so that retained in the final vocabulary, but are mostly further merged and rarely emitted when tokenizing the corpus during tokenizer usage. Such low-frequency tokens not only waste vocabulary capacity but also increase vulnerability to adversarial or atypical inputs. We present a systematic empirical characterization of this phenomenon across commonly used tokenizers and introduce LiteToken, a simple method for removing residue tokens. Because the affected tokens are rarely used, pretrained models can often accommodate the modified tokenizer without additional fine-tuning. Experiments show that LiteToken reduces token 
    
[^222]: 大型语言模型中信念引导的能动性与元认知监测的迹象

    Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models

    [https://arxiv.org/abs/2602.02467](https://arxiv.org/abs/2602.02467)

    本研究通过评估意识指标HOT-3并引入量化信念主导性的度量方法，发现大语言模型中外部输入会系统性地调节信念形成，且信念形成因果性地驱动模型的行动选择，为LLM中存在信念引导的能动性与元认知监测提供了证据。

    

    大型语言模型（LLM）的快速发展引发了一个问题：这些模型是否拥有某种形式的意识。为了应对这一挑战，Butlin等人（2023）基于神经科学理论提出了一份人工系统意识指标清单。在这项工作中，我们评估了该清单中的一个关键指标，称为HOT-3，它检验的是由通用的信念形成和行动选择系统所引导的能动性，该系统基于元认知监测来更新信念。我们将信念视为模型潜在空间中响应给定输入而产生的表征，并引入了一个度量来量化它们在生成过程中的主导程度。通过分析不同模型和任务之间相互竞争的信念的动态变化，我们发现了三个关键结果：（1）外部输入会系统性地调节内部信念的形成；（2）信念形成因果性地驱动模型的行动选择；（3）模型通常能够rep……（原文在此处截断）

    arXiv:2602.02467v2 Announce Type: replace  Abstract: Rapid advancements in large language models (LLMs) have sparked the question whether these models possess some form of consciousness. To tackle this challenge, Butlin et al. (2023) introduced a list of indicators for consciousness in artificial systems based on neuroscientific theories. In this work, we evaluate a key indicator from this list, called HOT-3, which tests for agency guided by a general belief formation and action selection system that updates beliefs based on meta-cognitive monitoring. We view beliefs as representations in the model's latent space that emerge in response to a given input, and introduce a metric to quantify their dominance during generation. Analyzing the dynamics between competing beliefs across models and tasks reveals three key findings: (1) external inputs systematically modulate internal belief formation, (2) belief formation causally drives the model's action selection, and (3) models often can rep
    
[^223]: GeoRC：地理定位推理链基准测试

    GeoRC: A Benchmark for Geolocation Reasoning Chains

    [https://arxiv.org/abs/2601.21278](https://arxiv.org/abs/2601.21278)

    本文提出首个由GeoGuessr冠军级专家构建的地理定位推理链基准GeoRC（涵盖500个场景的800条专家推理链），并发现Qwen 3作为LLM评委与人类专家评判的相关性最好。

    

    视觉语言模型（VLM）擅长识别照片的全局地理位置——其地理定位预测准确率可与最优秀的人类专家相媲美。但许多VLM在解释是哪些图像证据支撑了其预测时表现却出奇地差，即使它们的位置预测是正确的。在本文中，我们提出了GeoRC，这是首个直接源自冠军级GeoGuessr专家（包括现任世界冠军）的地理定位推理链基准测试。该基准包含来自GeoGuessr地图500个查询场景的800条真实（ground truth）推理链，专家推理链涵盖数百种不同的判别性属性，例如土壤特性、建筑风格和车牌形状。我们评估了LLM-as-a-judge和VLM-as-a-judge策略，用于根据专家推理链对VLM生成的推理链进行评分，结果发现Qwen 3 LLM-as-a-judge与人类专家（评判）的相关性最高。

    arXiv:2601.21278v3 Announce Type: replace-cross  Abstract: Vision Language Models (VLMs) are good at recognizing the global location of a photograph -- their geolocation prediction accuracy rivals the best human experts. But many VLMs are startlingly bad at explaining which image evidence led to their prediction, even when their location prediction is correct. In this paper, we introduce GeoRC, the first benchmark for geolocation reasoning chains sourced directly from Champion-tier GeoGuessr experts, including the reigning world champion. This benchmark consists of 800 ground truth reasoning chains across 500 query scenes from GeoGuessr maps, with expert chains addressing hundreds of different discriminative attributes, such as soil properties, architecture, and license plate shapes. We evaluate LLM-as-a-judge and VLM-as-a-judge strategies for scoring VLM-generated reasoning chains against our expert reasoning chains and find that Qwen 3 LLM-as-a-judge correlates best with human-expert
    
[^224]: 基于去噪熵引导的扩散语言模型

    Guiding Diffusion Language Models with Denoising Entropy

    [https://arxiv.org/abs/2512.21336](https://arxiv.org/abs/2512.21336)

    提出可计算的“去噪熵”指标来量化扩散语言模型生成路径上的累积预测不确定性，并据此设计事后选择与实时引导两种解码算法，显著提升推理、规划和代码任务的生成质量。

    

    扩散语言模型（DLMs）提供了灵活的非自回归生成方式，但这种自由度也带来了一个挑战：最终输出质量对解码顺序高度敏感。我们首次对这一问题进行了形式化，将输出质量的可变性归因于生成路径上累积的预测不确定性。为了量化这种不确定性，我们引入了去噪熵，这是一种可计算的度量指标，可作为评估生成过程的内部信号。利用该指标，我们提出了两种旨在优化解码路径的算法：一种事后选择方法和一种实时引导策略。实验表明，我们的熵引导方法显著提升了生成质量，在具有挑战性的推理、规划和代码基准测试中持续提高准确率。我们的工作将去噪熵确立为理解和控制生成过程的一种有原则的工具。

    arXiv:2512.21336v2 Announce Type: replace-cross  Abstract: Diffusion Language Models (DLMs) offer flexible, non-autoregressive generation, but this freedom introduces a challenge: final output quality is highly sensitive to the decoding order. We are the first to formalize this issue, attributing the variability in output quality to the cumulative predictive uncertainty along a generative path. To quantify this uncertainty, we introduce Denoising Entropy, a computable metric that serves as an internal signal for evaluating generative process. Leveraging this metric, we propose two algorithms designed to optimize the decoding path: a post-hoc selection method and a real-time guidance strategy. Experiments demonstrate that our entropy-guided methods significantly improve generation quality, consistently boosting accuracy on challenging reasoning, planning, and code benchmarks. Our work establishes Denoising Entropy as a principled tool for understanding and controlling generation, effect
    
[^225]: 当推理遇上其定律

    When Reasoning Meets Its Laws

    [https://arxiv.org/abs/2512.17901](https://arxiv.org/abs/2512.17901)

    本文提出“推理定律”统一框架，通过计算定律与准确率定律形式化大型推理模型的理想推理行为，并引入LoRe-Bench基准，利用单调性与组合性两性质对推理行为进行系统评估。

    

    尽管大型推理模型性能卓越，但其推理行为常常违反直觉，例如在简单问题上过度推理，或在复杂问题上推理不足，从而导致推理能力未达最优。为了从理论上形式化理想的推理行为，本文提出了“推理定律”框架，用于刻画大型推理模型内在的推理模式。我们首先提出计算定律，其假设推理计算量应随问题复杂度线性增长。在计算定律之外，我们进一步引入补充性的准确率定律来扩展该框架，该定律假设准确率随复杂度增加呈指数衰减。由于问题复杂度在实践中难以量化，我们通过定律的两个性质——单调性和组合性——来检验这些假设。据此，我们提出了LoRe-Bench，一个系统性测量这两个性质的基准。

    arXiv:2512.17901v2 Announce Type: replace  Abstract: Despite the superior performance of Large Reasoning Models (LRMs), their reasoning behaviors are often counterintuitive, e.g., excessive reasoning on simple questions or insufficient reasoning on complex ones, leading to suboptimal reasoning capabilities. To theoretically formalize the desired reasoning behaviors, this paper presents the Laws of Reasoning (LoRe), a unified framework that characterizes intrinsic reasoning patterns in LRMs. We first propose compute law with the hypothesis that the reasoning compute should scale linearly with question complexity. Beyond compute, we extend LoRe with a supplementary accuracy law, positing exponential decay of accuracy with increasing complexity. Since the question complexity is difficult to quantify in practice, we examine these hypotheses by two properties of the laws, monotonicity and compositionality. We therefore introduce LoRe-Bench, a benchmark that systematically measures these two
    
[^226]: 大语言模型通过自适应探索产生新型社会偏见

    Large Language Models Develop Novel Social Biases Through Adaptive Exploration

    [https://arxiv.org/abs/2511.06148](https://arxiv.org/abs/2511.06148)

    论文揭示大语言模型即使在没有真实群体差异的情况下，也会因探索不足而自发形成针对人工群体的新型社会偏见，导致不公平的任务分配，且模型越大越新问题越严重。

    

    随着大语言模型（LLMs）被应用到赋予其实际决策能力的框架中，确保模型不带偏见变得日益重要。本文认为，主流的仅仅移除模型已有偏见的方法是不够的。借助心理学文献中的一种实验范式，我们证明了大语言模型即使在人工设定的人口群体之间不存在任何内在差异的情况下，也会自发地对这些群体形成新型社会偏见。这些偏见导致了高度分层化的任务分配，其公平性低于人类参与者做出的分配，且在更新、更大的模型中这一现象更为严重。在人类中，这类涌现偏见已被证明源于探索-利用权衡：决策者探索不足，使得早期观察强烈影响了对整个人口群体的印象。为缓解这一效应，我们探索了一种……（摘要在此处截断）

    arXiv:2511.06148v5 Announce Type: replace-cross  Abstract: As large language models (LLMs) are adopted into frameworks that grant them the capacity to make real decisions, it is increasingly important to ensure that they are unbiased. In this paper, we argue that the predominant approach of simply removing existing biases from models is not enough. Using a paradigm from the psychology literature, we demonstrate that LLMs can spontaneously develop novel social biases about artificial demographic groups even when no inherent differences exist. These biases result in highly stratified task allocations, which are less fair than assignments by human participants and are exacerbated in newer and larger models. In humans, emergent biases like these have been shown to result from exploration-exploitation trade-offs, where the decision-maker explores too little, allowing early observations to strongly influence impressions about entire demographic groups. To alleviate this effect, we explore a 
    
[^227]: 大型语言模型对交流背后的动机敏感吗？

    Are Large Language Models Sensitive to the Motives Behind Communication?

    [https://arxiv.org/abs/2510.19687](https://arxiv.org/abs/2510.19687)

    本文首次系统研究了大型语言模型是否具备“动机警觉”能力，通过认知科学受控实验验证了LLM的行为符合从动机性证言中学习的理性模型，表明其能识别交流背后的动机并据此调整对信息的信任程度。

    

    人类交流是有动机的：人们说话、写作和创作内容时都怀有特定的交流意图。因此，大型语言模型（LLM）和AI智能体所处理的信息本质上都被人类的意图和动机所塑造。人类擅长应对这类微妙的信息：我们通常会识别善意或利己的动机，以决定信任哪些陈述。要让大型语言模型在现实世界中有效运作，它们也必须通过考虑信息来源的动机来批判性地评估内容——例如，权衡销售话术中陈述的可信度。在本文中，我们对大型语言模型是否具备这种“动机警觉”能力进行了全面研究。我们首先采用认知科学中的受控实验来验证大型语言模型的行为是否符合从动机性证言中学习的理性模型，并发现它们能够成功地对有动机的信息进行折扣处理……

    arXiv:2510.19687v3 Announce Type: replace-cross  Abstract: Human communication is motivated: people speak, write, and create content with a particular communicative intent in mind. As a result, information that large language models (LLMs) and AI agents process is inherently framed by humans' intentions and incentives. People are adept at navigating such nuanced information: we routinely identify benevolent or self-serving motives in order to decide what statements to trust. For LLMs to be effective in the real world, they too must critically evaluate content by factoring in the motivations of the source -- for instance, weighing the credibility of claims made in a sales pitch. In this paper, we undertake a comprehensive study of whether LLMs have this capacity for motivational vigilance. We first employ controlled experiments from cognitive science to verify that LLMs' behavior is consistent with rational models of learning from motivated testimony, and find they successfully discount
    
[^228]: LiteStage：面向多阶段推理的延迟感知层跳过方法

    LiteStage: Latency-aware Layer Skipping for Multi-stage Reasoning

    [https://arxiv.org/abs/2510.14211](https://arxiv.org/abs/2510.14211)

    LiteStage通过阶段级离线搜索分配最优层预算，并结合基于置信度的生成提前退出机制抑制冗余解码，在多阶段推理中实现了效率与准确性的更好平衡，在多个基准上超越了现有免训练层跳过方法。

    

    多阶段推理通过将复杂问题分解为顺序执行的子阶段，已成为提升小语言模型推理能力的有效策略。然而，这以增加延迟为代价。我们观察到，现有的自适应加速技术（如层跳过）由于两个关键挑战而难以在这种设置下平衡效率与准确性：（1）各阶段跳过敏感性的差异，以及（2）额外的输出token生成。为了解决这些问题，我们提出了LiteStage，一个面向多阶段推理的延迟感知层跳过框架。LiteStage 结合了为各阶段分配最优层预算的阶段级离线搜索，以及基于置信度的在线生成提前退出机制来抑制冗余解码。在三个基准测试（如 OBQA、CSQA 和 StrategyQA）上的实验表明，LiteStage 优于以往无需训练的层跳过方法。

    arXiv:2510.14211v3 Announce Type: replace-cross  Abstract: Multi-stage reasoning has emerged as an effective strategy for improving the reasoning capability of small language models by decomposing complex problems into sequential sub-stages. However, this comes at the cost of increased latency. We observe that existing adaptive acceleration techniques, such as layer skipping, struggle to balance efficiency and accuracy in this setting due to two key challenges: (1) stage-wise variation in skip sensitivity, and (2) extra generation of output tokens. To address these, we propose LiteStage, a latency-aware layer skipping framework for multi-stage reasoning. LiteStage combines a stage-wise offline search that allocates optimal layer budgets with an online confidence-based generation early exit to suppress redundant decoding. Experiments on three benchmarks, e.g., OBQA, CSQA, and StrategyQA, show LiteStage outperforms prior training-free layer skipping methods.
    
[^229]: ADMIT：针对基于RAG的事实核查系统的少样本知识投毒攻击

    ADMIT: Few-Shot Knowledge Poisoning Attacks on RAG-Based Fact-Checking

    [https://arxiv.org/abs/2510.13842](https://arxiv.org/abs/2510.13842)

    该论文提出了一种名为ADMIT的黑盒少样本知识投毒攻击方法，仅需向RAG知识库注入少量误导性文本段落，就能在存在可信证据的情况下误导事实核查系统做出并论证错误的判定。

    

    知识投毒通过向检索增强生成（RAG）系统的知识库中注入误导性内容来操纵其输出。以往的研究通常假设被投毒的文本段落会填满整个检索上下文。然而，在现实世界的事实核查中，可信证据同样会被检索到，且以错误信息为主的知识来源会被视为不可靠。因此，我们提出了ADMIT（ADversarial Multi-Injection Technique，对抗性多重注入技术），这是一种针对基于RAG的事实核查的黑盒攻击，它仅向知识库中注入少量文本段落，我们将这种设置称为少样本知识投毒。我们发现，ADMIT生成的错误信息能够误导事实核查系统做出并论证错误的判定，即使在存在可信证据的情况下也是如此。此外，这种错误信息在风格上也与攻击者所能观察到的证据相似。在四个事实核查基准上进行的大量实验表明，ADMIT是有效的。

    arXiv:2510.13842v3 Announce Type: replace-cross  Abstract: Knowledge poisoning injects misleading content into the knowledge base of a Retrieval-Augmented Generation (RAG) system to manipulate its outputs. Prior work often assumes that poisoned passages fill the entire retrieved context. In real-world fact-checking, however, credible evidence is also retrieved, and knowledge sources dominated by misinformation would be considered unreliable. Therefore, we propose ADMIT (ADversarial Multi-Injection Technique), a black-box attack on RAG-based fact-checking that injects only a few passages into the knowledge base, a setting we call few-shot knowledge poisoning. We find that ADMIT-generated misinformation can mislead fact-checkers into producing and justifying incorrect verdicts, even in the presence of credible evidence. Such misinformation is also stylistically similar to the evidence observed by the attacker. Extensive experiments on four fact-checking benchmarks show that ADMIT is effe
    
[^230]: 多模态计算机使用智能体中扩展连续记忆的设计空间

    Design Space for Scaling Continuous Memory in Multimodal Computer-Use Agents

    [https://arxiv.org/abs/2510.09038](https://arxiv.org/abs/2510.09038)

    本文提出利用VLM自身作为编码器将智能体轨迹编码为固定长度连续嵌入的连续记忆方法，并系统研究了其在上下文样本数、记忆库大小、骨干模型大小和嵌入数量四个维度上的设计空间与扩展规律。

    

    为了更好地泛化到陌生的场景和任务，为计算机使用智能体配备外部记忆已成为一个重要课题。现有方法将过去的轨迹转换为冗长的文本序列来构建记忆库，这会增加记忆增强所需的上下文长度，并且可能遗漏关键的视觉线索（例如界面组件的大小和位置）。为了在保留视觉信息的同时降低成本，我们利用连续记忆，将每条轨迹编码为固定长度的连续嵌入，并以VLM自身作为编码器。我们系统地研究了连续记忆在四个维度上的设计空间：上下文样本数量、记忆库大小、骨干模型大小以及连续嵌入的数量。在所评估的范围内，我们观察到随着上下文样本数量、记忆库大小和骨干模型大小的增加，呈现出积极的经验性扩展趋势。

    arXiv:2510.09038v2 Announce Type: replace  Abstract: To better generalize across unfamiliar scenarios and tasks, equipping Computer-Use Agents with external memory has emerged as an important topic. Existing methods convert past trajectories into lengthy text sequences to compose the memory bank, which increases the context length required for memory augmentation and can omit key visual cues (e.g. widget size and position). To reduce the cost while preserving visual information, we leverage the continuous memory that encodes each trajectory into fixed-length continuous embeddings using the VLM itself as an encoder. We systematically study the design space of continuous memory along four dimensions: the number of in-context samples, memory bank size, backbone model size, and the number of continuous embeddings. Within the evaluated ranges, we observe positive empirical scaling trends as we increase the number of in-context samples, the memory bank size, and the backbone model size. To t
    
[^231]: 大型语言模型中的主动困惑表达：利用世界模型实现更好的社会推理

    Active Confusion Expression in Large Language Models: Leveraging World Models toward Better Social Reasoning

    [https://arxiv.org/abs/2510.07974](https://arxiv.org/abs/2510.07974)

    针对大型语言模型在社会推理中因混淆客观现实与主观信念而产生认知混乱的问题，本文提出一种自适应世界模型增强推理机制，通过构建动态文本世界模型跟踪实体状态与时间序列，监控并干预推理中的困惑迹象，从而提升社会推理能力。

    

    尽管大型语言模型（LLM）在数学和代码推理方面表现出色，但我们观察到它们在社会推理任务上表现不佳，表现出认知混乱、逻辑不一致，以及混淆客观世界状态与主观信念状态的问题。通过对DeepSeek-R1推理轨迹的详细分析，我们发现LLM在处理涉及多个参与者和多条时间线的场景时，经常遭遇推理僵局，倾向于输出诸如"tricky"（棘手）和"confused"（困惑）等相互矛盾的词语，从而导致错误推理或陷入无限循环。核心问题在于它们无法将客观现实与主体的主观信念区分开来。为解决这一问题，我们提出了一种自适应的世界模型增强推理机制，该机制构建了一个动态的文本世界模型来跟踪实体状态与时间序列。它会动态监控推理轨迹中的困惑指标，并及时进行干预。

    arXiv:2510.07974v3 Announce Type: replace-cross  Abstract: While large language models (LLMs) excel in mathematical and code reasoning, we observe they struggle with social reasoning tasks, exhibiting cognitive confusion, logical inconsistencies, and conflation between objective world states and subjective belief states. Through deteiled analysis of DeepSeek-R1's reasoning trajectories, we find that LLMs frequently encounter reasoning impasses and tend to output contradictory terms like "tricky" and "confused" when processing scenarios with multiple participants and timelines, leading to erroneous reasoning or infinite loops. The core issue is their inability to disentangle objective reality from agents' subjective beliefs. To address this, we propose an adaptive world model-enhanced reasoning mechanism that constructs a dynamic textual world model to track entity states and temporal sequences. It dynamically monitors reasoning trajectories for confusion indicators and promptly interve
    
[^232]: MatheMagic：生成对记忆化（数据污染）鲁棒的动态数学基准

    MatheMagic: Generating Dynamic Mathematics Benchmarks Robust to Memorization

    [https://arxiv.org/abs/2510.05962](https://arxiv.org/abs/2510.05962)

    该论文提出 MatheMagic，一种通过改变数字和运算符含义动态生成算术测试题、且答案可自动验证的基准，能够有效检测模型对测试数据的记忆化（过拟合）并评估其归纳与演绎推理能力。

    

    对数学能力进行无污染评估之所以困难，主要有两个原因：一是测试集一旦公开，模型就可能将其记忆下来；二是数学基准由于符号和规则多样性有限，加上封闭式答案，容易导致过拟合。我们提出将这些缺陷转化为有用的特征，据此构建一个动态的、反事实的基准——既能揭示过拟合现象，又能衡量模型在算术上的推理能力。我们通过 MatheMagic 展示了这一方法，它生成的算术测试实例改变了数字和运算符的含义，但答案可自动验证。测试实例在测试时通过随机种子动态构建，用于评估模型的归纳或演绎能力，具备稳定性、可扩展性、可比性以及对过拟合的鲁棒性。我们的实验发现，模型解决演绎任务比归纳任务更容易，但它们会回退到（原文此处截断）……

    arXiv:2510.05962v2 Announce Type: replace  Abstract: Conducting contamination-free evaluation of mathematical capabilities can be difficult for two reasons: models may memorize a test set once it is made public, and mathematical benchmarks are prone to overfitting due to having limited diversity of symbols and rules, coupled with closed-ended answers. We propose to leverage these shortcomings as useful features to construct a dynamic, counterfactual benchmark--to both reveal overfitting and measure reasoning over arithmetic. We demonstrate this via MatheMagic, which generates arithmetic test instances with the interpretations of numbers and operators altered, yet has automatically verifiable answers. Instances are randomly seeded and constructed at test time to evaluate a model's induction or deduction ability, offering stability, extensibility, comparability, and robustness to overfitting. Our experiments find that models solve deduction more easily than induction, but they revert to 
    
[^233]: 基于范畴量子力学的量子概念音乐：量子纠缠的音乐化身

    Quantum concept music from categorical quantum mechanics: musical incarnation of entanglement

    [https://arxiv.org/abs/2510.05391](https://arxiv.org/abs/2510.05391)

    本文提出了一种基于范畴量子力学与ZX演算的量子概念音乐（QCM）新形式，可将纠缠等量子现象以严谨而直观的方式直接转化为音乐作品，并设计了让音乐家模拟贝尔对测量互动的演奏乐谱。

    

    我们开创了一种面向量子音乐的全新语言与理论的发展，我们将其称为量子概念音乐。这一新的音乐形式基于范畴量子力学（CQM），更具体地说，是基于其图表化的化身——量子图像主义（QPict），而后者高度依赖ZX演算。事实上，QCM自然地继承自CQM/QPict。其核心在于对音乐创作、演奏与自动化等关键概念内部及彼此之间存在的各种关系进行显式的记号化表示。QCM还使人们能够以直观明了、严谨且机械化的方式，将量子现象直接转化为音乐作品。遵循这一模式，我们提出了一份乐谱，让音乐家们以类似测量下贝尔对的方式进行互动，并概述了其现场演奏的示例方案。尽管大多数西方古典音乐记谱法严重依赖于线性表示……

    arXiv:2510.05391v2 Announce Type: replace-cross  Abstract: We initiate the development of a new language and theory for quantum music, to which we refer as Quantum Concept Music (QCM). This new music formalism is based on Categorical Quantum Mechanics (CQM), and more specifically, its diagrammatic incarnation Quantum Picturalism (QPict), which is heavily based on ZX-calculus. In fact, it is naturally inherited from CQM/QPict. At its heart is the explicit notational representation of relations that exist within and between the key concepts of music composition, performance, and automation. QCM also enables one to directly translate quantum phenomena into music compositions in a both intuitively obvious, rigorous and mechanical manner.   Following this pattern, we propose a score for musicians interacting like a Bell-pair under measurement, and outline examples of how it could be live performed. While most of the Western classical music notation has heavily relied on linear representatio
    
[^234]: 面向泰卢固语文化保护的计算社会语言学：Chandassu格律模式识别的新型算法

    Computational Social Linguistics for Telugu Cultural Preservation: Novel Algorithms for Chandassu Metrical Pattern Recognition

    [https://arxiv.org/abs/2510.01233](https://arxiv.org/abs/2510.01233)

    该研究开发了首个泰卢固语格律诗歌Chandassu的数字分析框架，通过构建4,651首标注诗歌的协作数据集以及韵律感知分词、音节分类和模式识别三大工具，实现了91.73%准确率的自动格律识别，为濒危的泰卢固语诗歌文化传统保护提供了计算社会科学解决方案。

    

    本研究提出了一种计算社会科学方法，用于保护泰卢固语Chandassu——这一格律诗歌传统承载了数个世纪的集体文化智慧。我们开发了首个用于分析泰卢固语韵律模式的综合性数字框架，将传统社区知识与现代计算方法相融合。我们的社会计算方法包括协作构建包含4,651首标注诗歌的数据集、验证的语言模式以及基于文化认知的算法设计。该框架包含用于韵律感知分词的AksharamTokenizer、用于分类轻重音节的LaghuvuGuruvu Generator，以及用于自动模式识别的PadyaBhedam Checker。我们的算法在所提出的Chandassu Score指标上达到91.73%的准确率，评估指标反映了传统文学标准。这项工作展示了计算社会科学如何能够保护濒危的文化遗产。

    arXiv:2510.01233v3 Announce Type: replace  Abstract: This research presents a computational social science approach to preserving Telugu Chandassu, the metrical poetry tradition representing centuries of collective cultural intelligence. We develop the first comprehensive digital framework for analyzing Telugu prosodic patterns, bridging traditional community knowledge with modern computational methods. Our social computing approach involves collaborative dataset creation of 4,651 annotated padyams, validated linguistic patterns, and culturally informed algorithmic design. The framework includes AksharamTokenizer for prosody-aware tokenization, LaghuvuGuruvu Generator for classifying light and heavy syllables, and PadyaBhedam Checker for automated pattern recognition. Our algorithm achieves 91.73\% accuracy on the proposed Chandassu Score, with evaluation metrics reflecting traditional literary standards. This work demonstrates how computational social science can preserve endangered c
    
[^235]: 超越黄金标准：基于认知集成的大语言模型法官用于形式化数学推理

    Beyond Gold Standards: Epistemic Ensemble of LLM Judges for Formal Mathematical Reasoning

    [https://arxiv.org/abs/2506.10903](https://arxiv.org/abs/2506.10903)

    本文提出了一种基于认知和形式化基础的LLM法官集成方法，通过细粒度、多层次的评估标准，系统地自动评估形式化数学推理中的语句自动形式化任务，弥补了现有评估方法的粗粒度缺陷。

    

    arXiv:2506.10903v2 公告类型：替换 摘要：语句自动形式化在形式化数学推理中起着关键作用，它能够将自然语言语句自动翻译为形式语言。尽管近期利用大语言模型（LLM）的进展显示出自动形式化的强大能力，但自动评估自动形式化的方法仍未得到充分探索。将LLM作为法官提供了一种自动化此类评估的有前景方法，然而，现有方法通常采用粗粒度且通用的评估标准，这限制了其在高级形式化数学推理中的有效性，因为该领域的质量依赖于细微、多粒度的维度。在本工作中，我们向解决这一差距迈出一步，引入了一种系统化的自动方法来评估自动形式化任务。所提方法基于一个认知和形式上扎实的LLM法官集成（EFG），其定义在涵盖逻辑的评估标准上。

    arXiv:2506.10903v2 Announce Type: replace  Abstract: Statement autoformalization plays a crucial role in formal mathematical reasoning by enabling the automatic translation of natural language statements into formal languages. While recent advances using large language models (LLMs) have shown promising capability of autoformalization, methods for automatically evaluating autoformalization remain underexplored. LLM-as-a-judge presents a promising approach for automating such evaluation, however, existing methods typically employ coarse-grained and generic evaluation criteria, which limit their effectiveness for advanced formal mathematical reasoning, where quality hinges on nuanced, multi-granular dimensions. In this work, we take a step toward addressing this gap by introducing a systematic, automatic method to evaluate autoformalization tasks. The proposed method is based on an epistemically and formally grounded ensemble (EFG) of LLM judges, defined on criteria encompassing logical 
    
[^236]: 意图因子化生成：释放语言模型中的多样性

    Intent Factored Generation: Unleashing the Diversity in Your Language Model

    [https://arxiv.org/abs/2506.09659](https://arxiv.org/abs/2506.09659)

    该论文提出意图因子化生成（IFG）方法，将采样分解为“先采样语义密集的意图、再基于意图生成回复”两个阶段，从而在意图阶段用高温度获得概念多样性、在生成阶段用低温度保证连贯性，解决大语言模型输出重复、多样性不足的问题。

    

    arXiv:2506.09659v2 公告类型：替换 摘要：对于固定的提示词，从大语言模型（LLM）中获得有意义且多样的高质量样本仍然是一个悬而未决的挑战。当前的方法通常只在词元（token）级别进行操作，实际上只是对同一个回复进行改写。这是有问题的，因为它会导致模型在推理问题上探索不足，并使对话代理缺乏吸引力且内容重复。为了解决这一问题，我们提出了意图因子化生成（Intent Factored Generation，IFG），将采样过程分解为两个阶段。首先，我们采样一个语义密集的意图来锚定样本，例如摘要或关键词。其次，我们基于原始提示词和第一阶段得到的意图来条件生成最终回复。这种因子化使我们能够在意图采样步骤中使用较高的温度以促进概念层面的多样性，同时在最终生成阶段使用较低的温度以确保输出的连贯性。我们发现，通过提示模型显式地……

    arXiv:2506.09659v2 Announce Type: replace  Abstract: Obtaining meaningfully diverse high-quality samples from Large Language Models (LLMs) for a fixed prompt remains an open challenge. Current methods often only operate at the token-level, paraphrasing the same response. This is problematic because it leads to poor exploration on reasoning problems and to unengaging, repetitive conversational agents. To address this, we propose **I**ntent **F**actored **G**eneration (**IFG**), factorising the sampling process into two stages. First, we sample a *semantically dense* intent that anchors the sample, e.g., a summary or keywords. Second, we sample the final response conditioning on both the original prompt and the intent from the first stage. This *factorisation* allows the use of a higher temperature during the intent step to promote conceptual diversity, and a lower temperature during the final generation to ensure the outputs are coherent. We find that prompting the model to explicitly s
    
[^237]: AlphaOne：推理模型在测试时的慢思考与快思考

    AlphaOne: Reasoning Models Thinking Slow and Fast at Test Time

    [https://arxiv.org/abs/2505.24863](https://arxiv.org/abs/2505.24863)

    提出了 AlphaOne（α1）通用测试时框架，通过引入 α 时刻并以伯努利随机过程动态调度慢思考转换、再用思考结束 token 确定性切换至快推理，统一并推广了现有单调缩放方法，在数学、编程和科学基准上显著提升大型推理模型的推理能力。

    

    本文提出了 AlphaOne（α1），一个用于在测试时调节大型推理模型（LRM）推理进度的通用框架。α1 首先引入了“α 时刻”（α moment），通过一个通用参数 α 来表示缩放后的思考阶段。在这个缩放后的 α 时刻之前的阶段中，α1 通过将推理过渡 token 的插入建模为伯努利随机过程，动态调度慢思考的转换。在 α 时刻之后，α1 使用思考结束 token 确定性地终止慢思考，从而促进快速推理和高效的答案生成。这种方法统一并推广了现有的单调缩放方法，实现了灵活且密集的由慢到快的推理调节。在数学、编程和科学领域的多个具有挑战性的基准测试上的广泛实证研究表明，α1 具有卓越的推理能力。

    arXiv:2505.24863v2 Announce Type: replace  Abstract: This paper presents AlphaOne ($\alpha$1), a universal framework for modulating reasoning progress in large reasoning models (LRMs) at test time. $\alpha$1 first introduces $\alpha$ moment, which represents the scaled thinking phase with a universal parameter $\alpha$. Within this scaled pre-$\alpha$ moment phase, it dynamically schedules slow thinking transitions by modeling the insertion of reasoning transition tokens as a Bernoulli stochastic process. After the $\alpha$ moment, $\alpha$1 deterministically terminates slow thinking with the end-of-thinking token, thereby fostering fast reasoning and efficient answer generation. This approach unifies and generalizes existing monotonic scaling methods by enabling flexible and dense slow-to-fast reasoning modulation. Extensive empirical studies on various challenging benchmarks across mathematical, coding, and scientific domains demonstrate $\alpha$1's superior reasoning capability and 
    
[^238]: 将提示词分解为可复用的脚手架与任务特定残差

    Decomposing Prompts into Reusable Scaffolds and Task-Specific Residuals

    [https://arxiv.org/abs/2502.14211](https://arxiv.org/abs/2502.14211)

    该论文提出DiSR两阶段框架，将提示词分解为可复用的教学脚手架与任务特定残差，实现了跨相关任务的提示词复用与高效适配。

    

    自动提示词优化通常将每个提示词视为一个整体的文本字符串，需要从头开始进行任务特定的搜索，并限制了在相关任务之间的复用。我们研究了一种更结构化的视角：将提示词分解为两个组件——一个可复用的“教学脚手架”，用于捕捉共享的领域级指令；以及一个简洁的“任务特定残差”，用于引入任务级的细化调整。基于这一视角，我们提出了DiSR（Discovering instructional Scaffolds and Residuals，发现教学脚手架与残差），这是一个两阶段框架，其动机源于这样一种直觉：相关任务可能共享一个紧凑的教学核心，而仅在一小部分任务特定信息上有所不同。DiSR首先从同一领域内的源任务中发现一个脚手架，然后通过学习残差将其适配到目标任务。在多个基准测试中，DiSR提供了比人工指令和整体式提示词优化更强的起点，并取得了……

    arXiv:2502.14211v2 Announce Type: replace  Abstract: Automatic prompt optimization typically treats each prompt as a monolithic text string, requiring task-specific search from scratch and limiting reuse across related tasks. We study a more structured view in which a prompt is decomposed into two components: a reusable Instructional Scaffold that captures shared domain-level instructions, and a concise Task-specific Residual that introduces task-level refinements. Based on this view, we propose DiSR (Discovering instructional Scaffolds and Residuals), a two-stage framework motivated by the intuition that related tasks may share a compact instructional core while differing in a small amount of task-specific information. DiSR first discovers a scaffold from source tasks within a coherent domain and then adapts it to a target task by learning a residual. Across multiple benchmarks, DiSR provides a stronger starting point than manual instructions and monolithic prompt optimization, yieldi
    
[^239]: 同质性偏差仅在西班牙裔美国人和女性方面于七个语言模型中表现一致

    Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women

    [https://arxiv.org/abs/2501.02211](https://arxiv.org/abs/2501.02211)

    本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。

    

    此前有报告称，语言模型在描写少数族裔和女性时，比描写美国白人和男性时缺乏多样性，这种模式被称为同质性偏差。但大多数报告只测试了单一模型。本研究测试了七个开放的聊天模型，使用明确提及群体名称的请求，并对每个模型在大约730种分析选择组合下进行了检验。在标准设置下，关于西班牙裔美国人和女性的文本在所有七个模型中都更加同质化，即使隐藏名字后仍然如此，尽管性别效应较小。对于非裔和亚裔美国人，偏差的方向则因模型而异。对于非裔美国人而言，这些差异主要来自模型文本中的名字；在隐藏名字后，模型对非裔美国人的估计不再表现出可检测的差异。此外，聊天模型还会用一种共享的身份词汇来描述少数族裔群体，而标准测量方法无法捕捉到这一点。只有关于西班牙裔和性别的模式可以预期在其他情况下依然成立。

    arXiv:2501.02211v4 Announce Type: replace-cross  Abstract: Language models have been reported to write about racial minorities and women with less variety than about White Americans and men, a pattern called homogeneity bias. Most reports tested one model. We tested seven open chat models, with requests that name the group, under about 730 combinations of analysis choices per model. At standard settings, text about Hispanic Americans and about women was more uniform in all seven models, even with first names hidden, although the gender effect was small. For African and Asian Americans, the direction depended on the model. For African Americans, these differences came mainly from the first names in the models' texts. With names hidden, the models' estimates for African Americans no longer differed detectably. Chat models also described minority subjects with a shared identity vocabulary that the standard measure misses. Only the Hispanic and gender patterns can be expected to hold in ot
    

