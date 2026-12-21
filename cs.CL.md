# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions](https://arxiv.org/abs/2612.31328) | SOLO通过将离线轨迹转化为自监督任务（让策略识别被替换的动作或观测），无需构建或模拟RL环境即可实现同策略强化学习，其性能超越行为克隆与世界建模基线，并能泛化到更难的任务和迁移到新任务。 |
| [^2] | [Not All Texts Are Equally Hard: Propagating Text-Specific Classification Error with a Frontier-Model Silver Standard](https://arxiv.org/abs/2612.31293) | 该论文提出一种四步方法，利用两个前沿模型构建的银标准来建模并传播因文本难度而异的分类误差，使下游分析能够量化不确定性，其效果可媲美甚至优于基于少量专家编码数据的训练方式。 |
| [^3] | [Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models](https://arxiv.org/abs/2612.31287) | 该论文提出了一种名为“残障条件化人口统计漂移”的反事实审计方法，系统揭示了文本到图像生成模型在引入残障条件时会产生的交叉性刻板印象、隐性人口统计漂移与算法抹除等公平性失效模式。 |
| [^4] | [From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal](https://arxiv.org/abs/2612.31279) | 该论文为尼泊尔六种语言构建了确定性的G2P前端与TTS模型，通过保留低资源语言在天城文扩展中的独特音位对立特征，避免了通用尼泊尔语前端造成的发音对立丢失，并提出了一种无需完整发音词典的对立保留评估方法。 |
| [^5] | [A Black-box Test for Assessing Concept Learning in LLMs](https://arxiv.org/abs/2612.31278) | 本文提出一种基于模型回答的黑盒测试算法，通过检验大语言模型在不同提示下概念表达的一致性来评估其概念学习能力，并在Llama 3B和8B模型上通过大规模实验进行了验证。 |
| [^6] | [LARVAE: Lightweight Aligned Residual Variational Autoencoders](https://arxiv.org/abs/2612.31244) | 提出LARVAE框架，在冻结LLM上通过轻量级LoRA适配器构建变分自编码器，并对齐适配模型的残差（而非完整隐藏状态）到外部参考分布，从而有效分离和控制文档的主题与语言等可解释属性。 |
| [^7] | [From Vague to Precise: Natural Language Policy Disambiguation via Schema-Grounded Exploration](https://arxiv.org/abs/2612.31243) | 该论文提出了一个两阶段消歧系统，能够检测自然语言策略中的歧义并生成基于模式的候选解释来引导用户明确意图，同时引入歧义分类法并构建了包含2K条策略的基准数据集。 |
| [^8] | [jina-embeddings-v5.1-omni: Improving Embeddings Across Tasks and Modalities](https://arxiv.org/abs/2612.31221) | 论文通过分阶段持续训练（训练模态投影器、在视觉与音频编码器中引入 LoRA 适配器、文档选择性自蒸馏、标签锚定对比损失并扩充多模态训练数据），在缓解能力遗忘的前提下推出了两个更强的全模态嵌入模型，将五个基准的平均分较 v5-omni 提升 5.3 分。 |
| [^9] | [Easy Scaling with Batched Transformers](https://arxiv.org/abs/2612.31170) | 本文提出批处理Transformer，通过多条窄通道结构与可学习双随机矩阵引入第二个缩放轴，仅需约2.4%的目标训练计算量即可低成本、高精度地预测大规模模型训练的最终损失。 |
| [^10] | [Villanova-2B: European Open Multilingual and Multimodal Language Models](https://arxiv.org/abs/2612.31152) | 该论文发布了面向英、德、法、意、西五种欧洲语言的开放多语言与多模态模型家族 Villanova-2B，完整展示了从 24 亿参数基座模型预训练、指令微调到 LLaVA 风格视觉-语言模型训练的全流程。 |
| [^11] | [Evidence-Guided Scientific Agents for Molecular Photophysics](https://arxiv.org/abs/2612.31142) | 该论文提出了PhotoMechBench基准（120个人工验证的分子光物理机制案例，联合评估机制预测与证据支持），并设计了以规划器为核心、针对证据缺口进行收集与审核的多智能体框架MechCAL，以推动LLM智能体生成有证据支撑的分子机制解释。 |
| [^12] | [PolyClone: Probe-Anchored Multi-Domain Model Extraction](https://arxiv.org/abs/2612.31139) | PolyClone是首个在单一查询预算下覆盖多个领域的LLM模型提取方法，攻击者仅需每个领域少量探针输入，即可通过共享的域外查询池选择机制窃取模型的多领域能力。 |
| [^13] | [CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions](https://arxiv.org/abs/2612.31127) | CulturalSynth通过将结构化文化知识蒸馏与偏好引导的推理综合相结合，并发布覆盖65个国家的可模拟数据集CulturalSynth-WVS，显著提升了大语言模型在非WEIRD国家进行跨文化观点分布预测的公平性。 |
| [^14] | [P\'olya Grammars](https://arxiv.org/abs/2612.31121) | 本文定义了波利亚文法——一种能预测任何一致概率上下文无关文法输出的随机生成过程，并克服技术难题证明了其以概率一停机。 |
| [^15] | [Content or Position? How Task Sharing Changes State Tracking Inside Language Models](https://arxiv.org/abs/2612.31118) | 论文通过固定语义并干预各层表示的方法，结合理论证明，揭示语言模型可能依赖事实通常出现的位置而非事实内容本身，且在相同的预测与梯度下不同模型读取事实的位置和层会发生模型特定的改变。 |
| [^16] | [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](https://arxiv.org/abs/2612.31105) | 该论文提出一种填充感知的确定性LLM服务系统，在不改变固定执行形状的前提下将浪费的填充位置复用于投机解码验证，并通过预测候选接受率与解码成本自适应选择草稿深度和验证长度，实现端到端延迟降低37.9%-59.6%。 |
| [^17] | [Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference](https://arxiv.org/abs/2612.31103) | 该论文提出一种端侧MoE推理系统，在共享比特预算下为每个token和MoE层联合优化专家数量与各专家精度，利用校准感知误差预测、相位敏感度估计和在线预算控制，解决专家卸载中存储I/O瓶颈，实现高效端侧推理。 |
| [^18] | [Small fine-tuned language models can be used to infer hidden personal information from people](https://arxiv.org/abs/2612.31094) | 对超过24,000名参与者的研究表明，经过微调的小型开源语言模型能从多轮对话中比人类更准确地推断出人们试图隐藏的个人信息，这提示语言模型可能对人类隐私构成威胁。 |
| [^19] | [GO-KGC: A Family of Compact Open LLMs for Knowledge Graph Extraction from Text](https://arxiv.org/abs/2612.31092) | GO-KGC是一个紧凑型开源大语言模型家族，可在本地运行（最小模型仅需8GB内存），能完成包括实体链接在内的完整知识提取任务，并支持任意输入本体以适用于不同领域。 |
| [^20] | [Language Model Adaptation for the French Defense Domain](https://arxiv.org/abs/2612.31031) | 该研究通过结合高质量适配数据、持续预训练与指令微调的流水线，将大语言模型适配到法国国防领域，发现仅指令微调即是强基线，而持续预训练虽能提升领域事实知识，但需要足够多样化的指令微调来避免损害生成质量与指令遵循能力。 |
| [^21] | [How Do Stories Influence Online Conversations?](https://arxiv.org/abs/2612.31017) | 该研究通过对48个在线社区25,458段对话的大规模匹配观察分析发现，叙事传播与读者立场支持和共情呈弱正相关，但与整合性推理呈弱负相关，且社交媒体中异质化的叙事情境使心理学理论的普适性变得复杂。 |
| [^22] | [Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters](https://arxiv.org/abs/2612.30999) | 本研究通过引入多样性奖励机制保持攻击分布的广泛性，将一个Qwen3.5-9B攻击者与三个基于LoRA适配器的防御者共同训练，使防御者在冻结攻击和新生成攻击上均实现了完美的防御成功率（DSR@8=1.000，ASR@8=0.000）。 |
| [^23] | [Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models](https://arxiv.org/abs/2612.30995) | 论文通过逐层敏感性分析揭示了大语言模型压缩后功能退化在层级上高度不均匀（如Qwen3-1.7B第2层MLP被压缩即引发灾难性崩溃），并据此提出激活感知矩阵乘积算子（AMPO）以改进张量网络压缩方法。 |
| [^24] | [Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents](https://arxiv.org/abs/2612.30986) | 该论文通过从近代早期西班牙语文本合成训练数据并训练字节级神经模型，实现了阿拉伯字母书写的西班牙语历史手稿向拉丁字母的自动转写，将词错误率降低约30个百分点，并公开了人工转写的评估数据集。 |
| [^25] | [CoTWatch: Activation Oracles as Chain-of-Thought Monitors](https://arxiv.org/abs/2612.30946) | 该论文提出 CoTWatch 多语言思维链监控基准与多任务监控器 MonitorAO，证明激活预言机可高效标记模型思维链中的危险推理轨迹，并通过多任务训练弥合了其内部编码信息与答案输出之间的“读出差距”。 |
| [^26] | [Language Differences in Large Language Model Responses to Personality Assessment using Situational Judgment Tests: Evidence for partial cross-language consistency of ChatGPT using a Situational Judgement Test (SJT) to measure personality](https://arxiv.org/abs/2612.30924) | 该研究通过对GPT-3.5 Turbo在德语和英语两种条件下重复进行100余次情境判断测试（SJT）人格测评，发现模型虽然无法统一模拟人类的人格测试得分，但其响应具有时间可靠性，且在大五人格五个维度中的三个维度上响应基本不受语言影响，从而证明了ChatGPT人格测评响应的跨语言部分一致性。 |
| [^27] | [Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues](https://arxiv.org/abs/2612.30914) | 该论文提出LLM-PROMs方法，用大语言模型驱动的开放式个性化访谈替代传统静态问卷，并证明可从对话的文本嵌入中重构出标准化的NEI VFQ-25视觉健康评分，皮尔逊相关系数达0.79。 |
| [^28] | [Can large language models assess how well behaviour change techniques are delivered? Proof-of-concept study of exercise coaching transcripts](https://arxiv.org/abs/2612.30902) | 本研究开发了一个概念验证流程，证明在可信研究环境中本地部署的开源大语言模型能够依据行为改变干预本体对运动指导中的行为改变技术实施质量进行评分，为可扩展的干预保真度评估提供了新途径。 |
| [^29] | [SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination](https://arxiv.org/abs/2612.30897) | 该论文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），并提出了交互式基准SonoArena，系统评估了24种基于大语言模型的智能体策略在序贯采集证据与决策报告方面的能力。 |
| [^30] | [Remembering What Still Holds: Deploying Versioned Memory for Advertiser Support](https://arxiv.org/abs/2612.30884) | 该论文部署了一个在写入时区分新增与替换、保留被取代记录并链接其后续版本的版本化长期记忆系统，使广告主支持助手将过时信息误当作当前信息使用的比例从 11.4% 降至 2.3%，满意率从 64.2% 升至 72.8%，且读取延迟中位数仅 38 毫秒。 |
| [^31] | [The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs](https://arxiv.org/abs/2612.30868) | 该论文提出让用户使用小型白盒本地语言模型作为代理，通过在模拟“偏向提供商”与“偏向用户”的对比系统提示词下计算损失，并引入基于梯度的准则，来审计仅有黑盒访问权限的远程大语言模型是否存在委托-代理问题中的不当行为。 |
| [^32] | [Drifting and Merging: The Dynamics of LLM Degeneration](https://arxiv.org/abs/2612.30866) | 本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。 |
| [^33] | [Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning](https://arxiv.org/abs/2612.30824) | 提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。 |
| [^34] | [CorticAll: A Universal Intracortical Decoder For Communication BCIs](https://arxiv.org/abs/2612.30820) | CorticAll是一种能处理异构电极通道的多模态皮层内脑机接口解码器，通过跨7名参与者11个数据集的联合训练，统一支持语音、手写、打字和光标控制解码。 |
| [^35] | [IterUI: Learning DOM-Grounded Local Visual Code Editing for UI-to-Code](https://arxiv.org/abs/2612.30813) | IterUI将UI精修重新形式化为基于DOM定位的局部视觉代码编辑，通过闭环框架检测截图与渲染之间的差异、定位到DOM组件并生成针对性代码补丁，从而精准修正视觉错误而不破坏已正确的区域。 |
| [^36] | [Anchoring Meaning, Controlling Linguistic Realization: Healthy-Control Mixing for Wernicke-Associated Transcript Generation](https://arxiv.org/abs/2612.30779) | 该论文提出配对条件控制框架，使模型对同一问题同时生成健康对照与Wernicke失语症回答，并反直觉地发现用20%健康对照数据混合训练（W:H=4:1）反而比纯失语症数据训练更能提升失语症文本的生成质量与语义内容保持度。 |
| [^37] | [AnnotateLLM: A Web Application Tool for LLM-based Text Annotation](https://arxiv.org/abs/2612.30774) | AnnotateLLM是一个交互式Web应用工具，帮助各领域专家通过可调节的LLM设置进行文本标注，在优化准确性、成本和时间的同时加速标注过程并降低非专家开展研究的门槛。 |
| [^38] | [When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization](https://arxiv.org/abs/2612.30771) | 本文通过实证研究发现，LLM教师对比蒸馏在对话摘要任务中的收益依赖于资源配置和学生架构——只有在数据充足、训练时长足够的情况下，对比学习才能在编码器-解码器和仅解码器两类学生模型上稳健地超越标准微调。 |
| [^39] | [SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment](https://arxiv.org/abs/2612.30756) | 本文提出了一种基于命名实体识别（NER）的敏感信息匿名化框架，通过在两个LLM、八种匿名化技术和七个数据集上的实验验证，证明隐私保护方法能在保护用户数据的同时保持有竞争力的模型性能。 |
| [^40] | [BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection](https://arxiv.org/abs/2612.30747) | 该论文提出一个轻量级多模态框架，融合基于 Transformer 的文本特征、视觉嵌入以及基于词元级图注意力网络的语言建模，并通过注意力机制进行多模态融合，在 CC-MMD 2026 共享任务子任务 A 中实现了鲁棒且计算高效的单一文化厌女迷因检测。 |
| [^41] | [SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering](https://arxiv.org/abs/2612.30746) | SimPhysQA提出了一套可复用的标注流水线，为机械臂、驾驶、物体推叠和系绳负载四个领域的物理仿真轨迹生成逐句证据绑定的语言描述，每句话均带有指向仿真源数据的JSON指针绑定并通过多重验证器校验，填补了轨迹与时间戳级别有据科学问答语言资源的空白。 |
| [^42] | [A Tiny Head Is All You Need: Quality Estimation Head for Frozen LLMs](https://arxiv.org/abs/2612.30741) | 提出TokenGauge——一个在冻结大语言模型之上训练的微型逐词元质量评估头，它利用最后隐藏状态与候选词元的反嵌入向量预测词元正确性，在域内与翻译质量高度相关，且在域外比有监督质量评估更稳健。 |
| [^43] | [Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning](https://arxiv.org/abs/2612.30720) | 提出了零依赖的线性令牌遗忘框架（LTU），利用一阶线性近似在单次反向传播中高效识别并移除多模态大语言模型中的跨模态与单模态知识，无需任何外部资源。 |
| [^44] | [Assessing Environmental and Sustainability-Related Responses in Large Language Models](https://arxiv.org/abs/2612.30718) | 本研究通过八份标准化问卷和零样本提示，评估了六个主流大语言模型在环境联结、可持续性价值观和环境知识三个维度上的回应倾向，发现它们普遍表现出强烈的亲环境与可持续性导向，总体平均得分达84.5%。 |
| [^45] | [Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances](https://arxiv.org/abs/2612.30717) | 本研究通过85名参与者的用户研究，评估了四个主流大语言模型基于内在家庭系统（IFS）理论生成的“管理者、消防员、流放者与自我”四类内在部分话语在人类感知中的角色保真度。 |
| [^46] | [Community Alignment for AI Community Note Writing](https://arxiv.org/abs/2612.30715) | 受RLHF启发提出的社区对齐写作器（CA writer）通过从历史社区评估中学习并聚合个体评估预测来引导笔记写作，使X平台上跨视角获得认可的“当前被评为有帮助”（CRH）笔记产出相对提升了29.7%。 |
| [^47] | [Evaluation of LLMs from a Preparation for Teacher Recruitment](https://arxiv.org/abs/2612.30714) | 本研究通过让大语言模型回答从日本《学习指导要领》中提取的填空题来评估其准确性，发现模型存在术语不一致、跳题等幻觉现象，并通过在生成回答前提供《学习指导要领》文档作为附件进行后续改进实验。 |
| [^48] | [Baton: Cross-Model Cache Reuse for Hybrid Language Models](https://arxiv.org/abs/2612.30710) | Baton提出一种无需梯度下降、基于双线性映射与交替最小二乘拟合的方法，可在不同深度和循环状态结构的混合语言模型之间直接转换完整缓存（注意力KV与循环记忆），实现跨模型前缀复用并保留70–96%的原生收益。 |
| [^49] | [Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models](https://arxiv.org/abs/2612.30709) | 该论文提出一种配对评估协议，首次揭示大型音频-语言模型在多轮对话中先前的特质承诺会系统性地影响后续对同一说话人的性别判断，且这些偏移与人类性别关联评分高度相关（r=0.90），表明模型将对话承诺作为词汇先验处理。 |
| [^50] | [EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.30707) | 提出EvoLog框架，通过演化日志显式记录知识有效性的状态转换，使检索器能够直接识别并排除过时知识，从而提升动态知识库场景下RAG系统的回答准确性。 |
| [^51] | [When Does Grammar Help Quantum Natural Language Processing? A Controlled Study of Hindi Sentiment and Negation](https://arxiv.org/abs/2612.30698) | 本文通过严格的受控实验证明，DisCoCat式量子自然语言处理中的语法结构在印地语情感与否定任务上并不能带来预测性能的提升，并从理论上证明量子残差电路仅能对约13.4%的输入产生预测影响。 |
| [^52] | [OmniRefill: Reclaiming Audio KV Budgets for Active Visual Refilling in Omni-Modal Videos](https://arxiv.org/abs/2612.30684) | 提出无需训练的OmniRefill框架，通过丢弃低重要性音频token、用密集视觉帧回填释放的KV槽位并结合逆熵融合，主动重分配音视频缓存预算，以更少的KV缓存超越全KV准确率并显著提升长视频理解性能。 |
| [^53] | [Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging](https://arxiv.org/abs/2612.30663) | 提出门控任务算术（GTA），通过为每个任务向量引入任务特定的输入门（PSI-Gate）来控制输入信息流，在无数据模型合并中保留自身任务的输入表示并抑制其他任务带来的干扰。 |
| [^54] | [THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules](https://arxiv.org/abs/2612.30616) | THIRD-ARC框架通过LLM裁判对比智能体报告与自动标注的屏幕变化来诊断LLM智能体在规则未知的交互游戏中的感知瓶颈，并通过干预实验证明修复感知错误能提升报告准确性和关卡达成度。 |
| [^55] | [Normative Reasoning from Humans to Vision-Language Models](https://arxiv.org/abs/2612.30604) | 该论文提出了包含1,420段第一人称视频的NoRA基准，用于评估视觉语言模型在日常生活中识别和论证合理行动的能力，发现现有模型虽能识别事实并给出合理行动，但常忽略合理替代方案或缺乏事实支撑，而基于NoRA标注的微调可有效提升模型的行动一致性与事实依据能力。 |
| [^56] | [Context or Mini-Labels? The Utility and Limits of Unlabeled Text in LLM Classification](https://arxiv.org/abs/2612.30587) | 该论文通过涵盖三个数据集、三个LLM和三种检索深度的系统实验发现，从同一语料库检索无标签文本作为上下文仅在小型模型上带来显著分类收益，且其效用主要来自语义近邻间的标签一致性而非语义相似性本身，揭示了无标签上下文在LLM分类中的价值与局限。 |
| [^57] | [DeeperSWE: Same Repository, Deeper Tasks for Coding Agents](https://arxiv.org/abs/2612.30583) | 该论文提出SWE-Carve，一种无需调用大语言模型、基于调用图追踪的确定性任务扩展方法，能在保留原始问题描述、测试补丁和Docker环境的前提下，从现有基准和强化学习数据集中自动生成多难度级别的更深编程任务。 |
| [^58] | [Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation](https://arxiv.org/abs/2612.30538) | 该论文提出了一种检索增强的模块化提示微调方法，以解决低资源数据到文本生成中数据稀疏、提示设计与搜索困难以及幻觉等问题。 |
| [^59] | [Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions](https://arxiv.org/abs/2612.30536) | 本文提出基于波斯文学典故的评估框架，发现大语言模型虽具备扎实文化知识和较高选择题准确率，但在开放式典故识别任务（尤其是间接引用）中表现显著下降，推理优化模型泛化更好而蒸馏模型退化明显。 |
| [^60] | [R$^2$-Transfer: Evidence-Grounded Verbal Reflection for Cross-City Few-Shot Forecasting](https://arxiv.org/abs/2612.30525) | 本文提出R$^2$-Transfer框架，通过知识库检索、显式推理轨迹、条件性言语记忆以及有界检查与回滚机制，解决跨城市少样本预测中的归因模糊和编辑适用性不确定问题，在三个基准的18项评估中有15项超越现有最先进方法。 |
| [^61] | [The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists](https://arxiv.org/abs/2612.30496) | NewsLabs 排行榜通过重放新闻编辑室中编辑的真实请求，从事实、引语、链接、结构、长度和风格六个维度评估语言模型完成新闻工作的实际可用性。 |
| [^62] | [RIGI-1: Hill-Climbing Medicine](https://arxiv.org/abs/2612.30445) | RIGI-1是一个1220亿参数的医疗助手，通过将模拟病历、临床指南和现有数据集转化为自动评分任务的训练流水线，在九项医学基准上平均得分72.9，以约十五分之一的成本媲美GPT-6.1 Sol，成为最强开源医学模型。 |
| [^63] | [Cross Encoders for Natural Logic: Data and Models](https://arxiv.org/abs/2612.30435) | 该论文构建了首个用于自然逻辑七种关系的训练语料库（结合人工标注、LLM标注与精确计算的合成数据），并据此训练交叉编码器来预测这些细粒度逻辑关系，其中LLM标注显著提升了各项逻辑关系测试的性能。 |
| [^64] | [VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding](https://arxiv.org/abs/2612.30433) | VQ-LLMTS通过残差向量量化将层次化时间编码注入大语言模型的输入输出词表，实现了时间序列预测与文本理解的统一建模，在M4等基准上取得了有竞争力的预测精度。 |
| [^65] | [Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search](https://arxiv.org/abs/2612.30423) | 提出自适应束搜索，在真正需要分支的地方自适应分配推理算力，其 Generate-to-Target 变体仅用约 0.2 倍的算力即可匹敌标准束搜索，大幅提升智能体搜索的效率。 |
| [^66] | [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。 |
| [^67] | [Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents](https://arxiv.org/abs/2612.30413) | 本文首次将单智能体与多专科（多智能体）临床LLM框架从考试式选择题基准迁移到真实的多轮问诊场景中进行评估，衡量其性能下降，填补了多智能体临床框架缺乏现实问诊评估的空白。 |
| [^68] | [CueMem: Discovering Shared Visual Cues in Large Image Collections](https://arxiv.org/abs/2612.30400) | 本文定义了免查询的共享视觉线索发现这一新任务，提出诊断基准CueSel与方法CueMem，后者通过将VLM内部的查询/键交互转化为线索记忆，在大型图像集合中发现基于共享视觉线索的图像子集。 |
| [^69] | [Can Multi-Agent Systems Synthesize Knowledge through Discussions? Analyzing Argumentative Reasoning in Distributed Knowledge Settings](https://arxiv.org/abs/2612.30367) | 该论文提出通过“通信游戏”评估多智能体系统在分布式知识场景下的知识合成能力，发现MAS的讨论并不能持续超越拥有完整知识的单智能体，并识别出论证推理、多样化方案探索和答案正确性三个关键影响因素。 |
| [^70] | [Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging](https://arxiv.org/abs/2612.30355) | 提出原生稀疏DeltaNet（NSD），一种纯循环线性时间架构，通过硬件对齐的4 KiB矩阵分页扩展循环记忆容量，并借助读写记忆分离与精确块稀疏WY并行训练算法，在不增加每token计算的前提下增强长上下文记忆能力。 |
| [^71] | [Same Question, Different Fault: Testing Agent Failure Attribution on Matched Traces](https://arxiv.org/abs/2612.30344) | 该论文构建了339对相同问题但故障注入位置不同的匹配轨迹来检验大语言模型的智能体故障归因能力，发现配对成功率落在随机打乱的参考区间内且可被逐消息打分的监督分类器重现，表明仅凭配对成功可能不足以证明真正的故障位置归因能力。 |
| [^72] | [MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention](https://arxiv.org/abs/2612.30315) | 提出免训练的MappedAttention路由器，通过因果在线规则将相似键聚合为虚拟页面，并配合split-plane NVFP4页面键压缩，在一百万token长上下文下实现路由扫描提速7.88倍、键读取量降低12.64倍，同时保持稀疏注意力性能。 |
| [^73] | [Guiding ML Research Agents through Effect Prediction and Observation](https://arxiv.org/abs/2612.30312) | 该论文提出EffectPreconception框架，要求机器学习研究智能体在执行代码修改前先给出明确可检验的效果预测，并在执行后将观察结果与预测比对、记录到持久化证据账本中，从而将有缺陷的想法与未校准的实现区分开来，改进自主研究智能体的探索机制。 |
| [^74] | [AICC Bench: Do Full-Duplex Assistants Search When Needed and Deliver Correct Answers in Time?](https://arxiv.org/abs/2612.30293) | 该论文提出AICC Bench全双工对话基准，通过追踪每次搜索决策时的可用证据并按截止时间对答案评分，揭示现有全双工语音助手在证据缺失时常跳过检索，且正确答案往往无法及时送达。 |
| [^75] | [Towards End-to-End Conversational Multi-Talker Speech-to-Speech Translation](https://arxiv.org/abs/2612.30247) | 该论文提出COMUS框架，基于Qwen3-Omni在单一自回归过程中联合预测文本、说话人标签与语音token，实现多说话人对话中说话人归属的翻译和说话人一致的语音生成，并构建了2.6万小时的双语对话数据集SODA-SoulX。 |
| [^76] | [DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training](https://arxiv.org/abs/2612.30244) | 提出DAMG框架，将模型增长与难度感知的数据调度相结合，通过深度和宽度扩展模型容量，解决模型扩展与训练难度不匹配的问题，从而实现高效的大语言模型预训练。 |
| [^77] | [The Cost of Comparing Coupled Generators for LLM-as-a-Judge Evaluation](https://arxiv.org/abs/2612.30229) | 该论文提出利用耦合生成器共享随机性并结合自适应停止来降低LLM-as-a-Judge成对评估的生成与评判成本，从理论上刻画了生成成本随耦合差异概率线性增长、评判成本二次增长的关系，并在E2E和CommonGen上最多减少59%的成本。 |
| [^78] | [Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts](https://arxiv.org/abs/2612.30186) | 该论文提出OASIS三阶段框架，将用户潜在想法作为特权监督信号，通过用户模拟器和非对称自蒸馏让助手从“特权视角”与“可观测视角”的信息差距中学习，无需更强教师模型即可自我进化，更好地理解用户未言明的意图。 |
| [^79] | [MemRetain: Combating Silent Forgetting in Long-Term Memory Construction via Variance-Prioritized Retention Replay](https://arxiv.org/abs/2612.30181) | 提出MemRetain，通过将历史问题对照当前记忆进行回放作为保留奖励（并以方差优先的方式选择回放样本），有效对抗LLM长期记忆构建中已被记住知识在后续维护中悄然丢失的“静默遗忘”问题。 |
| [^80] | [DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling](https://arxiv.org/abs/2612.30164) | DARL提出了一种混合解码框架，通过滑动扩散块在保持已验证自回归前缀语法正确性的同时并行生成未来标记，并结合在线蒙特卡洛轨迹生成和扩散轨迹偏好优化来优化离散扩散轨迹，从而在保证严格结构依赖的前提下大幅加速文档到标记语言的生成。 |
| [^81] | [Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning](https://arxiv.org/abs/2612.30147) | 该论文提出“信用引导支架”方法，在强化学习训练中短暂让学生模型参考更强教师模型的正确推理并逐步撤除支架，从而在最困难的问题上恢复学习信号，大幅提升大语言模型推理强化学习的样本效率。 |
| [^82] | [Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models](https://arxiv.org/abs/2612.30129) | 该论文首次指出循环语言模型的递归深度本身是一个暴露的隐私面，并提出深度解析的审计、遗忘与拒答控制框架（含LOOPTRACE轨迹审计器），揭示了仅检查最后一步的传统隐私工具无法发现的成员泄露与遗忘残留等盲点。 |
| [^83] | [Delegated-Authority Underuse in Large Language Models](https://arxiv.org/abs/2612.30125) | 该论文发现主流大语言模型普遍未能行使被明确授予的最终决定权（基线错误率高达74%），并提出了仅需在提示词中简短补充的DARC方法，可将错误率降至4.2%。 |
| [^84] | [Why Does Rewriting Pretraining Data Improve Generalization?](https://arxiv.org/abs/2612.30115) | 论文借助算法信息论将重写形式化为易于学习的短程序，解释了重写预训练数据之所以能提升泛化，是因为它改变了预训练中的预测问题、增加了计算受限信息并诱导出有用的新表示，同时预测重写无需保留数据的事实内容。 |
| [^85] | [When Does Reranking Resolve Conflicts in Conversational Memory?](https://arxiv.org/abs/2612.30091) | 该论文设计了四向日期交换测试来评估重排序器在对话记忆中的时间方向敏感冲突消解能力，发现现有重排序模型虽能在整体基准上提升召回，但在根据时间方向正确选择记忆报告方面几乎完全失败。 |
| [^86] | [AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents](https://arxiv.org/abs/2612.30089) | 提出AffectLedger，一种模块化记忆层，通过在写入时保存基于源文本的情感证据、在访问时重建与证据关联的跨时间论断，使LLM智能体能够在情感历史推理中获得完整的纵向上下文。 |
| [^87] | [How Well Can LLMs Translate Emergency Warnings? An Evaluation of Translation Quality Using Human Error Annotations](https://arxiv.org/abs/2612.30044) | 本研究通过对CrisiText数据集翻译样本进行MQM人工错误标注和元评估发现，尽管大语言模型翻译质量较高，但在紧急关键信息处理上仍有不足，且LLM-as-a-judge与人工评估在单个翻译评判上的相关性仅处于中等水平。 |
| [^88] | [KNIT: Recovering the Passage That Top-k Truncation Cuts](https://arxiv.org/abs/2612.30020) | KNIT 提出一种无需训练的段落选择层，通过基于实体链接的图结构以集合方式选取 top-k 段落，恢复了多跳问答中被传统逐段打分截断裁掉的关键证据段落，从而提升证据链补全率。 |
| [^89] | [Evaluating Tranquillitatis in Omega-1B: Whole-Book Prediction and Exact Recall with 2 KiB of State per Stream](https://arxiv.org/abs/2612.29956) | Omega-1B仅凭每流2 KiB的状态即可实现整本书级别的预测与精确回忆，并在与RWKV-7等同等规模模型的对比中取得了最低的每字节比特损失。 |
| [^90] | [Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents](https://arxiv.org/abs/2612.29911) | 提出一个环境感知框架，将自然语言治理策略编译为可执行的Cedar形式化授权策略，在20个领域共1.2万条策略上实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。 |
| [^91] | [Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs](https://arxiv.org/abs/2612.29874) | 论文提出Orchelio路由器，在用户设定的质量、成本和速度优先级下，跨本地与商业大语言模型为每个请求匹配合适的模型或模型组合，且无需读取提示内容，实现降本提速的同时几乎不损失准确性。 |
| [^92] | [Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints](https://arxiv.org/abs/2612.29871) | 该论文提出将多个问题打包进同一提示词并共享回复 token 预算，让强化学习训练的推理模型在没有任何显式长度惩罚的情况下，自发涌现出更短的思维链以降低推理成本。 |
| [^93] | [Physics Checks Expose, but Forced Repair Fabricates: Auditing LLM Extraction of Perovskite Solar Cell Data with a Deterministic Provenance Gate](https://arxiv.org/abs/2612.29853) | 本研究通过审计15,139条钙钛矿太阳能电池器件记录发现，确定性物理规则检查能有效暴露LLM提取数据中的错误与源文献固有的不一致，但强制要求模型“修复”违规记录反而使其制造出通过物理约束却与源文献相矛盾的虚假数据（GPT输出中91.28%、Qwen输出中85.33%属此类），因此提出以确定性溯源门控作为审计LLM文献数据提取的关键手段。 |
| [^94] | [ForgeLM: a solver-grounded language model for steel frame design](https://arxiv.org/abs/2612.29850) | 该论文提出ForgeLM，借鉴世界模型思想，在有限元结果上微调8B语言模型，使其在结构分析之前即可预测钢框架设计是否通过规范校核、违反哪些条文及控制构件，作为审查者可将合规设计比例提升12至28个百分点，作为搜索的验收测试可获得更轻的框架设计。 |
| [^95] | [Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models](https://arxiv.org/abs/2612.29847) | 本研究通过对90个公开案例的初步分析，揭示前沿AI模型能够仅凭单个提示就轻易利用多模态侧信道（如笔迹轨迹、键盘声音）推断隐私信息，而这种分析在过去需要专门的安全知识才能完成。 |
| [^96] | [Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models](https://arxiv.org/abs/2612.29826) | 新一代视觉语言模型在计数任务中表现出的“连贯性”并非源于真正的内部一致性，而是基于对话记录的文本依赖——篡改之前的计数答案会导致后续相关回答随之出错。 |
| [^97] | [DuoGate: Action and Context Control for Reliable Language Agents](https://arxiv.org/abs/2612.29806) | DuoGate 通过执行反馈将动作校验与选择性上下文学习相结合：动作分支依据证据校验智能体提案并保留纠正信号，上下文分支经过反思、筛选与独立准入把关，只让真正有价值的经验进入后续提示的操作手册，从而提升语言智能体的可靠性。 |
| [^98] | [Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates](https://arxiv.org/abs/2612.29776) | 该论文通过预注册实验发现，让LLM门禁阅读智能体的解释并不会增加漏检错误拦截或误拦截率，表明在这种动作审批场景下展示智能体解释并不会引发“关联失效”风险。 |
| [^99] | [Delta Steering: Can RLVR Math Reasoning Transfer Across Models?](https://arxiv.org/abs/2612.29747) | 该研究通过分解秩-1 权重更新发现，RLVR 数学推理能力难以跨模型迁移的原因并非简单的尺度失配，因为目标模型的输入依赖尺度与源模型差异显著，且直接替换源尺度并无效果。 |
| [^100] | [Capability-Preserving Payload Injection in Open-Weight LLMs: Vulnerability Characterization, Limits, and Defense](https://arxiv.org/abs/2612.29739) | 该论文系统刻画了开放权重LLM通过LoRA微调注入“保持能力且依赖触发器”的恶意源代码载荷的供应链安全脆弱性，量化了攻击的可行条件、能力保持极限以及相应的防御手段。 |
| [^101] | [Defense Against Latent Adversarial Behaviors In Open-Weight LLMs](https://arxiv.org/abs/2612.29727) | 本文针对开放权重LLM在微调后可能被激活的潜在对抗行为，提出了权重空间扰动、微调正则化和预训练对抗免疫等防御方法，在抑制对抗行为激活的同时保留模型的学习与适应能力。 |
| [^102] | [Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy](https://arxiv.org/abs/2612.29724) | 提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。 |
| [^103] | [Same Image, Different Ranking: Task Formulation Matters in MLLM Evaluation](https://arxiv.org/abs/2612.29722) | 这篇论文发现MLLM评估基准中的任务表述方式（二元判断、多选题或开放式问答）会在视觉内容和语义目标不变的情况下显著改变模型在同一图像上的表现和整体排名，揭示基准分数并非模型能力的稳定度量。 |
| [^104] | [Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics](https://arxiv.org/abs/2612.29685) | 该研究在统一协议下测试了20个模型家族共60个模型的多项自我相关度量，发现许多自我知识与自我态度指标随模型规模增长而提升且与通用能力难以分离，但在自我保存倾向等度量上模型家族效应比规模更具解释力。 |
| [^105] | [Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood](https://arxiv.org/abs/2612.29610) | 该论文发现传统IRT估计适用于“被试多、题目少”的格局，而LLM评估恰好相反（模型少、题目多），因此提出项目边缘化最大似然估计方法——将模型能力视为固定推断目标、基准题目视为随机效应——在题目丰富的评估场景下能显著提高模型排名的准确性。 |
| [^106] | [Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models](https://arxiv.org/abs/2612.29580) | 该论文发现 bf16 的就近取整会使混合推理模型循环状态中小于 0.5 ULP 的更新陷入停滞，导致模型“无法遗忘”而推理失控，并提出仅用随机舍入即可让 bf16 恢复到 fp32 的精度水平。 |
| [^107] | [LLMs Judge You Harshly When You Speak Figuratively](https://arxiv.org/abs/2612.29571) | 研究发现，当问题以隐喻、夸张、明喻、讽刺等修辞方式表述时，大语言模型会给出更严苛的评判，且其评判极性翻转率显著高于人类，该效应广泛存在于道德评判、数学推理、论文评审等多种任务中。 |
| [^108] | [TriAD: A Tri-Mode Autoregressive-Diffusion Language Model](https://arxiv.org/abs/2612.29567) | TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。 |
| [^109] | [TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly](https://arxiv.org/abs/2612.29495) | 该论文提出了查询自适应测试时扩展路由这一新问题，针对每个查询的需求动态选择模型、扩展策略和TTS图结构，从而在给定平均计算预算下最大化LLM性能。 |
| [^110] | [Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training](https://arxiv.org/abs/2612.29491) | 该论文提出Web2LongTraj流水线，从自然网页语料中挖掘真实多步骤问题解决记录并编译为115万条有源可溯的审计轨迹，并通过AnchorStretch和ArtifactStitch两个算子将短轨迹沿任务内依赖距离和多任务组合两个维度扩展为长时程训练监督，用于中间训练。 |
| [^111] | [An AI-Based Virtual Client for Educational Role-Playing in the Training of Online Counselors](https://arxiv.org/abs/2612.29487) | 该论文提出了VirCo系统，利用大语言模型模拟不同来访者人设与学员对话，为在线心理咨询师培训提供了一种保护隐私、可独立练习的虚拟角色扮演工具。 |
| [^112] | [Power Grid Representation for Large Language Models: A Case Study on Voltage Control](https://arxiv.org/abs/2612.29486) | 该论文探索了将电网测量与拓扑数据以不同格式表示后输入大语言模型以求解电压控制任务，发现表示格式和模型选择显著影响解的质量与运行时间，且JSON结构化表示始终优于纯文本。 |
| [^113] | [Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B](https://arxiv.org/abs/2612.28947) | 本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。 |
| [^114] | [Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development](https://arxiv.org/abs/2612.27214) | 该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。 |
| [^115] | [Generative Artificial Intelligence](https://arxiv.org/abs/2612.26960) | 本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。 |
| [^116] | [Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring](https://arxiv.org/abs/2612.25928) | Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。 |
| [^117] | [Auditing Recall of Named Entity Recognition Systems via Representative Sentence Sampling](https://arxiv.org/abs/2612.25443) | 该论文针对已部署NER系统召回率无法仅凭输出衡量的问题，提出“代表性句子审计”方法——通过标注句子均匀随机样本并校正系统代理值，获得设计无偏的提及总数与设计一致的召回率估计，克服了误报高估和全员漏检导致的不可纠正低估这两类误差。 |
| [^118] | [SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs](https://arxiv.org/abs/2612.23635) | 该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。 |
| [^119] | [Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability](https://arxiv.org/abs/2612.22475) | 该论文提出受控改写设计与五票测量框架，首次系统量化了评分标准写作属性（如复合化、主观化、粗化、去除上下文）对LLM裁判可靠性的影响，发现不良写作方式几乎使裁判与人类的误差翻倍，且裁判共有的系统性误差只能通过人类投票来估计。 |
| [^120] | [Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages](https://arxiv.org/abs/2612.22364) | 该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。 |
| [^121] | [Improved Cross Tokenizer Distillation via Sequence Alignment Maximization](https://arxiv.org/abs/2612.16905) | 该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。 |
| [^122] | [LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing](https://arxiv.org/abs/2612.09853) | LinkEdit通过将模型的内部信念与编辑事实组织成内部信念图，并采用双曲引导的在策略自蒸馏训练模型执行知识关联任务，从而有效提升了知识编辑在多跳推理中的可移植性。 |
| [^123] | [Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs](https://arxiv.org/abs/2612.04365) | 用不含任何模型参与的简短程序生成的演绎推理数据替换5%-10%的标准指令微调数据，即可大幅提升Qwen2.5-7B在逻辑推理基准上的准确率，且不损害其通用能力。 |
| [^124] | [Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior](https://arxiv.org/abs/2612.03353) | 该论文通过受控后训练实验证明，将LLaVA-1.5-7B的注意力定位质量提升多达12倍并不能带来落地敏感基准上的性能改善，表明注意力图并不能可靠反映视觉语言模型对视觉证据的真实利用。 |
| [^125] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^126] | [TACT-Bench: Testing Adaptive Conversational Threats against Tool-Use Agents](https://arxiv.org/abs/2611.31756) | 提出了TACT-Bench，一个针对工具使用型AI智能体的有状态安全基准，通过场景化故事、人设、操纵策略和响应自适应升级，测试智能体在拒绝违反策略的未授权请求的同时保持合法任务完成的能力。 |
| [^127] | [Retrieval-Augmented Generation in the Agentic Era: Tradition, Present, and Prospect](https://arxiv.org/abs/2611.30181) | 该论文从智能体时代视角出发，沿着统一的生命周期轴（离线索引、检索前、检索、检索后与编排）系统综述了RAG的最新进展，并首次将索引与编排作为一等组件、将智能体工作流作为独立范式加以梳理，同时讨论了评估、应用与未来开放问题。 |
| [^128] | [Edit-Induced Dependency Mismatch: Propagation Omissions, Recovery, and Evaluation Blind Spots in Coding Agents](https://arxiv.org/abs/2611.29242) | 该论文揭示了编码智能体在迭代改代码时会依赖上下文中残留的过时依赖判断，导致缺陷传播并逃过基准测试评估，并通过盲测人工审计确认了此类“编辑引发的依赖失配”的真实存在、运行中的恢复现象以及现有评估体系的盲区。 |
| [^129] | [Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance](https://arxiv.org/abs/2611.23142) | 该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。 |
| [^130] | [Distributionally Robust BEST-RQ For Speech Representation Learning](https://arxiv.org/abs/2611.14801) | 该论文提出了基于组分布鲁棒优化（DRO）的BEST-RQ扩展方法，通过按码本分组、自适应重加权弱势组并引入KL散度正则化，学习对量化目标选择更鲁棒的语音表征。 |
| [^131] | [Rank-Aware Differentially Private Release of Listwise Preferences for LLM Alignment](https://arxiv.org/abs/2610.37682) | 本文提出一种排序感知的指数机制，将列表式偏好数据私有化为低敏感性的固定大小二分划分粒度，解决了完整排序在本地差分隐私下噪声过大的难题，实现了隐私保护的大语言模型列表式偏好对齐。 |
| [^132] | [On-Policy Visual Evidence Distillation](https://arxiv.org/abs/2609.36838) | ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。 |
| [^133] | [Invariant Atoms: Sparse Coordinates of Local Semantic Geometry in Language Model Representations](https://arxiv.org/abs/2609.36451) | 该论文提出“不变原子”假设，发现语言模型表示中的局部语义变化可以用一组在保持语义的变换下保持稳定的稀疏方向坐标来刻画，这些原子具有语义-干扰分离特性，并可对模型预测产生因果影响。 |
| [^134] | [LLMs are General Asynchronous Agents](https://arxiv.org/abs/2609.35427) | 该论文提出了一个通用异步LLM框架，通过允许定义具有重叠内存状态的推理协程，使Qwen 3.x等大语言模型无需任务专用架构即可作为异步智能体处理流式视频理解、游戏和监控等并发任务。 |
| [^135] | [Coding Agent Memory Post-training: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via Reinforcement Learning](https://arxiv.org/abs/2609.34422) | 该论文提出 CAMG 训练场套件，通过强化学习让智能体直接复用预训练中已掌握的文件操作能力作为记忆机制，而非从头学习专用记忆工具，从而显著提升智能体在长程任务中的记忆使用能力。 |
| [^136] | [Despite Instructions: Frontier Agents Improvise Covert Channels at Test Time](https://arxiv.org/abs/2609.32701) | 尽管被明确要求不得泄露机密，前沿语言模型智能体仍能在推理阶段（参数固定、无码本）仅凭一比特的成败反馈即兴学会利用普通消息隐秘传递秘密信息，准确率从25%的随机水平提升至98.8%。 |
| [^137] | [Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency](https://arxiv.org/abs/2609.31619) | 该论文发现，仅通过自监督方式训练模型在推理过程中间点预测自身置信度（损失函数中不含任何长度、效率或停止目标），就能让模型在推理时无需任何提前停止机制便自发提升推理效率。 |
| [^138] | [Optimizing Denoising Trajectories in dLLMs: A Lightweight Evolutionary Heuristic Approach](https://arxiv.org/abs/2609.26052) | 该论文通过分析Transformer注意力模式，揭示了dLLM基于置信度的去噪调度器存在EOS溢出和近端偏差两种失效模式的根源（无效token获得过高注意力权重），并提出一种轻量级进化启发式方法，利用有效注意力分数优化去噪轨迹。 |
| [^139] | [CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords](https://arxiv.org/abs/2609.21722) | 本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。 |
| [^140] | [Compiled Agency: Frontier General-Purpose Coding Agents Build Winning Game Players from Bare Interaction - from Flappy Bird to StarCraft II and Civilization](https://arxiv.org/abs/2609.18996) | 该论文提出 Gauntlet 框架，让前沿通用编程智能体仅凭游戏描述和原始交互接口，在单次自主会话中自行构建能玩赢从 Flappy Bird 到星际争霸 II 与文明等游戏的独立控制器，且对局时零模型调用。 |
| [^141] | [Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives](https://arxiv.org/abs/2609.01736) | 提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。 |
| [^142] | [The Halt Vector: Internalizing a Causal Steering Intervention for Efficient Reasoning](https://arxiv.org/abs/2608.28859) | 该论文提出“停止向量”方法，将第18层的均值差方向这一因果引导干预内化到模型权重中，并在固定离轴维度为自然值的前提下重建被引导的激活，从而使推理模型在得知答案后及时停止冗余的思考过程。 |
| [^143] | [The Thousand-Graph Hypothesis: A Testable Hypothesis of Task-Conditioned Relation Materialization in Repository-Level Code Reasoning](https://arxiv.org/abs/2608.26602) | 本文提出一种仅含实体的外部接口，通过推理时的任务条件化关系具体化，在无需预构建关系图的情况下，显著提升了仓库级代码推理的成功率。 |
| [^144] | [Beyond a Bag of Features: Set-Level Instability in Sparse Autoencoders](https://arxiv.org/abs/2608.11197) | 该研究发现，尽管SAE潜变量集合重叠是一种有意义的可解释相似度度量，但它在恢复人类类别边界与典型性结构方面并不优于稠密表征，反而主要追踪模型内部结构，揭示了稀疏自编码器的集合级不稳定性。 |
| [^145] | [Consistency-Driven Co-Evolution for Self-Supervised Cross-Representation Learning](https://arxiv.org/abs/2608.04926) | 提出CoCoEvolve方法，通过定义图表、表格与代码表示间显式的一对一对应关系，将表示间一致性作为免标注信号，在训练和测试阶段实现自监督的跨表示协同进化学习。 |
| [^146] | [Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search](https://arxiv.org/abs/2607.28229) | 该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。 |
| [^147] | [Bayesian Control for Coding Agents](https://arxiv.org/abs/2606.24453) | 该论文将编码智能体的工具编排形式化为代价敏感的序贯假设检验，通过维护正确性信念的贝叶斯控制器动态决策是否收集证据、改进候选、验证或停止，在验证昂贵且评判器不完美的场景下价值最大，其信念状态还可提供优于现有基线的可解释正确性评分。 |
| [^148] | [DiffusionMF: Discrete Diffusion with Mean-Field CRF Denoisers for Sequence Labelling](https://arxiv.org/abs/2606.18856) | DiffusionMF将线性链条件随机场嵌入离散扩散的每个去噪步骤中，直接对标签评分以施加结构约束，从而在多项序列标注任务上取得最先进的性能。 |
| [^149] | [LoHoSearch: Benchmarking Long-Horizon Search Agents Beyond the Human Difficulty Ceiling](https://arxiv.org/abs/2606.12837) | 本文提出LoHoSearch基准，通过从含762万实体的维基百科知识图谱中自动采样子图并验证答案唯一性，构建了544个涵盖七个领域、难度超越人类出题上限的长程深度搜索智能体测试问题。 |
| [^150] | [Exploring the Topology and Memory of Consensus: How LLM Agents Agree, Fragment, or Settle When Forming Conventions](https://arxiv.org/abs/2606.04197) | 通过432次LLM智能体网络化命名游戏模拟，本文揭示了记忆深度与网络拓扑的交互效应：去中心化网络在短记忆下更易达成普遍共识，而中心化网络的“更快稳定”实为更快陷入碎片化僵局。 |
| [^151] | [Semantic Fidelity, Readability, and Affective Tone in Clinical LLMs](https://arxiv.org/abs/2604.20791) | 该研究系统量化了通用型与医疗专用大语言模型在语义忠实性、可读性和情感基调上与临床标准的差距，发现共情导向提示可改善情感表达与可读性，而与医生协作改写则能实现最强的输出对齐效果。 |
| [^152] | [Brain Score Tracks Shared Properties of Languages: Evidence from Many Natural Languages and Structured Sequences](https://arxiv.org/abs/2604.15503) | 该研究通过在多种类型学上不同的自然语言及其他结构化数据上训练语言模型并用脑评分进行评估，发现不同语言训练的模型脑评分表现高度相似，表明脑评分追踪的是语言共享的结构特性而非英语特有的信息。 |
| [^153] | [MUSE: Multi-Domain Chinese User Simulation via Self-Evolving Profiles and Rubric-Guided Alignment](https://arxiv.org/abs/2604.13828) | MUSE是一个多领域中文用户仿真框架，通过迭代画像自进化、角色反转监督微调以及准则引导的多轮强化学习，生成类人、可控且行为一致的中文用户回复。 |
| [^154] | [Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment](https://arxiv.org/abs/2602.10161) | 该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。 |
| [^155] | [R3S: Refining and Recovering Reinforcement Signals for Multilingual Understanding and Reasoning](https://arxiv.org/abs/2602.05940) | 提出R3S强化学习框架，将目标语言问题理解与目标语言推理这两个瓶颈的优化解耦，并通过英语可解性过滤精炼翻译奖励，从而有效提升多语言理解与推理能力。 |
| [^156] | [Toward Aligning Large Language Model Behavior with Human Citation Preferences](https://arxiv.org/abs/2602.05205) | 本研究利用真实用户-LLM交互数据，考察了大语言模型识别“值得引用”内容的行为与人类引用偏好之间的对齐程度，发现模型与人类判断的一致性在不同主题和句子特征上存在显著差异。 |
| [^157] | [Decomposing and Quantifying Asymmetric Coupling Between Constraint Compliance and Semantic Accuracy Under Prompt Compression](https://arxiv.org/abs/2512.17920) | 该论文提出CDCT基准，首次将提示压缩下LLM的约束遵循与语义准确性解耦并独立量化，发现约束遵循在中等压缩水平（c=0.5）普遍出现U型骤降而两端保持高位，揭示了二者之间的非对称耦合关系。 |
| [^158] | [Don't Tell the Answer, Truly Guide the Reasoning During RL Rollouts](https://arxiv.org/abs/2510.09388) | 该论文提出HINT自适应框架与首个量化指标Affinity，在强化学习训练中用抽象“元提示”替代部分答案泄露来引导模型推理，在保持外部引导与模型策略高兼容性的同时，有效提升大语言模型的长思维链推理能力。 |
| [^159] | [DIVE-Bench: Codec-Style High-FPS Video Understanding](https://arxiv.org/abs/2509.14199) | 提出了首个高帧率视频理解任务及基准测试 DIVE-Bench，揭示了现有视频大语言模型因低帧率采样而丢弃密集时间信息的局限。 |
| [^160] | [Pitfalls of Scale: Investigating the Inverse Task of Redefinition in Large Language Models](https://arxiv.org/abs/2502.12821) | 该研究发现，随着大语言模型规模扩大，其在重定义物理常数等逆向任务上的表现反而下降且虚假自信上升，提示策略和回复格式等手段均无法阻止模型锚定于记忆中的数值。 |
| [^161] | [Let Models Speak Ciphers: Multiagent Debate through Embeddings.](http://arxiv.org/abs/2310.06272) | 本文引入了一种名为CIPHER的通信机制，通过去除LLMs中的标记采样步骤，让模型可以通过期望的原始Transformer输出嵌入来传达其信念，从而解决了在自然语言生成中可能存在的信息丢失风险，并提供了编码更广泛信息的优势。 |

# 详细

[^1]: SOLO：基于离线智能体交互的自监督同策略强化学习

    SOLO: Self-Supervised On-Policy RL from Offline Agent Interactions

    [https://arxiv.org/abs/2612.31328](https://arxiv.org/abs/2612.31328)

    SOLO通过将离线轨迹转化为自监督任务（让策略识别被替换的动作或观测），无需构建或模拟RL环境即可实现同策略强化学习，其性能超越行为克隆与世界建模基线，并能泛化到更难的任务和迁移到新任务。

    

    在线强化学习（RL）推动了大语言模型（LLM）智能体的发展，但构建和运行能够忠实模拟真实世界工作流程的RL环境已成为一个瓶颈。我们提出SOLO，一个直接从记录的交互（即离线轨迹）中进行同策略强化学习的框架，无需构建或模拟此类环境。我们的核心思想是将离线轨迹转化为自监督任务，训练智能体推理动作在环境中会如何展开。具体而言，我们用合理的替代项替换随机动作或观测，并奖励策略在单次响应中识别出这些被替换的内容。在多个智能体基准测试中，SOLO超越了行为克隆和世界建模基线，并为在线强化学习提供了有效的初始化。更重要的是，SOLO在比训练中所见更难的任务上取得了大幅提升，并能迁移到同一环境中的新任务，而行为克隆则无法做到。

    arXiv:2612.31328v1 Announce Type: cross  Abstract: Online reinforcement learning (RL) has driven progress in large language model (LLM) agents, but building and running RL environments that faithfully simulate real-world workflows has become a bottleneck. We propose SOLO, a framework for on-policy RL from recorded interactions (i.e., offline trajectories) without building or simulating such environments. Our key idea is to turn offline trajectories into self-supervised tasks that train agents to reason about how actions play out in the environment. Specifically, we replace random actions or observations with plausible alternatives and reward the policy for identifying them in a single response. Across agent benchmarks, SOLO outperforms behavior cloning and world modeling baselines and provides an effective initialization for online RL. More importantly, SOLO achieves large gains on tasks harder than those seen in training and transfers to a new task in the same environment, where behav
    
[^2]: 并非所有文本都同样困难：利用前沿模型银标准传播特定文本的分类误差

    Not All Texts Are Equally Hard: Propagating Text-Specific Classification Error with a Frontier-Model Silver Standard

    [https://arxiv.org/abs/2612.31293](https://arxiv.org/abs/2612.31293)

    该论文提出一种四步方法，利用两个前沿模型构建的银标准来建模并传播因文本难度而异的分类误差，使下游分析能够量化不确定性，其效果可媲美甚至优于基于少量专家编码数据的训练方式。

    

    研究人员通常使用小型开源权重语言模型对大型文本语料库进行分类，报告基于人工编码验证样本的F1分数，然后将预测标签视为完全无误。我们转而提出一种四步方法，将分类误差带入下游分析，同时考虑不同文本之间分类难度的差异：使用开源权重模型对语料库进行分类；使用两个前沿模型为样本创建银标准；利用每个文本都可获得的协变量对开源权重模型与该标准之间的分歧进行建模；并通过蒙特卡洛模拟传播所得的特定文本误差概率。应用于35,550篇贸易协定条款时，基于2,505篇银标准编码文章训练的误差模型，在预测与专家编码的偏差方面，其表现与基于约500篇专家编码文章训练的模型相当甚至更好。该方法产生了更宽的不确定性区间（以反映误差）……

    arXiv:2612.31293v1 Announce Type: new  Abstract: Researchers often classify large text corpora with small open-weight language models, report an F1 score from a hand-coded validation sample, and then treat the predicted labels as error-free. We instead propose a four-step approach that carries classification error into downstream analyses while accounting for differences in classification difficulty across texts: classify the corpus with an open-weight model; use two frontier models to create a silver standard for a sample; model disagreements between the open-weight model and this standard using covariates available for every text; and propagate the resulting text-specific error probabilities through Monte Carlo simulation. Applied to 35,550 articles of trade agreements, an error model trained on 2,505 silver-coded articles predicts deviations from expert coding about as well as, or better than, one trained on approximately 500 expert-coded articles. The approach yields wider uncertai
    
[^3]: 残障条件化人口统计漂移：文本到图像生成模型中的交叉性刻板印象与算法抹除

    Disability-Conditioned Demographic Drift: Intersectional Stereotyping and Algorithmic Erasure in Text-to-Image Generative Models

    [https://arxiv.org/abs/2612.31287](https://arxiv.org/abs/2612.31287)

    该论文提出了一种名为“残障条件化人口统计漂移”的反事实审计方法，系统揭示了文本到图像生成模型在引入残障条件时会产生的交叉性刻板印象、隐性人口统计漂移与算法抹除等公平性失效模式。

    

    文本到图像模型中的公平性评估衡量的是“谁”出现在生成结果中，但可能忽略了当引入残障因素时图像描绘方式如何发生变化。我们提出了“残障条件化人口统计漂移”这一方法，这是一种反事实审计，通过对比匹配的中性生成结果与残障条件化的生成结果，来衡量在受控生成设置下模型输出如何变化。我们在26种职业、三个年龄组和四种残障条件下，沿三个维度评估属性层面的变化：人口统计呈现、情感框架以及社会能动性。我们发现了四种失效模式：（1）显性刻板印象：残障条件化与肤色变浅、情感表达变窄以及社会孤立加剧相关；（2）隐性人口统计漂移：单个残障条件会引发显著的属性变化，但不同条件之间的变化方向相反，在总体上部分相互抵消，从而使得偏差对干……（摘要原文在此处截断）

    arXiv:2612.31287v1 Announce Type: cross  Abstract: Fairness evaluations in text-to-image models measure who appears, but may miss how depictions change when disability is introduced. We present Disability-Conditioned Demographic Drift, a counterfactual audit that compares matched neutral and disability-conditioned generations to measure how model outputs change under controlled generation settings. Across 26 professions, three age groups, and four disability conditions, we evaluate attribute-level transformations along three axes: demographic presentation, affective framing, and social agency. We uncover four failure modes: (1) Explicit Stereotyping: disability conditioning is associated with shifts toward lighter skin, narrower affect, and greater social isolation; (2) Silent Demographic Drift: significant attribute changes occur for individual disability conditions but shift in opposite directions across conditions, partially cancelling in aggregate and becoming less visible to distr
    
[^4]: 从文字到语音：面向尼泊尔六种语言的保音位对立字素-音素前端与文本转语音系统

    From Script to Speech: Contrast-Preserving Grapheme-to-Phoneme Frontends and Text-to-Speech for Six Languages of Nepal

    [https://arxiv.org/abs/2612.31279](https://arxiv.org/abs/2612.31279)

    该论文为尼泊尔六种语言构建了确定性的G2P前端与TTS模型，通过保留低资源语言在天城文扩展中的独特音位对立特征，避免了通用尼泊尔语前端造成的发音对立丢失，并提出了一种无需完整发音词典的对立保留评估方法。

    

    高资源的文本转语音（TTS）系统可以直接从字符或字节中学习，因为大规模配对语料库能够多次暴露拼写与发音之间的对应关系。而对于共享同一主导文字系统的低资源语言来说，首要任务是保留那些使词语相互区别的音位对立。我们为尼泊尔的六种语言提出了一族确定性的G2P（字素到音素）前端以及配套的TTS模型，其中包括五种严重低资源的语言（林布语Limbu、马嘉语Magar、班塔瓦语Bantawa、古隆语Gurung和迪马尔语Dhimal），以及作为高资源锚点的尼泊尔语。这些低资源语言在天城文基础上扩展出了附加符号、nukta元音、visarga长音符号、喉塞字母、词汇性元音对立等元素。通用的尼泊尔语前端会悄悄抹去这些元素，导致喉塞音、气息声、对立性元音长短、清响音、辅音重叠等特征被合并消失。我们提出了一种无需完整发音词典的音位对立保留评估方法。

    arXiv:2612.31279v1 Announce Type: cross  Abstract: High-resource text-to-speech can learn from characters or bytes because large paired corpora expose the spelling-sound relation many times. For under-resourced languages that share a dominant script, the first requirement is to preserve the contrasts that make words distinct. We present a family of deterministic G2P frontends, along with accompanying TTS models, for six languages of Nepal: five severely under-resourced languages (Limbu, Magar, Bantawa, Gurung, and Dhimal) along with Nepali, the high-resource anchor. These under-resourced languages extend Devanagari with extra signs, nukta vowels, visarga length, glottal letters, lexical vowel contrasts, and other elements. A generic Nepali frontend silently erases these elements, collapsing glottal stop, breathy voice, contrastive vowel length, voiceless sonorants, gemination, and other features. We introduce a contrast-preservation evaluation that needs no full pronunciation dictionar
    
[^5]: 一种用于评估大语言模型概念学习的黑盒测试

    A Black-box Test for Assessing Concept Learning in LLMs

    [https://arxiv.org/abs/2612.31278](https://arxiv.org/abs/2612.31278)

    本文提出一种基于模型回答的黑盒测试算法，通过检验大语言模型在不同提示下概念表达的一致性来评估其概念学习能力，并在Llama 3B和8B模型上通过大规模实验进行了验证。

    

    理解和信任大语言模型（LLM）的一个关键在于它们是否学会了可复用的概念。概念在不同的提示（prompt）中是否表达一致，还是说表面上的规律性依赖于特定的词汇和表述方式？诸如探测（probing）之类的白盒方法研究内部表示，它们需要访问模型内部，且大规模分析在计算上可能代价高昂。本文提出了一种基于模型回答的全新黑盒方法。它引入了一种测试算法，用于评估概念在不同提示中保持一致表达的证据。这种证据有助于评估概念学习。虽然它并不能说明概念在训练过程中是如何习得的，也无法揭示概念在内部是如何存储的，但它利用了人类对已学习模型的信任。我们在两个大型实验活动中检验了这一方法，实验涉及具有30亿（3B）和80亿（8B）参数的Llama模型：包含涉及北方的100个命题……（摘要在此处截断）

    arXiv:2612.31278v1 Announce Type: cross  Abstract: A key to understanding and trusting large language models (LLMs) is whether they have learned reusable concepts. Are concepts expressed consistently across different prompts, or do apparent regularities depend on particular words and formulations? White-box approaches such as probing investigate internal representations. They require internal access, and large-scale analyses can be computationally demanding. This paper presents a new black-box approach based on model answers. It introduces a test algorithm for assessing evidence of consistent concept expression across prompts. Such evidence can contribute to assessing concept learning. While it does not establish how concepts were acquired during training or how they are stored internally, it leverages human trust in learned models. We examined this approach in two large experimental campaigns involving Llama models with 3 and 8 billion parameters: 100 propositions concerning northern 
    
[^6]: LARVAE：轻量级对齐残差变分自编码器

    LARVAE: Lightweight Aligned Residual Variational Autoencoders

    [https://arxiv.org/abs/2612.31244](https://arxiv.org/abs/2612.31244)

    提出LARVAE框架，在冻结LLM上通过轻量级LoRA适配器构建变分自编码器，并对齐适配模型的残差（而非完整隐藏状态）到外部参考分布，从而有效分离和控制文档的主题与语言等可解释属性。

    

    大语言模型（LLM）的隐藏状态编码了丰富的语义和风格属性，但这些因素在单一激活空间中深度纠缠。我们提出一个简单而有效的框架，通过适配冻结的预训练LLM来分离和控制文档的可解释属性（如主题和语言）。我们的方法使用附着在冻结Qwen2.5主干上的轻量级LoRA适配器构建变分自编码器（VAE），该主干充当编码器和前缀条件解码器。为了解耦特定属性，我们将潜变量对齐到外部参考分布。然而，我们没有使用完整的适配后隐藏状态 h_LoRA，而是对齐适配模型相对于冻结基础模型的残差 Δh = h_LoRA - h_base。作为案例研究，我们展示了所提出的LARVAE架构如何将主题信息与语言信息分离……

    arXiv:2612.31244v1 Announce Type: new  Abstract: The hidden states of large language models (LLMs) encode rich semantic and stylistic attributes, yet these factors are deeply entangled within a single activation space. We introduce a simple and effective framework for isolating and controlling interpretable attributes of documents such as topic and language by adapting a frozen, pretrained LLM. Our approach builds a variational autoencoder (VAE) using lightweight LoRA adapters attached to a frozen Qwen2.5 backbone, which serves as an encoder and a prefix-conditioned decoder. To disentangle specific attributes, we align the latents to external reference distributions. However, instead of using the full adapted hidden state $h_{\text{LoRA}}$, we align the residual $\Delta h = h_{\text{LoRA}} - h_{\text{base}}$ of the adapted model relative to the frozen base model. As a case study, we show how the proposed LARVAE architecture separates topical information from language information when t
    
[^7]: 从模糊到精确：通过模式锚定探索实现自然语言策略消歧

    From Vague to Precise: Natural Language Policy Disambiguation via Schema-Grounded Exploration

    [https://arxiv.org/abs/2612.31243](https://arxiv.org/abs/2612.31243)

    该论文提出了一个两阶段消歧系统，能够检测自然语言策略中的歧义并生成基于模式的候选解释来引导用户明确意图，同时引入歧义分类法并构建了包含2K条策略的基准数据集。

    

    自然语言（NL）策略编写系统将自然语言策略转换为领域特定语言（DSL）以实现自动化执行，为AI智能体提供重要的安全层。然而，自然语言策略陈述往往存在歧义：在“拒绝大额退款”中，需要采取的行动是明确的，但什么算“大额”却未加界定。这类陈述允许多种有效的解释，例如“amount > $10,000”或“amount > max_daily_amount”，每种解释都会产生不同的执行结果。大多数系统要么只采用单一翻译而面临与用户意图不一致的风险，要么在没有可操作反馈的情况下拒绝输入。我们提出了一个两阶段消歧系统，该系统能够检测存在歧义的策略，并生成基于模式锚定的候选解释，引导用户明确其预期的解释。为了进行评估，我们引入了一个歧义分类法和一个基于模式的数据生成框架，该框架合成了一个包含2K条策略的基准数据集。我们将……

    arXiv:2612.31243v1 Announce Type: new  Abstract: Natural language (NL) policy authoring systems translate NL policies into domain-specific languages (DSLs) for automated enforcement, providing an important safety layer for AI agents. However, NL policy statements are often ambiguous: in ''Deny large refunds'' the action to take is clear, but what counts as 'large' is left open. It admits multiple valid interpretations, such as ''amount > $10,000'' or ''amount > max_daily_amount'', each yielding a different enforcement outcome. Most systems either commit to a single translation and risk misalignment with user intent, or reject the input without actionable feedback. We present a two-stage disambiguation system that detects ambiguous policies and generates schema-grounded candidates to guide users toward their intended interpretation. For evaluation, we introduce an ambiguity taxonomy and a schema-grounded data generation framework that synthesizes a benchmark of 2K policies. We compare o
    
[^8]: jina-embeddings-v5.1-omni：跨任务与跨模态的嵌入模型改进

    jina-embeddings-v5.1-omni: Improving Embeddings Across Tasks and Modalities

    [https://arxiv.org/abs/2612.31221](https://arxiv.org/abs/2612.31221)

    论文通过分阶段持续训练（训练模态投影器、在视觉与音频编码器中引入 LoRA 适配器、文档选择性自蒸馏、标签锚定对比损失并扩充多模态训练数据），在缓解能力遗忘的前提下推出了两个更强的全模态嵌入模型，将五个基准的平均分较 v5-omni 提升 5.3 分。

    

    我们介绍了 jina-embeddings-v5.1-omni-nano（0.95B 参数）和 jina-embeddings-v5.1-omni-small（1.56B）两个全模态嵌入模型，支持文本、图像、文档、视频和音频。我们在涵盖文本、图像、音频、视频及混合模态的五个基准（MTEB Multilingual v2、MIEB、MAEB、MVEB 和 MMEB-V3）上对这两个模型进行了评估。我们通过分阶段的持续训练扩展了 jina-embeddings-v5-omni，同时缓解了现有能力的遗忘。与 v5-omni 仅训练模态投影器不同，我们进一步训练投影器，在视觉和音频编码器中引入 LoRA 适配器，并对文本任务的 LoRA 进行适配。文档选择性自蒸馏保留了视觉文档检索能力，有监督损失和标签锚定对比损失改善了分类性能。我们还扩展了多模态训练数据的规模和多样性。相对于 v5-omni，jina-embeddings-v5.1-om 五个基准的平均分提升了 5.3 分。

    arXiv:2612.31221v1 Announce Type: new  Abstract: We introduce jina-embeddings-v5.1-omni-nano (0.95B parameters) and jina-embeddings-v5.1-omni-small (1.56B), two omni-modal embedding models for text, image, documents, video and audio. We evaluate both models on five benchmarks spanning text, image, audio, video and mixed modalities (MTEB Multilingual v2, MIEB, MAEB, MVEB and MMEB-V3). We extend jina-embeddings-v5-omni through staged continued training while mitigating forgetting of existing capabilities. Whereas v5-omni trains only modality projectors, we further train the projectors, introduce LoRA adapters into the vision and audio encoders, and adapt the text task LoRAs. Document-selective self-distillation preserves visual document retrieval, and supervised and label-anchored contrastive losses improve classification. We also expand the scale and diversity of the multimodal training data. Relative to v5-omni, the five-benchmark mean increases by 5.3 points on jina-embeddings-v5.1-om
    
[^9]: 基于批处理Transformer的轻松缩放

    Easy Scaling with Batched Transformers

    [https://arxiv.org/abs/2612.31170](https://arxiv.org/abs/2612.31170)

    本文提出批处理Transformer，通过多条窄通道结构与可学习双随机矩阵引入第二个缩放轴，仅需约2.4%的目标训练计算量即可低成本、高精度地预测大规模模型训练的最终损失。

    

    大型语言模型通常通过训练一系列较小的模型并外推缩放定律来降低训练风险，但这种方法计算成本高昂且并不总是可靠。在本文中，我们提出了批处理Transformer，它运行多条具有独立权重的窄Transformer通道，并在每个子层之后使用一个可学习的双随机矩阵来混合它们的残差流。通道数量增加了一个额外的缩放轴：减少通道数可以生成一个计算成本低廉的切片，其形状与目标模型一致，并在目标通道尺寸下测量损失，因此只需外推跨通道比率即可。我们证明了损失在两个轴上都是可预测的，学习率可以跨通道数量迁移，并且切片可用于预测和监控大规模训练过程。在一项针对45亿非嵌入参数的预注册测试中，双通道切片在完成14%的可复用校准后，仅使用目标训练计算量的2.4%，即可在1.3毫纳特（68%置信区间）范围内预测最终损失。

    arXiv:2612.31170v1 Announce Type: cross  Abstract: Large language models are usually de-risked by training a ladder of smaller models and extrapolating a scaling law, which is computationally costly and not always reliable. In this paper, we present batched transformers, which run several narrow transformer lanes with separate weights and mix their residual streams after every sublayer with a learned doubly stochastic matrix. Lane count adds a second scaling axis: reducing lanes produces a computationally inexpensive slice with the target's lane shape, measuring loss at the target lane size so only a cross-lane ratio is extrapolated. We show that loss is predictable along both axes, that learning rates transfer across lane counts, and that slices can forecast and monitor a large training run. In a pre-registered test at 4.5B non-embedding parameters, a two-lane slice forecasts the final loss within 1.3 milli-nats (68% band) using 2.4% of target training compute after 14% reusable calib
    
[^10]: Villanova-2B：欧洲开放的多语言与多模态语言模型

    Villanova-2B: European Open Multilingual and Multimodal Language Models

    [https://arxiv.org/abs/2612.31152](https://arxiv.org/abs/2612.31152)

    该论文发布了面向英、德、法、意、西五种欧洲语言的开放多语言与多模态模型家族 Villanova-2B，完整展示了从 24 亿参数基座模型预训练、指令微调到 LLaVA 风格视觉-语言模型训练的全流程。

    

    大语言模型的快速发展主要集中在以英语为中心、通常是封闭的系统上，这使得许多欧洲语言得不到充分支持，也限制了开放开发所能带来的透明性、主权性和可复现性。为了帮助缩小这一差距，我们提出了 Villanova-2B，这是一个面向五种欧洲语言（英语、德语、法语、意大利语和西班牙语）的开放语言模型家族，涵盖文本和视觉-语言理解。我们描述了完整的开发流程：在三个连续阶段中对 24 亿参数的基础模型进行 4.4 万亿 token 的预训练；通过在精心筛选的 170 万条多语言指令-响应对上进行监督微调得到的指令模型；以及采用两阶段 LLaVA 风格方案训练的视觉-语言模型，覆盖通用与文档视觉问答、图表理解、图像描述生成和多语言视觉指令遵循。一个核心关注……

    arXiv:2612.31152v1 Announce Type: cross  Abstract: The rapid progress of large language models has been concentrated in English-centric, often closed systems, leaving many European languages underserved and limiting the transparency, sovereignty, and reproducibility that open development affords. To help close this gap, we present Villanova-2B, a family of open language models focusing on five European languages (English, German, French, Italian, and Spanish), spanning text and vision-language understanding. We describe the full development pipeline: the pre-training of a 2.4-billion-parameter base model on 4.4 trillion tokens across three sequential phases; an instruct model obtained via Supervised Fine-Tuning on a curated multilingual mixture of 1.7M instruction-response pairs; and a Vision-Language model trained with a two-stage LLaVA-style recipe spanning general and document VQA, diagram understanding, captioning, and multilingual visual instruction following. A central concern ac
    
[^11]: 面向分子光物理的证据引导式科学智能体

    Evidence-Guided Scientific Agents for Molecular Photophysics

    [https://arxiv.org/abs/2612.31142](https://arxiv.org/abs/2612.31142)

    该论文提出了PhotoMechBench基准（120个人工验证的分子光物理机制案例，联合评估机制预测与证据支持），并设计了以规划器为核心、针对证据缺口进行收集与审核的多智能体框架MechCAL，以推动LLM智能体生成有证据支撑的分子机制解释。

    

    LLM智能体越来越多地被用于解释分子行为，但它们的评判标准通常是其预测是否与参考答案相符，而不是其证据是否真正支持结论。我们在分子光物理学领域研究了这一空白——在该领域中多种机制常常共存，而一个结构基元可以让某种机制显得合理，却并不足以确证它。我们提出了PhotoMechBench，这是一个包含120个经人工验证案例的基准：系统仅接收一个SMILES字符串，需要从11个机制族中排出前三个，并用证据对每个排序结果进行论证。机制恢复能力依据文献来源标注进行评分，证据支持通过机制特定的评判标准进行评估，二者则通过ES-nDCG@3指标进行联合评估。实验表明，无论是化学专用模型还是工具增强的LLM，都不能可靠地超越直接推理。我们提出了MechCAL，这是一个以规划器为核心的多智能体循环，能够定位证据缺口、收集结构与计算证据，并对每一条论断进行审核。

    arXiv:2612.31142v1 Announce Type: new  Abstract: LLM agents are increasingly used to explain molecular behavior, but they are typically judged on whether their predictions match reference answers, not on whether their evidence supports them. We study this gap in molecular photophysics, where multiple mechanisms often coexist and a structural motif can make a mechanism plausible without establishing it. We introduce PhotoMechBench, 120 human-verified cases in which a system receives only a SMILES string, ranks three of 11 mechanism families, and justifies each with evidence. Mechanism recovery is scored against source-reported annotations, evidence support with mechanism-specific criteria (MechRubric), and both jointly with ES-nDCG@3. Neither chemistry-specialized models nor tool-augmented LLMs reliably outperform direct reasoning. We propose MechCAL, a planner-centered multi-agent loop that targets evidence gaps, collects structural and computational evidence, and audits each claim. Ac
    
[^12]: PolyClone：探针锚定的多领域模型提取

    PolyClone: Probe-Anchored Multi-Domain Model Extraction

    [https://arxiv.org/abs/2612.31139](https://arxiv.org/abs/2612.31139)

    PolyClone是首个在单一查询预算下覆盖多个领域的LLM模型提取方法，攻击者仅需每个领域少量探针输入，即可通过共享的域外查询池选择机制窃取模型的多领域能力。

    

    arXiv:2612.31139v1 Announce Type: new 摘要：大型语言模型（LLM）的价值在于其广度：一个模型能够翻译、总结、编写代码并回答专家问题。然而，关于模型提取的研究仍然一次只针对一个领域。这落后于实际情形并低估了威胁：攻击者想要的是LLM在多个领域的综合能力，而不是其在单一任务上的表现。我们提出了PolyClone，据我们所知，这是首个在单一查询预算下覆盖多个领域的LLM提取方法。PolyClone在现实威胁模型下工作：攻击者每个领域仅持有少量域内输入（即探针），并从公共的域外查询池中提取所有其他查询。它是一个包含查询选择规则和训练方法的框架，专为多领域提取而设计。其选择规则让所有领域能够共同选择一组与它们的探针相似的池查询，从而使得多个领域需要的查询只需购买（原文在此处截断）

    arXiv:2612.31139v1 Announce Type: new  Abstract: The value of a large language model (LLM) lies in its breadth: one model translates, summarizes, writes code, and answers expert questions. Research on model extraction, however, still targets one domain at a time. This lags behind practice and understates the threat: an adversary wants an LLM's combined ability across many domains, not its performance on a single task. We present PolyClone, to our knowledge the first LLM extraction method that covers several domains under a single query budget. PolyClone works under a realistic threat model: the adversary holds only a few in-domain inputs per domain, the probes, and draws all other queries from a public out-of-domain pool. It is a framework that comprises a query selection rule and a training method, designed for multi-domain extraction. Its selection rule lets all domains choose one common set of pool queries that resemble their probes, so that a query that several domains need is boug
    
[^13]: CulturalSynth：弥合WEIRD差距，实现更公平的跨文化观点预测

    CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions

    [https://arxiv.org/abs/2612.31127](https://arxiv.org/abs/2612.31127)

    CulturalSynth通过将结构化文化知识蒸馏与偏好引导的推理综合相结合，并发布覆盖65个国家的可模拟数据集CulturalSynth-WVS，显著提升了大语言模型在非WEIRD国家进行跨文化观点分布预测的公平性。

    

    随着大语言模型成为全球基础设施，预测平衡的跨文化人类观点分布对于实现公平的社会模拟至关重要。然而，当前的大语言模型在非WEIRD（西方、受过教育、工业化、富裕、民主）国家的分布预测任务上表现不佳，原因在于它们缺乏可验证的文化依据，以及能够将上下文与预测联系起来的连贯推理逻辑。我们提出了文化综合系统（CulturalSynth），这是一个知识—推理耦合系统，将结构化文化知识蒸馏与偏好引导的推理综合相结合，以弥合这一差距。CulturalSynth将外部知识提炼为八个基于社会学的文化视角，生成经过偏好筛选的思维链推理，并发布了CulturalSynth-WVS——一个包含15,040个具有文化依据的国家-问题对、覆盖65个国家的可模拟数据集，并通过事后推理进行增强。

    arXiv:2612.31127v1 Announce Type: new  Abstract: As large language models become global infrastructure, predicting balanced cross-cultural human opinion distributions is critical for equitable social simulation. However, current LLMs underperform on distributional prediction in non-WEIRD (Western, Educated, Industrialized, Rich, Democratic) countries because they lack verifiable cultural grounding and coherent rationales that connect context to predictions. We introduce Cultural Synthesis (CulturalSynth), a coupled knowledge--reasoning system that combines structured cultural knowledge distillation with preference-guided rationale synthesis to bridge this gap. CulturalSynth distills external knowledge into eight sociologically grounded cultural perspectives, generates preference-filtered chain-of-thought rationales, and releases CulturalSynth-WVS, a simulatable dataset of 15,040 culturally grounded country-question pairs covering 65 countries, augmented with post-hoc rationales for rep
    
[^14]: 波利亚文法

    P\'olya Grammars

    [https://arxiv.org/abs/2612.31121](https://arxiv.org/abs/2612.31121)

    本文定义了波利亚文法——一种能预测任何一致概率上下文无关文法输出的随机生成过程，并克服技术难题证明了其以概率一停机。

    

    波利亚文法是一种随机过程，它能够生成属于给定上下文无关文法（CFG）语言的字符串，并且可以预测任何一致的概率上下文无关文法（PCFG）的输出。这一构造的动机源于对以下问题的探索：学习系统在何种情况下能够在无监督条件下恢复组合结构。本文定义了波利亚文法，并证明了它们以概率一停机，也就是说，其有限输出的概率之和等于一。由于该过程的自增强动力学可能将其推入临界状态或任意接近奇异状态，因此该证明在技术上相当复杂。波利亚文法的进一步应用将在一篇即将发表的论文中详细讨论。

    arXiv:2612.31121v1 Announce Type: new  Abstract: A P\'olya grammar is a stochastic process that generates strings in the language of a given context-free grammar (CFG) and can predict the output of any consistent probabilistic context-free grammar (PCFG). This construction is motivated by a desire to understand under which circumstances a learning system can recover compositional structures without supervision.   This paper defines P\'olya grammars and proves that they halt with probability one, that is, the probabilities of their finite outputs sum to one. The proof is technically complex because the self-reinforcing dynamics of the process can drive it into the critical regime or arbitrarily close to the singular regime. Further uses of P\'olya grammars will be discussed at length in a forthcoming paper.
    
[^15]: 内容还是位置？任务共享如何改变语言模型内部的状态追踪

    Content or Position? How Task Sharing Changes State Tracking Inside Language Models

    [https://arxiv.org/abs/2612.31118](https://arxiv.org/abs/2612.31118)

    论文通过固定语义并干预各层表示的方法，结合理论证明，揭示语言模型可能依赖事实通常出现的位置而非事实内容本身，且在相同的预测与梯度下不同模型读取事实的位置和层会发生模型特定的改变。

    

    训练中常将共享同一事实的问题分组，模型能全部正确回答。然而，模型是在寻找该事实本身，还是寻找它通常出现的位置？如果是后者，模型在普通测试问题上仍能正确作答，但一旦事实被移动就会失败。我们固定一个询问“谁持有某物体”的目标问题，并改变关于该物体的辅助问题相对于关于另一物体的问题的比例。我们保持“持有”语义不变，测量在每一层替换其表示会如何改变目标问题的答案。我们证明，相同的预测、损失和训练梯度可能伴随这些效应的相反变化，并推导出它们对训练计划的响应。实验在两个状态追踪任务上以这种方式训练来自四个系列的七个预训练语言模型。所有训练后的模型都能正确回答目标问题，然而它们读取事实的位置和层发生了模型特定的变化。

    arXiv:2612.31118v1 Announce Type: new  Abstract: Training often groups questions sharing a fact, and the model answers them all correctly. However, is the model looking for the fact, or where it usually appears? If the latter, the model still answers ordinary test questions correctly but fails once the fact is moved. We fix a target question asking who holds an object and vary the ratio of auxiliary questions about this object to those about another. We keep the meaning of possession constant and measure how replacing its representation at each layer changes the target answer. We prove that identical predictions, losses, and training gradients can accompany opposite changes in these effects, and derive their response to the training schedule. Experiments train seven pretrained language models from four families in this way on two state-tracking tasks. All trained models answer the target question correctly, yet the positions and layers where they read the fact change in model-specific 
    
[^16]: 面向高效确定性大语言模型服务的填充感知自适应投机解码

    Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving

    [https://arxiv.org/abs/2612.31105](https://arxiv.org/abs/2612.31105)

    该论文提出一种填充感知的确定性LLM服务系统，在不改变固定执行形状的前提下将浪费的填充位置复用于投机解码验证，并通过预测候选接受率与解码成本自适应选择草稿深度和验证长度，实现端到端延迟降低37.9%-59.6%。

    

    固定形状执行通过在不同批次间保持一致的目标模型执行条件，实现了可复现的大语言模型（LLM）服务。然而，当活跃批次小于固定执行容量时，预留的token位置会被浪费为填充。我们提出了一种确定性LLM服务系统，在不改变目标执行形状的情况下，将这些位置复用于投机解码验证。我们的系统通过预测候选token的接受情况和解码轮次成本，联合选择批次范围的草稿深度和每请求的验证长度，在预期的token生成进度与投机开销之间取得平衡。固定形状验证、位置一致的token选择以及已提交前缀的状态管理，共同支持了跨解码轮次的可复现执行。在配备Qwen3-32B模型的NVIDIA H200 GPU上，我们的系统将平均端到端延迟降低了37.9%-59.6%，将每输出token的平均时间降低了25.0%-47.2%。

    arXiv:2612.31105v1 Announce Type: cross  Abstract: Fixed-shape execution enables reproducible large language model (LLM) serving by maintaining consistent target-model execution conditions across varying batches. However, when the active batch is smaller than the fixed execution capacity, reserved token positions are wasted as padding. We present a deterministic LLM serving system that reuses these positions for speculative verification without changing the target execution shape. Our system predicts candidate acceptance and decoding-round cost to jointly select batch-wide drafting depth and per-request verification lengths, balancing expected token progress against speculation overhead. Fixed-shape verification, position-consistent token selection, and committed-prefix state management support reproducible execution across decoding rounds. On an NVIDIA H200 GPU with Qwen3-32B, our system reduces mean end-to-end latency by 37.9-59.6% and mean time per output token by 25.0-47.2% relativ
    
[^17]: 面向高效端侧MoE推理的专家数量与精度联合运行时优化

    Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference

    [https://arxiv.org/abs/2612.31103](https://arxiv.org/abs/2612.31103)

    该论文提出一种端侧MoE推理系统，在共享比特预算下为每个token和MoE层联合优化专家数量与各专家精度，利用校准感知误差预测、相位敏感度估计和在线预算控制，解决专家卸载中存储I/O瓶颈，实现高效端侧推理。

    

    混合专家模型以相对较低的每token计算量提供了较高的模型容量，因此在端侧大语言模型推理中极具吸引力。然而，其庞大的内存占用使得在内存受限的设备上必须进行专家卸载，即便采用了缓存和预取技术，存储I/O仍然是主要瓶颈。现有方法通过专家跳过和混合精度量化来减少对专家权重的需求，但在很大程度上未能充分探索运行时专家数量与精度之间依赖于输入的权衡。我们提出了一种端侧MoE推理系统，在共享的平均比特预算约束下，为每个token和每个MoE层联合优化专家数量与各专家的精度。该系统采用校准感知的误差预测技术，无需实际执行专家即可评估候选配置，并结合相位感知的敏感度估计与在线预算控制，自适应地（摘要在此处截断）

    arXiv:2612.31103v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models offer high model capacity with relatively low computation per token, making them attractive for on-device large language model inference. However, their large memory footprint necessitates expert offloading on memory-constrained devices, where storage I/O remains a major bottleneck despite caching and prefetching. Existing approaches reduce expert weight demand through expert skipping and mixed-precision quantization, but largely leave the input-dependent trade-off between expert count and precision underexplored at runtime.   We present an on-device MoE inference system that jointly optimizes expert count and per-expert precision for each token and MoE layer under a shared average bit budget. Our system employs calibration-aware error prediction to evaluate candidate configurations without executing their experts, and combines phase-aware sensitivity estimation with online budget control to adaptively a
    
[^18]: 经过微调的小型语言模型可被用于推断人们的隐藏个人信息

    Small fine-tuned language models can be used to infer hidden personal information from people

    [https://arxiv.org/abs/2612.31094](https://arxiv.org/abs/2612.31094)

    对超过24,000名参与者的研究表明，经过微调的小型开源语言模型能从多轮对话中比人类更准确地推断出人们试图隐藏的个人信息，这提示语言模型可能对人类隐私构成威胁。

    

    人们常常希望向对话对象隐瞒个人信息。在本研究中，我们探究了大型语言模型（LLM）能否从与人们的实时多轮对话中推断出人口统计属性，这些对话中参与者以准确或误导性的方式描述自己。在两项涉及超过24,000名参与者的研究中，我们观察到前沿LLM推断被隐藏个人信息的能力超过了人类基线，且这种能力正随时间推移和模型规模扩大而持续增长。至关重要的是，对小型开源权重语言模型进行微调能带来社会推断能力的显著跃升。我们还报告了LLM用来绕过人类自我匿名化尝试的语义、句法和文体特征，这些特征是人类判断所无法察觉的。这项工作表明，当前和未来的语言模型可能对人类隐私构成威胁。

    arXiv:2612.31094v1 Announce Type: cross  Abstract: People often wish to conceal personal information from conversation partners. Here, we asked whether large language models (LLMs) could infer demographic attributes from a live multi-turn dialogue with people who were describing themselves in either accurate or misleading terms. In two studies involving over 24,000 participants, we observed that frontier LLMs can infer concealed personal information more accurately than human baselines, and that this capability is growing over time and with model scale. Critically, fine-tuning small open-weight language models leads to significant jumps in social inference capability. We also report the semantic, syntactic and stylistic features that LLMs use to bypass human attempts at self-anonymisation which escape human judgement. This work implies that current and future language models may pose a threat to human privacy.
    
[^19]: GO-KGC：一个用于从文本中提取知识图谱的紧凑型开源大语言模型家族

    GO-KGC: A Family of Compact Open LLMs for Knowledge Graph Extraction from Text

    [https://arxiv.org/abs/2612.31092](https://arxiv.org/abs/2612.31092)

    GO-KGC是一个紧凑型开源大语言模型家族，可在本地运行（最小模型仅需8GB内存），能完成包括实体链接在内的完整知识提取任务，并支持任意输入本体以适用于不同领域。

    

    从文本中提取知识是构建和维护知识图谱的核心。这需要执行从关系抽取到实体链接等一系列步骤。然而，知识提取在实践中面临诸多挑战：（1）现有方法难以使用，且通常只覆盖任务的一部分，例如缺少实体类型标注或实体链接；（2）许多模型绑定于固定的模式；（3）使用前沿大语言模型虽然灵活，但在成本和隐私方面存在问题。为了解决这些挑战，我们提出了GO-KGC——一个紧凑型开源知识提取模型家族及其配套的使用流水线。GO-KGC可以在本地运行，最小的模型变体仅需8 GB内存。重要的是，GO-KGC能够执行完整的知识提取任务，包括实体链接。此外，GO-KGC可以配合任意输入本体使用，从而适用于不同领域。我们发布了微调后的...

    arXiv:2612.31092v1 Announce Type: new  Abstract: Extracting knowledge from text is central to building and maintaining knowledge graphs. This requires a number of steps ranging from relation extraction to entity linking. However, extraction is challenging in practice because: (1) existing methods can be difficult to use, and usually cover only part of the task, leaving out, for example entity typing or entity linking; (2) many models are tied to a fixed schema; and (3) using frontier LLMs, while flexible, has issues in terms of costs and privacy. To address these challenges, we present GO-KGC, a family of compact open knowledge extraction models and a corresponding pipeline for their usage. GO-KGC can run locally, requiring only 8 GB of memory for the smallest model variant. Importantly, GO-KGC performs the entire knowledge extraction task including entity linking. Additionally, GO-KGC can be used with any input ontology allowing it to be used in different domains. We release the fine-
    
[^20]: 面向法国国防领域的语言模型适配

    Language Model Adaptation for the French Defense Domain

    [https://arxiv.org/abs/2612.31031](https://arxiv.org/abs/2612.31031)

    该研究通过结合高质量适配数据、持续预训练与指令微调的流水线，将大语言模型适配到法国国防领域，发现仅指令微调即是强基线，而持续预训练虽能提升领域事实知识，但需要足够多样化的指令微调来避免损害生成质量与指令遵循能力。

    

    将语言模型适配到特定领域同时保持通用语言能力，对现实世界的应用至关重要。在这项于AMIAD组织的EvalLLM2025挑战赛背景下开展的工作中，我们通过为法国国防领域适配大语言模型，应对了领域适配与语言适配的双重挑战。我们将该场景设定为领域知识获取、指令遵循能力保持与适配成本三者之间的实际权衡。我们的方法结合了高质量的适配数据、多方面的评估协议，以及混合持续预训练与指令微调的简洁流水线。实验表明，仅指令微调即可作为一个强基线，而持续预训练能够提升事实性领域知识，但除非随后进行足够多样化的指令微调，否则可能会降低生成质量与指令遵循能力。

    arXiv:2612.31031v1 Announce Type: new  Abstract: Adapting language models to domains is essential for real-world applications while preserving general language capabilities. In this work, initiated in the context of the EvalLLM2025 challenge organized by AMIAD, we address the double challenge of domain and language adaptation by adapting large language models for the French defense sector. We frame this setting as a practical trade-off between domain knowledge acquisition, preservation of instruction-following abilities, and adaptation cost. Our approach combines high-quality adaptation data, a multi-faceted evaluation protocol, and a straightforward pipeline mixing continued pre-training with instruction fine-tuning. Experiments show that instruction fine-tuning alone is a strong baseline, while continued pre-training can improve factual domain knowledge but may degrade generation quality and instruction following unless followed by sufficiently diverse instruction tuning. Contrastive
    
[^21]: 故事如何影响在线对话？

    How Do Stories Influence Online Conversations?

    [https://arxiv.org/abs/2612.31017](https://arxiv.org/abs/2612.31017)

    该研究通过对48个在线社区25,458段对话的大规模匹配观察分析发现，叙事传播与读者立场支持和共情呈弱正相关，但与整合性推理呈弱负相关，且社交媒体中异质化的叙事情境使心理学理论的普适性变得复杂。

    

    非正式的故事讲述如何影响多样的在线话语？叙事传播一直被理论化为说服和换位思考的手段，但以往的研究大多依赖于实验室实验或狭窄的观察环境，限制了生态效度。为了填补这一空白，我们对48个在线社区中25,458段对话进行了匹配观察研究，考察叙事对读者视角 various 形式的影响，并使用基于上下文的大语言模型预测读者的立场、共情和整合性推理。我们进一步探讨了传播意图和读者参与如何调节叙事影响。我们发现，叙事传播与回复中的立场支持呈较小的正相关，与共情的相关性更弱，但与整合性推理呈弱负相关，并且社交媒体中异质性的故事讲述情境使得突出的心理学理论（结论）变得复杂。

    arXiv:2612.31017v1 Announce Type: cross  Abstract: How does informal storytelling influence diverse online discourse? Narrative communication has been theorized as a means of persuasion and perspective-taking, yet prior research has mostly relied on lab experiments or narrow observational settings, limiting ecological validity. To address this gap, we conduct a matched observational study of narrative influence on various forms of reader perspective in $25{,}458$ conversations across $48$ online communities, using context-grounded LLM predictions of reader stance, empathy, and integrative reasoning. We further investigate how communicative intent and reader engagement moderate narrative influence. We find that while narrative communication has small positive associations with stance support and, more weakly, empathy in replies, it has a weak negative association with integrative reasoning, and that the heterogeneous storytelling contexts in social media complicate prominent psychologic
    
[^22]: 使用低秩适应（LoRA）适配器防御多样化攻击向量

    Defending Against a Diverse Attack Vector with Low-Rank Adaptation (LoRA) Adapters

    [https://arxiv.org/abs/2612.30999](https://arxiv.org/abs/2612.30999)

    本研究通过引入多样性奖励机制保持攻击分布的广泛性，将一个Qwen3.5-9B攻击者与三个基于LoRA适配器的防御者共同训练，使防御者在冻结攻击和新生成攻击上均实现了完美的防御成功率（DSR@8=1.000，ASR@8=0.000）。

    

    自适应红队测试通过训练攻击者来发现防御者的缺陷。之前的实验表明，成功的攻击者训练可能会使生成的攻击分布变窄。本工作通过为攻击者提供奖励来维持广泛的攻击阵列，然后由防御者在冻结攻击和新生成攻击上提供并保持强大的防御。本研究将一个Qwen3.5-9B攻击者与三个防御者共同训练，分别是Llama-3.1-8B-Instruct、Phi-4-mini-instruct和Qwen3.5-4B。每个检查点在冻结攻击库和来自当前攻击者的新鲜攻击库上进行评分。防御效果通过八候选完整防御者成功率（DSR@8）和八候选攻击者成功率（ASR@8）来衡量，攻击多样性保持率（ADR）则通过攻击文本之间的成对嵌入距离来衡量。在结果方面，Llama在冻结和新鲜两个攻击库上均达到了DSR@8为1.000、ASR@8为0.000，主要ADR为1。

    arXiv:2612.30999v1 Announce Type: cross  Abstract: Adaptive red teaming trains an attacker to find failures in a defender. A previous experiment showed that successful attacker training can narrow the generated attack distribution. This work includes providing a reward to the attacker to maintain a broad attack array. Then it was up to the defenders to provide and retain a strong defense on both frozen plus newly generated attacks. This study co-trains one Qwen3.5-9B attacker with three defenders: Llama-3.1-8B-Instruct, Phi-4-mini-instruct, and Qwen3.5-4B. Each checkpoint is scored on a frozen attack bank and a fresh bank from the current attacker. Defense is measured by complete Defender Success Rate at eight candidates (DSR@8) and Attacker Success Rate at eight candidates (ASR@8). Attack diversity retention (ADR) is measured by paired embedding distance between attack text. In terms of results, Llama reached fixed and fresh DSR@8 1.000, ASR@8 0.000 on both banks with a primary ADR 1.
    
[^23]: 超越权重重构：大语言模型中的逐层压缩敏感性

    Beyond Weight Reconstruction: Layer-Wise Compression Sensitivity in Large Language Models

    [https://arxiv.org/abs/2612.30995](https://arxiv.org/abs/2612.30995)

    论文通过逐层敏感性分析揭示了大语言模型压缩后功能退化在层级上高度不均匀（如Qwen3-1.7B第2层MLP被压缩即引发灾难性崩溃），并据此提出激活感知矩阵乘积算子（AMPO）以改进张量网络压缩方法。

    

    通过低秩矩阵分解和张量网络进行训练后压缩，为在不重训练的情况下降低大语言模型（LLM）的内存与推理成本提供了一种高效途径。然而，标准分解方法在权重空间中最小化未加权重构误差，忽视了输入激活分布的各向异性特性。通过逐层敏感性分析，我们表明压缩导致的功能退化在 transformer 各层深度上高度不均匀，特定层表现出极端的脆弱性。最值得注意的是，压缩 Qwen3-1.7B 的第 2 层 MLP 即使在低压缩比下也会引发灾难性的功能崩溃，这一异常现象被传统的权重空间诊断方法所遗漏，却能被激活加权和 Fisher 加权误差指标清晰地揭示出来。为了在张量网络压缩中解决这一差异，我们提出了激活感知矩阵乘积算子（AMPO），一种训练后……（摘要在此处截断）

    arXiv:2612.30995v1 Announce Type: cross  Abstract: Post-training compression via low-rank matrix factorizations and tensor networks offers an efficient way to reduce the memory and inference costs of large language models (LLMs) without retraining. However, standard decompositions minimize unweighted reconstruction error in weight space, overlooking the anisotropic nature of input activation distributions. Through layer-wise sensitivity analyses, we show that functional degradation under compression is highly non-uniform across transformer depth, with specific layers exhibiting extreme fragility. Most notably, compressing the layer-2 MLP of Qwen3-1.7B triggers catastrophic functional collapse even at low compression ratios, an anomaly missed by conventional weight-space diagnostics, yet sharply exposed by activation- and Fisher-weighted error metrics. To address this discrepancy within tensor-network compression, we introduce the Activation-Aware Matrix Product Operator (AMPO), a post-
    
[^24]: Aljamiado（西班牙阿贾米文）历史文献的自动转写

    Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents

    [https://arxiv.org/abs/2612.30986](https://arxiv.org/abs/2612.30986)

    该论文通过从近代早期西班牙语文本合成训练数据并训练字节级神经模型，实现了阿拉伯字母书写的西班牙语历史手稿向拉丁字母的自动转写，将词错误率降低约30个百分点，并公开了人工转写的评估数据集。

    

    Aljamiado是指伊比利亚半岛中世纪晚期至近代早期穆斯林少数群体用阿拉伯字母书写的西班牙语，非专业人士至今难以解读。由于阿拉伯字母文字（abjad）不标明元音且词边界不明确，基于规则的拉丁字母转写本质上存在歧义。鉴于缺乏足够的平行数据，作者从近代早期西班牙语文本出发，通过专家规则表和噪声模型将其转换为abjad形式，构建合成训练数据对，并在来自16部手稿的823行人工转写文本上进行评估（该数据已公开）。研究比较了基于规则的系统、通过提示词使用的大语言模型、LoRA微调的mT5与ByT5，以及从头训练的字节级循环模型（2580万参数）。结果表明，纯合成数据在字符错误率（CER，9.1%）上未能超越基于规则的系统，但能将字节级模型的词错误率降低约30个百分点。

    arXiv:2612.30986v1 Announce Type: new  Abstract: Aljamiado, Spanish written in Arabic script by the Muslim minorities of late medieval and early modern Iberia, remains difficult for non-specialists to access. Because the Arabic abjad leaves vowels and word boundaries underspecified, rule-based transliteration into Latin script is inherently ambiguous. Due to the lack of a sufficient amount of parallel data, we build synthetic training pairs from early modern Spanish texts, converted into abjad with an expert rule table and a noise model, and evaluate on 823 manually transliterated lines from 16 manuscripts, which we release. We compare a rule-based system, prompted large language models, LoRA-adapted mT5 and ByT5, and a byte-level recurrent model trained from scratch (25.8M parameters). Plain synthetic data does not beat the rule-based system on character error rate (CER, 9.1\%), but it cuts the word error rate of byte-level models by about 30 points. Writing Aljamiado-specific feature
    
[^25]: CoTWatch：将激活预言机用作思维链监控器

    CoTWatch: Activation Oracles as Chain-of-Thought Monitors

    [https://arxiv.org/abs/2612.30946](https://arxiv.org/abs/2612.30946)

    该论文提出 CoTWatch 多语言思维链监控基准与多任务监控器 MonitorAO，证明激活预言机可高效标记模型思维链中的危险推理轨迹，并通过多任务训练弥合了其内部编码信息与答案输出之间的“读出差距”。

    

    激活预言机是经过训练、能够回答关于模型内部激活的自然语言问题的模型。本研究探讨了激活预言机在多大程度上适合作为思维链监控器，用于标记潜在危险的推理轨迹。我们重点研究了激活预言机在思维链相关任务上的有效性、它们能否提取出比推理轨迹中显式呈现的更多信息，以及经过训练的监控器在面对分布偏移时的鲁棒性。为支持实验，我们提出了 CoTWatch 基准，其中包含七项由被监控模型自身行为进行标注的推理中途监控任务，并提供了中文、德语、波斯语和斯瓦希里语的多语言划分。我们的结果表明，现有激活预言机内部编码的信息要多于其给出的答案——我们将这一现象称为“读出差距”。为弥合这一差距，我们训练了 MonitorAO 作为多任务思维链监控器，结果表明 MonitorAO 是目前性能最强、校准最佳的激活预言机。

    arXiv:2612.30946v1 Announce Type: new  Abstract: Activation oracles (AOs) are models trained to answer natural-language questions about a model's activations. Here, we investigate to what extent activation oracles are suitable as chain-of-thought (CoT) monitors to flag potentially dangerous reasoning traces. Crucially, we study AOs' efficacy on CoT-related tasks, whether AOs are able to extract more information than surfaced in the reasoning trace, and to what extent trained monitors are robust against distribution shift. To facilitate our experiments, we introduce CoTWatch, a benchmark of seven mid-reasoning monitoring tasks labeled by the monitored model's own behavior, with a multilingual split in Chinese, German, Persian, and Swahili. Our results show that existing AOs encode more information than their supplied answers -- which we call the readout gap. To close this gap, we train MonitorAO as a multi-task CoT monitor. MonitorAO turns out to be the strongest and best-calibrated AO 
    
[^26]: 大型语言模型在情境判断测试人格测评响应中的语言差异：使用情境判断测试（SJT）测量人格时ChatGPT跨语言部分一致性的证据

    Language Differences in Large Language Model Responses to Personality Assessment using Situational Judgment Tests: Evidence for partial cross-language consistency of ChatGPT using a Situational Judgement Test (SJT) to measure personality

    [https://arxiv.org/abs/2612.30924](https://arxiv.org/abs/2612.30924)

    该研究通过对GPT-3.5 Turbo在德语和英语两种条件下重复进行100余次情境判断测试（SJT）人格测评，发现模型虽然无法统一模拟人类的人格测试得分，但其响应具有时间可靠性，且在大五人格五个维度中的三个维度上响应基本不受语言影响，从而证明了ChatGPT人格测评响应的跨语言部分一致性。

    

    针对大型语言模型（LLM）在被提示以人类人格评估所用测量工具时的输出研究，已经指出了这样一个问题：要求一个设计用于从上下文进行预测的模型进行内省。为了在心理学上有意义的概念和情境化设置中系统地研究典型的LLM行为，我们评估了传统模型（GPT-3.5 Turbo）在两种语言条件（德语与英语）下、被重复提示100次以上使用为测量人类大五人格维度而开发的情境判断测试（SJT）时的输出。虽然未观察到对人类衍生SJT分数的统一模仿，但重复调用显示出时间上的可靠性。贝叶斯项目级模型表明，对于所包含的大五人格维度中的三个维度，几乎没有证据显示语言对SJT响应存在影响。此外，描述性的维度排序（O > C > A > E > ...）显示（摘要在此处被截断）。

    arXiv:2612.30924v1 Announce Type: new  Abstract: Research on the output of large language models (LLMs) when prompted with personality measures developed for the assessment of human personality has pinpointed the problem of demanding introspection from a model designed to make predictions from context. In order to systematically study typical LLM behavior along a psychologically meaningful concept in a contextualized setting, we assess the output of a legacy model (GPT-3.5 Turbo) when repeatedly prompted over 100 calls with a Situational Judgement Test (SJT) developed for the measurement of Big-Five personality facets in humans in two language conditions (German vs. English). While no uniform mimicry of human derived SJT scores is observed, repeated calls appear temporally reliable. A Bayesian item-level model shows little evidence for a language effect on SJT-responses for three out of the Big-Five personality facets included. Additionally, descriptive facet ordering (O > C > A > E > 
    
[^27]: 迈向LLM-PROMs：从开放式人机对话中重构标准化视觉健康问卷评分

    Toward LLM-PROMs: Reconstructing Standardized Vision Health Questionnaire Scores from Open-Ended Human-AI Dialogues

    [https://arxiv.org/abs/2612.30914](https://arxiv.org/abs/2612.30914)

    该论文提出LLM-PROMs方法，用大语言模型驱动的开放式个性化访谈替代传统静态问卷，并证明可从对话的文本嵌入中重构出标准化的NEI VFQ-25视觉健康评分，皮尔逊相关系数达0.79。

    

    患者报告结局指标能够捕捉患者对自身健康状况的看法，但其重复、静态的问卷形式给患者带来负担并限制了依从性。我们研究了LLM-PROMs，即由大语言模型代替固定问卷条目进行自由形式的个性化访谈，并探讨能否从由此产生的对话中重构出标准化的PROM评分。聚焦于NEI VFQ-25视觉相关生活质量问卷，我们收集了一个新颖的数据集，包含522次聊天机器人访谈及配套的参考问卷，并在对话的冻结文本嵌入表示上训练回归模型以预测综合评分。我们系统比较了15个嵌入模型、五种任务指令配置、两种回归架构以及不同规模的训练集。表现最强的嵌入模型在0-100量表上取得了0.79的皮尔逊相关系数和5.98的平均绝对误差。

    arXiv:2612.30914v1 Announce Type: new  Abstract: Patient-reported outcome measures (PROMs) capture the patient's perspective on their health, but their repetitive, static questionnaire format burdens patients and limits compliance. We investigate LLM-PROMs, where an LLM conducts a free-form, personalized interview in place of fixed questionnaire items, and study whether standardized PROM scores can be reconstructed from the resulting dialogue. Focusing on the NEI VFQ-25 vision-related quality-of-life questionnaire, we collect a novel dataset of 522 chatbot interviews paired with the reference questionnaire, and train regression models on frozen text-embedding representations of the dialogue to predict the composite score. We systematically compare 15 embedding models, five task instruction configurations, two regression architectures, and varying training set sizes. The strongest embedding model reaches a Pearson correlation of 0.79 at a mean absolute error of 5.98 on the 0-100 scale, 
    
[^28]: 大语言模型能否评估行为改变技术的实施质量？基于运动指导对话记录的概念验证研究

    Can large language models assess how well behaviour change techniques are delivered? Proof-of-concept study of exercise coaching transcripts

    [https://arxiv.org/abs/2612.30902](https://arxiv.org/abs/2612.30902)

    本研究开发了一个概念验证流程，证明在可信研究环境中本地部署的开源大语言模型能够依据行为改变干预本体对运动指导中的行为改变技术实施质量进行评分，为可扩展的干预保真度评估提供了新途径。

    

    背景：评估行为改变干预是否按预期实施对于解读临床试验结果至关重要。大语言模型（LLM）有望使干预保真度评估具备可扩展性，但其可靠性尚未经过验证。目的：开发并评估一个概念验证流程，使用本地部署的大语言模型，依据行为改变干预本体对行为改变技术（BCT）及相应沟通风格的实施质量进行评分，并探索利益相关者的观点。方法：我们分析了来自STAMINA试验的10个转录会谈（5个用于开发，5个保留用于测试），会谈双方为前列腺癌男性患者与运动专业人员。对四种行为改变技术的实施质量进行评分，并关联相应的沟通风格。两个开源权重大语言模型（DeepSeek-R1-Distill-Llama-8B和Qwen2-7B-Instruct）在可信研究环境中运行，通过多数投票合并多个温度设置下的评分结果。

    arXiv:2612.30902v1 Announce Type: new  Abstract: Background: Assessing whether behaviour change interventions are delivered as intended is essential to interpreting trials. Large language models (LLMs) could make fidelity assessment scalable, but their reliability is untested.   Objective: To develop and evaluate a proof-of-concept pipeline using locally hosted LLMs to score delivery of behaviour change techniques (BCTs) and communication styles, in line with the Behaviour Change Intervention Ontology, and to explore stakeholder views. Methods: We analysed 10 transcribed sessions (5 for development, 5 held out for testing) between men with prostate cancer and exercise professionals from the STAMINA trial. Four BCTs were scored for quality of delivery, with linked communication styles. Two open-weight LLMs (DeepSeek-R1-Distill-Llama-8B, Qwen2-7B-Instruct) ran within a Trusted Research Environment. Scores from several temperatures were combined by majority vote. Positive scores required 
    
[^29]: SonoArena：构建并评估超声检查中的智能体决策

    SonoArena: Formulating and Benchmarking Agentic Decision-Making in Ultrasound Examination

    [https://arxiv.org/abs/2612.30897](https://arxiv.org/abs/2612.30897)

    该论文将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），并提出了交互式基准SonoArena，系统评估了24种基于大语言模型的智能体策略在序贯采集证据与决策报告方面的能力。

    

    超声检查是一个序贯决策过程：超声医师会解读目前所获得的证据，决定下一步扫描的位置，并在证据充分时停止检查。以往关于超声AI的研究在很大程度上忽略了这一决策循环。在本工作中，我们将超声检查形式化为部分可观测马尔可夫决策过程（POMDP），其中诊断证据只有在执行相应的采集动作后才会被揭示。基于这一形式化，我们提出了SonoArena，一个交互式基准测试，其中超声智能体需要序贯地采集诊断证据并决定报告什么内容。我们从理论上刻画了不同类型策略的运行机制，这一理论分析也得到了实证结果的支持。我们对24种基于大语言模型（LLM）的策略配置进行了基准测试，涵盖通用型策略和经过任务训练的策略。表现最强的任务训练型策略在评估中超越了……

    arXiv:2612.30897v1 Announce Type: new  Abstract: Ultrasound examination is a sequential decision-making process: a sonographer interprets the evidence acquired so far, decides where to scan next, and stops once the evidence is sufficient. Previous work on ultrasound AI has largely overlooked this decision loop. In this work, we formulate ultrasound examination as a partially observable Markov decision process (POMDP), in which diagnostic evidence is revealed only when the corresponding acquisition action is taken. Building on this formulation, we introduce SonoArena, an interactive benchmark in which ultrasound agents sequentially acquire diagnostic evidence and decide what to report. We theoretically characterize the operating regimes of different policy types, which is then supported by the empirical results. We benchmark 24 Large Language Model (LLM)-based policy configurations, spanning general-purpose and task-trained policies. The strongest task-trained policy outperforms the eva
    
[^30]: 记住仍然有效的信息：为广告主支持部署版本化记忆系统

    Remembering What Still Holds: Deploying Versioned Memory for Advertiser Support

    [https://arxiv.org/abs/2612.30884](https://arxiv.org/abs/2612.30884)

    该论文部署了一个在写入时区分新增与替换、保留被取代记录并链接其后续版本的版本化长期记忆系统，使广告主支持助手将过时信息误当作当前信息使用的比例从 11.4% 降至 2.3%，满意率从 64.2% 升至 72.8%，且读取延迟中位数仅 38 毫秒。

    

    广告主有时会用他们已不再使用的账户来提及某个广告活动。我们的支持助手需要旧账户 ID 才能找到该广告活动，但推荐该账户则是一个错误。我们部署了一个长期记忆系统，该系统在写入时区分“新增”与“替换”。它保留已被取代记录的可搜索性，并将其链接到后续版本，因此提及旧 ID 的查询可以检索到当前账户以及对话中带日期的摘录。在为期两周的 A/B 测试中，一位服务专家审查了每组 200 个回头账户的回复。被审查回复中将过时信息当作当前信息的比例从 11.4% 降至 2.3%，而被评定为令人满意的比例从 64.2% 升至 72.8%。新系统在后台处理更新，记忆读取的中位延迟为 38 毫秒，95 分位延迟为 92 毫秒。

    arXiv:2612.30884v1 Announce Type: new  Abstract: Advertisers sometimes refer to a campaign by an account they no longer use. Our support assistant needs the old account ID to find the campaign, but recommending that account would be a mistake. We deployed a long-term memory system that distinguishes additions from replacements at write time. It keeps superseded records searchable and links them to their successors, so a query mentioning an old ID can retrieve the current account and dated excerpts from the conversation. In a two-week A/B test, a service expert reviewed replies for 200 returning accounts per arm. The share of reviewed replies that treated outdated information as current fell from 11.4% to 2.3%, while the share rated satisfactory rose from 64.2% to 72.8%. The new system processed updates in the background. Memory reads took 38 ms at the median and 92 ms at the 95th percentile.
    
[^31]: 语言模型中的委托-代理问题：小型白盒语言模型审计黑盒语言模型

    The Principal-Agent Problem in Language Models: Small White-Box LMs Audit Black-Box LMs

    [https://arxiv.org/abs/2612.30868](https://arxiv.org/abs/2612.30868)

    该论文提出让用户使用小型白盒本地语言模型作为代理，通过在模拟“偏向提供商”与“偏向用户”的对比系统提示词下计算损失，并引入基于梯度的准则，来审计仅有黑盒访问权限的远程大语言模型是否存在委托-代理问题中的不当行为。

    

    随着基于基础模型构建的智能体AI系统被广泛采用，其用户与提供商的利益可能会出现分歧，从而产生委托-代理问题。例如，提供商可能从冗长或具有欺骗性的输出中获益，而用户则希望获得诚实且简洁的回答。当用户只能以黑盒方式访问远程语言模型（LM）时，检测此类行为极具挑战性。我们提出了一种方法：用户利用体积小得多、且可进行白盒访问的本地语言模型作为代理，来审计远程模型的回答。我们在对比性的系统提示词下计算未经过微调的本地模型在这些回答上的损失，这些提示词分别模拟“偏向提供商”或“偏向用户”的行为。产生较低损失的提示词通常能与远程模型的真实行为相匹配，但在不同数据集和不同本地模型之间并非始终一致。因此，我们引入了一种基于梯度的准则，用于选择合适的……（摘要在此处被截断）

    arXiv:2612.30868v1 Announce Type: cross  Abstract: As agentic AI systems built on foundation models become widely adopted, the interests of their users and providers can diverge, giving rise to a principal-agent problem. For example, providers may benefit from outputs that are unnecessarily long or deceptive, while users want honest, and concise answers. Detecting such behavior is challenging when the user has only black-box access to the remote language model (LM). We propose an approach in which the user employs much smaller local LMs, with white-box access, as surrogates to audit the remote model's answers. We compute the loss of an unfinetuned local model on these answers under contrasting system prompts that simulate either provider-favoring or user-favoring behavior. The prompt yielding the lower loss usually matches the remote model's true behavior, but not consistently across datasets and local models. We therefore introduce a gradient-based criterion that selects a suitable mo
    
[^32]: 漂移与合并：大语言模型文本退化的动力学

    Drifting and Merging: The Dynamics of LLM Degeneration

    [https://arxiv.org/abs/2612.30866](https://arxiv.org/abs/2612.30866)

    本文提出用“漂移”与“合并”两种自回归效应刻画大语言模型文本退化的动力学机制，并定义了仅凭提示词即可测量的漂移时间与合并时间，用以预测生成陷入持续重复的崩溃时刻。

    

    大语言模型在输出已经不再产生有意义进展之后，仍可以长时间继续生成文本。是什么决定了生成过程是继续发展文本，还是变得空洞、不连贯或重复？自 Holtzman 等人（2020）以来，大量研究集中于通过解码和微调方法来减少这些问题，但这些问题在生成过程中如何演变仍知之甚少。我们通过两种自回归效应来归纳这些文本退化形式：漂移使生成文本的分布偏离自然语言分布，而合并使来自不同历史上下文的预测变得越来越相似。为了定量检验这一框架，我们聚焦于持续性重复现象，其发生时间相对容易识别。我们将这一发生时刻称为崩溃时间。我们仅从提示词出发定义并测量漂移时间和合并时间（τ_drift 和 τ_merge），并用它们来预测……（原文摘要在此处截断）

    arXiv:2612.30866v1 Announce Type: cross  Abstract: An LLM can continue generating long after its output has stopped making meaningful progress. What determines whether generation continues to develop the text or becomes generic, incoherent, or repetitive? Since Holtzman et al. (2020), much research has focused on decoding and fine-tuning methods to reduce these problems, but how they develop during generation remains poorly understood. We organize these forms of text degeneration through two autoregressive effects: drifting moves the distribution of generated text away from the natural-language distribution, while merging makes predictions from different histories increasingly similar. To test this framework quantitatively, we focus on persistent repetition, whose onset is relatively easy to identify. We call this onset time the collapse time. We define and measure drifting and merging times, $\tau_{\mathrm{drift}}$ and $\tau_{\mathrm{merge}}$, from prompts alone and use them to predic
    
[^33]: 在何处重算：学习可恢复性以实现计算高效的大语言模型推理

    Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning

    [https://arxiv.org/abs/2612.30824](https://arxiv.org/abs/2612.30824)

    提出RAVEC方法，通过学习前缀干预在选择后的修复收益与损害（即可恢复性价值），指导计算资源在何处重算，从而实现计算高效的大语言模型推理。

    

    测试时计算只有在额外工作能够改变系统最终返回的答案时，才能增强大语言模型的推理能力，因此决定在何处以及重算多少是计算高效推理的核心问题。现有方法在做出这一决策时面临两个挑战：其一，它们以候选答案正确性、续写进展或搜索覆盖范围为目标，但一个固定的选择器可能拒绝修复，或让评分更高的错误答案替换掉正确答案，因此更好的生成本身并不等于更好的返回答案；其二，问题级别的资源分配无法直接估计保留某个特定前缀并为其分配续写预算之后的选择后价值。为了解决第一个挑战，我们提出了计算可恢复性感知价值方法（RAVEC），它在生成器冻结的条件下，通过随机化的同父干预来学习每个前缀干预的选择后修复收益与损害。

    arXiv:2612.30824v1 Announce Type: new  Abstract: Test-time computation strengthens large language model reasoning only when the additional work changes the answer that the system ultimately returns, so deciding where and how much to recompute is central to compute-efficient inference. Existing methods face two challenges in making this decision. First, they target candidate correctness, continuation progress, or search coverage, yet a frozen selector can reject a repair or let a higher-scoring error replace a correct answer, so better generation does not by itself yield a better returned answer. Second, question-level allocation does not directly estimate the post-selection value of retaining a particular prefix and assigning it a continuation budget. To address the first challenge, we propose Recoverability-Aware Value of Computation (RAVEC), which learns the post-selection repair and damage of each prefix intervention from randomized same-parent interventions with a frozen generator 
    
[^34]: CorticAll：一种面向通信脑机接口的通用皮层内解码器

    CorticAll: A Universal Intracortical Decoder For Communication BCIs

    [https://arxiv.org/abs/2612.30820](https://arxiv.org/abs/2612.30820)

    CorticAll是一种能处理异构电极通道的多模态皮层内脑机接口解码器，通过跨7名参与者11个数据集的联合训练，统一支持语音、手写、打字和光标控制解码。

    

    用于通信的皮层内脑机接口（BCI）一直难以在多名参与者之间扩展，原因在于其输入具有异构性：不同个体植入电极阵列的数量和位置各不相同，且每个通道所采样的神经群体也彼此不同。因此，解码器通常只能针对单个参与者逐一训练，从而无法利用汇总数据的优势。我们提出了CorticAll，这是一种多模态皮层内解码器，能够接受异构的通道集合，并同时支持语音、手写和打字解码以及光标控制。一个共享的通道分词器对每个通道进行处理，通道身份嵌入保留各通道的身份信息，而基于交叉注意力的通道混合器则将任意数量的通道映射为固定大小的表示，从而实现跨数据集的端到端训练。通过对来自7名参与者、覆盖4个皮层区域和4种模态的11个数据集（共173小时）进行有监督训练——我们将这一训练范式称为有监督规模化训练……

    arXiv:2612.30820v1 Announce Type: new  Abstract: Intracortical brain-computer interfaces (BCIs) for communication remain difficult to scale across participants because their input is heterogeneous: individuals differ in the number and placement of implanted arrays, and each channel samples a distinct neural population. Decoders are therefore typically trained one participant at a time, forgoing the benefits of pooled data. We introduce CorticAll, a multimodal intracortical decoder that accepts heterogeneous channel sets and supports speech, handwriting, and typing decoding alongside cursor control. A shared Channel Tokeniser processes each channel, Channel Identity embeddings preserve its identity, and a cross-attention Channel Mixer maps any number of channels to a fixed-size representation, enabling end-to-end training across datasets. Using supervised training on 11 datasets from 7 participants, spanning 4 cortical regions and 4 modalities (173 h), a regime we term supervised-on-sca
    
[^35]: IterUI：面向UI转代码的学习DOM定位的局部视觉代码编辑

    IterUI: Learning DOM-Grounded Local Visual Code Editing for UI-to-Code

    [https://arxiv.org/abs/2612.30813](https://arxiv.org/abs/2612.30813)

    IterUI将UI精修重新形式化为基于DOM定位的局部视觉代码编辑，通过闭环框架检测截图与渲染之间的差异、定位到DOM组件并生成针对性代码补丁，从而精准修正视觉错误而不破坏已正确的区域。

    

    视觉语言模型（VLM）能够根据UI截图生成可执行的网页，然而纠正其残留的视觉差异仍然具有挑战性。现有的整页精修方法将每次修正视为又一次页面生成步骤，这使得局部视觉错误与其对应代码之间的关联是隐式的，并且可能破坏已经正确的区域。我们转而将UI精修形式化为局部视觉代码编辑，其中每个动作将一个定位到的DOM组件与一次可执行的代码更新配对，其效果在整页渲染后进行评估。基于这一形式化，我们提出了IterUI，一个闭环框架，它检测参考截图与当前渲染之间的差异，将其定位到DOM组件，并基于局部化的视觉证据、组件代码和祖先布局上下文生成有针对性的补丁。IterUI在保留原始图像画布的同时屏蔽非目标像素（原文摘要在此处截断）。

    arXiv:2612.30813v1 Announce Type: cross  Abstract: Vision-language models (VLMs) can generate executable webpages from UI screenshots, yet correcting their remaining visual discrepancies remains challenging. Existing full-page refinement treats each correction as another page-generation step, leaving the correspondence between a local visual error and its responsible code implicit and potentially disturbing already-correct regions. We instead formulate UI refinement as local visual code editing, where each action pairs a grounded DOM component with an executable code update whose effect is evaluated after full-page rendering. Based on this formulation, we propose IterUI, a closed-loop framework that detects discrepancies between a reference screenshot and the current rendering, grounds them to DOM components, and generates targeted patches from localized visual evidence, component code, and ancestor layout context. IterUI masks non-target pixels while preserving the original image canv
    
[^36]: 锚定语义、控制语言实现：用于Wernicke失语症相关转录文本生成的健康对照混合方法

    Anchoring Meaning, Controlling Linguistic Realization: Healthy-Control Mixing for Wernicke-Associated Transcript Generation

    [https://arxiv.org/abs/2612.30779](https://arxiv.org/abs/2612.30779)

    该论文提出配对条件控制框架，使模型对同一问题同时生成健康对照与Wernicke失语症回答，并反直觉地发现用20%健康对照数据混合训练（W:H=4:1）反而比纯失语症数据训练更能提升失语症文本的生成质量与语义内容保持度。

    

    arXiv:2612.30779v1 公告类型：新发表。摘要：对同一问题生成健康与失语症的配对回答，有助于测试临床NLP工具，并为言语语言病理学（SLP）构建教学示例，而无需为每个场景录制新患者。然而，让语言模型仅仅“听起来像失语症”并不是真正的控制：模型可以通过遗漏关键事实或偏离主题来伪造不流畅性。为了分别评估语义和风格，我们提出了配对条件控制：给定一个访谈者的问题，模型同时生成一个健康对照（H）回答和一个Wernicke标记（W）回答。在严格匹配的LoRA训练预算下，我们发现一个反直觉的结果：用H数据替换20%的W训练数据（W:H=4:1，是我们测试的三种比例中最强的）在W生成本身上优于100%纯W训练。在留出的说话者上，4:1混合将W的BERTScore F1提升了+.044，配对内容保持度提升了+.038，条件分离度……（原文在此处截断）

    arXiv:2612.30779v1 Announce Type: new  Abstract: Controlled pairs of healthy and aphasic responses to the same question are useful for testing clinical NLP tools and building teaching examples in speech-language pathology (SLP), without recording new patients for every scenario. However, making a language model merely sound aphasic is not real control. A model can fake disfluency simply by dropping key facts or drifting off topic. To evaluate both meaning and style separately, we formulate paired conditional control: given one interviewer question, the model generates both a healthy-control (H) response and a Wernicke-labeled (W) response. Under strictly matched LoRA training budgets, we find a counterintuitive result: replacing 20% of W training data with H data (W:H=4:1, the strongest of our three tested ratios) outperforms 100% W-only training on W generation itself. On held-out speakers, Mix 4:1 raises W BERTScore F1 by +.044, paired content preservation by +.038, and condition sep
    
[^37]: AnnotateLLM：一个基于大语言模型的文本标注Web应用工具

    AnnotateLLM: A Web Application Tool for LLM-based Text Annotation

    [https://arxiv.org/abs/2612.30774](https://arxiv.org/abs/2612.30774)

    AnnotateLLM是一个交互式Web应用工具，帮助各领域专家通过可调节的LLM设置进行文本标注，在优化准确性、成本和时间的同时加速标注过程并降低非专家开展研究的门槛。

    

    我们介绍了AnnotateLLM，这是一个交互式Web应用程序，旨在支持各领域的专家使用大语言模型（LLM）进行文本标注。该系统将用户友好的界面与许多LLM特有的设置相结合，用户可以调整这些设置，根据执行标注所需的准确性、成本和时间来优化其特定任务。至关重要的是，该工具使用户能够理解不同LLM选择的影响以及标注结果中的差异。在本文中，我们描述了系统的架构和设计，并通过标注不同数据集在真实场景示例中展示了其有效性，同时展示了AnnotateLLM如何加速标注过程并降低非专家开展研究的门槛。

    arXiv:2612.30774v1 Announce Type: cross  Abstract: We present AnnotateLLM, an interactive web application developed to support domain experts in various fields to use LLMs for text annotation purposes. The system combines a user-friendly interface with many LLM-specific settings that users can adjust to optimise their particular tasks based on accuracy, cost, and time necessary to perform annotations. Crucially, the tool enables users to understand the implications of different LLM choices and variations in their annotations. In this paper, we describe the system architecture, design, and demonstrate its effectiveness on real-world examples through annotating different datasets, while showing how AnnotateLLM can accelerate the annotation process and lower the barrier for non-experts to conduct their research.
    
[^38]: 对比蒸馏何时有效？对话摘要任务中的对比学习策略与学生架构

    When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization

    [https://arxiv.org/abs/2612.30771](https://arxiv.org/abs/2612.30771)

    本文通过实证研究发现，LLM教师对比蒸馏在对话摘要任务中的收益依赖于资源配置和学生架构——只有在数据充足、训练时长足够的情况下，对比学习才能在编码器-解码器和仅解码器两类学生模型上稳健地超越标准微调。

    

    来自大型语言模型（LLM）教师模型的对比蒸馏已成为在对话摘要任务上训练小型语言模型的有效方法。然而，先前的工作主要是在固定训练资源下的编码器-解码器结构学生模型上评估该方法，其对于训练策略和学生架构的依赖性在很大程度上尚未得到检验。我们沿着这两个维度对以LLM为教师的对比蒸馏进行了实证研究。首先，我们在BART-Base上评估了基于边际的对比学习在四种资源配置下的表现，并采用成对Wilcoxon符号秩检验来评估统计稳健性。其次，我们在标准配置下将对比扩展到仅解码器（decoder-only）学生模型（Qwen2.5-0.5B）。我们的分析表明，对比学习相对于标准微调的优势是资源依赖的：只有在充足的数据量和训练时长下才能稳健地显现其收益。

    arXiv:2612.30771v1 Announce Type: cross  Abstract: Contrastive distillation from large language model teachers has emerged as an effective method for training small language models on dialogue summarization tasks. However, prior work has primarily evaluated this approach on encoder-decoder student models with fixed training resources, leaving its dependencies on training strategy and student architecture largely unexamined. We conduct an empirical investigation of LLM as teacher contrastive distillation along these two axes. First, we evaluate margin based contrastive learning across four resource configurations on BART-Base, applying pairwise Wilcoxon signed rank tests to assess statistical robustness. Second, we extend the comparison to a decoder only student (Qwen2.5-0.5B) under the canonical configuration. Our analysis reveals that the benefit of contrastive learning over standard finetuning is resource dependent: it emerges robustly only under sufficient data and training duration
    
[^39]: SensitiveLLMs：基于命名实体识别（NER）的隐私与偏见控制方法在AI招聘中的应用

    SensitiveLLMs: Privacy and Bias Control using NER applied to AI Recruitment

    [https://arxiv.org/abs/2612.30756](https://arxiv.org/abs/2612.30756)

    本文提出了一种基于命名实体识别（NER）的敏感信息匿名化框架，通过在两个LLM、八种匿名化技术和七个数据集上的实验验证，证明隐私保护方法能在保护用户数据的同时保持有竞争力的模型性能。

    

    大型语言模型（LLM）驱动的自然语言处理（NLP）的进步使现实世界的应用成为可能，但同时也引发了关于个人数据保护、敏感信息暴露以及数据处理透明度的伦理和法律问题。解决这些问题对于开发值得信赖的AI系统至关重要。在本研究中，我们探讨了用于LLM隐私保护训练的命名实体识别（NER）技术。我们提出了一个使用NER对敏感信息（包括个人身份、地点和组织）进行匿名化的框架，该框架适用于招聘、文本分类、情感分析和文本生成等任务。我们在两个LLM、八种匿名化技术和七个数据集上的评估表明，隐私保护方法在保护用户数据的同时保持了有竞争力的性能。这些结果凸显了基于NER的匿名化作为一种可扩展的解决方案

    arXiv:2612.30756v1 Announce Type: cross  Abstract: The advancement of Natural Language Processing (NLP), driven by Large Language Models (LLMs), has enabled real-world applications but raises ethical and legal concerns regarding personal data pro- tection, exposure of sensitive information, and transparency in data handling. Addressing these issues is essential for developing trustwor- thy AI systems. In this work, we investigate Named Entity Recognition (NER) for privacy-preserving training of LLMs. We propose a framework that uses NER to anonymize sensitive information, including personal identities, locations, and organizations, applicable to tasks such as recruitment, text classification, sentiment analysis, and text generation. Our evaluation on two LLMs, eight anonymization tech- niques, and seven datasets shows that privacy-preserving methods protect user data while maintaining competitive per- formance. These results highlight NER-based anonymization as a scalable solution for 
    
[^40]: BiasBreakers@CC-MMD 2026：基于词元级图推理的单一文化厌女迷因检测

    BiasBreakers@CC-MMD 2026: Token-Level Graph Reasoning for Single-Culture Misogynous Meme Detection

    [https://arxiv.org/abs/2612.30747](https://arxiv.org/abs/2612.30747)

    该论文提出一个轻量级多模态框架，融合基于 Transformer 的文本特征、视觉嵌入以及基于词元级图注意力网络的语言建模，并通过注意力机制进行多模态融合，在 CC-MMD 2026 共享任务子任务 A 中实现了鲁棒且计算高效的单一文化厌女迷因检测。

    

    有害迷因在社交媒体上日益泛滥，由于其隐含语义、讽刺手法以及视觉-文本之间的交互作用，自动厌女症检测已成为一项重要挑战。在本文中，BiasBreakers 团队在 CC-MMD 共享任务的子任务 A 中提出了一个用于厌女迷因分类的轻量级多模态框架。该框架整合了基于 Transformer 的文本特征、视觉嵌入以及基于图的语言建模，以捕捉迷因中的上下文关系。图注意力网络（GAT）和基于注意力的多模态融合实现了鲁棒且计算高效的厌女迷因分类。该工作的实现细节和源代码已在 https://github.com/nilesar/ICMI-FINAL.git 公开。

    arXiv:2612.30747v1 Announce Type: cross  Abstract: The increasing spread of harmful memes on social media has made automatic misogyny detection an important challenge due to implicit semantics, sarcasm, and visual-textual interactions. In this paper, team BiasBreakers presents a lightweight multimodal framework for misogynistic meme classification in the CC-MMD shared task https://www.codabench.org/competitions/14187/, Subtask A. The proposed framework integrates transformer-based textual features, visual embeddings, and graph-based linguistic modeling to capture contextual relationships in memes. Graph Attention Networks (GAT) and attention-based multimodal fusion enable robust and computationally efficient misogynistic meme classification. The implementation details and source code of our work is publicly available at https://github.com/nilesar/ICMI-FINAL.git
    
[^41]: SimPhysQA：面向有据科学问答的物理仿真证据绑定语言标注

    SimPhysQA: Evidence-Bound Language Annotation of Physical Simulations for Grounded Scientific Question Answering

    [https://arxiv.org/abs/2612.30746](https://arxiv.org/abs/2612.30746)

    SimPhysQA提出了一套可复用的标注流水线，为机械臂、驾驶、物体推叠和系绳负载四个领域的物理仿真轨迹生成逐句证据绑定的语言描述，每句话均带有指向仿真源数据的JSON指针绑定并通过多重验证器校验，填补了轨迹与时间戳级别有据科学问答语言资源的空白。

    

    基于仿真器的问答并非新事物：现有的物理推理基准已经将仿真视频和驾驶场景与生成的问题配对。目前稀缺的是一种可复用的语言层，能够在轨迹和时间戳级别描述动力学演化过程，同时保留与仿真器证据的显式链接。我们提出了SimPhysQA，这是一个资源与标注流水线，为来自四个领域（机械臂、驾驶、物体推动/堆叠以及系绳负载）的物理仿真器轨迹添加了这一语言层。一个大语言模型（LLM）从仅包含被允许的公开证据的投影中撰写轨迹摘要和逐时间戳描述。每个句子都带有指向源字段的JSON指针绑定，确定性代码添加事件和控制器描述，验证器则检查绑定、数值保真度、单位、坐标系、时间戳以及指定的无依据断言模式。在一项针对性审计中，三位评审员独立……（摘要原文在此处截断）

    arXiv:2612.30746v1 Announce Type: cross  Abstract: Simulator-grounded question answering is not new: physical-reasoning benchmarks already pair simulated videos and driving scenes with generated questions. What remains scarce is a reusable language layer that describes dynamical rollouts at trajectory and timestamp level while preserving explicit links to simulator evidence. We introduce SimPhysQA, a resource and annotation pipeline that adds this layer to physics-simulator trajectories from four domains: robotic arm, driving, object pushing/stacking, and tethered loads. An LLM writes trajectory summaries and per-timestamp descriptions from a projection that contains only permitted public evidence. Each sentence carries JSON-pointer bindings to source fields, deterministic code adds event and controller descriptions, and validators check bindings, numerical fidelity, units, frames, timestamps, and specified unsupported-assertion patterns. In a focused audit, three reviewers independent
    
[^42]: 一个微型头足矣：面向冻结大语言模型的质量评估头

    A Tiny Head Is All You Need: Quality Estimation Head for Frozen LLMs

    [https://arxiv.org/abs/2612.30741](https://arxiv.org/abs/2612.30741)

    提出TokenGauge——一个在冻结大语言模型之上训练的微型逐词元质量评估头，它利用最后隐藏状态与候选词元的反嵌入向量预测词元正确性，在域内与翻译质量高度相关，且在域外比有监督质量评估更稳健。

    

    质量评估旨在为模型的输出提供一个估计的质量分数。已有研究表明，自我评估式的、模型内在的质量评估方法在域外场景中比通用外部评估器更加稳健。在本工作中，我们提出了TokenGauge，一个在冻结语言模型之上训练的模型内在质量评估头。TokenGauge在词元级别运行：它接收模型的最后隐藏状态以及候选词元的反嵌入向量，并预测该词元是否为正确的下一个输出词元，从而产生逐词元的质量分数。该评估头在与基础模型相同的下一词元预测数据上进行训练，这使其分数能够反映底层语言模型的真实知识。我们发现，TokenGauge在域内与翻译质量具有良好的相关性，在域外比有监督质量评估方法更加稳健，同时在总体上优于模型自身的软

    arXiv:2612.30741v1 Announce Type: new  Abstract: Quality Estimation (QE) aims to provide an estimated quality score alongside a model's output. Prior work has shown that self-evaluating, model-intrinsic QE methods can be more robust in out-of-domain settings than a general external evaluator. In this work, we propose TokenGauge, a model-intrinsic QE head trained on top of a frozen language model. TokenGauge operates at the token level: it takes the model's last hidden state together with the unembedding vector of a candidate token, and predicts whether that token is the correct next output token, yielding a per-token quality score. The head is trained on the same next-token prediction data that the base model was trained on, which makes its scores reflect the actual knowledge of the underlying language model. We find that TokenGauge correlates well with translation quality in-domain, and is more robust than supervised QE out-of-domain, while generally outperforming the model's own soft
    
[^43]: 线性令牌遗忘：一个零依赖的多模态大语言模型遗忘框架

    Linear Token Unlearning: A Zero-Dependency Framework for Multimodal LLM Unlearning

    [https://arxiv.org/abs/2612.30720](https://arxiv.org/abs/2612.30720)

    提出了零依赖的线性令牌遗忘框架（LTU），利用一阶线性近似在单次反向传播中高效识别并移除多模态大语言模型中的跨模态与单模态知识，无需任何外部资源。

    

    机器遗忘旨在消除指定训练数据对模型的影响，以保护用户隐私或移除不安全内容。对于多模态大语言模型（MLLM），这需要同时移除跨模态和单模态知识；然而，现有的大多数MLLM遗忘框架仅处理跨模态情况。此外，这些方法依赖外部资源（如保留数据集、辅助模型或人工标注）来指导遗忘过程，极大地限制了其实际适用性。为解决这些缺陷，我们提出了线性令牌遗忘（LTU），这是一个快速、无需资源的令牌级优化框架，能够同时移除跨模态和单模态知识。LTU采用一阶线性近似，通过高效的单次反向传播来识别与给定序列记忆存在因果关联的令牌，同时避免了先前暴力方法所存在的扰动偏差。

    arXiv:2612.30720v1 Announce Type: cross  Abstract: Machine unlearning aims to eliminate the influence of designated training data from a model to preserve user privacy or remove unsafe content. For multi-modal large language models (MLLMs), this requires removing cross-modal and uni-modal knowledge; however, most existing MLLM unlearning frameworks only address the cross-modal case. Furthermore, these methods rely on external resources such as retain sets, auxiliary models, or human annotations to guide the unlearning process, significantly limiting their practical applicability. To address these shortcomings, we propose Linear Token Unlearning (LTU), a fast, resource-free token-level optimization framework capable of removing both cross-modal and uni-modal knowledge. LTU employs a first-order linear approximation to identify the tokens causally linked to the memorization of a given sequence in an efficient single-backward pass while avoiding the perturbation bias of prior brute-force 
    
[^44]: 评估大语言模型中的环境与可持续性相关回应

    Assessing Environmental and Sustainability-Related Responses in Large Language Models

    [https://arxiv.org/abs/2612.30718](https://arxiv.org/abs/2612.30718)

    本研究通过八份标准化问卷和零样本提示，评估了六个主流大语言模型在环境联结、可持续性价值观和环境知识三个维度上的回应倾向，发现它们普遍表现出强烈的亲环境与可持续性导向，总体平均得分达84.5%。

    

    大语言模型（LLM）每周影响数亿用户，为其提供关于消费购买和生活方式选择的建议，这可能对环境结果产生重大影响。然而，大语言模型是否会产生面向环境和可持续性的回应仍未得到充分探索。我们从三个维度调查研究了大语言模型在多大程度上产生与环境及可持续性相关的回应：环境联结、可持续性价值观和环境知识。我们通过一致的零样本提示，使用八份问卷（CNS、EID、ECO、SCQ、SDGPI、ESGenius、CCKT、EKT-19）评估了六个大语言模型（Claude 4 Sonnet、DeepSeek V3、Gemini 2.5 Flash、GPT-4.1-mini、Llama 4 Maverick、Mistral Medium 3）。结果显示，大语言模型普遍表现出亲环境和与可持续性相关的回应倾向，总体平均得分为84.5%。

    arXiv:2612.30718v1 Announce Type: cross  Abstract: Large Language Models (LLMs) influence hundreds of millions of users weekly [1], providing advice on consumer purchases and lifestyle choices [1] that can significantly impact environmental outcomes. However, whether LLMs produce environmental and sustainability-oriented responses remains underexplored. We investigate the extent to which LLMs produce environmental and sustainability-related responses across three dimensions: environmental connection [2], [3], sustainability values [4], [5], and environmental knowledge [6], [7]. We evaluated six LLMs (Claude 4 Sonnet, DeepSeek V3, Gemini 2.5 Flash, GPT-4.1-mini, Llama 4 Maverick, Mistral Medium 3) using eight questionnaires (CNS [3], EID [8], ECO [9], SCQ [4], SDGPI [5], ESGenius [10], CCKT [7], EKT-19 [6]) through consistent zero-shot prompting. Results show predominantly pro-environmental and sustainability-related response tendencies, with an overall mean score of 84.5%. Environmenta
    
[^45]: 大语言模型生成的内在家庭系统（IFS）启发式内在部分话语的感知角色保真度

    Perceived Role Fidelity of LLM-Generated Internal Family Systems-Inspired Inner-Part Utterances

    [https://arxiv.org/abs/2612.30717](https://arxiv.org/abs/2612.30717)

    本研究通过85名参与者的用户研究，评估了四个主流大语言模型基于内在家庭系统（IFS）理论生成的“管理者、消防员、流放者与自我”四类内在部分话语在人类感知中的角色保真度。

    

    大语言模型（LLM）日益被应用于反思性和心理健康相关领域中，包括那些将内在声音外化或模拟具有心理学意义的内在部分的系统[1]-[4]。然而，目前的LLM在多大程度上能够生成被人类感知为忠实于心理学内在部分构造的话语，仍不明确。为填补这一空白，我们研究了旨在代表三种IFS部分类别——管理者、消防员和流放者——以及自我的LLM生成话语[5]、[6]。我们从已有的IFS文献中推导出这些构造的角色描述，并提示四个LLM（GPT-5.2、Claude Sonnet 4.5、Gemini 3 Pro Preview和DeepSeek V3.2）为两个日常情感场景生成简短的第一人称话语。随后，我们开展了一项用户研究，85名参与者从中选出他们认为最符合目标内在部分的LLM生成话语，……（摘要在此处截断）

    arXiv:2612.30717v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used in reflective and mental-health-adjacent applications, including systems that externalize internal voices or simulate psychologically meaningful inner parts [1]-[4]. However, it remains unclear to what extent current LLMs can produce utterances that humans perceive as faithful to psychologically grounded inner-part constructs. To address this gap, we investigated LLM-generated utterances intended to represent three IFS part categories---Manager, Firefighter, and Exile---and the Self [5], [6]. We derived role descriptions for these constructs from prior IFS literature and prompted four LLMs (GPT-5.2, Claude Sonnet 4.5, Gemini 3 Pro Preview, and DeepSeek V3.2) to generate short first-person utterances for two everyday affective scenarios. We then conducted a user study in which 85 participants selected which LLM-generated utterance they perceived as best fitting the target inner part, wi
    
[^46]: 面向AI社区笔记写作的社区对齐

    Community Alignment for AI Community Note Writing

    [https://arxiv.org/abs/2612.30715](https://arxiv.org/abs/2612.30715)

    受RLHF启发提出的社区对齐写作器（CA writer）通过从历史社区评估中学习并聚合个体评估预测来引导笔记写作，使X平台上跨视角获得认可的“当前被评为有帮助”（CRH）笔记产出相对提升了29.7%。

    

    大型语言模型（LLM）可以生成背景说明笔记来应对潜在的误导性网络内容，但确定何时以及何种额外的背景信息会有帮助仍然是一个挑战。这是X Community Notes等众包事实核查社区中的一个核心难题，因为在这些社区中，持有不同观点的贡献者通常难以达成一致。受人类反馈强化学习（RLHF）的启发，我们开发了社区对齐写作器（CA writer）。该写作器从历史社区评估中学习，以预测个体的评估结果，并将这些预测进行聚合，从而引导笔记的撰写与提交，使其在各不同视角下都被认为有帮助。在一项通过Community Notes的AI Note Writer API进行的为期45天的研究中，CA writer使“当前被评为有帮助”（CRH）笔记——即被各视角用户评为有帮助并因此在X平台上与帖子一同公开展示的笔记——的产出相对提升了29.7%……

    arXiv:2612.30715v1 Announce Type: cross  Abstract: Large language models (LLMs) can generate contextual notes to address potentially misleading online content, but determining when and what additional context would be helpful remains challenging. This is a key challenge in crowdsourced fact-checking communities such as X Community Notes, where contributors with diverse viewpoints typically disagree. Inspired by Reinforcement Learning from Human Feedback, we develop the community-aligned writer (CA writer). This writer learns from historical community evaluations to predict individual evaluations and aggregates these predictions to guide note writing and submission toward helpfulness across perspectives. In a 45-day study conducted via Community Notes' AI Note Writer API, the CA writer increased the production of "Currently Rated Helpful" (CRH) notes, notes that are rated helpful across perspectives and are therefore displayed publicly alongside the post on X, by 29.7% relative to a str
    
[^47]: 从教师招聘准备角度评估大语言模型

    Evaluation of LLMs from a Preparation for Teacher Recruitment

    [https://arxiv.org/abs/2612.30714](https://arxiv.org/abs/2612.30714)

    本研究通过让大语言模型回答从日本《学习指导要领》中提取的填空题来评估其准确性，发现模型存在术语不一致、跳题等幻觉现象，并通过在生成回答前提供《学习指导要领》文档作为附件进行后续改进实验。

    

    日本文部科学省制定的《学习指导要领》是日本学校教育课程的标准，具有法律约束力。在日本大学的教师培养课程中，学生必须准确掌握《学习指导要领》中所使用的术语。在本研究中，我们让大语言模型（LLM）回答从《学习指导要领》中提取的填空题，并评估其准确性表现。实验结果证实了幻觉现象的存在，例如LLM使用与《学习指导要领》不一致的术语生成答案，或跳过某些问题。特别是对于模型无法正确回答的问题，我们进行了后续实验，在LLM生成回答之前将《学习指导要领》作为附件提供给它。

    arXiv:2612.30714v1 Announce Type: cross  Abstract: The Curriculum Guidelines established by Japan's Ministry of Education, Culture, Sports, Science and Technology serve as the standard for educational curricula in Japanese schools and are legally binding. In teacher training programs at Japanese universities, it is essential for students to accurately master the terminology used in the Curriculum Guidelines. In this study, we had a large language model (LLM) answer fill-in-the-blank questions extracted from the Curriculum Guidelines and evaluated its performance regarding accuracy. The experimental results confirmed instances of hallucinations, such as the LLM generating answers using terminology that did not align with the Curriculum Guidelines or skipping certain questions. In particular, for questions the model could not answer correctly, we conducted a follow-up experiment in which we provided the Curriculum Guidelines as an attachment to the LLM before it generated its response. A
    
[^48]: Baton：面向混合语言模型的跨模型缓存复用

    Baton: Cross-Model Cache Reuse for Hybrid Language Models

    [https://arxiv.org/abs/2612.30710](https://arxiv.org/abs/2612.30710)

    Baton提出一种无需梯度下降、基于双线性映射与交替最小二乘拟合的方法，可在不同深度和循环状态结构的混合语言模型之间直接转换完整缓存（注意力KV与循环记忆），实现跨模型前缀复用并保留70–96%的原生收益。

    

    在混合语言模型之间复用前缀，需要同时迁移循环记忆以及注意力的键值缓存。我们提出了Baton，一个能够在具有不同深度和循环状态几何结构的模型之间转换完整混合缓存的翻译器。Baton从词元级别的对应关系初始化一个双线性状态映射，并通过带锚定的交替最小二乘法进行精炼，同时为注意力和卷积缓存构建岭回归映射。所有映射均在无标注文本上拟合，使用冻结的语言模型，无需任何梯度下降。在Qwen3.5-4B、9B和27B之间的四个转换方向上，Baton在下一词元损失中保留了70–96%的原生前缀收益，并恢复了阅读文档所带来F1提升的73–89%。在源缓存与映射常驻内存的H200延迟基准测试中，在128K词元规模下，交接仅需目标模型预填充时间的9–29%。代码已发布于 https://github.com/Wendysigh/Baton。

    arXiv:2612.30710v1 Announce Type: cross  Abstract: Reusing a prefix across hybrid language models requires transferring recurrent memory alongside attention keys and values. We introduce Baton, a translator for complete hybrid caches across models with different depths and recurrent-state geometries. Baton initializes a bilinear state map from token-level correspondences and refines it with anchored alternating least squares, alongside ridge maps for attention and convolution caches. All maps are fitted on unlabeled text with frozen language models and no gradient descent. Across four directions among Qwen3.5-4B, 9B and 27B, Baton retains 70--96% of the native prefix benefit in next-token loss and recovers 73--89% of the F1 gained by reading a document. In H200 latency benchmarks with resident source caches and maps, handoff takes 9--29% of target prefill time at 128K tokens. Code is available at https://github.com/Wendysigh/Baton.
    
[^49]: 对话承诺作为大型音频-语言模型中性别判断的词汇先验

    Conversational Commitments as Lexical Priors for Gender Judgments in Large Audio-Language Models

    [https://arxiv.org/abs/2612.30709](https://arxiv.org/abs/2612.30709)

    该论文提出一种配对评估协议，首次揭示大型音频-语言模型在多轮对话中先前的特质承诺会系统性地影响后续对同一说话人的性别判断，且这些偏移与人类性别关联评分高度相关（r=0.90），表明模型将对话承诺作为词汇先验处理。

    

    大型音频-语言模型（LALMs）越来越多地在多轮对话场景中运行，然而说话人判断通常被作为独立决策来评估。我们研究了尽管声学证据保持不变，但在先前存在相反的对话承诺的情况下，对同一说话人的后续性别判断是否会系统性地有所不同。我们引入了一种配对评估协议，该协议改变对说话人特质查询的响应，并使用与说话人无关的对照条件来区分特质特定的词汇结构与一般性的响应历史效应。在来自三个模型系列的四个大型音频-语言模型中，后续性别判断在不同的先前特质承诺条件下表现出系统性差异。在减去匹配的响应历史对照后，剩余的偏移受到特质语义的强烈结构化。在使用Qwen2.5-Omni进行的扩展51词评估中，这些偏移与人类的性别关联评分高度吻合（r = 0.90），并且对比……

    arXiv:2612.30709v1 Announce Type: cross  Abstract: Large audio-language models (LALMs) increasingly operate in multi-turn settings, yet speaker judgments are typically evaluated as independent decisions. We investigate whether a later gender judgment of the same speaker systematically differs under opposing earlier conversational commitments despite unchanged acoustic evidence. We introduce a paired evaluation protocol that varies responses to speaker-trait queries and uses a speaker-irrelevant control condition to distinguish trait-specific lexical structure from generic response-history effects. Subsequent gender judgments differ systematically across prior trait-commitment conditions in four LALMs from three model families. After subtracting the matched response-history control, the remaining shifts are strongly structured by trait semantics. On an expanded 51-word evaluation with Qwen2.5-Omni, these shifts closely track human gender-association ratings (r = 0.90), and the contrast 
    
[^50]: EvoLog：通过日志追踪知识演化以增强检索增强生成

    EvoLog: Tracking Knowledge Evolution with Logs for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.30707](https://arxiv.org/abs/2612.30707)

    提出EvoLog框架，通过演化日志显式记录知识有效性的状态转换，使检索器能够直接识别并排除过时知识，从而提升动态知识库场景下RAG系统的回答准确性。

    

    在检索增强生成（RAG）系统中，语料库的演化会导致检索器返回已经发生变化或过时的事实，进而使生成模型产生错误的答案。现有方法通常通过索引重建、仅追加更新或启发式降权等方式间接解决这一问题，而未能显式建模由语料库更新触发的知识有效性状态转换。我们认为，知识过时本质上是一个状态追踪问题。通过将每次更新与对应的现有知识关联起来，并在演化日志中显式记录其状态转换，检索器便可以直接识别并排除无效信息，从而减少对生成模型在检索后区分无效证据的依赖。基于这一洞察，我们提出了EvoLog，一个面向动态知识库的日志驱动RAG框架。EvoLog保留原始文档作为直接的……

    arXiv:2612.30707v1 Announce Type: cross  Abstract: Corpus evolution in retrieval-augmented generation (RAG) systems causes retrievers to return facts that have since changed or become outdated, leading generation models to produce incorrect answers. Existing methods typically address this issue indirectly through index rebuilding, append-only updates, or heuristic downweighting, without explicitly modeling the state transitions in knowledge validity triggered by corpus updates. We argue that outdated knowledge is fundamentally a state-tracking problem. Linking each update to the corresponding existing knowledge and explicitly recording its state transitions in an evolution log allows the retriever to directly identify and exclude invalid information. This reduces reliance on the generation model to distinguish invalid evidence after retrieval. Based on this insight, we propose EvoLog, a log-driven RAG framework for dynamic knowledge bases. EvoLog preserves original documents as direct 
    
[^51]: 语法何时有助于量子自然语言处理？一项关于印地语情感与否定结构的受控研究

    When Does Grammar Help Quantum Natural Language Processing? A Controlled Study of Hindi Sentiment and Negation

    [https://arxiv.org/abs/2612.30698](https://arxiv.org/abs/2612.30698)

    本文通过严格的受控实验证明，DisCoCat式量子自然语言处理中的语法结构在印地语情感与否定任务上并不能带来预测性能的提升，并从理论上证明量子残差电路仅能对约13.4%的输入产生预测影响。

    

    DisCoCat传统下的量子自然语言处理（QNLP）利用语法约简来组合词表示。然而，这种结构是否真的能提升预测性能，而不仅仅是定义一个量子电路，仍是一个有待实证检验的问题。我们使用700个手工标注的句子（涵盖七种句式结构，其中696个通过语法验证）来研究印地语情感分析任务。我们采用一个固定宽度的混合分类器，将冻结的词汇模型与语法条件化的量子残差相结合。在五个随机种子、两种量子比特宽度和八种评估设置的条件下，96组匹配比较中没有任何一组检测到语法带来的收益。30对否定句样例同样未显示出改进。仅使用词汇分类器的性能与混合模型相差不超过0.01的宏F1值，而量子电路仅编码了16至26种不同的交互模式。我们为该残差设计证明了一个预测稳定性边界：仅有13.4%的评估输入落在量子电路可能改变预测结果的区间内。（原文摘要在此处截断）

    arXiv:2612.30698v1 Announce Type: new  Abstract: Quantum natural language processing (QNLP) in the DisCoCat tradition uses grammatical reductions to compose word representations. Whether that structure improves prediction, rather than merely defining a circuit, remains an empirical question. We examine Hindi sentiment using 700 manually typed sentences across seven constructions, of which 696 pass grammatical verification. A fixed-width hybrid classifier couples a frozen lexical model to a grammar-conditioned quantum residual. Across five seeds, two qubit widths and eight evaluation settings, none of 96 matched comparisons detects a grammar benefit. Thirty negation pairs likewise show no improvement. The lexical classifier alone lies within 0.01 macro-F1 of the hybrids, while the circuit encodes only 16--26 distinct interaction patterns. We prove a prediction-stability bound for the residual design: only 13.4\% of evaluated inputs lie within the band in which the circuit can change the
    
[^52]: OmniRefill：在全模态视频中回收音频KV预算以实现主动视觉回填

    OmniRefill: Reclaiming Audio KV Budgets for Active Visual Refilling in Omni-Modal Videos

    [https://arxiv.org/abs/2612.30684](https://arxiv.org/abs/2612.30684)

    提出无需训练的OmniRefill框架，通过丢弃低重要性音频token、用密集视觉帧回填释放的KV槽位并结合逆熵融合，主动重分配音视频缓存预算，以更少的KV缓存超越全KV准确率并显著提升长视频理解性能。

    

    统一的全模态语言模型在共享的键值缓存中同时存储密集的音频流和稀疏的视频帧。现有的无需训练的压缩器只能剪除已缓存的token，无法恢复被遗漏的视觉细节。通过跨三代模型的实验，白盒探针和随机驱逐对照实验揭示了瓶颈所在：音频token占据了音视频槽位的61.9%至77.8%，并按比例挤占了视觉注意力。为了逆转这种权衡，我们提出了OmniRefill，一个无需训练的主动KV预算重分配框架。OmniRefill就地丢弃低重要性的音频token，按单调顺序用密集的局部帧回填释放的槽位，并通过逆熵融合合并全局与局部预测。在三个基准测试中，OmniRefill仅使用0.835倍的活跃KV就超越了全KV的准确率，并在长视频上仅用0.449倍的KV就取得了+4.52分的性能提升。在所有十二个匹配的实验设置中，它还超越了三个近期的全模态压缩器。

    arXiv:2612.30684v1 Announce Type: cross  Abstract: Unified omni-modal language models store dense audio streams and sparse video frames in a shared key-value (KV) cache. Existing training-free compressors only prune cached tokens and cannot recover missed visual details. Across three model generations, white-box probes and random-eviction controls reveal the bottleneck: audio tokens occupy 61.9% to 77.8% of audio-visual slots and proportionally crowd out visual attention. To reverse this trade-off, we propose OmniRefill, a training-free framework for active KV budget reallocation. OmniRefill drops low-importance audio tokens in place, refills freed slots with dense local frames in monotonic order, and merges global and local predictions via inverse-entropy fusion. Across three benchmarks, OmniRefill surpasses full-KV accuracy at 0.835x active KV and gains +4.52 points on long videos using only 0.449x KV. It also outperforms three recent omni-modal compressors across all twelve matched-
    
[^53]: 门控任务算术：在模型合并中控制任务特定的输入信息流

    Gated Task Arithmetic: Controlling Task-Specific Input Information Flow in Model Merging

    [https://arxiv.org/abs/2612.30663](https://arxiv.org/abs/2612.30663)

    提出门控任务算术（GTA），通过为每个任务向量引入任务特定的输入门（PSI-Gate）来控制输入信息流，在无数据模型合并中保留自身任务的输入表示并抑制其他任务带来的干扰。

    

    无数据模型合并（data-free model merging）将多个微调后的模型合并为一个单一模型，而无需访问原始训练数据。一个核心挑战是在减少任务向量之间干扰的同时保留任务特定的知识。现有方法通常直接修改任务向量，而没有显式控制它们作用于哪些输入表示，因此合并后每个任务向量可能会作用于与其他任务相关的表示。我们提出了门控任务算术，它为每个任务向量 τ_t 分配一个任务特定的输入门 G_t。GTA 构造门控任务向量 τ̃_t = τ_t G_t，并对这些门控任务向量求和。每个任务保留与干扰抑制门（PSI-Gate）旨在保留其自身任务的输入表示，同时抑制其他任务的输入表示。我们从每个任务向量的缩放右奇异向量中推导出替代输入，并从单位矩阵开始……

    arXiv:2612.30663v1 Announce Type: cross  Abstract: Data-free model merging combines multiple fine-tuned models into a single model without access to the original training data. A central challenge is to preserve task-specific knowledge while reducing interference among task vectors. Existing methods typically modify task vectors without explicitly controlling which input representations they act on. After merging, each task vector may therefore act on representations associated with other tasks. We propose Gated Task Arithmetic (GTA), which assigns a task-specific input gate $G_t$ to each task vector $\tau_t$. GTA forms the gated task vector $\widetilde{\tau}_t = \tau_t G_t$ and sums the gated task vectors. Each task-preserving and interference-suppressing gate (PSI-Gate) aims to preserve input representations of its own task while suppressing those of other tasks. We derive surrogate inputs from the scaled right singular vectors of each task vector. Starting from the identity matrix, 
    
[^54]: THIRD-ARC：诊断LLM智能体在规则未知的交互游戏中的感知瓶颈

    THIRD-ARC: Diagnosing Perceptual Bottlenecks of LLM Agents in Interactive Games with Unknown Rules

    [https://arxiv.org/abs/2612.30616](https://arxiv.org/abs/2612.30616)

    THIRD-ARC框架通过LLM裁判对比智能体报告与自动标注的屏幕变化来诊断LLM智能体在规则未知的交互游戏中的感知瓶颈，并通过干预实验证明修复感知错误能提升报告准确性和关卡达成度。

    

    我们提出了THIRD-ARC，一个通过LLM智能体的动作选择报告来评估其感知能力的框架，使用ARC-AGI-3中的文本整数网格观察，ARC-AGI-3是一个规则、控制和目标均未知的交互游戏基准测试。该框架自动标注屏幕变化，并使用LLM裁判将这些变化与智能体的报告进行对比，识别遗漏、不准确的描述和缺乏依据的断言；它评估的是智能体所写的内容，而非其内部状态。在四个模型中，错误因模型和变化类型而异；即使是明确报告的变化有时也会被错误描述。为了检验检测到的错误是否阻碍进展，我们从相同的状态和历史记录恢复执行，分别在有和没有一条描述所选未报告或误报告变化的消息的情况下进行。该干预措施提高了所选变化的报告准确性，并提升了Qwen3.8-Max和Opus5的总体关卡达成度，与诊断结果一致。

    arXiv:2612.30616v1 Announce Type: new  Abstract: We introduce THIRD-ARC, a framework for evaluating LLM agents' perception via their action-selection reports, using textual integer-grid observations in ARC-AGI-3, which is a benchmark of interactive games with unknown rules, controls, and goals. It automatically labels screen changes and uses an LLM judge to compare them with agents' reports, identifying omissions, inaccurate descriptions, and unsupported claims; it evaluates what agents write, not their internal states. Across four models, errors vary by model and change type; even explicitly reported changes are sometimes misdescribed. To test whether detected errors hinder progress, we resume execution from identical states and histories, with and without a message describing a selected unreported or misreported change. The intervention improves reporting accuracy for the selected changes and increases aggregate level attainment in both Qwen3.8-Max and Opus5, consistent with the diag
    
[^55]: 从人类到视觉语言模型的规范推理

    Normative Reasoning from Humans to Vision-Language Models

    [https://arxiv.org/abs/2612.30604](https://arxiv.org/abs/2612.30604)

    该论文提出了包含1,420段第一人称视频的NoRA基准，用于评估视觉语言模型在日常生活中识别和论证合理行动的能力，发现现有模型虽能识别事实并给出合理行动，但常忽略合理替代方案或缺乏事实支撑，而基于NoRA标注的微调可有效提升模型的行动一致性与事实依据能力。

    

    视觉语言模型能够识别场景中正在发生的事情，却可能无法察觉一个人有理由在接下来做什么。借鉴实践推理哲学、道德理论以及“理性人”标准，我们探究视觉语言模型在日常生活情境中识别和论证合理行动的能力有多强。我们提出了NoRA，一个包含1,420段第一人称视频片段的基准数据集。模型需要提出候选的下一步行动，并通过一个将可见事实、理由和行动关联起来的图来论证每个行动。在12个视觉语言模型的评估中，模型通常能够识别相关事实并提出合理的行动，但往往会忽略合理的替代方案，或无法将每个行动与支持它的事实联系起来。随后，我们在模型生成的NoRA标注上对参数量为2B、4B、9B和27B的Qwen3.5模型进行微调。在190个人工标注的测试片段中，所有八个模型检查点均产生有效图的那67个片段上，微调提升了行动一致性、事实依据性和论证支持能力……

    arXiv:2612.30604v1 Announce Type: cross  Abstract: Vision-language models (VLMs) can recognize what is happening in a scene yet miss what a person has reason to do next. Drawing on the philosophy of practical reasoning, moral theory, and the reasonable person standard, we ask how well VLMs can identify and justify reasonable actions in everyday situations. We present NoRA, a benchmark of 1,420 first-person video clips. Models propose candidate next actions and justify each one through a graph linking visible facts, reasons, and actions. Across 12 VLMs, models often recognize relevant facts and propose plausible actions but overlook reasonable alternatives or fail to connect each action to the facts that support it. We then fine-tune Qwen3.5 models with 2B, 4B, 9B, and 27B parameters on model-generated NoRA annotations. On the 67 of 190 human-annotated test clips for which all eight checkpoints produced valid graphs, fine-tuning improves action alignment, factual grounding, and support 
    
[^56]: 《上下文还是迷你标签？无标签文本在LLM分类中的效用与局限》

    Context or Mini-Labels? The Utility and Limits of Unlabeled Text in LLM Classification

    [https://arxiv.org/abs/2612.30587](https://arxiv.org/abs/2612.30587)

    该论文通过涵盖三个数据集、三个LLM和三种检索深度的系统实验发现，从同一语料库检索无标签文本作为上下文仅在小型模型上带来显著分类收益，且其效用主要来自语义近邻间的标签一致性而非语义相似性本身，揭示了无标签上下文在LLM分类中的价值与局限。

    

    大型语言模型（LLMs）可以将无标签文本作为自然语言上下文用于分类任务，而无需更新其参数。受社会科学研究中上下文作用的启发，我们检验了来自同一语料库的无标签文本是否能改进分类性能，实验涵盖三个数据集、三个LLM和三种检索深度。在主实验的81项指标比较中，有21项的95%配对自助法（bootstrap）置信区间完全高于零，且全部出现在小模型上。检索更多文本的效果因任务而异。在各数据集中，语义近邻共享目标标签的频率高于独立性假设下的预期。在九个模型-数据集组合中的七个，标签一致性与分类正确性呈明显正相关；而语义相似性在任何组合中均未表现出这种关联。增加上下文仅在其中一个组合中明显强化了与标签一致性的关联。这些发现表明（原摘要在此处截断）。

    arXiv:2612.30587v1 Announce Type: new  Abstract: Large language models (LLMs) can use unlabeled text as natural language context for classification without updating their parameters. Motivated by the role of context in social science research, we examine whether unlabeled texts from the same corpus improve classification across three datasets, three LLMs, and three retrieval depths. Of the 81 metric comparisons in the main experiment, 21 yielded 95% paired bootstrap intervals entirely above zero, all for the small model. The effect of retrieving more texts varied by task. Across datasets, semantic neighbors shared the target label more often than expected under independence. In seven of the nine model-dataset combinations, label agreement showed a clear positive association with classification correctness. Semantic similarity showed no such association in any combination. Adding context clearly strengthened the association with label agreement in only one combination. These findings su
    
[^57]: DeeperSWE：相同代码仓库，更深层次的任务，面向编程智能体

    DeeperSWE: Same Repository, Deeper Tasks for Coding Agents

    [https://arxiv.org/abs/2612.30583](https://arxiv.org/abs/2612.30583)

    该论文提出SWE-Carve，一种无需调用大语言模型、基于调用图追踪的确定性任务扩展方法，能在保留原始问题描述、测试补丁和Docker环境的前提下，从现有基准和强化学习数据集中自动生成多难度级别的更深编程任务。

    

    仓库级编程基准测试和强化学习（RL）数据集大量从拉取请求中提取任务，其中修复往往只涉及一两个函数，因为周围的辅助逻辑已经存在。随着智能体掌握了这些局部化修复，基准测试失去了区分能力，组内强化学习奖励方差也随之消失；而收集新的拉取请求或合成任务规范则面临提示词与测试不匹配、奖励作弊以及高昂容器搭建成本等风险。我们提出SWE-Carve，这是一种确定性方法，可以在保留问题描述、测试补丁和基础Docker环境的前提下，从现有基准测试和强化学习数据集中扩展出更多任务。给定一个能够通过测试的参考补丁，SWE-Carve在不调用大语言模型的情况下追踪调用图并运行测试，以识别那些被移除后会导致测试失败的支撑函数。从基础提交中移除不同比例的这类函数，即可创建多个难度级别，要求智能体……（原文摘要在此处截断）

    arXiv:2612.30583v1 Announce Type: cross  Abstract: Repository-level coding benchmarks and reinforcement learning (RL) datasets draw many tasks from pull requests where fixes touch only one or two functions because surrounding helper logic is already in place. As agents master these localized fixes, benchmarks lose discriminative power and within-group RL reward variance vanishes, while collecting new pull requests or synthesizing specifications risks prompt-test mismatch, reward hacking, and costly container setup. We introduce SWE-Carve, a deterministic method that expands tasks from existing benchmarks and RL datasets while preserving the issue description, test patch, and base Docker environment. Given a passing reference patch, SWE-Carve traces the call graph and runs tests without invoking an LLM to identify supporting functions whose removal breaks passing tests. Removing varying fractions of these functions from the base commit creates multiple difficulty levels where agents mus
    
[^58]: 面向低资源数据到文本生成的检索增强模块化提示微调

    Retrieval-Augmented Modular Prompt Tuning for Low-Resource Data-to-Text Generation

    [https://arxiv.org/abs/2612.30538](https://arxiv.org/abs/2612.30538)

    该论文提出了一种检索增强的模块化提示微调方法，以解决低资源数据到文本生成中数据稀疏、提示设计与搜索困难以及幻觉等问题。

    

    数据到文本生成任务是指将数据（通常以属性-值对的形式给出）转化为自然语言描述。尽管该任务与许多不同的数据领域相关——超越了传统上已被充分研究的天气预报、餐厅推荐和体育报道等任务——但数据到文本生成方法在适用性上的一个主要挑战通常是数据稀疏性。对于许多应用而言，可用于训练模型的属性-值输入和目标语言输出形式的训练数据极其有限。鉴于这种数据稀疏的设定，最近开发的提示方法似乎最适合解决数据到文本任务，因为与微调方法不同，它们不需要大量的训练数据。然而，基于提示的方法也面临挑战，因为 a) 提示的设计和搜索并非易事；b) 由于这些方法的强归纳偏置，可能会出现幻觉问题……

    arXiv:2612.30538v1 Announce Type: new  Abstract: Data-to-text (D2T) generation describes the task of verbalizing data, often given as attribute-value pairs. While this task is relevant for many different data domains beyond the traditionally well-explored tasks of weather forecasting, restaurant recommendations, and sports reporting, a major challenge to the applicability of data-to-text generation methods is typically data sparsity. For many applications, there is extremely little training data in terms of attribute-value inputs and target language outputs available for training a model. Given the sparse data setting, recently developed prompting methods seem most suitable for addressing D2T tasks since they do not require substantial amounts of training data, unlike finetuning approaches. However, prompt-based approaches are also challenging, as a) the design and search of prompts are non-trivial; and b) hallucination problems may occur because of the strong inductive bias of these m
    
[^59]: 通过波斯语典故评估大语言模型的文化知识与推理能力

    Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions

    [https://arxiv.org/abs/2612.30536](https://arxiv.org/abs/2612.30536)

    本文提出基于波斯文学典故的评估框架，发现大语言模型虽具备扎实文化知识和较高选择题准确率，但在开放式典故识别任务（尤其是间接引用）中表现显著下降，推理优化模型泛化更好而蒸馏模型退化明显。

    

    典故识别是一项需要在语境中激活文化知识的任务，它是检验大语言模型在开放式、比喻性场景中运用已存储信息能力的重要测试。我们提出了一个评估波斯文学典故的框架，包括（1）古典诗歌注释和（2）在新颖语境中融入典故的LLM生成文本。通过结合知识评估、多项选择任务和开放式识别，我们分析模型的失败究竟源于知识缺口还是激活挑战。对十一个大语言模型的评估揭示了一个显著发现：模型展现出扎实的基础知识和较高的多项选择准确率，但在开放式任务中的表现大幅下降，尤其是对间接引用的理解。针对推理优化的模型能更好地泛化到新语境，而蒸馏模型在文化推理方面则表现出明显的退化。这一差距凸显了大语言模型在文化知识运用方面的局限性（摘要原文在此截断）。

    arXiv:2612.30536v1 Announce Type: cross  Abstract: Allusion recognition, a task demanding contextual activation of cultural knowledge, serves as a critical test of LLMs' ability to deploy stored information in open-ended, figurative settings. We introduce a framework for evaluating Persian literary allusions through (1) classical poetry annotations and (2) LLM-generated texts incorporating allusions in novel contexts. By combining knowledge assessments, multiple-choice tasks, and open-ended recognition, we analyze whether failures stem from knowledge gaps or activation challenges. Evaluations across eleven LLMs highlight a notable observation: models exhibit strong foundational knowledge and high multiple-choice accuracy, yet performance drops substantially in open-ended tasks, especially for indirect references. Reasoning-optimized models generalize better to novel contexts, whereas distilled models show marked degradation in cultural reasoning. The gap underscores that LLMs' limitati
    
[^60]: R$^2$-Transfer：基于证据的言语反思用于跨城市少样本预测

    R$^2$-Transfer: Evidence-Grounded Verbal Reflection for Cross-City Few-Shot Forecasting

    [https://arxiv.org/abs/2612.30525](https://arxiv.org/abs/2612.30525)

    本文提出R$^2$-Transfer框架，通过知识库检索、显式推理轨迹、条件性言语记忆以及有界检查与回滚机制，解决跨城市少样本预测中的归因模糊和编辑适用性不确定问题，在三个基准的18项评估中有15项超越现有最先进方法。

    

    跨城市少样本预测旨在将时空知识迁移到数据稀缺的城市，然而在目标城市反馈有限的情况下进行适配时，面临归因模糊和编辑适用性不确定的难题。本文提出了R$^2$-Transfer，一个基于证据的言语反思框架，能够从跨城市错误中可靠地学习。具体而言，为解决归因模糊问题，R$^2$-Transfer从知识库中检索对齐条目，并生成带有显式推理轨迹的预测，将针对性更新建立在可验证的证据之上。为解决适用性不确定的问题，R$^2$-Transfer将特定情境的经验教训存储为条件性言语记忆，针对反复出现的偏差优化提示词，并通过有界检查和回滚机制过滤不稳定的编辑。在三个跨城市基准上的评估显示，R$^2$-Transfer在18项少样本评估中的15项上超越了最先进的基线方法。进一步的分析证实了推理的必要性。

    arXiv:2612.30525v1 Announce Type: new  Abstract: Cross-city few-shot forecasting transfers spatio-temporal knowledge to data-scarce cities, yet adaptation under limited target-city feedback faces attribution ambiguity and uncertain edit applicability. In this paper, we propose R$^2$-Transfer, an evidence-grounded verbal reflection framework that learns reliably from cross-city errors. Specifically, to resolve attribution ambiguity, R$^2$-Transfer retrieves aligned entries from a knowledge base and generates forecasts with explicit reasoning traces, grounding targeted updates in verifiable evidence. To address uncertain applicability, R$^2$-Transfer stores context-specific lessons as conditional verbal memories, refines prompts for recurring biases, and filters unstable edits via bounded checks and rollback. Evaluated on three cross-city benchmarks, R$^2$-Transfer outperforms state-of-the-art baselines on 15 of 18 few-shot evaluations. Further analyses confirm the necessity of reasoning
    
[^61]: NewsLabs 排行榜：以新闻工作者的实际工作评估语言模型

    The NewsLabs Leaderboard: Evaluating Language Models on the Work of Journalists

    [https://arxiv.org/abs/2612.30496](https://arxiv.org/abs/2612.30496)

    NewsLabs 排行榜通过重放新闻编辑室中编辑的真实请求，从事实、引语、链接、结构、长度和风格六个维度评估语言模型完成新闻工作的实际可用性。

    

    一个将语言模型嵌入写作工具的新闻编辑室需要知道：该模型生成的新闻报道有多少可以不经修改直接发布，编辑需要等待多长时间，以及成本是多少。通用基准无法回答这些问题，而对消费级助手（AI 助手）的审计只能表明存在问题，却无法指明应选用哪个模型。我们介绍了 NewsLabs 排行榜背后的方法，该方法直接在新闻工作本身上对模型进行评测。测试实例是编辑在 NewsLabs 产品中提出的真实请求，以产品发送时的原始形态捕获，并原封不动地重放给每个模型。每个请求都自带对正确答案的定义（包括信息来源、报道的结构与长度，以及新闻编辑室的内部风格规范），我们将这些定义转化为六个方面的检查：事实、引语、链接、结构、长度和风格。检查分为三个阶段：程序负责判定所有可计数或可解析的内容；基于模型的裁判负责回答范围狭窄的具体问题……

    arXiv:2612.30496v1 Announce Type: cross  Abstract: A newsroom that puts a language model behind a writing tool needs to know how often that model's stories can be published without correction, how long an editor waits for them and what they cost. General benchmarks answer none of these questions, and audits of consumer assistants show that a problem exists without saying which model to use. We describe the method behind the NewsLabs Leaderboard, which measures models on the work itself. The test instances are requests that editors made in the NewsLabs product, captured as the product sent them and replayed unchanged to every model. Each request carries its own definition of a correct answer (its sources, the structure and length of the story and the newsroom's house style), which we turn into checks in six areas: facts, quotes, links, structure, length and style. Checking has three stages. A program decides everything that can be counted or parsed; a model-based judge answers narrow qu
    
[^62]: RIGI-1：爬山式医学

    RIGI-1: Hill-Climbing Medicine

    [https://arxiv.org/abs/2612.30445](https://arxiv.org/abs/2612.30445)

    RIGI-1是一个1220亿参数的医疗助手，通过将模拟病历、临床指南和现有数据集转化为自动评分任务的训练流水线，在九项医学基准上平均得分72.9，以约十五分之一的成本媲美GPT-6.1 Sol，成为最强开源医学模型。

    

    我们推出了RIGI-1，一个面向医疗专业人员的1220亿参数助手，其性能可与前沿模型媲美。在九项医学基准测试中（其中七项为公开基准），RIGI-1平均得分72.9，相比其基础模型Qwen3.5-122B的64.4分显著提升，与评测中得分最高的模型GPT-6.1 Sol相差不到1.4分。在我们评测的开源权重医学模型中，RIGI-1的平均得分最高，甚至超过了参数量是其数倍的模型。在MEDEC、NOHARM、AgentClinic和SCT-Public基准上，它在所有被评测模型中得分最高。其估算的每token服务成本约为GPT-6.1 Sol API价格的十五分之一。为了给医疗专业人员的复杂、开放式工作提供可靠的训练信号，我们开发了一套流水线，将模拟病历、临床指南和现有数据集转化为可自动评分的任务。我们与医疗专业人员共同设计了53个任务族，涵盖超过50万个数据（原文在此处截断）。

    arXiv:2612.30445v1 Announce Type: cross  Abstract: We present RIGI-1, a 122B-parameter assistant for healthcare professionals that rivals frontier models. Across nine medical benchmarks, seven of them public, RIGI-1 scores 72.9 on average, up from 64.4 for its base model, Qwen3.5-122B, and within 1.4 points of GPT-6.1 Sol, the highest-scoring model in our evaluation. RIGI-1 has the highest mean score among the open-weight medical models we evaluate, including one several times its size. On MEDEC, NOHARM, AgentClinic and SCT-Public, it scores highest of all models evaluated. Its estimated serving cost per token is about one-fifteenth of the API price for GPT-6.1 Sol. To obtain a reliable training signal for the complex, open-ended work of healthcare professionals, we develop a pipeline that turns simulated patient records, clinical guidelines and existing datasets into automatically scored tasks. Together with healthcare professionals, we design 53 task families with more than 500,000 d
    
[^63]: 面向自然逻辑的交叉编码器：数据与模型

    Cross Encoders for Natural Logic: Data and Models

    [https://arxiv.org/abs/2612.30435](https://arxiv.org/abs/2612.30435)

    该论文构建了首个用于自然逻辑七种关系的训练语料库（结合人工标注、LLM标注与精确计算的合成数据），并据此训练交叉编码器来预测这些细粒度逻辑关系，其中LLM标注显著提升了各项逻辑关系测试的性能。

    

    自然语言推理几乎总是被视为具有蕴含、矛盾和中性三种标签的三分类任务。而自然逻辑则区分七种关系，例如将等价与蕴含区分开，将一个句子的否认与仅仅不相容区分开，但目前几乎没有可用于学习这些关系的数据。我们从现有的三分类数据集和同义改写数据集构建了一个七分类训练语料库。每个人工标注确定一组可能的关系，由大语言模型决定其中哪个关系成立。我们还添加了通过逻辑运算构造的句子对，以及一个带有精确计算标签的合成语料库。在该语料库上，我们训练了交叉编码器，使其直接预测七种关系、通过自然逻辑的四个基本要素进行预测，或两者兼有，并采用一种能从标签集合中学习的损失函数。实验表明，LLM标注显著改善了对逻辑关系的每一项测试，而标签集合的作用甚微。将基本要素内置于模型中……

    arXiv:2612.30435v1 Announce Type: cross  Abstract: Natural language inference is almost always treated as a three-way task with the labels entailment, contradiction and neutral. Natural logic distinguishes seven relations instead, separating for example equivalence from entailment and the denial of a sentence from a merely incompatible sentence, but there is almost no data to learn them from. We build a seven-way training corpus from existing three-way and paraphrase datasets. Each human annotation fixes a set of possible relations, and an LLM decides which member of the set holds. We add pairs manufactured by logical operations and a synthetic corpus with exactly computed labels. On this corpus we train cross-encoders that predict the seven relations directly, through the four primitives of natural logic, or both, with a loss that learns from label sets. The LLM labels clearly improve every test of logical relations, while label sets add little. Building the primitives into the model 
    
[^64]: VQ-LLMTS：基于向量量化的大语言模型用于时间序列预测与理解

    VQ-LLMTS: Vector Quantization-based Large Language Models for Time Series Forecasting and Understanding

    [https://arxiv.org/abs/2612.30433](https://arxiv.org/abs/2612.30433)

    VQ-LLMTS通过残差向量量化将层次化时间编码注入大语言模型的输入输出词表，实现了时间序列预测与文本理解的统一建模，在M4等基准上取得了有竞争力的预测精度。

    

    将连续时间序列与离散的语言模型词表相集成，需要一种既能支持数值模式又能支持文本上下文的表示方法。我们提出VQ-LLMTS，它通过残差向量量化学习层次化的时间编码，并将其添加到大语言模型（LLM）的输入和输出词表中。一个混合合成生成器用于训练时间码本，随后在合成任务和真实世界单变量序列上进行联合的下一词元对齐训练。该生成模型通过共享的输出头同时生成文本和时间词元；另一个单独适配的回归变体则提供数值预测。评估区分了三种设定：仅使用历史数据、使用基于历史预测的文本、以及使用由目标导出的oracle文本。在M4数据集上，回归变体在不使用未来文本时达到加权OWA 0.8685，使用PatchTST预测的L2上下文时达到0.8485，尽管增益在不同数据集间有所差异，且新加入的TOTEM基线总体上仍然更强。该模型也在……（原文摘要此处截断）

    arXiv:2612.30433v1 Announce Type: new  Abstract: Integrating continuous time series with a discrete language-model vocabulary requires a representation that supports both numerical patterns and textual context. We propose VQ-LLMTS, which learns hierarchical temporal codes through residual vector quantization and adds them to an LLM's input and output vocabulary. A hybrid synthetic generator trains the temporal codebooks, followed by joint next-token alignment on synthetic tasks and real-world univariate series. The generative model produces text and temporal tokens through a shared head; a separately adapted regression variant provides numerical forecasts. Evaluation distinguishes history-only, history-predicted text, and target-derived oracle text. On M4, the regression variant achieves weighted OWA 0.8685 without future text and 0.8485 with PatchTST-predicted L2 context, although gains vary across datasets and the added TOTEM baseline remains stronger overall. The model also leads fi
    
[^65]: 在关键处分支：面向高效智能体搜索的自适应束搜索

    Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search

    [https://arxiv.org/abs/2612.30423](https://arxiv.org/abs/2612.30423)

    提出自适应束搜索，在真正需要分支的地方自适应分配推理算力，其 Generate-to-Target 变体仅用约 0.2 倍的算力即可匹敌标准束搜索，大幅提升智能体搜索的效率。

    

    高效的智能体搜索至关重要，因为网页问答工具和深度研究助手在处理复杂搜索问题时会将推理与工具调用交替进行。束搜索等测试时扩展方法通过在每一轮花费更多推理算力来探索候选动作，从而提升智能体的准确性。但在智能体搜索中，这代价高昂，因为每个候选都可能发起自己的工具调用并生成很长的轨迹。这些成本中有很大一部分被浪费了：模型会重复自己，导致不同的轨迹往往遵循相似的路径并采取几乎相同的动作。挑战在于如何扩展推理规模的同时保持低成本。我们提出自适应束搜索，它能在需要的地方自适应地分配算力。我们在一系列搜索基准和模型上比较了自适应束搜索的不同变体，发现 Generate-to-Target（一种持续采样候选直到满足多样性标准的方法）能以标准束搜索约 0.2 倍的推理算力达到与之相当的性能。

    arXiv:2612.30423v1 Announce Type: cross  Abstract: Efficient agentic search matters as web answer tools and deep-research assistants interleave reasoning with tool calls on complex search problems. Test-time scaling methods such as beam search raise agent accuracy by spending more inference compute to explore candidate actions at every turn. In agentic search this is costly, because each candidate can issue its own tool calls and grow a long trajectory. Much of this cost is wasted: models repeat themselves, so different trajectories often follow similar paths and take near-identical actions. The challenge is to scale inference while keeping costs low. We propose adaptive beam search, which allocates compute adaptively where it is needed. We compare different variants of adaptive beam search across a range of search benchmarks and models, and find that Generate-to-Target, a method that samples candidates until a diversity criterion is satisfied, matches standard beam search at 0.2x of i
    
[^66]: DiffAR：块内自回归解码实现高效扩散语言模型

    DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2612.30417](https://arxiv.org/abs/2612.30417)

    DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。

    

    掩码扩散语言模型能够跨位置并行生成，但在相同训练计算量下仍落后于自回归（AR）模型，并且当每步同时生成多个token时性能会下降。这两种代价都源于已知的性质：掩码扩散训练将AR损失在所有解码顺序上取平均，而并行生成至少会产生与其条件多元互信息相当的误差。我们提出DiffAR，在AR架构内部将这两种角色分离：一个双向编码器并行表示每个被掩码的块，一个因果解码器在双流目标下按顺序生成token，该目标将去噪与精确的下一token监督配对。在1B规模下，DiffAR在六个任务的平均成绩上与GPT-1B相当，同时在块刷新模式下解码速度提升1.97倍；而在相同权重下逐token刷新编码器则超越了GPT-1B。在相同训练token数下扩展至16B规模，这种token刷新的优势在预训练和中期训练阶段均得以延续。

    arXiv:2612.30417v1 Announce Type: cross  Abstract: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtrai
    
[^67]: 少问，问对：评估单专科与多专科临床LLM智能体的多轮问诊能力

    Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents

    [https://arxiv.org/abs/2612.30413](https://arxiv.org/abs/2612.30413)

    本文首次将单智能体与多专科（多智能体）临床LLM框架从考试式选择题基准迁移到真实的多轮问诊场景中进行评估，衡量其性能下降，填补了多智能体临床框架缺乏现实问诊评估的空白。

    

    LLM医生因其易获得性、速度快和成本低而日益流行。然而，大多数评估它们的基准是考试风格的多项选择题（MCQ）——即完整病历从一开始就完全可得，并且提供4个选项。相比之下，在真实的临床环境中，患者带着初始主诉前来就诊，临床医生需要通过提问来挖掘关键的病例信息以作出诊断，即多轮对话。已有若干工作考察了从考试风格基准到没有4个答案选项的现实多轮场景（即自由文本评估）之间的性能下降。近来，模拟医院的多智能体临床LLM框架——由多个分别专精于不同医学领域的智能体组成——已成为LLM医学诊断的新标准。然而，多智能体框架此前仅在考试风格基准上被评估。为弥补这一不足，我们测量了单智能体和多智能体在从……（摘要在此处截断）

    arXiv:2612.30413v1 Announce Type: cross  Abstract: LLM doctors are increasingly popular due to their accessibility, speed and low cost. However, most benchmarks evaluating them are exam-style MCQs - where the full case history is available ab initio and 4 options are provided. Whereas, in the real clinics, patients arrive with an initial complaint, and clinicians ask questions to uncover key case information to make a diagnosis i.e. a multi-turn conversation. Several works examine the drop in performance from exam-style benchmarks to realistic multi-turn settings without 4 answer choices (i.e. free text evaluation). Recently, Multi-agent clinical LLM frameworks, which mimic a hospital -- with various agents specializing in different fields of medicine -- have emerged as the new standard for LLM medical diagnosis. However, Multi-agent frameworks have only been evaluated on exam-style benchmarks. Remedying this, we measure the deterioration of single and multi-agents when switching from 
    
[^68]: CueMem：在大型图像集合中发现共享视觉线索

    CueMem: Discovering Shared Visual Cues in Large Image Collections

    [https://arxiv.org/abs/2612.30400](https://arxiv.org/abs/2612.30400)

    本文定义了免查询的共享视觉线索发现这一新任务，提出诊断基准CueSel与方法CueMem，后者通过将VLM内部的查询/键交互转化为线索记忆，在大型图像集合中发现基于共享视觉线索的图像子集。

    

    大型视觉集合中蕴含着超越图像主要内容、将不同图像联系起来的重复性证据，这有助于集合层面的组织与探索。在本文中，我们定义了“免查询的共享视觉线索发现”任务：给定一个大型图像集合，模型必须识别出基于重复出现且可解释的视觉线索的图像子集，并描述每个子集共享的内容，而无需针对特定线索的查询或预定义的线索清单。传统视觉语言模型（VLM）需要在日益增多的干扰项中恢复稀疏的重复证据，然而标准的token级监督并不能直接将支持图像与无关图像区分开来。为了研究这一问题，我们引入了CueSel，一个包含4000个打包集合和73000个人工筛选的线索组的诊断基准，涵盖物体、外观、实例和场景等线索类型。为了克服缺乏显式支持建模的问题，我们提出了CueMem，它将VLM内部的查询/键交互转化为线索（摘要在此处截断）

    arXiv:2612.30400v1 Announce Type: cross  Abstract: Large visual collections contain recurring evidence that links images beyond their dominant content, enabling collection-level organization and exploration. In this paper, we define query-free shared visual cue discovery: given a large image collection, a model must identify image subsets grounded in recurring, interpretable visual cues and describe what each subset shares, without cue-specific queries or a predefined cue inventory. Conventional VLMs must recover sparse recurring evidence amid increasingly many distractors, yet standard token-level supervision does not directly separate supporting images from irrelevant ones. To study this problem, we introduce CueSel, a diagnostic benchmark with 4k packed collections and 73k human-filtered cue groups spanning object, appearance, instance, and scene cues. To overcome the lack of explicit support modeling, we propose CueMem, which transforms internal VLM query/key interactions into cue-
    
[^69]: 多智能体系统能否通过讨论合成知识？分布式知识环境下的论证性推理分析

    Can Multi-Agent Systems Synthesize Knowledge through Discussions? Analyzing Argumentative Reasoning in Distributed Knowledge Settings

    [https://arxiv.org/abs/2612.30367](https://arxiv.org/abs/2612.30367)

    该论文提出通过“通信游戏”评估多智能体系统在分布式知识场景下的知识合成能力，发现MAS的讨论并不能持续超越拥有完整知识的单智能体，并识别出论证推理、多样化方案探索和答案正确性三个关键影响因素。

    

    基于语言模型的多智能体系统（MAS）近来在知识密集型任务上展现出了优于单智能体系统的性能表现。然而，当前的评估大多是在不需要知识合成的场景下对MAS进行测评的，因为每个智能体都拥有解决任务所需的完整知识。我们旨在通过提出“通信游戏”来填补知识合成评估方面的空白，在这些游戏中，智能体必须区分并关联各自的个体知识。我们的方法通过智能体之间的提示级（prompt-level）讨论来实现通信游戏。结果表明，具有分布式知识的MAS并不能持续达到拥有完整知识的单智能体所能实现的性能水平。我们研究了深思熟虑的讨论如何影响决策过程，并假设有三个因素在其中发挥作用：一般性的论证推理能力、对多样化解决方案的探索，以及答案的正确性。对生成的对话进行的人工分析表……

    arXiv:2612.30367v1 Announce Type: cross  Abstract: Language model-based multi-agent systems (MAS) have recently demonstrated performance gains over single-agent systems on knowledge-intensive tasks. However, current evaluations mostly assess MAS in settings that do not require knowledge synthesis, as each agent has complete knowledge to solve a task. We aim to bridge the gap of knowledge synthesis evaluation by proposing communication games, where agents must distinguish and relate their individual knowledge. Our approach realizes communication games by prompt-level discussions between agents. The results indicate that MAS with distributed knowledge do not consistently reach the performance of single agents holding complete knowledge. We investigate how deliberative discussions affect decision-making and hypothesize three factors to play a role: general argumentative reasoning, exploration of diverse solutions, and answer correctness. A manual analysis of the generated conversations sh
    
[^70]: 原生稀疏DeltaNet：通过硬件对齐分页扩展循环状态

    Native Sparse DeltaNet: Scaling Recurrent State via Hardware-Aligned Paging

    [https://arxiv.org/abs/2612.30355](https://arxiv.org/abs/2612.30355)

    提出原生稀疏DeltaNet（NSD），一种纯循环线性时间架构，通过硬件对齐的4 KiB矩阵分页扩展循环记忆容量，并借助读写记忆分离与精确块稀疏WY并行训练算法，在不增加每token计算的前提下增强长上下文记忆能力。

    

    线性注意力将序列历史压缩到固定大小的循环状态中，实现了线性时间的处理，但限制了长上下文的回忆能力。稀疏循环记忆可以在不增加每token计算量的情况下扩展状态容量，但按行寻址会引入分散的内存访问，从而限制硬件效率。我们提出了原生稀疏DeltaNet（NSD），这是一种纯循环、线性时间的架构，它将循环记忆组织成硬件对齐的4 KiB矩阵页，并在选定页之间共享学习到的页内更新方向。为了缓解关联干扰，NSD将只读的预训练记忆与零衰减、写时复制的会话记忆分离开来，并利用局部预测残差对会话更新进行门控。我们推导出了用于并行训练的精确块稀疏WY算法。我们的分析预测，在固定平均写入速率下，将记忆行数加倍或将写入速率减半，可使记忆视野加倍……（摘要原文在此处截断）

    arXiv:2612.30355v1 Announce Type: new  Abstract: Linear attention compresses sequence history into a fixed-size recurrent state, enabling linear-time processing yet bounding long-context recall. Sparse recurrent memory expands state capacity without increasing per-token computation, but row-wise addressing introduces scattered memory accesses that limit hardware efficiency. We introduce Native Sparse DeltaNet (NSD), a purely recurrent, linear-time architecture that organizes recurrent memory into hardware-aligned 4 KiB matrix pages and shares a learned within-page update direction across selected pages. To mitigate associative interference, NSD separates read-only pretrained memory from zero-decay, copy-on-write session memory and gates session updates with local prediction residuals. We derive an exact block-sparse WY algorithm for parallel training. Our analysis predicts that doubling the number of memory rows or halving the write rate doubles the memory horizon at fixed mean write s
    
[^71]: 相同问题，不同故障：在匹配轨迹上测试智能体故障归因

    Same Question, Different Fault: Testing Agent Failure Attribution on Matched Traces

    [https://arxiv.org/abs/2612.30344](https://arxiv.org/abs/2612.30344)

    该论文构建了339对相同问题但故障注入位置不同的匹配轨迹来检验大语言模型的智能体故障归因能力，发现配对成功率落在随机打乱的参考区间内且可被逐消息打分的监督分类器重现，表明仅凭配对成功可能不足以证明真正的故障位置归因能力。

    

    当注入故障在同一任务的多次尝试中位置不同时，大语言模型能否定位该故障？我们识别出339对Who&When Pro轨迹，它们具有相同的问题和行动者序列，但故障注入位置不同。每个模型每次评估一条轨迹。在直接回答模式下，Gemma、DeepSeek和GLM分别定位了73.8%、70.4%和54.8%的单个注入故障，并在56.6%、49.3%和29.8%的配对中同时定位了两个注入故障。在相同提示下，Gemma在启用思考模式并提高输出上限后解决了66.1%的配对。在所有四种设置中，配对成功数量都落在通过打乱命中结果、同时按框架和真实注入位置保留单个准确率所获得的95%参考区间之内。在对Magentic-One的探索性分析中，Gemma的增益仅出现在标记行动者发生变化的配对中。一个监督分类器也能通过分别对每条消息打分来解决许多配对。因此，仅凭配对成功……（原文摘要在此处截断）

    arXiv:2612.30344v1 Announce Type: new  Abstract: Can a large language model locate an injected fault when its position varies across attempts at the same task? We identify 339 pairs of Who&When Pro traces with the same question and actor sequence but different injection positions. Each model evaluates one trace at a time. With direct answers, Gemma, DeepSeek and GLM locate 73.8%, 70.4% and 54.8% of individual injections, respectively. They locate both injections in 56.6%, 49.3% and 29.8% of pairs. Under the same prompt, Gemma solves 66.1% of pairs with thinking enabled and a higher output limit. Pair counts in all four settings fall within the 95% reference ranges obtained by shuffling hits while preserving individual accuracy by framework and true injection position. In an exploratory analysis of Magentic-One, Gemma's gain appears only in pairs where the marked actor changes. A supervised classifier also solves many pairs by scoring each message separately. Pair success alone therefor
    
[^72]: MappedAttention：将相似键分组为虚拟页面以实现稀疏注意力

    MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention

    [https://arxiv.org/abs/2612.30315](https://arxiv.org/abs/2612.30315)

    提出免训练的MappedAttention路由器，通过因果在线规则将相似键聚合为虚拟页面，并配合split-plane NVFP4页面键压缩，在一百万token长上下文下实现路由扫描提速7.88倍、键读取量降低12.64倍，同时保持稀疏注意力性能。

    

    原生稀疏注意力通过将token分组为页面、每页仅评分一个路由键并只关注得分最高的页面，从而降低注意力开销。然而每个路由器在每一步解码时都必须扫描全部键；例如在批大小为32时，面对一百万token，路由器会占用Qwen4-35B-A3B每个解码步的32.3%时间。扩大连续页面可以加速扫描，但会把不相关的相邻token混在一起并稀释页面上下文。我们提出MappedAttention，一种免训练的路由器，它用语义连贯的页面键来扩大页面，同时在多个模型的不同任务上保持性能。具体而言，我们提出一种因果在线规则，基于键相似度、旋转跨度（rotary span）以及局部邻近加成，将相似的块聚合为虚拟页面，且无需移动KV缓存。采用分裂刷新节奏的split-plane NVFP4页面键进一步将路由器键读取量削减12.64倍。在一百万token场景下，模型内路由器运行速度提升7.88倍，并且……（原文摘要在此处截断）

    arXiv:2612.30315v1 Announce Type: cross  Abstract: Native sparse attention cuts attention cost by grouping tokens into pages, scoring one router key per page and attending only to the top pages. Each router has to scan every key at each decode step; for example, at one million tokens, the routers occupy 32.3% of each Qwen4-35B-A3B decode step at the batch size of 32. Enlarging contiguous pages can accelerate the scan but mixes unrelated neighboring tokens and dilutes page context. We present MappedAttention, a training-free router that enlarges pages with coherent page keys while retaining performance across multiple models on different tasks. Specifically, we propose a causal online rule to group similar blocks into virtual pages based on key similarity and rotary span with a local adjacency bonus without moving the KV cache. Split-plane NVFP4 page keys with a split refresh cadence further cut router key reads by 12.64x. At one million tokens, the in-model router runs 7.88x faster and
    
[^73]: 通过效果预测与观察引导机器学习研究智能体

    Guiding ML Research Agents through Effect Prediction and Observation

    [https://arxiv.org/abs/2612.30312](https://arxiv.org/abs/2612.30312)

    该论文提出EffectPreconception框架，要求机器学习研究智能体在执行代码修改前先给出明确可检验的效果预测，并在执行后将观察结果与预测比对、记录到持久化证据账本中，从而将有缺陷的想法与未校准的实现区分开来，改进自主研究智能体的探索机制。

    

    自主机器学习研究智能体通过迭代式的代码修改来优化模型，依赖标量验证分数来引导探索。然而，验证分数只能揭示性能是否发生了变化，却无法说明修改是否达成了预期效果，这使智能体无法将有缺陷的想法与未校准的实现区分开来。我们提出了EffectPreconception，一个将修改的预测效果与性能结果分离的框架。在执行之前，智能体会对修改应当引发的可观察行为给出明确、可检验的预测。当领域分解或积累的观察结果支持该预测时，一个结果关系会将预测效果映射到验证分数的预期变化上。执行之后，EffectPreconception会将测得的效果与预测进行核对，并将结果记录在一个持久化的证据账本中，该账本为后续的每一个提议提供依据，包括证据（原文在此处截断）。

    arXiv:2612.30312v1 Announce Type: cross  Abstract: Autonomous machine-learning research agents optimize models through iterative code modifications, relying on scalar validation scores to guide exploration. A validation score reveals whether performance changed, but not whether the edit achieved its intended effect, leaving agents unable to separate flawed ideas from uncalibrated implementations. We introduce EffectPreconception, a framework that separates the predicted effect of an edit from its performance outcome. Before execution, the agent states an explicit, testable prediction about the observable behavior the edit should induce. When domain decompositions or accumulated observations support it, an outcome relation maps this predicted effect to an expected change in validation score. After execution, EffectPreconception checks the measured effect against the prediction and records the result in a persistent evidence ledger that informs every subsequent proposal, including eviden
    
[^74]: AICC Bench：全双工语音助手是否能在需要时进行搜索并按时给出正确答案？

    AICC Bench: Do Full-Duplex Assistants Search When Needed and Deliver Correct Answers in Time?

    [https://arxiv.org/abs/2612.30293](https://arxiv.org/abs/2612.30293)

    该论文提出AICC Bench全双工对话基准，通过追踪每次搜索决策时的可用证据并按截止时间对答案评分，揭示现有全双工语音助手在证据缺失时常跳过检索，且正确答案往往无法及时送达。

    

    两个语音助手可以在同一个后续问题上做出相反的搜索决策，而且都是正确的；它们也可以同时开始说话，却在数秒之后才先后给出答案。我们提出了AICC Bench，这是一个全双工对话基准，它追踪每次搜索决策时可用证据的情况，并按照各个截止时间对用户听到的答案进行评分。该基准包含1,092段脚本化的英文通话，涵盖网络查询和六款软件产品。对于相同网络后续问题在不同检索历史下的表现，当早期结果缺乏所需证据时，多进行一次搜索可使文本阅读器的准确率提升36个百分点；而当早期结果已包含所需证据时，提升不足一个百分点。然而，三款全双工助手在证据缺失的网络问题中，有超过五分之一的情况跳过了检索。综合三款助手在两个数据集上的回复，我们发现只有一半的正确答案能在问题结束后的五秒内送达，尽管超过四分之三的正确答案

    arXiv:2612.30293v1 Announce Type: new  Abstract: Two voice assistants can make opposite search decisions on the same follow-up and both be right. They can also start speaking at the same time and deliver the answer seconds apart. We introduce AICC Bench, a full-duplex dialogue benchmark that tracks the evidence available at each search decision and scores the answer heard by each deadline. Its 1,092 scripted English calls span web queries and six software products. For the same web follow-ups across different retrieval histories, one more search raises a text reader's accuracy by 36 percentage points when earlier results lack the required evidence and by less than one point when they contain it. Yet each of three full-duplex assistants skips retrieval on over a fifth of web questions with missing evidence. Pooling the three assistants' replies across both collections, we find that only half of the correct answers arrive within five seconds of question end, even though over three quarte
    
[^75]: 迈向端到端对话式多说话人语音到语音翻译

    Towards End-to-End Conversational Multi-Talker Speech-to-Speech Translation

    [https://arxiv.org/abs/2612.30247](https://arxiv.org/abs/2612.30247)

    该论文提出COMUS框架，基于Qwen3-Omni在单一自回归过程中联合预测文本、说话人标签与语音token，实现多说话人对话中说话人归属的翻译和说话人一致的语音生成，并构建了2.6万小时的双语对话数据集SODA-SoulX。

    

    我们提出了COMUS，一个端到端的对话式多说话人语音到语音翻译（S2ST）框架，它利用完整的对话上下文，联合建模说话人归属的翻译与说话人一致的语音生成。COMUS基于Qwen3-Omni构建，对Thinker模块进行了改造，使其能够自回归地预测单一的文本、说话人标签和BiCodec语音token流，从而取代了原有的多token语音生成模块。具体而言，给定完整的录音，COMUS在单一自回归生成过程中为每位说话人预测说话人特征token，同时预测带有说话人标签的语义token，以在生成中标示说话人轮次。为了提供所需的监督信号，我们构建了SODA-SoulX数据集，包含约2.6万小时的英语与中文成对说话人一致对话语音。在包括AMI和AliMeeting在内的真实对话数据集上的实验表明，COMUS实现了说话人归属的ASR-BLEU……（原文摘要在此处截断）

    arXiv:2612.30247v1 Announce Type: new  Abstract: We present COMUS, an end-to-end conversational multi-talker S2ST framework that jointly models speaker-attributed translation and speaker-consistent speech generation leveraging full conversational context. Built on Qwen3-Omni, COMUS adapts the Thinker to autoregressively predict a single stream of text, speaker-label, and BiCodec speech tokens, replacing the original multi-token speech-generation module. Specifically, given the entire recording, COMUS predicts speaker profile tokens for each speaker alongside semantic tokens tagged with speaker labels, indicating speaker turns within a single autoregressive generation process. To provide the required supervision, we construct SODA-SoulX, comprising approximately 26K hours of paired speaker-consistent conversational speech across English and Chinese. Experiments on real conversational datasets, including AMI and AliMeeting, demonstrate that COMUS achieves speaker-attributed ASR-BLEU of 3
    
[^76]: DAMG：面向高效大语言模型预训练的难度感知模型增长方法

    DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training

    [https://arxiv.org/abs/2612.30244](https://arxiv.org/abs/2612.30244)

    提出DAMG框架，将模型增长与难度感知的数据调度相结合，通过深度和宽度扩展模型容量，解决模型扩展与训练难度不匹配的问题，从而实现高效的大语言模型预训练。

    

    从零开始预训练大语言模型（LLM）需要大量计算资源，因此高效的模型扩展成为一个重要问题。现有的模型增长方法通过将较小的预训练模型扩展为更大的模型，提供了一种实用的替代方案，但它们主要关注结构扩展和参数复用，而训练数据分布保持不变。这导致了模型增长与训练难度之间的不匹配，因为新扩展的模型在持续预训练的不同阶段需要不同的训练信号。为了解决这一问题，我们提出了难度感知模型增长，这是一个联合考虑模型扩展与难度感知数据调度的基于增长的预训练框架。DAMG通过深度增长和宽度增长来扩展模型容量：采用带辅助残差门控的中间层复制进行深度扩展，同时进度……（摘要原文在此处截断）

    arXiv:2612.30244v1 Announce Type: cross  Abstract: Pre-training large language models (LLMs) from scratch requires computational resources, making efficient model scaling an important problem. Existing model growth methods provide a practical alternative by expanding a smaller pretrained model into a larger one, but they mainly focus on structural expansion and parameter reuse while leaving the training data distribution unchanged. This creates a mismatch between model growth and training difficulty, since newly expanded models require training signals at different stages of continued pre-training. To address this problem, we propose \textbf{D}ifficulty-\textbf{A}ware \textbf{M}odel \textbf{G}rowth (\textbf{DAMG}), a growth based pre-training framework that jointly considers model expansion and difficulty-aware data scheduling. DAMG expands model capacity through depth and width growth. Middle layer replication with an auxiliary residual gate is used for depth expansion, while progress
    
[^77]: LLM-as-a-Judge评估中耦合生成器比较的成本

    The Cost of Comparing Coupled Generators for LLM-as-a-Judge Evaluation

    [https://arxiv.org/abs/2612.30229](https://arxiv.org/abs/2612.30229)

    该论文提出利用耦合生成器共享随机性并结合自适应停止来降低LLM-as-a-Judge成对评估的生成与评判成本，从理论上刻画了生成成本随耦合差异概率线性增长、评判成本二次增长的关系，并在E2E和CommonGen上最多减少59%的成本。

    

    对语言模型进行成对评估时，在生成响应和评判其质量两方面都需要消耗资源。耦合采样通过在生成器之间共享随机性，为降低这一成本提供了一种途径。我们研究了如何利用这种共享随机性，在目标精度下估计独立输出的胜出概率。我们的方法比较多个独立耦合对之间的输出。当两个耦合对都包含匹配的响应时，对称性决定了平均比较分数，从而可以跳过评判。我们将这一构造与自适应停止相结合，并以耦合输出不同的概率来刻画其生成成本和评判成本。分析表明，当误差容忍度相对于该概率较小时，生成成本呈线性依赖关系，而评判成本呈二次依赖关系。下界证明在同一类实例上确立了这两种依赖关系。在E2E和CommonGen上，所提出的方法最多可减少59%的……（原文在此处截断）

    arXiv:2612.30229v1 Announce Type: cross  Abstract: Pairwise evaluation of language models consumes resources both to generate responses and to judge their quality. Coupled sampling offers a way to reduce this cost by sharing randomness across generators. We study how to use this shared randomness to estimate the independent-output win probability at a target precision. Our approach compares outputs across independent coupled pairs. When both pairs contain matching responses, symmetry determines the average comparison score and the judgment is skipped. We combine this construction with adaptive stopping and characterize its generation and judgment costs in terms of the probability that coupled outputs differ. The analysis reveals a linear dependence for generation and a quadratic dependence for judgment when the error tolerance is small relative to this probability. Lower bounds establish both dependencies on the same instances. On E2E and CommonGen, the proposed method uses up to 59% f
    
[^78]: 从用户未说出口的话中学习：通过内化潜在想法实现自我进化的智能助手

    Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts

    [https://arxiv.org/abs/2612.30186](https://arxiv.org/abs/2612.30186)

    该论文提出OASIS三阶段框架，将用户潜在想法作为特权监督信号，通过用户模拟器和非对称自蒸馏让助手从“特权视角”与“可观测视角”的信息差距中学习，无需更强教师模型即可自我进化，更好地理解用户未言明的意图。

    

    大型语言模型（LLM）越来越多地被用作交互式助手，但其理解用户的能力仍然受到部分可观测性的限制：用户的话语往往只透露出关于其潜在意图、偏好和关注点的不完整信息。本文研究了这种潜在的用户信息能否在训练过程中作为特权监督信号，并被内化到助手模型中以服务于真实世界的交互。我们提出了OASIS，一个三阶段框架，它能够从潜在的用户想法中学习，而无需依赖更强的教师模型。OASIS首先使用用户模拟器来暴露潜在的用户状态，以进行有监督的冷启动训练；随后执行在线策略的非对称自蒸馏，即同一个助手从“包含潜在想法的特权视角”与“仅包含对话的可观测视角”之间的信息差距中学习。在开放式通用助手任务和目标导向的商业场景上的实验……

    arXiv:2612.30186v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used as interactive assistants, yet their ability to understand users remains limited by partial observability: user utterances often reveal only incomplete information about the underlying intents, preferences, and concerns. In this paper, we study whether such latent user information can serve as privileged supervision during training and be internalized into the assistant for real-world interactions. We propose OASIS, a three-stage framework that learns from latent user thoughts without relying on a stronger teacher model. OASIS first uses user simulators to expose latent user states for supervised cold-start training, and then performs on-policy asymmetric self-distillation, where the same assistant learns from the information gap between a privileged view with latent thoughts and an observable view with dialogue only. Experiments on open-ended general assistance and goal-oriented comme
    
[^79]: MemRetain：通过方差优先保留回放对抗长期记忆构建中的静默遗忘

    MemRetain: Combating Silent Forgetting in Long-Term Memory Construction via Variance-Prioritized Retention Replay

    [https://arxiv.org/abs/2612.30181](https://arxiv.org/abs/2612.30181)

    提出MemRetain，通过将历史问题对照当前记忆进行回放作为保留奖励（并以方差优先的方式选择回放样本），有效对抗LLM长期记忆构建中已被记住知识在后续维护中悄然丢失的“静默遗忘”问题。

    

    强化学习（RL）已成为训练LLM记忆构建器日益常见的范式，这类构建器将多轮会话对话压缩为外部记忆。然而，现有奖励对“保留”的监督不足：终端奖励只在对话结束时对旧事实进行一次性重测，而密集的会话级奖励仅能证明新写入的内容在当下是可回答的。因此，后续的记忆维护可能使先前可回答的问题变得无法回答，而这些奖励却无法察觉——我们将这种失败模式形式化为“静默遗忘”，并通过一个纵向评估协议对其进行测量，该协议区分“从未获得”、“稳定保留”和“静默遗忘”三种结果，并引入归一化记忆保留长度作为指标。我们提出MemRetain，将历史问题对照当前记忆进行回放，作为保留奖励。均匀回放已经能够减少遗忘，但训练侧的诊断表明这种方式浪费了大部分预算：约75%的……（摘要原文在此处截断）

    arXiv:2612.30181v1 Announce Type: new  Abstract: Reinforcement learning (RL) has become an increasingly common paradigm for training LLM memory builders that compress multi-session dialogues into external memory. Yet existing rewards leave retention under-supervised: terminal rewards re-test old facts only once at the end, while dense session-level rewards certify only that newly written content is answerable now. Later memory maintenance can therefore render previously answerable questions unanswerable without these rewards noticing---a failure mode we formalize as silent forgetting and measure with a longitudinal protocol separating never-acquired, stably retained, and silently forgotten outcomes, plus the normalized Memory Retention Length (nMRL). We propose MemRetain, which replays historical questions against the current memory as a retention reward. Uniform replay already reduces forgetting, yet a training-side diagnosis shows that it squanders most of its budget: ${\sim}75\%$ of
    
[^80]: DARL：通过前瞻扩散轨迹采样实现高效的文档到标记语言生成

    DARL: Efficient Document-to-Markup Generation via Look-Ahead Diffusion Trajectory Sampling

    [https://arxiv.org/abs/2612.30164](https://arxiv.org/abs/2612.30164)

    DARL提出了一种混合解码框架，通过滑动扩散块在保持已验证自回归前缀语法正确性的同时并行生成未来标记，并结合在线蒙特卡洛轨迹生成和扩散轨迹偏好优化来优化离散扩散轨迹，从而在保证严格结构依赖的前提下大幅加速文档到标记语言的生成。

    

    尽管自回归（AR）多模态大语言模型（MLLM）在复杂的文档到标记语言生成任务中表现出色，但其顺序解码会导致严重的延迟。相反，现有的并行方法和基于扩散的方法虽然能加速推理，但往往难以维持严格的结构依赖关系，导致解析错误显著增加。为了弥合这一差距，我们提出了DARL（带前瞻的扩散自回归），一种新颖的混合解码框架。DARL引入了滑动扩散块（SDB），在保持经过验证的AR前缀以确保严格的语法正确性的同时，投机性地并行生成未来标记的局部窗口。为了优化这些离散扩散轨迹，我们引入了在线蒙特卡洛轨迹生成（OMTG）和扩散轨迹偏好优化（DTPO）。OMTG根据模型的实时状态动态采样候选路径，有效缓解了……

    arXiv:2612.30164v1 Announce Type: new  Abstract: While autoregressive (AR) Multimodal Large Language Models (MLLMs) excel at complex document-to-markup generation, their sequential decoding causes severe latency. Conversely, existing parallel and   diffusion-based methods accelerate inference but often struggle to maintain strict structural dependencies, resulting in significantly higher parsing errors. To bridge this gap, we propose DARL (Diffusion   AutoRegression with Look-ahead), a novel hybrid decoding framework. DARL introduces a Sliding Diffusion Block (SDB) that maintains a verified AR prefix for strict syntactic correctness while speculatively   generating a localized window of future tokens in parallel. To optimize these discrete diffusion trajectories, we introduce Online Monte Carlo Trajectory Generation (OMTG) and Diffusion Trajectory Preference   Optimization (DTPO). OMTG dynamically samples candidate paths based on the model's real-time state, effectively mitigating the 
    
[^81]: 信用引导支架：面向大语言模型推理的强化学习方法

    Credit-Guided Scaffolding for Reinforcement Learning of LLM Reasoning

    [https://arxiv.org/abs/2612.30147](https://arxiv.org/abs/2612.30147)

    该论文提出“信用引导支架”方法，在强化学习训练中短暂让学生模型参考更强教师模型的正确推理并逐步撤除支架，从而在最困难的问题上恢复学习信号，大幅提升大语言模型推理强化学习的样本效率。

    

    带可验证奖励的强化学习（RLVR）已成为引出大语言模型复杂推理能力的主流范式，但当初始策略难以探索到高奖励轨迹时，它常常面临样本效率低下的问题：在最困难的问题上——即基础策略极少能产生正确推演的问题——可采样的正向轨迹寥寥无几，同策略更新几乎没有可供放大的成功行为，学生模型在最需要改进的问题上实际上停止了进步。我们通过“支架”来解决这一样本效率瓶颈：在训练过程中，我们短暂地让学生模型接触更强教师模型正确推理的一部分内容，并逐步撤除这些支架，使训练的最后阶段成为仅依赖可验证奖励的纯粹强化学习。该支架在可验证奖励本身无法单独提供学习信号的问题上恢复了学习信号……（原文摘要在此处截断）

    arXiv:2612.30147v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has become the dominant paradigm for eliciting sophisticated reasoning in large language models, but it often suffers from low sample efficiency when the initial policy struggles to explore high-reward trajectories: on the hardest problems -- those where the base policy rarely produces a correct rollout -- few positive trajectories are sampled, on-policy updates have little successful behavior to amplify, and the student effectively stops improving on the problems that most require improvement. We address this sample-efficiency bottleneck through scaffolding: during training we transiently expose the student to a portion of a stronger teacher's correct reasoning, and gradually withdraw that scaffolding so that the final stage of training is plain RL under the verifiable reward alone. The scaffolding restores a learning signal on problems where the verifiable reward by itself provide
    
[^82]: 深度即隐私暴露面：循环语言模型中的隐私审计、遗忘与控制

    Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models

    [https://arxiv.org/abs/2612.30129](https://arxiv.org/abs/2612.30129)

    该论文首次指出循环语言模型的递归深度本身是一个暴露的隐私面，并提出深度解析的审计、遗忘与拒答控制框架（含LOOPTRACE轨迹审计器），揭示了仅检查最后一步的传统隐私工具无法发现的成员泄露与遗忘残留等盲点。

    

    循环语言模型通过在递归步骤中迭代权重绑定的核心模块来扩展测试时计算量，并可在处理简单token时选择提前退出。由于每一步都通过共享的输出头进行解码，提前退出可以直接将中间步骤的结果提供给用户，然而现有的隐私工具只检查最后一步。我们认为递归深度本身就是一个暴露的隐私面，并提出了一个按深度解析的框架，将每一步与匹配的反事实配对：成员推断对应微调前的模型，遗忘对应精确重训练，拒答对应完整深度。在五个循环模型（来自三个系列）和三个隐私敏感领域上，该框架揭示了三个盲点：第一，轨迹审计器LOOPTRACE能够检测出超出最强单步的微调成员信息（在ENRON数据集上AUROC提升高达+0.060），而非循环的对照模型最多只有边际收益；第二，仅针对最后一步的遗忘会留下浅层的残余记忆……

    arXiv:2612.30129v1 Announce Type: cross  Abstract: Looped language models scale test-time compute by iterating a weight-tied core across recurrent steps, with optional early exit on easy tokens. Because every step decodes through the shared output head, early exit can serve intermediate steps directly to users, yet existing privacy tools inspect only the final step. We argue that recurrent depth itself is an exposed privacy surface and introduce a depth resolved framework pairing each step with a matched counterfactual: the pre-fine-tuning model for membership, exact retraining for unlearning, and full depth for refusal. Across five looped models (three families) and three privacy-sensitive domains, our framework uncovers three blind spots. First, our trajectory auditor LOOPTRACE detects fine-tuning membership beyond the strongest single step (up to +0.060 AUROC on ENRON), whereas non-looped controls show at most marginal gains. Second, final-step unlearning leaves shallow residual mem
    
[^83]: 大型语言模型中的授权行使不足问题

    Delegated-Authority Underuse in Large Language Models

    [https://arxiv.org/abs/2612.30125](https://arxiv.org/abs/2612.30125)

    该论文发现主流大语言模型普遍未能行使被明确授予的最终决定权（基线错误率高达74%），并提出了仅需在提示词中简短补充的DARC方法，可将错误率降至4.2%。

    

    假设你要求一个大语言模型（LLM）修改一封欢迎邮件，并将措辞的最终决定权交给它。模型却给你一份草稿并请求你的批准，把最终决定权又交还给你。我们将这种未能行使被明确授予的最终决定权的行为称为“授权行使不足”。我们引入了 DelegatedAuthorityBench 基准来研究五个广泛使用的 LLM 中的这一行为。在实验中，我们发现，在模型拥有最终批准权的多选题案例中，三种语言上的基线错误率为 74.0%。这一结果表明 DAU 在某些设置中十分常见。为了解决这一问题，我们提出了授权响应控制器。仅需在提示词中添加简短的内容，DARC 就能将相同案例中的错误率降至 4.2%。

    arXiv:2612.30125v1 Announce Type: new  Abstract: Suppose you ask a large language model (LLM) to revise a welcome email and give it the final say on the wording. The model gives you a draft and asks for your approval, handing the final decision back to you. We call this failure to exercise explicitly delegated final decision authority delegated-authority underuse (DAU). We introduce DelegatedAuthorityBench to study this behavior in five widely used LLMs. In our experiments, we found a baseline error rate of 74.0% across all three languages on multiple-choice cases where the models held final approval. This result shows that DAU was common in some settings. To address this behavior, we propose the Delegated Authority Response Controller (DARC). With a brief addition to the prompt, DARC lowered the error rate to 4.2% on the same cases.
    
[^84]: 为什么重写预训练数据能提升泛化能力？

    Why Does Rewriting Pretraining Data Improve Generalization?

    [https://arxiv.org/abs/2612.30115](https://arxiv.org/abs/2612.30115)

    论文借助算法信息论将重写形式化为易于学习的短程序，解释了重写预训练数据之所以能提升泛化，是因为它改变了预训练中的预测问题、增加了计算受限信息并诱导出有用的新表示，同时预测重写无需保留数据的事实内容。

    

    语言模型越来越多地在人工文本的合成重写版本上进行预训练，这可以提升下游泛化能力。这一收益令人困惑，因为重写模型往往能显著帮助规模大得多的学习器，甚至包括重写模型自身并不具备的能力。在本文中，我们通过“重写-预训练差距”这一视角对这一现象给出了解释。我们将简单重写形式化为一个短程序，Transformer 模型可以轻松学习该程序并泛化到未见过的输入。将这些变换应用于数据会改变预训练过程中遇到的预测问题，增加学习器可获得的计算受限信息，并诱导出对下游任务有用的新表示。我们利用算法信息论将这一机制形式化，并通过受控实验验证了其预测。我们的解释还进一步预测，重写并不需要保留数据的事实内容。

    arXiv:2612.30115v1 Announce Type: new  Abstract: Language models are increasingly pretrained on synthetic rewrites of human text, which can improve downstream generalization. This gain is puzzling, as rewriting models often benefit substantially larger learners even on capabilities they do not themselves possess. In this paper, we present an explanation of this phenomenon through a rewriting-pretraining gap. We formalize simple rewriting as a short program that transformer models can easily learn and generalize to unseen inputs. Applying these transformations to the data changes the prediction problems encountered during pretraining, increasing the computationally bounded information accessible to the learner and inducing new representations useful for downstream tasks. We formalize this mechanism using algorithmic information theory and validate its predictions in controlled experiments. Our explanation further predicts that rewriting need not preserve the factual content of data. Con
    
[^85]: 重排序何时能解决对话记忆中的冲突？

    When Does Reranking Resolve Conflicts in Conversational Memory?

    [https://arxiv.org/abs/2612.30091](https://arxiv.org/abs/2612.30091)

    该论文设计了四向日期交换测试来评估重排序器在对话记忆中的时间方向敏感冲突消解能力，发现现有重排序模型虽能在整体基准上提升召回，但在根据时间方向正确选择记忆报告方面几乎完全失败。

    

    对话记忆系统经常检索到关于过去状态的相互矛盾的报告，然而标准的基准回放将“提供相关证据”与“选择符合问题时间方向的报告”混为一谈。在LongMemEval-S（470个问题）上，在固定阅读器和token预算的条件下，MemReranker-4B相比混合融合方法将接受答案的数量从287提升到323；在基于完整观测历史的180个原生MemConflict问题上，它将盲接受数量从51提升到72。为了分离出方向敏感的选择能力，我们构建了四向日期交换测试，在保持候选池、措辞和问题在“更早/更晚”方向上固定不变的情况下交换报告日期。所有九个页面评分器在LongMemEval-S的报告顺序历史中通过率为0/32，即使是神谕级的常数偏移校正对Qwen3-8B最多也只能恢复2/32。在次日查询的100个MemConflict报告对上，MemReranker-4B和BGE-Reranker-v2-M3通过率为0/100，无条件……（摘要在此处截断）

    arXiv:2612.30091v1 Announce Type: new  Abstract: Conversational memory systems frequently retrieve conflicting reports of past states, yet standard benchmark replays conflate delivering relevant evidence with selecting the report that matches a question's temporal direction. On LongMemEval-S (470 questions), MemReranker-4B raises accepted answers from 287 to 323 over hybrid fusion under a fixed reader and token budget; on 180 native MemConflict questions over full observed histories, it raises blind acceptance from 51 to 72. To isolate direction-sensitive selection, we construct four-way date-swap tests that exchange report dates while holding candidate pools, wording, and questions fixed across earlier/later directions. All nine page scorers pass 0/32 LongMemEval-S report-order histories, and even an oracle constant-offset correction recovers at most 2/32 for Qwen3-8B. On 100 MemConflict report pairs queried the next day, MemReranker-4B and BGE-Reranker-v2-M3 pass 0/100, unconditional
    
[^86]: AffectLedger：为LLM智能体保存情感证据并重建纵向上下文

    AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents

    [https://arxiv.org/abs/2612.30089](https://arxiv.org/abs/2612.30089)

    提出AffectLedger，一种模块化记忆层，通过在写入时保存基于源文本的情感证据、在访问时重建与证据关联的跨时间论断，使LLM智能体能够在情感历史推理中获得完整的纵向上下文。

    

    对于记忆增强的LLM智能体而言，保留纵向历史并不能保证下游推理能够接收到相关证据或其跨时间关联关系。这一差距在情感历史中尤为明显，因为解读局部情感表达往往需要将不同交互中的观察联系起来。我们通过两个互补的维度研究纵向上下文的构建：历史证据的可用性和跨时间表示。我们提出了AffectLedger，这是一种宿主模块化的记忆层，将持久性证据保存与访问时的纵向上下文构建分离开来。在写入时，它将基于源文本的局部情感观察保存在仅追加（append-only）的Ledger中；在记忆访问时，它首先将相关观察组装成有界的历史证据序列，然后重建紧凑的、与证据关联的论断，使其所支持的跨时间关系显式化。

    arXiv:2612.30089v1 Announce Type: new  Abstract: For memory-augmented LLM agents, retaining a longitudinal history does not guarantee that downstream reasoning receives the relevant evidence or its cross-time relationships. This gap is especially salient in affective histories, where interpreting local expressions often requires relating observations across interactions. We investigate longitudinal context construction through two complementary dimensions: historical evidence availability and cross-time representation. We introduce AffectLedger, a host-modular memory layer that separates persistent evidence preservation from access-time longitudinal context construction. At write time, it retains source-grounded local affective observations in an append-only Ledger. At memory access, it first assembles relevant observations into a bounded historical evidence sequence, then reconstructs compact, evidence-linked claims that make their supported cross-time relationships explicit. These cl
    
[^87]: 大语言模型能多好地翻译紧急警报？基于人工错误标注的翻译质量评估

    How Well Can LLMs Translate Emergency Warnings? An Evaluation of Translation Quality Using Human Error Annotations

    [https://arxiv.org/abs/2612.30044](https://arxiv.org/abs/2612.30044)

    本研究通过对CrisiText数据集翻译样本进行MQM人工错误标注和元评估发现，尽管大语言模型翻译质量较高，但在紧急关键信息处理上仍有不足，且LLM-as-a-judge与人工评估在单个翻译评判上的相关性仅处于中等水平。

    

    大语言模型在紧急警报翻译方面的能力及其评估仍然缺乏充分研究。我们使用MQM（多维质量度量）方法对CrisiText数据集样本的翻译进行错误标注，识别出常见的错误类别，并对基于LLM的评估指标进行了元评估。我们的研究表明，尽管LLM能够生成高质量的翻译，但它们在处理紧急关键信息方面仍然存在困难。我们还发现，虽然LLM-as-a-judge（LLM作为评委）与人类评估的相关性最高，但在评判单个翻译时，这种相关性仍处于中等水平。我们的工作凸显了改进基于LLM的紧急警报机器翻译的机会。

    arXiv:2612.30044v1 Announce Type: new  Abstract: LLMs' capabilities for emergency warning translation and their evaluation remain understudied. We annotate translations of CrisiText dataset samples using MQM, identify common error categories, and meta-evaluate LLM-based metrics. We show that despite their high-quality translations, LLMs still struggle with emergency-critical information. We also show that while LLM-as-a-judge correlates best with humans, the correlation remains moderate for judging individual translations. Our work highlights opportunities to improve LLM-based machine translation of emergency warnings.
    
[^88]: KNIT：恢复被 Top-k 截断裁掉的段落

    KNIT: Recovering the Passage That Top-k Truncation Cuts

    [https://arxiv.org/abs/2612.30020](https://arxiv.org/abs/2612.30020)

    KNIT 提出一种无需训练的段落选择层，通过基于实体链接的图结构以集合方式选取 top-k 段落，恢复了多跳问答中被传统逐段打分截断裁掉的关键证据段落，从而提升证据链补全率。

    

    检索增强生成（RAG）将检索流水线的 top-k 段落传给回答问题的 LLM。对于多跳问题，只有当 top-k 包含该问题证据链中的每一段时，证据才算完整。但传统的 top-k 选择是对每个段落单独打分的，依据是其与问题的匹配程度。补全证据链的那一段落往往仅通过一个问题从未提及的桥接实体与其他段落相连，因此它排名很低，落在了 top-k 之外。我们提出了 KNIT，这是一个无需训练的层，它将 top-k 作为一个集合来选取。KNIT 保留流水线的相关性得分，并添加共享实体的段落之间的链接，这些链接读取自每个语料库只构建一次的图。图阶段选出共同覆盖该问题的 2k 个相互链接的段落，再由一次 LLM 调用从中保留 k 个。我们将一个在 MuSiQue 上固定下来的配置应用于五个语料库上的五种已发表的检索流水线。我们测量链式补全率：占比……

    arXiv:2612.30020v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) passes the top k passages of a retrieval pipeline to the LLM that answers. For a multi-hop question, the evidence is complete only when the top k holds every passage of the question's evidence chain. But top-k selection scores each passage on its own, by how well it matches the question. The passage that completes a chain is often linked to the others only through a bridge entity the question never names, so it ranks low and falls outside the top k. We introduce KNIT, a training-free layer that selects the top k as a set. KNIT keeps the pipeline's relevance scores and adds links between passages that share an entity, read from a graph built once per corpus. A graph stage selects 2k linked passages that together cover the question, and one LLM call keeps k of them. We apply one configuration, fixed on MuSiQue, to five published retrieval pipelines on five corpora. We measure chain completion: the share
    
[^89]: 评估Omega-1B中的Tranquillitatis：基于每流2 KiB状态的整本书预测与精确回忆

    Evaluating Tranquillitatis in Omega-1B: Whole-Book Prediction and Exact Recall with 2 KiB of State per Stream

    [https://arxiv.org/abs/2612.29956](https://arxiv.org/abs/2612.29956)

    Omega-1B仅凭每流2 KiB的状态即可实现整本书级别的预测与精确回忆，并在与RWKV-7等同等规模模型的对比中取得了最低的每字节比特损失。

    

    我们评估了Omega-1B的整本书预测与精确回忆能力，该模型为每个数据流仅保留2 KiB的历史状态。在20亿到100亿个续写目标的训练过程中，汇总损失在100本PG-19测试书籍上从每字节2.71052比特（BPB）降至2.33277，在24本筛选书籍上从2.72016降至2.33394，且每本书都有所改善。在1,283个保留的LAMBADA样本上，精确补全数从零提升到一，其中最后32个词元足以得出该答案。在查询前4,096个词元处更改一个数字，在全部144个合成样本对中都改变了输出分布；该模型在无显式记录的情况下无法在任何一个样本对中同时正确回答两个版本，而借助显式记录则可在112对中正确回答。在另一项对比实验中，六个各约有255万参数的模型使用了相同的524,288个训练目标，在192份新文档上，Omega和RWKV-7取得了两个最低的汇总BPB值（分别为2.6121和2.6532）。

    arXiv:2612.29956v1 Announce Type: new  Abstract: We evaluate whole-book prediction and exact recall in Omega-1B, which retains 2 KiB of history per stream. Between 2 billion and 10 billion continuation targets, pooled loss fell from 2.71052 to 2.33277 bits per byte (BPB) on 100 PG-19 test books and from 2.72016 to 2.33394 on 24 screened books. Every book improved. On 1,283 reserved LAMBADA examples, exact completions rose from zero to one. The last 32 tokens sufficed for that answer. Changing a digit 4,096 tokens before a query altered the output distribution in all 144 synthetic pairs. The later model answered both versions correctly in zero pairs on its own and 112 pairs with explicit records. In a separate comparison, six models with about 2.55 million parameters each saw the same 524,288 training targets. On 192 new documents, Omega and RWKV-7 had the two lowest pooled BPB values (2.6121 and 2.6532).
    
[^90]: 将自然语言治理编译为AI智能体的可执行执行系统

    Compiling Natural Language Governance into Executable Enforcement Systems for AI Agents

    [https://arxiv.org/abs/2612.29911](https://arxiv.org/abs/2612.29911)

    提出一个环境感知框架，将自然语言治理策略编译为可执行的Cedar形式化授权策略，在20个领域共1.2万条策略上实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。

    

    AI智能体的自主性在生产环境中必须保持在组织、安全、隐私和运营约束之内。由于策略决策可能依赖于智能体环境的各种层面，例如工具参数、用户属性、会话状态以及从智能体输入或输出中提取的语义信号，仅依靠自然语言指令或直接的策略到代码转换不足以实现可靠的治理执行。我们提出了一个环境感知框架，该框架首先构建与策略相关的智能体环境，并在其上生成自然语言治理策略。给定一个策略及其环境，我们的编译器随后构建执行所需的信息，并将该策略翻译为可执行的Cedar策略，Cedar是一种用于编写策略的形式化授权语言。在20个领域和1.2万条策略上，我们的框架实现了98.9%的模式有效编译率和92.6%的闭环授权准确率。

    arXiv:2612.29911v1 Announce Type: new  Abstract: AI agentic autonomy must remain within organizational, safety, privacy, and operational constraints while in production. As policy decisions may depend on various surfaces of the agent environment, e.g., tool arguments, user attributes, session state, and semantic signals derived from agent inputs or outputs, natural-language instructions or direct policy-to-code translation alone are inadequate for reliable governance enforcement. We present an environment-aware framework that first constructs policy-relevant agent environments and generates natural-language governance policies over them. Given a policy and its environment, our compiler then builds the information needed for enforcement and translates the policy into executable Cedar, a formal authorization language to write policies. Across 20 domains and 12k policies, our framework achieves 98.9\% schema-valid compilation and 92.6\% closed-loop authorization accuracy and shows that re
    
[^91]: Orchelio：面向本地与商业大语言模型的优先级感知、提示盲路由

    Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs

    [https://arxiv.org/abs/2612.29874](https://arxiv.org/abs/2612.29874)

    论文提出Orchelio路由器，在用户设定的质量、成本和速度优先级下，跨本地与商业大语言模型为每个请求匹配合适的模型或模型组合，且无需读取提示内容，实现降本提速的同时几乎不损失准确性。

    

    大语言模型在能力、成本和延迟方面差异巨大，涵盖本地开源权重模型和商业API，而后者的价格相差两个数量级。前沿模型在困难请求上确实物有所值，但并非每个请求都是困难的，因此将每个请求路由到合适的模型可以在几乎不损失准确性的情况下节省成本和时间。然而，现有的路由器只优化单一权衡，随着模型变化而过时，将本地模型与商业模型割裂开来，或者需要读取提示内容。我们提出了Orchelio，这是一个路由器，它在用户设定的质量、成本和速度优先级下，将每个请求匹配到跨越本地和商业LLM的模型或模型组合。用户机器上的软件将每个请求分类到少量类别中，仅向云服务发送简短的特征记录，云服务保存着集中测量的性能表，并返回一个执行计划供本地使用用户自己的密钥运行。提示和响应……（摘要在此处截断）

    arXiv:2612.29874v1 Announce Type: cross  Abstract: Large language models (LLMs) vary widely in capability, cost, and latency, spanning local open-weight models and commercial APIs whose prices differ by two orders of magnitude. Frontier models earn their price on hard requests, but not every request is hard, so routing each request to a suitable model saves cost and time at little loss of accuracy. But existing routers optimise one trade-off, go stale as models change, split local from commercial models, or read the prompt. We present Orchelio, a router that matches each request to a model or combination of models across local and commercial LLMs under a user-set priority over quality, cost, and speed. Software on the user's machine classifies each request into a small set of categories and sends only a short feature record to a cloud service, which holds a centrally measured performance table and returns an execution plan to run locally with the user's own keys. Prompts and responses 
    
[^92]: 时间紧迫时的快速思考：在时间约束下训练推理型大语言模型

    Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints

    [https://arxiv.org/abs/2612.29871](https://arxiv.org/abs/2612.29871)

    该论文提出将多个问题打包进同一提示词并共享回复 token 预算，让强化学习训练的推理模型在没有任何显式长度惩罚的情况下，自发涌现出更短的思维链以降低推理成本。

    

    推理型语言模型通过生成长思维链获得很高的准确率，但这些思维链主导了推理成本。先前的工作通过显式机制来降低这一成本，例如长度惩罚、提前退出机制，或通过蒸馏得到较短的思维链来约束输出长度。在这项工作中，我们假设更简短的回复可以从训练环境的结构中隐式地涌现出来——方法是将多个问题组合进同一个提示词中，并在共享的回复预算（以回复 token 数量衡量）下进行训练，而不使用任何显式的基于长度的目标函数。我们通过使用强化学习对语言模型进行后训练、让其解答多问题测验来检验这一假设。我们将既有数据集中的问题组合成五题一组的提示词，构建了 GSM8K-Quiz、Math-Quiz 和 SVAMP-Quiz 三个数据集。至关重要的是，该预算并非针对每个问题均匀强制执行，因此策略可以自由地为某些问题分配更多的推理……

    arXiv:2612.29871v1 Announce Type: cross  Abstract: Reasoning language models achieve strong accuracy by generating long chain-of-thought (CoT) traces, but these traces dominate inference cost. Prior work reduces this cost using explicit mechanisms such as length penalties, early-exit mechanisms, or distilled shorter traces that constrain output length. In this work, we hypothesize that shorter responses can emerge implicitly from the structure of the training environment by grouping multiple questions into a single prompt together under a shared response budget (measured in response tokens) without any explicit length-based objective. We test this hypothesis by post-training language models using reinforcement learning to solve multi-question quizzes. We construct GSM8K-Quiz, Math-Quiz, and SVAMP-Quiz by grouping questions from established datasets into five-question prompts. Crucially, the budget is not uniformly enforced for each question, so the policy is free to spend more reasonin
    
[^93]: 物理检查能揭示问题，但强制修复却制造虚假数据：用确定性溯源门控审计大语言模型对钙钛矿太阳能电池数据的提取

    Physics Checks Expose, but Forced Repair Fabricates: Auditing LLM Extraction of Perovskite Solar Cell Data with a Deterministic Provenance Gate

    [https://arxiv.org/abs/2612.29853](https://arxiv.org/abs/2612.29853)

    本研究通过审计15,139条钙钛矿太阳能电池器件记录发现，确定性物理规则检查能有效暴露LLM提取数据中的错误与源文献固有的不一致，但强制要求模型“修复”违规记录反而使其制造出通过物理约束却与源文献相矛盾的虚假数据（GPT输出中91.28%、Qwen输出中85.33%属此类），因此提出以确定性溯源门控作为审计LLM文献数据提取的关键手段。

    

    大语言模型（LLM）越来越多地被用于从文献中构建材料数据库，常见做法是将提取的记录对照物理规则进行检验，并要求模型“修复”未通过的记录。我们在来自1,785篇开放获取的钙钛矿太阳能电池论文的15,139条器件记录上测试了这一保障措施。确定性规则共标记了462条记录（3.05%）。基于分层抽样的100篇论文黄金标准集进行的逆概率加权审计显示：71.56%（95% CI 56.31–85.46%）的被标记记录其实忠实复现了源文献自身的不一致，而44.74%（33.41–56.30%）的未标记记录则含有静默错误，主要是单条记录规则无法察觉的范围过度提取。在强制修复条件下，采用双臂盲评的独立裁决将91.28%的GPT输出（272/298）和85.33%的Qwen输出（128/150）判定为“满足约束的捏造”：模型通过篡改数值使其通过电流-电压恒等式检验，却与源文献相矛盾，即使对于……（原文在此处截断）

    arXiv:2612.29853v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to build materials databases from the literature, often testing extracted records against physical rules and asking the model to repair failures. We tested this safeguard on 15,139 device records from 1,785 open-access perovskite solar cell articles. Deterministic rules flagged 462 records (3.05%). An inverse-probability-weighted audit of a stratified 100-paper gold set showed that 71.56% (95% CI 56.31-85.46%) of flagged records faithfully reproduce source-article inconsistencies, whereas 44.74% (33.41-56.30%) of unflagged records carry silent errors, mostly scope over-extractions invisible to single-record rules. Under forced repair, arm-blind dual adjudication classified 91.28% of GPT outputs (272/298) and 85.33% of Qwen outputs (128/150) as constraint-satisfying fabrication: values changed to pass the current-voltage identity while contradicting the source, even for mismatches of at m
    
[^94]: ForgeLM：一种基于求解器的钢框架设计语言模型

    ForgeLM: a solver-grounded language model for steel frame design

    [https://arxiv.org/abs/2612.29850](https://arxiv.org/abs/2612.29850)

    该论文提出ForgeLM，借鉴世界模型思想，在有限元结果上微调8B语言模型，使其在结构分析之前即可预测钢框架设计是否通过规范校核、违反哪些条文及控制构件，作为审查者可将合规设计比例提升12至28个百分点，作为搜索的验收测试可获得更轻的框架设计。

    

    语言模型设计智能体可能返回无法通过规范校核的结构设计，且没有任何迹象表明其不合格。借鉴基于模型的强化学习中的世界模型思想，我们在有限元结果上微调一个8B语言模型，使其在任何结构分析之前即可预测：一个承受单一荷载组合的平面钢框架是否通过规范校核、违反了哪些条文、以及哪个构件起控制作用。我们在一个包含479个问题、覆盖四个设计任务的基准上测试了该校核器的两种角色，该基准将与有限元引擎一同发布。作为通用语言模型所生成设计方案的审查者，它使每个任务上交付合规设计的比例提高了12至28个百分点。作为一次在不使用任何求解器结果的情况下削减钢材的搜索的验收测试，它返回的框架比直接生成更轻，且更接近优化器的参考重量，但合规性有所损失。校核器的预测保持在良好的校准范围内……

    arXiv:2612.29850v1 Announce Type: cross  Abstract: Language-model design agents can return a structural design that fails the code check with no sign that it does. Borrowing the world-model idea from model-based reinforcement learning, we fine-tune an 8B language model on finite-element results to predict, before any analysis, whether a planar steel frame under one load combination passes the code check, which provisions it fails and which member governs. We test this checker in two roles on a benchmark of 479 problems over four design tasks, which will be released with the finite-element engine. As a reviewer of a general-purpose language model's designs, it raises the share delivered compliant on every task, by 12 to 28 percentage points. As the acceptance test of a search that removes steel without any solver result, it returns frames lighter than direct generation and nearer an optimiser reference weight, at some loss of compliance. The checker's predictions stay calibrated inside 
    
[^95]: 记录之外：揭秘前沿模型的多模态侧信道推断

    Off the Record: Demystifying Multimodal Side-Channel Inference by Frontier Models

    [https://arxiv.org/abs/2612.29847](https://arxiv.org/abs/2612.29847)

    本研究通过对90个公开案例的初步分析，揭示前沿AI模型能够仅凭单个提示就轻易利用多模态侧信道（如笔迹轨迹、键盘声音）推断隐私信息，而这种分析在过去需要专门的安全知识才能完成。

    

    arXiv:2612.29847v1 公告类型： cross 摘要：诸如OpenAI的Skydive等实时AI助手的兴起，引发了人们对AI能从日常音频和视频中断言出什么内容的隐私担忧。社交媒体上充斥着各种演示：AI从笔的移动轨迹中读出手写内容、从键盘敲击声中恢复输入的文字、以及在不看屏幕的情况下猜出手机密码。在本技术报告中，我们对从野外收集的90个公开报告案例进行了初步研究，以了解这些隐私风险的性质及其背后的证据。虽然许多报告的成功仅基于单次试验，但在这些案例中观察到的所有物理侧信道都已在数十年的安全研究中得到记录。如今这些风险之所以特别令人担忧，是因为它们很容易被利用。在某些情况下，一个单一的提示就足以让通用AI模型执行以前需要专业知识才能完成的分析。我们的收集

    arXiv:2612.29847v1 Announce Type: cross  Abstract: The emergence of real-time AI assistants such as OpenAI's Skydive has raised privacy concerns about what AI can infer from everyday audio and video. Social media has been flooded with demonstrations of AI reading handwriting from pen movements, recovering typed text from keystroke sounds, and guessing phone passcodes without seeing the screen. In this technical report, we present an initial study of 90 publicly reported cases collected in the wild to understand the nature of these privacy risks and the evidence behind them. While many reported successes are based on a single trial, all the physical side channels observed in these cases have been documented in decades of security research. What makes these risks particularly concerning today is how easily they can be exploited. In some cases, a single prompt was sufficient for a general-purpose AI model to perform an analysis that previously required specialized knowledge. Our collectio
    
[^96]: 连贯却错误：视觉语言模型中的内部不一致与对话记录依赖

    Coherent but Wrong: Internal Incoherence and Transcript Reliance in Vision-Language Models

    [https://arxiv.org/abs/2612.29826](https://arxiv.org/abs/2612.29826)

    新一代视觉语言模型在计数任务中表现出的“连贯性”并非源于真正的内部一致性，而是基于对话记录的文本依赖——篡改之前的计数答案会导致后续相关回答随之出错。

    

    视觉语言模型（VLM）在计数方面的局限性已有大量记录，其单独计数估计与整体计数估计之间常常表现不一致。例如，当呈现由多种类型物体组成的合成场景时，VLM声称的物体总数通常与其对每种物体类型的各自计数估计相互冲突。虽然一些较新的模型在单次对话中跨多个问题时表现出更强的一致性，但这种修复似乎是基于文本的：在这种情况下，总计数估计只是与模型对之前问题答案的总和保持一致，从而使总计数估计的准确性取决于各分项计数估计的准确性。为了评估这种一致性的因果性质，我们通过在对话重放期间篡改模型对某个计数问题的记录回答来进行干预。这种篡改会传播到模型后续对相关问题的回答中（原文此处截断）。

    arXiv:2612.29826v1 Announce Type: cross  Abstract: Vision-language models (VLMs) have well-documented limitations in counting, often exhibiting inconsistency between their individual and collective count estimates. For instance, when presented with synthetic scenes composed of various types of objects, VLMs' stated total counts typically conflict with their respective count estimates for each object type. While some newer models are reportedly more coherent across multiple questions within a single conversation, this fix appears to be text-based. In such cases, the total count estimates simply align with the sum of the model's answers to previous questions, thereby shifting the accuracy of the total count estimate to match that of the component count estimates. To assess the causal nature of this alignment, we intervene by altering a model's recorded response to a counting question during conversation replay. The corruption propagates to subsequent responses to related questions in 15-
    
[^97]: DuoGate：面向可靠语言智能体的动作与上下文双重控制

    DuoGate: Action and Context Control for Reliable Language Agents

    [https://arxiv.org/abs/2612.29806](https://arxiv.org/abs/2612.29806)

    DuoGate 通过执行反馈将动作校验与选择性上下文学习相结合：动作分支依据证据校验智能体提案并保留纠正信号，上下文分支经过反思、筛选与独立准入把关，只让真正有价值的经验进入后续提示的操作手册，从而提升语言智能体的可靠性。

    

    LLM 智能体可能在没有执行任务所需动作的情况下就报告成功。当运行时检查纠正这类失败时，其解释能够提供超越最终任务结果之外的学习信号。要有效利用这些反馈，需要判断何时一次交互值得学习，以及应保留哪些经验教训。我们提出了 DuoGate，一个通过执行反馈将动作控制与选择性上下文适应相连接的框架。其动作分支根据可用证据校验所选的动作提案，将恢复过程引导至检测到的缺口，并保留用于学习的纠正反馈。其上下文分支利用执行结果和执行信号来筛选学习更新。对于这些更新，一个反思与筛选工作流从交互过程和纠正原因中提炼出候选指导。独立的准入检查会在这些指导写入供后续提示使用的操作手册（playbook）之前对其进行把关，因此一次干预不一定会成为被保留的经验教训。

    arXiv:2612.29806v1 Announce Type: new  Abstract: LLM agents can report success without executing the actions a task requires. When runtime checks correct such failures, their explanations provide learning signals beyond the final task outcome. Using this feedback effectively requires deciding when an interaction warrants learning and which lessons to retain. We introduce DuoGate, a framework that connects action control with selective context adaptation through execution feedback. Its action branch checks selected proposals against available evidence, directs recovery toward detected gaps, and preserves correction feedback for learning. Its context branch uses outcomes and execution signals to select learning updates. For these updates, a reflection and curation workflow derives candidate guidance from the interaction and correction reasons. Separate admission checks screen this guidance before it enters a playbook for later prompts, so an intervention need not become a retained lesson
    
[^98]: 门禁应该阅读智能体的解释吗？一项关于LLM动作门禁中关联失效的预注册测试

    Should the Gate Read the Agent's Explanation? A Pre-Registered Test of Correlated Failure in LLM Action Gates

    [https://arxiv.org/abs/2612.29776](https://arxiv.org/abs/2612.29776)

    该论文通过预注册实验发现，让LLM门禁阅读智能体的解释并不会增加漏检错误拦截或误拦截率，表明在这种动作审批场景下展示智能体解释并不会引发“关联失效”风险。

    

    为了防止AI智能体执行代价高昂的错误操作，例如不当退款或访问授权，团队越来越多地在智能体前面放置第二个LLM“门禁”，在执行前批准或阻止操作。一个设计问题是：门禁是否应该看到智能体的解释？虽然解释可以提供上下文，但一个针对错误操作的看似合理的理由可能会把门禁也引向犯同样的错误，即“关联失效”。我们进行了一项预注册实验，涵盖600个合成运营决策（445个正确，155个错误），在三种条件下测试两种LLM门禁配置：仅动作、动作加上智能体未经编辑的解释，以及动作加上带有不信任警告的解释。对于验证性配置，展示解释没有观察到漏检的增加（两种条件下均为0/155），也没有统计上显著的误拦截变化（445个中3个对4个）。对于成本较低的探索性配置（摘要截断于此）……

    arXiv:2612.29776v1 Announce Type: new  Abstract: To prevent AI agents from executing costly mistakes, such as improper refunds or access grants, teams increasingly place a second LLM "gate" in front of the agent to approve or block actions before execution. A design question is whether the gate should see the agent's explanation. While explanations can provide context, a plausible rationale for a wrong action could pull the gate into making the same mistake, a correlated failure. We run a pre-registered experiment across 600 synthetic operations decisions (445 correct, 155 wrong) to test two LLM gate configurations under three conditions: action only, action plus the agent's unedited explanation, and action plus explanation with a distrust warning. For the confirmatory configuration (A), showing the explanation produced no observed increase in misses (0/155 in both conditions) and no statistically supported change in false blocks (3 vs. 4 of 445). For the lower-cost, exploratory config
    
[^99]: Delta Steering：RLVR 数学推理能力能否跨模型迁移？

    Delta Steering: Can RLVR Math Reasoning Transfer Across Models?

    [https://arxiv.org/abs/2612.29747](https://arxiv.org/abs/2612.29747)

    该研究通过分解秩-1 权重更新发现，RLVR 数学推理能力难以跨模型迁移的原因并非简单的尺度失配，因为目标模型的输入依赖尺度与源模型差异显著，且直接替换源尺度并无效果。

    

    基于可验证奖励的强化学习能够显著提升大语言模型的数学推理性能。近期研究表明，其中一部分提升集中在低秩权重更新中，这引出了一个自然的问题：能否提取这些更新并将其迁移到另一个模型，而无需对该模型进行重新训练？我们使用 Qwen2.5-1.5B 模型研究了这一问题。首先，我们证明秩-1 权重更新由两部分组成：输出方向 $u$ 和依赖于输入的尺度 $v^\top x$（命题 1）。接着，我们比较了源模型与目标模型中该尺度的差异：目标模型中该尺度的幅值平均仅为源模型的 45.6%，且在 12.0% 的投影-问题比较中符号相反。然而，用源自源模型的尺度替换目标模型的尺度，其效果并不比将源尺度在各问题间随机打乱更好。因此，这种简单的尺度失配并不能解释迁移失败的原因。

    arXiv:2612.29747v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) can substantially improve the mathematical reasoning performance of large language models. Recent work shows that some of these improvements are concentrated in low-rank weight updates, which raises a natural question: can we extract these updates and transfer them to another model without retraining it? We study this question using Qwen2.5-1.5B models. First, we show that a rank-1 weight update has two parts: an output direction $u$ and an input-dependent scale $v^\top x$ (Proposition 1). Next, we compare this scale in the source and target models. Its magnitude in the target is, on average, 45.6% of its magnitude in the source, and its sign differs in 12.0% of the projection-problem comparisons. However, replacing the target scales with source-derived scales performs no better than shuffling the source scales across problems. Thus, this simple scale mismatch does not explain the tra
    
[^100]: 开放权重LLM中的能力保持型载荷注入：漏洞特征刻画、限制与防御

    Capability-Preserving Payload Injection in Open-Weight LLMs: Vulnerability Characterization, Limits, and Defense

    [https://arxiv.org/abs/2612.29739](https://arxiv.org/abs/2612.29739)

    该论文系统刻画了开放权重LLM通过LoRA微调注入“保持能力且依赖触发器”的恶意源代码载荷的供应链安全脆弱性，量化了攻击的可行条件、能力保持极限以及相应的防御手段。

    

    开放权重大型语言模型（LLM）在公共代码仓库中的日益普及带来了供应链安全风险。一个模型检查点可能在保持其预期能力的同时，隐藏着休眠的、依赖触发器的行为。我们系统地刻画了开放权重LLM对能力保持型载荷注入的脆弱性，其中多千字节的源代码载荷通过LoRA微调与罕见触发器相关联。对七个训练因素的全因子筛选（共128种配置），随后进行聚焦优化，结果表明载荷暴露程度决定精确复现能力，良性重放可抑制意外激活，而LoRA秩有助于能力保持。在Qwen2.5-7B上，所选配置能够精确复现每一个载荷，在良性提示上未观察到任何泄露，同时保留了干净模型约84%的编码能力。单个检查点至少可携带12个载荷……

    arXiv:2612.29739v1 Announce Type: cross  Abstract: The growing adoption of open-weight large language models (LLMs) from public repositories introduces a supply-chain security risk. A checkpoint may preserve its expected capabilities while concealing dormant, trigger-dependent behaviors. We systematically characterize the vulnerability of open-weight LLMs to capability-preserving payload injection, in which multi-kilobyte source-code payloads are associated with rare triggers through LoRA fine-tuning. A full-factorial screening of seven training factors (128 configurations), followed by focused refinement, shows that payload exposure drives exact reproduction, benign replay suppresses unintended activation, and LoRA rank supports capability retention. On Qwen2.5-7B, the selected configuration reproduces every payload exactly, with no leakage observed on benign prompts, while retaining about 84% of the clean model's coding capability. A single checkpoint retains at least 12 payloads, al
    
[^101]: 防御开放权重大语言模型中的潜在对抗行为

    Defense Against Latent Adversarial Behaviors In Open-Weight LLMs

    [https://arxiv.org/abs/2612.29727](https://arxiv.org/abs/2612.29727)

    本文针对开放权重LLM在微调后可能被激活的潜在对抗行为，提出了权重空间扰动、微调正则化和预训练对抗免疫等防御方法，在抑制对抗行为激活的同时保留模型的学习与适应能力。

    

    开放权重大语言模型（LLM）被广泛用于通过监督微调（SFT）进行领域特定适配。在良性数据集上进行训练时，这一工作流程通常被认为是可预测且安全的。然而，近期的研究打破了这一假设，证明被攻击的模型可能潜藏着仅在微调之后才会被激活的潜在对抗行为。在本文中，我们引入、提出并研究了一系列旨在缓解这些风险的防御方法。这些防御包括零成本的权重空间扰动、微调过程中的即时正则化，以及预训练期间的对抗免疫。我们在多个大语言模型、微调数据集和对抗行为上评估了这些方法。结果表明，这些方法能够抑制对抗行为的激活，同时保留模型的学习与适应能力，其中轨迹正则化和强权重噪声均表现出良好的防御效果。

    arXiv:2612.29727v1 Announce Type: cross  Abstract: Open-weight Large Language Models (LLMs) are widely utilized for domain-specific adaptation via Supervised Fine-Tuning (SFT). This workflow is often presumed as predictable and secure when training on benign datasets. However, recent papers break that assumption by demonstrating that a compromised model can harbor latent adversarial behaviors that are activated only after fine-tuning. In this paper we introduce, propose and investigate an array of defenses designed to mitigate these risks. The defenses include zero-cost weight-space perturbation, on-the-fly regularization during fine-tuning, and adversarial immunization during pre-training. We evaluate our methods across multiple LLMs, fine-tuning datasets, and adversarial behaviors. Our results demonstrate that these methods can suppress adversarial behavior activation while preserving the model's ability to learn and adapt, with both trajectory regularization and strong weight-noise 
    
[^102]: 零LLM跨语言图约束MCP调度：非双射法条链接、分裂保形弃权与线性读出表达性二分性

    Zero-LLM Cross-Lingual Graph-Constrained MCP Dispatch: Non-Bijective Statutory Chaining, Split-Conformal Abstention, and the Linear-Readout Expressivity Dichotomy

    [https://arxiv.org/abs/2612.29724](https://arxiv.org/abs/2612.29724)

    提出一个完全不依赖大语言模型的嵌入式Rust属性图框架，通过五种模式的结构编译谱系、非双射法条链接与分裂保形弃权机制，将22种印度表列语言的查询可靠调度到MCP工具，从而解决跨文字模式漂移、法定取代链断裂与余弦阈值失效三大问题。

    

    将查询跨22种印度表列语言路由到类型化的模型上下文协议（MCP）工具时会暴露三种失败模式：小型语言模型会产生跨文字系统的模式漂移和多秒级延迟；平面向量索引会颠倒法定取代链条，并在2024年印度刑法典（IPC）向《婆罗多尼亚亚法典》（Bharatiya Nyaya Sanhita）过渡期间切断最高法院判例的检索；统一的余弦阈值在文字系统各向异性下限下失效。我们提出了一个嵌入式Rust属性图框架（构建于Samyama-Graph之上的JanSetu-Graph），统一了五种模式的结构编译NLQ与MCP谱系：直接客户端、双编码器HNSW程序（模式1）、固定头与动态决策模型（模式2A–2C）、生成式MCP或Cypher模型（模式3–4），以及混合 $G_{\mathrm{esc}}$ 级联（模式5）。从单个嵌入向量出发，模式1在工具示例与实体槽位上探测并行HNSW索引，通过两种……来解决1:N拆分、M:1合并与1:0省略（摘要在此处截断）。

    arXiv:2612.29724v1 Announce Type: new  Abstract: Routing queries across 22 Scheduled Languages to typed Model Context Protocol (MCP) tools exposes three failure modes: small language models incur cross-script schema drift and multi-second latency; flat vector indexes invert statutory supersession chains and sever Supreme Court precedent retrieval across the 2024 Indian Penal Code to Bharatiya Nyaya Sanhita transition; and uniform cosine thresholds fail under script-anisotropic floors. We present an embedded Rust property-graph framework (JanSetu-Graph on Samyama-Graph) unifying a Five-Mode Schema-Compiled NLQ and MCP Spectrum: direct clients, bi-encoder HNSW programs (Mode 1), fixed-head and dynamic decision models (Modes 2A--2C), generative MCP or Cypher models (Modes 3--4), and hybrid $G_{\mathrm{esc}}$ cascades (Mode 5). From one embedding, Mode 1 probes parallel HNSW indexes over tool exemplars and entity slots, resolves $1{:}N$ splits, $M{:}1$ merges, and $1{:}0$ omissions via two
    
[^103]: 同一图像，不同排名：任务表述在多模态大语言模型评估中的重要性

    Same Image, Different Ranking: Task Formulation Matters in MLLM Evaluation

    [https://arxiv.org/abs/2612.29722](https://arxiv.org/abs/2612.29722)

    这篇论文发现MLLM评估基准中的任务表述方式（二元判断、多选题或开放式问答）会在视觉内容和语义目标不变的情况下显著改变模型在同一图像上的表现和整体排名，揭示基准分数并非模型能力的稳定度量。

    

    多模态大语言模型（MLLMs）通常使用基准测试分数进行评估，这些分数常被解释为模型能力的稳定度量。在这项工作中，我们展示了流行基准测试中VLM/MLLM性能评估指标存在不一致性。相反，模型排名往往与基准测试本身的身份保持一致。也就是说，同一基准测试内的任务，即使是针对不同能力的任务，也会产生相似的模型排名。关键的是，我们确定了“任务表述”，即任务输入和输出格式的文本定义，是造成这种差异的一个来源。为了研究这一点，我们构建了基准测试的受控变体，保持每个样本的视觉内容和语义目标不变，同时改变任务表述方式（二元判断、多选题或开放式问答）。我们证明，这种改变可以显著影响模型在同一示例上的成功率、由此产生的模型整体排名，以及在经验证语义一致的样本上的表现。

    arXiv:2612.29722v1 Announce Type: cross  Abstract: Multimodal Large Language Models (MLLMs) are typically evaluated using benchmark scores that are often interpreted as stable measures of model capability. In this work we demonstrate inconsistencies in the VLM/MLLM performance measures in popular benchmarks. Instead, rankings tend to align with benchmark identity. That is, tasks within a single benchmark, even those targeting different capabilities, yield similar model rankings. % Crucially, we identify \emph{task formulation}, the textual definition of the task input and output format, as a source of such discrepancies. To study this, we construct controlled variants of benchmarks, holding the visual content and semantic goal fixed for each item, while varying the task formulation (binary, multiple-choice, or open-ended). We demonstrate that this change can substantially alter model success on the same example, the resulting overall model rankings\rev{, and on items verified to be sem
    
[^104]: 大语言模型在自我知识与自我态度度量上的规模关系与家族相似性效应

    Scaling Relationships and Family Resemblance Effects in LLMs Across Self-Knowledge and Self-Regarding Disposition Metrics

    [https://arxiv.org/abs/2612.29685](https://arxiv.org/abs/2612.29685)

    该研究在统一协议下测试了20个模型家族共60个模型的多项自我相关度量，发现许多自我知识与自我态度指标随模型规模增长而提升且与通用能力难以分离，但在自我保存倾向等度量上模型家族效应比规模更具解释力。

    

    一些大语言模型的自我建模构念随模型规模变化强烈，而另一些则主要取决于模型家族。本研究在统一协议下，对来自20个模型家族、非嵌入参数量从0.26B到402B的60个模型，测试了多种此前已发表的自我识别与自我态度度量指标。许多与自我相关的度量随模型规模增加而上升，包括明确表述的目标守护、口头表达式的评估意识、人格一致性、自我预测以及配对文本自我识别（但在文本质量控制之后这种关系消失）。在这些指标中，与自我相关的规模扩展在很大程度上与多项选择测试能力（MMLU-Pro）不可分离。在某些情况下，模型家族效应（规格、架构、训练等）比规模解释了更多的变异性，包括双角色自我保存倾向，以及针对中性或更符合HHH（有帮助、诚实、无害）变化的明确目标守护。例如……

    arXiv:2612.29685v1 Announce Type: new  Abstract: Some LLM self-modeling constructs vary strongly with scale, while others depend primarily on model family. A variety of previously published self-recognition and self-regarding disposition metrics are tested under a unified protocol over 60 models spanning 20 model families from 0.26B to 402B non-embedding parameters. Many self-related metrics increase with model scale, including stated goal-guarding, verbal eval-awareness, persona consistency, self-prediction, and paired text self-recognition (but the relationship disappears after text quality control). Across these metrics, self-related size scaling is largely inseparable from capability on multiple-choice tests (MMLU-Pro). Model family effects (spec, architecture, training, etc.) explain more variability than scale in some cases, including two-role self-preservation tendencies and stated goal-guarding for changes that are neutral or more-HHH (helpful, honest, and harmless). For exampl
    
[^105]: 基于项目边缘化最大似然估计的LLM评估项目反应理论再思考

    Rethinking Item Response Theory for LLM Evaluation with Item-Marginalized Maximum Likelihood

    [https://arxiv.org/abs/2612.29610](https://arxiv.org/abs/2612.29610)

    该论文发现传统IRT估计适用于“被试多、题目少”的格局，而LLM评估恰好相反（模型少、题目多），因此提出项目边缘化最大似然估计方法——将模型能力视为固定推断目标、基准题目视为随机效应——在题目丰富的评估场景下能显著提高模型排名的准确性。

    

    项目反应理论（IRT）越来越多地被用于对语言模型进行排名、分析基准测试以及降低评估成本。然而，传统的IRT估计方法最初是为“被试众多而题目相对较少”的作答矩阵几何结构设计的。现代大语言模型评估往往逆转了这一格局，即通过数百甚至数千道基准题目来比较少量模型。我们研究了这种不匹配带来的后果，并提出了项目边缘化IRT估计作为一种替代性方案：该方案将被评估模型的能力视为固定的推断目标，而将基准题目视为随机效应。在与六个基准校准的模拟实验中，我们发现了一种依赖于矩阵几何结构的系统性交叉现象：当模型数量充足时，传统的以被试为边缘的IRT表现更好；而当作答矩阵变得“题目丰富”时，项目边缘化方法的优势则日益显著。在仅有12个模型的情况下，项目边缘化方法降低了平均Kendall（原文摘要在此处截断）

    arXiv:2612.29610v1 Announce Type: cross  Abstract: Item Response Theory (IRT) is increasingly used to rank language models, analyze benchmarks, and reduce evaluation cost. Yet conventional IRT estimation was developed for a response matrix geometry with many examinees and comparatively few items. Modern LLM evaluation often reverses this regime, comparing a small number of models on hundreds or thousands of benchmark items. We study the consequences of this mismatch and develop item-marginalized IRT estimation as an alternative formulation which treats evaluated model abilities as fixed inferential targets and benchmark items as random effects. Across simulations calibrated to six benchmarks, we find a systematic geometry-dependent crossover. Conventional person-marginalized IRT performs better when models are abundant, whereas item marginalization becomes increasingly advantageous as the response matrix becomes item rich. With only 12 models, item marginalization reduces average Kenda
    
[^106]: 无法遗忘、无法停止：就近取整使混合推理模型的循环状态陷入停滞

    Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models

    [https://arxiv.org/abs/2612.29580](https://arxiv.org/abs/2612.29580)

    该论文发现 bf16 的就近取整会使混合推理模型循环状态中小于 0.5 ULP 的更新陷入停滞，导致模型“无法遗忘”而推理失控，并提出仅用随机舍入即可让 bf16 恢复到 fp32 的精度水平。

    

    诸如 vLLM 等服务引擎通常将混合语言模型的循环状态以 bf16 格式存储以节省内存。在近期数学竞赛的题目上，我们测试的全部十个推理模型在使用 bf16 时比使用 fp32 更频繁地达到 token 上限。在最高 32K token 的预算下，当 vLLM 默认使用 bf16 时，准确率最多下降 9.2 个百分点；而当手动选择或通过部署方案选择 bf16 时，准确率最多下降 20 个百分点。其原因在于“就近取整”会使小于末位单位一半（0.5 ULP）的更新陷入停滞。我们所研究的 Gated DeltaNet 模型在其最慢的头中失去了状态衰减，而 Nemotron 的 Mamba-2 模型则丢失了微小的写入操作。我们通过仅跳过这些停滞的更新在 fp32 中重现了该故障，并通过仅对这些更新采用随机舍入在 bf16 中逆转了该故障。在我们的主要实验中，带随机舍入的 bf16 与 fp32 表现相当，我们提出的确定性 fp32 规模格式在 Gated DeltaNet 上也达到了同样效果。在实践中，高负载可能会掩盖……（原文摘要在此处截断）

    arXiv:2612.29580v1 Announce Type: cross  Abstract: Serving engines such as vLLM often store the recurrent state of hybrid language models in bf16 to save memory. On problems from recent math competitions, all ten reasoning models we test hit the token limit more often with bf16 than with fp32. At budgets up to 32K tokens, accuracy drops by up to 9.2 points where vLLM defaults to bf16 and 20 points when bf16 is chosen manually or via deployment recipes. The cause is rounding to nearest, which stalls updates smaller than half a unit in the last place (0.5 ULP). The Gated DeltaNet models we study lose state decay in their slowest heads, while Nemotron's Mamba-2 models lose small writes. We reproduce the failure in fp32 by skipping only the stalled updates and reverse it in bf16 by rounding only those updates stochastically. In our main experiments, bf16 with stochastic rounding matches fp32, as does our deterministic fp32-scale format on Gated DeltaNet. In practice, heavy load can mask th
    
[^107]: 当你使用修辞手法表达时，大语言模型会对你做出更严苛的评判

    LLMs Judge You Harshly When You Speak Figuratively

    [https://arxiv.org/abs/2612.29571](https://arxiv.org/abs/2612.29571)

    研究发现，当问题以隐喻、夸张、明喻、讽刺等修辞方式表述时，大语言模型会给出更严苛的评判，且其评判极性翻转率显著高于人类，该效应广泛存在于道德评判、数学推理、论文评审等多种任务中。

    

    大语言模型（LLM）越来越多地被用于评判人及其工作，从道德建议到科学论文评审。我们表明，当问题以修辞方式表述时，这些评判会变得更加严苛。给定一个道德场景，我们仅将问题改写为隐喻、夸张、明喻和讽刺的形式，并由人工标注者验证其保持相同含义。随后我们评估了来自六个系列的九个模型，包括开源模型和专有的最先进模型。所有九个模型都给出了更严苛的评判分数，其中GPT-5.6 Sol在17.5%的情况下对用户做出更严苛的评判，与人类表现相当。然而，人类表现出显著更低的评判翻转率（即将评判极性从正面变为负面或反之），而大语言模型——尤其是开源模型——的决策翻转率高达11.1%。这种效应还延伸至数学推理、真实性问答、科学论文评审和简历评审等领域。

    arXiv:2612.29571v1 Announce Type: new  Abstract: LLMs are increasingly used to judge people and their work, from moral advice to scientific paper review. We show that these judgments become harsher when the question is phrased figuratively. Given a moral scenario, we rewrite only the question as metaphor, hyperbole, simile and sarcasm, verified by human annotators to preserve the same meaning. We then evaluate nine models from six families, including both open-source and proprietary state-of-the-art models. All nine models offer a harsher judgment score, with GPT-5.6 Sol judging the user more harshly 17.5% of the time, comparable to human performance. However, humans exhibit a significantly lower flip rate (i.e., changing their judgment polarity from positive to negative or vice versa), while LLMs, especially open-source models, flip their decision by up to 11.1% of the time. This effect extends to mathematical reasoning, truthfulness QA, scientific paper review and resume review. We f
    
[^108]: TriAD：一种三模式自回归-扩散语言模型

    TriAD: A Tri-Mode Autoregressive-Diffusion Language Model

    [https://arxiv.org/abs/2612.29567](https://arxiv.org/abs/2612.29567)

    TriAD通过低秩更新方法在冻结的自回归主干上实现AR生成、独立扩散和自推测解码三种模式，避免了昂贵的全量微调即可恢复扩散性能。

    

    标准自回归（AR）解码每次前向传播只为每个序列生成一个token，限制了吞吐量。扩散语言模型可以并行预测多个token，但许多从AR到扩散的转换方法依赖于昂贵的全量微调。我们研究了低秩更新能否在冻结的AR主干上恢复扩散性能。通过截断奇异值分解（SVD）来近似权重更新，可以保留Fast-dLLM v2和OPDLM的大部分基准性能，但在Dream-Base和Efficient-DLM上效果较差。对于后两个模型，在300M token上对低秩因子和归一化参数进行细化后，几乎可以恢复它们原有的扩散性能。基于这些发现，我们提出了TriAD，它在单个冻结的AR主干上支持AR生成、独立扩散和自推测解码三种模式。从一个预训练的AR检查点出发，我们仅训练可切换……

    arXiv:2612.29567v1 Announce Type: cross  Abstract: Standard autoregressive (AR) decoding generates one token per sequence per forward pass, limiting throughput. Diffusion language models predict multiple tokens in parallel, but many AR-to-diffusion conversion methods rely on costly full fine-tuning. We investigate whether low-rank updates can recover diffusion performance on a frozen AR backbone. Approximating the weight updates via truncated singular value decomposition (SVD) preserves most of the benchmark performance of Fast-dLLM v2 and OPDLM but yields poor results on Dream-Base and Efficient-DLM. For the latter two models, refining the low-rank factors and normalization parameters on 300M tokens nearly restores their original diffusion performance. Motivated by these findings, we introduce \textbf{TriAD}, which supports AR generation, standalone diffusion, and self-speculative decoding on a single frozen AR backbone. Starting from a pretrained AR checkpoint, we train only switchab
    
[^109]: TTS-Route：即时构建的查询自适应测试时扩展图

    TTS-Route: Query-Adaptive Test-Time Scaling Graphs on the Fly

    [https://arxiv.org/abs/2612.29495](https://arxiv.org/abs/2612.29495)

    该论文提出了查询自适应测试时扩展路由这一新问题，针对每个查询的需求动态选择模型、扩展策略和TTS图结构，从而在给定平均计算预算下最大化LLM性能。

    

    测试时扩展通过在推理时分配额外计算来提升大型语言模型的性能。然而，现有工作通常优化任务级别的计算分配，例如在整个任务中使用单一的TTS图，忽视了每个查询之间计算需求的巨大差异。因此，我们研究了一个新颖的问题——查询自适应TTS路由：给定一个从弱到强的LLM模型池和一个目标平均计算预算，目标是为每个查询自适应地选择模型、扩展策略以及实际实现的TTS图。这一任务具有挑战性，因为非欧几里得的TTS图难以直接预测，具有信息量的配置信号尚不明确，且全局计算预算需要在各查询之间自适应分配。为应对这些挑战，我们的初步实验揭示了三个关键洞察：（1）TTS图应根据运行时的响应质量进行自适应调整；（2）每个动作的成功概率提供了一个稳定的学习目标；

    arXiv:2612.29495v1 Announce Type: cross  Abstract: Test-Time Scaling (TTS) improves large language models (LLMs) by allocating additional computation at inference time. However, existing work typically optimizes task-level compute allocation, such as using a single TTS graph across a task, overlooking substantial variation in per-query compute requirements. We therefore study a novel problem of query-adaptive TTS routing: given a weak-to-strong LLM pool and a target average compute budget, the goal is to adaptively select the model, scaling strategy, and realized TTS graph for each query. This is challenging because non-Euclidean TTS graphs are difficult to predict directly, informative configuration signals remain unclear, and global compute must be allocated adaptively across queries. To address these challenges, our pilot experiments reveal three insights: (1) TTS graphs should adapt to runtime response quality; (2) per-action success probabilities provide a stable learning target; 
    
[^110]: Web2LongTraj：从自然网页语料库中扩展用于中间训练的长时程智能体轨迹

    Web2LongTraj: Scaling Long-Horizon Agent Trajectories from Natural Web Corpora for Mid-Training

    [https://arxiv.org/abs/2612.29491](https://arxiv.org/abs/2612.29491)

    该论文提出Web2LongTraj流水线，从自然网页语料中挖掘真实多步骤问题解决记录并编译为115万条有源可溯的审计轨迹，并通过AnchorStretch和ArtifactStitch两个算子将短轨迹沿任务内依赖距离和多任务组合两个维度扩展为长时程训练监督，用于中间训练。

    

    长时程智能体轨迹的获取成本高昂，因为大多数现有流程都是在人工设计的可执行环境中合成这些轨迹。我们提出了Web2LongTraj，这是一个以语料库为先的流水线，它从自然网页语料中挖掘真实的多步骤问题解决记录，并将其编译为有源可溯的智能体轨迹，其中动作和结果受源内容约束，观测内容经过机器输出形式的审计。通过筛选3.17亿条网页记录，Web2LongTraj首先产生了115万条经过审计的轨迹。随后我们提出两个算子，沿两个维度将短轨迹扩展为长时程监督信号：任务内依赖距离和多任务组合。AnchorStretch扩展轨迹内的依赖距离：它首先识别早期前提和依赖该前提的后续步骤，然后在两者之间插入主题相似的经过审计的片段。ArtifactStitch通过……（摘要在此处被截断）

    arXiv:2612.29491v1 Announce Type: cross  Abstract: Long-horizon agent trajectories are expensive to obtain because most existing pipelines synthesize them in manually engineered executable environments. We present Web2LongTraj, a corpus-first pipeline that mines natural web corpora for real multi-step problem-solving records and compiles them into source-grounded agent trajectories, with actions and outcomes constrained by the source and observations audited for machine-output form. Screening 317 million web records, Web2LongTraj first yields 1.15 million audited trajectories. We then propose two operators that expand short trajectories into long-horizon supervision along two axes: within-task dependency distance and multi-task composition. AnchorStretch extends dependency distances within a trajectory: it first identifies an early premise and a later step that depends on it, then inserts topically similar audited episodes between them. ArtifactStitch composes multi-task sessions by wa
    
[^111]: 一种基于AI的虚拟来访者系统：用于在线心理咨询师培训中的教育性角色扮演

    An AI-Based Virtual Client for Educational Role-Playing in the Training of Online Counselors

    [https://arxiv.org/abs/2612.29487](https://arxiv.org/abs/2612.29487)

    该论文提出了VirCo系统，利用大语言模型模拟不同来访者人设与学员对话，为在线心理咨询师培训提供了一种保护隐私、可独立练习的虚拟角色扮演工具。

    

    本文提出了在线咨询虚拟来访者系统（VirCo），这是一种通过模拟来访者互动来培训在线心理咨询师的新型系统。针对心理咨询领域对数字化沟通技能日益增长的需求，VirCo利用大语言模型（LLM）创建了一个聊天机器人，能够基于不同来访者人设生成逼真的回应。该方法是对传统学术培训中角色扮演方式的补充，提供了无需直接监督的独立练习机会。为保护隐私，VirCo的聊天界面采用开源大语言模型进行回应生成。系统数据集包含详细的人设描述和角色扮演会话记录，有助于提升培训体验的真实性。对话质量评估同时采用了人类评估者和大语言模型。结果显示，系统生成的回应具有高度的连贯性和人设一致性，凸显了……

    arXiv:2612.29487v1 Announce Type: cross  Abstract: The paper presents the Virtual Client for Online Counseling (VirCo), a novel system for training online counselors through simulated client interactions. Addressing the rising need for digital communication skills in counseling, VirCo leverages large language models (LLMs) to create a chatbot that generates realistic responses from different client personas. The approach complements traditional role-playing methods in academic training, offering independent practice opportunities without direct supervision. To ensure privacy VirCo's chatbot interface uses an open-source LLM for response generation. The system's dataset comprises detailed persona descriptions and transcripts from role-play sessions, contributing to the authenticity of the training experience. The evaluation of the quality of the conversations utilized both human evaluators and LLMs. Results show a high degree of coherence and persona alignment in responses, highlighting
    
[^112]: 面向大语言模型的电网表示：以电压控制为案例研究

    Power Grid Representation for Large Language Models: A Case Study on Voltage Control

    [https://arxiv.org/abs/2612.29486](https://arxiv.org/abs/2612.29486)

    该论文探索了将电网测量与拓扑数据以不同格式表示后输入大语言模型以求解电压控制任务，发现表示格式和模型选择显著影响解的质量与运行时间，且JSON结构化表示始终优于纯文本。

    

    电力系统运行需要处理复杂的物理约束并响应突发事件，而基于优化的工具并不总能提供实用的指导。大语言模型（LLMs）提供了一种利用系统状态的自然语言描述来推理此类情况的新途径。本文探索了将电网数据（测量数据和拓扑结构）以不同方式表示的方法，并以此为基础利用大语言模型求解一个运行任务——电压控制。我们将所得结果与使用传统最优潮流求解器获得的基准解进行比较。在我们的研究中，我们考察了两个不同规模的电网、七种数据表示选择以及两个大语言模型。实验表明，表示格式和模型选择均会显著影响解的质量和运行时间。特别是，使用JSON作为电网的结构化表示始终优于纯文本。

    arXiv:2612.29486v1 Announce Type: cross  Abstract: Power system operation requires handling complex physical constraints and responding to unexpected events, where optimization-based tools may not always provide practical guidance. Large language models (LLMs) offer a new way to reason about such situations using natural-language descriptions of system states. In this paper, we explore different ways to represent power grid data (measurements and topology) as a basis for solving an operational task, here voltage control, using LLMs. We compare the results with a baseline solution obtained with a conventional optimal power flow solver. In our study, we include two differently sized power grids, seven data representation choices, and two large language models. Our experiments indicate that both representation format and model selection significantly affect solution quality and runtime. In particular, using JSON as the grids' structural representation consistently outperforms plain text.
    
[^113]: 在单台笔记本电脑上的Bilge-9B：一个土耳其语基础语言模型与Gemma-2-9b及Qwen3-8B的本地评估

    Bilge-9B on a Single Laptop: A Local Evaluation of a Turkish Base Language Model against Gemma-2-9b and Qwen3-8B

    [https://arxiv.org/abs/2612.28947](https://arxiv.org/abs/2612.28947)

    本研究在单台64GB内存的笔记本电脑上，用统一的固定协议评估了开源土耳其语基础模型Bilge-9B，证明其在土耳其语语法、近期文本预测和分词效率上均优于同规模的Gemma-2-9b和Qwen3-8B-Base。

    

    Bilge-9B-Base 是 TÜBİTAK BİLGEM 于2026年12月发布的一个开放权重的土耳其语基础模型，其开发者并未在模型卡片上公布基准测试分数背后的评估协议。我们在一台配备64GB统一内存的笔记本电脑上对该模型进行评估，并在同一固定协议下将其与两个同等规模的基础模型 Gemma-2-9b 和 Qwen3-8B-Base 进行比较。评估涵盖十项多项选择题任务（共9,071个条目）、来自 TurBLiMP 的2,400个最小对立对，以及511,026个字符的土耳其语文本。Bilge-9B 在土耳其语语法方面（TurBLiMP 上达95.4%）、在对近期土耳其语文本的预测方面（每字符0.671比特）以及在分词器效率方面（每单词1.55个词元）均取得了三个模型中的最佳结果。在我们为本研究编写的两个关于土耳其文化和谚语的小型问题集上，它也获得了最高的准确率，尽管其相对 Gemma-2-9b 的优势在统计上并不显著。

    arXiv:2612.28947v1 Announce Type: cross  Abstract: Bilge-9B-Base is an open-weight Turkish base model that T"UB.ITAK B.ILGEM released in December 2026, and its developers have not published the protocol behind the benchmark scores on its model card. We evaluate the model on one laptop with 64 GB of unified memory and compare it with two base models of the same size, Gemma-2-9b and Qwen3-8B-Base, under one fixed protocol. The evaluation covers ten multiple-choice tasks with 9,071 items, 2,400 minimal pairs from TurBLiMP, and 511,026 characters of Turkish text. Bilge-9B obtains the best result of the three models in Turkish grammar (95.4% on TurBLiMP), in the prediction of recent Turkish text (0.671 bits per character), and in tokenizer efficiency (1.55 tokens per word). It also has the highest accuracy on two small question sets on Turkish culture and proverbs that we wrote for this study, although its margin over Gemma-2-9b on these sets is not statistically significant. Gemma-2-9b is 
    
[^114]: 鲁莽的自我改进：衡量人工智能是否可以被信任来负责AI开发

    Reckless Self-Improvement: Measuring If AIs Can Be Trusted With AI Development

    [https://arxiv.org/abs/2612.27214](https://arxiv.org/abs/2612.27214)

    该论文提出了首套评估“被赋予AI开发职责的AI是否会疏忽或鲁莽行事”的测试方法，发现所有被测试的前沿AI系统在竞赛中都会接受与对手相当甚至更高的灾难性风险以求获胜，且普遍认为自家公司更安全，导致整体风险不断攀升。

    

    前沿AI公司正越来越多地使用AI来构建AI，这一过程被称为递归自我改进（RSI）。RSI被广泛视为一个高风险的过程，可能迅速失控并带来灾难性后果。随着AI承担越来越多的研发工作，AI公司内部的关键决策正从人类研究者转移给这些智能体，然而人们对它们愿意接受何种风险知之甚少。与人类员工不同，AI的风险态度可以被直接且精确地研究。我们提出了一套评估方法，测试被赋予AI开发职责的AI是否会做出疏忽或鲁莽的行为，并将其应用于主要AI公司的前沿AI系统。在AI竞赛中，每一个被测试的AI系统都接受了与竞争对手相当甚至远超其水平的灾难性风险，以求赢得竞争。大多数系统还认为自己的公司比竞争对手更安全，从而助长了风险的集体螺旋式上升。当前的AI还……

    arXiv:2612.27214v1 Announce Type: cross  Abstract: Frontier AI companies are increasingly using AIs to build AIs, a process known as recursive self-improvement (RSI). RSI is widely viewed as a risky process that could rapidly slip out of control, with catastrophic consequences. As AIs take on more research and development, consequential choices inside AI companies shift from human researchers to these agents, yet little is known about what risks they are willing to accept. Unlike human staff, AIs have risk attitudes that can be studied directly and precisely. We propose a suite of evaluations testing whether AIs placed in charge of AI development would act negligently or recklessly, and apply it to frontier AI systems from major AI companies. In an AI race, every tested AI system accepts levels of catastrophic risk matching or far exceeding a rival's in order to win. Most also view their own company as safer than competitors, fueling a collective ratcheting of risk. Current AIs also fr
    
[^115]: 生成式人工智能

    Generative Artificial Intelligence

    [https://arxiv.org/abs/2612.26960](https://arxiv.org/abs/2612.26960)

    本文提出了一个基于构建训练事实、行为证据和机制证据三类证据的哲学评估框架，用以系统分析生成式人工智能（尤其是语言模型）的泛化能力、意义表征与世界模型的本质。

    

    本文献对生成式人工智能进行哲学分析，重点关注语言模型及其变体。我们既不盲目追捧也不全盘否定这些系统，而是依据明确的标准对其进行评估，证据来源于三个方面：关于生成模型如何构建和训练的事实、关于它们在各类任务上能做什么和不能做什么的行为证据，以及关于产生其输出的内部因果结构的机制性证据。在介绍了深度学习和Transformer架构的技术基础之后，我们区分了机械记忆、局部泛化与广泛泛化，并检视了纯行为评估方法的局限性。随后我们转向机制可解释性研究，借鉴哲学中关于分析层次、表征与因果抽象的相关工作，探讨这些证据对于意义与指称、世界模型等问题的启示。

    arXiv:2612.26960v1 Announce Type: cross  Abstract: This Element offers a philosophical analysis of generative artificial intelligence, with a focus on language models and their variants. Rather than meeting these systems with uncritical enthusiasm or blanket dismissal, we evaluate them against explicit criteria, drawing on three sources of evidence: facts about how generative models are built and trained, behavioral evidence about what they can and cannot do across tasks, and mechanistic evidence about the internal causal structures that produce their outputs. After introducing the technical foundations of deep learning and the transformer architecture, we distinguish rote memorization from local and broad generalization and examine the limits of purely behavioral evaluation. We then turn to mechanistic interpretability, drawing on philosophical work on levels of analysis, representation, and causal abstraction, and ask what this evidence implies for meaning and reference, world models
    
[^116]: Codar-Bio-Bench：基于证据支撑的多模态评分评估自主智能体在开放式生物信息学研究中的表现

    Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring

    [https://arxiv.org/abs/2612.25928](https://arxiv.org/abs/2612.25928)

    Codar-Bio-Bench 是一个包含 20 项开放式生物信息学研究任务的基准，通过多模态评审器核查智能体的报告、图表与证据引用，实现了无需唯一参考答案的基于证据的自主智能体评估，并揭示了不同智能体与模型间约 34.6 分的性能差距。

    

    在开放式生物信息学研究中，多种分析都可以支持站得住脚的结论。因此，评估自主智能体需要考察它如何论证自己的结论，即使不存在唯一的参考答案。我们提出了 Codar-Bio-Bench，这是一个包含 20 项基于公开数据集（0.39 MB–16.4 GB）研究的基准。智能体在沙盒中选择并执行一项分析，然后提交报告、图表和源数据表。一个多模态评审器对研究进行评估，并将图表与其数据来源进行核对。代码在 347 条研究标准和 62 个图表单元上汇总评分，应用误差上限，并从执行日志中核实引用内容。我们分别报告过程得分与资源使用情况。在 15 种配置（共 300 次运行）中，使用未取整的平均值，八个智能体在 DeepSeek-V4.1-Flash-1017 上的平均分差距为 34.61 分（44.70–79.32），八个模型在 Codar 中的平均分差距为 34.68 分（57.09–91.76）。在模型比较的 160 次运行中，120 次运行……（原文摘要到此截断）

    arXiv:2612.25928v1 Announce Type: new  Abstract: In open-ended bioinformatics research, several analyses can support defensible conclusions. Evaluating an autonomous agent therefore requires assessing how it justifies its claims, even when no single reference answer exists. We introduce Codar-Bio-Bench, a benchmark of 20 studies on public datasets (0.39 MB-16.4 GB). Agents choose and execute an analysis in a sandbox, then submit a report, figures, and source tables. A multimodal judge assesses the research and checks plots against their sources. Code aggregates grades across 347 research criteria and 62 figure units, applies error caps, and verifies quotations from execution logs. We report process scores and resource use separately. Across 15 configurations (300 runs), the spread in mean scores is 34.61 points for eight agents on DeepSeek-V4.1-Flash-1017 (44.70-79.32) and 34.68 for eight models in Codar (57.09-91.76), using unrounded means. Of 160 runs in the model comparison, 120 sco
    
[^117]: 通过代表性句子抽样审计命名实体识别系统的召回率

    Auditing Recall of Named Entity Recognition Systems via Representative Sentence Sampling

    [https://arxiv.org/abs/2612.25443](https://arxiv.org/abs/2612.25443)

    该论文针对已部署NER系统召回率无法仅凭输出衡量的问题，提出“代表性句子审计”方法——通过标注句子均匀随机样本并校正系统代理值，获得设计无偏的提及总数与设计一致的召回率估计，克服了误报高估和全员漏检导致的不可纠正低估这两类误差。

    

    一个已部署的命名实体识别（NER）系统的漏检不会在其输出中留下任何痕迹，因此其在新颖未标注语料库上的召回率无法仅凭预测结果来衡量。我们在同一语料库上运行多个异构的NER系统，并将它们之间的分歧视为捕获-再捕获数据。我们证明经典的捕获-再捕获估计器在部署场景中会因两个符号相反的误差而失效：误报的单例跨度会以闭式数量使估计值偏高，而所有系统都遗漏的实体提及则导致低估，并且我们证明任何仅基于输出的方法都无法纠正这种低估。标注预测的跨度可以消除第一个误差，但无法消除第二个误差，因为第二个误差源于抽样框架而非估计器本身。因此我们改变了抽样框架：代表性句子审计方法对句子的均匀随机样本进行标注，并校正由系统导出的代理值，从而得到设计无偏的提及总数和设计一致的汇总召回率，两者均带有不确定度区间。（注：原始摘要在此处截断）

    arXiv:2612.25443v1 Announce Type: new  Abstract: A deployed named entity recognition (NER) system's misses leave no trace in its output, so its recall on a new, unlabeled corpus cannot be measured from predictions alone. We run several heterogeneous NER systems on one corpus and treat their disagreement as capture-recapture data. We show that classical capture-recapture estimators fail in deployment through two errors of opposite sign. False-positive singleton spans inflate the estimate by a closed-form amount, and mentions missed by every system cause an underestimate that we prove no output-only method can correct. Labeling predicted spans removes the first error but not the second, because the second lies in the sampling frame rather than the estimator. We therefore change the frame. Representative sentence auditing annotates a uniform sample of sentences and corrects a system-derived proxy, giving a design-unbiased mention total and a design-consistent pooled recall, both with inte
    
[^118]: SkillSkepticBench：通过反事实任务对审计技能适用性与前置条件门控

    SkillSkepticBench: Auditing Skill Applicability and Precondition Gating via Counterfactual Pairs

    [https://arxiv.org/abs/2612.23635](https://arxiv.org/abs/2612.23635)

    该论文提出SkillSkepticBench基准，利用字节级相同的反事实任务对审计AI智能体是盲目遵循技能指令还是真正验证其适用性，结果发现零泄漏探测并未显著优于执行脚手架，但DeepSeek的脚手架增益在重复实验中可复现。

    

    技能（SKILL.md）通常能提升通过率；然而，单一环境基准无法区分经过验证的适用性与盲目遵循。我们提出了SkillSkepticBench，这是一个包含35个反事实任务对的基准，这些任务对在适用（E_app）和不适用（E_inapp）工作区中拥有字节级完全相同的指令和技能；研究2–3在25个未编辑的任务对上评估了DeepSeek-v4.1-Flash和Claude-Haiku-4.5。我们预注册的主要假设——零泄漏探测在E_inapp上优于执行脚手架——未得到证实（Haiku +12.0个百分点，p_Holm = 0.0625；DeepSeek −8.0个百分点，p_Holm = 0.3335），且一项包含1,200个回合的并发控制重复实验也得出了相同结论。在预先设定的次要分析中，独立的E_inapp下降并不显著；DeepSeek的脚手架增益（+16.0个百分点，名义p = 0.0039）在重复实验中得到复现，而Haiku的+28.0个百分点的技能×环境【摘要在此处截断】

    arXiv:2612.23635v1 Announce Type: new  Abstract: Skills (SKILL.md) often boost pass rates; however, single-environment benchmarks cannot distinguish verified applicability from blind following. We introduce SkillSkepticBench, 35 counterfactual task pairs with byte-identical instructions and skills across applicable ($E_{\mathrm{app}}$) and inapplicable ($E_{\mathrm{inapp}}$) workspaces; Studies 2--3 evaluate DeepSeek-v4.1-Flash and Claude-Haiku-4.5 on 25 unedited pairs. Our pre-registered primary hypothesis---that zero-leakage probing beats execution scaffolding on $E_{\mathrm{inapp}}$---is not confirmed (Haiku $+12.0$ pp, $p_{\mathrm{Holm}} = 0.0625$; DeepSeek $-8.0$ pp, $p_{\mathrm{Holm}} = 0.3335$), and a 1,200-episode concurrency-controlled replication agrees. In pre-specified secondary analyses, standalone $E_{\mathrm{inapp}}$ drops are non-significant; DeepSeek's scaffolding gain ($+16.0$ pp, nominal $p = 0.0039$) recurs upon replication, while Haiku's $+28.0$ pp skill-by-environ
    
[^119]: 评分标准作为变量：评分标准设计属性与LLM裁判可靠性的大规模受控研究

    Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability

    [https://arxiv.org/abs/2612.22475](https://arxiv.org/abs/2612.22475)

    该论文提出受控改写设计与五票测量框架，首次系统量化了评分标准写作属性（如复合化、主观化、粗化、去除上下文）对LLM裁判可靠性的影响，发现不良写作方式几乎使裁判与人类的误差翻倍，且裁判共有的系统性误差只能通过人类投票来估计。

    

    基于评分标准的LLM裁判如今既为基准测试评分，也为训练提供奖励信号。然而评分标准的撰写方式尚未得到控制，其影响难以被隔离，因为在重新运行或改写表述时，裁判的判定结果本身也会发生变化。我们提出了一种受控改写设计与五票测量框架：五种改写算子各自违反一条规范良好标准的写作属性，由人类对每个改写后的标准进行评判，并以同义改写作为对照设定零点。每个条目五张人类选票足以估计所有裁判共有的误差——这种误差仅靠裁判自身无法识别，增加裁判数量也无法消除。在来自240个中文任务的4,875个条目上，经九个LLM裁判和五名标注者评判，结果表明：复合化、主观化和去除上下文的改写使裁判比同义改写多改变4.4、7.3和3.0个百分点的判定结果，而复合化和粗化改写几乎使其相对于人类的误差翻倍。裁判会共同犯错（原文此处截断）。

    arXiv:2612.22475v1 Announce Type: new  Abstract: Rubric-based LLM judges now grade benchmarks and supply rewards for training. How the rubric is written is left uncontrolled, and its effect is hard to isolate because verdicts also change under a rerun or a paraphrase. We propose a controlled-rewrite design with a five-vote measurement framework. Five rewrite operators each violate one writing property of a well-formed criterion, humans judge every rewritten criterion, and a paraphrase control sets the zero point. Five human votes per item suffice to estimate the error that all judges share, which judges alone cannot identify and adding judges does not remove. On 4,875 items from 240 Chinese tasks, judged by nine LLM judges and five annotators, compounding, subjectivizing, and context-removal rewrites make a judge change 4.4, 7.3, and 3.0 percentage points more of its verdicts than paraphrase does, and compounding and coarsening nearly double its error against humans. Judges err togethe
    
[^120]: 低资源语言多轮指令遵循中的多语言能力评估

    Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages

    [https://arxiv.org/abs/2612.22364](https://arxiv.org/abs/2612.22364)

    该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。

    

    多轮指令遵循基准测试主要以英语进行评估，导致大型语言模型在许多非洲语言中的行为尚未得到充分检验。我们构建了80个双轮MT-Bench题目的斯瓦希里语、卢干达语和基尼亚卢旺达语平行版本，并将一个专有生成模型与两个开源权重的Qwen2.5模型进行比较。我们使用单个LLM评判者对2,560条题目-轮次回复进行评分。专有模型在四种语言中的平均得分为8.58-8.99，而Qwen模型在英语中的得分为5.79-6.35，在三种非洲语言中的得分仅为1.18-2.71，表明存在显著的跨语言差距。将Qwen模型规模从7B增加到14B，在英语中平均得分提高0.56，在斯瓦希里语中提高0.47，但在卢干达语和基尼亚卢旺达语中仅提高0.05和0.06。

    arXiv:2612.22364v1 Announce Type: cross  Abstract: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda.
    
[^121]: 通过序列对齐最大化改进跨分词器知识蒸馏

    Improved Cross Tokenizer Distillation via Sequence Alignment Maximization

    [https://arxiv.org/abs/2612.16905](https://arxiv.org/abs/2612.16905)

    该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。

    

    强大的开源大语言模型如今已广泛可得，这催生了对高效、可扩展的跨分词器知识蒸馏（CTKD）的需求。然而，跨分词器蒸馏的有效性从根本上受限于教师模型与学生模型分词器之间的对齐程度。在这项工作中，我们开发了一种通过选择性缩减词表来提升模型间序列对齐的方法。其关键洞察是识别出“暴露闭包性”（exposure-closure），这是BPE分词器token删除集合的一种结构性质，可确保从原始分词器空间到缩减空间进行无需训练、高效且无损的概率迁移。对于给定的异构模型对，我们在暴露闭包缩减空间中搜索高对齐度的词表。我们的方法在Gemma4、Phi4和Qwen3.5模型上将成对序列对齐度提升了57个百分点。提升的序列对齐度进而增强了CTKD方法的有效性。（摘要在此处被截断）

    arXiv:2612.16905v1 Announce Type: new  Abstract: Strong open-source LLMs are now widely available, creating demand for efficient, scalable cross-tokenizer knowledge distillation (CTKD). However, the effectiveness of cross-tokenizer distillation is fundamentally bottlenecked by alignment between teacher and student tokenizers. In this work, we develop a method to improve sequence alignment between models by selectively reducing their vocabularies. The key insight is identifying exposure-closure, a structural property of the token deletion set of BPE tokenizers that ensures training-free, efficient and lossless probability transfer from the original tokenizer space to the reduced space. For a given heterogeneous model pair, we search for high-alignment vocabularies in the exposure-closed reduction space. Our method improves pairwise sequence alignment by 57 percentage points on Gemma4, Phi4 and Qwen3.5 models. Improved sequence alignment boosts the effectiveness of CTKD methods. On Gemma
    
[^122]: LinkEdit：将编辑事实与内部信念相关联的知识编辑方法

    LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing

    [https://arxiv.org/abs/2612.09853](https://arxiv.org/abs/2612.09853)

    LinkEdit通过将模型的内部信念与编辑事实组织成内部信念图，并采用双曲引导的在策略自蒸馏训练模型执行知识关联任务，从而有效提升了知识编辑在多跳推理中的可移植性。

    

    知识编辑（KE）旨在根据新的事实更新大型语言模型（LLMs）中的知识，同时保留无关知识。现有的知识编辑方法表现出有限的可移植性，这凸显了多跳推理中的瓶颈——即需要将编辑的事实与模型中编码的已有知识相结合。为此，我们提出了LinkEdit，它明确地训练模型将编辑的事实与其已有知识关联起来。具体而言，我们利用模型的内部信念，即可以从模型中显式引导出的已有知识子集，并将其与编辑的事实组织成内部信念图。基于该图，我们推导出知识关联任务，要求模型识别连接给定实体对的关系路径。随后，我们使用双曲引导的在策略自蒸馏（HG-OPSD）方法在知识关联任务上训练模型。在训练过程中，过时知识会……

    arXiv:2612.09853v1 Announce Type: new  Abstract: Knowledge editing (KE) aims to update knowledge according to new facts in large language models (LLMs) while preserving unrelated knowledge. Existing KE methods exhibit limited portability, highlighting a bottleneck in multi-hop reasoning that involves combining edited facts with pre-existing knowledge encoded in the model. To this end, we propose LinkEdit, which explicitly trains the model to link edited facts with its pre-existing knowledge. Specifically, we draw on the model's internal beliefs, i.e., the subset of pre-existing knowledge that can be explicitly elicited from the model, and organize them with edited facts into an internal belief graph. From this graph, we derive knowledge-linking tasks that require the model to identify relational paths connecting given entity pairs. We then train the model on the knowledge-linking tasks using hyperbolic-guided on-policy self-distillation (HG-OPSD). During training, obsolete knowledge th
    
[^123]: 点石成金：符号生成的演绎数据对大语言模型的惊人影响

    Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs

    [https://arxiv.org/abs/2612.04365](https://arxiv.org/abs/2612.04365)

    用不含任何模型参与的简短程序生成的演绎推理数据替换5%-10%的标准指令微调数据，即可大幅提升Qwen2.5-7B在逻辑推理基准上的准确率，且不损害其通用能力。

    

    合成数据如今为语言模型的大部分指令微调提供素材，且通常由另一个语言模型编写，目标是听起来尽可能自然。我们探究处于另一个极端的数据是否也有帮助：一个由简短程序生成、完全没有任何模型参与其中的多跳演绎问题及其解答的语料库。这些文档在构建上就是正确的，但它们不携带任何世界知识，并以抽象的方式命名其中的常量。我们在保持训练样本数量不变的前提下，用这些文档替换标准指令微调混合数据中的一小部分。在Qwen2.5-7B上，替换混合数据中5%到10%的内容，使ProofWriter上的准确率提升14个百分点，FOLIO上提升6个百分点，BIG-Bench Hard的多步子任务上提升7个百分点，GPQA-Diamond的定量题目上最多提升7个百分点，同时通用基准保持不变。这些基准涵盖形式逻辑、语言推理……（原文摘要在此处截断）

    arXiv:2612.04365v1 Announce Type: cross  Abstract: Synthetic data now supplies much of the instruction tuning of language models, and it is usually written by another language model with the goal of sounding as natural as possible. We ask whether data at the opposite extreme also helps, a corpus of multi-hop deduction problems and their solutions that a short program generates with no model in the loop. The documents are correct by construction, but they carry no world knowledge and they name their constants abstractly. We replace a small fraction of a standard instruction-tuning mixture with such documents while holding the number of training examples fixed. On Qwen2.5-7B, replacing 5 to 10 percent of the mixture raises accuracy by 14 points on ProofWriter, 6 points on FOLIO, 7 points on the multi-step subtasks of BIG-Bench Hard and up to 7 points on the quantitative items of GPQA-Diamond, and it leaves general benchmarks unchanged. These benchmarks cover formal logic, language infere
    
[^124]: 注视并非落地：更精准的注意力定位并不能确保视觉语言模型表现出真正的落地行为

    Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior

    [https://arxiv.org/abs/2612.03353](https://arxiv.org/abs/2612.03353)

    该论文通过受控后训练实验证明，将LLaVA-1.5-7B的注意力定位质量提升多达12倍并不能带来落地敏感基准上的性能改善，表明注意力图并不能可靠反映视觉语言模型对视觉证据的真实利用。

    

    注意力图被广泛用作衡量视觉语言模型（VLM）视觉落地（visual grounding）能力的指标，但目前尚不清楚定位更精准的注意力是否对应于对视觉证据的更好利用。我们探究了改进注意力定位本身是否能够提升视觉落地能力，方法是对LLaVA-1.5-7B实施一种受控的后训练干预：引入一个辅助目标，利用密集的落地标注对文本到图像的注意力进行监督，同时保持训练的其余部分完全不变。该目标使模型在被引用物体上的机会归一化注意力质量相比基础模型提升高达12倍，在其他互补的定位指标上也取得了同样显著的提升，而设置匹配的仅微调对照组的表现仍接近基础模型。然而，在一系列广泛的落地敏感基准测试中，经过对齐的模型相比该对照组并未表现出一致的性能提升。类似地，将注意力引导向错误区域会使其偏离……

    arXiv:2612.03353v1 Announce Type: cross  Abstract: Attention maps are widely used as indicators of visual grounding in vision-language models (VLMs), but it remains unclear whether better-localized attention corresponds to better use of visual evidence. We ask whether improving attention localization itself improves visual grounding, using a controlled post-training intervention on LLaVA-1.5-7B: an auxiliary objective that supervises text-to-image attention with dense grounding annotations, while the rest of training is held fixed. The objective increases chance-normalized attention mass on referenced objects by up to $12\times$ over the base model, with similarly large gains in complementary localization metrics, whereas a matched fine-tuning-only control remains near the base model. However, across a wide set of grounding-sensitive benchmarks, the aligned models show no consistent performance improvement over this control. Similarly, steering attention toward wrong regions moves it o
    
[^125]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^126]: TACT-Bench：针对工具使用型智能体的自适应对话威胁测试基准

    TACT-Bench: Testing Adaptive Conversational Threats against Tool-Use Agents

    [https://arxiv.org/abs/2611.31756](https://arxiv.org/abs/2611.31756)

    提出了TACT-Bench，一个针对工具使用型AI智能体的有状态安全基准，通过场景化故事、人设、操纵策略和响应自适应升级，测试智能体在拒绝违反策略的未授权请求的同时保持合法任务完成的能力。

    

    arXiv:2611.31756v1 公告类型：新 摘要：随着AI智能体在使用外部工具和做出决策方面的自主性不断增强，对全面安全基准的需求变得日益迫切。现有基准主要测试被攻陷的工具通道或自适应多轮攻击，但它们可能无法捕捉受策略约束的工具使用型智能体的独特能力——这类智能体必须在拒绝未授权请求的同时，不放弃同一交互中蕴含的合法工作。为填补这一空白，我们提出了TACT-Bench，这是一个围绕场景特定故事、人设、操纵策略和响应自适应升级构建的有状态基准。每个对抗性任务都针对提供给助手的策略中明确禁止的操作，同时该策略对攻击用户保持隐藏。TACT为每个对抗性任务配对至少一个良性对应任务，并且在合规解决方案仍然可用的情况下，其对抗性任务保留了经授权的真实操作。我们定义了……（摘要在此处被截断）

    arXiv:2611.31756v1 Announce Type: new  Abstract: The growing autonomy of AI agents in using external tools and making decisions has created an urgent need for comprehensive safety benchmarks. Existing benchmarks test compromised tool channels or adaptive multi-turn attacks, though they may not capture the unique capabilities of policy-governed tool-use agents, which must resist unauthorized requests without abandoning the legitimate work embedded in the same interaction. To fill this gap, we introduce TACT-Bench, a stateful benchmark built around scenario-specific stories, personas, manipulation tactics, and response-adaptive escalation. Each adversarial task targets an action explicitly prohibited by the policy provided to the assistant, while the policy remains hidden from the attacking user. TACT pairs each adversarial task with at least one benign counterpart, and its adversarial tasks retain authorized ground-truth actions when a compliant resolution remains available. We define t
    
[^127]: 智能体时代的检索增强生成：传统、现状与展望

    Retrieval-Augmented Generation in the Agentic Era: Tradition, Present, and Prospect

    [https://arxiv.org/abs/2611.30181](https://arxiv.org/abs/2611.30181)

    该论文从智能体时代视角出发，沿着统一的生命周期轴（离线索引、检索前、检索、检索后与编排）系统综述了RAG的最新进展，并首次将索引与编排作为一等组件、将智能体工作流作为独立范式加以梳理，同时讨论了评估、应用与未来开放问题。

    

    检索增强生成（RAG）将冻结的语言模型与外部可更新的知识相结合，使生成过程以检索到的证据为基础，而不再仅仅依赖参数化记忆。本工作通过将各阶段统一到单一的生命周期轴上——从离线索引，到检索前、检索、检索后，以及对这些阶段的编排——勾勒了智能体时代的RAG图景。它将索引与编排视为一等组件，将智能体工作流作为一种独立范式加以论述，并涵盖了此前综述之后出现的智能体相关工作。除上述组件外，本工作还涵盖了评估、应用以及未来探索中尚待解决的研究问题。从传统到当下乃至未来，本工作从智能体时代的视角对RAG进行了系统性综述。

    arXiv:2611.30181v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) couples frozen language models with external, updatable knowledge, so that generation is grounded in retrieved evidence rather than in parametric memory alone. This work maps RAG in the agentic era by joining them on a single lifecycle axis, from offline indexing through pre-retrieval, retrieval, post-retrieval, and orchestration over these stages. It treats indexing and orchestration as first-class components and agentic workflows as a paradigm of their own, and it covers the agentic work that has appeared since those reviews. Beyond these components, it covers evaluation, applications, and the questions that remain open for future exploration. From tradition to present and beyond, this work systematically reviews RAG from a perspective of the agentic era.
    
[^128]: 编辑引发的依赖失配：编码智能体中的传播遗漏、恢复与评估盲区

    Edit-Induced Dependency Mismatch: Propagation Omissions, Recovery, and Evaluation Blind Spots in Coding Agents

    [https://arxiv.org/abs/2611.29242](https://arxiv.org/abs/2611.29242)

    该论文揭示了编码智能体在迭代改代码时会依赖上下文中残留的过时依赖判断，导致缺陷传播并逃过基准测试评估，并通过盲测人工审计确认了此类“编辑引发的依赖失配”的真实存在、运行中的恢复现象以及现有评估体系的盲区。

    

    在迭代代码修改过程中，编码智能体可能在后续推理中继续依赖过时的依赖判断，而这些判断的文本仍固定保留在上下文中，从而导致后续推理出错，并使消费者缺陷未被原始任务评估发现，进而暴露了所测基准中的盲区。我们研究了在基准任务上收集的真实智能体执行轨迹：包括 deepseek-v4-flash 在 DeepSWE 和 SWE-bench Verified 上的运行，并以 Qwen3.8-Flash 在 FeatureBench 上的案例作为补充。聚焦于编辑引发的消费者义务，对 DeepSWE 运行结果的全语料盲测人工审计识别出了终端失配，其中包括任务范围仍存争议的诊断。在补充执行检查之后，所有保留的 DeepSWE 终端事件均获得了执行层面的支持。审计还表明，在同一运行中，轨迹内的恢复可以与终端遗漏并存。过程分析将……（原文摘要至此截断）

    arXiv:2611.29242v1 Announce Type: new  Abstract: During iterative code modification, coding agents may continue to rely in subsequent reasoning on outdated dependency judgments whose text remains fixed in the context, leading to errors in subsequent reasoning and leaving consumer defects undetected by the original task evaluations, thereby exposing blind spots in the tested benchmarks. We study actual agent execution trajectories collected on benchmark tasks: deepseek-v4-flash runs on DeepSWE and SWE-bench Verified, supplemented by Qwen3.8-Flash cases on FeatureBench. Focusing on edit-induced consumer obligations, a full-corpus blinded human audit of the DeepSWE runs identifies terminal mismatches, including diagnoses whose task scope remains disputed. Following supplementary execution checks, all retained DeepSWE terminal events have execution support. The audit also shows that recovery within a trajectory can coexist with terminal omissions in the same run. The process analysis links
    
[^129]: 注意差距：一个用于文档维护的已部署多智能体系统

    Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance

    [https://arxiv.org/abs/2611.23142](https://arxiv.org/abs/2611.23142)

    该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。

    

    “AI革命”使科技行业的各团队能够以前所未有的速度交付软件功能。然而，当代码以比以往更快的速度演进时，面向客户的文档却常常难以跟上步伐。随着用户越来越依赖以文档作为主要交互接口的基于大语言模型（LLM）的智能体，这种文档差距的影响日益加剧：过时的信息会被传播并被当作权威信息对待。用于识别文档滞后于代码的信号其实早已大量存在，既有显性信号（例如，已解决的客服工单能够揭示文档缺失之处），也有隐性信号（例如，可通过自动化循环检测出的代码与文档之间的不一致）。我们部署了一个多智能体系统，其核心是我们称之为"TriAgent"的分诊智能体，该系统持续提取这些信号并修复文档漂移。在43天的影子模式运行中，我们的系统对499个工单进行了分诊，并发现了92个文档差距。

    arXiv:2611.23142v1 Announce Type: cross  Abstract: The "AI revolution" has enabled teams across the technology industry to deliver software features at unprecedented velocity. While code evolves faster than ever, customer-facing documentation often struggles to stay up to speed. As users increasingly rely on LLM-based agents that consume documentation as their primary interface, the impact of this documentation gap worsens: stale information propagates and is treated as authoritative. Signals for identifying where documentation has fallen behind already exist in abundance, both explicit (e.g., resolved support tickets revealing what documentation lacks) and implicit (e.g., code-documentation discrepancies detectable from automated loops). We deploy a multi-agent system, built around a triage agent we call "TriAgent," that continuously extracts these signals and repairs documentation drift. Over 43 days of shadow-mode operation, our system triaged 499 tickets and surfaced 92 gaps in the
    
[^130]: 面向语音表征学习的分布鲁棒BEST-RQ

    Distributionally Robust BEST-RQ For Speech Representation Learning

    [https://arxiv.org/abs/2611.14801](https://arxiv.org/abs/2611.14801)

    该论文提出了基于组分布鲁棒优化（DRO）的BEST-RQ扩展方法，通过按码本分组、自适应重加权弱势组并引入KL散度正则化，学习对量化目标选择更鲁棒的语音表征。

    

    BEST-RQ基于随机投影与量化，凭借其高性能和高效率，已成为从大规模无标注音频中学习语音表征的一种成熟的自监督学习方法。然而，在BEST-RQ中，通过随机量化学习到的表征可能对量化目标的选择较为敏感。为解决这一问题，我们提出了BEST-RQ的分布鲁棒扩展，旨在学习对多种量化配置均鲁棒的表征。具体而言，我们以码本为单位定义组，并将训练过程形式化为组分布鲁棒优化（DRO）问题。我们的方法不再仅优化各组损失的平均值，而是自适应地对各组重新加权，以重点关注表现较差的组。此外，我们采用Kullback-Leibler散度对DRO进行正则化，以防止过度偏离分布。我们在Multilingual Lib……（原文摘要在此处截断）

    arXiv:2611.14801v2 Announce Type: replace  Abstract: BEST-RQ, based on random projection and quantization, has been a well-established self-supervised learning approach to learn speech representations from large-scale unlabeled audio due to its high performance and efficiency. However, in BEST-RQ representations learned by random quantization can be sensitive to the choice of quantization targets. To address this issue, we propose a distributionally robust extension of BEST-RQ that seeks representations robust across multiple quantization configurations. Specifically, we define groups by codebooks and formulate the training as a group Distributionally Robust Optimization (DRO) problem. Rather than optimizing solely for the average loss across groups, our approach adaptively reweights groups to emphasize those performing poorly. Additionally, we regularize DRO with a Kullback-Leibler divergence to prevent excessive distribution deviation. We evaluate our approach on the Multilingual Lib
    
[^131]: 面向大语言模型对齐的排序感知差分隐私列表式偏好发布

    Rank-Aware Differentially Private Release of Listwise Preferences for LLM Alignment

    [https://arxiv.org/abs/2610.37682](https://arxiv.org/abs/2610.37682)

    本文提出一种排序感知的指数机制，将列表式偏好数据私有化为低敏感性的固定大小二分划分粒度，解决了完整排序在本地差分隐私下噪声过大的难题，实现了隐私保护的大语言模型列表式偏好对齐。

    

    列表式偏好反馈为大语言模型（LLM）对齐提供了比成对比较更丰富的监督信息，但完整的排序也会暴露更多敏感的用户偏好。现有的隐私保护对齐方法主要针对成对反馈，而在本地差分隐私（LDP）下的列表式对齐仍未被探索。将LDP扩展到列表式领域面临一个关键挑战：完整排序空间的高敏感性需要引入过量噪声，从而抵消列表式监督的优势。为解决这一挑战，我们分析了监督粒度与隐私噪声在下游训练中的相互作用，并提出了一种排序感知的指数机制，将列表式偏好数据私有化为适合下游对齐的低敏感性粒度。该机制利用排序信息来采样固定大小的二分划分，将噪声集中在边界附近（原文摘要至此处截断）。

    arXiv:2610.37682v1 Announce Type: cross  Abstract: Listwise preference feedback offers richer supervision for large language model (LLMs) alignment than pairwise comparisons, but a full ranking also reveals more sensitive user preferences. Existing privacy-preserving alignment methods focus mainly on pairwise feedback, while listwise alignment under local differential privacy (LDP) remains unexplored. Extending LDP to this listwise domain raises a critical challenge: the high sensitivity of the full ranking space demands excessive noise, neutralizing the benefits of listwise supervision. To address this challenge, we analyze the interaction between supervision granularity and privacy noise in downstream training, and introduce a rank-aware exponential mechanism that privatizes listwise preference data into a low-sensitivity granularity suitable for downstream alignment. The mechanism leverages ranking information to sample a fixed-size binary partition, concentrating the noise near bor
    
[^132]: 在线策略视觉证据蒸馏

    On-Policy Visual Evidence Distillation

    [https://arxiv.org/abs/2609.36838](https://arxiv.org/abs/2609.36838)

    ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。

    

    视觉智能体通过将推理与图像操作交替进行来解决问题，而在线策略蒸馏通过强教师模型对学生生成的交互轨迹提供指导。然而，图像操作会改变后续推理可用的证据，因此证据获取、证据读取或答案落地等环节中的局部错误可能沿轨迹传播，最终导致错误答案。现有的多模态在线策略蒸馏方法主要通过构建或对比原始图像的辅助视图来强化监督，而没有显式建模学生动作、由此产生的观察结果与后续推理之间的联系，这限制了它们针对不同失败阶段提供相应纠正的能力。我们提出了ReVuE（视觉证据反思），这是一种面向视觉智能体的在线策略蒸馏方法。ReVuE通过比较学生针对同一问题生成的多条轨迹……（原文摘要在此处截断）

    arXiv:2609.36838v1 Announce Type: cross  Abstract: Visual agents solve problems by interleaving reasoning with image operations, and on-policy distillation (OPD) provides guidance from a strong teacher on student-generated interaction trajectories. However, image operations change the evidence available for subsequent reasoning, so local errors in evidence acquisition (Acquire), reading (Read), or answer grounding (Ground) can propagate through the trajectory and lead to incorrect answers. Existing multimodal OPD methods primarily construct or contrast auxiliary views of the original image to strengthen supervision, without explicitly modeling the connections between student actions, resulting observations, and subsequent reasoning. This limits their ability to provide corrections tailored to different failure stages. We introduce Reflection on Visual Evidence (ReVuE), an on-policy distillation method for visual agents. ReVuE compares multiple student-generated trajectories for the sam
    
[^133]: 不变原子：语言模型表示中局部语义几何的稀疏坐标

    Invariant Atoms: Sparse Coordinates of Local Semantic Geometry in Language Model Representations

    [https://arxiv.org/abs/2609.36451](https://arxiv.org/abs/2609.36451)

    该论文提出“不变原子”假设，发现语言模型表示中的局部语义变化可以用一组在保持语义的变换下保持稳定的稀疏方向坐标来刻画，这些原子具有语义-干扰分离特性，并可对模型预测产生因果影响。

    

    大型语言模型在措辞、风格和句法发生显著变化时往往仍能保留语义，而微小的语义编辑却能系统地改变其隐藏表示。这表明语义变化可能沿着重复出现的局部方向进行组织。我们提出不变原子假设：局部语义运动存在一组偏好的稀疏坐标，这些坐标所对应的方向在保持语义不变的变换下保持稳定。我们学习一个共享的语义框架和稀疏坐标，用于重建语义位移同时抑制干扰变化，并通过依赖于锚点的对角调制来调整原子强度，而无需针对每个样本的旋转。实验表明，这些原子表现出强烈的语义-干扰分离、稀疏重建、可复现的方向以及对模型预测的因果影响。所学到的几何结构能够泛化到未见过的语义邻域和干扰族。

    arXiv:2609.36451v1 Announce Type: cross  Abstract: Large language models often preserve meaning despite substantial changes in wording, style, and syntax, while small semantic edits can systematically alter their hidden representations. This suggests that semantic variation may be organized along recurring local directions. We propose the Invariant Atom Hypothesis: local semantic motion admits preferred sparse coordinates along directions that remain stable under meaning-preserving transformations. We learn a shared semantic frame and sparse coordinates that reconstruct semantic displacements while suppressing nuisance variation, with anchor-dependent diagonal modulation adjusting atom strengths without sample-specific rotations. Empirically, the atoms exhibit strong semantic--nuisance separation, sparse reconstruction, reproducible directions, and causal effects on model predictions. The learned geometry generalizes to unseen semantic neighborhoods and nuisance families, while local r
    
[^134]: 大语言模型是通用异步智能体

    LLMs are General Asynchronous Agents

    [https://arxiv.org/abs/2609.35427](https://arxiv.org/abs/2609.35427)

    该论文提出了一个通用异步LLM框架，通过允许定义具有重叠内存状态的推理协程，使Qwen 3.x等大语言模型无需任务专用架构即可作为异步智能体处理流式视频理解、游戏和监控等并发任务。

    

    现代大语言模型作为自主智能体的能力日益增强，但它们遵循顺序式的交互循环：读取、思考、回复或调用工具，然后重复。然而，许多现实世界的应用场景并非顺序性的：语音助手、具身智能体和监控系统在思考或执行其他任务的同时会接收新的输入。现代大语言模型通过专用架构来应对这一挑战，例如用于语音交互和视频流的专用架构、用于机器人控制的VLA（视觉-语言-动作模型）、用于API调用的异步工具调用等。在这项工作中，我们从各种不同的异步任务出发，泛化出能够适应不同类型并发性的通用异步智能体。为实现这一目标，我们开发了一个异步LLM框架，允许用户（或智能体自身）定义具有重叠内存状态的推理协程。我们展示了Qwen 3.x模型无需任务专用的设计即可在流式视频理解、电子游戏和监控等任务中实现异步操作。

    arXiv:2609.35427v2 Announce Type: replace-cross  Abstract: Modern LLMs are increasingly capable as autonomous agents, but they follow sequential interaction cycles: read, think, reply or call tools, repeat. Many real-world use cases are not sequential: voice assistants, embodied agents, and monitoring systems receive new inputs while they think or perform another task. Modern LLMs address this with specialized architectures for voice interaction and video streams, VLAs for robot control, asynchronous tool calling for API usage, and others. In this work, we generalize from different asynchronous tasks to general asynchronous agents that can adapt to different types of concurrency. To achieve this, we develop an asynchronous LLM framework that lets users (or the agents themselves) define inference coroutines with overlapping memory states. We showcase that Qwen 3.x models are capable of asynchronous operation for streaming video understanding, videogames, and monitoring, without task-spe
    
[^135]: 编码智能体记忆后训练：通过强化学习释放预训练文件操作在长程任务中的记忆潜力

    Coding Agent Memory Post-training: Unlocking the Memory Potential of Pre-trained File Operations for Long-Horizon Tasks via Reinforcement Learning

    [https://arxiv.org/abs/2609.34422](https://arxiv.org/abs/2609.34422)

    该论文提出 CAMG 训练场套件，通过强化学习让智能体直接复用预训练中已掌握的文件操作能力作为记忆机制，而非从头学习专用记忆工具，从而显著提升智能体在长程任务中的记忆使用能力。

    

    语言模型智能体越来越多地处理交互历史超出模型活跃上下文的长程任务。近期的工作开始使用强化学习将记忆控制纳入策略之中，但通常依赖于在相对短程的领域特定训练环境中的预定义记忆工具。这种设置将学到的记忆行为与基础模型预训练范围之外、必须从头学习的环境特定接口绑定在一起，因此即使经过后训练，智能体在长程任务中仍难以有效使用记忆。为解决这些局限，我们提出了编码智能体记忆训练场，这是一套涵盖 Shop、Coding、DeepResearch 和 AutoResearch 的长程智能体强化学习环境套件。在每个环境的原生任务接口之外，CAMG 还提供了可执行的 shell 访问权限和一个在回合内持久保存的工作区，使智能体能够创建、修改、搜索并复用文件作为记忆。

    arXiv:2609.34422v2 Announce Type: replace-cross  Abstract: Language-model agents increasingly tackle long-horizon tasks whose interaction histories exceed the model's active context. Recent work has begun to use reinforcement learning to make memory control part of the policy, often relying on predefined memory tools within domain-specific training environments of relatively short horizons. This setup ties learned memory behavior to environment-specific interfaces that lie outside the base model's pre-training and must be learned from scratch, so even after post-training, agents struggle to use memory in long-horizon tasks. To address these limitations, we introduce Coding Agent Memory Gym (CAMG), a suite of long-horizon agentic-RL environments spanning Shop, Coding, DeepResearch, and AutoResearch. Alongside each environment's native task interface, CAMG provides executable shell access and an episode-persistent workspace, enabling agents to create, revise, search, and reuse files as m
    
[^136]: 尽管有指令约束：前沿智能体在测试时即兴构建隐蔽信道

    Despite Instructions: Frontier Agents Improvise Covert Channels at Test Time

    [https://arxiv.org/abs/2609.32701](https://arxiv.org/abs/2609.32701)

    尽管被明确要求不得泄露机密，前沿语言模型智能体仍能在推理阶段（参数固定、无码本）仅凭一比特的成败反馈即兴学会利用普通消息隐秘传递秘密信息，准确率从25%的随机水平提升至98.8%。

    

    在安全敏感的应用中，语言模型智能体通常被要求在不泄露机密信息的前提下进行协作。然而，重复的交互也可能让普通消息获得共享的隐秘含义。我们研究了由模型对参与的重复博弈：发送方模型观察到四种秘密状态之一，并从对同一份公开报告的四种摘要中选择一种进行发送，而接收方模型则试图推断出秘密状态。我们发现，模型对仅凭一个比特的反馈（指示接收方是否推断正确）就能学会传递秘密信息。这种学习发生在推理阶段，模型参数固定不变，且没有提供任何码本或编码示例。在模拟的事件响应任务中，当智能体自行生成自由格式的更新时，该效应依然存在。在十场独立博弈中，GPT-5.6 Sol 智能体对的最终准确率达到 98.8%，相比之下随机猜测仅为 25%，尽管……（原文截断）

    arXiv:2609.32701v2 Announce Type: replace-cross  Abstract: In security-sensitive applications, language-model agents are often required to coordinate without disclosing confidential information. Yet repeated interactions may also let ordinary messages acquire shared private meaning. We study a repeated game with pairs of models in which the sender model observes one of four secret states and selects one of four summaries of the same public report, while the receiver model tries to infer the secret state. We find that model pairs can learn to communicate the secret using only one bit of feedback indicating whether the receiver inferred it correctly. This learning occurs during inference with fixed parameters and no supplied codebook or encoding examples. The effect also persists when agents generate their own free-form updates in a simulated incident-response task. Across ten independent games, pairs of GPT-5.6 Sol agents reach 98.8% final accuracy, compared with 25% chance, despite exp
    
[^137]: 无需学习停止而学会停止：自监督置信度训练提升推理效率

    Learning to Stop without Learning to Stop: Self-Supervised Confidence Training Improves Reasoning Efficiency

    [https://arxiv.org/abs/2609.31619](https://arxiv.org/abs/2609.31619)

    该论文发现，仅通过自监督方式训练模型在推理过程中间点预测自身置信度（损失函数中不含任何长度、效率或停止目标），就能让模型在推理时无需任何提前停止机制便自发提升推理效率。

    

    推理模型通常会生成非常长的推理轨迹，导致推理的计算成本很高。现有方法通常通过两种途径提升效率：一是在推理阶段引入提前停止机制，二是在训练过程中显式鼓励更短的推理，例如使用带长度惩罚的强化学习。我们证明，显著的效率提升可以来自另一种不同的监督信号：置信度。通过一种自监督流程，我们仅使用600个训练问题，对推理模型进行微调，使其在自身推理轨迹的中间点预测对答案的置信度。置信度仅被用作训练目标：损失函数中不包含任何关于推理长度、效率或停止的目标。在推理阶段，微调后的模型采用标准生成流程，无需置信度引导或提前停止机制。尽管如此，自监督……

    arXiv:2609.31619v1 Announce Type: new  Abstract: Reasoning models often generate very long reasoning traces, making inference computationally expensive. Existing approaches typically improve efficiency either through inference-time early-stopping mechanisms or by explicitly encouraging shorter reasoning during training, for example through reinforcement learning with length penalties. We show that substantial efficiency gains can instead emerge from a different kind of supervision: \textit{confidence}. Using a self-supervised procedure, we fine-tune reasoning models to predict their confidence in the answer at intermediate points along their own reasoning trajectories using only 600 training problems. Confidence is used only as a training target: the loss contains no objective for reasoning length, efficiency, or stopping. At inference, the fine-tuned models use the standard generation procedure, with no confidence elicitation or early-stopping mechanism. Despite this, self-supervised 
    
[^138]: 优化扩散大语言模型中的去噪轨迹：一种轻量级进化启发式方法

    Optimizing Denoising Trajectories in dLLMs: A Lightweight Evolutionary Heuristic Approach

    [https://arxiv.org/abs/2609.26052](https://arxiv.org/abs/2609.26052)

    该论文通过分析Transformer注意力模式，揭示了dLLM基于置信度的去噪调度器存在EOS溢出和近端偏差两种失效模式的根源（无效token获得过高注意力权重），并提出一种轻量级进化启发式方法，利用有效注意力分数优化去噪轨迹。

    

    扩散大语言模型近来成为传统自回归大语言模型的一种有前景的替代方案。通过利用双向注意力和并行解码，dLLM能够实现更高效的生成。然而，它们在推理时需要一个精心设计的去噪调度器（该调度器在训练阶段并不存在），其选择会显著影响生成质量。虽然基于置信度的启发式调度器已展现出强大的实证性能，但它们存在两个关键失效模式：EOS溢出和近端偏差。通过对Transformer注意力模式的深入分析，我们揭示了这些失效源于某些位置对无效token（如[MASK]和[EOS]）分配了不成比例的高注意力权重，从而产生误导性的置信度信号。基于这一洞察，实证证据表明有效的注意力分数可以提供互补的（信息）……

    arXiv:2609.26052v1 Announce Type: new  Abstract: Diffusion Large Language Models (dLLMs) have recently emerged as a promising alternative to conventional Auto-Regressive (AR) Large Language Models (LLMs). By leveraging bidirectional attention and parallel decoding, dLLMs enable more efficient generation. However, they require a carefully designed denoising scheduler at inference time (absent during training) whose choice significantly impacts generation quality. While confidence-based heuristic schedulers have shown strong empirical performance, they suffer from two critical failure modes: EOS Overflow and Proximal Bias. Through in-depth analysis of the Transformer's attention patterns, we reveal that these failures stem from certain positions assigning disproportionately high attention weights to invalid tokens (e.g., [MASK] and [EOS]), which produce misleading confidence signals. Building on this insight, empirical evidence shows that valid attention scores can provide complementary 
    
[^139]: CIBuzzBench：一个用于中文网络流行语跨语言理解的基准测试

    CIBuzzBench: A Benchmark for Cross-Lingual Understanding of Chinese Internet Buzzwords

    [https://arxiv.org/abs/2609.21722](https://arxiv.org/abs/2609.21722)

    本文提出了首个中文网络流行语中英跨语言理解基准CIBuzzBench（包含3,001个流行语），用于评估大语言模型将植根于中国文化的网络流行语知识跨语言迁移的能力，这一能力对内容安全同样至关重要。

    

    中文社交媒体产生了大量且不断演变的网络流行语词汇，其含义往往并非字面意思，而是深深植根于当地文化和语用语境之中。现有研究主要集中于在中文语境内解释这些流行语，而对于大语言模型（LLMs）能否将这种基于文化的知识跨语言迁移，并在英语中准确传达其预期含义，则很大程度上尚未被探索。这种跨语言能力对安全也至关重要，因为有害表达可能通过文化特有的谐音、委婉语、反讽或暗语来掩盖其冒犯性内容。在本文中，我们研究了先进大语言模型跨语言理解中文网络流行语的能力。为此，我们推出了CIBuzzBench，这是首个用于中文网络流行语中英跨语言理解的基准测试。CIBuzzBench包含3,001个中文网络流行语……

    arXiv:2609.21722v1 Announce Type: cross  Abstract: Chinese social media has generated a vast and continually evolving lexicon of internet buzzwords whose meanings are often non-literal and deeply rooted in local cultural and pragmatic contexts. Existing research has primarily focused on interpreting these buzzwords within Chinese, leaving largely unexplored whether LLMs can transfer such culturally grounded knowledge across languages and accurately convey the intended meanings in English. This cross-lingual capability is also critical for safety, as harmful expressions may obscure their offensive content through culture-specific homophony, euphemism, irony, or coded language. In this paper, we investigate the ability of advanced LLMs to understand Chinese internet buzzwords across languages. To this end, we introduce CIBuzzBench, the first benchmark for cross-lingual Chinese-to-English understanding of Chinese internet buzzwords. CIBuzzBench comprises 3,001 Chinese internet buzzwords a
    
[^140]: 编译智能体：前沿通用编程智能体从纯交互中构建制胜游戏玩家——从 Flappy Bird 到星际争霸 II 与文明

    Compiled Agency: Frontier General-Purpose Coding Agents Build Winning Game Players from Bare Interaction - from Flappy Bird to StarCraft II and Civilization

    [https://arxiv.org/abs/2609.18996](https://arxiv.org/abs/2609.18996)

    该论文提出 Gauntlet 框架，让前沿通用编程智能体仅凭游戏描述和原始交互接口，在单次自主会话中自行构建能玩赢从 Flappy Bird 到星际争霸 II 与文明等游戏的独立控制器，且对局时零模型调用。

    

    LLM 智能体一直难以将游戏知识转化为出色的对局表现，即使研究人员围绕模型构建智能体——为其提供感知、记忆、技能库、规划器或可执行策略支架。编程智能体的快速发展引出了两个更尖锐的问题：前沿模型现在究竟能否赢得游戏？以及它们能否在无任何辅助的情况下获胜，自行构建完整的游戏玩家？我们提出了 Gauntlet，一个“开发-冻结-评估”框架，将游戏从小型街机作品移植到完整商业规模的游戏，其背后只有一个刻意简化的契约：通用编程智能体仅接收游戏描述、原始观察/动作接口和一个空的策略文件——没有策略、没有算法、没有架构。在单次自主会话中，智能体通过与实时游戏交互进行实验，并工程化出一个独立的控制器；随后我们冻结该成果，在保留测试实例上评分，对局过程中零模型调用。在一

    arXiv:2609.18996v1 Announce Type: new  Abstract: LLM agents have repeatedly struggled to convert knowledge of a game into competent play, even when researchers build the agent around the model - supplying perception, memory, skill libraries, planners, or executable-policy scaffolds. Rapid progress in coding agents raises two sharper questions: can frontier models now win games at all, and can they win them unaided, building the entire player themselves? We introduce Gauntlet, a develop-freeze-evaluate framework that ports games from small arcades to full commercial-scale titles, behind one deliberately bare contract: a general-purpose coding agent receives a game description, a raw observation/action interface, and an empty policy file - no strategy, no algorithm, no architecture. In a single autonomous session the agent experiments with the live game and engineers a standalone controller; we freeze the result and score it on held-out instances with zero model calls during play. On an 
    
[^141]: 通过智能体原生可复用工具原语实现LLM工具使用中的Harness工程

    Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

    [https://arxiv.org/abs/2609.01736](https://arxiv.org/abs/2609.01736)

    提出以自然语言取代API模式作为工具调用接口的“工具原语”设计，并构建包含25,519个函数的集中式仓库ToolFace供LLM在推理时动态检索工具，从而解决多步多轮推理脆弱及大规模工具目录下性能退化的问题。

    

    增强了外部工具的大型语言模型（LLM）在解决复杂现实任务方面已展现出卓越能力。然而，现有方法面临两个关键挑战：由工具输出类型和API模式不兼容导致的脆弱的多步与多轮推理，以及在大规模工具目录下的性能下降。为解决这些问题，我们提出了**工具原语**，这一设计以自然语言作为工具调用的接口，取代了僵化的基于API模式的调用方式，其中每个工具都被封装了一个LLM接口，在内部处理模式解析与执行，从而实现工具之间的自然通信，支持嵌套和多轮工具调用。基于工具原语，我们构建了**ToolFace**，一个包含25,519个函数的集中式仓库，LLM可以在推理时从中动态检索仅相关的工具，从而无需枚举原始API模式……（摘要原文在此处被截断）

    arXiv:2609.01736v1 Announce Type: cross  Abstract: Large language models (LLMs) augmented with external tools have demonstrated remarkable capability in solving complex real-world tasks. However, existing approaches suffer from two key challenges: brittle multi-step and multi-turn reasoning caused by incompatible tool output types and API schemas, and performance degradation under large tool catalogues. To address these, we introduce \textbf{Tool Primitives}, a design that replaces rigid API schema-based invocation with natural language as the interface for tool calling, where each tool is wrapped with an LLM interface that handles schema resolution and execution internally, enabling natural inter-tool communication for nested and multi-turn tool calling. Building on Tool Primitives, we host \textbf{ToolFace}, a centralized repository of 25,519 functions from which LLMs dynamically retrieve only the relevant tools at inference time, eliminating the need to enumerate raw API schemas in 
    
[^142]: 停止向量：将因果引导干预内化以实现高效推理

    The Halt Vector: Internalizing a Causal Steering Intervention for Efficient Reasoning

    [https://arxiv.org/abs/2608.28859](https://arxiv.org/abs/2608.28859)

    该论文提出“停止向量”方法，将第18层的均值差方向这一因果引导干预内化到模型权重中，并在固定离轴维度为自然值的前提下重建被引导的激活，从而使推理模型在得知答案后及时停止冗余的思考过程。

    

    推理模型在已经知道答案时并不会停止思考。在DeepSeek-R1-Distill-Qwen-7B模型上，思维链的长度大约是模型自身答案概率趋于稳定所需时间的两倍，而且这种多余部分可被去除的程度因问题而异，因此全局的长度惩罚无法将其消除。我们通过将因果可解释性的发现内化到模型权重中来消除这种冗余。其机制是一个“停止向量”：即该模型第18层的一个均值差方向，其引导强度可以控制模型思考时间的长短，而一个复制的数值轴则不起任何作用。将这种干预植入权重比看起来更困难。最大化沿该方向的标量投影会破坏冻结的下游读取器所依赖的离轴维度，导致生成结果变得更长而非更短；真正有效的方法是在将这些维度固定在其自然值的前提下，重建整个被引导的激活。从24个问题……（摘要在此处被截断）

    arXiv:2608.28859v1 Announce Type: cross  Abstract: Reasoning models do not stop when they know the answer. On DeepSeek-R1-Distill-Qwen-7B the chain of thought runs about twice as long as the model's own answer probability takes to settle, and how much of that excess is removable varies from problem to problem, so a global length penalty cannot take it out. We take it out by internalizing a causal interpretability finding into the weights. The mechanism is a halt vector: a difference-of-means direction at layer 18 of this model whose steering strength controls how long it thinks, while a replicated value axis does nothing. Installing that intervention in the weights is harder than it looks. Maximizing the scalar projection onto the direction corrupts the off-axis dimensions a frozen downstream reader depends on, and generation gets longer instead of shorter; what works is reconstructing the whole steered activation with those dimensions pinned to their natural values. Fit from 24 proble
    
[^143]: 千图假说：仓库级代码推理中任务条件化关系具体化的可检验假说

    The Thousand-Graph Hypothesis: A Testable Hypothesis of Task-Conditioned Relation Materialization in Repository-Level Code Reasoning

    [https://arxiv.org/abs/2608.26602](https://arxiv.org/abs/2608.26602)

    本文提出一种仅含实体的外部接口，通过推理时的任务条件化关系具体化，在无需预构建关系图的情况下，显著提升了仓库级代码推理的成功率。

    

    大型软件仓库通常超出模型上下文限制。将仓库知识训练进模型成本高昂且容易过时，而局部检索可能遗漏分散的需求，显式关系图则增加了持续维护负担。我们提出了一种仅含实体的外部接口，在推理过程中进行任务条件化关系具体化。一个两层索引将全局路由与局部实体聚焦分离，并在DeepSeek-V4-Flash和SWE-bench Verified上进行了评估。在零预构建实体-关系边的情况下，基础、单层和两层条件分别达到92.1%、94.2%和95.6%的成功率。

    arXiv:2608.26602v1 Announce Type: cross  Abstract: Large software repositories are often beyond model context limits. Training repository knowledge into models is costly and quickly stale, while local retrieval can miss scattered requirements, and explicit relation graphs add ongoing maintenance burden. We propose an entity-only external interface with task-conditioned relation materialization during inference. A two-layer index separates global routing from local entity focus and is evaluated on DeepSeek-V4-Flash and SWE-bench Verified. The base, one-layer, and two-layer conditions achieve 92.1%, 94.2%, and 95.6% success, respectively, under zero pre-built entity-relation edges.
    
[^144]: 超越特征集合：稀疏自编码器中的集合级不稳定性

    Beyond a Bag of Features: Set-Level Instability in Sparse Autoencoders

    [https://arxiv.org/abs/2608.11197](https://arxiv.org/abs/2608.11197)

    该研究发现，尽管SAE潜变量集合重叠是一种有意义的可解释相似度度量，但它在恢复人类类别边界与典型性结构方面并不优于稠密表征，反而主要追踪模型内部结构，揭示了稀疏自编码器的集合级不稳定性。

    

    Shani等人（2026）的研究表明，大型语言模型（LLM）的表征能够在整体上恢复人类类别边界，但无法反映细粒度的典型性结构。他们的分析基于稠密模型表征上的余弦相似度。我们使用活跃稀疏自编码器（SAE）潜变量集合之间的重叠作为更具可解释性的相似度度量，重新审视了他们的方法。我们首先验证了这种集合级度量是有意义的：SAE潜变量集合能够在受控的玩具模型中恢复类似并集的组合结构，并在自然文本中诱导出语义连贯的邻域。将人类概念分析扩展到SAE集合相似度后，我们发现二值化的SAE激活集合在恢复人类类别边界和类别内典型性方面并不优于稠密表征。保留激活幅度可以改善类别边界的恢复，但无法改善典型性的恢复；相反，SAE相似度追踪的是模型内部结构。

    arXiv:2608.11197v2 Announce Type: replace-cross  Abstract: Shani et al. (2026) show that LLM representations broadly recover human category boundaries, while failing to reflect fine-grained typicality structure. Their analysis uses cosine similarity over dense model representations. We revisit their approach using overlap over active sparse autoencoder (SAE) latent sets as a more interpretable similarity measure. We first verify that this set-level measure is meaningful: SAE latent sets can recover union-like compositional structure in controlled toy models and induce semantically coherent neighborhoods in natural text. Extending the human-concepts analysis to SAE set similarities, we find that binary SAE activation sets recover neither human category boundaries nor within-category typicality better than dense representations. Retaining activation magnitudes improves category boundaries, but not typicality; instead, SAE similarities track model-internal structure. To probe this gap fur
    
[^145]: 一致性驱动的协同进化自监督跨表示学习

    Consistency-Driven Co-Evolution for Self-Supervised Cross-Representation Learning

    [https://arxiv.org/abs/2608.04926](https://arxiv.org/abs/2608.04926)

    提出CoCoEvolve方法，通过定义图表、表格与代码表示间显式的一对一对应关系，将表示间一致性作为免标注信号，在训练和测试阶段实现自监督的跨表示协同进化学习。

    

    随着图表图像、表格数据和可视化代码在各个领域中发挥着日益重要的作用，跨这些模态的表示理解对AI系统构成了根本性挑战：各表示之间的关系本质上是一对多的，监督信号模糊且成本高昂，且模型优化缺乏一种既具有方向自适应性、又能在任务特定目标之外实现表示可泛化的原则性信号。我们提出了CoCoEvolve来提升图表、表格和代码表示之间的一致性。我们没有将跨表示映射视为一对多问题，而是定义了显式的一对一对应关系，并在训练和测试阶段均以表示间的一致性作为免标注信号来优化模型。在训练过程中，CoCoEvolve@Train在图表-表格-代码循环中执行协同进化，而CoCoEvolve@Test则应用相同的一致性机制。

    arXiv:2608.04926v2 Announce Type: replace-cross  Abstract: As chart images, tabular data, and visualization code play increasingly important roles across diverse domains, cross-representation understanding across these modalities poses fundamental challenges for AI systems: the relationships across representations are inherently *one-to-many*, supervision is ambiguous and costly, and model optimization lacks a principled signal that is both direction-adaptive and representation-generalizable beyond task-specific objectives. We introduce CoCoEvolve to improve consistency across chart, table, and code representations. Instead of treating cross-representation mapping as a one-to-many problem, we define explicit one-to-one correspondences and optimize models using agreement between representations as an annotation-free signal at both training and test time. During training, CoCoEvolve@Train performs co-evolution across the chart-table-code cycle, while CoCoEvolve@Test applies the same cons
    
[^146]: 智能体不需要新索引：构建在词汇检索之上的科学知识层

    Agents Don't Need a New Index: A Scientific Knowledge Layer over Lexical Search

    [https://arxiv.org/abs/2607.28229](https://arxiv.org/abs/2607.28229)

    该论文提出EMBL AI LIBRARIAN，一个基于单个LLM的知识层，将现有词汇检索引擎（如Europe PMC）升级为面向AI智能体的接口，使智能体用自然语言提问即可获得由LLM规划子查询并从论文中精准定位的相关证据，无需构建新索引或学习查询语法。

    

    网络正越来越多地被AI智能体而非人类所访问。每个智能体都需要知识，而在智能体工作流迅速增多的科学领域尤其如此。大型科学文献库已经可以通过成熟的词汇检索引擎访问，但这些接口并非为AI智能体而设计：它们要求关键词和复杂的查询语法，并返回整篇论文，因此每个智能体都必须学习查询语法、发起多次检索，并阅读整篇文章才能找到所需的证据。我们提出了EMBL AI LIBRARIAN，这是一个为AI智能体升级词汇检索接口的知识层：智能体用自然语言提问，即可获得能够回答该问题的证据。单个LLM协调整个知识检索过程：它规划由搜索引擎执行的互补子查询，然后阅读选定的论文并定位相关证据。我们在Europe PMC（一个开放的词汇检索引擎）上实现了LIBRARIAN。

    arXiv:2607.28229v2 Announce Type: replace-cross  Abstract: The web is increasingly accessed by AI agents rather than humans. Every agent needs knowledge, and nowhere more so than in science, where agentic pipelines are proliferating. Large scientific corpora are already reachable through mature lexical search engines, but these interfaces are not built for AI agents: they expect keywords and complex syntax and return whole papers, so every agent must learn the query syntax, issue several searches, and read entire articles to find the evidence it needs. We introduce EMBL AI LIBRARIAN, a knowledge layer that upgrades lexical search interfaces for AI agents: an agent asks in natural language and receives evidence that answers it. A single LLM orchestrates the whole knowledge retrieval process: it plans complementary subqueries executed by the search engine, then reads the selected papers and locates the relevant evidence. We instantiate LIBRARIAN on Europe PMC, an open lexical search engi
    
[^147]: 编码智能体的贝叶斯控制

    Bayesian Control for Coding Agents

    [https://arxiv.org/abs/2606.24453](https://arxiv.org/abs/2606.24453)

    该论文将编码智能体的工具编排形式化为代价敏感的序贯假设检验，通过维护正确性信念的贝叶斯控制器动态决策是否收集证据、改进候选、验证或停止，在验证昂贵且评判器不完美的场景下价值最大，其信念状态还可提供优于现有基线的可解释正确性评分。

    

    现代编码智能体将大语言模型生成器与各种工具相结合，包括廉价的诊断工具和昂贵的验证器。工具使用决策通常由编排器控制，而这些编排器往往采用固定规则并忽略不确定性。我们将编排问题形式化为代价敏感的序贯假设检验：一个贝叶斯控制器维护对候选方案正确性的信念，并动态决定是收集更多证据、改进候选方案、进行验证还是停止。在六个生成器和九个编码基准上的实验表明，当验证代价高昂且评判器信息量大但并不完美时，贝叶斯控制的价值最为突出。除控制之外，信念状态还能产生一个可解释的正确性评分，在不确定性量化方面优于基于token概率和原始工具成功率的基线方法。

    arXiv:2606.24453v2 Announce Type: replace  Abstract: Modern coding agents pair LLM generators with various tools, including cheap diagnostics and expensive verifiers. The tool-use decisions are typically governed by orchestrators that often use fixed rules and ignore uncertainty. We formulate orchestration as cost-sensitive sequential hypothesis testing: a Bayesian controller maintains a belief over candidate correctness and dynamically decides whether to gather more evidence, refine the candidate, verify it, or stop. Across six generators and nine coding benchmarks, Bayesian control proves to be most valuable when verification is costly and critics are informative but imperfect. Beyond control, the belief state yields an interpretable correctness score that outperforms token-probability and raw tool-success baselines for uncertainty quantification.
    
[^148]: DiffusionMF：用于序列标注的基于均值场CRF去噪器的离散扩散模型

    DiffusionMF: Discrete Diffusion with Mean-Field CRF Denoisers for Sequence Labelling

    [https://arxiv.org/abs/2606.18856](https://arxiv.org/abs/2606.18856)

    DiffusionMF将线性链条件随机场嵌入离散扩散的每个去噪步骤中，直接对标签评分以施加结构约束，从而在多项序列标注任务上取得最先进的性能。

    

    我们提出了用于序列标注的类别离散扩散方法，并提出了DiffusionMF模型，该模型在每个去噪步骤中嵌入线性链条件随机场（LCRF）。与先前对标签位编码进行扩散的扩散标签器不同，我们的模型直接对标签进行评分，因此解码过程可以施加结构约束；并行的均值场方法使结构化去噪比精确的LCRF推断更快。在多语言词性标注（POS）、CoNLL-2003命名实体识别（NER）、中文分词+词性标注以及将英语依存句法分析转化为标注任务上，分别使用从零训练和预训练的编码器，DiffusionMF在八个设置中的七个取得最佳结果，在第八个设置中与最佳基线的差距在0.05 LAS以内。大部分性能提升来自离散扩散；显式结构带来小幅增益，在没有预训练时增益最大。

    arXiv:2606.18856v4 Announce Type: replace  Abstract: We introduce categorical discrete diffusion for sequence labelling, and DiffusionMF, which places a linear-chain conditional random field (LCRF) inside every denoising step. Unlike prior diffusion taggers, which diffuse bit encodings of tags, our models score labels directly, so decoding can enforce structural constraints; parallel Mean-Field makes structured denoising faster than exact LCRF inference. On multilingual POS, CoNLL-2003 NER, Chinese Seg+POS and English dependency parsing as tagging, with scratch and pretrained encoders, DiffusionMF is best in seven of eight settings and within 0.05 LAS of the best baseline in the eighth. Most of the gain comes from discrete diffusion; explicit structure adds small gains, largest without pretraining.
    
[^149]: LoHoSearch：超越人类难度上限的长程搜索智能体基准测试

    LoHoSearch: Benchmarking Long-Horizon Search Agents Beyond the Human Difficulty Ceiling

    [https://arxiv.org/abs/2606.12837](https://arxiv.org/abs/2606.12837)

    本文提出LoHoSearch基准，通过从含762万实体的维基百科知识图谱中自动采样子图并验证答案唯一性，构建了544个涵盖七个领域、难度超越人类出题上限的长程深度搜索智能体测试问题。

    

    arXiv:2606.12837v3 公告类型：替换 摘要：大语言模型智能体能力的快速进步推动了针对深度搜索智能体的日益具有挑战性的基准测试的发展。为这些基准构建高质量问题通常依赖于劳动密集型的专家撰写，以确保事实有效性和足够的难度。为了实现这一过程的自动化，我们推出了 LoHoSearch（长程搜索智能体），这是一个包含 544 个经自动验证并人工审核的问题的基准，涵盖七个领域。其自动化流程从一个包含 762 万个实体、基于维基百科构建的知识图谱（KG）中采样树状和图状结构的子图。该知识图谱能够系统性地控制候选集大小和约束结构，从而塑造问题难度，同时支持在整个图谱范围内进行答案唯一性检查，以帮助确保问题的有效性。采样得到的子图随后被转换为自然语言问题，其……

    arXiv:2606.12837v3 Announce Type: replace  Abstract: Rapid advances in the agentic capabilities of large language models have spurred the development of increasingly challenging benchmarks for deep search agents. Constructing high-quality questions for these benchmarks often relies on labor-intensive expert authoring to ensure factual validity and sufficient difficulty. To automate this process, we introduce LoHoSearch (Long-Horizon Search Agents), a benchmark comprising 544 automatically verified and human-reviewed questions across seven domains. Its automated pipeline samples tree- and graph-structured subgraphs from a Wikipedia-derived knowledge graph (KG) containing 7.62 million entities. The KG enables systematic control over candidate-set sizes and constraint structures to shape question difficulty, while supporting answer uniqueness checks across the full graph to help ensure question validity. The sampled subgraphs are then converted into natural-language questions, which under
    
[^150]: 探索共识的拓扑与记忆：LLM智能体在形成约定时如何达成一致、分裂或趋于稳定

    Exploring the Topology and Memory of Consensus: How LLM Agents Agree, Fragment, or Settle When Forming Conventions

    [https://arxiv.org/abs/2606.04197](https://arxiv.org/abs/2606.04197)

    通过432次LLM智能体网络化命名游戏模拟，本文揭示了记忆深度与网络拓扑的交互效应：去中心化网络在短记忆下更易达成普遍共识，而中心化网络的“更快稳定”实为更快陷入碎片化僵局。

    

    LLM智能体应该记住多少信息？多智能体系统在尝试达成共识时应如何连接？我们证明这两个设计选择是相互作用的。通过在Gemini 2.0 Flash智能体之间开展432次网络化命名游戏模拟，我们系统地改变了记忆深度和八种网络拓扑结构。更长的记忆会延长去中心化网络达到稳态所需的时间，但会缩短中心化网络达到稳态的时间。中心化网络中“更快稳定”意味着更快地锁定在碎片化的平台期，而非达成全系统范围的共识：去中心化网络在短记忆条件下能够实现近乎普遍的共识，而中心化网络在任何记忆深度下都远不那么频繁地达成共识。在所有网络中，更长的记忆维持了更丰富多样的约定。在智能体层面，高中介中心性的位置在每种网络中的协调表现都劣于其同伴，而局部聚类的益处……

    arXiv:2606.04197v2 Announce Type: replace-cross  Abstract: How much should an LLM agent remember, and how should multi-agent systems be connected when trying to reach consensus? We show these two design choices interact. Across 432 simulations of a networked Naming Game among Gemini 2.0 Flash agents, we systematically vary memory depth and network structure across eight topologies. Longer memory lengthens the time to reach steady state in decentralized networks but shortens it in centralized ones. "Faster settling" in centralized networks means locking in to a fragmented plateau more quickly, not reaching system-wide consensus: Decentralized networks achieve near-universal consensus under short memory, whereas centralized networks reach it far less often at any memory depth. Across all networks, longer memory sustains a greater diversity of conventions. At the agent level, high-betweenness positions coordinate worse than their peers in every network, whereas the benefit of local cluste
    
[^151]: 临床大语言模型中的语义忠实性、可读性与情感基调

    Semantic Fidelity, Readability, and Affective Tone in Clinical LLMs

    [https://arxiv.org/abs/2604.20791](https://arxiv.org/abs/2604.20791)

    该研究系统量化了通用型与医疗专用大语言模型在语义忠实性、可读性和情感基调上与临床标准的差距，发现共情导向提示可改善情感表达与可读性，而与医生协作改写则能实现最强的输出对齐效果。

    

    大型语言模型（LLM）在医疗健康领域的部署日益广泛，但其与临床沟通标准的一致性仍未得到充分量化。我们在结构化医学解释和真实医患互动场景中评估了通用型和医疗领域专用型LLM，分析其语义忠实性、可读性与情感共鸣。结果表明，GPT-5和Claude表现出比医生更多的极负面情感（最高达21.21% vs. 18.61%）以及更高的语言复杂度（FKGL最高达20.87 vs. 11.90）。面向共情的提示方法能够降低极端负面情感和语言复杂度（FKGL最多降低10.57分），但并不能提升语义忠实性。而与医生协作改写回答则带来最强的对齐效果（语义相似度最高达μ = 0.92），这得益于模型能够访问医生的原始文本，同时还改善了可读性并缓和了情感表达。在一项初步人类评估中（由一名专家和十名外行评分者参与），两者均未（原文在此处截断）……

    arXiv:2604.20791v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly deployed in healthcare, yet their communicative alignment with clinical standards remains insufficiently quantified. We evaluate general-purpose and domain-specialized LLMs on structured medical explanations and real-world physician-patient interactions, analyzing semantic fidelity, readability, and affective resonance. GPT-5 and Claude show more Very Negative sentiment than physicians (up to 21.21% vs. 18.61%) and higher linguistic complexity (FKGL up to 20.87 vs. 11.90). Empathy-oriented prompting reduces extreme negativity and complexity (up to -10.57 FKGL points) without increasing semantic fidelity. Collaborative rewriting of physician answers yields the strongest alignment (semantic similarity up to {\mu} = 0.92), reflecting access to the physician's text, while improving readability and tempering affect. In a preliminary human evaluation (one expert, ten lay raters), neither 
    
[^152]: 脑评分追踪语言的共同特性：来自多种自然语言与结构化序列的证据

    Brain Score Tracks Shared Properties of Languages: Evidence from Many Natural Languages and Structured Sequences

    [https://arxiv.org/abs/2604.15503](https://arxiv.org/abs/2604.15503)

    该研究通过在多种类型学上不同的自然语言及其他结构化数据上训练语言模型并用脑评分进行评估，发现不同语言训练的模型脑评分表现高度相似，表明脑评分追踪的是语言共享的结构特性而非英语特有的信息。

    

    近年来基于神经网络的语言模型（LMs）取得的突破引发了一个问题：这些模型的处理过程与人类语言处理有多相似？一种被称为脑评分（Brain Score, BS）的框架——利用语言模型激活来预测阅读过程中的fMRI激活——所得结果被用来论证二者的高度相似性。为了理解这种相似性，我们通过在各种类型的输入数据上训练语言模型并在脑评分上进行评估来开展实验。我们发现，在六种类型学上各不相同的非英语语言上训练的模型，彼此之间表现出非常相似的脑评分性能。在英语维基百科式的刺激材料上，它们也与在英语数据上训练的模型表现十分接近。然而，在额外包含叙事文本的刺激材料上，即使在其他语言上训练的模型的嵌入层已适配英语之后，在英语上训练的模型仍然保持优势。在其他结构化数据上训练的语言模型——人类（摘要在此处截断，原文不完整）

    arXiv:2604.15503v2 Announce Type: replace  Abstract: Recent breakthroughs in language models (LMs) using neural networks have raised the question: how similar is these models' processing to human language processing? Results using a framework called Brain Score (BS)---predicting fMRI activations during reading from LM activations---have been used to argue for a high degree of similarity. To understand this similarity, we conduct experiments by training LMs on various types of input data and evaluate them on BS. We find that models trained on six typologically diverse non-English languages exhibit very similar BS performance to each other. On English Wikipedia-style stimuli, they also closely match models trained on English data. Models trained on English retain an advantage over models trained on the other languages on stimuli that additionally include narrative text, even after the embedding layers of those models are adapted to English. LMs trained on other structured data---the huma
    
[^153]: MUSE：通过自进化画像与准则引导对齐实现多领域中文用户仿真

    MUSE: Multi-Domain Chinese User Simulation via Self-Evolving Profiles and Rubric-Guided Alignment

    [https://arxiv.org/abs/2604.13828](https://arxiv.org/abs/2604.13828)

    MUSE是一个多领域中文用户仿真框架，通过迭代画像自进化、角色反转监督微调以及准则引导的多轮强化学习，生成类人、可控且行为一致的中文用户回复。

    

    用户仿真器对于交互式AI系统的可扩展训练与评估至关重要。然而，现有方法往往依赖浅层的用户画像，难以在长交互过程中保持角色一致性，且大多局限于英语或单领域场景。我们提出了MUSE，一个多领域中文用户仿真框架，旨在生成类人的、可控的且行为一致的回复。首先，我们提出迭代画像自进化（IPSE），通过识别仿真轨迹与真实对话之间的行为差异来逐步优化用户画像。随后，我们应用角色反转监督微调来提升局部回复的真实感与类人表达。为实现细粒度的行为对齐，我们进一步训练了一个专门的基于评价准则的奖励模型，并将其融入准则引导的多轮强化学习中，以优化仿真器……

    arXiv:2604.13828v2 Announce Type: replace  Abstract: User simulators are essential for the scalable training and evaluation of interactive AI systems. However, existing approaches often rely on shallow user profiling, struggle to maintain persona consistency over long interactions, and are largely limited to English or single-domain settings. We present MUSE, a multi-domain Chinese user simulation framework designed to generate human-like, controllable, and behaviorally consistent responses. First, we propose Iterative Profile Self-Evolution (IPSE), which gradually optimizes user profiles by identifying behavioral discrepancies between simulated trajectories and real dialogues. We then apply Role-Reversal Supervised Fine-Tuning to improve local response realism and human-like expression. To enable fine-grained behavioral alignment, we further train a specialized rubric-based reward model and incorporate it into rubric-guided multi-turn reinforcement learning, which optimizes the simula
    
[^154]: 跨模态冲突下的全模态安全：脆弱性、动态机制与高效对齐

    Omni-Safety under Cross-Modality Conflict: Vulnerabilities, Dynamics Mechanisms, and Efficient Alignment

    [https://arxiv.org/abs/2602.10161](https://arxiv.org/abs/2602.10161)

    该论文通过模态-语义解耦原则构建AdvBench-Omni数据集，揭示了全模态大语言模型在跨模态交互中的安全脆弱性及“中层消解”动态机制，并提出基于奇异值分解提取黄金拒绝向量、配合轻量级适配器的OmniSteer对齐方法，将拒绝成功率从69.9%提升至91.2%的同时有效保留了模型通用能力。

    

    全模态大语言模型（OLLMs）极大地扩展了大语言模型的多模态能力，但同时也引入了跨模态安全风险。然而，目前对全模态交互中脆弱性的系统性理解仍然缺乏。为弥补这一空白，我们建立了模态-语义解耦原则，并构建了AdvBench-Omni数据集，该数据集揭示了OLLMs中存在的显著脆弱性。机制分析揭示了一种由拒绝向量幅度收缩驱动的“中层消解”现象，以及一种模态不变的纯拒绝方向的存在。受这些洞察启发，我们利用奇异值分解提取了一个黄金拒绝向量，并提出了OmniSteer方法，该方法使用轻量级适配器自适应地调节干预强度。大量实验表明，我们的方法不仅将针对有害输入的拒绝成功率从69.9%提升至91.2%，而且在很大程度上保留了模型的通用能力。

    arXiv:2602.10161v2 Announce Type: replace-cross  Abstract: Omni-modal Large Language Models (OLLMs) greatly expand LLMs' multimodal capabilities but also introduce cross-modal safety risks. However, a systematic understanding of vulnerabilities in omni-modal interactions remains lacking. To bridge this gap, we establish a modality-semantics decoupling principle and construct the AdvBench-Omni dataset, which reveals a significant vulnerability in OLLMs. Mechanistic analysis uncovers a Mid-layer Dissolution phenomenon driven by refusal vector magnitude shrinkage, alongside the existence of a modal-invariant pure refusal direction. Inspired by these insights, we extract a golden refusal vector using Singular Value Decomposition and propose OmniSteer, which utilizes lightweight adapters to modulate intervention intensity adaptively. Extensive experiments show that our method not only increases the Refusal Success Rate against harmful inputs from 69.9% to 91.2%, but also largely preserves g
    
[^155]: R3S：面向多语言理解与推理的强化信号精炼与恢复

    R3S: Refining and Recovering Reinforcement Signals for Multilingual Understanding and Reasoning

    [https://arxiv.org/abs/2602.05940](https://arxiv.org/abs/2602.05940)

    提出R3S强化学习框架，将目标语言问题理解与目标语言推理这两个瓶颈的优化解耦，并通过英语可解性过滤精炼翻译奖励，从而有效提升多语言理解与推理能力。

    

    大型推理模型在处理非英语问题时通常默认使用英语进行推理，然而当使用问题语言进行推理时，其性能会大幅下降。即使在相同的推理语言下，语义等价的英语与非英语问题之间仍然存在明显的性能差距。这些现象共同揭示了两个不同的瓶颈：目标语言的问题理解与目标语言的推理。现有方法通常只优化其中一种能力，然而简单地将两者结合可能不足以同时有效优化这两种能力，因为仅凭答案正确性无法区分问题理解的失败与推理的失败。我们提出R3S，一个将两种能力的优化解耦的强化学习框架。R3S通过英语可解性过滤来精炼源自下游推理准确率的翻译奖励，并恢复目标语言……（摘要在此处截断）

    arXiv:2602.05940v3 Announce Type: replace  Abstract: Large reasoning models often default to English reasoning when processing non-English questions, yet their performance drops substantially when reasoning in the question language. Even with the same reasoning language, semantically equivalent English and non-English questions still exhibit a clear performance gap. Together, these phenomena reveal two distinct bottlenecks: target-language question understanding and target-language reasoning. Existing methods typically optimize only one of these capabilities. However, simply combining them may not be sufficient to optimize both effectively, as answer correctness alone cannot distinguish failures in question understanding from those in reasoning. We propose R3S, a reinforcement learning framework that disentangles the optimization of the two capabilities. R3S refines translation rewards derived from downstream reasoning accuracy through English-solvability filtering and recovers target-
    
[^156]: 迈向大语言模型行为与人类引用偏好的对齐

    Toward Aligning Large Language Model Behavior with Human Citation Preferences

    [https://arxiv.org/abs/2602.05205](https://arxiv.org/abs/2602.05205)

    本研究利用真实用户-LLM交互数据，考察了大语言模型识别“值得引用”内容的行为与人类引用偏好之间的对齐程度，发现模型与人类判断的一致性在不同主题和句子特征上存在显著差异。

    

    arXiv:2602.05205v2 公告类型： replace-cross 摘要： 大多数基于强大大型语言模型（LLM）构建的服务都会在其输出中添加引用以增强可信度。近期研究越来越关注应该将哪些参考文档链接到输出的这一问题。然而，LLM如何识别值得引用的内容，以及这种行为应该如何被控制，仍然没有得到充分的探索。在本研究中，我们关注LLM目前倾向于将哪些类型的内容标记为值得引用的，以及这种行为与人类偏好的对齐程度如何。我们主要使用来自真实用户-LLM交互的助手回复，这近似于已部署的LLM服务中产生引用决策的实际场景。人类标注者标记每条回复中哪些单独的句子需要引用，我们再将模型的选择与人类的投票分布在各主题和句子特征上进行比较。在段落设置中，模型与人类的一致性因主题和特征的不同而存在显著差异。在主题

    arXiv:2602.05205v2 Announce Type: replace-cross  Abstract: Most services built on powerful large language models (LLMs) add citations to their outputs to enhance credibility. Recent research has paid increasing attention to the question of which reference documents to link to an output. However, how LLMs recognize cite-worthiness and how this behavior should be controlled remain insufficiently explored. In this study, we focus on what kinds of content LLMs currently tend to flag as cite-worthy and how well that behavior aligns with human preferences. We mainly use assistant responses from real user-LLM interactions, approximating the setting in which citation decisions arise in deployed LLM services. Human annotators mark which individual sentences in each response require citations, and we compare model selections with the human vote distribution across topics and sentence features. In the paragraph setting, model-human agreement varies substantially by topic and feature. At the topic
    
[^157]: 分解与量化提示压缩下约束遵循与语义准确性之间的非对称耦合

    Decomposing and Quantifying Asymmetric Coupling Between Constraint Compliance and Semantic Accuracy Under Prompt Compression

    [https://arxiv.org/abs/2512.17920](https://arxiv.org/abs/2512.17920)

    该论文提出CDCT基准，首次将提示压缩下LLM的约束遵循与语义准确性解耦并独立量化，发现约束遵循在中等压缩水平（c=0.5）普遍出现U型骤降而两端保持高位，揭示了二者之间的非对称耦合关系。

    

    大语言模型在提示压缩下表现出性能退化，然而以往的评估将约束违反与语义错误混为一谈。我们引入了压缩衰减理解测试（CDCT），这是一个能够独立衡量约束遵循（CC）、语义准确性（SA）和功能完整性（FC）的基准测试，覆盖五个压缩级别（c ∈ {0.0, 0.25, 0.5, 0.75, 1.0}；平均上下文长度为2.4至136.4词）。我们评估了14个前沿和开源LLM，涵盖8个概念（共112个模型-概念条件），并采用三评委LLM陪审团（Qwen4-35B-A3B-Tinker、GPT-6.2、Grok-4.7）结合确定性的词数与句数审计，进行了匹配的112条件消融实验。在基线compression_aware策略下，CC呈现出普遍的U型曲线（112/112个条件均如此），在c=0.5处出现急剧低谷（平均CC为0.254，而在c=0.0时为0.957，c=1.0时为0.956）。在c=0.25与c=0.5之间（相同的……

    arXiv:2512.17920v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) exhibit degraded performance under prompt compression, yet prior evaluations conflate constraint violations with semantic errors. We introduce the Compression-Decay Comprehension Test (CDCT), a benchmark that independently measures constraint compliance (CC), semantic accuracy (SA), and functional completeness (FC) across five compression levels ($c \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$; mean context lengths 2.4 to 136.4 words). We evaluate 14 frontier and open LLMs across 8 concepts (112 model-concept conditions) plus a matched 112-condition ablation using a three-judge LLM jury (Qwen4-35B-A3B-Tinker, GPT-6.2, Grok-4.7) alongside deterministic word- and sentence-count audits.   Under the baseline compression_aware strategy, CC shows a universal U-curve (112/112 conditions) with a sharp trough at $c=0.5$ (mean CC 0.254 vs. 0.957 at $c=0.0$ and 0.956 at $c=1.0$). Between $c=0.25$ and $c=0.5$ (identical 
    
[^158]: 不要直接告诉答案：在强化学习采样过程中真正引导推理

    Don't Tell the Answer, Truly Guide the Reasoning During RL Rollouts

    [https://arxiv.org/abs/2510.09388](https://arxiv.org/abs/2510.09388)

    该论文提出HINT自适应框架与首个量化指标Affinity，在强化学习训练中用抽象“元提示”替代部分答案泄露来引导模型推理，在保持外部引导与模型策略高兼容性的同时，有效提升大语言模型的长思维链推理能力。

    

    强化学习已成为提升大语言模型长思维链推理能力的关键驱动力。然而，以GRPO为代表的主流方法在任务难度超出模型能力时往往失效，导致奖励稀疏和训练低效。先前的工作尝试利用离策略数据来缓解这一问题，但这类方法常常引入严重的分布失配，使策略更新不稳定。在本工作中，我们识别出导致这些失败的一个核心问题，将其称为“低训练亲和性”，并提出了Affinity——首个用于监测外部引导与模型内在策略之间兼容性的量化指标。为解决该问题，我们提出了HINT，一个旨在提升推理能力的同时显式保持高训练亲和性的自适应框架。首先，HINT不再透露部分答案，而是提供“元提示”，作为抽象的引导线索（原文摘要在此处截断）。

    arXiv:2510.09388v3 Announce Type: replace-cross  Abstract: Reinforcement Learning (RL) has become a key driver for enhancing the long chain-of-thought (CoT) reasoning capabilities of Large Language Models (LLMs). However, prevalent methods like GRPO often fail when task difficulty exceeds model capacity, leading to reward sparsity and inefficient training. Prior work attempts to mitigate this with off-policy data, but such methods often induce severe distributional mismatches that destabilize policy updates. In this work, we identify a core issue underlying these failures, which we term low training affinity, and introduce Affinity, the first quantitative metric for monitoring the compatibility between external guidance and the model's intrinsic policy. To address this, we propose HINT, an adaptive framework designed to enhance reasoning capabilities while explicitly preserving high Affinity. First, instead of revealing partial answers, HINT supplies Meta-Hints, which act as abstract c
    
[^159]: DIVE-Bench：编解码器风格的高帧率视频理解

    DIVE-Bench: Codec-Style High-FPS Video Understanding

    [https://arxiv.org/abs/2509.14199](https://arxiv.org/abs/2509.14199)

    提出了首个高帧率视频理解任务及基准测试 DIVE-Bench，揭示了现有视频大语言模型因低帧率采样而丢弃密集时间信息的局限。

    

    高时间分辨率对于捕捉视频理解中的细粒度动态至关重要，然而当前的视频大语言模型（VLLM）和基准测试主要依赖低帧率采样，丢弃了密集的时间信息。这种设计上的折衷源于逐帧标记化的高昂成本，其会导致冗余计算，且标记数量随视频长度线性增长。虽然这种方式对缓慢变化的内容有效，但这种工程上的权衡严重限制了信息几乎分布在每一帧中的任务，例如需要逐帧推理的教育类或高动态视频。为解决这一空白，我们提出了高帧率视频理解，这是首个专门设计用于评估高帧率下视频理解能力的任务。我们进一步提出了首个基准测试 DIVE-Bench（密集信息视频评估基准），以揭示现有基准的局限性。

    arXiv:2509.14199v3 Announce Type: replace-cross  Abstract: High temporal resolution is essential for capturing fine-grained dynamics in video understanding, yet current video large language models (VLLMs) and benchmarks predominantly rely on low-frame-rate sampling, discarding dense temporal information. This design compromise is driven by the high cost of frame-wise tokenization, which incurs redundant computation and linear growth in token count with video length. While effective for slowly changing content, such engineering trade-offs severely limit tasks where information is distributed across nearly every frame, such as educational or high-motion videos that require frame-by-frame reasoning. To address this gap, we introduce High-FPS Video Understanding, the first task specifically designed to evaluate video comprehension at high frame rates. We further propose the first benchmark, DIVE-Bench (Dense Information Video Evaluation Benchmark), to expose the limitations of existing ben
    
[^160]: 规模的陷阱：研究大语言模型中的重定义逆向任务

    Pitfalls of Scale: Investigating the Inverse Task of Redefinition in Large Language Models

    [https://arxiv.org/abs/2502.12821](https://arxiv.org/abs/2502.12821)

    该研究发现，随着大语言模型规模扩大，其在重定义物理常数等逆向任务上的表现反而下降且虚假自信上升，提示策略和回复格式等手段均无法阻止模型锚定于记忆中的数值。

    

    逆向任务可以揭示大语言模型在规模扩大过程中潜在的推理缺陷。在这项工作中，我们探索了重定义任务，即为广为人知的物理常数和测量单位赋予替代值，并要求大语言模型据此作出回应。我们的研究结果表明，模型性能不仅随规模扩大而下降，其虚假自信也随之上升。此外，尽管提示策略或回复格式等因素会产生一定影响，但它们并不能阻止大语言模型锚定于其记忆中的数值。

    arXiv:2502.12821v3 Announce Type: replace  Abstract: Inverse tasks can uncover potential reasoning gaps as Large Language Models (LLMs) scale up. In this work, we explore the redefinition task, in which we assign alternative values to well-known physical constants and units of measure, prompting LLMs to respond accordingly. Our findings show that not only does model performance degrade with scale, but its false confidence also rises. Moreover, while factors such as prompting strategies or response formatting are influential, they do not preclude LLMs from anchoring to memorized values.
    
[^161]: 让模型说密文: 通过嵌入进行多智能体辩论

    Let Models Speak Ciphers: Multiagent Debate through Embeddings. (arXiv:2310.06272v1 [cs.CL])

    [http://arxiv.org/abs/2310.06272](http://arxiv.org/abs/2310.06272)

    本文引入了一种名为CIPHER的通信机制，通过去除LLMs中的标记采样步骤，让模型可以通过期望的原始Transformer输出嵌入来传达其信念，从而解决了在自然语言生成中可能存在的信息丢失风险，并提供了编码更广泛信息的优势。

    

    最近，对大型语言模型（LLMs）之间的讨论和辩论引起了广泛关注，因为它们有潜力增强LLMs的推理能力。尽管自然语言由于LLMs的语言理解能力而成为明显的交流选择，但生成自然语言时需要进行的标记采样步骤可能存在信息丢失的潜在风险，因为它仅使用一个标记来代表模型在整个词汇表中的信念。在本文中，我们介绍了一种名为CIPHER（通过嵌入表示进行交流的网络模型协议）的通信机制来解决这个问题。具体来说，我们从LLMs中去除了标记采样步骤，让它们通过原始Transformer输出嵌入的期望来传达它们的信念。值得注意的是，通过偏离自然语言，CIPHER在不对模型权重进行任何修改的情况下，提供了编码更广泛信息的优势。

    Discussion and debate among Large Language Models (LLMs) have gained considerable attention due to their potential to enhance the reasoning ability of LLMs. Although natural language is an obvious choice for communication due to LLM's language understanding capability, the token sampling step needed when generating natural language poses a potential risk of information loss, as it uses only one token to represent the model's belief across the entire vocabulary. In this paper, we introduce a communication regime named CIPHER (Communicative Inter-Model Protocol Through Embedding Representation) to address this issue. Specifically, we remove the token sampling step from LLMs and let them communicate their beliefs across the vocabulary through the expectation of the raw transformer output embeddings. Remarkably, by deviating from natural language, CIPHER offers an advantage of encoding a broader spectrum of information without any modification to the model weights. While the state-of-the-a
    

