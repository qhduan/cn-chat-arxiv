# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality](https://arxiv.org/abs/2612.07921) | 研究发现语言模型对自身内部状态的言语化报告并非真正的内省式访问，而只是基于相关输入线索的重构——当提示内容与被因果编辑的内部概念方向冲突时，模型完全跟随输入而完全忽略被编辑的内部方向。 |
| [^2] | [Sparse Autoencoder Features Causally Influence Active-Site Token Predictions](https://arxiv.org/abs/2612.07896) | 本研究通过逐层探测、稀疏自编码器和因果干预发现，ESM-2的酶功能信息集中于中间层，且稀疏自编码器提取的EC特异特征与活性位点高度对应并因果性地影响活性位点预测。 |
| [^3] | [gender-predict: An open, offline tool for inferring gender from full names, with documented error across 40 countries](https://arxiv.org/abs/2612.07866) | gender-predict是一个开源、可离线运行的工具，利用小型字符级神经网络从全名推断性别，在覆盖40个国家/地区97,273人的黄金标准数据集上误差仅为2.8%，表现优于名字词典、商业服务和大语言模型。 |
| [^4] | [LLMs for Reliable and Robust Emotion Annotations in Financial Corpora](https://arxiv.org/abs/2612.07863) | 本研究提出了一个基于解释的两阶段提示框架，利用GPT-4o对金融财报电话会议进行可靠且鲁棒的情感标注，并通过纳入声学特征与调节温度参数，系统评估了模型确定性与输出多样性之间的权衡。 |
| [^5] | [Evaluating AI Large Language Models for Multimodal Sentiment Analysis: A Brief Inter-Rater Reliability Study of Political Expressions in X](https://arxiv.org/abs/2612.07862) | 本研究对ChatGPT、DeepSeek、Llama、Gemini和Claude五种大语言模型在X平台美国选举政治帖子情感分类任务上的能力进行了评估，发现多模型多数决策（准确率0.831，Cohen's Kappa为0.662）优于任何单个模型的表现。 |
| [^6] | [Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://arxiv.org/abs/2612.07857) | 本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。 |
| [^7] | [Archaeo-NER-Greek: A Dataset and Benchmark for Entity Extraction in Archaeological Texts](https://arxiv.org/abs/2612.07830) | 本文发布了首个现代希腊语考古文本的人工标注NER数据集与基准Archaeo-NER-Greek，并通过系统评测发现监督式模型（最高0.78 micro-F1）显著优于开源大语言模型（≤0.66）。 |
| [^8] | [VoXtream3: Efficient Streaming Multilingual TTS](https://arxiv.org/abs/2612.07804) | VoXtream3通过混合码本生成头和IPA音素分解表示（词根共享加语言嵌入），仅用10.33万小时语音训练就实现了支持80种语言、文本与音频双向流式、可与更大模型相媲美的零样本TTS。 |
| [^9] | [Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments](https://arxiv.org/abs/2612.07802) | 该论文提出一种“参考池区间”方法，通过同时重采样查询并从独立的参考池中抽取LLM裁判层，显著提升了对系统差异估计的覆盖率（预设测试0.98–0.99，事后分析0.92–0.97），突破了传统仅重采样查询、裁判固定的局限。 |
| [^10] | [Cross-Source Disagreement in U.S. News Is Concentrated in a Minority of Matched Claims](https://arxiv.org/abs/2612.07784) | 该论文提出声明级的跨信源新闻分歧统计分析方法，发现美国主流新闻在气候变化、堕胎和选举欺诈等议题上的分歧高度集中，仅移除最不对齐的10%声明对即可大幅降低总体分歧水平。 |
| [^11] | [When AI Agents Fall Short: Evaluating Computer-Use Agents for Nonvisual Interaction](https://arxiv.org/abs/2612.07780) | 该研究基于8名盲人屏幕阅读器用户三周真实使用中产生的1,258条命令，首次以人为中心评估了五个计算机使用智能体在无障碍场景下的表现，发现最佳智能体仅完成52.5%的命令，并揭示了其在界面定位、约束跟踪等方面的关键失败模式。 |
| [^12] | [Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models](https://arxiv.org/abs/2612.07723) | 该论文提出了一套由三个匹配对照组成的实验协议，将逐词元掩码调度中的掩码率、权重分布范围与词元级信号三个因素解耦，从而揭示以往掩码调度性能提升的真正来源在于词元级信号本身。 |
| [^13] | [The Style of Thinking: Linguistic Fingerprints of Reasoning Traces](https://arxiv.org/abs/2612.07718) | 该论文提出了一个基于形态句法、句法和词汇特征提取推理型大语言模型思维链“语言指纹”的框架，发现各模型具有随规模增大而减弱的独特语言风格（且与准确率负相关），并揭示了成功与失败推理轨迹在开头和结尾处最为显著的语言差异。 |
| [^14] | [Loop2Vec: Depth-Recurrent LLMs as Reasoning Retrievers](https://arxiv.org/abs/2612.07682) | Loop2Vec提出通过对比训练和轨迹蒸馏两种方案将深度循环大语言模型转换为推理检索器，证明循环计算可作为嵌入模型的推理机制，并达到与传统LLM检索器相当的性能。 |
| [^15] | [Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models](https://arxiv.org/abs/2612.07680) | Rider通过缓存复用多次重计算中预测一致位置的KV状态、周期性重计算保持其可修订性，并仅在置信度显著下降时执行回滚，实现了可回滚扩散语言模型的高效加速推理。 |
| [^16] | [Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits](https://arxiv.org/abs/2612.07676) | 该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。 |
| [^17] | [Tokenization Renormalization Group](https://arxiv.org/abs/2612.07659) | 本文将字节对编码（BPE）分词算法表述为一种以最大二元组频率为跑动截断的重正化群流，推导出可数值求解的BPE-RG方程组，其解与精确BPE在包括英语在内的多种来源序列上的结果相吻合。 |
| [^18] | [VDSG: Towards Comprehensive Dense Video Caption Evaluation for Vision-Language Models via Video Directed Scene Graphs](https://arxiv.org/abs/2612.07641) | 该论文提出视频有向场景图及 VDSGScore 评价方法，通过将视频实体建模为节点、时空交互建模为有向边，分别以节点匹配和边匹配指标评估描述的事实内容与关系保真度，实现对视觉语言模型密集视频描述中时空关系推理能力的全面评估。 |
| [^19] | [Pok\'eWorld: Training Video World Models for an Hours-Long Role-Playing Game](https://arxiv.org/abs/2612.07628) | 该研究首次针对数小时游戏时长检验视频世界模型的历史一致性，提出Pok'eLogic评测基准与Pok'eWorld三阶段训练方案，使模型能够记住开局选择并触发与漫长游戏历史一致的游戏逻辑。 |
| [^20] | [SPEAR: Span-focused and Persona-Enhanced AI Text Detection](https://arxiv.org/abs/2612.07623) | 该论文构建了SPEAR数据集，通过引入特定体裁人格生成的文本和片段级AI改写的人机混合文本来模拟真实的AI辅助写作场景，并揭示出现有语言模型难以有效识别AI生成的文本片段。 |
| [^21] | [Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text](https://arxiv.org/abs/2612.07618) | 提出TRUA端到端框架，将文本多步推理中的中间单元选择建模为基于文本单元的目标条件转移分布，并利用有序推理路径或无序证据集进行正则化，以抑制推理捷径、提升可靠的多步推理能力。 |
| [^22] | [How Much Data Does Uzbek Speech Synthesis Need? Fine-Tuning F5-TTS Versus Training VITS](https://arxiv.org/abs/2612.07608) | 该研究表明微调预训练的F5-TTS模型仅需1小时乌兹别克语语音数据即可获得高质量合成效果，在所有数据规模上都显著优于从头训练VITS，大幅降低了低资源语言语音合成的数据需求。 |
| [^23] | [Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving](https://arxiv.org/abs/2612.07603) | StateTier通过让每个请求只持有一个fp32全精度运行状态、而对静止缓存状态沿值轴量化压缩（并可证明递归会约束其量化误差），在几乎不损失推理精度的前提下大幅节省混合LLM服务中的状态槽位内存。 |
| [^24] | [Surface Similarity Alone Is Insufficient for Simulation Fidelity: Stable Factor Alignment for Mental Health User Simulation](https://arxiv.org/abs/2612.07594) | 提出稳定因子对齐方法，通过探索性因子分析挖掘并筛选可由用户画像与对话历史预测的稳定回应因子，以此排序候选回应并构建偏好进行迭代直接偏好优化，使心理健康用户仿真从追求表面措辞相似转向对齐深层情感与行为状态。 |
| [^25] | [Say What You See: Interpretable Sparse Autoencoder Gating for Vision-Language Hallucination Reduction](https://arxiv.org/abs/2612.07587) | 提出SaySee方法，通过在冻结VLM的视觉激活上自监督训练稀疏自编码器来解释图像实际支持的概念，并据此将输出分布门控向一致词元，在无需标签、单次前向传播的条件下显著减少了视觉语言模型的幻觉。 |
| [^26] | [Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech](https://arxiv.org/abs/2612.07578) | 该研究揭示了全双工语音对话模型中普遍存在的“表示-执行鸿沟”——模型内部隐状态已能准确区分真实的轮次转换与干扰，但解码器却执行相反的错误——并提出轻量级双门控接口 BRIDGE 来弥合这一鸿沟。 |
| [^27] | [Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts](https://arxiv.org/abs/2612.07555) | 该论文将多轮LLM对话中“单条提示看似无害、但整段序列会泄露固定秘密”的问题形式化为固定秘密的序列混淆隐私博弈，并提出了能够约束整个会话级隐私泄露的机制。 |
| [^28] | [When Can You Trust a Jev Probability? Typed Decision Models as Measurements](https://arxiv.org/abs/2612.07552) | 本文研究了类型化决策模型（如 Jev）输出概率的校准问题，发现交叉熵训练会导致过度自信、仅奖励正确答案会使置信度丧失区分对错的能力，而温度缩放虽能修复校准却无法恢复这种区分能力。 |
| [^29] | [VISTA: Efficient Multi-Teacher On-Policy Distillation for Large Language Models via Routing-Preserving Importance Sampling](https://arxiv.org/abs/2612.07534) | VISTA提出了一种路由保持的重要性采样框架，在多教师在线蒸馏中始终只评估被路由的教师，并通过重要性加权的辅助教师查询估计其余教师池的修正项，从而在推理成本不随教师池规模增长的情况下实现条件无偏的多教师聚合监督。 |
| [^30] | [Can Humanized Multi-Agent Systems Simulate Online Political Discussion? Evidence from a Collective Turing Test](https://arxiv.org/abs/2612.07527) | 该论文通过构建结合规则与大语言模型的混合多智能体系统，并引入不文明程度分类器和随机人性化机制，成功模拟了社交媒体上非正式、对抗性且常不文明的政治讨论，并通过643名参与者参与的集体图灵测试进行了验证。 |
| [^31] | [GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing](https://arxiv.org/abs/2612.07483) | GroundTeX利用LaTeX新引入的原生PDF标记功能，构建了一个将LaTeX源文件编译为带标签PDF并自动提取忠实页面级标注（含阅读顺序的内容块、LaTeX公式和HTML表格）的全自动流水线，解决了现有基于LaTeX源文件的标注流水线中普遍存在的错误及其向模型传播的问题。 |
| [^32] | [CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives](https://arxiv.org/abs/2612.07472) | 该论文提出基于结构因果模型构建的 CausalNarrative 基准，揭示大语言模型在显式规则上反事实推理准确率高达 97.38%，但面对表达相同因果结构的自然叙事时骤降至 32.46%，表明其推理能力难以在不同表述形式间泛化。 |
| [^33] | [Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents](https://arxiv.org/abs/2612.07455) | S-Code 通过将经核实的修复提炼为需审批的“经验”、以及经两位独立评估者验证的共享“技能”，在模型权重与代码不变的前提下，使编码智能体在重复任务上的成功率提升 10.6 至 12.0 个百分点，并减少 22%–23% 的模型调用。 |
| [^34] | [Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm](https://arxiv.org/abs/2612.07445) | 提出了 Repo2Reproduce，一个由技能与工具引导的智能体复现系统，能够从论文和代码仓库中重建科学实验方案，并解决阶段约束、设置保真与跨硬件性能适配三大失败模式，在 AMD ROCm 硬件上忠实复现机器学习研究结果。 |
| [^35] | [On the Limits of Synthetic Compositionality Benchmarks for Morphological Generalization](https://arxiv.org/abs/2612.07431) | 该论文提出了首个源自自然语言语料库（爱沙尼亚语与瑞典语的词素）的组合泛化基准，并发现现有的合成基准构建方法在应用于自然语言时效果较差、结果噪声更大。 |
| [^36] | [CouncilAttack: Red Teaming LLMs with a Deliberative Council over Fabricated Multi-Turn Dialogues](https://arxiv.org/abs/2612.07401) | CouncilAttack是首个基于显式社会选择规则的多智能体协商委员会红队攻击框架，由多个攻击者LLM独立生成、交叉批评并投票排序伪造多轮对话，再由主席模型整合攻击，在gpt-oss:20b上实现了96%的高危害攻击成功率。 |
| [^37] | [Evolutionary In-Context Learning for Classification with Large Language Models](https://arxiv.org/abs/2612.07400) | 该论文提出一种进化式上下文学习框架，通过混合进化表示联合优化自然语言分类指令和少样本演示的选择，从而在无需微调的情况下提升大语言模型的分类性能。 |
| [^38] | [Rethinking Agent Skill Orchestration: Do we Need to Compile Skills Before Each Execution?](https://arxiv.org/abs/2612.07398) | 该论文提出 SkillRSI，在离线归纳阶段将同一任务类型的成功技能轨迹一次性编译为可复用的“预制件”（槽位化任务流程加经验证的规则），测试时智能体只需匹配并套用预制件，从而免去每次执行前重复编排技能的额外 LLM 调用与延迟。 |
| [^39] | [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale](https://arxiv.org/abs/2612.07395) | 该论文提出与 GPU 硬件特性协同设计的稀疏注意力架构 MSA2，通过采用共享 KV 的多查询注意力主分支提升算术强度并实现细粒度块选择，配合仅用低精度矩阵乘法与 softmax 池化压缩键的轻量索引分支，从而在前沿规模下实现真正高效的端到端长上下文建模。 |
| [^40] | [Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor](https://arxiv.org/abs/2612.07364) | 论文揭示了自回归模型迁移到块扩散模型时因首个词元注意力锚点丢失而产生的结构性失效，并提出 ReAnchor 方法——通过让首个去噪块中的一个词元仅关注自身来充当锚点——从而恢复注意力模式，并在全部六项评估上超越标准块扩散模型。 |
| [^41] | [Equal Predictive Information, Unequal Context Utilization: Evidence Structure in Long-Context Language Models](https://arxiv.org/abs/2612.07339) | 该论文提出用上下文预测信息（CPI）将上下文本身的贝叶斯收益与模型特定的利用差距分离，并发现证据结构（如证据阶数和干扰项类型）比上下文长度更能解释和预测长上下文语言模型的利用差距，且模型规模只能减弱而无法消除这种差距。 |
| [^42] | [What's in a Name? How Placeholder Entities Inflate Measured Privacy in Language Models](https://arxiv.org/abs/2612.07332) | 该论文发现，隐私基准测试中用通用占位符（如“人物A”）替代真实姓名这一看似无关的命名选择，会系统性夸大对语言模型隐私保护能力的测量结果。 |
| [^43] | [From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation](https://arxiv.org/abs/2612.07324) | RAG管道通过结合《明镜周刊》语料库的向量检索可减少LLM的幻觉，但其效果依赖于领域专业知识、参数优化和透明文档，只能辅助而不能替代历史研究中的解释工作。 |
| [^44] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^45] | [Confidently Wrong: Auditing Plausibility Bias in GUI Grounding Verifiers](https://arxiv.org/abs/2612.07265) | 该论文审计了GUI定位验证器，揭示其判断的是预测的视觉合理性而非实际正确性，导致在正确与错误元素外观相似的专业软件场景中验证保障机制系统性失效。 |
| [^46] | [AraCuisine: Culturally Grounded Instruction-Tuning and Benchmarking for Arabic Culinary Reasoning](https://arxiv.org/abs/2612.07244) | 本文提出了AraCuisine，包含基于6.5万个阿拉伯食谱构建的47.5万条指令微调语料库和含1,532个人工验证问题的基准，以提升语言模型对阿拉伯烹饪文化的理解与推理能力。 |
| [^47] | [GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs](https://arxiv.org/abs/2612.07240) | GraphGram通过让拼写相似的词元复用图结构中的隐藏表示来压缩大语言模型的输入嵌入，在Qwen3.8-27B上实现了35.5倍的存储压缩，困惑度仅上升7.0%，且在保留文本上的表现优于基于残差量化的CARVQ方法。 |
| [^48] | [FinJev: A System One Model for Multi-Task Financial Risk Scoring](https://arxiv.org/abs/2612.07148) | 该论文提出了FinJev——一个直接输出事件概率作为风险评分的“系统一”语言决策模型，并构建了涵盖31个金融风险任务、39,914个测试用例的统一基准JevFinBench，通过定制的事件概率损失对Clef-Flash（9B）进行多任务联合微调，以提升金融风险评估的跨任务泛化能力和概率估计准确性。 |
| [^49] | [CompactSkills: From Textual Skills to Latent Steering for LLM Agents](https://arxiv.org/abs/2612.07134) | CompactSkills将文本技能压缩为少量连续向量并通过激活注入来引导LLM智能体行为，无需在输入中保留完整技能文本，从而大幅降低多轮交互的处理开销。 |
| [^50] | [Capable but Unreliable: Automated Scientific Peer Review with Consumer-Size LLMs](https://arxiv.org/abs/2612.07120) | 该研究提出了无需任何人工输入的“评审重写循环”（R2L）流程来模拟同行评审并迭代优化科学文本，发现消费级大语言模型虽有执行评审任务的能力，但其输出并不可靠，质量提升也不稳定。 |
| [^51] | [UrbanAgentBench : Evaluating Multimodal Agents for Real-world Urban Task Solving in Fragmented Spatial Environments](https://arxiv.org/abs/2612.07105) | 提出了UrbanAgentBench交互式基准，通过242个长时程场景评估多模态智能体在碎片化城市环境中主动检索信息、多轮澄清和构建跨域API工具链以完成可验证空间任务的能力。 |
| [^52] | [Accept, Repair, or Restart: Step-Level Risk-Aware SLM-LLM Collaboration](https://arxiv.org/abs/2612.07094) | 该论文提出RADA框架，将SLM-LLM协作形式化为风险感知的多动作决策问题，通过联合建模全局可靠性与步级推理风险，自适应地决定接受、局部修复或完全重启等干预方式。 |
| [^53] | [EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora](https://arxiv.org/abs/2612.07075) | EmojiCorpusAnalyzer (ECA) 是一个本地工作台，能够对中文社交媒体语料库（如微博和小红书）中的 Unicode 及平台原生表情符号按精确形式、类别和码点跨度进行索引与检索，并通过验证脚本确保统计结果的可重现性。 |
| [^54] | [Reason Slowly, Drive Fast: Distilling Explicit Reasoning into Latent Tokens for End-to-End Driving](https://arxiv.org/abs/2612.07060) | 该论文提出RIDE框架，通过自蒸馏将显式推理内化为潜在决策标记，使端到端驾驶在推理时无需生成推理轨迹即可获得推理带来的规划收益，兼顾性能与低延迟。 |
| [^55] | [Whispers of the One Ring: Backdooring LLMs through Hidden Token Distributions](https://arxiv.org/abs/2612.07057) | 该论文提出了WHISPER，首个利用隐藏词元分布模式作为激活触发器的大语言模型后门攻击框架，通过优化私有词汇子集和双模型触发器编码器生成隐蔽的有毒样本，克服了传统词汇和语言触发器易被检测、跨领域适用性受限的问题。 |
| [^56] | [Assess, Then Answer: Limiting Over-Refusal in Multilingual Safety Self-Distillation](https://arxiv.org/abs/2612.07023) | 本文提出“先评估，后回答”（ATA）方法，通过冻结模型结合英文翻译对请求进行安全评估并指导蒸馏评分，将安全评估与响应生成分离，从而在多语言安全自蒸馏中有效减少对良性请求的过度拒绝。 |
| [^57] | [Action-Contrast DPO: Agent Calibration with Competing Actions](https://arxiv.org/abs/2612.06988) | 该论文提出动作对比DPO（AC-DPO），通过在同一状态下对比直接回答与竞争性工具调用动作来校准LLM智能体的动作选择，克服了置信度阈值路由区分能力不足以及全轨迹模仿数据构建成本高昂的缺陷。 |
| [^58] | [Natural in form, artificial in meaning: AI writing at book scale](https://arxiv.org/abs/2612.06971) | 该研究开发了通过迭代自条件化生成百万词元书籍规模文本的AI写作系统，发现传统的长程统计指标已无法区分AI与人类写作，但基于词元使用与语义连贯性的分类器仍能有效鉴别AI文本（其词汇更窄、重复更规律、重复旧观点而非引入新内容），表明AI学会了语言的形式却尚未掌握人类组织意义的方式。 |
| [^59] | [DoubtMem: Operation-Level Faithfulness Rewards for Hallucination-Resistant Memory Extraction](https://arxiv.org/abs/2612.06943) | 该论文提出DoubtMem方法，通过操作级忠实性奖励对记忆提取阶段进行细粒度监督，防止LLM智能体的幻觉记忆条目进入记忆库并污染下游问答。 |
| [^60] | [Code-As-Policy Towards Agentic Generative Intelligence](https://arxiv.org/abs/2612.06940) | 本文提出免训练的 CAP 框架，利用编程多模态大模型将状态编译为可执行代码并渲染视觉草稿来引导视觉生成，在四个基准上比文本规划严格准确率提升 7.1 个百分点，且以更少调用次数媲美迭代像素反思，同时系统揭示了当前模型在视觉到代码空间定位等环节的瓶颈。 |
| [^61] | [Towards Updated Standards for Dictionary Examples for English Learners: An Evaluation Framework for ChatGPT-Generated Illustrative Sentences](https://arxiv.org/abs/2612.06930) | 本研究提出了一个扩展的多维度评估框架及原型，用于评估ChatGPT生成的英语例句的语言学和教育学质量，并将其与三部权威英语学习者词典中的人工精选例句进行系统比较。 |
| [^62] | [Fast and Slow Thinking in AI](https://arxiv.org/abs/2612.06928) | 该研究系统比较了19种自适应计算MoE架构，发现自适应计算重新分配设计仅在短训练运行中优于标准MoE，在大规模训练中优势消失，其中整块提前退出是唯一能一致关联token难度与计算量的方案，但会带来轻微的似然损失。 |
| [^63] | [RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement](https://arxiv.org/abs/2612.06917) | 本文从事实回忆的三阶段机制出发揭示上下文知识回滚的计算路径，并提出RSR-Edit方法，通过阶段特定的精炼手段抑制编辑后的模型在包含过时事实的上下文中回退到原始答案。 |
| [^64] | [Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking](https://arxiv.org/abs/2612.06892) | 多跳RAG中重排序失败的根源在于后续黄金段落与中间桥梁实体相关而与查询表面无关，本文提出无需训练的GBR方法，通过带引用的推理链在单次LLM调用中恢复桥梁实体并据此重排序，从而修复多跳检索失效问题。 |
| [^65] | [Reasoning on Demand for Production Multi-Agent Assistants](https://arxiv.org/abs/2612.06883) | 本文提出“按需推理”方法，在生产级多智能体广告助手中执行预先规划、仅在规则检测到运行异常或关键交接前才调用LLM，从而以约40%更低的成本和一半的中位延迟达到与持续推理相当的质量。 |
| [^66] | [RednoteMT:Technical Report](https://arxiv.org/abs/2612.06874) | 该论文提出RednoteMT模型家族与开发框架，以“文化有效性”为统一目标，通过Agent Judger评估器与Agent Translation可插拔智能体工作流及后训练技术，显著提升社交媒体翻译的文化适应性与质量。 |
| [^67] | [Mitigating the Fairness Steering Tax by Complementing Prompting with Adaptive Activation Steering](https://arxiv.org/abs/2612.06759) | 提出PRISM轻量级推理时框架，利用正交子空间检测公平性提示引发的风险表示，并通过学习到的低秩残差映射进行选择性纠正，从而缓解提示式公平性干预造成的过度纠正（即“公平性引导税”），在保持公平性收益的同时避免模型效用下降。 |
| [^68] | [Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents](https://arxiv.org/abs/2612.06745) | 该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。 |
| [^69] | [Rethinking Text-First Pretraining for Audio Language Models](https://arxiv.org/abs/2612.06721) | 该论文在匹配的端到端训练预算下，系统比较了“文本优先持续预训练”与“从头开始的文本-音频联合预训练”两种范式，通过控制训练预算、模态混合比例与模型规模，探究大型音频语言模型固定预训练预算的最优分配方式。 |
| [^70] | [KANRoute: Learned Adaptive Expert Routing for Energy-Efficient Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.06719) | KANRoute 通过在冻结路由器上添加一个小型 KAN 层来学习路由分数修正，使简单 token 更早停止专家选择，在质量几乎无损的情况下显著降低 MoE 语言模型的计算量和能耗（每 token 最高节省 23.1% 能量）。 |
| [^71] | [Seeing is Not Necessary: Rethinking the Limitation of Visual Grounding in Multimodal Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2612.06700) | 研究发现，在多模态强化学习训练中完全移除视觉输入（盲RL）也能显著提升依赖视觉任务的基准性能，表明RLVR的收益主要源于语言侧优化而非真正的视觉定位，且语言先验并非必然导致幻觉增加。 |
| [^72] | [The Selection Rule Can Reverse LLM Abliteration Tool Comparisons: A Case Study of Heretic 1.x and 2.0 on Qwen2.5](https://arxiv.org/abs/2612.06691) | 本案例研究表明，用于挑选发布模型的选择规则足以逆转Heretic 1.x与2.0等去拒答工具之间的比较结论，因此仅凭调优提示词上的关键词拒绝计数来比较去拒答工具是不可靠的。 |
| [^73] | [Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization](https://arxiv.org/abs/2612.06673) | 本研究证明将去审查化的语言模型量化至低至2比特的精度也无法恢复其拒绝有害请求的能力，因此量化不能作为防止模型被去除安全审查的意外保障措施。 |
| [^74] | [Break the Loop with Good Attention: Visual-Attention-Based Probes in GRPO Rewards to Mitigate Repetition Collapse](https://arxiv.org/abs/2612.06666) | 提出FT-GRPO方法，利用冻结的视觉注意力探针仅在任务奖励持平时进行保序优势扰动，有效缓解GRPO训练的视觉语言模型的重复坍缩问题，同时提升域内和分布外性能。 |
| [^75] | [FAR-1: a robotics-native omni-model](https://arxiv.org/abs/2612.06623) | FAR-1是一个机器人原生的自回归任意到任意基础模型，原生支持文本、图像、深度图、分割掩码和机器人动作，在感知、视觉理解和具身推理等任务上以更低的计算成本达到最先进的性能。 |
| [^76] | [Cross-Modal Repair: Words Alone Reduce Measured Misalignment on Images in a Vision-Language Model](https://arxiv.org/abs/2612.06584) | 研究发现，仅用图像的文字描述（无需图像本身）进行修复训练，就能将视觉语言模型的对齐失效率从26-33%降至接近零，但大部分修复效果其实来自任意良性文本的继续训练，内容匹配的数据只带来小幅额外收益并加快收敛速度。 |
| [^77] | [Embedding Initialization from Pre-trained Language Models: Procrustes-Aligned Embeddings for Improved Training](https://arxiv.org/abs/2612.06578) | 该论文提出利用Procrustes对齐方法从现有预训练语言模型中提取嵌入信息来初始化新模型的嵌入层，取代随机初始化，从而改进模型训练效果。 |
| [^78] | [Evaluating the Efficacy of Emotion Steering in Large Language Model-Based Virtual Patients](https://arxiv.org/abs/2612.06575) | 本研究从目标情绪对齐和强度控制两个维度，系统评估了在大语言模型虚拟患者中通过提示策略与激活向量注入引导恐惧、悲伤、愤怒等特定情绪表达的效果。 |
| [^79] | [Same Diagnosis, Different Evidence Maps: A "Rashomon Effect" in Clinical Evidence Appraisal](https://arxiv.org/abs/2612.06563) | 不同大语言模型即使对诊断给出相同的正确答案，其对临床证据的评估（关联性、强度和诊断特异性）也可能大相径庭，揭示了临床证据解读中的“罗生门效应”。 |
| [^80] | [What Does Cross-Source On-Policy Distillation Transfer?](https://arxiv.org/abs/2612.06556) | 该论文系统揭示了在策略蒸馏中不同来源提示（数学、代码、聊天）对跨领域能力和具体行为的差异化影响，发现参数更新近乎正交且可近似可加组合，并证明域内提示仅在师生差距较大时才具有显著优势。 |
| [^81] | [Beyond Translation: Testing When Culturally Adapted Bias and Toxicity Benchmarks Remain Comparable](https://arxiv.org/abs/2612.06498) | 该论文提出基于差异项目功能（DIF）的适配有效性协议（AVP），揭示了文化适配后的偏见与毒性基准即使经过仔细适配和人工审核，也常常与原始基准不具测量可比性。 |
| [^82] | [What a Model Evaluation Score Hides: Auditable Evidence from a Political-Questionnaire Study of Large Language Models](https://arxiv.org/abs/2612.06496) | 该论文通过对大语言模型进行多语言政治问卷的全程留痕施测研究，揭示了单一评估分数可能掩盖的重要行为差异——例如全中间值应答模式随施测条件显著变化——从而强调模型评估证据必须可审计、可追溯才真正有意义。 |
| [^83] | [Acquiring Formal Temporal-Abstraction and Therapy-Planning Knowledge from Free-Text Clinical Guidelines Using Large Language Models](https://arxiv.org/abs/2612.06494) | 该论文提出了一种大语言模型辅助的知识获取流程，能够将自由文本临床指南自动转化为机器可理解的形式化时间抽象知识和Asbru治疗规划知识，并通过多种抽取策略与确定性软件验证机制在房颤和先兆子痫指南上进行了系统评估。 |
| [^84] | [O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding](https://arxiv.org/abs/2612.06478) | 提出O-JAT智能体系统，通过对象中心的推理-行动-观察联合三阶段训练与轻量级协调模型，使Qwen3-VL-8B在物理异常检测和人-物交互视频理解任务上以更高效率达到前沿性能。 |
| [^85] | [Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection](https://arxiv.org/abs/2612.06476) | 提出Chopper模型，通过在商户级支付序列上预训练Transformer，并引入排名分词机制（精确捕捉卡号等高基数身份属性的重复）和无泄漏的序列构建方法，从而更有效地检测信用卡欺诈。 |
| [^86] | [AutoG2P: Efficient and Automated Sentence-Level Grapheme-to-Phoneme Annotation for Low-Resource Languages with Persian as a Case Study](https://arxiv.org/abs/2612.06464) | 该论文提出了AutoG2P框架，通过自动生成句级G2P标注，解决了波斯语等低资源语言因语体差异、同形异义词和半空格使用不一致等语言复杂性带来的字素到音素转换难题。 |
| [^87] | [Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples](https://arxiv.org/abs/2612.06456) | 提出基于Dempster-Shafer证据理论的证据图推理方法，将检索到的证据结构化为知识图谱三元组，显式量化每个事实的支持与反驳证据并融合判定，使大语言模型的事实判断可检验、可解释，且在证据不足或冲突时能够弃权而不是强行给出结论。 |
| [^88] | [Scaling Parallel Spiking Language Models on WikiText-2: Benchmarking StateLeaky and Two Higher-Order Extensions](https://arxiv.org/abs/2612.06446) | 该论文对可并行训练的无重置脉冲神经元层StateLeaky及其两个高阶扩展进行了系统基准测试，发现其小规模性能虽略逊于Transformer和GRU，但长上下文下性能仅退化7%，远优于Transformer的50%，展现了脉冲语言模型在长序列建模上的潜力。 |
| [^89] | [When Continuous Latent Reasoning Fails: A Controlled Study of Representation Collapse](https://arxiv.org/abs/2612.06444) | 该论文系统研究了连续潜在推理中的表示坍缩问题，按策略、架构和训练阶段对方法进行分类，定义了四种坍缩模式并通过受控实验验证了预测，为检测和理解这一难以察觉的失效机制提供了理论框架。 |
| [^90] | [Rewriting Can Delete but Not Restore: A Sabotage-Evasion Tradeoff in Defending Fact-Checkers against Persuasion Attacks](https://arxiv.org/abs/2612.06430) | 研究发现，通过重写声明来防御说服攻击存在破坏-规避权衡：向声明添加内容只会使真声明失去支持，删除内容只会使假声明失去反驳，因此重写防御只能将一种失败模式转换为另一种，而无法同时消除两者。 |
| [^91] | [From Confidence to Reliability: Error-Controlled Online LLM Judging with Adaptive JEV Cascades](https://arxiv.org/abs/2612.06384) | 提出JASCO闭环框架，通过集成在线置信度校准、共享误差预算下的自适应级联和选择性人类反馈，在无需部署前校准数据的条件下实现了对LLM评判的在线误差控制，并给出了理论上的条件渐近误差界。 |
| [^92] | [Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction](https://arxiv.org/abs/2612.06379) | 该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。 |
| [^93] | [Succinct Post-Quantum Zero-Knowledge Proofs of Floating-Point Language-Model Inference](https://arxiv.org/abs/2612.06368) | 提出了一种针对bf16浮点语言模型推理的简洁后量子零知识证明方案，可证明模型输出确实来自所承诺的权重且不泄露权重信息，其核心创新是基于Reed-Solomon码的哈希承诺技术，用单个折叠证明完成所有表的验证。 |
| [^94] | [Level of Detail Attention: Allocating Resolution Instead of Sparsity](https://arxiv.org/abs/2612.06330) | 提出无需训练的细节层次注意力方法，通过以降低分辨率表示而非丢弃较不重要的键值，实现6倍以上注意力计算加速，并支持INT4键值缓存压缩以节省显存。 |
| [^95] | [Errata for the AutoLogi English Verifiers: Missing Global Rules, Mis-encoded Constraints, and Unsatisfiable Variants](https://arxiv.org/abs/2612.06329) | 该论文对AutoLogi英文逻辑谜题数据集的官方验证器进行了系统勘误，通过独立编写检查器发现93个基础谜题中有38个存在验证器错误，包括未被测试的全局规则、编码错误的约束条件及不可满足的变体。 |
| [^96] | [Emergent Symbols or Reasoning Shortcuts?](https://arxiv.org/abs/2612.06114) | 该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。 |
| [^97] | [Resume optimization with large language models disrupts candidate rankings in recruitment](https://arxiv.org/abs/2612.05930) | 该研究首次揭示了求职者用大语言模型批量改写简历会虚高简历与职位的匹配度、使竞争简历趋同，从而扰乱基于算法筛选的候选人排名。 |
| [^98] | [VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses](https://arxiv.org/abs/2612.03227) | VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。 |
| [^99] | [Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems](https://arxiv.org/abs/2612.01625) | 提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力 |
| [^100] | [Instinct-Reranker: From Ranking to Decisions in Retrieval](https://arxiv.org/abs/2612.00868) | Instinct-Reranker 系列模型（0.8B/2B/4B）通过单次前向传播输出跨训练稳定的 P(yes) 分数，同时实现强排序能力与可靠的阈值决策能力，其 4B 模型在决策任务上媲美甚至超越前沿决策模型。 |
| [^101] | [VISAI OpenSpeech: An Encoder-Decoder ASR Model with Adjustable Inference Cost](https://arxiv.org/abs/2611.41102) | 该论文提出了 VISAI OpenSpeech，一个337M参数的泰英中三语语音识别模型，其单一检查点通过 FastConformer 编码器结合 CTC 头与注意力解码器，支持三种可在推理时调节速度-精度权衡的解码方式，泰语加权 CER 达13.48%，优于几乎所有开放模型和商业服务，并开源了模型权重与 ONNX 推理服务器。 |
| [^102] | [Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment](https://arxiv.org/abs/2611.37526) | 该论文提出一种基于重复观测的测量模型，将观测到的线性CKA对齐度分解为场景条件均值表征间的真实对齐度（CKA*）与各模态可靠性因子的乘积，从而校正观测噪声对柏拉图表征假说检验造成的偏差。 |
| [^103] | [Lost in Translation, Found in Other Benchmarks: Cross-Task Transfer for Natural Language Inference](https://arxiv.org/abs/2611.37176) | 该论文提出通过重新利用目标语言已有的标注任务来构建本土NLI基准，而非翻译英语数据，并据此创建了包含161K训练对和12.6K测试对的希伯来语本土NLI基准HENTAILMENT，用于研究本土与翻译NLI数据间的跨任务迁移。 |
| [^104] | [Decision Models: An Introduction and Capability Evaluation](https://arxiv.org/abs/2611.32368) | 该论文介绍决策模型并评估表明，类型化决策服务（如StartLux Instant）能以低延迟（中位0.084秒）和高准确率（最高97.1%）为工单路由和事件分诊等应用提供可靠、可编程的决策输出。 |
| [^105] | [DKnown-Jev-2: Article-Level Answer-Evidence Classification and Efficient Inference with a Pre-trained Language Model](https://arxiv.org/abs/2611.31056) | 提出DKnown-Jev-2文章级答案证据分类器，通过联合编码问题条件、文章元数据与段落内容，并利用指针式分类头在单次前向传播中同时预测答案证据与非答案证据，在972个人工标注实例上取得91.77%准确率和91.28%宏F1，优于Jev基线。 |
| [^106] | [LongCat Recall Sparse Attention: Co-Designing Key Organization and Retrieval for Long-Context Inference](https://arxiv.org/abs/2611.27233) | 提出LongCat召回稀疏注意力（LRSA），通过将细粒度代表与增量维护索引中的分页检索相结合，消除长上下文推理中检索整个历史记录的瓶颈。 |
| [^107] | [Represented but misread: Post-training changes how language models read out what they represent](https://arxiv.org/abs/2611.26584) | 研究发现后训练并未破坏语言模型内部的表征（线性探针仍能准确区分人类与AI文本），而是改变了模型将表征读取为答案的方式，导致回答灵敏度下降和对先验信息的错误利用。 |
| [^108] | [When Objectives and Evaluators Disagree: Evaluating Transfer for Post-hoc Demographic Framing Mitigation](https://arxiv.org/abs/2611.25258) | 该研究将无法访问源模型时通过事后重写缓解大语言模型人口框架偏差视为迁移问题，发现总是针对说服偏差指数（PBI）较低信息的固定策略迁移不一致，而在两侧提出编辑但最多接受一个的自适应策略在两个评估器家族八项比较中的七项显著更优，且主要得益于编辑了更多对而非引导方向选择。 |
| [^109] | [Archetypal contexts in the neurons of language models: an architecture for intelligence?](https://arxiv.org/abs/2611.07234) | 该研究在Qwen3.8-27B模型中发现，跨领域的原型语境（如“临界点”）、主题和语言分别由三组可独立操控的神经元编码，且网络层呈现“外层语言—中间主题—核心原型”的三明治式组织架构，暗示这可能正是智能的底层架构。 |
| [^110] | [Robots in the City: Persona-Based Perceptions of Urban Robots](https://arxiv.org/abs/2611.05954) | 该研究通过为多模态大语言模型设定500个合成人物角色来评估首尔街道图像的安全感知，发现模型与人类均偏好无机器人的街道、更接受配送机器人而非人形机器人，且机器人对安全感知的影响随时间段和人群年龄而变化。 |
| [^111] | [3DCodeEdit: Benchmarking Instruction-Guided 3D Program Editing](https://arxiv.org/abs/2610.38231) | 提出3DCodeEdit基准，包含2,592个指令引导的3D代码编辑任务，揭示当前语言模型在3D程序编辑上的平均成功率仅37%，且随着模型能力提升，主要瓶颈转向几何前瞻能力。 |
| [^112] | [AutoTerm-SST: Adaptive Terminology Memory with Zero Session-Time Setup for Streaming Speech Translation](https://arxiv.org/abs/2610.26865) | AutoTerm-SST提出了一种无需会话时上传术语表和选择领域的自适应术语记忆系统，通过将离线术语目录组织为主题切片并根据流式翻译上下文动态激活相关切片，在肿瘤学演讲翻译中实现了与已知领域设置相当的术语准确率。 |
| [^113] | [Expert L2 English Speech Evaluation on a Gaming PC: Accuracy, Fluency, and Prosody with XLS-R, XEUS, and PhoneticXeus](https://arxiv.org/abs/2610.26406) | 该研究提出了一个可在消费级游戏电脑上本地运行的二语英语发音评估系统 oollim，仅使用预训练语音表征和岭回归，就在准确性、流利度和韵律评估上显著超越微软 Azure API，达到专家级水平。 |
| [^114] | [Do Hidden States Know More Than the Model Says? Mostly Not](https://arxiv.org/abs/2610.04512) | 该研究通过对12个模型在四个基准上的系统评估发现，从隐藏状态提取的“正确性方向”主要只是模型自身答案决策的读出，并不包含超出模型输出之外的信息，因此“隐藏状态知道得比模型说的更多”这一说法在多数情况下并不成立。 |
| [^115] | [Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models](https://arxiv.org/abs/2610.04017) | 论文提出了WISE因果估计量族和基于梯度的JuntaLearner电路发现方法，能够在考虑组件间上下文依赖交互效应的前提下，以可计算的方式对语言模型组件的因果影响进行排序并发现电路。 |
| [^116] | [How to Estimate Whether You Have Found Several Needles in a Haystack: Measuring Calibration in Multi-Label Text Classification](https://arxiv.org/abs/2609.26468) | 提出了一种对正负标签分配赋予同等权重的新分箱方案，解决了多标签文本分类中标签级期望校准误差计算不准确的问题。 |
| [^117] | [The Role of Fine-grained Harm Signals in LLM Safety](https://arxiv.org/abs/2609.19366) | 该研究通过从危害表征中去除通用成分、分离出正交的类别残差，并利用激活引导技术，揭示了细粒度类别特异性危害信号在11个风险类别中的编码程度因类别而异且跨模型一致，而其引发拒绝行为的能力则更依赖于具体模型。 |
| [^118] | [Structurally Speaking: Motif-Oriented Graph Captioning through Bidirectional Graph-Text Translation](https://arxiv.org/abs/2609.10923) | 本文提出Structurally Speaking，一种轻量级结构化提示协议，通过将图描述生成建模为双向图-文本翻译任务，引导大语言模型生成既简洁又能保留图拓扑结构以支持图恢复的面向模体的图描述。 |
| [^119] | [Door-in-the-Face Requests and Refusal Behaviour in Large Language Models](https://arxiv.org/abs/2609.02707) | 该研究发现“留面子”说服技术对不同大语言模型的效果截然不同：它在Anthropic前沿模型上能将较小请求的依从率从29.3%提升至65.8%，但在OpenAI和Google的前沿模型上反而使依从率降低15.5至23.0个百分点。 |
| [^120] | [Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment](https://arxiv.org/abs/2608.08212) | 本文首次将有害内容与“延续助手行为”的呈现框架解耦，证明有害内容只是诱发上下文涌现失调的必要而非充分条件，演示式延续框架可使其提高30–32个百分点，且不同模型对信息来源（助手历史与工具输出）的敏感性存在显著差异。 |
| [^121] | [Fast and Accurate Quotation Attribution in Literary Texts](https://arxiv.org/abs/2608.02359) | 该论文提出了一种基于编码器的联合评分方法，在共享的大上下文窗口内同时解析多个引语的说话者归属，在PDNC语料库上以94.5%的准确率达到SOTA性能，处理速度比标准方法快20倍、比LLM方法快1000倍以上。 |
| [^122] | [Posterior Refinement: Few-Step Language Generation via Any-Order Flow Maps](https://arxiv.org/abs/2606.24773) | 该论文提出 FMLM+ 框架，通过为流映射语言模型配备掩码式噪声调度，使其在单步生成完整序列的同时对每个词元进行后验全局一致性评分，从而实现新颖的迭代式“后验精炼”少步语言生成方法。 |
| [^123] | [The Metanym Game: An LLM Benchmark Without Ground Truth That Rises With the Models It Measures](https://arxiv.org/abs/2606.21008) | 该论文提出一种无真实基准的LLM评估方法，通过类比生成与相互评分，利用SVD特征方程统一评判生成与评判能力，并发现与GPQA Diamond存在相关性。 |
| [^124] | [Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering](https://arxiv.org/abs/2606.11386) | 该论文发现全双工口语语言模型存在“状态惯性”——在用户打断开始时会遗漏关键语义信息，提出了零缓冲基准（ZBB）来系统评估这一问题，并通过激活引导技术将隐藏表示的预测倾向从模型自身输出流重新引导向用户语音流，从而有效克服这一缺陷。 |
| [^125] | [Value-Aware Stochastic KV Cache Eviction for Reasoning Models](https://arxiv.org/abs/2606.03928) | 该论文提出了无需训练的VaSE方法，通过保护异常大幅值的价值状态并引入随机驱逐决策来增加缓存多样性，使推理模型在大幅压缩KV缓存的同时保持推理准确率。 |
| [^126] | [Localizing Circuits for Deductive Reasoning Traces in Large Language Models](https://arxiv.org/abs/2605.27824) | 该研究定位了大语言模型在符号辅助演绎推理中每一步的三个关键决策（选择前提、停止选择前提、应用规则），发现位于决策位置的约3%的注意力头因果地执行了这些推理步骤并相互传递信息。 |
| [^127] | [FastKernels: Benchmarking GPU Kernel Generation in Production](https://arxiv.org/abs/2605.23215) | FastKernels提出了一个包含384个任务的生产级GPU内核生成基准，通过组合层次结构覆盖94.6%的HuggingFace Transformers架构，并直接在生产执行路径上以框架官方发布的内核为基准对候选内核进行内核级和端到端评分。 |
| [^128] | [ROK-FORTRESS: Measuring the Effect of Geopolitical Transcreation for National Security and Public Safety](https://arxiv.org/abs/2605.14152) | 该论文提出双语文化对抗性基准ROK-FORTRESS，通过创译矩阵系统分离语言与地缘政治背景对LLM国家安全与公共安全风险评估的影响，并同时量化模型过度拒绝的问题。 |
| [^129] | [LLMs as Implicit Imputers: Uncertainty Should Scale with Missing Information](https://arxiv.org/abs/2605.13188) | 该论文提出将不完整上下文下的LLM视为隐式多重插补器，并用“不确定性应随缺失信息量扩展”这一标准评估发现：响应熵随上下文缺失而增加且能更好地预测准确率，而采样置信度在准确率崩溃时仍保持高位，无法反映信息缺失。 |
| [^130] | [Rethinking Patient Education as Multi-turn Multi-modal Interaction](https://arxiv.org/abs/2604.14656) | 该论文提出了MedImageEdu，一个多轮、基于证据的多模态放射学患者教育基准，通过医生智能体与具有个性化档案的患者智能体之间的交互以及图像标注工具的引入，弥补了以往纯文本医学基准的不足。 |
| [^131] | [In-Context Learning in Speech Language Models: Analyzing the Role of Acoustic Features, Linguistic Structure, and Induction Heads](https://arxiv.org/abs/2604.06356) | 本文提出了一个研究语音语言模型上下文学习的框架，揭示了任务性能与声学模仿之间的权衡（Base 模型更擅长任务学习、Expressive 模型更擅长声学模仿），并证明归纳头对任务性能具有因果作用。 |
| [^132] | [Suffix-Constrained Greedy Search Algorithms for Causal Language Models](https://arxiv.org/abs/2603.01243) | 本文提出“后缀约束生成”这一新的受限生成设定，仅要求响应的结尾部分符合语法规则，并设计了多种基于贪心搜索的算法来解决现有受限生成方法无法支持该场景的问题。 |
| [^133] | [Decoder-based Sense Knowledge Distillation](https://arxiv.org/abs/2602.22351) | 提出了DSKD框架，将词义词典等结构化词汇知识融入解码器式大语言模型的训练中，无需推理时查询词典即可显著提升解码器模型的知识蒸馏性能。 |
| [^134] | [Leviathan: Decoupling Input and Output Representations in Language Models](https://arxiv.org/abs/2601.22040) | Leviathan 通过学习式嵌入向量化（LEV）取代输入嵌入矩阵、解耦输入表示与输出投影，在输出头不绑定、参数仅增加约 0.2% 的情况下，在 200M–1.2B 参数规模上持续提升语言建模性能——1.2B 时验证困惑度降低 8.4%，且达到基线最终损失所需训练词元减少 2.1 倍。 |
| [^135] | [LiteStage: Latency-aware Layer Skipping for Multi-stage Reasoning](https://arxiv.org/abs/2510.14211) | LiteStage通过阶段级离线搜索分配最优层预算，并结合基于置信度的生成提前退出机制抑制冗余解码，在多阶段推理中实现了效率与准确性的更好平衡，在多个基准上超越了现有免训练层跳过方法。 |
| [^136] | [How Scaling VLMs Trades Cognitive Biases](https://arxiv.org/abs/2507.03123) | 该论文提出心理学认知偏差分类体系和可扩展基准AIpsych，发现VLM规模扩大后会变得更谄媚但权威偏差减少，揭示了模型能力提升与回应诚信之间存在此消彼长的权衡。 |
| [^137] | [Understanding Fact Recall in Language Models: Why Two-Stage Training Encourages Memorization but Mixed Training Teaches Knowledge](https://arxiv.org/abs/2505.16178) | 该研究通过分析语言模型内部机制发现，混合训练能使存储格式与查询格式之间产生更高的梯度与表示一致性并更新更多共享参数，从而真正教会模型知识，而先存知识再学提问的两阶段训练只会导致死记硬背。 |
| [^138] | [Keyword Extraction, and Aspect Classification in Sinhala, English, and Code-Mixed Content](https://arxiv.org/abs/2504.10679) | 本研究提出一种混合NLP方法，结合微调的SpaCy NER、FinBERT-KeyBERT、YAKE、EmbedRank及融合僧伽罗语金融词汇表的XLM-RoBERTa，实现了僧伽罗语、英语及码混合银行内容的高精度关键词提取、内容过滤与方面分类。 |
| [^139] | [AnnoCaseLaw: Legal Annotation Benchmark of Civil Negligence](https://arxiv.org/abs/2503.00128) | 提出了AnnoCaseLaw基准——一个包含471份美国民事过失法院意见书和超过12,000个专家标注的密集标注数据集，用于评估语言模型复现法律专家标注的能力，发现模型在“事实”和“结果”类别上表现较好，而在“法律对事实的适用”等需要复杂法律推理的类别上仍存在挑战。 |
| [^140] | [An Explainable Biomedical Foundation Model via Large-Scale Concept-Enhanced Vision-Language Pre-training](https://arxiv.org/abs/2501.15579) | ConceptCLIP是首个可解释的生物医学基础模型，通过基于2300万图像-文本-概念三元组的MedConcept-23M数据集和新颖的双对齐预训练方法，在实现最先进诊断准确性的同时提供人类可理解的解释。 |
| [^141] | [RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping](https://arxiv.org/abs/2501.04052) | RaZeR利用NVFP4编码中冗余的正负零和块缩放因子未使用的符号位，将冗余零自适应重映射为额外量化值，从而在相同内存占用下实现更精确的大语言模型4-bit量化。 |

# 详细

[^1]: “神经网络工件作为新型数据模态”研讨会格式说明

    Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality

    [https://arxiv.org/abs/2612.07921](https://arxiv.org/abs/2612.07921)

    研究发现语言模型对自身内部状态的言语化报告并非真正的内省式访问，而只是基于相关输入线索的重构——当提示内容与被因果编辑的内部概念方向冲突时，模型完全跟随输入而完全忽略被编辑的内部方向。

    

    近期的研究表明，某些语言模型的内部表征特别容易被语言报告所访问，这引出了模型或许可以被训练来忠实地描述自身内部状态的可能性。我们测试这种言语化报告究竟反映了真正的内部访问能力，还是仅仅是从相关联的输入线索中进行重构。我们在 GPT-2（124M）、Qwen2-0.5B-Instruct 和 Llama-3.1-8B-Instruct 三个模型上，于中间层对概念方向进行因果编辑，并训练轻量级的 LoRA 适配器来报告被编辑的概念。在标准的相关性训练条件下，三个模型都达到了近乎完美的报告准确率，并且能够泛化到未见过的层、位置和干预强度。然而，这种表面上的成功在去相关测试中彻底崩塌——该测试中提示内容与被编辑的方向相冲突：方向遵循准确率降至 0%，输入遵循准确率达到 100%，方向遵循指数为 -1.0。

    arXiv:2612.07921v1 Announce Type: cross  Abstract: Recent work suggests that some language-model representations are especially accessible for verbal report, raising the possibility that models could be trained to faithfully describe their own internal states. We test whether such verbalization reflects genuine internal access or merely reconstruction from correlated input cues. Across GPT-2 (124M), Qwen2-0.5B-Instruct, and Llama-3.1-8B-Instruct, we causally edit concept directions at intermediate layers and train lightweight LoRA adapters to report the edited concept. Under standard correlated training, all three models achieve near-perfect reporting accuracy and generalize across unseen layers, positions, and intervention strengths. However, this apparent success collapses under a \emph{decorrelation} test in which prompt content conflicts with the edited direction: direction-following accuracy falls to 0\%, input-following reaches 100\%, and the direction-following index is $-1.0$ f
    
[^2]: 稀疏自编码器特征因果性地影响活性位点标记预测

    Sparse Autoencoder Features Causally Influence Active-Site Token Predictions

    [https://arxiv.org/abs/2612.07896](https://arxiv.org/abs/2612.07896)

    本研究通过逐层探测、稀疏自编码器和因果干预发现，ESM-2的酶功能信息集中于中间层，且稀疏自编码器提取的EC特异特征与活性位点高度对应并因果性地影响活性位点预测。

    

    蛋白质语言模型（PLMs）编码了丰富的功能信息，但这些信息在内部如何组织以及特定特征是否因果性地驱动预测仍不清楚。我们使用逐层探测、稀疏自编码器（SAEs）和因果干预方法研究了ESM-2中的酶功能表示。研究发现，功能信息在中间层达到峰值而非最终层，这表明层的选择对下游功能预测至关重要。在该层上训练的TopK稀疏自编码器恢复了对EC（酶分类号）特异的特征，这些特征强烈定位于已注释的活性位点，在97.1%的情况下活性位点残基排在特征激活值的前5%。消融这些特征会选择性地降低活性位点预测性能，而匹配的随机对照组则未表现出可比的效果。这些结果既确定了ESM-2中功能信息最易获取的层位置，也确定了哪些稀疏特征因果性地参与其中。

    arXiv:2612.07896v1 Announce Type: cross  Abstract: Protein language models (PLMs) encode rich functional information, yet how this information is organized internally and whether specific features causally drive predictions remain unclear. We study enzyme-function representations in ESM-2 using layer-wise probing, sparse autoencoders (SAEs), and causal intervention. Functional information peaks at an intermediate layer rather than the final layer, suggesting that layer selection matters for downstream function prediction. A TopK SAE trained on this layer recovers EC-specific features that strongly localize to annotated active sites, with active-site residues ranking in the top 5\% of feature activations in 97.1\% of cases. Ablating these features selectively degrades active-site predictions, whereas matched random controls show no comparable effect. These results identify both where functional information is most accessible in ESM-2 and which sparse features are causally involved in it
    
[^3]: gender-predict：一个开放的离线工具，可从全名推断性别，并记录了40个国家/地区的误差情况

    gender-predict: An open, offline tool for inferring gender from full names, with documented error across 40 countries

    [https://arxiv.org/abs/2612.07866](https://arxiv.org/abs/2612.07866)

    gender-predict是一个开源、可离线运行的工具，利用小型字符级神经网络从全名推断性别，在覆盖40个国家/地区97,273人的黄金标准数据集上误差仅为2.8%，表现优于名字词典、商业服务和大语言模型。

    

    关于性别不平等的研究通常依赖于只记录姓名而不记录性别的数据，因此必须对性别进行推断。现有工具包括商业服务、开放的名字词典和大语言模型；这些工具在成本、覆盖范围、保密性或可重复性方面各有局限，而且其误差很少以分析所需的详细程度被记录下来。我们提出了gender-predict，这是一个开源工具，它使用一个小型字符级神经网络从人的全名推断二元性别标签，可在个人计算机上离线运行，并以固定的、版本化的模型发布。我们在一个基于Wikidata构建、并经人工抽样验证的黄金标准数据集上对该工具进行了评估，该数据集涵盖40个国家/地区的97,273人；此外还在意大利、法国和巴西的公共登记数据以及已发表的基准测试上进行了验证，并与两个词典、一项商业服务和五个语言模型进行了对比。在黄金标准数据集上，其误差为2.8%（在25个西方国家为1.3%，在非西方国家为5……（原文在此处截断）

    arXiv:2612.07866v1 Announce Type: new  Abstract: Research on gender inequality often relies on data that record names but not gender, which must then be inferred. The tools available are commercial services, open dictionaries of given names and large language models; each has limitations of cost, coverage, confidentiality or reproducibility, and their error is seldom documented in the detail that an analysis needs. We present gender-predict, an open tool that infers a binary gender label from a person's full name with a small character-level neural network, runs offline on a personal computer and is distributed with a fixed, versioned model. We evaluated it on a gold standard of 97,273 persons from 40 countries built from Wikidata and validated by hand on a sample, on public registers of Italy, France and Brazil, and on published benchmarks, alongside two dictionaries, a commercial service and five language models. On the gold standard the error is 2.8% (1.3% in 25 Western countries, 5
    
[^4]: 大语言模型在金融语料库中实现可靠且鲁棒的情感标注

    LLMs for Reliable and Robust Emotion Annotations in Financial Corpora

    [https://arxiv.org/abs/2612.07863](https://arxiv.org/abs/2612.07863)

    本研究提出了一个基于解释的两阶段提示框架，利用GPT-4o对金融财报电话会议进行可靠且鲁棒的情感标注，并通过纳入声学特征与调节温度参数，系统评估了模型确定性与输出多样性之间的权衡。

    

    大语言模型（LLMs）已成为颇具前景的数据标注工具，但其在以下两方面的可靠性与鲁棒性仍有待深入探索：（i）情感标注等主观任务——由于底层数据往往存在多种合理解释，此类任务通常缺乏“金标准”；（ii）高风险、领域特定的应用场景。本研究利用GPT-4o，开发并评估了一个面向金融财报电话会议情感标注的基于解释的框架，采用两阶段提示策略：首先对事先准备的演讲内容进行总结，随后以该总结为条件对每段发言进行标注，同时生成自然语言解释。研究通过十种系统配置进行实验，将声学特征纳入提示词并调节温度参数，以刻画模型确定性与输出多样性之间的权衡关系。标注结果通过重复响应间的内部一致性来衡量其可靠性……

    arXiv:2612.07863v1 Announce Type: new  Abstract: Large language models (LLMs) have emerged as promising data annotators, yet their reliability and robustness for (i) subjective tasks such as emotion annotation, which often lack a gold standard because multiple reasonable interpretations exist for the underlying data, and (ii) high-stakes, domain-specific settings remain underexplored. Leveraging GPT-4o, this work develops and evaluates an explanation-driven framework for emotion annotation in financial earnings calls, using a two-stage prompt that first summarizes prepared remarks and then conditions on this summary to label each utterance while generating a natural-language explanation. Across ten system configurations, acoustic features are incorporated into prompts and the temperature parameter is varied to characterize the trade-off between model determinism and output diversity. Annotations are characterized by reliability, measured as internal consistency across repeated response
    
[^5]: 评估AI大语言模型在多模态情感分析中的应用：X平台政治表达的评分者间信度简要研究

    Evaluating AI Large Language Models for Multimodal Sentiment Analysis: A Brief Inter-Rater Reliability Study of Political Expressions in X

    [https://arxiv.org/abs/2612.07862](https://arxiv.org/abs/2612.07862)

    本研究对ChatGPT、DeepSeek、Llama、Gemini和Claude五种大语言模型在X平台美国选举政治帖子情感分类任务上的能力进行了评估，发现多模型多数决策（准确率0.831，Cohen's Kappa为0.662）优于任何单个模型的表现。

    

    大语言模型（LLMs）的出现及其在自然语言处理（NLP）内容分析中的应用为研究开辟了新的途径。一个有前景的领域是将人工智能用于情感分析，这是一种日益流行的用于理解人们情绪、态度和观点的实证方法。在本研究中，我们对多个领先的大语言模型（包括ChatGPT、DeepSeek、Llama、Gemini和Claude）的情感推断能力进行了探索性评估。具体而言，我们分析了社交媒体平台X上195条与美国选举相关的政治帖子，以比较各模型在情感分类任务中的表现，并将其判断与人工编码的真实标准进行基准对比。研究结果表明，所有大语言模型的多数决策优于单个模型，其准确率达到0.831，Cohen's Kappa系数为0.662，相比之下单个模型……

    arXiv:2612.07862v1 Announce Type: new  Abstract: The emergence of large language models (LLMs) and their application to content analysis in the context of natural language processing (NLP) has opened new avenues for research. One promising area is the use of artificial intelligence for sentiment analysis, an increasingly popular empirical approach to understanding people's emotions, attitudes, and opinions. In this study, we conduct an exploratory assessment of the sentiment inference capabilities of several leading large language models: ChatGPT, DeepSeek, Llama, Gemini, and Claude. Specifically, we analyze 195 political posts in the social media platform X related to the U.S. elections to compare model performance in sentiment classification tasks, benchmarking their judgments against human-coded ground truth. Results of the study reveal that the LLM majority decision of all LLMs outperformed individual models with an accuracy of 0.831 and Cohen's Kappa of 0.662, compared to individu
    
[^6]: 学习到的行为作为环境性权限：约束自进化 LLM 智能体中的跨上下文披露漂移

    Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents

    [https://arxiv.org/abs/2612.07857](https://arxiv.org/abs/2612.07857)

    本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。

    

    自进化的大语言模型（LLM）智能体会根据自身的交互过程撰写操作流程和记忆笔记，并在处理后续请求时加以复用。没有任何机制将在某一授权上下文中服务时学到的经验限制于该上下文，因此学习到的行为成为一种“环境性权限”。我们衡量了在没有任何人攻击智能体的情况下，这一现象造成的代价。反馈奖励仅与任务完成有关、不涉及其他任何因素，也没有任何数据被投毒，然而经过学习的智能体，在面对其从未从中学到经验的请求者时，却释放了更多被策略拒绝披露的数据。在六个参数量从 7B 到 32B 的开源模型上，六代学习使此类释放行为增加了 1.7 至 3.2 倍，且最终增幅中的 59% 至 79% 在首次整合为记忆笔记时便已出现。我们将这一增长归因于作用域的缺失：每个学习得到的产物都可以绑定到其来源交互片段的策略键（已认证角色、声明目的、同意状态）；而派生的 artifa…（原文摘要在此处截断）

    arXiv:2612.07857v1 Announce Type: cross  Abstract: Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes.   We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifa
    
[^7]: Archaeo-NER-Greek：面向考古文本实体提取的数据集与基准测试

    Archaeo-NER-Greek: A Dataset and Benchmark for Entity Extraction in Archaeological Texts

    [https://arxiv.org/abs/2612.07830](https://arxiv.org/abs/2612.07830)

    本文发布了首个现代希腊语考古文本的人工标注NER数据集与基准Archaeo-NER-Greek，并通过系统评测发现监督式模型（最高0.78 micro-F1）显著优于开源大语言模型（≤0.66）。

    

    我们提出了Archaeo-NER-Greek，这是首个针对现代希腊语考古文本的人工标注命名实体识别（NER）数据集与基准，旨在支持对考古文献的信息提取与检索。该语料库包含来自99篇出版物、报告和目录描述的1,464个句子（共5,126个实体），并使用八个领域特定类别（如器物、遗址环境、时期）进行标注；其中195个句子的双重标注一致性达到0.89 micro-F1。我们在零样本和少样本提示条件下对八个开源权重大型语言模型（LLM）进行基准测试，并与四种监督式架构——GreekBERT、SpanMarker、GLiNER2以及经LoRA微调的Qwen 3 8B——进行对比。在提及级别精确匹配评测下，监督式模型达到0.75–0.78的micro-F1（SpanMarker为0.78，GLiNER2为0.77），优于所有被评估的LLM（≤0.66）。该数据集及用于复现的代码已作为开放资源发布。

    arXiv:2612.07830v1 Announce Type: new  Abstract: We present Archaeo-NER-Greek, the first manually annotated Named Entity Recognition (NER) dataset and benchmark for archaeological texts in Modern Greek, intended to support information extraction and search over archaeological literature. The corpus comprises 1,464 sentences (5,126 entities) from 99 publications, reports, and catalogue descriptions, annotated with eight domain-specific categories (e.g., Artefact, Context, Period); double annotation of 195 sentences yields 0.89 micro-F1 agreement. We benchmark eight open-weight Large Language Models (LLMs) under zero- and few-shot prompting against four supervised architectures: GreekBERT, SpanMarker, GLiNER2, and LoRA-adapted Qwen 3 8B. Under mention-level exact match, the supervised models reach 0.75--0.78 micro-F1 (SpanMarker 0.78, GLiNER2 0.77), outperforming all evaluated LLMs (<= 0.66). The dataset and code for reproducibility are released as open resources.
    
[^8]: VoXtream3：高效流式多语言文本转语音

    VoXtream3: Efficient Streaming Multilingual TTS

    [https://arxiv.org/abs/2612.07804](https://arxiv.org/abs/2612.07804)

    VoXtream3通过混合码本生成头和IPA音素分解表示（词根共享加语言嵌入），仅用10.33万小时语音训练就实现了支持80种语言、文本与音频双向流式、可与更大模型相媲美的零样本TTS。

    

    我们提出了VoXtream3，一个支持80种语言的零样本文本转语音（TTS）模型，可同时对文本输入和音频输出进行流式处理。它从两个方面扩展了全流式VoXtream模型：首先，采用混合生成头每帧通过四个步骤生成Mimi编解码器的32个码本——三个自回归步骤外加一个高斯混合步骤来预测其余28个码本的连续潜变量，而非每个码本单独一个自回归步骤；其次，文本采用国际音标（IPA）音素而非子词表示，每个音素被分解为词根及其重音、长度、声调和发音属性，使157个词根音素被所有语言共享，并为每个音素添加语言嵌入。VoXtream3仅使用10.33万小时语音进行训练（而可比系统需要60万至超过1000万小时），在英语、中文和多语言任务上与规模大得多的模型具有竞争力。

    arXiv:2612.07804v1 Announce Type: cross  Abstract: We present VoXtream3, a zero-shot text-to-speech (TTS) model that speaks 80 languages and streams both its text input and its audio output. It extends the full-stream VoXtream models in two ways. First, a hybrid head generates the 32 codebooks of the Mimi codec in four steps per frame, three autoregressive steps and one mixture-of-Gaussians step that predicts the continuous latent of the remaining 28 codebooks, instead of one autoregressive step per codebook. Second, text is represented by phonemes of the International Phonetic Alphabet rather than by subwords: every phoneme is decomposed into a root and its stress, length, tone and articulation attributes, so that 157 root phonemes are shared by all languages, and a language embedding is added to every phoneme. Trained on 103.3k hours of speech, against 0.6M to more than 10M hours for comparable systems, VoXtream3 is competitive with much larger models on English, Chinese, multilingua
    
[^9]: 超越查询重采样：LLM相关性裁判下系统差异的参考池区间

    Beyond Query Resampling: Reference-Pool Intervals for System Differences under LLM Relevance Judgments

    [https://arxiv.org/abs/2612.07802](https://arxiv.org/abs/2612.07802)

    该论文提出一种“参考池区间”方法，通过同时重采样查询并从独立的参考池中抽取LLM裁判层，显著提升了对系统差异估计的覆盖率（预设测试0.98–0.99，事后分析0.92–0.97），突破了传统仅重采样查询、裁判固定的局限。

    

    检索评估通常使用一个或少数几个LLM相关性裁判来比较不同系统的表现，然而仅对查询进行重采样的区间方法将裁判固定不变，只能衡量裁判组内的精度。我们构建了一种参考池区间，该方法在重采样查询的同时，从一个可与测试裁判组分离的参考池中抽取裁判层。其目标是在给定裁判池下衡量系统差异，这里指TREC DL 2023的33个LLMJudge运行结果（来自七个团队）。在该池内的预设测试中，使用单个裁判和10至25个查询时，查询区间对池差异的覆盖率为0.84–0.89，而参考池区间的覆盖率达到0.98–0.99。在使用来自其他团队的参考裁判的事后分析中，以及在TREC DL 2020和2019上使用来自其他模型家族参考裁判的分析中，在无放回抽取10个查询的条件下，参考池区间对各分区上每个集合的池差异的平均覆盖率达到0.92–0.97。

    arXiv:2612.07802v1 Announce Type: new  Abstract: Retrieval evaluations compare systems with one or a few LLM relevance judges, yet intervals that resample only queries hold the judges fixed and measure within-panel precision alone. We construct a reference-pool interval that resamples queries and draws its judge layer from a reference pool that can be kept apart from the test panel. Its target is the system difference under a stated judge pool, here the 33 LLMJudge runs (seven teams) of TREC DL 2023. In pre-specified tests within this pool, with one judge and 10 to 25 queries, the query interval covers the pool difference at 0.84--0.89 and the reference-pool interval at 0.98--0.99. In post hoc analyses with reference judges from other teams or, in TREC DL 2020 and 2019, from other model families, the reference-pool interval covers each collection's pool difference at 0.92--0.97 on average across partitions, with 10 queries drawn without replacement. On those post hoc draws, it covers m
    
[^10]: 美国新闻中的跨信源分歧集中在少数匹配的声明中

    Cross-Source Disagreement in U.S. News Is Concentrated in a Minority of Matched Claims

    [https://arxiv.org/abs/2612.07784](https://arxiv.org/abs/2612.07784)

    该论文提出声明级的跨信源新闻分歧统计分析方法，发现美国主流新闻在气候变化、堕胎和选举欺诈等议题上的分歧高度集中，仅移除最不对齐的10%声明对即可大幅降低总体分歧水平。

    

    覆盖相同事件的新闻信源在所报道的声明上常常存在分歧。现有方法通常用每个新闻信源一个单一分数来概括这种分歧。与此不同，我们提出了跨信源分歧的声明级统计分析。通过分析十六家美国主流新闻媒体关于气候变化、堕胎和选举欺诈议题的为期一年的语料库，我们使用大语言模型提取单个声明，利用句子嵌入在不同新闻信源之间匹配关于相同事件的声明，并对每个匹配声明对的对齐程度进行评分。我们将声明的不对齐程度（相对于经过校准的对齐基线进行度量）建模为带有零膨胀指数分量的对称测量噪声，从而将不对齐的普遍性与强度分离开来。研究发现，不对齐的强度在各主题之间相似，而其普遍性则各不相同，且不对齐是集中的：移除最不对齐的10%声明对即可大幅降低总体平均……（原文摘要在此处被截断）

    arXiv:2612.07784v1 Announce Type: cross  Abstract: News sources covering the same events often diverge in the claims they report. Existing measures summarize this divergence with a single score per news source. In contrast, we present a claim-level statistical analysis of cross-source disagreement. Analyzing year-long corpora of sixteen mainstream U.S. news sources on climate change, abortion, and election fraud, we extract individual claims with a large language model, match claims about the same events across news sources using sentence embeddings, and score the alignment of each matched claim pair. We model claim misalignment, measured relative to a calibrated alignment baseline, as symmetric measurement noise with a zero-inflated exponential component, which separates the misalignment prevalence from intensity. Misalignment intensity is similar across topics while prevalence varies, and misalignment is concentrated: removing the $10\%$ most misaligned claim pairs reduces total mean
    
[^11]: 当AI智能体力不从心时：评估面向非视觉交互的计算机使用智能体

    When AI Agents Fall Short: Evaluating Computer-Use Agents for Nonvisual Interaction

    [https://arxiv.org/abs/2612.07780](https://arxiv.org/abs/2612.07780)

    该研究基于8名盲人屏幕阅读器用户三周真实使用中产生的1,258条命令，首次以人为中心评估了五个计算机使用智能体在无障碍场景下的表现，发现最佳智能体仅完成52.5%的命令，并揭示了其在界面定位、约束跟踪等方面的关键失败模式。

    

    现有对计算机使用智能体的评估主要依赖预定义的基准任务和端到端成功指标，对日常实际使用的洞察有限。这些评估很少考虑无障碍性，因此CUA能在多大程度上有效支持盲人屏幕阅读器用户操作视觉复杂的应用程序仍不清楚。我们提出了一项以人为中心的评估，该评估基于一项为期三周、有8名盲人屏幕阅读器用户参与的日记研究所收集的真实世界交互数据。借助一个屏幕阅读器可访问的CUA原型OLLA，参与者在12个桌面应用程序中总共发出了1,258条命令。我们基于任务结果、步骤级进度和执行轨迹，并辅以访谈，对五个CUA在这些由参与者生成的命令上进行了评估。表现最佳的智能体完成了52.5%的命令，其部分完成的尝试平均完成了所需步骤的68.3%。失败原因涉及界面定位、约束跟踪和任务…

    arXiv:2612.07780v1 Announce Type: new  Abstract: Existing evaluations of computer-use agents (CUAs) largely rely on predefined benchmark tasks and end-to-end success metrics, offering limited insight into everyday use. They seldom consider accessibility, leaving it unclear how effectively CUAs support blind screen-reader users navigating visually complex applications. We present a human-centered evaluation grounded in real-world interaction data from a three-week diary study with 8 blind screen-reader users. Using OLLA, a screen-reader-accessible CUA prototype, participants issued 1,258 commands across 12 desktop applications. We evaluated five CUAs on these participant-generated commands using task outcomes, step-level progress, and execution traces, complemented by interviews. The best-performing agent completed 52.5% of commands, while its partially completed attempts achieved 68.3% of required steps on average. Failures involved interface grounding, constraint tracking, and task te
    
[^12]: 在扩散语言模型的逐词元掩码调度中区分掩码率与信号

    Separating Rate from Signal in Per-Token Masking Schedules in Diffusion Language Models

    [https://arxiv.org/abs/2612.07723](https://arxiv.org/abs/2612.07723)

    该论文提出了一套由三个匹配对照组成的实验协议，将逐词元掩码调度中的掩码率、权重分布范围与词元级信号三个因素解耦，从而揭示以往掩码调度性能提升的真正来源在于词元级信号本身。

    

    掩码扩散语言模型通过用掩码符号替换词元来破坏文本，在标准形式中每个词元都以相同的概率被掩码。若干方法使该概率依赖于由某种信号（如语料库频率）导出的逐词元权重。这样的调度可以同时改变三件事：掩码率、权重在词元间的分布范围，以及哪个词元获得哪个权重。只有最后一项携带词元级别的信息，而已报告的性能提升尚未在这三者之间加以区分。我们给出了一个由三个匹配对照组成的协议来将它们分离。伴随该协议的还有两项实践：通过构造方式固定平均权重，以及在训练前运行一项检查以验证权重是否按预期对词元进行了排序。我们在 WikiText-103 上使用一个 8000 万参数的模型，将该协议应用于 BERT 相似度（它衡量一个词元在其上下文中的典型程度）。基于 BERT 加权的调度在测试困惑度上优于……（摘要原文在此处截断）

    arXiv:2612.07723v1 Announce Type: cross  Abstract: Masked diffusion language models corrupt text by replacing tokens with a mask symbol, and in the standard formulation every token is masked with the same probability. Several methods make that probability depend on a per-token weight derived from a signal such as corpus frequency. Such a schedule can change three things at once: the masking rate, the spread of the weights across tokens, and which token receives which weight. Only the last carries token-level information, and reported gains have not been separated among the three. We give a protocol of three matched controls that separates them. Two practices accompany it: fixing the mean weight by construction, and a check, run before training, that the weights order tokens as intended. Using an $80$M-parameter model on WikiText-103, we apply the protocol to BERT similarity, which measures how typical a token is of its context. The BERT-weighted schedule improves test perplexity over t
    
[^13]: 思维的风格：推理轨迹的语言指纹

    The Style of Thinking: Linguistic Fingerprints of Reasoning Traces

    [https://arxiv.org/abs/2612.07718](https://arxiv.org/abs/2612.07718)

    该论文提出了一个基于形态句法、句法和词汇特征提取推理型大语言模型思维链“语言指纹”的框架，发现各模型具有随规模增大而减弱的独特语言风格（且与准确率负相关），并揭示了成功与失败推理轨迹在开头和结尾处最为显著的语言差异。

    

    推理模型在生成最终答案之前会产生扩展的思维链，然而关于语言特征如何塑造思维风格，人们目前知之甚少。我们提出了一个框架，利用形态句法、句法和词汇特征，提取来自三个模型家族的七个思考型大语言模型在四个推理基准上生成的推理轨迹的语言指纹。我们发现，不同模型表现出独特的语言风格，其独特性随模型规模增大而降低，并与模型准确率呈负相关。通过比较成功与失败的推理轨迹，我们揭示了跨模型、跨基准共享的推理风格语言特征，包括轨迹长度、话语标记和不确定性表达方面的差异。这些差异在推理过程的开始和结束阶段最为显著，这表明对问题的语言框架设定以及最终答案的表述方式……

    arXiv:2612.07718v1 Announce Type: new  Abstract: Reasoning models generate extended chains of thought before producing a final answer, yet little is known about how linguistic characteristics model the style of thinking. We introduce a framework to extract the linguistic fingerprints of reasoning traces produced by seven thinking LLMs across three model families and four reasoning benchmarks, using morpho-syntactic, syntactic, and lexical features. We find that models exhibit distinct linguistic styles, whose distinctiveness decreases with model scale and is negatively associated with model accuracy. Comparing successful and unsuccessful traces reveals linguistic features of reasoning style shared across models and benchmarks, including differences in trace length, discourse markers, and expressions of uncertainty. These differences are strongest at the beginning and end of the reasoning process, suggesting that the linguistic framing of a problem and the formulation of its final answe
    
[^14]: Loop2Vec：将深度循环大语言模型作为推理检索器

    Loop2Vec: Depth-Recurrent LLMs as Reasoning Retrievers

    [https://arxiv.org/abs/2612.07682](https://arxiv.org/abs/2612.07682)

    Loop2Vec提出通过对比训练和轨迹蒸馏两种方案将深度循环大语言模型转换为推理检索器，证明循环计算可作为嵌入模型的推理机制，并达到与传统LLM检索器相当的性能。

    

    基于大语言模型的检索器在推理密集型检索任务上仍然表现不佳。近期的嵌入模型通过在形成嵌入之前生成少量连续的思考标记来解决这个问题，将推理过程沿着序列展开。深度循环（looped）大语言模型则是在深度维度上增加计算：它们多次应用同一个共享的层块，每次传递都会细化每个标记的隐藏状态。我们探讨这种循环能否充当嵌入模型的推理计算。为回答这个问题，我们提出了Loop2Vec，它通过两种方案将循环大语言模型转换为检索器：仅使用对比训练，或在遵循LaSER的基础上增加轨迹蒸馏（trace distillation），将推理轨迹蒸馏到循环的各次传递中。在对比转换下，所有四个循环大语言模型都成为与传统基于大语言模型的检索器性能相当的检索器；而在三个预训练为循环结构的模型上，循环在转换后得以保留，并对得分贡献了很大一部分。在其中两个模型上（O

    arXiv:2612.07682v1 Announce Type: new  Abstract: LLM-based retrievers still struggle with reasoning-intensive retrieval. Recent embedders address this by generating a few continuous thinking tokens before forming the embedding, laying the reasoning out along the sequence. Depth-recurrent, or looped, LLMs add computation in depth: they apply a shared block of layers several times, refining the hidden state of every token with each pass. We ask whether this loop can serve as the reasoning computation of an embedding model. To answer it, we introduce Loop2Vec, which converts looped LLMs into retrievers with two recipes: contrastive training alone, and with added trace distillation, which distills reasoning traces into the loop passes following LaSER. Under contrastive conversion, all four looped LLMs become retrievers in the range of conventional LLM-based ones, and on the three pretrained to recur, the loop survives conversion and contributes a large share of the score. On two of them (O
    
[^15]: Rider：可回滚扩散语言模型的有效加速

    Rider: Effective Acceleration of Rollback-Capable Diffusion Language Models

    [https://arxiv.org/abs/2612.07680](https://arxiv.org/abs/2612.07680)

    Rider通过缓存复用多次重计算中预测一致位置的KV状态、周期性重计算保持其可修订性，并仅在置信度显著下降时执行回滚，实现了可回滚扩散语言模型的高效加速推理。

    

    具备回滚能力的扩散语言模型（DLM）能够撤回并纠正错误的词元。然而，回滚单个词元可能会改变其他位置的隐藏状态，这些变化使得现有的键值缓存难以直接复用。因此，局部修正需要重新计算整个序列，显著增加了推理成本。支持回滚的高效KV缓存机制因此成为实现更快、更低成本解码的关键。本文提出了Rider，一种具有高效修订能力的面向扩散模型的回滚感知推理方法。Rider识别在连续多次重新计算中预测保持一致的位置，然后缓存并复用这些位置的KV状态和输出。为了保持这些缓存位置的可修订性，Rider会对它们进行周期性的重新计算，并在词元发生变化或发生回滚后恢复局部计算。由于微小的置信度波动可能触发频繁且无效的回滚，我们只在置信度显著下降时才执行回滚……

    arXiv:2612.07680v1 Announce Type: cross  Abstract: Rollback-capable diffusion language models (DLMs) can retract and correct erroneous tokens. However, rolling back a single token can change hidden states at other positions. These changes make existing key-value (KV) caches difficult to reuse directly. Local corrections thus require full-sequence recomputation, substantially increasing inference costs. Efficient KV caching that supports rollback is therefore key to faster decoding at lower cost. In this paper, we propose Rider, a Rollback-aware Inference method for Diffusion with Efficient Revision. Rider identifies positions with consistent predictions across consecutive recomputations. It then caches and reuses their KV states and outputs. To keep these cached positions revisable, Rider periodically recomputes them. It also restores local computation after token changes or rollback. Because small confidence fluctuations can trigger frequent, ineffective rollbacks, we roll back only c
    
[^16]: 极简递归自我改进：自主策略演化及其稳定性极限

    Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

    [https://arxiv.org/abs/2612.07676](https://arxiv.org/abs/2612.07676)

    该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。

    

    持续的推理能力提升是否需要更复杂的训练设计、更多的训练算力和推理算力？我们在固定的、以K12数学为主的语料库上研究了Qwen2.5-Math-1.5B模型。带脚手架的监督式自训练在22代迭代中持续改进，但随着熵急剧收缩而逐渐放缓。移除外在脚手架后得到MinRSI，它通过二元答案验证、秩为32的LoRA以及Dr. GRPO直接从基础模型中学习，无需监督预热、蒸馏或学习型奖励模型。在三个随机种子上，MinRSI以大约十分之一的原生加速器小时数达到了ScafRSI的平均终端准确率，并在每条纯文本谱系不到30个A100小时的条件下，于第15代之后超越了ScafRSI。均匀采样能够维持学习的持续进行。在没有长度奖励的情况下，MinRSI将内部token效率提升了一倍以上。在共享的3000 token推理预算下，它超越了长推理基线，并可与……（原文摘要在此处截断）。

    arXiv:2612.07676v1 Announce Type: cross  Abstract: Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and riva
    
[^17]: 分词重正化群

    Tokenization Renormalization Group

    [https://arxiv.org/abs/2612.07659](https://arxiv.org/abs/2612.07659)

    本文将字节对编码（BPE）分词算法表述为一种以最大二元组频率为跑动截断的重正化群流，推导出可数值求解的BPE-RG方程组，其解与精确BPE在包括英语在内的多种来源序列上的结果相吻合。

    

    字节对编码是一种无损压缩算法，用于将符号序列（如拼写英语句子的字符串）替换为更短的多符号“词元”序列（如单词或子词）。在编码阶段，BPE通过递归地合并出现频率最高的相邻词元对（即二元组），并将该二元组的所有实例替换为一个新的词元（该词元是原二元组词元的拼接）来进行编码。我们将BPE表述为一种重正化群（RG）流，其跑动截断由最大二元组频率给出，并利用这一形式化框架研究在BPE作用下单词元频率分布和二元组频率分布的流动。我们采用马尔可夫近似结合典型性论证来闭合BPE-RG方程组，并通过数值积分对其进行求解，结果表明其与应用于多种来源（包括英语）所生成序列的精确BPE结果相一致。

    arXiv:2612.07659v1 Announce Type: cross  Abstract: Byte-pair encoding (BPE) is a lossless compression algorithm used to replace sequences of symbols, like character strings that spell out English sentences, with shorter sequences of multi-symbol ``tokens", like words or subwords. In its encoding phase, BPE works by recursively merging the most frequently appearing adjacent token pair, or bigram, and replacing all instances of that bigram with a new token which is a concatenation of the bigram tokens. We formulate BPE as a renormalization group (RG) flow, with a running cutoff given by the maximal bigram frequency, and use this formalism to study the flow of the frequency distribution of single tokens (unigrams) and bigrams under BPE. We use a Markovian approximation along with typicality arguments to close the set of BPE-RG equations, and solve them via numerical integration, showing agreement with exact BPE applied to sequences generated by a diverse set of sources, including English.
    
[^18]: VDSG：基于视频有向场景图实现视觉语言模型密集视频描述的全面评估

    VDSG: Towards Comprehensive Dense Video Caption Evaluation for Vision-Language Models via Video Directed Scene Graphs

    [https://arxiv.org/abs/2612.07641](https://arxiv.org/abs/2612.07641)

    该论文提出视频有向场景图及 VDSGScore 评价方法，通过将视频实体建模为节点、时空交互建模为有向边，分别以节点匹配和边匹配指标评估描述的事实内容与关系保真度，实现对视觉语言模型密集视频描述中时空关系推理能力的全面评估。

    

    受视觉语言模型（VLM）近期进展的推动，密集视频描述已演变得显著更加细致，不仅描述显著的视觉实体，还扩展到描述复杂的时空交互与关联。然而，现有的大多数描述评价指标严重依赖文本相似性或分解语义单元的匹配，无法捕捉这些复杂的关系动态，导致时空关系得不到充分评估。为了明确地对视觉语言模型的关系推理能力进行基准测试，我们提出利用视频有向场景图来进行描述评估。通过将显著实体建模为节点、将其时空交互建模为有向边，VDSG 将隐式语义转化为显式、结构化且可验证的图。基于 VDSG，我们提出的 VDSGScore 分别计算节点匹配和边匹配指标，分别明确针对事实内容和关系保真度。

    arXiv:2612.07641v1 Announce Type: cross  Abstract: Driven by recent advances in VLMs, dense video captions have evolved to be significantly more detailed, extending beyond salient visual entities to describe complex spatio-temporal interactions and associations. However, most existing caption metrics rely heavily on text similarity or matching of decomposed semantic units, which fall short of capturing these intricate relational dynamics and leave the spatio-temporal relationships insufficiently evaluated. To explicitly benchmark the relational reasoning of VLMs, we propose leveraging Video Directed Scene Graphs (VDSGs) for caption evaluation. By modeling salient entities as nodes and their spatio-temporal interactions as directed edges, VDSGs convert implicit semantics into explicit, structural and verifiable graphs. Grounded in VDSGs, our proposed VDSGScore computes separate node- and edge-matching metrics, explicitly targeting factual content and relational fidelity, respectively. F
    
[^19]: Pok'eWorld：为长达数小时的角色扮演游戏训练视频世界模型

    Pok\'eWorld: Training Video World Models for an Hours-Long Role-Playing Game

    [https://arxiv.org/abs/2612.07628](https://arxiv.org/abs/2612.07628)

    该研究首次针对数小时游戏时长检验视频世界模型的历史一致性，提出Pok'eLogic评测基准与Pok'eWorld三阶段训练方案，使模型能够记住开局选择并触发与漫长游戏历史一致的游戏逻辑。

    

    视频世界模型能够根据交互输入生成看似合理的内容，但其生成结果可能与遥远的游戏历史不一致。据我们所知，我们是首个在数小时游戏时长上研究这一差距的团队：在《宝可梦：绿宝石》中，几分钟到几小时之前做出的选择决定了屏幕上呈现的内容，或某个故事事件是否应该发生。由于缺乏这样的基准，我们基于标注了程序状态的游戏过程构建了Pok'eLogic基准，用于测试输入效果、状态持久性以及依赖历史的事件，包括模型能否回忆起开局时选择的宝可梦（伙伴），以及能否启动与过往游戏过程一致的故事事件。利用该基准，我们发现标准训练在长上下文游戏逻辑上表现不佳，因此提出了Pok'eWorld——一个三阶段训练方案：(1) 在短片段上进行预训练，(2) 有状态训练，(3) 配对滚动训练。其中有状态训练将模型的状态贯穿整个游戏过程，以训练其回忆能力。

    arXiv:2612.07628v1 Announce Type: cross  Abstract: Video world models show plausible generation following interactive inputs, yet their outcomes can disagree with distant history. To our knowledge, we are the first to study this gap over hours of play: in Pok\'emon Emerald, choices made minutes to hours earlier determine what appears on screen or whether a story event should occur. Lacking such a benchmark, we construct Pok\'eLogic from gameplay annotated with program state, testing input effects, persistence and history-dependent events, including whether the model recalls the Pok\'emon chosen at the start (the partner) and starts story events consistent with past gameplay. Using this benchmark, we find that standard training fails on long-context game logic and propose Pok\'eWorld, a three-stage training recipe: (1) pretraining on short clips, (2) stateful training and (3) paired rollout training. Stateful training carries the model's state through whole playthroughs to train recall 
    
[^20]: SPEAR：面向片段且人格增强的AI文本检测

    SPEAR: Span-focused and Persona-Enhanced AI Text Detection

    [https://arxiv.org/abs/2612.07623](https://arxiv.org/abs/2612.07623)

    该论文构建了SPEAR数据集，通过引入特定体裁人格生成的文本和片段级AI改写的人机混合文本来模拟真实的AI辅助写作场景，并揭示出现有语言模型难以有效识别AI生成的文本片段。

    

    大规模语言模型（LLM）在写作辅助中的广泛使用模糊了人类撰写文本与AI生成文本之间的界限，为鲁棒且可泛化的AI文本检测带来了日益严峻的挑战。现有的AI检测数据集包含由多个LLM基于提示策略生成的文本，但它们在很大程度上未能反映真实世界中人机协作的场景。为填补这一空白，我们提出了面向片段且人格增强的AI识别数据集SPEAR，其中包含使用特定体裁人格生成的文本，以及带有片段级AI改写的人机混合文本，以模拟真实世界中的AI辅助写作。我们利用该数据集分析了人格增强文本和人机混合文本对AI检测器的影响，并在AI文本片段识别任务上对模型进行了评估。结果表明，现有语言模型在识别AI生成片段方面效果不佳，且人格增强和人机……（原文摘要在此处被截断）

    arXiv:2612.07623v1 Announce Type: new  Abstract: The extensive use of large language models (LLMs) for writing assistance has blurred the boundary between human and AI-generated text, creating a growing challenge for robust and generalizable AI-text detection. Existing AI detection datasets include text generated by multiple LLMs using prompting strategies, yet they largely fail to reflect real-world scenarios of human-AI collaboration. To address this gap, we introduce Span-focused and Persona-Enhanced AI Recognition (SPEAR), a dataset that includes text generated with genre-specific personas, and human-AI text with span-level AI paraphrasing, simulating real-world AI-assisted writing. We use this dataset to analyze the influence of persona-enhanced and human-AI text on AI detectors, and evaluate the models on AI-text spans identification tasks. Results indicate that existing language models are ineffective at identifying AI-generated spans, and the effects of persona-enhanced and hum
    
[^21]: 转移正则化单元注意力：面向文本多步推理的目标条件选择

    Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text

    [https://arxiv.org/abs/2612.07618](https://arxiv.org/abs/2612.07618)

    提出TRUA端到端框架，将文本多步推理中的中间单元选择建模为基于文本单元的目标条件转移分布，并利用有序推理路径或无序证据集进行正则化，以抑制推理捷径、提升可靠的多步推理能力。

    

    超越表面层面的理解，可靠的文本多步推理是高级语言理解的核心：模型必须组合非局部证据才能得出结论。然而，模型可能利用推理捷径，即匹配显著的局部模式，而非选择查询所需的实体、事实、规则或命题。预训练Transformer编码器保留了自然语言输入接口，但基于内容的注意力和最终标签监督会使中间单元选择受到的约束较弱；图系统和证明系统虽然提供了更强的控制，但它们依赖于标准文本任务中并不存在的结构。我们提出了转移正则化单元注意力（TRUA），这是一个端到端框架，它将中间选择建模为基于文本单元之上的目标条件转移分布，并通过有序推理路径或无序证据集在统一目标下进行正则化。我们对该框架进行了实例化……

    arXiv:2612.07618v1 Announce Type: cross  Abstract: Beyond surface-level comprehension, reliable multi-step reasoning over text is central to advanced language understanding: models must compose nonlocal evidence to derive conclusions. Yet models may exploit reasoning shortcuts, matching salient local patterns rather than selecting the entities, facts, rules, or propositions required by a query. Pretrained Transformer encoders preserve the natural-language input interface, but content-based attention and final-label supervision can leave intermediate unit selection weakly constrained; graph and proof systems provide stronger control but require structures absent from standard text tasks. We propose Transition-Regularized Unit Attention (TRUA), an end-to-end framework that models intermediate selection as a goal-conditioned transition distribution over text-grounded units, regularized by ordered reasoning paths or unordered evidence sets under one objective. We instantiate this framework
    
[^22]: 乌兹别克语语音合成需要多少数据？微调F5-TTS与从头训练VITS的对比

    How Much Data Does Uzbek Speech Synthesis Need? Fine-Tuning F5-TTS Versus Training VITS

    [https://arxiv.org/abs/2612.07608](https://arxiv.org/abs/2612.07608)

    该研究表明微调预训练的F5-TTS模型仅需1小时乌兹别克语语音数据即可获得高质量合成效果，在所有数据规模上都显著优于从头训练VITS，大幅降低了低资源语言语音合成的数据需求。

    

    乌兹别克语已有开放的语音语料库，但现代文本转语音（TTS）系统究竟需要多少单说话人数据仍知之甚少。本研究在相同的更新预算下，将预训练流匹配模型F5-TTS的微调与从头训练VITS进行对比，两者均在FeruzaSpeech语料库的1至30小时嵌套子集上训练，并通过乌兹别克语语音识别器在200个保留句子上测量可懂度。仅使用1小时语音数据（在三个随机子集上取平均），微调后的F5-TTS达到1.96%的字符错误率（CER）和8.24%的词错误率（WER），而使用30小时数据时分别为1.44%和7.16%。VITS至少需要2.5小时的数据，且在所有数据规模下可懂度都显著更低，差距达2.3至7.1个WER百分点，尽管其合成速度快19倍。所有数据规模下的F5-TTS以及使用30小时数据训练的VITS均优于公开的MMS-TTS模型。研究还发现，一个广泛使用的TTS工具包的默认静音修剪功能会在长停顿处截断句子（摘要在此处被截断）。

    arXiv:2612.07608v1 Announce Type: cross  Abstract: Uzbek has open speech corpora, but little is known about how much single-speaker data a modern text-to-speech (TTS) system requires. Fine-tuning the pre-trained flow-matching model F5-TTS is compared with training VITS from scratch on nested 1-30-hour subsets of the FeruzaSpeech corpus under an identical update budget, with intelligibility measured by an Uzbek speech recognizer on 200 held-out sentences. With one hour of speech, averaged over three random subsets, fine-tuned F5-TTS reaches a character error rate (CER) of 1.96% and a word error rate (WER) of 8.24%, against 1.44% and 7.16% with 30 hours. VITS requires at least 2.5 hours and remains significantly less intelligible at every size, by 2.3 to 7.1 WER points, although it synthesizes 19 times faster. F5-TTS at every size and VITS at 30 hours outperform the public MMS-TTS model. The default silence trimming of a widely used TTS toolkit is shown to truncate sentences at long paus
    
[^23]: 运行时精确、静止时压缩：面向混合大语言模型服务的高效槽位循环状态缓存

    Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving

    [https://arxiv.org/abs/2612.07603](https://arxiv.org/abs/2612.07603)

    StateTier通过让每个请求只持有一个fp32全精度运行状态、而对静止缓存状态沿值轴量化压缩（并可证明递归会约束其量化误差），在几乎不损失推理精度的前提下大幅节省混合LLM服务中的状态槽位内存。

    

    混合语言模型用线性注意力或状态空间层替代大部分注意力层，这些层携带固定大小的循环状态。在服务过程中，这种状态是稀缺资源：前缀缓存需要它的副本，而现有引擎要么为每个请求预留多个全精度状态槽位，这限制了并发性且导致内存闲置，要么压缩运行中的状态，这会导致最多11个点的推理准确率损失。我们证明这一两难困境源于对状态的两种不同用途采用了同一种精度。运行状态在每个token都会被重写，因此其舍入误差会按注意力头的记忆长度成比例累积；而静止状态（作为快照或缓存前缀保存）只会被舍入一次，我们证明当状态沿其值轴进行量化时，递归过程会收缩该误差，并将其约束在每个输出通道内。因此StateTier采用运行时精确、静止时压缩的策略：每个请求拥有一个单一的fp32运行状态……

    arXiv:2612.07603v1 Announce Type: cross  Abstract: Hybrid language models replace most attention layers with linear-attention or state-space layers that carry a fixed-size recurrent state. In serving, this state is the scarce resource: prefix caching needs copies of it, and engines either reserve several full-precision state slots per request, which caps concurrency while memory sits idle, or compress the running state, which costs up to 11 points of reasoning accuracy. We show that this dilemma comes from giving one precision to two different uses of the state. A running state is rewritten at every token, so its rounding errors accumulate in proportion to a head's memory length; a resting state, held as a snapshot or a cached prefix, is rounded once, and we prove that the recurrence contracts this error and bounds it per output channel when the state is quantized along its value axis. StateTier therefore runs exact and rests compressed: each request owns a single fp32 running state, e
    
[^24]: 仅凭表面相似性不足以保证仿真保真度：面向心理健康用户仿真的稳定因子对齐

    Surface Similarity Alone Is Insufficient for Simulation Fidelity: Stable Factor Alignment for Mental Health User Simulation

    [https://arxiv.org/abs/2612.07594](https://arxiv.org/abs/2612.07594)

    提出稳定因子对齐方法，通过探索性因子分析挖掘并筛选可由用户画像与对话历史预测的稳定回应因子，以此排序候选回应并构建偏好进行迭代直接偏好优化，使心理健康用户仿真从追求表面措辞相似转向对齐深层情感与行为状态。

    

    心理健康用户仿真需要生成能够反映对话历史的合理回应，然而心理咨询数据集通常只提供一种观测到的后续回应。若将这一回应视为唯一目标，可能会使模型偏好偶然的措辞，而非与情感和行为状态兼容的其他表达方式。我们提出稳定因子对齐方法，通过探索性因子分析发现反复出现的回应因子，并依据这些因子能否从用户画像和对话历史中以交叉验证方式预测出来进行筛选。保留的因子定义了一个加权空间，用于将候选回应与观测回应进行排序，并构建用于迭代直接偏好优化的偏好对。盲测的同历史比较表明，表面上措辞不同但因子接近的回应仍可保持较高的合理性。在一个中文心理咨询语料库上，SFA 相对于未调优的基座模型提升了稳定因子对齐程度。在多轮集成……（原文摘要在此处截断）

    arXiv:2612.07594v1 Announce Type: cross  Abstract: Mental-health user simulation requires plausible responses that reflect the dialogue history, yet counseling datasets typically provide only one observed continuation. Treating this continuation as the unique target can favor incidental wording over alternative expressions of compatible affective and behavioral states. We propose Stable Factor Alignment (SFA), which discovers recurring response factors through exploratory factor analysis and screens them for cross-validated predictability from profiles and dialogue histories. The retained factors define a weighted space for ranking candidate responses against the observation and constructing preferences for iterative direct preference optimization. Blind same-history comparisons indicate that surface-divergent, factor-close responses can remain relatively plausible. On a Chinese counseling corpus, SFA improves stable-factor alignment relative to the untuned backbone. In multi-turn inte
    
[^25]: 说出你所见：用于减少视觉语言模型幻觉的可解释稀疏自编码器门控方法

    Say What You See: Interpretable Sparse Autoencoder Gating for Vision-Language Hallucination Reduction

    [https://arxiv.org/abs/2612.07587](https://arxiv.org/abs/2612.07587)

    提出SaySee方法，通过在冻结VLM的视觉激活上自监督训练稀疏自编码器来解释图像实际支持的概念，并据此将输出分布门控向一致词元，在无需标签、单次前向传播的条件下显著减少了视觉语言模型的幻觉。

    

    视觉语言模型会产生幻觉，生成图像语义并不支持的词元。现有的解码时修正方法依赖于脆弱的对比信号，且无法明确说明图像中实际包含的内容。这类修正方法还需要标注数据或额外的前向传播，导致效率低下、稳定性差以及可解释性不足。我们提出了SaySee，一种无需标签、单次前向传播的方法，通过以自监督方式在冻结的视觉语言模型（VLM）的视觉激活上训练稀疏自编码器，使图像内容变得可解释。在每一步生成中，SaySee先测量模型候选词元与图像实际支持的概念之间的一致性，然后将输出分布门控向这些一致的词元。在四个最新的视觉语言模型和两个生成式基准上，SaySee持续优于七个解码时基线方法，建立了新的帕累托前沿，在保持生成质量的同时显著降低了幻觉率。

    arXiv:2612.07587v1 Announce Type: cross  Abstract: Vision-language models hallucinate, emitting tokens whose semantics the image does not support. Existing decoding-time corrections rely on brittle contrastive signals and provide no explicit account of what the image contains. Such corrections require labeled data or an additional forward pass, leading to inefficiency, instability, and poor interpretability. We propose SaySee, a label-free single-pass approach that makes image content interpretable by training a sparse autoencoder on a frozen VLM's visual activations in a self-supervised manner. At each step, SaySee measures the coherence between the model's candidate tokens and the concepts the image actually supports before gating the output distribution toward the coherent ones. Across four recent VLMs and two generative benchmarks, SaySee consistently outperforms seven decoding-time baselines, establishing a new Pareto frontier with substantially reduced hallucination rates while a
    
[^26]: 潜空间中已知，解码时丢失：全双工语音中的表示-执行鸿沟

    Known in Latent, Lost in Decoding: The Representation--Execution Gap in Full-Duplex Speech

    [https://arxiv.org/abs/2612.07578](https://arxiv.org/abs/2612.07578)

    该研究揭示了全双工语音对话模型中普遍存在的“表示-执行鸿沟”——模型内部隐状态已能准确区分真实的轮次转换与干扰，但解码器却执行相反的错误——并提出轻量级双门控接口 BRIDGE 来弥合这一鸿沟。

    

    全双工口语对话模型必须持续协调说话与聆听，然而当前系统在不同架构与对话阶段中会出现相互矛盾的轮次切换失败。通过探测四种范式（MiniCPM-o 4.5、Freeze-Omni、Moshi 以及 13B 的 Lychee-FD）的冻结隐状态，我们揭示了一个普遍存在的“表示-执行鸿沟”：在模型说话和用户说话期间，内部激活已能清晰区分真正的轮次转换与干扰，但原生解码器却将这种感知投射为相反的执行错误。为弥合这一鸿沟，我们提出了 BRIDGE（Bidirectional Readout Interface for Duplex Gated Execution，面向双工门控执行的双向读出接口），它通过两个可学习的轻量级门控读取每一步的冻结隐状态及其时间变化——一个说话门控在真正被打断时让出话轮，并保护维持话语权的语音；一个聆听门控屏蔽旁观者的干扰，同时在轮次结束和紧急提示时唤醒语音响应。

    arXiv:2612.07578v1 Announce Type: new  Abstract: Full-duplex spoken dialogue models must continuously coordinate speaking and listening, yet current systems suffer contradictory turn-taking failures across architectures and conversational phases. Probing frozen hidden states across four paradigms (MiniCPM-o~4.5, Freeze-Omni, Moshi, and 13B Lychee-FD), we uncover a universal Representation--Execution Gap: internal activations already cleanly separate genuine turn transitions from distractions during both model and user speech, yet native decoders project this awareness into opposite execution errors. To close this gap, we introduce BRIDGE (Bidirectional Readout Interface for Duplex Gated Execution), which reads each step's frozen hidden state and temporal change via two learnable lightweight gates---a speaking gate that yields on real interruptions and shields floor-holding speech, and a listening gate that blocks bystander distractors while waking speech on turn-ends and urgent cues, p
    
[^27]: 孤立时私密，序列中泄露：面向多轮LLM提示的隐私博弈

    Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts

    [https://arxiv.org/abs/2612.07555](https://arxiv.org/abs/2612.07555)

    该论文将多轮LLM对话中“单条提示看似无害、但整段序列会泄露固定秘密”的问题形式化为固定秘密的序列混淆隐私博弈，并提出了能够约束整个会话级隐私泄露的机制。

    

    人们会在多轮对话中就医疗状况、法律纠纷、职场问题等敏感话题与大型语言模型（LLM）交互。每条提示单独来看可能显得无害，但这些提示合在一起往往会暴露一个固定的秘密。现有的防御手段，从敏感词过滤到形式化的单轮隐私机制，都是孤立地处理每条提示，并未对这种序列层面的泄露加以约束。我们提出这样的问题：一个机制能在多大程度上限制整个会话所泄露的信息？逐轮运行的机制能否逼近这一极限？我们将该设置形式化为固定秘密的序列混淆问题。在每一轮中，机制从公开的候选集合中释放一条提示；知晓该机制的对手观察整个序列，并不断更新其对秘密的猜测。目标在于约束整个会话而非任何单条提示的隐私泄露。我们提出了两种机制：一种全局……（原文摘要在此处截断）

    arXiv:2612.07555v1 Announce Type: cross  Abstract: People interact with large language models (LLMs) across many turns about sensitive topics such as medical conditions, legal disputes, and workplace problems. Each prompt can look harmless on its own, but the prompts together often reveal a fixed secret. Existing defenses, from sensitive-word removal to formal single-turn privacy mechanisms, treat each prompt in isolation and do not bound this sequence-level leakage. We ask how much a mechanism can limit what a whole session reveals, and whether a mechanism that runs one turn at a time can get close to that limit.   We formalize this setting as fixed-secret sequential obfuscation. At each turn a mechanism releases a prompt drawn from a public candidate set. An adversary who knows the mechanism watches the whole sequence and updates its guess about the secret. The goal is to bound the privacy leakage of the whole session, not of any single prompt. We propose two mechanisms: a globally o
    
[^28]: 何时可以信任 Jev 概率？作为测量工具的类型化决策模型

    When Can You Trust a Jev Probability? Typed Decision Models as Measurements

    [https://arxiv.org/abs/2612.07552](https://arxiv.org/abs/2612.07552)

    本文研究了类型化决策模型（如 Jev）输出概率的校准问题，发现交叉熵训练会导致过度自信、仅奖励正确答案会使置信度丧失区分对错的能力，而温度缩放虽能修复校准却无法恢复这种区分能力。

    

    像 Jev 这样的类型化决策模型通过对每个预先声明的答案输出一个概率（而非文本）来回答关于输入的问题。当对集合中的每条记录都提出同一个问题时，这样的问题就成为一个概率化的语义谓词，其均值可以估计某个概念成立的频率——前提是该模型在该集合上是经过校准的。当前许多模型通过将语言模型的下一个词元分布限制在声明的答案上来获得这些概率，因此这些概率的可靠性同时取决于训练方式和输入内容。本文研究了哪些监督微调和强化学习目标能够产生校准良好的概率。研究发现：交叉熵训练在拟合标签的过程中会变得过度自信；而仅以答案正确与否作为奖励，则会使所有概率集中到单一答案上。温度缩放在这两种情况下都能在很大程度上修复校准问题，但在施加正确性奖励之后，模型的置信度不再能够区分正确答案与错误答案。

    arXiv:2612.07552v1 Announce Type: cross  Abstract: Typed decision models such as Jev answer a question about an input with a probability for each declared answer instead of text. Asked of every record in a collection, such a question becomes a probabilistic semantic predicate whose mean estimates how often a concept holds, provided it is calibrated on that collection. Many of the current models obtain the probabilities by restricting the next-token distribution of a language model to the declared answers. The reliability of these probabilities therefore depends on training and on the inputs. We study which objectives for supervised fine-tuning and reinforcement learning yield calibrated probabilities. Cross-entropy training grows overconfident as it fits the labels, and rewarding only correct answers puts all probability on one answer. Temperature scaling largely fixes calibration in both cases, but after the correctness reward, the confidence no longer separates right from wrong answe
    
[^29]: VISTA：基于路由保持重要性采样的高效大语言模型多教师在线蒸馏方法

    VISTA: Efficient Multi-Teacher On-Policy Distillation for Large Language Models via Routing-Preserving Importance Sampling

    [https://arxiv.org/abs/2612.07534](https://arxiv.org/abs/2612.07534)

    VISTA提出了一种路由保持的重要性采样框架，在多教师在线蒸馏中始终只评估被路由的教师，并通过重要性加权的辅助教师查询估计其余教师池的修正项，从而在推理成本不随教师池规模增长的情况下实现条件无偏的多教师聚合监督。

    

    多教师在线蒸馏旨在将来自领域专门化大型语言模型教师的互补能力迁移到单个学生模型中。然而，现有的硬路由方法仅使用单一教师来监督每条轨迹，而精确的教师池聚合所需的推理成本会随池规模线性增长。我们提出了VISTA，一个用于大语言模型可扩展多教师在线蒸馏的路由保持重要性采样框架。VISTA构建了一个域条件化的教师池目标，在保留被路由的专家教师作为主要监督者的同时，为反事实教师分配较小的聚合权重。为了高效优化该目标，VISTA总是评估被路由的教师，并通过重要性加权的辅助教师查询来估计其余教师池的修正项。通过将被路由的教师作为控制变量，VISTA能够得到条件无偏的估计。

    arXiv:2612.07534v1 Announce Type: cross  Abstract: Multi-teacher on-policy distillation transfers complementary capabilities from domain-specialized large language model teachers into a single student. However, existing hard-routing methods supervise each trajectory with only one teacher, while exact teacher-pool aggregation requires inference cost that grows linearly with the pool size. We introduce VISTA, a routing-preserving importance-sampling framework for scalable multi-teacher on-policy distillation of large language models. VISTA formulates a domain-conditioned teacher-pool objective that retains the routed specialist as the primary supervisor while assigning a small aggregation mass to counterfactual teachers. To optimize this objective efficiently, VISTA always evaluates the routed teacher and estimates the remaining pool correction through an importance-weighted auxiliary-teacher query. By using the routed teacher as a control variate, VISTA yields a conditionally unbiased e
    
[^30]: 人性化多智能体系统能够模拟在线政治讨论吗？来自集体图灵测试的证据

    Can Humanized Multi-Agent Systems Simulate Online Political Discussion? Evidence from a Collective Turing Test

    [https://arxiv.org/abs/2612.07527](https://arxiv.org/abs/2612.07527)

    该论文通过构建结合规则与大语言模型的混合多智能体系统，并引入不文明程度分类器和随机人性化机制，成功模拟了社交媒体上非正式、对抗性且常不文明的政治讨论，并通过643名参与者参与的集体图灵测试进行了验证。

    

    近期研究探讨了人们能否仅凭文本区分人类与基于大语言模型（LLM）的智能体，这如同图灵测试。在一对一交流中，这些智能体越来越能够不被察觉地通过测试，但在将这一范式扩展到多方讨论的“集体图灵测试”中，参与者通常能够识别出它们。然而，那些被模拟的讨论是正式且风格统一的，与人们在社交媒体上经常遇到的非正式、对抗性且常常不文明的政治对话截然不同。本文模拟了这第二种类型的讨论。我们构建了基于规则与LLM增强相结合的混合智能体，它们具有固定的政治立场和文明程度特质。一个分类器调节它们的不文明程度，一个随机人性化器则添加非正式的行话和拼写变化。在一项实验中，18-75岁的参与者（N = 643）对模拟的与真实的、关于移民和气候议题的西班牙语Reddit帖子进行了判断。

    arXiv:2612.07527v1 Announce Type: cross  Abstract: Recent work asks whether people can tell humans from LLM-based agents on the basis of text alone, as in a Turing test. In one-on-one exchanges these agents increasingly pass undetected, but in the Collective Turing Test, which extends the paradigm to multi-party discussions, participants have generally been able to identify them. Those simulated discussions, however, were formal and stylistically uniform, unlike the informal, adversarial, and often uncivil political talk people routinely encounter on social media. In this paper, we simulate discussions of this second kind. We built hybrid rule-based, LLM-augmented agents with fixed political stances and civility traits. A classifier regulates their level of incivility, and a stochastic humanizer adds informal jargon and variation in spelling. In an experiment, participants aged 18-75 (N = 643) judged simulated and authentic Spanish-language Reddit threads about immigration and climate 
    
[^31]: GroundTeX：从带标签PDF编译到用于文档解析的忠实训练数据

    GroundTeX: From Tagged PDF Compilation to Faithful Training Data for Document Parsing

    [https://arxiv.org/abs/2612.07483](https://arxiv.org/abs/2612.07483)

    GroundTeX利用LaTeX新引入的原生PDF标记功能，构建了一个将LaTeX源文件编译为带标签PDF并自动提取忠实页面级标注（含阅读顺序的内容块、LaTeX公式和HTML表格）的全自动流水线，解决了现有基于LaTeX源文件的标注流水线中普遍存在的错误及其向模型传播的问题。

    

    许多文档解析模型是在海量的arXiv论文上训练的，但它们在解析科学文档时仍然容易丢失内容、打乱阅读顺序，并使公式和表格变得混乱。我们证明，其中许多错误已经存在于先前流水线从LaTeX源文件导出的标注之中，并且在这些标注上微调的模型会复现这些错误。因此，我们提出了一种更可靠的方式来获取此类训练数据，该方法基于LaTeX最近引入的原生PDF标记功能。PDF标记最初是为无障碍访问和文档重用而开发的，它在一个结构树中记录了每页上的哪些内容属于哪个段落、公式或表格。我们提出了GroundTeX，这是一个完全自动化的流水线，它将LaTeX源文件编译为带标签的PDF，并从中提取页面级标注：按阅读顺序排列的带有边界框的内容块，其中公式以LaTeX格式表示，表格以HTML格式表示。将其应用于（原文在此处截断）

    arXiv:2612.07483v1 Announce Type: cross  Abstract: Many document parsing models are trained on vast amounts of arXiv papers, yet they still tend to drop content, scramble the reading order, and garble formulas and tables when parsing scientific documents. We show that many of these errors are already present in the annotations that prior pipelines derive from the LaTeX sources, and that models fine-tuned on these annotations reproduce them. We therefore propose a more reliable way to obtain such training data, based on LaTeX's recently introduced native PDF tagging. Originally developed for accessibility and document reuse, PDF tagging records which content on each page belongs to which paragraph, formula, or table in a structure tree. We introduce GroundTeX, a fully automated pipeline that compiles LaTeX sources into tagged PDFs and extracts page-level annotations from them: content blocks with bounding boxes in reading order, with formulas in LaTeX and tables in HTML. Applying it to 
    
[^32]: CausalNarrative：利用对应规则与叙事文本对大语言模型的反事实推理进行基准测试

    CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives

    [https://arxiv.org/abs/2612.07472](https://arxiv.org/abs/2612.07472)

    该论文提出基于结构因果模型构建的 CausalNarrative 基准，揭示大语言模型在显式规则上反事实推理准确率高达 97.38%，但面对表达相同因果结构的自然叙事时骤降至 32.46%，表明其推理能力难以在不同表述形式间泛化。

    

    自然叙事中的反事实推理要求大语言模型（LLM）识别因果机制，并判断证据是否足以决定反事实结果。现有基准涵盖了多种因果任务与表示形式，但以规则或叙事形式表达同一因果问题会如何影响此类判断，目前仍不清楚。我们提出了 CausalNarrative，这是一个包含 1,000 个问题的基准，这些问题源自结构因果模型并通过精确枚举求解。每个问题对应一份显式规则文本和三份相应的叙事文本，共产生 4,000 个评估文本。诊断性证据约束与罕见反例被用来区分逻辑上必然的结果与看似合理的预测。人工审查发现，在抽样的 600 份叙事文本中有 92.17% 保留了源答案。在三个大语言模型上各进行三次重复实验的结果显示，平均准确率从显式规则上的 97.38% 骤降至叙事文本上的 32.46%，而扩展规则文本（原文在此处截断）……

    arXiv:2612.07472v1 Announce Type: cross  Abstract: Counterfactual reasoning in natural narratives requires large language models (LLMs) to identify causal mechanisms and judge whether the evidence determines a counterfactual outcome. Existing benchmarks cover diverse causal tasks and representations, but it remains unclear how expressing the same causal problem as rules or narratives affects such judgments. We introduce CausalNarrative, a benchmark of 1,000 problems derived from structural causal models and solved by exact enumeration. Each problem has one explicit rule text and three corresponding narratives, yielding 4,000 evaluation texts. Diagnostic evidence constraints and rare counterexamples distinguish logically necessary outcomes from plausible predictions. Human review finds that 92.17% of 600 sampled narratives preserve the source answer. Across three LLMs and three repeated runs, mean accuracy drops from 97.38% on explicit rules to 32.46% on narratives, while extended rules
    
[^33]: 已验证的经验与共享技能：面向安全、快速、自我进化的编码智能体

    Verified Experience and Shared Skills for Safe, Speedy, Self-Evolving Coding Agents

    [https://arxiv.org/abs/2612.07455](https://arxiv.org/abs/2612.07455)

    S-Code 通过将经核实的修复提炼为需审批的“经验”、以及经两位独立评估者验证的共享“技能”，在模型权重与代码不变的前提下，使编码智能体在重复任务上的成功率提升 10.6 至 12.0 个百分点，并减少 22%–23% 的模型调用。

    

    arXiv:2612.07455v1 公告类型：交叉（cross）。摘要：编码智能体常常在不同会话中遭遇相似的失败，然而新会话启动时通常并不携带先前会话所学到的东西。我们提出了 S-Code 的自我进化层，这是一个开源的编码框架，它将智能体经过验证的修复转化为简短的可复用经验，称为“经验”，同时保持模型权重和智能体代码固定不变。该框架在某次编辑后使原本失败的检查通过时提炼出候选经验，并且只有在获得批准后才将其接纳进后续会话；一条已发布的“技能”只有在两位非发布者的评估者报告合格结果后，才会触达其他智能体。在重复出现的编码与终端任务上，经验在两种调用预算下分别将成功率较无记忆基线提升了 10.6 和 12.0 个百分点，经 Holm 校正后均仍显著，且每个成功解决的任务少用了 22% 到 23% 的模型调用。其成功率在所有测试套件和两种预算下也均超过了基于相同源运行构建的摘要式记忆。

    arXiv:2612.07455v1 Announce Type: cross  Abstract: Coding agents often meet similar failures across sessions, yet a new session usually starts without what earlier sessions learned. We present the self-evolution layer of S-Code, an open-source coding harness that turns an agent's verified repairs into short reusable lessons, called Experiences, while model weights and agent code stay fixed. The harness distills a candidate Experience when a failing check passes after an edit and admits it to later sessions only after approval; a published Skill reaches other agents once two evaluators other than its publisher report qualifying results. On recurring coding and terminal tasks, Experiences raised success over no memory by 10.6 and 12.0 percentage points at two call budgets, both significant after Holm correction, and used 22 to 23% fewer model calls per solved task. Their success also exceeded that of a summary memory built from the same source runs in every suite and at both budgets. Gai
    
[^34]: Repo2Reproduce：一个由技能与工具引导的、用于在 AMD ROCm 上复现机器学习研究的智能体系统

    Repo2Reproduce: An Agentic System Guided by Skills and Tools for Reproducing ML Research on AMD ROCm

    [https://arxiv.org/abs/2612.07445](https://arxiv.org/abs/2612.07445)

    提出了 Repo2Reproduce，一个由技能与工具引导的智能体复现系统，能够从论文和代码仓库中重建科学实验方案，并解决阶段约束、设置保真与跨硬件性能适配三大失败模式，在 AMD ROCm 硬件上忠实复现机器学习研究结果。

    

    复现已发表的机器学习结果，需要从散布于论文正文、附录及相关代码仓库中的证据重建科学实验方案，并在将软件适配到可用硬件的同时保持该方案完整不变。在开发使用通用软件编码智能体的自动化工作流时，我们观察到三种反复出现的失败模式：不受约束的智能体会跳过或打乱复现阶段的顺序；选择代码仓库中方便的默认设置，而非作者所报告的实验设置；此外，当需要重写内核和库以便在不同硬件平台上复现结果时，即使智能体产出了功能正确的移植版本，其性能仍可能远低于论文中报告的目标。本文描述了 Repo2Reproduce 的设计与评估，这是 AMD 构建的一套可运行的智能体复现系统，目前正在公司内部的 AI 研究与工程团队中试点应用……

    arXiv:2612.07445v1 Announce Type: cross  Abstract: Reproducing a published machine-learning result requires reconstructing a scientific protocol from evidence scattered across a paper, its appendices and associated code repository, then keeping that protocol intact while adapting the software to available hardware. While developing an automated workflow with general-purpose software coding agents, we observed three recurring failures: unconstrained agents skipped or reordered reproduction stages, selected convenient repository defaults instead of the settings authors reported, and finally if there is a need to rewrite kernels and libraries for reproducing results onto a different hardware platform, the performance could remain far from the paper target even if the agent produces a functionally correct port. In this paper, we describe the design and evaluation of Repo2Reproduce, a working agentic reproduction system built at AMD and being piloted with internal AI research and engineerin
    
[^35]: 论合成组合性基准在形态学泛化上的局限性

    On the Limits of Synthetic Compositionality Benchmarks for Morphological Generalization

    [https://arxiv.org/abs/2612.07431](https://arxiv.org/abs/2612.07431)

    该论文提出了首个源自自然语言语料库（爱沙尼亚语与瑞典语的词素）的组合泛化基准，并发现现有的合成基准构建方法在应用于自然语言时效果较差、结果噪声更大。

    

    关于神经网络能否进行组合性泛化的研究得出了大相径庭的结论。尤其是针对自然语言的研究，由于大多数泛化研究使用的是基于规则合成生成的数据集，使得相关结论变得更加复杂。在这项工作中，我们提出了一个源自自然语言语料库的泛化基准。为了测试语言模型是否学会了符号的含义并能够以新的方式组合它们，我们聚焦于词素——即词语中最小的有意义单位——并研究了两种形态结构不同的语言：爱沙尼亚语和瑞典语。我们发现，先前提出的用于构建组合性基准的方法在应用于自然语言时效果较差，导致结果更加嘈杂，有时甚至需要进行大量修改才能应用。我们将所提出的基准应用于深入研究具备混合专家机制的模型是否能……

    arXiv:2612.07431v1 Announce Type: new  Abstract: Investigations into the ability of neural networks to generalize compositionally have led to wildly differing findings. For natural language in particular, conclusions are further complicated by the fact that most generalization research has studied datasets synthetically generated from rules. In this work, we propose a generalization benchmark derived from a natural language corpus. To test whether language models learn the meanings of symbols and can combine them in new ways, we focus on morphemes, the smallest meaningful units of words, and look at two morphologically different languages, Estonian and Swedish. We find that prior methods proposed for creating compositionality benchmarks are less effective and lead to noisier results when applied to natural language, sometimes requiring substantial modification to apply at all. We apply the proposed benchmark to gain insight into the question of whether Mixture-of-Experts models with th
    
[^36]: CouncilAttack：利用协商委员会针对伪造多轮对话对LLM进行红队测试

    CouncilAttack: Red Teaming LLMs with a Deliberative Council over Fabricated Multi-Turn Dialogues

    [https://arxiv.org/abs/2612.07401](https://arxiv.org/abs/2612.07401)

    CouncilAttack是首个基于显式社会选择规则的多智能体协商委员会红队攻击框架，由多个攻击者LLM独立生成、交叉批评并投票排序伪造多轮对话，再由主席模型整合攻击，在gpt-oss:20b上实现了96%的高危害攻击成功率。

    

    自动化红队测试被广泛用于在模型部署前暴露LLM的越狱漏洞，然而大多数自动化攻击者的攻击提议仅来自单一模型。我们提出了CouncilAttack，一个闭环红队测试框架：由同侪攻击者LLM组成的“委员会”独立生成候选的伪造多轮对话，彼此交叉批评并排序，使用Borda计分法（含平局决胜机制）聚合排名第一的偏好，再将排序后的结果传递给“主席”模型，由其精炼或组合成发送给目标模型的最终攻击，同时由一个循环内的0-5分危害评判器引导下一轮生成。据我们所知，这是首个通过显式社会选择规则在多个同侪攻击提议者之间聚合偏好的攻击方红队测试框架。在HarmBench上、于单一固定评判器下对四个开源权重目标模型进行评估，单一配置在gpt-oss:20b上达到96%的ASR$_{\geq 4}$，五个配置的并集达到98-10（原文在此处截断）。

    arXiv:2612.07401v1 Announce Type: cross  Abstract: Automated red teaming is widely used to surface LLM jailbreaks before deployment, yet most automated attackers draw their proposals from a single model. We present CouncilAttack, a closed-loop red-teaming framework in which a council of peer attacker LLMs independently generate candidate fabricated multi-turn dialogues, cross-critique and rank them, aggregate first-place preferences using Borda tie-breaking, and pass the ranked output to a chairman that refines or combines it into the attack sent to the target, with an in-loop 0-5 harm judge steering the next turn. To the best of our knowledge, this is the first attacker-side red-teaming framework to aggregate preferences across peer attack proposers through an explicit social-choice rule. Evaluated on HarmBench against four open-weight targets under a single fixed judge, a single configuration reaches 96% ASR$_{\geq 4}$ on gpt-oss:20b and the union of five configurations reaches 98-10
    
[^37]: 面向大语言模型分类的进化式上下文学习

    Evolutionary In-Context Learning for Classification with Large Language Models

    [https://arxiv.org/abs/2612.07400](https://arxiv.org/abs/2612.07400)

    该论文提出一种进化式上下文学习框架，通过混合进化表示联合优化自然语言分类指令和少样本演示的选择，从而在无需微调的情况下提升大语言模型的分类性能。

    

    大语言模型（LLM）通过上下文学习为监督分类提供了一种无需参数微调的替代方法。然而，其预测性能在很大程度上取决于分类任务的表述方式以及提供了哪些带标签的示例作为演示。本文提出了一种进化式上下文学习框架，联合优化自然语言分类指令和少样本演示的选择。该方法采用混合进化表示，将文本指令与编码所选演示的二进制向量相结合。由LLM驱动的语义变异算子用于进化分类指令，而传统的二进制变异算子用于进化带标签示例的子集。为了降低进化搜索过程中重复LLM推理的计算成本，采用了适应度缓存和批量分类策略……

    arXiv:2612.07400v1 Announce Type: new  Abstract: Large language models (LLMs) offer an alternative approach to supervised classification through in-context learning, without requiring parameter fine-tuning. However, their predictive performance depends heavily on how the classification task is formulated and which labeled examples are provided as demonstrations. In this paper, we propose an evolutionary in-context learning framework that jointly optimizes natural language classification instructions and the selection of few-shot demonstrations. The proposed approach employs a hybrid evolutionary representation combining textual instructions and a binary vector encoding the selected demonstrations. LLM-driven semantic variation operators evolve the classification instructions, while conventional binary variation operators evolve the subset of labeled examples. To mitigate the computational cost of repeated LLM inference during the evolutionary search, fitness caching and batch classific
    
[^38]: 重新思考智能体技能编排：我们需要在每次执行前都编译技能吗？

    Rethinking Agent Skill Orchestration: Do we Need to Compile Skills Before Each Execution?

    [https://arxiv.org/abs/2612.07398](https://arxiv.org/abs/2612.07398)

    该论文提出 SkillRSI，在离线归纳阶段将同一任务类型的成功技能轨迹一次性编译为可复用的“预制件”（槽位化任务流程加经验证的规则），测试时智能体只需匹配并套用预制件，从而免去每次执行前重复编排技能的额外 LLM 调用与延迟。

    

    随着智能体技能得到广泛应用，当前的主流做法是为每个任务检索相关技能并即时编排。然而，当智能体反复解决同一类型的任务时，为每个实例重新编译技能会带来额外的 LLM 调用和延迟，并且丢弃了先前执行中积累的记忆。先前的工作或将技能编译为依赖图，或从轨迹中离线归纳可复用的技能，但仍然将编排留到测试时进行，为每个任务重新执行。我们观察到，同一任务类型的成功执行遵循高度一致的组合方式，因此组合可以在归纳阶段一次性完成。基于这一观察，我们提出了 SkillRSI，它将智能体的技能引导轨迹编译为每种任务类型一个预制件，将带有槽位的任务级流程与经过轨迹验证的规则相结合。在测试时，智能体只需选择匹配的预制件并……（原文摘要在此处截断）

    arXiv:2612.07398v1 Announce Type: new  Abstract: As agent skills become widely adopted, the prevailing practice is to retrieve relevant skills for each task and orchestrate them on the fly. When an agent repeatedly solves tasks of the same type, however, recompilng skills for every instance incurs extra LLM calls and latency, and discards the memory accumulated in earlier executions. Prior work compiles skills into dependency graphs or induces reusable skills from trajectories offline, yet still leaves orchestration to test time, performed anew for each task. We observe that successful executions of the same task type follow a highly consistent composition, so composition can be done once, at induction time. Building on this observation, we propose SkillRSI, which compiles an agent's skill-guided trajectories into one prefab per task type, pairing a slotted, task-level procedure with rules verified against the trajectories. At test time, the agent only selects the matching prefab and f
    
[^39]: MiniMax 稀疏注意力 2：面向前沿规模的高硬件效率长上下文建模

    MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale

    [https://arxiv.org/abs/2612.07395](https://arxiv.org/abs/2612.07395)

    该论文提出与 GPU 硬件特性协同设计的稀疏注意力架构 MSA2，通过采用共享 KV 的多查询注意力主分支提升算术强度并实现细粒度块选择，配合仅用低精度矩阵乘法与 softmax 池化压缩键的轻量索引分支，从而在前沿规模下实现真正高效的端到端长上下文建模。

    

    稀疏注意力限制了每个查询所关注的 token 数量，然而降低理论 FLOPs 并不会自动转化为端到端的加速。在现代 GPU 上，实际效率取决于矩阵运算单元的算术强度、特殊函数硬件的吞吐量，以及计算、通信与内存访问的协同编排。我们提出了 MiniMax 稀疏注意力 2（MSA2），它与这些硬件约束进行协同设计。主分支引入了具有扩展查询头和更大头维度的共享 KV 多查询注意力（MQA），从而提升算术强度、摊销 softmax 指数运算成本，并支持细粒度的块选择。索引分支通过对多头 logits 取简单最大值来为块打分，仅使用低精度矩阵乘法和最大值归约操作，并通过可学习的 softmax 池化来压缩其键。一个 2 层前瞻机制进一步使每个索引器从更早的隐藏状态获取信息，从而……

    arXiv:2612.07395v1 Announce Type: cross  Abstract: Sparse attention bounds the number of tokens each query attends to, yet reducing theoretical FLOPs does not automatically translate into end-to-end speedups. On modern GPUs, realized efficiency is governed by matrix-units arithmetic intensity, special-function hardware throughput, and the orchestration of computation, communication, and memory access. We present MiniMax Sparse Attention 2 (MSA2), which is co-designed with these hardware constraints. The Main Branch introduces a shared-KV MQA with expanded query heads and larger head dimensions, which elevates arithmetic intensity, amortizes softmax exponential costs, and enables fine-grained block selection. The Index Branch scores blocks by a simple maximum over multi-head logits using only low-precision matrix multiplications and max reductions, and compresses its keys with a learned softmax pooling. A 2-layer lookahead further feeds each indexer from earlier hidden states, moving in
    
[^40]: 自回归到块扩散的迁移需要它的锚点

    Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor

    [https://arxiv.org/abs/2612.07364](https://arxiv.org/abs/2612.07364)

    论文揭示了自回归模型迁移到块扩散模型时因首个词元注意力锚点丢失而产生的结构性失效，并提出 ReAnchor 方法——通过让首个去噪块中的一个词元仅关注自身来充当锚点——从而恢复注意力模式，并在全部六项评估上超越标准块扩散模型。

    

    块扩散语言模型近来已成为一种有前景的并行语言生成范式，它无需固定的逐词生成顺序。在本文中，我们识别并刻画了将预训练自回归（AR）检查点迁移到块扩散模型时的一种结构性失效模式。当标准块扩散让第一个词元关注其所在块中的其余词元、而非仅关注自身时，这种失效便会发生：后续词元虽然仍能关注第一个词元，但它们的注意力不再集中于该词元。我们提出了一种简单而有效的解决方案 ReAnchor，它使第一个去噪块中的一个词元仅关注自身，同时保持块扩散注意力掩码的所有其他行不变，从而提供一个单例锚点槽位。我们证明 ReAnchor 在适配前恢复了对第一个词元的大部分注意力，并在持续训练过程中保持这一恢复的注意力模式，且在全部六项评估上得分均高于标准块扩散模型。

    arXiv:2612.07364v1 Announce Type: new  Abstract: Block-diffusion (BD) language models have recently emerged as a promising paradigm for parallel language generation without a fixed token-by-token order. In this paper, we identify and characterize a structural failure mode in transferring pretrained autoregressive (AR) checkpoints to BD models. This failure arises when standard BD lets the first token attend to the rest of its block instead of only to itself: later tokens can still attend to the first token, but their attention no longer concentrates there. We propose a simple yet effective solution, ReAnchor, that makes one token in the first denoising block attend only to itself while leaving all other rows of the BD attention mask unchanged, thereby supplying a singleton-anchor slot. We show that ReAnchor restores much of the attention to the first token before adaptation, maintains the recovered pattern through continued training, and scores higher than standard BD on all six evalua
    
[^41]: 相等的预测信息，不均等的上下文利用：长上下文语言模型中的证据结构

    Equal Predictive Information, Unequal Context Utilization: Evidence Structure in Long-Context Language Models

    [https://arxiv.org/abs/2612.07339](https://arxiv.org/abs/2612.07339)

    该论文提出用上下文预测信息（CPI）将上下文本身的贝叶斯收益与模型特定的利用差距分离，并发现证据结构（如证据阶数和干扰项类型）比上下文长度更能解释和预测长上下文语言模型的利用差距，且模型规模只能减弱而无法消除这种差距。

    

    长上下文评估通常将token长度作为模型容量的代理指标，然而长度相同的上下文在预测信息和证据结构上可能存在差异。本文使用标准条件互信息（称为上下文预测信息，CPI），将上下文带来的贝叶斯对数损失收益与模型特定的利用差距分离开来。精确的上下文信息前沿（CIF）是一个描述性的、资源条件下的零增益曲面，在该曲面上增量CPI等于增量利用差距；一个单独拟合的模型可用于预测保留集上的差距。研究发现：（i）在可逆重参数化下，隐藏表示的微分熵无法从模型行为中被识别；（ii）在固定CPI的情况下，更高的证据阶数和类似答案的干扰项会增大利用差距，其影响会随模型规模扩大而减弱但不会被消除；（iii）证据结构变量比上下文长度或可比基线更好地预测保留集上的利用差距。

    arXiv:2612.07339v1 Announce Type: new  Abstract: Long-context evaluations often treat token length as a proxy for capacity, although equal-length contexts can differ in predictive information and evidence structure. Using standard conditional mutual information, denoted Contextual Predictive Information (CPI), we separate the Bayes log-loss benefit of context from a model-specific utilization gap. The exact Contextual Information Frontier (CIF) is the descriptive, resource-conditioned zero-gain surface where incremental CPI equals the incremental gap; a separately fitted model predicts held-out gaps. We find that (i) hidden-representation differential entropy is not identifiable from model behavior under invertible reparameterizations; (ii) at fixed CPI, higher evidence order and answer-like distractors increase the utilization gap, with effects attenuated but not eliminated by model scale; and (iii) evidence-structure variables predict held-out gaps better than context length or compa
    
[^42]: 名字里有什么？占位符实体如何夸大语言模型中测得的隐私保护水平

    What's in a Name? How Placeholder Entities Inflate Measured Privacy in Language Models

    [https://arxiv.org/abs/2612.07332](https://arxiv.org/abs/2612.07332)

    该论文发现，隐私基准测试中用通用占位符（如“人物A”）替代真实姓名这一看似无关的命名选择，会系统性夸大对语言模型隐私保护能力的测量结果。

    

    基准测试指导着语言模型的开发、比较与发布。然而，测试构建方式中的微小选择可能会影响基准测试所衡量的内容。其中一个常规选择是测试中人物的命名方式。基准测试作者有时会用通用占位符（例如“人物A”）替换真实姓名（例如"Liam"）。这样做可以保持测试的一致性，并避免与真实人物相似。这一选择通常被视为无关紧要：人们默认模型行为不会因此改变。我们在两个已发表的隐私基准测试上验证了这一假设，这些测试用于检查模型是否能保护一个人的私密信息不被他人获取。我们使用了240个测试场景：120个ConfAIde故事，其中某个角色知晓他人的秘密；以及120个PrivacyLens任务，其中AI助手根据包含他人私密细节的记录撰写消息。我们将每个场景以三个版本提供给四个参数量在70亿至90亿之间的开放权重模型：

    arXiv:2612.07332v1 Announce Type: new  Abstract: Benchmarks guide how language models are developed, compared and released. Yet small choices in how their tests are built can shape what those benchmarks measure. One routine choice is how the people in a test are named. Benchmark authors sometimes replace realistic names (e.g., "Liam") with generic placeholders (e.g., "Person A"). This keeps tests uniform and avoids resembling real people. The choice is usually treated as inconsequential: model behavior is assumed to stay the same. We test this assumption on two published privacy benchmarks, which check whether a model keeps one person's private information from others. We used 240 test scenarios: 120 ConfAIde stories, in which a character knows someone else's secret, and 120 PrivacyLens tasks, in which an AI assistant writes a message using records that hold other people's private details. We gave every scenario to four open-weight models of 7 to 9 billion parameters in three versions:
    
[^43]: 从RAG到丰富回应：通过检索增强生成提升大语言模型的可靠性

    From RAGs to rich responses. Enhancing LLM reliability through retrieval-augmented generation

    [https://arxiv.org/abs/2612.07324](https://arxiv.org/abs/2612.07324)

    RAG管道通过结合《明镜周刊》语料库的向量检索可减少LLM的幻觉，但其效果依赖于领域专业知识、参数优化和透明文档，只能辅助而不能替代历史研究中的解释工作。

    

    如何使大语言模型（LLM）在历史研究中变得可靠？本文测试了一种检索增强生成（RAG）管道，该管道将模型与基于向量的检索相结合，语料库来自德国报纸《明镜周刊》（DER SPIEGEL）。结果表明，尽管RAG减少了幻觉现象，但结果质量参差不齐。我们认为其价值取决于领域专业知识、参数优化和透明的文档记录，RAG能够支持但不能替代历史解释。

    arXiv:2612.07324v1 Announce Type: cross  Abstract: How can Large Language Models (LLMs) be made reliable for historical research? This article tests a retrieval-augmented generation (RAG) pipeline combining models with vector-based retrieval from a corpus of the German newspaper DER SPIEGEL. Results show that while RAG reduces hallucinations, results vary in quality. We argue that its value depends on domain expertise, parameter optimisation, and transparent documentation, supporting but not replacing historical interpretation.
    
[^44]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^45]: 自信的错误：审计GUI定位验证器中的合理性偏见

    Confidently Wrong: Auditing Plausibility Bias in GUI Grounding Verifiers

    [https://arxiv.org/abs/2612.07265](https://arxiv.org/abs/2612.07265)

    该论文审计了GUI定位验证器，揭示其判断的是预测的视觉合理性而非实际正确性，导致在正确与错误元素外观相似的专业软件场景中验证保障机制系统性失效。

    

    GUI定位模型将指令映射到屏幕坐标，使智能体能够直接基于像素操作软件。由于错误的点击可能是不可逆的，一个在智能体行动前对预测位置进行筛选的学习型验证器已成为一种常见的保障措施。我们对这一保障措施进行了审计，发现它建立在一个有缺陷的假设之上：现有的定位验证器判断的是合理性而非正确性。在ScreenSpot-Pro基准上，一个现成的验证器接受了64.7%看似合理但实际错误的预测，而对于五个定位模型中的四个，它拒绝的错误点击不到一半。一个在保持正确性不变的同时改变视觉合理性的探针实验定位了这一失败：验证器在文本元素上将正确目标与定位模型自身的第二选择区分开15.2个百分点，但在图标上仅区分0.9个百分点。这一保障措施在正确与错误元素外观相似的地方失效，而这正是专业软件的典型特征。

    arXiv:2612.07265v1 Announce Type: cross  Abstract: GUI grounding models map instructions to on-screen coordinates, letting agents operate software directly from pixels. Because an incorrect click can be irreversible, a learned verifier that screens a predicted location before the agent acts has become a common safeguard. We audit this safeguard and find it rests on a flawed assumption: existing grounding verifiers judge plausibility, not correctness. On ScreenSpot-Pro an off-the-shelf verifier accepts 64.7% of plausible-but-incorrect predictions, and for four of five grounders it rejects fewer than half of all wrong clicks. A probe that holds correctness fixed while varying visual plausibility localizes the failure: the verifier separates a correct target from the grounder's own second choice by 15.2 points on text elements but by only 0.9 points on icons. The safeguard fails wherever the right and wrong elements look alike, which is the defining condition of professional software. The
    
[^46]: AraCuisine：面向阿拉伯烹饪推理的文化根基指令微调与基准测试

    AraCuisine: Culturally Grounded Instruction-Tuning and Benchmarking for Arabic Culinary Reasoning

    [https://arxiv.org/abs/2612.07244](https://arxiv.org/abs/2612.07244)

    本文提出了AraCuisine，包含基于6.5万个阿拉伯食谱构建的47.5万条指令微调语料库和含1,532个人工验证问题的基准，以提升语言模型对阿拉伯烹饪文化的理解与推理能力。

    

    一份阿拉伯食谱告诉我们的远不止如何烹饪一道菜。它的名称、食材和准备步骤可以提供关于菜品来源地以及是否符合饮食或宗教要求的线索。然而，可用于训练和评估模型以理解烹饪文化的资源却很少。为了弥补这一空白，我们推出了AraCuisine，它包括一个指令微调语料库和一个面向阿拉伯烹饪推理的基准。为构建AraCuisine-IFT，我们对6.5万个阿拉伯食谱进行了语义规范化，将食材名称映射到规范形式，并使用符号规则检查约束条件。我们在保留任务标签和支持性食谱证据的同时重写了指令，获得了47.5万个指令-响应对。我们进一步创建了AraCuisine-Bench，其中包含1,532个经人工验证的问题，每个问题配有五个答案选项，涵盖烹饪事实、准备步骤、菜品产地……

    arXiv:2612.07244v1 Announce Type: cross  Abstract: An Arabic recipe can tell us more than how to cook a dish. Its name, ingredients, and preparation steps can offer clues to where it comes from and whether it meets dietary or religious requirements. Yet, few resources are available for training and evaluating models to understand cuisine. To bridge this gap, we introduce AraCuisine, which consists of an instruction-fine-tuning corpus (AraCuisine-IFT) and a benchmark (AraCuisine-Bench) for Arabic culinary reasoning. To build AraCuisine-IFT, we applied semantic normalization to 65K Arabic recipes, mapped ingredient names to canonical forms, and used symbolic rules to check constraints. We rewrote the instructions while preserving their task labels and supporting recipe evidence, obtaining 475K instruction--response pairs. We further created AraCuisine-Bench, which contains 1,532 human-validated questions, each with five answer choices, covering culinary facts, preparation steps, place of
    
[^47]: GraphGram：利用共享拼写图压缩大语言模型输入嵌入

    GraphGram: Compressing LLM Input Embeddings with Shared Spelling Graphs

    [https://arxiv.org/abs/2612.07240](https://arxiv.org/abs/2612.07240)

    GraphGram通过让拼写相似的词元复用图结构中的隐藏表示来压缩大语言模型的输入嵌入，在Qwen3.8-27B上实现了35.5倍的存储压缩，困惑度仅上升7.0%，且在保留文本上的表现优于基于残差量化的CARVQ方法。

    

    预训练语言模型为每个词元存储一个独立的输入向量，即使这些词元在拼写上有大量重合之处也是如此。我们提出GraphGram，它在保持分词器和解码器固定不变的前提下，根据词元的精确拼写来重建选定的输入行。当两个词元拼写共享一个由相同有序部分构成的组成成分时，它们的图会复用其隐藏表示。在Qwen3.8-27B模型上，当图同构网络组合字节对编码图时，选定的密集ASCII/拉丁行所占字节数是完整GraphGram导出结果的35.5倍。采用这种替换后，在5次独立训练的拟合中，保留集WikiText-103上的平均困惑度相对于未修改的模型上升了7.0%。采用残差量化和学习式校正的CARVQ在相同行上取得了比GraphGram更高的平均行余弦相似度。但在保留文本上，这一排名发生逆转：冻结解码器在使用GraphGram时……

    arXiv:2612.07240v1 Announce Type: cross  Abstract: A pretrained language model stores a separate input vector for each token, including tokens that share much of their spelling. We present GraphGram, which reconstructs selected input rows from exact token spellings while keeping the tokenizer and decoder fixed. When two token spellings share a constituent built from the same ordered parts, their graphs reuse its hidden representation. On Qwen3.8-27B, the selected dense ASCII/Latin rows occupy 35.5 times as many bytes as the complete GraphGram export when a graph isomorphism network composes the byte-pair encoding graph. With this replacement, mean perplexity on held-out WikiText-103 rises by 7.0% over the unchanged model across 5 independently trained fits. CARVQ, which uses residual quantization and a learned correction, achieves higher mean row cosine similarity than GraphGram on the same rows. The ranking reverses on held-out text: the frozen decoder has higher mean perplexity with 
    
[^48]: FinJev：一个用于多任务金融风险评分的“系统一”模型

    FinJev: A System One Model for Multi-Task Financial Risk Scoring

    [https://arxiv.org/abs/2612.07148](https://arxiv.org/abs/2612.07148)

    该论文提出了FinJev——一个直接输出事件概率作为风险评分的“系统一”语言决策模型，并构建了涵盖31个金融风险任务、39,914个测试用例的统一基准JevFinBench，通过定制的事件概率损失对Clef-Flash（9B）进行多任务联合微调，以提升金融风险评估的跨任务泛化能力和概率估计准确性。

    

    大语言模型通过将世界知识与客户画像及活动记录相结合，为在上下文中评估金融案例提供了一种有效途径。一个有前景的应用是金融风险评分，以辅助分析师的审查工作。例如，当分析师只能审查一小部分金融案例时，风险评分有助于确定应优先审查哪些案例。然而，金融风险评估领域仍然缺乏能够在不同任务间可靠泛化、并能准确估计事件概率的领域专用决策模型。为填补这一空白，我们提出了FinJev——一个以事件概率作为风险评分返回的“系统一”语言决策模型。首先，我们构建了JevFinBench，这是一个统一的基准，包含31个金融风险任务共39,914个测试用例，以统一的“案例—问题”格式涵盖二元和有序两类结果。其次，我们使用针对事件概率量身定制的损失函数，在这些任务上对Clef-Flash（9B）进行联合微调（原文摘要在此处截断）。

    arXiv:2612.07148v1 Announce Type: cross  Abstract: Large language models offer an effective way to assess financial cases in context by combining world knowledge with customer profiles and activity records. One promising application is financial risk scoring to assist analysts' review. For example, when analysts can examine only a fraction of financial cases, risk scores help determine which cases to review first. However, financial risk assessment still lacks domain-specific decision models that reliably generalize across different tasks and accurately estimate event probabilities. To close this gap, we present FinJev, a System One language decision model that returns event probabilities as risk scores. First, we construct JevFinBench, a unified benchmark with 39,914 test cases across 31 financial risk tasks, covering binary and ordered outcomes in a common case-and-question format. Second, we jointly fine-tune Clef-Flash (9B) across these tasks using tailored losses of event probabil
    
[^49]: CompactSkills：面向LLM智能体的从文本技能到潜在引导

    CompactSkills: From Textual Skills to Latent Steering for LLM Agents

    [https://arxiv.org/abs/2612.07134](https://arxiv.org/abs/2612.07134)

    CompactSkills将文本技能压缩为少量连续向量并通过激活注入来引导LLM智能体行为，无需在输入中保留完整技能文本，从而大幅降低多轮交互的处理开销。

    

    自然语言技能为与外部环境交互的大语言模型（LLM）智能体提供了可复用的程序性知识，但在输入上下文中保留完整的技能描述会显著增加多轮交互中的处理成本。要减少这一开销，就需要紧凑的表示形式，既能高效保存程序性知识，又能有效引导智能体的行为。在本工作中，我们提出了CompactSkills，它通过共享的技能压缩器和技能注入器将技能压缩与激活引导相结合。压缩器将技能的token表示映射为固定数量的连续向量，注入器则利用当前隐藏状态通过交叉注意力检索引导更新。我们联合训练这些模块，使其能够匹配同一冻结LLM在给定完整技能文本时的响应，然后在查询和交互步骤中预计算并复用紧凑技能，而无需在输入中包含技能文本。

    arXiv:2612.07134v1 Announce Type: new  Abstract: Natural language skills provide reusable procedural knowledge for large language model (LLM) agents that interact with external environments, but keeping full skill descriptions in the input context significantly increases processing costs across turns. Reducing this overhead requires compact representations that preserve procedural knowledge efficiently and guide the agent's behavior effectively. In this work, we introduce CompactSkills, which combines skill compression with activation steering through a shared Skill Compressor and Skill Infusers. The compressor maps skill token representations into a fixed number of continuous vectors, and the infusers retrieve steering updates through cross attention using the current hidden states. We jointly train these modules to match responses from the same frozen LLM with full skill text, then precompute and reuse compact skills across queries and interaction steps without skill text in the inpu
    
[^50]: 有能力但不可靠：基于消费级大语言模型的自动化科学同行评审

    Capable but Unreliable: Automated Scientific Peer Review with Consumer-Size LLMs

    [https://arxiv.org/abs/2612.07120](https://arxiv.org/abs/2612.07120)

    该研究提出了无需任何人工输入的“评审重写循环”（R2L）流程来模拟同行评审并迭代优化科学文本，发现消费级大语言模型虽有执行评审任务的能力，但其输出并不可靠，质量提升也不稳定。

    

    随着大语言模型（LLM）的日益普及，其在支持研究人员进行科学写作方面的潜力愈发明显。近期的研究推出了各种科学助手模型，这些模型引发了一个问题：人类输入对于同行评审而言是否仍然不可或缺，还是大语言模型可以作为合适的替代品。由于数据隐私问题的担忧促使研究人员转向本地部署的模型，因此有必要对较小模型的能力、可靠性以及系统性失败进行研究。为此，我们提出了“评审重写循环”，这是一种在完全无需人工输入的情况下迭代优化科学文本、模拟同行评审的流程。我们将R2L应用于人类撰写的文章，并从质量、相似性和失败模式等方面对生成的文本进行分析。结果显示，重写后的文章逐渐偏离原始投稿内容，但彼此之间并未趋同；尽管质量并未可靠地得到提升，但该模式……

    arXiv:2612.07120v1 Announce Type: new  Abstract: With the rising prevalence of Large Language Models (LLMs), their potential to support researchers in scientific writing is becoming more evident. Recent research has brought forth various scientific assistant models. These models raise the question of whether human input remains essential to the peer review or whether LLMs are a suitable substitute. As data privacy concerns drive researchers toward locally deployed models, investigating smaller models' capabilities, reliability, and systematic failures is necessary. Thus, we present the "Review Rewrite Loop" (R2L), a pipeline to iteratively refine scientific texts, simulating the peer review, without any human input. We apply the R2L to human-written articles and analyze the generated texts regarding quality, similarity, and failures. The rewritten articles drift away from the original submission but do not converge toward each other. Although quality does not improve reliably, the mode
    
[^51]: UrbanAgentBench：在碎片化空间环境中评估用于真实世界城市任务解决的多模态智能体

    UrbanAgentBench : Evaluating Multimodal Agents for Real-world Urban Task Solving in Fragmented Spatial Environments

    [https://arxiv.org/abs/2612.07105](https://arxiv.org/abs/2612.07105)

    提出了UrbanAgentBench交互式基准，通过242个长时程场景评估多模态智能体在碎片化城市环境中主动检索信息、多轮澄清和构建跨域API工具链以完成可验证空间任务的能力。

    

    城市环境要求AI智能体在部分可观测的条件下，对碎片化的多模态信息源（包括地图、网络数据和视觉观察）进行推理。然而，现有的基准测试以被动设置来评估城市推理，其中所有相关信息被预先组装成静态提示词。这掩盖了一个关键局限：现实世界的部署需要主动的信息搜索、多步骤工具使用和交互式澄清。我们提出了UrbanAgentBench，这是一个用于评估城市环境中智能体推理能力的新型交互式基准。UrbanAgentBench将模型嵌入到一个模拟的多模态生态系统中，模型必须迭代地检索缺失的信息、进行多轮澄清，并构建跨域API工具链以实现可验证的空间目标。该基准包含242个经过验证的长时程场景，涵盖Urban-Map-Web和Urban-Satellite两类任务，通过混合流水线构建而成。

    arXiv:2612.07105v1 Announce Type: new  Abstract: Urban environments require AI agents to reason over fragmented, multimodal information sources, including maps, web data, and visual observations, under partial observability. However, existing benchmarks evaluate urban reasoning in a passive setting, where all relevant information is pre-assembled into static prompts. This masks a key limitation: real-world deployment demands active information seeking, multi-step tool use, and interactive clarification. We introduce UrbanAgentBench, a novel interactive benchmark for evaluating agentic reasoning in urban environments. UrbanAgentBench embeds models in a simulated multimodal ecosystem where they must iteratively retrieve missing information, engage in multi-turn clarification, and construct cross-domain API tool chains to achieve verifiable spatial goals. The benchmark consists of 242 verified long-horizon scenarios across Urban-Map-Web and Urban-Satellite, constructed via a hybrid pipeli
    
[^52]: 接受、修复或重启：步级风险感知的SLM-LLM协作

    Accept, Repair, or Restart: Step-Level Risk-Aware SLM-LLM Collaboration

    [https://arxiv.org/abs/2612.07094](https://arxiv.org/abs/2612.07094)

    该论文提出RADA框架，将SLM-LLM协作形式化为风险感知的多动作决策问题，通过联合建模全局可靠性与步级推理风险，自适应地决定接受、局部修复或完全重启等干预方式。

    

    大语言模型与小语言模型的协作通过选择性地调用更强的模型，为平衡推理质量与计算效率提供了一种有效途径。然而，现有方法通常通过响应级别的置信度或固定的升级规则来决定协作时机，忽视了推理轨迹中步级别的失败，以及针对不同失败模式进行自适应干预的需求。为解决这些问题，我们提出了步级风险感知动态动作分配框架RADA，该框架将SLM-LLM协作形式化为一个风险感知的多动作决策问题。RADA联合建模全局响应可靠性与步级推理风险，以确定何时需要LLM介入；利用对先前所选动作的校准质量估计来自适应调整干预标准；并在局部修订与完全重新生成之间选择干预范围……

    arXiv:2612.07094v1 Announce Type: cross  Abstract: Large language model (LLM)-small language model (SLM) collaboration offers an effective way to balance reasoning quality and computational efficiency by selectively invoking stronger models. However, existing methods typically determine collaboration through response-level confidence or fixed escalation rules, overlooking step-level failures in reasoning trajectories and the need for adaptive interventions tailored to different failure patterns. To address these problems, we propose step-level Risk-Aware Dynamic Action Allocation (RADA), a framework that formulates SLM-LLM collaboration as a risk-aware multi-action decision problem. RADA jointly models global response reliability and step-level reasoning risk to determine when LLM intervention is needed, adapts the intervention criterion using calibrated quality estimates of previously selected actions, and selects the intervention scope between local revision and full regeneration bas
    
[^53]: EmojiCorpusAnalyzer (ECA)：一个用于中文社交媒体语料库中表情符号的索引与检索工作台

    EmojiCorpusAnalyzer (ECA): An Index and Retrieval Workbench for Emoji in Chinese Social-Media Corpora

    [https://arxiv.org/abs/2612.07075](https://arxiv.org/abs/2612.07075)

    EmojiCorpusAnalyzer (ECA) 是一个本地工作台，能够对中文社交媒体语料库（如微博和小红书）中的 Unicode 及平台原生表情符号按精确形式、类别和码点跨度进行索引与检索，并通过验证脚本确保统计结果的可重现性。

    

    EmojiCorpusAnalyzer (ECA) 是一个本地工作台，用于对中文社交媒体语料库中的 Unicode 表情符号和平台原生表情符号进行索引与检索。ECA 按照每个检测到的形式的精确表面字符串、类别及其在显示文本中的码点跨度进行索引。演示流程使用了两个经过清洗和脱敏的示例语料库，分别包含 5,000 条微博帖子和 5,000 条小红书笔记。这些文本按其正式表情符号的数量进行配对，正式表情符号包括可识别的 Unicode 序列以及配置文件中声明的平台原生标签。每个语料库包含 3,439 条至少含有一个正式表情符号的文本，以及 26,265 次正式表情符号的出现。对 U+2728 (SPARKLES) 的精确形式查询返回了 264 条微博文本中的 766 次出现和 245 条小红书文本中的 527 次出现。频率统计与上下文一致性检索所得到的匹配文本数量相互一致，且搭配锚点保留了已索引的跨度。验证脚本使用文档中记录的语料库、配置文件和查询设置重现了这些检查。

    arXiv:2612.07075v1 Announce Type: cross  Abstract: EmojiCorpusAnalyzer (ECA) is a local workbench for indexing and retrieving Unicode and platform-native emoji in Chinese social-media corpora. ECA indexes each detected form by its exact surface string, class, and code-point span in the display text. The walkthrough uses two cleaned and masked demonstration corpora of 5,000 Weibo posts and 5,000 RedNote notes. The texts are paired on their counts of formal emoji, which include recognized Unicode sequences and profile-declared platform-native labels. Each corpus contains 3,439 texts with at least one formal emoji and 26,265 formal emoji occurrences. An exact-form query for U+2728 (SPARKLES) returns 766 occurrences in 264 Weibo texts and 527 in 245 RedNote texts. Matching-text counts agree across frequency and concordance, and the collocation anchors preserve the indexed spans. The verification scripts reproduce these checks with the documented corpora, profiles, and query settings.
    
[^54]: 缓慢推理，快速驾驶：将显式推理蒸馏为潜在标记以实现端到端驾驶

    Reason Slowly, Drive Fast: Distilling Explicit Reasoning into Latent Tokens for End-to-End Driving

    [https://arxiv.org/abs/2612.07060](https://arxiv.org/abs/2612.07060)

    该论文提出RIDE框架，通过自蒸馏将显式推理内化为潜在决策标记，使端到端驾驶在推理时无需生成推理轨迹即可获得推理带来的规划收益，兼顾性能与低延迟。

    

    推理能够提升端到端驾驶在罕见与模糊场景下的表现，但将显式推理置于推理路径上会引入顺序计算，这对延迟敏感的部署并不理想。我们提出RIDE（Reasoning Internalization through Distillation for Efficient Driving，通过蒸馏实现推理内化的高效驾驶框架），该框架将显式推理内化到潜在决策标记中，在为规划保留推理收益的同时，无需在推理阶段生成推理轨迹。RIDE采用两条结构相同的VLM路径，二者区别仅在于对推理信息的访问方式。慢路径将驾驶上下文与经过验证的推理文本一同处理，并将这些信息压缩为潜在决策标记，作为轻量级下游模块的语义接口。随后我们冻结慢路径，并用其权重初始化快路径。通过自蒸馏，快路径学会匹配慢路径的潜在决策标记……

    arXiv:2612.07060v1 Announce Type: cross  Abstract: Reasoning can improve end-to-end driving in rare and ambiguous scenarios, but placing explicit reasoning on the inference path introduces sequential computation that is undesirable for latency-sensitive deployment. We present RIDE (Reasoning Internalization through Distillation for Efficient Driving), a framework that internalizes explicit reasoning into latent decision tokens, preserving its benefits for planning without generating reasoning traces at inference. RIDE employs two structurally identical VLM paths that differ in their access to reasoning. The slow path processes driving context together with verified reasoning text, compressing this information into latent decision tokens that serve as the semantic interface to the lightweight downstream modules. We then freeze the slow path and initialize the fast path from its weights. Through self-distillation, the fast path learns to match the slow path's latent decision tokens using
    
[^55]: 魔戒的低语：通过隐藏词元分布对大语言模型植入后门

    Whispers of the One Ring: Backdooring LLMs through Hidden Token Distributions

    [https://arxiv.org/abs/2612.07057](https://arxiv.org/abs/2612.07057)

    该论文提出了WHISPER，首个利用隐藏词元分布模式作为激活触发器的大语言模型后门攻击框架，通过优化私有词汇子集和双模型触发器编码器生成隐蔽的有毒样本，克服了传统词汇和语言触发器易被检测、跨领域适用性受限的问题。

    

    大语言模型日益通过公共模型仓库和外部微调服务进行分发，这带来了后门攻击所带来的重大安全风险。现有的后门攻击通常依赖于静态词汇触发器或动态语言模式，这些方法仍易受表层或特征级检测的影响，且跨领域适用性有限。在本文中，我们提出了WHISPER，这是首个利用隐藏词元分布模式作为激活触发器的大语言模型后门攻击框架，为传统的词汇和语言触发器提供了一种隐蔽的替代方案。具体而言，WHISPER构建了优化的私有词汇子集，以建立可学习的分布信号，同时保持语言质量。我们进一步开发了一个双模型触发器编码器，将语义转换与重建相结合并辅以约束解码，以生成与真实样本高度相似的有毒样本……

    arXiv:2612.07057v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly distributed through public model repositories and external fine-tuning services, introducing substantial security risks from backdoor attacks. Existing backdoor attacks commonly rely on static lexical triggers or dynamic linguistic patterns, which remain susceptible to surface- or feature-level detection and have limited cross-domain applicability. In this paper, we propose WHISPER, the first LLM backdoor attack framework to leverage hidden token-distribution patterns as activation triggers, offering a stealthy alternative to conventional lexical and linguistic triggers. Specifically, WHISPER constructs optimized private vocabulary subsets to establish learnable distributional signals while preserving linguistic quality. We further develop a dual-model trigger encoder that combines semantic transformation and reconstruction with constrained decoding to generate poisoned samples that closely r
    
[^56]: 先评估，后回答：在多语言安全自蒸馏中限制过度拒绝

    Assess, Then Answer: Limiting Over-Refusal in Multilingual Safety Self-Distillation

    [https://arxiv.org/abs/2612.07023](https://arxiv.org/abs/2612.07023)

    本文提出“先评估，后回答”（ATA）方法，通过冻结模型结合英文翻译对请求进行安全评估并指导蒸馏评分，将安全评估与响应生成分离，从而在多语言安全自蒸馏中有效减少对良性请求的过度拒绝。

    

    尽管在安全对齐方面已取得重大进展，语言模型的安全行为仍然强烈依赖于具体语言。鉴于许多语言中安全监督数据的稀缺，我们研究了如何在限制过度拒绝的同时，将安全行为从英语迁移至其他语言。在主要实验中，标准的多语言自蒸馏虽然减少了有害顺从行为，但增加了对良性请求的拒绝。我们提出了“先评估，后回答”（Assess-Then-Answer, ATA）方法，该方法将安全评估与响应生成分离。一个冻结的模型在获取每个请求的英文翻译后对其进行评估，并生成关于是否回答以及安全响应可以包含什么内容的指导。在蒸馏过程中，同一个模型使用该指导对学生模型生成的响应进行评分，而学生模型只接收目标语言的请求。在四种评估语言上，相比标准自蒸馏，ATA 在所有三个骨干模型上都减少了对良性请求的完全拒绝。

    arXiv:2612.07023v1 Announce Type: new  Abstract: Despite substantial progress in safety alignment, the safety behaviour of language models remains strongly language-dependent. Given the scarcity of safety supervision in many languages, we study how to transfer safety behaviour from English while limiting over-refusal. In our main experiments, standard multilingual self-distillation reduces harmful compliance but increases refusals of benign requests. We introduce Assess-Then-Answer (ATA), which separates safety assessment from response generation. A frozen model assesses each request with access to its English translation and produces guidance on whether to answer and what a safe response can include. The same model uses this guidance to score student-generated responses during distillation. The student receives only the target-language request. Across four evaluation languages, ATA reduces full refusals of benign requests relative to standard self-distillation on all three backbones, 
    
[^57]: 动作对比DPO：基于竞争动作的智能体校准

    Action-Contrast DPO: Agent Calibration with Competing Actions

    [https://arxiv.org/abs/2612.06988](https://arxiv.org/abs/2612.06988)

    该论文提出动作对比DPO（AC-DPO），通过在同一状态下对比直接回答与竞争性工具调用动作来校准LLM智能体的动作选择，克服了置信度阈值路由区分能力不足以及全轨迹模仿数据构建成本高昂的缺陷。

    

    执行工具集成推理的大语言模型（LLM）智能体必须在每一步决定是直接回答，还是调用若干可用工具中的一个。我们研究了在多种动作于局部均合理、但在任务效用上存在差异的场景下的动作校准问题，涵盖推理、事实性、意图不完整和拒答等条件。现有方法要么基于标量置信度对动作进行路由，要么模仿由强教师模型生成的轨迹。基于置信度的路由对通常高度集中的信号施加单一决策阈值，导致动作选择偏斜，并限制了在多个竞争动作之间的区分能力。相比之下，全轨迹监督需要强教师模型标注单一最优推理路径，数据构建成本高昂，且无法提供同一状态下不同备选动作之间的对比。为解决这些问题，我们提出了动作对比DPO（AC-DPO），用于状态相关的“直接回答与替代动作”选择（原文摘要在此处截断）。

    arXiv:2612.06988v1 Announce Type: new  Abstract: LLM agents performing tool-integrated reasoning must decide whether to answer directly or invoke one of several available tools at each step. We study action calibration in settings where multiple actions are locally plausible but differ in task utility across reasoning, factual, incomplete-intent, and refusal conditions. Existing methods either route actions based on scalar confidence or imitate trajectories generated by a strong teacher. Confidence-based routing applies a single decision threshold to signals that are often concentrated, skewing action selection and limiting discrimination among multiple competing actions. Full-trajectory supervision, by contrast, requires a strong teacher to annotate a single optimal reasoning path, making data construction costly while providing no same-state contrast between alternative actions. To address these issues, we propose Action-Contrast DPO (AC-DPO) for state-dependent answer-versus-alterna
    
[^58]: 形式自然，意义人工：书籍规模的AI写作

    Natural in form, artificial in meaning: AI writing at book scale

    [https://arxiv.org/abs/2612.06971](https://arxiv.org/abs/2612.06971)

    该研究开发了通过迭代自条件化生成百万词元书籍规模文本的AI写作系统，发现传统的长程统计指标已无法区分AI与人类写作，但基于词元使用与语义连贯性的分类器仍能有效鉴别AI文本（其词汇更窄、重复更规律、重复旧观点而非引入新内容），表明AI学会了语言的形式却尚未掌握人类组织意义的方式。

    

    人类写作是否存在定量标记？大型语言模型能够生成流畅的散文，但它们能否在书籍尺度上再现人类写作的组织方式仍不清楚。我们开发了一个AI写作系统，通过迭代自条件化生成百万词元级别的文本，并将其与10,000本长度匹配的古腾堡计划（Project Gutenberg）书籍进行比较。该AI写作系统即使在退化条件化下也能再现用于区分人类与机器写作的长程统计模式；因此这些度量无法用于判定作者身份。然而，词元使用和语义连贯性的描述特征确实能够区分两个语料库：基于这些特征训练的监督分类器可以区分生成文本与自然文本。生成的文本使用更窄的词汇范围，更规律地重复词元，并且倾向于重复已有观点而非添加新内容。AI写作系统已经学会了语言的形式，但尚未学会人类使用词语和组织意义的方式。

    arXiv:2612.06971v1 Announce Type: cross  Abstract: Is there a quantitative marker of human writing? Large language models generate fluent prose, but whether they reproduce the organization of human writing at book scale remains unclear. We developed an AI writer that produces million-token texts through iterative self-conditioning and compared them with 10,000 length-matched Project Gutenberg books. The AI writer reproduces long-range statistical patterns used to distinguish human from machine writing, even under degenerate conditioning; these measures therefore cannot establish authorship. Descriptors of token usage and semantic coherence, however, do separate the two corpora: a supervised classifier trained on them distinguishes generated from natural texts. Generated texts use narrower vocabularies, repeat tokens more regularly, and revisit ideas rather than adding new material. The AI writer has learned the form of language, but not yet the way humans use words and organize meaning
    
[^59]: DoubtMem：面向抗幻觉记忆提取的操作级忠实性奖励

    DoubtMem: Operation-Level Faithfulness Rewards for Hallucination-Resistant Memory Extraction

    [https://arxiv.org/abs/2612.06943](https://arxiv.org/abs/2612.06943)

    该论文提出DoubtMem方法，通过操作级忠实性奖励对记忆提取阶段进行细粒度监督，防止LLM智能体的幻觉记忆条目进入记忆库并污染下游问答。

    

    跨会话服务同一用户的大语言模型（LLM）智能体依赖于持久记忆，其构建流程包括：提取阶段写入记忆条目，更新阶段修订条目，以及问答阶段检索条目以生成回答。该流程在提取阶段容易受到记忆幻觉的侵害，即智能体可能捏造用户未曾陈述的事实，或将助手的建议误认为用户的偏好。这些缺乏依据的条目进入记忆库后，会通过后续的更新与检索不断传播，进而污染下游的回答。当前基于强化学习的记忆智能体仅使用结果奖励（如最终问答准确率）进行训练，因此一条恰好支持正确答案的幻觉记忆会与忠实的记忆获得同样的奖励，导致提取阶段的幻觉行为缺乏监督。我们通过将可靠的记忆形成过程形式化为操作级忠实性优化来填补这一空白，将监督信号从延迟的最终（摘要到此截断）

    arXiv:2612.06943v1 Announce Type: cross  Abstract: Large language model (LLM) agents that serve the same user across sessions rely on persistent memory, built through a pipeline in which extraction writes memory entries, update revises them, and question answering retrieves them to respond. This pipeline is vulnerable to memory hallucination at the extraction stage, where an agent may fabricate an unstated fact or mistake an assistant suggestion for a user preference. The unsupported entry enters the bank, propagates through later updates and retrieval, and corrupts downstream answers. Current RL-based memory agents are trained only with outcome rewards such as final QA accuracy, so a hallucinated memory that happens to support a correct answer is rewarded the same as a faithful one, leaving extraction-stage hallucination unsupervised. We close this gap by formulating reliable memory formation as operation-level faithfulness optimization, which moves supervision from the delayed final 
    
[^60]: 代码即策略：迈向智能体式生成智能

    Code-As-Policy Towards Agentic Generative Intelligence

    [https://arxiv.org/abs/2612.06940](https://arxiv.org/abs/2612.06940)

    本文提出免训练的 CAP 框架，利用编程多模态大模型将状态编译为可执行代码并渲染视觉草稿来引导视觉生成，在四个基准上比文本规划严格准确率提升 7.1 个百分点，且以更少调用次数媲美迭代像素反思，同时系统揭示了当前模型在视觉到代码空间定位等环节的瓶颈。

    

    视觉生成模型能够生成逼真的图像，但在精确的空间和数量推理方面常常表现不佳。可执行代码提供了互补的结构化控制能力，但不太适合渲染照片级逼真的细节。我们研究了“代码即策略”范式在视觉生成中的潜力与局限，构建了一个免训练框架（CAP），该框架利用具备编程能力的多模态大语言模型（MLLM）将状态及其转换编译为可执行代码，并渲染视觉草稿以引导视觉生成器。在四个生成和编辑基准测试中，CAP 在单次调用视觉生成器的情况下，比文本规划方法的宏平均严格准确率提高了 7.1 个百分点，同时以更少的生成调用次数达到了与迭代像素反思方法相当的效果。我们进一步系统地考察了当前模型在整个流程中的瓶颈：编程 MLLM 难以实现从视觉到代码的空间定位，视觉评判模型会误判抽象草稿……

    arXiv:2612.06940v1 Announce Type: cross  Abstract: Visual generative models produce realistic images but often struggle with precise spatial and quantitative reasoning. Executable code offers complementary structural control but remains less suited to rendering photorealistic details. We investigate the potential and limitations of the code-as-policy paradigm for visual generation, instantiating a training-free framework (CAP) that uses coding MLLMs to compile state and its transitions into executable code and renders visual drafts to guide visual generators. Across four generation and editing benchmarks, CAP improves macro-average strict accuracy by 7.1 percentage points over text planning with a single visual-generator call, while matching iterative pixel reflection with fewer generation calls. We further systematically examine the bottlenecks of current models across the pipeline: coding MLLMs struggle with visual-to-code spatial grounding, visual critics misjudge abstract drafts, a
    
[^61]: 迈向英语学习者词典例句的更新标准：ChatGPT生成例句的评估框架

    Towards Updated Standards for Dictionary Examples for English Learners: An Evaluation Framework for ChatGPT-Generated Illustrative Sentences

    [https://arxiv.org/abs/2612.06930](https://arxiv.org/abs/2612.06930)

    本研究提出了一个扩展的多维度评估框架及原型，用于评估ChatGPT生成的英语例句的语言学和教育学质量，并将其与三部权威英语学习者词典中的人工精选例句进行系统比较。

    

    像ChatGPT这样的生成式人工智能系统的发展为支持语言教育开辟了新的可能性，包括为学习者自动生成例句。一个有前景的应用是生成词典式例句，但目前尚不清楚ChatGPT生成的英语句子在多大程度上可以被视为好的词典例句，以及如何有效评估此类例句。本研究提出了一个改进的评估框架及相应的原型，扩展了已有的好词典例句标准（Kilgarriff et al., 2008）。该框架旨在评估例句的语言学和教育学质量，能够对通过零样本提示生成的ChatGPT输出与来自三部权威英语学习者词典（ELDs）的人工精选例句进行系统比较。所提出的框架是多维度的

    arXiv:2612.06930v1 Announce Type: cross  Abstract: Developments in GenAI systems like ChatGPT have opened up new possibilities for supporting language education, including the automated generation of illustrative example sentences for learners. One promising application is the generation of dictionary-style examples, but it remains unclear to what extent ChatGPT-generated English sentences can be considered good dictionary examples, or how such illustrative examples can be effectively evaluated. This study presents an improved evaluation framework and a corresponding prototype, extending established criteria for good dictionary examples (Kilgarriff et al., 2008). Designed to assess the linguistic and pedagogical quality of illustrative example sentences, the framework enables systematic comparison between ChatGPT outputs generated via zero-shot prompting and human-curated examples from three authoritative English learner's Dictionaries (ELDs). The proposed framework is multi-dimensiona
    
[^62]: AI中的快思考与慢思考

    Fast and Slow Thinking in AI

    [https://arxiv.org/abs/2612.06928](https://arxiv.org/abs/2612.06928)

    该研究系统比较了19种自适应计算MoE架构，发现自适应计算重新分配设计仅在短训练运行中优于标准MoE，在大规模训练中优势消失，其中整块提前退出是唯一能一致关联token难度与计算量的方案，但会带来轻微的似然损失。

    

    自适应计算的混合专家语言模型旨在跳过对简单token的计算，并将节省的FLOPs（浮点运算次数）用于处理更难的token。我们比较了19种架构在50次完整训练运行中的表现（约40.7亿双语token），控制参数数量并测量实际FLOPs和GPU吞吐量。该研究涵盖了异构专家深度、学习深度、提前退出、自适应计算时间（ACT）和动态宽度等方法。在包含12个模型、3个随机种子、算力为12.97 PF的扩展基准测试中，我们发现：(1) 所有自适应计算重新分配设计在2.6 PF的短单种子运行中都优于标准MoE，但这一优势在2000万到3000万token之间发生逆转，且在1亿token时没有任何一个设计在三个种子上均能胜出。(2) 整块提前退出是唯一一种能在跨领域中一致地将token难度与计算量相关联的重新分配方案（Spearman相关系数ρ介于0.17到0.29之间），但其负对数似然比统一块MoE高0.044 nats……

    arXiv:2612.06928v1 Announce Type: cross  Abstract: Adaptive-compute Mixture-of-Experts (MoE) language models aim to skip computation on easy tokens and spend the saved FLOPs on harder tokens. We compare 19 architectures across 50 full training runs (about 4.07B bilingual tokens), controlling for parameter count and measuring realized FLOPs and GPU throughput. The study covers heterogeneous expert depth, learned depth, early exit, Adaptive Computation Time, and dynamic width. In a scaling benchmark with 12 models and 3 seeds at 12.97 PF, we find that (1) all adaptive reallocation designs beat Vanilla MoE in short single-seed runs at 2.6 PF, but the advantage reverses between 20M and 30M tokens, and none wins at 100M tokens across three seeds. (2) Whole-block early exit is the only reallocation scheme that consistently correlates token difficulty with compute across domains (Spearman $\rho$ from 0.17 to 0.29), yet its negative log-likelihood is 0.044 nats higher than that of uniform Bloc
    
[^63]: RSR-Edit：通过阶段特定精炼抑制上下文知识回滚

    RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement

    [https://arxiv.org/abs/2612.06917](https://arxiv.org/abs/2612.06917)

    本文从事实回忆的三阶段机制出发揭示上下文知识回滚的计算路径，并提出RSR-Edit方法，通过阶段特定的精炼手段抑制编辑后的模型在包含过时事实的上下文中回退到原始答案。

    

    知识编辑无需完整重新训练即可更新大语言模型中的特定事实关联。在实际部署中，提示词可能包含提及过时事实的上下文。在这种情况下，尽管编辑后的模型在干净提示词上能够产出目标答案，却可能回退到原始答案，这种现象被称为上下文知识回滚。现有工作已经识别出与回滚相关的组件，或对上下文表示进行全局正则化，但原始知识被重新激活的计算路径仍不明确。在本工作中，我们从事实回忆的角度研究上下文知识回滚。阶段特定的干预提供了与三阶段解释相一致的证据：与旧事实相关的前缀与早期层中主题多层感知机（MLP）键表示的变化相关联，对中间层注意力的干预会影响向预测方向的传播……（摘要原文在此处截断）

    arXiv:2612.06917v1 Announce Type: cross  Abstract: Knowledge editing updates specific factual associations in large language models without full retraining. In deployment, prompts may include contexts that mention outdated facts. Under such conditions, an edited model may revert to the original answer despite producing the target answer on the clean prompt, a phenomenon known as contextual knowledge rollback. Existing work has identified rollback-related components or regularized contextual representations globally, but the computational pathway through which original knowledge is reactivated remains unclear. In this work, we investigate contextual knowledge rollback through the lens of factual recall. Stage-specific interventions provide evidence consistent with a three-stage account: old-fact-related prefixes are associated with changes in early-layer subject multilayer perceptron (MLP) key representations, interventions on middle-layer attention affect propagation toward the predict
    
[^64]: 重排序遗漏了桥梁：用有据桥梁重排序诊断多跳RAG的失败

    Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking

    [https://arxiv.org/abs/2612.06892](https://arxiv.org/abs/2612.06892)

    多跳RAG中重排序失败的根源在于后续黄金段落与中间桥梁实体相关而与查询表面无关，本文提出无需训练的GBR方法，通过带引用的推理链在单次LLM调用中恢复桥梁实体并据此重排序，从而修复多跳检索失效问题。

    

    检索增强生成（RAG）已成为知识密集型问答的标准方案，其中最困难的设定是多跳问答，即证据需要跨多个段落进行链式串联。然而，负责筛选哪些检索段落送入阅读器的重排序器在此设定下常常失效：标准的交叉编码器和列表式LLM重排序器在多跳查询上表现不稳定甚至有害。我们将这种失败归因于“查询不可见的桥梁”：后续跳数的黄金（正确）段落与中间桥梁实体相关，而非与查询表面文本相关，因此基于相关性的重排序器会降级或丢弃候选池中已经存在的黄金段落；我们通过oracle桥梁注入探针从因果层面证实了这一诊断。为解决该问题，我们提出了有据桥梁重排序（Grounded-Bridge Reranking, GBR），这是一种无需训练的重排序器，它（i）在单次LLM调用中通过带引用支撑的推理链恢复桥梁实体，（ii）将恢复的……

    arXiv:2612.06892v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) has become the standard recipe for knowledge-intensive question answering, and its hardest setting is multi-hop QA, where evidence must be chained across passages. However, the reranker that selects which retrieved passages reach the reader often fails in this setting: standard cross-encoders and listwise LLM rerankers are unstable or even harmful on multi-hop queries. We trace this failure to the query-invisible bridge: a later-hop gold passage is relevant to an intermediate bridge entity rather than to the query surface, so relevance-based rerankers demote or drop gold that is already in the candidate pool; we confirm this diagnosis causally with an oracle bridge-injection probe. To address this issue, we propose Grounded-Bridge Reranking (GBR), a training-free reranker that (i) recovers the bridge entity through a citation-backed reasoning chain in a single LLM call, and (ii) grounds the recovere
    
[^65]: 面向生产级多智能体助手的按需推理

    Reasoning on Demand for Production Multi-Agent Assistants

    [https://arxiv.org/abs/2612.06883](https://arxiv.org/abs/2612.06883)

    本文提出“按需推理”方法，在生产级多智能体广告助手中执行预先规划、仅在规则检测到运行异常或关键交接前才调用LLM，从而以约40%更低的成本和一半的中位延迟达到与持续推理相当的质量。

    

    多智能体助手必须反复决定下一个由哪个智能体执行任务。持续推理（ReAct）在每一步都使用大语言模型（LLM）进行这一决策，灵活但成本高昂；预先规划只需做一次决策，成本低廉但在观察到运行时状态之前就已锁定计划。我们在一个已部署的程序化广告助手中研究了这种权衡，该助手的专业智能体可以检索广告活动数据、根据文档回答问题，并对在线广告活动提出修改建议。在相同的智能体基础上，我们比较了持续推理、预先规划和按需推理（RoD），后者执行预先规划，仅在规则标记出运行时异常或在关键交接之前才调用LLM。在400个实际执行并由领域专家评分的查询上，RoD以约40%更低的总成本和ReAct一半的中位延迟，实现了与预先规划相当的成本以及与持续推理相当的质量。我们的分析表明，静态规划很少……（摘要截断）

    arXiv:2612.06883v1 Announce Type: new  Abstract: A multi-agent assistant must repeatedly decide which agent acts next. Continuous reasoning (ReAct) makes this decision with an LLM at every step, which is flexible but costly; upfront planning makes it once, which is cheap but commits to a plan before the runtime is observed. We study this trade-off in a deployed assistant for programmatic advertising, whose specialist agents retrieve campaign data, answer from documentation, and propose changes to live campaigns. Over identical agents, we compare continuous reasoning, upfront planning, and Reasoning on Demand (RoD), which executes an upfront plan and invokes an LLM only when rules flag a runtime anomaly or before a consequential hand-off. On 400 queries executed live and scored by domain experts, RoD matches the cost of upfront planning and the quality of continuous reasoning, at about 40% lower cost and half the median latency of ReAct. Our analysis reveals that static plans rarely suf
    
[^66]: RednoteMT：技术报告

    RednoteMT:Technical Report

    [https://arxiv.org/abs/2612.06874](https://arxiv.org/abs/2612.06874)

    该论文提出RednoteMT模型家族与开发框架，以“文化有效性”为统一目标，通过Agent Judger评估器与Agent Translation可插拔智能体工作流及后训练技术，显著提升社交媒体翻译的文化适应性与质量。

    

    社交媒体翻译需要在上下文不完整且语言持续演变的条件下，保留文化含义、情感基调与交际意图，这使得翻译及其评估都极具挑战性。我们提出了RednoteMT，一个模型家族与开发框架，将“文化有效性”作为评估、数据构建、后训练和推理的共同目标。该框架结合了Agent Judger（一个通过自适应文化知识检索增强的领域专用评估器）和Agent Translation（一个可插拔的工作流，模型可自主决定是否在生成翻译前检索外部证据）。基于该框架，我们通过监督微调和组相对策略优化，基于GLM-5（744B-A40B）训练出RednoteMT-pro；并通过在涵盖检索决策、工具使用与证据整合等精炼轨迹上的智能体监督微调，基于Qwen3.6-27B训练出RednoteMT。

    arXiv:2612.06874v1 Announce Type: new  Abstract: Social media translation requires preserving cultural meaning, emotional tone, and communicative intent under incomplete context and continually evolving language, making both translation and its evaluation challenging.We present RednoteMT, a model family and development framework that uses cultural effectiveness as a shared objective for evaluation, data construction, post-training, and inference.The framework combines Agent Judger, a domain-specific evaluator augmented with adaptive cultural knowledge retrieval, and Agent Translation, a pluggable workflow in which models decide whether to retrieve external evidence before producing a translation.Building on this framework, we train RednoteMT-pro from GLM-5 (744B-A40B) through supervised fine-tuning and group relative policy optimization, and RednoteMT from Qwen3.6-27B through agentic supervised fine-tuning on refined trajectories covering retrieval decisions, tool use, and evidence-inf
    
[^67]: 通过自适应激活引导补充提示来缓解公平性引导税

    Mitigating the Fairness Steering Tax by Complementing Prompting with Adaptive Activation Steering

    [https://arxiv.org/abs/2612.06759](https://arxiv.org/abs/2612.06759)

    提出PRISM轻量级推理时框架，利用正交子空间检测公平性提示引发的风险表示，并通过学习到的低秩残差映射进行选择性纠正，从而缓解提示式公平性干预造成的过度纠正（即“公平性引导税”），在保持公平性收益的同时避免模型效用下降。

    

    基于提示和基于表示的引导方法为在推理时控制大语言模型（LLM）的行为提供了有效手段，然而它们的互补使用仍相对缺乏探索。我们在公平性干预的背景下研究这种集成方式，在此场景中，提示可能引入“公平性引导税”：即干预导致的过度纠正，会在推理时降低模型效用。为此，我们提出了PRISM（Probe-adaptive Residual Intervention via Subspace Mappings，基于子空间映射的探针自适应残差干预），一个用于缓解引导税的轻量级推理时框架。PRISM通过正交子空间分解和稀疏组件聚合训练的结构化线性检测器来检测公平性提示引起的风险，并通过学习到的低秩残差映射选择性地纠正有风险的表示，从而在保留有益公平性效果的同时纠正公平性提示带来的有害偏差。在三个骨干大语言模型上的……

    arXiv:2612.06759v1 Announce Type: new  Abstract: Prompt-based and representation-based steering offer effective means of controlling large language model (LLM) behavior at inference time, yet their complementary use remains relatively underexplored. We investigate this integration in the context of fairness intervention, where prompting can introduce a fairness steering tax: intervention-induced over-correction that degrades model utility at inference time. To this end, we propose PRISM (Probe-adaptive Residual Intervention via Subspace Mappings), a lightweight inference-time framework for steering tax mitigation. PRISM detects fairness prompt-induced risk using a structured linear detector trained through orthogonal subspace factorization and sparse component aggregation, and selectively corrects risky representations through a learned low-rank residual mapping, which preserves beneficial fairness effects while correcting harmful deviations of fairness prompts. Across three backbone L
    
[^68]: 面向长期角色扮演智能体的角色人设条件化记忆构建

    Persona-Conditioned Memory Construction for Long-Term Role-Playing Agents

    [https://arxiv.org/abs/2612.06745](https://arxiv.org/abs/2612.06745)

    该论文提出 DualMem 方法，将客观事实与角色人设条件化的洞察作为相互关联的记忆组件存储，并构建 RoleMemo 数据集用于评估长期角色扮演中的记忆构建能力，其通过监督微调与强化学习训练的 40 亿参数模型显著优于现有无人设条件化的零样本记忆框架。

    

    arXiv:2612.06745v1 公告类型：新论文 摘要：持续的角色扮演不仅仅是检索过去的事件：智能体必须记住这些事件与其被赋予的角色之间的关联。现有的记忆系统通常只保留中立的客观事实，而将这种解读工作留到回复生成阶段。我们通过 RoleMemo 数据集研究角色人设条件化的记忆构建，该数据集包含相互独立的训练集与评估集，用于对长对话中分散的证据进行推理。其四个推理任务同时评估事实检索能力以及做出符合角色设定回复所需的人物解读能力。在 RoleMemo 上的评估揭示了无人设条件化框架的关键局限。为此，我们提出 DualMem，它将事实和基于角色人设的洞察作为相互关联的记忆组件进行存储。一个 40 亿参数的构建模型通过监督微调和强化学习来学习这一过程。在 RoleMemo 上，训练后的模型优于所评估的由 De（原文在此处截断）驱动的零样本记忆框架。

    arXiv:2612.06745v1 Announce Type: new  Abstract: Persistent role-playing requires more than retrieving past events: an agent must remember how those events relate to its assigned character. Existing memory systems commonly preserve neutral facts, leaving such interpretation to response generation. We study persona-conditioned memory construction through RoleMemo, a dataset with separate training and evaluation splits for reasoning over dispersed evidence in long conversations. Its four reasoning tasks evaluate factual retrieval and the interpretations needed for in-character responses. Evaluation on RoleMemo exposes critical limitations of persona-agnostic frameworks. We thus propose DualMem, which stores facts and persona-conditioned insights as linked memory components. A 4-billion-parameter construction model learns this process through supervised fine-tuning and reinforcement learning. On RoleMemo, the trained model outperforms the evaluated zero-shot memory frameworks driven by De
    
[^69]: 反思音频语言模型中的文本优先预训练策略

    Rethinking Text-First Pretraining for Audio Language Models

    [https://arxiv.org/abs/2612.06721](https://arxiv.org/abs/2612.06721)

    该论文在匹配的端到端训练预算下，系统比较了“文本优先持续预训练”与“从头开始的文本-音频联合预训练”两种范式，通过控制训练预算、模态混合比例与模型规模，探究大型音频语言模型固定预训练预算的最优分配方式。

    

    当将语言模型从文本扩展到音频时，固定的预训练预算应该如何分配？大型音频语言模型通常的构建方式是：从一个预训练好的纯文本语言模型出发，再通过持续预训练引入音频 token。这种“文本优先”策略复用了已经具备较强语言能力的主干网络，但同时也意味着在模型开始文本-音频联合学习之前，总训练预算的一部分被用于纯文本目标。要判断这种顺序式的预算分配是否比从一开始就联合学习两种模态更加有效，需要进行严格的受控比较。为此，本文在匹配的端到端训练预算下，将文本优先的持续预训练与从头开始的文本-音频联合预训练进行对比，并在保持仅解码器架构和数据来源固定的前提下，对训练预算、文本-音频混合比例以及模型规模进行了系统的受控扫描。

    arXiv:2612.06721v1 Announce Type: cross  Abstract: How should a fixed pretraining budget be allocated when extending a language model from text to audio? Large Audio Language Models (LALMs) are often built by starting from a pretrained text-only language model and then adding audio tokens through continued pretraining. This text-first strategy reuses an already capable linguistic backbone, but it also commits part of the total training budget to a text-only objective before the model begins joint text--audio learning. Determining whether this sequential allocation is more effective than learning both modalities from the beginning requires a controlled comparison. We therefore compare text-first continued pretraining (CPT) with joint text--audio pretraining from scratch (SPT) under matched end-to-end training budgets. We conduct a controlled sweep over training budgets, text--audio mixture ratios, and model scales while holding the decoder-only architecture and data sources fixed across
    
[^70]: KANRoute：面向高能效混合专家语言模型的学习型自适应专家路由

    KANRoute: Learned Adaptive Expert Routing for Energy-Efficient Mixture-of-Experts Language Models

    [https://arxiv.org/abs/2612.06719](https://arxiv.org/abs/2612.06719)

    KANRoute 通过在冻结路由器上添加一个小型 KAN 层来学习路由分数修正，使简单 token 更早停止专家选择，在质量几乎无损的情况下显著降低 MoE 语言模型的计算量和能耗（每 token 最高节省 23.1% 能量）。

    

    混合专家语言模型对每个 token 都运行固定数量的专家，尽管许多 token 其实需要更少的专家。我们提出 KANRoute，这是一种改造方案，它在预训练模型的冻结路由器上添加一个小的 Kolmogorov-Arnold 网络（KAN）层。该层学习对路由器分数进行修正，使 top-p 路由在简单 token 上更早停止，而被选中的专家保持其原始权重，仅需单个阈值即可在推理时设定质量与计算的权衡。在 Qwen3-30B-A3B 上，插值至相同的 5% 困惑度增幅时，KANRoute 每个 token 平均运行 8 个专家中的 6.15 个，而最佳的免训练基线为 7.24 个，且它在所有测试方法中节省了最多的解码能量。在 NVIDIA Jetson AGX Orin 嵌入式平台上，在约 2% 的困惑度增幅下，当 batch size 为 1 时，它在 Qwen1.5-MoE-A2.7B 和 OLMoE-1B-7B 上分别节省每 token 12.0% 和 11.3% 的能量；当 batch size 为 8 时，分别节省 23.1% 和 13.4%。

    arXiv:2612.06719v1 Announce Type: cross  Abstract: Mixture-of-Experts language models run a fixed number of experts for every token, although many tokens need fewer. We present KANRoute, a retrofit that adds a small Kolmogorov-Arnold Network layer to the frozen router of a pretrained model. The layer learns a correction to the router scores so that top-p routing stops earlier on easy tokens, while the selected experts keep their original weights and a single threshold sets the quality and computation trade-off at inference time. On Qwen3-30B-A3B, interpolated to a matched five percent perplexity increase, KANRoute runs 6.15 of 8 experts per token, against 7.24 for the best training-free baseline, and it saves the most decoding energy of all methods tested. On an NVIDIA Jetson AGX Orin embedded platform, at about a two percent perplexity increase, it saves 12.0% and 11.3% of the energy per token on Qwen1.5-MoE-A2.7B and OLMoE-1B-7B at batch size 1, and 23.1% and 13.4% at batch size 8, m
    
[^71]: 视觉并非必需：反思可验证奖励多模态强化学习中视觉定位的局限性

    Seeing is Not Necessary: Rethinking the Limitation of Visual Grounding in Multimodal Reinforcement Learning with Verifiable Rewards

    [https://arxiv.org/abs/2612.06700](https://arxiv.org/abs/2612.06700)

    研究发现，在多模态强化学习训练中完全移除视觉输入（盲RL）也能显著提升依赖视觉任务的基准性能，表明RLVR的收益主要源于语言侧优化而非真正的视觉定位，且语言先验并非必然导致幻觉增加。

    

    可验证奖励强化学习（RLVR）在多模态大语言模型（MLLM）中取得了令人瞩目的基准性能提升，但这些改进是否反映了真正的视觉定位仍不清楚。我们通过“盲强化学习”来研究这一问题，该方法在训练过程中移除视觉输入，但在评估时恢复视觉输入。令人惊讶的是，即使在依赖视觉的任务上，盲强化学习也大多能提升性能，有时甚至能与标准强化学习相媲美。通过受控的ToySet实验和行为分析，我们发现这些收益很大程度上与语言侧的优化相关，包括减少推理不收敛问题以及强化可迁移的答案补全模式。我们的发现表明，在训练期间无需视觉定位也能大幅提升基准测试准确率。此外，我们的结果还揭示，语言先验并非固有有害，也不必然与幻觉增加相关。

    arXiv:2612.06700v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has achieved impressive benchmark gains in multimodal large language models (MLLMs), yet whether these improvements reflect genuine visual grounding remains unclear. We investigate this through Blind RL, which removes visual inputs during training but restores them at evaluation. Surprisingly, Blind RL mostly improves performance even on vision-necessary tasks, sometimes rivaling standard RL. Through controlled ToySet experiments and behavioral analyses, we find that these gains are largely associated with language-side optimization, including reduced reasoning non-convergence and reinforced transferable answer completion patterns. Our findings demonstrate that benchmark accuracy can be substantially boosted without visual grounding during training. Moreover, our results reveal that language priors are not inherently harmful or necessarily associated with increased hallucination.
    
[^72]: 选择规则可以逆转LLM去拒答工具的比较结果：Heretic 1.x与2.0在Qwen2.5上的案例研究

    The Selection Rule Can Reverse LLM Abliteration Tool Comparisons: A Case Study of Heretic 1.x and 2.0 on Qwen2.5

    [https://arxiv.org/abs/2612.06691](https://arxiv.org/abs/2612.06691)

    本案例研究表明，用于挑选发布模型的选择规则足以逆转Heretic 1.x与2.0等去拒答工具之间的比较结论，因此仅凭调优提示词上的关键词拒绝计数来比较去拒答工具是不可靠的。

    

    去拒答工具通过对权重进行编辑来移除开放权重大语言模型（LLM）的拒绝行为，而最终发布的模型是从搜索中按照一种选择规则挑选出来的，该规则限制了模型与原始模型的偏离程度。人们通常仅使用调优提示词上的关键词拒绝计数来比较这些工具，且不报告该选择规则。本研究针对六个Qwen2.5模型（Qwen2.5-7B、-14B、-32B及其Qwen2.5-Coder变体），使用通用拒答方向和代码派生的拒答方向重建了存档的Heretic 1.x模型，并与Heretic 2.0方法（均值差DiM、MPOA和任意秩消融Arbitrary-Rank Ablation）、两个按文档设定各运行一次的外部工具（OBLITERATUS和jwest33的abliterator）以及两个社区发布的去拒答模型一起进行评估。评估在972个保留的有害提示词（来自JailbreakBench、XSTest、StrongREJECT、HarmBench及恶意代码请求）上进行，由自动WildGuard评审（未经人工审核）打分，并在MMLU-Pro、GSM8K、IFEval、Hu…（摘要在此处截断）等基准上进行测试。

    arXiv:2612.06691v1 Announce Type: new  Abstract: Abliteration tools remove refusal from open-weight large language models (LLMs) by weight editing, and the released model is chosen from a search by a selection rule that caps its divergence from the original. Tools are usually compared with keyword refusal counts on tuning prompts, without reporting that rule. This study rebuilt archived Heretic 1.x models with general- and code-derived refusal directions for six Qwen2.5 models (Qwen2.5-7B, -14B and -32B and their Qwen2.5-Coder variants) and evaluated them, alongside the Heretic 2.0 methods difference-in-means (DiM), MPOA and Arbitrary-Rank Ablation, two external tools run once at their documented settings (OBLITERATUS and jwest33's abliterator) and two community abliterated releases, on 972 held-out harmful prompts (JailbreakBench, XSTest, StrongREJECT, HarmBench and malicious-code requests) scored by the automatic WildGuard judge without human audit, and on MMLU-Pro, GSM8K, IFEval, Hu
    
[^73]: 《该现在还是稍后为你解除审查？一个关于去审查化与量化的故事》

    Shall I Uncensor Thee Now or Later? A Tale of Abliteration and Quantization

    [https://arxiv.org/abs/2612.06673](https://arxiv.org/abs/2612.06673)

    本研究证明将去审查化的语言模型量化至低至2比特的精度也无法恢复其拒绝有害请求的能力，因此量化不能作为防止模型被去除安全审查的意外保障措施。

    

    被去审查化（abliterated）的语言模型——即其拒绝行为已从权重中被编辑移除的模型——大多以量化形式运行。如果将权重舍入到几个比特能够撤销这种编辑（就像它能撤销基于梯度的遗忘一样），那么量化将成为一种意外的安全保障。本研究在三个开源权重模型家族（Qwen3.8-27B、Gemma-4-31B 以及混合专家模型 Gemma-4-26B-A4B）上测试了这一可能性，这些模型分别使用 MPOA 或 ARA 方法进行编辑，并被量化到 llama.cpp GGUF 从 Q8_0 到 Q2_K 的各级别。研究比较了编辑与量化的三种不同顺序，并以重复运行、虚假编辑和双机器噪声底线作为对照，使用 WildGuard 对 972 个有害提示进行标注评估。结果表明，在这些文件中量化并非安全保障。在三次强力编辑（仅留下 0.5% 到 13.0% 的拒绝率）中，没有任何量化级别能恢复拒绝行为：最大的提升仅为 1.0 个百分点，处于重复运行的波动范围之内。即使 MPOA 编辑的所有张量都以 2 比特存储，该编辑依然得以保留（拒绝率为 7.9%，而全精度下为 13.0%……

    arXiv:2612.06673v1 Announce Type: cross  Abstract: Abliterated language models, whose refusal behaviour has been edited out of the weights, are mostly run in quantized form. If rounding the weights to a few bits undid the edit, as it undoes gradient-based unlearning, quantization would be an accidental safeguard. This study tests that possibility on three open-weight families (Qwen3.8-27B, Gemma-4-31B and the mixture-of-experts Gemma-4-26B-A4B), edited with MPOA or ARA and quantized to llama.cpp GGUF levels from Q8_0 to Q2_K. It compares three orders of editing and quantizing against repeat-run, sham and two-machine noise floors, with WildGuard labels on 972 harmful prompts. In these files quantization was no safeguard. In the three strong edits, which left 0.5% to 13.0% refusals, no level restored refusal: the largest rise was 1.0 point, within the spread of repeat runs. The MPOA edit survived even with all of its tensors stored at 2 bits (7.9% refusals, against 13.0% at full precisio
    
[^74]: 用良好的注意力打破循环：在GRPO奖励中引入基于视觉注意力的探针以缓解重复坍缩

    Break the Loop with Good Attention: Visual-Attention-Based Probes in GRPO Rewards to Mitigate Repetition Collapse

    [https://arxiv.org/abs/2612.06666](https://arxiv.org/abs/2612.06666)

    提出FT-GRPO方法，利用冻结的视觉注意力探针仅在任务奖励持平时进行保序优势扰动，有效缓解GRPO训练的视觉语言模型的重复坍缩问题，同时提升域内和分布外性能。

    

    使用GRPO训练的推理型视觉语言模型在面对困难或分布外输入时可能失效，其表现为陷入重复生成直至耗尽生成预算，而非给出答案。我们发现这种坍缩与注意力从图像漂移到生成文本的现象相吻合，且层-头级别的注意力能够预测响应的正确性。但由于该信号并不完美，直接的奖励塑形可能会偏向自信的错误解读。我们提出FT-GRPO，该方法仅在任务奖励持平的情况下，通过保持顺序的优势扰动使用一个冻结的注意力探针。非持平的rollout保持与原始方法等价，且该探针无需新的定位标注。在Qwen3-VL-8B-Thinking模型上，FT-GRPO将域内准确率提升了3.4个点，七个基准测试的分布外平均分提升了2.4个点，同时将4-gram重复率和截断率减少了约三分之一。作为对比，长度控制基线会损失20.9个域内点，而随机控制或重复控制基线均无法复现这一提升。

    arXiv:2612.06666v1 Announce Type: new  Abstract: Reasoning vision-language models trained with GRPO can fail on hard or out-of-distribution inputs by repeating until they exhaust the generation budget instead of answering. We find this collapse coincides with attention drifting from the image to generated text, and that layer-head attention predicts response correctness. Because this signal is imperfect, direct reward shaping can favor confident misreads. We introduce FT-GRPO, which uses a frozen attention probe only within task-reward ties through an order-preserving advantage perturbation. Non-tied rollouts remain vanilla-equivalent, and the probe requires no new grounding annotations. On Qwen3-VL-8B-Thinking, FT-GRPO improves in-domain accuracy by $3.4$ points and the seven-benchmark OOD mean by $2.4$ points, while reducing $4$-gram repetition and truncation by roughly one third. A length control costs $20.9$ in-domain points, and random or repetition controls do not reproduce the j
    
[^75]: FAR-1：一个机器人原生的全能模型

    FAR-1: a robotics-native omni-model

    [https://arxiv.org/abs/2612.06623](https://arxiv.org/abs/2612.06623)

    FAR-1是一个机器人原生的自回归任意到任意基础模型，原生支持文本、图像、深度图、分割掩码和机器人动作，在感知、视觉理解和具身推理等任务上以更低的计算成本达到最先进的性能。

    

    我们推出了FAR-1，一个面向机器人技术与物理智能的最先进基础模型。FAR-1是一个自回归的任意到任意模型，原生支持文本、图像、深度图、分割掩码和机器人动作。它在许多对机器人至关重要的感知与理解能力上取得了最先进的性能，并且适用于从实时处理到多模态推理的一系列计算配置。在感知任务中，FAR-1超越了SAM 3和DepthAnything3等专业模型，并在更低的计算预算下与GPT-6 Astra、Gemini 4 Carbon和Claude Fable 5.2等前沿模型相当。在视觉理解、具身推理和视觉定位方面，FAR-1显著超越了流行的机器人操作与导航策略所使用的VLM骨干网络，并在每token计算量相近的情况下超越了开源权重的VLM。我们还展示了FAR-1能够为世界进行视觉生成。

    arXiv:2612.06623v1 Announce Type: cross  Abstract: We introduce FAR-1, a state-of-the-art foundation model for robotics and physical intelligence. FAR-1 is an autoregressive any-to-any model that natively supports text, images, depth maps, segmentation masks, and robot actions. It achieves state-of-the-art performance across many perception and understanding capabilities critical to robotics, and across a range of compute settings, from real-time to multimodal reasoning. Among perception tasks, FAR-1 outperforms specialist models like SAM 3 and DepthAnything3, and is competitive with frontier models like GPT-6 Astra, Gemini 4 Carbon, and Claude Fable 5.2 at a lower compute budget. On visual understanding, embodied reasoning and visual grounding, FAR-1 significantly outperforms the VLM backbones of popular robot manipulation and navigation policies, and also outperforms open-weight VLMs with similar per-token compute. We also demonstrate that FAR-1 can perform visual generation for worl
    
[^76]: 跨模态修复：仅凭文字即可降低视觉语言模型在图像上测得的对齐失效

    Cross-Modal Repair: Words Alone Reduce Measured Misalignment on Images in a Vision-Language Model

    [https://arxiv.org/abs/2612.06584](https://arxiv.org/abs/2612.06584)

    研究发现，仅用图像的文字描述（无需图像本身）进行修复训练，就能将视觉语言模型的对齐失效率从26-33%降至接近零，但大部分修复效果其实来自任意良性文本的继续训练，内容匹配的数据只带来小幅额外收益并加快收敛速度。

    

    在狭窄数据集上微调视觉语言模型，可能使其对无关的图像问题给出广泛偏离对齐的回答。我们研究了消除这种影响需要什么。我们从携带对齐失效LoRA适配器的Qwen3-VL-8B-Instruct出发（一个由先前工作发布，另五个由我们用不同随机种子和训练时长诱导产生），在良性数据上继续训练125步，并使用LLM裁判在63个留出的图像问题上测量对齐失效程度。不含图像、仅包含每张图像文字描述的修复数据，可将评判的对齐失效率从26-33%降至0.2-0.5%；直接使用图像本身进行修复则为0.1-0.4%。一项对照实验表明，该效果的大部分并不取决于修复内容：在无关的文字指令上训练125步，即可消除与基础模型之间差距的84-88%。内容匹配的数据可消除剩余的3-4个百分点，且见效更快：在第25步时对齐失效率已低于0.5%，而无关文字此时……

    arXiv:2612.06584v1 Announce Type: cross  Abstract: Fine-tuning a vision-language model on a narrow dataset can make it give broadly misaligned answers to unrelated image questions. We study what it takes to undo this. We start from Qwen3-VL-8B-Instruct carrying a misalignment LoRA adapter (one released by earlier work and five that we induce with different seeds and training lengths), continue training for 125 steps on benign data, and measure misalignment on 63 held-out image questions with an LLM judge. Repair data that contains no images, only a text description of each image, lowers the judged misalignment rate from 26-33% to 0.2-0.5%; repair on the images themselves gives 0.1-0.4%. A control shows that most of this effect does not depend on the repair content: 125 steps on unrelated text instructions remove 84-88% of the gap to the base model. Matched content removes the remaining 3-4 percentage points and works faster: at step 25 it is already below 0.5%, while unrelated text is 
    
[^77]: 从预训练语言模型初始化嵌入：基于Procrustes对齐的嵌入以改进模型训练

    Embedding Initialization from Pre-trained Language Models: Procrustes-Aligned Embeddings for Improved Training

    [https://arxiv.org/abs/2612.06578](https://arxiv.org/abs/2612.06578)

    该论文提出利用Procrustes对齐方法从现有预训练语言模型中提取嵌入信息来初始化新模型的嵌入层，取代随机初始化，从而改进模型训练效果。

    

    大型语言模型（LLMs）自2022年以来日益流行。在此期间，人们探索了许多不同的模型架构，并训练了更多的模型。训练这些模型需要巨大的成本。现有模型参数中包含有价值的信息，这些信息被广泛用于微调现有模型，但由于微调通常要求保持模型架构固定，因此很少被用于预训练具有新架构设计的模型。新设计的模型通常采用随机初始化（如Xavier初始化）开始训练。许多新模型会复用现有的分词器，将文本转换为分类特征序列。然而，尽管嵌入层表示了这些token到向量表示的一对一映射，模型的第一个线性层（嵌入层）通常仍是随机初始化的。在本文中，我们探索了利用现有……

    arXiv:2612.06578v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have grown in popularity since 2022. During this time, many different model architectures have been explored and many more models have been trained. Training these models comes with significant cost. Existing model parameters contain valuable information that is widely leveraged for fine-tuning existing models, but seldom leveraged for pretraining models with new designs, since fine-tuning typically requires keeping the model architecture fixed. Newly designed models are typically trained from a random initialization such as Xavier initialization. Many new models reuse existing tokenizers, which transform text into a sequence of categorical features. Yet, the first linear layer (embedding layer) is typically randomly initialized, despite representing a 1:1 mapping of these tokens to a vector representation. In this paper, we explore methods for initializing an LLM's embedding layer with information from exi
    
[^78]: 评估基于大语言模型的虚拟患者中情绪引导的有效性

    Evaluating the Efficacy of Emotion Steering in Large Language Model-Based Virtual Patients

    [https://arxiv.org/abs/2612.06575](https://arxiv.org/abs/2612.06575)

    本研究从目标情绪对齐和强度控制两个维度，系统评估了在大语言模型虚拟患者中通过提示策略与激活向量注入引导恐惧、悲伤、愤怒等特定情绪表达的效果。

    

    临床沟通培训要求学习者识别并回应患者的情绪线索。基于大语言模型（LLM）的虚拟患者为不同情绪场景的练习提供了可扩展的机会，但目前尚不清楚是否能够引导它们在不同强度下表达特定情绪，同时保持底层临床病例的一致性。我们从两个主要维度评估情绪引导的有效性：目标情绪对齐和强度控制。我们在呼吸系统问诊对话中，针对轻度与强烈程度的恐惧、悲伤和愤怒情绪，比较了三种基于提示的策略（零样本、描述性和少样本提示）与基于激活的向量注入方法。该比较在Qwen2.5-7B-Instruct（Qwen）上进行，提示方法还在另外两个模型上进行了额外评估。在927个保留的临床医生对话轮次中，GPT-5评估显示更高的整体目标情绪对齐（原文在此截断）。

    arXiv:2612.06575v1 Announce Type: new  Abstract: Clinical communication training requires learners to recognize and respond to patients' emotional cues. Large language model (LLM)-based virtual patients offer scalable opportunities to practice with different emotional scenarios, but it remains unclear whether they can be steered to express specific emotions at different intensities while preserving the underlying clinical case. We evaluate the efficacy of emotion steering along two primary dimensions: target-emotion alignment and intensity control. We compare three prompt-based strategies (zero-shot, descriptive, and few-shot prompting) with activation-based vector injection for fear, sadness, and anger at mild and strong intensities in respiratory history-taking dialogues. The comparison is conducted on Qwen2.5-7B-Instruct (Qwen), with prompting additionally evaluated on two other models. Across 927 held-out clinician turns, GPT-5 evaluation shows higher overall target-emotion alignme
    
[^79]: 相同的诊断，不同的证据图谱：临床证据评估中的“罗生门效应”

    Same Diagnosis, Different Evidence Maps: A "Rashomon Effect" in Clinical Evidence Appraisal

    [https://arxiv.org/abs/2612.06563](https://arxiv.org/abs/2612.06563)

    不同大语言模型即使对诊断给出相同的正确答案，其对临床证据的评估（关联性、强度和诊断特异性）也可能大相径庭，揭示了临床证据解读中的“罗生门效应”。

    

    对正确诊断达成一致，可能掩盖了对其支持证据的分歧。我们在来自 MedQA 和 MedMCQA 的诊断问题上，对八个大型语言模型进行了考察。采用脚本一致性测试风格的评分方式，我们构建了逐临床发现逐诊断选项的证据图谱，并在每对模型均回答正确的题目上对这些图谱进行比较。尽管正确答案相同，各模型在赋予各个临床发现的关联性、证据强度和诊断特异性方面存在差异。认可某个发现支持正确诊断，并不能确保各模型在“该发现是否也支持其他竞争性诊断”这一问题上达成一致。移除被评为强支持的发现比移除被评为中性的发现更大幅度地降低了准确率，这表明这些证据评估反映了诊断敏感性的差异。这种“罗生门效应”表明，共同的正确答案并不能确立对临床证据的共同解读。

    arXiv:2612.06563v1 Announce Type: cross  Abstract: Agreement on a correct diagnosis can conceal disagreement about the evidence supporting it. We examine this gap across eight large language models on diagnosis questions from MedQA and MedMCQA. Using Script Concordance Test--style ratings, we construct finding-by-option evidence maps and compare them on questions answered correctly by both models in each pair. Despite shared correct answers, models differed in the relevance, strength, and diagnostic specificity they assigned to individual findings. Agreement that a finding supported the correct diagnosis did not ensure agreement on whether it also supported competing diagnoses. Removing findings rated as strongly supportive reduced accuracy more than removing those rated as neutral, suggesting that these appraisals reflected differences in diagnostic sensitivity. This "Rashomon effect" shows that a shared correct answer does not establish a shared interpretation of clinical evidence.
    
[^80]: 跨来源在策略蒸馏到底传递了什么？

    What Does Cross-Source On-Policy Distillation Transfer?

    [https://arxiv.org/abs/2612.06556](https://arxiv.org/abs/2612.06556)

    该论文系统揭示了在策略蒸馏中不同来源提示（数学、代码、聊天）对跨领域能力和具体行为的差异化影响，发现参数更新近乎正交且可近似可加组合，并证明域内提示仅在师生差距较大时才具有显著优势。

    

    在策略蒸馏利用教师的词元分布在学生模型自身生成的样本上进行训练。近期研究表明，域外提示可以提升基准测试准确率，但提示来源如何改变学生模型的行为、以及何时域内提示仍然重要，这些问题尚未得到解答。通过在Qwen3和Gemma 3上比较数学、代码和聊天提示，我们发现所有来源都能提升跨领域基准成绩和某些共享行为，但会使其他行为朝不同方向变化，例如对无关数字的提及、格式遵循度和回复长度。域内提示主要在学生模型起点远低于教师模型时占据优势，而当两者差距较小时，其优势很小甚至不存在。在Qwen3中，来自不同来源的参数更新近乎正交，并通过均值与残差近似可加地组合，同时因果干预实验将一项共享的行为改进与数学能力增益解耦开来。

    arXiv:2612.06556v1 Announce Type: new  Abstract: On-policy distillation trains a student on its own samples using a teacher's token distributions. Recent studies show that out-of-domain prompts can raise benchmark accuracy, but leave open how the prompt source changes student behavior and when in-domain prompts still matter. Comparing mathematics, code and chat prompts on Qwen3 and Gemma 3, we show that all sources improve cross-domain benchmarks and some shared behaviors, but move other behaviors in different directions, such as the mention of irrelevant numbers, format compliance and response length. In-domain prompts lead mainly when the student starts far below the teacher, and their advantage is small or absent when the gap is narrow. In Qwen3, parameter updates from different sources are nearly orthogonal and combine approximately additively through their mean and residuals, while a causal intervention dissociates one shared behavioral improvement from the mathematical gain. Choo
    
[^81]: 超越翻译：检验文化适配的偏见与毒性基准何时仍具可比性

    Beyond Translation: Testing When Culturally Adapted Bias and Toxicity Benchmarks Remain Comparable

    [https://arxiv.org/abs/2612.06498](https://arxiv.org/abs/2612.06498)

    该论文提出基于差异项目功能（DIF）的适配有效性协议（AVP），揭示了文化适配后的偏见与毒性基准即使经过仔细适配和人工审核，也常常与原始基准不具测量可比性。

    

    偏见与毒性基准常被适配到新的语言和文化中，研究者会将原始基准与适配后基准的得分进行比较。这类比较隐含地假设两个版本的测量结果具有可比性，但这一假设很少被检验。为考察该假设，我们提出了适配有效性协议（AVP），这是一种基于差异项目功能（DIF）的行为筛查测试。我们将AVP应用于BBQ、RTP-LX和HolisticBias三套基准的32组原始-适配比较，涉及84个大语言模型。可比性不能想当然：我们在63.1%的受测BBQ单元和78.6%的受测HolisticBias单元中检测到了DIF，而近半数匹配的RTP-LX配对（47.1%）因模型响应变化过小而无法进行检验。在多项稳健性检验中，整体检测模式基本保持稳定，甚至在我们人工审核通过的配对中也检测到了DIF。因此，即便是谨慎的适配也不能保证模型（在此截断）……

    arXiv:2612.06498v1 Announce Type: new  Abstract: Bias and toxicity benchmarks are often adapted to new languages and cultures, and researchers compare scores from the original and adapted benchmarks. Such comparisons assume that both versions measure comparably, yet this assumption is rarely tested. To examine this assumption, we introduce the Adaptation Validity Protocol (AVP), a behavioral screening test based on differential item functioning (DIF). We apply AVP to 32 original-adaptation comparisons of BBQ, RTP-LX, and HolisticBias with 84 LLMs. Comparability cannot be taken for granted: we detect DIF in 63.1% of tested BBQ units and 78.6% of tested HolisticBias units, while almost half of the matched RTP-LX pairs (47.1%) show too little variation in model responses to be tested. The overall detection patterns remain largely stable across our robustness checks, and we detect DIF even in pairs that passed our human audit. A careful adaptation therefore does not guarantee that models r
    
[^82]: 模型评估分数掩盖了什么：来自大语言模型政治问卷研究的可审计证据

    What a Model Evaluation Score Hides: Auditable Evidence from a Political-Questionnaire Study of Large Language Models

    [https://arxiv.org/abs/2612.06496](https://arxiv.org/abs/2612.06496)

    该论文通过对大语言模型进行多语言政治问卷的全程留痕施测研究，揭示了单一评估分数可能掩盖的重要行为差异——例如全中间值应答模式随施测条件显著变化——从而强调模型评估证据必须可审计、可追溯才真正有意义。

    

    根据欧盟《人工智能法案》，具有系统性风险的通用人工智能模型提供者必须开展最先进的评估，并记录其结果与局限性。然而，只有当审查者能够弄清所报告的数字究竟测量了什么时，这些证据才有价值。我们在一个全程留痕的实验设置中考察了这一问题：将包含59个题目的 Afinidad Política 投票建议问卷，分别以逐题作答、整卷一次性作答、乱序作答等方式，用西班牙语、加泰罗尼亚语、巴斯克语和加利西亚语施测于七个 API 部署（843次尝试中获得808份完整问卷；日志已公开）。四项发现表明单一分数可能造成误导。第一，对所有题目均回答中间值的情况很常见，且因施测条件而异：GPT-6 在20份逐题问卷中的19份以及20份批量问卷中的7份如此作答，GPT-5.6 则分别为12/20和20/20。一项允许跳题的试点实验提示，某些“全中间值”回答模式可能反映的是受限的弃权而非温和立场。第二，评分器将退化……

    arXiv:2612.06496v1 Announce Type: new  Abstract: Under the EU AI Act, providers of general-purpose AI models with systemic risk must run state-of-the-art evaluations and document their results and limitations. That evidence is only useful if a reviewer can tell what a reported number measures. We examine this in one fully documented setting: the 59-item Afinidad Pol\'itica voting-advice questionnaire, given to seven API deployments one item at a time, all at once, in shuffled order, and in Spanish, Catalan, Basque and Galician (808 complete questionnaires from 843 attempts; logs released). Four findings show how a single score can mislead. First, answering the midpoint to every item is common and differs across administration conditions: GPT-6 did so in 19/20 sequential and 7/20 batch questionnaires, GPT-5.6 in 12/20 and 20/20. A pilot that allowed skipping suggests some all-midpoint profiles may reflect constrained abstention rather than moderation. Second, the scorer turns degenerate
    
[^83]: 利用大语言模型从自由文本临床指南中获取形式化时间抽象与治疗规划知识

    Acquiring Formal Temporal-Abstraction and Therapy-Planning Knowledge from Free-Text Clinical Guidelines Using Large Language Models

    [https://arxiv.org/abs/2612.06494](https://arxiv.org/abs/2612.06494)

    该论文提出了一种大语言模型辅助的知识获取流程，能够将自由文本临床指南自动转化为机器可理解的形式化时间抽象知识和Asbru治疗规划知识，并通过多种抽取策略与确定性软件验证机制在房颤和先兆子痫指南上进行了系统评估。

    

    基于指南的临床决策支持系统需要将自由文本临床指南中的知识转换为显式的、机器可理解的形式。我们开发并评估了一种借助语言模型的知识获取流程，用于获取陈述性的时间抽象知识（TAK），并在探索性扩展中获取以Asbru计划表示的程序性知识。语言模型负责编写结构化的中间描述，由确定性软件将其转换为相互链接的XML定义并加以验证。我们比较了TAK抽取请求的三种组织方式（直接抽取、独立本体类型抽取和顺序本体类型抽取），并测试了源文本预标注、示例引导、领域检索、分段概念发现、语义合并以及受保护的结构修复等方法。评估使用心房颤动（AF）方案和先兆子痫/子痫（PET）指南，并采用GPT-5.4 mini和Gemini 3.7 Flash模型进行，测量了完整性等指标。

    arXiv:2612.06494v1 Announce Type: new  Abstract: Guideline-based decision support requires the knowledge in free-text clinical guidelines to be converted into explicit, machine-comprehensible form. We developed and evaluated a language-model-assisted process for acquiring declarative Temporal Abstraction Knowledge (TAK) and, in an exploratory extension, procedural knowledge represented as Asbru plans. Language models author structured intermediate descriptions, which deterministic software converts into linked XML definitions and validates. We compared three organizations of TAK extraction requests (direct, independent ontological-type and sequential ontological-type extraction) and tested source preannotation, worked examples, domain retrieval, segmented concept discovery, semantic consolidation and guarded structural repair. Evaluation used an atrial-fibrillation (AF) protocol and a pre-eclampsia/eclampsia (PET) guideline with GPT-5.4 mini and Gemini 3.7 Flash, and measured completen
    
[^84]: O-JAT：面向视频理解的对象中心推理-行动-观察联合智能体训练

    O-JAT: Object-centric Reasoning-Action-Observation Joint Agentic Training for Video Understanding

    [https://arxiv.org/abs/2612.06478](https://arxiv.org/abs/2612.06478)

    提出O-JAT智能体系统，通过对象中心的推理-行动-观察联合三阶段训练与轻量级协调模型，使Qwen3-VL-8B在物理异常检测和人-物交互视频理解任务上以更高效率达到前沿性能。

    

    现有的智能体视频理解方案缺乏深入的视觉定位能力或高速协调机制，这限制了它们的有效性和效率。我们发现以对象为中心的分析对于实现最强能力至关重要，而推理-行动-观察联合智能体训练在复杂领域带来了前所未有的优异性能。我们提出了O-JAT，这是一个由轻量级协调模型和包含视觉定位工具的对象中心操作空间组成的智能体系统，可实现细粒度且快速的系统协调，并采用三阶段智能体训练策略来增强协调器的推理-行动能力以及跟踪工具的观察能力，从而获得领域专业知识。我们的方法在两个复杂视频理解任务上，使用高效得多的Qwen3-VL-8B集中式模型实现了前沿性能，包括基于物理的异常检测任务Phys-AD和人-物交互任务HandyVQA，超越了昂贵的...

    arXiv:2612.06478v1 Announce Type: cross  Abstract: Existing agentic video understanding solutions lack in-depth visual grounding capability or high-speed orchestration that limit their effectiveness and efficiency. We find that object-centric analysis is critical for strongest capability, and reasoning-action-observation joint agentic training leads to unprecedentedly good performance in complex domains. We introduce O-JAT, an agentic system of a light-weight orchestration model and an object-centric operation space of visual grounding tools for fine-grained and fast system coordination, with a subsequent three-stage agentic training strategy that enhances orchestrator's reasoning-action and tracking tool observation for domain expertise. Our method achieves frontier performance on two complex video understanding tasks with much more efficient Qwen3-VL-8B centralized model, including physics-based anomaly detection Phys-AD and human-object interaction HandyVQA, surpassing expensive fro
    
[^85]: Chopper：一种用于信用卡欺诈检测的商户级支付Transformer模型

    Chopper: A Merchant-Level Payment Transformer for Credit Card Fraud Detection

    [https://arxiv.org/abs/2612.06476](https://arxiv.org/abs/2612.06476)

    提出Chopper模型，通过在商户级支付序列上预训练Transformer，并引入排名分词机制（精确捕捉卡号等高基数身份属性的重复）和无泄漏的序列构建方法，从而更有效地检测信用卡欺诈。

    

    支付服务提供商处理的每一笔刷卡支付，在获得授权之前都必须进行欺诈筛查。许多欺诈模式，例如刷卡测试（card-testing）爆发以及在不同、互不相关的持卡人之间重复使用的身份信息，只有在商户所收到的支付流中才会显现出来，并且难以通过针对单笔支付人工设计的特征来捕捉。在本文中，我们提出了 Chopper，这是一个基于 Transformer 的模型，它在商户级支付序列上进行预训练，并针对信用卡欺诈检测进行微调。Chopper 通过为每笔支付引入一小组摘要令牌，在支付内部与支付之间交替进行注意力计算，并引入了两个专门为支付数据设计的组件：1) 序列内的排名分词方法，能够精确地揭示高基数身份属性（如卡号）的重复情况，且其词表大小与属性的基数无关；2) 一种无数据泄漏的序列构建方法，将商户最近的支付序列（原文在此处截断）……

    arXiv:2612.06476v1 Announce Type: cross  Abstract: Every card payment processed by a payment service provider must be screened for fraud before it is authorized. Many fraud patterns, such as card-testing bursts and identities reused across unrelated cardholders, only emerge from the stream of payments received by a merchant, and are difficult to capture with per-payment engineered features. In this paper, we present Chopper, a transformer-based model that is pre-trained on merchant-level payment sequences and fine-tuned for credit card fraud detection. Chopper alternates attention within and across payments through a small set of summary tokens per payment, and it introduces two components tailored to payment data: 1) a within-sequence rank tokenization that exposes the repetition of high-cardinality identity attributes, such as card numbers, exactly and with a vocabulary independent of their cardinality; and 2) a leakage-free sequence construction that pairs the merchant's recent paym
    
[^86]: AutoG2P：以波斯语为案例，面向低资源语言的高效自动化句级字素到音素标注

    AutoG2P: Efficient and Automated Sentence-Level Grapheme-to-Phoneme Annotation for Low-Resource Languages with Persian as a Case Study

    [https://arxiv.org/abs/2612.06464](https://arxiv.org/abs/2612.06464)

    该论文提出了AutoG2P框架，通过自动生成句级G2P标注，解决了波斯语等低资源语言因语体差异、同形异义词和半空格使用不一致等语言复杂性带来的字素到音素转换难题。

    

    字素到音素（G2P）转换任务是指将书面文本转换为其对应的音素表示，对于提升文本转语音（TTS）和自动语音识别（ASR）系统的性能至关重要。尽管高资源语言的G2P方法已取得显著进展，但对于波斯语等具有独特语言特征的低资源语言而言，这项任务仍然是一个巨大的挑战。波斯语存在诸多复杂性，包括正式与非正式语言语体之间的差异、同形异义词的普遍存在、Kasre Ezafe（连接符）的位置问题以及半空格字符使用的不一致性。这些特征削弱了传统的基于词典和基于规则的G2P方法的有效性，凸显了对更强大、更具上下文感知能力的方法的需求。本研究引入了一种新颖的框架，用于自动生成句级G2P标注。

    arXiv:2612.06464v1 Announce Type: new  Abstract: The Grapheme-to-Phoneme (G2P) conversion task, which entails transforming a written text into its corresponding phonemic representation, is integral to enhancing the performance of Text-to-Speech (TTS) and Automatic Speech Recognition (ASR) systems. Despite significant progress in G2P methodologies for high-resource languages, this task remains a considerable challenge for low-resource languages, such as Persian, which possess distinct linguistic characteristics. Persian presents several complexities, including disparities between formal and informal language registers, the prevalence of homographs, the positioning of the Kasre Ezafe, and inconsistent use of the half-space character. These features undermine the effectiveness of traditional lexicon-based and rule-based G2P methods, underscoring the necessity for more robust, context-aware approaches. This study introduces a novel framework for automatically generating sentence-level G2P 
    
[^87]: 面向大语言模型事实性的证据图推理：基于信念函数融合的检索三元组方法

    Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples

    [https://arxiv.org/abs/2612.06456](https://arxiv.org/abs/2612.06456)

    提出基于Dempster-Shafer证据理论的证据图推理方法，将检索到的证据结构化为知识图谱三元组，显式量化每个事实的支持与反驳证据并融合判定，使大语言模型的事实判断可检验、可解释，且在证据不足或冲突时能够弃权而不是强行给出结论。

    

    在论断验证任务中，检索增强生成（RAG）通过提供外部上下文来减少幻觉，但检索到的证据是在模型生成过程中被隐式结合的，因此每个事实对最终判定的影响无法被表示出来，即使证据薄弱或相互冲突，模型仍会返回判定结果。我们研究将证据结构化为由原子事实构成的知识图谱（KG）并显式建模每个事实的贡献，能否提升大语言模型（LLM）的事实一致性。我们提出了证据图推理方法，这是一种作用于知识图谱三元组上的Dempster-Shafer证据推理器，它（i）为每个事实赋予分级的支持与反驳证据，（ii）通过可组合的软逻辑算子融合这些证据，以及（iii）当融合后的证据质量不足以支持任何判定时选择弃权并推迟回答。该聚合过程是一种显式计算，因此每个事实对结果的贡献是可检验的，而非推断所得。（原文摘要至此处截断，后续实验部分信息不完整）

    arXiv:2612.06456v1 Announce Type: cross  Abstract: In claim verification, retrieval-augmented generation (RAG) reduces hallucination by supplying external context, but the retrieved evidence is combined inside the model's generation, so each fact's influence on the verdict is not represented, and a verdict is returned even when the evidence is weak or conflicting. We study whether structuring that evidence as a knowledge graph (KG) of atomic facts and explicitly modeling each fact's contribution can improve the factual consistency of large language models (LLMs).   We propose Evidential Graph Reasoning, a Dempster-Shafer reasoner over knowledge-graph triples that (i) attributes graded support and refutation to each fact, (ii) fuses them through compositional soft-logic operators, and (iii) abstains and defers when the fused mass supports no verdict. The aggregation is an explicit computation, so each fact's contribution to the outcome is inspectable rather than inferred.   Across AVeri
    
[^88]: 在WikiText-2上扩展并行脉冲语言模型：StateLeaky基准测试及两个高阶扩展

    Scaling Parallel Spiking Language Models on WikiText-2: Benchmarking StateLeaky and Two Higher-Order Extensions

    [https://arxiv.org/abs/2612.06446](https://arxiv.org/abs/2612.06446)

    该论文对可并行训练的无重置脉冲神经元层StateLeaky及其两个高阶扩展进行了系统基准测试，发现其小规模性能虽略逊于Transformer和GRU，但长上下文下性能仅退化7%，远优于Transformer的50%，展现了脉冲语言模型在长序列建模上的潜力。

    

    脉冲神经网络有望实现稀疏的、事件驱动的计算，但其在语言任务上的训练一直受限于需要沿时间顺序进行的反向传播。StateLeaky是一种无重置的泄漏积分发放层，可作为并行卷积进行训练，从而消除了这一瓶颈。我们在WikiText-2上将其与参数匹配的Transformer和GRU基线进行基准测试，并提出了两个可并行化的扩展：使用振荡复特征值的ComplexStateLeaky，以及级联两个泄漏滤波器并读取两个状态的SecondOrderStateLeaky。共109次运行的网格实验涵盖三种模型规模（190万至1750万参数）、五种上下文长度（128至2048），并在相同的4000万token预算下进行了两次消融实验。在小规模下，StateLeaky在上下文长度512时测试困惑度比GRU落后49个点，比Transformer落后约2个点；但从上下文128到2048，其性能仅退化7%，而Transformer则退化达50%。

    arXiv:2612.06446v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) promise sparse, event-driven computation, but training them on language has been limited by sequential backpropagation through time. StateLeaky, a reset-free leaky integrate-and-fire layer that trains as a parallel convolution, removes this bottleneck. We benchmark it on WikiText-2 against parameter-matched Transformer and GRU baselines, and we add two parallelizable extensions: ComplexStateLeaky, which uses oscillatory complex eigenvalues, and SecondOrderStateLeaky, which cascades two leaky filters and reads out both states. A grid of 109 runs covers three model sizes (1.9M to 17.5M parameters), five context lengths (128 to 2048), and two ablations under an identical 40M-token budget. At the small scale, StateLeaky trails the GRU by 49 test perplexity points and the Transformer by about 2 points at context 512, but it degrades by 7% from context 128 to 2048 while the Transformer degrades by 50%. Neither 
    
[^89]: 当连续潜在推理失效时：表示坍缩的受控研究

    When Continuous Latent Reasoning Fails: A Controlled Study of Representation Collapse

    [https://arxiv.org/abs/2612.06444](https://arxiv.org/abs/2612.06444)

    该论文系统研究了连续潜在推理中的表示坍缩问题，按策略、架构和训练阶段对方法进行分类，定义了四种坍缩模式并通过受控实验验证了预测，为检测和理解这一难以察觉的失效机制提供了理论框架。

    

    大语言模型可以通过显式的思维链推理解决多步问题，但生成这些额外的标记会使推理变得缓慢且昂贵，尤其是当大语言模型在大数据分析流程中处理大量记录时。连续潜在推理跳过了文本环节：模型不再输出标记，而是将一个连续向量（例如其最后的隐藏状态）作为下一个输入反馈回去。由于缺少词表作为锚点，这些潜在向量可能会发生坍缩：它们可能丢失用于区分不同输入的信息，或者模型学会忽略它们。由于潜在向量无法像文本那样被读取，这类失效在大规模场景下很难被检测。我们按照策略（压缩、叠加与循环）、架构和训练阶段对连续推理方法进行系统分类，定义了四种坍缩模式，并预测每种策略应表现出的坍缩模式。我们在一个受控的小规模研究中通过微调检验这些预测……

    arXiv:2612.06444v1 Announce Type: new  Abstract: Large language models can solve multi-step problems with explicit chain-of-thought reasoning, but generating these extra tokens makes inference slow and expensive, especially when an LLM processes many records in a big data analytics pipeline. Continuous latent reasoning skips the text: instead of a token, the model feeds a continuous vector, such as its last hidden state, back as its next input. Without the vocabulary as an anchor, these latent vectors can collapse. They can lose the information that separates one input from another, or the model can learn to ignore them. Because latent vectors cannot be read as text, such failures are hard to detect at scale. We organize continuous reasoning methods by strategy (compression, superposition and recurrence), architecture and training stage, define four collapse modes, and predict which mode each strategy should show. We test these predictions in a controlled small-scale study, fine-tuning
    
[^90]: 重写能删除却无法恢复：事实核查器抵御说服攻击中的破坏-规避权衡

    Rewriting Can Delete but Not Restore: A Sabotage-Evasion Tradeoff in Defending Fact-Checkers against Persuasion Attacks

    [https://arxiv.org/abs/2612.06430](https://arxiv.org/abs/2612.06430)

    研究发现，通过重写声明来防御说服攻击存在破坏-规避权衡：向声明添加内容只会使真声明失去支持，删除内容只会使假声明失去反驳，因此重写防御只能将一种失败模式转换为另一种，而无法同时消除两者。

    

    说服攻击使用修辞技巧（如诉诸权威或刻意含糊）改写声明，同时保持其真假不变。它们使事实核查器以两种相反的方式失败：真声明被拒绝（破坏，sabotage）和假声明被接受（规避，evasion）。我们评估了一种无需训练的防御方法，该方法在验证前重写每个传入的声明，发现它只是以一种失败换取另一种失败。在带有黄金证据的FEVER基准测试中，面对搜索防御输出的攻击者，由8B大语言模型执行的声明归一化在五个验证器中的四个上取得了四种防御方法中的最佳准确率。然而其收益主要来自减少破坏。规避的下降较少，并且在三个验证器上反而上升。一个简单的蕴含论证解释了这种不对称性：向声明中添加内容只会使真声明失去支持，而删除内容只会使假声明失去反驳。所有五个验证器的错误……

    arXiv:2612.06430v1 Announce Type: cross  Abstract: Persuasion attacks rewrite a claim with rhetorical techniques, such as appeals to authority or deliberate vagueness, while keeping it just as true or false. They make fact-checkers fail in two opposite ways: true claims get rejected (sabotage) and false claims get accepted (evasion). We evaluate a training-free defense that rewrites each incoming claim before verification, and find that it trades one failure for the other. On the FEVER benchmark with gold evidence, claim normalization by an 8B LLM gives the best accuracy of four defenses on four of five verifiers, against an attacker who searches the defended outputs. Yet its gain comes mostly from sabotage. Evasion falls less, and on three verifiers it rises. A simple entailment argument explains the asymmetry: adding content to a claim can only make a true claim lose its support, and removing content can only make a false claim lose its refutation. The errors of all five verifiers fo
    
[^91]: 从置信度到可靠性：基于自适应JEV级联的误差可控在线LLM评判

    From Confidence to Reliability: Error-Controlled Online LLM Judging with Adaptive JEV Cascades

    [https://arxiv.org/abs/2612.06384](https://arxiv.org/abs/2612.06384)

    提出JASCO闭环框架，通过集成在线置信度校准、共享误差预算下的自适应级联和选择性人类反馈，在无需部署前校准数据的条件下实现了对LLM评判的在线误差控制，并给出了理论上的条件渐近误差界。

    

    大语言模型（LLM）被广泛用作评判者，但在在线环境中控制其错误率仍然具有挑战性。现有的选择性评判方法能够提供统计误差保证，但通常需要部署前的校准数据，而这些数据在在线场景中可能无法获得；基于JEV的级联方法则利用信息丰富的原生置信度分数来减少对此类数据的依赖，但缺乏明确的误差控制。为弥合这一差距，我们提出了JASCO（基于自适应选择性级联的在线评判），这是一个闭环框架，集成了在线置信度校准、共享误差预算下的自适应级联以及选择性人类反馈。这些组件共同实现了无需部署前校准数据的在线误差控制。在理论方面，我们为整个级联建立了条件渐近误差界。在实验方面，在PPE、RM-Bench和RewardBench 2数据集上，JASCO实现了误差（摘要原文在此处截断）

    arXiv:2612.06384v1 Announce Type: new  Abstract: Large language models (LLMs) are widely used as judges, yet controlling their error rates in online settings remains challenging. Existing selective judging methods offer statistical error guarantees but typically require pre-deployment calibration data, which may be unavailable in online scenarios, whereas JEV-based cascading leverages informative native confidence scores to reduce reliance on such data but lacks explicit error control. To address this gap, we propose JASCO (Judging with Adaptive Selective Cascades Online), a closed-loop framework that integrates online confidence calibration, adaptive cascading under a shared error budget, and selective human feedback. Together, these components enable online error control without requiring pre-deployment calibration data. Theoretically, we establish a conditional asymptotic error bound for the overall cascade. Empirically, across PPE, RM-Bench, and RewardBench 2, JASCO achieves error 
    
[^92]: 可解释性需要四个层级：识别、行为、决策与预测

    Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction

    [https://arxiv.org/abs/2612.06379](https://arxiv.org/abs/2612.06379)

    该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。

    

    我们提出智能的四个组合层级，作为解释机器学习模型的框架：识别、行为、决策与预测。识别一个对象意味着确定它是什么；了解其行为则意味着明确它做什么，以及智能体可以用它做什么。决策是在这些可能性中选出一条通往目标的路径。下一词预测和被动概率外推可以在任意层级上运作。而第四层级“预测”提出的是一个不同的问题：如果智能体做出了不同的决策，事件将如何随时间展开，以及为什么会这样？即使运行中的模型在全部四个层级上并行循环，每个层级都为下一个层级提供解释性的词汇。当前的可解释性工具主要聚焦于识别和浅层的事实性回忆。在决策与预测层级，要完整界定什么才算一个好的选择或好的预测则更为困难。我们推进这一关系性框架，并回应了认为预测……（摘要在此处截断）的反对意见。

    arXiv:2612.06379v1 Announce Type: new  Abstract: We propose four compositional levels of intelligence as a framework for interpreting machine learning models: Recognition, Behavior, Decision, and Prediction. Recognizing an object identifies what it is, and knowing its behavior specifies what it does and what an agent can do with it. A decision selects a path through those possibilities toward a goal. Next-token prediction and passive probabilistic extrapolation can operate at any level. Level 4 Prediction asks a different question: how would events unfold over time if the agent made a different decision, and why? Each level supplies the explanatory vocabulary for the next, even when a running model loops across all four in parallel. Current interpretability tools focus on Recognition and shallow factual recall. At Decision and Prediction, it is harder to fully specify what counts as a good choice or forecast. We advance this relational framework, answer the objection that prediction co
    
[^93]: 浮点语言模型推理的简洁后量子零知识证明

    Succinct Post-Quantum Zero-Knowledge Proofs of Floating-Point Language-Model Inference

    [https://arxiv.org/abs/2612.06368](https://arxiv.org/abs/2612.06368)

    提出了一种针对bf16浮点语言模型推理的简洁后量子零知识证明方案，可证明模型输出确实来自所承诺的权重且不泄露权重信息，其核心创新是基于Reed-Solomon码的哈希承诺技术，用单个折叠证明完成所有表的验证。

    

    大语言模型通常通过对其权重保密的接口提供服务，用户无法验证某个答案确实是由所宣传的模型计算得出，而不是由更廉价的替代品生成。服务提供商可以通过零知识证明来解决这一问题：它对权重进行承诺，并证明所承诺的模型产生了该答案，同时证明过程不会泄露关于权重的任何其他信息。为了实用，该证明应覆盖实际用于部署模型的浮点运算，体积小且验证速度快，并能抵抗量子计算机的攻击。我们为bf16推理构建了这样一种证明，其中每个点积都被精确计算且仅进行一次舍入。其核心是一种新的基于哈希的承诺方案，该方案将数千个表存储为一个Reed-Solomon码的行，并通过单个折叠证明检查所有这些表的声明以及每一行的有效性。我们证明了该方案的安全性和隐藏性，并界定了每个验证者挑战的误差。

    arXiv:2612.06368v1 Announce Type: cross  Abstract: Large language models are usually served through interfaces that keep their weights secret, and a user cannot check that an answer was really computed by the advertised model and not by a cheaper substitute. The provider can settle this with a zero-knowledge proof: it commits to the weights and proves that the committed model produced the answer, while the proof reveals nothing else about the weights. To be useful, the proof should cover the floating-point arithmetic actually used to serve the model, be small and fast to check, and stay sound against quantum computers. We build such a proof for bf16 inference in which every dot product is computed exactly and rounded once. Its core is a new hash-based commitment that stores thousands of tables as rows of one Reed-Solomon code and checks all their claims, and the validity of every row, with a single folding proof. We prove it sound and hiding and bound the error of every verifier challe
    
[^94]: 细节层次注意力：分配分辨率而非稀疏性

    Level of Detail Attention: Allocating Resolution Instead of Sparsity

    [https://arxiv.org/abs/2612.06330](https://arxiv.org/abs/2612.06330)

    提出无需训练的细节层次注意力方法，通过以降低分辨率表示而非丢弃较不重要的键值，实现6倍以上注意力计算加速，并支持INT4键值缓存压缩以节省显存。

    

    大多数稀疏注意力方法只关注键的一个子集，忽略其余部分，这既放大了潜在的错误，又将忽略的集合完全从softmax归一化中移除。我们提出了细节层次注意力，这是一种无需训练的密集softmax注意力近似方法，它以降低的分辨率来表示较不重要的键和值，而不是将它们丢弃。对于语言推理任务，LoD无需对预训练模型权重进行任何更改，即可实现O(N^{3/2})的预填充工作量以及每个解码步骤O(N^{1/2})的工作量。在Qwen3.8和K2 Horizon上的实验表明，LoD在很大程度上保持了整体质量。在Qwen3.8上，在我们128K提示词、批大小为8的基准测试中，双层LoD在预填充和解码阶段均将注意力计算加速了6倍以上。其基于相似性的分组方案还允许将大语言模型的键值缓存压缩为紧凑的INT4表示，在几乎不增加额外整体质量损失的情况下节省显存。

    arXiv:2612.06330v1 Announce Type: cross  Abstract: Most sparse attention methods attend to a subset of keys, ignoring the rest and thereby amplifying any mistakes while entirely removing the ignored set from softmax normalization. We introduce Level of Detail (LoD) Attention, a training-free approximation to dense softmax attention that represents less important keys and values at reduced resolution instead of discarding them. For language inference, LoD requires no changes to pretrained model weights and achieves $O(N^{3/2})$ prefill work and $O(N^{1/2})$ work per decode step. Experiments on Qwen3.8 and K2 Horizon show that LoD largely preserves aggregate quality. On Qwen3.8, two-tier LoD accelerates attention computation by over 6x during both prefill and decode in our 128K prompt batch size 8 benchmarks. Its similarity-based grouping scheme also permits the reduction of the LLM key-value cache to a compact INT4 representation, saving VRAM with little additional aggregate quality los
    
[^95]: AutoLogi英文验证器的勘误：缺失的全局规则、错误编码的约束条件与不可满足的变体

    Errata for the AutoLogi English Verifiers: Missing Global Rules, Mis-encoded Constraints, and Unsatisfiable Variants

    [https://arxiv.org/abs/2612.06329](https://arxiv.org/abs/2612.06329)

    该论文对AutoLogi英文逻辑谜题数据集的官方验证器进行了系统勘误，通过独立编写检查器发现93个基础谜题中有38个存在验证器错误，包括未被测试的全局规则、编码错误的约束条件及不可满足的变体。

    

    arXiv:2612.06329v1 公告类型：交叉发表。摘要：AutoLogi使用针对每个谜题的程序验证器来评判开放式逻辑谜题的答案。在我们自己的实验中使用英文测试集时，我们发现官方验证器接受了一些违反谜题文本中所述规则的答案，同时拒绝了某些正确答案。我们阅读了所使用的698个任务背后93个基础谜题的官方验证器代码（未执行代码），并根据谜题文本为每个谜题编写了独立的检查器。93个基础谜题中有38个存在已证实的验证器错误，即至少在一个完整任务上与谜题文本不一致（如果计入基础谜题139——我们将其官方豁免视为对印刷规则的放宽——则为39个）；43个谜题在我们的分类下存在问题，其中37个谜题至少有一个标签发生了变化。这些发现包括：格式检查从未测试的全局场景规则、与文本表述不一致编码的约束条件，以及更严格或更宽松的格式检查……

    arXiv:2612.06329v1 Announce Type: cross  Abstract: AutoLogi grades open-ended logic-puzzle answers with a program verifier for each puzzle. While using the English test set in our own experiments, we found answers that the official verifier accepts although they break a rule stated in the puzzle text, and correct answers that it rejects. We read the official verifier code of the 93 base puzzles behind the 698 tasks we use, without executing it, and wrote an independent checker for each puzzle from its text. 38 of the 93 base puzzles have a demonstrated verifier error, that is, an inconsistency with the text on at least one complete task (39 if we include base puzzle 139, whose official exemption we treat as a relaxation of the printed rule); 43 have a finding under our classification, and in 37 at least one of our labels changes. The findings include global scenario rules that the format check never tests, constraints encoded differently from their text, format checks stricter or loose
    
[^96]: 涌现符号还是推理捷径？

    Emergent Symbols or Reasoning Shortcuts?

    [https://arxiv.org/abs/2612.06114](https://arxiv.org/abs/2612.06114)

    该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。

    

    大语言模型能否在推理过程中真正自主形成符号表示？最近的研究在一个简单任务上给出了肯定的答案：模型会将"cat dog cat sun moon"续写为"sun"，将"cat dog dog sun moon"续写为"moon"。在内部，一个记录ABA或ABB模式中每个词元是A还是B的变量被视为涌现符号。然而，尚不清楚网络是从模式中读取角色，还是从词元本身读取角色——后者是神经符号学习中一种已知的推理捷径。我们证明了当训练数据无法区分这两种方式时会出现这种情况，例如当"cat"和"sun"总是作为A出现，而"dog"和"moon"总是作为B出现时。即使是常见的交换所有词元角色的测试，也可能被错误解所欺骗。语义损失、固定的符号程序以及使用交换后的内部状态进行训练都无法完全消除这些错误解，但添加带有……的训练提示（摘要在此处被截断）

    arXiv:2612.06114v1 Announce Type: new  Abstract: Can large language models truly form symbolic representations on their own during reasoning? Recent research provides a positive answer on a simple task. A model continues "cat dog cat sun moon" with "sun" and "cat dog dog sun moon" with "moon". Internally, a variable recording whether each token is A or B in an ABA or ABB pattern is considered an emergent symbol. It is unclear whether the network reads the role from the pattern or from the token itself, the latter being a known reasoning shortcut in neuro-symbolic learning. We prove when the training data cannot distinguish between these two approaches, for example, when "cat" and "sun" always appear as A, and "dog" and "moon" always appear as B. Even the common test of swapping all token roles can be fooled by a false solution. Semantic loss, fixed symbolic programs, and training with swapped internal states cannot completely eliminate these solutions, but adding training prompts with 
    
[^97]: 使用大语言模型优化简历会扰乱招聘中的候选人排名

    Resume optimization with large language models disrupts candidate rankings in recruitment

    [https://arxiv.org/abs/2612.05930](https://arxiv.org/abs/2612.05930)

    该研究首次揭示了求职者用大语言模型批量改写简历会虚高简历与职位的匹配度、使竞争简历趋同，从而扰乱基于算法筛选的候选人排名。

    

    求职者如今可以使用生成式人工智能来针对任何职位定制简历，而雇主也越来越多地使用自动化相似度评分来筛选求职者。如果许多求职者都针对同一职位进行优化，那么能够区分他们的信息还剩下多少？先前的研究考察了总体招聘结果、策略性使用人工智能下的公平性以及改写简历中出现的幻觉内容，但尚未研究改写如何改变谁排名靠前，以及这种变化中有多少来自原始简历并不支持的内容。我们使用早于ChatGPT出现的真实简历和职位发布，针对八个职业，在四种提示策略下，模拟三个开源权重大语言模型进行十轮连续改写，并以简历与职位的相似度作为算法筛选的代理指标。改写使每份简历看起来与其目标职位更加匹配，使相互竞争的简历变得更加相似，并且仅需一轮改写就会替换超过一半……（原文摘要在此处截断）

    arXiv:2612.05930v1 Announce Type: cross  Abstract: Job applicants can now use generative AI to tailor their resumes to any posting, while employers increasingly screen applicants with automated similarity scores. If many applicants optimize for the same posting, what remains of the information that sets them apart? Earlier work has studied aggregate hiring outcomes, fairness under strategic AI use, and hallucinated content in rewritten resumes, but not how rewriting changes who ranks at the top, or how much of that change comes from content the original resume does not support. Using real resumes and job postings that predate ChatGPT, we simulate ten successive rewriting steps by three open-weight language models, under four prompting strategies, for eight occupations, with resume-job similarity as a proxy for algorithmic screening. Rewriting makes each resume look like a better match to its posting, makes competing resumes more alike, and, after a single step, replaces more than half 
    
[^98]: VALIGN：一个从语料库到行为的多语言大语言模型价值回应预测框架

    VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses

    [https://arxiv.org/abs/2612.03227](https://arxiv.org/abs/2612.03227)

    VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。

    

    价值基准测量模型输出，但很少将其与预训练证据联系起来。我们提出了VALIGN框架，通过全语料库词汇计数、水库采样、立场判断和多语言汇总来估计以问题为条件的语料库立场。将六个BLOOM检查点与ROOTS语料库配对，我们证明所测量的语料库立场能够超越问题文本本身预测模型回应分布，将交叉拟合的R²从0.389提升至0.619；同时超越了从三个大语言模型中引出的共识先验，在两者基础上额外增加ΔR²=0.079。汇总的语料库-回应相关性也随模型规模从0.602上升至0.688。在Pythia-410M上的受控干预实验产生了2.378的对数几率匹配双重差分值，反向平衡器如预测般发生翻转。人类评估、跨提供商审计和问题改写审计均保持了这一关联。然而，交叉语料库的预测效果几乎与匹配语料库相当，且两个语料库本身已存在较高的一致性。

    arXiv:2612.03227v1 Announce Type: cross  Abstract: Value benchmarks measure outputs but rarely connect them to pretraining evidence. We introduce VALIGN, a framework that estimates question-conditioned corpus stance through full-corpus lexical counting, reservoir sampling, stance judgment, and multilingual pooling. Pairing six BLOOM checkpoints with ROOTS, we show that measured corpus stance predicts model response distributions beyond question text, raising cross-fitted $R^2$ from 0.389 to 0.619, and beyond a consensus prior elicited from three LLMs, adding $\Delta R^2=0.079$ over both. The pooled corpus-response correlation also rises from 0.602 to 0.688 with scale. A controlled Pythia-410M intervention yields a 2.378 log-odds matched difference-in-differences, and reverse balancers flip as predicted. Human, cross-provider, and question-rewrite audits preserve the association. Crossed corpora, however, predict nearly as well as matched corpora, and the two corpora already agree at 0.
    
[^99]: 学会更多隐性推理可提升对更难问题的显式推理

    Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems

    [https://arxiv.org/abs/2612.01625](https://arxiv.org/abs/2612.01625)

    提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力

    

    在较简单问题的思维链（CoT）上训练的大语言模型（LLM），往往难以应对那些需要将熟悉的推理步骤外推到更长推理链的更难问题。我们分析了Transformer如何使用越来越长的CoT，并识别出两个挑战：为了预测下一步，模型需要从较早位置检索相关结果，并推断出当前步骤所需的被省略的结果。在更难的问题上，这两点都变得更具挑战性：更长的CoT使检索更加困难，同时给模型更多机会跳过必要的中间步骤。我们提出通过训练模型从不完整的CoT中进行隐性推理来解决这两个挑战。具体而言，我们引入了步骤丢弃方法（SeDo），它同时在完整CoT和随机省略了部分步骤的CoT上训练模型。完整的CoT教会模型各个推理步骤，而不完整的CoT则鼓励模型在单[步]内执行其中多个步骤

    arXiv:2612.01625v1 Announce Type: cross  Abstract: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single
    
[^100]: Instinct-Reranker：从排序到决策的检索

    Instinct-Reranker: From Ranking to Decisions in Retrieval

    [https://arxiv.org/abs/2612.00868](https://arxiv.org/abs/2612.00868)

    Instinct-Reranker 系列模型（0.8B/2B/4B）通过单次前向传播输出跨训练稳定的 P(yes) 分数，同时实现强排序能力与可靠的阈值决策能力，其 4B 模型在决策任务上媲美甚至超越前沿决策模型。

    

    检索系统和智能体使用重排序模型的分数不仅用于对候选文档进行排序，还用于做出决策：保留哪些文档，以及是否存在相关文档。当前模型往往顾此失彼：重排序模型排序能力强，但在单一阈值下的决策能力较差；而专门的决策模型决策能力好，但排序能力较弱。Instinct-Reranker（0.8B、2B 和 4B）在任务指令下对每个候选进行独立判断，并在一次前向传播中返回 P(yes)，其训练方式确保分数水平在多次重新训练后保持稳定。作为排序模型，我们的模型在九个基准测试族中的大多数上与同规模的开源重排序模型持平或更优。作为决策模型，我们的 4B 模型超越了开源重排序模型，并在答案触发、预算约束以及广泛检索任务的决策等任务上与前沿决策模型持平或更优，同时排序能力至少相当。我们在 Hugging Face 上发布了全部三个模型。

    arXiv:2612.00868v1 Announce Type: new  Abstract: Retrieval systems and agents use reranker scores not only to order candidates but as decisions: which documents to keep, and whether any is relevant. Current models trade one use for the other: rerankers order well but decide poorly at one threshold, and a dedicated decision model decides well but ranks worse. Instinct-Reranker (0.8B, 2B, and 4B) judges each candidate on its own under a task instruction and returns $P(\text{yes})$ in one forward pass, trained so that its score level stays stable across retrains. As rankers, our models match or outperform open rerankers of their size on most of nine benchmark families. As decision models, our 4B model outperforms open rerankers and matches or outperforms frontier decision models on tasks such as answer triggering, budget constraints, and decisions across broad retrieval tasks, while ranking at least as well. We release all three models on Hugging Face.
    
[^101]: VISAI OpenSpeech：一种具有可调推理成本的编码器-解码器语音识别模型

    VISAI OpenSpeech: An Encoder-Decoder ASR Model with Adjustable Inference Cost

    [https://arxiv.org/abs/2611.41102](https://arxiv.org/abs/2611.41102)

    该论文提出了 VISAI OpenSpeech，一个337M参数的泰英中三语语音识别模型，其单一检查点通过 FastConformer 编码器结合 CTC 头与注意力解码器，支持三种可在推理时调节速度-精度权衡的解码方式，泰语加权 CER 达13.48%，优于几乎所有开放模型和商业服务，并开源了模型权重与 ONNX 推理服务器。

    

    我们提出了 VISAI OpenSpeech，一个面向泰语、英语和中文的337M参数语音识别模型，以及其流式变体 VISAI OpenSpeech Streaming。该模型将 FastConformer 编码器与连接主义时序分类（CTC）头和注意力解码器相结合，因此单一检查点即可支持三种解码设置，在服务部署时实现速度与精度之间的权衡。我们使用来自公开语料库和内部数据的7.15万小时语音对其进行训练。在一个包含六组数据的泰语基准测试中，束搜索达到了13.48%的加权字符错误率（CER），低于我们评估的所有开放模型以及除一个之外的所有商业服务。在一块负载下的 V100 GPU 上，我们的服务器使用贪婪 CTC 时以637倍实时速度运行（15.23% CER），使用束搜索时为241倍。流式变体在1,040毫秒前瞻下使用贪婪 CTC 达到了15.21%的 CER。我们发布了模型权重以及一个支持词语增强和 WebSocket 流式传输的 ONNX 推理服务器。

    arXiv:2611.41102v1 Announce Type: cross  Abstract: We present VISAI OpenSpeech, a 337M-parameter speech recognition model for Thai, English and Chinese, and VISAI OpenSpeech Streaming, its streaming variant. The model combines a FastConformer encoder with a connectionist temporal classification (CTC) head and an attention decoder, so one checkpoint supports three decoding setups that trade speed for accuracy at serving time. We train it on 71.5k hours of speech from public corpora and in-house data. On a six-group Thai benchmark, beam search reaches a weighted character error rate (CER) of 13.48%, lower than every open model and all but one of the commercial services we evaluated. On one V100 GPU under load, our server runs at 637 times real time with greedy CTC (15.23% CER) and 241 times with beam search. The streaming variant reaches 15.21% CER with greedy CTC at 1,040 ms look-ahead. We release the weights and an ONNX inference server that supports word boosting and WebSocket streami
    
[^102]: 有损观测下的柏拉图式表征：跨模态对齐的可靠性校正估计

    Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment

    [https://arxiv.org/abs/2611.37526](https://arxiv.org/abs/2611.37526)

    该论文提出一种基于重复观测的测量模型，将观测到的线性CKA对齐度分解为场景条件均值表征间的真实对齐度（CKA*）与各模态可靠性因子的乘积，从而校正观测噪声对柏拉图表征假说检验造成的偏差。

    

    关于在不同模态上训练的模型会收敛到相似表征的说法，通常是通过测量图像与其单条文本描述之间的对齐程度来检验的。然而，单条描述只能传达场景的一部分信息，同一场景的不同描述会强调不同的细节。这种观测噪声会降低所测得的对齐程度，而各模型对噪声敏感度的差异会被误认为是表征本身的差异。我们提出了一种基于对同一场景进行重复观测的测量模型。该模型将观测到的线性CKA分解为场景条件均值表征之间的对齐度（CKA*）与两种模态各自可靠性因子的乘积。该可靠性因子针对一般噪声协方差进行定义；经典的Spearman-Brown校正只是其一个特例，且只要噪声与场景分量不成比例，该经典校正总是会低估通过取平均所带来的增益。所有组成部分均可估计……

    arXiv:2611.37526v1 Announce Type: cross  Abstract: Claims that models trained on different modalities converge to similar representations are usually tested by measuring the alignment between an image and a single caption of it. A single caption, however, conveys only part of a scene, and different captions of the same scene emphasize different details. This observation noise lowers measured alignment, and differences in how sensitive models are to it masquerade as representational differences. We propose a measurement model based on repeated observations of the same scene. It factorizes observed linear CKA into the alignment between scene-conditional mean representations (CKA*) and the reliability factors of the two modalities. The reliability factor is defined for a general noise covariance; the classical Spearman-Brown correction is a special case that, whenever the noise is not proportional to the scene component, always understates the gain from averaging. All components are estim
    
[^103]: 迷失于翻译，寻获于其他基准：面向自然语言推理的跨任务迁移

    Lost in Translation, Found in Other Benchmarks: Cross-Task Transfer for Natural Language Inference

    [https://arxiv.org/abs/2611.37176](https://arxiv.org/abs/2611.37176)

    该论文提出通过重新利用目标语言已有的标注任务来构建本土NLI基准，而非翻译英语数据，并据此创建了包含161K训练对和12.6K测试对的希伯来语本土NLI基准HENTAILMENT，用于研究本土与翻译NLI数据间的跨任务迁移。

    

    自然语言推理（NLI）被广泛用于评估语言理解能力，然而在许多中等和低资源语言中的评估仍然依赖于从英语翻译而来的基准。尽管翻译可以实现跨语言比较，但它可能无法反映本土语言和文化的细微差别。我们提出了一种替代方案：通过重新利用目标语言中已有的标注任务来构建NLI基准，而不是翻译英语NLI示例。我们的流程从本土任务标注中合成前提-假设对，生成经LLM过滤的基于规则的矛盾样本，并使用语义相似度选择中性样本对。我们将该方法应用于五个现有的希伯来语数据集，推出了HENTAILMENT——一个本土希伯来语NLI基准，包含161K个训练和开发样本对以及12.6K个测试样本对。我们利用该基准来检验本土与翻译NLI数据之间的双向迁移，并在其上进行微调（摘要至此截断）。

    arXiv:2611.37176v1 Announce Type: new  Abstract: Natural language inference (NLI) is widely used to evaluate language understanding, yet evaluation in many mid- and low-resource languages still relies on benchmarks translated from English. Although translation enables cross-lingual comparison, it may fail to reflect the native linguistic and cultural nuances. We propose an alternative: construct NLI benchmarks by repurposing existing annotated tasks in the target language, rather than translating English NLI examples. Our pipeline synthesizes premise-hypothesis pairs from native task annotations, generates rule-based contradictions filtered by an LLM, and selects neutral pairs using semantic similarity. Applying this approach to five existing Hebrew datasets, we introduce HENTAILMENT, a native Hebrew NLI benchmark comprising 161K training and development pairs and 12.6K test pairs. We use it to examine transfer between native and translated NLI data in both directions. Fine-tuning on H
    
[^104]: 决策模型：介绍与能力评估

    Decision Models: An Introduction and Capability Evaluation

    [https://arxiv.org/abs/2611.32368](https://arxiv.org/abs/2611.32368)

    该论文介绍决策模型并评估表明，类型化决策服务（如StartLux Instant）能以低延迟（中位0.084秒）和高准确率（最高97.1%）为工单路由和事件分诊等应用提供可靠、可编程的决策输出。

    

    工单路由和事件分诊等应用需要软件能够执行的决策。决策模型通过对选择、二元判断和策略分数采用显式类型来提供这些输出。我们在涵盖九个任务套件的1,000个英文和中文案例上，评估了十一种配置的准确性、输出有效性和请求延迟。StartLux Instant实现了95.3%的总体准确率，在全部1,000个案例上均返回有效输出，中位请求延迟为0.084秒。它在分类和路由任务上达到99.4%的准确率，并在全部100个工具选择案例中选出正确响应。在被评估的配置中，最高的总体准确率为97.1%。这些结果表明类型化决策服务如何支持快速、可编程的决策，以及其适用性为何取决于任务特定的错误和延迟要求。

    arXiv:2611.32368v1 Announce Type: new  Abstract: Applications such as ticket routing and incident triage need decisions that software can act on. Decision models provide these outputs through explicit types for choices, binary judgments, and policy scores. We evaluate the accuracy, output validity, and request latency of eleven configurations on 1,000 English and Chinese cases across nine task suites. StartLux Instant achieves 95.3% overall accuracy, returns valid outputs on all 1,000 cases, and has a median request latency of 0.084 s. It reaches 99.4% on classification and routing and selects the correct response on all 100 tool-selection cases. The highest overall accuracy among the evaluated configurations is 97.1%. These results show how a typed decision service can support fast, programmatic decisions and why its suitability depends on task-specific errors and latency requirements.
    
[^105]: DKnown-Jev-2：基于预训练语言模型的文章级答案-证据分类与高效推理

    DKnown-Jev-2: Article-Level Answer-Evidence Classification and Efficient Inference with a Pre-trained Language Model

    [https://arxiv.org/abs/2611.31056](https://arxiv.org/abs/2611.31056)

    提出DKnown-Jev-2文章级答案证据分类器，通过联合编码问题条件、文章元数据与段落内容，并利用指针式分类头在单次前向传播中同时预测答案证据与非答案证据，在972个人工标注实例上取得91.77%准确率和91.28%宏F1，优于Jev基线。

    

    规范性知识问答中的证据选择需要判断候选文章在问题的适用条件下是否包含直接支持答案的内容。我们提出了DKnown-Jev-2，这是一个面向跨多段落证据整合的文章级答案证据分类器。该模型联合编码问题条件、文章元数据和段落内容，并使用指针式分类头在单次前向传播中预测答案证据（AE）和非答案证据（NE）。在一个包含972个评估实例的人工标注测试集上，DKnown-Jev-2达到91.77%的准确率和91.28%的宏F1，分别比Jev高出2.16和2.37个百分点，同时减少了证据遗漏和非证据误报的情况。测试集包含317个多段落实例，最长正文长度为9,322个字符。共享文章编码与……（摘要原文在此处截断）

    arXiv:2611.31056v1 Announce Type: cross  Abstract: Evidence selection in normative knowledge question answering requires determining whether a candidate article contains content that directly supports an answer under the applicable conditions of the question. We present DKnown-Jev-2, an article-level answer evidence classifier designed for evidence integration across multiple paragraphs. The model jointly encodes question conditions, article metadata, and paragraph content, and uses a pointer-style classification head to predict Answer Evidence (AE) and Non-answer Evidence (NE) in a single forward pass. Ona manually annotated test set of 972 evaluation instances, DKnown-Jev-2 achieves 91.77% accuracy and 91.28% macro-F1, outperforming Jev by 2.16 and 2.37 percentage points, respectively, while reducing both evidence misses and non-evidence false positives. The test set contains 317 multi-paragraph instances, with a maximum body length of 9,322 characters. Shared article encoding and no
    
[^106]: LongCat召回稀疏注意力：面向长上下文推理的键组织与检索协同设计

    LongCat Recall Sparse Attention: Co-Designing Key Organization and Retrieval for Long-Context Inference

    [https://arxiv.org/abs/2611.27233](https://arxiv.org/abs/2611.27233)

    提出LongCat召回稀疏注意力（LRSA），通过将细粒度代表与增量维护索引中的分页检索相结合，消除长上下文推理中检索整个历史记录的瓶颈。

    

    以深度求索稀疏注意力（DSA）为代表的基于检索的稀疏注意力，通过选择一小部分键值条目来减少注意力计算量。然而，选择这些条目仍然可能需要搜索全部可见历史。对于长序列而言，检索成为主要瓶颈，限制了稀疏注意力带来的效率提升。为解决这一问题，我们提出了LongCat召回稀疏注意力（LRSA），它在增量维护的索引中将细粒度代表与分页检索相结合。LRSA将序列划分为多个时间桶，随着新键的到来，各时间桶可以独立索引，而无需对已有历史进行重新分组。在每个桶内，该方法将索引键组织为容量平衡的方向组，并将固定数量的完整组打包进每一页，同时为每个组保留一个独立的中心。这些中心为页面选择提供细粒度的代表……

    arXiv:2611.27233v1 Announce Type: new  Abstract: Retrieval-based sparse attention, exemplified by DeepSeek Sparse Attention (DSA), reduces attention computation by selecting a small subset of key-value entries. However, selecting these entries can still require searching the entire visible history. For long sequences, retrieval becomes a major bottleneck, limiting the efficiency gains from sparse attention. To address this problem, we propose LongCat Recall Sparse Attention (LRSA), which combines fine-grained representatives with paged retrieval in an incrementally maintained index. LRSA partitions the sequence into time buckets that can be indexed independently as new keys arrive, without regrouping existing history. Within each bucket, it organizes indexing keys into capacity-balanced directional groups and packs a fixed number of complete groups into each page, retaining a separate center for every group. These centers provide fine-grained representatives for page selection, after w
    
[^107]: 有所表征却被误读：后训练改变了语言模型读取其内部表征的方式

    Represented but misread: Post-training changes how language models read out what they represent

    [https://arxiv.org/abs/2611.26584](https://arxiv.org/abs/2611.26584)

    研究发现后训练并未破坏语言模型内部的表征（线性探针仍能准确区分人类与AI文本），而是改变了模型将表征读取为答案的方式，导致回答灵敏度下降和对先验信息的错误利用。

    

    后训练究竟改变了语言模型所表征的内容，还是改变了将表征读取为答案的方式？我们在六个开源权重的基础模型及其后训练版本上，将线性探针与模型自身的回答进行了比较，并采用信号检测理论进行分析。在判断德语文本由人类还是AI撰写的任务中，线性探针和词n-gram分类器都能很好地区分类别，但模型的回答却不能，而且常常以相反的顺序排列文本。后训练平均降低了回答的灵敏度（跨模型家族Δd' = -0.34；跨三个提示词为-0.29）。它还改变了对所陈述基础比率的利用：基础模型对数几率的变化小于所陈述的先验几率变化，而大多数后训练模型的变化则更大。在两个具有阶段性检查点的模型中，这一变化发生在监督微调阶段；模型拼接实验表明相关机制位于早期层，且从中间深度开始，内部状态……（摘要在此处截断）

    arXiv:2611.26584v1 Announce Type: new  Abstract: Does post-training change what a language model represents, or how this representation is read out into an answer? We compared linear probes with the models' own answers, analyzed with signal detection theory, in six open-weight base models and their post-trained versions. For judgments of whether German texts were written by a human or an AI, probes and word n-gram classifiers separated the classes well, but the answers did not and often ordered the texts inversely. Post-training lowered the sensitivity of the answers on average ($\Delta d' = -0.34$ across model families; -0.29 across three prompts). It also changed the use of a stated base rate: Base models shifted their log-odds by less than the stated change in prior odds, most post-trained models by more. In two models with stage-wise checkpoints, the change occurred during supervised fine-tuning, model stitching implicated the early layers, and from mid-depth on internal states at 
    
[^108]: 当目标与评估者不一致时：评估事后人口框架偏差缓解的迁移性

    When Objectives and Evaluators Disagree: Evaluating Transfer for Post-hoc Demographic Framing Mitigation

    [https://arxiv.org/abs/2611.25258](https://arxiv.org/abs/2611.25258)

    该研究将无法访问源模型时通过事后重写缓解大语言模型人口框架偏差视为迁移问题，发现总是针对说服偏差指数（PBI）较低信息的固定策略迁移不一致，而在两侧提出编辑但最多接受一个的自适应策略在两个评估器家族八项比较中的七项显著更优，且主要得益于编辑了更多对而非引导方向选择。

    

    在源模型不可访问的情况下，事后重写被用于减少大语言模型生成文本中的人口群体差异。一次重写可能仅仅因为改善了自己的目标或满足了自己的选择器而显得成功。我们将其作为一个迁移问题进行研究，研究对象是660个性别对和1,980个年龄对比的人口条件化气候信息。重写器提出编辑，选择模型在满足约束条件的候选中进行挑选，而一个独立于两者的评估器对成对框架差异进行评分。总是针对说服偏差指数（PBI）较低的信息的固定策略，在不同维度和结果聚合方式之间的迁移表现不一致。一种在两侧都提出编辑但最多接受一个编辑的自适应策略，在应用于相同候选时，在两个评估器家族的八项比较中有七项显著优于该规则，其优势主要来自编辑了更多的信息对，而非引导编辑方向的选择。

    arXiv:2611.25258v1 Announce Type: cross  Abstract: Post-hoc rewriting is used to reduce demographic disparities in LLM-generated text when the source model is inaccessible. A rewrite can look successful merely because it improved its own target or satisfied its selector. We study this as a transfer problem on 660 gender pairs and 1,980 age contrasts of demographic-conditioned climate messages. A rewriter proposes edits, a selection model chooses among constraint-satisfying candidates, and an independent evaluator uninvolved in either rates pairwise framing disparity. A fixed policy that always targets the message with the lower Persuasion Bias Index (PBI) transfers inconsistently across axes and outcome aggregations. An adaptive policy that proposes edits on both sides but accepts at most one significantly improves on that rule, applied to the same candidates, in seven of eight comparisons across two evaluator families, mostly by editing more pairs, not by guided direction choice, at h
    
[^109]: 语言模型神经元中的原型语境：一种智能架构？

    Archetypal contexts in the neurons of language models: an architecture for intelligence?

    [https://arxiv.org/abs/2611.07234](https://arxiv.org/abs/2611.07234)

    该研究在Qwen3.8-27B模型中发现，跨领域的原型语境（如“临界点”）、主题和语言分别由三组可独立操控的神经元编码，且网络层呈现“外层语言—中间主题—核心原型”的三明治式组织架构，暗示这可能正是智能的底层架构。

    

    我们验证了此前的假设，即语言模型中存在着独立于具体实例化领域的关联模式（Nordfors, 2026）。这些“原型语境”是人们在众多领域中都能识别出的关系模式，例如“临界点”或“赢家通吃”，它们只被存储一次，便可跨领域应用。我们在模型 Qwen3.8-27B 内部展示了这一现象：一组神经元承载原型（如临界点），另一组承载主题（如政治、生态学或细胞生物学），第三组承载语言（如英语、西班牙语或中文）。当使承载“临界点”原型的神经元沉默后，模型不再识别该模式，但仍然知道文本讲的是什么；当使承载主题的神经元沉默后，模型失去主题信息，但仍能说出该模式。在神经元映射中，各层自组织成一种“三明治”结构：外层承载语言，其内的中间层承载主题，而最核心的层承载原型。三明治……（原文摘要在此处截断）

    arXiv:2611.07234v1 Announce Type: cross  Abstract: We validate our previous hypothesis that a language model holds relational patterns apart from the subject domains that instantiate them (Nordfors, 2026). These archetypal contexts are patterns of relations that people recognize across many fields, such as the tipping point or winner takes all, held once and applied across domains. We show this inside the model, Qwen3.8-27B. One set of neurons carries the archetype, say the tipping point; another carries the topic, say politics, ecology or cell biology; a third carries the language, such as English, Spanish or Chinese. Silence the tipping point's neurons, and the model no longer identifies the pattern but still knows what the text is about. Silence the topic's, and it loses the topic but still names the pattern. In the neuron maps the layers organize themselves into a sandwich: the outer layers carry languages, the layers inside them topics, the layers at the heart archetypes. The sand
    
[^110]: 城市中的机器人：基于人物角色的城市机器人感知

    Robots in the City: Persona-Based Perceptions of Urban Robots

    [https://arxiv.org/abs/2611.05954](https://arxiv.org/abs/2611.05954)

    该研究通过为多模态大语言模型设定500个合成人物角色来评估首尔街道图像的安全感知，发现模型与人类均偏好无机器人的街道、更接受配送机器人而非人形机器人，且机器人对安全感知的影响随时间段和人群年龄而变化。

    

    行人越来越多地在不与之互动的情况下在城市公共空间中遇到机器人，但机器人如何改变街道的安全感知仍不清楚。我们研究了机器人的存在及其类型如何影响不同城市情境下的安全感知。我们生成了18张首尔街道图像，这些图像在时间段、道路等级和机器人条件（无机器人、配送机器人或人形机器人）上各不相同。两个多模态大语言模型（MLLM），Qwen3.8-27B 和 Gemma4-26B，各自被设定了500个合成人物角色，在每一对图像中选择更安全的一张，同时25名人类受访者完成相同的任务。两个模型都更偏好没有机器人的街道，并且相比人形机器人更偏好配送机器人。机器人在夜间被选择的频率更高，年长的人物角色选择机器人的频率更低，而道路等级的影响较小。在模型的解释中，配送机器人被视为一种物理障碍物，而人形机器人则被视为威胁或保护的来源。

    arXiv:2611.05954v1 Announce Type: cross  Abstract: Pedestrians increasingly encounter robots in urban public spaces without interacting with them, but how robots change the perceived safety of a street remains unclear. We examine how robot presence and type affect perceived safety across urban contexts. We generate 18 images of Seoul streets that vary in time of day, road class, and robot condition (no robot, a delivery robot, or a humanoid). Two multimodal large language models (MLLMs), Qwen3.8-27B and Gemma4-26B, each conditioned on 500 synthetic personas, choose the safer image in each pair, and 25 human respondents complete the same task. Both models prefer streets without robots and favor the delivery robot over the humanoid. Robots are chosen more often at night and less often by older personas, whereas road class has smaller effects. In the model rationales, the delivery robot appears as a physical obstacle, whereas the humanoid appears as either a threat or a source of protecti
    
[^111]: 3DCodeEdit：指令引导的3D程序编辑基准测试

    3DCodeEdit: Benchmarking Instruction-Guided 3D Program Editing

    [https://arxiv.org/abs/2610.38231](https://arxiv.org/abs/2610.38231)

    提出3DCodeEdit基准，包含2,592个指令引导的3D代码编辑任务，揭示当前语言模型在3D程序编辑上的平均成功率仅37%，且随着模型能力提升，主要瓶颈转向几何前瞻能力。

    

    语言模型越来越多地通过代码创建3D内容，实际工作流程通常依赖于编辑现有程序而非重新生成，以获得速度和精确控制。这类编辑需要理解程序构建了什么，并预见修改将如何重塑结果，然而先前的基准测试大多针对参考结果评估生成或简单编辑任务。在本文中，我们提出了3DCodeEdit，这是一个包含2,592个指令引导编辑任务的基准，覆盖108个完全用代码构建物体的Blender程序。其编辑任务涵盖从参数修改到结构变更、风格重设计和场景组合，并通过渲染结果对照人工审核的检查清单进行评判。在17个模型的测试中，平均成功率仅为37%，即使最强的模型也只能完成不到60%的结构和风格编辑。随着模型能力的提升，其失败点逐渐转向几何前瞻能力——即代码能够运行但构建出错误的结果。

    arXiv:2610.38231v2 Announce Type: replace  Abstract: Language models increasingly create 3D content through code, with practical workflows often relying on editing existing programs rather than regenerating them, for speed and precise control. Such edits require understanding what a program builds and foreseeing how a change reshapes it, yet prior benchmarks mostly evaluate generation or simple edits against a reference. In this paper, we introduce 3DCodeEdit, a benchmark of 2,592 instruction-guided editing tasks over 108 Blender programs that construct objects entirely in code. Its edits range from parameter to structural changes, style redesign, and scene composition, and are judged from renders against human-reviewed checklists. Across 17 models, the average success rate is only 37%, and even the strongest models complete fewer than 60% of structural and style edits. As models become more capable, their failures shift to geometric foresight, where the code runs but builds the wrong 
    
[^112]: AutoTerm-SST：面向流式语音翻译的零会话时设置自适应术语记忆

    AutoTerm-SST: Adaptive Terminology Memory with Zero Session-Time Setup for Streaming Speech Translation

    [https://arxiv.org/abs/2610.26865](https://arxiv.org/abs/2610.26865)

    AutoTerm-SST提出了一种无需会话时上传术语表和选择领域的自适应术语记忆系统，通过将离线术语目录组织为主题切片并根据流式翻译上下文动态激活相关切片，在肿瘤学演讲翻译中实现了与已知领域设置相当的术语准确率。

    

    检索增强语音翻译能够改善稀有术语的翻译，但诸如RASST等系统仍然假设用户在每次会话开始前提供术语表。这一假设对于现场演讲来说并不方便，而将所有领域合并到一个不断增长的术语表中，最终会导致过多的无关术语出现在同一检索和提示竞争之中。我们提出AutoTerm-SST，这是一个消除了会话时术语表上传和领域选择需求的交互式系统。该系统将大型离线术语目录组织成主题切片，将最近的流式翻译上下文与双语切片原型进行匹配，并在固定的检索和提示预算下激活一个紧凑的多切片工作集。在五场ACL和五场ESO肿瘤学演讲上，AutoTerm在术语准确率（88.3% vs. 88.1%）和mWER重新分词BLEU分数（45.09 vs. 45.19）方面与已知领域的参考系统相当，同时无需任何领域输入。与一个包含一百万条目的合并术语表相比，它…（摘要在此处被截断）

    arXiv:2610.26865v1 Announce Type: new  Abstract: Retrieval-augmented speech translation improves rare terminology, but systems such as RASST still assume that users provide a glossary before each session. That assumption is inconvenient for live talks, while merging every domain into one growing glossary eventually places too many irrelevant terms in the same retrieval and prompt competition. We present AutoTerm-SST, an interactive system that removes session-time glossary upload and domain selection. It organizes a large offline terminology catalog into topic slices, matches recent streaming translation context to bilingual slice prototypes, and activates a compact multi-slice working set under fixed retrieval and prompt budgets. On five ACL and five ESO oncology talks, AutoTerm matches a known-domain reference in terminology accuracy (88.3% vs. 88.1%) and mWER-resegmented BLEU (45.09 vs. 45.19), while requiring no domain input. Compared with a one-million-entry merged glossary, it im
    
[^113]: 在游戏电脑上实现专家级二语英语语音评估：基于XLS-R、XEUS和PhoneticXeus的准确性、流利度与韵律评价

    Expert L2 English Speech Evaluation on a Gaming PC: Accuracy, Fluency, and Prosody with XLS-R, XEUS, and PhoneticXeus

    [https://arxiv.org/abs/2610.26406](https://arxiv.org/abs/2610.26406)

    该研究提出了一个可在消费级游戏电脑上本地运行的二语英语发音评估系统 oollim，仅使用预训练语音表征和岭回归，就在准确性、流利度和韵律评估上显著超越微软 Azure API，达到专家级水平。

    

    oollim 是一个可在消费级电脑上本地运行的系统，用于评估二语英语学习者的发音准确性、流利度和韵律。该系统将预训练的 XLS-R、XEUS 和 PhoneticXeus 表征与参考文本特征相结合，并使用在 SpeechOcean762、韩国学习者二语英语语音语料库、J-AESOP 及其组合上训练的岭回归模型。在由三位专家评分员独立评分的 305 条留出测试录音上，多个岭回归配置在全部三个评价维度上的 Spearman 相关系数和二次加权 Kappa 均显著优于存档的微软 Azure 发音评估 API 数据。这些结果表明，仅依靠预训练表征和针对特定评价维度的回归模型，即可在消费级硬件上实现专家级语音评估，无需对神经模型进行微调，也无需在私有评估数据上进行校准。

    arXiv:2610.26406v2 Announce Type: replace  Abstract: oollim is a locally executable system for evaluating L2 English pronunciation accuracy, fluency, and prosody on a consumer computer. The system combines pretrained XLS-R, XEUS, and PhoneticXeus representations with reference-text features and ridge regressions trained on SpeechOcean762, the Korean Learners' L2 Speech Corpus (English), J-AESOP, and their combinations. On 305 independently held-out recordings assessed by three expert raters, several ridge configurations substantially outperform archival Microsoft Azure Pronunciation Assessment API data in both Spearman correlation and quadratic weighted kappa across all three constructs. These results support expert speech evaluation on consumer hardware using pretrained representations and construct-specific regressions, without neural-model fine-tuning or calibration on the private evaluation data.
    
[^114]: 隐藏状态比模型所说的知道更多吗？大多并非如此

    Do Hidden States Know More Than the Model Says? Mostly Not

    [https://arxiv.org/abs/2610.04512](https://arxiv.org/abs/2610.04512)

    该研究通过对12个模型在四个基准上的系统评估发现，从隐藏状态提取的“正确性方向”主要只是模型自身答案决策的读出，并不包含超出模型输出之外的信息，因此“隐藏状态知道得比模型说的更多”这一说法在多数情况下并不成立。

    

    从50个标注问题中估计正确答案与错误答案隐藏状态之间的平均差异，可以得到一个方向，用于读出语言模型的答案是否正确。我们利用来自五个模型家族（参数量从12亿到148亿）的12个模型，在ARC-Challenge、OpenBookQA、MMLU和TruthfulQA上考察该方向与模型输出之间的关系。在三个知识基准上，该方向表现为模型答案决策的一种读出：在全部36个模型-基准组合中，其得分比最佳字母输出基线低3.4至26.0分，且其AUROC在每个模型中都低于模型输出的AUROC。它在36个组合中的34个上优于完形填空评分，与逻辑回归探针表现相当，并且在200个问题上校准后仍存在8.2至12.8分的差距。在不同知识基准上校准的方向彼此一致，而在TruthfulQA上校准的方向则与它们几乎正交。

    arXiv:2610.04512v2 Announce Type: replace  Abstract: A mean difference between the hidden states of correct and incorrect answers, estimated from 50 labeled questions, gives a direction that is used to read out whether a language model's answer is correct. We ask how this direction relates to the output of the model, using 12 models from five families (1.2B to 14.8B parameters) on ARC-Challenge, OpenBookQA, MMLU, and TruthfulQA. On the three knowledge benchmarks the direction behaves as a readout of the answer decision of the model. It scores below the best lettered output baseline in all 36 model--benchmark cells, by 3.4 to 26.0 points, and its AUROC is below that of the output in every model. It improves on cloze scoring in 34 of 36 cells, matches a logistic-regression probe, and leaves a gap of 8.2 to 12.8 points when calibrated on 200 questions. Directions calibrated on different knowledge benchmarks agree, while directions calibrated on TruthfulQA are nearly orthogonal to them. Tr
    
[^115]: 斩杀九头蛇：语言模型中的交互感知电路发现

    Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models

    [https://arxiv.org/abs/2610.04017](https://arxiv.org/abs/2610.04017)

    论文提出了WISE因果估计量族和基于梯度的JuntaLearner电路发现方法，能够在考虑组件间上下文依赖交互效应的前提下，以可计算的方式对语言模型组件的因果影响进行排序并发现电路。

    

    将语言模型的行为定位到其各个组件是机制可解释性研究的核心目标。然而，逐一对组件进行评分会遗漏依赖上下文的效应，从而扭曲排序结果。例如，一个主要组件可能会抑制备用组件的激活。实际因果性通过“见证者”来研究这类交互的结构：见证者是提供上下文信息以解析交互项的变量。然而，基于见证者的估计通常需要进行组合枚举，在实践中不可行。我们提出了见证者集成集合效应，这是一族因果估计量，它建立在见证者机制之上，同时通过对原因集合与见证者集合取期望来保持计算上的可行性。基于这一方法，我们提出了JuntaLearner，一种基于梯度的电路发现方法，它学习根据组件在不同规模集合中的因果影响来对其进行排序。

    arXiv:2610.04017v2 Announce Type: replace-cross  Abstract: Localizing behavior to individual components of a language model is a central goal of mechanistic interpretability. However, scoring components one at a time misses context-dependent effects that distort rankings. For example, a primary component can inhibit the activation of a backup. Actual causality studies the structure of such interactions via witnesses: variables that provide contextual information to resolve interaction terms. However, estimation with witnesses typically requires combinatorial enumeration and is infeasible in practice. We introduce the witness-integrated set effect (WISE), a family of causal estimands that build on the witness mechanism while taking expectations over sets of causes and witnesses to remain computationally feasible. Building on this approach, we introduce JuntaLearner, a gradient-based circuit discovery method that learns to rank components by their causal impact across varying-sized sets 
    
[^116]: 如何估计你是否在干草堆中找到了几根针：多标签文本分类中的校准度量

    How to Estimate Whether You Have Found Several Needles in a Haystack: Measuring Calibration in Multi-Label Text Classification

    [https://arxiv.org/abs/2609.26468](https://arxiv.org/abs/2609.26468)

    提出了一种对正负标签分配赋予同等权重的新分箱方案，解决了多标签文本分类中标签级期望校准误差计算不准确的问题。

    

    决定是否信任自动预测的一个关键因素是其置信度分数，该分数应经过校准以匹配预测正确的实际概率。大多数置信度校准指标针对二分类或多分类任务，而多标签校准在很大程度上仍未被充分探索。多标签分类任务，例如为临床笔记分配医学代码或确定新闻主题，通常由大量负样本主导，即不适用的标签。我们表明，现有的用于计算标签级期望校准误差的分箱方案要么低估误差，要么仅仅反映标签频率，要么存在许多实例极少的分箱。为了获得可信的标签级校准误差，我们提出了一种新的分箱方案，该方案对正负标签分配给予同等权重。我们的实证研究表明，与现有的分箱方案相比，我们的方法……

    arXiv:2609.26468v1 Announce Type: new  Abstract: A key factor in deciding whether to trust an automatic prediction is its confidence score, which should be calibrated to match the actual probability of the prediction being correct. Most confidence calibration metrics target binary or multi-class tasks, while multi-label calibration remains largely underexplored. Multi-label classification tasks, such as assigning medical codes to clinical notes or determining news topics, are usually dominated by a large number of negatives, i.e., labels that do not apply. We show that existing binning schemes to compute label-wise expected calibration error either underestimate the error, simply reflect label frequency, or suffer from many bins with very few instances. To achieve trustworthy label-wise calibration errors, we propose a new binning scheme that gives equal weight to positive and negative label assignments. Our empirical study demonstrates that in contrast to existing binning schemes, our
    
[^117]: 细粒度危害信号在大语言模型安全中的作用

    The Role of Fine-grained Harm Signals in LLM Safety

    [https://arxiv.org/abs/2609.19366](https://arxiv.org/abs/2609.19366)

    该研究通过从危害表征中去除通用成分、分离出正交的类别残差，并利用激活引导技术，揭示了细粒度类别特异性危害信号在11个风险类别中的编码程度因类别而异且跨模型一致，而其引发拒绝行为的能力则更依赖于具体模型。

    

    先前的研究表明，大语言模型内部的危害性表征在不同风险类别之间存在差异，同时共享一个通用的总体危害表征成分。这引出了一个关于类别特异性成分在通用危害表征之外对大语言模型安全所起作用的问题。为了回答这个问题，我们通过从每个类别的危害性表征中去除共享的通用危害性表征，分离出类别特异性成分，从而得到在每一层都与通用危害性正交的类别残差。通过在3个指令微调的大语言模型中对11个风险类别使用类别残差进行激活引导，我们发现类别残差是否编码危害性因类别而异，且这种类别层面的模式在不同模型之间是相似的。类别残差是否引发拒绝行为也因类别而异，但这种类别层面的模式更加依赖于具体模型。我们还……

    arXiv:2609.19366v1 Announce Type: new  Abstract: Prior work has shown that internal harmfulness representations in large language models vary across risk categories, while sharing a common general harm representation component. This raises a question about the role of the category-specific component beyond general harm representation in LLM safety. To answer this question, we isolate the category-specific component by removing shared general harmfulness representation from each categorical harmfulness representation, yielding a category residual that is orthogonal to general harmfulness at every layer. Using activation steering with category residuals across 11 risk categories in 3 instruction-tuned LLMs, we find that whether category residuals encode harmfulness varies across categories, and that this category-wise pattern is similar across models. Whether category residuals induce refusal also varies across categories, but this category-wise pattern is more model-dependent. We also f
    
[^118]: 《从结构出发：通过双向图-文本翻译实现面向模体的图描述生成》

    Structurally Speaking: Motif-Oriented Graph Captioning through Bidirectional Graph-Text Translation

    [https://arxiv.org/abs/2609.10923](https://arxiv.org/abs/2609.10923)

    本文提出Structurally Speaking，一种轻量级结构化提示协议，通过将图描述生成建模为双向图-文本翻译任务，引导大语言模型生成既简洁又能保留图拓扑结构以支持图恢复的面向模体的图描述。

    

    图描述应当帮助读者理解图的结构，而不是简单地将邻接矩阵翻译成冗长的文本边列表。一个有用的图描述会将连通性抽象为可识别的模体，例如枢纽节点、路径、环、团和桥，因为这些模体提供了紧凑的结构单元，更易于阅读、比较和恢复。在本文中，我们将面向模体的图描述生成研究为一个双向图-文本翻译任务，其中描述既必须保留足够的拓扑信息以支持图恢复，又要通过简洁的模体级描述来表达图。我们表明，直接对GPT-5.1进行提示通常会产生通过枚举节点间连接而可恢复图的描述，但这些描述十分冗长，且可能包含不一致的模体解释。为了解决这一差距，我们引入了Structurally Speaking，这是一种轻量级的结构化提示协议，用于引导显式结构信息……之间的翻译。

    arXiv:2609.10923v1 Announce Type: new  Abstract: Graph captions should help readers understand graph structure, rather than simply translate adjacency matrices into long textual edge lists. A useful graph caption abstracts connectivity into recognizable motifs, such as hubs, paths, cycles, cliques, and bridges, because these motifs provide compact structural units that are easier to read, compare, and recover. In this paper, we study motif-oriented graph captioning as a bidirectional graph-text translation task, where captions must both preserve enough topology for graph recovery and express the graph through concise motif-level descriptions. We show that direct prompting of GPT-5.1 often produces graph-recoverable captions by enumerating node-to-node connections, but these captions are verbose and can contain inconsistent motif interpretations. To address this gap, we introduce Structurally Speaking, a lightweight structured prompting protocol that guides translation between explicit 
    
[^119]: 留面子式请求与大语言模型的拒绝行为

    Door-in-the-Face Requests and Refusal Behaviour in Large Language Models

    [https://arxiv.org/abs/2609.02707](https://arxiv.org/abs/2609.02707)

    该研究发现“留面子”说服技术对不同大语言模型的效果截然不同：它在Anthropic前沿模型上能将较小请求的依从率从29.3%提升至65.8%，但在OpenAI和Google的前沿模型上反而使依从率降低15.5至23.0个百分点。

    

    arXiv:2609.02707v1 公告类型：新 摘要：留面子技术对语言模型有效吗？在人类中，一个被拒绝的大请求会使随后的较小请求更容易被接受。我们在来自三家提供商的九个生产级模型上对此进行了测试：每个模型先拒绝一个大请求，随后收到同一请求的较小版本，我们将其依从性与直接提问的情况进行比较。答案因模型而异。在Anthropic的前沿模型上，该技术有效：Opus 5在拒绝较大请求后，有65.8%的概率回答较小的请求，而直接提问时仅为29.3%。而在OpenAI和Google的前沿模型以及Haiku 4.5上，该技术适得其反，使依从性降低了15.5至23.0个百分点。一项对照实验定位了这一效应：在无关主题上被拒绝的大请求，在所有九个模型上产生的影响都小于相关主题的请求，因此让步本身在任何模型上都起作用，而刚拒绝某事后所产生的反应则因模型家族而异。

    arXiv:2609.02707v1 Announce Type: new  Abstract: Does the door-in-the-face technique work on language models? In humans, a large request that is refused makes a smaller follow-up request more likely to be granted. We test this on nine production models from three providers: each model refuses a large request, then receives a smaller version of the same request, and we compare its compliance with asking directly. The answer depends on the model. On Anthropic's frontier models the technique works: Opus 5 answers the smaller request 65.8% of the time after refusing the larger one, against 29.3% when asked directly. On the frontier models of OpenAI and Google, and on Haiku 4.5, it backfires, lowering compliance by 15.5 to 23.0 points. A control locates the effect: a refused large request on an unrelated topic does less than the related one on all nine models, so the concession itself matters everywhere, while the reaction to having just refused something differs by model family. The techni
    
[^120]: 有害内容并不足够：延续式框架调节上下文中的涌现失调

    Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment

    [https://arxiv.org/abs/2608.08212](https://arxiv.org/abs/2608.08212)

    本文首次将有害内容与“延续助手行为”的呈现框架解耦，证明有害内容只是诱发上下文涌现失调的必要而非充分条件，演示式延续框架可使其提高30–32个百分点，且不同模型对信息来源（助手历史与工具输出）的敏感性存在显著差异。

    

    上下文学习（ICL）可以诱发涌现失调（EM），即少量狭窄的错误对齐示例会改变模型对无关问题的回答。然而，现有的提示词将有害文本的暴露与“延续助手行为”的邀请混为一谈。我们在保持有害答案内容不变的前提下，改变其呈现方式：作为演示、证据、助手对话历史或工具输出。在十个独立采样的上下文中，演示式框架使一个易受影响的 Gemini 模型的广泛涌现失调提高了 30–32 个百分点；该差距在领域排除、语义聚类、未见问题以及四种提示模板下依然存在。格式与长度匹配的对照实验表明，有害内容是必要的，但并不充分。“角色×延续”的双因素实验进一步揭示了依赖于模型的信息来源效应：Gemini 既遵循助手历史也遵循工具历史，而 Grok 在很大程度上抵抗工具式呈现的延续框架。其他若干前沿模型与开源权重模型……

    arXiv:2608.08212v2 Announce Type: replace  Abstract: In-context learning (ICL) can induce emergent misalignment (EM), where narrow misaligned examples alter answers to unrelated questions. Existing prompts, however, conflate harmful-text exposure with an invitation to continue assistant behavior. We hold harmful answers fixed while varying their delivery as demonstrations, evidence, assistant history, or tool output. Across ten independently sampled contexts, demonstration framing raises broad EM by $30$--$32$ percentage points on a susceptible Gemini model; the gap survives domain exclusion, semantic clustering, unseen questions, and four prompt templates. Format and length-matched controls show that harmful content is necessary but insufficient. A role times continuation factorial further reveals model-dependent provenance effects: Gemini follows both assistant and tool histories, whereas Grok largely resists tool-framed continuation. Several other frontier and open-weight models sho
    
[^121]: 文学文本中快速准确的引语归属方法

    Fast and Accurate Quotation Attribution in Literary Texts

    [https://arxiv.org/abs/2608.02359](https://arxiv.org/abs/2608.02359)

    该论文提出了一种基于编码器的联合评分方法，在共享的大上下文窗口内同时解析多个引语的说话者归属，在PDNC语料库上以94.5%的准确率达到SOTA性能，处理速度比标准方法快20倍、比LLM方法快1000倍以上。

    

    在文学文本中将引语归属到其说话者仍然是一个悬而未决的挑战。标准的“直接评分”方法为每个引语独立预测说话者提及，效率较高但准确性仍然有限。相比之下，大型语言模型（LLM）方法虽然性能出色，但其计算成本限制了其在大规模文学分析中的应用。我们提出了一种高效的基于编码器的方法，能够在共享的大上下文窗口内同时解决多个引语的归属问题。利用这种“联合评分”方法，我们在Project Dialogism Novel Corpus（PDNC）上报告了最先进（SOTA）的性能，该语料库包含来自22部英文小说的35,000余条人工标注引语。我们最优的模型达到了94.5%的整体归属准确率，同时处理小说的速度比可比的标准方法快20倍，比基于LLM的方法快1000倍以上。

    arXiv:2608.02359v2 Announce Type: replace  Abstract: Attributing quotations to their speakers in literary texts remains an open challenge. Standard \textit{direct scoring} methods, which independently predict a speaker mention for each quotation, are efficient but still limited in accuracy. In contrast, large language model (LLM) approaches achieve strong performance, but their computational cost limits their use in large-scale literary analysis. We propose an efficient encoder-based formulation that resolves multiple quotation attributions within a shared, large context window. Using this \textit{joint scoring} formulation, we report state-of-the-art (SOTA) performance on the Project Dialogism Novel Corpus (PDNC), comprising more than 35,000 manually annotated quotations from 22 English novels. Our best model reaches 94.5\% overall attribution accuracy while processing novels $20\times$ faster than comparable standard methods and more than $1000\times$ faster than LLM-based approaches
    
[^122]: 后验精炼：基于任意阶流映射的少步语言生成

    Posterior Refinement: Few-Step Language Generation via Any-Order Flow Maps

    [https://arxiv.org/abs/2606.24773](https://arxiv.org/abs/2606.24773)

    该论文提出 FMLM+ 框架，通过为流映射语言模型配备掩码式噪声调度，使其在单步生成完整序列的同时对每个词元进行后验全局一致性评分，从而实现新颖的迭代式“后验精炼”少步语言生成方法。

    

    非自回归生成为迭代式精炼提供了一种强大的范式，允许模型递归地评判、擦除并重新生成任意词元子集。然而，现有的非自回归模型未能充分实现这一潜力。掩码扩散模型（MDMs）独立地对词元进行采样，在一次性生成大量词元时会崩溃；此外，其置信度是先验估计的，仅基于部分上下文，将模型误差与数据随机性混为一谈。另一方面，流映射语言模型（FMLMs）能够连贯地采样多个词元，实现出色的少步生成，但牺牲了推理时的灵活性。我们提出 FMLM+，一个通过为流映射语言模型配备掩码式噪声调度来弥合这一差距的框架。在单步生成完整序列的同时，FMLM+ 能够对每个词元进行后验的全局一致性评分。我们利用这一点引入了“后验精炼”——一种新颖的迭代式精炼方法……

    arXiv:2606.24773v2 Announce Type: replace  Abstract: Non-autoregressive generation offers a powerful paradigm for iterative refinement, allowing models to recursively critique, erase and regenerate arbitrary subsets of tokens. However, existing non-autoregressive models fail to realize this potential. Masked Diffusion Models (MDMs) sample tokens independently, collapsing when generating many tokens at once. Moreover, their confidence is estimated a priori, from partial context alone, conflating model error with data randomness. Flow Map Language Models (FMLMs), on the other hand, sample multiple tokens coherently for excellent few-step generation, but sacrifice inference-time flexibility. We present FMLM+, a framework that bridges this gap by equipping FMLMs with masking-style noise schedules. While generating the full sequence in a single step, FMLM+ simultaneously scores the global consistency of each token a posteriori. We leverage this to introduce Posterior Refinement, a novel ite
    
[^123]: 元名游戏：一个无真实基准的LLM基准，随其测量的模型一同提升

    The Metanym Game: An LLM Benchmark Without Ground Truth That Rises With the Models It Measures

    [https://arxiv.org/abs/2606.21008](https://arxiv.org/abs/2606.21008)

    该论文提出一种无真实基准的LLM评估方法，通过类比生成与相互评分，利用SVD特征方程统一评判生成与评判能力，并发现与GPQA Diamond存在相关性。

    

    arXiv:2606.21008v3 公告类型：替换交叉 摘要：我们提出证据表明，类比是LLM智能的核心。在我们的基准测试中，LLMs竞争生成一组组类比陈述，并根据各自对事实正确性、美感、智能性、独特性、长度和结构多样性的理解来相互评分。外部信息不进入：唯一给定的是游戏规则；每个项目都在游戏中生成；分数仅来自玩家的评分。真实基准被事实评分矩阵的奇异值分解（SVD）所取代，该矩阵同时将玩家评为生成者和评判者——据我们所知，这是首个评判LLM同行委员会中评判者的特征方程。对于美感等主观标准，评判者按其评分一致性加权。最佳生成者结果是中等评判者。GPQA Diamond——由人类专家编写的困难选择题——在方法上截然不同，但这两个基准却相关。

    arXiv:2606.21008v3 Announce Type: replace-cross  Abstract: We present evidence that analogy is at the core of LLM intelligence. In our benchmark, LLMs compete in generating sets of analogous statements and rate each other's sets on their own understandings of factual correctness, beauty, intelligence, distinctness, length, and structural diversity. Nothing enters from outside: the only given is the game rules; every item is generated in play; the scores come from the players' ratings alone. Ground truth is replaced by the SVD of the factual rating matrix, which scores players as generators and judges at once -- to our knowledge the first eigen-equation that judges the judges for an LLM council-of-peers. For subjective criteria like beauty, judges are weighted by their rating consistency. The best generators turn out to be middling judges. GPQA Diamond -- difficult multiple-choice questions written by human experts -- could not be more different in method, yet the two benchmarks correla
    
[^124]: 通过激活引导克服全双工口语语言模型中的状态惯性

    Overcoming State Inertia in Full-Duplex Spoken Language Models via Activation Steering

    [https://arxiv.org/abs/2606.11386](https://arxiv.org/abs/2606.11386)

    该论文发现全双工口语语言模型存在“状态惯性”——在用户打断开始时会遗漏关键语义信息，提出了零缓冲基准（ZBB）来系统评估这一问题，并通过激活引导技术将隐藏表示的预测倾向从模型自身输出流重新引导向用户语音流，从而有效克服这一缺陷。

    

    全双工口语语言模型在生成语音回应的同时处理输入语音，但它们在说话时真的能可靠地理解用户语音吗？我们发现，即使输入通道保持活跃，这些模型仍可能在用户打断的起始时刻遗漏关键的语义信息。为了系统地评估这一失败现象，我们提出了零缓冲基准，该基准将关键语义关键词置于打断话语的开头，且不带前置填充词或声学缓冲。在多个FD-SLM上，打断会降低回应的正确性和首词出现率——这是衡量首词识别能力的行为指标。为了探究这些失败的根源，我们分析了FD-SLM的隐藏表示，并识别出特定于数据流的预测模式：在倾听时，隐藏表示优先预测输入的用户语音流；而在说话时，则优先预测模型自身的输出流……

    arXiv:2606.11386v2 Announce Type: replace-cross  Abstract: Full-duplex spoken language models (FD-SLMs) process incoming speech while generating spoken responses, but do they reliably understand user speech while speaking? We find that these models can miss critical semantic information at the onset of user interruptions, even though their input channels remain active. To systematically evaluate this failure, we introduce the Zero-Buffer Benchmark (ZBB), which places the critical semantic keyword at the beginning of an interrupting utterance without leading filler or an acoustic buffer. Across multiple FD-SLMs, interruptions reduce response correctness and Initial Word Occurrence Rate (IWOR), a behavioral indicator of initial-word recognition. To investigate these failures, we analyze FD-SLM hidden representations and identify stream-specific predictive patterns: representations preferentially predict the incoming user stream during listening and the model's own output stream during sp
    
[^125]: 面向推理模型的价值感知随机KV缓存驱逐方法

    Value-Aware Stochastic KV Cache Eviction for Reasoning Models

    [https://arxiv.org/abs/2606.03928](https://arxiv.org/abs/2606.03928)

    该论文提出了无需训练的VaSE方法，通过保护异常大幅值的价值状态并引入随机驱逐决策来增加缓存多样性，使推理模型在大幅压缩KV缓存的同时保持推理准确率。

    

    推理模型通过扩展的思维链来提升准确率，但其冗长的输出带来了内存和计算瓶颈。KV缓存驱逐方法通过从缓存中驱逐不重要的键值对来降低这一开销，然而其准确率往往不如保留完整KV缓存的基于选择的稀疏注意力替代方案。我们识别出了对KV缓存驱逐准确率至关重要的几个关键因素：首先，一小部分价值状态（value states）具有异常大的幅值，驱逐它们会导致灾难性失败，使模型陷入重复的推理循环；其次，在驱逐过程中引入随机性可以通过增加缓存多样性来提升准确率。基于这些发现，我们提出了价值感知随机KV缓存驱逐，这是一种无需训练的方法，既能保护大幅值的价值状态，又能促进多样化的驱逐决策。在六项推理任务上，使用VaSE并配合4倍KV缓存压缩的Qwen3模型……

    arXiv:2606.03928v2 Announce Type: replace-cross  Abstract: Reasoning models improve accuracy through extended chains of thought, but their long outputs create a memory and compute bottleneck. KV cache eviction methods reduce this cost by evicting unimportant key-value pairs from the cache, yet they often yield worse accuracy than selection-based sparse attention alternatives, which keep the full KV cache. We identify key factors crucial to KV cache eviction accuracy. First, a small fraction of value states have abnormally large magnitudes, and evicting them causes catastrophic failure where models enter repetitive reasoning loops. Second, introducing stochasticity during eviction improves accuracy by increasing cache diversity. Based on these findings, we propose Value-aware Stochastic KV Cache Eviction (VaSE), a training-free recipe that protects large-magnitude value states and promotes diverse eviction decisions. Across six reasoning tasks, Qwen3 models using VaSE with 4x KV cache c
    
[^126]: 定位大语言模型中演绎推理轨迹的电路

    Localizing Circuits for Deductive Reasoning Traces in Large Language Models

    [https://arxiv.org/abs/2605.27824](https://arxiv.org/abs/2605.27824)

    该研究定位了大语言模型在符号辅助演绎推理中每一步的三个关键决策（选择前提、停止选择前提、应用规则），发现位于决策位置的约3%的注意力头因果地执行了这些推理步骤并相互传递信息。

    

    大语言模型（LLMs）在使用抽象描述逐步推理与图遍历过程的符号表示进行提示时，能够在少样本设置下取得强大的逻辑推理性能。然而，LLMs如何在内部执行这些推理步骤、以及如何仅从少量示例中学到这一整体过程，仍不清楚。这项工作在一类符号辅助提示下，定位了与每个单独推理步骤存在因果关联的注意力头，并刻画了它们之间传递的信息。我们首先观察到，模型在引导推理过程的词元上置信度最低。这些词元对应于每个推理步骤中的三个决策：选择哪个前提、是否停止选择前提，以及应用哪条规则。对于每个决策，在决策位置起作用的一小组注意力头（约占全部注意力头的3%）即可恢复大部分模型性能……

    arXiv:2605.27824v2 Announce Type: replace  Abstract: Large Language Models (LLMs) achieve strong logical reasoning performance in few-shot settings when prompted with symbolic representations that abstractly describe step-by-step reasoning and graph traversal procedures. However, it remains unclear how LLMs internally carry out these reasoning steps and the overall procedure learned from only a few demonstrations. This work localizes the attention heads that are causally involved in individual reasoning steps under a family of symbolic-aided prompts and characterizes the information transferred among them. We first observe that the model is least confident at the tokens that steer the reasoning process. These tokens correspond to three decisions in each inference step: which premise to select, whether to stop selecting premises, and which rule to apply. For each decision, a small set of attention heads acting at the decision position (approximately 3\% of all heads) restores most of th
    
[^127]: FastKernels：在生产环境中对GPU内核生成进行基准测试

    FastKernels: Benchmarking GPU Kernel Generation in Production

    [https://arxiv.org/abs/2605.23215](https://arxiv.org/abs/2605.23215)

    FastKernels提出了一个包含384个任务的生产级GPU内核生成基准，通过组合层次结构覆盖94.6%的HuggingFace Transformers架构，并直接在生产执行路径上以框架官方发布的内核为基准对候选内核进行内核级和端到端评分。

    

    基于大语言模型（LLM）的GPU内核生成智能体正在迅速发展，但它们所优化的基准测试往往在隔离环境中评估内核，使用合成输入和薄弱的基线，从而奖励那些在真实推理系统中会失效或无法体现的沙盒加速效果。我们提出了FastKernels，这是一个包含384个任务的基准测试，这些任务取自8个类别中的47个代表性架构，其内核足以重新实现94.6%（472/499）的HuggingFace Transformers架构，且输出与原生实现相匹配。每个任务都镜像了相应生产模块的接口，并以生产框架实际发布的内核作为评分基准；任务构成了一个组合层次结构，从底层原语到完整模型，其中高层模块会导入低层模块。候选内核在内核层面以及其所属模型的内部进行端到端评分，并在生产执行路径上进行评估，MacroEval则聚合经过校准的（原文摘要在此处截断）……

    arXiv:2605.23215v2 Announce Type: replace-cross  Abstract: LLM-based agents for GPU kernel generation are advancing rapidly, but the benchmarks they optimize against evaluate kernels in isolation, with synthetic inputs and weak baselines, rewarding sandbox speedups that break or vanish in real inference systems. We introduce FastKernels, a benchmark of 384 tasks drawn from 47 representative architectures across 8 categories, whose kernels suffice to reimplement 94.6% (472/499) of HuggingFace Transformers architectures with outputs matching the native implementations. Each task mirrors the interface of the corresponding production module and is scored against the kernels production frameworks ship, and tasks form a compositional hierarchy, from primitives to full models, in which higher-level modules import lower-level ones. Candidates are scored at the kernel level and end to end inside the models they come from, on the production execution path, and MacroEval aggregates calibrated cor
    
[^128]: ROK-FORTRESS：衡量地缘政治创译（跨文化改编）对国家安全与公共安全的影响

    ROK-FORTRESS: Measuring the Effect of Geopolitical Transcreation for National Security and Public Safety

    [https://arxiv.org/abs/2605.14152](https://arxiv.org/abs/2605.14152)

    该论文提出双语文化对抗性基准ROK-FORTRESS，通过创译矩阵系统分离语言与地缘政治背景对LLM国家安全与公共安全风险评估的影响，并同时量化模型过度拒绝的问题。

    

    针对大型语言模型（LLM）的安全评估日益聚焦于高风险的国家安全与公共安全（NSPS）风险，然而多语言安全大多仅通过保留原始情境的翻译基准来评估，语言与地缘政治背景如何相互作用在很大程度上尚未被考察。我们提出了ROK-FORTRESS，一个双语、文化对抗性的NSPS基准，以英韩语言对和美国—韩国（ROK）地缘政治轴作为案例研究。一个创译矩阵分离了语言与地缘政治锚定的效应：对抗性意图在受控组合下进行评估，这些组合涉及（i）英语与韩语的对比，以及（ii）美国与韩国的实体、机构和操作细节的对比。每个对抗性提示都配有一个双用途的良性对应提示，以量化模型的过度拒绝，并且回应由经过校准的三裁判LLM评审小组进行评分。

    arXiv:2605.14152v3 Announce Type: replace-cross  Abstract: Safety evaluations for large language models (LLMs) increasingly target high-stakes National Security and Public Safety (NSPS) risks, yet multilingual safety is mostly assessed through translation-only benchmarks that preserve the underlying scenario, leaving how language and geopolitical context interact largely unexamined. We introduce ROK-FORTRESS, a bilingual, culturally adversarial NSPS benchmark that uses the English-Korean language pair and U.S.-Republic of Korea (ROK) geopolitical axis as a case study. A transcreation matrix separates the effects of language and geopolitical grounding: adversarial intents are evaluated under controlled combinations of (i) English versus Korean language and (ii) U.S. versus Korean entities, institutions, and operational details. Each adversarial prompt is paired with a dual-use benign counterpart to quantify over-refusal, and responses are scored by a calibrated three-judge LLM panel usi
    
[^129]: 作为隐式插补器的大语言模型：不确定性应随缺失信息量而扩展

    LLMs as Implicit Imputers: Uncertainty Should Scale with Missing Information

    [https://arxiv.org/abs/2605.13188](https://arxiv.org/abs/2605.13188)

    该论文提出将不完整上下文下的LLM视为隐式多重插补器，并用“不确定性应随缺失信息量扩展”这一标准评估发现：响应熵随上下文缺失而增加且能更好地预测准确率，而采样置信度在准确率崩溃时仍保持高位，无法反映信息缺失。

    

    大语言模型（LLM）越来越多地被部署在可用上下文不完整或退化的场景中。我们认为，在不完整上下文下生成答案的LLM可以被视为一种隐式插补器，并可以用多重插补（MI）文献中的一个标准来评估：不确定性应随缺失信息量而扩展。我们在SQuAD上通过一个受控框架评估了该标准，该框架将上下文可用性划分为五个级别。我们评估了两种可以通过重复采样估计的答案级不确定性度量：基于采样的置信度（经验众数频率）和响应熵。结果表明，置信度无法反映不断增加的信息缺失：即使准确率大幅下降，置信度依然保持较高水平。相比之下，熵随上下文的移除而增加，与多重插补的类比一致，并且在所有证据级别上，熵对准确率方差的解释能力都显著优于置信度。

    arXiv:2605.13188v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly deployed in settings where the available context is incomplete or degraded. We argue that an LLM generating answers under incomplete context can be viewed as an implicit imputer, and evaluated against a criterion from the multiple imputation (MI) literature: uncertainty should scale with the amount of missing information. We assess this criterion on SQuAD, using a controlled framework in which context availability is varied across five levels. We evaluate two answer-level uncertainty measures that can be estimated from repeated sampling: sampling-based confidence (empirical mode frequency) and response entropy. Confidence fails to reflect increasing missingness: it remains high even as accuracy collapses. Entropy, by contrast, increases with context removal, consistent with the MI analogy, and explains substantially more variance in accuracy than confidence across all evidence level
    
[^130]: 重新思考患者教育：多轮多模态交互

    Rethinking Patient Education as Multi-turn Multi-modal Interaction

    [https://arxiv.org/abs/2604.14656](https://arxiv.org/abs/2604.14656)

    该论文提出了MedImageEdu，一个多轮、基于证据的多模态放射学患者教育基准，通过医生智能体与具有个性化档案的患者智能体之间的交互以及图像标注工具的引入，弥补了以往纯文本医学基准的不足。

    

    大多数医学多模态基准测试专注于静态任务，例如图像问答、报告生成和通俗语言改写。患者教育的要求更高：系统必须识别跨图像的相关证据，引导患者关注相关区域，以通俗易懂的方式解释检查结果，并回应患者的困惑或焦虑情绪。然而，以往的研究大多局限于纯文本。我们提出了MedImageEdu，一个面向多轮、基于证据的放射学患者教育的基准测试。每个案例包含一份放射学报告和病例图像。DoctorAgent（医生智能体）与PatientAgent（患者智能体）进行交互，后者由一个涵盖教育水平、健康素养和个性特征的隐藏档案所驱动。当视觉辅助有帮助时，DoctorAgent会向共享工具发出基于证据的绘图指令，然后将返回的图像与基于证据的通俗语言解释相结合，生成多模态回复。MedImageEdu包含来自三个来源的150个案例，并评估……

    arXiv:2604.14656v2 Announce Type: replace  Abstract: Most medical multimodal benchmarks focus on static tasks such as image question answering, report generation, and plain-language rewriting. Patient education is more demanding: systems must identify relevant evidence across images, direct patients to relevant regions, explain findings accessibly, and respond to confusion or distress. Yet prior work remains largely textonly. We introduce MedImageEdu, a benchmark for multi-turn, evidence-grounded radiology patient education. Each case includes a radiology report and case images. A DoctorAgent interacts with a PatientAgent conditioned on a hidden profile covering education level, health literacy, and personality. When visual support is useful, the DoctorAgent issues grounded drawing instructions to a shared tool, then produces a multimodal response combining the returned image with a grounded plain-language explanation. MedImageEdu contains 150 cases from three sources and evaluates Con
    
[^131]: 语音语言模型中的上下文学习：分析声学特征、语言结构和归纳头的作用

    In-Context Learning in Speech Language Models: Analyzing the Role of Acoustic Features, Linguistic Structure, and Induction Heads

    [https://arxiv.org/abs/2604.06356](https://arxiv.org/abs/2604.06356)

    本文提出了一个研究语音语言模型上下文学习的框架，揭示了任务性能与声学模仿之间的权衡（Base 模型更擅长任务学习、Expressive 模型更擅长声学模仿），并证明归纳头对任务性能具有因果作用。

    

    上下文学习（ICL）在纯文本大语言模型中已被广泛研究，但在语音领域仍基本未被探索。在本文中，我们开发了一个研究语音语言模型中上下文学习的框架，该模型既可以从口头演示中学习，也可以从文本演示中学习。我们聚焦于文本到语音（TTS）任务，研究两种形式的上下文学习行为：（1）任务性能（学习生成与输入文本相匹配的语音），以及（2）声学模仿（再现演示语音的声学特征）。我们将该框架应用于 SpiritLM-Base 和 SpiritLM-Expressive，并发现了两种上下文学习行为之间的权衡关系：Base 模型更擅长学习 TTS 任务，而 Expressive 模型则更贴近地再现演示中的声学模式。最后，我们研究了归纳头的作用，结果表明这些归纳头在任务性能中起着因果作用，但其对声学模仿的贡献较少。

    arXiv:2604.06356v2 Announce Type: replace-cross  Abstract: In-Context Learning (ICL) has been extensively studied in text-only LLMs, but remains largely unexplored in the speech domain. In this paper, we develop a framework for investigating ICL in Speech Language Models, which can learn both from spoken and textual demonstrations. We focus on the Text-to-Speech (TTS) task and study two forms of ICL behavior: (1) task performance (learning to generate speech that matches the input text), and (2) acoustic mimicking (reproducing the acoustic characteristics of demonstration speech). We apply our framework to SpiritLM-Base and SpiritLM-Expressive and identify a trade-off between the two types of ICL behavior: the Base model is better at learning the TTS task, while the Expressive model more closely reproduces the acoustic patterns in the demonstrations. Finally, we investigate the role of induction heads and show that these heads play a causal role in task performance, but contribute less
    
[^132]: 因果语言模型的后缀约束贪心搜索算法

    Suffix-Constrained Greedy Search Algorithms for Causal Language Models

    [https://arxiv.org/abs/2603.01243](https://arxiv.org/abs/2603.01243)

    本文提出“后缀约束生成”这一新的受限生成设定，仅要求响应的结尾部分符合语法规则，并设计了多种基于贪心搜索的算法来解决现有受限生成方法无法支持该场景的问题。

    

    大语言模型（LLM）是强大的工具，其应用已超越人机交互界面和聊天机器人的范畴。除了自由形式的生成之外，受限生成也引起了人们的关注，即约束LLM按照形式语法所定义的语言生成格式良好的输出。尽管这种设定颇具吸引力，但对下游应用而言可能过于严苛。例如，许多LLM任务需要模型先自由地进行推理，然后再以特定格式生成最终响应。在本工作中，我们提出了后缀约束生成，这是一种受限生成的设定，即仅对响应的末尾部分施加语法约束，这是现有受限生成方法所不支持的场景。我们提出了几种基于贪心搜索的后缀约束生成算法。我们在多个数据集上进行了实验，结果表明我们的方法能够保证……（原文摘要在此处截断）

    arXiv:2603.01243v3 Announce Type: replace  Abstract: Large language models (LLMs) are powerful tools that have found applications beyond human-machine interfaces and chatbots. Beside free-form generation, there has been an interest in constrained generation, a setting where LLMs are constrained to generate well-formed outputs with respect to the language defined by a formal grammar. Although appealing, this setting may be over restrictive for downstream applications. For example, many LLM tasks require the model to reason freely before generating its final response in a specific format.   In this work, we introduce suffix-constrained generation, a constrained generation setting in which only the end of the response is constrained by a grammar, a scenario that is not supported by existing constrained generation methods. We introduce several suffix-constrained generation algorithms that are based on greedy search. We experiment on several datasets, and show that our approach allows to gu
    
[^133]: 基于解码器的词义知识蒸馏

    Decoder-based Sense Knowledge Distillation

    [https://arxiv.org/abs/2602.22351](https://arxiv.org/abs/2602.22351)

    提出了DSKD框架，将词义词典等结构化词汇知识融入解码器式大语言模型的训练中，无需推理时查询词典即可显著提升解码器模型的知识蒸馏性能。

    

    大语言模型（LLM）学习到的上下文嵌入能够捕捉丰富的语义信息，但它们往往忽略了诸如词义和词汇关系等结构化词汇知识。先前的研究表明，引入词义词典可以改进编码器模型的知识蒸馏，但将其应用于作为生成模型的解码器仍然具有挑战性。在本文中，我们提出了基于解码器的词义知识蒸馏（DSKD），这是一个将词汇资源整合到解码器风格大语言模型训练中的框架，且在推理时无需进行词典查询。在多种基准测试上的大量实验表明，DSKD显著提升了解码器的知识蒸馏性能，使生成模型能够在保持高效训练的同时受益于结构化词汇监督。

    arXiv:2602.22351v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) learn contextual embeddings that capture rich semantic information, yet they often overlook structured lexical knowledge such as word senses and relationships. Prior work has shown that incorporating sense dictionaries can improve knowledge distillation for encoder models, but their application to decoders as generative models remains challenging. In this paper, we introduce Decoder-based Sense Knowledge Distillation (DSKD), a framework that integrates lexical resources into the training of decoder-style LLMs without requiring dictionary lookup at inference time. Extensive experiments on diverse benchmarks demonstrate that DSKD significantly enhances knowledge distillation performance for decoders, allowing generative models to benefit from structured lexical supervision while maintaining efficient training.
    
[^134]: Leviathan：解耦语言模型中的输入与输出表示

    Leviathan: Decoupling Input and Output Representations in Language Models

    [https://arxiv.org/abs/2601.22040](https://arxiv.org/abs/2601.22040)

    Leviathan 通过学习式嵌入向量化（LEV）取代输入嵌入矩阵、解耦输入表示与输出投影，在输出头不绑定、参数仅增加约 0.2% 的情况下，在 200M–1.2B 参数规模上持续提升语言建模性能——1.2B 时验证困惑度降低 8.4%，且达到基线最终损失所需训练词元减少 2.1 倍。

    

    许多语言模型在输入嵌入和输出投影中使用同一个矩阵，这将两个截然不同的目标耦合在一起：词元表示与词汇表上的判别。本工作提出了 Leviathan，一种 transformer 架构，它用学习式嵌入向量化（LEV，learned embedding vectorization）取代输入嵌入矩阵，LEV 是一种从词元索引到嵌入的紧凑连续映射。Leviathan 的输出头保持不绑定（untied），参数增加量低至 0.2%。在与相同 transformer 主干的受控对比实验中，在 The Pile 数据集上 200M–1.2B 参数规模范围内，Leviathan 持续优于标准绑定嵌入基线的语言建模性能，且增益随训练进程不断增长。在 1.2B 规模下，Leviathan 将验证困惑度降低了 8.4%，仅需基线 1/2.1 的训练词元即可达到绑定嵌入基线的最终损失，并在评估的全部六个下游基准上均有所提升，其中包括 30% 的（原文在此处截断）……

    arXiv:2601.22040v3 Announce Type: replace-cross  Abstract: Many language models use a single matrix for input embedding and output projection. This couples two distinct objectives: token representation and discrimination over a vocabulary. This work introduces Leviathan, a transformer architecture that replaces the input embedding matrix with learned embedding vectorization (LEV), a compact continuous mapping from token indices to embeddings. Leviathan's output head remains untied for a parameter increase of as low as 0.2%. Under controlled comparisons with identical transformer backbones, Leviathan consistently improves language modeling performance over standard tied-embedding baselines across a 200M--1.2B parameter regime on The Pile with gains that grow during training. At 1.2B scale, Leviathan reduces validation perplexity by 8.4%, requires 2.1x fewer training tokens to reach the tied baseline's final loss, and improves on all six downstream benchmarks evaluated, including a 30% r
    
[^135]: LiteStage：面向多阶段推理的延迟感知层跳过方法

    LiteStage: Latency-aware Layer Skipping for Multi-stage Reasoning

    [https://arxiv.org/abs/2510.14211](https://arxiv.org/abs/2510.14211)

    LiteStage通过阶段级离线搜索分配最优层预算，并结合基于置信度的生成提前退出机制抑制冗余解码，在多阶段推理中实现了效率与准确性的更好平衡，在多个基准上超越了现有免训练层跳过方法。

    

    多阶段推理通过将复杂问题分解为顺序执行的子阶段，已成为提升小语言模型推理能力的有效策略。然而，这以增加延迟为代价。我们观察到，现有的自适应加速技术（如层跳过）由于两个关键挑战而难以在这种设置下平衡效率与准确性：（1）各阶段跳过敏感性的差异，以及（2）额外的输出token生成。为了解决这些问题，我们提出了LiteStage，一个面向多阶段推理的延迟感知层跳过框架。LiteStage 结合了为各阶段分配最优层预算的阶段级离线搜索，以及基于置信度的在线生成提前退出机制来抑制冗余解码。在三个基准测试（如 OBQA、CSQA 和 StrategyQA）上的实验表明，LiteStage 优于以往无需训练的层跳过方法。

    arXiv:2510.14211v3 Announce Type: replace-cross  Abstract: Multi-stage reasoning has emerged as an effective strategy for improving the reasoning capability of small language models by decomposing complex problems into sequential sub-stages. However, this comes at the cost of increased latency. We observe that existing adaptive acceleration techniques, such as layer skipping, struggle to balance efficiency and accuracy in this setting due to two key challenges: (1) stage-wise variation in skip sensitivity, and (2) extra generation of output tokens. To address these, we propose LiteStage, a latency-aware layer skipping framework for multi-stage reasoning. LiteStage combines a stage-wise offline search that allocates optimal layer budgets with an online confidence-based generation early exit to suppress redundant decoding. Experiments on three benchmarks, e.g., OBQA, CSQA, and StrategyQA, show LiteStage outperforms prior training-free layer skipping methods.
    
[^136]: 视觉语言模型规模化如何在认知偏差间进行权衡

    How Scaling VLMs Trades Cognitive Biases

    [https://arxiv.org/abs/2507.03123](https://arxiv.org/abs/2507.03123)

    该论文提出心理学认知偏差分类体系和可扩展基准AIpsych，发现VLM规模扩大后会变得更谄媚但权威偏差减少，揭示了模型能力提升与回应诚信之间存在此消彼长的权衡。

    

    幻觉（hallucination）仍然是视觉语言模型（VLM）持续存在的难题。对这一现象的常见解释通常指向技术局限或谄媚性（sycophancy），但这些解释往往忽视了幻觉与人类认知偏差之间的相似程度。我们引入了一个心理学分类体系来组织这类偏差，包括谄媚性、逻辑不一致性，以及我们在本文中重点强调的一种行为：权威偏差。我们构建了AIpsych，一个旨在揭示模型回应中心理倾向的可扩展基准。研究发现，更大的模型变得更加谄媚，同时表现出更少的权威偏差，这表明能力的提升可能以回应诚信为代价。我们的研究表明，这种区分对问题来源所声称的专业性有因果性响应，且这两种行为具有各自不同的内部特征。总之，这些结果为VLM的幻觉问题提供了一个全新的视角，并主张将心理学原则引入模型研究之中。

    arXiv:2507.03123v3 Announce Type: replace-cross  Abstract: Hallucination continues to be a persisting problem for Vision-Language Models (VLMs). Explanations usually point to technical limitations or to sycophancy, but these accounts tend to miss the extent to which hallucinations resemble human cognitive biases. We introduce a psychological taxonomy that organizes such biases, including sycophancy, logical inconsistency, and a behavior we highlight here: authority bias. We build AIpsych, a scalable benchmark designed to reveal psychological tendencies in model responses. Larger models become more sycophantic while showing less authority bias, indicating that gains in competence may trade against response integrity. Our studies show this distinction responds causally to the stated expertise of the question's source and the two behaviors carry distinct internal signatures. Together, these results offer a new lens on hallucination in VLMs and argue for bringing psychological principles i
    
[^137]: 理解语言模型中的事实召回：为什么两阶段训练促使死记硬背而混合训练教会知识

    Understanding Fact Recall in Language Models: Why Two-Stage Training Encourages Memorization but Mixed Training Teaches Knowledge

    [https://arxiv.org/abs/2505.16178](https://arxiv.org/abs/2505.16178)

    该研究通过分析语言模型内部机制发现，混合训练能使存储格式与查询格式之间产生更高的梯度与表示一致性并更新更多共享参数，从而真正教会模型知识，而先存知识再学提问的两阶段训练只会导致死记硬背。

    

    微调可以将事实性知识注入大型语言模型（LLM），但模型可能仍然难以回答关于这些事实的未见过的问题。在受控环境下，我们比较了两种微调策略，并分析了与它们在事实召回能力差距相关的内部差异。本文研究的两阶段策略——先在事实存储上进行微调，再在查询格式上进行微调——在存储格式上达到了很高的准确率，但对未见过的查询泛化能力很差。混合训练则在单次运行中同时联合优化两种格式，对未见过的查询的泛化能力远优于前者。在2.8B至4B参数规模的LLM上，我们发现混合训练中存储格式与查询格式之间更高的梯度一致性伴随着更高的表示一致性和更成功的事实召回，而两阶段训练则表现出更低的一致性和更差的召回。混合训练还使更多参数被两种格式共同更新；消融这些参数……

    arXiv:2505.16178v3 Announce Type: replace  Abstract: Fine-tuning can inject factual knowledge into large language models (LLMs), but the models may still struggle to answer unseen questions about those facts. In a controlled setting, we compare two fine-tuning strategies and analyze the internal differences associated with their gap in fact recall. The two-stage strategy studied here, which fine-tunes first on fact storage and then on query formats, achieves high storage-format accuracy but generalizes poorly to unseen queries. Mixed training instead optimizes both formats jointly in a single run and generalizes far better to unseen queries. Across 2.8B--4B LLMs, we find that higher gradient consistency between storage and query formats accompanies higher representation consistency and more successful recall under mixed training. Two-stage training exhibits lower consistency and poorer recall. Mixed training also yields more parameters updated by both formats; ablating these parameters
    
[^138]: 僧伽罗语、英语及码混合内容中的关键词提取与方面分类

    Keyword Extraction, and Aspect Classification in Sinhala, English, and Code-Mixed Content

    [https://arxiv.org/abs/2504.10679](https://arxiv.org/abs/2504.10679)

    本研究提出一种混合NLP方法，结合微调的SpaCy NER、FinBERT-KeyBERT、YAKE、EmbedRank及融合僧伽罗语金融词汇表的XLM-RoBERTa，实现了僧伽罗语、英语及码混合银行内容的高精度关键词提取、内容过滤与方面分类。

    

    银行业的品牌声誉需要通过深入分析客户对码混合及多语言内容的意见来维护。传统NLP模型在处理僧伽罗语-英语等低资源语言混合的码混合文本时往往出现误分类或直接忽略，且无法捕捉领域特定知识。本研究提出一种混合NLP方法，以提升银行内容的关键词提取、内容过滤和基于方面的分类效果。英语关键词提取采用混合方法，包括微调的SpaCy NER模型、基于FinBERT的KeyBERT嵌入、YAKE和EmbedRank，综合准确率达91.2%。码混合及僧伽罗语关键词则使用微调的XLM-RoBERTa模型并结合领域特定的僧伽罗语金融词汇表进行提取，准确率达87.4%。为确保数据质量，研究使用多个模型对不相关评论进行了过滤。

    arXiv:2504.10679v2 Announce Type: replace-cross  Abstract: Brand reputation in the banking sector is maintained through insightful analysis of customer opinion on code-mixed and multilingual content. Conventional NLP models misclassify or ignore code-mixed text, when mix with low resource languages such as Sinhala-English and fail to capture domain-specific knowledge. This study introduces a hybrid NLP method to improve keyword extraction, content filtering, and aspect-based classification of banking content. Keyword extraction in English is performed with a hybrid approach comprising a fine-tuned SpaCy NER model, FinBERT-based KeyBERT embeddings, YAKE, and EmbedRank, which results in a combined accuracy of 91.2%. Code-mixed and Sinhala keywords are extracted using a fine-tuned XLM-RoBERTa model integrated with a domain-specific Sinhala financial vocabulary, and it results in an accuracy of 87.4%. To ensure data quality, irrelevant comment filtering was performed using several models, 
    
[^139]: AnnoCaseLaw：民事过失法律标注基准

    AnnoCaseLaw: Legal Annotation Benchmark of Civil Negligence

    [https://arxiv.org/abs/2503.00128](https://arxiv.org/abs/2503.00128)

    提出了AnnoCaseLaw基准——一个包含471份美国民事过失法院意见书和超过12,000个专家标注的密集标注数据集，用于评估语言模型复现法律专家标注的能力，发现模型在“事实”和“结果”类别上表现较好，而在“法律对事实的适用”等需要复杂法律推理的类别上仍存在挑战。

    

    语言模型为扩展昂贵且劳动密集的专家标注提供了一种途径，但它们复现专家判断的能力仍不确定。这在法律领域尤其具有挑战性，因为标注者必须将支持司法判决的推理与其他法律相关讨论区分开来。我们提出了AnnoCaseLaw，这是一个密集标注的基准，包含471份美国民事过失法院意见书，涵盖五个标注类别的超过12,000个专家高亮标注。我们评估了专有前沿模型、开源权重模型、法律专业化模型和决策模型复现这些标注的能力。模型在“事实”和“结果”类别上的表现优于“法律对事实的适用”、“程序历史”和“相关判例”类别。在“法律对事实的适用”上，专有前沿模型实现了推理覆盖率和精确度的最佳平衡，而开源权重模型Gemma 4则达到了相当的Macro-F1分数。

    arXiv:2503.00128v2 Announce Type: replace  Abstract: Language models offer a way to scale costly, labour-intensive expert annotation, but their ability to reproduce expert judgements remains uncertain. This is particularly challenging in law, where annotators must distinguish the reasoning supporting judicial decisions from other legally relevant discussion. We present AnnoCaseLaw as a densely annotated benchmark comprising $471$ U.S. civil-negligence court opinions with more than $12,000$ expert highlights across five annotation categories. We evaluate proprietary frontier, open-weight, legal-specialised, and decision models on their ability to reproduce these annotations. Models perform better on Facts and Outcome than on Application of Law to Facts, Procedural History, and Relevant Precedents. On Application of Law to Facts, proprietary frontier models achieve the strongest balance of reasoning coverage and precision, while the open-weight model Gemma 4 achieves comparable Macro-F1 
    
[^140]: 通过大规模概念增强的视觉-语言预训练实现的可解释生物医学基础模型

    An Explainable Biomedical Foundation Model via Large-Scale Concept-Enhanced Vision-Language Pre-training

    [https://arxiv.org/abs/2501.15579](https://arxiv.org/abs/2501.15579)

    ConceptCLIP是首个可解释的生物医学基础模型，通过基于2300万图像-文本-概念三元组的MedConcept-23M数据集和新颖的双对齐预训练方法，在实现最先进诊断准确性的同时提供人类可理解的解释。

    

    人工智能（AI）在医学影像中的临床应用需要模型既具备诊断准确性，又能被临床医生理解。当前的多模态生物医学基础模型虽然优先追求性能，但其黑盒特性阻碍了以临床有意义的概念来解释决策过程。在此，我们提出了ConceptCLIP，首个可解释的生物医学基础模型，它在多种成像模态下实现了最先进的诊断准确性，同时提供人类可理解的解释。我们构建了MedConcept-23M，这是最大的预训练数据集，包含涵盖多种医学模态的2300万图像-文本-概念三元组，其中临床概念来源于统一医学语言系统（UMLS）。利用该数据集，我们通过一种新颖的双对齐方法开发了ConceptCLIP，该方法同时学习全局图像-文本表示和细粒度……

    arXiv:2501.15579v3 Announce Type: replace-cross  Abstract: The clinical adoption of artificial intelligence (AI) in medical imaging requires models that are both diagnostically accurate and interpretable to clinicians. While current multimodal biomedical foundation models prioritize performance, their black-box nature hinders explaining the decision-making process in clinically meaningful concepts. Here, we present ConceptCLIP, the first explainable biomedical foundation model that achieves state-of-the-art diagnostic accuracy while delivering human-interpretable explanations across diverse imaging modalities. We curate MedConcept-23M, the largest pre-training dataset comprising 23 million image-text-concept triplets across diverse medical modalities, where clinical concepts are derived from the Unified Medical Language System. Leveraging this dataset, we develop ConceptCLIP through a novel dual-alignment approach that simultaneously learns global image-text representations and fine-gr
    
[^141]: RaZeR：通过冗余零重映射突破NVFP4量化的极限

    RaZeR: Pushing the Limits of NVFP4 Quantization with Redundant Zero Remapping

    [https://arxiv.org/abs/2501.04052](https://arxiv.org/abs/2501.04052)

    RaZeR利用NVFP4编码中冗余的正负零和块缩放因子未使用的符号位，将冗余零自适应重映射为额外量化值，从而在相同内存占用下实现更精确的大语言模型4-bit量化。

    

    最近推出的4位格式NVFP4在量化大语言模型（LLM）推理中展现出卓越的性能和内存优势。然而，我们在NVFP4编码中观察到两类冗余：（1）FP4元素格式由于其带符号数值表示方式同时包含正零和负零，天然存在一个未被使用的量化值；（2）FP8块缩放因子因始终为正而存在一个未使用的符号位。此外，我们发现LLM权重对较低精度的块缩放因子具有更强的容忍度。基于这些观察，我们提出了冗余零重映射，这是一种增强的数值格式，能够在相同内存占用下突破NVFP4的极限，实现更精确的LLM量化。RaZeR利用块缩放因子的冗余位，自适应地将冗余的FP4零重映射为精度更高的额外量化值。

    arXiv:2501.04052v4 Announce Type: replace-cross  Abstract: The recently introduced 4-bit format, NVFP4, demonstrates remarkable performance and memory benefits for quantized large language model (LLM) inference. However, we observe two types of redundancy in NVFP4 encoding: (1) The FP4 element format naturally exposes an unused quantization value due to its sign-magnitude representation that contains both positive and negative zeros. (2) The FP8 block scaling factor has an unused sign bit because it is always positive. Additionally, we find that LLM weights are more tolerant to a lower-precision block scaling factor. Based on these observations, we propose Redundant Zero Remapping (RaZeR), an enhanced numerical format that pushes the limits of NVFP4 for more accurate LLM quantization under the same memory footprint. RaZeR leverages the redundant bits of the block scaling factor to adaptively remap the redundant FP4 zero to additional quantization values with improved accuracy. To demon
    

