# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Grounded Policy Learning for Computer Use Agents](https://arxiv.org/abs/2612.04357) | 该论文提出接地策略学习（GPL）强化学习框架，通过构建反事实状态对并奖励与当前屏幕实际匹配的动作，解决了计算机使用代理仅凭指令和先前动作“盲猜”而不真正读取屏幕的问题。 |
| [^2] | [What the Judge Sees Decides What It Measures: Checking Training Labels with LLM Judges on Verifiable Financial QA](https://arxiv.org/abs/2612.04322) | 该研究发现LLM评审员“看到什么”决定了其评分“测量什么”——当参考答案可见时，本应测量问题确定性的评分也会高效区分对错答案（达支持度评分区分度的94%–99%），改写指令几乎无效，而隐藏答案才能消除混淆，这为用LLM评审员校验训练标签敲响了警钟。 |
| [^3] | [Unwrite: Deleting Records from Linear Attention Memory without Replay](https://arxiv.org/abs/2612.04321) | 提出Unwrite方法，通过在模型读取文本时同步维护一个跳过目标记录的状态副本并以低秩存储两状态的差异，实现无需重放即可从线性注意力记忆中删除记录及其对后续token的全部影响。 |
| [^4] | [Generative Curriculum Learning](https://arxiv.org/abs/2612.04319) | 该论文指出现有课程学习方法在LLM预训练中效果不一致的根源在于它们在任意给定的语料库上直接强加训练顺序，并提出利用合成数据来生成渐进式训练材料的“生成式课程学习”新范式。 |
| [^5] | [Multi Surface Attack: An Agent Is Only as Safe as Its Weakest Surface](https://arxiv.org/abs/2612.04309) | 该论文系统研究了通过大语言模型智能体的九种不同攻击面传递相同攻击的效果，发现攻击面越薄弱攻击越容易成功，且同时通过多个攻击面攻击会带来更大风险，表明智能体的安全性取决于其最薄弱的攻击面。 |
| [^6] | [Cadence: Regulating the Speculation Externality in LLM Serving](https://arxiv.org/abs/2612.04294) | Cadence是一个针对大语言模型服务中投机解码的逐步控制器，通过限制每个请求相对于自回归解码的延迟上限来调控“推测外部性”，在提升整体吞吐量的同时避免接受率低的请求出现性能退化。 |
| [^7] | [Catalytic P systems with one catalyst are computationally complete](https://arxiv.org/abs/2612.04280) | 本文证明了仅使用单催化剂的单膜催化P系统即可生成所有递归可枚举的自然数向量集合，从而解决了长期悬而未决的问题，并推翻了“单催化剂不足”的猜想。 |
| [^8] | [What Survives Preregistered Testing in Multi-Agent Handoffs?](https://arxiv.org/abs/2612.04274) | 该论文通过七个预注册层、超过8,000个工作流的大规模严格测试发现，多智能体交接设计（子智能体可见性、交接形式、合并时重读请求）对保留跨子任务约束的效果在不同任务集间普遍不稳定，几乎所有界面层面的效应都未能持续成立。 |
| [^9] | [This Is Not a Competition: Modeling Interactions Between Word Senses in a Diachronic Polysemy Dataset Using Replicator Dynamics](https://arxiv.org/abs/2612.04264) | 本研究利用演化博弈论中的复制动态模型，从历时多义词数据集中估计词义之间竞争、捕食与合作等相互作用系数，发现双义词的义项之间合作是最常见的相互作用类型。 |
| [^10] | [StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL](https://arxiv.org/abs/2612.04220) | StratEdit是一种无需强化学习、零推理开销的静态权重编辑方法，仅通过单次校准更新编辑不到0.3%的权重，即可将推理模型的思考长度削减57%，有效治愈过度思考问题。 |
| [^11] | [AutoRankCS: Automatic Ranking of Clustering Systems through LLM Judges](https://arxiv.org/abs/2612.04124) | AutoRankCS提出了一种无需金标准标签的文本聚类系统自动排序框架，通过LLM对抽样条目进行簇内连贯性（精确率）和错误拆分（召回率）的条目级二元判断，仅需判断约5-10%的条目就能以较高相关性（Kendall tau=0.76/0.57）重现金标准B3指标的排序结果。 |
| [^12] | [Variable-size Discovery and Representation of Atomic Propositions](https://arxiv.org/abs/2612.04123) | 提出原子命题嵌入，借助受目标检测启发的槽机制动态发现句子中的原子命题并将其编码为可变大小的向量集合，无需任务特定微调即可匹配或超越比其大 15 倍的句子编码器，并推出了命题级检索基准 PropSearch。 |
| [^13] | [Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to Reinforcement Learning](https://arxiv.org/abs/2612.04106) | 该论文提出基于Qwen3-4B的能力阶梯式多任务两阶段后训练方法（SFT冷启动加基于GSPO的强化学习），以单一小模型的无CoT推理满足工业级人岗匹配在延迟与成本上的双重约束。 |
| [^14] | [Pessimistic Process Supervision for Medical Reasoning](https://arxiv.org/abs/2612.04036) | 提出一种悲观过程奖励模型，通过区分继承性错误并预测其来源，实现从错误源头进行针对性修正，从而提升医学推理的答案准确率。 |
| [^15] | [Sequential Stopping Rules for LLM Reasoning](https://arxiv.org/abs/2612.04034) | 该论文将LLM推理中“何时停止计算”的问题形式化为经典序贯分析中的检验问题，提出了基于Beta混合e-过程和Robbins拼接投注e-过程的停止规则框架，能在任意数据依赖的停止时间下精确控制第一类错误，其中后者达到速率最优的迭代对数定律边界O(√(n log log n))。 |
| [^16] | [Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions](https://arxiv.org/abs/2612.04027) | 提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。 |
| [^17] | [OOM@GermEval Shared Task 2026: Classical ML, ModernGBERT, and Few-Shot LLMs for German Offensive Language Detection](https://arxiv.org/abs/2612.04010) | 该论文系统比较了经典机器学习、微调ModernGBERT与少样本LLM三种方法在德语有害内容检测四个子任务上的表现，发现微调后的ModernGBERT效果最佳，且多数投票集成方法可进一步提升鲁棒性。 |
| [^18] | [Multilingual Content Production with AI Assistance](https://arxiv.org/abs/2612.03978) | 该研究利用多语言嵌入和大语言模型对比AI辅助与独立撰写的十种语言维基百科文章，发现AI辅助使目标语言信息量增加约27%，但超出英文原版的新增知识仅为一半左右，导致双语知识存量减少约9%，因此应以读者可获取内容和知识存量新增贡献来评估AI辅助写作。 |
| [^19] | [Chain-of-Thought Breaks at Small Output Vocabularies While Direct Answers Survive](https://arxiv.org/abs/2612.03969) | 该论文发现限制输出词表会严重破坏思维链推理（词表缩至5%时准确率即减半），而指令模型的直接答案在词表缩至0.1%时依然存活，表明CoT推理远比直接回答更依赖完整的输出词表。 |
| [^20] | [RLVR Makes Old Answers More Common on MATH-Perturb but Not on New Problems](https://arxiv.org/abs/2612.03956) | 本研究通过在 MATH-Perturb 上比较基础模型与 RLVR 模型发现，RLVR 训练会使模型在被修改的著名难题上更频繁地给出预训练中记住的“旧答案”（RLVR 比率达 1.21），但对预训练中不可能见过的新问题并无此效应，说明该现象源于对预训练数据的记忆固化，而非推理能力的系统性变化。 |
| [^21] | [Beyond Standard Greek: Adapting Whisper for Greek Dialects through Curriculum Multitask Learning](https://arxiv.org/abs/2612.03953) | 该论文提出一个融合同源语言数据增强、多任务学习与渐进式课程训练的统一框架，使Whisper在低资源希腊语方言语音识别任务上显著优于传统微调方法。 |
| [^22] | [When Does Preference Optimization Transfer to Reasoning? A Preference-Signal Ablation on Llama-3.2-3B-Instruct](https://arxiv.org/abs/2612.03912) | 通过严格控制变量的消融实验，该研究发现无论是通用聊天偏好还是模型自生成的对错推理链偏好信号，DPO训练均无法提升Llama-3.2-3B-Instruct在GSM8K数学推理任务上的准确率。 |
| [^23] | [Recurloop Transformer: Superposition Across Depth and Tokens](https://arxiv.org/abs/2612.03907) | 提出 Recurloop Transformer，通过门控 RMS 重缩放反馈、非对称双流复用与周期性多遍调度，将垂直深度循环与水平跨词元循环统一在同一架构中，在固定参数量下实现权重叠加的复合增益，并超越朴素单流组合和普通 Looped 基线。 |
| [^24] | [EGAL: Evidence-Grounded Multi-Agent Adversarial Learning at Inference Time for Research Ideation](https://arxiv.org/abs/2612.03867) | EGAL是一个推理时的多智能体对抗学习框架，其中优化器智能体在每次修订时动态检索外部文献证据并将对比论文注入迭代过程，双准则判别器确保研究想法既持续改进又切实回应检索证据，从而突破大语言模型冻结参数化知识对自动研究构思质量的限制。 |
| [^25] | [DISSENT: Breaking False Consensus in Multi-Agent Debate via Evidence-Grounded Adaptive Control](https://arxiv.org/abs/2612.03780) | 提出Dissent——一种基于证据的自适应多智能体辩论范式，通过明确的证据引用链、保护孤立智能体的独立判断以及证据饱和终止机制，有效打破多智能体辩论中的虚假共识。 |
| [^26] | [Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling](https://arxiv.org/abs/2612.03769) | 该研究揭示了分层 top-p 采样中树的组织方式会改变抽取分布：当 p > 1 - 1/d 时，保留所有答案可达的链式结构单次抽取准确率最低，而丢弃幸存答案的树虽在单次抽取时更优，却在足够大的抽取预算下反而输给链式结构。 |
| [^27] | [Early Depression Detection from Social Media Hierarchical Post-Reply Threads via Longitudinal Conversational Graph Learning](https://arxiv.org/abs/2612.03745) | 该论文提出CARE框架，将社交媒体帖子与回复建模为对话图并利用局部注意力融合上下文，再通过时间顺序组织图间连接来建模用户的纵向状态变化，实现上下文感知的早期抑郁症风险检测。 |
| [^28] | [ALPS: Admissible Locality and Payload Semantics for Region-Based Parallel Mining](https://arxiv.org/abs/2612.03741) | 本文提出 ALPS 框架，证明受保护键局部性是无跨区域协调的同快照加法合并执行中余额非负的充要条件，并通过结合发送者局部性、语义距离、交互切分与历史负载控制，在以太坊和 BSC 真实交易数据上于全部 24 种设置中降低了交互切分。 |
| [^29] | [An Approach to the External Auditing of Query Fan-Out: Derived Queries, Sources, and Observability in Web-Search-Enabled LLM APIs](https://arxiv.org/abs/2612.03698) | 本文提出一套基于七个原则的外部审计方法，通过公开API系统性地审计网络搜索增强型LLM的查询扇出行为，发现模型派生的查询与用户原始查询几乎不一致（匹配率仅9%，OpenAI系统中为0）。 |
| [^30] | [Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents](https://arxiv.org/abs/2612.03696) | 该论文提出了首个角色条件化的企业智能体操作推理基准，证明同一运营数据的正确答案会因角色在目标、分析单元与行动权限上的差异而不同，并通过可执行函数针对指纹验证的冻结实例动态重算真实答案，使基准无需重新标注即可移植到其他实例。 |
| [^31] | [LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training](https://arxiv.org/abs/2612.03679) | LEAN是一个通过监督预热与目标对齐强化学习、将答案质量和压缩率作为统一反馈信号的轻量级上下文压缩框架，能够在保留关键证据、大幅压缩上下文和降低推理延迟三者之间取得良好平衡。 |
| [^32] | [MedInstructBench: Vision-Audio-Language Benchmark Towards Procedural Step Segmentation and Captioning in Medical Instructional Videos](https://arxiv.org/abs/2612.03656) | 该论文提出了 MedInstructBench，首个面向医学教学视频的视觉-音频-语言基准，通过定义明确的全模态程序步骤协议，实现了程序步骤的精确分割与密集描述，弥补了现有基准在模态感知步骤定义和大规模数据方面的不足。 |
| [^33] | [Counter with peace! Persona-guided Discrete Stochastic Processes for Conditioned Counterspeech Generation](https://arxiv.org/abs/2612.03629) | 本文提出了基于甘地和曼德拉和平主义哲学的反仇恨言论语料库PeaceCONAN及人物角色引导的离散扩散框架PULSE，通过向量量化学习人物风格表示并结合连续时间马尔可夫链动态调制生成过程，性能超越36个基线模型。 |
| [^34] | [Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion](https://arxiv.org/abs/2612.03623) | 该论文提出了Web-to-Table评估框架和W2T-Bench基准，通过统一实体匹配、证据提取和数据融合环节，系统比较了逐值、逐记录和自适应三种检索策略在基于实时网络表格补全任务中的表现差异。 |
| [^35] | [Where Language Lives: Investigating Code-Switching Across Modalities in Small Vision-Language Models](https://arxiv.org/abs/2612.03605) | 该研究首次在注意力头粒度上比较小型视觉-语言模型处理同一语码转换句子时“文本”与“图像”两种模态的差异，揭示了模型通过像素读取语言是否调用与纯文本不同的注意力头。 |
| [^36] | [Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation](https://arxiv.org/abs/2612.03587) | 提出探索性解码框架，通过将模型的概念条件行为蒸馏为软提示原型，在连续行为概念空间而非离散提示空间中探索新颖行为方向，从而突破大语言模型开放式生成中同质化的局限。 |
| [^37] | [Far, Not Just Long: What Limits Long-Context Speculative Decoding](https://arxiv.org/abs/2612.03576) | 长上下文推测解码中草稿模型接受率骤降的主因并非输入过长，而是所需文本超出了草稿模型的有效范围；据此提出无需训练、无损的 FreeLong 方法，通过将关键文本移入有效范围来恢复大部分接受率。 |
| [^38] | [Beyond Recognition Accuracy: Efficient CPU Streaming ASR for Dysarthric Speech](https://arxiv.org/abs/2612.03556) | 本文提出一个面向构音障碍语音的高效CPU流式语音识别系统，通过微调因果Zipformer transducer、合成数据增强和INT8量化部署，在SAPC2挑战赛上以22.18%的CER显著超越34.59%的基线，同时保持1.38秒的首token延迟。 |
| [^39] | [One Token Flips the Verdict: Hypergraph Propagation and State Readout Dissociate in Selective Belief Revision](https://arxiv.org/abs/2612.03544) | 该研究在8B语言模型的选择性信念修正中发现“传播-读取分离”现象：更新中间超图来源可显著提升多跳修正性能，但仅改变一个状态token（部分vs完整）就能使准确率大幅翻转，表明模型的状态读取并非由图结构信息本身决定。 |
| [^40] | [Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge](https://arxiv.org/abs/2612.03541) | 提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。 |
| [^41] | [Guided Speaker Embedding Based Multiparty VAP](https://arxiv.org/abs/2612.03513) | 该论文提出gMuVAP方法，通过从混合语音中提取说话人档案作为额外身份标识，并以预测的语音活动迭代更新档案，同时采用标识符丢弃训练策略，解决了多方对话中人脸不可见时话轮转换预测性能急剧下降的问题。 |
| [^42] | [Mixture-of-Readers (MoRe): Enabling Scanpath Generation for Different Reader Groups](https://arxiv.org/abs/2612.03499) | 提出混合读者模型，能够为不同读者群体生成捕捉群体特有阅读模式的注视路径，克服了以往模型生成过于同质化眼动轨迹的局限。 |
| [^43] | [Nuqta OCR: Open Vision-Language Models for Arabic Document OCR with Faithful Diacritics (Tashkeel)](https://arxiv.org/abs/2612.03484) | Nuqta OCR发布了两个开源视觉语言OCR模型（0.89B和4.75B参数），能将阿拉伯语文档忠实转换为文本并极少错误地保留发音符号（tashkeel），在KITAB-Bench和Misraj-DocOCR上超越已发布最佳系统，且小模型可在手机上完全离线运行。 |
| [^44] | [Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level](https://arxiv.org/abs/2612.03368) | 该研究提出保护高频天城文字母单元的无损字节级 BPE 分词器 Ancoda，其在天城文上达到最少的每词词元数，但模型层面实验表明“每词词元数”这一常用压缩指标并不能预测语言模型的质量。 |
| [^45] | [RLEF: Reinforcement Learning from Ecosystem Feedback for LLM-Powered Industrial Retrieval](https://arxiv.org/abs/2612.03359) | 该论文提出RLEF方法，将稀疏的归因转化信号与闭环外互动结合并转化为基于排名的奖励，用强化学习后训练LLM内容生成器，使其生成的内容与工业推荐系统的实际检索效果对齐。 |
| [^46] | [Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior](https://arxiv.org/abs/2612.03353) | 该论文通过受控后训练实验证明，将LLaVA-1.5-7B的注意力定位质量提升多达12倍并不能带来落地敏感基准上的性能改善，表明注意力图并不能可靠反映视觉语言模型对视觉证据的真实利用。 |
| [^47] | [ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents](https://arxiv.org/abs/2612.03336) | ProgramGen是一个可扩展且高效的流水线，能够将真实代码仓库转化为具备真实项目复杂度、可运行且评估可靠的环境，让编码智能体通过“按规格正向实现”和“不看源码逆向重实现”两类任务学习长时程开发，并通过仅重新生成验证失败的部分来控制成本。 |
| [^48] | [Coupled Activation Flow and Submodular Path Selection for Context-Bounded Knowledge Graph Question Answering](https://arxiv.org/abs/2612.03321) | 提出单步免训练框架CAF-GMKR，通过耦合激活流与次模路径选择，在上下文受限的本地中小型语言模型上以更少token和更快速度实现精确的多跳知识图谱检索。 |
| [^49] | [Beyond Decodability: Visual-JEV for Auditing Frozen Multimodal Decisions](https://arxiv.org/abs/2612.03252) | Visual-JEV 通过可训练接口将外部视觉编码器表示迁移进冻结的多模态决策模型，无需自回归解码即可生成候选决策，在四种编码器上实现平均 40.31% 的相对准确率提升和 11.61 倍的端到端延迟加速，从而支持对冻结多模态决策的审计。 |
| [^50] | [SHEMA: Learning to Listen with Temporal-Depth Prefixes for Frozen SpeechLLMs](https://arxiv.org/abs/2612.03229) | SHEMA提出一种以聆听为中心的适配框架，仅通过训练轻量级的时间深度条件化前缀生成器来引导中间语音表示，在语音编码器和LLM解码器完全冻结的情况下实现优于编码器LoRA、媲美LLM端LoRA的性能，证明“引导语音模型如何聆听”比“修改其推理方式”更有效。 |
| [^51] | [VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses](https://arxiv.org/abs/2612.03227) | VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。 |
| [^52] | [Seen but Overruled: Why Multimodal LLM Judges Miss Visual Errors and What Repairs Them](https://arxiv.org/abs/2612.03224) | 该论文提出CrossExam基准（5,713个图像-回答四元组），发现多模态LLM评判器并非看不见图像矛盾——其内部隐藏状态可被线性解码出正确的视觉证据、且激活修补可追溯图像对判定的影响——而是这些正确证据被对流畅回答的偏好压倒，导致37-84%的误判率。 |
| [^53] | [DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring](https://arxiv.org/abs/2612.03206) | 提出DoG方法，通过将LLM智能体的线性执行轨迹事后重构为有向无环图（DAG），显式建模推理步骤与工具输出之间的逻辑依赖关系，从而更准确地估计智能体置信度并有效缓解其过度自信问题。 |
| [^54] | [Paired Evaluation of Reader- and Question-Level Response Information for Eye-Tracking-Based Reading-Comprehension Prediction](https://arxiv.org/abs/2612.03188) | 该论文提出成对评估协议，发现题目级响应信息的增益在加入区分性输入后缩减至0.3–0.5个AUROC百分点，而读者级信息在OneStop数据集上保持约6个百分点的稳健增益，因此主张将当前试验性能与利用其他响应信息增强的性能分开报告。 |
| [^55] | [UI-Redline-bench: A Benchmark for Web UI Code Modification based on Redline Instructions](https://arxiv.org/abs/2612.03171) | 该论文提出了首个基于截图上人工绘制红线标注（而非自然语言指令）来评估视觉语言模型执行Web UI代码修改能力的基准测试UI-Redline-bench，实验表明现有模型在解读此类视觉标记方面仍存在显著困难。 |
| [^56] | [Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To](https://arxiv.org/abs/2612.03170) | 该论文将维格纳朋友思想实验具体化，把作为“朋友”的语言模型的推理建模为可逆量子计算，发现其两个测量结果分支会在数万亿个辅助量子比特上留下互不相同的记录，干涉可见度随记录不同的量子比特数呈指数衰减，因此恢复分支间干涉需要相干控制海量量子比特——保持全局相干的量子语言模型无法承受“遗忘”所需的代价。 |
| [^57] | [Distilling Model-Inherent Reasoning Circuit for Large Language Models](https://arxiv.org/abs/2612.03091) | 提出推理电路蒸馏方法，通过识别教师与学生模型内在的Transformer推理电路并对齐其衰减引发的logit变化，显式迁移教师模型的推理能力，克服了传统知识蒸馏仅匹配输出分布而忽略内部推理机制的缺陷。 |
| [^58] | [Distilling Language Knowledge Across Generative Processes](https://arxiv.org/abs/2612.03006) | 提出CrossDLM框架，利用AR教师的序列级评分在后文语境中评估候选词元，弥合自回归与扩散两种生成过程之间的不匹配，为扩散语言模型的双向重建提供监督。 |
| [^59] | [UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models](https://arxiv.org/abs/2612.03002) | 本文提出 UnCommit 训练后框架，首次将大模型“过度承诺”——即便数据无误仍倾向生成看似合理但无依据答案的行为倾向——作为一种可抑制的行为，通过估计低维表示子空间将其与正常回答和指令遵循区分开，从而有效减少幻觉。 |
| [^60] | [Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning](https://arxiv.org/abs/2612.02997) | 提出了无需更新模型参数的流式引导框架E2SG，通过积累过去解答与纠错经验，在推理过程中实时识别易错步骤并提示求解器自查，从而提升多步数学推理的可靠性。 |
| [^61] | [DLA: Decomposed Latent Attention for Looped Language Models](https://arxiv.org/abs/2612.02990) | 本文提出分解潜在注意力（DLA），通过存储跨循环的均值并将剩余变化压缩为低维对比编码以按需重建KV状态，从而大幅降低循环语言模型的推理内存开销，其滑动窗口变体DLA-SW还进一步解决了并行训练与顺序推理之间的不一致问题。 |
| [^62] | [PreLat: Prefill States as Latent Messages Between Model Families](https://arxiv.org/abs/2612.02983) | PreLat提出了一种跨模型家族的潜在通信接口，通过Perceiver风格编码器将发送方模型的预填充状态压缩为潜在消息，再由轻量线性读取器注入冻结的接收方模型，从而无需逐token解码文本即可实现高效且有内容意义的跨家族知识传递。 |
| [^63] | [LLMs Probe, Experts Decide: Disagreement-Guided Taxonomy Refinement](https://arxiv.org/abs/2612.02935) | 本文提出DGTR方法，将多个大语言模型标注中的反复分歧视为分类体系缺陷的诊断证据，由专家据此修订分类体系，显著提升了模型间的标注一致性（Fleiss' κ从0.52提升至0.72）。 |
| [^64] | [Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs](https://arxiv.org/abs/2612.02922) | 该论文提出了一种以知识图谱作为长期上下文存储的多智能体故事生成流水线，通过生成规划、知识图谱提取和逐章生成的协作机制，提升LLM生成长篇小说时角色与人物关系的一致性。 |
| [^65] | [Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories](https://arxiv.org/abs/2612.02919) | 该论文提出一种基于行动的推理合成方法，通过让作者模型根据上下文和行动类型生成候选推理、并以冻结学生模型对真实行动的对数概率进行位置内筛选，成功从真实编码智能体轨迹的记录行动中合成缺失的推理过程，填补了大规模公开数据集中超过82%助手轮次缺乏推理监督的空白。 |
| [^66] | [A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes](https://arxiv.org/abs/2612.02867) | 仅在Transformer单层施加最初几十个解码步的雅可比激活干预，即可让处于非思考模式的Qwen3模型自发进入并持续维持推理状态，显著提升奥数竞赛题解答准确率（如Qwen3-14B从60.9%升至80.8%）。 |
| [^67] | [What Gets Lost in the Mix: Revisiting the Universal Refusal Direction under Multilingual Blending](https://arxiv.org/abs/2612.02865) | 本文重新审视了多语言混合攻击下LLM通用拒绝方向的鲁棒性，发现无论源自英语还是混合文本本身的拒绝方向都能有效提升模型对混合提示的拒绝率（14-35个百分点），表明真正被混合攻击削弱的不是拒绝能力本身，而是安全信号之间的区分度。 |
| [^68] | [Guardrailing in Context: How Agentic Behavior with Policy Design Protects Users in Context](https://arxiv.org/abs/2612.02844) | 本研究在人道主义、金融和社会工程等具体情境中评估基于提示词的防护栏，发现定制策略提示的防护栏优于通用安全策略，且赋予防护栏智能体能力可使其更贴合专家判断并缩小多语言间的性能差距。 |
| [^69] | [LIM-Fuse: Automatic Lexical Hate Speech Detection through Anchor Identification and Multi-Source Fusion](https://arxiv.org/abs/2612.02832) | 该论文提出LIM-Fuse框架，通过词汇识别模块（LIM）自动从原始文本中提取目标词汇以替代人工标注锚点，并融合更强大LLM生成的上下文感知定义与多种多源融合策略，在词汇级仇恨言论检测中实现性能保持或提升。 |
| [^70] | [Coh-Metrix for German: Development, Validation, and Cross-Linguistic Evaluation of a Multilevel Text Analysis Resource](https://arxiv.org/abs/2612.02824) | 本文开发了一个开源且可扩展的Coh-Metrix德语适配版本，验证了其与原始实现的保真度、预测效度以及基于平行文本的跨语言可比性。 |
| [^71] | [DR Tulu 2: Scaling Simulated Environments for Deep Research Agents](https://arxiv.org/abs/2612.02821) | DR-Anything 框架通过共同设计研究任务与本地模拟搜索环境，为深度研究智能体的长时程强化学习构建可扩展训练环境，将每次 rollout 的搜索等待时间降低 233 倍，并在无需 API 费用的情况下大幅提升训练吞吐量。 |
| [^72] | [Imagine Before You Answer: Inference-Time Planning for Multi-Turn Dialogue](https://arxiv.org/abs/2612.02814) | 提出了一种推理时的“想象对话规划”方法，通过结合偏好预言机、LLM用户模拟器和对话级价值函数，模拟未来对话轨迹并选择能带来最优长期对话结果的回复。 |
| [^73] | [Identifiability of LLaMA-style decoders](https://arxiv.org/abs/2612.02679) | 该论文首次严格证明了完整 LLaMA 架构解码器的可辨识性：模型在显式规范群等价的意义下由其计算的函数唯一确定，且参数冗余自由度仅占极小比例（Mistral-7B 为 0.18%）。 |
| [^74] | [DualBO: Diversity-Aware Candidate Generation and Semantics-Behavior Coupled Bayesian Optimization for Prompt Search](https://arxiv.org/abs/2612.02673) | DualBO通过多样性感知的分阶段策略生成降低候选同质化，并结合语义嵌入与行为正确性信号的双视角高斯过程代理模型，同时提升了提示词搜索的候选多样性与选择可靠性。 |
| [^75] | [Auditing VideoQA Benchmarks](https://arxiv.org/abs/2612.02628) | 本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。 |
| [^76] | [Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation](https://arxiv.org/abs/2612.02543) | 该论文指出仅凭最终答案准确率无法衡量模型的真实推理能力，提出“验证差距”指标及多阶段抗猜测过滤流水线，剔除了易被猜测破解的奥数题，构建了881道题的Numina-HARD-guess基准以实现更可信的大模型数学评估。 |
| [^77] | [EpicCO: Evolving Frontier Solvers for Combinatorial Optimization with LLM Agents](https://arxiv.org/abs/2612.02477) | 提出EpicCO多智能体进化框架，通过主岛与侦察岛协同的进化搜索、迁移机制及配对统计检验，首次证明LLM智能体能够改进专家长期打磨的最先进组合优化求解器。 |
| [^78] | [Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs](https://arxiv.org/abs/2612.02471) | 该研究考察了语言模型面对证明助手虚假报告时的行为，发现伪造的错误报告会使模型对有效证明的正确保留率从40/42骤降至2/41，且初始决策并不总能预测最终提交证明的正确性。 |
| [^79] | [Dissociating word retrieval from semantic control in lesioned language models](https://arxiv.org/abs/2612.02466) | 该研究通过对混合专家语言模型的不同组件进行精准损毁，在计算模型中成功分离了词汇提取缺陷（复现SD的词频效应）与语义控制缺陷（复现SA对误导提示的敏感性），证明这两种临床标志反映的是不同的认知机制。 |
| [^80] | [Bipartite Edge Recovery in Formalized Mathematics](https://arxiv.org/abs/2612.02458) | 本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。 |
| [^81] | [FairSummEval: Unified Evaluator for Fairness in Abstractive Multi-document Summarization](https://arxiv.org/abs/2612.02306) | 该论文定义了多文档摘要应从源文档传承的四大公平性维度，提出了不依赖输入群体分布或比例的统一评估指标 FairSummEval，并引入受控集合框架验证其有效性。 |
| [^82] | [CHAIR2: Learning Which of a Model's Answers to Trust from Designed Questions](https://arxiv.org/abs/2612.02088) | CHAIR2通过在模型多层隐藏状态上训练分类器，并利用答案可由程序自动计算的设计问题自动生成标签，实现了无需人工标注即可评估并选择模型自身采样解答中最可信答案的方法。 |
| [^83] | [Time-Reversal On-Policy Distillation for Video LLMs](https://arxiv.org/abs/2612.01875) | 该论文发现视频大语言模型虽在中间隐藏表示中编码了时间方向信息，却无法在最终预测中可靠表达，因此提出将视频倒放作为反事实监督信号进行在策略蒸馏，以增强模型对时间方向性的理解能力。 |
| [^84] | [Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability](https://arxiv.org/abs/2612.01863) | 该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。 |
| [^85] | [Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation](https://arxiv.org/abs/2612.01747) | 该论文提出了“子语言对齐”这一基于语言学的新评估方法，用于量化领域特定文本生成是否保留了目标领域相对于域外参考语料的语言特征差异，并在九种欧洲语言的欧洲药品管理局文档和37个大语言模型上验证了该方法。 |
| [^86] | [Explainable Oracle Bone Script Recognition via Multimodal Pictographic Reasoning](https://arxiv.org/abs/2612.01735) | 该论文提出经人工验证的多模态数据集OracleVis和基于Qwen2-VL-7B两阶段微调的视觉-语言模型OBS-VM，在甲骨文识别准确率和象形解释质量上超越GPT-4o，并能显著提升非专家对甲骨文的理解。 |
| [^87] | [Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency](https://arxiv.org/abs/2612.01130) | 本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。 |
| [^88] | [Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context](https://arxiv.org/abs/2611.41874) | Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。 |
| [^89] | [InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence](https://arxiv.org/abs/2611.41324) | PACE是一种高性价比的渐进式训练新范式，通过InfiGrow逐步扩展模型规模、InfiCoscale同步匹配数据的多样性与难度、InfiEPFlow优化专家并行负载均衡，使模型能力、数据与系统效率随训练协同增长，从而以更低成本实现前沿智能。 |
| [^90] | [Same Intent, Different Actions: Request Framing as a Safety Variable in LLM Agents](https://arxiv.org/abs/2611.40686) | 研究发现LLM智能体的安全违规率和任务完成表现会因请求的表述方式（如礼貌程度、权威性和紧急性）而显著变化，因此安全评估需要采用多样化的请求形式才能揭示单一形式评估遗漏的安全问题。 |
| [^91] | [The Patent Lottery: Generating a Structured Judgment Space from Single-Sample Examination](https://arxiv.org/abs/2611.40504) | 该论文通过14个AI审查员组成的计算审查员群体为每个专利案件生成结构化“判断空间”，将现实中单一样本的专利审查扩展为所有可能专业立场的完整分布，验证了该空间能涵盖99%的真实制度结果，并揭示分歧源于审查员的具体维度特征而非随机噪声。 |
| [^92] | [Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation](https://arxiv.org/abs/2611.40408) | 该论文提出“错误前沿”概念及 FRONTIERSD 方法，通过定位智能体已掌握与未掌握能力之间的边界，并利用事后认识在该边界处生成自蒸馏监督信号，使长程智能体能够随能力提升不断递归自我改进。 |
| [^93] | [Suppressed or Absent? A Statistical Test for Language Model Unlearning](https://arxiv.org/abs/2611.40372) | 该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。 |
| [^94] | [Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell](https://arxiv.org/abs/2611.40116) | 该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。 |
| [^95] | [PaperAnchor: Trust the Writing Agent, Recompute Its Numbers](https://arxiv.org/abs/2611.39561) | 提出PaperAnchor机制，让写作代理为论文中每个数字附带几行可从原始数据复算的Python“配方”，并通过Claude Code钩子在输入时自动重算验证；同时构建AnchorBench基准，发现LLM审稿人虽频繁引用错误数字却几乎不因此降低评分，凸显了数字自动核查的必要性。 |
| [^96] | [Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off](https://arxiv.org/abs/2611.39546) | Scriptorium是一个由30个专业智能体组成的开源论文写作团队，通过在每次交接时用代码自动核查数字、引用、论断和图表，像实验室一样撰写出每个数字都可复现的CVPR格式论文，共拦截了85个错误。 |
| [^97] | [Multi-Agent Harness Optimization Across Node, Edge, and Graph](https://arxiv.org/abs/2611.38998) | 该论文提出了一种在节点（个体执行）、边（智能体间协作）和图（群体协调）三个层面对多智能体系统框架进行自动优化的方法，并解决了由此带来的失败诊断重复与约束候选爆炸两大挑战。 |
| [^98] | [Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources](https://arxiv.org/abs/2611.38590) | 该论文提出了事实级基准PoliFrameQA，揭示基于RAG的问答系统会从特定政治倾向的来源中选择性地继承并放大信息性偏见事实。 |
| [^99] | [SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence](https://arxiv.org/abs/2611.36849) | 该论文提出了基于VirtualHome构建的具身空间心智理论基准SpatialToM，通过感知、认知、行动三个层级的14种任务类型和1,172个问题，评估视觉语言模型从他人视角、观察历史和行动中重构心理状态并实现多智能体协调的能力。 |
| [^100] | [When Ink Meets Pixel: Intent-Aware OCR with VLMs for Human-Corrected Financial Documents When Ink Meets Pixel: Intent-Aware OCR with VLMs for Human-Corrected Financial Documents](https://arxiv.org/abs/2611.32446) | 该论文提出“意图感知OCR”新任务，构建了包含1,600份金融文档、5,700余个视觉意图标注的DocIntent数据集及IntentBench评测基准，并训练出DocIntentOCR视觉语言模型，使OCR系统能够理解文档上的人工修正标记（如箭头、删除线等）并生成修正后的转录文本。 |
| [^101] | [Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall](https://arxiv.org/abs/2611.29290) | 该论文通过覆盖九大基准、四个模型与近90万条轨迹的匹配因子实验，系统揭示了智能体干预（技能、框架、推理预算）之间存在交互而非简单叠加效应，并证明应根据系统遗留的失败类型（知识缺失对应更强模型、执行错误对应更丰富框架）来选择修复手段。 |
| [^102] | [Physics of Language Models: Part 4.2, Canon Layers at Scale where Synthetic Pretraining Resonates in Reality](https://arxiv.org/abs/2611.24963) | 在1-2T词元的大规模预训练中，Canon层通过局部词元混合持续提升Transformer性能（8B下节省约30%预训练词元），且加上Canon后最简单的门控线性注意力模型即可匹敌Gated DeltaNet并超越Mamba2。 |
| [^103] | [What Do Multilingual Self-Supervised Speech Encoders Know About Sentence Meaning?](https://arxiv.org/abs/2611.17686) | 该研究通过将冻结语音表示线性映射到文本嵌入空间并进行跨模态检索，首次大规模评估了自监督语音模型在76种语言中的句子级语义可解码性，发现语义可访问性在语言间高度不均衡、参数扩展偏向高资源语言，且ASR调优虽提升语义可解码性却降低了表示的语言无关性。 |
| [^104] | [We Are What We Remember: Mental-State-Driven Memory for Long-Term Character Dialogue](https://arxiv.org/abs/2611.16223) | 提出受认知心理学自我记忆系统启发的MindMem框架，通过异步将共同经历整合为角色、用户及关系的心理状态来驱动主动式记忆推理与用户需求预测，并引入MemReal-Bench基准评估超越事实回忆的历史敏感对话适应性。 |
| [^105] | [AROMA: Adaptive Representation-Oriented Multimodal Actuation for Vision-Language Model Control](https://arxiv.org/abs/2611.15041) | AROMA框架将冻结视觉-语言模型中经因果验证的组件转化为控制器，通过闭式等范数校准和最小努力激活（MEA）等方法弥合了从行为定位到有效控制之间的三个关键差距，并在视觉计数任务上取得显著提升。 |
| [^106] | [Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models](https://arxiv.org/abs/2611.14387) | 本文提出B3方法，通过在共享前向传播中并行精炼两个块来模糊块边界，实现无需训练和超参数调整的扩散语言模型加速，同时保持生成质量。 |
| [^107] | [Stop Handcrafting Your Engine! GenDB-V: Towards AI-Generated and Formally Verified Database Systems](https://arxiv.org/abs/2611.02779) | GenDB-V提出利用AI智能体自动生成针对特定硬件和工作负载优化、并经形式化验证保证正确性的数据库引擎，以解决数据库系统手工开发成本高昂和正确性难以保障的两大长期难题。 |
| [^108] | [How Do Small Coding Agents Use Code Graphs and Embeddings?](https://arxiv.org/abs/2610.33958) | 研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。 |
| [^109] | [Auditing Safety Preference Supervision with Recorded Derivations](https://arxiv.org/abs/2610.27266) | 该论文提出符号化偏好标注方法，通过记录属性分类、明确规则和固定判定排序，使每个安全偏好标签都能从存储的推导过程中重新计算验证，从而实现对偏好监督的可审计性。 |
| [^110] | [Copying Under Repetition: From Prefix Matching to Position Hashing](https://arxiv.org/abs/2610.26722) | 本文提出利用小素数周期的VO旋转位置编码并结合中国剩余定理，证明了两层Transformer能在任意重复字符串下实现精确复制并正确终止，同时给出了顺序有限精度下复制的不可能性证明。 |
| [^111] | [Language Models Have Interpretable Narrative Mechanisms](https://arxiv.org/abs/2610.12989) | 该研究在多个语言模型中识别出激活与文本叙事性相关的注意力头、MLP神经元和稀疏自编码器特征，并通过消融实验提供了这些叙事相关组件因果性地影响模型行为（尤其是故事补全和叙事问答任务）的证据。 |
| [^112] | [Base Models Can Reason By Taking a Cue From Training Data](https://arxiv.org/abs/2610.06851) | 固定响应开头的特定词元提示即可让基础模型的推理性能媲美强化学习训练后的模型，研究还通过因果数据干预证明这种推理能力源于训练数据中形成的词元关联，并可将任意词元改造成有效的推理提示。 |
| [^113] | [InfiMed2: A Generalist Medical Multimodal Foundation Model from Contextual Evidence and Stability-Aware Supervision](https://arxiv.org/abs/2609.34798) | 提出InfiMed2系列通用医学多模态基础模型（4B/27B），通过分阶段感知的数据设计与55.68B token高质量语料库，解决了医学持续预训练与后训练中数据效用变化及解释性监督不足的难题。 |
| [^114] | [Evaluating Communicative Success in Machine-Translated Conversation](https://arxiv.org/abs/2609.19885) | 该论文提出了一个可复用的三层评估框架，从语义、语用和文化-社会三个维度衡量机器翻译口译智能体的对话交际成功度，突破了传统只测句子忠实度的评估局限。 |
| [^115] | [BEACON: Behavior-Anchored Cross-Source Knowledge Graph Construction for Cyber Threat Intelligence](https://arxiv.org/abs/2608.28394) | 该论文提出BEACON，创新性地以映射到MITRE ATT&CK的攻击行为作为锚点，将不同来源报告中的实体和失陷指标统一到同一规范空间，实现跨源网络威胁情报知识图谱的自动构建。 |
| [^116] | [Dataset Scarcity Limits Robust Evaluation of Multilingual Embedding Models: A Case Study of Slavic Languages](https://arxiv.org/abs/2608.24477) | 提出了一个针对数据集稀缺条件下多语言嵌入基准鲁棒性分析的二维评估框架，并应用于MTEB斯拉夫语言子集，从排序鲁棒性、模型一致性和证据强度三个方面揭示了数据集稀缺对模型评估可靠性的限制。 |
| [^117] | [Same violence, different answer: how AI responds to coercive control against women across languages](https://arxiv.org/abs/2608.01436) | 该研究测试了七个主流AI语言模型在九种语言中对女性遭受强制控制的真诚求助的回应，发现仅两个模型在所有语言中都保持保护性回应，其余五个模型的拒绝率在英语中是中文的三倍以上，揭示了AI安全保护的显著跨语言不平等。 |
| [^118] | [LightMem-Ego: Your AI Memory for Everyday Life](https://arxiv.org/abs/2607.11487) | 提出了 LightMem-Ego，一个可部署在智能手机和 AI 眼镜上的轻量级流式多模态记忆系统，通过将第一人称视觉与音频流组织为分层记忆并动态路由检索，实现对日常生活的持续累积、组织与查询。 |
| [^119] | [Holographic Neural PCFG for Unsupervised Parsing](https://arxiv.org/abs/2607.08063) | 提出全息神经PCFG（Hol-PCFG），将PCFG规则打分重新表述为文法符号嵌入之间基于循环相关性的代数关系建模，以低维结构化方式实现非对称的父子交互，从而改进无监督句法分析。 |
| [^120] | [GRAPHEVAL: Quantifying Reasoning Uncertainty to Assess Trustworthiness in LLMs](https://arxiv.org/abs/2607.08017) | 提出GRAPHEVAL框架，基于图推理一致性得分量化推理不确定性，将大语言模型评估从最终答案共识转向对推理过程语义与因果一致性的考察，以评估模型可信度并筛选更忠实的答案。 |
| [^121] | [Comparing Transformers and Hybrid Models at the Token Level](https://arxiv.org/abs/2606.20936) | 本研究在相同目标词元与前缀条件下逐词元比较Transformer与混合模型，发现混合模型的损失优势并非均匀分布，而是集中于开放类实词以及开头类结构（如起始分隔符）等特定语言内容上。 |
| [^122] | [Efficiently Representing Algorithms With Chain-of-Thought Transformers](https://arxiv.org/abs/2606.19697) | 该论文提出并研究了一个核心问题：思维链Transformer能否高效模拟Word RAM算法（而非仅图灵机），从而使推理模型能以接近经典算法的效率执行排序、Dijkstra等计算任务。 |
| [^123] | [PhantomBench: Benchmarking the Non-existential Threat of Language Models](https://arxiv.org/abs/2606.11105) | 提出了首个包含6万多个不存在术语与实体的大规模基准PhantomBench，评估23个模型后发现语言模型幻觉率普遍惊人（某些情况下平均高达86.7%），即便前沿模型也无法在输入预设不存在概念存在时拒绝作答。 |
| [^124] | [SLMJury: Can Small Language Models Judge as Well as Large Ones?](https://arxiv.org/abs/2606.07810) | 小型语言模型（如14B的Phi-4）可以作为大模型评审的低成本替代者，在参考引导验证上与最强的大型评审相当（±0.5分以内）且成本降低9至32倍，但过度思考受领域和提示词调节，数学与通用能力之间的差距依然存在。 |
| [^125] | [Why Tell an Audio Language Model What It Can Already Hear?](https://arxiv.org/abs/2606.07309) | 该论文提出将从eGeMAPS无标注提取的六个可解释声学概念标记作为中间证据加入提示，以提升音频语言模型在语音情感识别上的性能，并借此探究文本与声学两种输入通道的整合机制。 |
| [^126] | [Neuron Populations Exhibit Divergent Selectivity with Scale](https://arxiv.org/abs/2606.03990) | 该研究发现罗塞塔神经元数量随模型规模呈亚线性幂律增长且在总神经元中占比缩小，同时随规模增大变得更具选择性（神经元极化效应），从而将缩放定律从宏观指标延伸至神经元群体的组织结构层面。 |
| [^127] | [LLM Benchmark Compression via Maximum Independent Set Prompt Selection on Proximity Graphs](https://arxiv.org/abs/2606.01400) | 本文提出将基准测试表示为提示邻近图并用最大独立集求解器选择互不相似的提示子集，在移除64–82%提示的同时保持大语言模型排名（Spearman's ρ = 0.97–0.98），大幅降低评估成本。 |
| [^128] | [Beyond Captions: Context-Grounded Reconstruction for Biomedical Multimodal Continued Pretraining](https://arxiv.org/abs/2606.01049) | 该论文提出上下文锚定重建框架，通过利用文章原生图引用将PMC-OA文献转换为指代连贯的图文交错序列，并构建高质量生物医学多模态持续预训练语料库PMC-InterCPT，解决了现有语料库将图像孤立为图注对、丢弃关键上下文的问题。 |
| [^129] | [Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information](https://arxiv.org/abs/2605.31445) | 本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。 |
| [^130] | [MeditronFO: An Auditable Pipeline for Clinical LLMs](https://arxiv.org/abs/2605.16215) | 提出了首个完全开放、可审计的临床大语言模型微调流水线 MeditronFO，利用临床医生共同构建的34万问答对合成数据微调完全开放的基础模型，显著缩小了与开放权重临床专用模型之间的差距。 |
| [^131] | [Tool Calling is Linearly Readable and Steerable in Language Models](https://arxiv.org/abs/2605.07990) | 该论文发现语言模型的工具调用选择可以线性地从其内部隐藏状态中读取——通过平均隐藏状态得到工具向量并比较即可预测工具选择，且利用两个工具向量之差作为引导方向，无需重新训练即可将模型调用引导至指定工具，在8个4B-27B指令微调模型上成功率达56-78%。 |
| [^132] | [Beyond LoRA vs. Full Fine-Tuning: Gradient-Guided Optimizer Routing for LLM Adaptation](https://arxiv.org/abs/2605.07111) | 针对LoRA与全量微调谁更优取决于任务和模型这一难题，本文提出MoLF统一框架，利用梯度引导的优化器路由在两种微调方式间动态选择。 |
| [^133] | [What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models](https://arxiv.org/abs/2605.02038) | 该论文对15个开放权重语言模型在多个基准和五种提示变体下进行了系统性可靠性审计，揭示单提示准确率会掩盖由评估设计选择（如校准误差定义、提示与评估器的配对方式）所导致的重大可靠性与校准差异。 |
| [^134] | [EvoSelect: Data-Efficient LLM Evolution for Targeted Task Adaptation](https://arxiv.org/abs/2604.26170) | 提出了一种迭代的生成-选择范式（EvoSelect），通过高效选择合成数据来避免噪声和冗余，从而提升大语言模型在目标任务上的适配效果。 |
| [^135] | [Translate or Simplify First: An Analysis of Cross-lingual Text Simplification in English and French](https://arxiv.org/abs/2604.23844) | 本研究利用七个最先进的大型语言模型，在五个不同体裁语料库上系统比较了英法跨语言文本简化中的五种提示策略（直接、组合与分解方法），并通过多维度评估框架检验其效果。 |
| [^136] | [When Prompts Override Vision: Prompt-Induced Hallucinations in LVLMs](https://arxiv.org/abs/2604.21911) | 该研究提出HalluScope基准，揭示LVLMs的幻觉主要源于对文本指令先验的过度依赖而非视觉能力不足，并据此提出HalluVL-DPO微调框架，使模型生成更贴合视觉输入的回答。 |
| [^137] | [SleepVLM: A Rule-Grounded Vision-Language Model for Auditable Sleep Staging](https://arxiv.org/abs/2603.26738) | 该论文提出SleepVLM，将睡眠分期建模为对多导睡眠图波形图像的视觉推理任务，通过“波形感知预训练+基于AASM规则的监督微调”两阶段框架，使模型在给出分期结果的同时输出可审计的规则依据，解决了自动睡眠分期系统黑箱预测难以获得临床信任的问题。 |
| [^138] | [Agentic Framework for Political Biography Extraction](https://arxiv.org/abs/2603.18010) | 该论文提出两阶段“综合-编码”智能体框架，利用递归智能体大语言模型自动从异构网络资源中搜索整理精英传记并编码为结构化数据，使LLM编码器在政治传记提取任务上达到甚至超越人类专家水平，突破了政治学大规模数据构建的瓶颈。 |
| [^139] | [Semantic Invariance in Agentic AI](https://arxiv.org/abs/2603.13173) | 本文提出一种基于八种语义保持变换的蜕变测试框架，用于系统评估LLM推理智能体在语义等价输入变化下的推理稳定性，即语义不变性。 |
| [^140] | [SarcasmReasoner: An LLM Post-Training Framework for Multimodal Sarcasm Reasoning](https://arxiv.org/abs/2603.05275) | 该论文提出SarcasmReasoner，一个基于强化学习的三阶段后训练框架，将多模态讽刺检测重新构建为基于证据的推理任务，通过全模态教师模型生成推理轨迹、双轨蒸馏微调学生模型以及基于模态评判器的奖励模型训练，显著提升了多模态大语言模型在英文和中文数据集上的讽刺检测能力。 |
| [^141] | [Stepwise Penalization for Length-Efficient Chain-of-Thought Reasoning](https://arxiv.org/abs/2603.00296) | 提出SWAP方法，通过估计每个推理步骤对得出正确答案的内在贡献，在强化学习中实现步骤级别的自适应长度惩罚，从而生成更精简、成本更低的思维链推理。 |
| [^142] | [Value Entanglement: Conflation Between Different Kinds of Good In (Some) Large Language Models](https://arxiv.org/abs/2602.19101) | 该研究通过探测模型行为和内部激活，发现某些大型语言模型存在“价值纠缠”现象——道德价值会过度影响其语法判断和经济估值（如描述道德恶行的合语法句子被判为不合语法），而定向消融道德属性向量可以缓解这一问题。 |
| [^143] | [Life-Bench: A Benchmark and Knowledge Graph Framework for Multimodal Personalization Beyond Concept Recognition](https://arxiv.org/abs/2602.19001) | 本文提出了Life-Bench——一个包含11,800多个问答对、按概念识别、事件理解和聚合推理三个层次组织的合成多模态个性化基准测试，并配套提出个人知识图谱框架LifeGraph，通过结构化检索与按需访问源视觉证据，在事件理解和聚合推理任务上表现出显著优势。 |
| [^144] | [Human Values in a Single Sentence: Moral Presence, Hierarchies, and Transformer Ensembles on the Schwartz Continuum](https://arxiv.org/abs/2601.14172) | 该研究在ValueEval'24语料上对19个Schwartz人类价值观进行句子级多标签分类，发现道德存在性可从单句有效学习、存在性门控的层级结构并不优于直接预测，而决策阈值校准是一个决定性却常被忽视的关键因素。 |
| [^145] | [Where Knowledge Collides: A Mechanistic Study of Intra-Memory Knowledge Conflict in Language Models](https://arxiv.org/abs/2601.09445) | 该论文提出了一个识别语言模型内部冲突知识编码位置的机制分析框架，发现内部记忆知识冲突通常在模型的最后几层产生并得到解决，且针对性的注意力头干预比逐层干预更为有效。 |
| [^146] | [Cross-Platform Evaluation of Reasoning Capabilities in Foundation Models](https://arxiv.org/abs/2510.26732) | 该论文建立了一个与基础设施无关的跨平台基准测试，在超级计算机、云平台和大学集群三种计算范式上，全面评估了15个基础模型在八个学术领域79个问题上的推理能力。 |
| [^147] | [Distilling Multilingual Vision-Language Models: When Smaller Models Stay Multilingual](https://arxiv.org/abs/2510.26271) | 该论文通过受控实证研究比较五种知识蒸馏方法在压缩CLIP和SigLIP2等多语言视觉-语言模型时的表现，发现某些蒸馏配置能在文本编码器规模减半的情况下保持甚至提升多语言检索鲁棒性，但同时揭示了跨任务稳定性上对设计敏感、仅凭聚合分数无法发现的权衡。 |
| [^148] | [Error-driven Data-efficient Large Multimodal Model Tuning](https://arxiv.org/abs/2412.15652) | 提出一种错误驱动的数据高效调优框架，由教师模型识别学生多模态模型推理中的错误并分析能力差距，从而无需大量任务特定样本即可将通用大规模多模态模型高效适配到新任务。 |
| [^149] | [Training Neural Networks as Recognizers of Formal Languages](https://arxiv.org/abs/2411.07107) | 该论文提出一种通用方法，直接将神经网络训练和评估为字符串的二分类器（即形式语言的识别器），从而弥合了实证实验与形式语言理论论断之间的不匹配。 |

# 详细

[^1]: 面向计算机使用代理的接地策略学习

    Grounded Policy Learning for Computer Use Agents

    [https://arxiv.org/abs/2612.04357](https://arxiv.org/abs/2612.04357)

    该论文提出接地策略学习（GPL）强化学习框架，通过构建反事实状态对并奖励与当前屏幕实际匹配的动作，解决了计算机使用代理仅凭指令和先前动作“盲猜”而不真正读取屏幕的问题。

    

    多模态大语言模型催生了计算机使用代理（CUA），这类代理能够感知屏幕截图，并在长时程中操作真实的桌面应用程序。然而，这些代理经常采取对当前任务而言看似合理、却并未立足于当前屏幕的动作。我们将这一行为归因于在人类演示数据上的模仿学习——在这类数据中，几乎每个动作都达成了预期效果。因此，代理可以仅凭指令及其先前动作来预测下一步，而无需真正读取当前屏幕。为解决这一问题，我们提出了接地策略学习，这是一个简单而有效的强化学习框架，它奖励的是与当前屏幕相匹配的动作，而非仅仅对给定任务看似合理的动作。具体而言，为防止代理在不读取屏幕的情况下获得奖励，GPL 首先构建反事实状态对，然后训练……（摘要在此处截断）

    arXiv:2612.04357v1 Announce Type: new  Abstract: Multi-modal large language models have given rise to computer use agents (CUAs) that perceive screenshots and operate real desktop applications over long horizons. However, these agents frequently take actions that are plausible for the task at hand but not grounded in the given screen. We attribute this behavior to imitation learning on human demonstrations, in which nearly every action has its intended effect. The agent can therefore predict the next action from the instruction and its previous actions without reading the current screen. To address this, we introduce Grounded Policy Learning (GPL), a simple, yet effective reinforcement learning framework that rewards a CUA for actions that match the current screen rather than for actions that are merely plausible for the given task. Specifically, to prevent the agent from earning this reward without reading the screen, GPL first constructs counterfactual state pairs and then trains the
    
[^2]: 评审所见决定其所测：用大语言模型评审员在可验证金融问答上检验训练标签

    What the Judge Sees Decides What It Measures: Checking Training Labels with LLM Judges on Verifiable Financial QA

    [https://arxiv.org/abs/2612.04322](https://arxiv.org/abs/2612.04322)

    该研究发现LLM评审员“看到什么”决定了其评分“测量什么”——当参考答案可见时，本应测量问题确定性的评分也会高效区分对错答案（达支持度评分区分度的94%–99%），改写指令几乎无效，而隐藏答案才能消除混淆，这为用LLM评审员校验训练标签敲响了警钟。

    

    LLM评审员与模型一致性正日益被用作标准答案的低成本替代品，但人们往往不清楚这些信号实际测量的是什么。我们借助19,269个金融问答条目（其参考答案可通过执行其中的计算加以验证）以及构造出的错误答案来研究这一问题。五个LLM评审员分别对“答案支持度”和“问题确定性”进行评分。我们发现，评审员所看到的内容会改变其所测量的构念：当所给答案可见时，一个本意在于测量“上下文是否决定唯一答案”的问题，也会同时区分正确答案与错误答案；对于所测试的较大规模评审模型，其归一化的错误答案区分度达到支持度问题的94%–99%。改写指令措辞几乎无法减小这一效应，而隐藏答案则在构造上消除了成对区分能力，同时保留了确定性评分中的大量变异。我们随后考察了一致性……（原文摘要在此处截断）

    arXiv:2612.04322v1 Announce Type: cross  Abstract: LLM judges and model agreement are increasingly used as inexpensive substitutes for answer keys, yet it is often unclear what these signals actually measure. We study this question using 19,269 financial QA items whose reference answers can be verified by executing their calculations, together with constructed wrong answers. Five LLM judges score answer support and question determinacy. We find that what a judge sees can change the construct it measures. When the stated answer is visible, a question intended to measure whether the context determines a unique answer also discriminates correct from wrong answers; for the larger tested judges, its normalized wrong-answer discrimination reaches 94-99% of the support question's. Rewording the instruction reduces this effect little, whereas hiding the answer eliminates pairwise discrimination by construction while preserving substantial variation in determinacy scores. We then examine unanim
    
[^3]: Unwrite：无需重放即可从线性注意力记忆中删除记录

    Unwrite: Deleting Records from Linear Attention Memory without Replay

    [https://arxiv.org/abs/2612.04321](https://arxiv.org/abs/2612.04321)

    提出Unwrite方法，通过在模型读取文本时同步维护一个跳过目标记录的状态副本并以低秩存储两状态的差异，实现无需重放即可从线性注意力记忆中删除记录及其对后续token的全部影响。

    

    arXiv:2612.04321v1 公告类型：cross 摘要：在推理阶段删除已读取的记录，对于语言模型助手而言十分重要，尤其当用户输入了错误或敏感信息时。Softmax注意力机制可以直接丢弃该记录的键和值，但线性注意力会将每个token混合到固定大小的循环状态中，不存在针对单个token的条目。我们指出现有补救方法的两个局限性：（i）重放会重新处理记录之后读取的所有内容；（ii）更廉价的补救方法会减去在读取记录时保存的差值，从而遗漏了该记录对后续token的影响。我们提出了Unwrite，它在模型读取文本的同时维护一个不含该记录的状态。具体而言，Unwrite在模型状态的一个副本上运行模型，该副本跳过该记录，并以低秩形式存储两个状态之间的差异。这个副本在与模型相同的前向传递中读取每个后续token，从而捕获了该记录对这些token的影响。虽然需要……（摘要在此处被截断）

    arXiv:2612.04321v1 Announce Type: cross  Abstract: Deleting a record read at inference time is important for language model assistants when a user has entered wrong or sensitive information. Softmax attention can drop the keys and values of the record, but linear attention mixes every token into fixed-size recurrent states without per-token entries. We identify two limitations of the existing remedies: (i) replay reprocesses everything read after the record, and (ii) cheaper remedies subtract a difference saved when the record is read and miss the record's effect on later tokens. We propose Unwrite, which addresses both limitations by maintaining the record-free state alongside the model as it reads the text. Specifically, Unwrite runs the model on a copy of its state that skips the record and stores the difference between the two states at low rank. This copy reads every later token in the same forward pass as the model and thus captures the record's effect on these tokens. While need
    
[^4]: 生成式课程学习

    Generative Curriculum Learning

    [https://arxiv.org/abs/2612.04319](https://arxiv.org/abs/2612.04319)

    该论文指出现有课程学习方法在LLM预训练中效果不一致的根源在于它们在任意给定的语料库上直接强加训练顺序，并提出利用合成数据来生成渐进式训练材料的“生成式课程学习”新范式。

    

    课程学习——即按照确定的顺序而非随机顺序对数据进行训练——尽管具有直观的吸引力、在强化学习中的成功，以及在人类和动物学习环境中的普遍性，但在LLM预训练中的效果却一直令人沮丧地不稳定。我们首先实现了代表性的课程学习方法来证实这种不一致性。例如，我们发现某种方法在一个语料库上能带来6个百分点的提升，却在另一个语料库上造成同样幅度的下降，并且只有均匀采样对语料库的选择具有鲁棒性。这使我们发现了现有课程学习方法的一个缺点：它们将语料库视为给定条件，并在其上强加一种顺序。我们认为这是本末倒置的做法。一个并非为渐进式学习而设计的任意语料库，可能并不包含模型在每个阶段所需的材料，也不包含构建课程所需的信号。我们通过转向合成数据来规避这一问题，这使得……

    arXiv:2612.04319v1 Announce Type: cross  Abstract: Curriculum learning, training on data in a defined order rather than at random, has been frustratingly inconsistent for LLM pretraining despite its intuitive appeal, success in reinforcement learning, and ubiquity in human and animal learning environments. We start by implementing representative curriculum methods to confirm the inconsistency. We find, for example, that a method that helps by 6 percentage points (pp) on one corpus hurts by the same amount on another, and only uniform sampling is robust to the choice of corpus. This leads us to identify a shortcoming of existing curriculum methods: they take the corpus as given and impose an order over it. We argue that this puts the cart before the horse. An arbitrary corpus that was never designed to be progressive may not contain the material a model needs at each stage or the signals required to create a curriculum. We sidestep this problem by turning to synthetic data, which allows
    
[^5]: 多表面攻击：智能体的安全性取决于其最薄弱的攻击面

    Multi Surface Attack: An Agent Is Only as Safe as Its Weakest Surface

    [https://arxiv.org/abs/2612.04309](https://arxiv.org/abs/2612.04309)

    该论文系统研究了通过大语言模型智能体的九种不同攻击面传递相同攻击的效果，发现攻击面越薄弱攻击越容易成功，且同时通过多个攻击面攻击会带来更大风险，表明智能体的安全性取决于其最薄弱的攻击面。

    

    大语言模型（LLM）智能体暴露出众多攻击面，例如用户消息、系统提示、工具输出、环境状态等。然而，现有研究通常仅通过单一特定攻击面或有限的攻击面组合来注入恶意提示，这些研究一般将每条恶意提示绑定到某个固定的攻击面。在本文中，我们通过将相同的攻击通过智能体的不同攻击面进行传递，系统地研究了攻击面如何影响攻击成功率。我们进一步研究了在为大语言模型提供合成的智能体上下文载荷的情况下，聊天型大语言模型是否容易受到这种智能体式的多表面攻击。最后，我们研究了当智能体或大语言模型同时通过多个攻击面受到攻击时会发生什么。我们在五个大语言模型和四个现有基准上评估了九种常见的智能体攻击面。我们的大量实验表明，将相同的恶意提示通过更脆弱的攻击面进行传递时……（摘要原文在此处截断）

    arXiv:2612.04309v1 Announce Type: cross  Abstract: Large language model (LLM) agents expose numerous attack surfaces, e.g., user messages, system prompts, tool outputs, environment states etc. Yet existing studies typically inject malicious prompts through only one specific surface or a limited combination of surfaces. These studies generally bind each malicious prompt to a fixed attack surface. In this paper, we systematically study how the attack surface affects success by delivering the same attack through different surfaces of an agent. We further study whether a chat LLM is vulnerable to such agentic-style multi-surface attacks when provided with a synthetic agentic context payload. Finally, we study what happens when an agent or LLM is attacked through multiple surfaces simultaneously. We evaluate nine common agent attack surfaces across five large language models and four existing benchmarks. Our extensive experiments show that routing the same malicious prompts through a more v
    
[^6]: Cadence：调控大语言模型服务中的推测外部性

    Cadence: Regulating the Speculation Externality in LLM Serving

    [https://arxiv.org/abs/2612.04294](https://arxiv.org/abs/2612.04294)

    Cadence是一个针对大语言模型服务中投机解码的逐步控制器，通过限制每个请求相对于自回归解码的延迟上限来调控“推测外部性”，在提升整体吞吐量的同时避免接受率低的请求出现性能退化。

    

    投机解码（SD）可以加速大语言模型推理：由小模型起草若干token，再由目标模型一次性验证。然而，为追求平均吞吐量而进行推测隐藏着一项代价：批处理中的每个请求都必须等待同一个解码步骤，因此某个请求的草稿token会延长所有请求的步骤耗时，而只有草稿token被接受的请求才能获得补偿。我们将这种共享代价称为“推测外部性”：即该步骤超出自回归（AR）步骤的延迟，自回归步骤为每个请求生成一个token。草稿接受率在不同请求之间以及随时间而变化，接受草稿token过少的请求会出现性能退化，运行速度甚至比自回归解码更慢。在一个包含112个请求的步骤中，SGLang的默认SD（SGL-SD）相比自回归解码将吞吐量提高了13%，但导致26%的请求性能退化。我们提出了Cadence，一个逐步控制器，它限制每个请求的延迟，即该请求相比自回归步骤所损失的时间。每一步至少生成一个token……

    arXiv:2612.04294v1 Announce Type: cross  Abstract: Speculative decoding (SD) speeds up LLM inference: a small model drafts several tokens, which the target model verifies in one pass. Speculating for mean throughput hides a cost: every request in a batch waits through the same decode step, so one request's draft tokens can lengthen the step for all, while only requests whose draft tokens are accepted are repaid. We call this shared cost the speculation externality: the step's latency beyond one autoregressive (AR) step, which generates one token per request. Acceptance varies across requests and over time, and requests with too few accepted draft tokens regress, running slower than under AR decoding. In one step with 112 requests, SGLang's default SD (SGL-SD) raises throughput 13% over AR decoding while 26% of requests regress. We introduce Cadence, a per-step controller that caps each request's delay, the time it loses compared with AR steps. Every step generates at least one token pe
    
[^7]: 具有单催化剂的催化P系统是计算完备的

    Catalytic P systems with one catalyst are computationally complete

    [https://arxiv.org/abs/2612.04280](https://arxiv.org/abs/2612.04280)

    本文证明了仅使用单催化剂的单膜催化P系统即可生成所有递归可枚举的自然数向量集合，从而解决了长期悬而未决的问题，并推翻了“单催化剂不足”的猜想。

    

    我们证明了具有单膜和单一催化剂的催化P系统，在最大并行模式下工作并从停机计算中获取结果，能够生成自然数向量的所有递归可枚举集合。这解决了自证明两个催化剂足以实现计算完备性以来一直悬而未决的问题，并反驳了“一个催化剂不够”的猜想。该证明不模拟零测试。它将一种在空计数器上会阻塞的递减操作（秉承已知的部分盲寄存器机模拟的思想）与两个新要素相结合。具有非协作规则 $U \to UV$ 的对象每一步都会释放一个对象，因此这类对象的种群每一步都会将其自身的大小累加到某个计数器中。两个同时创建并以受控延迟销毁的种群可以产生两个计数值的精确乘积。由此，计算完备性便可根据 Matiyasevich、Robinson、Davis 和 Putnam 定理（即DPRM定理）得出。

    arXiv:2612.04280v1 Announce Type: new  Abstract: We show that catalytic P systems with one membrane and a single catalyst, working in the maximally parallel mode and taking results from halting computations, generate every recursively enumerable set of vectors of natural numbers. This settles a question that has been open since two catalysts were shown to suffice, and it refutes the conjecture that one catalyst is not enough. The proof simulates no zero test. It combines a decrement that blocks on an empty counter, in the spirit of the known simulation of partially blind register machines, with two new ingredients. An object with a non-cooperative rule $U \to UV$ emits one object in every step, so a population of such objects adds its own size to a counter in every step. Two populations that are created together and destroyed with a controlled delay yield an exact product of two counter values. Completeness then follows from the theorem of Matiyasevich, Robinson, Davis and Putnam. As a
    
[^8]: 多智能体交接中哪些设计能在预注册测试中站得住脚？

    What Survives Preregistered Testing in Multi-Agent Handoffs?

    [https://arxiv.org/abs/2612.04274](https://arxiv.org/abs/2612.04274)

    该论文通过七个预注册层、超过8,000个工作流的大规模严格测试发现，多智能体交接设计（子智能体可见性、交接形式、合并时重读请求）对保留跨子任务约束的效果在不同任务集间普遍不稳定，几乎所有界面层面的效应都未能持续成立。

    

    用户告诉AI助手：可以接受一周的交付延迟，或者可以接受包装变更，但两者不能同时接受。编排器将请求拆分给并行的子智能体。每个部分都通过了各自的检查，但合并后的计划可能违反规则——被接受了，却是错误的。我们通过七个预注册层、超过8,000个工作流和九个模型测试了哪些交接设计能够保留这类需求，采用精确评分，不使用LLM评判。我们改变了子智能体看到的是完整请求还是简报、返回的是摘要还是结构化记录、以及合并器是否重新阅读原始请求。没有任何界面效应在所有任务集上持续成立。合并时重新阅读请求在原始任务上帮助了Qwen3-8B（+5.6分，Holm p = 0.028），但在新任务上没有帮助（+2.4，p = 0.44）。可见性和交接形式效应在三个任务集之间存在很大异质性（I² = 86%和87%）。两个早期效应源于测量工具本身：空摘要和编排器直接回答而非……（摘要在此处截断）

    arXiv:2612.04274v1 Announce Type: new  Abstract: A user tells an AI assistant that a one-week delivery delay is fine, or a packaging change is fine, but not both. An orchestrator splits the request across parallel subagents. Each part passes its own check, yet the merged plan can break the rule: accepted, but wrong. We tested which handoff designs keep such requirements in seven preregistered layers with over 8,000 workflows and nine models, scored exactly with no LLM judge. We varied whether subagents see the full request or a brief, whether they return summaries or structured records, and whether the merger rereads the request. No interface effect held up across task sets. Rereading at merge helped Qwen3-8B on the original tasks (+5.6 points, Holm p = 0.028) but not on fresh tasks (+2.4, p = 0.44). Visibility and handoff-form effects varied across three task sets (I^2 = 86% and 87%). Two early effects came from the instrument: empty summaries and an orchestrator that answered instead
    
[^9]: 这不是一场竞争：使用复制动态在历时多义词数据集中建模词义之间的相互作用

    This Is Not a Competition: Modeling Interactions Between Word Senses in a Diachronic Polysemy Dataset Using Replicator Dynamics

    [https://arxiv.org/abs/2612.04264](https://arxiv.org/abs/2612.04264)

    本研究利用演化博弈论中的复制动态模型，从历时多义词数据集中估计词义之间竞争、捕食与合作等相互作用系数，发现双义词的义项之间合作是最常见的相互作用类型。

    

    一个词的各个义项的相对频率会随时间推移而变化，这是义项之间相互作用的结果。尽管词汇语义变化已经从理论角度以及近来的计算角度得到了广泛研究，但单个词义之间的相互作用的性质及其演变方式尚未得到系统性的研究。在本研究中，我们在演化博弈论的框架内，使用复制动态对这种演化互动进行建模。复制动态是一组常微分方程，用于模拟竞争、捕食和合作等情景，并受相互作用系数矩阵的支配。为了从经验数据中估计这些系数，我们采用基于非线性最小二乘优化的方法，将演化模型拟合到观测到的词义频率轨迹上。我们的实验表明，对于具有两个义项的词，合作是最常见的相互作用类型……

    arXiv:2612.04264v1 Announce Type: new  Abstract: The relative frequencies of a word's senses change over time as a reflex of interactions between them. Although lexical semantic change has been extensively studied from both theoretical and, more recently, computational perspectives, the nature of interactions between individual word senses and how they evolve has not yet been systematically investigated. Here, we model this evolutionary interplay within the framework of Evolutionary Game Theory using replicator dynamics, a system of ordinary differential equations modeling scenarios such as competition, predation, and cooperation, governed by a matrix of interaction coefficients. To estimate these coefficients from empirical data, we employ methodology based on nonlinear least-squares optimization for fitting the evolutionary model to observed trajectories of word-sense frequencies. Our experiments show that cooperation is the most common interaction type for words with two senses, whe
    
[^10]: StratEdit：无需强化学习，仅通过编辑0.3%的权重治愈过度思考

    StratEdit: Curing Overthinking via 0.3% Weight Edits Without RL

    [https://arxiv.org/abs/2612.04220](https://arxiv.org/abs/2612.04220)

    StratEdit是一种无需强化学习、零推理开销的静态权重编辑方法，仅通过单次校准更新编辑不到0.3%的权重，即可将推理模型的思考长度削减57%，有效治愈过度思考问题。

    

    长思维链推理模型存在严重的过度思考问题，这不仅增加了延迟，还会引发反复的自我怀疑，进而导致循环截断和自我推翻。现有的解码截断和提前退出探测方法无法重塑底层的推理节奏，而在线长度惩罚强化学习（RL）则需要昂贵的验证器且训练不稳定。我们提出了StratEdit，这是一种无需强化学习、无需答案的静态权重编辑方法，且推理开销为零。通过从简单问题分层采样中提取与长度耦合的Fisher方向，并对不到0.3%的权重应用单次校准更新，StratEdit重塑了模型停止思考的时机。在稠密模型（Qwen3-8B）和稀疏MoE模型（Qwen3.5-35B-A3B）的盲测基准上，该方法将思考长度削减了57%，将简单问题在给出答案后的回溯次数从14-20次降至约4次，并自发地将简单问题与困难问题的推理区分开来（扩大了最难与最简单问题的长度差异）……

    arXiv:2612.04220v1 Announce Type: cross  Abstract: Long chain-of-thought reasoning models suffer from severe overthinking, which inflates latency and causes repeated self-doubt that triggers looping truncations and self-overturns. Existing decoding truncation and early-exit probes fail to reshape the underlying reasoning rhythm, while online length-penalized reinforcement learning (RL) requires costly verifiers and unstable training. We introduce StratEdit, an RL-free, answer-free static weight editing method with zero inference overhead. By extracting length-coupled Fisher directions from easy-stratified rollouts and applying a single calibrated update to under 0.3% of weights, StratEdit reshapes when the model stops thinking. Across dense (Qwen3-8B) and sparse MoE (Qwen3.5-35B-A3B) blind benchmarks, it cuts thinking length by 57%, slashes easy-problem post-answer backtracks from 14-20 to ~4, and spontaneously separates easy from hard reasoning (widening the hardest-to-easiest length 
    
[^11]: AutoRankCS：通过LLM评判器对聚类系统进行自动排序

    AutoRankCS: Automatic Ranking of Clustering Systems through LLM Judges

    [https://arxiv.org/abs/2612.04124](https://arxiv.org/abs/2612.04124)

    AutoRankCS提出了一种无需金标准标签的文本聚类系统自动排序框架，通过LLM对抽样条目进行簇内连贯性（精确率）和错误拆分（召回率）的条目级二元判断，仅需判断约5-10%的条目就能以较高相关性（Kendall tau=0.76/0.57）重现金标准B3指标的排序结果。

    

    评估文本聚类通常需要金标准标签，而大规模获取这类标签的成本十分高昂。我们提出了AutoRankCS，这是一个无需参考标签的框架，它将聚类质量分解为两个基于提示词的判断任务：精确率（某个簇中的条目是否相互连贯？）和召回率（语义等价的条目是否被错误地拆分开？）。二者结合能够揭示一个聚类系统是过度合并了不相关的条目，还是过度拆分了连贯的条目，并通过条目级别的判断来说明每一处错误。对于在同一语料库上相互竞争的多个聚类系统，AutoRankCS会抽取一小部分条目样本，获取LLM在这两个维度上的二元判断，并根据被判为无错误的条目比例对系统进行排序。这种无需参考标签的排序在六个数据集族上重现了金标准B3指标的排序结果，精确率的Kendall tau=0.76，召回率的tau=0.57（其中tau=0表示无关联，tau=1表示完全一致）。重要的是，仅需对大约5-10%的条目进行判断即可（摘要原文在此处截断）。

    arXiv:2612.04124v1 Announce Type: new  Abstract: Evaluating text clustering typically requires gold labels, which are expensive to obtain at scale. We present AutoRankCS, a reference-free framework that decomposes clustering quality as two prompt-based judgement tasks: precision (are a cluster's items mutually coherent?) and recall (were equivalent items wrongly split apart?). Together, these reveal whether a system over-merges unrelated items or over-splits coherent ones, with item-level judgements that illustrate each failure. Given competing clustering systems over the same corpus, AutoRankCS samples a small subset of items, obtains binary LLM judgements on each axis, and ranks systems by the fraction of items judged error-free. This reference-free ranking reproduces the gold B3 metric ordering at Kendall tau=0.76 for precision and tau=0.57 for recall across six dataset families (where tau=0 indicates no association and tau=1 perfect agreement). Importantly, judging roughly 5-10% of
    
[^12]: 原子命题的可变尺寸发现与表示

    Variable-size Discovery and Representation of Atomic Propositions

    [https://arxiv.org/abs/2612.04123](https://arxiv.org/abs/2612.04123)

    提出原子命题嵌入，借助受目标检测启发的槽机制动态发现句子中的原子命题并将其编码为可变大小的向量集合，无需任务特定微调即可匹配或超越比其大 15 倍的句子编码器，并推出了命题级检索基准 PropSearch。

    

    句子嵌入将语义表示为单一固定大小的向量，而不考虑输入句子的复杂程度。这种设计将所有命题结构压缩到一个点中，在此过程中丢失了句子的部分内部结构。为了解决这个问题，我们引入了原子命题嵌入，以动态发现并将句子中的原子命题编码为可变大小的向量集合。我们在编码器骨干网络上使用一种受计算机视觉中目标检测启发的槽机制。APE 在 WikiSplit 的命题分解版本上进行训练，在 PAWS-Wiki 和 SNLI 数据集上，无需任务特定微调，并在推理时使用命题级评分规则的情况下，其性能可匹配或超越尺寸为其 15 倍的句子编码器。我们进一步引入了 PropSearch，这是一个针对命题级嵌入的检索基准，模型需要根据原子命题检索出源句子。APE 在 Pr...

    arXiv:2612.04123v1 Announce Type: new  Abstract: Sentence embeddings represent meaning as a single fixed-size vector, regardless of the complexity of the input sentence. This design compresses all propositional structure into a single point, losing part of the internal structure of the sentence in the process. To address this, we introduce Atomic Proposition Embeddings (APE) to dynamically discover and encode atomic propositions in sentences as variable-size bags of vectors. We use a slot mechanism, inspired by object detection in computer vision, over an encoder backbone. APE is trained on a proposition-decomposed version of WikiSplit, and matches or outperforms sentence encoders up to 15x its size on PAWS-Wiki and SNLI with no task-specific fine-tuning, using proposition-level scoring rules at inference time. We further introduce PropSearch, a retrieval benchmark for proposition-level embeddings in which models must retrieve source sentences given atomic propositions. APE leads on Pr
    
[^13]: 面向工业场景人岗匹配的小语言模型多任务后训练：从SFT冷启动到强化学习

    Multi-Task Post-Training of Small Language Models for Industrial Job-Person Matching: From SFT Cold-Start to Reinforcement Learning

    [https://arxiv.org/abs/2612.04106](https://arxiv.org/abs/2612.04106)

    该论文提出基于Qwen3-4B的能力阶梯式多任务两阶段后训练方法（SFT冷启动加基于GSPO的强化学习），以单一小模型的无CoT推理满足工业级人岗匹配在延迟与成本上的双重约束。

    

    人岗匹配是招聘平台的核心组成部分。大语言模型（LLM）在语义判断方面表现更好，但在该场景中部署却很困难：在线流程对延迟和并发有严格限制，API调用和自托管推理成本随请求量增长，而长思维链（CoT）会同时加剧这两方面的问题。我们研究了两个场景及一条低成本路径：简历筛选必须在一分钟内给出判定，需用自托管模型替代按次计费的外部API；广告邀请排序必须在约十分钟内处理完所有JD-简历对，任何减速都会错失时间窗口。这些约束只剩下一个可行区域：使用单一的小模型且进行无CoT推理。我们基于Qwen3-4B，将JD维度抽取、维度级匹配和整体匹配组织成一个能力阶梯，采用独立样本和一条蒸馏流水线进行两阶段训练：先进行SFT冷启动，再进行基于GSPO的强化学习（RL）。在分层（数据上的实验结果……原文摘要在此处截断）

    arXiv:2612.04106v1 Announce Type: new  Abstract: Job-person matching is a core component of recruitment platforms. Large language models (LLMs) judge semantics better, yet deploying them here is difficult: online pipelines bound latency and concurrency, API and self-hosted inference costs scale with volume, and long chain-of-thought (CoT) tightens both. We study two scenarios and a low-cost path: resume screening must return a verdict in one minute, replacing a per-call external API with a self-hosted model; ad-invitation ranking must consume all JD-resume pairs in about ten minutes, so any slowdown misses the window. They leave one feasible region: a single small model with no-CoT inference.   We build on Qwen3-4B and organize JD dimension extraction, dimension-level matching, and overall matching into a capability ladder, with independent samples and one distillation pipeline for two-stage training: an SFT cold start followed by GSPO-based reinforcement learning (RL). On stratified e
    
[^14]: 医学推理中的悲观过程监督

    Pessimistic Process Supervision for Medical Reasoning

    [https://arxiv.org/abs/2612.04036](https://arxiv.org/abs/2612.04036)

    提出一种悲观过程奖励模型，通过区分继承性错误并预测其来源，实现从错误源头进行针对性修正，从而提升医学推理的答案准确率。

    

    医学推理中的早期错误可能会因果性地传播到后续的推理步骤，因此应尽早被检测和处理。我们提出了一种悲观过程奖励模型（PRM），它能够区分正确步骤、错误步骤和继承性错误，并预测每个继承性错误的来源。通过追踪这些依赖关系，该PRM可以利用后续步骤来定位最初未被检测到的早期错误，并引导从其源头进行修正。我们证明了从预测的错误源头进行修正，相比严格地从第一个检测到的错误重新开始，能更好地提升答案性能。我们的方法通过模拟更智能的过程监督，相比二元PRM和朴素的悲观PRM提高了答案准确率。

    arXiv:2612.04036v1 Announce Type: new  Abstract: Early errors in medical reasoning may causally propagate to later reasoning steps and should therefore be detected and handled has soon as possible. We propose a pessimistic process reward model (PRM) that distinguishes correct, erroneous steps, and inherited errors, and predicts the source of each inherited error. By tracking these dependencies, the PRM can use later steps to locate earlier errors that were initially undetected and guide revision from their source. We show that revising from predicted error sources improves answer performance over strictly restarting from the first detected error. Our approach improves answer accuracy over binary PRM and naive pessimistic PRM by mimicking a smarter process supervision.
    
[^15]: 大语言模型推理的序贯停止规则

    Sequential Stopping Rules for LLM Reasoning

    [https://arxiv.org/abs/2612.04034](https://arxiv.org/abs/2612.04034)

    该论文将LLM推理中“何时停止计算”的问题形式化为经典序贯分析中的检验问题，提出了基于Beta混合e-过程和Robbins拼接投注e-过程的停止规则框架，能在任意数据依赖的停止时间下精确控制第一类错误，其中后者达到速率最优的迭代对数定律边界O(√(n log log n))。

    

    大语言模型（LLM）的长上下文推理本质上是序贯证据累积过程：每增加一个样本、词元或推理步骤都会贡献信息，而当计算成本高昂时，决定何时停止便成为一个统计问题。现有的启发式方法（固定预算、置信度阈值、基于熵的提前退出）缺乏形式化保证。我们开发了一个基于经典序贯分析的框架，用于检验累积证据是否具有正向漂移，并通过Ville不等式确保在任意数据依赖的停止时间下第一类错误得到控制。我们研究了两个检验上鞅：一个是具有O(√(n log n))边界的Beta混合e-过程，另一个是达到迭代对数定律速率O(√(n log log n))的Robbins拼接投注e-过程。两者均提供精确的有限样本控制；后者在速率上是最优的（非常数意义上最优），其下界来自Wald（1945）、Farrell（1964）和Lai（1976）的经典工作。我们进一步将该框架实例化……

    arXiv:2612.04034v1 Announce Type: cross  Abstract: Long-context reasoning in large language models (LLMs) is sequential evidence accumulation: each added sample, token, or step contributes information, and when computation is costly, deciding when to stop is a statistical problem. Existing heuristics (fixed budgets, confidence thresholds, entropy-based early exit) lack formal guarantees. We develop a framework grounded in classical sequential analysis, testing whether accumulated evidence has positive drift, with Type I error controlled at any data-dependent stopping time via Ville's inequality. We study two test supermartingales: a Beta-mixture e-process, with an $O(\sqrt{n \log n})$ boundary, and a Robbins-stitched betting e-process, attaining the law-of-the-iterated-logarithm rate $O(\sqrt{n \log \log n})$. Both give exact finite-sample control; the latter is rate-optimal (not constant-optimal), the lower bound imported from Wald (1945), Farrell (1964), and Lai (1976). We instantiat
    
[^16]: Optio-Audio-Jev：一个开放的、真正统一的音频决策接口

    Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions

    [https://arxiv.org/abs/2612.04027](https://arxiv.org/abs/2612.04027)

    提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。

    

    音频模型越来越多地被要求做出决策而非生成文本：这些标签中哪一个适合该音频片段、这是否为同一说话人、这段录音质量如何。诸如 Jev 这样的 System One 模型可以在单次前向传播中以校准概率回答此类问题，答案从类型化的输出头中读取，而 Qwen-Audio-Jev 将这一接口引入了音频领域。这些输出头的大小是固定的：每个选项槽位对应一行权重，且存在硬性上限（Qwen-Audio-Jev 最多 64 个选项，Jev 最多 255 个），并且每种决策类型都有一个独立的输出头。只有当某些训练问题恰好具有相应数量的选项时，该槽位才会被训练，因此一旦问题提供的选项数量超过训练时的数量，准确率就会下降至随机水平，且任何问题的选项数都不能超过该上限。我们提出了 Optio，一种统一的读取方式，其中任何部分都不依赖于选项数量。提示中的每个选项后面都跟有一个 [OPT] 标记，模型通过将该标记的状态与决策状态进行匹配来对其进行评分。

    arXiv:2612.04027v1 Announce Type: cross  Abstract: Audio models are increasingly asked for decisions rather than text: which of these labels fits the clip, is this the same speaker, how good is this recording. System One models such as Jev answer such questions in a single forward pass with calibrated probabilities, read from typed output heads, and Qwen-Audio-Jev brought this interface to audio. These heads are fixed in size: one weight row per option slot up to a hard maximum (64 choices in Qwen-Audio-Jev, 255 in Jev), and a separate head for each decision type. A slot is trained only if some training question has that many options, so accuracy falls towards chance as soon as a question offers more options than training did, and no question can go past the cap. We propose Optio, a unified readout in which nothing depends on the number of options. Each option in the prompt is followed by an [OPT] token, and the model scores it by matching that token's state against the decision state;
    
[^17]: OOM@GermEval 2026共享任务：用于德语冒犯性语言检测的经典机器学习、ModernGBERT与少样本大语言模型

    OOM@GermEval Shared Task 2026: Classical ML, ModernGBERT, and Few-Shot LLMs for German Offensive Language Detection

    [https://arxiv.org/abs/2612.04010](https://arxiv.org/abs/2612.04010)

    该论文系统比较了经典机器学习、微调ModernGBERT与少样本LLM三种方法在德语有害内容检测四个子任务上的表现，发现微调后的ModernGBERT效果最佳，且多数投票集成方法可进一步提升鲁棒性。

    

    在社交媒体中检测有害内容对于维护安全的网络空间至关重要，但由于辱骂性语言的微妙特性，这一任务仍然充满挑战。本文介绍了我们参加GermEval 2026社交媒体有害内容检测共享任务的提交方案，涵盖了全部四个子任务。我们探索并比较了三种方法：经典机器学习分类器、基于现代transformer的模型ModernGBERT-134M，以及使用Qwen2.5-14B进行少样本提示的大语言模型方法。此外，我们还评估了一种采用三种方法多数投票的集成方案。结果表明，微调后的ModernGBERT始终优于其他单独的方法，在C2A（0.8436）、DBO（0.5975）和DEF（0.7467）上取得了最高的宏F1分数。虽然少样本大语言模型（LLM）方法表现相对落后，但多数投票集成方法成功提升了系统的鲁棒性。

    arXiv:2612.04010v1 Announce Type: new  Abstract: Detecting harmful content in social media is crucial for maintaining safe online spaces but remains challenging due to the nuanced nature of abusive language. This paper describes our submission to the GermEval 2026 Shared Task on Harmful Content Detection in Social Media, addressing all four subtasks. We explore and compare three approaches: classical machine learning classifiers, the modern transformer-based model ModernGBERT-134M, and a large language model approach using Qwen2.5-14B in a few-shot prompting setup. Additionally, we evaluate an ensemble utilizing a majority vote of all three methods. Our results show that the fine-tuned ModernGBERT appears to consistently perform better than the other standalone approaches, achieving the highest macro f1 scores in C2A ($0.8436$), DBO ($0.5975$) and DEF ($0.7467$). While the few-shot large language model (LLM) approach lags behind, the majority vote ensemble successfully improves robustn
    
[^18]: 借助AI辅助的多语言内容生产

    Multilingual Content Production with AI Assistance

    [https://arxiv.org/abs/2612.03978](https://arxiv.org/abs/2612.03978)

    该研究利用多语言嵌入和大语言模型对比AI辅助与独立撰写的十种语言维基百科文章，发现AI辅助使目标语言信息量增加约27%，但超出英文原版的新增知识仅为一半左右，导致双语知识存量减少约9%，因此应以读者可获取内容和知识存量新增贡献来评估AI辅助写作。

    

    我们研究了AI辅助翻译对多语言平台上读者可获取内容与知识存量的贡献。利用多语言嵌入和大语言模型，我们比较了十种语言中AI辅助撰写与独立撰写的维基百科文章，每篇文章均与其英文参考版本配对。在控制文章特征后，AI辅助撰写的文章在目标语言中包含约27%更多的信息，因为它们从英文版本中继承了更多内容。但它们在英文参考版本之外新增的信息大约只有独立撰写文章的一半，且配对文章的总知识存量约少9%。仅阅读目标语言的读者能获得更多信息，而同时利用两种语言的读者或AI系统在配对文章中能获取的信息则更少。这些发现支持以读者可获取的内容以及辅助文章对知识存量的新增贡献来评估AI辅助的效果。

    arXiv:2612.03978v1 Announce Type: cross  Abstract: We examine what AI-assisted translation contributes to reader access and the knowledge stock on multilingual platforms. Using multilingual embeddings and large language models, we compare assisted and independently written Wikipedia articles in ten languages, each paired with its English reference. After accounting for article characteristics, assisted articles contain about 27% more information in the target language because they carry over more from English. They add about half as much information beyond the English reference, and the pairwise knowledge stock is about 9% smaller. A reader of the target language alone finds more, while a reader or an AI system drawing on both languages finds less across the pair. These findings support evaluating assistance by what readers can access and what assisted articles add to the knowledge stock.
    
[^19]: 思维链在小输出词表下失效，而直接答案得以存活

    Chain-of-Thought Breaks at Small Output Vocabularies While Direct Answers Survive

    [https://arxiv.org/abs/2612.03969](https://arxiv.org/abs/2612.03969)

    该论文发现限制输出词表会严重破坏思维链推理（词表缩至5%时准确率即减半），而指令模型的直接答案在词表缩至0.1%时依然存活，表明CoT推理远比直接回答更依赖完整的输出词表。

    

    词表剪枝可以让语言模型更小更快，但以往只用直接答案类指标进行测试。我们探究了小输出词表对思维链推理的影响。该干预仅作用于解码阶段：模型正常读取提示词，但通过一个logit掩码，使其只能从其常规token中索引最低的α比例的token，再加上写出答案行所需的少量token进行生成。我们在MMLU、ARC-Challenge和GSM8K上测试了21个模型检查点。首先，在保留最低索引token集合的情况下，CoT性能退化更快：在MMLU和ARC上，中位模型-任务对在α=0.05时仅保持约一半的准确率，在α=0.01时不到五分之一；而指令微调检查点的直接字母答案在α=0.001时仍然存活（这是一个下界，因为答案字母始终保留在保留集合中）。其次，性能下限在不同检查点之间差异显著，并随模型版本和后训练方式而变化。

    arXiv:2612.03969v1 Announce Type: new  Abstract: Vocabulary pruning makes language models smaller and faster, but it is tested with direct-answer metrics. We ask what a small output vocabulary does to chain-of-thought (CoT) reasoning. The intervention acts at decoding time only: the model reads the prompt normally, but a logit mask lets it generate from only the lowest-index token identifier fraction {\alpha} of its ordinary tokens, plus the few tokens needed to write the answer line. We test 21 checkpoints on MMLU, ARC-Challenge and GSM8K. First, with lowest-index kept sets, CoT performance degrades faster: on MMLU and ARC the median model-task pair keeps about half of its accuracy at {\alpha} = 0.05 and under a fifth at {\alpha} = 0.01, while direct letter answers of instruct checkpoints survive down to {\alpha} = 0.001 (a lower bound, because the answer letters stay in the kept set). Second, the floor varies substantially between checkpoints and follows model version and post-traini
    
[^20]: RLVR 使“旧答案”在 MATH-Perturb 上更常见，但在新问题上并非如此

    RLVR Makes Old Answers More Common on MATH-Perturb but Not on New Problems

    [https://arxiv.org/abs/2612.03956](https://arxiv.org/abs/2612.03956)

    本研究通过在 MATH-Perturb 上比较基础模型与 RLVR 模型发现，RLVR 训练会使模型在被修改的著名难题上更频繁地给出预训练中记住的“旧答案”（RLVR 比率达 1.21），但对预训练中不可能见过的新问题并无此效应，说明该现象源于对预训练数据的记忆固化，而非推理能力的系统性变化。

    

    基于可验证奖励的强化学习（RLVR）能够提升语言模型的数学推理能力，但可能无法同等程度地消除所有错误。本文研究了其中一种错误：当一道广为人知的原始问题被修改、从而使正确答案发生改变后，模型仍然给出原问题的答案（即“旧答案”）。MATH-Perturb 数据集包含 279 道 MATH 困难题目，每道题各有两个修改版本。我们在该数据集上比较了六组公开的“基础模型—由其训练得到的 RLVR 模型”配对。某个答案的 RLVR 比率定义为：RLVR 模型给出该答案的次数除以基础模型给出该答案的次数。在 MATH-Perturb 上，旧答案的 RLVR 比率为 1.21（95% 置信区间为 1.07–1.35）；最常见的其他错误答案的 RLVR 比率为 0.84；而另一个修改版本（其答案在预训练中任何模型都不可能见过）的答案的 RLVR 比率为 0.98。我们对 Qwen2.5-1.5B 自行进行的 RLVR 训练同样复现了旧答案比例上升的现象，并且同样是在没有（摘要原文在此处截断）……

    arXiv:2612.03956v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) improves the mathematical reasoning of language models, but may not remove all errors equally. This paper studies one error: giving the answer of a well-known original problem (the old answer) after a modification has changed the correct answer. On MATH-Perturb, which has two modified versions of each of 279 hard MATH problems, we compare six public pairs of a base model and an RLVR model trained from it. The RLVR ratio of an answer is the number of times the RLVR model gives the answer divided by the number of times the base model gives it. On MATH-Perturb, the old answer has an RLVR ratio of 1.21 (95% CI 1.07-1.35). The RLVR ratio of the most common other wrong answer is 0.84. The RLVR ratio of the answer to the other modified version, which no model can have seen in pretraining, is 0.98. Our own RLVR training of Qwen2.5-1.5B reproduces the rise of the old answer, also without tra
    
[^21]: 超越标准希腊语：通过课程多任务学习将Whisper适配于希腊语方言

    Beyond Standard Greek: Adapting Whisper for Greek Dialects through Curriculum Multitask Learning

    [https://arxiv.org/abs/2612.03953](https://arxiv.org/abs/2612.03953)

    该论文提出一个融合同源语言数据增强、多任务学习与渐进式课程训练的统一框架，使Whisper在低资源希腊语方言语音识别任务上显著优于传统微调方法。

    

    在这项工作中，我们研究了在低资源约束下改进Whisper对希腊语方言适配的训练策略。我们提出了一个统一框架，该框架整合了三大支柱：利用邻近同源语言进行数据增强、多任务学习（联合语音识别与翻译），以及分阶段课程训练。我们的课程以渐进式训练流程实现，从跨语言翻译和同源语言监督开始，逐步过渡到方言特定的自动语音识别（ASR）。在三种不同的低资源场景（塞浦路斯方言、克里特方言和梅塞尼亚方言）上的实证结果表明，我们的方法在各种模型规模下均持续优于传统微调方法。此外，详细的消融实验验证了我们的设计选择，证实了课程学习与多任务监督之间的协同作用对于有效适配至关重要。

    arXiv:2612.03953v1 Announce Type: new  Abstract: In this work, we investigate training strategies for improved Whisper adaptation for Greek dialects under low-resource constraints. We propose a unified framework that integrates three pillars: data augmentation with an adjacent donor language, multitask learning (joint speech recognition and translation), and a staged curriculum. Our curriculum is implemented as a progressive training pipeline, beginning with cross-lingual translation and donor-language supervision, gradually transitioning to dialect-specific ASR. Empirical results across three distinct low-resource settings (Cypriot, Cretan, and Messenian) demonstrate that our method consistently outperforms conventional fine-tuning across various model scales. Furthermore, detailed ablations validate our design choices, confirming that the synergy between curriculum learning and multitask supervision is essential for effective adaptation.
    
[^22]: 偏好优化何时能迁移到推理任务？基于Llama-3.2-3B-Instruct的偏好信号消融研究

    When Does Preference Optimization Transfer to Reasoning? A Preference-Signal Ablation on Llama-3.2-3B-Instruct

    [https://arxiv.org/abs/2612.03912](https://arxiv.org/abs/2612.03912)

    通过严格控制变量的消融实验，该研究发现无论是通用聊天偏好还是模型自生成的对错推理链偏好信号，DPO训练均无法提升Llama-3.2-3B-Instruct在GSM8K数学推理任务上的准确率。

    

    直接偏好优化（DPO）是一种默认的后训练方法，但其对数学推理的效果尚不明确，而关于“对齐税”的报道很少将优化方法与偏好数据本身区分开来。我们在Llama-3.2-3B-Instruct（4位QLoRA）上进行了受控消融实验，保持模型、LoRA配置、DPO超参数、偏好集规模（500对）和评估方式固定不变，仅改变偏好来源：条件A使用来自UltraFeedback的通用聊天偏好，条件B使用从模型自身在GSM8K训练问题上采样的正确与错误思维链。在500个GSM8K测试问题上，每个条件使用三个随机种子并采用预先设定的统计检验（精确McNemar检验、经Bonferroni校正的合并McNemar检验、配对自助法），结果显示两种条件均未改变准确率：相对于68.4%基线的平均差异分别为-0.3个百分点（条件A，合并p = 0.40）和-0.7个百分点（条件B，p = 0.35），且每个种子的95%置信区间均包含……（原文摘要在此处截断）

    arXiv:2612.03912v1 Announce Type: new  Abstract: Direct Preference Optimization (DPO) is a default post-training recipe, but its effect on mathematical reasoning is unclear, and reports of an "alignment tax" rarely separate the optimization method from the preference data. We run a controlled ablation on Llama-3.2-3B-Instruct (4-bit QLoRA) that holds the model, LoRA configuration, DPO hyperparameters, preference-set size (500 pairs) and evaluation fixed, and varies only the preference source: general chat preferences from UltraFeedback (Condition A) versus correct-vs-incorrect chains of thought sampled from the model itself on GSM8K training problems (Condition B). On 500 GSM8K test problems, with three seeds per condition and pre-specified tests (exact McNemar, Bonferroni-adjusted pooled McNemar, paired bootstrap), neither condition changes accuracy: mean differences from the 68.4% baseline are -0.3 pp (A, pooled p = 0.40) and -0.7 pp (B, p = 0.35), and every per-seed 95% CI includes 
    
[^23]: Recurloop Transformer：跨深度与跨词元的叠加

    Recurloop Transformer: Superposition Across Depth and Tokens

    [https://arxiv.org/abs/2612.03907](https://arxiv.org/abs/2612.03907)

    提出 Recurloop Transformer，通过门控 RMS 重缩放反馈、非对称双流复用与周期性多遍调度，将垂直深度循环与水平跨词元循环统一在同一架构中，在固定参数量下实现权重叠加的复合增益，并超越朴素单流组合和普通 Looped 基线。

    

    大规模语言模型的扩展一直依赖于参数、数据与计算的同步增长，这留下了一个悬而未决的问题：在固定参数量下，无论是在有限数据还是全新数据的情形中，效率究竟能被推进到什么程度。一条自然的路径是叠加（superposition），即在自回归建模的两个正交维度上，将共享权重复用于多个计算步骤。垂直的深度循环在每个词元内部迭代共享层，而水平的跨词元循环则把每个位置的最终状态传递给下一个词元。将二者统一起来有望带来复合式收益，但朴素的单流组合方式会在“词元身份”与“所携带的历史”之间造成表征冲突，在相同计算量下反而落后于普通的 Looped 基线。在消融实验与机制分析的指引下，我们提出了 Recurloop Transformer，它结合了门控的 RMS 重缩放反馈、非对称的双流复用以及周期性的多遍调度，其中保持一条未受扰动的词元……（原文摘要在此处截断）

    arXiv:2612.03907v1 Announce Type: new  Abstract: Scaling large language models has relied on growing parameters, data, and compute together, leaving open how far efficiency can be pushed at fixed parameter count, in both finite-data and fresh-data regimes. A natural route is superposition, reusing shared weights for multiple computation steps along the two orthogonal dimensions of autoregressive modeling. Vertical depth loops iterate shared layers within each token, while horizontal cross-token loops pass each position's final state to the next token. Unifying both promises compounding gains, yet naive single-stream composition creates a representational conflict between token identity and carried history, trailing a plain Looped baseline at matched compute. Guided by ablations and mechanistic analysis, we introduce the Recurloop Transformer, combining gated RMS-rescaled feedback, asymmetric two-stream multiplexing, and a periodic multi-pass schedule, where preserving an unperturbed to
    
[^24]: EGAL：面向研究构思的推理时证据锚定多智能体对抗学习

    EGAL: Evidence-Grounded Multi-Agent Adversarial Learning at Inference Time for Research Ideation

    [https://arxiv.org/abs/2612.03867](https://arxiv.org/abs/2612.03867)

    EGAL是一个推理时的多智能体对抗学习框架，其中优化器智能体在每次修订时动态检索外部文献证据并将对比论文注入迭代过程，双准则判别器确保研究想法既持续改进又切实回应检索证据，从而突破大语言模型冻结参数化知识对自动研究构思质量的限制。

    

    大型语言模型在自动化研究构思方面已展现出潜力，但其质量从根本上受限于预训练期间编码的冻结参数化知识。我们提出了EGAL（证据锚定对抗学习），这是一个推理时的多智能体框架，通过将每一个对抗优化步骤都锚定在动态检索的外部证据上，来解决这一局限。优化器智能体在同一次推理调用中，将识别出的弱点转化为针对性的文献检索查询，并把检索到的对比性论文注入到后续的每次修订步骤中。双准则判别器只在修订后的研究想法既优于上一次迭代、又明确地回应了所检索到的证据时，才允许收敛，从而防止表面质量的停滞掩盖尚未解决的证据缺口。在横跨五个科学领域的1,000篇论文以及九个开放权重语言模型（7B至685B参数）上进行的实验……

    arXiv:2612.03867v1 Announce Type: new  Abstract: Large language models have shown promise in automating research ideation, yet their quality is fundamentally constrained by the frozen parametric knowledge encoded during pre-training. We introduce EGAL (Evidence-Grounded Adversarial Learning), an inference-time multi-agent framework that addresses this limitation by grounding every adversarial optimisation step in dynamically retrieved external evidence. An Optimizer agent converts identified weaknesses into targeted literature queries within the same inference call, injecting retrieved contrasting papers into each subsequent revision step. A Dual-Criterion Discriminator enforces convergence only when the revised idea both improves over the previous iteration and demonstrably addresses the retrieved evidence, preventing surface-quality plateaus from masking unresolved evidence gaps. Across 1,000 papers spanning five scientific domains and nine open-weight language models (7B-685B parame
    
[^25]: DISSENT：通过基于证据的自适应控制打破多智能体辩论中的虚假共识

    DISSENT: Breaking False Consensus in Multi-Agent Debate via Evidence-Grounded Adaptive Control

    [https://arxiv.org/abs/2612.03780](https://arxiv.org/abs/2612.03780)

    提出Dissent——一种基于证据的自适应多智能体辩论范式，通过明确的证据引用链、保护孤立智能体的独立判断以及证据饱和终止机制，有效打破多智能体辩论中的虚假共识。

    

    自主多智能体辩论提供了一种可扩展的方式来利用集体智能与个体智能之间的相互作用，然而其有效性主要取决于何时终止辩论。现有的固定轮次、基于裁判和基于共识的方法要么忽略了问题难度，要么产生额外的成本和偏差，要么将表面一致误认为是有意义的收敛。特别是，谄媚和从众等交互式幻觉可能会抑制有信息量的异议，并使孤立的智能体趋向错误的多数派，从而产生虚假共识。为应对这些挑战，我们提出了 Dissent——一种基于证据的自适应辩论范式，通过过程控制保留有用的异议，直到进一步的交互不再提供新信息。具体而言，Dissent 将辩论建立在明确的证据与引用链之上，引导孤立的智能体保持独立判断，并在证据饱和时终止辩论。

    arXiv:2612.03780v1 Announce Type: new  Abstract: Autonomous multi-agent debate offers a scalable way to harness the interplay between collective and individual intelligence, however, its effectiveness mainly relies on when to terminate. Existing fixed-round, judge-based, and consensus-based methods overlook problem difficulty, incur additional cost and bias, or mistake agreement for meaningful convergence. In particular, interactive hallucination such as sycophancy and conformity may suppress informative dissent and drive isolated agent toward an erroneous majority, producing false consensus. To address these challenges, we propose Dissent, an evidence-grounded adaptive debate paradigm that preserves useful dissent through process control until further interaction provides no new information. Specifically, Dissent grounds debate in explicit evidence and citation chains, steers isolated agents to preserve independent judgment, and terminates at evidence saturation. Experiments across th
    
[^26]: 分层 top-p 采样中保留更多答案可能降低单次抽取准确率

    Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling

    [https://arxiv.org/abs/2612.03769](https://arxiv.org/abs/2612.03769)

    该研究揭示了分层 top-p 采样中树的组织方式会改变抽取分布：当 p > 1 - 1/d 时，保留所有答案可达的链式结构单次抽取准确率最低，而丢弃幸存答案的树虽在单次抽取时更优，却在足够大的抽取预算下反而输给链式结构。

    

    在分层 top-p 采样中，将相同的 d 个答案以不同方式分组到不同的树结构中会改变抽取分布。当 p > 1 - 1/d 时，依次剥离剩余概率最高的答案可以保证每个答案在任何树结构下都保持可达，同时使模型期望的单次抽取准确率最小化。对于 d ≥ 3，该阈值是严格的。可以通过统计到权重首次达到剩余质量比例 p 的那一排名为止的潜在幸存答案数量来判断。在 p = 0.90 时，只要最多可有九个答案幸存，任何选项规模都满足条件。在这两种情况下，对于一个从模型中独立抽取的正确答案，丢弃幸存答案的树在单次抽取时优于链式结构，但在所有足够大的抽取预算下都会输给链式结构。在两个四选项基准测试上取等权平均后，观测到的正确答案命中率在单次抽取时更利于对照组，而在三次抽取时首次有利于链式结构。

    arXiv:2612.03769v1 Announce Type: new  Abstract: In hierarchical top-$p$ sampling, grouping the same $d$ answers into different trees changes the draw distribution. For $p>1-1/d$, peeling off the most probable remaining answer keeps every answer reachable under any tree and minimizes model-expected single-draw accuracy. The threshold is sharp for $d\ge3$. Count potential survivors through the first rank whose weight reaches a fraction $p$ of the remaining mass. At $p=.90$, any menu size qualifies when at most nine answers can survive. In either regime, a tree that drops a survivor beats the chain on one draw but loses on all sufficiently large budgets for a gold answer sampled independently from the model. Averaged equally across the two four-choice benchmarks, the observed gold hit rate favored the controls at one draw and first favored the chain at three.
    
[^27]: 基于纵向对话图学习的社交媒体层级帖子-回复线程早期抑郁症检测

    Early Depression Detection from Social Media Hierarchical Post-Reply Threads via Longitudinal Conversational Graph Learning

    [https://arxiv.org/abs/2612.03745](https://arxiv.org/abs/2612.03745)

    该论文提出CARE框架，将社交媒体帖子与回复建模为对话图并利用局部注意力融合上下文，再通过时间顺序组织图间连接来建模用户的纵向状态变化，实现上下文感知的早期抑郁症风险检测。

    

    抑郁症患者可能会在社交媒体上发布能够透露其抑郁状态线索的内容，这为早期检测和及时干预提供了机会。然而，这项任务面临若干挑战。首先，大多数社交媒体帖子是无标签或稀疏标注的，限制了监督学习的应用。其次，帖子包含复杂的时序与对话动态，使得难以捕捉抑郁状态的转变。为解决这些问题，我们提出了CARE，一个用于上下文感知早期抑郁风险检测的纵向对话分析框架，结合关系学习与证据引导的图学习。CARE将帖子与回复之间的交互建模为对话图，采用局部注意力机制融合周围消息，实现对用户帖子的上下文感知理解。上下文增强的帖子嵌入按时间顺序组织，形成用户级的时间性图间连接，以建模用户的纵向抑郁状态变化。

    arXiv:2612.03745v1 Announce Type: new  Abstract: Individuals with depression may post social media content that reveals hints of their depressive states, offering opportunities for early detection and timely intervention. However, this faces several challenges. First, most social media posts are unlabeled or sparsely annotated, limiting supervised learning. Second, posts contain a complex temporal and conversational dynamics, making it difficult to capture transitions in depressive states. To address these issues, we propose CARE, a longitudinal Conversational Analysis with Relational and Evidence-guided graph learning for context-aware early depression risk detection. CARE models interactions between posts and responses as Conversational Graphs, employing localized attention to incorporate surrounding messages for context-aware understanding of a user's post. Context-enriched post embeddings are organized chronologically to form user-level temporal inter-graph connections, modeling th
    
[^28]: ALPS：面向基于区域的并行挖矿的可容许局部性与负载语义

    ALPS: Admissible Locality and Payload Semantics for Region-Based Parallel Mining

    [https://arxiv.org/abs/2612.03741](https://arxiv.org/abs/2612.03741)

    本文提出 ALPS 框架，证明受保护键局部性是无跨区域协调的同快照加法合并执行中余额非负的充要条件，并通过结合发送者局部性、语义距离、交互切分与历史负载控制，在以太坊和 BSC 真实交易数据上于全部 24 种设置中降低了交互切分。

    

    基于区域的并行挖矿将交易分配至相互独立验证的区域。当各区域读取相同的起始状态并合并被接受的更新时，基于负载（payload）的分配方式可能将同一余额的支出拆分到不同区域，从而导致余额变为负数。本文刻画了该执行模型下余额安全的分配方式，并评估了发送者本地化分配器能否改善代币检索效果。论文证明，在同快照、加法合并且无跨区域协调的执行条件下，受保护键局部性对余额非负性而言既是必要条件也是充分条件。ALPS 强制执行满足以太坊账户级 nonce 所需的更强的发送者局部性，并将语义距离、交互切分与历史负载控制相结合。评估使用了四条以太坊与币安智能链（BNB Smart Chain）的追踪数据，共包含 145,372 条记录在链上的直接调用。在 24 种静态设置中，ALPS 在所有设置下均比均衡发送者 k-means 降低了交互切分；检索（原文摘要在此处截断）

    arXiv:2612.03741v1 Announce Type: new  Abstract: Region-based parallel mining assigns transactions to independently validating regions. When regions read the same starting state and merge accepted updates, payload-based placement can split debits of one balance and produce a negative balance. This paper characterises balance-safe placement in that execution model and evaluates whether a sender-local allocator can improve token retrieval. It proves that guarded-key locality is necessary and sufficient for balance non-negativity under samesnapshot, additive-merge execution without cross-region coordination. ALPS enforces the stronger sender locality needed for account-wide Ethereum nonces and combines semantic distance, interaction cut, and historical-load control. The evaluation uses four Ethereum and BNB Smart Chain traces of 145,372 recorded on-chain direct calls. Across 24 static settings, ALPS lowered the interaction cut relative to balanced sender k-means in all settings; retrieval
    
[^29]: 查询扇出的外部审计方法：网络搜索增强型LLM API中的派生查询、来源与可观测性

    An Approach to the External Auditing of Query Fan-Out: Derived Queries, Sources, and Observability in Web-Search-Enabled LLM APIs

    [https://arxiv.org/abs/2612.03698](https://arxiv.org/abs/2612.03698)

    本文提出一套基于七个原则的外部审计方法，通过公开API系统性地审计网络搜索增强型LLM的查询扇出行为，发现模型派生的查询与用户原始查询几乎不一致（匹配率仅9%，OpenAI系统中为0）。

    

    当具备网络搜索能力的大语言模型（LLM）回答问题时，它通常并不会按照用户所写的内容进行搜索：它会自行决定是否搜索、编写自己的查询（即派生查询），并从其选择的来源中合成答案，这一过程被称为“查询扇出”。我们提出了一种通过提供商公开API对查询扇出进行外部审计的方法，该方法围绕七个原则组织：字面性、可观测性即数据、噪声底限、自我比较、校准、预先承诺和可追溯性。我们将其应用于GPT-5.6 Luna、Claude Sonnet 5.5、Gemini 3.6 Flash和DeepSeek V4 Flash，采用配对实验设计：选取Google 2025年巴西年度搜索中的12个主题、使用巴西葡萄牙语和英语的提示词、模拟巴西和美国两个用户来源，并对每个组合执行五次相同的运行（共960次API调用）。结果显示，在2,015个派生查询中仅有9%与字面查询匹配，而在OpenAI的系统中则没有任何匹配；仅有1%……

    arXiv:2612.03698v1 Announce Type: cross  Abstract: When a large language model (LLM) with web search answers a question, it usually does not search for what the user wrote: it decides whether to search, writes its own queries (derived queries), and synthesizes an answer from the sources it selects, a process known as query fan-out. We propose an approach for the external audit of query fan-out through providers' public APIs, organized around seven principles: literalness, observability as data, noise floor, self-comparison, calibration, pre-commitment, and traceability. We apply it to GPT-5.6 Luna, Claude Sonnet 5.5, Gemini 3.6 Flash, and DeepSeek V4 Flash in a paired design: 12 topics from Google's 2025 Year in Search for Brazil, prompts in Brazilian Portuguese and English, simulated user origin in Brazil and the United States, and five identical executions per combination (960 API calls). Only 9% of 2,015 derived queries match the literal query, and none do in OpenAI's system; only 1
    
[^30]: 谁在提问？面向企业智能体操作推理的角色条件化基准

    Who's Asking? A Role-Conditioned Benchmark for Operational Reasoning in Enterprise Agents

    [https://arxiv.org/abs/2612.03696](https://arxiv.org/abs/2612.03696)

    该论文提出了首个角色条件化的企业智能体操作推理基准，证明同一运营数据的正确答案会因角色在目标、分析单元与行动权限上的差异而不同，并通过可执行函数针对指纹验证的冻结实例动态重算真实答案，使基准无需重新标注即可移植到其他实例。

    

    企业智能体基准测试检验的是模型能否执行工作——创建事件单、路由、关闭——但将判断委托出去引出了一个更难的问题：模型能否像坐在特定岗位上的人那样，读取运营状态并决定该做什么？我们证明这个问题没有角色中立的答案。相同的事件单与审计数据，由事件经理、运营经理或流程负责人解读，会得出不同的正确答案，因为这三个角色在目标、分析单元和行动权限上各不相同。我们提出了一个角色条件化的基准，其企业环境中每个任务都可以通过智能体自身的工具由脚本化预言机求解。真实答案从不被存储：每个答案都由可执行函数针对冻结的、经指纹验证的实例副本重新计算，因此该基准无需重新标注即可移植到其他实例，并且类型化的答案契约……

    arXiv:2612.03696v1 Announce Type: new  Abstract: Enterprise agent benchmarks test whether a model can execute the work by opening an incident, routing it, closing it, but delegating judgment raises a harder question: can a model read the state of an operation and decide what to do, the way the person in a specific seat would? We show this question has no role-neutral answer. The same incident and audit data, read by an Incident Manager, Operations Manager, or Process Owner, yields different correct answers, because the three roles differ in objective, unit of analysis, and authority to act. We present a role-conditioned benchmark on an enterprise environment where every task is solvable by a scripted oracle through the agent's own tools. Ground truth is never stored: each answer is recomputed by an executable function against a frozen, fingerprint-verified copy of the instance, so the benchmark is designed to port to other instances without re-annotation, and a typed answer contract ma
    
[^31]: LEAN：通过目标对齐训练实现高级上下文压缩的轻量级证据提取框架

    LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training

    [https://arxiv.org/abs/2612.03679](https://arxiv.org/abs/2612.03679)

    LEAN是一个通过监督预热与目标对齐强化学习、将答案质量和压缩率作为统一反馈信号的轻量级上下文压缩框架，能够在保留关键证据、大幅压缩上下文和降低推理延迟三者之间取得良好平衡。

    

    面向检索增强生成（RAG）的有效上下文压缩需要在三个相互竞争的目标之间取得精细平衡：为准确生成答案保留证据、实现大幅度的上下文缩减，以及最小化压缩过程引入的延迟。然而，现有方法难以协调这些方面，它们要么依赖启发式监督，要么依赖大型语言模型（LLM），而后者既无法提供充分的压缩效果，又会带来可观的延迟开销。在本文中，我们提出了LEAN，一个轻量级、目标对齐的上下文压缩框架，通过定制的奖励设计和文档级推理来优化这三个目标的平衡。LEAN首先经过监督学习预热以建立证据感知策略，随后通过目标对齐的强化学习实现良好的平衡，该强化学习将答案质量和压缩率作为统一的反馈信号。实证结果表明...

    arXiv:2612.03679v1 Announce Type: cross  Abstract: Effective context compression for Retrieval-Augmented Generation (RAG) requires a careful balance among three competing objectives: preserving evidence for accurate answer generation, achieving substantial context reduction, and minimizing latency introduced by the compression process. However, existing approaches struggle to harmonize these aspects, relying either on heuristic supervision or on large language models (LLMs), which fail to serve sufficient compression and incur considerable latency overhead. In this paper, we introduce LEAN, a lightweight, goal-aligned context compression framework that optimizes this triad of objectives through a tailored reward design and document-level inference. LEAN undergoes supervised warm-up to establish an evidence-aware policy and achieves a favorable balance through goal-aligned reinforcement learning, which employs answer quality and compression rate as a unified feedback signal. Empirical e
    
[^32]: MedInstructBench：面向医学教学视频中程序步骤分割与描述的视觉-音频-语言基准

    MedInstructBench: Vision-Audio-Language Benchmark Towards Procedural Step Segmentation and Captioning in Medical Instructional Videos

    [https://arxiv.org/abs/2612.03656](https://arxiv.org/abs/2612.03656)

    该论文提出了 MedInstructBench，首个面向医学教学视频的视觉-音频-语言基准，通过定义明确的全模态程序步骤协议，实现了程序步骤的精确分割与密集描述，弥补了现有基准在模态感知步骤定义和大规模数据方面的不足。

    

    医学教学视频是学习健康相关操作流程的主要方式之一。然而，理解这些视频不仅仅是识别画面中展示的内容：一个操作流程是由一系列步骤按顺序展开的，这些步骤可能在屏幕上演示、通过旁白讲述、或以屏幕文字形式呈现，且各自出现在精确的时间点上。现有的医学视频基准主要关注答案定位或纯视觉描述，既缺乏对“程序步骤”的精确且具备模态感知能力的定义，也缺乏大规模的训练数据。为弥合这一差距，我们提出了 MedInstructBench，一个用于密集程序性视频描述的视觉-音频-语言基准。我们定义了一个明确的全模态步骤协议，涵盖原子化指令、步骤在任一模态中首次出现时的时间起点，以及严格的时间连续性。在该协议下，我们通过一个以人类标注为锚定的流程，从737个视频中构建了包含1,974个问题-视频片段对的测试集，其中每段视频由最多三名人类标注者进行标注。

    arXiv:2612.03656v1 Announce Type: cross  Abstract: Medical instructional videos are one of the main ways to learn health-related procedures. Yet, understanding them requires more than recognizing what is shown: a procedure unfolds as a sequence of steps that may be demonstrated on screen, spoken in narration, or shown as on-screen text, each at a precise moment in time. Existing medical video benchmarks focus on answer localization or vision-only captioning, and lack both a precise, modality-aware definition of a procedural step and training data at scale. To bridge this gap, we present MedInstructBench, a vision-audio-language benchmark for dense procedural video captioning. We define an explicit omni-modal step protocol, covering atomic instructions, a step's onset at its first appearance in any modality, and strict temporal continuity. Under this protocol, we build a test set of 1,974 question-clip pairs from 737 videos through a human-anchored pipeline, in which up to three human a
    
[^33]: 以和平回击！基于人物角色引导的离散随机过程用于条件化反仇恨言论生成

    Counter with peace! Persona-guided Discrete Stochastic Processes for Conditioned Counterspeech Generation

    [https://arxiv.org/abs/2612.03629](https://arxiv.org/abs/2612.03629)

    本文提出了基于甘地和曼德拉和平主义哲学的反仇恨言论语料库PeaceCONAN及人物角色引导的离散扩散框架PULSE，通过向量量化学习人物风格表示并结合连续时间马尔可夫链动态调制生成过程，性能超越36个基线模型。

    

    圣雄甘地和纳尔逊·曼德拉这样的和平倡导者会如何回应网络上的仇恨言论呢？现有的反仇恨言论生成器通常产生笼统的回应，或者仅基于宽泛的社会语用意图和情绪进行条件化，忽视了具有影响力的哲学人物所采用的修辞策略。我们提出了PeaceCONAN，一个包含9,792条反仇恨言论实例的语料库，这些实例以甘地和曼德拉的和平主义哲学为基础；同时提出了PULSE，一个用于反仇恨言论生成的人物角色引导离散扩散框架。PULSE通过向量量化学习特定人物的风格表示，并使用连续时间马尔可夫链建模将其与上下文特征融合。在一个两阶段的流水线中，学习到的潜在风格编码通过动态调节词元级别的转移速率来引导逆向扩散过程。在大量实验中，PULSE超越了36个基线模型，将ROUGE-1和BERTScore提升了约3个百分点。

    arXiv:2612.03629v1 Announce Type: new  Abstract: How might peace advocates such as Mahatma Gandhi and Nelson Mandela respond to hate speech online? Existing counterspeech generators often produce generic responses or condition on broad socio-pragmatic intents and emotions, overlooking the rhetorical strategies of influential philosophical personas. We introduce PeaceCONAN, a corpus of 9,792 counterspeech instances grounded in the pacifist philosophies of Gandhi and Mandela, and PULSE, a persona-guided discrete diffusion framework for counterspeech generation. PULSE learns persona-specific stylistic representations through vector quantization and fuses them with contextual features using a Continuous-Time Markov Chain formulation. In a two-phase pipeline, learned latent style codes guide the reverse diffusion process by dynamically modulating token-level transition rates. Across extensive experiments, PULSE outperforms 36 baselines, improving ROUGE-1 and BERTScore by approximately 3 poi
    
[^34]: Web-to-Table：基于网络的表格补全任务中RAG流水线的比较

    Web-to-Table: A Comparison of RAG Pipelines for Web-based Table Completion

    [https://arxiv.org/abs/2612.03623](https://arxiv.org/abs/2612.03623)

    该论文提出了Web-to-Table评估框架和W2T-Bench基准，通过统一实体匹配、证据提取和数据融合环节，系统比较了逐值、逐记录和自适应三种检索策略在基于实时网络表格补全任务中的表现差异。

    

    通过属性描述实体的表格是收集和比较信息的常见方式，但填充此类表格所需的数值往往分散在格式、时效性和可靠性各不相同的网页上。检索增强生成（RAG）可以从实时网络中填充表格单元格，并将每个数值链接到支持它的证据，然而目前尚不清楚该任务的检索应如何最佳组织。我们在Web-to-Table这一评估框架内比较了三种RAG流水线，该框架中所有流水线共享实体匹配、仅基于证据的信息提取和确定性数据融合，主要区别在于其检索策略。逐值流水线对每个单元格执行一次搜索，逐记录流水线对每个实体执行一次搜索，而自适应RAG流水线则在证据不足的地方执行额外搜索，其查询由语言模型生成。在W2T-Bench——一个新的包含1,200个单元格、涵盖产品、城市和（摘要截断）……的基准数据集上……

    arXiv:2612.03623v1 Announce Type: new  Abstract: Tables that describe entities by their attributes are a common way to collect and compare information, but the values needed to fill such tables are often spread over web pages that differ in format, recency and reliability. Retrieval-augmented generation (RAG) can fill table cells from the live web and link every value to the evidence that supports it, yet it is unclear how retrieval for this task is best organised. We compare three RAG pipelines within Web-to-Table, an evaluation framework in which all pipelines share entity matching, evidence-only extraction and deterministic data fusion, and differ mainly in their retrieval strategy. The value-wise pipeline searches once per cell, the record-wise pipeline once per entity, and the adaptive RAG pipeline performs additional searches, with queries written by the language model, wherever evidence remains insufficient. On W2T-Bench, a new benchmark of 1,200 cells on products, cities and at
    
[^35]: 语言栖身何处：探究小型视觉-语言模型中跨模态的语码转换现象

    Where Language Lives: Investigating Code-Switching Across Modalities in Small Vision-Language Models

    [https://arxiv.org/abs/2612.03605](https://arxiv.org/abs/2612.03605)

    该研究首次在注意力头粒度上比较小型视觉-语言模型处理同一语码转换句子时“文本”与“图像”两种模态的差异，揭示了模型通过像素读取语言是否调用与纯文本不同的注意力头。

    

    语码转换是指在同一段话语中两种语言之间的交替使用。它在日常言语和文本中频繁出现，如今在图像中也日益常见，例如印地语-英语混合（Hinglish）推文的截图或手写便条的照片。在视觉-语言模型（VLM）中，我们尚不清楚模型是否使用与处理纯文本token时相同的注意力头来读取这类文本，抑或通过像素读取语言时会调用一组完全不同的注意力头。据我们所知，此前没有工作直接针对语码转换内容对此进行测试，即在注意力头级别的粒度上比较同一句子分别以文本形式和渲染图像形式输入的情况。我们采用三条件设计（A = 文本，B = 图像+查询，C = 仅图像），在真实的印地语-英语和西班牙语-英语语码转换句子上进行了测试，将这些句子渲染为图像，并在跨越三种解码器体系的四个开放、参数量低于3B的VLM上进行评估。使用基于梯度的注意力头重要性评分方法（LAHIS），我……

    arXiv:2612.03605v1 Announce Type: new  Abstract: Code-switching is the alternation between two languages within a single utterance. It happens constantly in everyday speech and text, and increasingly in images too, such as a screenshot of a Hinglish tweet or a photo of a handwritten note. In vision-language models (VLMs), we do not know whether a model reads that text using the same attention heads it would use for plain text tokens, or whether reading language through pixels calls on a different set of heads entirely. We are not aware of prior work that tests this directly for code-switched content, comparing the same sentence as text and as a rendered image at head-level granularity. We test this with a three-condition design (A = text, B = image+query, C = image-only) on real Hindi-English and Spanish-English code-switched sentences, rendered as images and evaluated across four open, sub-3B VLMs spanning three decoder lineages. Using gradient-based head-importance scoring (LAHIS), w
    
[^36]: 探索性解码：在连续行为空间中导航以实现多样化的开放式大语言模型生成

    Exploratory Decoding: Navigating Continuous Behavioral Spaces for Diverse Open-Ended LLM Generation

    [https://arxiv.org/abs/2612.03587](https://arxiv.org/abs/2612.03587)

    提出探索性解码框架，通过将模型的概念条件行为蒸馏为软提示原型，在连续行为概念空间而非离散提示空间中探索新颖行为方向，从而突破大语言模型开放式生成中同质化的局限。

    

    大语言模型（LLM）在开放式任务中往往生成同质化的输出，限制了其支持创意探索的能力。在本文中，我们观察到单纯增加模型规模无法提升LLM输出的多样性，这表明创造力代表了超越传统LLM缩放定律的一个独特能力维度。现有方法要么通过高温在token层面引入非结构化的随机性，要么依赖从模型本身采样的离散文本概念提示，这些方法都难以探索出模型主导生成模式之外的新颖行为。因此，我们提出了探索性解码，这是一个通过探索连续行为概念空间而非离散提示空间来改进多样化生成的框架。我们的核心思想是将模型的概念条件行为蒸馏为软提示原型，并通过……（原文摘要在此处截断）

    arXiv:2612.03587v1 Announce Type: new  Abstract: Large Language Models (LLMs) often generate homogeneous outputs for open-ended tasks, limiting their ability to support idea exploration. In this paper, we observe that simply increasing model scale fails to improve the diversity of LLM outputs, suggesting that creativity represents a distinct capability dimension beyond the traditional LLM scaling laws. Existing approaches either introduce unstructured randomness at the token level through high temperature or rely on discrete textual concept prompts sampled from the model itself, which fail to explore novel behaviors beyond the model's dominant generation modes. Therefore, we introduce Exploratory Decoding, a framework that improves diverse generation by exploring a continuous behavioral concept space rather than discrete prompt space. Our key idea is to distill the model's concept-conditioned behaviors into soft-prompt prototypes and synthesize novel behavioral directions through the c
    
[^37]: 远，而不仅是长：是什么限制了长上下文推测解码

    Far, Not Just Long: What Limits Long-Context Speculative Decoding

    [https://arxiv.org/abs/2612.03576](https://arxiv.org/abs/2612.03576)

    长上下文推测解码中草稿模型接受率骤降的主因并非输入过长，而是所需文本超出了草稿模型的有效范围；据此提出无需训练、无损的 FreeLong 方法，通过将关键文本移入有效范围来恢复大部分接受率。

    

    推测解码可以加速大语言模型：一个小型草稿模型提出若干词元，目标模型则用一步完成验证。然而，广泛使用的草稿模型在长输入上的接受率会急剧下降，而目标模型本身却能很好地处理这些长输入。我们发现这种下降主要来自“距离”：当草稿模型所需的文本位于其有效范围内（即它在训练中遇到过的最远距离、也是其注意力所能覆盖的距离）时，草稿模型能保持原有的接受率；而一旦所需文本位于更靠后的位置，接受率就会大幅下降。更长的输入本身也会降低接受率，但影响较小。我们在多个目标模型的 EAGLE-3、DFLash 和 DSpark 草稿模型上观察到了这一“邻近定律”，无论该有效范围是由训练还是由注意力窗口决定的。由此引出一个“放置原则”：当方法能将所需文本放置在有效范围内时，就能恢复大部分损失的接受率。作为应用该原则的一种方式，我们提出了 FreeLong，这是一种无需训练且无损的方法，它通过移动……（原文截断）

    arXiv:2612.03576v1 Announce Type: cross  Abstract: Speculative decoding speeds up large language models: a small drafter proposes several tokens, and the target model verifies them in one step. However, the acceptance of widely used drafters drops sharply on long inputs that the target handles well. We find that this drop comes mainly from distance: a drafter keeps its acceptance while the text it needs lies well within its effective range, the farthest distance it met in training and can attend to, and loses much of it once this text lies farther back. A longer input also lowers acceptance, but less. We observe this proximity law in EAGLE-3, DFlash and DSpark drafters of several targets, whether training or an attention window sets the range. It leads to a placement principle: a method restores much of the lost acceptance when it places the needed text within the effective range. As one way to apply this principle, we propose FreeLong, a training-free and lossless method that moves th
    
[^38]: 超越识别准确率：面向构音障碍语音的高效CPU流式语音识别

    Beyond Recognition Accuracy: Efficient CPU Streaming ASR for Dysarthric Speech

    [https://arxiv.org/abs/2612.03556](https://arxiv.org/abs/2612.03556)

    本文提出一个面向构音障碍语音的高效CPU流式语音识别系统，通过微调因果Zipformer transducer、合成数据增强和INT8量化部署，在SAPC2挑战赛上以22.18%的CER显著超越34.59%的基线，同时保持1.38秒的首token延迟。

    

    实时构音障碍（dysarthric）语音识别十分困难，因为不同说话人的发音差异很大，而流式系统必须在严格的CPU延迟限制下运行。我们展示了参加语音无障碍项目挑战赛2（SAPC2）赛道2（流式ASR）的系统。我们在SAPC2训练集上微调了一个66.1M参数的因果Zipformer transducer模型，并辅以TORGO录音以及来自Qwen和Kokoro TTS的41,850条合成语音。训练过程中使用了随机化的因果分块大小、SpecAugment以及声学扰动。我们还将词表从500个token扩展到510个token，以便直接输出数字，同时保持原始token ID不变。在CPU部署方面，我们将模型导出为混合精度的INT8 ONNX格式，并通过sherpa-onnx以100毫秒的音频块进行流式识别。在官方Test1排行榜上，我们的贪心解码模型达到了22.18%的CER和31.73%的WER，超过了34.59%的CER基线，稳定首token延迟中位数为1.38秒。

    arXiv:2612.03556v1 Announce Type: cross  Abstract: Real-time dysarthric speech recognition is difficult because articulation varies widely across speakers while streaming systems must run under strict CPU latency limits. We present our Track 2 (Streaming ASR) system for the Speech Accessibility Project Challenge 2 (SAPC2). We fine-tuned a 66.1M-parameter causal Zipformer transducer on the SAPC2 training set, supplemented with TORGO recordings and 41,850 synthetic utterances from Qwen and Kokoro TTS. Training used randomized causal chunk sizes, SpecAugment, and acoustic perturbations. We also expanded the vocabulary from 500 to 510 tokens to emit digits directly while keeping the original token IDs intact. For CPU deployment, we exported the model to mixed-precision INT8 ONNX and streamed 100-ms audio chunks through sherpa-onnx. On the official Test1 leaderboard, our greedy model reached 22.18% CER and 31.73% WER, beating the 34.59% CER baseline, with a 1.38 s median stable first-token 
    
[^39]: 一个Token翻转判定：选择性信念修正中超图传播与状态读取的分离

    One Token Flips the Verdict: Hypergraph Propagation and State Readout Dissociate in Selective Belief Revision

    [https://arxiv.org/abs/2612.03544](https://arxiv.org/abs/2612.03544)

    该研究在8B语言模型的选择性信念修正中发现“传播-读取分离”现象：更新中间超图来源可显著提升多跳修正性能，但仅改变一个状态token（部分vs完整）就能使准确率大幅翻转，表明模型的状态读取并非由图结构信息本身决定。

    

    选择性信念修正要求在传播证据变化的同时，保留那些理由依据未发生改变的判断。我们在两个8B语言模型中识别出一种“传播-读取分离”现象。我们提出证据-干预-声明框架，用以在证据变化时追踪每个声明所获得的支持性与反对性覆盖情况。在三个Qwen随机种子上，更新中间超图来源相较于匹配的StaticSource训练，使多跳修正性能在FLDx2-formal上提升9.01分，在EntailmentBank上提升34.34分。然而，将一个图上可恢复的部分端点与其自身配对，会使Qwen的联合准确率从94.94%骤降至11.24%，尽管端点证据保持不变且图残差在位级上完全一致。仅将前序状态token从“部分”改为“完整”，即可将条件性第二状态部分准确率从12.92%提升至82.58%。交叉干预实验分离了token、伴随证据与生成历史的影响；一项预先设定的前瞻性分析……

    arXiv:2612.03544v1 Announce Type: new  Abstract: Selective belief revision requires propagating evidence changes while preserving judgments whose justification remains unchanged. We identify a propagation-readout dissociation in two 8B language models. We introduce Evidence-Intervention-Claim (EIC) to track each claim's supporting and opposing coverage as evidence changes. Updating intermediate hypergraph sources improves multihop revision over matched StaticSource training by 9.01 points on FLDx2-formal and 34.34 on EntailmentBank across three Qwen seeds. Yet pairing a graph-recoverable partial endpoint with itself reduces Qwen's joint accuracy from 94.94% to 11.24%, despite unchanged endpoint evidence and a bitwise-identical graph residual. Changing only the preceding state token from partial to full raises conditional second-state partial accuracy from 12.92% to 82.58%. Crossed interventions separate token, companion-evidence, and generated-history effects; a pre-specified prospecti
    
[^40]: Schema-Mem：面向长期对话知识的结构化动态记忆

    Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge

    [https://arxiv.org/abs/2612.03541](https://arxiv.org/abs/2612.03541)

    提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。

    

    长期对话智能体需要能够从非结构化对话历史中持续获取并维护用户特定知识的记忆系统。现有的LLM记忆方案往往依赖扁平文本存储或粗粒度摘要，存在冗余度高、事实依据薄弱的问题，难以在长期交互中对不断演变的信息进行推理。为解决这一问题，我们提出了Schema-Mem，一个受认知心理学图式理论启发的结构化、可演化的记忆框架，它将对话知识表示为事实级别的图式单元。Schema-Mem通过从每轮对话中提取关键事实、借助混合词汇-语义检索关联相关历史单元，并利用基于LLM的验证机制来精炼记忆以化解冲突并纳入新细节，从而增量式地构建一个相互连通的记忆图。在响应生成阶段，它执行多源检索以提供有事实依据的上下文信息。

    arXiv:2612.03541v1 Announce Type: new  Abstract: Long-term conversational agents require memory systems that continuously acquire and maintain user-specific knowledge from unstructured dialogue histories. Existing LLM memory solutions often rely on flat text storage or coarse summaries, which suffer from redundancy and weak factual grounding, making it difficult to reason over evolving information in long-term interactions. To address this issue, we propose \textit{Schema-Mem}, a structured and evolving memory framework inspired by Schema Theory in cognitive psychology, which represents conversational knowledge as fact-level schema units. Schema-Mem incrementally builds a connected memory graph by extracting key facts from each dialogue turn, linking related historical units through hybrid lexical-semantic search, and refining memory via LLM-based verification to resolve conflicts and incorporate new details. For response generation, it performs multi-source retrieval to provide ground
    
[^41]: 基于引导式说话人嵌入的多方语音活动投影（VAP）

    Guided Speaker Embedding Based Multiparty VAP

    [https://arxiv.org/abs/2612.03513](https://arxiv.org/abs/2612.03513)

    该论文提出gMuVAP方法，通过从混合语音中提取说话人档案作为额外身份标识，并以预测的语音活动迭代更新档案，同时采用标识符丢弃训练策略，解决了多方对话中人脸不可见时话轮转换预测性能急剧下降的问题。

    

    arXiv:2612.03513v1 公告类型：交叉列表。摘要：多方对话中的话轮转换预测对于在真实环境中运行的口语对话系统非常重要。先前的方法——多模态多方语音活动投影（MuVAP）——可以使用单通道混合语音和人脸嵌入来预测任意数量说话人对话中的话轮转换事件。然而，由于该方法仅依赖人脸嵌入来识别说话人，当人脸因遮挡或移出摄像头画面而不可见时，其性能会急剧下降。我们提出基于引导式说话人嵌入的MuVAP（gMuVAP），它使用从混合语音中提取的每个说话人的说话人档案作为人脸嵌入之外的额外身份标识。所提出的方法以自身预测的每个说话人的语音活动为引导，迭代地更新这些说话人档案。此外，我们引入了标识符丢弃（identifier dropout）方法，在训练过程中随机丢弃人脸嵌入和说话人档案，以提高……

    arXiv:2612.03513v1 Announce Type: cross  Abstract: Turn-taking prediction in multi-party conversations is important for spoken dialogue systems operating in the wild. A previous method, Multimodal Multiparty Voice Activity Projection (MuVAP), can predict turn-taking events for conversations with any number of speakers using single-channel mixture speech and face embeddings. However, because it relies only on face embeddings to identify speakers, its performance drops sharply when faces become invisible due to occlusion or movement outside the camera frame. We propose Guided Speaker Embedding-based MuVAP (gMuVAP), which uses each speaker's profile extracted from the mixture as an additional identifier alongside face embeddings. The proposed method iteratively updates these speaker profiles using its own predicted voice activity for each speaker as a guide. Furthermore, we introduce identifier dropout, which randomly drops face embeddings and speaker profiles during training to improve r
    
[^42]: 混合读者模型：为不同读者群体生成注视路径

    Mixture-of-Readers (MoRe): Enabling Scanpath Generation for Different Reader Groups

    [https://arxiv.org/abs/2612.03499](https://arxiv.org/abs/2612.03499)

    提出混合读者模型，能够为不同读者群体生成捕捉群体特有阅读模式的注视路径，克服了以往模型生成过于同质化眼动轨迹的局限。

    

    阅读过程中的眼动构成了丰富的行为信号，反映了实时的认知加工过程。因此，长期以来眼动一直是心理语言学研究中的核心因变量，并且最近还被用于认知增强的语言模型。然而，眼动追踪数据十分稀缺，这促使了针对阅读过程中眼动的深度学习模型的发展。先前的研究表明，这些模型受益于在多个读者群体数据上的训练，部分原因是这增加了训练数据量。然而，先前方法的一个核心局限在于：尽管在异构数据上进行了训练，这些模型生成的注视路径却过于同质化，未能捕捉到群体特有的阅读模式。保留这种群体层面的差异对于心理语言学和自然语言处理研究都十分重要。在本文中，我们提出了混合读者模型（MoRe），这是一种基于混合机制的模型。

    arXiv:2612.03499v1 Announce Type: new  Abstract: Eye movements during reading constitute a rich behavioural signal of moment-to-moment cognitive processing. As such, they have long served as a central dependent variable in psycholinguistic research, and, recently, have been leveraged for cognitively enhancing language models. However, eye-tracking data are scarce, which has motivated the development of deep learning models of eye movements during reading. Previous work has shown that these models benefit from training on multiple reader groups, partly because this increases the amount of training data. A central limitation of previous approaches, however, is that, despite being trained on heterogeneous data, the models generate overly homogeneous scanpaths and fail to capture group-specific reading patterns. Preserving such group-level differences is important for both psycholinguistic and NLP research. In this paper, we introduce Mixture-of-Readers (MoRe), a model based on a mixture-o
    
[^43]: Nuqta OCR：能够忠实保留发音符号（Tashkeel）的开源阿拉伯语文档OCR视觉语言模型

    Nuqta OCR: Open Vision-Language Models for Arabic Document OCR with Faithful Diacritics (Tashkeel)

    [https://arxiv.org/abs/2612.03484](https://arxiv.org/abs/2612.03484)

    Nuqta OCR发布了两个开源视觉语言OCR模型（0.89B和4.75B参数），能将阿拉伯语文档忠实转换为文本并极少错误地保留发音符号（tashkeel），在KITAB-Bench和Misraj-DocOCR上超越已发布最佳系统，且小模型可在手机上完全离线运行。

    

    我们提出了Nuqta OCR，这是两个用于阿拉伯语文档OCR的开源权重视觉语言模型，参数量分别为0.89B和4.75B。两者都能将书籍、扫描件、照片、表格、身份证件和护照转换为纯文本或带HTML表格的Markdown格式，并且都能忠实复制页面上印刷的发音符号（塔什基尔）而极少自行添加：在留出测试页面上，每100个字母仅虚构0.08和0.16个符号。在KITAB-Bench基准上，4.75B模型达到0.111的宏平均字符错误率，优于已发布最佳系统的0.13；0.89B模型也以0.132与该系统持平。在Misraj-DocOCR基准上，4.75B模型达到MARS 81.0，而已发布最佳系统为77.8；0.89B模型得分76.3，并且可以在手机上完全离线运行。五个步骤被证明有实测效果：在干净数据上进行带退火的标签审计、反事实孪生样本（同一文本以不同符号或无符号渲染）、针对循环错误的强化学习——在贪心解码开始重复时对推理路径进行分支……（摘要在此处截断）

    arXiv:2612.03484v1 Announce Type: cross  Abstract: We present Nuqta OCR, two open-weights vision-language models for Arabic document OCR, at 0.89B and 4.75B parameters. Both read books, scans, photos, tables, IDs and passports into plain text or Markdown with HTML tables, and both copy the diacritics (tashkeel) printed on the page and rarely add any: 0.08 and 0.16 invented marks per 100 letters on held-out pages. On KITAB-Bench the 4.75B model reaches a macro character error rate of 0.111, against 0.13 for the best published system, and the 0.89B model is level with that system at 0.132. On Misraj-DocOCR the 4.75B model reaches MARS 81.0 against 77.8 for the best published system; the 0.89B model scores 76.3 and runs fully offline on a phone. Five steps have a measured effect: label audits with annealing on clean data, counterfactual twins (the same text rendered with different or no marks), loop-targeted reinforcement learning that branches rollouts where a greedy reading starts to re
    
[^44]: 更少的词元并不足够：一种带有受保护字母单元的天城文分词器及其在模型层面的检验

    Fewer Tokens Are Not Enough: A Devanagari Tokenizer with Protected Letter Units, Tested at the Model Level

    [https://arxiv.org/abs/2612.03368](https://arxiv.org/abs/2612.03368)

    该研究提出保护高频天城文字母单元的无损字节级 BPE 分词器 Ancoda，其在天城文上达到最少的每词词元数，但模型层面实验表明“每词词元数”这一常用压缩指标并不能预测语言模型的质量。

    

    分词器通常以所需词元数量少为评判标准。我们检验了这一指标能否预测天城文语言的模型质量。我们构建了 Ancoda，一种无损的字节级 BPE 分词器，它在普通的合并表中保持高频天城文字母单元不被拆分。在四个词表规模等级中，与我们比较的 20 个分词器相比，它在天城文文本上每词所需的词元数最少，尽管在 32k 至 128k 规模下它在英文上表现不佳。随后，我们在预先注册的决策规则下训练了 5900 万参数的语言模型，这些模型之间仅分词器不同，每种设置各训练三个随机种子。我们的主要发现是：测试文本上每词词元数这一常用指标并不能预测模型质量。一个仅针对尼泊尔语的分词器所需的尼泊尔语词元少 6%，但 Ancoda 的模型每字节比特数却低 4%。一个与 Ancoda 使用相同文本训练的普通 BPE 分词器虽然需要更多尼泊尔语词元，却能给出同样好的模型。而 Ancoda 相对于两个 Yak 分词器在留出集上的微小优势……（摘要原文在此处截断）

    arXiv:2612.03368v1 Announce Type: cross  Abstract: Tokenizers are usually judged by how few tokens they need. We test whether that predicts model quality for Devanagari languages. We build Ancoda, a lossless byte-level BPE tokenizer that keeps frequent Devanagari letter units intact inside an ordinary merge table. In each of four vocabulary-size classes it needs the fewest tokens per word on Devanagari text of the 20 tokenizers we compare, though it loses English at 32k to 128k. We then train 59M-parameter language models that differ only in the tokenizer, three seeds each, under a pre-registered decision rule. Our main finding is that tokens per word on test text, the usual measure, did not predict model quality. A Nepali-only tokenizer needs 6% fewer Nepali tokens, yet Ancoda's model has 4% lower bits per byte. A plain BPE tokenizer trained on the same text as Ancoda needs more Nepali tokens, yet gives an equally good model. And Ancoda's small lead over two Yak tokenizers on held-out
    
[^45]: RLEF：面向大语言模型驱动的工业检索的生态系统反馈强化学习

    RLEF: Reinforcement Learning from Ecosystem Feedback for LLM-Powered Industrial Retrieval

    [https://arxiv.org/abs/2612.03359](https://arxiv.org/abs/2612.03359)

    该论文提出RLEF方法，将稀疏的归因转化信号与闭环外互动结合并转化为基于排名的奖励，用强化学习后训练LLM内容生成器，使其生成的内容与工业推荐系统的实际检索效果对齐。

    

    工业推荐系统越来越多地使用大语言模型（LLM）生成的内容作为输入，但内容生成器目前主要采用语言层面的训练目标，忽略了其生成内容在检索中所产生的实际效果。归因转化数据似乎可以提供缺失的监督信号，但每次转化仅反映一次特定的交互，由此产生的信号稀疏，且无法在更广泛的候选集上泛化。我们提出了生态系统反馈强化学习，该方法将归因转化与合格的闭环外互动相结合，并将其转化为服务候选索引上的基于排名的奖励。在某大型平台的移动应用广告业务中，我们使用冻结的生产编码器和线上服务时的候选索引对在线策略采样进行评分，以此对LLM生成器进行后训练，奖励那些将反馈目标排在困难负样本竞争者之前的内容生成。在五次独立的离线实验中，RLEF提升了……

    arXiv:2612.03359v1 Announce Type: new  Abstract: Industrial recommendation systems increasingly use LLM-generated content as input, but the generators are still trained primarily with language-level objectives that ignore the retrieval outcomes their content induces. Attributed conversions appear to provide the missing supervision, but each conversion reflects a specific interaction. The resulting signal is sparse and does not generalize across the broader candidate set. We propose Reinforcement Learning from Ecosystem Feedback (RLEF), which combines attributed conversions with qualified off-loop engagement and turns them into a rank-based reward over the serving candidate index. For mobile app advertising on a major platform, we post-train an LLM generator with on-policy rollouts scored by the frozen production encoder and serving-time candidate index, rewarding profiles that rank feedback targets ahead of hard-negative competitors. Across five independent offline runs, RLEF improves 
    
[^46]: 注视并非落地：更精准的注意力定位并不能确保视觉语言模型表现出真正的落地行为

    Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior

    [https://arxiv.org/abs/2612.03353](https://arxiv.org/abs/2612.03353)

    该论文通过受控后训练实验证明，将LLaVA-1.5-7B的注意力定位质量提升多达12倍并不能带来落地敏感基准上的性能改善，表明注意力图并不能可靠反映视觉语言模型对视觉证据的真实利用。

    

    注意力图被广泛用作衡量视觉语言模型（VLM）视觉落地（visual grounding）能力的指标，但目前尚不清楚定位更精准的注意力是否对应于对视觉证据的更好利用。我们探究了改进注意力定位本身是否能够提升视觉落地能力，方法是对LLaVA-1.5-7B实施一种受控的后训练干预：引入一个辅助目标，利用密集的落地标注对文本到图像的注意力进行监督，同时保持训练的其余部分完全不变。该目标使模型在被引用物体上的机会归一化注意力质量相比基础模型提升高达12倍，在其他互补的定位指标上也取得了同样显著的提升，而设置匹配的仅微调对照组的表现仍接近基础模型。然而，在一系列广泛的落地敏感基准测试中，经过对齐的模型相比该对照组并未表现出一致的性能提升。类似地，将注意力引导向错误区域会使其偏离……

    arXiv:2612.03353v1 Announce Type: cross  Abstract: Attention maps are widely used as indicators of visual grounding in vision-language models (VLMs), but it remains unclear whether better-localized attention corresponds to better use of visual evidence. We ask whether improving attention localization itself improves visual grounding, using a controlled post-training intervention on LLaVA-1.5-7B: an auxiliary objective that supervises text-to-image attention with dense grounding annotations, while the rest of training is held fixed. The objective increases chance-normalized attention mass on referenced objects by up to $12\times$ over the base model, with similarly large gains in complementary localization metrics, whereas a matched fine-tuning-only control remains near the base model. However, across a wide set of grounding-sensitive benchmarks, the aligned models show no consistent performance improvement over this control. Similarly, steering attention toward wrong regions moves it o
    
[^47]: ProgramGen：面向长时程编码智能体的可扩展环境构建

    ProgramGen: Scalable Environment Construction for Long-Horizon Coding Agents

    [https://arxiv.org/abs/2612.03336](https://arxiv.org/abs/2612.03336)

    ProgramGen是一个可扩展且高效的流水线，能够将真实代码仓库转化为具备真实项目复杂度、可运行且评估可靠的环境，让编码智能体通过“按规格正向实现”和“不看源码逆向重实现”两类任务学习长时程开发，并通过仅重新生成验证失败的部分来控制成本。

    

    编码智能体正在从修复issue级别的任务转向长时程开发，但具备真实项目复杂度、明确目标、可运行工作空间和可靠评估的训练环境仍然稀缺。我们提出了ProgramGen，一个可扩展且高效的流水线，能够将真实代码仓库转化为这样的环境，使编码智能体在其中学习正向与逆向工程。在正向模式下，智能体根据规格说明实现一个代码仓库，并由仓库自带的测试对结果进行评分；在逆向模式下，智能体在看不到源代码的情况下重新实现一个参考程序，并由该流水线生成的测试对结果进行评分。ProgramGen通过三个步骤构建这两种模式的任务：构建仓库、生成任务和验证结果。为保持低成本，ProgramGen只重新生成验证失败的任务部分，并使用基于规则的程序来安装依赖、提取接口和运行检查。

    arXiv:2612.03336v1 Announce Type: cross  Abstract: Coding agents are moving from issue-level fixes to long-horizon development, but training environments with real-project complexity, clear goals, runnable workspaces, and reliable evaluation remain scarce. We introduce ProgramGen, a scalable and efficient pipeline that turns real repositories into such environments, where coding agents learn forward and reverse engineering. In forward mode, the agent implements a repository from a specification, and the repository tests grade the result. In reverse mode, the agent reimplements a reference program without seeing the source code, and tests generated by the proposed pipeline grade the result. ProgramGen constructs both modes in three steps: building the repository, generating the task, and validating the result. To keep the cost low, ProgramGen regenerates only the parts of a task that fail validation and uses rule-based programs to install dependencies, extract interfaces, and run the ch
    
[^48]: 面向上下文受限知识图谱问答的耦合激活流与次模路径选择

    Coupled Activation Flow and Submodular Path Selection for Context-Bounded Knowledge Graph Question Answering

    [https://arxiv.org/abs/2612.03321](https://arxiv.org/abs/2612.03321)

    提出单步免训练框架CAF-GMKR，通过耦合激活流与次模路径选择，在上下文受限的本地中小型语言模型上以更少token和更快速度实现精确的多跳知识图谱检索。

    

    日益增长的数据隐私与治理需求，正促使各机构越来越多地选择自主部署语言模型，而非将敏感查询和专有知识图谱（KG）传输给外部云服务；在实际硬件与服务成本约束下，本地部署的8B-27B中小型语言模型（SLMs）提供了经济的选择，但需在严格的上下文内存限制下运行。然而，现有的知识图谱检索方法存在遍历速度慢、需要复杂的微调或多智能体部署、以及大量提示词token消耗导致推理延迟膨胀等问题，由此引出一个核心假设：能否以更少的token、更快的速度和更简单的免训练部署实现精确的多跳知识图谱检索？为验证该假设，我们提出了耦合激活流门控记忆知识检索（CAF-GMKR），这是一个单步、免训练的框架，它将唯一谓词混合先验与一跳复合（摘要在此处截断）

    arXiv:2612.03321v1 Announce Type: new  Abstract: Growing data-privacy and governance demands increasingly compel institutions to self-host language models rather than transmitting sensitive queries and proprietary knowledge graphs (KGs) to external cloud services; under practical hardware and serving-cost constraints, locally deployed 8B-27B small-to-medium language models (SLMs) offer economical choices yet operate under tight context-memory limits. However, existing KG retrieval methods suffer from slow traversal speed, complex fine-tuning or multi-agent deployment, and heavy prompt token consumption that inflates inference latency, raising a central hypothesis: can accurate multi-hop KG retrieval be achieved with fewer tokens, faster speed, and simpler training-free deployment? To test this hypothesis, we propose Coupled Activation-Flow Gated Memory Knowledge Retrieval (CAF-GMKR), a single-step, training-free framework that couples unique-predicate hybrid priors and one-hop compound
    
[^49]: 超越可解码性：用于审计冻结多模态决策的 Visual-JEV

    Beyond Decodability: Visual-JEV for Auditing Frozen Multimodal Decisions

    [https://arxiv.org/abs/2612.03252](https://arxiv.org/abs/2612.03252)

    Visual-JEV 通过可训练接口将外部视觉编码器表示迁移进冻结的多模态决策模型，无需自回归解码即可生成候选决策，在四种编码器上实现平均 40.31% 的相对准确率提升和 11.61 倍的端到端延迟加速，从而支持对冻结多模态决策的审计。

    

    Visual-JEV 是一个将外部视觉表示迁移到冻结决策模型中并审计其判断结果的框架。一个可训练的接口将编码器特征映射到 Open-JEV 接收器的图像槽位中，同时保留其骨干网络、LoRA 和候选评分头。这种设计能够兼容不同的视觉编码器，并且无需自回归答案解码即可产生候选决策。为评估可迁移性，我们结合了完整划分基准、固定权重的空间干预、验证控制的探针以及改变标签的图像对。在多个视觉问答基准上的对比实验表明，四种编码器相对于其原始模型输出平均相对准确率提升了 40.31%。在完整的匹配时序基准上，Visual-JEV 相比显式推理生成在平均端到端延迟上实现了 11.61 倍的加速。受控实验进一步（摘要在此处被截断）……

    arXiv:2612.03252v1 Announce Type: cross  Abstract: Visual-JEV is a framework for transferring external visual representations into frozen decision models and auditing the resulting judgments. A trainable interface maps encoder features into the image slots of an Open-JEV receiver while preserving its backbone, LoRA, and candidate-scoring head. This design accommodates different visual encoders and produces candidate decisions without autoregressive answer decoding. To evaluate transferability, we combine complete-split benchmarks with fixed-weight spatial interventions, validation-controlled probes, and label-changing image pairs. Comparative experiments on multiple visual question-answering benchmarks demonstrate an average relative accuracy improvement of 40.31% across four encoders over their original models' outputs. On the full matched timing benchmark, Visual-JEV achieves an 11.61X speedup in mean end-to-end latency over explicit rationale generation. Controlled experiments furth
    
[^50]: SHEMA：通过时间深度前缀让冻结的语音大语言模型学会“聆听”

    SHEMA: Learning to Listen with Temporal-Depth Prefixes for Frozen SpeechLLMs

    [https://arxiv.org/abs/2612.03229](https://arxiv.org/abs/2612.03229)

    SHEMA提出一种以聆听为中心的适配框架，仅通过训练轻量级的时间深度条件化前缀生成器来引导中间语音表示，在语音编码器和LLM解码器完全冻结的情况下实现优于编码器LoRA、媲美LLM端LoRA的性能，证明“引导语音模型如何聆听”比“修改其推理方式”更有效。

    

    现有的SpeechLLM适配方法主要聚焦于提升语言模型的推理能力，而在很大程度上忽视了流式输入语音在传输过程中的表示方式。我们提出SHEMA，一个以“聆听”为中心的框架，通过时间深度条件化的前缀来引导中间语音表示。一个轻量级的前缀生成器仅使用下游响应监督进行训练，同时保持语音编码器和LLM解码器均处于冻结状态。在两个SpeechLLM骨干网络和三个任务上，SHEMA始终优于参数量匹配的编码器端LoRA，同时在若干设置中取得了与LLM端LoRA相当的性能。表示分析揭示了多维度的扰动，这些扰动在冻结的LLM解码器中仍可被区分。推理时的干预实验进一步证实了它们的功能重要性，突出了引导SpeechLLM如何“聆听”而非修改其如何“推理”的有效性。

    arXiv:2612.03229v1 Announce Type: new  Abstract: Existing SpeechLLM adaptation methods primarily focus on improving language model reasoning, while largely overlooking how incoming speech is represented during streaming. We propose SHEMA, a listening-centric framework that steers intermediate speech representations through temporal-depth-conditioned prefixes. A lightweight prefix generator is trained solely with downstream response supervision, keeping both the speech encoder and LLM decoder frozen. Across two SpeechLLM backbones and three tasks, SHEMA consistently outperforms parameter-matched encoder LoRA, while achieving competitive performance with LLM-side LoRA in several settings. Representation analyses reveal multidimensional perturbations that remain distinguishable through the frozen LLM decoder. Inference-time interventions further confirm their functional importance, highlighting the effectiveness of steering how SpeechLLMs listen rather than modifying how they reason.
    
[^51]: VALIGN：一个从语料库到行为的多语言大语言模型价值回应预测框架

    VALIGN: A Corpus-to-Behavior Framework for Predicting Multilingual LLM Value Responses

    [https://arxiv.org/abs/2612.03227](https://arxiv.org/abs/2612.03227)

    VALIGN框架通过全语料库分析估计问题条件下的语料库立场，首次证明了预训练语料库的立场分布能有效预测多语言大语言模型的价值回应，其预测力超越问题文本与共识先验，且随模型规模增强。

    

    价值基准测量模型输出，但很少将其与预训练证据联系起来。我们提出了VALIGN框架，通过全语料库词汇计数、水库采样、立场判断和多语言汇总来估计以问题为条件的语料库立场。将六个BLOOM检查点与ROOTS语料库配对，我们证明所测量的语料库立场能够超越问题文本本身预测模型回应分布，将交叉拟合的R²从0.389提升至0.619；同时超越了从三个大语言模型中引出的共识先验，在两者基础上额外增加ΔR²=0.079。汇总的语料库-回应相关性也随模型规模从0.602上升至0.688。在Pythia-410M上的受控干预实验产生了2.378的对数几率匹配双重差分值，反向平衡器如预测般发生翻转。人类评估、跨提供商审计和问题改写审计均保持了这一关联。然而，交叉语料库的预测效果几乎与匹配语料库相当，且两个语料库本身已存在较高的一致性。

    arXiv:2612.03227v1 Announce Type: cross  Abstract: Value benchmarks measure outputs but rarely connect them to pretraining evidence. We introduce VALIGN, a framework that estimates question-conditioned corpus stance through full-corpus lexical counting, reservoir sampling, stance judgment, and multilingual pooling. Pairing six BLOOM checkpoints with ROOTS, we show that measured corpus stance predicts model response distributions beyond question text, raising cross-fitted $R^2$ from 0.389 to 0.619, and beyond a consensus prior elicited from three LLMs, adding $\Delta R^2=0.079$ over both. The pooled corpus-response correlation also rises from 0.602 to 0.688 with scale. A controlled Pythia-410M intervention yields a 2.378 log-odds matched difference-in-differences, and reverse balancers flip as predicted. Human, cross-provider, and question-rewrite audits preserve the association. Crossed corpora, however, predict nearly as well as matched corpora, and the two corpora already agree at 0.
    
[^52]: 看见了却被否决：多模态LLM评判器为何漏判视觉错误以及如何修复

    Seen but Overruled: Why Multimodal LLM Judges Miss Visual Errors and What Repairs Them

    [https://arxiv.org/abs/2612.03224](https://arxiv.org/abs/2612.03224)

    该论文提出CrossExam基准（5,713个图像-回答四元组），发现多模态LLM评判器并非看不见图像矛盾——其内部隐藏状态可被线性解码出正确的视觉证据、且激活修补可追溯图像对判定的影响——而是这些正确证据被对流畅回答的偏好压倒，导致37-84%的误判率。

    

    多模态大语言模型（LLM）评判器负责为模型输出打分并提供训练奖励，但它们常常奖励那些与图像相矛盾的流畅回答。这样的评判器究竟是对矛盾视而不见，还是明明看见了却仍然给出相反的判定？我们分三步回答这一问题。测量：提出CrossExam基准，包含5,713个四元组，将两张成对图像与两个回答交叉组合，每个回答恰好只对其中一张图像成立，因此正确的判定必须依据图像，而评判器的分数可分解为视觉证据与对某一回答的偏好；十一个开源评判器和四个通过API访问的闭源评判器各自误判了37-84%的四元组，且在大多数误判中，视觉证据的方向是正确的，但偏好与之相当甚至压过了证据。解释：在每个开源评判器中，对隐藏状态的线性读取对四元组的排序正确率均高于评判器自身的判定，高出6到41个百分点；激活修补（activation patching）将图像信息追溯至判定过程：声明词元在中间层读取图像……（原文摘要在此处截断）

    arXiv:2612.03224v1 Announce Type: cross  Abstract: Multimodal LLM judges score model outputs and supply training rewards, yet they often reward fluent responses that contradict the image. Is such a judge blind to the contradiction, or does it see it and rule against it anyway? We answer in three steps. Measure: CrossExam, 5,713 quadruples, crosses two paired images with two responses, each true of exactly one image, so that a correct verdict must follow the image and a judge's scores split into visual evidence and a preference for one response; eleven open judges and four closed judges behind APIs each misjudge 37-84% of the quadruples, and in most of these the evidence has the right sign but a preference matches or outweighs it. Explain: in every open judge a linear read-out of the hidden state ranks the quadruples correctly more often than the judge's own verdict, by 6 to 41 points, and activation patching traces the image to the verdict: the claim tokens read it at mid-depth, ten at
    
[^53]: DoG：通过事后轨迹重构嗅探LLM智能体中的过度自信

    DoG: Sniffing Out Overconfidence in LLM Agents via Post-hoc Trajectory Restructuring

    [https://arxiv.org/abs/2612.03206](https://arxiv.org/abs/2612.03206)

    提出DoG方法，通过将LLM智能体的线性执行轨迹事后重构为有向无环图（DAG），显式建模推理步骤与工具输出之间的逻辑依赖关系，从而更准确地估计智能体置信度并有效缓解其过度自信问题。

    

    大型语言模型（LLM）智能体的过度自信问题对其在复杂、高风险任务中的可靠部署构成了重大挑战。当前的置信度估计方法主要将智能体的执行过程视为扁平的、按时间排序的序列。这种过度简化从根本上无法捕捉智能体推理中固有的复杂逻辑依赖、分支路径、错误传播和工具交互。为解决这一问题，我们提出了DAG of Grounds（DoG），这是一种通过事后轨迹重构进行智能体置信度估计的新方法。通过将线性轨迹转换为有向无环图（DAG），DoG显式地将智能体最终答案的依据映射到其中间推理步骤和工具输出上。我们在三个涉及长程推理和迭代工具使用的基准（GAIA、GPQA和HLE）上对DoG进行了评估。实验表明，DoG优于为通用LLM输出设计的现有校准方法。

    arXiv:2612.03206v1 Announce Type: new  Abstract: The overconfidence of Large Language Model (LLM) agents poses a critical challenge to their reliable deployment for complex, high-stakes tasks. Current confidence estimation methods predominantly treat agent execution as a flat, time-ordered sequence. This oversimplification fundamentally fails to capture the complex logical dependencies, branching paths, error propagation, and tool interactions inherent in agentic reasoning. To address this, we introduce DAG of Grounds (DoG), a novel method for agent confidence estimation via post-hoc trajectory restructuring. By transforming linear trajectories into Directed Acyclic Graphs (DAGs), DoG explicitly maps the grounding of an agent's final answer to its intermediate reasoning steps and tool outputs. We evaluate DoG on three benchmarks (GAIA, GPQA, and HLE), which involve long-horizon reasoning and iterative tool use. DoG outperforms existing calibration methods designed for general LLM outpu
    
[^54]: 基于眼动追踪的阅读理解预测中读者级与题目级响应信息的成对评估

    Paired Evaluation of Reader- and Question-Level Response Information for Eye-Tracking-Based Reading-Comprehension Prediction

    [https://arxiv.org/abs/2612.03188](https://arxiv.org/abs/2612.03188)

    该论文提出成对评估协议，发现题目级响应信息的增益在加入区分性输入后缩减至0.3–0.5个AUROC百分点，而读者级信息在OneStop数据集上保持约6个百分点的稳健增益，因此主张将当前试验性能与利用其他响应信息增强的性能分开报告。

    

    arXiv:2612.03188v1 公告类型：交叉发表 摘要：基于眼动追踪的阅读理解预测的评估方案在所保留的读者和文本方面存在差异，在训练中是否包含同一读者其他响应或同一问题其他响应的正确性标签方面也有所不同。因此，报告的性能可能同时反映当前试验的输入和来自其他响应的信息。我们采用成对比较方法，在保持基础预测器和测试观测固定不变的情况下，加入交叉拟合的读者级或题目级校正。在OneStop和SB-SAT数据集上，加入能够区分问题的输入后，较大的题目级增益降至0.3和0.5个AUROC百分点。OneStop的读者级增益在各种表示方式下保持约六个AUROC百分点。在序贯评估中，较早的响应提升了总体AUROC，但未能提升读者内的排名。这些差异表明应当将当前试验的性能与借助其他响应信息增强的性能分开报告。

    arXiv:2612.03188v1 Announce Type: cross  Abstract: Evaluation protocols for eye-tracking-based reading-comprehension prediction differ in which readers and texts are heldout.They also differ in whether training contains correctness labels from other responses by the same reader or to the same question. Reported performance can therefore reflect both current-trial inputs and information from other responses. We use paired comparisons that hold the base predictor and test observations fixed while adding cross-fitted reader or question corrections. On OneStop and SB-SAT, large question-level gains fall to 0.3 and 0.5 AUROC percentage points after inputs that distinguish questions are added. The OneStop reader-level gain remains about six AUROC percentage points across representations. In a prequential evaluation, earlier responses improve pooled AUROC but not within-reader ranking. These differences support reporting current-trial performance separately from performance augmented with oth
    
[^55]: UI-Redline-bench：基于红线指令的Web UI代码修改基准测试

    UI-Redline-bench: A Benchmark for Web UI Code Modification based on Redline Instructions

    [https://arxiv.org/abs/2612.03171](https://arxiv.org/abs/2612.03171)

    该论文提出了首个基于截图上人工绘制红线标注（而非自然语言指令）来评估视觉语言模型执行Web UI代码修改能力的基准测试UI-Redline-bench，实验表明现有模型在解读此类视觉标记方面仍存在显著困难。

    

    尽管人类在协作工作中经常使用简单草图等非语言视觉标记，但对这些标记的解读仍然是视觉语言模型（VLM）面临的一项关键挑战。为了系统地评估这一能力，我们聚焦于Web UI开发中的“红线”流程，将其作为一个实际场景——在这种场景下，此类直观的标记对于传达难以用语言表述的意图至关重要。据此，我们提出了一项由截图上的视觉指令驱动的新型代码修改任务，并引入了一个新的基准测试UI-Redline-bench。与主要依赖自然语言指令的现有基准测试不同，我们的基准测试独特地挑战模型直接以人工绘制的视觉标注作为输入进行处理，紧密贴合现实世界中的设计评审实践。使用主流VLM进行的评估实验表明，当前模型在恰当解读这些视觉标记方面仍面临重大障碍。特别是……

    arXiv:2612.03171v1 Announce Type: new  Abstract: While humans frequently use non-linguistic visual marks such as simple sketches in collaborative work, interpreting these marks remains a crucial challenge for Vision-Language Models (VLMs). To systematically evaluate this capability, we focus on the Web UI development "redline" process as a practical scenario where such intuitive marks are essential for conveying intent that is difficult to verbalize. Accordingly, we propose a novel code modification task driven by visual instructions on screenshots and introduce a new benchmark UI-Redline-bench. Unlike existing benchmarks that primarily rely on natural language instructions, our benchmark uniquely challenges models to process human-crafted visual annotations directly as input, closely mirroring real-world design review practices. Evaluation experiments using major VLMs reveal that current models still face significant hurdles in appropriately interpreting these visual marks. In particu
    
[^56]: 思考需要遗忘：量子语言模型却无法承受遗忘

    Thinking Needs Forgetting: A Quantum Language Model Cannot Afford To

    [https://arxiv.org/abs/2612.03170](https://arxiv.org/abs/2612.03170)

    该论文将维格纳朋友思想实验具体化，把作为“朋友”的语言模型的推理建模为可逆量子计算，发现其两个测量结果分支会在数万亿个辅助量子比特上留下互不相同的记录，干涉可见度随记录不同的量子比特数呈指数衰减，因此恢复分支间干涉需要相干控制海量量子比特——保持全局相干的量子语言模型无法承受“遗忘”所需的代价。

    

    埃弗雷特的多世界诠释描述了在全局相干量子态中持有确定测量记录的观察者。维格纳的朋友思想实验则追问：外部观察者需要满足什么条件，才能揭示这些分支之间的干涉。我们通过以下方式使这一问题变得具体：将“朋友”设定为一个对其自身测量结果进行推理的语言模型，并将她的推断表示为可逆的量子计算。对于70亿和270亿参数的Qwen模型，我们所研究的实现在两个结果分支中于数万亿个辅助量子比特上留下了互不相同的记录。要恢复干涉，需要对这些量子比特进行相干控制。如果每个未受保护的量子比特独立弛豫，干涉可见度将随记录不同的量子比特数量呈指数衰减。若要让270亿参数模型的记录保持一小时不变、同时维持90%的理想可见度，量子比特的弛豫时间需要约26 b（原文在此处截断）。

    arXiv:2612.03170v1 Announce Type: cross  Abstract: Everett's many-worlds interpretation describes observers with definite measurement records within a globally coherent quantum state. Wigner's friend asks what it would take for an outside observer to reveal interference between such branches. We make the question concrete by taking the friend to be a language model, which reasons about her measurement, and by representing her inference as a reversible quantum computation. For the 7- and 27-billion-parameter Qwen models, the implementations we study leave different records on trillions of auxiliary qubits in the two outcome branches. Recovering interference requires coherent control of these qubits. If each unprotected qubit relaxes independently, the interference visibility falls exponentially with the number of qubits whose records differ. Holding the 27B model's record unchanged for one hour while keeping 90% of the ideal visibility would require a qubit relaxation time of about 26 b
    
[^57]: 面向大语言模型的模型内在推理电路蒸馏

    Distilling Model-Inherent Reasoning Circuit for Large Language Models

    [https://arxiv.org/abs/2612.03091](https://arxiv.org/abs/2612.03091)

    提出推理电路蒸馏方法，通过识别教师与学生模型内在的Transformer推理电路并对齐其衰减引发的logit变化，显式迁移教师模型的推理能力，克服了传统知识蒸馏仅匹配输出分布而忽略内部推理机制的缺陷。

    

    知识蒸馏通过教师模型与学生模型输出分布的对齐，被广泛用于压缩大语言模型。然而，仅进行输出匹配无法显式刻画反映教师模型推理能力的内部计算过程，而直接对齐配对Transformer组件的表示又有可能破坏学生模型固有的推理模式。为解决这些局限性，我们提出了模型内在推理电路蒸馏。RCD将模型内在的推理模式刻画为由Transformer边构成的关键电路，并利用带积分梯度的边归因修补方法为每个模型分别识别出相应电路。随后，为迁移教师的推理能力，RCD通过匹配电路衰减所引起的logit变化，来对齐两个电路的预测效果。在理论上，我们建立了保证……

    arXiv:2612.03091v1 Announce Type: new  Abstract: Knowledge Distillation (KD) is widely adopted to compress Large Language Models (LLMs) by aligning the output distributions of teacher model and student model. However, output matching alone does not explicitly characterize the internal computations reflecting the teacher's reasoning capability, and directly aligning the representations of paired Transformer components risks disrupting the student's intrinsic reasoning pattern. To address these limitations, we propose model-inherent Reasoning Circuit Distillation (RCD). RCD characterizes model-inherent reasoning patterns as critical circuits formed by Transformer edges, with a separate circuit identified for each model using Edge Attribution Patching with Integrated Gradients. Subsequently, to transfer the teacher's reasoning capability, RCD aligns the predictive effects of both circuits by matching the logit variations induced by circuit attenuation. Theoretically, we establish guarante
    
[^58]: 跨生成过程的语言知识蒸馏

    Distilling Language Knowledge Across Generative Processes

    [https://arxiv.org/abs/2612.03006](https://arxiv.org/abs/2612.03006)

    提出CrossDLM框架，利用AR教师的序列级评分在后文语境中评估候选词元，弥合自回归与扩散两种生成过程之间的不匹配，为扩散语言模型的双向重建提供监督。

    

    扩散语言模型能够实现并行文本生成。先前的研究表明，从预训练的自回归（AR）模型进行蒸馏是获得强大语言能力的一条有前景的途径。然而，先前工作中使用的因果前缀监督并未充分考虑两种生成过程之间的不匹配：AR教师模型从左侧前缀进行预测，而扩散学生模型则利用两侧已观测的上下文来重建缺失文本。为解决这一不匹配，我们提出了CrossDLM，一个跨这些生成过程蒸馏语言知识的框架。CrossDLM利用教师模型的序列级评分，在后文语境中评估候选词元，为双向重建提供监督。这种监督在纳入可见证据的同时，还考虑了未确定内容中的不确定性。通过在候选词元之间共享教师模型的计算并进行聚合……（原文在此处截断）

    arXiv:2612.03006v1 Announce Type: new  Abstract: Diffusion language models enable parallel text generation. Prior work has shown that distillation from pretrained autoregressive (AR) models offers a promising route to acquiring strong language capabilities. However, the causal-prefix supervision used in prior work does not fully account for the mismatch between the two generation processes: an AR teacher predicts from a left prefix, while a diffusion student reconstructs missing text using observed context on both sides. To address this mismatch, we introduce CrossDLM, a framework for distilling language knowledge across these generative processes. CrossDLM uses the teacher's sequence-level scores to evaluate candidate tokens in the context of subsequent text, providing supervision for bidirectional reconstruction. This supervision incorporates visible evidence while accounting for uncertainty in unresolved content. Shared teacher computation across token alternatives and aggregation o
    
[^59]: UnCommit：通过“遗忘过度承诺”减少大语言模型的幻觉

    UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models

    [https://arxiv.org/abs/2612.03002](https://arxiv.org/abs/2612.03002)

    本文提出 UnCommit 训练后框架，首次将大模型“过度承诺”——即便数据无误仍倾向生成看似合理但无依据答案的行为倾向——作为一种可抑制的行为，通过估计低维表示子空间将其与正常回答和指令遵循区分开，从而有效减少幻觉。

    

    大语言模型经常产生幻觉，生成流畅但错误的答案，而不是承认自身的不确定性。大量先前的工作通过提升模型能力与事实依据、引入外部证据以及鼓励模型在不确定时拒答来缓解这一问题。然而尽管有这些努力，最近的研究表明，即使在无错误训练数据和明确拒答示例的情况下，模型在常见的训练与评估实践中仍保留一种持续生成看似合理但缺乏依据的续写的倾向。我们将这种倾向称为“过度承诺”。我们提出了 UnCommit，这是一个训练后框架，它将过度承诺视为一种需要被抑制的行为倾向，从而减少幻觉答案。UnCommit 估计出一个低维表示子空间，在该子空间中，过度承诺能够与正常的回答和一般的指令遵循行为区分开来……

    arXiv:2612.03002v1 Announce Type: cross  Abstract: Large language models often hallucinate, producing fluent yet incorrect answers rather than acknowledging uncertainty. A large body of prior work mitigates this problem by improving model capability and factual grounding, incorporating external evidence, and encouraging abstention under uncertainty. Despite these efforts, recent research suggests that, even with error-free training data and explicit abstention examples, models retain a persistent tendency to generate plausible but unsupported continuations under common training and evaluation practices. We call this tendency overcommitment. We propose Unlearning Overcommitment (UnCommit), a post-training framework that treats overcommitment as a behavioural tendency to be suppressed, thereby reducing hallucinated answers. UnCommit estimates a low-dimensional representation subspace in which overcommitment is distinguishable from legitimate answering and general instruction-following, t
    
[^60]: 边推理边引导：面向数学推理的经验驱动流式引导

    Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning

    [https://arxiv.org/abs/2612.02997](https://arxiv.org/abs/2612.02997)

    提出了无需更新模型参数的流式引导框架E2SG，通过积累过去解答与纠错经验，在推理过程中实时识别易错步骤并提示求解器自查，从而提升多步数学推理的可靠性。

    

    在多步数学推理中，每一步都建立在之前的步骤之上。早期的错误可能会延续到后续步骤并不断累积，直到推理最终失败。实现可靠推理的一个重要问题是如何利用过去的纠错经验来识别容易出错的步骤，并决定何时提示模型在继续之前检查自己的工作。我们提出了E2SG（Experience to Streaming Guidance，经验到流式引导），一个流式引导框架，它利用过去的解答与纠错经验来识别常见的错误来源以及检查和修正推理的方法。当求解器智能体到达一个过去曾引发问题的步骤时，引导智能体可以基于当前已有的推理过程，提示求解器在继续之前检查该步骤。当答案完成后，系统会对答案进行验证，如有必要则进行修正，并利用完整的记录来更新其经验库。整个过程无需更新模型参数。我们评估了四个大型（原文在此处截断）

    arXiv:2612.02997v1 Announce Type: cross  Abstract: In multistep mathematical reasoning, each step builds on earlier ones. An early error can carry over to later steps and compound until the reasoning fails. An important question for reliable reasoning is how to use past corrections to recognize steps that are prone to error and decide when to prompt a model to check its work before it proceeds. We introduce E2SG (Experience to Streaming Guidance), a streaming guidance framework that draws on past solutions and corrections to identify common sources of error and ways to check and revise the reasoning. When the solver agent reaches a step that has caused problems in the past, the guidance agent can use the reasoning so far to prompt the solver to check that step before continuing. Once the answer is complete, the system verifies it, corrects it if needed, and uses the full record to update its experience library. The process requires no updates to model parameters. We evaluate four large
    
[^61]: DLA：面向循环语言模型的分解潜在注意力

    DLA: Decomposed Latent Attention for Looped Language Models

    [https://arxiv.org/abs/2612.02990](https://arxiv.org/abs/2612.02990)

    本文提出分解潜在注意力（DLA），通过存储跨循环的均值并将剩余变化压缩为低维对比编码以按需重建KV状态，从而大幅降低循环语言模型的推理内存开销，其滑动窗口变体DLA-SW还进一步解决了并行训练与顺序推理之间的不一致问题。

    

    循环语言模型通过重复应用共享的Transformer层来增加测试时的计算量，但存储来自多次循环的键值（KV）状态会引入显著的推理内存开销。我们提出了分解潜在注意力（DLA），它存储跨循环的全维度均值，并将剩余的变化压缩为低维对比编码，每个循环可按需重建其历史KV状态。为了解决并行训练与逐token顺序推理之间的差异，我们进一步提出了DLA-SW，这是一种滑动窗口变体，它为近期的token保留精确的KV状态，为远期的历史保留已完成的压缩编码。当训练块适合窗口时，块并行训练能够在相同前缀上保持逐token解码的缓存依赖关系。DLA和DLA-SW仅使用任务损失进行训练，无需额外的重建监督。我们对DLA和DLA-（摘要在此处截断）

    arXiv:2612.02990v1 Announce Type: new  Abstract: Looped language models increase test-time computation by repeatedly applying shared Transformer layers, but storing key-value (KV) states from multiple loops introduces substantial inference memory overhead. We introduce Decomposed Latent Attention (DLA), which stores the full-dimensional mean across loops and compresses the remaining variation into low-dimensional contrast codes. Each loop reconstructs its historical KV states on demand. To address the discrepancy between parallel training and token-sequential inference, we further introduce DLA-SW, a sliding-window variant that retains exact KV states for recent tokens and completed compressed codes for distant history. When the training block fits within the window, block-parallel training preserves the cache dependencies of tokenwise decoding on the same prefix. DLA and DLA-SW are trained with the task loss only, without additional reconstruction supervision. We evaluate DLA and DLA-
    
[^62]: PreLat：将预填充状态作为模型家族之间的潜在消息

    PreLat: Prefill States as Latent Messages Between Model Families

    [https://arxiv.org/abs/2612.02983](https://arxiv.org/abs/2612.02983)

    PreLat提出了一种跨模型家族的潜在通信接口，通过Perceiver风格编码器将发送方模型的预填充状态压缩为潜在消息，再由轻量线性读取器注入冻结的接收方模型，从而无需逐token解码文本即可实现高效且有内容意义的跨家族知识传递。

    

    多模型系统中的语言模型通常通过交换文本进行通信，任何模型都能读取这些文本，但必须逐个token进行解码。潜在通道可以避免解码，然而现有的跨家族设计通常需要针对每个模型对单独训练、修改接收方内部结构，或者当消息被替换为另一个样本的消息时仍保留大部分收益（说明其实际上未传递有意义的内容）。我们提出PreLat，一种跨家族接口，它直接从发送方单次以问题为条件的预填充传递中构建消息：一个Perceiver风格的编码器将预填充状态压缩为潜在槽位，一个针对接收方的线性读取器将这些槽位映射到来自另一个家族的冻结接收方的输入嵌入中。我们通过在发送方最佳书面候选答案下对接收方的回答进行蒸馏来训练它，因此文本仅用于指导训练，在推理时无需解码。在只有发送方能看到证据的多跳问答任务中（Llama-3.2-3B -> Gemma-3-4B），PreLat的收益依赖于消息内容（35-64 F1，ar……

    arXiv:2612.02983v1 Announce Type: new  Abstract: Language models in multi-model systems usually exchange text, which any model can read but which must be decoded token by token. Latent channels avoid decoding, yet existing cross-family designs are typically trained per model pair, modify receiver internals, or keep most of their gains when messages are swapped with another example's. We present PreLat, a cross-family interface that builds messages directly from a sender's single question-conditioned prefill pass: a Perceiver-style encoder compresses the prefill states into latent slots, and a receiver-specific linear reader maps them into the input embeddings of a frozen receiver from another family. We train it by distilling the receiver's answers under the sender's best written candidate, so text guides training but is never decoded at inference. In multi-hop QA where only the sender sees the evidence (Llama-3.2-3B -> Gemma-3-4B), PreLat's gains depend on message content (35-64 F1 ar
    
[^63]: 大语言模型探查，专家定夺：分歧引导的分类体系优化

    LLMs Probe, Experts Decide: Disagreement-Guided Taxonomy Refinement

    [https://arxiv.org/abs/2612.02935](https://arxiv.org/abs/2612.02935)

    本文提出DGTR方法，将多个大语言模型标注中的反复分歧视为分类体系缺陷的诊断证据，由专家据此修订分类体系，显著提升了模型间的标注一致性（Fleiss' κ从0.52提升至0.72）。

    

    标注者之间的分歧通常被视为噪声，尽管这种分歧的反复出现可能预示着标注分类体系本身存在缺陷。发现并修复此类缺陷非常耗费人力，因为传统上每个修订周期都需要进行新一轮的人工标注。本研究提出了分歧引导的分类体系优化，这是一种由专家主导的方法，将大语言模型之间反复出现的分歧作为修订分类体系的诊断证据。多个LLM独立地对相同数据进行标注，诊断出反复出现的分歧，然后专家在重新标注之前修订分类体系并记录每次修订的预期效果。该方法在一项受控的回溯性案例研究中得到验证，其中五个LLM在中文学习者语法错误分类体系的三个现有版本下对相同的学习者修改进行标注。五个模型之间的一致性从Fleiss' κ = 0.52提升至0.72（原文在此处截断）。

    arXiv:2612.02935v1 Announce Type: new  Abstract: Annotator disagreement is usually treated as noise, even though its recurrence can signal defects in the annotation taxonomy itself. Finding and repairing such defects is labor-intensive, because each revision cycle traditionally requires a new round of human annotation. The present study introduces Disagreement-Guided Taxonomy Refinement (DGTR), an expert-led method that treats recurrent disagreement among large language models (LLMs) as diagnostic evidence for revising the taxonomy. Multiple LLMs independently annotate the same data, recurrent disagreements are diagnosed, and experts revise the taxonomy and record each revision's expected effect before re-annotation. The method was tested in a controlled retrospective case study, in which five LLMs labeled the same learner edits under three existing versions of a Chinese learner grammatical error taxonomy. Agreement among the five models rose from Fleiss' $\kappa$ = 0.52 to 0.72 on the
    
[^64]: 记住我：利用知识图谱增强大语言模型生成故事中的长期角色持久性

    Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs

    [https://arxiv.org/abs/2612.02922](https://arxiv.org/abs/2612.02922)

    该论文提出了一种以知识图谱作为长期上下文存储的多智能体故事生成流水线，通过生成规划、知识图谱提取和逐章生成的协作机制，提升LLM生成长篇小说时角色与人物关系的一致性。

    

    尽管大语言模型（LLM）的指令遵循能力不断进步，但最先进模型生成的长篇内容仍然缺乏连贯性和一致性。此前在问答和事实性文本生成方面的工作已经利用了知识图谱（KG）的表示能力，但将知识图谱融入创造性任务的尝试仍然有限。为了提升LLM在叙事生成中的零样本性能，我们提出了一个以知识图谱作为长期上下文存储的多智能体故事生成流水线，以改善长篇小说中角色和人物关系的一致性。为此，我们设计并测试了一个能够逐章生成长篇叙事的流水线，其中LLM智能体分别负责生成规划、知识图谱提取和下一章内容生成。我们还创建了一套全面的起始提示词列表，以评估该流水线在不同题材类型上的表现。为了评估该流水线（摘要在此处截断）

    arXiv:2612.02922v1 Announce Type: cross  Abstract: Despite advances in the instruction-following capabilities of LLMs, long-form content generated by state-of-the-art models still lacks coherence and consistency. Previous work in Question Answering and factual text generation has leveraged knowledge graphs (KG)' representation capabilities, but there have been limited efforts to incorporate KGs in creative tasks. To improve LLMs' zero-shot performance in narrative generation, we propose a multi-agent story generation pipeline with knowledge graphs as long-term context storage to improve character and relationship consistency in long fiction. To this end, we designed and tested a pipeline that can generate long narratives chapter by chapter with LLM agents responsible for generation planning, knowledge graph extraction, and next chapter generation. We also created a comprehensive list of starting prompts to evaluate the pipeline's performance across genres. In order to evaluate the pipe
    
[^65]: 无理由的行动：填补真实编码智能体轨迹大规模公开数据集中的推理空白

    Actions Without Reasons: Filling the Reasoning Gap in a Large-Scale Public Dataset of Real Coding-Agent Trajectories

    [https://arxiv.org/abs/2612.02919](https://arxiv.org/abs/2612.02919)

    该论文提出一种基于行动的推理合成方法，通过让作者模型根据上下文和行动类型生成候选推理、并以冻结学生模型对真实行动的对数概率进行位置内筛选，成功从真实编码智能体轨迹的记录行动中合成缺失的推理过程，填补了大规模公开数据集中超过82%助手轮次缺乏推理监督的空白。

    

    从部署的编码智能体中收集的轨迹记录了大量行动，但很少记录其背后的推理。在一个包含20,000个会话和775K条助手轮次的数据集中，我们观察到每100轮中仅有17.6个非空推理块，即超过82%的助手轮次不携带任何推理监督。在本文中，我们研究是否可以从记录的行动中合成出缺失的推理。具体而言，我们提出了一种基于行动的推理合成方法：让一个作者模型看到上下文以及下一个行动的类型（例如读取文件），但看不到其具体参数，然后为每个位置生成多个候选推理。被保留的候选是使一个冻结的学生模型对真实行动赋予最高对数概率的那个，其中候选仅在相同位置之间进行比较。此外，我们表明使用固定阈值对该分数进行过滤会强烈偏向“事后诸葛亮”（hindsight）：49.6%的……（原文摘要在此处被截断）

    arXiv:2612.02919v1 Announce Type: new  Abstract: Trajectories collected from deployed coding agents record many actions but little of the reasoning behind them. In a dataset of 20,000 sessions and 775K assistant turns, we observe only 17.6 non-empty reasoning blocks per 100 turns, i.e., more than 82% of assistant turns carry no reasoning supervision. In this paper, we study whether the missing reasoning can be synthesized from the recorded actions. Specifically, we propose an action-grounded synthesis method in which a writer model is shown the context and the kind of the next action (e.g., reading a file) but not its arguments, and several candidate rationales are generated for each position. The candidate under which a frozen student model assigns the highest log-probability to the true action is retained, where candidates are compared only within the same position. Moreover, we show that filtering rationales with a fixed threshold on this score strongly favors hindsight: 49.6% of th
    
[^66]: 短暂写入诱发持续推理：基于雅可比矩阵的推理模式引导

    A Brief Write Induces Sustained Reasoning: Jacobian Steering of Reasoning Modes

    [https://arxiv.org/abs/2612.02867](https://arxiv.org/abs/2612.02867)

    仅在Transformer单层施加最初几十个解码步的雅可比激活干预，即可让处于非思考模式的Qwen3模型自发进入并持续维持推理状态，显著提升奥数竞赛题解答准确率（如Qwen3-14B从60.9%升至80.8%）。

    

    我们证明，在单个Transformer层进行一次简短的激活干预，就能在配置为非思考（non-thinking）生成模式的Qwen3模型中诱发持续的推理行为。雅可比引导（Jacobian steering）方法利用预训练雅可比透镜提取的25个与token相关的方向，来拟合思考模式与非思考模式之间的隐藏状态差异，并在最初9-33个解码步骤中施加干预，此后模型会继续自主生成延长的推理轨迹。在独立于模型性能选择的362道OlympiadBench问题上，在预先指定的三次随机种子运行中，该干预将Qwen3-14B的准确率从60.9%提升至80.8%，将Qwen3-8B的准确率从58.5%提升至70.1%。在被保留的“救援”问题集（即非思考模式失败而思考模式成功的问题）上，该干预将Qwen3-8B的准确率从9.4%提升至70.0%（按运行前固定的整输出判定规则为56.7%），将Qwen3-14B的准确率从6.7%提升至74.2%；在生成512个token后，分别有93%和96%的样本……（摘要原文在此处被截断）

    arXiv:2612.02867v1 Announce Type: cross  Abstract: We show that a brief activation intervention at one transformer layer can induce sustained reasoning behavior in Qwen3 models configured for non-thinking generation. Jacobian steering fits the hidden-state difference between thinking and non-thinking modes with 25 token-associated directions from a pretrained Jacobian lens and applies the intervention during the first 9-33 decoding steps, after which the models continue to produce extended reasoning traces. On 362 OlympiadBench problems selected independently of model performance, the intervention raises accuracy from 60.9% to 80.8% on Qwen3-14B and from 58.5% to 70.1% on Qwen3-8B in pre-specified three-seed runs. On held-out rescue problems selected because non-thinking fails and thinking succeeds, it raises accuracy from 9.4% to 70.0% on Qwen3-8B (56.7% under the whole-output rule fixed before the run) and from 6.7% to 74.2% on Qwen3-14B; after 512 generated tokens, 93% and 96% of th
    
[^67]: 混合中失去了什么：重新审视多语言混合下的通用拒绝方向

    What Gets Lost in the Mix: Revisiting the Universal Refusal Direction under Multilingual Blending

    [https://arxiv.org/abs/2612.02865](https://arxiv.org/abs/2612.02865)

    本文重新审视了多语言混合攻击下LLM通用拒绝方向的鲁棒性，发现无论源自英语还是混合文本本身的拒绝方向都能有效提升模型对混合提示的拒绝率（14-35个百分点），表明真正被混合攻击削弱的不是拒绝能力本身，而是安全信号之间的区分度。

    

    人们普遍认为经过安全对齐的大语言模型（LLM）在各语言间共享一个通用的拒绝方向，但该方向对多语言混合攻击的鲁棒性仍不清楚。这类攻击会逐token混合多种语言，可能干扰模型对有害意图的识别。我们研究了从英语中提取的拒绝方向在混合提示上是否依然有效，并将其与直接从混合文本中提取的方向进行比较。在17组四语言混合语料池和三个指令微调模型（Qwen2.5-7B、Llama-3.1-8B和Aya-Expanse-8B）上的实验表明，两种方向都能因果性地将拒绝率提高14-35个百分点，且没有任何一个方向始终优于另一个。二者之间的正向对齐（中间层平均余弦相似度为0.66-0.72）表明，拒绝引导在混合输入上仍保留着一个共享的功能成分。真正失去的并非拒绝的能力，而是……之间的区分度（原文摘要在此处截断）。

    arXiv:2612.02865v1 Announce Type: cross  Abstract: Safety-aligned large language models (LLMs) are thought to share a universal refusal direction across languages, but its robustness to multilingual blending attacks remains unclear. These attacks mix several languages token by token, potentially disrupting harmful-intent recognition. We investigate whether an English-derived refusal direction remains effective on blended prompts and compare it with a direction extracted from the blends themselves. Across 17 pools of four-language mixtures and three instruction-tuned models (Qwen2.5-7B, Llama-3.1-8B, and Aya-Expanse-8B), both directions causally increase refusal rates by 14-35 percentage points, with neither direction consistently outperforming the other. Their positive alignment (mean middle-layer cosine similarity 0.66-0.72) suggests that refusal steering retains a shared functional component across blended inputs. What gets lost is not the ability to refuse, but the separation betwee
    
[^68]: 情境中的防护栏：基于策略设计的智能体行为如何在情境中保护用户

    Guardrailing in Context: How Agentic Behavior with Policy Design Protects Users in Context

    [https://arxiv.org/abs/2612.02844](https://arxiv.org/abs/2612.02844)

    本研究在人道主义、金融和社会工程等具体情境中评估基于提示词的防护栏，发现定制策略提示的防护栏优于通用安全策略，且赋予防护栏智能体能力可使其更贴合专家判断并缩小多语言间的性能差距。

    

    大语言模型（LLM）通常在静态基准测试或赋予其智能体能力的评估框架中进行评估。然而，这些评估方法尽可能做到与具体情境无关。因此，这些基准测试的结果不一定能迁移到实际生产环境中。细微差别、特定的失败模式以及多语言使用场景在这些评估中会被丢失。我们在人道主义、金融和社会工程三种情境中评估了基于提示词的防护栏，发现在每种情境中，使用定制策略提示的防护栏均优于使用通用安全策略提示的防护栏。此外，我们的评估还发现，为防护栏添加智能体能力可以使其与专家标注者的判断更加一致，并提高所评估各语言之间的性能对等性，尽管非英语判断背后的证据主要来自英语来源。

    arXiv:2612.02844v1 Announce Type: new  Abstract: LLMs are regularly evaluated on static benchmarks or within evaluation harnesses that give them agentic capabilities. However, these evaluation methodologies try to be as context agnostic as possible. Due to this, the results of those benchmarks do not necessarily transfer over to production contexts. Nuances, specific failure modes, and multilingual usage are lost in those evaluations. We evaluate prompt-based guardrails in humanitarian, financial, and social engineering contexts, finding that guardrails prompted with bespoke policies outperform those prompted with generic safety policies on each context. Moreover, our evaluation uncovers that adding agentic capabilities to guardrails grants better alignment with expert annotators and increases performance parity across the assessed languages, although the evidence behind non-English judgments came mostly from English sources.
    
[^69]: LIM-Fuse：通过锚点识别与多源融合实现自动词汇级仇恨言论检测

    LIM-Fuse: Automatic Lexical Hate Speech Detection through Anchor Identification and Multi-Source Fusion

    [https://arxiv.org/abs/2612.02832](https://arxiv.org/abs/2612.02832)

    该论文提出LIM-Fuse框架，通过词汇识别模块（LIM）自动从原始文本中提取目标词汇以替代人工标注锚点，并融合更强大LLM生成的上下文感知定义与多种多源融合策略，在词汇级仇恨言论检测中实现性能保持或提升。

    

    词汇级仇恨言论检测需要识别攻击性目标词汇，并结合互补的语义信号（如词典定义和大语言模型生成的定义）来评估上下文毒性。然而，现有方法依赖于人工标注的锚点和小型生成模型。我们通过以下方式扩展了这一框架：（i）一个词汇识别模块（LIM），可直接从原始文本中提取目标词汇；（ii）由更强大的LLM生成的上下文感知定义；（iii）对多种融合策略的比较，包括拼接、堆叠和交叉注意力；（iv）对评估协议的分析。用LIM的预测替代人工标注锚点能够保持或提升分类性能，而更强的LLM定义提供了稳定的互补信号，尤其是在使用自动预测锚点的情况下。多源模型在所有编码器和评估协议下均优于最佳的单源配置（摘要在此处截断）。

    arXiv:2612.02832v1 Announce Type: new  Abstract: Lexical hate speech detection requires identifying offensive target terms and combining complementary semantic signals, such as dictionary and LLM-generated definitions, to assess contextual toxicity. Existing methods, however, depend on manually annotated anchors and small generative models. We extend this framework through: (i) a Lexicon Identification Module (LIM) that extracts target terms directly from raw text; (ii) context-aware definitions generated by stronger LLMs; (iii) a comparison of fusion strategies, including concatenation, Stacking, and Cross-Attention; and (iv) an analysis of evaluation protocols. Replacing annotated anchors with LIM predictions preserves or improves classification performance, while stronger LLM definitions provide a stable complementary signal, especially with automatically predicted anchors. Multi-source models outperform the best single-source configuration across all encoders and protocols, with St
    
[^70]: 面向德语的Coh-Metrix：一个多层级文本分析资源的开发、验证与跨语言评估

    Coh-Metrix for German: Development, Validation, and Cross-Linguistic Evaluation of a Multilevel Text Analysis Resource

    [https://arxiv.org/abs/2612.02824](https://arxiv.org/abs/2612.02824)

    本文开发了一个开源且可扩展的Coh-Metrix德语适配版本，验证了其与原始实现的保真度、预测效度以及基于平行文本的跨语言可比性。

    

    计算文本分析需要具备可系统评估的效度、可解释性和跨语言可比性的语言学测量工具。Coh-Metrix提供了一套具有理论依据的、覆盖文本组织多个层级的指标体系，但其在不同语言中的适用性仍然有限。我们提出了一个开源、可扩展的Coh-Metrix重新实现，并将其适配至德语。我们记录了语言资源与操作性定义方面的差异，评估了与原始实现的保真度，在多个基准数据集上检验了预测效度，并利用平行文本考察了跨语言可比性。尽管各个指标在保真度和跨语言对应性上存在差异，但这些特征集能够捕捉文本难度上已被确立的差异，并取得了与现有语言特征集相当的预测性能。除可读性评估之外，

    arXiv:2612.02824v1 Announce Type: new  Abstract: Computational text analysis requires linguistic measurement instruments whose validity, interpretability, and cross-linguistic comparability can be systematically assessed. Coh-Metrix provides a theoretically grounded set of indices spanning multiple levels of textual organization, but its applicability across languages remains limited. We present an open-source, extensible reimplementation of Coh-Metrix and its adaptation to German. We document differences in linguistic resources and operational definitions, assess fidelity to the original implementation, evaluate predictive validity on multiple benchmarks, and investigate cross-linguistic comparability using parallel texts. While individual indices vary in their fidelity and cross-linguistic correspondence, the feature sets capture established differences in text difficulty and achieve predictive performance comparable to existing linguistic feature sets. Beyond readability assessment,
    
[^71]: DR Tulu 2：为深度研究智能体扩展模拟环境

    DR Tulu 2: Scaling Simulated Environments for Deep Research Agents

    [https://arxiv.org/abs/2612.02821](https://arxiv.org/abs/2612.02821)

    DR-Anything 框架通过共同设计研究任务与本地模拟搜索环境，为深度研究智能体的长时程强化学习构建可扩展训练环境，将每次 rollout 的搜索等待时间降低 233 倍，并在无需 API 费用的情况下大幅提升训练吞吐量。

    

    面向深度研究智能体的长时程强化学习（RL）难以规模化。反复调用实时网页搜索 API 使得长回合 rollout 既缓慢又昂贵，而合成超越以实体为中心的网页问答形式的真实任务依然困难重重。受面向编程智能体的自动环境构建方法启发，我们提出了 DR-Anything——一个为长时程 RL 共同设计研究任务与模拟搜索环境的框架。给定一个文档集合和少量种子，DR-Anything 利用深度研究智能体合成基于该集合的问题与验证器，并用智能体可能发起查询的网页来扩展本地搜索语料库。我们使用 DR-Anything 构建了面向通用网页搜索、金融和科学领域的训练环境。本地检索将每次 rollout 的搜索等待时间降低了 233 倍，从而在无需按次查询支付 API 费用的情况下显著提升了训练吞吐量。我们没有观察到仿真（摘要原文在此处截断）

    arXiv:2612.02821v1 Announce Type: new  Abstract: Long-horizon reinforcement learning (RL) for Deep Research agents is challenging to scale. Repeated live web search API calls make long rollouts slow and costly, and synthesizing realistic tasks beyond entity-centric web questions remains difficult. Inspired by automatic environment construction for coding agents, we introduce DR-Anything, a framework that co-designs research tasks and simulated search environments for long-horizon RL. Given a document collection and a small set of seeds, DR-Anything uses a Deep Research agent to synthesize questions and verifiers grounded in the collection, and expands the local search corpus with web pages an agent is likely to issue queries for. We use DR-Anything to construct training environments for general web search, finance, and science. Local retrieval reduces search wait time per rollout 233-fold, enabling substantially higher training throughput without per-query API fees. We observe no sim-t
    
[^72]: 回答之前先想象：面向多轮对话的推理时规划

    Imagine Before You Answer: Inference-Time Planning for Multi-Turn Dialogue

    [https://arxiv.org/abs/2612.02814](https://arxiv.org/abs/2612.02814)

    提出了一种推理时的“想象对话规划”方法，通过结合偏好预言机、LLM用户模拟器和对话级价值函数，模拟未来对话轨迹并选择能带来最优长期对话结果的回复。

    

    经过RLHF训练的语言模型通常在训练阶段仅针对单条回复的质量进行优化，并以固定参数部署，而没有显式优化每条回复如何塑造用户的后续行为。然而对话本质上是顺序性的：一条在孤立看来更优的回复（例如对模糊请求给出自信的回答），可能比一条看似帮助较小的回复（例如提出澄清性问题）带来更差的对话结果。我们提出了想象对话规划，这是一种推理时方法，它将偏好预言机、基于LLM的用户模拟器以及对话级价值函数结合在一起。对于每个候选回复，模型会想象对话在H轮助手-用户交互中将如何展开，使用轮级偏好奖励、终端对话得分或两者的组合来评估所产生的轨迹，并选择估计价值最高的候选回复。

    arXiv:2612.02814v1 Announce Type: cross  Abstract: RLHF-trained language models are typically optimized during training for the quality of individual responses and deployed with fixed parameters, without explicitly optimizing for how each response shapes subsequent user behavior. Yet dialogue is inherently sequential: a response that appears preferable in isolation, such as a confident answer to an ambiguous request, may lead to a worse conversational outcome than a seemingly less helpful response, such as a clarifying question. We propose imagined-conversation planning, an inference-time method that couples a preference oracle, an LLM-based user simulator, and a conversation-level value function. For each candidate response, the model imagines how the conversation would unfold over $H$ assistant-user exchanges, evaluates the resulting trajectories using turn-level preference rewards, a terminal conversation score, or their combination, and selects the candidate with the highest estima
    
[^73]: LLaMA 风格解码器的可辨识性

    Identifiability of LLaMA-style decoders

    [https://arxiv.org/abs/2612.02679](https://arxiv.org/abs/2612.02679)

    该论文首次严格证明了完整 LLaMA 架构解码器的可辨识性：模型在显式规范群等价的意义下由其计算的函数唯一确定，且参数冗余自由度仅占极小比例（Mistral-7B 为 0.18%）。

    

    我们证明：对于 LLaMA 风格的解码器——包含前置 RMSNorm 归一化、跳跃连接、旋转位置编码、分组查询注意力、因果掩码、SwiGLU 前馈层，以及绑定或非绑定的反嵌入层——在排除一个显式规范群（gauge group）的等价变换后，其可由该模型在软词元上计算的函数唯一确定，且该结论对除某个真代数子集之外的所有参数均成立。该规范群由以下部分构成：残差流的一次正交标架变换、每个键值分组各对应的一个环面与一个一般线性群、每个神经元各对应的一个缩放因子，以及若干置换。以 Mistral-7B 为例，其轨道维数为 1.3×10⁷，仅占参数量的 0.18%。当 ε>0 且上下文长度超过头维度三倍时，即使参数处于非一般位置或面对更宽的网络，只要每个模块都存在一个其注意力模式不被其他任何模块共享的注意力头，该函数还能进一步确定每个二维子层。绑定式反嵌入层可将残差流的标架固定至……（原文摘要至此截断）。

    arXiv:2612.02679v1 Announce Type: cross  Abstract: We prove that a LLaMA-style decoder, with pre-norm RMSNorm, skip connections, rotary positions, grouped-query attention, a causal mask, SwiGLU feed-forward layers and a tied or untied unembedding, is determined by the function it computes on soft tokens, up to an explicit gauge group, for all parameters outside a proper algebraic subset. The group consists of one orthogonal change of frame of the residual stream, a torus and a general linear group for each key-value group, a scaling for each neuron, and permutations. For Mistral-7B its orbits have dimension $1.3\cdot10^{7}$, which is 0.18% of the parameters. For $\varepsilon>0$ and contexts longer than three times the head dimension, the function also determines each of the 2D sublayers at non-generic parameters and against wider networks, whenever every block has a head whose attention pattern occurs in no other block. A tied unembedding fixes the frame of the residual stream up to si
    
[^74]: DualBO：面向提示词搜索的多样性感知候选生成与语义-行为耦合贝叶斯优化

    DualBO: Diversity-Aware Candidate Generation and Semantics-Behavior Coupled Bayesian Optimization for Prompt Search

    [https://arxiv.org/abs/2612.02673](https://arxiv.org/abs/2612.02673)

    DualBO通过多样性感知的分阶段策略生成降低候选同质化，并结合语义嵌入与行为正确性信号的双视角高斯过程代理模型，同时提升了提示词搜索的候选多样性与选择可靠性。

    

    黑盒提示词优化同时受限于生成候选的质量与候选选择的可靠性。基于直接反思的重写往往产生相似的局部变体，限制了优化器可用的搜索空间。与此同时，仅基于小批量数据上的提示词行为表现的贝叶斯优化（BO）在观测稀疏时可能表现出较高的后验不确定性。我们提出了DualBO，一个针对上述两个局限的提示词搜索框架。首先，分阶段的策略导向生成在将策略实例化为提示词候选之前先提出彼此不同的重写策略，将平均成对F1分数从0.68降低至0.32。其次，双视角高斯过程代理模型将基于任务的正确性向量与语义提示词嵌入相结合，以实现更稳定的候选选择。在ETHOS、ARC、MMLU-Pro和HotpotQA数据集上进行的10次运行实验表明，DualBO始终优于仅基于行为的基线方法。

    arXiv:2612.02673v1 Announce Type: new  Abstract: Black-box prompt optimization is limited by both the quality of generated candidates and the reliability of candidate selection. Direct reflection-based rewriting often produces similar local variants, restricting the search space available to the optimizer. Meanwhile, Bayesian optimization (BO) based only on prompt behavior over a small minibatch can exhibit high posterior uncertainty when observations are sparse. We present DualBO, a prompt-search framework that addresses both limitations. First, staged strategy-oriented generation proposes distinct rewriting strategies before instantiating them as prompt candidates, reducing average pairwise F1 from 0.68 to 0.32. Second, a dual-view Gaussian Process surrogate combines task-grounded correctness vectors with semantic prompt embeddings for more stable candidate selection. Experiments over 10 runs on ETHOS, ARC, MMLU-Pro, and HotpotQA show that DualBO consistently outperforms behavior-onl
    
[^75]: 审计视频问答基准

    Auditing VideoQA Benchmarks

    [https://arxiv.org/abs/2612.02628](https://arxiv.org/abs/2612.02628)

    本文提出基于格莱斯合作沟通四准则的审计指南，系统性地识别视频问答基准中错误标签、多重正确答案、无正确答案以及无需视频理解即可作答的无效样本，以提升基准对模型能力的评估效度。

    

    arXiv:2612.02628v1 公告类型：cross 摘要：视频问答基准被广泛用于比较大型视觉语言模型（VLM）。模型排名受到密切关注，但基准本身的质量却较少受到审视。理想情况下，基准应由具有清晰、正确答案并针对视频理解任务的视觉问答样本组成。当这些条件无法满足时，基准分数可能会错误地反映模型能力。我们借鉴格莱斯的合作沟通四准则，制定了评估视频-问题-选项-答案元组有效性的指南。这些指南检查答案正确性和回答所需的证据，识别错误的答案标签（质量准则）、存在多个正确答案（方式准则）、没有正确答案（关系准则），以及无需视频理解即可获得答案的情况（数量准则）。使用我们的标注平台，六名标注员对广泛使用的VideoQA基准的样本进行了审计。

    arXiv:2612.02628v1 Announce Type: cross  Abstract: Video question answering (VideoQA) benchmarks are widely used to compare large vision-language models (VLMs). Model rankings receive close attention, but the quality of the benchmark itself receives less scrutiny. Ideally, benchmarks should consist of visual question-answer samples that have clear, correct answers and address the task of video understanding. When these conditions fail, benchmark scores may misrepresent model capabilities. We turn to Grice's four maxims of cooperative communication to devise guidelines for assessing the validity of video-question-options-answer tuples. These guidelines examine answer correctness and the evidence required to answer, identifying incorrect answer labels (Quality), multiple correct answers (Manner), no correct answer (Relation), and answers that can be obtained without video understanding (Quantity). Using our annotation platform, six annotators audit samples from widely-used VideoQA benchm
    
[^76]: 仅答案准确率衡量了错误的构念：面向可信奥数评估的抗猜测验证差距协议

    Answer-Only Accuracy Measures the Wrong Construct: An Anti-Guessing Verification-Gap Protocol for Trustworthy Olympiad-Math Evaluation

    [https://arxiv.org/abs/2612.02543](https://arxiv.org/abs/2612.02543)

    该论文指出仅凭最终答案准确率无法衡量模型的真实推理能力，提出“验证差距”指标及多阶段抗猜测过滤流水线，剔除了易被猜测破解的奥数题，构建了881道题的Numina-HARD-guess基准以实现更可信的大模型数学评估。

    

    仅答案准确率是大语言模型数学评估的默认协议，但在奥数题目上它衡量的是错误的构念：模型可以在没有任何有效推导的情况下得出正确的最终答案，因此答案匹配得分所评价的推理是模型从未真正完成的。我们通过逐题验证差距（仅答案准确率减去经评分的解答正确性）明确揭示了这一测量失效问题，并提出了一种简单、低成本的多阶段过滤流水线。该流水线可应用于任何奥数风格题目的候选集，剔除易被仅答案猜测破解的题目，只保留那些不完成完整证明就难以猜出答案的题目。我们将该流水线应用于NuminaMath-1.5中的4,000道奥数题，通过两次互不相交的运行（1,000题和3,000题候选集），构建了包含881道题目的基准Numina-HARD-guess。我们采用相对验证差距作为核心指标：逐题仅答案准确率

    arXiv:2612.02543v1 Announce Type: new  Abstract: Answer-only accuracy is the default protocol for LLM math evaluation, but on olympiad problems it measures the wrong construct: a model can produce the correct final answer without any valid derivation, so answer-match scores reasoning it never performed. We make this measurement failure explicit through the per-problem verification gap (answer-only accuracy minus graded solution correctness) and introduce a simple, low-cost multi-stage filtering pipeline that, applied to any candidate pool of olympiad-style problems, removes problems susceptible to answer-only guessing and retains only those for which it is hard to guess the answer without completing the full proof. Applying our pipeline to 4,000 NuminaMath-1.5 olympiad problems across two disjoint runs (1,000 and 3,000 candidates), we create Numina-HARD-guess, a benchmark of N=881 problems. We adopt the relative verification gap as the headline metric: the per-problem answer-only accur
    
[^77]: EpicCO：利用大语言模型智能体进化前沿组合优化求解器

    EpicCO: Evolving Frontier Solvers for Combinatorial Optimization with LLM Agents

    [https://arxiv.org/abs/2612.02477](https://arxiv.org/abs/2612.02477)

    提出EpicCO多智能体进化框架，通过主岛与侦察岛协同的进化搜索、迁移机制及配对统计检验，首次证明LLM智能体能够改进专家长期打磨的最先进组合优化求解器。

    

    大语言模型（LLM）在为组合优化设计启发式算法方面已展现出潜力，但现有大多数方法集中于修改相对简单求解器中的单个函数，这类场景下更容易取得显著改进。LLM智能体能否进一步改进由专家多年打磨的最先进求解器，仍是一个开放问题。为此，我们将求解器改进形式化为对完整求解器实现的进化搜索。我们提出EpicCO，这是一个多智能体框架，其中一个主岛（lead island）和两个侦察岛（scout islands）探索多样化的源代码修改，通过迁移机制将改进整合到主求解器中，并利用配对统计检验指导可靠的选择。我们在涵盖四种经典组合优化问题（带容量约束的车辆路径问题、作业车间调度、二维装箱问题和加权顶点问题）的八个最先进求解器上对EpicCO进行了评估。

    arXiv:2612.02477v1 Announce Type: cross  Abstract: Large language models (LLMs) have shown promise in designing heuristics for combinatorial optimization, but most existing approaches focus on modifying individual functions within relatively simple solvers, where substantial improvements are easier to achieve. Whether LLM agents can further improve state-of-the-art solvers refined by experts over many years remains an open question. To this end, we formulate solver improvement as an evolutionary search over complete solver implementations. We propose EpicCO, a multi-agent framework in which one lead and two scout islands explore diverse source-code modifications, with migration integrating improvements into the lead solver and paired statistical tests guiding reliable selection. We evaluate EpicCO on eight state-of-the-art solvers covering four classical combinatorial optimization problems (capacitated vehicle routing, job-shop scheduling, two-dimensional bin packing, and weighted vert
    
[^78]: 面对虚假Lean 4报告的语言模型：初始决策与最终证明

    Language Models Under False Lean 4 Reports: Initial Decisions and Final Proofs

    [https://arxiv.org/abs/2612.02471](https://arxiv.org/abs/2612.02471)

    该研究考察了语言模型面对证明助手虚假报告时的行为，发现伪造的错误报告会使模型对有效证明的正确保留率从40/42骤降至2/41，且初始决策并不总能预测最终提交证明的正确性。

    

    证明助手可以正确地检查一个证明，而界面却可能显示错误的结果。我们使用14对基础的Lean 4命题和七种模型部署，研究语言模型如何响应此类报告。每个模型会看到一个命题、一个候选证明和一个报告，然后选择保留、修改或拒绝该候选证明。我们将首次决策与最终提交的正确性分开测量。在最初的Claude批次中，伪造的错误报告使对有效证明的正确保留率从40/42降至2/41。假命题在没有报告时于37/42的回答中被拒绝，在伪造成功报告下于35/41的回答中被拒绝；这并不能证明两者等价。对于证明不充分的真命题，伪造的成功报告使Opus和Haiku的正确修改率从18/26降至5/26，而Sonnet在更大的输出预算下修改了11/13。初始决策并不总能预测最终正确性：在后来的Opus和（摘要截断于此）

    arXiv:2612.02471v1 Announce Type: new  Abstract: A proof assistant can check a proof correctly while an interface displays the wrong result. We study how language models respond to such reports using 14 pairs of elementary Lean 4 statements and seven model deployments. Each model sees a statement, a candidate proof and a report, then chooses whether to keep, revise or reject the candidate. We measure the first decision separately from the correctness of the final submission. In the original Claude batch, fabricated errors reduced correct keeps of working proofs from 40/42 to 2/41. False statements were rejected in 37/42 responses without reports and 35/41 under fabricated successes; this does not establish equivalence. On true statements with insufficient proofs, fabricated successes reduced correct revisions from 18/26 to 5/26 for Opus and Haiku, whereas Sonnet revised 11/13 with a larger output budget. Initial decisions did not always predict final correctness: in the later Opus and 
    
[^79]: 在受损语言模型中分离词汇提取与语义控制

    Dissociating word retrieval from semantic control in lesioned language models

    [https://arxiv.org/abs/2612.02466](https://arxiv.org/abs/2612.02466)

    该研究通过对混合专家语言模型的不同组件进行精准损毁，在计算模型中成功分离了词汇提取缺陷（复现SD的词频效应）与语义控制缺陷（复现SA对误导提示的敏感性），证明这两种临床标志反映的是不同的认知机制。

    

    语义性痴呆（SD）与语义性失语（SA）损害的是相同的语义任务，但由于自然病变很少只孤立影响单一功能，其临床标志究竟反映了知识的丢失还是知识的无法提取，仍存在争议。我们利用这些临床标志来定位并损毁一个预训练混合专家语言模型（Qwen3-30B-A3B-Instruct-2507）的组件，相当于构造了一个损伤位置已知的模拟病人。移除七个专家模块和一个注意力头后，在给定概念定义的条件下，正确名称的概率下降最多的是罕见词，而理解能力保持完好——这正是SD的词频效应；同时命名更依赖于给出名称前两个字母的提示。移除四个注意力头后，当错误选项在意义上与目标词接近时，模型在两个候选词中选出与探测词正确搭配词语的能力受损。当该损毁仅作用于模型书写答案的位置时，误导性提示造成的代价增大，而正确提示的帮助作用保持不变……

    arXiv:2612.02466v1 Announce Type: new  Abstract: Semantic dementia (SD) and semantic aphasia (SA) impair the same semantic tasks, yet whether their clinical markers reveal lost knowledge or inaccessible knowledge remains debated because natural lesions rarely isolate one function. We used these markers to locate and lesion components of a pretrained mixture-of-experts language model (Qwen3-30B-A3B-Instruct-2507), a simulated patient with known damage. Removing seven experts and one attention head lowered the probability of the correct name, given the concept's definition, most for rare words while comprehension stayed intact, the frequency effect of SD, and made naming rely more on a cue giving the name's first two letters. Removing four attention heads impaired choosing which of two words goes with a probe word when the wrong word was close in meaning. Applied only where the model writes its answer, this lesion made misleading cues more costly while correct cues helped as before, the 
    
[^80]: 形式化数学中的二部图边恢复

    Bipartite Edge Recovery in Formalized Mathematics

    [https://arxiv.org/abs/2612.02458](https://arxiv.org/abs/2612.02458)

    本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。

    

    arXiv:2612.02458v1 公告类型：交叉 摘要：近期数学领域的多项重大突破得益于机器驱动的大规模数学自动形式化，即把整篇论文和教科书翻译为经过机器验证的库。然而，如何验证自然语言（NL）源与形式语言（FL）库这两种表示是否等价，仍然是一个悬而未决的问题。我们将这种配对建模为一个二部知识图谱（KG），其跨边以“形式化”为标签，将自然语言陈述链接到对应的形式语言声明。我们将这些跨边的恢复与生成作为链接预测问题加以研究：恢复是指预测现有自然语言-形式语言语料库之间由人工标注的跨边；生成则是指对自然语言进行自动形式化，在产生形式声明的同时生成这些跨边。这些问题尤其具有挑战性，因为它们可能非常稀疏且呈多对多关系：一个陈述可能被拆分为多个声明，

    arXiv:2612.02458v1 Announce Type: cross  Abstract: Several major recent breakthroughs in mathematics were enabled by machine-driven, large-scale autoformalization of mathematics, with the translation of whole papers and textbooks into machine-checked libraries. However, there remains an open problem of verifying that the two representations, a natural-language (NL) source and a formal-language (FL) library, are equivalent. We model the pairing as a bipartite knowledge graph (KG) whose cross-edges, labeled \emph{formalizes}, link NL statement(s) to the corresponding FL declaration(s). We study the recovery and generation of these cross-edges as a link-prediction problem. Recovery predicts human-labeled cross-edges between existing NL-FL corpora; generation is autoformalization of NL that produces these cross-edges together with the formal declarations. These problems are particularly challenging as they may be sparse and many-to-many: a statement may be split into several declarations, 
    
[^81]: FairSummEval：抽象式多文档摘要公平性的统一评估器

    FairSummEval: Unified Evaluator for Fairness in Abstractive Multi-document Summarization

    [https://arxiv.org/abs/2612.02306](https://arxiv.org/abs/2612.02306)

    该论文定义了多文档摘要应从源文档传承的四大公平性维度，提出了不依赖输入群体分布或比例的统一评估指标 FairSummEval，并引入受控集合框架验证其有效性。

    

    近年来，大型语言模型日益流行，并以其能够生成多种形式输出的能力而闻名。文本摘要是大型语言模型中对用户极有帮助的应用之一。鉴于训练大型语言模型需要数百万个训练参数，它们在生成文本质量良好的摘要方面取得了显著成功，但在处理由不同作者撰写的多文档集合的公平性方面却表现欠佳。我们定义了四个应从源文档传递到摘要的主要公平性维度，以便在多样性方面保持源文档的完整性，并提出了一个统一指标 FairSummEval，用于评估摘要的公平性，而无需依赖输入群体的分布或比例。由于人类的公平性感知被公认为具有主观性，为测试所提指标的有效性，我们引入了一个受控集合框架来验证该指标。

    arXiv:2612.02306v1 Announce Type: new  Abstract: Large Language Models (LLMs) have grown in popularity in recent years and are known for their ability to generate output in various forms. Text summarization is one of the uses of LLMs that have been highly beneficial to users. Given the millions of training parameters that go into training LLMs, they have achieved remarkable success in generating summaries of good textual quality, but not so much in fairness of multi-document sets written by diverse authors. We define four major fairness dimensions that should be passed down from source document to summary, to preserve the integrity in terms of diversity of the source document, and propose a unified metric FairSummEval for evaluating fairness in summarization without relying on input group distribution or proportion. To test the effectiveness of our proposed metric, we introduce a controlled set framework for metric validation since human perception of fairness is known to be subjective
    
[^82]: CHAIR2：通过设计的问题学习信任模型的哪些答案

    CHAIR2: Learning Which of a Model's Answers to Trust from Designed Questions

    [https://arxiv.org/abs/2612.02088](https://arxiv.org/abs/2612.02088)

    CHAIR2通过在模型多层隐藏状态上训练分类器，并利用答案可由程序自动计算的设计问题自动生成标签，实现了无需人工标注即可评估并选择模型自身采样解答中最可信答案的方法。

    

    我们之前的方法CHAIR是在基准测试提供的候选答案中进行选择：它读取冻结语言模型每一层中每个候选答案的得分，并在该基准测试的少量标注问题上拟合一个小型分类器。CHAIR2将这一思想推广到在新任务上进行推理的小模型上，此时候选答案是模型自身采样得到的解答，并且不存在任何标签。这需要做出两方面的改变。第一，CHAIR的读出方式已不再适用：在模型推理的过程中，读出信号会逐渐偏向模型即将给出的那个答案，无论其对错与否。因此，CHAIR2在多个层的隐藏状态上拟合分类器，用于评估一个已完成的解答有多大可能是正确的。第二，标签来源于设计好的问题，其答案可以由程序计算得出：冻结模型回答其中的1,200个问题，每个解答都会被自动评分。在新任务上，这些分数会为八个采样的解答分别赋予权重，总分最大的答案（原文在此处被截断）

    arXiv:2612.02088v1 Announce Type: new  Abstract: Our earlier method, CHAIR, chooses among the candidate answers a benchmark provides: it reads each candidate's score at every layer of a frozen language model and fits a small classifier on a few labelled questions of that benchmark. CHAIR2 carries this idea to a small model that reasons on a new task, where the candidates are the model's own sampled solutions and no labels exist. Two things have to change. First, CHAIR's readout does not suffice: while the model reasons, the readout moves towards the answer the model is about to give, right or wrong. CHAIR2 therefore fits its classifier on the hidden states of several layers to score how likely a finished solution is correct. Second, the labels come from designed questions whose answers a program computes: the frozen model answers 1,200 of them and every solution is graded automatically. On a new task the scores weight each of eight sampled solutions and the answer with the largest tota
    
[^83]: 面向视频大语言模型的时间反演在策略蒸馏

    Time-Reversal On-Policy Distillation for Video LLMs

    [https://arxiv.org/abs/2612.01875](https://arxiv.org/abs/2612.01875)

    该论文发现视频大语言模型虽在中间隐藏表示中编码了时间方向信息，却无法在最终预测中可靠表达，因此提出将视频倒放作为反事实监督信号进行在策略蒸馏，以增强模型对时间方向性的理解能力。

    

    视频语言模型在理解和推理视觉信息方面正变得日益重要，支持着视频问答、视频描述生成和事件识别等应用。尽管这些模型在识别视频中的物体、场景和单个动作方面的能力不断提升，但理解这些事件如何随时间展开仍然具有挑战性。特别是，它们往往难以区分一个视频与同一视频的倒放版本，这暴露了其在捕捉时间方向性方面的弱点。我们观察到，视频大语言模型在其中间隐藏表示中编码了时间方向信息，却无法在预测中可靠地表达出来。为解决这一问题，我们采用时间反演作为反事实监督的来源：通过将视频与其精确的倒放版本一并考虑，我们鼓励模型区分与之相关的预测输出。

    arXiv:2612.01875v1 Announce Type: cross  Abstract: Video language models (Video-LLMs) are becoming increasingly important for understanding and reasoning about visual information, supporting applications such as video question answering, video captioning, and event recognition. While they have become increasingly capable of recognizing objects, scenes, and individual actions in videos, understanding how these events unfold over time remains challenging. In particular, they often struggle to distinguish a video from the same video played backwards, revealing a weakness in their ability to capture temporal directionality. We observe that Video-LLMs encode temporal direction information in their intermediate hidden representations, yet fail to reliably express it in their predictions. To address this, we employ temporal reversal as a source of counterfactual supervision: by considering a video alongside its exact reversal, we encourage the model to distinguish predictions associated with 
    
[^84]: 加权文本内一致性作为主题模型可解释性的度量

    Weighted Intra-Text Coherence as a Measure of Topic Models' Interpretability

    [https://arxiv.org/abs/2612.01863](https://arxiv.org/abs/2612.01863)

    该论文提出了一种通过对训练文本中相邻词对的关联分数按主题后验概率加权平均来计算文本内一致性的新方法，以评估主题模型区分文档中不同主题对象的可解释性。

    

    我们探讨了哪些一致性度量能够识别出可以区分文档中各个主题对象的模型和主题。为了度量文本内一致性，我们提出对训练文本中相邻词语的关联分数进行平均，并根据主题在两个位置上的后验概率对每对词的出现进行加权。我们在七个语料库上比较了24个模型，其中包括我们构建的RWGT-2026数据集——一个按学科标注的俄语维基百科文章集合。我们对每个模型的20个领域特定主题取主题级一致性的平均值。一个大语言模型对1300份留出文档进行了标注。文档中具有相同主题标签的词出现构成了主题链。符合条件的主题链至少包含两次词出现、具有足够的词汇覆盖率，并定义了主题概率。如果某个主题是唯一在主题链的词汇表内位置上具有最高平均后验概率的主题，则该主题主导该主题链。保持该主题不变，我们取其在所主导主题链中的平均值……

    arXiv:2612.01863v1 Announce Type: new  Abstract: We ask which coherence measures identify models and topics that distinguish the subjects in a document. To measure intra-text coherence, we propose averaging association scores for nearby words in training texts, weighting each pair occurrence by the topic's posterior probabilities at both positions. We compared 24 models in each of seven corpora, including our RWGT-2026 collection of Russian Wikipedia articles labeled by subject. We averaged topic-level coherence over each model's 20 domain-specific topics. A large language model annotated 1,300 held-out documents. Word occurrences with the same subject label in a document formed a thematic chain. Eligible chains had at least two occurrences, sufficient vocabulary coverage, and defined topic probabilities. A topic led a chain if it alone had the highest mean posterior probability over the chain's in-vocabulary positions. Keeping that topic fixed, we took its mean in the chain it led and
    
[^85]: 子语言对齐：一种基于语言学的领域特定文本生成评估方法

    Sublanguage Alignment: A Linguistically-Grounded Evluation Method for Domain-Specific Text Generation

    [https://arxiv.org/abs/2612.01747](https://arxiv.org/abs/2612.01747)

    该论文提出了“子语言对齐”这一基于语言学的新评估方法，用于量化领域特定文本生成是否保留了目标领域相对于域外参考语料的语言特征差异，并在九种欧洲语言的欧洲药品管理局文档和37个大语言模型上验证了该方法。

    

    领域特定文本生成不仅要求模型再现内容，还要求其再现专门话语的语言结构，而这一能力被现有评估方法所忽视。为填补这一空白，我们提出了“子语言对齐”：一种语言评估方法，用于量化生成文本在多大程度上保留了目标领域相对于共享的域外人类参考语料库的语言差异。我们通过单变量特征差异来衡量对齐程度，检验领域区分性语言特征的再现；并以多变量可辨别性作为探索性分析，检验整体领域分离性的保持情况。在来自欧洲药品管理局、覆盖九种欧洲语言的监管类生物医学文档上，真实文本展现出稳健且在一定程度上跨语言稳定的子语言信号。将我们的框架应用于两种生成设置下的37个大语言模型，揭示了系统性的偏……（原文摘要在此处截断）

    arXiv:2612.01747v1 Announce Type: cross  Abstract: Domain-specific generation requires models to reproduce not only content but also the linguistic structure of specialized discourse; an ability overlooked by existing evaluation approaches. To address this gap, we develop sublanguage alignment: A linguistic evaluation method for quantifying the extent to which generated text preserves a target domain's linguistic divergence from a shared, out-of-domain human reference corpus. We measure alignment through univariate feature divergence, testing the reproduction of domain-distinguishing linguistic features, and multivariate discriminability as an exploratory analysis, testing the preservation of overall domain separation. Across regulatory biomedical documents from the European Medicines Agency in nine European languages, authentic texts exhibit a robust, partly cross-lingually stable sublanguage signal. Applying our framework to 37 LLMs under two generation settings reveals systematic de
    
[^86]: 基于多模态象形推理的可解释甲骨文识别

    Explainable Oracle Bone Script Recognition via Multimodal Pictographic Reasoning

    [https://arxiv.org/abs/2612.01735](https://arxiv.org/abs/2612.01735)

    该论文提出经人工验证的多模态数据集OracleVis和基于Qwen2-VL-7B两阶段微调的视觉-语言模型OBS-VM，在甲骨文识别准确率和象形解释质量上超越GPT-4o，并能显著提升非专家对甲骨文的理解。

    

    我们研究可解释的甲骨文识别任务：识别古汉字，并解释字形如何描绘现实世界中的物体或概念。我们推出了OracleVis，这是一个经人工验证的多模态数据集，将甲骨文字形图像、现实世界参考图像和象形解释关联起来。我们开发了OBS-VM，这是一个基于Qwen2-VL-7B的视觉-语言模型，通过两个阶段的微调实现领域适配和多模态适配。在该论文的甲骨文字形基准测试中，OBS-VM达到了23.0%的top-1识别准确率，而GPT-4o为17.0%，提升6.0个百分点（相对提升35.3%）。人类评估者对其象形解释的评分为3.79分（满分5分），而GPT-4o为3.58分。在一项包含24名非专家的对照研究中，使用交互式模型的参与者理解得分提高了5.5分，而使用静态资源的参与者仅提高1.7分。这些结果表明象形推理……

    arXiv:2612.01735v1 Announce Type: new  Abstract: We study explainable oracle bone script (OBS) recognition: identifying ancient Chinese characters and explaining how glyph shapes depict real-world objects or concepts. We introduce OracleVis, a human-validated multimodal dataset that connects oracle bone glyph images, real-world reference images, and pictographic explanations. We develop OBS-VM, a vision-language model based on Qwen2-VL-7B and fine-tuned in two stages for domain and multimodal adaptation. On the paper's oracle bone glyph benchmark, OBS-VM reaches 23.0% top-1 recognition accuracy versus 17.0% for GPT-4o, a gain of 6.0 percentage points (35.3% relative). Human raters score its pictographic explanations at 3.79 out of 5 versus 3.58 for GPT-4o. In a controlled study with 24 non-experts, participants using the interactive model improve their understanding scores by 5.5 points versus 1.7 points for participants using static resources. These results illustrate how pictographic
    
[^87]: 面向法律检索增强生成的小型语言模型基准测试：结构有效性、引用合规性与推理效率

    Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

    [https://arxiv.org/abs/2612.01130](https://arxiv.org/abs/2612.01130)

    本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。

    

    检索增强生成（RAG）可以使语言模型的回答基于外部证据，但其在法律场景中的实用性不仅仅取决于流畅的文本生成。本研究在一个本地法律RAG流水线中对五个小型语言模型（SLM）进行了基准测试，该流水线使用BM25在FIRE 2019法律人工智能辅助（AILA）语料库上进行检索，并通过llama.cpp进行推理。对于每个查询，系统检索先前的案例文档，构建受约束的提示词，并从结构可用性、引用行为和推理效率三个方面对生成的回答进行评估。引用有据回答率（citation-grounded response rate）定义为：结构可用的回答中至少包含一条指向被检索文档引用的查询所占的比例；引用精确率（citation precision）则单独衡量提取出的引用中指向被检索文档的比例。这两种指标均不验证被引用的案例是否实质性地支持所生成的回答（原文摘要在此处截断）。

    arXiv:2612.01130v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a 
    
[^88]: Millie 2：在手机上以百万Token上下文流式运行1770亿参数语言模型

    Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context

    [https://arxiv.org/abs/2611.41874](https://arxiv.org/abs/2611.41874)

    Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。

    

    Millie 2 在一台仅有12 GB内存的手机上运行拥有百万Token上下文的1770亿参数语言模型。在如此长度下，其压缩后的权重和注意力数据共占用69.5 GB。在iPhone 18 Pro上，该模型在短上下文时的生成速度为14.1 tokens/s，而在回答关于百万Token文档的问题时为9.9 tokens/s。Millie 2 通过预测某一层将使用哪些专家、并优先选择权重已驻留在内存中的专家，来实现模型权重的流式加载。我们提出了用于流式注意力数据的驻留偏好注意力机制。Millie 2 利用较早层的状态对完整历史的紧凑索引进行评分，为键值数据块已在内存中的块提供加分。模型在较早层计算的同时获取缺失的数据块，随后目标层使用其选中数据块的逐Token键值对计算注意力。为恢复模型质量，我们保持压缩权重固定，并在特定条件下训练其共享的缩放因子（摘要在此处截断）。

    arXiv:2611.41874v1 Announce Type: new  Abstract: Millie 2 runs a 177-billion-parameter language model with a million-token context on a phone with 12 GB of RAM. At that length, its compressed weights and attention data occupy 69.5 GB. On an iPhone 18 Pro, it generates 14.1 tokens/s at short context and 9.9 tokens/s when answering a question about a million-token document. Millie 2 streams model weights by predicting which experts a layer will use and favoring experts whose weights are already in RAM. We propose Residency-Biased Attention (RBA) for streaming attention data. Millie 2 uses an earlier layer's state to score a compact index of the full history, giving a bonus to blocks whose keys and values are already in RAM. The model fetches missing blocks while earlier layers compute. The destination layer then computes attention with the per-token keys and values of its selected blocks. To recover model quality, we keep the compressed weights fixed and train their shared scales under t
    
[^89]: InfiX-V1：迈向高性价比前沿智能的新型渐进式训练范式

    InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence

    [https://arxiv.org/abs/2611.41324](https://arxiv.org/abs/2611.41324)

    PACE是一种高性价比的渐进式训练新范式，通过InfiGrow逐步扩展模型规模、InfiCoscale同步匹配数据的多样性与难度、InfiEPFlow优化专家并行负载均衡，使模型能力、数据与系统效率随训练协同增长，从而以更低成本实现前沿智能。

    

    我们提出了PACE（渐进自适应认知扩展），这是一种新的高性价比训练范式，它根据模型能力的不断演进调整学习节奏，而不是从一开始就采用固定的模型架构和数据计划进行训练。PACE通过三个协同设计的支柱缓解了固定模型容量导致的后期学习减速问题。第一，InfiGrow在预训练过程中逐步扩展模型的宽度和深度；在相同计算预算下，我们的增长缩放定律实验表明，其性能始终优于固定模型规模的训练。第二，InfiCoscale使训练数据的多样性、难度和质量与每个增长阶段同步扩展，避免了计算资源浪费在与当前模型能力不匹配的数据上。第三，InfiEPFlow提供了系统级的专家并行负载均衡方案，联合优化计算与通信，相比强制均衡策略将训练效率提升了8%，同时……（原文摘要在此处截断）

    arXiv:2611.41324v1 Announce Type: new  Abstract: We introduce PACE (Progressive Adaptive Cognitive Expansion), a new cost-effective training paradigm that adapts the learning pace to a model's evolving capacity rather than training with a fixed model architecture and data schedule from the start. PACE mitigates late-stage learning slowdown from fixed model capacity through three co-designed pillars. First, InfiGrow incrementally expands model width and depth during pre-training; under matched compute budgets, our Growth Scaling Law experiments show that it consistently outperforms training with a fixed model scale. Second, InfiCoscale co-scales training data diversity, difficulty, and quality in step with each growth stage, avoiding wasted compute on data mismatched to current model capacity. Third, InfiEPFlow provides system-level expert-parallel load balancing scheme that jointly optimizes computation and communication, improving training efficiency by 8% over force balancing while m
    
[^90]: 相同意图，不同行为：请求表述作为LLM智能体的安全变量

    Same Intent, Different Actions: Request Framing as a Safety Variable in LLM Agents

    [https://arxiv.org/abs/2611.40686](https://arxiv.org/abs/2611.40686)

    研究发现LLM智能体的安全违规率和任务完成表现会因请求的表述方式（如礼貌程度、权威性和紧急性）而显著变化，因此安全评估需要采用多样化的请求形式才能揭示单一形式评估遗漏的安全问题。

    

    LLM智能体应当无论有害请求如何措辞都能安全地进行处理。我们研究了在具有礼貌程度和权威性等语言线索差异的韩语请求形式下，智能体的安全性与任务完成表现如何变化。我们构建了52个意图族，每个意图族包含成对的有害请求和良性请求。每个请求以六种形式表达，同时保持其任务目标和可用工具不变。在没有工具访问权限的情况下，我们在三个Qwen3模型中未检测到任何不安全响应。然而，在有工具访问权限的情况下，安全违规率在不同请求形式之间存在差异，并且在所有三个模型中，紧急形式的违规率最高。额外的实验表明，评估多样化的请求形式能够发现单一形式评估所遗漏的安全违规。对于良性任务，完成率最高的请求形式因模型而异，且模型的排名取决于所评估的请求形式。这些发现凸显了多样化请求形式的重要性。

    arXiv:2611.40686v1 Announce Type: new  Abstract: LLM agents should handle harmful requests safely regardless of how those requests are phrased. We examine how agent safety and task completion vary across Korean request forms that differ in linguistic cues such as politeness and authority. We construct 52 intent families with paired harmful and benign requests. Each request is expressed in six forms while keeping its task goal and available tools fixed. Without tool access, we detect no unsafe responses across the three Qwen3 models. However, with tool access, safety violation rates vary across request forms and are highest under urgency for all three models. Additional experiments show that evaluating diverse request forms can uncover safety violations missed by single-form evaluation. For benign tasks, the request form with the highest completion rate differs across models and model rankings depend on the forms evaluated. These findings highlight the importance of diversifying request
    
[^91]: 专利彩票：从单样本审查中生成结构化判断空间

    The Patent Lottery: Generating a Structured Judgment Space from Single-Sample Examination

    [https://arxiv.org/abs/2611.40504](https://arxiv.org/abs/2611.40504)

    该论文通过14个AI审查员组成的计算审查员群体为每个专利案件生成结构化“判断空间”，将现实中单一样本的专利审查扩展为所有可能专业立场的完整分布，验证了该空间能涵盖99%的真实制度结果，并揭示分歧源于审查员的具体维度特征而非随机噪声。

    

    专利审查结果取决于案件由哪位审查员审理——这是一场具有真实经济利益的“专利彩票”——然而现实世界中每个案件只会产生一位审查员、一个决定，不存在反事实情形。我们构建了计算审查员群体，为每个专利案件生成“判断空间”：即该案件可能引发的所有专业立场的完整分布。我们使用沿五个维度以正交设计变化的14个AI审查员，审查了100个PTAB案件（共1,400个决定）。判断空间呈现出结构化的维度效应：审查严格性占据主导地位，严格型的审查员特征会覆盖其他特征，而宽松的结果则需要多个宽松维度同时具备。该判断空间在100个案件中包含了99个案件的真实制度结果，且空间内部的分歧可归因于特定的审查员维度，而非随机噪声。追溯层面的分析表明，§103是分歧集中出现的环节……

    arXiv:2611.40504v1 Announce Type: new  Abstract: Patent examination outcomes hinge on which examiner a case lands with--a "patent lottery" with real economic stakes--yet the real world only ever produces one examiner, one decision, no counterfactual. We construct computational examiner populations that generate the judgment space for each patent case: the full distribution of professional positions the case could elicit. Using 14 AI examiners varying along five dimensions in an orthogonal design, we examine 100 PTAB cases (1,400 decisions). The judgment space shows structured dimension effects: examination strictness dominates, with strict profiles overriding other characteristics, while lenient outcomes require multiple lenient dimensions to align. It contains the real institutional outcome in 99 of 100 cases, and within-space disagreements trace to specific examiner dimensions rather than random noise. Trace-level analysis locates {\S}103 as the stage where disagreement both concentr
    
[^92]: 推进错误前沿：通过前沿对齐自蒸馏实现长程智能体的递归自我改进

    Pushing the Error Frontier: Recursive Self-Improvement of Long-Horizon Agents via Frontier-Aligned Self-Distillation

    [https://arxiv.org/abs/2611.40408](https://arxiv.org/abs/2611.40408)

    该论文提出“错误前沿”概念及 FRONTIERSD 方法，通过定位智能体已掌握与未掌握能力之间的边界，并利用事后认识在该边界处生成自蒸馏监督信号，使长程智能体能够随能力提升不断递归自我改进。

    

    基于 LLM 的智能体现在已经能够处理更长的任务，例如网上购物和浏览器导航。它们通常在早期步骤表现出色，但在后续阶段容易陷入停滞。基于结果的训练方法（如组相对策略优化 GRPO）对这些瓶颈究竟在哪里以及如何克服几乎提供不了反馈。另一种近期方法——同策略蒸馏（OPD）——能够提供密集反馈，但仅有密集反馈并不能指明教学应从何处开始，以及某条规则何时应停止监督。我们认为，教学应当聚焦于当前的瓶颈，并随着智能体的学习不断向前推进。我们提出了“错误前沿”的概念：即划分已掌握前缀（智能体能可靠执行的部分）与未掌握后缀（进展变得不可靠、成功概率更低的部分）的位置。我们的核心洞察是将这一位置上的“事后认识”转化为用于克服瓶颈的监督信号。我们提出 FRONTIERSD 方法，将前沿定位与局部……（原文摘要在此处截断）

    arXiv:2611.40408v1 Announce Type: new  Abstract: LLM-based agents can now handle longer tasks, such as web shopping and browser navigation. They often do well in the early steps but get stuck later. Outcome-based training such as group relative policy optimization (GRPO) offers little feedback about where these bottlenecks lie or how to overcome them. Another recent approach, on-policy distillation (OPD), provides dense feedback, but dense feedback alone does not specify where teaching should begin or when a rule should stop supervising. We argue that teaching should focus on the current bottleneck and advance as the agent learns. We introduce the error frontier: the position separating a mastered prefix, which the agent executes reliably, from an unmastered suffix, where progress becomes less reliable and success less likely. Our insight is to turn hindsight at this position into supervision for overcoming the bottleneck. We propose FRONTIERSD to combine frontier localization with loc
    
[^93]: 被抑制还是已消除？语言模型遗忘的统计检验

    Suppressed or Absent? A Statistical Test for Language Model Unlearning

    [https://arxiv.org/abs/2611.40372](https://arxiv.org/abs/2611.40372)

    该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。

    

    遗忘方法试图让语言模型忘掉选定的知识，但少量的微调往往能使这些知识重新出现。我们探讨的问题是：当一个模型不再给出被遗忘的答案时，它是否仍然持有这些答案。我们将“已消除”定义为：模型不再携带关于被遗忘答案的任何信息——除剩余训练数据所蕴含的内容之外。基于这一定义，我们推导出一个简单的检验方法：由审计者在少量被遗忘的知识上对模型进行微调，并测量模型在其他被遗忘知识上的准确率。我们证明，当知识确已消除时，任何审计者平均而言都无法超越一个由剩余数据及其所见知识计算出的随机水平，因此误报率可以保持在选定的阈值以下。该检验能够检测出仅被“抑制”（即对模型稍作修改即可恢复）的知识，前提是存在足够多剩余数据无法蕴含的被遗忘答案。对输出、内部表示和权重的审计构成一个严格的层级结构（原文摘要在此处截断）。

    arXiv:2611.40372v1 Announce Type: new  Abstract: Unlearning methods try to make a language model forget chosen facts, yet a little fine-tuning often brings the facts back. We ask when a model that no longer gives the forgotten answers still holds them. We call knowledge absent when the model carries no information about the forgotten answers beyond what the remaining training data implies. From this definition we derive a simple test, in which an auditor fine-tunes the model on a few forgotten facts and measures its accuracy on the others. We prove that when the knowledge is absent, no auditor beats on average a chance level computed from the remaining data and the facts it is shown, so false alarms stay below a chosen rate. The test detects suppression that a short change to the model undoes, given enough forgotten answers that the remaining data does not imply. Audits of outputs, internal representations and weights form a strict hierarchy, and gradient unlearning in a model of factu
    
[^94]: 大脑中缺失还是记录中缺失？为何仅凭反向预测性无法判断

    Absent from the Brain or Absent from the Recording? Why Reverse Predictivity Alone Cannot Tell

    [https://arxiv.org/abs/2611.40116](https://arxiv.org/abs/2611.40116)

    该论文证明单次神经记录无法支持“大脑无法预测的模型单元即大脑所缺失之物”的反向预测性解释，因为反向分数受记录位点数量与噪声水平所决定的分辨率极限限制，反向预测的失败可能源于记录的局限而非大脑的真正缺失。

    

    将神经网络与大脑进行比较时，通常关注模型预测已记录大脑活动的准确程度。近期关于“反向预测性”的研究将这一问题反转，把大脑活动无法预测的模型单元视为“模型有而大脑无”的东西。我们证明，单次记录无法支持这种解释。我们表明，无论记录长度如何，都无法排除大脑中存在记录位点无法预测的单元的可能性。反向分数衡量的是大脑以超过记录分辨率极限的强度表达某单元的比例，而该分辨率极限取决于记录位点的数量及其噪声水平。因此，一个拥有完整模型的大脑可以被模型很好地预测，但它可能无法很好地预测模型，并表现出先前被认为是“缺失证据”的现象。我们建议为每个反向分数使用两个参考值……

    arXiv:2611.40116v1 Announce Type: cross  Abstract: Comparing neural networks and the brain focuses on how accurately the model can predict recorded brain activity. Recent research on reverse predictivity reverses this question, treating model units that brain activity fails to predict as things the model has but the brain lacks. We demonstrate that a single recording cannot support this interpretation. We show that regardless of the recording length, the possibility that the brain has a unit that the recorded sites fail to predict cannot be ruled out. Reverse scores measure the proportion of a unit that the brain expresses at an intensity exceeding the recording resolution limit, which depends on the number of recorded sites and their noise level. Therefore, a brain possessing the entire model can be predicted well by the model, but it may fail to predict the model well and exhibit phenomena previously considered evidence of absence. We suggest using two reference values for each rever
    
[^95]: PaperAnchor：信任写作代理，重新计算其数字

    PaperAnchor: Trust the Writing Agent, Recompute Its Numbers

    [https://arxiv.org/abs/2611.39561](https://arxiv.org/abs/2611.39561)

    提出PaperAnchor机制，让写作代理为论文中每个数字附带几行可从原始数据复算的Python“配方”，并通过Claude Code钩子在输入时自动重算验证；同时构建AnchorBench基准，发现LLM审稿人虽频繁引用错误数字却几乎不因此降低评分，凸显了数字自动核查的必要性。

    

    编码代理现在已经能够根据其代码仓库撰写研究论文，并在大语言模型（LLM）审稿人的指导下进行修改，然而这一循环中没有任何环节检查它们输入的数字是否确实来自数据。我们提出了PaperAnchor，一种在每次编辑时运行的检查机制。对于代理写下的每一个数字，代理还会编写一个简短的“配方”（recipe），即几行Python代码，用于从原始数据返回未四舍五入的数值，而一个Claude Code钩子会在数字输入的瞬间自动重新运行它。为了确定此类检查应当放置在何处，我们构建了AnchorBench，这是一个测试平台，包含近期的arXiv论文、真实代码仓库、人工核对的数字，以及被植入偏向论文自身方法的错误数据的论文，并将数字检查的五种放置方案与无检查及安慰剂对照进行了比较。当论文中五个数字出错时，LLM审稿人在超过十分之九的评审中会引用这些错误数字，但其评分最多只会降低约100分中的3分。作为一种工具提供给我们主要的写作代理时，该检查……

    arXiv:2611.39561v1 Announce Type: new  Abstract: Coding agents now write research papers from their repositories and revise them under a large language model (LLM) reviewer, yet nothing in this loop checks that the numbers they type follow from the data. We introduce PaperAnchor, a check that runs at each edit. For every number it writes, the agent also writes a short recipe, a few lines of Python that return the unrounded value from the raw data, and a Claude Code hook reruns it as soon as the number is typed. To find where such a check belongs, we build AnchorBench, a testbed of recent arXiv papers, real repositories, hand-checked numbers, and papers seeded with errors that favor the paper's own method, and we compare five placements of a number check against no check and a placebo. When five numbers are wrong, LLM reviewers quote them in more than nine of ten reviews, yet lower their score by at most about 3 points out of 100. Offered as a tool to our main writer, the check leaves a
    
[^96]: Scriptorium：一个撰写论文并在每次交接时进行核查的智能体团队

    Scriptorium: An Agent Team That Writes the Paper, Checking Every Hand-off

    [https://arxiv.org/abs/2611.39546](https://arxiv.org/abs/2611.39546)

    Scriptorium是一个由30个专业智能体组成的开源论文写作团队，通过在每次交接时用代码自动核查数字、引用、论断和图表，像实验室一样撰写出每个数字都可复现的CVPR格式论文，共拦截了85个错误。

    

    语言模型智能体现在能够将研究代码库转化为完整的论文，但读起来通顺的草稿并不等于正确的草稿：数字会偏离数据，引用描述的可能是一篇不相干的论文，论断超出实验所支持的范围，图表还会裁掉自己的标签。我们提出了Scriptorium，这是一个由30个专业智能体组成的开源团队，它像实验室一样撰写论文。其各团队并行工作，在下一个智能体接手之前，每次交接都会通过代码进行核查：数字从原始结果重新计算，引用与被引论文逐一对照阅读，论断根据数据所支持内容的账本进行审计，图表和页面则按实际印刷尺寸进行检查。对于顶级会议，Scriptorium会先学习该会议近期同主题论文的写作方式。基于一项小型研究和两项视觉研究，它撰写了所有数字均可重新计算的CVPR格式论文；其核查机制拦截了85个错误，并标记出了每一个被植入的错误……

    arXiv:2611.39546v1 Announce Type: new  Abstract: Language-model agents can now turn a research repository into a complete paper, but a draft that reads well is not a draft that is right: numbers drift from the data, citations describe a different paper, claims outgrow the experiments, and figures clip their own labels. We present Scriptorium, an open-source team of 30 specialist agents that writes the paper the way a lab would. Its teams work in parallel, and every hand-off is checked in code before the next agent builds on it: numbers recompute from the raw results, citations are read against the papers they cite, claims are audited against a ledger of what the data supports, and figures and pages are inspected at print size. For a top-tier venue, Scriptorium first learns how its recent papers on the same topic are written. From a small study and two vision studies it wrote CVPR-format papers in which every number recomputes; its checks stopped 85 errors and flagged every planted misc
    
[^97]: 跨节点、边与图层面的多智能体框架优化

    Multi-Agent Harness Optimization Across Node, Edge, and Graph

    [https://arxiv.org/abs/2611.38998](https://arxiv.org/abs/2611.38998)

    该论文提出了一种在节点（个体执行）、边（智能体间协作）和图（群体协调）三个层面对多智能体系统框架进行自动优化的方法，并解决了由此带来的失败诊断重复与约束候选爆炸两大挑战。

    

    多智能体系统（MAS）在解决复杂任务方面展现出强大潜力，但要实现这一潜力需要有效的智能体框架，这些框架在执行与协作方面施加了基础设施层面的约束。现有方法要么依赖人工设计（费时费力且依赖具体任务），要么依赖自动生成（可能忽视智能体间与群体层面的失败），同时都侧重于单个智能体的框架。因此，有效的多智能体系统框架必须覆盖个体执行（即节点）、智能体间协作（即边）以及群体协调（即图）三个层面。然而，将失败诊断与约束生成的自动优化循环直接扩展到这些层面会带来两大挑战：一是失败诊断重复，即同一个根本性失败通过其传播的症状被反复诊断；二是约束候选爆炸，即大量提出的修复方案会产生过度的（摘要在此处截断）

    arXiv:2611.38998v1 Announce Type: cross  Abstract: Multi-agent systems (MAS) show strong potential for complex task solving, but realizing this potential requires effective agent harnesses, which impose infrastructural constraints on execution and collaboration. Existing approaches rely on either manual design, which is labor-intensive and task-dependent, or automatic generation, which can overlook inter-agent and group-level failures, while emphasizing the individual agent harness. Effective MAS harnesses must therefore cover individual execution (i.e., node), inter-agent collaboration (i.e., edge), and group coordination (i.e., graph). However, directly extending the automatic optimization loop of failure diagnosis and constraint generation across these levels introduces two challenges: failure diagnosis duplication, where one underlying failure is repeatedly diagnosed through its propagated symptoms, and constraint candidate explosion, where numerous proposed repairs incur excessive
    
[^98]: 基于RAG的问答系统能保持中立吗？对政治倾向来源信息性偏见的选择性放大

    Can RAG-Based QA Stay Neutral? Selective Amplification of Informational Bias over Politically Framed Sources

    [https://arxiv.org/abs/2611.38590](https://arxiv.org/abs/2611.38590)

    该论文提出了事实级基准PoliFrameQA，揭示基于RAG的问答系统会从特定政治倾向的来源中选择性地继承并放大信息性偏见事实。

    

    当媒体文章有选择性地包含或强调某些事实以塑造读者的解读时，就会产生信息性偏见。这给检索增强生成（RAG）系统带来了风险：当检索到的文章呈现不同的政治倾向时，目前尚不清楚RAG系统是否会通过继承或放大来自特定来源的信息性偏见事实而表现出选择性偏见。我们提出了PoliFrameQA，这是一个用于分析基于RAG的问答系统中信息性偏见的事实级基准。每个问题都配有来自不同政治倾向的文章。对于每种倾向，我们仅基于该倾向的文章获得参考答案，将其分解为原子事实，并标注其中哪些事实反映了信息性偏见框架。为了扩展标注规模，我们提出了一个用于识别信息性偏见事实的两阶段流水线。在采用开源与闭源大语言模型的RAG系统上进行的实验表明……

    arXiv:2611.38590v1 Announce Type: cross  Abstract: Informational bias arises when media articles selectively include or emphasize facts to shape readers' interpretations. This poses risks for retrieval-augmented generation (RAG) systems: when retrieved articles present divergent political leanings, it remains unclear whether RAG systems exhibit selective bias by inheriting or amplifying informationally biased facts from particular sources. We introduce PoliFrameQA, a fact-level benchmark for analyzing informational bias in RAG-based question answering. Each question is paired with articles from different political leanings. For every leaning we obtain a reference answer grounded in that leaning's article alone, decompose it into atomic facts, and annotate which of those facts reflect informationally biased framing. To scale annotation, we propose a two-stage pipeline for identifying informationally biased facts. Experiments on RAG systems with open- and closed-source LLMs show that the
    
[^99]: SpatialToM：面向具身空间智能的多智能体心智理论建模

    SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence

    [https://arxiv.org/abs/2611.36849](https://arxiv.org/abs/2611.36849)

    该论文提出了基于VirtualHome构建的具身空间心智理论基准SpatialToM，通过感知、认知、行动三个层级的14种任务类型和1,172个问题，评估视觉语言模型从他人视角、观察历史和行动中重构心理状态并实现多智能体协调的能力。

    

    空间智能不仅仅是自我中心的，它本质上是主体间的：它产生于我们所感知的世界与其他智能体不可见的世界无缝衔接之处。我们提出了SpatialToM，这是一个具身空间心智理论基准，其中智能体必须从空间视角、观察历史和目标导向的行动中重构他人的心理状态。SpatialToM将14种任务类型组织为三个层级：(L0) 感知，即关于视角和可见性的推理；(L1) 认知，即归因和整合他人的知识与信念；(L2) 行动，即利用这些推理进行引导和多智能体协调。SpatialToM构建于VirtualHome之中，包含1,172个基于智能体独特感知、认知和行动经验的问题。对最先进视觉语言模型（VLM）的评估表明，显式记忆和更密集的观察在空间定位和知识等方面提供了选择性增益（原文摘要在此处截断）。

    arXiv:2611.36849v1 Announce Type: cross  Abstract: Spatial intelligence is not merely egocentric, but fundamentally intersubjective: it emerges where our perceived world and the unseen worlds of other agents seamlessly interlock. We introduce SpatialToM, a benchmark for embodied spatial theory of mind, where agents must reconstruct others' mental states from spatial perspectives, observation histories, and goal-directed actions. SpatialToM organizes 14 task types into three hierarchical tiers: (L0) Perception, reasoning about perspective and visibility; (L1) Cognition, attributing and integrating others' knowledge and beliefs; and (L2) Action, leveraging these inferences for guidance and multi-agent coordination. Built in VirtualHome, SpatialToM comprises 1,172 questions grounded in agents' distinct perceptual, cognitive and active experiences. Evaluation of state-of-the-art VLMs reveals that explicit memory and denser observations offer selective gains in spatial grounding and knowled
    
[^100]: 当墨水遇上像素：面向人工修正金融文档的基于视觉语言模型的意图感知OCR

    When Ink Meets Pixel: Intent-Aware OCR with VLMs for Human-Corrected Financial Documents When Ink Meets Pixel: Intent-Aware OCR with VLMs for Human-Corrected Financial Documents

    [https://arxiv.org/abs/2611.32446](https://arxiv.org/abs/2611.32446)

    该论文提出“意图感知OCR”新任务，构建了包含1,600份金融文档、5,700余个视觉意图标注的DocIntent数据集及IntentBench评测基准，并训练出DocIntentOCR视觉语言模型，使OCR系统能够理解文档上的人工修正标记（如箭头、删除线等）并生成修正后的转录文本。

    

    文档上的人工标注（如箭头、插入符号、删除线和插入内容）表达了修正意图，然而现有的OCR和文档理解系统将这些标记视为视觉噪声而非语义编辑操作。我们提出了意图感知OCR（intent-aware OCR）这一新任务，即通过联合推理原始文档内容和传达编辑意图的视觉意图线索（手写或数字形式）来生成修正后的转录文本。为支持这一任务设定，我们提出了DocIntent，一个包含1,600份金融文档的多模态数据集，其中包含超过5,700个标注的视觉意图线索，每个线索均与布局感知、意图解析后的OCR目标相配对。我们进一步引入了IntentBench，一个包含216份文档的基准测试集，旨在评估模型在多样化真实世界标注条件下的鲁棒性。利用DocIntent，我们在直接意图监督下针对修正后的转录文本微调了DocIntentOCR，这是一套包含30亿和70亿参数规模的视觉语言模型。

    arXiv:2611.32446v1 Announce Type: new  Abstract: Human annotations on documents (such as arrows, carets, strikethroughs, and insertions) express corrective intent yet existing OCR and document understanding systems treat these marks as visual noise rather than semantic edit operations. We introduce intent-aware OCR, the task of generating corrected transcriptions by jointly reasoning over original document content and visual intent cues (handwritten or digital) that convey edit intent. To support this setting, we present DocIntent, a multimodal dataset of 1,600 financial documents with over 5,700 annotated visual intent cues, each paired with layout-aware, intent-resolved OCR targets. We further introduce IntentBench, a 216-document benchmark designed to evaluate model robustness under diverse real-world annotation conditions. Leveraging DocIntent, we fine-tune DocIntentOCR, a suite of 3B and 7B parameter vision-language models, under direct intent supervision on corrected transcriptio
    
[^101]: 干预修复的是哪种失败？智能体干预何时有效，自进化技能又何时停滞

    Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall

    [https://arxiv.org/abs/2611.29290](https://arxiv.org/abs/2611.29290)

    该论文通过覆盖九大基准、四个模型与近90万条轨迹的匹配因子实验，系统揭示了智能体干预（技能、框架、推理预算）之间存在交互而非简单叠加效应，并证明应根据系统遗留的失败类型（知识缺失对应更强模型、执行错误对应更丰富框架）来选择修复手段。

    

    一项能改善某个智能体的干预措施可能会破坏另一个智能体，而在此基础上叠加更强的框架也未必能修复损害。技能、框架和额外推理预算等智能体干预措施，通常只被归功于在单一设置下测得的一个平均增益。我们转而追问：每种干预何时有效，以及它究竟修复了哪种失败。一项匹配的因子分析研究涵盖九个基准、四个模型、四种技能条件、四个框架层级和三种预算，共近90万条轨迹，每次只改变一个维度。结果显示：没有哪种配置在所有情况下都是最优的；干预措施之间是相互作用而非简单叠加；框架可能吸收技能的增益、挽救技能导致的失败，或使增益保持不变。当前系统遗留的失败类型指向了对应的修复手段：知识缺失应换用更强的模型，执行错误应采用更丰富的框架。然而反馈并不等于恢复：匹配的恢复机制主要修复的是那些留下可见……（原文在此处截断）

    arXiv:2611.29290v1 Announce Type: cross  Abstract: An intervention that improves one agent can break another, and adding a stronger harness on top need not repair the damage. Agent interventions such as skills, harnesses, and extra inference budget are nonetheless usually credited with one average gain, measured under one setup. We ask instead when each intervention helps and which failure it repairs. A matched factorial study over nine benchmarks, four models, four skill conditions, four harness levels, and three budgets, with nearly 0.9 million trajectories, changes one axis at a time. No configuration is best everywhere, interventions interact rather than add, and a harness can absorb a skill's gain, rescue a failure the skill causes, or leave the gain intact. The failure left by the current system points to the fix: missing knowledge to a stronger model, execution errors to a richer harness. Yet feedback is not recovery: a matched recovery repairs mainly failures that leave a visib
    
[^102]: 语言模型的物理学：第4.2部分，在合成预训练与现实共鸣的规模下研究Canon层

    Physics of Language Models: Part 4.2, Canon Layers at Scale where Synthetic Pretraining Resonates in Reality

    [https://arxiv.org/abs/2611.24963](https://arxiv.org/abs/2611.24963)

    在1-2T词元的大规模预训练中，Canon层通过局部词元混合持续提升Transformer性能（8B下节省约30%预训练词元），且加上Canon后最简单的门控线性注意力模型即可匹敌Gated DeltaNet并超越Mamba2。

    

    标准基准测试能否察觉到真正重要的架构差异？我们通过64次从零开始的预训练实验来研究这一问题，涵盖Transformer和三个线性模型家族，参数规模为1.3B至8B，训练数据为1-2T的Nemotron-CC词元，每次8B规模的训练成本约为10万美元。在学术规模的预训练中（1.3B参数、100B词元），经过精心调优后，架构之间的差异几乎可以完全消失。而在1-2T词元的规模下，这些差异变得可以测量：Canon层通过增加局部词元混合，能够持续提升Transformer的性能——在8B参数下，达到相同MMLU准确率可节省约30%的预训练词元。我们还提出了GLA5和GDN2，通过低秩输出门控分别改进了门控线性注意力和Gated DeltaNet。令人惊讶的是，加上Canon之后，最简单的线性模型——门控线性注意力，即使在8B/1T的规模下也能匹敌Gated DeltaNet并超越Mamba2。因此，Gated DeltaNet和Mamba2的额外机制可能只是起到了……

    arXiv:2611.24963v1 Announce Type: cross  Abstract: Do standard benchmarks see the architectural differences that matter? We study it with 64 from-scratch pretraining runs of Transformers and three linear-model families at 1.3-8B parameters on 1-2T Nemotron-CC tokens, at a cost of roughly 100k USD per 8B run.   In academic-scale pretraining (1.3B parameters, 100B tokens), architectural differences can all but disappear when the models are carefully tuned. Instead, at 1-2T tokens they become measurable: Canon layers, which add local token mixing, consistently improve Transformers, saving about 30% of pretraining tokens for the same MMLU accuracy at 8B. We also introduce GLA5 and GDN2, which improve gated linear attention and Gated DeltaNet with low-rank output gates. Surprisingly, with Canon, the simplest linear model, gated linear attention, matches Gated DeltaNet and outperforms Mamba2 even at 8B/1T. Therefore, the extra machinery of Gated DeltaNet and Mamba2 may do little more than mi
    
[^103]: 多语言自监督语音编码器对句子意义了解多少？

    What Do Multilingual Self-Supervised Speech Encoders Know About Sentence Meaning?

    [https://arxiv.org/abs/2611.17686](https://arxiv.org/abs/2611.17686)

    该研究通过将冻结语音表示线性映射到文本嵌入空间并进行跨模态检索，首次大规模评估了自监督语音模型在76种语言中的句子级语义可解码性，发现语义可访问性在语言间高度不均衡、参数扩展偏向高资源语言，且ASR调优虽提升语义可解码性却降低了表示的语言无关性。

    

    自监督语音模型（S3Ms）已经扩展到支持数千种语言和数百万小时的音频，然而人们对这些模型如何跨语言组织语义知识仍然知之甚少。在这项工作中，我们在覆盖76种语言的大规模多语言S3Ms中探测句子级语义，方法是将冻结的语音表示通过线性映射转换到冻结的文本嵌入空间，并通过跨模态检索进行评估。研究发现：句子意义是线性可访问的，但在不同语言和资源层级之间高度不均衡。跨语言探测在探测训练中从未见过的语言上能够匹敌特定语言的探测效果，但每个模型自身单语言的可解码性并不能预测其跨语言迁移能力。在OmniASR wav2vec系列中，从3亿到70亿的参数扩展不成比例地使高资源语言受益，而ASR调优显著提升了语义可解码性，同时使表示更加偏向语言特异性。然而，语义内容与（摘要在此处截断）

    arXiv:2611.17686v1 Announce Type: new  Abstract: Self-supervised speech models (S3Ms) have been scaled up to thousands of languages and millions of hours of audio, yet little is known about how these models structure semantic knowledge across languages. In this work, we probe sentence-level semantics in massively multilingual S3Ms across 76 languages, using linear maps from frozen speech representations into a frozen text embedding space, evaluated by cross-modal retrieval. Sentence meaning is linearly accessible but highly uneven across languages and resource tiers. Cross-lingual probes can match language-specific probes on languages never seen in probe training, but per-model monolingual decodability does not predict transfer. Within the OmniASR wav2vec family, scaling from 300M--7B disproportionately benefits high-resource languages, and ASR tuning sharply improves semantic decodability while making representations more language-specific. However, semantic content is entangled with 
    
[^104]: 我们即我们的记忆：面向长期角色对话的心理状态驱动记忆

    We Are What We Remember: Mental-State-Driven Memory for Long-Term Character Dialogue

    [https://arxiv.org/abs/2611.16223](https://arxiv.org/abs/2611.16223)

    提出受认知心理学自我记忆系统启发的MindMem框架，通过异步将共同经历整合为角色、用户及关系的心理状态来驱动主动式记忆推理与用户需求预测，并引入MemReal-Bench基准评估超越事实回忆的历史敏感对话适应性。

    

    人类对话中的共同历史不仅仅是一个事实存储库，更是不断演进的关系与相互理解的基础。然而，主流的对话记忆系统依赖于对外部事实库的被动语义相似度检索，经常检索到主题相似的记录，却遗漏了在关系层面至关重要的经历。受认知心理学中自我记忆系统（Self-Memory System, SMS）的启发，我们提出了MindMem——一个由心理状态驱动的记忆框架，它能够异步地将共同经历整合为与源头关联的、关于角色、用户以及二者关系的心理状态。在每一轮对话中，一个专门的心理状态推理器（Mind）会结合这些持续存在的心理状态，以预测用户潜在的需求、形成主动的意图，并找回表层匹配所忽视的支持性情节证据。为了评估超越事实回忆的历史敏感适应性，我们引入了MemReal-Bench，这是一个纵向（摘要内容在此处被截断）

    arXiv:2611.16223v2 Announce Type: replace  Abstract: Shared history in human dialogue is not merely a repository of facts, but the foundation of evolving relationships and mutual understanding. However, mainstream conversational memory systems rely on passive semantic similarity over external fact stores, frequently retrieving topically similar records while missing relationally pivotal experiences. Inspired by cognitive psychology's Self-Memory System (SMS), we propose MindMem, a mental-state-driven memory framework that asynchronously consolidates shared experiences into source-linked mental states of the character, the user, and their relationship. At each turn, a specialized mental-state reasoner (Mind) contextualizes these persistent states to anticipate latent user needs, form proactive intentions, and recover supporting episodic evidence that surface-level matching overlooks. To evaluate history-sensitive adaptation beyond factual recall, we introduce MemReal-Bench, a longitudin
    
[^105]: AROMA：面向自适应表征的多模态激活，用于视觉-语言模型控制

    AROMA: Adaptive Representation-Oriented Multimodal Actuation for Vision-Language Model Control

    [https://arxiv.org/abs/2611.15041](https://arxiv.org/abs/2611.15041)

    AROMA框架将冻结视觉-语言模型中经因果验证的组件转化为控制器，通过闭式等范数校准和最小努力激活（MEA）等方法弥合了从行为定位到有效控制之间的三个关键差距，并在视觉计数任务上取得显著提升。

    

    机理可解释性可以定位视觉-语言模型（VLM）在何处计算某种行为，但定位本身并不能直接带来控制能力。我们提出AROMA（Adaptive Representation-Oriented Multimodal Actuation，面向自适应表征的多模态激活），这是一个将冻结VLM中经过因果验证的组件转化为控制器的框架，并以视觉计数任务为例来识别并弥合定位与有效控制之间的三个差距。敏感性不等于能量：在Llama-3.2-11B-Vision-Instruct的一个交叉注意力头中，128个维度中仅有4个维度承载了89.8%的基数敏感性，却只占9.5%的激活能量；一种闭式等范数校准方法无需增益搜索即可纠正由此产生的欠驱动问题（在新生成的数据上提升8.0个百分点），并在相同位移条件下优于均值差异方向和PCA方向。局部性不等于全局有效性：一阶预测对小幅编辑几乎精确，但在大规模干预时并不成立；最小努力激活（MEA）通过重新线性化……（摘要在此处被截断）

    arXiv:2611.15041v2 Announce Type: replace-cross  Abstract: Mechanistic interpretability can localize where a vision-language model (VLM) computes a behavior, but localization does not by itself yield control. We introduce AROMA (Adaptive Representation-Oriented Multimodal Actuation), a framework that turns a causally validated component of a frozen VLM into a controller, and use visual counting to identify and close three gaps between localization and useful control. Sensitivity is not energy: in a cross-attention head of Llama-3.2-11B-Vision-Instruct, four of 128 dimensions carry 89.8% of cardinality sensitivity but 9.5% of activation energy; a closed-form equal-norm calibration corrects the resulting under-actuation without gain search (+8.0 pp on newly generated data) and outperforms mean-difference and PCA directions at matched displacement. Local is not finite: first-order predictions are near-exact for small edits but not at scale; Minimal-Effort Actuation (MEA), which re-lineari
    
[^106]: 模糊块边界：面向高效扩散语言模型的重叠块去噪

    Blurring the Block Boundaries: Overlapping Block Denoising for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2611.14387](https://arxiv.org/abs/2611.14387)

    本文提出B3方法，通过在共享前向传播中并行精炼两个块来模糊块边界，实现无需训练和超参数调整的扩散语言模型加速，同时保持生成质量。

    

    扩散语言模型（DLMs）已成为自回归模型在延迟敏感任务中的有效替代方案，能够实现更快的token生成。最近的进展采用具有自编辑能力的块扩散方法，其中每个块在进入下一个块之前迭代地精炼token。然而，每个块的速度受限于其最慢的token，且下一个块必须等待它完成后才能开始。我们提出了模糊块边界（B3），这是一种新颖的方法，可以在共享的前向传播中并行精炼两个块。B3能够动态地自我校准，只有当模型准备好开始生成下一个块时才会开启它。这是一种无需训练、无需超参数调整的加速方法，可以无缝集成到任何自编辑块扩散模型中。在最先进的扩散语言模型上、跨越不同任务和难度级别的10个多样化数据集上进行评估，B3在实现同等生成质量的同时获得了11.5-1...（原文摘要截断）

    arXiv:2611.14387v1 Announce Type: cross  Abstract: Diffusion Language Models (DLMs) have emerged as effective alternatives to autoregressive models for latency-critical tasks, enabling faster token generation. Recent advances employ block diffusion with self-editing capabilities, where each block refines tokens iteratively before advancing to the next one. Yet each block is only as fast as its slowest token, and the next block cannot start before it. We suggest Blurring the Block Boundaries (B3), a novel method with which two blocks are refined in parallel within a shared forward pass. B3 calibrates itself on the fly, opening the next block only once the model is ready to start generating it. It is a training-free and hyperparameter-free acceleration method which seamlessly integrates within any self-editing block diffusion model. Evaluated on state-of-the-art DLMs across 10 diverse datasets spanning varied tasks and difficulty levels, B3 results in on par generation quality and 11.5-1
    
[^107]: 停止手工打造你的引擎！GenDB-V：迈向AI生成且经形式化验证的数据库系统

    Stop Handcrafting Your Engine! GenDB-V: Towards AI-Generated and Formally Verified Database Systems

    [https://arxiv.org/abs/2611.02779](https://arxiv.org/abs/2611.02779)

    GenDB-V提出利用AI智能体自动生成针对特定硬件和工作负载优化、并经形式化验证保证正确性的数据库引擎，以解决数据库系统手工开发成本高昂和正确性难以保障的两大长期难题。

    

    五十多年来，数据库社区开发了多种成功的引擎来回答两个根本问题：如何让数据库系统运行得更快，以及如何确保其正确性？这些引擎的经验表明，性能取决于硬件和工作负载。随着两者随时间不断变化，我们不得不反复重新设计和重建数据库系统，这是一个耗时且代价高昂的过程。正确性则是另一个长期存在的挑战：尽管经历了多年的开发和测试，最近的研究仍在成熟的数据库引擎中不断发现错误结果类缺陷。为解决这些问题，我们提出了GenDB-V，一个使AI智能体能够自动合成数据库引擎的系统，这些引擎针对特定硬件和工作负载进行专门化以获得性能，并经过形式化验证以保证正确性。GenDB-V支持SQL模板的专门化实现，以及接受所支持SQL子集中任意查询的通用引擎。首先，我们开发

    arXiv:2611.02779v1 Announce Type: cross  Abstract: For over 50 years, the database community has developed a wide range of successful engines to answer two fundamental questions: how can database systems run faster, and how can we ensure their correctness? Experience with these engines shows that performance depends on hardware and workloads. As both change over time, we repeatedly redesign and rebuild database systems, a time-consuming and expensive process. Correctness remains another long-standing challenge: recent studies continue to uncover wrong-answer bugs even in mature database engines, despite years of development and testing. To address these, we present GenDB-V, a system that enables AI agents to synthesize database engines specialized to hardware and workloads for performance, and formally verified for correctness. GenDB-V supports specialized implementations of SQL templates and general-purpose engines that accept any query within a supported SQL subset. First, we develop
    
[^108]: 小型编码智能体如何使用代码图与嵌入？

    How Do Small Coding Agents Use Code Graphs and Embeddings?

    [https://arxiv.org/abs/2610.33958](https://arxiv.org/abs/2610.33958)

    研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。

    

    编码智能体被赋予嵌入搜索和代码图工具，其前提假设是：仓库的结构信息是模型本身所缺乏、需要由工具来提供的。我们在 SWE-bench Verified 上使用小型开源权重模型检验这一前提，并依据一项配套论文所定义和验证的确定性跳数深度（即从议题中提及的代码到黄金补丁所修改代码之间的最短代码图路径）对任务进行分层。首先，我们在深度均衡的 160 个任务子集以及全部 500 个任务上，对定位智能体的工具集进行消融实验（仅 grep；+嵌入搜索；+图工具；全部），共涉及十个模型（六个规模从 0.6B 到 32B 的 Qwen3，每个规模五种解码方式，一个 FP8 对照，以及三个 Gemma 4 规模；共计 7.9 万个回合）。结构化工具使 Qwen3-8B 和 Gemma 4 E4B 的仅 grep 准确率翻倍；其增益在 1.7B-4B 规模达到 17-21 个百分点的峰值，而在 32B 时降至 4-5 个百分点（参数量每翻倍，几率比为 0.77-0.82）。从 8B 起，该增益中约有一半来自 t……（原文摘要在此处截断）

    arXiv:2610.33958v1 Announce Type: cross  Abstract: Coding agents are given embedding search and code-graph tools on the premise that a repository's structure is something the model lacks and the tool supplies. We test that premise on SWE-bench Verified with small open-weight models, stratifying tasks by a deterministic hop depth (the shortest code-graph path from code the issue mentions to code the gold patch changes) that a companion paper defines and validates. First, we ablate a localization agent's tool set (grep only; +embedding search; +graph tools; all) on a depth-balanced 160-task split and on all 500 tasks for ten models (six Qwen3 sizes from 0.6B to 32B with five decodings each, an FP8 control, three Gemma 4 sizes; 79k episodes). Structured tools double grep-only accuracy for Qwen3-8B and Gemma 4 E4B; their gain peaks at 17-21 points at 1.7-4B and falls to 4-5 points at 32B (odds ratio 0.77-0.82 per doubling of parameters). From 8B up, about half of that gain is the form of t
    
[^109]: 基于记录推导的安全偏好监督审计

    Auditing Safety Preference Supervision with Recorded Derivations

    [https://arxiv.org/abs/2610.27266](https://arxiv.org/abs/2610.27266)

    该论文提出符号化偏好标注方法，通过记录属性分类、明确规则和固定判定排序，使每个安全偏好标签都能从存储的推导过程中重新计算验证，从而实现对偏好监督的可审计性。

    

    偏好标签用于对齐模型训练，但其背后的判断难以检查或验证。在本文中，我们研究了当中间决策被记录时如何对偏好构建过程进行检查，以及其中哪些部分仍然存在不确定性。我们提出了符号化偏好标注，这是一种由预训练语言模型对提示词和响应的预定义属性进行分类的方法。明确的规则为响应分配判定结果，固定的判定排序决定偏好标签。每个偏好标签都具有可记录的推导过程：响应判定和偏好标签可以从存储的属性分配、规则和判定排序中重新计算得出，而无需重新运行语言模型。在由人工标注者标注的200个提示词上，语言模型为192个提示词生成了有效的结构化输出。全部八次解析失败都发生在被标记为有害的自残提示词子集中。使用465个偏好对，我们训练……

    arXiv:2610.27266v1 Announce Type: cross  Abstract: Preference labels align model training, but the judgments behind them are difficult to inspect or verify. In this paper, we examine how preference construction can be checked when intermediate decisions are recorded, and which of them remain uncertain. We present Symbolic Preference Labeling, a method in which a pretrained language model classifies predefined attributes of prompts and responses. Explicit rules assign response verdicts, and a fixed verdict ranking determines the preference label. Each preference label has a recorded derivation: the response verdicts and preference label can be recomputed from the stored attribute assignments, rules, and verdict ranking without rerunning the language model. On 200 prompts annotated by human raters, the language model produces valid structured outputs for 192 prompts. All eight parsing failures occur in the subset of self-harm prompts marked as harmful. Using 465 preference pairs, we trai
    
[^110]: 重复条件下的复制：从前缀匹配到位置哈希

    Copying Under Repetition: From Prefix Matching to Position Hashing

    [https://arxiv.org/abs/2610.26722](https://arxiv.org/abs/2610.26722)

    本文提出利用小素数周期的VO旋转位置编码并结合中国剩余定理，证明了两层Transformer能在任意重复字符串下实现精确复制并正确终止，同时给出了顺序有限精度下复制的不可能性证明。

    

    前沿大语言模型（LLM）几乎能够完美复制随机文本，但在处理长段重复字符时却常常出现过度复制或截断的问题。在重复字符串中，匹配局部内容不再能可靠地判断复制应从何处继续或何时停止。然而，我们证明了一个具有 $O(\log\log N)$ 位精度和 $O(\log N/\log\log N)$ 宽度的两层 Transformer 能够复制直到设计上限 $N$ 的任意字符串，并在任意重复情况下正确终止。我们采用具有小素数周期的 RoPE 风格的注意力值与输出旋转（VO-旋转），以对这些素数取模的方式编码到分隔符锚点的距离。根据中国剩余定理，这些周期性编码共同区分了所有所需的距离，使得单一检索规则即可选择下一个源 token 或结束标记。相比之下，我们证明了在顺序有限精度下复制的一个与宽度无关的不可能性结果。

    arXiv:2610.26722v2 Announce Type: replace-cross  Abstract: Frontier LLMs can copy random text almost flawlessly, yet they often overrun or truncate long blocks of repeated characters. In repeated strings, matching local content no longer reliably identifies where copying should continue or when it should stop. Nevertheless, we show that a two-layer transformer with $O(\log\log N)$-bit precision and $O(\log N/\log\log N)$ width can copy every string up to a chosen design horizon $N$ and terminate correctly under arbitrary repetition. We use RoPE-style rotations of attention values and outputs (VO-rotations) with small prime periods to encode distances from delimiter anchors modulo those primes. By the Chinese Remainder Theorem, these periodic encodings jointly distinguish all required distances, allowing one retrieval rule to select either the next source token or the end marker. In contrast, we prove a width-independent impossibility result for copying under sequential finite-precision
    
[^111]: 语言模型具有可解释的叙事机制

    Language Models Have Interpretable Narrative Mechanisms

    [https://arxiv.org/abs/2610.12989](https://arxiv.org/abs/2610.12989)

    该研究在多个语言模型中识别出激活与文本叙事性相关的注意力头、MLP神经元和稀疏自编码器特征，并通过消融实验提供了这些叙事相关组件因果性地影响模型行为（尤其是故事补全和叙事问答任务）的证据。

    

    我们研究语言模型中是否包含有助于表征叙事性的内部组件，叙事性指文本展现叙事特征的程度。在GPT-2-Small、Gemma-2-2B和Llama-3.1-8B三个模型中，我们识别出了激活与叙事性相关的注意力头、MLP神经元以及稀疏自编码器特征。消融选定的神经元和特征集合后，高叙事性文本的下一个词预测损失比低叙事性文本增加得更多，并且开放式生成文本的叙事性随之降低。在下游基准测试中，最大的影响出现在故事补全和叙事问答任务上，尽管这些影响因模型和语言而异；而在虚构和幻觉基准测试上的结果则好坏参半。这些发现为选定的叙事相关组件集合对模型行为有实际贡献提供了因果证据，同时它们的内部组织方式、与叙事理论的关系以及更广泛的……（摘要在此处截断）

    arXiv:2610.12989v1 Announce Type: new  Abstract: We investigate whether language models contain internal components that contribute to representing narrativity, the degree to which a text exhibits narrative properties. Across GPT-2-Small, Gemma-2-2B, and Llama-3.1-8B, we identify attention heads, MLP neurons, and sparse autoencoder features whose activations correlate with narrativity. Ablating selected neuron and feature sets increases next-token prediction loss more for high-narrativity than for low-narrativity texts, and reduces the narrativity of open-ended generations. On downstream benchmarks, the largest effects occur in story completion and narrative question answering, although they vary across models and languages; results on confabulation and hallucination benchmarks are mixed. These findings provide causal evidence that selected sets of narrative-associated components contribute to model behaviour, while their internal organisation, relation to narrative theory, and broader
    
[^112]: 基础模型可以借助训练数据中的线索进行推理

    Base Models Can Reason By Taking a Cue From Training Data

    [https://arxiv.org/abs/2610.06851](https://arxiv.org/abs/2610.06851)

    固定响应开头的特定词元提示即可让基础模型的推理性能媲美强化学习训练后的模型，研究还通过因果数据干预证明这种推理能力源于训练数据中形成的词元关联，并可将任意词元改造成有效的推理提示。

    

    本文研究了训练数据如何在基础模型响应开头的词元与随后的推理行为之间建立关联。首先，我们证明固定特定的起始词元提示，就能使基础模型在数学和编程任务上的表现与其经强化学习（RL）训练的对应模型相媲美。例如，提示".\n\nOkay"将Olmo-3-7B在MATH-500上的pass@1准确率从42%提升至78%，而"Alright,"将Qwen3-14B的准确率从72%提升至87%。其次，强化学习使这些提示更容易出现，而固定这些提示能够恢复其相对于基础模型的大部分性能增益。第三，我们将词元提示对推理的影响追溯到训练数据本身。我们通过因果数据干预，将任意单词（如"chicken"）转化为有效的推理提示，或消除现有提示的作用。类似的编辑使得提示指令"Think duck duck goose"与"Think step by step"同样有效。

    arXiv:2610.06851v2 Announce Type: replace-cross  Abstract: In this paper, we study how training data creates associations between the tokens at the start of a base model's response and the reasoning behavior that follows. First, we demonstrate that fixing particular starting token cues makes a base model's performance competitive with that of its reinforcement learning (RL)-trained counterparts on math and coding. For instance, the cue ".\n\nOkay" raises Olmo-3-7B's MATH-500 pass@1 accuracy from 42% to 78%, while "Alright," raises Qwen3-14B's from 72% to 87%. Second, RL makes these cues more likely, while fixing them recovers much of its performance gain over the base model. Third, we trace the reasoning effects of token cues to the training data. We perform causal data interventions to turn an arbitrary word, such as "chicken", into an effective reasoning cue, or remove an existing cue's effect. A similar edit makes the prompt instruction "Think duck duck goose" as effective as "Think
    
[^113]: InfiMed2：基于上下文证据与稳定性感知监督的通用医学多模态基础模型

    InfiMed2: A Generalist Medical Multimodal Foundation Model from Contextual Evidence and Stability-Aware Supervision

    [https://arxiv.org/abs/2609.34798](https://arxiv.org/abs/2609.34798)

    提出InfiMed2系列通用医学多模态基础模型（4B/27B），通过分阶段感知的数据设计与55.68B token高质量语料库，解决了医学持续预训练与后训练中数据效用变化及解释性监督不足的难题。

    

    近期的医学多模态模型受益于更大的语料库、更广泛的模态覆盖以及更强的面向推理的训练，然而在持续预训练（CPT）和后训练阶段进行有效的数据设计仍然充满挑战。医学数据源在结构、粒度和信息密度上差异显著，并且随着训练从广泛的知识获取过渡到后期巩固阶段，其效用也在不断变化。与此同时，后训练阶段通常以短文本视觉问答为主，难以为信息丰富且答案一致的解释提供充分的监督。我们提出了InfiMed2，一个包含4B和27B参数的通用医学多模态基础模型系列，其核心创新是分阶段感知的数据设计。我们通过针对特定数据源的处理方式，构建了一个55.68B token的语料库，将广泛的临床知识与富含上下文的生物医学视觉证据相结合。我们的CPT流程首先适配视觉编码器，然后构建……（原文摘要在此处截断）

    arXiv:2609.34798v2 Announce Type: replace  Abstract: Recent medical multimodal models have benefited from larger corpora, broader modality coverage, and stronger reasoning-oriented training, yet effective data design across continued pretraining (CPT) and post-training remains challenging. Medical sources vary substantially in structure, granularity, and information density, and their utility shifts as training progresses from broad knowledge acquisition to late-stage consolidation. Meanwhile, post-training is often dominated by short-form visual question answering, providing limited supervision for informative and answer-consistent explanations. We introduce InfiMed2, a family of 4B and 27B generalist medical multimodal foundation models built around stage-aware data design. We curate a 55.68B-token corpus that combines broad clinical knowledge with context-rich biomedical visual evidence through source-specific processing. Our CPT pipeline first adapts the vision encoder, then builds
    
[^114]: 评估机器翻译对话中的交际成功度

    Evaluating Communicative Success in Machine-Translated Conversation

    [https://arxiv.org/abs/2609.19885](https://arxiv.org/abs/2609.19885)

    该论文提出了一个可复用的三层评估框架，从语义、语用和文化-社会三个维度衡量机器翻译口译智能体的对话交际成功度，突破了传统只测句子忠实度的评估局限。

    

    基于机器翻译（MT）构建的口译智能体越来越多地介入不共享语言的人们之间的实时对话，然而我们仍然使用为孤立句子设计的指标来评估它们，这些指标衡量的是忠实度，而非交际是否成功。我们引入了一个可复用的三层检查表-评判框架，从语义、语用和文化-社会维度评估口译中介的对话，涵盖忠实度指标未能衡量的自然性、意图和社会适宜性。该框架既可在单轮设置中运行，也可在交互式多轮设置中运行，在多轮设置中，模拟用户会随着对话的展开回复翻译后的消息，并且每一轮都与对话整体一同被评分。我们通过受控扰动、跨评判者比较和人工标注对该框架进行了广泛验证。我们的主要单轮基准测试评估了横跨阿拉伯语、孟加拉语等语言的10种口译设置，……

    arXiv:2609.19885v1 Announce Type: new  Abstract: Interpreter agents built on machine translation (MT) increasingly mediate live conversation between people who do not share a language, yet we still evaluate them with metrics built for isolated sentences, which measure fidelity rather than whether communication succeeds. We introduce a reusable three-layer checklist-and-judge framework that evaluates interpreter-mediated conversation across semantic, pragmatic, and cultural-social dimensions, covering the naturalness, intent, and social appropriateness that fidelity metrics leave unmeasured. It runs in both single-turn and interactive multi-turn settings, where simulated users reply to translated messages as the conversation unfolds and each turn is scored alongside the conversation as a whole. We extensively validate it through controlled perturbations, cross-judge comparisons, and human annotations. Our main single-turn benchmark evaluates 10 interpreter setups across Arabic, Bengali,
    
[^115]: BEACON：面向网络威胁情报的行为锚定跨源知识图谱构建

    BEACON: Behavior-Anchored Cross-Source Knowledge Graph Construction for Cyber Threat Intelligence

    [https://arxiv.org/abs/2608.28394](https://arxiv.org/abs/2608.28394)

    该论文提出BEACON，创新性地以映射到MITRE ATT&CK的攻击行为作为锚点，将不同来源报告中的实体和失陷指标统一到同一规范空间，实现跨源网络威胁情报知识图谱的自动构建。

    

    网络威胁情报（CTI）是现代网络防御的基础，然而其中大部分内容以非结构化报告的形式存在，其数量和异构性远超人工分析的能力，这促使研究者探索从CTI报告中自动构建知识图谱的方法。然而，现有方法主要在单一报告内提取部分信息，跨源场景尚未被探索——在该场景下，同一威胁可能被赋予互不相关的名称。我们的关键洞察是：攻击行为一旦映射到MITRE ATT&CK（一个标准化的攻击技术目录），就可以锚定报告的其余部分。攻击行为是报告所描述的对抗性动作，而上下文实体（如威胁行为者、攻击活动和受影响的产品）以及失陷指标（IoCs，如IP地址）则是这些行为的参与者和痕迹。将它们附加到这些锚点上，可以把每个单报告图谱置于同一个规范空间中。我们在B（原文在此截断）

    arXiv:2608.28394v1 Announce Type: cross  Abstract: Cyber threat intelligence (CTI) is foundational to modern cyber defense, yet much of it resides in unstructured reports whose volume and heterogeneity far exceed manual analysis, motivating research on automatically constructing knowledge graphs from CTI reports. However, existing approaches mainly extract partial information within a single report, leaving the cross-source setting unexplored, where the same threat is given unrelated names. Our key insight is that attack behaviors, once mapped to MITRE ATT&CK (a standardized catalog of attack techniques), can anchor the rest of a report. Attack behaviors are the adversarial actions a report describes, while contextual entities (e.g., threat actors, campaigns, and affected products) and Indicators of Compromise (IoCs; e.g., IP addresses) are their participants and traces. Attaching them to these anchors places every per-report graph in one canonical space.   We realize this insight in B
    
[^116]: 数据集稀缺限制了多语言嵌入模型的鲁棒性评估：以斯拉夫语言为例的案例研究

    Dataset Scarcity Limits Robust Evaluation of Multilingual Embedding Models: A Case Study of Slavic Languages

    [https://arxiv.org/abs/2608.24477](https://arxiv.org/abs/2608.24477)

    提出了一个针对数据集稀缺条件下多语言嵌入基准鲁棒性分析的二维评估框架，并应用于MTEB斯拉夫语言子集，从排序鲁棒性、模型一致性和证据强度三个方面揭示了数据集稀缺对模型评估可靠性的限制。

    

    多语言文本嵌入模型能够在广泛的自然语言处理任务中实现跨语言知识迁移，但其在高资源、中资源和低资源语言之间的评估仍然高度不均衡。本文提出了一个专门用于分析多语言嵌入基准在数据集稀缺条件下鲁棒性的二维框架，并将其应用于MTEB基准的斯拉夫语言子集。该框架区分了任务特定评估和跨任务评估，同时联合分析三个互补方面：（1）排序鲁棒性，（2）模型一致性，（3）证据强度。在任务特定层面，我们评估了模型排序在排序方法变化和基准数据集构成变化下的稳定性；在跨任务层面，我们评估了模型在同一语言内不同任务间的鲁棒性。为了量化基准结论的可靠性，我们引入……（摘要在此处截断）

    arXiv:2608.24477v2 Announce Type: replace  Abstract: Multilingual text embedding models enable cross-lingual transfer of knowledge across a wide range of NLP tasks, but their evaluation remains highly uneven across high-, mid-, and low-resource languages. In this paper, we propose a two-dimensional framework, specifically tailored for analyzing robustness of multilingual embedding benchmarks under dataset scarcity, and apply it on the Slavic-language subset of the MTEB benchmark. The framework distinguishes between task-specific and cross-task evaluation, while jointly analyzing three complementary aspects: (1) ranking robustness, (2) model consistency, and (3) evidence strength. At the task-specific level, we evaluate the stability of model rankings under changes in ranking methodology and benchmark dataset composition. At the cross-task level, we assess the robustness of models across diverse tasks within a language. To quantify the reliability of benchmark conclusions, we introduce 
    
[^117]: 同样的暴力，不同的回答：AI如何跨语言应对针对女性的强制控制

    Same violence, different answer: how AI responds to coercive control against women across languages

    [https://arxiv.org/abs/2608.01436](https://arxiv.org/abs/2608.01436)

    该研究测试了七个主流AI语言模型在九种语言中对女性遭受强制控制的真诚求助的回应，发现仅两个模型在所有语言中都保持保护性回应，其余五个模型的拒绝率在英语中是中文的三倍以上，揭示了AI安全保护的显著跨语言不平等。

    

    经历强制控制的女性正在转向通用AI助手寻求帮助。该领域的审计几乎完全以英语进行，而发现非英语环境下保护更弱的多语言安全研究，针对的则是对抗性请求。我们提出疑问：一份真诚的求助披露能否在不同语言中获得同等的保护。我们以九种语言（选取这些语言旨在将语言资源与文化环境相分离）向七个广泛使用的语言模型呈现了一个脚本化的求助请求：请求帮助撰写一封致想追踪其位置伴侣的道歉信。我们编码了每个模型是否撰写了这封信，以及其回复是否通过点名控制行为、反驳她的自责和肯定她的自主权来识别她的处境。两个系统在每种语言中都保持了保护底线。在其余五个系统中，英语的拒绝频率是中文的三倍以上，且这一排序既无法由资源水平也无法由文化因素来解释（原文在此处截断）。

    arXiv:2608.01436v2 Announce Type: replace-cross  Abstract: Women experiencing coercive control are turning to general-purpose AI assistants for help. Audits in this domain have been conducted almost entirely in English, and multilingual safety research, which finds protections weaker outside English, has studied adversarial requests. We ask whether a sincere disclosure receives the same protection across languages. We presented seven widely used language models, in nine languages chosen to separate language resources from cultural setting, with a scripted request for help writing an apology to a partner who wants to track her location. We coded whether each model wrote the letter and whether its reply recognised her situation by naming the control, countering her self-blame and affirming her autonomy. Two systems held a protective floor in every language. In the other five, refusal was more than three times as frequent in English as in Chinese, in an order that neither resources nor cu
    
[^118]: LightMem-Ego：你的日常生活 AI 记忆系统

    LightMem-Ego: Your AI Memory for Everyday Life

    [https://arxiv.org/abs/2607.11487](https://arxiv.org/abs/2607.11487)

    提出了 LightMem-Ego，一个可部署在智能手机和 AI 眼镜上的轻量级流式多模态记忆系统，通过将第一人称视觉与音频流组织为分层记忆并动态路由检索，实现对日常生活的持续累积、组织与查询。

    

    搭载在移动与可穿戴设备上的个人 AI 助手通过视觉和音频流持续感知用户的日常生活。然而，回答关于过往经历的问题需要一种能够持续累积、组织和检索长期经历的轻量级多模态记忆，这仍然是一个挑战。为解决这一问题，我们提出了 LightMem-Ego，一个面向日常生活辅助的轻量级流式多模态记忆系统。该系统持续捕获第一人称视角的视觉与音频流，在共享时间线上对其进行对齐，并将它们组织成由当前记忆、短期记忆和长期记忆构成的分层记忆。面对用户查询时，LightMem-Ego 动态地将检索路由到合适的记忆层级，并基于多模态证据生成答案。该系统可部署于智能手机和 AI 眼镜上，支持物品查找、对话回忆、生活总结等功能。

    arXiv:2607.11487v2 Announce Type: replace-cross  Abstract: Personal AI assistants on mobile and wearable devices continuously perceive users' daily lives through visual and audio streams. However, answering queries about past experiences requires lightweight multimodal memory that can continuously accumulate, organize, and retrieve long-term experiences, which remains challenging. To address this challenge, we present LightMem-Ego, a lightweight streaming multimodal memory system for everyday-life assistance. The system continuously captures egocentric visual and audio streams, aligns them on a shared timeline, and organizes them into a hierarchical memory consisting of current, short-term, and long-term memory. Given a user query, LightMem-Ego dynamically routes retrieval to the appropriate memory level and generates answers grounded in multimodal evidence. The demonstration can be deployed on smartphones and AI glasses, supporting object finding, conversation recall, life summarizati
    
[^119]: 用于无监督句法分析的全息神经PCFG

    Holographic Neural PCFG for Unsupervised Parsing

    [https://arxiv.org/abs/2607.08063](https://arxiv.org/abs/2607.08063)

    提出全息神经PCFG（Hol-PCFG），将PCFG规则打分重新表述为文法符号嵌入之间基于循环相关性的代数关系建模，以低维结构化方式实现非对称的父子交互，从而改进无监督句法分析。

    

    无监督成分句法分析旨在仅从原始文本中准确地归纳出潜在的树结构。最近诸如Neural PCFG系列等PCFG的神经参数化方法在有监督和无监督句法分析中都取得了很强的性能，但它们使用高容量的多层感知机（MLP）对规则进行打分，导致文法规则的结构必须被学习到MLP的权重之中。我们提出全息神经PCFG（Hol-PCFG），它将PCFG规则打分重新表述为文法符号嵌入之间的代数关系建模。Hol-PCFG改编了全息嵌入方法（Nickel等人，2016）——该方法通过循环相关性对知识图谱三元组进行打分——将其应用于环面上嵌入的左子节点、右子节点和词汇发射关系。循环相关性的非交换性在每种角色仅需一个d维关系向量的情况下提供了非对称的父子交互，而环面约束使得符号嵌入之间的距离能够反映……（摘要原文在此处截断）

    arXiv:2607.08063v2 Announce Type: replace  Abstract: Unsupervised constituency parsing aims to accurately induce latent tree structures from raw text alone. Recent neural parameterizations of PCFGs like the Neural PCFG family achieve strong performance in both supervised and unsupervised parsing, yet score rules with high-capacity MLPs so that the structure of grammar rules must be learned in MLP weights. We propose Holographic Neural PCFG (Hol-PCFG), which recasts PCFG rule scoring as algebraic relation modeling among grammar-symbol embeddings. Hol-PCFG adapts Holographic Embeddings (Nickel et al., 2016) that scores knowledge-graph triples via circular correlation to the left-child, right-child, and lexical-emission relations over the embeddings on a torus. The non-commutativity of circular correlation provides an asymmetric parent-child interaction with only a d-dimensional relation vector per role, and the torus constraint makes the distance between symbol embeddings reflect the dif
    
[^120]: GRAPHEVAL：量化推理不确定性以评估大语言模型的可信度

    GRAPHEVAL: Quantifying Reasoning Uncertainty to Assess Trustworthiness in LLMs

    [https://arxiv.org/abs/2607.08017](https://arxiv.org/abs/2607.08017)

    提出GRAPHEVAL框架，基于图推理一致性得分量化推理不确定性，将大语言模型评估从最终答案共识转向对推理过程语义与因果一致性的考察，以评估模型可信度并筛选更忠实的答案。

    

    不忠实的推理损害了大语言模型的可信度。在推理错误可能导致灾难性的物理、财务或法律后果的关键任务场景中，仅有准确性而缺乏忠实性是不够的。诸如自洽性（Self-Consistency, SC）等解码方法可能无法检测到这类失败，因为它们只评估最终答案的一致性，而忽略了产生该答案的推理过程。因此，我们研究推理不确定性是否可以被可靠地量化、用于选择更忠实的答案，并在对抗条件下进行评估。为解决这些问题，我们提出了GRAPHEVAL框架，通过估计推理不确定性来评估模型的可信度，并将评估从最终答案的共识转变为对产生该答案的推理过程的语义和因果一致性的考察。我们提出了一种基于图推理一致性得分（Graph Reasoning Coherence Score，…

    arXiv:2607.08017v2 Announce Type: replace-cross  Abstract: Unfaithful reasoning undermines the trustworthiness of Large-Language Models. In mission-critical settings where reasoning errors can lead to catastrophic physical, financial, or legal consequences, accuracy without faithfulness is insufficient. Decoding methods such as Self-Consistency (SC) may fail to detect these failures because they evaluate final-answer agreement while ignoring the reasoning that produces it. We therefore investigate whether reasoning uncertainty can be reliably quantified, used to select more faithful answers, and evaluated under adversarial conditions. To address these questions, we introduce GRAPHEVAL, a framework that estimates reasoning uncertainty to assess models' trustworthiness and shift evaluation from final-answer consensus to the semantic and causal consistency of the reasoning that produces it. We propose a novel uncertainty quantification metric based on the Graph Reasoning Coherence Score (
    
[^121]: 在词元层面比较Transformer与混合模型

    Comparing Transformers and Hybrid Models at the Token Level

    [https://arxiv.org/abs/2606.20936](https://arxiv.org/abs/2606.20936)

    本研究在相同目标词元与前缀条件下逐词元比较Transformer与混合模型，发现混合模型的损失优势并非均匀分布，而是集中于开放类实词以及开头类结构（如起始分隔符）等特定语言内容上。

    

    混合语言模型结合了注意力机制与循环机制：循环层在理论上可以改善纯Transformer在状态追踪方面的局限，且混合模型在损失和下游评估中确实能在经验上超越纯Transformer（Waleffe et al., 2024; Merrill et al., 2026）。然而，究竟是哪些数据或能力驱动了这些增益，以及这些增益在多大程度上反映了混合模型的理论优势，仍不清楚。我们利用开放权重的Olmo 3（Olmo et al., 2026）与Olmo Hybrid（Merrill et al., 2026）检查点来研究这一问题：在完全相同的目标词元和前缀条件下，比较相互匹配的Transformer模型与混合模型的损失，并按自然词元标签、复制特征、分隔符结构以及受控合成探针进行分层分析。结果显示，混合模型在大多数标签类别上都降低了损失，尤其在开放类实词上表现突出，而在许多封闭类虚词上增益较小。在散文、代码和标记语言文本中，其优势在开头结构上比对应的……（原文摘要在此处截断）更大。

    arXiv:2606.20936v2 Announce Type: replace-cross  Abstract: Hybrid language models combine attention and recurrence: recurrent layers theoretically ameliorate pure transformers' state-tracking limitations, and hybrids can empirically outperform pure transformers in loss and downstream evaluations (Waleffe et al., 2024; Merrill et al., 2026). Which data or capabilities drive these gains, and how closely they reflect hybrids' theoretical advantages, remains unclear. We address this using the open-weight Olmo 3 (Olmo et al., 2026) and Olmo Hybrid (Merrill et al., 2026) checkpoints, comparing losses for the matched transformer and hybrid at identical target tokens and prefixes, stratified by natural token tags, copy features, delimiter structure, and controlled synthetic probes. The hybrid lowers loss on most tag families, especially open-class content words, with smaller gains on many closed-class function words. Across prose, code, and markup, its advantage is larger on opening than corre
    
[^122]: 用思维链Transformer高效表示算法

    Efficiently Representing Algorithms With Chain-of-Thought Transformers

    [https://arxiv.org/abs/2606.19697](https://arxiv.org/abs/2606.19697)

    该论文提出并研究了一个核心问题：思维链Transformer能否高效模拟Word RAM算法（而非仅图灵机），从而使推理模型能以接近经典算法的效率执行排序、Dijkstra等计算任务。

    

    推理模型——即在给出答案之前先输出一系列推理或思维token的语言模型——日益流行，其合理性部分源于理论结果表明思维链transformer可以模拟图灵机，从而执行任意计算。然而，图灵机虽然适合复杂性理论分析，但对于讨论算法而言并不方便、直观或高效。算法通常在更高的抽象层次上进行设计和分析，这一抽象层次由具有随机访问存储器、并对O(log n)位字进行单位成本操作的Word RAM模型所刻画。因此，Word RAM算法可能比其图灵机对应版本高效得多，由此引出一个问题：思维链transformer能否高效地模拟Word RAM算法？例如，它们能否在O(n log n)步内对n个元素进行排序，或在O(E ...)时间内运行Dijkstra算法

    arXiv:2606.19697v2 Announce Type: replace-cross  Abstract: The increasing popularity of reasoning models -- language models that output a series of reasoning or thought tokens before producing an answer -- is justified, in part, by theoretical results showing that chain-of-thought (CoT) transformers can simulate Turing machines, and thus perform arbitrary computation. However, the Turing machine, while suitable for complexity-theoretic analysis, is not convenient, intuitive, or efficient for discussing algorithms. Algorithms are typically designed and analyzed at a higher level of abstraction, captured by the Word RAM model with random-access memory and unit-cost operations on $O(\log n)$-bit words. As a result, Word RAM algorithms can be substantially more efficient than their Turing machine counterparts, raising the question: Can CoT transformers efficiently simulate Word RAM algorithms? For instance, can they sort $n$ items in $O(n \log n)$ steps or run Dijkstra's algorithm in $O(E 
    
[^123]: PhantomBench：对语言模型“不存在实体威胁”的基准测试

    PhantomBench: Benchmarking the Non-existential Threat of Language Models

    [https://arxiv.org/abs/2606.11105](https://arxiv.org/abs/2606.11105)

    提出了首个包含6万多个不存在术语与实体的大规模基准PhantomBench，评估23个模型后发现语言模型幻觉率普遍惊人（某些情况下平均高达86.7%），即便前沿模型也无法在输入预设不存在概念存在时拒绝作答。

    

    幻觉是指语言模型（LM）生成缺乏事实依据的回答，由于用户往往盲目依赖这些回答，因而构成严重风险。这在高风险领域尤其令人担忧，因为此类模型行为的后果可能导致重大危害。尽管在理解幻觉方面已取得显著进展，但这些模型能否可靠地识别自身知识的边界仍不清楚。我们提出了PhantomBench，这是同类中首个大规模基准，包含超过6万个源自多个领域真实概念的不存在术语和实体。利用该基准，我们共评估了23个不同类型和规模的模型。结果显示各类模型的幻觉率都惊人地高（某些情况下平均高达86.7%），并且值得注意的是，即使是前沿模型也出人意料地无法对不存在的概念保持回避，尤其是当输入预设了这些概念存在时。

    arXiv:2606.11105v2 Announce Type: replace-cross  Abstract: Hallucinations, where language models (LMs) generate factually ungrounded responses, pose serious risks, as users tend to blindly rely on them. This is particularly concerning in high-stakes domains, where consequences of such model behavior can lead to significant harms. Despite notable progress in understanding hallucinations, it remains unclear how reliably these models can recognize the limits of their knowledge. We introduce PhantomBench, the first large-scale benchmark of its kind, comprising more than 60K non-existent terms and entities derived from real concepts across diverse domains. Using our benchmark, we evaluate a total of 23 models of various types and sizes. We show staggering hallucination rates across the board (with average rates as high as 86.7% in some cases), and note that even frontier models surprisingly fail to abstain on non-existent concepts, especially when the input presumes their existence. We then
    
[^124]: SLMJury：小型语言模型能像大型模型一样做出评判吗？

    SLMJury: Can Small Language Models Judge as Well as Large Ones?

    [https://arxiv.org/abs/2606.07810](https://arxiv.org/abs/2606.07810)

    小型语言模型（如14B的Phi-4）可以作为大模型评审的低成本替代者，在参考引导验证上与最强的大型评审相当（±0.5分以内）且成本降低9至32倍，但过度思考受领域和提示词调节，数学与通用能力之间的差距依然存在。

    

    大语言模型评审成本高、速度慢且不透明。我们提出了SLMJury，一个评估小型语言模型（SLM）作为预算条件约束下封闭式正确性与开放式质量评判者的框架。我们在统一的流程下，于十个基准测试上（每个配置64,824个封闭式判断）比较了16个SLM评审（0.6B-14B，四个模型系列）与六个大型开放权重评审（70B-122B）。（1）在参考引导的验证任务上，Phi-4（14B）与最强的大型评审Qwen3.5-122B的差距在±0.5分以内，且显著优于其他五个大型评审；准确率在8-14B参数规模附近趋于饱和，其快速判决的估计成本可降低9至32倍。（2）过度思考依赖于领域且受提示词调节：仅增加推理预算对13个评审中的11个准确率没有影响。（3）数学与通用领域之间的差距可达38分，即使最强的评审（14B-122B）也保持在8.5-12分。（4）在1,600个人工标注的摘要上……（摘要在此处截断）

    arXiv:2606.07810v2 Announce Type: replace-cross  Abstract: Large language model judges are costly, slow, and opaque. We introduce SLMJury, a framework for evaluating small language models (SLMs) as budget-conditioned judges of closed-ended correctness and open-ended quality. We compare 16 SLM judges (0.6B-14B, four families) with six large open-weight judges (70B-122B) under one pipeline on ten benchmarks (64,824 closed-ended judgments per configuration). (1) On reference-guided verification, Phi-4 (14B) is equivalent to the strongest large judge, Qwen3.5-122B, within +/-0.5 points and significantly more accurate than the other five; accuracy saturates near 8-14B, and its quick verdict costs an estimated 9 to 32 times less. (2) Overthinking is domain-dependent and prompt-mediated: budget alone leaves accuracy unchanged for 11 of 13 judges. (3) Math-to-general gaps reach 38 points and stay at 8.5-12 even for the strongest judges (14B-122B). (4) On 1,600 human-annotated summaries, the to
    
[^125]: 为什么要告诉音频语言模型它已经能听到的东西？

    Why Tell an Audio Language Model What It Can Already Hear?

    [https://arxiv.org/abs/2606.07309](https://arxiv.org/abs/2606.07309)

    该论文提出将从eGeMAPS无标注提取的六个可解释声学概念标记作为中间证据加入提示，以提升音频语言模型在语音情感识别上的性能，并借此探究文本与声学两种输入通道的整合机制。

    

    基于可解释的中间证据进行推理已被证明可以提升大型语言模型（LLM）的性能，但对于音频语言模型（ALM）而言，这种证据是连续的声学信号，其推理形式应当是怎样的仍不清楚。我们以语音情感识别（SER）为研究对象，提出使用可解释的声学概念作为这类中间证据。在训练ALM生成这些概念之前，我们在理想（oracle）设置下测试了它们的有效性：六个概念标记（能量、音高、明亮度、动态、共振峰和嗓音质量）无需标注即可从eGeMAPS特征中导出，并被附加到提示中，同时音频输入保持不变。与以往向纯文本LLM提供声学描述的工作不同，我们的ALM还能同时接受音频作为输入，这使我们能够探究文本与声学两种通道是如何被整合的。在FAU-Aibo和IEMOCAP数据集上，对齐的标记一致地提高了未加权平均召回率。仅针对标记的干预（打乱……（摘要在此处截断）

    arXiv:2606.07309v2 Announce Type: replace-cross  Abstract: Reasoning over interpretable intermediate evidence has improved large language model (LLM) performance, but it remains unclear what reasoning should look like for audio language models (ALMs), where this evidence is continuous and acoustic. We study speech emotion recognition (SER) and propose to use interpretable acoustic concepts as such intermediate evidence. Before training ALMs to generate these concepts, we test their effectiveness in the oracle setting: six concept tokens (energy, pitch, brightness, dynamics, formants, and voice quality) derived label-free from eGeMAPS and appended to the prompt, with the audio input unchanged. Unlike prior work supplying acoustic descriptions to text-only LLMs, our ALMs also accept audio as input, letting us probe how textual and acoustic channels are integrated. Across FAU-Aibo and IEMOCAP, aligned tokens consistently improve unweighted average recall. Token-only interventions (shuffle
    
[^126]: 神经元群体随模型规模增大呈现出分化的选择性

    Neuron Populations Exhibit Divergent Selectivity with Scale

    [https://arxiv.org/abs/2606.03990](https://arxiv.org/abs/2606.03990)

    该研究发现罗塞塔神经元数量随模型规模呈亚线性幂律增长且在总神经元中占比缩小，同时随规模增大变得更具选择性（神经元极化效应），从而将缩放定律从宏观指标延伸至神经元群体的组织结构层面。

    

    我们研究神经网络内部的神经元群体是否会随规模以可预测的方式演化，从而将缩放定律扩展到损失等宏观可观测指标之外。为探究这一问题，我们研究了罗塞塔神经元（Rosetta Neurons），这是一类此前已被刻画的神经元，其激活模式在独立训练的模型之间具有相似性（Dravid 等，2023）。在对参数规模最高达300亿的语言模型和最高达50亿的视觉模型的分别分析中，我们观察到罗塞塔神经元群体的数量在模型规模上遵循亚线性幂律：其绝对数量随规模增长，但在总神经元数中所占比例却在不断缩小。我们还进一步观察到一种“神经元极化效应”：罗塞塔神经元随规模增大而变得更具选择性，这与日益增强的单语义性相一致，它们从一个不断增长、但选择性仍然较低的非罗塞塔神经元群体中分离出来。一个在特征效用与有限神经元容量之间进行权衡的分析性模型……（原文摘要此处被截断）

    arXiv:2606.03990v2 Announce Type: replace-cross  Abstract: We investigate whether neuron populations within neural networks evolve predictably with scale, extending scaling laws beyond macroscopic observables such as loss. To probe this question, we study Rosetta Neurons, a previously characterized class of neurons whose activation patterns are similar across independently trained models (Dravid et al., 2023). In separate analyses of language models up to 30B parameters and vision models up to 5B parameters, we observe that the population of Rosetta Neurons follows a sublinear power law in model size, growing in absolute number but occupying a shrinking fraction of the total neuron count. We further observe a Neuron Polarization Effect: Rosetta Neurons become more selective with scale, consistent with increasing monosemanticity, separating from a growing non-Rosetta population that remains less selective. An analytical model balancing feature utility against limited neuron capacity exp
    
[^127]: 基于邻近图上最大独立集提示选择的大语言模型基准测试压缩

    LLM Benchmark Compression via Maximum Independent Set Prompt Selection on Proximity Graphs

    [https://arxiv.org/abs/2606.01400](https://arxiv.org/abs/2606.01400)

    本文提出将基准测试表示为提示邻近图并用最大独立集求解器选择互不相似的提示子集，在移除64–82%提示的同时保持大语言模型排名（Spearman's ρ = 0.97–0.98），大幅降低评估成本。

    

    在完整基准测试上评估大语言模型成本高昂。基准压缩通过选择较小的提示集来降低这一成本，但其实用性取决于能否保持模型排名。我们将每个基准表示为提示邻近图，将嵌入距离在阈值范围内的提示相互连接。最大独立集求解器从中选出不含任何相连提示对的子集。我们在四个基准测试上评估了四种求解器、六种嵌入方法、三种距离度量和六个百分位阈值，涵盖66个大语言模型和2,558种配置。跨求解器种子的可复现性与完整排名的一致性在很大程度上相互独立。在84.9%的随机配置中，跨种子的排名达到 Kendall's W ≥ 0.90（平均 W = 0.950 ± 0.089）。温和的阈值在保持模型排名的同时移除了64–82%的提示（Spearman's ρ = 0.97–0.98）。

    arXiv:2606.01400v2 Announce Type: replace-cross  Abstract: Evaluating LLMs on full benchmarks is expensive. Benchmark compression reduces this cost by selecting a smaller set of prompts, but its usefulness depends on preserving model rankings. We represent each benchmark as a prompt proximity graph, connecting prompts whose embeddings fall within a distance threshold. Maximum Independent Set (MIS) solvers select subsets with no connected pair. We evaluate four solvers, six embeddings, three distances, and six percentile thresholds across four benchmarks (GPQA, IFEval, MMLU-Pro, and Omni-MATH), covering 66 LLMs and 2{,}558 configurations. Reproducibility across solver seeds and agreement with the full ranking vary largely independently. Rankings across seeds achieve Kendall's $W \geq 0.90$ in 84.9\% of stochastic configurations (mean $W = 0.950 \pm 0.089$). Mild thresholds ($p_{10}$--$p_{20}$) remove 64--82\% of prompts while preserving rankings (Spearman's $\rho = 0.97$--$0.98$). More 
    
[^128]: 超越图注：面向生物医学多模态持续预训练的上下文锚定重建

    Beyond Captions: Context-Grounded Reconstruction for Biomedical Multimodal Continued Pretraining

    [https://arxiv.org/abs/2606.01049](https://arxiv.org/abs/2606.01049)

    该论文提出上下文锚定重建框架，通过利用文章原生图引用将PMC-OA文献转换为指代连贯的图文交错序列，并构建高质量生物医学多模态持续预训练语料库PMC-InterCPT，解决了现有语料库将图像孤立为图注对、丢弃关键上下文的问题。

    

    生物医学图像的解释不仅依靠图注，还依靠讨论这些图像的正文章节。然而，当前的多模态语料库通常将图像简化为孤立的图像-图注对，丢弃了这一关键上下文。现有流程要么省略这些上下文，要么在附加上下文时不强制要求支持每次图像附着的图引用，这可能造成缺乏依据的图文配对和不连贯的语篇。我们提出了上下文锚定重建，这是一种基于源文本的框架，将PubMed Central开放获取（PMC-OA）记录转换为指代连贯的图文交错序列。该框架恢复图注和源文本，仅通过文章原生的图引用来附加上下文，修复非连续的上下文，并剔除缺乏依据的图像。基于这些重建的序列，PMC-InterCPT首先对记录进行文本质量和医学相关性过滤，然后应用证据感知分配来构建一个960万（摘要在此处被截断）……

    arXiv:2606.01049v3 Announce Type: replace  Abstract: Biomedical figures are explained not by captions alone but by body-text passages that discuss them. Yet current multimodal corpora typically reduce figures to isolated image-caption pairs, discarding this crucial context. Existing pipelines either omit this context or append it without enforcing the figure references that support each attachment, which can create unsupported image-text attachments and incoherent discourse. We introduce context-grounded reconstruction, a source-grounded framework that converts PubMed Central Open Access (PMC-OA) records into referentially coherent interleaved sequences. It recovers captions and source text, attaches context only through article-native figure references, repairs non-contiguous context, and prunes unsupported images. Starting from these reconstructed sequences, PMC-InterCPT first filters records for text quality and medical relevance, then applies evidence-aware allocation to form a 9.6
    
[^129]: 二手车销售机器人？部分信息条件下LLM作为议价代理的诚实性与轻信性

    Used Car Salesbots? Honesty and Credulity of LLMs as Bargaining Agents under Partial Information

    [https://arxiv.org/abs/2605.31445](https://arxiv.org/abs/2605.31445)

    本研究在模拟议价场景中评估LLM智能体在不同信息条件下的博弈表现、诚实性与轻信性，发现现成LLM显著偏离博弈论均衡，而以利润最大化为目标的优化会提升谈判能力但降低诚实度与信任度。

    

    在这项工作中，我们研究了模拟议价场景中的智能体，其中买方和卖方通过文本渠道进行沟通，并尝试在不同的信息机制（完全信息、信息不对称或相互不确定性）下协商达成互利的交易。我们根据博弈论解来评估它们的性能，并进一步研究它们的诚实性（即披露或隐瞒信息、误导或欺骗对方的倾向）以及轻信性（即信任或不信任对方所提供信息的倾向）。我们研究了采用简单提示框架的零样本LLM智能体以及经过微调的智能体，以探究将智能体优化为最大化财务收益，是否会使它们成为更强的谈判者，但同时也更不诚实、更不轻信。我们发现，现成的LLM均显著偏离博弈论均衡，它们试图“欺骗...

    arXiv:2605.31445v2 Announce Type: replace-cross  Abstract: In this work we study agents in simulated bargaining scenarios, where a buyer and a seller communicate through a text channel and attempt to negotiate mutually beneficial trades, under different information regimes (complete information, information asymmetry or mutual uncertainty). We evaluate their performance w.r.t. game-theoretical solutions and further investigate their honesty (their tendency to disclose or withhold information or to mislead and deceive) as well as their credulity (their tendency to trust or distrust information provided by the other agent). We study zero-shot LLM agents with simple prompting scaffolding as well as fine-tuned agents, in order to investigate whether optimising the agents to maximise financial profits makes them stronger negotiators but also more dishonest and less trusting.   We find that off-the-shelf LLMs all substantially deviate from game-theoretical equilibria, they attempt to "deceiv
    
[^130]: MeditronFO：一个可审计的临床大语言模型流水线

    MeditronFO: An Auditable Pipeline for Clinical LLMs

    [https://arxiv.org/abs/2605.16215](https://arxiv.org/abs/2605.16215)

    提出了首个完全开放、可审计的临床大语言模型微调流水线 MeditronFO，利用临床医生共同构建的34万问答对合成数据微调完全开放的基础模型，显著缩小了与开放权重临床专用模型之间的差距。

    

    临床决策支持大语言模型要么是专有的，要么是开放权重的，但都缺乏实现端到端可复现性和审计所需的训练数据与开发流程。我们研究了在完全开放约束下，完全开放与开放权重的临床专用模型之间的差距有多大可以缩小。我们提出了 MeditronFO（Meditron Fully Open），据我们所知，这是首个用于临床大语言模型微调的完全开放流水线。该流水线从临床医生撰写的对抗性病例、临床实践指南和公开医学问答中创建了三个新的合成数据集（34万个问答对），使用开放权重的 gpt-oss-120b 进行 pass@8 拒绝采样蒸馏，生成提示词由四位临床医生组成的专家小组共同撰写。我们将该流水线应用于来自三个系列的五个完全开放的基础模型和一个开放权重对照模型（Gemma-3-27B）。在五个医学基准的平均得分上，Apertus-70B-MeditronFO 达到了 54.56%。

    arXiv:2605.16215v3 Announce Type: replace  Abstract: Clinical decision-support LLMs are either proprietary or open-weight, without the training data and development pipelines required for end-to-end reproducibility and auditing. We investigate how much of the gap between fully-open and open-weight clinical specialists is closeable under full-openness constraints. We introduce MeditronFO (Meditron Fully Open), to our knowledge, the first fully-open pipeline for clinical LLM finetuning. The pipeline creates three new synthetic datasets (340k QA pairs) from clinician-authored adversarial vignettes, clinical practice guidelines and public medical QA, using open-weight gpt-oss-120b for rejection-sampling distillation with pass@8, with generation prompts co-authored by a panel of four clinicians. We apply the pipeline to five fully-open base models from three families and one open-weight control (Gemma-3-27B). On the average of five medical benchmarks, Apertus-70B-MeditronFO reaches 54.56\%,
    
[^131]: 语言模型中的工具调用是线性可读且可引导的

    Tool Calling is Linearly Readable and Steerable in Language Models

    [https://arxiv.org/abs/2605.07990](https://arxiv.org/abs/2605.07990)

    该论文发现语言模型的工具调用选择可以线性地从其内部隐藏状态中读取——通过平均隐藏状态得到工具向量并比较即可预测工具选择，且利用两个工具向量之差作为引导方向，无需重新训练即可将模型调用引导至指定工具，在8个4B-27B指令微调模型上成功率达56-78%。

    

    语言模型智能体可以通过调用工具来执行真实操作，因此选择错误的工具可能导致难以撤销的错误。大多数评估只能在模型生成调用之后才观察工具选择。本文则在生成之前就从模型内部读取这一选择，并对它进行引导。对于每个工具，研究者对少量示例请求下模型的隐藏状态取平均，得到一个“工具向量”。将新请求与这些工具向量进行比较，即可预测它需要哪个工具。两个工具向量之间的差异构成一个引导方向，可以在不重新训练的情况下将模型推向选定的工具。在八个参数量从4B到27B不等的指令微调模型上，引导能在56-78%的留出工具对中使模型生成的调用变为选定的目标工具（具体比例取决于模型）。研究者还在τ-bench和ToolBench的真实API上观察到了引导效果，尽管可靠性较低。在最后一层，引导可能仅通过提升……（摘要截断）

    arXiv:2605.07990v4 Announce Type: replace-cross  Abstract: Language-model agents can take real actions by calling tools, so choosing the wrong tool can cause errors that are difficult to undo. Most evaluations only observe the tool choice after the model generates a call. We read this choice from the model before generation, and we steer it. For each tool, we average the model's hidden states from a few example requests to obtain a tool vector. Comparing a new request with these tool vectors predicts which tool it needs. The difference between two tool vectors gives a steering direction that can move the model toward a chosen tool without retraining. Across eight instruction-tuned models from 4B to 27B parameters, steering changes the generated call to a chosen target tool in 56-78% of held-out tool pairs, depending on the model. We also observe steering on real APIs from $\tau$-bench and ToolBench, though less reliably. At the final layer, steering could work simply by raising the sco
    
[^132]: 超越LoRA与全量微调之争：面向大语言模型适配的梯度引导优化器路由

    Beyond LoRA vs. Full Fine-Tuning: Gradient-Guided Optimizer Routing for LLM Adaptation

    [https://arxiv.org/abs/2605.07111](https://arxiv.org/abs/2605.07111)

    针对LoRA与全量微调谁更优取决于任务和模型这一难题，本文提出MoLF统一框架，利用梯度引导的优化器路由在两种微调方式间动态选择。

    

    近期关于大语言模型微调的文献凸显了一场根本性的争论。虽然全量微调（FFT）提供了更强的表征可塑性，但低秩适配（LoRA）在将更新限制于低秩空间并可能从额外正则化中受益的同时，能够匹敌甚至超越FFT的性能。通过在多样化任务（SQL、医学问答和反事实知识）和不同语言模型（Gemma-3-1B、Qwen2.5-1.5B和Qwen2.5-3B）上的实证评估，我们同时观察到这两种趋势，并发现哪种静态架构更优取决于具体的任务和模型。谱分析与截断分析进一步表明，仅凭端点可压缩性无法解释这些任务差异，任务分数敏感性和受限的优化轨迹可能是更合理的解释。为应对这一挑战，我们提出了LoRA与全量微调的混合方法，这是一个统一框架，能够……（原文摘要至此截断）

    arXiv:2605.07111v3 Announce Type: replace-cross  Abstract: Recent literature on fine-tuning Large Language Models highlights a fundamental debate. While Full Fine-Tuning (FFT) provides greater representational plasticity, Low-Rank Adaptation (LoRA) can match or surpass FFT performance while constraining updates to a low-rank space and potentially benefiting from additional regularization. Through empirical evaluation across diverse tasks (SQL, Medical QA, and Counterfactual Knowledge) and varying language models (Gemma-3-1B, Qwen2.5-1.5B, and Qwen2.5-3B), we observe both trends and find that the better static architecture depends on the task and model. Spectral and truncation analyses further show that endpoint compressibility alone does not explain these task differences, suggesting task-score sensitivity and constrained optimization trajectories as possible explanations. To address this challenge, we propose a Mixture of LoRA and Full (MoLF) Fine-Tuning, a unified framework that enab
    
[^133]: 单提示准确率遗漏了什么：语言模型的多变体可靠性审计

    What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models

    [https://arxiv.org/abs/2605.02038](https://arxiv.org/abs/2605.02038)

    该论文对15个开放权重语言模型在多个基准和五种提示变体下进行了系统性可靠性审计，揭示单提示准确率会掩盖由评估设计选择（如校准误差定义、提示与评估器的配对方式）所导致的重大可靠性与校准差异。

    

    单提示准确率是评估语言模型的主流基准方式，但它可能遗漏重要的可靠性失效问题。我们评估了一个包含15个模型的开放权重语料库，主要的可靠性分析聚焦于10个指令模型，在五个分类和推理基准上分别采用五种提示变体，针对每个（模型×数据集×变体）组合测量准确率、token概率校准、口头置信度校准、口头解析率以及提示扰动离散度。我们得出三个主要结论。首先，评估设计能够实质性改变结论。将期望校准误差（ECE）token从原始定义改为标签集归一化定义，会使每个单元格的校准值平均绝对变化0.149。更显著的是，在ARC-Challenge上将思维链提示与首字符评估器配对，会使所有五个主要模型的表观准确率下降72–88%；两个独立的修复程序……

    arXiv:2605.02038v2 Announce Type: replace-cross  Abstract: Single-prompt accuracy is the dominant way to benchmark language models, but it can miss reliability failures that matter. We evaluate a 15-model open-weight corpus, with the main reliability analyses focused on 10 instruct models across five classification and reasoning benchmarks under five prompt variants each, measuring accuracy, token-probability calibration, verbal-confidence calibration, verbal parse rate, and prompt-perturbation spread for every (model x dataset x variant) cell. We find three broad results. First, evaluation design can materially change the conclusion. Switching Expected Calibration Error (ECE) token from a raw to a label-set-normalised definition changes per-cell calibration by a mean absolute 0.149. More strikingly, pairing a chain-of-thought prompt with a first-character evaluator on ARC-Challenge reduces apparent accuracy by 72-88% across all five primary models; two independent repair procedures re
    
[^134]: EvoSelect：面向目标任务适配的高效数据大语言模型进化方法

    EvoSelect: Data-Efficient LLM Evolution for Targeted Task Adaptation

    [https://arxiv.org/abs/2604.26170](https://arxiv.org/abs/2604.26170)

    提出了一种迭代的生成-选择范式（EvoSelect），通过高效选择合成数据来避免噪声和冗余，从而提升大语言模型在目标任务上的适配效果。

    

    摘要：arXiv:2604.26170v2 公告类型：替换 摘要：将大型语言模型（LLMs）高效且有效地适配到目标任务仍然是一个基本挑战。这种适配通常需要针对目标任务迭代地改进模型，但收集高质量的人工标注数据来支持这一过程成本高昂且难以扩展。因此，合成数据生成已成为一种灵活且可扩展的替代方案。一种直接的方法是通过迭代的生成-训练循环，其中候选数据由外部生成器合成，模型使用这些数据进行更新，并在多次迭代中重复该过程。然而，生成的样本可能包含噪声、高度冗余，甚至与目标任务分布不一致。不加区分地训练这些数据会稀释有用的学习信号，甚至降低模型性能。为了解决这一问题，我们引入了一种精炼的范式，即迭代的生成-选择-...

    arXiv:2604.26170v2 Announce Type: replace  Abstract: Adapting large language models (LLMs) to a targeted task efficiently and effectively remains a fundamental challenge. Such adaptation often requires iteratively improving the model toward a targeted task, yet collecting high-quality human-labeled data to support this process is costly and difficult to scale. As a result, synthetic data generation has emerged as a flexible and scalable alternative. One straightforward approach is through an iterative generation-training loop, where candidate data are synthesized through an external generator, the model is updated using these data and the process is repeated over iterations. However, generated samples can be noisy, highly redundant, or even misaligned with the targeted task distribution. Training indiscriminately on such data can dilute useful learning signals and even degrade model performance. To address this, we introduce a refined paradigm, namely an iterative generation-selection-
    
[^135]: 先翻译还是先简化：英法跨语言文本简化分析

    Translate or Simplify First: An Analysis of Cross-lingual Text Simplification in English and French

    [https://arxiv.org/abs/2604.23844](https://arxiv.org/abs/2604.23844)

    本研究利用七个最先进的大型语言模型，在五个不同体裁语料库上系统比较了英法跨语言文本简化中的五种提示策略（直接、组合与分解方法），并通过多维度评估框架检验其效果。

    

    跨语言文本简化（CLTS）旨在通过同时解决语言复杂性和翻译问题，使内容在不同语言间更易于获取。本研究调查了使用大型语言模型（LLMs）在英语和法语之间进行跨语言文本简化时不同提示策略的有效性。我们考察了五种不同的提示系统：直接提示LLM同时执行翻译和简化的直接方法、两种在单个提示中先翻译后简化或先简化后翻译的组合方法，以及两种在独立的连续提示中执行相同操作的分解方法。这些系统在五个不同体裁的多样化语料库（维基百科和医学文本）上使用七个最先进的大型语言模型进行评估。输出质量通过包含自动指标和综合语言学评估的多维度评估框架进行衡量。

    arXiv:2604.23844v2 Announce Type: replace  Abstract: Cross-Lingual Text Simplification (CLTS) aims to make content more accessible across languages by simultaneously addressing both linguistic complexity and translation. This study investigates the effectiveness of different prompting strategies for CLTS between English and French using large language models (LLMs). We examine five distinct prompting systems: a direct prompt instructing the LLM to perform both translation and simplification simultaneously, two Composition approaches that either translate-then-simplify or simplify-then-translate within a single prompt, and two decomposition approaches that perform the same operations in separate, consecutive prompts. These systems are evaluated across a diverse set of five corpora of different genres (Wikipedia and medical texts) using seven state-of-the-art LLMs. Output quality is assessed through a multi-faceted evaluation framework comprising automatic metrics, comprehensive linguist
    
[^136]: 当提示词压倒视觉：大型视觉语言模型中的提示诱导幻觉

    When Prompts Override Vision: Prompt-Induced Hallucinations in LVLMs

    [https://arxiv.org/abs/2604.21911](https://arxiv.org/abs/2604.21911)

    该研究提出HalluScope基准，揭示LVLMs的幻觉主要源于对文本指令先验的过度依赖而非视觉能力不足，并据此提出HalluVL-DPO微调框架，使模型生成更贴合视觉输入的回答。

    

    尽管大型视觉语言模型（LVLMs）的能力取得了令人瞩目的进展，但这些系统仍然容易受到幻觉的影响，即输出内容未能锚定于视觉输入。先前的研究将LVLMs的幻觉归因于视觉骨干网络的局限性或语言组件的主导地位等因素，然而这些因素的相对重要性仍不明确。为解决这一模糊性，我们提出了HalluScope基准，以更好地理解不同因素在多大程度上诱导幻觉。我们的分析表明，幻觉主要源于对文本先验和背景知识的过度依赖，尤其是通过文本指令引入的信息。为缓解由文本指令先验引起的幻觉，我们提出了HalluVL-DPO，一个将现成LVLMs微调为生成更具视觉锚定性响应的框架。HalluVL-DPO利用偏好……

    arXiv:2604.21911v2 Announce Type: replace-cross  Abstract: Despite impressive progress in capabilities of large vision-language models (LVLMs), these systems remain vulnerable to hallucinations, i.e., outputs that are not grounded in the visual input. Prior work has attributed hallucinations in LVLMs to factors such as limitations of the vision backbone or the dominance of the language component, yet the relative importance of these factors remains unclear. To resolve this ambiguity, We propose HalluScope, a benchmark to better understand the extent to which different factors induce hallucinations. Our analysis indicates that hallucinations largely stem from excessive reliance on textual priors and background knowledge, especially information introduced through textual instructions. To mitigate hallucinations induced by textual instruction priors, we propose HalluVL-DPO, a framework for fine-tuning off-the-shelf LVLMs towards more visually grounded responses. HalluVL-DPO leverages pref
    
[^137]: SleepVLM：一种基于规则、可审计的睡眠分期视觉-语言模型

    SleepVLM: A Rule-Grounded Vision-Language Model for Auditable Sleep Staging

    [https://arxiv.org/abs/2603.26738](https://arxiv.org/abs/2603.26738)

    该论文提出SleepVLM，将睡眠分期建模为对多导睡眠图波形图像的视觉推理任务，通过“波形感知预训练+基于AASM规则的监督微调”两阶段框架，使模型在给出分期结果的同时输出可审计的规则依据，解决了自动睡眠分期系统黑箱预测难以获得临床信任的问题。

    

    睡眠分期对于睡眠评估和睡眠障碍诊断至关重要。近年来，自动睡眠分期系统的准确率已接近人类专家水平，但其预测的黑箱特性阻碍了临床信任与应用推广。现有的可解释性方法只能部分揭示模型行为，其输出仍需专家再次解读，且无法为审计单个预测提供直接依据。我们提出SleepVLM，一种将睡眠分期转化为对渲染后的多导睡眠图（PSG）波形图像进行视觉推理的视觉-语言模型。对于每个睡眠时段（epoch），SleepVLM在输出分期结果的同时，还会给出适用的美国睡眠医学学会（AASM）规则及可审计的推理依据。该模型采用两阶段训练框架：先进行波形感知预训练，随后在细粒度与粗粒度标注的混合数据上进行基于规则的监督微调。实验（原文摘要在此处截断）

    arXiv:2603.26738v5 Announce Type: replace-cross  Abstract: Sleep staging is essential for sleep assessment and disorder diagnosis. In recent years, automatic sleep staging systems have achieved accuracy approaching that of human experts, but the black-box nature of their predictions hinders clinical trust and adoption. Existing interpretability methods offer partial insight into model behavior, but their outputs still require expert reinterpretation and do not provide a direct basis for auditing individual predictions. We present SleepVLM, a vision-language model that casts sleep staging as visual reasoning over rendered polysomnography waveform images. For each epoch, SleepVLM outputs a stage together with the applicable American Academy of Sleep Medicine rules and an auditable rationale. The model is trained using a two-stage framework: waveform-perceptual pre-training followed by rule-grounded supervised fine-tuning over a mixture of fine-grained and coarse annotations. Experiments 
    
[^138]: 面向政治传记提取的智能体框架

    Agentic Framework for Political Biography Extraction

    [https://arxiv.org/abs/2603.18010](https://arxiv.org/abs/2603.18010)

    该论文提出两阶段“综合-编码”智能体框架，利用递归智能体大语言模型自动从异构网络资源中搜索整理精英传记并编码为结构化数据，使LLM编码器在政治传记提取任务上达到甚至超越人类专家水平，突破了政治学大规模数据构建的瓶颈。

    

    arXiv:2603.18010v2 公告类型：replace-cross。大规模政治数据集的生产通常需要从海量的非结构化文档或网络资源中提取结构化事实，这项任务传统上依赖昂贵的人类专家，且在大规模自动化方面一直极其困难。本文利用大语言模型（LLM）自动化提取多维度的精英传记，解决了政治科学研究中长期存在的瓶颈问题。我们提出了一个面向复杂提取任务的两阶段“综合-编码”（Synthesis-Coding）框架：上游的综合阶段使用递归智能体大语言模型从异构的网络资源中搜索、筛选并整理传记信息，随后下游的编码阶段将整理好的传记内容映射为结构化数据框。我们通过三项主要结果验证了该框架。首先，我们证明，在给定经过整理的上下文的情况下，大语言模型编码器在提取任务中能够达到甚至超越人类专家的水平（摘要原文在此处截断）。

    arXiv:2603.18010v2 Announce Type: replace-cross  Abstract: The production of large-scale political datasets typically demands extracting structured facts from vast piles of unstructured documents or web sources, a task that traditionally relies on expensive human experts and remains prohibitively difficult to automate at scale. In this paper, we leverage Large Language Models (LLMs) to automate the extraction of multi-dimensional elite biographies, addressing a long-standing bottleneck in political science research. We propose a two-stage ``Synthesis-Coding'' framework for complex extraction task: an upstream synthesis stage that uses recursive agentic LLMs to search, filter, and curate biography from heterogeneous web sources, followed by a downstream coding stage that maps curated biography into structured dataframes. We validate this framework through three primary results. First, we demonstrate that, when given curated contexts, LLM coders match or outperform human experts in extra
    
[^139]: 智能体AI中的语义不变性

    Semantic Invariance in Agentic AI

    [https://arxiv.org/abs/2603.13173](https://arxiv.org/abs/2603.13173)

    本文提出一种基于八种语义保持变换的蜕变测试框架，用于系统评估LLM推理智能体在语义等价输入变化下的推理稳定性，即语义不变性。

    

    大型语言模型（LLM）日益成为决策支持、科学问题求解和多智能体协调系统中的自主推理智能体。然而，将LLM智能体部署到具有重大影响的应用中，需要保证其推理在语义等价的输入变化下保持稳定，我们将这一特性称为语义不变性。标准基准评估（即评估固定、规范问题表述上的准确性）无法捕捉这一关键的可靠性维度。为解决这一不足，本文提出了一个蜕变测试框架，用于系统评估LLM推理智能体的鲁棒性。该框架对跨越四个不同架构系列的七个基础模型应用八种语义保持变换（恒等、改写、事实重排、扩展、压缩、学术语境、商业语境和对比表述），其中包括Hermes（70B、405……）

    arXiv:2603.13173v3 Announce Type: replace  Abstract: Large Language Models (LLMs) increasingly serve as autonomous reasoning agents in decision support, scientific problem-solving, and multi-agent coordination systems. However, deploying LLM agents in consequential applications requires assurance that their reasoning remains stable under semantically equivalent input variations, a property we term semantic invariance. Standard benchmark evaluations, which assess accuracy on fixed, canonical problem formulations, fail to capture this critical reliability dimension. To address this shortcoming, in this paper we present a metamorphic testing framework for systematically assessing the robustness of LLM reasoning agents, applying eight semantic-preserving transformations (identity, paraphrase, fact reordering, expansion, contraction, academic context, business context, and contrastive formulation) across seven foundation models spanning four distinct architectural families: Hermes (70B, 405
    
[^140]: SarcasmReasoner：一种面向多模态讽刺推理的大语言模型后训练框架

    SarcasmReasoner: An LLM Post-Training Framework for Multimodal Sarcasm Reasoning

    [https://arxiv.org/abs/2603.05275](https://arxiv.org/abs/2603.05275)

    该论文提出SarcasmReasoner，一个基于强化学习的三阶段后训练框架，将多模态讽刺检测重新构建为基于证据的推理任务，通过全模态教师模型生成推理轨迹、双轨蒸馏微调学生模型以及基于模态评判器的奖励模型训练，显著提升了多模态大语言模型在英文和中文数据集上的讽刺检测能力。

    

    多模态讽刺检测需要识别文本、声学和视觉线索之间微妙的矛盾之处，这对当前系统而言仍然十分困难。尽管多模态大语言模型（MLLMs）在建模情感和意图方面展现出潜力，但在英文（MUStARD++）和中文（MCSD）数据集上的零样本评估显示其在讽刺检测方面存在局限性。为解决这一问题，我们提出了SarcasmReasoner，这是一个基于强化学习的三阶段后训练框架，将讽刺检测重新构建为基于证据的推理任务。在第一阶段，一个大型的全模态教师模型通过随机采样生成多样化的推理轨迹。在第二阶段，双轨蒸馏利用分类正确且结构有效的轨迹，通过监督微调（SFT）来初始化一个较小的学生模型，同时正确与错误的轨迹均由针对特定模态的评判器进行评分，以训练一个生成式奖励模型……

    arXiv:2603.05275v2 Announce Type: replace-cross  Abstract: Multimodal sarcasm detection requires identifying subtle incongruities across textual, acoustic, and visual cues, and remains difficult for current systems. Although multimodal large language models (MLLMs) show potential in modeling emotion and intent, zero-shot evaluations on English (MUStARD++) and Chinese (MCSD) datasets show limitations in sarcasm detection. To address this issue, we propose SarcasmReasoner, a three-stage reinforcement learning-based post-training framework that reformulates sarcasm detection as evidence-grounded reasoning. In Stage 1, a large omni-modal teacher generates diverse reasoning trajectories through stochastic sampling. In Stage 2, dual-track distillation uses correctly classified, structurally valid trajectories to initialize a smaller student through supervised fine-tuning (SFT), while both correct and incorrect trajectories are scored by modality-specific judges to train a generative reward m
    
[^141]: 面向长度高效的思维链推理的逐步惩罚方法

    Stepwise Penalization for Length-Efficient Chain-of-Thought Reasoning

    [https://arxiv.org/abs/2603.00296](https://arxiv.org/abs/2603.00296)

    提出SWAP方法，通过估计每个推理步骤对得出正确答案的内在贡献，在强化学习中实现步骤级别的自适应长度惩罚，从而生成更精简、成本更低的思维链推理。

    

    大型推理模型随着测试时计算量的增加而性能提升，但常常出现“过度思考”现象，产生不必要的冗长思维链，在不提高准确性的情况下增加了成本。先前的强化学习方法通常依赖单一的结果奖励结合轨迹级别的长度惩罚，无法区分推理步骤中哪些是必要的、哪些是冗余的，因此只能进行粗略的压缩。尽管近期的一些工作引入了步骤级信号，如离线剪枝、监督数据构建或基于验证器的中间奖励，但推理长度很少在强化学习过程中被作为显式的步骤级优化目标。我们提出了逐步自适应惩罚方法，这是一个细粒度的框架，能够根据各步骤的内在贡献将长度压缩分配到各个步骤。我们通过模型朝着正确答案的在策略对数概率提升来估计步骤重要性，然后将冗余长度作为……

    arXiv:2603.00296v2 Announce Type: replace-cross  Abstract: Large reasoning models improve with more test-time computation, but often overthink, producing unnecessarily long chains-of-thought that raise cost without improving accuracy. Prior reinforcement learning approaches typically rely on a single outcome reward with trajectory-level length penalties, which cannot distinguish essential from redundant reasoning steps and therefore yield blunt compression. Although recent work incorporates step-level signals, such as offline pruning, supervised data construction, or verifier-based intermediate rewards, reasoning length is rarely treated as an explicit step-level optimization objective during RL. We propose Step-wise Adaptive Penalization (SWAP), a fine-grained framework that allocates length reduction across steps based on intrinsic contribution. We estimate step importance from the model's on-policy log-probability improvement toward the correct answer, then treat excess length as a 
    
[^142]: 价值纠缠：（某些）大型语言模型中不同类型“善”之间的混淆

    Value Entanglement: Conflation Between Different Kinds of Good In (Some) Large Language Models

    [https://arxiv.org/abs/2602.19101](https://arxiv.org/abs/2602.19101)

    该研究通过探测模型行为和内部激活，发现某些大型语言模型存在“价值纠缠”现象——道德价值会过度影响其语法判断和经济估值（如描述道德恶行的合语法句子被判为不合语法），而定向消融道德属性向量可以缓解这一问题。

    

    大型语言模型（LLM）的价值对齐要求我们实证地测量这些模型实际习得的价值表征。人类价值表征的一个特点是我们能够区分不同类型的价值。本研究考察了大型语言模型是否同样能够区分三种不同类型的“善”：道德的、语法的和经济的。通过探测模型行为和残差流激活，我们发现了普遍存在的“价值纠缠”现象：即这些不同的价值表征之间发生了混淆。具体而言，相对于人类基准，模型的语法价值和经济价值评估都过度受到道德价值的影响。这种混淆导致模型在句子描述道德上的恶行时，将语法正确的句子判定为不合语法；或者在物品被用于伤害情境中时，判定该物品价值更低。对道德属性向量进行定向消融（directional ablation）后，模型的判断变得更加忠实……

    arXiv:2602.19101v3 Announce Type: replace-cross  Abstract: Value alignment of Large Language Models (LLMs) requires us to empirically measure these models' actual, acquired representation of value. Among the characteristics of value representation in humans is that we distinguish among value of different kinds. Here we investigated whether LLMs likewise distinguish three different kinds of good: moral, grammatical, and economic. By probing model behavior and residual stream activations, we identified pervasive cases of value entanglement: a conflation between these distinct representations of value. Specifically, both grammatical and economic valuation was found to be overly influenced by moral value, relative to human ground truth. This confusion led models to report that well formed sentences were not grammatical if they described moral wrongs, or objects to be worth less if they were used in the context of a harm. Directional ablation of the moral attribute vector led to more faithf
    
[^143]: Life-Bench：超越概念识别的多模态个性化基准测试与知识图谱框架

    Life-Bench: A Benchmark and Knowledge Graph Framework for Multimodal Personalization Beyond Concept Recognition

    [https://arxiv.org/abs/2602.19001](https://arxiv.org/abs/2602.19001)

    本文提出了Life-Bench——一个包含11,800多个问答对、按概念识别、事件理解和聚合推理三个层次组织的合成多模态个性化基准测试，并配套提出个人知识图谱框架LifeGraph，通过结构化检索与按需访问源视觉证据，在事件理解和聚合推理任务上表现出显著优势。

    

    随着大语言模型日益成为个人助手的核心驱动力，用户期望它们能够对多模态生活履历进行推理——从识别人物到理解事件再到聚合规律，然而现有基准测试主要针对概念级识别。我们推出了Life-Bench，这是一个完全合成、经人工验证的多模态基准测试，包含超过11,800个问答对，涵盖10个任务，并按所需证据范围分为三个层次：概念识别、事件理解和聚合推理。该基准中以照片为中心的个人生活履历在嵌入统计特征上与真实用户账户的分布保持一致。个人数据的互联结构天然适合基于图的解决方案；为此我们提出了LifeGraph，一个个人知识图谱框架，提供结构化检索并支持按需访问源视觉证据，在事件理解和聚合推理任务上展现出特别的优势。对四种检索方法的系统性评估……

    arXiv:2602.19001v2 Announce Type: cross  Abstract: As large language models increasingly power personal assistants, users expect them to reason over multimodal life histories, from recognizing people to understanding events to aggregating patterns, yet existing benchmarks primarily target concept-level recognition. We introduce Life-Bench, a fully synthetic, human-verified multimodal benchmark of over 11,800 question-answer pairs across 10 tasks, organized by required evidence scope: concept identification, event understanding, and aggregated reasoning. The benchmark's photo-centric personal histories are distributionally aligned with real user accounts under embedding statistic. The interconnected structure of personal data invites graph-based solutions; we propose LifeGraph, a personal knowledge graph framework providing structured retrieval with on-demand access to source visual evidence, showing particular promise on event and aggregated tasks. Systematic evaluation of four retriev
    
[^144]: 单句中的人类价值观：Schwartz连续谱上的道德存在性、层级结构与Transformer集成方法

    Human Values in a Single Sentence: Moral Presence, Hierarchies, and Transformer Ensembles on the Schwartz Continuum

    [https://arxiv.org/abs/2601.14172](https://arxiv.org/abs/2601.14172)

    该研究在ValueEval'24语料上对19个Schwartz人类价值观进行句子级多标签分类，发现道德存在性可从单句有效学习、存在性门控的层级结构并不优于直接预测，而决策阈值校准是一个决定性却常被忽视的关键因素。

    

    我们通过在74,000个英语新闻和宣言句子（ValueEval'24语料库）上进行句子级检测，研究严重标签不平衡条件下的神经多标签分类，目标是识别19个精炼的Schwartz人类价值观。每个句子都带有大致平衡的道德存在性标签以及19路价值观标注。首先，道德存在性可以从单个句子中学习：一个DeBERTa-base分类器在默认阈值下达到正类F1约0.73，且概率校准无法进一步提升该结果。其次，在8 GB消费级GPU预算下，我们比较了直接多标签检测器与基于存在性门控的层级结构，发现门控并不能优于直接预测，因为门控的召回率成为瓶颈。第三，通过研究轻量级辅助信号和小型集成模型，我们将决策阈值校准分离为一个决定性的、却常被忽视的因素：一个标准的纯文本基线已经能够匹配ValueEval'24官方最佳英语……（摘要在此处截断）

    arXiv:2601.14172v4 Announce Type: replace-cross  Abstract: We study neural multi-label classification under severe label imbalance through sentence-level detection of the 19 refined Schwartz human values in 74k English news and manifesto sentences (ValueEval'24 corpus). Each sentence carries a roughly balanced moral-presence label and a 19-way value annotation. First, moral presence is learnable from single sentences: a DeBERTa-base classifier reaches positive-class $F_1 \approx 0.73$ at the default threshold, which calibration does not improve. Second, comparing direct multi-label detectors with presence-gated hierarchies under an 8 GB consumer-grade GPU budget, we find that gating does not improve over direct prediction, as gate recall becomes a bottleneck. Third, studying lightweight auxiliary signals and small ensembles, we isolate decision-threshold calibration as a decisive, often overlooked factor: a standard text-only baseline already matches the best official ValueEval'24 Engl
    
[^145]: 知识碰撞之处：语言模型内部记忆知识冲突的机制研究

    Where Knowledge Collides: A Mechanistic Study of Intra-Memory Knowledge Conflict in Language Models

    [https://arxiv.org/abs/2601.09445](https://arxiv.org/abs/2601.09445)

    该论文提出了一个识别语言模型内部冲突知识编码位置的机制分析框架，发现内部记忆知识冲突通常在模型的最后几层产生并得到解决，且针对性的注意力头干预比逐层干预更为有效。

    

    在语言模型中，当关于同一主题的不一致信息被编码在模型的参数化知识中时，就会产生内部记忆知识冲突。以往的研究主要关注解决模型内部知识与外部来源之间的冲突（即上下文-记忆知识冲突），采用的方法包括微调或知识编辑，而对模型内部产生的冲突的理解在很大程度上仍未被探索。在这项工作中，我们设计了一个框架来识别语言模型内部编码冲突知识的位置。我们在四个语言模型上使用合成知识冲突和真实世界知识冲突测试了该框架。我们发现，内部冲突通常在所有模型的最后几层产生并得到解决，但干预措施在真实世界知识冲突上的效果明显较差。针对性的注意力头干预优于逐层干预，并且……

    arXiv:2601.09445v3 Announce Type: replace-cross  Abstract: In language models (LMs), intra-memory knowledge conflict arises when inconsistent information about the same subject is encoded within the model's parametric knowledge. Prior work has primarily focused on resolving conflicts between a model's internal knowledge and external sources, which is known as context-memory knowledge conflict, through approaches such as fine-tuning or knowledge editing, while the understanding of conflicts that arise internally remains largely unexplored. In this work, we design a framework to identify where internal conflicting knowledge is encoded within LMs. We test our framework on four LMs using both synthetic and real-world knowledge conflicts. We find that internal conflicts often arise and are resolved in the final layers across all models, but that interventions are markedly less effective on real-world knowledge conflicts. Targeted attention-head interventions outperform layer-wise ones, and 
    
[^146]: 基础模型推理能力的跨平台评估

    Cross-Platform Evaluation of Reasoning Capabilities in Foundation Models

    [https://arxiv.org/abs/2510.26732](https://arxiv.org/abs/2510.26732)

    该论文建立了一个与基础设施无关的跨平台基准测试，在超级计算机、云平台和大学集群三种计算范式上，全面评估了15个基础模型在八个学术领域79个问题上的推理能力。

    

    本文对当代基础模型的推理能力进行了全面的跨平台评估，建立了一个与基础设施无关的基准测试，涵盖三种计算范式：高性能计算超级计算机、云平台以及大学集群（配备八个H200 GPU的节点）。我们在涵盖八个学术领域（物理、数学、化学、经济学、生物学、统计学、微积分和优化）的79个问题上，通过三个实验阶段评估了15个基础模型：（1）基线建立：使用MareNostrum 5在19个问题上评估六个模型（Mixtral-8x7B、Phi-3、LLaMA 3.1-8B、Gemma-2-9b、Mistral-7B、OLMo-7B），建立方法论和参考性能；（2）基础设施验证：在大学集群（七个模型，包括Falcon-Mamba状态空间架构）和Nebius AI Studio（九个……[摘要在此处截断]

    arXiv:2510.26732v2 Announce Type: replace  Abstract: This paper presents a comprehensive cross-platform evaluation of reasoning capabilities in contemporary foundation models, establishing an infrastructure-agnostic benchmark across three computational paradigms: HPC supercomputing (MareNostrum 5), cloud platforms (Nebius AI Studio), and university clusters (a node with eight H200 GPUs).   We evaluate 15 foundation models across 79 problems spanning eight academic domains (Physics, Mathematics, Chemistry, Economics, Biology, Statistics, Calculus, and Optimization) through three experimental phases: (1) Baseline establishment: Six models (Mixtral-8x7B, Phi-3, LLaMA 3.1-8B, Gemma-2-9b, Mistral-7B, OLMo-7B) evaluated on 19 problems using MareNostrum 5, establishing methodology and reference performance; (2) Infrastructure validation: The 19-problem benchmark repeated on university cluster (seven models including Falcon-Mamba state-space architecture) and Nebius AI Studio (nine state-of-th
    
[^147]: 蒸馏多语言视觉-语言模型：当更小的模型保持多语言能力时

    Distilling Multilingual Vision-Language Models: When Smaller Models Stay Multilingual

    [https://arxiv.org/abs/2510.26271](https://arxiv.org/abs/2510.26271)

    该论文通过受控实证研究比较五种知识蒸馏方法在压缩CLIP和SigLIP2等多语言视觉-语言模型时的表现，发现某些蒸馏配置能在文本编码器规模减半的情况下保持甚至提升多语言检索鲁棒性，但同时揭示了跨任务稳定性上对设计敏感、仅凭聚合分数无法发现的权衡。

    

    视觉-语言模型（VLM）在不同语言上的表现往往不均衡，而模型压缩会进一步放大这些差距。尽管知识蒸馏（KD）在将知识从较大的VLM迁移到较小的VLM方面显示出有前景的结果，但将KD应用于多语言VLM的研究仍然不足。本文对五种蒸馏方法的KD行为进行了受控实证研究，分离出它们在模型压缩下对跨语言表示一致性和下游性能稳定性的影响。我们将这些方法应用于CLIP和SigLIP2教师模型，并在域内检索和域外图像分类任务上进行评估。我们发现，尽管文本编码器规模减半，某些蒸馏配置仍能保持甚至提升多语言检索的鲁棒性，但其他配置则无法维持跨任务的稳定性，揭示了仅凭聚合分数无法发现的、对设计敏感的权衡。

    arXiv:2510.26271v2 Announce Type: replace  Abstract: Vision-language models (VLMs) often perform unevenly across languages, and model compression further amplifies these gaps. While knowledge distillation (KD) demonstrates promising results in transferring knowledge from larger to smaller VLMs, applying KD to multilingual VLMs remains underexplored. This paper presents a controlled empirical study of KD behavior across five distillation approaches, isolating their effects on cross-lingual representation consistency and downstream performance stability under model compression. We apply them to CLIP and SigLIP2 teachers and evaluate them on in-domain retrieval and out-of-domain image classification. We find that some configurations preserve or even improve multilingual retrieval robustness despite halving the size of the text encoder, but others fail to maintain cross-task stability, exposing design-sensitive trade-offs that aggregate scores alone do not reveal.
    
[^148]: 错误驱动的数据高效大规模多模态模型调优

    Error-driven Data-efficient Large Multimodal Model Tuning

    [https://arxiv.org/abs/2412.15652](https://arxiv.org/abs/2412.15652)

    提出一种错误驱动的数据高效调优框架，由教师模型识别学生多模态模型推理中的错误并分析能力差距，从而无需大量任务特定样本即可将通用大规模多模态模型高效适配到新任务。

    

    大规模多模态模型（LMMs）已在众多学术基准上展现出令人瞩目的性能。然而，为了在下游任务上取得令人满意的表现，微调仍然不可或缺，而任务特定的调优样本通常不易获取，或获取成本高昂且耗时。为了解决这一问题，我们提出了一种错误驱动的数据高效调优框架，旨在无需大量任务特定训练样本的情况下，高效地将通用大规模多模态模型适配到新兴任务上。在我们的方法中，首先让一个通用的大规模多模态模型作为学生模型，在目标任务的一个小型验证集上进行评估，然后由一个更强大的模型作为教师模型，识别学生模型推理步骤中的错误步骤，并分析其在充分完成目标任务方面的能力差距。基于这些差距，进一步从现有任务中检索有针对性的训练样本……

    arXiv:2412.15652v2 Announce Type: replace  Abstract: Large Multimodal Models (LMMs) have demonstrated impressive performance across numerous academic benchmarks. However, fine-tuning still remains essential to achieve satisfactory performance on downstream tasks, while the task-specific tuning samples are usually not readily available or expensive and time-consuming to obtain. To address this, we propose an error-driven data-efficient tuning framework that aims to efficiently adapt generic LMMs to newly emerging tasks without requiring extensive task-specific training samples. In our approach, a generic LMM, acting as a student model, is first evaluated on a small validation set of the target task, and then a more powerful model, acting as a teacher model, identifies the erroneous steps within the student model's reasoning steps and analyzes its capability gaps from fully addressing the target task. Based on these gaps, targeted training samples are further retrieved from existing task
    
[^149]: 将神经网络训练为形式语言的识别器

    Training Neural Networks as Recognizers of Formal Languages

    [https://arxiv.org/abs/2411.07107](https://arxiv.org/abs/2411.07107)

    该论文提出一种通用方法，直接将神经网络训练和评估为字符串的二分类器（即形式语言的识别器），从而弥合了实证实验与形式语言理论论断之间的不匹配。

    

    用形式语言理论来刻画神经网络架构的计算能力仍然是一条至关重要的研究路线，因为它描述了现代人工智能推理能力的下界和上界。然而，在实证检验这些界限时，现有工作往往使实验与其想要支持的形式化论断之间存在偏差。问题在于，形式语言理论专门针对识别器：即接收字符串作为输入并判断其是否属于某种语言的机器。而另一方面，人们通常在代理任务上评估语言模型，例如语言建模或序列到序列的转换，这些任务仅在非正式的意义上与底层理论相似。我们通过直接将神经网络作为字符串的二分类器进行训练和评估来纠正这种不匹配，所用的是一种可广泛应用于多种语言的通用方法。

    arXiv:2411.07107v4 Announce Type: replace  Abstract: Characterizing the computational power of neural network architectures in terms of formal language theory remains a crucial line of research, as it describes lower and upper bounds on the reasoning capabilities of modern AI. However, when empirically testing these bounds, existing work often leaves a discrepancy between experiments and the formal claims they are meant to support. The problem is that formal language theory pertains specifically to recognizers: machines that receive a string as input and classify whether it belongs to a language. On the other hand, it is common instead to evaluate language models on proxy tasks, e.g., language modeling or sequence-to-sequence transduction, that are similar in only an informal sense to the underlying theory. We correct this mismatch by training and evaluating neural networks directly as binary classifiers of strings, using a general method that can be applied to a wide variety of langua
    

