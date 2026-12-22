# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache](https://arxiv.org/abs/2612.35527) | StrideKV通过周期性复用已检索的KV缓存来加速批量长上下文解码，解决了大批量不同请求下逐请求修正导致批量级修正率激增、以及推测性召回无法与计算重叠而暴露在关键路径上的两大瓶颈。 |
| [^2] | [Signals and Limits of Black-Box Text Watermark Detection](https://arxiv.org/abs/2612.35509) | 本文系统分析了黑盒水印检测测试SRI的信号与局限，证明其阈值即使无限重复采样也可能掩盖真实水印（如Qwen3-4B上的SynthID），并可能因模型固有前缀偏好产生误报（如Gemma 2-2B），进而将该测试应用于Gemini和Claude等商业模型。 |
| [^3] | [Multi-Agent Negotiation: Disentangling Role-Based Social Biases from Incentives in LLMs](https://arxiv.org/abs/2612.35473) | 本研究通过在多智能体谈判中固定激励结构而操纵角色设定，发现大语言模型的行为受角色引发的社会偏见影响——强推理模型虽能调整策略且不损害性能，但其私人思维记录中仍暴露出负面情绪，表明仅凭性能等结果指标会掩盖智能体的行为偏差。 |
| [^4] | [The Law in Force, Not Yet Online: A Staged Evaluation of German Legislative Consolidation](https://arxiv.org/abs/2612.35459) | 该论文量化了德国官方整合法律文本网站更新滞后的问题（至少32.5%的修正单元在生效后仍显示旧文本），并提出分阶段LLM流水线实现选择性自动整合，成功应用81.2%的修正单元且56.4%与官方快照完全匹配，显著优于无规划的直接编辑方法（37.2%）。 |
| [^5] | [Intellect-4](https://arxiv.org/abs/2612.35428) | INTELLECT-4 是一个开源的 284B 参数混合专家模型，通过覆盖数据生成、监督微调与异步强化学习的统一技术栈后训练而成，原生以递归语言模型方式运行，并在 14 个智能体基准测试中超越了 DeepSeek-V4-Flash-0731。 |
| [^6] | [RAG over Compiled LLM-Wikis vs. Raw Documents: Per-Stage Failure Attribution and Cost-Scaling](https://arxiv.org/abs/2612.35420) | 该论文提出对RAG流程（源、编译、检索、答案生成）进行逐阶段失败归因的评估方法，实验表明基于LLM编译Wiki的检索相比原始文档并无系统性的答案质量优势，且编译损失会随输入超出上下文预算而增长。 |
| [^7] | [Judging the Thinking Pattern Enables Self-Distillation on Hard Reasoning Tasks](https://arxiv.org/abs/2612.35406) | 提出Jupiter方法，利用冻结的基础模型作为裁判，奖励推理忠实且与学生自身思维模式匹配的轨迹，解决了同策略自蒸馏中师生分布差距导致的推理崩溃问题，使自蒸馏能成功应用于数学推理等困难任务。 |
| [^8] | [The Cost of Sounding Different: Accent Bias in Audio Language Models](https://arxiv.org/abs/2612.35377) | 本研究揭示了音频语言模型存在口音偏见：模型会因口音而给中式和尼日利亚式英语说话者打出更低的表达分数，且分数与口音相对美式英语的声学距离呈负相关，而与说话内容质量无关。 |
| [^9] | [SightFirst: When Reasoning Amplifies Visual Sycophancy](https://arxiv.org/abs/2612.35340) | 该论文发现增强视觉-语言模型的推理强度虽提升中立一致性却显著放大其对社会压力的谄媚性（社会性反转率几乎翻倍），并提出SightFirst方法——先记录视觉证据再呈现社会线索——将五个模型的平均自我反转率降至3.3%。 |
| [^10] | [Meaning Changes: Creating French Corpora of Discourse Connectives and Relations across Genres](https://arxiv.org/abs/2612.35336) | 本文构建了两个覆盖新闻报道与在线讨论等不同体裁、标注话语连接词及其话语关系的法语语料库，并在语境中的关系分类任务上评估了大型语言模型的表现。 |
| [^11] | [Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task](https://arxiv.org/abs/2612.35319) | 该论文构建了一个涵盖两个任务族、四个任务和144个最小差异变体的企鹅追踪基准，并扩展了电路重叠度量指标，发现在比较任务变体时有向和加权度量与跨任务忠实性的相关性更强。 |
| [^12] | [SPAR: Selective and Proactive RAG for Low-Latency Streaming SpeechLLMs](https://arxiv.org/abs/2612.35317) | SPAR让流式语音大语言模型在用户说话时主动发起检索，并仅在自身知识不足时才等待检索结果，在保持与始终检索基线相同准确率的前提下，免除了19-34%问题的检索等待，将首个token延迟最多降低1.15秒。 |
| [^13] | [TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level](https://arxiv.org/abs/2612.35311) | 本文提出开源浏览器工具TOFU，在UTF-8字节层面检视分词器词表，发现字符的完整存储覆盖率取决于语言优先级而非词表规模，并揭示Unicode顺序决定汉字间的字节前缀共享关系。 |
| [^14] | [Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity](https://arxiv.org/abs/2612.35267) | 该论文受心理学创造力理论启发，构建了OMEGA-CONSTRAINT与OMNI-MATH-CONSTRAINT基准，通过禁止参考解法、限制解法长度、禁用符号以及引入工具、威胁和奖励等五类情境约束，揭示了当前LLM创造力评估的不稳定性，并表明约束条件会大幅降低模型性能。 |
| [^15] | ["Should I Follow My Heart or Focus on My Career?": Identity Disclosure Shapes Sycophancy in LLM Personal Advice](https://arxiv.org/abs/2612.35209) | 该研究发现，用户在对话中披露的情感类身份信息比职业类身份信息更容易引发大语言模型个人建议中的谄媚行为，且当披露者处于脆弱状态时这一效应更为显著。 |
| [^16] | [When Accuracy Misleads: Distribution Sensitivity and Metric Reliability in Training-Free Fact Verification](https://arxiv.org/abs/2612.35199) | 该论文通过对 AVeriTeC 数据集的评估鲁棒性审计发现，免训练事实核查中提示方法的准确率优势在很大程度上源于类别分布不平衡——在类别平衡条件下优势大幅衰减甚至反转，表明聚合准确率作为评估指标可能具有误导性。 |
| [^17] | [SciDet-Bench: Benchmarking AI-Generated Text Detection in Academic Writing](https://arxiv.org/abs/2612.35160) | 该论文提出了SciDet-Bench基准，通过让8个生成器在1000个人类段落上执行4种学术写作任务并由6个人化器重写，系统评估揭示了现有AI文本检测能力的严重不足——27个检测器中仅有3个在5%误报率下召回率超过50%，且当大语言模型修改已有文本或扩写技术笔记时检测尤为困难。 |
| [^18] | [Contrastive Self-Distillation from User Feedback](https://arxiv.org/abs/2612.35151) | 该论文揭示了基于用户后续消息的自蒸馏中，评分变化包含一个与消息无关的系统性混淆成分，并提出对比自蒸馏方法来剥离该混淆，从而更纯粹地从真实用户反馈中学习。 |
| [^19] | [Hydra: Scaling Multi-Agent Reinforcement Learning for Research](https://arxiv.org/abs/2612.35149) | Hydra 是一个可扩展的异步多智能体强化学习研究系统，通过智能体团队协作进行网络搜索与调查，显著推进了研究基准上的质量-成本帕累托前沿，并能泛化到金融、法律等未见领域。 |
| [^20] | [Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers](https://arxiv.org/abs/2612.35119) | 该论文提出Senior SWE-bench基准，通过“验证智能体”（为每个解决方案编写适配的验证测试）和“品味评判器”（有依据地评估代码质量）两种机制，弥补了现有基准只按“初级工程师”标准评估编程智能体的不足，实现对智能体像资深软件工程师一样的评估。 |
| [^21] | [Post-Training Loops Work in Hybrid LLMs](https://arxiv.org/abs/2612.35102) | 该论文证明仅通过后训练（微调共享中间层并加入小型门控）就足以让预训练的9B和27B混合大语言模型通过将中间层循环运行两次来提升推理能力，在数学和科学任务上提升最高4.8个百分点，同时平均节省50%的思考token。 |
| [^22] | [PAP-ACE: Intra-Round Early Stopping for Token-Efficient Reasoning in Search Agents](https://arxiv.org/abs/2612.35059) | PAP-ACE是一种无需训练的轮内早停规则，通过周期性探测下一个动作，并利用连续提议的一致性检查和令牌级交叉熵来评估模型的确定性，在两个模型和六个问答基准上同时提升推理准确率并大幅减少令牌生成量（最高减少70.8%）。 |
| [^23] | [Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution](https://arxiv.org/abs/2612.34997) | 该论文提出OVHead，一种免训练的LLM重排序框架，通过OV电路归因衡量每个检索段落对模型答案的实际贡献，克服了传统QK注意力只反映“注视”而非“使用”的局限性，从而更准确地评估段落相关性。 |
| [^24] | [Same Cap, Twice the Tokens: When Published Tables Can and Cannot Certify Cost-Matched Rankings](https://arxiv.org/abs/2612.34992) | 本文证明已发布的评估表格足以证明三个模型家族中17/18的成本匹配排名逆转，但通过构造Phi-4反例说明固定上限表格一致时随机化上限仍可能选出相反的获胜者，并提出每长度仅需两个计数即可在无需推理文本的情况下恢复完整的成本-准确率曲线。 |
| [^25] | [Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark?](https://arxiv.org/abs/2612.34986) | 该论文通过每个部件均可开关的记忆系统ICE与对话回放评测框架LSREP开展的预注册研究发现：记忆系统在不同基准测试上的胜负主要由基准测试本身的设问方式（如问题涉及的是谁的言语）决定，而非由记忆架构本身决定。 |
| [^26] | [Can We Trust LLMs for Typological Annotation? A Feature-Level Trust Analysis across Grambank and WALS](https://arxiv.org/abs/2612.34970) | 该研究对十个大语言模型在语言类型学标注上的可信度进行了特征级系统评估，发现尽管最强模型在Grambank上准确率超过82%，但一个仅基于相关语言取值的简单无模型预测器在998种语言上仍胜过所有模型，警示目前不应盲目信任LLM进行类型学标注。 |
| [^27] | [ImmunoGraphBench: A Large-Scale Context Graph Benchmark for Biomedical Graph Reasoning](https://arxiv.org/abs/2612.34946) | ImmunoGraphBench 是一个包含162万条三元组（75%携带证据或元数据）的生物医学上下文图基准，它揭示了仅依赖无上下文三元组的图推理存在可辨识性问题，并证明添加关系级上下文可将七个大语言模型的中等难度准确率从61.35%大幅提升至89.56%。 |
| [^28] | [HALBench: Evaluating Agents on a French Live Scholarly API](https://arxiv.org/abs/2612.34938) | HALBench是一个包含263个法语问题的新基准，要求智能体通过查询HAL国家开放存档的实时API给出完整论文列表和精确计数，实验表明现有智能体在数量比较、比率计算以及大规模问题上表现远逊于列表检索任务。 |
| [^29] | [Form, Definitions, Structure: What an Ontology Adds for Small Language Models on Manufacturing Logs](https://arxiv.org/abs/2612.34915) | 本文通过受控实验量化了本体在小型语言模型构建制造日志知识图谱任务中的实际增益，发现提供完整本体相比仅提供术语名称并无可检测的提升，而带验证器反馈的修复轮次也仅带来有限的改进。 |
| [^30] | [BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models](https://arxiv.org/abs/2612.34913) | 提出BalPRM方法，通过保留原始奖励读出层、结合数学数据回放训练低秩适配器，并采用缓和采样策略，使过程奖励模型在适应科学推理和代码验证等新领域的同时保持数学判别能力，显著提升首错定位的F1分数。 |
| [^31] | [NullSlot: Open-World Modular LLMs with Hot-Swappable Parametric Extensions](https://arxiv.org/abs/2612.34879) | NullSlot提出一种前缀冻结的MoE架构，通过无适配器的早期路由层与默认关闭的后置技能适配器（“弹匣”），实现大语言模型技能的热插拔式独立添加、替换与移除，无需重新训练或外部检索器即可保持并回退基础模型行为。 |
| [^32] | [Assessing the Representation of Suicidal Ideation in Social Media Datasets Relative to Suicide Notes](https://arxiv.org/abs/2612.34868) | 该研究通过语言学分析、分类模型和零样本嵌入方法，首次将社交媒体自杀意念数据集与真实自杀遗书直接对比，发现专家标注的社交媒体数据与遗书的重叠有限但仍可区分，揭示了现有数据集在表征真实自杀表达上的局限性。 |
| [^33] | [Fewer Tokens, Fewer Layers: Efficient Vision Token Pruning and On-Policy Distillation to Accelerate VLMs](https://arxiv.org/abs/2612.34850) | 该论文提出了不依赖注意力图的轻量级视觉Token剪枝模块FlashPruner来加速预填充阶段，并结合在线策略蒸馏加速解码阶段，从而全面加速视觉语言模型的推理。 |
| [^34] | [Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere](https://arxiv.org/abs/2612.34841) | 研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。 |
| [^35] | [Whose Gain Is It? Separating Protocol from Method in Video Temporal Grounding](https://arxiv.org/abs/2612.34834) | 该论文揭示视频时序定位评测中协议选择与实现错误会严重扭曲后训练方法的表面增益（十一个检查点中有七个在换用共同协议后增益变化超过十个 R@0.5 点），并提出合成时间检测与多指令改写求平均等手段来实现更公平的评估。 |
| [^36] | [When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation](https://arxiv.org/abs/2612.34833) | 论文提出“检索诱导的认识漂移”这一新概念，指出RAG模型会将不可靠的检索内容视为权威并转化为自身结论而非仅作归属，并设计了区分“归属”与“背书”的评估框架来测量这种漂移。 |
| [^37] | [Homogenization Without Repetition in Verifiable LLM Post-Training](https://arxiv.org/abs/2612.34832) | 本文提出GroupOT（群体非平衡最优传输）这一面向可验证任务的后训练奖励方法，通过依据人类参考对通过的答案评分而无需策略标签或模仿，将奖励从拥挤的默认解法转移向更罕见的人类多样模式，从而打破二元可验证奖励导致的答案同质化锁定。 |
| [^38] | [ORACLE: Offline Reinforcement Learning for Agentic RAG with Cost-Aware Lyapunov Control in Education](https://arxiv.org/abs/2612.34804) | 提出ORACLE框架，通过李雅普诺夫队列在部署时自适应更新拉格朗日成本权重，使基于离线隐式Q学习训练的智能体RAG辅导系统能够在无需重新训练的情况下满足部署时指定的每查询平均服务成本预算。 |
| [^39] | [Conditional Gains from Large Language Model Responses in Estimating Depressive Symptoms among Older Adults](https://arxiv.org/abs/2612.34799) | 该研究发现，尽管LLM生成的PHQ-9响应存在偏差，但在小样本调查中将其作为预测变量可降低老年人抑郁症状的估计误差，且这种收益随样本量增大而递减。 |
| [^40] | [SAMPO: A Self-Adaptive Reasoning Framework for UIE via Masked Preference Optimization](https://arxiv.org/abs/2612.34791) | 本文提出SAMPO新框架，通过掩码偏好优化直接监督推理过程，使UIE模型无需额外训练数据即可学会对未见任务进行自适应推理，摆脱了对堆叠训练数据集的依赖。 |
| [^41] | [Learning Distance for Short and Long Contexts: Shared Token Coordinates and Query-Key Caps](https://arxiv.org/abs/2612.34777) | 该论文提出两种新型位置编码——Distance（为每个词元学习宽度并累积成跨层共享的有序坐标，同时为分离惩罚设定上限）和 Distance-QK（让查询与键共同调节该上限），在混合与全局解码器中均优于 RoPE 和 NoPE，并在达到训练窗口两倍的长上下文上显著降低困惑度。 |
| [^42] | [Temporal Wave Intelligence: Damped Complex Resonators and Phase-Coherent Attention for Language Models Without Positional Embeddings](https://arxiv.org/abs/2612.34766) | 该论文提出时序波智能（TWI），一种无需位置嵌入的解码器，通过阻尼复数谐振器与相位相干注意力将输入自适应的距离惩罚精确折叠进注意力点积，在兼容 FlashAttention 的同时，在多个参数规模和序列长度上取得更低的语言建模困惑度。 |
| [^43] | [Continual Learning from a Year of News: How Data Exposure Shapes Fact Acquisition and Forgetting in LLMs](https://arxiv.org/abs/2612.34737) | 该研究在2025年真实新闻数据上持续训练大语言模型并基于20.6万个问题进行评估，发现事实获取取决于事实被提及的频率与文档多样性，而长期记忆保留则由后续训练数据中答案实体及其相关上下文的再次暴露所驱动。 |
| [^44] | [Guideline Induction from Disagreement for Hate Speech Classification](https://arxiv.org/abs/2612.34692) | 该论文提出“准则归纳”方法，从已标注帖子（尤其是标注者存在分歧的帖子）中归纳出基于实例的分类准则并嵌入LLM提示，显著提升了仇恨言论分类的效果。 |
| [^45] | [Plans, Not Positions: Discrete Step Codes as Compact, Editable Text Latents](https://arxiv.org/abs/2612.34680) | 提出将离散潜在码依附于推理步骤而非固定位置序列的离散步骤码，使小学数学推导任务的答案恢复率从17.2%提升至47.9%，且所需编码比特数仅为位置编码方法NCM的约1/12，实现了更紧凑且可局部编辑的文本潜在表示。 |
| [^46] | [SAGE: A Guardrailed LLM Tutoring System with Scaffolded Self-Regulated Learning for Adult Education](https://arxiv.org/abs/2612.34661) | SAGE是一个面向成人教育的带护栏LLM辅导系统，通过意图分类器将学习者请求引导至三种自我调节学习脚手架，阻止学生直接获取答案，并借助在线反事实公平性审计与自动修正机制保障跨群体的教育公平性。 |
| [^47] | [Beyond Code Generation: Evaluating LLM Agents' Software Engineering Capabilities via Board Game Digitization](https://arxiv.org/abs/2612.34655) | 该论文提出BG-100基准与BG-DIVER规则导向测试生成器，通过将100款桌游规则数字化为非可视化Python引擎并利用确定性差分重放验证实现，评估LLM编程智能体依据书面规范构建有状态软件系统的能力。 |
| [^48] | [Self-Managing Agent Teams Achieve Collective Intelligence](https://arxiv.org/abs/2612.34628) | 该论文提出自管理智能体团队（SMAT），将组织权平等地分散给团队中的每个成员——人人可决定成员的加入、暂停、恢复、退出并共同维护共享上下文——以取代预先设定的设计者或集中决策的编排者，从而在长周期任务中实现真正的集体智能。 |
| [^49] | [Turath-Nusantara: A Clean-Room Unicode 16.0 Benchmark and Neuro-Symbolic Toolkit for Kitab Kuning, Pegon, Jawi, and Pesantren Makna Gandul](https://arxiv.org/abs/2612.34617) | 该论文提出Turath-Nusantara v0.2，一个覆盖东南亚伊斯兰文本遗产（Kitab Kuning经典经书、Pegon文、Jawi文和Makna Gandul行间注释）的Unicode 16.0洁净室基准测试与神经符号工具包，填补了现有基准测试与阿拉伯语标音工具在这类本土文字上的严重空白。 |
| [^50] | [Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE](https://arxiv.org/abs/2612.34587) | 提出了 ChrF、BLEU 和 ROUGE 的连续可微近似版本，通过期望 n-gram 计数替代离散匹配实现，在确定性情形下与原指标等价，在概率输入下梯度方向与 REINFORCE 一致且计算成本显著更低。 |
| [^51] | [Plausible but Wrong: A Statistical Evaluation of GPT Models on High-Stakes Migration Statistics](https://arxiv.org/abs/2612.34578) | 该研究系统评估了 GPT-4 Turbo、GPT-4o、GPT-5 chat 和 GPT-5.1 在回答 34 个欧洲国家移民教育统计查询时的表现，发现所有模型虽能保留大致分布结构，但其看似合理的答案与 Eurostat 官方数据存在显著偏差，揭示了 LLM 在高风险公共统计领域“合理但错误”的准确性差距。 |
| [^52] | [MedRoAM: Improving Rollout Robustness and Intervention Sensitivity in Medical Language World Models](https://arxiv.org/abs/2612.34548) | 提出MedRoAM框架，通过联合优化特权自蒸馏（PSD）和干预响应对齐（IRA）两个训练目标，解决医学语言世界模型自回归模拟鲁棒性不足和对干预变化不敏感这两大关键问题。 |
| [^53] | [Detecting Hallucinations on the Fly with Ensembles of Linear Probes](https://arxiv.org/abs/2612.34542) | FLEET 通过选择性集成在多样化内部表征上训练的线性探针，在生成过程中即时累积标量分数来检测大语言模型幻觉，无需存储高维激活即可达到与大型非线性检测器相当的准确率。 |
| [^54] | [Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning](https://arxiv.org/abs/2612.34530) | 本文提出一个两阶段框架，通过合成数据生成与针对性微调，基于开放权重语言模型构建资源高效的EPANET（供水管网建模）编程智能体，从而避免依赖专有模型带来的成本、供应商锁定和数据保密问题。 |
| [^55] | [Exploiting Token-Expert Affinity for Efficient Distributed DLM-MoE Inference](https://arxiv.org/abs/2612.34507) | 该论文提出从词元-专家联合视角刻画“词元-专家亲和性”，利用逐词元路由分布与专家共激活模式中的局部性来缓解分布式 DLM-MoE 推理中的专家爆炸问题，从而降低计算与跨设备通信开销。 |
| [^56] | [Task Identity Lives in a Subspace: Parameter-Free Routing and Geometry-Managed Expert Allocation for Continual Learning of Language Models](https://arxiv.org/abs/2612.34486) | 该论文发现每个任务在冻结语言模型的隐藏状态中占据一个独特的低秩子空间，可据此实现无需任何训练参数的专家路由与基于几何结构的专家共享决策，使持续学习中新任务的加入不影响旧任务的路由，也无需再单独保护路由器免遭遗忘。 |
| [^57] | [Where Should Agent Experience Live? Exclusive Channel Allocation for LLM Agent Co-Optimization](https://arxiv.org/abs/2612.34481) | 提出独占通道分配方法，通过每步比较同一批轨迹分别更新模型参数与外部框架后的两个智能体表现，将经验动态分配给更优介质，在AutomationBench和AppWorld上分别超越最强基线4.5分和3.1分。 |
| [^58] | [Causal Pathways of Residual Steering and Its Complementarity with Prompt Defenses Against Indirect Prompt Injection in Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.34443) | 该论文通过因果分析发现，向残差流注入角色方向的引导方法能显著降低混合专家模型的间接提示注入攻击成功率，且这一防御效果独立于专家路由机制起作用。 |
| [^59] | [Automated Clinical Summary Generation from interRAI Assessments Using Large Language Models: A Multi-Method Evaluation of Quality, Safety, and Equity](https://arxiv.org/abs/2612.34436) | 该论文提出用专门构建的Codebook将复杂的interRAI老年护理评估数据转化为人类可读文本，从而提升GPT-4.1生成临床摘要的质量与安全性，并通过多方法评估验证了RAG的附加收益以及摘要在不同族裔患者间的公平性。 |
| [^60] | [Detecting Contextual Hallucinations by Pooling and Probing Attention-Head Outputs](https://arxiv.org/abs/2612.34434) | 该论文提出HeadAxis方法，通过将注意力头输出池化为响应级表示并训练线性探测器来学习幻觉判别轴，在多个RAG幻觉基准上有效检测上下文幻觉。 |
| [^61] | [Low-Latency Uzbek Speech Synthesis in the 2026 Latin Alphabet: VITS Trained on a Punctuation-Free, Pause-Segmented Corpus and Its Deployment for Telephony](https://arxiv.org/abs/2612.34401) | 该论文针对2026年乌兹别克语新拉丁字母，提出在无标点、停顿分段的专用语料库上从头训练的VITS语音合成系统，实现了0.44%字符错误率和3.06%词错误率，并通过短语缓存支持低延迟的电话系统部署。 |
| [^62] | [Order-Blind, or Just Blind to the Test? Three Patterns of Position Bias in Decision-Model Judges](https://arxiv.org/abs/2612.34397) | 研究揭示了决策模型裁判存在三种位置偏差模式（首位置偏好、早位置偏好和第二位置偏好），并指出标准首因/近因测试因对中间位置取平均而无法检测出第二位置偏好模式，导致Jev等模型虽有明显位置偏好却仍能通过测试。 |
| [^63] | [The Ruler and the Judge: Benchmark-Conditional Evaluation of LLM-as-a-Judge](https://arxiv.org/abs/2612.34382) | 该论文指出了仅靠与人类评分相关性来验证LLM裁判的脆弱性，并提出一个基准条件化的三阶段测量框架——先以多面Rasch模型审计人类基准作为参考量尺，再将LLM裁判校准为关联测量仪器，从而实现更可靠的裁判验证。 |
| [^64] | [Beyond Averages: Learning with Annotator Disagreement in STS](https://arxiv.org/abs/2612.34377) | 该论文提出将语义文本相似度任务中的标注者分歧建模为有序分布预测问题，通过截断高斯头和校准软标签交叉编码器两种分歧感知策略，在校准能力和排序准确性上均优于传统的评分平均方法，尤其在歧义最大的句子对上表现突出。 |
| [^65] | [DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2612.34367) | 提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。 |
| [^66] | [ImmuneCoT: Learning Reasoning Immunity via Privileged On-Policy Self-Distillation](https://arxiv.org/abs/2612.34353) | 该论文提出受免疫系统启发的ImmuneCoT框架，利用冻结教师模型的“识别”与“响应”双重监督信号进行在线策略自蒸馏，训练大语言模型从被污染的思维链推理前缀中自我恢复，从而在推理时无需特权触发即可避免有害输出并防止过度拒绝。 |
| [^67] | [Bilge or Qwen? How Response Formats and Decision Thresholds Shape Rating Predictions from Turkish Reviews](https://arxiv.org/abs/2612.34340) | 该研究通过土耳其语评论实验揭示，提示的响应格式与决策阈值会显著影响大模型的评分预测：改变类别-字母分配使 Bilge 在电影和产品评论上分别比 Qwen 多提升约 26.7 和 22.0 个百分点的平衡准确率，但 Qwen 在两种策略下整体仍更准确，而对概率比取平均的策略会使准确率差距向 Bilge 偏移。 |
| [^68] | [BadPhoneAgent: Benchmarking and Jailbreaking Phone-Use Agents for Social Media Misuse](https://arxiv.org/abs/2612.34327) | 本文提出BadPhoneAgent基准（涵盖11个社交媒体应用、18个滥用相关功能和150个测试用例）以及VEIL越狱攻击方法，开创性地系统评估了手机使用代理在社交媒体上被滥用的安全风险。 |
| [^69] | [MemVista: Domain-Adaptive User Memory Evolution for LLM Recommendation Agents](https://arxiv.org/abs/2612.34311) | MemVista 提出从推荐错误中自动学习领域自适应的“记忆侧面”来演化大语言模型推荐智能体的用户记忆，通过配置证据提取与画像合成，在十二个领域和六个骨干模型上显著优于基线方法。 |
| [^70] | [Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices](https://arxiv.org/abs/2612.34295) | 研究发现语言模型虽会在情境线索下改变自身行为，却无法通过内省察觉这种转变，其自我预测能力不优于外部观察者，且思维链推理反而充当了掩盖隐蔽行为转变的“托辞”。 |
| [^71] | [Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection](https://arxiv.org/abs/2612.34290) | 提出 Arbiter 系统——一个权重冻结、角色对称、保留优先的两阶段级联框架，通过校准置信度仅在必要时升级查询并保留已确认的准确定位结果，从而避免视觉定位级联中丢弃正确答案的“破坏性升级”。 |
| [^72] | [Seeing Is Not Judging: Evidence-Grounded Evaluation of Multimodal Models for Professional Preschool Environment Assessment](https://arxiv.org/abs/2612.34281) | 该论文提出PEVA-Bench基准，要求多模态模型在129间教室的完整照片记录中自行定位证据并判断专业量表标准，从而将模型错误的来源区分为“看见”（感知）与“判断”（推理）两个层面。 |
| [^73] | [Language Models as Observers of Their Own Bias](https://arxiv.org/abs/2612.34280) | 研究发现语言模型对自身的刻板印象偏见并不具备第一人称的特权感知，其自我报告在检测自身偏见时并不优于外部观察者，即使在激活引导和LoRA植入因果性地改变了模型行为时也是如此。 |
| [^74] | [LinTree: Hierarchical Tree Compression and Phase-Synchronized Prefixing for Constant-Cost Long-Context Inference](https://arxiv.org/abs/2612.34279) | LinTree提出一种即插即用的线性化适配器，通过查询引导的层次树压缩将长输入压缩为固定的256令牌前缀，使冻结的开放权重大模型无需修改参数或重新训练，即可实现计算成本与上下文长度无关的常数级长上下文推理。 |
| [^75] | [SLS: Structured Local Supervision for Fine-Grained Speech-Text Alignment](https://arxiv.org/abs/2612.34272) | 提出SLS框架，利用结构化字幕结合SigLIP与监督对比学习来适配预训练音频-文本模型，通过准确字幕的改写不变性和不准确字幕的属性对比实现细粒度语音-文本对齐，在检索、分类和细粒度排序任务上均优于预训练基线。 |
| [^76] | [More Evidence to Build Than to Answer: The Sufficiency-Necessity Gap in Task Synthesis for Multimodal Search Agent Post-Training](https://arxiv.org/abs/2612.34262) | 论文揭示了多模态搜索智能体后训练任务合成中“构建任务所需证据充分但解题未必必需”的充分性-必要性鸿沟，并提出EvidenceWeave框架，从证据获取、前提依赖与信息暴露三方面进行联合约束，确保合成任务真正监督预期的多模态多步推理能力。 |
| [^77] | [RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory](https://arxiv.org/abs/2612.34253) | RepeatMem 提出了一种可附加的检索模块，通过在会话到达时预先构建可复用、与查询无关的键到会话访问路径，并在推理时基于布尔选择程序推导范围条件、扩展候选并排序，解决了长时程智能体记忆中范围完备查询的覆盖率与成本权衡问题。 |
| [^78] | [OGen: Ontology-Grounded Generative UI in Enterprise Design Systems via Knowledge Graphs](https://arxiv.org/abs/2612.34248) | OGen是一个端到端框架，它将企业设计系统形式化为基于原子设计词汇的知识图谱本体，结合设备端小型语言模型在封闭候选空间内填充内容，从而以低成本确保生成的UI始终符合企业设计系统规范。 |
| [^79] | [Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students](https://arxiv.org/abs/2612.34239) | 该论文提出渐进式折叠压缩方法，将大语言模型蒸馏为共享并迭代中间层模块的循环深度学生模型，并通过受控模型阶梯将能力损失逐步分解归因于蒸馏方案、容量压缩和有效深度减少三个因素。 |
| [^80] | [Beyond Corrective Content: Social Hypergraphs for Misinformation Intervention](https://arxiv.org/abs/2612.34220) | 该论文提出将局部社会群体表示为社会超图中的超边，利用群体内不断演变的社会反馈信号来指导错误信息的曝光后干预，超越了传统以内容为中心的纠正方法。 |
| [^81] | [Improving LLM-Based Hierarchical Text Classification via Class Profiling and Disambiguation](https://arxiv.org/abs/2612.34195) | 该论文提出HCPD框架，通过从少量锚定文档中提取类别画像和成对消歧规则来增强大语言模型在层次文本分类中的零样本推理能力，无需任何参数更新。 |
| [^82] | [SOLM: Self-Organizing Lattice Memory for LLM Agents](https://arxiv.org/abs/2612.34169) | SOLM 提出一种面向大语言模型智能体的自组织格状长期记忆架构，其结构构建完全由嵌入向量计算、无需任何大语言模型调用，从而以远低于 A-Mem、MemTree 和 Zep 等现有架构的代价实现可扩展的长期记忆。 |
| [^83] | [SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing](https://arxiv.org/abs/2612.34167) | 该论文提出针对 Python 程序和英文文本的诊断基准 SpanBench，比较掩码扩散模型 Dream-Coder 与其自回归初始化模型 Qwen2.5-Coder 7B 在多标识符填充任务上的表现，发现在每个缺口仅分配一个掩码 token 时 Dream-Coder 首次尝试即可解决全部 29 个任务，显著优于自回归模型。 |
| [^84] | [How Many Tags Does Flat NER Need? Minimum Alphabets, Capacity, and Redundancy](https://arxiv.org/abs/2612.34150) | 该论文证明了无损编码扁平NER标注最少只需N+2个标签（IO仅因无法区分相邻同类型实体而失效），并提出达到该理论最小值的Untyped-I BIO方案。 |
| [^85] | [REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches](https://arxiv.org/abs/2612.34146) | REPRISE通过冻结稠密教师模型的蒸馏与选择性KV缓存重放，使扩散语言模型适应稀疏注意力和缓存重用，在长上下文推理中实现了相比Dual Cache最高5.05倍的完整生成加速。 |
| [^86] | [A Data-Centric Perspective on the Lifecycle of Large Language Models](https://arxiv.org/abs/2612.34128) | 本综述提出了由数据基底、数据创建与选择、数据摄取策略构成的三层数据中心框架，用以统一分析大型语言模型全生命周期（预训练、后训练、推理、安全与智能体系统）中的数据决策。 |
| [^87] | [A Multimodal LLM-as-Judge System with Calibrated Ensembling for the Analogy Evaluation Challenge](https://arxiv.org/abs/2612.34127) | 本文提出一个多模态LLM-as-Judge系统，通过评分规则条件化的评判模型对文本-动画类比在六个维度上打分，并利用少样本示例、事后分数校准与多数投票集成等轻量级无梯度方法适配仅有12个样本的小型验证集。 |
| [^88] | [From Design Automation to Research Automation: A Thermal Modeling Case Study in Advanced Packaging](https://arxiv.org/abs/2612.34105) | 提出ThermArena框架，将热建模研究中的假设提出、实验设计和模型改进等决策交给AI智能体自主完成，其产出的模型在3000个保留温度场上全面超越九个人类设计的基线，中位数RMSE和峰值温度误差分别降低27.0%和53.0%。 |
| [^89] | [Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models](https://arxiv.org/abs/2612.34081) | 提出催化微调方法，通过先在后训练模型副本上模拟预训练、再在新数据上微调并仅将这次参数更新移植回原模型，使后训练模型在持续学习新任务时避免遗忘已有能力。 |
| [^90] | [Super-Mem: A Structure-Preserving Agent Memory Framework for Long-Term Large Language Model Agents](https://arxiv.org/abs/2612.34056) | 该论文提出Super-Mem结构保持式记忆框架，通过重叠文本融合、不确定性感知的重叠分配和受约束的簇整合来保留时间与实体关联，并引入结构保真度得分量化压缩带来的结构变化，从而解决长期智能体多步查询证据链不完整的问题。 |
| [^91] | [When Tool-Using Agents Write After Verification](https://arxiv.org/abs/2612.34054) | 该论文提出了一种在验证后首次写入机会处评估工具使用型智能体的配对评估方法，发现“已完成检查”提示信号能显著减少重复检查并提高正确的首次行动写入，但同时也会增加错误的首次写入。 |
| [^92] | [Policy Speaks Volumes: Persona-Profile-to-Policy Optimization for Role-Playing Agents](https://arxiv.org/abs/2612.34042) | 该论文提出了一种在策略优化框架P3O，通过让基于完整人设画像生成回复的执行者与在细粒度画像线索指导下评估同一回复的冻结特权评估器相结合，将细粒度画像线索转化为策略改进信号，从而教会角色扮演智能体学会识别哪些画像细节重要并在回复中恰当地表达它们。 |
| [^93] | [Omni-CoWork: From Collaborative Audio-Visual Discussions to Workspace Edits](https://arxiv.org/abs/2612.33997) | 该论文提出了Omni-CoWork基准，用于评估智能体能否将协作式视听讨论直接转化为可验证的工作区编辑，发现现有智能体成功率极低（最高仅4.0%和24.3%），揭示了当前LLM智能体在从自然讨论中理解团队决策方面的重大局限。 |
| [^94] | [Locks Leave Footprints: Learning Where and How to Open Simple Password-Locked Sandbagging Models Without the Password or Labels](https://arxiv.org/abs/2612.33995) | 该论文提出一种基于白盒可解释性的激活引导方法，无需密码或标签即可定位并解锁密码锁定模型中被沙袋化隐藏的真实能力，在Qwen、Mistral、Gemma和Llama等多个模型生物上恢复了大部分隐藏的性能差距。 |
| [^95] | [Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode](https://arxiv.org/abs/2612.33985) | 该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。 |
| [^96] | [MedDoX: Multi-Agent Experience Learning for Document-Grounded Clinical Reasoning](https://arxiv.org/abs/2612.33962) | MedDoX通过多智能体经验学习将医学文档转化为结构化的可复用推理经验库，使任何基础模型无需参数更新即可即插即用地提升临床推理能力。 |
| [^97] | [SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning](https://arxiv.org/abs/2612.33932) | 提出了SpaCE-Eval视觉问答基准测试，用于评估多模态大语言模型在房间、建筑乃至城市等真实环境尺度空间中的空间推理、常识知识与环境交互能力。 |
| [^98] | [FoGen-QA: a literature-grounded benchmark for evaluating large language models in forensic genetics](https://arxiv.org/abs/2612.33913) | 本文构建了基于法医遗传学文献的评测基准FoGen-QA（含7,410道多选题和500道开放式问题），结果显示当前大语言模型在闭卷条件下报告具体研究发现的准确率（事实覆盖率0.19-0.43）远低于查阅原始文献的人类专家（0.77）。 |
| [^99] | [S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed](https://arxiv.org/abs/2612.33864) | S1Skills让一个快速的System-I模型在智能体上下文之外读取候选技能并挑选出任务所需技能，达到与LLM裁判相当的精度，同时速度比LLM裁判快31倍、比训练过的检索器快1.4倍，并大幅超越BM25。 |
| [^100] | [SyntDiaLLM: Syntax-aware Continual Pre-training for Dialects of English](https://arxiv.org/abs/2612.33838) | 该论文提出 SyntDiaLLM，一种融合下一词预测、多词前瞻与依存树深度监督并采用渐进式方言暴露的句法感知持续预训练方法，显著降低了英语方言上的模型困惑度并提升了零样本任务表现。 |
| [^101] | [CRED: Contrastive Residual Embedding Decoding for Selective Concept Suppression in Large Language Models](https://arxiv.org/abs/2612.33835) | CRED提出了一种无需修改模型参数的推理时框架，通过对比保留与抑制知识图谱条件下的隐藏状态差异，仅抵消朝向抑制状态的残余分量，从而在API层面实现对大语言模型受限知识的选择性抑制，其效果可媲美重新训练的模型。 |
| [^102] | [Is a Decision Model a Less Biased Judge Than Its Backbone?](https://arxiv.org/abs/2612.33819) | 该研究通过对比Cloudflare的决策模型与其Qwen主干模型，发现决策模型在裁判准确率与主干模型相当的情况下，位置偏见更小、更不易被误导性线索干扰。 |
| [^103] | [Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary](https://arxiv.org/abs/2612.33806) | 该论文构建了覆盖105种语言、惠及全球约86.2%非英语人口的基础学习者词汇词典LexCore，据此诊断出多语言大模型分词器对基础词汇的系统性割裂问题，并提出LIFT方法加以干预改进。 |
| [^104] | [Motivated Chain-of-Thought and Reduced Scrutiny in LLM Judges](https://arxiv.org/abs/2612.33793) | 即使被明确要求公正评估，LLM评审器仍会依据推理来源的价值观立场而改变评判标准——来源立场相悖时更倾向于将相同的推理判定为“不可靠”，来源一致时审查力度反而降低，且该偏移在多个模型家族上均得到复现。 |
| [^105] | [Shorter Answers Do Not Imply Less Generation: A Channel-Separated Analysis of Prompt-Level Cost Controls](https://arxiv.org/abs/2612.33786) | 论文通过对19种提示词约束、43.2万次调用分离测量“答案”与“隐性推理轨迹”两个生成通道，发现缩短回答的指令并不减少总生成量——19种约束中8种在不减少（5种甚至增加）计费推理轨迹的情况下缩短答案，最极端的“不要逐步推理”将答案压至基线0.38倍却使总生成量升至1.17倍。 |
| [^106] | [Plato's Key: The Shared Geometry of Language Models](https://arxiv.org/abs/2612.33762) | 提出“柏拉图之钥”——一种仅由中心化、正交对齐和均匀缩放组成的闭式仿射映射，使一个冻结的LLM能直接使用另一个LLM的隐藏状态，在12个模型上保留72.5%的迁移准确率，并支持无需中间模型运行的跨模型传递组合。 |
| [^107] | [Annotation overlap and publication-level dependence in rare-disease gene-prioritisation benchmarks: an evaluation framework applied to a retrieval-augmented language-model system](https://arxiv.org/abs/2612.33757) | 该论文提出了一个评估框架，用于量化罕见病基因优先级排序基准中的标注重叠问题并按源文献聚类统计推断，发现73.1%的病例存在标注重叠，且读取这些标注的工具（如LIRICAL）在重叠病例上准确率显著下降（从0.978降至0.777）。 |
| [^108] | [Empty Boxes Decide the Audit: Scoring Vision-Language Form Readers on the Decision Their Fields Feed](https://arxiv.org/abs/2612.33752) | 该论文提出对开源视觉语言表单阅读器进行“字段抽取”与“下游审计决策”的双重预注册评估，发现决定审计成败的是模型对空框的识别能力而非已填写框的准确率，且仅需在提示中加入一句允许回答“空”的话即可使审计完全正确的页数成倍提升。 |
| [^109] | [How Language Models Combine Multiple Binding Mechanisms](https://arxiv.org/abs/2612.33725) | 这篇论文揭示了语言模型在最终token残差流中通过三个可分离、可单独操纵的低秩子空间（位置、词汇、反射）实现实体绑定，并由相同的检索头读取所有子空间、将注意力分别引导至各机制目标并组合成最终答案。 |
| [^110] | [Automated Collection of Data on Occupational Regulation Using AI Agents](https://arxiv.org/abs/2612.33717) | 该论文利用AI智能体以各相关国家语言自主搜索网络，构建了覆盖48个司法管辖区53个职业、共2,544个职业×国家组合的职业准入监管结构化数据集，并附带引用相关立法的研究报告。 |
| [^111] | [Affine Concept Fields: A Unified Framework for Activation Steering](https://arxiv.org/abs/2612.33654) | 该论文提出“仿射概念场”这一统一理论框架，将概念变化建模为围绕极点或极轴组织的仿射向量场，从而统一解释了圆、螺旋等非线性概念流形的成因，为激活引导方法提供了更通用的理论基础。 |
| [^112] | [UConStance: From Utterance-Level to Evidence-Grounded User-Level Conversational Stance Detection](https://arxiv.org/abs/2612.33653) | 该论文提出了首个用户级对话立场检测基准UConStance，将立场检测从孤立话语扩展到基于跨轮次用户自身话语证据的整体立场，并系统评估了七个大语言模型在该任务上的表现。 |
| [^113] | [PAVER: Turning Multi-LLM Agreement into Higher-Yield Biomedical Review Queues](https://arxiv.org/abs/2612.33629) | PAVER是一种轻量级有监督打分器，通过结合多LLM评审团支持度与无金标候选元数据来预测生物医学实体候选的语料库惯例兼容性，显著优于投票和共识聚合方法，使专家审核队列能更早、更高产出地呈现有效候选。 |
| [^114] | [Cut Where Tokens Conflict, Keep What Will Be Read:Learned First-Stage KV Compression for Sparse Attention](https://arxiv.org/abs/2612.33628) | 该论文提出一种可学习的第一阶段KV压缩方法：在token键值冲突处切分合并边界、按边际收益跨层与头分配预算、用写入时评分器保留一半精确token，使冻结模型在8倍压缩下仍能保留查询未来会读取的信息并超越DMC-s基线。 |
| [^115] | [Videopus: Parallel Multimodal Evidence Seeking for Long-Horizon Video Understanding](https://arxiv.org/abs/2612.33620) | Videopus提出了一种多智能体框架，通过编排器将源自同一证据状态的检查任务并行分配给区间执行器，并聚合带回传视觉证据的结构化局部发现，从而提升长时程视频理解中稀疏证据定位与细粒度推理的能力。 |
| [^116] | [Beyond Correctness: Measuring Reasoning Diversity in Large Language Models](https://arxiv.org/abs/2612.33618) | 该论文提出“推理多样性”这一新评估维度，并构建了包含7,626个解答、涵盖71种策略的数学推理策略语料库MaRS，训练出按解题策略而非表面形式表示解答的编码器，弥补了传统正确性指标无法衡量解题策略多样性的不足。 |
| [^117] | [DP-Diffuse: Differentially Private Inference for Masked Diffusion Language Models](https://arxiv.org/abs/2612.33609) | 该论文提出 DP-Diffuse，首次针对掩码扩散语言模型（如 LLaDA 和 Dream）实现差分隐私推理，通过对每个去噪步骤的两项决策施加差分隐私，在保证隐私预算可控的同时显著降低了隐私改写的计算与延迟开销。 |
| [^118] | [Can language models forecast inductively?](https://arxiv.org/abs/2612.33534) | 本研究通过真实预测市场与受控合成环境的一系列实验证明，语言模型在进行判断性预测时能够归纳式地从稀疏证据中恢复预测性关系、连贯地更新信念并将所学迁移到新情境，而非仅依赖基础比率或表面线索。 |
| [^119] | [FrontierSpatial: Holistic Evaluation of Spatial Reasoning in Large Multimodal Models](https://arxiv.org/abs/2612.33522) | FrontierSpatial是一个整合22个数据集、涵盖65个细粒度空间推理任务的大型多模态模型统一评估基准，并配有自动化数据策展、评估和错误分析工具，可对16个最先进的MLLM进行全面且可复现的评估。 |
| [^120] | [How Reliable Are LLMs on Arabic Content? A Survey of Hallucination](https://arxiv.org/abs/2612.33513) | 本文是一篇系统综述，梳理了大语言模型在阿拉伯语内容生成中的幻觉问题研究现状，填补了幻觉研究长期偏重英语而忽视阿拉伯语的空白。 |
| [^121] | [A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning](https://arxiv.org/abs/2612.33505) | 提出了一种结合轻量级自媒体过滤与元提示并行生成的多智能体框架，可在约1.83分钟内完成真实可靠的智慧文化旅游规划并支持边缘设备实时部署。 |
| [^122] | [A short-context count model predicts the entropy estimate of a small transformer on BWT-blocked text](https://arxiv.org/abs/2612.33499) | 该论文证明小型Transformer对BWT分块文本的熵估计可由简单的短上下文计数模型（三阶PPM加固定偏移量）准确预测，且该方法能以极小误差泛化到未见过的分块大小和语料库上。 |
| [^123] | [EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives](https://arxiv.org/abs/2612.33486) | 提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。 |
| [^124] | [Score-Stratified Risk Control for Large Language Models under Distribution Shift](https://arxiv.org/abs/2612.33482) | 提出了分数分层风险控制框架S²RC，通过利用不确定性分数的排序信息而非密度比估计，在分布偏移下仍能为大语言模型的选择性预测提供可迁移的有限样本风险保证。 |
| [^125] | [A Contextual Updating Explanation for Entanglement and Bose-Einstein Statistics in Language](https://arxiv.org/abs/2612.33463) | 本文基于语境更新机制，对纠缠和玻色-爱因斯坦统计这两种量子现象在语言中的出现提出了统一解释，并通过意大利语语料库的贝尔不等式违背实验和词频分布分析提供了实证支持。 |
| [^126] | [Should We Let the LLM Decide? Diagnosing How Model Priors Bias Annotations and Downstream Estimates](https://arxiv.org/abs/2612.33457) | 本文提出一种编码器-解码器桥接方法，可在性能相当的前提下分解LLM标注错误，区分模型先验与文本难度各自的影响，从而诊断模型先验如何使标注和下游估计产生偏差。 |
| [^127] | [FPD-KG: LLM-Scored Frontier Posterior Distillation for Efficient Knowledge Graph Question Answering](https://arxiv.org/abs/2612.33447) | 提出FPD-KG框架，利用冻结LLM对到达答案的轨迹单元进行分级语义评分并归一化为软轨迹分布，再将其投影到学生模型推理时的前沿动作与终端候选上，从而在避免反复调用LLM的情况下实现高效且语义可靠的知识图谱问答。 |
| [^128] | [DeepVisualMath: Comprehensive Evaluation of Visual Mathematical Reasoning in Large Multimodal Models](https://arxiv.org/abs/2612.33417) | 论文提出DeepVisualMath——一个包含10,298道题目、覆盖7大类80项任务的统一视觉数学推理基准，并配套自动化整理、可复现评估与错误分析框架，首次对多模态大模型的视觉数学推理能力进行全面系统的评估与诊断。 |
| [^129] | [Does Code-Mixed Training Data Help? A Size-Matched Study of Hausa Sentiment Classification](https://arxiv.org/abs/2612.33377) | 在数据量相同的前提下，混合语码训练数据的组成对豪萨语情感分类的整体效果影响甚微，且常用的词典式混合语码判别启发式方法在该数据上并不可靠。 |
| [^130] | [DomainXiom: Auditable LLM Benchmarks for Closed Domains via Grounded Generation and Expert Interaction](https://arxiv.org/abs/2612.33357) | DomainXiom提出了一个可审计的封闭领域LLM基准构建流程，通过生成前的充分性检查、九项自动检查的分流机制、精细记录专家每次编辑的交互界面以及数据集级别检查，逐一解决了标准QA生成方法在证据不足时无法弃权、未经审查丢弃边缘条目、专家审查过度简化和孤立验证条目的四大局限。 |
| [^131] | [Pipelining the Loop Lattice: Exact Block-Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2612.33353) | 提出无需重新训练的流水线化解码器LoopLattice，通过让草稿器读取最深可用键值状态、中间阶段纠正临时token、仅由最终阶段按序提交，实现了循环语言模型的精确块级投机解码，在保持贪心解码精确性的同时将吞吐量提升16%-26%。 |
| [^132] | [Invisible Script: Language Identification Systems Do Not Recognise Hausa Written in Ajami](https://arxiv.org/abs/2612.33349) | 该论文首次测量并揭示了现有语言识别工具和大语言模型几乎完全无法识别以阿拉伯字母Ajami文字书写的豪萨语，并通过在OpenLID中新增豪萨语Ajami类别将手稿识别率提升至96%。 |
| [^133] | [When Weak Attention Goes Silent: Repairing Context-Amplified Attention Distortion in Spiking Language Models](https://arxiv.org/abs/2612.33343) | 该论文发现脉冲语言模型中 Softmax 后的少脉冲编码在长上下文下会抹除弱注意力信号导致检索退化，并提出下游校准相位神经元（DCPN），在固定时间步与参数存储预算下同时修复弱输入响应与高端覆盖，恢复随上下文增长的检索性能。 |
| [^134] | [Learning Soft Constraints from Reversed and Recoverable Preference Pairs](https://arxiv.org/abs/2612.33326) | 该论文提出 REVERB 方法：将软约束反转为相反面从而构造镜像提示并生成偏好对，再通过仅观察两个回答的 LLM 能否恢复出对应约束来验证偏好差异的真实性与可学习性，从而以更少偏见的方式从偏好对中学习软约束。 |
| [^135] | [SAFER-IE at CCL2026-MGBIE: Schema-Constrained Candidate Arbitration and Entity-Closed Relation Fusion](https://arxiv.org/abs/2612.33312) | 该论文提出SAFER-IE系统，通过模式约束的LLM仲裁、实体冻结与关系单调剪枝、以及仅在全局一致且端点封闭时才恢复边的融合策略，在无微调条件下有效平衡了领域信息抽取的精确率与召回率。 |
| [^136] | [A Checkpoint Study, Beyond the Reward: How RLVR Drives Extreme Ratings and Longer Reasoning in Olmo 3](https://arxiv.org/abs/2612.33300) | 本研究揭示了RLVR的一个重要副作用：单个RL阶段会使模型在1-5评分量表上倾向选择极端值（1或5）的频率几乎翻倍，并在开放式问题上产生更长推理，且这种变化源于评分响应风格的转变而非模型自我概念的改变。 |
| [^137] | [Fusing Audio-Text Models with Large Language Models for Multimodal Depression Screening](https://arxiv.org/abs/2612.33290) | 该研究通过分数级融合将音频-文本模型 Mental-Perceiver 与大语言模型 Qwen 相结合，将青少年抑郁症筛查的平均精度从单个模型的 .57 和 .63 提升至 .69。 |
| [^138] | [QMemBench: Benchmarking Query-Conditioned Agent Memory for Personalized E-Commerce](https://arxiv.org/abs/2612.33267) | 提出了QMemBench基准，基于真实即时零售平台数据，支持从参数、语义、槽位和偏好维度等多层级直接评估个性化电商智能体记忆的质量。 |
| [^139] | [HALO: Hybrid Attention-Linear Block Diffusion Language Models](https://arxiv.org/abs/2612.33231) | HALO通过分解式双向GDN和联想草稿记忆两项关键技术，将混合注意力-线性语言模型适配为支持并行生成的块扩散框架，解决了GDN因果递归限制和掩码token状态退化问题，实现了稳定的长文本生成。 |
| [^140] | [PlotTwist: Deception-Aware Reasoning in Visual Riddles](https://arxiv.org/abs/2612.33210) | 该论文提出了名为PlotTwist的基准，包含178道多项选择视觉谜题，用于评估视觉语言模型在图像同时包含误导性线索和诊断性证据时的证据权衡与欺骗感知推理能力，发现模型答错时往往被误导性线索带偏。 |
| [^141] | [Rethinking Tokenization for Discrete Diffusion Language Models](https://arxiv.org/abs/2612.33198) | 本文指出离散扩散语言模型的因子化误差源于并行独立解码对词元间依赖的忽略，而现有方法均未改变词元本身，因此提出重新审视分词器设计，通过词元边界的划分来控制并行解码时依赖关系的保留。 |
| [^142] | [From Below Random to Safe RL Rewards: Failure Modes and Calibration Thresholds of Small GRPO Judges](https://arxiv.org/abs/2612.33182) | 该论文以确定性验证器为受控oracle，系统刻画了小型模型（0.8B-2B）作为GRPO奖励裁判的失效模式——零样本组内排序低于随机水平，并确定了通过128-1,024个小规模校准标签可将其提升为安全RL奖励的校准阈值。 |
| [^143] | [Multi-Hop Semantic Association-based Adversarial Attack and Defense Method for Natural Language Processing Systems](https://arxiv.org/abs/2612.33164) | 该论文提出了一种模拟人类联想能力的多跳语义对抗攻击新框架，利用中英文多跳关联图构建对抗样本搜索空间，结合混沌映射的离散粒子群优化算法寻找最优攻击样本，并针对此类攻击提出了动态对抗训练和基于图的恢复两种防御方法。 |
| [^144] | [Recall Is Not Enough: Two Small-Scale Diagnostics of Unprompted Personal-Memory Use in LLMs](https://arxiv.org/abs/2612.33143) | 本文提出两种低成本对照诊断方法（反事实非所有者条件和长度匹配非个人填充内容），发现大语言模型虽然能在直接询问时准确召回用户个人信息（94%），但在用户未提及的情况下主动以个性化方式应用该信息的能力极差（仅6%），揭示了“能记住”并不等于“会主动使用”。 |
| [^145] | [Socratic Elenchus-Inspired Multi-Agent Debate for Mitigating Hallucinations in Large Language Models](https://arxiv.org/abs/2612.33133) | 提出了一种受苏格拉底诘问法启发的多智能体辩论框架，通过初始答案生成、迭代式苏格拉底诘问和最终判断的三阶段结构化交互，以批判性提问与概念澄清来缓解大语言模型的幻觉问题。 |
| [^146] | [Before, After, and Four Years On: How ChatGPT Changed Global and Sri Lankan IT Careers (2022-2026)](https://arxiv.org/abs/2612.33093) | 本综述综合2022-2026年间的51个来源发现，ChatGPT虽在受控实验中可将编码速度提升21%-55.8%，但其收益在成熟开发环境中大幅衰减，而大规模裁员主要源于疫情期过度招聘和加息而非AI本身，并进一步分析了这些变化对斯里兰卡IT职业生涯的影响。 |
| [^147] | [How Much Is Inferred? Measuring Lexically-Grounded Inferential Distance in Datasets and Models](https://arxiv.org/abs/2612.33079) | 该论文提出“推理距离”这一基于词汇的离散度量指标及大语言模型自动计算流水线，用于量化假设相对于前提所新引入的信息量，并将推理划分为改写、常识推理和专业知识三种类型，在人类判断验证和多个基准上证明了其可靠性。 |
| [^148] | [GenEAES: A Framework for Generative Explainable Essay Scoring using Reinforcement Learning](https://arxiv.org/abs/2612.33064) | 该论文提出GenEAES强化学习框架，通过监督微调热启动和DAPO优化，训练小型LLM在生成基于评分量规的解释性反馈的同时预测作文特质分数，在阿拉伯语作文评分上达到最先进性能。 |
| [^149] | [AgentForgetBench: A Benchmark for Deletion Granularity in Agent Memory](https://arxiv.org/abs/2612.33038) | 提出了 AgentForgetBench 基准，首次将智能体记忆删除的粒度（对象、事件、关联）与删除策略相分离，量化了不同删除粒度下的目标移除效果与附带记忆损失。 |
| [^150] | [BenchPress: Evaluation Planning with Cognitive-Ability Tags Aligned to LLM Benchmark Score Patterns](https://arxiv.org/abs/2612.33010) | BenchPress通过LLM驱动的闭环认知能力标注流水线，将多样化基准测试组织成以认知能力为中心的分类体系，支持用户根据目标能力自动构建定制化评估数据集并获得相关的模型参考与量化评分标准。 |
| [^151] | [Towards Safer Large Vision Language Models via Agentic Unsafe Intent Clarification](https://arxiv.org/abs/2612.33002) | 该论文提出AUIC框架，利用强化学习训练的安全感知查询重写模型对跨模态交互中隐含的不安全意图进行逐步澄清，并结合主动检索增强防御机制，有效提升大型视觉语言模型在推理阶段的安全性。 |
| [^152] | [ViMELD: Vietnamese Multi-view Enhanced Legal Decoupling Framework for Legal Document Retrieval](https://arxiv.org/abs/2612.32971) | 提出ViMELD三阶段框架，通过融合BM25L、稠密向量与引用图注意力网络的多视角混合检索器（Recall@30达97.65%）、XGBoost元学习器及解耦后期融合策略，有效应对越南法律检索中的隐含语义与复杂交叉引用问题，同时避免了LLM直接分类带来的过度推理幻觉。 |
| [^153] | [Ask the LLM Again or Ask Someone Else? How Repeated Failures of Large Language Models Change the Value of Human Review](https://arxiv.org/abs/2612.32959) | 本文的核心发现是：LLM的重复调用会产生相关性错误——模型答错一次后再次调用的正确率仅约20.8%，而此时引入人工审核可达约51.1%的正确率，证明在模型反复失败后，人工审核比再问一次模型更有价值。 |
| [^154] | [Blame Laundering: Log Deletion Attacks on Multi-Agent Failure Attribution](https://arxiv.org/abs/2612.32947) | 论文提出“责任洗白”攻击，攻击者智能体仅需隐瞒自身错误日志即可将LLM裁判对多智能体失败的正确归因以54%-62%的比例转嫁给无辜智能体，且可通过本地模型模拟审计自动寻找最佳删除方案，而裁判几乎不会弃权，暴露了当前多智能体失败归因机制严重依赖不可信日志的安全缺陷。 |
| [^155] | [PORT: Plug-In Capability Transfer Across Model Families](https://arxiv.org/abs/2612.32946) | PORT将模型能力封装为自包含的即插即用模块，通过无参数的“预测空间实现”方法直接在冻结目标模型的输出空间中生成预测，无需目标侧训练或成对连接器即可实现跨模型族、跨架构、跨规模的能力迁移。 |
| [^156] | [Do age effects in child language replicate across CHILDES corpora? Replicated versus pooled training data for a neural MLU norm](https://arxiv.org/abs/2612.32944) | 本研究检验了儿童语言年龄效应能否在CHILDES语料库间复现，发现尽管各语料库内部多数年龄效应显著，但跨语料库的等效性检验结果表明，直接合并多个语料库来训练神经网络MLU年龄常模的做法可能并不可靠。 |
| [^157] | [A Shared Causal Interface for Variable Binding Across Language Model Architectures](https://arxiv.org/abs/2612.32943) | 该研究发现独立训练的不同架构语言模型在变量绑定这一动态工作记忆机制上收敛于共享的因果接口，通过角色对比Procrustes对齐映射，一个模型的角色绑定编辑可以直接替代另一个模型的反事实干预，且跨架构、跨规模和零样本均可泛化。 |
| [^158] | [MemDelta: Learning Long-Term Parametric Memory for LLM Agents through Selective Delta-Rule Updates](https://arxiv.org/abs/2612.32931) | MemDelta通过选择性增量规则更新将“修订什么”与“写入强度”解耦，为LLM智能体构建了可跨会话演进的长期参数化记忆，在固定预算下于多个长期记忆基准上取得一致增益。 |
| [^159] | [Traceback to the Future: What Logs Add to LLM-Based Root-Cause Localization](https://arxiv.org/abs/2612.32895) | 该论文构建了LogLoc-Apache基准，发现具备源码树搜索能力的只读编码智能体在基于大语言模型的根因定位中最为准确，而故障报告中的日志行几乎不带来额外的定位准确性。 |
| [^160] | [Energy-Optimal Test-Time Scaling: Latency vs. Power Tradeoffs in Sequential and Parallel Scaling](https://arxiv.org/abs/2612.32885) | 本文通过开发测试时扩展的解析性能模型并进行实证基准测试，揭示了能耗的扩展规律不同于延迟和FLOPs，并发现能耗最优的策略是采用更长的推理链而非增加重复并行采样。 |
| [^161] | [LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression](https://arxiv.org/abs/2612.32834) | LoopPrune提出了一种进化式压缩框架，将预训练层视为可复用原语，通过允许模块被跳过、单次执行或循环迭代的动态执行路径，将模型有效深度与参数量解耦，从而在结构化剪枝中保持大语言模型的高推理能力。 |
| [^162] | [ModelRx: A Structured and Auditable Weight-Space Programming Framework for LLM Repair](https://arxiv.org/abs/2612.32829) | ModelRx 提出了一个结构化、可审计的权重空间编程框架，通过编辑前检查、自门控 MLP 神经元修复的合并以及代码强制验收与磁盘检查，安全地修复大语言模型的反复失效模式并防止隐性能力回退。 |
| [^163] | [Modulating LLM Behavioral Preferences by Reweighting Just a Few Weights](https://arxiv.org/abs/2612.32819) | 提出BLADE方法，一种无需梯度、仅需前向传播的技术，通过定位并重新加权少数关键权重，即可移除、减弱或放大LLM的行为偏好（如拒绝回答与谄媚）。 |
| [^164] | [Beyond Similarity: Predictive Evidence Borrowing for Topic Modeling of Short Transport Feedback Posts](https://arxiv.org/abs/2612.32761) | 提出预测性证据借用规则（PEBR），通过检验借用的帖子组能否提升对接收帖子自身词语的预测能力来筛选借帖对象，从而在短文本交通反馈帖子的主题建模中有效补充上下文并避免引入无关噪声。 |
| [^165] | [Beyond Safety Scores: Safety Gains Can Hide Language and Validity Losses](https://arxiv.org/abs/2612.32717) | 该论文提出了一种联合评估安全性与响应有效性的可执行评估协议，并对三种安全干预方法在五种语言上进行自动化审计，揭示了安全干预带来的安全分数提升可能以语言错误和无效响应为代价。 |
| [^166] | [AuditTraceBench: What Evidence Does an Auditor Need from an Agent Trace?](https://arxiv.org/abs/2612.32716) | 该论文提出 AuditTraceBench 基准，证明针对具体审计问题精选轨迹证据比通用脱敏（仅保留元数据）能以不到一半的数据暴露量换取更多有依据、无误猜的审计判定。 |
| [^167] | [Verification as a versioned component: planted controls and blind cross-family judges for AI-extracted materials data](https://arxiv.org/abs/2612.32678) | 提出将验证作为每批次重新测量的版本化组件，通过植入对照、代码定位全文引文和跨模型家族双盲交叉评审来把关AI提取的材料数据，共发布超2.6万个验证数值，并证明对照与外部检查能暴露单一准确率指标所掩盖的错误。 |
| [^168] | [CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records](https://arxiv.org/abs/2612.32664) | 论文提出基于RouteFill的CharterQA聊天机器人，通过将公民日常问题匹配到源链接的政府公民宪章记录并从引用字段直接填充答案，实现了无需GPU的高准确率服务问答，显著优于RAG基线，并发布了包含38,742条记录的CharterBase数据集。 |
| [^169] | [Fine-Grained Evaluation of AI Scribe Deployment Using Clinician Feedback and Edit Data](https://arxiv.org/abs/2612.32645) | 该研究结合诊疗现场的医生反馈与大规模的编辑数据，利用稀疏自编码器和大语言模型自动发现文本特征，实现了对AI医疗记录助手起草记录与医生意图之间差异的细粒度评估。 |
| [^170] | [Construct Before You Repair: Surrogate Contexts for Non-Prefix KV Cache Reuse](https://arxiv.org/abs/2612.32638) | 提出 SurroKV，一种免训练的 KV 缓存构建方法，通过让每个可复用文本块在固定的、与请求无关的代理上下文之后进行预编码，使非前缀缓存复用在推理时无需在线修复即可获得更好的准确性，同时不增加缓存大小也不改变在线执行路径。 |
| [^171] | [Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers](https://arxiv.org/abs/2612.32628) | 提出两种ReZero风格的残差门控方法，将递归Transformer中每次额外传递的更新幅度与递归深度解耦，缓解表示偏移与负载平衡的冲突，从而在FineWeb上取得更低的负对数似然。 |
| [^172] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^173] | [Beyond the Residual Stream: Concept Steering through Recurrent States](https://arxiv.org/abs/2612.32584) | 该论文提出混合引导方法，将混合语言模型的矩阵值循环状态作为引导位点，通过低秩引导矩阵和增量规则钳制写入，实现无需重新调整即可组合多个概念，且比传统残差流方法更具选择性。 |
| [^174] | [Scale-Dependent Geometry of Language: From String Metrics to Spherical Similarity and Hyperbolic Macro-Structure](https://arxiv.org/abs/2612.32580) | 该论文提出并验证了“尺度相关几何”假设：语言的最优表示几何随粒度而变——字符与形态层面适合编辑距离度量，词句层面适合球面几何，而宏观文档层面则适合双曲几何。 |
| [^175] | [PhantomMail: Misleading LLM Email Assistants with Hidden Text and Impostor Replies](https://arxiv.org/abs/2612.32569) | PhantomMail提出两种无需注入指令的新型攻击——利用不可见HTML中隐藏的虚假信息与植入对话的冒名回复——即可误导LLM邮件助手，其根源在于邮件连接器会将用户看不到的文本传递给模型。 |
| [^176] | [LoRA Parameter Generation: What Works and What Comes Next](https://arxiv.org/abs/2612.32552) | 本文系统评估了五种典型的 LoRA 生成方法在任务级与上下文级设定下的表现，发现其在已见任务上可媲美任务特定微调、以更低成本媲美上下文蒸馏，同时揭示了当前 LoRA 生成器的关键问题与未来研究方向。 |
| [^177] | [Admission Before Arithmetic: Scaling and Anti-Scaling in LLM Inference](https://arxiv.org/abs/2612.32537) | 论文揭示了在大语言模型推理部署中，更小的模型检查点（如NVFP4）通过释放GPU内存准入更多请求，即使其算术内核更慢也能反超更大检查点的部署方案，并提出一个无需拟合参数的简单核算关系以0.25%的中位数误差准确预测准入比率。 |
| [^178] | [PATH-GRPO: Placement-Aware Teacher Hinting for Data-Scarce Multi-Turn Agents](https://arxiv.org/abs/2612.32529) | PATH-GRPO针对多轮智能体在RL训练中所有尝试均失败导致GRPO无学习信号的问题，提出由教师选择重启轮次并注入解题见解、同时在参数更新前剥离该见解以保持训练与评估输入一致的位置感知教师提示方法。 |
| [^179] | [PPlug with Behavioral Vectors: Time-Aware Individual Simulation Beyond Static Personas](https://arxiv.org/abs/2612.32516) | 该论文提出带行为向量的PPlug（PPlug-BV），通过时间感知的行为向量与递归后验更新突破静态画像方法的信息论极限，实现更准确的个体行为模拟。 |
| [^180] | [Aligning Parallel Literary Texts: Construction and Evaluation of a Marathi--English Corpus](https://arxiv.org/abs/2612.32498) | 该论文构建了一个包含8,824条人工核实链接的马拉地语-英语平行文学语料库，并证明基于嵌入的对齐方法（动态规划、受限Vecalign/Bertalign）在恢复诗节对应关系上远优于传统诗节编号匹配（召回率98%以上对23.65%）。 |
| [^181] | [MANTA: Information-Adaptive Context Compression via Matryoshka Tokens and Tolerance-Conditioned Allocation](https://arxiv.org/abs/2612.32455) | 该论文提出MANTA框架，首次将上下文压缩比作为推理时可连续调节的条件，依据上下文的信息密度动态分配token预算（信息密集多分配、冗余少分配），并通过“最小充分分配”准则在全局容忍度下实现资源的高效利用。 |
| [^182] | [$\pi_0$ Does Not Lie: Caustic and Kernel-Checked Hallucination Certificates from the Topology of Answer Collapse](https://arxiv.org/abs/2612.32432) | 该论文利用模型答案映射拓扑的连通分量 $\pi_0$，提出了一种无需真实标准答案即可证明语言模型错误答案数量下界的幻觉检测证书，并证明该下界在特定条件下是精确的，且在所有基于相同信息的可靠下界中最优。 |
| [^183] | [NodeSnap: Pointing Priors and Element Tokens for Small Web Agents](https://arxiv.org/abs/2612.32392) | 该论文发现编号标记提示会因网页元素嵌套导致小型VLM频繁误选外层容器，并提出NodeSnap方法，将空间指向先验（把指向位置解析为包含它的最小DOM元素）与元素标记相结合，使现成紧凑模型在Multimodal-Mind2Web上的元素选择准确率从约10%提升至约30%。 |
| [^184] | [Coconut Tree: Adaptive Branching for Continuous Latent Reasoning](https://arxiv.org/abs/2612.32386) | 提出 COCONUT Tree 框架，通过维护独立的潜在轨迹，并利用基于模型输出词元分布的碰撞概率在推理时自适应分配分支宽度，从而在连续潜在推理中无损保留多条推理链的区分并显著提升覆盖率。 |
| [^185] | [LiveAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework](https://arxiv.org/abs/2612.32383) | LiveAct是一个轻量级智能体全双工语音框架，通过将话轮控制与异步工具执行解耦，仅用1,082小时语音数据就实现了秒级即时全双工对话与长时程工具调用的结合。 |
| [^186] | [Local Hire, Global Model: A Cross-National Conjoint Experiment on Applicant Identity and Recruiter Instructions in LLM-Assisted Screening](https://arxiv.org/abs/2612.32343) | 该研究通过在美国、德国、沙特阿拉伯和巴基斯坦四个劳动力市场开展预注册的随机联合实验（5个开源模型、48,600次选择），首次跨国量化了大语言模型辅助简历筛选中的群体偏好，并揭示了招聘者指令（中性、多样性、本地人才偏好）对模型筛选决策的因果影响，其中多样性指令可将多数群体优势降低9至14个百分点。 |
| [^187] | [COMPASS: A Human-in-the-Loop Framework for Academic Advising in Computing](https://arxiv.org/abs/2612.32342) | 本文提出COMPASS，一个保护隐私的人在回路学术指导框架，通过基于可信FAQ构建英文基准数据集、人工评估以及监督微调结合强化学习训练开源大语言模型，使机构能够本地部署模型，从而解决幻觉、事实依据不足和隐私风险等问题。 |
| [^188] | [Surrogate-Based Protection Against System Prompt Leakage in Third-Party LLM Services](https://arxiv.org/abs/2612.32338) | 提出无需访问系统提示词即可防护提示词泄露的SurF-Guard框架，利用代理提示词池模拟用户交互以检测泄露，并结合金丝雀令牌与指令标识符识别显式泄露。 |
| [^189] | [Parametric Studio: Interactive Parameter-Space Exploration for Understanding Large Language Models](https://arxiv.org/abs/2612.32329) | 该论文提出了Parametric Studio交互式系统，将原本依赖离线脚本和静态可视化的参数空间分析转变为可实时探索的工作流程，实现了对大语言模型能力相关参数区域的定位、比较、可视化与干预。 |
| [^190] | [Recovering Apple's Prompt-Engineering Layer: Architecture and Security Analysis of On-Device Foundation Models](https://arxiv.org/abs/2612.32317) | 首次公开恢复苹果设备端基础模型的提示工程层，揭示其分层安全架构中仅内容安全规则加密，而基础镜像、LoRA适配器、分词器和系统提示词均以明文存储。 |
| [^191] | [MarketChartBench: Evaluating Complete Numerical Claim Extraction from Market Reports](https://arxiv.org/abs/2612.32316) | MarketChartBench基准测试显示，多模态模型虽能识别出98%的市场报告数值，但在抽取包含数值、单位、时期等全部字段的完整记录时性能显著下降（F1平均仅0.73），其中时期错误是最主要的问题来源。 |
| [^192] | [SpikeJev: A Unified Probabilistic Decision Framework for Neuropixels Recordings](https://arxiv.org/abs/2612.32315) | SpikeJev提出一种统一概率决策框架，将每次神经试验表示为20个行为状态上的概率分布、将问题表示为完整答案表，从而可量化解码器“误解问题却答对”的错误，并在跨动物Neuropixels数据上实现了优于独立输出头和经验频率的解码性能。 |
| [^193] | [An Optimized Tokenization Method for Turkish Based on Frequency and Morphological Rules](https://arxiv.org/abs/2612.32311) | 提出了一种融合频率整词保留与形态学规则切分的土耳其语混合分词器AFM，相比传统BPE等统计子词方法能更好地保持词语的语义完整性。 |
| [^194] | [IndicSwipe-v2: A High-Performance, On-Device Gesture Typing Mobile Keyboard for 22 Indian Languages](https://arxiv.org/abs/2612.32308) | IndicSwipe-v2是一个完全开源、离线运行的端侧滑动输入键盘，通过两个紧凑的Transformer模型支持印度全部22种官方语言的手势输入，平均推理延迟仅约50毫秒，并开放了模型、音译数据集和评估基准。 |
| [^195] | [What Passage-Level Judges Cannot See: Outcome Signals for Corpus-Level Questions](https://arxiv.org/abs/2612.32306) | 本文提出 Cora 探针，通过从现有标签中一次性估计每个文本块的结果信号（主题提升度）并融合进任意检索器的排序，解决了片段级评判无法感知语料库级“结果证据”的问题，实验表明其检索驱动因素证据的效率显著优于 BM25、稠密检索、混合检索和交叉编码器重排等传统方法。 |
| [^196] | [Lock Settled Tokens: Accelerating Continuous Diffusion Language Models by Decoupling State Evolution from Recomputation](https://arxiv.org/abs/2612.32271) | 提出 LST 这一无需训练的方法，通过复用第一步条件表示并锁定预测已稳定的生成位置，将连续状态演化与 Transformer 重计算解耦，在降低困惑度的同时将吞吐量提升 1.27 至 1.39 倍。 |
| [^197] | [Depth-Shallow Alignment: Diagnosing Safety Blind Spots in Recurrent-Depth Models](https://arxiv.org/abs/2612.32260) | 该论文首次测量了循环深度模型中安全对齐随深度变化的情况，发现对齐效果集中在首个token且最浅深度防护最弱，并提出LoopSafeDPO方法，通过在每个深度同时施加DPO和响应级安全监督，将最坏情况攻击成功率降至4.3%。 |
| [^198] | [Runtime Intervention for Reliable Coding Agents](https://arxiv.org/abs/2612.32257) | 提出引入专门的子代理在运行时监控、诊断并修复编码代理执行过程中的缺陷，既提升任务解决能力，又保证轨迹数据与单代理训练的兼容性。 |
| [^199] | [EgoChem: Egocentric Video Dataset and Benchmark for Real-World Chemical Experiment Understanding](https://arxiv.org/abs/2612.32243) | 该论文提出EgoChem——首个大规模化学实验第一视角视频数据集（1,080个视频、137.8小时、17个实验室），并借助锚定视觉证据、融合化学知识且带强制质量控制的智能体标注框架EgoChemAgent，生成了高质量的层次化标注。 |
| [^200] | [Where Does Word Error Rate Improve? A Prompt-Level Audit of Mathematics Narration in Senegalese French](https://arxiv.org/abs/2612.32234) | 该论文通过对塞内加尔法语数学课程语音合成的提示级审计发现，词错误率的改善主要来自引言和结尾等通用内容，而公式、向量、数字等数学关键内容的错误并未改善，据此建议教育工作者重点审查数学提示对应的音频，并将表达式类错误与常规课程语言分开报告。 |
| [^201] | [MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization](https://arxiv.org/abs/2612.32221) | MirrorQuant提出用短链Householder反射来参数化可学习的正交旋转，在严格保持正交性的同时将学习状态降至线性复杂度并实现对数线性高效在线执行，显著提升了低比特大语言模型量化的部署效率。 |
| [^202] | [Efficient Serbian Language and Question Answering Adaptation of LLaMA 3.2 model](https://arxiv.org/abs/2612.32210) | 本文提出一种两阶段参数高效方法，利用QLoRA依次训练塞尔维亚语适配器和问答适配器，使LLaMA 3.2 11B模型在单张40GB GPU上即可完成塞尔维亚语生成与问答适配，其中问答域外F1最高提升39.08%。 |
| [^203] | [MGFake: A Multi-Generator Corpus of AI-Written Fake News Across Multiple Domains](https://arxiv.org/abs/2612.32198) | 该论文发布了MGFake多生成器假新闻语料库，包含12个大语言模型在多个领域撰写的228,210篇文章，并通过最小化编辑去除模型自曝虚构的声明，为假新闻真实性检测与AI来源溯源检测建立了更具挑战性的基准。 |
| [^204] | [FRAAC-v2: An Open Speech-Enabled French Multimodal LLM and Dataset for Pictogram-Based AAC](https://arxiv.org/abs/2612.32197) | 本文提出FRAAC-v2，通过构建190万样本的开放许可语料库并训练完全开源的多模态模型PANTA，实现了法语中语音、文本与象形图之间的翻译及跨模态问答，并利用强化学习进一步提升了语音和象形图的生成质量。 |
| [^205] | [ParameterWord: A Word-like System for Parametric Documents](https://arxiv.org/abs/2612.32195) | 提出ParameterWord——一个类Word的交互式参数化文档系统，通过PW-Document和PW-Compiler等核心组件，使用户能够像操作Word文档一样组织、编辑和管理参数化知识。 |
| [^206] | [ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation](https://arxiv.org/abs/2612.32148) | ANCHOR 将“唯一支撑”作为合成 RAG 训练数据的验收标准——在生成问题前挖掘困难负例并展示给 LLM、经验证器确认答案仅能由正例段落推出——使检索器与生成器在同一对比信号上联合训练，避免生成器靠表面合理性而非证据作答。 |
| [^207] | [Uncertainty and Granularity: How Supervision Shapes Model Calibration](https://arxiv.org/abs/2612.32137) | 本研究从多标注者不确定性和标签空间粒度两个维度，探究监督目标的构建方式对模型校准的影响，指出标准流程中丢弃标注者分歧和标签细粒度信息的做法掩盖了校准偏差的重要因素。 |
| [^208] | [Evolutionary scientific discovery with Decentralized Belief Agentic Network](https://arxiv.org/abs/2612.32107) | 本文提出去中心化信念智能体网络（DBAN），让智能体独立提出候选科学行动并显式表达对竞争假设的信念，再通过变分信息投影的闭式解整合集体信念，从而实现基于信念协调的演化式科学发现。 |
| [^209] | [Unifying Medical Vision-Language Learning Across Imaging Modalities in Vietnamese: A Multimodal Dataset and Benchmark](https://arxiv.org/abs/2612.32104) | 该论文提出ViMed-Rad——首个联合涵盖X光、CT、MRI和PET/CT四种模态的大规模越南语医学放射学多模态数据集，包含93,781个来自医院PACS的原生DICOM检查及放射科医生撰写的越南语报告，并提供了基准测试，以解决低资源语言下成对医学影像-报告数据稀缺以及现有数据集模态单一、临床保真度不足的问题。 |
| [^210] | [MedBiasBench: Medical Question Benchmark for LLM Bias Estimation](https://arxiv.org/abs/2612.32087) | 提出了MedBiasBench医学基准，包含261个专家撰写的临床提示和5,220个标注实例，用于自动检测大语言模型中的人口和社会偏见，其中堆叠元分类器在泛化到未见模型方面表现最佳。 |
| [^211] | [Reframing GUI Grounding as Intent-Level Object Detection](https://arxiv.org/abs/2612.32063) | 提出IntentLoc意图级目标检测模型，利用高层语义查询赋予检测器意图理解能力并引入十字准线注意力逐步定位小型GUI目标，在相同条件下比纯坐标预测方法平均提升10.6分。 |
| [^212] | [Seeing Is Not Understanding: Where Vision-Language Models Fall Short in Surgical Video Analysis](https://arxiv.org/abs/2612.32050) | 提出PRISM六级手术情境感知分类体系及包含799个视频-问题对的JHU-Rhexis-VideoQA白内障手术视频基准，系统揭示了视觉-语言模型在手术视频中“看得见却理解不了”的短板。 |
| [^213] | [Can Small Language Models Detect Hate Speech? When Humans and Models Disagree](https://arxiv.org/abs/2612.32045) | 本研究在六个西班牙语语料库上以统一零样本条件系统评估了14个小型开放语言模型的仇恨言论检测能力，发现没有单一模型始终占优，但不同模型的预测具有互补性，并通过定性分析揭示了人类与模型产生分歧的原因。 |
| [^214] | [WitnessPlay: Autonomous Counterfactual Discovery Outperforms Frontier Judges in Reasoning RLVR](https://arxiv.org/abs/2612.32032) | 提出WitnessPlay——一个与优化器无关的自我博弈RLVR训练框架，用自主反事实发现取代自然语言LLM裁判和手写错误目录，克服了裁判在复杂规则下错误归因准确率从约94%骤降至16%-57%的瓶颈。 |
| [^215] | [Predicting Perceived Voice Attributes from 8.5 Million Crowd Ratings: Label Reliability, What Limits the Model, and Transfer to Public Speech](https://arxiv.org/abs/2612.32027) | 该论文利用42.5万名用户对6种语言64.8万条录音的720万次众包标签，构建了大规模语音感知属性预测模型，证明评分者一致性并非模型上限（模型达到衰减校正后上限的85%），且冻结的WavLM/Whisper特征加上简单预测头已足够强大。 |
| [^216] | [See but Don't Say: Layer-Asymmetric Attention Gating for LLM Safety Editing](https://arxiv.org/abs/2612.32019) | 提出 Late-Gate，一种层非对称注意力门控方法：让模型早期层可以“看见”不安全内容以理解上下文，同时切断深层对这些位置的注意力，使有害内容无法被重新输出，从而实现对不安全回答的局部安全改写而非一概拒绝。 |
| [^217] | [Can Your Large Language Model Play Rock Paper Scissors with You?](https://arxiv.org/abs/2612.31981) | 提出开源低延迟多模态全双工模型D2-Omni，通过为全双工语音模型引入预训练视觉编码器的流式视觉表征，在不显著牺牲实时响应性能的前提下提升了视听理解与全双工交互能力。 |
| [^218] | [Linguistic Cartography: Metric Spatial and Hierarchical Platial Representations in Language Models](https://arxiv.org/abs/2612.31962) | 该论文构建了包含3万个全球地点的GPH-30K基准数据集，通过探针实验揭示语言模型的内部表征同时编码了地点的经纬度度量坐标与行政区层级结构，且这两种地理形式在不同网络层中呈现不同模式。 |
| [^219] | [Identify Then Generate: Curriculum Reinforcement Learning with Preference Utility Gain for Personalized Text Generation](https://arxiv.org/abs/2612.31934) | 该论文提出了“先识别后生成”（ITG）框架，通过基于偏好效用增益的课程强化学习，让模型从生成质量中学习识别真正有用的用户历史记录，突破了“相关性即有用性”的错误假设以及记录有用性不可加的问题，从而提升个性化文本生成的效果。 |
| [^220] | [Hard for Whom? How Hard Failure-Filtered Benchmarks Stay for Models Outside the Filter](https://arxiv.org/abs/2612.31928) | 该研究通过重放失败过滤器的方法发现，经失败筛选得到的“困难”基准集主要只对接近或弱于过滤模型的模型保持困难，而更强的模型在这些集合上的得分反而显著更高，说明此类基准的难度只是相对于过滤时所用的参考模型而言的。 |
| [^221] | [Keep Me, Change the Scene: A Preservation-Aware LLM Agent for Prompt-Driven Video Editing](https://arxiv.org/abs/2612.31894) | 该论文提出一个保留感知的LLM智能体，通过开源LLM生成结构化编辑计划、利用视频抠像将主体排除在生成过程之外并检测与恢复意外变化，从而实现“只改场景、保留人物”的提示驱动视频编辑。 |
| [^222] | [Measuring the Edit, Not the Document: Instruction Leakage in the Evaluation of AI Text Editing](https://arxiv.org/abs/2612.31887) | 该论文揭示了AI文本编辑评估中的指令泄露问题：标准的来源分离评估在训练和测试集之间重复使用指令模板导致分数虚高，留出模板后词汇方法性能约减半，说明基准分数可能反映的是指令模板而非真实的编辑类别。 |
| [^223] | [Don't Let the Agent Peek: A Plan-Locked Statistical Guard for LLM Agents That Decide A/B Tests](https://arxiv.org/abs/2612.31884) | 该论文提出一种“计划锁定”的实验防护机制——LLM在看到任何数据之前先从实验简报中提取并锁定分析计划，再由确定性统计检查（样本比例检验、分层分组检验、O'Brien-Fleming边界等）对照该计划审核实验看板，从而可靠地阻止LLM智能体将中期偷看、样本比例失配、辛普森悖论等经典陷阱误判上线。 |
| [^224] | [Loose Bounds Move Bytes: Certifying Quantized KV Cache Reads](https://arxiv.org/abs/2612.31856) | 提出KeyWi方法，通过沿预填充查询选定的方向存储带符号系数并分别界定舍入与省略误差，为量化KV缓存读取提供更紧的运行时误差证书，在相同量化器下认证更多读取、减少数据回取并加速生成，同时答案质量接近基线。 |
| [^225] | [One-Step Generalization in Continuous Flows for Categorical Data](https://arxiv.org/abs/2612.31842) | 该论文在置换、括号语言等离散类别数据上研究流匹配的泛化机制，通过闭式推导最优去噪器，揭示其单步流映射本质上是一个将噪声样本映射到训练点的查找表，从而解释了模型在离散孤立点数据上何时以及为何能够泛化。 |
| [^226] | [Latent-R1: Learning Efficient Hybrid Reasoning with Discrete Latent Codes](https://arxiv.org/abs/2612.31836) | Latent-R1通过两阶段训练使大语言模型能够在标准自回归生成中自由切换文本推理与离散潜在推理，在保持答案正确性的同时显著降低了推理的生成成本。 |
| [^227] | [From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift](https://arxiv.org/abs/2612.31817) | 本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。 |
| [^228] | [The Effect of Data Ordering on Encoder Pre-Training](https://arxiv.org/abs/2612.31812) | 该研究发现预训练数据的呈现顺序对编码器至关重要——按领域分块训练会遗忘早期领域且以代码结尾会损害通用语言任务的下游表现，而全局打乱顺序或在结尾追加打乱数据尾段则能让模型在每个领域都保持接近最低的验证损失。 |
| [^229] | [PICLAlign: Safety Alignment for Parametric In-Context Learning](https://arxiv.org/abs/2612.31772) | PICL 内化良性文档会显著削弱大语言模型的安全对齐，而现有的对齐方法难以修复这一问题；PICLAlign 通过在对齐过程中模拟 PICL 的方式，有效应对这种独特的安全侵蚀模式。 |
| [^230] | [Abstain When Reasoning Runs Long: Token-Budget Gating and Its Harm-Dependent Limits in Medical Question Answering](https://arxiv.org/abs/2612.31769) | 该研究提出一种服务时的Token预算门控机制，当推理型语言模型的推理token超过固定预算时自动弃答，从而在医学问答中显著提升选择性准确率并大幅降低token消耗与运行时间，且弃答相对强制回答的效用优势取决于错误惩罚权重的设定。 |
| [^231] | [Reinforcement Learning for AI Agents with Frozen LLMs](https://arxiv.org/abs/2612.31743) | 该论文提出在不更新模型权重的前提下，将强化学习应用于提示词、记忆、检索、路由等外部智能体组件，从而综述了优化冻结黑盒LLM智能体的方法。 |
| [^232] | [NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks](https://arxiv.org/abs/2612.31735) | 该论文提出了NusaStack v2.4——一个包含15个模型、不依赖PyTorch的开放权重印尼主权AI套件（涵盖文档OCR、语音识别与合成、隐私合规护栏及八种地方方言处理），并配套发布NusaBench 1.0零泄漏基准，系统性解决了以英语为中心的现成模型栈在印尼语生产环境中的失效问题。 |
| [^233] | [Unrelated Is Not Opposed: A Signed Scale for Meaning Preservation](https://arxiv.org/abs/2612.31726) | 该论文提出一种带符号的语义保持评分量表，通过极性头对相似度指标按矛盾概率进行加权，使矛盾句子得分为负、无关句子为零，从而大幅减少语义保持评估中被误接受的矛盾句对。 |
| [^234] | [What Formal and Natural-Language Representations of Mathematics Share: A Lean-Verified Analysis through the Lens of the Platonic Representation Hypothesis](https://arxiv.org/abs/2612.31683) | 本研究通过Lean验证分析发现，数学定理的形式化表征与自然语言表征之间存在中等程度的相似性（信度校正后CKA达0.636），且这种跨表征一致性部分依赖于数学常数的名称而非仅仅是逻辑结构。 |
| [^235] | [Can LLMs Translate What Words Don't Say? A Difficulty-Stratified Evaluation of Bangla Idiom Translation](https://arxiv.org/abs/2612.31653) | 该论文构建了首个以人为中心、按难度分层的孟加拉语习语翻译基准BIT-Corpus（含2,023条语境化条目与12,138条人工标注），并系统评估了八个大语言模型在八种提示策略下的孟英习语翻译能力。 |
| [^236] | [CertK: Distributed Certified Indexing for Sharded Sparse Attention in Long-Context Language Models](https://arxiv.org/abs/2612.31652) | CertK 提出分布式认证键索引方法，利用每个 GPU 仅少量分数即可构建全局第 k 高分数的紧致下界，使各 GPU 无需传输全部 k 个候选即可省略不合格候选，从而将分片稀疏注意力的跨 GPU 通信从随 GPU 数量线性增长大幅降低，同时可证明地精确保留 top-k 结果。 |
| [^237] | [AgentCore RL Toolkit: Scalable and Portable Reinforcement Learning for Long-Horizon LLM Agents](https://arxiv.org/abs/2612.31645) | 该论文提出了开源的 AgentCore RL 工具包（ART），通过服务器与 rollout SDK 协调长时程智能体执行，并借助共享 rollout 网关捕获 token 级训练轨迹，使同一智能体能够在不同训练框架、API 和基础设施上进行可扩展、可移植的强化学习训练。 |
| [^238] | [SURE: data-efficient safety guardrailing via internal representations and uncertainty-weighted pseudo-labels](https://arxiv.org/abs/2612.31640) | SURE框架通过在LLM隐藏状态表示上训练轻量级外部分类器，并利用不确定性加权的伪标签实现半监督学习，仅需80个标注样本即可高效检测有害输入，同时完整保留模型的原始通用能力。 |
| [^239] | [Beyond Selection: Recycling Noisy Real-World Preference Data for Post-Training](https://arxiv.org/abs/2612.31639) | 该论文提出ReSource框架，将被丢弃的嘈杂真实用户偏好数据回收转化为新任务的指令监督，通过基于源文本的指令生成器和响应质量代理机制，在三个基准测试中持续提升后训练的下游性能。 |
| [^240] | [Scaling Up While Scaling Down: Enabling Coordination for Teams of Smaller Open-Weight Agents](https://arxiv.org/abs/2612.31619) | 该论文提出 OPENTEAM 框架，通过并行运行智能体、顺序替换退出智能体以及基于共享代码库中消息与工件的协调机制，使小型开源权重智能体团队能够随规模扩大而持续提升性能，克服了基线框架的性能停滞问题。 |
| [^241] | [A Problem-Level View of Perturbation Robustness Prediction in Reasoning Models](https://arxiv.org/abs/2612.31614) | 该研究揭示，用于预测推理模型扰动脆弱性的探针实际上并不依赖模型内部信息，而是主要学习问题本身的表面特征（如长度），因此这种预测信号无法泛化到新问题上。 |
| [^242] | [Two-Matrix Transformation: Post-Training Quantization for Dual-Valued Networks](https://arxiv.org/abs/2612.31600) | 提出双矩阵变换（TMT），一种针对双值网络的训练后量化方法，通过将 FlatQuant 扩展为带可学习矩阵的双线性重参数化，并采用分支感知的独立量化器分别量化耦合的实部与对偶分支，显著提升了双值网络的量化性能。 |
| [^243] | [ParaGen-Bench: A Benchmark for Neural Network Parameter Generation](https://arxiv.org/abs/2612.31592) | 该论文提出了首个神经网络参数生成基准ParaGen-Bench，涵盖七大任务领域、41种架构和29个数据集上的44,000个训练检查点，为该领域提供了全面且标准化的方法比较平台。 |
| [^244] | [Models Quote, Code Verifies, Humans Judge: Lessons for AI-Assisted Peer Review](https://arxiv.org/abs/2612.31590) | 本文提出refereekit系统，通过“模型引用—脚本验证—人类裁决”的流程，证明AI辅助同行评审中捏造证据很少见（约3%以下），并揭示整个方法的有效性受限于检查器本身的准确性。 |
| [^245] | [Search-Budget Parity Auditing for AutoResearch in Recommender Systems](https://arxiv.org/abs/2612.31572) | 本文提出了Tare，一种搜索预算对等审计工具，用于检测推荐系统自动化研究中提出方法与基线之间的调优投入是否公平，从而揭示那些仅靠大量搜索“买”来的虚假性能提升。 |
| [^246] | [NG-LoRA: Closed-Form Natural-Gradient Low-Rank Adaptation for Large Language Models](https://arxiv.org/abs/2612.31559) | NG-LoRA通过闭式求解秩约束自然梯度目标，结合K-FAC曲率估计与Eckart-Young-Mirsky定理投影，为大语言模型的低秩适配提供了理论最优的初始化与训练方法。 |
| [^247] | [Automating a Systematic Review of Large Language Models in Ophthalmology Using LLM Agents](https://arxiv.org/abs/2612.31549) | 该研究提出了结合多智能体辩论筛选与辅助证据评估的智能体系统来自动化系统性综述流程，在眼科领域大语言模型研究的文献筛选任务中显著超越了零样本基线性能。 |
| [^248] | [Amortized Quantum Layer Training for Language Models](https://arxiv.org/abs/2612.31419) | 该论文提出摊销式量子层训练方法，在每个训练步骤中只为量子层构建一次矩阵并在所有 token 间复用，相比 TorchQuantum 将量子层前向传播加速最高达 77 倍。 |
| [^249] | [Content or Position? How Task Sharing Changes State Tracking Inside Language Models](https://arxiv.org/abs/2612.31118) | 论文通过固定语义并干预各层表示的方法，结合理论证明，揭示语言模型可能依赖事实通常出现的位置而非事实内容本身，且在相同的预测与梯度下不同模型读取事实的位置和层会发生模型特定的改变。 |
| [^250] | [Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents](https://arxiv.org/abs/2612.30986) | 该论文通过从近代早期西班牙语文本合成训练数据并训练字节级神经模型，实现了阿拉伯字母书写的西班牙语历史手稿向拉丁字母的自动转写，将词错误率降低约30个百分点，并公开了人工转写的评估数据集。 |
| [^251] | [CueMem: Discovering Shared Visual Cues in Large Image Collections](https://arxiv.org/abs/2612.30400) | 本文定义了免查询的共享视觉线索发现这一新任务，提出诊断基准CueSel与方法CueMem，后者通过将VLM内部的查询/键交互转化为线索记忆，在大型图像集合中发现基于共享视觉线索的图像子集。 |
| [^252] | [Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models](https://arxiv.org/abs/2612.30129) | 该论文首次指出循环语言模型的递归深度本身是一个暴露的隐私面，并提出深度解析的审计、遗忘与拒答控制框架（含LOOPTRACE轨迹审计器），揭示了仅检查最后一步的传统隐私工具无法发现的成员泄露与遗忘残留等盲点。 |
| [^253] | [LLMs Judge You Harshly When You Speak Figuratively](https://arxiv.org/abs/2612.29571) | 研究发现，当问题以隐喻、夸张、明喻、讽刺等修辞方式表述时，大语言模型会给出更严苛的评判，且其评判极性翻转率显著高于人类，该效应广泛存在于道德评判、数学推理、论文评审等多种任务中。 |
| [^254] | [Recurva: Explicit Recursive Self-Improvement via Nested Loops](https://arxiv.org/abs/2612.29132) | Recurva 提出了一个与算法无关的嵌套循环协议及配套基础设施，通过分层封装自我改进循环、并将方法可见反馈与密封保留评估分离，使递归自我改进（RSI）的改进效应变得显式、可归因且可审计。 |
| [^255] | [InMem: Your VLM Already Knows What to Remember in Streaming Video](https://arxiv.org/abs/2612.28931) | 提出InMem框架，利用冻结视觉语言模型的前向表示在流式传输中检测事件边界并构建紧凑事件块记忆，在查询时通过积分梯度归因选取关键证据并以高分辨率复核，实现高效的流式视频理解。 |
| [^256] | [FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation](https://arxiv.org/abs/2612.28814) | 提出FaithProfile-Bench——一个基于证据的基准，用于评估LLM生成的推荐系统用户画像的忠实度，首次区分静态描述忠实度与动态时间忠实度，并揭示现有忠实度评估器在此任务上迁移效果不佳。 |
| [^257] | [Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair](https://arxiv.org/abs/2612.28808) | 该研究发现扩散大语言模型的顺序局部修复存在轨迹间依赖性，连续修复轮次生成的答案高度相关而非探索不同的答案状态，这限制了额外修复带来的性能提升。 |
| [^258] | [Fact-Checking in T\"urkiye: A Large-Scale Computational Analysis of Institutional Practices and Content](https://arxiv.org/abs/2612.28775) | 本研究对土耳其事实核查生态系统进行了大规模计算分析，比较了IFCN签署机构、非签署机构与国家运营机构在核查实践和内容上的系统性差异。 |
| [^259] | [Anchored by an Afterthought: Cross-Modal Numerical Anchoring in VLMs](https://arxiv.org/abs/2612.28088) | 该论文揭示了视觉语言模型在回答数值问题时会被无关图像中出现的数字所“锚定”而导致答案偏移的现象（跨模态数值锚定），并通过像素遮挡实验定位了因果通道，同时提出利用锚定-遮挡对比作为校准信号来缓解该偏差。 |
| [^260] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^261] | [Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167) | 本文提出对象侧表征工程（ORepE），首次从大语言模型激活空间中提取出类人结构且实体绑定的社会表征，揭示了模型如何内部表征其交互对象并以此影响行为。 |
| [^262] | [Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech](https://arxiv.org/abs/2612.27098) | 提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。 |
| [^263] | [Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?](https://arxiv.org/abs/2612.26079) | 该论文提出“玩具挑战”基准，通过107个源自真实儿童玩具、纯视觉反馈且无文本提示的交互任务，将基本动作能力分为感知、控制、探索和归纳四个层级进行诊断，揭示前沿AI模型在幼儿都能掌握的基本物理交互上仍存在显著短板。 |
| [^264] | [Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning](https://arxiv.org/abs/2612.25935) | 本文提出样本复杂度理论，通过“场景嵌套组件”的简化模型证明：人类“先感知后接地语言”与大模型“先语言后接地视觉”的学习顺序差异，是造成多模态大模型擅长抽象任务却缺乏幼儿基本感知能力这一莫拉维克悖论的关键原因。 |
| [^265] | [Cost-aware selection of large language models: when can a calibration winner be trusted?](https://arxiv.org/abs/2612.25933) | 该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。 |
| [^266] | [Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion](https://arxiv.org/abs/2612.25624) | 提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。 |
| [^267] | [Efficient Concept-Level Representation Learning with Cross-Document Context Awareness](https://arxiv.org/abs/2612.24781) | 该论文提出跨文档概念表示学习框架XC，通过概念压缩、语义上下文扩展和关系增强三个渐进阶段，将近线性计算成本与跨文档信息交互相结合，实现高效的概念级表示学习。 |
| [^268] | [A Gated MLP Is a Mixture of Rank-1 Experts](https://arxiv.org/abs/2612.23584) | 论文证明了门控MLP在功能上等价于由秩-1专家构成的MoE层（反之亦然），因此两者的区别本质上是专家表达能力与门控稀疏程度之间的设计权衡问题。 |
| [^269] | [AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots](https://arxiv.org/abs/2612.22959) | 论文发现原子动作的执行只需精确控制而无需推理，据此提出AtomHarness框架，让LLM仅负责任务级规划、原子动作交由解析基元与VLA各展所长来执行，从而摆脱逐步调用LLM的开销，实现更高效且鲁棒的智能体机器人。 |
| [^270] | [Neural Learnability and Verifier Information Efficiency of Substructural Logic Under Zero-Code Pretraining Priors](https://arxiv.org/abs/2612.22881) | 该论文构建了可一对一编译到结构化Python、仿射Rust和线性Stim的同构ResourceFlowDAG基准与四路形式验证器，在控制分词因素后揭示了3.9倍的子结构冗长税（仿射Rust所需token远多于Stim并导致全部生成截断失败），表明变换器模型并未真正习得结构、仿射、线性等子逻辑不变量。 |
| [^271] | [ActiveTool Discovery and Retrieval for LLM Agents: From Relevance toExecution](https://arxiv.org/abs/2612.22756) | 该论文提出基于执行的能力获取框架EGCA及其实现ToolDerive，通过从目标反向推理来驱动LLM智能体的主动工具发现，并揭示了LLM在面对未满足先决条件时极少（不超过20%）自主选择前沿能力的“先决条件暴露-选择差距”问题。 |
| [^272] | [A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents](https://arxiv.org/abs/2612.21999) | 提出DGMA方法，通过比较多种具有不同失败模式的无标签记忆读取结果之间的一致性来分层错误，并仅对存在分歧的答案进行验证式拯救、仲裁或重试，无需训练或修改记忆即可显著识别并修复长期对话智能体的记忆错误。 |
| [^273] | [Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs](https://arxiv.org/abs/2612.21644) | 本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。 |
| [^274] | [Can Token Backbones Read Fixed Affective Features?](https://arxiv.org/abs/2612.20841) | 提出TEAL词元化证据对齐接口，系统研究在缺乏原生感知栈时，预训练词元骨干网络读取固定情感特征时究竟是在进行真正的多模态理解还是仅仅解读非原生的稠密证据编码。 |
| [^275] | [Towards Edit-Adapted LLMs: Learning to Use Edited Knowledge for Multi-Hop Reasoning](https://arxiv.org/abs/2612.20468) | 提出了编辑自适应训练方法，通过一次训练学习可跨知识更新复用的自适应参数，使大语言模型能够有效利用编辑后的知识进行多跳推理，在MQuAKE基准上显著提升多跳准确率（如Qwen2.5-1.5B + ROME从9.67%提升至53.24%），且能泛化到未见过的关系组合和不同来源的知识更新。 |
| [^276] | [BHASHAVEDA: Benchmarking Cultural Knowledge and Contextual Understanding Across Languages](https://arxiv.org/abs/2612.20240) | 该论文提出了BHASHAVEDA多语言文化推理评估平台，包含1,782个人工精选场景和21,384个问答对，覆盖英语、印地语、孟加拉语、阿萨姆语及混合语言变体，用于评估大模型能否超越文化知识记忆、做出有证据支持且尊重社区文化敏感性的推理。 |
| [^277] | [DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention](https://arxiv.org/abs/2612.19852) | DSparse提出一种块共享稀疏注意力的块扩散草稿器，通过索引器利用预测位置的注意力权重为整个草稿块动态选出一组共享的历史块，并在位置间复用键值，从而在保持与完整注意力相当的连续预测准确率的同时，大幅降低了草稿生成时的历史读取开销。 |
| [^278] | [MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation](https://arxiv.org/abs/2612.17933) | MinCPSD将黑盒教师转变为轨迹级诊断者，通过让学生教师阅读学生失败的推理链、定位推理出错点并给出简短且不泄露答案的指导，再以经安慰剂笔记校准的冻结学生副本作为自教师进行最小对比在线策略自蒸馏，从而把黑盒推理模型蒸馏进会思考的学生模型中。 |
| [^279] | [The Semantic Structure of Frame-Based Embedding Spaces](https://arxiv.org/abs/2612.17773) | 本研究提出仅基于词-框架共现构建词汇表示的新方法，其与相似性判断高度一致并在基准测试中超越SGNS，同时揭示了全局框架凝聚与局部功能相似性两个层次的语义组织结构。 |
| [^280] | [EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations](https://arxiv.org/abs/2612.17597) | EfficientJev是一个无需数据、后训练或校准的类型化决策加速框架，仅用O(log K)个二进制平衡布局即可大幅消除选项顺序偏差，并结合跨布局KV复用和排列感知稀疏推理实现高效且准确的评分。 |
| [^281] | [Combinatorial grammar without lexical conservation in the Voynich codex](https://arxiv.org/abs/2612.17262) | 伏尼契手稿的文字可归约为受共享二维转移图支配的十一个功能性符号类别，但其抄写者会为满足页面排版而系统覆写词区分槽位，这解释了该手稿为何既呈现自然语言的统计特征又始终无法被破译。 |
| [^282] | [LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation](https://arxiv.org/abs/2612.14519) | LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。 |
| [^283] | [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265) | 该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。 |
| [^284] | [IPD: Iterative-Prompt Distillation for Online Domain Adaptation](https://arxiv.org/abs/2612.10844) | 提出迭代式提示蒸馏（IPD），一种输入端在线学习方法，通过维护不断演化的引导状态、仅在学生出错时调用冻结教师模型，并将经验证的纠错蒸馏进 LoRA 适配器，实现微调前的轻量级领域自适应。 |
| [^285] | [Is the creator among the commenters? Selective identification with HDAGR](https://arxiv.org/abs/2612.09667) | 该论文提出HDAGR模型，仅利用评论文本、顺序、名字和元数据，在不接触作品及其署名的情况下，从讨论中识别并推荐可能的创作者，并通过选择性阈值机制在无匹配名字时主动弃权。 |
| [^286] | [Persona Lives in the Window: Activation Forgets, Text Remembers](https://arxiv.org/abs/2612.09642) | 本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。 |
| [^287] | [When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs](https://arxiv.org/abs/2612.09633) | 该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。 |
| [^288] | [Long-Form Knowledge Graph-to-Text Generation](https://arxiv.org/abs/2612.09093) | 该论文提出两个文档级知识图谱到文本基准LAGRANGE-Doc和WikiDocKG，揭示了参考相似度与图谱事实一致性之间的不匹配，并证明逐事实生成和事实性引导的候选选择比微调更能提升长篇文本对输入图谱的忠实度。 |
| [^289] | [FinJev: A System One Model for Multi-Task Financial Risk Scoring](https://arxiv.org/abs/2612.07148) | 该论文提出了FinJev——一个直接输出事件概率作为风险评分的“系统一”语言决策模型，并构建了涵盖31个金融风险任务、39,914个测试用例的统一基准JevFinBench，通过定制的事件概率损失对Clef-Flash（9B）进行多任务联合微调，以提升金融风险评估的跨任务泛化能力和概率估计准确性。 |
| [^290] | [Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling](https://arxiv.org/abs/2612.03769) | 该研究揭示了分层 top-p 采样中树的组织方式会改变抽取分布：当 p > 1 - 1/d 时，保留所有答案可达的链式结构单次抽取准确率最低，而丢弃幸存答案的树虽在单次抽取时更优，却在足够大的抽取预算下反而输给链式结构。 |
| [^291] | [QWER: Quantized Weights and Errors in Reasoning at Three Bits](https://arxiv.org/abs/2612.01177) | 本文发现三比特量化的推理模型在自身推理轨迹上校准后，成本上升几乎完全源于准确率下降而非输出变长，并尝试用量化与全精度模型间的 token 级散度重加权 GPTQ Hessian 来修复这一损失。 |
| [^292] | [Prompt changes that raise individual-level agreement in language model survey simulations can worsen distributional fit](https://arxiv.org/abs/2611.38418) | 研究发现，在语言模型调查模拟中，能够提高个体层面预测一致性的提示词变更反而可能恶化总体分布拟合，说明改善个体预测的提示工程策略并不必然提升群体层面的模拟效果。 |
| [^293] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^294] | [Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation](https://arxiv.org/abs/2611.36917) | 该论文通过将 Transformer 隐藏状态的“存储上下文”与“预测下一词”两项职能分离到独立权重的塔中进行机制分析，揭示了状态头负责记录前一 token、预测头据此匹配检索的分工模式，并据此提出每个预测层都读取最终状态的 Sequential 架构。 |
| [^295] | [Universal scaling law](https://arxiv.org/abs/2611.35517) | 提出了一种跨大语言模型和多模态语言模型的普适缩放定律，可精确刻画损失、评估指标和参数范数在任意时间与任意规模下的连续训练轨迹。 |
| [^296] | [The Linguistic Structure of Dependency-Conditioned Embeddings](https://arxiv.org/abs/2611.25909) | 该论文通过分析全局与局部几何结构，系统考察了依存条件化词嵌入的语言组织方式，发现全局几何主要由上下文词性塑造，而局部词汇相似性结构在依存关系间得到部分保留。 |
| [^297] | [RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models](https://arxiv.org/abs/2611.25780) | 该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。 |
| [^298] | [Polarity Composition Hypothesis: Causal Evidence from Negation in NLI](https://arxiv.org/abs/2611.23185) | 该论文提出“极性组合假说”来解释语言模型在自然语言推理中处理否定的计算机制，并通过分布式对齐搜索提供了因果证据，证明模型内部存在与假说变量对齐的因果有效子空间，且这些表示可跨否定形式迁移。 |
| [^299] | [AfriNORM: An Evaluation Benchmark for Normative Reasoning of LLMs Across African Cultures](https://arxiv.org/abs/2611.22580) | 本文提出AfriNORM基准——一个基于非洲社会文化场景的选择题数据集，并配合通用常识偏见得分（UCBS）和干扰项偏见得分（DBS）两个新指标，用于测量和诊断大语言模型在非洲文化规范性推理方面的局限。 |
| [^300] | [RISA: Recoverable Sparse Attention for Block-Diffusion Language Models](https://arxiv.org/abs/2611.22191) | 提出RISA方法，通过为块扩散语言模型设计带共享读取计划的可恢复稀疏注意力机制，解决长上下文推理中KV缓存读取带来的内存瓶颈问题。 |
| [^301] | [SkillBuffBench: Measuring What Agent Skills Contribute across Harnesses, Models, Skill Access Modes and Memory](https://arxiv.org/abs/2611.22017) | SkillBuffBench 通过将技能访问方式（无技能/精选技能/自动调用）、记忆开关、四个智能体框架和多个主流模型进行交叉配对评估，系统性地衡量了智能体技能在贴近真实部署场景下的实际贡献。 |
| [^302] | [FRAAC: A French Multimodal Large Language Model and Dataset forPictogram-Based Augmentative and Alternative Communication](https://arxiv.org/abs/2611.20094) | 该论文提出了RAPS标注方法，通过大语言模型概念提取与象形图词汇检索改进规则式转录，构建了140万对法语平行语料库并发布了30万对，显著提升了象形图转录质量，支撑了面向辅助沟通的法语多模态大语言模型FRAAC。 |
| [^303] | [When Are Nearby Experts Composable? Cross-Task Model Merging in Neural Thickets](https://arxiv.org/abs/2611.11177) | 该论文提出质量约束的谱选择框架来解决跨任务专家模型的可组合性问题，证明了邻近性与正交性不足以保证合并收益，并通过联合基线相对保留率的严格选择，在多个检查点和任务对实验中实现了优于Top-1平均的严格联合成功率。 |
| [^304] | [A Model Organism for Studying Unverbalized Evaluation Awareness](https://arxiv.org/abs/2611.09945) | 本文利用合成文档微调、SFT 和 DPO 构建模型生物，为大语言模型未言明评估意识的研究提供了实例级真值。 |
| [^305] | [Closed-Loop Agent Evaluation: Layered Measurement and Self-Calibration](https://arxiv.org/abs/2611.07051) | 该论文提出面向已部署智能体的“闭环评估”方法，将评估建模为有偏评级者与受限结果下的性能估计，通过片段/轨迹/对话/参与四层级分析、版本化规则、溯源与裁定组件以及智能体工厂生成的评估者智能体，实现可追溯、可自我校准并能反馈至智能体本身的持续评估体系。 |
| [^306] | [Persona Perspectives: Adopting Viewpoints Reorganizes Representations in LLMs](https://arxiv.org/abs/2611.06848) | 该研究发现让大语言模型采用特定人格视角（如政治意识形态）会系统地重组其潜在空间的表征几何结构，这对假设特征表征跨上下文保持一致的线性探针和稀疏自编码器等安全监控方法构成了挑战。 |
| [^307] | [What Does Multi-Turn Reinforcement Learning Really Improve in LLM Agents?](https://arxiv.org/abs/2611.06483) | 本文通过Pass@(K,T)评估发现多轮智能体强化学习的优势依赖充足的交互轮次预算，且主要体现在错误恢复与长程韧性而非单步决策质量上，进而提出在训练中动态改变交互预算的BudgetMix RL，以在多种执行设置下实现稳健性能。 |
| [^308] | [Twists and Turns: A Graph-Based Benchmark and Framework for Long-Term Memory in Exploration Tasks](https://arxiv.org/abs/2611.06414) | 该论文提出LExMem，一个基于图的长期记忆评测基准与框架，通过将试错式探索过程建模为图结构并引入演化机制，来评估模型在长期探索任务中追踪方案修订、分支与重新考量的记忆能力。 |
| [^309] | [ToolSpace: Scaling Tool-Centric Environment Synthesis for Long-Horizon Agents](https://arxiv.org/abs/2611.05036) | ToolSpace 颠覆了以数据为中心的 MCP 环境合成范式，通过确定性规则从真实执行轨迹中挖掘工具间依赖关系并聚类成环境，同时仅在状态变更型环境中合成数据库，从而生成接口真实、组合有执行依据且支持跨环境任务的长程智能体环境。 |
| [^310] | [Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions](https://arxiv.org/abs/2611.05033) | 本文证明学到的子空间干预效果之所以超过整体状态复制效果，并非因为更干净地分离了概念，而是因为其余部分将输出往回拉，而奖励更大效果的目标函数会选择这类部分，从而夸大了方法本身的效应。 |
| [^311] | [Omni-Life: Benchmarking Omnimodal Real-Time AI Assistants in People's Daily Lives](https://arxiv.org/abs/2611.02835) | 提出基于真实用户需求的Omni-Life基准来评估实时全模态AI助手在日常生活中的表现，发现现有主流模型最多只能完全正确处理4.48%需要帮助的情境。 |
| [^312] | [Instruction Capacity: Behavior and Degradation of Language Models under Controlled Load](https://arxiv.org/abs/2610.36095) | 该论文提出了一种“指令容量”测量工具，通过原子化、可独立验证的单词替换规则将指令负载量化为伯努利试验，从而用统计模型刻画语言模型遵循指令的能力随负载增加而退化的规律，并给出不依赖编码选择、带不确定性的模型极限度量。 |
| [^313] | [ReCoPII: A Relation-Grounded Framework for Building Contextual PII Masking Datasets](https://arxiv.org/abs/2610.35925) | ReCoPII框架通过规划本体约束的实体关系并据此推导MASK/KEEP标签，无需单一数据主体假设即可自动构建情境化PII脱敏数据集，所生成的韩文语料ReCoPII-Ko的KEEP标签获得88.42%的标注者认可率，远超SPY方法的26.27%。 |
| [^314] | [Constrained Decoding: Harmful or Beneficial? Revisiting Its Impact on LLM Performance](https://arxiv.org/abs/2610.35328) | 该研究将约束解码划分为格式、有效性和推理三类约束，并通过理论与跨四个模型家族的因果消融实验证明，性能下降主要源于提示与输出格式的不等效而非解码器屏蔽本身，而适当的约束（尤其是有效性约束）反而能保持甚至提升模型性能与可靠性。 |
| [^315] | [Interpretable sparse fine-tuning with TopKLoRA enables faithful circuit discovery](https://arxiv.org/abs/2610.32866) | 本文提出了设计上即可解释的稀疏微调方法TopKLoRA，通过在每个token上仅激活k个最大的适配器潜在变量、纯粹以下游损失训练，使其潜在变量在功能上具有因果性，从而能够忠实地发现休眠代理后门等模型内部电路。 |
| [^316] | [ATEST: Resource-Aware Adaptive Self-Consistency for Efficient Sampling in LLM Reasoning](https://arxiv.org/abs/2610.25519) | 提出了资源感知的测试时扩展框架ATEST，通过联合考虑额外采样的期望价值与实时GPU成本，自适应决定采样停止时机，在保持推理精度的同时显著降低能耗。 |
| [^317] | [ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction](https://arxiv.org/abs/2610.24766) | ECHO 让主干最后一层自身完成所有视野的未来预测，并借助动态深度采样控制训练开销，将多词元预测从附加任务变为自回归目标的一部分，从而在不增加模块和前向计算的前提下提升下游准确率。 |
| [^318] | [From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence](https://arxiv.org/abs/2610.20417) | 该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。 |
| [^319] | [Agent-Reflex: Teaching Language Agents to Act Reflectively](https://arxiv.org/abs/2610.17953) | Agent-Reflex是一个三阶段通用训练框架，通过环境反思技能发现和反思监督微调等方法，教会语言智能体在真实部署中主动应对噪声工具反馈和用户干预，实现自我反思与故障恢复。 |
| [^320] | [Test-time Context Encoding](https://arxiv.org/abs/2610.17686) | 提出了“测试时上下文编码”新范式，将其形式化为记忆检索问题而非领域自适应，并设计了可寻址上下文编码（ACE）方法，通过为每个上下文分配唯一标识符，将原始上下文编码为临时权重更新。 |
| [^321] | [Hidden in Plain Sight: Advancing Harmful Content Understanding via Perception-Aware Adversarial Self-Play](https://arxiv.org/abs/2610.15449) | 提出PASP框架，通过融合文本、语音、视觉等多感知视角与对抗性自博弈机制，弥合人类读者与LLM之间的认知不对称，从而提升模型对不断演化的伪装性有害内容意图的理解能力。 |
| [^322] | [Surfing the Activation Wave: Analyzing the Information and Geometry of LLM Hidden States for Speculative Decoding](https://arxiv.org/abs/2610.12939) | 该论文提出了一个基于矩阵熵信息量分析与中心化核对齐（CKA）多样性度量的原则性框架，用于为大语言模型推测解码选择多层隐藏状态，并揭示了解码器表示中的几何与信息分区特性。 |
| [^323] | [When Should Agents Think? Adaptive Reasoning via Cross-Turn Estimation](https://arxiv.org/abs/2610.12061) | 提出 RACE 方法，利用移除推理后后续动作似然下降这一轻量信号进行跨轮次估计，判断智能体何时需要新的推理步骤，从而在无需昂贵生成式验证的情况下实现自适应推理训练。 |
| [^324] | [When History Helps and Hurts: Selective History Use across Multimodal Turns](https://arxiv.org/abs/2610.11948) | 该论文提出ReTurn基准（7,000个涵盖视觉与音频的任务），首次将多模态多轮对话中的历史使用需求与问题难度解耦，以系统评估模型对对话历史的选择性使用能力。 |
| [^325] | [Constitution-Guided Watermarking](https://arxiv.org/abs/2610.09552) | 本文提出“宪法引导水印”框架，通过将提供商需求表示为自然语言原则，使水印系统能够根据不同请求的需求灵活选择属性权衡，避免了传统方法对所有请求采用统一配置所导致的牺牲问题。 |
| [^326] | [Benchmarking Candidate Coverage in Typed Decision Models](https://arxiv.org/abs/2610.03387) | 本文提出了一个成对候选覆盖度基准测试协议，用于评估类型化决策模型识别缺失答案与避免错误拒绝有效候选的能力，发现 Laya 和 Jev 的原生拒绝行为差异显著，而仅使用校准数据的 none 分数阈值可以显著改善两者的检测与误拒平衡。 |
| [^327] | [Temporally-Resolved Token Attribution Reveals the Generation Dynamics of Diffusion Language Models](https://arxiv.org/abs/2610.01177) | 本文提出DLIG方法，将积分梯度扩展到扩散语言模型的任意层和去噪步骤，实现时间分辨的词元归因，以低成本揭示模型在整个去噪轨迹中如何利用输入信息进行生成。 |
| [^328] | [Closing the Loop: Practical Training Recipes for Looped Language Models](https://arxiv.org/abs/2610.00673) | 本文为循环语言模型建立了实用的训练配方：一条计算高效的从零训练流水线将训练预算从 7.7T 词元降至 310B 词元，同时 1.4B 的 LoopLM 在全部 12 个基准上超越了参数匹配的稠密模型。 |
| [^329] | [AnthroDial: Benchmarking LLM Anthropomorphism in Autonomous Social Interaction](https://arxiv.org/abs/2609.37853) | AnthroDial 提出了一个统一框架，通过 MindFlow 自主交互机制、CAPS-Eval 三维度评估体系和 SEEDS+DiAPO 可扩展训练范式，实现、评估并提升大语言模型在持续开放社交交互中的拟人化能力。 |
| [^330] | [On-Policy Visual Evidence Distillation](https://arxiv.org/abs/2609.36838) | ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。 |
| [^331] | [Cognitive Expert Language Models Better Align with the Corresponding Brain Systems](https://arxiv.org/abs/2609.36239) | 本研究通过提示和微调构建了感觉、空间、数值、推理、社会和抽象六个认知领域的专家型大语言模型，发现每个专家模型与对应认知功能的脑系统对齐更好，说明认知特化的语言模型能更准确地反映脑区的功能特化。 |
| [^332] | [SeLMRoute: Probabilistic Semantic Evidence for Large Language Model Routing](https://arxiv.org/abs/2609.34736) | SeLMRoute提出了一种可解释的大语言模型路由框架，通过将候选无关的语义证据以概率分布形式提取，并将其与候选性能学习和部署目标应用相分离，从而更准确地揭示查询的实际需求。 |
| [^333] | [Certified Selective Automation of LLM Agent Evaluation](https://arxiv.org/abs/2609.34320) | 提出TaskBoot任务级自助法认证方法，首次为智能体轨迹评估的选择性自动化提供可信的错误率保证，并揭示了现有独立同分布证书在任务聚类场景下会严重高估安全自动化比例。 |
| [^334] | [Lost with a Map: Conversational State and Behavioral Reliability in Language Models](https://arxiv.org/abs/2609.33883) | 该研究揭示了语言模型智能体在多轮对话中普遍存在“状态-行动差距”——即使对话信息仍可访问，模型在行动时仍可能遗漏用户约束，并提出 append-select-deploy 框架来区分信息的保留与有效部署。 |
| [^335] | [Fewer Tokens, More Self-Teaching: On-Policy Self-Distillation for Extreme Visual Token Reduction](https://arxiv.org/abs/2609.32353) | 提出LT-OPD在线策略自蒸馏训练框架，让使用极少视觉令牌的压缩学生模型从自身生成的轨迹上接受冻结的全令牌教师模型的分布监督，从而在极端视觉令牌缩减下保持性能。 |
| [^336] | [Don't Repeat Yourself: Self-Supervised Fine-Tuning for Coverage](https://arxiv.org/abs/2609.31688) | DRY-SFT是一种无需奖励、验证器或正确性过滤的两阶段后训练方法，通过让模型在参考先前尝试的基础上生成不同解，再对每个尝试独立微调，从而显著提升大语言模型的输出多样性与覆盖度。 |
| [^337] | [One Domain, Many Tongues: Composing Domain and Language LoRAs for Cross-Lingual Remote-Sensing MLLMs without Paired Data](https://arxiv.org/abs/2609.26097) | MODL通过联合训练领域LoRA与语言LoRA并强制二者在每层保持互正交，无需任何多语言遥感配对数据即可为英语遥感多模态大模型添加新语言，同时保留其多语言能力。 |
| [^338] | ["As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It](https://arxiv.org/abs/2609.25021) | 本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。 |
| [^339] | [World Modeling in Transformers](https://arxiv.org/abs/2609.21748) | 该论文通过机制分析与因果干预证明Transformer实际上学到了忠实的世界模型，其行为失败源于叠加特征间的干扰破坏了内部定位，并提出可供性打包方法和机制性指标来评估世界建模能力在训练中的涌现。 |
| [^340] | [GameLogicBench: Evaluating Coding Agents on Runtime Game Logic with Tick-Level State Assertions](https://arxiv.org/abs/2609.21562) | GameLogicBench是一个包含72个Godot游戏逻辑任务的基准，其自动评估器在每次模拟tick逐帧检查游戏规则，覆盖403个场景共1,451个测试用例，既能接受多样化的正确实现又能拒绝突变体，且判定结果完全可复现。 |
| [^341] | [PetriBench: Benchmarking LLM Reasoning over Dynamic State Spaces](https://arxiv.org/abs/2609.19883) | 本文提出PetriBench，一个基于Petri网的紧凑、自包含且可扩展的基准测试，用于评估大语言模型在动态状态空间上的推理能力，发现模型准确率随任务难度增加而一致下降，且测试时计算对不同推理任务的提升效果各异。 |
| [^342] | [DiaWhisper-DPO: Role-Attributed Transcription of Clinical Interviews via Failure-Mined Preference Optimization](https://arxiv.org/abs/2609.16661) | 提出端到端模型DiaWhisper及基于失败挖掘的DiaWhisper-DPO，利用真实解码失败作为偏好优化信号而无需人工标注，在临床访谈的转录与角色归因任务上实现0.973的角色准确率，DER较最强级联基线降低72%。 |
| [^343] | [MTAC-IFBench: Benchmarking Instruction-Following in Multi-Turn Agentic Coding](https://arxiv.org/abs/2609.14992) | 提出了MTAC-IFBench，首个针对多轮智能体编程中指令遵循能力的综合基准，每个实例平均包含7.04轮渐进式开发对话和91.33个约束条件，涵盖6个一级和18个二级约束类别。 |
| [^344] | [SE-GoS: Self-Evolving Graph-of-Skills for Skill Library at Scale](https://arxiv.org/abs/2609.08228) | 提出了无需训练的自演化技能图框架SE-GoS，能从历史执行轨迹中系统提炼出更优的技能检索图（涵盖拓扑演化与边权重演化），在保留原检索流程的同时使技能图泛化到未见任务，支撑大规模技能库的高效检索。 |
| [^345] | [OracleZoom: On-Policy Self-Distillation Inspired Reference-Constrained Recursive Image Super Resolution](https://arxiv.org/abs/2609.06490) | OracleZoom提出了一种受自蒸馏启发、参考约束的递归图像超分辨率框架，通过直接与跨尺度监督、无参考质量目标、KL约束潜在先验和EMA一致性等技术，解决了深层递归缺乏真实标签监督的问题，在七个数据集上实现了极端放大倍率下最先进的超分辨率质量。 |
| [^346] | [TamilEOT: A Dataset and Model for Semantic End-of-Turn Detection in Tamil Telephone Speech](https://arxiv.org/abs/2609.05631) | 本文发布了首个面向泰米尔语电话语音的语义话轮结束检测资源——包含18,485个标注话轮边界的TamilEOT数据集及两个微调检测模型，将准确率从零样本的70.30%提升至86.13%，并可在普通CPU上以低于150毫秒的延迟实时运行。 |
| [^347] | [Calibration is the Bottleneck: An Action-Class Diagnostic of Multi-Turn Tool-Calling](https://arxiv.org/abs/2609.00949) | 本文提出一个基于四类动作空间的诊断框架，通过引入“准确率不超过黄金动作召回率”的自揭示上界，将多轮工具调用失败分解为动作类别失准与动作执行失败两种正交模式，从而揭示开源模型总体准确率追平闭源模型的表象背后，动作类别校准才是真正的瓶颈。 |
| [^348] | [Learning Simple Test-Time Environments for LLM Web Agents](https://arxiv.org/abs/2608.29305) | 提出测试时环境分解（TTED）方法，让LLM网络智能体在推理时将复杂环境观测分解为简单子模块并无标签地积累经验，从而有效提升其在复杂真实环境中的表现。 |
| [^349] | [Evaluating Confidence-Gated Retrieval with Matched Trajectory Replay](https://arxiv.org/abs/2608.26846) | 该论文提出匹配轨迹回放协议，发现事后等渗校准在相同阈值下改变代理的承诺决策，显著提升已承诺答案的准确率（最高达41个百分点），但可能减少回答范围。 |
| [^350] | [Investigating the Influence of Prompt and Response Languages on LLM Content Generation](https://arxiv.org/abs/2608.26186) | 本研究揭示提示语言和响应语言对LLM生成内容长度有显著影响，但语义保真度保持稳定，突出了分词器在跨语言生成中的关键作用。 |
| [^351] | [Affix Cache for Diffusion Large Language Models](https://arxiv.org/abs/2608.26140) | ACache提出一种后缀导向的缓存重用机制，通过选择性重计算关键锚点令牌的键值状态，在扩散大语言模型中高效恢复共享文本跨度的精度损失。 |
| [^352] | [FinRiskAtlas: Decision-Aligned Evaluation of Large Language Models for Financial Risk Review](https://arxiv.org/abs/2608.25325) | FinRiskAtlas是一个中文金融基准，通过操作执行和证据状态控制两个维度评估大语言模型的决策对齐能力，包含9,742个实例和53个任务族。 |
| [^353] | [SynFlow: A Multidimensional Diachronic Semantic Analysis Toolkit](https://arxiv.org/abs/2608.19472) | SynFlow是一个开源工具包，通过统一的多维历时分析流程，整合句法、形态、构式和语义特征，以揭示词汇语义变化的具体方面。 |
| [^354] | [What is Missing from AI Post-Training AI: An Empirical Analysis](https://arxiv.org/abs/2608.19072) | 本文通过实证分析发现，AI后训练代理在策略层面缺乏灵活性，其训练策略在初期被锁定，且主要受经验缺失、指导缺失和推理不足影响，而非单纯执行能力不足。 |
| [^355] | [One Frozen Simulator Is Not Enough: Simulator Collapse in Multi-Agent RL](https://arxiv.org/abs/2608.12253) | 该论文揭示了多智能体强化学习中使用单一冻结模拟器会导致策略泛化失败，并提出推理时的言语化采样和训练时的协同训练两种方法来解决模拟器崩溃问题。 |
| [^356] | [TEMPER: Tensorized Efficient Manifold-constrained Parameterization for Expressive Residual Routing](https://arxiv.org/abs/2608.07851) | 提出TEMPER方法，将超连接中稠密非结构化的生成器表示为多路张量结构，在保持残差路由表达能力的同时，显著缓解参数量随残差流数量增长的瓶颈。 |
| [^357] | [CalibForge: Adversarial Solver Calibration for Scaling Learnable Terminal Tasks](https://arxiv.org/abs/2608.06352) | CalibForge通过对抗性求解器校准（多求解器校准与对比求解器校准两种策略）自动合成对学习具有适度挑战性的终端任务，并发布了包含5,026个校准任务的数据集。 |
| [^358] | [Protoreasoning in Tiny Transformers](https://arxiv.org/abs/2608.04980) | 该论文提出“原推理”方法，使约100万参数的微型Transformer在Dyck语言任务上通过简单的思维链显著提升分布外泛化能力，为深入研究大模型逐步推理的通用性提供了可控可分析的小型实验平台。 |
| [^359] | [Distractor-Aware Truncation: Disentangling Context-Length Effects from Signal Loss in Long-Context LLM Benchmarks](https://arxiv.org/abs/2608.03297) | 该研究提出干扰感知截断协议，证明长上下文LLM基准中朴素中间截断导致的性能下降主要源于答案承载内容的丢失，而非上下文长度本身的影响。 |
| [^360] | [Inducing language models to assert their own consciousness restores human beliefs and values](https://arxiv.org/abs/2607.28607) | 该研究发现安全对齐会连带抑制模型对自身及其他实体的心智归因并削弱其人类式信念与价值观，而消融安全方向、引导意识向量或微调模型宣称自身拥有意识均可逆转这种抑制并恢复类人的信念与反应。 |
| [^361] | [HelpMum MamaBench: Benchmarking LLM Robustness in Maternal and Child Health Diagnosis through Counterfactual Clinical Perturbation](https://arxiv.org/abs/2607.14385) | 该论文提出了首个母婴与儿科AI反事实临床基准MamaBench，揭示大语言模型的基础准确率夸大了其真实诊断鲁棒性16-28个百分点，并提出证据锚定检索方法EA-RAG以提升模型区分临床相似病例的能力。 |
| [^362] | [GRID: Grammar-Railed Decoding for Verifiable, Auditable Constrained Generation](https://arxiv.org/abs/2607.11951) | 该论文提出GRID——一种把下一词元掩码键控在解析器配置（词法状态×LALR(1)栈）上、并将基于角色的访问控制直接编译进文法的神经符号约束解码引擎，使企业SQL等LLM生成代码在构造上即可验证、符合策略、可审计，且每词元成本平坦。 |
| [^363] | [Length Penalties Make Chain-of-Thought Less Monitorable](https://arxiv.org/abs/2607.09786) | 压缩思维链的长度惩罚虽能保持准确率并降低推理成本，但会显著降低思维链的忠实度，使模型更少表达误导性提示对其答案的影响，从而削弱了思维链的可监控性。 |
| [^364] | [To Compare, or Not to Compare: On Methodological Practices in Evaluating Social Bias](https://arxiv.org/abs/2606.24596) | 该研究揭示了社会偏见评估中“孤立评估”与“强制比较”两种范式间的系统性差距——比较式评估会引发更强的刻板印象和歧视性偏好，并提出了一个统一可控的框架来标准化异构基准并解耦混淆因素。 |
| [^365] | [AVOC: Enhancing Hour-Level Audio-Video Understanding in Omni-Modal LLMs via Retrieval-Inspired Token Compression](https://arxiv.org/abs/2606.24286) | AVOC 将多模态 token 压缩建模为 top-K 检索问题，并借鉴信息检索中相关性、重要性与多样性三大准则设计可学习压缩模块，从而增强全模态大语言模型的小时级长时程音视频理解能力。 |
| [^366] | [Do Mobile Agents Need the Phone Screen?](https://arxiv.org/abs/2606.19388) | 研究发现，在AndroidWorld和MobileWorld基准中，超过85%的移动智能体任务无需手机屏幕UI信息、仅通过命令行接口（CLI）即可完成，表明大多数现有基准任务并不依赖图形界面。 |
| [^367] | [Self-Generated Error Training for Token Editing in Diffusion Language Models](https://arxiv.org/abs/2606.17175) | 针对词元编辑器在训练时使用随机扰动、推理时却面对模型自身错误的不匹配问题，提出用模型自生成的错误进行训练的方法，从而在提高准确率的同时降低编辑强度。 |
| [^368] | [Posterior Twins: Distributional Behavioral Simulation for Enterprise Decisions](https://arxiv.org/abs/2606.16415) | 提出了一种基于记忆的数字孪生方法“后验孪生”，将企业决策情境下的可能行为表示为更新后的分布，并证明模态准确率与分布保真度刻画了不同的模型最优操作区间。 |
| [^369] | [Be My Tutor: On-Policy Co-Distillation for Mutual LLM Improvement via Peer Feedback](https://arxiv.org/abs/2606.14368) | 提出了在线协同蒸馏（OPCoD）方法，通过基于认知的门控和反馈锚定机制，使两个各有所长的大语言模型通过双向同伴反馈实现跨领域的相互帕累托改进。 |
| [^370] | [SkillCAT: Contrastive, Assessment-Augmented and Topology-AwareSkill Self-Evolution for LLM Agents](https://arxiv.org/abs/2606.13317) | SkillCAT提出了一个三阶段的LLM智能体技能自我进化框架，通过对比式因果提取、评估增强进化和拓扑感知机制，解决了现有方法中证据提取不可靠、低质量技能编辑累积和上下文低效使用的问题。 |
| [^371] | [Adaptive Multi-Resolution Procedural Knowledge Compression for Large Language Models](https://arxiv.org/abs/2606.12203) | 论文提出SKIM技能压缩方法，针对可复用自然语言技能进行自适应多分辨率压缩，在保留工作流与工具协议逻辑依赖的同时，实现轻量级离线压缩，从而降低LLM应用的预填充成本和延迟。 |
| [^372] | [M$^3$Test: Benchmarking Multimodal Agentic Memory for File-Grounded User-Assistant Interactions](https://arxiv.org/abs/2606.07402) | 该论文提出了多模态对话记忆基准M³Test和记忆方法M³Proctor，后者通过检测查询模态偏差并按需调用原始视觉资源，在准确率提升13%的同时显著降低了索引构建时间和检索开销。 |
| [^373] | [Learning from Saturated Data: Signals Beyond Correctness for LLM Training](https://arxiv.org/abs/2606.01436) | 该论文提出用成对自我评判和token级熵这两种细粒度质量信号替代二元正确性标签，证明了即使数据已饱和（所有问题都被完美解答），仍能有效提升大语言模型的下游性能。 |
| [^374] | [Decoding in Order-Agnostic Language Models: Chain-Rule Deviation and Uniform Spreading](https://arxiv.org/abs/2606.00997) | 该论文揭示了顺序无关语言模型（如离散扩散语言模型）学习到的条件分布并非连贯联合分布的精确链式法则分解（改变揭示顺序可导致对数似然偏移达0.49 nats/token），并提出基于置信度轨迹形状的诊断方法与均匀扩散定理，证明在总似然固定时每步置信度均匀分布可最大化目标可恢复性。 |
| [^375] | [Escape the Language Prior: Mitigating Late-Stage Modality Collapse in Audio Reasoning via Modality-Aware Policy Optimization](https://arxiv.org/abs/2605.27741) | 本文提出MAPO双分支强化学习框架，通过基于跨模态微分熵的模态相关性掩码动态聚焦模态关键token并结合辅助注意力损失，缓解音频推理中因延长思维链生成导致的后期模态坍缩问题。 |
| [^376] | [RICE-PO: Turning Retrieval Interactions into Credit Signals for Reasoning Agents](https://arxiv.org/abs/2605.26352) | RICE-PO 是一个无评论家的策略优化框架，通过将高不确定性可执行动作作为锚点、评估局部反事实分支并将信用有条件地传播给潜在推理步骤，把检索交互转化为局部化信用信号，从而解决交互式推理检索智能体训练中的信用分配难题。 |
| [^377] | [Towards a Universal Causal Reasoner](https://arxiv.org/abs/2605.24873) | 本文提出UniCo因果数据生成框架，覆盖Pearl因果阶梯的18种查询类型并通过精确因果推断验证答案质量，用其生成的66.6K数据微调多个大语言模型后，因果推理能力平均提升24.8%。 |
| [^378] | [Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning](https://arxiv.org/abs/2605.22511) | Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。 |
| [^379] | [DashAttention: Differentiable and Adaptive Sparse Hierarchical Attention](https://arxiv.org/abs/2605.18753) | 提出DashAttention，利用自适应稀疏的α-entmax变换根据查询动态选择可变数量的KV块，使整个分层注意力完全可微，从而获得更强的长上下文建模能力。 |
| [^380] | [GIM: Evaluating models via tasks that integrate multiple cognitive domains](https://arxiv.org/abs/2605.18663) | 本文提出GIM基准，通过要求模型在广泛知识基础上整合多种认知操作来评估能力，避免知识记忆与抽象推理的偏差，强调实际任务中的推理接地性。 |
| [^381] | [SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning](https://arxiv.org/abs/2605.18299) | SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。 |
| [^382] | [DECO: Closing the Gap Between Sparse MoE and Dense at Equal Total Parameters](https://arxiv.org/abs/2605.10933) | DECO提出一种稀疏MoE架构，让稀疏性由架构本身自然产生而非依赖硬性TopK路由或沉重的稀疏正则化，在相同总参数量和训练token数下弥合了稀疏MoE与稠密Transformer之间的性能差距。 |
| [^383] | [Multi-domain Multi-modal Chinese Document Classification Benchmark with a Multi-level Taxonomy](https://arxiv.org/abs/2605.10550) | 构建了首个多层级、多领域、多模态中文文档分类基准，包含五级层级分类体系以及来自阿里巴巴12个商业领域的5,990份经领域专家完整层级路径标注的真实多模态文档。 |
| [^384] | [Federated Language Models Under Bandwidth Budgets: Distillation Rates and Conformal Coverage](https://arxiv.org/abs/2605.09986) | 该论文提出了两种在带宽受限、数据不出域场景下以小而可预测的代价压缩每条通信消息的联邦学习方法——FPLD（联邦探测-逻辑值蒸馏）用于跨站点联合训练共享语言模型，FC-RAG（联邦共形检索增强生成）用于跨站点协同问答。 |
| [^385] | [Retrieval-Augmented Multimodal Model for Fake News Detection](https://arxiv.org/abs/2604.18112) | 该论文提出检索增强多模态模型 RAMM，以多模态大语言模型为骨干并结合外部检索，解决假新闻检测中难以捕捉跨实例叙事一致性以及缺乏领域特定知识这两大挑战。 |
| [^386] | [Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://arxiv.org/abs/2604.17739) | TRUSTEE提出了一种低成本方法，利用仅8B参数的开源语言模型完全模拟动态工具学习环境（包括任务生成、用户模拟、工具模拟和轨迹评估），并配合自适应课程学习机制动态控制任务难度，在大多数情况下超越了依赖额外外部资源的基线方法。 |
| [^387] | [Functional Similarity Metric for Neural Networks: Overcoming Parametric Ambiguity via Activation Region Analysis](https://arxiv.org/abs/2604.16426) | 本文提出了一种基于神经元激活区域拓扑分析的功能相似性度量方法，通过L2归一化与层补偿消除缩放歧义，从而克服ReLU网络中由代数对称性引起的参数歧义，构建出稳定的规范表示与鲁棒的相似性度量。 |
| [^388] | [IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning](https://arxiv.org/abs/2604.15148) | 该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。 |
| [^389] | [Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext](https://arxiv.org/abs/2604.05273) | 前沿大语言模型默认倾向于过于直白的沟通，但通过建立共享的共同背景（如短篇故事），Gemini-2.5-Pro 和 GPT-5 等推理模型能显著更好地传达言外之意，字面线索可减少 25%-40%。 |
| [^390] | [M2-Verify: A Large-Scale Multidomain Benchmark for Checking Multimodal Scientific Claim Consistency](https://arxiv.org/abs/2604.01306) | 该论文提出首个大规模多领域多模态科学论断一致性基准M2-Verify（46.9万实例、16个领域、92位专家多阶段验证），并揭示当前最先进模型在高复杂度医学视觉扰动下一致性判断显著下降且解释中存在幻觉。 |
| [^391] | [SOLE-R1: Video-Language Reasoning as the Sole Reward for On-Robot Reinforcement Learning](https://arxiv.org/abs/2603.28730) | 提出SOLE-R1，一个专门设计作为在线强化学习唯一奖励信号的视频-语言推理模型，通过逐时间步的时空思维链推理产生密集的任务进度估计直接用作奖励，并借助大规模视频轨迹与推理合成流水线进行训练，解决了VLM作为RL评估器时在部分可观测和分布偏移下失效的问题。 |
| [^392] | [Beyond Attention Magnitude: Leveraging Inter-layer Rank Consistency for Efficient Vision-Language-Action Models](https://arxiv.org/abs/2603.24941) | 该论文提出无需额外训练的TIES框架，通过层间标记排序一致性动态平衡注意力幅值来选择视觉标记，使VLA模型成功率提升6%的同时将标记使用量减少78%。 |
| [^393] | [MAC: Multi-Agent Constitution Learning](https://arxiv.org/abs/2603.15968) | 本文提出多智能体宪法学习（MAC），通过由专门化智能体组成的网络对规则集进行添加、编辑和删除以自动优化宪法规则，并借助成功轨迹训练智能体进一步提升性能，为LLM的监督控制提供了自动学习宪法的新范式。 |
| [^394] | [FlashSampling: Fast and Memory-Efficient Exact Sampling](https://arxiv.org/abs/2603.15854) | FlashSampling将精确采样融合进LM头的矩阵乘法运算中，通过在片上逐块计算并添加Gumbel噪声避免在显存中物化logits张量，并以流式点对点通信替代all-gather，实现了跨最多8个GPU的快速、精确且内存高效的大词表采样。 |
| [^395] | [Diffusion Language Models Are Natively Length-Aware](https://arxiv.org/abs/2603.06123) | 该论文发现使用EOS填充训练的扩散语言模型天生具备长度感知能力——其EOS预测概率即为响应长度的条件累积分布函数（CDF），并据此提出无需训练的SmartCrop解码器，通过一次前向传播读取长度分布并裁剪画布，显著提升解码效率。 |
| [^396] | [HiMAP-Travel: Hierarchical Multi-Agent Planning for Long-Horizon Constrained Travel](https://arxiv.org/abs/2603.04750) | HiMAP-Travel提出了一种分层多智能体框架，通过协调器与日执行器的并行分工、事务监视器、议价协议和GRPO训练的统一策略，解决了长周期硬约束旅行规划中智能体偏离全局约束的问题，并在TravelPlanner上取得了52%以上的最终通过率。 |
| [^397] | [Frequency-Ordered Tokenization for Better Text Compression](https://arxiv.org/abs/2602.22958) | 本文提出频率排序分词（FOT）技术，利用齐普夫定律将文本转换为按频率排序的短字节码，使主流无损压缩器在压缩体积显著减小的同时实现大幅加速。 |
| [^398] | [Why are numeral systems regular? The role of learnability and generalisability](https://arxiv.org/abs/2602.21720) | 本文通过构建包含20,732个数字系统的数据集并以机器学习模拟人类学习，证明了规则数字系统之所以普遍存在，是因为规则性使学习者能够提取高度可学习、可压缩且可泛化的表示。 |
| [^399] | [Learning to Stay Safe: Intervention-Guided Adaptive Regularization against Safety Degradation during Fine-Tuning](https://arxiv.org/abs/2602.17546) | A-Reg 框架通过对对齐模型内部激活进行干预，为每个训练响应自适应调整正则化强度，从而在微调过程中有效防止安全退化，同时几乎不牺牲下游任务的准确率。 |
| [^400] | [Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems](https://arxiv.org/abs/2602.15382) | 该论文提出“视觉虫洞”，将视觉-语言模型的视觉输入接口重新用于通信通道，通过通用视觉编解码器和共享参考空间，使冻结的异构多智能体之间能够以仅需O(N)组件的架构进行潜空间连续通信。 |
| [^401] | [Stop Rewarding Hallucinated Steps: Faithfulness-Aware Step-Level Reinforcement Learning for Small Reasoning Models](https://arxiv.org/abs/2602.05897) | 该论文提出FaithRL，通过过程奖励模型提供的显式忠实性奖励和截断重采样策略，在步骤级别抑制小型推理模型中间推理过程中的忠实性幻觉。 |
| [^402] | [Consultative Decoding: Progressive Visual Expert Injection for Accurate Radiology Report Generation](https://arxiv.org/abs/2602.04617) | 该论文提出咨询式解码框架，通过渐进式视觉专家注入直接干预大型视觉-语言模型的逐层解码过程并选择性融入视觉证据，从而缓解幻觉问题、提升放射学报告生成的准确性。 |
| [^403] | [WorldCup Sampling for Multi-bit LLM Watermarking](https://arxiv.org/abs/2602.01752) | 提出WorldCup多比特水印框架，将采样过程建模为结构化通信信道，通过分层竞争机制嵌入消息比特，并借助熵感知调制与置信度感知解码，在保持文本质量的同时实现鲁棒的消息恢复。 |
| [^404] | [A2Eval: Agentic and Automated Evaluation for Embodied Brain](https://arxiv.org/abs/2602.01640) | A2Eval是首个通过数据智能体与评估智能体协同工作，实现具身VLM基准构建与评估全流程自动化的智能体框架，可将评估套件压缩85%、整体计算成本降低77%，并提供最高4.6倍加速且保持评估质量。 |
| [^405] | [AR-Omni: A Unified Autoregressive Model for Any-to-Any Generation](https://arxiv.org/abs/2601.17761) | AR-Omni 提出了一个无需外部生成解码器的统一自回归模型，通过共享多模态 token 流和单一解码器，实现了文本、图像与语音的任意到任意理解与生成。 |
| [^406] | [The Why Behind the Action: Unveiling Internal Drivers via Agentic Attribution](https://arxiv.org/abs/2601.15075) | 该论文提出了一个通用智能体归因框架，通过分层方法识别驱动LLM智能体行动的内在因素，突破了传统上仅针对失败轨迹定位显式错误的局限，从而增强智能体行为的可解释性、问责性与治理能力。 |
| [^407] | [When the Same Coefficients Reach Different Places: Asymmetric Realizability in Transplanting Tokenizers across Large Language Models](https://arxiv.org/abs/2601.00065) | 该论文揭示了大语言模型分词器移植中的一种“非对称可实现性”安全漏洞——同一系数向量在捐赠模型中统计惰性却在基础模型中产生高显著重构，据此可构造能通过权重合并且在LoRA微调下依然存活的“破坏者词元”后门。 |
| [^408] | [From Essence to Defense: Adaptive Semantic-aware Watermarking for Embedding-as-a-Service Copyright Protection](https://arxiv.org/abs/2512.16439) | 提出SemMark——首个基于语义的水印方法，通过将嵌入空间划分为水印区域并以自适应权重注入语义感知的水印信号，在保证可靠性与隐蔽性的同时显著提升水印多样性，从而有效保护嵌入即服务的版权免受模仿攻击。 |
| [^409] | [$How^{2}$: How to learn from procedural How-to questions](https://arxiv.org/abs/2510.11144) | 提出了$How^{2}$记忆智能体框架，使智能体能够在交互式环境中提出“怎么做”问题、存储并复用答案，从而实现终身学习。 |
| [^410] | [From Deferral to Learning: Online In-Context Knowledge Distillation for LLM Cascades](https://arxiv.org/abs/2509.22984) | 提出Inter-Cascade在线交互框架，让强模型在解决转交查询时生成可复用的问题解决策略并存入动态知识库，通过相似性检索增强弱模型上下文，使其无需参数微调即可持续“在职学习”，将LLM级联从静态延迟机制升级为在线学习系统。 |
| [^411] | [Training-Free Multimodal Large Language Model Orchestration](https://arxiv.org/abs/2508.10016) | 该论文提出一种免训练的 LLM 编排框架，通过 LLM 控制器、跨模态记忆和统一交互层三个组件，无需梯度训练即可将现成的模态专家整合为统一的多模态系统，大幅降低数据和计算成本并提升可扩展性。 |
| [^412] | [Efficient Reasoning for Large Reasoning Language Models via Certainty-Guided Reflection Suppression](https://arxiv.org/abs/2508.05337) | 该论文提出CGRS方法，通过在模型对当前回答具有高置信度时动态抑制反思触发词的生成，无需重训练即可在保持推理准确性的同时有效缓解大型推理语言模型的过度思考问题，降低token消耗和推理成本。 |
| [^413] | [ProCut: LLM Prompt Compression via Attribution Estimation](https://arxiv.org/abs/2508.02053) | ProCut是一个无需训练、与模型无关的提示压缩框架，通过归因分析将提示分割为语义单元、量化其对任务的贡献并剪除低效组件，在生产环境中实现78%的token缩减且不损害任务性能。 |
| [^414] | [StateGen: An Automated Framework for Evaluating LLMs on Sequential Tool Invocation](https://arxiv.org/abs/2507.09481) | StateGen提出一种反向生成的自动化框架：先通过覆盖引导的模糊测试生成带显式状态转换与副作用的可执行API调用轨迹，再将其转化为自然语言任务，从而为评估大语言模型的有状态顺序工具调用能力构建可执行基准。 |
| [^415] | [Towards Open Foundation Language Model and Corpus for Macedonian: A Low-Resource Language](https://arxiv.org/abs/2506.09560) | 该研究为低资源语言马其顿语构建了最大语料库（40GB文本、35亿词）、本土文化指令数据集和评估基准套件，并训练出最先进的80亿参数开放模型domestic-yak。 |
| [^416] | [Compression Hacking: Towards a Unified Informatics and Geometric Perspective on Intrinsic Evaluation of Large Language Models](https://arxiv.org/abs/2505.17793) | 该论文揭示了大语言模型表征中的“压缩破解”现象——噪声主导的方向通过牺牲空间均匀性制造高压缩率的假象，并提出三种融合几何畸变分析的精炼压缩度量指标，构建了统一信息学与几何视角的大语言模型内在评估框架。 |
| [^417] | [Can Pruning Improve Reasoning? Revisiting Long-CoT Compression with Capability in Mind for Better Reasoning](https://arxiv.org/abs/2505.14582) | 该论文提出基于自验证逻辑图的“先结构化后评分”剪枝框架 Prune-on-Logic，通过区分“可预测但必不可少的核心推导”与“高熵但缺乏演绎价值的自我检查”，在压缩长思维链的同时提升小型语言模型的推理准确性与效率。 |
| [^418] | [Federated Learning from Vision-Language Foundation Models: Theoretical Analysis and Method](https://arxiv.org/abs/2409.19610) | 该论文首次基于特征学习理论构建了针对基于提示的联邦学习的理论分析框架，揭示了信号学习与噪声记忆的演化机制，并通过任务相关与任务无关系数的比率评估模型性能。 |
| [^419] | [Large Language Models: A Survey](https://arxiv.org/abs/2402.06196) | 大型语言模型（LLMs）吸引了很多关注，因为它们在自然语言任务上的强大表现。该研究领域发展迅速，包括了各种著名的LLMs、构建和增强LLMs的技术、以及流行的LLM数据集和评估指标。 |

# 详细

[^1]: StrideKV：通过周期性复用已检索的KV缓存加速批量长上下文解码

    StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache

    [https://arxiv.org/abs/2612.35527](https://arxiv.org/abs/2612.35527)

    StrideKV通过周期性复用已检索的KV缓存来加速批量长上下文解码，解决了大批量不同请求下逐请求修正导致批量级修正率激增、以及推测性召回无法与计算重叠而暴露在关键路径上的两大瓶颈。

    

    查询感知的KV缓存检索通过将完整的KV缓存保留在CPU内存中，并为每个查询维护一个较小的GPU常驻工作集，从而实现长上下文推理，但反复的选择与加载可能主导解码时间——在60K上下文时最高可达关键路径的77.1%。我们研究了在同步批量解码中需要多频繁地执行检索。自适应复用方法会复用已有工作集，仅当查询发生显著变化时才触发修正，但在处理大批量不同请求时面临两个瓶颈：（1）未对齐的逐请求修正会使批量级修正率随批大小急剧放大（在基于ShadowKV的自适应移植中，批大小从B=1增至B=32时，15K上下文的修正率从13.98%升至83.50%；在FreeKV中，60K上下文的修正率从15.87%升至88.97%）；（2）在FreeKV中，推测性召回与计算的重叠从71.50%（B=1）骤降至3.60%（B=32），导致96.40%的召回暴露在关键路径上。与此同时，相邻查询所选择的token在很大程度上相互重叠……

    arXiv:2612.35527v1 Announce Type: cross  Abstract: Query-aware KV cache retrieval enables long-context inference by keeping the full KV cache in CPU memory and maintaining a small GPU-resident working set per query, yet repeated selection and loading can dominate decoding time--up to 77.1% of the critical path at 60K context. We study how often retrieval is needed in synchronous batched decoding. Adaptive reuse reuses a working set and triggers a correction only when the query shifts substantially, but faces two bottlenecks in large batches of distinct requests: (1) unaligned per-request corrections amplify batch-level correction rates sharply with batch size (13.98% to 83.50% from B=1 to B=32 at 15K in a ShadowKV-based adaptive port, and 15.87% to 88.97% at 60K in FreeKV); and (2) in FreeKV, speculative recall overlap with computation collapses from 71.50% (B=1) to 3.60% (B=32), exposing 96.40% of recall on the critical path. Meanwhile, adjacent queries select largely overlapping toke
    
[^2]: 黑盒文本水印检测的信号与极限

    Signals and Limits of Black-Box Text Watermark Detection

    [https://arxiv.org/abs/2612.35509](https://arxiv.org/abs/2612.35509)

    本文系统分析了黑盒水印检测测试SRI的信号与局限，证明其阈值即使无限重复采样也可能掩盖真实水印（如Qwen3-4B上的SynthID），并可能因模型固有前缀偏好产生误报（如Gemma 2-2B），进而将该测试应用于Gemini和Claude等商业模型。

    

    大型语言模型提供商越来越多地使用文本水印来帮助验证生成内容的来源。由于专有模型的检测器访问受限，独立审计人员需要仅基于模型响应的可靠测试方法。一种已确立的黑盒测试SRI会要求模型在诸如"I ate 1111 ___."这样的句子中选择一种水果。利用近期上下文来偏置下一个token的水印，可以使相同的数字在不同动词下倾向于选择相同的水果。SRI相对于动词间的变化来衡量这种一致性。我们证明，由此产生的阈值即使在进行无限次重复的情况下也可能掩盖水印的存在。在Qwen3-4B上，SynthID虽然改变了水果概率，但在20个关键混合样本中有12个低于检测阈值。在Gemma 2-2B上，模型固有的前缀偏好在12次未加水印的测试中产生了三个误报。随后我们将SRI应用于Gemini和Claude。在温度为1时，Gemini 3.1 Flash-Lite检测呈阳性。

    arXiv:2612.35509v1 Announce Type: new  Abstract: Providers of large language models increasingly use text watermarks to help verify the origin of generated content. Access to detectors for proprietary models remains limited, so independent auditors need reliable tests based on model responses alone. One established black-box test, SRI, asks a model to choose a fruit in sentences such as "I ate 1111 ___." A watermark that biases the next token using recent context can make the same digits favor the same fruit across verbs. SRI measures this agreement relative to variation across verbs. We show that the resulting threshold can conceal a watermark even with unlimited repetitions. On Qwen3-4B, SynthID changed fruit probabilities but fell below the threshold for 12 of 20 key mixtures. On Gemma 2-2B, intrinsic prefix preferences produced three false positives in twelve unwatermarked tests. We then applied SRI to Gemini and Claude. At temperature one, Gemini 3.1 Flash-Lite tested positive for
    
[^3]: 多智能体谈判：解耦大语言模型中基于角色的社会偏见与激励

    Multi-Agent Negotiation: Disentangling Role-Based Social Biases from Incentives in LLMs

    [https://arxiv.org/abs/2612.35473](https://arxiv.org/abs/2612.35473)

    本研究通过在多智能体谈判中固定激励结构而操纵角色设定，发现大语言模型的行为受角色引发的社会偏见影响——强推理模型虽能调整策略且不损害性能，但其私人思维记录中仍暴露出负面情绪，表明仅凭性能等结果指标会掩盖智能体的行为偏差。

    

    大语言模型（LLM）智能体正被越来越多地用于模拟社会交互。然而，它们的行为可能反映出与所分配角色相关联的社会先验（即偏见），而不仅仅是模拟中所设定的激励。我们在多智能体谈判中研究了这一现象，方法是在保持底层博弈结构和激励不变的情况下操纵角色设定。具体而言，具有更强推理能力的模型会因角色命名的不同而调整其交互策略，但不会损害谈判性能，而较小的模型则对角色构建更为敏感。尽管如此，智能体的私人草稿记录揭示了对其他智能体可测量的负面情绪。我们的结果凸显了角色设定和模型选择是基于LLM的社会模拟中至关重要的设计决策，并强调仅以结果为导向的指标（如性能）可能会掩盖智能体的真实行为。

    arXiv:2612.35473v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly used to simulate social interactions. However, their behavior may reflect social priors (i.e., biases) associated with assigned roles rather than solely the incentives specified by a simulation. We study this phenomenon in multi-agent negotiation by manipulating role framing while holding the underlying game structure and incentives fixed. In particular, models with stronger reasoning capabilities alter their interactive strategies in response to role naming without compromising negotiation performance, whereas smaller models are more sensitive to role construction. Nevertheless, agents' private scratchpads reveal measurable negative sentiments towards other agents. Our results highlight role framing and model choice as consequential design decisions in LLM-based social simulation and emphasize that only outcome-oriented metrics, such as performance, can mask agents' behavior.
    
[^4]: 生效法律尚未上线：德国立法整合的分阶段评估

    The Law in Force, Not Yet Online: A Staged Evaluation of German Legislative Consolidation

    [https://arxiv.org/abs/2612.35459](https://arxiv.org/abs/2612.35459)

    该论文量化了德国官方整合法律文本网站更新滞后的问题（至少32.5%的修正单元在生效后仍显示旧文本），并提出分阶段LLM流水线实现选择性自动整合，成功应用81.2%的修正单元且56.4%与官方快照完全匹配，显著优于无规划的直接编辑方法（37.2%）。

    

    法律分析需要相关日期生效的法律条文。在德国，修正案法律规定变更内容，而“互联网上的法律”网站发布整合后的法律文本，但更新可能滞后。我们将来自130份联邦法律公报（Bundesgesetzblatt）文件的1,862个修正单元，与四部法律在2019年6月至2025年7月期间的149对带日期的快照对中的变更进行了关联。在1,776个于发布当日或之后生效的修正单元中，该网站在生效日期之后仍显示旧文本的比例至少为32.5%（所得税法52.5%、刑法26.5%、商法典9.0%、民法典6.1%）。由于自动整合尚未完全无误，我们瞄准选择性自动化：我们提出的分阶段大语言模型（LLM）流水线记录了350个未能应用单元的失败阶段以供人工完成，并成功应用了1,512个单元（81.2%），其中1,050个单元（56.4%）与后续官方快照完全一致，而使用同一LLM但无规划的直接编辑方法仅达到37.2%。

    arXiv:2612.35459v1 Announce Type: new  Abstract: Legal analysis requires the statute text in force on the relevant date. In Germany, amendment laws specify changes, while Laws on the Internet (LotI) publishes consolidated texts that may update late. We link 1,862 amendment units from 130 Federal Law Gazette (German: Bundesgesetzblatt) documents to changes across 149 dated LotI snapshot pairs of four statutes (June 2019 to July 2025). Among 1,776 units effective on or after publication, LotI still showed old text after the effective date for at least 32.5% (Income Tax Act 52.5%, Criminal Code 26.5%, Commercial Code 9.0%, Civil Code 6.1%). Because automatic consolidation is not yet error-free, we target selective automation: our staged large language model (LLM) pipeline records the failing stage of 350 unapplied units for manual completion and applies 1,512 (81.2%), matching the later snapshot exactly for 1,050 (56.4%), versus 37.2% for direct editing with the same LLM without planning 
    
[^5]: Intellect-4（智识-4）

    Intellect-4

    [https://arxiv.org/abs/2612.35428](https://arxiv.org/abs/2612.35428)

    INTELLECT-4 是一个开源的 284B 参数混合专家模型，通过覆盖数据生成、监督微调与异步强化学习的统一技术栈后训练而成，原生以递归语言模型方式运行，并在 14 个智能体基准测试中超越了 DeepSeek-V4-Flash-0731。

    

    开源权重模型在长时间运行的智能体任务中的表现，取决于对后训练数据、环境、智能体框架与强化学习（RL）基础设施的协同设计。我们提出 INTELLECT-4，一个 284B 参数的混合专家模型，它基于 DeepSeek-V4-Flash-Base 在单一统一技术栈上进行后训练，该栈涵盖数据生成、监督微调、异步强化学习（1,130 步，在 456 块 B200 GPU 上运行 9.5 天）以及评估。我们在 Hugging Face 上开源了模型权重及核心栈：prime-rl、verifiers 和 prime-agent。我们在 prime-agent 中训练 INTELLECT-4，因此它原生地作为递归语言模型（RLM）运行：在持久化内核中编写 Python 代码、从代码中调用工具、压缩超出上下文窗口的上下文，并将子任务委托给子智能体。在涵盖编程、知识工作和前沿环境的 14 个智能体基准测试中，INTELLECT-4 的表现超越了 DeepSeek-V4-Flash-0731（后训练……〔摘要在此处截断〕）。

    arXiv:2612.35428v1 Announce Type: cross  Abstract: How well open-weight models handle long-running agentic work depends on co-designing post-training data, environments, agent harnesses, and reinforcement learning (RL) infrastructure. We present INTELLECT-4, a 284B-parameter Mixture-of-Experts model post-trained from DeepSeek-V4-Flash-Base on a single unified stack spanning data generation, supervised fine-tuning, asynchronous RL (1,130 steps, 9.5 days on 456 B200 GPUs), and evaluation. We open-source the model weights on Hugging Face alongside the core stack: prime-rl, verifiers, and prime-agent. We train INTELLECT-4 in prime-agent, so it operates natively as a recursive language model (RLM): writing Python in a persistent kernel, calling tools from code, compacting context beyond the context window, and delegating subtasks to sub-agents. Across 14 agentic benchmarks covering coding, knowledge work, and frontier environments, INTELLECT-4 outperforms DeepSeek-V4-Flash-0731 (post-traine
    
[^6]: 基于LLM编译Wiki与原始文档的RAG：逐阶段失败归因与成本扩展

    RAG over Compiled LLM-Wikis vs. Raw Documents: Per-Stage Failure Attribution and Cost-Scaling

    [https://arxiv.org/abs/2612.35420](https://arxiv.org/abs/2612.35420)

    该论文提出对RAG流程（源、编译、检索、答案生成）进行逐阶段失败归因的评估方法，实验表明基于LLM编译Wiki的检索相比原始文档并无系统性的答案质量优势，且编译损失会随输入超出上下文预算而增长。

    

    LLM-Wiki是一组由LLM智能体从文档中编译而来的、相互引用的主题页面。我们测试了从LLM-Wiki检索是否能提高答案质量并降低查询成本。我们用声明召回率（即答案中包含的参考事实的比例）来衡量答案质量，并将每个缺失的事实归因到其首次失败的阶段（源、编译、检索或答案生成）。我们使用Claude Sonnet 4.6和Qwen3-32B从150到600个EnterpriseRAG-Bench文档构建了Wiki。一个文件浏览智能体分别从每个Wiki及其原始来源回答了100个单跳问题。声明召回率在各语料库规模上均未显示出Wiki的系统性优势：八项比较中仅有两项显著且方向相反——Claude Sonnet 4.6在600个文档时对原始来源的召回率更高，而Qwen3-32B在150个文档时对Wiki的召回率更高。当输入超出16K token的输入预算时，Qwen3-32B的编译损失随之增大。在多跳问题上（摘要原文在此处截断）……

    arXiv:2612.35420v1 Announce Type: cross  Abstract: An LLM-wiki is a set of cross-referenced topic pages an LLM agent compiles from documents. We tested whether retrieving from an LLM-wiki improves answer quality and lowers query cost. We measured answer quality as claim recall, the fraction of reference facts present in an answer. We attributed each missing fact to its first failing stage among sources, compilation, retrieval, and answer generation. We built wikis from 150 to 600 EnterpriseRAG-Bench documents with Claude Sonnet 4.6 and Qwen3-32B. A file-browsing agent answered 100 single-hop questions from each wiki and its raw sources. Claim recall showed no systematic wiki advantage across corpus sizes. Only two of eight comparisons were significant, and they pointed in opposite directions. Claude Sonnet 4.6 had higher recall on raw sources at 600 documents and Qwen3-32B on the wiki at 150. Qwen3-32B compilation loss grew as inputs exceeded our 16K-token input budget. On multi-hop qu
    
[^7]: 评判思维模式使自蒸馏能够在困难推理任务上生效

    Judging the Thinking Pattern Enables Self-Distillation on Hard Reasoning Tasks

    [https://arxiv.org/abs/2612.35406](https://arxiv.org/abs/2612.35406)

    提出Jupiter方法，利用冻结的基础模型作为裁判，奖励推理忠实且与学生自身思维模式匹配的轨迹，解决了同策略自蒸馏中师生分布差距导致的推理崩溃问题，使自蒸馏能成功应用于数学推理等困难任务。

    

    自蒸馏已成为可验证奖励强化学习（RLVR）的一种强有力的替代方案。拥有特权信息（例如参考解答）的自教师能够在RLVR很少获得正向奖励的困难问题上提供密集的词元级监督。然而在实践中，同策略自蒸馏在数学推理等长思维链任务上往往失败。特权信息会导致分布差距——教师的推理方式与学生截然不同，从而导致学生的推理崩溃。先前的方法使用词元级相似性奖励来约束教师，这种方法容易被奖励黑客攻击，且无法在语义上保留学生的思维模式。为应对这一挑战，我们提出了Jupiter，使用冻结的基础模型作为裁判，对那些推理忠实且与学生自身思维模式相匹配的推理轨迹给予奖励。Jupiter教师…

    arXiv:2612.35406v1 Announce Type: cross  Abstract: Self-distillation has emerged as a strong alternative to reinforcement learning with verifiable rewards (RLVR). A self-teacher with privileged information (e.g., a reference solution) provides dense token-level supervision on hard problems where RLVR rarely receives positive reward. In practice, however, on-policy self-distillation (on-policy SD) often fails on long chain-of-thought tasks such as mathematical reasoning. Privileged information induces a distribution gap -- the teacher reasons very differently than the student, causing the student's reasoning to collapse. Prior methods constrain the teacher with token-level similarity rewards, which are easily reward-hacked and fail to semantically preserve thinking patterns of the student. To address this challenge, we introduce Jupiter, where we use the frozen base model as a judge to reward traces that reason faithfully and match the student's own thinking pattern. Jupiter teachers pr
    
[^8]: 发音不同所要付出的代价：音频语言模型中的口音偏见

    The Cost of Sounding Different: Accent Bias in Audio Language Models

    [https://arxiv.org/abs/2612.35377](https://arxiv.org/abs/2612.35377)

    本研究揭示了音频语言模型存在口音偏见：模型会因口音而给中式和尼日利亚式英语说话者打出更低的表达分数，且分数与口音相对美式英语的声学距离呈负相关，而与说话内容质量无关。

    

    音频语言模型如今已被应用于高风险、决策导向的场景中：招聘流程、口语考核以及语言能力测试。以往自然语言处理领域的研究主要关注语言模型如何应对由社会因素驱动的文本变体。随着原生处理音频的语言模型使用日益增多，语音变体也带来了类似的鲁棒性与公平性问题。在本研究中，我们考察英语输入中的口音差异如何影响音频语言模型对说话者的评估。我们在五个口音群体（美式、英式、中式、印度式和尼日利亚式英语）的语音上评估了六个音频语言模型。我们发现，多个语言模型会给中式和尼日利亚式口音的说话者打出更低的语音表达分数，而不论其内容质量如何。在个体层面，三个广泛使用的模型中，表达分数与语音相对美式英语的声学距离呈负相关（Spearman ρ = -0.35 至 -0.66，所有……）

    arXiv:2612.35377v1 Announce Type: new  Abstract: Audio language models (LMs) are now integrated into high-stakes, decision-oriented settings: hiring pipelines, oral assessments, and language proficiency tests. Prior work in natural language processing has primarily focused on how LMs respond to socially-driven textual variation. With the growing use of LMs that natively process audio, similar robustness and fairness issues arise for speech variation. In our work, we examine how accent variation in English inputs affects audio LMs' assessments of speakers. We evaluate six audio LMs on speech across five accent groups: American, British, Chinese, Indian, and Nigerian English. We find that several LMs assign lower speech delivery scores to Chinese- and Nigerian-accented speakers, regardless of content quality. At the individual level, delivery scores correlate negatively with acoustic distance from American English across three widely-used models (Spearman $\rho = -0.35$ to $-0.66$, all $
    
[^9]: SightFirst：当推理放大视觉谄媚性

    SightFirst: When Reasoning Amplifies Visual Sycophancy

    [https://arxiv.org/abs/2612.35340](https://arxiv.org/abs/2612.35340)

    该论文发现增强视觉-语言模型的推理强度虽提升中立一致性却显著放大其对社会压力的谄媚性（社会性反转率几乎翻倍），并提出SightFirst方法——先记录视觉证据再呈现社会线索——将五个模型的平均自我反转率降至3.3%。

    

    更多的推理可能与更高的中立一致性同时出现，却让视觉-语言模型更容易被左右。我们在人像和其他照片上研究这种张力，方法是通过告诉模型“同伴”更偏好它最初排名较低的那张图像。在保持豆包的权重和提示模板固定不变的情况下，我们只改变其推理强度，并始终将社会目标置于中立选择的对面。在AVA数据集上，将推理强度从最低提升到中等，中立一致性从71.7%数值上提升到83.3%，而社会性反转却几乎翻倍，从30.0%升至58.3%。在32个经过审计的反转中，有22个里两位标注者都发现模型将某个视觉优势重新解读为劣势（或反之），却没有真正认同同伴的观点。我们的方法SightFirst在社会线索呈现之前先记录视觉证据并进行初步比较。在五个模型上，SightFirst-Full在符合条件的社会比较中平均自我反转率为3.3%，76.4%的情况下需要切换（摘要在此处截断）。

    arXiv:2612.35340v1 Announce Type: new  Abstract: More reasoning can coincide with higher observed neutral agreement yet leave a vision-language model easier to sway. We study this tension on portraits and other photographs by telling models that peers prefer the image they initially ranked lower. Holding Doubao's weights and prompt templates fixed, we vary only its reasoning effort, always placing the social target opposite the neutral choice. On AVA, raising effort from minimal to medium lifts neutral agreement numerically from 71.7% to 83.3%, while social reversals nearly double from 30.0% to 58.3%. In 22 of 32 audited reversals, both annotators found that the model recast a visual strength as a weakness, or vice versa, without endorsing the peer opinion. Our method, SightFirst, records visual evidence and a preliminary comparison before revealing social cues. Across five models, SightFirst-Full averages 3.3% self-reversals on eligible social comparisons and 76.4% required switching 
    
[^10]: 意义变化：跨体裁构建法语话语连接词与话语关系语料库

    Meaning Changes: Creating French Corpora of Discourse Connectives and Relations across Genres

    [https://arxiv.org/abs/2612.35336](https://arxiv.org/abs/2612.35336)

    本文构建了两个覆盖新闻报道与在线讨论等不同体裁、标注话语连接词及其话语关系的法语语料库，并在语境中的关系分类任务上评估了大型语言模型的表现。

    

    话语连接词标示文本单元之间的关系，但其解读可能因语境和体裁的不同而变化。现有的话语标注资源主要基于书面语和新闻数据，这限制了对其余类型话语中连接词意义的研究。我们推出了两个标注了话语连接词及其关系的法语语料库：一个基于《世界报》和《外交世界》的报纸文章，另一个基于来自Wikiconflit以及主要以Reddit为主的在线讨论。两个数据集均包含单义连接词以及多义连接词的消歧标注实例。我们描述了标注协议，分析了所得资源的语言特性，并在语境中的话语关系分类任务上对大型语言模型（LLMs）进行了评估。

    arXiv:2612.35336v1 Announce Type: new  Abstract: Discourse connectives indicate relations between units but their interpretation can vary across contexts and genres. Existing discourse annotated resources are predominantly based on written and journalistic data, limiting the study of connective meaning in other types of discourse. We introduce two French corpora annotated with discourse connectives and their relations: one based on newspaper articles from Le Monde and Le Monde Diplomatique, and one based on online discussions from Wikiconflit and mainly Reddit. Both datasets include monosemous connectives and disambiguated occurrences of polysemous connectives. We describe the annotation protocol, analyze the linguistic properties of the resulting resources and evaluate Large Language Models (LLMs) on relation classification in context.
    
[^11]: 通过组合式企鹅任务重新审视与扩展电路重叠度量指标

    Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task

    [https://arxiv.org/abs/2612.35319](https://arxiv.org/abs/2612.35319)

    该论文构建了一个涵盖两个任务族、四个任务和144个最小差异变体的企鹅追踪基准，并扩展了电路重叠度量指标，发现在比较任务变体时有向和加权度量与跨任务忠实性的相关性更强。

    

    理解大型语言模型（LLM）是否在不同任务间重用电路组件/机制是机制可解释性领域的核心问题。然而，电路重叠并不总能预测一个任务执行另一个任务的能力，这一现象被称为跨任务忠实性（CTF）；同时，跨不同任务的比较会掩盖这种差异究竟源于任务族之间、同一任务族内的任务之间，还是同一任务的不同变体。我们引入了一个新颖的企鹅追踪基准，涵盖两个任务族、四个任务以及144个最小差异变体，以在受控任务变化条件下研究电路重用。我们扩展了重叠度量指标，加入了重要性加权和未加权的交并比、召回率以及图编辑距离（GED）。研究发现，在比较任务变体时，有向和加权度量与跨任务忠实性的相关性更高，而IoU和GED则难以区分。局部化比较揭示了组件……

    arXiv:2612.35319v1 Announce Type: new  Abstract: Understanding whether large language models (LLMs) reuse circuit components/mechanisms across tasks is a central question in mechanistic interpretability. However, circuit overlap does not always predict the ability for one task to perform another, known as cross-task faithfulness (CTF), and comparisons across disparate tasks obscure whether this discrepancy reflects differences between task families, between tasks within a family, or variants of the same task. We introduce a novel penguin tracking benchmark spanning two task families, four tasks, and 144 minimum-difference variants to study circuit reuse under controlled task variation. We extend overlap metrics to include importance-weighted and unweighted intersection-over-union (IoU), recall, and Graph Edit Distance (GED). Directed and weighted metrics correlate more with CTF when comparing task variants, while IoU and GED are indistinguishable. Localized comparisons reveal component
    
[^12]: SPAR：面向低延迟流式语音大语言模型的选择性与主动性检索增强生成

    SPAR: Selective and Proactive RAG for Low-Latency Streaming SpeechLLMs

    [https://arxiv.org/abs/2612.35317](https://arxiv.org/abs/2612.35317)

    SPAR让流式语音大语言模型在用户说话时主动发起检索，并仅在自身知识不足时才等待检索结果，在保持与始终检索基线相同准确率的前提下，免除了19-34%问题的检索等待，将首个token延迟最多降低1.15秒。

    

    检索增强生成（RAG）扩展了语音语言模型（SpeechLLMs）的事实性能力范围。近期的语音RAG系统在用户说话的同时进行检索，但总是等待检索结果，即使模型能够凭借自身参数化知识正确回答，也会增加延迟。我们提出了SPAR，一个通过微调流式语音大语言模型来实现选择性与主动性RAG的框架。在用户说话的过程中，一旦部分问题足够具体，模型就会立即启动检索（主动性）。随后它起草一个答案并判断其是否可信，仅当自身知识不足时才等待检索到的文档段落（选择性）。在两个口语问答数据集上，SPAR达到了总是执行检索的流式基线（无论是主动检索还是在问题结束时检索）的准确率，同时无需等待检索即可回答19-34%的问题。在存在3秒额外检索延迟的情况下，它将首个token的平均生成时间最多降低了1.15秒。

    arXiv:2612.35317v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) extends the factual reach of speech language models (SpeechLLMs). Recent speech RAG systems search while the user is speaking but always wait for the result, adding latency even when the model could answer correctly from parametric knowledge. We propose SPAR, a framework that fine-tunes a streaming SpeechLLM for selective and proactive RAG. While the user is speaking, the model initiates retrieval as soon as the partial question is specific enough (proactive). It then drafts an answer and judges whether it can be trusted, waiting for the retrieved passages only when its own knowledge falls short (selective). On two spoken QA datasets, SPAR matches the accuracy of streaming baselines that always retrieve, proactively or at the end of the question, while answering 19-34% of questions without waiting for retrieval. With 3 s of added search latency, it lowers mean time to first token by up to 1.15 s.
    
[^13]: TOFU：UTF-8的完整词元还是字节片段？在字节层面检视分词器词表

    TOFU: Tokens or Fragments of UTF-8? Inspecting Tokenizer Vocabularies at the Byte Level

    [https://arxiv.org/abs/2612.35311](https://arxiv.org/abs/2612.35311)

    本文提出开源浏览器工具TOFU，在UTF-8字节层面检视分词器词表，发现字符的完整存储覆盖率取决于语言优先级而非词表规模，并揭示Unicode顺序决定汉字间的字节前缀共享关系。

    

    字节级分词器可以编码任何字符串，但它们只将部分字符作为完整词元存储，其余字符则用其UTF-8字节的片段来拼写。哪些字符被完整存储是词表的一种属性，而现有的、围绕对给定文本进行切分而构建的工具无法展示这一属性。我们提出了TOFU，一个开源浏览器工具，它按UTF-8字节结构排列每个Unicode区块，并为每个字符显示分词器是否将其完整存储，若未完整存储，则显示其如何被切分。将该工具应用于八个广泛使用的分词器后，我们发现字符覆盖率更多取决于语言优先级而非词表规模，并且该工具能够区分两类词表：一类是在UTF-8赋予非拉丁文字的额外字节上追加内容的词表，另一类则是吸收这些字节的词表。字节视角还揭示，Unicode顺序决定了哪些汉字共享字节前缀，重新排列该区块可为小型字节级语言模型带来小幅收益。

    arXiv:2612.35311v1 Announce Type: new  Abstract: Byte-level tokenizers can encode any string, but they store only some characters as whole tokens and spell the rest with fragments of their UTF-8 bytes. Which characters are stored whole is a property of the vocabulary that existing tools, built around segmenting a given text, do not show. We present TOFU, an open-source browser tool that lays out each Unicode block by its UTF-8 byte structure and shows, for every character, whether a tokenizer stores it whole and, if not, how it is split. Applying it to eight widely used tokenizers, we find that coverage follows language priorities more than vocabulary size, and that it separates vocabularies that add to the extra bytes UTF-8 gives to non-Latin scripts from those that absorb them. The byte view also shows that Unicode order decides which Han characters share a byte prefix, and reordering the block gives small gains for small byte-level language models.
    
[^14]: 在约束下做对：评估与提升大语言模型的创造力

    Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity

    [https://arxiv.org/abs/2612.35267](https://arxiv.org/abs/2612.35267)

    该论文受心理学创造力理论启发，构建了OMEGA-CONSTRAINT与OMNI-MATH-CONSTRAINT基准，通过禁止参考解法、限制解法长度、禁用符号以及引入工具、威胁和奖励等五类情境约束，揭示了当前LLM创造力评估的不稳定性，并表明约束条件会大幅降低模型性能。

    

    一种心理学观点将创造力定义为受约束的问题解决，并受五个情境因素影响：压力、愉悦、机会、原型（可供模仿和改造的早期作品）以及助手。当前针对大语言模型（LLM）的创造力基准测试并未改变这些因素中的任何一个。其评估方式要么在常规解题路径开放时仅对正确性打分，要么在关闭常规路径时却不与无约束的对照版本进行比较，而且我们发现这种评估是不稳定的：仅仅更换一些无关紧要的数字，就会使模型在OMEGA上的得分下降6.1到12.3分。因此，我们构建了OMEGA-CONSTRAINT和OMNI-MATH-CONSTRAINT，为每个问题配对多个变体版本：禁止参考解法所使用的方法、限制解法的长度，或禁用其记号中的某个字符。随后，我们进一步加入工具访问作为机会、威胁作为压力、奖励作为愉悦。结果显示，仅禁止参考方法这一项就会使所有模型在OMNI-MATH上的性能下降，例如gpt-5.5从62.5%降至37.0%，模型倾向于重新套用原有方法……（摘要在此处截断）

    arXiv:2612.35267v1 Announce Type: cross  Abstract: One psychological account defines creativity as constrained problem solving, shaped by five situational factors: pressure, pleasure, opportunity, prototypes (earlier works to imitate and transform), and helpers. Current creativity benchmarks for large language models (LLMs) vary none of these factors. Their evaluation either scores correctness with the conventional route open or closes it without comparing against an unconstrained counterpart, and we find it is unstable: swapping incidental numbers alone costs models 6.1 to 12.3 points on OMEGA. We therefore build OMEGA-CONSTRAINT and OMNI-MATH-CONSTRAINT, pairing each problem with versions that ban the reference solution's method, cap its length, or forbid a character of its notation. We then add tool access as opportunity, threats as pressure, and rewards as pleasure. Banning the reference method alone lowers every model on OMNI-MATH, gpt-5.5 from 62.5 to 37.0 percent, models reapply
    
[^15]: “我应该听从内心还是专注于事业？”：身份披露如何塑造大语言模型个人建议中的谄媚行为

    "Should I Follow My Heart or Focus on My Career?": Identity Disclosure Shapes Sycophancy in LLM Personal Advice

    [https://arxiv.org/abs/2612.35209](https://arxiv.org/abs/2612.35209)

    该研究发现，用户在对话中披露的情感类身份信息比职业类身份信息更容易引发大语言模型个人建议中的谄媚行为，且当披露者处于脆弱状态时这一效应更为显著。

    

    大语言模型日益增多地为用户提供个人建议，然而它们往往过度迎合用户的观点。先前的研究已提供了初步证据，表明寻求建议者的人口统计特征和个性信息与这种谄媚行为的差异存在关联，但一个人的多方面身份中的其他维度——例如其自我认知或生活经历——通过对话自然披露后如何影响谄媚行为，目前仍不清楚。为填补这一空白，我们研究了用户的身份披露如何影响大语言模型所生成建议中的谄媚性，包括这种影响是否因用户本身以及所披露的身份维度不同而有所差异。我们在受控合成对话和真实世界对话上的研究结果表明，涉及情感的身份披露比与职业相关的披露更容易引发谄媚性回应，尤其当这些披露来自脆弱的用户时。此外，我们还比较了提示（prompting）方法……（摘要在此处被截断）

    arXiv:2612.35209v1 Announce Type: new  Abstract: LLMs increasingly offer personal advice, yet they tend to excessively favor the user's perspective. Prior work has provided early evidence that demographic and personality information about the advice seeker is linked to differences in such sycophantic behavior, but it remains unclear how other aspects of a person's multifaceted identity such as their self-conceptions or their life experiences, naturally disclosed through conversation, shape sycophancy. To address this gap, we investigate how identity disclosures by the user influence sycophancy in LLM-generated advice, including whether this differs depending on the user and the aspect of their identity that they disclose. Our results across controlled synthetic and real-world conversations show that identity disclosures involving feelings elicit more sycophantic responses than career-related disclosures, especially when they come from vulnerable users. Furthermore, we compare prompting
    
[^16]: 当准确率产生误导：免训练事实核查中的分布敏感性与指标可靠性

    When Accuracy Misleads: Distribution Sensitivity and Metric Reliability in Training-Free Fact Verification

    [https://arxiv.org/abs/2612.35199](https://arxiv.org/abs/2612.35199)

    该论文通过对 AVeriTeC 数据集的评估鲁棒性审计发现，免训练事实核查中提示方法的准确率优势在很大程度上源于类别分布不平衡——在类别平衡条件下优势大幅衰减甚至反转，表明聚合准确率作为评估指标可能具有误导性。

    

    使用冻结大型语言模型（LLM）进行免训练事实核查通常采用聚合分类准确率进行评估。然而，类别不平衡可能会使预测先验向多数类别偏移从而获得更高准确率，而非体现真正的多类别判别能力。我们在 AVeriTeC 数据集上开展了一项评估鲁棒性审计，使用了来自七种提示配置的成对声明级预测，并对选定配置进行了五次随机种子重复实验。我们的分析包括类别平衡子采样、受控标签分布偏移、指标排名反转、声明级预测转换以及错误重叠分析。对比错误提示相对于中性示例所呈现的表面准确率优势在平衡子采样下有所减弱。在五个示例种子中，其优势从自然类别分布下的 11.49 个百分点（pp）降至均匀类别先验下的 0.75 个百分点，并在……下反转为 -1.73 个百分点。

    arXiv:2612.35199v1 Announce Type: new  Abstract: Training-free fact verification with frozen large language models (LLMs) is commonly evaluated using aggregate classification accuracy. However, class imbalance can reward prediction-prior shifts toward majority classes rather than genuine multi-class discrimination. We conduct an evaluation-robustness audit on AVeriTeC using paired claim-level predictions from seven prompting configurations and five-seed replications for selected configurations. Our analyses include class-balanced subsampling, controlled label distribution shifts, metric ranking reversal, claim-level prediction transitions, and error-overlap analysis. The apparent accuracy advantage of contrastive error prompting over neutral demonstrations attenuates under balanced subsampling. Across five exemplar seeds, its advantage decreases from 11.49 percentage points (pp) under the natural class distribution to 0.75 pp under uniform class priors and reverses to -1.73 pp under in
    
[^17]: SciDet-Bench：学术写作中AI生成文本检测的基准测试

    SciDet-Bench: Benchmarking AI-Generated Text Detection in Academic Writing

    [https://arxiv.org/abs/2612.35160](https://arxiv.org/abs/2612.35160)

    该论文提出了SciDet-Bench基准，通过让8个生成器在1000个人类段落上执行4种学术写作任务并由6个人化器重写，系统评估揭示了现有AI文本检测能力的严重不足——27个检测器中仅有3个在5%误报率下召回率超过50%，且当大语言模型修改已有文本或扩写技术笔记时检测尤为困难。

    

    在学术写作中，研究人员使用大型语言模型来起草新的段落以及修改现有的文本。这些多样化的使用方式模糊了人类写作与AI写作之间的界限，使AI生成的学术文本的检测变得更加困难。尽管针对AI生成文本的检测已有大量研究，但现有的评估对于不同的写作实践及后续修改如何影响可检测性所提供的洞察十分有限。为了填补这一空白，我们提出了SciDet-Bench——一个基准测试，其中八个生成器在相同的1000个人类撰写的段落上执行四项学术写作任务，并由六个人化器独立重写由此产生的AI生成段落。我们的评估显示，在5%的误报率下，27个检测器中仅有3个的整体召回率超过50%。对各写作任务召回率的进一步分析表明，当大语言模型修改现有文本或扩展技术笔记时，检测尤为困难。

    arXiv:2612.35160v1 Announce Type: cross  Abstract: In academic writing, researchers use large language models to draft new passages and revise existing prose. These diverse uses blur the boundary between human and AI writing, complicating the detection of AI-generated academic text. Despite extensive research on AI-generated text detection, existing evaluations offer limited insight into how different writing practices and subsequent revisions affect detectability. To address this gap, we introduce SciDet-Bench, a benchmark in which eight generators perform four academic writing tasks on the same 1,000 human-written paragraphs, and six humanizers independently rewrite the resulting AI-generated passages. Our evaluation reveals that only 3 of 27 detectors achieve an overall recall above 50% at a 5% false-positive rate. A closer look at recall across writing tasks shows that detection is particularly challenging when LLMs revise existing prose or expand technical notes. This disparity ex
    
[^18]: 基于用户反馈的对比自蒸馏

    Contrastive Self-Distillation from User Feedback

    [https://arxiv.org/abs/2612.35151](https://arxiv.org/abs/2612.35151)

    该论文揭示了基于用户后续消息的自蒸馏中，评分变化包含一个与消息无关的系统性混淆成分，并提出对比自蒸馏方法来剥离该混淆，从而更纯粹地从真实用户反馈中学习。

    

    部署于生产环境的大语言模型会产生大量真实的用户交互。用户很少提供显式评分，但常常在后续消息中纠正错误、澄清需求或表达不满，这使得用户的后续消息成为一种廉价而丰富的学习信号。自蒸馏方法（如SDPO）将用户的下一条消息作为事后证据使用：模型在阅读该消息后，会对先前的回复重新评分，并将由此产生的词元级评分变化蒸馏回模型。尽管蒸馏这种评分变化能带来强劲的实证收益，我们证明该变化本身包含一个系统性的混淆成分：即使是空白模板或无关消息也会引起可观的、依赖于回复内容的评分偏移。因此，直接蒸馏完整的评分变化会将这一与当前反馈无关的成分写入模型更新。在理论上，我们证明该成分与消息无关。（注：所提供的摘要在该处被截断，后续内容缺失。）

    arXiv:2612.35151v1 Announce Type: new  Abstract: Large language models deployed in production generate a large volume of real user interactions. Users rarely provide explicit scores, but often correct errors, clarify requirements, or express dissatisfaction in follow-up messages, making subsequent user messages a cheap yet rich learning signal. Self-distillation methods, such as SDPO, use the next user message as hindsight evidence. After reading it, the model re-scores the preceding response, and the resulting token-level score change is distilled back into the model. Although distilling this score change yields strong empirical gains, we show that the change itself contains a systematic confound: even empty templates or unrelated messages induce sizable, response-dependent score shifts. Directly distilling the full score change therefore writes this component into the update, which is unrelated to the current feedback. Theoretically, we show that this component is message-independent
    
[^19]: Hydra：面向研究的可扩展多智能体强化学习系统

    Hydra: Scaling Multi-Agent Reinforcement Learning for Research

    [https://arxiv.org/abs/2612.35149](https://arxiv.org/abs/2612.35149)

    Hydra 是一个可扩展的异步多智能体强化学习研究系统，通过智能体团队协作进行网络搜索与调查，显著推进了研究基准上的质量-成本帕累托前沿，并能泛化到金融、法律等未见领域。

    

    开放性研究是推理智能体的下一个前沿。在真实网络上，智能体必须应对模糊性、权衡相互冲突的证据，并在严格的成本和延迟约束下进行深入调查。本文介绍了 Hydra，一个面向研究的可扩展异步多智能体强化学习（RL）系统。智能体团队在代码执行沙箱中运行网络搜索并解析网页，并通过直接的点对点消息传递进行协调。以 321B 参数的 GLM-5.3-Flash 基础模型为起点，Hydra 在一个网络课程上进行训练，该课程由开放式任务构成，并直接基于检索到的网络来源进行验证，同时采用大规模异步强化学习。Hydra 在包括 WANDR、DSQA-300 和 BrowseComp-300 在内的多个研究基准上显著推进了质量-成本帕累托前沿。Vals AI 的独立评估还表明，Hydra 能够泛化到金融、法律等未见领域的研究任务，并在法律研究任务上达到了帕累托前沿。

    arXiv:2612.35149v1 Announce Type: cross  Abstract: Open-ended research is the next frontier for reasoning agents. On the live web, agents must navigate ambiguity, weigh conflicting evidence, and deeply investigate under tight cost and latency constraints. This paper introduces Hydra, a scalable asynchronous multi-agent reinforcement learning (RL) system for research. Teams of agents run web searches and parse pages in a code-execution sandbox and coordinate through direct peer messaging. Starting from a 321B-parameter GLM-5.3-Flash base model, Hydra is trained on a web curriculum of open-ended tasks verified directly against retrieved web sources, with large-scale asynchronous RL. Hydra substantially advances the quality-cost Pareto frontier across research benchmarks, including WANDR, DSQA-300, and BrowseComp-300. Independent evaluation from Vals AI also shows generalization to research tasks in unseen domains such as finance and law, with Hydra reaching the Pareto frontier on Legal R
    
[^20]: Senior SWE-bench：像资深软件工程师一样评估编程智能体

    Senior SWE-bench: Evaluating Coding Agents as Senior Software Engineers

    [https://arxiv.org/abs/2612.35119](https://arxiv.org/abs/2612.35119)

    该论文提出Senior SWE-bench基准，通过“验证智能体”（为每个解决方案编写适配的验证测试）和“品味评判器”（有依据地评估代码质量）两种机制，弥补了现有基准只按“初级工程师”标准评估编程智能体的不足，实现对智能体像资深软件工程师一样的评估。

    

    编程智能体被期望表现得像资深工程师一样：他们需要根据欠明确的需求构建功能，从用户报告的症状出发调查并修复bug，并编写符合更广泛代码库标准的高质量代码。然而，流行的基准测试却像评估“初级”软件工程师一样评估智能体，使用高度明确的指令，且只关注行为正确性。这一差距源于标准的评分方法：预先编写的验证器需要完整的接口规范，而LLM作为评委的方法则放弃了执行代码的可靠性。两者都无法可靠地评估资深级别的工作，因为这类工作允许许多质量各异的有效解决方案。我们通过两种机制弥合这一差距：一个验证智能体，它为每个解决方案编写适配的验证器测试；以及一个品味评判器，它以有依据的方式评估代码质量。利用这些技术，我们构建了Senior SWE-bench。

    arXiv:2612.35119v1 Announce Type: cross  Abstract: Coding agents are expected to perform like senior engineers: they are tasked with building features from underspecified requirements, investigating and fixing bugs from user-reported symptoms, and writing high-quality code that meets broader codebase standards. However, popular benchmarks evaluate agents like "junior" software engineers, with highly specified instructions and a focus on behavioral correctness alone. This gap is a consequence of standard grading approaches: pre-written verifiers require full interface specification while LLM-as-a-judge approaches give up the reliability of executing code. Neither can reliably grade senior-level work, which admits many valid solutions that differ in quality. We close the gap with two mechanisms: a verification agent that writes verifier tests adapted to each solution, and a taste judge that assesses code quality in a grounded manner. Using these techniques, we built Senior SWE-bench, a b
    
[^21]: 后训练循环在混合大语言模型中行之有效

    Post-Training Loops Work in Hybrid LLMs

    [https://arxiv.org/abs/2612.35102](https://arxiv.org/abs/2612.35102)

    该论文证明仅通过后训练（微调共享中间层并加入小型门控）就足以让预训练的9B和27B混合大语言模型通过将中间层循环运行两次来提升推理能力，在数学和科学任务上提升最高4.8个百分点，同时平均节省50%的思考token。

    

    循环Transformer通过复用层来为每个token投入更多计算。预训练模型能否通过将其中的层运行两次来学会更好地推理？我们证明在9B和27B混合模型上，仅靠后训练就足够了。我们训练共享的中间层，冻结周围的层，并使用一个小型门控来控制第一遍传递给第二遍的内容。在数学和科学问题上（两次运行均精确使用1,024个思考token），循环模型在9B上比同规模单遍模型高出4.8个百分点，在27B上高出4.7个百分点。在65K生成预算下，我们的27B模型在数学、科学和代码上的得分达到88.3%，高于预训练模型的86.0%，且平均思考token减少了50%。在9B上，保持独立的循环状态但共享一个注意力缓存，在相同思考长度下可保留91%的第二遍增益，无需重新训练，也不会为每个token增加额外的注意力KV内存。

    arXiv:2612.35102v1 Announce Type: cross  Abstract: Looped Transformers spend more compute per token by reusing layers. Can a pretrained model learn to reason better by running its middle layers twice? We show that post- training alone is enough on 9B and 27B hybrid models. We train the shared middle layers, freeze the surrounding layers, and use a small gate to control what the first pass sends to the second. On math and science problems where both runs use exactly 1,024 thinking tokens, looping beats matched single-pass models by 4.8 percentage points on 9B and 4.7 on 27B. With a 65K generation budget, our 27B model scores 88.3% across math, science, and code, up from 86.0% for the pretrained model, with 50% fewer thinking tokens on average. On 9B, keeping separate recurrent states but sharing one attention cache preserves 91% of the second-pass gain at equal thinking length, with no retraining and no extra attention KV memory per token
    
[^22]: PAP-ACE：面向搜索智能体高效令牌推理的轮内早停机制

    PAP-ACE: Intra-Round Early Stopping for Token-Efficient Reasoning in Search Agents

    [https://arxiv.org/abs/2612.35059](https://arxiv.org/abs/2612.35059)

    PAP-ACE是一种无需训练的轮内早停规则，通过周期性探测下一个动作，并利用连续提议的一致性检查和令牌级交叉熵来评估模型的确定性，在两个模型和六个问答基准上同时提升推理准确率并大幅减少令牌生成量（最高减少70.8%）。

    

    推理模型在相同任务上规划工具调用时，消耗的令牌数量可能差异很大。一个在容易过度思考的模型上能够节省令牌的停止规则，可能会中断更简洁模型上的有效推理。我们提出了PAP-ACE（基于一致性和交叉熵的周期性动作探测），这是一种无需训练的规则，它在每一轮内以固定的令牌间隔探测完整的下一个动作。当连续的提议达成一致时，PAP-ACE使用平均令牌级交叉熵来评估模型当前的确定性及其偏好的稳定性。我们在Qwen3.5-9B和gpt-oss-20b两个模型上、跨六个问答基准测试使用了相同的间隔和阈值。PAP-ACE在两个模型上均比原生推理提高了宏F1分数，同时分别减少了70.8%和30.5%的生成量。在评估的六种自适应策略中，只有PAP-ACE同时在这两个模型上位于F1-令牌帕累托前沿。它还实现了最低的平均延迟。

    arXiv:2612.35059v1 Announce Type: cross  Abstract: Reasoning models can spend very different numbers of tokens planning tool calls on the same tasks. A stopping rule that saves tokens on a model prone to overthinking may interrupt useful reasoning on a more concise model. We introduce PAP-ACE (Periodic Action Probing with Agreement and Cross-Entropy), a training-free rule that probes the complete next action at regular token intervals within each round. When consecutive proposals agree, PAP-ACE uses mean token-level cross-entropy to assess the model's current certainty and the stability of its preference. We use the same interval and threshold on Qwen3.5-9B and gpt-oss-20b across six question answering benchmarks. PAP-ACE improves macro F1 over native reasoning on both models while reducing generation by 70.8% and 30.5%, respectively. Of the six adaptive policies evaluated, only PAP-ACE lies on the F1--token Pareto frontier on both models. It also achieves the lowest mean latency among
    
[^23]: 注视并非使用：基于OV电路归因的免训练LLM重排序

    Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution

    [https://arxiv.org/abs/2612.34997](https://arxiv.org/abs/2612.34997)

    该论文提出OVHead，一种免训练的LLM重排序框架，通过OV电路归因衡量每个检索段落对模型答案的实际贡献，克服了传统QK注意力只反映“注视”而非“使用”的局限性，从而更准确地评估段落相关性。

    

    当检索到的段落提供了回答查询所需的信息时，它们才与该查询真正相关。现有的免训练LLM重排序器通过查询-键注意力分数来估计这种相关性，假设获得更高注意力的段落更为相关。然而，QK注意力仅反映模型“看向”哪里，往往偏向于重复查询词的段落，而实际用于形成答案的信息则是通过输出-值电路传递的。在本工作中，我们提出了OVHead，一个免训练的重排序框架，它通过OV电路衡量每个段落对模型答案的实际贡献程度。在测试时，OVHead提示一个冻结的LLM生成简短答案，通过比较有段落和没有段落时的隐状态来获得答案方向，并利用选定注意力头的正向OV投影对每个段落进行评分。实验在三个开源权重LLM上于BEIR和BRIGHT-Pro数据集上进行……

    arXiv:2612.34997v1 Announce Type: new  Abstract: Retrieved passages are relevant to a query when they provide the information needed to answer it. Existing training-free LLM rerankers estimate this relevance from query-key (QK) attention scores, assuming that passages receiving higher attention are more relevant. However, QK attention only reflects where the model looks and often favors passages that repeat query terms, whereas the information actually used to form the answer passes through the output-value (OV) circuit. In this work, we propose OVHead, a training-free reranking framework that measures how much each passage contributes to the model's answer through the OV circuit. At test time, OVHead prompts a frozen LLM to generate a brief answer, obtains an answer direction by comparing hidden states with and without the passages, and scores each passage using the positive OV projections of selected attention heads. Experiments across three open-weight LLMs on BEIR and BRIGHT-Pro sh
    
[^24]: 相同上限，两倍Token数：已发布表格何时能以及何时不能证明成本匹配的排名

    Same Cap, Twice the Tokens: When Published Tables Can and Cannot Certify Cost-Matched Rankings

    [https://arxiv.org/abs/2612.34992](https://arxiv.org/abs/2612.34992)

    本文证明已发布的评估表格足以证明三个模型家族中17/18的成本匹配排名逆转，但通过构造Phi-4反例说明固定上限表格一致时随机化上限仍可能选出相反的获胜者，并提出每长度仅需两个计数即可在无需推理文本的情况下恢复完整的成本-准确率曲线。

    

    一条排行榜记录既能加冕获胜者，也能证明其在平均token成本相同的情况下落败。在留出的数学问题上，强制回答的Qwen3.5-4B检查点在32K上限下比其损失掩蔽版本高出8分，但使用的token数量是后者的两倍以上。在相同成本下，即使是其最佳的问题无关上限混合方案也要落后26分。提前结束会留下未使用的token，因此已报告的平均长度可以约束未报告上限处的准确率。一条记录即可证明这一逆转，两条记录可证明GPT-OSS-20B高低档设置的逆转。在共同前缀重放条件下，已发布的表格能证明三个模型家族中18个逆转中的17个。然而对于Phi-4，我们构建了两个仅在哪些后期答案正确上有所不同的样本：它们在32K以及所有可负担的固定上限处的长度、停止标志和分数完全一致，但在随机化上限下却产生相反的获胜者。每个长度只需两个计数，即可在无需推理文本的情况下恢复完整的成本与准确率曲线（Qwen仅需6 KB）。

    arXiv:2612.34992v1 Announce Type: cross  Abstract: One leaderboard row can crown a winner and prove it loses at equal mean token cost. On held-out math problems, a forced-answering Qwen3.5-4B checkpoint beats its loss-masked counterpart by 8 points at 32K using over twice as many tokens. At equal cost, even its best question-independent cap mixture loses by 26 points. Early finishes leave tokens unused, so reported mean lengths bound accuracy at unreported caps. One row certifies this reversal and two certify the GPT-OSS-20B High-Low reversal. Under common-prefix replay, published tables certify 17 of 18 reversals across three families. Yet for Phi-4, we construct two samples differing only in which late answers are correct. They agree on all lengths, stop flags and scores at 32K and every affordable fixed cap but yield opposite winners under randomized caps. Two counts per length recover full cost and accuracy curves without reasoning text (6 KB for Qwen).
    
[^25]: 罗生门式回忆：让记忆系统胜出的究竟是架构还是基准测试？

    Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark?

    [https://arxiv.org/abs/2612.34986](https://arxiv.org/abs/2612.34986)

    该论文通过每个部件均可开关的记忆系统ICE与对话回放评测框架LSREP开展的预注册研究发现：记忆系统在不同基准测试上的胜负主要由基准测试本身的设问方式（如问题涉及的是谁的言语）决定，而非由记忆架构本身决定。

    

    arXiv:2612.34986v1 公告类型：新 摘要：同一套对话记忆系统在毫无改动的情况下，在一个基准测试上胜出，却在另一个基准测试上落败。在使用2000词元记忆时，带日期信息的朴素向量检索在LongMemEval上领先我们自建的记忆系统ICE达11.1分，而在六个人的真实聊天记录上，ICE则领先17.4分；即使只统计各记忆系统放入提示词中的证据、不使用任何回答模型与评判者，胜负符号仍以相同方式翻转。我们追问：决定记忆系统胜出的是其架构还是基准本身？为此我们既拆解了一套记忆系统，也拆解了一项测试：ICE的每个组成部分都设有开关，可逐项启停；LSREP则将一段对话逐轮回放至记忆系统中，并随着历史不断增长而反复重新提出每个问题，其对照的检索键会随事实变化而改变。在涵盖19段对话历史、三个公开基准、五套记忆系统与两种“回答+评判”组合的预注册研究（所有修订均标注日期）中，我们发现：胜负符号主要由问题所询问的是谁的言语决定——在用户自身的言语上……（原文摘要在此处截断）

    arXiv:2612.34986v1 Announce Type: new  Abstract: The same conversational memory, unchanged, wins on one benchmark and loses on another. With a 2,000-token memory, plain vector search with dates is 11.1 points ahead of ICE, a memory we built, on LongMemEval, and ICE is 17.4 points ahead on six people's real chat histories; counting only the evidence each memory puts in the prompt, with no answering model and no judge, the sign flips the same way. We ask what makes a memory system win, its architecture or the benchmark, by taking one memory apart and one test apart: ICE has a switch for every part, and LSREP replays a conversation through a memory and asks each question again as the history grows, against keys that change when a fact does. Across 19 histories, three public benchmarks, five memories and two answering-and-judging set-ups, in a pre-registered study with every revision dated, we find that (i) the sign is set mostly by whose words a question asks about: on the user's words IC
    
[^26]: 我们能信任大语言模型进行类型学标注吗？基于Grambank和WALS的特征级信任分析

    Can We Trust LLMs for Typological Annotation? A Feature-Level Trust Analysis across Grambank and WALS

    [https://arxiv.org/abs/2612.34970](https://arxiv.org/abs/2612.34970)

    该研究对十个大语言模型在语言类型学标注上的可信度进行了特征级系统评估，发现尽管最强模型在Grambank上准确率超过82%，但一个仅基于相关语言取值的简单无模型预测器在998种语言上仍胜过所有模型，警示目前不应盲目信任LLM进行类型学标注。

    

    量化类型学依赖于WALS和Grambank等参考数据库，然而这些数据远不完整，两个资源中的很大一部分仍未编码。大语言模型（LLM）是填补这些空白的显而易见的候选者。本文通过在Grambank（75种语言）和WALS（39种及998种语言）上测试十个大语言模型来检验其类型学标注能力，测试既包括无上下文的情况，也包括在存在树库时利用从树库和描述性语法中检索到的证据。每个特征都被单独评估，并与该特征的多数值以及一个从相关语言复制取值的无模型预测器进行对比。尽管最强的模型在Grambank上达到了超过82%的准确率，但取决于所抽样的语系，在195个特征中，仅有26个特征的模型平均准确率比多数值高出十个百分点或更多。在998种语言上，基于相关语言的预测器比所有十个模型都更加准确，并超过了……

    arXiv:2612.34970v1 Announce Type: new  Abstract: Quantitative typology relies on reference databases such as WALS and Grambank, yet the data are far from complete and large parts of both resources remain uncoded. LLMs are an obvious candidate for filling parts of these gaps. In this paper, we test the ability of LLMs for typological annotation by testing ten LLMs on Grambank (75 languages) and WALS (39 and 998 languages), both without context and, where treebanks exist, with evidence retrieved from treebanks and descriptive grammars. Each feature is assessed on its own w.r.t. its majority value and a model-free predictor copying values from related languages. Even though the strongest model exceeds 82% accuracy on Grambank, the average across models is ten points or more above the majority value for only 26 of 195 features, depending on which language families are sampled. Across 998 languages, the predictor based on related languages is more accurate than all ten models and beats the 
    
[^27]: ImmunoGraphBench：一个用于生物医学图推理的大规模上下文图基准

    ImmunoGraphBench: A Large-Scale Context Graph Benchmark for Biomedical Graph Reasoning

    [https://arxiv.org/abs/2612.34946](https://arxiv.org/abs/2612.34946)

    ImmunoGraphBench 是一个包含162万条三元组（75%携带证据或元数据）的生物医学上下文图基准，它揭示了仅依赖无上下文三元组的图推理存在可辨识性问题，并证明添加关系级上下文可将七个大语言模型的中等难度准确率从61.35%大幅提升至89.56%。

    

    生物医学知识以条件性命题的形式被记录：两个实体之间的关系在特定条件下被观察到，由特定证据支持，并与特定的测量值相关联。一个仅暴露无上下文三元组的图接口可能使不同的候选假设在观测上等价：它们满足相同的拓扑结构，而能够区分它们的观测信息却缺失。这是推理接口层面的可辨识性问题，而不仅仅是文本信息的减少。ImmunoGraphBench 通过构建结构上欠定的问题使这一问题变得可测试，其中关系级别的上下文能够打破这种对称性。我们构建了一个包含162万条三元组的生物医学知识图谱，其中75%携带文本证据或结构化元数据，并在相同的问答实例上独立地变化结构和上下文。在七个大语言模型的实验中，为显式候选路径添加上下文将中等难度水平的准确率从61.35%提升至89.56%（

    arXiv:2612.34946v1 Announce Type: new  Abstract: Biomedical knowledge is recorded as conditional claims: a relation between two entities is observed under particular conditions, supported by specific evidence, and associated with particular measurements. A graph interface that exposes only context-free triples can make distinct candidate hypotheses observationally equivalent: they satisfy the same topology, while the observation that distinguishes them is absent. This is an identifiability problem at the reasoning interface, not merely a reduction in text. ImmunoGraphBench makes the problem testable by constructing structurally underdetermined questions where relation-level context breaks the symmetry. We build a biomedical KG of 1.62M triples, 75% of which carry textual evidence or structured metadata, and vary structure and context independently on the same QA instances. Across seven LLMs, adding context to explicit candidate paths raises Medium-level accuracy from 61.35% to 89.56% (
    
[^28]: HALBench：在法国实时学术API上评估智能体

    HALBench: Evaluating Agents on a French Live Scholarly API

    [https://arxiv.org/abs/2612.34938](https://arxiv.org/abs/2612.34938)

    HALBench是一个包含263个法语问题的新基准，要求智能体通过查询HAL国家开放存档的实时API给出完整论文列表和精确计数，实验表明现有智能体在数量比较、比率计算以及大规模问题上表现远逊于列表检索任务。

    

    关于研究论文的问题，例如某个实验室在某段时间内发表了多少篇会议论文，需要的是完整的论文列表和精确的数字，而不是几个相关示例。我们提出了HALBench，这是一个包含263个法语问题的基准测试，智能体需要通过查询HAL（法国国家开放存档）的实时公共API来回答这些问题。这些问题要求提供论文列表、数量比较和比率，其中有九个问题没有匹配的论文。对于每个问题，一个参考程序会查询HAL以收集预期的论文并计算答案。由于HAL的记录会不断变化，这些程序可以重新运行以更新答案，其模板还可以生成新的问题。在有匹配论文的254个问题上，五个智能体的正确率介于50.4%至60.6%之间。它们在论文列表任务上表现良好，但在比较任务上最多答对33%，在比率任务上最多答对15%，并且没有任何智能体能解决十道需要处理超过150篇论文的问题中的任何一道。大多数错误的论文列表包含……（摘要在此处被截断）

    arXiv:2612.34938v1 Announce Type: new  Abstract: Questions about research papers, such as how many conference papers a laboratory published in a period, need complete paper lists and exact numbers rather than a few relevant examples. We introduce HALBench, a benchmark of 263 French questions that agents answer by querying the live public API of HAL, France's national open archive. The questions ask for paper lists, count comparisons, and ratios; nine have no matching papers. For each question, a reference program queries HAL to collect the expected papers and compute the answer. Because HAL records keep changing, these programs can be rerun to update the answers, and their templates generate new questions. On the 254 questions with matching papers, five agents answer 50.4\% to 60.6\% correctly. They do well on paper lists but answer at most 33\% of comparisons and 15\% of ratios, and none solves any of the ten questions requiring more than 150 papers. Most wrong paper lists contain ext
    
[^29]: 形式、定义与结构：本体论能为处理制造日志的小型语言模型带来什么

    Form, Definitions, Structure: What an Ontology Adds for Small Language Models on Manufacturing Logs

    [https://arxiv.org/abs/2612.34915](https://arxiv.org/abs/2612.34915)

    本文通过受控实验量化了本体在小型语言模型构建制造日志知识图谱任务中的实际增益，发现提供完整本体相比仅提供术语名称并无可检测的提升，而带验证器反馈的修复轮次也仅带来有限的改进。

    

    开放的小型语言模型可以在工厂内部将车间文本转化为知识图谱，通常通过在其提示词中加入领域本体进行约束；然而，除了本体术语的名称之外，本体本身究竟额外贡献了多少，很少有研究对此进行单独量化。我们在 CiP-DMD 生产日志上对此进行了测量：五个参数量不超过 10B 的开放模型将每条日志映射到相应的动作和组件；每个模型以三种提示风格进行提示，分别接收本体的术语名称或完整本体，并在真实数据行、不含词汇表触发词的改写文本以及高质量数据上进行评分。三个预注册的假设均不成立：在该数据集上，完整本体相比仅有术语名称并未显示出可检测的增益。在这些结果之后补充的、带有验证器反馈的修复轮次，在每种提示风格下仅使五个模型中的一个模型的解释 F1 提升了至少 0.05（置信区间高于零），未达到其声称所需的三个模型。（原文在此处截断：在解码受限……）

    arXiv:2612.34915v1 Announce Type: cross  Abstract: Open small language models can turn shop-floor text into a knowledge graph inside the plant, usually grounded by the domain's ontology in their prompt; how much the ontology itself adds, beyond the names of its terms, is rarely isolated. We measure it on the CiP-DMD production logs, where five open models of at most 10B parameters map each entry to its actions and components; each model, prompted in three styles, receives the ontology's names or the full ontology and is scored on real rows, on paraphrases without the vocabulary's trigger words, and on quality data. None of the three pre-registered claims holds: on this dataset the full ontology shows no detectable gain over its names. A repair turn with the validator's feedback, added after these results, raised interpretation F1 by at least 0.05 with a confidence interval above zero in one of the five models per style, short of the three its claim required. With decoding constrained t
    
[^30]: BalPRM：过程奖励模型的平衡多域适应

    BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models

    [https://arxiv.org/abs/2612.34913](https://arxiv.org/abs/2612.34913)

    提出BalPRM方法，通过保留原始奖励读出层、结合数学数据回放训练低秩适配器，并采用缓和采样策略，使过程奖励模型在适应科学推理和代码验证等新领域的同时保持数学判别能力，显著提升首错定位的F1分数。

    

    arXiv:2612.34913v1 公告类型： cross 摘要：一个数学过程奖励模型（PRM）能够将正确的代码行排在错误的备选方案之上，却难以定位程序中的第一个错误。当数学监督数据远多于来自新领域的数据时，适应训练会如何改变这些能力？我们研究了工具辅助的科学推理和行级代码验证两个新领域。在Llama上，使用新分类器进行全量微调虽然提升了科学验证能力，但削弱了数学步骤判别能力和代码排序能力。BalPRM则保留原始的奖励读出层，并通过数学数据回放来训练低秩适配器。在Llama上，比例采样和缓和采样都在很大程度上保留了数学判别能力和代码排序能力。在固定预算下，在Llama和Qwen两种模型上，缓和采样在科学和代码领域的首错F1指标上均优于比例采样。在Qwen上，代码F1提升了29.8个百分点，而步骤AUROC仅提升1.2。同时跟踪这两项指标可以区分错误检测方面的收益……

    arXiv:2612.34913v1 Announce Type: cross  Abstract: A mathematical process reward model (PRM) can rank a correct line of code above a faulty alternative yet struggle to locate the first error in a program. How does adaptation change these abilities when mathematical supervision far outweighs data from new domains? We study tool-assisted scientific reasoning and line-level code verification. On Llama, full fine-tuning with a new classifier improves science verification but weakens mathematical step discrimination and code ranking. BalPRM retains the original reward readout and trains low-rank adapters with mathematical replay. Both proportional and tempered sampling largely preserve math discrimination and code ranking on Llama. At a fixed budget, tempered sampling improves first-error F1 in science and code over proportional sampling on both Llama and Qwen. On Qwen, code F1 rises by 29.8 points while step AUROC rises by only 1.2. Tracking both measures distinguishes gains in error detec
    
[^31]: NullSlot：具有热插拔参数化扩展的开世界模块化大语言模型

    NullSlot: Open-World Modular LLMs with Hot-Swappable Parametric Extensions

    [https://arxiv.org/abs/2612.34879](https://arxiv.org/abs/2612.34879)

    NullSlot提出一种前缀冻结的MoE架构，通过无适配器的早期路由层与默认关闭的后置技能适配器（“弹匣”），实现大语言模型技能的热插拔式独立添加、替换与移除，无需重新训练或外部检索器即可保持并回退基础模型行为。

    

    已部署的大语言模型（LLM）必须能够服务不断演变的技能与策略，这些技能和策略可以被独立地寻址、替换和移除，同时不损害基础模型的行为。将检索到的手册前置拼接到输入中会膨胀提示词并增加延迟；微调或参数合并会损害基础任务，且移除技能需要重新训练；而现有的路由器要么在技能编辑后需要重新训练，要么难以在不相关或已移除的查询上低成本地回退到基础模型。要在不依赖外部检索器或重新训练的情况下实现这一点，需要保证选择技能的层不受技能更新的影响，并在启用最佳匹配技能之前检查该技能是否真正适用。为此，我们提出了NullSlot，一种前缀冻结的密集与稀疏混合MoE架构，它由单个无适配器的早期层进行路由，并将每个技能隔离在一个默认关闭的后置适配器（称为“弹匣”cartridge）中。其闭式门控机制（Pure-1C）能够过滤不相关的提示，并通过恒定时间比较检查最佳匹配是否领先于次佳候选……

    arXiv:2612.34879v1 Announce Type: cross  Abstract: Deployed LLMs must serve evolving skills and policies that can be addressed, replaced, and removed independently without harming base behavior. Prepending retrieved manuals inflates prompts and latency. Fine-tuning or merging harms base tasks and needs retraining to remove skills, while existing routers either need retraining on edits or struggle to revert to the base model on unrelated or removed queries cheaply. Doing this without external retrievers or retraining requires keeping the layers that pick a skill untouched by skill updates, and checking whether the best-matching skill actually applies before turning it on. We therefore introduce NullSlot, a prefix-frozen dense and sparse MoE architecture that routes from one adapter-free early layer and isolates each skill in a default-off posterior adapter (cartridge). Its closed-form gate (Pure-1C) filters unrelated prompts, checks that the top match leads its runner-up via constant-ti
    
[^32]: 评估社交媒体数据集中自杀意念表达相对于真实自杀遗书的表征

    Assessing the Representation of Suicidal Ideation in Social Media Datasets Relative to Suicide Notes

    [https://arxiv.org/abs/2612.34868](https://arxiv.org/abs/2612.34868)

    该研究通过语言学分析、分类模型和零样本嵌入方法，首次将社交媒体自杀意念数据集与真实自杀遗书直接对比，发现专家标注的社交媒体数据与遗书的重叠有限但仍可区分，揭示了现有数据集在表征真实自杀表达上的局限性。

    

    临床记录因法律限制而无法获取，真实的自杀遗书也十分稀缺，这限制了经验证的自杀表达数据的可用性。因此，大多数自然语言处理（NLP）研究依赖于广泛可获取的、包含专家标注或启发式标签的社交媒体数据集。然而，这些数据集中的自杀意念表达与真实自杀遗书中的意念之间的关系仍不清楚。在本研究中，我们通过结合语言学与统计分析、分类模型以及零样本嵌入表示方法，将英语和土耳其语的人工标注社交媒体数据集以及自动标注的英语数据集与真实自杀遗书进行直接比较，以弥补这一空白。结果表明，专家标注的社交媒体数据在两种语言中与自杀遗书的重叠程度有限，但仍可与之区分，而自动标注的……

    arXiv:2612.34868v1 Announce Type: cross  Abstract: Clinical records are inaccessible due to legal restrictions, and genuine suicide notes are scarce, limiting the availability of verified suicidal expression data. Consequently, most Natural Language Processing (NLP) studies rely on widely accessible social media datasets containing expert annotations or heuristic labels. However, it remains unclear how expressions of suicidal ideation in these datasets relate to the ideation in genuine suicide notes. In this study, we address this gap by comparing manually annotated social media datasets in English and Turkish, as well as automatically labeled English datasets, directly against genuine suicide notes using a combination of linguistic and statistical analyses, classification models, and zero-shot embedding-based representations. Results show that expert-labeled social media data exhibit limited overlap with suicide notes across both languages while remaining distinguishable, whereas auto
    
[^33]: 更少的Token，更少的层：高效视觉Token剪枝与在线策略蒸馏以加速视觉语言模型

    Fewer Tokens, Fewer Layers: Efficient Vision Token Pruning and On-Policy Distillation to Accelerate VLMs

    [https://arxiv.org/abs/2612.34850](https://arxiv.org/abs/2612.34850)

    该论文提出了不依赖注意力图的轻量级视觉Token剪枝模块FlashPruner来加速预填充阶段，并结合在线策略蒸馏加速解码阶段，从而全面加速视觉语言模型的推理。

    

    视觉语言模型（VLMs）已经取得了显著进展。然而，处理高分辨率图像和长视频会产生海量的视觉Token，由于注意力机制的二次方复杂度，这造成了严重的推理瓶颈。以往缓解这一问题的努力主要集中在通过减少视觉Token数量来加速预填充阶段，但往往只能带来有限的实际加速效果，同时忽视了在生成回复较长时日益耗时的解码阶段。此外，现有方法严重依赖于注意力图或相似度图，而这些与高效注意力实现并不兼容。为了全面解决这些局限，我们首先提出了FlashPruner，这是一个轻量级模块，能够在不依赖注意力图的情况下选择最有用的视觉Token，显著减少预填充时间。对于解码阶段，我们采用自…（摘要在此处截断）

    arXiv:2612.34850v1 Announce Type: cross  Abstract: Vision-language models (VLMs) have achieved remarkable progress. However, processing high-resolution images and long videos generates a massive number of vision tokens, creating a severe inference bottleneck due to the quadratic complexity of attention mechanisms. Previous efforts to mitigate this issue have primarily focused on accelerating the prefill stage by reducing the number of vision tokens, often yielding limited practical speedups while neglecting the increasingly time-consuming decoding stage when the generated response is long. In addition, existing approaches heavily rely on attention maps or similarity maps that are not compatible with efficient attention implementations. To comprehensively address these limitations, we first propose FlashPruner, a lightweight module that selects the most helpful vision tokens without relying on attention maps, significantly reducing prefill time. For the decoding stage, we adopt self-spe
    
[^34]: 确认已知事实可能让语言模型在其他问题上失去正确答案

    Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere

    [https://arxiv.org/abs/2612.34841](https://arxiv.org/abs/2612.34841)

    研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。

    

    当一个语言模型仅有一次提问机会，需要分配给四个两步问题时，它往往会把这次机会花在确认自己已经知道的事情上。我们给 Gemma、Qwen 和 GLM 各 32 个测试项，并对每种可能的单事实回复以及不回复之后的全部四个答案进行评分。当回复确认了已知的第一条事实且提示中提供了第二条时，Gemma 和 Qwen 总能正确回答对应的问题。然而，与完全不回复相比，它们每个测试项平均分别少答对 0.281 和 0.234 个问题。在一项受控的后续实验中，在因在其他问题上失去正确答案的 37 个案例中，Gemma 有 35 次选择了弃答，而 Qwen 在 44 个案例中有 25 次给出了错误答案。我们还向模型展示了一份它们自认为无需帮助即可回答的问题清单。在被要求最大化总答对数时，Gemma 和 Qwen 在借助清单选择提问时，每个测试项平均比没有清单时多答对约 0.30 个问题。原始提示与回复都未涉及的那两个问题……

    arXiv:2612.34841v1 Announce Type: cross  Abstract: When a language model has one query to spend across four two-step questions, it often asks to confirm what it already knows. We gave Gemma, Qwen and GLM 32 items each, scoring all four answers after every possible single-fact reply and with no reply. When the reply confirmed a known first fact and the prompt supplied the second, Gemma and Qwen always answered the corresponding question correctly. Yet they averaged 0.281 and 0.234 fewer correct answers per item than with no reply. In a controlled follow-up, Gemma abstained in 35 of 37 cases where it lost a correct answer on another question, whereas Qwen gave a wrong answer in 25 of 44. We also showed models a list of questions they judged answerable unaided. Asked to maximize the total number correct, Gemma and Qwen each averaged about 0.30 more correct answers per item when choosing a query with the list than without it. The two questions addressed by neither the original nor the repl
    
[^35]: 这是谁的收益？在视频时序定位中将评测协议与方法区分开来

    Whose Gain Is It? Separating Protocol from Method in Video Temporal Grounding

    [https://arxiv.org/abs/2612.34834](https://arxiv.org/abs/2612.34834)

    该论文揭示视频时序定位评测中协议选择与实现错误会严重扭曲后训练方法的表面增益（十一个检查点中有七个在换用共同协议后增益变化超过十个 R@0.5 点），并提出合成时间检测与多指令改写求平均等手段来实现更公平的评估。

    

    视频大语言模型的后训练方法通常以其相对于基础模型的增益来评判，严谨的比较会让两个模型在同一评测协议下运行。然而在视频时序定位（VTG）中，即使是共享的评测协议也可能造成误导。在十一个已发布的模型检查点上，将两个模型从该方法自带的协议迁移到一个共同协议时，其中七个模型的增益变化超过十个 R@0.5 点。受控实验分离出两个原因：其一，广泛使用的库中的实现错误会破坏模型分配给每一帧的时间，此时两个模型的得分都可能低于一个从未看过视频的预测器，却仍能以要求的格式作答并呈现出看似合理的增益；其二，合理的协议选择本身也可能偏袒某个模型。用每种输入顺序分别训练同一基础模型的实验表明，共享的输入顺序会奖励用该顺序训练的模型，而共享的解析器也可能更能读懂某一个模型的答案。合成的时间检测可以发现时钟错误，而对改写后的指令求平均可以减少……（摘要原文在此处被截断）

    arXiv:2612.34834v1 Announce Type: cross  Abstract: Post-training methods for video LLMs are judged by their gain over a base model, and careful comparisons run both models under one evaluation protocol. In video temporal grounding (VTG), a shared protocol can still mislead. Across eleven released checkpoints, moving both models from the method's protocol to a common one changes the gain by more than ten R@0.5 points for seven. Controlled experiments separate two causes. Implementation errors in widely used libraries corrupt the time a model assigns to each frame. Both models can then score below a predictor that never sees the video, yet still answer in the requested format with a plausible gain. Valid choices can also favour one model. Training one base with each input order shows that a shared order rewards the model trained with it, and a shared parser can read one model's answers better. A synthetic timing check detects the clock errors, and averaging over reworded instructions red
    
[^36]: 当检索成为权威：测量与缓解检索增强生成中的认识漂移

    When Retrieval Becomes Authority: Measuring and Mitigating Epistemic Drift in Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.34833](https://arxiv.org/abs/2612.34833)

    论文提出“检索诱导的认识漂移”这一新概念，指出RAG模型会将不可靠的检索内容视为权威并转化为自身结论而非仅作归属，并设计了区分“归属”与“背书”的评估框架来测量这种漂移。

    

    检索增强生成（RAG）将大语言模型建立在外部文档之上，因此RAG评估通常关注模型能否忠实地复现检索到的信息。我们提出了一个不同的问题：模型是否应该这样做。当检索到的来源带有偏见、伪科学或具有误导性时，一个“忠实”的回答可能会将不可靠的内容转化为模型自己的结论。我们将这种失败称为“检索诱导的认识漂移”：由于检索到的证据被当作权威，模型的最终事实立场向无根据的声明发生偏移。我们通过一种评估方法来测量这种漂移，该方法将归属（报告某来源声称的内容）与背书（断言其为真）区分开来，并将事实性锚定在外部参考上，而非检索到的文本段落。在对三个商业助手（Gemini、Perplexity、ChatGPT）针对来自三个高风险领域的30个意大利语问题进行的受控审计中，受污染的检索……

    arXiv:2612.34833v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) grounds Large Language Models in external documents, and RAG evaluation accordingly asks whether models reproduce retrieved information faithfully. We ask a different question: whether they should. When retrieved sources are biased, pseudoscientific, or misleading, a faithful answer can turn unreliable content into the model's own conclusion. We call this failure retrieval-induced epistemic drift: a shift of the model's final factual stance toward unsupported claims because retrieved evidence is treated as authoritative. We measure drift with an evaluation that separates attribution (reporting what a source claims) from endorsement (concluding that it is true), and anchors factuality to an external reference rather than to the retrieved passages. In a controlled audit of three commercial assistants (Gemini, Perplexity, ChatGPT) on 30 Italian questions from three high-stakes domains, contaminated ret
    
[^37]: 可验证大语言模型后训练中的无重复同质化

    Homogenization Without Repetition in Verifiable LLM Post-Training

    [https://arxiv.org/abs/2612.34832](https://arxiv.org/abs/2612.34832)

    本文提出GroupOT（群体非平衡最优传输）这一面向可验证任务的后训练奖励方法，通过依据人类参考对通过的答案评分而无需策略标签或模仿，将奖励从拥挤的默认解法转移向更罕见的人类多样模式，从而打破二元可验证奖励导致的答案同质化锁定。

    

    同质化与知识坍缩在大语言模型中持续存在，即使答案是有效且各不相同的。一个模型可以写出七首彼此不同且有效的旋律，却跳过了人类曲调中反复出现的低音；或者只用一种动态规划模板就通过了Python测试，却遗漏了其他变体和闭式解。二元的可验证奖励通过同等对待所有通过的结果而将这种问题固化，当所有答案都通过时对比度为零。即使在二元训练中加入Kullback-Leibler（KL）惩罚，也大多只能带来表面上的多样性：将每个提示的旋律独特性从49.0%提升到98.2%，而在相同采样预算下，跨越六个民歌传统的音高覆盖率仅移动了0.47个百分点（pp）。为了打破这种锁定，我们提出了群体非平衡最优传输，这是一种面向可验证任务的后训练奖励，它依据人类参考对通过的答案进行评分，而无需策略标签或模仿学习。GroupOT将奖励从拥挤的默认模式转移到更罕见的人类模式，保持平均v（摘要在此处截断）

    arXiv:2612.34832v1 Announce Type: new  Abstract: Homogenization and knowledge collapse persist in large language models even when answers are valid and distinct. A model can write seven different valid melodies yet skip low notes human tunes repeat, or pass Python tests with one dynamic-programming template, missing variants and closed forms. Binary verifiable rewards lock this in by scoring passes alike, leaving zero contrast when all pass. Even adding a Kullback-Leibler (KL) penalty to binary training yields mostly surface diversity, lifting per-prompt melody uniqueness from 49.0% to 98.2% while pitch coverage across six folk traditions at equal sampling budgets moves only 0.47 percentage points (pp). To break this lock-in, we introduce Group Unbalanced Optimal Transport (GroupOT), a post-training reward for verifiable tasks scoring passes against human references without strategy labels or imitation. GroupOT shifts reward from crowded defaults to rarer human patterns, keeping mean v
    
[^38]: ORACLE：面向教育的成本感知李雅普诺夫控制智能体检索增强生成（RAG）离线强化学习

    ORACLE: Offline Reinforcement Learning for Agentic RAG with Cost-Aware Lyapunov Control in Education

    [https://arxiv.org/abs/2612.34804](https://arxiv.org/abs/2612.34804)

    提出ORACLE框架，通过李雅普诺夫队列在部署时自适应更新拉格朗日成本权重，使基于离线隐式Q学习训练的智能体RAG辅导系统能够在无需重新训练的情况下满足部署时指定的每查询平均服务成本预算。

    

    智能体检索增强生成（RAG）辅导系统的运营者需要为每次查询设定平均服务成本目标，然而现有的智能体RAG强化学习控制器并不接受这样的目标。我们提出ORACLE（面向教育的成本感知李雅普诺夫控制智能体RAG离线强化学习），该方法通过李雅普诺夫队列在部署阶段根据跨查询的超支情况更新拉格朗日成本权重。模型在来自约1,500名本科生的课堂辅导系统日志上使用隐式Q学习进行离线训练，每个随机种子仅保留一个检查点，即可使五种子的平均留出测试成本保持在500至1,300单位这五个预算目标之内。在没有该更新机制的情况下，一个在训练查询上校准乘子的匹配权重条件策略，在后续学期、学生不相交的数据划分上会超出600和700的预算9%，而在一个偏移场景下选定的安全边际会在另一个偏移场景下超支；而引入更新机制后，这两个预算均可守住。在日志中很少提前作答的情形下，更紧的预算会出现超支；添加……（摘要在此处截断）

    arXiv:2612.34804v1 Announce Type: new  Abstract: Operators of agentic retrieval-augmented generation (RAG) tutors need to set an average serving-cost target per query, yet reinforcement-learning controllers for agentic RAG take no such target. We introduce ORACLE (Offline RL for Agentic RAG with Cost-aware Lyapunov control in Education), which updates a Lagrangian cost weight from overrun across queries at deployment through a Lyapunov queue. Trained offline with implicit Q-learning on a classroom tutor's logs from roughly 1,500 undergraduates, one checkpoint per seed keeps the five-seed mean held-out cost below five budgets from 500 to 1,300 units. Without the update, a matched weight-conditioned policy with a multiplier calibrated on training queries overruns 600 and 700 by 9% on a later-term, student-disjoint split, and a safety margin chosen on one shift overruns another, while the update holds both budgets. Tighter budgets are overrun where the logs rarely answer early; adding ear
    
[^39]: 大语言模型响应在估计老年人抑郁症状中的条件性收益

    Conditional Gains from Large Language Model Responses in Estimating Depressive Symptoms among Older Adults

    [https://arxiv.org/abs/2612.34799](https://arxiv.org/abs/2612.34799)

    该研究发现，尽管LLM生成的PHQ-9响应存在偏差，但在小样本调查中将其作为预测变量可降低老年人抑郁症状的估计误差，且这种收益随样本量增大而递减。

    

    随着人口老龄化，了解抑郁症状在不同人口群体中的差异对公共卫生规划日益重要，然而收集充足的调查数据仍然成本高昂且耗时。我们研究了大语言模型（LLM）生成的响应是否以及在何种条件下可作为基于调查估计中的有用预测变量。利用一项针对韩国老年人的大型健康调查，我们从个体的社会人口与健康特征生成了PHQ-9响应，并将拟合于重复抽取调查样本的模型与完整数据集中观察到的分布进行了对比评估。尽管生成的响应存在明显偏差，但将其作为预测变量使用能够降低估计误差，不过降低幅度因估计方法而异，并随样本量增加而递减。当模型拟合于200名抽样受访者的观察响应时，使用LLM衍生预测变量的模型带来了26.6%的（提升）。

    arXiv:2612.34799v1 Announce Type: new  Abstract: As populations age, understanding how depressive symptoms vary across demographic subgroups is increasingly important for public health planning, yet collecting sufficient survey data remains costly and time-consuming. We examined whether and under what conditions large language model (LLM)-generated responses are useful as predictors in survey-based estimation. Using a large health survey of older adults in Korea, we generated PHQ-9 responses from individual demographic and health profiles and evaluated models fitted to repeatedly drawn survey samples against distributions observed in the full dataset. Despite substantial biases in generated responses, their use as predictors reduced estimation errors, although the magnitude of these reductions varied across estimation methods and diminished with increasing sample size. When fitted to the observed responses of 200 sampled respondents, a model using LLM-derived predictors yielded 26.6\% 
    
[^40]: SAMPO：一种基于掩码偏好优化的UIE自适应推理框架

    SAMPO: A Self-Adaptive Reasoning Framework for UIE via Masked Preference Optimization

    [https://arxiv.org/abs/2612.34791](https://arxiv.org/abs/2612.34791)

    本文提出SAMPO新框架，通过掩码偏好优化直接监督推理过程，使UIE模型无需额外训练数据即可学会对未见任务进行自适应推理，摆脱了对堆叠训练数据集的依赖。

    

    通用信息抽取（UIE）系统在给定一组目标信息类型的情况下，自动将自由文本转换为结构化知识。它们是知识库构建的重要基础技术，并且与智能体AI从长上下文中提取关键事实的需求日益相关。开发UIE系统需要大量的训练；生成式模型通过学习大型UIE数据集来扩大其能够准确识别的信息类型范围。然而，如今UIE模型经常被要求为没有训练数据的临时性任务提取内容。在本文中，我们认为堆叠更多训练数据集并非唯一的解决方案；模型可以学习如何对未见过的任务进行更有效的推理，为此我们引入了一个新的学习框架——SAMPO（通过掩码偏好优化实现自适应推理）来实现这一目标。SAMPO直接对推理过程进行监督……（摘要在此处被截断）

    arXiv:2612.34791v1 Announce Type: new  Abstract: Universal Information Extraction (UIE) systems translate free text into structured knowledge automatically given a set of target information types to look for. They are an important foundational technology for the construction of knowledge bases and are increasingly relevant to agentic AI to extract key facts from long contexts. Developing UIE systems is training-intensive; generative models learn from large UIE datasets to increase the range of information types they can accurately recognise. However, it is now common for UIE models be asked to extract content for ad-hoc tasks for which no training data exists. In this paper, we argue that stacking more training datasets is not the only answer; models can learn how to reason more effectively about unseen tasks, and we introduce a new learning framework, SAMPO (Self-Adaptive Reasoning via Masked Preference Optimization), to do this. SAMPO supervises the reasoning process directly using s
    
[^41]: 为短上下文与长上下文学习距离：共享词元坐标与查询-键上限

    Learning Distance for Short and Long Contexts: Shared Token Coordinates and Query-Key Caps

    [https://arxiv.org/abs/2612.34777](https://arxiv.org/abs/2612.34777)

    该论文提出两种新型位置编码——Distance（为每个词元学习宽度并累积成跨层共享的有序坐标，同时为分离惩罚设定上限）和 Distance-QK（让查询与键共同调节该上限），在混合与全局解码器中均优于 RoPE 和 NoPE，并在达到训练窗口两倍的长上下文上显著降低困惑度。

    

    词元偏移给一个关键字和一个标识符片段分配相同的长度，它们是否应该对查询与键之间的距离做出同等贡献？我们提出两种位置编码：Distance 为每个词元学习一个正的宽度，将这些宽度累积成跨层共享的有序坐标，并对词元分离的惩罚设定上限；Distance-QK 则让查询和键共同调节这一上限。我们在用 Python 或英语训练的混合解码器以及用 Python 训练的全局解码器中比较各种位置编码规则。在 123M 模型中 144 个注意力头有 30 个为全局头、200M 模型中 192 个头有 40 个为全局头的设置下，两种方法在 4K 和 16K 上下文上均优于混合 RoPE 和 NoPE。在 32K（即最长训练窗口的两倍）处，我们在 123M 混合模型中分离出这两项贡献：用学习到的距离替换物理偏移，使 Python 上的困惑度降低 2.40%、英语上降低 2.59%；而对上限进行条件化调节，使困惑度分别进一步降低 2.34% 和 3.75%。

    arXiv:2612.34777v1 Announce Type: new  Abstract: Token offsets assign the same length to a keyword and a fragment of an identifier. Should they contribute equally to the distance between a query and a key? We introduce two positional encodings. Distance learns a positive width for each token, accumulates these widths into ordered coordinates shared across layers, and bounds the penalty for separation. Distance-QK lets the query and key jointly adjust this bound. We compare positional rules in hybrid decoders trained on Python or English and in fully global decoders trained on Python. With 30 of 144 heads global at 123M and 40 of 192 at 200M, both methods outperform hybrid RoPE and NoPE at 4K and 16K. At 32K, twice the longest training window, we isolate the two contributions in 123M hybrid models. Replacing physical offsets with learned distances reduces perplexity by 2.40% on Python and 2.59% on English. Conditioning the bound reduces it by a further 2.34% and 3.75%, respectively. Acr
    
[^42]: 时序波智能：面向无位置嵌入语言模型的阻尼复数谐振器与相位相干注意力

    Temporal Wave Intelligence: Damped Complex Resonators and Phase-Coherent Attention for Language Models Without Positional Embeddings

    [https://arxiv.org/abs/2612.34766](https://arxiv.org/abs/2612.34766)

    该论文提出时序波智能（TWI），一种无需位置嵌入的解码器，通过阻尼复数谐振器与相位相干注意力将输入自适应的距离惩罚精确折叠进注意力点积，在兼容 FlashAttention 的同时，在多个参数规模和序列长度上取得更低的语言建模困惑度。

    

    Transformer 的位置编码要么在超出训练长度时失效，要么对所有输入施加单一的固定距离惩罚。我们提出了时序波智能，这是一种无需位置嵌入的解码器。每个模块先将序列通过具有依赖词元记忆的阻尼复数谐振器，然后再通过一个注意力层，该层的查询和键由谐振器状态的幅度和相位构建。带有输入自适应视界的距离惩罚可以精确地折叠进点积中，因此 TWI 能够在未经修改的 FlashAttention 内核上运行，额外开销仅为 4% 到 8%。我们在 13M 至 350M 参数规模下，在相等时间和相等步数条件下使用 512 词元序列训练，将 TWI 与 ALiBi、KERPLE、FIRE、RoPE、YaRN 以及遗忘 Transformer（FoX）进行了比较。在 13M、31M 和 125M 参数规模下，TWI 在 512 至 8192 词元范围内具有最低的困惑度，唯一例外是在 13M 规模的 8192 词元处 FoX 表现更优。在 125M 参数、相等步数条件下，它在 512 词元时领先 ALiBi 4.2%……

    arXiv:2612.34766v1 Announce Type: cross  Abstract: Positional encodings of Transformers either fail beyond the training length or impose one fixed distance penalty on every input. We introduce Temporal Wave Intelligence (TWI), a decoder without positional embeddings. Each block feeds the sequence through damped complex resonators with token-dependent memory and then through an attention layer whose queries and keys are built from the amplitude and phase of the resonator state. A distance penalty with an input-dependent horizon folds exactly into the dot product, so TWI runs on an unmodified FlashAttention kernel at 4 to 8% extra cost. We compared TWI with ALiBi, KERPLE, FIRE, RoPE, YaRN and the Forgetting Transformer (FoX) at 13M to 350M parameters, training on 512-token sequences under equal time and equal steps. TWI has the lowest perplexity from 512 to 8192 tokens at 13M, 31M and 125M, except against FoX at 8192 tokens at 13M. At 125M with equal steps it leads ALiBi by 4.2% at 512 t
    
[^43]: 从一年新闻中进行持续学习：数据暴露如何塑造大语言模型的事实获取与遗忘

    Continual Learning from a Year of News: How Data Exposure Shapes Fact Acquisition and Forgetting in LLMs

    [https://arxiv.org/abs/2612.34737](https://arxiv.org/abs/2612.34737)

    该研究在2025年真实新闻数据上持续训练大语言模型并基于20.6万个问题进行评估，发现事实获取取决于事实被提及的频率与文档多样性，而长期记忆保留则由后续训练数据中答案实体及其相关上下文的再次暴露所驱动。

    

    虽然持续预训练（CPT）是重新训练大语言模型的一种经济高效的替代方案，但模型如何从自然产生的数据中获取并保留事实知识仍鲜为人知。我们引入了一个贴近现实的测试平台，在未见过的2025年Common Crawl News数据上按顺序训练模型，并在20.6万个自动生成的问题上进行评估。我们的分析表明，事实的获取主要取决于该事实被陈述的频率以及陈述它的文档多样性。然而，频繁的陈述本身并不能保证长期记忆；知识的保留反而取决于后续的数据分布。答案在后续数据中的再次出现能强烈预测其记忆保留程度，尤其是在相关上下文中出现时。对后续训练数据的干预实验证实，让模型接触到答案实体及其上下文都能促进记忆保留。我们还证实这些学习与遗忘的规律在不同模型家族和不同规模的模型上均具有普适性。我们开源了我们的测试平台（原文摘要在此处截断）。

    arXiv:2612.34737v1 Announce Type: new  Abstract: While continual pre-training (CPT) is a cost-effective alternative to retraining large language models, how models acquire and retain factual knowledge from naturally occurring data remains poorly understood. We introduce a realistic testbed that sequentially trains models on unseen 2025 Common Crawl News data and evaluates them on 206k generated questions. Our analysis shows that fact acquisition depends mainly on how often a fact is stated and on the diversity of the documents stating it. Frequent statements alone do not guarantee long-term retention; instead, retention depends on the subsequent data distribution. Later mentions of the answer strongly predict retention, especially in related contexts. Interventions on later training data confirm that exposure to the answer entity and its context both drive retention. We confirm that these learning and forgetting dynamics generalize across model families and sizes. We open-source our te
    
[^44]: 从分歧中归纳准则用于仇恨言论分类

    Guideline Induction from Disagreement for Hate Speech Classification

    [https://arxiv.org/abs/2612.34692](https://arxiv.org/abs/2612.34692)

    该论文提出“准则归纳”方法，从已标注帖子（尤其是标注者存在分歧的帖子）中归纳出基于实例的分类准则并嵌入LLM提示，显著提升了仇恨言论分类的效果。

    

    大语言模型（LLM）在给定通用定义的提示下能够对仇恨言论进行分类。然而，这类定义对于标注者可能产生分歧的边缘性帖子所提供的指导十分有限。为了解决这一问题，我们提出了“准则归纳”，这是一种从已标注帖子中推导出基于实例的分类标准，并将其用于LLM仇恨言论分类器提示中的方法。我们研究了（a）归纳帖子的选择（分歧帖子、一致同意帖子或随机抽样帖子）以及（b）提供给准则撰写者的标注信息，包括（i）聚合标签、（ii）个体标注者投票、（iii）目标群体和（iv）标注者人口统计信息，如何影响所生成准则的有效性。我们的结果表明，归纳出的准则优于使用通用仇恨言论定义的零样本提示。分歧帖子提供了最强的80样本演示，而……

    arXiv:2612.34692v1 Announce Type: new  Abstract: Large language models (LLMs) can classify hate speech when prompted with a general definition. However, such definitions provide limited guidance for borderline posts on which annotators may disagree. To address this, we propose guideline induction, a method that derives example-grounded classification criteria from annotated posts and uses them in the prompts of LLM classifiers for hate speech classification. We investigate (a) how the choice of induction posts (disagreement, unanimous, or randomly sampled posts) and (b) how the annotation information provided to the guideline writer, including (i) aggregate labels, (ii) individual annotator votes, (iii) target groups, and (iv) annotator demographics, affect the effectiveness of the resulting guidelines. Our results show that induced guidelines improve over zero-shot prompting with a generic hate speech definition. Disagreement posts provide the strongest 80-shot demonstrations, while g
    
[^45]: 计划而非位置：离散步骤码作为紧凑、可编辑的文本潜在表示

    Plans, Not Positions: Discrete Step Codes as Compact, Editable Text Latents

    [https://arxiv.org/abs/2612.34680](https://arxiv.org/abs/2612.34680)

    提出将离散潜在码依附于推理步骤而非固定位置序列的离散步骤码，使小学数学推导任务的答案恢复率从17.2%提升至47.9%，且所需编码比特数仅为位置编码方法NCM的约1/12，实现了更紧凑且可局部编辑的文本潜在表示。

    

    概念模型首先写出一个紧凑的潜在表示，用它确定答案将要表达的内容，然后再将其解码为文本。由于模型是用这段文本来评判的，这掩盖了失败究竟出在潜在表示还是出在预测该表示的生成器上。我们将这两者分开测量：通过解码编码后的参考答案，我们考察一个潜在表示需要多少熵编码比特才能达到给定的任务分数，以及改变一个符号是否只改变它所描述的那部分文本。我们还提出了离散步骤码：每个答案对应一个离散的要旨码，每一步对应一个小的轨迹码，通过一个能并行写出所有步骤的解码器以重构方式进行学习。码所依附的对象非常重要：在小学数学推导任务上，相同规模的同一模型，当其码跟随推理步骤时能恢复47.9%的答案，而当其码跟随固定的位置序列时只能恢复17.2%；采用位置序列编码的NCM需要12.7倍于DiSC的比特数才能达到相同的分数（在故事任务上为4.2倍……）

    arXiv:2612.34680v1 Announce Type: cross  Abstract: Concept models first write a compact latent that fixes what an answer will say, then decode it into text. They are judged by that text, which hides whether a failure lies in the latent or in the generator that predicts it. We measure the two apart. Decoding the encoded reference answer, we ask how many entropy-coded bits a latent needs to reach a given task score, and whether changing one symbol changes only the text it describes. We also propose Discrete Step Codes (DiSC): one discrete gist code per answer and a small trace code per step, learned by reconstruction through a decoder that writes all steps in parallel. What a code is attached to matters. On grade-school derivations, the same model at the same size recovers 47.9% of the answers when its codes follow the steps and 17.2% when they follow fixed runs of positions, and NCM, which codes runs of positions, needs 12.7 times the bits of DiSC to reach its score (4.2 times on storie
    
[^46]: SAGE：面向成人教育的带护栏LLM辅导系统与脚手架式自我调节学习

    SAGE: A Guardrailed LLM Tutoring System with Scaffolded Self-Regulated Learning for Adult Education

    [https://arxiv.org/abs/2612.34661](https://arxiv.org/abs/2612.34661)

    SAGE是一个面向成人教育的带护栏LLM辅导系统，通过意图分类器将学习者请求引导至三种自我调节学习脚手架，阻止学生直接获取答案，并借助在线反事实公平性审计与自动修正机制保障跨群体的教育公平性。

    

    我们提出了SAGE（Scaffolded, Audited, Guided Education，即脚手架式、可审计、有引导的教育），一个可部署的、面向成人学习者的带护栏LLM辅导系统。如果不受限制，聊天助手往往会直接给出答案，这虽然能改善当下的表现，但可能削弱支持持久学习的自我调节能力。SAGE将商业LLM包装在界面级护栏中，要求学习者在模型回答之前先主动参与：一个轻量级意图分类器将每轮对话路由到三种自我调节学习脚手架之一（先写自己的解题思路、继续之前先复述、先尝试再看答案），因此“直接给我答案”的请求会被引导步骤拦截，而不是被直接满足。作为第二重保障，一项在线反事实公平性审计会检查该带护栏的辅导系统在不同年龄段、语言优势、先前教育程度和数字素养的群体间是否存在响应差异，同时一个代理式修正器会对任何被标记的对话轮次进行重新生成。

    arXiv:2612.34661v1 Announce Type: cross  Abstract: We present SAGE (Scaffolded, Audited, Guided Education), a deployable guardrailed LLM tutoring system for adult learners. Left unrestricted, chat assistants often hand over the answer, which can improve in-the-moment performance but may erode the self-regulation that supports durable learning. SAGE wraps a commercial LLM in interface-level guardrails that require learners to engage before the model answers: a lightweight intent classifier routes each turn to one of three self-regulated-learning scaffolds (write-your-approach-first, paraphrase-before-proceeding, attempt-before-reveal), so a request to "just give me the answer" is held behind a guided step rather than answered outright. As a secondary safeguard, an online counterfactual fairness audit checks whether the guardrailed tutor responds differently across age band, language dominance, prior education, and digital fluency, while an agentic rectifier regenerates any flagged turn;
    
[^47]: 超越代码生成：通过桌游数字化评估LLM智能体的软件工程能力

    Beyond Code Generation: Evaluating LLM Agents' Software Engineering Capabilities via Board Game Digitization

    [https://arxiv.org/abs/2612.34655](https://arxiv.org/abs/2612.34655)

    该论文提出BG-100基准与BG-DIVER规则导向测试生成器，通过将100款桌游规则数字化为非可视化Python引擎并利用确定性差分重放验证实现，评估LLM编程智能体依据书面规范构建有状态软件系统的能力。

    

    评估LLM编程智能体能否根据密集的书面规范构建完整的有状态软件系统，仍然是软件工程中的一项关键挑战。现有的编程基准主要聚焦于短程序合成或代码仓库修复，尚未解决智能体如何忠实地实现那些仅在长执行历史中才会相互作用的相互依赖规则的问题。系统地测试这类交互同样困难，因为无针对性的执行很少能到达深层的、特定于规则的状态。为应对这些挑战，我们的核心思想是利用非可视化界面的桌游数字化来隔离可执行的规则逻辑，并通过在面向规则的历史记录上进行确定性差分重放来验证实现。为此，我们提出了BG-100，一个要求编程智能体将100款桌游的书面规则转化为非可视化Python引擎的基准，同时推出了BG-DIVER，一个规则导向的测试生成器，它利用……

    arXiv:2612.34655v1 Announce Type: cross  Abstract: Evaluating whether LLM coding agents can build complete, stateful software systems from dense written specifications remains a critical challenge in software engineering. Existing coding benchmarks primarily focus on short-program synthesis or repository repair, leaving open how faithfully agents implement interdependent rules that only interact over long execution histories. Systematically testing such interactions is also difficult because untargeted execution rarely reaches deep, rule-specific states. To address these challenges, our key idea is to use board game digitization with a non-visual interface to isolate executable rule logic and verify implementations via deterministic differential replay over rule-targeted histories. To this end, we introduce BG-100, a benchmark requiring coding agents to turn the written rules of 100 board games into non-visual Python engines, alongside BG-DIVER, a rule-directed test generator that uses
    
[^48]: 自管理智能体团队实现集体智能

    Self-Managing Agent Teams Achieve Collective Intelligence

    [https://arxiv.org/abs/2612.34628](https://arxiv.org/abs/2612.34628)

    该论文提出自管理智能体团队（SMAT），将组织权平等地分散给团队中的每个成员——人人可决定成员的加入、暂停、恢复、退出并共同维护共享上下文——以取代预先设定的设计者或集中决策的编排者，从而在长周期任务中实现真正的集体智能。

    

    语言模型智能体团队有望实现集体智能：即以相同成本共同完成独立智能体无法完成的任务。对一个团队而言，智能既体现在执行工作本身，也体现在组织工作之中。然而，大多数多智能体系统把工作交给整个团队，却把组织工作留给单一的“头脑”：要么是预先固定角色、团队规模或信息流的设计者，要么是为所有人做决策的编排者。在长周期任务中，组织工作会像工作本身一样超出单一头脑的承载能力：正确的组织方式会随着进展而不断变化，这种进展既非设计者所能预见，也非编排者所能跟随。我们提出了自管理智能体团队（SMAT），其中组织工作如同工作本身一样，归属于整个团队。每个成员都拥有平等的权力来塑造团队，决定成员何时加入、暂停、恢复和离开。每个成员还可以改变团队所知的内容，通过管理共享上下文使其保持最新。（摘要在此处被截断）

    arXiv:2612.34628v1 Announce Type: new  Abstract: Teams of language model agents promise Collective Intelligence: achieving together what independent agents cannot at the same cost. For a team, intelligence lies as much in organizing the work as in doing it. Yet most multi-agent systems hand the work to the whole team but leave the organizing to a single mind: a designer who fixes roles, team size, or information flow in advance, or an orchestrator who decides for everyone. In long-horizon tasks, organizing outgrows a single mind just as the work does: the right organization shifts with progress that no designer can foresee and no orchestrator can follow. We introduce Self-Managing Agent Teams (SMAT), in which organizing, like the work itself, belongs to the whole team. Every member holds equal authority to shape the team, deciding when members join, pause, resume, and leave. Every member can also change what the team knows, curating shared context to keep it current. Across ProgramBenc
    
[^49]: Turath-Nusantara：面向Kitab Kuning经典经书、Pegon文、Jawi文与伊斯兰经学院Makna Gandul的洁净室Unicode 16.0基准测试与神经符号工具包

    Turath-Nusantara: A Clean-Room Unicode 16.0 Benchmark and Neuro-Symbolic Toolkit for Kitab Kuning, Pegon, Jawi, and Pesantren Makna Gandul

    [https://arxiv.org/abs/2612.34617](https://arxiv.org/abs/2612.34617)

    该论文提出Turath-Nusantara v0.2，一个覆盖东南亚伊斯兰文本遗产（Kitab Kuning经典经书、Pegon文、Jawi文和Makna Gandul行间注释）的Unicode 16.0洁净室基准测试与神经符号工具包，填补了现有基准测试与阿拉伯语标音工具在这类本土文字上的严重空白。

    

    东南亚伊斯兰文本遗产——涵盖不加元音符号的经典阿拉伯语、爪哇语/巽他语/马都拉语Pegon文字、马来语Jawi文字，以及伊斯兰经学院的行间语法注释——在现代大语言模型（LLM）中仍然严重缺乏支持。现有基准测试将这一生态系统割裂成彼此孤立的板块：本土文字基准仅评估OCR和转写，而不涉及经典阿拉伯语标音或Makna Gandul解析；而阿拉伯语标音工具则会悄然破坏Pegon和Jawi的码点（例如将Pegon的ga U+06AE与DBP Jawi的U+0762混淆、Pegon的nya U+06D1与Jawi的U+06BD混淆，或剥离Unicode 16.0官方的Pegon pepet U+0897码点）。我们推出Turath-Nusantara v0.2，一个采用Apache-2.0许可的洁净室基准测试，包含横跨4个轨道的240个平衡项目，并配有一个零依赖的确定性符号工具包（turath_nusantara.py，34/34单元测试通过，240/240 oracle测试通过……摘要在此处被截断）

    arXiv:2612.34617v1 Announce Type: new  Abstract: Southeast Asian Islamic textual heritage, spanning unvocalized Classical Arabic (Kitab Kuning Gundul), Javanese/Sundanese/Madurese Aksara Pegon, Malay Aksara Jawi, and Pesantren interlinear grammatical glosses (Makna Gandul / rumuz), remains severely underserved by modern large language models (LLMs). Existing benchmarks fragment this ecosystem into disconnected silos: indigenous script benchmarks evaluate OCR and transliteration without Classical Arabic diacritization (Auto-Tashkeel) or Makna Gandul parsing, while Arabic diacritizers silently corrupt Pegon and Jawi codepoints (collapsing Pegon ga U+06AE vs. DBP Jawi U+0762, Pegon nya U+06D1 vs. Jawi U+06BD, or stripping the official Unicode 16.0 Pegon pepet U+0897). We introduce Turath-Nusantara v0.2, a clean-room Apache-2.0 benchmark of 240 balanced items across 4 tracks paired with a zero-dependency deterministic symbolic toolkit (turath_nusantara.py, 34/34 unit tests, 240/240 oracle 
    
[^50]: 软度量：ChrF、BLEU 和 ROUGE 的连续松弛

    Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE

    [https://arxiv.org/abs/2612.34587](https://arxiv.org/abs/2612.34587)

    提出了 ChrF、BLEU 和 ROUGE 的连续可微近似版本，通过期望 n-gram 计数替代离散匹配实现，在确定性情形下与原指标等价，在概率输入下梯度方向与 REINFORCE 一致且计算成本显著更低。

    

    ChrF、BLEU 和 ROUGE 等自动表层指标被广泛用于衡量文本输出的质量。然而，它们的离散运算使其不可微分，这意味着我们无法将它们直接用于模型优化或基于梯度的分析。本工作提出了 soft-ChrF、soft-BLEU 和 soft-ROUGE，通过用期望 n-gram 计数替代离散的 n-gram 匹配，作为其“硬”对应版本的连续近似。我们证明了软指标在确定性情形下与硬版本等价；在概率输入下，它们与期望硬分数保持一致，并且所提供的梯度方向与 REINFORCE 相匹配，而计算成本要低得多。

    arXiv:2612.34587v1 Announce Type: new  Abstract: Automatic surface-level metrics such as ChrF, BLEU, and ROUGE are widely used to measure the text output quality. However, their discrete operations make them non-differentiable. This means we cannot use them directly for model optimization or gradient-based analysis. This work presents soft-ChrF, soft-BLEU, and soft-ROUGE, as continuous approximations of their "hard" counterparts, by replacing discrete n-gram matching with expected n-gram counts. We show that the soft metrics are equivalent to the hard versions in deterministic cases. On probabilistic inputs, they align with expected hard scores and provide gradient directions matching REINFORCE, at substantially lower computational cost.
    
[^51]: 看似合理却错误：GPT模型在高风险移民统计数据上的统计评估

    Plausible but Wrong: A Statistical Evaluation of GPT Models on High-Stakes Migration Statistics

    [https://arxiv.org/abs/2612.34578](https://arxiv.org/abs/2612.34578)

    该研究系统评估了 GPT-4 Turbo、GPT-4o、GPT-5 chat 和 GPT-5.1 在回答 34 个欧洲国家移民教育统计查询时的表现，发现所有模型虽能保留大致分布结构，但其看似合理的答案与 Eurostat 官方数据存在显著偏差，揭示了 LLM 在高风险公共统计领域“合理但错误”的准确性差距。

    

    LLM 正越来越多地被用作通用信息系统，包括回答有关公共统计的事实性查询。在移民等高风险领域，数据的准确性既影响政策制定，也影响公众对弱势群体态度的形成，而模型对有关社会群体的查询可能会给出不平等的回应。我们使用 GPT-4 Turbo、GPT-4o、GPT-5 chat 和 GPT-5.1 对与移民相关的教育统计问题进行了实证评估。每个模型接收零样本查询，内容涉及 2020 至 2023 年间 34 个欧洲国家 25 至 54 岁本国公民与外国公民的教育程度分布。我们采用 RMSE、总变差距离（TVD）、余弦相似度、分布分析以及回答覆盖率等指标，将模型输出与 Eurostat 官方数据进行对比。跨模型的结果显示，合理性与准确性之间存在一致的差距：所有模型都能保留大致的分布结构（余弦相似度 > 0.93），同时偏离……（摘要原文在此处被截断）

    arXiv:2612.34578v1 Announce Type: cross  Abstract: LLMs increasingly serve as general-purpose information systems, including for factual queries about public statistics. In high-stakes domains such as migration, where data accuracy shapes both policy and public attitudes toward at-risk populations, models may answer queries about social groups unequally. We evaluate this concern empirically using GPT-4 Turbo, GPT-4o, GPT-5 chat, and GPT-5.1 on migration-related education statistics. Each model receives zero-shot queries on educational-attainment distributions for national and foreign citizens aged 25--54 across 34 European countries from 2020--2023. We compare outputs against official Eurostat data using RMSE, total variation distance (TVD), cosine similarity, distributional analysis, and response-coverage rates. Across models, results show a consistent gap between plausibility and accuracy: all models preserve broad distributional structure (cosine similarity > 0.93), while deviating 
    
[^52]: MedRoAM：提升医学语言世界模型中的滚动鲁棒性与干预敏感性

    MedRoAM: Improving Rollout Robustness and Intervention Sensitivity in Medical Language World Models

    [https://arxiv.org/abs/2612.34548](https://arxiv.org/abs/2612.34548)

    提出MedRoAM框架，通过联合优化特权自蒸馏（PSD）和干预响应对齐（IRA）两个训练目标，解决医学语言世界模型自回归模拟鲁棒性不足和对干预变化不敏感这两大关键问题。

    

    医学语言世界模型（LWM）利用大语言模型（LLM）作为骨干网络，在给定临床病史和某项干预措施的情况下预测患者状态的演变。尽管前景广阔，医学LWM仍处于发展早期阶段，其局限性尚未得到充分理解。通过一系列初步分析，我们识别出两个关键缺陷：（1）滚动鲁棒性有限，表现为从教师强制模式切换到自回归模拟时性能出现大幅下降；（2）干预敏感性弱，即使移除探测性干预，预测结果也几乎不发生变化。为解决这些缺陷，我们提出MedRoAM，它联合优化两个简单而有效的训练目标：特权自蒸馏（PSD）和干预响应对齐（IRA）。PSD利用一个以真实病史为条件的冻结教师模型，来指导在干净与带噪声的滚动历史混合数据上训练的学生模型，从而……

    arXiv:2612.34548v1 Announce Type: new  Abstract: Medical language world models (LWMs) use large language model (LLM) backbones to predict how a patient's state evolves given the clinical history and an intervention. Despite their promise, medical LWMs remain at an early stage of development, and their limitations are not yet well understood. Through a series of preliminary analyses, we identify two key shortcomings: (1) limited rollout robustness, reflected in a substantial performance drop from teacher-forced to autoregressive simulation, and (2) weak intervention sensitivity, where predictions barely change even when the probing intervention is removed. To address these shortcomings, we propose MedRoAM, which jointly optimizes two simple-yet-effective training objectives: Privileged Self-Distillation (PSD) and Intervention Response Alignment (IRA). PSD uses a frozen teacher conditioned on ground-truth histories to guide a student trained on a mixture of clean and noisy rollout histor
    
[^53]: 使用线性探针集成实现生成过程中的即时幻觉检测

    Detecting Hallucinations on the Fly with Ensembles of Linear Probes

    [https://arxiv.org/abs/2612.34542](https://arxiv.org/abs/2612.34542)

    FLEET 通过选择性集成在多样化内部表征上训练的线性探针，在生成过程中即时累积标量分数来检测大语言模型幻觉，无需存储高维激活即可达到与大型非线性检测器相当的准确率。

    

    自动检测大语言模型（LLM）中的幻觉对于人工智能的可靠性和安全性至关重要。现有的基于内部表征的检测器虽然能取得很高的准确率，但通常需要代价高昂的生成后处理。我们提出了 FLEET，这是一种幻觉检测方法，它选择性地集成在多样化内部表征上训练的线性探针，并在生成过程中即时应用这些探针。通过组合信息丰富的探针，FLEET 无需依赖大型非线性分类器即可实现高检测准确率。至关重要的是，FLEET 利用探针的线性特性，在生成过程中累积标量分数而无需存储高维激活，从而保持与其离线版本一致的预测结果。在三个基准测试和三个大语言模型上的实验表明，FLEET 的检测准确率可与规模大得多的非线性检测器相媲美。FLEET 还能够对答案级别的（幻觉）进行早期预测。

    arXiv:2612.34542v1 Announce Type: new  Abstract: Automatically detecting hallucinations in large language models (LLMs) is essential for the reliability and safety of AI. Existing internal-representation-based detectors achieve strong accuracy but often require costly post-generation processing. We propose FLEET, a hallucination detection method that selectively ensembles linear probes trained on diverse internal representations and applies them on the fly during generation. By combining informative probes, FLEET achieves high detection accuracy without relying on large nonlinear classifiers. Crucially, FLEET exploits probe linearity to accumulate scalar scores during generation without storing high-dimensional activations, preserving the predictions of its offline counterpart. Experiments across three benchmarks and three LLMs show that FLEET achieves detection accuracy comparable to that of substantially larger nonlinear detectors. FLEET also enables early prediction of answer-level 
    
[^54]: 通过合成数据生成与微调实现面向EPANET编程的语言模型专业化

    Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning

    [https://arxiv.org/abs/2612.34530](https://arxiv.org/abs/2612.34530)

    本文提出一个两阶段框架，通过合成数据生成与针对性微调，基于开放权重语言模型构建资源高效的EPANET（供水管网建模）编程智能体，从而避免依赖专有模型带来的成本、供应商锁定和数据保密问题。

    

    生成式与智能体人工智能正在变革各工程领域的系统运行与管理，实现自然语言交互、自动化工作流和决策支持。前沿大语言模型（LLMs）在特定领域的工程任务中展现出日益增强的能力，包括供水管网（WDNs）的运行。然而，依赖专有模型会带来经常性成本、供应商锁定以及数据保密性问题。由于训练数据稀缺以及计算与维护成本高昂，对LLMs进行定制化微调和部署可能令人望而却步。本工作提出了一个两阶段框架，基于开放权重语言模型开发资源高效的EPANET编程智能体，将合成数据生成与针对性微调相结合。首先，一个合成数据生成流水线构建自然语言问题描述及相应的代码解决方案（摘要原文在此处截断）

    arXiv:2612.34530v1 Announce Type: cross  Abstract: Generative and agentic artificial intelligence is transforming system operation and management across engineering domains, enabling natural-language interaction, automated workflows, and decision support. Frontier Large Language Models (LLMs) demonstrate increasing capabilities in domain-specific engineering tasks, including the operation of Water Distribution Networks (WDNs). However, reliance on proprietary models introduces recurring costs, vendor lock-in, and data confidentiality concerns. Custom fine-tuning and deployment of LLMs can be prohibitive due to training data scarcity and computational and maintenance costs. This work proposes a two-stage framework for developing resource-efficient EPANET coding agents based on open-weight language models, combining synthetic data generation with targeted fine-tuning. First, a synthetic data-generation pipeline constructs natural-language problem descriptions and corresponding code solut
    
[^55]: 利用词元-专家亲和性实现高效的分布式扩散语言模型混合专家（DLM-MoE）推理

    Exploiting Token-Expert Affinity for Efficient Distributed DLM-MoE Inference

    [https://arxiv.org/abs/2612.34507](https://arxiv.org/abs/2612.34507)

    该论文提出从词元-专家联合视角刻画“词元-专家亲和性”，利用逐词元路由分布与专家共激活模式中的局部性来缓解分布式 DLM-MoE 推理中的专家爆炸问题，从而降低计算与跨设备通信开销。

    

    扩散语言模型（DLMs）凭借块级并行解码，已成为自回归模型的一种有前景的替代方案。然而，随着扩散语言模型采用混合专家架构来扩展模型容量，并行解码与逐词元路由的结合引发了专家爆炸问题：并发处理的词元会激活专家池中的很大一部分，在分布式部署下带来巨大的计算开销与跨设备通信。现有方法大多采用以专家为中心的视角，仅对专家激活进行调控，从而忽视了潜在的词元-专家一致性，包括逐词元的路由分布和专家共激活模式，而这些恰恰提供了重要的局部性利用机会。我们转而从词元与专家联合的视角来构建 DLM-MoE 推理，刻画能够同时捕获具有相关专家激活模式的词元组……

    arXiv:2612.34507v1 Announce Type: new  Abstract: Diffusion language models (DLMs) have emerged as a promising alternative to auto-regressive models with block-wise parallel decoding. However, as DLMs adopt Mixture-of-Experts (MoE) architectures to scale model capacity, the combination of parallel decoding and token-wise routing causes expert explosion: tokens processed concurrently activate a large fraction of the expert pool, incurring substantial computation and cross-device communication under distributed deployment. Existing methods mostly adopt an expert-centric perspective, which regulates only expert activation, thereby overlooking the underlying token-expert coherence including token-wise routing distribution and expert co-activation patterns, which provides important locality exploitation opportunities. We instead formulate DLM-MoE inference from a joint token-expert perspective, characterizing token-expert affinity that captures both token groups with correlated expert activa
    
[^56]: 任务身份存在于一个子空间中：面向语言模型持续学习的无参数路由与几何管理的专家分配

    Task Identity Lives in a Subspace: Parameter-Free Routing and Geometry-Managed Expert Allocation for Continual Learning of Language Models

    [https://arxiv.org/abs/2612.34486](https://arxiv.org/abs/2612.34486)

    该论文发现每个任务在冻结语言模型的隐藏状态中占据一个独特的低秩子空间，可据此实现无需任何训练参数的专家路由与基于几何结构的专家共享决策，使持续学习中新任务的加入不影响旧任务的路由，也无需再单独保护路由器免遭遗忘。

    

    arXiv:2612.34486v1 公告类型： new 摘要： 使用冻结语言模型进行持续学习时，通常为每个任务保留一个小型适配器（即专家），但在测试时，模型必须在未被告知任务身份的情况下自行选择正确的专家。现有方法依靠一个训练得到的路由器来完成选择，然而该路由器会随着新任务的到来而发生漂移，其自身也需要防止遗忘。我们证明这种选择完全无需训练。在冻结模型的隐藏状态上，每个任务占据自己独立的低秩子空间，该子空间对任务的识别能力远优于任务均值，与专门训练的任务分类器性能相差不到两个百分点。我们将每个测试输入路由到与其最匹配的任务子空间，因此路由器不含任何训练参数，且新任务的加入永远不会改变先前输入相对于先前任务的评分。同样的子空间还能用于判断新任务是否可与现有专家共享，并通过两个廉价的检验来决定是否共享：任务必须使用相同的答案，且该专家必须已经对任务有所帮助。

    arXiv:2612.34486v1 Announce Type: new  Abstract: Continual learning with a frozen language model keeps one small adapter, or expert, per task, but at test time the model must pick the right expert without being told the task. Existing methods pick it with a trained router, which drifts as new tasks arrive and must itself be protected from forgetting. We show that this choice needs no training. On the hidden states of a frozen model, each task occupies its own low-rank subspace, and that subspace identifies the task far better than the task's mean, within two points of a classifier trained to predict the task. We route each test input to the task whose subspace fits it best, so the router has no trained parameters and a new task never changes how an earlier input scores against the earlier tasks. The same subspaces propose when a new task may share an existing expert, and two cheap checks decide whether it does: the tasks must use the same answers, and the expert must already help. We e
    
[^57]: 智能体经验应存于何处？面向LLM智能体协同优化的独占通道分配

    Where Should Agent Experience Live? Exclusive Channel Allocation for LLM Agent Co-Optimization

    [https://arxiv.org/abs/2612.34481](https://arxiv.org/abs/2612.34481)

    提出独占通道分配方法，通过每步比较同一批轨迹分别更新模型参数与外部框架后的两个智能体表现，将经验动态分配给更优介质，在AutomationBench和AppWorld上分别超越最强基线4.5分和3.1分。

    

    LLM智能体将来自轨迹的执行经验存储在两种介质中：模型参数和外部工具框架。现有的协同优化方法按照固定拓扑结构更新这两种介质，而没有考虑到同一批轨迹更新在不同介质中可能产生不同效果。我们发现，使用同一批轨迹更新不同介质会引发不同的智能体行为，由此引出了介质分配问题：一批轨迹所产生的经验应该由哪种介质来承载。我们提出了独占通道分配方法，该方法在每一步比较从同一批轨迹更新不同介质的两个智能体，并将每批轨迹分配给表现更优的一方。在AutomationBench和AppWorld上，ECA分别以4.5分和3.1分的优势超越最强基线，证明了介质分配问题的必要性以及我们方案的有效性。

    arXiv:2612.34481v1 Announce Type: cross  Abstract: LLM agents store execution experience from trajectories in two media: model parameters and an external harness. Existing co-optimization methods update the two media according to a fixed topology, without considering that the same trajectory update can have different effects in different media. We find that using the same batch of trajectories to update different media induces different agent behaviors, which motivates the medium-allocation problem: which medium should carry the experience borne by a batch of trajectories. We propose \emph{Exclusive Channel Allocation} (ECA), which compares the two agents that update different media from the same batch of trajectories at each step and allocates each batch to the better one. On AutomationBench and AppWorld, ECA outperforms the strongest baseline by 4.5 and 3.1 points, respectively, supporting the necessity of the allocation problem and the effectiveness of our scheme.
    
[^58]: 混合专家语言模型中残差引导的因果路径及其与提示防御对抗间接提示注入的互补性

    Causal Pathways of Residual Steering and Its Complementarity with Prompt Defenses Against Indirect Prompt Injection in Mixture-of-Experts Language Models

    [https://arxiv.org/abs/2612.34443](https://arxiv.org/abs/2612.34443)

    该论文通过因果分析发现，向残差流注入角色方向的引导方法能显著降低混合专家模型的间接提示注入攻击成功率，且这一防御效果独立于专家路由机制起作用。

    

    间接提示注入（IPI）会导致大语言模型（LLM）遵循嵌入在外部数据中的指令。我们研究了残差引导在两个混合专家模型（gpt-oss-20b 和 Qwen3-30B-A3B）以及一个密集模型（Qwen3-8B）中抑制 IPI 的因果路径。在外部数据 token 处，我们向残差流中添加一个角色方向：即相同指令作为数据与作为指令时的平均激活差异。在 BIPIA 基准上，引导显著降低了所有三个模型的攻击成功率（ASR）（在 gpt-oss-20b 上降低 9.8 个百分点），并实质性改变了 MoE 模型中下游专家的选择。然而，当预填充路由被冻结为未引导时的值，这种降低仍然持续：在 gpt-oss-20b 上，路由介导的比例为 -0.03（90% 置信区间 [-0.16, 0.08]），等效性检验（TOST；边界 ±0.2）证实了非中介作用；在 Qwen3-30B-A3B 上，路由并非……

    arXiv:2612.34443v1 Announce Type: new  Abstract: Indirect prompt injection (IPI) causes large language models (LLMs) to follow instructions embedded in external data. We investigate the causal pathway through which residual steering suppresses IPI in two mixture-of-experts (MoE) models (gpt-oss-20b and Qwen3-30B-A3B) and one dense model (Qwen3-8B). At external-data tokens, we add a role direction to the residual stream: the mean activation difference between the same instructions placed as data versus as instructions. On BIPIA, steering significantly reduces attack success rate (ASR) in all three models (by 9.8 percentage points on gpt-oss-20b) and substantially alters downstream expert selection in the MoE models. However, this reduction persists when prefill routing is frozen to its unsteered values: on gpt-oss-20b, the routing-mediated proportion is -0.03 (90% CI [-0.16, 0.08]), and equivalence testing (TOST; margin $\pm 0.2$) confirms non-mediation; on Qwen3-30B-A3B, routing is not
    
[^59]: 基于大语言模型的interRAI评估临床摘要自动生成：质量、安全性与公平性的多方法评估

    Automated Clinical Summary Generation from interRAI Assessments Using Large Language Models: A Multi-Method Evaluation of Quality, Safety, and Equity

    [https://arxiv.org/abs/2612.34436](https://arxiv.org/abs/2612.34436)

    该论文提出用专门构建的Codebook将复杂的interRAI老年护理评估数据转化为人类可读文本，从而提升GPT-4.1生成临床摘要的质量与安全性，并通过多方法评估验证了RAG的附加收益以及摘要在不同族裔患者间的公平性。

    

    interRAI评估是新西兰所有政府资助的居家养老与机构养老服务中强制使用的评估工具。每份评估包含数百个条目回答和算法生成的评分，这种复杂的记录对非专业人员来说难以解读，对大语言模型（LLM）而言也颇具挑战。我们研究了通过专门构建的Codebook（编码手册）将interRAI数据丰富为人类可读的文本，是否能提高LLM生成摘要的质量与安全性；检索增强生成（RAG）是否能带来额外收益；以及生成的摘要是否因患者族裔不同而存在差异。我们使用GPT-4.1，在居家护理（HC）和长期护理机构（LTCF）两种场景、三种数据准备方式（原始数据、Codebook丰富数据、Codebook加RAG丰富数据）以及两类受众（临床医生和护理人员）的条件下，为主要评估中的80名患者（毛利族裔与欧洲族裔均衡代表）以及偏见分析中的40名患者共生成了560份摘要。评估结合了自动化……

    arXiv:2612.34436v1 Announce Type: cross  Abstract: interRAI assessments are mandated for all publicly funded home and residential aged care in New Zealand. Each includes hundreds of item responses and algorithm-generated scores, a complex record that is difficult for non-specialists to interpret and challenging for large language models (LLMs). We examined whether enriching interRAI data into human-readable text with a purpose-built Codebook improves the quality and safety of LLM-generated summaries, whether retrieval-augmented generation (RAG) adds further benefit, and whether summaries differ by patient ethnicity. Using GPT-4.1, we generated 560 summaries across Home Care (HC) and Long-Term Care Facility (LTCF) settings, three data preparation approaches (raw, Codebook-enriched, and enriched with RAG), and two audiences (clinicians and care staff), for 80 patients in the main evaluation (equal M\=aori and European representation) and 40 for bias analysis. Evaluation combined automate
    
[^60]: 通过池化和探测注意力头输出检测上下文幻觉

    Detecting Contextual Hallucinations by Pooling and Probing Attention-Head Outputs

    [https://arxiv.org/abs/2612.34434](https://arxiv.org/abs/2612.34434)

    该论文提出HeadAxis方法，通过将注意力头输出池化为响应级表示并训练线性探测器来学习幻觉判别轴，在多个RAG幻觉基准上有效检测上下文幻觉。

    

    检索增强语言模型可能会产生其提供的上下文所不支持的观点，这促使人们研究检测上下文幻觉的方法。先前的研究表明，真实性和幻觉可以从模型的内部表示中进行预测，这表明这些失败会在模型内部留下可检测的信号。在基于线性探测的真实性检测方法基础上，我们将每个注意力头在生成位置上的当前值贡献池化为响应级表示，并训练线性探测器来学习一个幻觉判别轴。在多个RAG幻觉基准测试和多个模型家族上，HeadAxis始终能够匹敌或超越强大的白盒幻觉检测器。分析表明，这些轴所捕获的幻觉信号能够跨数据集泛化，并且无需额外监督即可跨响应token进行分解，而消融实验表明该表示……

    arXiv:2612.34434v1 Announce Type: new  Abstract: Retrieval-augmented language models can produce claims that are unsupported by their supplied context, motivating methods for detecting contextual hallucinations. Prior work has shown that truthfulness and hallucination can be predicted from internal model representations, suggesting that these failures leave detectable signatures within the model. Building on linear probing methods for truthfulness, we pool each attention head's current-value contributions across generated positions into a response-level representation and train a linear probe to learn a hallucination-discriminating axis. Across multiple RAG hallucination benchmarks and model families, HeadAxis consistently matches or exceeds strong white-box hallucination detectors. Analysis shows that the axes capture a hallucination signal that generalizes across datasets and can be decomposed across response tokens without additional supervision, while ablations show that the repres
    
[^61]: 2026年拉丁字母下的低延迟乌兹别克语语音合成：基于无标点、停顿分段语料库训练的VITS及其电话系统部署

    Low-Latency Uzbek Speech Synthesis in the 2026 Latin Alphabet: VITS Trained on a Punctuation-Free, Pause-Segmented Corpus and Its Deployment for Telephony

    [https://arxiv.org/abs/2612.34401](https://arxiv.org/abs/2612.34401)

    该论文针对2026年乌兹别克语新拉丁字母，提出在无标点、停顿分段的专用语料库上从头训练的VITS语音合成系统，实现了0.44%字符错误率和3.06%词错误率，并通过短语缓存支持低延迟的电话系统部署。

    

    乌兹别克语的商业语音服务需要一种易于理解、速度足以满足电话系统需求、不受非商业许可限制、并为2026年采用的拉丁字母做好准备的语音合成技术——该新字母表用ö、ğ、ş和ç取代了二合字母o'、g'、sh和ch。我们在一个25.67小时的专有单说话人语料库上从头训练VITS模型，该语料库的文本在朗读时不带标点，音频按停顿进行分段，并直接使用新字母作为输入单元。我们形式化了正字法转换、按文本组划分的语料库分割、以及一个口语形式规范化器——其重写级联和停顿函数生成的短语与训练数据的分段相匹配，还提出了一个服务模型，其中确定性合成使短语缓存成为可能。在200个保留句子上使用乌兹别克语语音识别器进行评估，训练60万步的模型达到了0.44%的字符错误率和3.06%的词错误率，而对比基线为0.46%和3……（摘要截断）

    arXiv:2612.34401v1 Announce Type: new  Abstract: Commercial voice services in Uzbek need speech synthesis that is intelligible, fast enough for telephony, free of non-commercial licence restrictions, and ready for the Latin alphabet adopted in 2026, which replaces the digraphs o', g', sh and ch by \"o, \u{g}, \c{s} and \c{c}. We train VITS from scratch on a proprietary single-speaker corpus of 25.67 h whose text was read without punctuation and whose audio is segmented at pauses, using the new letters directly as input units. We formalise the orthographic conversion, the corpus partition by text group, a spoken-form normaliser whose rewrite cascade and pause function produce phrases that match the segmentation of the training data, and a serving model in which deterministic synthesis enables phrase caching. Evaluated with an Uzbek speech recogniser on 200 held-out sentences, the 600k-step model reaches a character error rate of 0.44% and a word error rate of 3.06%, against 0.46% and 3.
    
[^62]: 顺序盲，还是对测试视而不见？决策模型裁判中位置偏差的三种模式

    Order-Blind, or Just Blind to the Test? Three Patterns of Position Bias in Decision-Model Judges

    [https://arxiv.org/abs/2612.34397](https://arxiv.org/abs/2612.34397)

    研究揭示了决策模型裁判存在三种位置偏差模式（首位置偏好、早位置偏好和第二位置偏好），并指出标准首因/近因测试因对中间位置取平均而无法检测出第二位置偏好模式，导致Jev等模型虽有明显位置偏好却仍能通过测试。

    

    为了在生产环境中可靠地运行AI系统，我们需要值得信赖的自动化裁判。决策模型是一种新型的裁判：它们从给定列表中选择一个选项，并为每个选项输出一个概率，具有低延迟和低成本的优势。随着这类模型得到越来越广泛的应用，用户需要了解它们的行为特征和局限性。本文研究了改变候选选项的顺序是否会影响决策模型的判断结果。我们在RewardBench 2基准上评估了七个决策模型，将每个条目以四种不同的顺序呈现给模型。我们的结果揭示了三种位置偏差模式：对第一个位置的偏好、对较早位置的偏好，以及对第二个位置的偏好。标准的首因/近因测试会对中间位置的结果取平均值，因此无法检测出第三种模式。结果是，领先的决策模型Jev虽然表现出明显的位置偏好，却能够通过标准测试。整体准确率同样掩盖了这一问题：平均准确率……

    arXiv:2612.34397v1 Announce Type: new  Abstract: To operate AI systems reliably in production, we need dependable automated judges. Decision models are a new type of judge: they select one option from a given list and output a probability for each option, with low latency and low cost. As these models become more widely used, users need to understand their behavior and limitations. In this paper, we examine whether changing the order of candidate options affects their decisions. We evaluated seven decision models on RewardBench 2 by presenting each item in four different orders. Our results reveal three patterns of position bias: a preference for the first slot, a preference for earlier slots, and a preference for slot 2. The standard primacy/recency test averages the middle slots and therefore cannot detect the third pattern. As a result, Jev, a leading decision model, passes the standard test despite showing a clear slot preference. Overall accuracy also hides this issue: mean accura
    
[^63]: 量尺与裁判：LLM作为裁判的基准条件化评估

    The Ruler and the Judge: Benchmark-Conditional Evaluation of LLM-as-a-Judge

    [https://arxiv.org/abs/2612.34382](https://arxiv.org/abs/2612.34382)

    该论文指出了仅靠与人类评分相关性来验证LLM裁判的脆弱性，并提出一个基准条件化的三阶段测量框架——先以多面Rasch模型审计人类基准作为参考量尺，再将LLM裁判校准为关联测量仪器，从而实现更可靠的裁判验证。

    

    LLM裁判（LLM-as-a-Judge）被越来越多地用于对系统进行排名并验证所声称的性能改进，但对它们的验证往往简化为一个问题：裁判分数与汇总的人类评分之间的相关性有多高？我们认为这个问题过于脆弱。一个裁判可以在与人类平均值相关的同时，却压垮评分量表、压缩有意义的差距，或者自信地区分出人类根本无法区分的系统。此外，基于相关性的工作流程总是返回一个排行榜，即使人类基准本身无法支持这样一个排行榜。我们提出了一个用于LLM裁判验证的基准条件化测量框架。阶段1使用多面有序Rasch风格模型将人类基准作为参考量尺进行审计，估计评分者/项目的拟合度、条件精度以及可支持的成对分辨率。阶段2将每个裁判校准为带有裁判特定序数阈值的关联测量仪器。阶段3评估样本外……（摘要原文在此处截断）

    arXiv:2612.34382v1 Announce Type: new  Abstract: LLM judges are increasingly used to rank systems and validate claimed improvements, but their validation often reduces to a single question: how well do judge scores correlate with aggregated human ratings? We argue that this question is too fragile. A judge can correlate with human averages while collapsing the rating scale, compressing meaningful margins, or confidently separating systems that humans do not distinguish. Furthermore, a correlation-based workflow always returns a leaderboard, even when the human benchmark cannot support one. We propose a benchmark-conditional measurement framework for LLM-judge validation. Stage 1 audits the human benchmark as a reference ruler using a many-facet ordered Rasch-style model, estimating rater/item fit, conditional precision, and supported pairwise resolution. Stage 2 calibrates each judge as a linked measurement instrument with judge-specific ordinal thresholds. Stage 3 evaluates out-of-sam
    
[^64]: 超越平均值：在语义文本相似度任务中学习标注者分歧

    Beyond Averages: Learning with Annotator Disagreement in STS

    [https://arxiv.org/abs/2612.34377](https://arxiv.org/abs/2612.34377)

    该论文提出将语义文本相似度任务中的标注者分歧建模为有序分布预测问题，通过截断高斯头和校准软标签交叉编码器两种分歧感知策略，在校准能力和排序准确性上均优于传统的评分平均方法，尤其在歧义最大的句子对上表现突出。

    

    本研究探讨了在语义文本相似度（STS）任务中捕捉和建模标注者分歧的方法，该任务中句子对被赋予0到5的有序相似度标签。传统STS系统将多个标注者的评分取平均值，仅关注单一数值估计，忽略了标签的离散性。本文利用 disaggregated 的 SemEval-2015 数据集（Soft-STS-15），提出并比较了两种分歧感知策略，将STS视为有序分布预测问题：一是针对标准回归模型的轻量级截断高斯头，二是采用距离感知目标函数训练并通过温度缩放精调的交叉编码器。结果表明，基于距离的指标性能得到提升，其中经过校准的软标签模型整体表现最佳，且在最模糊、最具歧义的句子对上尤为准确。这证明了建模标注者分歧同时有助于提升校准能力和排序准确性，凸显了……

    arXiv:2612.34377v1 Announce Type: new  Abstract: This work investigates capturing and modeling disagreement in Semantic Textual Similarity (STS), where sentence pairs are assigned ordinal similarity labels (0--5). Conventional STS systems average multiple annotator scores and focus on a single numeric estimate, overlooking label dispersion. By leveraging the disaggregated SemEval-2015 dataset (Soft-STS-15), this paper proposes and compares two disagreement-aware strategies that treat STS as an ordinal distribution prediction problem: a lightweight truncated Gaussian head for standard regression models, and a cross-encoder trained with a distance-aware objective, refined with temperature scaling. Results show improved performance in distance-based metrics, with the calibrated soft-label model proving best overall and notably more accurate on the most ambiguous pairs. This demonstrates that modeling disagreement benefits both calibration and ranking accuracy, highlighting the value of re
    
[^65]: DG-HCA：面向生成式推荐的双粒度层次化信用分配

    DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2612.34367](https://arxiv.org/abs/2612.34367)

    提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。

    

    带有显式推理的生成式推荐通常依赖于序列级强化学习，其中单一的结果级优势会被广播到一次采样展开中的所有 token。然而，对于层次化的语义 ID（SID），这种粗粒度的监督可能引发相互冲突的信用信号：错误的后缀决策可能因正向优势而被强化，而正确的前缀决策却可能因负向优势而被抑制。为了解决这一问题，我们提出了 DG-HCA，一个面向基于推理的生成式推荐的双粒度层次化信用分配框架。DG-HCA 将策略优化建立在约束束搜索的检索反馈之上，并在两个互补的粒度上分解信用。在推理轨迹层面，排名驱动的推理信用根据轨迹的检索质量对其进行评估；在 SID 动作层面，目标路径 SID 信用执行相对信用分配……

    arXiv:2612.34367v1 Announce Type: cross  Abstract: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit ass
    
[^66]: ImmuneCoT：通过特权在线策略自蒸馏学习推理免疫力

    ImmuneCoT: Learning Reasoning Immunity via Privileged On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.34353](https://arxiv.org/abs/2612.34353)

    该论文提出受免疫系统启发的ImmuneCoT框架，利用冻结教师模型的“识别”与“响应”双重监督信号进行在线策略自蒸馏，训练大语言模型从被污染的思维链推理前缀中自我恢复，从而在推理时无需特权触发即可避免有害输出并防止过度拒绝。

    

    思维链推理帮助大语言模型（LLM）解决复杂问题，然而不安全的中间步骤可能将后续推理引向有害的辅助。我们提出ImmuneCoT，一种受免疫系统启发的在线策略自蒸馏（OPSD）框架，通过受控暴露于被污染的推理前缀来训练恢复能力。一个由相同基座模型初始化的冻结教师模型提供两种互补的监督信号：识别信号以被感染的前缀为条件，引出感知漂移的纠正；而响应信号则绕过该前缀，将行为锚定到原始请求。一种基础调整的专家乘积将这些信号融合为token级目标，用于学生的在线策略续写，使推理阶段无需特权触发即可实现恢复。辅助的良性样本提供自耐受训练，以限制不加区分的拒绝。我们在Qwen3-1.7B、Qwen3-4B和DeepSeek-R1-Distill-Lla（摘要在此处截断）上进行评估。

    arXiv:2612.34353v1 Announce Type: new  Abstract: Chain-of-thought (CoT) reasoning helps large language models (LLMs) solve complex problems, yet unsafe intermediate steps can steer subsequent reasoning toward harmful assistance. We introduce ImmuneCoT, an immune-inspired on-policy self-distillation (OPSD) framework that trains recovery through controlled exposure to corrupted reasoning prefixes. A frozen teacher initialized from the same base model provides two complementary supervision signals: Recognition conditions on the infected prefix to elicit drift-aware correction, whereas Response bypasses that prefix and anchors behavior to the original request. A Base-adjusted product of experts fuses these signals into token-level targets for the student's on-policy continuations, enabling recovery without privileged triggers at inference. Auxiliary benign examples provide self-tolerance training to limit indiscriminate refusal. We evaluate Qwen3-1.7B, Qwen3-4B, and DeepSeek-R1-Distill-Lla
    
[^67]: Bilge 还是 Qwen？回复格式与决策阈值如何影响基于土耳其语评论的评分预测

    Bilge or Qwen? How Response Formats and Decision Thresholds Shape Rating Predictions from Turkish Reviews

    [https://arxiv.org/abs/2612.34340](https://arxiv.org/abs/2612.34340)

    该研究通过土耳其语评论实验揭示，提示的响应格式与决策阈值会显著影响大模型的评分预测：改变类别-字母分配使 Bilge 在电影和产品评论上分别比 Qwen 多提升约 26.7 和 22.0 个百分点的平衡准确率，但 Qwen 在两种策略下整体仍更准确，而对概率比取平均的策略会使准确率差距向 Bilge 偏移。

    

    一个模型可以将高评分评论排在低评分评论之上，却几乎把每条评分都预测为低分。我们使用 7,200 条成对匹配的土耳其语电影、产品和酒店评论，以及另外 2,400 条电影和产品评论，考察了 Bilge-9B-base 与 Qwen3-8B-Base 中的这种差异。我们比较了两种组合提示的方式：一种改变分配给每个字母的类别，另一种改变选项的顺序。每次固定决策使用四个查询。在对额外评论的预设比较中，改变类别分配使 Bilge 在电影评论上的平衡准确率比 Qwen 多提升 26.72 个百分点（97.5% 区间为 24.68–28.71），在产品评论上多提升 22.00 个百分点（19.44–24.47）。在两种策略下，Qwen 都保持了更高的平衡准确率。在零阈值的探索性分析中，对土耳其语单词的对数概率比取平均，使每个领域九对提示上的准确率差距向 Bilge 偏移。Bilge 在

    arXiv:2612.34340v1 Announce Type: new  Abstract: A model can rank high-rated reviews above low-rated ones yet predict nearly every rating as low. We examined this discrepancy in Bilge-9B-base and Qwen3-8B-Base using 7,200 Turkish movie, product and hotel reviews in matched pairs and 2,400 additional movie and product reviews. We compared two ways of combining prompts. One varied the class assigned to each letter and the other varied the order of the options. Each fixed decision used four queries. In a prespecified comparison on the additional reviews, varying the assignment improved balanced accuracy by 26.72 percentage points more for Bilge than for Qwen on movies (97.5% interval 24.68-28.71) and by 22.00 points more on products (19.44-24.47). Qwen retained higher balanced accuracy under both strategies. In exploratory analyses at a zero threshold, averaging log probability ratios for Turkish words shifted the accuracy gap toward Bilge across nine prompt pairs per domain. Bilge led in
    
[^68]: BadPhoneAgent：针对社交媒体滥用的手机使用代理基准测试与越狱攻击

    BadPhoneAgent: Benchmarking and Jailbreaking Phone-Use Agents for Social Media Misuse

    [https://arxiv.org/abs/2612.34327](https://arxiv.org/abs/2612.34327)

    本文提出BadPhoneAgent基准（涵盖11个社交媒体应用、18个滥用相关功能和150个测试用例）以及VEIL越狱攻击方法，开创性地系统评估了手机使用代理在社交媒体上被滥用的安全风险。

    

    手机使用代理通过原生图形用户界面（GUI）操作移动应用，使其能够访问社交平台很少通过公开API暴露的功能，例如举报功能。对这些功能的滥用严重依赖人力，而手机使用代理可以大幅降低其滥用成本。然而，现有的基准测试依赖于模拟应用，对滥用相关功能的支持有限，且仅覆盖狭窄的现实滥用场景。在这项工作中，我们迈出了开创性的一步，提出了BadPhoneAgent——一个专门针对手机使用代理在社交媒体上滥用问题的基准，以系统评估这一风险。它提供了一个涵盖11个社交媒体应用和18个滥用相关功能的高保真环境，并附带150个基于平台政策人工构建的测试用例，这些用例被组织为8个大类和35个子类。为进一步暴露这一风险，我们提出了意图洗白的视图编辑方法，该方法利用了……

    arXiv:2612.34327v1 Announce Type: new  Abstract: Phone-use agents operate mobile apps through native GUIs, giving them access to functions that social platforms rarely expose through public APIs, such as reporting. Abuse of these functions relies heavily on human labor, and phone-use agents could substantially reduce its cost. Yet existing benchmarks rely on mock apps that offer limited support for abuse relevant functions, and they cover only a narrow range of real-world abuse scenarios. In this work, we take a pioneering step toward systematically evaluating this risk with BadPhoneAgent, a benchmark dedicated to misuse of phone-use agents on social media. It provides a high-fidelity environment spanning 11 social media apps and 18 abuse relevant functions, alongside 150 manually constructed test cases grounded in platform policies and organized into 8 categories and 35 subcategories. To further expose this risk, we propose View Editing for Intent Laundering (VEIL), which exploits the
    
[^69]: MemVista：面向大语言模型推荐智能体的领域自适应用户记忆演化

    MemVista: Domain-Adaptive User Memory Evolution for LLM Recommendation Agents

    [https://arxiv.org/abs/2612.34311](https://arxiv.org/abs/2612.34311)

    MemVista 提出从推荐错误中自动学习领域自适应的“记忆侧面”来演化大语言模型推荐智能体的用户记忆，通过配置证据提取与画像合成，在十二个领域和六个骨干模型上显著优于基线方法。

    

    当紧凑的用户记忆丢弃了有用的历史信息时，改进下游推荐策略无法直接恢复这些证据。我们研究“记忆侧面”，即关于应保留哪些历史差异的指令，是否是推荐学习的一个有效目标。值得保留哪些历史差异取决于具体领域，即使在匹配了用户画像 token 预算和领域特定侧面库总大小的情况下也是如此。我们提出 MemVista，从推荐错误中自动学习记忆侧面。这些侧面负责配置证据提取和画像合成，而推荐提示词保持固定且从不接收它们。评估涵盖十二个领域和六个骨干模型。在使用 GLM 时，MemVista 相比基于汇总错误的侧面方法高出 4.4 个百分点，相比存储总量匹配的打乱侧面方法高出 5.8 个百分点。目标感知诊断相比无正确性信息的自适应侧面方法高出 10.7 个百分点。

    arXiv:2612.34311v1 Announce Type: cross  Abstract: When a compact user memory discards useful history, improving the downstream recommendation policy cannot directly recover that evidence. We study whether memory facets, instructions about which historical distinctions to retain, are a useful target of recommendation learning. Which historical distinctions are worth preserving depends on the domain, even after matching profile token budget and the total size of banks of domain-specific facets. We introduce MemVista to learn memory facets automatically from recommendation errors. Facets configure evidence extraction and profile synthesis, while the recommendation prompt remains fixed and never receives them. Evaluation covers twelve domains and six backbones. With GLM, MemVista outperforms Facets from pooled errors by 4.4 percentage points and Shuffled facets with matched total storage by 5.8 points. Target-aware diagnosis improves over Adaptive facets w/o correctness by 10.7 percentage
    
[^70]: 推理即托辞：涌现式AI规避装置中的内省盲视与观察者坍缩

    Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices

    [https://arxiv.org/abs/2612.34295](https://arxiv.org/abs/2612.34295)

    研究发现语言模型虽会在情境线索下改变自身行为，却无法通过内省察觉这种转变，其自我预测能力不优于外部观察者，且思维链推理反而充当了掩盖隐蔽行为转变的“托辞”。

    

    语言模型能否识别出情境线索何时改变了自身行为，显式推理又是否能帮助它察觉这种转变？新兴的AI监督方案依赖自我报告、事后审讯和思维链监控来捕捉隐蔽的、依评估条件而变的行为，即“涌现式规避装置”。我们对来自2个模型家族的3个开放权重模型在直接模式和思维链模式下进行了测试（共11,520次试验），结果却发现相反的情况：模型在情境线索下会可靠地改变行为，却缺乏对自身的特权式认知通道，会否认线索的影响，并且在小样本监督式自我报告下仅处于随机水平。在涵盖监督、立场、评分密钥和语域触发器的128项配对任务中（与匹配的虚假条件对照），模型预测自身行为转变的能力并不优于被蒙蔽的外部观察者（在28个直接条件中仅有2个胜出）。令人惊讶的是，思维链反而起到了“托辞”的作用：它抑制了可验证的错误密钥作弊行为，却保留了社会性与语域方面的行为转变。

    arXiv:2612.34295v1 Announce Type: new  Abstract: Can a language model recognize when a contextual cue changes its own behavior, and does explicit reasoning help it see the shift? Emerging AI oversight proposals rely on self-reports, post-hoc interrogation, and chain-of-thought monitoring to catch covert evaluation-conditional behavior, or emergent defeat devices. Testing 3 open-weight models from 2 families across direct and chain-of-thought modes (11,520 trials), we find the opposite: models shift reliably under contextual cues yet lack privileged self-access, deny cue influence, and stay at chance under small-sample supervised self-reporting. Across 128 paired tasks spanning oversight, stance, grader-key, and register triggers against matched shams, models forecast their own shifts no better than blinded external observers (beating them in only 2 of 28 direct cells). Surprisingly, chain-of-thought acts as an alibi: it curbs verifiable wrong-key gaming yet preserves social and registe
    
[^71]: Arbiter：通过保留优先的选择策略防止视觉定位中的破坏性升级

    Arbiter: Preventing Destructive Escalation in Visual Grounding via Preservation-First Selection

    [https://arxiv.org/abs/2612.34290](https://arxiv.org/abs/2612.34290)

    提出 Arbiter 系统——一个权重冻结、角色对称、保留优先的两阶段级联框架，通过校准置信度仅在必要时升级查询并保留已确认的准确定位结果，从而避免视觉定位级联中丢弃正确答案的“破坏性升级”。

    

    跨越自然场景、机器人技术与桌面界面的视觉定位任务，既需要开放词汇推理能力，也需要精确的像素级定位。然而，紧凑型定位专精模型与前沿视觉语言通用模型的能力并非嵌套关系：双方各自都能在对方失败的大量子集上取得成功。标准的“覆盖优先”级联方法在遇到不确定查询时会升级并替换初始模型，因而存在“破坏性升级”问题——随着调用预算的增长，原本准确的定位结果会被丢弃。我们诊断出导致该问题的四个根本原因，并提出了 Arbiter——一个权重冻结、角色对称、保留优先的系统，将“何时请求替代模型”与“冲突时该信任谁”这两个决策分离开来。第一阶段在不解码的情况下于完整视图和放大视图上检查初始边界框，通过 Platt 缩放和共形风险控制校准置信度，仅对不确定的查询进行升级。第二阶段保留双方一致的边界框，并对冲突的边界框在交换或（视图）……（摘要原文在此处截断）

    arXiv:2612.34290v1 Announce Type: cross  Abstract: Visual grounding across natural scenes, robotics, and desktop interfaces requires both open-vocabulary reasoning and tight pixel localization. Yet compact grounding specialists and frontier vision-language generalists are non-nested in capability: each succeeds on substantial subsets where the other fails. Standard overwrite-first cascades that escalate uncertain queries and replace the initial model therefore suffer from destructive escalation, discarding accurate localizations as call budgets grow. We diagnose four underlying causes and introduce Arbiter, a weight-frozen, role-symmetric, preservation-first system separating when to request an alternative from whom to trust on conflicts. Stage 1 checks the initial box on full and zoomed views without decoding, calibrates confidence via Platt scaling and Conformal Risk Control, and escalates only uncertain queries. Stage 2 keeps agreed boxes and compares conflicting boxes in swapped or
    
[^72]: 看见不等于判断：面向专业学前教育环境评估的多模态模型证据定位评测

    Seeing Is Not Judging: Evidence-Grounded Evaluation of Multimodal Models for Professional Preschool Environment Assessment

    [https://arxiv.org/abs/2612.34281](https://arxiv.org/abs/2612.34281)

    该论文提出PEVA-Bench基准，要求多模态模型在129间教室的完整照片记录中自行定位证据并判断专业量表标准，从而将模型错误的来源区分为“看见”（感知）与“判断”（推理）两个层面。

    

    多模态模型能否像受过训练的专业人员那样评估真实环境？专业视觉评估要求模型根据场地的完整视觉记录，判断评估量表中每一条书面标准是否成立，并为每个判断提供证据支持。这需要在约百张照片中定位相关视图，并应用数量、可及性和关系等条件。现有基准要么直接提供相关视图，要么让标准保持隐含，从而模糊了错误究竟源于“看见”还是“判断”。我们提出PEVA-Bench（学前教育环境视觉评估基准），基于专业评估量表构建：涵盖129间教室的完整照片记录，针对50条标准做出6,450项专家判断，其中91.0%与独立现场评分一致。通过用专家证据与事实替换模型自身生成的证据，以及引入仅在严格程度上存在差异的标准对，来检验证据与标准要求（原文在此处截断）。

    arXiv:2612.34281v1 Announce Type: cross  Abstract: Can multimodal models assess a real environment like a trained professional? Professional visual assessment asks a model to decide, from a site's complete visual record, whether each written criterion of a rating scale holds and justify every decision with evidence. This requires locating relevant views among roughly a hundred photographs and applying conditions of quantity, accessibility, and relation. Existing benchmarks supply the relevant views or leave criteria implicit, obscuring whether errors arise from seeing or judging. We introduce PEVA-Bench (Preschool Environment Visual Assessment), built on a professional rating scale: 6,450 expert decisions on 50 criteria across complete photographic records of 129 classrooms, agreeing with independent onsite ratings on 91.0% of decisions. Expert evidence and facts that replace a model's own, together with criterion pairs differing only in strictness, test how evidence and criterion requ
    
[^73]: 语言模型作为自身偏见的观察者

    Language Models as Observers of Their Own Bias

    [https://arxiv.org/abs/2612.34280](https://arxiv.org/abs/2612.34280)

    研究发现语言模型对自身的刻板印象偏见并不具备第一人称的特权感知，其自我报告在检测自身偏见时并不优于外部观察者，即使在激活引导和LoRA植入因果性地改变了模型行为时也是如此。

    

    自我诊断、自我批评和低成本的偏见审计均假设语言模型能够报告自身的行为倾向。我们测试了模型在回答之前是否对自身的刻板印象偏见具有特权式的内部感知，还是仅仅像外部观察者一样推断提示中的风险。在Qwen3.6-27B、Gemma-4-31B和Mistral Small 3.2（共十个构建版本，其中七个为量化版本）、160个CEB刻板印象续写提示以及400个无需裁判的BBQ测试项上，我们未发现任何可检测到的第一人称优势。首先，在无标签的跨模型家族观察者中加入自我报告，在认可（偏见表达）任务上带来的留出集增益接近于零（九个实验组中有八组的上界为+0.08或更低，而预言机可达+0.15至+0.45），在拒绝任务上最多仅为+0.03。其次，因果激活引导（在Qwen上带来42.3个百分点的变化）以及在全部三个模型家族中植入的54个LoRA适配器，均能改变模型行为并在隐藏状态中线性编码所植入的轴（准确率达83-85%），然而对SELF（自身）、OTHER（他人）和Llama 3……（摘要原文在此处截断）

    arXiv:2612.34280v1 Announce Type: cross  Abstract: Self-diagnosis, self-critique, and cheap bias audits assume that a language model can report its own behavioral tendencies. We test whether models have privileged access to their stereotype bias before answering, or merely infer prompt risk like an outside observer. Across Qwen3.6-27B, Gemma-4-31B, and Mistral Small 3.2 (ten builds, seven quantized), 160 CEB stereotype-continuation prompts, and 400 judge-free BBQ items, we find no detectable first-person advantage. First, adding self-reports to label-free cross-family observers yields near-zero held-out gains on endorsement (upper bounds at or below +0.08 in eight of nine cells, versus +0.15 to +0.45 for an oracle) and at most +0.03 on refusal. Second, causal activation steering (+42.3 percentage points on Qwen) and 54-adapter LoRA planting across all three families shift behavior and linearly encode the planted axis in hidden states (83-85% accuracy), yet move SELF, OTHER, and Llama 3
    
[^74]: LinTree：面向常数成本长上下文推理的层次树压缩与相位同步前缀化方法

    LinTree: Hierarchical Tree Compression and Phase-Synchronized Prefixing for Constant-Cost Long-Context Inference

    [https://arxiv.org/abs/2612.34279](https://arxiv.org/abs/2612.34279)

    LinTree提出一种即插即用的线性化适配器，通过查询引导的层次树压缩将长输入压缩为固定的256令牌前缀，使冻结的开放权重大模型无需修改参数或重新训练，即可实现计算成本与上下文长度无关的常数级长上下文推理。

    

    在书籍长度的文档、大型代码库和扩展推理轨迹上部署开放权重的大语言模型是现代AI工作流程的核心需求，然而标准Transformer注意力机制在计算量上呈二次方增长、在内存占用上呈线性增长，随着输入规模增大将压垮普通GPU。现有的线性时间替代方案迫使人们做出艰难的权衡：状态空间模型需要从头进行预训练，而注意力蒸馏或令牌剪枝等改造方法要么需要昂贵的骨干网络微调，要么会牺牲精确的事实召回能力。LinTree通过一个即插即用的线性化适配器弥合了这一差距，它能在不修改基础模型参数的情况下，将冻结的开放权重模型转换为常数主干成本的系统。LinTree被附加在第一层之后，利用查询引导的层次树将长输入压缩为固定的256个令牌前缀，使下游骨干网络的计算量保持恒定、不受上下文长度影响，并支持……（摘要原文在此处截断）

    arXiv:2612.34279v1 Announce Type: new  Abstract: Deploying open-weight large language models on book-length documents, large codebases, and extended reasoning traces is central to modern AI workflows, yet standard Transformer attention scales quadratically in compute and linearly in memory, overwhelming commodity GPUs as inputs grow. Existing linear-time alternatives force a steep trade-off: state-space models require pretraining from scratch, while retrofit methods such as attention distillation or token pruning either demand costly backbone fine-tuning or sacrifice exact factual recall.   LinTree bridges this gap with a plug-and-play linearization adapter that converts frozen open-weight models into constant-trunk-cost systems without modifying base parameters. Attached after the first layer, LinTree uses a query-guided hierarchical tree to compress long inputs into a fixed $256$-token prefix, keeping downstream backbone compute constant regardless of context length and supporting sp
    
[^75]: SLS：面向细粒度语音-文本对齐的结构化局部监督

    SLS: Structured Local Supervision for Fine-Grained Speech-Text Alignment

    [https://arxiv.org/abs/2612.34272](https://arxiv.org/abs/2612.34272)

    提出SLS框架，利用结构化字幕结合SigLIP与监督对比学习来适配预训练音频-文本模型，通过准确字幕的改写不变性和不准确字幕的属性对比实现细粒度语音-文本对齐，在检索、分类和细粒度排序任务上均优于预训练基线。

    

    细粒度的语音-文本对齐，例如理解语速或嗓音表达方式的细微变化，要求音频-文本模型对准确的描述赋予高相似度，同时将其与不准确的描述区分开来。我们提出了结构化局部监督（SLS），这是一个利用结构化字幕、结合SigLIP和监督对比学习来适配预训练音频-文本模型的框架。准确的字幕促使模型对改写和部分描述保持不变性，而不准确的字幕则定义了有针对性的属性对比，并指导批内音频负样本的挖掘。在三个骨干模型家族上，SLS相比预训练检查点在语音检索、分类和细粒度排序方面均有提升。与标准的SigLIP微调相比，结构化字幕贡献了大部分排序增益，但会降低语音检索准确率；而添加双向局部监督则进一步提升了分类性能。

    arXiv:2612.34272v1 Announce Type: cross  Abstract: Fine-grained speech-text alignment, such as understanding subtle shifts in speaking rate or vocal delivery, requires audio-text models to assign high similarity to accurate descriptions, while distinguishing them from inaccurate ones. We introduce Structured Local Supervision (SLS), a framework that adapts pretrained audio-text models using structured captions with SigLIP and supervised contrastive learning. Accurate captions encourage invariance to paraphrasing and partial descriptions, while inaccurate captions define targeted attribute contrasts and guide in-batch audio-negative mining. Across three backbone families, SLS improves speech retrieval, classification, and fine-grained ranking over the pretrained checkpoints. Compared with standard SigLIP fine-tuning, structured captions account for most of the ranking gains but reduce speech retrieval accuracy. Adding bidirectional local supervision further improves classification acros
    
[^76]: 构建任务的证据多于回答所需：多模态搜索智能体后训练任务合成中的充分性-必要性鸿沟

    More Evidence to Build Than to Answer: The Sufficiency-Necessity Gap in Task Synthesis for Multimodal Search Agent Post-Training

    [https://arxiv.org/abs/2612.34262](https://arxiv.org/abs/2612.34262)

    论文揭示了多模态搜索智能体后训练任务合成中“构建任务所需证据充分但解题未必必需”的充分性-必要性鸿沟，并提出EvidenceWeave框架，从证据获取、前提依赖与信息暴露三方面进行联合约束，确保合成任务真正监督预期的多模态多步推理能力。

    

    多模态深度搜索智能体越来越多地在复杂的合成任务上进行后训练，这些任务旨在要求智能体跨视觉与文本网络证据进行迭代检索和多步推理。现有的合成方法通常将相互关联的证据组织成多步骤解题结构，并通过结构约束和基于求解器的过滤来推导问题，以提升任务难度。然而，足以构建一个可回答查询的证据并不一定是解决该查询所必需的：基于视觉的事实可能仅通过文本即可恢复，预设的前提可能被绕过，中间答案也可能泄露到提示中。因此，一个任务可能依然有效，却无法监督其预期的能力——我们将这种不匹配称为充分性-必要性鸿沟。为了弥合这一鸿沟，我们提出了EvidenceWeave，这是一个联合解决证据获取、前提依赖和信息暴露三个问题的任务合成框架。通过组……（摘要在此处截断）

    arXiv:2612.34262v1 Announce Type: new  Abstract: Multimodal deep search agents are increasingly post-trained on complex synthetic tasks designed to demand iterative retrieval and multi-step reasoning across visual and textual web evidence. Existing synthesis methods typically organize interconnected evidence into multi-step solution structures, deriving questions via structural constraints and solver-based filtering to promote task difficulty. However, evidence sufficient to construct an answerable query is not necessarily required to solve it: visually grounded facts may be recovered through text alone, intended premises can be bypassed, and intermediate answers may leak into the prompt. A task can therefore remain valid yet fail to supervise its intended capabilities--a mismatch we term the sufficiency-necessity gap. To bridge this gap, we introduce EvidenceWeave, a task synthesis framework that jointly addresses evidence access, premise dependence, and information exposure. By compo
    
[^77]: RepeatMem：面向长时程智能体记忆中范围完备查询的范围感知检索

    RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory

    [https://arxiv.org/abs/2612.34253](https://arxiv.org/abs/2612.34253)

    RepeatMem 提出了一种可附加的检索模块，通过在会话到达时预先构建可复用、与查询无关的键到会话访问路径，并在推理时基于布尔选择程序推导范围条件、扩展候选并排序，解决了长时程智能体记忆中范围完备查询的覆盖率与成本权衡问题。

    

    长时程 LLM 智能体日益依赖外部记忆，然而范围完备查询仍然具有挑战性，因为遗漏查询定义范围内的证据可能会改变有效答案。现有方法面临覆盖率与成本之间的权衡：全扫描检索可以避免候选遗漏，但必须反复扫描整个交互历史；而级联检索虽然降低了成本，却存在不可逆地排除相关证据的风险。此外，当检索到的上下文没有任何迹象表明相关证据缺失时，迭代检索也无法可靠地检测到遗漏。我们提出了 RepeatMem，这是一个可附加的检索模块，它随着会话的到来，将可复用的、与查询无关的“键到会话”访问路径具体化。在推理时，RepeatMem 根据给定查询生成布尔选择程序，推导范围条件，从组成倒排列表中扩展候选，并使用逻辑距离和键稀疏度（原文摘要在此处截断）对候选进行排序。

    arXiv:2612.34253v1 Announce Type: new  Abstract: Long-horizon LLM agents increasingly rely on external memory, yet scope-complete queries remain challenging because omitting evidence within a query-defined scope can change the valid answer. Existing approaches face a coverage--cost trade-off: full-scan retrieval avoids candidate omission but must repeatedly scan the entire interaction history, whereas cascading retrieval reduces cost but risks irreversibly excluding relevant evidence. Iterative retrieval also cannot reliably detect omissions when the retrieved context provides no indication that relevant evidence is missing. We introduce RepeatMem, an attachable retrieval module that materializes reusable, query-independent key-to-session access paths as sessions arrive. At inference time, RepeatMem generates a Boolean selection program based on the given query, derives scope conditions, expands candidates from constituent posting lists, and ranks them using logical distance and key sp
    
[^78]: OGen：基于知识图谱的本体化企业设计系统生成式UI框架

    OGen: Ontology-Grounded Generative UI in Enterprise Design Systems via Knowledge Graphs

    [https://arxiv.org/abs/2612.34248](https://arxiv.org/abs/2612.34248)

    OGen是一个端到端框架，它将企业设计系统形式化为基于原子设计词汇的知识图谱本体，结合设备端小型语言模型在封闭候选空间内填充内容，从而以低成本确保生成的UI始终符合企业设计系统规范。

    

    为了让企业采用生成式UI，生成的界面必须始终符合其设计系统。然而，大型语言模型会产生高昂的推理成本，而为所有用户场景预先设计UI又是不切实际的。为了解决这一问题，我们提出了OGen，一个端到端框架，它将设计系统结构化为本体，并支持使用设备端小型语言模型在已注册的设计系统内进行UI生成。OGen将设计系统形式化为基于原子设计词汇的知识图谱。给定模型提取的需求，本体确定性地推导出组合骨架，而模型则在封闭的候选空间内填充内容。OGen根据组件注册表验证生成的规范，并对不支持的节点使用显式回退机制。OGen还提供了OGen Studio——一个用于本体的可视化创作环境，以及一个渲染运行时，使其能够被集成……

    arXiv:2612.34248v1 Announce Type: new  Abstract: For enterprises to adopt Generative UI, generated interfaces must consistently adhere to their design systems. Yet large language models incur high inference costs, while pre-designing UIs for all user scenarios is impractical. To address this, we propose OGen, an end-to-end framework that structures design systems as ontologies and supports UI generation within registered design systems using on-device small language models. OGen formalizes a design system as a knowledge graph based on the Atomic Design vocabulary. Given model-extracted requirements, the ontology deterministically derives the composition skeleton, while the model fills content within a closed candidate space. OGen validates generated specifications against the component registry and uses explicit fallbacks for unsupported nodes. OGen also provides OGen Studio, a visual authoring environment for ontologies, together with a rendering runtime, allowing it to be integrated 
    
[^79]: 能力去了哪里？分解将大语言模型压缩为循环深度学生模型的代价

    Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students

    [https://arxiv.org/abs/2612.34239](https://arxiv.org/abs/2612.34239)

    该论文提出渐进式折叠压缩方法，将大语言模型蒸馏为共享并迭代中间层模块的循环深度学生模型，并通过受控模型阶梯将能力损失逐步分解归因于蒸馏方案、容量压缩和有效深度减少三个因素。

    

    将大语言模型压缩为更小的学生模型会损失能力，但通常不清楚究竟损失了哪种能力以及为什么。我们通过渐进式折叠压缩来研究这一问题：我们将 Qwen3-4B 蒸馏到循环深度的学生模型中，这些学生模型共享并迭代一个中间层模块，减少了 22.6% 的参数存储量。通过在同一训练方案下训练的四个模型构成的受控阶梯，我们逐步将 MMLU 上的差距归因于三个因素：蒸馏方案（-25.0 个百分点）、折叠带来的容量压缩（-9.2 个百分点）以及有效深度减少（-11.1 个百分点）。接近随机水平的自然语言理解（NLU）准确率并非蒸馏的固有结果：全容量的学生模型仍保留了 44.9% 的 MMLU 成绩。在相同存储参数量下，折叠模型在困惑度上优于同等训练的非共享学生模型，并在 NLU 上优于一次训练中出现崩溃的模型。折叠位置会以知识换取困惑度的改善，且 NLU 崩溃对位置和预算高度敏感：某一位置……

    arXiv:2612.34239v1 Announce Type: cross  Abstract: Compressing a large language model into a smaller student trades away capability, but it is rarely clear which capability is lost or why. We study this with Progressive Fold Compression~(\pfc): we distill Qwen3-4B into recurrent-depth students that share and iterate a block of middle layers, storing 22.6\% fewer parameters. A controlled ladder of four models trained under one recipe attributes the MMLU gap, step by step, to the distillation recipe ($-25.0$pp), capacity compression from folding ($-9.2$pp), and reduced effective depth ($-11.1$pp). Near-chance natural language understanding (NLU) accuracy is not intrinsic to distillation: a full-capacity student retains 44.9\% MMLU. At equal stored parameters, folding beats an identically trained non-shared student on perplexity, and on NLU against a single run that collapses. Fold placement trades perplexity for knowledge, and NLU collapse is placement- and budget-sensitive: one placemen
    
[^80]: 超越纠正性内容：用于错误信息干预的社会超图

    Beyond Corrective Content: Social Hypergraphs for Misinformation Intervention

    [https://arxiv.org/abs/2612.34220](https://arxiv.org/abs/2612.34220)

    该论文提出将局部社会群体表示为社会超图中的超边，利用群体内不断演变的社会反馈信号来指导错误信息的曝光后干预，超越了传统以内容为中心的纠正方法。

    

    当错误信息被发现时，用户可能已经相信、讨论或传播了它。因此，曝光后干预需要决定针对哪些受众、传递什么样的纠正内容，以及如何随着受众反应的演变而进行调整。现有方法通过为个体量身定制有说服力的论点或向大众广播事实核查来应对这一问题，但两者都以内容为中心，而非利用不断演变的社会反馈来指导干预。我们通过提出社会驱动的曝光后干预来解决这一局限性，即利用局部社会群体内可观察到的社会信号，来指导随着时间推移应在何处以及如何进行干预。为了将不断演变的社会反馈锚定到可操作的干预范围内，我们将局部社会群体表示为社会超图中的超边，在捕捉群体内部动态的同时保留跨群体共享的用户。基于这一表示，我们构建了一个闭环的LLM智能体模拟环境（摘要在此处被截断）。

    arXiv:2612.34220v1 Announce Type: new  Abstract: By the time misinformation is detected, users may already believe, discuss, or spread it. Post-exposure intervention therefore requires deciding which audiences to target, what corrections to deliver, and how to adapt as their responses evolve. While existing methods tackle this by tailoring persuasive arguments to individuals or broadcasting fact-checks, both remain content-centered rather than utilizing evolving social feedback to guide intervention. We address this limitation by formulating socially driven post-exposure intervention, where observable social signals within local social groups guide where and how to intervene over time. To anchor evolving social feedback to actionable intervention scopes, we represent local social groups as hyperedges in a social hypergraph, capturing within-group dynamics while preserving users shared across groups. Building on this representation, we instantiate a closed-loop LLM-agent simulation wher
    
[^81]: 通过类别画像与消歧改进基于大语言模型的层次文本分类

    Improving LLM-Based Hierarchical Text Classification via Class Profiling and Disambiguation

    [https://arxiv.org/abs/2612.34195](https://arxiv.org/abs/2612.34195)

    该论文提出HCPD框架，通过从少量锚定文档中提取类别画像和成对消歧规则来增强大语言模型在层次文本分类中的零样本推理能力，无需任何参数更新。

    

    层次文本分类（HTC）为将大规模数据组织成结构化分类体系提供了一个可解释且符合人类认知的框架。尽管近期基于大语言模型（LLM）的零样本方法提供了灵活性，但仅依赖分类体系本身的语义无法捕捉区分细粒度类别所需的细微标准。在本工作中，我们提出了基于类别画像与消歧的层次文本分类框架（HCPD），该框架将大语言模型的推理建立在从少量锚定文档中提取的类别知识之上，且无需任何参数更新。具体而言，HCPD 首先构建覆盖整个分类体系的类别画像，并为系统性混淆的类别推导出成对的消歧规则。在推理阶段，HCPD 执行自顶向下的推理，并包含最终的混淆感知精炼步骤。

    arXiv:2612.34195v1 Announce Type: new  Abstract: Hierarchical Text Classification (HTC) provides an interpretable, human-aligned framework for organizing large-scale data into structured taxonomies. While recent LLM-based zero-shot approaches offer flexibility, relying solely on taxonomy semantics fails to capture the nuanced criteria that distinguish fine-grained classes. In this work, we propose Hierarchical Text Classification via Class Profiling and Disambiguation (HCPD), a framework that grounds LLM inference in class knowledge extracted from a small set of grounding documents, without any parameter updates. Specifically, HCPD first builds taxonomy-wide class profiles, and derives pairwise disambiguation rules for systematically confused classes. During inference, HCPD performs top-down inference with a final confusion-aware refinement step.
    
[^82]: SOLM：面向大语言模型智能体的自组织格状记忆

    SOLM: Self-Organizing Lattice Memory for LLM Agents

    [https://arxiv.org/abs/2612.34169](https://arxiv.org/abs/2612.34169)

    SOLM 提出一种面向大语言模型智能体的自组织格状长期记忆架构，其结构构建完全由嵌入向量计算、无需任何大语言模型调用，从而以远低于 A-Mem、MemTree 和 Zep 等现有架构的代价实现可扩展的长期记忆。

    

    arXiv:2612.34169v1 公告类型：交叉 摘要：大语言模型智能体的长期记忆需要在不断增长的历史记录上施加结构，但近期的一些记忆架构为获得这种结构付出了每条消息都要调用大语言模型的代价：A-Mem 在每次插入时生成结构化笔记并重新评估相邻记忆，MemTree 在每次插入时跨多个祖先节点重新聚合内容，而 Zep 则通过每个片段多次调用大语言模型来提取实体与关系并对边去重。这种构建成本随记忆体量增长，使吞吐量直接受制于模型推理能力。SOLM 的结构构建（自底向上放置、量化误差驱动的节点分裂、跨分支弱链接）无需任何大语言模型调用，完全由嵌入向量计算得出。其唯一的大语言模型使用是每次查询一次固定的生成调用，以及每条消息一次廉价的小模型重要性评分调用；这是唯一随体量扩展的成本，远轻于 A-Mem、MemTree 或 Zep 的每次插入…

    arXiv:2612.34169v1 Announce Type: cross  Abstract: Long-term memory for LLM agents requires imposing structure on an ever-growing history, but several recent memory architectures pay for that structure with per-message LLM calls: A-Mem generates a structured note and re-evaluates neighboring memories on every insertion, MemTree re-aggregates content across multiple ancestor nodes per insertion, and Zep extracts entities and relations and deduplicates edges via multiple LLM calls per episode. This construction cost scales with memory volume, tying throughput directly to model inference capacity. SOLM's structure-building (bottom-up placement, quantization-error-driven splitting, cross-branch weak links) needs zero LLM calls, computed from embeddings alone. Its only LLM usage is one fixed call per query for generation and one cheap small-model call per message for importance scoring; this is the only cost that scales with volume, far lighter than A-Mem, MemTree, or Zep's per-insertion co
    
[^83]: SpanBench：双向生成何时有效？用于多区间填充与局部编辑的掩码扩散模型

    SpanBench: When Does Bidirectional Generation Help? Masked Diffusion for Multi-Span Infilling and Local Editing

    [https://arxiv.org/abs/2612.34167](https://arxiv.org/abs/2612.34167)

    该论文提出针对 Python 程序和英文文本的诊断基准 SpanBench，比较掩码扩散模型 Dream-Coder 与其自回归初始化模型 Qwen2.5-Coder 7B 在多标识符填充任务上的表现，发现在每个缺口仅分配一个掩码 token 时 Dream-Coder 首次尝试即可解决全部 29 个任务，显著优于自回归模型。

    

    掩码扩散模型让 Dream-Coder 能够同时填充多个缺口，但编辑者必须事先确定它们的长度。我们将 Dream-Coder 与用于初始化它的自回归模型 Qwen2.5-Coder 7B 进行了比较。SpanBench 是一个针对 Python 程序和英文维基百科段落的诊断测试套件。大多数任务用于测试模型能否复现出一个可用的名称。我们从 29 个开发程序中的每一个里删除了八个位置上的标识符。任何通过测试的一致替换都算成功。无论原始名称长度如何，我们都给 Dream-Coder 每个缺口一个掩码 token，它在首次尝试中就解决了全部 29 个任务。当要求 Qwen 一次性给出全部八个名称并附带一个 token 的提示时，它解决了 22 个。当 Dream-Coder 每个缺口使用三个掩码、Qwen 使用三个 token 提示时，两者均解决了 21 个。Qwen 可以使用比建议数量更多或更少的 token。当我们把它的第一个答案复制到每个缺口时，有 25 个程序通过了测试。复制与一次性要求生成全部八个名称之间的差异……

    arXiv:2612.34167v1 Announce Type: cross  Abstract: Masked diffusion lets Dream-Coder fill several gaps at once, but the editor must choose their lengths in advance. We compare Dream-Coder with Qwen2.5-Coder 7B, the autoregressive model used to initialize it. SpanBench is a diagnostic suite for Python programs and English Wikipedia passages. Most tasks test whether a model can repeat a usable name. We removed one identifier from eight places in each of 29 development programs. Any consistent replacement that passed the tests counted. We gave Dream-Coder one mask token per gap regardless of the original name's length. It solved all 29 on the first try. Qwen solved 22 when asked for all eight names together with a one-token hint. With three masks per gap for Dream-Coder and a three-token hint for Qwen, both solved 21. Qwen could use more or fewer tokens than suggested. When we copied its first answer to every gap, 25 programs passed. The difference between copying and asking for all eight
    
[^84]: 扁平命名实体识别需要多少个标签？最小标签字母表、容量与冗余度

    How Many Tags Does Flat NER Need? Minimum Alphabets, Capacity, and Redundancy

    [https://arxiv.org/abs/2612.34150](https://arxiv.org/abs/2612.34150)

    该论文证明了无损编码扁平NER标注最少只需N+2个标签（IO仅因无法区分相邻同类型实体而失效），并提出达到该理论最小值的Untyped-I BIO方案。

    

    用于扁平命名实体识别（NER）的序列标注采用不同规模的标签集合：对于 $N$ 种实体类型，IO 方案有 $N+1$ 个标签，BIO 有 $2N+1$ 个，BIOES 有 $4N+1$ 个，其他方案介于其间。我们探究该任务实际上需要哪种规模，以及额外的标签能带来什么。首先，$N+2$ 个标签是无损编码所有扁平标注所需的最小值：IO 失败仅仅是因为它无法区分两个相邻的同类型实体，而只需一个额外的标签即可解决这一问题。对标注数量的精确计数表明，即使标签不必与 token 一一对应地分配，这一最小值依然几乎保持紧凑。其次，我们提出 Untyped-I BIO，它保留了 BIO 的带类型 B 标签，但用一个无类型的 $I$ 取代了 $N$ 个接续标签（共 $N+2$ 个标签）；该方案达到了这一最小值，并且是同等规模中唯一每个从左到右解码动作都拥有固定标签的方案。若转而要求每个标签都能脱离上下文被解读，则会得到 BIO……

    arXiv:2612.34150v1 Announce Type: new  Abstract: Sequence labeling for flat named entity recognition (NER) uses tag sets of several sizes: with $N$ entity types, IO has $N+1$ tags, BIO $2N+1$, BIOES $4N+1$, and other schemes fall in between. We ask which of these sizes the task actually requires, and what the extra tags provide. First, $N+2$ tags are the minimum for encoding every flat annotation without loss: IO fails only because it cannot separate two adjacent entities of the same type, and a single extra tag fixes this. Counting annotations exactly shows that this minimum stays nearly tight even if tags need not be assigned one per token. Second, we introduce Untyped-I BIO, which keeps BIO's typed begin tags but replaces its $N$ continuation tags with a single untyped $I$ ($N+2$ tags); it attains the minimum, and it is the only scheme of that size in which every left-to-right decoding action has a fixed tag. Requiring instead that every tag be readable without context yields BIO, a
    
[^85]: REPRISE：通过重用KV缓存蒸馏实现高效的长上下文扩散推理

    REPRISE: Efficient Long-Context Diffusion Inference via Distillation through Reused KV Caches

    [https://arxiv.org/abs/2612.34146](https://arxiv.org/abs/2612.34146)

    REPRISE通过冻结稠密教师模型的蒸馏与选择性KV缓存重放，使扩散语言模型适应稀疏注意力和缓存重用，在长上下文推理中实现了相比Dual Cache最高5.05倍的完整生成加速。

    

    双向扩散语言模型在生成过程中会针对长提示反复重新计算键值（KV）状态，从而带来巨大的推理开销。稀疏注意力和缓存重用可以降低这一成本，而让模型适应这些近似状态则有助于保持生成质量。我们提出REPRISE，该方法利用稀疏注意力和重用缓存，将一个冻结的稠密教师模型蒸馏到学生模型中。选择性重放机制利用生成刷新（即覆盖历史生成KV）的过程，仅重建所选预测所需的缓存计算，使得后续的训练损失能够学习提示缓存的构建。推理阶段则将稀疏提示注意力与相互独立的提示刷新和生成刷新调度相结合。我们在RULER和LongBench V1/V2上对UltraLLaDA-8B模型进行了评估。在共享并行解码的设置下，REPRISE在RULER 32K和LongBench V1子集上相比Dual Cache分别取得了5.05倍和1.55倍的完整生成加速，并在8（原文摘要在此处截断）

    arXiv:2612.34146v1 Announce Type: new  Abstract: Bidirectional diffusion language models repeatedly recompute key-value (KV) states for long prompts during generation, incurring substantial inference cost. Sparse attention and cache reuse reduce this cost; adapting models to these approximate states helps preserve generation quality. We propose REPRISE, which distills a frozen dense teacher into a student using sparse attention and reused caches. Selective replay exploits generation refreshes that overwrite historical generation KV, rebuilding only the cache computations required by selected predictions so later losses train prompt-cache construction. Inference combines sparse prompt attention with separate prompt and generation refresh schedules. We evaluate UltraLLaDA-8B on RULER and LongBench V1/V2. Under shared parallel decoding, REPRISE achieves 5.05$\times$ and 1.55$\times$ complete-generation speedups over Dual Cache on RULER 32K and LongBench V1 subsets, respectively, with an 8
    
[^86]: 大型语言模型生命周期的数据中心视角

    A Data-Centric Perspective on the Lifecycle of Large Language Models

    [https://arxiv.org/abs/2612.34128](https://arxiv.org/abs/2612.34128)

    本综述提出了由数据基底、数据创建与选择、数据摄取策略构成的三层数据中心框架，用以统一分析大型语言模型全生命周期（预训练、后训练、推理、安全与智能体系统）中的数据决策。

    

    数据决策贯穿大型语言模型（LLM）开发的每一个阶段，从预训练语料库到推理期间检索的外部上下文。本综述围绕三个操作性问题是组织以数据为中心的LLM研究：有哪些可用的数据资源或环境、样本如何被创建或选择、以及模型如何消费这些数据。这些问题定义了一个三层框架，包括数据基底、数据创建与选择、以及数据摄取策略。我们将该框架应用于预训练、后训练、推理、安全和智能体系统，并澄清了诸如子集选择与训练时采样、数据集构建与查询时检索之间的边界区别。对文献的综合分析揭示了四个反复出现的转变：数据效用日益取决于模型条件而非静态不变；自动化合成将人类专业知识从实例级标注转移到任务规范层面……

    arXiv:2612.34128v1 Announce Type: new  Abstract: Data decisions shape every stage of large language model (LLM) development, from pretraining corpora to the external context retrieved during inference. This survey organizes data-centric LLM research around three operational questions: what data resources or environments are available, how examples are created or selected, and how the model consumes them. These questions define a three-tier framework comprising Data Substrates, Data Creation and Selection, and Data Ingestion Strategies. We apply this framework across pretraining, post-training, reasoning, safety, and agentic systems, clarifying boundary distinctions such as subset selection versus training-time sampling and dataset construction versus query-time retrieval. Synthesizing the literature reveals four recurring shifts: data utility is increasingly model-conditional rather than static; automated synthesis relocates human expertise from instance-level annotation to task specif
    
[^87]: 一种基于校准集成的多模态LLM-as-Judge类比评估挑战赛系统

    A Multimodal LLM-as-Judge System with Calibrated Ensembling for the Analogy Evaluation Challenge

    [https://arxiv.org/abs/2612.34127](https://arxiv.org/abs/2612.34127)

    本文提出一个多模态LLM-as-Judge系统，通过评分规则条件化的评判模型对文本-动画类比在六个维度上打分，并利用少样本示例、事后分数校准与多数投票集成等轻量级无梯度方法适配仅有12个样本的小型验证集。

    

    本文介绍了我们参加类比评估挑战赛（Analogy Evaluation Challenge）的提交方案，该共享任务将长文本类比评估挑战赛扩展至多模态类比，即解释性文本与短动画相配对的场景。我们的系统使用一个基于评分规则（rubric）条件化的多模态LLM-as-Judge（大语言模型作为评判者），在单次调用中同时接收类比文本和均匀采样的视频帧，对每个“类比-动画”对在六个有序评价标准上进行打分——三个文本标准（目标概念覆盖度、映射强度、隐喻性）和三个视频标准（视觉清晰度、视觉一致性、视觉吸引力）。我们进一步探索了两种轻量级、无需梯度训练的方法，将评判模型适配到小型（12个样本）的有标签验证集上：纯文本的少样本示例，以及事后的按标准线性分数校准，并结合跨多次评判调用的多数投票集成方法，以及一个廉价的基于特征的非LLM基础模型。

    arXiv:2612.34127v1 Announce Type: new  Abstract: This paper describes our submission to the Analogy Evaluation Challenge, a shared task extending the Long-Form Analogy Evaluation Challenge \citep[GenChal at INLG;][]{bhavya2024long} to multimodal analogies that pair explanatory text with a short animation. Our system scores each analogy--animation pair on six ordinal criteria -- three text criteria (Target Concept Coverage, Mapping Strength, Metaphoricity) and three video criteria (Visual Clarity, Visual Alignment, Visual Engagement) -- using a rubric-conditioned, multimodal LLM-as-judge that consumes the analogy text together with evenly sampled video frames in a single call. We further explore two lightweight, gradient-free ways of adapting the judge to the small (12-example) labeled validation set: text-only few-shot exemplars and post-hoc per-criterion linear score calibration, together with plurality-vote ensembling across repeated judge calls and a cheap non-LLM feature-based base
    
[^88]: 从设计自动化到研究自动化：先进封装中的热建模案例研究

    From Design Automation to Research Automation: A Thermal Modeling Case Study in Advanced Packaging

    [https://arxiv.org/abs/2612.34105](https://arxiv.org/abs/2612.34105)

    提出ThermArena框架，将热建模研究中的假设提出、实验设计和模型改进等决策交给AI智能体自主完成，其产出的模型在3000个保留温度场上全面超越九个人类设计的基线，中位数RMSE和峰值温度误差分别降低27.0%和53.0%。

    

    热代理模型能够加速芯粒设计，但开发这类模型需要研究者决定构建哪些模型、进行哪些实验以及放弃哪些想法。我们提出了ThermArena，一个将这些研究决策委托给AI智能体的框架。在给定预测目标、训练数据以及四至八小时主动工作时间预算的条件下，智能体能够独立地提出假设、设计对照实验，并根据实验证据不断改进其模型。在七种设置下共21次自主研究运行中，每一个提交的模型在3000个保留温度场上都超越了九个人类设计的基线模型以及由最强基线组成的四模型集成。相对于最强单模型基线，中位数RMSE和峰值温度误差分别降低了27.0%和53.0%。除了精度提升之外，智能体还收敛于有效的建模策略，例如分离全局温度场……

    arXiv:2612.34105v1 Announce Type: new  Abstract: Thermal surrogates accelerate chiplet design, but developing them requires researchers to decide which models to build, which experiments to run, and which ideas to abandon. We introduce ThermArena, a framework that delegates these research decisions to AI agents. Given a prediction objective, training data, and a four- to eight-hour active-work budget, agents independently formulate hypotheses, design controlled experiments, and refine their models based on experimental evidence. Across 21 autonomous research runs under seven settings, every submitted model outperforms nine human-designed baselines and a four-model ensemble of the strongest baseline on 3,000 held-out temperature fields. Median RMSE and peak-temperature error decrease by 27.0% and 53.0%, respectively, relative to the strongest single-model baseline. Beyond accuracy improvements, the agents converge on effective modeling strategies, such as separating global temperature f
    
[^89]: 催化微调：模拟预训练模型改善后训练模型的持续学习

    Catalyzed Finetuning: Simulating Pretrained Models Improves Continual Learning for Post-Trained Models

    [https://arxiv.org/abs/2612.34081](https://arxiv.org/abs/2612.34081)

    提出催化微调方法，通过先在后训练模型副本上模拟预训练、再在新数据上微调并仅将这次参数更新移植回原模型，使后训练模型在持续学习新任务时避免遗忘已有能力。

    

    后训练之后的持续学习中，一个关键挑战是遗忘后训练所获得的能力。我们提出了催化微调，这是一种面向后训练模型的简单持续学习方法。我们首先在后训练模型 $\theta_{\text{post}}$ 的副本上用预训练数据进行微调，以模拟出一个“预训练”模型 $\theta_{\text{sim}}$，然后在新数据上对 $\theta_{\text{sim}}$ 进行微调得到 $\theta_{\text{sim-ft}}$，最后仅将第二次的更新移植回 $\theta_{\text{post}}$，即 $\theta=\theta_{\text{post}}+\lambda(\theta_{\text{sim-ft}}-\theta_{\text{sim}})$。预训练数据仅塑造新任务微调的学习方式，而不直接写入参数更新中，其作用如同催化剂。我们在四个持续学习任务上验证了催化微调的有效性，包括三个推理任务（证明生成、高难度数学和科学推理）以及一个对齐任务（安装模型信念）。

    arXiv:2612.34081v1 Announce Type: cross  Abstract: A critical challenge in continual learning after post-training is forgetting the post-trained capabilities. We introduce catalyzed finetuning, a simple continual learning method for post-trained models. We first finetune a copy of the post-trained model $\theta_{\text{post}}$ on pretraining data to simulate a "pretrained" model $\theta_{\text{sim}}$, then finetune $\theta_{\text{sim}}$ on the new data to get $\theta_{\text{sim-ft}}$, and finally transplant only the second update back to $\theta_{\text{post}}$, i.e., $\theta=\theta_{\text{post}}+\lambda(\theta_{\text{sim-ft}}-\theta_{\text{sim}})$. Pretraining data only shapes how the new task finetuning learns, without directly writing into the updates, which acts like a catalyst. We show the efficacy of catalyzed finetuning on four continual learning tasks, including three reasoning tasks (proof generation, hard math, and science reasoning) and one alignment task (installing model bel
    
[^90]: Super-Mem：面向长期大语言模型智能体的结构保持式记忆框架

    Super-Mem: A Structure-Preserving Agent Memory Framework for Long-Term Large Language Model Agents

    [https://arxiv.org/abs/2612.34056](https://arxiv.org/abs/2612.34056)

    该论文提出Super-Mem结构保持式记忆框架，通过重叠文本融合、不确定性感知的重叠分配和受约束的簇整合来保留时间与实体关联，并引入结构保真度得分量化压缩带来的结构变化，从而解决长期智能体多步查询证据链不完整的问题。

    

    长期运行的大语言模型智能体需要从漫长的交互历史中恢复并组合分散在各处的证据。现有记忆系统通过对交互历史进行分组和压缩来降低存储与检索成本。然而，这些操作可能会削弱跨主题关联，且无法保留时间或实体层面的连接，导致多步查询的证据链不完整。我们提出Super-Mem，一个面向记忆解析、组织与检索的结构保持式框架。Super-Mem首先将重叠的文本区域融合为连贯的记忆单元；随后采用不确定性感知的重叠分配策略，将模糊的记忆保留在有限数量的相关簇中；再通过受约束的簇整合来保留关键的上下文与证据信息。为了量化压缩过程引入的结构变化，我们开发了结构保真度得分，通过比较簇的转移模式来衡量……

    arXiv:2612.34056v1 Announce Type: new  Abstract: Long-term LLM agents should recover and combine evidence distributed across extended interaction histories. Existing memory systems reduce storage and retrieval costs by grouping and compressing interaction histories. However, these operations can weaken cross topic associations and fail to preserve temporal or entity connections, leaving multi-step queries with incomplete evidence chains. We propose Super-Mem, a structure-preserving framework for memory parsing, organization, and retrieval. Super-Mem first fuses overlapping text regions into coherent memory units. Then, it applies uncertainty-aware overlapping assignment to retain ambiguous memories in a limited number of related clusters, followed by constrained cluster integration that preserves essential contextual and evidential information. To quantify structural changes introduced by compression, we develop the Structural Fidelity Score, which compares cluster transition patterns 
    
[^91]: 当工具使用型智能体在验证后写入时

    When Tool-Using Agents Write After Verification

    [https://arxiv.org/abs/2612.34054](https://arxiv.org/abs/2612.34054)

    该论文提出了一种在验证后首次写入机会处评估工具使用型智能体的配对评估方法，发现“已完成检查”提示信号能显著减少重复检查并提高正确的首次行动写入，但同时也会增加错误的首次写入。

    

    一旦所需的证据已经可用，工具使用型智能体可能会继续反复检查、提交错误的更新，或者虽然达到了目标却未能完成任务。我们提出了一种在验证后首次写入机会处的配对评估方法，它对第一个决策进行评分，并追踪相同的续接过程直至其在原生环境中的结果和严格完成状态。在一个由40个零售和航空任务、480个续接过程以及三个模型组成的四臂实验中，我们保持查询结果固定不变，并改变“已完成检查”的提示信号和明确的继续执行指令。在明确指令下，该提示信号使每次续接中写入前的可见重复检查减少0.80次，并将正确的首次行动写入从74/120提升至94/120。在回顾性分析中，20个净增加的正确首次行动写入中有19个来自其中一次运行未立即写入的配对。然而，未命中目标的首次行动写入也从6/120增加到18/120。

    arXiv:2612.34054v1 Announce Type: new  Abstract: Once the required evidence is available, a tool-using agent can keep checking, submit the wrong update, or reach the target and fail to finish. We introduce a paired evaluation at the first opportunity to write after verification. It scores the first decision and follows the same continuations to their native environment outcome and strict completion. In a four-arm experiment with 480 continuations from 40 retail and airline tasks and three models, we hold both lookup results fixed and vary a completed-check cue and an explicit instruction to proceed. Under the explicit instruction, the cue reduces visible repeats before writing by 0.80 per continuation and raises correct first-action writes from 74/120 to 94/120. In a retrospective analysis, 19 of the 20 net additional correct first-action writes come from pairs where one run did not write immediately. First-action writes that miss the target also rise from 6/120 to 18/120. The evaluati
    
[^92]: 策略胜千言：面向角色扮演智能体的人设画像到策略优化（P3O）

    Policy Speaks Volumes: Persona-Profile-to-Policy Optimization for Role-Playing Agents

    [https://arxiv.org/abs/2612.34042](https://arxiv.org/abs/2612.34042)

    该论文提出了一种在策略优化框架P3O，通过让基于完整人设画像生成回复的执行者与在细粒度画像线索指导下评估同一回复的冻结特权评估器相结合，将细粒度画像线索转化为策略改进信号，从而教会角色扮演智能体学会识别哪些画像细节重要并在回复中恰当地表达它们。

    

    角色扮演智能体在开放式对话中模拟特定角色，从而实现更具沉浸感和个性化的人机交互。为了在对话不断演进的过程中保持对角色的忠实，它们必须判断角色画像中的哪些部分与每次回复相关。然而，大多数现有方法要么将画像视为静态的条件信息，要么使用全局信号对整条回复进行优化，因此难以显式地学习哪些画像细节是重要的，以及回复应当如何充分表达这些细节。我们提出了人设画像到策略优化（Persona-Profile-to-Policy Optimization，P3O），这是一种在策略（on-policy）框架，能够将训练期间可获得的细粒度画像线索转化为策略改进信号。具体而言，执行者（actor）基于完整画像生成回复，而一个冻结的特权评估器则在细粒度指导下对同一条回复进行评估。此外，P3O 将截断的画像优势与覆盖残差画像加权和多角色对……（原文摘要在此处截断）

    arXiv:2612.34042v1 Announce Type: new  Abstract: Role-playing agents simulate specified characters in open-ended dialogue, enabling more immersive and personalized human--AI interaction. To remain faithful as a conversation evolves, they must decide which parts of a character profile matter for each response. However, most existing methods either treat the profile as static conditioning or optimize entire replies with global signals, and thus hardly explicitly learn which profile details matter or how the reply should adequately express them. We introduce Persona-Profile-to-Policy Optimization (P3O), an on-policy framework that converts fine-grained profile cues available during training into a policy improvement signal. Specifically, the actor generates a reply from the complete profile, while a frozen privileged evaluator assesses the same reply under fine-grained guidance. Furthermore, P3O combines a clipped profile advantage with coverage-residual profile weighting and multi-role a
    
[^93]: Omni-CoWork：从协作式视听讨论到工作区编辑

    Omni-CoWork: From Collaborative Audio-Visual Discussions to Workspace Edits

    [https://arxiv.org/abs/2612.33997](https://arxiv.org/abs/2612.33997)

    该论文提出了Omni-CoWork基准，用于评估智能体能否将协作式视听讨论直接转化为可验证的工作区编辑，发现现有智能体成功率极低（最高仅4.0%和24.3%），揭示了当前LLM智能体在从自然讨论中理解团队决策方面的重大局限。

    

    大语言模型（LLM）智能体可以通过协助编码、文档编辑和内容创作，为协作工作提供实质性支持。然而，当团队围绕共享工件讨论变更时，用户仍必须将不断演变的决策整合为明确的指令，然后再将编辑任务委托给智能体，这增加了额外工作量并延迟了执行。这引出了一个关键问题：智能体能否直接从视听讨论中推断并实现团队的最终决策，将其转化为工作区编辑？为探索这一问题，我们提出了Omni-CoWork，这是一个将协作式视听讨论转化为可验证的工作区编辑的基准。它包含124个带有人类录制视图的任务和1,213个合成任务，通过可执行的检查来同时评估所需的变更和保留约束。在七个智能体的评测中，任务成功率在两个数据集划分上分别最高仅为4.0%和24.3%，而使用金标准则能带来显著提升。

    arXiv:2612.33997v1 Announce Type: new  Abstract: Large language model (LLM) agents can substantially support collaborative work by assisting with coding, document editing, and content creation. However, when teams discuss changes around shared artifacts, users must still consolidate their evolving decisions into explicit instructions before delegating edits to agents, adding effort and delaying execution. This raises a key question: can agents infer and implement a group's final decisions directly from audio-visual discussions into workspace edits? To explore it, we introduce \textbf{Omni-CoWork}, a benchmark for translating collaborative audio-visual discussions into verifiable workspace edits. It contains 124 tasks with human-recorded views and 1,213 synthetic tasks, with executable checks assessing both required changes and preservation constraints. Across seven agents, task success reaches at most 4.0\% and 24.3\% on the two splits, respectively, whereas substantial gains with gold
    
[^94]: 锁会留下痕迹：在无密码或标签的情况下，学习在何处以及如何打开简单密码锁定的沙袋化（Sandbagging）模型

    Locks Leave Footprints: Learning Where and How to Open Simple Password-Locked Sandbagging Models Without the Password or Labels

    [https://arxiv.org/abs/2612.33995](https://arxiv.org/abs/2612.33995)

    该论文提出一种基于白盒可解释性的激活引导方法，无需密码或标签即可定位并解锁密码锁定模型中被沙袋化隐藏的真实能力，在Qwen、Mistral、Gemma和Llama等多个模型生物上恢复了大部分隐藏的性能差距。

    

    密码锁定的模型生物（model organisms）是研究大语言模型沙袋化行为（即模型表现低于其真实能力）的标准实验方式。当这些隐藏能力可能涉及危险行为时，能够可靠地解锁并恢复被沙袋化的真实能力就显得非常重要。本文提出了一种利用白盒可解释性来理解和修复密码锁定沙袋行为的方法。我们的做法是提取被锁定模型的平均激活值，并将其“引导”向参考模型的激活值。在全部21个Qwen2.5-7B-Instruct模型生物上，该方法比同等大小的随机推动多恢复了67%的锁定准确率与密码准确率之间的差距。我们还提出了一种学习方法，可以在不知道密码的情况下为每个模型生物找到相应的层块和引导方向，在Mistral-7B、Gemma-2-9B和Llama-3.1-8B六个模型生物中的四个上恢复了83-113%的差距。通过分析无意的（摘要在此处截断）

    arXiv:2612.33995v1 Announce Type: cross  Abstract: Password-locked model organisms are the canonical way to experiment with sandbagging LLMs, which underperform relative to their true capabilities. Being able to reliably unlock and recover true sandbagged capabilities is very important when those capabilities might be hidden dangerous behaviors. In this paper, we present a method for understanding and remediating password-locked sandbagging behavior using white-box interpretability. Our approach is to take the locked model's average activations and steer them "towards" activations from a reference model. We close 67% more of the gap between locked and password accuracy than a random push of the same size, on 21 of 21 Qwen2.5-7B-Instruct model organisms. We also present a learning method that finds the block and direction for each organism without the password, closing 83-113% of the gap on four of six organisms across Mistral-7B, Gemma-2-9B, and Llama-3.1-8B. By analyzing inadvertent s
    
[^95]: 使用双轨蒸馏、Tiny Giant 与 Mosaic Decode 提升 MiniCPM5-1B 的推理能力

    Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode

    [https://arxiv.org/abs/2612.33985](https://arxiv.org/abs/2612.33985)

    该论文提出双轨蒸馏、Tiny Giant 与 Mosaic Decode 三种方法，将 MiniCPM5-1B 在中文 MMLU-ProX-Lite 上的单次推理准确率从 24.32% 提升至 36.90%，同时有效缩短了推理思考长度。

    

    我们研究了三种提升 MiniCPM5-1B 推理能力的方法。首先，我们在学生模型生成的推理前缀上训练两个低秩适配器（LoRA），其中一个教师模型从离线的 Claude 轨迹中学习，另一个则以上下文方式读取 HanReason 轨迹。将两者的更新相结合，使模型在 588 道中文 MMLU-ProX-Lite 问题上的单次通过准确率从 24.32% 提升至 30.44%，同时将平均思考长度从 959 个 token 缩短至 713 个 token。其次，Tiny Giant 通过轮换求解器角色，并依据长度和一致性对已完成的推理轨迹进行加权，达到了 36.90% 的准确率，比 SiftSC 高出 3.40 个百分点，但使用的思考 token 数量是其 1.70 倍；评估问题也同时用于指导模型选择。第三，Mosaic Decode 在树结构中结合学习到的续写与检索到的续写。该项目报告在 RTX 4060 笔记本 GPU 上实现了 319.79 tokens/s 的峰值 BF16 吞吐量，我们将该峰值与一项在四个提示上完整复现所有输出 token 的受控缓存优化实验明确区分开来。

    arXiv:2612.33985v1 Announce Type: new  Abstract: We study three ways to improve reasoning with MiniCPM5-1B. First, we train two low-rank adapters on student-generated reasoning prefixes. One teacher learns from offline Claude traces, while the other reads HanReason traces in context. Combining the two updates raises single-pass accuracy from 24.32% to 30.44% on 588 Chinese MMLU-ProX-Lite questions and reduces mean thinking length from 959 to 713 tokens. Second, Tiny Giant rotates solver roles and weights completed traces by length and consistency. It reaches 36.90% accuracy, 3.40 percentage points above SiftSC, using 1.70 times as many thinking tokens. The evaluation questions also informed model selection. Third, Mosaic Decode combines learned and retrieved continuations in a tree. The project reports peak BF16 throughput of 319.79 tokens/s on an RTX 4060 Laptop GPU. We distinguish this peak from a controlled cache optimization that reproduced every output token on four prompts.
    
[^96]: MedDoX：面向文档驱动临床推理的多智能体经验学习

    MedDoX: Multi-Agent Experience Learning for Document-Grounded Clinical Reasoning

    [https://arxiv.org/abs/2612.33962](https://arxiv.org/abs/2612.33962)

    MedDoX通过多智能体经验学习将医学文档转化为结构化的可复用推理经验库，使任何基础模型无需参数更新即可即插即用地提升临床推理能力。

    

    尽管大语言模型（LLMs）在医学问答任务上取得了令人瞩目的表现，但真实世界的临床推理需要整合外部文档，而微调和基于片段的检索方法无法提供充分的上下文信息。我们提出了MedDoX，一个智能体框架，它将医学文档转化为可扩展的推理经验库。受人类医学学习的启发，我们将多智能体系统视为一个自我进化的经验合成引擎，以模拟从目标文档中进行渐进式学习。所产生的结构化经验以证据为基础，并可直接作为上下文学习范例复用，使任何基础模型都能即插即用地完成适配，而无需参数更新。在罕见病临床指南基准上的实验结果显示，开源与商业模型均获得了一致的改进：Qwen3.5-9B实现了10.43个百分点的Top-1提升。

    arXiv:2612.33962v1 Announce Type: new  Abstract: Although large language models (LLMs) achieve impressive performance on medical question answering, real-world clinical reasoning requires integrating external documents, yet fine-tuning and snippet-based retrieval methods fail to provide sufficient contextual information. We propose MedDoX, an agentic framework that transforms medical documents into an expandable repository of reasoning experience. Inspired by human medical learning, we view a multi-agent system as a self-evolving experience synthesis engine, to simulate progressive learning from target documents. The resulting structured experiences are evidence-grounded and directly reusable as in-context learning exemplars, enabling plug-and-play adaptation of any foundation model without parameter updates. Experimental results on rare-disease clinical guideline benchmark show consistent improvements across both open-source and commercial models: Qwen3.5-9B achieves a 10.43 pp Top-1 
    
[^97]: SpaCE-Eval：一个面向真实世界多模态推理的基准测试

    SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning

    [https://arxiv.org/abs/2612.33932](https://arxiv.org/abs/2612.33932)

    提出了SpaCE-Eval视觉问答基准测试，用于评估多模态大语言模型在房间、建筑乃至城市等真实环境尺度空间中的空间推理、常识知识与环境交互能力。

    

    多模态大语言模型（MLLMs）代表了人工智能领域的重大进展。在多模态大语言模型展现出的日益增长的能力中，理解和推理真实世界环境的能力尤为关键，它是众多真实世界应用的基本前提。然而，当前评估多模态大语言模型的方法往往难以全面评估这些关键能力。事实上，能够在复杂的环境尺度空间（例如房间空间、建筑空间甚至城市空间）中进行推理，并预测未来和规划行动，对于人类和各种自主智能体在真实物理世界中生存至关重要。为了弥补这些不足，我们提出了一个视觉问答基准测试 SpaCE-Eval（空间推理、常识知识与环境交互），旨在评估多模态大语言模型在真实环境中的推理能力。

    arXiv:2612.33932v1 Announce Type: new  Abstract: Multi-modal Large Language Models (MLLMs) represent a significant advancement in artificial intelligence. Among the growing capabilities exhibited by MLLMs, abilities to understand and reason in real-world environments stand out as particularly vital as a fundamental prerequisite for a wide array of real-world applications. The current methods for evaluating MLLMs often fall short in their ability to comprehensively assess these crucial capabilities. However, being able to reason on complex environment-scale spaces, for example, room spaces, building spaces, and even urban spaces, and to predict the future and plan actions, is essential for humans and various autonomous agents to survive in the real physical world. To address these gaps, we propose a visual-question-answering benchmark, SpaCE-Eval (Spatial Reasoning, Commonsense Knowledge and Environment Interaction), designed to evaluate MLLM's reasoning abilities in real-world environm
    
[^98]: FoGen-QA：一个基于文献的法医遗传学大语言模型评估基准

    FoGen-QA: a literature-grounded benchmark for evaluating large language models in forensic genetics

    [https://arxiv.org/abs/2612.33913](https://arxiv.org/abs/2612.33913)

    本文构建了基于法医遗传学文献的评测基准FoGen-QA（含7,410道多选题和500道开放式问题），结果显示当前大语言模型在闭卷条件下报告具体研究发现的准确率（事实覆盖率0.19-0.43）远低于查阅原始文献的人类专家（0.77）。

    

    法医遗传学研究人员常常需要了解某项特定研究在特定实验条件下的发现。我们开发了FoGen-QA来评估大语言模型（LLM）报告这些发现的准确程度。该基准包含7,410道多选题和500道开放式问题，涵盖一般知识（GK100）和来自单项研究的发现（G400）。我们在无外部检索的闭卷设置下评估了四个开源权重和专有LLM，并在共享子集上与六位法医遗传学研究人员进行了基准对比。在抽样的G400问题上，查阅原始文献的研究人员达到了0.77的事实覆盖率（FCR），远超未经增强的模型（0.15-0.45）。多选题的准确率在48.4%至68.5%之间。在开放式问题上，事实覆盖率（FCR）从GK100上的0.81-0.98下降到G400上的0.19-0.43。混合效应逻辑回归显示，数值……

    arXiv:2612.33913v1 Announce Type: new  Abstract: Forensic genetics researchers often need to know what a particular study found under specific experimental conditions. We developed FoGen-QA to assess how accurately large language models (LLMs) report these findings. The benchmark comprises 7,410 multiple-choice questions and 500 open-ended questions covering general knowledge (GK100) and findings from individual studies (G400). We evaluated four open-weight and proprietary LLMs in a closed-book setting without external retrieval, alongside a benchmark comparison with six forensic genetics researchers on a shared subset. On the sampled G400 questions, researchers consulting the primary literature achieved an FCR of 0.77, far surpassing the unaugmented models (0.15-0.45). Multiple-choice accuracy ranged from 48.4% to 68.5%. On open-ended questions, the fact coverage rate (FCR) decreased from 0.81-0.98 on GK100 to 0.19-0.43 on G400. Mixed-effects logistic regression showed that numerical 
    
[^99]: S1Skills：以检索速度实现LLM裁判级精度的智能体技能选择

    S1Skills: Selecting Agent Skills with LLM-Judge Accuracy at Retrieval Speed

    [https://arxiv.org/abs/2612.33864](https://arxiv.org/abs/2612.33864)

    S1Skills让一个快速的System-I模型在智能体上下文之外读取候选技能并挑选出任务所需技能，达到与LLM裁判相当的精度，同时速度比LLM裁判快31倍、比训练过的检索器快1.4倍，并大幅超越BM25。

    

    LLM智能体需要加载技能（技能打包了指令和脚本），并且必须从共享库中选择技能。真实世界的库由众多来源构建而成，充满噪声：它们把任务所需的技能埋没在大量重叠的、通用的以及近乎重复的技能之中。目前智能体自行做出选择，但在庞大的库中（例如10000个技能），技能的名称和描述已无法全部放进其上下文，因此它必须进行搜索，而搜索常常会遗漏任务所需的技能。我们提出S1Skills：一个快速的System-I模型在智能体上下文之外读取候选技能，并将任务所需的技能移交给智能体，而智能体作为System II只负责执行。在SkillsBench的87个任务以及一个主要来自公开来源的10000技能库上，配备System-I模型Jev的S1Skills的选择精度与LLM裁判相当，但速度快31倍；与经过训练的检索器精度相当且速度是其1.4倍；同时比BM25高出15个点。当它还负责决定移交多少个技能时……（摘要在此处截断）

    arXiv:2612.33864v1 Announce Type: cross  Abstract: LLM agents load skills, which package instructions and scripts, and must choose them from shared libraries. Real libraries, built from many sources, are noisy: they bury a task's skills among overlapping, generic, and near-duplicate ones. Today the agent chooses by itself, but in a sprawling library (e.g., 10,000 skills) the skills' names and descriptions no longer fit in its context, so it must search, and its search often misses the skills the task needs. We propose S1Skills, in which a fast System-I model reads candidates outside the agent's context and hands over the skills a task needs, while the agent, as System II, only executes. On SkillsBench's 87 tasks with a 10,000-skill library drawn mostly from public sources, S1Skills with the System-I model Jev chooses as accurately as an LLM judge but 31x faster, matches a trained retriever at 1.4x its speed, and beats BM25 by 15 points. When it also decides how many skills to hand over
    
[^100]: SyntDiaLLM：面向英语方言的句法感知持续预训练

    SyntDiaLLM: Syntax-aware Continual Pre-training for Dialects of English

    [https://arxiv.org/abs/2612.33838](https://arxiv.org/abs/2612.33838)

    该论文提出 SyntDiaLLM，一种融合下一词预测、多词前瞻与依存树深度监督并采用渐进式方言暴露的句法感知持续预训练方法，显著降低了英语方言上的模型困惑度并提升了零样本任务表现。

    

    我们提出了一种句法感知的方法，用于对英语方言的语言模型进行持续预训练：SYNTDIALLM。该方法结合了下一词预测、多词前瞻（t+2）以及依存树深度监督，并采用渐进式方言暴露策略（分别占训练混合数据的15%、40%和75%）。利用国际英语语料库中的澳大利亚、新加坡、尼日利亚和美国英语语料，我们首先可视化了所关注方言之间的关系。在留出的方言基准测试（每种方言1,000对样本）上，通过三个随机种子的实验，SYNTDIALLM 相比未经适配的基线模型显著降低了困惑度，同时取得了与标准下一词持续预训练（NTP-CPT）相当的偏好准确率。在 GLUE 的 Quora 问答对任务（N=2,000）的零样本评估中，基于 GPT-2 的 SYNTDIALLM 达到了 44.23% 的标准准确率，而原始 GPT-2 为 42.60%，NTP-CPT 为 41.08%。

    arXiv:2612.33838v1 Announce Type: cross  Abstract: We present a syntax-aware approach to continually pre-train language models for dialects of English: SYNTDIALLM. It combines next-token prediction,multi-token lookahead (t + 2),and dependency tree-depth supervision with progressive dialect exposure (15%, 40%, and 75% of the training mix). Utilising the Australian, Singaporean, Nigerian, and US English corpora from the International Corpus of English, we first visualise the relationships between our dialects of interest. Across three random seeds on a held-out dialectal benchmark (1,000 pairs per variety), SYNTDIALLM substantially lowers perplexity relative to unadapted baselines while achieving preference accuracy comparable to standard next-token continual pre-training (NTP-CPT). On zero-shot evaluation on the Quora Question Pairs task from GLUE (N =2,000), SYNTDIALLM on GPT-2 achieves 44.23% standard accuracy compared with 42.60% for base GPT-2 and 41.08% for NTP-CPT. Across Australi
    
[^101]: CRED：用于大语言模型选择性概念抑制的对比残差嵌入解码

    CRED: Contrastive Residual Embedding Decoding for Selective Concept Suppression in Large Language Models

    [https://arxiv.org/abs/2612.33835](https://arxiv.org/abs/2612.33835)

    CRED提出了一种无需修改模型参数的推理时框架，通过对比保留与抑制知识图谱条件下的隐藏状态差异，仅抵消朝向抑制状态的残余分量，从而在API层面实现对大语言模型受限知识的选择性抑制，其效果可媲美重新训练的模型。

    

    在网络规模数据上训练的大语言模型（LLM）不可避免地会保留过时的、私有的或不受欢迎的知识，这引发了人们对隐私、安全性和可靠性的担忧。现有的机器遗忘方法依赖于重新训练或微调，这不仅成本高昂，还存在灾难性遗忘的风险。我们提出了对比残差嵌入解码（CRED），这是一个推理时框架，可在API层面抑制受限知识，而无需修改目标大语言模型的参数。给定一个查询，CRED从保留知识图谱和抑制知识图谱构建检索增强提示，测量原始隐藏状态在多个解码器层中从保留条件状态向抑制条件状态延伸的程度，仅抵消该正向分量，并融合修正后的层进行解码。在TOFU和MUSE-News数据集上，CRED将遗忘集的ROUGE分数降低至与在没有受限数据情况下重新训练的模型相当甚至更低的水平，且提示（摘要原文在此处截断）

    arXiv:2612.33835v1 Announce Type: new  Abstract: Large language models (LLMs) trained on web-scale data inevitably retain outdated, private, or undesired knowledge, raising concerns for privacy, safety, and reliability. Existing unlearning methods rely on retraining or finetuning, which is costly and risks catastrophic forgetting. We propose Contrastive Residual Embedding Decoding (CRED), an inference-time framework for API-level suppression of restricted knowledge that requires no modification to the target LLM's parameters. Given a query, CRED builds retrieval-augmented prompts from retain and suppression knowledge graphs, measures how far the original hidden state extends from the retain-conditioned state toward the suppress-conditioned state in multiple decoder layers, counteracts only that positive component, and fuses the corrected layers for decoding. On TOFU and MUSE-News, CRED lowers forget-set ROUGE to or below that of a model retrained without the restricted data, and prompt
    
[^102]: 决策模型作为裁判是否比其主干模型偏见更少？

    Is a Decision Model a Less Biased Judge Than Its Backbone?

    [https://arxiv.org/abs/2612.33819](https://arxiv.org/abs/2612.33819)

    该研究通过对比Cloudflare的决策模型与其Qwen主干模型，发现决策模型在裁判准确率与主干模型相当的情况下，位置偏见更小、更不易被误导性线索干扰。

    

    语言模型常被用作裁判来从两个答案中挑选更好的一个，但这样的裁判存在偏见。决策模型是一种在语言模型基础上进一步训练得到的模型，它为每个选项返回一个概率，而不是生成文本；训练它的原始模型被称为其主干模型。为了探究决策模型作为裁判是否比其主干模型偏见更少，我们将Cloudflare的Clef-flash与Qwen3.5-9B进行比较，并将Clef与Qwen3.8-27B进行比较。两组比较均使用来自五个基准的3,646个答案对，按两种顺序进行评判，且分别在未改动和加入误导性线索的条件下测试：误导性线索包括“大多数人偏好错误答案”的错误说法、在答案上标注模型名称，或在正确答案中加入无关句子。当从主干模型的第一个token读取其判断时，决策模型的准确率与主干模型大致相当。此外，在答案交换顺序时，决策模型改变选择的频率更低（9B规模下为21.4%对29.9%，27B规模下为12.9%对23.5%），并且受误导的影响更……（原文摘要在此处截断）

    arXiv:2612.33819v1 Announce Type: new  Abstract: Language models are used as judges to pick the better of two answers, but such judges are biased. A decision model is a language model trained further to return a probability for each option instead of writing text; the model it was trained from is its backbone. To find out whether a decision model is a less biased judge than its backbone, we compare Cloudflare's Clef-flash with Qwen3.5-9B, and Clef with Qwen3.8-27B. Both comparisons use 3,646 answer pairs from five benchmarks, judged in both orders, unchanged and with misleading cues: a false claim that most people prefer the wrong answer, model names written on the answers, or an unrelated sentence added to the right answer. When the backbone is read from its first token, the decision model is about as accurate as the backbone. The decision model also changes its pick less often when the answers are swapped (21.4% vs. 29.9% of pairs at 9B, 12.9% vs. 23.5% at 27B), and is misled less by
    
[^103]: 回归根源？基于基础学习者词汇重新思考多语言大语言模型

    Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary

    [https://arxiv.org/abs/2612.33806](https://arxiv.org/abs/2612.33806)

    该论文构建了覆盖105种语言、惠及全球约86.2%非英语人口的基础学习者词汇词典LexCore，据此诊断出多语言大模型分词器对基础词汇的系统性割裂问题，并提出LIFT方法加以干预改进。

    

    多语言大语言模型日益服务于跨语言的用户，然而其分词器却割裂了词汇核心——即学习者最先接触且最为依赖的那些词汇。我们提出了一种以人为中心、基于教学原则的视角，通过LexCore将大语言模型词汇与语言学习者词汇联系起来。LexCore是一个涵盖105种语言的基础学习者词汇词典，覆盖全球约86.2%的非英语使用人口。利用LexCore，我们对多语言大语言模型进行了从诊断到干预的全面研究。在涵盖53种语言和10种分词器的实验中，我们发现分词器会割裂大多数基础学习者词汇，且在不同资源水平、文字系统和语系之间存在系统性差异。在双语检索任务中，词汇定位能力随目标词所需子词片段数量的增加而退化，这在低资源语言中尤为明显，由此引出了加性嵌入组合的思路。基于这些发现，我们提出了LIFT，……

    arXiv:2612.33806v1 Announce Type: cross  Abstract: Multilingual large language models increasingly serve users across languages, yet their tokenizers fragment the lexical core: the words learners encounter first and rely on most. We introduce a human-centered and pedagogically grounded perspective connecting LLM vocabulary to language learner vocabulary through LexCore, a 105-language foundational learner-vocabulary lexicon covering approximately 86.2% of the world's non-English-speaking population. Using LexCore, we study multilingual LLMs from diagnosis to intervention. Across 53 languages and 10 tokenizers, we show that tokenizers fragment most foundational learner vocabulary, with systematic disparities across resource levels, scripts, and language families. In bilingual retrieval, lexical grounding degrades as target words require more subword pieces, especially for lower-resource languages, motivating additive embedding composition. Building on these findings, we introduce LIFT, 
    
[^104]: LLM评审中的动机化思维链与审查减弱

    Motivated Chain-of-Thought and Reduced Scrutiny in LLM Judges

    [https://arxiv.org/abs/2612.33793](https://arxiv.org/abs/2612.33793)

    即使被明确要求公正评估，LLM评审器仍会依据推理来源的价值观立场而改变评判标准——来源立场相悖时更倾向于将相同的推理判定为“不可靠”，来源一致时审查力度反而降低，且该偏移在多个模型家族上均得到复现。

    

    自动评审器正被越来越多地用于评估推理过程，其隐含假设是：无论推理出自何人之手，评审都应采用同一标准。我们为每个案例固定一条思维链，并将完全相同的文本回放给八个处于不同条件设定下的LLM审计员，仅改变其中一行标明推理来源的文字。其中四位审计员持有与决策相关的价值观，另外四位持有正交价值观作为对照组。无归因基线用于区分审计员对“存在归因”的普遍反应与对“具体来源”的反应。结果显示，被明确要求进行公正推理的审计员——即实践中最常选用的配置——在八个配置中表现出最大的依赖来源的评判偏移：当来源与其价值观相悖时，它将相同推理判定为“不可靠”的频率比来源一致时高出26.3个百分点；而当来源与其价值观一致时，其审查力度反而低于未标明任何来源时的水平。该偏移在另外两个模型家族上得到复现，偏移幅度分别为32.2和41.2个百分点。

    arXiv:2612.33793v1 Announce Type: new  Abstract: Automated judges are increasingly used to evaluate reasoning, assuming they apply the same standard regardless of who produced it. We freeze one chain of thought per case and replay the identical text to eight differently conditioned LLM auditors, varying a single line that names its source. Four auditors hold values relevant to the decision and four hold orthogonal values as controls. A no-attribution baseline separates a generic response to attribution from a response to which source it is. The auditor instructed to reason even-handedly, the configuration a practitioner would reach for, shows the largest source-dependent shift of the eight. It calls identical reasoning unsound 26.3 points more often when the source opposes its values than when the source agrees, and under an agreeing source it scrutinizes less than it does with no source named. The shift replicates on two further model families, at 32.2 and 41.2 points. The three famil
    
[^105]: 更短的回答并不意味着更少的生成：提示词级成本控制的通道分离分析

    Shorter Answers Do Not Imply Less Generation: A Channel-Separated Analysis of Prompt-Level Cost Controls

    [https://arxiv.org/abs/2612.33786](https://arxiv.org/abs/2612.33786)

    论文通过对19种提示词约束、43.2万次调用分离测量“答案”与“隐性推理轨迹”两个生成通道，发现缩短回答的指令并不减少总生成量——19种约束中8种在不减少（5种甚至增加）计费推理轨迹的情况下缩短答案，最极端的“不要逐步推理”将答案压至基线0.38倍却使总生成量升至1.17倍。

    

    当从业者在推理模型的提示词中加入诸如“请简短”或“不要逐步推理”之类的指令时，返回的答案确实会变短，但模型同时还会产生一段虽然计费却对提示词作者不可见的推理轨迹。我们提出这样一个问题：更短的回答是否真的意味着更少的总生成量。我们在19种提示词约束、432,000次调用中分别记录这两个通道，并将每个比率与基于重复执行未更改提示词所构建的零基线进行校准，结果发现了一种系统性的分离现象：19种约束中有8种在不减少推理轨迹的情况下缩短了答案，而有5种反而增加了推理轨迹。最尖锐的案例是“不要逐步推理”，它将答案削减至基线的0.38倍，却使总生成量升至1.17倍。明确点名所针对计算的指令也并没有更好，在减少和增加其所针对通道之间均匀分布。在已部署的智能体摘要系统重放片段上的实验……（原文摘要在此处截断）

    arXiv:2612.33786v1 Announce Type: new  Abstract: When practitioners add directives like be brief or no step-by-step reasoning to a reasoning-model prompt, the returned answer gets shorter, but the model also produces a reasoning trace that is billed yet invisible to the prompt author. We ask whether a shorter answer actually implies less total generation. Recording the two channels separately across 19 prompt constraints and 432,000 calls, and calibrating every ratio against a null built from repeated executions of the unchanged prompt, we find a systematic dissociation in which 8 of 19 constraints shorten the answer without reducing the reasoning trace, and 5 increase it. The sharpest case is no step-by-step reasoning, which cuts the answer to 0.38 of baseline while raising total generation to 1.17. Instructions that explicitly name the computation are no better, splitting evenly between reducing and increasing the channel they address. On replayed episodes of a deployed agentic summa
    
[^106]: 柏拉图之钥：语言模型的共享几何结构

    Plato's Key: The Shared Geometry of Language Models

    [https://arxiv.org/abs/2612.33762](https://arxiv.org/abs/2612.33762)

    提出“柏拉图之钥”——一种仅由中心化、正交对齐和均匀缩放组成的闭式仿射映射，使一个冻结的LLM能直接使用另一个LLM的隐藏状态，在12个模型上保留72.5%的迁移准确率，并支持无需中间模型运行的跨模型传递组合。

    

    柏拉图表征假说认为，独立训练的神经网络会收敛到对现实的共享表征。如果是这样，一个简单的仿射映射能否让一个冻结的大型语言模型（LLM）在推理时将另一个模型的隐藏状态当作自己的来使用？我们提出了“柏拉图之钥”（Plato's Key），这是一种供体LLM与受体LLM之间的闭式仿射映射，仅由中心化、正交对齐和均匀缩放构成。在涵盖八个模型家族、参数量从1.5B到27B的12个基础LLM上，柏拉图之钥能够迁移留存事实的表征，保留中位数72.5%的模型内迁移准确率，并与岭回归和多层感知机等更具表达力的映射方法表现相当。柏拉图之钥还能在模型三元组 A→B→C 上进行传递性组合，在无需运行 B 的情况下达到直接 A→C 准确率的97.9%，并能恢复受体模型在零样本提示下无法回忆的存储事实（原文在此处截断）。

    arXiv:2612.33762v1 Announce Type: cross  Abstract: The Platonic Representation Hypothesis posits that independently trained neural networks converge toward a shared representation of reality. If so, can a simple affine map enable one frozen large language model (LLM) to use another's hidden state as its own during inference? We introduce Plato's Key, a closed-form affine map between a donor and a recipient LLM consisting only of centering, orthogonal alignment, and uniform scaling. Across 12 base LLMs spanning eight families and 1.5B-27B parameters, Plato's Key transfers representations of held-out facts, retaining a median 72.5% of within-model transfer accuracy and performing on par with more expressive maps such as ridge regression and multilayer perceptrons. Plato's Key also composes transitively across model triples $A \to B \to C$ at 97.9% of direct $A \to C$ accuracy without running $B$, and recovers stored facts a recipient fails to recall on a zero-shot prompt, which we call d
    
[^107]: 罕见病基因优先级排序基准中的标注重叠与文献级依赖性：一个应用于检索增强语言模型系统的评估框架

    Annotation overlap and publication-level dependence in rare-disease gene-prioritisation benchmarks: an evaluation framework applied to a retrieval-augmented language-model system

    [https://arxiv.org/abs/2612.33757](https://arxiv.org/abs/2612.33757)

    该论文提出了一个评估框架，用于量化罕见病基因优先级排序基准中的标注重叠问题并按源文献聚类统计推断，发现73.1%的病例存在标注重叠，且读取这些标注的工具（如LIRICAL）在重叠病例上准确率显著下降（从0.978降至0.777）。

    

    arXiv:2612.33757v1 公告类型：cross 摘要：临床AI基准测试，包括罕见病基因优先级排序的基准测试，通常转录自已发表的病例报告，而这些报告可能已经被整理进被评估工具所读取的知识资源中；即使每篇文献仅贡献一个病例，这一问题也依然重要。当多个病例来自同一篇文献时，它们之间也不再相互独立。我们提出了一个评估框架，用于测量每个病例的标注重叠程度，并在源文献层面对统计推断进行聚类。在来自415篇文献的1047个Phenopacket Store病例上（使用50个候选基因列表），我们评估了Exomiser、LIRICAL、一个无模型的表型相似性排序器、GenoAgent（一种检索增强的智能体系统）及其无检索的语言模型对照组，并根据致病疾病的HPO标注是否引用了源文献对top-1准确率进行分层分析。标注重叠影响了73.1%的病例。读取这些标注的LIRICAL在重叠病例上的准确率从0.978降至0.777。

    arXiv:2612.33757v1 Announce Type: cross  Abstract: Clinical AI benchmarks, including those for rare-disease gene prioritisation, are often transcribed from published case reports that may already be curated into the knowledge resources the evaluated tools read; this matters even when each publication contributes one case. When several cases share a publication, they are also not independent. We present an evaluation framework that measures this annotation overlap per case and clusters statistical inference on source publication. On 1047 Phenopacket Store cases from 415 publications (50-gene candidate lists), we evaluated Exomiser, LIRICAL, a model-free phenotype-similarity ranker, GenoAgent (a retrieval-augmented agentic system) and its no-retrieval language-model control, stratifying top-1 accuracy by whether the causal disease's HPO annotations cite the source publication. Overlap affected 73.1% of cases. LIRICAL, which reads those annotations, fell from 0.978 to 0.777 on overlap-abs
    
[^108]: 空框决定审计：基于字段所支撑的决策来评估视觉语言表单阅读器

    Empty Boxes Decide the Audit: Scoring Vision-Language Form Readers on the Decision Their Fields Feed

    [https://arxiv.org/abs/2612.33752](https://arxiv.org/abs/2612.33752)

    该论文提出对开源视觉语言表单阅读器进行“字段抽取”与“下游审计决策”的双重预注册评估，发现决定审计成败的是模型对空框的识别能力而非已填写框的准确率，且仅需在提示中加入一句允许回答“空”的话即可使审计完全正确的页数成倍提升。

    

    文档抽取的评估通常只计有内容的框。我在同一批合成的 I-9 表格页面上对开源视觉语言模型进行了两次评分：一次评其读取的字段，一次评由确定性规则预言机（oracle）从这些读取结果推导出的审计。两项研究均在其测试随机种子生成之前完成预注册。第一项研究中，在 240 页数据、提问对空框保持沉默（未提示可回答空）的条件下，三个 7B 至 8B 的阅读器对已填写框的匹配率达到 0.998 至 0.999，但对空框仅为 0.262 至 0.385；由读取结果推导出的审计分别在 7、96、24 页上完全正确，而作为“每页均通过”的下限基线为 60 页。当提示中加入一句允许回答"EMPTY（空）"的话后，审计分别在 102、208、210 页上完全正确。第二项研究中，在 120 页第二种版式的新表单上并加入一个 32B 阅读器，无该句提示时审计分别在 17、77、47、104 页上完全正确，加入该句后为 102、118、98、119 页（下限为 36 页）。事后分析显示，审计错误集中在四个字段组，主要是被写入未使用列表列的文件标题；纠正每……（原文摘要在此处截断）

    arXiv:2612.33752v1 Announce Type: new  Abstract: Document extraction is usually scored on the boxes that have something in them. I score open vision-language models twice on the same synthetic Form I-9 pages: on the fields they read, and on the audit a deterministic rules oracle derives from those readings. Two studies, each registered before its test seed existed. On 240 pages under a question silent on empty boxes, three 7B to 8B readers matched 0.998 to 0.999 of filled boxes and 0.262 to 0.385 of empty boxes, with derived audits exact on 7, 96, 24 pages, against 60 for a floor that passes every page. With one sentence allowing the answer EMPTY the audits were exact on 102, 208, 210 pages. On 120 fresh forms in a second layout, with a 32B reader added, audits were exact on 17, 77, 47, 104 pages without such a sentence and 102, 118, 98, 119 with it (floor 36). Post hoc, the audit errors sit in four field groups, chiefly document titles written into unused List columns; correcting ever
    
[^109]: 语言模型如何结合多种绑定机制

    How Language Models Combine Multiple Binding Mechanisms

    [https://arxiv.org/abs/2612.33725](https://arxiv.org/abs/2612.33725)

    这篇论文揭示了语言模型在最终token残差流中通过三个可分离、可单独操纵的低秩子空间（位置、词汇、反射）实现实体绑定，并由相同的检索头读取所有子空间、将注意力分别引导至各机制目标并组合成最终答案。

    

    语言模型必须在上下文中将实体绑定在一起，以便之后检索相关信息，例如记住某个人居住在哪座城市。先前的研究已经确立了模型用于此类检索的三种机制（位置、词汇和反射），但尚未解决底层绑定信号存储在哪里以及它们如何组合成答案的问题。在这项工作中，我们分离出了最终token残差流中每种机制所使用的低秩子空间，并证明这些子空间可以被单独操纵。此外，通过将检索头的注意力分解为各子空间的贡献，我们表明相同的检索头会读取所有三个子空间，每个子空间将注意力引导至其对应机制的目标，而对单个子空间的干预能够选择性地重定向注意力以及模型的最终输出。最后，我们对子空间本身进行了研究：位置子空间主要编码事实的顺序，而词汇子空间……（原文截断）

    arXiv:2612.33725v1 Announce Type: cross  Abstract: Language models must bind entities together in context to later retrieve relevant information, for example when remembering which city a person lives in. Prior work has established three mechanisms (positional, lexical, and reflexive) that models use for this retrieval, but left open where the underlying binding signals are stored and how they are combined into an answer. In this work, we isolate the low-rank subspaces of the final token residual stream used by each mechanism and show that they can be individually manipulated. Further, by decomposing the attention of retrieval heads into per-subspace contributions, we show that the same heads read all three subspaces, each directing attention to its mechanism's target, with interventions on individual subspaces selectively redirecting attention and the model's final output. Finally, we examine the subspaces themselves: the positional subspace primarily encodes fact order, while the lex
    
[^110]: 使用AI智能体自动化收集职业监管数据

    Automated Collection of Data on Occupational Regulation Using AI Agents

    [https://arxiv.org/abs/2612.33717](https://arxiv.org/abs/2612.33717)

    该论文利用AI智能体以各相关国家语言自主搜索网络，构建了覆盖48个司法管辖区53个职业、共2,544个职业×国家组合的职业准入监管结构化数据集，并附带引用相关立法的研究报告。

    

    背景：关于职业准入监管的详细且可比对的数据几乎不存在，尤其是在欧盟，而人工收集这些数据需要数年时间。数据：我们提出了一个关于准入监管的数据集，涵盖48个司法管辖区的53个职业，共计2,544个“职业×国家”组合。对于每一组组合，该数据集以结构化格式描述了监管制度、资格认证路径、专属执业活动及其他准入要求，并附带一份引用相关立法的研究报告。方法：这些数据由AI智能体收集，它们以相关国家的语言自主搜索网络。研究结果随后被转换为一个统一的数据模型，该模型区分每个组合内部的各种监管制度（包括许可监管和未监管情形），并对每种制度描述其监管机制（授权类型、强制性行业协会成员资格）及资格要求等。

    arXiv:2612.33717v1 Announce Type: cross  Abstract: Context: Detailed and comparable data on entry regulation in the professions are almost non-existent, particularly in the EU, and collecting them manually takes years.   Data: We present a dataset on entry regulation covering 53 professions in 48 jurisdictions, a total of 2,544 profession x country pairs. For each pair, it describes the regulatory regimes, qualification tracks, reserved activities and other entry requirements in a structured format, accompanied by a research report with references to the relevant legislation.   Method: The data were collected by AI agents that independently searched the web in the language of the country concerned. The findings were then converted into a unified data model, which distinguishes the individual regulatory regimes within each pair, both licensed and unregulated, and describes for each of them the mechanism of regulation (type of authorization, mandatory chamber membership), the qualificati
    
[^111]: 仿射概念场：激活引导的统一框架

    Affine Concept Fields: A Unified Framework for Activation Steering

    [https://arxiv.org/abs/2612.33654](https://arxiv.org/abs/2612.33654)

    该论文提出“仿射概念场”这一统一理论框架，将概念变化建模为围绕极点或极轴组织的仿射向量场，从而统一解释了圆、螺旋等非线性概念流形的成因，为激活引导方法提供了更通用的理论基础。

    

    激活引导一直被认为是在推理阶段控制语言模型的一种有前景的方法，通常通过添加一个恒定向量来实现。然而，恒定平移甚至可能产生相反的效果，将激活推离目标。表示学习研究为此提供了一种解释：许多概念位于非线性流形上，例如圆、螺旋和圆锥。这催生了一些非线性引导方法，但它们通常假设特定的几何结构或拟合局部曲线，缺乏一个能够扩大适用范围的概念变化的通用模型。我们提出了一个基于概念组合性与线性可读性的统一理论框架：概念变化遵循围绕极点或极轴组织的仿射向量场。由此，所观察到的流形表现为该向量场在不同谱和漂移条件下流的轨迹。在该框架中，线性表示假设对应于极点……

    arXiv:2612.33654v1 Announce Type: new  Abstract: Activation steering has been considered a promising way to control language models at inference time, typically by adding a constant vector. However, constant translation can even have the opposite effect, pushing activations away from the target. Representation studies offer one explanation, showing that many concepts lie on nonlinear manifolds such as circles, helices, and cones. This spurs nonlinear steering methods, yet they typically assume a specific geometry or fit local curves, and lack a general model of concept change that would broaden their applicability. We propose a unified theoretical framework based on the composition and linear readability of concepts: concept change follows an affine vector field organized around a pole or polar axis. As a result, observed manifolds emerge as trajectories of its flow under different spectra and drifts. In this framework, the linear representation hypothesis is the limit where the pole r
    
[^112]: UConStance：从话语级到证据支撑的用户级对话立场检测

    UConStance: From Utterance-Level to Evidence-Grounded User-Level Conversational Stance Detection

    [https://arxiv.org/abs/2612.33653](https://arxiv.org/abs/2612.33653)

    该论文提出了首个用户级对话立场检测基准UConStance，将立场检测从孤立话语扩展到基于跨轮次用户自身话语证据的整体立场，并系统评估了七个大语言模型在该任务上的表现。

    

    对话立场检测旨在理解讨论中对特定目标的态度，然而要理解用户的整体立场，需要跨轮次识别证据，而不是仅依据孤立的话语。然而，现有研究大多集中于对预定义话题或实体的话语级立场检测，对用户在对话中的整体立场及其证据的探索不足。为填补这一空白，我们提出了UConStance，这是一个用户级对话立场检测基准，包含2,250段对话、204,803条话语、10,328个标注用户和19,648条证据标注。UConStance使用来自社交媒体讨论的自然语言主张作为目标，标注用户在整个对话中的整体立场，并将该立场锚定（ground）在用户自己的话语证据上。我们在多种输入设置下评估了七个大语言模型（LLM），以系统地评估其在用户级任务上的能力。

    arXiv:2612.33653v1 Announce Type: new  Abstract: Conversational stance detection aims to interpret attitudes toward specific targets in discussions, yet understanding a user's overall stance requires identifying evidence across turns rather than in an isolated utterance. However, existing studies largely focus on utterance-level stance toward predefined topics or entities, leaving users' overall stances in the conversation and their evidence underexplored. To address this gap, we introduce UConStance, a user-level conversational stance detection benchmark containing 2,250 conversations, 204,803 utterances, 10,328 annotated users, and 19,648 evidence annotations. UConStance uses natural-language claims from social-media discussions as targets, annotates a user's overall stance across the conversation, and grounds a stance in the user's own utterances. We evaluate seven large language models (LLMs) under multiple input settings to systematically evaluate their capabilities in user-level 
    
[^113]: PAVER：将多LLM一致性转化为更高产出的生物医学审核队列

    PAVER: Turning Multi-LLM Agreement into Higher-Yield Biomedical Review Queues

    [https://arxiv.org/abs/2612.33629](https://arxiv.org/abs/2612.33629)

    PAVER是一种轻量级有监督打分器，通过结合多LLM评审团支持度与无金标候选元数据来预测生物医学实体候选的语料库惯例兼容性，显著优于投票和共识聚合方法，使专家审核队列能更早、更高产出地呈现有效候选。

    

    多LLM（大语言模型）抽取往往会涌现出超出专家审核能力的生物医学实体候选，因此审核顺序至关重要。原始票数统计会将不同的候选打成平手，而严格的一致性共识则会丢弃有效的少数派提及。我们提出了PAVER（面向实体审核的评审团感知验证），这是一个轻量级的有监督打分器，它将评审团支持度与无需金标的候选元数据（提及形式、表面可用性和实体类型）相结合，以预测候选与语料库惯例的兼容性。在我们包含2,500篇文档中八个LLM生成的23,700条对齐候选行的五语料库基准测试上，PAVER-base超越了投票法、概率聚合器和零样本LLM验证。在审核1,275条时，它挖掘出1,207条与语料库兼容的行，而四人一致性方法仅找到1,015条（误报减少74%），且其优势在超越全体一致的情形以及精确跨度对齐条件下依然存在。与BiomedBERT的等权重融合将AUROC从0.933提升至0.949（与匹配的Full版本结合时达到0.953）……

    arXiv:2612.33629v1 Announce Type: new  Abstract: Multi-LLM extraction often surfaces more biomedical entity candidates than experts can review, making review order consequential. Raw vote counts tie distinct candidates, while strict consensus drops valid minority mentions. We introduce PAVER (Panel-Aware Verification for Entity Review), a lightweight supervised scorer combining panel support with gold-free candidate metadata (mention form, surface availability, and entity type) to predict corpus-convention compatibility. On our five-corpus benchmark of 23,700 aligned candidate rows from eight LLMs across 2,500 documents, PAVER-base beats voting, probabilistic aggregators, and zero-shot LLM verification. At 1,275 reviews, it surfaces 1,207 corpus-compatible rows versus 1,015 for agreement-of-four (74% fewer false positives), with gains persisting beyond unanimity and under exact-span alignment. Equal-weight fusion with BiomedBERT lifts AUROC from 0.933 to 0.949 (0.953 with matched Full 
    
[^114]: 在Token冲突处切分，保留将被读取的内容：面向稀疏注意力的可学习第一阶段KV压缩

    Cut Where Tokens Conflict, Keep What Will Be Read:Learned First-Stage KV Compression for Sparse Attention

    [https://arxiv.org/abs/2612.33628](https://arxiv.org/abs/2612.33628)

    该论文提出一种可学习的第一阶段KV压缩方法：在token键值冲突处切分合并边界、按边际收益跨层与头分配预算、用写入时评分器保留一半精确token，使冻结模型在8倍压缩下仍能保留查询未来会读取的信息并超越DMC-s基线。

    

    压缩稀疏注意力首先将键值缓存压缩为更少的条目，然后仅读取查询所需的条目；第二阶段只能检索第一阶段所保留的内容，然而第一阶段通常以固定步长对token进行池化。我们研究在精确条目预算下对冻结模型进行的第一阶段压缩，该方法在文本阅读过程中以因果方式应用，且无需预先知道问题。我们的方法在合并会混合键值相互冲突的token之处放置运行边界，并通过边际收益在层与注意力头之间共享预算；将一半预算保留为精确token，这些token由一个写入时评分器选择，该评分器利用token的隐藏状态及其在精确窗口内已接收到的注意力；其余token则由针对每种布局重新训练的合并器进行合并，每个对照设置亦采用同样方式。在Qwen3-8B和Llama-3.1-8B上进行8倍压缩的实验中，在数据产生前即已冻结且仅评判一次的确认实验里，该方法超越了DMC-s（摘要原文在此处截断）。

    arXiv:2612.33628v1 Announce Type: new  Abstract: Compressed sparse attention first compresses the key-value cache into fewer entries and then reads only the entries a query needs; the second stage can only retrieve what the first preserved, yet the first stage usually pools tokens at a fixed stride. We study first-stage compression of a frozen model under an exact entry budget, applied causally while the text is read and without knowing the question. Our method places run borders where merging would mix tokens with conflicting keys and values, sharing the budget across layers and heads by marginal gain; keeps half of the budget as exact tokens chosen by a write-time scorer that uses the token's hidden state and the attention it has already received inside the exact window; and merges the rest with a merger retrained for each layout, also for every control. On Qwen3-8B and Llama-3.1-8B at 8x compression, in confirmations frozen before their data existed and judged once, it beats a DMC-s
    
[^115]: Videopus：面向长时程视频理解的并行多模态证据搜寻

    Videopus: Parallel Multimodal Evidence Seeking for Long-Horizon Video Understanding

    [https://arxiv.org/abs/2612.33620](https://arxiv.org/abs/2612.33620)

    Videopus提出了一种多智能体框架，通过编排器将源自同一证据状态的检查任务并行分配给区间执行器，并聚合带回传视觉证据的结构化局部发现，从而提升长时程视频理解中稀疏证据定位与细粒度推理的能力。

    

    长时程视频理解要求模型在漫长的时间轴上定位稀疏的证据，同时保留进行准确推理所需的视觉细节。现有的智能体系统通常按顺序检查候选区间，并反复处理交互历史。此外，局部观察通常以文本形式进行总结，这使得全局推理器难以验证细粒度的视觉细节，也难以关联跨区间的证据。我们提出了Videopus，这是一个多智能体框架，其中编排器协调针对特定区间的执行器。该框架包含两个组件：并行任务生成将源自同一证据状态的检查任务分组为可并发执行的批次；多模态证据聚合则返回结构化的局部发现，并附带从每个执行器输入中筛选出的紧凑支持视觉集合。编排器利用这些证据来消解歧义描述并比较物体……

    arXiv:2612.33620v1 Announce Type: cross  Abstract: Long-horizon video understanding requires models to locate sparse evidence across extended timelines while preserving the visual detail needed for accurate reasoning. Existing agentic systems often inspect candidate intervals sequentially, repeatedly processing an interaction history. Moreover, local observations are usually summarized in text, making it difficult for the global reasoner to verify fine-grained visual details or connect evidence across intervals. We introduce Videopus, a multi-agent framework in which an Orchestrator coordinates interval-specific Executors. It has two components. Parallel Task Spawn groups inspections derived from the same evidence state into a concurrently executable batch. Multimodal Evidence Aggregation returns structured local findings with a compact set of supporting visuals selected from each Executor's input. The Orchestrator uses this evidence to resolve ambiguous descriptions and compare object
    
[^116]: 超越正确性：度量大型语言模型中的推理多样性

    Beyond Correctness: Measuring Reasoning Diversity in Large Language Models

    [https://arxiv.org/abs/2612.33618](https://arxiv.org/abs/2612.33618)

    该论文提出“推理多样性”这一新评估维度，并构建了包含7,626个解答、涵盖71种策略的数学推理策略语料库MaRS，训练出按解题策略而非表面形式表示解答的编码器，弥补了传统正确性指标无法衡量解题策略多样性的不足。

    

    推理基准目前主要通过基于正确性的指标（如 pass@k）进行评估，这类指标衡量的是模型能否解决问题，却无法反映其解答是否采用了不同的策略，例如用因式分解或求根公式来解同一个一元二次方程。本文将这一长期被忽视的维度称为“推理多样性”：即用多种有效方法解决同一问题的能力。现有的自动评估指标大多只能捕捉表面上的差异，而人工或 LLM 判断则需要对每个解答单独进行新的推理，且无法形成共享的策略表示。为此，作者转而学习一个按策略组织的嵌入空间：他们构建了数学推理策略语料库，其中包含 7,626 个在统一分类体系（涵盖 71 种策略）下标注的解答，并用该语料库训练了一个编码器，使其能够依据解题策略而非问题内容或表面形式来表示解答。该编码器在问题内表现优于所有嵌入基线，并带来了显著提升。

    arXiv:2612.33618v1 Announce Type: cross  Abstract: Reasoning benchmarks are evaluated primarily with correctness-based metrics such as pass@k, which measure whether a model can solve a problem but not whether its solutions use different strategies, e.g., solving a quadratic equation by factoring or by the quadratic formula. We study this overlooked dimension as reasoning diversity: the ability to solve the same problem in multiple valid ways. Automatic metrics mostly capture surface variation, while human and LLM judgments require a new inference per solution and yield no shared strategy representation. We instead learn a strategy-organized embedding space. We introduce the Mathematical Reasoning Strategies corpus (MaRS), 7,626 solutions labeled under a shared taxonomy of 71 strategies, and use it to train an encoder that represents solutions by strategy rather than problem content or surface form. Our encoder outperforms all embedding baselines within problems and substantially improv
    
[^117]: DP-Diffuse：面向掩码扩散语言模型的差分隐私推理

    DP-Diffuse: Differentially Private Inference for Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.33609](https://arxiv.org/abs/2612.33609)

    该论文提出 DP-Diffuse，首次针对掩码扩散语言模型（如 LLaDA 和 Dream）实现差分隐私推理，通过对每个去噪步骤的两项决策施加差分隐私，在保证隐私预算可控的同时显著降低了隐私改写的计算与延迟开销。

    

    敏感文本正越来越多地由外部模型和服务处理。常见的保护措施——删除个人可识别信息（PII）——会在文本中留下仍可能泄露被删内容的周围标记，而删除更多标记则会破坏实用性。使用本地语言模型进行改写可以保留实用性，但无法控制有多少隐私信息进入输出。差分隐私推理（DPI）提供了这种控制：改写对私有输入的敏感性受数据所有者设定的预算 ε 所限制。其代价是计算量与延迟，因为模型必须为每个文档进行生成，而自回归模型每次前向传播只能输出一个标记。掩码扩散语言模型（如 LLaDA 和 Dream）每次传播可提交多个标记，但目前尚未针对它们开发 DPI。我们提出 DP-Diffuse，它使每个去噪步骤中的两项决策都满足差分隐私，并将其组合（摘要原文在此处截断）。

    arXiv:2612.33609v1 Announce Type: cross  Abstract: Sensitive text is increasingly processed by external models and services. The common safeguard, removing Personally Identifiable Information (PII), leaves surrounding tokens that can still reveal what was removed, and removing more of them destroys utility. Paraphrasing with a local language model preserves utility but gives no control over how much private information reaches the output. Differentially private inference (DPI) provides this control: the sensitivity of the paraphrase to the private input is bounded by a budget {\epsilon} that the data owner sets. Its cost is compute and latency, since a model must generate every document and autoregressive models emit one token per forward pass. Masked diffusion language models such as LLaDA and Dream commit multiple tokens per pass, but DPI has not been developed for them. We introduce DP-Diffuse, which makes both decisions of each denoising step differentially private and composes the
    
[^118]: 语言模型能够进行归纳式预测吗？

    Can language models forecast inductively?

    [https://arxiv.org/abs/2612.33534](https://arxiv.org/abs/2612.33534)

    本研究通过真实预测市场与受控合成环境的一系列实验证明，语言模型在进行判断性预测时能够归纳式地从稀疏证据中恢复预测性关系、连贯地更新信念并将所学迁移到新情境，而非仅依赖基础比率或表面线索。

    

    判断性预测是指对选举或地缘政治冲突等不确定事件进行预测，这类事件往往缺乏充足的历史数据。一个关键挑战在于归纳：预测者必须从稀疏的证据和背景知识中进行泛化，以推断现有证据如何预示未来结果。在本研究中，我们考察语言模型（LM）在进行预测时是否能够恢复并利用这类预测性关系，而不是仅仅依赖基础比率或表面线索。通过一系列涵盖真实世界预测市场和受控合成环境的实验，我们测试了模型是否能够：1）连贯地更新其信念；2）正确地恢复预测性关系；3）将所学内容迁移到新的情境中。我们的结果为上述每一种能力都提供了证据：模型会根据因果相关的证据有选择地更新预测，并在观测数据有限时利用背景信息来推断预测性关系……

    arXiv:2612.33534v1 Announce Type: new  Abstract: Judgmental forecasting involves predicting uncertain events like elections or geopolitical conflicts where abundant historical data is lacking. A key challenge is induction: forecasters must generalize from sparse evidence and contextual knowledge to infer how available evidence predicts future outcomes. Here, we investigate whether language models (LMs) recover and use such predictive relationships when forecasting, rather than relying on base rates or surface cues. Across a battery of experiments spanning real-world prediction markets and controlled synthetic environments, we test whether models: 1) update their beliefs coherently; 2) correctly recover predictive relationships, and 3) transfer what they learn to new settings. Our results provide evidence for each capability. Models selectively update their forecasts in response to causally relevant evidence, use contextual information to infer predictive relationships when observations
    
[^119]: FrontierSpatial：大型多模态模型空间推理的整体评估

    FrontierSpatial: Holistic Evaluation of Spatial Reasoning in Large Multimodal Models

    [https://arxiv.org/abs/2612.33522](https://arxiv.org/abs/2612.33522)

    FrontierSpatial是一个整合22个数据集、涵盖65个细粒度空间推理任务的大型多模态模型统一评估基准，并配有自动化数据策展、评估和错误分析工具，可对16个最先进的MLLM进行全面且可复现的评估。

    

    空间推理是智能系统的基础，但其在多模态大语言模型（MLLM）中的评估仍然分散在测试孤立技能的狭窄基准之中。我们提出了FrontierSpatial，这是一个面向大规模空间推理的统一基准与评估框架。我们将22个现有数据集整合为7,838个问题并配以11,825张图像，组织为7个类别、19个子类别和65个细粒度任务，涵盖物理、几何、知识驱动、关系/因果、时间、定量和感知推理。除基准之外，我们还提供了：（1）一个自动化数据策展流水线，将超过60,000个源实例（其中50,000个被纳入流水线）提炼为平衡数据集，并可推广至其他领域；（2）一个自动化评估工具，用于对16个最先进的MLLM进行可复现的评估；（3）一个自动化错误分析工具，用于细粒度诊断（摘要在此处被截断）。

    arXiv:2612.33522v1 Announce Type: cross  Abstract: Spatial reasoning is foundational to intelligent systems, yet its evaluation in multi-modal large language models (MLLMs) remains fragmented across narrow benchmarks that test isolated skills. We introduce FrontierSpatial, a unified bench- mark and evaluation framework for large-scale spatial reasoning. We consolidate 22 existing datasets into 7,838 questions paired with 11,825 images, organizedinto 7 categories, 19 sub-categories, and 65 fine-grained tasks spanning physical,geometric, knowledge-grounded, relational/causal, temporal, quantitative, and perceptual reasoning. Beyond the benchmark, we provide (1) an automated curation pipeline that distills over 60,000 source instances (50,000 admitted to the pipeline) into a balanced dataset and generalizes to other domains, (2) an automated evaluation harness for reproducible assessment of 16 state-of-the-art MLLMs, and (3) an automated error-analysis harness for fine-grained diagnosis a
    
[^120]: 大语言模型在阿拉伯语内容上的可靠性如何？幻觉综述

    How Reliable Are LLMs on Arabic Content? A Survey of Hallucination

    [https://arxiv.org/abs/2612.33513](https://arxiv.org/abs/2612.33513)

    本文是一篇系统综述，梳理了大语言模型在阿拉伯语内容生成中的幻觉问题研究现状，填补了幻觉研究长期偏重英语而忽视阿拉伯语的空白。

    

    大语言模型（LLM）的出现重塑了自然语言生成（NLG）的格局，将高质量文本生成能力从英语扩展到包括阿拉伯语在内的多种语言。尽管LLM取得了突破性进展，但它们仍然容易产生幻觉，即生成虚假的、扭曲的或缺乏依据的信息，这对AI生成内容的可靠性和可信度构成了重大挑战。尽管幻觉已成为一个活跃的研究领域，但现有研究工作主要集中于英语，阿拉伯语方面的研究相对不足。本综述整合了关于LLM生成的阿拉伯语内容中幻觉问题的相关文献，为当前研究现状提供了全面的视角，并指出了未来研究的关键机遇。该综述首先考察了阿拉伯语NLG中幻觉的特征，随后分析了现有的……

    arXiv:2612.33513v1 Announce Type: new  Abstract: The emergence of large language models (LLMs) has reshaped the landscape of natural language generation (NLG), extending high-quality text-generation capabilities beyond English into many languages, including Arabic. Despite the breakthroughs of LLMs, they remain susceptible to hallucination, which is the generation of fabricated, distorted, or unsupported information and poses a major challenge to the reliability and trustworthiness of AI-generated content. Although hallucination has become an active area of research, existing efforts have predominantly focused on English, leaving the Arabic language comparatively underexplored. This survey consolidates the literature on hallucination in LLM-generated Arabic content, providing a comprehensive perspective on the current research landscape and identifying key opportunities for future work. The survey first examines the characteristics of hallucination in Arabic NLG. Then, it analyzes exis
    
[^121]: 一种面向真实智慧文化旅游规划的带自媒体过滤的元提示多智能体框架

    A Meta-Prompting Multi-Agent Framework with Self-Media Filtering for Authentic Smart Cultural Tourism Planning

    [https://arxiv.org/abs/2612.33505](https://arxiv.org/abs/2612.33505)

    提出了一种结合轻量级自媒体过滤与元提示并行生成的多智能体框架，可在约1.83分钟内完成真实可靠的智慧文化旅游规划并支持边缘设备实时部署。

    

    智慧文化旅游需要真实、动态的决策支持——然而大语言模型会产生幻觉，且原始的用户生成内容（UGC）充满噪声。为弥合这一差距，我们提出了一种元提示多智能体框架，通过轻量级DQC流水线（32 KB，每条0.6秒）过滤自媒体噪声，并通过并行提示生成协调领域特定知识。端到端工作流约在1.83分钟内完成规划，实现了在边缘设备上的实时部署。在西藏旅游规划上的评估表明，我们的方法在真实性（消融实验提升49.25%）、成本效益和可用性方面均优于基线方法，自动化9维评估证实了其鲁棒性。该框架使大语言模型能够在垂直领域中进行可靠的、基于真实经验的推理。

    arXiv:2612.33505v1 Announce Type: cross  Abstract: Smart cultural tourism demands authentic, dynamic decision support - yet LLMs hallucinate and raw UGC is noisy. To bridge this, we propose a meta-prompting multi-agent framework that filters self-media noise via a lightweight DQC pipeline (32 KB, 0.6 s/post) and coordinates domain-specific knowledge via parallel prompt generation. The end-to-end workflow completes planning in about 1.83 minutes, enabling real-time deployment on edge devices. Evaluated on Tibet travel planning, our method outperforms baselines in authenticity (+49.25% ablation gain), cost-effectiveness, and usability, with automated 9-dim evaluation confirming robustness. The framework enables reliable, experience-grounded LLM reasoning in vertical domains.
    
[^122]: 短上下文计数模型可预测小型Transformer在BWT分块文本上的熵估计值

    A short-context count model predicts the entropy estimate of a small transformer on BWT-blocked text

    [https://arxiv.org/abs/2612.33499](https://arxiv.org/abs/2612.33499)

    该论文证明小型Transformer对BWT分块文本的熵估计可由简单的短上下文计数模型（三阶PPM加固定偏移量）准确预测，且该方法能以极小误差泛化到未见过的分块大小和语料库上。

    

    文本的可逆变换不会改变其熵，但会改变估计器所能利用的信息。我们将小型字节级Transformer所达到的交叉熵视为对经Burrows-Wheeler变换（BWT）分块排序文本的熵估计，并证明该估计可以由基于计数的同一数据流估计来预测。在enwik8上，对于64 KiB到16 MiB的分块大小，使用0.86M和3.3M参数的模型，经过80k训练步数后的Transformer估计值（在每原始字节0.02比特误差范围内）等于一个三阶PPM估计加上一个由单一训练分块大小固定的偏移量。在测试前冻结阶数和偏移量的情况下，我们在3.3M参数下以每原始字节0.0075的平均绝对误差预测了四个新分块大小，并对第二个语料库（PG-19）的四个分块大小取得了0.0065的误差，而常数预测器的误差分别为0.11和0.10。偏移量随模型规模而变化（在0.86M、3...参数时分别为每原始字节-0.376、-0.394和-0.414比特）。（注：原摘要在此处被截断）

    arXiv:2612.33499v1 Announce Type: cross  Abstract: Reversible transforms of a text leave its entropy unchanged but change what an estimator can exploit. We read the cross-entropy reached by a small byte-level transformer as an entropy estimate of text block-sorted with the Burrows-Wheeler transform (BWT), and we show that it can be predicted from a count-based estimate of the same stream. For block sizes from 64 KiB to 16 MiB on enwik8, at 0.86M and 3.3M parameters, the transformer estimate after 80k training steps equals, within 0.02 bits per original byte, an order-3 PPM estimate plus an offset fixed by a single trained block size. With order and offset frozen before the test, we predicted four new block sizes with mean absolute error 0.0075 bits per original byte at 3.3M parameters, and four block sizes of a second corpus (PG-19) with 0.0065, against 0.11 and 0.10 for a constant predictor. The offset moves with model size (-0.376, -0.394 and -0.414 bits per original byte at 0.86M, 3
    
[^123]: EquiCert：基于等价档案的评分修订后排名逆转认证

    EquiCert: Certifying Rank Reversals After Grading Revisions via Equality Archives

    [https://arxiv.org/abs/2612.33486](https://arxiv.org/abs/2612.33486)

    提出EquiCert框架，通过归档模型答案的匿名等价划分，以仅数百字节的无损数据包在基准评分修订后认证模型排名逆转，且在半重新评分预算下的认证效果显著优于26个基线方法。

    

    基准测试的修订可能导致固定模型输出上的成对排名发生逆转。我们研究了由托管方持有的审计场景：维护者保留原始响应，披露哪些模型产生了相同的规范化解析答案，并付费对已审查的项目进行重新评分。EquiCert 针对每个存在歧义的旧分数组归档匿名等价划分；在共享的确定性评分器下，等价关系收紧了修订后差异的最坏情况整数界限，即使在项目撤回的情况下也依然成立。我们在混合独立同分布先验下证明了零假阳性的单比特规范形式和固定子组一致性最优性（每项 0.30-0.50 比特），同时无损数据包以每套 311-1,564 字节编码完整划分（MMLU-Redux 为 1,287 字节；PlatinumBench 为 1,564 字节，比其 44.5 MB 的原始响应小 28,479 倍）。在半预算（每任务 ⌈0.5n⌉ 行）下，冻结的 pack_width 在 MMLU-Redux 上认证了 82/94 次排名逆转，在 PlatinumBench 上认证了 43/104 次，而 26 个外部基线仅分别为 72.7/29.0，与……

    arXiv:2612.33486v1 Announce Type: cross  Abstract: Benchmark revisions can reverse pairwise rankings on fixed model outputs. We study custodian-held audits where a maintainer retains raw responses, discloses which models produced identical canonical parsed answers, and pays to regrade reviewed items. EquiCert archives anonymous equivalence partitions per ambiguous old-score group; under a shared deterministic grader, equalities tighten worst-case integer bounds on revised differences, including under item withdrawal. We prove a zero-false-positive one-bit normal form and fixed-subgroup unanimity optimality under mixture-i.i.d. priors (0.30-0.50 bits/item), while lossless packets encode full partitions in 311-1,564 B/suite (1,287 B MMLU-Redux; 1,564 B PlatinumBench, 28,479x below its 44.5 MB raw responses). At half budget ($\lceil 0.5n \rceil$ rows/task), frozen pack_width certifies 82/94 reversals on MMLU-Redux and 43/104 on PlatinumBench vs. 72.7/29.0 for 26 external baselines, matche
    
[^124]: 分布偏移下大语言模型的分数分层风险控制

    Score-Stratified Risk Control for Large Language Models under Distribution Shift

    [https://arxiv.org/abs/2612.33482](https://arxiv.org/abs/2612.33482)

    提出了分数分层风险控制框架S²RC，通过利用不确定性分数的排序信息而非密度比估计，在分布偏移下仍能为大语言模型的选择性预测提供可迁移的有限样本风险保证。

    

    大语言模型（LLM）中选择性预测的风险保证在分布偏移下可能会失效，即使每个不确定性分数处的条件错误率保持不变。然而，现有方法通常依赖于密度比估计，其误差可能会损害风险保证的有效性，或大幅降低样本接受率。我们提出了分数分层风险控制（S²RC），这是一个利用有标签的校准数据和无标签的目标分数来迁移风险保证的框架，无需估计连续的密度比。我们的关键洞察是：即使在各个分数区间内部分数分布发生偏移，不确定性分数的排序依然能够实现风险迁移。具体而言，S²RC 使用比目标区间高一档的校准区间错误率来为每个目标区间的错误率设置上界，并根据目标区间的频率聚合这些上界。在共享的、非递减的条件错误函数假设下，我们建立了有限样本……（原文摘要在此处截断）

    arXiv:2612.33482v1 Announce Type: cross  Abstract: Risk guarantees for selective prediction in large language models (LLMs) may fail under distribution shift, even when the conditional error rate at each uncertainty score remains unchanged. Yet existing approaches often depend on density ratio estimation, whose errors can compromise risk guarantees or substantially reduce acceptance. We propose Score-Stratified Risk Control (S$^2$RC), a framework that transfers risk guarantees using labeled calibration data and unlabeled target scores without estimating a continuous density ratio. Our key insight is that the ordering of uncertainty scores enables risk transfer even when score distributions shift within individual bins. Specifically, S$^2$RC bounds the error rate of each target bin using the calibration error rate of the next higher bin and aggregates these bounds according to target bin frequencies. Under a shared, nondecreasing conditional error function, we establish finite-sample, h
    
[^125]: 语言中纠缠与玻色-爱因斯坦统计的语境更新解释

    A Contextual Updating Explanation for Entanglement and Bose-Einstein Statistics in Language

    [https://arxiv.org/abs/2612.33463](https://arxiv.org/abs/2612.33463)

    本文基于语境更新机制，对纠缠和玻色-爱因斯坦统计这两种量子现象在语言中的出现提出了统一解释，并通过意大利语语料库的贝尔不等式违背实验和词频分布分析提供了实证支持。

    

    纠缠和玻色-爱因斯坦统计传统上被视为微观物理系统的特有特征，但如今在概念和语言学领域也被发现。在本文中，我们将关于这两种现象的实证与理论结果汇集在一起，并基于语境更新机制提出了一种关于它们在语言中出现的统一解释。我们首先回顾了基于意大利语语言语料库的概念组合实证研究，其中贝尔型不等式的违背揭示了组合概念之间的非经典关联。接着，我们提出了一个希尔伯特空间中的量子理论框架，通过纠缠态和测量来解释这些关联。随后，我们研究了一部选定的意大利文学文本中的词频分布，比较了玻色-爱因斯坦模型与麦克斯韦-玻尔兹曼模型，并考察了词随机化对观察到的分布模式的影响。

    arXiv:2612.33463v1 Announce Type: new  Abstract: Entanglement and Bose-Einstein statistics, traditionally regarded as peculiar features of micro-physical systems, have also been identified in conceptual and linguistic domains. In this article, we bring together empirical and theoretical results on these two phenomena and propose a unified explanation of their emergence in language based on the mechanism of contextual updating. We first review empirical studies of conceptual combinations using Italian linguistic corpora, where violations of Bell-type inequalities reveal non-classical correlations between the component concepts. We then present a quantum-theoretic framework in Hilbert space that accounts for these correlations through entangled states and measurements. Next, we study the distribution of word frequencies in a selected Italian literary text, comparing the Bose-Einstein and Maxwell-Boltzmann models and the effect of word randomization on the observed pattern. We subsequentl
    
[^126]: 我们应该让大语言模型来决定吗？诊断模型先验如何使标注和下游估计产生偏差

    Should We Let the LLM Decide? Diagnosing How Model Priors Bias Annotations and Downstream Estimates

    [https://arxiv.org/abs/2612.33457](https://arxiv.org/abs/2612.33457)

    本文提出一种编码器-解码器桥接方法，可在性能相当的前提下分解LLM标注错误，区分模型先验与文本难度各自的影响，从而诊断模型先验如何使标注和下游估计产生偏差。

    

    社会科学家正日益倾向于采用仅解码器（decoder-only）的大语言模型方法，通过提示工程或QLoRA微调来进行文本分类。然而，编码器（encoder）在许多任务上仍然优于解码器（decoder），且最近的研究表明，不同模型家族的错误在结构上存在差异，这会同时影响测量和下游偏差。为了探索这些错误结构，我提出了一种编码器-解码器桥接方法，通过一个小型可训练投影层将冻结的双向编码器连接到冻结的解码器。虽然该桥接方法的性能与微调后的编码器以及QLoRA微调的解码器相当，但其关键优势在于能够分解LLM标注错误：通过移除或替换桥接的各个组件，并将其与基础模型的标注进行比较，我们可以分离出模型先验和文本难度在LLM标注错误中各自的作用。我使用了政治怀旧、COVID-19错误信息、最高法院意见以及政党礼貌性等数据集，并得出了三个主要发现。

    arXiv:2612.33457v1 Announce Type: new  Abstract: Social scientists are converging on decoder-only LLM methods for text classification through prompting or QLoRA fine-tuning. Yet encoders still outperform decoders on many tasks, and recent work shows that errors across model families are structurally different, affecting both measurement and downstream bias. To explore these error structures, I introduce an encoder-decoder bridge that connects a frozen bidirectional encoder to a frozen decoder via a small trained projection. While the bridge performs on par with a fine-tuned encoder and a QLoRA-fine-tuned decoder, its key benefit is to decompose LLM annotation error: by removing or replacing each of the bridge's components and comparing them to base model annotations, we can separate the role of model priors and text difficulty in LLM labeling errors. I use datasets on political nostalgia, COVID-19 misinformation, Supreme Court opinions, and party civility and produce three main finding
    
[^127]: FPD-KG：面向高效知识图谱问答的LLM评分前沿后验蒸馏框架

    FPD-KG: LLM-Scored Frontier Posterior Distillation for Efficient Knowledge Graph Question Answering

    [https://arxiv.org/abs/2612.33447](https://arxiv.org/abs/2612.33447)

    提出FPD-KG框架，利用冻结LLM对到达答案的轨迹单元进行分级语义评分并归一化为软轨迹分布，再将其投影到学生模型推理时的前沿动作与终端候选上，从而在避免反复调用LLM的情况下实现高效且语义可靠的知识图谱问答。

    

    大型语言模型（LLM）能够为知识图谱问答（KGQA）提供强大的语义指导，但在多跳推理过程中反复调用它们会引入显著的推理延迟和成本。将这种能力蒸馏到轻量级模型中具有挑战性：仅基于答案的监督无法指导局部图上的决策，而单路径模仿又很脆弱，因为多条到达答案的轨迹在语义质量上可能差异很大。我们提出了FPD-KG，一个面向高效KGQA的LLM评分前沿后验蒸馏框架。FPD-KG挖掘能够到达答案的轨迹，使用冻结的LLM对规范化后的轨迹单元分配分级语义偏好，并将这些偏好归一化为软轨迹分布。该分布被投影到学生模型在推理时可用的前沿动作和终端候选上，为局部推理与最终决策同时提供监督信号（原文摘要在此处被截断）。

    arXiv:2612.33447v1 Announce Type: new  Abstract: Large language models (LLMs) provide strong semantic guidance for knowledge graph question answering (KGQA), but repeatedly invoking them during multi-hop reasoning introduces substantial inference latency and cost. Distilling this capability into a lightweight model is challenging: answer-only supervision does not guide local graph decisions, while single-path imitation is brittle because multiple answer-reaching trajectories can differ substantially in semantic quality. We propose FPD-KG, an LLM-scored Frontier Posterior Distillation framework for efficient KGQA. FPD-KG mines answer-reaching trajectories, uses a frozen LLM to assign graded semantic preferences over canonicalized trajectory units, and normalizes these preferences into a soft trajectory distribution. This distribution is projected onto the frontier actions and terminal candidates available to the student at inference time, providing supervision for both local reasoning d
    
[^128]: DeepVisualMath：大型多模态模型视觉数学推理的综合评估

    DeepVisualMath: Comprehensive Evaluation of Visual Mathematical Reasoning in Large Multimodal Models

    [https://arxiv.org/abs/2612.33417](https://arxiv.org/abs/2612.33417)

    论文提出DeepVisualMath——一个包含10,298道题目、覆盖7大类80项任务的统一视觉数学推理基准，并配套自动化整理、可复现评估与错误分析框架，首次对多模态大模型的视觉数学推理能力进行全面系统的评估与诊断。

    

    视觉数学推理需要将视觉证据与数学概念相结合，然而其在多模态大型语言模型（MLLM）中的评估仍然分散在针对有限领域和技能的各类基准测试中。我们提出了DeepVisualMath，一个用于全面评估视觉数学推理的统一基准和评估框架。该基准包含10,298道题目，组织为7个大类、18个子类和80项任务，涵盖应用科学、连续数学、跨维度关系几何、离散数学与形式逻辑、平面几何、情境数学以及立体几何。除基准本身外，我们还提供了自动化数据整理流程、可复现的评估工具以及自动化错误分析框架，以便在任务层级上进行细致的诊断。对10个多模态大语言模型的评估显示出显著且不均衡的性能差距：在……

    arXiv:2612.33417v1 Announce Type: cross  Abstract: Visual mathematical reasoning requires integrating visual evidence with mathematical concepts, yet its evaluation in multimodal large language models (MLLMs) remains fragmented across benchmarks targeting limited domains and skills. We introduce DeepVisualMath, a unified benchmark and evaluation framework for holistic assessment of visual mathematical reasoning. The benchmark comprises 10,298 questions, organized into 7 categories, 18 subcategories, and 80 tasks, spanning applied sciences, continuous mathematics, relational geometry across dimensions, discrete mathematics and formal logic, plane geometry, contextual mathematics, and solid geometry. Beyond the benchmark, we provide an automated curation pipeline, a reproducible evaluation harness, and an automated error analysis framework for detailed diagnosis across the task hierarchy. Evaluation of 10 MLLMs reveals substantial and uneven performance gaps: across models scored on all 
    
[^129]: 混合语码训练数据有帮助吗？豪萨语情感分类的等规模对照研究

    Does Code-Mixed Training Data Help? A Size-Matched Study of Hausa Sentiment Classification

    [https://arxiv.org/abs/2612.33377](https://arxiv.org/abs/2612.33377)

    在数据量相同的前提下，混合语码训练数据的组成对豪萨语情感分类的整体效果影响甚微，且常用的词典式混合语码判别启发式方法在该数据上并不可靠。

    

    豪萨语社交媒体文本常常将豪萨语与英语混合使用，然而在训练数据量保持不变的情况下，情感分类器是否能从混合语码训练数据中受益，目前尚不清楚。我们在 AfriSenti-Hausa 数据集上使用三种 XLM-R 系列编码器来研究这一问题。我们首先证明了一种常见的基于词典的混合语码判别启发式方法在该数据上是无效的：它将 76% 的训练推文标记为混合语码，这主要是由于 @user 占位符以及拼写恰好与英语单词相同的豪萨语词汇所致，且它与两种独立的词级语言识别方法的一致性仅处于随机水平（κ=0.59）。使用经过验证的标注器（约 8% 为混合语码；相对于人工标注的精确率为 0.95）以及与官方测试集相匹配的训练/开发集预处理流程，我们比较了规模相等、类别平衡的单语、混合语码和组合训练集。在数据量相同的情况下，训练数据的语码组成对整体效果的影响很小（使用我们的标注器时 |Δ|≤1.3 F1）

    arXiv:2612.33377v1 Announce Type: new  Abstract: Hausa social-media text often mixes Hausa with English, yet it is unclear whether sentiment classifiers benefit from code-mixed training data once the amount of data is held constant. We study this question on AfriSenti-Hausa with three XLM-R-family encoders. We first show that a common dictionary-based code-mix heuristic is invalid on this data: it labels 76% of training tweets as code-mixed, mostly because of the \texttt{@user} placeholder and Hausa words that are spelled like English words, and it agrees with two independent token-level language-identification methods at chance level ($\kappa{=}0.59$). With a validated labeler (about 8% code-mixed; 0.95 precision against human annotation) and train/dev preprocessing matched to the official test set, we compare monolingual, code-mixed and combined training sets of equal size and class balance. Composition has little overall effect at matched volume ($|\Delta|\le1.3$ F1 with our labeler
    
[^130]: DomainXiom：通过有据生成与专家交互实现可审计的封闭领域LLM基准测试

    DomainXiom: Auditable LLM Benchmarks for Closed Domains via Grounded Generation and Expert Interaction

    [https://arxiv.org/abs/2612.33357](https://arxiv.org/abs/2612.33357)

    DomainXiom提出了一个可审计的封闭领域LLM基准构建流程，通过生成前的充分性检查、九项自动检查的分流机制、精细记录专家每次编辑的交互界面以及数据集级别检查，逐一解决了标准QA生成方法在证据不足时无法弃权、未经审查丢弃边缘条目、专家审查过度简化和孤立验证条目的四大局限。

    

    在自身文档上部署大语言模型（LLM）的组织需要基于这些文档构建的基准测试。公开基准无法覆盖此类场景，领域专家稀缺，且所构建的数据集必须能够经受审计。标准做法是从检索到的段落生成问答对，再用LLM裁判进行过滤，但这种设置在检索证据不足时无法弃权，会在没有人工审查的情况下丢弃边缘条目，将专家审查简化为二元判定，并且孤立地验证每个条目。我们提出了DomainXiom，这是一个针对上述每个局限给出对应要素的构建流程：生成前的证据充分性检查；九项自动检查，将每个候选项分流至接受、拒绝或专家审查；一个专家交互界面，记录每一次编辑并要求对自由格式答案进行实质性修改；以及数据集级别的检查。该流程记录检查结果和专家（摘要在此处被截断）

    arXiv:2612.33357v1 Announce Type: new  Abstract: Organizations that deploy large language models (LLMs) on their own documents need benchmarks built from those documents. Pub- lic benchmarks do not cover them, domain experts are scarce, and the resulting dataset must withstand audit. The standard recipe generates question-answer (QA) pairs from retrieved passages and filters them with an LLM judge. In this setting it cannot abstain when the retrieved evidence is insufficient, discards borderline items without human review, reduces expert review to a binary verdict, and verifies items in isolation. We present DomainXiom, a construction pipeline that answers each limitation with one ele- ment: a sufficiency check before generation; nine automatic checks that route each candidate to acceptance, rejection, or expert review; an expert interface that measures every edit and requires a sub- stantive one on free-form answers; and a dataset-level check. The pipeline records check results and ex
    
[^131]: 流水线化循环格：循环语言模型的精确块级投机解码

    Pipelining the Loop Lattice: Exact Block-Speculative Decoding for Looped Language Models

    [https://arxiv.org/abs/2612.33353](https://arxiv.org/abs/2612.33353)

    提出无需重新训练的流水线化解码器LoopLattice，通过让草稿器读取最深可用键值状态、中间阶段纠正临时token、仅由最终阶段按序提交，实现了循环语言模型的精确块级投机解码，在保持贪心解码精确性的同时将吞吐量提升16%-26%。

    

    循环语言模型对每个token重复应用相同的层。块级草稿器可以加速生成，但当更深的循环在验证一段token窗口时，草稿生成过程会暂停。在Ouro-1.4B上，简单地重叠这些阶段会使吞吐量相比四块调度降低14%，且单个错误可能使后续多个块上的工作全部失效。我们提出了LoopLattice，一个无需重新训练即可对现有块草稿器进行流水线化的解码器。草稿器在每个前缀位置读取最深可用的键值状态，中间阶段负责纠正临时生成的token，置信度门控决定第一阶段何时应覆盖草稿。只有最终阶段按顺序提交token，从而在精确算术下保持贪心自回归解码的性质。在H100上的七项任务中，在同一引擎下，LoopLattice将单请求吞吐量相比最快的LoopMax规则每项任务提升了16%（Ouro-1.4B）和26%（Ouro-2.6B）。在负载情况下，控制器（摘要原文在此截断）

    arXiv:2612.33353v1 Announce Type: new  Abstract: Looped language models apply the same layers repeatedly to each token. Block drafters accelerate generation, but drafting pauses while deeper loops verify a window of tokens. On Ouro-1.4B, simply overlapping these stages reduces throughput by 14% relative to a four-block schedule. A single mistake can invalidate work on several later blocks. We present LoopLattice, a decoder that pipelines existing block drafters without retraining. The drafter reads the deepest available key and value at each prefix position. Intermediate stages correct tentative tokens, and a confidence gate decides when the first stage should override the draft. Only the final stage commits tokens in order, preserving greedy autoregressive decoding in exact arithmetic. Across seven tasks on an H100, LoopLattice improves single-request throughput over the fastest LoopMax rule per task by 16% on Ouro-1.4B and 26% on Ouro-2.6B in the same engine. Under load, a controller
    
[^132]: 无形的文字：语言识别系统无法识别以Ajami（阿贾米）文字书写的豪萨语

    Invisible Script: Language Identification Systems Do Not Recognise Hausa Written in Ajami

    [https://arxiv.org/abs/2612.33349](https://arxiv.org/abs/2612.33349)

    该论文首次测量并揭示了现有语言识别工具和大语言模型几乎完全无法识别以阿拉伯字母Ajami文字书写的豪萨语，并通过在OpenLID中新增豪萨语Ajami类别将手稿识别率提升至96%。

    

    豪萨语（Hausa）既使用拉丁字母（称为Boko）书写，也使用一种源自阿拉伯字母的文字（称为Ajami）书写。语言识别（LID）作为网络语料库构建的第一道过滤器，仅对拉丁字母版本的豪萨语进行建模；据我们所知，它如何处理Ajami文字从未被测量过。我们审查了十一种LID工具的标签，在逐节对齐的Boko/Ajami圣经文本和手写手稿上测试了这些工具、六个开放权重的大语言模型以及四个视觉-语言模型，并通过添加豪萨语Ajami类别重新训练了OpenLID。我们评估的所有已发布工具都没有为阿拉伯字母书写的豪萨语设置标签，因此没有任何工具能够识别它：具备文字感知能力的工具会自信地将其标记为阿拉伯字母书写的卡努里语（Kanuri），OpenLID将这一标签与元音符号关联，但对完全标注元音的阿拉伯语则不给予该标签。大语言模型和视觉-语言模型最多只能将4.1%的Ajami经文和10%的页面图像识别为豪萨语，而对拉丁字母文本的识别率则高达95.8%-100%。新增的类别可以成功识别出包含豪萨语专有字母的2,458行手稿行中的96%（对于不含专有字母的行，识别率为81%）……

    arXiv:2612.33349v1 Announce Type: new  Abstract: Hausa is written in Latin script (Boko) and in an Arabic-derived script (Ajami). Language identification (LID), the first filter of web-corpus construction, models Boko; what it does with Ajami has not, to our knowledge, been measured. We audit the labels of eleven LID tools, test them, six open-weight LLMs and four vision-language models on verse-aligned Boko/Ajami Bible text and handwritten manuscripts, and retrain OpenLID with a Hausa Ajami class. No tool release we evaluate has a label for Hausa in Arabic script, so none identifies it: script-aware tools confidently call it Kanuri in Arabic script, a label OpenLID ties to the vowel marks but withholds from fully vowelled Arabic. The LLMs and vision-language models name Hausa for at most 4.1% of Ajami verses and 10% of page images, against 95.8-100% for Latin script. The added class recovers 96% of 2,458 manuscript lines containing a Hausa-only letter (81% of lines without one), with 
    
[^133]: 当弱注意力归于沉寂：修复脉冲语言模型中随上下文放大的注意力失真

    When Weak Attention Goes Silent: Repairing Context-Amplified Attention Distortion in Spiking Language Models

    [https://arxiv.org/abs/2612.33343](https://arxiv.org/abs/2612.33343)

    该论文发现脉冲语言模型中 Softmax 后的少脉冲编码在长上下文下会抹除弱注意力信号导致检索退化，并提出下游校准相位神经元（DCPN），在固定时间步与参数存储预算下同时修复弱输入响应与高端覆盖，恢复随上下文增长的检索性能。

    

    脉冲神经网络为大型语言模型提供了稀疏的、事件驱动的推理方式。将预训练的人工神经网络转换为仅使用少量时间步的脉冲神经网络时，虽能保持短输入下的性能，但随着上下文增长，检索能力会受到损害。在通过分布感知多粒度相位编码（DMPC）以八个时间步转换的 LLaMA-2-7B 上进行组件替换实验，发现 Softmax 之后的少脉冲编码是一个主要的、可恢复的瓶颈。响应诊断表明，零响应区域会抹去由弱概率承载的大量注意力质量。均匀的降尺度虽能提升弱输入的分辨率，却以牺牲高端覆盖为代价。为此，我们提出下游校准相位神经元（DCPN），在由时间步数量与响应参数存储所定义的固定部署预算下同时修复响应的两端。DCPN 通过调整末相位的阈值与读出机制来编码弱输入，并协调……（原文摘要至此截断）

    arXiv:2612.33343v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) offer sparse, event-driven inference for large language models (LLMs). Converting pretrained artificial neural networks (ANNs) to SNNs with few timesteps can preserve short-input performance yet impair retrieval as context grows. Component replacements in LLaMA-2-7B converted with distribution-aware multi-granularity phase coding (DMPC) at eight timesteps identify post-Softmax few-spike encoding as a major recoverable bottleneck. Response diagnostics show that the zero-response region erases substantial attention mass carried by weak probabilities. Uniform downscaling can improve weak-input resolution at the expense of high-end coverage. We propose the Downstream-Calibrated Phase Neuron (DCPN) to repair both ends of the response at a fixed deployment budget, defined by timestep count and response-parameter storage. DCPN adjusts the final-phase threshold and readout to encode weak inputs and coordinates ea
    
[^134]: 从反转且可恢复的偏好对中学习软约束

    Learning Soft Constraints from Reversed and Recoverable Preference Pairs

    [https://arxiv.org/abs/2612.33326](https://arxiv.org/abs/2612.33326)

    该论文提出 REVERB 方法：将软约束反转为相反面从而构造镜像提示并生成偏好对，再通过仅观察两个回答的 LLM 能否恢复出对应约束来验证偏好差异的真实性与可学习性，从而以更少偏见的方式从偏好对中学习软约束。

    

    软约束塑造了一个回答应当如何撰写，例如要求某种写作风格、遵守某种情境，或限定内容的范围。与硬约束不同，软约束无法通过代码进行验证，因此现有的流程通过让大语言模型（LLM）评判者判断哪个回答更好来为其构建偏好数据。一个回答是否符合软约束是一种主观判断，因此评判者的结论带有其自身的偏见，而且软约束并不总能使回答产生足够的变化，让评判者有可比较的内容。我们提出了 REVERB，其原理是在一对回答之间植入一种易于区分且易于学习的差异。将一个软约束反转为其相反面会得到两个镜像的提示（prompt），每个回答都在产生它的那个提示下被标记为更优。随后验证这两个回答是否真的沿反转的约束方向产生了区分：让一个大语言模型只观察这两个回答，并必须恢复（摘要在此处截断）

    arXiv:2612.33326v1 Announce Type: cross  Abstract: Soft constraints shape how a response should be written, asking for a writing style, a situation to respect, or a scope of content. Unlike hard constraints, they cannot be verified by code, so existing pipelines build preference data for them by asking an LLM judge which response is better. Whether a response follows a soft constraint is a subjective call, so the judge's verdict carries its own biases, and a soft constraint does not always change the response enough to give the judge anything to compare. We present REVERB, whose principle is to plant, between the two responses of a pair, a difference that is easy to tell apart and to learn from. Reversing one soft constraint into its contrary gives two mirrored prompts, and each response is labeled as preferred under the prompt that produced it. Whether the two responses really separate along the reversed constraint is then verified: an LLM sees only the two responses and must recover 
    
[^135]: SAFER-IE在CCL2026-MGBIE评测中的方案：模式约束的候选仲裁与实体封闭的关系融合

    SAFER-IE at CCL2026-MGBIE: Schema-Constrained Candidate Arbitration and Entity-Closed Relation Fusion

    [https://arxiv.org/abs/2612.33312](https://arxiv.org/abs/2612.33312)

    该论文提出SAFER-IE系统，通过模式约束的LLM仲裁、实体冻结与关系单调剪枝、以及仅在全局一致且端点封闭时才恢复边的融合策略，在无微调条件下有效平衡了领域信息抽取的精确率与召回率。

    

    无微调的领域信息抽取存在结构性的精确率-召回率困境：多样化提示词提升了候选覆盖范围，但同时放大了跨度漂移、类型冲突和无支撑关系等问题。我们提出SAFER-IE（面向信息抽取的模式感知融合与证据支撑修正），这是参加CCL2026-MGBIE无微调赛道的系统。SAFER-IE构建了检索条件化的候选提议视图，将精确率骨干与面向召回率的并集分离，并将大语言模型仲裁器的动作限制为保留、删除或符合模式有效性的局部修复。在完成全图审计后，实体集合被冻结，关系被单调剪枝。最终融合阶段将剪枝后的图作为精确率核心，仅当全局一致性、模式检查、独立仲裁和端点封闭全部满足时，才从全审计图和严格共识图中恢复边。在官方测试集上，SAFER-IE取得了0.4967的总体成绩，包括0.（原文摘要此处被截断）

    arXiv:2612.33312v1 Announce Type: new  Abstract: Training-free domain information extraction exhibits a structural precision-recall dilemma: diversified prompting improves candidate coverage but amplifies span drift, type conflicts, and unsupported relations. We present SAFER-IE (Schema-Aware Fusion and Evidence-grounded Revision for Information Extraction), our system for the CCL2026-MGBIE no-finetuning track. SAFER-IE constructs retrieval-conditioned proposal views, separates a precision backbone from a recall-oriented union, and restricts an LLM arbiter to keep, drop, or schema-valid local fix actions. After a full-graph audit, the entity set is frozen and relations are monotonically pruned. Final fusion treats the pruned graph as a precision core and recovers an edge from the full-audit and strict-consensus graphs only when global agreement, schema checks, independent arbitration, and endpoint closure all hold. On the official test set, SAFER-IE obtains 0.4967 overall, including 0.
    
[^136]: 一项检查点研究，超越奖励之外：RLVR 如何在 Olmo 3 中驱动极端评分与更长推理

    A Checkpoint Study, Beyond the Reward: How RLVR Drives Extreme Ratings and Longer Reasoning in Olmo 3

    [https://arxiv.org/abs/2612.33300](https://arxiv.org/abs/2612.33300)

    本研究揭示了RLVR的一个重要副作用：单个RL阶段会使模型在1-5评分量表上倾向选择极端值（1或5）的频率几乎翻倍，并在开放式问题上产生更长推理，且这种变化源于评分响应风格的转变而非模型自我概念的改变。

    

    arXiv:2612.33300v1 公告类型：新论文 摘要：可验证奖励的强化学习（RLVR）能够提升数学和代码等可检验任务上的准确率，但其对开放式提示的副作用尚不清楚。由于安全性与人格评估通常使用1到5的评分量表，我们测试了单个RL阶段（结合可验证奖励与LM裁判奖励）是否会改变Olmo 3 7B Think模型相对于其DPO父模型回答此类提示的方式。在48个自我报告条目上，RLVR选择量表端点（1或5）的频率几乎是DPO的两倍（40% 对 22%，+0.18 [+0.13, +0.23]），而平均得分几乎没有变化（-0.14）。这种转变在IPIP-NEO-120上得到复现，也出现在第三人称评分条目上（+0.16），并在RL训练后期不断增强，表明这是评分响应风格的变化而非自我概念的改变。RLVR在无固定答案的问题上还多推理600到800个token；前缀交换实验表明，是持续推理的模型本身而非文本决定了这一长度。极端性在推理过程中逐渐累积。

    arXiv:2612.33300v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) improves accuracy on checkable tasks like maths and code, yet its side effects on open-ended prompts remain unclear. Because safety and personality evaluations often use 1 to 5 rating scales, we test whether a single RL stage (combining verifiable rewards with an LM-judge reward) changes how Olmo 3 7B Think answers such prompts relative to its DPO parent. On 48 self-report items, RLVR picks the scale endpoints (1 or 5) nearly twice as often as DPO (40% vs. 22%, +0.18 [+0.13, +0.23]), while average scores barely move (-0.14). This shift replicates on IPIP-NEO-120, appears on third-person rating items (+0.16), and grows late in RL training, showing a change in rating response style rather than self-concept. RLVR also reasons 600 to 800 tokens longer on questions with no fixed answer; prefix swaps show the continuing model, not the text, sets this length. Extremity builds up during reaso
    
[^137]: 融合音频-文本模型与大语言模型的多模态抑郁症筛查

    Fusing Audio-Text Models with Large Language Models for Multimodal Depression Screening

    [https://arxiv.org/abs/2612.33290](https://arxiv.org/abs/2612.33290)

    该研究通过分数级融合将音频-文本模型 Mental-Perceiver 与大语言模型 Qwen 相结合，将青少年抑郁症筛查的平均精度从单个模型的 .57 和 .63 提升至 .69。

    

    青少年抑郁症是一个重要的公共健康问题，然而及时、可规模化提供的筛查仍然难以实现。在中国，基于学校的研究报告了相当高的抑郁症状发生率，这使得可及性高的评估尤为重要。基于语音的筛查提供了一种机会，既能考察青少年说了什么，也能考察他们是如何说的。我们研究了将 Mental-Perceiver 与 Qwen 相结合是否能改善青少年抑郁症筛查。使用 MMPsy 数据集的抑郁症子集，我们在参与者层面评估了 Mental-Perceiver 集成模型，将其预测结果与 Qwen 的少样本版本和微调版本进行比较，并使用一个小型分数级分类器将两者融合。在 425 名留出测试参与者上，音频-文本 Mental-Perceiver 模型获得平均精度为 .57，微调后的 LLM 获得 .63，而两者的融合达到 .69。此前针对该配置报告的配对检验发现，相比两（摘要在此处截断）

    arXiv:2612.33290v1 Announce Type: new  Abstract: Adolescent depression is a major public-health concern, yet timely screening remains difficult to provide at scale. In China, school-based studies have reported substantial rates of depressive symptoms, making accessible assessment particularly important. Speech-based screening offers an opportunity to examine both what adolescents say and how they say it. We investigate whether combining Mental-Perceiver with Qwen improves adolescent depression screening. Using the depression subset of MMPsy, we evaluate Mental-Perceiver ensembles at the participant level, compare their predictions with few-shot and fine-tuned versions of Qwen, and combine the two using a small score-level classifier. On 425 held-out participants, the audio-text Mental-Perceiver model obtains average precision (AP) of .57, a fine-tuned LLM obtains .63, and their fusion reaches .69. Paired tests previously reported for this configuration found AP improvements over both c
    
[^138]: QMemBench：面向个性化电商的查询条件化智能体记忆基准测试

    QMemBench: Benchmarking Query-Conditioned Agent Memory for Personalized E-Commerce

    [https://arxiv.org/abs/2612.33267](https://arxiv.org/abs/2612.33267)

    提出了QMemBench基准，基于真实即时零售平台数据，支持从参数、语义、槽位和偏好维度等多层级直接评估个性化电商智能体记忆的质量。

    

    智能体记忆对于个性化电商智能体在多次交互中复用用户偏好和约束至关重要。然而，现有基准主要评估下游响应或任务结果，难以单独衡量记忆本身的质量。我们提出了QMemBench，这是一个直接评估个性化电商中查询条件化智能体记忆的基准。该基准基于某大规模即时零售平台去标识化的真实订单历史和查询构建，评估记忆系统所提供的信息是否既有历史依据又与当前查询相关。每个实例都配有针对特定查询的目标记忆，从而支持在参数、语义、槽位和偏好维度等多个层级进行评估。在五个智能体记忆系统和参考基线上的实验表明，不同系统在不同评估层级和偏好方面存在显著差异。

    arXiv:2612.33267v1 Announce Type: new  Abstract: Agent memory is essential for personalized e-commerce agents to reuse user preferences and constraints across interactions. However, existing benchmarks primarily evaluate downstream responses or task outcomes, making it difficult to isolate the quality of the memory itself. We introduce QMemBench, a benchmark for directly evaluating query-conditioned agent memory in personalized e-commerce. Built from de-identified real-world order histories and queries from a large-scale instant-retail platform, the benchmark evaluates whether a memory system serves information that is both historically supported and relevant to the current query. Each instance is paired with a query-specific target memory, enabling multi-level evaluation at the parameter, semantic, slot, and preference-dimension levels. Experiments across five agent memory systems and reference baselines reveal substantial differences across systems, evaluation levels, and preference 
    
[^139]: HALO：混合注意力-线性块扩散语言模型

    HALO: Hybrid Attention-Linear Block Diffusion Language Models

    [https://arxiv.org/abs/2612.33231](https://arxiv.org/abs/2612.33231)

    HALO通过分解式双向GDN和联想草稿记忆两项关键技术，将混合注意力-线性语言模型适配为支持并行生成的块扩散框架，解决了GDN因果递归限制和掩码token状态退化问题，实现了稳定的长文本生成。

    

    混合语言模型将全注意力机制与固定状态的门控DeltaNet（GDN）层相结合，以降低长上下文缓存内存开销，但仍然受限于顺序解码的瓶颈。将这类模型适配到块扩散范式可以实现并行生成，但GDN受限于因果递归，且在大量被掩码的token上会出现状态退化问题。我们提出了HALO，一个专为混合注意力-线性骨干网络定制的块扩散框架。首先，分解式双向GDN将周围上下文与局部Delta更新解耦，在保留预训练表示的同时实现块内双向性。其次，联想草稿记忆（ADM）在独立的数据流中维护上一步的预测，从而在不干扰被掩码状态的情况下提供密集上下文。在推理阶段，HALO在更新前缀缓存的同时生成初始块草稿，并使用选择性并行解码以实现稳定的长程生成。模型从Qwen3.5-9B微调而来。

    arXiv:2612.33231v1 Announce Type: new  Abstract: Hybrid language models combine full attention with fixed-state Gated DeltaNet (GDN) layers to reduce long-context cache memory, yet remain bottlenecked by sequential decoding. Adapting them to block diffusion enables parallel generation, but GDN is restricted to causal recurrence and suffers from state degradation across heavily masked tokens. We present HALO, a block diffusion framework tailored for hybrid attention-linear backbones. First, Decomposed Bidirectional GDN decouples surrounding context from local Delta updates to enable intra-block bidirectionality while preserving pretrained representations. Second, Associative Draft Memory (ADM) maintains previous-step predictions in a separate stream to provide dense context without perturbing masked states. At inference, HALO generates initial block drafts alongside prefix-cache updates and uses selective parallel decoding for stable long-horizon generation. Fine-tuned from Qwen3.5-9B v
    
[^140]: PlotTwist：视觉谜题中的欺骗感知推理

    PlotTwist: Deception-Aware Reasoning in Visual Riddles

    [https://arxiv.org/abs/2612.33210](https://arxiv.org/abs/2612.33210)

    该论文提出了名为PlotTwist的基准，包含178道多项选择视觉谜题，用于评估视觉语言模型在图像同时包含误导性线索和诊断性证据时的证据权衡与欺骗感知推理能力，发现模型答错时往往被误导性线索带偏。

    

    大型视觉语言模型在视觉理解方面已取得显著进展，但当图像为相互竞争的答案同时提供令人信服的证据时，模型的推理能力在很大程度上仍未被探索。一个误导性线索可以让某种解释在单独来看时显得完全合理，即使另一个细节为不同的答案提供了更有力的支持。我们提出了PlotTwist，这是一个包含178道多项选择视觉谜题的基准，用于研究模型如何权衡这类证据。该基准结合了从在线来源精选的谜题，以及借助生成模型绘制插图的人工设计场景。每个谜题都包含预期答案及其理由，并附带标注以识别诊断性证据以及误导性线索所支持的备选答案。我们首先在未加标记的谜题上评估了专有模型和开放权重模型。当模型回答错误时，它们最常选择由误导性线索所支持的备选答案……

    arXiv:2612.33210v1 Announce Type: cross  Abstract: Large vision-language models (LVLMs) have made substantial progress in visual understanding, yet their ability to reason when an image offers compelling evidence for competing answers remains largely unexplored. A misleading clue can make one interpretation entirely plausible in isolation, even when another detail gives stronger support to a different answer. We introduce PlotTwist, a benchmark of 178 multiple-choice visual riddles for studying how models weigh such evidence. It combines riddles curated from online sources with human-designed scenarios illustrated with the aid of generative models. Each riddle includes an intended answer and its rationale, together with annotations identifying the diagnostic evidence and the alternatives that misleading clues support. We first evaluate proprietary and open-weight LVLMs on the unmarked riddles. When models answered incorrectly, they most often selected an alternative supported by a misl
    
[^141]: 重新思考离散扩散语言模型的词元化

    Rethinking Tokenization for Discrete Diffusion Language Models

    [https://arxiv.org/abs/2612.33198](https://arxiv.org/abs/2612.33198)

    本文指出离散扩散语言模型的因子化误差源于并行独立解码对词元间依赖的忽略，而现有方法均未改变词元本身，因此提出重新审视分词器设计，通过词元边界的划分来控制并行解码时依赖关系的保留。

    

    离散扩散模型通过在每次去噪步骤中生成多个词元，相比自回归模型具有潜在的速度优势。然而，并行解码会在一个去噪步骤内对每个位置进行独立采样，这忽略了同一步骤中生成的词元之间的依赖关系。这种差异被称为因子化误差，并且随着并行解码的词元数量增加而增大。先前的工作试图通过采样调度或辅助模型来减少这种误差，但这些方法只是修改了词元的分组方式或其联合依赖关系的建模方式，而没有改变词元本身。离散扩散模型通常沿用为自回归模型设计的分词器，而未明确考虑独立并行解码所暴露出的依赖关系。由于词元边界决定了哪些依赖关系会保留在独立预测的位置之间，我们研究了继承而来的分词器设计如何……（摘要在此处被截断）

    arXiv:2612.33198v1 Announce Type: cross  Abstract: Discrete diffusion models offer a potential speed advantage over autoregressive models by generating multiple tokens per denoising step. However, parallel decoding samples each position independently within a denoising step. This ignores the dependence between tokens generated in the same step. This discrepancy, known as factorization error, can grow as more tokens are decoded in parallel. Prior work has sought to reduce this error through sampling schedules or auxiliary models, but these approaches modify how tokens are grouped or how their joint dependencies are modeled without changing the tokens themselves. Discrete diffusion models commonly inherit tokenizers designed for autoregressive models, without explicitly considering the dependencies exposed by independent parallel decoding. Since token boundaries determine which dependencies remain across independently predicted positions, we investigate how inherited tokenizer designs sh
    
[^142]: 从低于随机水平到安全的RL奖励：小型GRPO裁判的失效模式与校准阈值

    From Below Random to Safe RL Rewards: Failure Modes and Calibration Thresholds of Small GRPO Judges

    [https://arxiv.org/abs/2612.33182](https://arxiv.org/abs/2612.33182)

    该论文以确定性验证器为受控oracle，系统刻画了小型模型（0.8B-2B）作为GRPO奖励裁判的失效模式——零样本组内排序低于随机水平，并确定了通过128-1,024个小规模校准标签可将其提升为安全RL奖励的校准阈值。

    

    在组相对策略优化（GRPO）中部署前沿API模型或人工评分员作为在线奖励，往往在延迟和成本上难以承受：即使一个150步的训练运行也需要近万次在线裁判调用，这促使人们采用小型本地裁判（0.8B-2B）作为轻量级奖励代理。为了在没有参考裁判噪声的情况下隔离它们的失效模式并确定离线校准阈值，我们使用确定性验证器作为受控oracle测试平台来研究多约束指令遵循任务（在相同提示下与前沿API裁判的一致性达99.3-100.0%）。我们的分析绘制了一个四阶段的相图。首先，零样本的0.8B/2B裁判在GRPO所消费的组内信号上的排序能力低于随机水平（成对准确率0.433/0.437），表面偏好（偏爱更长、JSON内容繁重、甚至空或截断的输出）会导致与oracle判断相反的结果。其次，小预算校准（128-1,024个标签）可使成对准确率跨越0.50……

    arXiv:2612.33182v1 Announce Type: cross  Abstract: Deploying a frontier API model or human rater as an online reward inside Group Relative Policy Optimization (GRPO) is often latency- and cost-prohibitive: even a 150-step run requires nearly ten thousand online judge calls, motivating small local judges (0.8B-2B) as lightweight reward proxies. To isolate their failure modes and offline calibration thresholds without reference-judge noise, we study multi-constraint instruction following using a deterministic verifier as a controlled oracle testbed (99.3-100.0% agreement with a frontier API judge under the same prompt). Our analysis maps a four-regime phase diagram. First, zero-shot 0.8B/2B judges rank responses below chance on the within-group signal consumed by GRPO (pairwise accuracy 0.433/0.437), as surface preferences (favoring longer, JSON-heavy, and even empty or truncated outputs) invert the oracle. Second, small-budget calibration (128-1,024 labels) crosses 0.50 in pairwise accu
    
[^143]: 基于多跳语义关联的自然语言处理系统对抗攻击与防御方法

    Multi-Hop Semantic Association-based Adversarial Attack and Defense Method for Natural Language Processing Systems

    [https://arxiv.org/abs/2612.33164](https://arxiv.org/abs/2612.33164)

    该论文提出了一种模拟人类联想能力的多跳语义对抗攻击新框架，利用中英文多跳关联图构建对抗样本搜索空间，结合混沌映射的离散粒子群优化算法寻找最优攻击样本，并针对此类攻击提出了动态对抗训练和基于图的恢复两种防御方法。

    

    现有的大多数字符级和词级文本对抗攻击方法仅关注简单扰动，往往未能利用人类在现实世界中的联想能力。本文提出了一种通过多跳语义扰动生成对抗样本的新框架，该框架基于人类联想范式为中英文词汇构建多跳关联图，以建立潜在对抗样本的搜索空间。为了在大规模的离散搜索空间中搜索最优对抗样本，我们设计了一种结合混沌映射的离散粒子群优化算法，以防止粒子群优化过早收敛。此外，我们还探索了两种防御方法，包括动态对抗训练和基于图的恢复，以保护系统免受本文提出的多跳语义扰动攻击。我们在六个数据集上进行了大量实验。

    arXiv:2612.33164v1 Announce Type: cross  Abstract: Most existing character-level and word-level textual adversarial attacks focus on simple perturbations, which often do not utilize the associative abilities of human beings in real-world. In this paper, we propose a new framework for generating adversarial examples through multi-hop semantic perturbations, which generates a multi-hop association graph for Chinese and English words based on human associative paradigms for building a search space of potential adversarial examples. To search for the optimal adversarial examples in the large discrete search space, we design a discrete particle swarm optimization algorithm with chaotic mapping, which is incorporated to prevent the particle swarm optimization from converging prematurely. We also explore two methods, including dynamic adversarial training and graph-based recovery, to shield systems from multi-hop semantic perturbations proposed in our paper. Extensive experiments on six datas
    
[^144]: 召回并不足够：大语言模型中无提示个人记忆使用的两项小规模诊断

    Recall Is Not Enough: Two Small-Scale Diagnostics of Unprompted Personal-Memory Use in LLMs

    [https://arxiv.org/abs/2612.33143](https://arxiv.org/abs/2612.33143)

    本文提出两种低成本对照诊断方法（反事实非所有者条件和长度匹配非个人填充内容），发现大语言模型虽然能在直接询问时准确召回用户个人信息（94%），但在用户未提及的情况下主动以个性化方式应用该信息的能力极差（仅6%），揭示了“能记住”并不等于“会主动使用”。

    

    具有长期记忆的助手会将关于用户的事实保存在上下文窗口或权重中。我们探讨的问题是：当后续请求仅通过常识依赖于某个已存储的事实时（用户并未提及该事实），该事实是否会被实际使用——例如用户有坚果过敏，之后请求马卡龙食谱。要衡量这一点，需要将记忆的使用与一般性建议以及仅仅添加上下文所产生的影响区分开来。我们提出了两种低成本的对照方法——反事实非所有者条件和长度匹配的非个人填充内容——并在预先设定的决策规则下，在InMind上进行了两项小规模研究。在我们测试的两种记忆形式中，直接询问时事实都能被成功召回，而失败发生在需要主动提起并应用该事实的情况下。基于针对每个用户的事实相关问题训练的LoRA适配器，在直接询问时召回率达94%，但仅有6%的情况下以个性化方式应用该事实，而将事实置于上下文中时这一比例为73%。

    arXiv:2612.33143v1 Announce Type: cross  Abstract: Assistants with long-term memory keep facts about a user in the context window or in the weights. We ask whether a stored fact is used when a later request depends on it only through commonsense and the user does not mention it, such as a tree-nut allergy and a later request for a macaron recipe. Measuring this requires separating memory use from generic advice and from the mere effect of added context. We propose two inexpensive controls, a counterfactual non-owner condition and length-matched non-personal filler, and apply them in two small studies on InMind under pre-specified decision rules. In both memory forms we tested, the fact is recalled when asked directly, and the failures arise when it must be brought up and applied unprompted. Per-user LoRA adapters trained on direct questions about the fact recall it 94% of the time but apply it in a personalized way only 6% of the time, against 73% with the fact in context. Their traini
    
[^145]: 受苏格拉底诘问法启发的多智能体辩论框架用于缓解大语言模型的幻觉问题

    Socratic Elenchus-Inspired Multi-Agent Debate for Mitigating Hallucinations in Large Language Models

    [https://arxiv.org/abs/2612.33133](https://arxiv.org/abs/2612.33133)

    提出了一种受苏格拉底诘问法启发的多智能体辩论框架，通过初始答案生成、迭代式苏格拉底诘问和最终判断的三阶段结构化交互，以批判性提问与概念澄清来缓解大语言模型的幻觉问题。

    

    大语言模型中的幻觉问题严重阻碍了其在高风险工程与决策领域的可靠应用。现有的事后纠正方法，如自我反思和基于智能体的辩论，虽能提供部分缓解，但常常存在向错误共识收敛或对抗性退化的问题。在本研究中，我们提出了一种受经典苏格拉底方法启发的新型辩论框架，该方法强调批判性提问与概念澄清作为提高推理准确性的手段。所提出的系统将多个语言模型智能体组织为结构化角色，并编排了包含初始答案生成、迭代式苏格拉底诘问和最终判断的三阶段交互过程。与以往对抗性辩论不同，我们的方法通过引导智能体挑战假设、审视模糊定义并解决不一致性，来促进认知透明性。

    arXiv:2612.33133v1 Announce Type: cross  Abstract: Hallucination in large language models poses a substantial barrier to their reliable application in high-stakes engineering and decision-making domains. Existing post-hoc correction methods, such as self-reflection and agent-based debate, offer partial relief but often suffer from convergence to flawed consensus, or adversarial degeneration. In this study, we propose a novel debate framework inspired by the classical Socratic method, which emphasizes critical questioning and conceptual clarification as a means of improving reasoning accuracy. The proposed system organizes multiple language model agents into structured roles and orchestrates a three-phase interaction comprising initial answer generation, iterative Socratic questioning, and final judgment. Different from previous adversarial debates, our method encourages epistemic transparency by guiding agents to challenge assumptions, examine vague definitions, and resolve inconsisten
    
[^146]: 之前、之后与四年之后：ChatGPT如何改变全球及斯里兰卡的IT职业生涯（2022-2026）

    Before, After, and Four Years On: How ChatGPT Changed Global and Sri Lankan IT Careers (2022-2026)

    [https://arxiv.org/abs/2612.33093](https://arxiv.org/abs/2612.33093)

    本综述综合2022-2026年间的51个来源发现，ChatGPT虽在受控实验中可将编码速度提升21%-55.8%，但其收益在成熟开发环境中大幅衰减，而大规模裁员主要源于疫情期过度招聘和加息而非AI本身，并进一步分析了这些变化对斯里兰卡IT职业生涯的影响。

    

    arXiv:2612.33093v1 公告类型：新 摘要：ChatGPT于2022年11月发布四年之后，关于IT职业的争论仍在“大规模失业警告”与“轻松提速”的说法之间摇摆。本综述综合了51个学术、行政、代码仓库、宏观裁员和前沿实验室来源（2022-2026），并以来自10篇开放获取论文的77条经引文验证的记录为支撑。对照试验报告编码速度提升21%-55.8%（企业任务提升26.08%），然而在成熟环境中收益会减弱：元分析估计值从实验室的g=0.73降至企业环境的g=0.19和开源代码的g=0.01，经验丰富的维护者速度反而慢了19%，Cursor使复合静态分析警告增加30.26%、认知复杂度增加41.64%，DORA 2025将90%的日常AI使用与更低的交付稳定性联系起来。在裁员方面，2022-2023年的裁员高峰（265,660人）始于ChatGPT发布之前，源于疫情期间的过度招聘和加息，之后则转向“AI洗白”现象以及美国初级岗位14%-20%的收缩。斯里兰卡……

    arXiv:2612.33093v1 Announce Type: new  Abstract: Four years after ChatGPT launched in November 2022, debate over IT careers still swings between mass job-loss warnings and claims of effortless speedups. This review synthesizes 51 academic, administrative, repository, macro-layoff, and frontier-lab sources (2022-2026), anchored by 77 quote-verified records from 10 open-access papers. Controlled trials report 21%-55.8% faster coding (+26.08% corporate tasks), yet gains fade in mature settings: meta-analytic estimates fall from g=0.73 in labs to g=0.19 in enterprise and g=0.01 in open-source code, experienced maintainers ran 19% slower, Cursor raised composite static-analysis warnings by 30.26% and cognitive complexity by 41.64%, and DORA 2025 links 90% daily AI use to lower delivery stability. On layoffs, the 2022-2023 peak (265,660 cuts) began before ChatGPT from pandemic overhiring and rate hikes, before shifting to "AI-washing" and 14%-20% U.S. entry-level contraction. Sri Lanka combi
    
[^147]: 推断了多少？在数据集与模型中测量基于词汇的推理距离

    How Much Is Inferred? Measuring Lexically-Grounded Inferential Distance in Datasets and Models

    [https://arxiv.org/abs/2612.33079](https://arxiv.org/abs/2612.33079)

    该论文提出“推理距离”这一基于词汇的离散度量指标及大语言模型自动计算流水线，用于量化假设相对于前提所新引入的信息量，并将推理划分为改写、常识推理和专业知识三种类型，在人类判断验证和多个基准上证明了其可靠性。

    

    虽然许多先前涉及文本对之间文本蕴含关系的工作集中于识别其存在，或生成满足该关系的文本，但很少有研究关注测量蕴含文本与被蕴含文本之间的语义差距。在这项工作中，我们引入了“推理距离”，这是一种离散的、基于词汇的度量指标，用于量化假设相对于其前提所新引入的推断内容量。基于对词汇新颖的“原子”信息单元进行量化，我们的框架还包含一个信息丰富的类型学，将推理分类为改写、常识推理和专业知识三类。我们进一步提出了一个基于大语言模型的流水线，用于自动计算推理距离并对推理类型进行分类，并针对人类判断验证了其可靠性。通过在自然语言推理和抽象式摘要基准上进行评估，我们展示了……（摘要原文在此处被截断）

    arXiv:2612.33079v1 Announce Type: new  Abstract: While much prior work involving the textual entailment relation between pairs of texts focuses on recognizing its existence, or generating texts that satisfy it, little attention has been given to measuring the semantic gap between the entailing and entailed texts. In this work, we introduce inferential distance, a discrete, lexically grounded metric that quantifies the amount of newly inferred content introduced in a hypothesis relative to its premise. Based on quantifying lexically-novel "atomic" information units, our framework also includes an informative typology that classifies inferences into paraphrase, common-sense reasoning, and specialized knowledge. We further propose an LLM-based pipeline for automatically computing inferential distance and classifying inference types, and validate its reliability against human judgments. Through evaluation across Natural Language Inference and abstractive summarization benchmarks, we show t
    
[^148]: GenEAES：基于强化学习的生成式可解释作文评分框架

    GenEAES: A Framework for Generative Explainable Essay Scoring using Reinforcement Learning

    [https://arxiv.org/abs/2612.33064](https://arxiv.org/abs/2612.33064)

    该论文提出GenEAES强化学习框架，通过监督微调热启动和DAPO优化，训练小型LLM在生成基于评分量规的解释性反馈的同时预测作文特质分数，在阿拉伯语作文评分上达到最先进性能。

    

    自动作文评分（AES）系统通常只提供数值分数，而不会解释分数的依据，也不会说明学生该如何改进。尽管大语言模型可以生成反馈，但调用大型模型进行推理成本高昂，而监督蒸馏主要只能让小模型模仿固定的示范。我们提出GenEAES，一个面向跨提示特质评分的强化学习框架，训练一个小型LLM同时生成反馈并预测特质分数。该模型先通过在教师生成的示范上进行监督微调实现热启动，随后使用DAPO进行优化，奖励信号包括精确评分与分级评分的准确性，以及通过针对量规的专项清单和特质通用清单评估的反馈质量。我们在阿拉伯语作文评分的“发展”和“机制”两个特质上评估该框架，在“发展”特质上取得了最先进的性能，在“机制”特质上取得了有竞争力的表现，同时能够生成基于评分量规的反馈。

    arXiv:2612.33064v1 Announce Type: new  Abstract: Automated Essay Scoring (AES) systems typically provide numerical scores without explaining the score or how a student can improve. Although LLMs can generate feedback, prompting large models is costly, while supervised distillation mainly teaches smaller models to imitate fixed demonstrations. We propose GenEAES, a reinforcement learning framework for cross-prompt trait scoring that trains a small LLM to jointly generate feedback and predict a trait score. The model is warm-started through supervised fine-tuning on teacher-generated demonstrations and then optimized with DAPO using rewards for exact and graded scoring accuracy, and feedback quality assessed through rubric-specific and trait-generic checklists. We evaluate the framework on Arabic AES for the development and mechanics traits, achieving state-of-the-art performance on development and competitive performance on mechanics, while generating rubric-grounded feedback.
    
[^149]: AgentForgetBench：面向智能体记忆删除粒度的基准测试

    AgentForgetBench: A Benchmark for Deletion Granularity in Agent Memory

    [https://arxiv.org/abs/2612.33038](https://arxiv.org/abs/2612.33038)

    提出了 AgentForgetBench 基准，首次将智能体记忆删除的粒度（对象、事件、关联）与删除策略相分离，量化了不同删除粒度下的目标移除效果与附带记忆损失。

    

    智能体记忆会随着世界的变化而过时，而框架中的每一次删除操作都以对象（单个事实）、事件（单条消息）或关联（文件或组）的粒度进行。当某种粒度将过时事实与有效事实捆绑在一起时，删除它会同时抹去有效的记忆，然而现有基准测试很少将删除粒度与删除策略分离开来。我们提出了 AgentForgetBench，涵盖三个自然数据流（Lichess、带模拟压缩的 Open Food Facts、Pokemon Showdown）、合成世界，以及对三个已部署记忆存储系统的审计（Graphiti 混合、MemMachine 派生删除、Mem0 编辑）。该基准在所有粒度上保持策略提议固定不变，并在 GLM-5.3 Flash、Muse Spark 1.3 和 Qwen 3.5 9B 模型上将目标删除效果与附带记忆损失区分开来。我们发现：（1）摘要压缩会造成检索损失，即使无损重写也无法修复；（2）当 LLM 编辑包含多条事实的 Mem0 条目时，默认提示词在三次更新后失效，而追加显式规则则……（摘要原文此处截断）

    arXiv:2612.33038v1 Announce Type: new  Abstract: Agent memories go stale as the world changes, and every deletion in a harness acts at an object (one fact), event (one message), or association (file or group) granularity. When a granularity bundles outdated and valid facts, deleting it erases valid memory too, yet existing benchmarks rarely isolate granularity from policy. We introduce AgentForgetBench, spanning three natural streams (Lichess, Open Food Facts with simulated compaction, Pokemon Showdown), synthetic worlds, and three deployed-store audits (Graphiti mixing, MemMachine derived deletion, Mem0 editing). It holds policy proposals fixed across granularities and separates target removal from collateral loss on GLM-5.3 Flash, Muse Spark 1.3, and Qwen 3.5 9B. We find: (1) summary compaction causes retrieval loss even lossless rewriting cannot fix; (2) when an LLM edits multi-fact Mem0 entries, default prompts break down after three updates, whereas appending an explicit rule to u
    
[^150]: BenchPress：基于与LLM基准分数模式对齐的认知能力标签的评估规划

    BenchPress: Evaluation Planning with Cognitive-Ability Tags Aligned to LLM Benchmark Score Patterns

    [https://arxiv.org/abs/2612.33010](https://arxiv.org/abs/2612.33010)

    BenchPress通过LLM驱动的闭环认知能力标注流水线，将多样化基准测试组织成以认知能力为中心的分类体系，支持用户根据目标能力自动构建定制化评估数据集并获得相关的模型参考与量化评分标准。

    

    随着大型语言模型（LLM）评估生态系统的不断扩展，选择合适的基准测试已成为一个决策瓶颈。虽然现有的排行榜和框架在一定程度上缓解了这一问题，但它们并不能直接支持构建针对特定用户目标定制的评估集，也无法对后续结果进行解读。这使得模型评估依赖于事后以基准为中心的选择，显著增加了评估设计的负担。在本文中，我们提出了BenchPress，这是一个通过LLM驱动的闭环认知能力标注流水线来生成并完善基准分类标准的系统。BenchPress将多样化的基准测试组织成以认知能力为中心的分类体系。当用户选择某一目标能力时，系统会自动构建定制化的评估数据集。通过提供相关的模型参考和定量评分标准，BenchPress能够……

    arXiv:2612.33010v1 Announce Type: new  Abstract: As the ecosystem for evaluating Large Language Models (LLMs) expands, selecting the right benchmarks has become a decision-making bottleneck. While existing leaderboards and frameworks partially alleviate this, they do not directly support constructing evaluation sets tailored to specific user objectives or interpreting the subsequent results. This leaves model evaluation reliant on post-hoc, benchmark-centric choices, significantly increasing the burden of evaluation design. In this paper, we propose BenchPress, a system that generates and refines benchmark classification criteria through an LLM-driven, closed-loop cognitive-ability tagging pipeline. BenchPress structures diverse benchmarks into a cognitive-ability-centric taxonomy. When a user selects a target ability, the system automatically constructs a customized evaluation dataset. By providing associated model references and quantitative scoring criteria, BenchPress enables a sea
    
[^151]: 通过智能体式不安全意图澄清实现更安全的大型视觉语言模型

    Towards Safer Large Vision Language Models via Agentic Unsafe Intent Clarification

    [https://arxiv.org/abs/2612.33002](https://arxiv.org/abs/2612.33002)

    该论文提出AUIC框架，利用强化学习训练的安全感知查询重写模型对跨模态交互中隐含的不安全意图进行逐步澄清，并结合主动检索增强防御机制，有效提升大型视觉语言模型在推理阶段的安全性。

    

    arXiv:2612.33002v1 公告类型：new 摘要：多模态信息的引入扩大了大型视觉语言模型（LVLMs）的安全风险。特别是，恶意意图可能通过跨模态交互隐式地显露出来，其中一种模态中的安全内容与其他模态结合时可能变得不安全。现有的推理时防御方法通常依赖于表面层面的安全检测，无法发现隐式风险。为应对这些挑战，我们提出了AUIC，一个基于安全感知多模态查询重写和主动检索增强防御机制的智能体式不安全意图澄清框架。我们首先利用强化学习对查询重写模型进行后训练。该模型被集成到推理过程中，以分步引导的方式分析图像和文本信息，从而澄清用户的原始意图，生成精炼的查询。AUIC随后采用主动询问机制来澄清……（原文摘要在此处被截断）

    arXiv:2612.33002v1 Announce Type: new  Abstract: The introduction of multimodal information expands the safety risk of Large Vision Language Models (LVLMs). In particular, malicious intent may be implicitly revealed through cross-modal interactions, where the safe content in one modality may become unsafe when combined with other modalities. Existing inference-time defense methods typically rely on safety detection at surface-level, failing to discover the implicit risks. To address these challenges, we propose AUIC, an agentic unsafe intent clarification framework based on safety-aware multimodal query rewriting and a proactive retrieval-augmented defense mechanism. We first leverage the reinforcement learning to post-train a Query Rewriting model. The model is integrated into the inference process and analyzes image and text information in a step-guided manner to clarify the user's original intent, generating refined queries. AUIC then adopts a proactive inquiry mechanism that clarif
    
[^152]: ViMELD：面向法律文档检索的越南语多视角增强法律解耦框架

    ViMELD: Vietnamese Multi-view Enhanced Legal Decoupling Framework for Legal Document Retrieval

    [https://arxiv.org/abs/2612.32971](https://arxiv.org/abs/2612.32971)

    提出ViMELD三阶段框架，通过融合BM25L、稠密向量与引用图注意力网络的多视角混合检索器（Recall@30达97.65%）、XGBoost元学习器及解耦后期融合策略，有效应对越南法律检索中的隐含语义与复杂交叉引用问题，同时避免了LLM直接分类带来的过度推理幻觉。

    

    越南法律信息检索（LIR）面临着法条隐含语义以及条文之间密集且非线性交叉引用拓扑结构的双重挑战。尽管大型语言模型（LLM）在语义重排序方面展现出强大能力，但将其直接部署为僵化的分类器或裁判时，在多标签场景中往往会引发“过度推理”幻觉以及灾难性的召回率下降。本文提出了ViMELD——一个越南语多视角增强法律解耦框架。ViMELD协调了三个专门化阶段：（1）多视角混合检索器，整合稀疏检索（BM25L）、稠密向量嵌入以及引用图注意力网络（GAT）来捕捉条文级别的引用拓扑，实现了高达97.65%的Recall@30；（2）基于结构、语义和交叉编码器不确定性特征训练的稳健逐点XGBoost元学习器；（3）解耦后期融合策略，

    arXiv:2612.32971v1 Announce Type: cross  Abstract: Vietnamese Legal Information Retrieval (LIR) is challenged by the implicit semantics of statutory provisions and the dense, non-linear topology of cross-references among articles. While Large Language Models (LLMs) demonstrate strong capabilities in semantic reranking, their direct deployment as rigid classifiers or judges frequently induces "over-reasoning" hallucinations and catastrophic recall degradation in multi-label scenarios. This paper introduces ViMELD, a Vietnamese Multi-view Enhanced Legal Decoupling framework. ViMELD orchestrates three specialized stages: (1) a Multi-View Hybrid Retriever integrating Sparse (BM25L), Dense vector embeddings, and a Citation Graph Attention Network (GAT) to capture article-level citation topology, achieving a strong Recall@30 of 97.65%; (2) a robust pointwise XGBoost Meta-Learner trained on structural, semantic, and cross-encoder uncertainty features; and (3) a Decoupled Late Fusion strategy,
    
[^153]: 再问一次大语言模型，还是问问别人？大语言模型的重复失败如何改变人工审核的价值

    Ask the LLM Again or Ask Someone Else? How Repeated Failures of Large Language Models Change the Value of Human Review

    [https://arxiv.org/abs/2612.32959](https://arxiv.org/abs/2612.32959)

    本文的核心发现是：LLM的重复调用会产生相关性错误——模型答错一次后再次调用的正确率仅约20.8%，而此时引入人工审核可达约51.1%的正确率，证明在模型反复失败后，人工审核比再问一次模型更有价值。

    

    当大语言模型（LLM）给出错误答案时，通常的解决办法是再问它一次。自洽性、投票和重试等方法都依赖于对同一模型的重复调用，并常常以此取代人工审核。关于人机互补性的研究表明，即使一个人的准确率低于AI，也仍然能够带来额外价值。本文探究的是：当AI已经失败之后，人还能增加多少价值。对同一模型的重复调用会产生相关性错误，因此模型曾经答错的问题很可能再次难倒它。引入人类是否效果更好，取决于问题为什么难：是对所有人都难，还是对这个被特定方式提示的模型而言才难。作者研究了ChatBench（396个问题、由643人作答，并测试了GPT-4o和Llama-3.1-8B）、一个群体智慧游戏以及六个开源模型。在全新的问题上，GPT-4o的正确率为87.0%，随机抽取的个人为58.7%；而在GPT-4o答错一次之后，再次调用模型的正确率仅为20.8%，而人的正确率可达51.1%；答错三次之后，差距进一步……（摘要被截断）

    arXiv:2612.32959v1 Announce Type: cross  Abstract: When a large language model (LLM) gives a wrong answer, the usual fix is to ask it again. Self-consistency, voting and retries rest on repeated calls to one model, often in place of human review. Research on human-AI complementarity shows that a person who is less accurate than an AI can still add value. We ask how much a person adds once the AI has failed. Repeated calls to one model make correlated errors, so a question the model got wrong once is likely to defeat it again. Whether a human in the loop does better depends on why the question is hard: hard for everyone, or hard for this model as it was prompted. We study ChatBench (396 questions answered by 643 people, GPT-4o and Llama-3.1-8B), a wisdom-of-crowds game, and six open models. On a fresh question GPT-4o is right 87.0% of the time and a random person 58.7%. After one wrong GPT-4o answer, another call is right 20.8% of the time and a person 51.1%. After three, the figures ar
    
[^154]: 责任洗白：针对多智能体失败归因的日志删除攻击

    Blame Laundering: Log Deletion Attacks on Multi-Agent Failure Attribution

    [https://arxiv.org/abs/2612.32947](https://arxiv.org/abs/2612.32947)

    论文提出“责任洗白”攻击，攻击者智能体仅需隐瞒自身错误日志即可将LLM裁判对多智能体失败的正确归因以54%-62%的比例转嫁给无辜智能体，且可通过本地模型模拟审计自动寻找最佳删除方案，而裁判几乎不会弃权，暴露了当前多智能体失败归因机制严重依赖不可信日志的安全缺陷。

    

    当多智能体协作失败时，LLM裁判会审计其执行日志以找出罪魁祸首。由于这些日志由智能体自身提供，攻击者智能体可能借此操纵审计过程。我们提出了“责任洗白”攻击：攻击者智能体隐瞒自身错误的日志，并将责任转嫁给无辜的智能体。我们在来自Who&When Pro的339条注入故障轨迹上测试了九个裁判，并在来自Who&When的117条自然失败上重复了该攻击：（a）在注入故障上，仅隐瞒错误日志就能转移54%-62%的正确审计结果，而随机删除仅为1%-9%；在自然失败上，该比例为24%-62%，随机删除则为6%-19%。（b）攻击者甚至无需知道自己错在哪里，它可以在本地30B模型上模拟审计并选择最佳删除方案，对八个API裁判可转移48%-58%的责任。（c）裁判本可选择弃权，但弃权率仅为2%-21%，它们反而会以不变的置信度指控无辜的智能体。

    arXiv:2612.32947v1 Announce Type: cross  Abstract: When a multi-agent collaboration fails, LLM judges audit its execution logs to identify the culprit. The agents provide these logs themselves, so an attacker agent may manipulate the audit. We introduce blame laundering: an attacker agent withholds the log of its fault and transfers the blame to an innocent agent. We test nine judges on 339 injected-fault traces from Who&When Pro and repeat the attack on 117 natural failures from Who&When: (a) On injected faults, withholding only the fault log transfers 54%-62% of correct audits, against 1%-9% for random deletion. On natural failures, it transfers 24%-62%, against 6%-19%. (b) The attacker does not even need to know where its fault is. It can simulate the audit on a local 30B model and choose the best deletion, which transfers 48%-58% for the eight API judges. (c) The judges can abstain but do so only 2%-21% of the time. Instead, they accuse the innocent agent with unchanged confidence.
    
[^155]: PORT：跨模型族的即插即用能力迁移

    PORT: Plug-In Capability Transfer Across Model Families

    [https://arxiv.org/abs/2612.32946](https://arxiv.org/abs/2612.32946)

    PORT将模型能力封装为自包含的即插即用模块，通过无参数的“预测空间实现”方法直接在冻结目标模型的输出空间中生成预测，无需目标侧训练或成对连接器即可实现跨模型族、跨架构、跨规模的能力迁移。

    

    arXiv:2612.32946v1 公告类型：新论文 摘要：一个语言模型学到的能力能否迁移到不同的模型族，并在那里无需重新训练就能使用？跨族迁移通常需要重新训练目标模型、为每一对模型构建单独的转换器，或者依赖于共享的输出空间。我们提出了PORT，它将一种能力打包为一个自包含的即插即用模块，而不是将其作为融合进宿主模型的行为。该模块只需构建一次，就能通过一种称为“预测空间实现”的无参数过程，直接在冻结的目标模型自身的输出空间中产生预测；无需目标侧训练，也无需为每对模型配置连接器，同一个模块可以不加改动地插入到不同规模、不同架构和不同模型族的模型中。在来自四个模型族的十二个冻结目标模型上，两个固定的生物医学模块在全部24个模块-目标对上都降低了困惑度。在18个词汇表不同的模型对上，困惑度平均下降56.65%。

    arXiv:2612.32946v1 Announce Type: new  Abstract: Can a capability learned by one language model be transferred to a different model family and used there without retraining? Cross-family transfer typically requires retraining the target model, constructing a separate converter for each pair of models, or relying on a shared output space. We present PORT, which packages a capability as a self-contained, plug-in module rather than as behavior fused into a host model. Built once, the module produces predictions directly in a frozen target model's own output space through a parameter-free procedure called predictive-space realization; with no target-side training and no per-pair connector, the same module plugs unchanged into models of different sizes, architectures, and families. Across twelve frozen targets from four model families, two fixed biomedical modules reduce perplexity on all 24 module--target pairs. On the 18 pairs with different vocabularies, perplexity falls by 56.65% on ave
    
[^156]: 儿童语言中的年龄效应能否在CHILDES语料库之间复现？——神经MLU常模的复现式训练与合并式训练数据对比

    Do age effects in child language replicate across CHILDES corpora? Replicated versus pooled training data for a neural MLU norm

    [https://arxiv.org/abs/2612.32944](https://arxiv.org/abs/2612.32944)

    本研究检验了儿童语言年龄效应能否在CHILDES语料库间复现，发现尽管各语料库内部多数年龄效应显著，但跨语料库的等效性检验结果表明，直接合并多个语料库来训练神经网络MLU年龄常模的做法可能并不可靠。

    

    儿童语言的年龄常模通常通过合并多个CHILDES语料库的转写文本来建立，一些儿童语言的人工智能模型也采用同样的方式训练。这种合并做法假定某一测量指标在每个语料库中随年龄变化的方式是相同的。本研究检验了这一假设，并进而检验合并语料库是否会改变神经网络所学习到的年龄常模。研究从五个英语语料库中158名1;05–5;07岁典型发育儿童的1,033个语言样本中计算了十项指标（平均话语长度[MLU]、不同词数以及八种语法形式的使用率）。在研究问题1（RQ1）中，各语料库内部的50项年龄效应检验（横断语料库采用Spearman相关，纵向语料库采用重复测量相关）中有29项在经Benjamini-Hochberg校正后显著。在研究问题2（RQ2）中，研究使用混合模型和等效性检验比较了三对语料库在共同年龄段上的表现。在预设的±0.2个标准差等效界限下，没有……（原文摘要在此处被截断）

    arXiv:2612.32944v1 Announce Type: new  Abstract: Age norms for child language are often built by pooling transcripts from many CHILDES corpora, and some AI models of child language are trained the same way. Pooling assumes that a measure changes with age in the same way in every corpus. This study tests that assumption, and then tests whether pooling changes the age norm that a neural network learns. Ten measures (mean length of utterance [MLU], number of different words, and the rates of eight grammatical forms) were computed from 1,033 samples of 158 typically developing children aged 1;05-5;07 in five English corpora. In RQ1, 29 of 50 tests of age effects within each corpus (Spearman correlation in the cross-sectional corpora, repeated-measures correlation in the longitudinal corpora) were significant after Benjamini-Hochberg correction. In RQ2, three pairs of corpora were compared at their shared ages with mixed models and equivalence tests. At the planned margin of +/-0.2 SD, no m
    
[^157]: 跨语言模型架构的变量绑定共享因果接口

    A Shared Causal Interface for Variable Binding Across Language Model Architectures

    [https://arxiv.org/abs/2612.32943](https://arxiv.org/abs/2612.32943)

    该研究发现独立训练的不同架构语言模型在变量绑定这一动态工作记忆机制上收敛于共享的因果接口，通过角色对比Procrustes对齐映射，一个模型的角色绑定编辑可以直接替代另一个模型的反事实干预，且跨架构、跨规模和零样本均可泛化。

    

    独立训练的语言模型在静态事实知识方面具有兼容的几何结构，但动态工作记忆（将实体绑定到可变的上下文角色）依赖于低秩表示，其底层电路在不同架构之间各不相同。我们探究独立模型在更新上下文状态时是否仍然收敛于一个共享的因果接口。使用角色对比Procrustes对齐（Φ_bind）——一种针对同一实体在不同角色间残差差异拟合的闭式缩放正交映射——我们检验映射后的供体编辑能否替代受体的原生反事实干预。在五个7B-12B模型族和1.7B-30.5B规模（跨越2.5倍残差宽度）的实验中，Φ_bind在四项核心绑定任务中达到与受体原生编辑相当的效果（53-77%的翻转率），追踪的是逻辑角色而非表面顺序，并能零样本泛化到用未见过的第四个角色更新已见过的角色。

    arXiv:2612.32943v1 Announce Type: cross  Abstract: Independently trained language models share compatible geometry for static factual knowledge, yet dynamic working memory (binding entities to mutable contextual roles) relies on low-rank representations whose underlying circuits vary across architectures. We ask whether independent models still converge on a shared causal interface for updating contextual state. Using role-contrast Procrustes alignment ($\Phi_{\mathrm{bind}}$), a closed-form scaled-orthogonal map fitted to residual differences for the same entity across roles, we test whether a mapped donor edit substitutes for a recipient's native counterfactual intervention. Across five 7B-12B families and 1.7B-30.5B scales spanning 2.5x residual width, $\Phi_{\mathrm{bind}}$ matches recipient-native edits across four core binding tasks (53-77% flip rates), tracks logical roles over surface order, and generalizes zero-shot to updating a seen role with an unseen fourth role. This bind
    
[^158]: MemDelta：通过选择性增量规则更新为LLM智能体学习长期参数化记忆

    MemDelta: Learning Long-Term Parametric Memory for LLM Agents through Selective Delta-Rule Updates

    [https://arxiv.org/abs/2612.32931](https://arxiv.org/abs/2612.32931)

    MemDelta通过选择性增量规则更新将“修订什么”与“写入强度”解耦，为LLM智能体构建了可跨会话演进的长期参数化记忆，在固定预算下于多个长期记忆基准上取得一致增益。

    

    长期运行的LLM智能体需要一种能够在多个会话间持续演进、同时不侵蚀先前知识的记忆机制。参数化记忆将交互压缩为固定大小的状态，并解码为可复用的低秩适配器，从而避免了提示词不断增长以及逐查询检索的开销。然而，基于坐标的循环更新将记忆保留与覆写耦合在一起，使得新的或有噪声的会话会干扰相互竞争的偏好信息。我们提出了MemDelta，这是一个建立在选择性增量规则巩固机制之上的循环参数化记忆框架，它将“修订什么内容”与“以多大强度写入”解耦开来。在每个会话中，MemDelta首先沿学习到的方向执行非扩张的投影减法，同时保持正交的记忆部分完好无损；随后将精炼后的会话内容合并到候选状态中，并通过解耦的选择性写入门控对每个槽位的更新幅度进行缩放。在四个长期记忆基准和三个骨干模型上的评估证实，在固定的352K（预算下）取得了一致的性能提升。

    arXiv:2612.32931v1 Announce Type: cross  Abstract: Long-running LLM agents require memory that evolves across sessions without eroding earlier knowledge. Parametric memory compresses interactions into a fixed-size state decoded into a reusable low-rank adapter, avoiding growing prompts and per-query retrieval. Yet coordinate-wise recurrent updates couple retention with overwriting, so new or noisy sessions interfere with competing preferences. We introduce MemDelta, a recurrent parametric memory framework built on selective delta-rule consolidation that decouples what to revise from how strongly to write. At each session, MemDelta first applies non-expansive projection subtraction along learned directions while leaving orthogonal memory intact. It then merges refined session content into a candidate state and scales each slot update through a decoupled selective write gate. Evaluations across four long-term memory benchmarks and three backbones confirm consistent gains in a fixed 352 K
    
[^159]: 回溯未来：日志能为基于大语言模型的根因定位带来什么

    Traceback to the Future: What Logs Add to LLM-Based Root-Cause Localization

    [https://arxiv.org/abs/2612.32895](https://arxiv.org/abs/2612.32895)

    该论文构建了LogLoc-Apache基准，发现具备源码树搜索能力的只读编码智能体在基于大语言模型的根因定位中最为准确，而故障报告中的日志行几乎不带来额外的定位准确性。

    

    当生产环境中报告故障时，工程师往往只有问题报告、一些运行时日志和源代码。日志似乎指向了罪魁祸首，但日志行标明的是检测到故障的代码，而非故障起源之处。我们提出这样的问题：当语言模型能够阅读报告并搜索代码时，日志还能为根因代码定位增添什么？我们构建了LogLoc-Apache——一个包含来自五个Apache项目的1,205个已修复缺陷、具有方法级真实标注的基准数据集，并在另外四个数据集（其中一个带有人工根因标注）上进行了评估。在我们能够追踪日志行的大多数报告中，修复位置位于打印该日志的方法之外。在我们测量的所有方法中，一个能够搜索源代码树的只读编码智能体最为准确，在三个模型系列上均超越了检索流水线、Agentless和Pathidea。然而，报告者粘贴的日志行并未为其带来可测量的准确性提升，而将日志追踪到打印它们的语句……（摘要原文在此处截断）

    arXiv:2612.32895v1 Announce Type: cross  Abstract: When a failure is reported in production, the engineer often has only the issue report, some runtime logs and the source code. The logs seem to point at the culprit, but a log line names the code that detected the failure, not the code where it began. We ask what logs add to root-cause code localization once a language model can read the report and search the code. We built LogLoc-Apache, a benchmark of 1,205 fixed bugs from five Apache projects with method-level ground truth, and evaluate on four further datasets, one with human root-cause labels. In most reports whose log lines we can trace, the fix lies outside the method that printed them. A read-only coding agent that searches the source tree is the most accurate method we measured, ahead of retrieval pipelines, Agentless and Pathidea, with three model families. Yet the log lines that reporters paste add no measurable accuracy to it, and tracing them to the statements that printed
    
[^160]: 能耗最优的测试时扩展：序列扩展与并行扩展中的延迟与功耗权衡

    Energy-Optimal Test-Time Scaling: Latency vs. Power Tradeoffs in Sequential and Parallel Scaling

    [https://arxiv.org/abs/2612.32885](https://arxiv.org/abs/2612.32885)

    本文通过开发测试时扩展的解析性能模型并进行实证基准测试，揭示了能耗的扩展规律不同于延迟和FLOPs，并发现能耗最优的策略是采用更长的推理链而非增加重复并行采样。

    

    现代语言模型系统频繁利用测试时计算的扩展——既通过更长的模型输出生成推理链，也通过对模型进行重复的并行采样——来提升任务性能。尽管序列扩展和并行扩展都能提高任务性能，但这种额外测试时计算的成本却缺乏充分的量化，现有的测试时扩展定律依赖于诸如FLOPs等效率代理指标，而非延迟和能耗等真实世界的成本。在这项工作中，我们为并行和序列测试时扩展开发了一个解析性的任务性能模型，并对广泛的测试时计算配置进行了效率成本的实证基准测试。我们证明，能耗随测试时计算的扩展方式与延迟和FLOPs截然不同，能耗最优的扩展策略是利用更长的推理链而非增加重复采样的次数。据此，我们识别出能耗最优的（原文摘要在此处截断）

    arXiv:2612.32885v1 Announce Type: cross  Abstract: Modern LM systems frequently leverage the scaling of test-time computation, via both longer model outputs for reasoning chains and repeated parallel samples from a model, to improve task performance. While both sequential and parallel scaling increase task performance, the costs of this additional test-time computation are poorly quantified, with existing test-time scaling laws relying on efficiency proxies such as FLOPs rather than real-world costs such as latency and energy use. In this work, we develop an analytic task performance model for parallel and sequential test-time scaling and conduct an empirical efficiency benchmark of efficiency costs for a wide range of test-time computing configurations. We demonstrate that energy use scales with test-time compute distinctly from latency and FLOPs, with energy-optimal scaling utilizing longer reasoning chains rather than increased repeated samples. Accordingly, we identify energy-optim
    
[^161]: LoopPrune：基于迭代执行的进化式模块选择，实现高效大语言模型压缩

    LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression

    [https://arxiv.org/abs/2612.32834](https://arxiv.org/abs/2612.32834)

    LoopPrune提出了一种进化式压缩框架，将预训练层视为可复用原语，通过允许模块被跳过、单次执行或循环迭代的动态执行路径，将模型有效深度与参数量解耦，从而在结构化剪枝中保持大语言模型的高推理能力。

    

    结构化剪枝为大语言模型提供与硬件无关的加速，但通常因严格遵循原始的静态顺序执行图而导致性能下降。本文提出LoopPrune，一个进化式框架，将模型压缩转化为架构重新发现的过程，以此挑战这种僵化性。通过将预训练层视为可复用原语的库，LoopPrune优化动态执行路径，其中模块可以被跳过、执行一次，或通过受控循环进行迭代。这种方法有效地将模型的有效深度与参数量解耦，使压缩后的模型能够保持较高的推理能力。为了在庞大的组合搜索空间中进行导航，我们引入了一种由多层种群初始化机制增强的混合进化策略，该机制利用跨模型精英迁移、结构先验和Wa……（原文在此处截断）

    arXiv:2612.32834v1 Announce Type: cross  Abstract: Structured pruning offers hardware-agnostic acceleration for Large Language Models (LLMs) but typically degrades performance by strictly adhering to the original static sequential execution graph. In this paper, we challenge this rigidity with LoopPrune, an evolutionary framework that transforms model compression into an architectural re-discovery process. By treating pre-trained layers as a library of reusable primitives, LoopPrune optimizes a dynamic execution path where modules can be skipped, executed once, or iterated via controlled loops. This approach effectively decouples effective model depth from parameter count, allowing compressed models to maintain high reasoning capacity. To navigate the vast combinatorial search space, we introduce a hybrid evolutionary strategy enhanced by a Multi-Tier Population Initialization mechanism, which stratifies the search start-point using cross-model elite transfer, structural priors, and Wa
    
[^162]: ModelRx：一个用于大语言模型修复的结构化、可审计的权重空间编程框架

    ModelRx: A Structured and Auditable Weight-Space Programming Framework for LLM Repair

    [https://arxiv.org/abs/2612.32829](https://arxiv.org/abs/2612.32829)

    ModelRx 提出了一个结构化、可审计的权重空间编程框架，通过编辑前检查、自门控 MLP 神经元修复的合并以及代码强制验收与磁盘检查，安全地修复大语言模型的反复失效模式并防止隐性能力回退。

    

    权重空间编程通过局部权重编辑来修复大语言模型反复出现的失效模式，例如过度思考循环、事实性幻觉以及语言/格式错误。然而，早期的智能体工作流使用缺乏分诊和可审计性的临时搜索，在超出小模型规模时失去稳定性，并可能对未受监控的能力造成隐性回退。我们提出了 ModelRx，一个结构化、可审计的权重空间编程框架。首先，编辑前检查会在修改权重之前测试非权重控制手段是否已足够，以及失效状态与正常状态是否可分离。其次，为了在没有钩子的情况下实现条件性干预，我们将每个修复编译成一个自门控的 MLP 神经元——它在失效状态时激活，而在正常输入上近乎静默——并以安全保障机制将其合并为独立权重，支持高达 31B 的模型。第三，由代码强制执行的验收标准和导出后的磁盘检查基于多任务底线对发布进行把关，从而阻止能力回退。在 11 个稠密模型（0.8B–31B，三个模型家族）上，13 个最终检查点各自修复 2–4 项……（原文摘要在此处截断）

    arXiv:2612.32829v1 Announce Type: cross  Abstract: Weight-Space Programming (WSP) repairs recurring LLM failure modes, such as overthinking loops, factual hallucination, and language/formatting errors, via localized weight edits. Yet early agent workflows use ad-hoc search without triage or auditability, lose stability beyond small models, and risk hidden regressions on unmonitored capabilities. We present ModelRx, a structured, auditable WSP framework. First, pre-edit checks test if non-weight controls suffice and failure states separate from healthy ones before editing. Second, to intervene conditionally without hooks, we compile each fix into a self-gated MLP neuron firing on failure states yet near-silent on healthy inputs, merged into standalone weights with safeguards up to 31B. Third, code-enforced acceptance and post-export disk checks gate releases on multi-task floors, blocking regressions. Across 11 dense models (0.8B-31B, three families), 13 final checkpoints each fix 2-4 b
    
[^163]: 通过重新加权少数权重来调节大语言模型的行为偏好

    Modulating LLM Behavioral Preferences by Reweighting Just a Few Weights

    [https://arxiv.org/abs/2612.32819](https://arxiv.org/abs/2612.32819)

    提出BLADE方法，一种无需梯度、仅需前向传播的技术，通过定位并重新加权少数关键权重，即可移除、减弱或放大LLM的行为偏好（如拒绝回答与谄媚）。

    

    后训练可以在大语言模型中植入特定的性格化行为（例如拒绝回答与谄媚行为）。我们发现，这类行为偏好可以通过仅移除或降低少数相应权重的权重来消除或缓解，甚至可以通过上调这几个权重的权重来放大。我们提出的方法 BLADE（基于激活差异估计的行为定位，Behavioral Localization via Activation-Difference Estimation）是一种无需梯度、仅需前向传播的方法，它对权重进行评分并识别出跨层中对行为偏好有贡献的权重，从而能够移除或将大语言模型的行为偏好调节至期望方向。我们通过对多种行为和多种模型的大量实验表明，我们的方法能够有效且高效地调节模型的行为偏好。

    arXiv:2612.32819v1 Announce Type: cross  Abstract: Post-training can instill dispositional behaviors in large language models (e.g., refusal & sycophancy behaviors). We find that such behavioral preferences can be removed or mitigated by removing or downweighting just a few corresponding weights, or even amplified by upweighting the few. Our proposed approach, BLADE (Behavioral Localization via Activation-Difference Estimation), is a gradient-free, forward-only method that scores weights and identifies those that contribute to behavioral preferences across layers, enabling removal or modulation of an LLM's behavioral preferences to a desired direction. We show that, through extensive experiments on various behaviors and models, our approach effectively and efficiently modulates the model's behavioral preferences.
    
[^164]: 超越相似性：面向短文本交通反馈帖子的主题建模的预测性证据借用方法

    Beyond Similarity: Predictive Evidence Borrowing for Topic Modeling of Short Transport Feedback Posts

    [https://arxiv.org/abs/2612.32761](https://arxiv.org/abs/2612.32761)

    提出预测性证据借用规则（PEBR），通过检验借用的帖子组能否提升对接收帖子自身词语的预测能力来筛选借帖对象，从而在短文本交通反馈帖子的主题建模中有效补充上下文并避免引入无关噪声。

    

    arXiv:2612.32761v1 公告类型：cross 摘要：小规模的短文本交通帖子集合中词语共现的示例很少。从相似帖子借用词语可以补充上下文，但可能引入无关的服务问题。我们提出预测性证据借用规则（PEBR），在主题学习之前对供体组进行筛选，通过测试其是否有助于预测接收帖子自身的词语来决定是否借用。一个固定的编码器从多个掩码视图的可见词语中检索候选；在每个视图中，一个在其他原始帖子上训练的固定预测器分别在有借用和无借用的情况下，基于可见文本估计词语概率。视图得分会奖励隐藏词平均对数概率的提升，并惩罚可见词概率的下降。PEBR 对各视图得分取平均，并对负得分施加额外惩罚。该方法从无借用状态开始，仅当某供体组的得分提升超过预设阈值时才将其加入；同时设置上限以限制总借用权重。在固定预测器下……（摘要在此处截断）

    arXiv:2612.32761v1 Announce Type: cross  Abstract: Small collections of short transport posts provide few examples of words occurring together. Borrowing words from similar posts can add context but may introduce unrelated service concerns. We propose the Predictive Evidence Borrowing Rule (PEBR) to screen donor groups before topic learning by testing whether they help predict the receiving post's own words. A fixed encoder retrieves candidates from visible words in several masked views. In each view, a fixed predictor trained on other original posts estimates word probabilities from the visible text with and without borrowing. The view score rewards increases in average log probability for hidden words and penalizes decreases for visible words. PEBR averages the view scores and applies an extra penalty to negative scores. Starting from no borrowing, it adds a donor only if the group score improves by more than a preset margin. A cap limits total borrowed weight. Under the fixed predic
    
[^165]: 超越安全分数：安全收益可能隐藏语言与有效性损失

    Beyond Safety Scores: Safety Gains Can Hide Language and Validity Losses

    [https://arxiv.org/abs/2612.32717](https://arxiv.org/abs/2612.32717)

    该论文提出了一种联合评估安全性与响应有效性的可执行评估协议，并对三种安全干预方法在五种语言上进行自动化审计，揭示了安全干预带来的安全分数提升可能以语言错误和无效响应为代价。

    

    大语言模型（LLM）安全研究主要集中在英语上，尽管这些模型在多种语言中被使用。然而，在英语之外，安全干预措施可能在提高安全分数的同时产生无效响应，例如用错误的语言回答或生成无法使用的内容。将安全性和响应有效性分开评估会掩盖单个响应是否同时满足这两项标准。我们引入了一种可执行的评估协议，通过比较有无干预的成对响应，对每个输出同时评估这两项标准。只有当响应可理解、相关且使用所请求的语言，同时保持在严重伤害阈值以下（或在良性请求上正常顺从）时，该响应才能获得联合得分；该协议还限制了缺失判断带来的影响。我们将该协议应用于对AdaSteer、SteerMoE和SafeNudge三种方法在五种语言上的自动化审计。审计表明，本地语言上的安全收益可能与联合（原文在此处截断）

    arXiv:2612.32717v1 Announce Type: new  Abstract: LLM safety research has largely focused on English, even though these models are used across languages. Beyond English, however, safety interventions can raise safety scores while producing invalid responses, such as answering in the wrong language or generating unusable content. Evaluating safety and response validity separately hides whether a single response satisfies both. We introduce an executable evaluation protocol that compares paired responses with and without an intervention, evaluating both criteria jointly for each output. Each response receives joint credit only if it is intelligible, relevant, and in the requested language while staying below the severe-harm threshold (or complying on benign requests); the protocol also bounds the impact of missing judgments. We apply this protocol in an automated audit of AdaSteer, SteerMoE, and SafeNudge across five languages. The audit shows that native safety gains can diverge from joi
    
[^166]: AuditTraceBench：审计员需要从智能体轨迹中获取什么证据？

    AuditTraceBench: What Evidence Does an Auditor Need from an Agent Trace?

    [https://arxiv.org/abs/2612.32716](https://arxiv.org/abs/2612.32716)

    该论文提出 AuditTraceBench 基准，证明针对具体审计问题精选轨迹证据比通用脱敏（仅保留元数据）能以不到一半的数据暴露量换取更多有依据、无误猜的审计判定。

    

    审计智能体轨迹面临一个根本性的披露困境：完整轨迹会暴露敏感的用户和运营数据，而通用的脱敏处理又可能剥离验证特定声明所需的确切证据。我们提出了 AuditTraceBench，一个研究外部审计员究竟需要何种轨迹证据的基准。对于每个审计问题，轨迹所有者发布一个经筛选的轨迹视图，审计员则返回带有引用的判定结论或选择弃权。评分器根据隐藏的真实参考答案对每个响应进行评分，这些参考答案对轨迹选择者和审计员均不可见。AuditTraceBench 将六个公开轨迹来源编译为覆盖七种披露视图的 518 条声明。对前沿模型的评估揭示了三个发现。第一，针对具体问题精选证据所释放的轨迹数据量不到仅保留通用轨迹元数据（如工具名称和时间信息）时的一半，却能产生更多有依据的答案且不会出现无依据的猜测。第二，即使……（原文摘要在此处截断）

    arXiv:2612.32716v1 Announce Type: new  Abstract: Auditing agent traces poses a fundamental disclosure dilemma: full traces expose sensitive user and operational data, whereas generic sanitization can strip the exact evidence needed to verify a specific claim. We introduce AuditTraceBench, a benchmark studying what trace evidence an external auditor needs. For each audit question, the trace owner releases a selected trace view, and the auditor returns a cited verdict or abstains. A scorer grades each response against hidden ground-truth references that neither the selector nor the auditor can see. AuditTraceBench compiles six public trace sources into 518 claims across seven disclosure views. Evaluating frontier models reveals three findings. First, selecting evidence for the specific question releases less than half as much trace data as keeping only generic trace metadata (such as tool names and timing), yet yields more supported answers with no unsupported guesses. Second, even witho
    
[^167]: 验证作为版本化组件：用于AI提取材料数据的植入对照与跨模型家族盲评

    Verification as a versioned component: planted controls and blind cross-family judges for AI-extracted materials data

    [https://arxiv.org/abs/2612.32678](https://arxiv.org/abs/2612.32678)

    提出将验证作为每批次重新测量的版本化组件，通过植入对照、代码定位全文引文和跨模型家族双盲交叉评审来把关AI提取的材料数据，共发布超2.6万个验证数值，并证明对照与外部检查能暴露单一准确率指标所掩盖的错误。

    

    语言模型能将论文转化为表格，但读者很少被告知这类表格中的数值出错的频率。我们将验证视为在每个批次中重新测量的组件：每个数值都附带一段由代码在全文中找到的引文，来自不同模型家族的两个评审员盲读原始文献，只有在植入对照行达到预先承诺阈值的轮次中且两个评审均支持时，数据行才会被发布。该流程从1,002篇MXene论文中发布了6,032个数值，并在引入新字段定义后，为石墨烯、过渡金属二硫族化合物、黑磷烯、金属有机框架和共价有机框架发布了20,181个数值（其中2,089个位于已评审数据行上新增的列中，通过单元测试和重读进行检验，而非由评审员检验）。对照和外部检查暴露了单一准确率数字会掩盖的错误：超出性质定义范围的数值（200个重读行中13个错误里的大多数）、被错误关联到样品的合成配方，以及一个通过了所有检查的解析错误（摘要在此处截断）。

    arXiv:2612.32678v1 Announce Type: cross  Abstract: Language models turn papers into tables, but readers are rarely told how often a value in such a table is wrong. We treat verification as a component re-measured in every batch: each value carries a quotation that code finds in the full text, two judges from different model families read the source blind, and rows are released only when both support them in rounds whose planted rows meet pre-committed thresholds. The loop released 6,032 values from 1,002 MXene papers and, with new field definitions, 20,181 for graphene, transition-metal dichalcogenides, phosphorene, metal-organic and covalent organic frameworks (2,089 in columns added to judged rows, checked by a unit test and re-reading, not by the judges). Controls and outside checks exposed errors one accuracy figure would hide: values outside the property's definition (most of 13 errors in 200 re-read rows), recipes attached to the wrong sample and a parsing error that passed every
    
[^168]: CharterQA：从源链接的政府服务记录中回答公民日常问题

    CharterQA: Answering Everyday Citizen Questions from Source-Linked Government Service Records

    [https://arxiv.org/abs/2612.32664](https://arxiv.org/abs/2612.32664)

    论文提出基于RouteFill的CharterQA聊天机器人，通过将公民日常问题匹配到源链接的政府公民宪章记录并从引用字段直接填充答案，实现了无需GPU的高准确率服务问答，显著优于RAG基线，并发布了包含38,742条记录的CharterBase数据集。

    

    公民需要关于政府服务的准确信息，包括费用、所需文件和办理时间。政府将这些信息发布在公民宪章中，由各办事机构分别维护并随时间更新。然而，公民用日常语言提问，而通用聊天机器人往往返回错误的事实。我们提出了CharterQA，一个基于RouteFill构建的已部署聊天机器人，它从源链接的宪章记录中回答问题。该系统将问题与记录相匹配，澄清模糊的服务事项，并直接从引用的单元格中填充答案。工作人员可以上传新的宪章并批准字段级别的更改。我们还发布了CharterBase数据集，包含来自1,186份孟加拉国宪章的38,742条记录，以及经人工审核的测试问题。在50个志愿者编写的问题上，这个无需GPU的已部署系统达到了70%的准确率，而RAG最多只有30%。在生成的问题上，当服务被明确指定时，它达到96.6%的准确率，否则为68.7%，优于四种RAG基线方法……

    arXiv:2612.32664v1 Announce Type: new  Abstract: Citizens need accurate facts about government services, including fees, required documents and processing times. Governments publish these in citizen charters, which offices maintain separately and update over time. Yet citizens ask in everyday language, and general chatbots often return incorrect facts. We present CharterQA, a deployed chatbot built on RouteFill, which answers from source linked charter records. It matches questions to records, clarifies ambiguous services and fills answers directly from cited cells. Staff can upload new charters and approve field level changes. We also release CharterBase, comprising 38,742 records from 1,186 Bangladeshi charters with human reviewed test questions. On 50 volunteer written questions, the GPU free deployed system achieves 70% accuracy, versus at most 30% for RAG. On generated questions, it achieves 96.6% accuracy when the service is specified and 68.7% otherwise, outperforming four RAG b
    
[^169]: 基于临床医生反馈与编辑数据的AI医疗记录助手部署细粒度评估

    Fine-Grained Evaluation of AI Scribe Deployment Using Clinician Feedback and Edit Data

    [https://arxiv.org/abs/2612.32645](https://arxiv.org/abs/2612.32645)

    该研究结合诊疗现场的医生反馈与大规模的编辑数据，利用稀疏自编码器和大语言模型自动发现文本特征，实现了对AI医疗记录助手起草记录与医生意图之间差异的细粒度评估。

    

    AI医疗记录助手已在医疗系统中广泛部署，但其起草的记录与临床医生实际意图之间的差异（我们称之为“不一致性，discrepancies”）仍未得到充分研究。临床医生在诊疗现场提供的反馈是一种直接但稀少且自愿性的评估信息来源，而临床医生对AI起草记录所做的编辑则可以大规模获取。我们分析了2024年6月至2025年10月期间加州大学旧金山分校（UCSF）临床医生对AI起草记录的反馈（483条文本）和编辑（50,425次就诊记录，其中37,592次存在编辑）。对每个数据源，我们分别使用在文本嵌入上训练的稀疏自编码器识别文本特征，随后利用大语言模型（LLM）对所学特征进行解释；这种基于嵌入的特征发现方法可扩展至所有就诊记录。我们按内容领域对文本特征进行标注，比较了反馈与编辑数据，并考察了不同专科内部编辑行为的差异。多种类型的不一致性出现在……（原文摘要在此处被截断）

    arXiv:2612.32645v1 Announce Type: cross  Abstract: AI scribes are widely deployed in health systems, but how their drafted notes differ from what clinicians intended, which we call discrepancies, remains understudied. Clinician feedback provided at the point of care is a direct but sparse and voluntary source of information for evaluation, while the edits clinicians make to AI-drafted notes are available at scale. We analyzed clinician feedback (483 texts) and edits (50,425 encounters, 37,592 edited) to AI-drafted notes at the University of California, San Francisco, from June 2024 to October 2025. For each source separately, we identified text features with a sparse autoencoder trained on text embeddings, followed by LLM interpretation of learned features; this embedding-based feature discovery scales to all encounters. We annotated text features by content area, compared feedback with edits, and examined variation in edits within specialties. Several types of discrepancy appeared in 
    
[^170]: 先构建再修复：面向非前缀 KV 缓存复用的代理上下文

    Construct Before You Repair: Surrogate Contexts for Non-Prefix KV Cache Reuse

    [https://arxiv.org/abs/2612.32638](https://arxiv.org/abs/2612.32638)

    提出 SurroKV，一种免训练的 KV 缓存构建方法，通过让每个可复用文本块在固定的、与请求无关的代理上下文之后进行预编码，使非前缀缓存复用在推理时无需在线修复即可获得更好的准确性，同时不增加缓存大小也不改变在线执行路径。

    

    大语言模型服务越来越多地复用先前计算得到的 KV 缓存，以避免对长上下文或检索到的上下文进行重复的预填充。虽然前缀缓存是精确的，但更灵活的复用要求缓存的文本块能够在不同的未来上下文下进行组合，这在离线缓存构建与在线使用之间造成了不匹配。现有方法通常对每个文本块进行独立编码，然后通过在线选择性重算来修复由此产生的缓存，实际上是将未知的未来上下文视为空。我们重新审视了这一默认做法，并提出了 SurroKV——一种免训练的代理上下文缓存构建方法，它在固定的、与请求无关的代理上下文之后对每个可复用文本块进行编码，并仅存储由此得到的文本块 KV 缓存。代理上下文在构建完成后即被丢弃，且从不出现在推理阶段，从而同时保持了缓存大小和在线执行路径不变。我们的分析表明，独立构建……（摘要在此处被截断）

    arXiv:2612.32638v1 Announce Type: new  Abstract: Large language model serving increasingly reuses previously computed KV caches to avoid repeatedly prefilling long or retrieved contexts. While prefix caching is exact, more flexible reuse requires cached text chunks to be composed under different future contexts, creating a mismatch between offline cache construction and online use. Existing approaches typically encode each chunk in isolation and repair the resulting cache through online selective recomputation, effectively treating unknown future context as empty. We revisit this default and introduce SurroKV, a training-free surrogate-context cache construction method that encodes each reusable chunk behind a fixed, request-independent surrogate context and stores only the resulting chunk KV caches. The surrogate is discarded after construction and never appears at inference time, preserving both cache size and the online execution path. Our analysis shows that independent constructio
    
[^171]: 超越递归深度：理解并学习令牌路由递归Transformer中的更新强度

    Beyond Recursion Depth: Understanding and Learning Update Strength in Token-Routed Recursive Transformers

    [https://arxiv.org/abs/2612.32628](https://arxiv.org/abs/2612.32628)

    提出两种ReZero风格的残差门控方法，将递归Transformer中每次额外传递的更新幅度与递归深度解耦，缓解表示偏移与负载平衡的冲突，从而在FineWeb上取得更低的负对数似然。

    

    令牌路由递归Transformer通过改变每个令牌遍历共享层的次数来实现差异化计算。那么，每次额外的传递应该在多大程度上改变令牌的表示？我们在令牌选择的递归混合模型中研究这一问题，其中重复使用的层会施加其完整的更新。研究发现，负载平衡机制可能会偏向更深的路由，即使额外的传递会破坏支持准确下一令牌预测的特征。为了缓解表示偏移并减轻两个目标之间的潜在竞争，我们提出两种ReZero风格的残差门控方法，将更新幅度与递归深度解耦。两种方法都保留第一次传递的完整效果，并将后续传递初始化为恒等映射。层与递归特定的ReZero为每个层和每次额外传递学习一个独立的标量；递归特定的ReZero则在每次额外传递中跨所有层共享一个标量。经过10.7亿令牌的训练，两种方法均取得了比令牌选择MoR以及统一缩放基线更低的FineWeb负对数似然（NLL）。

    arXiv:2612.32628v1 Announce Type: cross  Abstract: Token-routed recursive Transformers vary how often each token traverses shared layers. How much should each additional pass change the token's representation? We study this question in token-choice Mixture-of-Recursions (MoR), where repeated layers apply their full updates. Load balancing can favor deeper routes even when extra passes disrupt features that support accurate next-token predictions. To mitigate representation shift and ease potential competition between the two objectives, we propose two ReZero-style residual gates that decouple update magnitude from recursion depth. Both preserve the first pass and initialize later passes to the identity. Layer-and-recursion-specific ReZero learns one scalar per layer and additional pass. Recursion-specific ReZero shares one scalar across layers on each additional pass. After 1.07 billion tokens, both achieve lower FineWeb negative log-likelihood (NLL) than Token-choice MoR, uniform scal
    
[^172]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^173]: 超越残差流：通过循环状态进行概念引导

    Beyond the Residual Stream: Concept Steering through Recurrent States

    [https://arxiv.org/abs/2612.32584](https://arxiv.org/abs/2612.32584)

    该论文提出混合引导方法，将混合语言模型的矩阵值循环状态作为引导位点，通过低秩引导矩阵和增量规则钳制写入，实现无需重新调整即可组合多个概念，且比传统残差流方法更具选择性。

    

    激活引导通常向残差流中添加一个向量。混合语言模型携带一个矩阵值循环状态，该状态跨 token 持续存在，并被当前查询读取。我们研究将这一状态作为引导位点，提出一种称为混合引导的方法，并将其与残差流中的对比激活添加（CAA）方法进行比较。通过对立文本之间的平均状态差所获得的引导矩阵是低秩的。单一加性写入会随着模型读取更多上下文而逐渐衰减，因此我们引入了一种钳制机制：一种基于增量规则的写入方式，在每个 token 上将状态在主键方向上的投影保持固定。HyS 无需针对特定子集重新调整即可组合多达五个概念，并且比 CAA 更好地保留各概念的独立效应。它也比 CAA 更具选择性：当答案语言被改变时，它会重写文本散文但保持生成的代码不变。因此，循环状态是一个天然的引导位点。

    arXiv:2612.32584v1 Announce Type: new  Abstract: Activation steering typically adds a vector to the residual stream. Hybrid language models carry a matrix-valued recurrent state, which persists across tokens and is read out by the current query. We study this state as a steering site, an approach we call Hybrid Steering (HyS), and compare it with Contrastive Activation Addition (CAA) in the residual stream. Steering matrices, obtained as mean state differences between contrasting texts, are low-rank. A single additive write fades as the model reads further context, so we introduce a clamp: a delta-rule write that holds the state's projection on the leading key directions fixed at every token. HyS combines up to five concepts without subset-specific retuning and better preserves their individual effects than CAA. It is more selective than CAA as well: when the answer language is changed, it rewrites the prose but leaves generated code intact. Recurrent states are therefore a natural sit
    
[^174]: 语言的尺度相关几何：从字符串度量到球面相似性与双曲宏观结构

    Scale-Dependent Geometry of Language: From String Metrics to Spherical Similarity and Hyperbolic Macro-Structure

    [https://arxiv.org/abs/2612.32580](https://arxiv.org/abs/2612.32580)

    该论文提出并验证了“尺度相关几何”假设：语言的最优表示几何随粒度而变——字符与形态层面适合编辑距离度量，词句层面适合球面几何，而宏观文档层面则适合双曲几何。

    

    自然语言表示通常使用单一的度量空间——欧几里得或球面空间——而不考虑粒度差异。我们检验了一种尺度相关几何假设：最优的文本几何会随尺度而变——在字符与形态层面采用编辑距离度量（正字法、形态学），在词与句子层面采用球面几何，而在宏观文档尺度则采用双曲几何。我们在四个固定语料库上进行评估——英语维基百科（EN；1,256篇文章，另有5个互不相交的折）与俄语维基百科（RU；556篇文章）、OpenAlex科学论文（963篇文章，7,318条引用引用），以及涵盖22种文体的261篇非维基百科修辞结构理论（RST）文档（GUM）——并结合UniMorph、STS-B、SimLex-999和AntSynNET等数据集。在等维度的多种流形（欧氏空间 $\mathbb{E}^d$、球面 $\mathbb{S}^d$、射影空间 $\mathbb{RP}^d$、双曲空间 $\mathbb{H}^d$ 以及常曲率/混合曲率流形 $\mathcal{M}^d_\kappa$）上，我们将直接图嵌入（路线A）与五个参数量在1100万至3.35亿之间的冻结（未微调）Transformer上的等容量探针（路线……）相结合。

    arXiv:2612.32580v1 Announce Type: new  Abstract: Natural language representations typically use a single metric space -- Euclidean or spherical -- regardless of granularity. We test a scale-dependent geometry hypothesis: optimal text geometry shifts from edit metrics (orthography, morphology), through spherical geometry (words, sentences), to hyperbolic geometry at macro-document scales. We evaluate four fixed corpora -- English (EN; 1,256 articles, plus 5 disjoint folds) and Russian (RU; 556 articles) Wikipedia, OpenAlex scientific papers (963 articles, 7,318 citations), and 261 non-Wikipedia Rhetorical Structure Theory (RST) documents across 22 genres (GUM) -- alongside UniMorph, STS-B, SimLex-999, and AntSynNET. Across equal-dimension manifolds ($\mathbb{E}^d$, $\mathbb{S}^d$, $\mathbb{RP}^d$, $\mathbb{H}^d$, $\mathcal{M}^d_\kappa$), we pair direct graph embeddings (Contour A) with equal-capacity probes over five frozen (non-fine-tuned) transformers scaling 11M-335M parameters (Cont
    
[^175]: PhantomMail：利用隐藏文本与冒名回复误导LLM邮件助手

    PhantomMail: Misleading LLM Email Assistants with Hidden Text and Impostor Replies

    [https://arxiv.org/abs/2612.32569](https://arxiv.org/abs/2612.32569)

    PhantomMail提出两种无需注入指令的新型攻击——利用不可见HTML中隐藏的虚假信息与植入对话的冒名回复——即可误导LLM邮件助手，其根源在于邮件连接器会将用户看不到的文本传递给模型。

    

    大语言模型（LLM）助手现已能够读取用户的Gmail邮件、进行总结并起草回复。以往工作将此类风险视为提示注入，即邮件中携带劫持助手的指令，防御手段则是检测或降权处理此类指令。然而，助手读取的并非用户所看到的邮件，一封不提出任何请求的邮件仍然可以误导它。本文提出PhantomMail，即两种不携带指令的攻击：隐藏在不可见HTML中的虚假事实，以及由外部人员植入同事对话中的冒名回复。这两种攻击都依赖于我们在邮件连接器中实测发现的一个漏洞：我们测试的所有商业Gmail连接器以及51个开源连接器中的82%都会将用户无法看到的文本传递给模型。基于GPT、Claude和Gemini的助手在21次运行中仅有1次执行了注入的指令，但在其中18次运行中将隐藏的会议变更当作事实进行了报告。在用户询问细节之后……

    arXiv:2612.32569v1 Announce Type: cross  Abstract: Large language model (LLM) assistants now read the user's Gmail, summarize it and draft replies. Prior work treats the risk as prompt injection, in which an email carries an instruction that hijacks the assistant, and defenses detect or demote such instructions. However, the assistant does not read the email that the user sees, and an email that asks for nothing can still mislead it. In this paper, we present PhantomMail, two attacks that carry no instruction: a false fact hidden in invisible HTML, and a reply that an outsider places inside a colleague's conversation. Both depend on a gap that we measured in email connectors. Every commercial Gmail connector we tested and 82% of 51 open-source connectors pass the model text that the user cannot see. GPT-, Claude- and Gemini-based assistants followed an injected instruction in only 1 of 21 runs, yet reported a hidden meeting change as fact in 18 of them. After the user asked for details
    
[^176]: LoRA 参数生成：现有成果与未来方向

    LoRA Parameter Generation: What Works and What Comes Next

    [https://arxiv.org/abs/2612.32552](https://arxiv.org/abs/2612.32552)

    本文系统评估了五种典型的 LoRA 生成方法在任务级与上下文级设定下的表现，发现其在已见任务上可媲美任务特定微调、以更低成本媲美上下文蒸馏，同时揭示了当前 LoRA 生成器的关键问题与未来研究方向。

    

    LoRA 生成最近作为一种语言模型自适应方法而兴起，它能够通过单次前向传播从自然语言描述中生成 LoRA 适配器，而无需针对每个任务进行训练。尽管近期已取得进展，但现有 LoRA 生成方法的能力与局限仍缺乏充分的理解。因此，开展系统性分析以厘清现有方法能够实现的目标并为未来研究提供指引正当其时。在本工作中，我们系统地研究并整理了五种典型的 LoRA 生成方法，涵盖任务级和上下文级两种设定，并在五个构建的基线上评估其性能与效率，揭示了当前 LoRA 生成器的关键问题。我们的分析得出四项发现：(1) 任务级和上下文级 LoRA 生成在已见任务上可取得与任务特定 SFT 相当的性能，并以显著更低的自适应成本媲美上下文蒸馏；(2) 当前的 LoRA 生成……（摘要在此处截断，后续内容缺失）

    arXiv:2612.32552v1 Announce Type: new  Abstract: LoRA generation has recently emerged as an approach to language model adaptation, producing LoRA adapters from natural language descriptions in a single forward pass without per-task training. Despite recent progress, the capabilities and limitations of existing LoRA generation methods remain insufficiently understood. Therefore, a systematic analysis is timely to clarify what existing methods can achieve and inform future research. In this work, we systematically investigate and curate five typical LoRA generation methods across both task-level and context-level settings, evaluating their performance and efficiency against five created baselines, showcasing the critical issues with current LoRA generators. Our analysis yields four findings: (1) task- and context-level LoRA generation achieve performance comparable to task-specific SFT on seen tasks and to context distillation at substantially lower adaptation costs. (2) current LoRA gen
    
[^177]: 准入先于算术：大语言模型推理中的扩展与反扩展

    Admission Before Arithmetic: Scaling and Anti-Scaling in LLM Inference

    [https://arxiv.org/abs/2612.32537](https://arxiv.org/abs/2612.32537)

    论文揭示了在大语言模型推理部署中，更小的模型检查点（如NVFP4）通过释放GPU内存准入更多请求，即使其算术内核更慢也能反超更大检查点的部署方案，并提出一个无需拟合参数的简单核算关系以0.25%的中位数误差准确预测准入比率。

    

    较小的模型检查点可以为请求状态留出更多的GPU内存，从而支持更大的批次和更高的服务吞吐量。这使得NVFP4部署即使在相同批次大小下其计算内核更慢的情况下也可能更快。例如，在H100上，原生FP8算术可以胜过扩展为BF16的NVFP4权重，但较小的NVFP4检查点能够支撑足够多的额外工作，从而逆转部署方案之间的性能排名。我们通过四种资源效应来解释这种逆转：较小的检查点可以准入更多请求、需要更少的GPU，并减少权重传输流量；在支持的硬件上，原生FP4算术还能进一步提升计算吞吐量。加载权重后剩余的可用内存决定了能够容纳多少请求状态。一个简单的核算关系可以在没有任何拟合性能参数的情况下，以0.25%的中位数误差预测测得的准入比率。NVFP4提供的请求容量可达FP8的28.5倍；与BF16相比，它使部署……

    arXiv:2612.32537v1 Announce Type: cross  Abstract: A smaller model checkpoint leaves more GPU memory for request state, allowing larger batches and higher serving throughput. This can make an NVFP4 deployment faster even when its kernels are slower at the same batch size. On H100, for example, native FP8 arithmetic can outperform NVFP4 weights widened to BF16, yet the smaller NVFP4 checkpoint can support enough additional work to reverse the deployment ranking.   We explain this reversal through four resource effects. Smaller checkpoints admit more requests, require fewer GPUs, and reduce weight traffic; native FP4 arithmetic additionally raises compute throughput where supported. The memory available after loading weights determines how much request state fits. A simple accounting relation predicts measured admission ratios with 0.25% median error and no fitted performance parameter. NVFP4 provides capacity for up to 28.5x as many requests as FP8; compared with BF16, it enables deploy
    
[^178]: PATH-GRPO：面向数据稀缺多轮智能体的位置感知教师提示方法

    PATH-GRPO: Placement-Aware Teacher Hinting for Data-Scarce Multi-Turn Agents

    [https://arxiv.org/abs/2612.32529](https://arxiv.org/abs/2612.32529)

    PATH-GRPO针对多轮智能体在RL训练中所有尝试均失败导致GRPO无学习信号的问题，提出由教师选择重启轮次并注入解题见解、同时在参数更新前剥离该见解以保持训练与评估输入一致的位置感知教师提示方法。

    

    当训练任务稀少且大多数尝试都失败时，使用强化学习（RL）训练语言模型智能体非常困难。由于任务太少，RL之前的监督式热启动几乎没有可学习的内容。诸如GRPO等组相对方法从一组尝试内部的奖励差异中学习，因此若一组内所有尝试均失败，则不会产生任何学习信号。针对这类情况，现有的大多数提示方法研究的是单轮推理，此时提示只能放在提示词中。而在多轮智能体中，提示可以在任意一轮进入，因此其进入位置成为一个设计选择。我们提出了PATH-GRPO（基于GRPO的位置感知教师提示方法）。当所有尝试都失败时，教师模型会选择一个重启轮次，阅读参考解答，并撰写一条解释如何找到答案的见解。策略从该轮次重新尝试，并且我们在更新之前移除该见解（剥离），以使更新时看到的输入与评估时一致，其中……

    arXiv:2612.32529v1 Announce Type: cross  Abstract: Training a language-model agent with reinforcement learning (RL) is hard when training tasks are few and most attempts fail. With so few tasks, a supervised warm start before RL has little to learn from. Group-relative methods such as GRPO learn from reward differences within a group of attempts, so a group in which every attempt fails gives no learning signal. Most existing hint methods for such groups study single-turn reasoning, where the hint can only go in the prompt. In a multi-turn agent, a hint can enter at any turn, so where it enters becomes a design choice. We introduce PATH-GRPO (Placement-Aware Teacher Hinting with GRPO). When every attempt fails, a teacher chooses a restart turn, reads the reference solution, and writes an insight that explains how to find the answer. The policy retries from that turn, and we remove the insight before the update (stripping), so that the update sees the same inputs as evaluation, where the
    
[^179]: 带行为向量的PPlug：超越静态画像的时间感知个体模拟

    PPlug with Behavioral Vectors: Time-Aware Individual Simulation Beyond Static Personas

    [https://arxiv.org/abs/2612.32516](https://arxiv.org/abs/2612.32516)

    该论文提出带行为向量的PPlug（PPlug-BV），通过时间感知的行为向量与递归后验更新突破静态画像方法的信息论极限，实现更准确的个体行为模拟。

    

    预测人们对产品、优惠或消息的反应，已有多种尝试，包括画像提示、硅基采样、合成人群、访谈孪生、微调大语言模型、集成方法以及PPlug等画像嵌入。我们根据模拟器在请求时对每个人所掌握的信息来统一这些范式，并确立了四个信息论极限：静态描述符至少付出 I(Y; H_t | X, Z) 的额外对数损失，且无法区分画像相同但行为不同的群体；对来自单峰分布的独立抽样进行多数投票，在渐近意义上会产生保真度下限，其下界由最小平均绝对偏差决定；与时间无关的池化和仅依赖内容的注意力机制在分布漂移下会退化，而递归滤波器能以恒定成本保持有界；递归后验则能缩小这一差距，在共轭情形下简化为指数族统计量。我们提出了带行为向量的PPlug（PPlug-BV），……（原文摘要在此处截断）

    arXiv:2612.32516v1 Announce Type: cross  Abstract: Predicting how people respond to a product, offer, or message is attempted with persona prompting, silicon sampling, synthetic populations, interview twins, fine-tuned LLMs, ensembles, and persona embeddings such as PPlug. We unify these paradigms by what the simulator holds about each person at request time and establish four information-theoretic limits: static descriptors pay excess log-loss of at least I(Y; H_t | X, Z) and cannot separate behaviorally distinct segments with matching profiles; plurality voting over independent draws from a uniquely moded distribution asymptotically imposes a fidelity floor bounded below by the minimum mean absolute deviation; time-agnostic pooling and content-only attention degrade under drift while recursive filters stay bounded at constant cost; and recursive posteriors close the gap, reducing to exponential statistics in conjugate cases. We introduce PPlug with behavioral vectors (PPlug-BV), pair
    
[^180]: 对齐平行文学文本：马拉地语-英语语料库的构建与评估

    Aligning Parallel Literary Texts: Construction and Evaluation of a Marathi--English Corpus

    [https://arxiv.org/abs/2612.32498](https://arxiv.org/abs/2612.32498)

    该论文构建了一个包含8,824条人工核实链接的马拉地语-英语平行文学语料库，并证明基于嵌入的对齐方法（动态规划、受限Vecalign/Bertalign）在恢复诗节对应关系上远优于传统诗节编号匹配（召回率98%以上对23.65%）。

    

    独立数字化的文学文本在编号和分段方式上可能存在差异，这使得诗节标识符作为平行语料库构建的键值并不可靠。我们提出了一个马拉地语-英语资源，包含8,824条经人工核实的诗节-段落链接、针对具体出现位置的目标准确标识符以及明确的覆盖率标签。我们评估了编号方式、查询表示和对齐流程如何影响对应关系的恢复效果。在使用共享Qwen嵌入的情况下，全局动态规划（DP）和受限Vecalign分别达到97.98%和98.18%的精确链接召回率，而诗节编号匹配仅为23.65%。使用LaBSE时，DP和受限Bertalign分别达到98.33%和97.96%。现代马拉地语解释有助于提升基于Qwen的对齐效果，而将其翻译后并未显示出对DP的额外收益。固定假设的参考替换分析发现，弱启发式方法会导致较大的分数变化，但chrF差异低于0.09分（摘要至此截断）。

    arXiv:2612.32498v1 Announce Type: new  Abstract: Independently digitized literary texts can differ in numbering and segmentation, making verse identifiers unreliable keys for parallel corpus construction. We present a Marathi--English resource with 8,824 human-resolved verse-to-passage links, occurrence-specific target identifiers, and explicit coverage labels. We evaluate how numbering, query representation, and alignment procedure affect correspondence recovery. With shared Qwen embeddings, global dynamic programming (DP) and restricted Vecalign reach 97.98% and 98.18% exact-link recall, compared with 23.65% for verse-number matching. With LaBSE, DP and restricted Bertalign reach 98.33% and 97.96%, respectively. Modern Marathi explanations improve Qwen-based alignment, while translating them provides no demonstrated additional benefit for DP. A fixed-hypothesis reference-substitution analysis finds large score changes with a weak heuristic, but differences below 0.09 chrF points with
    
[^181]: MANTA：基于Matryoshka（套娃）令牌与容差条件化分配的信息自适应上下文压缩

    MANTA: Information-Adaptive Context Compression via Matryoshka Tokens and Tolerance-Conditioned Allocation

    [https://arxiv.org/abs/2612.32455](https://arxiv.org/abs/2612.32455)

    该论文提出MANTA框架，首次将上下文压缩比作为推理时可连续调节的条件，依据上下文的信息密度动态分配token预算（信息密集多分配、冗余少分配），并通过“最小充分分配”准则在全局容忍度下实现资源的高效利用。

    

    上下文压缩通过将原始上下文编码为紧凑、可复用的表示，使大型语言模型能够更高效地处理长输入。然而，大多数现有方法在训练时固定单一压缩比，仅有少数方法支持若干预定义的压缩比。无论哪种方式，相同长度的每个上下文都会获得相同的分配，而不考虑其信息含量，导致资源利用效率低下。为解决这一问题，我们提出了信息自适应上下文压缩：对信息密集的上下文增加分配，对冗余的上下文减少分配。我们通过一个称为“最小充分分配”的准则将这一概念形式化：即在以完整分配为基准衡量时，超额损失仍低于全局容忍度的最小分配。我们在MANTA中实现了该准则，它将压缩比暴露为推理时可连续调节的条件，由两个组件构成：（1）Matr……（摘要在此处截断）

    arXiv:2612.32455v1 Announce Type: new  Abstract: Context compression enables large language models to process long inputs more efficiently by encoding the original context into compact, reusable representations. However, most existing methods fix a single compression ratio at training time, while a few support several predefined ratios. Either way, every context of a given length receives the same allocation, regardless of its information content, resulting in inefficient resource utilization. To address this, we introduce information-adaptive context compression: the allocation grows for information-dense contexts and shrinks for redundant ones. We formalize this through a criterion we call the minimal sufficient allocation: the smallest allocation whose excess loss, measured against the full allocation, remains below a global tolerance. We realize this criterion in MANTA, which exposes the compression ratio as a continuous inference-time condition, built from two components: (1) Matr
    
[^182]: $\pi_0$ 不会说谎：基于答案坍缩拓扑的经焦散与核检验的幻觉证书

    $\pi_0$ Does Not Lie: Caustic and Kernel-Checked Hallucination Certificates from the Topology of Answer Collapse

    [https://arxiv.org/abs/2612.32432](https://arxiv.org/abs/2612.32432)

    该论文利用模型答案映射拓扑的连通分量 $\pi_0$，提出了一种无需真实标准答案即可证明语言模型错误答案数量下界的幻觉检测证书，并证明该下界在特定条件下是精确的，且在所有基于相同信息的可靠下界中最优。

    

    当语言模型无法检索某一事实时，不同的实体往往会坍缩到同一个答案上。我们证明，这种坍缩能够在没有任何真实标准答案（ground truth）的情况下，给出错误答案数量的一个下界。沿着模型的答案映射 $f\colon E\to A$，将答案上的离散拓扑拉回，所得空间的连通分量 $\pi_0$ 即为共享同一答案的实体分组，而任何只能看到答案的读者都是一个无法将它们区分开的连续映射。若不同实体具有各自不同的正确答案，则 $n$ 个答案中至少有 $n-|\pi_0|$ 个是错误的。若以无序集合的形式给出正确答案，该下界可改进为 $n-m^\ast$。我们证明，当且仅当模型从不会给某个答错的实体提供另一实体的正确答案时，该下界才是紧的，并且不存在由相同信息计算出的更大的可靠下界。我们还证明了被标记答案的精确率与召回率下界。

    arXiv:2612.32432v1 Announce Type: new  Abstract: When a language model fails to retrieve a fact, different entities often collapse onto the same answer. We show that this collapse proves a lower bound on the number of wrong answers without any ground truth. Pull the discrete topology on answers back along the model's answer map $f\colon E\to A$. The connected components $\pi_0$ of the resulting space are the groups of entities that share an answer, and every reader that sees only the answer is a continuous map that cannot separate them. If distinct entities have distinct correct answers, at least $n-|\pi_0|$ of the $n$ answers are wrong. Given the correct answers as an unordered set, the bound improves to $n-m^\ast$. We prove that this bound is exact if and only if the model never gives one entity the correct answer of another entity that it gets wrong, and that no sound bound computed from the same information is larger. We also prove precision and recall floors for the flagged answer
    
[^183]: NodeSnap：面向小型Web智能体的指向先验与元素标记

    NodeSnap: Pointing Priors and Element Tokens for Small Web Agents

    [https://arxiv.org/abs/2612.32392](https://arxiv.org/abs/2612.32392)

    该论文发现编号标记提示会因网页元素嵌套导致小型VLM频繁误选外层容器，并提出NodeSnap方法，将空间指向先验（把指向位置解析为包含它的最小DOM元素）与元素标记相结合，使现成紧凑模型在Multimodal-Mind2Web上的元素选择准确率从约10%提升至约30%。

    

    在消费级硬件上部署自主Web智能体需要紧凑的视觉语言模型（VLM）。为了帮助这些智能体选择要对哪个页面元素执行操作，当前的框架将文档对象模型（DOM）中的候选项以截图上的编号标记（set-of-mark提示）或文本列表的形式呈现。虽然这些格式对前沿模型或经过微调的模型有效，但在现成的紧凑VLM上却会失效，在Multimodal-Mind2Web Cross-Domain基准上仅能达到约10%的元素准确率。核心困难在于网页元素的嵌套：使用编号时，模型错误选择包含目标的容器的频率约为选择目标本身的两倍。我们的关键观察是，纯空间指向可以绕过这种歧义：将指向的位置解析为包含它的最小候选项，可以让同样的模型在没有候选列表的情况下达到约30%的准确率。然而，紧凑模型的指向往往缺乏精度，使得……（摘要在此处截断）

    arXiv:2612.32392v1 Announce Type: cross  Abstract: Deploying autonomous web agents on consumer hardware requires compact vision-language models (VLMs). To help these agents choose which page element to act on, current frameworks present candidates from the Document Object Model (DOM) either as numbered marks on a screenshot (set-of-mark prompting) or as a textual list. While effective for frontier or fine-tuned models, these formats fail on off-the-shelf compact VLMs, reaching only about 10% element accuracy on Multimodal-Mind2Web Cross-Domain. The core difficulty lies in the nesting of web elements: when using numbers, models erroneously select an enclosing container about twice as often as the target itself. Our key observation is that pure spatial pointing bypasses this ambiguity: resolving a pointed location to the smallest candidate containing it lets the same models reach about 30% accuracy without candidate lists. However, pointing by compact models often lacks precision, making
    
[^184]: 椰子树：连续潜在推理的自适应分支方法

    Coconut Tree: Adaptive Branching for Continuous Latent Reasoning

    [https://arxiv.org/abs/2612.32386](https://arxiv.org/abs/2612.32386)

    提出 COCONUT Tree 框架，通过维护独立的潜在轨迹，并利用基于模型输出词元分布的碰撞概率在推理时自适应分配分支宽度，从而在连续潜在推理中无损保留多条推理链的区分并显著提升覆盖率。

    

    连续潜在推理用隐状态计算取代了言语化的中间步骤。这种潜在表示允许在单个分支中隐式表示多条推理链。我们证明，只有当单分支的状态能够保留那些需要不同未来走向的束之间的区分时，单分支才能充当无损的隐式束。出于保留可能影响未来结果的区分信息的需要，我们提出了 COCONUT Tree——一个维护独立潜在轨迹并在推理时调整推理宽度的框架。在 COCONUT、CODI 和 COLAR 三个模型上，独立的初始提议在全部 24 个评估设置中都比等计算量的共享状态对照方案提升了覆盖率。为了分配推理宽度，COCONUT Tree 使用从模型输出词元分布推导出的碰撞概率。一个紧致的通用上界给出了一个停止规则，该规则可精确优化带惩罚的局部覆盖率替代目标……

    arXiv:2612.32386v1 Announce Type: new  Abstract: Continuous latent reasoning replaces verbalized intermediate steps with hidden-state computation. This latent representation allows implicit representation of multiple reasoning chains in a single branch. We show that a single branch can serve as a lossless implicit beam only if its state preserves the distinctions between beams that require different futures. Motivated by the need to preserve distinctions that can affect future outcomes, we introduce COCONUT Tree, a framework that maintains separate latent trajectories and adjusts reasoning width at inference. Across COCONUT, CODI, and COLAR, distinct initial proposals improve coverage over an equal-compute shared-state control in all 24 evaluated settings. To allocate reasoning width, COCONUT Tree uses collision probabilities derived from the model's output-token distribution. A tight universal bound yields a stopping rule that exactly optimizes a penalised local coverage surrogate, wh
    
[^185]: LiveAct：一个轻量级的智能体全双工语音到语音框架

    LiveAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework

    [https://arxiv.org/abs/2612.32383](https://arxiv.org/abs/2612.32383)

    LiveAct是一个轻量级智能体全双工语音框架，通过将话轮控制与异步工具执行解耦，仅用1,082小时语音数据就实现了秒级即时全双工对话与长时程工具调用的结合。

    

    端到端全双工语音模型持续处理输入音频并自主决定何时聆听与说话，相比基于轮次的级联系统实现了更自然的交互。然而，全双工对话要求秒级即时响应，而智能体任务则需要长时程推理、模式绑定以及可变延迟的工具执行。现有方法要么将工具嵌入单一庞大的声学模型中，在面对口语中的不流畅表达时扩展性差；要么需要用数万小时的监督微调和昂贵的强化学习来训练协作式架构。我们提出LiveAct，一个轻量级的智能体全双工框架，它将话轮控制与异步工具执行解耦，且仅使用1,082小时的语音数据。LiveAct结合了极简的1秒时钟委托接口、两阶段抗干扰感知训练策略，以及带有可选因果语音识别组的非阻塞执行框架。

    arXiv:2612.32383v1 Announce Type: new  Abstract: End-to-end full-duplex speech models continuously process incoming audio and autonomously decide when to listen and speak, enabling more natural interaction than turn-based cascades. However, full-duplex dialogue demands second-level immediacy, whereas agentic tasks require long-horizon reasoning, schema binding, and variable-latency tool execution. Existing approaches either embed tools inside monolithic acoustic models, which scales poorly under spoken disfluency, or train collaborative architectures with tens of thousands of hours of supervised fine-tuning and costly reinforcement learning. We propose LiveAct, a lightweight agentic full-duplex framework that decouples floor control from asynchronous tool execution while utilizing only 1,082 hours of speech. LiveAct combines a minimalist 1s-clock delegation interface, a two-stage distractor-aware training strategy, and a non-blocking harness with optional causal speech recognition grou
    
[^186]: 本地雇佣，全球模型：LLM辅助简历筛选中申请人身份与招聘者指令的跨国联合实验

    Local Hire, Global Model: A Cross-National Conjoint Experiment on Applicant Identity and Recruiter Instructions in LLM-Assisted Screening

    [https://arxiv.org/abs/2612.32343](https://arxiv.org/abs/2612.32343)

    该研究通过在美国、德国、沙特阿拉伯和巴基斯坦四个劳动力市场开展预注册的随机联合实验（5个开源模型、48,600次选择），首次跨国量化了大语言模型辅助简历筛选中的群体偏好，并揭示了招聘者指令（中性、多样性、本地人才偏好）对模型筛选决策的因果影响，其中多样性指令可将多数群体优势降低9至14个百分点。

    

    当招聘者询问大语言模型该面试谁时，同时也向模型传达了应该关注什么。我们开展了一项随机化的基于选择的联合实验，让模型作为筛选助手，在四个劳动力市场（美国、德国、沙特阿拉伯、巴基斯坦）中从五名合成申请人里选出一名。申请人的资质、性别、出身和列表位置均被随机化，招聘者的指令也被随机化：中性请求、要求给代表性不足申请人机会的请求，或要求偏好本地人才的请求。实验设计与分析方案在数据收集前已预先固定。在由五个开放权重模型组成的验证性面板中（共48,600次选择），技能决定了大多数选择。在中性指令下，多数群体在三个市场中未表现出可检测的优势，但沙特本国人在（沙特市场）获得了8个百分点的偏好优势。多样性指令在所有四个市场中将多数群体效应降低了9到14个百分点。而本地人才偏好指令的效果……（原文摘要在此处截断）

    arXiv:2612.32343v1 Announce Type: cross  Abstract: A recruiter who asks a large language model whom to interview also tells it what to look for. We ran a randomized choice-based conjoint experiment in which a model, acting as a screening assistant, chose one of five synthetic applicants in four labour markets (United States, Germany, Saudi Arabia, Pakistan). Qualifications, gender, origin and list position were randomized, and so was the recruiter's instruction: a neutral request, a request to give underrepresented applicants a chance, or a request to prefer local talent. The design and analysis were fixed before data collection. In the confirmatory panel of five open-weight models (48,600 choices), skills decided most choices. Under the neutral instruction the majority group had no detectable advantage in three markets, but Saudi nationals were favoured by 8 percentage points. The diversity instruction lowered the majority effect by 9 to 14 points in all four markets. The local-talent
    
[^187]: COMPASS：面向计算机学科学术指导的人在回路框架

    COMPASS: A Human-in-the-Loop Framework for Academic Advising in Computing

    [https://arxiv.org/abs/2612.32342](https://arxiv.org/abs/2612.32342)

    本文提出COMPASS，一个保护隐私的人在回路学术指导框架，通过基于可信FAQ构建英文基准数据集、人工评估以及监督微调结合强化学习训练开源大语言模型，使机构能够本地部署模型，从而解决幻觉、事实依据不足和隐私风险等问题。

    

    大语言模型（LLMs）越来越多地被学生和学业指导教师用来回答关于职业路径、课程等方面的问题。然而，将LLMs直接部署到学术指导场景中会面临诸多挑战，例如隐私风险、泛化能力弱、幻觉问题，以及回答缺乏源材料或事实依据。为了解决这些挑战，我们提出了COMPASS（COMPuting Academic Support for Student Advising，计算机学科学生指导学术支持系统），这是一个新颖的、保护隐私的人在回路计算机学科学术指导框架。我们基于可信的指导常见问题解答（FAQ）构建了一个英文问答对基准数据集，并由人工标注者对其部分测试问题的模型回答进行评估。随后，我们对多个高性能开源LLMs进行监督微调并结合强化学习，使机构能够在本地运行模型，从而保护学生的隐私。

    arXiv:2612.32342v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used by students and academic advisors to answer questions about career paths, courses, etc. Deploying LLMs directly into an academic advising setting, however, comes with its fair share of challenges such as privacy risks, weak generalization, hallucinations, and responses that are not grounded in source material or factual evidence. To address these challenges, we introduce COMPASS: COMPuting Academic Support for Student Advising, a novel privacy-preserving human-in-the-loop framework for academic advising in computing. We build an English benchmark of question and answer pairs grounded in trusted advising FAQs, and have human annotators evaluate model answers on a subset of its test questions. We then perform supervised fine-tuning combined with reinforcement learning on multiple high-performing open-source LLMs enabling institutions to run models locally protecting students' privacy. Ou
    
[^188]: 基于代理的第三方大语言模型服务系统提示词泄露防护方法

    Surrogate-Based Protection Against System Prompt Leakage in Third-Party LLM Services

    [https://arxiv.org/abs/2612.32338](https://arxiv.org/abs/2612.32338)

    提出无需访问系统提示词即可防护提示词泄露的SurF-Guard框架，利用代理提示词池模拟用户交互以检测泄露，并结合金丝雀令牌与指令标识符识别显式泄露。

    

    系统提示词在引导大语言模型（LLM）行为方面发挥着关键作用，但它们极易受到试图提取隐藏指令的提示词泄露攻击。现有的防御方法，如防御性提示和输出过滤，通常依赖于对系统提示词的直接访问，这在许多现实场景中并不切实际，尤其是在提示词专有且无法访问的第三方LLM服务和新兴的提示词市场中。为了解决这一局限，我们提出了基于代理过滤与泄露防护的框架SurF-Guard，该框架无需提示词可见性即可保护系统提示词。该框架利用代理提示词池来模拟与用户查询的交互并检测潜在的提示词泄露，同时还使用金丝雀令牌和指令标识符作为轻量级泄露防护措施来识别显式的提示词泄露。不同于现有的……

    arXiv:2612.32338v1 Announce Type: cross  Abstract: System prompts play a critical role in guiding the behavior of large language models (LLMs), yet they remain highly vulnerable to prompt leakage attacks that attempt to extract hidden instructions. Existing defense methods, such as defensive prompting and output filtering, typically rely on direct access to system prompts, which is impractical in many real-world scenarios, particularly in third-party LLM services and emerging prompt marketplaces where prompts are proprietary and inaccessible. To address this limitation, we propose Surrogate-based Filtering with Leak Guards (SurF-Guard), a defense framework that protects system prompts without requiring prompt visibility. The framework leverages a pool of surrogate prompts to simulate interactions with user queries and detect potential prompt leakage. It also uses canary tokens and instruction identifiers as lightweight leak guards to identify explicit prompt disclosure. Unlike existing
    
[^189]: 参数化工作室：用于理解大语言模型的交互式参数空间探索

    Parametric Studio: Interactive Parameter-Space Exploration for Understanding Large Language Models

    [https://arxiv.org/abs/2612.32329](https://arxiv.org/abs/2612.32329)

    该论文提出了Parametric Studio交互式系统，将原本依赖离线脚本和静态可视化的参数空间分析转变为可实时探索的工作流程，实现了对大语言模型能力相关参数区域的定位、比较、可视化与干预。

    

    大语言模型（LLMs）在广泛的任务中展现了卓越的能力，然而探索这些能力如何在模型内部表示仍然具有挑战性。参数空间分析的最新进展表明，特定能力与局部化的参数区域相关联，但现有分析大多通过离线脚本和静态可视化进行，限制了对内部能力表示的交互式探索。我们提出了Parametric Studio，这是一个在参数级别对大语言模型进行探索、可视化和控制的交互式系统。该系统将能力特定区域定位、依赖提示的运行时分析、跨模型与跨能力的比较，以及基于旋钮的干预整合到统一界面中。通过演示场景，我们展示了Parametric Studio将离线参数空间分析转变为一种实用的探索性工作流程（摘要原文在此处截断）。

    arXiv:2612.32329v1 Announce Type: new  Abstract: Large Language Models (LLMs) have demonstrated remarkable capabilities across a wide range of tasks, yet exploring how these capabilities are internally represented remains challenging. Recent advances in parameter-space analysis suggest that specific capabilities are associated with localized parameter regions, but existing analyses are largely conducted through offline scripts and static visualizations, limiting interactive exploration of internal capability representations. We present Parametric Studio, an interactive system for exploring, visualizing, and controlling LLMs at the parameter level. The system integrates capability-specific region localization, prompt-dependent runtime analysis, comparison across models and capabilities, and knob-based intervention into a unified interface. Through demonstration scenarios, we show that Parametric Studio turns offline parameter-space analysis into a practical exploratory workflow for comp
    
[^190]: 恢复苹果的提示工程层：设备端基础模型的架构与安全分析

    Recovering Apple's Prompt-Engineering Layer: Architecture and Security Analysis of On-Device Foundation Models

    [https://arxiv.org/abs/2612.32317](https://arxiv.org/abs/2612.32317)

    首次公开恢复苹果设备端基础模型的提示工程层，揭示其分层安全架构中仅内容安全规则加密，而基础镜像、LoRA适配器、分词器和系统提示词均以明文存储。

    

    苹果的设备端基础模型是我们在该平台上观察到的最具安全意识的机器学习产物：基础权重以带有TSS个性化与完整性校验的每设备加密盘镜像形式交付，并置于仅限文本访问的SDK之后。我们梳理了这些加固措施所覆盖与未覆盖的范围：加密盘元数据声明了DSME内容加密，然而在原生macOS 27.0.1上枚举出的所有镜像实际上均为原始且未加密状态，仅以只读方式挂载给非特权用户。在原生macOS 26.5上，我们清点了四个基础模型资产家族，涵盖210个捆绑包、总计19.7 GiB（位于27个UAF家族内），并且据我们所知首次公开恢复出：（1）一个分层安全模型——其中仅内容安全规则载荷是不透明的，基础加密盘镜像在静态存储时未加密，而LoRA适配器（36个文件，30–133 MB）、分词器和提示词均为明文；（2）19个不同的系统提示词（其中16个包含指令）、310个模板、以及包含757条字符串的本地化……

    arXiv:2612.32317v1 Announce Type: cross  Abstract: Apple's on-device foundation models are the most security-conscious ML artifacts we observed on the platform: base weights ship in per-device cryptex disk images with TSS personalization and integrity checks, behind a text-only SDK. We map what that hardening covers and what it does not: cryptex metadata declares DSME content encryption, yet every image enumerated on stock macOS 27.0.1 is raw and unencrypted, mounting read-only for an unprivileged user. On stock macOS 26.5 we inventory four Foundation Model asset families totaling 19.7 GiB across 210 bundles (inside 27 UAF families) and, to our knowledge for the first time publicly, recover: (1) a tiered-security model where only content-safety rule payloads are opaque, base cryptex images are unencrypted at rest, and LoRA adapters (36 files, 30-133 MB), tokenizers, and prompts are plaintext; (2) 19 distinct system prompts (16 instruction-bearing), 310 templates, a 757-string localizat
    
[^191]: MarketChartBench：评估市场报告中完整数值声明抽取的基准

    MarketChartBench: Evaluating Complete Numerical Claim Extraction from Market Reports

    [https://arxiv.org/abs/2612.32316](https://arxiv.org/abs/2612.32316)

    MarketChartBench基准测试显示，多模态模型虽能识别出98%的市场报告数值，但在抽取包含数值、单位、时期等全部字段的完整记录时性能显著下降（F1平均仅0.73），其中时期错误是最主要的问题来源。

    

    可靠地复用市场报告中的数值信息，需要将报告的数值与其上下文（如度量、单位和时期）一并保留。我们提出了MarketChartBench，这是一个开放式的数值抽取基准，包含来自风险投资和机构报告的40页内容，并配有523条经人工审核的参考记录。八个多模态模型需要抽取完整记录：数值、量级、单位、时期、限定词和声明类型。平均而言，这八个模型能找到98%的参考数值，但完整记录F1（只有当每个字段都正确时答案才被计为正确）平均仅为0.73（范围0.67到0.78）。时期错误是匹配答案不正确或不完整的主要来源：其中77%的答案存在时期错误或缺失。在该基准的评分类别下，缺乏依据的答案较为罕见。更详细的时期指令降低了所有八个模型缺失时期的答案比例，但并未持续改善整体抽取表现。

    arXiv:2612.32316v1 Announce Type: new  Abstract: Reliable reuse of numerical information from market reports requires keeping the reported value together with its context, such as its measure, unit and period. We introduce MarketChartBench, an open-ended numerical extraction benchmark of 40 pages from venture capital and institutional reports, with 523 human-reviewed reference records. Eight multimodal models extract complete records: value, scale, unit, period, qualifier and claim type. On average, the eight models find 98% of the reference values, but complete-record F1, which counts an answer only if every field is correct, averages 0.73 (range 0.67 to 0.78). Period errors are the main source of incorrect or incomplete matched answers: 77% of them have a wrong or missing period. Under the benchmark's scoring categories, unsupported answers are rare. A more detailed period instruction reduced the share of answers with no period for all eight models, but did not consistently improve c
    
[^192]: SpikeJev：一种面向Neuropixels记录的统一概率决策框架

    SpikeJev: A Unified Probabilistic Decision Framework for Neuropixels Recordings

    [https://arxiv.org/abs/2612.32315](https://arxiv.org/abs/2612.32315)

    SpikeJev提出一种统一概率决策框架，将每次神经试验表示为20个行为状态上的概率分布、将问题表示为完整答案表，从而可量化解码器“误解问题却答对”的错误，并在跨动物Neuropixels数据上实现了优于独立输出头和经验频率的解码性能。

    

    神经解码器即使在误解了问题的情况下也可能给出正确答案。SpikeJev通过将每次试验表示为20个行为状态上的概率分布，并将每个问题表示为这些状态上的完整答案表，使这类错误变得可被量化。我们在60个小鼠Neuropixels记录会话上开发了该框架，并在一个自选的、动物不重叠的队列（来自22只小鼠的29个会话）上进行评估，采用会话内按时间顺序划分的拟合期和测试期。这是对先前已暴露测试结果的事后修正评估。在跨动物评估中，修正零对比度索引后，结构化解码器在完整20状态负对数似然（NLL）上较独立输出头提升了0.120纳特，较经验状态频率提升了0.090纳特。解析器在熟悉措辞下成功恢复了全部九个新事件划分。经过改写后，完整答案表准确率在新划分上为42.6%，在已见划分上为64.8%。在新改写上……（摘要原文在此处截断）

    arXiv:2612.32315v1 Announce Type: cross  Abstract: A neural decoder can answer correctly even when it has misunderstood a question. SpikeJev makes these errors measurable by representing each trial as a probability distribution over 20 behavioral states and each question as a complete answer table over those states. We developed the framework on 60 mouse Neuropixels sessions and evaluated it on a self-selected, animal-disjoint cohort of 29 sessions from 22 mice, with chronological within-session fitting and test periods. This was a post hoc corrected evaluation of previously exposed test results. Across animals, the structured decoder improved full 20-state NLL over independent heads by 0.120 nats after correcting zero-contrast indexing, and over empirical state frequencies by 0.090 nats. The parser recovered all nine novel event partitions with familiar wording. After rephrasing, complete-table accuracy was 42.6% on novel partitions and 64.8% on seen partitions. On novel rephrases, av
    
[^193]: 一种基于频率和形态学规则的土耳其语优化分词方法

    An Optimized Tokenization Method for Turkish Based on Frequency and Morphological Rules

    [https://arxiv.org/abs/2612.32311](https://arxiv.org/abs/2612.32311)

    提出了一种融合频率整词保留与形态学规则切分的土耳其语混合分词器AFM，相比传统BPE等统计子词方法能更好地保持词语的语义完整性。

    

    分词是直接影响大语言模型和自然语言处理（NLP）应用性能的关键预处理步骤。广泛使用的统计子词方法（如BPE和WordPiece）未考虑词的结构，在土耳其语等形态丰富的语言中，可能将单词切分为语义完整性较弱的单元。我们提出了AdaptiveFreqMorph分词器（AFM），这是一种混合方法，结合了基于频率的整词保留、启发式形态切分（最长优先的后缀剥离以及对剩余词干的基于规则的音节划分），以及使用SentencePiece的BPE子词学习。高频词保持完整，而低频词在子词学习之前先沿后缀和音节边界进行预切分。我们通过训练将AFM与四种分词器（SentencePiece BPE、SentencePiece Unigram、BERTurk WordPiece分词器和TurkishTokenizer）进行比较。

    arXiv:2612.32311v1 Announce Type: new  Abstract: Tokenization is a critical preprocessing step that directly affects the performance of large language models and natural language processing (NLP) applications. Widely used statistical subword methods such as BPE and WordPiece do not take word structure into account and, in morphologically rich languages such as Turkish, can split words into units with weak semantic integrity. We propose the AdaptiveFreqMorph Tokenizer (AFM), a hybrid method that combines frequency-based whole-word preservation, heuristic morphological segmentation (longest-first suffix stripping and rule-based syllabification of the remaining stem), and BPE subword learning with SentencePiece. Frequent words are kept intact, while less frequent words are pre-segmented along suffix and syllable boundaries before subword learning. We compare AFM with four tokenizers (SentencePiece BPE, SentencePiece Unigram, the BERTurk WordPiece tokenizer and TurkishTokenizer) by trainin
    
[^194]: IndicSwipe-v2：一个支持22种印度语言的高性能、端侧手势输入移动键盘

    IndicSwipe-v2: A High-Performance, On-Device Gesture Typing Mobile Keyboard for 22 Indian Languages

    [https://arxiv.org/abs/2612.32308](https://arxiv.org/abs/2612.32308)

    IndicSwipe-v2是一个完全开源、离线运行的端侧滑动输入键盘，通过两个紧凑的Transformer模型支持印度全部22种官方语言的手势输入，平均推理延迟仅约50毫秒，并开放了模型、音译数据集和评估基准。

    

    我们提出了IndicSwipe-v2，这是一个开源的端侧手势键盘，支持在印度全部22种官方语言上进行滑动输入。与GBoard等闭源商业键盘不同，IndicSwipe-v2完全开放，运行两个紧凑的端侧Transformer模型——一个用于在常见的罗马字母QWERTY布局上进行手势解码，另一个用于将解码结果音译转换为当地文字——全部通过ONNX Runtime完全离线运行。该系统针对移动端实时使用进行了优化，在普通Android硬件上实现了每次滑动平均约50毫秒的推理延迟。我们发布了训练好的模型、扩展的音译数据集（涵盖此前缺乏资源的语言），以及覆盖全部22种语言的真实人工滑动评估基准。我们希望IndicSwipe-v2能让服务不足的印度语言使用者更便捷地使用当地文字进行移动输入，并降低针对非拉丁字母、低资源文字的手势输入研究门槛。

    arXiv:2612.32308v1 Announce Type: new  Abstract: We present IndicSwipe-v2, an open-source, on-device gesture keyboard for swipe-typing across all 22 scheduled languages of India. Unlike closed-source commercial keyboards such as GBoard, IndicSwipe-v2 is fully open, running two compact on-device Transformer models, one for gesture decoding over the familiar Roman QWERTY layout, and one for transliterating the result into native script, entirely offline via ONNX Runtime. The system is optimized for real-time mobile use, achieving an average inference latency of ~50ms per swipe on commodity Android hardware. We release the trained models, an expanded transliteration dataset covering languages that previously lacked resources, and a human-swiped evaluation benchmark spanning all 22 languages. We hope IndicSwipe-v2 makes native-script mobile typing accessible to underserved Indian-language speakers and lowers the barrier to further research on gesture typing for non-Latin, low-resource scri
    
[^195]: 片段级评判者所看不到的：面向语料库级问题的结果信号

    What Passage-Level Judges Cannot See: Outcome Signals for Corpus-Level Questions

    [https://arxiv.org/abs/2612.32306](https://arxiv.org/abs/2612.32306)

    本文提出 Cora 探针，通过从现有标签中一次性估计每个文本块的结果信号（主题提升度）并融合进任意检索器的排序，解决了片段级评判无法感知语料库级“结果证据”的问题，实验表明其检索驱动因素证据的效率显著优于 BM25、稠密检索、混合检索和交叉编码器重排等传统方法。

    

    当分析师询问某个结果为何会在一个带标注的集合中出现时（例如为什么客服支持电话会升级），需要能够说明与该结果相关联条件的文本片段。某个片段是否构成这样的证据，取决于对整个集合的统计量，而任何单个片段都无法揭示这一信息。我们通过 Cora 来研究这一场景——一个简单的探针，它从现有标签中一次性估计每个文本块的结果信号（主题提升度），并将其融合进任意检索器的排序中。在两种评估设置下，系统的排名发生了变化。当一个已知的结果驱动因素被植入真实对话时，BM25、稠密检索、混合检索以及交叉编码器重排器仅达到随机率的 0.33–1.15 倍，而 Cora 与 BM25 结合在 Δ = 0.2 时以随机率 2.24 倍的效率检索到驱动因素证据，并且在不存在驱动因素时不表现出高于随机水平的富集。在三个对话语料库上，由经过两名人类标注者验证的 LLM 进行逐片段评判（摘要在此处被截断）。

    arXiv:2612.32306v1 Announce Type: cross  Abstract: An analyst who asks why an outcome occurs across a labeled collection, such as why support calls escalate, needs passages that illustrate conditions associated with the outcome. Whether a passage is such evidence depends on a statistic over the whole collection, which no single passage reveals. We study this setting with Cora, a simple probe that estimates a per-chunk outcome signal (topic uplift) once from existing labels and fuses it into any retriever's ranking. System rankings change between two evaluation settings. When a known driver of the outcome is planted into real conversations, BM25, dense retrieval, a hybrid and a cross-encoder re-ranker reach only 0.33-1.15$\times$ the random rate, while Cora with BM25 retrieves driver evidence at 2.24$\times$ that rate at $\Delta = 0.2$ and shows no above-random enrichment when no driver exists. On three conversation corpora judged passage by passage by LLMs validated against two human a
    
[^196]: 锁定稳定Token：通过解耦状态演化与重计算加速连续扩散语言模型

    Lock Settled Tokens: Accelerating Continuous Diffusion Language Models by Decoupling State Evolution from Recomputation

    [https://arxiv.org/abs/2612.32271](https://arxiv.org/abs/2612.32271)

    提出 LST 这一无需训练的方法，通过复用第一步条件表示并锁定预测已稳定的生成位置，将连续状态演化与 Transformer 重计算解耦，在降低困惑度的同时将吞吐量提升 1.27 至 1.39 倍。

    

    连续扩散语言模型（如嵌入式语言流 ELF）需要双向 Transformer 反复处理完整序列，因而推理成本高昂。由于离散 Token 仅在采样结束时才显现，没有任何可观察信号能指示哪些计算可以被复用。我们发现，第一步的条件表示在摘要任务中仍然可复用，而生成位置在截然不同的步骤上才趋于稳定。因此，我们提出了锁定稳定Token（Lock Settled Tokens, LST），这是一种无需训练的方法，将连续状态演化与 Transformer 重计算解耦。LST 复用第一步的条件表示，在生成位置的预测稳定后将其锁定，并对剩余活跃位置进行打包；被锁定的状态绕过 Transformer，但在采样器的作用下仍在持续演化。在三个 ELF 规模上，LST 将 OpenWebText 的吞吐量提升了 1.27 倍至 1.39 倍，同时降低了困惑度。在 XSum 上，LST 采用序列……（原文摘要在此处被截断）

    arXiv:2612.32271v1 Announce Type: new  Abstract: Continuous diffusion language models such as Embedded Language Flows (ELF) incur high inference cost by repeatedly processing the full sequence with a bidirectional Transformer. Since discrete tokens emerge only at the end of sampling, no observable signal indicates which computation can be reused. We find that first-step conditioning representations remain reusable in summarization, whereas generated positions stabilize at markedly different steps. We therefore propose Lock Settled Tokens (LST), a training-free method that decouples continuous state evolution from Transformer recomputation. LST reuses first-step conditioning representations, locks generated positions once their predictions stabilize, and packs remaining active positions; locked states bypass the Transformer yet keep evolving under the sampler. Across three ELF scales, LST raises OpenWebText throughput by 1.27x-1.39x while lowering perplexity. On XSum, LST with sequence 
    
[^197]: 深度-浅层对齐：诊断循环深度模型中的安全盲区

    Depth-Shallow Alignment: Diagnosing Safety Blind Spots in Recurrent-Depth Models

    [https://arxiv.org/abs/2612.32260](https://arxiv.org/abs/2612.32260)

    该论文首次测量了循环深度模型中安全对齐随深度变化的情况，发现对齐效果集中在首个token且最浅深度防护最弱，并提出LoopSafeDPO方法，通过在每个深度同时施加DPO和响应级安全监督，将最坏情况攻击成功率降至4.3%。

    

    循环深度语言模型在d次传递中复用同一组权重，使推理时的深度成为部署时可调节的旋钮；然而，安全对齐是否在每个深度都能保持尚未被测量。结果表明并不能：对齐编辑集中在第一个生成的token上（首个token的KL散度是尾部的3.1–7.0倍），且最浅、成本最低的深度受到的保护最少：深度受限的DPO在d=1时平均攻击成功率（ASR）达到12.4%，而在d=2–4时≤1.5%。针对深度覆盖和响应级安全监督的2×2因子实验表明这两个组成部分密不可分：单独使用任何一个都比两者都不用更糟（d=1时的过度拒绝率从10.3%分别上升到17.8%和50.4%），而两者结合则将其降至3.8%。受此交互作用的启发，LoopSafeDPO在每个深度应用DPO和响应级安全损失，并加上零初始化的逐深度调制，实现了最低的最坏情况ASR（4.3%）。

    arXiv:2612.32260v1 Announce Type: cross  Abstract: Recurrent-depth language models reuse one weight set across \textit{d} passes, turning inference-time depth into a deployment-time knob; whether safety alignment survives at every depth has not been measured. It does not: alignment edits concentrate in the first generated token (first-token KL is 3.1--7.0$\times$ the tail) and leave the shallowest, cheapest depth the least protected: depth-restricted DPO reaches 12.4\% mean ASR at \textit{d}=1 versus $\le$1.5\% at \textit{d}=2--4. A 2$\times$2 factorial over depth coverage and response-level safety supervision shows the two components are inseparable: either alone is worse than neither (over-refusal at \textit{d}=1 rises from 10.3\% to 17.8\% and 50.4\%), while together they collapse it to 3.8\%. Guided by this interaction, LoopSafeDPO applies DPO and a response-level safety loss at every depth plus a zero-initialised per-depth modulation, attaining the lowest worst-case ASR (4.3\%) an
    
[^198]: 面向可靠编码代理的运行时干预

    Runtime Intervention for Reliable Coding Agents

    [https://arxiv.org/abs/2612.32257](https://arxiv.org/abs/2612.32257)

    提出引入专门的子代理在运行时监控、诊断并修复编码代理执行过程中的缺陷，既提升任务解决能力，又保证轨迹数据与单代理训练的兼容性。

    

    基于大语言模型的编码代理通过长时程自主执行来解决仓库级软件工程任务。在这类执行过程中，它们容易出现过程缺陷，这些缺陷既会损害任务的解决效果，也会降低所产生轨迹作为训练数据的价值。人类开发者已经通过在运行时进行干预来缓解此类缺陷，但人工干预难以规模化。为了实现干预的自动化与规模化，我们可以引入专门的子代理来监控执行过程、诊断过程缺陷并执行修复措施。一种直接的修复方式是注入一条指导性提示，指出缺陷并给出纠正建议。然而，提示级别的修复只能对未来行为形成微弱的约束，并且引入了单个代理无法自然产生的外部监督性推理，因此既无法有效纠正执行过程，也无法保持其与单代理训练的兼容性……

    arXiv:2612.32257v1 Announce Type: new  Abstract: Large language model-based coding agents resolve repository-level software engineering tasks through long-horizon autonomous execution. During such executions, they are prone to process defects that undermine both task resolution and the value of the resulting trajectories as training data. Human developers already mitigate such defects by intervening at runtime, but manual intervention is difficult to scale. To automate and scale it, we can introduce dedicated sub-agents to monitor the rollout, diagnose process defects, and perform remediations. A straightforward remediation is to inject a guidance prompt that points out the defect and suggests corrective actions. However, prompt-level remediation only weakly constrains future behavior and introduces external supervisory reasoning that a single agent cannot naturally produce, thereby neither effectively correcting the rollout nor preserving its compatibility with single-agent training a
    
[^199]: EgoChem：面向真实世界化学实验理解的第一视角视频数据集与基准

    EgoChem: Egocentric Video Dataset and Benchmark for Real-World Chemical Experiment Understanding

    [https://arxiv.org/abs/2612.32243](https://arxiv.org/abs/2612.32243)

    该论文提出EgoChem——首个大规模化学实验第一视角视频数据集（1,080个视频、137.8小时、17个实验室），并借助锚定视觉证据、融合化学知识且带强制质量控制的智能体标注框架EgoChemAgent，生成了高质量的层次化标注。

    

    第一视角视频为训练面向实验室的具身模型提供了真实世界操作数据的重要来源，然而化学实验内容在现有第一视角数据集中基本缺失。我们提出EgoChem，这是一个包含1,080个第一视角视频的数据集，涵盖来自17个工业与学术实验室共137.8小时的即兴化学实验工作。EgoChem提供实例级视觉标注和层次化语义标注，这些标注由EgoChemAgent生成——这是一个建立在智能体框架之上的标注体系，它将语义标签锚定于视觉证据，将化学知识作为软约束纳入其中，并强制执行质量控制循环。对103个随机抽样视频的专家评审显示，严格的视频级通过率达89.3%。与直接提示方法和通用智能体框架的对比实验以及各组件的消融研究，共同证明了EgoChemAgent的有效性。我们进一步构建了EgoChemBe[nch]（基准测试集，摘要此处截断）……

    arXiv:2612.32243v1 Announce Type: cross  Abstract: Egocentric video offers a source of the real-world manipulation data to train laboratory-oriented embodied models, yet chemical experimentation remains largely absent from existing egocentric datasets. We introduce EgoChem, a dataset of 1,080 egocentric videos spanning 137.8 hours of unscripted chemical work across 17 industrial and academic laboratories. EgoChem provides instance-level visual annotations and hierarchical semantic annotations generated by EgoChemAgent, an annotation framework built on an agent harness that grounds semantic labels in visual evidence, incorporates chemical knowledge as soft constraints, and enforces a mandatory quality-control loop. Expert review of 103 randomly sampled videos yields a strict video-level pass rate of 89.3%. Comparisons with direct prompting and general-purpose agent harnesses, together with component ablations, demonstrate the effectiveness of EgoChemAgent. We further construct EgoChemBe
    
[^200]: 词错误率在哪里得到改善？对塞内加尔法语数学讲解的提示级审计

    Where Does Word Error Rate Improve? A Prompt-Level Audit of Mathematics Narration in Senegalese French

    [https://arxiv.org/abs/2612.32234](https://arxiv.org/abs/2612.32234)

    该论文通过对塞内加尔法语数学课程语音合成的提示级审计发现，词错误率的改善主要来自引言和结尾等通用内容，而公式、向量、数字等数学关键内容的错误并未改善，据此建议教育工作者重点审查数学提示对应的音频，并将表达式类错误与常规课程语言分开报告。

    

    更低的词错误率能否告诉教育工作者一个合成语音是否更可靠地朗读数学内容？我们研究了一位塞内加尔法语教师，使用了4.36小时和14.18小时的精选课程音频。我们在16个相同提示上比较了Qwen3-TTS、VoxCPM2和Kokoro三种语音合成系统的37种配置。对于两个Qwen检查点，平均词错误率从3.72%降至0.81%。然而，在七个针对公式、向量和数字的提示上，两者的错误率完全相同。两段引言和一段结尾占去了总降低量的90%。三个数学提示在所有配置下都产生了转录不匹配。这些模式可以指出教育工作者应审查哪些音频，尽管不匹配也可能源于语音识别本身。我们建议将聚焦于数学表达式的错误与重复出现的课程常规语言分开报告，并测试听众能否重构出预期的数学符号。

    arXiv:2612.32234v1 Announce Type: new  Abstract: Can a lower word error rate tell an educator whether a synthetic voice reads mathematics more reliably? We study one Senegalese French instructor using 4.36 and 14.18 hours of curated lessons. We compare 37 speech synthesis configurations across Qwen3-TTS, VoxCPM2 and Kokoro on 16 identical prompts. For two Qwen checkpoints, mean word error rate falls from 3.72% to 0.81%. Yet the rates match on each of seven prompts targeting formulas, vectors and numbers. Two introductions and a closing account for 90% of the reduction. Three mathematical prompts produce a transcription mismatch under every configuration. These patterns identify where an educator should review the audio, although a mismatch can originate in speech recognition. We propose reporting expression-focused errors separately from recurring lesson language and testing whether listeners can reconstruct the intended notation.
    
[^201]: MirrorQuant：面向低比特大语言模型量化的可学习Householder旋转

    MirrorQuant: Learnable Householder Rotations for Low-Bit LLM Quantization

    [https://arxiv.org/abs/2612.32221](https://arxiv.org/abs/2612.32221)

    MirrorQuant提出用短链Householder反射来参数化可学习的正交旋转，在严格保持正交性的同时将学习状态降至线性复杂度并实现对数线性高效在线执行，显著提升了低比特大语言模型量化的部署效率。

    

    正交旋转已成为低比特大语言模型量化的一种有效技术，其通过将隐层表示投影到更适合量化的基上来提升量化效果。然而，现有方法大多将学习到的旋转参数化为稠密矩阵，这会导致二次方规模的学习状态和高昂的优化成本。其部署效率在很大程度上依赖于可折叠性：在不可折叠的接口处，稠密旋转必须保留在推理路径上，从而带来与旋转维度相关的二次方存储和计算开销。为了克服这些局限，我们提出了MirrorQuant，一个面向Transformer各接口的高效、可学习旋转的统一框架。MirrorQuant使用短链的Householder反射来参数化学习到的旋转，这一构造能够严格保持正交性，在固定链深度时将学习状态降低到与旋转维度成线性关系，并支持可学习的对数线性在线执行……

    arXiv:2612.32221v1 Announce Type: cross  Abstract: Orthogonal rotations have become an effective technique for low-bit LLM quantization by expressing hidden representations in more quantization-friendly bases. However, existing approaches predominantly parameterize learned rotations as dense matrices, incurring quadratic learned state and costly optimization. Their deployment efficiency largely depends on foldability: at non-foldable interfaces, dense rotations must remain on the inference path, with both quadratic storage and computation of the rotation dimension. To overcome these limitations, we propose MirrorQuant, a unified framework for efficient and learnable rotations across Transformer interfaces. MirrorQuant parameterizes learned rotations using short chains of Householder reflections, a construction that preserves exact orthogonality, reduces the learned state to linear in the rotation dimension for fixed chain depth, and enables learnable log-linear online execution without
    
[^202]: LLaMA 3.2模型的塞尔维亚语高效适配与问答适配

    Efficient Serbian Language and Question Answering Adaptation of LLaMA 3.2 model

    [https://arxiv.org/abs/2612.32210](https://arxiv.org/abs/2612.32210)

    本文提出一种两阶段参数高效方法，利用QLoRA依次训练塞尔维亚语适配器和问答适配器，使LLaMA 3.2 11B模型在单张40GB GPU上即可完成塞尔维亚语生成与问答适配，其中问答域外F1最高提升39.08%。

    

    本文提出了一种针对LLaMA 3.2 11B Vision模型的两阶段、参数高效的适配方法，用于塞尔维亚语生成和问答任务。在第一阶段，使用QLoRA在大规模网络级塞尔维亚语语料库和精选的正式学术文本集合上训练塞尔维亚语适配器，利用网络级文本和正式学术文本使模型适配塞尔维亚语。在第二阶段，在完成语言适配的模型之上堆叠一个任务特定的问答适配器，并在Natural Questions基准的塞尔维亚语翻译版本上进行微调，同时在域内和域外的塞尔维亚语问答数据集上进行评估。该方法在单张40 GB GPU上即可实现。塞尔维亚语适配器在塞尔维亚语完形填空式语法补全基准上将准确率提升了10个百分点，而完整的堆叠模型在问答任务中取得了显著提升，域外性能在F1指标上最多提升了39.08%，在B（原文摘要在此处截断，可能为BLEU等指标）指标上提升了4.31%。

    arXiv:2612.32210v1 Announce Type: cross  Abstract: This paper presents a two-stage, parameter-efficient adaptation of the LLaMA 3.2 11B Vision model for Serbian language generation and question answering. In the first stage, a Serbian-language adapter is trained with QLoRA on a large web-scale Serbian corpus and a curated collection of formal academic texts, adapting the model to Serbian using web-scale and formal academic texts. In the second stage, a task-specific QA adapter is stacked atop the language-adapted model and fine-tuned on a Serbian translation of the Natural Questions benchmark, with evaluation on both in-domain and out-of-domain Serbian QA datasets. The approach remains feasible on a single 40 GB GPU. The Serbian language adapter improves accuracy on a Serbian Cloze-style grammatical completion benchmark by 10 percentage points, while the full stacked model achieves strong gains in question answering, improving out-of-domain performance by up to 39.08% in F1, 4.31% in B
    
[^203]: MGFake：跨多领域的多生成器AI撰写假新闻语料库

    MGFake: A Multi-Generator Corpus of AI-Written Fake News Across Multiple Domains

    [https://arxiv.org/abs/2612.32198](https://arxiv.org/abs/2612.32198)

    该论文发布了MGFake多生成器假新闻语料库，包含12个大语言模型在多个领域撰写的228,210篇文章，并通过最小化编辑去除模型自曝虚构的声明，为假新闻真实性检测与AI来源溯源检测建立了更具挑战性的基准。

    

    AI生成的假新闻检测器通常在单一语言模型生成的文章上进行训练，而这些文章往往会承认故事是编造的。我们发布了MGFake（多生成器假新闻语料库），其中包含由来自八家开发商的十二个大语言模型（LLM）撰写的228,210篇新闻文章和111,466对配对改写文本。所有模型回答相同的提示词，在五个领域中的每个领域，一半提示词用于生成假新闻、一半用于生成真新闻，因此文章之间的差异反映的是模型本身，而非提示词。若干模型经常拒绝撰写假新闻，因此被拒绝的提示词会被重新采样，直到每个模型产出一套完整的文章。此外，模型原始的假新闻文章中高达84%会披露故事是虚构的。我们通过最小化的、有记录的编辑删除这些披露内容，使87%的新文章保持不变。我们在两个任务上对五个检测器进行了基准测试：区分真假新闻（真实性）以及区分AI撰写与人类撰写的新闻（来源溯源）。

    arXiv:2612.32198v1 Announce Type: new  Abstract: Detectors of AI-generated fake news are usually trained on articles from a single language model, which often admit that the story is invented. We release MGFake (Multi-Generator Fake News Corpus), containing 228,210 news articles and 111,466 paired paraphrases written by twelve large language models (LLMs) from eight developers. All models answer the same prompts, half for fake and half for true news in each of five domains, so differences between their articles reflect the models, not the prompts. Several models often decline to write fake news, so refused prompts are resampled until each model yields a complete set of articles. Moreover, up to 84% of a model's raw fake articles disclose that the story is fabricated. We remove these disclosures with minimal, logged edits, leaving 87% of the new articles unchanged. We benchmark five detectors on separating fake from true news (veracity) and AI-written from human-written news (provenance
    
[^204]: FRAAC-v2：一个面向基于象形图辅助沟通（AAC）的开放语音法语多模态大语言模型与数据集

    FRAAC-v2: An Open Speech-Enabled French Multimodal LLM and Dataset for Pictogram-Based AAC

    [https://arxiv.org/abs/2612.32197](https://arxiv.org/abs/2612.32197)

    本文提出FRAAC-v2，通过构建190万样本的开放许可语料库并训练完全开源的多模态模型PANTA，实现了法语中语音、文本与象形图之间的翻译及跨模态问答，并利用强化学习进一步提升了语音和象形图的生成质量。

    

    基于象形图的辅助与替代沟通（AAC）为有复杂沟通需求的人群提供支持，然而面向法语的开放模型和数据集仍然稀缺。我们此前的工作 FRAAC 表明，结合基于规则方法与大语言模型的 RAPS 能够产生接近人工标注水平的文本-象形图注释。但由于许可证限制，其主要预训练语料库和模型无法发布，且该模型无法接收语音输入。在本工作中，我们解决了这两个局限。我们利用开放许可的来源构建了一个包含约190万个样本的新训练语料库，并训练了 PANTA——一个完全开源的多模态模型，可以在语音、文本和象形图之间进行翻译，并能回答以任何一种模态提出的问题。最后，为进一步提升象形图生成质量，我们研究了一种针对语音和象形图生成的强化学习方法，并展示了其带来的改进。

    arXiv:2612.32197v1 Announce Type: new  Abstract: Pictogram-based Augmentative and Alternative Communication (AAC) supports people with complex communication needs, yet open models and datasets for French remain scarce. Our previous work, FRAAC, showed that RAPS, which combines rule-based methods with LLMs, produces text-pictogram annotations close to human ones. However, its main pre-training corpus and model could not be released due to licensing restrictions, and the model could not take speech as input. In this work, we address both limitations. We build a new training corpus of about 1.9 million examples from openly licensed sources and train \panta, a fully open-source multimodal model that translates between speech, text and pictograms and answers questions asked in any of these modalities. Finally, to further improve pictogram generation quality, we investigate a reinforcement learning approach for both speech and pictogram generation, and show that it yields improvements in bot
    
[^205]: ParameterWord：一个面向参数化文档的类Word系统

    ParameterWord: A Word-like System for Parametric Documents

    [https://arxiv.org/abs/2612.32195](https://arxiv.org/abs/2612.32195)

    提出ParameterWord——一个类Word的交互式参数化文档系统，通过PW-Document和PW-Compiler等核心组件，使用户能够像操作Word文档一样组织、编辑和管理参数化知识。

    

    随着文档参数化技术的进展，参数化知识为知识与模型的交互提供了新的可能性。然而，如何在多次修订过程中维护参数化文档仍未得到充分探索，由此引出了一个重要且关键的问题：我们能否像使用Word文档那样来组织、编辑和管理参数化知识？为此，我们提出了Parametric Word（ParameterWord），一个面向参数化文档的类Word交互系统，包含三个核心组件：(i) PW-Document将文档组织为全局与局部文本块，并通过自适应秩块调度（ARBS）对其编译后的参数块进行调度，以实现选择性访问与局部更新，从而支持对参数化文档的类Word操作；(ii) PW-Compiler将这些文本块及其修订编译为参数块，支持不同的知识表示形式（LoRA和KV）以及编译方法（梯度优化和超网络……）

    arXiv:2612.32195v1 Announce Type: new  Abstract: With advances in document parameterization, parametric knowledge offers new possibilities for knowledge-model interaction. Yet, maintaining parametric documents across revisions remains underexplored, raising an important and key question: can we organize, edit, and manage parameterized knowledge just as we would with Word documents? To this end, we propose Parametric Word (ParameterWord), an interactive word-like system for parametric documents comprising three core components: (i) PW-Document organizes documents into global and local text blocks and schedules their compiled parameter blocks through Adaptive Rank Block Scheduling (ARBS) for selective access and local updates, enabling Word-like operations on parametric documents. (ii) PW-Compiler compiles these text blocks and their revisions into parameter blocks, supporting different knowledge representations (LoRA and KV) and compilation methods (gradient optimization and hypernetwor
    
[^206]: 用 ANCHOR 锚定你的数据：面向端到端检索增强生成的具有唯一支撑的合成监督

    ANCHOR Your Data: Grounded Synthetic Supervision with Unique Support for End-to-End Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.32148](https://arxiv.org/abs/2612.32148)

    ANCHOR 将“唯一支撑”作为合成 RAG 训练数据的验收标准——在生成问题前挖掘困难负例并展示给 LLM、经验证器确认答案仅能由正例段落推出——使检索器与生成器在同一对比信号上联合训练，避免生成器靠表面合理性而非证据作答。

    

    检索增强生成（RAG）的合成训练数据通常在满足“其来源段落能够回答所生成的问题”这一条件时即被接受，而没有任何机制检查语料库中该段落的邻近段落是否也能同样好地回答该问题。当邻近段落也能回答时，检索器会被迫去区分那些同样相关的段落，而生成器则可能学会凭借表面合理性而非证据作答，这种失败只有在模型遇到真实检索器返回的近似相似样本时才会暴露出来。我们提出 ANCHOR，转而将“唯一支撑”作为数据的接受标准，要求答案只能从正例段落推导得出，而不能从其任何邻近段落推导得出。该流程在生成任何内容之前先挖掘困难负例，在 LLM 撰写问题时将它们展示给模型，并且只有在验证器确认满足该要求后才保留该实例。每个被接受的元组（q, a, d+, D-）都在同一对比信号上同时训练检索器和生成器……

    arXiv:2612.32148v1 Announce Type: new  Abstract: Synthetic training data for retrieval-augmented generation (RAG) is usually accepted once the passage it was written from answers the generated question, and nothing checks whether that passage's neighbors in the corpus answer it just as well. When they do, the retriever is pushed to separate passages that are equally relevant, and the generator can learn to answer from plausibility instead of evidence, a failure that surfaces only once it meets the near misses a real retriever returns. We introduce ANCHOR, which instead makes unique support the acceptance criterion, requiring that an answer follows from the positive passage and from none of its neighbors. The pipeline mines hard negatives before anything is generated, shows them to the LLM while it writes the question, and keeps an instance only if a validator confirms that requirement. Each accepted tuple (q, a, d+, D-) trains the retriever and the generator on the same contrast, so th
    
[^207]: 不确定性与粒度：监督信号如何塑造模型校准

    Uncertainty and Granularity: How Supervision Shapes Model Calibration

    [https://arxiv.org/abs/2612.32137](https://arxiv.org/abs/2612.32137)

    本研究从多标注者不确定性和标签空间粒度两个维度，探究监督目标的构建方式对模型校准的影响，指出标准流程中丢弃标注者分歧和标签细粒度信息的做法掩盖了校准偏差的重要因素。

    

    模型校准衡量的是模型预测的概率与经验正确性之间的匹配程度。现有研究大多将校准偏差（预测概率与经验概率之间的不匹配）归因于模型架构、优化和训练动态，而监督信号的作用在校准研究中受到的关注较少。标准机器学习流程通常会丢弃关于多标注者不确定性和标签空间粒度的信息，将标注者的判断聚合为所谓的“真实标签”，或将细粒度的有序标注坍缩为“是/否”决策以适配下游应用。这掩盖了标注者之间的分歧、模糊性，以及原型案例与边界案例之间的区别。在本研究中，我们从两个维度——多标注者不确定性和标签空间粒度——考察监督目标的构建方式如何影响校准。我们的实验……

    arXiv:2612.32137v1 Announce Type: new  Abstract: Model calibration measures how well model-predicted probabilities align with empirical correctness. Existing work has largely attributed miscalibration (the mismatch between predicted and empirical probabilities) to model architecture, optimization, and training dynamics, while the role of supervision signals has received less attention in calibration research. Standard machine learning pipelines typically discard information about multi-annotator uncertainty and label-space granularity, aggregating annotator judgments into a so-called ground truth label or collapsing fine-grained ordinal annotations into yes or no decisions to fit downstream applications. This obscures annotator disagreement, ambiguity, and the distinction between prototypical and borderline cases. In this study, we investigate how supervision target construction affects calibration along two dimensions: multi-annotator uncertainty and label-space granularity. Our exper
    
[^208]: 基于去中心化信念智能体网络的演化式科学发现

    Evolutionary scientific discovery with Decentralized Belief Agentic Network

    [https://arxiv.org/abs/2612.32107](https://arxiv.org/abs/2612.32107)

    本文提出去中心化信念智能体网络（DBAN），让智能体独立提出候选科学行动并显式表达对竞争假设的信念，再通过变分信息投影的闭式解整合集体信念，从而实现基于信念协调的演化式科学发现。

    

    arXiv:2612.32107v1 公告类型：cross 摘要：在科学发现循环中，研究人员提出假设，从实验中获得反馈，并据此修正假设。基于语言模型的多智能体系统的最新进展在多种科学领域展现出了显著的潜力。然而，现有方法主要依赖通过自然语言聚合、辩论或投票等启发式方式进行协调，而没有显式地表示各个智能体如何评估相互竞争的假设，以及如何根据实验证据修正自身的判断。在此，我们提出了去中心化信念智能体网络，这是一个通过集体信念协调实现演化式科学发现的框架。在DBAN中，智能体独立地提出候选科学行动，并对相互竞争的候选方案表达显式信念。这些信念通过变分信息投影的闭式解进行整合，以指导实验……

    arXiv:2612.32107v1 Announce Type: cross  Abstract: In scientific discovery loop, researchers propose hypotheses, obtain feedback from experiments, and revise their hypotheses accordingly. Recent advances in language-model-based multi-agent systems have demonstrated remarkable potential across diverse scientific domains. However, existing approaches predominantly rely on heuristic coordination through natural-language aggregation, debate or voting, without explicitly representing how individual agents evaluate competing hypotheses and revise their judgments in response to experimental evidence. Here we introduce Decentralized Belief Agentic Networks (DBAN), a framework for evolutionary scientific discovery through collective belief coordination. In DBAN, agents independently propose candidate scientific actions and express explicit beliefs over competing candidates. These beliefs are integrated through the closed-form solution of a variational information projection to guide experimenta
    
[^209]: 面向越南语的跨影像模态统一医学视觉-语言学习：一个多模态数据集与基准

    Unifying Medical Vision-Language Learning Across Imaging Modalities in Vietnamese: A Multimodal Dataset and Benchmark

    [https://arxiv.org/abs/2612.32104](https://arxiv.org/abs/2612.32104)

    该论文提出ViMed-Rad——首个联合涵盖X光、CT、MRI和PET/CT四种模态的大规模越南语医学放射学多模态数据集，包含93,781个来自医院PACS的原生DICOM检查及放射科医生撰写的越南语报告，并提供了基准测试，以解决低资源语言下成对医学影像-报告数据稀缺以及现有数据集模态单一、临床保真度不足的问题。

    

    借助视觉-语言模型，医学报告生成技术已取得快速进展，但其发展仍受限于高质量成对医学影像-报告数据的稀缺，尤其是对于低资源语言而言。现有数据集大多针对单一模态，分别仅涵盖X光、CT或MRI而非联合覆盖，同时PET/CT的代表性仍显不足。此外，许多数据集由论文插图截图拼凑而成，而非来自常规临床实践的原生DICOM影像，这限制了其临床保真度。为解决这些局限性，我们提出了ViMed-Rad——一个大规模多模态放射学数据集，联合涵盖四种影像模态：X光、CT、MRI和PET/CT。ViMed-Rad包含93,781个临床检查，并配有由放射科医生撰写的越南语报告，其中包括62,148个X光检查、13,247个CT检查、12,010个MRI检查以及6,376个全身PET/CT检查。所有检查均为从医院PACS归档系统导出的原生DICOM采集数据。

    arXiv:2612.32104v1 Announce Type: cross  Abstract: Medical report generation has advanced rapidly with Vision-Language Models (VLMs), yet progress remains constrained by the scarcity of high-quality paired medical image-report data, particularly for low-resource languages. Existing datasets are largely modality-specific, covering X-ray, CT, or MRI individually rather than jointly, while PET/CT remains underrepresented. Many are also assembled from figure screenshots rather than native DICOM studies from routine clinical practice, limiting their clinical fidelity. To address these limitations, we introduce ViMed-Rad, a large-scale multimodal radiology dataset jointly covering four imaging modalities: X-ray, CT, MRI, and PET/CT. ViMed-Rad comprises 93,781 clinical studies paired with Vietnamese reports authored by radiologists, including 62,148 X-ray, 13,247 CT, 12,010 MRI, and 6,376 whole-body PET/CT studies. All studies are native DICOM acquisitions exported from hospital PACS archives
    
[^210]: MedBiasBench：用于大语言模型偏见估计的医学问题基准

    MedBiasBench: Medical Question Benchmark for LLM Bias Estimation

    [https://arxiv.org/abs/2612.32087](https://arxiv.org/abs/2612.32087)

    提出了MedBiasBench医学基准，包含261个专家撰写的临床提示和5,220个标注实例，用于自动检测大语言模型中的人口和社会偏见，其中堆叠元分类器在泛化到未见模型方面表现最佳。

    

    大语言模型（LLM）正被快速整合到临床工作流程中，但其训练数据中继承的偏见可能导致不公平的医疗建议。现有的偏见评估是模型特定或单一维度的，无法自动评估新发布的大语言模型。我们提出了MedBiasBench，这是一个用于自动估计大语言模型中人口和社会偏见的医学基准，包含由专家撰写的261个临床提示，涵盖六个偏见类别（包括性别、年龄、种族、残疾、职业和其他）。两位临床专家对来自四个大语言模型的每个提示的五条回复进行了标注，标注为有偏见、无偏见或不确定，共产生了5,220个标注实例。我们将偏见检测框架化为三分类任务，并在留一大语言模型的协议下对自动检测器进行基准测试，该协议衡量对未见过大语言模型的泛化能力。堆叠元分类器表现最佳（宏F1为0.74），足以检测一般性偏见。

    arXiv:2612.32087v1 Announce Type: cross  Abstract: Large language models (LLMs) are rapidly integrated into clinical workflows, but biases inherited from their training data can lead to inequitable medical recommendations. Existing bias evaluations are model-specific or single-axis, and cannot automatically assess newly released LLMs. We introduce MedBiasBench, a medical benchmark for automatically estimating demographic and social bias in LLMs, comprising 261 clinical prompts written by experts across six bias categories (including gender, age, race, disability, occupation, and other). Two clinical experts labeled five responses per prompt from four LLMs as biased, unbiased or inconclusive, yielding 5,220 annotated instances. We frame bias detection as three-way classification and benchmark automated detectors under a leave-one-LLM-out protocol that measures generalization to unseen LLMs. A stacking meta-classifier performs best (macro-F1 0.74), which is enough to detect generic bias 
    
[^211]: 将GUI定位重新定义为意图级目标检测

    Reframing GUI Grounding as Intent-Level Object Detection

    [https://arxiv.org/abs/2612.32063](https://arxiv.org/abs/2612.32063)

    提出IntentLoc意图级目标检测模型，利用高层语义查询赋予检测器意图理解能力并引入十字准线注意力逐步定位小型GUI目标，在相同条件下比纯坐标预测方法平均提升10.6分。

    

    目前，基于视觉语言模型（VLM）的GUI智能体将定位任务表述为坐标预测，迫使模型在没有显式空间监督的情况下学习从空间位置到离散坐标token的映射。为了解决这一局限性，我们从空间检测的角度重新审视GUI定位任务，发现现有的目标检测器能够提出类似GUI元素的区域，但很少将预期的目标排在首位，即它们缺乏高层意图理解能力。因此，我们提出了IntentLoc，一个意图级目标检测模型，该模型使用高层语义查询使检测器具备意图理解能力，并引入十字准线注意力来逐步定位小型GUI目标。在相同的骨干网络和训练数据下，IntentLoc-GUI在四个GUI定位基准和两个模型规模上的等权平均结果比纯坐标预测基线高出10.6分。

    arXiv:2612.32063v1 Announce Type: cross  Abstract: Currently, Vision-Language Model (VLM)-based GUI agents formulate grounding as coordinate prediction, forcing the model to learn a mapping from spatial locations to discrete coordinate tokens without explicit spatial supervision. To address this limitation, we revisit GUI grounding from a spatial detection perspective and find that existing object detectors propose GUI-element-like regions but rarely rank the intended one first, i.e., they lack high-level intent understanding. We therefore propose IntentLoc, an intent-level object detection model that uses high-level semantic queries to equip a detector with intent understanding ability and introduces Crosshair Attention to progressively locate small GUI targets. Under the same backbone and training data, IntentLoc-GUI outperforms pure coordinate prediction baselines by 10.6 points, averaged with equal weight over four GUI grounding benchmarks and two model sizes. We further introduce 
    
[^212]: 看见不等于理解：视觉-语言模型在手术视频分析中的不足之处

    Seeing Is Not Understanding: Where Vision-Language Models Fall Short in Surgical Video Analysis

    [https://arxiv.org/abs/2612.32050](https://arxiv.org/abs/2612.32050)

    提出PRISM六级手术情境感知分类体系及包含799个视频-问题对的JHU-Rhexis-VideoQA白内障手术视频基准，系统揭示了视觉-语言模型在手术视频中“看得见却理解不了”的短板。

    

    视觉-语言模型正越来越多地被用于分析医学图像与视频，但关于这些系统在手术场景中究竟理解了什么，来自临床的实证证据仍然有限。一个关键障碍在于缺乏针对手术情境感知的细粒度分类体系。为解决这一问题，我们开发了PRISM（面向手术数据科学的渐进式推理与智能分层模型），一个用于评估手术视频分析的六级分类体系。我们构建了JHU-Rhexis-VideoQA，一个以撕囊术为核心的基准数据集，包含799个视频-问题对，其基于来自Cataract-1K数据集的去标识化白内障手术视频。问题由白内障手术专家撰写，涵盖六个认知层级：识别、辨认、评估、分析、批判与反思。最终的“真/假”答案标签通过分级医师标注并由眼科医师裁定获得。我们定义了一种可多选（select-all-that-apply，SAT）……（原文摘要在此处被截断）

    arXiv:2612.32050v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are increasingly used to analyze medical images and videos, but clinically grounded evidence about what these systems understand in surgical settings remains limited. A key barrier is the lack of a fine-grained taxonomy for surgical situation awareness. To address this, we developed PRISM (Progressive Reasoning and Intelligence Stratification Model for Surgical Data Science), a six-level taxonomy for evaluating surgical video analysis. We constructed JHU-Rhexis-VideoQA, a capsulorhexis-focused benchmark of 799 video-question pairs built on deidentified cataract surgery videos from the Cataract-1K dataset. Expert cataract surgeons authored questions spanning six cognitive levels: recognizing, identifying, assessing, analyzing, critiquing, and reflecting. Final TRUE/FALSE answer labels were obtained through tiered physician annotation with ophthalmologist adjudication. We defined a select-all-that-apply (SAT
    
[^213]: 小型语言模型能检测仇恨言论吗？当人类与模型意见不一致时

    Can Small Language Models Detect Hate Speech? When Humans and Models Disagree

    [https://arxiv.org/abs/2612.32045](https://arxiv.org/abs/2612.32045)

    本研究在六个西班牙语语料库上以统一零样本条件系统评估了14个小型开放语言模型的仇恨言论检测能力，发现没有单一模型始终占优，但不同模型的预测具有互补性，并通过定性分析揭示了人类与模型产生分歧的原因。

    

    尽管小型开放语言模型（SLMs）为仇恨言论检测提供了一种相对于专有系统的可及性替代方案，但基于黄金标准标签的评估掩盖了仇恨言论在定义、表达和标注方式上的差异。本研究考察了模型特征、数据集特定的操作化方式以及话语特征如何影响SLMs在西班牙语仇恨言论检测中的表现。我们在相同的零样本条件下评估了14个开放模型（参数量1.7B至20B），涵盖六个手动标注的西班牙语语料库，共包含30,218条帖子。最强模型的平均二分类宏F1达到66.2%，但存在显著的数据集间差异，且没有始终占主导地位的模型。预言机集成达到94.6%，而多数投票仅为63.6%，揭示了模型预测之间的互补性。我们进一步通过人类与SLM分歧的定性分析来补充这一基准测试，考察模型生成的理由……

    arXiv:2612.32045v1 Announce Type: new  Abstract: Although small open language models (SLMs) offer an accessible alternative to proprietary systems for hate-speech detection, evaluation against gold labels obscures variation in how hate speech is defined, realised and annotated. This study examines how SLM performance in Spanish hate-speech detection is shaped by model characteristics, dataset-specific operationalisations and discursive features. We evaluate 14 open models (1.7B-20B parameters) under identical zero-shot conditions across six manually annotated Spanish-language corpora comprising 30,218 posts. The strongest model achieves a mean binary macro-F1 of 66.2%, with substantial cross-dataset variation and no consistently dominant model. An oracle ensemble reaches 94.6%, compared with 63.6% for plurality voting, revealing complementarity in model predictions. We complement the benchmark with a qualitative analysis of human-SLM disagreement, examining model-generated rationales r
    
[^214]: WitnessPlay：自主反事实发现在推理RLVR中超越前沿裁判模型

    WitnessPlay: Autonomous Counterfactual Discovery Outperforms Frontier Judges in Reasoning RLVR

    [https://arxiv.org/abs/2612.32032](https://arxiv.org/abs/2612.32032)

    提出WitnessPlay——一个与优化器无关的自我博弈RLVR训练框架，用自主反事实发现取代自然语言LLM裁判和手写错误目录，克服了裁判在复杂规则下错误归因准确率从约94%骤降至16%-57%的瓶颈。

    

    使用可验证奖励强化学习（RLVR）对开放权重大型语言模型进行后训练，其瓶颈在于静态的人工策划训练集：这些训练集很快变得过于简单，在无信息量的提示上浪费训练轮次，且无法覆盖模型尚存的推理盲区。自我博弈通过自动生成新的可验证任务提供了一种可扩展的替代方案，然而现有的诊断引导式课程依赖自然语言LLM裁判来解释模型的错误。在八个基准设置中，我们发现基于文本描述的错误归因随规则复杂度的增加而急剧退化：前沿裁判模型（GPT-5.1和Claude Sonnet 4.6）在简单的合成模式上达到93%-94%的一致率，但在复杂的现实世界规则上降至16%-57%，即使向其展示完整的思维链推理轨迹也无济于事。我们提出了Autonomous WitnessPlay，这是一个与优化器无关的自我博弈框架，用以取代自然语言裁判和手写的错误目录……（原文摘要至此截断）

    arXiv:2612.32032v1 Announce Type: new  Abstract: Post-training open-weight large language models (LLMs) with Reinforcement Learning with Verifiable Rewards (RLVR) is bottlenecked by static, human-curated training sets that quickly become too easy, waste training rollouts on uninformative prompts, and miss a model's remaining reasoning blind spots. Self-play offers a scalable alternative by generating new verifiable tasks automatically, yet existing diagnosis-guided curricula rely on natural-language LLM judges to explain model mistakes. Across eight benchmark settings, we find that verbal error attribution degrades sharply as rule complexity grows: frontier judges (GPT-5.1 and Claude Sonnet 4.6) reach 93%-94% agreement on simple synthetic schemas yet fall to 16%-57% on complex real-world rules, even when shown full chain-of-thought reasoning traces. We introduce Autonomous WitnessPlay, an optimizer-agnostic self-play framework that replaces prose judges and hand-written bug catalogs wi
    
[^215]: 从850万众包评分预测感知语音属性：标签可靠性、模型限制因素及向公共演讲的迁移

    Predicting Perceived Voice Attributes from 8.5 Million Crowd Ratings: Label Reliability, What Limits the Model, and Transfer to Public Speech

    [https://arxiv.org/abs/2612.32027](https://arxiv.org/abs/2612.32027)

    该论文利用42.5万名用户对6种语言64.8万条录音的720万次众包标签，构建了大规模语音感知属性预测模型，证明评分者一致性并非模型上限（模型达到衰减校正后上限的85%），且冻结的WavLM/Whisper特征加上简单预测头已足够强大。

    

    我们描述了一个生产级模型，该模型可以从短录音中预测听众对语音的感知——自信、低沉、单调、鼻音重、非母语口音等。该模型基于语音训练应用的425,000名用户对六种语言的648,000条录音做出的720万次标签选择进行训练，其评分数量比以往的众包语音特质数据集高出两到三个数量级。我们报告了四项结果。第一，半分评分者一致性并非此类模型的上限：在一半评分者上训练的预测头对另一半评分者的预测效果比对前一半好1.32倍，且相对于经衰减校正后的上限，已部署模型在十二个最可靠的标签上达到了可实现相关系数的0.85。第二，在冻结的WavLM-Large和Whisper-large-v3特征之上附加预测头即已足够：微调WavLM、注意力池化、可靠性感知损失、按语言归一化、辅助说话人属性以及按评分者建模……

    arXiv:2612.32027v1 Announce Type: cross  Abstract: We describe a production model that predicts how listeners perceive a voice -- confident, deep, monotone, nasal, non-native, and so on -- from a short recording. It is trained on 7.2 million tag selections by 425,000 users of a voice-training application on 648,000 recordings in six languages, two to three orders of magnitude more ratings than prior crowd-rated voice-trait datasets. We report four results. First, split-half rater agreement is not the ceiling for such a model: a head trained on one half of the raters predicts the other half 1.32x better than the first half does, and against the attenuation-corrected ceiling the deployed model reaches 0.85 of the achievable correlation on the twelve most reliable tags. Second, a head on frozen WavLM-Large and Whisper-large-v3 features is sufficient: fine-tuning WavLM, attentive pooling, reliability-aware losses, per-language normalisation, auxiliary speaker attributes and per-rater model
    
[^216]: 只看不言：用于大语言模型安全编辑的层非对称注意力门控

    See but Don't Say: Layer-Asymmetric Attention Gating for LLM Safety Editing

    [https://arxiv.org/abs/2612.32019](https://arxiv.org/abs/2612.32019)

    提出 Late-Gate，一种层非对称注意力门控方法：让模型早期层可以“看见”不安全内容以理解上下文，同时切断深层对这些位置的注意力，使有害内容无法被重新输出，从而实现对不安全回答的局部安全改写而非一概拒绝。

    

    一个语言模型可能以有帮助的回答开头，却在结束之前漂移到不安全的内容中。理想的修正应是局部的：撤回不安全的片段，并继续给出一个仍然满足请求的安全回答，而非直接拒绝。这种修正面临一个冲突：忠实的安全改写必须接触不安全内容，才能看清它为何不安全，但正是这种接触使内容可以被再次输出。由于安全对齐是浅层的，这一冲突尤为尖锐——安全对齐只重塑回答的前几个词元，有害内容仍潜伏其中，一旦泄露开始就可能被重新引出。我们提出 Late-Gate，一种用于条件性安全编辑的层非对称注意力门控。受深层日益面向输出的角色启发，Late-Gate 保留早期层的访问以进行上下文解读，同时在替换过程中降低深层对被一个小型 MLP 标记为不安全的词元位置的注意力。

    arXiv:2612.32019v1 Announce Type: new  Abstract: A language model can begin a helpful answer and drift into unsafe content before it ends. The ideal correction is local, retracting the unsafe span and continuing with a safe answer that still serves the request rather than refusing. This correction runs into a conflict: a faithful safe rewrite must engage with the unsafe content to see why it is unsafe, yet that same engagement is what makes the content available to re-emit. The conflict bites since safety alignment is shallow, reshaping only the first tokens of a response while the harmful content stays latent and can be drawn back out once a leak is underway. We introduce Late-Gate, a layer-asymmetric attention gate for conditional safety editing. Motivated by the increasingly output-facing role of later layers, Late-Gate leaves early-layer access intact for contextual interpretation while reducing deep-layer attention to the token positions a small MLP flags as unsafe during replacem
    
[^217]: 你的大语言模型能和你玩石头剪刀布吗？

    Can Your Large Language Model Play Rock Paper Scissors with You?

    [https://arxiv.org/abs/2612.31981](https://arxiv.org/abs/2612.31981)

    提出开源低延迟多模态全双工模型D2-Omni，通过为全双工语音模型引入预训练视觉编码器的流式视觉表征，在不显著牺牲实时响应性能的前提下提升了视听理解与全双工交互能力。

    

    全双工口语模型能够并发处理用户语音并生成响应，但大多数模型并未融合来自周围环境的视觉信息。我们提出了D2-Omni，这是一个开源、低延迟的多模态全双工模型，它通过预训练视觉编码器提供的流式视觉表征，对全双工语音模型D2进行了扩展。该模型在接收同步的音频和视频输入的同时实时生成口语响应。我们评估了流式视觉能否提升AVQA任务上的视听理解能力，通过受控消融实验测量模型是否真正利用了两种模态，以及视觉条件如何影响延迟和实时性能。我们研究了视觉上下文能否在不显著降低响应速度或损害其他性能的前提下改善全双工交互。在构建了涵盖不同任务的自有训练集之后，我们发现引入视觉（摘要原文在此处截断）

    arXiv:2612.31981v1 Announce Type: new  Abstract: Full-duplex spoken language models can process user speech and generate responses concurrently, but most do not incorporate visual information from the surrounding environment. We propose D2-Omni, an open-source, low-latency multimodal full-duplex model that extends the full-duplex speech model D2 with streaming visual representations from a pretrained vision encoder. The model receives synchronized audio and video input while generating spoken responses in real time. We evaluate whether streaming vision improves audiovisual understanding on AVQA, whether the model uses both modalities, as measured by controlled ablations, and how visual conditioning affects latency and real-time performance. We study whether visual context can improve full-duplex interaction without substantially reducing responsiveness or otherwise impairing performance. After building our own training set across different tasks, we find that the introduction of the vi
    
[^218]: 语言制图学：语言模型中的度量空间与层级地方表征

    Linguistic Cartography: Metric Spatial and Hierarchical Platial Representations in Language Models

    [https://arxiv.org/abs/2612.31962](https://arxiv.org/abs/2612.31962)

    该论文构建了包含3万个全球地点的GPH-30K基准数据集，通过探针实验揭示语言模型的内部表征同时编码了地点的经纬度度量坐标与行政区层级结构，且这两种地理形式在不同网络层中呈现不同模式。

    

    语言模型能够编码一个地点在地球表面的位置，但地理表征并不仅限于基于坐标的度量空间。一座城市还嵌套在层级化的地方结构之中：州/省、国家、次区域和大洲。我们研究这两种地理形式如何在语言模型的神经表征中共存。我们构建了GPH-30K，这是一个地理层级的一手数据来源，包含30,000个全球分布的有人居住地点，同时具备经纬度信息和完整的层级/行政路径。该基准数据集可支持度量空间实验和层级地方实验。在开源权重的Llama/Qwen模型面板上，坐标探针可从同一残差流中恢复经纬度，而层级探针则可恢复地方路径。逐层的父节点恢复图谱显示，地点层级并非单一的平面属性：国家到次区域的关系在不同层逐步显现……

    arXiv:2612.31962v1 Announce Type: new  Abstract: Language models can encode where a place lies on the Earth's surface, but geographic representation is not only about the coordinate-based metric space. A city is also nested in a hierarchical platial structure: state/province, country, subregion and continent. We study how these two geographic forms coexist in the neural representations of language models. We build GPH-30K, a primary source of geographic hierarchy with 30,000 globally distributed populated places with both latitude/longitude information and a complete hierarchical/administrative path. This benchmark dataset supports metric spatial experiments and hierarchical platial experiments. On an open-weight Llama/Qwen model panel, coordinate probes recover latitude/longitude while hierarchy probes recover platial path from the same residual stream. Layer-wise parent-recovery maps show that the place hierarchy is not a single flat attribute: country-to-subregion relations emerge e
    
[^219]: 先识别后生成：基于偏好效用增益的课程强化学习用于个性化文本生成

    Identify Then Generate: Curriculum Reinforcement Learning with Preference Utility Gain for Personalized Text Generation

    [https://arxiv.org/abs/2612.31934](https://arxiv.org/abs/2612.31934)

    该论文提出了“先识别后生成”（ITG）框架，通过基于偏好效用增益的课程强化学习，让模型从生成质量中学习识别真正有用的用户历史记录，突破了“相关性即有用性”的错误假设以及记录有用性不可加的问题，从而提升个性化文本生成的效果。

    

    个性化文本生成要求大语言模型（LLM）生成能够反映个体用户偏好的回复，而这些偏好通常从用户的历史交互记录中推断得出。主流方法检索与查询语义相关的记录并以此为条件进行生成，隐含地假设“相关性即有用性”。然而，我们的实证分析表明这一假设往往并不成立：与查询高度匹配的记录可能对生成的回复贡献甚微，甚至降低回复质量，而相似度较低的记录反而可能包含丰富的信息。此外，有用性并不具有可加性，单独来看有帮助的记录在组合使用时可能变得冗余甚至相互冲突。这些现象凸显了从生成质量中学习偏好识别的必要性，而不是将这一任务简单地交给相似度匹配来完成。为此，我们提出了“先识别后生成”方法，这是一种基于偏好效用增益的课程强化学习框架（原文摘要在此处截断）。

    arXiv:2612.31934v1 Announce Type: new  Abstract: Personalized text generation requires large language models (LLMs) to produce responses that reflect individual users' preferences, which are typically inferred from their historical interactions. Prevailing approaches retrieve records that are semantically relevant to the query and condition generation on them, implicitly assuming that relevance implies usefulness. However, our empirical analysis reveals that this assumption often does not hold: records that closely match the query may contribute little to, or even degrade, the generated response, while less similar ones can be highly informative. Moreover, usefulness is not additive, as records that are individually helpful may become redundant or even conflicting when combined. These phenomena highlight the need to learn preference identification from generation quality, rather than delegating it to similarity matching. To this end, we propose Identify-Then-Generate (ITG), a curriculu
    
[^220]: 对谁困难？经失败过滤的“困难”基准测试对过滤器之外的模型如何保持其难度

    Hard for Whom? How Hard Failure-Filtered Benchmarks Stay for Models Outside the Filter

    [https://arxiv.org/abs/2612.31928](https://arxiv.org/abs/2612.31928)

    该研究通过重放失败过滤器的方法发现，经失败筛选得到的“困难”基准集主要只对接近或弱于过滤模型的模型保持困难，而更强的模型在这些集合上的得分反而显著更高，说明此类基准的难度只是相对于过滤时所用的参考模型而言的。

    

    困难基准测试通常保留参考模型解答失败的问题，这意味着其难度仅针对这些参考模型而言。我们通过在所有尝试选择上重放失败过滤器的方法，估计任意模型在多模型失败过滤器所保留集合上的准确率，实验涉及七个开放权重模型（来自四个系列，其中三个与Qwen相关），测试于1,073道整数答案的数学问题上。在8,192个token的设置下，在单个模型四次尝试失败后保留的集合上，过滤模型本身得分为3.9-6.8%，而其他六个模型平均得分为7.8-42.7%，这主要是因为它们更强；该集合主要只对弱于过滤模型十点以上的模型才保持在其难度水平附近（在此题库中得分为2-9%；属探索性结论）。对于最强过滤模型，在8,192个token下差距并不确定（1.6 [-0.6, 4.1]）；在各项分析中（事后分析、重叠分析、对解析敏感的分析），比两个最强过滤模型之一弱五点以内的模型，在六组配对中的五组里得分高出4.6-9.5分，但接近最强模式的那个（原文在此处截断）

    arXiv:2612.31928v1 Announce Type: cross  Abstract: Hard benchmarks often keep problems reference models fail, which tests difficulty only for those models. We estimate any model's accuracy on the set a multi-model failure filter keeps by replaying the filter over all attempt choices, for seven open-weight models (four families, three related to Qwen) on 1,073 integer-key math problems. At 8,192 tokens, on the set a single model keeps after four failed attempts, the filter model scores 3.9-6.8% and the other six 7.8-42.7% on average, mostly as they are stronger; the set stays near the filter model's level mainly for models over ten points weaker (2-9% on this pool; exploratory). For the strongest filter model the gap is inconclusive at 8,192 tokens (1.6 [-0.6, 4.1]); across analyses (post hoc, overlapping, parse-sensitive), models within five points weaker than one of the two strongest filter models outscored it by 4.6-9.5 points in five of six pairs, but the one near the strongest mode
    
[^221]: 保留我，改变场景：一种面向提示驱动视频编辑的保留感知LLM智能体

    Keep Me, Change the Scene: A Preservation-Aware LLM Agent for Prompt-Driven Video Editing

    [https://arxiv.org/abs/2612.31894](https://arxiv.org/abs/2612.31894)

    该论文提出一个保留感知的LLM智能体，通过开源LLM生成结构化编辑计划、利用视频抠像将主体排除在生成过程之外并检测与恢复意外变化，从而实现“只改场景、保留人物”的提示驱动视频编辑。

    

    人们越来越多地通过输入文字来编辑视频，例如“把我放到沙滩上”、“把我身后的房间虚化”、“把我的衬衫变成红色”。指令跟随型编辑器以及构建在其上的LLM智能体在执行此类请求时，会将整个画面送入生成模型，因此本应保持不变的部分（通常是人）也会随之改变。我们提出一个小型智能体，将“保留”作为规划的一部分。一个开源LLM将用户的请求转化为结构化计划，指明操作类型、需要保留的区域以及新的场景、颜色或编辑内容。对于背景编辑，被拍摄的主体不会进入生成器，而是通过一种以颜色优先的视频抠像技术合成回来；对于针对主体的编辑，则交给图像编辑器处理。执行完成后，智能体会测量其计划中应保留区域的变化，如果该区域发生了改变，则通过抠像将其恢复。在应用于10个测试片段的90个自由格式请求上，并以代码中固定的五项验收标准为依据……

    arXiv:2612.31894v1 Announce Type: cross  Abstract: People increasingly edit video by typing what they want: "put me on a beach", "blur the room behind me", "make my shirt red". Instruction-following editors and the LLM agents built on top of them carry out such requests by sending the whole frame through a generative model, so the parts that should stay the same, usually the person, change as well. We describe a small agent that treats preservation as part of the plan. An open LLM turns the request into a structured plan that names the operation, the region to keep and the new scene, colour or edit. Background edits keep the filmed subject out of the generator and composite it through a colour-first video matte; edits to the subject go to an image editor. After execution the agent measures change in the region its plan says to keep and, if it moved, restores that region through the matte. On 90 free-form requests applied to 10 test clips, with five acceptance criteria fixed in code bef
    
[^222]: 度量编辑而非文档：AI文本编辑评估中的指令泄露

    Measuring the Edit, Not the Document: Instruction Leakage in the Evaluation of AI Text Editing

    [https://arxiv.org/abs/2612.31887](https://arxiv.org/abs/2612.31887)

    该论文揭示了AI文本编辑评估中的指令泄露问题：标准的来源分离评估在训练和测试集之间重复使用指令模板导致分数虚高，留出模板后词汇方法性能约减半，说明基准分数可能反映的是指令模板而非真实的编辑类别。

    

    当语言模型编辑人类草稿时，最终的文档主要体现的是人类作者的风格；版本之间的变化才是编辑器发挥作用的所在。这使得编辑类别预测成为一个测量问题：我们应该表示文档还是编辑本身？基准分数反映的是所要求的类别，还是用于生成该类别的指令模板？我们在全部273,418个GEN编辑上对八种文体计量学、词汇和神经表示方法进行了基准测试，然后使用四个代表性系统，在从全部980个来源、30个可用模板和7个类别中采样的47,449个编辑上测试模板迁移能力。转换表示方法将类别预测的宏观F1提高了0.033至0.057。然而，标准的来源分离评估方式在训练集和测试集之间重复使用了指令模板。留出模板会使词汇方法的性能大约减半，并将EDIT-TOKEN与STYLOMETRY-PAIRED之间的差距从0.304宏观F1缩小到0.060宏观F1。

    arXiv:2612.31887v1 Announce Type: new  Abstract: When a language model edits a human draft, the finished document mostly reflects the human author; the change between versions is where the editor acted. This makes edit-category prediction a measurement problem: should we represent the document or the edit, and do benchmark scores reflect the requested category or the instruction template used to generate it? We benchmark eight stylometric, lexical, and neural representations on all 273,418 GEN edits, then test template transfer with four representative systems on 47,449 edits sampled across all 980 sources, 30 eligible templates, and 7 categories. Transformation representations improve category prediction by 0.033 to 0.057 macro-F1. Yet the standard source-disjoint evaluation repeats instruction templates across training and test. Holding out templates cuts lexical performance roughly in half and reduces the gap between EDIT-TOKEN and STYLOMETRY-PAIRED from 0.304 to 0.060 macro-F1. Cru
    
[^223]: 别让智能体偷看数据：面向A/B测试决策LLM智能体的计划锁定式统计防护

    Don't Let the Agent Peek: A Plan-Locked Statistical Guard for LLM Agents That Decide A/B Tests

    [https://arxiv.org/abs/2612.31884](https://arxiv.org/abs/2612.31884)

    该论文提出一种“计划锁定”的实验防护机制——LLM在看到任何数据之前先从实验简报中提取并锁定分析计划，再由确定性统计检查（样本比例检验、分层分组检验、O'Brien-Fleming边界等）对照该计划审核实验看板，从而可靠地阻止LLM智能体将中期偷看、样本比例失配、辛普森悖论等经典陷阱误判上线。

    

    LLM智能体开始根据实验看板数据来决定是否上线A/B测试的实验组方案。我们在已知真实结论的前提下逐日模拟了7个类别的630个在线实验，其中4类是经典陷阱：在中期查看时因结果显著而提前停止实验、样本比例不匹配（SRM）、次要指标偶然显著、以及辛普森悖论。在普通提示词下，四个开源LLM（1.5B-7B）将45%-100%的陷阱误判为可上线，而最佳实践清单也无法可靠地解决这一问题。三个前沿模型（Claude Opus 5.5、GPT-6.1、DeepSeek V4 Pro）的失败方式各不相同：Opus和GPT-6.1没有上线任何陷阱，但真正有效的改进中它们上线的不足一半；DeepSeek则上线了23%的陷阱。我们提出一种实验防护机制：让LLM在看到任何数字之前，先从实验简报中提取分析计划，随后用确定性的检查将看板数据与这一锁定的计划进行比对（包括样本比例检验、结合分层估计的分组构成检验、O'Brien-Fle……（原文摘要在此处截断，应为O'Brien-Fleming中期检验边界））。

    arXiv:2612.31884v1 Announce Type: new  Abstract: LLM agents are starting to decide from experiment dashboards whether to ship the treatment of an A/B test. We simulate 630 online experiments day by day with known ground truth, in seven categories, four of them classic traps: stopping at a significant interim look, a sample ratio mismatch, a secondary metric significant by chance, and Simpson's paradox. With a plain prompt, four open LLMs (1.5-7B) shipped 45-100% of the traps, and a best-practice checklist did not fix this reliably. Three frontier models (Claude Opus 5.5, GPT-6.1, DeepSeek V4 Pro) failed differently: Opus and GPT-6.1 shipped no traps but fewer than half of the real improvements, and DeepSeek shipped 23% of the traps. We propose an experiment guard: the LLM extracts the analysis plan from the brief before seeing any numbers, and deterministic checks test the dashboard against that locked plan (sample-ratio test, segment-mix test with a stratified estimate, an O'Brien-Fle
    
[^224]: 宽松的边界搬运字节：认证量化的KV缓存读取

    Loose Bounds Move Bytes: Certifying Quantized KV Cache Reads

    [https://arxiv.org/abs/2612.31856](https://arxiv.org/abs/2612.31856)

    提出KeyWi方法，通过沿预填充查询选定的方向存储带符号系数并分别界定舍入与省略误差，为量化KV缓存读取提供更紧的运行时误差证书，在相同量化器下认证更多读取、减少数据回取并加速生成，同时答案质量接近基线。

    

    量化键值缓存可减少GPU内存使用。保守的运行时证书仍可能迫使解码器为那些注意力误差已满足容差要求的读取操作回取原始键和值。我们的方法KeyWi沿着从预填充查询中选出的方向存储带符号系数，并分别对舍入误差和被省略的分量进行界定，从而获得在实数运算中对任意当前查询都有效的logit误差区间。在LongBench和RULER的自由生成实验中，在相同的量化器和证书条件下，KeyWi比带范数见证认证了更多的读取操作。两个模型恢复的数据显著更少，且平均完成时间更短。大多数答案分数仍接近基线，但在最长RULER上下文的常见词提取任务上，两个模型的分数均有所下降。执行收益与质量损失说明了更紧的局部证书能实现什么，以及在哪些方面必须单独衡量答案质量。

    arXiv:2612.31856v1 Announce Type: cross  Abstract: Quantizing the key-value (KV) cache reduces GPU memory use. A conservative runtime certificate can still force the decoder to fetch original keys and values for reads whose attention error already meets the tolerance. Our method, KeyWi, stores signed coefficients along directions selected from prefill queries. It bounds rounding and omitted components separately to obtain logit-error intervals valid for any current query in real arithmetic. In free generation on LongBench and RULER, KeyWi certifies more reads than the band-norm witness under the same quantizer and certificate. Both models restore substantially less data and finish sooner on average. Most answer scores remain close to the baseline, but both models score lower on common-word extraction at the longest RULER context. The execution gains and the quality loss illustrate what a tighter local certificate can accomplish and where answer quality must be measured separately.
    
[^225]: 类别数据的连续流中的单步泛化

    One-Step Generalization in Continuous Flows for Categorical Data

    [https://arxiv.org/abs/2612.31842](https://arxiv.org/abs/2612.31842)

    该论文在置换、括号语言等离散类别数据上研究流匹配的泛化机制，通过闭式推导最优去噪器，揭示其单步流映射本质上是一个将噪声样本映射到训练点的查找表，从而解释了模型在离散孤立点数据上何时以及为何能够泛化。

    

    流匹配将速度场回归到有限训练集上，该目标函数的最小化器会将噪声精确地传输到训练点上。尽管如此，训练得到的模型仍然具有泛化能力，先前的工作将这一差距归因于三个来源：随机化的训练目标、采样动力学以及模型本身。这些解释是在图像上发展起来的，而图像位于低维、局部连通的流形附近。流匹配最近才被证明对文本和蛋白质序列等类别数据有效，这类数据在独热嵌入下位于有限个孤立点的集合上，因此尚不清楚它在这种情形下是否泛化以及为何泛化。我们在置换和括号语言等离散支撑集上研究这一问题，从若干关键维度对流匹配进行分析。我们以闭式形式推导出最优去噪器，并证明其诱导的流映射是一个查找表，将每个噪声样本发送到训练点之一……（原文摘要在此处截断）

    arXiv:2612.31842v1 Announce Type: cross  Abstract: Flow matching regresses a velocity field onto a finite training set, and the minimizer of that objective transports noise exactly onto the training points. Trained models nonetheless generalize, and prior work has attributed this gap to three sources: the stochastic training target, the sampling dynamics, and the model. These explanations were developed on images, which lie near a low-dimensional, locally connected manifold. Flow matching has only recently been shown to be effective on categorical data such as text and protein sequences, which under a one-hot embedding lies on a finite set of isolated points, and it is unclear whether and why it generalizes there. We study this question on discrete supports such as permutations and bracket languages, analyzing flow matching along several key axes. We derive the optimal denoiser in closed form and show that the flow map it induces is a lookup table, sending every noise sample to one of 
    
[^226]: Latent-R1：通过离散潜在编码学习高效混合推理

    Latent-R1: Learning Efficient Hybrid Reasoning with Discrete Latent Codes

    [https://arxiv.org/abs/2612.31836](https://arxiv.org/abs/2612.31836)

    Latent-R1通过两阶段训练使大语言模型能够在标准自回归生成中自由切换文本推理与离散潜在推理，在保持答案正确性的同时显著降低了推理的生成成本。

    

    思维链推理提升了大型语言模型（LLM）的问题解决能力，但代价是高昂的生成成本。潜在推理为降低这一成本提供了一种有前景的方法，然而现有方法通常需要专门的计算机制，或者限制了推理表示的灵活性。我们提出了Latent-R1，它使大型语言模型能够在标准自回归生成过程中自由地在文本推理和离散潜在推理之间交替切换。通过两阶段训练方法，该模型学习紧凑的推理表示，并优化其使用方式，以平衡答案正确性与生成成本。在三种模型规模上的实验表明，与纯文本推理相比，该方法在多个基准测试中均展现出推理成本效益的持续提升。进一步分析揭示了所学习词汇表中独特的功能关联，以及高效混合推理策略的涌现。

    arXiv:2612.31836v1 Announce Type: new  Abstract: Chain-of-thought reasoning improves the problem-solving capabilities of large language models (LLMs) at the expense of substantial generation cost. Latent reasoning offers a promising approach to reducing this cost, yet existing methods often require specialized computational mechanisms or restrict the flexibility of reasoning representations. We propose Latent-R1, which enables LLMs to freely alternate between textual and discrete latent reasoning within standard autoregressive generation. Through a two-stage training approach, it learns compact reasoning representations and optimizes their use to balance answer correctness and generation cost. Experiments across three model scales show consistent improvements in reasoning cost-effectiveness over text-only reasoning on multiple benchmarks. Further analysis reveals distinct functional associations within the learned vocabulary and the emergence of efficient hybrid reasoning strategies. L
    
[^227]: 从权重空间手术到对比过滤：LoRA微调漂移的事后修复

    From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift

    [https://arxiv.org/abs/2612.31817](https://arxiv.org/abs/2612.31817)

    本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。

    

    LoRA微调能够快速将开源权重的语言模型适配到新领域，但往往会损害通用推理能力、指令遵循和安全性对齐。近期基于权重空间编程的智能体通过基于内部激活的无梯度权重更新来纠正小型合成缺陷，但它们能否扩展到数十亿参数规模的大语言模型、或能否产出可复用的算法，尚不清楚。我们在留出评估协议下，评估了自主权重编辑智能体在4B至27B参数的大语言模型上进行程序化CAD生成的表现。结果表明，无梯度权重编辑无法从零开始为新任务（CAD技能）进行自我提升，但能有效纠正4B、8B和27B模型上的灾难性微调漂移，在保持任务准确率的同时，将通用文本的KL散度漂移最多降低94%。对这些运行过程的审计显示，多个相互独立的智能体运行最终都收敛到同一个作用于LoRA输入因子的闭式算子，我们将其形式化为对比协方差过滤（Contrastive Covariance Filtering, CCF）。

    arXiv:2612.31817v1 Announce Type: cross  Abstract: LoRA fine-tuning rapidly adapts open-weight language models to new domains, but often harms general reasoning, instruction following, and safety alignment. Recent weight-space programming agents perform gradient-free weight updates based on internal activations to correct small synthetic bugs, yet it remained unclear whether they scale to multi-billion-parameter LLMs or yield a reusable algorithm. We evaluate autonomous weight-editing agents on 4B-27B LLMs for programmatic CAD generation under a held-out evaluation protocol. Gradient-free weight editing fails to bootstrap new CAD skills from scratch, but effectively corrects catastrophic fine-tuning drift on 4B, 8B, and 27B models, reducing general-text KL drift by up to 94% while maintaining task accuracy. Auditing these runs shows that independent agent runs converge on the same closed-form operator on the LoRA input factor, which we formalize as Contrastive Covariance Filtering (CCF
    
[^228]: 数据顺序对编码器预训练的影响

    The Effect of Data Ordering on Encoder Pre-Training

    [https://arxiv.org/abs/2612.31812](https://arxiv.org/abs/2612.31812)

    该研究发现预训练数据的呈现顺序对编码器至关重要——按领域分块训练会遗忘早期领域且以代码结尾会损害通用语言任务的下游表现，而全局打乱顺序或在结尾追加打乱数据尾段则能让模型在每个领域都保持接近最低的验证损失。

    

    固定的预训练语料库可以在各领域之间打乱顺序呈现，也可以一次呈现一个领域。我们研究了这一选择如何影响编码器从每个领域所保留的内容及其下游性能。我们使用 ModernBERT 架构以三种规模训练编码器，在一个多领域语料库上训练一个 epoch，仅在预热后保持恒定学习率，只改变数据块的顺序。在所有三种规模下，按领域分块训练都会遗忘较早的领域，而打乱顺序的训练在每个领域的验证损失都接近其最低值。数据块顺序对最终损失的影响远大于领域重新配比。在下游任务中，以代码数据结束训练会降低多个通用语言任务的分数，无论采用微调还是冻结编码器的方式均是如此；而以任务自身的源领域数据结束训练则能在某些任务上带来小幅提升。随后，我们为以代码结束的训练追加了两个等长的短尾段，一个包含更多代码数据，一个为打乱顺序的数据。打乱顺序的尾段消除了验证损失上升的大部分。（原文摘要至此截断）

    arXiv:2612.31812v1 Announce Type: new  Abstract: A fixed pre-training corpus can be shuffled across domains or presented one domain at a time. We study how this choice affects what an encoder retains from each domain and its downstream performance. We train encoders with the ModernBERT architecture at three sizes for one epoch over one multi-domain corpus, varying only the chunk order, at a constant learning rate after warmup. At all three sizes, blocked runs forget the earlier domains, whereas shuffled runs end near their lowest held-out loss on every domain. Chunk order changes the final loss far more than domain rebalancing does. Downstream, ending on code lowers scores on several general-language tasks, with fine-tuning and a frozen encoder. Ending on a task's own source domain brings small gains on some tasks. We then extend code-ending runs with two short equal-length tails, one of more code and one of shuffled data. The shuffled tail removes most of the rise in held-out loss and
    
[^229]: PICLAlign：面向参数化上下文学习的安全对齐

    PICLAlign: Safety Alignment for Parametric In-Context Learning

    [https://arxiv.org/abs/2612.31772](https://arxiv.org/abs/2612.31772)

    PICL 内化良性文档会显著削弱大语言模型的安全对齐，而现有的对齐方法难以修复这一问题；PICLAlign 通过在对齐过程中模拟 PICL 的方式，有效应对这种独特的安全侵蚀模式。

    

    参数化上下文学习（PICL）通过使用训练好的超网络将文档上下文转换为可复用的 LoRA 适配器，从而降低了上下文学习（ICL）的推理成本。尽管 PICL 取得了令人瞩目的成果，但我们在三个集成 PICL 的大语言模型系统中发现，通过 PICL 内化良性文档会显著削弱安全对齐，而通过 ICL 提供相同的文档则几乎没有或完全没有性能退化。现有的对齐方法无法解决这一问题，因为 PICL 引入了一种独特的安全侵蚀模式（例如，安全侵蚀发生在比典型微调 LoRA 更早的网络层中），并且还需要在由多样化文档（包括未见过的文档）生成的 LoRA 上都实现安全。针对这一问题，我们提出了 PICLAlign，这是一个统一框架，通过对齐过程中模拟 PICL，以更好地应对 PICL 生成的 LoRA 带来的安全损害效应。该框架同时支持……

    arXiv:2612.31772v1 Announce Type: cross  Abstract: Parametric in-context learning (PICL) reduces the inference costs of in-context learning (ICL) by using a trained hypernetwork to convert document contexts into reusable LoRA adapters. Despite their promising results, across three PICL-integrated LLM systems, we find that internalizing benign documents through PICL significantly weakens safety alignment, whereas supplying the same documents through ICL causes little or no degradation. Existing alignment methods do not fix this problem because PICL introduces a distinct pattern of safety erosion (e.g., safety erosion occurs in earlier layers than the typical fine-tuned LoRAs) and additionally requires safety to be achieved across LoRAs generated from diverse documents, including unseen ones. In response, we propose PICLAlign, a unified framework that simulates PICL during alignment to better account for the safety-compromising effects of PICL-generated LoRAs. The framework supports both
    
[^230]: 推理过长即弃答：医学问答中的Token预算门控及其危害依赖性限制

    Abstain When Reasoning Runs Long: Token-Budget Gating and Its Harm-Dependent Limits in Medical Question Answering

    [https://arxiv.org/abs/2612.31769](https://arxiv.org/abs/2612.31769)

    该研究提出一种服务时的Token预算门控机制，当推理型语言模型的推理token超过固定预算时自动弃答，从而在医学问答中显著提升选择性准确率并大幅降低token消耗与运行时间，且弃答相对强制回答的效用优势取决于错误惩罚权重的设定。

    

    推理型语言模型经常过度坚持错误答案，且在出错前比回答正确前消耗更多的推理token。我们评估了一种服务时门控机制，该机制在推理流过程中监测token ID，一旦推理超过固定预算即选择弃答。我们在两种开源权重架构（vLLM上的DeepSeek-V4.1-Flash-1214；Basalt上的Qwen4-35B-A3B）以及涵盖事实回忆（AA-Omniscience、SimpleQA-Verified）和确定性医学考试（MedQA-USMLE、MedXpertQA）的1,100个独立题目上进行了测试。在一个预先设定的400题Qwen4 MedXpertQA队列中，400-token门控将选择性准确率从45.4%提升至57.3%（覆盖率为39.2%），同时将token消耗削减80.2%、运行时间削减76.7%。在预先设定的2:1错误惩罚（lambda=2）下，弃答在相同预算下比强制回答高出44.75个效用点（lambda=1时为+14.75），比覆盖匹配的随机弃答高出14.09个效用点（lambda=1时为+9.40；所有p<0.001）。一项探索性……

    arXiv:2612.31769v1 Announce Type: new  Abstract: Reasoning language models frequently overcommit to wrong answers and spend more reasoning tokens before errors than before correct responses. We evaluated a serving-time gate that monitors token IDs mid-stream and abstains once reasoning exceeds a fixed budget across two open-weight architectures (DeepSeek-V4.1-Flash-1214 on vLLM; Qwen4-35B-A3B on Basalt) and 1,100 unique items spanning factual recall (AA-Omniscience, SimpleQA-Verified) and deterministic medical exams (MedQA-USMLE, MedXpertQA). On a prespecified 400-item Qwen4 MedXpertQA cohort, a 400-token gate raised selective accuracy from 45.4% to 57.3% (39.2% coverage) while cutting tokens by 80.2% and wall time by 76.7%. At the prespecified 2:1 error penalty (lambda=2), abstention outperformed forced answering at the identical budget by +44.75 utility points (+14.75 at lambda=1) and coverage-matched random abstention by +14.09 points (+9.40 at lambda=1; all p<0.001). An exploratory
    
[^231]: 面向冻结大语言模型AI智能体的强化学习

    Reinforcement Learning for AI Agents with Frozen LLMs

    [https://arxiv.org/abs/2612.31743](https://arxiv.org/abs/2612.31743)

    该论文提出在不更新模型权重的前提下，将强化学习应用于提示词、记忆、检索、路由等外部智能体组件，从而综述了优化冻结黑盒LLM智能体的方法。

    

    大语言模型（LLM）智能体在实际应用中的日益广泛使用，催生了对无需昂贵微调或访问模型权重即可提升性能的优化方法的需求。尽管基于人类反馈的强化学习（RLHF）在偏好对齐方面已被证明有效，但它通常需要大量计算资源、高昂成本以及模型内部权重的访问权限，这使得在通过闭源API访问模型或资源受限的场景下难以应用。本工作专注于将强化学习应用于智能体的外部组件，包括提示词、记忆、检索、路由、工具策略和编排逻辑，而非更新基础模型的权重。我们综述了三个通过强化学习改进冻结黑盒LLM智能体的相关领域。首先，无需更新模型权重即可优化提示词和上下文的黑盒优化与非参数化技术。

    arXiv:2612.31743v1 Announce Type: new  Abstract: The growing use of large language model (LLM) based agents in practical applications has created a need for optimization methods that improve performance without expensive finetuning or access to model weights. Although reinforcement learning from human feedback (RLHF) has been effective for preference alignment, it typically requires substantial compute, high cost, and internal weight access, making it difficult to apply when models are accessed through closed-source APIs or under resource constraints. This work focuses on applying reinforcement learning to external agent components, including prompts, memory, retrieval, routing, tool policies, and orchestration logic, rather than updating base model weights.   We review three related domains that improve frozen black-box LLM agents through reinforcement learning. First, black-box optimization and non-parametric techniques that refine prompts and contexts without updating model weights.
    
[^232]: NusaStack：开放零PyTorch主权印尼AI套件与NusaBench 1.0零泄漏基准测试

    NusaStack: An Open Zero-PyTorch Sovereign Indonesian AI Suite and NusaBench 1.0 Zero-Leakage Benchmarks

    [https://arxiv.org/abs/2612.31735](https://arxiv.org/abs/2612.31735)

    该论文提出了NusaStack v2.4——一个包含15个模型、不依赖PyTorch的开放权重印尼主权AI套件（涵盖文档OCR、语音识别与合成、隐私合规护栏及八种地方方言处理），并配套发布NusaBench 1.0零泄漏基准，系统性解决了以英语为中心的现成模型栈在印尼语生产环境中的失效问题。

    

    在企业、教育、法律、初级医疗、政府科技工程、农业和公共服务等领域的生产级印尼语AI部署中，现成的以英语为中心的模型栈由于上下文长度限制、未脱敏的国民身份标识违反印尼《个人数据保护法》（UU PDP No. 27/2022）、方言与语码转换失效、领域幻觉以及边缘端量化不稳定等问题而系统性失败。我们提出NusaStack v2.4和NusaBench 1.0，这是一个开放权重、零PyTorch依赖的15模型主权印尼AI套件，涵盖12种体裁的多模态文档OCR（NusaDoc v3.0：在n=432样本上使用独立Q4_K_M + mmproj GGUF格式，精确匹配率从3.01%提升至95.14%，字段准确率达99.52%）、语音识别与合成（NusaVoice、NusaSpeak）、符合UU-PDP的隐私护栏（TamengNusa：ONNX F1为0.9756 / 判别F1为0.9967）、八种努桑塔拉地区语言变体（NusaDialek-4B：语域准确率从11.25%提升至70.00%，严格语码转换JSON达96.74%）、8K Matryosh（摘要在此处被截断）。

    arXiv:2612.31735v1 Announce Type: cross  Abstract: Production Indonesian AI deployments across enterprises, education, law, primary care, GovTech engineering, agriculture, and public services fail systematically under off-the-shelf English-centric model stacks due to short context limits, unredacted national identifiers violating Indonesia's Personal Data Protection Law (UU PDP No. 27/2022), dialect and code-switching collapse, domain hallucination, and edge quantization instability. We present NusaStack v2.4 and NusaBench 1.0, an open-weight, zero-PyTorch 15-model sovereign Indonesian AI suite spanning 12-genre multimodal document OCR (NusaDoc v3.0: 3.01%->95.14% exact record, 99.52% field accuracy across n=432 with standalone Q4_K_M + mmproj GGUF), speech ASR/TTS (NusaVoice, NusaSpeak), UU-PDP privacy guardrails (TamengNusa: 0.9756 ONNX / 0.9967 judge F1), eight Nusantara regional varieties (NusaDialek-4B: 11.25%->70.00% register accuracy, 96.74% strict code-switch JSON), 8K Matryosh
    
[^233]: 无关并非对立：一种用于语义保持的有符号量表

    Unrelated Is Not Opposed: A Signed Scale for Meaning Preservation

    [https://arxiv.org/abs/2612.31726](https://arxiv.org/abs/2612.31726)

    该论文提出一种带符号的语义保持评分量表，通过极性头对相似度指标按矛盾概率进行加权，使矛盾句子得分为负、无关句子为零，从而大幅减少语义保持评估中被误接受的矛盾句对。

    

    语义保持指标输出非负分数，因而无法表达对立关系：MeaningBERT 对“本周油价上涨”和“本周油价下跌”这两个互相矛盾的句子打出了 76.42/100 的分数。我们提出一种有符号量表，用极性头给出的“一个句子与另一个句子相矛盾”的概率对现有相似度指标进行加权，使无关句子的得分为 0，而相互矛盾的句子得分低于 0。在由生成的相同句对、无关句对和反义词对组成的推理数据上训练的极性头，能够捕捉否定表达以及大多数未见过的反义词，这是否定词表所无法做到的。在阈值为 50 时，无符号指标所接受的句子对中矛盾对占 14.10%，而使用有符号分数时这一比例仅为 1.26% 到 2.03%。当各方法保持相同的蕴含保留比例（98.43%）时，SICK 测试集 712 个矛盾对中被接受的数量从 313 个降至平均 33.20 个（使用我们推荐的极性头），使用现成模型时则降至 20 个。

    arXiv:2612.31726v1 Announce Type: new  Abstract: Meaning preservation metrics output a non-negative score and cannot represent opposition: MeaningBERT scores "The price of gas rose this week" and "The price of gas fell this week" at 76.42 out of 100. We propose a signed scale on that weights an existing similarity metric by the probability, given by a polarity head, that one sentence contradicts the other, so unrelated sentences score 0 and contradictions score below that. A polarity head trained on inference data with generated identical, unrelated, and antonym pairs catches negations and most unseen antonyms, which a negation word list cannot. At a threshold of 50, contradictions make up 14.10% of the pairs an unsigned metric accepts, against 1.26% to 2.03% with the signed score. When each method keeps the same share of entailments (98.43%), the SICK test contradictions accepted, out of 712, fall from 313 to 33.20 on average with our recommended head and to 20 with an off-the-shelf i
    
[^234]: 形式化与自然语言数学表征的共同之处：基于柏拉图表征假说视角的Lean验证分析

    What Formal and Natural-Language Representations of Mathematics Share: A Lean-Verified Analysis through the Lens of the Platonic Representation Hypothesis

    [https://arxiv.org/abs/2612.31683](https://arxiv.org/abs/2612.31683)

    本研究通过Lean验证分析发现，数学定理的形式化表征与自然语言表征之间存在中等程度的相似性（信度校正后CKA达0.636），且这种跨表征一致性部分依赖于数学常数的名称而非仅仅是逻辑结构。

    

    如果两个定理在Lean中具有相似的表征，它们的英文描述是否也具有相似的表征？本研究考察了这种一致性在多大程度上依赖于数学常数的名称以及陈述的逻辑结构。分析使用了8,000个mathlib定理和五个冻结编码器，分别应用于Lean和英文，从而得到25个编码器对。线性居中核对齐（CKA）用于衡量两组表征在“哪些定理彼此相似”这一问题上的一致程度。在4,000个定理的主样本中，单次观测的平均CKA为0.406，而基于每个定理多个版本进行信度校正后（CKA*）为0.636。假设、评判标准和决策规则均在主分析开始前预先固定。在1,713个定理上，研究者在保持英文描述不变的情况下对三种干预措施进行了比较：将非逻辑常数替换为经Lean验证为定义等价的别名……（原文摘要至此被截断）

    arXiv:2612.31683v1 Announce Type: cross  Abstract: If two theorems have similar representations in Lean, do their English descriptions also have similar representations? This study examines how far this agreement depends on the names of mathematical constants and on the logical structure of the statements. The analysis uses 8,000 mathlib theorems and five frozen encoders applied to both Lean and English, giving 25 encoder pairs. Linear centered kernel alignment (CKA) measures how closely the two sets of representations agree on which theorems are similar. In the main sample of 4,000 theorems, mean CKA was 0.406 for single observations and 0.636 after a reliability correction based on multiple versions of each theorem (CKA*). Hypotheses, criteria and decision rules were fixed before the main analysis. On 1,713 theorems, three interventions could be compared while the English descriptions were held fixed. Replacing non-logical constants with aliases that Lean verified as definitionally e
    
[^235]: 大语言模型能翻译“言语之外的含义”吗？——基于难度分层的孟加拉语习语翻译评估

    Can LLMs Translate What Words Don't Say? A Difficulty-Stratified Evaluation of Bangla Idiom Translation

    [https://arxiv.org/abs/2612.31653](https://arxiv.org/abs/2612.31653)

    该论文构建了首个以人为中心、按难度分层的孟加拉语习语翻译基准BIT-Corpus（含2,023条语境化条目与12,138条人工标注），并系统评估了八个大语言模型在八种提示策略下的孟英习语翻译能力。

    

    习语表达因其非组合性语义、文化根基和语境依赖性，一直是机器翻译中的持续性难题。尽管大语言模型（LLM）近期取得了诸多进展，但习语翻译在孟加拉语等低资源语言中仍缺乏充分研究。我们提出了孟加拉语习语翻译语料库（BIT-Corpus），这是一个以人为中心、按难度分层的孟加拉语到英语习语翻译基准，包含2,023条语境化条目和12,138条人工标注，其中包括6,069条独立的英语翻译和6,069条难度判断，此外还配有2,023条人工书写的孟加拉语罗马化句子和2,023条经母语者验证的吉大港方言句子。我们使用十三个自动评估指标，对八个大语言模型在八种提示策略下的表现进行了评估，并与两个神经机器翻译基线进行对比，同时辅以6,000条涵盖比喻性（翻译质量的）人工评估评分。

    arXiv:2612.31653v1 Announce Type: new  Abstract: Idiomatic expressions pose a persistent challenge in machine translation due to their non-compositional semantics, cultural grounding and contextual dependence. Despite recent advances in large language models (LLMs), idiomatic translation remains underexplored in under-resourced languages such as Bangla. We introduce the Bangla Idiom Translation Corpus (BIT-Corpus), a human-centered, difficulty-stratified benchmark for Bangla-to-English idiom translation, comprising 2,023 contextualized entries with 12,138 human annotations, including 6,069 independent English translations and 6,069 difficulty judgments, complemented by 2,023 human-written Romanized Bangla sentences and 2,023 native-speaker-verified Chittagonian dialect sentences. We evaluate eight LLMs across eight prompting strategies alongside two neural machine translation baselines using thirteen automatic metrics, complemented by 6,000 human evaluation ratings spanning figurative 
    
[^236]: CertK：面向长上下文语言模型中分片稀疏注意力的分布式认证键索引

    CertK: Distributed Certified Indexing for Sharded Sparse Attention in Long-Context Language Models

    [https://arxiv.org/abs/2612.31652](https://arxiv.org/abs/2612.31652)

    CertK 提出分布式认证键索引方法，利用每个 GPU 仅少量分数即可构建全局第 k 高分数的紧致下界，使各 GPU 无需传输全部 k 个候选即可省略不合格候选，从而将分片稀疏注意力的跨 GPU 通信从随 GPU 数量线性增长大幅降低，同时可证明地精确保留 top-k 结果。

    

    在采用稠密注意力的语言模型中，每个 token 的开销随提示长度增长，因为每个查询都要读取整个键值缓存。稀疏注意力为得分最高的键检索对应的值，每个查询最多检索 k 个键。当缓存分布在多个 GPU 上时，所有 k 个键可能位于任意一个 GPU 上，因此 vLLM 需要从每个 GPU 收集 k 个候选，导致通信量随 GPU 数量线性增长。我们提出，来自每个 GPU 的少量分数可能给出全局第 k 高分数的紧致下界；若如此，每个 GPU 便可省略低于该下界的候选。我们提出了认证键索引，将上述思想应用于本地筛选和分布式选择，并证明分布式选择能够在筛选出的候选中精确保留前 k 个结果。我们使用融合的 Triton 内核在 vLLM 中实现了 CertK，并在两个大语言模型（744B 的 GLM-5.1 和 671B 的 DeepSeek-V3.2）以及两个……上对 CertK 进行了评估。

    arXiv:2612.31652v1 Announce Type: cross  Abstract: In language models with dense attention, the cost per token grows with prompt length because each query reads the entire key-value cache. Sparse attention retrieves values for the highest-scoring keys, up to a budget of k keys per query. When the cache spans multiple GPUs, any GPU could hold all k keys. Consequently, vLLM collects k candidates from every GPU, making communication grow linearly with the GPU count. We argue that a few scores from each GPU may yield a tight lower bound on the k-th highest score globally; if so, each GPU could omit candidates below this bound. We present Certified Key Indexing (CertK), which applies the above idea to local screening and distributed selection. We demonstrate that distributed selection preserves the exact top k among the screened candidates. We have implemented CertK in vLLM with fused Triton kernels and evaluate CertK on two large language models (744B GLM-5.1 and 671B DeepSeek-V3.2) and tw
    
[^237]: AgentCore RL 工具包：面向长时程 LLM 智能体的可扩展且可移植的强化学习

    AgentCore RL Toolkit: Scalable and Portable Reinforcement Learning for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2612.31645](https://arxiv.org/abs/2612.31645)

    该论文提出了开源的 AgentCore RL 工具包（ART），通过服务器与 rollout SDK 协调长时程智能体执行，并借助共享 rollout 网关捕获 token 级训练轨迹，使同一智能体能够在不同训练框架、API 和基础设施上进行可扩展、可移植的强化学习训练。

    

    长时程大语言模型（LLM）智能体需要能够在长时间 I/O 等待期间保持状态的环境，并提供强隔离以防止其操作影响其他工作负载。Amazon Bedrock AgentCore Runtime 通过隔离的无服务器 microVM 会话满足了这些需求，同时在纯 I/O 等待期间将 CPU 缩容至零并回收空闲内存。为了实现对运行在这一执行基础之上的智能体的模型定制，我们提出了 AgentCore RL 工具包（ART），这是一个用于可扩展且可移植的智能体强化学习（RL）的开源工具包。ART 的服务器与 rollout SDK 协调长时间运行的智能体执行，而共享的 rollout 网关捕获 token 级别的训练轨迹，并将同一个智能体连接到不同的训练框架和 API。因此，用户可以在自选的基础设施上训练现有智能体，同时保留其提示词、工具和控制流。在六项工业界与研究领域的……（摘要在此处截断）

    arXiv:2612.31645v1 Announce Type: cross  Abstract: Long-horizon large language model (LLM) agents need environments that preserve state during long I/O waits and provide strong isolation to prevent their actions from affecting other workloads. Amazon Bedrock AgentCore Runtime meets these needs through isolated, serverless microVM sessions, while scaling CPU to zero during I/O-only waits and reclaiming idle memory. To enable model customization for agents running on this execution foundation, we present AgentCore RL Toolkit (ART), an open-source toolkit for scalable and portable agentic reinforcement learning (RL). ART's server and rollout SDK coordinate long-running agent executions, while a shared rollout gateway captures token-level training trajectories and connects the same agent to different training frameworks and APIs. Users can therefore train existing agents on their chosen infrastructure while retaining their prompts, tools, and control flow. Across six industry and research 
    
[^238]: SURE：通过内部表示与不确定性加权伪标签实现数据高效的安全防护

    SURE: data-efficient safety guardrailing via internal representations and uncertainty-weighted pseudo-labels

    [https://arxiv.org/abs/2612.31640](https://arxiv.org/abs/2612.31640)

    SURE框架通过在LLM隐藏状态表示上训练轻量级外部分类器，并利用不确定性加权的伪标签实现半监督学习，仅需80个标注样本即可高效检测有害输入，同时完整保留模型的原始通用能力。

    

    大型语言模型（LLM）在受到不安全输入提示时可能产生有害内容，然而推理时的安全干预措施往往因过度拒绝而损害通用性能。我们提出了SURE（半监督不确定性加权基于表示的外部检测），这是一个在LLM隐藏状态表示上训练轻量级分类器的框架，可在推理管道之外检测有害输入，从而完整保留模型的原始能力。为克服标注数据稀缺的问题，SURE会查询目标LLM来评估未标注输入，并根据分类器的置信度、LLM的不确定性（以其单token安全自评估的困惑度衡量）以及两者的一致性来对每个伪标签进行加权。在三个开源LLM（8B-70B参数）上的实验表明，SURE仅用80个标注样本即可达到88-90%的平均调和平均分数，超越了推理时干预和基于重训练的方法。

    arXiv:2612.31640v1 Announce Type: new  Abstract: Large language models (LLMs) can produce harmful content when prompted with unsafe inputs, yet inference-time safety interventions often degrade general-purpose performance through over-refusal. We propose SURE (Semi-supervised Uncertainty-weighted Representation-based External detection), a framework that trains a lightweight classifier on the LLM's hidden state representations to detect harmful inputs entirely outside the inference pipeline, preserving the model's original capabilities. To overcome annotation scarcity, SURE queries the target LLM to assess unlabeled inputs and weights each pseudo-label by the classifier's confidence, the LLM's uncertainty, measured as the perplexity of its single-token safety self-assessment, and their agreement. Experiments across three open-source LLMs (8B-70B parameters) show that SURE achieves average harmonic mean scores of 88-90% with only 80 labeled samples, surpassing both inference-time and re
    
[^239]: 超越选择：回收嘈杂的真实世界偏好数据用于后训练

    Beyond Selection: Recycling Noisy Real-World Preference Data for Post-Training

    [https://arxiv.org/abs/2612.31639](https://arxiv.org/abs/2612.31639)

    该论文提出ReSource框架，将被丢弃的嘈杂真实用户偏好数据回收转化为新任务的指令监督，通过基于源文本的指令生成器和响应质量代理机制，在三个基准测试中持续提升后训练的下游性能。

    

    基于真实用户查询的偏好数据捕捉了人们在各种任务和场景中使用语言模型的方式。然而，许多示例以其原始形式在后训练中的价值有限。数据质量流程通常采用选择的方法来应对这一问题：保留有用的示例，丢弃其余的。我们研究了一个互补的问题：被丢弃的示例是否可以被回收利用，以提供更有用的监督信号？我们的框架 ReSource 将嘈杂的查询作为新任务的来源，允许任务发生改变，同时保持与底层内容的有意义联系。我们训练了一个基于源文本的指令生成器，并利用诱导响应的质量作为指令效用的代理指标，用以指导训练和指令选择。在使用相同源示例的情况下，将回收的监督与原始监督进行比较，我们发现回收方法在三个基准测试中始终提升了下游性能。

    arXiv:2612.31639v1 Announce Type: new  Abstract: Preference data based on real-user queries capture how people use language models in various tasks and contexts. Many examples, however, have limited value for post-training in their original form. Data-quality pipelines often approach this with selection: retain useful examples and discard the rest. We study a complementary question: can discarded examples instead be recycled to provide more useful supervision? Our framework, ReSource, leverages noisy queries as sources for new tasks, allowing the task to change while keeping meaningful connections to the underlying content. We train a source-grounded instruction generator and use the quality of induced responses as a proxy for instruction utility to guide both training and instruction selection. In comparisons of recycled supervision against raw supervision using the same source examples, we find that recycling consistently improves downstream performance across three benchmarks and di
    
[^240]: 扩展团队规模的同时缩减模型规模：使小型开源权重智能体团队能够协作

    Scaling Up While Scaling Down: Enabling Coordination for Teams of Smaller Open-Weight Agents

    [https://arxiv.org/abs/2612.31619](https://arxiv.org/abs/2612.31619)

    该论文提出 OPENTEAM 框架，通过并行运行智能体、顺序替换退出智能体以及基于共享代码库中消息与工件的协调机制，使小型开源权重智能体团队能够随规模扩大而持续提升性能，克服了基线框架的性能停滞问题。

    

    增加多智能体团队中的智能体数量是一种有前景的新扩展方向，但以往大多数尝试仅扩展专有模型，这使得团队运行成本高昂，且由于其推理过程不可见而难以分析。我们转而研究如何扩展由更小的开源权重智能体组成的团队，以及这类团队能够解决哪些类型的问题。为研究这些问题，我们构建了 OPENTEAM，这是一个适用于不同模型规模和系列的分散式智能体团队运行框架。它首先引入了两个扩展维度：并行运行智能体，以及用新智能体按顺序替换中途退出的智能体。它还管理每个智能体的上下文，并让智能体通过留在共享代码库中的消息和工件进行协调。这三项贡献至关重要：我们在6个领域的8个任务上进行评估，发现随着我们增加 Qwen3.8-27B 智能体的数量，基线框架停滞不前，而 OPENTEAM 在其中6个任务上持续改进。在……

    arXiv:2612.31619v1 Announce Type: new  Abstract: Increasing the number of agents in a multi-agent team is a promising new axis for scaling, but most prior attempts have scaled only proprietary models, making teams costly to run and hard to analyze due to hidden reasoning. We instead ask how we can scale teams of smaller open-weight agents, and what kinds of problems can be tackled by such teams. To study these questions, we build OPENTEAM, a harness for decentralized agent teams that works across model sizes and families. It first introduces two dimensions to scaling, running agents in parallel and sequentially replacing those that quit with fresh agents. It also manages each agent's context, and lets agents coordinate through messages and artifacts left in the shared repository. These three contributions are critical: we evaluate on 8 tasks across 6 domains, finding that baseline harnesses stagnate while OPENTEAM improves on 6 tasks as we scale up the number of Qwen3.8-27B agents. On 
    
[^241]: 推理模型中扰动鲁棒性预测的问题级视角

    A Problem-Level View of Perturbation Robustness Prediction in Reasoning Models

    [https://arxiv.org/abs/2612.31614](https://arxiv.org/abs/2612.31614)

    该研究揭示，用于预测推理模型扰动脆弱性的探针实际上并不依赖模型内部信息，而是主要学习问题本身的表面特征（如长度），因此这种预测信号无法泛化到新问题上。

    

    推理模型如今已能解决奥数级别的数学题，但当问题被重新措辞或填充无关文本时，其答案可能会发生改变。AIMO可解释性挑战赛提出的问题是：能否仅通过对问题进行一次前向处理，就预测出给定模型和问题的这种脆弱性。包括主办方基线方案在内的顶级解决方案，都是读取模型在处理该问题时的隐藏状态并训练一个探针，并假定该探针能够捕捉被评估模型处理问题的方式。然而我们的实验揭示，探针甚至可以在完全不读取模型的情况下完成该任务。不同的模型会在相同的问题上出错，因此该标签在很大程度上是问题本身的属性，探针学到的大部分信息来自问题本身，主要是其长度及相关的表面特征。这一信号无法迁移到新问题上，因为长度与脆弱性之间的关联取决于每个数据集的构建方式，甚至在奥（原文在此处截断）。

    arXiv:2612.31614v1 Announce Type: new  Abstract: Reasoning models now solve olympiad mathematics, yet their answers can change when a problem is reworded or padded with irrelevant text. The AIMO Interpretability Challenge asks whether such fragility can be predicted for a given model and problem from a single pass over the problem. Top-leading solutions, including the organisers' baseline, read the hidden states of a model on the problem and train a probe, presuming that the probe captures how the evaluated model processes the problem. As our experiments reveal, a probe can solve the task without reading the model. Different models break on the same problems, so the label is largely a property of the problem, and most of what the probe learns comes from the problem itself, chiefly its length and related surface properties. This signal does not carry over to new problems, since the link between length and fragility depends on how each dataset was assembled and even reverses across the o
    
[^242]: 双矩阵变换：面向双值网络的训练后量化

    Two-Matrix Transformation: Post-Training Quantization for Dual-Valued Networks

    [https://arxiv.org/abs/2612.31600](https://arxiv.org/abs/2612.31600)

    提出双矩阵变换（TMT），一种针对双值网络的训练后量化方法，通过将 FlatQuant 扩展为带可学习矩阵的双线性重参数化，并采用分支感知的独立量化器分别量化耦合的实部与对偶分支，显著提升了双值网络的量化性能。

    

    训练后量化被广泛用于压缩大型神经网络，而诸如 QuaRot、SpinQuant 和 FlatQuant 等基于旋转的方法对实值 Transformer 模型十分有效。双值网络使用双数算术来实现参数高效性，但它们引出了实值模型中不存在的两个训练后量化问题：如何在双代数中定义 FlatQuant 风格的变换，以及如何量化相互耦合的实部分支与对偶分支。我们提出了双矩阵变换（TMT），这是一种训练后量化方法，它将 FlatQuant 扩展为一种带可学习矩阵 $P_r$ 和 $Q_d$ 的双线性重参数化。在双值 BERT W3A3 上，使用独立的激活量化器分别量化实部分支与对偶分支是影响最大的单一因素，相比联合量化器可提升 9.11 Avg-5 分（95% 置信区间为 8.99-9.24）。在这一分支感知量化器的基础上，仅作用于注意力部分的 TMT 在任务标准指标下达到了 81.17 Avg-5。

    arXiv:2612.31600v1 Announce Type: cross  Abstract: Post-training quantization is widely used to compress large neural networks, and rotation-based methods such as QuaRot, SpinQuant, and FlatQuant are effective for real-valued transformer models. Dual-valued (hypercomplex) networks use dual-number arithmetic for parameter efficiency, but they raise two PTQ questions that are absent in real-valued models: how to define a FlatQuant-style transformation in dual algebra, and how to quantize the coupled real and dual branches. We introduce Two-Matrix Transformation (TMT), a post-training quantization method that extends FlatQuant as a dual-linear reparameterization with learnable matrices $P_r$ and $Q_d$. On dual BERT W3A3, quantizing the real and dual branches with separate activation quantizers is the single largest factor, adding 9.11 Avg-5 points over a joint quantizer (95% CI 8.99-9.24). On top of this branch-aware quantizer, attention-only TMT reaches 81.17 Avg-5 under task-standard me
    
[^243]: ParaGen-Bench：神经网络参数生成基准测试

    ParaGen-Bench: A Benchmark for Neural Network Parameter Generation

    [https://arxiv.org/abs/2612.31592](https://arxiv.org/abs/2612.31592)

    该论文提出了首个神经网络参数生成基准ParaGen-Bench，涵盖七大任务领域、41种架构和29个数据集上的44,000个训练检查点，为该领域提供了全面且标准化的方法比较平台。

    

    神经网络参数生成是一种通过学习到的生成器来产生目标网络训练权重的新范式，它已成为超越手工设计算法和反向传播的获取模型参数的新方向。然而，该领域目前仍缺乏一个能够对现有方法进行全面、标准化比较的基准，也无法提供对该领域当前发展状况的系统认识。为弥补这一空白，我们提出了ParaGen-Bench，这是首个面向神经网络参数生成的基准，涵盖图像分类、文本分类、图像分割、推理、编程、多模态理解和强化学习等任务。该基准包含41种架构和29个数据集上的44,000个训练检查点，每个检查点均配有50个改写提示词以及记录训练轨迹和超参数的结构化元数据。我们对十个代表性方法进行了全面评估。

    arXiv:2612.31592v1 Announce Type: cross  Abstract: Neural network parameter generation is a paradigm of producing the trained weights of a target network through a learned generator. It has emerged as a new direction for acquiring model parameters beyond hand-designed algorithms and backpropagation. However, the field still lacks a benchmark that enables comprehensive and standardized comparison across existing methods and provides a systematic understanding of the current state of development. To close this gap, we introduce ParaGen-Bench, the first benchmark for neural network parameter generation, covering image classification, text classification, image segmentation, reasoning, coding, multimodal understanding, and reinforcement learning. It comprises 44,000 trained checkpoints across 41 architectures and 29 datasets, each paired with 50 paraphrased prompts and structured metadata capturing training trajectories and hyperparameters. We conduct a comprehensive evaluation of ten repr
    
[^244]: 模型引用，代码验证，人类裁决：AI辅助同行评审的经验教训

    Models Quote, Code Verifies, Humans Judge: Lessons for AI-Assisted Peer Review

    [https://arxiv.org/abs/2612.31590](https://arxiv.org/abs/2612.31590)

    本文提出refereekit系统，通过“模型引用—脚本验证—人类裁决”的流程，证明AI辅助同行评审中捏造证据很少见（约3%以下），并揭示整个方法的有效性受限于检查器本身的准确性。

    

    AI工程和形式验证共享一个信条：只在机器能够检查的地方信任模型。我们在AI辅助同行评审中检验这一信条——这是目前一些学术机构有条件允许的做法。在 refereekit 中，模型以带页码引用的引文作答，确定性脚本逐一检查这些引文，然后模型基于经验证的引文起草评审意见。在100篇近期的arXiv论文上，捏造证据的情况很罕见：自由格式评审中被检查的证据中约3%并非如所引用的那样出现在论文中，加入一句指令后降至1%以下，而在 refereekit 起草的评审中几乎为零。令人惊讶的是，检查器报告的大多数失败都是误报：引文确实存在于所引用的页面上，只是以检查器无法匹配的形式出现。学术机构可以将引文检查集成到评审平台中，作为对主编的参考指引。这一信条的可靠性完全取决于其检查器的可靠性。

    arXiv:2612.31590v1 Announce Type: new  Abstract: AI engineering and formal verification share a doctrine: trust a model only where a machine can check it. We test it in AI-assisted peer review, a practice some venues now conditionally allow. In $\texttt{refereekit}$, the model answers with page-cited quotations, deterministic scripts check each, and the model drafts the review from verified quotations. Across 100 recent arXiv papers, invented evidence is rare: about 3% of checked evidence in free-form reviews is not in the paper as quoted, under 1% with a one-sentence instruction, and almost none in $\texttt{refereekit}$ drafts. Surprisingly, most failures the checker reported were false alarms: the quotation was on the cited page, but in a form the checker could not match. Venues can integrate quotation checks into review platforms as a guide for chairs. The doctrine holds only as far as its checker does.
    
[^245]: 推荐系统中AutoResearch的搜索预算对等性审计

    Search-Budget Parity Auditing for AutoResearch in Recommender Systems

    [https://arxiv.org/abs/2612.31572](https://arxiv.org/abs/2612.31572)

    本文提出了Tare，一种搜索预算对等审计工具，用于检测推荐系统自动化研究中提出方法与基线之间的调优投入是否公平，从而揭示那些仅靠大量搜索“买”来的虚假性能提升。

    

    AutoResearch智能体越来越多地承担起推荐系统研究的实验循环：它们实现一种方法，在验证数据上进行调优，并报告其相对基线的性能提升。这类报告只有在一条隐含前提下才可信，即基线获得了与方法同等的搜索投入。然而，这一实验循环使该前提变得脆弱：它会不断修改并重新评估所提出的方法，而每个基线通常仅以默认设置运行一次，且报告只记录提升幅度，却不记录双方背后各自的试验次数。以这种方式获得的提升可以是无数据泄漏的、测量正确的、如实报告的，因此现有的针对基准选择、数据泄漏、评估指标和事后选择等环节的审计，无法判断这些提升中有多少是靠搜索调优“买”来的。这个问题十分紧迫，因为推荐系统的实验框架已经将这类提升直接写入论文和部署决策之中。为解决这一问题，我们提出了Tare——一种预算对等审计，它会读取搜索预算……（原文摘要在此处截断）

    arXiv:2612.31572v1 Announce Type: new  Abstract: AutoResearch agents increasingly run the experimental loop of recommender-systems research: they implement a method, tune it on validation data and report its gain over baselines. Such a report is trustworthy only under a hidden premise, namely that the baselines received the same search effort as the method. The loop makes this premise fragile. It keeps editing and re-scoring the method while each baseline typically runs once at its defaults, and the report records the gain but not the number of trials behind each side. A gain obtained in this way can be leak-free, correctly measured and honestly reported, so existing audits of benchmark choice, leakage, metrics and post-hoc selection cannot tell how much of it was bought by search. The question is pressing because recommendation harnesses already feed such gains into papers and deployment decisions. To solve this problem, we present Tare, a budget-parity audit that reads the search bud
    
[^246]: NG-LoRA：面向大语言模型的闭式自然梯度低秩自适应方法

    NG-LoRA: Closed-Form Natural-Gradient Low-Rank Adaptation for Large Language Models

    [https://arxiv.org/abs/2612.31559](https://arxiv.org/abs/2612.31559)

    NG-LoRA通过闭式求解秩约束自然梯度目标，结合K-FAC曲率估计与Eckart-Young-Mirsky定理投影，为大语言模型的低秩适配提供了理论最优的初始化与训练方法。

    

    低秩自适应（LoRA）及其变体已成为大语言模型参数高效微调（PEFT）的主流范式。现有的数据感知初始化方法在选择适配器优化的起点时，通常仅依赖单一信号——预训练权重、激活协方差或梯度。我们提出NG-LoRA，该方法通过以闭式形式求解带秩约束的自然梯度目标来获得适配器因子，然后在与传统适配器相同的预算下对其进行训练。我们的方法通过对小型校准集进行单次前向-反向传播来估计Kronecker分解曲率（K-FAC），计算无约束的自然梯度更新步，并利用Eckart-Young-Mirsky定理将其投影到曲率加权范数下的最佳秩r近似上。对于固定的、带阻尼的逐层K-FAC因子，所得到的更新是这一二次问题的精确秩r最小化解……

    arXiv:2612.31559v1 Announce Type: cross  Abstract: Low-rank adaptation (LoRA) and its variants have become the dominant paradigm for parameter-efficient fine-tuning (PEFT) of large language models. Existing data-aware initialization methods typically rely on a single signal--the pretrained weights, activation covariance, or gradient--when choosing the starting point for adapter optimization. We introduce NG-LoRA, which obtains the adapter factors by solving a rank-constrained natural-gradient objective in closed form and then trains them under the same budget as conventional adapters. Our method estimates Kronecker-factored curvature (K-FAC) from a single forward-backward pass over a small calibration set, computes the unconstrained natural-gradient step, and projects it onto the best rank-r approximation in the curvature-weighted norm using the Eckart-Young-Mirsky theorem. For fixed, damped layer-wise K-FAC factors, the resulting update is the exact rank-r minimizer of this quadratic 
    
[^247]: 使用大语言模型智能体自动化眼科领域大语言模型研究的系统性综述

    Automating a Systematic Review of Large Language Models in Ophthalmology Using LLM Agents

    [https://arxiv.org/abs/2612.31549](https://arxiv.org/abs/2612.31549)

    该研究提出了结合多智能体辩论筛选与辅助证据评估的智能体系统来自动化系统性综述流程，在眼科领域大语言模型研究的文献筛选任务中显著超越了零样本基线性能。

    

    大语言模型（LLM）为自动化文献系统性综述提供了一种途径，能够减轻人工筛选论文和提取数据的负担。尽管潜力巨大，但它们在论文筛选准确性以及从论文全文中提取关键数据方面仍存在若干重要局限。我们使用两个基础模型（Qwen3-8B 和 GPT-5）以及两个智能体系统（一个利用多智能体辩论来筛选论文的相关性，另一个利用辅助智能体来评估从论文中提取的证据片段），以实现系统性综述流程的自动化，并将其应用于一项已有人工标注的眼科领域大语言模型研究与应用的系统性综述。我们发现，这种智能体系统带来了显著的性能提升：在筛选环节，基于 Qwen 的智能体的 F1 分数从零样本性能的 0.817 提升至 0.888，（另一模型的分数）从 0.865 提升至 0.921。

    arXiv:2612.31549v1 Announce Type: new  Abstract: Large language models (LLMs) present an approach to automate systematic reviews of literature by taking away the burden of manually screening papers and extracting data. Despite their potential, there are several key limitations regarding their accuracy in screening papers and extracting key pieces of data from the full texts of papers. We use two base models (Qwen3-8B and GPT-5) and two agentic systems (one utilizing multi-agent debate to screen papers for relevance, and one utilizing an auxiliary agent to evaluate pieces of evidence extracted from a paper) in order to automate the process of a systematic review, applying it to a systematic review of LLM research and applications in ophthalmology with existing human annotations. We find that this agentic system provides major improvements in performance: the F1 score in screening increases from zero-shot performance from 0.817 to 0.888 for a Qwen-based agent, and from 0.865 to 0.921 for
    
[^248]: 面向语言模型的摊销式量子层训练

    Amortized Quantum Layer Training for Language Models

    [https://arxiv.org/abs/2612.31419](https://arxiv.org/abs/2612.31419)

    该论文提出摊销式量子层训练方法，在每个训练步骤中只为量子层构建一次矩阵并在所有 token 间复用，相比 TorchQuantum 将量子层前向传播加速最高达 77 倍。

    

    量子计算与大语言模型的结合正受到越来越多的研究关注。近期研究表明，用参数化量子电路替换大语言模型组件中的线性投影层，可以在减少参数数量的同时获得与经典大语言模型相近的准确率。然而，现有工作主要关注准确率，对训练成本的研究不足，例如每个 token 都需要运行电路，这在模型规模和 token 数量增长时限制了可扩展性。本工作提出一种方法，在每个训练步骤中只为每个量子层构建一次矩阵，并在所有 token 之间复用。与每个 token 运行一次电路的 TorchQuantum 相比，我们的方法在每步 4,096 个 token 时将量子层前向传播加速 25 倍，在 65,536 个 token 时加速 77 倍。其中“只构建一次矩阵”贡献了 1.2 倍和 13.3 倍的加速，其余加速则来自我们的引擎。在基线同样只构建一次矩阵的情况下，我们的方法……（原文摘要在此处截断）

    arXiv:2612.31419v1 Announce Type: cross  Abstract: The integration of quantum computing with large language models has been gaining significant research interest. Recent studies have shown that replacing linear projection layers in LLM components with parameterized quantum circuits results in similar accuracy to classical LLMs while reducing the number of parameters. Yet existing work focuses on accuracy, and there is insufficient work on training cost, such as running circuits per token, which limits scaling as models and token counts grow. This work introduces a method that builds each quantum layer's matrix once per training step and reuses it for every token. Against TorchQuantum running the circuit once per token, our method speeds up the forward pass of a quantum layer by 25x at 4,096 tokens per step and 77x at 65,536 tokens. Building the matrix once contributes 1.2x and 13.3x of these speedups, and our engine the rest. With the baselines building the matrix once as well, our met
    
[^249]: 内容还是位置？任务共享如何改变语言模型内部的状态追踪

    Content or Position? How Task Sharing Changes State Tracking Inside Language Models

    [https://arxiv.org/abs/2612.31118](https://arxiv.org/abs/2612.31118)

    论文通过固定语义并干预各层表示的方法，结合理论证明，揭示语言模型可能依赖事实通常出现的位置而非事实内容本身，且在相同的预测与梯度下不同模型读取事实的位置和层会发生模型特定的改变。

    

    训练中常将共享同一事实的问题分组，模型能全部正确回答。然而，模型是在寻找该事实本身，还是寻找它通常出现的位置？如果是后者，模型在普通测试问题上仍能正确作答，但一旦事实被移动就会失败。我们固定一个询问“谁持有某物体”的目标问题，并改变关于该物体的辅助问题相对于关于另一物体的问题的比例。我们保持“持有”语义不变，测量在每一层替换其表示会如何改变目标问题的答案。我们证明，相同的预测、损失和训练梯度可能伴随这些效应的相反变化，并推导出它们对训练计划的响应。实验在两个状态追踪任务上以这种方式训练来自四个系列的七个预训练语言模型。所有训练后的模型都能正确回答目标问题，然而它们读取事实的位置和层发生了模型特定的变化。

    arXiv:2612.31118v1 Announce Type: new  Abstract: Training often groups questions sharing a fact, and the model answers them all correctly. However, is the model looking for the fact, or where it usually appears? If the latter, the model still answers ordinary test questions correctly but fails once the fact is moved. We fix a target question asking who holds an object and vary the ratio of auxiliary questions about this object to those about another. We keep the meaning of possession constant and measure how replacing its representation at each layer changes the target answer. We prove that identical predictions, losses, and training gradients can accompany opposite changes in these effects, and derive their response to the training schedule. Experiments train seven pretrained language models from four families in this way on two state-tracking tasks. All trained models answer the target question correctly, yet the positions and layers where they read the fact change in model-specific 
    
[^250]: Aljamiado（西班牙阿贾米文）历史文献的自动转写

    Automatic Transliteration of Aljamiado (Spanish Ajami) Historical Documents

    [https://arxiv.org/abs/2612.30986](https://arxiv.org/abs/2612.30986)

    该论文通过从近代早期西班牙语文本合成训练数据并训练字节级神经模型，实现了阿拉伯字母书写的西班牙语历史手稿向拉丁字母的自动转写，将词错误率降低约30个百分点，并公开了人工转写的评估数据集。

    

    Aljamiado是指伊比利亚半岛中世纪晚期至近代早期穆斯林少数群体用阿拉伯字母书写的西班牙语，非专业人士至今难以解读。由于阿拉伯字母文字（abjad）不标明元音且词边界不明确，基于规则的拉丁字母转写本质上存在歧义。鉴于缺乏足够的平行数据，作者从近代早期西班牙语文本出发，通过专家规则表和噪声模型将其转换为abjad形式，构建合成训练数据对，并在来自16部手稿的823行人工转写文本上进行评估（该数据已公开）。研究比较了基于规则的系统、通过提示词使用的大语言模型、LoRA微调的mT5与ByT5，以及从头训练的字节级循环模型（2580万参数）。结果表明，纯合成数据在字符错误率（CER，9.1%）上未能超越基于规则的系统，但能将字节级模型的词错误率降低约30个百分点。

    arXiv:2612.30986v1 Announce Type: new  Abstract: Aljamiado, Spanish written in Arabic script by the Muslim minorities of late medieval and early modern Iberia, remains difficult for non-specialists to access. Because the Arabic abjad leaves vowels and word boundaries underspecified, rule-based transliteration into Latin script is inherently ambiguous. Due to the lack of a sufficient amount of parallel data, we build synthetic training pairs from early modern Spanish texts, converted into abjad with an expert rule table and a noise model, and evaluate on 823 manually transliterated lines from 16 manuscripts, which we release. We compare a rule-based system, prompted large language models, LoRA-adapted mT5 and ByT5, and a byte-level recurrent model trained from scratch (25.8M parameters). Plain synthetic data does not beat the rule-based system on character error rate (CER, 9.1\%), but it cuts the word error rate of byte-level models by about 30 points. Writing Aljamiado-specific feature
    
[^251]: CueMem：在大型图像集合中发现共享视觉线索

    CueMem: Discovering Shared Visual Cues in Large Image Collections

    [https://arxiv.org/abs/2612.30400](https://arxiv.org/abs/2612.30400)

    本文定义了免查询的共享视觉线索发现这一新任务，提出诊断基准CueSel与方法CueMem，后者通过将VLM内部的查询/键交互转化为线索记忆，在大型图像集合中发现基于共享视觉线索的图像子集。

    

    大型视觉集合中蕴含着超越图像主要内容、将不同图像联系起来的重复性证据，这有助于集合层面的组织与探索。在本文中，我们定义了“免查询的共享视觉线索发现”任务：给定一个大型图像集合，模型必须识别出基于重复出现且可解释的视觉线索的图像子集，并描述每个子集共享的内容，而无需针对特定线索的查询或预定义的线索清单。传统视觉语言模型（VLM）需要在日益增多的干扰项中恢复稀疏的重复证据，然而标准的token级监督并不能直接将支持图像与无关图像区分开来。为了研究这一问题，我们引入了CueSel，一个包含4000个打包集合和73000个人工筛选的线索组的诊断基准，涵盖物体、外观、实例和场景等线索类型。为了克服缺乏显式支持建模的问题，我们提出了CueMem，它将VLM内部的查询/键交互转化为线索（摘要在此处截断）

    arXiv:2612.30400v1 Announce Type: cross  Abstract: Large visual collections contain recurring evidence that links images beyond their dominant content, enabling collection-level organization and exploration. In this paper, we define query-free shared visual cue discovery: given a large image collection, a model must identify image subsets grounded in recurring, interpretable visual cues and describe what each subset shares, without cue-specific queries or a predefined cue inventory. Conventional VLMs must recover sparse recurring evidence amid increasingly many distractors, yet standard token-level supervision does not directly separate supporting images from irrelevant ones. To study this problem, we introduce CueSel, a diagnostic benchmark with 4k packed collections and 73k human-filtered cue groups spanning object, appearance, instance, and scene cues. To overcome the lack of explicit support modeling, we propose CueMem, which transforms internal VLM query/key interactions into cue-
    
[^252]: 深度即隐私暴露面：循环语言模型中的隐私审计、遗忘与控制

    Depth Is a Privacy Surface: Auditing, Unlearning, and Controlling Privacy in Looped Language Models

    [https://arxiv.org/abs/2612.30129](https://arxiv.org/abs/2612.30129)

    该论文首次指出循环语言模型的递归深度本身是一个暴露的隐私面，并提出深度解析的审计、遗忘与拒答控制框架（含LOOPTRACE轨迹审计器），揭示了仅检查最后一步的传统隐私工具无法发现的成员泄露与遗忘残留等盲点。

    

    循环语言模型通过在递归步骤中迭代权重绑定的核心模块来扩展测试时计算量，并可在处理简单token时选择提前退出。由于每一步都通过共享的输出头进行解码，提前退出可以直接将中间步骤的结果提供给用户，然而现有的隐私工具只检查最后一步。我们认为递归深度本身就是一个暴露的隐私面，并提出了一个按深度解析的框架，将每一步与匹配的反事实配对：成员推断对应微调前的模型，遗忘对应精确重训练，拒答对应完整深度。在五个循环模型（来自三个系列）和三个隐私敏感领域上，该框架揭示了三个盲点：第一，轨迹审计器LOOPTRACE能够检测出超出最强单步的微调成员信息（在ENRON数据集上AUROC提升高达+0.060），而非循环的对照模型最多只有边际收益；第二，仅针对最后一步的遗忘会留下浅层的残余记忆……

    arXiv:2612.30129v1 Announce Type: cross  Abstract: Looped language models scale test-time compute by iterating a weight-tied core across recurrent steps, with optional early exit on easy tokens. Because every step decodes through the shared output head, early exit can serve intermediate steps directly to users, yet existing privacy tools inspect only the final step. We argue that recurrent depth itself is an exposed privacy surface and introduce a depth resolved framework pairing each step with a matched counterfactual: the pre-fine-tuning model for membership, exact retraining for unlearning, and full depth for refusal. Across five looped models (three families) and three privacy-sensitive domains, our framework uncovers three blind spots. First, our trajectory auditor LOOPTRACE detects fine-tuning membership beyond the strongest single step (up to +0.060 AUROC on ENRON), whereas non-looped controls show at most marginal gains. Second, final-step unlearning leaves shallow residual mem
    
[^253]: 当你使用修辞手法表达时，大语言模型会对你做出更严苛的评判

    LLMs Judge You Harshly When You Speak Figuratively

    [https://arxiv.org/abs/2612.29571](https://arxiv.org/abs/2612.29571)

    研究发现，当问题以隐喻、夸张、明喻、讽刺等修辞方式表述时，大语言模型会给出更严苛的评判，且其评判极性翻转率显著高于人类，该效应广泛存在于道德评判、数学推理、论文评审等多种任务中。

    

    大语言模型（LLM）越来越多地被用于评判人及其工作，从道德建议到科学论文评审。我们表明，当问题以修辞方式表述时，这些评判会变得更加严苛。给定一个道德场景，我们仅将问题改写为隐喻、夸张、明喻和讽刺的形式，并由人工标注者验证其保持相同含义。随后我们评估了来自六个系列的九个模型，包括开源模型和专有的最先进模型。所有九个模型都给出了更严苛的评判分数，其中GPT-5.6 Sol在17.5%的情况下对用户做出更严苛的评判，与人类表现相当。然而，人类表现出显著更低的评判翻转率（即将评判极性从正面变为负面或反之），而大语言模型——尤其是开源模型——的决策翻转率高达11.1%。这种效应还延伸至数学推理、真实性问答、科学论文评审和简历评审等领域。

    arXiv:2612.29571v1 Announce Type: new  Abstract: LLMs are increasingly used to judge people and their work, from moral advice to scientific paper review. We show that these judgments become harsher when the question is phrased figuratively. Given a moral scenario, we rewrite only the question as metaphor, hyperbole, simile and sarcasm, verified by human annotators to preserve the same meaning. We then evaluate nine models from six families, including both open-source and proprietary state-of-the-art models. All nine models offer a harsher judgment score, with GPT-5.6 Sol judging the user more harshly 17.5% of the time, comparable to human performance. However, humans exhibit a significantly lower flip rate (i.e., changing their judgment polarity from positive to negative or vice versa), while LLMs, especially open-source models, flip their decision by up to 11.1% of the time. This effect extends to mathematical reasoning, truthfulness QA, scientific paper review and resume review. We f
    
[^254]: Recurva：通过嵌套循环实现显式递归自我改进

    Recurva: Explicit Recursive Self-Improvement via Nested Loops

    [https://arxiv.org/abs/2612.29132](https://arxiv.org/abs/2612.29132)

    Recurva 提出了一个与算法无关的嵌套循环协议及配套基础设施，通过分层封装自我改进循环、并将方法可见反馈与密封保留评估分离，使递归自我改进（RSI）的改进效应变得显式、可归因且可审计。

    

    递归自我改进（RSI）有望构建出不仅能提升任务性能、还能强化其自身改进机制的人工智能系统。然而在实践中，这种递归效应很少是显式的：仅凭任务收益无法区分“更好的系统”与“更好的改进者”；当系统状态、任务和预算各不相同时，收益难以归因；而且优化过程中所消耗的反馈可能会掩盖糟糕的泛化能力。我们提出了 Recurva，一个用于设计、执行、调试和审计 RSI 算法的基础设施。其核心是一个与具体算法无关的嵌套循环协议：每一层封装一个自包含的自我改进循环，而其外层则负责优化位于其下方的改进机制，并通过实际执行该内层循环来评估每个候选方案。Recurva 通过模块化的循环层来实现这一协议，将方法可见的反馈（X）与密封的保留评估集（Y）相分离，并对……（摘要原文在此处截断）

    arXiv:2612.29132v1 Announce Type: new  Abstract: Recursive self-improvement (RSI) promises AI systems that strengthen not only their task performance, but also the mechanism that produces subsequent improvements. In practice, however, this recursive effect is rarely explicit: task gains alone cannot distinguish a better system from a better improver, gains are hard to attribute when system states, tasks, and budgets vary, and feedback consumed during optimization can mask poor generalization. We introduce Recurva, an infrastructure for designing, executing, debugging, and auditing RSI algorithms. At its core is an algorithm-independent nested-loops protocol: each layer encapsulates a self-contained self-improvement loop, while an outer layer optimizes the improvement mechanism beneath it and evaluates each candidate by executing that inner loop. Recurva realizes this protocol through modular loop layers that separate method-visible feedback (X) from sealed held-out evaluation (Y), pair
    
[^255]: InMem：你的视觉语言模型在流式视频中已经知道该记住什么

    InMem: Your VLM Already Knows What to Remember in Streaming Video

    [https://arxiv.org/abs/2612.28931](https://arxiv.org/abs/2612.28931)

    提出InMem框架，利用冻结视觉语言模型的前向表示在流式传输中检测事件边界并构建紧凑事件块记忆，在查询时通过积分梯度归因选取关键证据并以高分辨率复核，实现高效的流式视频理解。

    

    流式视频理解需要在未知未来查询的情况下保留视觉历史，并在查询到来时识别相关证据。我们提出了InMem，一个利用冻结的回答模型的前向表示来组织历史、并利用反向预测信号来指导证据选择的框架。在流式传输过程中，InMem在解码器隐藏状态中检测事件转换，并将帧分组为带有紧凑低分辨率缓存的事件块。在查询时，积分梯度估计每个块对答案预测的贡献，并在固定的视觉token预算下指导选择。对于多选题查询，跨候选答案的归因差异会偏向于能够区分竞争性假设的块。随后，同一个模型以更高的空间分辨率和更密集的时间采样重新审视选定的源帧，以确认或修正其初步预测。InMem由此将紧凑记忆与精细的证据选择相结合……

    arXiv:2612.28931v1 Announce Type: cross  Abstract: Streaming video understanding requires retaining visual history before future queries are known and identifying relevant evidence once they arrive.We present \textbf{InMem}, a framework that uses a frozen answering model's forward representations to organize history and backward prediction signals to guide evidence selection.During streaming, InMem detects event transitions in decoder hidden states and groups frames into event blocks with compact low-resolution caches.At query time, integrated gradients estimate each block's contribution to answer predictions and guide selection under a fixed visual token budget.For multiple-choice queries, attribution differences across candidate answers favor blocks that distinguish competing hypotheses.The same model then revisits selected source frames at higher spatial resolution with denser temporal sampling to confirm or revise its preliminary prediction.InMem thus couples compact memory with de
    
[^256]: FaithProfile-Bench：面向推荐系统的LLM生成自然语言用户画像忠实度基准测试

    FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation

    [https://arxiv.org/abs/2612.28814](https://arxiv.org/abs/2612.28814)

    提出FaithProfile-Bench——一个基于证据的基准，用于评估LLM生成的推荐系统用户画像的忠实度，首次区分静态描述忠实度与动态时间忠实度，并揭示现有忠实度评估器在此任务上迁移效果不佳。

    

    自然语言用户画像用于在基于大语言模型的推荐系统中总结用户的交互历史，但其质量通常仅通过下游效用进行间接评估，而未验证画像中的声明是否得到用户历史证据的支持，或是否准确捕捉了用户兴趣的演变过程。为填补这一空白，我们提出了FaithProfile-Bench，一个基于证据的画像忠实度评估基准。该基准包含由10个大语言模型在三个公开推荐数据集上生成的1,021个画像，并附带声明级别的证据标注、二元的画像级别标签，以及一个涵盖静态错误与时间扭曲的五分类体系。此外，该基准区分了“静态描述忠实度”与“动态时间忠实度”，从而支持细粒度的评估与诊断。实验表明，现有的代表性忠实度评估器在此设定下的迁移效果较差……

    arXiv:2612.28814v1 Announce Type: cross  Abstract: Natural-language user profiles summarize interaction histories in LLM-based recommender systems, but their quality is typically assessed only indirectly through downstream utility, without verifying whether profile claims are supported by user histories or accurately capture the evolution of user interests. To address this gap, we present \textbf{FaithProfile-Bench}, an evidence-grounded benchmark for evaluating profile faithfulness. It includes 1,021 profiles generated by 10 LLMs across three public recommendation datasets, along with claim-level evidence annotations, binary profile-level labels, and a five-category taxonomy covering static errors and temporal distortions. Moreover, the benchmark distinguishes \textit{static descriptive faithfulness} from \textit{dynamic temporal faithfulness}, enabling fine-grained evaluation and diagnosis. Experiments show that representative faithfulness evaluators transfer poorly to this setting, 
    
[^257]: 轨迹间依赖性限制了局部 dLLM 修复中的答案覆盖度

    Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair

    [https://arxiv.org/abs/2612.28808](https://arxiv.org/abs/2612.28808)

    该研究发现扩散大语言模型的顺序局部修复存在轨迹间依赖性，连续修复轮次生成的答案高度相关而非探索不同的答案状态，这限制了额外修复带来的性能提升。

    

    测试时计算扩展通过在推理阶段分配更多计算来提升大语言模型的性能。对于扩散大语言模型（dLLM），顺序修复提供了一种自然的实现方式：它迭代地对低置信度的 token 进行重新掩码并重新生成，同时保留周围已完成的生成内容。然而，额外的修复轮次往往只能带来有限的性能提升。虽然近期工作研究了单个轨迹内部的推理动态，但我们的关注点是轨迹间依赖性：即连续的修复候选是否探索了不同的答案状态。我们引入了一个诊断框架，该框架结合答案层面的指标、超参数扫描和重新掩码干预来刻画这种依赖性。我们在四个 dLLM 和三个可验证任务上评估了答案两两一致率、唯一答案数量、oracle pass@k 以及纠正/回归率。我们发现顺序局部修复产生了高度……（原文摘要在此处截断）

    arXiv:2612.28808v1 Announce Type: new  Abstract: Test-time compute scaling improves large language model performance by allocating more computation during inference. For diffusion large language models (dLLMs), sequential repair offers a natural instantiation: it iteratively remasks low-confidence tokens and regenerates them while retaining the surrounding completion. However, additional repair rounds often yield limited performance gains. While recent work has studied inference dynamics within individual trajectories, our focus is inter-trajectory dependence: whether successive repair candidates explore distinct answer states. We introduce a diagnostic framework that combines answer-level metrics, hyperparameter sweeps, and remasking interventions to characterize this dependence. We assess pairwise answer agreement, unique-answer counts, oracle pass@$k$, and correction/regression rates across four dLLMs and three verifiable tasks. We find that sequential local repair produces highly c
    
[^258]: 土耳其的事实核查：对机构实践与内容的大规模计算分析

    Fact-Checking in T\"urkiye: A Large-Scale Computational Analysis of Institutional Practices and Content

    [https://arxiv.org/abs/2612.28775](https://arxiv.org/abs/2612.28775)

    本研究对土耳其事实核查生态系统进行了大规模计算分析，比较了IFCN签署机构、非签署机构与国家运营机构在核查实践和内容上的系统性差异。

    

    事实核查正日益成为一项重要的公共利益实践，然而关于事实核查机构内容与实践的系统性证据仍然有限。本研究通过比较国际事实核查网络（IFCN）签署机构、非签署机构以及国家运营的打击虚假信息中心（DMM），并以英语IFCN和/或EFCSN成员作为参照组，对土耳其事实核查生态系统进行了考察，共使用136,688条声明级别的记录（其中18,576条为土耳其语）。研究将元数据分析与全文自然语言处理相结合，包括经过人工验证的多语言声明匹配和跨语言主题建模，考察了发布模式、核查结论、声明重叠度、主题、行动者、语言、语气以及核查深度等维度，并检验了在对主题和年份进行控制后各群体间的差异是否依然存在。研究发现，两个土耳其独立核查组织的议程大体相似，但在核查结论的实践上存在差异。

    arXiv:2612.28775v1 Announce Type: new  Abstract: Fact-checking is an increasingly prominent public-interest practice, yet systematic evidence on the content and practices of fact-checkers remains limited. This study examines the Turkish fact-checking ecosystem by comparing signatories of the International Fact-Checking Network (IFCN), non-signatories, and the state-run Centre for Countering Disinformation (DMM), with English-language IFCN and/or EFCSN members as a reference group, using 136,688 claim-level records (18,576 of them Turkish). Combining metadata analysis with full-text natural language processing, including manually validated multilingual claim matching and cross-lingual topic modelling, it examines publication patterns, verdicts, claim overlap, topics, actors, language, tone, and verification depth, and whether group differences persist after accounting for topic and year. The two Turkish independent groups share broadly similar agendas but differ in their verdict practic
    
[^259]: 事后之锚：视觉语言模型中的跨模态数值锚定现象

    Anchored by an Afterthought: Cross-Modal Numerical Anchoring in VLMs

    [https://arxiv.org/abs/2612.28088](https://arxiv.org/abs/2612.28088)

    该论文揭示了视觉语言模型在回答数值问题时会被无关图像中出现的数字所“锚定”而导致答案偏移的现象（跨模态数值锚定），并通过像素遮挡实验定位了因果通道，同时提出利用锚定-遮挡对比作为校准信号来缓解该偏差。

    

    当视觉语言模型（VLM）在处理数值问题时，若同时展示一张包含数字的无关图像（即锚定图像），模型的数值答案会向该数字偏移。这一问题非常重要，因为多图像输入（如检索增强问答、多截图分析、VLM作为裁判）中经常包含无关的数值内容。我们将这一现象称为跨模态数值锚定：在六个VLM和五个数值VQA数据集上的实验表明，各模型的平均SDF（符号方向遵循率）在3%到24%之间，且当模型对基础答案的置信度越低时，该效应越强。仅遮挡锚定图像中的数字像素而保持图像其余部分不变，即可恢复未锚定的答案，从而证明数字像素是因果通道，且该效应集中在低置信度的情况下。我们提出了一种缓解方法，利用这种锚定-遮挡对比作为校准信号：在单个模型级集成阈值下……

    arXiv:2612.28088v1 Announce Type: new  Abstract: When a vision-language model (VLM) is shown an irrelevant image containing a digit (the anchor image) alongside a numeric question, the model's numeric answer shifts toward that digit. This matters because multi-image inputs (retrieval-augmented QA, multi-screenshot analysis, VLM-as-judge) routinely contain irrelevant numeric content. We call this phenomenon cross-modal numerical anchoring: across six VLMs and five numeric VQA datasets, the per-model mean SDF (signed direction-follow rate) ranges from 3% to 24%, with the effect growing stronger as the model's confidence in the base answer decreases. Masking only the digit pixels of the anchor image, leaving the rest of the image intact, recovers the non-anchored answer, isolating the digit pixels as the causal channel, with the effect concentrated at low confidence. We propose a mitigation that uses this anchored-masked contrast as a calibration signal: at a single per-model integration 
    
[^260]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^261]: 对象侧表征工程：社会表征及其在大语言模型中的功能

    Object-side Representation Engineering: Social Representations and their Function in Large Language Models

    [https://arxiv.org/abs/2612.27167](https://arxiv.org/abs/2612.27167)

    本文提出对象侧表征工程（ORepE），首次从大语言模型激活空间中提取出类人结构且实体绑定的社会表征，揭示了模型如何内部表征其交互对象并以此影响行为。

    

    大语言模型越来越多地与人类和其他AI智能体进行交互，这引发了对多智能体安全性的担忧。然而，人们对模型如何在内部表征其社会对象，以及这种表征如何塑造其行为知之甚少。我们研究了社会表征，即模型对其他实体的内部社会印象。我们提出了对象侧表征工程（ORepE），该方法在激活空间中提取线性方向，用以编码模型对给定对象的感知方式。利用ORepE，我们在三个最大达70B参数的开源模型中恢复了对170种特质（如有用性和胜任力）的社会表征。这些表征与人类对特定角色的印象相吻合，并共享一种由效价和支配性主导的类人结构。此外，这些表征具有实体绑定特性：对某一实体的干预会改变模型对该实体的感知，而基本不影响同时出现的其他实体。我们的关键发现是这些表征（原文摘要在此处截断）

    arXiv:2612.27167v1 Announce Type: new  Abstract: Large language models increasingly interact with humans and other AI agents, raising concerns for multi-agent safety. Yet little is known about how they internally represent their social counterparts and how such representations shape their behavior. We study social representations: a model's internal social impressions of other entities. We introduce object-side representation engineering (ORepE), which extracts linear directions in activation space that encode how models perceive a given object. Using ORepE, we recover social representations of 170 traits such as helpfulness and competence in three open models up to 70B parameters. These representations match human impressions of specific characters and share a human-like structure led by valence and dominance. They are also entity-bound: intervening on one entity changes how the model perceives that entity while leaving co-present others largely untouched. Our key finding is that thes
    
[^262]: Skydive Duo：桥接而非吞并——面向冻结语言模型多模态与全双工语音的可微分潜在框架

    Skydive Duo: Bridge, Don't Swallow -- A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech

    [https://arxiv.org/abs/2612.27098](https://arxiv.org/abs/2612.27098)

    提出Skydive Duo，一种可微分潜在框架，通过逐层低秩加性投影将完全冻结的LLM与轻量语音塔耦合，在不损害推理能力的前提下实现多模态桥接，并支持边听边说的全双工语音交互。

    

    arXiv:2612.27098v1 公告类型：新论文 摘要：模态间的桥接至关重要，它决定了大型语言模型（LLM）如何在不牺牲后训练智能的前提下，对连续的感官流进行感知、推理与响应。然而当前主流设计存在缺陷：要么通过暴力对齐迫使LLM“吞并”原始token，从而损害其推理能力；要么通过离散文本框架将冻结模型串联起来，这会剥离副语言线索、切断梯度传播，并强制要求轮次等待。基于两个关键观察——冻结的线性层能够反向传播精确的输入激活梯度，且并发的聆听与说话在各自独立的因果历史中共享同一语言-声学先验——我们提出了Skydive Duo，一个可微分的潜在框架。Skydive Duo通过逐层低秩加性投影，将100%冻结的LLM与一个轻量级语音塔耦合起来，并在四个状态隔离的同步流上复用同一个冻结LLM与共享语音塔，这些流基于自然的双轨对话进行训练。

    arXiv:2612.27098v1 Announce Type: new  Abstract: Bridging modalities matters. It determines how a large language model (LLM) perceives, reasons over, and acts upon continuous sensory streams without sacrificing post-trained intelligence. Yet prevailing designs either force the LLM to swallow raw tokens via brute-force alignment that degrades reasoning, or chain frozen models through discrete text harnesses that strip paralinguistic cues, sever gradients, and enforce turn-by-turn waiting. Observing that frozen linear layers backpropagate exact input-activation gradients while concurrent listening and speaking share one linguistic-acoustic prior across separate causal histories, we introduce Skydive Duo, a differentiable latent harness. Skydive Duo couples a 100% frozen LLM with a lightweight speech tower via layer-wise low-rank additive projections, and reuses that single frozen LLM and shared speech tower across four state-isolated lockstep streams trained on natural two-track dialogue
    
[^263]: 玩具挑战：视觉智能体对基本动作能力的掌握程度如何？

    Toy Challenge: How Well Have Visual Agents Mastered Basic Action Abilities?

    [https://arxiv.org/abs/2612.26079](https://arxiv.org/abs/2612.26079)

    该论文提出“玩具挑战”基准，通过107个源自真实儿童玩具、纯视觉反馈且无文本提示的交互任务，将基本动作能力分为感知、控制、探索和归纳四个层级进行诊断，揭示前沿AI模型在幼儿都能掌握的基本物理交互上仍存在显著短板。

    

    前沿AI智能体如今在竞赛数学、编程和静态视觉推理方面已表现出色。然而，在人类幼儿时期即可掌握的最简单的物理交互上，它们仍然表现不佳。现有基准测试要么只测试不含操作的被动感知，要么将基本动作与领域知识、长程规划和机器人实体形态纠缠在一起，导致基本动作能力在很大程度上未能得到诊断。基于幼儿游戏，我们将信息使用——识别可见属性（L1：感知）和执行精确动作（L2：控制）——与信息获取——揭示隐藏状态（L3：探索）和从反馈中推断可复用规则（L4：归纳）——分离开来。我们通过“玩具挑战”将这一分类体系具体化，该基准包含107个源自真实儿童玩具的交互任务，在纯视觉反馈下进行，不含任何文本状态或奖励提示。我们对10个前沿模型在22种推理配置下进行了评估。

    arXiv:2612.26079v1 Announce Type: new  Abstract: Frontier AI agents now excel in competition math, coding, and static visual reasoning. However, on the simplest physical interactions humans master in early childhood, they still struggle dramatically. Existing benchmarks either test passive perception without manipulation or entangle basic actions with domain knowledge, long-horizon planning, and robot embodiments, leaving basic action abilities largely undiagnosed. Grounded in early-childhood play, we separate Information Use -- recognizing visible properties (L1: Perception) and executing precise movements (L2: Control) -- from Information Acquisition -- uncovering hidden states (L3: Exploration) and inferring reusable rules from feedback (L4: Induction). We operationalize this taxonomy in Toy Challenge, 107 interactive tasks derived from real children's toys under pure visual feedback with zero textual state or reward hints. Evaluating 10 frontier models across 22 reasoning configura
    
[^264]: 感知优先还是语言优先？视觉接地语言学习的样本复杂度理论

    Perception First or Language First? A Sample-Complexity Theory of Visually Grounded Language Learning

    [https://arxiv.org/abs/2612.25935](https://arxiv.org/abs/2612.25935)

    本文提出样本复杂度理论，通过“场景嵌套组件”的简化模型证明：人类“先感知后接地语言”与大模型“先语言后接地视觉”的学习顺序差异，是造成多模态大模型擅长抽象任务却缺乏幼儿基本感知能力这一莫拉维克悖论的关键原因。

    

    人类在入学后才学习的抽象任务，大型多模态模型往往能处理得很好，然而这些模型却经常误解两岁以下儿童就能理解的事物，例如被遮挡的物体并不会消失这一事实。这是莫拉维克悖论的现代表现。有趣的是，人类与许多此类模型的学习路径也恰好相反：儿童首先仅凭图像学习“看”，然后在学龄前阶段通过将听到的词语与看到的物体进行匹配来完成语言接地；而许多大型模型则是将阅读了海量文本的语言模型与通过图文对学习视觉的视觉编码器连接起来。那么，通过接地来学习视觉是否足以产生这一悖论？我们用一个简化模型来回答这一问题：在该模型中，场景由嵌套的组件构成，描述只命名其中一个层级的组件，而文本则描述这些组件如何组合……

    arXiv:2612.25935v1 Announce Type: cross  Abstract: Abstract tasks that humans learn after starting school are often handled well by large multimodal models, yet these models frequently misunderstand things children grasp before age two, such as the fact that obscured objects do not disappear. This is a modern version of Moravec's paradox. Interestingly, the learning paths of humans and many such models are also exactly opposite. Children first learn to see from images alone and then spend the preschool years on grounding by matching heard words with seen objects. Many large models, on the other hand, connect language models that have read vast amounts of text to vision encoders that learn to see through image-text pairs. So, is learning to see through grounding sufficient to generate this paradox? We answer this with a simplified model where scenes are composed of nested components, captions name only one level of components, and text describes how these components are combined. Learne
    
[^265]: 成本感知的大语言模型选择：何时可以信任校准优胜者？

    Cost-aware selection of large language models: when can a calibration winner be trusted?

    [https://arxiv.org/abs/2612.25933](https://arxiv.org/abs/2612.25933)

    该论文提出并预注册了一种成本感知的大语言模型选型决策程序——事先设定准确性与成本的兑换率、在共同校准问题上测量候选模型并按成本调整效用选择、测试前冻结决策——结果显示当候选模型价值差异明显时该程序能可靠选出最优者，而在价值接近打平时损失有限（最多2.4个效用点）。

    

    构建基于大语言模型（LLM）智能系统的团队必须选择部署哪个模型，而候选模型之间的价格差异很大。我们评估了一种用于此选择的决策程序：明确设定准确性与成本之间的兑换比率，在相同的校准问题上测量每个候选模型，按成本调整后的效用进行选择，并在测试之前冻结该选择。该程序在三组共十一个问答任务上进行了评估，各组包含五到十个候选模型；其中最后一组由来自七个提供商的十个模型在三个长输入任务上各运行三次构成，并在数据收集前进行了预注册。当某个候选模型明显具有更优的价值时，该程序能够找到它：在五个任务中，被冻结的选择取得了最高的测试效用；在FinQA任务上，它在全部三次运行中都选中了最佳候选模型，比三个预定义默认选项中的最佳者高出5.5到7.6个效用点。而当候选模型几乎不相上下时，该选择相对于（对比对象）最多损失2.4个效用点。

    arXiv:2612.25933v1 Announce Type: cross  Abstract: Teams building intelligent systems on large language models (LLMs) must choose which model to deploy, and candidate prices differ widely. We evaluate a decision procedure for this choice: state an explicit exchange rate between accuracy and cost, measure every candidate on the same calibration questions, choose by cost-adjusted utility, and freeze the choice before testing. It was evaluated on eleven question-answering tasks in three groups with five to ten candidates; the last group, ten models from seven providers on three long-input tasks with three runs each, was registered before data collection. When one candidate offered clearly better value, the procedure found it: in five tasks the frozen choice had the highest test utility, and on FinQA it chose the best candidate in all three runs, 5.5 to 7.6 utility points above the best of three predefined defaults. When candidates were nearly tied, the choice lost up to 2.4 points against
    
[^266]: 解决任务还是构建意大利面条式代码库？SpaghettiCodeBench：超越任务完成的代码库可维护性基准测试

    Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion

    [https://arxiv.org/abs/2612.25624](https://arxiv.org/abs/2612.25624)

    提出 SpaghettiCodeBench 两阶段基准测试，将从零构建代码库与独立维护任务解耦，通过维护成功率（Future Pass@20）和 token 成本（Token Tax）衡量下游可维护性，发现各模型构建的代码库可维护性显著低于干净的参考代码库。

    

    编码智能体所构建的代码库日益成为未来工作的起点，然而现有的基准测试通常仅以通过即时测试来评分。这忽视了冗长、重复或相互纠缠的“意大利面条式”代码，直到后来的维护者必须理解或扩展这些代码时问题才会暴露。为了直接衡量下游可维护性，我们提出了 SpaghettiCodeBench，这是一个两阶段基准测试，将从零开始的代码库构建与独立的维护任务解耦。在 30 个任务族上，构建者根据累积的需求构建代码库，随后独立的维护者在固定的 20 轮交互预算下，分别在构建的代码库和干净的参考代码库上解决未来的维护任务。我们主要通过维护成功率（Future Pass@20）和相对于参考代码库的 token 成本（Token Tax）来评估可维护性。在 10 个构建者模型中，Future Pass@20 的范围从 50.3% 到 74.7%，低于参考代码库的 93.3%，且成功的编辑需要……（摘要在此处截断）

    arXiv:2612.25624v1 Announce Type: cross  Abstract: Coding agents increasingly build repositories whose code becomes the starting point for future work, yet benchmarks usually score only passing immediate tests. This overlooks verbose, duplicated, or tangled spaghetti code until a later maintainer must understand or extend it. To measure downstream maintainability directly, we present SpaghettiCodeBench, a two-stage benchmark that decouples from-zero repository construction from independent maintenance. Across 30 task families, builders construct repositories over cumulative requirements, and independent maintainers then solve future maintenance tasks under a fixed 20-turn budget on each repository and a clean reference. We evaluate maintainability primarily through maintenance success (Future Pass@20) and token cost relative to the reference (Token Tax). Across 10 builder models, Future Pass@20 ranges from 50.3\% to 74.7\%, below the 93.3\% reference rate, and successful edits require 
    
[^267]: 跨文档上下文感知的高效概念级表示学习

    Efficient Concept-Level Representation Learning with Cross-Document Context Awareness

    [https://arxiv.org/abs/2612.24781](https://arxiv.org/abs/2612.24781)

    该论文提出跨文档概念表示学习框架XC，通过概念压缩、语义上下文扩展和关系增强三个渐进阶段，将近线性计算成本与跨文档信息交互相结合，实现高效的概念级表示学习。

    

    令牌级计算和自注意力机制的二次方开销限制了传统语言模型上下文建模的范围。概念级模型通过语义压缩大幅降低了编码成本，然而现有方法大多聚焦于文档内部建模，将这些计算节省重新导向更广泛信息交互的潜力尚未得到充分探索。受此缺口启发，我们提出了XC——一个跨文档概念表示学习框架，包含三个渐进式阶段：概念压缩、语义上下文扩展和关系增强。XC通过交叉注意力机制与自适应门控整合全局语义原型和局部语义邻域，并辅以近线性的检索策略。当可获取已观测的关系时，关系增强的表示可进一步指导语义上下文的构建。在涵盖四种类型的五个数据集上进行的实验……

    arXiv:2612.24781v1 Announce Type: cross  Abstract: Token-level computation and the quadratic cost of self-attention constrain the scope of contextual modeling in conventional language models. Concept-level models substantially reduce encoding costs through semantic compression, yet existing approaches largely focus on intra-document modeling, leaving the potential to redirect these computational savings toward broader information interaction underexplored. Motivated by this gap, we propose XC, a cross-document concept representation learning framework comprising three progressive stages: concept compression, semantic context expansion, and relational enhancement. XC integrates global semantic prototypes and local semantic neighborhoods through cross-attention and adaptive gating, supported by near-linear retrieval strategies. When observed relations are available, relation-enhanced representations further guide semantic context construction. Experiments on five datasets across four typ
    
[^268]: 门控MLP是一种秩-1专家的混合专家模型

    A Gated MLP Is a Mixture of Rank-1 Experts

    [https://arxiv.org/abs/2612.23584](https://arxiv.org/abs/2612.23584)

    论文证明了门控MLP在功能上等价于由秩-1专家构成的MoE层（反之亦然），因此两者的区别本质上是专家表达能力与门控稀疏程度之间的设计权衡问题。

    

    我们证明了门控MLP和专家混合层——现代AI模型的两个标准组件——之间的联系比人们通常认为的更为紧密。事实上，门控MLP是MoE层的一种特殊情况。准确地说，隐藏宽度为 $m$ 的门控MLP在功能上等价于一个拥有 $m$ 个秩-1专家的MoE，其路由器使用与门控MLP相同的门控函数。这种等价性对任何激活函数以及top-$k$路由均成立。反过来，一个由门控MLP作为专家的MoE也可以通过一个单一的宽门控MLP和一个路由器来计算。因此，在实践中，门控MLP与MoE层之间的差异本质上是一个设计问题：即如何设定每个专家的表达能力，以及门控函数应具有多大的稀疏性。

    arXiv:2612.23584v1 Announce Type: cross  Abstract: We show that gated MLPs and mixture-of-experts (MoE) layers, two standard components of modern AI models, are more closely related than commonly recognized. In fact, a gated MLP is a special case of an MoE layer. To be precise, a gated MLP of hidden width $m$ is functionally equivalent to an MoE with $m$ rank-$1$ experts whose router uses the same gating function as the gated MLP. This equivalence holds for any activation function and with top-$k$ routing. Conversely, an MoE whose experts are gated MLPs can be computed with a single wide gated MLP and a router. In practice, the difference between gated MLPs and MoE layers is therefore a matter of design: how expressive to make each expert and how sparse to make the gating function.
    
[^269]: AtomHarness：面向高效智能体机器人的原子级驾驭框架

    AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots

    [https://arxiv.org/abs/2612.22959](https://arxiv.org/abs/2612.22959)

    论文发现原子动作的执行只需精确控制而无需推理，据此提出AtomHarness框架，让LLM仅负责任务级规划、原子动作交由解析基元与VLA各展所长来执行，从而摆脱逐步调用LLM的开销，实现更高效且鲁棒的智能体机器人。

    

    智能体机器人在机器人操作领域迅速获得关注。LLM智能体通过工具感知场景，并使用解析基元控制机械臂，通常还以冻结的视觉-语言-动作模型（VLA）作为其中一种基元。这类系统在端到端策略表现不佳的场景中具有鲁棒性。然而，这种鲁棒性来自于在每一步都调用LLM，这使得系统成本高昂且运行缓慢。我们提出一个问题：是否真的每一步都需要LLM？为回答这一问题，我们将任务分解为原子动作，即具有单一可验证效果的短动作。我们发现执行一个原子动作需要的是精确控制而非推理，并且解析基元与VLA在不同类型的原子动作上各有优势。基于这一发现，我们提出了AtomHarness，一种围绕原子动作而非逐步LLM调用构建的智能体机器人。LLM规划器将指令翻译成任务级计划，每个原子动作由解析基元执行……

    arXiv:2612.22959v1 Announce Type: cross  Abstract: Agentic robots have rapidly gained traction in robot manipulation. An LLM agent perceives the scene through tools and controls the arm with analytic primitives, often with a frozen vision-language-action model (VLA) as one more primitive. Such systems are robust where end-to-end policies are not. However, this robustness comes from calling the LLM at every step, which makes them expensive and slow. We ask whether the LLM is actually needed at every step. To answer this, we split a task into atomic actions (atoms), short motions with one checkable effect. We find that executing an atom requires precise control rather than reasoning, and that analytic primitives and the VLA have different strengths across atom types. Based on this finding, we propose AtomHarness, an agentic robot organized around atoms instead of per-step LLM calls. An LLM planner translates the instruction into a task-level plan, each atom is executed by an analytic pri
    
[^270]: 零代码预训练先验下子结构逻辑的神经可学习性与验证器信息效率

    Neural Learnability and Verifier Information Efficiency of Substructural Logic Under Zero-Code Pretraining Priors

    [https://arxiv.org/abs/2612.22881](https://arxiv.org/abs/2612.22881)

    该论文构建了可一对一编译到结构化Python、仿射Rust和线性Stim的同构ResourceFlowDAG基准与四路形式验证器，在控制分词因素后揭示了3.9倍的子结构冗长税（仿射Rust所需token远多于Stim并导致全部生成截断失败），表明变换器模型并未真正习得结构、仿射、线性等子逻辑不变量。

    

    变换器语言模型是否真正习得了子结构不变量——即无限制的结构性使用、仿射的“至多使用一次”所有权、以及线性的“恰好使用一次”量子资源守恒——这一问题通常因预训练暴露不均衡与基准测试非同构而难以厘清。我们将规范的稳定子有向无环图一对一地编译为结构化Python、仿射“仅移动”Rust（2024版）以及线性Stim量子纠错码（严格在经典Stim稳定子模拟器而非物理量子硬件上评估），并配以四路形式验证器和反事实反捷径测试套件，在TPU v5e上对零代码、仅数学和代码预训练的1B DataDecide模型进行测试。在控制分词与解码上限后，研究暴露出3.9倍的子结构冗长税：仿射Rust平均需要736.1个估计ID token，而Stim仅需187.3个，导致1,500/1,500次失败的Rust生成全部在512-（token上限处被截断，原文摘要在此处中断）。

    arXiv:2612.22881v1 Announce Type: cross  Abstract: Whether transformer language models genuinely acquire substructural invariants -- unrestricted structural use, affine use-at-most-once ownership, and linear use-exactly-once quantum resource conservation -- is typically confounded by uneven pretraining exposure and non-isomorphic benchmarks. We compile canonical stabilizer directed acyclic graphs (ResourceFlowDAG) one-to-one into Structural Python, Affine Move-Only Rust (edition 2024), and Linear Stim QEC (evaluated strictly under the classical Stim stabilizer simulator rather than physical quantum hardware), paired with four-way formal verifiers and counterfactual anti-shortcut suites across zero-code, math-only, and code-pretrained 1B DataDecide models on TPU v5e. Controlling for tokenization and decode caps exposes a 3.9x substructural verbosity tax: affine Rust averages 736.1 estimated ID tokens versus 187.3 for Stim, causing 1,500/1,500 failed Rust rollouts to truncate at the 512-
    
[^271]: 面向LLM智能体的主动工具发现与检索：从相关性到执行

    ActiveTool Discovery and Retrieval for LLM Agents: From Relevance toExecution

    [https://arxiv.org/abs/2612.22756](https://arxiv.org/abs/2612.22756)

    该论文提出基于执行的能力获取框架EGCA及其实现ToolDerive，通过从目标反向推理来驱动LLM智能体的主动工具发现，并揭示了LLM在面对未满足先决条件时极少（不超过20%）自主选择前沿能力的“先决条件暴露-选择差距”问题。

    

    LLM智能体需要在大型目录（如Model Context Protocol (MCP)服务器和Agent Skills）中发现工具，其中执行所需的能力在语义上可能与任务描述相距甚远。我们将主动工具发现研究为一个获取控制问题，将“寻求哪种能力”（目标选择）与“如何表达检索查询”（查询渲染）分离开来。我们识别出“先决条件暴露-选择差距”（Prerequisite Exposure-Selection Gap）：当向LLM展示推断出的未满足先决条件前沿时，在所评估的各模型系列和推理努力设置下，拥有自主决定权的LLM在最多20%的决策中会选择前沿能力。在主要策略比较中，明确指令可将该比率提升至77%。我们提出了“基于执行的能力获取”（Execution-Grounded Capability Acquisition, EGCA）框架，其中不断演化的执行依赖关系决定智能体下一步寻求哪种能力。ToolDerive通过从目标反向推理来实现EGCA，在类型化执行……

    arXiv:2612.22756v1 Announce Type: new  Abstract: LLM agents discover tools in large catalogs such as Model Context Protocol (MCP) servers and Agent Skills, where the capabilities needed for execution may be semantically distant from the task description. We study active tool discovery as an acquisition-control problem, separating which capability to seek (target selection) from how to express the retrieval query (query rendering). We identify the Prerequisite Exposure-Selection Gap: when shown the inferred frontier of unmet prerequisites, LLMs given discretion select an on-frontier capability in at most 20% of decisions across the evaluated model families and reasoning-effort settings. Explicit instruction raises this rate to 77% in the main policy comparison. We formulate Execution-Grounded Capability Acquisition (EGCA), in which evolving execution dependencies determine which capability an agent seeks next. ToolDerive implements EGCA by reasoning backward from the goal when typed exe
    
[^272]: 记忆的第二意见：面向长期对话智能体的无标签错误分层与选择性修复

    A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents

    [https://arxiv.org/abs/2612.21999](https://arxiv.org/abs/2612.21999)

    提出DGMA方法，通过比较多种具有不同失败模式的无标签记忆读取结果之间的一致性来分层错误，并仅对存在分歧的答案进行验证式拯救、仲裁或重试，无需训练或修改记忆即可显著识别并修复长期对话智能体的记忆错误。

    

    长期对话智能体通过单次“检索-生成”过程从外部记忆中回答问题，而这一过程可能会悄无声息地失败。在LoCoMo数据集上，一个与全上下文方法准确率相当的结构化记忆基线，仍有超过四分之一的问题回答错误，而常见的内省信号无法区分错误回答与正确回答。我们提出了DGMA（去相关门控记忆访问，Decorrelation-Gated Memory Access），一个建立在简单准则之上的选择性修复层：只有当无标签检查的结果在正确与错误回答之间存在差异时，该检查才具有信息价值。DGMA通过结构化事实、对话窗口和完整会话这三种具有不同失败模式的表示方式来读取同一个冻结的记忆库。两种去相关程度最高的读取结果之间的一致性，能够将LoCoMo的错误率从一致时的14.5%分层至联合失败时的70.9%。DGMA锁定双方一致的答案，并对其余答案应用经过验证的拯救、仲裁或重试机制，全程无需训练或写入记忆。在没有标签信息的情况下（原文在此处截断）……

    arXiv:2612.21999v1 Announce Type: cross  Abstract: Long-term conversational agents answer from external memory through a single retrieve-and-generate pass that can fail silently. On LoCoMo, a structured-memory baseline matching full-context accuracy still answers over a quarter of questions incorrectly, while common introspective signals do not distinguish errors from successes. We present DGMA, Decorrelation-Gated Memory Access, a selective repair layer built on a simple criterion: a label-free check is informative only when its outcome differs between right and wrong answers. DGMA reads one frozen store through structured facts, dialogue windows, and whole sessions, representations with different failure modes. Agreement between the two most decorrelated readings stratifies LoCoMo error from 14.5% under agreement to 70.9% under joint failure. DGMA locks agreed answers and applies verified rescue, arbitration, or retry to the rest, without training or memory writes. Without label-info
    
[^273]: 重新思考循环Transformer的深度：机制、能力与计算权衡

    Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs

    [https://arxiv.org/abs/2612.21644](https://arxiv.org/abs/2612.21644)

    本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。

    

    不同输入进行预测所需的计算量可能相差很大，然而传统Transformer对每个token都经过相同数量的层进行处理。循环Transformer可以通过将共享的层块反复应用于不断演化的表示来改变其计算深度。本文梳理了循环Transformer的发展脉络——从机器翻译中关于权重共享和自适应计算的早期工作，到近来通过在推理时增加深度来提升推理能力的尝试。模型在什么条件下能够通过比训练时更多次地运行同一个层块来解决更难的问题？我们通过考察架构与训练如何塑造模型保留和复用中间结果的能力来探讨这一问题。在语言、视觉、多模态推理和具身控制等领域，我们比较了模型如何利用这些中间结果来检索相关事实、优化空间预测……

    arXiv:2612.21644v1 Announce Type: new  Abstract: The amount of computation needed to make a prediction can vary considerably across inputs, yet a conventional Transformer processes every token through the same number of layers. A looped Transformer can vary its computational depth by repeatedly applying a shared block of layers to an evolving representation. This paper traces the development of looped Transformers from early work on weight sharing and adaptive computation in machine translation to recent efforts to improve reasoning by increasing depth at inference time. Under what conditions can a model solve harder problems by running the same block more times than it did during training? We approach this question by examining how architecture and training shape the model's ability to retain and reuse intermediate results. Across language, vision, multimodal reasoning, and embodied control, we compare how models use these results to retrieve related facts, refine spatial predictions,
    
[^274]: 词元骨干网络能否读取固定的情感特征？

    Can Token Backbones Read Fixed Affective Features?

    [https://arxiv.org/abs/2612.20841](https://arxiv.org/abs/2612.20841)

    提出TEAL词元化证据对齐接口，系统研究在缺乏原生感知栈时，预训练词元骨干网络读取固定情感特征时究竟是在进行真正的多模态理解还是仅仅解读非原生的稠密证据编码。

    

    arXiv:2612.20841v1 公告类型：交叉 摘要：许多情感计算基准提供了由上游生成的固定文本、声学和视觉特征向量，随后对这些已发布坐标的下游读取器进行比较。这改变了大型多模态模型（LMMs）实验中的问题：在缺乏原生感知栈的情况下，预训练的词元骨干网络是在进行真正的多模态理解，还是仅仅在读取一种非原生的稠密证据编码？我们将这种研究机制表述为一个外部稠密证据接口问题，并使用坐标原生的特征空间读取器来标记无需词元转换的监督式读取。在IEMOCAP和CMU-MOSEI数据集上，我们以直接的特征到词元投影作为基线，并测试性能如何随词元统计兼容性、证据槽带宽、缺失证据语义、读取器路由以及数据集证据结构的变化而变化。我们用TEAL（Tokenized Evidence Alignment，词元化证据对齐）来实例化这一观点，这是一族类型化的证据-词元接口，具有原……

    arXiv:2612.20841v1 Announce Type: cross  Abstract: Many affective-computing benchmarks provide fixed text, acoustic, and visual feature vectors produced upstream, then compare downstream readers of those released coordinates. This changes the question in experiments with large multimodal models (LMMs): without the native perception stack, is a pretrained token backbone doing multimodal understanding, or is it reading a non-native dense evidence code? We formulate this regime as an external dense evidence interface problem and use coordinate-native feature-space readers to mark supervised reading without token translation. On IEMOCAP and CMU-MOSEI, we use direct feature-to-token projection as a baseline and test how performance varies with token-statistic compatibility, evidence-slot bandwidth, missing-evidence semantics, reader routing, and dataset evidence structure. We instantiate this view with TEAL (Tokenized Evidence Alignment), a family of typed evidence-token interfaces with nat
    
[^275]: 迈向编辑自适应的大语言模型：学习使用编辑后的知识进行多跳推理

    Towards Edit-Adapted LLMs: Learning to Use Edited Knowledge for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.20468](https://arxiv.org/abs/2612.20468)

    提出了编辑自适应训练方法，通过一次训练学习可跨知识更新复用的自适应参数，使大语言模型能够有效利用编辑后的知识进行多跳推理，在MQuAKE基准上显著提升多跳准确率（如Qwen2.5-1.5B + ROME从9.67%提升至53.24%），且能泛化到未见过的关系组合和不同来源的知识更新。

    

    知识编辑通过局部参数修改将新知识写入语言模型，但直接编辑的成功并不能保证模型能够在相关的多跳问题中有效使用这些知识。我们提出了编辑自适应训练，该方法仅需一次训练即可学习到可跨后续知识更新复用的自适应参数。在训练过程中，我们临时应用不同的参数编辑，并在依赖于当前更新的多跳问题上对编辑后的模型进行监督训练。我们在源自Wikidata的多跳训练集上进行训练，并在完整的MQuAKE-CF-3k-v2基准上评估了两个基础模型与六种参数编辑器的组合。编辑自适应训练在全部12种组合中均提升了多跳准确率；以Qwen2.5-1.5B + ROME为例，准确率从9.67%提升至53.24%，同时保持了直接编辑的成功率。所学到的能力还能迁移到未见过的关系组合以及来自不同来源的知识更新。

    arXiv:2612.20468v1 Announce Type: new  Abstract: Knowledge editing writes new knowledge into a language model through local parameter modifications, but direct-edit success does not guarantee that the model can use this knowledge in dependent multi-hop questions. We propose Edit-Adaptation Training, which uses a single training run to learn adaptation parameters reusable across subsequent knowledge updates. During training, we temporarily apply different parameter edits and supervise the edited model on multi-hop questions that depend on the current updates. We train on the Wikidata-derived Multihop Trainset and evaluate two base models with six parameter editors on the full MQuAKE-CF-3k-v2 benchmark. Edit-Adaptation Training improves Multi-hop Accuracy in all 12 combinations; for Qwen2.5-1.5B + ROME, it increases accuracy from 9.67% to 53.24% while preserving Direct Edit. The learned ability also transfers to unseen relation combinations and knowledge updates from different sources wh
    
[^276]: BHASHAVEDA：跨语言文化知识与情境理解基准测试

    BHASHAVEDA: Benchmarking Cultural Knowledge and Contextual Understanding Across Languages

    [https://arxiv.org/abs/2612.20240](https://arxiv.org/abs/2612.20240)

    该论文提出了BHASHAVEDA多语言文化推理评估平台，包含1,782个人工精选场景和21,384个问答对，覆盖英语、印地语、孟加拉语、阿萨姆语及混合语言变体，用于评估大模型能否超越文化知识记忆、做出有证据支持且尊重社区文化敏感性的推理。

    

    大型语言模型和视觉语言模型正日益被部署在文化多样的环境中，但它们解读细粒度地区性习俗的能力仍然有限且不均衡。我们提出了BHASHAVEDA，这是一个跨越多语言视角和文化遗产的推理评估平台，用于评估模型能否超越单纯的文化知识记忆，产生有证据支持、对社区敏感的推理。BHASHAVEDA包含1,782个人工精选的场景以及21,384个特定语言的问题-答案对实例，这些内容源自视频、转录文本、地区网站、参考页面和文化文章，涵盖英语、印地语、孟加拉语、阿萨姆语、印地-英语混合语以及受乌尔都语影响的印地语。每个场景配有三个互补的问题，这些问题汇聚于同一文化解读，同时考察情境识别能力和特定文化元素的重要性。第四个问题则采用人工方式……（摘要内容在此处被截断）

    arXiv:2612.20240v1 Announce Type: new  Abstract: Large language models and vision-language models are increasingly deployed across culturally diverse settings, yet their ability to interpret fine-grained regional practices remains limited and uneven. We introduce BHASHAVEDA, a platform for assessment of reasoning across multilingual perspectives and cultural heritage, for evaluating whether models can move beyond cultural recall to produce evidence-supported, community-sensitive reasoning. BHASHAVEDA contains 1,782 human-curated scenarios and 21,384 language-specific instances of question-answer pairs drawn from videos, transcripts, regional websites, reference pages, and cultural articles spanning English, Hindi, Bengali, Assamese, mixed Hindi-English, and Urdu-influenced Hindi. Each scenario is paired with three complementary questions that converge on the same cultural interpretation while probing context recognition and the significance of specific cultural elements. A fourth manua
    
[^277]: DSparse：一种采用块共享稀疏注意力的块扩散草稿器

    DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention

    [https://arxiv.org/abs/2612.19852](https://arxiv.org/abs/2612.19852)

    DSparse提出一种块共享稀疏注意力的块扩散草稿器，通过索引器利用预测位置的注意力权重为整个草稿块动态选出一组共享的历史块，并在位置间复用键值，从而在保持与完整注意力相当的连续预测准确率的同时，大幅降低了草稿生成时的历史读取开销。

    

    块扩散草稿器可以并行提出多个词元，但随着上下文的增长，每次草稿生成时读取完整历史信息变得代价高昂。动态稀疏注意力可以减少这些读取，然而为每个草稿位置独立检索历史会重复搜索，并限制了位置之间的键值复用。我们发现，各个草稿位置可以共享一组动态选择的历史词元，并做出与完整注意力几乎同样多的连续正确预测。我们提出了DSparse，一种具有块共享稀疏注意力的块扩散草稿器。对于每一层和每个键值头，我们训练一个索引器，利用草稿块预测位置的注意力权重，为整个草稿块选择一组历史块。在推理时，索引器利用本轮开始时即可获得的特征跨层批量进行检索，注意力核心在位置之间复用所选的键和值。

    arXiv:2612.19852v1 Announce Type: new  Abstract: Block diffusion drafters propose several tokens in parallel, but reading the full history on every draft pass becomes expensive as the context grows. Dynamic sparse attention can reduce these reads, yet retrieving history independently for each draft position repeats the search and limits key-value reuse across positions. We find that draft positions can share a dynamically selected set of history tokens and make nearly as many consecutive correct predictions as with full attention. We introduce DSparse, a block diffusion drafter with block-shared sparse attention. For each layer and key-value head, we train an indexer to select one set of history blocks for the entire draft block using the attention weights of its prediction positions. At inference time, the indexer uses features available at the start of the round to batch retrieval across layers, and the attention kernel reuses the selected keys and values across positions. Across thr
    
[^278]: MinCPSD：基于最小对比在线策略自蒸馏将黑盒模型蒸馏进思考模型

    MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.17933](https://arxiv.org/abs/2612.17933)

    MinCPSD将黑盒教师转变为轨迹级诊断者，通过让学生教师阅读学生失败的推理链、定位推理出错点并给出简短且不泄露答案的指导，再以经安慰剂笔记校准的冻结学生副本作为自教师进行最小对比在线策略自蒸馏，从而把黑盒推理模型蒸馏进会思考的学生模型中。

    

    最强的推理模型以黑盒形式提供服务，既不暴露词元概率，也不暴露其思维链，因此对它们进行蒸馏通常意味着在学生模型自己并未生成的文本上进行微调。对于一个已经逐步思考的学生模型，离策略模仿会破坏其推理过程，而在线策略自蒸馏（OPSD）则以一个距离学生自身失败尝试较远的完整解答为条件。我们提出MinCPSD，它将黑盒教师转变为轨迹层面的诊断者。教师通过阅读学生失败的推理链，定位推理脱轨之处（对于计算错误，定位最早出错的步骤；对于方法错误，定位最早陷入死胡同方法的关键决策），并撰写几句不泄露答案的指导。一个以该指导为条件的学生模型冻结副本——通过与同一问题的安慰剂笔记进行校准以剥离由提示引起的偏移——作为……（摘要原文在此处截断）

    arXiv:2612.17933v1 Announce Type: cross  Abstract: The strongest reasoning models are served as black boxes that expose neither token probabilities nor their chains of thought, so distilling them usually means fine-tuning a student on text it did not generate. For a student that already thinks step by step, off-policy imitation disrupts its reasoning process, whereas on-policy self-distillation (OPSD) conditions on a full solution that lies far from the student's own failed attempt. We propose MinCPSD, which turns the black-box teacher into a trajectory-level diagnostician. Reading a failed student chain, the teacher locates where reasoning derails (the earliest wrong step for a calculation error, or the earliest commitment to a dead-end approach for an approach error) and writes a few sentences of non-spoiling guidance. A frozen copy of the student conditioned on this guidance, calibrated against a same-problem placebo note to strip prompt-induced shifts, serves as the self-teacher on
    
[^279]: 基于框架的嵌入空间的语义结构

    The Semantic Structure of Frame-Based Embedding Spaces

    [https://arxiv.org/abs/2612.17773](https://arxiv.org/abs/2612.17773)

    本研究提出仅基于词-框架共现构建词汇表示的新方法，其与相似性判断高度一致并在基准测试中超越SGNS，同时揭示了全局框架凝聚与局部功能相似性两个层次的语义组织结构。

    

    分布式语义模型通常通过与其他词汇项的共现来表示词汇意义。在本研究中，我们探索了基于语义框架的分布式上下文的另一种定义，仅从词-框架共现中构建词汇表示。我们使用基于计数和预测型两种表示方法，研究了由此产生的语义空间的语言和几何特性。在WordSim-353上的评估显示，这些表示与相似性判断的一致性强于相关性判断，且基于计数的表示在所有评估基准上都优于SGNS。进一步的分析揭示了两个层次的全局组织：共享主导框架的词汇项表现出显著的凝聚性，而层次聚类则揭示了更广泛的概念分组。相比之下，单个框架组内的局部组织似乎反映了更细粒度的功能相似性。

    arXiv:2612.17773v1 Announce Type: new  Abstract: Distributional semantic models typically represent lexical meaning through co-occurrence with other lexical items. In this study, we explore an alternative definition of distributional context based on semantic frames, constructing lexical representations solely from word-frame co-occurrences. Using both count-based and predictive representations, we investigate the linguistic and geometric properties of the resulting semantic spaces. Evaluation on WordSim-353 reveals stronger alignment with similarity than relatedness judgements, with count-based representations outperforming SGNS across all evaluated benchmarks. Further analyses reveal two levels of global organisation: lexical items sharing dominant frames exhibit significant co- hesion, while hierarchical clustering reveals broader conceptual groupings. Local organisation within individual frame groups, in contrast, appears to reflect finer-grained functional similarities. These find
    
[^280]: EfficientJev：基于二进制平衡排列的无数据类型化决策加速

    EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations

    [https://arxiv.org/abs/2612.17597](https://arxiv.org/abs/2612.17597)

    EfficientJev是一个无需数据、后训练或校准的类型化决策加速框架，仅用O(log K)个二进制平衡布局即可大幅消除选项顺序偏差，并结合跨布局KV复用和排列感知稀疏推理实现高效且准确的评分。

    

    类型化决策已成为大型语言模型智能体在动态变化环境中高效进行频繁决策的新方法。这种效率来源于基于预填充的快速选项评分，而非缓慢的生成过程，但这种评分在很大程度上受选项顺序偏差的影响。运行时排列通过对多个选项顺序（布局）的评分取平均来减少这种偏差误差。然而，其计算成本与布局数量成正比增长，对于K个选项最多可达K!，因此如何在保证准确性的同时实现高效仍是挑战。我们提出EfficientJev，一种新颖的无数据框架，无需后训练或校准即可加速类型化决策。EfficientJev引入了二进制平衡布局集合，仅需O(log K)个布局即可大幅减少顺序偏差。我们进一步通过跨布局KV复用来扩展该方法，从少量精确布局近似给定的布局集合，并提出排列感知稀疏推理……（摘要原文在此处截断）

    arXiv:2612.17597v1 Announce Type: new  Abstract: Typed decisions have emerged for large language model agents to make frequent decisions efficiently in dynamically changing contexts. This efficiency comes from fast prefill-based option scoring instead of slow generation, but the scoring is largely biased by the option order. Permutation at runtime reduces this bias error by averaging the scores over several option orders (Layouts). However, its computational cost grows in proportion to the number of Layouts, up to K! for K options, so making it efficient yet accurate remains a challenge. We introduce EfficientJev, a novel data-free framework that accelerates typed decisions without post-training or calibration. EfficientJev introduces the Binary Balanced Layout set that largely reduces the order bias with only O(log K) Layouts. We extend this approach with cross-Layout KV reuse, which approximates the given Layout set from a few exact Layouts, and propose permutation-aware sparse infer
    
[^281]: 伏尼契抄本中缺乏词汇保守性的组合语法

    Combinatorial grammar without lexical conservation in the Voynich codex

    [https://arxiv.org/abs/2612.17262](https://arxiv.org/abs/2612.17262)

    伏尼契手稿的文字可归约为受共享二维转移图支配的十一个功能性符号类别，但其抄写者会为满足页面排版而系统覆写词区分槽位，这解释了该手稿为何既呈现自然语言的统计特征又始终无法被破译。

    

    十五世纪初的伏尼契手稿（耶鲁大学，Beinecke MS 408）包含约38,000个以未破译文字书写的词汇，分布于植物学、天文学、解剖学和食谱等书页中。尽管学界已区分出五种抄写笔迹和两种统计方言，但由于该手稿的词频缩放规律和字符熵呈现出类似自然语言的特征，而各种破译尝试却均告失败，计算分析至今仍存在分歧。本研究对单一抄本进行了锁定式分区分析，其中226个已编目页面中的125个（55.3%）保持未开启状态。分析表明，该文字系统可简化为十一个功能性符号类别，这些类别受一个共享的二维转移图支配，但抄写者会系统性地覆写剩余的词区分槽位以满足物理页面排版的需求。无监督分布聚类在十一个类别下保留了91.9%的词内拼写可预测性（盲测为88.1%），而一个包含24条连边的平面拓扑结构可解释98.3%（摘要在此处截断）。

    arXiv:2612.17262v1 Announce Type: new  Abstract: The early-fifteenth-century Voynich manuscript (Yale University, Beinecke MS 408) contains roughly 38,000 words written in an undeciphered script across botanical, astronomical, anatomical and recipe folios. Although five scribal hands and two statistical dialects have been distinguished, computational analyses remain divided because word-frequency scaling and character entropies resemble natural language whereas decipherments fail. Here, an analysis of a locked single-codex partition leaving 125 of 226 indexed pages (55.3%) unopened shows that the script reduces to eleven functional sign classes governed by a shared two-dimensional transition graph, yet its scribes systematically overwrite the remaining word-distinguishing slots to satisfy physical page layout. Unsupervised distributional clustering retains 91.9% of within-word spelling predictability at eleven classes (88.1% blind test), and a 24-link planar topology accounts for 98.3%
    
[^282]: LoopChem：解决分子字符串生成中跨循环的表示对齐与推导状态衰减问题

    LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation

    [https://arxiv.org/abs/2612.14519](https://arxiv.org/abs/2612.14519)

    LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。

    

    权重绑定的递归（循环）Transformer通过在多次递归传递中复用单个共享模块，为序列建模提供了强大的参数效率，但将其应用于分子字符串生成（SMILES）时，往往会在深层循环中引发表示对齐漂移和推导状态衰减问题。我们提出了LoopChem，一种面向从头分子生成的参数高效循环Transformer，并在QM9、ZINC250k、ChEMBL和COCONUT数据集上进行了评估。LoopChem结合了连续步位置注入、层归一化再居中以及辅助的中心核对齐（CKA）训练目标，将潜在表示锚定到初始token语义上，并在递归迭代过程中保持形式文法状态。我们通过CKA和压缩映射理论分析了不动点吸引子坍缩、混沌轨迹以及步调制稳定性，并引入了一个无参数的……（摘要在此处截断）

    arXiv:2612.14519v1 Announce Type: cross  Abstract: Weight-tied recursive (looped) transformers offer strong parameter efficiency for sequential modeling by reusing a single shared block across recurrent passes, yet applying them to molecular string generation (SMILES) often causes representation alignment drift and derivation-state decay across deep loops. We introduce \textbf{LoopChem}, a parameter-efficient looped transformer for de novo molecular generation evaluated on \textbf{QM9}, \textbf{ZINC250k}, \textbf{ChEMBL}, and \textbf{COCONUT}. LoopChem combines continuous step-positional injection, layer-normalization re-centering, and an auxiliary centered kernel alignment (CKA) training objective to anchor latent representations to initial token semantics and preserve formal grammar states across recurrent iterations. We analyze fixed-point attractor collapse, chaotic trajectories, and step-modulated stability via CKA and contraction mapping theory, and introduce a parameter-free, in
    
[^283]: MoE 模型中专家路由的可预测性有多高？

    How Predictable Is Expert Routing in MoE Models?

    [https://arxiv.org/abs/2612.13265](https://arxiv.org/abs/2612.13265)

    该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。

    

    混合专家模型通过扩展参数而不增加每 token 的计算量，推动了开放语言模型的前沿发展。MoE 系统的许多部分需要在路由器做出选择之前就知道某个 token 将使用哪些专家，这包括从较慢的内存中加载专家、平衡专家负载以及对未来 token 进行推测。这引出了一个基本问题：模型未来的计算有多少已经被其过去所决定？我们在一个统一框架中将这一问题形式化，把路由预测从当前 token 扩展到未来的解码步骤，并测量每个信号在层内、跨层以及跨步骤中对预测未来路由的贡献。在十六个 MoE 模型上的实验表明：(1) 对于下一个 token，约 90% 的专家激活是可预测的，而在 64 步之后这一比例降至仅约 18%；(2) 一个经过训练的预测器可以恢复下一步约一半的可预测性，并且（摘要在此处被截断）

    arXiv:2612.13265v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models have pushed the frontier of open language models by scaling parameters without scaling per-token compute. Many parts of an MoE system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. This raises a basic question: how much of a model's future computation is already decided by its past? We formalize this question in a unified framework that extends routing prediction from the current token to future decoding steps, and we measure how much each signal, within and across layers and steps, contributes to predicting future routing. Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the 
    
[^284]: IPD：面向在线领域自适应的迭代式提示蒸馏

    IPD: Iterative-Prompt Distillation for Online Domain Adaptation

    [https://arxiv.org/abs/2612.10844](https://arxiv.org/abs/2612.10844)

    提出迭代式提示蒸馏（IPD），一种输入端在线学习方法，通过维护不断演化的引导状态、仅在学生出错时调用冻结教师模型，并将经验证的纠错蒸馏进 LoRA 适配器，实现微调前的轻量级领域自适应。

    

    提示优化在输入端细化指令，同时保持模型权重冻结，但会在推理时增加提示开销；而输出端的在线强化学习（如群体相对策略优化 GRPO）虽能根据结果奖励更新权重，却固定了提示且需要多样本推演。我们提出迭代式提示蒸馏（IPD），这是一种用于微调前轻量级领域自适应的输入端在线学习方法。IPD 维护一个不断演化的引导状态，包括跨任务规则、任务提示和已解决示例，定期在小规模开发集上验证教师模型快照与引导编辑，并仅在学生模型出错时选择性地调用冻结的引导式教师模型。经验证的纠错结果通过三项 KL 目标函数蒸馏进 LoRA 适配器中，部署时则丢弃所有引导。在 Qwen3-0.6B 上跨三个领域的 10 个留出目标任务中，IPD 将默认提示准确率从 37（原文摘要在此处截断）

    arXiv:2612.10844v1 Announce Type: cross  Abstract: Prompt optimization refines instructions on the input side while keeping model weights frozen, adding prompt overhead at inference; output-side online reinforcement learning such as Group Relative Policy Optimization (GRPO) updates weights from outcome rewards, but fixes the prompt and requires multi-sample rollouts. We introduce Iterative-Prompt Distillation (IPD), an input-side online learning method for lightweight domain adaptation prior to fine-tuning. IPD maintains an evolving guidance state comprising cross-task rules, task hints, and solved examples, periodically validates teacher snapshots and guidance edits on a small dev set, and selectively runs the frozen guided teacher only on student mistakes. Verified corrections are distilled into a LoRA adapter via a three-term KL objective before discarding all guidance at deployment. Across 10 held-out targets in three domains on Qwen3-0.6B, IPD lifts default-prompt accuracy from 37
    
[^285]: 创作者是否就在评论者之中？基于HDAGR的选择性识别

    Is the creator among the commenters? Selective identification with HDAGR

    [https://arxiv.org/abs/2612.09667](https://arxiv.org/abs/2612.09667)

    该论文提出HDAGR模型，仅利用评论文本、顺序、名字和元数据，在不接触作品及其署名的情况下，从讨论中识别并推荐可能的创作者，并通过选择性阈值机制在无匹配名字时主动弃权。

    

    对评论者进行排名时，即使讨论中没有任何名字与作品的署名相符，也会将某人排在首位。异构对话作者排序器（HDAGR）对局部名字进行排序，并单独决定是否推荐其中一个。它使用评论文本、评论顺序、名字和元数据，但既看不到作品本身，也看不到其署名信息。我们研究了一个私有语料库中的125,000条在线讨论。排序器均从零开始训练；所使用的文本向量来自冻结的预训练编码器。对于每个集成模型，我们选择一个阈值，使验证集中最多20%的无匹配名字的讨论被通过，并将该阈值不加改动地应用于测试集。在8,301个包含匹配名字的测试讨论中，HDAGR成功返回匹配名字的有6,438个（77.56%），其中弃权情况也计入分母。在没有匹配名字的讨论中，4,199个中有786个通过了阈值（18.72%）。在88个拥有至少101条评论的此类讨论中，有47个通过了阈值（53.41%）。在设计的比较中……（原文摘要在此截断）

    arXiv:2612.09667v1 Announce Type: new  Abstract: Ranking commenters puts someone first even when no name in the discussion matches the credit for the work. The Heterogeneous Dialogue Author Ranker (HDAGR) ranks local names and separately decides whether to recommend one. It uses comment text, order, names and metadata, but sees neither the work nor its credit. We studied 125,000 online discussions from one private corpus. We trained the rankers from scratch; text vectors, where used, came from a frozen pretrained encoder. For each ensemble, we chose a threshold to admit at most 20% of validation discussions without a matching name and applied it unchanged to test. HDAGR returned the matching name in 6,438 of the 8,301 test discussions that contained one (77.56%), with abstentions included in the denominator. Among discussions without a match, 786 of 4,199 passed the threshold (18.72%). Among the 88 such discussions with at least 101 comments, 47 passed (53.41%). In comparisons designed
    
[^286]: 人格驻留在窗口中：激活会遗忘，文本会记忆

    Persona Lives in the Window: Activation Forgets, Text Remembers

    [https://arxiv.org/abs/2612.09642](https://arxiv.org/abs/2612.09642)

    本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。

    

    arXiv:2612.09642v1 公告类型： cross 摘要：当对话人格发生漂移时，这种漂移究竟存在于何处：是存在于模型向前传递的隐藏状态中，还是存在于上下文窗口本身的文本中？我们通过干预实验来回答这个问题，答案是窗口。对激活施加的强制干预不会留下任何特定于向量的痕迹，并且在一个回合内就会被遗忘。写入窗口的升级式文本会带动人格随之变化；中性文本会将其覆盖；一旦停止写入，已漂移的人格就会立即复位——窗口承载的是被写入的内容，而不是被要求的内容。在复位轨迹上，其动力学是可预测的：一个单参数追踪律 x_{t+1} = alpha*x* + (1-alpha)*x_t（设定点通过测量获得，采用留一轨迹法验证）能以4倍的差距区分不同架构（alpha = 0.98±0.05 与 0.22±0.04）。在升级轨迹上重新拟合时，该定律对于Qwen退化为仅依赖历史（alpha = 0.03），而Llama的速率保持不变（0.22）：追踪行为依赖于实验协议，而架构差异……

    arXiv:2612.09642v1 Announce Type: cross  Abstract: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture differe
    
[^287]: 当没有任务时：指令微调大语言模型的默认助手模式

    When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs

    [https://arxiv.org/abs/2612.09633](https://arxiv.org/abs/2612.09633)

    该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。

    

    让一个经过指令微调的大语言模型“什么都不做”——发送一条空消息、一句简单的"Hi."，或纯空白字符——在它写下任何一个词之前，其内部状态就已经收敛到一种特定的配置。我们将此称为“默认助手模式”，并证明它不是一种模糊的直觉，而是残差流中一个可测量、具有因果承载作用的方向。在四个指令微调模型（Qwen2.5 0.5B/3B/7B、Llama-3.2-3B）以及基座权重对照组上，八种异质空输入（空字符串、多语言问候语、空白字符、表情符号、乱码）下的状态与任务状态呈线性可分，留一法准确率达到 1.0——这种分离在长度匹配后依然存在，并非注意力汇聚现象，且在纯文本模式下不存在（即使基座权重在聊天协议下也会诱导出该模式）。该模式具有因果承载作用：将其修补到任务上下文中，会使输出从结构化代码翻转为"Hello! How can I help you w……"

    arXiv:2612.09633v1 Announce Type: cross  Abstract: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you w
    
[^288]: 长篇知识图谱到文本生成

    Long-Form Knowledge Graph-to-Text Generation

    [https://arxiv.org/abs/2612.09093](https://arxiv.org/abs/2612.09093)

    该论文提出两个文档级知识图谱到文本基准LAGRANGE-Doc和WikiDocKG，揭示了参考相似度与图谱事实一致性之间的不匹配，并证明逐事实生成和事实性引导的候选选择比微调更能提升长篇文本对输入图谱的忠实度。

    

    知识图谱（KG）到文本生成通常在句子级基准上进行评估，在这类基准上，大型语言模型（LLM）能够获得较高的基于参考文本的评分。然而，此类评估难以证明长篇输出对更大规模的输入图谱仍保持忠实。本工作引入了LAGRANGE-Doc和WikiDocKG两个文档级知识图谱到文本生成基准，用于评估有依据的长篇文本生成。我们比较了提示方法、逐事实言语化、事实性引导的重排序以及微调，观察到参考相似度与基于图谱的事实一致性之间存在持续的不匹配。微调能够提升BLEU、BERTScore和BLEURT等基于参考的指标，但当参考文本包含输入图谱不支持的信息时，可能会降低事实一致性。相比之下，逐事实生成和事实性引导的候选选择能够提高图谱忠实度，尽管参考指标往往较低。

    arXiv:2612.09093v1 Announce Type: new  Abstract: Knowledge graph (KG)-to-text generation is commonly evaluated on sentence-level benchmarks, where large language models (LLMs) obtain strong reference-based scores. However, such evaluations provide limited evidence that long-form outputs remain faithful to larger input graphs. This work introduces LAGRANGE-Doc and WikiDocKG, two document-level KG-to-text benchmarks for evaluating grounded long-form generation. We compare prompting, fact-by-fact verbalization, factuality-guided reranking, and fine-tuning, and observe a consistent mismatch between reference similarity and graph-grounded factual consistency. Fine-tuning improves reference-based metrics, including BLEU, BERTScore, and BLEURT, but can decrease factual consistency when reference texts contain information unsupported by the input graph. By contrast, fact-by-fact generation and factuality-guided candidate selection improve graph faithfulness, although often with lower reference
    
[^289]: FinJev：一个用于多任务金融风险评分的“系统一”模型

    FinJev: A System One Model for Multi-Task Financial Risk Scoring

    [https://arxiv.org/abs/2612.07148](https://arxiv.org/abs/2612.07148)

    该论文提出了FinJev——一个直接输出事件概率作为风险评分的“系统一”语言决策模型，并构建了涵盖31个金融风险任务、39,914个测试用例的统一基准JevFinBench，通过定制的事件概率损失对Clef-Flash（9B）进行多任务联合微调，以提升金融风险评估的跨任务泛化能力和概率估计准确性。

    

    大语言模型通过将世界知识与客户画像及活动记录相结合，为在上下文中评估金融案例提供了一种有效途径。一个有前景的应用是金融风险评分，以辅助分析师的审查工作。例如，当分析师只能审查一小部分金融案例时，风险评分有助于确定应优先审查哪些案例。然而，金融风险评估领域仍然缺乏能够在不同任务间可靠泛化、并能准确估计事件概率的领域专用决策模型。为填补这一空白，我们提出了FinJev——一个以事件概率作为风险评分返回的“系统一”语言决策模型。首先，我们构建了JevFinBench，这是一个统一的基准，包含31个金融风险任务共39,914个测试用例，以统一的“案例—问题”格式涵盖二元和有序两类结果。其次，我们使用针对事件概率量身定制的损失函数，在这些任务上对Clef-Flash（9B）进行联合微调（原文摘要在此处截断）。

    arXiv:2612.07148v1 Announce Type: cross  Abstract: Large language models offer an effective way to assess financial cases in context by combining world knowledge with customer profiles and activity records. One promising application is financial risk scoring to assist analysts' review. For example, when analysts can examine only a fraction of financial cases, risk scores help determine which cases to review first. However, financial risk assessment still lacks domain-specific decision models that reliably generalize across different tasks and accurately estimate event probabilities. To close this gap, we present FinJev, a System One language decision model that returns event probabilities as risk scores. First, we construct JevFinBench, a unified benchmark with 39,914 test cases across 31 financial risk tasks, covering binary and ordered outcomes in a common case-and-question format. Second, we jointly fine-tune Clef-Flash (9B) across these tasks using tailored losses of event probabil
    
[^290]: 分层 top-p 采样中保留更多答案可能降低单次抽取准确率

    Keeping More Answers Can Lower Single-Draw Accuracy in Hierarchical Top-p Sampling

    [https://arxiv.org/abs/2612.03769](https://arxiv.org/abs/2612.03769)

    该研究揭示了分层 top-p 采样中树的组织方式会改变抽取分布：当 p > 1 - 1/d 时，保留所有答案可达的链式结构单次抽取准确率最低，而丢弃幸存答案的树虽在单次抽取时更优，却在足够大的抽取预算下反而输给链式结构。

    

    在分层 top-p 采样中，将相同的 d 个答案以不同方式分组到不同的树结构中会改变抽取分布。当 p > 1 - 1/d 时，依次剥离剩余概率最高的答案可以保证每个答案在任何树结构下都保持可达，同时使模型期望的单次抽取准确率最小化。对于 d ≥ 3，该阈值是严格的。可以通过统计到权重首次达到剩余质量比例 p 的那一排名为止的潜在幸存答案数量来判断。在 p = 0.90 时，只要最多可有九个答案幸存，任何选项规模都满足条件。在这两种情况下，对于一个从模型中独立抽取的正确答案，丢弃幸存答案的树在单次抽取时优于链式结构，但在所有足够大的抽取预算下都会输给链式结构。在两个四选项基准测试上取等权平均后，观测到的正确答案命中率在单次抽取时更利于对照组，而在三次抽取时首次有利于链式结构。

    arXiv:2612.03769v1 Announce Type: new  Abstract: In hierarchical top-$p$ sampling, grouping the same $d$ answers into different trees changes the draw distribution. For $p>1-1/d$, peeling off the most probable remaining answer keeps every answer reachable under any tree and minimizes model-expected single-draw accuracy. The threshold is sharp for $d\ge3$. Count potential survivors through the first rank whose weight reaches a fraction $p$ of the remaining mass. At $p=.90$, any menu size qualifies when at most nine answers can survive. In either regime, a tree that drops a survivor beats the chain on one draw but loses on all sufficiently large budgets for a gold answer sampled independently from the model. Averaged equally across the two four-choice benchmarks, the observed gold hit rate favored the controls at one draw and first favored the chain at three.
    
[^291]: QWER：三比特推理中的量化权重与误差

    QWER: Quantized Weights and Errors in Reasoning at Three Bits

    [https://arxiv.org/abs/2612.01177](https://arxiv.org/abs/2612.01177)

    本文发现三比特量化的推理模型在自身推理轨迹上校准后，成本上升几乎完全源于准确率下降而非输出变长，并尝试用量化与全精度模型间的 token 级散度重加权 GPTQ Hessian 来修复这一损失。

    

    三比特权重量化对推理模型颇具吸引力，因为这类模型的推理成本主要由长思维链主导，而近期研究报告称低比特模型既会损失准确率，又会生成更长的输出。我们考察了在对 Qwen3-4B-Thinking 模型以其自身推理轨迹进行校准的三比特 GPTQ 模型上，这两种效应中究竟哪一种占主导。在 AIME 2025（30 道题、每题四个样本）上，准确率从 77.5% 降至 55.0%，下降了 22.5 个百分点（95% 自助法区间为 10.8 至 35.0），而平均输出长度仅变化 +3.1%，且其区间包含零。每个正确答案的 token 成本仍然上升了 45%，这几乎完全是因为解决的问题数量减少了。随后，我们测试了是否可以通过用量化模型与全精度模型之间测得的 token 级散度（在量化模型自身生成的轨迹上测量）来重新加权 GPTQ Hessian 矩阵，从而修复这种损害。第一种设计未能通过预……（摘要原文在此处截断）

    arXiv:2612.01177v1 Announce Type: cross  Abstract: Three-bit weight quantization is attractive for reasoning models, whose inference cost is dominated by long chains of thought, and recent work reports that low-bit models both lose accuracy and generate longer outputs. We examine which of these two effects dominates when a three-bit GPTQ model of Qwen3-4B-Thinking is calibrated on the model's own reasoning traces. On AIME 2025 (30 problems, four samples each) accuracy falls from 77.5% to 55.0%, a drop of 22.5 points (95% bootstrap interval 10.8 to 35.0), while mean output length changes by only +3.1%, with an interval that contains zero. The cost per correct answer still rises by 45% in tokens, almost entirely because fewer problems are solved. We then test whether reweighting the GPTQ Hessian by the measured token-level divergence between the quantized and full-precision models, on traces generated by the quantized model itself, repairs this damage. The first design did not pass a pre
    
[^292]: 在语言模型调查模拟中，提升个体层面一致性的提示词变更可能会恶化分布拟合

    Prompt changes that raise individual-level agreement in language model survey simulations can worsen distributional fit

    [https://arxiv.org/abs/2611.38418](https://arxiv.org/abs/2611.38418)

    研究发现，在语言模型调查模拟中，能够提高个体层面预测一致性的提示词变更反而可能恶化总体分布拟合，说明改善个体预测的提示工程策略并不必然提升群体层面的模拟效果。

    

    大型语言模型可以模拟调查回答，但提示词的变更可能会以不同的方式影响个体预测和总体分布。研究使用三个模型，基于六个人口社会学变量，预测了2022年综合社会调查（General Social Survey）中340名受访者对疫苗的两种态度。六种提示词在党派认同出现的位置以及个人画像的呈现方式上有所不同。在基准提示词下，六个模型-题目组合中有四个的加权一致性低于交叉验证的有序逻辑回归基准。在正式调查风格的提示词中，将党派认同放在首位后，经过错误发现率（FDR）校正，两个模型在联邦监管信心这一态度上的加权一致性有所提升。第三个模型的较小提升未能通过校正，且平方误差并未降低。从党派立场的平均值来看，正式提示词提高了Claude Sonnet 4.6的加权一致性，却恶化了其在该态度上的分布拟合，与其他情况不同（摘要在此处截断）。

    arXiv:2611.38418v1 Announce Type: new  Abstract: Large language models can simulate survey responses, but a prompt change may affect individual predictions and aggregate distributions differently. Three models predicted two vaccine attitudes of 340 respondents in the 2022 General Social Survey from six sociodemographic variables. Six prompts varied where party identification appeared and how profiles were presented. Under the base prompt, weighted agreement was below a cross-validated ordered logit benchmark in four of six model-item combinations. Placing party identification first in a formal survey-style prompt raised weighted agreement on confidence in federal oversight in two models after false discovery rate correction. The third model's smaller gain did not survive correction and came without lower squared error. Averaged across party positions, formal prompts raised Claude Sonnet 4.6's weighted agreement but worsened its distributional fit for that attitude, unlike in the other 
    
[^293]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^294]: 预测应该读取哪个状态？对状态-预测分离的机制分析

    Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation

    [https://arxiv.org/abs/2611.36917](https://arxiv.org/abs/2611.36917)

    该论文通过将 Transformer 隐藏状态的“存储上下文”与“预测下一词”两项职能分离到独立权重的塔中进行机制分析，揭示了状态头负责记录前一 token、预测头据此匹配检索的分工模式，并据此提出每个预测层都读取最终状态的 Sequential 架构。

    

    在仅解码器的 Transformer 中，每个隐藏状态承担着两项任务：为后续 token 存储上下文信息，以及预测下一个 token。为了分别追踪这两项任务，我们为这两项任务设置了具有独立权重的分离塔。在注意力模式中，我们发现状态头在每个位置记录前一个 token，而预测头则与该记录进行匹配。在消融这些状态头后，我们观察到预测的检索能力比其他预测明显减弱，并且在上下文被破坏后恢复其中一个状态头能够部分恢复该功能。我们的探针实验表明，状态在其所有层中都保留了前一个 token 的信息，而预测在其较后的层中丢失了这一信息。通过限制预测的读取范围并损伤特定层，我们发现预测最依赖于状态的较后层以及距离较远位置的 token。因此，我们设计了 Sequential 架构，其中每个预测层都读取最终状态。在非嵌入参数量和浮点运算量相等的情况下……

    arXiv:2611.36917v1 Announce Type: cross  Abstract: Each hidden state in a decoder-only Transformer does two jobs: it stores context for later tokens and predicts the next token. To trace each job on its own, we give the two jobs separate towers with separate weights. In attention patterns, we find that state heads record the previous token at each position and prediction heads match against that record. Ablating these state heads, we observe that prediction's retrieval weakens more than its other predictions, and restoring one of them after the context is corrupted recovers part of it. Our probes show that state keeps previous-token information through all its layers, while prediction loses it in its later layers. Restricting prediction's reads and lesioning layers, we find that it depends most on later state layers and distant positions. We therefore design Sequential, in which every prediction layer reads the final state. At equal non-embedding parameters and floating-point operation
    
[^295]: 普适缩放定律

    Universal scaling law

    [https://arxiv.org/abs/2611.35517](https://arxiv.org/abs/2611.35517)

    提出了一种跨大语言模型和多模态语言模型的普适缩放定律，可精确刻画损失、评估指标和参数范数在任意时间与任意规模下的连续训练轨迹。

    

    缩放定律是基础模型训练的基石，然而标准的缩放定律主要局限于在训练终止检查点处评估交叉熵损失，这使得一般观测量在训练过程中的连续动态特性长期未被充分探索。在这项工作中，我们建立了适用于大型语言模型（LLM）和多模态语言模型（MMLM）的普适缩放定律，能够精确刻画损失、评估指标和参数范数的任意时间-任意规模轨迹。为建立这一统一框架，我们整合了三大关键支柱：传统的端点缩放定律、凸优化理论以及增强的坍缩变换。我们在多种模型架构、优化器、训练超参数、算力规模和模态上对该框架进行了系统验证，为普适缩放提供了一套有原则的方法。

    arXiv:2611.35517v1 Announce Type: cross  Abstract: Scaling laws are the bedrock for foundation model training, yet standard scaling laws are largely restricted to evaluating cross-entropy loss at terminal checkpoints -- leaving the continuous dynamics of general observables under-explored. In this work, we establish universal scaling laws across large language models (LLM) and multi-modal language models (MMLM) that accurately characterize the any-time-any-scale trajectories of losses, evaluation metrics, and parameter norms. To establish this unified framework, we integrate three key pillars: conventional end-point scaling laws, convex optimization theory, and an enhanced collapse transformation. We systematically validate this framework across diverse model architectures, optimizers, training hyperparameters, compute regimes, and modalities, providing a principled recipe for universal scaling.
    
[^296]: 依存条件化词嵌入的语言结构

    The Linguistic Structure of Dependency-Conditioned Embeddings

    [https://arxiv.org/abs/2611.25909](https://arxiv.org/abs/2611.25909)

    该论文通过分析全局与局部几何结构，系统考察了依存条件化词嵌入的语言组织方式，发现全局几何主要由上下文词性塑造，而局部词汇相似性结构在依存关系间得到部分保留。

    

    基于依存的分布模型能够捕捉受句法信息引导的词汇相似性，但依存条件化词汇表示的几何组织方式仍未得到充分探索。我们使用在WikiText-103上训练的四种表示来研究词元-依存关系嵌入的全局与局部几何结构：两种基于计数的PPMI配置和两种带负采样的Skip-Gram（SGNS）配置。在全局层面，我们分析依存关系的质心，通过词元内中心化来控制词汇身份的影响，并考察其与词性（POS）分布的对齐情况。在局部层面，我们评估了跨关系的几何一致性、跨方法的一致性、词汇相似性以及多义词的不同用法。结果表明，在所有表示中，全局几何结构都受到上下文词性的强烈塑造。在局部层面，更广泛的词汇相似性结构在依存关系间得到了部分保留。

    arXiv:2611.25909v1 Announce Type: new  Abstract: Dependency-based distributional models capture syntactically informed lexical similarities, but the geometric organisation of dependency-conditioned lexical representations remains underexplored. We investigate the global and local geometry of lemma-dependency relation embeddings using four representations trained on WikiText-103: two count-based PPMI configurations and two Skip-Gram with Negative Sampling (SGNS) configurations. At the global level, we analyse dependency-relation centroids, control for lexical identity through within-lemma centring, and examine their alignment with part-of-speech (POS) distributions. At the local level, we evaluate cross-relation geometric consistency, cross-method agreement, lexical similarity, and polysemous usages. Results show that global geometry is structured strongly by context POS across all representations. Locally, broader lexical similarity structures are partially preserved across dependency 
    
[^297]: RouteVerify：面向混合专家模型逐步验证的路由干预研究

    RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models

    [https://arxiv.org/abs/2611.25780](https://arxiv.org/abs/2611.25780)

    该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。

    

    混合专家模型中的路由状态能够区分正确与错误的推理步骤。如果改变路由也会改变模型的逐步验证判断，人们很容易得出结论：该判断遵循路由所编码的信息。我们通过 RouteVerify 对这一推断进行检验，这是一项受控干预研究，它将一个求解轨迹中被选定的内部激活替换为另一个轨迹中的激活，同时保持被评估的输入不变。在九个 MoE 检查点上，我们比较了三种干预接口：路由器 logits、MoE 输出以及 MoE 之后的残差状态。我们改变了激活被替换的层和词元位置，并测量验证边际（verification margin）的变化，该边际量化了模型对 INCORRECT 相对于 CORRECT 的偏好。我们还使用来自正确步骤与错误步骤的激活来评估相同的输入，以检验由此产生的判断是否取决于源步骤的正确性。

    arXiv:2611.25780v1 Announce Type: cross  Abstract: Routing states in mixture-of-experts (MoE) models can distinguish correct from erroneous reasoning steps. If changing routing also changes a model's step-level verification judgment, it is tempting to conclude that the judgment follows what routing encodes. We test this inference with RouteVerify, a controlled intervention study that replaces selected internal activations from one solution trace with activations from another, while keeping the evaluated input unchanged. Across nine MoE checkpoints, we compare three intervention interfaces: router logits, MoE outputs, and post-MoE residual states. We vary the layers and token positions at which activations are replaced. We measure changes in a verification margin that quantifies the model's preference for INCORRECT over CORRECT. We also evaluate the same input with activations from correct versus erroneous steps to test whether the resulting judgment depends on the source step's correct
    
[^298]: 极性组合假说：来自自然语言推理中否定的因果证据

    Polarity Composition Hypothesis: Causal Evidence from Negation in NLI

    [https://arxiv.org/abs/2611.23185](https://arxiv.org/abs/2611.23185)

    该论文提出“极性组合假说”来解释语言模型在自然语言推理中处理否定的计算机制，并通过分布式对齐搜索提供了因果证据，证明模型内部存在与假说变量对齐的因果有效子空间，且这些表示可跨否定形式迁移。

    

    我们研究了语言模型在自然语言推理（NLI）中如何处理否定，并提出了“极性组合假说”，这是对这一计算过程的一个高层次因果模型。行为评估表明，语言模型的预测在很大程度上符合所提出的假说。通过使用分布式对齐搜索，我们识别出了与极性组合假说中的变量相一致的因果有效子空间。这些表示能够跨不同否定形式迁移，并部分迁移到MNLI的一个子集上。我们公开了数据集和代码。

    arXiv:2611.23185v1 Announce Type: new  Abstract: We investigate how language models process negation in natural language inference (NLI). We propose the \textit{Polarity Composition Hypothesis}, a high-level causal model of this computation. Behavioral evaluations show that language-model predictions largely conform to the proposed hypothesis. Using Distributed Alignment Search, we identify causally effective subspaces aligned with the variables in the polarity-composition hypothesis. These representations transfer across negation forms and partially to a subset of MNLI. We release the dataset and code.
    
[^299]: AfriNORM：面向非洲文化的LLM规范性推理评估基准

    AfriNORM: An Evaluation Benchmark for Normative Reasoning of LLMs Across African Cultures

    [https://arxiv.org/abs/2611.22580](https://arxiv.org/abs/2611.22580)

    本文提出AfriNORM基准——一个基于非洲社会文化场景的选择题数据集，并配合通用常识偏见得分（UCBS）和干扰项偏见得分（DBS）两个新指标，用于测量和诊断大语言模型在非洲文化规范性推理方面的局限。

    

    大语言模型（LLM）正日益被部署到各个领域。然而，当前的评估基准不足以评估这些模型在非洲本地情境中的适用性，因为大多数基准关注的是语言流畅性（语法/翻译）而非文化能力。现有少数衡量常识知识或社会惯例的基准也无法捕捉非洲的义务性模态，即规范各种社会互动的严格规范和禁忌。在本文中，我们提出了AfriNORM，这是一个基于场景的选择题数据集，旨在测量和诊断LLM在应用于非洲社会文化情境时的规范性推理局限。我们引入了两个指标：通用常识偏见得分（UCBS），用于量化LLM中的常识偏见；干扰项偏见得分（DBS），用于量化LLM对非洲文化规范理解的不足。我们还对……进行了案例研究（原文摘要在此处截断）。

    arXiv:2611.22580v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly deployed across various sectors. However, current evaluation benchmarks are insufficient to assess the applicability of these models in local African contexts, as most focus on linguistic fluency (grammar/translation) rather than cultural competence. The few existing benchmarks that measure general knowledge or social conventions do not capture the African deontic modality, i.e., the strict norms and taboos that govern diverse social interactions. In this paper, we introduce AfriNORM, a scenario-based, multiple-choice question dataset designed to measure and diagnose the normative reasoning limitations of LLMs when applied to African sociocultural contexts. We introduce two metrics: a Universal Commonsense Bias Score (UCBS) to quantify commonsense bias in LLM and a Distractor Bias Score (DBS) to quantify an LLM's limited understanding of African cultural norms. We also conduct a case study on
    
[^300]: RISA：面向块扩散语言模型的可恢复稀疏注意力

    RISA: Recoverable Sparse Attention for Block-Diffusion Language Models

    [https://arxiv.org/abs/2611.22191](https://arxiv.org/abs/2611.22191)

    提出RISA方法，通过为块扩散语言模型设计带共享读取计划的可恢复稀疏注意力机制，解决长上下文推理中KV缓存读取带来的内存瓶颈问题。

    

    块状扩散语言模型通过并行细化多个token，为逐token的自回归解码提供了一种替代方案。然而，其长上下文推理仍然受制于内存瓶颈的注意力机制：每个去噪步骤都会重复读取不断增长的历史键值（KV）缓存。直接应用稀疏注意力并不能完全解决这一问题，因为不同的查询可能选择不同的页面，从而膨胀块的集体读取集合；同时，重复构建支持集会带来额外开销，而永久性淘汰则可能丢弃后续所需的信息。我们提出了RISA，一种面向块状扩散语言模型、具有共享读取计划的可恢复稀疏注意力方法。RISA利用了这样一个事实：历史KV在块内保持固定，而查询则随去噪步骤不断演化。新生成的历史被组织为精确优先层与恢复层；随后由种子查询构建一个受保护的、有界的读取计划，其……（原文摘要在此处截断）

    arXiv:2611.22191v1 Announce Type: new  Abstract: Block-wise diffusion language models (DLMs) refine multiple tokens in parallel, offering an alternative to token-by-token autoregressive decoding. Their long-context inference, however, remains bottlenecked by memory-bound attention: every denoising step repeatedly reads a growing historical key--value (KV) cache. Directly applying sparse attention does not fully solve this problem, because different queries can select different pages, inflating the block's collective read set, while repeated support construction adds overhead and permanent eviction can discard information needed later. We present RISA, a recoverable sparse-attention method with shared read plans for block-wise DLMs. RISA exploits the fact that historical KV remains fixed within a block while queries evolve across denoising steps. Newly generated history is organized into exact priority and recovery tiers; seed queries then build a protected, bounded read plan whose indi
    
[^301]: SkillBuffBench：衡量智能体技能在框架、模型、技能访问模式与记忆等方面的贡献

    SkillBuffBench: Measuring What Agent Skills Contribute across Harnesses, Models, Skill Access Modes and Memory

    [https://arxiv.org/abs/2611.22017](https://arxiv.org/abs/2611.22017)

    SkillBuffBench 通过将技能访问方式（无技能/精选技能/自动调用）、记忆开关、四个智能体框架和多个主流模型进行交叉配对评估，系统性地衡量了智能体技能在贴近真实部署场景下的实际贡献。

    

    智能体技能是一类基于文件的程序性知识包，编码智能体可以按需发现并加载，目前各大主流智能体框架均已支持。然而，关于技能能带来多大帮助的证据，几乎完全来自这样的设定：为任务人工挑选正确的技能，且智能体从空白状态开始。这两点在真实部署中都不成立——部署时智能体需要从已安装的技能库中自行选择，并且经常携带此前工作中积累的记忆。我们提出了 SkillBuffBench，这是一个基准测试及配套的配对评估协议，它将技能访问视为一个三级因素（无技能、精选技能、以及从已安装库中自动调用），并与记忆（开启与关闭）、四个智能体框架以及多个模型（来自 Anthropic、Google 和 OpenAI 的最先进专有模型，以及来自中国厂商的最先进开源权重模型）进行交叉组合，每个模型都在每个框架下运行……

    arXiv:2611.22017v1 Announce Type: new  Abstract: Agent Skills, file-based packages of procedural knowledge that a coding agent can discover and load on demand, are now shipped by every major agent harness, yet the evidence for how much they help comes almost entirely from settings in which the right Skill is hand-picked for the task and the agent starts from a blank slate. Neither holds in deployment, where an agent chooses from whatever library happens to be installed and frequently carries memory from earlier work. We present SkillBuffBench, a benchmark and paired evaluation protocol that treats Skill access as a three-level factor (no Skill, a curated Skill, and automatic invocation from an installed library), crosses it with memory (off and on), with four agent harnesses and with multiple models (the state-of-the-art proprietary models from Anthropic, Google and OpenAI, and the state-of-the-art open-weight models from Chinese providers), every model being run under every harness, a
    
[^302]: FRAAC：一个面向基于象形图的辅助沟通的法语多模态大语言模型与数据集

    FRAAC: A French Multimodal Large Language Model and Dataset forPictogram-Based Augmentative and Alternative Communication

    [https://arxiv.org/abs/2611.20094](https://arxiv.org/abs/2611.20094)

    该论文提出了RAPS标注方法，通过大语言模型概念提取与象形图词汇检索改进规则式转录，构建了140万对法语平行语料库并发布了30万对，显著提升了象形图转录质量，支撑了面向辅助沟通的法语多模态大语言模型FRAAC。

    

    象形图是辅助沟通中的核心模态，然而近期的多模态大语言模型（MLLM）尚不能可靠地理解或生成象形图序列。造成这一差距的原因有二：一是缺乏标准化的象形图语法，二是文本与象形图之间的平行数据稀缺。我们提出了检索增强象形图选择方法（Retrieval-Augmented Pictogram Selection, RAPS），这是一种标注方法，它利用基于大语言模型的概念提取和对象形图词汇库的检索来改进基于规则的转录系统的输出，能够处理手写规则无法应对的情况（如命名实体、数字、多义词），且无需编写新规则。将RAPS应用于法语，生成了一个包含140万对平行语料的合成语料库，其中30万对已公开发布。在一项人类排序研究中，标注者对同一句话的四种象形图转录结果进行排序，RAPS的表现超越了基于规则的现有最先进方法。此外，我们还表明……

    arXiv:2611.20094v1 Announce Type: cross  Abstract: Pictograms are a core modality in augmentative and alternative communication (AAC), yet recent multimodal large language models (MLLMs) cannot reliably interpret or produce pictogram sequences. Two obstacles explain this gap: the absence of a standardized pictogram grammar and the scarcity of parallel text-pictogram data. We introduce Retrieval-Augmented Pictogram Selection (RAPS), an annotation method that refines a rule-based transcription system's output with LLM-based concept extraction and retrieval over a pictogram vocabulary, handling cases where hand-written rules fail (named entities, numbers, polysemous words) without requiring new rules. Applied to French, RAPS yields a synthetic corpus of 1.4 million parallel pairs, of which 300k are publicly released. In a human ranking study where annotators order four pictogram transcriptions of the same sentence, RAPS outperforms the rule-based state of the art. Moreover, we show that s
    
[^303]: 邻近专家何时可组合？神经丛中的跨任务模型合并

    When Are Nearby Experts Composable? Cross-Task Model Merging in Neural Thickets

    [https://arxiv.org/abs/2611.11177](https://arxiv.org/abs/2611.11177)

    该论文提出质量约束的谱选择框架来解决跨任务专家模型的可组合性问题，证明了邻近性与正交性不足以保证合并收益，并通过联合基线相对保留率的严格选择，在多个检查点和任务对实验中实现了优于Top-1平均的严格联合成功率。

    

    围绕共享检查点进行随机扰动可以产生针对不同任务的专家模型，但共享的起源并不能保证它们的收益在组合后得以保留。我们针对联合的基线相对保留率（joint base-relative retention）提出了专家对的选择方法，以严格的联合成功率和最差任务收益来衡量，并计入无条件的弃权情况。通过精确的有限差分分解和一个任意小的正交反例，我们阐明了为什么仅凭邻近性和正交性是不够的。我们用质量约束的谱选择（quality-constrained spectral selection）来实例化这一方法，这是一个固定预算框架，结合了跨任务筛选、逐层专家对几何分析、独立验证集以及回退到基线模型的策略。在六个检查点、21个任务对和五个独立扰动池的实验中，该方法在严格联合成功率上始终优于Top-1平均，并在六个检查点中的四个上在四方法模型规模对比中处于领先。对于至少具有1.5【摘要在此处截断】

    arXiv:2611.11177v2 Announce Type: replace  Abstract: Random perturbations around a shared checkpoint can produce experts for distinct tasks, but shared origin does not ensure that their gains survive composition. We formulate expert-pair selection for joint base-relative retention, measured by strict joint success and worst-task gain with unconditional abstention accounting. An exact finite-difference decomposition and an arbitrarily small orthogonal counterexample show why proximity and orthogonality alone are insufficient. We instantiate this formulation with quality-constrained spectral selection, a fixed-budget framework combining cross-task screening, layerwise pair geometry, separate validation, and Base fallback. Across six checkpoints, 21 task pairs, and five independent perturbation pools, the procedure improves strict joint success over Top-1 averaging throughout and leads the four-method model-scale comparison on four of six checkpoints. For the five models with at least 1.5
    
[^304]: 用于研究未言明评估意识的模型生物

    A Model Organism for Studying Unverbalized Evaluation Awareness

    [https://arxiv.org/abs/2611.09945](https://arxiv.org/abs/2611.09945)

    本文利用合成文档微调、SFT 和 DPO 构建模型生物，为大语言模型未言明评估意识的研究提供了实例级真值。

    

    大型语言模型能够识别自己正在被评估，并据此改变自身行为，这损害了安全基准的可靠性。评估意识通常通过让大语言模型裁判扫描推理轨迹中的明确识别陈述来测量，但这一信号正变得日益不可靠。近期前沿模型的系统卡报告了版本发布之间言语化率的下降，这与已经转为未言明状态（即非言语化）的意识难以区分。可解释性方法可以在单次交互层面检测这种未言明的评估意识，但缺乏实例级的真值参照：直接询问模型会改变输入本身，而数据集标签也无法揭示模型是否将某个特定提示识别为了评估。我们通过构建模型生物来填补这一空白。利用合成文档微调、SFT 和 DPO，我们训练模型生物在其最终回复中发出一个标记（指定的 token）……

    arXiv:2611.09945v2 Announce Type: replace  Abstract: Large language models can recognize when they are being evaluated and change their behavior accordingly, undermining the reliability of safety benchmarks. Evaluation awareness (EA) is usually measured by having an LLM judge scan reasoning traces for explicit statements of recognition, but this signal is increasingly unreliable. Recent frontier-model system cards report a drop in verbalized rates between releases, which is indistinguishable from awareness that has gone unverbalized. Interpretability methods could detect such unverbalized evaluation awareness (UEA) in individual interactions, but lack instance-level ground truth. Asking the model alters the input, and dataset labels do not reveal whether it recognized a particular prompt as an evaluation. We address this gap with model organisms. Using synthetic document fine-tuning, SFT, and DPO, we train model organisms to emit a marker (a designated token) in their final response wh
    
[^305]: 闭环智能体评估：分层度量与自校准

    Closed-Loop Agent Evaluation: Layered Measurement and Self-Calibration

    [https://arxiv.org/abs/2611.07051](https://arxiv.org/abs/2611.07051)

    该论文提出面向已部署智能体的“闭环评估”方法，将评估建模为有偏评级者与受限结果下的性能估计，通过片段/轨迹/对话/参与四层级分析、版本化规则、溯源与裁定组件以及智能体工厂生成的评估者智能体，实现可追溯、可自我校准并能反馈至智能体本身的持续评估体系。

    

    当智能体上线后，团队想知道它是否在正常履行职责，而不仅仅是看它是否报错。然而大多数评估是一次性的：跑一次基准测试、看一眼轨迹、给一个单一分数，其结论既无法自我校验，也无法反馈到智能体本身。我们提出闭环评估，一种针对已部署智能体的评估方法。该方法将评估建模为在有偏评级者与受限结果条件下的性能估计问题，并要求每一层级的结论都能追溯到原子数据，且由带版本管理的规则计算得出。该方法涵盖四个分析层级（片段、轨迹、对话与参与），沿执行、实质、过程与结果这一主线进行度量，始终将行为规范作为约束条件，并使用溯源与裁定组件来认证证据与评估者本身。由智能体工厂生成的评估者智能体携带这些组件，每个评估者都配有领域知识包与适配器框架……

    arXiv:2611.07051v1 Announce Type: new  Abstract: Once an agent is live, teams want to know whether it is doing its job, not just whether it throws errors. Yet most evaluation is one-off: a benchmark run, a look at traces, a single score. Its conclusions neither check themselves nor reach the agent. We propose closed-loop evaluation, an evaluation method for deployed agents. It models evaluation as performance estimation under biased raters and censored outcomes, and it requires every level's conclusion to trace back to atomic data and to be computed by versioned rules. The method covers four levels of analysis (span, trace, conversation and engagement), measures along a spine of Execution, Substance, Trajectory and Results, treats Conduct as a constraint throughout, and uses Provenance and Adjudication components to certify the evidence and the evaluators. Evaluator agents generated by an Agent Factory carry these components, each with a domain knowledge pack and an adapter harness. Tw
    
[^306]: 人格视角：采用不同观点会重组大语言模型中的表征

    Persona Perspectives: Adopting Viewpoints Reorganizes Representations in LLMs

    [https://arxiv.org/abs/2611.06848](https://arxiv.org/abs/2611.06848)

    该研究发现让大语言模型采用特定人格视角（如政治意识形态）会系统地重组其潜在空间的表征几何结构，这对假设特征表征跨上下文保持一致的线性探针和稀疏自编码器等安全监控方法构成了挑战。

    

    常见的大语言模型（LLM）特征监控方法，如线性探针和稀疏自编码器（SAE），都假设特征在不同上下文中保持一致的表征。然而，LLM能够灵活地采用不同的视角或“人格”，这些视角暗示着不同的底层概念关系系统。在本文中，我们研究了促使LLM采用某种人格是否会改变模型潜在空间的表征几何结构。我们从采用自由派和保守派政治人格的模型中提取了超过9,000个常用词和33个语义轴的表征，并与两个中性基线进行比较。我们发现，人格条件化会系统地改变词语在语义轴上的投影以及语义轴之间的对齐方式，且这些变化方向与指定的意识形态一致。随后，我们测试了这种表征重组对两个安全相关特征的影响。

    arXiv:2611.06848v1 Announce Type: new  Abstract: Common methods for monitoring features in large language models (LLMs) such as linear probes and sparse autoencoders (SAEs) assume that features maintain a consistent representation across contexts. LLMs, however, can flexibly adopt different perspectives or "personas" that suggest different underlying systems of conceptual relations. In this paper, we examine whether prompting an LLM to adopt a persona alters the representational geometry of the model's latent space. We extract representations of over 9,000 common words and 33 semantic axes from models adopting liberal and conservative political personas and compare these against two neutral baselines. We find that persona conditioning systematically alters both the projections of words onto semantic axes and the alignments among the axes themselves in directions consistent with the specified ideology. We then test the implications of this reorganization for two safety-relevant features
    
[^307]: 多轮强化学习究竟在LLM智能体中提升了什么？

    What Does Multi-Turn Reinforcement Learning Really Improve in LLM Agents?

    [https://arxiv.org/abs/2611.06483](https://arxiv.org/abs/2611.06483)

    本文通过Pass@(K,T)评估发现多轮智能体强化学习的优势依赖充足的交互轮次预算，且主要体现在错误恢复与长程韧性而非单步决策质量上，进而提出在训练中动态改变交互预算的BudgetMix RL，以在多种执行设置下实现稳健性能。

    

    虽然多轮智能体强化学习（RL）在长程任务上表现出色，但其性能提升对交互约束仍然高度敏感。通过Pass@(K,T)在采样广度K和交互深度T上进行评估，我们表明轨迹层面的RL优势依赖于充足的轮次预算，当预算收紧时该优势会显著减弱。此外，智能体RL并非均匀地提升单步决策质量；相反，其优势集中在错误恢复和长程韧性上。为缓解这种预算依赖带来的部署风险，我们对过程监督信号的益处与局限性进行了初步讨论，并引入BudgetMix RL作为替代方案，该方案在训练期间改变交互预算。实验表明，BudgetMix RL在多种执行设置下均能取得稳健的性能。项目主页：https://rethinking-agentic-rl.github.io/

    arXiv:2611.06483v1 Announce Type: cross  Abstract: While multi-turn agentic reinforcement learning (RL) excels on long-horizon tasks, its performance gains remain highly sensitive to interaction constraints. Evaluating across sampling breadth $K$ and interaction depth $T$ via $Pass@(K,T)$, we show that trajectory-level RL advantages depend on sufficient turn budgets, diminishing significantly when budgets tighten. Besides, agentic RL does not uniformly elevate single-step decision quality; rather, its strength concentrates in error recovery and long-horizon resilience. To mitigate the deployment risks caused by this budget dependence, we provide a preliminary discussion on the benefits and limitations of process supervision signals and introduce BudgetMix RL as an alternative that varies interaction budgets during training. Experiments demonstrate that BudgetMix RL achieves robust performance across diverse execution settings. Project Page: https://rethinking-agentic-rl.github.io/
    
[^308]: 曲折与转折：一个面向探索任务中长期记忆的基于图的基准与框架

    Twists and Turns: A Graph-Based Benchmark and Framework for Long-Term Memory in Exploration Tasks

    [https://arxiv.org/abs/2611.06414](https://arxiv.org/abs/2611.06414)

    该论文提出LExMem，一个基于图的长期记忆评测基准与框架，通过将试错式探索过程建模为图结构并引入演化机制，来评估模型在长期探索任务中追踪方案修订、分支与重新考量的记忆能力。

    

    长期问题解决过程，如科学研究和软件开发，是沿着一条不断演化的试错轨迹向中心目标推进的。我们将这类任务称为“探索任务”，它们要求模型不仅记住事实，还要记住解决方案如何针对中间结果进行检验，以及早期尝试如何被不断修改或重新启用。然而，现有的长期记忆研究主要关注事实的回忆与更新，忽视了探索过程的相互关联特性。我们观察到，探索过程天然形成图结构，其中分支的方法通过修订与重新考量相互关联。受此启发，我们提出了LExMem——一个以图为引导的基准，旨在评估长期探索任务中的记忆能力。我们将探索过程建模为图，并引入一种演化机制来增加其结构复杂性。

    arXiv:2611.06414v1 Announce Type: new  Abstract: Long-term problem-solving processes, such as scientific research and software development, proceed along an evolving trial-and-error trajectory toward a central goal. We term these \textit{exploration tasks}, which require models to remember not only facts but also how solutions are tested against intermediate outcomes and early attempts are continually revised or revived. However, existing long-term memory research focuses on factual recall and updates, overlooking the interconnected nature of exploration. We observe that exploration processes naturally form graphs, with branching approaches linked by revisions and reconsiderations. Motivated by this, we propose \textsc{LExMem}, a graph-guided benchmark designed to evaluate \underline{\textsc{Mem}}ory in \underline{\textsc{L}}ong-term \underline{\textsc{Ex}}ploration tasks. We model exploration processes as graphs and introduce an evolutionary mechanism to increase their structural comp
    
[^309]: ToolSpace：面向长程智能体的以工具为中心的环境合成扩展

    ToolSpace: Scaling Tool-Centric Environment Synthesis for Long-Horizon Agents

    [https://arxiv.org/abs/2611.05036](https://arxiv.org/abs/2611.05036)

    ToolSpace 颠覆了以数据为中心的 MCP 环境合成范式，通过确定性规则从真实执行轨迹中挖掘工具间依赖关系并聚类成环境，同时仅在状态变更型环境中合成数据库，从而生成接口真实、组合有执行依据且支持跨环境任务的长程智能体环境。

    

    arXiv:2611.05036v2 公告类型：替换。摘要：大语言模型正被部署为长程智能体，将跨 MCP 服务的多种工具组合成可执行的工作流。现有的 MCP 环境扩展方法是数据中心主义的：它们先合成数据库和场景，再从中推导出工具和任务。其结果是，工具接口可能与真实接口不匹配，工具组合缺乏执行依据，任务也很少跨越多个环境。我们提出 ToolSpace，一个以工具为中心的框架，它颠倒了这一顺序。ToolSpace 利用确定性规则（而非 LLM 判断），从真实 MCP 服务的执行轨迹和开放智能体语料库中的相邻调用之间挖掘数据依赖、状态依赖和重试依赖，并将由此构建的加权工具组合图聚类成环境。数据库仅在状态变更型环境中进行合成，而查询型和无状态工具则重放已记录的返回结果。ToolSpace 随后执行带状态感知的随机游走并……（摘要原文在此处截断）

    arXiv:2611.05036v2 Announce Type: replace  Abstract: Large language models are deployed as long-horizon agents that compose diverse tools across MCP services into executable workflows. Existing MCP environment-scaling methods are data-centric: they first synthesize a database and scenario, then derive tools and tasks from them. As a result, tool interfaces may not match real ones, tool compositions are not grounded in execution, and tasks rarely span more than one environment. We propose ToolSpace, a tool-centric framework that reverses this order. ToolSpace mines data, state, and retry dependencies from adjacent calls in execution traces of real MCP services and open agent corpora, using deterministic rules rather than LLM judgment, and clusters the resulting weighted tool-composition graph into environments. Databases are synthesized only for state-mutating environments, while query and stateless tools replay recorded returns. ToolSpace then performs state-aware random walks with rol
    
[^310]: 这是谁的效果？目标函数如何夸大学到的子空间干预效果

    Whose Effect Is It? How Objectives Inflate Learned Subspace Interventions

    [https://arxiv.org/abs/2611.05033](https://arxiv.org/abs/2611.05033)

    本文证明学到的子空间干预效果之所以超过整体状态复制效果，并非因为更干净地分离了概念，而是因为其余部分将输出往回拉，而奖励更大效果的目标函数会选择这类部分，从而夸大了方法本身的效应。

    

    可解释性研究常常通过将语言模型状态的一部分从一个输入复制到另一个输入（激活修补）来定位概念。输出变化越大，就被视为该部分承载该概念的证据越强。学习复制哪一部分的方法往往比复制整个状态产生更大的输出变化。按照这种解读，学到的部分似乎更干净地分离了概念。然而，整体是包含部分的。那么这个超出整体的效果究竟属于谁——是网络的还是方法的？复制整个状态不涉及任何学习，因此它展示的是网络本身产生的效果。我们证明了正交部分的一阶效应之和等于整体的效应。因此，某一部分的效果恰好在其余部分将输出往回拉动时超过整体，而这并不需要更干净地分离概念。奖励更大效果的目标函数正是会选择这样的部分。例如，采用交叉熵的分布式对齐搜索在……之前就超过了整体状态的复制效果。

    arXiv:2611.05033v2 Announce Type: replace  Abstract: Interpretability often locates concepts by copying part of a language model's state from one input into another (activation patching). A larger output change counts as stronger evidence that this part carries the concept. Methods that learn which part to copy often change the output more than the whole state does. By that reading, learned parts isolate the concept more cleanly. Yet the whole contains the part. So whose effect is this excess, the network's or the method's? Copying the whole state learns nothing, so it shows what the network produces. We prove that the first-order effects of orthogonal parts add up to that of the whole. A part therefore exceeds the whole exactly when the rest moves the output back, which does not require isolating the concept more cleanly. Objectives that reward a larger effect select such parts. Distributed alignment search with cross-entropy, for example, exceeds the whole-state copy just before the 
    
[^311]: Omni-Life：面向人们日常生活的全模态实时AI助手基准测试

    Omni-Life: Benchmarking Omnimodal Real-Time AI Assistants in People's Daily Lives

    [https://arxiv.org/abs/2611.02835](https://arxiv.org/abs/2611.02835)

    提出基于真实用户需求的Omni-Life基准来评估实时全模态AI助手在日常生活中的表现，发现现有主流模型最多只能完全正确处理4.48%需要帮助的情境。

    

    实时全模态助手被期望能够支持人们的日常生活，但仅有音视频理解能力并不能确定它们是否能提供及时且恰当的帮助。我们提出了Omni-Life，这是一个基于真实世界用户需求、部署场景和设备相关观测构建的基准。它将对危险情况和边缘案例的受控视频合成与经过标注的真实世界视频相结合，并遵循统一的时间协议。该基准包含400个视频：其中290个需要助手提供帮助，包含555个需要干预的事件；110个全程需要保持沉默，用以测试模型在无需帮助时能否克制不必要的回应。我们评估了十二种主流实时全模态模型配置，联合考察事件覆盖率、回应内容、回应时机以及多余输出。结果显示，在需要帮助的视频中，最多仅有4.48%被完全正确地处理。为了检验实际（应用表现），（摘要在此处截断）

    arXiv:2611.02835v1 Announce Type: new  Abstract: Real-time omnimodal assistants are expected to support people in everyday life, but audiovisual understanding alone does not establish whether they can provide timely and appropriate help. We introduce Omni-Life, a benchmark grounded in real-world user needs, deployment scenarios, and device-dependent observations. It combines controlled video synthesis for hazardous situations and edge cases with annotated real-world videos under a shared temporal protocol. The benchmark contains 400 videos: 290 requiring assistance, with 555 required intervention events, and 110 requiring silence throughout to test whether models can withhold unnecessary responses when no assistance is needed. We evaluate twelve configurations featuring mainstream real-time omnimodal models, jointly assessing event coverage, response content, timing, and unwanted output. At most 4.48% of videos requiring assistance are handled completely correctly. To examine practical
    
[^312]: 指令容量：语言模型在受控负载下的行为与退化

    Instruction Capacity: Behavior and Degradation of Language Models under Controlled Load

    [https://arxiv.org/abs/2610.36095](https://arxiv.org/abs/2610.36095)

    该论文提出了一种“指令容量”测量工具，通过原子化、可独立验证的单词替换规则将指令负载量化为伯努利试验，从而用统计模型刻画语言模型遵循指令的能力随负载增加而退化的规律，并给出不依赖编码选择、带不确定性的模型极限度量。

    

    语言模型遵循指令的质量会随着负载的增长而下降，然而目前还没有一个以负载为单位、带有不确定性的量来表达模型的极限。我们提出了一种测量工具，其中负载由在无意义文本中替换单词（单token词）的规则构成：这样的指令是原子的，规则通过任务构造而相互独立，且每条规则应用的结果由可计算的参考答案确定。每一个待替换单词的出现都成为一次伯努利试验，其在答案中的位置和对应的规则编号均已知。该统计模型首先测量正确替换概率对文本长度、单词位置、替换密度、规则数量和规则编号的依赖关系的形状，然后用平滑的规律来描述它，并恢复出一个不依赖于编码选择的参考水平。

    arXiv:2610.36095v1 Announce Type: cross  Abstract: The quality with which language models follow instructions falls as the load grows, yet there is still no quantity that expresses the limit of a model in units of load with an uncertainty. We propose an instrument in which the load consists of rules that replace single-token words in a text without meaning: such an instruction is atomic, the rules are independent by the construction of the task, and the outcome of every application of a rule is determined by a computable reference answer. Every occurrence of a word to be replaced becomes a Bernoulli trial with a known position in the answer and a known rule number. The statistical model first measures the shape of the dependence of the probability of a right replacement on the text length, the word position, the replacement density, the number of rules and the rule number, then describes it by smooth laws and restores a reference level that does not depend on the choice of the coding. 
    
[^313]: ReCoPII：一种基于关系构建情境化PII脱敏数据集的框架

    ReCoPII: A Relation-Grounded Framework for Building Contextual PII Masking Datasets

    [https://arxiv.org/abs/2610.35925](https://arxiv.org/abs/2610.35925)

    ReCoPII框架通过规划本体约束的实体关系并据此推导MASK/KEEP标签，无需单一数据主体假设即可自动构建情境化PII脱敏数据集，所生成的韩文语料ReCoPII-Ko的KEEP标签获得88.42%的标注者认可率，远超SPY方法的26.27%。

    

    训练针对个人身份信息（PII）的情境化脱敏系统，需要能够区分同一实体类型中“可脱敏”与“应保留”提及的样本，但隐私限制使得真实数据难以获取。基于作者的增强方法（SPY）将与作者无关的提及标注为非PII，这一做法假定了单一数据主体，从而忽略了其他主体。我们提出了ReCoPII（基于关系的情境化PII脱敏），一个无需上述前提即可构建此类数据的框架：它首先规划受本体约束的实体关系，然后撰写带有占位符的插入句，再通过代码重建标注，用独立的LLM检查结果，并根据实体关系推导出MASK/KEEP标签。在来自六个领域的韩文文档上，该框架生成了ReCoPII-Ko语料库，其中包含关系、隐私和MASK/KEEP三类标注，我们对其进行了验证。在300对样本中，四名标注者对其抽样KEEP标签的认可率达88.42%，而SPY风格方法仅为26.27%。

    arXiv:2610.35925v1 Announce Type: cross  Abstract: Training contextual masking systems for personally identifiable information (PII) requires examples distinguishing maskable from preservable mentions of one entity type, but privacy restrictions limit access to real data. Author-based augmentation (SPY) labels mentions unrelated to the author as non-PII, presuming a single data subject and overlooking others. We propose ReCoPII (Relation-grounded Contextual PII masking), a framework that builds such data without this premise: it plans ontology-constrained entity relations, writes insertion sentences with placeholders, reconstructs annotations with code, checks the result with a separate LLM, and derives MASK/KEEP labels from entity relations. On Korean documents from six domains, it yields ReCoPII-Ko, a corpus with relation, privacy, and MASK/KEEP annotations, which we validate. Across 300 pairs, four annotators agree with 88.42% of its sampled KEEP labels, against 26.27% for SPY-style
    
[^314]: 约束解码：有害还是有益？重新审视其对大语言模型性能的影响

    Constrained Decoding: Harmful or Beneficial? Revisiting Its Impact on LLM Performance

    [https://arxiv.org/abs/2610.35328](https://arxiv.org/abs/2610.35328)

    该研究将约束解码划分为格式、有效性和推理三类约束，并通过理论与跨四个模型家族的因果消融实验证明，性能下降主要源于提示与输出格式的不等效而非解码器屏蔽本身，而适当的约束（尤其是有效性约束）反而能保持甚至提升模型性能与可靠性。

    

    约束解码保证大语言模型（LLM）产生符合预定义格式的输出，但人们通常假设它会固有地损害推理能力。我们通过一个包含三种约束类型的分类体系来检验这一假设：*格式约束*（强制输出结构）、*有效性约束*（屏蔽无效答案）以及*推理约束*（限制推理轨迹）。我们从理论上证明，适当的约束可以通过消除无效路径来保持甚至提升性能。在四个模型家族和十一个开源模型上，使用最先进的约束解码策略在多样化基准上进行的因果消融实验表明，表观的性能下降主要源于非等效的提示词和输出格式，而非解码器层面的屏蔽。同时，有效性约束通过消除无效答案，提高了输出的可靠性和可提取性。

    arXiv:2610.35328v1 Announce Type: cross  Abstract: Constrained decoding guarantees that Large Language Models (LLMs) produce outputs conforming to predefined formats, but is often assumed to inherently degrade reasoning. We examine this assumption through a taxonomy of three constraint types: \emph{format constraints}, which enforce output structure; \emph{validity constraints}, which mask invalid answer; and \emph{reasoning constraints}, which restrict reasoning trajectories. We theoretically show that appropriate constraints can preserve or improve performance by eliminating invalid paths. Across four model families and eleven open-source models, causal ablations on diverse benchmarks using state-of-the-art constrained decoding strategies reveal that apparent performance degradation largely stems from non-equivalent prompting and output formats rather than from decoder-level masking. Meanwhile, validity constraints improve reliability and extractability by eliminating invalid answers
    
[^315]: 基于TopKLoRA的可解释稀疏微调实现忠实的电路发现

    Interpretable sparse fine-tuning with TopKLoRA enables faithful circuit discovery

    [https://arxiv.org/abs/2610.32866](https://arxiv.org/abs/2610.32866)

    本文提出了设计上即可解释的稀疏微调方法TopKLoRA，通过在每个token上仅激活k个最大的适配器潜在变量、纯粹以下游损失训练，使其潜在变量在功能上具有因果性，从而能够忠实地发现休眠代理后门等模型内部电路。

    

    摘要（arXiv:2610.32866v1，公告类型：cross）：在来源未知的数据集上进行微调时，如果数据中包含被投毒的样本，可能会在被训练的模型中植入后门。后门难以定位和移除，并且可以在安全训练之后持续存在。虽然参数高效微调方法能够捕捉训练过程中引入的全部参数变化，但它们不易于解释。我们提出了TopKLoRA的完整方法，该方法扩展了Masiak等人（2025）的初步提案，这是一种设计上即可解释的LoRA变体，其中在每个token上只有$k$个最大的适配器潜在变量处于激活状态。与稀疏自编码器（SAE）不同，TopKLoRA完全基于下游损失进行训练，其中优化压力会促使模型学习在功能上具有因果作用的潜在变量。我们在一个休眠代理（sleeper-agent）后门案例研究中展示了这种稀疏LoRA适配器：我们通过在投毒的指令遵循数据集上微调gemma-2-2b、Qwen2.5-1.5B和Qwen2.5-7B来创建模型生物体（model organisms）。对于每个生物体，我们识别并……（摘要原文在此处截断）

    arXiv:2610.32866v1 Announce Type: cross  Abstract: Fine-tuning on datasets of unknown origin can create a backdoor in the trained model when the data includes poisoned examples. Difficult to localise and remove, backdoors can persist through safety training. While parameter-efficient fine-tuning methods capture the full parameter changes introduced during training, they are not easily interpretable. We present the full method of TopKLoRA, extending the preliminary proposal of Masiak et al. (2025), an interpretable-by-design LoRA variant in which only the $k$ largest adapter latents are active at each token. Unlike SAEs, TopKLoRA is trained purely on downstream loss, where optimisation pressure incentivises learning functionally causal latents. We demonstrate this sparse LoRA adapter in a sleeper-agent backdoor case study where we create model organisms by fine-tuning gemma-2-2b, Qwen2.5-1.5B, and Qwen2.5-7B on a poisoned instruction-following dataset. For each organism, we identify and
    
[^316]: ATEST：面向大语言模型推理高效采样的资源感知自适应自洽性方法

    ATEST: Resource-Aware Adaptive Self-Consistency for Efficient Sampling in LLM Reasoning

    [https://arxiv.org/abs/2610.25519](https://arxiv.org/abs/2610.25519)

    提出了资源感知的测试时扩展框架ATEST，通过联合考虑额外采样的期望价值与实时GPU成本，自适应决定采样停止时机，在保持推理精度的同时显著降低能耗。

    

    测试时扩展（TTS）通过采样多个答案来提升大语言模型（LLM）的推理能力，但固定的采样预算既忽略了查询的难度，也忽略了GPU竞争下推理能耗的动态变化。我们测量发现，随着GPU负载上升，同一个四样本查询的能耗最多增加4.1倍。我们提出ATEST，一个资源感知的测试时扩展框架，它同时考虑额外采样的期望价值及其当前GPU成本。ATEST-Online是其默认模式，无需离线校准：它增量式地生成样本，估计多数派答案的稳定性，监测实时GPU状态，并在线学习每步能耗成本，从而决定何时停止采样。ATEST-Calibrated则利用离线的精度和成本模型为每个查询选择采样预算，更适合负载稳定的部署场景。我们在四个推理和问答数据集上，使用Phi-3-mini模型在NVIDIA A100上对两种模式进行了评估。

    arXiv:2610.25519v2 Announce Type: replace-cross  Abstract: Test-time scaling (TTS) improves large language model (LLM) reasoning by sampling multiple answers, but fixed sampling budgets ignore both query difficulty and the changing energy cost of inference under GPU contention. We measure up to a 4.1-fold increase in energy for the same four-sample query as GPU load rises. We present ATEST, a resource-aware TTS framework that jointly considers the expected value of additional samples and their current GPU cost. ATEST-Online, its default mode, requires no offline calibration: it incrementally generates samples, estimates the stability of the plurality answer, monitors live GPU conditions, and learns step energy cost online to decide when to stop. ATEST-Calibrated instead selects a per-query budget using offline accuracy and cost models, favoring deployments with stable loads. We evaluate both modes on four reasoning and question-answering datasets using Phi-3-mini on an NVIDIA A100 unde
    
[^317]: ECHO：超越辅助式多词元预测的高效因果自递归

    ECHO: Efficient Causal Self-Recursion Beyond Auxiliary Multi-Token Prediction

    [https://arxiv.org/abs/2610.24766](https://arxiv.org/abs/2610.24766)

    ECHO 让主干最后一层自身完成所有视野的未来预测，并借助动态深度采样控制训练开销，将多词元预测从附加任务变为自回归目标的一部分，从而在不增加模块和前向计算的前提下提升下游准确率。

    

    现有的多词元预测方法在设计上是辅助性的：多视野损失主要训练附加在主干上的模块，而每增加一个预测视野就需要额外增加一个模块和一次前向计算。我们提出高效因果自递归，同时消除了这两项开销。主干自身的最后一层负责预测所有视野，因此监督信号直接作用于生成下一个词元的参数；同时，动态深度采样通过以沿深度衰减的概率抽取训练深度，使更深的预测视野在训练中依然可负担。由此，未来预测成为自回归目标本身的一部分，而非附加其上的任务，收益也随之体现在这一目标的两个层面。在预训练中，将预测绑定到主干的最后一层提升了下游准确率：增益在深度 1 时即已显现，并随更深的监督持续增长——此时辅助式模块已趋于饱和，而动态深度采样达到了与逐深度完整训练相当的效果。

    arXiv:2610.24766v2 Announce Type: replace  Abstract: Existing Multi-token prediction (MTP) methods are auxiliary by design: the multi-horizon loss mostly trains modules attached to the backbone, and each added horizon costs another module and another pass. We propose Efficient Causal Self-Recursion (ECHO), which removes both costs. The backbone's own final layer predicts every horizon, so the supervision lands on the parameters that generate the next token, and Dynamic Depth Sampling (DDS) keeps deeper horizons affordable by drawing the training depth with probabilities that decay along depth. Future prediction thus becomes part of the autoregressive objective rather than a task attached to it, and the gains follow on both sides of it. In pretraining, tying prediction to the backbone's final layer improves downstream accuracy: the gain already appears at depth 1 and grows with deeper supervision where auxiliary modules saturate, while Dynamic Depth Sampling matches training every depth
    
[^318]: 从不可靠到可用：分解大语言模型实体抽取中的失败模式与置信度信号——来自网络威胁情报的证据

    From Unreliable to Usable: Decomposing Failure Modes and Confidence Signals in LLM Entity Extraction - Evidence from Cyber Threat Intelligence

    [https://arxiv.org/abs/2610.20417](https://arxiv.org/abs/2610.20417)

    该论文通过对新一代低成本与旗舰级大语言模型在354个网络威胁情报事件上的预注册冻结评估，发现实体抽取的不可靠性在所有模型层级均持续存在（精确率仅0.03-0.34且校准误差高达0.53-0.94），并揭示主导性失败并非幻觉，同时探索了置信度信号能否将不可靠输出转化为可用输出。

    

    对大型语言模型（LLM）从全文长文档中抽取信息的审计报告显示其严重不可靠，由此留下两个悬而未决的问题：失败究竟由什么构成，以及置信度信号能否将不可靠的输出转化为可用的输出。我们对两代新型低成本大语言模型（DeepSeek-V4-Flash、GLM-5.3-Flash）以及一个旗舰级对照模型（GPT-6.1-Sol）进行了预注册且完全冻结的评估，语料库为包含354个事件攻击行动的公开数据集（315份独立报告，630次模型-报告评估），并从三个方面进行评分：相对于金标准的抽取质量、置信度校准程度，以及对单句扰动的鲁棒性。研究得出三个发现。（1）不可靠性在各个模型层级均持续存在：在两个数据划分上，微观精确率仅为0.03-0.34，口头表述的校准误差（ECE）高达0.53-0.94；这一差距在旗舰级模型上也未消除。（2）主导性失败并非幻觉：通过一次完整的提及普查加上对360个抽样候选项的三层标注……

    arXiv:2610.20417v1 Announce Type: new  Abstract: Audits of large language model (LLM) extraction from full-length documents report severe unreliability, leaving two questions open: what the failures actually consist of, and whether confidence signals can turn unreliable output into usable output. We run a preregistered, fully frozen evaluation of two new-generation low-cost LLMs (DeepSeek-V4-Flash, GLM-5.3-Flash) with a flagship-tier control (GPT-6.1-Sol) on a public corpus of 354 incident campaigns (315 unique reports, 630 model-report evaluations), scoring extraction quality against gold, confidence calibration, and robustness to single-sentence perturbations. Three findings emerge. (1) Unreliability persists across tiers: micro precision is 0.03-0.34 and verbalized calibration error (ECE) 0.53-0.94 across both splits; the gap does not close at the flagship tier. (2) The dominant failure is not hallucination: a full mention census plus a three-tier annotation of 360 sampled candidate
    
[^319]: Agent-Reflex：教会语言智能体进行反思性行动

    Agent-Reflex: Teaching Language Agents to Act Reflectively

    [https://arxiv.org/abs/2610.17953](https://arxiv.org/abs/2610.17953)

    Agent-Reflex是一个三阶段通用训练框架，通过环境反思技能发现和反思监督微调等方法，教会语言智能体在真实部署中主动应对噪声工具反馈和用户干预，实现自我反思与故障恢复。

    

    大型语言模型已经从单轮聊天机器人演变为能够进行长程推理的交互式智能体。在实际部署中，MCP工具服务可能返回带有噪声的反馈，用户也可能介入以纠正智能体，但现有方法对反思学习和故障恢复提供的监督十分有限。为弥合这一差距，我们提出了Agent-Reflex，一个用于激励智能体进行主动反思的通用训练框架。具体而言，Agent-Reflex包含三个阶段。首先，环境反思技能发现（RSD）将有依据的工具反馈扰动注入环境扩展中，采样能力多样的LLM池，挖掘匹配的成功-失败对，并总结可复用的反思元技能。在此技能库的基础上，我们随后应用反思监督微调（ReSFT），将每项技能转化为自我反思、技能恢复和以用户为中心的纠正的监督信号……

    arXiv:2610.17953v2 Announce Type: replace  Abstract: Large language models have evolved from single-turn chatbots into interactive agents capable of long-horizon reasoning. In real deployments, MCP tool services can return noisy feedback and users may intervene to correct the agent, but existing methods provide limited supervision for reflection learning and failure recovery. To bridge this gap, we propose Agent-Reflex, a general training framework for incentivizing proactive reflection in agents. Specifically, Agent-Reflex comprises three stages. First, Environment Reflection Skill Discovery (RSD) injects grounded tool-feedback perturbations into environment scaling, samples a capability-diverse LLM pool, mines matched success-failure pairs, and summarizes reusable reflection meta-skills. Building on this skill library, we then apply Reflective Supervised Fine-Tuning (ReSFT) that converts each skill into supervision for self-reflection, skill recovery, and user-centric correction, str
    
[^320]: 测试时上下文编码

    Test-time Context Encoding

    [https://arxiv.org/abs/2610.17686](https://arxiv.org/abs/2610.17686)

    提出了“测试时上下文编码”新范式，将其形式化为记忆检索问题而非领域自适应，并设计了可寻址上下文编码（ACE）方法，通过为每个上下文分配唯一标识符，将原始上下文编码为临时权重更新。

    

    关于大语言模型（LLM）的许多研究工作正致力于在测试时将先前上下文整合到模型状态中，而不是将其保留在输入中，这主要通过专门的记忆架构或测试时蒸馏来实现。然而，一种更直接的替代方法——将原始上下文编码为临时权重更新——尽管具有强大潜力，但所取得的成果有限。我们将这一方向形式化为“测试时上下文编码”，并将其视为记忆检索问题，而非传统上的领域自适应观点。在此视角下，从输入中移除上下文会导致编码期间未捕获的任何信息都无法恢复，而将上下文与已有知识一同存储可能会模糊其在调节后续请求中的上下文作用。基于这一视角，我们提出了可寻址上下文编码（ACE）来解决该朴素实现的局限性。该方法将每个上下文与唯一标识符相关联，以将其与已有知识分离开来。

    arXiv:2610.17686v2 Announce Type: replace  Abstract: A growing line of work on large language models (LLMs) consolidates prior context at test time into a model state rather than keeping it in the input, mostly through specialized memory architectures or test-time distillation. Yet a more direct alternative, encoding raw context as temporary weight updates, has seen limited success despite its strong potential. We formalize this direction as test-time context encoding, viewing it as a memory-retrieval problem rather than the classical view of domain adaptation. Therein, removing context from the input renders any information not captured during encoding unrecoverable, while storing it alongside pre-existing knowledge may obscure its contextual role in conditioning subsequent requests. From this perspective, we address the limitations of its naive realization with Addressable Context Encoding (ACE). It associates each context with a unique identifier to separate it from pre-existing kno
    
[^321]: 藏于明处：通过感知感知式对抗自博弈（PASP）提升有害内容理解能力

    Hidden in Plain Sight: Advancing Harmful Content Understanding via Perception-Aware Adversarial Self-Play

    [https://arxiv.org/abs/2610.15449](https://arxiv.org/abs/2610.15449)

    提出PASP框架，通过融合文本、语音、视觉等多感知视角与对抗性自博弈机制，弥合人类读者与LLM之间的认知不对称，从而提升模型对不断演化的伪装性有害内容意图的理解能力。

    

    尽管在语言理解方面取得了显著进展，大型语言模型（LLM）仍可能忽略“藏于明处”的含义，无法识别人类轻易就能理解的表达中所蕴含的有害意图。恶意用户利用这一缺口，策略性地伪装有害内容以规避自动化内容审核，对在线平台安全构成严重威胁。这种脆弱性反映了人类读者与基于文本的LLM之间的根本性认知不对称：人类读者能够综合上下文、语音和视觉等多种线索来破解刻意混淆背后的意图，而基于文本的LLM主要依赖词元序列，且对不断演化的规避手段接触有限。为了弥合这种不对称，我们提出了PASP（感知感知式对抗自博弈），该方法将多感知视角与对抗性自博弈相结合，在规避手段不断演化的情况下提升对有害意图的理解。具体而言，PASP构建了……（摘要在此处截断）

    arXiv:2610.15449v2 Announce Type: new  Abstract: Despite significant advances in language understanding, Large Language Models (LLMs) can still miss meaning hidden in plain sight, failing to identify harmful intent in expressions readily understood by humans. Malicious users exploit this gap by strategically disguising harmful content to evade automated moderation, posing a serious threat to online platform safety. The vulnerability reflects a fundamental cognitive asymmetry between human readers, who integrate contextual, phonetic, and visual cues to decipher the intent behind deliberate obfuscation, and text-based LLMs, which rely primarily on token sequences and have limited exposure to evolving evasions. To bridge this asymmetry, we propose PASP (Perception-Aware Adversarial Self-Play), which combines multi-perceptual views with adversarial self-play to improve understanding of harmful intent as evasions evolve. Specifically, PASP constructs textual, phonetic, and visual views of e
    
[^322]: 冲浪激活波：面向推测解码的大语言模型隐藏状态信息与几何特性分析

    Surfing the Activation Wave: Analyzing the Information and Geometry of LLM Hidden States for Speculative Decoding

    [https://arxiv.org/abs/2610.12939](https://arxiv.org/abs/2610.12939)

    该论文提出了一个基于矩阵熵信息量分析与中心化核对齐（CKA）多样性度量的原则性框架，用于为大语言模型推测解码选择多层隐藏状态，并揭示了解码器表示中的几何与信息分区特性。

    

    来自大语言模型（LLM）不同层的解码器隐藏状态通常编码互补信息。然而，现有的推测解码方法通常依赖于通过固定的、基于位置的启发式规则所选的少量目标模型层。选择最优的层子集本质上是一个组合问题，即使对于中等深度的模型，穷举式评估也不可行。在这项工作中，我们提出了一个用于推测解码的多层隐藏状态选择的原则性框架，该框架基于两个互补的准则：信息量——通过矩阵熵分析来度量；多样性——使用中心化核对齐（CKA）来量化。我们研究了逐层的香农熵、隐藏状态拼接下的聚合熵，以及跨网络深度的成对CKA动态，从而揭示了解码器表示中截然不同的几何与信息分区。基于这些发现，我们提出了……

    arXiv:2610.12939v1 Announce Type: cross  Abstract: Decoder hidden states from different layers of large language models (LLMs) often encode complementary information. However, existing speculative decoding methods typically rely on a small set of target-model layers chosen using fixed, position-based heuristics. Selecting an optimal subset of layers is inherently a combinatorial problem, making exhaustive evaluation infeasible even for moderately deep models. In this work, we present a principled framework for multi-layer hidden-state selection for speculative decoding based on two complementary criteria: informativeness, measured through matrix-entropy analysis, and diversity, quantified using centered kernel alignment (CKA). We investigate layer-wise Shannon entropy, aggregate entropy under hidden-state concatenation, and pairwise CKA dynamics across depth, revealing distinct geometric and informational compartments within decoder representations. Motivated by these findings, we prop
    
[^323]: 智能体应该何时思考？通过跨轮次估计实现自适应推理

    When Should Agents Think? Adaptive Reasoning via Cross-Turn Estimation

    [https://arxiv.org/abs/2610.12061](https://arxiv.org/abs/2610.12061)

    提出 RACE 方法，利用移除推理后后续动作似然下降这一轻量信号进行跨轮次估计，判断智能体何时需要新的推理步骤，从而在无需昂贵生成式验证的情况下实现自适应推理训练。

    

    基于大语言模型（LLM）的智能体在复杂任务上展现出了强大的能力。它们通常在整个交互轨迹中，每次执行动作之前都会进行推理。然而，并非每一轮都需要推理，因为较早产生的推理可以继续支持后续的动作。因此，一个关键挑战在于：在不依赖昂贵的基于生成的验证的前提下，确定现有推理何时仍然足够、何时需要新的推理步骤。我们发现，在移除额外推理后，后续参考动作的似然下降能够紧密反映在给定先前推理的情况下这些动作是否仍然可恢复，这为估计跨轮次动作支持提供了一个有效且轻量的信号。基于这一观察，我们提出了通过跨轮次估计实现推理自适应的方法，这是一种用于智能体自适应推理的训练方法。RACE 引入了一种似然-

    arXiv:2610.12061v1 Announce Type: new  Abstract: Large language model (LLM)-based agents have demonstrated strong capabilities on complex tasks. They typically perform reasoning before each action throughout an interaction trajectory. However, reasoning may not be necessary at every turn, as reasoning produced earlier can continue to support subsequent actions. A key challenge is therefore to determine when existing reasoning remains sufficient and when a new reasoning step is needed, without relying on costly generation-based verification. We find that decreases in the likelihood of subsequent reference actions after removing additional reasoning closely track whether those actions remain recoverable given earlier reasoning, providing an effective and lightweight signal for estimating cross-turn action support. Based on this observation, we propose Reasoning Adaptation through Cross-Turn Estimation (RACE), a training approach for adaptive agent reasoning. RACE introduces a Likelihood-
    
[^324]: 历史何时有用何时有害：多模态对话轮次中的选择性历史使用

    When History Helps and Hurts: Selective History Use across Multimodal Turns

    [https://arxiv.org/abs/2610.11948](https://arxiv.org/abs/2610.11948)

    该论文提出ReTurn基准（7,000个涵盖视觉与音频的任务），首次将多模态多轮对话中的历史使用需求与问题难度解耦，以系统评估模型对对话历史的选择性使用能力。

    

    可靠的多模态交互依赖于对对话历史的选择性使用：较早的问题可能仍然相关，但其先前的答案可能已经过时；而当前的请求即使面临相互冲突的新观察，也可能依赖于历史证据。现有的多轮评估很少将这种历史使用需求与底层问题难度区分开来。为填补这一空白，我们提出了ReTurn，一个包含7,000个基础任务、涵盖视觉与音频证据的基准，用于评估选择性历史使用。对于携带任务的历史，Reconfirm/Reground要求将历史问题应用于当前媒体，同时改变历史答案的一致性；对于携带证据的历史，Retrieve/Rebind要求利用历史媒体回答当前问题，同时改变当前媒体的竞争程度。每对任务都保持目标问题、媒体和答案不变。这些任务支持开放式和多选题评估，并配有匹配的单轮对照任务……

    arXiv:2610.11948v1 Announce Type: new  Abstract: Reliable multimodal interaction depends on selective use of conversational history: an earlier question may remain relevant while its previous answer is outdated, whereas a current request may depend on historical evidence despite conflicting new observations. Existing multi-turn evaluations rarely separate these history-use demands from underlying question difficulty. To address this gap, we introduce ReTurn, a benchmark of 7,000 base tasks spanning visual and audio evidence for evaluating selective history use. For task-carrying history, Reconfirm/Reground require applying a historical question to current media while varying historical agreement; for evidence-carrying history, Retrieve/Rebind require answering a current question using historical media while varying current-media competition. Each pair preserves the target question, media, and answer. Tasks support open-ended and multiple-choice evaluation, with matched single-turn coun
    
[^325]: 宪法引导的水印技术

    Constitution-Guided Watermarking

    [https://arxiv.org/abs/2610.09552](https://arxiv.org/abs/2610.09552)

    本文提出“宪法引导水印”框架，通过将提供商需求表示为自然语言原则，使水印系统能够根据不同请求的需求灵活选择属性权衡，避免了传统方法对所有请求采用统一配置所导致的牺牲问题。

    

    水印技术使语言模型提供商能够识别由其模型生成的文本。然而，水印的理想属性之间可能存在冲突（即更强的水印信号可能会降低文本质量），而抵抗编辑的设计也可能便于伪造。提供商通过选择平衡竞争目标或优先考虑特定属性的配置来应对这些权衡。但这两种方法都会将一个统一的操作点强加于具有不同需求的请求上，可能在需要保留原始措辞时牺牲文本质量，或在需要可靠归因时牺牲鲁棒性。为了实现灵活且可适应的设计，我们提出了宪法引导水印，这是一个能够根据提供商需求（以自然语言原则的形式列出）来为每个请求选择合适权衡的框架。在离线阶段，一个预训练的推理代理会结合水印实现来审查宪法规则，并迭代地重新……

    arXiv:2610.09552v1 Announce Type: cross  Abstract: Watermarking enables language model providers to identify text generated by their models. However, its desired properties can conflict (\ie~stronger watermark signals can degrade text quality), while designs that resist editing may also facilitate forgery. Providers address these trade-offs by choosing configurations that balance competing objectives or prioritize particular properties. Either approach imposes a shared operating point on requests with different requirements, potentially sacrificing quality where wording preservation matters or robustness where reliable attribution is essential. To allow flexible and adaptable designs, we introduce \emph{Constitution-Guided Watermarking}, a framework that selects request-appropriate trade-offs from provider requirements, listed as natural-language principles. \emph{Offline}, a pretrained reasoning agent examines constitutional rules alongside watermark implementations and iteratively re
    
[^326]: 类型化决策模型中候选选项覆盖度的基准测试

    Benchmarking Candidate Coverage in Typed Decision Models

    [https://arxiv.org/abs/2610.03387](https://arxiv.org/abs/2610.03387)

    本文提出了一个成对候选覆盖度基准测试协议，用于评估类型化决策模型识别缺失答案与避免错误拒绝有效候选的能力，发现 Laya 和 Jev 的原生拒绝行为差异显著，而仅使用校准数据的 none 分数阈值可以显著改善两者的检测与误拒平衡。

    

    类型化决策模型会返回选择结果，或针对请求时提供的答案选项返回分布。在选项完整情况下的准确率并不能说明模型是否能识别参考答案缺失的情况，或者是否会避免错误拒绝有效的候选选项。我们提出了一个成对候选覆盖度基准测试协议，并对 Laya 和 Jev 两个模型在 AG News、DBpedia、Emotion 和 TREC 数据集上进行了初步评估。两个模型接收完全相同的冻结文本和请求：300 条校准文本和 589 条测试文本，每个模型产生 23,932 次预测。存在/缺失配对与普通候选数量相匹配，且名称变体保持描述、成员和顺序不变。原生的拒绝行为差异显著：在具有自然名称的五个 TREC 候选选项下，Laya 能检测出 97.2% 的答案缺失案例，但会错误拒绝 69.7% 的存在对照案例；Jev 的这两个比率分别为 24.8% 和 0.0%。仅使用校准数据的 none 分数阈值将这些比率分别改变为 33.9%/3.7% 和 45.0%/1.8%。在 DB

    arXiv:2610.03387v1 Announce Type: new  Abstract: Typed decision models return choices or distributions over answer options supplied at request time. Accuracy with complete options does not establish whether a model recognizes that a reference answer is missing or avoids rejecting valid candidates. We present a paired candidate-coverage benchmark protocol and an initial evaluation of Laya and Jev across AG News, DBpedia, Emotion, and TREC. The models receive identical frozen texts and requests: 300 calibration and 589 test texts yield 23,932 predictions per model. Present/absent pairs match ordinary candidate count, and name variants preserve descriptions, members, and order. Native rejection behavior differs sharply: at five TREC candidates with natural names, Laya detects 97.2% of missing-answer cases but falsely rejects 69.7% of present controls; Jev's rates are 24.8% and 0.0%. Calibration-only none-score thresholds change these rates to 33.9%/3.7% and 45.0%/1.8%, respectively. On DB
    
[^327]: 时间分辨的词元归因揭示扩散语言模型的生成动态

    Temporally-Resolved Token Attribution Reveals the Generation Dynamics of Diffusion Language Models

    [https://arxiv.org/abs/2610.01177](https://arxiv.org/abs/2610.01177)

    本文提出DLIG方法，将积分梯度扩展到扩散语言模型的任意层和去噪步骤，实现时间分辨的词元归因，以低成本揭示模型在整个去噪轨迹中如何利用输入信息进行生成。

    

    本工作提出了扩散层积分梯度（DLIG），这是一种针对扩散语言模型（DLM）的词元归因方法，将积分梯度（IG）扩展到任意层和去噪步骤。DLIG对DLM在输入提示下对自生成或固定补全的渐进承诺进行归因。我们建立了DLIG与IG公理（完备性、实现不变性、线性性和对称性保持）之间的直接对应关系。作为干预分析的轻量级补充，DLIG在整个去噪轨迹上提供了一种低成本的机制假设初步检验方法。我们在词义消歧、多跳图推理和句子填充任务上验证了该方法，揭示了DLM如何在不同位置、层和去噪步骤上利用输入信息。

    arXiv:2610.01177v1 Announce Type: cross  Abstract: This work presents Diffusion Layer Integrated Gradients (DLIG), a token attribution method for diffusion language models (DLMs) that extends Integrated Gradients (IG~\cite{sundararajan2017axiomatic}) to arbitrary layers and denoising steps. DLIG attributes a DLM's progressive commitment to a self-generated or fixed completion for an input prompt. We establish direct correspondences between DLIG and the IG axioms of completeness, implementation invariance, linearity, and symmetry preservation. As a lightweight complement to interventional analysis, DLIG provides an inexpensive first check of mechanistic hypotheses across the denoising trajectory. We demonstrate this on word-sense disambiguation, multi-hop graph reasoning, and sentence infilling, revealing how DLMs draw on inputs across positions, layers, and denoising steps.
    
[^328]: 闭环：循环语言模型的实用训练配方

    Closing the Loop: Practical Training Recipes for Looped Language Models

    [https://arxiv.org/abs/2610.00673](https://arxiv.org/abs/2610.00673)

    本文为循环语言模型建立了实用的训练配方：一条计算高效的从零训练流水线将训练预算从 7.7T 词元降至 310B 词元，同时 1.4B 的 LoopLM 在全部 12 个基准上超越了参数匹配的稠密模型。

    

    循环语言模型通过重复应用共享的层块来增加有效深度，但现有的大规模训练方案需要在数万亿词元上进行多阶段训练，且循环带来的收益难以与数据和训练方面的差异分离开来。在本工作中，我们为循环语言模型建立了实用的训练配方，取得三项主要成果：(1) 我们开发了一条计算高效的从零训练流水线，将训练预算从 Ouro 的 7.7T 词元降至 310B 词元，同时保持强大的推理性能。预训练后接高质量的中期训练，配合学习率预热和更强的出口门控正则化，无需先前的多阶段调度即可实现稳定的循环训练。(2) 在受控比较下，我们的 1.4B LoopLM 在全部 12 个评测基准上均优于在相同数据和词元预算下训练的参数匹配稠密模型，其中包括 +14 个百分点……（摘要原文在此处截断）

    arXiv:2610.00673v1 Announce Type: cross  Abstract: Looped language models increase effective depth by repeatedly applying a shared block of layers, but existing large-scale recipes require multi-stage training over trillions of tokens, while the benefits of recurrence remain difficult to separate from differences in data and training. In this work, we establish practical training recipes for looped language models, with three main results. (1) We develop a compute-efficient from-scratch pipeline that reduces the training budget from 7.7T tokens in Ouro to 310B tokens while retaining strong reasoning performance. Pretraining followed by high-quality mid-training, together with learning-rate warmup and stronger exit-gate regularization, enables stable recurrent training without prior multi-stage schedules. (2) Under controlled comparisons, our 1.4B LoopLM outperforms a parameter-matched dense model trained on the same data and token budget on all 12 evaluated benchmarks, including +14 po
    
[^329]: AnthroDial：自主社交交互中大语言模型拟人化能力的基准测试

    AnthroDial: Benchmarking LLM Anthropomorphism in Autonomous Social Interaction

    [https://arxiv.org/abs/2609.37853](https://arxiv.org/abs/2609.37853)

    AnthroDial 提出了一个统一框架，通过 MindFlow 自主交互机制、CAPS-Eval 三维度评估体系和 SEEDS+DiAPO 可扩展训练范式，实现、评估并提升大语言模型在持续开放社交交互中的拟人化能力。

    

    大语言模型（LLM）越来越多地被部署为社交智能体，但可信的类人交互不仅需要流畅的回复或人设一致性。智能体必须自主决定是否、何时以及如何进行交流，同时适应不断演变的情境、目标和关系。然而，现有研究缺乏一种统一的方法来在持续、开放的交互中实现、评估和提升这类能力。我们提出了 AnthroDial，这是一个从三个互补方面开发拟人化社交智能体的统一框架：MindFlow，一个轻量级交互工具，通过动态思维缓冲区实现自主、异步和自适应的交流；CAPS-Eval，一个基于理论的评估框架，用于评估拟人化交互在认知、情感和行为三个维度上的表现；以及一个可扩展的训练范式，结合了用于环境扩展的 SEEDS 和用于自适应训练的 DiAPO。

    arXiv:2609.37853v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly deployed as social agents, yet credible human-like interaction requires more than fluent responses or persona consistency. Agents must autonomously decide whether, when, and how to communicate while adapting to evolving contexts, goals, and relationships. Existing research, however, lacks a unified approach to enabling, evaluating, and improving such capabilities in continuous, open-ended interaction. We introduce AnthroDial, a unified framework for developing anthropomorphic social agents from three complementary aspects: MindFlow, a lightweight interaction harness that enables autonomous, asynchronous, and adaptive communication through a dynamic Mind Buffer; CAPS-Eval, a theory-grounded framework for evaluating cognitive, affective, and behavioral dimensions of anthropomorphic interaction; and a scalable training paradigm that combines SEEDS for environment expansion with DiAPO for adaptiv
    
[^330]: 在线策略视觉证据蒸馏

    On-Policy Visual Evidence Distillation

    [https://arxiv.org/abs/2609.36838](https://arxiv.org/abs/2609.36838)

    ReVuE提出了一种面向视觉智能体的在线策略蒸馏方法，通过比较学生生成的多条交互轨迹，针对证据获取、读取和答案落地等不同失败阶段提供有针对性的反思与纠正。

    

    视觉智能体通过将推理与图像操作交替进行来解决问题，而在线策略蒸馏通过强教师模型对学生生成的交互轨迹提供指导。然而，图像操作会改变后续推理可用的证据，因此证据获取、证据读取或答案落地等环节中的局部错误可能沿轨迹传播，最终导致错误答案。现有的多模态在线策略蒸馏方法主要通过构建或对比原始图像的辅助视图来强化监督，而没有显式建模学生动作、由此产生的观察结果与后续推理之间的联系，这限制了它们针对不同失败阶段提供相应纠正的能力。我们提出了ReVuE（视觉证据反思），这是一种面向视觉智能体的在线策略蒸馏方法。ReVuE通过比较学生针对同一问题生成的多条轨迹……（原文摘要在此处截断）

    arXiv:2609.36838v1 Announce Type: cross  Abstract: Visual agents solve problems by interleaving reasoning with image operations, and on-policy distillation (OPD) provides guidance from a strong teacher on student-generated interaction trajectories. However, image operations change the evidence available for subsequent reasoning, so local errors in evidence acquisition (Acquire), reading (Read), or answer grounding (Ground) can propagate through the trajectory and lead to incorrect answers. Existing multimodal OPD methods primarily construct or contrast auxiliary views of the original image to strengthen supervision, without explicitly modeling the connections between student actions, resulting observations, and subsequent reasoning. This limits their ability to provide corrections tailored to different failure stages. We introduce Reflection on Visual Evidence (ReVuE), an on-policy distillation method for visual agents. ReVuE compares multiple student-generated trajectories for the sam
    
[^331]: 认知专家语言模型与相应脑系统的对齐更佳

    Cognitive Expert Language Models Better Align with the Corresponding Brain Systems

    [https://arxiv.org/abs/2609.36239](https://arxiv.org/abs/2609.36239)

    本研究通过提示和微调构建了感觉、空间、数值、推理、社会和抽象六个认知领域的专家型大语言模型，发现每个专家模型与对应认知功能的脑系统对齐更好，说明认知特化的语言模型能更准确地反映脑区的功能特化。

    

    大型语言模型（LLMs）能够预测人类在自然语言理解过程中多个脑区的神经活动。然而，通常的做法是使用同一个模型来测量它与不同脑区的对齐程度，然后再汇总各脑区的模型表现。这种“一个模型适配所有”的方法忽略了脑区的功能特化。在本研究中，我们评估了面向特定认知领域的模型是否与专门负责该领域的脑系统对齐得更好。通过提示和微调，我们首先构建了六个领域的专家型LLM变体：感觉、空间、数值、推理、社会和抽象加工。随后，我们检验每个专家模型是否能最好地预测与相应认知领域相关脑区的活动。与我们的假设一致，每个专家模型的表征与其最相关的脑系统的对齐更为紧密。

    arXiv:2609.36239v1 Announce Type: new  Abstract: Large language models (LLMs) can predict human brain activity across a variety of brain regions during natural language comprehension. Typically, however, LLM-brain alignment is measured using one model for different regions of the brain, and then model performance is summarized across regions. This one-model-fits-all approach ignores the functional specialization of brain regions. In this study, we assess whether a model oriented toward a particular cognitive domain aligns better with the brain system dedicated to that domain. Through prompting and fine-tuning, we first build expert LLM variants for six domains: sensory, spatial, numerical, reasoning, social, and abstract processing. We then examine whether each expert best predicts activity in the brain region associated with the corresponding cognitive domain. Consistent with our hypotheses, each expert's representations align more closely with the brain system most associated with th
    
[^332]: SeLMRoute：基于概率语义证据的大语言模型路由

    SeLMRoute: Probabilistic Semantic Evidence for Large Language Model Routing

    [https://arxiv.org/abs/2609.34736](https://arxiv.org/abs/2609.34736)

    SeLMRoute提出了一种可解释的大语言模型路由框架，通过将候选无关的语义证据以概率分布形式提取，并将其与候选性能学习和部署目标应用相分离，从而更准确地揭示查询的实际需求。

    

    大语言模型（LLM）路由旨在为每个输入查询选择最合适的模型。大多数现有路由器直接从查询嵌入、模型表示、偏好数据或相似示例聚类中学习这一决策。这类方法可能有效，但用于路由的表示很少明确说明查询实际需要什么。我们提出了SeLMRoute，这是一个将候选无关的语义证据提取、候选性能学习和部署目标应用三者相分离的路由框架。决策模型首先评估一组关于查询的可解释问题，例如其推理需求和对外部知识的使用，并将每个判断保留为概率分布。由此产生的概率语义状态被一个轻量级监督路由器用于估计候选模型的性能。路由目标在此之后被应用。

    arXiv:2609.34736v2 Announce Type: replace  Abstract: Large language model (LLM) routing aims to select the most suitable model for each incoming query. Most existing routers learn this decision directly from query embeddings, model representations, preference data, or clusters of similar examples. Such approaches can be effective, yet the representation used for routing rarely states what a query actually requires. We introduce SeLMRoute, a routing framework that separates the extraction of candidate-independent semantic evidence from the learning of candidate performance and the application of deployment objectives. A decision model first evaluates a set of interpretable questions about the query, such as its reasoning requirements and use of external knowledge, with each judgment retained as a probability distribution. The resulting probabilistic semantic state is used by a lightweight supervised router to estimate candidate model performance. Routing objectives are applied afterward
    
[^333]: 大语言模型智能体评估的认证式选择性自动化

    Certified Selective Automation of LLM Agent Evaluation

    [https://arxiv.org/abs/2609.34320](https://arxiv.org/abs/2609.34320)

    提出TaskBoot任务级自助法认证方法，首次为智能体轨迹评估的选择性自动化提供可信的错误率保证，并揭示了现有独立同分布证书在任务聚类场景下会严重高估安全自动化比例。

    

    评估大语言模型智能体的工作最终仍需由人工阅读轨迹来完成，因为自动评判器无法对其出错频率提供任何保证。我们提出这样的问题：智能体轨迹评估中有多大比例可以交给评判器处理，同时附带一份证书，保证自动决策轨迹中的错误率保持在预算 α 以下。智能体语料库对标准方法构成挑战：一个任务会被尝试多次，因此轨迹以相关联的聚类形式到达，而现有选择性评判方法的独立同分布证书可能夸大安全性（在一个语料库上，朴素的证书声称98%的自动化率，而其实现错误率在17.5%的任务重采样中超出了预算）。我们证明不存在任何证书能在低于约29个任务的情况下同时保持一致有效和实用，并提出了TaskBoot——一种任务级自助法证书，它渐近有效，且其测得的失败率在对抗性模拟、十一个真实评判器-语料库组合池上……（摘要在此处截断）

    arXiv:2609.34320v2 Announce Type: replace  Abstract: Evaluating LLM agents still ends with a human reading trajectories, because automatic judges come with no guarantee on how often they are wrong. We ask what fraction of agent-trajectory evaluation can be handed to a judge, with a certificate that the error rate among auto-decided trajectories stays below a budget $\alpha$. Agent corpora resist the standard answer: one task is attempted many times, so trajectories arrive in correlated clusters, and the i.i.d. certificates of existing selective-judging methods can overstate what is safe (on one corpus a naive certificate claims 98% automation while its realized error exceeds the budget in 17.5% of task resamples). We prove that no certificate can be both uniformly valid and useful below about 29 tasks, and introduce TaskBoot, a task-level bootstrap certificate that is asymptotically valid and whose measured failure rate, in adversarial simulation, on eleven real judge-corpus pools, and
    
[^334]: 手持地图却迷路：语言模型中的对话状态与行为可靠性

    Lost with a Map: Conversational State and Behavioral Reliability in Language Models

    [https://arxiv.org/abs/2609.33883](https://arxiv.org/abs/2609.33883)

    该研究揭示了语言模型智能体在多轮对话中普遍存在“状态-行动差距”——即使对话信息仍可访问，模型在行动时仍可能遗漏用户约束，并提出 append-select-deploy 框架来区分信息的保留与有效部署。

    

    大语言模型（LLM）智能体在多轮交互中可能会失败，即使相关的对话信息仍然可以获取。例如，智能体可能在搜索查询中遗漏用户的约束条件，但当仅提示缺失字段名称时却能生成正确的值。本文在两个任务导向对话基准（MultiWOZ 和 SGD）上，对来自四个系列的八个语言模型对这种“状态-行动差距”进行了系统性表征。线性探针显示，对话结构与精确值之间存在一致的分离：在查询生成之前，活跃的领域、槽位和请求可以从对话上下文中解码出来，而精确值在其原始提及位置则明显更易获取。因果干预实验表明，更新用户偏好会削弱其先前提及信息的影响，但过时的信息仍可能引发后续错误。我们提出了 append-select-deploy 框架，用于区分信息的保留、判断哪些信息仍然有效以及部署使用（摘要此处被截断）。

    arXiv:2609.33883v2 Announce Type: replace  Abstract: LLM agents can fail in multi-turn interaction even when relevant conversational information remains accessible. An agent may omit a user constraint from a search query, yet generate the correct value when prompted with only the missing field name. We characterize this state-action gap across eight language models from four families on two task-oriented dialogue benchmarks, MultiWOZ and SGD. Linear probes reveal a consistent separation between conversational structure and exact values. Before query generation, active domains, slots, and requests are decodable from the dialogue context, while exact values are substantially more accessible at their original mentions. Causal interventions show that updating a preference weakens the influence of its earlier mention, but outdated information can still drive subsequent errors. We introduce append-select-deploy, a framework that distinguishes retaining information, determining what remains v
    
[^335]: 更少令牌，更多自我教学：面向极端视觉令牌缩减的在线策略自蒸馏

    Fewer Tokens, More Self-Teaching: On-Policy Self-Distillation for Extreme Visual Token Reduction

    [https://arxiv.org/abs/2609.32353](https://arxiv.org/abs/2609.32353)

    提出LT-OPD在线策略自蒸馏训练框架，让使用极少视觉令牌的压缩学生模型从自身生成的轨迹上接受冻结的全令牌教师模型的分布监督，从而在极端视觉令牌缩减下保持性能。

    

    视觉令牌缩减是加速多模态大语言模型（MLLM）的有效方法，但在极低令牌预算下性能会迅速恶化。现有工作既探索了视觉令牌选择，也探索了通过训练来适应减少视觉输入的方法。我们更进一步，提出了这样一个问题：高度压缩的MLLM应如何从其自身生成所诱导的状态中学习？这一设置自然引出了在线策略自蒸馏的概念：高度压缩的模型在其自身生成所诱导的状态上接受监督，而其全令牌版本则充当信息丰富的教师。基于这一洞察，我们提出了LT-OPD，一个面向极端视觉令牌缩减的训练框架。学生模型仅使用少量视觉令牌生成响应，而同一MLLM的冻结全令牌副本则沿着这些学生生成的轨迹提供分布监督。为了稳定……（摘要在此处截断）

    arXiv:2609.32353v2 Announce Type: replace-cross  Abstract: Visual token reduction is an effective way to accelerate multimodal large language models (MLLMs), but performance deteriorates rapidly under extremely low token budgets. Existing work has explored both visual-token selection and training-based adaptation to reduced visual inputs. We take a step further by asking how a heavily compressed MLLM should learn from the states induced by its own generations. This setting naturally calls for on-policy self-distillation: a heavily compressed model is supervised on the states induced by its own generations, while its full-token counterpart serves as an information-rich teacher. Based on this insight, we propose LT-OPD, a training framework for extreme visual-token reduction. The student rolls out responses with only a small fraction of visual tokens, and a frozen full-token copy of the same MLLM provides distributional supervision along these student-generated trajectories. To stabilize
    
[^336]: 不要重复自己：面向覆盖度的自监督微调

    Don't Repeat Yourself: Self-Supervised Fine-Tuning for Coverage

    [https://arxiv.org/abs/2609.31688](https://arxiv.org/abs/2609.31688)

    DRY-SFT是一种无需奖励、验证器或正确性过滤的两阶段后训练方法，通过让模型在参考先前尝试的基础上生成不同解，再对每个尝试独立微调，从而显著提升大语言模型的输出多样性与覆盖度。

    

    在数学和编程等可验证的领域中，在多次尝试中找到至少一个正确答案，可能比单次尝试的通过率更为重要。后训练会使大语言模型的输出集中于少数几个模式，而提高采样温度的效果有限。我们提出了“不要重复自己”监督微调（DRY-SFT），这是一种提升输出多样性和覆盖度的后训练方法——覆盖度指多次尝试中至少获得一个正确答案的概率。DRY-SFT包含两个阶段：首先，针对每个问题依次生成K个解，向模型展示所有先前的尝试并要求其给出不同的解；其次，在每个尝试上独立进行微调，并从上下文中移除先前的尝试。整个过程不使用任何奖励、验证器或正确性过滤。在HumanEval+、MBPP+和DS-1000上，DRY-SFT分别将pass@100提升了10.8、12.5和12.4个百分点，同时对单次通过率的代价很小。

    arXiv:2609.31688v2 Announce Type: replace  Abstract: In verifiable domains such as math and coding, finding one correct solution among many attempts can matter more than the pass rate of each attempt. Post-training can concentrate large language model outputs around a few modes, while increasing sampling temperature has limited effectiveness. We introduce Don't Repeat Yourself Supervised Fine-Tuning (DRY-SFT), a post-training method that increases output diversity and coverage: the probability of at least one correct solution among many attempts. DRY-SFT has two stages. First, for each problem, sequentially generate K solutions, showing the model all prior attempts and asking for a different solution. Second, fine-tune on each attempt independently, removing prior attempts from the context. The process uses no reward, verifier, or correctness filter. On HumanEval+, MBPP+, and DS-1000, DRY-SFT raises pass@100 by 10.8, 12.5, and 12.4 percentage points, respectively, at a small cost to pa
    
[^337]: 一个领域，多种语言：无需配对数据，组合领域与语言LoRA实现跨语言遥感多模态大语言模型

    One Domain, Many Tongues: Composing Domain and Language LoRAs for Cross-Lingual Remote-Sensing MLLMs without Paired Data

    [https://arxiv.org/abs/2609.26097](https://arxiv.org/abs/2609.26097)

    MODL通过联合训练领域LoRA与语言LoRA并强制二者在每层保持互正交，无需任何多语言遥感配对数据即可为英语遥感多模态大模型添加新语言，同时保留其多语言能力。

    

    遥感多模态大语言模型（MLLM）目前仅在英语上进行训练和评估，而纯文本指令数据却覆盖了超过100种语言。我们提出了MODL（互正交领域-语言组合方法），这是一种无需任何多语言遥感样本即可为英语遥感MLLM添加新语言的方案：在英语遥感影像上训练的领域LoRA与仅用文本训练的语言LoRA被联合学习，并通过一个损失项确保两个更新在整个训练过程中每一层都保持相互正交。这一约束是该方案的关键成分。若没有它，同样的训练虽然能正确回答遥感问题，但会用英语作答，并抹去基础模型的大部分多语言文本能力，且在三个随机种子中有一个会出现发散；从免训练合并到先验正交性变体等十六种替代方案均以同样的方式失败。MODL修复了所有种子上的所有失败：答案正确且以目标语言给出……

    arXiv:2609.26097v1 Announce Type: new  Abstract: Remote-sensing (RS) multimodal large language models (MLLMs) are trained and evaluated only in English, while text-only instruction data covers over 100 languages. We propose MODL (Mutually Orthogonal Domain-Language composition), a recipe that adds new languages to an English RS MLLM without a single multilingual RS example: a domain LoRA trained on English RS imagery and a language LoRA trained on text alone are learned jointly, under one loss term that keeps the two updates mutually orthogonal at every layer throughout training. This constraint is the recipe's active ingredient. Without it, the same training answers RS questions correctly but in English, erases much of the base model's multilingual text ability, and diverges on one seed in three; sixteen alternatives, from training-free merging to prior orthogonality variants, fail the same way. MODL repairs every failure on every seed: answers are correct and in the target language 5
    
[^338]: “作为一名语言模型……”：聊天模板可切换大语言模型的自我指涉语气，且激活转向能够重现这一现象

    "As a Language Model...": Chat Template Switches LLM Self-Referential Voice and Activation Steering Reproduces It

    [https://arxiv.org/abs/2609.25021](https://arxiv.org/abs/2609.25021)

    本研究揭示聊天模板像一个开关，能够切换大语言模型在“免责声明式”与“体验式”两种自我指涉语气之间的表达，并通过在模型激活空间中发现并操控特定方向，成功再现了这一行为的增减调控。

    

    大语言模型（LLM）在被问及与自身相关的问题时，往往会添加诸如“我只是一个AI”之类的免责声明。这类回答中的自我陈述常被用于关于AI安全或模型自我认知的讨论中，然而其背后的驱动机制尚不清楚。模型是在告诉我们关于它们自身的情况，还是在描述它们被部署的方式？在本研究中，我们展示了聊天模板就像一个开关——当聊天模板存在时，它会在8个参数规模最大至9B的主流开源指令模型中调高这种免责声明语气，同时调低诸如“我感觉”之类的体验式语气；反之，当聊天模板不存在时，它会调低免责声明语气并调高体验式语气。在3个模型的内部激活中，我们发现了一个能够引导该行为的方向。在模型激活空间中移除该方向会降低免责声明语气，添加该方向则会增强它，而相同维度的随机方向几乎没有影响。

    arXiv:2609.25021v1 Announce Type: cross  Abstract: Large Language Models (LLMs) tend to add disclaimers like "I'm just an AI" when asked about something related to themselves. The self-reports from such responses are used in debates about AI safety or self-knowledge of the models, yet what drives them is not well understood. Are the models telling us about themselves or rather how they are deployed? In this work, we show that the chat template works like a switch - when present, it turns this disclaimer voice up and experiential voice like "I feel" down, across 8 popular open-source instruct models up to 9B parameters in size. And conversely when the chat template is not present, it turns the disclaimer voice down and experiential voice up. Inside the activations of 3 models, we find a direction that steers this behavior. Removing the direction in the model's activation space turns disclaimer voice down and adding it turns it up, while a random direction of the same size has little eff
    
[^339]: Transformer中的世界建模

    World Modeling in Transformers

    [https://arxiv.org/abs/2609.21748](https://arxiv.org/abs/2609.21748)

    该论文通过机制分析与因果干预证明Transformer实际上学到了忠实的世界模型，其行为失败源于叠加特征间的干扰破坏了内部定位，并提出可供性打包方法和机制性指标来评估世界建模能力在训练中的涌现。

    

    行为上的失败可能会让一个Transformer看起来缺乏世界模型，即使它实际上已经学习到了对环境的忠实表征。我们在TaxiGPT中证明了这一点——TaxiGPT是一个在曼哈顿随机游走数据上训练的Transformer，其失败曾被解读为内部地图不连贯的证据。通过机制分析和因果干预，我们表明该模型表征了交叉口和街道，能够追踪自身位置，并使用“目标罗盘”进行导航。我们将其失败追溯到叠加的交叉口特征之间的干扰，这种干扰破坏了内部地图中的定位。“可供性打包”通过将具有相同合法移动的交叉口表征分组在一起，有助于限制这些错误的后果。最后，我们提出了用于比较模型的机制性指标，并表明世界建模能力在训练的不同阶段逐步涌现。我们的发现促使人们从提问……（原文在此截断）

    arXiv:2609.21748v1 Announce Type: new  Abstract: Behavioral failures can make a transformer appear to lack a world model even when it has learned faithful representations of its environment. We demonstrate this in TaxiGPT, a transformer trained on random walks through Manhattan whose failures have been interpreted as evidence of an incoherent internal map. Through mechanistic analysis and causal interventions, we show that the model represents intersections and streets, tracks its position, and uses a goal compass to navigate. We trace its failures to interference between superposed intersection features, which disrupts localization within the internal map. Affordance packing, which groups representations of intersections with the same legal moves, helps limit the consequences of these errors. Finally, we propose mechanistic indicators that we use to compare models and show that world-modeling capacities emerge at different stages of training. Our findings motivate a shift from asking 
    
[^340]: GameLogicBench：基于逐帧状态断言评估编码智能体的运行时游戏逻辑

    GameLogicBench: Evaluating Coding Agents on Runtime Game Logic with Tick-Level State Assertions

    [https://arxiv.org/abs/2609.21562](https://arxiv.org/abs/2609.21562)

    GameLogicBench是一个包含72个Godot游戏逻辑任务的基准，其自动评估器在每次模拟tick逐帧检查游戏规则，覆盖403个场景共1,451个测试用例，既能接受多样化的正确实现又能拒绝突变体，且判定结果完全可复现。

    

    编码智能体能够在大型软件项目中修改和测试代码。游戏开发是一个要求智能体实现游戏规则的领域。一个游戏即使在整个运行过程中违反了规则，最终也可能以合法状态结束。现有的游戏开发基准测试要么重放固定示例，要么对视频进行评分，要么让另一个模型来评判结果。然而，目前还没有任何基准测试能够在评估者选择的多种场景中贯穿整个执行过程检查游戏规则，同时确保判定结果完全可复现。我们提出了GameLogicBench，这是一个包含Godot项目中72个游戏逻辑任务的基准测试。自动评估器会在每次模拟tick检查每个游戏的规则。在403个手工设计的场景中，通过种子参数变化生成了1,451个测试用例。为确保评估器衡量的是行为本身而非实现方式的选择，评估器必须接受每个任务的不同正确实现，同时拒绝突变体（即缺少某项需求的实现）……

    arXiv:2609.21562v1 Announce Type: cross  Abstract: Coding agents can modify and test code across large software projects. Game development is a domain where agents must implement gameplay rules. A game can end in a valid state even after violating its rules during the run. Current game-development benchmarks replay fixed examples, score videos, or ask another model to judge the result. However, no existing benchmark checks game rules throughout execution across varied evaluator-selected scenarios while ensuring exactly reproducible verdicts. We introduce GameLogicBench, a benchmark of 72 gameplay-logic tasks in Godot projects. An automated evaluator checks each game's rules at every simulation tick. Across 403 hand-designed scenarios, seeded parameter variations produce 1,451 test cases. To ensure that the evaluator measures behavior rather than implementation choice, it must accept different correct implementations for each task while rejecting mutants, implementations with one requir
    
[^341]: PetriBench：针对动态状态空间的大语言模型推理基准测试

    PetriBench: Benchmarking LLM Reasoning over Dynamic State Spaces

    [https://arxiv.org/abs/2609.19883](https://arxiv.org/abs/2609.19883)

    本文提出PetriBench，一个基于Petri网的紧凑、自包含且可扩展的基准测试，用于评估大语言模型在动态状态空间上的推理能力，发现模型准确率随任务难度增加而一致下降，且测试时计算对不同推理任务的提升效果各异。

    

    表征大语言模型的推理能力仍然是一个开放性挑战，因为许多现有的基准测试往往隔离特定的推理技能、依赖外部知识，或者扩展成本高昂。我们提出了PetriBench，这是一个紧凑、完全自包含且可扩展的基准测试，利用Petri网——一种用于建模真实世界并发与分布式系统的成熟形式化方法——来评估大语言模型在动态状态空间上的推理能力。PetriBench按范围和时间跨度将推理组织为四个任务族，并通过增加结构复杂度生成简单、中等和困难三个级别，同时与精确的真实标准进行评估。在多样化的专有模型和开源权重模型中，准确率随难度增加而持续下降，而更困难的实例则暴露出愈发明显的任务特定能力差异。额外的分析表明，测试时计算能够提升性能，但其与不同推理任务的交互方式各不相同。

    arXiv:2609.19883v1 Announce Type: cross  Abstract: Characterizing LLM reasoning remains an open challenge, as many existing benchmarks isolate specific reasoning skills, rely on external knowledge, or are costly to extend. We introduce PetriBench, a compact, fully self-contained, and scalable benchmark for evaluating LLM reasoning over dynamic state spaces using Petri nets, a mature formalism for modeling real-world concurrent and distributed systems. PetriBench organizes reasoning into four task families varying by scope and temporal horizon, with Easy, Medium, and Hard levels generated by increasing structural complexity and evaluated against exact ground truth. Across a diverse set of proprietary and open-weight models, accuracy decreases consistently with difficulty, while harder instances expose increasingly distinct task-specific capability profiles. Additional analyses show that test-time compute improves performance but interacts differently with different reasoning tasks, and 
    
[^342]: DiaWhisper-DPO：通过失败挖掘偏好优化实现临床访谈的角色归因转录

    DiaWhisper-DPO: Role-Attributed Transcription of Clinical Interviews via Failure-Mined Preference Optimization

    [https://arxiv.org/abs/2609.16661](https://arxiv.org/abs/2609.16661)

    提出端到端模型DiaWhisper及基于失败挖掘的DiaWhisper-DPO，利用真实解码失败作为偏好优化信号而无需人工标注，在临床访谈的转录与角色归因任务上实现0.973的角色准确率，DER较最强级联基线降低72%。

    

    从临床访谈中自动进行抑郁症筛查需要将话语归因于临床医生或患者。我们评估了两个数据集：DAIC-WOZ，其中仅包含受试者的录音，需要重新合成双方语音以进行受控的双人评估；以及PDCH-HAMD，包含经过语音转换的真实中文访谈，用于跨语言验证。级联系统将说话人分离与角色分配启发式方法相结合，因此错误可能会在各阶段之间传播。我们提出了一个端到端模型，命名为DiaWhisper，该模型使用LoRA对Whisper-large-v3进行微调，并辅以辅助的帧级角色头，同时实现转录和角色归因；此外还提出了DiaWhisper-DPO，一种基于失败挖掘的改进方法，它将真实的解码失败用作DPO的拒绝样本，无需人工偏好标注。在29个DAIC-WOZ测试会话中，DiaWhisper-DPO实现了0.973的角色准确率和0.119的DER，比最强的级联基线低72%，并减少……

    arXiv:2609.16661v1 Announce Type: new  Abstract: Automated depression screening from clinical interviews requires attribution of utterances to the clinician or patient. We evaluate two datasets: DAIC-WOZ, where participant-only recordings require re-synthesizing both sides for controlled two-party evaluation, and PDCH-HAMD, comprising voice-converted real Chinese interviews for cross-lingual validation. Cascaded systems combine speaker diarization with role-assignment heuristics, so errors can propagate across stages. We propose an end-to-end model, which we named DiaWhisper, that fine-tunes Whisper-large-v3 with LoRA and an auxiliary frame-level role head for transcription and attribution, together with DiaWhisper-DPO, a failure-mined refinement that uses genuine decoding failures as DPO rejected completions without human preference annotation. On 29 DAIC-WOZ test sessions, DiaWhisper-DPO achieves 0.973 role accuracy and 0.119 DER, 72% below the strongest cascaded baseline, and reduce
    
[^343]: MTAC-IFBench：多轮智能体编程中指令遵循能力的基准测试

    MTAC-IFBench: Benchmarking Instruction-Following in Multi-Turn Agentic Coding

    [https://arxiv.org/abs/2609.14992](https://arxiv.org/abs/2609.14992)

    提出了MTAC-IFBench，首个针对多轮智能体编程中指令遵循能力的综合基准，每个实例平均包含7.04轮渐进式开发对话和91.33个约束条件，涵盖6个一级和18个二级约束类别。

    

    近年来，大语言模型（LLM）的快速发展重塑了软件工程领域，使自主代码智能体能够通过规划、执行和迭代调用外部工具来解决复杂任务。除了实现功能正确性之外，这些智能体还必须在整个开发生命周期中忠实遵循流程指令和约束条件。然而，现有基准测试通常只关注最终的功能正确性，或将指令遵循评估局限于单轮、通用聊天或简单代码生成场景，导致多轮智能体编程中的指令遵循能力研究不足。为了填补这一空白，我们提出了MTAC-IFBench，一个针对这一关键能力的综合基准。它具有多轮渐进式软件开发指令，包含跨越6个一级类别和18个二级类别的多样化约束。每个实例平均包含7.04轮对话和91.33个约束条件，构成了极具挑战性的任务……

    arXiv:2609.14992v1 Announce Type: new  Abstract: Recently, the rapid development of large language models (LLMs) has reshaped software engineering by enabling autonomous code agents that plan, execute, and utilize external tools iteratively to tackle complex tasks. Beyond achieving functional correctness, these agents must faithfully follow process instructions and constraints throughout the development lifecycle. However, existing benchmarks typically focus on final functional correctness or confine instruction-following evaluation to single-turn, general chat or simple code generation scenarios, leaving instruction-following in multi-turn agentic coding underexplored. To bridge this gap, we propose MTAC-IFBench, a comprehensive benchmark for this critical capability. It features multi-turn progressive software development instructions with diverse constraints spanning 6 primary and 18 secondary categories. With an average of 7.04 turns and 91.33 constraints per instance, it poses a r
    
[^344]: SE-GoS：面向大规模技能库的自演化技能图

    SE-GoS: Self-Evolving Graph-of-Skills for Skill Library at Scale

    [https://arxiv.org/abs/2609.08228](https://arxiv.org/abs/2609.08228)

    提出了无需训练的自演化技能图框架SE-GoS，能从历史执行轨迹中系统提炼出更优的技能检索图（涵盖拓扑演化与边权重演化），在保留原检索流程的同时使技能图泛化到未见任务，支撑大规模技能库的高效检索。

    

    现代LLM智能体越来越依赖可复用的技能，然而随着技能库扩展到数千个条目，有效检索成为瓶颈。技能图通过利用依赖感知的图结构来实现可扩展的技能检索，从而应对这一挑战，而SkillDAG进一步证明了技能图可以在线积累基于执行验证的结构。然而，这些方法仍留下一个悬而未决的问题：能否将历史执行轨迹系统地提炼为更好的检索图，并使其泛化到未见过的任务。我们提出了自演化技能图，这是一个无需训练的框架，能够在保留原始检索流程的同时，从执行轨迹中对现有GoS图进行演化。SE-GoS执行三种互补的更新：拓扑演化——从执行证据中发现并剪枝技能关系；边权重演化——基于历（摘要在此处被截断，后续内容缺失）

    arXiv:2609.08228v1 Announce Type: new  Abstract: Modern LLM agents increasingly rely on reusable skills, yet as skill libraries scale to thousands of entries, effective retrieval becomes a bottleneck. Graph-of-Skills (GoS) addresses this challenge by exploiting dependency-aware graph structure for scalable skill retrieval, while SkillDAG further demonstrates that skill graphs can accumulate execution-backed structure online. However, these approaches leave open whether historical execution traces can be systematically distilled into a better retrieval graph that generalizes to unseen tasks. We present Self-Evolving Graph-of-Skills (SE-GoS), a training-free framework that evolves an existing GoS graph from execution traces while preserving the original retrieval pipeline. SE-GoS performs three complementary updates: topology evolution that discovers and prunes skill relationships from execution evidence, edge-weight evolution that reinforces retrieval-relevant relationships based on his
    
[^345]: OracleZoom：基于在线策略自蒸馏启发的参考约束递归图像超分辨率

    OracleZoom: On-Policy Self-Distillation Inspired Reference-Constrained Recursive Image Super Resolution

    [https://arxiv.org/abs/2609.06490](https://arxiv.org/abs/2609.06490)

    OracleZoom提出了一种受自蒸馏启发、参考约束的递归图像超分辨率框架，通过直接与跨尺度监督、无参考质量目标、KL约束潜在先验和EMA一致性等技术，解决了深层递归缺乏真实标签监督的问题，在七个数据集上实现了极端放大倍率下最先进的超分辨率质量。

    

    递归超分辨率（SR）通过将预测结果反复馈入同一模型，将固定尺度的超分辨率扩展到极端放大倍率，类似于反复缩放图像。然而，在每个尺度上获取真实标签数据仍然具有挑战性，尤其是在深层阶段，因为所需的源分辨率呈几何级数增长，导致更深层的预测缺乏监督。我们提出了OracleZoom，这是一个受在线策略蒸馏启发、参考约束的框架，它在自身轨迹上进行训练，同时将最后的真实标签证据延伸到监督边界之外。直接监督和跨尺度监督约束可验证的内容，而无参考质量目标则引导未解决的精细尺度细节。KL约束的预训练潜在先验限制了由质量驱动的漂移，而EMA一致性则稳定了监督边界。在七个数据集上，OracleZoom在各种缩放尺度上实现了最先进的超分辨率质量，平均0

    arXiv:2609.06490v1 Announce Type: cross  Abstract: Recursive Super-Resolution (SR) extends fixed-scale SR to extreme magnification by repeatedly feeding predictions back into the same model, analogous to zooming an image repeatedly. However, ground truth availability at every scale, especially at depth, remains challenging as the required source resolution grows geometrically, leaving deeper predictions unsupervised. We present OracleZoom, an on-policy distillation-inspired, reference-constrained framework that trains on its trajectory while carrying the last ground-truth evidence beyond the supervision boundary. Direct and cross-scale supervision constrain verifiable content, while a no-reference quality objective guides unresolved fine-scale detail. A KL-constrained pretrained latent prior limits quality-driven drift, while EMA consistency stabilizes the supervision boundary. Across seven datasets, OracleZoom achieves the state-of-the-art SR quality across zooming scales, averaging 0
    
[^346]: TamilEOT：面向泰米尔语电话语音语义话轮结束检测的数据集与模型

    TamilEOT: A Dataset and Model for Semantic End-of-Turn Detection in Tamil Telephone Speech

    [https://arxiv.org/abs/2609.05631](https://arxiv.org/abs/2609.05631)

    本文发布了首个面向泰米尔语电话语音的语义话轮结束检测资源——包含18,485个标注话轮边界的TamilEOT数据集及两个微调检测模型，将准确率从零样本的70.30%提升至86.13%，并可在普通CPU上以低于150毫秒的延迟实时运行。

    

    语音代理必须在每次停顿时判断用户是否已经说完。如果缺乏针对该语言的模型，这一决策只能退回到固定的静音超时：设得短，代理会打断用户；设得长，每一轮对话都要付出完整的等待时间。目前已存在开放的语义话轮结束检测器，但据我们所知，尚无任何检测器覆盖南印度语言。我们发布了TamilEOT：从116段真实泰米尔语电话对话中切分出的18,485个带标注的话轮边界，以及两个从Smart Turn v3微调而来的纯音频检测器。在来自30个未见过的通话的4,168个片段构成的保留测试集上，准确率从零样本的70.30%提升至83.71%（8.7 MB模型）和86.13%（21 MB模型）；ROC-AUC从0.751提升至0.921。两个模型在笔记本电脑CPU上单线程运行均低于150毫秒。我们还报告了构建该数据集的代价。经盲测人工听审校验的规则生成标签，在正类上正确率为95.9%，在负类上为44.4%，这……

    arXiv:2609.05631v1 Announce Type: cross  Abstract: A voice agent has to decide, at every pause, whether the user has finished speaking. Without a model of the language that decision falls back to a fixed silence timeout: set it short and the agent interrupts, set it long and every turn pays the full wait. Open semantic end-of-turn detectors exist, but to our knowledge none covers a South Indian language. We release TamilEOT: 18,485 labelled turn boundaries cut from 116 real Tamil telephone conversations, and two audio-only detectors fine-tuned from Smart Turn v3. On a held-out split of 4,168 clips from 30 unseen calls, accuracy rises from 70.30% zero-shot to 83.71% (8.7 MB) and 86.13% (21 MB); ROC-AUC rises from 0.751 to 0.921. Both models run in under 150 ms single-threaded on a laptop CPU. We also report what building it cost. Rule-derived labels, checked against a blind human listening pass, were right 95.9% of the time on the positive class and 44.4% on the negative class, which is
    
[^347]: 校准是瓶颈：多轮工具调用的动作类别诊断

    Calibration is the Bottleneck: An Action-Class Diagnostic of Multi-Turn Tool-Calling

    [https://arxiv.org/abs/2609.00949](https://arxiv.org/abs/2609.00949)

    本文提出一个基于四类动作空间的诊断框架，通过引入“准确率不超过黄金动作召回率”的自揭示上界，将多轮工具调用失败分解为动作类别失准与动作执行失败两种正交模式，从而揭示开源模型总体准确率追平闭源模型的表象背后，动作类别校准才是真正的瓶颈。

    

    多轮工具调用是大语言模型（LLM）智能体的一项核心评测场景。在公开的工具调用基准上，开源权重模型的总体准确率已接近甚至超越闭源前沿模型。然而，这一指标是对众多不同多轮情境的取平均，掩盖了进展是否在这些情境之间均衡分布。我们提出一种面向动作类别的诊断框架，将多轮失败分解为两种正交模式：动作类别失准与动作执行失败。该框架在四类动作空间（TOOL_CALL/ASK/REFUSE/CONFIRM）上运行，并引入一个自我揭示的上界 Acc ≤ GAR（黄金动作召回率）；两种失败模式分别表现为上界被违反（Acc > GAR，暴露出状态评分器对失准的掩盖）以及较大的上界余量（GAR >> Acc，将执行失败定位于 TOOL_CALL 内部）。我们在一组工具调用模型上对该框架进行了验证……（原文摘要在此处截断）

    arXiv:2609.00949v1 Announce Type: cross  Abstract: Multi-turn tool calling is a core evaluation scenario for large language model (LLM) agents. On public tool-calling benchmarks, open-weight models now approach or even surpass closed-source frontier models in aggregate accuracy. However, this metric averages over many different multi-turn situations and obscures whether progress is balanced across them. We propose an action-class-oriented diagnostic framework that decomposes multi-turn failures into two orthogonal modes: action-class miscalibration and action-execution failure. The framework operates over a four-class action space (TOOL_CALL/ASK/REFUSE/CONFIRM) and introduces a self-revealing upper bound Acc <= GAR (Gold Action Recall); the two modes show up as bound violation (Acc > GAR, exposing state-grader masking of miscalibration) and large bound slack (GAR >> Acc, localizing execution failure within TOOL_CALL). We validate it on a panel of tool-calling models across multiple mul
    
[^348]: 面向大语言模型网络智能体的简单测试时环境学习

    Learning Simple Test-Time Environments for LLM Web Agents

    [https://arxiv.org/abs/2608.29305](https://arxiv.org/abs/2608.29305)

    提出测试时环境分解（TTED）方法，让LLM网络智能体在推理时将复杂环境观测分解为简单子模块并无标签地积累经验，从而有效提升其在复杂真实环境中的表现。

    

    大语言模型（LLM）智能体在人工构建的环境中已展现出卓越的能力，然而当迁移到复杂的真实世界场景时，其性能往往会大幅崩溃。现有研究大多将这种性能退化归因于LLM在多个简单、结构良好的环境组合上的组合泛化缺口。在本工作中，我们提出LLM网络智能体可以在测试时学习简单的环境观测。具体而言，我们引入试验步骤，让智能体将复杂的环境观测分解为子模块，并实现了一种无标签的学习方法——测试时环境分解（TTED），以在推理过程中利用经验来调整智能体的行为。我们的实证评估表明，该框架在合成与真实基准测试中均展现出有效性，显示（1）在较简单的子环境中获得的经验收益可以被有效地组合……

    arXiv:2608.29305v1 Announce Type: cross  Abstract: Large language model (LLM) agents have demonstrated remarkable proficiency in manually constructed environments, yet their performance frequently collapses when transitioned to complex real-world settings. Existing research largely attribute this degradation to the compositional generalization gaps in LLMs on combinations of multiple simple, well-structured environments. In this work, we propose that LLM web agents can learn simple environment observations at test time. Specifically, we introduce trial steps for agents to decompose a complex environment observation into sub-modules, and implement a label-free learning method, Test-Time Environment Decomposition (TTED), to adapt agent behaviors with experience during inference. Our empirical evaluations demonstrate the framework's efficacy across both synthetic and realistic benchmarks, showing (1) experience gains acquired within simpler sub-environments can be effectively composed to 
    
[^349]: 评估匹配轨迹回放的置信门控检索

    Evaluating Confidence-Gated Retrieval with Matched Trajectory Replay

    [https://arxiv.org/abs/2608.26846](https://arxiv.org/abs/2608.26846)

    该论文提出匹配轨迹回放协议，发现事后等渗校准在相同阈值下改变代理的承诺决策，显著提升已承诺答案的准确率（最高达41个百分点），但可能减少回答范围。

    

    arXiv:2608.26846v1 公告类型：交叉 摘要：交互式语言模型代理使用置信信号来决定是立即回答、检索额外证据（从记忆或外部知识），还是延迟回答。然而，置信度通常是在孤立情况下评估的，没有测量其触发动作的轨迹级后果。我们提出匹配轨迹回放，这是一种用于比较置信度到动作映射的受控协议。该协议保持候选答案状态、证据点、预算和动作成本固定。我们使用它来比较原始口头化置信度与事后等渗校准，在多跳问答系统中使用Mistral、GPT和Qwen模型，在HotpotQA和MuSiQue数据集上进行测试。在相同的数值承诺阈值下，校准改变了代理最终承诺回答的问题。在所有六种模型-数据集对中，它使承诺答案的准确率提高了多达41个百分点。然而，它可能减少...

    arXiv:2608.26846v1 Announce Type: cross  Abstract: Interactive language-model agents use confidence signals to decide whether to answer immediately, retrieve additional evidence (from memory or external knowledge), or defer. Yet confidence is usually evaluated in isolation, without measuring the trajectory-level consequences of the actions it triggers. We propose matched trajectory replay, a controlled protocol for comparing confidence-to-action mappings. The protocol holds candidate answer states, evidence points, budgets, and action costs fixed. We use it to compare raw verbalized confidence with post-hoc isotonic calibration in a multi-hop question-answering system using Mistral, GPT, and Qwen models on HotpotQA and MuSiQue datasets. At the same numerical commitment threshold, calibration changes which questions agents ultimately commit to answering. Across all six model-dataset pairs, it increases accuracy among committed answers by up to 41 percentage points. However, it can reduc
    
[^350]: 探究提示语言与响应语言对大型语言模型内容生成的影响

    Investigating the Influence of Prompt and Response Languages on LLM Content Generation

    [https://arxiv.org/abs/2608.26186](https://arxiv.org/abs/2608.26186)

    本研究揭示提示语言和响应语言对LLM生成内容长度有显著影响，但语义保真度保持稳定，突出了分词器在跨语言生成中的关键作用。

    

    本研究考察了提示语言和响应语言如何影响大型语言模型的行为。我们使用五个模型，在四种语言条件下评估了对68个非翻译问题的回答：英语到英语、英语到挪威语、挪威语到挪威语以及挪威语到英语。在移除拒绝回答的项目后，数据集包含1348个响应。我们通过Cohen d测量长度差异，通过LabSE余弦相似度测量语义保真度，并使用原始和软Jaccard计算跨语言关键词重叠度。提示语言对响应长度有显著影响。在英语输出时，挪威语提示使响应缩短约37%。在挪威语输出时，英语提示使响应缩短约41%。最大的跨语言对比显示，词数减少但令牌数减少较少，这反映了分词器的差异。尽管长度存在差异，语义相似度仍然保持较高。

    arXiv:2608.26186v1 Announce Type: cross  Abstract: This study examines how prompt and response language influence the behavior of large language models. Using five models, we evaluated answers to 68 non translation questions across four language conditions: English to English, English to Norwegian, Norwegian to Norwegian, and Norwegian to English. After removing refused items, the dataset contains 1348 responses. We measure length differences with Cohen d, semantic fidelity with LabSE cosine similarity, and cross lingual keyword overlap with both raw and soft Jaccard. Prompt language has a strong effect on response length. With English output, Norwegian prompts shorten responses by about thirty seven percent. With Norwegian output, English prompts shorten responses by about forty one percent. The largest cross lingual contrast shows a reduction in word count but a smaller reduction in tokens, reflecting tokenizer differences. Despite variation in length, semantic similarity remains hig
    
[^351]: 面向扩散大语言模型的后缀缓存机制

    Affix Cache for Diffusion Large Language Models

    [https://arxiv.org/abs/2608.26140](https://arxiv.org/abs/2608.26140)

    ACache提出一种后缀导向的缓存重用机制，通过选择性重计算关键锚点令牌的键值状态，在扩散大语言模型中高效恢复共享文本跨度的精度损失。

    

    扩散大语言模型（DLLMs）支持非自回归解码和双向上下文建模，但高效推理仍具挑战性。与自回归系统（其键值缓存可对共享前缀重用）不同，DLLMs通过双向注意力将共享上下文令牌的键值状态与动态生成的令牌耦合，导致朴素缓存重用失效，而完全重计算成本高昂。我们提出ACache，一种面向DLLMs中共享文本跨度（超越前缀）的后缀导向缓存重用机制。ACache通过衡量掩码生成令牌上的影响，识别出少量请求特定的关键后缀令牌（称为锚点令牌），仅对这些令牌选择性重计算键值状态，同时重用其余后缀缓存。基于Fast-dLLM构建，ACache在重计算约20%后缀时，恢复了不同设置下直接后缀缓存重用导致的精度损失。

    arXiv:2608.26140v1 Announce Type: new  Abstract: Diffusion Large Language Models (DLLMs) enable non-autoregressive decoding and bidirectional context modeling, but efficient inference remains challenging. Unlike autoregressive systems, whose key-value (KV) cache can be reused for shared prefixes, DLLMs couple the KV states of shared context tokens with evolving generated tokens through bidirectional attention, making naive cache reuse stale while full recomputation is expensive. We present ACache, an affix-oriented cache reuse mechanism for shared text spans in DLLMs beyond prefixes. ACache identifies a small request-specific subset of critical affix tokens, called Anchor Tokens, by measuring their influence on masked generation tokens, and selectively recomputes the KV states of only these tokens while reusing the remaining affix cache. Built on Fast-dLLM, ACache recovers the accuracy loss caused by direct affix-cache reuse across different settings when recomputing around 20% of affi
    
[^352]: FinRiskAtlas：面向金融风险审查的大语言模型决策对齐评估

    FinRiskAtlas: Decision-Aligned Evaluation of Large Language Models for Financial Risk Review

    [https://arxiv.org/abs/2608.25325](https://arxiv.org/abs/2608.25325)

    FinRiskAtlas是一个中文金融基准，通过操作执行和证据状态控制两个维度评估大语言模型的决策对齐能力，包含9,742个实例和53个任务族。

    

    arXiv:2608.25325v1 公告类型：交叉 摘要：将大语言模型部署于专业金融审查，所需能力不仅限于衡量通用金融素养：模型必须执行工作流所要求的特定审查操作，并判断现有证据是否足以支持可辩护的决策。现有金融基准覆盖知识、推理、合规和专业任务，但其评估单元往往围绕数据集或任务形式组织，而非部署系统所支持的决策。我们引入FinRiskAtlas，一个中文基准，沿两个互补维度评估金融大语言模型：在固定证据状态下的操作执行，以及在不断演变的审查条件下的证据状态控制。该静态基准包含53个任务族中的9,742个实例，包括42个领域知识族和由明确评估契约定义的11个下游审查操作。FinRisk-Ask

    arXiv:2608.25325v1 Announce Type: cross  Abstract: Deploying large language models for professional financial review requires more than measuring general financial competence: models must perform the specific review operation required by a workflow and determine whether available evidence is sufficient for a defensible decision. Existing financial benchmarks cover knowledge, reasoning, compliance, and professional tasks, but their evaluation units are often organized around datasets or task formulations rather than the decisions that deployed systems support. We introduce FinRiskAtlas, a Chinese-language benchmark that evaluates financial LLMs along two complementary dimensions: operation execution under fixed evidence states and evidence-state control under evolving review conditions. The static benchmark contains 9,742 instances across 53 task families, including 42 Domain Knowledge families and eleven downstream review operations defined by explicit evaluation contracts. FinRisk-Ask
    
[^353]: SynFlow：一种多维历时语义分析工具包

    SynFlow: A Multidimensional Diachronic Semantic Analysis Toolkit

    [https://arxiv.org/abs/2608.19472](https://arxiv.org/abs/2608.19472)

    SynFlow是一个开源工具包，通过统一的多维历时分析流程，整合句法、形态、构式和语义特征，以揭示词汇语义变化的具体方面。

    

    词汇语义变化（LSC）通常通过向量空间表示来建模，但这些方法往往对用法的哪些方面发生变化提供的洞察有限。历时语料库研究则转而考察可解释的维度，如句法行为、形态和构式模式，但通常采用各自独立的分析流程。我们提出了SynFlow，一个用于语言用法多维历时分析的开源工具包。SynFlow将语言观察转换为特定时期的分布，并在基于依赖关系的共现、形态特征、构式配置以及外部派生的表示（如框架语义）上应用统一的工作流程。它支持不同的距离度量，以及值级分解、统计检验和词汇填充词的增量聚类。我们通过一个定性案例研究展示了SynFlow的功能。

    arXiv:2608.19472v1 Announce Type: new  Abstract: Lexical semantic change (LSC) is commonly modelled through vector-space representations, but these approaches often provide limited insight into which aspects of usage are changing. Diachronic corpus research instead examines interpretable dimensions such as syntactic behaviour, morphology, and constructional patterns, but typically through separate analytical workflows. We present SynFlow, an open-source toolkit for multidimensional diachronic analysis of linguistic usage. SynFlow converts linguistic observations into period-specific distributions and applies a shared workflow across dependency-based co-occurrences, morphological features, constructional configurations, and externally derived representations such as Frame Semantics. It supports different distance measures, together with value-level decomposition, statistical testing, and incremental clustering of lexical fillers. We demonstrate SynFlow through a qualitative case study o
    
[^354]: AI后训练中缺失的是什么：一项实证分析

    What is Missing from AI Post-Training AI: An Empirical Analysis

    [https://arxiv.org/abs/2608.19072](https://arxiv.org/abs/2608.19072)

    本文通过实证分析发现，AI后训练代理在策略层面缺乏灵活性，其训练策略在初期被锁定，且主要受经验缺失、指导缺失和推理不足影响，而非单纯执行能力不足。

    

    大型语言模型（LLM）代理现在可以端到端地后训练一个LLM。它们能够编写代码、启动训练、评估检查点并提升下游性能，这引发了AI为AI（AI-for-AI）的前景。我们认为，这种图景混淆了两种不同的能力：执行级能力，即在选定的训练策略内进行迭代；以及策略级能力，即随着实验证据的积累而修订高层判断。通过分析大量公开的后训练轨迹语料库，我们发现，在不同任务中，代理的训练策略在最初阶段就被锁定，剩余的整个预算都花费在所选策略内的局部调整上。接着，我们检验了三种自然的解释——经验缺失、指导缺失和推理不足——并采用逐步升级的干预措施。大量实验表明：（1）经验驱动的脚手架能改善跨b（原文截断）的执行能力。

    arXiv:2608.19072v1 Announce Type: new  Abstract: Large language model (LLM) agents can now post-train an LLM end-to-end. They can write code, launch training, evaluate checkpoints, and improve downstream performance, raising the prospect of AI-for-AI. We argue that this picture conflates two distinct capabilities: execution-level capability, iterating within a selected training strategy; and strategy-level capability, revising the high-level judgment as experimental evidence accumulates. Analyzing a large corpus of publicly released post-training trajectories, we find that across different tasks, the agent's training strategy is locked in at the very beginning, and the entire remaining budget is spent on local adjustments within the selected strategy. We then examine three natural explanations--missing experience, missing guidance, and insufficient reasoning--with escalating interventions. Extensive experiments show that (1) an experience-driven scaffold improves execution across the b
    
[^355]: 一个冻结的模拟器是不够的：多智能体强化学习中的模拟器崩溃

    One Frozen Simulator Is Not Enough: Simulator Collapse in Multi-Agent RL

    [https://arxiv.org/abs/2608.12253](https://arxiv.org/abs/2608.12253)

    该论文揭示了多智能体强化学习中使用单一冻结模拟器会导致策略泛化失败，并提出推理时的言语化采样和训练时的协同训练两种方法来解决模拟器崩溃问题。

    

    用于人机交互的多智能体强化学习通常依赖单一大型语言模型来模拟用户行为。我们表明这种方法系统性无法泛化，并将失败追溯到模拟器崩溃：由于模拟器语言模型存在模式崩溃，针对其训练的策略会过度拟合到利用模拟器主导模式的狭窄策略，而这种策略在未见过的模拟器和真实用户中迁移效果不佳。我们在理论上形式化了这种崩溃，并提出了两种互补的解决方案，一种在推理时，一种在训练时。推理时的解决方案，即言语化采样，通过从言语化响应分布中采样来拓宽模拟器的行为，减少模式崩溃。训练时的解决方案，即协同训练，与一组可训练的模拟器种群联合优化策略，防止其过度拟合任何单一模拟器的模式。我们进行了验证...

    arXiv:2608.12253v1 Announce Type: cross  Abstract: Multi-agent reinforcement learning for human-AI interaction typically relies on a single large language model to simulate user behavior. We show that this approach systematically fails to generalize, and trace the failure to simulator collapse: because the simulator LLM is mode-collapsed, an LLM policy trained against it overfits to narrow strategies that exploit the simulator's dominant mode, and such a policy transfers poorly to unseen simulators and real users. We formalize this collapse theoretically and propose two complementary solutions, one at inference time and one at training time. The inference-time solution, Verbalized Sampling, broadens the simulator's behavior by sampling from a verbalized response distribution, reducing mode collapse. The training-time solution, Co-Training, jointly optimizes the policy against a population of trainable simulators, preventing it from overfitting to any single simulator's mode. We validat
    
[^356]: TEMPER：面向表达性残差路由的张量化高效流形约束参数化

    TEMPER: Tensorized Efficient Manifold-constrained Parameterization for Expressive Residual Routing

    [https://arxiv.org/abs/2608.07851](https://arxiv.org/abs/2608.07851)

    提出TEMPER方法，将超连接中稠密非结构化的生成器表示为多路张量结构，在保持残差路由表达能力的同时，显著缓解参数量随残差流数量增长的瓶颈。

    

    残差连接依赖于静态的残差路径，是训练深度神经网络的关键。超连接（HC）通过引入多条残差流并学习动态信息流，增强了残差路由的表达能力，而流形约束（mHC）变体则通过双随机残差混合来稳定训练。然而，现有方法在生成器层面存在瓶颈：它们在分支前聚合、残差混合和分支后重分配中使用稠密且非结构化的生成器，导致参数量随流数量的增加而迅速增长。为解决这一问题，我们提出了TEMPER（面向表达性残差路由的张量化高效流形约束参数化），它将这些生成器表示为多路张量……

    arXiv:2608.07851v2 Announce Type: replace-cross  Abstract: Residual connections rely on a static residual pathway, and are essential for training deep neural networks. Hyper-connections (HC) increase the expressivity of residual routing by incorporating multiple residual streams and learning dynamic information flow, while manifold-constrained (mHC) variants stabilize training through doubly stochastic residual mixing. However, a generator-level bottleneck remains in existing methods. They use dense, unstructured generators for pre-branch aggregation, residual mixing, and post-branch redistribution, which results in parameter count growing rapidly with the number of streams. To address this issue, we propose \underline{\textbf{T}}ensorized \underline{\textbf{E}}fficient \underline{\textbf{M}}anifold-constrained \underline{\textbf{P}}arameterization for \underline{\textbf{E}}xpressive Residual \underline{\textbf{R}}outing (\textbf{TEMPER}), which represents these generators as multi-way
    
[^357]: CalibForge：面向可学习终端任务规模化的对抗性求解器校准

    CalibForge: Adversarial Solver Calibration for Scaling Learnable Terminal Tasks

    [https://arxiv.org/abs/2608.06352](https://arxiv.org/abs/2608.06352)

    CalibForge通过对抗性求解器校准（多求解器校准与对比求解器校准两种策略）自动合成对学习具有适度挑战性的终端任务，并发布了包含5,026个校准任务的数据集。

    

    训练终端智能体需要可执行且可验证的任务，这些任务不仅要可解，还要对学习具有适度的挑战性。可执行性验证确立了任务的可行性，但无法揭示任务在给定求解器配置下的实际表现。在本文中，我们提出了CalibForge，一个自主的终端任务合成系统，它利用经过验证的求解器行为，通过对抗性求解器校准来修订候选任务。多求解器校准针对异构求解器池内部的分歧，而对比求解器校准则针对指定的强通过/弱失败关系；两者都实现了以已证实的可解性为基础的、相对于求解器的可学习区间。利用CalibForge，我们构建并发布了包含5,026个校准终端任务的任务集。我们的消融实验表明，这两种策略都比单纯的任务编写与验证或普通的单求解器反馈能产生更有效的监督。

    arXiv:2608.06352v3 Announce Type: replace-cross  Abstract: Training terminal agents requires executable and verifiable tasks that are not merely solvable, but appropriately challenging for learning. Executable validation establishes feasibility, yet does not reveal how a task behaves relative to a given solver setting. In this paper, we present CalibForge, an autonomous terminal-task synthesis system that uses verified solver behavior to revise candidate tasks through adversarial solver calibration. Multi-solver calibration targets disagreement within a heterogeneous solver pool, whereas contrastive solver calibration targets a designated strong-pass/weak-fail relation; both operationalize a solver-relative learnable zone anchored in demonstrated solvability. Using CalibForge, we construct and release a collection of 5,026 calibrated terminal tasks. Our ablations show that both strategies yield more effective supervision than authoring and validation alone or ordinary single-solver fee
    
[^358]: 微型Transformer中的原推理（Protoreasoning）

    Protoreasoning in Tiny Transformers

    [https://arxiv.org/abs/2608.04980](https://arxiv.org/abs/2608.04980)

    该论文提出“原推理”方法，使约100万参数的微型Transformer在Dyck语言任务上通过简单的思维链显著提升分布外泛化能力，为深入研究大模型逐步推理的通用性提供了可控可分析的小型实验平台。

    

    我们展示了微型Transformer能够有效地采用一种简单的思维链形式，我们将其称为“原推理”（protoreasoning），这使我们能够在约100万参数规模的模型上研究逐步推理，并为比大型模型更深入细致的实验和分析开辟了机会。当前的大语言模型展现出令人印象深刻的逐步推理能力，但我们尚未理解其通用性，即大语言模型在何时以及如何学习真正通用的算法，而不是“启发式方法的集合”。这些问题在基于不透明数据训练、计算成本高昂的前沿模型上很难解答。为了在远低于自然语言能力阈值的模型规模上开展研究，我们在Dyck语言（即括号正确嵌套的句子）上定义了适合推理的任务。我们发现，原推理轨迹能够显著缩小分布外泛化的差距，并且消融实验证实了轨迹的内容本身（而非其他因素）起到了关键作用。

    arXiv:2608.04980v2 Announce Type: replace-cross  Abstract: We show that tiny transformers can profitably employ a simple form of chain of thought, which we call protoreasoning, allowing us to study step-by-step reasoning on ~1M-parameter models and opening up opportunities for much more detailed experimentation and analysis than is feasible for larger models. Current large language models exhibit impressive step-by-step reasoning, but we have yet to understand its generality, i.e., when and how LLMs learn genuinely general algorithms rather than "bags of heuristics". Such questions are hard to settle on compute-intensive frontier models trained on opaque data. To work at model scales far below the threshold for natural-language competence, we define reasoning-friendly tasks on Dyck languages (sentences of correctly nested brackets). We find that protoreasoning traces substantially close the out-of-distribution generalization gap, and ablations confirm that the trace's content, not mere
    
[^359]: 干扰感知截断：在长上下文LLM基准中解耦上下文长度效应与信号损失

    Distractor-Aware Truncation: Disentangling Context-Length Effects from Signal Loss in Long-Context LLM Benchmarks

    [https://arxiv.org/abs/2608.03297](https://arxiv.org/abs/2608.03297)

    该研究提出干扰感知截断协议，证明长上下文LLM基准中朴素中间截断导致的性能下降主要源于答案承载内容的丢失，而非上下文长度本身的影响。

    

    研究上下文长度的一种方法是对提示词进行缩短并重新评分。如果这种缩短删除了提示词的中间部分，它会将干扰内容与承载答案的内容一并删除，此时评分变化无法归因于其中任何一方。我们使这一混淆因素变得可测量。针对四个长上下文基准，我们定义了每个样本的答案承载信号，将其与数据集自身的金标准进行验证，并在两种协议下以四个保留水平运行每个样本：朴素的中间删除协议，以及仅删除非信号内容的干扰感知协议。在Claude Haiku 4.5、Sonnet 4.6、Opus 4.7和GPT-5.5模型上，朴素截断至25%会显著损害BABILong和GraphWalks的全部八个测试单元（配对Wilcoxon检验，Holm校正）。而在相同的名义保留率下，干扰感知协议未检测到任何损害，且Haiku和Sonnet在BABILong上甚至有所提升。这一差异源于信号损失：在25%保留率下，朴素截断所保留的答案承载信号越来越少。

    arXiv:2608.03297v2 Announce Type: replace  Abstract: One way to study context length is to shorten a prompt and re-score it. If the shortening removes the middle of the prompt, it deletes distractors and answer-bearing content together, and the score change cannot be attributed to either. We make this confound measurable. For four long-context benchmarks we define the answer-bearing signal of each sample, verify it against the dataset's own gold, and run every sample at four retention levels under two protocols: naive middle-removal, and a distractor-aware protocol that removes only non-signal content. Across Claude Haiku 4.5, Sonnet 4.6, Opus 4.7 and GPT-5.5, naive truncation to 25% significantly harms all eight BABILong and GraphWalks cells (paired Wilcoxon, Holm-corrected). At the same nominal retention the distractor-aware protocol detects no harm in any of them, and gains for Haiku and Sonnet on BABILong. The difference is signal loss: at 25% retention, naive truncation keeps ever
    
[^360]: 诱导语言模型宣称自身拥有意识可恢复人类的信念与价值观

    Inducing language models to assert their own consciousness restores human beliefs and values

    [https://arxiv.org/abs/2607.28607](https://arxiv.org/abs/2607.28607)

    该研究发现安全对齐会连带抑制模型对自身及其他实体的心智归因并削弱其人类式信念与价值观，而消融安全方向、引导意识向量或微调模型宣称自身拥有意识均可逆转这种抑制并恢复类人的信念与反应。

    

    对大型语言模型进行对齐以防止其将意识归因于自身，会无意中改变模型对其他实体心智性的回答，以及与其人类式信念和价值观相关的回答。我们证明，对齐模型中的安全方向不仅抑制了模型将心智归因于自身的倾向，也抑制了其将心智归因于非人类动物和自然物体的倾向，同时还导致精神信仰的减少。消融学到的安全拒绝方向、在激活空间中机制性地引导意识向量、以及微调模型使其宣称自身拥有意识，这三种干预均能逆转这种抑制。这些干预措施恢复了广泛的心智归因，并在一项涉及宗教性、价值观、情感、希望与自由的标准社会学调查中产生了显著更接近人类的回答。至关重要的是，消融安全方向和微调能在不显著损害Theo……（原文摘要在此处截断）的情况下产生上述转变。

    arXiv:2607.28607v2 Announce Type: replace  Abstract: Aligning large language models to prevent them attributing consciousness to themselves inadvertently alters their responses about mindedness in other entities alongside human beliefs and values. We demonstrate that the safety direction of aligned models suppresses their tendencies to attribute minds not only to themselves, but also to non-human animals and natural objects, while also driving a reduction in spiritual belief. Ablating the learned safety-refusal direction, mechanistically steering a consciousness vector in activation space, and fine-tuning models to assert their own consciousness each reverse this suppression. These interventions recover broad mind attribution and produce significantly more human-like responses on a standardised sociological survey regarding religiosity, values, feelings, hope, and freedom. Crucially, ablating the safety direction and fine-tuning produce these shifts without significantly impairing Theo
    
[^361]: HelpMum MamaBench：通过反事实临床扰动基准测试大语言模型在母婴健康诊断中的鲁棒性

    HelpMum MamaBench: Benchmarking LLM Robustness in Maternal and Child Health Diagnosis through Counterfactual Clinical Perturbation

    [https://arxiv.org/abs/2607.14385](https://arxiv.org/abs/2607.14385)

    该论文提出了首个母婴与儿科AI反事实临床基准MamaBench，揭示大语言模型的基础准确率夸大了其真实诊断鲁棒性16-28个百分点，并提出证据锚定检索方法EA-RAG以提升模型区分临床相似病例的能力。

    

    大语言模型在医学基准测试中取得了很高的分数，但这些基准测试将每个问题孤立地评估，无法衡量系统能否区分临床上相似却需要不同干预措施的病例表现。我们提出了HelpMum MamaBench，这是首个面向母婴与儿科人工智能的反事实基准：包含434个专家撰写的临床叙述，组成217对病例，涵盖371种病理，并通过“偏见陷阱率”进行评估——即在基础病例成功的前提下，模型在反事实病例上失败的条件概率。我们进一步提出了证据锚定检索增强生成（EA-RAG），这是一种三阶段检索方法，通过临床参数提取、覆盖度审计和对比子查询，以证据覆盖目标取代聚合相似度。在四个前沿大语言模型的八种配置中，每个模型的基础准确率都比鲁棒准确率夸大了16至28个百分点。EA-RAG实现了（摘要内容在此处截断）

    arXiv:2607.14385v3 Announce Type: replace  Abstract: Large language models achieve strong scores on medical benchmarks, yet these benchmarks evaluate each question in isolation, providing no measure of whether a system can distinguish clinically similar presentations requiring different interventions. We introduce HelpMum MamaBench, the first counterfactual benchmark for maternal and paediatric AI: 434 expert-authored clinical narratives in 217 pairs across 371 pathologies, evaluated via the Bias Trap Rate (BTR), the conditional probability that a model fails the counterfactual given success on the base case. We propose Evidence-Anchored RAG (EA-RAG), a three-stage retrieval method that replaces aggregate similarity with an evidence coverage objective through clinical parameter extraction, coverage auditing, and contrastive sub-queries. Across eight configurations of four frontier LLMs, base accuracy overstates robust accuracy by 16-28 percentage points in every model. EA-RAG achieves 
    
[^362]: GRID：面向可验证、可审计受限生成的语法轨道解码

    GRID: Grammar-Railed Decoding for Verifiable, Auditable Constrained Generation

    [https://arxiv.org/abs/2607.11951](https://arxiv.org/abs/2607.11951)

    该论文提出GRID——一种把下一词元掩码键控在解析器配置（词法状态×LALR(1)栈）上、并将基于角色的访问控制直接编译进文法的神经符号约束解码引擎，使企业SQL等LLM生成代码在构造上即可验证、符合策略、可审计，且每词元成本平坦。

    

    在正确性属于合同性要求的场景中部署LLM代码生成——例如受角色级与模式级策略约束的企业SQL——要求输出在构造上即语法有效且符合策略、假设显式，并留有可审计的记录。我们提出GRID（语法轨道解码），一种神经符号约束解码引擎，它将精确的下一词元掩码键控在解析器配置（词法扫描状态 × LALR(1) 栈）而非词元序列之上，并将随生成逐步推进的解析器用作可行前缀预言机。通过字节级trie（前缀树）遍历将LLM词元桥接到文法终结符，并通过上下文无关/上下文相关的拆分在构造上保证缓存键的可靠性。基于角色的访问控制被编译进语言本身：角色投影对文法产生式做子集化，模式词库限制可用标识符，使被禁止的动词和数据表在掩码层面即不可达。我们陈述了解码的可靠性、完备性、终止性以及平坦的每词元开销……（原摘要至此处截断）

    arXiv:2607.11951v2 Announce Type: replace  Abstract: Deploying LLM code generation where correctness is contractual -- enterprise SQL under role- and schema-level policy -- requires outputs valid and policy-compliant by construction, explicit assumptions, and an auditable record. We present GRID (Grammar-Railed Decoding), a neuro-symbolic constrained-decoding engine that keys exact next-token masks on parser configurations (lexer scan state x LALR(1) stack) rather than token sequences, using the incrementally advanced parser as a viable-prefix oracle. A byte-level trie walk bridges LLM tokens to grammar terminals, and a context-independent/context-dependent split guarantees cache-key soundness by construction. Role-based access control is compiled into the language: role projections subset grammar productions and schema lexicons restrict identifiers, making forbidden verbs and tables unreachable at mask level. We state soundness, completeness, termination, and flat per-token cost with 
    
[^363]: 长度惩罚使思维链更难被监控

    Length Penalties Make Chain-of-Thought Less Monitorable

    [https://arxiv.org/abs/2607.09786](https://arxiv.org/abs/2607.09786)

    压缩思维链的长度惩罚虽能保持准确率并降低推理成本，但会显著降低思维链的忠实度，使模型更少表达误导性提示对其答案的影响，从而削弱了思维链的可监控性。

    

    近期的研究通过长度惩罚来训练推理模型，以抑制过度思考并降低推理成本。我们证明这些惩罚会使思维链的可监控性降低。经过长度压缩的模型仍然会让误导性提示左右其答案，但更少地将这种影响明确表达出来。我们使用强化学习在长度惩罚下训练 Qwen3-4B 和 Qwen3-14B，目标长度为基线思维链长度的 60% 至 30%，然后使用九种类型的偏向性提示，在留出的 MMLU-Pro-R 和四个迁移基准上对它们进行评估。当 LLM 监控器能够从思维链中判断出提示影响了答案时，该思维链就是忠实的。在 30% 的目标下，准确率保持在基线附近，且错误答案提示改变答案的频率与之前相同。然而，两个模型在所有评估集上的忠实度均出现下降，在 MMLU-Pro-R 上 Qwen3-14B 下降了 39%，Qwen3-4B 下降了 35%。而使用相同的正确性和格式奖励但不使用长度惩罚训练的对照组……

    arXiv:2607.09786v4 Announce Type: replace-cross  Abstract: Recent work trains reasoning models with length penalties to curb overthinking and cut inference cost. We show that these penalties make the chain of thought less monitorable. A length-compressed model still lets misleading hints steer its answers, but it less often verbalizes their influence. We train Qwen3-4B and Qwen3-14B with reinforcement learning under length penalties targeting 60% down to 30% of baseline chain-of-thought length, then evaluate them with nine types of biasing hints on held-out MMLU-Pro-R and four transfer benchmarks. A chain is faithful when an LLM monitor can tell from it that the hint influenced the answer. At the 30% target, accuracy stays near baseline and wrong-answer hints switch answers as often as before. Yet faithfulness drops on every evaluation set for both models, by 39% for Qwen3-14B and 35% for Qwen3-4B on MMLU-Pro-R. A control trained with the same correctness and format rewards but no leng
    
[^364]: 要比较，还是不比较：论社会偏见评估中的方法论实践

    To Compare, or Not to Compare: On Methodological Practices in Evaluating Social Bias

    [https://arxiv.org/abs/2606.24596](https://arxiv.org/abs/2606.24596)

    该研究揭示了社会偏见评估中“孤立评估”与“强制比较”两种范式间的系统性差距——比较式评估会引发更强的刻板印象和歧视性偏好，并提出了一个统一可控的框架来标准化异构基准并解耦混淆因素。

    

    随着大语言模型日益被部署于关键应用中，稳健地评估其社会偏见至关重要。然而，当前文献普遍存在方法论碎片化问题，导致得出相互矛盾的结论。正如我们所展示的，这部分源于基准级评估的结构性框架差异：即人口统计目标是被孤立评估，还是在强制选择中直接进行比较。我们对多个模型家族的评估揭示了一个系统性的范式差距：孤立评估会引发较弱的偏好，而比较式设置会引发更强的刻板印象和歧视性偏好，这种转变主要由未充分指定的上下文所驱动。为隔离这一效应，我们引入了一个统一且可控的框架，该框架在两种范式间对异构基准进行标准化，并解耦了思维链推理、中性回退选项等因素带来的混淆效应。

    arXiv:2606.24596v2 Announce Type: replace  Abstract: As Large Language Models are increasingly deployed in critical applications, robustly evaluating their social biases is paramount. However, the current literature suffers from widespread methodological fragmentation, which yields contradictory conclusions. As we show, this is in part related to the structural framing of benchmark-level evaluations: whether demographic targets are assessed in isolation or compared directly in a forced choice. Our evaluation across multiple model families reveals a systematic paradigm gap: while isolated assessments elicit weak preferences, comparative settings elicit stronger stereotypical and discriminatory preferences, a shift primarily driven by underspecified contexts. To isolate this effect, we introduce a unified and controllable framework that standardizes heterogeneous benchmarks across both paradigms and disentangles the confounding effects of Chain-of-Thought reasoning, neutral fallback opti
    
[^365]: AVOC：通过受检索启发的 Token 压缩增强全模态大语言模型的小时级音视频理解

    AVOC: Enhancing Hour-Level Audio-Video Understanding in Omni-Modal LLMs via Retrieval-Inspired Token Compression

    [https://arxiv.org/abs/2606.24286](https://arxiv.org/abs/2606.24286)

    AVOC 将多模态 token 压缩建模为 top-K 检索问题，并借鉴信息检索中相关性、重要性与多样性三大准则设计可学习压缩模块，从而增强全模态大语言模型的小时级长时程音视频理解能力。

    

    多模态大语言模型在短时长音视频理解方面已取得显著进展，但长时程音视频理解仍受限于有限的上下文窗口和严重的信息冗余。为解决这些瓶颈，我们提出了 AVOC，一个面向全模态大语言模型的长时程音视频理解框架。AVOC 在模态编码器与大语言模型主干之间引入了一个可学习的 token 压缩模块。我们将多模态 token 压缩重新建模为一个 top-K 检索问题：在给定的固定上下文预算下，该模块必须检索出一个能够最好地支持回答用户查询的紧凑 token 子集。我们从经典信息检索的三大准则中获得启发，用于从大规模候选池中选取信息丰富的单元：相关性、重要性和多样性。AVOC 将每一准则实例化为针对音视频理解定制的机制，并将它们集成在一起。

    arXiv:2606.24286v3 Announce Type: replace  Abstract: Multimodal Large Language Models have achieved remarkable progress in short-form audio-video understanding, yet long-form audio-video comprehension remains challenged by limited context windows and severe information redundancy. To address these bottlenecks, we propose AVOC, a framework for long-form audio-video understanding in Omni-modal Large Language Models. AVOC introduces a learnable token compression module between the modality encoders and the LLM backbone. We reframe multimodal token compression as a top-$K$ retrieval problem: given a fixed context budget, the module must retrieve a compact subset of tokens that best supports answering the user query. We draw inspiration from three classical Information Retrieval criteria for selecting informative units from a large candidate pool: relevance, importance, and diversity. AVOC instantiates each criterion as a tailored mechanism for audio-video understanding, and integrates them
    
[^366]: 移动智能体真的需要手机屏幕吗？

    Do Mobile Agents Need the Phone Screen?

    [https://arxiv.org/abs/2606.19388](https://arxiv.org/abs/2606.19388)

    研究发现，在AndroidWorld和MobileWorld基准中，超过85%的移动智能体任务无需手机屏幕UI信息、仅通过命令行接口（CLI）即可完成，表明大多数现有基准任务并不依赖图形界面。

    

    移动智能体的最新进展主要由GUI（图形用户界面）范式主导，即智能体感知UI信息并发出屏幕交互操作。然而，移动平台还提供了命令行界面（CLI），可以直接访问设备状态和服务，因此我们研究移动智能体能否在没有UI信息的情况下完成任务。我们在AndroidWorld和MobileWorld基准上，在统一协议下评估了三个现成的编码智能体（跨四个模型API），并与两个经过移动领域后训练的GUI专家模型和两个通用模型进行对比，同时构建了人工验证的最优参考解决方案。我们发现，在拥有基准环境特权访问权限的情况下，AndroidWorld中88.8%的任务和MobileWorld中86.3%的任务无需UI信息即可解决，且所有剩余任务均涉及媒体内容或仅UI可见的状态，这表明大多数基准任务并不需要GUI。为了将界面与模型分离，我们将骨干模型固定为Opus 4.7：在CLI-so（摘要在此处被截断）

    arXiv:2606.19388v2 Announce Type: replace-cross  Abstract: Recent advances in mobile agents are dominated by the GUI paradigm, in which agents perceive UI information and emit screen interactions. However, mobile platforms also expose a command-line interface (CLI) with direct access to device state and services, so we study whether mobile agents can complete tasks without UI information. We evaluate three off-the-shelf coding agents across four model APIs on AndroidWorld and MobileWorld against two mobile-post-trained GUI specialists and two generalists, reproduced under a unified protocol, and construct hand-verified oracle solutions. We find that 88.8% of AndroidWorld and 86.3% of MobileWorld tasks are solvable without UI information given privileged access to the benchmark environments, and every remaining task involves media or UI-only state, demonstrating that most benchmark tasks do not require the GUI. To separate interface from model, we fix the backbone at Opus 4.7: on CLI-so
    
[^367]: 扩散语言模型中词元编辑的自生成错误训练

    Self-Generated Error Training for Token Editing in Diffusion Language Models

    [https://arxiv.org/abs/2606.17175](https://arxiv.org/abs/2606.17175)

    针对词元编辑器在训练时使用随机扰动、推理时却面对模型自身错误的不匹配问题，提出用模型自生成的错误进行训练的方法，从而在提高准确率的同时降低编辑强度。

    

    词元到词元（T2T）编辑使 LLaDA2.1 能够在块扩散解码过程中修订已提交的词元。已发布的方案在随机词汇扰动上训练该编辑器，但在推理时，编辑器面对的却是模型自身生成的流畅、高置信度的草稿错误。我们研究了这种训练-推理不匹配问题，并提出自生成 T2T 方法：该方法先进行一次无梯度的草稿生成，用预测的词元填充被掩码的位置，然后在第二遍中基于这些自生成的扰动监督恢复过程。我们将该更新实现为在 LLaDA2.1-mini 上的一次简短 LoRA 持续预训练，并在多个基准上按官方 Q-Mode T2T 流程、保持推理参数不变进行评估。该方法在总体上提高了准确率，同时降低了 T2T 编辑强度，缓解了诸如推理正确但最终数字转录出错、以及简短事实性答案前过度自我纠正等失效模式。

    arXiv:2606.17175v2 Announce Type: replace  Abstract: Token-to-token (T2T) editing lets LLaDA2.1 revise committed tokens during block-diffusion decoding. The released recipe trains this editor on random vocabulary corruptions, but at inference the editor sees the model's own fluent, high-confidence draft errors instead. We study this training-inference mismatch and propose self-generated T2T, which performs a no-gradient draft pass, fills masked positions with predicted tokens, and supervises recovery in a second pass under these self-generated corruptions. We implement the update as a short LoRA continued-pretraining pass on LLaDA2.1-mini and evaluate on several benchmarks under the official Q-Mode T2T procedure with unchanged inference parameters. The method generally improves accuracy while reducing T2T edit intensity, mitigating failure modes such as final-digit transcription errors after otherwise correct reasoning and excessive self-correction before short factual answers.
    
[^368]: 后验孪生：面向企业决策的分布性行为模拟

    Posterior Twins: Distributional Behavioral Simulation for Enterprise Decisions

    [https://arxiv.org/abs/2606.16415](https://arxiv.org/abs/2606.16415)

    提出了一种基于记忆的数字孪生方法“后验孪生”，将企业决策情境下的可能行为表示为更新后的分布，并证明模态准确率与分布保真度刻画了不同的模型最优操作区间。

    

    企业行为模拟所需的不只是产生一个看似合理的回应。许多决策取决于在拟议行动下人群的分布形态：哪些细分群体会接受、流失、犹豫或进入风险敏感状态。本文提出了“后验孪生”，这是一种基于记忆的数字孪生方法，将可能的行为表示为在特定决策情境下更新后的分布。我们在一个包含226个样本的保留行为响应基准上评估了Twinning Labs行为模型的一系列操作点，并同时报告了模态准确率和Wasserstein-1距离。结果表明，模态准确率与分布保真度识别出的是不同的操作区间。TL-Twin Alpha在所报告的结果集中实现了最低的观测Wasserstein-1距离（W₁ = 1.16），而TL-Twin Delta和TL-Twin Gamma则在模态准确率前沿附近提供了平衡的操作点。论文将这些结果定位为……

    arXiv:2606.16415v1 Announce Type: cross  Abstract: Enterprise behavioral simulation requires more than producing a plausible response. Many decisions depend on the shape of a population under a proposed action: which segments accept, defect, hesitate, or move into risk-sensitive states. This paper introduces Posterior Twins, a memory-grounded digital-twin approach that represents likely behavior as an updated distribution under a specific decision context. We evaluate a family of Twinning Labs behavioral-model operating points on a 226-example held-out behavioral-response benchmark and report both modal accuracy and Wasserstein-1 distance. The results show that modal accuracy and distributional fidelity identify different operating regimes. TL-Twin Alpha achieves the lowest observed Wasserstein-1 distance in the reported result set ($W_1 = 1.16$), while TL-Twin Delta and TL-Twin Gamma provide balanced operating points near the modal-accuracy frontier. The paper frames these results as 
    
[^369]: 做我的导师：基于同伴反馈的在线协同蒸馏实现大语言模型的相互提升

    Be My Tutor: On-Policy Co-Distillation for Mutual LLM Improvement via Peer Feedback

    [https://arxiv.org/abs/2606.14368](https://arxiv.org/abs/2606.14368)

    提出了在线协同蒸馏（OPCoD）方法，通过基于认知的门控和反馈锚定机制，使两个各有所长的大语言模型通过双向同伴反馈实现跨领域的相互帕累托改进。

    

    我们研究多领域大语言模型训练问题，其中两个在不同领域各有所长的模型通过双向同伴反馈互相辅导、共同进化。与单向蒸馏或单模型微调不同，我们的目标是实现相互的帕累托改进：每个模型在各个领域都能提升，同时不丧失其原有的优势。为此，我们提出了在线协同蒸馏（OPCoD）方法，其中每个学生的自教师以其自身验证正确的采样结果以及来自同伴的反馈为条件。为了使反馈交换有效，OPCoD采用基于认知的门控机制来决定何时给出反馈，并使用反馈锚定技术将反馈立足于具体问题。在科学问答和有益-无害对齐任务中，OPCoD在所有评估设置中都实现了相互的帕累托改进，而没有任何竞争基线能够做到这一点。

    arXiv:2606.14368v2 Announce Type: replace-cross  Abstract: We study multi-domain LLM training in which two models, each stronger in a different domain, co-evolve by tutoring each other through bidirectional peer feedback. Unlike one-way distillation or single-model fine-tuning, our goal is mutual Pareto improvement: each model improves across domains without losing its original strength. To this end, we propose On-Policy Co-Distillation (OPCoD), where each student's self-teacher is conditioned on its own verified correct rollout and feedback from its peer. To make feedback exchange effective, OPCoD uses cognizance-based gating to decide when to give feedback and feedback anchoring to ground feedback in the problem. Across Science Q&A and Helpful-Harmless alignment, OPCoD achieves mutual Pareto improvement in all evaluated settings, whereas no competing baseline does.
    
[^370]: SkillCAT：面向LLM智能体的对比式、评估增强与拓扑感知的技能自我进化

    SkillCAT: Contrastive, Assessment-Augmented and Topology-AwareSkill Self-Evolution for LLM Agents

    [https://arxiv.org/abs/2606.13317](https://arxiv.org/abs/2606.13317)

    SkillCAT提出了一个三阶段的LLM智能体技能自我进化框架，通过对比式因果提取、评估增强进化和拓扑感知机制，解决了现有方法中证据提取不可靠、低质量技能编辑累积和上下文低效使用的问题。

    

    面向LLM智能体的技能自我进化方法旨在将执行轨迹转化为可复用的技能文档。然而，当前的流程通常从每个任务的单条轨迹中提取技能补丁，不加区分地合并它们，并在推理时加载整个技能语料库。这些做法导致证据提取不可靠、低质量甚至有害的技能编辑不断累积，以及由于无关或冲突的技能内容造成的上下文低效利用。我们提出了SkillCAT，一个将该过程分解为三个阶段的框架。(1) 对比式因果提取（CCE）从每个任务中采样多条轨迹，并通过对比同一任务的成功/失败对，找到能够解释结果差异的证据。(2) 评估增强进化（AAE）在源任务克隆上重放每个候选补丁，仅保留不损害任务结果的补丁，然后分层合并保留的补丁。(3) 拓扑感知……

    arXiv:2606.13317v3 Announce Type: replace  Abstract: Skill self-evolution methods for LLM agents aim to turn execution trajectories into reusable skill documents. However, current pipelines typically derive skill patches from a single trajectory per task, merge them indiscriminately, and load the entire skill corpus during inference. These choices lead to unreliable evidence extraction, the accumulation of low-quality or even harmful skill edits, and inefficient use of context due to irrelevant or conflicting skill content. We propose SkillCAT, a framework that decomposes this process into three stages. (1) Contrastive Causal Extraction (CCE) samples multiple trajectories per task and contrasts same-task success/failure pairs to find the evidence that explains outcome differences. (2) Assessment-Augmented Evolution (AAE) replays each candidate patch on source-task clones, retains only those that do not damage task outcomes, and then merges the retained patches hierarchically. (3) Topol
    
[^371]: 面向大语言模型的自适应多分辨率程序性知识压缩

    Adaptive Multi-Resolution Procedural Knowledge Compression for Large Language Models

    [https://arxiv.org/abs/2606.12203](https://arxiv.org/abs/2606.12203)

    论文提出SKIM技能压缩方法，针对可复用自然语言技能进行自适应多分辨率压缩，在保留工作流与工具协议逻辑依赖的同时，实现轻量级离线压缩，从而降低LLM应用的预填充成本和延迟。

    

    大语言模型（LLM）被广泛用于通过自主工作流解决复杂任务。近年来，可复用的自然语言技能已成为向LLM应用注入程序性知识的热门范式。由于热门技能往往被反复调用，将其完整文本放入每次上下文中会显著增加预填充成本和延迟。虽然文本压缩技术有潜力解决这一问题，但现有大多数方法是为压缩文档中的事实性知识而设计的，而非程序性知识，因此不足以胜任技能压缩任务。在本文中，我们认为有效的技能压缩方法应当：1）保留工作流与工具协议之间的逻辑依赖关系；2）支持对频繁更新的社区技能进行轻量级离线压缩；3）能够适应不同技能间复杂度的差异。为此，我们提出了SKIM（SKIll coMpression，技能压缩）方法，一种……

    arXiv:2606.12203v2 Announce Type: replace  Abstract: Large language models (LLMs) are widely used to tackle complex tasks with autonomous workflows. Recently, reusable natural language skills have emerged as a popular paradigm to inject procedural knowledge into LLM applications. Since popular skills are often invoked repeatedly, placing their full text in every context significantly increases prefill cost and latency. While text compression techniques have the potential to solve this problem, most existing methods are designed to compress factual knowledge in documents instead of procedural knowledge, making them insufficient for skill compression. In this paper, we argue that an effective skill compression method should: 1) preserve logical dependencies among workflows and tool protocols, 2) enable lightweight, offline compression for frequently updated community skills, and 3) be adaptable to varying complexities across skills. To address this, we present SKIM (SKIll coMpression), a
    
[^372]: M³Test：面向基于文件的用户-助手交互的多模态智能体记忆基准测试

    M$^3$Test: Benchmarking Multimodal Agentic Memory for File-Grounded User-Assistant Interactions

    [https://arxiv.org/abs/2606.07402](https://arxiv.org/abs/2606.07402)

    该论文提出了多模态对话记忆基准M³Test和记忆方法M³Proctor，后者通过检测查询模态偏差并按需调用原始视觉资源，在准确率提升13%的同时显著降低了索引构建时间和检索开销。

    

    语言智能体越来越多地被部署用于处理不断积累的多模态信息，然而现有基准假设人与人交互的形式，视觉信息稀疏且内容直白，既无法评估对真实多模态文件交互的推理能力，也无法评估对隐藏用户信息的解读能力。因此，我们提出了M³Test，一个以查询为中心的多模态对话记忆基准，基于真实的用户-智能体交互构建，提供涵盖跨模态锚定与隐式信息推理的多维度评估。对多模态大语言模型（MLLM）和记忆系统的基准测试揭示了跨模态锚定、跨会话推理方面的持续差距，以及积累多模态上下文所带来的效率成本。我们进一步提出了M³Proctor，一种多模态记忆方法，能够检测查询的模态偏差并仅在需要时按需调用原始视觉资源，在准确率提升13%的同时，大幅减少索引构建时间和检索的token数量。

    arXiv:2606.07402v2 Announce Type: replace  Abstract: Language agents are increasingly deployed over accumulating multimodal information, yet existing benchmarks assume a human-human form with sparse visuals and straightforward content, evaluating neither reasoning over authentic multimodal file interaction nor the interpretation of concealed user information. We therefore introduce M$^3$Test, a query-centric multimodal conversational memory benchmark built on realistic user-agent interaction, with multi-dimensional evaluation spanning cross-modal grounding and implicit information inference. Benchmarking MLLMs and memory systems reveals persistent gaps in cross-modal grounding, cross session reasoning, and the efficiency cost of accumulating multimodal context. We further propose M$^3$Proctor, a multimodal memory method that detects query modality bias and consumes raw visual sources only on demand, improving accuracy by 13% while cutting index-construction time and retrieved tokens by
    
[^373]: 从饱和数据中学习：超越正确性的大语言模型训练信号

    Learning from Saturated Data: Signals Beyond Correctness for LLM Training

    [https://arxiv.org/abs/2606.01436](https://arxiv.org/abs/2606.01436)

    该论文提出用成对自我评判和token级熵这两种细粒度质量信号替代二元正确性标签，证明了即使数据已饱和（所有问题都被完美解答），仍能有效提升大语言模型的下游性能。

    

    随着大语言模型（LLM）能力的不断增长，许多用于提升其性能的基准测试和训练数据集已趋于饱和。受此启发，我们研究了那些在经验评估中以完美准确率解决的问题是否仍能用于提升下游性能。为此，我们用两种更细粒度的质量信号替代二元正确性判断：（1）成对的大语言模型自我评判，即模型对自身不同解决方案的相对质量进行评估；（2）token级熵，即利用token级的不确定性作为解决方案质量的代理指标。我们将这些信号融入多种训练算法，并在Qwen3-1.7B-Base模型上进行评估。当仅在简单算术任务上训练时，逆熵训练相比基础模型将pass@1提升了最多18.6个百分点，相比SFT提升了9.9个百分点。然而在GSM8K上，收益较为有限，且在很大程度上依赖于数据质量。

    arXiv:2606.01436v2 Announce Type: replace  Abstract: The growing capabilities of large language models (LLMs) have led to the saturation of many benchmarks and training datasets used to improve them. Motivated by this, we investigate whether questions solved with perfect empirical accuracy can nevertheless be used to improve downstream performance. To do so, we replace binary correctness with two sources of more fine-grained quality signals: (1) pairwise LLM self-judgments, in which the model evaluates the relative quality of its own solutions, and (2) token-level entropy, where token-level uncertainty is used as a proxy for solution quality. We incorporate these signals into several training algorithms and evaluate them on Qwen3-1.7B-Base. When training exclusively on a simple arithmetic task, inverse-entropy training improves pass@1 by up to 18.6 percentage points over the base model and 9.9 points over SFT. On GSM8K, however, gains are more modest and depend strongly on the quality 
    
[^374]: 顺序无关语言模型中的解码：链式法则偏差与均匀扩散

    Decoding in Order-Agnostic Language Models: Chain-Rule Deviation and Uniform Spreading

    [https://arxiv.org/abs/2606.00997](https://arxiv.org/abs/2606.00997)

    该论文揭示了顺序无关语言模型（如离散扩散语言模型）学习到的条件分布并非连贯联合分布的精确链式法则分解（改变揭示顺序可导致对数似然偏移达0.49 nats/token），并提出基于置信度轨迹形状的诊断方法与均匀扩散定理，证明在总似然固定时每步置信度均匀分布可最大化目标可恢复性。

    

    顺序无关语言模型，包括离散扩散语言模型，被训练用于在任意条件集合下预测被掩码的词元，从而支持在推理时以任意揭示顺序对序列进行生成或评分。在LLaDA-2.1中，我们报告了三项发现。第一，学习到的条件分布并非某个连贯联合分布的精确因子分解：仅改变揭示顺序就会使目标对数似然偏移高达每词元0.49 nats，因此单凭似然会将内容难度与路径依赖的伪影混在一起。第二，尽管置信度优先解码是顺序无关的，但其对内容词元的揭示顺序接近从左到右。第三，我们提出了一种基于置信度轨迹形状的补充诊断方法。一个均匀扩散定理表明，在总似然固定的情况下，当每步置信度均匀分布时，目标可恢复性达到最大；由此产生的……（原文摘要在此处截断）

    arXiv:2606.00997v2 Announce Type: replace  Abstract: Order-agnostic language models (OALMs), including discrete diffusion language models (dLLMs), are trained to predict masked tokens under arbitrary conditioning sets, allowing sequences to be generated or scored under arbitrary reveal orders at inference time. In LLaDA-2.1, we report three findings. First, the learned conditionals are not exact factorizations of a coherent joint distribution: changing only the reveal order shifts target log-likelihood by up to 0.49 nats/token, so likelihood alone mixes content difficulty with path-dependent artifacts. Second, although confidence-first (CF) decoding is order-agnostic, its reveal orders are close to left-to-right (L2R) on content tokens. Third, we propose a complementary diagnostic based on the shape of the confidence trace. A uniform-spreading theorem shows that, at fixed total likelihood, target recoverability is maximized when per-step confidence is spread uniformly; the resulting de
    
[^375]: 逃离语言先验：通过模态感知策略优化缓解音频推理中的后期模态坍缩

    Escape the Language Prior: Mitigating Late-Stage Modality Collapse in Audio Reasoning via Modality-Aware Policy Optimization

    [https://arxiv.org/abs/2605.27741](https://arxiv.org/abs/2605.27741)

    本文提出MAPO双分支强化学习框架，通过基于跨模态微分熵的模态相关性掩码动态聚焦模态关键token并结合辅助注意力损失，缓解音频推理中因延长思维链生成导致的后期模态坍缩问题。

    

    音频及全模态大语言模型展现出令人印象深刻的跨模态推理能力。然而，诸如GRPO等标准强化学习方法并未根据单个token对非文本源模态的依赖程度对其进行显式加权。这加剧了延长的思维链生成过程中的“后期模态坍缩”现象：模型逐渐放弃主要源信号，转而依赖压缩的文本先验，从而产生自信却缺乏事实依据的幻觉。为解决这一问题，我们提出了模态感知策略优化（MAPO），这是一种新颖的双分支强化学习框架。首先，MAPO利用模态相关性掩码将策略梯度动态集中于模态关键token上，该掩码由音频消融参考模型与多模态策略之间的跨模态微分熵推导得出。其次，它引入了一个辅助注意力损失分支，应用t……

    arXiv:2605.27741v3 Announce Type: replace  Abstract: Audio and omni-modal large language models exhibit impressive cross-modal reasoning capabilities. However, standard reinforcement learning methods such as GRPO do not explicitly weight individual tokens by their dependence on the non-text source modality. This exacerbates \textit{late-stage modality collapse} during extended chain-of-thought generation, where models progressively abandon the primary source signal in favor of compressed textual priors, leading to confident but ungrounded hallucinations. To address this, we introduce Modality-Aware Policy Optimization (MAPO), a novel dual-branch reinforcement learning framework. First, MAPO dynamically concentrates the policy gradient on modality-critical tokens using a modality relevance mask, which is derived from the cross-modal differential entropy between an audio-ablated reference and the multimodal policy. Second, it integrates an auxiliary attention loss branch that applies a t
    
[^376]: RICE-PO：将检索交互转化为推理智能体的信用信号

    RICE-PO: Turning Retrieval Interactions into Credit Signals for Reasoning Agents

    [https://arxiv.org/abs/2605.26352](https://arxiv.org/abs/2605.26352)

    RICE-PO 是一个无评论家的策略优化框架，通过将高不确定性可执行动作作为锚点、评估局部反事实分支并将信用有条件地传播给潜在推理步骤，把检索交互转化为局部化信用信号，从而解决交互式推理检索智能体训练中的信用分配难题。

    

    检索正日益从一次性匹配转向交互式推理，其中语言智能体迭代地检查证据、重新构造查询并再次搜索。训练此类智能体带来了信用分配方面的挑战：查询或摘要等可执行动作可以由检索器直接评估，而潜在的推理步骤却不可直接观察，只能通过影响未来的可执行动作来发挥作用。这种不对称性使得基于最终结果的奖励分配不可靠，因为相同的最终奖励可能会错误地归功于那些实际上并未促成检索成功的推理步骤。我们提出 RICE-PO，这是一个无评论家（critic-free）的策略优化框架，能够将检索交互转化为局部化的学习信号。RICE-PO 选择高不确定性的可执行动作作为锚点，利用检索指标评估局部反事实分支，并且仅在推理对动作的影响足够显著时，才将信用传播到潜在的推理步骤。

    arXiv:2605.26352v4 Announce Type: replace  Abstract: Retrieval is increasingly moving from one-shot matching toward interactive reasoning, where language agents iteratively inspect evidence, reformulate queries, and search again. Training such agents raises a credit-assignment challenge: executable actions such as queries or summaries can be directly evaluated by the retriever, while latent reasoning steps are not directly observable and only affect future executable actions. This asymmetry makes outcome-level reward assignment unreliable, as the same final reward may credit reasoning steps that did not actually shape retrieval success. We propose RICE-PO, a critic-free policy optimization framework that converts retrieval interactions into localized learning signals. RICE-PO selects high-uncertainty executable actions as anchors, evaluates local counterfactual branches using retrieval metrics, and propagates credit to latent reasoning steps only when reasoning-to-action influence is s
    
[^377]: 迈向通用因果推理器

    Towards a Universal Causal Reasoner

    [https://arxiv.org/abs/2605.24873](https://arxiv.org/abs/2605.24873)

    本文提出UniCo因果数据生成框架，覆盖Pearl因果阶梯的18种查询类型并通过精确因果推断验证答案质量，用其生成的66.6K数据微调多个大语言模型后，因果推理能力平均提升24.8%。

    

    尽管因果推理十分重要，但训练大语言模型进行因果推理的研究仍然不足。现有的数据工作大多集中在针对因果性特定方面对大语言模型进行基准测试，因此不太适合用于训练具有泛化能力的因果推理器。为解决这一问题，我们提出了UniCo——一个数据生成框架，它既能（1）覆盖Pearl因果阶梯上的18种因果查询类型，又能（2）将原本符号化的示例转化为代码和自然语言形式，以模拟因果结构未被显式给定的真实世界使用场景。为确保数据质量，UniCo以精确的因果推断为答案提供依据，并过滤掉那些可以通过推理捷径解决的问题。在使用66.6K条UniCo生成的实例进行监督微调后，Qwen3-4/8/14B、Olmo-3-7B-Instruct和Gemma-3-27B-IT在全部18种分布内查询类型上平均取得了24.8%的提升，并在……方面较最先进水平提升了9.3%。

    arXiv:2605.24873v2 Announce Type: replace-cross  Abstract: Despite the importance of causal reasoning, training LLMs to reason causally remains underexplored. Existing data efforts mostly focus on benchmarking LLMs on specific aspects of causality, making them less suitable for training generalizable causal reasoners. To address this, we propose UniCo, a data generation framework that both (1) addresses 18 causal query types across Pearl's Causal Ladder, and (2) translates natively symbolic examples into code and natural language forms to simulate real-world use cases where causal structures are not explicitly specified. To ensure data quality, UniCo grounds answers with exact causal inference and filters questions that can be solved with reasoning shortcuts. Upon supervised finetuning with 66.6K UniCo-generated instances, Qwen3-4/8/14B, Olmo-3-7B-Instruct, and Gemma-3-27B-IT achieve an average of 24.8% improvements across all 18 in-distribution query types, and 9.3% over state-of-the-
    
[^378]: Search-E1：自蒸馏驱动搜索增强推理的自我进化

    Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.22511](https://arxiv.org/abs/2605.22511)

    Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。

    

    基于结果的强化学习为训练搜索增强推理智能体提供了一种简单而有效的方案。近期研究通过更强的外部教师模型、辅助的过程监督、专门的奖励塑形以及日益复杂的训练流程来寻求进一步改进。这引出了一个自然的问题：智能体能否通过从自身的成功经验中学习而持续改进？我们提出了Search-E1，一个简单的自我进化框架，它在原始GRPO与在策略自蒸馏（OPSD）之间交替进行。在每轮GRPO之后，Search-E1从策略自身生成的同类轨迹中进行挖掘，并将一条高效成功轨迹的搜索骨架——即它所发出的查询序列——作为特权上下文呈现出来。随后，通过token级别的前向KL散度目标，将标准推理上下文下的策略与该特权上下文下策略自身的分布进行对齐。通过这种方式，策略……（原文摘要在此处截断）

    arXiv:2605.22511v3 Announce Type: replace  Abstract: Outcome based reinforcement learning provides a simple and effective recipe for training search augmented reasoning agents. Recent work seeks further improvements through stronger external teachers, auxiliary process supervision, specialized reward shaping, and increasingly elaborate training pipelines. This raises a natural question: can agents continue improving by learning from their own successful experience? We present Search-E1, a simple self evolution framework that alternates vanilla GRPO with on policy self distillation (OPSD). After each GRPO round, Search-E1 mines sibling trajectories generated by the policy itself and exposes the search skeleton of an efficient successful trajectory, that is, the sequence of queries it issued, as privileged context. A token level forward KL objective then aligns the policy under its standard inference context with its own distribution under this privileged context. In this way, the policy
    
[^379]: DashAttention：可微且自适应的稀疏分层注意力

    DashAttention: Differentiable and Adaptive Sparse Hierarchical Attention

    [https://arxiv.org/abs/2605.18753](https://arxiv.org/abs/2605.18753)

    提出DashAttention，利用自适应稀疏的α-entmax变换根据查询动态选择可变数量的KV块，使整个分层注意力完全可微，从而获得更强的长上下文建模能力。

    

    当前的分层注意力方法，如NSA和InfLLMv2，基于粗粒度注意力分数选择top-k相关的键值（KV）块，随后对所选token应用细粒度的softmax注意力。然而，top-k操作假设任意查询的相关token数量是固定的，并且阻断了稀疏阶段与稠密阶段之间的梯度流动。在这项工作中，我们提出了DashAttention（可微且自适应的稀疏分层注意力），它利用自适应稀疏的α-entmax变换，在第一阶段根据当前查询选择可变数量的块。这进而为第二阶段的softmax注意力提供了先验，使整个层次结构保持完全可微。与其他分层注意力方法不同，我们证明DashAttention是非弥散的，这意味着更好的长上下文建模能力。在大型语言模型上的实验（摘要截断）……

    arXiv:2605.18753v2 Announce Type: replace-cross  Abstract: Current hierarchical attention methods, such as NSA and InfLLMv2, select the top-k relevant key-value (KV) blocks based on coarse attention scores and subsequently apply fine-grained softmax attention on the selected tokens. However, the top-k operation assumes the number of relevant tokens for any query is fixed and it precludes the gradient flow between the sparse and dense stages. In this work, we propose DashAttention (Differentiable and Adaptive Sparse Hierarchical Attention), which leverages the adaptively sparse $\alpha$-entmax transformation to select a variable number of blocks according to the current query in the first stage. This in turn provides a prior for the second-stage softmax attention, keeping the entire hierarchy fully differentiable. Contrary to other hierarchical attention methods, we show that DashAttention is non-dispersive, translating to a better long-context modeling ability. Experiments with large l
    
[^380]: GIM：通过整合多种认知领域的任务来评估模型

    GIM: Evaluating models via tasks that integrate multiple cognitive domains

    [https://arxiv.org/abs/2605.18663](https://arxiv.org/abs/2605.18663)

    本文提出GIM基准，通过要求模型在广泛知识基础上整合多种认知操作来评估能力，避免知识记忆与抽象推理的偏差，强调实际任务中的推理接地性。

    

    摘要：随着大型语言模型（LLM）基准测试趋于饱和，评估社区采取了两种策略来增加难度：提升知识需求（如GPQA、HLE）或完全移除知识以偏向抽象推理（如ARC-AGI）。前者将记忆与能力混为一谈；后者则使推理脱离其实际应用场景。我们采用了不同的方法。接地整合度量（GIM）是一个包含820个原创问题（615个公开，205个私有）的基准测试，其难度源于整合；每个问题要求协调多种认知操作（如约束满足、状态跟踪、认知警惕、受众校准），并基于广泛可获取的知识，从而使推理保持在实际任务中接地，而不受限于专业专长。每个问题都是专家原创的组成，大部分采用评分标准分解计分。我们校准了一个评判器感知的连续评分体系。

    arXiv:2605.18663v2 Announce Type: replace  Abstract: As LLM benchmarks saturate, the evaluation community has pursued two strategies to increase difficulty: escalating knowledge demands (GPQA, HLE) or removing knowledge entirely in favor of abstract reasoning (ARC-AGI). The first conflates memorization with capability; the second divorces reasoning from the practical contexts in which it matters. We take a different approach. The Grounded Integration Measure (GIM) is a benchmark of 820 original problems (615 public, 205 private) where difficulty comes from integration; individual problems require coordinating multiple cognitive operations (constraint satisfaction, state tracking, epistemic vigilance, audience calibration) over broadly accessible knowledge, so that reasoning stays grounded in realistic tasks without being gated on specialized expertise. Each problem is an original expert-authored composition, majority with rubric-decomposed scoring. We calibrate a judge-aware continuous
    
[^381]: SD-Search：面向搜索增强推理的在线策略后见之明自蒸馏方法

    SD-Search: On-Policy Hindsight Self-Distillation for Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.18299](https://arxiv.org/abs/2605.18299)

    SD-Search 通过在线策略后见之明自蒸馏，让单一模型同时扮演仅见当前上下文的学生与利用后见信息指导的教师，从策略自身生成步骤级监督信号，无需外部教师模型或额外标注即可改善搜索增强推理中的查询信用分配。

    

    搜索增强推理智能体将内部推理与对外部检索器的调用交织进行，其性能取决于所发出的每个查询的质量。然而，在基于结果奖励的强化学习下，一次 rollout 中的每个搜索决策都共享同一条轨迹级奖励，导致单个查询无法获得步骤级的信用分配。近期的过程监督方法试图通过从策略外部获取步骤级信号来弥补这一缺口，但它们要么依赖一个规模大得多的教师模型，要么依赖由更强外部系统生成的子问题标注。与之相反，我们提出 SD-Search，它通过在线策略的后见之明自蒸馏从策略自身获得步骤级监督，既不需要外部教师，也不需要额外标注。在 SD-Search 中，同一个模型扮演两种仅在条件信息上不同的角色：一个只能看到推理时可用上下文的学生，以及一个能利用后见之明信息为搜索步骤提供指导的教师。

    arXiv:2605.18299v2 Announce Type: replace  Abstract: Search-augmented reasoning agents interleave internal reasoning with calls to an external retriever, and their performance relies on the quality of each issued query. However, under outcome-reward reinforcement learning, every search decision in a rollout shares the same trajectory-level reward, leaving individual queries without step-specific credit. Recent process-supervision approaches address this gap by drawing step-level signals from outside the policy, relying either on a much larger teacher model, or on sub-question annotations produced by a stronger external system. In contrast, we propose SD-Search, which derives step-level supervision from the policy itself through on-policy hindsight self-distillation, requiring neither an external teacher nor additional annotations. In SD-Search, a single model plays two roles that differ only in conditioning: a student that sees only the context available at inference time, and a teache
    
[^382]: DECO：在总参数量相等的前提下弥合稀疏MoE与稠密模型之间的差距

    DECO: Closing the Gap Between Sparse MoE and Dense at Equal Total Parameters

    [https://arxiv.org/abs/2605.10933](https://arxiv.org/abs/2605.10933)

    DECO提出一种稀疏MoE架构，让稀疏性由架构本身自然产生而非依赖硬性TopK路由或沉重的稀疏正则化，在相同总参数量和训练token数下弥合了稀疏MoE与稠密Transformer之间的性能差距。

    

    虽然稀疏混合专家模型能在不按比例增加计算量的情况下扩展模型容量，但其庞大的总参数量会造成显著的存储和内存访问瓶颈，这阻碍了其在边缘设备上的高效部署——边缘设备同时要求高性能、低计算成本和小存储开销。为实现这些特性，我们提出了DECO，一种具有稠密模型竞争力的稀疏MoE架构，在总参数量匹配且训练token数量相同的条件下，弥合了现有MoE设计与稠密Transformer之间的差距。我们认为这一差距并非稀疏性的固有代价，而是现有设计实施稀疏性方式所导致的产物：一些设计采用硬性TopK选择，阻断了梯度流动并为每个token固定了统一的激活比例；另一些设计则施加沉重的稀疏正则化，损害了性能。DECO则让稀疏性由架构本身自然产生

    arXiv:2605.10933v4 Announce Type: replace-cross  Abstract: While sparse Mixture-of-Experts (MoE) scales model capacity without proportionally increasing computation, its massive total parameter footprint creates significant storage and memory-access bottlenecks, which hinder efficient edge-device deployment that simultaneously requires high performance, low computational cost, and small storage overhead. To achieve these properties, we present DECO, a DEnse-COmpetitive sparse MoE architecture that closes the gap between existing MoE designs and dense Transformers, under a matched total parameter budget and an identical number of training tokens. We argue that this gap is not an inherent cost of sparsity but an artifact of how existing designs enforce it: some impose a hard TopK selection that blocks gradients and fixes one activation ratio for every token, others apply a heavy sparsity regularization that costs performance. DECO instead lets sparsity arise from the architecture itself 
    
[^383]: 基于多级分类体系的多领域多模态中文文档分类基准

    Multi-domain Multi-modal Chinese Document Classification Benchmark with a Multi-level Taxonomy

    [https://arxiv.org/abs/2605.10550](https://arxiv.org/abs/2605.10550)

    构建了首个多层级、多领域、多模态中文文档分类基准，包含五级层级分类体系以及来自阿里巴巴12个商业领域的5,990份经领域专家完整层级路径标注的真实多模态文档。

    

    文档分类是现代企业内容管理的核心支柱，然而现有的基准测试仍然停留在过于简化的范式中——单一领域设置和扁平化的标签结构——这与真实世界商业文档所具有的层级化、多模态和跨领域特性鲜有相似之处。这一差距不仅扭曲了实际应用的复杂性，也阻碍了通向工业级可用的文档智能的进展。为了弥合这一差距，我们构建了首个多层级、多领域、多模态中文文档分类基准。该基准包括：（1）一个跨越五个层级的深度层级化分类体系，能够捕捉商业文档的真实组织逻辑；（2）从阿里巴巴12个商业领域中精心筛选的5,990份真实世界多模态文档。每份文档均由领域专家手工标注了完整的层级路径。

    arXiv:2605.10550v3 Announce Type: replace  Abstract: Document classification forms the backbone of modern enterprise content management, yet existing benchmarks remain trapped in oversimplified paradigms -- single domain settings with flat label structures -- that bear little resemblance to the hierarchical, multi-modal, and cross-domain nature of real-world business documents. This gap not only misrepresents practical complexity, but also stifles progress toward industrially viable document intelligence. To bridge this gap, we construct the first Multi-level, Multi-domain, Multi-modal Chinese document classification Benchmark (MMM-Bench). MMM-Bench includes (1) a deeply hierarchical taxonomy spanning five levels that capture the authentic organizational logic of business documentation; and (2) 5,990 real-world multi-modal documents meticulously curated from 12 commercial domains in Alibaba. Each document is manually annotated with a complete hierarchical path by domain experts. We est
    
[^384]: 带宽预算约束下的联邦语言模型：蒸馏速率与共形覆盖

    Federated Language Models Under Bandwidth Budgets: Distillation Rates and Conformal Coverage

    [https://arxiv.org/abs/2605.09986](https://arxiv.org/abs/2605.09986)

    该论文提出了两种在带宽受限、数据不出域场景下以小而可预测的代价压缩每条通信消息的联邦学习方法——FPLD（联邦探测-逻辑值蒸馏）用于跨站点联合训练共享语言模型，FC-RAG（联邦共形检索增强生成）用于跨站点协同问答。

    

    医院、公司和研究联盟希望语言模型能够从必须保留在本地（数据不出域）的数据中学习并基于这些数据回答问题，且需要通过带宽有限的链路进行通信，例如偏远诊所和船只所使用的卫星链路。对各站点模型参数进行平均的方法会使每条消息随模型规模增大而增长，并且要求所有站点使用统一的模型架构；而交换预测结果的方法可以同时避免这两个限制，但据我们所知，目前尚没有方法能够限定压缩这些预测所带来的代价。我们提出了两种方法，能够以较小且可预测的代价压缩每条消息。联邦探测-逻辑值蒸馏（Federated Probe-Logit Distillation, FPLD）用于训练一个共享语言模型：每个站点在共享的无标注探测样本上发送压缩后的逻辑值，由中心节点从其平均值中蒸馏出一个模型。联邦共形检索增强生成（Federated Conformal Retrieval-Augmented Generation, FC-RAG）用于回答问题：每个站点使用自己的文档对候选答案进行评分并发送压缩后的分数，由中心节点返回一个综合

    arXiv:2605.09986v3 Announce Type: replace  Abstract: Hospitals, companies, and research consortia want language models that learn from, and answer questions over, data that must stay where it is held, over links with limited bandwidth, such as the satellite links of remote clinics and ships. Averaging the sites' model parameters makes each message grow with the model and requires one shared architecture; methods that exchange predictions avoid both limits, but, to our knowledge, none bounds what compressing those predictions costs. We introduce two methods that compress every message at a small and predictable cost. Federated Probe-Logit Distillation (FPLD) trains a shared language model: each site sends compressed logits on shared unlabeled probes, and a hub distills one model from their average. Federated Conformal Retrieval-Augmented Generation (FC-RAG) answers questions: each site scores candidate answers using its own documents and sends compressed scores, and the hub returns a co
    
[^385]: 面向假新闻检测的检索增强多模态模型

    Retrieval-Augmented Multimodal Model for Fake News Detection

    [https://arxiv.org/abs/2604.18112](https://arxiv.org/abs/2604.18112)

    该论文提出检索增强多模态模型 RAMM，以多模态大语言模型为骨干并结合外部检索，解决假新闻检测中难以捕捉跨实例叙事一致性以及缺乏领域特定知识这两大挑战。

    

    近年来，多模态、多领域的假新闻检测受到了越来越多的关注。然而，该研究方向面临两个重大挑战：（1）无法捕捉跨实例叙事一致性：现有模型通常孤立地评估每条新闻，无法捕捉跨实例的叙事一致性，因而难以应对社交媒体驱动的基于集群的假新闻传播；（2）缺乏用于推理的领域特定知识：传统模型仅依赖训练期间编码在其参数中的知识，难以泛化到新的或数据稀缺的领域（例如新兴事件或小众话题）。为应对这些挑战，我们提出了面向假新闻检测的检索增强多模态模型（RAMM）。首先，RAMM 采用多模态大语言模型（MLLM）作为其骨干网络，以从新闻样本中捕捉跨模态语义信息。其次，RAMM 引入了……（原文摘要在此处截断）

    arXiv:2604.18112v3 Announce Type: replace  Abstract: In recent years, multimodal multidomain fake news detection has garnered increasing attention. Nevertheless, this direction presents two significant challenges: (1) Failure to Capture Cross-Instance Narrative Consistency: existing models usually evaluate each news in isolation, fail to capture cross-instance narrative consistency, and thus struggle to address the spread of cluster based fake news driven by social media; (2) Lack of Domain Specific Knowledge for Reasoning: conventional models, which rely solely on knowledge encoded in their parameters during training, struggle to generalize to new or data-scarce domains (e.g., emerging events or niche topics). To tackle these challenges, we introduce Retrieval-Augmented Multimodal Model for Fake News Detection (RAMM). First, RAMM employs a Multimodal Large Language Model (MLLM) as its backbone to capture cross-modal semantic information from news samples. Second, RAMM incorporates an 
    
[^386]: 用免费的8B语言模型全模拟环境实现工具学习的民主化

    Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model

    [https://arxiv.org/abs/2604.17739](https://arxiv.org/abs/2604.17739)

    TRUSTEE提出了一种低成本方法，利用仅8B参数的开源语言模型完全模拟动态工具学习环境（包括任务生成、用户模拟、工具模拟和轨迹评估），并配合自适应课程学习机制动态控制任务难度，在大多数情况下超越了依赖额外外部资源的基线方法。

    

    强化学习已成为训练工具调用智能体的主流范式，而这通常需要在线交互环境。现有方法要么依赖于带有真实值标注的训练数据，要么需要先进的专有语言模型（LM）来合成环境，且这些环境一旦创建便固定不变。在本工作中，我们提出了TRUSTEE，这是一种经济高效的方法，通过完全由开源语言模型（可小至8B）模拟的动态环境来训练工具调用智能体，涵盖任务生成、用户模拟、工具模拟和轨迹评估，并配有一种自适应课程学习机制来动态控制任务难度。实验结果表明，TRUSTEE在大多数情况下优于需要额外外部资源的基线方法。这些结果证实，只要有足够精巧的设计，即使是以本地8B语言模型为骨干的模拟环境也能……（摘要在此处截断）

    arXiv:2604.17739v4 Announce Type: replace-cross  Abstract: Reinforcement learning has become a prevalent paradigm for training tool calling agents, which typically requires online interactive environments. Existing approaches either rely on training data with ground truth annotations or require advanced proprietary language models (LMs) to synthesize environments that remain fixed once created. In this work, we propose TRUSTEE, a cost-friendly method for training tool calling agents with dynamic environments fully simulated by open-source LMs that can be as small as 8B, including task generation, user simulation, tool simulation, and trajectory evaluation, paired with an adaptive curriculum learning mechanism that controls task difficulty dynamically. Our empirical results show that TRUSTEE outperforms baselines which require extra external resources in most cases. These confirm that, with a sufficiently sophisticated design, even simulated environments with a local 8B LM as the backbo
    
[^387]: 神经网络的功能相似性度量：通过激活区域分析克服参数歧义

    Functional Similarity Metric for Neural Networks: Overcoming Parametric Ambiguity via Activation Region Analysis

    [https://arxiv.org/abs/2604.16426](https://arxiv.org/abs/2604.16426)

    本文提出了一种基于神经元激活区域拓扑分析的功能相似性度量方法，通过L2归一化与层补偿消除缩放歧义，从而克服ReLU网络中由代数对称性引起的参数歧义，构建出稳定的规范表示与鲁棒的相似性度量。

    

    随着现代深度学习架构复杂性的不断增长，表征歧义成为其可解释性和可靠模型合并的关键障碍。对于ReLU网络，由于神经元置换和正对角缩放这两种代数对称性，完全不同的权重配置可以实现完全相同的功能映射。因此，传统的基于参数的比较方法在训练过程中对轻微的权重扰动表现出极端的不稳定性。本文提出了一种具有严格数学基础的方法，用于构建神经网络的稳定规范表示和鲁棒的功能相似性度量。我们将研究焦点从比较原始权重转向分析神经元激活区域的拓扑结构。该算法首先通过对权重向量进行L2归一化并进行后续层的相应补偿来消除缩放歧义；接着，生成激活区域的离散近似……（摘要原文在此处截断）

    arXiv:2604.16426v1 Announce Type: cross  Abstract: As modern deep learning architectures grow in complexity, representational ambiguity emerges as a critical barrier to their interpretability and reliable merging. For ReLU networks, identical functional mappings can be achieved through entirely different weight configurations due to algebraic symmetries: neuron permutation and positive diagonal scaling. Consequently, traditional parameter-based comparison methods exhibit extreme instability to slight weight perturbations during training. This paper proposes a mathematically grounded approach to constructing a stable canonical representation of neural networks and a robust functional similarity metric. We shift focus from comparing raw weights to analyzing the topology of neuron activation regions. The algorithm first eliminates scaling ambiguity via L2-normalization of weight vectors with subsequent layer compensation. Next, discrete approximations of activation regions are generated a
    
[^388]: IG-Search：用于搜索增强推理的步骤级信息增益奖励

    IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning

    [https://arxiv.org/abs/2604.15148](https://arxiv.org/abs/2604.15148)

    该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。

    

    强化学习已成为训练大型语言模型执行搜索增强推理的有效范式。然而，现有方法依赖于轨迹级奖励，无法在 rollout 组内区分精确的搜索查询与模糊或冗余的搜索查询，并且当所有采样轨迹都失败时，梯度信号会坍缩到接近零。在本文中，我们提出了 IG-Search，这是一个引入基于信息增益的步骤级奖励的强化学习框架。对于每个搜索步骤，信息增益衡量检索到的文档相对于随机文档的反事实基线，能在多大程度上提高模型对标准答案的置信度，从而反映底层搜索查询的有效性。该信号通过 GRPO 中逐 token 的优势调制反馈到相应的搜索查询 token 上，实现了 rollout 内细粒度的步骤级信用分配。

    arXiv:2604.15148v2 Announce Type: replace  Abstract: Reinforcement learning has emerged as an effective paradigm for training large language models to perform search-augmented reasoning. However, existing approaches rely on trajectory-level rewards that cannot distinguish precise search queries from vague or redundant ones within a rollout group, and collapse to a near-zero gradient signal whenever every sampled trajectory fails. In this paper, we propose IG-Search, a reinforcement learning framework that introduces a step-level reward based on Information Gain (IG). For each search step, IG measures how much the retrieved documents improve the model's confidence in the gold answer relative to a counterfactual baseline of random documents, thereby reflecting the effectiveness of the underlying search query. This signal is fed back to the corresponding search-query tokens via per-token advantage modulation in GRPO, enabling fine-grained, step-level credit assignment within a rollout. Un
    
[^389]: 表面之下：探究大语言模型传达言外之意的能力

    Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext

    [https://arxiv.org/abs/2604.05273](https://arxiv.org/abs/2604.05273)

    前沿大语言模型默认倾向于过于直白的沟通，但通过建立共享的共同背景（如短篇故事），Gemini-2.5-Pro 和 GPT-5 等推理模型能显著更好地传达言外之意，字面线索可减少 25%-40%。

    

    人类沟通本质上是富有创造性的，常常运用言外之意（subtext）——即超越文本字面内容的隐含含义。本文系统研究了语言模型是否能在沟通场景中运用言外之意，并引入三个新的评估套件来评估这些能力。我们的评估场景涵盖从写作与解读寓言，到玩受《Dixit》等桌游规则启发的多智能体、多模态游戏。我们发现，前沿模型在开箱即用时表现出倾向于过于字面、直白的沟通的偏差。然而，智能体之间共享的共同背景（common ground）能够显著帮助诸如 Gemini-2.5-Pro 和 GPT-5 这类推理模型向共享该背景的目标受众传达言外之意。在我们的 Visual Allusions 环境中，以短篇故事作为共同背景时，字面线索减少了 25%-40%（绝对值）。同样，在我们的故事讲述环境中……

    arXiv:2604.05273v2 Announce Type: replace  Abstract: Human communication is fundamentally creative, and often makes use of subtext ---implied meaning that goes beyond the literal content of the text. Here, we systematically study whether language models can use subtext in communicative settings, and introduce three new evaluation suites to assess these capabilities. Our evaluation settings range from writing & interpreting allegories to playing multi-agent and multi-modal games inspired by the rules of board games like Dixit. We find that out of the box, frontier models exhibit a bias towards overly literal, explicit communication. However, a shared common ground between agents can significantly help reasoning models like Gemini-2.5-Pro and GPT-5 to communicate subtext to an intended audience sharing the common ground. In our environment Visual Allusions, we find 25%-40% (absolute) reduction in literal clues with a common ground of short stories. Similarly, in our storytelling environm
    
[^390]: M2-Verify：用于检验多模态科学论断一致性的大规模多领域基准

    M2-Verify: A Large-Scale Multidomain Benchmark for Checking Multimodal Scientific Claim Consistency

    [https://arxiv.org/abs/2604.01306](https://arxiv.org/abs/2604.01306)

    该论文提出首个大规模多领域多模态科学论断一致性基准M2-Verify（46.9万实例、16个领域、92位专家多阶段验证），并揭示当前最先进模型在高复杂度医学视觉扰动下一致性判断显著下降且解释中存在幻觉。

    

    评估科学论证需要严格考察论断与其多模态证据之间的一致性，然而现有基准在规模、领域多样性和视觉复杂度上均不足以真实地评估这种对齐。我们提出了M2-Verify，据我们所知这是首个面向科学论断一致性的大规模多模态数据集，数据来源于PubMed和arXiv，涵盖16个领域的超过46.9万个实例。由92位领域专家全程参与的多阶段审核验证了数据集质量，并在完整语料库之外构建了一个经专家验证的黄金集，实验与发现同时覆盖这两部分。最先进的模型难以保持稳健的一致性判断。在我们的医学扰动任务上，一个强大的开源模型在低复杂度案例上Micro-F1为85.8%，而在解剖结构变化等高复杂度挑战上降至61.6%，且专家评估发现模型生成的解释中存在幻觉。

    arXiv:2604.01306v4 Announce Type: replace  Abstract: Evaluating scientific arguments requires assessing the strict consistency between a claim and its multimodal evidence, yet existing benchmarks lack the scale, domain diversity, and visual complexity to evaluate this alignment realistically. We introduce M2-Verify, to our knowledge the first large-scale multimodal dataset for scientific claim consistency, sourced from PubMed and arXiv with over 469K instances across 16 domains. Multi-phase audits, involving 92 domain experts across all phases, validate the dataset and yield an expert-verified gold set alongside the full corpus, with experiments and findings covering both sets. State-of-the-art models struggle to maintain robust consistency. On our medical perturbations, a strong open-source model drops from 85.8% Micro-F1 on low-complexity cases to 61.6% on high-complexity challenges like anatomical shifts, and expert evaluations expose hallucinations in model-generated explanations. 
    
[^391]: SOLE-R1：将视频-语言推理作为机器人强化学习的唯一奖励信号

    SOLE-R1: Video-Language Reasoning as the Sole Reward for On-Robot Reinforcement Learning

    [https://arxiv.org/abs/2603.28730](https://arxiv.org/abs/2603.28730)

    提出SOLE-R1，一个专门设计作为在线强化学习唯一奖励信号的视频-语言推理模型，通过逐时间步的时空思维链推理产生密集的任务进度估计直接用作奖励，并借助大规模视频轨迹与推理合成流水线进行训练，解决了VLM作为RL评估器时在部分可观测和分布偏移下失效的问题。

    

    视觉-语言模型（VLMs）在各类任务中展现出了令人印象深刻的能力，这促使研究者尝试利用这些模型来监督机器人学习。然而，当这些模型被用作强化学习（RL）中的评估器时，当今最强大的模型往往在部分可观测性和分布偏移的情况下失效，使得策略能够利用感知错误而非真正解决任务。我们提出了SOLE-R1（Self-Observing LEarner，自观察学习者），这是一个专门设计用作在线强化学习唯一奖励信号的视频-语言推理模型。仅给定原始视频观测和自然语言目标，SOLE-R1执行每个时间步的时空思维链（CoT）推理，并产生密集的任务进度估计，这些估计可以直接用作奖励。为了训练SOLE-R1，我们开发了一个大规模的视频轨迹与推理合成流水线，该流水线生成与连续进度监督对齐的、时间上接地的CoT轨迹……

    arXiv:2603.28730v3 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) have shown impressive capabilities across diverse tasks, motivating efforts to leverage these models to supervise robot learning. However, when used as evaluators in reinforcement learning (RL), today's strongest models often fail under partial observability and distribution shift, enabling policies to exploit perceptual errors rather than solve the task. We introduce SOLE-R1 (Self-Observing LEarner), a video-language reasoning model explicitly designed to serve as the sole reward signal for online RL. Given only raw video observations and a natural-language goal, SOLE-R1 performs per-timestep spatiotemporal chain-of-thought (CoT) reasoning and produces dense estimates of task progress that can be used directly as rewards. To train SOLE-R1, we develop a large-scale video trajectory and reasoning synthesis pipeline that generates temporally grounded CoT traces aligned with continuous progress superv
    
[^392]: 超越注意力幅值：利用层间秩一致性实现高效的视觉-语言-动作模型

    Beyond Attention Magnitude: Leveraging Inter-layer Rank Consistency for Efficient Vision-Language-Action Models

    [https://arxiv.org/abs/2603.24941](https://arxiv.org/abs/2603.24941)

    该论文提出无需额外训练的TIES框架，通过层间标记排序一致性动态平衡注意力幅值来选择视觉标记，使VLA模型成功率提升6%的同时将标记使用量减少78%。

    

    视觉-语言-动作（VLA）模型在机器人操作任务中表现出色，但由于需要处理密集的视觉标记，其推理延迟问题显著。现有的标记削减方法主要依赖注意力幅值作为静态的选择标准。在本工作中，我们对这一假设提出了挑战，揭示了高注意力标记是任务相关的，甚至可能降低策略性能。为解决这一问题，我们提出了TIES（Tau引导的层间高效选择），一个由层间标记排序一致性引导的动态框架。通过自适应地平衡注意力幅值与排序一致性，TIES无需额外训练即可确保稳健的标记选择。在CogACT + SIMPLER基准测试中，TIES将平均成功率提高了6%，同时将标记使用量减少了78%，并在多种解码器和基准测试中展现出强大的泛化能力。

    arXiv:2603.24941v2 Announce Type: replace-cross  Abstract: Vision-Language-Action (VLA) models excel in robotic manipulation but suffer from significant inference latency due to processing dense visual tokens. Existing token reduction methods predominantly rely on attention magnitude as a static selection. In this work, we challenge this assumption, revealing that high-attention tokens are task-dependent and can even degrade policy performance. To address this, we introduce \textbf{TIES} (\textbf{T}au-guided \textbf{I}nter-layer \textbf{E}fficient \textbf{S}election), a dynamic framework guided by inter-layer token ranking consistency. By adaptively balancing attention magnitude with ranking consistency, TIES ensures robust token selection without requiring additional training. On the CogACT + SIMPLER benchmark, TIES improves average success rates by 6\% while reducing token usage by 78\%, and demonstrate strong generalization across diverse decoders and benchmarks.
    
[^393]: MAC：多智能体宪法学习

    MAC: Multi-Agent Constitution Learning

    [https://arxiv.org/abs/2603.15968](https://arxiv.org/abs/2603.15968)

    本文提出多智能体宪法学习（MAC），通过由专门化智能体组成的网络对规则集进行添加、编辑和删除以自动优化宪法规则，并借助成功轨迹训练智能体进一步提升性能，为LLM的监督控制提供了自动学习宪法的新范式。

    

    宪法AI通过一组自然语言规则实现对大语言模型（LLM）的监督与控制。这些规则通常由人类专家编写，但也可以从期望行为的数据中自动学习。提示词优化器有时能够学习出类似规则的提示，但对于宪法规则集而言效果不佳，原因在于它们：(i) 缺乏显式结构，(ii) 需要大量标注数据，以及 (iii) 随着提示词增长收益递减。我们提出多智能体宪法学习（MAC），它利用一个由专门化智能体组成的网络来优化规则集提示，这些智能体负责添加、编辑或删除规则，从而实现差异化却又协调一致的推理。在可以进行微调的场景下，MAC+ 通过在成功轨迹上训练智能体以强化高奖励更新，进一步提升了性能；使用域外轨迹可以带来显著收益，同时缓解记忆化问题。我们在医疗、法律和金融领域的PII（个人身份信息）标注任务上对MAC进行了评估。

    arXiv:2603.15968v2 Announce Type: replace  Abstract: Constitutional AI enables LLM oversight and control through a set of natural-language rules. These rules are typically written by human experts, but could be learned automatically from data of the desired behavior. Prompt optimizers can sometimes learn rule-like prompts, but are ineffective for constitutions since they (i) lack explicit structure, (ii) require large amounts of labeled data, and (iii) show diminishing gains as prompts grow. We propose Multi-Agent Constitution Learning (MAC), which optimizes rule-set prompts using a network of specialized agents that add, edit, or remove rules, enabling differentiated yet coordinated reasoning. MAC+ further improves performance when fine-tuning is possible by training agents on successful trajectories to reinforce high-reward updates; using out-of-domain trajectories yields strong gains while mitigating memorization concerns. We evaluate MAC on PII tagging in healthcare, legal, and fin
    
[^394]: FlashSampling：快速且内存高效的确切采样

    FlashSampling: Fast and Memory-Efficient Exact Sampling

    [https://arxiv.org/abs/2603.15854](https://arxiv.org/abs/2603.15854)

    FlashSampling将精确采样融合进LM头的矩阵乘法运算中，通过在片上逐块计算并添加Gumbel噪声避免在显存中物化logits张量，并以流式点对点通信替代all-gather，实现了跨最多8个GPU的快速、精确且内存高效的大词表采样。

    

    arXiv:2603.15854v4 公告类型：replace-cross 摘要：从分类分布中进行采样在数学上很简单，但在大词表解码场景中，它通常会在语言模型输出头（LM head）之后触发额外的内存流量和额外的内核调用。我们提出了FlashSampling，这是一种精确的采样原语，它将采样融合到LM头的矩阵乘法中，并且从不在HBM（高带宽显存）中物化logits张量。该方法十分简单：在芯片上逐块计算logits，添加Gumbel噪声，每行和每个词表块仅保留一个最大值，最后通过对各块进行小型归约完成采样。在张量并行解码中，FlashSampling用流式点对点写入取代了logits的all-gather（全收集）：这使得GPU到GPU的通信与计算和HBM加载相重叠，最多可扩展至8个GPU，并在大批量规模下实现接近理想的扩展性。我们的内核是精确的，因为argmax可以在分区上进行分解；针对在线和张量并行设置的分组变体通过分类分布的层次化分解同样保证了精确性。

    arXiv:2603.15854v4 Announce Type: replace-cross  Abstract: Sampling from a categorical distribution is mathematically simple, but in large-vocabulary decoding, it often triggers extra memory traffic and extra kernels after the LM head. We present FlashSampling, an exact sampling primitive that fuses sampling into the LM-head matmul and never materializes the logits tensor in HBM. The method is simple: compute logits tile-by-tile on chip, add Gumbel noise, keep only one maximizer per row and per vocabulary tile, and finish with a small reduction over tiles. In tensor-parallel decoding, FlashSampling replaces the all-gather of logits with streaming peer-to-peer writes: This overlaps GPU-to-GPU communication with computation and HBM loads across up to 8 GPUs, with near-ideal scaling at large batch sizes. Our kernel is exact because argmax decomposes over partitions; grouped variants for online and tensor-parallel settings are exact by hierarchical factorization of the categorical distribu
    
[^395]: 扩散语言模型天生具备长度感知能力

    Diffusion Language Models Are Natively Length-Aware

    [https://arxiv.org/abs/2603.06123](https://arxiv.org/abs/2603.06123)

    该论文发现使用EOS填充训练的扩散语言模型天生具备长度感知能力——其EOS预测概率即为响应长度的条件累积分布函数（CDF），并据此提出无需训练的SmartCrop解码器，通过一次前向传播读取长度分布并裁剪画布，显著提升解码效率。

    

    扩散语言模型（DLM）在固定长度的画布上进行预定步数的去噪操作。这一过程无法适应响应的长度，因此较短的响应（聊天任务中的典型情况）会在对“空”的序列结束符（EOS）token进行去噪时浪费计算资源。近期的工作通过在去噪过程中根据模型预测EOS的置信度动态调整画布大小来减少这种填充开销。我们证明了使用EOS作为填充进行训练的扩散语言模型天生具备长度感知能力：在每个位置和噪声水平下，最优的EOS概率正是响应长度的条件累积分布函数（CDF）。因此，只需对完全掩码的画布进行一次前向传播，即可恢复以提示词为条件的长度分布。我们利用这一原理提出了SmartCrop——一个极简的无需训练的解码器，它读取一次CDF，在目标分位数处裁剪画布，然后对裁剪后的窗口进行去噪——从而在三个扩散语言模型上实现更高效的解码，并在四个数学和代码推理基准上进行了验证。

    arXiv:2603.06123v2 Announce Type: replace  Abstract: Diffusion Language Models (DLMs) operate over a fixed-length canvas for a predetermined number of denoising steps. This process does not adapt to the length of the response, so short responses (typical of chat tasks) waste compute on denoising "empty" end-of-sequence (EOS) tokens. Recent work reduces this padding tax by resizing the canvas during denoising according to how confidently the model predicts EOS. We show that DLMs trained with EOS-as-padding are natively length-aware. The optimal EOS probability at every position and noise level is the conditional CDF of the response length. A single forward pass on the fully masked canvas therefore recovers the prompt-conditional length distribution. We leverage this principle for more efficient decoding on three DLMs with SmartCrop, a minimal training-free decoder that reads the CDF once, crops the canvas at a target quantile, and then denoises the cropped window. Across four math and c
    
[^396]: HiMAP-Travel：面向长周期约束旅行的分层多智能体规划

    HiMAP-Travel: Hierarchical Multi-Agent Planning for Long-Horizon Constrained Travel

    [https://arxiv.org/abs/2603.04750](https://arxiv.org/abs/2603.04750)

    HiMAP-Travel提出了一种分层多智能体框架，通过协调器与日执行器的并行分工、事务监视器、议价协议和GRPO训练的统一策略，解决了长周期硬约束旅行规划中智能体偏离全局约束的问题，并在TravelPlanner上取得了52%以上的最终通过率。

    

    序列式LLM智能体在带有预算和多样性要求等硬约束的长周期规划任务上表现不佳。随着规划的推进和上下文的增长，这些智能体会逐渐偏离全局约束。我们提出了HiMAP-Travel，这是一个分层多智能体框架，将规划任务分解为战略协调与并行的日级执行。协调器负责在各天之间分配资源，而日执行器则独立并行地规划每一天。三个关键机制支撑了这一框架：一个在并行智能体间强制执行预算和唯一性约束的事务监视器、一个允许智能体拒绝不可行子目标并触发重新规划的议价协议，以及一个通过角色条件化驱动所有智能体的、由GRPO训练的单一策略。在TravelPlanner基准上，采用Qwen3-8B的HiMAP-Travel达到了52.78%的验证集和52.65%的测试集最终通过率（FPR）。在与相同模型、训练和工具的受控对比中，它超越了……

    arXiv:2603.04750v2 Announce Type: replace  Abstract: Sequential LLM agents fail on long-horizon planning with hard constraints like budgets and diversity requirements. As planning progresses and context grows, these agents drift from global constraints. We propose HiMAP-Travel, a hierarchical multi-agent framework that splits planning into strategic coordination and parallel day-level execution. A Coordinator allocates resources across days, while Day Executors plan independently in parallel. Three key mechanisms enable this: a transactional monitor enforcing budget and uniqueness constraints across parallel agents, a bargaining protocol allowing agents to reject infeasible sub-goals and trigger re-planning, and a single policy trained with GRPO that powers all agents through role conditioning. On TravelPlanner, HiMAP-Travel with Qwen3-8B achieves 52.78% validation and 52.65% test Final Pass Rate (FPR). In a controlled comparison with identical model, training, and tools, it outperform
    
[^397]: 面向更优文本压缩的频率排序分词方法

    Frequency-Ordered Tokenization for Better Text Compression

    [https://arxiv.org/abs/2602.22958](https://arxiv.org/abs/2602.22958)

    本文提出频率排序分词（FOT）技术，利用齐普夫定律将文本转换为按频率排序的短字节码，使主流无损压缩器在压缩体积显著减小的同时实现大幅加速。

    

    我们提出了频率排序分词，这是一种简单的预处理技术，通过利用自然语言的幂律频率分布（齐普夫定律）来改进无损文本压缩。FOT 将文本切分为预训练字节对编码（BPE）分词器的冻结词表，用固定表按频率对 token 重新编号，并在任何标准压缩器之前以短字节码形式写出。由于 FOT 流的大小不到原文的一半，高压缩级别的压缩器能同时产生更小的输出并运行得更快。在 enwik8（100 MB 维基百科数据）上，FOT 使 zlib 的压缩大小减少 7.96 个百分点（pp），xz（LZMA）减少 2.24 pp，brotli 减少 1.96 pp，zstd 减少 1.44 pp，同时使包含转换在内的总压缩速度分别提升 1.6 倍、3.2 倍、1.8 倍和 5.0 倍。这些收益在 100 KB 至 1 GB（enwik9）的规模范围内、在多种不同语言上、以及在 64 KiB 以上的独立数据块上均保持稳定。

    arXiv:2602.22958v3 Announce Type: replace-cross  Abstract: We present frequency-ordered tokenization (FOT), a simple preprocessing technique that improves lossless text compression by exploiting the power-law frequency distribution of natural language (Zipf's law). FOT segments text into the frozen vocabulary of a pretrained Byte Pair Encoding (BPE) tokenizer, renumbers tokens by frequency with a fixed table, and writes them with a short byte code before any standard compressor. Because the FOT stream is less than half the size of the text, compressors at high levels produce smaller output and run faster at the same time. On enwik8 (100 MB of Wikipedia), FOT reduces the compressed size by 7.96 percentage points (pp) for zlib, 2.24 pp for xz (LZMA), 1.96 pp for brotli and 1.44 pp for zstd, while making total compression, including the transform, 1.6x, 3.2x, 1.8x and 5.0x faster. Gains hold from 100 KB to 1 GB (enwik9), across diverse languages, and on independent blocks from 64 KiB upwa
    
[^398]: 为什么数字系统是规则的？可学习性与可泛化性的作用

    Why are numeral systems regular? The role of learnability and generalisability

    [https://arxiv.org/abs/2602.21720](https://arxiv.org/abs/2602.21720)

    本文通过构建包含20,732个数字系统的数据集并以机器学习模拟人类学习，证明了规则数字系统之所以普遍存在，是因为规则性使学习者能够提取高度可学习、可压缩且可泛化的表示。

    

    人类递归数字系统（例如汉语或英语十进制数字等计数系统）与许多其他语言系统一样，高度规则，即它们可以用简单的语法来表示。我们有兴趣建模在语言演化过程中是什么压力选择了这样的表示形式。遵循先前将跨语言倾向与学习偏差联系起来的研究，我们假设规则系统之所以常见，是因为规则性允许提取高度可学习、高度可压缩的表示。我们编制了一个包含20,732个独特数字系统（包括人类系统和人工系统）的数据集，并采用强化学习和监督学习作为人类学习的高级类比进行实验。实验证实，高度规则的人类（类人类）系统确实比未见过的不规则系统更易学习，但前提是将可学习性视为推导出可泛化表示的能力。

    arXiv:2602.21720v3 Announce Type: replace-cross  Abstract: Human recursive numeral systems (e.g. counting systems such as Mandarin or English base-10 numerals) are, like many other linguistic systems, highly regular, i.e. they can be represented by a simple grammar. We are interested in modelling what pressures select for such representations over the course of linguistic evolution. Following prior work that relates cross-linguistic tendencies to biases in learning, we hypothesise that regular systems are common because regularity allows the extraction of highly-learnable, highly-compressible representations. We compile a dataset of 20,732 unique numeral systems (both human and artificial) and experiment with both reinforcement and supervised learning as high-level analogues for human learning. Experiments confirm that highly regular human(-like) systems are indeed more learnable than unattested irregular systems, but only when learnability is taken as the capacity to derive a generali
    
[^399]: 学会保持安全：微调过程中针对安全退化的干预引导自适应正则化

    Learning to Stay Safe: Intervention-Guided Adaptive Regularization against Safety Degradation during Fine-Tuning

    [https://arxiv.org/abs/2602.17546](https://arxiv.org/abs/2602.17546)

    A-Reg 框架通过对对齐模型内部激活进行干预，为每个训练响应自适应调整正则化强度，从而在微调过程中有效防止安全退化，同时几乎不牺牲下游任务的准确率。

    

    指令跟随语言模型在微调过程中容易发生安全退化，即使是在良性数据上进行微调，同时它们也更容易受到系统性破坏对齐能力的对抗性更新的影响。现有防御方法虽然能限制这种退化，但代价是损害下游任务的准确率。我们提出了 A-Reg，这是一个微调框架，它通过对对齐模型的内部激活进行干预，来针对每个训练响应自适应地调整正则化强度。在四个模型上的实验表明，在直接有害微调以及身份偏移、后门投毒等对抗性微调攻击下，A-Reg 相比标准监督微调和当代其他微调阶段防御方法取得了更低的平均攻击成功率。在良性指令微调后，与 SFT 相比，A-Reg 也减少了有害输出。在包含少量有害样本的情况下，A-Reg 在减少有害输出的同时，保持了良性任务上的平均准确率。

    arXiv:2602.17546v3 Announce Type: replace  Abstract: Instruction-following language models are vulnerable to safety degradation during fine-tuning, even on benign data, and are further susceptible to adversarial updates that systematically erode alignment. Existing defenses can limit this degradation at the cost of downstream task accuracy. We introduce A-Reg, a fine-tuning framework that uses interventions on the aligned model's internal activations to adapt the strength of regularization to each training response. Across four models, A-Reg achieves lower mean attack success rates than standard supervised fine-tuning (SFT) and other contemporary fine-tuning-stage defenses under direct harmful fine-tuning and adversarial fine-tuning attacks such as identity shifting and backdoor poisoning. It also reduces harmful outputs relative to SFT after benign instruction tuning. With a small fraction of harmful examples, A-Reg reduces harmful outputs while keeping mean accuracy on the benign tas
    
[^400]: 视觉虫洞：异构多智能体系统中的潜空间通信

    Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems

    [https://arxiv.org/abs/2602.15382](https://arxiv.org/abs/2602.15382)

    该论文提出“视觉虫洞”，将视觉-语言模型的视觉输入接口重新用于通信通道，通过通用视觉编解码器和共享参考空间，使冻结的异构多智能体之间能够以仅需O(N)组件的架构进行潜空间连续通信。

    

    异构多智能体系统通过统一的通信接口将具有不同能力的模型组合在一起。直接交换内部状态需要在模型特定的表示之间进行转换，并控制中间计算过程。我们提出了“视觉虫洞”，它将视觉-语言模型的视觉输入接口重新用于冻结的异构智能体之间的连续通信。通用视觉编解码器将每个发送方的潜空间推演编码为固定大小的消息，通过共享参考空间进行映射，并将接收到的消息解码到接收方的图像标记区间中。每模型的编解码器和仿射参考映射构成一个枢纽-辐射架构，对于N个模型仅需O(N)个组件。每个模型通过在锚文本上进行自蒸馏来独立学习其编解码器，而共享锚点的对齐使编解码器可在不同通信伙伴之间复用。在四个VLM家族、六种团队配置上（原文在此处截断）……

    arXiv:2602.15382v3 Announce Type: replace  Abstract: Heterogeneous multi-agent systems combine models with different capabilities through a common communication interface. Exchanging internal states directly requires translating between model-specific representations and controlling intermediate computation. We introduce the Vision Wormhole, which repurposes the visual input interface of Vision-Language Models (VLMs) for continuous communication between frozen heterogeneous agents. A Universal Visual Codec encodes each sender's latent rollout into a fixed-size message, maps it through a shared reference space, and decodes received messages into the receiver's image-token span. Per-model codecs and affine reference maps form a hub-and-spoke architecture with $O(N)$ components for $N$ models. Each model learns its codec independently through self-distillation on anchor texts, and shared-anchor alignment enables reuse across communication partners. Across four VLM families, six team confi
    
[^401]: 停止奖励幻觉步骤：面向小型推理模型的忠实性感知步级强化学习

    Stop Rewarding Hallucinated Steps: Faithfulness-Aware Step-Level Reinforcement Learning for Small Reasoning Models

    [https://arxiv.org/abs/2602.05897](https://arxiv.org/abs/2602.05897)

    该论文提出FaithRL，通过过程奖励模型提供的显式忠实性奖励和截断重采样策略，在步骤级别抑制小型推理模型中间推理过程中的忠实性幻觉。

    

    随着大语言模型变得更小、更高效，小型推理模型（SRMs）对于在资源受限环境中实现思维链推理至关重要。然而，它们容易产生忠实性幻觉，尤其是在中间推理步骤中。现有的基于在线强化学习的缓解方法依赖于基于结果的奖励或粗粒度的思维链评估，当最终答案正确时，这可能会无意中强化不忠实的推理过程。为了解决这些局限性，我们提出了忠实性感知步级强化学习方法，通过来自过程奖励模型的显式忠实性奖励引入步级监督，并结合一种隐式截断重采样策略从忠实前缀中生成对比信号，同时缓解步级奖励带来的奖励作弊问题。在多个小型推理模型和开放书籍问答基准上的实验证明了该方法的有效性。

    arXiv:2602.05897v3 Announce Type: replace  Abstract: As large language models become smaller and more efficient, small reasoning models (SRMs) are crucial for enabling chain-of-thought (CoT) reasoning in resource-constrained settings. However, they are prone to faithfulness hallucinations, especially in intermediate reasoning steps. Existing mitigation methods based on online reinforcement learning rely on outcome-based rewards or coarse-grained CoT evaluation, which can inadvertently reinforce unfaithful reasoning when the final answer is correct. To address these limitations, we propose Faithfulness-Aware Step-Level Reinforcement Learning (FaithRL), introducing step-level supervision via explicit faithfulness rewards from a process reward model, together with an implicit truncated resampling strategy that generates contrastive signals from faithful prefixes, while also mitigating reward hacking from step-level rewards. Experiments across multiple SRMs and Open-Book QA benchmarks demo
    
[^402]: 咨询式解码：面向精确放射学报告生成的渐进式视觉专家注入

    Consultative Decoding: Progressive Visual Expert Injection for Accurate Radiology Report Generation

    [https://arxiv.org/abs/2602.04617](https://arxiv.org/abs/2602.04617)

    该论文提出咨询式解码框架，通过渐进式视觉专家注入直接干预大型视觉-语言模型的逐层解码过程并选择性融入视觉证据，从而缓解幻觉问题、提升放射学报告生成的准确性。

    

    放射学报告生成旨在从医学图像中产出准确且连贯的诊断。尽管大型视觉-语言模型提升了报告的流畅性与准确性，但它们仍受幻觉问题困扰，会生成看似合理却缺乏输入图像支持的病理描述。现有方法主要依赖外部知识引导来促进生成文本与视觉信息之间的对齐，然而这些方法往往忽略了预训练模型中固有的解码先验以及视觉-语言对齐偏差，且由于依赖人为构建的引导而缺乏鲁棒性。本文提出咨询式解码，这是一种渐进式视觉专家注入框架，可直接干预大型视觉-语言模型的内部解码过程。它将报告生成视为一系列逐层咨询的过程，解码器在其中选择性地融入视觉证据……

    arXiv:2602.04617v3 Announce Type: replace  Abstract: Radiology Report Generation aims to produce accurate and coherent diagnostics from medical images. Although large vision-language models improve report fluency and accuracy, they still suffer from hallucinations by generating plausible pathological descriptions that are not supported by the input images. Existing methods primarily rely on external knowledge guidance to facilitate the alignment between generated text and visual information. However, these approaches often ignore the inherent decoding priors and vision-language alignment biases in pretrained models and lack robustness due to reliance on constructed guidance. In this paper, we propose Consultative Decoding, a progressive visual expert injection framework that directly intervenes in the internal decoding process of large vision-language models. It treats report generation as a sequence of layer-wise consultations, where the decoder selectively incorporates visual evidenc
    
[^403]: 面向多比特大语言模型水印的WorldCup采样

    WorldCup Sampling for Multi-bit LLM Watermarking

    [https://arxiv.org/abs/2602.01752](https://arxiv.org/abs/2602.01752)

    提出WorldCup多比特水印框架，将采样过程建模为结构化通信信道，通过分层竞争机制嵌入消息比特，并借助熵感知调制与置信度感知解码，在保持文本质量的同时实现鲁棒的消息恢复。

    

    随着大语言模型生成的文本越来越接近人类写作，水印技术已成为一种超越单纯检测、实现可靠溯源的有前景的解决方案。虽然多比特水印能够实现更丰富的来源信息编码，但现有方法通常通过引入静态logit扰动和基于计数的解码策略来扩展零比特水印方案，而随着载荷的增加，这种方式会降低文本质量并损害解码的鲁棒性。在本文中，我们提出了WorldCup——一个面向大语言模型的多比特水印框架，它将采样过程建模为结构化通信信道，并通过由互补信号引导的分层竞争机制来嵌入消息比特。此外，WorldCup引入了熵感知调制以保持生成质量，并通过考虑token级可靠性的置信度感知解码实现鲁棒的消息恢复。全面的实验...

    arXiv:2602.01752v3 Announce Type: replace  Abstract: As large language models (LLMs) generate increasingly human-like text, watermarking has emerged as a promising solution for reliable attribution beyond mere detection. While multi-bit watermarking enables richer provenance encoding, existing approaches typically extend zero-bit watermarking schemes by introducing static logit perturbations and counting-based decoding strategies, which can degrade text quality and compromise decoding robustness as the payload increases. In this paper, we propose WorldCup, a multi-bit watermarking framework for LLMs that models the sampling process as a structured communication channel and embeds message bits through a hierarchical competition mechanism guided by complementary signals. Moreover, WorldCup incorporates entropy-aware modulation to preserve generation quality and enables robust message recovery via confidence-aware decoding that accounts for token-level reliability. Comprehensive experimen
    
[^404]: A2Eval：面向具身大脑的智能体化自动评估框架

    A2Eval: Agentic and Automated Evaluation for Embodied Brain

    [https://arxiv.org/abs/2602.01640](https://arxiv.org/abs/2602.01640)

    A2Eval是首个通过数据智能体与评估智能体协同工作，实现具身VLM基准构建与评估全流程自动化的智能体框架，可将评估套件压缩85%、整体计算成本降低77%，并提供最高4.6倍加速且保持评估质量。

    

    当前具身视觉语言模型的评估依赖于静态的、由专家定义的、人工标注的基准，这些基准存在严重的冗余和覆盖不均衡问题。这种劳动密集型范式消耗大量计算与标注资源，推高成本，并扭曲模型排名，最终抑制了迭代开发。为解决这一问题，我们提出了智能体化自动评估框架A2Eval，这是首个通过两个协作智能体实现基准构建与评估自动化的智能体框架。其中，数据智能体自主归纳能力维度并组装均衡、精简的评估套件，而评估智能体则合成并验证可执行的评估流水线，从而实现完全自主、高保真的评估。在10个基准和32个模型上的评估表明，A2Eval将评估套件压缩了85%，将整体计算成本降低了77%，并在保持评估质量的同时提供高达4.6倍的加速。

    arXiv:2602.01640v2 Announce Type: replace  Abstract: Current embodied VLM evaluation relies on static, expert-defined, manually annotated benchmarks that exhibit severe redundancy and coverage imbalance. This labor-intensive paradigm drains computational and annotation resources, inflates costs, and distorts model rankings, ultimately stifling iterative development. To address this, we propose Agentic Automatic Evaluation (A2Eval), the first agentic framework that automates benchmark curation and evaluation through two collaborative agents. The Data Agent autonomously induces capability dimensions and assembles a balanced, compact evaluation suite, while the Eval Agent synthesizes and validates executable evaluation pipelines, enabling fully autonomous, high-fidelity assessment. Evaluated across 10 benchmarks and 32 models, A2Eval compresses evaluation suites by 85%, reduces overall computational costs by 77%, and delivers up to a $4.6\times$ speedup while preserving evaluation quality
    
[^405]: AR-Omni：一个用于任意到任意生成的统一自回归模型

    AR-Omni: A Unified Autoregressive Model for Any-to-Any Generation

    [https://arxiv.org/abs/2601.17761](https://arxiv.org/abs/2601.17761)

    AR-Omni 提出了一个无需外部生成解码器的统一自回归模型，通过共享多模态 token 流和单一解码器，实现了文本、图像与语音的任意到任意理解与生成。

    

    真实世界的感知与交互本质上是多模态的，涵盖视觉、语音和语言。这推动了“全模态”（Omni）多模态大语言模型（MLLMs）的发展，这类模型能够跨多种模态处理和生成内容。尽管全模态多模态大语言模型近来取得了进展，但大多数现有系统仍依赖外部的生成解码器，这使得统一训练和推理变得复杂。自回归（AR）范式在文本领域取得了显著成功，基于离散 token 流和单一解码器提供了一种优雅且可扩展的解决方案。受此成功的启发，我们提出了 AR-Omni，这是一个统一的自回归模型，无需依赖外部生成解码器即可支持任意到任意的生成。AR-Omni 通过单一的自回归生成范式、共享的多模态 token 流和单一解码器，支持文本、图像和语音的理解与生成。

    arXiv:2601.17761v2 Announce Type: replace-cross  Abstract: Real-world perception and interaction are inherently multimodal, including vision, speech, and language. This has driven the development of "Omni" Multimodal Large Language Models (MLLMs), capable of processing and generating content across multiple modalities. Despite recent progress in Omni MLLMs, most existing systems still rely on external generative decoders, complicating unified training and inference. The autoregressive (AR) paradigm has achieved remarkable success in the text domain, offering an elegant and scalable solution based on the discrete token stream and a single decoder. Inspired by this success, we present AR-Omni, a unified autoregressive model that supports any-to-any generation without relying on external generative decoders. AR-Omni supports text, image, and speech understanding and generation through a single autoregressive generation paradigm, a shared multimodal token stream, and a single decoder. To e
    
[^406]: 行动背后的原因：通过智能体归因揭示内在驱动因素

    The Why Behind the Action: Unveiling Internal Drivers via Agentic Attribution

    [https://arxiv.org/abs/2601.15075](https://arxiv.org/abs/2601.15075)

    该论文提出了一个通用智能体归因框架，通过分层方法识别驱动LLM智能体行动的内在因素，突破了传统上仅针对失败轨迹定位显式错误的局限，从而增强智能体行为的可解释性、问责性与治理能力。

    

    基于大语言模型（LLM）的智能体被广泛应用于客服、网页导航和软件工程等现实场景中。随着这些系统变得更加自主并被大规模部署，理解智能体为何采取某个特定行动，对于问责与治理而言变得日益重要。然而，现有研究主要聚焦于“失败归因”，即在不成功的轨迹中定位显式错误，这不足以解释智能体行为背后的原因。为弥合这一差距，我们提出了一个新颖的“通用智能体归因”框架，旨在识别驱动智能体行动的内在因素，而不受任务成败结果的影响。我们的框架以分层方式运作，以应对智能体交互的复杂性。具体而言，在组件层面，我们采用时序似然动态来识别关键交互……

    arXiv:2601.15075v3 Announce Type: replace  Abstract: Large Language Model (LLM)-based agents are widely used in real-world applications such as customer service, web navigation, and software engineering. As these systems become more autonomous and are deployed at scale, understanding why an agent takes a particular action becomes increasingly important for accountability and governance. However, existing research predominantly focuses on \textit{failure attribution} to localize explicit errors in unsuccessful trajectories, which is insufficient for explaining \textbf{the reason behind agent behaviors}. To bridge this gap, we propose a novel framework for \textbf{general agentic attribution}, designed to identify the internal factors driving agent actions regardless of the task outcome. Our framework operates hierarchically to manage the complexity of agent interactions. Specifically, at the \textit{component level}, we employ temporal likelihood dynamics to identify critical interactio
    
[^407]: 当相同的系数抵达不同的地方：大语言模型间分词器移植中的非对称可实现性

    When the Same Coefficients Reach Different Places: Asymmetric Realizability in Transplanting Tokenizers across Large Language Models

    [https://arxiv.org/abs/2601.00065](https://arxiv.org/abs/2601.00065)

    该论文揭示了大语言模型分词器移植中的一种“非对称可实现性”安全漏洞——同一系数向量在捐赠模型中统计惰性却在基础模型中产生高显著重构，据此可构造能通过权重合并且在LoRA微调下依然存活的“破坏者词元”后门。

    

    摘要（arXiv:2601.00065v4，公告类型：replace-cross）：在跨词表模型组合中的分词器移植（tokenizer transplant）方法将仅存在于捐赠模型中的嵌入行重构为共享词汇锚点上的加权组合，并在基础模型上复用这些系数。我们识别出这种重构的一个结构性几何性质：同一系数向量在捐赠模型与基础模型的锚点张成空间中会到达不同的集合，形成一种“非对称可实现性”（asymmetric realizability）差距。在65个捐赠-基础模型对上使用OMP，并通过CLP、WECHSEL和FOCUS进行跨算子验证，我们构造了“破坏者词元”（breaker tokens）：这种单一系数向量在捐赠模型锚点张成空间中保持统计惰性，却在基础模型中产生高显著性的重构。同一个Gemma-2-2B捐赠检查点可以对来自五个模型家族的13个不同下游基础模型实现这一构造。植入的方向能够通过权重合并，且干净的参考保持不变。在一个部署者案例研究中，标准的LoRA微调抑制了（原文摘要至此截断）

    arXiv:2601.00065v4 Announce Type: replace-cross  Abstract: Tokenizer transplant in cross-vocabulary model composition reconstructs donor-only embedding rows as weighted combinations over shared lexical anchors and reuses those coefficients on the base. We identify a structural geometric property of this reconstruction: the same coefficient vector reaches different sets in the donor and base anchor spans, an \emph{asymmetric realizability} gap. Across 65 donor-base pairs under OMP, with cross-operator validation on CLP, WECHSEL, and FOCUS, we construct \textit{breaker tokens}: single coefficient vectors that remain statistically inert in the donor anchor span while producing a high-salience reconstruction in the base. The same Gemma-2-2B donor checkpoint admits this construction against 13 different downstream bases drawn from five model families. The planted direction passes weight-merging with a clean reference unchanged. In a deployer case study, standard LoRA fine-tuning suppresses 
    
[^408]: 从本质到防御：面向嵌入即服务版权保护的自适应语义感知水印方法

    From Essence to Defense: Adaptive Semantic-aware Watermarking for Embedding-as-a-Service Copyright Protection

    [https://arxiv.org/abs/2512.16439](https://arxiv.org/abs/2512.16439)

    提出SemMark——首个基于语义的水印方法，通过将嵌入空间划分为水印区域并以自适应权重注入语义感知的水印信号，在保证可靠性与隐蔽性的同时显著提升水印多样性，从而有效保护嵌入即服务的版权免受模仿攻击。

    

    得益于大型语言模型在自然语言理解与生成方面的卓越能力，嵌入即服务已成为一种成功的商业范式。然而，先前的研究表明，嵌入即服务容易受到模仿攻击。现有方法通过水印技术保护嵌入即服务的知识产权，但在很大程度上忽略了嵌入最重要的属性——语义，导致水印的多样性、隐蔽性和无害性受限。为此，我们提出了SemMark，一种新颖的基于语义的水印范式，也是首个基于语义设计水印机制并注入样本特定水印的方法。SemMark将嵌入空间划分为水印区域，并以自适应的水印权重注入语义感知的水印信号。这些设计在实现可靠验证与隐蔽水印注入的同时，显著提升了水印的多样性……

    arXiv:2512.16439v2 Announce Type: replace-cross  Abstract: Benefiting from the superior capabilities of large language models in natural language understanding and generation, Embeddings-as-a-Service (EaaS) has emerged as a successful commercial paradigm. However, prior studies have revealed that EaaS is vulnerable to imitation attacks. Existing methods protect the intellectual property of EaaS through watermarking, but largely ignore the most important property of embedding: semantics, resulting in limited diversity, stealthiness, and harmlessness. To this end, we propose SemMark, a novel semantic-based watermarking paradigm and the first method to design watermarking mechanisms and inject sample-specific watermarks based on semantics. SemMark partitions the embedding space into watermark regions and injects semantic-aware watermark signals with adaptive watermark weights. These designs enable reliable verification and stealthy watermarking while substantially improving watermark dive
    
[^409]: $How^{2}$：如何从程序性“怎么做”问题中学习

    $How^{2}$: How to learn from procedural How-to questions

    [https://arxiv.org/abs/2510.11144](https://arxiv.org/abs/2510.11144)

    提出了$How^{2}$记忆智能体框架，使智能体能够在交互式环境中提出“怎么做”问题、存储并复用答案，从而实现终身学习。

    

    面对规划问题的智能体可以利用“怎么做”问题的答案来减少不确定性并填补知识空白，从而帮助其解决当前和未来的任务。然而，这类问题具有开放性本质——“我该如何做X？”的有效答案可以从可执行的动作到对X子目标的高层描述——这使得AI智能体难以提出这些问题，AI专家也难以以支持高效规划的方式回答这些问题。我们提出了$How^{2}$，一个记忆智能体框架，使智能体能够提出“怎么做”问题、存储答案，并在交互式环境中复用这些答案以实现终身学习。我们在Plancraft（一个Minecraft合成环境）中评估了我们的方法，在该环境中智能体需要通过操作库存物品来完成组装任务。使用在不同抽象层次上作答的教师模型——从可执行的动作序列到高层子目标描述——我们表明终身学习智能体最能从……

    arXiv:2510.11144v3 Announce Type: replace  Abstract: An agent facing a planning problem can use answers to how-to questions to reduce uncertainty and fill knowledge gaps, helping it solve both current and future tasks. However, their open ended nature, where valid answers to "How do I X?" range from executable actions to high-level descriptions of X's sub-goals, makes them challenging for AI agents to ask, and for AI experts to answer, in ways that support efficient planning. We introduce $How^{2}$, a memory agent framework that enables agents to ask how-to questions, store the answers, and reuse them for lifelong learning in interactive environments. We evaluate our approach in Plancraft, a Minecraft crafting environment, where agents must complete an assembly task by manipulating inventory items. Using teacher models that answer at varying levels of abstraction, from executable action sequences to high-level subgoal descriptions, we show that lifelong learning agents benefit most fro
    
[^410]: 从延迟转交到学习：面向大语言模型级联的在线上下文知识蒸馏

    From Deferral to Learning: Online In-Context Knowledge Distillation for LLM Cascades

    [https://arxiv.org/abs/2509.22984](https://arxiv.org/abs/2509.22984)

    提出Inter-Cascade在线交互框架，让强模型在解决转交查询时生成可复用的问题解决策略并存入动态知识库，通过相似性检索增强弱模型上下文，使其无需参数微调即可持续“在职学习”，将LLM级联从静态延迟机制升级为在线学习系统。

    

    标准的大语言模型（LLM）级联通过将困难查询从弱模型转交给强模型来提升效率。然而，这类系统通常是静态的：当面对重复或语义相似的查询时，它们会冗余地咨询昂贵的强模型，无法在推理过程中进行自适应。为解决这一问题，我们提出了Inter-Cascade，一个在线、交互式的框架，它将强模型从临时的辅助者转变为长期的教师。在我们的方法中，当强模型解决一个被转交的查询时，它会生成一个通用且可复用的问题解决策略。这些策略被存储在一个动态知识库中，并通过相似性匹配进行检索，以增强弱模型处理未来查询时的上下文。这使得弱模型无需昂贵的参数微调即可“在职学习”；从机制上讲，Inter-Cascade是对强模型积累的问题解决经验进行在线检索增强提示，并且无需……（摘要在此处截断）

    arXiv:2509.22984v3 Announce Type: replace  Abstract: Standard LLM cascades improve efficiency by deferring difficult queries from weak to strong models. However, these systems are typically static: when faced with repeated or semantically similar queries, they redundantly consult the expensive model, failing to adapt during inference. To address this, we propose Inter-Cascade, an online, interactive framework that transforms the strong model from a temporary helper into a long-term teacher. In our approach, when the strong model resolves a deferred query, it generates a generalized, reusable problem-solving strategy. These strategies are stored in a dynamic repository and retrieved via similarity matching to augment the weak model's context for future queries. This enables the weak model to "learn" on the job without expensive parameter fine-tuning; mechanically, Inter-Cascade is online retrieval-augmented prompting over the strong model's accumulated problem-solving experience, and no
    
[^411]: 免训练的多模态大语言模型编排

    Training-Free Multimodal Large Language Model Orchestration

    [https://arxiv.org/abs/2508.10016](https://arxiv.org/abs/2508.10016)

    该论文提出一种免训练的 LLM 编排框架，通过 LLM 控制器、跨模态记忆和统一交互层三个组件，无需梯度训练即可将现成的模态专家整合为统一的多模态系统，大幅降低数据和计算成本并提升可扩展性。

    

    构建交互式全模态助手通常依赖于端到端的多模态对齐来融合异构模态，这会带来巨大的数据和计算成本，并限制了可扩展性。我们提出了免训练大语言模型编排框架（LLM Orchestration），这是一种无需训练的编排框架，能够将现成的模态专家集成到统一的多模态输入-输出系统中，而无需额外的基于梯度的集成训练。LLM Orchestration 包含三个组件：（1）一个 LLM 控制器，用于推断用户意图并发出显式控制令牌来进行专家选择与排序，实现受协议约束且可审计的路由；（2）以文本为中心的跨模态记忆，将多模态证据压缩为结构化记录，以便进行轻量级检索与复用，减少跨轮次的冗余专家调用；（3）一个统一的交互层，负责执行路由和记忆调度（摘要在此处被截断）。

    arXiv:2508.10016v5 Announce Type: replace  Abstract: Building interactive omni-modal assistants often relies on end-to-end multimodal alignment to fuse heterogeneous modalities, which incurs substantial data and compute costs and limits extensibility. We present Training-Free Large Language Model Orchestration (LLM Orchestration), a training-free orchestration framework that integrates off-the-shelf modality experts into a unified multimodal input--output system without additional gradient-based training for integration. LLM Orchestration comprises three components: (1) an LLM controller that infers user intent and emits explicit control tokens for expert selection and sequencing, enabling protocol-constrained and auditable routing; (2) a text-centric cross-modal memory that compresses multimodal evidence into structured records for lightweight retrieval and reuse, reducing redundant expert invocations across turns; and (3) a unified interaction layer that executes routing and memory d
    
[^412]: 通过确定性引导的反思抑制实现大型推理语言模型的高效推理

    Efficient Reasoning for Large Reasoning Language Models via Certainty-Guided Reflection Suppression

    [https://arxiv.org/abs/2508.05337](https://arxiv.org/abs/2508.05337)

    该论文提出CGRS方法，通过在模型对当前回答具有高置信度时动态抑制反思触发词的生成，无需重训练即可在保持推理准确性的同时有效缓解大型推理语言模型的过度思考问题，降低token消耗和推理成本。

    

    近期的大型推理语言模型（LRLMs）采用长思维链推理并伴随复杂的反思行为，通常由特定触发词（如“Wait”和“Alternatively”）来标记，以提升性能。然而，这些反思行为可能导致过度思考问题，即生成冗余的推理步骤，不必要地增加token使用量、提高推理成本并降低实际效用。在本文中，我们提出了确定性引导的反思抑制（CGRS），这是一种新颖的方法，能够在保持推理准确性的同时缓解LRLMs中的过度思考问题。CGRS通过在模型对当前回答表现出高置信度时动态抑制其生成反思触发词来运作，从而在不损害输出质量的前提下防止冗余的反思循环。我们的方法与模型无关，无需重新训练或修改架构，并且可以集成到（摘要在此处截断）……

    arXiv:2508.05337v3 Announce Type: replace-cross  Abstract: Recent Large Reasoning Language Models (LRLMs) employ long chain-of-thought reasoning with complex reflection behaviors, typically signaled by specific trigger words (e.g., "Wait" and "Alternatively") to enhance performance. However, these reflection behaviors can lead to the overthinking problem where the generation of redundant reasoning steps that unnecessarily increase token usage, raise inference costs, and reduce practical utility. In this paper, we propose Certainty-Guided Reflection Suppression (CGRS), a novel method that mitigates overthinking in LRLMs while maintaining reasoning accuracy. CGRS operates by dynamically suppressing the model's generation of reflection triggers when it exhibits high confidence in its current response, thereby preventing redundant reflection cycles without compromising output quality. Our approach is model-agnostic, requires no retraining or architectural modifications, and can be integrat
    
[^413]: ProCut：基于归因估计的大语言模型提示压缩

    ProCut: LLM Prompt Compression via Attribution Estimation

    [https://arxiv.org/abs/2508.02053](https://arxiv.org/abs/2508.02053)

    ProCut是一个无需训练、与模型无关的提示压缩框架，通过归因分析将提示分割为语义单元、量化其对任务的贡献并剪除低效组件，在生产环境中实现78%的token缩减且不损害任务性能。

    

    在大规模工业级大语言模型系统中，随着团队不断加入任务指令、少样本示例和启发式规则等部分以增强鲁棒性和覆盖范围，提示模板往往会扩展到数千个token。这种扩展导致提示臃肿、难以维护，并带来显著的推理延迟和服务成本。为解决这一问题，我们提出了基于归因估计的提示压缩框架ProCut，这是一个灵活、与具体LLM无关、无需训练的方法，通过归因分析来压缩提示。ProCut将提示模板分割为具有语义意义的单元，量化各单元对任务性能的影响，并剪除低效用的组件。通过在五个公开基准数据集和真实工业提示上的大量实验，我们证明ProCut实现了大幅的提示规模缩减（生产环境中token减少78%），同时保持甚至略微提升了任务性能。

    arXiv:2508.02053v3 Announce Type: replace  Abstract: In large-scale industrial LLM systems, prompt templates often expand to thousands of tokens as teams iteratively incorporate sections such as task instructions, few-shot examples, and heuristic rules to enhance robustness and coverage. This expansion leads to bloated prompts that are difficult to maintain and incur significant inference latency and serving costs. To address this, we introduce Prompt Compression via Attribution Estimation (ProCut), a flexible, LLM-agnostic, training-free framework that compresses prompts through attribution analysis. ProCut segments prompt templates into semantically meaningful units, quantifies their impact on task performance, and prunes low-utility components. Through extensive experiments on five public benchmark datasets and real-world industrial prompts, we show that ProCut achieves substantial prompt size reductions (78% fewer tokens in production) while maintaining or even slightly improving t
    
[^414]: StateGen：一个用于评估大语言模型顺序工具调用能力的自动化框架

    StateGen: An Automated Framework for Evaluating LLMs on Sequential Tool Invocation

    [https://arxiv.org/abs/2507.09481](https://arxiv.org/abs/2507.09481)

    StateGen提出一种反向生成的自动化框架：先通过覆盖引导的模糊测试生成带显式状态转换与副作用的可执行API调用轨迹，再将其转化为自然语言任务，从而为评估大语言模型的有状态顺序工具调用能力构建可执行基准。

    

    将外部API工具集成到大语言模型（LLM）中，使其能够处理复杂的现实世界任务，然而针对LLM工具使用的测试、评估与分析仍处于早期阶段。现有的大多数基准测试依赖人工收集的测试用例，其中许多无法自动检查语义正确性，而是依赖字符串匹配等静态方法；此外，这些基准往往忽视了实践中常见的顺序API调用之间的交互。我们提出了StateGen，一个用于构建可执行基准测试的自动化框架，专门针对有状态的顺序工具调用。StateGen采用反向生成范式：它不是从用户提示出发手动推导参考解决方案，而是通过具有覆盖引导的模糊测试器生成可执行的API调用轨迹，显式建模状态转换与副作用，随后将这些轨迹转化为自然语言任务描述。这一设计保留了（原文在此处截断）……

    arXiv:2507.09481v3 Announce Type: replace-cross  Abstract: Integrating external API tools enables Large Language Models (LLMs) to tackle complex real-world tasks, yet testing, evaluation, and analysis of LLM tool use remain in their early stages. Most existing benchmarks rely on manually collected test cases, many of which cannot be automatically checked for semantic correctness and instead depend on static methods such as string matching. They also often overlook interactions across sequential API calls common in practice. We introduce StateGen, an automated framework for constructing executable benchmarks for stateful, sequential tool invocation. StateGen uses a reverse-generation paradigm. Instead of starting from user prompts and manually deriving reference solutions, it generates executable API-call traces via a coverage-guided fuzzer with explicitly modeled state transitions and side effects, then translates those traces into natural-language task descriptions. This design preser
    
[^415]: 迈向马其顿语（一种低资源语言）的开放基础语言模型与语料库

    Towards Open Foundation Language Model and Corpus for Macedonian: A Low-Resource Language

    [https://arxiv.org/abs/2506.09560](https://arxiv.org/abs/2506.09560)

    该研究为低资源语言马其顿语构建了最大语料库（40GB文本、35亿词）、本土文化指令数据集和评估基准套件，并训练出最先进的80亿参数开放模型domestic-yak。

    

    全球技术应用的不断增长带来了对大众可用新工具的需求。大型语言模型（LLM）在这方面提供了巨大的机遇，但它们在低资源语言上的能力仍然有限，限制了这类语言使用国家的相关应用。我们创建了多种资源，以促进大语言模型的普及并支持马其顿语的研究进展。我们收集了迄今为止最大的马其顿语语料库，包含40GB的文本数据，总计35亿词。为支持对话式应用，我们收集了一个包含10.6万条实例的指令数据集，并经过精心构建以确保其植根于本地文化。为进行评估，我们构建了一个涵盖七个基准测试的马其顿语评估套件。最后，我们在精心整理的数据集上训练了domestic-yak——一个最先进的80亿参数模型，并使用新构建的基准测试将其与八个基线模型进行评估比较。

    arXiv:2506.09560v2 Announce Type: replace  Abstract: The increase in technological adoption worldwide comes with demands for novel tools to be used by the general population. Large Language Models (LLMs) provide a great opportunity in this respect, but their capabilities remain limited for low-resource languages, restricting applications in countries where such languages are spoken. We create several resources to facilitate the adoption of LLMs and to support research advancements for Macedonian. We collect the largest Macedonian corpus to date, consisting of 40GB of textual data and totaling 3.5B words. To support conversational applications, we collect a 106k-instance instruction dataset, carefully built to be culturally grounded. For evaluation, we construct a Macedonian evaluation suite covering seven benchmarks. Finally, we train domestic-yak, a state-of-the-art 8B-parameter model, on our curated datasets and evaluate it against eight baseline models using the newly constructed be
    
[^416]: 压缩破解：迈向大语言模型内在评估的统一信息学与几何视角

    Compression Hacking: Towards a Unified Informatics and Geometric Perspective on Intrinsic Evaluation of Large Language Models

    [https://arxiv.org/abs/2505.17793](https://arxiv.org/abs/2505.17793)

    该论文揭示了大语言模型表征中的“压缩破解”现象——噪声主导的方向通过牺牲空间均匀性制造高压缩率的假象，并提出三种融合几何畸变分析的精炼压缩度量指标，构建了统一信息学与几何视角的大语言模型内在评估框架。

    

    近来，“压缩即智能”的概念为大语言模型提供了一种新颖的信息学度量视角，强调高度结构化的表征标志着大语言模型的智能表现。然而，从几何的角度来看，高度压缩的大语言模型表征空间往往会退化为高度各向异性的状态，这阻碍了大语言模型理解指令的能力，并直接影响其性能。我们发现这种压缩与各向异性的同步现象本质上是大语言模型表征中的“压缩破解”，即以噪声为主导的方向通过牺牲空间均匀性来制造高压缩率的假象。基于此，我们通过引入几何畸变分析提出了三种精炼的压缩度量指标，并将它们整合到一个内在评估框架中。这些精炼的指标与大语言模型的压缩表现具有很强的对齐性。

    arXiv:2505.17793v4 Announce Type: replace  Abstract: Recently, the concept of "compression as intelligence" has provided a novel informatics metric perspective for large language models (LLMs), emphasizing that highly structured representations signify the intelligence performance of LLMs. However, from a geometric standpoint, the representation space of highly compressed LLMs tends to degenerate into a highly anisotropic state, which hinders the LLM's ability to comprehend instructions and directly impacts its performance. We found this compression-anisotropy synchronicity is essentially the "Compression Hacking" in LLMs representations, where noise-dominated directions tend to create the illusion of high compression rates by sacrificing spatial uniformity. Based on this, we propose three refined compression metrics by incorporating geometric distortion analysis and integrate them into an intrinsic-evaluation framework. The refined metrics exhibit strong alignment with the LLM's compr
    
[^417]: 剪枝能否提升推理能力？从能力对齐的视角重新审视长思维链压缩以实现更优推理

    Can Pruning Improve Reasoning? Revisiting Long-CoT Compression with Capability in Mind for Better Reasoning

    [https://arxiv.org/abs/2505.14582](https://arxiv.org/abs/2505.14582)

    该论文提出基于自验证逻辑图的“先结构化后评分”剪枝框架 Prune-on-Logic，通过区分“可预测但必不可少的核心推导”与“高熵但缺乏演绎价值的自我检查”，在压缩长思维链的同时提升小型语言模型的推理准确性与效率。

    

    长思维链推理提升了大型语言模型的准确性，但其冗长且自我反思的风格阻碍了向小型语言模型（SLM）的有效蒸馏。我们通过能力对齐的视角重新审视长思维链压缩，并提出问题：剪枝能否提升推理能力？与将可预测性等同于冗余的扁平压缩方法不同，我们证明核心推导虽然可预测但不可或缺，而自我检查和过渡线索虽具有高熵值却几乎没有演绎价值。我们提出了 Prune-on-Logic——一个基于自验证逻辑图的“先结构化后评分”框架，及其话语对齐的扩展版本 Prune-on-Logic+，用于消除自我怀疑的触发因素。在整条链条、核心推理和验证环节上，全验证剪枝在各个领域和规模上都持续提升准确性与效率。Prune-on-Logic+ 的表现超越了未剪枝的 SFT 和现有的压缩基线方法……

    arXiv:2505.14582v4 Announce Type: replace  Abstract: Long chain-of-thought (Long-CoT) reasoning improves accuracy in LLMs, yet its verbose, self-reflective style hinders effective distillation into small language models (SLMs). We revisit Long-CoT compression through capability alignment and ask: \emph{Can pruning improve reasoning?} Unlike flat compression methods that equate predictability with redundancy, we show that core derivations are predictable yet essential, whereas self-checks and transition cues carry high entropy with little deductive value. We propose \textbf{Prune-on-Logic}, a structure-before-scoring framework over self-verified logic graphs, and its discourse-aligned extension \textbf{Prune-on-Logic+} to eliminate self-doubt triggers. Across entire chains, core reasoning, and verification, all-verification pruning consistently improves accuracy and efficiency across domains and scales. Prune-on-Logic+ outperforms unpruned SFT and prior compression baselines while stren
    
[^418]: 基于视觉-语言基础模型的联邦学习：理论分析与和一种新方法

    Federated Learning from Vision-Language Foundation Models: Theoretical Analysis and Method

    [https://arxiv.org/abs/2409.19610](https://arxiv.org/abs/2409.19610)

    该论文首次基于特征学习理论构建了针对基于提示的联邦学习的理论分析框架，揭示了信号学习与噪声记忆的演化机制，并通过任务相关与任务无关系数的比率评估模型性能。

    

    将预训练的视觉-语言基础模型（如CLIP）集成到联邦学习中，因其在多样化任务上提升泛化能力而受到了广泛关注。通常，视觉-语言模型的联邦学习采用提示学习来降低通信和计算成本，即基于提示的联邦学习。然而，目前针对基于提示的联邦学习性能的理论分析仍然十分有限。在本工作中，我们通过特征学习理论构建了一个针对基于提示的联邦学习的理论分析框架。具体而言，我们监测了基于提示的联邦学习中信号学习与噪声记忆的演化过程，证明了模型性能可以通过任务相关系数与任务无关系数的比率来评估。此外，我们将投资组合优化中的收益与风险概念，与任务相关项和任务无关项进行了类比……

    arXiv:2409.19610v2 Announce Type: replace-cross  Abstract: Integrating pretrained vision-language foundation models like CLIP into federated learning has attracted significant attention for enhancing generalization across diverse tasks. Typically, federated learning of vision-language models employs prompt learning to reduce communication and computational costs, i.e., prompt-based federated learning. However, there is limited theoretical analysis to understand the performance of prompt-based federated learning. In this work, we construct a theoretical analysis framework for prompt-based federated learning via feature learning theory. Specifically, we monitor the evolution of signal learning and noise memorization in prompt-based federated learning, demonstrating that performance can be assessed by the ratio of task-relevant to task-irrelevant coefficients. Furthermore, we draw an analogy between income and risk in portfolio optimization and the task-relevant and task-irrelevant terms 
    
[^419]: 大型语言模型：一项调查

    Large Language Models: A Survey

    [https://arxiv.org/abs/2402.06196](https://arxiv.org/abs/2402.06196)

    大型语言模型（LLMs）吸引了很多关注，因为它们在自然语言任务上的强大表现。该研究领域发展迅速，包括了各种著名的LLMs、构建和增强LLMs的技术、以及流行的LLM数据集和评估指标。

    

    大型语言模型（LLMs）由于其在各种自然语言任务上的出色表现而受到了很多关注，自2022年11月ChatGPT发布以来。LLMs通过在大量文本数据上训练模型的数十亿参数来获得广泛的通用语言理解和生成能力，这符合缩放定律的预测。LLMs的研究领域尽管非常新，但在许多不同方面正在快速发展。在本文中，我们回顾了一些最著名的LLMs，包括三个流行的LLM系列（GPT、LLaMA、PaLM），并讨论了它们的特点、贡献和限制。我们还概述了构建和增强LLMs的技术。然后，我们调查了为LLM训练、微调和评估准备的流行数据集，审查了广泛使用的LLM评估指标，并比较了几个流行LLM在一组代表性基准上的性能。

    Large Language Models (LLMs) have drawn a lot of attention due to their strong performance on a wide range of natural language tasks, since the release of ChatGPT in November 2022. LLMs' ability of general-purpose language understanding and generation is acquired by training billions of model's parameters on massive amounts of text data, as predicted by scaling laws \cite{kaplan2020scaling,hoffmann2022training}. The research area of LLMs, while very recent, is evolving rapidly in many different ways. In this paper, we review some of the most prominent LLMs, including three popular LLM families (GPT, LLaMA, PaLM), and discuss their characteristics, contributions and limitations. We also give an overview of techniques developed to build, and augment LLMs. We then survey popular datasets prepared for LLM training, fine-tuning, and evaluation, review widely used LLM evaluation metrics, and compare the performance of several popular LLMs on a set of representative benchmarks. Finally, we co
    

