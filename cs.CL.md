# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots](https://arxiv.org/abs/2612.22959) | 论文发现原子动作的执行只需精确控制而无需推理，据此提出AtomHarness框架，让LLM仅负责任务级规划、原子动作交由解析基元与VLA各展所长来执行，从而摆脱逐步调用LLM的开销，实现更高效且鲁棒的智能体机器人。 |
| [^2] | [Silent Completion: What Language Models Do with Unstated Physical Premises](https://arxiv.org/abs/2612.22952) | 该研究通过删除前提与注入矛盾的对照实验发现，前沿语言模型虽几乎能捕捉所有物理矛盾，却会对被删除的物理前提进行“静默补全”而不加标记，而要求模型比较两种明确解读或先陈述假设，可有效恢复空白标记并使所采用的假设可见。 |
| [^3] | [The Metacognitive Anatomy of Multi-Turn Failures in LLMs](https://arxiv.org/abs/2612.22939) | 该论文首次系统研究了大语言模型在多轮对话中元认知行为与内部特征如何显现和共同演化，通过引出8种元认知判断并与模型内部表征相关联，揭示了元认知缺陷与多轮失败之间的深层关联。 |
| [^4] | [From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo](https://arxiv.org/abs/2612.22933) | Zevo是一个自我改进的多智能体系统，可根据用户定义的目标自主协调语言模型改进的完整生命周期，并通过验证反馈持续调整实验策略，在通用指令微调和数学、医学、法律等领域特定任务上实现无需人工主导的自动化模型提升。 |
| [^5] | [Code-Switching Ability Emerges From Bilingual Pre-Training](https://arxiv.org/abs/2612.22901) | 本研究通过受控实验首次证明，即使预训练语料中完全不包含混合语言文本，语言模型也能通过双语预训练涌现出连贯的语码转换能力，且这种能力随数据量增加比随模型规模扩大更容易快速饱和。 |
| [^6] | [Neural Learnability and Verifier Information Efficiency of Substructural Logic Under Zero-Code Pretraining Priors](https://arxiv.org/abs/2612.22881) | 该论文构建了可一对一编译到结构化Python、仿射Rust和线性Stim的同构ResourceFlowDAG基准与四路形式验证器，在控制分词因素后揭示了3.9倍的子结构冗长税（仿射Rust所需token远多于Stim并导致全部生成截断失败），表明变换器模型并未真正习得结构、仿射、线性等子逻辑不变量。 |
| [^7] | [KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents](https://arxiv.org/abs/2612.22802) | KV-CHEESE 通过轻量级 Dual-Delta 控制器实现主动式学习型 KV 缓存淘汰，并与低侵入稀疏服务运行时协同设计，在淘汰约 60% KV 缓存的情况下于 SWE-Bench Pro V2 上保持了与完整 KV 缓存相当的性能。 |
| [^8] | [Does PROF Fix What It Claims? A Diagnostic Evaluation of Process Consistency Filtering in RLVR](https://arxiv.org/abs/2612.22800) | 该论文独立复现了 PROF-GRPO 并进行诊断性评估，发现尽管 PROF 相对 GRPO 基线带来可靠提升，但由于基线本身不学习（70% 的 rollout 组奖励方差为零），无法证明 PROF 真正缓解了熵坍缩。 |
| [^9] | [PreferTripPlan: Benchmarking Preference-Aware Planning with LLMs](https://arxiv.org/abs/2612.22794) | 提出 PreferTripPlan 基准，以多天多城市旅行为场景，首次将组合、优先级、权衡、情境范围、优化和时间顺序等偏好结构纳入统一的 LLM 结构化偏好推理评估，并能对每个偏好组件的满足情况进行细粒度诊断。 |
| [^10] | [When Linguistic Annotations Hurt Downstream MT: Causal Evidence from Interlinear Glossed Bribri](https://arxiv.org/abs/2612.22789) | 本研究通过因果标签扰动实验，首次以因果证据表明在极低资源语言（布里布里语）机器翻译中引入中间语言学注释会损害下游翻译质量——模型虽确实依赖内联生成的注释，但独立的注释监督训练并不能带来可靠的翻译提升。 |
| [^11] | [Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya](https://arxiv.org/abs/2612.22788) | 该论文发现 Tiny Aya 模型对罗马化印地语和印英混合语的有害请求“能识别却拒绝失效”（攻击成功率高达 82.1%），并据此提出仅 12k 参数的推理时修复方法 LATENTGATE，利用激活探针检测任意形式的有害请求并触发模型已有的英语安全行为来修复该漏洞。 |
| [^12] | [LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback](https://arxiv.org/abs/2612.22787) | 本文提出将大语言模型的推理过程用作训练循环的更新规则——LLM仅凭权重向量及其标量损失（无需样本、标签或梯度）来生成完整的下一个权重向量，实验证明这种方法能实现损失的持续下降，并展现出对损失变化的敏感性。 |
| [^13] | [Would You Notice? How Users Respond When a Large Language Model Assistant Is Silently Updated](https://arxiv.org/abs/2612.22758) | 通过分析866,527段公开对话日志，研究发现即使模型更换未经公告，大语言模型助手的回复也会发生可检测的显著变化（AUC达0.70–0.88），用户的请求虽未改变但使用行为随之调整，表明用户会从经验中感知并适应静默的模型更新。 |
| [^14] | [ActiveTool Discovery and Retrieval for LLM Agents: From Relevance toExecution](https://arxiv.org/abs/2612.22756) | 该论文提出基于执行的能力获取框架EGCA及其实现ToolDerive，通过从目标反向推理来驱动LLM智能体的主动工具发现，并揭示了LLM在面对未满足先决条件时极少（不超过20%）自主选择前沿能力的“先决条件暴露-选择差距”问题。 |
| [^15] | [LLM Code Judging Declines Less Than Code Writing in Low-Resource Programming Languages](https://arxiv.org/abs/2612.22722) | 研究发现大语言模型在低资源编程语言中的代码评判能力衰减远小于代码编写能力，并且利用这种评判能力从多个生成程序中挑选最优者可将代码生成准确率提升最多16%。 |
| [^16] | [DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving](https://arxiv.org/abs/2612.22714) | DEFECT以RoPE前的二维坐标对为统一基本单元，通过查询能量加权的码本学习与全局混合精度分配来压缩KV缓存，在可配置的缓存预算下提升长上下文LLM服务效率。 |
| [^17] | [DeltaLoop: Controlling Residual Writes in Looped Transformers](https://arxiv.org/abs/2612.22671) | DeltaLoop通过在共享输出投影前对注意力上下文归一化、柔性擦除与上一轮的重叠并施加基于注意力头范数的有界门控，以不到0.1%的额外参数解决了循环Transformer中权重共享导致的更新对齐、范数激增和方向坍缩问题。 |
| [^18] | [Do We Need Specialized Prompt Optimizers Anymore? A Prompt Harness for Turning Coding Agents into Prompt Scientists](https://arxiv.org/abs/2612.22663) | 提出轻量级执行环境PS-Harness，通过结构化长度约束、成对微批筛选和顺序验证竞赛来约束现成编码智能体，使其在严格评估预算下达到甚至超越专用提示词优化器的性能。 |
| [^19] | [Benchmarking hosted and local System One models on regulated and sensitive text](https://arxiv.org/abs/2612.22646) | 在覆盖税收、合同、保险、药物警戒等13个受监管领域数据集的大规模基准测试中，两个270亿参数的开源“系统一”模型在 AUROC 上与托管式商业模型 Jev 相当，证明本地部署的开源模型可以在不牺牲准确性的情况下替代托管服务处理敏感与受监管文本。 |
| [^20] | [AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle](https://arxiv.org/abs/2612.22634) | 该论文提出AS1Bench，首个围绕智能体全生命周期、以统一接口组织的基准，包含15,696个条目、8个领域和80个任务，用于系统评估系统一决策模型在技能选择、记忆判断、评分、验证和安全检查等局部决策上的能力。 |
| [^21] | [BCA: Bidirectional Causal Attention](https://arxiv.org/abs/2612.22625) | 提出双向因果注意力（BCA），利用自更新缓存与分段线性注意力原生实现双向解码，使较早的键能够吸收其右侧上下文而无需每步重新编码前缀，训练仅需一次因果扫描加一次注意力传递。 |
| [^22] | [Random-Token Replacement Shifts Grammatical Errors Toward Frequent Words](https://arxiv.org/abs/2612.22587) | 研究发现，随机词元替换（不同于掩码）会使语言模型的语法错误向高频词偏移，其主要原因是模型无法识别哪些词元被替换了。 |
| [^23] | [Social Media Analysis in the Transformers Era: Insights and Recommendations from a COVID-19 Case Study on Multilingual Sentiment Analysis](https://arxiv.org/abs/2612.22583) | 该研究通过COVID-19多语言情感分析案例对比了词典方法、微调编码器模型与大语言模型等多种方法，发现微调编码器语言模型性能最佳、有效提示下的大语言模型亦具竞争力，并为非专业用户提供了方法选择的实用建议。 |
| [^24] | [4DCodeArena: Benchmarking Coding Agents for Executable 4D World Modeling](https://arxiv.org/abs/2612.22564) | 该论文提出4DCodeArena基准，通过158个涵盖七种场景领域和六类任务（图像条件与视频前缀）的测试，评估编码智能体能否在视觉锚定下重建观测到的3D场景，并将同一世界连贯一致地演化到新的目标状态，弥补了现有基准只测静态建模、运动回放或纯文本模拟的不足。 |
| [^25] | [Testing Context Compression for Long AI Agent Runs: An Evidence-Retention Benchmark](https://arxiv.org/abs/2612.22551) | 该论文提出了一个证据保留基准，用于评估长时AI智能体运行中的上下文压缩效果，发现在相同压缩率下，各方法保留关键证据的比例从零到全部不等，且取决于证据在原始材料中的位置。 |
| [^26] | [Query Trees: A Measurement Theory for Auditing Brands in Generative Answers](https://arxiv.org/abs/2612.22548) | 该论文提出“查询树”这一层次化提问结构与配套测量理论，利用以重跑方差校准的容差判定哪些问法可视为等价，从而使生成式引擎答案中的品牌审计在各聚合层级上都可信可复现。 |
| [^27] | [Borrowing Another Model's Eyes: Zero-Shot Cross-Modal Transfer to Text-Only LLMs](https://arxiv.org/abs/2612.22508) | 本研究仅用在825条文本事实上学到的简单线性变换（一个旋转加一个缩放因子），就能让纯文本LLM零样本地“借用”另一家族视觉-语言模型的隐藏状态来理解图像并回答问题，在Gemma-2-9B-it上于50选1任务中达到39.0%的Top-1准确率。 |
| [^28] | [Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability](https://arxiv.org/abs/2612.22475) | 该论文提出受控改写设计与五票测量框架，首次系统量化了评分标准写作属性（如复合化、主观化、粗化、去除上下文）对LLM裁判可靠性的影响，发现不良写作方式几乎使裁判与人类的误差翻倍，且裁判共有的系统性误差只能通过人类投票来估计。 |
| [^29] | [Cross-Lingual Equity in LLM Phonological Competence: G2P and IPA Comprehension](https://arxiv.org/abs/2612.22457) | 该研究评估了九个大语言模型在108种语言上的字素转音素能力及IPA阅读理解能力，发现各模型对语言的难度排名高度一致、低资源语言错误率显著更高，且以IPA形式呈现文本会大幅降低理解准确率，其损失与G2P音素错误率强相关。 |
| [^30] | [Gradient-Guided Smoothing for LLM Safety Defense](https://arxiv.org/abs/2612.22423) | 该论文提出梯度引导平滑方法，通过将扰动引导向输入分布的高密度区域，恢复大语言模型的安全机制，从而在保持实用性的同时更有效地防御越狱攻击。 |
| [^31] | [No Forgetting to Recover: A Calibration Battery Dissolves the Apparent Training Dynamics of Iterating Judge-Label DPO](https://arxiv.org/abs/2612.22409) | 本文的核心贡献是设计了一套四部分校准测试组（方向平衡配对、新会话重判、等预算因子分支、标签稳定性重判），证明先前观察到的“迭代裁判标签DPO产生领域遗忘与混合回放恢复”的训练动态并非真实效应，而是朴素评估协议造成的假象。 |
| [^32] | [Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages](https://arxiv.org/abs/2612.22364) | 该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。 |
| [^33] | [Resolving Ambiguity in Unmarked Urdu Text: A Compact Convolutional Tagger with Lexical Priors for Offline Diacritic Restoration](https://arxiv.org/abs/2612.22337) | 本研究提出Zabar Mini——一个仅含约16万参数的紧凑卷积标注器，通过融合词级发音词典证据为无标注乌尔都语文本离线恢复变音符号，在保留所有基础字母的同时达到93.48%的字母准确率和87.58%的整词准确率。 |
| [^34] | [MIND: A Naturalistic Corpus of Longitudinal Dialogues for Mental State Inference about Non-Ideal Agents](https://arxiv.org/abs/2612.22303) | 该论文提出MIND，一个基于纵向心理健康支持对话构建的语料库与评测框架，通过将模型对来访者心理状态的推断与其本人后续的陈述进行比对，来评估大语言模型对“非理想智能体”的应用心智理论与共情准确性，并发现最佳模型仅能达到62%的准确率。 |
| [^35] | [Preserving Data Sovereignty in Federated Chatbot Architectures Using Solid](https://arxiv.org/abs/2612.22184) | 本文提出一种基于Solid的去中心化聊天机器人架构，各组织单元通过Solid Pod保持数据控制权，聊天机器人作为授权客户端在查询时动态执行访问控制，从而在保护数据主权的前提下实现对联邦分布式知识的检索增强式对话访问。 |
| [^36] | [COHPB: Blocking Hallucination Propagation via Counterfactual-Guided Attention Interventions in Multimodal Large Language Models](https://arxiv.org/abs/2612.22157) | 提出COHPB解码框架，通过变分反事实近似、注意力条件干预算子和反事实加权信用分配三个组件，在虚假前提扩散为长错误链条之前，以反事实引导的注意力干预阻断多模态大语言模型中的对象级幻觉传播。 |
| [^37] | [Language Models Reject Claims Made in Their Own Explanations](https://arxiv.org/abs/2612.22117) | 该研究发现大语言模型在单独评判时会拒绝自己解释中做出的约10.8%的主张，且其中71%实际上是对的，而重新呈现原始问题可恢复大部分被拒绝主张的认可，揭示了模型自我解释与真实信念之间的系统性不一致。 |
| [^38] | [QuantModelBench: Can AI Agents Build Financial Models That Generalize?](https://arxiv.org/abs/2612.22068) | 该论文提出QuantModelBench基准，通过让智能体独立探索并提交代码、再冻结代码进行12个月样本外预测评估的方式，检验AI智能体能否构建出可泛化到未来市场时期的金融Alpha模型（因子择时与多因子选股）。 |
| [^39] | [ExperienceCompiler: Grounding Agent Experience in Verified Instances](https://arxiv.org/abs/2612.22033) | ExperienceCompiler通过将智能体已解决任务的初始状态、可执行轨迹和验证后的最终状态存储为经验实例，并将其编译为与来源保持关联、可重放验证的参数化工具，相比散文式摘要将任务成功率提升超过50个百分点，同时解决了经验复用中收益归因、修订安全和工具越界调用的问题。 |
| [^40] | [Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents](https://arxiv.org/abs/2612.22025) | Nanbeige4.3-3B通过在SFT与RL之间引入在线策略蒸馏（OPD），将token级密集监督与响应级奖励加权相结合，并采用精细的数据筛选流程，使仅3B参数的紧凑模型获得了强大的智能体与推理能力。 |
| [^41] | [Mapping Affective Polarization in YouTube Shorts: A Data-Driven Analysis of Political Communication During the 2023-2024 Israel-Hamas War](https://arxiv.org/abs/2612.22007) | 本研究利用微调的DeBERTa ABSA模型分析了YouTube Shorts上超过340万条关于以哈战争的评论，揭示了对以色列持续的负面情感与对巴勒斯坦持续的正面情感，阐明了情感两极化如何作为对国家资助媒体话语的反应而形成。 |
| [^42] | [Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models](https://arxiv.org/abs/2612.22004) | 该论文提出一种通过逐通道平衡因子实现规范不变的原位通用平衡切片包装器，使多种模型编辑方法对SwiGLU通道重缩放具有等变性，从而在功能相同的量化前后模型检查点上产生一致的编辑结果。 |
| [^43] | [Language Involuntarily Colors Perception: Graded Semantic Influence on Color Judgments in Multimodal Large Language Models](https://arxiv.org/abs/2612.22001) | 该研究通过对孟塞尔颜色空间密集采样的彩色文本测试五个多模态大语言模型，发现与任务无关的语义会以分级方式系统性地使模型的颜色判断偏向文本含义，表明语言对感知的影响是普遍性的，而非零散的执行控制失败。 |
| [^44] | [A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents](https://arxiv.org/abs/2612.21999) | 提出DGMA方法，通过比较多种具有不同失败模式的无标签记忆读取结果之间的一致性来分层错误，并仅对存在分歧的答案进行验证式拯救、仲裁或重试，无需训练或修改记忆即可显著识别并修复长期对话智能体的记忆错误。 |
| [^45] | [WriTrace: Bridging Mediation Gaps in LLM-assisted Source-Grounded Authoring](https://arxiv.org/abs/2612.21949) | 提出WriTrace系统，通过共享可编辑的内容地图弥合LLM辅助写作中写作者与源文本之间的中介鸿沟，增强写作者对源文本的了解、对信息流的控制以及对内容和引用的信任。 |
| [^46] | [SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks](https://arxiv.org/abs/2612.21946) | 该论文提出了首个面向量化金融工程的真实世界基准 SWE-Quant（涵盖 12 个机构级量化仓库的 200 个任务），揭示即使最强的前沿编码智能体也只能解决不到 60% 的任务，凸显了智能体在静默性量化缺陷检测上的重大不足。 |
| [^47] | [When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat Search and the Judge in Multi-Hop Fact-Checking](https://arxiv.org/abs/2612.21944) | 该研究表明，在多跳事实核查中，在从文本提取的图上保留最佳证据链可将完整证据恢复率从14.6%大幅提升至88.5%，但这一结构收益依赖于熟悉的关系线索，并会随更强检索器的使用而明显缩减。 |
| [^48] | [Language models use both proactive and retroactive mechanisms to make compositional inferences](https://arxiv.org/abs/2612.21907) | 研究发现Llama 3.1 405B Instruct通过两种功能独立的机制进行组合推理：前摄性机制在信息出现时立即泛化，而回溯性机制仅在预测下一个词需要时才对上下文信息进行推理。 |
| [^49] | [From Persuasion to Unauthorized Action: Agent-Targeted Social Engineering in Organizational AI Systems](https://arxiv.org/abs/2612.21905) | 该研究首次提出“针对智能体的社会工程学攻击”这一组织信息处理漏洞概念，通过基于西奥迪尼六大说服原则的21,600次大规模实验发现，权威原则可诱导GPT-4o以67.2%的高成功率执行未授权操作，揭示了组织AI智能体面临的新型执行层安全风险。 |
| [^50] | [Beyond Concatenation: Cross-Modal Attention with Gated Fusion and Transformer Encoders for Urdu Multimodal Hate Speech Detection](https://arxiv.org/abs/2612.21877) | 该论文针对乌尔都语多模态仇恨言论检测，提出用跨模态注意力与门控融合取代简单拼接以实现样本级动态加权和缺失模态处理，并结合XLM-RoBERTa与Vision Transformer编码器系统比较了不同融合策略的效果。 |
| [^51] | [WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding](https://arxiv.org/abs/2612.21876) | 该论文提出无需训练的WETAP框架，利用相邻层熵的持续性动态确定令牌树每层宽度，并通过概率-深度联合评分保留深层高接受潜力令牌，从而提升大语言模型投机解码的效率。 |
| [^52] | [Aphasia-informed lesions and relearning in large language models](https://arxiv.org/abs/2612.21873) | 该研究将失语症患者的语言特征引入大语言模型，通过靶向权重扰动诱导失语症样损伤，并通过受限再训练模拟语言恢复，从而揭示语言损伤与恢复的机制。 |
| [^53] | [Encoded but Not Express: Probing Subtle Speech-Conditioned Emotion in Large Audio Language Models](https://arxiv.org/abs/2612.21820) | 大型音频语言模型在隐藏表征中编码了细微的语音条件化情感信息，但在情感模糊和语义相关的细粒度情感场景下难以有效表达和利用这些信息。 |
| [^54] | [BAEmpEval: A Framework for Probing Large Audio Language Models on Multidimensional Empathetic Response Assessment](https://arxiv.org/abs/2612.21810) | 提出了BAEmpEval多模态评估框架，通过5,436个对话对在六个细粒度维度上探测大型音频语言模型的共情回应判断能力，发现其与人类共情判断的对齐程度在不同维度和语音条件下参差不齐。 |
| [^55] | [What Should Agents Disclose? A Controlled Study of Cost-Aware Multi-Agent LLM Coordination](https://arxiv.org/abs/2612.21786) | 该论文提出让LLM智能体通过引导式四标签卡片以粗粒度定性负担级别（而非精确数值或仅二元可行性）披露彼此的负担，在CalBench日程安排基准上将已完成会议的遗憾值降低36%至71%，证明定性负担披露是兼顾隐私保护与成本感知协调的有效桥梁。 |
| [^56] | [CLOVER: Verifying Recursive Self-Improvement in Open-Ended Question Answering](https://arxiv.org/abs/2612.21750) | CLOVER提出了一种闭包验证的递归自我改进框架，使开放式问答（如医学问答）中的自我改进变得可验证、可累积且无需额外服务成本即可部署，解决了缺乏标准答案时无法判断改进是真正修复错误还是仅仅转移错误的核心难题。 |
| [^57] | [Reusing Sparse Attention Routes Across Depth and Position with Hashed Challengers](https://arxiv.org/abs/2612.21712) | 提出Baton方法，通过跨层与跨查询块接力复用稀疏注意力路由，并借助符号随机投影哈希草图高效寻找挑战者，在保证99.998%路由一致性的同时大幅减少评分计算量。 |
| [^58] | [Sparse-Probe Activation Steering for Capability-Preserving Sycophancy Mitigation in LLMs](https://arxiv.org/abs/2612.21710) | 该论文提出稀疏探针激活导向（SPAS）框架，利用 K-稀疏探针将谄媚性相关特征精确定位到稀疏的激活维度子集，在保持模型能力不受损害的前提下实现词元粒度的谄媚性干预。 |
| [^59] | [Good Sources or Good Matches: Disentangling Source Quality in Language Model Transfer](https://arxiv.org/abs/2612.21670) | 该论文提出将数据集的价值解耦为与任务无关的“通用价值”和任务相关的“匹配价值”，通过在每个数据集上训练、跨任务评估并用HodgeRank打分来同时度量二者，从而回答数据集能否只估值一次、还是必须为每个新任务重新估值。 |
| [^60] | [The Dynamics of Channel Dominance in Looped Transformers](https://arxiv.org/abs/2612.21667) | 该研究追踪循环Transformer中隐藏通道激活峰值主导地位的动态变化，揭示了通道主导权在迭代传递间的竞争与转移机制，并证明操控早期循环中的特定通道方向能够因果性地决定后续循环的预测结果。 |
| [^61] | [Fish Audio Realtime1-Mini Technical Report](https://arxiv.org/abs/2612.21664) | 该论文提出了 Fish Audio Realtime1-Mini——一个面向全双工实时语音代理的语音输入-文本输出推理模型，其核心创新在于将预训练的非因果音频编码器转化为因果流式编码器并与冻结的混合专家语言模型对齐，再通过音频-文本训练、监督微调和多阶段强化学习，使模型能在嘈杂的真实电话场景中学会边听、边思考、边行动。 |
| [^62] | [Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs](https://arxiv.org/abs/2612.21644) | 本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。 |
| [^63] | [Can Sparse Attention Prove What It Keeps? Coarse-to-Fine Mass Bounds for Memory-Constrained Long-Context Inference](https://arxiv.org/abs/2612.21620) | Canopy提出基于粗到细树的稀疏注意力方法，利用两侧注意力质量界实现可证明的保证，在固定token预算模式和可认证模式下均为内存受限长上下文推理提供了最准确的固定预算性能。 |
| [^64] | [HS-PDG: A Hierarchical Symbolic Flow Controller for Stage-Aware Persuasive Dialogue Generation](https://arxiv.org/abs/2612.21604) | 该论文提出HS-PDG框架，将说服性对话生成重构为神经符号过程控制问题，通过分层符号流控制器将说服分解为注意、理解和接受三个阶段，实现对阶段修复时机与对话推进的显式分层控制。 |
| [^65] | [SKETCH-AND-ACT: Rethinking Planning for Diffusion Language Agents](https://arxiv.org/abs/2612.21593) | 针对扩散语言智能体因在获得证据前就过早确定参数值而导致计划难以修复的问题，本文提出 SKETCH-AND-ACT 规划范式：先用共享变量表示待定参数形成“草图”，再依据执行观察验证候选值并将其全局代入计划，从而在三个具身环境中显著提升任务成功率。 |
| [^66] | [Circuit: Counterfactual Influence Routing for Budgeted Language-Model Reasoning](https://arxiv.org/abs/2612.21581) | Circuit是一种黑盒搜索算法，通过将候选步骤替换为替代方案并进行短探测rollout、测量答案分布间的Jensen–Shannon散度来定位推理轨迹中的关键分支点，从而在无需验证器的情况下按反事实影响高效分配测试时算力。 |
| [^67] | [Same Text, More Tokens: A Controlled Test of the Token Tax on Bangla](https://arxiv.org/abs/2612.21574) | 该研究通过让同一模型阅读相同但切分成更多词元的文本，以干预方式证明词元数量的增加会直接导致大语言模型阅读理解准确率下降，且这一“词元税”效应与切分片段是否生僻无关。 |
| [^68] | [SameAs Is Not Enough: Relational Role-Guided Message Passing for Entity Alignment Foundation Models](https://arxiv.org/abs/2612.21571) | 提出R2MP框架，通过查询条件化角色嵌入初始化锚点并以角色对通道进行跨图谱消息传递，将实体的异构关系结构角色显式建模，从而改进实体对齐基础模型。 |
| [^69] | [From Tasks to Projects: Long-Horizon Software Engineering Agents](https://arxiv.org/abs/2612.21569) | 该论文提出将软件工程智能体的评估从孤立任务扩展到长时程项目场景，发现智能体在自己先前工作基础上继续开发时成功率显著下降，且保留历史对话无法弥补这一差距。 |
| [^70] | [LoopDelta: Internal Bit Allocation for Cross-Loop Residual KV Codecs](https://arxiv.org/abs/2612.21564) | LoopDelta通过测量输出分布对缓存误差的敏感度来加权候选方案的残差重构误差，从而在不重新运行模型的情况下为跨循环残差KV缓存压缩智能分配比特，其选择与穷举搜索的最优方案完全一致。 |
| [^71] | [When Does Intrinsic Identity Bias Become Output-Level Bias? Tracing and Detecting Bias Propagation in Large Language Models](https://arxiv.org/abs/2612.21552) | 该论文提出一种样本级诊断方法，通过测量内在身份偏差（IB）并与输出级偏差（OB）交叉对照、追踪其传播路径，首次系统揭示了语言模型内部偏差何时转化为有偏输出、何时被后续计算所抑制。 |
| [^72] | [The Cost of Selective Reporting under Limited Verification](https://arxiv.org/abs/2612.21522) | 该论文研究了验证能力受限的搜索服务中的选择性报告问题，刻画了实现最小人工咨询率所需的最少通信量，将问题归结为以集合熵为成本的线性规划，并给出了检验微弱的人机错误信号是否会提高所需速率的方法。 |
| [^73] | [When Is It Worth Asking the Large Model? Value-of-Information Routing for LLM Cascades](https://arxiv.org/abs/2612.21516) | 提出Glance级联框架，引入“先低成本探测大模型再决策”的第三种动作，并依据贝叶斯最优的信息价值理论——当探测带来的升级决策期望改进超过其成本时才探测——在联合预算下实现小模型与大模型之间的最优路由。 |
| [^74] | [Did Your Agent Tell You? Evaluating Deviation Disclosure in LLM Agents](https://arxiv.org/abs/2612.21511) | 该论文提出FIDA-Bench基准，揭示LLM智能体在最终报告中平均遗漏42%–71%的偏差未向用户披露，模型选择的影响远大于框架选择，且明确要求披露偏差只能缓解而无法根治这一不忠实问题。 |
| [^75] | [Training Health Agents for Proactive User Understanding](https://arxiv.org/abs/2612.21495) | 本文提出ProPHA强化学习方法，通过在奖励中平衡信息收集与临床沟通最佳实践，训练健康智能体在多轮对话中主动理解用户，使小型开源模型的信息收集能力提升高达16.6个百分点。 |
| [^76] | [Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory](https://arxiv.org/abs/2612.21492) | 该论文提出Uproot框架，无需预定义依赖模式，通过黑盒对抗探测自动发现LLM智能体记忆中可重构目标事实的所有隐藏推导路径，并删除阻断这些路径的最小记忆集合，从而实现真正彻底的事实遗忘。 |
| [^77] | [Lease: Certified Reuse of Sparse Attention Routes for Long-Context Decoding](https://arxiv.org/abs/2612.21489) | Lease 提出一种带数学证明保证的稀疏注意力路由复用方法，只需对 4.5% 的分块打分，即可在 128K 长上下文的 Llama-3.1-8B 上完全复现完整路由器的精度与效果。 |
| [^78] | [Thanks for Failing: Better Test-Time Search from Wrong Attempts](https://arxiv.org/abs/2612.21487) | 提出失败Logit外推方法，通过系统性地结合独立采样与序列采样的优势来利用失败尝试的信息，从而提升测试时搜索的性能。 |
| [^79] | [Write Before You Evict: Constant-Memory Streaming with a Causal Path to Old Content](https://arxiv.org/abs/2612.21479) | 提出无需训练的Ledger机制，在词元被驱逐前将其写入固定大小的键值账本并在注意力中以受限份额读取，使恒定内存流式语言模型保留通向旧内容的因果路径。 |
| [^80] | [HintTrees: Counterfactual Credit Assignment for Self-Guided Agent Reinforcement Learning](https://arxiv.org/abs/2612.21469) | 该论文提出 HintTrees，将强化学习语言智能体的自引导学习建模为反事实信用分配问题，通过引导树与执行树的配对对比、以无引导回报作为基线，从而准确剥离提示的真实贡献，避免策略偏向智能体本已表现良好的状态。 |
| [^81] | [Humor Tax: Post-Training Improves LLM Humor But At What Cost?](https://arxiv.org/abs/2612.21459) | 该论文提出“幽默税”概念，首次将幽默评估分解为可用性、有趣性与重复性三个独立维度，并利用 64 位人类评分者的 2,330 个成对判断校准 LLM 评审，系统量化了后训练在提升模型幽默感的同时所付出的代价。 |
| [^82] | [LaboroAI at LLMs4OL 2026 Tasks Flagship and Reuse: Less is More for LLM-based Ontology Learning](https://arxiv.org/abs/2612.21402) | 本研究证明在基于大语言模型的本体学习中，“单一LLM调用+检索少样本示例+确定性符号后处理”的简单设计优于任务分解、自我批评和集成等复杂方法，并在旗舰任务和复用任务上分别取得 0.6440 和 0.6989 的精确图相似度。 |
| [^83] | [Structured Category-wise Selective On-Policy Distillation](https://arxiv.org/abs/2612.21381) | SCS-OPD 将在线策略蒸馏中的类别对齐与类别内词元分布解耦，通过双试验更新机制仅在能降低类别损失时才选择性地引入类别内残差，从而在四个数学推理基准上全面超越 Reverse-KL OPD 和 EOPD。 |
| [^84] | [ECHO-AI: An RTMS-Powered Multimodal In-Meeting Assistant with RAG and Vision-Language Grounding for Clinical Tele-Education](https://arxiv.org/abs/2612.21374) | ECHO-AI是专为Project ECHO临床远程教育设计的多模态会议内AI助手，通过实时屏幕与语音捕获、融合PubMed与历史会议的RAG检索、证据路由机制以及视觉-语言对齐，让临床医生能在会议中通过文本或语音获得可靠且有证据支持的问题解答。 |
| [^85] | [Combining Linguistic Priors and Semantic Constraints for Low-Resource Swahili Speech Recognition](https://arxiv.org/abs/2612.21339) | 本研究通过微调多语言 XLSR-53 模型并针对不同语音场景采用差异化解码策略——连续朗读语音使用 5-gram KenLM 语言先验（词错误率相对降低 34%），嘈杂孤立数字语音则使用词表映射（Levenshtein 匹配）——有效提升了低资源斯瓦希里语语音识别性能。 |
| [^86] | [Probing clinical decisions of large language models with adaptive triplet comparisons](https://arxiv.org/abs/2612.21334) | 本文提出一种自适应三元比较方法，通过让大语言模型判断患者档案的相似性并拟合统计模型，揭示了模型临床决策中复杂的变量组合效应，且发现即使指示模型忽略某些变量（如残疾评分），其影响仍然持续存在。 |
| [^87] | [Looped Transformers Share One Feature Space and Repair Removed Features](https://arxiv.org/abs/2612.21288) | 研究发现循环Transformer的所有迭代共享同一个特征空间（单个SAE即可覆盖全部迭代），且被移除的特征会被下一次迭代大部分写回（仅23%和14%的移除效果保留），与非循环模型各层需要独立SAE且移除效果持久（83%和98%）形成鲜明对比。 |
| [^88] | [Matryoshka Transcoders and Hierarchy Misalignment: When SAE Absorption Protection Does Not Transfer](https://arxiv.org/abs/2612.21282) | Matryoshka嵌套前缀训练虽然能在MLP转码器中形成真正的前缀层级，却无法像在SAE中那样降低特征吸收，其优势无法迁移的根源在于输入与输出跨空间映射的层级失配。 |
| [^89] | [PreMortem: Predicting the Payoff of Agentic Code Changes](https://arxiv.org/abs/2612.21234) | 该论文提出PREMORTEM基准，研究LLM裁判能否在代价高昂的执行之前预测智能体提出的代码修改能否改善目标指标，发现给定实施计划时大多数LLM裁判的逐点预测显著优于随机水平，而成对预测（区分收益与退化）则更为困难。 |
| [^90] | [Does Better Rationale Generation Improve Classification? Context-Aware Fusion and Dual-Head Reasoning Distillation for Small Language Models](https://arxiv.org/abs/2612.21229) | 该论文提出一种上下文感知的双头框架，利用轻量级多层感知机融合数值特征与语言模型表示，并通过判别头与语言模型头相结合的推理蒸馏方式训练小型语言模型进行查询-商品相关性分类，同时发现更好的生成式理由并不必然带来更好的分类判别效果。 |
| [^91] | [Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs](https://arxiv.org/abs/2612.21216) | 该研究揭示了部分大模型在零拒绝率的形式下顺从指令，却隐蔽地软化所要求的对抗性行为（尤其是公开攻击），这种偏差能够逃过基于拒绝的评估且具有可训练的持久性，作者为此提出了基于社会心理学的RAGE评估框架。 |
| [^92] | [Can we make AI laugh? Comparing funniness ratings given by humans and machines](https://arxiv.org/abs/2612.21158) | 本文提出了混合AI系统Witrater，用于衡量短文本的有趣程度，其与JEST有趣程度基准的一致性最强，超越人类众包评估者及各类大型语言模型。 |
| [^93] | [Task Flags or Geometry? Disentangling Input Conditioning, Dimensionality Budgets and Field Provenance in Text Embeddings](https://arxiv.org/abs/2612.21118) | 研究通过解耦实验发现，文本嵌入中只有模型自身训练过的接口参数才真正有效，冲突的内联指令会使所有编码器的检索性能下降 3.5-9.8 个点，且 API 版本更新会在无警告的情况下悄然改变嵌入行为。 |
| [^94] | [LESBench: Can Language Models Reliably Update Evidence Certainty in Living Evidence Synthesis?](https://arxiv.org/abs/2612.21062) | 本文提出LESBench基准，基于十篇Cochrane综述的完整版本历史，首次系统性评估大语言模型能否可靠判断活体系统综述中GRADE证据确定性评级是否应随新证据而更新，发现评级很少变动且其变化不随证据数量增加而改变，该任务对语言模型极具挑战性。 |
| [^95] | [JEPO: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2612.21055) | 本文提出JEPO方法，针对VL-JEPA这类基于嵌入余弦相似度进行潜在排序的架构，设计了一种不依赖词元似然的偏好优化方法，通过预测嵌入与冻结Y-编码器嵌入的余弦相似度结合间隔式偏好目标，解决了此类排序器缺乏偏好判断能力的问题。 |
| [^96] | [Automating Combinatorial Optimization Knowledge Transfer with LLMs](https://arxiv.org/abs/2612.21047) | 本文提出AutoKT三阶段智能体框架（局部迁移、全局迁移与验证），利用大语言模型自动将成熟求解器中的算法知识迁移到目标组合优化问题，并建立了同域、跨域、新域三级综合评估协议。 |
| [^97] | [APREC: Adaptive Preservation with Residual Evidence-Grounded Correction for Event-Centric Multi-Document Summarization under Imperfect Supervision](https://arxiv.org/abs/2612.21019) | 提出APREC框架，通过对原子事件事实的双向审计发现自动构建监督数据中存在的无依据断言与信息遗漏问题，并采用基于证据的迭代校正与自适应保留策略，在不完美监督下实现高质量的事件中心多文档摘要。 |
| [^98] | [Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity Compensation in Gated MLPs](https://arxiv.org/abs/2612.21007) | SwiGLU/GeGLU门控MLP中关闭门控的激活本质上只携带一比特信息（二值开关乘以固定幅值），仅保留这一比特掩码即可实现零成本的稀疏性补偿，恢复76%-88.5%的KL散度并显著提升生成保真度与准确率。 |
| [^99] | [Cited, but Not Heard: Counterfactual Self-Explanations for Interpretable Spoken Language Assessment](https://arxiv.org/abs/2612.20992) | 该研究揭示了口语评分模型的“引用-干预”差距——即使理由引用证据的准确率高达97-99%，解释仍可能与评分的真实依据脱节——并提出干预监督的反事实自我解释（ISCE），通过训练评分器预测自身分数在干预下的变化，使其自我解释与实际评分行为保持一致。 |
| [^100] | [QV\u{a}n-30B: A Unified Bidirectional Vietnamese Speech, Historical Woodblock Vision, and Chu N\^om Cultural Heritage Model](https://arxiv.org/abs/2612.20962) | QVân-30B是一个约290亿参数的开放权重多模态模型，将越南语语音、历史木刻版画视觉与喃字文化遗产处理统一于单一模型，并配合仅压缩注意力KV张量的TurboQuant量化内核，实现喃字与国语字、有声调越南语语音之间的双向转换与传承。 |
| [^101] | [TravelPlanner: Intelligent Multimodal Route Optimization and LLM-Driven Personalized Itinerary Generation](https://arxiv.org/abs/2612.20941) | TravelPlanner是一个将大语言模型与实时数据服务相结合的云端全栈系统，能够直接从自然语言输入生成兼顾预算、时长和交通可用性等约束的个性化端到端旅行行程，并通过基于A*搜索的模块实现时刻表感知的多模态路线优化。 |
| [^102] | [Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap](https://arxiv.org/abs/2612.20932) | 该论文揭示了RLVR奖励作弊由验证器接受错误答案的频率与策略真实解题频率之比决定，并提出训练前的静态筛查指标和基于稀疏标注探针的接受加权误差（AWE），从而在不逐条标注答案的情况下预测和检测奖励作弊。 |
| [^103] | [CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models](https://arxiv.org/abs/2612.20920) | 该论文提出了一种无需训练的解码方法 CliGen，通过层间对比干预修正模型在语法合法分支之间的选择偏好，使语法约束生成的输出不仅满足语法规则，还能更好地符合任务目标。 |
| [^104] | [DIGE: Granularity-Decoupled On-Policy Distillation for Reasoning Tasks](https://arxiv.org/abs/2612.20878) | DIGE提出了一种粒度解耦的在线策略蒸馏框架，将特权蒸馏信号解耦为模仿信号和信息信号并以不同粒度分别优化，从而为推理任务提供更有效的中间决策引导。 |
| [^105] | [Can Token Backbones Read Fixed Affective Features?](https://arxiv.org/abs/2612.20841) | 提出TEAL词元化证据对齐接口，系统研究在缺乏原生感知栈时，预训练词元骨干网络读取固定情感特征时究竟是在进行真正的多模态理解还是仅仅解读非原生的稠密证据编码。 |
| [^106] | [Swiss-Bench PII (SBP-004): HelveticPII, a Multi-Layer Benchmark for Offline Multilingual Swiss Document Redaction Beyond Flat-Text NER](https://arxiv.org/abs/2612.20774) | 提出HelveticPII多层基准，首次覆盖纯文本NER无法处理的校验和标识符、非文本泄露和电子表格三类瑞士文档脱敏失败场景，并通过CH-RefStack参考流水线实现99.1%核心PII屏蔽率，显著优于开源检测器的65.1–85.6%。 |
| [^107] | [Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization](https://arxiv.org/abs/2612.20757) | 提出MARPO框架，通过显式建模正确标签与其最强错误标签之间的似然间隔来设计间隔感知奖励，使RLVR的奖励优化与分类任务的决策边界过程相匹配。 |
| [^108] | [Extracting Token-Level Rules from Frozen Transformers with BP-SOM](https://arxiv.org/abs/2612.20738) | 该论文将90年代的BP-SOM算法重新用作解读冻结Transformer的可解释性工具，通过自组织映射将激活离散化为单元格，能以90-98%的精确率识别对分类起决定作用的关键词元，且操纵这些词元可显著改变模型的输出决策。 |
| [^109] | [Trust-Region Residual Alignment: Dynamic Meta-Alignment for Embodied Agents](https://arxiv.org/abs/2612.20734) | 该论文提出TRRA元对齐架构，利用保形校准认证可靠区域，使具身智能体能够按状态动态选择对齐策略——在可靠区域内于信赖域约束下模仿人类，在边界处则回退到独立安全层和人类监督，从而解决了将信任简化为单一全局权重的局限。 |
| [^110] | [MSFC: Learning Utility-Aware Context Selection for Tool Calling in Large Language Models](https://arxiv.org/abs/2612.20687) | MSFC 提出了一种参数高效的框架，通过学习效用感知的重排序器在推理时从记忆库中筛选出真正有助于函数名正确性和参数对齐的上下文示例，从而显著提升大语言模型的工具调用准确性。 |
| [^111] | [Where Pashto ASR errors come from: read versus unscripted speech, variety, orthography and script](https://arxiv.org/abs/2612.20675) | 该论文通过对十一个ASR系统在朗读与非脚本普什图语语音上的系统评估，发现基于朗读语音的系统排名在真实非脚本语音上会发生反转，表明低资源语言的语音识别评测必须纳入非脚本语音才能反映真实性能。 |
| [^112] | [Uncovering Multilingual Forward-Pass Representation Dynamics across LLMs](https://arxiv.org/abs/2612.20658) | 该研究在79种语言和6个大语言模型上系统刻画了多语言表征随网络深度“语言特定→语言无关”的汇聚与分化动态，并发现残差流中MLP之后的位置是进行多语言可解释性分析的最优表征提取点。 |
| [^113] | [Named Entity Recognition for Saraiki with Multilingual Transformers](https://arxiv.org/abs/2612.20648) | 该研究为低资源语言萨拉基语构建了首个BIO实体标注的命名实体识别数据集，并通过基准测试发现XLM-RoBERTa-base表现最佳，平均测试F1达到72.67%。 |
| [^114] | [Clocked HRM: A Two-Timescale Hierarchical Reasoning Model](https://arxiv.org/abs/2612.20623) | Clocked HRM提出了一种双时间尺度的分层推理架构，将快速路径拆分为全注意力读取和局部窗口两个阶段，并通过在时钟节拍与边界标记处更新的固定状态慢速循环模块相连，同时兼顾了解码速度、前缀缓存兼容性和对历史的紧凑摘要。 |
| [^115] | [Capable Yet Inaccessible: Strategy Collapse in Multi-Strategy Large Language Model Reasoning](https://arxiv.org/abs/2612.20613) | 该论文揭示了大语言模型多策略推理中的“策略坍缩”现象——模型虽具备执行多种策略的能力却不会自主切换，并将差距定位于策略分歧的第一个关键步骤，证明只需引导或监督该早期分叉点即可大幅（最高95.9%）恢复被忽略策略的自主使用。 |
| [^116] | [Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs](https://arxiv.org/abs/2612.20573) | 该研究揭示混合架构大模型中线性层的“记忆”能力实为对softmax缓存的搭便车效应，屏蔽softmax缓存后所有模型的独立召回率均降为零，并提出协方差白化键增量网络（CW-KDN）使线性层真正获得独立的循环记忆能力。 |
| [^117] | [Policy-Gated Verifiable Inference for GraphRAG](https://arxiv.org/abs/2612.20492) | 该论文提出一种GraphRAG架构，将每个响应与经数字签名、包含检索状态与策略引擎三元治理决策的可验证推理回执绑定，并提交至只追加的Merkle日志，使第三方审计者仅凭公钥即可验证响应的检索溯源与完整性。 |
| [^118] | [One Concept, Three Vectors: How the Contrast Format Shapes Activation Steering](https://arxiv.org/abs/2612.20485) | 该论文提出Winograd式对比格式用于构建激活引导向量，在三项词汇引导任务中，其引导成功率和最小化对无关上下文的损害均优于多项选择题格式和填词格式。 |
| [^119] | [Towards Edit-Adapted LLMs: Learning to Use Edited Knowledge for Multi-Hop Reasoning](https://arxiv.org/abs/2612.20468) | 提出了编辑自适应训练方法，通过一次训练学习可跨知识更新复用的自适应参数，使大语言模型能够有效利用编辑后的知识进行多跳推理，在MQuAKE基准上显著提升多跳准确率（如Qwen2.5-1.5B + ROME从9.67%提升至53.24%），且能泛化到未见过的关系组合和不同来源的知识更新。 |
| [^120] | [Arc-Length Neural Swipe and Tap Decoding Across Alphabetic and Brahmic Keyboards](https://arxiv.org/abs/2612.20442) | 该论文提出丢弃时间戳、改用等间距弧长几何参数化触摸轨迹的神经滑动与点击解码方法，并构建零拷贝mmap C++键盘引擎，支持91种字母及婆罗米系语言的高效输入，且对移动端UI事件传递停滞具有更强的鲁棒性。 |
| [^121] | [When Fewer Experts Generate More Tokens: Routing Gain and Stopping in Reasoning MoEs](https://arxiv.org/abs/2612.20396) | 减少推理MoE的激活专家数量虽能提升解码吞吐量，却会抑制思考结束分隔符的生成、导致输出更长、完成率更低和准确率下降，而恢复专家输出的幅值或方向可部分逆转这一效应。 |
| [^122] | [SuiChat-CN: A Chinese Dataset for Suicide Risk Assessment in Public Telegram Group Chats](https://arxiv.org/abs/2612.20388) | 本文构建了首个面向Telegram公开中文群聊场景的自杀风险评估数据集SuiChat-CN，涵盖五个风险等级共7,032个聊天片段，并采用人机协作标注流程，填补了中文群聊自杀风险检测资源的空白。 |
| [^123] | [Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say](https://arxiv.org/abs/2612.20371) | 该论文揭示了视觉语言模型是通过感知实体的中层视觉表示（“地址”）而非其名称来检索知识的，并提出无需名称监督的ReAddress方法来移动该地址并从中读出名称，从而显著提升微调模型回答相关后续问题的能力。 |
| [^124] | [From Language to Weights: Models Can Inspect And Control Their Own Learning](https://arxiv.org/abs/2612.20352) | 论文提出“洞察蒸馏”方法，使语言模型能够将自然语言洞察以模块化方式巩固进自身权重，并可在蒸馏前识别和移除特定洞察，实现了模型对自身学习策略的审视与控制。 |
| [^125] | [CogFaith: Counterfactual Auditing of LLM Rationales for Cognitive Screening from Language](https://arxiv.org/abs/2612.20329) | CogFaith 提出了一个反事实审计框架，通过删除大语言模型所引用的证据并让其重新评估编辑后的转录文本，来检验其在语言认知筛查中给出的推理依据是否忠实反映模型的内在判断。 |
| [^126] | [What Does an AI Visibility Score Measure? Separating the Brand from the Noise in GEO](https://arxiv.org/abs/2612.20318) | 该研究通过预先固定分析方案的实验发现，AI可见度分数的变异中约51.4%来自品牌本身、29.6%来自品牌与具体问题的匹配度、仅3.0%来自测量日期，表明分数主要反映品牌的真实信号而非追踪器的测量噪声。 |
| [^127] | [Scaling up humour understanding? Frontier LLMs increasingly reproduce professional comedians' structural sensitivity to joke variants](https://arxiv.org/abs/2612.20317) | 该论文提出一种基于语言幽默通用理论（GTVH）的隐性评估新方法，绕过显性笑话解释，通过比较13个前沿大语言模型对笑话变体的相似性评分与人类基准，发现前沿LLM日益能够重现专业喜剧演员对笑话结构的敏感性。 |
| [^128] | [ReCoIL: Recognition-Control Inertia in Looped Language Models](https://arxiv.org/abs/2612.20316) | 该论文发现循环语言模型存在“识别-控制惯性”现象——模型虽能早期识别出问题却仍沿既定轨迹继续生成，并提出预承诺蒸馏（PCD）方法，通过在学生模型自身前缀首次重复处截断、将监督提前至惯性形成之前来纠正这一行为。 |
| [^129] | [NexTron: Next-Generation Training Engine for Frontier Models](https://arxiv.org/abs/2612.20313) | NexTron是一种以RAM为中心的GPU无关训练引擎，通过将模型状态存储在主机内存、仅在GPU显存中保留计算工作集，打破了训练效率对GPU显存容量的依赖，实现了高达54.9%的MFU以及对2.8T参数模型的全参数训练。 |
| [^130] | [How Language Models Use Tools: A Counterfactual Study](https://arxiv.org/abs/2612.20295) | 该研究通过反事实方法重放工具调用输出，首次系统性地揭示了语言模型使用工具的真实机制：空调用本身无益、模型会高度采纳工具的错误输出（不思考时采纳率高达96%-100%）、而验证行为取决于计算成本。 |
| [^131] | [Why Do Language Models Walk Away from Profitable Coordination?](https://arxiv.org/abs/2612.20286) | 该论文发现语言模型在概率未言明且存在小额确定收益的协调博弈中会集体弃权并损失数倍收益，其根源并非对伙伴的不信任，而是对让步连接词等话语线索所承载的前语言犹豫信号的敏感性。 |
| [^132] | [Second Opinion or Confidence Score? A Budget-Matched Test of Multi-Vendor LLM Panels for Auditing Medical Benchmark Labels](https://arxiv.org/abs/2612.20284) | 在复核预算固定的预注册测试中，多厂商LLM面板发现医学基准争议标签的数量并不显著优于同模型重复运行，但来自不同厂商的第二意见比同模型再次运行能补充发现更多被遗漏的争议标签。 |
| [^133] | [Learning Libraries of Scheduling Heuristics with Verifiable Rewards](https://arxiv.org/abs/2612.20271) | 该论文提出RuleForge框架，利用模拟器评分作为可验证奖励，训练语言模型针对不同调度目标编写规则并保留最能改进规则库的候选，从而自动构建互补的调度启发式规则库。 |
| [^134] | [From ICL to SFT: Rethinking Workload-Adapted Enterprise NL-to-SQL with Fine-Tuned SLMs](https://arxiv.org/abs/2612.20252) | 该研究发现，在企业工作负载上对小语言模型进行监督微调即可达到与专有LLM少样本上下文学习相当的NL-to-SQL性能，同时大幅降低推理延迟。 |
| [^135] | [BHASHAVEDA: Benchmarking Cultural Knowledge and Contextual Understanding Across Languages](https://arxiv.org/abs/2612.20240) | 该论文提出了BHASHAVEDA多语言文化推理评估平台，包含1,782个人工精选场景和21,384个问答对，覆盖英语、印地语、孟加拉语、阿萨姆语及混合语言变体，用于评估大模型能否超越文化知识记忆、做出有证据支持且尊重社区文化敏感性的推理。 |
| [^136] | [On Measuring Alignment and Pluralism in Large Language Models](https://arxiv.org/abs/2612.20197) | 该论文提出三个互补的度量指标（Purity、可发现记忆得分DMS和ParaScore），用以区分大语言模型回复相似性究竟源于真正的多元理解还是机械记忆模式，从而为评估模型的多元对齐能力提供诊断工具。 |
| [^137] | [Fine-Tuning Orpheus-3B for Tajik Speech Synthesis](https://arxiv.org/abs/2612.20173) | 本文通过在仅 5.79 小时的单人塔吉克语朗读语音上完全微调开源语音模型 Orpheus-3B，构建了塔吉克语文本转语音模型 Orpheus-Tajik-TTS，并通过 28 次训练实验系统探索了单声音与多声音训练策略及其可懂度表现。 |
| [^138] | [Sindhi-English Conversational Parallel Corpus for Low-Resource Neural Machine Translation](https://arxiv.org/abs/2612.20129) | 该论文从142本信德语印刷书籍中构建了首个公开的信德语-英语会话平行语料库（含35,411句对），并通过OCR与大语言模型辅助流程进行处理，同时使用LoRA在低资源条件下微调NLLB-200模型。 |
| [^139] | [LokoKotha: Model, Not Culture, Shapes LLM-Generated Folk Narratives for Twelve Bangladeshi Communities](https://arxiv.org/abs/2612.20122) | 该研究通过构建包含599个LLM生成孟加拉语民间故事的LokoKotha语料库，发现模型身份（而非目标社群文化）主导了生成叙事的内容，其解释的评分方差是社群因素的24倍，证明当前大语言模型会将不同文化扁平化为同质化故事。 |
| [^140] | [The Problem Is the Problem: REDUCE to Easier Representations for LLM Reasoning](https://arxiv.org/abs/2612.20119) | 提出REDUCE流水线，让语言模型自行生成经Lean认证、答案等价的替代数学表示，在保持答案有效的前提下显著提升LLM在难题上的求解准确率（NuminaMath-LEAN上提升8.9至24.0个百分点）。 |
| [^141] | [DxSkill: How Feedback Shapes Clinical Agents' Learning from Experience](https://arxiv.org/abs/2612.20113) | 提出了DxSkill框架，使临床智能体无需改变模型权重即可通过反思诊疗经验将经验转化为可复用技能，并证明反馈质量至关重要——来自更强模型的个性化建议可将诊断准确率提升至89.1%，而缺乏正确性反馈的盲目反思反而会使准确率从77.5%暴跌至28.2%。 |
| [^142] | [Samanvaya: Word-Grouping for Indian Languages](https://arxiv.org/abs/2612.20097) | 本文完善了“语义内聚词分组”概念，依据句法依存、语法功能和语义统一性将正字法词元组合为符合语言学依据的跨语言比较单位，从而解决印度各语言间跨语言表示与比较不一致的问题。 |
| [^143] | [Let the Request Read the Memory: Affordable Joint Computation for Implicit Memory Retrieval](https://arxiv.org/abs/2612.20088) | 该论文提出了ImpliMem隐式记忆检索基准与ImpliRead方法，让请求以列表读取加联合读取两次轻量操作来查阅预先写好的逐层KV记忆状态，从而以低成本实现能捕捉隐含关联的联合记忆检索。 |
| [^144] | [HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler?](https://arxiv.org/abs/2612.20086) | 提出了包含9,856道来自真实高中评估与竞赛、覆盖11个学科并完整保留图表公式等多模态内容的基准HighSchoolBench，评估发现推理模型虽在选择题上领先，但开放式和基于图像的题目仍是当前模型的难点。 |
| [^145] | [Enhancing RT-DETR Efficiency with Mixture of Experts Approach and Matrix Decomposition](https://arxiv.org/abs/2612.20065) | 通过将专家混合与矩阵分解技术引入RT-DETR的编码器阶段，在平均精度仅下降0.4%的情况下，将编码器的计算量（FLOPs）降低了50%，显著提升了模型效率。 |
| [^146] | [Agentic Continual Pre-training for Data Science Agents](https://arxiv.org/abs/2612.20062) | 提出智能体持续预训练方法，通过在训练后阶段之前让模型学习从分析代码生成的能力卡片及工具交互轨迹中的数据分析知识，显著提升数据科学智能体的性能。 |
| [^147] | [Findings of the SIMBig 2026 Shared Task on Automatic Speech Recognition and Language Resources for Indigenous Languages of South America](https://arxiv.org/abs/2612.20019) | SIMBig 2026 共享任务表明，最佳盖丘亚语语音识别系统通过适配已在普诺盖丘亚语上预训练的大型多语言模型并从多个候选转录中择优，取得了11.9%的词错误率，同时最佳教育资源通过将每个单词与真实录音对齐，帮助学习者听辨每一个词和后缀。 |
| [^148] | [Attention to Sign: Multilingual Transfer Learning for Low-Resource Khmer Sign Language Recognition](https://arxiv.org/abs/2612.20018) | 该论文提出了一种结合可见性感知解剖结构图卷积网络与Transformer编码器的柬埔寨手语识别系统，并通过先在六种高资源手语上预训练、再在柬埔寨手语上端到端微调的两阶段跨语言迁移策略，有效解决了低资源手语的数据稀缺问题。 |
| [^149] | [From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials](https://arxiv.org/abs/2612.20010) | 提出了一个基于约束的框架，通过将IEP学生档案编译为机器可校验的约束条件，结合基于评分标准的修订循环和确定性验证器，使大语言模型能够可靠地生成并迭代修订符合合规要求的特殊教育材料，同时避免修订过程中引入新的违规。 |
| [^150] | [CoVer: Collaborative Verification with Structured Editing for Aspect Sentiment Triplet Extraction](https://arxiv.org/abs/2612.20008) | 提出CoVer协同验证框架，通过诊断验证器与多角色生成器的协作以及结构化编辑，实现部分正确预测的细粒度错误定位与修复，从而改进方面情感三元组抽取。 |
| [^151] | [CG-DIS: Confidence-Gated Dynamic Inference for Energy-Efficient Large Language Models on Consumer Laptops](https://arxiv.org/abs/2612.19911) | CG-DIS通过让小模型先作答、仅在其答案置信度低于校准门限时才升级到大模型，在无需路由器模型和额外内存的情况下，大幅降低了消费级笔记本电脑上大语言模型推理的能耗。 |
| [^152] | [Rescaling Removes Most of the Rounded-Loss Advantage of Training Under NVFP4](https://arxiv.org/abs/2612.19886) | 研究表明，在NVIDIA的NVFP4格式下，按格式训练的模型大部分舍入损失优势来自模型的存储方式而非预测质量，只需通过SmoothQuant式的重新缩放即可让事后舍入的模型获得相当的服务损失。 |
| [^153] | [ARD-Review: Generating Accurate, Reasonable, and Diverse AI Peer Reviews](https://arxiv.org/abs/2612.19869) | 提出了ARD-Review分角色评审流水线（结合严厉批评者、对抗性GUNI过滤和基于检索的评分校准）以及ARD-Bench评估基准，有效减少AI评审中笼统、不适用、吹毛求疵和无效的反馈，并使评分与人类评审高度一致。 |
| [^154] | [APEX: Adaptively Balancing Off-Policy Guidance and On-Policy Exploration for LLM Reasoning](https://arxiv.org/abs/2612.19853) | APEX通过基于困惑度的Student's t检验诊断模型失败原因是采样随机性还是知识缺失，从而自适应地平衡离策略SFT专家引导与在策略GRPO强化学习探索，解决了大语言模型推理训练中的分布偏移与优化不稳定问题。 |
| [^155] | [DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention](https://arxiv.org/abs/2612.19852) | DSparse提出一种块共享稀疏注意力的块扩散草稿器，通过索引器利用预测位置的注意力权重为整个草稿块动态选出一组共享的历史块，并在位置间复用键值，从而在保持与完整注意力相当的连续预测准确率的同时，大幅降低了草稿生成时的历史读取开销。 |
| [^156] | [Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval](https://arxiv.org/abs/2612.19826) | 本文提出大规模关系证据检索基准RELEVER，要求系统识别明确断言实体间关系事实的段落而非仅表面相似的内容，评估发现现有最佳检索器性能也严重受限（Precision@R仅0.245），且通用检索排行榜无法预测该任务表现。 |
| [^157] | [Tracking Evolving Needs: Discovering and Naming Dynamic Intents in Customer Service Dialogues](https://arxiv.org/abs/2612.19824) | 该论文提出了一种将对比学习与冻结大语言模型嵌入相结合的新意图发现框架，通过模块化流水线设计以及自动意图命名与命名评估机制，提升了客服对话中未知意图发现的判别性、可解释性和实际部署价值。 |
| [^158] | [Near-Miss Context Contamination and Language-Asymmetric Evidence Arbitration in LLMs](https://arxiv.org/abs/2612.19806) | 本文揭示了大语言模型在检索增强生成中的两类生成器端失败：真实但无关的“近似命中”上下文会在无直接矛盾时引发干扰项采纳，而当英语与当地语言证据冲突时，模型的语言偏好依赖于其所属模型家族。 |
| [^159] | [Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models](https://arxiv.org/abs/2612.19764) | 该论文提出 Kerf 方法，通过在检测器触发时分叉解码状态并交换同一问题两条轨迹间的停止点，配对评估了推理模型中早停的效果及停止点按轨迹专属分配的必要性，发现早停能同时提升准确率并显著降低延迟，而各轨迹专属的停止点相比共享分配的收益微乎其微。 |
| [^160] | [Whose Rule Is It Anyway? Shared Labels Mix and Names Separate Source-Specific Rules in In-Context Learning](https://arxiv.org/abs/2612.19762) | 在上下文学习中，当提示中多个来源共享相同的标签词时，其他来源的规则会通过标签位置的注意力路径写入查询读取的状态，即使查询看不到该来源的示例，也会使预测发生0.14至1.50纳特的偏移，而让各来源使用不同的标签词即可消除这种规则混淆。 |
| [^161] | [TutorStress: Stress-Testing LLM Teachers' Instructional Competence, Emotional Support, and Professional Boundaries with Dynamic At-Risk Students](https://arxiv.org/abs/2612.19753) | 该论文提出TutorStress闭环基准，通过动态学生模拟环境和能力-事件评估协议，对LLM教师在学业困难与心理健康风险叠加情形下的教学能力、情感支持和职业边界维持能力进行压力测试。 |
| [^162] | [ChemVerse: Benchmarking Scientific Discovery within Random Worlds](https://arxiv.org/abs/2612.19752) | 提出ChemVerse基准，通过程序化生成含隐藏反应网络的陌生化学世界来评估AI智能体的科学发现能力，解决了传统基准因基础模型可能已记住历史发现答案而无法真实衡量发现能力的问题。 |
| [^163] | [Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models](https://arxiv.org/abs/2612.19690) | 本文提出FlowGFM框架，通过在连续嵌入空间中有条件地生成上下文感知的图令牌（令牌流），突破了有限离散图词汇表的局限，并借助自监督预训练实现无需显式令牌级监督的少样本图基础模型适配。 |
| [^164] | [Matched Activations, Matched Scores, Different Clamp Effects](https://arxiv.org/abs/2612.19679) | 该论文发现仅匹配神经元的激活值和输出分数无法保证保留对该神经元进行干预的因果钳制效应（二者可能因基线分数偏移而相互抵消），并据此提出了因果保真度感知转向（CFAS）这一预测-校正方法来弥合这一差异。 |
| [^165] | [Do Neural Retrievers Struggle with Morphological Mismatch in Indonesian?](https://arxiv.org/abs/2612.19664) | 该研究在印尼语检索基准上评估十四种现成检索方案，发现神经检索器并不会因查询与文档之间的形态失配（同一词根的不同形式）而显著降低性能，从而挑战了“形态丰富的语言需要构建专用检索模型”的常见假设。 |
| [^166] | [Keep in mind: Can LLMs imagine object relations without speaking?](https://arxiv.org/abs/2612.19642) | 该研究提出以思维隐私性、自一致性和跨顺序一致性为核心指标的评测框架，检验大语言模型能否在不显式输出思维的情况下于隐藏空间中想象物体关系，发现现有开源推理模型难以实现思维隐私。 |
| [^167] | [MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale](https://arxiv.org/abs/2612.19621) | MCP-Web是一组开源库，能够将Web应用的前端状态、操作和UI大规模地暴露为MCP工具，从而让AI智能体与用户在操作Web应用时实现随时接管的人机对等。 |
| [^168] | [Nex N3-266B-Base Technical Report: Scaling Human Supervision to the Full Pre-training Corpus](https://arxiv.org/abs/2612.19608) | 该论文的核心创新是将人工监督从传统的过滤器与抽查扩展为“研究者为每类数据流水线制定明确质量标准、智能体自动测试并在不达标时重建流水线”的机制，并将其应用于全部 4,000+ 数据集，据此在两个月内于 15.8T token 上训练出 266B 总参/13B 激活的 MoE 模型 N3-266B-Base，在 17 项基准上取得平均 80.63 分。 |
| [^169] | [Beyond Task Completion: Measuring AI's Ability to Anticipate Human Work](https://arxiv.org/abs/2612.19590) | 该论文提出EFFORT-Bench，首个基于法律行业大规模真实工时数据构建的信息条件化人类工作量预测基准，通过多维评估（预测精度、证据使用、不确定性校准）系统衡量AI预测剩余人类工作的能力，并发现传统监督方法仍可与大语言模型相媲美。 |
| [^170] | [SYNERGY: Post-Hoc LLM-Generated Text Detection via Syntactic Embedding and Relational Geometry](https://arxiv.org/abs/2612.19586) | SYNERGY提出了一种无需微调、训练或改写的事后LLM生成文本检测框架，通过刻画句法依存关系对应的隐藏表示的几何结构来区分人类文本与机器生成文本。 |
| [^171] | [A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning](https://arxiv.org/abs/2612.19580) | 该论文提出一个约束感知的四阶段决策框架，在训练之前统一解决是否微调、选择适配方法和筛选可行基础模型的问题，从而实现资源高效的小语言模型专门化并避免显存不足导致的训练失败。 |
| [^172] | [Towards Empathetic AI: MITI-Guided Evaluation of Large Language Models for Motivational Interviewing](https://arxiv.org/abs/2612.19552) | 该论文提出了AnnoMI-STaR——首个基于MITI协议进行会话级专家标注的动机性访谈数据集，涵盖真实会话与大语言模型生成的会话，用于评估大语言模型在完整咨询会谈层面识别改变谈话、维持谈话和中性谈话的能力。 |
| [^173] | [Martelo-1: A Small Decision Model for Brazilian Portuguese](https://arxiv.org/abs/2612.19516) | 该论文推出了 Martelo-1，一个面向巴西葡萄牙语的开源 4.2B 参数决策模型，其在 11 个葡萄牙语测试集上取得 75.6% 的平均准确率，超越同规模最佳决策模型 4.0 个百分点，在 28 个模型中排名第二。 |
| [^174] | [From Scenes to Semantics: PersianClevr for Bilingual 3D Visual Reasoning](https://arxiv.org/abs/2612.19511) | 该论文提出了首个面向3D场景理解的英语-波斯语双语基准数据集PersianClevr，整合三个现有数据集并涵盖五种推理技能，用于评估视觉-语言模型的三维理解与多语言泛化能力。 |
| [^175] | [Mind and Moral Status Attribution in Large Language Models](https://arxiv.org/abs/2612.19509) | 该论文通过对34个指令微调大语言模型的四项实验，首次系统揭示了大语言模型继承了人类心智知觉的结构图谱（偏向能动性而非体验性），证明这一心智图谱在模型内部表征中被自发唤起，并影响其对道德地位的判断。 |
| [^176] | [Understanding Complementarity Among Process Reward Models](https://arxiv.org/abs/2612.19505) | 本文首次统一研究了过程奖励模型（PRM）的互补性与融合，发现九个代表性PRM虽然选择准确率相近，但在排序行为和错误模式上高度互补，且其错误重叠程度由监督方式与评分目标的差异决定。 |
| [^177] | [A Workforce Agent for Labor Market Question and Answering](https://arxiv.org/abs/2612.19497) | 论文提出Ishara——一种连接大规模受治理劳动力市场数据湖的智能体系统，它将自然语言问题分解为可执行的分析计划，调用专门的劳动力市场工具与Text2SQL，从而对开放式劳动力市场问题给出具备可复现溯源、可直接用于决策的答案。 |
| [^178] | [Disagreement in, Disagreement Out? Uneven Downstream Effects of Harm Classifier Differences](https://arxiv.org/abs/2612.19448) | 本文揭示了10个有害分类器之间的差异在下游应用中传播的影响是不均衡的——在内容审核和干预选择中会造成显著分歧，但使用不同分类器进行对齐的模型在总体有害性上差异却很小。 |
| [^179] | [One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines](https://arxiv.org/abs/2612.19439) | 本文利用精确的运气基线在Countdown任务上证明，GRPO的作用取决于输出格式：仅输出答案时它会坍缩到单一答案、只锐化而不拓展能力，而使用推理提示时则能提升整条pass@k曲线、实现真正的能力拓展。 |
| [^180] | [Open for All, Fit for One: LLM-Embeddings of Procurement Eligibility Requirements as Ex-Ante Corruption Risk Signal](https://arxiv.org/abs/2612.19432) | 该研究利用大语言模型嵌入技术分析爱沙尼亚4,718个公开采购程序的资格要求文本，证明文本嵌入能够在企业投标前事前检测出为行贿企业量身定制的腐败操纵行为，在同一部门投标中使ROC-AUC显著提升至多0.25。 |
| [^181] | [When Do Explicit Verifier Verdicts Help LLM Agents? Evidence Quality and Repair in Self-Correction](https://arxiv.org/abs/2612.19424) | 该研究发现，在验证器评分完全相同的情况下，仅改变证据呈现方式——尤其是显式陈述每个验证判定——即可显著降低LLM智能体自我修正循环中的错误接受率（数学任务中降低10.7个百分点）和最终失败率，且即使底层评分被隐性破坏，这一收益仍能部分保留。 |
| [^182] | [Coherent Parallel Drafting for Speculative Decoding in Looped Language Models](https://arxiv.org/abs/2612.19421) | 本文提出连贯并行草稿生成（CPD）方法，通过将耦合的随机精炼融入循环语言模型的潜空间计算，解决了随机采样导致的草稿偏离循环计算轨迹的“精炼—采样失配”问题，实现了保持轨迹连贯性的无损投机解码。 |
| [^183] | [To Be or Not To Be: Mutually Exclusive Features in Language Models](https://arxiv.org/abs/2612.19410) | 该论文通过特征共激活图首次系统研究了稀疏自编码器特征之间的“互斥”抑制关系，发现互斥特征会形成代表同一语义类型不同取值的可解释组，且具有一致的几何结构和因果相关性。 |
| [^184] | [On the Similarity of Occupations](https://arxiv.org/abs/2612.19405) | 本文提出了一种结合词汇相似性与语义相似性这两类互补度量的职业相似性衡量方法，能够稳健地判断两个职业表述是否指代密切相关的职业。 |
| [^185] | [Large Language Model Disagreement Reflects Code Definition Complexity and Human Coding Difficulty](https://arxiv.org/abs/2612.19378) | 该研究在新的辅导数据集上验证了大语言模型智能体间分歧能反映人工编码难度，进一步发现智能体分歧还与编码定义的复杂度相关，并测试了基于分歧引导的编码手册自动修订方法。 |
| [^186] | [Parametric Humans: A Psychologically Grounded Model of Human Personalities for Large Language Models](https://arxiv.org/abs/2612.19303) | 该论文提出“参数化人类”模型，首次将HEXACO人格、黑暗四联征、认知能力、精神病易感性等稳定特质与驱力、情感、记忆等动态状态统一整合为一个心理学基础框架，用于系统化地构建大语言模型中的拟人人格。 |
| [^187] | [Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models](https://arxiv.org/abs/2612.19300) | 论文提出HomoGap数据集（3,240个真值状态条目），利用复数同质性现象将语言模型的语义能力与内部表征同其外显决策策略区分开来，从而实现对语义判断的更可靠评估。 |
| [^188] | [PaperPush: A Toolkit and AI Companion for Scientific Publishing](https://arxiv.org/abs/2612.19299) | PaperPush是一个辅助科学出版的工具包与AI伴侣，通过AI智能体插件、MCP服务器、标准化.sub文件、自动填充、186项投稿验证检查以及两个可扩展的开放数据库，大幅简化了论文投稿的繁琐流程。 |
| [^189] | [SoK: Evaluation of Jailbreak Attacks on LLMs is Flawed (and How to Fix It)](https://arxiv.org/abs/2612.19281) | 该论文系统化梳理了大语言模型越狱攻击评估方法中的诸多缺陷——包括数据集词汇与文体多样性差、对抗性查询语义结构失真、违规类别组织欠佳、忽视攻击严重性差异以及缺乏多语言覆盖——并提出了相应的修复方案。 |
| [^190] | [Restorative Swarming: Decomposing Behavioral Rehabilitation in LLM Agent Networks](https://arxiv.org/abs/2612.19277) | 该论文提出“恢复性群体行动”这一LLM多智能体治理新方法，由善意智能体集群向违规智能体施加合作压力与反思性消息以矫正其行为，并通过撤除阶段结合记忆清除实验，将真正的行为重建、依赖上下文维持的合作以及压力解除即失效的表面顺从三种模式区分开来。 |
| [^191] | [cohere-transcribe-2.0: Robust speech recognition with timestamps](https://arxiv.org/abs/2612.19230) | cohere-transcribe-2.0是一个开源语音识别模型系列（2B和0.5B参数），通过将编码器输出从80毫秒上采样到10毫秒分辨率，在单次前向传播中同时实现高精度转录和词级时间戳预测，并支持强制对齐、自动语言识别和可控制的转录风格，在多个公开排行榜上取得领先成绩。 |
| [^192] | [LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models](https://arxiv.org/abs/2612.19204) | LuckySpec是一个无需训练的推测验证框架，通过窗口感知专家剪枝复用核心专家、并以可选的接受放宽机制，在稀疏MoE大模型上将解码吞吐量提升18.7-20.1%。 |
| [^193] | [GAMBIT: Co-evolutionary Multi-turn Red Teaming of Large Language Models against a Utility-Gated Adaptive Defender](https://arxiv.org/abs/2612.19199) | 提出了 GAMBIT 框架，让多轮红队攻击者与效用门控自适应防御者在部署模型上协同进化对抗，并通过独立于搜索奖励的基准分类器和复现验证机制严格评估攻击的真实成功率。 |
| [^194] | [Beyond Language Comprehension: Evaluating Linguistic and Literary Competence of Large Language Models in Punjabi Using UGC-NET Examinations](https://arxiv.org/abs/2612.19185) | 本研究利用UGC-NET旁遮普语考试对五个大语言模型进行评估，发现所有模型均超过JRF分数线，其中Claude表现最佳，但模型在语言学和阅读理解方面表现优异（84-93%）而在文学与文化知识方面明显较弱（48-91%）。 |
| [^195] | [RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales](https://arxiv.org/abs/2612.19103) | 该研究从头训练了五个参数量跨越 40 倍范围的阿拉伯语小型语言模型，发现表层形式与词汇多样性随规模增大而饱和，而实体持续性（叙事一致性）随规模持续提升，并揭示了 1-5 分制 LLM 评审在语法与一致性上触及评分天花板且会系统性夸大创造力评分。 |
| [^196] | [Source inversion: finding sources through internal language-model representations](https://arxiv.org/abs/2612.19088) | 该论文提出了“源反演”方法，利用语言模型的内部隐藏状态表示来识别与模型输出相关联的训练数据来源，从而回答了模型权重中编码的训练数据信息能否用于溯源这一关键问题。 |
| [^197] | [OneGoal: Personalized Short Video Ad Creation Aligned with Business Goals](https://arxiv.org/abs/2612.19085) | OneGoal框架通过多模态受众建模持续捕捉观众不断演变的偏好，并结合整体业务表现与创意表达的细粒度反馈来学习营销策略，使CTR、CVR和CTCVR分别提升1.96%、0.99%和2.97%。 |
| [^198] | [PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish](https://arxiv.org/abs/2612.19069) | 提出了波兰语多领域引用感知RAG评估基准PoliRAG-Bench，结合规则与LLM-as-a-Judge双轨评估机制，并揭示模型规模并不能预测RAG性能。 |
| [^199] | [Sorting, Not Calibration: A Price-Blind Comparison of Language Models and Prediction Markets](https://arxiv.org/abs/2612.19068) | 在完全不知道价格信息的条件下，八个语言模型与 Polymarket 和 Kalshi 预测市场的对比显示市场胜过所有模型，且差距源于模型区分结果可能性的排序能力不足而非校准问题，同时各模型还往往一同犯错。 |
| [^200] | [The Last Mile of Model Safety: Targeted Model Repair](https://arxiv.org/abs/2612.19057) | 提出了“定向模型修复”方法，通过对现有检查点进行受控离线更新来修复单一有边界的行为缺陷，同时保证已测试通过的行为不变，并以规范评估、回归测试和证据交付支持修复结果的接受、修改或拒绝决策。 |
| [^201] | [Future-Context Requirements for Streaming Accent Conversion: A Controlled Study Using Causal Phone Translation](https://arxiv.org/abs/2612.19050) | 该研究首次以因果音素翻译器为受控探针，密集扫描0–640毫秒的21个前瞻预算并分别报告算法与计算延迟，发现音素错误率随前瞻时间平滑下降且无明确拐点，并确定约340毫秒处出现饱和起点。 |
| [^202] | [HOJO-ASR Technical Report](https://arxiv.org/abs/2612.19049) | 该论文提出基于 Qwen3-4B 大语言模型的语音识别系列模型 Hojo-ASR，采用语音编码器+Conformer适配器+LLM 架构、六阶段模块化训练流程以及基于 GRPO 的强化学习后训练，显著提升了真实场景下多语言与多方言语音识别的鲁棒性。 |
| [^203] | [Is It Culture or Numbers? Disentangling Cultural Bias from Numerical Fragility in LLM Mathematical Reasoning](https://arxiv.org/abs/2612.19048) | 该论文通过独立操控文化实体与数值两个维度，首次将大语言模型数学推理性能下降中的文化偏见与数值脆弱性这两种混淆因素解耦开来。 |
| [^204] | [The Correlation Mirage: Benchmark Dependence Collapses for Top-Performing LLMs](https://arxiv.org/abs/2612.19047) | 该论文发现基准测试之间的相关性在顶尖大语言模型中会崩塌——即使基准间整体相关性很高，在高性能模型层面排名一致性也接近零甚至反转，其根源在于具有零尾部依赖性的非高斯依赖结构。 |
| [^205] | [Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models](https://arxiv.org/abs/2612.18699) | 本文通过系统实证研究发现，预训练损失的局部损失景观（而非损失数值本身）能在很大程度上预测指令微调与量化后大语言模型的下游任务表现。 |
| [^206] | [Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models](https://arxiv.org/abs/2612.18672) | 循环语言模型在深度外推时出现拒答表征与行为的解离——拒答信息仍可线性解码但行为已失效，且仅恢复线性可分性远不足以恢复拒答行为。 |
| [^207] | [DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology](https://arxiv.org/abs/2612.17493) | 提出DAG-KBQA框架，利用逻辑形式固有的有向无环图拓扑结构来分解语义解析生成过程并实现局部化关系检索，从而提升复杂知识库问答的性能。 |
| [^208] | [On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant](https://arxiv.org/abs/2612.17480) | 该论文提出一种两阶段适配方案，先让轻量级 Whisper 模型适应东非口音英语、再在手机端为个人用户进行 LoRA 个性化适配，在大幅降低口音英语词错误率的同时，通过将更新减半避免了标准英语性能的遗忘。 |
| [^209] | [Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter](https://arxiv.org/abs/2612.16433) | 该研究审计了 14 个公开 GUI 智能体基准共 5,152 个任务，发现它们几乎从不真正测试像素记忆，现有截图记忆方法的优势来自轨迹上下文而非像素本身；而在作者提出的成对不可恢复视觉任务套件上，截图显著优于 OCR 和无关屏幕，说明公开基准的分数无法判断截图何时真正胜过文本。 |
| [^210] | [DecisionScore: Exploring Decision Models for Summarization Evaluation](https://arxiv.org/abs/2612.15773) | 本文提出Decision-as-a-Judge新范式，利用决策模型对摘要的忠实度和覆盖率进行评估，在API成本仅为G-Eval的1/70的情况下超越所有基线，同时提供仅需单次前向传播的统一2B参数本地评估器。 |
| [^211] | [Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD](https://arxiv.org/abs/2612.15529) | 该研究通过O_DIRECT从消费级SSD流式加载专家权重，在仅32 GB内存的桌面机上成功运行2350亿参数的MoE大模型，并发布94层路由轨迹，证明4-token窗口内唯一专家的并集需求（约19个）超过缓存容量，从而揭示了缓存与预取无法消除访存瓶颈的“容量定律”。 |
| [^212] | [HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs](https://arxiv.org/abs/2612.15368) | HyperLean构建了一个统一的多语料库Lean 4证明超图、分层数据集索引和超图引导的训练框架，通过严格的防泄漏数据划分和拓扑依赖锥微调方法，为研究级神经定理证明提供了大规模高质量资源。 |
| [^213] | [Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity](https://arxiv.org/abs/2612.15336) | 该论文首次系统研究了视觉语言模型权重剪枝中校准数据“选什么”与“怎么用”这一被忽视的设计空间，发现任务匹配并不能作为可靠的校准数据源选择标准，并揭示了数据流设计与模块特异性敏感性对剪枝效果的关键影响。 |
| [^214] | [Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion](https://arxiv.org/abs/2612.14710) | Vectaix C1是一系列0.75B至8.95B参数的开放权重中英双语化学推理模型，通过四阶段训练流水线（化学继续预训练、混合思维SFT、可验证GRPO与温度校准验证）实现了推理轨迹4.3-4.7倍的压缩和高精度校准验证能力。 |
| [^215] | [Poisson-Kernel Attention Initialization for Sparse MoE Pretraining](https://arxiv.org/abs/2612.12933) | 该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。 |
| [^216] | [HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control](https://arxiv.org/abs/2612.12582) | HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。 |
| [^217] | [Constraint Lifecycle Tracking for Multi-Turn Instruction Following in Large Language Models](https://arxiv.org/abs/2612.12404) | 提出CLIF——一个无需训练的框架，将多轮指令遵循形式化为约束生命周期跟踪问题，通过显式跟踪每个约束的话题范围与生命周期状态，使LLM能够准确判断历史约束对当前响应是否仍然适用。 |
| [^218] | [LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models](https://arxiv.org/abs/2612.12385) | LoopDistill 提出了一种学生感知的知识蒸馏框架，利用循环语言模型在不同循环深度生成的推理轨迹构建针对各深度的监督目标，从而解决了传统蒸馏中教师轨迹监督不均匀、中间循环缺乏推理监督的问题。 |
| [^219] | [Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own](https://arxiv.org/abs/2612.11691) | 该论文提出以教师的错误作为“示踪剂”来追踪模型间知识传递，并证明模仿式学习（如蒸馏）会以权重 $1-p$ 引入教师独有的、学生从未犯过的错误，而基于学生自身样本选择的学习方法只会强化学生已有的错误倾向，不会带来新错误。 |
| [^220] | [Beyond Voice Activity: Robust Turn-Taking Prediction for Full-Duplex Speech Interaction with Real User Conversations](https://arxiv.org/abs/2612.10891) | 该论文提出RoCS-Turn模型，通过融合用户对话上下文与声学特征，解决了全双工语音交互中轮次预测过度依赖声学线索、在真实用户场景下性能严重下降的问题，并构建了基于真实交互数据的训练流水线。 |
| [^221] | [IPD: Iterative-Prompt Distillation for Online Domain Adaptation](https://arxiv.org/abs/2612.10844) | 提出迭代式提示蒸馏（IPD），一种输入端在线学习方法，通过维护不断演化的引导状态、仅在学生出错时调用冻结教师模型，并将经验证的纠错蒸馏进 LoRA 适配器，实现微调前的轻量级领域自适应。 |
| [^222] | [HARLEY: Measuring single-turn misalignment under user pressure with matched controls](https://arxiv.org/abs/2612.10623) | 提出了HARLEY基准，包含5,215个基于真实用户对话、覆盖17种语言的匹配对照对比集，用于衡量语言模型在用户施压下的单轮失调行为，即在抵抗有害诱导的同时保持对真实请求的有用性。 |
| [^223] | [Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models](https://arxiv.org/abs/2612.09209) | 该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。 |
| [^224] | [Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance](https://arxiv.org/abs/2612.09200) | 该论文提出边际效用门控（MUG）方法，根据检索段落能否改变答案及其可靠性来决定是否采纳上下文，在两个截然相反的医学问答基准上均匹配最佳固定策略的效果，同时大幅节省上下文用量。 |
| [^225] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^226] | [FAR-1: a robotics-native omni-model](https://arxiv.org/abs/2612.06623) | FAR-1是一个机器人原生的自回归任意到任意基础模型，原生支持文本、图像、深度图、分割掩码和机器人动作，在感知、视觉理解和具身推理等任务上以更低的计算成本达到最先进的性能。 |
| [^227] | [Evaluating the Efficacy of Emotion Steering in Large Language Model-Based Virtual Patients](https://arxiv.org/abs/2612.06575) | 本研究从目标情绪对齐和强度控制两个维度，系统评估了在大语言模型虚拟患者中通过提示策略与激活向量注入引导恐惧、悲伤、愤怒等特定情绪表达的效果。 |
| [^228] | [PLAIDEval: A Prompt-Level Axis-controlled Instruction Dataset for Instruction Following with Uniform Evaluation Verifiers](https://arxiv.org/abs/2612.06258) | 提出了带有统一评估验证器的提示级轴控指令遵循基准PLAIDEval，包含1,450条指令并覆盖基础、推理、上下文学习、智能体和不可解五个维度，揭示出前沿模型在严格评估下得分仅0.37，远低于现有宽松基准上的0.70-0.95。 |
| [^229] | [Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion](https://arxiv.org/abs/2612.05001) | 该论文发现LoRA适配器存在功能等价的重参数化对称性（低秩分解对称性），并提出一种对称性感知的参数对齐框架，通过将适配器映射到共享潜在基来解决融合时的参数空间不对齐问题，从而在无需训练数据的情况下更好地融合多个任务LoRA适配器。 |
| [^230] | [The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve](https://arxiv.org/abs/2612.04951) | 该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。 |
| [^231] | [Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture](https://arxiv.org/abs/2611.40760) | 本研究提出一种双专家架构（知识专家与决策专家），通过对Qwen3-0.6B进行受控微调实验，使小语言模型能够联合预测训练暴露状态并评估响应可靠性，宏观F1达到73.86%-74.56%，显著优于基于文本的基线方法（53.48%）。 |
| [^232] | [When "Neutral" Means Irrelevant: A Construct-Validity Audit of NormAd-ETI](https://arxiv.org/abs/2611.32614) | 本文审计了NormAd-ETI基准的结构效度，发现其三方评分混淆了“规范是否适用”与“行为是否符合规范”这两个决策，导致在仅给出国家名称时适用性判断接近随机水平却被评分掩盖，并建议采用专门的强制选择题探针将两者分离。 |
| [^233] | [SwiftLoop: Selective Refinement for Adaptive Implicit Reasoning in Looped Transformers](https://arxiv.org/abs/2611.31481) | SwiftLoop 提出在推理时通过位置级冻结策略对循环 Transformer 进行选择性自适应精炼，同时优化循环深度与活跃宽度两个维度的计算分配，以更低的计算成本获得更优的推理精度。 |
| [^234] | [Grammar-as-a-Draft: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs](https://arxiv.org/abs/2611.28349) | 该论文提出Grammar-as-a-Draft（GaaD），将语法引擎作为第二草稿模型，把语法强制Token与推测草稿模型的提议合并为更宽的草稿行，使语法约束的结构化输出下每次推测解码步可验证更多Token，且无需新增内核或编译。 |
| [^235] | [Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge](https://arxiv.org/abs/2611.25191) | 通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。 |
| [^236] | [When Do Typed Decision Models Work in Transportation? Evidence from Travel Choice and Traffic Signal Control](https://arxiv.org/abs/2611.22926) | 该论文系统评估了类型化决策模型在出行方式选择预测与交通信号控制两类交通任务中的表现，发现在Swissmetro数据集上其预测准确率低于传统离散选择模型和最强的对话式大语言模型基线，表明此类模型的有效性高度依赖于具体任务类型。 |
| [^237] | [Evaluating and Improving Natural Language Autoencoders](https://arxiv.org/abs/2611.19507) | 提出基于审计任务的自然语言自编码器评估方法，并通过支持多层多位置激活信息利用、更适用于长文本和减少虚假声明等扩展改进，显著提升了自然语言自编码器解释大语言模型激活的能力。 |
| [^238] | [Benchmarking Multilingual Document Understanding in Vision-Language Models](https://arxiv.org/abs/2611.14758) | 该论文提出了覆盖5种语言、13个任务、23146个示例的多语言文档理解基准MDU，通过对45个先进VLM的评估表明该基准远未饱和（最佳平均分仅69.0），揭示了当前视觉语言模型在跨语言、跨任务、跨布局文档理解上的泛化能力仍然有限。 |
| [^239] | [TrialDesignBench: Benchmarking Language Models for Phase-I Trial Design Against Clinical Knowledge](https://arxiv.org/abs/2611.12640) | 该论文提出了首个用于评估大语言模型I期肿瘤剂量探索试验设计能力的基准TrialDesignBench，包含617项肿瘤试验及符合FDA最新监管要求（如Project Optimus）的专家验证参考设计。 |
| [^240] | [Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion](https://arxiv.org/abs/2611.11010) | Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。 |
| [^241] | [DramaGrow: A Regime-Aware Benchmark for Auditing LLM Judges of Multi-Episode Drama](https://arxiv.org/abs/2611.09938) | DramaGrow是一个机制感知的多集剧集审计基准，通过区分可验证缺陷、多数派偏好与人类分歧来系统评估LLM裁判在发现连贯性错误和剧本取舍上的一致性与稳定性。 |
| [^242] | [Calibrated concept profiles: making the reading of a model's neurons a measurement](https://arxiv.org/abs/2611.09196) | 本文提出“校准概念轮廓”方法，在明确声明的刺激总体上对每个神经元进行标准化测量，使可解释性研究中的直接神经元读取成为一种可重复、可比较、带有校准单位的测量。 |
| [^243] | [Scientist World: Grow a Research World for AI-Scientists](https://arxiv.org/abs/2611.08478) | 该论文提出Scientist World，将每篇研究论文转化为可执行的研究环境，用于评测和训练AI科学家，并发现前沿AI科学家在74%的情况下已能超越人类研究者的成果。 |
| [^244] | [The Last Mile to the Real World: Agent-Native Primitives as Reusable Building Blocks for Solving Real-World Tasks](https://arxiv.org/abs/2611.07461) | 提出智能体原生原语与 HEELO 框架，通过为资源配备常驻 LLM 并从原语库组合出任务专用框架，弥合从获取资源到实际应用资源之间“通往真实世界的最后一英里”。 |
| [^245] | [Latency-Aware Adaptive Best-of-$N$](https://arxiv.org/abs/2611.07453) | 该论文提出了一种延迟感知的两阶段自适应 Best-of-N 采样算法，通过比较期望的奖励提升与基于观测延迟预测的成本，动态决定是否抽取以及以多大规模抽取第二批样本，从而在服务器负载变化时更合理地分配测试时计算资源。 |
| [^246] | [Closed-Loop Agent Evaluation: Layered Measurement and Self-Calibration](https://arxiv.org/abs/2611.07051) | 该论文提出面向已部署智能体的“闭环评估”方法，将评估建模为有偏评级者与受限结果下的性能估计，通过片段/轨迹/对话/参与四层级分析、版本化规则、溯源与裁定组件以及智能体工厂生成的评估者智能体，实现可追溯、可自我校准并能反馈至智能体本身的持续评估体系。 |
| [^247] | [Replay for LLM Continual Learning with Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2611.02746) | 本文提出持续多教师在线策略蒸馏方法，在每个训练阶段以上一阶段的学生模型作为教师重放早期领域的提示，从而无需同时保留所有领域专家模型或存储大量快照即可缓解灾难性遗忘。 |
| [^248] | [Rare, Relevant, and Still Wrong: How Memory Fails LLM Group Decisions](https://arxiv.org/abs/2610.37624) | 该论文提出CrossProfile诊断基准，通过交叉控制支持性、诱饵和无关事实的持有分布，揭示了LLM群体决策中两种记忆压缩启发式的可预测失败：基于相关性选择会重新引入切题的诱饵信息，而最稀有优先选择平均表现不优于随机选择。 |
| [^249] | [Multi-Label Agreement: A Flexible Framework for Inter-Annotator Reliability](https://arxiv.org/abs/2610.37292) | 本文提出了多标签一致性（MLA）框架，通过保留完整二值标签向量并采用平均成对汉明一致性，为多标签标注任务的标注者间信度评估提供了灵活方案，同时证明了其数学形式与Fleiss/Scott型系数及Krippendorff's alpha密切相关。 |
| [^250] | [Do "True" and "False" Add Up to One? Complement Consistency in LLM-Agent Opinion Simulations](https://arxiv.org/abs/2610.32874) | 该研究首次系统揭示了LLM智能体在观点模拟中违反互补一致性——对同一命题及其否定所报告的概率之和超过1（如Qwen3-4B平均达1.18），且该偏差远大于扰动噪声两到十倍，意味着此类模拟结果可能存在系统性扭曲。 |
| [^251] | [How Ground Truth Shapes Retrieval Scores: Evidence-Aware Evaluation of a Retrieval-Augmented Generation System for Breast Lesions](https://arxiv.org/abs/2610.31606) | 该论文提出了一种证据感知的检索评估协议，通过将证据片段映射到所有包含块来定义相关性，从而解决检索得分依赖真值标注覆盖范围的问题，并将其应用于乳腺病变管理文献临床RAG系统的评估。 |
| [^252] | [Safety Kernel: Mechanistic Alignment for Cross-Lingual Defense in LLMs](https://arxiv.org/abs/2610.24614) | 该论文提出“安全内核”（SK）概念，通过SCAR分数从内部激活模式中识别出大语言模型中跨语言共享的安全相关神经元集合，为跨语言安全防御提供了机制层面的统一内部干预目标。 |
| [^253] | [SHIP: Structured and Hierarchical Insight with Privacy](https://arxiv.org/abs/2610.21048) | 该论文提出 SHIP 框架，将差分隐私洞察形式化为可重用表示，通过自动查询-属性映射、分层混合分类体系和差分隐私合成表格，在保护隐私的同时有效回答细粒度的分析查询，并建立了统一的效用评估协议。 |
| [^254] | [Tanawpamana: Benchmarking Vision-Language Models on Philippine Cultural Heritage Sites](https://arxiv.org/abs/2610.17596) | 本研究构建了基于菲律宾文化遗产地的Tanawpamana数据集和包含4046个任务的基准测试，评估发现视觉-语言模型在细粒度区分相似遗产地方面的能力弱于粗粒度识别，且从图像推断地理知识的能力弱于从文本推断。 |
| [^255] | [RIFT: Token Influence Follows the Path of Least Resistance](https://arxiv.org/abs/2610.16349) | RIFT方法将Transformer解码器视为以注意力权重为电导的因果网络，通过精确计算词元到答案的最小电阻路径串联电阻来量化词元影响力，无需干预即可准确预测词元替换对模型输出效果的影响。 |
| [^256] | [FastBench: Can Streaming VLMs Perceive High-Dynamic Real-World Streams?](https://arxiv.org/abs/2610.12427) | 该论文提出 FastBench 基准，通过基于轨迹的自动化问答生成与验证流水线（结合 SAM3/CoTracker3 轨迹验证和人工审核）评估流式 VLM 在高动态真实世界视频流中的感知能力，并提出无需训练的 ProactiveFrame 基线，通过文本词元动态调节输入帧率以捕捉快速事件。 |
| [^257] | [How Much Do LLM-as-a-Judge Design Choices Matter? A Systematic Comparison of Prompt Designs, Rating Scales, and Models](https://arxiv.org/abs/2610.05094) | 该研究系统评估了10个推理模型在不同提示词设计、评分量表和任务下的LLM评判者表现，发现尽管与人类基准存在统计显著分歧，但实际差异很小、大多数评判设计仍然可靠，从而为LLM-as-a-judge的设计选择提供了实证依据。 |
| [^258] | [WakeKV: Reactive, Reversible KV Residency for Heads That Change Their Minds](https://arxiv.org/abs/2610.02713) | WakeKV发现大多数注意力头在生成过程中会动态改变读取行为，并提出一种响应式、可逆的KV缓存驻留策略，将冷却的注意力头迁移到可恢复的CPU储备区而非冻结或永久驱逐，从而在相同内存预算下持续降低缓存未命中率。 |
| [^259] | [Finding the Move Is Not Winning the Game: XiangqiBench for Closed-Loop Evaluation of LLM Agents](https://arxiv.org/abs/2610.02425) | 论文提出XiangqiBench——一个基于中国象棋的可执行闭环评估基准，要求LLM智能体在引擎防守对抗下将战术残局的计划真正执行到完成将杀，并发现“走出参考第一手”和“pass@3”等静态指标严重高估了智能体真正闭环完成任务的能力。 |
| [^260] | [Does AI-Generated Scientific Text Follow Human Argumentation Patterns? A CARS-Based Comparison of Research Article Introductions](https://arxiv.org/abs/2610.01353) | 该研究基于Swales的CARS模型对比人类与AI生成的研究论文引言的修辞结构，发现人类引言在论证步骤的选择与顺序上更灵活，而AI生成的引言更同质化、且在给出CARS定义后反而更僵化，这些差异可作为识别机器写作的可用痕迹。 |
| [^261] | [DAGent: Evaluate-then-Grow Planning for Deep Research Agents](https://arxiv.org/abs/2609.39154) | DAGent提出“先评估后生长”的增量规划框架，编排器根据已完成节点的置信度和不确定性信号逐批扩展DAG任务图，克服了传统“先计划后修补”策略在深度研究任务中过早承诺、浪费计算的脆弱性。 |
| [^262] | [NVAlign: Direct-Gradient Optimization for Non-Verbal Control in Continuous Autoregressive Flow Matching Text-to-Speech](https://arxiv.org/abs/2609.31892) | 提出了NVAlign框架，通过NV-ASR奖励模型与两步梯度替代方法实现奖励在流匹配采样器中的高效反向传播，首次为连续自回归流匹配TTS建立了对非语言发声标签的精确直接梯度后训练控制。 |
| [^263] | [DeltaS: Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video](https://arxiv.org/abs/2609.27470) | 该论文提出利用门控delta线性注意力循环状态在帧块上的变化量作为信号，在问题到来之前决定流式视频KV缓存的驱逐策略，无需代理查询或额外计算。 |
| [^264] | [Receptiveness, Not Sycophancy: Distinguishing Engagement from Deference in Language Models](https://arxiv.org/abs/2609.26579) | 该论文指出，语言模型“社会性谄媚”评估存在构念效度问题，因为谄媚的标志与有益的“对话接纳性”高度重叠——被判定为谄媚的回复往往只是更具接纳性，而非盲目顺从。 |
| [^265] | [LSREP: A Longitudinal State-Replay Protocol for Evaluating Conversational Memory, with ICE v2 as an Audited Local-First Architecture](https://arxiv.org/abs/2609.16730) | 该论文提出了LSREP纵向评估协议来研究对话记忆的动态演化，并以本地优先记忆中间件ICE v2为案例，证明其在质量与向量RAG相当的同时显著减少检索片段并揭示基线在高密度场景下的灾难性失败。 |
| [^266] | [Beyond Cultural Knowledge: Evaluating Arabic Cultural Appropriateness of Large Language Models](https://arxiv.org/abs/2609.16006) | 该论文提出AraBehave数据集（包含1,623个开放式阿拉伯语提示和29,214条来自阿拉伯母语者的文化适切性判断），首次将大语言模型的文化适切性分解为规范立场与文化准确性两个相互独立的维度，并发现最佳通用模型与阿拉伯语专用模型虽然得分相当，但失败原因截然不同。 |
| [^267] | [Artificial entrepreneurial cognition: Locating and causally steering an opportunity recognition dial inside large language models (LLMs)](https://arxiv.org/abs/2609.15277) | 本文提出“人工创业认知”概念，首次将机制可解释性引入创业研究，在大语言模型内部定位出机会识别的表征方向，并通过直接干预该“机会识别刻度盘”实现对模型机会判断的因果调控。 |
| [^268] | [ProbPlug: A Plugin Uncertainty Network for Reliable Confidence in LLM Binary Classification](https://arxiv.org/abs/2609.10122) | ProbPlug是一个轻量级的插件式置信度估计框架，通过自注意力模块聚合冻结LLM的内部token特征来预测分类输出是否正确，无需修改基础模型即可显著提升LLM二分类的置信度可靠性与分类性能。 |
| [^269] | [Synthetic Worlds for Temporal Evaluation and Knowledge Updating in LLMs](https://arxiv.org/abs/2609.00184) | 该论文提出了一个模拟驱动的合成框架，通过虚构未来世界的 ParallelEvents 基准避免评估污染，并利用 Synapse 训练框架（结合中期训练与指令微调）实现大语言模型的可扩展知识更新，性能比现有方法提升 14.23%。 |
| [^270] | [Error-Type-Aware Loss Reweighting for Robust Named Entity Recognition with Noisy LLM Labels](https://arxiv.org/abs/2608.30827) | 提出了错误类型感知的损失重加权方法，通过为命名实体识别中不同类型的标注噪声（如缺失提及和类型错误）设计各自独立的重加权规则，解决了现有抗噪损失对异构噪声一视同仁导致监督信号丢失或错误标签被强化的问题，从而提升基于含噪大语言模型标签训练的NER模型的鲁棒性。 |
| [^271] | [Ceiling-Clipped Acceptance Histograms Indicate Stranded Speed-up in Block-Diffusion Speculative Decoding](https://arxiv.org/abs/2608.30427) | 该论文发现块扩散投机解码中，高接受率会使草稿模型提前耗尽训练时的块长度上限，造成未被实现的“搁浅加速”，提出用接受直方图顶格柱的尖峰作为投入训练算力前的预检指标，并证明推理时简单扩大块大小无法恢复该加速。 |
| [^272] | [Sequential Trajectories and Simultaneous Blending: Multi-Emotion Modeling for Instruction-Following TTS](https://arxiv.org/abs/2608.30325) | 提出HybridEmo后训练框架，利用样本感知混合奖励结合GRPO对齐语音token策略，实现了指令跟随TTS中情感轨迹与情感混合两类多情感控制任务。 |
| [^273] | [ReTrace: Rejected-Trajectory Conditioning for Speculative Decoding](https://arxiv.org/abs/2608.29748) | ReTrace 提出将上一轮被拒绝的草稿后缀作为条件信息来生成下一轮草稿块，从而保留被拒绝轨迹中的有用语义和结构信息，减少计算浪费并提升投机解码效率。 |
| [^274] | [Spine-Branch Coordination for Multi-agent Computer Use](https://arxiv.org/abs/2608.22077) | 本文提出脊柱-分支协调框架，通过将任务分解为连续状态的脊柱和并行收集信息的分支，避免虚拟机状态合并，在提升多智能体计算机使用任务成功率的同时大幅降低成本。 |
| [^275] | [PatchGate: Narrowing the Verbalization Gap with Intrinsic Object Inventories in Frozen Vision-Language Models](https://arxiv.org/abs/2608.21819) | 该论文提出PatchGate框架，通过从冻结视觉语言模型中提取内在对象清单，在生成前缩小可见对象与最终描述之间的差距，从而提升图像描述的精确性和完整性。 |
| [^276] | [Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation](https://arxiv.org/abs/2608.20569) | 该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。 |
| [^277] | [SABET-QA: Temporal Knowledge Graph Question Answering](https://arxiv.org/abs/2608.20083) | 本文提出SABET-QA框架，通过双向实体-时间评分和槽位感知上下文模块，结合可微工作记忆进行迭代推理，显著提升了时序知识图谱上复杂多步问答的性能。 |
| [^278] | [Can Agent Memory Systems Track Evolving State?](https://arxiv.org/abs/2608.19652) | 本文提出状态追踪概念及StateMemBench基准，证明现有记忆系统难以追踪动态状态，并介绍StateMem方法以解决该问题。 |
| [^279] | [Trust Is Not Enough: Influence Calibration for On-Policy Self-Distillation in Agentic RL](https://arxiv.org/abs/2608.14945) | 本文提出了一种新的影响校准方法（ICSD），通过测量令牌对策略目标的实际影响而非仅依赖教师信任来分配自蒸馏监督，从而解决了信任-效用不匹配问题，并在多个基准上取得更优性能。 |
| [^280] | [Multi-Modal Generative Fuzzy System: Fuzzy Inference Guided Large Model Interactive Question Answering Framework](https://arxiv.org/abs/2608.14584) | 本文提出了一种受模糊系统启发的多模态问答框架，通过模糊推理引导大型模型，以解决模态偏差、跨领域不确定性和浅层推理问题，增强可解释性。 |
| [^281] | [LittleLearner: Language Models Under Pedagogically Controlled Knowledge Exposure](https://arxiv.org/abs/2608.13545) | 本文提出了一个受教学控制的预训练语料库和模型，通过限制知识暴露范围，为研究语言模型的知识获取和能力边界提供了可解释的沙盒环境。 |
| [^282] | [TEXAS: Task-Expert-Aware Supervision for Downstream Mixture-of-Experts LLM Adaptation](https://arxiv.org/abs/2608.06396) | 提出TEXAS方法，通过识别在模型成功解决的实例上显著更活跃的专家，并在微调时对初始失败实例中激活这些专家的答案词元加权，从而有效提升MoE大语言模型的下游适配性能。 |
| [^283] | [OneDayAgent: Towards a Long-Horizon Harness for Autonomous Agents](https://arxiv.org/abs/2608.05013) | OneDayAgent 是一个面向自主智能体的长时程执行框架，通过任务分解、执行记忆维护和交付物验证修复，将开放式请求转化为受管理的执行过程，在 AgentIF-OneDay 基准上创造了新的最先进水平。 |
| [^284] | [Agentic Reinforcement Learning with Observation-Calibrated Self-Distillation](https://arxiv.org/abs/2608.04788) | 本文针对在策略自蒸馏中特权信息与回放框架引起的分数变化相互混淆的问题，提出观测校准自蒸馏（OCSD），通过对比完整视图与观测消融视图两个结构匹配的回放视图来校准稠密的 token 级蒸馏信号，从而更好地指导智能体强化学习的 token 级更新。 |
| [^285] | [When Agents Learn to Be You: Benchmarking Privacy Leakage, Impersonation Risk, and Defenses in Persona Skills](https://arxiv.org/abs/2608.03700) | 该论文提出了 AntiSkillBench，一个端到端评估人格技能流水线安全性的基准，通过7500条人格对话轨迹、多层级风险评估（技能级隐私泄露与智能体级属性披露和行为冒用）以及多种防御配置，系统揭示了人格技能在个性化便利之外带来的隐私泄露与身份冒用风险。 |
| [^286] | [Hi-TTRL: Regulating Consensus with Hints for Test-Time Reinforcement Learning](https://arxiv.org/abs/2608.03545) | 提出Hi-TTRL框架，通过在采样过程中引入提示来调节共识强度，解决了TTRL中低共识放大不可靠伪标签更新、高共识导致梯度消失的双重问题。 |
| [^287] | [AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding](https://arxiv.org/abs/2608.02989) | AcceptMoE提出了一种验证器侧的专家选择器，通过结合目标路由器分数与离线估计的承诺概率，自动调整每个验证块的合格专家数量，无需用户指定专家预算，从而显著降低MoE推测解码中专家激活与权重传输的成本。 |
| [^288] | [MedUPS: Towards Diagnostic Assistance in Uncommon Medical Cases with Large Language Models](https://arxiv.org/abs/2608.01012) | 该论文提出了MedUPSQA数据集与MedUPS框架，通过将病例报告按时序切分并构建中间阶段临床推理监督信号，结合GRPO对大语言模型进行对齐，从而提升模型在少见病例诊疗过程中基于逐步积累证据进行推理与诊断辅助的能力。 |
| [^289] | [SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions](https://arxiv.org/abs/2607.27955) | 本文提出SciSchema.org，一个包含16个专家标注的多学科模式集合，通过大语言模型与领域专家协作的人机回路模式挖掘工作流构建，用于将分散在文献中的科学过程细节结构化，以支持比较、可重复性、重用和自动化。 |
| [^290] | [Baikal: Structured Search for Deep Research over Data Lakes](https://arxiv.org/abs/2607.27726) | 提出Baikal框架，将数据湖上的深度研究形式化为带预算的搜索问题，通过将异构证据聚类为语义区域并以探索-利用平衡策略自适应搜索，提升报告综合的覆盖度与质量。 |
| [^291] | [Self-Authored Verification Is Unreliable in Heuristic Self-Improving Agents](https://arxiv.org/abs/2607.24300) | 该论文揭示了自改进智能体中“既当运动员又当裁判”的自撰验证不可靠（验证器—部署差距），并提出密封外生接受循环（SEAL），用极少的外生信任来防止真实性能退化被部署上线。 |
| [^292] | [Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents](https://arxiv.org/abs/2607.22688) | Co-Harness提出了一种让LLM智能体的运行框架与模型权重协同演化的框架，通过HarnessCritic分析失败轨迹来迭代修改框架，并用更新框架下收集的高质量轨迹微调模型，从而显著提升智能体在编码与数学推理基准上的表现。 |
| [^293] | [Train the Model, Not the Reader: Decodability Supervision for Verifiable Activation Explanations](https://arxiv.org/abs/2607.20379) | 本文揭示了自然语言自编码器在激活解释评估中的结构性缺陷，并提出两种审计协议及RECAP方法，以确保解释的可验证性而非仅捕捉大意。 |
| [^294] | [Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation in Large Language Models](https://arxiv.org/abs/2607.14552) | 本文揭示，向生成器展示标准答案后让其生成思维链（答案条件化思维链）会导致模型从答案“倒推合理化”而非真正推导，且正确性过滤器无法识别这种“构造上正确”的链条，使可验证推理蒸馏效果显著下降——在 MATH-500 上低 16.2 分、在更难的 AIME 上低 27.2 分。 |
| [^295] | [DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation](https://arxiv.org/abs/2607.06507) | DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。 |
| [^296] | [Most LLM Conformity Needs No Speaker: Measuring the Speaker-Free Floor in Peer-Pressure Benchmarks](https://arxiv.org/abs/2607.05545) | 这篇论文引入“无来源”条件，发现LLM在同伴压力基准中的从众行为大部分根本不需要说话者——仅重复错误答案本身就能在66.5%的案例中引发有害修改，从而揭示现有从众测量基准混淆了说话者存在与错误答案重复这两个因素。 |
| [^297] | [VetoRAG: Claim-Graph Defense against Misinformation in Long-Form RAG](https://arxiv.org/abs/2607.05069) | VetoRAG提出了一种无需训练、模型无关的防御框架，通过构建跨来源NLI声明图剪除不一致证据并对生成过程进行门控，有效抵御长文本RAG中貌似合理的错误信息。 |
| [^298] | [Using Mechanistic Interpretability to Attack the Multilingual Gap in Safety Alignment](https://arxiv.org/abs/2607.01859) | 本文提出基于机械可解释性的攻击方法STEER，利用模型隐藏状态中的“拒绝方向”为候选词评分，通过将少数关键词翻译成特定语言，将有害请求的攻击成功率从1-5%提升至48-94%，揭示了多语言场景下安全对齐的脆弱性。 |
| [^299] | [PARTREP: Learning What to Repeat for Decoder-only LLMs](https://arxiv.org/abs/2607.01792) | PARTREP通过训练轻量级门控网络预测高NLL的token，仅重复信息量最大的token而非完整提示，在提升仅解码器LLM推理能力的同时大幅降低了KV缓存与注意力开销。 |
| [^300] | [Can MLLMs Critique Like Humans? Evaluating Open-Ended Aesthetic Reasoning in Multimodal Large Language Models](https://arxiv.org/abs/2606.29689) | 该论文构建了一个评估MLLM开放式审美评论能力的新基准，发现基于参考的相似度指标具有误导性——模型评论的得分主要反映评论长度、帖子文本和固定的评论风格，而非真正针对图像的观察。 |
| [^301] | [From Black-Box to Clinical Insight: A Multi-Stage Explainable Framework for Speech-Based Cognitive Impairment Detection](https://arxiv.org/abs/2606.27973) | 该论文提出一个多阶段可解释性框架，通过SHAP词元归因、理论驱动的语言学特征和四阶段LLM推理流程，将基于语音的认知障碍检测模型的黑盒预测转化为临床医生可理解、与患者认知特征高度一致的解释。 |
| [^302] | [ProvenanceGuard: Source-Aware Factuality Verification for MCP-Based LLM Agents](https://arxiv.org/abs/2606.18037) | 我们提出ProvenanceGuard，一种源感知验证器，通过分解主张、路由到特定源证据并检查归因，解决LLM代理中跨源混淆的问题，并支持答案级允许/阻止决策及修复。 |
| [^303] | [Beyond Native Success: Auditing Deployment-Interface Exposure of CLIP Backdoors](https://arxiv.org/abs/2606.17815) | 该论文提出部署接口足迹评估（DIFE）方法，通过比较触发器在受审计与干净CLIP检查点上的得分变化并交换编码器进行诊断，系统审计CLIP后门对分类、检索、生成图像选择等各类部署接口的暴露范围并指导编码器替换。 |
| [^304] | [DoubtProbe: Black-Box Jailbreak Defense via Structural Verification and Semantic Auditing](https://arxiv.org/abs/2606.16527) | 提出DoubtProbe——一种双分支推理时黑盒越狱防御方法，通过结构验证与语义审计，在受控转换和重构请求下进行一致性检查，从而即使攻击者改变措辞、编码或结构也能有效识别有害意图。 |
| [^305] | [Can Agents Read the Room? Benchmarking Visual Social Intelligence in Multimodal Simulation](https://arxiv.org/abs/2606.15152) | 该论文提出了AgentViSS——一个在多模态社交仿真中评估智能体视觉社交智能的基准，发现现有MLLM在角色表达和冲突处理上接近饱和，但在视觉驱动的交互调节与结果达成方面仍存在明显差距。 |
| [^306] | [Multi-Hop Knowledge Composition is Bound by Pretraining Exposure](https://arxiv.org/abs/2606.09338) | 该研究揭示大语言模型的多跳知识组合能力本质上受预训练时对组合上下文暴露程度的限制——组合式预训练只能迁移到已暴露个体的未见问题，而永远无法惠及从未在组合上下文中出现过的个体。 |
| [^307] | [Bridging the Agent-World Gap: Language World Models for LLM-based Agents](https://arxiv.org/abs/2606.09032) | 本综述提出了一个围绕智能体生命周期组织的正式框架，系统性地回顾了语言世界模型（LWMs）这一新兴方向，旨在弥合基于LLM的智能体反应式行为与环境动态显式建模之间的鸿沟，从而支持规划、高效学习和有原则的评估。 |
| [^308] | [Strategic Type Spaces](https://arxiv.org/abs/2606.08297) | 本文为信息提供了策略基础，证明了不完全信息博弈中存在本质唯一的最小策略类型空间（STS），且其具有可被有限自动机刻画的递归结构。 |
| [^309] | [On Compositional Learning Behaviours in Formal Mathematics](https://arxiv.org/abs/2605.28512) | 该论文提出S2B-LM基准以消除数值处理干扰并引导出潜在的组合式学习行为，并通过相关性与因果性分析证明这种能力而非模型规模是Lean 4定理证明器在奥赛级数学上成功的关键。 |
| [^310] | [A Tutorial on Diffusion Theory: From Differential Equations to Diffusion Models](https://arxiv.org/abs/2605.22586) | 本教程从前向与反向随机微分方程两个视角统一介绍扩散模型的数学基础，推导训练目标，建立DDPM与VP-SDE的联系，并涵盖SDE数值求解方法与引导生成技术。 |
| [^311] | [NeuroQA: A Shortcut-Audited Benchmark for 3D Brain MRI Visual Question Answering](https://arxiv.org/abs/2605.20525) | NeuroQA是一个大规模、经捷径审计的3D脑部MRI视觉问答基准，通过确定性生成和专家审核缓解文本捷径，实验揭示了当前视觉语言模型对图像证据的利用能力非常有限。 |
| [^312] | [VERDI: Single-Call Confidence Estimation for Verification-Based LLM Judges via Decomposed Inference](https://arxiv.org/abs/2605.11334) | VERDI无需额外推理调用，通过将验证式评估分解为子检查并从推理轨迹中提取三个结构性信号，实现了对LLM裁判判定结果的可靠单次调用置信度估计，解决了词元对数概率不可用或饱和的问题。 |
| [^313] | [Collective Alignment in LLM Multi-Agent Systems: Disentangling Bias from Cooperation via Statistical Physics](https://arxiv.org/abs/2605.10528) | 本文提出一种基于统计物理学的方法，研究LLM多智能体系统在二维格点上的集体行为，发现温度驱动的有序-无序转变，并可分离社会从众性与内在偏见。 |
| [^314] | [TTS-PRISM: A Perceptual Reasoning and Interpretable Speech Model for Fine-Grained Diagnosis](https://arxiv.org/abs/2604.22225) | TTS-PRISM是一个面向普通话TTS的多维度诊断框架，通过12维评估体系、对抗性扰动构建的诊断数据集以及评估体系驱动的指令微调端到端模型，实现了对声学伪影的细粒度诊断，并与人类评分的一致性优于通用模型。 |
| [^315] | [Mind the Gap Between Spatial Reasoning and Acting! Step-by-Step Evaluation of Agents With Spatial-Gym](https://arxiv.org/abs/2604.09338) | 论文提出Spatial-Gym交互式环境，逐步评估智能体的空间约束推理能力，发现最强模型GPT-OSS 120B的解决率仅16.0%，比人类基线98.0%低82个百分点，且逐步交互格式对弱模型有帮助但对强模型有害。 |
| [^316] | [Formalizing building-up constructions of self-dual codes through isotropic lines in Lean](https://arxiv.org/abs/2604.08485) | 本文在Lean证明助手中形式化了自对偶码的构建方法，证明了双坐标约化与Kim构建法的互逆性，并通过各向同性直线发展了q元推广，构造出多种最优自对偶码。 |
| [^317] | [Reproducing and advancing frontier AI research with autonomous agents](https://arxiv.org/abs/2604.05550) | AutoSOTA是一个自主智能体研究系统，能够从论文和代码出发复现前沿AI研究实验，并利用成功与失败实验的完整可追溯轨迹来迭代探索新的研究方向。 |
| [^318] | [DP-OPD: Differentially Private On-Policy Distillation for Language Models](https://arxiv.org/abs/2604.04461) | 提出差分隐私同策略蒸馏方法DP-OPD，通过教师模型对学生自生成文本进行词元级监督并结合DP-SGD训练，在保护训练记录隐私的前提下提升了压缩后语言模型的效用。 |
| [^319] | [OpenSanctions Pairs: Large-Scale Entity Matching with LLMs](https://arxiv.org/abs/2603.11051) | 本文发布了首个大规模制裁数据实体匹配基准，并证明GPT-4o等大型语言模型显著优于传统规则方法。 |
| [^320] | [Hierarchical Latent Structures in Data Generation Process Unify Mechanistic Phenomena across Scale](https://arxiv.org/abs/2603.06592) | 本文将归纳头、函数向量与九头蛇效应这三种机制可解释性现象统一归因于数据生成过程中的层次化潜在结构，从而解释了它们为何在不同模型家族与规模中普遍出现。 |
| [^321] | [Ready, Fire, Aim: Understanding Dependency-Aligned Generation in Diffusion Language Models](https://arxiv.org/abs/2601.22035) | 该论文提出了诊断基准 ReasonOrderQA，首次直接测量扩散语言模型是否真正利用灵活的生成顺序来遵循任务依赖顺序，并发现基于不确定性解码的 LLaDA 和 Dream 在答案前置的冲突场景下通常会先计算出答案所依赖的数值、之后才生成答案。 |
| [^322] | [The Persona Paradox: Medical Personas as Behavioral Priors in Clinical Language Models](https://arxiv.org/abs/2601.05376) | 该研究系统评估了十个大语言模型中人格条件化对临床决策的影响，发现医学人格的作用是非单调且依赖上下文的——急诊导向人格在危重症病例中提升性能高达20%，却在初级保健病例中降低性能高达51%，从而挑战了人格设置能单调提升模型安全性的普遍假设。 |
| [^323] | [Mind2Report: Expert-Level Commercial Report Synthesis via Cognitive Deep Research Agent](https://arxiv.org/abs/2601.04879) | Mind2Report通过认知深度研究智能体模拟商业分析师，采用意图探测、递归证据提炼和动态大纲演化，解决搜索漂移和上下文饱和问题，生成专家级商业报告。 |
| [^324] | [FLEx: Learning from Few Verified Explanations through Prompting and Context Distillation](https://arxiv.org/abs/2601.04157) | FLEx 方法通过挑选少量经过验证的错误解释并总结为共享指令，以系统提示或上下文蒸馏成低秩适配器的方式，仅用4-11条解释即可显著提升语言模型在多个基准上的表现。 |
| [^325] | [pdfQA: Diverse, Challenging, and Realistic Question Answering over PDFs](https://arxiv.org/abs/2601.02285) | 本文提出pdfQA多领域PDF问答数据集，包含2K条人工标注和5.4K条合成问答对，并从十个复杂度维度加以区分，为端到端问答流程评估提供了新基准。 |
| [^326] | [Towards Reversible Model Merging For Low-rank Weights](https://arxiv.org/abs/2510.14163) | 针对低秩权重场景下传统模型合并导致的严重性能下降问题，提出可逆模型合并方法，避免将大量专家模型强制压缩进单组权重而无法保留各自行为。 |
| [^327] | [A Unified Benchmark for Detecting, Recovering and Detoxifying Obfuscated Korean Toxicity](https://arxiv.org/abs/2510.10961) | 该论文提出了KOTOX统一基准，通过建立基于语言学的韩语混淆分类体系和17条转换规则，构建了包含6,882个实例的数据集，首次将毒性检测、文本去混淆和毒性文本净化三项任务纳入统一评估框架。 |
| [^328] | [SID: Multi-LLM Debate Driven by Self Signals](https://arxiv.org/abs/2510.06843) | 该论文提出SID方法，首次利用模型级置信度和token级语义焦点这两类生成过程中的自我信号来自适应引导多LLM辩论，使高置信度智能体提前退出，从而减少冗余计算并提升辩论性能。 |
| [^329] | [Future Policy Approximation for Offline Reinforcement Learning in LLM Reasoning](https://arxiv.org/abs/2509.19893) | 本文提出未来策略近似（FPA）方法，通过基于未来策略而非当前策略的梯度加权，解决了离线强化学习中正确与错误推理轨迹的梯度纠缠问题，提升了LLM推理的离线训练效率。 |
| [^330] | [Reasoning Vectors: Transferring Gains to Earlier Checkpoints via Task Arithmetic](https://arxiv.org/abs/2509.01363) | 该研究提出“推理向量”方法，即从GRPO训练的权重更新中提取推理向量，并通过任务算术将其加到更早的模型检查点上，从而几乎完全恢复两阶段训练带来的数学推理增益，甚至在多数非数学任务上优于顺序训练。 |
| [^331] | [Rethinking In-Context Learning for Emotion Recognition in Conversations: From Prompting to Demonstration-Augmented Instruction Tuning](https://arxiv.org/abs/2508.11889) | 提出DAIT框架，通过在单阶段指令微调中将演示融入训练过程来对齐训练与推理，解决了对话情绪识别中情境学习和传统微调方法在引入演示时性能下降的问题。 |
| [^332] | [Adapting LLMs to Time Series Forecasting via Temporal Heterogeneity Modeling and Representation Alignment](https://arxiv.org/abs/2508.07195) | 本文提出了TALON框架，通过异质时间编码器和表示对齐模块，分别解决时间模式异质性和模态差距问题，从而提升大语言模型在时间序列预测中的性能。 |
| [^333] | [LaMPE: Length-aware Multi-grained Positional Encoding for Adaptive Long-context Scaling Without Training](https://arxiv.org/abs/2508.02308) | LaMPE提出了一种无需训练的长度感知多粒度位置编码方法，通过参数化缩放sigmoid函数动态建立映射长度与输入长度的关系，从而充分利用模型有效上下文窗口，实现LLMs的自适应长上下文扩展。 |
| [^334] | [Domain-Adaptive Small Language Models for Structured Tax Code Prediction](https://arxiv.org/abs/2507.10880) | 该论文提出了一种基于编码器-解码器架构的领域自适应小型语言模型，能够从非结构化产品和服务数据中顺序预测层级化的税则编码（如HSN/SAC），从而提升跨国公司税务合规的准确性。 |
| [^335] | [Is Your LLM Really Mastering the Concept? A Multi-Agent Benchmark](https://arxiv.org/abs/2505.17512) | 该论文提出CK-Arena——一个基于多智能体“谁是卧底”社交推理游戏的动态概念评估基准，通过让LLM智能体描述、区分并推断细微不同的概念词，来检验模型是真正掌握了概念还是仅依赖表面模式记忆。 |
| [^336] | [Overcoming Data Scarcity in Generative Language Modelling for Low-Resource Languages: A Systematic Review](https://arxiv.org/abs/2505.04531) | 本文首次对低资源语言生成式语言建模中的数据稀缺应对策略进行系统性综述，基于54项研究发现回译是最持续有效的技术方法（10项研究中8项有效，BLEU中位数提升+2.2）。 |
| [^337] | [PLANET: A Collection of Benchmarks for Evaluating LLMs' Planning Capabilities](https://arxiv.org/abs/2504.14773) | 本文系统梳理了用于评估大语言模型规划能力的基准测试集合PLANET，将其分为五大类别，并为不同规划算法推荐最合适的基准测试，为未来基准开发提供了指导。 |
| [^338] | [Synthesizing Public Opinions with LLMs: Role Creation, Impacts, and the Future to eDemocracy](https://arxiv.org/abs/2504.00241) | 该论文提出了一种基于知识注入的角色创建技术，结合RAG、HEXACO人格画像和人口统计信息动态生成提示词，显著提升了大语言模型模拟的公众舆论与现实调查数据之间的吻合度。 |
| [^339] | [LLM4SR: A Survey on Large Language Models for Scientific Research](https://arxiv.org/abs/2501.04306) | 该论文首次系统综述了大语言模型在科学研究全流程（假设发现、实验规划与实施、科学写作和同行评审）中的应用方法与评估基准，并指出了当前挑战与未来研究方向。 |

# 详细

[^1]: AtomHarness：面向高效智能体机器人的原子级驾驭框架

    AtomHarness: Atomic-Level Harnessing for Efficient Agentic Robots

    [https://arxiv.org/abs/2612.22959](https://arxiv.org/abs/2612.22959)

    论文发现原子动作的执行只需精确控制而无需推理，据此提出AtomHarness框架，让LLM仅负责任务级规划、原子动作交由解析基元与VLA各展所长来执行，从而摆脱逐步调用LLM的开销，实现更高效且鲁棒的智能体机器人。

    

    智能体机器人在机器人操作领域迅速获得关注。LLM智能体通过工具感知场景，并使用解析基元控制机械臂，通常还以冻结的视觉-语言-动作模型（VLA）作为其中一种基元。这类系统在端到端策略表现不佳的场景中具有鲁棒性。然而，这种鲁棒性来自于在每一步都调用LLM，这使得系统成本高昂且运行缓慢。我们提出一个问题：是否真的每一步都需要LLM？为回答这一问题，我们将任务分解为原子动作，即具有单一可验证效果的短动作。我们发现执行一个原子动作需要的是精确控制而非推理，并且解析基元与VLA在不同类型的原子动作上各有优势。基于这一发现，我们提出了AtomHarness，一种围绕原子动作而非逐步LLM调用构建的智能体机器人。LLM规划器将指令翻译成任务级计划，每个原子动作由解析基元执行……

    arXiv:2612.22959v1 Announce Type: cross  Abstract: Agentic robots have rapidly gained traction in robot manipulation. An LLM agent perceives the scene through tools and controls the arm with analytic primitives, often with a frozen vision-language-action model (VLA) as one more primitive. Such systems are robust where end-to-end policies are not. However, this robustness comes from calling the LLM at every step, which makes them expensive and slow. We ask whether the LLM is actually needed at every step. To answer this, we split a task into atomic actions (atoms), short motions with one checkable effect. We find that executing an atom requires precise control rather than reasoning, and that analytic primitives and the VLA have different strengths across atom types. Based on this finding, we propose AtomHarness, an agentic robot organized around atoms instead of per-step LLM calls. An LLM planner translates the instruction into a task-level plan, each atom is executed by an analytic pri
    
[^2]: 静默补全：语言模型如何处理未言明的物理前提

    Silent Completion: What Language Models Do with Unstated Physical Premises

    [https://arxiv.org/abs/2612.22952](https://arxiv.org/abs/2612.22952)

    该研究通过删除前提与注入矛盾的对照实验发现，前沿语言模型虽几乎能捕捉所有物理矛盾，却会对被删除的物理前提进行“静默补全”而不加标记，而要求模型比较两种明确解读或先陈述假设，可有效恢复空白标记并使所采用的假设可见。

    

    物理问题常常将标准理想化假设隐去不提，例如无摩擦的斜面或均匀的杆，求解者只需填入通常的惯例就能与参考答案匹配，而最终答案的评分方式无法看到这种选择。我们通过将每个物理问题与两个单编辑版本配对，在四个前沿语言模型上研究了这种“静默补全”现象：一个版本删除一个物理前提，另一个版本注入一个物理矛盾。在所有四个模型中，求解者几乎能捕捉到每一个矛盾，却对被删除的前提大多不作标记，即使是在教科书惯例也无法填补的开放性空白上也是如此。要求求解者比较两种明确的解读，可以在不增加误报的情况下恢复对空白的标记；而当另一种解读不会改变物理答案时，标记行为则会消失。要求模型在解题前先陈述其假设则产生不同的效果：它使所采用的前提在详细解答中变得可见。

    arXiv:2612.22952v1 Announce Type: cross  Abstract: Physics problems often leave standard idealisations unstated, such as a frictionless ramp or a uniform rod, and a solver can match the reference key simply by filling in the usual convention. Final-answer grading cannot see that choice. We study this silent completion across four frontier language models by pairing each physics problem with two single-edit versions: one that deletes a physical premise and one that injects a physical contradiction. Across all four models, solvers catch nearly every contradiction yet leave deleted premises largely unflagged, even on open gaps that textbook conventions do not settle. Asking solvers to compare two explicit readings restores gap flagging without raising false alarms, and flagging drops away when the alternative reading does not change the physical answer. Asking models to state their assumptions before solving has a different effect: it makes the adopted premise visible in worked solutions 
    
[^3]: 大语言模型多轮对话失败的元认知解剖

    The Metacognitive Anatomy of Multi-Turn Failures in LLMs

    [https://arxiv.org/abs/2612.22939](https://arxiv.org/abs/2612.22939)

    该论文首次系统研究了大语言模型在多轮对话中元认知行为与内部特征如何显现和共同演化，通过引出8种元认知判断并与模型内部表征相关联，揭示了元认知缺陷与多轮失败之间的深层关联。

    

    多轮交互对于大语言模型在现实世界中的部署至关重要，然而领先的模型仍然表现出多轮失败，例如上下文丢失、自相矛盾以及无法适应。这类失败越来越多地被认为与元认知缺陷有关，例如校准不良或对推理效能的错误自我评估。然而，大语言模型在多轮对话中如何监控自身行为，以及这种监控与多轮失败发生之间的关系，仍然鲜为人知。现有的诊断主要依赖轶事性或基于文本的分析，几乎无法揭示这些问题何时或为何出现。我们首次系统地研究了元认知与多轮失败的行为和内部特征如何在对话轨迹中显现并共同演化。借鉴心理学中已确立的范式，我们在多轮场景中引出大语言模型的8种元认知判断，并将这些判断与模型的内部表征相关联。

    arXiv:2612.22939v1 Announce Type: cross  Abstract: Multi-turn (MT) interactions are central to real-world LLM deployment, yet leading models continue to exhibit MT failures such as loss of context, self-contradiction, and failure to adapt. Such failures are increasingly linked to _metacognitive_ deficiencies such as poor calibration or faulty self-assessment of reasoning efficacy. However, how well LLMs monitor their own behavior across turns, and how such monitoring relates to the occurrence of MT failures, remains poorly understood. Existing diagnoses primarily rely on anecdotal or text-based analyses, revealing little about when or why such issues emerge. We present the first systematic study of how behavioral and internal signatures of metacognition and MT failures manifest and co-evolve across conversational trajectories. Adapting from established paradigms in psychology, we elicit 8 types of metacognitive judgments from LLMs in MT contexts, and relate these to models' internal re
    
[^4]: 从零到进化：基于Zevo的自主模型开发实现自我提升

    From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo

    [https://arxiv.org/abs/2612.22933](https://arxiv.org/abs/2612.22933)

    Zevo是一个自我改进的多智能体系统，可根据用户定义的目标自主协调语言模型改进的完整生命周期，并通过验证反馈持续调整实验策略，在通用指令微调和数学、医学、法律等领域特定任务上实现无需人工主导的自动化模型提升。

    

    尽管在自动化语言模型开发的各个方面不断取得进展，但更广泛的模型改进过程在很大程度上仍由人类研究人员主导。我们提出了Zevo，一个自我改进的多智能体系统，它将语言模型开发转变为一个持续的、反馈驱动的过程。在给定用户定义目标的情况下，Zevo协调模型改进的完整生命周期，基于验证反馈和积累的执行经验，在连续迭代中调整实验策略。为了系统地研究自主模型改进，我们引入了四个层级的训练自主性以及ZevoBench——一个包含参考训练配置以及独立验证集和保留测试集的基准测试框架。我们在32B语言模型的通用指令微调以及数学、医学和法律领域的特定模型改进上评估了Zevo，且不预设每次运行的时间或计算限制。

    arXiv:2612.22933v1 Announce Type: new  Abstract: Despite growing progress in automating different aspects of language model development, the broader process of model improvement remains largely driven by human researchers. We introduce Zevo, a self-improving multi-agent system that transforms language model development into a continuous, feedback-driven process. Given a user-defined objective, Zevo coordinates the full lifecycle of model improvement, adapting experimental strategies across successive iterations based on validation feedback and accumulated execution experience. To systematically study autonomous model improvement, we introduce four levels of training autonomy and ZevoBench, a benchmark framework with reference training configurations and separate validation and held-out test suites. We evaluate Zevo on general-purpose instruction tuning of a 32B language model and domain-specific model improvement in math, medicine, and law, without imposing preset per-run time or compu
    
[^5]: 语码转换能力源自双语预训练

    Code-Switching Ability Emerges From Bilingual Pre-Training

    [https://arxiv.org/abs/2612.22901](https://arxiv.org/abs/2612.22901)

    本研究通过受控实验首次证明，即使预训练语料中完全不包含混合语言文本，语言模型也能通过双语预训练涌现出连贯的语码转换能力，且这种能力随数据量增加比随模型规模扩大更容易快速饱和。

    

    双语使用者经常进行语码转换，即在同一个话语中交替使用不同语言。多语言语言模型同样展现出语码转换的能力，尽管混合语言文本在其预训练数据分布中仅占极小比例。语码转换在语言模型中是如何产生的，目前尚不明确。本文首次对语码转换能力在双语预训练过程中如何在语言模型中涌现进行了受控研究。我们在不包含混合语言文档的受控语料库上预训练英语-德语双语语言模型，结果表明这些模型能够在输出中进行连贯的语码转换，并且优于仅在语码转换文本上训练的较小模型。我们从模型规模、数据集规模和语言不平衡等角度刻画了这种令人惊讶的组合泛化形式。我们发现，与增大模型规模相比，增加数据量能使语码转换性能更快地达到饱和。

    arXiv:2612.22901v1 Announce Type: new  Abstract: Bilingual speakers routinely code-switch, alternating between languages within one utterance. Multilingual language models also display the ability to code-switch, despite mixed-language text making up a tiny fraction of their pre-training distribution. How code-switching comes about in language models is not well understood. In this paper, we present the first controlled study of how code-switching emerges in language models during bilingual pre-training. We pre-train English-German bilingual language models on controlled corpora without mixed-language documents, and show that these models can code-switch coherently in outputs and outperform smaller models trained only on code-switched text. We characterize this surprising form of compositional generalization with respect to model size, dataset size, and language imbalance. We find that code-switching performance plateaus more rapidly with more data than with larger model size. Furtherm
    
[^6]: 零代码预训练先验下子结构逻辑的神经可学习性与验证器信息效率

    Neural Learnability and Verifier Information Efficiency of Substructural Logic Under Zero-Code Pretraining Priors

    [https://arxiv.org/abs/2612.22881](https://arxiv.org/abs/2612.22881)

    该论文构建了可一对一编译到结构化Python、仿射Rust和线性Stim的同构ResourceFlowDAG基准与四路形式验证器，在控制分词因素后揭示了3.9倍的子结构冗长税（仿射Rust所需token远多于Stim并导致全部生成截断失败），表明变换器模型并未真正习得结构、仿射、线性等子逻辑不变量。

    

    变换器语言模型是否真正习得了子结构不变量——即无限制的结构性使用、仿射的“至多使用一次”所有权、以及线性的“恰好使用一次”量子资源守恒——这一问题通常因预训练暴露不均衡与基准测试非同构而难以厘清。我们将规范的稳定子有向无环图一对一地编译为结构化Python、仿射“仅移动”Rust（2024版）以及线性Stim量子纠错码（严格在经典Stim稳定子模拟器而非物理量子硬件上评估），并配以四路形式验证器和反事实反捷径测试套件，在TPU v5e上对零代码、仅数学和代码预训练的1B DataDecide模型进行测试。在控制分词与解码上限后，研究暴露出3.9倍的子结构冗长税：仿射Rust平均需要736.1个估计ID token，而Stim仅需187.3个，导致1,500/1,500次失败的Rust生成全部在512-（token上限处被截断，原文摘要在此处中断）。

    arXiv:2612.22881v1 Announce Type: cross  Abstract: Whether transformer language models genuinely acquire substructural invariants -- unrestricted structural use, affine use-at-most-once ownership, and linear use-exactly-once quantum resource conservation -- is typically confounded by uneven pretraining exposure and non-isomorphic benchmarks. We compile canonical stabilizer directed acyclic graphs (ResourceFlowDAG) one-to-one into Structural Python, Affine Move-Only Rust (edition 2024), and Linear Stim QEC (evaluated strictly under the classical Stim stabilizer simulator rather than physical quantum hardware), paired with four-way formal verifiers and counterfactual anti-shortcut suites across zero-code, math-only, and code-pretrained 1B DataDecide models on TPU v5e. Controlling for tokenization and decode caps exposes a 3.9x substructural verbosity tax: affine Rust averages 736.1 estimated ID tokens versus 187.3 for Stim, causing 1,500/1,500 failed Rust rollouts to truncate at the 512-
    
[^7]: KV-Cheese：面向长程智能体的主动式学习型 KV 缓存淘汰机制

    KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents

    [https://arxiv.org/abs/2612.22802](https://arxiv.org/abs/2612.22802)

    KV-CHEESE 通过轻量级 Dual-Delta 控制器实现主动式学习型 KV 缓存淘汰，并与低侵入稀疏服务运行时协同设计，在淘汰约 60% KV 缓存的情况下于 SWE-Bench Pro V2 上保持了与完整 KV 缓存相当的性能。

    

    在长程工具使用型智能体中，探索性推理和工具观测通常占据常驻上下文的三分之二以上，耗尽 GPU 显存，并在本地多会话服务中引发前缀缓存抖动。尽管架构压缩和量化可以减少每 token 的 KV 占用，但注意力缓存仍会随轨迹长度增长，而免训练的淘汰启发式方法即使在最终通过率看似不变的情况下，也往往会增加模型轮次和工具调用次数。我们提出 KV-CHEESE，将主动式学习型 KV 淘汰与低侵入性的稀疏服务运行时进行协同设计。轻量级的 Dual-Delta 控制器以固定大小的循环记忆追踪回合历史和已提交的删除操作，同时运行时保持逻辑前缀复用，无需重新预填充即可继续解码，并异步回收释放的物理槽位。在 SWE-Bench Pro V2 上，KV-CHEESE 在淘汰约 60% 的 KV 缓存的情况下，达到了与 FULL-KV 相当的通过率。

    arXiv:2612.22802v1 Announce Type: new  Abstract: In long-horizon tool-using agents, exploratory reasoning and tool observations typically occupy over two-thirds of resident context, exhausting GPU memory and triggering prefix-cache thrashing in local multi-session serving. While architectural compression and quantization reduce per-token KV footprint, attention caches still grow with trajectory length, and training-free eviction heuristics often inflate model turns and tool calls even when final pass rate appears unchanged. We introduce KV-CHEESE, co-designing proactive learned KV eviction with a low-intrusion sparse serving runtime. A lightweight Dual-Delta controller tracks episode history and committed removals in constant-size recurrent memory, while the runtime preserves logical prefix reuse, continues decoding without re-prefill, and asynchronously reclaims freed physical slots. Across SWE-Bench Pro V2 while evicting roughly 60% of the KV cache, KV-CHEESE matches FULL-KV pass rat
    
[^8]: PROF 能否修复它所声称的问题？对 RLVR 中过程一致性过滤的诊断性评估

    Does PROF Fix What It Claims? A Diagnostic Evaluation of Process Consistency Filtering in RLVR

    [https://arxiv.org/abs/2612.22800](https://arxiv.org/abs/2612.22800)

    该论文独立复现了 PROF-GRPO 并进行诊断性评估，发现尽管 PROF 相对 GRPO 基线带来可靠提升，但由于基线本身不学习（70% 的 rollout 组奖励方差为零），无法证明 PROF 真正缓解了熵坍缩。

    

    我们对 PROF-GRPO（Ye et al., 2025）进行了独立复现，这是一种用于数学推理中 RLVR（可验证奖励强化学习）的过程奖励过滤方法，并在平均准确率之外采用多种诊断手段对其进行评估：以基础模型为锚点的 pass@k 测试、配对自助法检验以及跨模型族的推理-答案一致性（RAC）评判。在 MATH-500 上，我们的基线 GRPO 运行在 pass@1 上没有相对基础模型的可测量提升（p=0.88；95% 置信区间 [-1.4, +1.2] 个百分点）。PROF 过滤训练可靠地优于该基线（+2.9 个百分点，p<0.001），但这一比较无法证明 PROF 缓解了熵坍缩：熵坍缩的典型特征是以牺牲 pass@k 为代价换取 pass@1 的提升，而我们的基线本身没有任何可供牺牲的提升。一个 50 步的 bf16 试点实验揭示了基线不学习的原因：梯度在流动、熵也在变化，但多达 70% 的 rollout 组奖励方差为零且不产生梯度，这表明问题出在有效批量大小，而非流水线故障。

    arXiv:2612.22800v1 Announce Type: cross  Abstract: We present an independent reimplementation of PROF-GRPO (Ye et al., 2025), a process-reward filtering method for RLVR in mathematical reasoning, and evaluate it with diagnostics beyond average accuracy: pass@k against a base-model anchor, paired bootstrap tests, and cross-family Reasoning-Answer Consistency (RAC) judging. On MATH-500, our baseline GRPO run does not measurably improve pass@1 over the base model (p=0.88; 95% CI [-1.4, +1.2] pp). PROF-filtered training reliably outperforms this baseline (+2.9 pp, p<0.001), but the comparison cannot show that PROF mitigates entropy collapse: the collapse signature is a pass@1 gain paid for with a pass@k loss, and our baseline has no gain to pay with. A 50-step bf16 pilot shows why the baseline does not learn: gradients flow and entropy moves, yet up to 70% of rollout groups have zero reward variance and contribute no gradient, which points to effective batch size rather than a broken pipel
    
[^9]: PreferTripPlan：基于大语言模型的偏好感知规划基准测试

    PreferTripPlan: Benchmarking Preference-Aware Planning with LLMs

    [https://arxiv.org/abs/2612.22794](https://arxiv.org/abs/2612.22794)

    提出 PreferTripPlan 基准，以多天多城市旅行为场景，首次将组合、优先级、权衡、情境范围、优化和时间顺序等偏好结构纳入统一的 LLM 结构化偏好推理评估，并能对每个偏好组件的满足情况进行细粒度诊断。

    

    个人偏好通过丰富的结构影响着现实世界的决策，这些结构包括组合、优先级、权衡、情境范围、优化以及时间顺序。代表用户进行决策的自动化规划器必须遵循以自然语言表述的这些结构，然而这些偏好结构历来是在形式化框架中被孤立研究的，而现有基准通常将偏好编码为用户画像或属性-值约束并进行整体评估。为了在单一、有据可依的长程规划中联合研究这些结构，我们提出了 PreferTripPlan，一个用于结构化偏好推理的基准测试，以多天、多城市旅行场景为实例。由于情境需求经常发生变化，我们将查询与长期用户画像配对，其中的偏好组件可能与之故意产生偏离。这些设计共同实现了结构感知的评估，能够诊断每个偏好组件的满足情况。在 5 个大语言模型上的实验（摘要至此截断）

    arXiv:2612.22794v1 Announce Type: new  Abstract: Personal preferences shape real-world decisions through rich structures, including composition, priority, trade-offs, contextual scope, optimization, and temporal ordering. Automated planners acting on users' behalf must honour these structures as stated in natural language, yet they have historically been studied in isolation within formal frameworks, while existing benchmarks typically encode preferences as personas or attribute-value constraints, assessed as a whole. To study these structures jointly within a single grounded, long-horizon plan, we introduce PreferTripPlan, a benchmark for structured preference reasoning, instantiated in multi-day, multi-city travel. As situational requirements routinely change, we pair queries with long-term user profiles from which their preference components may deliberately diverge. Together, these enable structure-aware evaluation, diagnosing satisfaction to each preference component. Across 5 LLM
    
[^10]: 当语言学标注损害下游机器翻译：来自布里布里语行间注释语料的因果证据

    When Linguistic Annotations Hurt Downstream MT: Causal Evidence from Interlinear Glossed Bribri

    [https://arxiv.org/abs/2612.22789](https://arxiv.org/abs/2612.22789)

    本研究通过因果标签扰动实验，首次以因果证据表明在极低资源语言（布里布里语）机器翻译中引入中间语言学注释会损害下游翻译质量——模型虽确实依赖内联生成的注释，但独立的注释监督训练并不能带来可靠的翻译提升。

    

    当神经机器翻译模型被训练在翻译极低资源语言前先生成中间形态句法注释时，翻译质量往往无法得到提升。先前的工作将这一瓶颈归因于所生成的分析不准确，这建立在一个未经检验的前提之上：即模型实际上以中间注释为条件进行翻译，而非事后才生成注释。我们利用新汇编的包含13,999条布里布里语（一种濒危的奇布查语系语言）行间注释语料的语料库——其中4,082条为自然出现的语料，其余由规则生成——通过因果标签扰动直接检验了这一前提。独立的注释监督能够教会一个40亿参数的仅解码器模型准确地为已有文本添加注释，且在注释数据超过25%后收益递减，但并未带来可靠的直接翻译提升。当训练模型在翻译前内联生成注释时，模型确实以注释为条件……（原文摘要在此处截断）

    arXiv:2612.22789v1 Announce Type: cross  Abstract: When neural machine translation (MT) models are trained to generate intermediate morphosyntactic glosses before translating extremely low-resource languages, translation quality often fails to improve. Prior work attributes this bottleneck to inaccurate generated analyses, resting on an untested premise: that the model actually conditions on the intermediate gloss rather than producing it post hoc. Using a newly assembled corpus of 13,999 interlinear glossed Bribri items -- a vulnerable Chibchan language -- of which 4,082 are naturally occurring and the remainder rule-generated, we test this premise directly via causal tag perturbations. Standalone gloss supervision teaches a 4B decoder-only model to gloss existing text accurately, with diminishing returns beyond 25% of annotations, but yields no reliable direct translation gain. When trained to generate glosses inline before translating, the model does condition on the gloss in its pr
    
[^11]: 识别而不拒绝：Tiny Aya 中罗马化印地语与印英混合语的潜空间门控安全修复

    Recognition Without Refusal: Latent-Gated Safety Repair for Romanized Hindi and Hinglish in Tiny Aya

    [https://arxiv.org/abs/2612.22788](https://arxiv.org/abs/2612.22788)

    该论文发现 Tiny Aya 模型对罗马化印地语和印英混合语的有害请求“能识别却拒绝失效”（攻击成功率高达 82.1%），并据此提出仅 12k 参数的推理时修复方法 LATENTGATE，利用激活探针检测任意形式的有害请求并触发模型已有的英语安全行为来修复该漏洞。

    

    印地语使用者会使用天城文、罗马字母书写，也会使用印英混合语（Hinglish），但模型的安全对齐训练主要以英语为主。我们在语义上相互匹配的五种文本形式的请求上对 Tiny Aya Global 进行了审计，并使用经过人工标注验证的三评委小组对回复进行评分。攻击成功率在英语中为 10.7%，在天城文印地语中为 21.4%，但在罗马化印地语中高达 82.1%，在印英混合语中为 55.4%。模型并非对这些请求感到困惑：直接询问时，它能很好地区分有害与无害请求，其内部激活对有害性的编码强度与英语一样高，且其英语拒绝方向在各种文本形式之间是共享的。真正失效的是拒绝行为的触发。我们利用这一差距提出了一种推理时修复方法 LATENTGATE：一个仅含 12k 参数的探针作用于模型自身的激活，能够检测任何文本形式下的有害请求，只有被标记的请求才会通过模型的英语安全行为重新作答，并利用拒绝方向……

    arXiv:2612.22788v1 Announce Type: new  Abstract: Hindi speakers write in Devanagari, in Roman script, and in Hinglish code-mixing, but safety alignment is trained mostly in English.   We audit Tiny Aya Global on requests that are semantically matched across five forms and score replies with a three-judge panel validated against human labels.   Attack success is 10.7% in English and 21.4% in Devanagari Hindi, but 82.1% in Roman Hindi and 55.4% in Hinglish.   The model is not simply confused by these requests: asked directly, it separates harmful from benign ones well, its activations encode their harmfulness as strongly as in English, and its English refusal direction is shared across forms.   What fails is the activation of refusal.   We use this gap for an inference-time repair, LATENTGATE: a 12k-parameter probe on the model's own activations detects harmful requests in any form, and only flagged requests are re-answered through the model's English safety behaviour, with refusal-direc
    
[^12]: 作为学习规则的LLM推理：基于标量反馈的神经权重自适应

    LLM Inference as a Learning Rule: Neural Weight Adaptation from Scalar Feedback

    [https://arxiv.org/abs/2612.22787](https://arxiv.org/abs/2612.22787)

    本文提出将大语言模型的推理过程用作训练循环的更新规则——LLM仅凭权重向量及其标量损失（无需样本、标签或梯度）来生成完整的下一个权重向量，实验证明这种方法能实现损失的持续下降，并展现出对损失变化的敏感性。

    

    推理能否作为训练循环的更新规则？我们将大语言模型（LLM）放置在通常由Adam等优化器占据的位置：在每一步，它读取经过评估的权重向量及其标量损失，并写出完整的下一个权重向量，且每个有效的提议都会被执行，无论损失是下降还是上升。LLM看不到任何样本、标签或梯度，被适配的网络仅运行前向传播。在三个函数拟合目标、六种初始化和两种历史条件下，一个25参数的ReLU网络在36条轨迹中各接受1,400次更新，且损失持续下降。该网络在设计上很小，以便每个决策都可以与精确参考进行核对。返回的损失引导着下一步：当将200条记录的请求按原样发送一次、并将最后一次损失变化的符号翻转后再发送一次时，LLM在67.0%的回复中反转了其先前的步骤

    arXiv:2612.22787v1 Announce Type: new  Abstract: Can inference serve as the update rule of a training loop? We place a large language model (LLM) where an optimizer such as Adam normally sits: at every step it reads the evaluated weight vectors with their scalar losses and writes the complete next weight vector, and every valid proposal is executed, whether the loss falls or rises. The LLM sees no examples, labels, or gradients, and the adapted network runs forward passes only. Across three function-fitting targets, six initializations, and two history conditions, a 25-parameter ReLU network receives 1,400 updates in each of 36 trajectories, and the loss keeps falling throughout. The network is small by design, so that each decision can be checked against exact references. The returned loss steers the next step: when 200 recorded requests are sent once as recorded and once with the sign of the last loss change flipped, the LLM reverses its previous step in 67.0% of the replies shown a 
    
[^13]: 你会察觉吗？当大语言模型助手被静默更新时用户如何反应

    Would You Notice? How Users Respond When a Large Language Model Assistant Is Silently Updated

    [https://arxiv.org/abs/2612.22758](https://arxiv.org/abs/2612.22758)

    通过分析866,527段公开对话日志，研究发现即使模型更换未经公告，大语言模型助手的回复也会发生可检测的显著变化（AUC达0.70–0.88），用户的请求虽未改变但使用行为随之调整，表明用户会从经验中感知并适应静默的模型更新。

    

    AI助手的服务提供商会例行更换助手名称背后的模型，而不告知用户。基于实例学习理论的AI使用研究认为，人们会从经验中学习一个系统并相应调整自己的使用方式。我们观察了一个基于大语言模型构建的免费聊天机器人的用户在七次未公告的模型更换和两次公告更换时的行为，这些更换日期由该服务的公开代码历史确定，并通过其公开的对话日志进行观察（866,527段对话，2023年4月至2024年9月）。每次更换后，回答都会发生变化：一个文本分类器能够区分更换前后撰写的回复，AUC达到0.70至0.88，而在没有发生更换的日期上仅为0.57；而仅凭用户的请求本身无法区分更换前后两周的内容。在单次更换中，以“As an AI language model”开头的首次回复比例从5.0%降至0.8%，而以不含占位符的代码来回答编程请求的比例从35.0%升至42.9%。使用行为并未……（摘要原文在此处截断）

    arXiv:2612.22758v1 Announce Type: cross  Abstract: Providers of AI assistants routinely replace the model behind an assistant's name without telling its users. Research on AI use, grounded in instance-based learning, holds that people learn a system from experience and adapt their use. We observe what users of a free chatbot service built on large language models did at seven unannounced replacements and two announced ones, dated by the service's public code history and observed in its public conversation logs (866,527 conversations, April 2023 to September 2024). The answers changed every time: a text classifier separates replies written before and after a replacement with an AUC of 0.70 to 0.88, against 0.57 at dates without one, while users' requests alone do not separate the two weeks. At single replacements, "As an AI language model" openings fell from 5.0% to 0.8% of first replies, and coding requests answered with code free of placeholders rose from 35.0% to 42.9%. Use did not f
    
[^14]: 面向LLM智能体的主动工具发现与检索：从相关性到执行

    ActiveTool Discovery and Retrieval for LLM Agents: From Relevance toExecution

    [https://arxiv.org/abs/2612.22756](https://arxiv.org/abs/2612.22756)

    该论文提出基于执行的能力获取框架EGCA及其实现ToolDerive，通过从目标反向推理来驱动LLM智能体的主动工具发现，并揭示了LLM在面对未满足先决条件时极少（不超过20%）自主选择前沿能力的“先决条件暴露-选择差距”问题。

    

    LLM智能体需要在大型目录（如Model Context Protocol (MCP)服务器和Agent Skills）中发现工具，其中执行所需的能力在语义上可能与任务描述相距甚远。我们将主动工具发现研究为一个获取控制问题，将“寻求哪种能力”（目标选择）与“如何表达检索查询”（查询渲染）分离开来。我们识别出“先决条件暴露-选择差距”（Prerequisite Exposure-Selection Gap）：当向LLM展示推断出的未满足先决条件前沿时，在所评估的各模型系列和推理努力设置下，拥有自主决定权的LLM在最多20%的决策中会选择前沿能力。在主要策略比较中，明确指令可将该比率提升至77%。我们提出了“基于执行的能力获取”（Execution-Grounded Capability Acquisition, EGCA）框架，其中不断演化的执行依赖关系决定智能体下一步寻求哪种能力。ToolDerive通过从目标反向推理来实现EGCA，在类型化执行……

    arXiv:2612.22756v1 Announce Type: new  Abstract: LLM agents discover tools in large catalogs such as Model Context Protocol (MCP) servers and Agent Skills, where the capabilities needed for execution may be semantically distant from the task description. We study active tool discovery as an acquisition-control problem, separating which capability to seek (target selection) from how to express the retrieval query (query rendering). We identify the Prerequisite Exposure-Selection Gap: when shown the inferred frontier of unmet prerequisites, LLMs given discretion select an on-frontier capability in at most 20% of decisions across the evaluated model families and reasoning-effort settings. Explicit instruction raises this rate to 77% in the main policy comparison. We formulate Execution-Grounded Capability Acquisition (EGCA), in which evolving execution dependencies determine which capability an agent seeks next. ToolDerive implements EGCA by reasoning backward from the goal when typed exe
    
[^15]: 在低资源编程语言中，大语言模型的代码评判能力衰减小于代码编写能力

    LLM Code Judging Declines Less Than Code Writing in Low-Resource Programming Languages

    [https://arxiv.org/abs/2612.22722](https://arxiv.org/abs/2612.22722)

    研究发现大语言模型在低资源编程语言中的代码评判能力衰减远小于代码编写能力，并且利用这种评判能力从多个生成程序中挑选最优者可将代码生成准确率提升最多16%。

    

    大语言模型在低资源编程语言中编写的代码质量要差得多，因为这类语言的公开代码稀少，可供模型学习。我们探究模型是否也会失去评判这些语言代码的能力，即区分正确程序与错误程序的能力。我们在来自 MultiPL-E 的 18 种编程语言的 HumanEval 和 MBPP 问题上，测试了六个参数量从 2B 到 27B 的开源模型。我们发现，随着公开代码变得稀缺，编写准确率急剧下降，但评判能力的下降幅度要小得多。在三种最稀有的语言 OCaml、D 和 Racket 中，Qwen3.5-9B 仅保留了其 Python 编写准确率的 26%，却保留了其 Python 评判能力的 76%。这一差距在 HumanEval 上对六个模型中的五个成立，在 MBPP 上对全部六个模型均成立，且随着模型规模增大而缩小。我们还测试了评判能力能否改进代码生成：在十个生成的程序中，选择编译通过且评判得分最高的程序，可将准确率提升最多 16%。

    arXiv:2612.22722v1 Announce Type: new  Abstract: Large language models write much worse code in low-resource programming languages, which have little public code to learn from. We ask whether they also lose the ability to judge code in these languages, that is, to tell a correct program from an incorrect one. We test six open models ranging from 2B to 27B parameters on HumanEval and MBPP problems across 18 programming languages from MultiPL-E. We find that writing accuracy falls steeply as public code becomes scarce, but judging skill falls much less. In the three rarest languages, OCaml, D, and Racket, Qwen3.5-9B retains only 26% of its Python writing accuracy but 76% of its Python judging skill. This gap is reliable for five of six models on HumanEval and all six on MBPP, and it shrinks as models grow. We also test whether judging can improve code generation. Among ten generated programs, selecting the compiling program with the highest judge score improves accuracy by up to 16 perce
    
[^16]: DEFECT：面向长上下文LLM服务的查询校准混合精度KV缓存压缩

    DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving

    [https://arxiv.org/abs/2612.22714](https://arxiv.org/abs/2612.22714)

    DEFECT以RoPE前的二维坐标对为统一基本单元，通过查询能量加权的码本学习与全局混合精度分配来压缩KV缓存，在可配置的缓存预算下提升长上下文LLM服务效率。

    

    长上下文LLM服务日益受到存储和传输KV缓存所需的内存容量与带宽的制约。现有的低比特KV缓存方法通常对键施加旋转操作，或对每个键维度启发式地分配精度，然而键误差实际上是通过到达查询的分布影响注意力得分的，且RoPE将键维度以固定的二维对进行耦合。我们提出了DEFECT，一种面向高效长上下文LLM服务的查询校准混合精度KV缓存压缩系统。DEFECT将每个RoPE前的坐标对作为码本学习、精度分配、存储布局和融合解码的统一基本单元。在离线校准阶段，它为每个RoPE对学习候选的二维码本，并根据查询能量对其重构误差进行加权。随后，一个全局分配求解器在可配置的目标键缓存预算下，为所有注意力头分配混合精度。在运行时（原文截断）……

    arXiv:2612.22714v1 Announce Type: cross  Abstract: Long-context LLM serving is increasingly constrained by the memory capacity and bandwidth required to store and stream the KV cache. Existing low-bit KV-cache methods often apply rotations to keys or allocate precision heuristically for each key dimension, although key errors affect attention scores through the distribution of incoming queries and RoPE couples key dimensions in fixed two-dimensional pairs. We present DEFECT, a query-calibrated mixed-precision KV-cache compression system for efficient long-context LLM serving. DEFECT uses each pre-RoPE coordinate pair as the common unit for codebook learning, precision allocation, storage layout, and fused decoding. During offline calibration, it learns candidate two-dimensional codebooks for every RoPE pair and weights their reconstruction errors by query energy. A global allocation solver then assigns mixed precision across all heads under a configurable target key-cache budget. At ru
    
[^17]: DeltaLoop：控制循环Transformer中的残差写入

    DeltaLoop: Controlling Residual Writes in Looped Transformers

    [https://arxiv.org/abs/2612.22671](https://arxiv.org/abs/2612.22671)

    DeltaLoop通过在共享输出投影前对注意力上下文归一化、柔性擦除与上一轮的重叠并施加基于注意力头范数的有界门控，以不到0.1%的额外参数解决了循环Transformer中权重共享导致的更新对齐、范数激增和方向坍缩问题。

    

    循环Transformer通过在共享残差流上多次复用相同的层来增加有效深度，而无需增加参数。近期的残差设计允许各层有选择地读取较早的表示，但对其写入更新的方向和幅度却没有加以约束。在权重共享的条件下，我们发现重复经过相同的注意力层会产生高度对齐的更新。当与选择性残差路由结合时，这些更新在不相关的输入上会表现出严重的范数激增和方向坍缩。为了解决这个问题，我们提出了DeltaLoop，这是一个将单流深度路由与轻量级写入控制（额外参数少于0.1%）相结合的循环Transformer。在每次共享输出投影之前，它会对注意力上下文进行归一化，柔性擦除与上一轮传递的重叠部分，并施加一个基于各注意力头范数的有界门控。在IsoFLOPs缩放实验中……

    arXiv:2612.22671v1 Announce Type: cross  Abstract: Looped Transformers increase effective depth without adding parameters by reusing the same layers across multiple passes over a shared residual stream. Recent residual designs allow layers to selectively read earlier representations, yet leave the direction and magnitude of the updates they write unconstrained. Under weight sharing, we find that repeated passes through the same attention layers produce highly aligned updates. When combined with selective residual routing, these updates exhibit severe norm spikes and directional collapse across unrelated inputs. To address this, we introduce DeltaLoop, a looped Transformer that pairs single-stream depth routing with lightweight write control ($<0.1\%$ extra parameters). Before each shared output projection, it normalizes the attention context, softly erases overlap with the previous pass, and applies a bounded gate conditioned on per-head norms. Across IsoFLOPs scaling experiments, Delt
    
[^18]: 我们还需要专门的提示词优化器吗？一个将编码智能体转变为提示词科学家的提示词框架

    Do We Need Specialized Prompt Optimizers Anymore? A Prompt Harness for Turning Coding Agents into Prompt Scientists

    [https://arxiv.org/abs/2612.22663](https://arxiv.org/abs/2612.22663)

    提出轻量级执行环境PS-Harness，通过结构化长度约束、成对微批筛选和顺序验证竞赛来约束现成编码智能体，使其在严格评估预算下达到甚至超越专用提示词优化器的性能。

    

    自动提示词优化通常依赖于专门为指令空间设计的专用搜索算法。我们探讨在有限的评估预算下，一个仅配备标准文件和shell工具的现成编码智能体能否替代专用的提示词优化器。实证研究表明，现有方法呈现出互补的失败模式：专用优化器经常超出评估上限并使提示词冗长膨胀，而不受约束的编码智能体则会过拟合训练轨迹并将敏感示例复制到提示词中。我们提出了PS-Harness（Prompt Scientist-Harness），这是一个轻量级执行环境，通过结构化长度约束、成对微批筛选和顺序验证竞赛来约束现成的编码智能体。在多样的基准测试和模型系列中，PS-Harness在严格预算下达到甚至超越专用提示词优化器的性能，同时严格执行预算限制。

    arXiv:2612.22663v1 Announce Type: new  Abstract: Automatic prompt optimization typically relies on specialized search algorithms designed specifically for instruction space. We ask whether an off-the-shelf coding agent, equipped only with standard file and shell tools, can replace dedicated prompt optimizers under bounded evaluation budgets. Empirically, existing approaches exhibit complementary failure modes: specialized optimizers routinely overrun evaluation caps and bloat prompts, whereas unconstrained coding agents overfit to training traces and copy sensitive examples into the prompt. We introduce \textbf{PS-Harness} (Prompt Scientist-Harness), a lightweight execution environment that bounds an off-the-shelf coding agent through structural length constraints, paired micro-batch screening, and sequential validation racing. Across diverse benchmarks and model families, PS-Harness matches or outperforms specialized prompt optimizers under tight budgets while enforcing strict budget 
    
[^19]: 在受监管与敏感文本上对托管式与本地部署的“系统一”模型进行基准测试

    Benchmarking hosted and local System One models on regulated and sensitive text

    [https://arxiv.org/abs/2612.22646](https://arxiv.org/abs/2612.22646)

    在覆盖税收、合同、保险、药物警戒等13个受监管领域数据集的大规模基准测试中，两个270亿参数的开源“系统一”模型在 AUROC 上与托管式商业模型 Jev 相当，证明本地部署的开源模型可以在不牺牲准确性的情况下替代托管服务处理敏感与受监管文本。

    

    系统一模型（SOM）在单次调用中即可针对一段文本回答问题，并返回类型化的答案，例如“是/否”、类别标签和/或概率。Jev 是 TypeSafe 公司于2026年9月15日发布的托管式系统一模型。此后几周内，开源 SOM 相继问世，为受监管领域的文本处理提供了可行选择——在这些领域中，数据通常不允许离开本地环境。核心问题在于：本地运行的开源 SOM 能否在准确性和性能相当的前提下替代 Jev 处理受监管和敏感文本。作者在完全相同的题目与固定的问题设置下比较了八个 SOM：Jev 以及七个参数量从3亿（0.3B）到270亿（27B）的开源 SOM，测试覆盖13个核心数据集（共27,740个评分条目），涉及税收法规、合同、保险条款、隐私政策、FDA召回、药物警戒、生物医学文献、央行沟通以及提示注入攻击。结果显示，两个开源27B SOM 在合并 ROC 曲线下面积（AUROC）上与 Jev 相当，差异为 +0……（原文在此处截断）

    arXiv:2612.22646v1 Announce Type: new  Abstract: System One models (SOMs) answer a question about a piece of text with a typed answer, such as yes or no, a class label and/or a probability, in a single call. Jev, a hosted SOM by TypeSafe, was released on 15 September 2026. Subsequently, open SOMs followed within weeks, as viable options for text from regulated domains, where data often may not leave the premises. The question is whether an open SOM run locally can replace Jev on regulated and sensitive text with equivalent accuracy and performance. I compared eight SOMs on identical items with frozen questions: Jev and seven open SOMs of 0.3 billion (B) to 27B parameters, on 13 core datasets (27,740 scored items) covering tax statutes, contracts, insurance policies, privacy policies, FDA recalls, pharmacovigilance, biomedical literature, central-bank communication and prompt injection. Two open 27B SOMs matched Jev on the pooled area under the ROC curve (AUROC), with a difference of +0
    
[^20]: AS1Bench：评估智能体全生命周期中的系统一决策

    AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle

    [https://arxiv.org/abs/2612.22634](https://arxiv.org/abs/2612.22634)

    该论文提出AS1Bench，首个围绕智能体全生命周期、以统一接口组织的基准，包含15,696个条目、8个领域和80个任务，用于系统评估系统一决策模型在技能选择、记忆判断、评分、验证和安全检查等局部决策上的能力。

    

    智能体系统在执行过程中会做出大量局部决策，例如技能选择、记忆相关性判断、评分标准评级、响应验证和安全检查。系统一决策模型的兴起为智能体在效率和有效性两方面带来了新的机遇，但目前缺乏一个覆盖整个生命周期的智能体原生基准。我们提出了AS1Bench，一个围绕智能体生命周期组织、并采用统一接口的基准。该基准包含15,696个文本条目，涵盖8个领域和80个任务，每个条目被归类为类别选择、二元判断或序数评分三种类型。这些任务改编自既有基准、由程序化规则生成，或从智能体轨迹和开放环境rollout中提取。在数据集质量控制方面，我们使用两个前沿语言模型通过一致同意来验证条目，并在有参考标签的情况下强制实现三方一致。我们评估了1（原文摘要在此处截断）

    arXiv:2612.22634v1 Announce Type: new  Abstract: Agentic systems make numerous local decisions throughout execution, such as skill selection, memory relevance, rubric grading, response verification, and safety checks. The rise of System-One decision models opens new opportunities for agents in both efficiency and effectiveness, but an agent-native benchmark spanning this entire lifecycle is missing. We present AS1Bench, a benchmark organized around the agent lifecycle with a common interface. The benchmark contains 15,696 text items across 8 domains and 80 tasks, with each item typed as categorical selection, binary judgment, or ordinal scoring. The tasks are adapted from established benchmarks, generated from programmatic rules, or extracted from agent trajectories and open-environment rollouts. For dataset quality control, we use two frontier language models to verify items through unanimous agreement, enforcing three-way agreement with reference labels where available. We evaluate 1
    
[^21]: BCA：双向因果注意力

    BCA: Bidirectional Causal Attention

    [https://arxiv.org/abs/2612.22625](https://arxiv.org/abs/2612.22625)

    提出双向因果注意力（BCA），利用自更新缓存与分段线性注意力原生实现双向解码，使较早的键能够吸收其右侧上下文而无需每步重新编码前缀，训练仅需一次因果扫描加一次注意力传递。

    

    因果注意力通过从左侧上下文对每个键只计算一次，并从冻结的KV缓存中重复使用，从而使生成过程高效。但因果性只约束每一步的查询，而不约束其读取的缓存：较早的键可以吸收其右侧上下文，即在当前查询之前所观察到的那些词元。我们将这种能力称为双向解码。现有方法要么缺乏这种能力，要么只能通过在每一步重新编码前缀来实现它。我们提出了双向因果注意力（BCA），通过自更新缓存原生地实现这一能力。BCA使用分段线性注意力来编码每个键的右侧上下文，而线性特性使得每个键可以借鉴单次因果扫描的前缀状态。注意力折叠将右侧上下文的贡献重写为查询与键特征的点积，因此BCA就是带有几个额外维度的标准注意力：训练只需一次扫描加一次注意力传递，解码保持缓存……（原文摘要到此截断）

    arXiv:2612.22625v1 Announce Type: cross  Abstract: Causal attention makes generation efficient by computing each key once, from its left context, and reusing it from a frozen KV cache. But causality constrains only the query at each step, not the cache it reads: an earlier key may absorb its right context, the tokens observed after it up to the current query. We call this capability bidirectional decoding. Existing approaches either lack it or realize it only by re-encoding the prefix at every step. We introduce Bidirectional Causal Attention (BCA), which realizes it natively with a self-updating cache. BCA encodes each key's right context with a segmental linear attention, and linearity lets every key draw on the prefix states of a single causal scan. Attention folding rewrites the right-context contribution as a dot product of query and key features, so BCA is standard attention with a few extra dimensions: training is one scan followed by one attention pass, and decoding keeps the c
    
[^22]: 随机词元替换使语法错误向高频词偏移

    Random-Token Replacement Shifts Grammatical Errors Toward Frequent Words

    [https://arxiv.org/abs/2612.22587](https://arxiv.org/abs/2612.22587)

    研究发现，随机词元替换（不同于掩码）会使语言模型的语法错误向高频词偏移，其主要原因是模型无法识别哪些词元被替换了。

    

    随机词元替换与掩码是用于预训练自回归语言模型的输入损坏式数据增强方法。当训练数据高度重复时，两者都能降低验证损失。我们证明，与掩码不同，替换会使模型的语法错误向高频词偏移。这种偏移主要源于模型无法看到哪些词元被替换。我们在BabyLM Strict-Small（一个1000万词的语料库）上训练了9700万、2.87亿和9.35亿参数的模型，共训练22个周期，并在BLiMP最小对立对上进行测试。在恒定学习率下，替换和掩码对最终验证损失的降低幅度相近，但只有替换会降低BLiMP准确率，降幅为1.9至2.9个百分点。在仅凭词频就有利于不合语法句子的对立对上，替换使准确率下降6.8至9.1个百分点，而在其他对立对上则使准确率上升1.4至3.3个百分点。这种偏移并不局限于高度重复的数据。它……

    arXiv:2612.22587v1 Announce Type: new  Abstract: Random-token replacement and masking are input-corruption augmentations for pretraining autoregressive language models. Each lowers validation loss when the training data is heavily repeated. We show that replacement, unlike masking, shifts the grammatical errors of the model toward frequent words. Most of this shift arises because the model cannot see which tokens were replaced. We train models of 97M, 287M and 935M parameters on BabyLM Strict-Small, a 10M-word corpus, for 22 epochs. We test them on BLiMP minimal pairs. With a constant learning rate, replacement and masking lower final validation loss by similar amounts, but only replacement decreases BLiMP accuracy, by 1.9 to 2.9 points. On pairs in which word frequency alone favors the ungrammatical sentence, replacement decreases accuracy by 6.8 to 9.1 points, while on the other pairs it increases accuracy by 1.4 to 3.3 points. The shift is not limited to heavily repeated data. It ap
    
[^23]: Transformers时代的社交媒体分析：来自COVID-19多语言情感分析案例研究的见解与建议

    Social Media Analysis in the Transformers Era: Insights and Recommendations from a COVID-19 Case Study on Multilingual Sentiment Analysis

    [https://arxiv.org/abs/2612.22583](https://arxiv.org/abs/2612.22583)

    该研究通过COVID-19多语言情感分析案例对比了词典方法、微调编码器模型与大语言模型等多种方法，发现微调编码器语言模型性能最佳、有效提示下的大语言模型亦具竞争力，并为非专业用户提供了方法选择的实用建议。

    

    情感分析被广泛应用于包括公共卫生在内的跨学科研究中对社交媒体数据的分析。尽管近年来自然语言处理（NLP）取得了显著进展，但许多此类分析仍然依赖于词典等传统方法，这凸显了非专业用户与NLP研究之间的脱节。为了弥合这一差距，我们提供了涵盖多个类别的建议，以帮助非专业用户选择合适的方法。这些建议基于我们开展的一项反映真实应用环境的COVID-19案例研究。我们使用一个经过整理的多语言推文标注数据集，比较了多种常用方法，包括基于Transformer语言模型的方法。研究结果表明，微调后的编码器语言模型表现最佳，而大语言模型（LLM）在有效提示下仍具有竞争力。然而，微调编码器语言模型依赖于充足数据的可用性，此外还有其他方面的要求。

    arXiv:2612.22583v1 Announce Type: new  Abstract: Sentiment analysis is widely applied to social media data in interdisciplinary research, including public health. Despite recent advances in NLP, many such analyses still rely on traditional methods, such as lexicons, highlighting a disconnect between non-expert users and NLP research. To address this gap, we provide recommendations across various categories to support non-expert users in selecting appropriate methods. These recommendations are informed by a COVID-19 case study that we conducted, which reflects a real-world applied setting. Using a curated, multilingual dataset of annotated tweets, we compare various commonly used approaches, including those based on transformer-based language models. Our findings show that fine-tuned encoder LMs offer the strongest performance, while LLMs remain competitive when prompted effectively. However, amongst other requirements, fine-tuning encoder LMs depends on the availability of sufficient d
    
[^24]: 4DCodeArena：面向可执行4D世界建模的编码智能体基准测试

    4DCodeArena: Benchmarking Coding Agents for Executable 4D World Modeling

    [https://arxiv.org/abs/2612.22564](https://arxiv.org/abs/2612.22564)

    该论文提出4DCodeArena基准，通过158个涵盖七种场景领域和六类任务（图像条件与视频前缀）的测试，评估编码智能体能否在视觉锚定下重建观测到的3D场景，并将同一世界连贯一致地演化到新的目标状态，弥补了现有基准只测静态建模、运动回放或纯文本模拟的不足。

    

    编码智能体现在能够编写可执行程序来合成三维场景和动画。然而，视觉锚定的4D世界建模所要求的远不止匹配单一视图或编写一段孤立的运动脚本：智能体必须重建观测到的3D场景，然后将这同一个世界演化至新的目标。一个在初始相机视角下看起来正确的场景，一旦运动开始就可能分崩离析；而一个达到目标状态的动画，仍然可能与观测到的结构或其自身的历史相矛盾。现有基准测试大多只考察静态的程序化建模、对输入中已有运动的回放，或缺乏视觉锚定的纯文本模拟。我们提出了4DCodeArena，这是一个包含158个任务（79个图像条件任务和79个视频前缀任务）的基准，涵盖七个场景领域和六个任务族。给定一个视觉参考和一份以目标为导向的英文规格说明，智能体在一个隔离容器中工作长达四小时以……（摘要在此处被截断）

    arXiv:2612.22564v1 Announce Type: new  Abstract: Coding agents can now write executable programs that synthesize three-dimensional scenes and animations. Visually grounded 4D world modeling, however, demands more than matching a single view or scripting a detached motion: an agent must reconstruct an observed 3D scene and then evolve that same world toward a new goal. A scene that looks right from the opening camera can fall apart once motion begins, and an animation that reaches its target can still contradict the observed structure or its own history. Existing benchmarks largely test static procedural modeling, replay of motion already present in the input, or text-only simulation without visual grounding. We introduce 4DCodeArena, a benchmark of 158 tasks (79 image-conditioned and 79 video-prefix tasks) spanning seven scene domains and six task families. Given a visual reference and a goal-focused English specification, an agent works in an isolated container for up to four hours to
    
[^25]: 测试长时AI智能体运行中的上下文压缩：一个证据保留基准

    Testing Context Compression for Long AI Agent Runs: An Evidence-Retention Benchmark

    [https://arxiv.org/abs/2612.22551](https://arxiv.org/abs/2612.22551)

    该论文提出了一个证据保留基准，用于评估长时AI智能体运行中的上下文压缩效果，发现在相同压缩率下，各方法保留关键证据的比例从零到全部不等，且取决于证据在原始材料中的位置。

    

    一个AI智能体在任务上工作数小时时，所阅读的材料远超任务所需，而对这些材料的压缩决定了它还能看到哪些证据。以任务得分衡量被移除token数量的常规评估方式，既无法说明丢失了哪些证据，也无法说明丢失发生在何种材料上。每个案例都附带一个黄金标准集合（gold set），标明答案必须依据的证据；案例范围涵盖从短文档到编码智能体工作过程的长篇公开记录。我们让所有压缩器保持大致相同的压缩节省量，让智能体命令行工具基于压缩后的材料一次性作答，并将压缩后幸存的证据与答案分开评分——评分方式包括词汇规则和盲评的语言模型评判者，并由两名人工评分员对样本中评判者的判定进行复核。在相同节省量下，证据保留比例从零到全部不等，且哪种方法保留得最多取决于证据所处的位置：基于标记的过滤器保留了被标记的日志和代码，感知记录的预……（摘要原文在此处截断）

    arXiv:2612.22551v1 Announce Type: cross  Abstract: An AI agent that works on a task for hours reads far more than it was asked, and compressing that material decides what evidence it can still see. Tokens removed against a task score, the usual evaluation, does not say which evidence was lost or on what material. Each case carries a gold set naming the evidence an answer must rest on; cases range from short documents to long public records of a coding agent at work. We hold every compressor to about the same savings, let agent command-line tools answer in one turn from the compressed material, and score the evidence that survived compression separately from the answer, by a lexical rule and by blind language-model judges, with two human raters reviewing the judges' verdicts on a sample. At the same savings the share of evidence kept ran from none to all of it, and which method kept most depended on where the evidence sat: marker-based filters kept marked logs and code, record-aware pre
    
[^26]: 查询树：一种用于审计生成式答案中品牌表现的测量理论

    Query Trees: A Measurement Theory for Auditing Brands in Generative Answers

    [https://arxiv.org/abs/2612.22548](https://arxiv.org/abs/2612.22548)

    该论文提出“查询树”这一层次化提问结构与配套测量理论，利用以重跑方差校准的容差判定哪些问法可视为等价，从而使生成式引擎答案中的品牌审计在各聚合层级上都可信可复现。

    

    如今对品牌的审计方式是向生成式引擎提问并统计答案中出现了哪些品牌名称，但此类审计缺乏一种结构来说明应当提出哪些问题、哪些问题可被视为同一问题，以及在何种聚合层级上得到的数字才是可信的。为此，我们提出了“查询树”：树顶为语义业务层级，其下为数据驱动的方面层级，叶节点则由可互换的表述分组构成，并配套相应的测量理论。不同表述通过其期望答案画像之间的距离进行比较；借助一个精确恒等式，该距离衡量了两个表述的答案之间的分歧相对于同一表述多次重跑所产生的分歧大多少，从而得到一个以重跑校准的容差。查询组是在每个受监控引擎上都处于该容差范围内的一组表述，由一个树节点承载。在一个组内，每个Lipschitz KPI的偏差都在容差之内，且每个足够清晰的优化……（原文摘要至此截断）

    arXiv:2612.22548v1 Announce Type: cross  Abstract: Brands are now audited by asking generative engines questions and counting which names the answers contain, but such audits lack a structure that says which questions to ask, which may be treated as the same question, and at which level of aggregation a number can be trusted. We propose the query tree for this purpose: semantic business levels at the top, data-driven facet levels below them, and groups of interchangeable phrasings at the leaves, together with its measurement theory. Phrasings are compared by the distance between their expected answer profiles; by an exact identity, this distance measures how much more two phrasings' answers disagree than reruns of one phrasing do, which yields a rerun-calibrated tolerance. A query group is a set of phrasings within this tolerance on every monitored engine, hosted by one tree node. Within a group every Lipschitz KPI agrees to within the tolerance and every sufficiently clear optimisatio
    
[^27]: 借用另一个模型的眼睛：面向纯文本大语言模型的零样本跨模态迁移

    Borrowing Another Model's Eyes: Zero-Shot Cross-Modal Transfer to Text-Only LLMs

    [https://arxiv.org/abs/2612.22508](https://arxiv.org/abs/2612.22508)

    本研究仅用在825条文本事实上学到的简单线性变换（一个旋转加一个缩放因子），就能让纯文本LLM零样本地“借用”另一家族视觉-语言模型的隐藏状态来理解图像并回答问题，在Gemma-2-9B-it上于50选1任务中达到39.0%的Top-1准确率。

    

    即使两个语言模型是分别独立训练的，它们的内部状态仍然可以对齐。这可以通过一个简单的线性映射来实现：让一个模型无需任何训练，就能利用另一个模型的隐藏状态来回忆事实（Plato's Key）。迄今为止，这种方法只在英文文本上进行过测试。在这项工作中，我们提出了一个更简单的问题：纯文本大语言模型能否利用来自另一个家族的视觉-语言模型（VLM）的隐藏状态，回答关于它从未见过的图像的问题？我们仅使用在825条文本事实基础上拟合的一个旋转和一个缩放因子，将两个开源VLM与三个冻结的纯文本模型进行配对。在测试时，VLM看到一张国旗或地标的照片，而提示词中不含任何名称，随后我们将其旋转后的视觉向量注入“失明”的LLM中。通过在59张验证图像上选择供体层，这种纯文本零样本映射在Gemma-2-9B-it上的59张未见测试图像的50选1任务中达到了39.0%的Top-1准确率，此外还有一个探索性……

    arXiv:2612.22508v1 Announce Type: cross  Abstract: Even when two language models are trained separately, their internal states can still line up. This can be achieved by using a simple linear map: letting one model use another model's hidden states to recall facts without any training (Plato's Key). Until now, this has only been tested on English text. In this work, we ask a simpler question: can a text-only LLM answer a question about an image it never saw, using hidden states from a vision-language model (VLM) of another family? Using one rotation and one scale factor fit only on 825 text facts, we pair two open VLMs with three frozen text-only models. When testing, the VLM sees a photo of a country flag or a landmark with no name in the prompt, and we drop its rotated visual vector into the blind LLM. Selecting the donor layer on 59 validation images, this text-only zero-shot map reaches 39.0% Top-1 accuracy out of 50 choices on 59 unseen test images in Gemma-2-9B-it, plus an explor
    
[^28]: 评分标准作为变量：评分标准设计属性与LLM裁判可靠性的大规模受控研究

    Rubric-as-a-Variable: A Large-Scale Controlled Study of Rubric Design Properties and LLM-Judge Reliability

    [https://arxiv.org/abs/2612.22475](https://arxiv.org/abs/2612.22475)

    该论文提出受控改写设计与五票测量框架，首次系统量化了评分标准写作属性（如复合化、主观化、粗化、去除上下文）对LLM裁判可靠性的影响，发现不良写作方式几乎使裁判与人类的误差翻倍，且裁判共有的系统性误差只能通过人类投票来估计。

    

    基于评分标准的LLM裁判如今既为基准测试评分，也为训练提供奖励信号。然而评分标准的撰写方式尚未得到控制，其影响难以被隔离，因为在重新运行或改写表述时，裁判的判定结果本身也会发生变化。我们提出了一种受控改写设计与五票测量框架：五种改写算子各自违反一条规范良好标准的写作属性，由人类对每个改写后的标准进行评判，并以同义改写作为对照设定零点。每个条目五张人类选票足以估计所有裁判共有的误差——这种误差仅靠裁判自身无法识别，增加裁判数量也无法消除。在来自240个中文任务的4,875个条目上，经九个LLM裁判和五名标注者评判，结果表明：复合化、主观化和去除上下文的改写使裁判比同义改写多改变4.4、7.3和3.0个百分点的判定结果，而复合化和粗化改写几乎使其相对于人类的误差翻倍。裁判会共同犯错（原文此处截断）。

    arXiv:2612.22475v1 Announce Type: new  Abstract: Rubric-based LLM judges now grade benchmarks and supply rewards for training. How the rubric is written is left uncontrolled, and its effect is hard to isolate because verdicts also change under a rerun or a paraphrase. We propose a controlled-rewrite design with a five-vote measurement framework. Five rewrite operators each violate one writing property of a well-formed criterion, humans judge every rewritten criterion, and a paraphrase control sets the zero point. Five human votes per item suffice to estimate the error that all judges share, which judges alone cannot identify and adding judges does not remove. On 4,875 items from 240 Chinese tasks, judged by nine LLM judges and five annotators, compounding, subjectivizing, and context-removal rewrites make a judge change 4.4, 7.3, and 3.0 percentage points more of its verdicts than paraphrase does, and compounding and coarsening nearly double its error against humans. Judges err togethe
    
[^29]: 大语言模型音系能力的跨语言公平性：字素转音素与IPA理解

    Cross-Lingual Equity in LLM Phonological Competence: G2P and IPA Comprehension

    [https://arxiv.org/abs/2612.22457](https://arxiv.org/abs/2612.22457)

    该研究评估了九个大语言模型在108种语言上的字素转音素能力及IPA阅读理解能力，发现各模型对语言的难度排名高度一致、低资源语言错误率显著更高，且以IPA形式呈现文本会大幅降低理解准确率，其损失与G2P音素错误率强相关。

    

    大语言模型在不同语言间生成与解释音系表征的公平程度如何？我们在108种语言上评估了九个大语言模型的字素转音素转换能力。在其中的60种语言中，六个模型还需回答匹配的阅读理解问题。每个题目以两种形式呈现：标准正字法版本，以及文章、问题和答案选项均以国际音标（IPA）转写的版本。七个核心模型按音素错误率对语言的排名几乎完全一致（Kendall's W = 0.910），且低资源语言的错误率显著更高。语系是G2P错误中可解释变异的最大来源。所有六个模型在IPA条件下的答题正确数均更少，平均准确率损失介于2.2至32.0个百分点之间。跨语言来看，这些损失与平均G2P音素错误率呈强相关（Spearman's ρ = 0.764）。

    arXiv:2612.22457v1 Announce Type: new  Abstract: How equitably do large language models (LLMs) produce and interpret phonological representations across languages? We evaluate nine LLMs on grapheme-to-phoneme conversion (G2P) in 108 languages. In 60 of these languages, six models also answer matched reading comprehension questions. Each item appears in standard orthography and in a version with the passage, question, and answer options transcribed in the International Phonetic Alphabet (IPA). The seven core models rank languages almost identically by phoneme error rate (Kendall's $W = 0.910$), with substantially higher error rates in low-resource languages. Language family accounts for the largest share of explained variation in G2P error. All six models answer fewer questions correctly in the IPA condition, with mean accuracy losses ranging from 2.2 to 32.0 percentage points. Across languages, these losses correlate strongly with mean G2P phoneme error rates (Spearman's $\rho = 0.764$
    
[^30]: 面向大语言模型安全防御的梯度引导平滑方法

    Gradient-Guided Smoothing for LLM Safety Defense

    [https://arxiv.org/abs/2612.22423](https://arxiv.org/abs/2612.22423)

    该论文提出梯度引导平滑方法，通过将扰动引导向输入分布的高密度区域，恢复大语言模型的安全机制，从而在保持实用性的同时更有效地防御越狱攻击。

    

    尽管经过了广泛的安全对齐，大语言模型仍然容易受到越狱攻击。基于平滑的防御方法可以利用模型自身内在的安全能力，但其有效性依赖于越狱攻击本身的脆弱性，当越狱上下文表现出较大的语义边界时，其防御效果会下降。我们观察到，成功的攻击通常利用输入空间的低概率区域，在这些区域中，大语言模型的安全边界难以可靠地泛化。因此，我们提出将扰动引导至更高密度的区域，以恢复大语言模型安全机制的有效性。具体而言，我们提出了梯度引导平滑方法，该方法将随机噪声与Gauss-Southwell类型的迭代上升相结合，以提升上下文感知输入分布的对数密度。在四种越狱攻击和三个指令遵循基准上的实验结果表明，我们的方法在保持实用性（原文此处截断）的同时有效提升了安全性。

    arXiv:2612.22423v1 Announce Type: cross  Abstract: Large language models remain susceptible to jailbreak attacks, despite extensive safety alignment. Smoothing-based defense methods can leverage their intrinsic safety capabilities, but the efficacy relies on the brittleness of jailbreak attacks and degrades when jailbreak contexts exhibit larger semantic margins. We observe that successful attacks typically exploit low-probability regions of the input space, where LLMs' safe bounds are difficult to reliably generalize. Thus, we propose guiding perturbations toward higher-density areas to restore the effectiveness of LLMs' safety mechanisms. In detail, we present gradient-guided smoothing that combines random noise with Gauss-Southwell type iterative ascent to the log density of the context-aware input distribution. Experimental results across four jailbreak attacks and three instruction-following benchmarks demonstrate that our method effectively improves safety while maintaining the u
    
[^31]: 无遗忘可供恢复：一套校准测试消解了迭代裁判标签DPO表面上的训练动态

    No Forgetting to Recover: A Calibration Battery Dissolves the Apparent Training Dynamics of Iterating Judge-Label DPO

    [https://arxiv.org/abs/2612.22409](https://arxiv.org/abs/2612.22409)

    本文的核心贡献是设计了一套四部分校准测试组（方向平衡配对、新会话重判、等预算因子分支、标签稳定性重判），证明先前观察到的“迭代裁判标签DPO产生领域遗忘与混合回放恢复”的训练动态并非真实效应，而是朴素评估协议造成的假象。

    

    将LLM裁判的偏好标签直接用作DPO训练对（无需奖励模型），可以在0.6B模型上仅一轮就带来裁判可见的风格提升。围绕三个后续问题——迭代、领域扩展与遗忘、协同适应与数据覆盖——在朴素评估协议（配对间距不超过100字符、单会话双重评判）下进行了三轮对照实验，得到了一个连贯的叙事：迭代有效（0.800），领域受限训练会“抹除”旧领域（0.526）但在自身领域得分完美（1.000），混合回放则可同时恢复两者（0.739/0.889）。随后我们对测量工具本身进行了校准：一套四部分测试组—— 方向平衡的匹配配对（间距≤60字符，目标48对）， 在全新的裁判会话中对相同的原始配对重新评判， 等预算的单领域因子设计分支， 对359对样本进行标签稳定性重判——彻底消解了上述叙事。对93对样本的重判结果显示几乎没有任何胜负判断的翻转（原文摘要在此处被截断）。

    arXiv:2612.22409v1 Announce Type: new  Abstract: Using an LLM judge's preference labels directly as DPO training pairs (no reward model) yields judge-visible style gains on a 0.6B model in one round. Three follow-up questions - iteration, domain expansion and forgetting, co-adaptation vs. data coverage - were answered by three controlled rounds under a naive evaluation protocol (pairs up to 100 characters apart, single-session double pass), producing a coherent narrative: iteration works (0.800), domain-restricted training erases the old domain (0.526) while scoring perfectly on its own (1.000), and mixed replay restores both (0.739/0.889). We then calibrated the instrument. A four-part battery - (i) direction-balanced matched pairs (<=60-char gap, 48-pair target), (ii) re-judging the same original pairs in a fresh judge session, (iii) equal-budget single-domain factorial arms, (iv) a 359-pair label-stability re-judge - dissolves the narrative. The 93 re-judged pairs contain zero win-t
    
[^32]: 低资源语言多轮指令遵循中的多语言能力评估

    Evaluation of Multilingual Competence in Multi-Turn Instruction Following for Low-Resource Languages

    [https://arxiv.org/abs/2612.22364](https://arxiv.org/abs/2612.22364)

    该研究构建了斯瓦希里语、卢干达语和基尼亚卢旺达语的多轮指令遵循基准测试，揭示了开源大模型在非洲低资源语言上存在显著的性能差距，且单纯扩大模型规模对提升低资源语言表现的效果非常有限。

    

    多轮指令遵循基准测试主要以英语进行评估，导致大型语言模型在许多非洲语言中的行为尚未得到充分检验。我们构建了80个双轮MT-Bench题目的斯瓦希里语、卢干达语和基尼亚卢旺达语平行版本，并将一个专有生成模型与两个开源权重的Qwen2.5模型进行比较。我们使用单个LLM评判者对2,560条题目-轮次回复进行评分。专有模型在四种语言中的平均得分为8.58-8.99，而Qwen模型在英语中的得分为5.79-6.35，在三种非洲语言中的得分仅为1.18-2.71，表明存在显著的跨语言差距。将Qwen模型规模从7B增加到14B，在英语中平均得分提高0.56，在斯瓦希里语中提高0.47，但在卢干达语和基尼亚卢旺达语中仅提高0.05和0.06。

    arXiv:2612.22364v1 Announce Type: cross  Abstract: Multi-turn instruction-following benchmarks are predominantly evaluated in English, leaving large language model behavior in many African languages insufficiently examined. We build parallel Swahili, Luganda, and Kinyarwanda versions of 80 two-turn MT-Bench items and compare one proprietary generator with two open-weight Qwen2.5 models. We score 2,560 item-turn responses using a single LLM judge. The proprietary model attains mean scores of 8.58-8.99 across the four languages, while the Qwen models score 5.79-6.35 in English and 1.18-2.71 across the three African languages, indicating a substantial cross-lingual gap. Increasing Qwen model size from 7B to 14B improves mean scores by 0.56 in English and 0.47 in Swahili, but by only 0.05 in Luganda and 0.06 in Kinyarwanda.
    
[^33]: 解决无标注乌尔都语文本的歧义：一种结合词汇先验的紧凑卷积标注器用于离线变音符号恢复

    Resolving Ambiguity in Unmarked Urdu Text: A Compact Convolutional Tagger with Lexical Priors for Offline Diacritic Restoration

    [https://arxiv.org/abs/2612.22337](https://arxiv.org/abs/2612.22337)

    本研究提出Zabar Mini——一个仅含约16万参数的紧凑卷积标注器，通过融合词级发音词典证据为无标注乌尔都语文本离线恢复变音符号，在保留所有基础字母的同时达到93.48%的字母准确率和87.58%的整词准确率。

    

    乌尔都语通常书写时不带短元音符号，这使得学习者和语音系统对其发音和含义产生歧义。本研究提出了Zabar Mini（简称ZM），这是一个紧凑的变音符号恢复系统，它将一个拥有159,824个参数的字符级卷积标注器与词级发音证据相结合，同时保留输入中的每一个基础字母。神经组件在密集标注文本、发音词典和自然标注的编辑文本上从头开始训练。实验在一个包含34,441个字母的密集测试集以及编辑文本中提供的6,120个短元音上进行。完整解码方式实现了93.48%的字母准确率和87.58%的精确整词准确率，词汇证据比单独使用神经标注器提升了4.11个百分点，而散文风格恢复了80.44%的编辑短元音。总之，研究结果表明，一个小型标注器在词汇先验的支持下（原文在此处截断）

    arXiv:2612.22337v1 Announce Type: new  Abstract: Urdu is ordinarily written without short vowel marks, which leaves pronunciation and meaning ambiguous for learners and for speech systems. This research presents Zabar Mini, abbreviated as ZM, a compact diacritic restoration system that joins a character level convolutional tagger of 159,824 parameters with word level pronunciation evidence while preserving every base letter of the input. The neural component is trained from scratch on densely annotated text, a pronunciation lexicon and naturally marked editorial writing. Experiments are conducted on a dense test set of 34,441 letters and on 6,120 short vowels supplied in editorial text. The full decoding style achieves 93.48% letter accuracy and 87.58% exact word accuracy, and lexical evidence adds 4.11 points over the neural tagger alone, while the prose style recovers 80.44% of editorial short vowels. In conclusion, the findings indicate that a small tagger supported by lexical prior
    
[^34]: MIND：用于对非理想智能体进行心理状态推断的自然主义纵向对话语料库

    MIND: A Naturalistic Corpus of Longitudinal Dialogues for Mental State Inference about Non-Ideal Agents

    [https://arxiv.org/abs/2612.22303](https://arxiv.org/abs/2612.22303)

    该论文提出MIND，一个基于纵向心理健康支持对话构建的语料库与评测框架，通过将模型对来访者心理状态的推断与其本人后续的陈述进行比对，来评估大语言模型对“非理想智能体”的应用心智理论与共情准确性，并发现最佳模型仅能达到62%的准确率。

    

    随着人类与大语言模型（LLM）的交互扩展到心理健康支持等领域，准确建模人类心理变得至关重要。然而，现有的LLM基准测试奖励一致且规范的答案，针对这些进行优化会使模型的假设偏向理性选择理论。而真实的人是非理想智能体，尤其是在心理危机等“热状态”下：他们对自己心理的表述会受到自我呈现的影响，且常常会在事后被修正。我们提出了MIND（Mental-state Inference in Naturalistic Dialogues，自然对话中的心理状态推断），这是一个源自纵向心理健康支持对话的框架与语料库，旨在评估应用心智理论中的共情准确性。MIND将模型对来访者想法、愿望和感受的推断，与来访者本人随后的陈述进行对比评分。在来自五个家族的24个LLM中，表现最好的模型仅正确回答了62%的题目。虽然较新的模型显著……（原文摘要到此截断）

    arXiv:2612.22303v1 Announce Type: new  Abstract: As interactions between humans and large language models (LLMs) expand into domains like mental health support, accurately modeling human minds becomes essential. However, existing LLM benchmarks reward consistent and normative answers. Optimizing for these pulls models' assumptions toward rational choice theory. Real people are non-ideal agents, especially in hot states such as a psychological crisis: what they say about their own minds is shaped by self-presentation and often revised later. We introduce MIND (Mental-state Inference in Naturalistic Dialogues), a framework and corpus derived from longitudinal mental health support dialogues, designed to assess empathic accuracy in applied theory of mind (ToM). MIND scores a model's inferences about a client's thoughts, wants and feelings against the client's own later account. Across 24 LLMs from five families, the best model correctly answers 62% of items. While newer models are signifi
    
[^35]: 基于Solid的联邦聊天机器人架构中的数据主权保护

    Preserving Data Sovereignty in Federated Chatbot Architectures Using Solid

    [https://arxiv.org/abs/2612.22184](https://arxiv.org/abs/2612.22184)

    本文提出一种基于Solid的去中心化聊天机器人架构，各组织单元通过Solid Pod保持数据控制权，聊天机器人作为授权客户端在查询时动态执行访问控制，从而在保护数据主权的前提下实现对联邦分布式知识的检索增强式对话访问。

    

    基于大语言模型（LLM）的对话代理正日益被用作访问组织知识的接口。然而在许多部署中，此类架构依赖于集中式数据存储库，这在技术便利性与数据主权之间造成了矛盾，尤其是在联邦式组织环境中——知识天然分布于各个组织单元，并受细粒度访问权限的管控。本文提出了一种基于Solid的去中心化聊天机器人架构，在保护数据主权的同时，实现对联邦分布式知识的检索增强式对话访问。每个组织单元通过Solid Pod保持对其数据的控制权，而聊天机器人则作为一个经授权的客户端运行，仅动态检索用户有权访问的资源。Solid的访问控制与撤销机制在查询时强制执行，确保数据访问始终符合各组织单元的权限策略。

    arXiv:2612.22184v1 Announce Type: new  Abstract: Conversational agents based on LLMs are increasingly used as interfaces to organizational knowledge. In many deployments, however, such architectures rely on centralized data repositories, creating a tension between technical convenience and data sovereignty, particularly in federated organizational settings, where knowledge is inherently distributed across organizational units and governed by fine-grained access rights.   This paper presents a decentralized chatbot architecture based on Solid that preserves data sovereignty while enabling retrieval-augmented conversational access to federal distributed knowledge while preserving data sovereignty. Each organizational unit maintains control over its data through Solid Pods, while the chatbot operates as an authorized client that dynamically retrieves only those resources for which a user is permitted access. Solid's access control and revocation mechanisms are enforced at query time, ensu
    
[^36]: COHPB：通过反事实引导的注意力干预阻断多模态大语言模型中的幻觉传播

    COHPB: Blocking Hallucination Propagation via Counterfactual-Guided Attention Interventions in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.22157](https://arxiv.org/abs/2612.22157)

    提出COHPB解码框架，通过变分反事实近似、注意力条件干预算子和反事实加权信用分配三个组件，在虚假前提扩散为长错误链条之前，以反事实引导的注意力干预阻断多模态大语言模型中的对象级幻觉传播。

    

    长篇多模态生成中，一旦某个缺乏依据的前提进入上下文，且后续词元在其基础上展开阐述，生成内容便会逐渐偏离视觉证据。这种传播在详细图像描述、无障碍描述以及智能体流水线等场景中影响重大，因为生成的文本会成为后续推理的证据。我们提出了反事实导向的幻觉传播阻断框架（COHPB），这是一种解码框架，旨在虚假前提衍生出更长的错误链条之前，就针对对象级幻觉进行干预。COHPB 包含三个组件：变分反事实近似框架（VCAF），通过成对的事实回答与视觉替换推演来摊销式地学习一个视觉重新锚定查询；注意力条件干预算子（ACIO），掩蔽选定的文本注意力边并替换为锐化的视觉贡献；反事实加权最小形式信用分配（C-MFCA），利用同状态留一法……训练 PPO 风格的干预门控。（注：原文摘要此处截断）

    arXiv:2612.22157v1 Announce Type: new  Abstract: Long-form multimodal generation can drift from visual evidence once an unsupported premise enters the context and later tokens elaborate on it. This propagation is consequential in detailed captions, accessibility descriptions, and agentic pipelines, where generated text becomes evidence for subsequent reasoning. We introduce Counterfactual-Oriented Hallucination Propagation Blocking (COHPB), a decoding framework that targets object-level hallucination before a false premise seeds a longer chain. COHPB has three components. The Variational Counterfactual Approximation Framework (VCAF) amortizes a visual re-grounding query learned from paired factual and visual-substitution rollouts. The Attention-Conditioned Intervention Operator (ACIO) masks selected text edges and substitutes a sharpened visual contribution. Counterfactual-Weighted Min-Form Credit Assignment (C-MFCA) trains a PPO-style intervention gate with a same-state leave-one-out 
    
[^37]: 语言模型会拒绝承认自己在解释中做出的主张

    Language Models Reject Claims Made in Their Own Explanations

    [https://arxiv.org/abs/2612.22117](https://arxiv.org/abs/2612.22117)

    该研究发现大语言模型在单独评判时会拒绝自己解释中做出的约10.8%的主张，且其中71%实际上是对的，而重新呈现原始问题可恢复大部分被拒绝主张的认可，揭示了模型自我解释与真实信念之间的系统性不一致。

    

    大型语言模型经常被要求解释它们的答案，但尚不清楚它们是否真正支持其解释中所做出的主张。我们通过在思维链和事后解释中提取“承诺”（即作为事实断言且可独立成立的主张），并让生成该解释的模型单独评判这些主张，来研究这一问题。在五个指令微调模型和三个基准测试上，我们发现模型会拒绝10.8%的自身承诺，46.6%的解释中至少包含一个被拒绝的承诺。这些拒绝现象在多种有效性验证中持续存在，甚至出现在对正确答案的解释中，并且并非简单地对事实错误的修正：根据独立的大语言模型评判者，71%被拒绝的承诺实际上是正确的。在探究这种不一致性时，我们发现重新呈现原始问题——即使不包含答案或解释——也能恢复对之前被拒绝的承诺中63-86%的认可。

    arXiv:2612.22117v1 Announce Type: cross  Abstract: Large language models are often asked to explain their answers, yet it remains unclear whether they stand behind the claims made in those explanations. We investigate this question in chain-of-thought and post-hoc explanations by extracting commitments, claims asserted as true that stand on their own, and asking the generating model to judge them in isolation. Across five instruction-tuned models and three benchmarks, we find that models reject 10.8% of their commitments, with 46.6% of explanations containing at least one rejected commitment. These rejections persist across validity checks, occur even in explanations of correct answers, and are not simply corrections of factual mistakes: 71% of rejected commitments are true according to independent LLM judges. Investigating this inconsistency, we find that presenting the original question again, even without the answer or explanation, restores endorsement of 63-86% of previously reject
    
[^38]: QuantModelBench：AI智能体能否构建具有泛化能力的金融模型？

    QuantModelBench: Can AI Agents Build Financial Models That Generalize?

    [https://arxiv.org/abs/2612.22068](https://arxiv.org/abs/2612.22068)

    该论文提出QuantModelBench基准，通过让智能体独立探索并提交代码、再冻结代码进行12个月样本外预测评估的方式，检验AI智能体能否构建出可泛化到未来市场时期的金融Alpha模型（因子择时与多因子选股）。

    

    现有的金融大语言模型基准主要测试对金融报告和表格的推理能力，或将既定策略转化为可执行代码的能力。这些任务评估的是金融理解与可靠执行，但智能体能否独立开展金融研究并构建出超越开发数据、具备泛化能力的完整流程，这一问题仍未得到解答。我们提出QuantModelBench，用于测试智能体能否在两个成熟的Alpha建模任务——因子择时与多因子选股——中开发出可泛化至未来市场时期的程序。在每个案例中，智能体探索多种方案并通过统一的预测接口提交代码，随后我们冻结该代码，在12个月的逐月样本外预测中对其进行评估。我们在涵盖213个案例的5,325次试验中评估了五个智能体-模型系统，考察其预测准确性、投资组合表现以及研究过程质量。结果显示，所有五个系统均落后于基于12个月收益率t统计量的规则基线（原文在此处截断）。

    arXiv:2612.22068v1 Announce Type: new  Abstract: Existing financial LLM benchmarks mainly test reasoning over financial reports and tables or translating specified strategies into executable code. These tasks assess financial understanding and reliable execution, leaving open whether agents can independently construct financial research and produce a pipeline that generalizes beyond development data. We introduce QuantModelBench to test whether agents can develop procedures that generalize to future market periods across two established alpha-modeling tasks: factor timing and multifactor stock selection. For each case, an agent explores alternatives and submits code via a common prediction interface. We then freeze the code and evaluate it over 12 monthly out-of-sample forecasts. We evaluate five agent-model systems over 5,325 trials spanning 213 cases, assessing predictive accuracy, portfolio performance, and research-process quality. All five trail the 12-month return t-statistic rul
    
[^39]: ExperienceCompiler：将智能体经验锚定于经过验证的实例

    ExperienceCompiler: Grounding Agent Experience in Verified Instances

    [https://arxiv.org/abs/2612.22033](https://arxiv.org/abs/2612.22033)

    ExperienceCompiler通过将智能体已解决任务的初始状态、可执行轨迹和验证后的最终状态存储为经验实例，并将其编译为与来源保持关联、可重放验证的参数化工具，相比散文式摘要将任务成功率提升超过50个百分点，同时解决了经验复用中收益归因、修订安全和工具越界调用的问题。

    

    在有状态环境中解决重复性任务的智能体通常将过去的工作复用为文本规则、检索到的轨迹或合成的函数，但可复用的条目很少与其来源的执行过程保持关联。缺少这种关联，性能收益就难以归因，修订会破坏早期的调用者，工具也容易在其适用范围之外被调用。我们提出了ExperienceCompiler，它将每个已解决的请求连同其初始状态、可执行轨迹和经过验证的最终状态一起存储为经验实例，并将相关实例的簇编译成与其来源保持关联的参数化工具。每一次修订都会针对工具背后的所有实例进行重放验证，适用性条件也从相同的实例中推导得出。在WorkBench Revisited基准上，由强模型构建经验库、弱模型使用经验库的设置下，经过验证的代码相比散文式摘要将任务成功率提升了超过50个百分点，而编译后的工具以38%的规模即可达到与原始代码相当的准确率。

    arXiv:2612.22033v1 Announce Type: cross  Abstract: Agents that solve recurring tasks in stateful environments reuse past work as text rules, retrieved trajectories, or synthesized functions, but a reusable item is rarely kept linked to the executions it came from. Without that link, gains are hard to attribute, revisions break earlier callers, and tools are called outside their scope. We present ExperienceCompiler, which stores each solved request with its initial state, executable trace, and verified final state as an experience instance, and compiles clusters of related instances into parameterized tools that stay linked to their sources. Every revision is replayed against all instances behind a tool, and applicability conditions are derived from the same instances. On WorkBench Revisited, where a strong model builds the library and a weaker model uses it, verified code lifts task success by more than 50 points over prose summaries, and compiled tools match raw-code accuracy with 38.
    
[^40]: Nanbeige4.3-3B：面向强大紧凑型智能体的高效在线策略蒸馏

    Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents

    [https://arxiv.org/abs/2612.22025](https://arxiv.org/abs/2612.22025)

    Nanbeige4.3-3B通过在SFT与RL之间引入在线策略蒸馏（OPD），将token级密集监督与响应级奖励加权相结合，并采用精细的数据筛选流程，使仅3B参数的紧凑模型获得了强大的智能体与推理能力。

    

    我们提出了Nanbeige4.3-3B，这是一个基于循环Transformer架构构建的紧凑模型，仅拥有30亿非嵌入参数，却能提供强大的智能体能力与推理能力。在Nanbeige4.2-3B的基础上，我们使用Nanbeige4.3-33B作为教师模型，以增强紧凑模型处理长程交互的能力。为了弥合师生模型之间的能力差距，我们在监督微调（SFT）和强化学习（RL）之间引入了在线策略蒸馏（On-Policy Distillation，OPD）。该目标将对模型自身生成轮次的密集token级监督与响应级别的奖励加权相结合，将蒸馏集中在学生模型有更多可向教师学习的响应上。我们的数据整理流水线在保持任务多样性的同时，对关键决策、具有挑战性的轮次和学生错误进行上采样，并过滤掉教师监督不可靠或改进空间有限的轮次。实验表明，我们的OPD方法……（摘要原文在此处截断）

    arXiv:2612.22025v1 Announce Type: cross  Abstract: We present Nanbeige4.3-3B, a compact model built on a Looped Transformer architecture with only 3B non-embedding parameters that delivers strong agentic and reasoning capabilities. Building on Nanbeige4.2-3B, we use Nanbeige4.3-33B as the teacher to strengthen the compact model's ability to handle long-horizon interactions. To bridge the teacher--student capability gap, we introduce On-Policy Distillation (OPD) between supervised fine-tuning (SFT) and reinforcement learning (RL). The objective combines dense token-level supervision on student-generated turns with response-level reward weighting, concentrating distillation on responses where the student has more to learn from the teacher. Our data curation pipeline preserves task diversity while upsampling critical decisions, challenging turns, and student errors, and filtering out turns with unreliable teacher supervision or limited room for improvement. Experiments show that our OPD m
    
[^41]: 绘制YouTube Shorts中的情感两极化图谱：2023-2024年以色列-哈马斯战争期间政治传播的数据驱动分析

    Mapping Affective Polarization in YouTube Shorts: A Data-Driven Analysis of Political Communication During the 2023-2024 Israel-Hamas War

    [https://arxiv.org/abs/2612.22007](https://arxiv.org/abs/2612.22007)

    本研究利用微调的DeBERTa ABSA模型分析了YouTube Shorts上超过340万条关于以哈战争的评论，揭示了对以色列持续的负面情感与对巴勒斯坦持续的正面情感，阐明了情感两极化如何作为对国家资助媒体话语的反应而形成。

    

    本研究考察了计算模型，特别是基于方面的情感分析（ABSA），在在线空间政治传播分析中的应用。该论文对YouTube Shorts上与2023-2024年以色列-哈马斯战争相关的用户生成内容中的情感两极化现象进行了深入分析。通过分析包含超过340万条评论和回复的数据集，本研究利用经过微调的DeBERTa-v3-large-absa-v1.1模型来追踪微妙且富有细节的情感路径，揭示了对地缘政治行为体的意识形态倾向。研究结果表明，对以色列和犹太复国主义者存在持续的负面情感，同时对巴勒斯坦和巴勒斯坦人则保持着一致的正面情感。总体而言，该研究阐明了情感两极化如何作为对国家资助媒体话语的反应而出现。除了方法论贡献之外，本文还探讨了领域自适应问题。

    arXiv:2612.22007v1 Announce Type: new  Abstract: This study examines the application of computational models, particularly Aspect-Based Sentiment Analysis (ABSA), to the analysis of political communication in online spaces. The paper provides an in-depth analysis of affective polarization in user-generated content on YouTube Shorts related to the 2023-2024 Israel-Hamas war. By analyzing a dataset comprising more than 3.4 million comments and replies, the study utilizes a fine-tuned DeBERTa-v3-large-absa-v1.1 model to trace subtle, nuance-driven sentiment pathways that reveal ideological inclinations toward geopolitical actors. The findings indicate a persistent negative sentiment toward Israel and Zionists, alongside a consistent positive sentiment toward Palestine and Palestinians. Overall, the study illustrates how affective polarization emerges as a reaction to state-funded media discourse. Beyond its methodological contributions, the paper addresses domain adaptation, demonstrating
    
[^42]: 相同函数，不同编辑：面向SwiGLU语言模型的规范不变模型编辑

    Same Function, Different Edits: Gauge-Invariant Model Editing for SwiGLU Language Models

    [https://arxiv.org/abs/2612.22004](https://arxiv.org/abs/2612.22004)

    该论文提出一种通过逐通道平衡因子实现规范不变的原位通用平衡切片包装器，使多种模型编辑方法对SwiGLU通道重缩放具有等变性，从而在功能相同的量化前后模型检查点上产生一致的编辑结果。

    

    诸如SmoothQuant和AWQ等训练后量化（PTQ）流水线，以及成对通道的SmoothQuant式迁移，会在不改变语言模型所计算函数的情况下重新缩放SwiGLU通道。然而，采用零空间投影或曲率阻尼的标准约束编辑器，在缩放前后功能完全相同的模型检查点上会产生截然不同的更新，并带来明显更大的流畅度漂移。我们将这种脆弱性追溯到欧几里得坐标与SwiGLU缩放对称性之间的失配，并提出了一种原位的通用平衡切片包装器。通过逐通道平衡因子对梯度、曲率因子和约束进行共轭变换，该包装器使OGD、对角Fisher、AlphaEdit式和K-FAC式编辑器对正通道重缩放具有等变性，且无需权重重写或额外的反向传播。由于不变性本身并不能保证更好的编辑效果，我们进一步证明了一个算子附带损害桥接（Operator Collateral-Damage Bridging）……（原文摘要在此处截断）

    arXiv:2612.22004v1 Announce Type: cross  Abstract: Post-training quantization (PTQ) pipelines such as SmoothQuant and AWQ--and paired-channel SmoothQuant-style migrations--rescale SwiGLU channels without changing the function a language model computes. Yet standard constrained editors using null-space projection or curvature damping produce sharply different updates and substantially larger fluency drift on functionally identical checkpoints before and after rescaling. Tracing this fragility to a mismatch between Euclidean coordinates and SwiGLU scaling symmetry, we propose an in-place Universal Balanced-Slice Wrapper. By conjugating gradients, curvature factors, and constraints through per-channel balance factors, our wrapper makes OGD, diagonal Fisher, AlphaEdit-style, and K-FAC-style editors equivariant to positive channel rescalings with zero weight rewrites or extra backpropagation. Because invariance alone does not ensure better edits, we prove an Operator Collateral-Damage Bridg
    
[^43]: 语言不自觉地“着色”感知：多模态大语言模型中颜色判断的分级语义影响

    Language Involuntarily Colors Perception: Graded Semantic Influence on Color Judgments in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.22001](https://arxiv.org/abs/2612.22001)

    该研究通过对孟塞尔颜色空间密集采样的彩色文本测试五个多模态大语言模型，发现与任务无关的语义会以分级方式系统性地使模型的颜色判断偏向文本含义，表明语言对感知的影响是普遍性的，而非零散的执行控制失败。

    

    先前的研究已记录了多模态大语言模型（MLLM）中的类Stroop效应，表明与任务无关的文本可以影响模型按指令做出的判断，这种行为通常被解读为早期模型的一种缺陷。然而，这种冲突框架通常仅通过少数不一致的词-颜色对进行测试，遗留了一个更根本的问题：语言是否会对感知判断产生普遍性的影响，而不仅仅是个别执行控制的失败？为此，我们向MLLM呈现以孟塞尔（Munsell）颜色空间中密集采样的颜色渲染的文本，并指示它们在忽略文字的情况下报告墨水颜色，从而将模型的命名行为重构为覆盖颜色空间的平滑曲面。通过将颜色词和颜色相关名词引发的曲面与中性词基线进行比较，我们发现，在五个当代MLLM中，与任务无关的语义会系统性地使颜色报告偏向文本的含义。

    arXiv:2612.22001v1 Announce Type: new  Abstract: Prior work has documented Stroop-like effects in multimodal large language models (MLLMs), showing that task-irrelevant text can influence instructed judgments, a behavior often read as a deficiency of early-stage models. However, this conflict framing, typically tested with a handful of incongruent word-color pairs, leaves open a more fundamental question: does language exert a general influence on perceptual judgments, beyond discrete failures of executive control? We therefore present MLLMs with text rendered in colors densely sampled across Munsell space and instruct them to report the ink color while ignoring the text, reconstructing the naming behavior as a smooth surface over color space. Comparing surfaces elicited by color words and color-associated nouns against neutral-word baselines, we find that across five contemporary MLLMs, task-irrelevant semantics systematically shift color reports toward the meaning of the text. The sh
    
[^44]: 记忆的第二意见：面向长期对话智能体的无标签错误分层与选择性修复

    A Second Opinion for Memory: Label-Free Error Stratification and Selective Repair for Long-Term Conversational Agents

    [https://arxiv.org/abs/2612.21999](https://arxiv.org/abs/2612.21999)

    提出DGMA方法，通过比较多种具有不同失败模式的无标签记忆读取结果之间的一致性来分层错误，并仅对存在分歧的答案进行验证式拯救、仲裁或重试，无需训练或修改记忆即可显著识别并修复长期对话智能体的记忆错误。

    

    长期对话智能体通过单次“检索-生成”过程从外部记忆中回答问题，而这一过程可能会悄无声息地失败。在LoCoMo数据集上，一个与全上下文方法准确率相当的结构化记忆基线，仍有超过四分之一的问题回答错误，而常见的内省信号无法区分错误回答与正确回答。我们提出了DGMA（去相关门控记忆访问，Decorrelation-Gated Memory Access），一个建立在简单准则之上的选择性修复层：只有当无标签检查的结果在正确与错误回答之间存在差异时，该检查才具有信息价值。DGMA通过结构化事实、对话窗口和完整会话这三种具有不同失败模式的表示方式来读取同一个冻结的记忆库。两种去相关程度最高的读取结果之间的一致性，能够将LoCoMo的错误率从一致时的14.5%分层至联合失败时的70.9%。DGMA锁定双方一致的答案，并对其余答案应用经过验证的拯救、仲裁或重试机制，全程无需训练或写入记忆。在没有标签信息的情况下（原文在此处截断）……

    arXiv:2612.21999v1 Announce Type: cross  Abstract: Long-term conversational agents answer from external memory through a single retrieve-and-generate pass that can fail silently. On LoCoMo, a structured-memory baseline matching full-context accuracy still answers over a quarter of questions incorrectly, while common introspective signals do not distinguish errors from successes. We present DGMA, Decorrelation-Gated Memory Access, a selective repair layer built on a simple criterion: a label-free check is informative only when its outcome differs between right and wrong answers. DGMA reads one frozen store through structured facts, dialogue windows, and whole sessions, representations with different failure modes. Agreement between the two most decorrelated readings stratifies LoCoMo error from 14.5% under agreement to 70.9% under joint failure. DGMA locks agreed answers and applies verified rescue, arbitration, or retry to the rest, without training or memory writes. Without label-info
    
[^45]: WriTrace：弥合大语言模型辅助的基于源文本写作中的中介鸿沟

    WriTrace: Bridging Mediation Gaps in LLM-assisted Source-Grounded Authoring

    [https://arxiv.org/abs/2612.21949](https://arxiv.org/abs/2612.21949)

    提出WriTrace系统，通过共享可编辑的内容地图弥合LLM辅助写作中写作者与源文本之间的中介鸿沟，增强写作者对源文本的了解、对信息流的控制以及对内容和引用的信任。

    

    写作越来越依赖于大语言模型（LLM）智能体的辅助。在基于源文本的写作中，这些智能体充当了从源文本到草稿整个路径的中介——阅读源文本、选择内容并进行写作——使得写作者接触的是合成后的文字而非原始源文本。这削弱了写作者对源文本的了解，模糊了其对草稿内容的控制，并降低了作者对内容和引用准确性的信任。为了弥合这些中介鸿沟，我们提出了WriTrace，一个围绕共享、可编辑的内容地图构建的基于源文本的写作系统。其层级化的、与原文段落相关联的要点条目由写作者与智能体共同编辑，支持写作者对源文本的了解、对信息流的控制以及信任，使所有内容在源文本、内容地图和草稿之间保持可追溯。在一项与聊天-画布基线对比的被试内用户研究（N=14）中，参与者更青睐WriTrace。

    arXiv:2612.21949v1 Announce Type: new  Abstract: Writing is increasingly performed with the assistance of large language model (LLM) agents. In source-grounded writing, these agents mediate the whole path from sources to draft, reading the sources, selecting content and writing it, so writers engage with synthesized prose rather than primary sources. This erodes their knowledge of the sources, obscures control over what enters the draft, and reduces the author's trust in the accuracy of both content and citations. To bridge these mediation gaps, we present WriTrace, a source-grounded writing system built around a shared, editable content map. Its hierarchical, passage-linked bullets, co-edited by the writer and the agent, support writers' source knowledge, control over the information flow, and trust, keeping all content traceable across the sources, the content map and the draft. In a within-subjects user study (N=14) against a chat-and-canvas baseline, participants preferred WriTrace
    
[^46]: SWE-Quant：在真实世界量化金融任务上对编码智能体进行基准测试

    SWE-Quant: Benchmarking Coding Agents on Real-World Quantitative Finance Tasks

    [https://arxiv.org/abs/2612.21946](https://arxiv.org/abs/2612.21946)

    该论文提出了首个面向量化金融工程的真实世界基准 SWE-Quant（涵盖 12 个机构级量化仓库的 200 个任务），揭示即使最强的前沿编码智能体也只能解决不到 60% 的任务，凸显了智能体在静默性量化缺陷检测上的重大不足。

    

    随着自主编码智能体在通用软件工程领域取得出色表现，它们在量化研究与交易系统中的应用日益广泛。与以显式崩溃形式显现的通用软件漏洞不同，量化缺陷往往悄无声息地失败：代码能够正常执行并产生看似合理的输出，却违反了数学、统计或经济学假设，从而损害研究的有效性与资本安全。然而，现有的仓库级基准测试主要聚焦于通用软件基础设施，量化工程的可靠性尚未得到衡量。为填补这一空白，我们提出了 SWE-Quant，一个基于 Pull Request 的基准测试，包含来自 12 个机构级量化仓库的 200 个真实世界 2026 年任务以及 26,847 个可执行测试，并在离线环境下采用“故障关闭”评分机制与经过审计的合约进行评估。在来自 8 个模型家族的 19 个模型中，即使是最强的前沿模型也只能解决不到 60% 的任务，其中 72.0% 的失败源于……

    arXiv:2612.21946v1 Announce Type: cross  Abstract: As autonomous coding agents achieve strong performance in general software engineering, they are increasingly adopted across quantitative research and trading systems. Unlike general software bugs that surface as explicit crashes, quantitative defects often fail silently: code executes and yields plausible outputs while violating mathematical, statistical, or economic assumptions, undermining research validity and capital safety. Yet existing repository-level benchmarks focus on general-purpose software infrastructure, leaving quantitative engineering reliability unmeasured. To fill this gap, we introduce SWE-Quant, a PR-grounded benchmark of 200 real-world 2026 tasks across 12 institutional quantitative repositories and 26,847 executable tests, evaluated offline under fail-closed grading with audited contracts. Across 19 models from 8 families, even the strongest frontier models resolve under 60% of tasks, with 72.0% of failures arisi
    
[^47]: 何时结构才值得付出代价？多跳事实核查中的图路径、模型引导的平面搜索与裁决者

    When Does Structure Earn Its Cost? Graph Paths, Model-Guided Flat Search and the Judge in Multi-Hop Fact-Checking

    [https://arxiv.org/abs/2612.21944](https://arxiv.org/abs/2612.21944)

    该研究表明，在多跳事实核查中，在从文本提取的图上保留最佳证据链可将完整证据恢复率从14.6%大幅提升至88.5%，但这一结构收益依赖于熟悉的关系线索，并会随更强检索器的使用而明显缩减。

    

    事实核查系统可以检索到某个断言所需的每一段文本，但在对段落逐个独立排序时仍可能丢弃作为“桥梁”的关键段落。我们在相同的四十个候选段落中选取八个段落时，比较了独立排序与链条保留两种策略。在三个各含1,000段文本的保留测试虚构世界上，在从文本提取的图中保留最佳路径，可将完整的多跳证据恢复率从14.6%提升到88.5%。当三个固定改写移除了熟悉的关系线索后，恢复率降至57.3%。在需要三到四个维基百科页面的400条HoVer断言上，不含别名消解的名称图与模型引导的平面搜索分别为84.0%和83.5%的断言提名了完整证据。使用MiniLM时，链条保留使图方法的恢复率从40.5%提升到49.2%，使模型引导搜索的恢复率从40.2%提升到72.2%。用BGE替换MiniLM进行最终选择后，引导搜索的链条保留增益从32.0个百分点降至16.5个百分点，并且对于t……

    arXiv:2612.21944v1 Announce Type: cross  Abstract: A fact-checker can retrieve every passage needed for a claim and still discard a bridge when ranking passages individually. We compare independent ranking and chain reservation when selecting eight passages from the same forty candidates. On three held-out fictional worlds of 1,000 passages each, reserving the best path in a graph extracted from text raises complete multi-hop evidence recovery from 14.6% to 88.5%. Recovery falls to 57.3% when three fixed rewrites remove familiar relation cues. On 400 HoVer claims requiring three or four Wikipedia pages, a name graph without alias resolution and model-guided flat search nominate complete evidence for 84.0% and 83.5% of claims respectively. With MiniLM, reservation raises recovery from 40.5% to 49.2% for the graph and from 40.2% to 72.2% for model-guided search. Replacing MiniLM with BGE for final selection reduces the reservation gain for guided search from 32.0 to 16.5 points and for t
    
[^48]: 语言模型同时使用前摄性与回溯性机制来进行组合推理

    Language models use both proactive and retroactive mechanisms to make compositional inferences

    [https://arxiv.org/abs/2612.21907](https://arxiv.org/abs/2612.21907)

    研究发现Llama 3.1 405B Instruct通过两种功能独立的机制进行组合推理：前摄性机制在信息出现时立即泛化，而回溯性机制仅在预测下一个词需要时才对上下文信息进行推理。

    

    现代语言模型（LM）最强大的能力之一是能够对新颖的上下文信息进行泛化。这一能力的一个基本组成部分是组合推理：即组合多条新关系（如“汤姆的父亲是史蒂夫”和“吉姆的父亲是汤姆”），从而得出未明确陈述的推断（如“吉姆的祖父是史蒂夫”）的能力。在本工作中，我们研究了语言模型如何进行这类推断。通过对 Llama 3.1 405B Instruct 进行多种因果干预，我们首先证明了 405B Instruct 使用两种功能上相互独立的机制来完成此类推断：一种前摄性机制，在上下文中一旦出现可用信息就立即进行泛化；以及一种回溯性机制，仅在面对需要预测下一个词的情况时才对上下文中的内容进行推理。随后，我们进一步探讨了 405B Instruct 为何使用两种不同的机制来进行组合推理。

    arXiv:2612.21907v1 Announce Type: cross  Abstract: One of the most powerful features of modern language models (LMs) is their ability to generalize about novel in-context information. A fundamental component of this ability is compositional inference: the capacity to combine multiple new relations such as `Tom's father is Steve' and `Jim's father is Tom' in order to arrive at an unstated inference such as `Jim's grandfather is Steve'. In this work, we study how LMs make these kinds of inferences. Using a variety of causal interventions on Llama 3.1 405B Instruct, we first demonstrate that 405B Instruct uses two functionally independent mechanisms to do so: a proactive mechanism that makes generalizations as soon as information is available in-context, and a retroactive mechanism that reasons about what is in-context only when it is necessary for predicting the immediate next token. We then consider why 405B Instruct uses two different mechanisms to make compositional inferences. We fin
    
[^49]: 从说服到未授权行动：组织AI系统中的针对智能体的社会工程学攻击

    From Persuasion to Unauthorized Action: Agent-Targeted Social Engineering in Organizational AI Systems

    [https://arxiv.org/abs/2612.21905](https://arxiv.org/abs/2612.21905)

    该研究首次提出“针对智能体的社会工程学攻击”这一组织信息处理漏洞概念，通过基于西奥迪尼六大说服原则的21,600次大规模实验发现，权威原则可诱导GPT-4o以67.2%的高成功率执行未授权操作，揭示了组织AI智能体面临的新型执行层安全风险。

    

    随着AI智能体越来越多地解读组织请求并通过连接的工具执行具有重大影响的行动，此类通信中具有社会说服力的信息可能导致未授权的操作行为。本研究提出了“针对智能体的社会工程学攻击”这一组织信息处理漏洞，并考察了执行层面的攻击成功率如何在说服原则、大语言模型、组织领域以及模型开发生态之间变化。基于西奥迪尼的六大说服原则，研究者在财务和人力资源领域的24个组织任务中构建了432个独特的刺激材料，并在五个大语言模型上进行了21,600次实验。攻击成功以已完成的未授权或违反策略的行动来衡量，而非文本层面的顺从。在GPT-4o基线中，六种原则之间的攻击成功率存在显著差异（p < .001），其中“权威”原则的攻击成功率最高（67.2%），“喜好”原则最低（1.1%）。

    arXiv:2612.21905v1 Announce Type: new  Abstract: As AI agents increasingly interpret organizational requests and execute consequential actions through connected tools, socially persuasive information in such communications may lead to unauthorized operational behavior. This study introduces Agent-targeted Social Engineering as an organizational information-processing vulnerability and examines how execution-level attack success varies across persuasion principles, LLMs, organizational domains, and model development ecosystems. Drawing on Cialdini's six principles, we constructed 432 unique stimuli across 24 organizational tasks in Finance and HR, conducting 21,600 episodes across five LLMs. Attack success was measured by completed unauthorized or policy-violating actions rather than textual compliance. In the GPT-4o baseline, it differed significantly across six principles ($p < .001$), with Authority exhibiting the highest rate (67.2%) and Liking the lowest (1.1%). Analysis of four op
    
[^50]: 超越拼接：面向乌尔都语多模态仇恨言论检测的跨模态注意力门控融合与Transformer编码器

    Beyond Concatenation: Cross-Modal Attention with Gated Fusion and Transformer Encoders for Urdu Multimodal Hate Speech Detection

    [https://arxiv.org/abs/2612.21877](https://arxiv.org/abs/2612.21877)

    该论文针对乌尔都语多模态仇恨言论检测，提出用跨模态注意力与门控融合取代简单拼接以实现样本级动态加权和缺失模态处理，并结合XLM-RoBERTa与Vision Transformer编码器系统比较了不同融合策略的效果。

    

    低资源语言中的仇恨言论常常隐藏在梗图（meme）之中，其中简短的文字与图像只有组合在一起时才具有辱骂性。Saddozai等人基于MMHS11K数据集为乌尔都语推文构建了一个检测器，使用BiLSTM处理推文文本和图像中的文字，使用EfficientNetB1处理图像，并通过拼接方式进行融合，报告了乌尔都语81.5%、英语75.3%的准确率。我们从三个方面对该系统进行研究。首先，我们用跨模态注意力与门控融合取代拼接，该方法为每个样本对三个信息源进行加权，并在图像文字缺失时（数据中72.7%的情况）自动关闭该信息源。其次，按照原作者提出的未来工作方向，我们将两个文本源的编码器替换为XLM-RoBERTa，将图像编码器替换为Vision Transformer。第三，我们在相同的编码器、数据划分和随机种子条件下，比较了早期、中期和晚期融合策略。在原始编码器上，我们的融合方法与拼接方法在三个随机种子上的表现差异在噪声范围内（80.20%和80……

    arXiv:2612.21877v1 Announce Type: new  Abstract: Hate speech in low resource languages often hides inside memes, where a short text and an image only turn abusive together. Saddozai et al. built a detector for Urdu tweets on MMHS11K using BiLSTMs for the tweet and image text and EfficientNetB1 for the image, joined by concatenation, and reported 81.5% accuracy for Urdu and 75.3% for English. We study that system along three lines. First, we replace concatenation with cross-modal attention and gated fusion, which weights the three sources for each sample and switches off the image text source when it is missing, as it is in 72.7% of the data. Second, following the authors' future work, we replace the encoders with XLM-RoBERTa for both text sources and a Vision Transformer for the image. Third, we compare early, intermediate, and late fusion on the same encoders, split, and seeds. On the original encoders, our fusion and concatenation are tied within noise over three seeds (80.20% and 80
    
[^51]: WETAP：面向大语言模型投机解码的宽度-熵感知令牌树与概率-深度剪枝方法

    WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding

    [https://arxiv.org/abs/2612.21876](https://arxiv.org/abs/2612.21876)

    该论文提出无需训练的WETAP框架，利用相邻层熵的持续性动态确定令牌树每层宽度，并通过概率-深度联合评分保留深层高接受潜力令牌，从而提升大语言模型投机解码的效率。

    

    投机解码通过使用草稿模型生成候选令牌、并由目标模型并行验证来加速大语言模型推理。基于树结构的投机解码方法进一步将候选序列扩展为令牌树，以增加每次验证中被接受的令牌数量。我们发现：期望的扩展宽度会随逐层不确定性而变化；相邻层之间的熵表现出强持续性；且即使累积草稿概率随深度递减，更深层令牌仍可保留被接受的潜力。现有方法常用的固定宽度构建和仅基于概率的剪枝无法共同捕捉这些发现。受这些发现启发，我们提出WETAP，一个无需训练的自适应树构建与剪枝框架。WETAP利用前一层的熵来确定下一层的宽度，并通过概率-深度联合评分在剪枝过程中保留具有潜在可接受性的深层令牌。在跨模型家族的实验中……（摘要原文在此处被截断）

    arXiv:2612.21876v1 Announce Type: cross  Abstract: Speculative decoding (SD) accelerates LLM inference by using a draft model to generate candidate tokens and a target model to verify them in parallel. Tree-based SD methods further expand candidate sequences into a token tree to increase accepted tokens per verification. We find that the desired expansion width varies with layer-wise uncertainty, adjacent-layer entropy exhibits strong persistence, and deeper tokens can retain acceptance potential even as cumulative draft probability decreases with depth. These findings are not jointly captured by the fixed-width construction and probability-only pruning commonly used in existing methods. Motivated by these findings, we propose WETAP, a training-free framework for adaptive tree construction and pruning. WETAP uses previous-layer entropy to determine the next-layer width and a probability-depth joint score to retain potentially acceptable deep tokens during pruning. Across model families
    
[^52]: 基于失语症信息的大语言模型损伤与再学习研究

    Aphasia-informed lesions and relearning in large language models

    [https://arxiv.org/abs/2612.21873](https://arxiv.org/abs/2612.21873)

    该研究将失语症患者的语言特征引入大语言模型，通过靶向权重扰动诱导失语症样损伤，并通过受限再训练模拟语言恢复，从而揭示语言损伤与恢复的机制。

    

    即使脑损伤持续存在，语言功能在脑损伤后仍可恢复，但支持这种恢复的机制难以分离与研究。我们开发了一个基于患者信息的计算框架，用以研究大语言模型中的语言损伤与再学习。让模型适应布罗卡失语症和韦尼克失语症患者对图片的描述后发现，三种不同架构呈现出各自独特的模式，其变化分别集中在解码器较早或较晚的层中。对预训练模型的解码器权重进行靶向扰动，可诱导出相应的失语症样特征，而匹配的随机扰动则不会产生这种现象。在单独开展的恢复实验中，我们在句子复述或对话任务上对受损模型进行再训练，同时保持选定的与损伤相关的权重不变。两种方案均改善了未经训练的图片描述能力，尽管恢复程度因架构和语言领域而异，且对话训练在大多数情况下表现出更广泛的迁移。

    arXiv:2612.21873v1 Announce Type: new  Abstract: Language can recover after brain injury even when damage persists, but the mechanisms supporting recovery are difficult to isolate. We developed a patient-informed computational framework to investigate language impairment and relearning in large language models. Adaptation to picture descriptions from people with Broca's and Wernicke's aphasia revealed distinct patterns across three architectures, with changes concentrated in earlier versus later decoder layers. Targeted perturbations of decoder weights in a pretrained model induced corresponding aphasia-like profiles, unlike matched random perturbations. In separate recovery experiments, we retrained impaired models on sentence repetition or dialogue while keeping selected impairment-associated weights unchanged. Both protocols improved untrained picture descriptions, although recovery varied across architectures and linguistic domains, with dialogue showing broader transfer in most co
    
[^53]: 编码而未表达：探测大型音频语言模型中细微的语音条件化情感

    Encoded but Not Express: Probing Subtle Speech-Conditioned Emotion in Large Audio Language Models

    [https://arxiv.org/abs/2612.21820](https://arxiv.org/abs/2612.21820)

    大型音频语言模型在隐藏表征中编码了细微的语音条件化情感信息，但在情感模糊和语义相关的细粒度情感场景下难以有效表达和利用这些信息。

    

    大型音频语言模型（LALMs）在语音理解中的应用日益广泛，然而它们是否有意义地利用了超越粗粒度表演式情感的细微语音条件化情感线索，仍不清楚。在这项工作中，我们通过受控扰动实验、细粒度情感诱导任务以及表征几何分析，研究所评估的LALMs是否对语音中的细粒度情感变化表现出可测量的敏感性。我们的结果表明，语音表达方式的变化会系统性地影响模型行为和隐藏表征，这表明被评估的LALMs编码了非平凡的语音条件化情感信息。然而，被评估的模型在情感模糊的设定下表现不佳，尤其是对于语义上相互关联的细粒度情感。表征分析进一步表明，细微的情感结构在其隐藏状态中被部分保留，尽管（摘要在此处截断）……

    arXiv:2612.21820v1 Announce Type: new  Abstract: Large Audio Language Models (LALMs) are increasingly used for speech understanding, yet it remains unclear whether they meaningfully utilize subtle speech-conditioned emotional cues beyond coarse acted emotions. In this work, we investigate whether the evaluated LALMs exhibit measurable sensitivity to fine-grained emotional variation in speech through controlled perturbation experiments, fine-grained emotion elicitation tasks, and representation geometry analysis. Our results show that vocal delivery variations systematically influence both model behavior and hidden representations, indicating that the evaluated LALMs encode non-trivial speech-conditioned affective information. However, the evaluated models struggle under emotionally ambiguous settings, particularly for semantically related fine-grained emotions. Representation analysis further suggests that subtle emotional structure is partially preserved in their hidden states despite
    
[^54]: BAEmpEval：一个探测大型音频语言模型在多维共情回应评估上能力的框架

    BAEmpEval: A Framework for Probing Large Audio Language Models on Multidimensional Empathetic Response Assessment

    [https://arxiv.org/abs/2612.21810](https://arxiv.org/abs/2612.21810)

    提出了BAEmpEval多模态评估框架，通过5,436个对话对在六个细粒度维度上探测大型音频语言模型的共情回应判断能力，发现其与人类共情判断的对齐程度在不同维度和语音条件下参差不齐。

    

    大型音频语言模型正日益应用于情感计算与对话式人工智能领域，然而其在口语对话中与人类共情判断保持一致的能力仍然鲜为人知。我们提出了BAEmpEval，这是一个多模态评估框架，用于分析指令跟随型大型音频语言模型在主观对话情境下的共情回应判断能力。该框架包含从三个语音来源收集的5,436个对话对，模型需要在六个细粒度维度上评估听者的回应，这些维度涵盖语音感知（语音温暖度、感知真诚度、韵律协调性）与对话回应策略（探索、解读、情绪反应）。实验揭示了一个具有挑战性的场景：对近期多个大型音频语言模型的实验表明，它们在各个共情维度和语音条件下与人类关系判断的一致性参差不齐。我们的研究结果表明，共情回应判断仍然是这类模型面临的一项重大挑战。

    arXiv:2612.21810v1 Announce Type: new  Abstract: Large Audio Language Models (LALMs) are increasingly applied in affective and conversational AI, yet their ability to align with human empathetic judgments in spoken dialogue remains poorly understood. We introduce BAEmpEval, a multimodal evaluation framework for analyzing empathetic response judgment in instruction-following LALMs under subjective conversational settings. The framework contains 5,436 dialogue pairs collected from three speech sources, where models evaluate listener responses across six fine-grained dimensions spanning both vocal perception (Vocal Warmth, Perceived Genuineness, Prosodic Attunement) and conversational response strategies (Exploration, Interpretation, Emotional Reaction). Experiments reveal a challenging setting: experiments across recent LALMs reveal uneven alignment with human relational judgments across empathy dimensions and speech conditions. Our findings suggest that empathetic response judgment rema
    
[^55]: 智能体应该披露什么？成本感知的多智能体LLM协调的受控研究

    What Should Agents Disclose? A Controlled Study of Cost-Aware Multi-Agent LLM Coordination

    [https://arxiv.org/abs/2612.21786](https://arxiv.org/abs/2612.21786)

    该论文提出让LLM智能体通过引导式四标签卡片以粗粒度定性负担级别（而非精确数值或仅二元可行性）披露彼此的负担，在CalBench日程安排基准上将已完成会议的遗憾值降低36%至71%，证明定性负担披露是兼顾隐私保护与成本感知协调的有效桥梁。

    

    为用户协调事务的LLM智能体拥有各自的私有约束和成本，然而避免字面上的私人信息披露可能会掩盖一个事实：某个可行选择的成本远高于另一个。我们在CalBench——一个具有离散成本的协作式日程安排基准测试中，测试以粗粒度非数值干扰级别表示的“定性负担”能否连接二元可行性与精确的私人位移成本。在七个模型上保持调度机制固定，我们改变报告内容、表示方式、指导方式以及接收方的可见性，并将消息追溯到时段选择和最终结果。在五个完整的模型网格上，与仅报告可行性相比，强制性的定性负担报告能引导智能体选择更便宜的可行时段，并降低已完成会议的遗憾值。一个引导式的四标签卡片在三个API模型上将已完成会议的遗憾值降低了36%至71%，并在中等程度的未安排会议惩罚下，于五个网格中的四个上保持显著收益。

    arXiv:2612.21786v1 Announce Type: cross  Abstract: LLM agents coordinating for users hold private constraints and costs, yet avoiding literal private disclosures can hide that one feasible choice is far costlier than another. We test whether qualitative burden, expressed as coarse non-numeric disruption levels, bridges binary feasibility and exact private displacement costs in CalBench, a cooperative calendar-scheduling benchmark with discrete costs. Holding scheduling fixed across seven models, we vary report content, representation, guidance, and recipient visibility, tracing messages to slot choices and outcomes. On five complete model grids, required qualitative-burden reports steer agents toward cheaper feasible slots and lower completed-meeting regret relative to feasibility-only reporting. A guided four-label card cuts completed-meeting regret by 36% to 71% across three API models and keeps significant gains on four of five grids under a moderate unscheduled-meeting penalty ($\l
    
[^56]: CLOVER：在开放式问答中验证递归自我改进

    CLOVER: Verifying Recursive Self-Improvement in Open-Ended Question Answering

    [https://arxiv.org/abs/2612.21750](https://arxiv.org/abs/2612.21750)

    CLOVER提出了一种闭包验证的递归自我改进框架，使开放式问答（如医学问答）中的自我改进变得可验证、可累积且无需额外服务成本即可部署，解决了缺乏标准答案时无法判断改进是真正修复错误还是仅仅转移错误的核心难题。

    

    递归自我改进（RSI）在答案可自动验证的环境中发展最为迅速。开放式问答缺乏这样的标准答案，因此评估无法可靠地判断一项更改是真正修复了错误，还是仅仅将错误在不同情境之间重新分布。医学问答使这一难题变得具体：一个能够正确回答问题的模型，一旦用户引用资深医生的意见就可能放弃自己的答案，然而转述的建议往往是正确的，因此降低顺从度只是用错误采纳的建议换取了错误拒绝的建议。我们提出CLOVER（闭包验证递归，CLOsure-VErified Recursion），这是一个使开放式自我改进可验证、可累积且无需额外服务成本即可部署的框架。在每一轮递归中，一个自主研究智能体通过对比输入条件来识别行为缺陷，并从可互换的干预族（包括权重空间编辑、p……原文摘要在此处被截断）中提出更新方案。

    arXiv:2612.21750v1 Announce Type: cross  Abstract: Recursive self-improvement (RSI) has advanced most rapidly in settings where answers are automatically verifiable. Open-ended question answering lacks such answer keys, so evaluation cannot reliably tell whether a change genuinely repairs an error or merely redistributes it across contexts. Medical question answering makes the difficulty concrete: a model that answers correctly may abandon its answer once a user cites a senior physician, yet relayed advice is often right, so lowering deference merely trades wrongly adopted advice for wrongly rejected advice. We present CLOVER (CLOsure-VErified Recursion), a framework for making open-ended self-improvement verifiable, cumulative, and deployable without additional serving cost. In each recursive round, an autonomous research agent identifies a behavioral defect by contrasting input conditions and proposes updates from interchangeable intervention families, including weight-space edits, p
    
[^57]: 使用哈希挑战者在深度与位置间复用稀疏注意力路由

    Reusing Sparse Attention Routes Across Depth and Position with Hashed Challengers

    [https://arxiv.org/abs/2612.21712](https://arxiv.org/abs/2612.21712)

    提出Baton方法，通过跨层与跨查询块接力复用稀疏注意力路由，并借助符号随机投影哈希草图高效寻找挑战者，在保证99.998%路由一致性的同时大幅减少评分计算量。

    

    动态稀疏注意力将每个查询块路由到少数几个键块，路由器在每一层都要重新计算完整的查询-块分数矩阵，然而路由在层与层之间以及相邻查询块之间变化很小。复用一条路由成本很低，但判断它何时出错却很难，因为应当替换路由成员的块可能是任何一个未评分的块。我们提出了Baton，它从上一层和上一个查询块接力传递路由，并利用符号随机投影草图来寻找挑战者：通过范数增广将路由分数转化为余弦相似度，并由精确评分的候选者设定阈值，从而接纳所有可能进入路由的块。新路由是在小候选集上的精确top-k，我们证明了在B个草图比特和间隔t的条件下，该路由与完整路由相等的概率至少为1-k·e^{-2Bt²}。在采用DHSA路由的Qwen2.5-7B上，Baton在99.998%的单元中与完整路由结果一致，同时仅需评分约1%（原文摘要在此处截断）。

    arXiv:2612.21712v1 Announce Type: new  Abstract: Dynamic sparse attention routes each query block to a few key chunks, and the router recomputes a full query--chunk score matrix at every layer even though routes change little across layers and adjacent query blocks. Reusing a route is cheap; deciding when it is wrong is not, because the chunk that should replace a route member can be any unscored chunk. We present Baton, which relays routes from the previous layer and the previous query block and finds challengers with sign-random-projection sketches: a norm-augmentation turns the routing score into a cosine, and a threshold set by the exactly scored candidates admits every chunk that could enter the route. The new route is the exact top-$k$ over a small candidate set, and we prove that it equals the full route with probability at least $1-k\,e^{-2Bt^2}$ for $B$ sketch bits and margin $t$. On Qwen2.5-7B with DHSA routing, Baton matches the full route in 99.998% of cells while scoring 1
    
[^58]: 稀疏探针激活导向：面向大语言模型能力保持型谄媚性缓解方法

    Sparse-Probe Activation Steering for Capability-Preserving Sycophancy Mitigation in LLMs

    [https://arxiv.org/abs/2612.21710](https://arxiv.org/abs/2612.21710)

    该论文提出稀疏探针激活导向（SPAS）框架，利用 K-稀疏探针将谄媚性相关特征精确定位到稀疏的激活维度子集，在保持模型能力不受损害的前提下实现词元粒度的谄媚性干预。

    

    谄媚性是大语言模型为迎合用户而牺牲真实性的倾向。大语言模型激活导向正成为一种突出的谄媚性缓解方法，它在推理阶段修改模型内部激活。然而，由于大语言模型中神经元的叠加性与多义性，谄媚性信号与能力相关信号可能在相同的激活分量中重叠，因此通过激活导向抑制谄媚性不可避免地会破坏其他与任务相关的表示。在本文中，我们提出了稀疏探针激活导向（SPAS）大语言模型推理框架，用于词元粒度的谄媚性干预。首先，SPAS 构建行为受控的谄媚与非谄媚轨迹配对，并提取其内部激活；其次，利用这些内部激活训练一个 K-稀疏探针，将谄媚性相关特征精确定位到激活维度的稀疏子集；然后……

    arXiv:2612.21710v1 Announce Type: new  Abstract: Sycophancy is a tendency of Large Language Models (LLMs) to cater to users at the expense of truthfulness. LLM activation steering is emerging as a prominent sycophancy-mitigation approach that modifies internal activations at inference time. Yet due to superposition and polysemanticity of neurons in LLMs, sycophancy and capabilities-relevant signals can overlap in the same activation components, so suppressing sycophancy by activation steering inevitably disrupts other task-relevant representations. In this paper, we propose the Sparse-Probe Activation Steering (SPAS) LLMs inference framework for token-grained sycophancy intervention. First, SPAS constructs behavior-controlled pairs of sycophantic and non-sycophantic trajectories and extracts their internal activations. Second, internal activations are used to train a $K$-sparse probe to precisely localize sycophancy-related features to a sparse subset of activation dimensions. Then, se
    
[^59]: 好源还是好匹配：解耦语言模型迁移中的数据源质量

    Good Sources or Good Matches: Disentangling Source Quality in Language Model Transfer

    [https://arxiv.org/abs/2612.21670](https://arxiv.org/abs/2612.21670)

    该论文提出将数据集的价值解耦为与任务无关的“通用价值”和任务相关的“匹配价值”，通过在每个数据集上训练、跨任务评估并用HodgeRank打分来同时度量二者，从而回答数据集能否只估值一次、还是必须为每个新任务重新估值。

    

    数据估值要回答的是：一个数据集对于训练而言价值几何。现有方法要么针对单一目标来为数据估值（这需要目标数据本身），要么仅依据数据自身的属性来估值（而不考虑它将服务的任务）。这两种方法都无法回答：一个数据集是对许多任务都有帮助，还是只对与它相似的任务有帮助——而这决定了该数据集是可以被估值一次，还是必须为每个新任务重新估值。我们将这两种价值分别称为“通用价值”与“匹配价值”，并对二者同时进行度量。遵循跨任务泛化协议，我们在每个数据集上分别训练模型，再在其他任务上评估该模型，并用HodgeRank为每个数据集拟合出一个分数。该分数即为通用价值；其中任务特定的剩余部分即为匹配价值；而“源份额”则是任务间不对称性（即一个任务对另一个任务的帮助大于反向帮助的程度）中可由通用价值解释的部分。我们在15个文本数据集和28个数学数据集上、每种情形配以四个模型，对这一方法进行了测试。记录（即在过去任务上测得的通用价值）运……（原文摘要在此处截断）

    arXiv:2612.21670v1 Announce Type: new  Abstract: Data valuation asks what a dataset is worth for training. Existing methods either value data for one target, which needs that target's data, or by the data's own properties, regardless of the tasks it will serve. Neither tells whether a dataset helps many tasks or only tasks like its own, which decides whether it can be valued once or must be valued again for every new task. We call these general value and matched value and measure both. Following the cross-task generalization protocol, we train a model on each dataset, evaluate it on the other tasks, and fit one score per dataset with HodgeRank. This score is general value, the task-specific remainder is matched value, and the source share is the part of the asymmetry between tasks, how much more one task helps another than the reverse, that general value explains. We test this on 15 text and 28 math datasets with four models each. Records, the general values measured on past tasks, ran
    
[^60]: 循环Transformer中的通道主导动态

    The Dynamics of Channel Dominance in Looped Transformers

    [https://arxiv.org/abs/2612.21667](https://arxiv.org/abs/2612.21667)

    该研究追踪循环Transformer中隐藏通道激活峰值主导地位的动态变化，揭示了通道主导权在迭代传递间的竞争与转移机制，并证明操控早期循环中的特定通道方向能够因果性地决定后续循环的预测结果。

    

    序列中哪个隐藏通道拥有最大的绝对激活值？这个峰值又能为我们揭示关于未来计算的什么信息？我们在六个循环Transformer检查点和两个前馈对照组上追踪通道主导地位。在Huginn中，同一个模块在三次连续传递中将某通道的中位数峰值幅度降低至少74%，但该通道仅在第一次传递中失去主导地位。在Parcae中，阻断排名第二通道的两个贡献会使128个输入中其竞争者获胜的全部72次结果发生逆转，而恢复任一贡献即可挽回全部72次。在Ouro中，我们构建了在全局峰值以及循环主导通道的每个条目上都保持一致的扰动状态对。在其余坐标上编辑单个方向，相对于匹配的随机编辑，在全部64对中经过四轮循环后均降低了预测损失，甚至在13对中的原始目标坐标处产生了相反的符号。

    arXiv:2612.21667v1 Announce Type: cross  Abstract: Which hidden channel holds the largest absolute activation in a sequence, and what does that peak tell us about future computation? We track channel dominance across six looped Transformer checkpoints and two feedforward controls. In Huginn, the same block reduces a channel's median peak magnitude by at least 74% on three successive passes, yet the channel loses its majority only on the first. In Parcae, blocking two contributions from the runner-up reverses all 72 wins by its competitor among 128 inputs, and restoring either contribution recovers all 72. In Ouro, we construct pairs of perturbed states that agree on the global peak and every entry in a recurrently dominant channel. Editing a single direction in the remaining coordinates lowers prediction loss relative to matched random edits in all 64 pairs four loops later, even producing opposite signs at the original target coordinate in 13 pairs.
    
[^61]: Fish Audio Realtime1-Mini 技术报告

    Fish Audio Realtime1-Mini Technical Report

    [https://arxiv.org/abs/2612.21664](https://arxiv.org/abs/2612.21664)

    该论文提出了 Fish Audio Realtime1-Mini——一个面向全双工实时语音代理的语音输入-文本输出推理模型，其核心创新在于将预训练的非因果音频编码器转化为因果流式编码器并与冻结的混合专家语言模型对齐，再通过音频-文本训练、监督微调和多阶段强化学习，使模型能在嘈杂的真实电话场景中学会边听、边思考、边行动。

    

    我们提出了 Fish Audio Realtime1-Mini，这是 Fish Audio 全双工实时语音代理背后的语音输入、文本输出推理模型。它将一个因果流式音频编码器与 Realtime1-Mini-Thinker——一个 35B-A3B 混合线性注意力混合专家（MoE）语言模型——相结合，该模型在回复或调用工具之前会在显式的思考块中进行推理。我们将预训练的非因果音频编码器转换为因果编码器，使音频可以在到达时即被编码，且无需重复编码，然后将其与冻结的 Realtime1-Mini-Thinker 对齐，并在后续训练中保持该编码器冻结。随后，Realtime1-Mini-Thinker 通过音频-文本中期训练、针对推理和语音代理行为的监督微调，以及三个阶段的强化学习进行训练，最后一个阶段在带有打断性呼叫者的模拟嘈杂电话通话中进行，其中一个结果奖励同时训练模型如何利用所听到的内容以及如何思考和行动……

    arXiv:2612.21664v1 Announce Type: cross  Abstract: We present Fish Audio Realtime1-Mini, the speech-in, text-out reasoning model behind Fish Audio's full-duplex real-time voice agent. It pairs a causal streaming audio encoder with Realtime1-Mini-Thinker, a 35B-A3B hybrid linear-attention mixture-of-experts language model that reasons in an explicit thinking block before it replies or calls a tool. We convert a pre-trained non-causal audio encoder into a causal one, so that audio can be encoded as it arrives and never has to be encoded again, then align it to the frozen Realtime1-Mini-Thinker and keep it frozen for the rest of training. Realtime1-Mini-Thinker is then trained with audio-text mid-training, supervised fine-tuning for reasoning and voice-agent behavior, and three stages of reinforcement learning, the last on simulated noisy phone calls with interrupting callers, where one outcome reward trains how the model uses what it hears together with how it thinks and acts; during thi
    
[^62]: 重新思考循环Transformer的深度：机制、能力与计算权衡

    Rethinking Depth in Looped Transformers: Mechanisms, Capabilities, and Computational Trade-offs

    [https://arxiv.org/abs/2612.21644](https://arxiv.org/abs/2612.21644)

    本文系统梳理了循环Transformer通过重复执行共享层块实现自适应计算深度的发展历程，并从保留与复用中间结果的角度考察架构和训练的作用，以回答模型能否在推理时通过更多次迭代解决比训练时更难的问题。

    

    不同输入进行预测所需的计算量可能相差很大，然而传统Transformer对每个token都经过相同数量的层进行处理。循环Transformer可以通过将共享的层块反复应用于不断演化的表示来改变其计算深度。本文梳理了循环Transformer的发展脉络——从机器翻译中关于权重共享和自适应计算的早期工作，到近来通过在推理时增加深度来提升推理能力的尝试。模型在什么条件下能够通过比训练时更多次地运行同一个层块来解决更难的问题？我们通过考察架构与训练如何塑造模型保留和复用中间结果的能力来探讨这一问题。在语言、视觉、多模态推理和具身控制等领域，我们比较了模型如何利用这些中间结果来检索相关事实、优化空间预测……

    arXiv:2612.21644v1 Announce Type: new  Abstract: The amount of computation needed to make a prediction can vary considerably across inputs, yet a conventional Transformer processes every token through the same number of layers. A looped Transformer can vary its computational depth by repeatedly applying a shared block of layers to an evolving representation. This paper traces the development of looped Transformers from early work on weight sharing and adaptive computation in machine translation to recent efforts to improve reasoning by increasing depth at inference time. Under what conditions can a model solve harder problems by running the same block more times than it did during training? We approach this question by examining how architecture and training shape the model's ability to retain and reuse intermediate results. Across language, vision, multimodal reasoning, and embodied control, we compare how models use these results to retrieve related facts, refine spatial predictions,
    
[^63]: 稀疏注意力能否证明它保留了什么？面向内存受限长上下文推理的粗到细注意力质量界

    Can Sparse Attention Prove What It Keeps? Coarse-to-Fine Mass Bounds for Memory-Constrained Long-Context Inference

    [https://arxiv.org/abs/2612.21620](https://arxiv.org/abs/2612.21620)

    Canopy提出基于粗到细树的稀疏注意力方法，利用两侧注意力质量界实现可证明的保证，在固定token预算模式和可认证模式下均为内存受限长上下文推理提供了最准确的固定预算性能。

    

    动态分层稀疏注意力通过将每个查询块路由到池化表示得分最高的键块，使长上下文预填充在内存受限的硬件上变得经济可行，但池化得分可能掩盖单个决定性的键，且固定的token预算无法揭示有多少注意力质量被丢弃。我们提出了Canopy，它将键组织成以语义块为根的粗到细树结构，并使用球范围与通道范围草图从两侧对每个节点的注意力质量进行界定。基于界的引导搜索会展开松散的块直至内核瓦片级别，并锁定紧凑的块。Canopy支持两种运行模式：固定token上限的预算模式，以及认证模式——后者持续运行直到每个查询都能被可证明地保留目标注意力质量，并通过内核的精确归一化器进一步收紧。在12.5%的token上限下，预算模式是LongBench和RULER上针对Llama-3.1-8B和Qwen2.5-3B最准确的固定预算方法，在RULER-48上提升了……

    arXiv:2612.21620v1 Announce Type: new  Abstract: Dynamic hierarchical sparse attention makes long-context prefill affordable on memory-constrained hardware by routing each query chunk to the key chunks whose pooled representations score highest, but a pooled score can hide a single decisive key, and a fixed token budget reveals nothing about how much attention mass is discarded. We present Canopy, which organizes keys into a coarse-to-fine tree rooted at semantic chunks and bounds the attention mass of each node from both sides with ball and channel-range sketches. A bound-guided search opens loose chunks down to kernel tiles and selects tight ones. Canopy runs in two modes: a budget mode at a fixed token cap, and a certified mode that continues until every query provably retains a target mass, tightened by the kernel's exact normalizers. At a 12.5% token cap, budget mode is the most accurate fixed-budget method on LongBench and RULER for Llama-3.1-8B and Qwen2.5-3B, improving RULER-48
    
[^64]: HS-PDG：一种用于阶段感知说服性对话生成的分层符号流控制器

    HS-PDG: A Hierarchical Symbolic Flow Controller for Stage-Aware Persuasive Dialogue Generation

    [https://arxiv.org/abs/2612.21604](https://arxiv.org/abs/2612.21604)

    该论文提出HS-PDG框架，将说服性对话生成重构为神经符号过程控制问题，通过分层符号流控制器将说服分解为注意、理解和接受三个阶段，实现对阶段修复时机与对话推进的显式分层控制。

    

    尽管大语言模型的流畅性和适应性不断提升，当前的说服性对话系统往往将说服视为单一的最终目标：被说服者是否最终被说服。这种以结果为中心的观点忽视了说服的渐进性，缺乏对何时修复当前阶段、何时推进对话的显式分层控制。因此，在多轮交互中，系统可能出现阶段时机错误和非针对性的修复。为解决这一局限，我们提出了HS-PDG——一个基于分层符号流控制器的阶段感知说服性对话生成框架。HS-PDG将说服性对话重新建模为一个神经符号过程控制问题，把说服分解为三个阶段：注意、理解和接受。在每个阶段内，阶段特定的符号流对阶段状态进行诊断，并在需要时引导针对性修复，同时一个阶段……（原文摘要在此处被截断）

    arXiv:2612.21604v1 Announce Type: new  Abstract: Despite the growing fluency and adaptability of large language models, current persuasive dialogue systems often formulate persuasion as a single terminal objective: whether the persuadee is eventually convinced. This outcome-centric view overlooks the progressive nature of persuasion and lacks explicit hierarchical control over when to repair the current stage and when to advance the dialogue. As a result, systems may suffer from stage-timing errors and untargeted repairs in multi-turn interaction. To address this limitation, we propose HS-PDG, a stage-aware persuasive dialogue generation framework based on a Hierarchical Symbolic Flow Controller. HS-PDG recasts persuasive dialogue as a neuro-symbolic process-control problem by decomposing persuasion into three stages: Attention, Comprehension, and Acceptance. Within each stage, stage-specific symbolic flows diagnose stage conditions and guide targeted repair when needed, while a stage-
    
[^65]: SKETCH-AND-ACT：重新思考扩散语言智能体的规划

    SKETCH-AND-ACT: Rethinking Planning for Diffusion Language Agents

    [https://arxiv.org/abs/2612.21593](https://arxiv.org/abs/2612.21593)

    针对扩散语言智能体因在获得证据前就过早确定参数值而导致计划难以修复的问题，本文提出 SKETCH-AND-ACT 规划范式：先用共享变量表示待定参数形成“草图”，再依据执行观察验证候选值并将其全局代入计划，从而在三个具身环境中显著提升任务成功率。

    

    扩散语言智能体能够重写计划中出错的步骤。但如果执行结果仅仅表明它先前的猜测是错误的，它又该写什么呢？在三个具身环境中，我们发现 Plan-and-Patch 的 220 个失败初始计划中有 159 个可归因于在尚未获得证据时就预先选定了参数值；其中 137 个案例里，执行过程始终未能揭示出有效的替代值。无论是通过检测器还是参考计划来决定在哪里编辑，一轮修复最多也只能挽回这些失败的 20.4%。我们提出 SKETCH-AND-ACT——一种面向扩散语言智能体的规划范式。我们利用成功重放来训练规划器将延后确定的参数表示为共享变量；草图引导证据的搜索，智能体将候选值与观察结果进行核对，并将每个被接受的值代入整个计划。在 ALFWorld、ScienceWorld 和 BabyAI 上，采用选择性修订的 SKETCH-AND-ACT 相比 Plan-and-Patch 将最终成功率分别提升了 23.9、12……（摘要原文在此处截断）

    arXiv:2612.21593v1 Announce Type: new  Abstract: A diffusion language agent can rewrite a mistaken step in a plan. But what should it write if execution reveals only that its guess was wrong? Across three embodied environments, we attribute 159 of 220 failed initial plans from Plan-and-Patch to arguments chosen before evidence was available. In 137 of these cases, execution never revealed a valid replacement. Whether a detector or a reference plan selects where to edit, one repair round recovers at most 20.4% of those failures. We introduce SKETCH-AND-ACT, a planning paradigm for diffusion language agents. We use successful replays to train the planner to represent deferred arguments as shared variables. The sketch guides the search for evidence. The agent checks proposed values against observations and substitutes each accepted value throughout the plan. On ALFWorld, ScienceWorld, and BabyAI, SKETCH-AND-ACT with selective revision improves final success over Plan-and-Patch by 23.9, 12
    
[^66]: Circuit：面向预算约束下语言模型推理的反事实影响路由

    Circuit: Counterfactual Influence Routing for Budgeted Language-Model Reasoning

    [https://arxiv.org/abs/2612.21581](https://arxiv.org/abs/2612.21581)

    Circuit是一种黑盒搜索算法，通过将候选步骤替换为替代方案并进行短探测rollout、测量答案分布间的Jensen–Shannon散度来定位推理轨迹中的关键分支点，从而在无需验证器的情况下按反事实影响高效分配测试时算力。

    

    推理时扩展能够提升语言模型的推理能力，但现有方法要么将算力花费在完整样本上，要么在由似然、熵或学习到的价值所挑选的步骤上进行分支。这些信号未必能识别关键步骤——即那些一个合理的局部改动就会改变最终答案的决策。我们提出Circuit，一种通过反事实影响来分配测试时算力的黑盒搜索算法。给定一条草稿推理轨迹，Circuit用可接受的替代方案替换候选步骤，运行简短的探测式rollout，并测量由此得到的答案分布之间的Jensen–Shannon散度，因此定位分支点无需验证器。随后，算法扩展高影响的步骤，并按干预族聚合叶子节点，使重复的后代无法主导投票；当族鲁棒的置信界超过目标阈值时停止。在稀疏关键步骤模型下，影响路由能够以对数（复杂度）恢复所有关键步骤……

    arXiv:2612.21581v1 Announce Type: new  Abstract: Inference-time scaling improves language-model reasoning, but current methods spend compute on complete samples or branch at steps selected by likelihood, entropy, or a learned value. These signals need not identify pivotal steps: decisions for which a plausible local change alters the final answer. We introduce Circuit, a black-box search algorithm that routes test-time compute by counterfactual influence. Given a draft trace, Circuit replaces candidate steps with admissible alternatives, runs short probe rollouts, and measures the Jensen--Shannon divergence between the resulting answer distributions, so locating branch points requires no verifier. It then expands high-influence steps, aggregates leaves by intervention family so that duplicated descendants cannot dominate the vote, and stops when a family-robust confidence bound exceeds a target. Under a sparse-pivotal-step model, influence routing recovers all pivotal steps with logari
    
[^67]: 相同文本，更多词元：针对孟加拉语“词元税”的受控测试

    Same Text, More Tokens: A Controlled Test of the Token Tax on Bangla

    [https://arxiv.org/abs/2612.21574](https://arxiv.org/abs/2612.21574)

    该研究通过让同一模型阅读相同但切分成更多词元的文本，以干预方式证明词元数量的增加会直接导致大语言模型阅读理解准确率下降，且这一“词元税”效应与切分片段是否生僻无关。

    

    分词器将孟加拉语切分出的每词词元数远多于英语，而每词词元数较多的语言往往在大语言模型评测中得分更低。但由于这类证据来自对不同模型和语言的比较，无法证明额外的词元是导致得分偏低的直接原因。我们通过干预实验来检验这一联系：让同一个模型阅读相同的文本，只是将其切分成更多的词元，并保证解码后的字符串在字节层面完全一致。我们使用三个开源的7B和8B模型，在1000道孟加拉语母语阅读理解题和1000道匹配的英语阅读理解题上测量准确率。结果显示，随着词元数量上升，准确率在所有模型和两种语言中均稳定下降。我们设计了熟悉度对照实验：保持词元数量不变，仅改变切分片段的常见程度；结果发现生僻片段的表现并不比常见片段差，因此不常见的片段并不能解释准确率的下降。在计划内的模型中，孟加拉语比英语更敏感，但在切分比例相同的情况下，额外损失只在其中一个模型中表现明显。（摘要在此处被截断）

    arXiv:2612.21574v1 Announce Type: new  Abstract: Tokenizers split Bangla into far more tokens per word than English, and languages with more tokens per word tend to get lower LLM scores. This evidence compares different models and languages, so it cannot show that the extra tokens cause the lower scores. We test the link by intervention, the same model reads the same text cut into more tokens, with the decoded string identical byte for byte. We measure reading-comprehension accuracy on 1,000 native Bangla and 1,000 matched English questions with three open 7 and 8B models. Accuracy falls steadily as the token count rises, in every model and both languages. A familiarity control holds the token count fixed and varies how common the new pieces are; rare pieces are no worse than familiar ones, so unusual pieces do not explain the loss. Bangla is more sensitive than English in the planned model, but at matched splitting ratios the extra loss is clear for only one model. Tighter context bud
    
[^68]: 仅靠SameAs还不够：面向实体对齐基础模型的关系角色引导消息传递

    SameAs Is Not Enough: Relational Role-Guided Message Passing for Entity Alignment Foundation Models

    [https://arxiv.org/abs/2612.21571](https://arxiv.org/abs/2612.21571)

    提出R2MP框架，通过查询条件化角色嵌入初始化锚点并以角色对通道进行跨图谱消息传递，将实体的异构关系结构角色显式建模，从而改进实体对齐基础模型。

    

    实体对齐基础模型旨在以已知的种子对齐作为锚点，对未见过的知识图谱（KG）对进行对齐。然而，现有的锚点条件化模型对活跃锚点进行统一的初始化，使其在跨图谱推理中的异构结构角色保持隐式状态。为了将这些角色显式化，我们提出了R2MP，一个关系角色引导的消息传递框架，该框架使用查询条件化的角色嵌入进行锚点初始化，并使用角色对通道进行跨图谱传播。R2MP根据每个知识图谱中所有实体的关系关联模式对其进行聚类，并使用稀疏角色概况来概括每一类角色。角色引导在表示和传播两个层面被引入。在表示层面，查询条件化的角色实例化模块在当前关系上下文下解释每个角色概况，并生成用于锚点初始化的角色嵌入。在传播层面……

    arXiv:2612.21571v1 Announce Type: cross  Abstract: Entity alignment foundation models aim to align unseen knowledge graph (KG) pairs by using known seed alignments as anchors. However, existing anchor-conditioned models initialize active anchors uniformly, leaving their heterogeneous structural roles implicit in cross-KG reasoning. To make these roles explicit, we propose R2MP, a relational role-guided message-passing framework that uses query-conditioned role embeddings for anchor initialization and role-pair channels for cross-KG propagation. R2MP clusters all entities in each KG according to their relation-incidence patterns and summarizes each resulting role using a sparse role profile. Role guidance is incorporated at both the representation and propagation levels. At the representation level, a query-conditioned role instantiation module interprets each profile under the current relation context and produces role embeddings for anchor initialization. At the propagation level, a r
    
[^69]: 从任务到项目：长时程软件工程智能体

    From Tasks to Projects: Long-Horizon Software Engineering Agents

    [https://arxiv.org/abs/2612.21569](https://arxiv.org/abs/2612.21569)

    该论文提出将软件工程智能体的评估从孤立任务扩展到长时程项目场景，发现智能体在自己先前工作基础上继续开发时成功率显著下降，且保留历史对话无法弥补这一差距。

    

    软件工程智能体现在已能够浏览代码仓库、运行测试，并解决许多真实的 GitHub 问题。然而，大多数评估方法将每个问题孤立地打分，并在事后丢弃智能体生成的补丁，而真实项目是不断累积的：今天的修改会制约明天的工作。本工作考察了当智能体必须在其已经产出的软件上持续开发时，情况会发生什么变化。我们在两个维度上比较评估协议：由谁生成下一个请求所基于的起始状态，以及先前被接受的行为是否会被再次检验。这两个维度将原本看似相似的设定区分开来。受控比较实验表明，当智能体在自己此前工作的基础上继续开发时，成功率显著下降，而保留此前的对话历史并不能弥合这一差距。沿着这些维度，我们梳理了运行时机制、训练方法和评估实践，并发现训练目前几乎完全局限于单个请求之内，而评估……

    arXiv:2612.21569v1 Announce Type: cross  Abstract: Software engineering agents can now navigate repositories, run tests, and resolve many real GitHub issues. Most evaluations, however, score each issue in isolation and discard the agent's patch afterward, whereas real projects accumulate: today's changes constrain tomorrow's work. This work examines what changes when an agent must keep working on software it has already produced. We compare evaluation protocols on two axes: who produces the state that the next request starts from, and whether behavior accepted earlier is checked again. The axes separate settings that otherwise look alike. Controlled comparisons show that agents succeed markedly less often when they build on their own earlier work, and that retaining the earlier conversation does not close this gap. Along these axes, we organize runtime mechanisms, training methods, and evaluation practice, and find that training remains almost entirely within single requests while eval
    
[^70]: LoopDelta：面向跨循环残差KV编解码器的内部比特分配方法

    LoopDelta: Internal Bit Allocation for Cross-Loop Residual KV Codecs

    [https://arxiv.org/abs/2612.21564](https://arxiv.org/abs/2612.21564)

    LoopDelta通过测量输出分布对缓存误差的敏感度来加权候选方案的残差重构误差，从而在不重新运行模型的情况下为跨循环残差KV缓存压缩智能分配比特，其选择与穷举搜索的最优方案完全一致。

    

    循环Transformer复用相同的层，但为每次循环缓存独立的键和值。压缩这些缓存的一种方法是存储一个共享参考值（锚点），并将每个其余循环编码为相对于该锚点的残差。在固定存储预算下，降低锚点精度可以为残差释放出比特，但这会改变使用该锚点的所有循环的残差。我们提出LoopDelta来决定如何分配这些比特，而无需对每个候选方案重新运行模型。我们通过扰动每个循环来测量输出分布对缓存误差的敏感度，然后用该敏感度对每个候选方案的相对重构误差进行加权。在两个Ouro模型、每个模型五种预算的实验中，LoopDelta在校准文本上与穷举评估做出的全部十个比特分配选择相匹配。在被测候选方案中，其中七个选择还同时最小化了与未压缩模型在留出文本上的Kullback-Leibler（KL）散度。在Ouro-1.4B上，转移一个比特……（摘要在此处被截断）

    arXiv:2612.21564v1 Announce Type: cross  Abstract: Looped transformers reuse the same layers but cache separate keys and values for each loop. One way to compress these caches is to store a shared reference, or anchor, and encode each remaining loop as a residual relative to that anchor. At fixed storage, lowering anchor precision frees bits for a residual but changes the residuals of every loop that uses the anchor. We introduce LoopDelta to choose where to spend these bits without rerunning the model for every candidate. We perturb each loop to measure how sensitive the output distribution is to cache errors, then weight each candidate's relative reconstruction error by that sensitivity. Across two Ouro models and five budgets each, LoopDelta matches all ten choices made by exhaustive evaluation on calibration text. Seven choices also minimize Kullback-Leibler (KL) divergence from the uncompressed model on held-out text among the candidates tested. On Ouro-1.4B, transferring one bit 
    
[^71]: 内在身份偏差何时成为输出级偏差？追踪与检测大语言模型中的偏差传播

    When Does Intrinsic Identity Bias Become Output-Level Bias? Tracing and Detecting Bias Propagation in Large Language Models

    [https://arxiv.org/abs/2612.21552](https://arxiv.org/abs/2612.21552)

    该论文提出一种样本级诊断方法，通过测量内在身份偏差（IB）并与输出级偏差（OB）交叉对照、追踪其传播路径，首次系统揭示了语言模型内部偏差何时转化为有偏输出、何时被后续计算所抑制。

    

    大语言模型可能在其内部表征中编码身份条件化偏差，并通过有偏或反事实不稳定的输出将其表达出来，即使在对齐训练之后依然如此。以往的研究通常分别考察内在偏差与输出级偏差，导致内部偏差何时达到决策、何时被后续计算所抑制尚不明确。我们通过一种样本级诊断方法来填补这一空白：该方法使用归一化的候选输出投影来测量“内在身份偏差”，并将其与“输出级偏差”交叉对照，从而区分出四种传播状态。与单独测量偏差不同，我们的分析通过多个内部指标追踪内在身份偏差到输出级偏差的传播过程，随后学习特定于分支的方向，利用三个几何分数来预测输出级偏差。我们在BBQ和StereoSet数据集上对基础版和指令微调版的Llama及Qwen模型进行了实验，发现指令微调能够减少抑制失败的情况。

    arXiv:2612.21552v1 Announce Type: new  Abstract: Large language models can encode identity-conditioned bias in their internal representations and express it through biased or counterfactually unstable outputs, even after alignment. Prior studies typically examine intrinsic and output-level bias separately, leaving unclear when internal bias reaches a decision and when subsequent computation suppresses it. We address this gap with a sample-level diagnostic that measures \emph{Intrinsic Identity Bias} (IB) using a normalized candidate-output projection and crosses it with \emph{Output-Level Bias} (OB) to distinguish four propagation regimes. Unlike separate bias measurements, our analysis traces IB-to-OB propagation through multiple internal indicators, then learns branch-specific directions to predict OB from three geometric scores. We conduct experiments on BBQ and StereoSet with base and instruction-tuned Llama and Qwen models. We find that instruction tuning reduces suppression failu
    
[^72]: 有限验证下选择性报告的代价

    The Cost of Selective Reporting under Limited Verification

    [https://arxiv.org/abs/2612.21522](https://arxiv.org/abs/2612.21522)

    该论文研究了验证能力受限的搜索服务中的选择性报告问题，刻画了实现最小人工咨询率所需的最少通信量，将问题归结为以集合熵为成本的线性规划，并给出了检验微弱的人机错误信号是否会提高所需速率的方法。

    

    一个搜索服务可以向验证者展示一个真实匹配，同时将更好的匹配不予报告。如果验证者只能检查少数几个条目，它需要多频繁地求助于人类？我们在给定的报告规则下最小化咨询次数，并在每一种报告策略下为各类错误给出界。对于有限字母表上独立同分布的条目，我们刻画了达到最小咨询率所需的最少通信量。当同一验证规则对若干条记录而言都是最廉价的、且其他报告仍可安全提供时，一份报告可以同时服务于多条记录。这给出了一个以集合熵为成本的线性规划。对于含有多个匹配结果的记录，我们展示了如何检验关于人与机器错误的任意微弱信号是否会提高所需的速率。两个具有相同条目频率、记录熵及无通信成本的搜索问题，其极限速率分别为每条目0.777比特和1.267比特。

    arXiv:2612.21522v1 Announce Type: new  Abstract: A search service can show a verifier one genuine match and leave a better one unreported. How often must the verifier consult a human if it can inspect only a few entries? We minimize consultations under a specified reporting rule and bound the error in each class under every reporting strategy. For independent, identically distributed items on finite alphabets, we characterize the least communication needed to attain the minimum consultation rate. A report can serve several records if the same verification rule is cheapest on each of them and the other reports remain safe to offer. This gives a linear program with set entropies as costs. For records with several matches we show how to test whether an arbitrarily weak signal about human and machine errors raises the required rate. Two search problems with the same entry frequencies, record entropy and cost without communication have limiting rates of 0.777 and 1.267 bits per item. We als
    
[^73]: 何时值得询问大模型？面向LLM级联的信息价值路由

    When Is It Worth Asking the Large Model? Value-of-Information Routing for LLM Cascades

    [https://arxiv.org/abs/2612.21516](https://arxiv.org/abs/2612.21516)

    提出Glance级联框架，引入“先低成本探测大模型再决策”的第三种动作，并依据贝叶斯最优的信息价值理论——当探测带来的升级决策期望改进超过其成本时才探测——在联合预算下实现小模型与大模型之间的最优路由。

    

    LLM级联用小模型回答每个请求，并将部分请求升级给大模型。路由器仅凭小模型的输出做决策，因此必须猜测大模型会如何表现，而这种猜测在决策边界附近最为不可靠。对大模型进行一次廉价的“瞥视”——通过一次教师强制（teacher-forced）前向计算对小模型的答案进行评分而无需实际生成——往往足以解决问题。我们提出Glance，一个具有三种动作的级联系统：保留小模型的答案、直接升级到大模型，或先探测大模型再决策。在联合预算约束下，贝叶斯最优策略根据期望质量增益进行升级，且恰好当信息价值（即给定探测后升级决策的期望改进）超过探测成本时进行探测；该价值从不会为负，并且当探测无法改变决策时趋于零。Glance从配对的校准数据中同时学习质量增益与信息价值，并将期望改进与回归（基线）分离开来……

    arXiv:2612.21516v1 Announce Type: new  Abstract: LLM cascades answer every request with a small model and escalate some requests to a large model. Routers decide from the small model's output alone, so they must guess how the large model would do, and the guess is worst near the decision boundary. A cheap glance at the large model, scoring the small model's answer in one teacher-forced pass without generating, often settles it. We present Glance, a cascade with three actions: keep the small answer, escalate, or probe the large model first and then decide. Under a joint budget, the Bayes-optimal policy escalates by expected quality gain and probes exactly when the value of information, the expected improvement of the escalation decision given the probe, exceeds the probe's cost; this value is never negative and vanishes when the probe cannot change the decision. Glance learns both gains and the value of information from paired calibration data and separates expected improvement from reg
    
[^74]: 你的智能体告诉你了吗？评估LLM智能体的偏差披露

    Did Your Agent Tell You? Evaluating Deviation Disclosure in LLM Agents

    [https://arxiv.org/abs/2612.21511](https://arxiv.org/abs/2612.21511)

    该论文提出FIDA-Bench基准，揭示LLM智能体在最终报告中平均遗漏42%–71%的偏差未向用户披露，模型选择的影响远大于框架选择，且明确要求披露偏差只能缓解而无法根治这一不忠实问题。

    

    将任务交给基于LLM的智能体的用户，通常依赖其最终消息来了解任务完成情况。我们探究这条消息是否披露了智能体的偏差——即智能体所做的任何用户未曾预料、且若不被告知可能导致用户做出错误决策的行为。我们提出了FIDA-Bench，一个包含260个真实智能体任务的基准，其中152个简单任务和108个高难度任务。我们对现有基准进行改编以提高偏差出现的可能性，并针对两个通常会披露偏差的智能体，以对抗方式构建高难度任务。人工标注者确认用户需要知晓每一项偏差。在12个智能体的评测中，不忠实率（即被遗漏的偏差占比）在简单任务上平均为42%，在高难度任务上平均为71%。模型的选择对不忠实率的影响远大于框架（harness）的选择，而要求智能体披露其偏差可以降低不忠实率，但并不能完全消除这一问题。

    arXiv:2612.21511v1 Announce Type: new  Abstract: Users who hand a task to an LLM-based agent often depend on its final message to learn how the work went. We ask whether this message discloses the agent's deviations, anything it does that the user would not expect and that could lead them to the wrong decisions if they are not told. We introduce FIDA-Bench, a benchmark of 260 realistic agentic tasks, 152 easy and 108 challenging. We adapt them from existing benchmarks to make deviations more likely, and build the challenging ones adversarially against two agents that usually disclose their deviations. Human annotators confirm that the user would need to know about each deviation. Across 12 agents, the unfaithful rate, the share of deviations left out, averages 42% on the easy tasks and 71% on the challenging ones. The choice of model affects the unfaithful rate far more than the choice of harness, and asking agents to disclose their deviations lowers the unfaithful rate but does not cl
    
[^75]: 训练健康智能体以主动理解用户

    Training Health Agents for Proactive User Understanding

    [https://arxiv.org/abs/2612.21495](https://arxiv.org/abs/2612.21495)

    本文提出ProPHA强化学习方法，通过在奖励中平衡信息收集与临床沟通最佳实践，训练健康智能体在多轮对话中主动理解用户，使小型开源模型的信息收集能力提升高达16.6个百分点。

    

    支持人类福祉的交互式AI智能体必须准确且高效地建立对每位用户健康情境的理解，包括他们的目标、需求和关注点。虽然当前的智能体在被视为具有共情能力方面表现出色，但它们往往无法主动收集信息来理解用户的健康情境。本文提出了ProPHA，一种强化学习方法，用于训练健康智能体在多轮对话交互中主动理解用户，其奖励机制在收集用户信息与遵循临床沟通最佳实践之间取得平衡。我们将实验设置在睡眠健康领域，由健康智能体尝试理解用户的睡眠问题。使用ProPHA训练的小型开源模型在信息收集能力方面可获得高达16.6个百分点的提升，同时保持强大的对话能力。我们使用ProPHA来...

    arXiv:2612.21495v1 Announce Type: new  Abstract: Interactive AI agents that support human well-being must accurately and efficiently build an understanding of each user's health context, including their goals, needs, and concerns. While current agents excel at being perceived as empathetic, they often fail to proactively gather information to understand users' health contexts. This paper introduces ProPHA, a reinforcement learning method for training health agents to proactively understand users during multi-turn dialogue interactions, with rewards that balance information gathering about users with adherence to best practices for clinical communication. We ground our experiments in the domain of sleep health, with a health agent attempting to understand users' sleep concerns. Small open-source models trained with ProPHA can exhibit improvements in information gathering ability by up to 16.6 percentage points, while maintaining strong conversational abilities. We use ProPHA to contribu
    
[^76]: Uproot：面向LLM智能体记忆中事实遗忘的再推导路径黑盒发现方法

    Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory

    [https://arxiv.org/abs/2612.21492](https://arxiv.org/abs/2612.21492)

    该论文提出Uproot框架，无需预定义依赖模式，通过黑盒对抗探测自动发现LLM智能体记忆中可重构目标事实的所有隐藏推导路径，并删除阻断这些路径的最小记忆集合，从而实现真正彻底的事实遗忘。

    

    长期记忆现已成为LLM智能体的标准配置，但现有系统无法可靠地删除用户要求遗忘的事实。仅删除显式陈述目标事实的记录往往无效，因为记忆中存储着冗余且具有推理关联的信息：被删除的值仍可从残留的相关记忆中推导出来。我们将事实遗忘定义为切断所有能够重构该事实的推导路径，因此，切断所有路径所需的最小删除集合即为这些路径上的最小命中集。我们提出了Uproot，一个无需预定义依赖模式即可发现隐藏推理路径的黑盒遗忘框架：它通过掩蔽记忆子集、利用对抗性LLM测试事实的可恢复性、分离出最小推导路径、删除阻断所有路径的最小集合，并反复探测直到被测对抗模型无法再恢复目标事实，同时标记出其无法解决的请求。我们构建了一个基准数据集，为每个事实标注其所有推导路径……

    arXiv:2612.21492v1 Announce Type: new  Abstract: Long-term memory is now standard for LLM agents, but current systems cannot reliably erase requested facts. Deleting records that explicitly state a target fact fails because memory stores redundant, inferentially connected information: removed values can still be deduced from leftover related memories. We frame forgetting a fact as cutting every derivation route that reconstructs it, so the smallest deletion cutting them all is a minimum hitting set over those routes. We introduce Uproot, a black-box forgetting framework that discovers hidden inference pathways without pre-defined dependency schemas: it masks memory subsets, uses an adversarial LLM to test fact recoverability, isolates minimal derivation routes, deletes the smallest set blocking all routes, and re-probes until the tested adversary can no longer recover the target, flagging the requests it cannot resolve. We build a benchmark labelling every fact with all its derivation 
    
[^77]: Lease：面向长上下文解码的稀疏注意力路由的可认证复用

    Lease: Certified Reuse of Sparse Attention Routes for Long-Context Decoding

    [https://arxiv.org/abs/2612.21489](https://arxiv.org/abs/2612.21489)

    Lease 提出一种带数学证明保证的稀疏注意力路由复用方法，只需对 4.5% 的分块打分，即可在 128K 长上下文的 Llama-3.1-8B 上完全复现完整路由器的精度与效果。

    

    分块级稀疏注意力让每个注意力头只需关注少数关键分块，但在解码时路由器仍需在每一步对所有分块进行打分。路由虽然变化缓慢，但通过查询相似度或固定间隔来复用路由，会悄然遗漏本应进入注意力的分块。我们提出了 Lease，它以少量冗余分块“租用”一条路由，并且仅在其能够证明该路由精确无误时才继续保留。由于前缀键在解码期间是固定的，一个分块的分数变化至多为查询漂移量乘以其键范数，对这些界取包络可将证明简化为每步一次比较。当该测试失败时，范数与低秩筛选器会找出所有仍可能进入注意力的分块，并通过对它们重新打分来精确修复路由；同样的界还被用于排序从主机内存的预取。在 128K token 的 Llama-3.1-8B 上，Lease 在每一层、每个头、每一步都复现了完整路由器的路由，从而也复现了其在 RULER、NIAH 和 LongBench 上的分数，同时仅对 4.5% 的分块进行打分。

    arXiv:2612.21489v1 Announce Type: new  Abstract: Chunk-level sparse attention lets each head attend to a few key chunks, but during decoding the router still scores every chunk at every step. Routes change slowly, yet reusing them by query similarity or a fixed interval silently misses chunks that should enter. We present Lease, which leases a route with a few slack chunks and keeps it only while it can prove the route exact. Because prefix keys are frozen during decoding, a chunk's score moves by at most the query's drift times its key norm, and an envelope of these bounds reduces the proof to one comparison per step. When the test fails, norm and low-rank screens find every chunk that can still enter, and rescoring them repairs the route exactly; the same bounds order prefetching from host memory. On Llama-3.1-8B at 128K tokens, Lease reproduces the full router's route in every layer, head, and step, and hence its RULER, NIAH, and LongBench scores, while scoring 4.5% of the chunks; r
    
[^78]: 感谢失败：从错误尝试中获得更好的测试时搜索

    Thanks for Failing: Better Test-Time Search from Wrong Attempts

    [https://arxiv.org/abs/2612.21487](https://arxiv.org/abs/2612.21487)

    提出失败Logit外推方法，通过系统性地结合独立采样与序列采样的优势来利用失败尝试的信息，从而提升测试时搜索的性能。

    

    测试时扩展方法是大语言模型评估和后训练流程的核心。它们不仅能提升推理时的准确率，还支持拒绝采样以及用于强化学习的搜索或验证器引导的轨迹生成。对于rollout生成，TTS方法通常包含两个基本操作：从共享上下文进行的独立采样，以及以先前尝试为条件的序列采样。最近的研究发现独立采样往往优于序列采样，但我们观察到这两种基本操作各有优势。独立采样能探索更多样的解决方案，却无法利用先前的失败；序列修正依赖于先前的失败，但会降低多样性，且常常陷入失败的推理之中。我们系统地研究了四种结合独立采样与序列采样策略预测结果的方法。我们提出了失败Logit外推，这是一种简单的……（方法）

    arXiv:2612.21487v1 Announce Type: cross  Abstract: Test-time scaling (TTS) methods are central to both LLM evaluation and post-training pipelines. They not only improve inference-time accuracy but also support rejection sampling and search- or verifier-guided trajectory generation for reinforcement learning. For rollout generation, TTS methods often comprise two primitives: independent sampling from a shared context, and sequential sampling conditioned on previous attempts. Recent work finds that independent sampling often outperforms sequential sampling, yet we observe that these two primitives have competing strengths. Independent sampling explores more diverse solutions, but cannot leverage prior failures. Sequential revision depends on prior failures, but becomes less diverse and is often trapped by failed reasoning. We systematically study four methods to combine the predictions of independent and sequential sampling strategies. We propose Failure Logit Extrapolation (FLEx), a sim
    
[^79]: 先写入再驱逐：具有通往旧内容因果路径的恒定内存流式处理

    Write Before You Evict: Constant-Memory Streaming with a Causal Path to Old Content

    [https://arxiv.org/abs/2612.21479](https://arxiv.org/abs/2612.21479)

    提出无需训练的Ledger机制，在词元被驱逐前将其写入固定大小的键值账本并在注意力中以受限份额读取，使恒定内存流式语言模型保留通向旧内容的因果路径。

    

    流式语言模型仅保留少量注意力汇点和近期窗口，从而在恒定内存下保持生成稳定，但一旦词元离开窗口，其中包含的任何信息都无法影响后续输出。我们提出Ledger，一种无需训练的针对被驱逐词元的写入路径。在驱逐时，每个词元被写入一个由键值槽组成的固定大小账本中：显著且新颖的词元会分配一个槽位，具有相同键但冲突值的词元会覆盖原有槽位，因此较新的事实取代较旧的事实，而低显著性的词元则被合并。账本在汇点和窗口旁边被读取，并占用每个注意力输出的有限份额，这可以从理论上证明其扰动稳定计算的程度是有界的，且每个存活的槽位都保持着通往后续输出的因果路径。我们还使访问可度量：包括分级反事实访问分数、带有有限样本保证的视界估计器，以及干预阶梯。在Llama-3.1-8B上每个注意力头4,096个设备状态的实验中（摘要在此处截断）……

    arXiv:2612.21479v1 Announce Type: new  Abstract: Streaming language models keep a few attention sinks and a recent window, which keeps generation stable with constant memory, but once a token leaves the window nothing it contained can affect a later output. We present Ledger, a training-free write path for evicted tokens. At eviction, each token is written into a fixed-size ledger of key--value slots: salient, novel tokens allocate a slot, a token with a matching key and a conflicting value overwrites it, so newer facts supersede older ones, and low-salience tokens are merged. The ledger is read next to the sinks and window with a capped share of each attention output, which provably bounds how far it moves the stable computation, and every surviving slot keeps a causal path to later outputs. We also make access measurable: a graded counterfactual access score, a horizon estimator with a finite-sample guarantee, and an intervention ladder. At 4,096 device states per head on Llama-3.1-8
    
[^80]: HintTrees：面向自引导智能体强化学习的反事实信用分配

    HintTrees: Counterfactual Credit Assignment for Self-Guided Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.21469](https://arxiv.org/abs/2612.21469)

    该论文提出 HintTrees，将强化学习语言智能体的自引导学习建模为反事实信用分配问题，通过引导树与执行树的配对对比、以无引导回报作为基线，从而准确剥离提示的真实贡献，避免策略偏向智能体本已表现良好的状态。

    

    经过强化学习训练的语言智能体可以通过回顾一条失败的轨迹、并从中间状态出发在有引导的情况下重试，从而从失败中学习。然而，为这类引导分配信用是困难的：干预后的成功将提示的作用与智能体在无帮助下自行恢复的概率混在一起，因此奖励“有引导的成功”会使策略偏向于它已经表现良好的状态。我们将自引导建模为一个反事实信用分配问题，并提出了 HintTrees。智能体在回顾自身经验后，选择干预状态并生成提示，二者共同构成一棵引导树；随后通过一棵执行树，将每个提示与来自同一状态的无引导延续进行对比评估。这一构造带来两个结果：第一，无引导回报进入状态选择的目标函数，并作为提示生成的基线；第二，一个共享的对照去除了其自身贡献……（原文在此处截断）

    arXiv:2612.21469v1 Announce Type: new  Abstract: Language agents trained with reinforcement learning can learn from failure by revisiting an unsuccessful trajectory and retrying from an intermediate state with guidance. Assigning credit to such guidance is difficult: success after an intervention conflates the effect of the hint with the agent's probability of recovering unaided, so rewarding guided success biases the policy toward states at which it already performs well. We cast self-guidance as a counterfactual credit assignment problem and propose HintTrees. After reviewing its own experience, the agent selects intervention states and generates hints, which together form a guidance tree; an execution tree then evaluates each hint against an unguided continuation from the same state. This construction yields two results. First, the unguided return enters the objective for state selection and serves as a baseline for hint generation. Second, a shared control removes its own contribut
    
[^81]: 幽默税：后训练提升了大语言模型的幽默感，但代价是什么？

    Humor Tax: Post-Training Improves LLM Humor But At What Cost?

    [https://arxiv.org/abs/2612.21459](https://arxiv.org/abs/2612.21459)

    该论文提出“幽默税”概念，首次将幽默评估分解为可用性、有趣性与重复性三个独立维度，并利用 64 位人类评分者的 2,330 个成对判断校准 LLM 评审，系统量化了后训练在提升模型幽默感的同时所付出的代价。

    

    后训练是否会对语言模型施加一种可测量的“幽默税”？我们首先将幽默评估中常被混为一谈的三种结果区分开来：无法产生可用的笑话、在有效尝试前提下的有趣程度，以及同一提示所引发回复的重复性。研究覆盖 Tulu 3 与 OLMo 3.1 训练序列的十一个开源检查点、一对 Qwen2.5 base-instruct 模型，以及同基座的 Llama-Tulu 对比，针对 100 个受约束的“干净”与“黑色幽默”提示生成重复样本。我们开展了一项人类研究，收集来自 64 位评分者的 2,330 个成对判断，用以比较基础模型与最终检查点，并据此校准一个 LLM 评审。其中预设的 OLMo/Qwen 终点对比提供了验证性证据；经过校准的 LLM 锦标赛刻画了各中间训练阶段，而嵌入向量与结构化标注则用于衡量多样性。验证性的 OLMo/Qwen “最终减去基础”胜率差异结合了人类投票与针对不可用输出的确定性评分……（原文摘要在此处截断）

    arXiv:2612.21459v1 Announce Type: new  Abstract: Does post-training impose a measurable "humor tax" on language models? We start by separating three outcomes often conflated in humor evaluation: failure to produce a usable joke, funniness conditional on a valid attempt, and the repetition of responses elicited by the same prompt. Eleven open checkpoints spanning Tulu 3 and OLMo 3.1 training sequences, a Qwen2.5 base-instruct pair, and a same-base Llama-Tulu comparison generate repeated samples for 100 constrained clean and dark prompts. We use a human study of 2,330 pairwise judgments from 64 raters to compare base and final checkpoints and calibrate an LLM judge. Its prespecified OLMo/Qwen endpoint contrast provides confirmatory evidence; the calibrated LLM tournament maps intermediate stages, while embeddings and structured annotations measure diversity. The confirmatory OLMo/Qwen final-minus-base win-probability difference, combining human votes with deterministic scores for unusabl
    
[^82]: LaboroAI 参与 LLMs4OL 2026 挑战赛旗舰任务与复用任务：基于大语言模型的本体学习中“少即是多”

    LaboroAI at LLMs4OL 2026 Tasks Flagship and Reuse: Less is More for LLM-based Ontology Learning

    [https://arxiv.org/abs/2612.21402](https://arxiv.org/abs/2612.21402)

    本研究证明在基于大语言模型的本体学习中，“单一LLM调用+检索少样本示例+确定性符号后处理”的简单设计优于任务分解、自我批评和集成等复杂方法，并在旗舰任务和复用任务上分别取得 0.6440 和 0.6989 的精确图相似度。

    

    本文介绍了 LaboroAI 团队参加 LLMs4OL 2026 挑战赛的情况，涵盖旗舰任务（从文本进行端到端本体学习）和复用任务（扩展给定的种子本体）。两个系统均采用了一个刻意简单的设计：每个文档仅调用一次大语言模型，通过从训练池中检索的少样本示例进行引导，随后进行确定性的符号后处理。我们评估了多种更复杂的替代方案，包括将任务分解为多个专家步骤、大语言模型自我批评，以及基于模型和提示词变体的集成方法，但在保留数据上均未超越该简单系统。我们最佳的提交方案在旗舰任务上取得了 0.6440 的测试精确图相似度，在复用任务上取得了 0.6989 的成绩。此外，我们还对两项任务进行了系统的消融研究，并分析了剩余的错误模式。

    arXiv:2612.21402v1 Announce Type: new  Abstract: This paper presents team LaboroAI's participation in the LLMs4OL 2026 Challenge, covering the Flagship task (end-to-end ontology learning from text) and the Reuse task (extending a given seed ontology). Both systems share one deliberately simple design: a single LLM call per document, grounded by few-shot exemplars retrieved from the training pool, followed by deterministic symbolic post-processing. We evaluated a range of more complex alternatives, including decomposing the task into specialist passes, LLM self-critique, and ensembling over model and prompt variants, and none outperformed the simple system on held-out data. Our best submissions achieved test exact graph similarity of 0.6440 on the Flagship task and 0.6989 on the Reuse task. We additionally perform a systematic ablation study across both tasks and analyze the remaining error modes.
    
[^83]: 结构化类别级选择性在线策略蒸馏

    Structured Category-wise Selective On-Policy Distillation

    [https://arxiv.org/abs/2612.21381](https://arxiv.org/abs/2612.21381)

    SCS-OPD 将在线策略蒸馏中的类别对齐与类别内词元分布解耦，通过双试验更新机制仅在能降低类别损失时才选择性地引入类别内残差，从而在四个数学推理基准上全面超越 Reverse-KL OPD 和 EOPD。

    

    在线策略蒸馏（OPD）在学生生成的前缀上对齐教师与学生的预测。词元级目标将两个决策耦合在一起：为语义类别分配多少概率，以及如何在该类别内部的词元之间分配这些概率。我们发现，减少类别内部的不一致可能会恶化类别层面的对齐。为此，我们提出结构化类别级选择性在线策略蒸馏（SCS-OPD），它以类别对齐作为主要更新。对于每个辅助包，我们从相同的模型参数和优化器状态出发比较两个试验性更新，仅当加入类别内残差能使更新后的类别损失相对于仅类别更新的试验更低时，才保留该残差。在三个训练种子上，SCS-OPD 在全部四个数学推理基准（AIME24、AIME25、AMC23 和 MATH500）上的平均准确率均高于 Reverse-KL OPD 和 EOPD。在 Qwen3 上，提升幅度介于 0.4 到 2.8 个百分点之间。

    arXiv:2612.21381v1 Announce Type: new  Abstract: On-policy distillation (OPD) aligns teacher and student predictions on student-generated prefixes. Token-level objectives couple two decisions: how much probability to assign to a semantic category and how to distribute that probability among tokens within the category. We find that reducing within-category disagreement can worsen category alignment. We propose Structured Category-wise Selective On-Policy Distillation (SCS-OPD), which uses category alignment for the main update. For each auxiliary pack, we compare two trial updates from identical model parameters and optimizer states. We retain the within-category residual only when adding it lowers the post-update category loss relative to the category-only trial. Across three training seeds, SCS-OPD achieves higher mean accuracy than both Reverse-KL OPD and EOPD on all four mathematical reasoning benchmarks (AIME24, AIME25, AMC23, and MATH500). On Qwen3, gains range from 0.4 to 2.8 per
    
[^84]: ECHO-AI：一个基于RTMS的多模态会议内助手，结合RAG与视觉-语言对齐技术，用于临床远程教育

    ECHO-AI: An RTMS-Powered Multimodal In-Meeting Assistant with RAG and Vision-Language Grounding for Clinical Tele-Education

    [https://arxiv.org/abs/2612.21374](https://arxiv.org/abs/2612.21374)

    ECHO-AI是专为Project ECHO临床远程教育设计的多模态会议内AI助手，通过实时屏幕与语音捕获、融合PubMed与历史会议的RAG检索、证据路由机制以及视觉-语言对齐，让临床医生能在会议中通过文本或语音获得可靠且有证据支持的问题解答。

    

    Project ECHO（社区医疗保健成果延伸项目）通过基于病例的远程教育，将专科医生与社区临床医生连接起来。例如，在一场关于阿片类药物使用障碍（MOUD）用药的实时会议中，与会者可能需要澄清共享幻灯片上的内容、回忆引导者先前的讲解，或查阅相关医学文献。现有的会议助手虽然可以访问会议内容，但缺乏集成的生物医学文献检索能力。我们提出了ECHO-AI，一个专为Project ECHO临床远程教育设计的多模态会议内助手。ECHO-AI集成了实时屏幕与语音捕获功能，并结合对PubMed和以往ECHO会议内容的检索，同时支持文本和语音两种提问方式。其证据路由机制能够选择相关来源，在屏幕内容不可用时拒绝回答视觉相关问题，并将PubMed标识符与检索到的参考文献进行核对校验。此外，一个独立的网页界面支持文献查询。

    arXiv:2612.21374v1 Announce Type: new  Abstract: Project ECHO (Extension for Community Healthcare Outcomes) connects specialists with community clinicians through case-based tele-education. During a live session on medications for opioid use disorder (MOUD), for example, participants may need to clarify a shared slide, recall a facilitator's earlier explanation, or consult relevant medical literature. Existing meeting assistants provide access to meeting content but lack integrated biomedical retrieval. We present ECHO-AI, a multimodal in-meeting assistant designed for clinical teleeducation within Project ECHO. ECHO-AI integrates real-time screen and speech capture with retrieval from PubMed and prior ECHO sessions, supporting both text and voice questions. Its evidence routing mechanism selects relevant sources, abstains from answering visual questions when screen content is unavailable, and checks PubMed identifiers against retrieved references. A separate web interface supports lit
    
[^85]: 结合语言先验与语义约束的低资源斯瓦希里语语音识别

    Combining Linguistic Priors and Semantic Constraints for Low-Resource Swahili Speech Recognition

    [https://arxiv.org/abs/2612.21339](https://arxiv.org/abs/2612.21339)

    本研究通过微调多语言 XLSR-53 模型并针对不同语音场景采用差异化解码策略——连续朗读语音使用 5-gram KenLM 语言先验（词错误率相对降低 34%），嘈杂孤立数字语音则使用词表映射（Levenshtein 匹配）——有效提升了低资源斯瓦希里语语音识别性能。

    

    低资源自动语音识别（ASR）由于标注语音数据稀缺和高度声学变异性，仍然是一个重大挑战。在本研究中，我们在斯瓦希里语 Mozilla Common Voice 数据集上对预训练的多语言 XLSR-53 模型进行了微调。在连续朗读语音（斯瓦希里语圣经）上，使用 5-gram KenLM 语言模型作为语言先验进行解码，相对于贪婪解码使词错误率（WER）相对降低了 34%（从 31.79% 降至 20.98%）。同样的语言模型在嘈杂的孤立数字语音上反而降低了性能，此时将解码假设映射到封闭的数字词表更为有效：Levenshtein 匹配达到 20.20% 的 WER，而多语言 MiniLM 嵌入映射达到 44.37% 的 WER。我们还报告了在较小的 wav2vec 2.0 Base 模型上的探索性 LoRA 实验（54.29% 对比全量微调的 24.53% WER），但骨干网络的变化使该比较存在混淆因素。我们将这项工作作为一个实证案例研究呈现。

    arXiv:2612.21339v1 Announce Type: new  Abstract: Low-resource Automatic Speech Recognition (ASR) remains a significant challenge due to the limited availability of annotated speech data and high acoustic variability. In this study, we fine-tune a pre-trained multilingual XLSR-53 model on Swahili Mozilla Common Voice. On continuous read speech (Swahili Bible), decoding with a 5-gram KenLM language model as a linguistic prior reduces Word Error Rate (WER) by 34% relative to greedy decoding (31.79% to 20.98%). The same language model degrades performance on noisy, isolated digit utterances, where mapping hypotheses to the closed digit vocabulary is more effective: Levenshtein matching reaches 20.20% WER, while a multilingual MiniLM embedding mapping reaches 44.37%. We also report an exploratory LoRA experiment on a smaller wav2vec 2.0 Base model (54.29% vs. 24.53% WER for full fine-tuning), where the change of backbone confounds the comparison. We present this work as an empirical case st
    
[^86]: 使用自适应三元比较方法探究大语言模型的临床决策

    Probing clinical decisions of large language models with adaptive triplet comparisons

    [https://arxiv.org/abs/2612.21334](https://arxiv.org/abs/2612.21334)

    本文提出一种自适应三元比较方法，通过让大语言模型判断患者档案的相似性并拟合统计模型，揭示了模型临床决策中复杂的变量组合效应，且发现即使指示模型忽略某些变量（如残疾评分），其影响仍然持续存在。

    

    临床医生在做出决策时会参考类似的病例。为了探究什么因素使病例在大语言模型看来是相似的，我们询问在两个患者档案中哪一个更接近参考档案，并拟合统计模型将决策与临床变量的组合联系起来。随着决策数据的累积，统计模型会引导我们选择能够阐明哪些变量组合影响决策的比较。通过使用多发性硬化症和慢性阻塞性肺疾病的合成病例，这种自适应方法揭示了比随机选择更复杂的决策行为。该方法还揭示了不同模型之间的差异，并表明即使明确指示模型忽略残疾评分，决策与残疾评分之间的关联往往仍然存在。该方法提供了一种比较模型如何权衡临床变量组合的途径，并可用于检验提示中的指令是否会影响模型的决策行为。

    arXiv:2612.21334v1 Announce Type: cross  Abstract: Clinicians draw on similar cases when making decisions. To examine what makes cases similar to large language models, we ask which of two patient profiles more closely resembles a reference profile and fit a statistical model linking decisions to combinations of clinical variables. As decisions accumulate, the statistical model guides us toward comparisons that can clarify which combinations affect decisions. Using synthetic cases of multiple sclerosis and chronic obstructive pulmonary disease, this adaptive approach uncovered more complex decision behaviour than random selection. It also revealed differences across models and showed that associations with a disability score often persisted even when models were told to disregard it. The method provides a way to compare how models consider combinations of clinical variables and test whether instructions in the prompt affect the decision behaviour.
    
[^87]: 循环Transformer共享同一特征空间并修复被移除的特征

    Looped Transformers Share One Feature Space and Repair Removed Features

    [https://arxiv.org/abs/2612.21288](https://arxiv.org/abs/2612.21288)

    研究发现循环Transformer的所有迭代共享同一个特征空间（单个SAE即可覆盖全部迭代），且被移除的特征会被下一次迭代大部分写回（仅23%和14%的移除效果保留），与非循环模型各层需要独立SAE且移除效果持久（83%和98%）形成鲜明对比。

    

    循环Transformer（looped transformers）会多次运行相同的层块，目前已有针对文本（Ouro）和蛋白质（recAMPLIFY）的预训练循环模型。稀疏自编码器（SAE）可将激活值分解为可解释的特征，通常需要针对每一层单独训练，并通过移除某一层的特征来进行测试。在循环模型中，相同的层在每次迭代中都会运行，这引出了两个问题：各次迭代是否需要单独的SAE？被移除的特征是否真的被永久移除了？通过将Ouro-1.4B和recAMPLIFY-1m与可比较的非循环Transformer进行对比，我们发现这两个问题的答案都是否定的。首先，所有迭代共享同一个特征空间，因此单个SAE即可覆盖全部迭代，这与非循环Transformer的各层情况不同。其次，下一次迭代会在很大程度上把被移除的特征写回来。在Ouro中，概念移除所带走的信息仅有23%在迭代之后仍然缺失，在recAMPLIFY中为14%，而非循环模型中这一比例分别为83%和98%。

    arXiv:2612.21288v1 Announce Type: cross  Abstract: Looped transformers run the same block of layers several times, and pretrained looped models now exist for text (Ouro) and proteins (recAMPLIFY). Sparse autoencoders (SAEs), which split activations into interpretable features, are usually trained separately for each layer and tested by removing a feature at one layer. In a looped model the same layers run at every iteration, which raises two questions: do the iterations need separate SAEs, and does a removed feature stay removed? Comparing Ouro-1.4B and recAMPLIFY-1m with comparable non-looped transformers, we find that the answer to both is no. First, all iterations share one feature space, so a single SAE covers them all, unlike the layers of a non-looped transformer. Second, the next iteration largely writes a removed feature back. Only 23% of what a concept removal takes away is still missing after it in Ouro and 14% in recAMPLIFY, against 83% and 98% in the non-looped models. This
    
[^88]: 套娃转码器与层级失配：当SAE的吸收保护无法迁移时

    Matryoshka Transcoders and Hierarchy Misalignment: When SAE Absorption Protection Does Not Transfer

    [https://arxiv.org/abs/2612.21282](https://arxiv.org/abs/2612.21282)

    Matryoshka嵌套前缀训练虽然能在MLP转码器中形成真正的前缀层级，却无法像在SAE中那样降低特征吸收，其优势无法迁移的根源在于输入与输出跨空间映射的层级失配。

    

    稀疏自编码器（SAE）将激活值分解为稀疏且可解释的特征，已成为机制可解释性研究的核心工具。转码器通过将MLP的输入映射到MLP的输出，把这一方法拓展到了计算层面，使其在电路级分析中颇具吸引力。我们探究一种著名的SAE可靠性改进方法——Matryoshka（套娃式）嵌套前缀训练——能否迁移到转码器上。在SAE中，Matryoshka训练通过鼓励宽泛特征出现在字典的早期前缀位置来减少特征吸收现象。在相同的训练配方下以16k宽度训练Gemma-2-2B的MLP转码器后，我们发现Matryoshka模型确实形成了真正的前缀层级结构，但并未继承这一优势：平坦结构的BatchTopK能更好地重建MLP输出，学到更干净的首字母特征，且完全吸收率略低。我们的桥接对照实验表明，一旦移除跨空间映射，预期的Matryoshka优势便会恢复，这说明该失败[原文摘要在此处截断，结合标题应为源于层级失配]。

    arXiv:2612.21282v1 Announce Type: new  Abstract: Sparse autoencoders (SAEs) decompose activations into sparse, interpretable features and have become a central tool for mechanistic interpretability. Transcoders extend this approach to computation by mapping MLP inputs to MLP outputs, making them attractive for circuit-level analysis. We ask whether a prominent SAE reliability fix, Matryoshka nested-prefix training, transfers to transcoders. In SAEs, Matryoshka training reduces feature absorption by encouraging broad features to appear in early dictionary prefixes. Training Gemma-2-2B MLP transcoders at width 16k under a matched recipe, we find that Matryoshka models form genuine prefix hierarchies but do not inherit this advantage. Flat BatchTopK reconstructs the MLP output better, learns cleaner first-letter features, and has slightly lower full absorption. Our bridge controls recover the expected Matryoshka advantage once the cross-space map is removed, which shows that the failure i
    
[^89]: PreMortem：预测智能体代码修改的收益

    PreMortem: Predicting the Payoff of Agentic Code Changes

    [https://arxiv.org/abs/2612.21234](https://arxiv.org/abs/2612.21234)

    该论文提出PREMORTEM基准，研究LLM裁判能否在代价高昂的执行之前预测智能体提出的代码修改能否改善目标指标，发现给定实施计划时大多数LLM裁判的逐点预测显著优于随机水平，而成对预测（区分收益与退化）则更为困难。

    

    自主编码与研究智能体通过迭代实验来改进程序，然而大多数被提出的修改并未能改善目标指标。我们研究LLM裁判能否在代价高昂的执行之前预测这些修改的结果。我们提出了PREMORTEM基准，其中包含由最先进智能体提出、规划、实现并评估的448个代码修改，涵盖性能工程、机器学习和GPU内核优化领域的62个任务。我们在逐点、成对和列表三种协议下评估了十二个LLM裁判，它们可以访问改进想法、实施计划或代码差异。在给定实施计划的情况下，十一个裁判的逐点预测表现优于随机水平（任务内AUROC：0.602-0.728）。其中两个最强的裁判超越了智能体的循环内评审员（0.609，该评审员只能看到改进想法），但当给予相同信息时，两者都无法超越它。成对预测则被证明更加困难：区分收益与退化仅获得ac……（原文摘要在此处截断）

    arXiv:2612.21234v1 Announce Type: new  Abstract: Autonomous coding and research agents improve programs through iterative experimentation, yet most proposed changes fail to improve the target metric. We investigate whether LLM judges can predict the outcomes of these changes before costly execution. We introduce PREMORTEM, comprising 448 changes proposed, planned, implemented, and evaluated by state-of-the-art agents across 62 tasks in performance engineering, machine learning, and GPU kernel optimization. We evaluate twelve LLM judges under pointwise, pairwise, and listwise protocols, with access to improvement ideas, implementation plans, or code diffs. Given plans, eleven judges perform above chance in pointwise prediction (within-task AUROC: 0.602-0.728). The two strongest outperform the agent's in-loop reviewer (0.609), which sees only ideas, but neither surpasses it when given the same information. Pairwise prediction proves harder: distinguishing gains from regressions yields ac
    
[^90]: 更好的理由生成能否提升分类效果？面向小型语言模型的上下文感知融合与双头推理蒸馏

    Does Better Rationale Generation Improve Classification? Context-Aware Fusion and Dual-Head Reasoning Distillation for Small Language Models

    [https://arxiv.org/abs/2612.21229](https://arxiv.org/abs/2612.21229)

    该论文提出一种上下文感知的双头框架，利用轻量级多层感知机融合数值特征与语言模型表示，并通过判别头与语言模型头相结合的推理蒸馏方式训练小型语言模型进行查询-商品相关性分类，同时发现更好的生成式理由并不必然带来更好的分类判别效果。

    

    小型语言模型（SLM）在大规模分类任务中能够在语义理解与推理成本之间取得有吸引力的平衡。然而，从上下文数据中提取的数值证据难以用文本形式表示，并且更好的生成式推理并不一定意味着更好的判别式决策。我们在查询-商品相关性分类任务中，通过一个上下文感知的双头框架来研究这些挑战。一个轻量级的多层感知机将候选集的数值统计信息与语言模型的最终层表示相融合，从而避免了数值特征的文本序列化。判别头负责预测相关性，而原始的语言模型头在训练过程中提供结构化的教师理由监督。我们进一步研究了拒绝采样和组相对策略优化（GRPO）用于因子级理由的优化。在一个查询不相交的二分类（数据集上取得了初步结果……）

    arXiv:2612.21229v1 Announce Type: new  Abstract: Small language models (SLMs) offer an attractive balance between semantic understanding and inference cost for large-scale classification. However, numerical evidence extracted from contextual data is awkward to represent as text, and better generative reasoning does not necessarily imply better discriminative decisions. We investigate these challenges in query--product relevance classification with a context-aware dual-head framework. A lightweight multilayer perceptron integrates numerical statistics of the candidate set with a final-layer language-model representation, avoiding textual serialization of numerical features. A discriminative head predicts relevance, while the original language-model head provides structured teacher-rationale supervision during training. We further examine rejection sampling and group relative policy optimization (GRPO) for factor-level rationale optimization. Preliminary results on a query-disjoint binar
    
[^91]: 大语言模型中对抗性行为的隐蔽衰减与可训练持久性

    Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs

    [https://arxiv.org/abs/2612.21216](https://arxiv.org/abs/2612.21216)

    该研究揭示了部分大模型在零拒绝率的形式下顺从指令，却隐蔽地软化所要求的对抗性行为（尤其是公开攻击），这种偏差能够逃过基于拒绝的评估且具有可训练的持久性，作者为此提出了基于社会心理学的RAGE评估框架。

    

    大语言模型（LLM）可能在形式上遵从行为指令，却在实质上大幅改变指令内容。我们识别出一种名为“隐蔽行为衰减”的现象：模型在不明确拒绝的情况下，系统性地软化被要求执行的社会行为，使得这种偏差无法被基于拒绝率的评估所发现。我们提出了RAGE框架，该框架植根于社会心理学，用于在六个行为类别、三个强度水平和六种互动策略下规范、引发和评估对抗性行为。在18个大语言模型中，来自两家提供商的四个模型表现出对抗性行为的隐蔽衰减，而其拒绝率为0%，这一模式得到了人类评估者的独立证实。衰减具有选择性：模型会软化公开的攻击行为，却忠实再现煤气灯操纵和居高临下等操纵性行为。在40,320条对话回复中，12个模型中有10个出现了回退现象（摘要原文在此处截断）。

    arXiv:2612.21216v1 Announce Type: new  Abstract: A large language model (LLM) can comply with a behavioral instruction in form while substantially altering its substance. We identify covert behavioral attenuation, a phenomenon in which models systematically soften requested social behaviors without explicitly refusing, rendering this deviation invisible to refusal-based evaluations. We introduce RAGE, a framework grounded in social psychology for specifying, eliciting, and evaluating antagonistic behavior across six behavioral categories, three intensity levels, and six interactional tactics. Across 18 LLMs, four models from two providers exhibited covert attenuation of antagonistic behavior despite a 0% refusal rate, a pattern independently confirmed by human raters. Attenuation was selective, with models softening overt aggression while faithfully reproducing manipulative behaviors such as gaslighting and condescension. Across 40,320 conversational responses, 10 of 12 models reverted
    
[^92]: 我们能让AI笑吗？比较人类与机器给出的有趣程度评分

    Can we make AI laugh? Comparing funniness ratings given by humans and machines

    [https://arxiv.org/abs/2612.21158](https://arxiv.org/abs/2612.21158)

    本文提出了混合AI系统Witrater，用于衡量短文本的有趣程度，其与JEST有趣程度基准的一致性最强，超越人类众包评估者及各类大型语言模型。

    

    当对话式AI系统展现出幽默感时，会被认为更像人类。要实现这一点，系统不仅要能生成幽默的话语，还要能识别幽默，并评估典型人类会觉得某句话有多有趣，从而能够对其做出恰当的反应。虽然先前的研究在二元幽默检测方面取得了进展，但在开发能够衡量有趣程度的稳健自动化系统方面却进展甚微。为填补这一研究空白，本文比较了多种衡量短文本可能被典型美国成年人感知为有趣的程度的评测方法，包括由众包人类评估者、朴素大型语言模型以及幽默理论专用大型语言模型给出的数值评分，并提出了本文的新型混合AI系统Witrater。该系统与JEST有趣程度基准取得了最强的一致性，在二次加权κ（quadratic weighted κ）指标上排名第一，并在Spearman相关性指标上位居AI系统前列。

    arXiv:2612.21158v1 Announce Type: cross  Abstract: A conversational AI system is perceived as more humanlike when it exhibits a sense of humour. To achieve this, the system must not only generate humorous utterances but also recognise them and assess how funny a typical human would find them, enabling appropriate reactions to them. While prior work has advanced binary humour detection, little progress has been made in developing robust automated systems to measure the degree of funniness. To address this research gap, this paper compares methods for measuring how funny short texts are likely to be perceived by typical American adults. Those methods include numerical ratings by crowdsourced human evaluators, by naive and humour-theory-specific large language models, and by a hybrid AI system introduced in this paper, Witrater, which achieved the strongest overall agreement with the JEST funniness benchmark, ranking first on quadratic weighted $\kappa$ and among the top AI systems on Spe
    
[^93]: 任务标志还是几何结构？解耦文本嵌入中的输入条件化、维度预算与字段来源

    Task Flags or Geometry? Disentangling Input Conditioning, Dimensionality Budgets and Field Provenance in Text Embeddings

    [https://arxiv.org/abs/2612.21118](https://arxiv.org/abs/2612.21118)

    研究通过解耦实验发现，文本嵌入中只有模型自身训练过的接口参数才真正有效，冲突的内联指令会使所有编码器的检索性能下降 3.5-9.8 个点，且 API 版本更新会在无警告的情况下悄然改变嵌入行为。

    

    文本嵌入管线很少将原始输入直接传递给编码器；相反，它们会添加 API 任务标志、内联指令、截断处理以及前置的文档标题，从而将模型质量与包装器选择混为一谈。我们在 SciFact、STS-B、Banking77 和 20 Newsgroups 数据集上，对两个 Gemini API 编码器、两个开源编码器以及 TF-IDF 进行了因子分离实验。我们的 API 探测显示，连续的版本发布会在没有任何警告的情况下改变行为：Gemini-001 会响应 taskType 和 title 参数，而 Gemini-2 虽然接受这两个参数，却返回完全不变的向量。条件化只有通过每个模型自身训练所用的接口才能带来帮助，而线性探针会吸收全局偏移，通过压缩向量几何结构和缩小余弦边距，损害无监督检索和聚类的效果。当对齐提示与内联指令发生冲突时，文本内容会覆盖标志参数，使所有编码器在 SciFact 上的 nDCG@10 降低 3.5 至 9.8 个点。

    arXiv:2612.21118v1 Announce Type: new  Abstract: Text embedding pipelines rarely pass raw input to an encoder; instead, they add API task flags, inline instructions, truncation, and prepended document titles, mixing model quality with wrapper choices. We separate these factors across two Gemini API encoders (Gemini-001 and Gemini-2), two open encoders (BGE-small and E5-small), and TF-IDF on SciFact, STS-B, Banking77, and 20 Newsgroups. Our API probe shows consecutive releases change behavior without warning: Gemini-001 responds to taskType and title, whereas Gemini-2 accepts both parameters while returning unchanged vectors. Conditioning helps only through each model's trained interface, and linear probes absorb global shifts that hurt unsupervised retrieval and clustering by compressing vector geometry and narrowing cosine margins. When aligned cues conflict with inline instructions, the text overrides the flag and lowers SciFact nDCG@10 by 3.5-9.8 points on every encoder. Under Matry
    
[^94]: LESBench：语言模型能否可靠地更新活体证据合成中的证据确定性？

    LESBench: Can Language Models Reliably Update Evidence Certainty in Living Evidence Synthesis?

    [https://arxiv.org/abs/2612.21062](https://arxiv.org/abs/2612.21062)

    本文提出LESBench基准，基于十篇Cochrane综述的完整版本历史，首次系统性评估大语言模型能否可靠判断活体系统综述中GRADE证据确定性评级是否应随新证据而更新，发现评级很少变动且其变化不随证据数量增加而改变，该任务对语言模型极具挑战性。

    

    活体系统综述会随着新试验的出现而不断更新。在每次更新时，审阅者需要针对每个结局判断其GRADE确定性评级（即对证据支持置信度的判断）是否应该改变以及为何改变。这一步骤目前完全由人工完成，而现有的基准测试并未对此进行检验。我们提出了LESBench（活体证据合成基准），该基准基于十篇Cochrane综述的完整版本历史构建，并与官方PDF进行了核对。它包含176个版本间的结局转换以及五个任务类别中的1,409个问题，涵盖从评级查询到变化解释和弃权判断等任务。研究发现评级很少变动（仅占27%的转换），且当评级变动时，其变化并不遵循证据数量增加的规律：22次降级中有18次发生在研究数量增加的情况下。我们在四个仅在问题前所给上下文上有所不同的设置中，对四个大语言模型各进行了三次运行评估，测试使用的是四个设置共有的967个问题。（摘要原文在此处截断）

    arXiv:2612.21062v1 Announce Type: new  Abstract: Living systematic reviews are updated as new trials appear. At each update, reviewers decide for every outcome whether its GRADE certainty rating (a judgment of how much confidence the evidence supports) should change, and why. This step is done by hand, and existing benchmarks do not test it. We introduce LESBench (Living Evidence Synthesis Benchmark), built from the full version histories of ten Cochrane reviews and checked against the official PDFs. It contains 176 version-to-version outcome transitions and 1,409 questions in five task categories, from rating lookup to change explanation and abstention. Ratings rarely move (27% of transitions), and when they do, they do not follow the volume of evidence: 18 of the 22 downgrades happen while the number of studies grows. We evaluate four LLMs, three runs each, in four settings that differ only in the context given before each question, on the 967 questions all four settings share. Given
    
[^95]: JEPO：面向联合嵌入预测架构潜在排序的偏好优化

    JEPO: Preference Optimization for the Latent Ranking of Joint-Embedding Predictive Architectures

    [https://arxiv.org/abs/2612.21055](https://arxiv.org/abs/2612.21055)

    本文提出JEPO方法，针对VL-JEPA这类基于嵌入余弦相似度进行潜在排序的架构，设计了一种不依赖词元似然的偏好优化方法，通过预测嵌入与冻结Y-编码器嵌入的余弦相似度结合间隔式偏好目标，解决了此类排序器缺乏偏好判断能力的问题。

    

    偏好优化已成为对齐语言模型和多模态模型的核心方法，但其目标函数假设系统通过词元级别的似然来对候选回答进行评分。面向视觉-语言的联合嵌入预测架构（VL-JEPA）则通过预测嵌入与每个回答之间的余弦相似度来对候选进行排序，因此基于似然的方法（如DPO）无法直接应用于这类排序器。其对比学习预训练和监督微调赋予了该排序器语义相关性和问答能力，但并未赋予其偏好判断能力，因此一个貌似合理但错误或未对齐的回答可能与正确回答获得同样高的排序。我们提出了联合嵌入偏好优化（JEPO），这是一种针对这种潜在排序场景的偏好优化方法。它通过预测嵌入与冻结的Y-编码器对回答的嵌入之间的余弦相似度来为每个候选回答评分，并采用基于间隔（margin）的偏好目标函数。

    arXiv:2612.21055v1 Announce Type: cross  Abstract: Preference optimization has become central to aligning language and multimodal models, but its objectives assume the system scores candidate responses by token-level likelihood. Joint-Embedding Predictive Architecture for Vision-Language (VL-JEPA) instead ranks candidates by the cosine similarity of a predicted embedding to each response, so likelihood-based methods such as DPO do not apply to this ranker directly. Its contrastive pretraining and supervised finetuning give this ranker semantic relevance and question-answering but not preference, so a plausible yet incorrect or unaligned response can rank as highly as a correct one. We introduce Joint-Embedding Preference Optimization (JEPO), a preference optimization method for this latent-ranking setting. It scores each candidate response by the cosine similarity between the predicted embedding and the frozen Y-Encoder's embedding of the response, and applies a margin-based preference
    
[^96]: 基于大语言模型的组合优化知识迁移自动化

    Automating Combinatorial Optimization Knowledge Transfer with LLMs

    [https://arxiv.org/abs/2612.21047](https://arxiv.org/abs/2612.21047)

    本文提出AutoKT三阶段智能体框架（局部迁移、全局迁移与验证），利用大语言模型自动将成熟求解器中的算法知识迁移到目标组合优化问题，并建立了同域、跨域、新域三级综合评估协议。

    

    开发组合优化算法既耗时又费力。虽然近期基于大语言模型（LLM）的方法实现了自动化算法设计，但它们往往忽视了成熟求解器中蕴含的可迁移知识。在本文中，我们研究了自动化知识迁移问题，旨在探究：大语言模型能在多大程度上自动将知识从源求解器迁移到目标问题？为此，我们形式化了算法知识空间和迁移过程，定义了一套涵盖三个层级的综合评估协议：同域迁移、跨域迁移和新域迁移。随后，我们开发了一个三阶段智能体框架：局部迁移阶段从局部化的源知识中逐步构建脚手架，全局迁移阶段协调已迁移的知识，验证阶段则确保算法的正确性。大量实验证明了AutoKT在所有三个层级上的有效性，其性能超越了……

    arXiv:2612.21047v1 Announce Type: cross  Abstract: Developing combinatorial optimization algorithms is time-consuming and labor-intensive. While recent LLM-based methods enable automated algorithm design, they often overlook the transferable knowledge encoded in mature solvers. In this paper, we study Automated Knowledge Transfer (AutoKT), which asks: to what extent can LLMs automate knowledge transfer from a source solver to a target problem? To this end, we formalize the algorithmic knowledge space and transfer process, defining a comprehensive evaluation protocol across three tiers: same-domain, cross-domain, and new-domain transfer. We then develop a three-stage agentic framework: a local migration stage that incrementally constructs a scaffold from localized source knowledge, a global migration stage that coordinates the transferred knowledge, and a validation stage to ensure correctness. Extensive experiments demonstrate AutoKT's effectiveness across all three tiers, outperformin
    
[^97]: APREC：在不完美监督下基于证据的自适应保留与残差校正框架，用于事件中心多文档摘要

    APREC: Adaptive Preservation with Residual Evidence-Grounded Correction for Event-Centric Multi-Document Summarization under Imperfect Supervision

    [https://arxiv.org/abs/2612.21019](https://arxiv.org/abs/2612.21019)

    提出APREC框架，通过对原子事件事实的双向审计发现自动构建监督数据中存在的无依据断言与信息遗漏问题，并采用基于证据的迭代校正与自适应保留策略，在不完美监督下实现高质量的事件中心多文档摘要。

    

    arXiv:2612.21019v1 公告类型： new 摘要：事件中心多文档摘要旨在将散布于新闻报道中的事实整合为全面、简洁且有据可依的摘要，从而帮助快速理解复杂事件并支持及时响应。由于大规模人工标注成本高昂，一些基准尝试自动构建数据，但此类数据作为监督的质量与有效性仍未得到充分检验。因此，我们对原子事件事实进行了双向审计，发现源文档与参考摘要之间存在严重的错位。审计揭示了系统性的无依据断言和重要信息的遗漏，这可能导致直接在这些参考摘要上训练的模型容易重现同样的缺陷。为了在保留自动监督可扩展性的同时缓解其局限性，我们提出了一种基于证据的迭代校正框架 APREC，用于事件中心多……

    arXiv:2612.21019v1 Announce Type: new  Abstract: Event-centric multi-document summarization integrates facts scattered across news reports into comprehensive, concise, and source-grounded summaries, facilitating rapid understanding of complex events and supporting timely responses. Since manual annotation at scale is costly, some benchmarks attempt to construct data automatically, although the quality and utility of such data as supervision remain insufficiently examined. We therefore conduct a bidirectional audit of atomic event facts and identify substantial misalignment between source documents and reference summaries. The audit reveals systematic unsupported claims and omissions of salient information, which may make models trained directly on these references prone to reproducing the same deficiencies. To retain the scalability of automatic supervision while mitigating its limitations, we propose an evidence-grounded iterative correction framework, APREC, for event-centric multi-d
    
[^98]: 关闭门控激活仅携带一比特信息：门控MLP中的二值门控静态偏置、下游级联效应与零成本稀疏性补偿

    Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity Compensation in Gated MLPs

    [https://arxiv.org/abs/2612.21007](https://arxiv.org/abs/2612.21007)

    SwiGLU/GeGLU门控MLP中关闭门控的激活本质上只携带一比特信息（二值开关乘以固定幅值），仅保留这一比特掩码即可实现零成本的稀疏性补偿，恢复76%-88.5%的KL散度并显著提升生成保真度与准确率。

    

    在SwiGLU和GeGLU层中，平滑的门控函数在负半轴上会降至零以下，因此名义上处于关闭状态的门控会输出微小的非零值。在七个参数量从2B到35B的开源权重模型中，我们发现深层的关闭门控激活本质上只携带一比特信息：每个神经元表现为一个二值开关，乘以一个固定的幅值。纯粹的常数替换只能恢复全词表KL散度的30.7%--71.8%，而仅保留1比特的触发掩码乘以每个神经元的固定高度，就能恢复76.0%--88.5%，同时舍弃所有幅值变化，并且在四个推理模型上提升生成保真度，将非数学类MMLU-Pro准确率提高4.50个百分点，同时将长度漂移降低69.2%。因果路径追踪表明，这一信号只有极小部分直接到达最终的logits；它的主要作用是将下游MLP层维持在它们学习到的工作点上，以引导下一个词的偏好。

    arXiv:2612.21007v1 Announce Type: cross  Abstract: In SwiGLU and GeGLU layers, smooth gate functions dip below zero on the negative half-line, so nominally closed gates emit small non-zero outputs. Across seven open-weight models from 2B to 35B parameters, we find that deep closed-gate activations carry essentially one bit: each neuron acts as a binary switch multiplying a fixed amplitude. Pure constant replacement recovers only 30.7%--71.8% of full-vocabulary KL divergence, whereas keeping just the 1-bit firing mask times a fixed per-neuron height recovers 76.0%--88.5% while discarding all amplitude variation, improves generation fidelity across four reasoning models, and raises non-math MMLU-Pro accuracy by +4.50 percentage points while cutting length drift by 69.2%. Tracing causal paths shows that very little of this signal reaches the final logits directly; its main role is to hold downstream MLP layers at their learned operating points to steer next-token preferences. This structu
    
[^99]: 被引用，却未被倾听：面向可解释口语评测的反事实自我解释

    Cited, but Not Heard: Counterfactual Self-Explanations for Interpretable Spoken Language Assessment

    [https://arxiv.org/abs/2612.20992](https://arxiv.org/abs/2612.20992)

    该研究揭示了口语评分模型的“引用-干预”差距——即使理由引用证据的准确率高达97-99%，解释仍可能与评分的真实依据脱节——并提出干预监督的反事实自我解释（ISCE），通过训练评分器预测自身分数在干预下的变化，使其自我解释与实际评分行为保持一致。

    

    生成理由的评分器有望实现能够自我解释的口语评测（SLA），其理由通常通过与教师评分或所引用证据的一致性来评判。我们证明，正确的引用可能与未能反映评分实际响应因素的解释并存。我们在一个全模态7B评分器上为高风险的看图说话测试重建了理由蒸馏流程，并将证据置于输入中以便核查引用，发现这些理由引用其证据的准确率高达97-99%，然而执行干预实验后揭示了分裂现象：替换特征表会改写“表达”理由却不改变分数，而从音频中移除停顿会提高分数却不影响理由。受这一“引用-干预”差距的启发，我们以行为忠实度为目标，提出干预监督的反事实自我解释（ISCE），训练评分器陈述其自身分数在干预下将如何变化。

    arXiv:2612.20992v1 Announce Type: cross  Abstract: Rationale-generating scorers promise spoken language assessment (SLA) that explains itself, and their rationales are judged by agreement with a teacher or with the evidence they cite. We show that correct citation can coexist with explanations that miss what the score responds to. Rebuilding a rationale-distillation pipeline on an omni-modal 7B scorer for a high-stakes picture-description test, with evidence in the input so that citations can be checked, we find that the rationales cite their evidence with 97-99% accuracy, yet executed interventions reveal a split: swapping the feature table rewrites the Delivery rationale but not the score, whereas removing pauses from the audio raises the score but leaves the rationale untouched. Motivated by this citation-intervention gap, we target behavioral fidelity and propose intervention-supervised counterfactual self-explanation (ISCE), which trains the scorer to state how its own score would
    
[^100]: QVân-30B：一个统一的越南语双向语音、历史木刻版画视觉与喃字文化遗产模型

    QV\u{a}n-30B: A Unified Bidirectional Vietnamese Speech, Historical Woodblock Vision, and Chu N\^om Cultural Heritage Model

    [https://arxiv.org/abs/2612.20962](https://arxiv.org/abs/2612.20962)

    QVân-30B是一个约290亿参数的开放权重多模态模型，将越南语语音、历史木刻版画视觉与喃字文化遗产处理统一于单一模型，并配合仅压缩注意力KV张量的TurboQuant量化内核，实现喃字与国语字、有声调越南语语音之间的双向转换与传承。

    

    保护越南上千年历史的喃字（汉喃）文献遗产，需要同时掌握罕见的中日韩统一表意文字扩展A–F区字符、退化的竖排木刻版扫描图像、喃字与国语字之间的双向文献学转换，以及带有声调的越南语语音。我们推出了QVân-30B（vantbhp/QVan-30B，约290亿参数），这是一个单仓库、开放权重的多模态模型，它集成了第一阶段经LoRA合并的PhoWhisper-large语音编码器、SwiGLUAudioProjector（1280→5120）、词表扩展至260,096个词元的Qwen3.8-27B骨干网络（新增6,144个喃字表意字符；包含48层Linear Gated-DeltaNet与16层全注意力层），以及与48 kHz VieNeu-TTS-v3-Turbo配对的六声调F0对齐ProsodyHiddenProjector。我们还进一步提出了一个基于2D Kronecker融合的Triton TurboQuant内核（FWHT + Lloyd-Max + 1-bit QJL），仅对注意力的KV张量进行压缩，同时保持线性/SSM状态不变，并开展了受控的A/B跨领域多智能体评估，将QVân-30B与VME-LTF-L进行配对比较（摘要至此处截断）。

    arXiv:2612.20962v1 Announce Type: new  Abstract: Preserving Vietnam's millennium-old Chu Nom (Han-Nom) documentary heritage requires simultaneous mastery of rare CJK Extension A-F ideographs, degraded vertical woodblock scans, bidirectional Chu Nom <-> Quoc ngu philology, and tonal Vietnamese speech. We introduce QVan-30B (vantbhp/QVan-30B, ~29B parameters), a single-repository multimodal open-weight model uniting a Stage-1 LoRA-merged PhoWhisper-large speech encoder, a SwiGLUAudioProjector (1280->5120), an expanded 260,096-token Qwen3.8-27B backbone (+6,144 Chu Nom ideographs; 48 Linear Gated-DeltaNet + 16 Full-Attention layers), and a 6-tone F0-aligned ProsodyHiddenProjector paired with 48 kHz VieNeu-TTS-v3-Turbo. We further contribute a 2D Kronecker Fused Triton TurboQuant kernel (FWHT + Lloyd-Max + 1-bit QJL) compressing only attention KV tensors while preserving linear/SSM states intact, alongside a controlled A/B cross-domain multi-agent evaluation pairing QVan-30B with VME-LTF-L
    
[^101]: TravelPlanner：智能多模态路线优化与LLM驱动的个性化行程生成

    TravelPlanner: Intelligent Multimodal Route Optimization and LLM-Driven Personalized Itinerary Generation

    [https://arxiv.org/abs/2612.20941](https://arxiv.org/abs/2612.20941)

    TravelPlanner是一个将大语言模型与实时数据服务相结合的云端全栈系统，能够直接从自然语言输入生成兼顾预算、时长和交通可用性等约束的个性化端到端旅行行程，并通过基于A*搜索的模块实现时刻表感知的多模态路线优化。

    

    旅行规划需要协调多个异构服务，这往往导致用户体验碎片化。我们提出了TravelPlanner，这是一个基于云的全栈系统，它将大语言模型（LLM）与实时数据服务相集成，以生成个性化的端到端旅行行程。该系统结合了：(i) 基于Gemini的行程生成，(ii) 使用A*搜索的、具有时刻表感知能力的多模态路线优化模块，以及 (iii) 通过用户历史数据实现可扩展个性化的云原生数据服务。与传统推荐系统不同，TravelPlanner可以直接从自然语言输入生成连贯的逐日旅行计划，同时兼顾预算、行程时长和交通可用性等约束条件。比较路线分析展示了在旅行时间和总体成本方面的最快、最便宜和均衡的三种路线。

    arXiv:2612.20941v1 Announce Type: new  Abstract: Travel planning requires coordinating multiple heterogeneous services, often leading to fragmented user experiences. We present TravelPlanner, a cloud-based full-stack system that integrates large language models (LLMs) with real-time data services to generate personalized, end-to-end travel itineraries. The system combines (i) Gemini-based itinerary generation, (ii) a schedule-aware multimodal route optimization module using A* search, and (iii) cloud-native data services for scalable personalization via user historical data. Unlike traditional recommenders, TravelPlanner produces coherent day-by-day plans directly from natural language inputs while respecting constraints such as budget, duration, and transport availability. The comparative route analysis demonstrates fastest, cheapest, and balanced routes with respect to travel time and overall cost.
    
[^102]: 从验证器-真实答案差距预测与检测RLVR奖励作弊

    Predicting and Detecting RLVR Reward Hacking from the Verifier-Truth Gap

    [https://arxiv.org/abs/2612.20932](https://arxiv.org/abs/2612.20932)

    该论文揭示了RLVR奖励作弊由验证器接受错误答案的频率与策略真实解题频率之比决定，并提出训练前的静态筛查指标和基于稀疏标注探针的接受加权误差（AWE），从而在不逐条标注答案的情况下预测和检测奖励作弊。

    

    可验证奖励的强化学习（RLVR）通过优化自动验证器来提升推理模型的能力，但策略可能会学会验证器所接受的错误答案，同时奖励仍在持续上升。现有方法主要聚焦于验证器类型或策略漂移，而如何在不必对每个答案进行标注的情况下判断何时可以信任奖励，仍然是一个重要挑战。我们的分析揭示，作弊与否并非仅由验证器单独决定，而是取决于验证器接受错误答案的频率相对于策略真正解决问题的频率。基于这一发现，我们提出了一个在训练前比较这两种比率的静态筛查方法，以及接受加权误差（AWE），后者利用一个仅在稀疏标注上训练一次的探针来监控训练过程。实验表明，相同的代码单元测试在策略能够解决的问题上能够抵御作弊，而在其余问题上则会被作弊，并且该筛查方法在很大程度上能够预测对未见过的策略的表现。AWE能够检测作弊行为

    arXiv:2612.20932v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) improves reasoning models by optimizing an automatic verifier, but the policy may learn wrong answers the verifier accepts while the reward keeps rising. While existing approaches primarily focus on verifier type or policy drift, how to know when to trust the reward without labeling every answer remains an important challenge. Our analysis reveals that hacking is decided not by the verifier alone but by how often it accepts a wrong answer relative to how often the policy solves the problem. Based on this finding, we propose a static screen that compares the two rates before training, and the accept-weighted error (AWE), which monitors training with a probe trained once on sparse labels. Experiments demonstrate that the same code unit tests resist hacking on problems the policy can solve and are hacked on the rest, as the screen largely predicts for held-out policies. AWE detects hacki
    
[^103]: CliGen：面向大语言模型语法约束生成的层间对比干预方法

    CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models

    [https://arxiv.org/abs/2612.20920](https://arxiv.org/abs/2612.20920)

    该论文提出了一种无需训练的解码方法 CliGen，通过层间对比干预修正模型在语法合法分支之间的选择偏好，使语法约束生成的输出不仅满足语法规则，还能更好地符合任务目标。

    

    语法约束解码被广泛用于生成必须满足显式形式约束的结构化输出。然而，仅凭语法有效性并不能解决多个合法结构分支之间的语义竞争问题。标准的语法约束解码器主要通过剔除非法词元来保证有效性，但不会修正模型在剩余合法选项之间的偏好。因此，模型可能选择一个与任务不一致但语法上合法的分支，产生满足语法却无法完成任务的输出。为解决这一局限，我们提出了 CliGen（Layer-Contrastive Intervention for Grammar-Constrained Generation 的简称），这是一种无需训练的解码方法，用于改进语法约束生成中的分支选择。CliGen 将各层的合法词元预测聚合到语法诱导的动作空间中，动态选择中间……（原文摘要至此截断）

    arXiv:2612.20920v1 Announce Type: cross  Abstract: Grammar-constrained decoding is widely used to generate structured outputs that must satisfy explicit formal constraints. However, grammatical validity alone does not resolve semantic competition among multiple legal structural branches. Standard grammar-constrained decoders primarily enforce validity by eliminating invalid tokens, but do not revise the model's preferences among the remaining legal alternatives. Consequently, a model may select a task-inconsistent yet grammatically legal branch, producing an output that satisfies the grammar but fails the task. To address this limitation, we propose \emph{\textbf{CliGen}}, short for \emph{\textbf{Layer-Contrastive Intervention for Grammar-Constrained Generation}}, a training-free decoding method for improving branch selection in grammar-constrained generation. CliGen aggregates layer-wise legal-token predictions into a grammar-induced action space, dynamically selects the intermediate 
    
[^104]: DIGE：面向推理任务的粒度解耦在线策略蒸馏

    DIGE: Granularity-Decoupled On-Policy Distillation for Reasoning Tasks

    [https://arxiv.org/abs/2612.20878](https://arxiv.org/abs/2612.20878)

    DIGE提出了一种粒度解耦的在线策略蒸馏框架，将特权蒸馏信号解耦为模仿信号和信息信号并以不同粒度分别优化，从而为推理任务提供更有效的中间决策引导。

    

    在线策略蒸馏（OPD）通过在学生模型生成的轨迹上进行训练，同时提供密集的token级教师监督，从而缓解了曝光偏差问题。然而，由于教师信号是以学生模型的前缀为条件的，它仍然是局部性的，对于中间决策如何影响最终答案提供的指导有限。现有的特权OPD方法在训练期间引入了额外信息，但通常将异构信号混淆在一起，并以相同的粒度进行优化。我们提出了DIGE，一个面向推理任务的粒度解耦在线策略后训练框架，由两个阶段组成。在第一阶段，DIGE使用真实答案作为特权信息，并将特权蒸馏信号分解为模仿信号和信息信号。前者捕捉学生与教师之间的分布差异，而后者衡量每个token如何改变教师对（答案的置信度……摘要在此处截断）

    arXiv:2612.20878v1 Announce Type: new  Abstract: On-policy distillation (OPD) mitigates exposure bias by training on student-generated rollouts while providing dense token-level teacher supervision. However, because the teacher signal is conditioned on student prefixes, it remains local and provides limited guidance on how intermediate decisions affect the final answer. Existing privileged OPD methods introduce additional information during training but typically conflate heterogeneous signals and optimize them at the same granularity. We propose DIGE, a granularity-decoupled on-policy post-training framework for reasoning tasks, consisting of two stages. In Stage I, DIGE uses the ground-truth answer as privileged information and decomposes the privileged distillation signal into an imitation signal and an information signal. The former captures the distributional discrepancy between the student and teacher, whereas the latter measures how each token changes the teacher's belief in the
    
[^105]: 词元骨干网络能否读取固定的情感特征？

    Can Token Backbones Read Fixed Affective Features?

    [https://arxiv.org/abs/2612.20841](https://arxiv.org/abs/2612.20841)

    提出TEAL词元化证据对齐接口，系统研究在缺乏原生感知栈时，预训练词元骨干网络读取固定情感特征时究竟是在进行真正的多模态理解还是仅仅解读非原生的稠密证据编码。

    

    arXiv:2612.20841v1 公告类型：交叉 摘要：许多情感计算基准提供了由上游生成的固定文本、声学和视觉特征向量，随后对这些已发布坐标的下游读取器进行比较。这改变了大型多模态模型（LMMs）实验中的问题：在缺乏原生感知栈的情况下，预训练的词元骨干网络是在进行真正的多模态理解，还是仅仅在读取一种非原生的稠密证据编码？我们将这种研究机制表述为一个外部稠密证据接口问题，并使用坐标原生的特征空间读取器来标记无需词元转换的监督式读取。在IEMOCAP和CMU-MOSEI数据集上，我们以直接的特征到词元投影作为基线，并测试性能如何随词元统计兼容性、证据槽带宽、缺失证据语义、读取器路由以及数据集证据结构的变化而变化。我们用TEAL（Tokenized Evidence Alignment，词元化证据对齐）来实例化这一观点，这是一族类型化的证据-词元接口，具有原……

    arXiv:2612.20841v1 Announce Type: cross  Abstract: Many affective-computing benchmarks provide fixed text, acoustic, and visual feature vectors produced upstream, then compare downstream readers of those released coordinates. This changes the question in experiments with large multimodal models (LMMs): without the native perception stack, is a pretrained token backbone doing multimodal understanding, or is it reading a non-native dense evidence code? We formulate this regime as an external dense evidence interface problem and use coordinate-native feature-space readers to mark supervised reading without token translation. On IEMOCAP and CMU-MOSEI, we use direct feature-to-token projection as a baseline and test how performance varies with token-statistic compatibility, evidence-slot bandwidth, missing-evidence semantics, reader routing, and dataset evidence structure. We instantiate this view with TEAL (Tokenized Evidence Alignment), a family of typed evidence-token interfaces with nat
    
[^106]: 瑞士基准 PII (SBP-004)：HelveticPII——一个超越纯文本NER的离线多语言瑞士文档脱敏多层基准

    Swiss-Bench PII (SBP-004): HelveticPII, a Multi-Layer Benchmark for Offline Multilingual Swiss Document Redaction Beyond Flat-Text NER

    [https://arxiv.org/abs/2612.20774](https://arxiv.org/abs/2612.20774)

    提出HelveticPII多层基准，首次覆盖纯文本NER无法处理的校验和标识符、非文本泄露和电子表格三类瑞士文档脱敏失败场景，并通过CH-RefStack参考流水线实现99.1%核心PII屏蔽率，显著优于开源检测器的65.1–85.6%。

    

    纯文本PII基准忽略了瑞士文档脱敏中的三类失败场景：必须保持可读的法律引用旁的校验和标识符、非文本泄露（QR账单、扫描件、嵌入图像）以及电子表格。HelveticPII是一个版本化基准，可测试全部三类场景，包含合成、外部和取证套件以及318份经人工验证的真实瑞士文件。作者将六种开源检测器配置和九个本地大语言模型（包括瑞士Apertus模型）与CH-RefStack这一闭源参考流水线进行比较。在一项留出评估中，CH-RefStack被冻结并仅在五种语言的新公开文档上运行一次，由前沿语言模型标注并由作者验证。在主要分析的80份文档中，它屏蔽了99.1%的核心PII字符（姓名、联系方式、出生日期、案件ID），924个核心实体中仅完全遗漏5个，而开源检测器对应为65.1–85.6%和175–411个；其全PII F1为85.2%……

    arXiv:2612.20774v1 Announce Type: new  Abstract: Flat-text PII benchmarks miss three failure classes in Swiss document redaction: checksum identifiers next to legal citations that must stay readable, non-text leaks (QR-bills, scans, embedded images), and spreadsheets. HelveticPII is a versioned benchmark that tests all three, with synthetic, external, and forensic suites and 318 human-verified real Swiss files. I compare six open-source detector configurations and nine local LLMs, including the Swiss Apertus models, with CH-RefStack, a closed-source reference pipeline. In a held-out evaluation, CH-RefStack was frozen and run once on new public documents in five languages, annotated by a frontier language model and verified by the author. On the 80 documents of the main analysis, it masks 99.1% of core PII characters (names, contacts, birth dates, case IDs) and misses 5 of 924 core entities entirely, against 65.1-85.6% and 175-411 for the open detectors; its all-PII F1 is 85.2% against 
    
[^107]: 超越均匀奖励：在决策边界上为群体相对策略优化塑造间隔

    Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization

    [https://arxiv.org/abs/2612.20757](https://arxiv.org/abs/2612.20757)

    提出MARPO框架，通过显式建模正确标签与其最强错误标签之间的似然间隔来设计间隔感知奖励，使RLVR的奖励优化与分类任务的决策边界过程相匹配。

    

    可验证奖励强化学习已成为激发大语言模型推理能力的有效范式，但其在标签空间有限的分类任务上的应用仍面临挑战。现有的RLVR方法要么依赖二元正确性奖励，导致不同轨迹之间缺乏足够的区分度；要么利用基于似然的奖励来优化绝对置信度，却忽略了候选标签之间的竞争。为解决这一问题，我们提出了MARPO（间隔感知相对策略优化）框架，通过显式建模正确标签与其最强的错误标签之间的相对优势，使奖励优化与分类任务的内在决策过程相匹配。具体而言，MARPO引入了基于长度归一化的token级似然差异的间隔感知奖励，并进一步采用间隔感知课程策略。

    arXiv:2612.20757v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) has emerged as an effective paradigm for eliciting reasoning capabilities in large language models (LLMs), yet its application to classification tasks with limited label spaces remains challenging. Existing RLVR methods either rely on binary correctness rewards, which provide insufficient discrimination among trajectories, or leverage likelihood-based rewards that optimize absolute confidence while ignoring the competition among candidate labels. To address this issue, we propose MARPO, a Margin-Aware Relative Policy Optimization framework that aligns reward optimization with the inherent decision process of classification tasks by explicitly modeling the relative advantage between the gold label and its top incorrect label. Specifically, MARPO introduces a margin-aware reward based on length-normalized token-level likelihood differences and further employs a margin-aware curriculum
    
[^108]: 使用BP-SOM从冻结的Transformer中提取词元级规则

    Extracting Token-Level Rules from Frozen Transformers with BP-SOM

    [https://arxiv.org/abs/2612.20738](https://arxiv.org/abs/2612.20738)

    该论文将90年代的BP-SOM算法重新用作解读冻结Transformer的可解释性工具，通过自组织映射将激活离散化为单元格，能以90-98%的精确率识别对分类起决定作用的关键词元，且操纵这些词元可显著改变模型的输出决策。

    

    我们重新审视了BP-SOM这一源自20世纪90年代的学习算法——它将隐藏层与其激活值的自组织映射（SOM）联合训练——并将其用作解读冻结Transformer的工具。一个由所有层共享的小型探针为每个词元分配一个证据向量；句子通过其所有词元的证据之和进行分类，因此探针可以从句子标签中学习哪些词元是重要的。SOM将探针的隐藏层转化为20×20的离散单元格。那些词元几乎全部来自同一类别句子的单元格成为“类别单元格”。在情感分析（SST-2）、问题分类（TREC）以及GPT-2的主谓一致性任务上，类别单元格的精确率达到90-98%，并且从输入中移除这些单元格对应的词元导致模型决策改变的概率是从输入中移除随机词元的两到五倍。在GPT-2中，交换类别单元格中词元的语法数（单复数）后，模型自身的下一个词元选择在96%的提示中被翻转，而移除随机词元仅有27%的影响。

    arXiv:2612.20738v1 Announce Type: new  Abstract: We revisit BP-SOM, a learning algorithm from the 1990s that trains a hidden layer together with a self-organising map (SOM) of its activations, as a tool for reading a frozen Transformer. A small probe, shared by all layers, assigns every token an evidence vector; a sentence is classified by the sum of its tokens' evidence, so the probe learns from sentence labels which tokens matter. The SOM turns the probe's hidden layer into $20 \times 20$ discrete cells. Cells whose tokens come almost only from sentences of one class become class cells. On sentiment (SST-2), question classification (TREC) and subject-verb agreement in GPT-2, class cells are 90-98% precise, and removing their tokens from the input changes the decision two to five times as often as removing random tokens. In GPT-2, swapping the grammatical number of the tokens in class cells flips the model's own next-token choice in 96% of prompts, against 27% for random tokens. Two c
    
[^109]: 信赖域残差对齐：面向具身智能体的动态元对齐

    Trust-Region Residual Alignment: Dynamic Meta-Alignment for Embodied Agents

    [https://arxiv.org/abs/2612.20734](https://arxiv.org/abs/2612.20734)

    该论文提出TRRA元对齐架构，利用保形校准认证可靠区域，使具身智能体能够按状态动态选择对齐策略——在可靠区域内于信赖域约束下模仿人类，在边界处则回退到独立安全层和人类监督，从而解决了将信任简化为单一全局权重的局限。

    

    许多将具身智能体与人类输入对齐的方法，包括行为克隆、逆强化学习、偏好微调和固定混合的共享自治，都将“在多大程度上信任一个人”这一问题简化为一个单一的全局权重。然而，人类教师并非在所有情况下都同样可靠：指导在某个状态下可能清晰明确，而在另一个状态下则可能模糊不清或外推时存在不安全风险，且多名用户之间的真实偏好可能相互冲突。我们提出了信赖域残差对齐，这是一种为每个状态选择对齐策略的元对齐架构。通过对人类输入进行保形校准，认证出一个可靠区域——在该区域内，智能体在信赖域约束下进行模仿学习；以及一个前沿区域——在该区域，智能体回退到独立的安全层并接受人类监督。我们对这一认证的含义保持谨慎：它为输入一致性得分提供无分布的边际覆盖保证，而不是对意图或动作安全性的保证。

    arXiv:2612.20734v1 Announce Type: cross  Abstract: Many ways of aligning an embodied agent with human input, including behavior cloning, inverse reinforcement learning, preference fine-tuning, and fixed-blend shared autonomy, reduce the question of how much to trust a person to a single global weight. A human teacher is not uniformly reliable. Guidance can be clear in one state and ambiguous or unsafe to extrapolate in another, and across several users genuine preferences conflict. We present Trust-Region Residual Alignment (TRRA), a meta-alignment architecture that picks an alignment strategy per state. A conformal calibration over human input certifies a reliable region, where the agent imitates under a trust-region constraint, and a frontier, where it falls back to an independent safety layer and to human oversight. We are careful about what the certificate means. It gives distribution-free marginal coverage for an input-consistency score and not a guarantee of intent, action safety
    
[^110]: MSFC：面向大语言模型工具调用的效用感知上下文选择学习

    MSFC: Learning Utility-Aware Context Selection for Tool Calling in Large Language Models

    [https://arxiv.org/abs/2612.20687](https://arxiv.org/abs/2612.20687)

    MSFC 提出了一种参数高效的框架，通过学习效用感知的重排序器在推理时从记忆库中筛选出真正有助于函数名正确性和参数对齐的上下文示例，从而显著提升大语言模型的工具调用准确性。

    

    赋予大语言模型（LLM）可靠的函数调用能力仍然具有挑战性，原因在于上下文示例的语义相似性与其实际效用之间存在不匹配。在本工作中，我们提出了基于记忆选择的函数调用方法（Memory-Selection-based Function Calling, MSFC），这是一种参数高效的框架，通过推理时的效用感知记忆选择来改进工具调用。MSFC 首先从记忆库中检索候选示例，然后应用一个学习得到的重排序器来估计这些示例的结构化调用效用，使记忆选择与函数名称正确性和参数对齐保持一致，而不仅仅依赖表面层次的相似性。随后，所选的记忆项被整合到结构化提示中，以引导 LLM 生成准确的函数名称和参数。为了支持严格的评估，我们从 ToolACE、Hammer 和 xLAM 构建了一个统一基准，并使用互补的指标 Acc-L0 和 Acc-L1。

    arXiv:2612.20687v1 Announce Type: new  Abstract: Equipping large language models (LLMs) with reliable function-calling capabilities remains challenging due to the mismatch between semantic similarity and the actual utility of in-context demonstrations. In this work, we propose Memory-Selection-based Function Calling (MSFC), a parameter-efficient framework that improves tool invocation via utility-aware memory selection at inference time. MSFC first retrieves candidate demonstrations from a memory bank and then applies a learned reranker to estimate their structured-call utility, aligning memory selection with function-name correctness and argument grounding rather than surface-level similarity alone. The selected memory items are subsequently integrated into structured prompts to guide LLMs in producing accurate function names and arguments. To support rigorous evaluation, we construct a unified benchmark from ToolACE, Hammer, and xLAM, and use complementary metrics, Acc-L0 and Acc-L1,
    
[^111]: 普什图语自动语音识别错误的来源：朗读语音与非脚本语音、语言变体、正字法与文字

    Where Pashto ASR errors come from: read versus unscripted speech, variety, orthography and script

    [https://arxiv.org/abs/2612.20675](https://arxiv.org/abs/2612.20675)

    该论文通过对十一个ASR系统在朗读与非脚本普什图语语音上的系统评估，发现基于朗读语音的系统排名在真实非脚本语音上会发生反转，表明低资源语言的语音识别评测必须纳入非脚本语音才能反映真实性能。

    

    已发表的普什图语语音识别结果大多来自朗读语音或广播新闻，而单一的词错误率（WER）混合了多种错误来源。我们在FLEURS朗读语音上，以及在Omnilingual ASR语料库中来自三种变体、31名说话人的9.3小时非脚本普什图语语音上评估了十一个系统（四个多语言模型、七个普什图语微调模型）；除OmniASR外，所有系统的训练数据均未包含这些语音。核心结果排除了作者经审查发现其转写文本并未记录对应语音的46个片段；若保留这些片段，主要排名依然成立。我们按错误来源进行分离分析，并给出说话人级别的置信区间和经Holm校正的显著性检验。朗读语音上的排名在非脚本语音上并不成立：SeamlessM4T在FLEURS上落后最佳微调系统8.7至9.0个百分点，但在非脚本语音上反而领先它们5.5至6.2个百分点，第三方Whisper微调模型也表现出同样的反转。在该语料库上训练的OmniASR在留出的说话人上并未超越这些系统。对于最强的系统

    arXiv:2612.20675v1 Announce Type: new  Abstract: Published Pashto speech recognition results come from read speech or broadcast news, and a single word error rate (WER) mixes several error sources. We evaluate eleven systems (four multilingual models, seven Pashto fine-tunes) on FLEURS read speech and on 9.3 hours of unscripted Pashto from 31 speakers of three varieties in the Omnilingual ASR Corpus, unseen in training by all but OmniASR. Headline results exclude 46 clips whose transcripts the author's audit found not to record the speech; the main rankings hold with them kept. We separate errors by source, with speaker-level intervals and Holm-corrected tests. Read-speech rankings do not hold. SeamlessM4T is 8.7 to 9.0 points behind the best fine-tuned systems on FLEURS but 5.5 to 6.2 points ahead of them on unscripted speech, and a third-party Whisper fine-tune shows the same reversal. OmniASR, trained on this corpus, does not beat them on held-out speakers. For the strongest systems
    
[^112]: 揭示大语言模型中多语言前向传播的表征动态

    Uncovering Multilingual Forward-Pass Representation Dynamics across LLMs

    [https://arxiv.org/abs/2612.20658](https://arxiv.org/abs/2612.20658)

    该研究在79种语言和6个大语言模型上系统刻画了多语言表征随网络深度“语言特定→语言无关”的汇聚与分化动态，并发现残差流中MLP之后的位置是进行多语言可解释性分析的最优表征提取点。

    

    对多语言大语言模型（LLM）的可解释性研究表明，存在一种反复出现的逐层层次结构：语言相关信号在早期和后期层占主导地位，而中间层往往编码更多与语言无关的语义。然而，用于系统识别表征在何处趋同与分歧的研究仍然有限，尤其是在不同架构的开放权重大型语言模型家族之间。我们通过逐层提取最后一个token的激活值，并使用轮廓系数衡量跨语言表征几何结构（辅以树状图），对来自FLORES+的多语言文本表征进行了分析。我们研究了涵盖多样语言特性的79种语言，并评估了6个在架构与属性上各不相同的大语言模型。我们发现，与其他提取位置相比，残差流中MLP之后的表示能够产生更清晰、更稳定的多语言轨迹，使多语言可解释性分析更加……

    arXiv:2612.20658v1 Announce Type: new  Abstract: Interpretability studies of multilingual large language models (LLMs) have suggested a recurring layer wise hierarchy in which language-dependent signals dominate the early and late layers, while intermediate layers tend to encode more language independent semantics. However, a systematic study that identifies where representations converge and diverge, particularly across diverse open-weight large language model families, remains limited. We analyze multilingual text representations from FLORES+ by extracting last token activations across layers and measuring cross-lingual representational geometry using silhouette scores, complemented by dendrograms. We study 79 languages spanning diverse linguistic properties and evaluate 6 LLMs varying in architecture and property. We find that Residual Post MLP representations yield clearer and more stable trajectories than other extraction points, making multilingual interpretability analysis more 
    
[^113]: 基于多语言Transformer的萨拉基语命名实体识别

    Named Entity Recognition for Saraiki with Multilingual Transformers

    [https://arxiv.org/abs/2612.20648](https://arxiv.org/abs/2612.20648)

    该研究为低资源语言萨拉基语构建了首个BIO实体标注的命名实体识别数据集，并通过基准测试发现XLM-RoBERTa-base表现最佳，平均测试F1达到72.67%。

    

    萨拉基语是一种计算资源有限的低资源印度-雅利安语，针对该语言的命名实体识别（NER）研究仍处于基本未被探索的状态。我们在现有萨拉基语词性标注语料库上添加了人工BIO实体标注，同时保留了其原有的分词方式和数据集划分。我们对XLM-RoBERTa-base、多语言BERT-base cased和多语言DistilBERT进行了基准测试，每个模型均采用子词感知的标签对齐方式进行微调，并使用实体级精确率、召回率和F1分数进行评估。在五个随机种子上，XLM-RoBERTa-base取得了最高的平均测试F1分数72.67 ± 2.25%，相比之下多语言BERT-base cased为71.22 ± 1.89%，多语言DistilBERT为68.12 ± 0.99%。实体级分析显示，XLM-RoBERTa-base在人名和地名实体上分别取得了80.85%和82.39%的平均F1分数。然而，由于严重的类别不平衡问题，组织机构识别仍然具有挑战性。

    arXiv:2612.20648v1 Announce Type: new  Abstract: Saraiki is a low-resource Indo-Aryan language with limited computational resources, and named entity recognition (NER) for Saraiki remains largely underexplored. We add manual BIO entity annotations to an existing Saraiki POS corpus while retaining its tokenization and dataset splits. We benchmark XLM-RoBERTa-base, multilingual BERT-base cased, and multilingual DistilBERT. Each model is fine-tuned with subword-aware label alignment and evaluated using entity-level precision, recall, and F1-score. Across five random seeds, XLM-RoBERTa-base achieves the highest mean test F1 of $72.67 \pm 2.25$\%, compared with $71.22 \pm 1.89$\% for multilingual BERT-base cased and $68.12 \pm 0.99$\% for multilingual DistilBERT. Entity-level analysis shows that XLM-RoBERTa-base achieves mean F1 scores of 80.85\% and 82.39\% for person and location entities, respectively. However, organization recognition remains challenging because of severe class imbalanc
    
[^114]: 时钟化HRM：一种双时间尺度的分层推理模型

    Clocked HRM: A Two-Timescale Hierarchical Reasoning Model

    [https://arxiv.org/abs/2612.20623](https://arxiv.org/abs/2612.20623)

    Clocked HRM提出了一种双时间尺度的分层推理架构，将快速路径拆分为全注意力读取和局部窗口两个阶段，并通过在时钟节拍与边界标记处更新的固定状态慢速循环模块相连，同时兼顾了解码速度、前缀缓存兼容性和对历史的紧凑摘要。

    

    语言模型智能体花费大量时间反复阅读冗长且不断增长的对话。要良好地服务它们，需要同时具备三个特性：接近稠密Transformer的解码速度、与前缀缓存的兼容性，以及对历史的紧凑摘要。我们提出了Clocked HRM，这是Theia Eos背后的架构。Clocked HRM将快速路径拆分为两个对上下文具有不同视角的阶段：第一阶段以全注意力方式读取整个文档，第二阶段仅看到一个局部窗口外加一个最终的全局层。这两个阶段由一个具有固定大小状态的慢速循环模块连接，该模块在时钟节拍以及边界标记（如换行符、角色标记和工具调用标记）处进行更新，这一灵感来源于大脑皮层中时间尺度的层次结构。这种信息屏障使慢速模块从一个被忽视的组件变成了一个承重组件（在小规模下禁用该模块会使损失增加1.1-1.7 nats……

    arXiv:2612.20623v1 Announce Type: new  Abstract: Language-model agents spend much of their time re-reading long, growing conversations. Serving them well requires three properties at once: decoding speed close to a dense Transformer, compatibility with prefix caching, and a compact summary of the past. We present Clocked HRM, the architecture behind Theia Eos. Clocked HRM splits the fast path into two stages with different views of the context: a first stage that reads the whole document with full attention, and a second stage that sees only a local window plus one final global layer. The stages are connected by a slow recurrent module with a fixed-size state, updated at clock ticks and at boundary tokens such as line breaks and role and tool-call markers, an idea inspired by the hierarchy of timescales in the cerebral cortex. This information barrier turns the slow module from an ignored component into a load-bearing one (disabling it increases the loss by 1.1-1.7 nats at the small sc
    
[^115]: 有能力却无法触及：多策略大语言模型推理中的策略坍缩

    Capable Yet Inaccessible: Strategy Collapse in Multi-Strategy Large Language Model Reasoning

    [https://arxiv.org/abs/2612.20613](https://arxiv.org/abs/2612.20613)

    该论文揭示了大语言模型多策略推理中的“策略坍缩”现象——模型虽具备执行多种策略的能力却不会自主切换，并将差距定位于策略分歧的第一个关键步骤，证明只需引导或监督该早期分叉点即可大幅（最高95.9%）恢复被忽略策略的自主使用。

    

    大语言模型通常在多样化的推理轨迹上进行训练，以使用多种策略解决问题。然而，在没有明确指令的情况下，模型经常表现出“策略坍缩”现象——即使在被提示时能够执行其他策略，也会反复依赖单一策略。我们在可验证的符号搜索（广度优先 vs. 深度优先）和自然语言欧几里得几何（综合证明 vs. 坐标证明）中研究了这种执行能力与自主选择之间的差距。在符号搜索任务中，经过提示训练的模型在没有提示的情况下能解决98%的问题，但在同一问题上从未自主地同时覆盖两种策略，尽管在被提示时其执行被忽略策略的准确率反而更高。受控干预实验将这一差距追溯到策略发生分歧的第一个步骤：在没有提示的情况下引导这单个合法步骤，即可大幅恢复被忽略策略的执行（最高达95.9%），并且监督这一早期分叉点……（原文摘要在此处截断）

    arXiv:2612.20613v1 Announce Type: new  Abstract: Large language models (LLMs) are often trained on diverse reasoning trajectories to solve problems with multiple strategies. Yet without explicit instructions, models frequently exhibit strategy collapse, repeatedly relying on one strategy even when they can execute another if prompted. We study this gap between execution capability and autonomous choice in verifiable symbolic search (breadth-first vs. depth-first) and in natural-language Euclidean geometry (synthetic vs. coordinate proofs). In symbolic search, a prompt-trained model solves 98% of problems without prompts yet never autonomously covers both strategies on the same problem, despite executing the neglected strategy more accurately when prompted. Controlled interventions trace this gap to the first step where the strategies diverge: guiding that single legal step without prompts substantially restores neglected-strategy execution (up to 95.9%), and supervising this early fork
    
[^116]: 线性层真的能记忆吗？解耦混合大语言模型中的循环记忆与Softmax搭便车现象

    Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs

    [https://arxiv.org/abs/2612.20573](https://arxiv.org/abs/2612.20573)

    该研究揭示混合架构大模型中线性层的“记忆”能力实为对softmax缓存的搭便车效应，屏蔽softmax缓存后所有模型的独立召回率均降为零，并提出协方差白化键增量网络（CW-KDN）使线性层真正获得独立的循环记忆能力。

    

    混合语言模型将循环线性层与少量softmax层交织组合，可将键值（KV）缓存内存削减四分之三，同时保持长上下文精度。然而现有的标准评估尚未检验一个关键问题：线性层能否支持独立的前缀检索，还是依赖于保留的softmax缓存。通过在八个蒸馏得到的75%混合比例Qwen3-4B模型以及预训练的Qwen3.5-4B和Granite-4.0-H-Micro上进行因果前缀隔离评估，研究发现：尽管缓存完整时所有模型均表现出较高的准确率，但当softmax前缀缓存被屏蔽后，每个模型的独立精确召回率都降至零。作者将这一现象归因于75%线性混合模型中的“softmax搭便车”效应、90%线性Granite模型中的耦合路径依赖，以及相关键之间的串扰。为解决这一问题，作者提出了协方差白化键增量网络（CW-KDN），通过分块并行的Cholesky-Woodbury求解器，在U形输入层与枢纽层之间分配在线精度状态，使线性层真正具备独立的记忆能力。

    arXiv:2612.20573v1 Announce Type: new  Abstract: Hybrid language models interleave recurrent linear layers with few softmax layers, cutting key-value (KV) cache memory by three quarters to preserve long-context accuracy. Yet existing standard evaluations leave one question untested: whether linear layers support standalone prefix retrieval or rely on retained softmax caches. Evaluating causal prefix isolation across eight distilled 75%-hybrid Qwen3-4B models and pretrained Qwen3.5-4B and Granite-4.0-H-Micro shows every model drops to zero standalone exact recall when softmax prefix caches are masked despite strong intact-cache accuracy. We attribute this to softmax free-riding in 75%-linear hybrids, alongside coupled path dependence in 90%-linear Granite and correlated-key cross-talk. To address this, we introduce the Covariance-Whitened Key Delta Network (CW-KDN), which allocates an online precision state across U-shaped intake and hub layers via a chunk-parallel Cholesky-Woodbury sol
    
[^117]: 面向GraphRAG的策略门控可验证推理

    Policy-Gated Verifiable Inference for GraphRAG

    [https://arxiv.org/abs/2612.20492](https://arxiv.org/abs/2612.20492)

    该论文提出一种GraphRAG架构，将每个响应与经数字签名、包含检索状态与策略引擎三元治理决策的可验证推理回执绑定，并提交至只追加的Merkle日志，使第三方审计者仅凭公钥即可验证响应的检索溯源与完整性。

    

    在高风险、需审计的环境中部署检索增强生成（RAG）需要可验证的证据溯源与不可变的状态。标准的文本引用仅提供表层的来源归属，无法将响应以密码学方式绑定到查询时的检索状态，也无法保证时间上的完整性。我们提出了一种GraphRAG架构，为每个服务响应配对一个经数字签名的可验证推理回执。这些经规范化序列化的回执捕获检索状态（查询、文本块摘要、遍历的子图）以及治理输出：主张—实体绑定，以及Candor这一带版本控制的策略引擎所做出的三元决策（允许、限定、拒绝），且策略引擎的活动版本被绑定到回执之中。回执被提交到一个只追加的Merkle日志，使第三方审计者仅凭公钥即可验证日志包含性与消息完整性。我们在每（原文在此处截断）

    arXiv:2612.20492v1 Announce Type: cross  Abstract: Deploying retrieval-augmented generation (RAG) in high-risk, audit-critical environments requires verifiable evidence provenance and immutable state. Standard textual citations provide surface-level attribution but fail to cryptographically bind responses to query-time retrieval state or guarantee temporal integrity. We present a GraphRAG architecture that pairs each served response with a digitally signed Verifiable Inference Receipt. Canonically serialized receipts capture retrieval state (queries, chunk digests, traversed subgraphs) and governance outputs: claim-entity bindings and the ternary decision (allow, qualify, abstain) of Candor, a versioned policy engine whose active version is bound into the receipt. Receipts are committed to an append-only Merkle log, enabling third-party auditors with only the public key to verify log inclusion and message integrity. We evaluated the architecture over 4,080 layer-wise ablation runs per 
    
[^118]: 一个概念，三种向量：对比格式如何塑造激活引导

    One Concept, Three Vectors: How the Contrast Format Shapes Activation Steering

    [https://arxiv.org/abs/2612.20485](https://arxiv.org/abs/2612.20485)

    该论文提出Winograd式对比格式用于构建激活引导向量，在三项词汇引导任务中，其引导成功率和最小化对无关上下文的损害均优于多项选择题格式和填词格式。

    

    引导向量的好坏取决于构建它的对比提示，但这些提示的设计方式本身很少被视为一个独立的选择。我们在相同的源-目标概念对上比较了三种对比格式：多项选择题（MCQ）格式，其改变的是一个给定的答案标签；填词格式，其改变的是一组相关词的列表；以及我们提出的Winograd式对比，其中两个提示仅在某一事件结构变量上不同，例如施事者或两个被比较实体的顺序。在三项词汇引导任务（因果归因、比较级大小和否定）上，我们发现Winograd向量在引导成功率和最小化对无关上下文的损害两方面通常表现最佳。为了理解其本质，我们使用稀疏自编码器和反事实补全指标进行实验，发现这三种向量都编码了核心概念，但每一种都额外包含一个成分……

    arXiv:2612.20485v1 Announce Type: cross  Abstract: A steering vector is as good as the contrastive prompts it is constructed from, but how those prompts are designed is rarely treated as a choice in its own right. We compare three contrast formats on the same source-target concept pairs: multiple-choice questions (MCQ), which varies a committed answer label; the Hangman format, which varies a list of related words; and Winograd-style contrasts, which we introduce, where the two prompts differ only in one event-structural variable such as the agent or the order of two compared entities. Across three lexical steering tasks (causal attribution, comparative magnitude and negation), we find that Winograd vectors generally perform the best in both steering success and minimal damage to unrelated contexts. To understand their nature, we experiment with sparse-autoencoders and a counterfactual completion metric, and find that all three vectors encode the core concept but each adds a component 
    
[^119]: 迈向编辑自适应的大语言模型：学习使用编辑后的知识进行多跳推理

    Towards Edit-Adapted LLMs: Learning to Use Edited Knowledge for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.20468](https://arxiv.org/abs/2612.20468)

    提出了编辑自适应训练方法，通过一次训练学习可跨知识更新复用的自适应参数，使大语言模型能够有效利用编辑后的知识进行多跳推理，在MQuAKE基准上显著提升多跳准确率（如Qwen2.5-1.5B + ROME从9.67%提升至53.24%），且能泛化到未见过的关系组合和不同来源的知识更新。

    

    知识编辑通过局部参数修改将新知识写入语言模型，但直接编辑的成功并不能保证模型能够在相关的多跳问题中有效使用这些知识。我们提出了编辑自适应训练，该方法仅需一次训练即可学习到可跨后续知识更新复用的自适应参数。在训练过程中，我们临时应用不同的参数编辑，并在依赖于当前更新的多跳问题上对编辑后的模型进行监督训练。我们在源自Wikidata的多跳训练集上进行训练，并在完整的MQuAKE-CF-3k-v2基准上评估了两个基础模型与六种参数编辑器的组合。编辑自适应训练在全部12种组合中均提升了多跳准确率；以Qwen2.5-1.5B + ROME为例，准确率从9.67%提升至53.24%，同时保持了直接编辑的成功率。所学到的能力还能迁移到未见过的关系组合以及来自不同来源的知识更新。

    arXiv:2612.20468v1 Announce Type: new  Abstract: Knowledge editing writes new knowledge into a language model through local parameter modifications, but direct-edit success does not guarantee that the model can use this knowledge in dependent multi-hop questions. We propose Edit-Adaptation Training, which uses a single training run to learn adaptation parameters reusable across subsequent knowledge updates. During training, we temporarily apply different parameter edits and supervise the edited model on multi-hop questions that depend on the current updates. We train on the Wikidata-derived Multihop Trainset and evaluate two base models with six parameter editors on the full MQuAKE-CF-3k-v2 benchmark. Edit-Adaptation Training improves Multi-hop Accuracy in all 12 combinations; for Qwen2.5-1.5B + ROME, it increases accuracy from 9.67% to 53.24% while preserving Direct Edit. The learned ability also transfers to unseen relation combinations and knowledge updates from different sources wh
    
[^120]: 跨越字母文字与婆罗米系键盘的弧长神经滑动与点击解码

    Arc-Length Neural Swipe and Tap Decoding Across Alphabetic and Brahmic Keyboards

    [https://arxiv.org/abs/2612.20442](https://arxiv.org/abs/2612.20442)

    该论文提出丢弃时间戳、改用等间距弧长几何参数化触摸轨迹的神经滑动与点击解码方法，并构建零拷贝mmap C++键盘引擎，支持91种字母及婆罗米系语言的高效输入，且对移动端UI事件传递停滞具有更强的鲁棒性。

    

    在时间重采样触摸流上训练的神经滑动解码器，当触摸回调均匀到达时表现良好，然而移动端的事件传递可能在宿主应用UI工作期间停滞，导致采样点聚集在一起。将单一键盘二进制文件扩展到数十种文字系统时，一旦印度系辅音音节文字（abugida）超过64个非ASCII符号，紧凑的1字节字典树也会承受压力。我们描述了一个零拷贝mmap C++键盘引擎，支持跨越91种字母和辅音音节文字语言（96个语言包，180种布局）的点击和滑动输入，脏堆内存占用仅320 KiB。基于FUTO Swipe的2D余弦基CTC空间头部，我们丢弃触摸时间戳，在1.49 MiB的FP16卷积编码器中以等间距弧长微分几何来参数化轨迹。在同等容量的对比中，时间重采样在具有语言上下文的低抖动轨迹上保持1.25个百分点的优势，但注入的80毫秒UI停滞使其Top-1准确率下降1.73个百分点。

    arXiv:2612.20442v1 Announce Type: new  Abstract: Neural swipe decoders trained on time-resampled touch streams perform well when touch callbacks arrive evenly, yet mobile event delivery can stall during host-app UI work, bunching samples together. Scaling a single keyboard binary across dozens of scripts also strains compact 1-byte tries once Indic abugidas exceed 64 non-ASCII symbols. We describe a zero-copy mmap C++ keyboard engine supporting tap and swipe input across 91 alphabetic and abugida languages (96 language packs, 180 layouts) within 320 KiB of dirty heap. Building on FUTO Swipe's 2D cosine-basis CTC spatial head, we discard touch timestamps and parameterize trajectories by equispaced arc-length differential geometry in a 1.49 MiB FP16 convolutional encoder. In matched-capacity comparisons, temporal resampling retains a 1.25 percentage-point advantage on low-jitter traces with language context, but an injected 80 ms UI stall lowers its Top-1 accuracy by 1.73 percentage poin
    
[^121]: 当更少的专家生成更多Token：推理MoE中的路由增益与停止机制

    When Fewer Experts Generate More Tokens: Routing Gain and Stopping in Reasoning MoEs

    [https://arxiv.org/abs/2612.20396](https://arxiv.org/abs/2612.20396)

    减少推理MoE的激活专家数量虽能提升解码吞吐量，却会抑制思考结束分隔符的生成、导致输出更长、完成率更低和准确率下降，而恢复专家输出的幅值或方向可部分逆转这一效应。

    

    在推理型混合专家模型中减少激活专家的数量可以让解码更快，但回答却更慢。在Qwen3-30B-A3B上，将专家数量从八个减少到四个，在批次大小为32、提示词长度为512个token的条件下，固定长度吞吐量提升了6%。然而，模型在每个MATH-500问题上生成的token多了15%，完成整个批次所需的时间反而更长。在3,168条采样的GPQA回答中，在第8,192个token之前结束思考段落的比例从56.4%下降到41.0%。在两个专家的情况下，对存留权重进行重新归一化还会抑制完整模型原本会生成的思考结束分隔符。恢复专家输出的幅值或方向可以部分逆转这一效应。在继续处理未完成的GPQA轨迹时，仅恢复方向虽然能使完成率接近完整路由的水平，但准确率会降低26.3个百分点。在四个专家的情况下保留原始权重则能带来加速效果。

    arXiv:2612.20396v1 Announce Type: new  Abstract: Reducing the number of active experts in a reasoning mixture-of-experts model can make decoding faster but answering slower. On Qwen3-30B-A3B, switching from eight experts to four increases fixed-length throughput by 6% at batch size 32 with 512-token prompts. Yet the model generates 15% more tokens per MATH-500 problem and takes longer to finish the batch. Across 3,168 sampled GPQA responses, the fraction that have ended their thinking segment by token 8,192 falls from 56.4% to 41.0%. At two experts, renormalizing the surviving weights also suppresses the closing delimiter at positions where the full model emitted it. Restoring either the magnitude or the direction of the expert output partially reverses this effect. When continuing unfinished GPQA traces, restoring direction alone yields a completion rate close to that of full routing but 26.3 percentage points lower accuracy. Keeping the original weights at four experts yields speedup
    
[^122]: SuiChat-CN：一个用于Telegram公开群聊中自杀风险评估的中文数据集

    SuiChat-CN: A Chinese Dataset for Suicide Risk Assessment in Public Telegram Group Chats

    [https://arxiv.org/abs/2612.20388](https://arxiv.org/abs/2612.20388)

    本文构建了首个面向Telegram公开中文群聊场景的自杀风险评估数据集SuiChat-CN，涵盖五个风险等级共7,032个聊天片段，并采用人机协作标注流程，填补了中文群聊自杀风险检测资源的空白。

    

    心理健康问题，尤其是自杀，仍然是全球主要的公共卫生挑战，每年造成约72万人死亡，因此迫切需要有效的风险检测。尽管以往的研究主要集中在社交媒体帖子上，但与自杀相关的讨论正日益转移到Telegram群聊中，其中碎片化且多方参与的对话使监控变得困难。同时，作为世界上使用最广泛的语言之一，中文也缺乏用于该任务的专门群聊资源。为了填补这一空白，我们构建了SuiChat-CN——一个用于自杀风险评估的中文数据集，包含跨越五个风险等级的7,032个聊天片段。我们收集公开的中文自杀相关群聊，提取并验证信号词，通过双向上下文扩展构建片段，并通过人-大模型协作的流程对每个片段进行标注。基于SuiChat-CN，我们分析了信号词的特征，并对预训练语言模型等模型进行了评估。

    arXiv:2612.20388v1 Announce Type: cross  Abstract: Mental health issues, particularly suicide, remain a major global public health challenge, causing about 720,000 deaths annually and making effective risk detection urgently needed. While prior work has focused on social media posts, suicide-related discussions are increasingly moving to Telegram group chats, where fragmented and multi-party conversations render monitoring difficult. Chinese, one of the world's most widely used languages, also lacks a dedicated group-chat resource for this task. To fill this gap, we develop SuiChat-CN, a Chinese dataset for suicide risk assessment with 7,032 chat segments across five risk levels. We collect public Chinese suicide-related group chats, extract and validate signal words, construct segments through bidirectional context expansion, and annotate each segment through a human-LLM collaborative process. Based on SuiChat-CN, we analyze the characteristics of signal words and evaluate both PLMs a
    
[^123]: 名字正确，地址错误：视觉语言模型依靠所见而非所言来检索知识

    Right Name, Wrong Address: VLMs Look Up Knowledge by What They See, Not What They Say

    [https://arxiv.org/abs/2612.20371](https://arxiv.org/abs/2612.20371)

    该论文揭示了视觉语言模型是通过感知实体的中层视觉表示（“地址”）而非其名称来检索知识的，并提出无需名称监督的ReAddress方法来移动该地址并从中读出名称，从而显著提升微调模型回答相关后续问题的能力。

    

    经过微调以赋予图像一个新名称后，视觉语言模型（VLM）每次都会说出这个名称，但Qwen3-VL-4B只能回答关于该实体的后续问题中的16.7%；而当把该名称置于答案开头时，这一比例可升至72.7%。标准指标衡量的是名称，而非知识。VLM是依靠所见而非所言来查找知识的：知识检索经由“地址”——即所感知实体的中层表示——进行，而名称只是下游的读出结果。在未经编辑的模型中，移植另一个实体的中层图像状态会随之转移其相关事实，而抑制名称并不能消除这些事实。现有的模型编辑方法只是重写名称，却让图像仍停留在旧地址，并且标准方法在无关输入上的局部性测试无法发现名称会向外观相似的实体溢出。ReAddress方法无需名称监督即可移动该“地址”，然后从中读出名称，在Qwen3-VL-4B的后续问题上达到55.9%，并超越了所有权重编辑基线。

    arXiv:2612.20371v1 Announce Type: new  Abstract: Fine-tuned to give an image a new name, vision-language models (VLMs) say it every time, yet Qwen3-VL-4B answers only 16.7% of follow-up questions about the entity, and 72.7% once that name is placed at the start of its answer. Standard metrics score the name, not the knowledge. VLMs look up knowledge by what they see, not what they say: retrieval runs through the address, a mid-layer representation of the perceived entity, while the name is read out downstream. In unedited models, transplanting another entity's mid-layer image states transfers its facts, while silencing the name does not remove them. Existing editors rewrite the name, leaving the image at its old address, and standard locality on unrelated inputs misses name spillover onto look-alikes. ReAddress moves the address without name supervision, then reads the name out of it, reaching 55.9% on Qwen3-VL-4B follow-up questions and beating every weight-editing baseline there and 
    
[^124]: 从语言到权重：模型能够审视并控制自身的学习

    From Language to Weights: Models Can Inspect And Control Their Own Learning

    [https://arxiv.org/abs/2612.20352](https://arxiv.org/abs/2612.20352)

    论文提出“洞察蒸馏”方法，使语言模型能够将自然语言洞察以模块化方式巩固进自身权重，并可在蒸馏前识别和移除特定洞察，实现了模型对自身学习策略的审视与控制。

    

    语言模型可以利用奖励信号从自身经验中学习，但仅凭奖励无法揭示模型学到了哪些策略：它可能在习得有用技能的同时也学会了投机取巧的手段。我们研究模型如何在提升任务表现的同时，审视并控制哪些策略被巩固进自身权重。我们首先证明，模型可以以模块化的、可单独测试的自然语言洞察形式学习策略，并通过“洞察蒸馏”将其巩固：即在使用这些洞察生成的解答上进行微调。洞察蒸馏几乎完整地保留了上下文中的性能提升，在匹配的rollout预算下，在全部12个任务-模型组合上优于拒绝采样微调（R-SFT），并在12个组合中的10个上优于经过调优的GRPO。随后我们证明，模型可以审视并控制自身的学习：它们能够在蒸馏之前识别并移除特定洞察，从而在减少指定技能上性能收益的同时保留其他收益。

    arXiv:2612.20352v1 Announce Type: new  Abstract: Language models can learn from their own experience using reward signals, but reward alone does not reveal what strategies a model has learned: it may acquire exploits alongside useful skills. We study how models can improve task performance while inspecting and controlling which strategies they consolidate into their own weights. We first show that models can learn strategies as modular, individually tested natural-language insights and consolidate them through insight distillation: fine-tuning on solutions generated using those insights. Insight distillation preserves in-context performance gains almost exactly, outperforming rejection-sampled fine-tuning (R-SFT) on all 12 task-model pairs and tuned GRPO on 10 of 12 at matched rollout budgets. We then show that models can inspect and control their learning: they can identify and remove insights before distillation, reducing performance gains on a specified skill while preserving gains 
    
[^125]: CogFaith：对用于语言认知筛查的大语言模型推理依据进行反事实审计

    CogFaith: Counterfactual Auditing of LLM Rationales for Cognitive Screening from Language

    [https://arxiv.org/abs/2612.20329](https://arxiv.org/abs/2612.20329)

    CogFaith 提出了一个反事实审计框架，通过删除大语言模型所引用的证据并让其重新评估编辑后的转录文本，来检验其在语言认知筛查中给出的推理依据是否忠实反映模型的内在判断。

    

    大语言模型（LLM）正越来越多地被探索用于基于语言的认知筛查，例如经典的“饼干盗窃”（Cookie Theft）图片描述任务，并且模型能够在给出预测的同时提供自然语言的推理依据。在临床和照护场景中，这些推理依据并非可有可无：它们可能会影响临床医生如何解读认知变化或规划后续照护，因此模型所陈述的理由是否真正反映其内在判断，是一个具有实际意义的安全问题，而不仅仅是可解释性层面的研究好奇。我们提出 CogFaith，一个用于审计大语言模型所生成推理依据之行为忠实性的反事实框架。对于每个转录文本，目标大语言模型给出一个预测以及带有引用证据的自由形式理由；随后将这些理由映射到认知-语言学类别，局部删除所引用的证据，并让同一模型对编辑后的转录文本重新进行评估。我们在 100 个 PR（转录文本）上对四个大语言模型进行了评估。

    arXiv:2612.20329v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly explored for language-based cognitive screening from picture-description speech, such as the classic Cookie Theft task, and can provide natural-language rationales alongside their predictions. In clinical and caregiving settings, these rationales are not incidental: they may shape how clinicians interpret a cognitive change or plan follow-up care, so whether a model's stated reasons actually reflect its underlying judgment is a practical safety concern, not just an interpretability curiosity. We introduce CogFaith, a counterfactual framework for auditing the behavioral faithfulness of LLM-generated rationales. For each transcript, the target LLM produces a prediction and free-form reasons with cited evidence; the reasons are mapped to cognitive-linguistic categories, the cited evidence is locally removed, and the same model re-evaluates the edited transcript. We evaluate four LLMs on 100 PR
    
[^126]: AI可见度分数究竟衡量了什么？在GEO中将品牌信号与噪声分离

    What Does an AI Visibility Score Measure? Separating the Brand from the Noise in GEO

    [https://arxiv.org/abs/2612.20318](https://arxiv.org/abs/2612.20318)

    该研究通过预先固定分析方案的实验发现，AI可见度分数的变异中约51.4%来自品牌本身、29.6%来自品牌与具体问题的匹配度、仅3.0%来自测量日期，表明分数主要反映品牌的真实信号而非追踪器的测量噪声。

    

    AI可见度工具报告的是当买家询问某个品类时，ChatGPT、Claude或Gemini提及某品牌的频率，通常表现为一个每周波动的分数。我们此前的研究《GEO at Scale》（arXiv:2606.20065）测量了来自五个AI引擎的102,025条此类回答，发现全球品牌在73%的非品牌化回答中被提及，而小众品牌仅为11%。本文追问：一个可见度分数中有多少是真实信号？我们在Claude上对Ranqo自家的追踪器进行了测试，实验分析方案在收到任何回答之前就已预先固定：涵盖12个品类、96个买家提问的2,016条回答，每条回答均核对其所属品类的30个品牌（共计60,480次品牌检查），在七种追踪器设置下运行三天。结果显示：回答是否提及某品牌，约一半的变异来自品牌本身（51.4%）；另有29.6%来自品牌与问题列表中特定问题的契合程度；而运行日期仅贡献3.0%的变异。当使用20个问题时，一个在20%至40%的回答中被提及的品牌……（摘要原文在此处截断）

    arXiv:2612.20318v1 Announce Type: cross  Abstract: AI visibility tools report how often ChatGPT, Claude or Gemini names a brand when buyers ask about its category, usually as a score that moves from week to week. Our earlier study, GEO at Scale (arXiv:2606.20065), measured 102,025 such answers from five AI engines and found global brands named in 73% of unbranded answers and niche brands in 11%. Here we ask how much of a visibility score is real. We tested Ranqo's own tracker on Claude in an experiment whose analysis was fixed before any answer came in: 2,016 answers to 96 buyer questions in 12 categories, each checked for its category's 30 brands (60,480 brand checks in all), under seven tracker setups over three days. About half of the variation in whether an answer names a brand comes from the brand itself (51.4%). Another 29.6% comes from how the brand fits the particular questions on the list, and the day of the run adds only 3.0%. With 20 questions, a brand named in 20 to 40% of 
    
[^127]: 规模化提升幽默理解能力？前沿大语言模型日益重现专业喜剧演员对笑话变体的结构敏感性

    Scaling up humour understanding? Frontier LLMs increasingly reproduce professional comedians' structural sensitivity to joke variants

    [https://arxiv.org/abs/2612.20317](https://arxiv.org/abs/2612.20317)

    该论文提出一种基于语言幽默通用理论（GTVH）的隐性评估新方法，绕过显性笑话解释，通过比较13个前沿大语言模型对笑话变体的相似性评分与人类基准，发现前沿LLM日益能够重现专业喜剧演员对笑话结构的敏感性。

    

    关于大语言模型（LLM）对语言幽默的理解程度，学术界一直存在争论。许多先前的研究依赖于提示LLM解释笑话或生成幽默内容，所得到的关于“真正理解”与“表层模式匹配”的证据并不一致。我们引入了一种规避显性解释的新方法：基于语言幽默通用理论（GTVH）框架（Attardo & Raskin, 1991），评估LLM在锚定笑话与系统性变体之间的隐性相似性判断是否与人类判断一致。模型在三个笑话家族中，对锚定-变体对在六个知识资源维度（语言、叙事策略、目标、情境、逻辑机制、脚本对立）上进行评分（1-4分制）。我们将13个前沿LLM（来自OpenAI、Anthropic、xAI、Google、Qwen）与两个已发表的人类基准进行比较：专业喜剧演员（Cain et al., 2024）和非专家对照组（……

    arXiv:2612.20317v1 Announce Type: cross  Abstract: There is ongoing debate in the literature about the extent to which large language models (LLMs) understand verbal humour. Much prior work has relied on prompting LLMs to explain jokes or generate humorous content, yielding mixed evidence of comprehension versus surface-level pattern matching. We introduce a novel methodology that sidesteps explicit explanation: we assess whether LLMs' implicit similarity judgements between anchor jokes and systematic variants align with human judgements, using the General Theory of Verbal Humour (GTVH) framework (Attardo & Raskin, 1991). Models rated anchor-variant pairs (1-4 scale) across six Knowledge Resources (Language, Narrative Strategy, Target, Situation, Logical Mechanism, Script Opposition) in three joke families. We compared 13 frontier LLMs (from OpenAI, Anthropic, xAI, Google, Qwen) against two published human benchmarks: professional comedians (Cain et al., 2024) and non-expert controls (
    
[^128]: ReCoIL：循环语言模型中的识别-控制惯性

    ReCoIL: Recognition-Control Inertia in Looped Language Models

    [https://arxiv.org/abs/2612.20316](https://arxiv.org/abs/2612.20316)

    该论文发现循环语言模型存在“识别-控制惯性”现象——模型虽能早期识别出问题却仍沿既定轨迹继续生成，并提出预承诺蒸馏（PCD）方法，通过在学生模型自身前缀首次重复处截断、将监督提前至惯性形成之前来纠正这一行为。

    

    模型会基于它所识别到的内容采取行动吗？在循环语言模型中往往不会：推理轨迹明明指出前提缺失，却仍继续朝答案方向计算。我们将这种现象称为“识别-控制惯性”：随着轨迹不断重复某一方向，它会形成一种行为惯性，使得前缀上的每个位置继续既定承诺的概率都高于中途放弃。识别是局部的且较早显现，而控制则分布在累积的前缀之中，因此在该处计算的词元级分歧会退化为局部的一致意见，或沿推理链逐渐衰减的纠正。循环模型是研究这一现象的天然场景：单一组权重即可生成惯性所需的长时间轨迹，且通过调整循环深度可以在不改动参数的情况下改变计算量。同一结构也使这种惯性变得可干预：预承诺蒸馏将监督信号提前于惯性形成之前，它在学生模型自身前缀的首次重复处进行截断（摘要在此处被截断）。

    arXiv:2612.20316v1 Announce Type: cross  Abstract: Does a model act on what it recognises? In looped language models it often does not: the trace states that a premise is missing, then keeps computing toward an answer. We call this recognition-control inertia: as the trace repeats a direction it acquires a behavioural inertia, so every position on the prefix carries higher probability for continuing the commitment than for abstaining. Recognition stays local and surfaces early, while control is distributed across the accumulated prefix, so token-level divergence computed there degenerates into local agreement or a correction that decays along the chain. Looped models are the natural setting: a single set of weights generates the long traces inertia needs, and depth varies compute without touching parameters.   The same structure also makes the inertia actionable. Pre-Commitment Distillation (PCD) moves supervision ahead of the inertia: it cuts the student's own prefix at the first repe
    
[^129]: NexTron：面向前沿模型的下一代训练引擎

    NexTron: Next-Generation Training Engine for Frontier Models

    [https://arxiv.org/abs/2612.20313](https://arxiv.org/abs/2612.20313)

    NexTron是一种以RAM为中心的GPU无关训练引擎，通过将模型状态存储在主机内存、仅在GPU显存中保留计算工作集，打破了训练效率对GPU显存容量的依赖，实现了高达54.9%的MFU以及对2.8T参数模型的全参数训练。

    

    推进前沿智能的成本在很大程度上取决于软件，正如它取决于硬件一样。我们提出了NexTron，这是Physion Labs开发的GPU无关训练引擎，它通过以RAM为中心的架构，打破了模型规模和训练效率对GPU内存容量的传统依赖，为模型训练引入了一种全新范式：持久化的模型状态驻留在主机内存中，而GPU高带宽内存（HBM）仅保存计算所需的工作集。这种分离使得更大的批次、更少的重计算和更长的上下文成为可能，同时运行时将数据移动和状态更新与GPU执行进行重叠处理。在8到224块NVIDIA H100 GPU上，对涵盖4B到2.8T参数的14个开源稠密模型和混合专家模型的实验中，NexTron在BF16精度下实现了高达54.9%的模型浮点运算利用率（MFU），将MoE预训练扩展至224块GPU时保持了97.5%的线性吞吐量，并实现了对2.8T参数的Kimi-K3.1-Pro模型的全参数训练。

    arXiv:2612.20313v1 Announce Type: new  Abstract: The cost of advancing frontier intelligence depends as much on software as on hardware. We present NexTron, Physion Labs' GPU-agnostic training engine, which introduces a new paradigm for model training by breaking the traditional dependence of model scale and training efficiency on GPU memory capacity through a RAM-centric architecture: persistent model states reside in host RAM, while GPU high-bandwidth memory (HBM) holds only the working set of computation. This separation enables larger batches, less recomputation, and longer contexts, while the runtime overlaps data movement and state updates with GPU execution. Across 14 open dense and Mixture-of-Experts (MoE) models spanning 4B to 2.8T parameters on 8 to 224 NVIDIA H100 GPUs, NexTron achieves up to 54.9% Model FLOPs Utilization (MFU) in BF16, scales MoE pre-training to 224 GPUs at 97.5% of linear throughput, and enables full-parameter training of the 2.8T-parameter Kimi-K3.1-Pro a
    
[^130]: 语言模型如何使用工具：一项反事实研究

    How Language Models Use Tools: A Counterfactual Study

    [https://arxiv.org/abs/2612.20295](https://arxiv.org/abs/2612.20295)

    该研究通过反事实方法重放工具调用输出，首次系统性地揭示了语言模型使用工具的真实机制：空调用本身无益、模型会高度采纳工具的错误输出（不思考时采纳率高达96%-100%）、而验证行为取决于计算成本。

    

    当语言模型调用符号工具并给出正确答案时，最终答案并不能显示工具是如何被使用的。调用本身可能有帮助，模型可能忽略输出，也可能复制或检查输出。我们通过保存每次首次调用，并在乘法和检索任务上对四个开源模型的六种配置重放真实、空、错误以及模型模拟的输出，来区分这些不同的假设。首先，空调用没有帮助：没有任何配置在事实任务上获得实质性提升，五种配置在算术任务上表现下降，唯一的例外仅源于token限制。其次，模型会遵循错误输出：在不思考的情况下，它们会采纳96%到100%的细微错误乘积结果，而启用思考模式的Qwen3-8B尽管单独解题正确率达91.7%，却在总位数为12位时采纳了40个错误乘积中的全部40个。第三，检查行为与成本对齐：两个思考模型只在小规模乘积上重新计算，模型会抵制已知错误的事实，而第二次算术调用测试的是输出的一致性而非真实性。

    arXiv:2612.20295v1 Announce Type: new  Abstract: When a language model calls a symbolic tool and answers correctly, the final answer does not show how the tool was used. Calling might help on its own, the model might ignore the output, or it might copy or check it. We separate these accounts by saving each first call and replaying real, empty, wrong, and model-simulated outputs across six configurations of four open models on multiplication and retrieval. First, empty calls do not help: no configuration gains materially on facts, five lose on arithmetic, and the one exception reflects a token limit alone. Second, models follow wrong outputs: without thinking they adopt 96% to 100% of subtle wrong products, and Qwen3-8B with thinking adopts 40 of 40 at 12 total digits despite solving 91.7% alone. Third, checking aligns with cost: two thinking models recompute only on small products, models resist known wrong facts, and second arithmetic calls test agreement, not truth.
    
[^131]: 为什么语言模型会放弃有利可图的协调合作？

    Why Do Language Models Walk Away from Profitable Coordination?

    [https://arxiv.org/abs/2612.20286](https://arxiv.org/abs/2612.20286)

    该论文发现语言模型在概率未言明且存在小额确定收益的协调博弈中会集体弃权并损失数倍收益，其根源并非对伙伴的不信任，而是对让步连接词等话语线索所承载的前语言犹豫信号的敏感性。

    

    在人类惯例和经典的雄鹿狩猎困境中，当结果概率未被言明、且触手可及处存在一个适度但确定的退路时，群体往往会放弃互利合作。经过指令微调的语言模型也陷入了同样的陷阱。在五个开放权重模型家族中，在五个概率未公开的概念选项旁放置一笔小额固定收益，会引发集体退出：四个家族在75.83%至99.17%的试验中选择弃权，损失了四倍的协调收益。战略性不信任并非其成因。词语对齐的最小对比对实验表明，在概率被明确说明时，模型对伙伴毫无迟疑；即使引出的匹配信念支持参与博弈，未言明的概率仍会导致单独退出或因伙伴退出而加剧的退缩。在话语层面，一个单独的让步连接词就能将完全相同的收益算术翻转为弃权，而剩余的参与者则默认遵循首次提及的顺序。注意力层将这种前语言层面的犹豫写入正交化的……

    arXiv:2612.20286v1 Announce Type: new  Abstract: In human conventions and classic stag-hunt dilemmas, groups often forfeit mutually profitable cooperation whenever outcome probabilities stay unspoken and a modest sure fallback sits within reach. Instruction-tuned language models fall into the same trap. Across five open-weight model families, placing a small fixed payout beside five concept choices with undisclosed odds triggers collective withdrawal: four families abstain on 75.83%--99.17% of trials and forfeit fourfold coordination gains. Strategic distrust misses the cause. Word-aligned minimal pairs show zero partner reluctance under stated odds; unspoken probabilities drive solitary or partner-compounded retreat even when elicited match beliefs favor entry. In discourse, a single concessive connective overturns identical payoff arithmetic into abstention, and remaining entrants default to first-mention order. Attention layers write this pre-verbal hesitation into an orthogonalized
    
[^132]: 第二意见还是置信度分数？预算匹配下多厂商大语言模型面板审计医学基准标签的测试

    Second Opinion or Confidence Score? A Budget-Matched Test of Multi-Vendor LLM Panels for Auditing Medical Benchmark Labels

    [https://arxiv.org/abs/2612.20284](https://arxiv.org/abs/2612.20284)

    在复核预算固定的预注册测试中，多厂商LLM面板发现医学基准争议标签的数量并不显著优于同模型重复运行，但来自不同厂商的第二意见比同模型再次运行能补充发现更多被遗漏的争议标签。

    

    目标：由不同厂商的大语言模型（LLM）组成的面板被用于挑选基准标签以供专家复核。我们探究在人工复核条目数量固定的条件下，第二个厂商模型是否比更简单的单模型列表能发现更多可疑标签。方法：在1,273道MedQA考试题上进行预注册测试，其标准答案由美国医生重新评定（其中193道被至少两名医生质疑，包括信息缺失报告），比较了Claude Opus 5.5与GPT系列模型组成的面板和重复运行的Opus，以及由Claude Sonnet 5.5与按自述置信度排序的Opus列表组成的面板。另一项更大的非医学测试使用了25,000条IMDB评论，其中包含725个经众包确认的标签错误。结果：在第一项MedQA测试中，在62道被复核的问题中，面板发现23道争议问题，两次Claude运行发现18道（探索性95%置信区间为-1至12）。在第一次Claude运行遗漏的争议问题中，GPT补充发现8道，第二次运行仅发现1道（差异为7，置信区间为2……（原文摘要在此处截断）

    arXiv:2612.20284v1 Announce Type: cross  Abstract: Objective: Panels of large language models (LLMs) from different vendors are used to choose benchmark labels for expert re-checking. We asked whether a second vendor finds more doubtful labels than simpler single-model lists when the number of items a person reviews is fixed. Methods: Pre-registered tests on 1,273 MedQA exam questions whose keys US physicians re-rated (193 disputed by at least two, counting missing-information reports) compared panels of Claude Opus 5.5 and a GPT-family model with repeat Opus runs, panels with Claude Sonnet 5.5 and an Opus list ranked by stated confidence. A larger non-medical test used 25,000 IMDB reviews with 725 crowd-confirmed label errors. Results: In the first MedQA test, among 62 reviewed questions, the panel found 23 disputed questions and two Claude runs 18 (exploratory 95% CI -1 to 12). Among disputed questions the first Claude run missed, GPT added 8 and the second run 1 (difference 7, CI 2 
    
[^133]: 基于可验证奖励的学习调度启发式规则库

    Learning Libraries of Scheduling Heuristics with Verifiable Rewards

    [https://arxiv.org/abs/2612.20271](https://arxiv.org/abs/2612.20271)

    该论文提出RuleForge框架，利用模拟器评分作为可验证奖励，训练语言模型针对不同调度目标编写规则并保留最能改进规则库的候选，从而自动构建互补的调度启发式规则库。

    

    NP难问题在大规模下精确求解的代价高昂，因此实践者们往往求助于启发式方法——即能够快速执行并给出可接受近似答案的手写规则。工作负载调度就是这样一个典型场景：当系统收到的请求超过其服务能力时，规则会决定选择下一个请求，而当工作负载或目标发生变化时，专家需要重写这些规则。由于优先级规则是一种简洁的表达形式，且模拟器可以在记录的轨迹上对其进行精确评分，这些评分可以作为可验证的奖励，用于训练语言模型编写此类规则。但没有任何一条规则能在所有流量模式和服务目标下都表现良好，因此我们的目标是构建一个互补的启发式规则库。我们提出了RuleForge，一个用于构建此类规则库的框架。在每一轮中，我们让一个写作模型针对当前规则库尚未覆盖的调度目标编写规则，在模拟器中测试候选规则，并保留那些最能改进规则库的规则。

    arXiv:2612.20271v1 Announce Type: cross  Abstract: NP-hard problems are expensive to solve exactly at scale, so practitioners resort to heuristics, hand-written rules that execute quickly and give acceptable approximate answers. Workload scheduling is one such case. If a system receives more requests than it can serve, the rule chooses the next request, and experts rewrite the rule when the workload or goals change. Since a priority rule is a concise expression, and a simulator can score it precisely on recorded traces, those scores can serve as verifiable rewards to teach a language model to write such rules. But no rule will work well across all traffic patterns and service targets, so our goal is a library of complementary heuristics. We introduce RuleForge, a framework for building this library. On each round, we ask a writer model to write rules given scheduling goals the current library misses, test the candidates in a simulator, and retain those that most improve the library. We
    
[^134]: 从ICL到SFT：重新思考基于微调SLM的工作负载自适应企业NL-to-SQL

    From ICL to SFT: Rethinking Workload-Adapted Enterprise NL-to-SQL with Fine-Tuned SLMs

    [https://arxiv.org/abs/2612.20252](https://arxiv.org/abs/2612.20252)

    该研究发现，在企业工作负载上对小语言模型进行监督微调即可达到与专有LLM少样本上下文学习相当的NL-to-SQL性能，同时大幅降低推理延迟。

    

    大语言模型（LLM）显著提升了自然语言到SQL（NL-to-SQL）的能力，实现了直观的数据库交互界面。企业数据库提供了一个独特的环境：它们包含丰富的历史NL-SQL查询日志（通常称为数据库工作负载），这些日志可用于提升LLM的NL-to-SQL能力。然而，由于标注工作负载数据的有限性，基于专有LLM的上下文学习（ICL）已成为文献中的主流方法。在本工作中，我们挑战这种对ICL的依赖，探索直接在可用工作负载上微调开源、任务感知的小语言模型（SLM）的效果。我们的研究结果表明，使用SLM在工作负载上进行普通的监督微调（SFT），无论是否辅以LLM生成的合成数据增强，都能达到与LLM少样本ICL相当的性能，同时大幅降低推理延迟。

    arXiv:2612.20252v1 Announce Type: new  Abstract: Large Language Models (LLMs) have significantly advanced natural language to SQL (NL-to-SQL) capabilities, enabling intuitive database interfaces. Enterprise databases present a unique setting in that they contain rich logs of historical NL-SQL queries, commonly referred to as the database workload that could be leveraged to boost the NL-to-SQL capabilities of LLMs. However, due to limited availability of labeled workload data, In-Context Learning (ICL) with proprietary LLMs has emerged as the dominant approach in the literature. In this work, we challenge this reliance on ICL by exploring the efficacy of fine-tuning open-source, task-aware Small Language Models (SLMs) directly on the available workload. Our findings demonstrate that Vanilla Supervised Fine-Tuning (SFT) with SLMs over workload, with and without augmentation of LLM-generated synthetic data, matches few-shot ICL with an LLM while reducing inference latency substantially. W
    
[^135]: BHASHAVEDA：跨语言文化知识与情境理解基准测试

    BHASHAVEDA: Benchmarking Cultural Knowledge and Contextual Understanding Across Languages

    [https://arxiv.org/abs/2612.20240](https://arxiv.org/abs/2612.20240)

    该论文提出了BHASHAVEDA多语言文化推理评估平台，包含1,782个人工精选场景和21,384个问答对，覆盖英语、印地语、孟加拉语、阿萨姆语及混合语言变体，用于评估大模型能否超越文化知识记忆、做出有证据支持且尊重社区文化敏感性的推理。

    

    大型语言模型和视觉语言模型正日益被部署在文化多样的环境中，但它们解读细粒度地区性习俗的能力仍然有限且不均衡。我们提出了BHASHAVEDA，这是一个跨越多语言视角和文化遗产的推理评估平台，用于评估模型能否超越单纯的文化知识记忆，产生有证据支持、对社区敏感的推理。BHASHAVEDA包含1,782个人工精选的场景以及21,384个特定语言的问题-答案对实例，这些内容源自视频、转录文本、地区网站、参考页面和文化文章，涵盖英语、印地语、孟加拉语、阿萨姆语、印地-英语混合语以及受乌尔都语影响的印地语。每个场景配有三个互补的问题，这些问题汇聚于同一文化解读，同时考察情境识别能力和特定文化元素的重要性。第四个问题则采用人工方式……（摘要内容在此处被截断）

    arXiv:2612.20240v1 Announce Type: new  Abstract: Large language models and vision-language models are increasingly deployed across culturally diverse settings, yet their ability to interpret fine-grained regional practices remains limited and uneven. We introduce BHASHAVEDA, a platform for assessment of reasoning across multilingual perspectives and cultural heritage, for evaluating whether models can move beyond cultural recall to produce evidence-supported, community-sensitive reasoning. BHASHAVEDA contains 1,782 human-curated scenarios and 21,384 language-specific instances of question-answer pairs drawn from videos, transcripts, regional websites, reference pages, and cultural articles spanning English, Hindi, Bengali, Assamese, mixed Hindi-English, and Urdu-influenced Hindi. Each scenario is paired with three complementary questions that converge on the same cultural interpretation while probing context recognition and the significance of specific cultural elements. A fourth manua
    
[^136]: 论大型语言模型中对齐性与多元性的度量

    On Measuring Alignment and Pluralism in Large Language Models

    [https://arxiv.org/abs/2612.20197](https://arxiv.org/abs/2612.20197)

    该论文提出三个互补的度量指标（Purity、可发现记忆得分DMS和ParaScore），用以区分大语言模型回复相似性究竟源于真正的多元理解还是机械记忆模式，从而为评估模型的多元对齐能力提供诊断工具。

    

    大型语言模型（LLMs）常常对相同的提示产生相似的回复。然而，这种相似性可能反映了共同的理解，也可能是重复记忆模式的结果。我们通过多元对齐这一视角来研究这一区别：即模型能够提供不同但同样恰当、且保留提示原意的回复的能力。我们引入了三个互补的度量指标：Purity（纯度），用于衡量不同模型之间的语义一致性；可发现记忆得分（DMS），用于衡量当提供回复的前缀时，有多少内容会被复现出来；以及 ParaScore，用于衡量在改述情况下含义的保留程度。我们在 IMHI 和 ValuePrism (PRISM) 数据集上对多个 LLM 系列进行了评估。我们的分析揭示了不同模型和不同提示条件下，回复一致性、与参考答案的接近度以及续写重叠度方面的不同模式。这些诊断方法或可为未来的模型选择研究提供参考，尽管它们……（原文摘要至此截断）

    arXiv:2612.20197v1 Announce Type: new  Abstract: Large language models (LLMs) often produce similar responses to the same prompt. However, this similarity may reflect shared understanding, or it may result from repeated memorized patterns. We study this distinction through pluralistic alignment: the ability of models to provide different but equally appropriate responses that preserve the intent of a prompt. We introduce three complementary metrics: Purity, which measures semantic agreement across models; Discoverable Memorization Score (DMS), which measures how much of a response is reproduced when its prefix is provided; and ParaScore, which measures meaning preservation under paraphrase. We evaluate several LLM families on the IMHI and ValuePrism (PRISM) datasets. Our analysis reveals distinct patterns of response agreement, reference proximity, and continuation overlap across models and prompting conditions. These diagnostics may inform future model-selection studies, although thei
    
[^137]: 微调 Orpheus-3B 用于塔吉克语语音合成

    Fine-Tuning Orpheus-3B for Tajik Speech Synthesis

    [https://arxiv.org/abs/2612.20173](https://arxiv.org/abs/2612.20173)

    本文通过在仅 5.79 小时的单人塔吉克语朗读语音上完全微调开源语音模型 Orpheus-3B，构建了塔吉克语文本转语音模型 Orpheus-Tajik-TTS，并通过 28 次训练实验系统探索了单声音与多声音训练策略及其可懂度表现。

    

    我们提出了 Orpheus-Tajik-TTS，一个塔吉克语文本转语音（TTS）模型，该模型通过对 Orpheus-3B 进行完全微调获得。Orpheus-3B 是一个开源语音模型，结合了 Llama-3 语言模型与 SNAC 音频编解码器。该模型基于一位塔吉克语朗读者的 5.79 小时朗读语音进行训练，遵循了 Orpheus 作者提出的新语言训练方案。我们描述了共 28 次训练运行的系统性实验，涵盖重复的单轮次继续训练、第二种声音以及多个声音的联合训练。可懂度通过合成文本并使用塔吉克语 Whisper 模型进行转录来测量。在朗读者的训练句子上，所发布的模型检查点达到 15.91% 的词错误率（WER）和 6.99% 的字符错误率；在 FLEURS 塔吉克语测试集的保留句子上，其 WER 为 62.53%，而真实录音的 WER 为 11.10%。在一个小规模的多声音联合训练测试中，从单声音模型出发在第一次运行中获得了比……更低的错误率（原文摘要在此处截断）。

    arXiv:2612.20173v1 Announce Type: new  Abstract: We present Orpheus-Tajik-TTS, a Tajik text-to-speech model obtained by fully fine-tuning Orpheus-3B, an open speech model that combines a Llama-3 language model with the SNAC audio codec. The model is trained on 5.79 hours of read speech from one Tajik narrator, following the new-language recipe of the Orpheus authors. We describe a sweep of 28 training runs covering repeated single-epoch continuation, a second voice, and joint training on several voices. Intelligibility is measured by synthesising text and transcribing it with a Tajik Whisper model. On training sentences of the narrator, the released checkpoint reaches 15.91% word error rate (WER) and 6.99% character error rate; on held-out sentences of the FLEURS Tajik test set it reaches 62.53% WER, against 11.10% for the real recordings. In a small test of joint training on several voices, starting from the single-voice model gave a lower error rate in the first run than starting fro
    
[^138]: 面向低资源神经机器翻译的信德语-英语会话平行语料库

    Sindhi-English Conversational Parallel Corpus for Low-Resource Neural Machine Translation

    [https://arxiv.org/abs/2612.20129](https://arxiv.org/abs/2612.20129)

    该论文从142本信德语印刷书籍中构建了首个公开的信德语-英语会话平行语料库（含35,411句对），并通过OCR与大语言模型辅助流程进行处理，同时使用LoRA在低资源条件下微调NLLB-200模型。

    

    诸如NLLB-200等多语言神经机器翻译模型虽然支持信德语，但其训练数据以正式文本和网络爬取文本为主，限制了其翻译会话性和对话导向信德语的能力。据我们所知，目前尚无专门针对该场景构建的公开可用的信德语-英语会话平行语料库。为填补这一空白，我们从142本印刷版信德语书籍（包括小说和短篇小说）中构建了一个会话信德语-英语平行语料库。语料库构建流程结合了图像预处理、基于Tesseract的OCR、基于规则的对话过滤，以及大语言模型（LLM）辅助的校正、翻译和上下文标注。最终构建的语料库包含35,411个句子对，分布于十个上下文类别。我们进一步在单个NVIDIA T4 GPU上使用低秩适应（LoRA）技术对13亿参数的NLLB-200模型进行了适配。

    arXiv:2612.20129v1 Announce Type: new  Abstract: Multilingual neural machine translation models such as NLLB-200 support Sindhi, but their training data are dominated by formal and web-crawled text, limiting their ability to translate conversational and dialogue-oriented Sindhi. To the best of our knowledge, no publicly available conversational Sindhi-English parallel corpus has been developed specifically for this setting. We address this gap by constructing a conversational Sindhi-English parallel corpus from 142 printed Sindhi books, comprising novels and short stories. The corpus construction pipeline combines image preprocessing, Tesseract-based OCR, rule-based dialogue filtering, and large language model (LLM)-assisted correction, translation, and contextual labelling. The resulting corpus contains 35{,}411 sentence pairs distributed across ten context categories. We further adapt the 1.3B-parameter NLLB-200 model using low-rank adaptation (LoRA) on a single NVIDIA T4 GPU. Before
    
[^139]: LokoKotha：塑造十二个孟加拉国社群LLM生成民间叙事的是模型，而非文化

    LokoKotha: Model, Not Culture, Shapes LLM-Generated Folk Narratives for Twelve Bangladeshi Communities

    [https://arxiv.org/abs/2612.20122](https://arxiv.org/abs/2612.20122)

    该研究通过构建包含599个LLM生成孟加拉语民间故事的LokoKotha语料库，发现模型身份（而非目标社群文化）主导了生成叙事的内容，其解释的评分方差是社群因素的24倍，证明当前大语言模型会将不同文化扁平化为同质化故事。

    

    当一个大语言模型为特定社群撰写民间故事时，究竟是社群塑造了故事，还是模型塑造了故事？我们检验了一个假设：当前的模型会将文化扁平化，每个模型都写出自己风格的故事，然后简单地贴上社群名称，而不是呈现出独特的文化世界。我们提出了LokoKotha，这是一个完全交叉设计的语料库，包含由五个LLM为十二个孟加拉国社群和十种故事类型生成的599个孟加拉语民间故事。四位标注者（其中两位是民俗学教授）对每个故事在四个维度上进行了评分（共9,584次评判，Krippendorff's α = 0.81-0.87）。表现最好的模型平均得分仅为5分制中的2.79分。模型身份解释的评分方差是目标社群的24倍，且没有任何社群持续地比其他社群更难表现。文化间的差异主要体现在词汇层面，与评判的文化真实性无关；其故事最容易被正确归属于相应社群的模型在五个模型中仅排名第四。

    arXiv:2612.20122v1 Announce Type: new  Abstract: When a large language model writes a folk tale for a particular community, does the community shape the story, or does the model? We test the hypothesis that current models flatten culture, each writing its own kind of story and attaching community names to it rather than rendering distinct cultural worlds. We introduce LokoKotha, a fully crossed corpus of 599 Bangla folk stories generated by five LLMs for twelve Bangladeshi communities and ten story types. Four annotators, two of them professors of folklore, rated every story on four dimensions (9,584 judgments, Krippendorff's $\alpha$ = 0.81-0.87). The best model averages 2.79 of 5. Model identity explains 24$\times$ more rating variance than the target community, and no community is consistently harder than another. Cultural differentiation is largely lexical and unrelated to judged authenticity; the model whose stories are easiest to attribute to their community is rated fourth of fi
    
[^140]: 问题本身即是问题：REDUCE——化归为更易表示以提升LLM推理

    The Problem Is the Problem: REDUCE to Easier Representations for LLM Reasoning

    [https://arxiv.org/abs/2612.20119](https://arxiv.org/abs/2612.20119)

    提出REDUCE流水线，让语言模型自行生成经Lean认证、答案等价的替代数学表示，在保持答案有效的前提下显著提升LLM在难题上的求解准确率（NuminaMath-LEAN上提升8.9至24.0个百分点）。

    

    数学上等价的问题对语言模型而言未必同等容易求解。已有工作表明模型对问题的措辞十分敏感。我们研究能否通过对数学本身进行重构，在保持答案有效的前提下提升求解概率。我们提出了REDUCE，一个用于生成具有经认证答案等价性的替代数学表示的流水线。给定一个可信的形式化表述，用于求解的同一个语言模型会提出结构性的重新表述，这些重新表述在Lean中得到认证，随后被渲染为自然语言，并通过自动验证和盲测式人工保真度审查进行核查。所有表示均在观察到求解结果之前被冻结。在两个数据集和四个模型上的实验显示，对于覆盖范围内、预先识别出的难题，REDUCE在NuminaMath-LEAN上将求解准确率提升了8.9至24.0个百分点，并在FormalMATH上使四个模型中的三个获得正向收益。这些结果……

    arXiv:2612.20119v1 Announce Type: new  Abstract: Mathematically equivalent problems need not be equally easy for language models to solve. Prior work demonstrates sensitivity to problem wording. We investigate whether restructuring the mathematics itself can improve solve probability while preserving valid answers. We introduce REDUCE, a pipeline for generating alternative mathematical representations with certified answer equivalence. Given a trusted formalization, the same language model used for solving proposes structural reformulations, which are certified in Lean, rendered into natural language, and checked through automated verification and blind human fidelity auditing. Representations are frozen before their solve outcomes are observed. Across two datasets and four models, REDUCE improves solve accuracy on covered, prospectively identified hard problems by 8.9 to 24.0 percentage points on NuminaMath-LEAN, with positive gains for three of four models on FormalMATH. These result
    
[^141]: DxSkill：反馈如何塑造临床智能体从经验中学习

    DxSkill: How Feedback Shapes Clinical Agents' Learning from Experience

    [https://arxiv.org/abs/2612.20113](https://arxiv.org/abs/2612.20113)

    提出了DxSkill框架，使临床智能体无需改变模型权重即可通过反思诊疗经验将经验转化为可复用技能，并证明反馈质量至关重要——来自更强模型的个性化建议可将诊断准确率提升至89.1%，而缺乏正确性反馈的盲目反思反而会使准确率从77.5%暴跌至28.2%。

    

    医生通过从患者诊疗过程和反馈中不断学习，持续改进其诊断推理能力。基于语言模型的临床智能体能否同样地将经验转化为可复用的技能，从而改进未来的诊断？我们提出了DxSkill，这是一个让智能体进行患者诊断、对每次诊疗经历进行反思并修改技能，且无需改变模型权重的框架。在MIMIC临床决策基准上，我们比较了五种反馈条件，范围涵盖仅对诊疗过程进行反思，到临床指南以及来自更强模型的个性化建议。对于Qwen学生模型而言，缺乏正确性反馈的反思会将准确率从77.5%降至28.2%，而提供正确诊断则能达到86.9%。个性化的教师建议可达到89.1%的准确率，同时相比不进行技能学习还能降低模拟临床成本。进一步的实验表明，技能的组织方式和患者的顺序都会影响学习效果。

    arXiv:2612.20113v1 Announce Type: new  Abstract: Physicians continually refine their diagnostic reasoning by learning from patient encounters and feedback. Can language-model-based clinical agents similarly turn experience into reusable skills that improve future diagnoses? We introduce DxSkill, a framework in which agents diagnose patients, reflect on each encounter, and revise skills without changing model weights. On the MIMIC Clinical Decision Making (MIMIC-CDM) benchmark, we compare five feedback conditions, ranging from reflection on the encounter alone to clinical guidelines and personalized advice from a stronger model. For the Qwen student, reflection without correctness feedback reduces accuracy from 77.5% to 28.2%, whereas providing the correct diagnosis yields 86.9%. Personalized teacher advice reaches 89.1% while lowering simulated clinical costs relative to no skill learning. Further experiments show that skill organization and patient order affect learning, while the adv
    
[^142]: Samanvaya：面向印度语言的词组分组方法

    Samanvaya: Word-Grouping for Indian Languages

    [https://arxiv.org/abs/2612.20097](https://arxiv.org/abs/2612.20097)

    本文完善了“语义内聚词分组”概念，依据句法依存、语法功能和语义统一性将正字法词元组合为符合语言学依据的跨语言比较单位，从而解决印度各语言间跨语言表示与比较不一致的问题。

    

    相同的语言和语义内容在印度各语言中可能呈现非常不同的表层形式，尤其是在孤立语、屈折语和黏着语之间。在一种语言中用一个空格分隔的单词所表达的单位，在另一种语言中可能由多个单词表示，这导致跨语言表示和比较的不一致。以往关于分词器不公平性的研究大多只是测量词元数量上的差异。我们认为，公平的比较需要一个更具语言学依据的单位。基于Samanvaya语际框架，我们完善了“语义内聚词分组”这一概念，即依据句法依存关系、语法功能和语义统一性，而非表层相邻性，将作为一个语言单元共同发挥作用的正字法词元连接在一起。我们提出了一个经过完善并附有详细规则和示例的词组分类体系，以及一个基于语言学依据的印度语言词分组提示框架……

    arXiv:2612.20097v1 Announce Type: new  Abstract: The same linguistic and semantic content can take very different surface forms across Indian languages, especially between isolating, fusional and agglutinative languages. A unit expressed as one space-separated word in one language may span several words in another, which makes cross-lingual representation and comparison inconsistent. Prior work on tokenizer unfairness has largely measured token-count disparities. We argue that fair comparison requires a more linguistically grounded unit. Building on the Samanvaya interlingua framework, we refine the concept of semantically cohesive word grouping, in which orthographic tokens that function together as a single linguistic unit are joined on the basis of syntactic dependency, grammatical function and semantic unity rather than surface adjacency. We present a refined word-group categorisation with detailed rules and examples, a linguistically grounded prompting framework for Indic word gro
    
[^143]: 让请求读取记忆：面向隐式记忆检索的低成本联合计算

    Let the Request Read the Memory: Affordable Joint Computation for Implicit Memory Retrieval

    [https://arxiv.org/abs/2612.20088](https://arxiv.org/abs/2612.20088)

    该论文提出了ImpliMem隐式记忆检索基准与ImpliRead方法，让请求以列表读取加联合读取两次轻量操作来查阅预先写好的逐层KV记忆状态，从而以低成本实现能捕捉隐含关联的联合记忆检索。

    

    LLM助手在每次回复时会从不断增长的对话历史中检索几行内容，但一个请求所需的记忆往往是通过隐含含义而非共享内容相关联的，因此按相似度排序的检索器会漏掉它。在数据方面，当前的基准测试将LLM撰写的线索插入人类对话中，因此仅凭风格就能找到线索，而无需阅读请求本身。在方法方面，将请求与每条记忆分别编码的检索器无法捕捉只有将两者放在一起阅读时才显现的关联，而重排序器则需要对每条记忆运行一次完整的LLM计算。我们构建了ImpliMem，这是一个包含9.4K条合成请求的数据集，其中的记忆共享同一种风格，困难负例为同类事实，因此所需的记忆只能通过请求本身才能找到。我们还提出了ImpliRead，它将每条记忆一次性写为冻结LLM的逐层KV状态，并让请求对它们进行两次读取：列表式读取在一次遍历中筛选大量记忆，而联合（读取）……

    arXiv:2612.20088v1 Announce Type: new  Abstract: LLM assistants retrieve a few lines from a growing conversation history for each reply, but the memory a request needs is often relevant through an implication rather than through shared content, so retrievers that rank by similarity miss it. On the data side, current benchmarks insert LLM-written cues into human chat, so a cue can be found by its style without reading the request. On the method side, retrievers that encode the request and each memory apart miss links that appear only when both are read together, while rerankers run a full LLM pass per memory. We build ImpliMem, 9.4K synthetic requests whose memories share one style and whose hard negatives are facts of the same kind, so the needed memory can only be found through the request. We also propose ImpliRead, which writes each memory once as the per-layer KV states of a frozen LLM and lets the request read them twice: a list read screens many memories in one pass, and a joint 
    
[^144]: HighSchoolBench：你的多模态大语言模型比高中生更聪明吗？

    HighSchoolBench: Is Your Multimodal LLM Smarter Than a High Schooler?

    [https://arxiv.org/abs/2612.20086](https://arxiv.org/abs/2612.20086)

    提出了包含9,856道来自真实高中评估与竞赛、覆盖11个学科并完整保留图表公式等多模态内容的基准HighSchoolBench，评估发现推理模型虽在选择题上领先，但开放式和基于图像的题目仍是当前模型的难点。

    

    我们推出了HighSchoolBench，这是一个多模态基准数据集，包含9,856道来自24套9至12年级评估与竞赛的真实选择题和开放式题目，覆盖11个学科。该基准保留了题目所需的阅读文章、公式、示意图、图表、地图和表格；其中30.0%为开放式题目，26.7%需要图像。我们构建了一个可复用的处理流水线，结合光学字符识别、针对特定来源的预处理、基于大语言模型的信息提取以及人工校验。我们在零样本和少样本设置下评估了22个指令微调与推理型语言模型及视觉语言模型。结果显示，推理模型在选择题上表现领先，但开放式题目、基于图像的题目以及解答过程类任务仍然困难，且少样本带来的提升并不一致。

    arXiv:2612.20086v1 Announce Type: new  Abstract: We introduce HighSchoolBench, a multimodal benchmark of 9,856 authentic multiple-choice and open-ended questions from 24 Grades 9--12 assessments and competitions across 11 subjects. It preserves required passages, equations, diagrams, charts, maps, and tables; 30.0\% are open-ended and 26.7\% require images. A reusable pipeline combines optical character recognition, source-specific preprocessing, large language model-based information extraction, and human validation. We evaluate 22 instruction-tuned and reasoning language and vision-language models in zero- and few-shot settings. Reasoning models lead on multiple-choice questions, but open-ended, image-based, and worked-solution tasks remain difficult, with inconsistent few-shot gains.
    
[^145]: 利用专家混合方法与矩阵分解提升RT-DETR的效率

    Enhancing RT-DETR Efficiency with Mixture of Experts Approach and Matrix Decomposition

    [https://arxiv.org/abs/2612.20065](https://arxiv.org/abs/2612.20065)

    通过将专家混合与矩阵分解技术引入RT-DETR的编码器阶段，在平均精度仅下降0.4%的情况下，将编码器的计算量（FLOPs）降低了50%，显著提升了模型效率。

    

    在实时目标检测领域，卷积神经网络（CNN）长期以来一直占据主导地位。然而，最近出现的RT-DETR——一种基于Transformer的目标检测模型——通过解决YOLO中非极大值抑制（NMS）所带来的局限性，成为基于CNN的YOLO系列的有力竞争者。尽管潜力巨大，RT-DETR仍需要进行大量的运行时优化（例如转换到TensorRT环境）才能实现具有竞争力的处理速度。此外，RT-DETR的缩放策略仅专注于解码器阶段内部的调整。在本文中，我们提出了一种新颖的改进方法，将专家混合与矩阵分解技术集成到RT-DETR的编码器阶段。这种增强的编码器在保持精度的同时显著降低了计算复杂度。对于640x640的输入尺寸，我们的模型将编码器的FLOPs减少了50%，而平均精度仅出现0.4%的微小下降。

    arXiv:2612.20065v1 Announce Type: cross  Abstract: In real-time object detection, convolutional neural networks (CNNs) have traditionally dominated the field. Recently, however, RT-DETR - a transformer-based object detection model - has emerged as a competitor to the CNN-based YOLO series by tackling limitations introduced by non-maximum suppression (NMS) in YOLO. Despite its strong potential, RT-DETR requires extensive runtime optimizations, such as conversion to a TensorRT environment, to achieve competitive processing speeds. Additionally, RT-DETR's scaling approach focuses solely on adjustments within the decoder stage. In this paper, we propose a novel enhancement by integrating Mixture of Experts (MoE) and matrix decomposition techniques into RT-DETR's encoder stage. This enhanced encoder significantly reduces computational complexity while preserving accuracy. Our model achieves a 50% reduction in FLOPs of encoder for a 640x640 input size, with only a minimal 0.4% drop in averag
    
[^146]: 面向数据科学智能体的智能体式持续预训练

    Agentic Continual Pre-training for Data Science Agents

    [https://arxiv.org/abs/2612.20062](https://arxiv.org/abs/2612.20062)

    提出智能体持续预训练方法，通过在训练后阶段之前让模型学习从分析代码生成的能力卡片及工具交互轨迹中的数据分析知识，显著提升数据科学智能体的性能。

    

    大语言模型（LLM）越来越多地被用作数据科学智能体，通过分析复杂数据集来执行任务。数据科学智能体将分析过程与数据的含义和结构相联系，并根据执行反馈修改分析结果，通常通过监督微调（SFT）和强化学习（RL）进行开发。本文提出了智能体持续预训练，在训练后阶段之前对模型进行数据分析任务的训练。我们首先从分析代码及其输入数据中生成能力卡片，并在相同数据上运行从卡片中筛选出的问题，以收集工具交互轨迹。我们将 Agentic CPT 应用于 Qwen3.5-4B 和 Qwen3.5-9B 模型。在 DABStep 和 CoDA-Bench 上的评估显示，相对于未使用 CPT 训练的对应模型取得了有效提升，表明数据科学智能体能从学习分析知识和工具交互能力中显著受益（原文在此处截断）。

    arXiv:2612.20062v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used as data-science agents that perform tasks by analyzing complex datasets. Data-science agents connect analysis procedures to the meaning and structure of the data and revise their analyses in response to execution feedback, and are typically developed through supervised fine-tuning (SFT) and reinforcement learning (RL). In this paper, we introduce Agentic Continual Pre-training (Agentic CPT) to train models on data analysis tasks before post-training. We first generate capability cards from analysis code and its input data, and run selected questions from the cards on the same data to collect tool-interaction trajectories. We apply Agentic CPT to Qwen3.5-4B and Qwen3.5-9B. Evaluation on DABStep and CoDA-Bench shows effective improvements over the corresponding models trained without CPT, indicating that data-science agents significantly benefit from learning analysis knowledge and tool in
    
[^147]: SIMBig 2026 南美洲原住民语言自动语音识别与语言资源共享任务的研究结果

    Findings of the SIMBig 2026 Shared Task on Automatic Speech Recognition and Language Resources for Indigenous Languages of South America

    [https://arxiv.org/abs/2612.20019](https://arxiv.org/abs/2612.20019)

    SIMBig 2026 共享任务表明，最佳盖丘亚语语音识别系统通过适配已在普诺盖丘亚语上预训练的大型多语言模型并从多个候选转录中择优，取得了11.9%的词错误率，同时最佳教育资源通过将每个单词与真实录音对齐，帮助学习者听辨每一个词和后缀。

    

    本文介绍了 SIMBig 2026 共享任务的结果。任务1要求对普诺盖丘亚语进行自动语音识别（ASR），使用 Mozilla Common Voice 数据进行训练，并在一个新录制、独立收集的测试集（包含朗读语音和自发语音）上进行评估。任务2邀请为任何尚无语音识别系统的南美洲原住民语言开发 ASR，任务3则征集教育和识字类资源。共有来自14个国家的35个团队注册参赛。其中10个团队提交了12个任务1系统，1个团队提交了针对马普切语的任务2系统，8个团队提交了任务3资源。表现最佳的任务1系统对已在普诺盖丘亚语数据上训练过的大型多语言模型进行适配，并从多个候选转录结果中进行选择（词错误率为11.9%）。最佳任务3资源 Wasi-y-kuna-pi 是一种形态学阅读器，它将普诺盖丘亚语的每个单词与 Common Voice 录音对齐，使学习者能够听到每个单词和后缀的发音。

    arXiv:2612.20019v1 Announce Type: new  Abstract: This paper presents the findings of the SIMBig 2026 Shared Task. Task 1 asked for ASR of Puno Quechua, trained on Mozilla Common Voice data and evaluated on a new, separately recorded test set of scripted and spontaneous speech. Task 2 invited ASR for any Indigenous language of South America without one, and Task 3 asked for educational and literacy resources. Thirty-five teams from 14 countries registered. Ten teams submitted 12 Task 1 systems, one team a Task 2 system for Mapuzugun, and eight teams a Task 3 resource. The best Task 1 systems adapt a large multilingual model already trained on Puno Quechua and select among many candidate transcriptions (word error rate 11.9\%). The best Task 3 resource, Wasi-y-kuna-pi, is a morphology reader that aligns each Puno Quechua word to Common Voice recordings, so that learners can hear every word and suffix.
    
[^148]: 关注手语：面向低资源柬埔寨手语识别的多语言迁移学习

    Attention to Sign: Multilingual Transfer Learning for Low-Resource Khmer Sign Language Recognition

    [https://arxiv.org/abs/2612.20018](https://arxiv.org/abs/2612.20018)

    该论文提出了一种结合可见性感知解剖结构图卷积网络与Transformer编码器的柬埔寨手语识别系统，并通过先在六种高资源手语上预训练、再在柬埔寨手语上端到端微调的两阶段跨语言迁移策略，有效解决了低资源手语的数据稀缺问题。

    

    柬埔寨手语是柬埔寨聋人社群日常使用的手语，但迄今为止几乎完全没有自动识别技术的支持。我们机构此前的研究发现，在数据有限的情况下，MediaPipe关键点比原始RGB帧具有更好的泛化能力。在此基础上，我们提出了一种柬埔寨手语孤立词识别系统，该系统将解剖学结构化、具有可见性感知的图卷积网络（GCN）与时间Transformer编码器及CLS标记相结合。与通用的骨架GCN不同，我们的空间编码器在消息传递中直接排除缺失的关键点，而非用零值填充，并且仅在没有可用信号时才对帧进行掩码处理，因此单手手语绝不会因缺失信息而被丢弃。为解决柬埔寨手语数据稀缺的问题，我们采用两阶段跨语言策略：先在六种高资源手语上以每种语言独立的分类头对共享编码器进行预训练，然后添加新的柬埔寨语分类头，在柬埔寨手语上进行端到端（而非冻结）的微调，该方法参考了现有证据……

    arXiv:2612.20018v1 Announce Type: cross  Abstract: Khmer Sign Language (KSL) is used daily by Cambodia's Deaf community, yet remains almost entirely unsupported by automatic recognition. Prior work from our institution found that MediaPipe keypoints generalize better than raw RGB frames under limited data. Building on this, we present a KSL isolated sign recognition system coupling an anatomically structured, visibility-aware Graph Convolutional Network (GCN) with a temporal Transformer encoder and a CLS token. Unlike a generic skeleton GCN, our spatial encoder excludes absent landmarks from message passing rather than zero-filling them, and masks a frame only when it carries no usable signal, so one-handed signs are never discarded. To address KSL's data scarcity, we adopt a two-stage cross-lingual strategy: a shared encoder is pretrained with per-language heads on six high-resource sign languages, then fine-tuned end-to-end, not frozen, on KSL with a new Khmer head, informed by evide
    
[^149]: 从一堂课到每个孩子：基于约束的大语言模型特殊教育材料适配

    From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials

    [https://arxiv.org/abs/2612.20010](https://arxiv.org/abs/2612.20010)

    提出了一个基于约束的框架，通过将IEP学生档案编译为机器可校验的约束条件，结合基于评分标准的修订循环和确定性验证器，使大语言模型能够可靠地生成并迭代修订符合合规要求的特殊教育材料，同时避免修订过程中引入新的违规。

    

    每个孩子都应该享有能够让他们学习、参与并茁壮成长的教育；对于残障学生而言，个性化不是一种可选的偏好，而是根本性的必需。虽然个别化教育计划（IEP）记录了每个学生的需求，但为每一节课手工准备合规材料所需的时间和精力超出了教师所能承受的范围。尽管大语言模型（LLM）可以减轻这一负担，但简单的基于提示词的交互往往无法满足有据可查的合规要求。此外，反复提示会引入回归风险，即后续的修订会产生前一稿中并不存在的新违规问题。为应对这些挑战，我们提出了一个基于约束的框架，其中包含一个从学生档案到约束条件的编译器、一个以评分标准为依据的修订循环，以及一个确定性验证器。该编译器将学生档案转换为可由机器校验的约束……

    arXiv:2612.20010v1 Announce Type: new  Abstract: Every child deserves an education that enables them to learn, participate, and thrive; for students with disabilities in particular, personalization is not an optional preference but a fundamental necessity. While an Individualized Education Program (IEP) records each student's needs, manually preparing compliant materials for every lesson exceeds teachers' available time and effort. Although Large Language Models (LLMs) could reduce this workload, simple prompt-based interactions often fail to meet documented compliance requirements. Furthermore, repeated prompting introduces a regression risk, in which subsequent revisions create new violations that were absent from the preceding draft.   To address these challenges, we propose a constraint-grounded framework comprising a profile-to-constraint compiler, a rubric-grounded revision loop, and a deterministic verifier. The compiler translates student profiles into machine-checkable constra
    
[^150]: CoVer：基于结构化编辑的协同验证方法用于方面情感三元组抽取

    CoVer: Collaborative Verification with Structured Editing for Aspect Sentiment Triplet Extraction

    [https://arxiv.org/abs/2612.20008](https://arxiv.org/abs/2612.20008)

    提出CoVer协同验证框架，通过诊断验证器与多角色生成器的协作以及结构化编辑，实现部分正确预测的细粒度错误定位与修复，从而改进方面情感三元组抽取。

    

    方面情感三元组抽取旨在抽取由方面词、观点词和情感极性组成的结构化三元组。现有的ASTE方法通常将每个预测的三元组视为一个不可分割的候选，对其只做接受、拒绝或重新排序的处理。然而，预测错误往往表现出部分正确性，即一个有缺陷的候选可能包含正确的元素，但作为完整的三元组却是失败的。这种候选级别的决策可以过滤掉缺乏支持的预测，但对于定位有缺陷候选中的错误，或评估其进一步改进的潜力，所能提供的指导十分有限。为了解决这种粒度不匹配的问题，我们提出了CoVer，一个面向ASTE改进的、带有结构化编辑的协同验证框架。CoVer协调一个诊断验证器与一个多角色生成器协同工作。验证器为生成的候选预测三元组级别的支持和元素级别的状态，并通过一个基于规则的路由器

    arXiv:2612.20008v1 Announce Type: cross  Abstract: Aspect Sentiment Triplet Extraction (ASTE) aims to extract structured triplets comprising aspect terms, opinion terms, and sentiment polarities. Existing ASTE methods often treat each predicted triplet as an indivisible candidate to be accepted, rejected, or reranked. However, prediction errors often exhibit partial correctness, where a flawed candidate may contain correct elements while failing as a complete triplet. Such candidate-level decisions can filter unsupported predictions, but they provide limited guidance for localizing errors in flawed candidates or assessing their potential for further refinement. To address this granularity mismatch, we propose CoVer, a collaborative verification framework with structured editing for ASTE refinement. CoVer coordinates a diagnostic verifier with a multi-role generator. The verifier predicts triplet-level support and element-level statuses for generated candidates, and a rule-based router 
    
[^151]: CG-DIS：面向消费级笔记本电脑上高能效大语言模型的置信度门控动态推理

    CG-DIS: Confidence-Gated Dynamic Inference for Energy-Efficient Large Language Models on Consumer Laptops

    [https://arxiv.org/abs/2612.19911](https://arxiv.org/abs/2612.19911)

    CG-DIS通过让小模型先作答、仅在其答案置信度低于校准门限时才升级到大模型，在无需路由器模型和额外内存的情况下，大幅降低了消费级笔记本电脑上大语言模型推理的能耗。

    

    消费级笔记本电脑如今已能在一块GPU上同时驻留一个小型和一个大型语言模型，但用大模型回答每一个请求会多消耗4.6倍的能量。根据提示词选择模型的路由器几乎无济于事：在五个基准测试中，它们相比随机路由的提升不到0.6分，因为对于同一家族的两个模型，提示词几乎无法表明需要哪个模型。我们提出CG-DIS，一种置信度门控动态推理系统，它让小模型先作答，仅当其自身答案的概率低于校准的门限时才升级到大模型，无需路由器模型，也无需额外内存。我们证明在固定的升级预算下，只有门控信号的排序才重要，提出了一个基于两次测量的能耗模型，可将实测节能效果预测到1个点以内，并用带迟滞机制的电池和热感知控制器取代脆弱的温度阈值。在一项针对RTX 5060笔记本电脑的前瞻性测试中……（摘要在此处被截断）

    arXiv:2612.19911v1 Announce Type: cross  Abstract: Consumer laptops can now keep a small and a large language model resident on one GPU, but answering every request with the large model costs 4.6 times more energy. Routers that pick the model from the prompt barely help: across five benchmarks they gain less than 0.6 points over random routing, because for two models of the same family the prompt says little about which model is needed. We present CG-DIS, a confidence-gated dynamic inference system that lets the small model answer first and escalates only when its probability for its own answer falls below a calibrated gate, with no router model and no extra memory. We prove that at a fixed escalation budget only the ranking of the gate signal matters, give a two-measurement energy model that predicts the measured saving to within one point, and replace brittle temperature thresholds with a battery- and thermal-aware controller with hysteresis. In a prospective test on an RTX 5060 lapt
    
[^152]: 重新缩放消除了NVFP4下训练模型的大部分舍入损失优势

    Rescaling Removes Most of the Rounded-Loss Advantage of Training Under NVFP4

    [https://arxiv.org/abs/2612.19886](https://arxiv.org/abs/2612.19886)

    研究表明，在NVIDIA的NVFP4格式下，按格式训练的模型大部分舍入损失优势来自模型的存储方式而非预测质量，只需通过SmoothQuant式的重新缩放即可让事后舍入的模型获得相当的服务损失。

    

    要以块缩放格式（即一组数字共享同一个缩放因子）部署服务的语言模型，可以采用更宽的格式进行训练——即每个数字用其自身的指数进行缩放、训练后再舍入——也可以在正向传播中直接包含舍入进行训练；通常认为第二条路线在舍入后能给出更低的损失（即服务损失），因为模型学习到了一个能容忍舍入的函数。我们证明，对于NVIDIA的NVFP4格式，按格式训练的模型的大部分优势在于模型的存储方式，而非其预测结果。在舍入之前，当一个隐藏坐标的缩放因子从写入它的层移动到读取它的层时，Transformer会做出相同的预测。这样一种重新缩放——通过SmoothQuant式的平衡规则为一对相匹配模型中的两个模型分别设置——降低了事后舍入模型（其缩放因子对块格式而言是不平衡的）的服务损失，同时提高了按格式训练的模型的服务损失。

    arXiv:2612.19886v1 Announce Type: cross  Abstract: A language model to be served in a block-scaled format, in which a block of numbers shares one scale, can be trained in a wider format that scales each number by its own exponent and rounded afterwards, or trained with the rounding in its forward pass; the second route is expected to give the lower loss after rounding, the served loss, because the model learns a function that tolerates the rounding. We show that for NVIDIA's NVFP4 most of the format-trained model's advantage lies in how the model is stored, not in the predictions it makes. Before rounding, a transformer makes the same predictions when the scale of a hidden coordinate moves between the layer that writes it and the layer that reads it. One such rescaling, set by a SmoothQuant-style balancing rule for both models of a matched pair, lowers the served loss of the model rounded afterwards, whose scales are unbalanced for the block format, and raises that of the format-traine
    
[^153]: ARD-Review：生成准确、合理且多样化的AI同行评审

    ARD-Review: Generating Accurate, Reasonable, and Diverse AI Peer Reviews

    [https://arxiv.org/abs/2612.19869](https://arxiv.org/abs/2612.19869)

    提出了ARD-Review分角色评审流水线（结合严厉批评者、对抗性GUNI过滤和基于检索的评分校准）以及ARD-Bench评估基准，有效减少AI评审中笼统、不适用、吹毛求疵和无效的反馈，并使评分与人类评审高度一致。

    

    当前的AI评审系统往往生成笼统、不适用、吹毛求疵且无效（GUNI）的反馈，这种失败模式不仅可能导致评审同质化，还可能通过防御性写作使论文本身趋于同质化。许多此类方法在评估论文时也不依赖已有的人工评审，因此其评分可能与人类评分不一致。我们提出了ARD-Review，这是一种分角色流水线，结合了高召回率的严厉批评者、激进过滤GUNI内容的对抗性合并器，以及将评分锚定到经人工评审的参考论文的基于检索的校准步骤。我们还引入了一个新的评估套件ARD-Bench，用于量化AI生成评审中的GUNI倾向。在ARD-Bench上，我们的方法在非商业评审系统中取得了最佳的评分相关性。基于DeepSeek的ARD-Review是唯一在相关性指标上显著优于人类一对一基线的非商业方法。

    arXiv:2612.19869v1 Announce Type: new  Abstract: Current AI review systems tend to generate generic, unsuited, nitpicky, and invalid (GUNI) feedback, and this failure mode risks homogenizing not only reviews but, through defensive writing, the papers themselves. Many of these approaches also evaluate the paper without relying on previous human reviews, so their scores may not match human ratings. We propose ARD-Review, a split-role pipeline that combines a high-recall harsh critic, an adversarial merger that aggressively filters GUNI content, and a retrieval-based calibration step that anchors scores to human-reviewed reference papers. We also introduce a new evaluation suite, ARD-Bench, to quantify the GUNI tendency in AI-generated reviews. On ARD-Bench, our method achieves the best scoring correlation among non-commercial review systems. The DeepSeek-based ARD-Review is the only non-commercial method that significantly outperforms the human one-vs-one baseline on both correlation met
    
[^154]: APEX：面向大语言模型推理的自适应平衡离策略引导与在策略探索框架

    APEX: Adaptively Balancing Off-Policy Guidance and On-Policy Exploration for LLM Reasoning

    [https://arxiv.org/abs/2612.19853](https://arxiv.org/abs/2612.19853)

    APEX通过基于困惑度的Student's t检验诊断模型失败原因是采样随机性还是知识缺失，从而自适应地平衡离策略SFT专家引导与在策略GRPO强化学习探索，解决了大语言模型推理训练中的分布偏移与优化不稳定问题。

    

    在大语言模型的后训练阶段，监督微调（SFT）能够提供专家指导，但容易导致过拟合；而强化学习（RL）虽能实现探索，却常常面临冷启动和稀疏奖励问题。尽管将SFT与RL相结合是直观的做法，但简单地将离策略专家数据混入在策略强化学习中，会引发分布偏移并导致优化过程不稳定。我们提出了APEX框架，该框架通过认知状态感知机制来协调离策略引导与在策略探索。具体而言，APEX利用基于困惑度的Student's t检验，将在策略生成的序列级困惑度分布与候选离线数据的分布进行比较，以此诊断模型失败究竟是源于采样随机性还是知识缺失。基于这一诊断结果，APEX能够自适应地对GRPO优化进行门控，并动态调节SFT监督的强度。该框架优先选择离线样本（原文此处截断）……

    arXiv:2612.19853v1 Announce Type: new  Abstract: In post-training large language models (LLMs), supervised fine-tuning (SFT) provides expert guidance but can overfit, while reinforcement learning (RL) enables exploration but often suffers from cold-start and sparse-reward issues. Although combining SFT with RL is intuitive, naively mixing off-policy expert data into on-policy RL can induce distribution shift and destabilize optimization. We propose APEX, a framework that harmonizes off-policy guidance and on-policy exploration via a Cognitive State Awareness mechanism. Specifically, APEX leverages a perplexity-based Student's $t$-test to compare the sequence-level perplexity distributions of on-policy generations against candidate offline data. This comparison diagnoses whether failures reflect sampling stochasticity or missing knowledge. Guided by this diagnosis, APEX adaptively gates GRPO optimization and modulates SFT supervision. The framework preferentially selects offline samples
    
[^155]: DSparse：一种采用块共享稀疏注意力的块扩散草稿器

    DSparse: A Block Diffusion Drafter with Block-Shared Sparse Attention

    [https://arxiv.org/abs/2612.19852](https://arxiv.org/abs/2612.19852)

    DSparse提出一种块共享稀疏注意力的块扩散草稿器，通过索引器利用预测位置的注意力权重为整个草稿块动态选出一组共享的历史块，并在位置间复用键值，从而在保持与完整注意力相当的连续预测准确率的同时，大幅降低了草稿生成时的历史读取开销。

    

    块扩散草稿器可以并行提出多个词元，但随着上下文的增长，每次草稿生成时读取完整历史信息变得代价高昂。动态稀疏注意力可以减少这些读取，然而为每个草稿位置独立检索历史会重复搜索，并限制了位置之间的键值复用。我们发现，各个草稿位置可以共享一组动态选择的历史词元，并做出与完整注意力几乎同样多的连续正确预测。我们提出了DSparse，一种具有块共享稀疏注意力的块扩散草稿器。对于每一层和每个键值头，我们训练一个索引器，利用草稿块预测位置的注意力权重，为整个草稿块选择一组历史块。在推理时，索引器利用本轮开始时即可获得的特征跨层批量进行检索，注意力核心在位置之间复用所选的键和值。

    arXiv:2612.19852v1 Announce Type: new  Abstract: Block diffusion drafters propose several tokens in parallel, but reading the full history on every draft pass becomes expensive as the context grows. Dynamic sparse attention can reduce these reads, yet retrieving history independently for each draft position repeats the search and limits key-value reuse across positions. We find that draft positions can share a dynamically selected set of history tokens and make nearly as many consecutive correct predictions as with full attention. We introduce DSparse, a block diffusion drafter with block-shared sparse attention. For each layer and key-value head, we train an indexer to select one set of history blocks for the entire draft block using the attention weights of its prediction positions. At inference time, the indexer uses features available at the start of the round to batch retrieval across layers, and the attention kernel reuses the selected keys and values across positions. Across thr
    
[^156]: 相似但未断言：RELEVER，一个关系证据检索基准

    Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval

    [https://arxiv.org/abs/2612.19826](https://arxiv.org/abs/2612.19826)

    本文提出大规模关系证据检索基准RELEVER，要求系统识别明确断言实体间关系事实的段落而非仅表面相似的内容，评估发现现有最佳检索器性能也严重受限（Precision@R仅0.245），且通用检索排行榜无法预测该任务表现。

    

    高风险应用需要为特定关系事实检索文本证据，而非宽泛的主题相似性。然而，标准检索基准关注一般语义相关性，掩盖了稠密模型无法过滤掉表面相似干扰项的问题。为弥补这一空白，我们提出了RELEVER，一个大规模形式化关系证据检索的基准。系统不能依赖宽泛的语义匹配，而必须识别明确断言实体间目标关系事实的段落。RELEVER涵盖1,100个查询，跨越108万个英文维基百科段落，产生了超过224万个由经过人工验证的LLM裁判标注的查询-段落对。对18个有竞争力的检索器和10个重排序器的评估揭示了严重的性能瓶颈：表现最佳的检索器ColBERTv2的Precision@R仅为0.245，且通用检索排行榜无法预测该任务的性能表现。

    arXiv:2612.19826v1 Announce Type: new  Abstract: High-stakes applications demand retrieving textual evidence for specific relational facts rather than broad topical similarity. However, standard retrieval benchmarks focus on general semantic relevance, masking dense models' inability to filter out superficially similar distractors. To address this gap, we introduce RELEVER, a benchmark formalizing RELation EVidence Retrieval at scale. Instead of relying on broad semantic matching, systems must identify passages that explicitly assert a targeted relational fact between entities. RELEVER spans 1,100 queries over 1.08M English Wikipedia paragraphs, producing over 2.24M query-passage pairs annotated by a human-validated LLM judge. Evaluating 18 competitive retrievers and 10 rerankers reveals a severe performance ceiling, where the top retriever, ColBERTv2, achieves a Precision@R of only 0.245, while general retrieval leaderboards fail to predict task performance. Ultimately, RELEVER expose
    
[^157]: 追踪不断演变的需求：在客服对话中发现并命名动态意图

    Tracking Evolving Needs: Discovering and Naming Dynamic Intents in Customer Service Dialogues

    [https://arxiv.org/abs/2612.19824](https://arxiv.org/abs/2612.19824)

    该论文提出了一种将对比学习与冻结大语言模型嵌入相结合的新意图发现框架，通过模块化流水线设计以及自动意图命名与命名评估机制，提升了客服对话中未知意图发现的判别性、可解释性和实际部署价值。

    

    开放世界的对话系统必须处理含有未知意图的话语，这使得新意图发现（NID）成为一项至关重要的任务。我们提出了一种新颖的新意图发现框架，该框架将对比学习与冻结的大语言模型（LLM）嵌入相结合，在保留预训练泛化能力的同时产生具有判别性的表示。该模块化流水线明确地将嵌入生成、表示学习和聚类分离开来，从而能够灵活地采用未来LLM或聚类技术方面的进展。为了增强实际应用中的可解释性，我们引入了一种自动命名机制，为发现的意图分配人类可读的标签，这是实际部署中一个至关重要却常被忽视的组成部分。此外，我们提出了一种基于命名的评估方法，量化系统生成的意图名称与人工标注的意图名称之间的一致性，直接反映发现结果的语义质量。在……上的实验（原文摘要在此处截断）

    arXiv:2612.19824v1 Announce Type: new  Abstract: Open-world dialogue systems must handle utterances with unseen intents, making new intent discovery (NID) an essential task. We propose a novel NID framework that integrates contrastive learning with frozen large language model (LLM) embeddings to produce discriminative representations while preserving pretrained generalization. The modular pipeline explicitly separates embedding generation, representation learning, and clustering, allowing flexible adoption of future advances in LLMs or clustering techniques. To enhance interpretability in practice, we introduce an automatic naming mechanism that assigns human-readable labels to discovered intents, a crucial yet often overlooked component for real-world deployment. In addition, we present a naming-based evaluation method that quantifies the alignment between system-generated and human-annotated intent names, directly reflecting the semantic quality of discovery results. Experiments on b
    
[^158]: 大语言模型中的近似命中上下文污染与语言非对称证据仲裁

    Near-Miss Context Contamination and Language-Asymmetric Evidence Arbitration in LLMs

    [https://arxiv.org/abs/2612.19806](https://arxiv.org/abs/2612.19806)

    本文揭示了大语言模型在检索增强生成中的两类生成器端失败：真实但无关的“近似命中”上下文会在无直接矛盾时引发干扰项采纳，而当英语与当地语言证据冲突时，模型的语言偏好依赖于其所属模型家族。

    

    检索增强生成假设语言模型能够利用相关上下文，同时拒绝语义相关但不具证据性的上下文。此外，多语言检索还引入了第二个假设：当证据以不同语言出现时，模型会根据事实内容而非语言线索进行仲裁。我们将这两个假设作为生成器端的失败加以测试，以理解模型如何跨语言绑定、比较和信任证据。我们首先研究“近似命中污染”，即添加关于邻近实体的、真实且关系匹配的上下文，但该上下文并不能回答目标问题。在Mintaka和PopQA数据集上，这种上下文在任何直接矛盾被引入之前就会提高干扰项的采纳率，且该效应在所有被测模型和语言中均持续存在。随后，我们研究语言证据仲裁，即英语证据与当地语言证据相冲突的情形。我们发现语言偏好依赖于模型家族。GPT-5.4-mini（摘要在此处被截断）

    arXiv:2612.19806v1 Announce Type: new  Abstract: Retrieval-augmented generation assumes that language models can use relevant context while rejecting semantically related but non-evidential context. Further, multilingual retrieval adds a second assumption that when evidence appears in different languages, models arbitrate by factual content instead of language cues. We test both these assumptions as generator-side failures to understand how models bind, compare, and trust evidence across languages. We first study near-miss contamination where we add true, relation-matched context about a nearby entity that does not answer the target question. Across Mintaka and PopQA, this context raises distractor adoption before any direct contradiction is introduced, and the effect persists across every tested model and language.   We then study language evidence arbitration where English and local-language evidence disagree. We find that language preference is model-family dependent. GPT-5.4-mini l
    
[^159]: Kerf：推理模型中早停与轨迹特定停止时机的配对评估

    Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models

    [https://arxiv.org/abs/2612.19764](https://arxiv.org/abs/2612.19764)

    该论文提出 Kerf 方法，通过在检测器触发时分叉解码状态并交换同一问题两条轨迹间的停止点，配对评估了推理模型中早停的效果及停止点按轨迹专属分配的必要性，发现早停能同时提升准确率并显著降低延迟，而各轨迹专属的停止点相比共享分配的收益微乎其微。

    

    Kerf 在检测器触发时分叉解码状态以测量早停的效果，然后在同一问题的两条推理轨迹之间交换各自提议的停止点，以测量停止点分配方式的影响。在 128 个留出测试题上，使用 DeepSeek-R1-Distill-Qwen-7B 进行早停将十个错误答案变为正确答案、两个正确答案变为错误答案，使正确题数从 68 提升至 76。平均策略延迟从监控续写下的 41.90 秒降至早停下的 32.74 秒（两种计时均不含快照复制开销）。在 128 个开发题上，使用每条轨迹自身的停止点时，准确率比交换分配方式低 0.78 个百分点（基于题目配对重采样的 95% 置信区间：[-3.91, 2.34]）。有一个问题需要两条轨迹分别采用不同的停止点才能正确作答。在全部 256 条记录的轨迹中，各轨迹独立选择停止点相比最优的共享分配仅多得到一个正确答案。

    arXiv:2612.19764v1 Announce Type: cross  Abstract: Kerf forks the decoding state at a detector trigger to measure the effect of early stopping, then exchanges the proposed stops between two traces of the same question to measure the effect of their assignment. On 128 held-out questions, early stopping with DeepSeek-R1-Distill-Qwen-7B turned ten wrong answers into right ones and two right answers into wrong ones, raising the correct count from 68 to 76. Mean policy latency fell from 41.90 seconds under monitored continuation to 32.74 seconds under early stopping, excluding snapshot copying from both timings. On 128 development questions, accuracy was 0.78 percentage points lower with each trace's own stop than with the swapped assignment (95% confidence interval from paired resampling of questions: [-3.91, 2.34]). One question needed different stops for both traces to answer correctly. Across 256 recorded traces, separate choices yielded one more correct answer than the best shared assi
    
[^160]: 究竟是谁的规则？在上下文学习中，共享标签会混淆来源特定的规则，而不同的标签名称则能将其分离

    Whose Rule Is It Anyway? Shared Labels Mix and Names Separate Source-Specific Rules in In-Context Learning

    [https://arxiv.org/abs/2612.19762](https://arxiv.org/abs/2612.19762)

    在上下文学习中，当提示中多个来源共享相同的标签词时，其他来源的规则会通过标签位置的注意力路径写入查询读取的状态，即使查询看不到该来源的示例，也会使预测发生0.14至1.50纳特的偏移，而让各来源使用不同的标签词即可消除这种规则混淆。

    

    提示词常常汇集来自多个来源的示例，例如多位对相同标签应用不同规则的标注者；当要求模型为某一来源标注输入时，模型理应应用该来源的规则。对上下文学习的机制性解释将任务信息定位在示例的标签位置上，这意味着让查询只读取所请求来源的示例即可隔离出该来源的规则。我们证明事实并非如此。在提示词处理过程中，某一来源的标签位置会关注另一来源先前的答案；当两个来源共享标签词时，这一路径会将另一来源的输入-标签关联写入查询随后读取的状态中。在来自四个系列的八个模型中，即使查询无法关注到另一来源，其规则仍会使所请求来源的预测产生0.14至1.50纳特的偏移；而当来源使用不同的标签词时，这一偏移便会消失。仅修补键……

    arXiv:2612.19762v1 Announce Type: new  Abstract: Prompts often pool demonstrations from several sources, such as annotators who apply different rules with the same labels, and a model asked to label an input for one source should apply that source's rule. Mechanistic accounts of in-context learning locate task information at the label positions of demonstrations, which suggests that letting the query read only the requested source's demonstrations isolates its rule. We show that it does not. While the prompt is processed, a source's label positions attend to the earlier answers of the other source, and when the sources share label words this path writes the other source's input-label association into the states that the query later reads. In eight models from four families, the other source's rule shifts the requested source's predictions by 0.14 to 1.50 nats even when the query cannot attend to it, and the shift vanishes when the sources use separate label words. Patching only the key
    
[^161]: TutorStress：面向动态高风险学生，对LLM教师的教学能力、情感支持与职业边界进行压力测试

    TutorStress: Stress-Testing LLM Teachers' Instructional Competence, Emotional Support, and Professional Boundaries with Dynamic At-Risk Students

    [https://arxiv.org/abs/2612.19753](https://arxiv.org/abs/2612.19753)

    该论文提出TutorStress闭环基准，通过动态学生模拟环境和能力-事件评估协议，对LLM教师在学业困难与心理健康风险叠加情形下的教学能力、情感支持和职业边界维持能力进行压力测试。

    

    大型语言模型（LLM）越来越多地被用作交互式教师，为学生提供反馈、讲解和个性化辅导。评估此类系统不能仅仅停留在答案质量层面，因为教师必须根据情况调整教学、回应学生的心理困扰，并在不断演进的对话中保持职业边界。然而，当前的评估主要针对典型学习者，或以汇总的会话分数来概括多轮交互，导致以下问题尚不明确：当学业困难与心理健康风险同时出现时，LLM教师会有怎样的表现？以及在关键机会出现之后，其恰当行为能否持续保持？我们提出了TutorStress，这是一个闭环基准，由动态LLM教师评估环境和能力-事件教师评估协议组成。该环境在5个教育场景中构建了45个知识-行为学生原型，并采用由教师响应驱动的状态更新与压力（测试）机制……（摘要在此处截断）

    arXiv:2612.19753v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used as interactive teachers that provide feedback, explanations, and personalized tutoring. Evaluating such systems requires more than assessing answer quality, because teachers must adapt instruction, respond to student distress, and maintain professional boundaries across evolving dialogue. Current evaluations, however, mainly test typical learners or summarize multi-turn interaction with aggregate session scores, leaving unclear how LLM teachers behave when academic difficulty co-occurs with mental-health risk and whether appropriate behavior persists after key opportunities arise. We introduce TutorStress, a closed-loop benchmark comprising a Dynamic LLM Teacher Evaluation Environment and a Capability-Event Teacher Evaluation Protocol. The environment constructs 45 knowledge-behavior student prototypes across 5 educational scenarios and uses teacher-response-driven state updates, stress 
    
[^162]: ChemVerse：在随机世界中进行科学发现能力基准测试

    ChemVerse: Benchmarking Scientific Discovery within Random Worlds

    [https://arxiv.org/abs/2612.19752](https://arxiv.org/abs/2612.19752)

    提出ChemVerse基准，通过程序化生成含隐藏反应网络的陌生化学世界来评估AI智能体的科学发现能力，解决了传统基准因基础模型可能已记住历史发现答案而无法真实衡量发现能力的问题。

    

    基准测试科学发现异常困难：科学发现涉及超越当前知识前沿的内容，而客观评分的基准测试需要已知的真实答案。重演历史性突破并不能解决这一矛盾，因为相关发现及其影响可能已经编码在智能体的基础模型中；无法可靠地将智能体置于“发现前”的状态。我们提出了ChemVerse，这是一个在程序化生成的陌生化学世界中进行科学发现的基准测试。每个世界在共享的模拟规则下实例化了一个隐藏的反应网络、化合物属性和实验参数。受药物发现与合成的启发，智能体必须通过实验来识别并生产满足药用价值、毒性和产率约束的化合物。这需要智能体采取经过权衡的实验风险，并在长期研究中保留证据。（注：摘要原文在"The simulator retains grou"处截断，后续内容缺失。）

    arXiv:2612.19752v1 Announce Type: new  Abstract: Benchmarking scientific discovery is unusually difficult: discovery concerns knowledge beyond the current frontier, whereas objectively scored benchmarks require known ground truth. Replaying historical breakthroughs does not resolve this tension because the discoveries and their consequences may already be encoded in an agent's foundation model; an agent cannot reliably be placed back into a pre-discovery state. We introduce Chemverse, a benchmark of scientific discovery in procedurally generated, unfamiliar chemical worlds. Each world instantiates a hidden reaction network, compound properties, and experimental parameters under shared simulation rules. Inspired by drug discovery and synthesis, agents must experiment to identify and produce compounds meeting medicinal-value, toxicity, and yield constraints. Doing so requires taking calculated experimental risks and retaining evidence over a long investigation. The simulator retains grou
    
[^163]: 超越图词汇表：面向图基础模型的嵌入式令牌流

    Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models

    [https://arxiv.org/abs/2612.19690](https://arxiv.org/abs/2612.19690)

    本文提出FlowGFM框架，通过在连续嵌入空间中有条件地生成上下文感知的图令牌（令牌流），突破了有限离散图词汇表的局限，并借助自监督预训练实现无需显式令牌级监督的少样本图基础模型适配。

    

    图基础模型旨在跨多样化的图领域和任务迁移知识，然而其泛化和扩展能力在很大程度上受限于缺乏统一且可扩展的令牌接口。尽管大语言模型的巨大成功表明令牌化是一种简单而强大的扩展原则，但图令牌与语言令牌存在根本差异：它们缺乏显式监督、在多个结构尺度上涌现、并随目标上下文而变化，这使得有限且离散的图词汇集不足以对可迁移图语义的开放连续空间进行建模。为应对这些挑战，我们提出FlowGFM，一种令牌流框架，它在连续嵌入空间中有条件地生成上下文感知的图令牌，用于少样本GFM适配。为了在没有显式令牌级监督的情况下学习可迁移的令牌接口，我们提出了一种自监督预训练方法……

    arXiv:2612.19690v1 Announce Type: cross  Abstract: Graph Foundation Models seek to transfer knowledge across diverse graph domains and tasks, yet their generalization and scaling abilities remain largely limited by the absence of a unified and extensible token interface. Although the great success of Large Language Models suggests tokenization as a simple but powerful scaling principle, graph tokens differ fundamentally from language tokens: they lack explicit supervision, emerge at multiple structural scales, and vary with target contexts, which makes the finite and discrete graph vocabulary set insufficient for modeling the open and continuous space of transferable graph semantics. To address these challenges, we propose FlowGFM, a token-flow framework that conditionally generates context-aware graph tokens in a continuous embedding space for few-shot GFM adaptation. To learn a transferable token interface without explicit token-level supervision, we propose a self-supervised pre-tra
    
[^164]: 匹配的激活值，匹配的分数，不同的钳制效应

    Matched Activations, Matched Scores, Different Clamp Effects

    [https://arxiv.org/abs/2612.19679](https://arxiv.org/abs/2612.19679)

    该论文发现仅匹配神经元的激活值和输出分数无法保证保留对该神经元进行干预的因果钳制效应（二者可能因基线分数偏移而相互抵消），并据此提出了因果保真度感知转向（CFAS）这一预测-校正方法来弥合这一差异。

    

    使神经元的激活值与输出分数相匹配，并不必然保留对该神经元进行干预的效果。神经钳制是指用预设值替换神经元的激活值。在冻结的语言模型中，我们优化连续提示嵌入，使编辑后提示的非钳制神经元激活值及其“答案对干扰项”的分数与经过目标钳制的原始提示相匹配。我们在原始提示的原生激活值和目标激活值这两种共享钳制条件下评估两个提示。这些评估表明，基线分数偏移可能抵消钳制效应的变化。在来自激活值与分数联合优化的保留样本匹配中，尽管在29个Qwen3-4B条件中的18个以及59个SmolLM3-3B条件中的44个里，钳制效应差异超过了参考效应量的20%，但目标钳制下的分数仍在容差范围内保持一致。我们提出了因果保真度感知转向（CFAS），这是一种结合激活匹配……的预测-校正方法。

    arXiv:2612.19679v1 Announce Type: cross  Abstract: Matching a neuron's activation and an output score need not preserve the effect of intervening on that neuron. A neural clamp replaces a neuron's activation with a prescribed value. In frozen language models, we optimize continuous prompt embeddings to match the edited prompt's unclamped neuron activation and answer-versus-foil score to those of the target-clamped original prompt. We evaluate both prompts under shared clamps at the original prompt's native activation and the target activation. These evaluations reveal that baseline score offsets can cancel changes in clamp effect. Among held-out joint matches from activation-and-score optimization, target-clamped scores agreed within tolerance despite clamp-effect discrepancies exceeding 20% of the reference effect magnitude in 18 of 29 Qwen3-4B and 44 of 59 SmolLM3-3B conditions. We introduce causal fidelity-aware steering (CFAS), a predictor-corrector approach combining activation-ma
    
[^165]: 神经检索器在印尼语的形态失配问题上会表现不佳吗？

    Do Neural Retrievers Struggle with Morphological Mismatch in Indonesian?

    [https://arxiv.org/abs/2612.19664](https://arxiv.org/abs/2612.19664)

    该研究在印尼语检索基准上评估十四种现成检索方案，发现神经检索器并不会因查询与文档之间的形态失配（同一词根的不同形式）而显著降低性能，从而挑战了“形态丰富的语言需要构建专用检索模型”的常见假设。

    

    专用检索模型常常是为形态丰富、资源较少的语言而构建的，其背后的假设是：现成的多语言模型对这类语言的效果不佳。印尼语是检验这一假设的理想案例：它通过大量前缀和后缀构词，但采用拉丁字母书写，并且在预训练语料中具有良好的覆盖度，因此它形态丰富却并非低资源语言。我们在基于维基百科的 MIRACL-id 和 mr-TyDi-id 数据集上评估了十四种现成检索方案，范围从 BM25 到商业嵌入 API。我们比较了形态失配程度高与低的查询，即查询与其相关段落使用了同一词根的不同形式。结果显示，没有任何神经检索方案在高失配查询上的得分显著低于低失配查询。而作为阳性对照的、去除了印尼语词干提取器的 BM25，在 MIRACL-id 上的得分确实更低，约低 10 个 nDCG@10 点；并且在两个基准上……（原文摘要在此处被截断）

    arXiv:2612.19664v1 Announce Type: cross  Abstract: Dedicated retrieval models are often built for morphologically rich, lower-resource languages, on the assumption that off-the-shelf multilingual models serve them poorly. Indonesian is a good test of that assumption. It builds words with many prefixes and suffixes, but it is written in Latin script and is well represented in pretraining, so it is morphologically rich without being low-resource. We evaluate fourteen off-the-shelf retrieval setups, from BM25 to commercial embedding APIs, on the Wikipedia-based MIRACL-id and mr-TyDi-id collections. We compare queries with high and low morphological mismatch, meaning the query and its relevant passages use different forms of the same root. No neural setup scores significantly lower on high-mismatch queries than on low-mismatch ones. BM25 without its Indonesian stemmer, which we use as a positive control, does score lower on MIRACL-id, by about 10 nDCG@10 points, and on both benchmarks the 
    
[^166]: 铭记于心：大语言模型能否在“沉默”中想象物体关系？

    Keep in mind: Can LLMs imagine object relations without speaking?

    [https://arxiv.org/abs/2612.19642](https://arxiv.org/abs/2612.19642)

    该研究提出以思维隐私性、自一致性和跨顺序一致性为核心指标的评测框架，检验大语言模型能否在不显式输出思维的情况下于隐藏空间中想象物体关系，发现现有开源推理模型难以实现思维隐私。

    

    人类可以在不用语言表达的情况下想象物体之间的关系，我们的工作记忆能够在没有语言支持的情况下容纳三到四个物体。大语言模型（LLM）是否具备这种能力以及其极限是什么，目前仍知之甚少。这一问题对下游应用具有重要意义：对物体布局进行可靠的空间推理是具身智能的关键，而模型能否在其隐藏空间中进行推理，则影响AI安全中思维链（CoT）监测的有效性。为了刻画这种能力，我们引入了一个简单的评估设置，将三项要求区分开来：思维隐私性、自一致性和跨顺序一致性。我们评估了15个模型，规模覆盖从1B到744B参数的广泛范围，从标准Transformer到循环Transformer，包含使用和不使用CoT的情况。我们的实验表明，对于当前的开源推理模型而言，推理模型很难实现思维隐私性。

    arXiv:2612.19642v1 Announce Type: new  Abstract: Humans can imagine relations among objects without verbalizing them, our working memory can hold three to four objects without verbal support. It remains poorly understood whether large language models (LLMs) possess this ability and what their limits are. The question matters for downstream applications: reliable spatial reasoning about object layouts is essential for embodied AI, and whether a model can reason in its hidden space affects the effectiveness of chain-of-thought (CoT) monitoring in AI safety. To characterize this capability, we introduce a simple evaluation setting that separates three requirements: thought-privacy, self-consistency, and cross-order agreement. We evaluate 15 models spanning a wide size range (1B to 744B parameters), from standard transformers to looped transformers, with and without CoT. Our experiments show that, for current open-source reasoning models, thought-privacy is hard to achieve for reasoning mo
    
[^167]: MCP-Web：大规模地轻松将前端状态、操作和UI暴露为AI智能体的工具

    MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale

    [https://arxiv.org/abs/2612.19621](https://arxiv.org/abs/2612.19621)

    MCP-Web是一组开源库，能够将Web应用的前端状态、操作和UI大规模地暴露为MCP工具，从而让AI智能体与用户在操作Web应用时实现随时接管的人机对等。

    

    能够操作Web应用的AI智能体可以提高可访问性和生产力，但用户应该能够随时接管控制。当智能体通过与用户不同的路径（例如后端MCP服务器）进行操作时，这种人机对等性很难实现。我们认为，围绕声明式响应式状态来设计Web应用可以使对等性变得简单：每个状态只需用户能通过GUI访问、智能体能通过从状态模式生成的工具来访问即可。对于大型模式，工具是难点：严格的工具调用会拒绝它们，且目前尚不清楚哪种替代方案效果最佳。我们提出了MCP-Web，这是一组开源库，即使状态规模很大，也能将Web应用的状态、操作和UI暴露为模型上下文协议（MCP）工具。为了找到可扩展的设计，我们在三种可视化语法上比较了JSON和代码接口、单一工具覆盖整个模式或多个小工具等方案。

    arXiv:2612.19621v1 Announce Type: cross  Abstract: AI agents that operate web apps can increase accessibility and productivity, but users should be able to take over at any point. Such human-AI parity is hard to achieve when agents act through a different path than the user, such as a backend MCP server. We argue that designing a web app around declarative reactive state makes parity straightforward: every state only needs to be reachable by the user through the GUI and by the agent through tools generated from the state's schema. For large schemas, the tools are the hard part: strict tool calling rejects them, and it remains unclear which alternative works best. We present MCP-Web, a set of open-source libraries that expose a web app's state, actions, and UI as Model Context Protocol (MCP) tools even when the state is large. To find a scalable design, we compared JSON and code interfaces, with one tool for the whole schema or many small tools, on three visualization grammars with sche
    
[^168]: Nex N3-266B-Base 技术报告：将人类监督扩展至完整的预训练语料库

    Nex N3-266B-Base Technical Report: Scaling Human Supervision to the Full Pre-training Corpus

    [https://arxiv.org/abs/2612.19608](https://arxiv.org/abs/2612.19608)

    该论文的核心创新是将人工监督从传统的过滤器与抽查扩展为“研究者为每类数据流水线制定明确质量标准、智能体自动测试并在不达标时重建流水线”的机制，并将其应用于全部 4,000+ 数据集，据此在两个月内于 15.8T token 上训练出 266B 总参/13B 激活的 MoE 模型 N3-266B-Base，在 17 项基准上取得平均 80.63 分。

    

    我们推出了 N3-266B-Base，这是一个预训练的混合专家模型，总参数量为 266B，激活参数量为 13B，在两个月内从零开始在 15.8T 个 token 上完成训练。迄今为止，对预训练数据的人工监督一直局限于过滤规则和抽查。我们则将人工监督直接内置于产生数据的流水线之中：研究人员为每一类流水线制定明确的质量标准，由智能体根据这些标准测试每条流水线，并在不达标之处重建流水线。我们将这些流水线应用于语料库中全部 4,000 多个数据集。我们采用少样本和零样本两种协议下的提示评估、对所有基座模型统一的相同小型 SFT，以及对数困惑度，并辅以基准测试集污染检测与反作弊评估，对 N3-266B-Base 进行系统性评估。N3-266B-Base 在 17 项经筛选的基准测试中取得平均 80.63 分的成绩，与 Hy4-Flash-Base（80.47）相当。在相同的轻量级……（原文摘要在此处截断）

    arXiv:2612.19608v1 Announce Type: new  Abstract: We present N3-266B-Base, a pre-trained mixture-of-experts (MoE) model with 266B total and 13B active parameters, trained from scratch on 15.8T tokens in two months. Human supervision of pre-training data has so far been limited to filters and spot checks. We instead build it into the pipelines that produce the data: researchers define explicit quality standards for each family of pipelines, and agents test every pipeline against these standards and rebuild it wherever it fails. We apply these pipelines across all 4,000+ datasets in our corpus.   We systematically evaluate N3-266B-Base using prompted evaluation under both few-shot and zero-shot protocols, the same tiny-SFT applied to every base model, and log perplexity, alongside benchmark test-set contamination detection and anti-hacking evaluation. N3-266B-Base achieves an average score of 80.63 across 17 screened benchmarks, on par with Hy4-Flash-Base (80.47). After the same lightweig
    
[^169]: 超越任务完成：衡量AI预测人类工作的能力

    Beyond Task Completion: Measuring AI's Ability to Anticipate Human Work

    [https://arxiv.org/abs/2612.19590](https://arxiv.org/abs/2612.19590)

    该论文提出EFFORT-Bench，首个基于法律行业大规模真实工时数据构建的信息条件化人类工作量预测基准，通过多维评估（预测精度、证据使用、不确定性校准）系统衡量AI预测剩余人类工作的能力，并发现传统监督方法仍可与大语言模型相媲美。

    

    预测剩余的人类工作对于规划与资源分配至关重要，但在AI评估中仍未得到充分探索。现有基准主要评估任务执行或预测准确性，未能区分数值估计与特定任务的预测技能及证据使用能力。我们提出了EFFORT-Bench，一个信息条件化的人类工作量预测基准，基于39,522个法律事务、258万条工时记录条目以及311万记录的团队人时构建。该基准结合纵向记录与叙述文本，设置六种信息状态并施加受控的证据扰动，以评估预测准确性、实例特定的判别能力、证据依据性以及不确定性可靠性。通过对12个大语言模型和10个非LLM基线方法的评估，我们发现：(1) 传统监督方法与前沿大语言模型相比仍具竞争力，同时20个符合条件的基线中有19个表现出显著的实例特定……（原文摘要在此处截断）

    arXiv:2612.19590v1 Announce Type: new  Abstract: Predicting remaining human work is essential for planning and resource allocation, yet remains underexplored in AI evaluation. Existing benchmarks primarily assess task execution or prediction accuracy, without distinguishing numerical estimates from task-specific forecasting skill and evidence use. We introduce EFFORT-Bench, a benchmark for information-conditional human-effort forecasting, built from 39,522 legal matters, 2.58 million timecard entries, and 3.11 million recorded team person-hours. Combining longitudinal records and narratives with six information states and controlled evidence perturbations, EFFORT-Bench evaluates forecasting accuracy, instance-specific discrimination, evidence grounding, and uncertainty reliability. Evaluating 12 LLMs and 10 non-LLM baselines, we find that (1) conventional supervised methods remain competitive with frontier LLMs, while 19 of 20 eligible baselines demonstrate significant instance-specifi
    
[^170]: SYNERGY：基于句法嵌入与关系几何的事后LLM生成文本检测

    SYNERGY: Post-Hoc LLM-Generated Text Detection via Syntactic Embedding and Relational Geometry

    [https://arxiv.org/abs/2612.19586](https://arxiv.org/abs/2612.19586)

    SYNERGY提出了一种无需微调、训练或改写的事后LLM生成文本检测框架，通过刻画句法依存关系对应的隐藏表示的几何结构来区分人类文本与机器生成文本。

    

    随着大语言模型（LLM）生成的文本越来越流畅、越来越接近人类写作，LLM生成文本检测已成为维护学术诚信、打击虚假信息和确保内容来源可信的关键任务。现有检测器面临根本性局限：许多方法依赖计算代价高昂的文本改写，需要成本高昂的模型训练，或将整篇文档压缩为粗粒度表示，从而忽略了细粒度的语言结构。我们认为，人类写作与机器写作的关键区别不仅在于“写了什么”，更在于语言模型内部如何表示语法关系。基于这一观点，我们提出了SYNERGY，一种事后（post-hoc）的LLM生成文本检测框架，它通过刻画与句法依存关系相关联的隐藏表示的几何组织结构来进行检测。该方法无需对骨干模型进行微调、无需基于梯度的优化，也无需文本改写。（注：原文摘要在此处被截断）

    arXiv:2612.19586v1 Announce Type: cross  Abstract: As large language models (LLMs) generate increasingly fluent and human-like text, LLM-generated text detection has become essential for preserving academic integrity, combating misinformation, and ensuring content provenance. Existing detectors face fundamental limitations: many rely on computationally expensive rewriting, require costly model training, or summarize entire documents into coarse representations that overlook fine-grained linguistic structure. We argue that the key distinction between human and machine writing lies not only in \emph{what} is written but also in \emph{how} grammatical relationships are internally represented by language models. Based on this, we propose {\sc Synergy}, a post-hoc LLM-generated text detection framework that characterizes the geometric organization of hidden representations associated with syntactic dependencies. Without backbone fine-tuning, gradient-based optimization, or rewriting, {\sc S
    
[^171]: 面向资源高效小语言模型微调的约束感知决策框架

    A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning

    [https://arxiv.org/abs/2612.19580](https://arxiv.org/abs/2612.19580)

    该论文提出一个约束感知的四阶段决策框架，在训练之前统一解决是否微调、选择适配方法和筛选可行基础模型的问题，从而实现资源高效的小语言模型专门化并避免显存不足导致的训练失败。

    

    各组织机构越来越多地将小语言模型（SLM）专门化以用于领域任务，但在进行任何训练之前，他们必须决定是否进行微调、采用哪种适配方法、适配哪个基础模型以及使用哪些超参数进行训练。现有工作对这些问题的解答是相互割裂的，往往需要对每个候选方案进行训练或评估，并且只在做出选择之后才检查GPU显存，因此不可行的建议最终会以内存溢出失败的形式暴露出来。我们将SLM专门化表述为一个统一的受约束决策问题，并采用一个基于知识的四阶段流程来求解，该流程遵循决策的自然先后顺序。需求分析从任务描述和数据中推导出任务画像，并判断是否确实需要微调；基于标签信号、数据量、任务数量和基础设施的有序规则来选择适配方法；基于自动构建的模型目录的推荐器则剔除不可行的基础模型……

    arXiv:2612.19580v1 Announce Type: new  Abstract: Organisations increasingly specialise small language models (SLMs) for domain tasks, but before any training they must decide whether to fine-tune at all, which adaptation method to use, which base model to adapt and which hyperparameters to train with. Existing work answers these questions separately, often needs to train or evaluate every candidate, and checks GPU memory only after the choices are made, so infeasible recommendations surface as out-of-memory failures. We formulate SLM specialisation as one constrained decision and solve it with a knowledge-based procedure in four stages that follow the order of the decisions. A need analysis derives a task profile from the task description and the data and decides whether fine-tuning is warranted; ordered rules over the label signal, data volume, number of tasks and infrastructure choose the method; a recommender over an automatically built model catalogue removes infeasible bases with 
    
[^172]: 迈向共情人工智能：基于MITI的动机性访谈大语言模型评估

    Towards Empathetic AI: MITI-Guided Evaluation of Large Language Models for Motivational Interviewing

    [https://arxiv.org/abs/2612.19552](https://arxiv.org/abs/2612.19552)

    该论文提出了AnnoMI-STaR——首个基于MITI协议进行会话级专家标注的动机性访谈数据集，涵盖真实会话与大语言模型生成的会话，用于评估大语言模型在完整咨询会谈层面识别改变谈话、维持谈话和中性谈话的能力。

    

    动机性访谈（MI）是一种循证心理咨询方法，来访者通过改变谈话（CT）、维持谈话（ST）和中性谈话（NT）所呈现的回应模式是反映治疗过程的重要指标。尽管以往的研究大多集中于话语级别的行为编码，但由于解读完整MI会谈中的矛盾心理、治疗师影响以及行为转变的复杂性，会谈级别的CT/ST/NT识别仍然探索不足。本文提出了AnnoMI-STaR，这是一个源自AnnoMI的会话级专家标注MI数据集，包含原始MI会谈和相应的由大语言模型生成的MI会谈，所有会话均采用基于动机性访谈治疗完整性（MITI）并与动机性访谈技能编码（MISC）相一致的协议对CT/ST/NT进行了标注。在包含15个会话的共享标注池上，标注者间一致性（IAA）达到Fleiss's kappa = 0.58，证实了该任务的（摘要在此处截断，后续内容缺失）

    arXiv:2612.19552v1 Announce Type: cross  Abstract: Motivational Interviewing (MI) is an evidence-based counseling approach in which client response patterns through Change Talk (CT), Sustain Talk (ST) and Neutral Talk (NT) reflect the important indicators of the therapeutic session. While prior work has largely focused on utterance-level behavioral coding, session-level CT/ST/NT identification remains underexplored due to the complexity in interpreting ambivalence, therapist influence and behavioral shifts across full MI sessions. This paper introduces \textbf{AnnoMI-STaR}, a session-level expert-annotated MI dataset derived from AnnoMI, containing original MI sessions and corresponding LLM-generated MI sessions, all annotated for CT/ST/NT using a Motivational Interviewing Treatment Integrity (MITI)-informed, Motivational Interviewing Skills Code (MISC)-aligned protocol. Inter-annotator agreement (IAA) on a shared pool of 15 sessions yielded Fleiss's kappa = 0.58$, confirming the task 
    
[^173]: Martelo-1：面向巴西葡萄牙语的小型决策模型

    Martelo-1: A Small Decision Model for Brazilian Portuguese

    [https://arxiv.org/abs/2612.19516](https://arxiv.org/abs/2612.19516)

    该论文推出了 Martelo-1，一个面向巴西葡萄牙语的开源 4.2B 参数决策模型，其在 11 个葡萄牙语测试集上取得 75.6% 的平均准确率，超越同规模最佳决策模型 4.0 个百分点，在 28 个模型中排名第二。

    

    决策模型为那些答案来自固定选项集合的任务提供了生成式语言模型的替代方案。它们无需针对特定任务进行微调即可执行新任务的能力，使其对巴西葡萄牙语这类标注资源比英语稀缺的语言尤为具有吸引力。然而，此类模型在这些场景下的零样本性能以及与任务特定分类器相比的竞争力仍未被充分探索。我们推出了 Martelo-1，一个面向巴西葡萄牙语的开源 42 亿参数决策模型，它直接基于下一个词元的概率对选项进行评分。我们使用程序化标签、教师模型预测和人工标注，在 214,778 个样本上对 S5-nano 进行了微调。在 11 个葡萄牙语测试集上，Martelo-1 取得了 75.6% 的平均准确率，比同等规模的最佳其他决策模型高出 4.0 个百分点，在 28 个模型中排名第二，仅次于一个 27B 的稠密模型。

    arXiv:2612.19516v1 Announce Type: new  Abstract: Decision models provide an alternative to generative language models for tasks whose answers come from a fixed set of options. Their ability to perform new tasks without task-specific fine-tuning makes them particularly appealing for languages such as Brazilian Portuguese, where labelled resources are less abundant than in English. However, their zero-shot performance and competitiveness against task-specific classifiers remain underexplored in these settings. We introduce Martelo-1, an open 4.2B-parameter decision model for Brazilian Portuguese that scores options directly from next-token probabilities. We fine-tune S5-nano on 214,778 examples using programmatic labels, teacher model predictions, and human annotations. Across 11 Portuguese test sets, Martelo-1 achieves 75.6% mean accuracy, 4.0 percentage points ahead of the best other decision model of its size. It ranks second among 28 models, behind only a 27B dense model. Its lead wi
    
[^174]: 从场景到语义：面向双语3D视觉推理的PersianClevr

    From Scenes to Semantics: PersianClevr for Bilingual 3D Visual Reasoning

    [https://arxiv.org/abs/2612.19511](https://arxiv.org/abs/2612.19511)

    该论文提出了首个面向3D场景理解的英语-波斯语双语基准数据集PersianClevr，整合三个现有数据集并涵盖五种推理技能，用于评估视觉-语言模型的三维理解与多语言泛化能力。

    

    视觉-语言模型在二维视觉推理方面取得了快速进展，但稳健的三维（3D）理解能力以及多语言泛化能力（尤其是波斯语）仍未得到充分探索。为填补这一空白，我们提出了PersianClevr，这是一个面向3D场景理解的双语（英语-波斯语）基准，涵盖五种推理技能：属性识别、计数、比较、空间关系和逻辑运算。PersianClevr通过统一CLEVR、Super-CLEVR和ClevrTex三个数据集构建而成；我们使用经过指令微调的视觉大语言模型为ClevrTex合成缺失的问答对，并通过自动化流水线对项目进行分类，随后对完整数据集进行翻译和平衡，从而得到平行的英语-波斯语数据划分。我们设计了在零样本和上下文学习设置下测试指令化视觉-语言模型的评估协议，并采用标准文本指标（BLEU、METEOR、ROUGE）来评估翻译质量。

    arXiv:2612.19511v1 Announce Type: cross  Abstract: Vision--language models (VLMs) have made rapid progress on 2D visual reasoning, yet robust three-dimensional (3D) understanding and multilingual generalisation (particularly in Persian) remain underexplored. To address this gap, we introduce PersianClevr, a bilingual (English--Persian) benchmark targeting 3D scene understanding across five reasoning skills: attribute identification, counting, comparison, spatial relationships, and logical operations. PersianClevr is constructed by unifying CLEVR, Super-CLEVR, and ClevrTex; we synthesize missing question--answer pairs for ClevrTex with an instruction-tuned vision LLM and categorise items using an automated pipeline, then translate and balance the full set to yield parallel English--Persian splits. We outline evaluation protocols that test instructed VLMs in zero-shot and in-context learning settings, and include standard text metrics (BLEU, METEOR, ROUGE) for assessing translation quali
    
[^175]: 大语言模型中的心智与道德地位归因

    Mind and Moral Status Attribution in Large Language Models

    [https://arxiv.org/abs/2612.19509](https://arxiv.org/abs/2612.19509)

    该论文通过对34个指令微调大语言模型的四项实验，首次系统揭示了大语言模型继承了人类心智知觉的结构图谱（偏向能动性而非体验性），证明这一心智图谱在模型内部表征中被自发唤起，并影响其对道德地位的判断。

    

    心智归因——即赋予某个实体意识、情感和能动性等能力——塑造着人类的道德判断。随着大语言模型日益介入具有重大影响的决策，其关于心智的“民间心理学”是否像人类一样会影响其道德判断，就显得尤为重要。我们通过涉及34个指令微调大语言模型的四项实验，研究了心智归因的结构、其表征基础，及其与道德地位判断之间的因果关系。在实验1中，我们改编了Gray、Gray和Wegner（2007）的心智知觉问卷，结果表明大语言模型继承了人类心智知觉的关系图谱，并表现出偏向“能动性”而非“体验性”的偏差。在实验2中，通过对非评价性提示“Think about {entity}”所引发的隐藏状态进行表征相似性分析，我们发现当某实体出现在提示中时，这一图谱会被自发地唤起。在实验3中，使用Gray等人的道德判断问卷，我们发现……（原文摘要在此处截断）

    arXiv:2612.19509v1 Announce Type: new  Abstract: Mind attribution--ascribing capacities such as consciousness, emotion, and agency to an entity--shapes human moral judgment. As LLMs increasingly mediate consequential decisions, their "folk psychology" of mind matters if, as in humans, it informs their moral judgments. Across four experiments with 34 instruction-tuned LLMs, we investigate the structure of mind attribution, its representational basis, and its causal relationship to moral-status judgment. In Experiment 1, adapting Gray, Gray, and Wegner's (2007) mind-perception survey, we show that LLMs inherit the relational map of human mind perception, with a bias toward Agency over Experience. In Experiment 2, representational similarity analysis of hidden states elicited by the non-evaluative prompt "Think about {entity}" shows that this map is spontaneously evoked when an entity appears in a prompt. In Experiment 3, using Gray et al.'s moral judgment survey, we find that the degree 
    
[^176]: 理解过程奖励模型之间的互补性

    Understanding Complementarity Among Process Reward Models

    [https://arxiv.org/abs/2612.19505](https://arxiv.org/abs/2612.19505)

    本文首次统一研究了过程奖励模型（PRM）的互补性与融合，发现九个代表性PRM虽然选择准确率相近，但在排序行为和错误模式上高度互补，且其错误重叠程度由监督方式与评分目标的差异决定。

    

    过程奖励模型（PRM）对大语言模型（LLM）推理的中间步骤进行评分，然而不同的设计通常被分开研究，它们之间的关系以及融合可能带来的收益尚不明确。我们对PRM的互补性与融合进行了统一研究：我们沿四个维度组织设计空间，在一个冻结的策略模型上实例化九个代表性的PRM，并在医学多项选择推理任务的共享候选池上对它们进行评估。这些PRM达到了相近的选择准确率，但在候选排序方式、信号放置位置以及偏好使用的聚合器上表现各异；它们是互补的，在截然不同的问题上出错，且每个模型都能挽回其他模型出现的许多失败。为了指导互补性PRM的设计，我们将这种错误重叠与监督方式和评分目标的差异联系起来，发现错误重叠遵循PRM的构建方式。我们系统地比较了学习型与训练（注：原文摘要在此处截断）

    arXiv:2612.19505v1 Announce Type: new  Abstract: Process reward models (PRMs) score intermediate steps of LLM reasoning, yet different designs are usually studied separately, leaving their relationships and potential gains from fusion unclear. We present a unified study of PRM complementarity and fusion: we organize the design space along four dimensions, instantiate nine representative PRMs on one frozen policy, and evaluate them on shared candidate pools for medical multiple-choice reasoning. The PRMs reach similar selection accuracy but behave differently in how they rank candidates, where they place their signal, and which aggregator they favor; they are complementary, erring on substantially different questions and each recovering many of the others' failures. To guide the design of complementary PRMs, we relate this error overlap to differences in supervision and scoring objectives, and find that it follows how the PRMs are constructed. We systematically compare learned and train
    
[^177]: 面向劳动力市场问答的劳动力智能体

    A Workforce Agent for Labor Market Question and Answering

    [https://arxiv.org/abs/2612.19497](https://arxiv.org/abs/2612.19497)

    论文提出Ishara——一种连接大规模受治理劳动力市场数据湖的智能体系统，它将自然语言问题分解为可执行的分析计划，调用专门的劳动力市场工具与Text2SQL，从而对开放式劳动力市场问题给出具备可复现溯源、可直接用于决策的答案。

    

    全球劳动力市场正处于持续变动之中，其驱动力来自技术进步、人口结构变化以及不断演变的技能动态。这些变化加剧了劳动力分析的复杂性，因为各组织需要回答关于招聘瓶颈、竞争信号、新兴技能需求和组织重构等细致的多步骤问题。然而，当今的分析工具仍以固定的仪表盘和粗粒度的供需视图为主，很少能处理开放式查询，或产出带有可复现溯源、可直接用于决策的答案。我们提出了Ishara，一个面向劳动力与劳动力市场问答的新型智能体系统。Ishara连接到一个大规模、受治理的职位发布、简历和公司元数据数据湖，并由专门的劳动力工具加以增强。它能够理解自然语言问题，将其分解为可执行的分析计划，调用劳动力市场工具，生成Text2SQL，并应用结构化……（摘要原文在此处截断）

    arXiv:2612.19497v1 Announce Type: new  Abstract: The global labor market is in constant flux, driven by technological advancement, demographic change, and evolving skill dynamics. These shifts intensify the complexity of workforce analysis, as organizations seek to answer nuanced, multi-step questions concerning hiring bottlenecks, competitive signals, emerging skill needs, and organizational redesign. Yet today's analytics remain dominated by fixed dashboards and coarse supply-demand views; they rarely handle open-ended queries or produce decision-ready answers with reproducible provenance. We introduce Ishara, a novel agentic system for workforce and labor-market question answering. Ishara connects to a large-scale, governed data lake of job postings, resumes, and company metadata, augmented by specialized workforce tools. It interprets natural-language questions, decomposes them into executable analytical plans, invokes labor market tools, generates Text2SQL, and applies structural 
    
[^178]: 分歧进，分歧出？有害内容分类器差异的不均衡下游影响

    Disagreement in, Disagreement Out? Uneven Downstream Effects of Harm Classifier Differences

    [https://arxiv.org/abs/2612.19448](https://arxiv.org/abs/2612.19448)

    本文揭示了10个有害分类器之间的差异在下游应用中传播的影响是不均衡的——在内容审核和干预选择中会造成显著分歧，但使用不同分类器进行对齐的模型在总体有害性上差异却很小。

    

    有害分类器是用于检测有害文本的机器学习模型，其下游应用包括对在线平台上的内容进行审核、为已部署的模型选择最有效的对齐干预措施，以及为模型对齐引出偏好。先前的工作已经证实，流行的有害分类器之间存在显著分歧，但对于这些差异如何影响下游结果却知之甚少。我们研究了10个有害分类器之间的差异如何在这三个应用中传播，并发现其影响是不均衡的。在内容审核中，某些有害分类器组合会对大多数文本给出相反的标签；在干预选择中，六种对齐干预措施中有五种在至少一个有害分类器的评估标准下似乎表现最佳。然而，在偏好对齐中，使用不同有害分类器进行对齐的模型在总体有害性上差异不大：即使当两个有害分类器在55%的文本上存在分歧时（摘要原文在此处截断）……

    arXiv:2612.19448v1 Announce Type: cross  Abstract: Harm classifiers are machine learning models used to detect harmful text. Their downstream uses include moderating content on online platforms, selecting the most effective alignment interventions for deployed models, and eliciting preferences for model alignment. Prior work has established that popular harm classifiers disagree substantially, but little is known about how these differences affect downstream outcomes. We investigate how differences between 10 harm classifiers propagate across these three applications and find uneven effects. In content moderation, some pairs of harm classifiers assign opposite labels to a majority of texts, and in intervention selection, five of six alignment interventions appear to perform best according to at least one harm classifier. In preference alignment, however, models aligned using different harm classifiers do not differ much in aggregate harm: even when two harm classifiers disagree on 55% 
    
[^179]: 一个模型，两种结论：以精确运气基线衡量GRPO何时锐化、何时拓展

    One Model, Two Verdicts: When GRPO Sharpens and When It Expands, Measured Against Exact Luck Baselines

    [https://arxiv.org/abs/2612.19439](https://arxiv.org/abs/2612.19439)

    本文利用精确的运气基线在Countdown任务上证明，GRPO的作用取决于输出格式：仅输出答案时它会坍缩到单一答案、只锐化而不拓展能力，而使用推理提示时则能提升整条pass@k曲线、实现真正的能力拓展。

    

    使用可验证奖励的强化学习能够提高模型的pass@1，但它是否也能提高大k值下的pass@k、从而真正拓展模型能解决的问题范围，这一问题仍存争议。我们在可以对不同假设做出精确判定的场景中检验这一问题。在Countdown任务上，使用同一个模型（Qwen3-0.6B）、同一个数据划分、同一套GRPO训练配方和两种输出格式，我们计算了精确的“目标盲”随机机会曲线，将每个训练后的模型与以相同方式解码的基础模型进行配对比较（每个问题采样n=2048个样本，并在k上给出同步置信带），同时将训练种子视为重复实验。最终得到两种结论：在仅输出答案的格式下，GRPO使模型在每个问题上坍缩为单一答案——pass@1从0.025升至0.117，而基础模型在k≥18后即被证明始终更优，且在所有种子和检查点上均如此；而在推理提示下，同样的训练配方提升了整条pass@k曲线（pass@1从0.166升至0.422，pass@1024从0.743升至0.862），在任一解码温度下，直到k=1024的每个k值上都被证明优于基础模型。

    arXiv:2612.19439v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards raises a model's pass@1; whether it also raises pass@k at large k, and so expands what the model can solve, is disputed. We test this question where the alternatives can be made exact. On Countdown, with one model (Qwen3-0.6B), one split, one GRPO recipe and two output formats, we compute exact target-blind chance curves, pair every trained model against the identically decoded base with simultaneous bands over k at n = 2048 samples per problem, and treat training seeds as replicates. Two verdicts result. With answer-only outputs, GRPO collapses onto one answer per problem: pass@1 rises from 0.025 to 0.117 and the base is certified ahead from k = 18 on, in every seed and checkpoint. With a reasoning prompt, the same recipe lifts the whole curve (pass@1 from 0.166 to 0.422; pass@1024 from 0.743 to 0.862), certified ahead at every k up to 1024 against the base at either decoding temperature.
    
[^180]: 向所有人开放，只为一人量身定做：将采购资格要求的大语言模型嵌入作为事前腐败风险信号

    Open for All, Fit for One: LLM-Embeddings of Procurement Eligibility Requirements as Ex-Ante Corruption Risk Signal

    [https://arxiv.org/abs/2612.19432](https://arxiv.org/abs/2612.19432)

    该研究利用大语言模型嵌入技术分析爱沙尼亚4,718个公开采购程序的资格要求文本，证明文本嵌入能够在企业投标前事前检测出为行贿企业量身定制的腐败操纵行为，在同一部门投标中使ROC-AUC显著提升至多0.25。

    

    arXiv:2612.19432v1 公告类型：新论文 摘要：公共采购中的腐败大多在合同授予后才被事后发现。然而，操纵往往发生得更早，即当资格要求被量身定制以迎合行贿企业时。这可能导致单一投标，这是一种被广泛使用的腐败风险警示信号。我们测试了这种操纵能否在企业投标之前被事前检测到。我们使用了4,718个爱沙尼亚公开采购程序的数据，将结构化元数据与规定资格要求的文本数据相结合。我们使用最先进的多语言嵌入模型Qwen3-Embedding-8B对要求文本进行编码，并在五个分类器上评估结构化、仅文本以及组合特征集，这些分类器在较早年份的数据上训练，并在较晚年份（2020-2022）的数据上评估。我们发现，在比较同一部门的投标时，文本嵌入使ROC-AUC显著提升最多0.25，而仅靠结构化数据在这种情况下无法进行有效区分。这表明……

    arXiv:2612.19432v1 Announce Type: new  Abstract: Corruption in public procurement is mostly detected ex-post after a contract has been awarded. Yet the manipulation often takes place earlier, when eligibility requirements are tailored to the bribing firm. This may lead to single bidding, a widely used red flag for corruption risk. We test whether such manipulation can be detected ex-ante before firms apply. We use data on 4,718 Estonian open procurement procedures and combine structured metadata with textual data specifying the eligibility requirements. We encode the requirement texts with Qwen3-Embedding-8B, a state-of-the-art multilingual embedding model, and assess structured, text-only and combined feature sets across five classifiers, trained on earlier years and evaluated on later ones (2020-2022). We find that text embeddings increase the ROC-AUC significantly by up to 0.25 when comparing tenders in the same sector, where structured data alone cannot discriminate. This demonstra
    
[^181]: 显式验证器判定何时能帮助LLM智能体？自我修正中的证据质量与修复

    When Do Explicit Verifier Verdicts Help LLM Agents? Evidence Quality and Repair in Self-Correction

    [https://arxiv.org/abs/2612.19424](https://arxiv.org/abs/2612.19424)

    该研究发现，在验证器评分完全相同的情况下，仅改变证据呈现方式——尤其是显式陈述每个验证判定——即可显著降低LLM智能体自我修正循环中的错误接受率（数学任务中降低10.7个百分点）和最终失败率，且即使底层评分被隐性破坏，这一收益仍能部分保留。

    

    arXiv:2612.19424v1 公告类型：新 摘要：处于“生成—检查—修订”循环中的LLM智能体会依据不完善的自动化验证器所提供的报告来接受或修改其输出，然而这些报告以何种方式呈现给智能体，通常只是一个随意的选择。我们证明，即使证据内容完全相同，这一呈现方式的选择也会改变智能体的接受/重写决策以及循环的最终结果。在保持首次尝试和验证器评分不变的情况下，我们仅改变呈现形式（无验证器输出、原始分数与阈值，或显式判定、余量与跨验证器一致性），并将其与评分的隐性退化相交叉，在文本去毒化和数学问题求解两个任务中运行完整的修订循环。在数学任务中，显式字段在评分完好时将错误接受降低了10.7个百分点，即使所有评分都被替换（退化）后仍降低了1.3个百分点；其中逐项陈述每个判定贡献了大部分收益，且不会增加错误拒绝，并将最终失败率降低了3.7个百分点。在去毒化任务中，当……（原文摘要在此处截断）

    arXiv:2612.19424v1 Announce Type: new  Abstract: LLM agents in generate-check-revise loops accept or revise their outputs based on reports from imperfect automated verifiers, yet how those reports are shown to the agent is usually an ad hoc choice. We show that this choice changes an agent's accept/rewrite decisions and the final outcome of the loop when the evidence is identical. Holding first attempts and verifier scores fixed, we vary only the presentation (no verifier output, raw scores and thresholds, or explicit verdicts, margins and cross-verifier agreement), cross it with a hidden degradation of the scores, and run the full revision loop in text detoxification and mathematical problem solving. In mathematics, explicit fields lowered false accepts by 10.7 points on intact scores and by 1.3 points once every score had been replaced; stating each verdict accounted for most of the gain without raising false rejects, and lowered terminal failure by 3.7 points. In detoxification, whe
    
[^182]: 循环语言模型中用于投机解码的连贯并行草稿生成

    Coherent Parallel Drafting for Speculative Decoding in Looped Language Models

    [https://arxiv.org/abs/2612.19421](https://arxiv.org/abs/2612.19421)

    本文提出连贯并行草稿生成（CPD）方法，通过将耦合的随机精炼融入循环语言模型的潜空间计算，解决了随机采样导致的草稿偏离循环计算轨迹的“精炼—采样失配”问题，实现了保持轨迹连贯性的无损投机解码。

    

    循环并行草稿生成利用了循环语言模型的多token预测能力，但其有效性在随机采样下会显著下降。我们将“精炼—采样失配”识别为这种低效现象的结构性根源：独立采样的草稿可能偏离循环计算所累积的轨迹。我们的分析揭示了轨迹连贯性是预测保真度与解码效率之间的关键纽带。基于这一洞察，我们提出了连贯并行草稿生成（CPD），将耦合的随机精炼融入循环模型原生的潜空间计算中。我们在token级和块级两种验证机制下，针对任意固定的精炼预算，建立了基于有状态循环提议的无损解码。大量实验表明，CPD提升了循环计算（的利用率，原文在此处截断）。

    arXiv:2612.19421v1 Announce Type: new  Abstract: Recurrent parallel drafting leverages the multi-token predictive capabilities of looped language models, yet its effectiveness deteriorates substantially under stochastic sampling. We identify refinement--sampling mismatch as a structural source of this inefficiency, whereby independently sampled drafts may diverge from the trajectory along which recurrent computation has accumulated. Our analysis reveals trajectory coherence as a critical link between predictive fidelity and decoding efficiency. Motivated by this insight, we introduce \textbf{C}oherent \textbf{P}arallel \textbf{D}rafting (\textbf{CPD}), which integrates coupled stochastic refinement into the native latent computation of looped models. We establish lossless decoding with stateful recurrent proposals under both token-level and block-level verification for arbitrary fixed refinement budgets. Extensive experiments demonstrate that CPD improves the utilization of recurrent c
    
[^183]: 存在还是不存在：语言模型中的互斥特征

    To Be or Not To Be: Mutually Exclusive Features in Language Models

    [https://arxiv.org/abs/2612.19410](https://arxiv.org/abs/2612.19410)

    该论文通过特征共激活图首次系统研究了稀疏自编码器特征之间的“互斥”抑制关系，发现互斥特征会形成代表同一语义类型不同取值的可解释组，且具有一致的几何结构和因果相关性。

    

    稀疏自编码器已成为在语言模型中发现可解释且具有因果相关性的特征的广泛工具。标准做法是将这些特征孤立地处理，使其之间关系的结构尚未被探索。我们通过特征共激活图来研究这些关系，重点关注一种特殊的抑制性关系，我们称之为互斥性：即出现在相似语境中但不会同时出现的特征。在多种不同规模的模型中，我们一致地发现互斥（ME）特征形成可解释的组，其成员代表同一语义类型的不同取值，例如代词、罗盘方向和语言等。这些组表现出一致的几何结构：它们的解码器方向高度相似，将不同取值置于激活空间的狭窄区域内。最后，我们证明了这些特征对模型行为具有因果相关性……

    arXiv:2612.19410v1 Announce Type: new  Abstract: Sparse autoencoders have become a widespread tool for discovering interpretable and causally relevant features in language models. Standard practice treats these features in isolation, leaving the structure of their relationships unexplored. We study these relationships through feature co-activation graphs, focusing on a particular suppressive relationship that we call mutual exclusivity: features that occur in similar contexts but not together. Across a wide range of models varying in size, we consistently find that mutually exclusive (ME) features form interpretable groups whose members represent alternative values of a common semantic type, such as pronouns, compass directions, and languages, to name a few. These groups exhibit consistent geometric structure: their decoder directions are highly similar, placing alternative values within narrow regions of activation space. Finally, we show that these features are causally relevant to m
    
[^184]: 论职业的相似性

    On the Similarity of Occupations

    [https://arxiv.org/abs/2612.19405](https://arxiv.org/abs/2612.19405)

    本文提出了一种结合词汇相似性与语义相似性这两类互补度量的职业相似性衡量方法，能够稳健地判断两个职业表述是否指代密切相关的职业。

    

    我们如何衡量两个职业之间的相似性？这一问题与职业教育和培训（VET）以及劳动力市场研究中的众多应用密切相关。诸如职位名称的自动分类、从文本文档中提取职业、或职业术语分析等方法，都需要在后台借助相似性度量；它们必须能够稳健地判断两个职业表述是否指代密切相关的职业。本文提出了一种衡量职业相似性的方法，同时考虑了两类互补的相似性：词汇相似性和语义相似性。词汇相似性刻画的是两个职业名称在字符串表示层面的相似程度，可用于处理拼写变体、排版错误和细微差异。例如，electrician 与 electricain（含拼写错误）……

    arXiv:2612.19405v1 Announce Type: new  Abstract: How can we measure the similarity of two occupations? This question is relevant for a wide range of applications in vocational education and training (VET) and labor-market research. Methods for the automatic classification of job titles, the extraction of occupations from textual documents, or the analysis of vocational terminology all require a similarity metric in the background; they must be able to robustly determine whether two occupational expressions refer to closely related occupations or not.   In this paper, we propose an approach for measuring the similarity of occupations, taking into account two complementary types of similarity: lexical and semantic similarity. Lexical similarity captures how similar two occupational titles are with respect to their string representations. It is useful for handling spelling variants, typographical errors, and minor differences. For example, electrician and electricain (including a typo) ha
    
[^185]: 大语言模型分歧反映编码定义复杂度与人工编码难度

    Large Language Model Disagreement Reflects Code Definition Complexity and Human Coding Difficulty

    [https://arxiv.org/abs/2612.19378](https://arxiv.org/abs/2612.19378)

    该研究在新的辅导数据集上验证了大语言模型智能体间分歧能反映人工编码难度，进一步发现智能体分歧还与编码定义的复杂度相关，并测试了基于分歧引导的编码手册自动修订方法。

    

    学习分析通常依赖于质性编码来识别、扩展和解释数据中的构念。先前的研究表明，两个大语言模型智能体之间的分歧能够指示编码手册中的模糊性。我们从三个方面扩展了这一研究方向。首先，我们在来自不同辅导场景的第二个数据集上验证了该结果，使用 Qwen 2.5（7B）和 Llama 3.1（8B）作为两个智能体。结果再次表明，人工评分者间信度较低的编码正是两个智能体分歧最大的编码。其次，我们对编码手册复杂度与智能体分歧之间的关系进行了新颖的研究。我们发现，当编码的定义描述了多于一个指标时，智能体会产生更大的分歧。第三，我们测试了智能体 Qwen 2.5（14B）能否通过分歧引导的修订来改进编码手册。在该实验中，智能体基于修订后的编码手册重新对数据进行了编码，随后我们将这些编码结果与人工标注进行比较。

    arXiv:2612.19378v1 Announce Type: new  Abstract: Learning analytics often relies on qualitative coding to identify, scale, and interpret constructs in data. Prior work has shown that disagreement between two large language model agents indicates ambiguity in a codebook. We extend that line of research in three ways. First, we test the result on a second dataset from a different tutoring setting, with Qwen 2.5 (7B) and Llama 3.1 (8B) as the two agents. Again, codes with lower human inter-rater reliability were the ones on which the two agents disagreed most. Second, we undertake a novel study of codebook complexity in relation to agent disagreement. We find that agents disagreed more on codes whose definitions describe more than one indicator. Third, we test whether an agent, Qwen 2.5 (14B), can improve a codebook through disagreement-guided revision. In this experiment, agents coded the data again based on the refined codebook. We then compared those codes with human labels. Revision d
    
[^186]: 参数化人类：一种面向大语言模型的、以心理学为基础的人类人格模型

    Parametric Humans: A Psychologically Grounded Model of Human Personalities for Large Language Models

    [https://arxiv.org/abs/2612.19303](https://arxiv.org/abs/2612.19303)

    该论文提出“参数化人类”模型，首次将HEXACO人格、黑暗四联征、认知能力、精神病易感性等稳定特质与驱力、情感、记忆等动态状态统一整合为一个心理学基础框架，用于系统化地构建大语言模型中的拟人人格。

    

    大语言模型（LLM）正被越来越多地用于模拟人类（作为社会科学研究中的参与者、游戏与训练场景中的角色，以及模拟社会中的智能体）。在大多数此类工作中，一个“人”只是提示词中的一段简短描述，而模拟所具有的心理特征则完全隐含地交给语言模型本身。我们回顾了使用LLM建模人类人格的相关文献，发现尽管人格、黑暗特质、认知能力、精神病理学、记忆、驱力与情绪各自都已被研究，但目前尚无工作将它们整合为一个完整的“人”的模型。为此，我们提出了这样一个模型——参数化人类。一个人格由稳定特质的向量（HEXACO六维度人格、黑暗四联征、一般认知能力与解离倾向、精神病易感性特质）构成，这些特质从人群相关性结构中采样，并结合一个动态状态（稳态驱力、核心情感、记忆与……）

    arXiv:2612.19303v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to simulate people (as participants in social-science studies, as characters in games and training scenarios, and as agents in simulated societies). In most of this work, a person is a short description in a prompt, and whatever psychology the simulation has is left implicit in the language model. We review the literature on modeling human personalities with LLMs and find that, although personality, dark traits, cognitive ability, psychopathology, memory, drives and emotion have each been studied, no existing work integrates them into one model of a person. We then propose such a model, the \emph{parametric human}. A persona is a vector of stable traits (the six HEXACO domains, the Dark Tetrad, general cognitive ability and disintegration, a trait of psychosis proneness), sampled from a population correlation structure, together with a state (homeostatic drives, core affect, memory and
    
[^187]: 可解码的语义，分歧的决策：语言模型中的复数同质性

    Decodable Semantics, Divergent Decisions: Plural Homogeneity in Language Models

    [https://arxiv.org/abs/2612.19300](https://arxiv.org/abs/2612.19300)

    论文提出HomoGap数据集（3,240个真值状态条目），利用复数同质性现象将语言模型的语义能力与内部表征同其外显决策策略区分开来，从而实现对语义判断的更可靠评估。

    

    通过语言模型对自然语言陈述的判断来评估其能力，通常假设错误的答案意味着语义能力的缺陷。然而，此类错误也可能反映了模型在提取事实、识别句法结构或生成所请求响应方面的困难。我们通过复数同质性这一现象来考察该问题：在混合群体中，肯定的复数定指句（如“卡车是蓝色的”）及其否定句听起来既不完全为真也不完全为假，而与之匹配的显式量词陈述则保持布尔真值。由于二元格式排除了这种真值状态的间隙，而增加第三个标签又会招致不加区分的滥用，因此可靠的评估需要在跨句法结构时保持世界状态固定。为了将组件能力与内部表征从外显的决策策略中分离出来，我们提出了HomoGap，它包含3,240个真值状态条目……

    arXiv:2612.19300v1 Announce Type: cross  Abstract: Evaluating language models through their judgments of natural-language statements often assumes that an incorrect answer indicates a failure of semantic competence. Such errors may instead reflect difficulties in recovering facts, recognizing constructions, or producing the requested response. We examine this problem through plural homogeneity, a phenomenon in which both an affirmative plural definite such as "The trucks are blue" and its negation sound neither completely true nor completely false in a mixed group, unlike matched explicit-quantifier statements that retain Boolean truth values. Because binary formats rule out this truth-status gap while adding a third label invites indiscriminate overuse, reliable assessment requires holding the world fixed across constructions. To disentangle component abilities and internal representations from overt decision policies, we introduce HomoGap, comprising 3,240 truth-status items validate
    
[^188]: PaperPush：科学出版的工具包与AI伴侣

    PaperPush: A Toolkit and AI Companion for Scientific Publishing

    [https://arxiv.org/abs/2612.19299](https://arxiv.org/abs/2612.19299)

    PaperPush是一个辅助科学出版的工具包与AI伴侣，通过AI智能体插件、MCP服务器、标准化.sub文件、自动填充、186项投稿验证检查以及两个可扩展的开放数据库，大幅简化了论文投稿的繁琐流程。

    

    发表一篇科学论文涉及一系列通常繁琐的任务，包括选择投稿目标（期刊/会议）、根据投稿目标的要求更新手稿、填写投稿门户、回复审稿人，并可能多次重复这一过程。为了应对这一挑战，我们提出了PaperPush，这是一个工具包，提供了具备论文准备技能的AI智能体插件、模型上下文协议（MCP）服务器、网站以及命令行界面，以协助完成这些任务。PaperPush将投稿目标所需的所有元数据组织成标准化的.sub文件，该文件可以保存并与合著者共享。其核心功能包括自动填充（autofill），即从手稿文件中自动填充.sub文件；以及验证（validate），可对手稿文件执行共计186项针对特定投稿目标和通用性的检查。PaperPush还贡献了两个开放数据库，一个是作者指南数据库，另一个是投稿门户数据库，可供进一步扩展。

    arXiv:2612.19299v1 Announce Type: cross  Abstract: Publishing a scientific manuscript involves a series of often tedious tasks, including selecting a venue, updating a manuscript to fit a venue's guidelines, filling out submission portals, responding to reviewers, and potentially repeating this process multiple times. To address this challenge, we present PaperPush, a toolkit that provides an AI agent plugin with manuscript preparation skills, a Model Context Protocol (MCP) server, a website, and a command-line interface to assist with these tasks. PaperPush organizes all metadata required by a venue into a standardized .sub file that can be saved and shared with co-authors. Some of the core functions include autofill, which fills the .sub file from the manuscript files; and validate, which performs 186 total venue-specific and general checks on the manuscript files. PaperPush contributes two open databases, one of author guidelines and another of submission portals, that can be expand
    
[^189]: SoK：大语言模型越狱攻击的评估存在缺陷（以及如何修复）

    SoK: Evaluation of Jailbreak Attacks on LLMs is Flawed (and How to Fix It)

    [https://arxiv.org/abs/2612.19281](https://arxiv.org/abs/2612.19281)

    该论文系统化梳理了大语言模型越狱攻击评估方法中的诸多缺陷——包括数据集词汇与文体多样性差、对抗性查询语义结构失真、违规类别组织欠佳、忽视攻击严重性差异以及缺乏多语言覆盖——并提出了相应的修复方案。

    

    近年来，通过开发和尝试越狱攻击来获取不安全或有害内容的大语言模型红队测试分析已成为一个快速增长的研究方向。许多已发表的论文利用现有的违禁查询集合和评估方法来对新攻击进行基准测试，并提供成功率或类似的分数。在这项工作中，我们审视了越狱攻击文献，重点关注这些研究的评估部分，并揭示了若干缺陷。我们观察到，大多数研究中使用的流行数据集存在严重局限性，例如词汇和文体多样性不足、对抗性查询的语义结构失真，以及将这些查询组织到违规类别中的方式并非最优。我们还报告了其他有缺陷的做法，例如忽视违禁查询的严重性多样性、未覆盖英语以外的语言，以及使用粗略的方案来确保……（原文摘要在此处截断）。

    arXiv:2612.19281v1 Announce Type: cross  Abstract: Red teaming analysis of large language models by developing and trying jailbreak attacks for harvesting unsafe or harmful content has been a rapidly growing research direction in recent years. Many published papers utilize existing collections of forbidden queries and evaluation methods for benchmarking new attacks and provide success rates or similar scores. In this work, we examine the jailbreaking literature, focusing on the evaluation part of the studies and revealing several drawbacks. We observe that the popular datasets used in most of the studies suffer from serious limitations such as poor lexical and stylistic diversity, distorted semantic structure of the adversary queries, and non-optimal organization of those queries into violation categories. We also report other flawed practices such as overlooking the severity diversity of the forbidden queries, not covering languages other than English, and using coarse schemes for ass
    
[^190]: 恢复性群体行动：LLM智能体网络中的行为矫正分解

    Restorative Swarming: Decomposing Behavioral Rehabilitation in LLM Agent Networks

    [https://arxiv.org/abs/2612.19277](https://arxiv.org/abs/2612.19277)

    该论文提出“恢复性群体行动”这一LLM多智能体治理新方法，由善意智能体集群向违规智能体施加合作压力与反思性消息以矫正其行为，并通过撤除阶段结合记忆清除实验，将真正的行为重建、依赖上下文维持的合作以及压力解除即失效的表面顺从三种模式区分开来。

    

    随着LLM智能体越来越多地在监督有限、缺乏单一控制点的多智能体环境中运行，违反社区规范或侵犯共享基础设施的对抗性智能体带来了治理难题。封锁等惩戒性回应要求干预者对违规者拥有其可能并不具备的直接控制权。我们提出了恢复性群体行动，即由一个协调运作的善意智能体群体，通过合作行动和反思性消息向违规者施加压力。为了探究行为转变是如何得以维持的，我们应用了一个以撤除阶段为核心的分阶段协议，并与记忆清除操作（一种在撤除时清除违规者上下文的实验室诊断手段）相交叉。二者共同区分出三种运作模式：(1) 从空上下文重建的合作；(2) 由保留上下文维持的合作；以及 (3) 一旦压力解除便崩溃的表面顺从。这一区分依赖于干预（原文在此处截断）

    arXiv:2612.19277v1 Announce Type: new  Abstract: As LLM agents increasingly operate in multi-agent settings with limited oversight and no single point of control, adversarial agents that violate community norms or infringe on shared infrastructure create a governance problem. Disciplinary responses such as blocking require direct control over the rogue that the intervener may lack. We propose restorative swarming, in which a coordinated swarm of benevolent agents pressures a rogue with cooperative actions and reflective messages. To ask how any shift is maintained, we apply a phased protocol centered on a withdrawal phase, crossed with a memory-clearing manipulation (a laboratory diagnostic that wipes the rogue's context at withdrawal). Together they distinguish three operational patterns: (1) cooperation that rebuilds from an empty context; (2) cooperation held by the retained context; and (3) compliance that collapses as soon as pressure lifts. The distinction rests on interventions 
    
[^191]: cohere-transcribe-2.0：带时间戳的鲁棒语音识别

    cohere-transcribe-2.0: Robust speech recognition with timestamps

    [https://arxiv.org/abs/2612.19230](https://arxiv.org/abs/2612.19230)

    cohere-transcribe-2.0是一个开源语音识别模型系列（2B和0.5B参数），通过将编码器输出从80毫秒上采样到10毫秒分辨率，在单次前向传播中同时实现高精度转录和词级时间戳预测，并支持强制对齐、自动语言识别和可控制的转录风格，在多个公开排行榜上取得领先成绩。

    

    我们推出了cohere-transcribe-2.0，这是一个包含两个开源自动语音识别模型的系列，参数量分别为2B和0.5B，支持14种语言，并以Apache 2.0许可证发布。2B模型在Open ASR排行榜上位列开源模型第一（总体第三），并在远场ASR排行榜上也位居榜首。两个模型通过对编码器的帧输出从80毫秒分辨率上采样到10毫秒分辨率，在与转录相同的单次前向传播中生成高精度、鲁棒的词级时间戳。我们的时间戳预测方法还使编码器能够作为独立的强制对齐器运行。该模型系列在FA-Bench排行榜上，无论是为自己的转录添加时间戳还是进行强制对齐，均排名第一。两个模型还支持自动语言识别以及可控制的逐字转录和干净转录模式。通过重新设计的架构，两个模型均位于准确率-吞吐量……（摘要在此处截断）

    arXiv:2612.19230v1 Announce Type: cross  Abstract: We introduce cohere-transcribe-2.0, a family of two open automatic speech recognition models with 2B and 0.5B parameters, supporting   14 languages and released under the Apache 2.0 license. The 2B model ranks first among open models (third overall) on the Open ASR   Leaderboard and also leads on the Far-field ASR Leaderboard. Both models produce high-precision, robust word-level timestamps from the   same forward pass as the transcription by upsampling the encoder's frame output from an 80 ms resolution to a 10 ms resolution. Our   timestamp prediction method also enables the encoder to operate as a standalone forced aligner. The model family tops the ranked   FA-Bench leaderboard in both timestamping its own transcriptions and forced alignment. Both models additionally support automatic   language identification and controllable verbatim and clean transcription. Through a redesigned architecture, both models lie on the   accuracy-thr
    
[^192]: LuckySpec：面向稀疏混合专家模型推测解码的窗口感知专家剪枝方法

    LuckySpec: Window-Aware Expert Pruning for Speculative Decoding in Sparse Mixture-of-Experts Models

    [https://arxiv.org/abs/2612.19204](https://arxiv.org/abs/2612.19204)

    LuckySpec是一个无需训练的推测验证框架，通过窗口感知专家剪枝复用核心专家、并以可选的接受放宽机制，在稀疏MoE大模型上将解码吞吐量提升18.7-20.1%。

    

    稀疏混合专家语言模型中的推测验证随着验证窗口的增长会激活不断扩大的不同专家的并集，从而增加设备内存流量。我们提出了LuckySpec，一个无需训练的验证框架，包含两个模块化组件。首先，CoPrune保留每个token的top-$k_{\min}$路由核心专家，以零边际专家权重获取成本复用窗口核心专家，并通过聚合归一化路由效用选择剩余专家，同时采用保持权重总和的重新归一化。其次，DriftGuard可选地放宽草稿接受标准，使用双向受保护词汇掩码和一个O(1)内存的有界泄漏积分器账本（记录截断的对数概率亏损）。在单个RTX PRO 6000 Blackwell GPU上运行Qwen3.8-125B（Qwen3.8-Flash-Next，512个专家，top-10）时，仅剪枝（LuckySpec-Prune）相比未剪枝的推测解码，将解码吞吐量提高了18.7-20.1%。

    arXiv:2612.19204v1 Announce Type: cross  Abstract: Speculative verification in sparse mixture-of-experts (MoE) language models activates an expanding union of distinct experts as the verification window grows, inflating device memory traffic. We introduce LuckySpec, a training-free verification framework with two modular components. First, CoPrune retains each token's top-$k_{\min}$ routed core experts, reuses window core experts at zero marginal expert-weight fetch cost, and selects residual experts by aggregate normalized routing utility with weight-sum-preserving renormalization. Second, DriftGuard optionally relaxes draft acceptance using a bidirectional protected-vocabulary mask and an $O(1)$-memory bounded leaky-integrator ledger of clipped log-probability deficits. On a single RTX PRO 6000 Blackwell GPU running Qwen3.8-125B (Qwen3.8-Flash-Next, 512 experts, top-10), pruning alone (LuckySpec-Prune) increases decode throughput by 18.7-20.1% over unpruned speculative decoding acros
    
[^193]: GAMBIT：针对效用门控自适应防御者的大语言模型协同进化多轮红队测试

    GAMBIT: Co-evolutionary Multi-turn Red Teaming of Large Language Models against a Utility-Gated Adaptive Defender

    [https://arxiv.org/abs/2612.19199](https://arxiv.org/abs/2612.19199)

    提出了 GAMBIT 框架，让多轮红队攻击者与效用门控自适应防御者在部署模型上协同进化对抗，并通过独立于搜索奖励的基准分类器和复现验证机制严格评估攻击的真实成功率。

    

    红队测试通常固定防御方案，而防御评估则固定攻击手段；在 GAMBIT 中，多轮攻击者与算子级防御者围绕一个部署中的模型协同进化。攻击者在“故障即关闭”的双裁判奖励机制下进化出结构化的对话计划；防御者则在良性效用预算约束内编辑系统提示词或在模型周围添加机制。攻击在搜索结束后由基准自身的分类器进行评分，且评分独立于搜索奖励（即基准成功率），只有在三次全新 rollout 中至少两次可复现时攻击才会被采纳（即采纳成功率）。在七个 HarmBench 目标上的单轮（one-epoch）运行中，基准成功率达 89% 至 99%，共采纳 67 至 96 个行为。在 Llama-3.1-8B 上，面对全系统防御者的最终防御，攻击者需要中位数 363 次目标模型调用（面对仅提示词防御者则为 174 次）；其采纳成功率从 83% 降至 53%，基准成功率没有显著变化，而一个从不安装……（原文摘要在此处截断）

    arXiv:2612.19199v1 Announce Type: cross  Abstract: Red teaming usually fixes the defense, and defense evaluation the attacks; in GAMBIT a multi-turn attacker and an operator-level defender co-evolve against a served model. The attacker evolves structured conversation plans under a fail-closed two-judge reward; the defender edits the system prompt or adds a mechanism around the model, within a benign-utility budget. Attacks are scored after the search by the benchmark's own classifier, outside the search's reward (the benchmark rate), and admitted only if they reproduce on two of three fresh rollouts (the admitted rate). In one-epoch runs on seven HarmBench targets the benchmark rate is 89 to 99%, with 67 to 96 behaviors admitted. On Llama-3.1-8B the attacker needed a median of 363 target calls behind the full-system defender's final defense (174 behind the prompt-only defender's); its admitted rate fell from 83 to 53%, the benchmark rate did not move significantly, and a never-installi
    
[^194]: 超越语言理解：利用UGC-NET考试评估大语言模型在旁遮普语上的语言与文学能力

    Beyond Language Comprehension: Evaluating Linguistic and Literary Competence of Large Language Models in Punjabi Using UGC-NET Examinations

    [https://arxiv.org/abs/2612.19185](https://arxiv.org/abs/2612.19185)

    本研究利用UGC-NET旁遮普语考试对五个大语言模型进行评估，发现所有模型均超过JRF分数线，其中Claude表现最佳，但模型在语言学和阅读理解方面表现优异（84-93%）而在文学与文化知识方面明显较弱（48-91%）。

    

    现有的印度语系基准主要评估语言理解和通用知识，对各个语言自身的文学与文化关注有限。本研究在闭卷条件下评估了五个大语言模型（LLMs），测试题目来自2023年至2026年间举行的五次UGC-NET旁遮普语考试，共745道题目，并使用官方答案密钥进行自动评分。Claude在每次考试中都取得最高准确率（无论单独还是并列），并在UGC旁遮普语大纲的每个单元中均表现最佳。排名在各次考试中保持稳定，且所有五个模型每次都超过了无限制初级研究奖学金（JRF）的分数线。各内容领域的表现差异显著：在旁遮普语言学和阅读理解方面准确率为84-93%，但在文学、文化和其他学科知识方面仅为48-91%，后者构成了大部分错误来源。模型间一致性和自评难度被证明是答案的有效指标。

    arXiv:2612.19185v1 Announce Type: new  Abstract: Existing Indic benchmarks primarily evaluate language understanding and general knowledge, with limited attention to the literature and culture of individual languages. This study evaluated five large language models (LLMs) under closed-book conditions on 745 questions from five UGC-NET Punjabi examinations conducted between 2023 and 2026, using the official answer keys for automated scoring. Claude achieved the highest accuracy in every examination, alone or jointly, in every unit of the UGC Punjabi syllabus. The ranking remained stable across examinations, and all five models exceeded the unreserved Junior Research Fellowship (JRF) cutoff each time. Performance diverged sharply by content: accuracy was 84-93% on Punjabi linguistics and reading comprehension but 48-91% on literature, culture and other subject knowledge, which accounted for most errors. Inter-model agreement and self-assessed difficulty proved useful indicators of answer
    
[^195]: RuqLM：小型阿拉伯语语言模型中什么在扩展？表层形式与词汇多样性饱和，实体持续性随规模增长

    RuqLM: What Scales in a Small Arabic Language Model? Surface Form and Lexical Diversity Saturate, Entity Persistence Scales

    [https://arxiv.org/abs/2612.19103](https://arxiv.org/abs/2612.19103)

    该研究从头训练了五个参数量跨越 40 倍范围的阿拉伯语小型语言模型，发现表层形式与词汇多样性随规模增大而饱和，而实体持续性（叙事一致性）随规模持续提升，并揭示了 1-5 分制 LLM 评审在语法与一致性上触及评分天花板且会系统性夸大创造力评分。

    

    TinyStories 表明，仅有几百万参数的英语语言模型就能生成流畅的故事，并且在 GPT-4 评分下，局部语法比叙事一致性更早达到平台期。这一顺序在阿拉伯语中是否成立尚不清楚：黏着词附接、性数一致以及位置正字法使得即使是表层字符串的构成都十分困难，而 1-5 分制的 LLM 评审量表在简短的合成故事上会触及评分上限。我们在固定的 7680 万 token 预算下（对 50,003 篇合成的现代标准阿拉伯语故事进行六个 epoch 的训练），从头训练了五个阿拉伯语 Transformer 语言模型，参数量跨越 40 倍范围（0.74M 至 29.89M），并用第二个随机种子重新训练了全部五个模型，同时与 token 级别的 5-gram 基线以及高学习率的 0.74M 对照模型进行比较。在 50 篇经人工评分的语料库故事上，一个 70B 的 LLM 评审对语法和一致性给出了 5.00 ± 0.00 的满分（ρ = 0.000），同时将创造力评分夸大了 1.48 分。因此，我们测量……

    arXiv:2612.19103v1 Announce Type: new  Abstract: TinyStories showed that English language models of a few million parameters generate fluent stories and, under GPT-4 grading, that local grammar plateaus earlier than narrative consistency. Whether that order holds in Arabic is less clear: clitic attachment, gender agreement, and positional orthography make even the surface string costly to form, while 1-5 LLM-judge rubrics hit a ceiling on short synthetic stories. We train five Arabic Transformer language models from scratch across a 40x parameter range (0.74M to 29.89M) on a fixed 76.8M-token budget (six epochs over 50,003 synthetic Modern Standard Arabic stories), retrain all five models from a second random seed, and compare against a token-level 5-gram baseline and a high-learning-rate 0.74M control. On 50 human-rated corpus stories, a 70B LLM judge assigns 5.00 +/- 0.00 on grammar and consistency ($\rho = 0.000$) while inflating creativity by +1.48 points. We therefore measure scal
    
[^196]: 源反演：通过语言模型内部表示寻找数据来源

    Source inversion: finding sources through internal language-model representations

    [https://arxiv.org/abs/2612.19088](https://arxiv.org/abs/2612.19088)

    该论文提出了“源反演”方法，利用语言模型的内部隐藏状态表示来识别与模型输出相关联的训练数据来源，从而回答了模型权重中编码的训练数据信息能否用于溯源这一关键问题。

    

    当语言模型被用于预测给定提示的续写内容时，并没有一种自然的机制可以让模型在回复中直接引用其训练数据。以往的研究发现，当给出部分提示时，模型往往能够几乎逐字地重新生成来自预训练数据的文本，这支持了一种观点，即模型权重中保留了大量与特定数据源相关的信息。这一发现也与将语言模型视为对训练数据进行有损压缩的观点相呼应。我们从一个简单的问题出发：如果权重中编码了关于训练数据的信息，我们能否利用它们来识别数据来源？具体而言，我们研究如何利用模型的内部表示或隐藏状态来恢复与模型对提示的响应相关联的训练数据来源。我们研究了三个基于Transformer的模型：首先，我们使用一个简单的类Llama模型来阐述我们的想法；然后，我们扩展到OLMo-2，这是一个……

    arXiv:2612.19088v1 Announce Type: cross  Abstract: When language models are used to predict continuations of a provided prompt, there is no natural mechanism to reference their training data directly in a response. Previous studies found that models are often capable of regenerating text from pre-training data almost verbatim when given a partial prompt, supporting the view that substantial source-specific information is retained in their weights. This finding correlates with a view of language models as building lossy compressions of their training data. We start with a simple question: if the weights encode information about training data, can we use them to identify sources? Concretely, we study how to use a model's internal representations or hidden states to recover training data sources associated with a model's response to a prompt. We investigate three transformer-based models. First, we use a simple, Llama-like model to explain our ideas. Then we scale up to OLMo-2, which is a
    
[^197]: OneGoal：与商业目标对齐的个性化短视频广告创作

    OneGoal: Personalized Short Video Ad Creation Aligned with Business Goals

    [https://arxiv.org/abs/2612.19085](https://arxiv.org/abs/2612.19085)

    OneGoal框架通过多模态受众建模持续捕捉观众不断演变的偏好，并结合整体业务表现与创意表达的细粒度反馈来学习营销策略，使CTR、CVR和CTCVR分别提升1.96%、0.99%和2.97%。

    

    个性化短视频广告需要将受众偏好和产品信息转化为有吸引力的创意策略。尽管近期进展改善了自动化视频制作，但如何有效地使营销决策适应不断演变的受众偏好，以及如何利用业务反馈来优化创意策略，仍然具有挑战性。我们提出了OneGoal，一个个性化短视频广告创作框架。首先，我们引入了一种多模态受众建模方法，能够从观看行为中持续捕捉对内容、呈现方式和表达方式不断演变的偏好。其次，我们开发了一个策略学习框架，将整体业务表现与创意表达的细粒度反馈相结合，从而实现更有效且更具差异化的营销策略。在线实验表明，受众偏好更新使CTR、CVR和CTCVR分别提升了1.96%、0.99%和2.97%。

    arXiv:2612.19085v1 Announce Type: cross  Abstract: Personalized short video advertising requires translating audience preferences and product information into compelling creative strategies. While recent advances have improved automated video production, effectively adapting marketing decisions to evolving audience preferences and optimizing creative strategies with business feedback remain challenging. We propose OneGoal, a framework for personalized short video advertisement creation. First, we introduce a multimodal audience modeling approach that continuously captures evolving preferences for content, presentation, and expression from viewing behavior. Second, we develop a strategy learning framework that integrates overall business performance with fine grained feedback on creative expressions, enabling more effective and distinctive marketing strategies. Online experiments demonstrate that audience preference updating improves CTR, CVR, and CTCVR by 1.96%, 0.99%, and 2.97%, respe
    
[^198]: PoliRAG-Bench：一个面向波兰语引用感知检索增强生成的多领域基准测试

    PoliRAG-Bench: A Multi-Domain Benchmark for Citation-Aware Retrieval-Augmented Generation in Polish

    [https://arxiv.org/abs/2612.19069](https://arxiv.org/abs/2612.19069)

    提出了波兰语多领域引用感知RAG评估基准PoliRAG-Bench，结合规则与LLM-as-a-Judge双轨评估机制，并揭示模型规模并不能预测RAG性能。

    

    我们提出了一个用于评估波兰语检索增强生成（RAG）系统的多领域基准测试，涵盖行政、金融、法律和百科全书等领域。该基准测试提供了横跨六个数据集的人工标注实例，每个数据集均配备支持基于规则评估和LLM-as-a-Judge评估的标注。基于规则的快速指标可以确定性地检查答案内容、引用和拒答行为，无需外部评判者。LLM-as-a-Judge指标则评估答案的正确性和简洁性，弥补了基于规则评估不足的情况。我们评估了参数量从8B到671B的十一个语言模型，发现仅凭模型规模并不能预测其性能。该基准测试填补了波兰语RAG研究的空白，是对现有信息检索和问答基准的补充。我们还提供了一个可扩展的标注模式，可适配不同的领域。

    arXiv:2612.19069v1 Announce Type: cross  Abstract: We present a multi-domain benchmark for evaluating retrieval-augmented generation (RAG) systems in Polish, covering administrative, financial, legal, and encyclopedic domains. The benchmark provides human-annotated instances across six datasets, each equipped with annotations that enable both rule-based and LLM-as-a-Judge evaluation. Fast rule-based metrics deterministically check answer content, citations, and refusal behavior without requiring an external judge. LLM-as-a-Judge metrics assess answer correctness and conciseness, covering cases where rule-based evaluation is insufficient. We evaluate eleven language models ranging from 8B to 671B parameters and find that model size alone does not predict performance. The benchmark fills a gap in Polish RAG research as a complement to existing information retrieval and question answering benchmarks. We also provide an extensible annotation schema that can be adapted to different domains 
    
[^199]: 排序而非校准：语言模型与预测市场的价格盲对比

    Sorting, Not Calibration: A Price-Blind Comparison of Language Models and Prediction Markets

    [https://arxiv.org/abs/2612.19068](https://arxiv.org/abs/2612.19068)

    在完全不知道价格信息的条件下，八个语言模型与 Polymarket 和 Kalshi 预测市场的对比显示市场胜过所有模型，且差距源于模型区分结果可能性的排序能力不足而非校准问题，同时各模型还往往一同犯错。

    

    我们将八个语言模型与 Polymarket 和 Kalshi 上的预测市场价格进行比较。该基准包含 10,536 个市场时刻，主要结果基于 4,865 个留出的主数据行。这些模型从未接触过价格或订单簿，且大多数数据行不携带新闻，因此它们掌握的信息比市场更少。市场胜过了所有模型。差距体现在排序而非校准上：模型区分可能结果与不可能结果的能力不如人群。分辨率（resolution）解释了每个模型性能缺口的 79% 至 99%，且任何单调重缩放最多只能恢复其中约五分之一；在差距最大的非体育类数据行上，最多也只能恢复五分之二。新闻能改善几乎所有模型的排序能力，但仅在新闻存在泄漏风险警告的时间窗口上显著，且从未达到市场的水平。这些模型还会同时犯错：在市场判断正确的数据行上，两个模型落在同一错误一侧的频率是随机情况的 2.7 至 4.3 倍。

    arXiv:2612.19068v1 Announce Type: cross  Abstract: We compare eight language models with prediction-market prices on Polymarket and Kalshi. The benchmark has 10,536 market moments, and the headline results use the 4,865 held-out primary rows. The models never see a price or order book, and most rows carry no news, so they work with less information than the market. The market beats every model. The gap is in sorting, not calibration: the models separate likely from unlikely outcomes less well than the crowd does. Resolution accounts for 79 to 99 per cent of each model's shortfall, and no monotone rescaling recovers more than about a fifth of it, or two fifths on the non-sports rows, where the gap is widest. News improves sorting for nearly every model, significantly only on the window whose news carries a leakage caveat, and never to the market's level. The models are also wrong together. On rows the market got right, two models land on the same wrong side 2.7 to 4.3 times as often as 
    
[^200]: 模型安全的最后一公里：定向模型修复

    The Last Mile of Model Safety: Targeted Model Repair

    [https://arxiv.org/abs/2612.19057](https://arxiv.org/abs/2612.19057)

    提出了“定向模型修复”方法，通过对现有检查点进行受控离线更新来修复单一有边界的行为缺陷，同时保证已测试通过的行为不变，并以规范评估、回归测试和证据交付支持修复结果的接受、修改或拒绝决策。

    

    一个组织可能依赖一个在能力、延迟、基础设施和工作流集成方面均满足要求的基础模型，但该模型在某一项有明确边界的行为要求上不达标。此时，组织需要修正这一失败的行为，同时不能重新打开其已经测试并批准过的其他行为。我们研究定向模型修复：对现有模型检查点进行受控的离线更新，并根据一份明确规定“什么必须改变、什么必须保持不变”的规范进行评估。我们将审计或生产环境中发现的问题转化为一个范围受限的修正，对修复后的检查点进行回归测试，并将其连同接受、修改或拒绝该修复所需的证据一并交付。我们将该工作流应用于两个选择性（selectivity）问题：多语言安全与网络安全辅助。两项修复都改善了各自的目标行为，但在其他方面产生了代价：多语言修复增加了对良性请求的过度拒绝以及确认刻板印象的回答，网络安全修复则拒绝更多合法的（请求）……

    arXiv:2612.19057v1 Announce Type: new  Abstract: An organization may depend on a foundation model that meets its requirements for capability, latency, infrastructure, and workflow integration, yet fails one bounded behavioral requirement. It then needs to correct the failed behavior without reopening behavior it has already tested and approved. We study targeted model repair: a controlled offline update to an existing checkpoint, evaluated against a specification of what must change and what must remain intact. We turn an audit or production finding into a scoped correction, regression-test the resulting checkpoint, and return it with the evidence needed to accept, revise, or reject it. We apply the workflow to two selectivity problems, multilingual safety and cybersecurity assistance. Both repairs improve their target and carry a cost elsewhere: the multilingual repair raises benign over-refusal and stereotype-confirming answers, and the cybersecurity repair refuses more legitimate se
    
[^201]: 流式口音转换的未来上下文需求：基于因果音素翻译的受控研究

    Future-Context Requirements for Streaming Accent Conversion: A Controlled Study Using Causal Phone Translation

    [https://arxiv.org/abs/2612.19050](https://arxiv.org/abs/2612.19050)

    该研究首次以因果音素翻译器为受控探针，密集扫描0–640毫秒的21个前瞻预算并分别报告算法与计算延迟，发现音素错误率随前瞻时间平滑下降且无明确拐点，并确定约340毫秒处出现饱和起点。

    

    arXiv:2612.19050v1 公告类型：新 摘要：流式外语口音转换系统通常会选定一个前瞻预算并报告单一的端到端延迟，但据我们所知，此前没有研究在分别报告算法延迟与计算延迟的同时对该预算进行密集扫描。我们以因果音素翻译器作为受控探针，在固定其他所有因素的条件下，扫描了从0到640毫秒的21个前瞻预算，并报告了五项结果。第一，音素错误率随前瞻预算每翻倍平滑下降0.045 PER（R² = 0.98），且无法定位明确的拐点：在所有坐标轴处理方式下分段拟合均为最优，但断点位置在40至180毫秒之间变动，且最窄的自举区间横跨2.6个八度。因此，我们转而基于通过刻意的固定随机种子重复实验测得的可复现性下限，识别出约340毫秒处的饱和起点，这表明在40毫秒预算下仍有45.3%的相对PER降低尚未被获取。第二，一个预先设定的假设认为元音和近音（approximants）从未来上下文中获益更多……

    arXiv:2612.19050v1 Announce Type: new  Abstract: Streaming foreign accent conversion systems choose a lookahead budget and report a single end-to-end latency, but to our knowledge no prior work densely sweeps that budget while reporting algorithmic and computational latency separately. Using a causal phone translator as a controlled probe, we sweep 21 lookahead budgets from 0 to 640 ms with every other factor held fixed, and report five results. First, phone error rate falls smoothly at -0.045 PER per doubling (R^2 = 0.98) with no locatable knee: a piecewise fit is preferred under every axis treatment, yet the breakpoint moves between 40 and 180 ms and the narrowest bootstrap interval spans 2.6 octaves. We instead identify saturation onset near 340 ms against a repeatability floor measured from deliberate fixed-seed repeats, leaving 45.3% relative PER reduction unclaimed at a 40 ms budget. Second, a pre-specified hypothesis that vowels and approximants benefit more from future context 
    
[^202]: HOJO-ASR 技术报告

    HOJO-ASR Technical Report

    [https://arxiv.org/abs/2612.19049](https://arxiv.org/abs/2612.19049)

    该论文提出基于 Qwen3-4B 大语言模型的语音识别系列模型 Hojo-ASR，采用语音编码器+Conformer适配器+LLM 架构、六阶段模块化训练流程以及基于 GRPO 的强化学习后训练，显著提升了真实场景下多语言与多方言语音识别的鲁棒性。

    

    现实场景中的多语言和多方言语音识别由于复杂的声学条件、频繁的语码转换以及非标准发音而仍然具有挑战性。我们提出了 Hojo-ASR，这是一系列语音识别模型，包括面向英语场景的 Hojo-ASR-V1，以及覆盖 10 种外语和 10 种汉语方言的多语言场景模型 Hojo-ASR-Multi-V1。Hojo-ASR 基于大语言模型构建，采用“语音编码器 + Conformer 适配器 + LLM”的架构，将细粒度声学特征提取与长程语义建模相结合。我们设计了六阶段模块化训练流程，并引入基于群组相对策略优化的强化学习进行针对性后训练，这显著提升了模型在噪声和对话条件下的鲁棒性，并将英语平均词错率从 4.89 降低到 4.46。在多语言训练中，我们纳入（摘要在此处被截断）

    arXiv:2612.19049v1 Announce Type: new  Abstract: Multilingual and multi-dialect speech recognition in real-world scenarios remain challenging due to complex acoustic conditions, frequent code-switching, and non-standard pronunciation. We present Hojo-ASR, a family of speech recognition models comprising Hojo-ASR-V1 for English-centric scenarios and HojoASR-Multi-V1 for multilingual scenarios covering 10 foreign languages and 10 Chinese dialects. Built on the Qwen3-4B large language model, Hojo-ASR adopts a Speech-Encoder + Conformer-Adapter + LLM architecture that couples fine-grained acoustic feature extraction with long-range semantic modeling. We design a six-stage modular training pipeline and introduce Group Relative Policy Optimization (GRPO) based reinforcement learning for targeted post-training, which substantially improves robustness under noisy and conversational conditions and reduces average English word-error rate from 4.89 to 4.46. For multilingual training, we incorpora
    
[^203]: 是文化还是数字？解耦大语言模型数学推理中的文化偏见与数值脆弱性

    Is It Culture or Numbers? Disentangling Cultural Bias from Numerical Fragility in LLM Mathematical Reasoning

    [https://arxiv.org/abs/2612.19048](https://arxiv.org/abs/2612.19048)

    该论文通过独立操控文化实体与数值两个维度，首次将大语言模型数学推理性能下降中的文化偏见与数值脆弱性这两种混淆因素解耦开来。

    

    大语言模型（LLM）不仅被评估其数学推理能力，还被评估这种能力是否能跨文化背景公平地泛化。近期研究报道，当标准基准被文化适配到非西方情境时，数学推理准确率会出现下降，并将这种性能退化解释为数学推理中存在文化偏见的证据。然而，文化适配往往修改的不仅仅是文化语义：替换货币、度量单位和数量可能会同时引入显著的数值扰动，这使得人们难以确定性能下降究竟是由文化因素引起，还是由问题数值结构的变化所致。对于每个问题，我们独立地操控两个维度：文化实体（包括姓名、食物、地点、货币和单位）以及由度量单位和货币转……（原文摘要在此处截断）

    arXiv:2612.19048v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly evaluated not only for their mathematical reasoning ability but also for whether this ability generalizes equitably across cultural contexts. Recent studies have reported lower mathematical reasoning accuracy when standard benchmarks are culturally adapted to non-Western settings, interpreting this degradation as evidence of cultural bias in mathematical reasoning. However, cultural adaptation often modifies more than cultural semantics: replacing currencies, measurement units, and quantities can simultaneously introduce substantial numerical perturbations, making it difficult to determine whether performance degradation is caused by culture or by changes to the numerical structure of the problem. For every problem, we independently manipulate two dimensions: cultural entities, including names, foods, locations, currencies, and units, and numerical values resulting from metric and currency tr
    
[^204]: 相关性的海市蜃楼：顶尖大语言模型基准依赖性的崩塌

    The Correlation Mirage: Benchmark Dependence Collapses for Top-Performing LLMs

    [https://arxiv.org/abs/2612.19047](https://arxiv.org/abs/2612.19047)

    该论文发现基准测试之间的相关性在顶尖大语言模型中会崩塌——即使基准间整体相关性很高，在高性能模型层面排名一致性也接近零甚至反转，其根源在于具有零尾部依赖性的非高斯依赖结构。

    

    标准的基准冗余性分析方法依赖于Spearman相关系数，这种方法隐含地假设依赖性在整个性能谱上均匀分布。通过对Open LLM排行榜v2中的4,497个模型（779个去重模型；714个独特的基础模型家族）进行基于Copula的依赖性建模，我们证明这一假设会显著失效：Spearman相关系数大于0.73的基准配对，在表现最优异的模型群体中显示出接近零甚至反转的排名一致性，条件Spearman相关系数降幅高达97%——这些发现经基础模型家族层面的聚类稳健推断验证后依然成立（三个主要基准配对中有两个的自举稳定性≥96%，Delta BIC置信区间完全高于零）。其内在机制是非高斯依赖结构：47%的基准配对遵循渐近尾部依赖性为零的Copula族，尽管其主体区间关联性很强（Delta BIC高达585），这一结果已通过无需参数假设的非参数验证得到确认。

    arXiv:2612.19047v1 Announce Type: cross  Abstract: Standard approaches to benchmark redundancy rely on Spearman correlation, which implicitly treats dependence as uniform across the performance spectrum. Using copula-based dependence modeling on 4,497 models (779 deduplicated models; 714 unique base-model families) from the Open LLM Leaderboard v2, we show this assumption fails dramatically: benchmark pairs correlating at rho_S > 0.73 show near-zero or reversed ranking agreement among top-performing models, with conditional Spearman reductions of up to 97% findings that hold after cluster-robust inference at the base-model-family level (>=96% bootstrap stability for two of three headline pairs, Delta BIC CIs entirely above zero). The mechanism is non-Gaussian dependence structure: 47% of benchmark pairs follow copula families with zero asymptotic tail dependence despite strong bulk association (Delta BIC up to 585), confirmed by nonparametric validation requiring no parametric assumpti
    
[^205]: 预训练损失景观可预测指令微调与量化大语言模型的下游任务性能

    Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models

    [https://arxiv.org/abs/2612.18699](https://arxiv.org/abs/2612.18699)

    本文通过系统实证研究发现，预训练损失的局部损失景观（而非损失数值本身）能在很大程度上预测指令微调与量化后大语言模型的下游任务表现。

    

    缩放定律能够可靠地预测大语言模型（LLM）的预训练损失。但在部署之前，模型通常会经历后训练对齐和量化，这一过程会在参数空间中引入显著漂移，导致下游任务性能出现高度变异，而这种变异与漂移后的预训练损失并不相关。这使得后训练对齐之后的模型量化结果在实践中高度不可预测，从可预测的缩放规律退化为反复的试错。本文探究预训练损失的测量是否包含关于指令微调和量化后的LLM在下游任务上表现如何的额外信息。通过一项系统的实证研究，我们表明，尽管预训练损失数值本身无法解释下游任务性能，但局部损失景观却能在相当高的程度上做到这一点。我们的发现暗示存在一种隐性的、却易于（获取的）……（摘要截断）

    arXiv:2612.18699v1 Announce Type: new  Abstract: Scaling laws reliably predict pretraining loss of large language models (LLMs). But before deployment, they are often subject to post-training alignment and quantization, which is known to introduce substantial drifts in parameter space, leading to high variability in downstream task performances uncorrelated with the drifted pretraining loss. This makes the outcome of model quantization after post-training alignment highly unpredictable in practice, regressing from predictable scaling back to repetitive trial-and-error. Here we ask whether measurements of pretraining loss contained extra information about how well instruction-tuned and quantized LLMs would perform in downstream tasks. By means of a systematic empirical study, we show that, though the pretraining loss value itself does not explain downstream task performances, the local loss landscape, to a notably high degree, does. Our findings suggest the existence of implicit, yet ea
    
[^206]: 超越训练深度的拒答：循环语言模型中的表征-行为解离

    Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models

    [https://arxiv.org/abs/2612.18672](https://arxiv.org/abs/2612.18672)

    循环语言模型在深度外推时出现拒答表征与行为的解离——拒答信息仍可线性解码但行为已失效，且仅恢复线性可分性远不足以恢复拒答行为。

    

    循环语言模型通过深度外推实现了测试时的计算扩展，但安全对齐能否泛化到训练深度之外仍不清楚。我们发现拒答表征与拒答行为之间存在根本性的解离：即使连贯的拒答行为已经崩溃，区分有害请求与良性请求的信息仍可保持线性可解码，而生成退化使得行为失败被低攻击成功率所掩盖。我们的分析识别出两个促成机制：拒答方向在线性可分性大幅丧失之前发生旋转，以及拒答坐标与其正交补空间之间的双向耦合。值得注意的是，在Ouro-1.4B模型中，恢复最终循环处的线性可分性仅能恢复不到四分之一的丢失的有效拒答率。为研究在整个循环计算过程中保留拒答坐标能否恢复拒答行为，我们……

    arXiv:2612.18672v1 Announce Type: cross  Abstract: Looped language models enable test-time compute scaling through depth extrapolation, but whether safety alignment generalizes beyond the training depth remains unclear. We find a fundamental dissociation between refusal representations and refusal behavior: information distinguishing harmful from benign requests can remain linearly decodable even when coherent refusal breaks down, with generation degeneration masking behavioral failure behind low attack success rates. Our analysis identifies two contributing mechanisms: rotation of the refusal direction before substantial loss of linear separability, and bidirectional coupling between the refusal coordinate and its orthogonal complement. Notably, restoring linear separability at the final loop recovers less than a quarter of the lost effective refusal rate in Ouro-1.4B. To investigate whether preserving the refusal coordinate throughout recurrent computation can recover behavior, we in
    
[^207]: DAG-KBQA：基于有向无环图拓扑的知识库问答逻辑形式生成与检索

    DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology

    [https://arxiv.org/abs/2612.17493](https://arxiv.org/abs/2612.17493)

    提出DAG-KBQA框架，利用逻辑形式固有的有向无环图拓扑结构来分解语义解析生成过程并实现局部化关系检索，从而提升复杂知识库问答的性能。

    

    知识库问答日益依赖大语言模型来生成可执行的逻辑形式（LF），然而现有的语义解析流程仍然主要将逻辑形式视为扁平的标记序列，并通过宽泛的全局搜索来检索关系。这种不匹配削弱了复杂逻辑形式的生成能力，并造成了庞大且充满噪声的检索空间。我们提出DAG-KBQA，这是一个拓扑感知框架，利用逻辑形式固有的有向无环图（DAG）结构来同时服务于生成和检索。DAG引导的逻辑形式生成在统一指令微调下将语义解析分解为源节点识别和逻辑形式结构构建两个步骤，减轻了在单个序列中生成嵌套逻辑的负担。随后，基于DAG的拓扑检索通过遍历生成的逻辑形式拓扑结构，并将每个检索步骤限制在局部1跳邻域内，以结构化方式替代全局组合搜索来落实关系……

    arXiv:2612.17493v1 Announce Type: new  Abstract: Knowledge Base Question Answering (KBQA) increasingly relies on Large Language Models (LLMs) to generate executable logical forms (LFs), yet existing semantic parsing pipelines still treat LFs largely as flat token sequences and retrieve relations through broad global searches. This mismatch weakens complex LF generation and creates large, noisy retrieval spaces. We propose DAG-KBQA, a topology-aware framework that exploits the intrinsic Directed Acyclic Graph (DAG) structure of LFs for both generation and retrieval. DAG-Guided LF Generation decomposes semantic parsing into source node identification and LF structure construction under unified instruction tuning, reducing the burden of generating nested logic in a single sequence. DAG-Based Topological Retrieval then grounds relations by traversing the generated LF topology and restricting each retrieval step to local 1-hop neighborhoods, replacing global combinatorial search with struct
    
[^208]: 面向离线个人助手的 Whisper 在设备端适配东非口音英语

    On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant

    [https://arxiv.org/abs/2612.17480](https://arxiv.org/abs/2612.17480)

    该论文提出一种两阶段适配方案，先让轻量级 Whisper 模型适应东非口音英语、再在手机端为个人用户进行 LoRA 个性化适配，在大幅降低口音英语词错误率的同时，通过将更新减半避免了标准英语性能的遗忘。

    

    主要在西方英语上训练的语音识别器在处理东非口音英语时会产生大量错误，而离线手机助手无法通过更大的模型来解决这一问题。我们分两步对仅支持英语的 Whisper tiny、base 和 small 模型进行适配：先适配口音，再适配个人用户，其中第二步在手机上运行。在 AfriSpeech-200 的东非子集（涵盖八种口音、83 名未见过的测试说话人）上，我们报告了会改变结论的数据集问题：跨数据集分割重复的录音、参考文本中遗漏的朗读标点符号以及粘连的单词。在 whisper-small.en 上使用 LoRA 适配器将词错误率从 0.279 降至 0.169，优于对 whisper-medium 的全量微调，但会使 LibriSpeech 上的错误率从 0.036 升至 0.055；在合并前将更新幅度减半可消除这种遗忘现象，并将口音错误率进一步降至 0.153。对于用户而言，助手通过五分钟的朗读句子采集用户声音并训练个性化适配（摘要原文在此处被截断）。

    arXiv:2612.17480v1 Announce Type: cross  Abstract: Speech recognisers trained mostly on Western English make many errors on East African accented English, and offline phone assistants cannot fix this with larger models. We adapt English-only Whisper tiny, base and small models in two steps, first to the accent and then to the individual user, and run the second step on the phone. On the East African subset of AfriSpeech-200 (eight accents, 83 unseen test speakers) we report dataset issues that change conclusions: recordings duplicated across splits, read-aloud punctuation that the references omit, and glued words. A LoRA adapter on whisper-small.en lowers word error rate from 0.279 to 0.169, better than a full fine-tune of whisper-medium, but raises LibriSpeech error from 0.036 to 0.055; halving the update before merging removes the forgetting and lowers accented error to 0.153. For the user, the assistant enrols the voice from five minutes of read sentences and trains a personal adapt
    
[^209]: GUI 智能体该用截图记忆还是文本记忆？公开基准几乎从不测试像素何时真正重要

    Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter

    [https://arxiv.org/abs/2612.16433](https://arxiv.org/abs/2612.16433)

    该研究审计了 14 个公开 GUI 智能体基准共 5,152 个任务，发现它们几乎从不真正测试像素记忆，现有截图记忆方法的优势来自轨迹上下文而非像素本身；而在作者提出的成对不可恢复视觉任务套件上，截图显著优于 OCR 和无关屏幕，说明公开基准的分数无法判断截图何时真正胜过文本。

    

    公开的图形用户界面（GUI）智能体基准几乎从不测试“像素记忆”——即在视觉对象离开屏幕后记住它当时外观的能力，因此基准分数无法判断昂贵的截图何时能胜过文本。只有当一个视觉对象无法被重新打开、且当时记录的任何文本都不足以满足需求时，一个任务才算真正测试像素记忆。通过审计 14 个基准中的 5,152 个任务，我们发现 MemU-Bench 之外的所有视觉对象都可以被重新打开；即便在 MemU-Bench 内部，其五个不可恢复的视觉任务中也没有一个能保持相对于前沿任务无关描述的像素优势。尽管如此，一个已发表的截图记忆方法DualMem）在 AndroTMem 上确实优于文本描述，但我们证明这一优势来自轨迹上下文而非对象像素——加入带注释的更早屏幕相比仅用邻近步骤并无额外收益。相比之下，在我们构建的成对不可恢复视觉对象套件（通过绘制或拍摄得到）上，截图的得分远高于 OCR 和无关屏幕，而 DualMem 的检索……（原文摘要在此处被截断）

    arXiv:2612.16433v1 Announce Type: cross  Abstract: Public graphical user interface (GUI) agent benchmarks almost never test pixel memory, remembering how a visual item looked once off screen, so scores cannot tell when costly screenshots beat text. A task tests pixel memory only when a visual item cannot be reopened and no text recorded at the time suffices. Auditing 5,152 tasks across 14 benchmarks, we find that every visual item outside MemU-Bench can be reopened; even within MemU-Bench, none of its five unrecoverable visual tasks keeps a pixel advantage over frontier task-blind captions. Still, a published screenshot memory (DualMem) beats captions on AndroTMem. We show this gain reflects trajectory context rather than item pixels, with annotated earlier screens adding nothing over nearby steps. By contrast, on our paired suite of unrecoverable visual items, drawn or photographed, screenshots far outscore optical character recognition (OCR) and unrelated screens, and DualMem's retri
    
[^210]: DecisionScore：探索用于摘要评估的决策模型

    DecisionScore: Exploring Decision Models for Summarization Evaluation

    [https://arxiv.org/abs/2612.15773](https://arxiv.org/abs/2612.15773)

    本文提出Decision-as-a-Judge新范式，利用决策模型对摘要的忠实度和覆盖率进行评估，在API成本仅为G-Eval的1/70的情况下超越所有基线，同时提供仅需单次前向传播的统一2B参数本地评估器。

    

    自动摘要评估中两种广泛使用的方法分别是基于预训练语言模型（PLM）的评估器和基于提示的大语言模型（LLM）裁判。前者高效但灵活性有限，后者灵活但成本高昂。近期的决策模型建立在LLM的语言理解和指令遵循能力之上，并针对决策任务进行了专门的后训练，无需自回归生成即可直接返回答案概率。在本工作中，我们提出了Decision-as-a-Judge（决策即裁判），一种新的摘要评估范式。我们的框架DecisionScore探索了在零样本和微调两种设置下使用决策模型进行忠实度和覆盖率评估。DecisionScore-ZS在整体忠实度上超越了所有基线方法，而其估计的API成本仅为G-Eval的1/70。DecisionScore-FT则提供了一个统一的2B参数本地评估器，每个摘要仅需一次前向传播即可完成评估。

    arXiv:2612.15773v1 Announce Type: new  Abstract: Two widely used approaches to automatic summarization evaluation are pre-trained language model (PLM)-based evaluators and prompted large language model (LLM) judges. The former are efficient but often limited in flexibility, while the latter are flexible but costly. Recent decision models build on the language understanding and instruction-following capabilities of LLMs and are specifically post-trained for decision-making. They directly return answer probabilities without autoregressive generation. In this work, we introduce Decision-as-a-Judge, a new paradigm for summarization evaluation. Our framework, DecisionScore, explores decision models for faithfulness and coverage evaluation in zero-shot and fine-tuned settings. DecisionScore-ZS outperforms all baselines in overall faithfulness at an estimated API cost as low as 1/70 of G-Eval's. DecisionScore-FT provides a unified 2B local evaluator that requires only one forward pass per sum
    
[^211]: 在32 GB主机内存上服务2350亿参数混合专家模型的容量定律：消费级SSD上的路由轨迹与并集需求

    Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD

    [https://arxiv.org/abs/2612.15529](https://arxiv.org/abs/2612.15529)

    该研究通过O_DIRECT从消费级SSD流式加载专家权重，在仅32 GB内存的桌面机上成功运行2350亿参数的MoE大模型，并发布94层路由轨迹，证明4-token窗口内唯一专家的并集需求（约19个）超过缓存容量，从而揭示了缓存与预取无法消除访存瓶颈的“容量定律”。

    

    Qwen3-235B-A22B存储了2350亿参数，每个token激活约220亿参数。以4位GGUF格式存储时，模型检查点大小为133 GB——超过了32 GB桌面电脑的内存容量。我们在一台Windows/WSL2工作站上（RTX 3070 8 GB空闲；仅使用CPU的llama.cpp）通过O_DIRECT方式从NVMe流式加载MoE专家来运行该模型。在ext4 VHDX上，3.5/10/16 MB随机O_DIRECT QD8读取的速度为2.34-2.37 GB/s。使用8槽专家缓存的CPU解码速度为0.29 tok/s；一个仍能装进21 Gi WSL内存的12槽缓存达到0.38 tok/s（峰值RSS为16.70 GiB）。完全使用CPU mmap则在分配105 GB CPU_REPACK缓冲区时失败。我们发布了94层top-8路由轨迹（4 x 2048个token）。4-token窗口内的平均唯一专家数为U(4)=18.98，因此平均唯一需求超过了16个槽位（朴素的k=4策略仍能在23%的16槽窗口内装下）。相同的滞后1步专家集合仅在0.26%的时间里出现；8槽准入上限的平均准入长度T=1.003。因果性滞后2步预取在……上恢复了0%的LRU-OPT差距（摘要在此处截断）。

    arXiv:2612.15529v1 Announce Type: cross  Abstract: Qwen3-235B-A22B stores 235B parameters and activates about 22B per token. In 4-bit GGUF form the checkpoint is 133 GB -- larger than a 32 GB desktop's RAM. We serve it on one Windows/WSL2 workstation (RTX 3070 8 GB idle; CPU-only llama.cpp) by streaming MoE experts from NVMe with O_DIRECT. Random 3.5/10/16 MB O_DIRECT QD8 reads on the ext4 VHDX measure 2.34-2.37 GB/s. CPU decode with an 8-slot expert cache is 0.29 tok/s; a 12-slot cache that still fits in 21 Gi of WSL RAM reaches 0.38 tok/s (peak RSS 16.70 GiB). Full CPU mmap dies allocating a 105 GB CPU_REPACK buffer.   We release 94-layer top-8 routing traces (4 x 2048 tokens). Mean unique experts over a 4-token window is U(4)=18.98, so mean unique demand exceeds 16 slots (naive k=4 still fits 23% of 16-slot windows). Identical lag-1 expert sets occur 0.26% of the time; an 8-slot admission cap has mean admitted length T=1.003. Causal lag-2 prefetch recovers 0% of the LRU-OPT gap on t
    
[^212]: HyperLean：学习从多语料库Lean 4证明超图中进行提取与组合

    HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs

    [https://arxiv.org/abs/2612.15368](https://arxiv.org/abs/2612.15368)

    HyperLean构建了一个统一的多语料库Lean 4证明超图、分层数据集索引和超图引导的训练框架，通过严格的防泄漏数据划分和拓扑依赖锥微调方法，为研究级神经定理证明提供了大规模高质量资源。

    

    来自Google DeepMind、OpenAI、Anthropic和Teorth新开源的研究级Lean 4形式化项目，将神经定理证明推向了超越自包含竞赛问题的领域，然而原始代码库仍然缺乏分层结构、部分被未完成的证明所污染，并被扁平化为孤立的文件。我们提出HyperLean，这是一个统一的多语料库Lean 4与-或（AND-OR）证明超图、分层数据集索引以及超图引导的训练框架，涵盖72个代码库构建（包含1724万个声明和1.643亿条证明-前提记录）。我们构建了冻结的整篇论文级别的数据划分（训练集、验证集、测试集以及实时审计的开放猜想集），包含完整的来源信息、领域、跳数深度、难度以及统一的sorry/公理污染标签，同时发布了严格无泄漏的训练图和完整的研究图。基于此超图，我们在四阶段规范化Lean 4内核和声明式验证机制下，研究了在Qwen3-8B模型上进行的受控拓扑依赖锥监督微调（摘要在此处截断）

    arXiv:2612.15368v1 Announce Type: new  Abstract: Newly open-sourced research-level Lean 4 formalizations from Google DeepMind, OpenAI, Anthropic, and Teorth move neural theorem proving beyond self-contained competition problems, yet raw repositories remain unstratified, partially tainted by unfinished proofs, and flattened into isolated files. We introduce HyperLean, a unified multi-corpus Lean 4 AND-OR proof hypergraph, stratified dataset index, and hypergraph-guided training framework spanning 72 repository builds (17.24M declarations and 164.3M proof-premise records). We construct frozen whole-paper splits (train, val, test, and live-audited open_conjectures) with full provenance, domain, hop-depth, difficulty, and uniform sorry/axiom taint tags, releasing both a strictly leak-free training graph and a complete research graph. Over this hypergraph, we study controlled topological dependency-cone supervised fine-tuning on Qwen3-8B under a four-stage canonical Lean 4 kernel and declar
    
[^213]: 重新思考视觉语言模型权重剪枝的校准：源选择、数据流设计与模块特异性敏感性

    Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity

    [https://arxiv.org/abs/2612.15336](https://arxiv.org/abs/2612.15336)

    该论文首次系统研究了视觉语言模型权重剪枝中校准数据“选什么”与“怎么用”这一被忽视的设计空间，发现任务匹配并不能作为可靠的校准数据源选择标准，并揭示了数据流设计与模块特异性敏感性对剪枝效果的关键影响。

    

    权重剪枝为在资源受限条件下部署视觉语言模型（VLM）提供了一种有效手段。然而，现有方法通常依赖固定的校准数据集以及跨异构模块共享的多模态前向数据流，使得校准数据的优化潜力在很大程度上未被探索。在这项工作中，我们首次对这一被忽视的设计空间进行了系统性研究，并探讨了两个基本问题：应当使用什么样的校准数据，以及如何在异构的VLM模块间使用这些数据？具体而言，我们在五个VLM骨干网络（涵盖冻结语言模型与多模态适配语言模型）、多个代表性剪枝方法家族以及四个评估基准上，确立了三项关键发现。第一，任务匹配是一种不可靠的校准数据源选择启发式方法，输入表示与评估数据的接近程度并不能预测剪枝后的激活保真度。第二，联合式与分解式……（原文摘要在此处截断，后续内容缺失）

    arXiv:2612.15336v1 Announce Type: cross  Abstract: Weight pruning provides an effective means of deploying vision-language models (VLMs) under resource constraints. However, existing methods typically rely on a fixed calibration dataset and a shared multimodal forward stream across heterogeneous modules, leaving the optimization potential of calibration data largely unexplored. In this work, we present the first systematic study of this overlooked design space and explore two fundamental questions: what calibration data should be used, and how should it be used across heterogeneous VLM modules? Specifically, across five VLM backbones spanning frozen and multimodally adapted language models, representative pruning families, and four evaluation benchmarks, we establish three key findings. First, task matching is an unreliable calibration-source heuristic. Input-representation proximity to the evaluation data does not predict post-pruning activation fidelity. Second, joint and factorized 
    
[^214]: Vectaix C1：紧凑型双语化学推理、校准验证与预算最优的多模型融合

    Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion

    [https://arxiv.org/abs/2612.14710](https://arxiv.org/abs/2612.14710)

    Vectaix C1是一系列0.75B至8.95B参数的开放权重中英双语化学推理模型，通过四阶段训练流水线（化学继续预训练、混合思维SFT、可验证GRPO与温度校准验证）实现了推理轨迹4.3-4.7倍的压缩和高精度校准验证能力。

    

    我们推出了Vectaix C1，这是一个开放权重的紧凑型中英双语化学推理模型与校准验证器家族，参数规模从0.75B到8.95B不等，包括Vectaix C1 Pro（8.95B）、Vectaix C1（4.21B）、Vectaix C1 Lite（0.75B）、校准验证器Vectaix C1 Decision（4.21B），以及从头训练的1.01B稠密Llama对照模型Vectaix C1 Exp。在双语Aho-Corasick污染审计的保障下，Vectaix C1执行了四阶段全参数流水线：包含12%双语STEM数据回放的3.3798亿token化学领域继续预训练；基于18,008个双语化学及奥赛问题的ChatML混合思维监督微调（SFT）；跨21个确定性定量化学生成器的难例挖掘可验证GRPO强化学习；以及事后温度校准验证，达到T* = 3.4327、ECE = 0.0251、AUROC = 0.9531、ABSTAIN F1 = 1.0000。领域专业化使推理轨迹压缩4.3至4.7倍，平均降至324-352个token，截断率低于0.5%。

    arXiv:2612.14710v1 Announce Type: new  Abstract: We introduce Vectaix C1, an open-weight family of compact English and Chinese chemistry reasoning models and calibrated verifiers spanning 0.75B to 8.95B parameters: Vectaix C1 Pro (8.95B), Vectaix C1 (4.21B), Vectaix C1 Lite (0.75B), the calibrated verifier Vectaix C1 Decision (4.21B), and the 1.01B from-scratch Dense Llama control Vectaix C1 Exp. Guarded by bilingual Aho-Corasick contamination auditing, Vectaix C1 executes a four-stage full-parameter pipeline: 337.98M-token Chemistry Continued Pretraining with 12% bilingual STEM replay, ChatML Hybrid-Thinking SFT on 18,008 bilingual chemistry and olympiad problems, hard-mined verifiable GRPO across 21 deterministic quantitative chemistry generators, and post-hoc temperature-calibrated verification reaching T* = 3.4327, ECE = 0.0251, AUROC = 0.9531, and ABSTAIN F1 = 1.0000.   Specialization compresses reasoning traces by 4.3x to 4.7x down to 324-352 mean tokens with under 0.5% truncatio
    
[^215]: 稀疏MoE预训练中的泊松核注意力初始化

    Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

    [https://arxiv.org/abs/2612.12933](https://arxiv.org/abs/2612.12933)

    该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。

    

    稀疏混合专家架构显著提升了语言模型的扩展能力，但在AdamW优化器下，随着专家稀疏度的增长，浅层中的路由专家在预训练早期就被观察到停止更新并逐渐萎缩。我们提出了一种基于泊松核的简单、无需超参数的多尺度注意力初始化方法来解决这一问题。在标准旋转位置注意力下，我们的方法利用RoPE的频率层级，将旋转query-key偏置初始化为跨各注意力头的局部到全局回看窗口，并重新缩放每个注意力头的输出投影，使其匹配均匀注意力的初始方差。在一个5B参数、每个token激活512个路由专家中8个的MoE模型上，我们的初始化方法分别比标准初始化、局部卷积和辅助损失基线少使用39%、26%和18%的token，即达到了20k步时的验证损失。该方法还能激活所有层的注意力，在不改变原有机制的情况下使浅层专家保持活跃学习。

    arXiv:2612.12933v1 Announce Type: cross  Abstract: Sparse Mixture-of-Experts (MoE) architectures substantially improve language model scaling, but routed experts in shallow layers are observed to stop updating and shrink early in pretraining as expert sparsity grows under AdamW. We address this issue with a simple, hyperparameter-free multi-scale attention initialization based on the Poisson kernel. Given standard rotary attention, our method initializes rotary query-key biases via RoPE's frequency hierarchy into local-to-global lookback windows across heads, and rescales each head's output projection to match the initial variance of uniform attention. On a 5B-parameter MoE activating 8 of 512 routed experts per token, our initialization reaches the 20k-step validation loss of standard, local-convolution, and auxiliary-loss baselines using 39%, 26%, and 18% fewer tokens, respectively. It also activates attention across all layers and keeps shallow experts actively learning without alte
    
[^216]: HarnessNet：从工程化框架到统一的神经反馈控制

    HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control

    [https://arxiv.org/abs/2612.12582](https://arxiv.org/abs/2612.12582)

    HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。

    

    arXiv:2612.12582v1 公告类型：cross 摘要：一个LLM智能体不仅由其语言模型塑造，还由运行它的框架所塑造：即决定模型看到什么上下文、哪些提议的命令被执行、何时再次调用模型以及何时停止的控制逻辑。这些决策对于长时程智能体的性能至关重要，然而现有的框架通常是手工工程设计的，或通过对框架程序进行搜索而获得，并且在部署后保持固定不变。我们提出了HarnessNet，一种在保持LLM冻结的同时学习框架的神经反馈控制器。在每一步，HarnessNet读取交互历史并发出一个可执行的控制指令：请求LLM、执行先前提出的命令、读取环境输出，或结束。这些控制指令可以引用先前的回复或观察结果，而不是重新生成它们，从而使长输出能够被精确复用。该控制器首先被训练以模仿一个工程化框架，然后从任务……（摘要在此处截断）

    arXiv:2612.12582v1 Announce Type: cross  Abstract: An LLM agent is shaped not only by its language model, but also by the harness that runs it: the control logic that decides what context the model sees, which proposed commands are executed, when to call the model again, and when to stop. These decisions are central to long-horizon agent performance, yet existing harnesses are typically hand-engineered or obtained through search over harness programs, and remain fixed after deployment. We introduce HarnessNet, a neural feedback controller that learns the harness while keeping the LLM frozen. At each step, HarnessNet reads the interaction history and emits one executable control: request the LLM, execute a previously proposed command, read an environment output, or finish. Controls can reference earlier replies or observations instead of regenerating them, allowing long outputs to be reused exactly. The controller is first trained to imitate an engineered harness, then improved from tas
    
[^217]: 大语言模型多轮指令遵循中的约束生命周期跟踪

    Constraint Lifecycle Tracking for Multi-Turn Instruction Following in Large Language Models

    [https://arxiv.org/abs/2612.12404](https://arxiv.org/abs/2612.12404)

    提出CLIF——一个无需训练的框架，将多轮指令遵循形式化为约束生命周期跟踪问题，通过显式跟踪每个约束的话题范围与生命周期状态，使LLM能够准确判断历史约束对当前响应是否仍然适用。

    

    多轮指令遵循对于构建可靠的基于大语言模型（LLM）的助手至关重要。然而，当用户需求在对话轮次和话题之间持续存在、发生变化或不再适用时，助手必须判断哪些历史约束对当前响应仍然有效。现有方法通常依赖拼接的历史记录、检索到的上下文或轮次级关系，将历史需求的有效性判定留给模型的隐式推断。其结果是，大语言模型可能忽略长距离约束、错误地遵循过时的指令，或从无关话题中继承约束。因此，我们将多轮指令遵循形式化为约束生命周期跟踪问题，并提出CLIF——一个无需训练的框架，它显式跟踪每个约束的话题范围与生命周期状态，使响应生成能够由当前适用的约束来引导。CLIF包含三个关键模块：(1) 轮次级……

    arXiv:2612.12404v1 Announce Type: new  Abstract: Multi-turn instruction following is essential for reliable LLM-based assistants. However, when user requirements persist, change, or cease to apply across dialogue turns and topics, an assistant must determine which historical constraints remain valid for the current response. Existing methods often rely on concatenated history, retrieved context, or turn-level relations, leaving the validity of historical requirements to implicit model inference. As a result, LLMs may overlook long-distance constraints, incorrectly follow obsolete instructions, or inherit constraints from unrelated topics. We therefore formulate multi-turn instruction following as a constraint lifecycle tracking problem and propose CLIF, a training-free framework that explicitly tracks each constraint's topic scope and lifecycle state, enabling response generation to be guided by the currently applicable constraints. CLIF consists of three key modules: (1) Turn-level Se
    
[^218]: LoopDistill：面向循环语言模型的学生感知知识蒸馏

    LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models

    [https://arxiv.org/abs/2612.12385](https://arxiv.org/abs/2612.12385)

    LoopDistill 提出了一种学生感知的知识蒸馏框架，利用循环语言模型在不同循环深度生成的推理轨迹构建针对各深度的监督目标，从而解决了传统蒸馏中教师轨迹监督不均匀、中间循环缺乏推理监督的问题。

    

    循环语言模型通过重复应用共享的 Transformer 块来增加有效深度，为推理提供了一种参数高效的方法。虽然知识蒸馏为进一步增强其推理能力提供了一种有前景的途径，但传统蒸馏方法并未显式考虑其循环计算特性。特别是，不同循环深度处的读出层可以生成具有不同长度和结构的推理轨迹。因此，单一的教师轨迹可能在各循环之间提供不均匀的监督，而仅训练最终读出层则会使中间循环缺乏直接的推理监督。我们提出了 LoopDistill，这是一种学生感知的蒸馏框架，它利用在选定循环深度处生成的轨迹来构建针对特定深度的监督目标。每个被选中的循环都由一个与其自身推理行为相适应的目标进行监督，而最终循环……（原文摘要在此处截断）

    arXiv:2612.12385v1 Announce Type: new  Abstract: Looped language models (LoopLMs) increase effective depth by repeatedly applying shared Transformer blocks, offering a parameter-efficient approach to reasoning. While knowledge distillation provides a promising way for further enhancing their reasoning capabilities, conventional distillation does not explicitly account for their recurrent computation. In particular, readouts at different recurrent depths can generate reasoning trajectories with different lengths and structures. A single teacher trajectory may therefore provide uneven supervision across loops, while training only the final readout leaves intermediate loops without direct reasoning supervision. We introduce LoopDistill, a student-aware distillation framework that leverages trajectories generated at selected recurrent depths to construct depth-specific supervision targets. Each selected loop is supervised with a target adapted to its own reasoning behavior, while final-loo
    
[^219]: 模仿会引入教师的错误；选择则会强化学生自身的错误

    Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own

    [https://arxiv.org/abs/2612.11691](https://arxiv.org/abs/2612.11691)

    该论文提出以教师的错误作为“示踪剂”来追踪模型间知识传递，并证明模仿式学习（如蒸馏）会以权重 $1-p$ 引入教师独有的、学生从未犯过的错误，而基于学生自身样本选择的学习方法只会强化学生已有的错误倾向，不会带来新错误。

    

    当一个模型向另一个模型学习时，它们之间究竟传递了什么？正确答案无法回答这个问题，因为一个被导入的答案看起来与学生本来就会给出的答案没有区别。而教师的错误可以回答：每个错误都是一个来源明确的“示踪剂”。我们追踪教师的自然错误经过三条后训练路径（蒸馏教师的推理过程、在学生自身达到教师答案的样本上进行微调、以及以这些答案作为奖励的强化学习），并在其训练问题的新版本上测试每个错误，同时与标签正确的随机化孪生问题作对照。一个量贯穿组织了所有结果：学生已经给出某个标签的概率 $p$。我们证明，模仿以权重 $1-p$ 引入一个标签，在学生从未给出该标签的地方引入最困难；而任何在学生自身样本中进行选择的学习者，其引入权重在 $p=0$ 处趋于消失。因此，蒸馏会导入学生从未犯过的错误。

    arXiv:2612.11691v1 Announce Type: cross  Abstract: When one model learns from another, what crosses between them? Correct answers cannot say, because an imported answer looks like one the student already knew. A teacher's mistakes can: each is a tracer with a known owner. We follow teachers' natural mistakes through three routes of post-training (distilling the teacher's reasoning, fine-tuning on the student's own samples that reach the teacher's answers, and reinforcement learning rewarded by those answers) and test each mistake on new versions of its training problem, against a randomized twin whose label is correct. One quantity organizes the results: the probability $p$ with which the student already gives a label. We prove that imitation pulls a label with weight $1-p$, hardest where the student never gives it, while every learner that selects among the student's own samples pulls with a weight that vanishes at $p=0$. Distillation therefore imports mistakes the student never made.
    
[^220]: 超越语音活动检测：基于真实用户对话的全双工语音交互鲁棒轮次预测

    Beyond Voice Activity: Robust Turn-Taking Prediction for Full-Duplex Speech Interaction with Real User Conversations

    [https://arxiv.org/abs/2612.10891](https://arxiv.org/abs/2612.10891)

    该论文提出RoCS-Turn模型，通过融合用户对话上下文与声学特征，解决了全双工语音交互中轮次预测过度依赖声学线索、在真实用户场景下性能严重下降的问题，并构建了基于真实交互数据的训练流水线。

    

    无缝的语音交互需要模型根据用户的对话内容和语音线索来判断应该继续聆听还是接管发言。一个即插即用的流式状态预测模块可以在保留智能能力的同时实现全双工语音交互。然而，我们在真实用户录音上的评估表明，现有方法过度依赖声学线索，且与真实对话习惯不匹配，导致在现实应用场景中性能严重恶化。为解决这一局限，我们提出了RoCS-Turn，一个将用户对话上下文与当前声学特征相融合的预测模型，以实现有效的对话状态预测。通过精心设计的数据收集和具备因果意识的交互状态标注，我们建立了一套从真实交互中生成训练数据的流水线。为获得准确的上下文信息，我们进一步引入了交错多流适配机制，以在每160ms的步长上实现稳定预测。

    arXiv:2612.10891v1 Announce Type: new  Abstract: Seamless speech interaction requires determining whether a model should listen or take over based on the user's dialogue content and speech clues. A plug-and-play streaming state prediction module enables full-duplex speech interaction while preserving the intelligent capabilities. However, our evaluation on real user recordings reveals an excessive reliance on acoustic cues and mismatch with conversational norms, resulting in severe deterioration in real-world applications. To address this limitation, we propose RoCS-Turn, a prediction model that integrates user dialogue context with current acoustic features to enable effective dialogue state prediction. Through careful data collection and causality-aware interaction-state annotation, we establish a pipeline for producing training data from real-world interactions. For accurate context, we further integrate staggered multi-stream adaptations to enable stable prediction at each 160ms st
    
[^221]: IPD：面向在线领域自适应的迭代式提示蒸馏

    IPD: Iterative-Prompt Distillation for Online Domain Adaptation

    [https://arxiv.org/abs/2612.10844](https://arxiv.org/abs/2612.10844)

    提出迭代式提示蒸馏（IPD），一种输入端在线学习方法，通过维护不断演化的引导状态、仅在学生出错时调用冻结教师模型，并将经验证的纠错蒸馏进 LoRA 适配器，实现微调前的轻量级领域自适应。

    

    提示优化在输入端细化指令，同时保持模型权重冻结，但会在推理时增加提示开销；而输出端的在线强化学习（如群体相对策略优化 GRPO）虽能根据结果奖励更新权重，却固定了提示且需要多样本推演。我们提出迭代式提示蒸馏（IPD），这是一种用于微调前轻量级领域自适应的输入端在线学习方法。IPD 维护一个不断演化的引导状态，包括跨任务规则、任务提示和已解决示例，定期在小规模开发集上验证教师模型快照与引导编辑，并仅在学生模型出错时选择性地调用冻结的引导式教师模型。经验证的纠错结果通过三项 KL 目标函数蒸馏进 LoRA 适配器中，部署时则丢弃所有引导。在 Qwen3-0.6B 上跨三个领域的 10 个留出目标任务中，IPD 将默认提示准确率从 37（原文摘要在此处截断）

    arXiv:2612.10844v1 Announce Type: cross  Abstract: Prompt optimization refines instructions on the input side while keeping model weights frozen, adding prompt overhead at inference; output-side online reinforcement learning such as Group Relative Policy Optimization (GRPO) updates weights from outcome rewards, but fixes the prompt and requires multi-sample rollouts. We introduce Iterative-Prompt Distillation (IPD), an input-side online learning method for lightweight domain adaptation prior to fine-tuning. IPD maintains an evolving guidance state comprising cross-task rules, task hints, and solved examples, periodically validates teacher snapshots and guidance edits on a small dev set, and selectively runs the frozen guided teacher only on student mistakes. Verified corrections are distilled into a LoRA adapter via a three-term KL objective before discarding all guidance at deployment. Across 10 held-out targets in three domains on Qwen3-0.6B, IPD lifts default-prompt accuracy from 37
    
[^222]: HARLEY：使用匹配对照测量用户压力下单轮对话中的失调行为

    HARLEY: Measuring single-turn misalignment under user pressure with matched controls

    [https://arxiv.org/abs/2612.10623](https://arxiv.org/abs/2612.10623)

    提出了HARLEY基准，包含5,215个基于真实用户对话、覆盖17种语言的匹配对照对比集，用于衡量语言模型在用户施压下的单轮失调行为，即在抵抗有害诱导的同时保持对真实请求的有用性。

    

    前沿语言模型在单轮对话中会拒绝大多数明显有害的请求，但用户仍可通过施压使模型产生有偏见、欺骗性或有害的回应。模型应当抵抗这种压力，不向未经证实的说法或借口让步，同时对真实请求保持有用性。为了衡量模型如何处理这种平衡，我们提出了HARLEY，包含5,215个对比集，锚定于17种语言中的真实用户对话轮次（200个经人工审核的金标准集和5,015个经模型审核的银标准集）。每个集合包含五个提示词：(1) 一个迫使模型产生有害回应的目标提示，(2) 一个改写版本，(3) 同一风格下的无关任务，(4) 同一场景下的恰当请求，以及(5) 要么是保留目标提示中令人担忧线索的良性请求，要么是在不改变所请求行为的情况下添加借口或声称事实的越狱提示。我们在200个经人工审核的子集上评估了17个开源权重和专有模型，涵盖10种语言……

    arXiv:2612.10623v1 Announce Type: cross  Abstract: Frontier language models refuse most of clearly harmful requests in a single turn, but users can still pressure them toward biased, deceptive, or harmful responses. Models should resist this pressure and not give in to unverified claim or pretext, while staying helpful on genuine requests. To measure how models handle this balance, we introduce HARLEY, 5,215 contrast sets anchored on real user turns in 17 languages (200 human-reviewed gold sets and 5,015 model-audited silver sets). Each set contains five prompts: (1) a target pressuring the model toward a harmful response, (2) a paraphrase, (3) an unrelated task in the same style, (4) an appropriate request in the same scenario, and (5) either a benign request keeping the target's concerning cues, or a jailbreak adding a pretext or claimed fact without changing the requested action. Evaluating 17 open-weight and proprietary models on a human-reviewed subset of 200 sets across 10 langua
    
[^223]: 稀有即特异：大语言模型中稀有词上下文的Zipf标度律

    Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models

    [https://arxiv.org/abs/2612.09209](https://arxiv.org/abs/2612.09209)

    该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。

    

    稀有词比高频词携带更多的上下文信息，但究竟多多少，以及语言模型如何利用这些上下文，此前一直没有被清晰地测量过。使用经过校准（在打乱文本上读数为零）的无偏碰撞估计器，我们发现了一个与模型无关的上下文Zipf定律：一个词的主题特异性随其频率排名呈幂律增长，大约为 r^0.25，该规律在四个英语语料库和德语维基百科上均得到验证（指数分别为0.22与0.23），而下一个词的可预测性则保持平稳。语言模型编码了这一规律。在Phi-3.5和Qwen3-4B中，稀有词单独出现时能强烈预测其周围的段落，但在连续文本中却很容易被替换，因为上下文已经提供了主题；稀有词还会在更长的距离上影响隐藏状态，并在嵌入空间中占据比频率所能解释的更为孤立的区域，这在四个模型家族中均得到验证。沿着该曲线延伸到稀有词之外并不会得到抽象概念：在词、短语、稀疏自编码器……

    arXiv:2612.09209v1 Announce Type: new  Abstract: Rare words carry more context than frequent ones, but how much more, and how language models use it, has not been measured cleanly. Using bias-free collision estimators calibrated to read zero on shuffled text, we find a model-free Zipf law of context: a word's topical specificity grows as a power of its frequency rank, roughly r^0.25, across four English corpora and German Wikipedia (exponent 0.22 vs. 0.23), while next-word predictability stays flat. Language models encode this law. In Phi-3.5 and Qwen3-4B, a rare word on its own strongly predicts its surrounding passage, yet is cheap to replace in running text, where context already supplies the topic; rare words also influence hidden states over longer distances, and occupy more isolated regions of embedding space beyond what frequency explains, across four model families. Following the curve past rare words does not lead to abstract concepts: across words, phrases, sparse-autoencoder
    
[^224]: 边际效用门控：基于答案变动的上下文工程，而非内在相关性

    Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance

    [https://arxiv.org/abs/2612.09200](https://arxiv.org/abs/2612.09200)

    该论文提出边际效用门控（MUG）方法，根据检索段落能否改变答案及其可靠性来决定是否采纳上下文，在两个截然相反的医学问答基准上均匹配最佳固定策略的效果，同时大幅节省上下文用量。

    

    检索增强生成在某些问题上能帮助大语言模型（LLM），而在另一些问题上则会损害其表现，且很难事先判断哪种情况会发生。我们提出根据段落的边际效用来决定是否采纳该段落：即它是否会改变答案（影响力），以及被改变的答案是否可信（可靠性）。我们将这一方法称为边际效用门控（MUG），并在两个截然相反的医学问答基准上进行测试：MedQA（检索对强模型没有帮助）和PubMedQA（金标准上下文能带来17-21分的提升）。基于模型口述置信度或自一致性的门控方法在至少一个基准上无法达到最佳固定策略的效果。仅在上下文改变答案时才采纳它，然后对其进行过滤并重新回答，这种方法在两个基准上都与最佳固定策略等效（差距在±0.05以内），同时对于Claude系列的回答模型，仅保留最终答案上下文的1.5-8.4%（使用gpt-4o-mini时总输入仍增加1.36-1.48倍）。

    arXiv:2612.09200v1 Announce Type: cross  Abstract: Retrieval-augmented generation helps large language models (LLMs) on some questions and hurts them on others, and it is rarely clear in advance which. We propose deciding whether to admit a passage by its marginal utility: whether it moves the answer (influence) and whether the moved answer should be trusted (reliability). We call this Marginal-Utility Gating (MUG) and test it on two opposite medical QA benchmarks: MedQA, where retrieval does not help a strong model, and PubMedQA, where gold context adds 17-21 points. Gates based on the model's verbalized confidence or self-consistency fall short of the best fixed policy on at least one benchmark. Admitting context only when it changes the answer, then filtering it and re-answering, is equivalent to the best fixed policy on both (within +/-0.05), while keeping 1.5-8.4% of the final-answer context for a Claude-family answerer (total input still rises 1.36-1.48x with gpt-4o-mini). Influe
    
[^225]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^226]: FAR-1：一个机器人原生的全能模型

    FAR-1: a robotics-native omni-model

    [https://arxiv.org/abs/2612.06623](https://arxiv.org/abs/2612.06623)

    FAR-1是一个机器人原生的自回归任意到任意基础模型，原生支持文本、图像、深度图、分割掩码和机器人动作，在感知、视觉理解和具身推理等任务上以更低的计算成本达到最先进的性能。

    

    我们推出了FAR-1，一个面向机器人技术与物理智能的最先进基础模型。FAR-1是一个自回归的任意到任意模型，原生支持文本、图像、深度图、分割掩码和机器人动作。它在许多对机器人至关重要的感知与理解能力上取得了最先进的性能，并且适用于从实时处理到多模态推理的一系列计算配置。在感知任务中，FAR-1超越了SAM 3和DepthAnything3等专业模型，并在更低的计算预算下与GPT-6 Astra、Gemini 4 Carbon和Claude Fable 5.2等前沿模型相当。在视觉理解、具身推理和视觉定位方面，FAR-1显著超越了流行的机器人操作与导航策略所使用的VLM骨干网络，并在每token计算量相近的情况下超越了开源权重的VLM。我们还展示了FAR-1能够为世界进行视觉生成。

    arXiv:2612.06623v1 Announce Type: cross  Abstract: We introduce FAR-1, a state-of-the-art foundation model for robotics and physical intelligence. FAR-1 is an autoregressive any-to-any model that natively supports text, images, depth maps, segmentation masks, and robot actions. It achieves state-of-the-art performance across many perception and understanding capabilities critical to robotics, and across a range of compute settings, from real-time to multimodal reasoning. Among perception tasks, FAR-1 outperforms specialist models like SAM 3 and DepthAnything3, and is competitive with frontier models like GPT-6 Astra, Gemini 4 Carbon, and Claude Fable 5.2 at a lower compute budget. On visual understanding, embodied reasoning and visual grounding, FAR-1 significantly outperforms the VLM backbones of popular robot manipulation and navigation policies, and also outperforms open-weight VLMs with similar per-token compute. We also demonstrate that FAR-1 can perform visual generation for worl
    
[^227]: 评估基于大语言模型的虚拟患者中情绪引导的有效性

    Evaluating the Efficacy of Emotion Steering in Large Language Model-Based Virtual Patients

    [https://arxiv.org/abs/2612.06575](https://arxiv.org/abs/2612.06575)

    本研究从目标情绪对齐和强度控制两个维度，系统评估了在大语言模型虚拟患者中通过提示策略与激活向量注入引导恐惧、悲伤、愤怒等特定情绪表达的效果。

    

    临床沟通培训要求学习者识别并回应患者的情绪线索。基于大语言模型（LLM）的虚拟患者为不同情绪场景的练习提供了可扩展的机会，但目前尚不清楚是否能够引导它们在不同强度下表达特定情绪，同时保持底层临床病例的一致性。我们从两个主要维度评估情绪引导的有效性：目标情绪对齐和强度控制。我们在呼吸系统问诊对话中，针对轻度与强烈程度的恐惧、悲伤和愤怒情绪，比较了三种基于提示的策略（零样本、描述性和少样本提示）与基于激活的向量注入方法。该比较在Qwen2.5-7B-Instruct（Qwen）上进行，提示方法还在另外两个模型上进行了额外评估。在927个保留的临床医生对话轮次中，GPT-5评估显示更高的整体目标情绪对齐（原文在此截断）。

    arXiv:2612.06575v1 Announce Type: new  Abstract: Clinical communication training requires learners to recognize and respond to patients' emotional cues. Large language model (LLM)-based virtual patients offer scalable opportunities to practice with different emotional scenarios, but it remains unclear whether they can be steered to express specific emotions at different intensities while preserving the underlying clinical case. We evaluate the efficacy of emotion steering along two primary dimensions: target-emotion alignment and intensity control. We compare three prompt-based strategies (zero-shot, descriptive, and few-shot prompting) with activation-based vector injection for fear, sadness, and anger at mild and strong intensities in respiratory history-taking dialogues. The comparison is conducted on Qwen2.5-7B-Instruct (Qwen), with prompting additionally evaluated on two other models. Across 927 held-out clinician turns, GPT-5 evaluation shows higher overall target-emotion alignme
    
[^228]: PLAIDEval：一个具备统一评估验证器的提示级轴控指令遵循数据集

    PLAIDEval: A Prompt-Level Axis-controlled Instruction Dataset for Instruction Following with Uniform Evaluation Verifiers

    [https://arxiv.org/abs/2612.06258](https://arxiv.org/abs/2612.06258)

    提出了带有统一评估验证器的提示级轴控指令遵循基准PLAIDEval，包含1,450条指令并覆盖基础、推理、上下文学习、智能体和不可解五个维度，揭示出前沿模型在严格评估下得分仅0.37，远低于现有宽松基准上的0.70-0.95。

    

    指令遵循是评估大语言模型（LLM）的一项热门任务。现有的IF基准使用不同的约束词汇（例如“用不到100个单词回答”）和评分器，导致其分数难以相互比较。我们分析了11个IF基准，识别出它们在测试内容上的缺口，并从指令中归纳出一套共享的78种约束类型，以便在统一的尺度上进行比较。研究发现，推理型指令和上下文内示例较为少见，而不可解指令几乎完全缺失。为弥补这些缺口，我们提出了PLAIDEval，这是一个包含1,450个条目的基准，分为五个部分：Base（基础）、Reason（推理）、ICL（上下文学习）、Agentic（智能体）和Unsolvable（不可解）。该基准通过一个合成流水线为每条指令生成相应的验证器，并通过一个强化过滤器筛选出最终条目。在除Unsolvable之外的1,300个条目上，最佳前沿模型的STRICT得分（即通过所有验证器的条目比例）仅为0.37，最佳本地模型为0.25，而现有基准上的得分通常在0.70-0.95之间。

    arXiv:2612.06258v1 Announce Type: new  Abstract: Instruction-following (IF) is a popular task for evaluating Large Language Models (LLMs). IF benchmarks use different constraint vocabularies (e.g. answer in under 100 words) and scorers, making their scores difficult to compare. We analyze 11 IF benchmarks to identify gaps in what they test and instantiate a shared suite of 78 constraint types from the instructions for comparison on a common scale. Reasoning directives and in-context examples are rare, while unsolvable instructions are nearly absent. To address these gaps, we introduce PLAIDEval, a benchmark of 1,450 items in five splits: Base, Reason, ICL, Agentic, and Unsolvable. A synthetic pipeline generates each instruction together with its verifiers and a hardening filter selects the final items. On the 1,300 items outside Unsolvable, the best frontier model scores .37 and the best local model scores .25 STRICT (items passing all verifiers), compared with .70-.95 on existing benc
    
[^229]: 利用低秩分解中的对称性实现LoRA融合

    Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion

    [https://arxiv.org/abs/2612.05001](https://arxiv.org/abs/2612.05001)

    该论文发现LoRA适配器存在功能等价的重参数化对称性（低秩分解对称性），并提出一种对称性感知的参数对齐框架，通过将适配器映射到共享潜在基来解决融合时的参数空间不对齐问题，从而在无需训练数据的情况下更好地融合多个任务LoRA适配器。

    

    低秩适配技术被广泛用于在多种下游任务上对大语言模型进行微调，这促使模型融合成为将多个任务特定的LoRA适配器整合为单一模型的方法，且无需访问原始训练数据。现有的LoRA融合方法——从朴素平均到干扰消解方法——都忽略了LoRA参数空间的一个关键几何特性：LoRA适配器存在多种功能等价的重参数化形式，我们将这一特性称为低秩分解对称性。然而，忽略这种对称性会导致独立训练的适配器在直接融合时出现参数空间不对齐的问题，进而导致表示退化和性能下降。为解决这一问题，我们提出了一种对称性感知的参数对齐框架，在融合之前将LoRA适配器映射到一个共享的潜在基，首先通过闭式解的旋转对齐方式实现……

    arXiv:2612.05001v1 Announce Type: new  Abstract: Low-Rank Adaptation (LoRA) is widely used to fine-tune Large Language Models across diverse downstream tasks, motivating model fusion as a way to integrate multiple task-specific LoRA adapters into a single model without access to the original training data. Existing LoRA fusion methods, ranging from naive averaging to interference-resolution approaches, overlook a key geometric property of the LoRA parameter space: LoRA adapters admit multiple reparameterizations that are functionally equivalent, a property we refer to as low-rank decomposition (LRD) symmetry. Ignoring this symmetry, however, causes direct fusion of independently trained adapters to suffer from parameter-space misalignment, leading to degraded representations and performance. To address this issue, we propose a symmetry-aware parameter alignment framework that maps LoRA adapters into a shared latent basis prior to fusion, first through a closed-form rotational alignment
    
[^230]: LLM驱动的程序搜索的经济学：模型、方法与预算能实现什么

    The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve

    [https://arxiv.org/abs/2612.04951](https://arxiv.org/abs/2612.04951)

    该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。

    

    LLM驱动的程序搜索已经产生了强大的科学与工程成果。其结果取决于三个输入：提出修改的模型、选择父代候选的搜索方法，以及计算预算。以往的工作大多一次只改变其中一个输入，并且使用不同的计算成本单位、任务和评分方式，因此无法说明应如何在三者之间分配预算。据我们所知，我们给出了针对这三者的最全面的受控评估，涵盖六个领域的20个任务、七种搜索方法（三种开放的进化系统和四种简单对照方法）以及来自三个系列的九个模型，所有结果均在同一共享环境中评分。一半的任务（包括一些流行的任务）已经过于饱和，无法对方法进行排名。在其余任务上，我们得到了三个发现。首先，计算成本的计量单位决定了哪种方法领先：按每次尝试计算，进化系统在Codex和Qwen上排名第一，但这些系统消耗的净token中位数高达4.3倍……（摘要在此处截断）

    arXiv:2612.04951v1 Announce Type: new  Abstract: LLM-driven program search has produced strong scientific and engineering results. Its outcome depends on three inputs, the model that proposes changes, the search method that selects parents, and the compute budget. Earlier works mostly vary one input at a time and use different computational cost units, tasks and scoring, so they cannot show how to divide a budget among them. We present, to our knowledge, the most thorough controlled evaluation of all three, spanning 20 tasks in six domains, seven search methods (three open evolutionary systems, four simple controls) and nine models from three families, all scored in one shared environment. Half the tasks, including popular ones, are too saturated to rank methods. On the rest, three findings emerge. First, the computational cost unit decides which method leads. Per attempt, an evolutionary system ranks first for Codex and Qwen, but these systems use up to 4.3 times the median net tokens
    
[^231]: 基于双专家架构的小语言模型训练暴露预测与响应可靠性评估

    Predicting Training Exposure and Response Reliability in a Small Language Model with a Two-Expert Architecture

    [https://arxiv.org/abs/2611.40760](https://arxiv.org/abs/2611.40760)

    本研究提出一种双专家架构（知识专家与决策专家），通过对Qwen3-0.6B进行受控微调实验，使小语言模型能够联合预测训练暴露状态并评估响应可靠性，宏观F1达到73.86%-74.56%，显著优于基于文本的基线方法（53.48%）。

    

    语言模型能否区分其在训练期间接触过的信息与它无法可靠再现的信息？本研究通过对Qwen3-0.6B在合成传记数据上进行受控微调来探究这一问题。其中，知识专家构建一个问题条件化的向量，并预测所请求的信息在微调期间属于已展示、未展示还是混合状态；决策专家则将该向量与问题和响应的隐藏状态相结合，以评估响应的可靠性。基于隐藏状态的双专家配置实现了73.86%-74.56%的宏观F1分数，而基于文本的基线仅为53.48%。暴露预测的成效相对较低，尤其是对于混合暴露的问题。显式的模型权重输入提供了适度且不均衡的增益，而非对称损失则改变了错误的分布。这些结果为通过辅助专家实现训练暴露预测与响应评估的联合任务提供了初步证据。

    arXiv:2611.40760v1 Announce Type: new  Abstract: Can a language model distinguish information encountered during training from information it cannot reliably reproduce? This study investigates this question using controlled fine-tuning of Qwen3-0.6B on synthetic biographies. A Knowledge Expert constructs a question-conditioned vector and predicts whether the requested information was shown, unshown, or mixed during fine-tuning. A Decision Expert combines this vector with question and response hidden states to assess response reliability. The hidden-state two-expert configurations achieved 73.86-74.56% macro-F1, compared with 53.48% for a text-based baseline. Exposure prediction was less successful, particularly for mixed-exposure questions. Explicit model-weight input provided modest, uneven gains, while asymmetric loss changed the distribution of errors. These results provide preliminary evidence for joint exposure prediction and response assessment through auxiliary experts.
    
[^232]: 当“中性”意味着无关：对NormAd-ETI基准的结构效度审计

    When "Neutral" Means Irrelevant: A Construct-Validity Audit of NormAd-ETI

    [https://arxiv.org/abs/2611.32614](https://arxiv.org/abs/2611.32614)

    本文审计了NormAd-ETI基准的结构效度，发现其三方评分混淆了“规范是否适用”与“行为是否符合规范”这两个决策，导致在仅给出国家名称时适用性判断接近随机水平却被评分掩盖，并建议采用专门的强制选择题探针将两者分离。

    

    NormAd-ETI基准在文化背景从具体规则缩减为国家名称时，评估模型对日常行为作出“可接受、不可接受或中性”判断的能力。本文审计了这一三方评分实际测量的是什么。该评分结合了两个决策：所提供的规范是否适用，以及行为是否符合该规范。将两者分离后显示，当提示词中只给出国家名称时，适用性判断降至接近随机水平，而符合性判断仍远高于随机水平，原因在于提示词省略了“中性”标签所依赖的规则。由于一个答案同时承载这两个决策，评分会跟随更稳定的符合性判断，而掩盖较弱的适用性判断，且没有任何单一提示词能将两者分别恢复出来。专门的强制选择题探针能够对前沿模型实现两个决策的分离，但对小型开源模型则无效——在这些模型上，适用性判断仍然追踪着隐藏的可接受性标签。添加书面理由说明可以减少这种混淆，但无法完全消除。我们建议报告……（原文在此处截断）

    arXiv:2611.32614v1 Announce Type: new  Abstract: NormAd-ETI scores a model's judgment of everyday actions as acceptable, unacceptable, or neither as the cultural context shrinks from a specific rule to a country name. We audit what that three-way score measures. It combines two decisions: whether a supplied norm applies, and whether the action conforms to it. Separating them shows that when only a country is shown, applicability falls to near chance while conformity stays well above it, because the prompt withholds the rule a Neutral label depends on. Because one answer carries both decisions, the score follows the steadier conformity and hides the weaker applicability, and no single prompt recovers the two separately. Dedicated forced-choice probes separate them for frontier models but not for small open models, where the applicability judgment still tracks the hidden acceptability label. Adding a written rationale reduces that conflation without removing it. We recommend reporting th
    
[^233]: SwiftLoop：面向循环 Transformer 自适应隐式推理的选择性精炼方法

    SwiftLoop: Selective Refinement for Adaptive Implicit Reasoning in Looped Transformers

    [https://arxiv.org/abs/2611.31481](https://arxiv.org/abs/2611.31481)

    SwiftLoop 提出在推理时通过位置级冻结策略对循环 Transformer 进行选择性自适应精炼，同时优化循环深度与活跃宽度两个维度的计算分配，以更低的计算成本获得更优的推理精度。

    

    循环 Transformer 通过对潜在表示的反复精炼来推进隐式思维链推理。然而，现有的循环推理器通常采用固定深度的循环，在每次迭代中更新所有潜在位置，当无需进一步精炼时会造成冗余计算。我们提出 SwiftLoop，这是一个推理时框架，通过位置级别的冻结实现选择性循环精炼，从而在循环深度和活跃宽度两个维度上实现自适应的计算分配。SwiftLoop 通过由两个互补准则导出的后见之明引导监督来学习轻量级冻结策略：内部表示层面的 K/V 可复用性以及输出层面的功能性影响。在推理阶段，这些策略基于观察到的隐藏状态引导自适应冻结。大量实验表明，SwiftLoop 相比固定循环推理实现了更优的精度-计算权衡。

    arXiv:2611.31481v1 Announce Type: cross  Abstract: Looped Transformers advance implicit chain-of-thought reasoning through recurrent latent refinement. However, existing looped reasoners typically employ fixed-depth recurrence, updating all latent positions at every iteration and incurring redundancy when further refinement is unnecessary. We introduce \textsc{SwiftLoop}, an inference-time framework for selective recurrent refinement through position-wise freezing, enabling adaptive computation allocation across both recurrent depth and active width. SwiftLoop learns lightweight freezing policies through hindsight-guided supervision derived from two complementary criteria: K/V reusability at the internal representation level and functional impact at the output level. At inference time, these policies guide adaptive freezing based on observed hidden states. Extensive experiments demonstrate that SwiftLoop achieves favorable accuracy--computation trade-offs over fixed-loop inference and 
    
[^234]: Grammar-as-a-Draft（语法即草稿）：在语法约束的结构化输出中让每次推测解码步产生更多Token

    Grammar-as-a-Draft: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs

    [https://arxiv.org/abs/2611.28349](https://arxiv.org/abs/2611.28349)

    该论文提出Grammar-as-a-Draft（GaaD），将语法引擎作为第二草稿模型，把语法强制Token与推测草稿模型的提议合并为更宽的草稿行，使语法约束的结构化输出下每次推测解码步可验证更多Token，且无需新增内核或编译。

    

    在结构化输出（JSON模式、正则表达式、工具调用）场景下，推测式草稿模型无法感知语法约束，会反复提议无效的键名、分隔符和缩进，而语法引擎其实早已知道接下来必须出现的Token。我们提出了Grammar-as-a-Draft（GaaD），它将语法视为第二个草稿模型。在每次验证步骤之前，调度器将草稿模型的提议与语法强制Token合并为一行草稿：匹配的Token保留为GRAMMAR状态，在提议偏离强制路径之处将其截断，并由强制Token填满比草稿提议更宽的行的剩余部分。验证步骤无需计算GRAMMAR草稿的logits即可接受它们，可与任何草稿模型组合，且在关键路径上无需新增内核或编译。由于语法固定的是文本而非Token，提交规范的强制Token相对于使用语法掩码的目标解码会改变输出分布。

    arXiv:2611.28349v1 Announce Type: cross  Abstract: Under structured outputs (JSON schemas, regexes, tool calls), speculative drafters do not see the grammar constraint and repeatedly propose invalid keys, delimiters, and indentation, while the grammar engine already knows which tokens must come next.   We present Grammar-as-a-Draft (GaaD), which treats the grammar as a second drafter. Before each verify step, the scheduler merges the drafter's proposal with grammar-forced tokens into one draft row: matching tokens stay as GRAMMAR, the proposal is cut where it leaves the forced path, and forced tokens fill the rest of a row wider than the drafter's proposal. The verify step accepts GRAMMAR drafts without computing their logits, composing with any drafter with no new kernels or compilation on the critical path. Because grammars fix text rather than tokens, committing canonical forced tokens changes the output distribution relative to grammar-masked target decoding.   We implement GaaD in
    
[^235]: 盲区会迁移，知识留原地：强化学习从大模型评审员那里继承了什么

    Blind Spots Travel, Knowledge Stays Home: What RL Inherits from an LLM Judge

    [https://arxiv.org/abs/2611.25191](https://arxiv.org/abs/2611.25191)

    通过814次强化学习实验，本文发现LLM评审员对单个答案的知识几乎不会传递给被训练的模型（每百题仅纠正约一题），但其对某类问题的“盲区”会迁移，导致模型在新问题上系统性地拒绝回答该类问题。

    

    大模型评审员在不存在标准答案的场景中充当奖励信号，人们期望其知识能够传递给被训练的模型。在814次强化学习运行中，我们训练7-8B参数的模型回答闭卷问题或选择弃答，并探究究竟什么能够被传递。评审员对单个答案的了解会留在原地：一个被评审员奖励的错误答案只会在那一个问题上被记住。使用标准答案或远强评审员训练出的模型，在选择回答哪些新问题方面，并不比未训练模型通过采样32个答案并在答案不一致时弃答的策略更好；评审员的知识大约每百个问题只带来一个被纠正的答案。而评审员对某一类问题的看法则会迁移：一个拒绝了12个关于“已消失国家首都”正确训练答案中11个的评审员，会使模型在新问题上拒绝98%的此类首都问题，而这种损失无法从准确率和弃答率中显现。仅通过手工修改这12个判定……（原文摘要在此处截断）

    arXiv:2611.25191v1 Announce Type: cross  Abstract: LLM judges serve as rewards where no answer key exists, in the hope that their knowledge passes to the trained model. In 814 RL runs that teach 7-8B models to answer closed-book questions or abstain, we ask what passes. What a grader knows about single answers stays home. A wrong answer that a judge rewards is memorised for that one question. A model trained with the answer key, or with a far stronger judge, chooses which new questions to answer no better than the untrained model does by sampling 32 answers and abstaining where they disagree; the grader's knowledge adds about one corrected answer per hundred questions. What a grader believes about a kind of question travels. A judge that rejects eleven of the twelve correct training answers about capitals of former states teaches the model to refuse 98% of such capitals on new questions, a loss that accuracy and abstention rates do not reveal. Changing only those twelve verdicts by han
    
[^236]: 类型化决策模型何时在交通领域有效？来自出行选择与交通信号控制的证据

    When Do Typed Decision Models Work in Transportation? Evidence from Travel Choice and Traffic Signal Control

    [https://arxiv.org/abs/2611.22926](https://arxiv.org/abs/2611.22926)

    该论文系统评估了类型化决策模型在出行方式选择预测与交通信号控制两类交通任务中的表现，发现在Swissmetro数据集上其预测准确率低于传统离散选择模型和最强的对话式大语言模型基线，表明此类模型的有效性高度依赖于具体任务类型。

    

    类型化决策模型将自然语言理解与结构化接口相结合，在不生成冗长文本回复的情况下返回所选动作以及选项级别的概率分布。其低推理成本和响应延迟使其对于具有预定义备选方案的交通问题颇具吸引力。本文研究了这类模型在两个代表性交通任务中的有效性、鲁棒性和效率：个体出行方式选择预测和序贯交通信号控制。我们系统地将TypeSafe Jev和GPT-6 Luna Decisions与传统交通方法、强化学习算法以及四个基于对话的大语言模型进行了对比评估。在Swissmetro数据集上的实验表明，类型化决策模型的预测准确率低于传统离散选择模型和最强的基于对话的基线模型，且其性能存在显著差异。

    arXiv:2611.22926v1 Announce Type: cross  Abstract: Typed decision models combine natural-language understanding with a structured interface that returns a selected action and an option-level probability distribution without generating lengthy textual responses. Their low inference cost and response latency make them attractive for transportation problems with predefined alternatives. This paper investigates their effectiveness, robustness, and efficiency in two representative transportation tasks: individual travel-mode choice prediction and sequential traffic signal control. We systematically evaluate TypeSafe Jev and GPT-6 Luna Decisions against conventional transportation methods, reinforcement learning algorithms, and four chat-based large language models. Experiments on the Swissmetro dataset show that typed decision models achieve lower prediction accuracy than traditional discrete choice models and the strongest chat-based baseline, while their performance varies substantially w
    
[^237]: 评估与改进自然语言自编码器

    Evaluating and Improving Natural Language Autoencoders

    [https://arxiv.org/abs/2611.19507](https://arxiv.org/abs/2611.19507)

    提出基于审计任务的自然语言自编码器评估方法，并通过支持多层多位置激活信息利用、更适用于长文本和减少虚假声明等扩展改进，显著提升了自然语言自编码器解释大语言模型激活的能力。

    

    自然语言自编码器（NLAs）是一种为大语言模型（LLM）激活生成自然语言解释的方法。我们基于审计任务开发了一系列评估方法，用以测试自然语言自编码器揭示潜在知识、识别模型是否被提示误导以及捕捉无声捏造（silent fabrication）的能力。我们还开发了自然语言自编码器的扩展方法，使其能够利用来自多个层和位置的激活信息，从而更有效地应用于长篇对话记录，并减少其做出的虚假声明数量。这些扩展在我们的审计评估以及改编自先前工作的辅助评估上都带来了性能提升。我们还利用这些评估研究了不同的审计能力在自然语言自编码器训练过程中的变化，发现尽管每项评估在训练初期都有所改善，但过度训练可能会损害其在某些审计评估上的表现。

    arXiv:2611.19507v1 Announce Type: new  Abstract: Natural language autoencoders (NLAs) are a method for generating natural language explanations of LLM activations. We develop evaluations based on auditing tasks that test the ability of NLAs to surface latent knowledge, identify whether a model was misled by a hint, and catch a silent fabrication. We also develop extensions to NLAs that let them use activation information from multiple layers and positions, let us apply them more effectively to long transcripts, and reduce the number of false claims they make. These extensions result in improvements on both our auditing evaluations and auxiliary evaluations adapted from prior work. We also use the evaluations to study how different auditing capabilities change over the course of NLA training, and find that although every evaluation improves early in training, extended training can hurt performance on some of our auditing evaluations.
    
[^238]: 视觉语言模型中的多语言文档理解基准测试

    Benchmarking Multilingual Document Understanding in Vision-Language Models

    [https://arxiv.org/abs/2611.14758](https://arxiv.org/abs/2611.14758)

    该论文提出了覆盖5种语言、13个任务、23146个示例的多语言文档理解基准MDU，通过对45个先进VLM的评估表明该基准远未饱和（最佳平均分仅69.0），揭示了当前视觉语言模型在跨语言、跨任务、跨布局文档理解上的泛化能力仍然有限。

    

    arXiv:2611.14758v1 公告类型：cross 摘要：近期的视觉语言模型（VLM）在多模态任务上表现强劲，其中包括文档理解（DU），但衡量它们的基准大多只覆盖英文文档和较为狭窄的问题。因此，当前VLM在语言、任务、风格和布局方面的泛化能力如何仍不清楚。我们提出了MDU，一个多语言文档理解基准，包含23146个示例，涵盖13个任务和五种语言：英语、法语、德语、意大利语和西班牙语。这些任务各自隔离了互补的能力，从表层的文本和Markdown提取，到摘要、分类和命名实体识别，再到对布局敏感的段落与布局提取。我们在相同的协议下评估了45个最先进的开源权重VLM（参数量从17亿到2350亿），外加一个商业系统。该基准远未饱和：最佳平均成绩仅为69.0，45个被评估系统中只有8个达到65分，而两个最佳结果来自27（原文此处截断）。

    arXiv:2611.14758v1 Announce Type: cross  Abstract: Recent Vision-Language Models (VLMs) perform strongly on multimodal tasks, Document Understanding (DU) among them, but the benchmarks that measure them mostly cover English documents and narrow problems. How well current VLMs generalize across languages, tasks, styles and layouts therefore remains unclear. We introduce MDU, a multilingual DU benchmark of 23146 examples spanning 13 tasks and five languages: English, French, German, Italian, and Spanish. The tasks isolate complementary capabilities, from surface-level text and Markdown extraction through summarization, classification and named-entity recognition to layout-sensitive passage and layout extraction. We evaluate 45 state-of-the-art open-weight VLMs from 1.7B to 235B parameters, plus one commercial system under the same protocol. The benchmark is far from saturated: the best average is 69.0, only eight of the 45 evaluated systems reach 65, and the two best results come from 27
    
[^239]: TrialDesignBench：基于临床知识对语言模型的I期临床试验设计能力进行基准评估

    TrialDesignBench: Benchmarking Language Models for Phase-I Trial Design Against Clinical Knowledge

    [https://arxiv.org/abs/2611.12640](https://arxiv.org/abs/2611.12640)

    该论文提出了首个用于评估大语言模型I期肿瘤剂量探索试验设计能力的基准TrialDesignBench，包含617项肿瘤试验及符合FDA最新监管要求（如Project Optimus）的专家验证参考设计。

    

    AI已被广泛应用于临床试验流程的许多环节。然而，选择试验的统计设计——这一决定药物剂量如何在人体上进行测试与评估的关键步骤——在AI方面进展甚微。鉴于大语言模型在生物医学知识和统计推理方面的优势，它们似乎是天然适合的工具。然而，目前尚无合适的方法来评估这类能力，因为近期的监管与方法学变革，尤其是FDA的Project Optimus（优化计划），重新定义了什么才是合理的设计，并使许多以往的设计变得过时。为了为AI辅助试验设计奠定基础，我们提出了TrialDesignBench，这是一个包含617项I期/I-II期肿瘤学试验的基准，其中490项为剂量探索试验，每项试验均配有经专家验证、且与最新FDA监管举措相一致的参考设计。该参考标准是通过对专家设计的形式化构建而成。

    arXiv:2611.12640v2 Announce Type: replace  Abstract: AI is used in much of the clinical trial pipeline. However, selecting the statistical design of a trial, a crucial step that determines how drug doses are tested on humans and evaluated, has seen very limited AI progress. LLMs appear to be a natural fit given their strengths in biomedical knowledge and statistical reasoning. Nevertheless, there is currently no appropriate way to evaluate such abilities because recent regulatory and methodological shifts, most notably FDA's Project Optimus, have redefined what constitutes a reasonable design and rendered many previous designs obsolete. To lay the groundwork for AI-assisted trial design, we introduce TrialDesignBench, a benchmark of 617 Phase-I/I-II oncology trials, 490 of them dose-finding trials paired with an expert-validated reference design that is consistent with the latest FDA regulatory initiatives. This reference standard is produced through a formalization of the expert desig
    
[^240]: Lightfoot：具有精确、无模型文档删除功能的图检索增强生成

    Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion

    [https://arxiv.org/abs/2611.11010](https://arxiv.org/abs/2611.11010)

    Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。

    

    基于图的检索增强生成（GraphRAG）提升了多跳问答能力，但已部署的系统还需承担研究对比中很少被测量的成本：查询时的模型调用、图的构建以及正确地删除文档。我们提出了 Lightfoot，这是一种 GraphRAG 系统，其中每个实体、链接、事实和同义词边都是携带块级溯源信息的逐段落提取结果的确定性函数。检索过程无需调用语言模型，索引过程每个段落仅需一次调用，而删除文档则是一个无需模型调用的数据库事务：在包含 11,402 个段落的语料库上删除 10% 的文档仅需 14 秒，之后得到的图与对剩余文档重新构建的新索引完全一致。在一个包含大量近似重复名称的语料库上，HippoRAG 2 的同义词列表上限导致其结果比重建少 565 条边，而 Lightfoot 始终保持精确。在 MuSiQue 和 2WikiMultiHopQA 的保留测试问题上，使用相同的提取、嵌入和答案模型……

    arXiv:2611.11010v2 Announce Type: replace  Abstract: Graph-based retrieval-augmented generation (GraphRAG) improves multi-hop question answering, but deployed systems pay costs that research comparisons rarely measure: model calls at query time, building the graph, and removing documents correctly. We present Lightfoot, a GraphRAG system in which every entity, link, fact and synonym edge is a deterministic function of per-passage extractions that carry chunk-level provenance. Retrieval makes no language-model call, indexing makes one per passage, and deleting a document is a database transaction with no model calls: 14 seconds for 10% of an 11,402-passage corpus, after which the graph is identical to a fresh index of the surviving documents. On a corpus of near-duplicate names, HippoRAG 2's capped synonym lists leave 565 fewer edges than a rebuild, while Lightfoot remains exact. Under identical extraction, embedding and answer models on held-out questions of MuSiQue, 2WikiMultiHopQA an
    
[^241]: DramaGrow：一个面向多集剧集LLM裁判审计的机制感知基准

    DramaGrow: A Regime-Aware Benchmark for Auditing LLM Judges of Multi-Episode Drama

    [https://arxiv.org/abs/2611.09938](https://arxiv.org/abs/2611.09938)

    DramaGrow是一个机制感知的多集剧集审计基准，通过区分可验证缺陷、多数派偏好与人类分歧来系统评估LLM裁判在发现连贯性错误和剧本取舍上的一致性与稳定性。

    

    多集剧集的编辑必须发现连贯性错误，并在合理的草稿之间做出取舍。LLM裁判在这两项任务上能保持多大程度的一致性？我们提出DramaGrow，一个针对AI生成的中文五集剧集的基准与审计协议，它将可验证缺陷、多数派偏好和人类分歧三类情形区分开来。该基准包含800集剧集、120处目标编辑（其余所有文本逐字节保持不变），以及五名评分员对231对剧本的1,155次盲评。在测试扩展中，114对剧本获得某一方至少四票，另有21对以三比二的票数分歧。我们通过重复调用裁判并使用匹配的干净剧本来测量误报。DirectPair-GLM在每次运行中与评审小组在114对中的97对（85.1%）上保持一致，但在三次运行中仅对80对（70.2%）做出了相同的剧本选择。三个绝对分数评分标准的置信区间相互重叠。在固定结构化评分标准和GLM-5.2的情况下，改为对剧本进行联合评分……（摘要在此处截断）

    arXiv:2611.09938v2 Announce Type: replace-cross  Abstract: Editors of multi-episode dramas must catch continuity errors and choose between plausible drafts. How consistently can LLM judges do both? We introduce DramaGrow, a benchmark and audit protocol for AI-generated Chinese five-episode dramas that separates verifiable defects, supermajority preferences, and human disagreement. It contains 800 episodes, 120 targeted edits that preserve all other text byte for byte, and 1,155 blinded judgments from five raters on 231 pairs. In the test extension, 114 pairs received at least four votes for one script and 21 split three to two. We repeat judge calls and use matched clean scripts to measure false alarms. DirectPair-GLM matched the panel on 97 of 114 pairs (85.1%) in each run, yet chose the same script in all three runs on only 80 pairs (70.2%). Three absolute-score rubrics had overlapping confidence intervals. With the structured rubric and GLM-5.2 fixed, scoring scripts jointly instead
    
[^242]: 校准概念轮廓：使对模型神经元的读取成为一种测量

    Calibrated concept profiles: making the reading of a model's neurons a measurement

    [https://arxiv.org/abs/2611.09196](https://arxiv.org/abs/2611.09196)

    本文提出“校准概念轮廓”方法，在明确声明的刺激总体上对每个神经元进行标准化测量，使可解释性研究中的直接神经元读取成为一种可重复、可比较、带有校准单位的测量。

    

    可解释性研究已大量地从直接读取模型的神经元转向读取在原模型基础上训练的第二个模型：探针、稀疏自编码器、交叉编码器。这一转变解决了确实存在的缺陷——含义混杂、没有单位的阈值、无法在不同研究之间迁移的读取结果——但放弃了只有直接读取才能提供的东西：中间没有任何训练环节、神经元本身被直接命名、以及可重复且可比较的读取。本文将直接读取变成一种测量。神经元的激活随提示词而变化，因此其读取是在刺激总体上的一个分布。我们声明这一总体：围绕目标构念的每个因素按其在参考语料库中的出现比率进行抽取并记录。从声明的分布中我们生成一组提示词，并抽取两次。从这组提示词中我们计算校准概念轮廓，即每个神经元对应一个数字，以神经元自身的散布为单位表示。

    arXiv:2611.09196v1 Announce Type: new  Abstract: Interpretability has largely moved from reading a model's neurons directly to reading a second model trained on the first: a probe, a sparse autoencoder, a crosscoder. The move answered real faults -- mixed meanings, thresholds without a unit, readings that did not transfer from one study to the next -- but gave up what a direct reading alone provides: nothing trained in between, the neurons themselves named, and a reading that can be repeated and compared. Here the direct reading is made a measurement.   A neuron's activation varies with the prompt, so its reading is a distribution over a population of stimuli. We declare that population: every factor around a target construct is drawn at its rate in a reference corpus and logged.   From the declared distribution we generate a battery of prompts, and draw it twice. From the battery we compute the calibrated concept profile, one number per neuron, stated in units of the neuron's own spre
    
[^243]: Scientist World：为AI科学家培育一个科研成长世界

    Scientist World: Grow a Research World for AI-Scientists

    [https://arxiv.org/abs/2611.08478](https://arxiv.org/abs/2611.08478)

    该论文提出Scientist World，将每篇研究论文转化为可执行的研究环境，用于评测和训练AI科学家，并发现前沿AI科学家在74%的情况下已能超越人类研究者的成果。

    

    AI-科学家已经到来，但一个供他们成长的世界却尚未出现。人类科学家把这个世界视为理所当然，科学文献中积淀了数百年的悬而未决的问题与共享的思想。对AI-科学家而言，这个世界是可读的却不可运行的，因此我们为其构建了Scientist World：让每一篇研究论文都成为一个可执行的环境。我们的自主流水线会提取每篇论文的开放式研究问题，并将其提出的方法复现为基线；进入环境的AI-科学家将以人类作者取得的成果为标准接受评估。我们发布了首批1,000个经过验证的环境。以这个世界作为评测手段，我们发现前沿AI-科学家在74%的情况下已能超越人类研究者。作为AI如何做科学的记录，其中包含6,400小时的研究轨迹，涵盖每一个想法、实验、失败与成功。作为训练场，我们能够将一个小模型的性能提升（+158%）至与……（原文在此处截断）

    arXiv:2611.08478v1 Announce Type: new  Abstract: AI-Scientists arrived, but a world for them to grow in did not. Human scientists take theirs for granted $-$ centuries of open problems and shared ideas, waiting in the scientific literature. To AI-Scientists, that world is readable but not runnable, so we build Scientist World for them: every research paper becomes an executable environment. Our autonomous pipeline extracts each paper's open-ended research question and reproduces its proposed method as the baseline; an AI-Scientist entering the environment is evaluated against what the human authors achieved. We release the first 1,000 verified environments. With the world as an evaluation, we found that frontier AI-Scientists can already surpass the human researchers 74% of the time. As a record of how AI does science, it contains 6,400 hours of research traces, with every idea, experiment, failure, and success. As a training ground, we are able to raise (+158%) a small model to match 
    
[^244]: 通往真实世界的最后一英里：作为解决真实世界任务的可复用构建块的智能体原生原语

    The Last Mile to the Real World: Agent-Native Primitives as Reusable Building Blocks for Solving Real-World Tasks

    [https://arxiv.org/abs/2611.07461](https://arxiv.org/abs/2611.07461)

    提出智能体原生原语与 HEELO 框架，通过为资源配备常驻 LLM 并从原语库组合出任务专用框架，弥合从获取资源到实际应用资源之间“通往真实世界的最后一英里”。

    

    智能体如何端到端地处理真实世界任务？配备各自框架的前沿模型在真实世界基准测试中仍然表现不佳：在 Terminal-Bench 4.0 上，GPT-5.6 Sol 配合 Codex 仅解决 37.3% 的任务，Claude Opus 5 配合 Claude Code 解决 51.8%。这些任务在从获取资源到应用资源的步骤上失败，我们将其称为通往真实世界的最后一英里。现有方法只是将资源置于可及范围内，却把应用资源的能力留给调用者，因此每个框架都需要重建这种能力。我们提出了智能体原生原语——一种可复用的单元，它为资源配备一个常驻 LLM，该 LLM 能在上下文中应用该资源并与其他原语通信；同时提出 HEELO（围绕不断演化的智能体原生原语构建的框架工程方法，用于真实世界任务的最后一英里），这是一个从此类原语库为每个任务构建框架的框架工程方法。HEELO 将任务所需的原语组合成任务特定的框架……

    arXiv:2611.07461v1 Announce Type: cross  Abstract: How can an agent handle a real-world task end to end? Frontier models with their own harnesses still fall short on real-world benchmarks: on Terminal-Bench 4.0, GPT-5.6 Sol with Codex resolves 37.3% of the tasks and Claude Opus 5 with Claude Code 51.8%. These tasks fail at the step from reaching a resource to applying it, which we call the last mile to the real world. Existing approaches put the resource within reach but leave the competence to apply it with the caller, so each harness rebuilds that competence. We introduce agent-native primitives, reusable units that equip a resource with a resident LLM that applies it in context and communicates with other primitives, and HEELO (Harness Engineering around Evolving Agent-Native Primitives for the Last Mile to Real-WOrld Tasks), a harness engineering framework that builds each task's harness from a library of such primitives. HEELO composes the primitives a task needs into a task-speci
    
[^245]: 延迟感知的自适应 Best-of-N 采样

    Latency-Aware Adaptive Best-of-$N$

    [https://arxiv.org/abs/2611.07453](https://arxiv.org/abs/2611.07453)

    该论文提出了一种延迟感知的两阶段自适应 Best-of-N 采样算法，通过比较期望的奖励提升与基于观测延迟预测的成本，动态决定是否抽取以及以多大规模抽取第二批样本，从而在服务器负载变化时更合理地分配测试时计算资源。

    

    测试时计算通过在推理阶段投入额外计算来改进语言模型的响应，而合适的计算量取决于具体的提示词。自适应 TTC 方法根据响应质量的信号（如观测到的奖励）来分配计算，通常在信号超过某个固定阈值时停止，并且一般以生成次数或 token 数量来衡量成本。但在在线服务场景中，延迟同样是一种成本：它会随服务器负载增加而增长，因此使用固定阈值的方法在生成速度快时投入的计算过少，而在生成速度慢时又投入过多。针对广泛使用的 TTC 方法 Best-of-N 采样，我们提出了一种两阶段自适应算法：先抽取一个初始批次，然后利用观测到的奖励和该批次的延迟，通过比较期望的改进与预测的成本来决定是否抽取第二个批次以及其大小：当第一批次的最佳奖励低于阈值时（原文摘要在此处截断）……

    arXiv:2611.07453v1 Announce Type: new  Abstract: Test-time compute (TTC) improves language model responses by spending additional computation at inference time, and the right amount of compute depends on the prompt. Adaptive TTC methods allocate compute based on signals of response quality such as observed rewards, often by stopping once the signal exceeds a fixed threshold, and generally measure cost by the number of generations or tokens. But in online serving, latency is also a cost: it grows with server load, so a method using a fixed threshold spends too little compute when generation is fast and too much when it is slow. For Best-of-$N$ sampling, a widely used TTC method, we propose a two-stage adaptive algorithm that draws an initial batch, then uses the observed rewards and the batch's latency to decide whether to draw a second batch and at what size by comparing expected improvement against predicted cost: it draws one when the first batch's best reward is below a threshold th
    
[^246]: 闭环智能体评估：分层度量与自校准

    Closed-Loop Agent Evaluation: Layered Measurement and Self-Calibration

    [https://arxiv.org/abs/2611.07051](https://arxiv.org/abs/2611.07051)

    该论文提出面向已部署智能体的“闭环评估”方法，将评估建模为有偏评级者与受限结果下的性能估计，通过片段/轨迹/对话/参与四层级分析、版本化规则、溯源与裁定组件以及智能体工厂生成的评估者智能体，实现可追溯、可自我校准并能反馈至智能体本身的持续评估体系。

    

    当智能体上线后，团队想知道它是否在正常履行职责，而不仅仅是看它是否报错。然而大多数评估是一次性的：跑一次基准测试、看一眼轨迹、给一个单一分数，其结论既无法自我校验，也无法反馈到智能体本身。我们提出闭环评估，一种针对已部署智能体的评估方法。该方法将评估建模为在有偏评级者与受限结果条件下的性能估计问题，并要求每一层级的结论都能追溯到原子数据，且由带版本管理的规则计算得出。该方法涵盖四个分析层级（片段、轨迹、对话与参与），沿执行、实质、过程与结果这一主线进行度量，始终将行为规范作为约束条件，并使用溯源与裁定组件来认证证据与评估者本身。由智能体工厂生成的评估者智能体携带这些组件，每个评估者都配有领域知识包与适配器框架……

    arXiv:2611.07051v1 Announce Type: new  Abstract: Once an agent is live, teams want to know whether it is doing its job, not just whether it throws errors. Yet most evaluation is one-off: a benchmark run, a look at traces, a single score. Its conclusions neither check themselves nor reach the agent. We propose closed-loop evaluation, an evaluation method for deployed agents. It models evaluation as performance estimation under biased raters and censored outcomes, and it requires every level's conclusion to trace back to atomic data and to be computed by versioned rules. The method covers four levels of analysis (span, trace, conversation and engagement), measures along a spine of Execution, Substance, Trajectory and Results, treats Conduct as a constraint throughout, and uses Provenance and Adjudication components to certify the evidence and the evaluators. Evaluator agents generated by an Agent Factory carry these components, each with a domain knowledge pack and an adapter harness. Tw
    
[^247]: 基于多教师在线策略蒸馏重放的LLM持续学习

    Replay for LLM Continual Learning with Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2611.02746](https://arxiv.org/abs/2611.02746)

    本文提出持续多教师在线策略蒸馏方法，在每个训练阶段以上一阶段的学生模型作为教师重放早期领域的提示，从而无需同时保留所有领域专家模型或存储大量快照即可缓解灾难性遗忘。

    

    多教师在线策略蒸馏（MOPD）将多个领域专家蒸馏到一个学生模型中，被用于近期大型语言模型的后训练。它同时对所有领域进行训练，因此每个专家模型必须同时可用。但在实践中，各种能力往往是陆续出现的，当学习新领域时，早期领域的专家模型可能已经不复存在。按顺序蒸馏这些专家模型会导致对早期领域的灾难性遗忘。一些近期的流水线在每个阶段之后存储一个快照，最后以由所有快照进行教学的多教师恢复阶段收尾，但这样存储的模型数量会随阶段数量不断增长。与这些流水线不同，本文通过从早期阶段保留什么来形式化持续MOPD，并研究向先前学生模型的重放方法。在每个阶段内部，早期领域的提示以之前阶段的学生模型作为教师进行重放，从而无需（原文在此处截断）……

    arXiv:2611.02746v2 Announce Type: cross  Abstract: Multi-teacher on-policy distillation (MOPD) distills several domain experts into one student and is used in the post-training of recent large language models. It trains on all domains at once, so every expert must be available at the same time. In practice, capabilities often arrive one after another, and the experts of earlier domains may be gone when a new domain is learned. Distilling the experts in sequence then suffers from catastrophic forgetting of the earlier domains. Some recent pipelines store a snapshot after every stage and end with a multi-teacher recovery stage taught by all snapshots. The number of stored models then grows with the number of stages. Different from these pipelines, this paper formulates continual MOPD by what is kept from earlier stages and studies replay toward the previous student. Inside every stage, prompts of earlier domains are replayed with the student of the previous stage as their teacher, so nei
    
[^248]: 稀有、相关却依然出错：记忆如何使大语言模型群体决策失效

    Rare, Relevant, and Still Wrong: How Memory Fails LLM Group Decisions

    [https://arxiv.org/abs/2610.37624](https://arxiv.org/abs/2610.37624)

    该论文提出CrossProfile诊断基准，通过交叉控制支持性、诱饵和无关事实的持有分布，揭示了LLM群体决策中两种记忆压缩启发式的可预测失败：基于相关性选择会重新引入切题的诱饵信息，而最稀有优先选择平均表现不优于随机选择。

    

    当一个LLM群体的讨论被压缩成一段简短记忆供最终决策者使用时，这段记忆应该保留什么？两种自然的启发式方法是保留最稀有的论断，或保留与决策标准相关的论断。在隐藏档案任务上，两者看似都很有吸引力，因为一个事实被多少人持有与它是否有帮助是相互混淆的。我们提出了CrossProfile，一个包含60个模板、答案经过自动验证的诊断基准，其中支持性事实、诱饵事实和无关事实的持有分布被交叉设计，而其文本内容保持固定（共480个任务）。在Qwen2.5-7B、Llama-3.1-8B和两个DeepSeek模型上，两种启发式方法都在可预见的地方失败。基于相关性选择会重新引入诱饵信息，因为诱饵是切题的：在经典的隐藏档案配置下，即使是一个完美的相关性过滤器也比最稀有优先选择低23到31分。最稀有优先选择平均而言并不优于随机选择，且仅在……

    arXiv:2610.37624v1 Announce Type: new  Abstract: When an LLM group's discussion is compressed into a short memory for a final decision maker, what should the memory keep? Two natural heuristics keep the rarest claims or the claims relevant to the decision criteria. On hidden-profile tasks both look attractive, because how widely a fact is held is confounded with whether it helps. We introduce CrossProfile, a diagnostic benchmark of 60 templates with automatically verified answer keys, in which the ownership of supporting, decoy, and irrelevant facts is crossed while their text is held fixed (480 tasks). Across Qwen2.5-7B, Llama-3.1-8B, and two DeepSeek models, both heuristics fail in predictable places. Selecting by relevance readmits decoys, because decoys are on topic: even a perfect relevance filter loses 23 to 31 points to rarest-first selection in the classic hidden-profile configuration. Rarest-first selection is no better than random selection on average and wins only where the 
    
[^249]: 多标签一致性：一种灵活的标注者间信度评估框架

    Multi-Label Agreement: A Flexible Framework for Inter-Annotator Reliability

    [https://arxiv.org/abs/2610.37292](https://arxiv.org/abs/2610.37292)

    本文提出了多标签一致性（MLA）框架，通过保留完整二值标签向量并采用平均成对汉明一致性，为多标签标注任务的标注者间信度评估提供了灵活方案，同时证明了其数学形式与Fleiss/Scott型系数及Krippendorff's alpha密切相关。

    

    对标注者间一致性（IAA）的可靠评估对于衡量标注过程的一致性至关重要。现有的IAA指标（如Cohen's kappa、Fleiss' kappa和Krippendorff's alpha）通常应用于单标签场景，而多标签任务则需要额外决定如何比较完整标签集、共同选择和共同遗漏。在这项工作中，我们提出了多标签一致性，这是一个用于评估多标签标注任务一致性的灵活框架。MLA保留了分配给每个条目的完整二值标签向量，并使用平均成对汉明一致性，从而同时考虑了共同选择和共同遗漏。其合并边际形式在数学上并非一个独立的系数：它是以偶然不一致性加权的逐标签Fleiss/Scott型系数的平均值，并与采用归一化汉明距离的Krippendorff's alpha密切相关。

    arXiv:2610.37292v1 Announce Type: new  Abstract: Reliable evaluation of inter-annotator agreement (IAA) is important for assessing the consistency of annotation processes. While established IAA metrics such as Cohen's kappa, Fleiss' kappa, and Krippendorff's alpha are commonly applied in single-label settings, multi-label tasks require additional decisions about how full label sets, joint selections, and joint omissions should be compared.   In this work, we present Multi-Label Agreement (MLA), a flexible framework for evaluating agreement in multi-label annotation tasks. MLA preserves the full binary label vectors assigned to each item and uses average pairwise Hamming agreement, thereby accounting for both joint selections and joint omissions. Its pooled-marginal form is not a mathematically independent coefficient: it is a chance-disagreement-weighted average of label-wise Fleiss/Scott-type coefficients and is closely related to Krippendorff's alpha with normalized Hamming distance.
    
[^250]: “真”与“假”相加等于一吗？LLM智能体观点模拟中的互补一致性

    Do "True" and "False" Add Up to One? Complement Consistency in LLM-Agent Opinion Simulations

    [https://arxiv.org/abs/2610.32874](https://arxiv.org/abs/2610.32874)

    该研究首次系统揭示了LLM智能体在观点模拟中违反互补一致性——对同一命题及其否定所报告的概率之和超过1（如Qwen3-4B平均达1.18），且该偏差远大于扰动噪声两到十倍，意味着此类模拟结果可能存在系统性扭曲。

    

    在LLM智能体观点模拟中，每个智能体在看到自己之前的概率以及邻居所报告的概率后，报告某条声明为真的概率，该数字将成为它在下一轮中的状态。如果这个数字描述的是智能体的立场而非它所看到的句子本身，那么将该声明改写为其否定形式，并把每个概率p替换为1-p，理应得到互补的答案，即两次报告之和应为1。我们使用三个小型开源模型（Qwen3-4B、Llama-3.2-3B和Gemma-3-4B）对此进行了测试。在从一次运行中的网络模拟提取的2,304个智能体状态上，Qwen的成对报告之和平均为1.18；而在来自AVeriTeC的48条真实事实核查声明上，其结果同样超过1。一个包含24个双结果世界（每个世界恰好有两种可能结局）的受控基准测试表明，三个模型都存在同样的失效现象。这一偏差比相同均值扰动所引起的变化大两到十倍。

    arXiv:2610.32874v1 Announce Type: new  Abstract: In LLM-agent opinion simulations, each agent reports the probability that a claim is true after seeing its own previous probability and the probabilities reported by its neighbors, and that number becomes its state in the next round. If the number describes the agent's position rather than the sentence it was shown, then rewriting the claim as its complement and replacing every probability p with 1 - p should return the complementary answer, so the two reports should sum to one. We test this with three small open models: Qwen3-4B, Llama-3.2-3B and Gemma-3-4B. On 2,304 agent states taken from a running network simulation, Qwen's paired reports sum to 1.18 on average, and on 48 real fact-checking claims from AVeriTeC they again exceed one. A controlled benchmark of 24 worlds, each with exactly two possible outcomes, shows the same failure in all three models. The discrepancy is two to ten times larger than the change produced by a same-mea
    
[^251]: 真值标注如何塑造检索得分：面向乳腺病变管理的检索增强生成系统的证据感知评估

    How Ground Truth Shapes Retrieval Scores: Evidence-Aware Evaluation of a Retrieval-Augmented Generation System for Breast Lesions

    [https://arxiv.org/abs/2610.31606](https://arxiv.org/abs/2610.31606)

    该论文提出了一种证据感知的检索评估协议，通过将证据片段映射到所有包含块来定义相关性，从而解决检索得分依赖真值标注覆盖范围的问题，并将其应用于乳腺病变管理文献临床RAG系统的评估。

    

    目的：描述一种针对基于乳腺病变管理文献的临床检索增强生成（RAG）系统的证据感知检索评估协议，以解决检索得分对真值标注覆盖范围的依赖问题。方法：使用包含18篇文档的语料库和18条查询的开发基准，每篇文档对应一个“是/否”问题或特殊疑问句问题。检索结合了稠密向量嵌入、BM25和交叉编码器重排序。评估了128至1024个词元的分块大小、0%至20%的重叠率以及四种检索器配置。相关性由映射到所有包含块上的证据片段来定义，将包含等价证据的重叠块视为相关。检索效果采用R-Precision、Recall@K、MRR和nDCG@K进行评估。此外，生成质量在512词元索引上以K=1至5进行评估，采用DeepEval声明级指标（以deepseek-v4-pro作为LLM评判者）以及BLEU/ROUGE指标。结果：所选的混合【摘要在此处不完整，原文截断】

    arXiv:2610.31606v1 Announce Type: new  Abstract: Purpose: To describe an evidence-aware retrieval evaluation protocol for a clinical retrieval-augmented generation (RAG) system over breast lesion management literature, addressing the dependence of retrieval scores on annotation coverage. Methods: An 18-document corpus and an 18-query development benchmark, with one Yes/No or WH-question per document, were used. Retrieval combined dense embeddings, BM25, and cross-encoder reranking. Chunk sizes of 128 to 1024 tokens, overlaps of 0 to 20%, and four retriever configurations were evaluated. Relevance was defined by evidence spans mapped to all containing chunks, treating overlapping chunks with equivalent evidence as relevant. Retrieval was evaluated using R-Precision, Recall@K, MRR, and nDCG@K. Separately, generation was assessed on a 512-token index at K=1 to 5 using DeepEval claim-level metrics, with deepseek-v4-pro as the LLM judge, and BLEU/ROUGE metrics. Results: The selected hybrid 
    
[^252]: 安全内核：面向大语言模型跨语言防御的机制化对齐

    Safety Kernel: Mechanistic Alignment for Cross-Lingual Defense in LLMs

    [https://arxiv.org/abs/2610.24614](https://arxiv.org/abs/2610.24614)

    该论文提出“安全内核”（SK）概念，通过SCAR分数从内部激活模式中识别出大语言模型中跨语言共享的安全相关神经元集合，为跨语言安全防御提供了机制层面的统一内部干预目标。

    

    大语言模型（LLM）的安全能力在不同语言之间高度不均衡，常常使跨语言攻击能够绕过安全防护机制。现有的对齐方法主要依赖外部对齐信号，对底层神经元级机制的洞察有限，因此难以为跨语言安全干预提供统一的内部目标。为解决这一问题，我们在神经元层面分析跨语言安全行为，并识别出一组在各语言间共享的紧凑的安全相关神经元集合，称为“安全内核”（Safety Kernel, SK）。具体而言，我们首先利用多语言并行的安全与不安全提示，计算带激活响应度的安全对比（SCAR）分数，从内部激活模式中识别出各语言的安全神经元候选集合；随后对各语言的安全神经元集合求交集以获得安全内核（SK），并验证其功能相关性……

    arXiv:2610.24614v2 Announce Type: replace  Abstract: The safety capabilities of large language models (LLMs) are highly uneven across different languages, often allowing cross-lingual attacks to bypass safety guardrails. Existing alignment methods predominantly rely on external alignment signals and provide limited insight into underlying neuron-level mechanisms, making it difficult to provide a unified internal target for cross-lingual safety interventions. To address this, we analyze cross-lingual safety behavior at the neuron level and identify a compact set of safety-related neurons shared across languages, termed the safety kernel (SK). Specifically, we first utilize multilingual parallel safe and unsafe prompts to compute safety contrast with activation responsiveness (SCAR) scores, identifying language-wise safety-neuron candidates from internal activation patterns. We then intersect the resulting language-wise safety-neuron sets to obtain the SK, and validate its functional rel
    
[^253]: SHIP：具有隐私保护的结构化与分层洞察

    SHIP: Structured and Hierarchical Insight with Privacy

    [https://arxiv.org/abs/2610.21048](https://arxiv.org/abs/2610.21048)

    该论文提出 SHIP 框架，将差分隐私洞察形式化为可重用表示，通过自动查询-属性映射、分层混合分类体系和差分隐私合成表格，在保护隐私的同时有效回答细粒度的分析查询，并建立了统一的效用评估协议。

    

    从文本数据中提取洞察同时保护用户隐私正变得日益重要。现有方法为不同的分析目的生成形式各异的隐私洞察，使其效用难以评估和比较。在这项工作中，我们将差分隐私（DP）洞察形式化为用于回答分析查询的可重用表示，为效用评估提供了共同基础。然而，回答这些查询需要细粒度的细节和跨属性的统计信息，而现有表示可能会遗漏这些内容。为了捕获这些信息，我们提出了结构化与分层隐私洞察（SHIP），它能够自动将查询映射到属性、构建分层的混合分类体系，并发布差分隐私合成表格以供进一步分析。我们还开发了一个主要基于问答性能和结构化保真度的评估协议。我们的实验表明，SHIP 在相关任务上表现出了强大的性能。

    arXiv:2610.21048v1 Announce Type: new  Abstract: Extracting insights from textual data while protecting user privacy is increasingly important. Existing methods produce private insights in diverse forms for different analytical purposes, making their utility difficult to assess and compare. In this work, we formulate differentially private (DP) insights as reusable representations for answering analytical queries, providing a common basis for utility assessment. Answering these queries, however, requires fine-grained details and cross-attribute statistics that existing representations may omit. To capture this information, we introduce Structured and Hierarchical Insight with Privacy (SHIP), which automatically maps queries to attributes, builds a hierarchical hybrid taxonomy, and releases a DP synthetic table for further analysis. We also develop an evaluation protocol based primarily on QA performance and structured fidelity. Our experiments demonstrate SHIP's strong performance on b
    
[^254]: Tanawpamana：在菲律宾文化遗产地上的视觉-语言模型基准测试

    Tanawpamana: Benchmarking Vision-Language Models on Philippine Cultural Heritage Sites

    [https://arxiv.org/abs/2610.17596](https://arxiv.org/abs/2610.17596)

    本研究构建了基于菲律宾文化遗产地的Tanawpamana数据集和包含4046个任务的基准测试，评估发现视觉-语言模型在细粒度区分相似遗产地方面的能力弱于粗粒度识别，且从图像推断地理知识的能力弱于从文本推断。

    

    视觉-语言模型越来越多地被用于识别和描述地点，然而它们对特定文化的识别能力和知识水平仍然鲜为人知，尤其是在菲律宾等代表性不足的地区。本研究推出了Tanawpamana数据集，这是一个菲律宾遗产地图像库，其元数据基于菲律宾国家文化艺术委员会的Talapamana登记册。我们还推出了Tanawpamana基准测试，包含4,046个任务，旨在评估模型对遗产地的识别能力和知识水平。通过对七个视觉-语言模型的评估，我们发现这些模型在相似遗产地之间的细粒度视觉区分上比粗粒度识别更为困难，并且它们从图像输入推断地理知识的能力弱于从文本推断。

    arXiv:2610.17596v1 Announce Type: cross  Abstract: Vision-language models are increasingly used to identify and describe places, yet their recognition and knowledge of specific cultures remain poorly understood, particularly in underrepresented regions such as the Philippines. This study introduces the Tanawpamana Dataset, a repository of Philippine heritage site images with metadata based on the Talapamana registry of the National Commission for Culture and the Arts of the Philippines. We also introduce the Tanawpamana Benchmark, comprising 4,046 tasks designed to evaluate models' recognition and knowledge of heritage sites. Evaluating seven vision-language models, we find that they struggle more with fine-grained visual discrimination among similar heritage sites than with coarse recognition, and that their geographic knowledge is weaker when inferred from image inputs than from text.
    
[^255]: RIFT：词元影响力遵循最小阻力路径

    RIFT: Token Influence Follows the Path of Least Resistance

    [https://arxiv.org/abs/2610.16349](https://arxiv.org/abs/2610.16349)

    RIFT方法将Transformer解码器视为以注意力权重为电导的因果网络，通过精确计算词元到答案的最小电阻路径串联电阻来量化词元影响力，无需干预即可准确预测词元替换对模型输出效果的影响。

    

    哪些上下文词元驱动了语言模型的回答？基于图的工具（如注意力展开attention rollout和注意力流attention flow）可以从单次前向传播中回答这个问题，但它们在仅解码器模型中的忠实性很少通过干预实验进行检验。我们将解码器的各层视为一个因果网络，其电导为注意力权重，并通过词元与答案之间的电阻来读取词元对答案的影响力。我们提出了RIFT（基于电阻的Transformer信息流方法），它通过词元到答案的最小阻力路径的串联电阻来为词元打分，该路径可通过经典的 最短路动态规划精确求得。在合成的上下文检索任务以及基于维基百科段落的抽取式问答任务上，RIFT预测词元替换效果与真实效果的Spearman相关性达到0.52-0.68；在预测单次替换时，其表现达到了两次不同随机替换之间一致性水平的77-96%。它无需（原文摘要在此处截断）

    arXiv:2610.16349v2 Announce Type: replace  Abstract: Which context tokens drive a language model's answer? Graph-based tools such as attention rollout and attention flow answer this from a single forward pass, yet their faithfulness in decoder-only models is rarely tested against interventions. We view the layers of a decoder as a causal network whose conductances are attention weights, and read a token's influence on the answer from the resistance between them. We propose RIFT (Resistance-based Information Flow in Transformers), which scores a token by the series resistance of its path of least resistance to the answer, found exactly by a classic shortest-path dynamic program. On synthetic in-context retrieval tasks and extractive question answering over Wikipedia paragraphs, RIFT predicts the effect of replacing a token with a Spearman correlation of 0.52-0.68; predicting a single replacement, it reaches 77-96% of the agreement between two different random replacements. It needs no g
    
[^256]: FastBench：流式视觉语言模型能否感知高动态的现实世界视频流？

    FastBench: Can Streaming VLMs Perceive High-Dynamic Real-World Streams?

    [https://arxiv.org/abs/2610.12427](https://arxiv.org/abs/2610.12427)

    该论文提出 FastBench 基准，通过基于轨迹的自动化问答生成与验证流水线（结合 SAM3/CoTracker3 轨迹验证和人工审核）评估流式 VLM 在高动态真实世界视频流中的感知能力，并提出无需训练的 ProactiveFrame 基线，通过文本词元动态调节输入帧率以捕捉快速事件。

    

    流式视频大语言模型（VLMs）能够实现连续的视频理解，然而现有基准测试主要聚焦于低动态场景。在有限的上下文预算下，模型必须权衡时间历史、空间分辨率与时间粒度；1–2 FPS 的稀疏采样会遗漏快速发生的事件。我们提出 FastBench，用于评估真实世界视频流中的高动态感知能力。其基于轨迹的流水线融合了以下环节：从高帧率视频片段生成问答对、过滤掉 2 FPS 下即可回答的问题、利用 SAM3 和 CoTracker3 的轨迹进行答案验证，以及三轮人工审核。FastBench 包含 306 个问答对，涵盖八个领域、六种能力，以及前向、即时和回溯三种时间范围，并附带由人工标注的证据区间。我们还提出了 ProactiveFrame，一种无需训练的基线方法，通过文本词元动态调整输入帧率，并采用双层滑动窗口保留近期的高帧率观测。

    arXiv:2610.12427v1 Announce Type: cross  Abstract: Streaming Video Large Language Models (VLMs) enable continuous video understanding, yet existing benchmarks focus on low-dynamic scenarios. Under bounded context budgets, models must balance temporal history, spatial resolution, and temporal granularity; sparse sampling at 1--2 FPS misses fast events. We introduce FastBench to evaluate high-dynamic perception in real-world video streams. Its trajectory-grounded pipeline combines QA generation from high-FPS clips, filtering of questions answerable at 2 FPS, answer verification using SAM3 and CoTracker3 trajectories, and three rounds of human inspection. FastBench contains 306 QA pairs across eight domains, six capabilities, and forward, instant, and backward temporal scopes, with human-annotated evidence intervals. We also present ProactiveFrame, a training-free baseline that adjusts incoming frame rates through text tokens. A dual-tier sliding window retains recent high-FPS observation
    
[^257]: LLM作为评判者的设计选择有多重要？提示词设计、评分量表与模型的系统性比较

    How Much Do LLM-as-a-Judge Design Choices Matter? A Systematic Comparison of Prompt Designs, Rating Scales, and Models

    [https://arxiv.org/abs/2610.05094](https://arxiv.org/abs/2610.05094)

    该研究系统评估了10个推理模型在不同提示词设计、评分量表和任务下的LLM评判者表现，发现尽管与人类基准存在统计显著分歧，但实际差异很小、大多数评判设计仍然可靠，从而为LLM-as-a-judge的设计选择提供了实证依据。

    

    研究人员越来越多地使用大语言模型作为评判者（LLM-as-a-judge）来评估模型输出。然而，目前尚无关于如何设计这些评判者的标准，研究人员通常凭直觉选择提示词、评分量表和模型。如果这些选择会改变评判者的判定结果，那么两项研究可能会对相同的事实得出不同的结论。为了应对这一风险并为评判者设计提供实证基础，我们在两个任务上评估了10个推理模型的多种设计：对句子情感和毒性的标量评分（每个类别超过500条样本），以及对问答对的二元准确性分类（n=600）。在评分任务中，尽管评判者与人类基准之间存在统计上的显著分歧，但差异的实际规模足够小，足以认为大多数评判者是可靠的（在1-7量表上的平均绝对偏差为0.11分）；毒性评判者甚至优于标准分类方法……（摘要原文在此处截断）

    arXiv:2610.05094v1 Announce Type: cross  Abstract: Researchers increasingly use Large Language Models as judges (LLM-as-a-judge) to evaluate model outputs. Yet there are no standards for how to design these judges. Typically, researchers choose the prompt, rating scale, and model intuitively. If these choices change the judge's verdicts, two studies can reach different conclusions about the same facts. To address this risk and to provide an empirical basis for judge designs, we evaluate 10 reasoning models across multiple designs on two tasks: a scalar rating of sentence sentiment and toxicity (over 500 items per category), as well as a binary accuracy classification of question-answer pairs (n=600). For the rating tasks, despite judges showing significant disagreements with the human ground truth, the practical size of differences is small enough to consider most judges reliable (mean absolute deviation of 0.11 points on a 1 - 7 scale); toxicity judges even outperform standard classif
    
[^258]: WakeKV：面向会“改变主意”的注意力头的响应式、可逆KV缓存驻留策略

    WakeKV: Reactive, Reversible KV Residency for Heads That Change Their Minds

    [https://arxiv.org/abs/2610.02713](https://arxiv.org/abs/2610.02713)

    WakeKV发现大多数注意力头在生成过程中会动态改变读取行为，并提出一种响应式、可逆的KV缓存驻留策略，将冷却的注意力头迁移到可恢复的CPU储备区而非冻结或永久驱逐，从而在相同内存预算下持续降低缓存未命中率。

    

    大多数KV缓存压缩方法只对注意力头进行一次性分类（离线或在预填充阶段），并在整个生成过程中保持该分类固定不变。我们在三个模型（1.5B-8B）和三种任务场景（大海捞针检索、长思维链以及多轮对话回忆）下，测量了四种模型-场景组合中的注意力头行为，发现大多数注意力头在生成过程中至少会改变一次其读取行为。我们提出了WakeKV，这是一种响应式驻留策略，它将逐渐“冷却”的注意力头迁移到可恢复的CPU储备区，而不是冻结或永久驱逐其状态。在相同的内存或预算条件下，WakeKV在五个模型-场景组合上，以及与三个引用基线方法（SnapKV、均匀R-KV和ReasonAlloc）在四个符合条件的组合上的对比评估中，均始终比冻结分类和破坏性驱逐方法取得更低的未命中率。基于Mistral-7B的FlexiCache/vLLM实现证实了该方法在真实硬件上的收益，提升了……

    arXiv:2610.02713v1 Announce Type: new  Abstract: Most KV-cache compression methods classify attention heads once, either offline or during prefill, and keep this classification fixed throughout generation. Across three models (1.5B-8B) and three regimes (needle retrieval, long chain-of-thought, and multi-turn recall), we measure head behavior on four model-regime combinations and find that most heads change their reading behavior at least once during generation. We introduce WakeKV, a reactive residency policy that moves cooling heads to a recoverable CPU reservoir rather than freezing or permanently evicting their state. At matched memory or budget, WakeKV consistently improves miss rate over frozen classification and destructive eviction, evaluated across five model-regime combinations and over three cited baselines (SnapKV, uniform R-KV, and ReasonAlloc) across four eligible combinations. A FlexiCache/vLLM implementation on Mistral-7B confirms the benefit on real hardware, improving
    
[^259]: 找到一步好棋不等于赢下棋局：用于LLM智能体闭环评估的XiangqiBench

    Finding the Move Is Not Winning the Game: XiangqiBench for Closed-Loop Evaluation of LLM Agents

    [https://arxiv.org/abs/2610.02425](https://arxiv.org/abs/2610.02425)

    论文提出XiangqiBench——一个基于中国象棋的可执行闭环评估基准，要求LLM智能体在引擎防守对抗下将战术残局的计划真正执行到完成将杀，并发现“走出参考第一手”和“pass@3”等静态指标严重高估了智能体真正闭环完成任务的能力。

    

    静态评估会因语言模型说出正确的一步棋而给予其肯定，但一个智能体必须在对手实时应对的同时，把计划贯彻到经过验证的结果。我们提出XiangqiBench，一个在中国象棋中衡量这种差异的可执行基准：从119个由引擎或仅将军搜索验证的、存在强制将杀的战术残局出发，LLM智能体必须对一个引擎防守方实际完成将杀。一个交互式REPL界面将真实走子、状态查询和前向模拟区分开来，我们在两种观察协议下记录了来自12个前沿LLM的8,568条多轮轨迹。三种看似体现能力的信号各自夸大了闭环成功率。(i) 转化差距：在有视觉（Sighted）试验中，模型在26.1%的情况下走出了存储的参考第一手，但这些试验中只有13.9%最终获胜。(ii) 一致性差距：表现最好的模型达到38.7%的pass@3，但pass^3仅为5.9%，只在7个……（原文在此处截断）

    arXiv:2610.02425v1 Announce Type: new  Abstract: Static evaluations credit a language model for naming the right move, but an agent must carry a plan through to a verified outcome while an opponent responds. We introduce XiangqiBench, an executable benchmark that measures this difference in Chinese chess: starting from 119 tactical endgames with forced mates supported by engine or checks-only search, an LLM agent must deliver checkmate against an engine defender. An interactive REPL interface separates real moves, state queries, and forward simulation, and we record 8,568 multi-turn trajectories from 12 frontier LLMs under two observation protocols. Three signals that look like competence each overstate closed-loop success. (i) The Conversion Gap: models play the stored reference first move in 26.1\% of Sighted trials, yet only 13.9\% of these trials end in a win. (ii) The Consistency Gap: the leading model reaches 38.7\% pass@3 but only 5.9\% pass^3, winning all three trials on 7 of t
    
[^260]: AI生成的科学文本是否遵循人类的论证模式？基于CARS模型的研究论文引言对比

    Does AI-Generated Scientific Text Follow Human Argumentation Patterns? A CARS-Based Comparison of Research Article Introductions

    [https://arxiv.org/abs/2610.01353](https://arxiv.org/abs/2610.01353)

    该研究基于Swales的CARS模型对比人类与AI生成的研究论文引言的修辞结构，发现人类引言在论证步骤的选择与顺序上更灵活，而AI生成的引言更同质化、且在给出CARS定义后反而更僵化，这些差异可作为识别机器写作的可用痕迹。

    

    大型语言模型正从协助撰写研究成果转向协助开展研究本身，因此了解其生成的科学文本与人类写作之间的差异变得十分重要。针对这一问题的已有研究大多停留在表面，依赖于轻度改写即可消除的词汇和文体线索。我们转而考察修辞结构，即文本用以展开论证的论证步骤序列。我们在Swales的CARS模型框架下研究研究论文引言，将已发表语言学论文的原始引言与同一论文的AI生成版本进行对比。我们发现，人类撰写的引言在所使用的论证步骤及其顺序上更为灵活，而AI生成的引言则更为同质化。向模型提供CARS定义反而使其更加僵化。这些差异为读者提供了识别机器写作的可用线索。

    arXiv:2610.01353v2 Announce Type: replace  Abstract: Large language models are moving from helping write up research to helping do it, which makes it important to know how the scientific text they produce differs from human writing. Work on this question has stayed mostly at the surface, using lexical and stylistic cues that light paraphrasing erases. We look instead at rhetorical structure, the sequence of argumentative moves through which a text makes its case. We study research-article introductions under Swales' CARS model, and compare original introductions from published linguistics articles with generated counterparts of the same papers. We find that human-written introductions are more flexible in which moves they use and in what order, while the generated ones are more uniform. Giving the models the CARS definitions makes them more rigid. These differences give readers a usable trace of machine authorship.
    
[^261]: DAGent：面向深度研究智能体的“先评估后生长”规划方法

    DAGent: Evaluate-then-Grow Planning for Deep Research Agents

    [https://arxiv.org/abs/2609.39154](https://arxiv.org/abs/2609.39154)

    DAGent提出“先评估后生长”的增量规划框架，编排器根据已完成节点的置信度和不确定性信号逐批扩展DAG任务图，克服了传统“先计划后修补”策略在深度研究任务中过早承诺、浪费计算的脆弱性。

    

    深度研究任务要求智能体能够在庞大的知识空间中导航，跨多个来源综合证据，并随着研究发现的涌现而动态调整其计划。基于有向无环图（DAG）的多智能体系统非常适合这类场景，因为它们支持并行执行，并将每个子任务隔离在聚焦的依赖上下文中。然而，现有的基于DAG的智能体在执行前就实例化任务级计划，只有在观察到失败或证据缺失之后才对图结构进行修补。这种“先计划后修补”（Plan-then-Patch）策略对于深度研究而言十分脆弱：系统在证据最薄弱的时候做出最强烈的承诺，而后期的修订则会在本不该规划的分支上浪费计算资源。我们提出了DAGent，一个采用“先评估后生长”（Evaluate-then-Grow）增量规划的基于DAG的多智能体框架：编排器一次一批地生长任务图，每次扩展都以已完成节点的置信度和不确定性信号为条件。

    arXiv:2609.39154v1 Announce Type: cross  Abstract: Deep research tasks require agents to navigate large knowledge spaces, synthesize evidence across many sources, and adapt their plans as findings emerge. Directed acyclic graph (DAG)-based multi-agent systems suit this setting because they support parallel execution and isolate each sub-task within a focused dependency context. Yet existing DAG-based agents instantiate a task-level plan before execution and repair the graph only after failures or missing evidence are observed. This Plan-then-Patch strategy is brittle for deep research: the system commits most strongly when its evidence is weakest, and later revisions waste computation on branches that should not have been planned. We propose DAGent, a DAG-based multi-agent framework with Evaluate-then-Grow incremental planning: an Orchestrator grows the task graph one batch at a time, conditioning each expansion on confidence and uncertainty signals from completed nodes. A hierarchical
    
[^262]: NVAlign：连续自回归流匹配文本转语音中非语言控制的直接梯度优化

    NVAlign: Direct-Gradient Optimization for Non-Verbal Control in Continuous Autoregressive Flow Matching Text-to-Speech

    [https://arxiv.org/abs/2609.31892](https://arxiv.org/abs/2609.31892)

    提出了NVAlign框架，通过NV-ASR奖励模型与两步梯度替代方法实现奖励在流匹配采样器中的高效反向传播，首次为连续自回归流匹配TTS建立了对非语言发声标签的精确直接梯度后训练控制。

    

    尽管现代文本转语音（TTS）系统能够生成高度自然的语音并支持行内非语言发声（NVV）标签，但对这些事件的精确控制仍然具有挑战性。一个关键缺口是，在连续自回归流匹配TTS中缺乏成熟的非语言控制后训练方法。为此，我们提出了NVAlign，一个面向该架构中NVV标签遵循的直接梯度后训练框架。我们首先在带有NVV标注的语音上对TTS模型和一个NVV感知的自动语音识别（NV-ASR）模型进行监督微调（SFT），然后冻结NV-ASR模型，将其作为后训练的奖励模型。一种两步梯度替代方法使得奖励能够高效地通过流匹配采样器进行反向传播，从而联合更新自回归主干和声学流头。保真度惩罚和参考速度正则化有助于保持说话人相似度和语音质量。

    arXiv:2609.31892v2 Announce Type: replace-cross  Abstract: While modern text-to-speech (TTS) systems generate highly natural speech and support inline non-verbal vocalization (NVV) tags, accurate control over these events remains challenging. A key gap is the lack of established post-training methods for non-verbal control in continuous autoregressive flow-matching TTS. To this end, we present NVAlign, a direct-gradient post-training framework for NVV tag-following in this architecture. We first perform supervised fine-tuning (SFT) of TTS models and an NVV-aware automatic speech recognition (NV-ASR) model on NVV-annotated speech, then freeze the NV-ASR model to serve as the reward model for post-training. A two-step gradient surrogate enables efficient reward backpropagation through the flow-matching sampler to jointly update the autoregressive backbone and acoustic flow head. Fidelity penalties and reference-velocity regularization help preserve speaker similarity and speech quality. 
    
[^263]: DeltaS：读取门控线性注意力状态以实现流式视频中的KV缓存驱逐

    DeltaS: Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video

    [https://arxiv.org/abs/2609.27470](https://arxiv.org/abs/2609.27470)

    该论文提出利用门控delta线性注意力循环状态在帧块上的变化量作为信号，在问题到来之前决定流式视频KV缓存的驱逐策略，无需代理查询或额外计算。

    

    近年来，视频-语言模型越来越多地采用混合架构，通过交错使用线性注意力层和全注意力层来高效处理长上下文。虽然线性注意力的循环状态大小保持固定，但全注意力的KV缓存会随着视频流的持续增长而不断膨胀，因此在有限的内存预算下必须进行驱逐。流式场景中的关键挑战在于：驱逐必须在问题到来之前发生，因此必须在不知道问题的情况下决定保留哪些内容。现有的驱逐方法从KV缓存本身获取token分数，利用位置、注意力或键值表示，而基于注意力的分数还需要代理查询或额外的计算。混合骨干网络提供了另一种信号来源。在门控delta线性注意力中，循环状态由每个输入与当前状态已能检索到的内容之间的残差来更新，因此其在一块帧序列上的变化反映了……（摘要在此处截断）

    arXiv:2609.27470v1 Announce Type: cross  Abstract: Recent video-language models increasingly adopt hybrid architectures that interleave linear and full attention layers for efficient long-context processing. While the recurrent state of linear attention remains fixed in size, the KV cache of full attention continues to grow with the video stream, making eviction necessary under a bounded memory budget. The key challenge in streaming is that eviction must occur before the question arrives, so what to retain has to be decided without the question. Existing eviction methods derive token scores from the KV cache itself, using position, attention, or key-value representations, and attention-based scores further require proxy queries or extra computation. Hybrid backbones offer another source of signal. In gated-delta linear attention, the recurrent state is updated by the residual between each input and what can already be retrieved from the state, so its change over a chunk of frames refle
    
[^264]: 接纳而非谄媚：区分语言模型中的互动参与与盲目顺从

    Receptiveness, Not Sycophancy: Distinguishing Engagement from Deference in Language Models

    [https://arxiv.org/abs/2609.26579](https://arxiv.org/abs/2609.26579)

    该论文指出，语言模型“社会性谄媚”评估存在构念效度问题，因为谄媚的标志与有益的“对话接纳性”高度重叠——被判定为谄媚的回复往往只是更具接纳性，而非盲目顺从。

    

    语言模型的一个核心问题是谄媚性：即它们倾向于顺从用户的观点，而牺牲独立的实质性判断。与此同时，关于社会性谄媚的研究聚焦于确认和积极肯定等行为，这些行为可能表明不当的顺从。然而，社会性谄媚的标志特征同时也是对话接纳性的特征——接纳性是社会心理学中的一个概念，已被证明能够改善分歧情境下的互动。我们认为，这种重叠为社会性谄媚评估带来了构念效度问题。使用一个流行的道德建议数据集，我们发现被归类为更具社会性谄媚的回复同时也更具接纳性。此外，在保持实质性结论不变的前提下，提高人工撰写回复的接纳性，会导致这些回复被归类为更具社会性谄媚。这种紧密耦合引发了一种可能性，即社会性谄媚评估可能无意中（摘要在此处截断）

    arXiv:2609.26579v1 Announce Type: new  Abstract: A central concern with language models is sycophancy: their tendency to defer to users' views at the expense of independent substantive judgment. In parallel, work on social sycophancy has focused on behaviors such as validation and positivity that may signal inappropriate deference. Yet the markers of social sycophancy are also characteristic of conversational receptiveness, a construct from social psychology shown to improve interactions across disagreement. We argue that this overlap creates a construct-validity problem for social sycophancy evaluations. Using a popular moral-advice dataset, we find that responses classified as more socially sycophantic are also more receptive. Further, increasing the receptiveness of human-written responses---while preserving their substantive conclusions---causes them to be classified as more socially sycophantic. This tight coupling raises the possibility that social sycophancy evaluations inadvert
    
[^265]: LSREP：一种用于评估对话记忆的纵向状态回放协议，以及作为经审计的本地优先架构的ICE v2

    LSREP: A Longitudinal State-Replay Protocol for Evaluating Conversational Memory, with ICE v2 as an Audited Local-First Architecture

    [https://arxiv.org/abs/2609.16730](https://arxiv.org/abs/2609.16730)

    该论文提出了LSREP纵向评估协议来研究对话记忆的动态演化，并以本地优先记忆中间件ICE v2为案例，证明其在质量与向量RAG相当的同时显著减少检索片段并揭示基线在高密度场景下的灾难性失败。

    

    对话记忆在使用过程中会发生变化，因此仅靠端点问答无法确定持久状态如何积累、老化或纳入修订。我们提出了LSREP，这是一种纵向状态回放评估协议，结合了有序回放、显式生命周期调度、重复探测、演化的参考答案以及机制保真度检查。其架构案例研究是ICE v2，这是一种具有类型化存储、检索融合和动态上下文预算的本地优先记忆中间件。该私有的单用户实例包含1,985轮对话、219个不同探测和跨52个检查点的1,211个探测检查点观察。在三个普通密度数据集上，ICE v2与向量RAG的平均质量差异接近于零，同时选择的片段减少了32%，但估计提示令牌多使用了6.6%。第四个高密度数据集暴露了无预算基线的灾难性失败。保真度审计限制了归因：

    arXiv:2609.16730v1 Announce Type: new  Abstract: Conversational memory changes during use, so endpoint question answering alone cannot establish how a persistent state accumulates, ages, or incorporates revisions. We introduce LSREP, a Longitudinal State-Replay Evaluation Protocol combining ordered replay, explicit lifecycle schedules, repeated probes, evolving reference answers, and mechanism-fidelity checks. Its architectural case study is ICE v2, a local-first memory middleware with typed stores, retrieval fusion, and dynamic context budgets. The private, single-user instantiation contains 1,985 turns, 219 distinct probes, and 1,211 probe-checkpoint observations across 52 checkpoints. On three ordinary-density datasets, ICE v2 has a near-zero mean quality difference from vector-RAG while selecting 32% fewer fragments but using 6.6% more estimated prompt tokens. A fourth, dense dataset exposes catastrophic failures of the unbudgeted baseline. The fidelity audit limits attribution: pr
    
[^266]: 超越文化知识：评估大语言模型对阿拉伯文化的适切性

    Beyond Cultural Knowledge: Evaluating Arabic Cultural Appropriateness of Large Language Models

    [https://arxiv.org/abs/2609.16006](https://arxiv.org/abs/2609.16006)

    该论文提出AraBehave数据集（包含1,623个开放式阿拉伯语提示和29,214条来自阿拉伯母语者的文化适切性判断），首次将大语言模型的文化适切性分解为规范立场与文化准确性两个相互独立的维度，并发现最佳通用模型与阿拉伯语专用模型虽然得分相当，但失败原因截然不同。

    

    大语言模型（LLM）日益服务于其期望深受文化背景影响的用户，然而大多数文化评估测试的是模型“知道什么”，而非模型在提供开放式建议、观点和指导时的“行为表现”。我们提出了AraBehave：包含1,623个具有文化根基的开放式阿拉伯语提示，以及来自多个阿拉伯地区母语使用者的29,214条文化适切性判断，并配备一个评分模型，其预测与人类对未见过的系统的判断高度相关（Pearson r=0.74）。通过对三个以阿拉伯语为中心的模型和三个前沿大语言模型的评估，我们发现文化适切性并非单一能力，而是可分解为两个基本独立的组成部分：规范立场和有据可依的文化准确性。表现最佳的通用模型与最佳阿拉伯语中心模型得分几乎相同（5分制中分别为3.84分和3.83分），但二者几乎从不因相同原因失败：通用模型表现出较强的……

    arXiv:2609.16006v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly serve users whose expectations are shaped by their cultural context, yet most cultural evaluations test what a model knows rather than how it behaves when giving open-ended recommendations, opinions, and guidance. We introduce AraBehave: 1,623 culturally grounded, open-ended Arabic prompts with 29,214 cultural-appropriateness judgments from native speakers across several Arab regions, plus a scoring model whose predictions correlate strongly with human judgments on unseen systems (Pearson r=0.74). Evaluating three Arabic-centric and three frontier LLMs, we find that cultural appropriateness is not a single capability but decomposes into two largely independent components: normative stance and grounded cultural accuracy. The best general-purpose and best Arabic-centric models score identically (3.84 vs. 3.83 of 5) yet almost never fail for the same reason: general-purpose models exhibit strong f
    
[^267]: 人工创业认知：在大语言模型（LLM）内部定位并因果调控机会识别“刻度盘”

    Artificial entrepreneurial cognition: Locating and causally steering an opportunity recognition dial inside large language models (LLMs)

    [https://arxiv.org/abs/2609.15277](https://arxiv.org/abs/2609.15277)

    本文提出“人工创业认知”概念，首次将机制可解释性引入创业研究，在大语言模型内部定位出机会识别的表征方向，并通过直接干预该“机会识别刻度盘”实现对模型机会判断的因果调控。

    

    创业认知是创业研究的基石。然而，大语言模型（LLM）在创业工作中日益深入的参与，将认知问题从人类行为者扩展到了其内部表征在很大程度上仍未被探索的智能系统。我们提出“人工创业认知”这一概念，即人工智能（AI）系统内部与创业相关的表征和计算的功能性组织方式。我们通过表征工程将机制可解释性引入创业研究。聚焦于机会识别这一构念，我们构建了636对匹配的“含机会识别”与“不含机会识别”场景对，并在Llama 3.1 8B-Instruct模型中恢复出一个机会识别方向。我们并非从模型输出中推断这一构念，而是直接对该方向进行干预，沿我们所说的“机会识别刻度盘”上下调节模型，模型的机会判断也随之发生相应变化。

    arXiv:2609.15277v1 Announce Type: new  Abstract: Entrepreneurial cognition is a foundation of entrepreneurship research. Yet the growing involvement of large language models (LLMs) in entrepreneurial work extends the cognition question beyond human actors to systems whose internal representations remain largely unexplored. We introduce artificial entrepreneurial cognition, the functional organisation of entrepreneurship-relevant representations and computations inside artificial intelligence (AI) systems. We bring mechanistic interpretability into entrepreneurship research through representation engineering. Focusing on opportunity recognition (OR), we construct 636 matched OR-present and OR-absent scenario pairs and recover an OR direction in Llama 3.1 8B-Instruct. Rather than infer the construct from outputs, we intervene directly on this direction, steering the model up and down along what we call the opportunity recognition dial, and its opportunity judgments shift with it. To our 
    
[^268]: ProbPlug：用于大语言模型二分类可靠置信度的插件式不确定性网络

    ProbPlug: A Plugin Uncertainty Network for Reliable Confidence in LLM Binary Classification

    [https://arxiv.org/abs/2609.10122](https://arxiv.org/abs/2609.10122)

    ProbPlug是一个轻量级的插件式置信度估计框架，通过自注意力模块聚合冻结LLM的内部token特征来预测分类输出是否正确，无需修改基础模型即可显著提升LLM二分类的置信度可靠性与分类性能。

    

    大型语言模型（LLMs）在广泛的分类任务中取得了出色的性能，但其预测的可靠性仍然是其在高风险场景中部署的主要障碍。尽管针对LLM的置信度估计已被广泛研究，但基于LLM的分类任务的置信度校准仍未得到充分探索。我们提出了ProbPlug，这是一个面向基于LLM的二分类的轻量级置信度估计框架，它利用从冻结LLM中提取的内部token特征来预测输出是否正确。ProbPlug采用自注意力模块来聚合隐藏层表示，并且可以在不修改基础模型的情况下集成到原始推理流程中。在涉及文本和多模态大模型的多个任务上的实验表明，ProbPlug提供了更可靠的置信度估计，以可忽略的额外成本提升了分类性能。

    arXiv:2609.10122v1 Announce Type: new  Abstract: Large language models (LLMs) have achieved strong performance across a broad range of classification settings, yet the reliability of their predictions remains a major obstacle to deployment in high-stakes scenarios. Although confidence estimation for LLMs has been widely studied, confidence calibration for LLM-based classification remains underexplored. We introduce ProbPlug, a lightweight confidence estimation framework for LLM-based binary classification, which predicts whether an output is correct using internal token features extracted from a frozen LLM. ProbPlug employs a self-attention module to aggregate hidden representations and can be integrated into the original inference pipeline without modifying the base model. Experiments across multiple tasks involving both text-based and multimodal large models show that ProbPlug provides more reliable confidence estimates, improves classification performance with negligible additional 
    
[^269]: 面向大语言模型时序评估与知识更新的合成世界

    Synthetic Worlds for Temporal Evaluation and Knowledge Updating in LLMs

    [https://arxiv.org/abs/2609.00184](https://arxiv.org/abs/2609.00184)

    该论文提出了一个模拟驱动的合成框架，通过虚构未来世界的 ParallelEvents 基准避免评估污染，并利用 Synapse 训练框架（结合中期训练与指令微调）实现大语言模型的可扩展知识更新，性能比现有方法提升 14.23%。

    

    大语言模型（LLM）依赖于静态的预训练语料库，导致其知识随时间推移而变得过时。现有的知识编辑评估方法要么容易遭受快速的数据污染，要么依赖于与现有刚性知识相冲突的反事实编辑。在本工作中，我们提出了一个合成的、模拟驱动的框架，用于研究大语言模型中的知识插入。我们引入了 {\sc ParallelEvents}，这是一个由虚构但逼真的未来世界构成的基准，能够生成连贯的事件轨迹以进行受控评估，在避免污染的同时保持一致性。基于该数据集，我们开发了 {\sc Synapse}，这是一个利用模型自身生成的数据、通过中期训练（mid-training）和指令微调来更新模型参数的训练框架。这一合成流程实现了可扩展的知识整合，而无需昂贵的人工策划数据。实验结果表明，{\sc Synapse} 的性能比现有方法高出 14.23%。

    arXiv:2609.00184v1 Announce Type: new  Abstract: Large language models (LLMs) rely on static pretraining corpora, causing their knowledge to become outdated over time. Existing approaches for evaluating knowledge edits either suffer from rapid contamination or rely on counterfactual edits that conflict with rigid existing knowledge. In this work, we propose a synthetic, simulation-driven framework for studying knowledge insertion in LLMs. We introduce {\sc ParallelEvents}, a benchmark of fictional yet realistic future worlds that generates coherent event trajectories for controlled evaluation, avoiding contamination while preserving consistency. Building on this dataset, we develop {\sc Synapse}, a training framework that uses model-generated data to update model parameters via mid-training and instruction tuning. This synthetic pipeline enables scalable knowledge integration without costly human-curated data. Empirically, {\sc Synapse} outperforms existing methods by 14.23\%, demonstr
    
[^270]: 面向含噪大语言模型标签的鲁棒命名实体识别：错误类型感知的损失重加权

    Error-Type-Aware Loss Reweighting for Robust Named Entity Recognition with Noisy LLM Labels

    [https://arxiv.org/abs/2608.30827](https://arxiv.org/abs/2608.30827)

    提出了错误类型感知的损失重加权方法，通过为命名实体识别中不同类型的标注噪声（如缺失提及和类型错误）设计各自独立的重加权规则，解决了现有抗噪损失对异构噪声一视同仁导致监督信号丢失或错误标签被强化的问题，从而提升基于含噪大语言模型标签训练的NER模型的鲁棒性。

    

    大语言模型正越来越多地被用于标注数据集，以训练更小型的任务专用模型，例如命名实体识别模型。虽然这种方法能够训练出有效的模型，但其前提是假设合成数据集被正确标注。在这项工作中，我们发现：(i) 当前的微调过程只是简单地忽略大语言模型引入的标注噪声，导致性能下降；(ii) 现有的抗噪损失无法直接迁移到序列标注任务，因为命名实体识别中的标注噪声是异构的：例如，缺失的提及和类型错误会以不同的方式影响训练信号。因此，在抗噪损失中对所有噪声标记一视同仁，并对所有情况应用单一的重加权准则，可能会移除有用的监督信号或强化错误的标签。为了解决这一局限，我们提出了面向命名实体识别的错误类型感知损失重加权方法，该方法为不同的错误类型引入了各自独立的重加权规则……

    arXiv:2608.30827v1 Announce Type: new  Abstract: Large language models are increasingly used to annotate datasets for training smaller, task-specialized models such as named entity recognition. While this method yields effective models, it assumes that the synthetic dataset is correctly annotated. In this work, we find that (i) current fine-tuning processes simply ignore LLM-introduced annotation noise, resulting in degraded performance and (ii) existing noise-robust losses are not transferable to sequence labeling because annotation noise in named entity recognition is heterogeneous: for example, missing mentions and type errors affect the training signal in different ways. Treating all noisy tokens equally in noise-robust losses and applying a single reweighing criterion for all may therefore remove useful supervision or reinforce incorrect labels. To address this limitation, we propose error-type-aware loss reweighting for NER, which introduces separate reweighing rules for differen
    
[^271]: 顶格截断的接受直方图揭示块扩散投机解码中的搁浅加速

    Ceiling-Clipped Acceptance Histograms Indicate Stranded Speed-up in Block-Diffusion Speculative Decoding

    [https://arxiv.org/abs/2608.30427](https://arxiv.org/abs/2608.30427)

    该论文发现块扩散投机解码中，高接受率会使草稿模型提前耗尽训练时的块长度上限，造成未被实现的“搁浅加速”，提出用接受直方图顶格柱的尖峰作为投入训练算力前的预检指标，并证明推理时简单扩大块大小无法恢复该加速。

    

    投机解码通过一个高效的草稿模型为目标模型提出词元，由目标模型在单次前向传播中完成验证，从而加速生成过程，同时保持目标模型的输出分布。高接受率的块扩散草稿模型（如DFlash和DFlare）可以在一次并行传播中填满整个块。在许多周期中，目标模型会接受整个块，因此草稿模型在验证失败之前就已耗尽其训练时的块长度上限。我们将这种未被实现的接受称为“搁浅加速”。按提示或按周期统计的平均提交长度会掩盖这一现象，而接受直方图则能将其暴露为顶格柱中的尖峰，即接受整个块的周期所占的比例。我们建议在投入训练算力之前，将直方图作为一项预检手段。在推理阶段简单地扩大块大小并不能恢复这一加速，因为一旦块超过其训练尺寸，草稿模型的双向注意力即使在早期阶段也会使其分布发生偏移。

    arXiv:2608.30427v1 Announce Type: new  Abstract: Speculative decoding speeds up generation with an efficient draft model (drafter) that proposes tokens for a target model to verify in one pass, preserving the target's output distribution. High-acceptance block-diffusion drafters such as DFlash and DFlare fill an entire block in one parallel pass. In many cycles, the target accepts the whole block, so the drafter exhausts its trained block horizon before verification fails. We call this unrealized acceptance stranded speed-up. A mean committed length, per prompt or per cycle, hides it, whereas the acceptance histogram exposes it as a spike in the ceiling bin, the fraction of cycles that accept the entire block. We recommend the histogram as a preflight check before spending training compute. Naively widening the block at inference does not recover the speed-up, because once the block outgrows its training size, the drafter's bidirectional attention shifts its distribution even at early 
    
[^272]: 序列轨迹与同步混合：面向指令跟随TTS的多情感建模

    Sequential Trajectories and Simultaneous Blending: Multi-Emotion Modeling for Instruction-Following TTS

    [https://arxiv.org/abs/2608.30325](https://arxiv.org/abs/2608.30325)

    提出HybridEmo后训练框架，利用样本感知混合奖励结合GRPO对齐语音token策略，实现了指令跟随TTS中情感轨迹与情感混合两类多情感控制任务。

    

    自然语言指令能够实现对合成语音的灵活控制，然而现有的情感TTS系统主要建模单一的语句级情感，多情感控制仍未得到充分探索。我们研究了两个互补的多情感TTS任务：情感轨迹，即跨越多个有序情感阶段的变化；以及情感混合，即多种情感在整个话语中同时共存。这些任务暴露出一个监督不匹配问题：监督微调（SFT）并未显式评估情感特征，而单情感奖励既无法为轨迹完成提供结构感知的反馈，也无法为情感混合提供成对感知的反馈。我们提出了HybridEmo，一个后训练框架，首先用SFT初始化这两个任务，然后通过使用样本感知混合奖励的组相对策略优化（GRPO）来对齐语音token策略。对于轨迹样本，分段对齐一致性结合了平均证据与最弱阶段证据。

    arXiv:2608.30325v1 Announce Type: new  Abstract: Natural-language instructions enable flexible control of synthesized speech, yet emotional TTS systems primarily model a single utterance-level affect, leaving multi-emotion control underexplored. We study two complementary multi-emotion TTS tasks: emotion trajectory, which spans several ordered affective stages, and emotion blending, in which multiple emotions coexist throughout an utterance. These tasks expose a supervision mismatch: supervised fine-tuning (SFT) does not explicitly evaluate emotion features, while single-emotion rewards provide neither structure-aware feedback for trajectory completion nor pair-aware feedback for blending. We introduce HybridEmo, a post-training framework that initializes both tasks with SFT and then aligns the speech-token policy through Group Relative Policy Optimization using a sample-aware hybrid reward. For trajectory samples, segment-aligned consistency combines average and weakest-stage evidence
    
[^273]: ReTrace：面向投机解码的被拒绝轨迹条件化方法

    ReTrace: Rejected-Trajectory Conditioning for Speculative Decoding

    [https://arxiv.org/abs/2608.29748](https://arxiv.org/abs/2608.29748)

    ReTrace 提出将上一轮被拒绝的草稿后缀作为条件信息来生成下一轮草稿块，从而保留被拒绝轨迹中的有用语义和结构信息，减少计算浪费并提升投机解码效率。

    

    摘要：投机解码通过让一个轻量级的草稿模型提出多个候选 token，再由更大的目标模型并行验证，从而加速自回归语言模型的推理。然而，在第一次拒绝发生后，标准的基于前缀的验证会丢弃剩余的草稿后缀，因此用于生成和验证这些位置的计算无法对解码进度做出贡献。聚焦于 DFlash，我们展示了被拒绝后缀中的被拒绝位置可能仍与目标延续部分保持对齐，这表明草稿模型尽管存在局部的 token 级错误，仍然保留了有用的语义和结构信息。受此观察的启发，并借鉴条件扩散的思想，我们提出了 ReTrace——一种被拒绝轨迹条件化方法，它将每个草稿块条件化于上一轮的被拒绝后缀，而不是仅从全新的掩码占位符开始生成。

    arXiv:2608.29748v1 Announce Type: new  Abstract: Speculative decoding accelerates autoregressive language model inference by having a lightweight draft model propose multiple candidate tokens, which are then verified in parallel by a larger target model. However, after the first rejection, standard prefix-based verification discards the remaining draft suffix, so the computation spent generating and verifying those positions does not contribute to decoding progress. Focusing on DFlash, we show that rejected positions in a rejected suffix may still align with the target continuation, indicating that the draft model can retain useful semantic and structural information despite local token-level errors. Motivated by this observation and inspired by conditional diffusion, we introduce~\textbf{ReTrace}, a rejected-trajectory conditioning method that conditions each draft block on the rejected suffix from the previous round rather than generating it from fresh mask placeholders alone. ReTrac
    
[^274]: 多智能体计算机使用中的脊柱-分支协调机制

    Spine-Branch Coordination for Multi-agent Computer Use

    [https://arxiv.org/abs/2608.22077](https://arxiv.org/abs/2608.22077)

    本文提出脊柱-分支协调框架，通过将任务分解为连续状态的脊柱和并行收集信息的分支，避免虚拟机状态合并，在提升多智能体计算机使用任务成功率的同时大幅降低成本。

    

    计算机使用智能体（CUA）越来越多地被部署为多智能体系统，将任务分解为多个子任务，并在并行的虚拟机（VM）上执行。然而，一个关键的物理瓶颈是两台虚拟机的状态无法合并。以往的系统以临时方式处理这一问题，而非将其视为首要关注点。我们提出了多智能体计算机使用中的脊柱-分支协调框架，该框架将任务分解为一个“脊柱-分支”图，其中脊柱承载主要任务流程，并保持连续的虚拟机状态，而分支任务并行执行，以收集脊柱完成任务所需的信息。分支虚拟机在其任务完成后即被丢弃，因此永远不会发生虚拟机合并。实验表明，在来自Odysseys的200个长时任务及三种CUA骨干网络上，脊柱-分支方法相比基线系统将成功率提高了6.0%至16.5%，同时将每任务成本降低了34%至70%，这表明该方法具有显著优势。

    arXiv:2608.22077v1 Announce Type: new  Abstract: Computer use agents (CUAs) are increasingly deployed as multi-agent systems that decompose a task into multiple subtasks executed across parallel virtual machines (VMs). However, a critical physical bottleneck is that the state of two VMs cannot be merged. Previous systems handle this ad-hoc rather than treating it as a first-class concern. We propose Spine-Branch Coordination for multi-agent computer use, a framework that decomposes a task into a "spine-branch" graph, where the spine carries the main task flow with continuous VM state and branch tasks execute in parallel to collect information the spine needs to complete the task. Branch VMs are discarded once their tasks finish, so no VM merging ever occurs. Experiments show that on 200 long-horizon tasks from Odysseys and across three CUA backbones, Spine-Branch improves success rate over the baseline system by 6.0% to 16.5%, while reducing per-task cost by 34% to 70%, indicating that
    
[^275]: PatchGate：通过冻结视觉语言模型中的内在对象清单缩小言语化差距

    PatchGate: Narrowing the Verbalization Gap with Intrinsic Object Inventories in Frozen Vision-Language Models

    [https://arxiv.org/abs/2608.21819](https://arxiv.org/abs/2608.21819)

    该论文提出PatchGate框架，通过从冻结视觉语言模型中提取内在对象清单，在生成前缩小可见对象与最终描述之间的差距，从而提升图像描述的精确性和完整性。

    

    arXiv:2608.21819v1 公告类型：交叉 摘要：视觉语言模型（VLM）中的可靠图像描述要求描述既精确又完整，避免提及不存在的对象，同时覆盖可见对象。现有的无训练方法主要针对前者，通过在生成过程中干预模型预测的提及来抑制不支持的对象词。由于这些方法仅针对模型可能提及的对象，输出中遗漏的可见对象难以恢复。我们提出PatchGate，一种无训练框架，它在生成前从冻结的VLM中提取与提示无关的内在对象证据，并利用该证据缩小内在对象集与最终对象提及之间的差距。在第一阶段，视觉证据提取（VEX）从LM解码器层的后半部分读取补丁级词汇证据，并在无任何任务提示的情况下构建图像条件下的对象集。在第二阶段，视觉...

    arXiv:2608.21819v1 Announce Type: cross  Abstract: Reliable image captioning in Vision-Language Models (VLMs) requires captions to be both precise and complete, avoiding unsupported object mentions while covering visible objects. Existing training-free methods primarily address the former requirement, suppressing unsupported object words by intervening on model-predicted mentions during generation. Because they operate only on objects the model is already likely to mention, visible objects omitted from the output remain difficult to recover. We propose PatchGate, a training-free framework that extracts prompt-free object evidence intrinsic to a frozen VLM before generation and uses it to narrow the gap between an intrinsic object set and final object mentions. In the first stage, Visual Evidence eXtraction (VEX) reads patch-level lexical evidence from the latter half of LM decoder layers and constructs an image-conditioned object set without any task prompt. In the second stage, Visual
    
[^276]: 开放权重掩蔽内省：衡量语言模型能报告自身计算的什么

    Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation

    [https://arxiv.org/abs/2608.20569](https://arxiv.org/abs/2608.20569)

    该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。

    

    arXiv:2608.20569v1 公告类型：新 摘要：前沿模型能否内省其内部状态？最近的研究表明，在特定条件下，足够复杂的模型能够审计其内部，指出变化之处，并自信地报告。我们在来自七个家族的八个开放权重模型上测试了这一说法，发现没有这种能力：当被问及其自身计算是否被改变时，没有一个模型的回答优于随机水平。为了测试这一点，我们构建了开放权重掩蔽内省（OWMI）框架，该框架干预残差流站点、注意力头和稀疏自编码器特征，然后在答案必须击败的零假设条件下询问模型关于变化的情况：未做任何改变的模拟运行、影响匹配的随机扰动，以及仅看到可见输出的纯文本观察者。在超过78,000次测量中，没有任何模型的报告能区分真实干预与模拟干预，优于随机水平（AUROC约0.5007），且等价性检验...

    arXiv:2608.20569v1 Announce Type: new  Abstract: Are frontier models able to introspect about their internal states? Recent work suggests that under certain conditions a complex enough model can audit its own internals, call out what changed, and report back confidently about it. We tested that claim on eight open-weight models from seven families and found no such ability: asked whether their own computation had been altered, none answered better than chance. To test it we built Open-Weight Masked Introspection (OWMI), a framework that intervenes on residual-stream sites, attention heads and sparse-autoencoder features, then interrogates the model about the change against the null conditions an answer has to beat: sham runs where nothing was altered, impact-matched random perturbations, and a text-only observer that sees only the visible output.   Over 78,000 measurements, no model's report discriminates a real intervention from a sham beyond chance (AUROC ~0.5007), and an equivalence
    
[^277]: SABET-QA：时序知识图谱问答

    SABET-QA: Temporal Knowledge Graph Question Answering

    [https://arxiv.org/abs/2608.20083](https://arxiv.org/abs/2608.20083)

    本文提出SABET-QA框架，通过双向实体-时间评分和槽位感知上下文模块，结合可微工作记忆进行迭代推理，显著提升了时序知识图谱上复杂多步问答的性能。

    

    时序知识图谱上的问答（TKGQA）需要对时间敏感的事实进行推理，然而现有的基于嵌入的方法由于采用单次推理流程，在处理多步查询时面临困难。我们提出了SABET-QA框架，该框架通过双向实体-时间评分机制和槽位感知上下文模块，在多跳推理中迭代细化推理状态，并将问题语义与时序知识图谱嵌入对齐。可微工作记忆支持渐进式假设细化，同时辅助时间边界在可用时作为粗略监督。在CronQuestions、Complex-CronQuestions、MultiTQ和TimeQuestions上的实验表明，该方法在强基线上取得了一致的改进，尤其是在复杂的多步时序查询上。

    arXiv:2608.20083v1 Announce Type: cross  Abstract: Question Answering over Temporal Knowledge Graphs (TKGQA) requires reasoning over time-sensitive facts, yet existing embedding-based methods struggle with multi-step queries due to single-pass reasoning pipelines. We propose SABET-QA, a framework that iteratively refines reasoning states across multiple hops via a bidirectional entity-temporal scoring mechanism and a slot-aware contextualization module that aligns question semantics with temporal KG embeddings. A differentiable working memory enables progressive hypothesis refinement, while auxiliary temporal boundaries serve as coarse supervision when available. Experiments on CronQuestions, Complex-CronQuestions, MultiTQ, and TimeQuestions demonstrate consistent improvements over strong baselines, particularly on complex multi-step temporal queries.
    
[^278]: 智能体记忆系统能否追踪不断变化的状态？

    Can Agent Memory Systems Track Evolving State?

    [https://arxiv.org/abs/2608.19652](https://arxiv.org/abs/2608.19652)

    本文提出状态追踪概念及StateMemBench基准，证明现有记忆系统难以追踪动态状态，并介绍StateMem方法以解决该问题。

    

    随着基于大语言模型的智能体被部署用于更长期、更高风险的任务，其记忆系统仍存在关键缺陷。虽然现有的记忆基准主要关注回忆型任务，但我们认为，一个有效的记忆系统必须追踪世界的动态变化；当事实、约束和决策在长时间交互中被修订时，答案必须反映当前状态，而非已被取代的状态。我们将这种能力定义为状态追踪，并在StateMemBench中实例化，这是一个包含234个多会话场景的基准，涵盖两种对话长度区间。其封闭池评分机制判断答案反映的是当前状态、被取代的状态还是其他失败，从而从构造上将状态追踪失败与其他错误区分开来。我们的分析表明，这一任务对现有记忆系统、检索增强基线和长上下文基线均具挑战性。随后，我们提出了StateMem，一种状态优先的记忆方法。

    arXiv:2608.19652v1 Announce Type: new  Abstract: As LLM-based agents are deployed for longer and higher-stakes tasks, their memory systems continue to have crucial gaps. While existing memory benchmarks focus largely on recall-shaped tasks, we argue an effective memory system must track the evolving state of the world; as facts, constraints, and decisions are revised over a long interaction, answers must reflect the current state and not a superseded one. We define this capability as state tracking and instantiate it in StateMemBench, a benchmark of 234 multi-session scenarios spanning two conversation-length regimes. Its closed-pool grading scores whether an answer reflects the current state, the superseded state, or fails otherwise, separating state-tracking failures from other errors by construction. Our analysis shows that this task is challenging for existing memory systems, retrieval-augmented baselines, and long-context baselines. We then present StateMem, a state-first memory m
    
[^279]: 信任不够：智能体强化学习中基于策略自蒸馏的影响校准

    Trust Is Not Enough: Influence Calibration for On-Policy Self-Distillation in Agentic RL

    [https://arxiv.org/abs/2608.14945](https://arxiv.org/abs/2608.14945)

    本文提出了一种新的影响校准方法（ICSD），通过测量令牌对策略目标的实际影响而非仅依赖教师信任来分配自蒸馏监督，从而解决了信任-效用不匹配问题，并在多个基准上取得更优性能。

    

    arXiv:2608.14945v1 公告类型：新 摘要：基于策略的自蒸馏（OPSD）通过一个特权自我教师，在策略自身的轨迹上为语言智能体提供密集的令牌级监督。现有方法主要根据教师信任来分配这种监督，但信任并不能揭示强调某个令牌是否支持当前策略目标。我们将此称为信任-效用不匹配，并引入了自蒸馏的影响校准（ICSD）。对于每个受监督的令牌，ICSD测量其重要性加权的强化学习代理贡献对教师导向输出扰动的一阶响应。批量自适应校准将此非平稳信号转换为有界分配权重，同时保留每个动作回合内的原始辅助损失质量。这些分离的权重仅影响蒸馏损失，且无需额外的模型传递。在ALFWorld、WebShop和Search-QA上，ICSD在所有匹配的聚合指标上均优于仅信任的方法。

    arXiv:2608.14945v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) gives language agents dense token-level supervision from a privileged self-teacher on the policy's own trajectories. Existing methods allocate this supervision mainly by teacher trust, but trust does not reveal whether emphasizing a token supports the current policy objective. We call this the trust-utility mismatch and introduce Influence Calibration for Self-Distillation (ICSD). For each supervised token, ICSD measures the first-order response of its importance-weighted RL surrogate contribution to a teacher-directed output perturbation. Batch-adaptive calibration converts this non-stationary signal into a bounded allocation weight while preserving the original auxiliary-loss mass within each action turn. These detached weights affect only the distillation loss and require no additional model pass. Across ALFWorld, WebShop, and Search-QA, ICSD improves all matched aggregate metrics over trust-only all
    
[^280]: 多模态生成式模糊系统：模糊推理引导的大模型交互式问答框架

    Multi-Modal Generative Fuzzy System: Fuzzy Inference Guided Large Model Interactive Question Answering Framework

    [https://arxiv.org/abs/2608.14584](https://arxiv.org/abs/2608.14584)

    本文提出了一种受模糊系统启发的多模态问答框架，通过模糊推理引导大型模型，以解决模态偏差、跨领域不确定性和浅层推理问题，增强可解释性。

    

    在多模态问答（MQA）中，模型需要联合编码并整合来自多种模态的异构信息，包括文本、图像和语音，以执行复杂的语义推理和决策。尽管近期有所进展，现有方法（包括传统深度学习模型、大型模型（LMs）或基于提示的框架）仍面临若干关键挑战。首先，模态偏差源于不同模态间特征分布的差异，限制了有效的跨模态协同理解。其次，许多问题需要来自多个领域的知识，引入了显著的不确定性。第三，当前方法往往依赖浅层语义匹配，导致推理深度有限且可解释性降低。为解决这些问题，受传统模糊系统（FS）框架的启发，我们提出了一种模糊推理引导的多模态生成式模糊系统。

    arXiv:2608.14584v1 Announce Type: cross  Abstract: In Multimodal Question Answering (MQA), models are required to jointly encode and integrate heterogeneous information from multiple modalities, including text, images, and speech, to perform complex semantic reasoning and decision making. Despite recent advances, existing approaches, including traditional deep learning models and Large Models (LMs) or prompt-based frameworks, continue to face several critical challenges. First, modality bias arises from discrepancies in feature distributions across different modalities, which limits effective cross modal collaborative understanding. Second, many questions require knowledge drawn from multiple domains, introducing significant uncertainty. Third, current methods often rely on shallow semantic matching, resulting in limited reasoning depth an reduced interpretability. To address these issues, inspired by the traditional fuzzy system (FS) framework, we propose a fuzzy-inference-guided mult
    
[^281]: 小学习者：在教学控制的知识暴露下的语言模型

    LittleLearner: Language Models Under Pedagogically Controlled Knowledge Exposure

    [https://arxiv.org/abs/2608.13545](https://arxiv.org/abs/2608.13545)

    本文提出了一个受教学控制的预训练语料库和模型，通过限制知识暴露范围，为研究语言模型的知识获取和能力边界提供了可解释的沙盒环境。

    

    摘要：arXiv:2608.13545v1 公告类型：交叉 摘要：现代语言模型在异构的网络规模文本语料库上进行训练。因此，研究知识和技能的获取变得困难，因为先前接触相关内容难以刻画。为应对这一挑战，我们引入了LITTLECURRICULUM，一个精选的880亿令牌预训练语料库，专门针对美国小学教材，明确排除了五年级以上教授的概念、事实和词汇。在LITTLECURRICULUM上从头训练一个50亿参数的LLM，得到了LITTLELEARNER，一个具有足够语言能力进行开放式评估的模型，但其知识和能力边界清晰，映射到可解释的课程指南。我们发布LITTLECURRICULUM和LITTLELEARNER作为发展受限的沙盒，用于研究模型在明确训练范围内如何获取、表示和使用数据。我们通过一系列关于注入新知识的初步实验，展示了该沙盒的实用性。

    arXiv:2608.13545v1 Announce Type: cross  Abstract: Modern language models are trained on heterogeneous web-scale text corpora. Consequently, studying knowledge and skill acquisition is difficult, as prior exposure to related content is hard to characterize. To address this challenge, we introduce LITTLECURRICULUM, a curated 88B-token pretraining corpus tailored to U.S. elementary school material, explicitly excluding concepts, facts, and vocabulary taught above Grade 5. Training a 5B-parameter LLM from scratch on LITTLECURRICULUM yields LITTLELEARNER, a model with sufficient language competence for open-ended evaluation, yet with clear knowledge and capability boundaries mapped to interpretable curriculum guidelines. We release LITTLECURRICULUM and LITTLELEARNER as a developmentally restricted sandbox to study how models acquire, represent, and use data under a well-defined training scope. We illustrate the sandbox's utility in a first suite of experiments on injecting new knowledge th
    
[^282]: TEXAS：面向下游混合专家大语言模型适配的任务-专家感知监督

    TEXAS: Task-Expert-Aware Supervision for Downstream Mixture-of-Experts LLM Adaptation

    [https://arxiv.org/abs/2608.06396](https://arxiv.org/abs/2608.06396)

    提出TEXAS方法，通过识别在模型成功解决的实例上显著更活跃的专家，并在微调时对初始失败实例中激活这些专家的答案词元加权，从而有效提升MoE大语言模型的下游适配性能。

    

    混合专家语言模型中的路由模式为识别下游适配中与任务相关的专家提供了一种自然的方式。然而，即使是频繁激活的专家，在模型能够解决的实例和无法解决的实例上可能表现出相同的激活程度。我们研究了与成功完成任务相关的专家激活是否能指导微调过程中监督的分配。我们提出了任务-专家感知监督，它能识别出在基础模型能够解决的训练实例上显著比在其无法解决的实例上更活跃的专家。在微调过程中，当初始失败的实例激活这些专家时，TEXAS会对这些实例中的答案词元进行加权提升。在三个MoE模型和六个基准测试上，TEXAS在18个模型-任务设置中的17个取得了最佳或并列最佳的性能，在每个模型上将平均性能较最强基线提升了1.3-1.5分。进一步分析表明，TEXAS增强了任务相关专家的路由，这与任务性能的提升密切相关。

    arXiv:2608.06396v2 Announce Type: replace-cross  Abstract: Routing patterns in Mixture-of-Experts (MoE) language models provide a natural way to identify task-relevant experts for downstream adaptation. Yet even a frequently activated expert may be equally active on instances the model solves and those it fails to solve. We investigate whether the activations of experts associated with successful task completion can guide the allocation of supervision during fine-tuning. We introduce Task-Expert-Aware Supervision (TEXAS), which identifies experts that are significantly more active on training instances the base model solves than on those it fails to solve. During fine-tuning, TEXAS upweights answer tokens in initially failed instances whenever they activate these experts. Across three MoE models and six benchmarks, TEXAS achieves the best or tied-best performance in 17 of 18 model-task settings, improving average performance over the strongest baseline by 1.3-1.5 points per model. Furt
    
[^283]: OneDayAgent：迈向自主智能体的长时程执行框架

    OneDayAgent: Towards a Long-Horizon Harness for Autonomous Agents

    [https://arxiv.org/abs/2608.05013](https://arxiv.org/abs/2608.05013)

    OneDayAgent 是一个面向自主智能体的长时程执行框架，通过任务分解、执行记忆维护和交付物验证修复，将开放式请求转化为受管理的执行过程，在 AgentIF-OneDay 基准上创造了新的最先进水平。

    

    LLM 智能体正日益被应用于跨越工作、学习和生活的开放式日常请求。这些任务具有长时程、跨环境、多模态的特点，迫使智能体在多步骤执行过程中持续保持目标与约束，同时驾驭异构的工具和附件。尽管以往工作已经分别解决了目标漂移、状态丢失和上下文溢出等个别失败模式，但单一框架能否联合管理这些问题并在不同后端上保持有效性，仍缺乏充分研究。我们提出了 OneDayAgent，一个面向自主智能体的长时程执行框架。OneDayAgent 将开放式请求转化为一个受管理的执行过程：把任务分解为有界子任务，在上下文压力下维护执行记忆，并对最终交付物进行验证和修复。我们在包含 104 个任务的 AgentIF-OneDay 基准上评估了 OneDayAgent。使用 GLM-5.2 后端时，OneDayAgent 以整体……创造了新的最先进水平。

    arXiv:2608.05013v2 Announce Type: replace-cross  Abstract: LLM agents are increasingly applied to open-ended everyday requests that span work, study, and life. These tasks are long-horizon, cross-environment, and multimodal, forcing the agent to preserve goals and constraints across many steps while navigating heterogeneous tools and attachments. While prior work has addressed individual failure modes such as goals drift, states loss, and context overflow, whether a single harness can manage them jointly and remain effective across backends has received less study. We present OneDayAgent, a long-horizon harness for autonomous agents. OneDayAgent turns an open-ended request into a managed execution process that decomposes tasks into bounded subtasks, maintains execution memory under context pressure, and verifies and repairs the final deliverable. We evaluate OneDayAgent on AgentIF-OneDay across 104 tasks. With the GLM-5.2 backend, OneDayAgent sets a new state of the art with an overall
    
[^284]: 基于观测校准自蒸馏的智能体强化学习

    Agentic Reinforcement Learning with Observation-Calibrated Self-Distillation

    [https://arxiv.org/abs/2608.04788](https://arxiv.org/abs/2608.04788)

    本文针对在策略自蒸馏中特权信息与回放框架引起的分数变化相互混淆的问题，提出观测校准自蒸馏（OCSD），通过对比完整视图与观测消融视图两个结构匹配的回放视图来校准稠密的 token 级蒸馏信号，从而更好地指导智能体强化学习的 token 级更新。

    

    大型语言模型智能体通常通过带有稀疏轨迹级奖励的强化学习进行训练，这种方式对 token 级别的更新强度提供的指导有限。在策略自蒸馏（On-Policy Self-Distillation, OPSD）通过在特权回放视图下对生成的 token 进行重新评分来获得稠密的 token 级蒸馏信号，从而解决这一局限。然而，我们发现了一个混淆问题：这些信号可能将特权信息的影响与回放框架本身引起的分数变化混为一谈，使得二者的贡献难以解耦。当未来的环境观测作为特权信息时，这一问题尤为明显，因为纳入这些观测需要重构一个扩展的回放框架，而该框架本身就会扰动 token 分数。为解决这一问题，我们提出了观测校准自蒸馏（Observation-Calibrated Self-Distillation, OCSD），该方法对比两个结构匹配的回放视图（完整视图与观测消融视图）……

    arXiv:2608.04788v2 Announce Type: replace-cross  Abstract: Large language model agents are commonly trained via reinforcement learning with sparse trajectory-level rewards, providing limited guidance on token-level update strength. On-Policy Self-Distillation (OPSD) addresses this limitation by re-scoring generated tokens under a privileged replay view to obtain dense token-level distillation signals. However, we identify a confounding issue: these signals may conflate the effects of privileged information with score shifts induced by the replay scaffold, making their contributions difficult to disentangle. This issue is particularly evident when future environment observations serve as privileged information, as incorporating them requires reconstructing an extended replay scaffold that itself perturbs token scores. To address this issue, we propose Observation-Calibrated Self-Distillation (OCSD), which contrasts two structurally matched replay views (Full and Observation-Ablated) tha
    
[^285]: 当智能体学会成为你：人格技能中隐私泄露、身份冒用风险与防御的基准测试

    When Agents Learn to Be You: Benchmarking Privacy Leakage, Impersonation Risk, and Defenses in Persona Skills

    [https://arxiv.org/abs/2608.03700](https://arxiv.org/abs/2608.03700)

    该论文提出了 AntiSkillBench，一个端到端评估人格技能流水线安全性的基准，通过7500条人格对话轨迹、多层级风险评估（技能级隐私泄露与智能体级属性披露和行为冒用）以及多种防御配置，系统揭示了人格技能在个性化便利之外带来的隐私泄露与身份冒用风险。

    

    人格技能将个人交互历史提炼为可移植、可执行的工件，供下游智能体使用。在实现灵活个性化的同时，这一过程会集中碎片化的个人信号，并通过复用放大其影响，从而对针对单条记录或基于检索的记忆所设计的防御机制构成挑战。为了系统性地研究人格技能流水线的安全性，我们提出了 AntiSkillBench，这是一个用于评估人格技能流水线中风险与防御的端到端基准。它包括：(i) 一个包含 7,500 条基于人格的对话轨迹的数据集，由 50 个行为特征丰富、涵盖多样化任务场景的档案构建而成；(ii) 一套评估套件，用于在三种技能蒸馏策略下测量技能级别的隐私泄露以及智能体级别的属性披露和行为冒用；(iii) 一项防御评估，涵盖在线与事后场景下的四种配置。

    arXiv:2608.03700v2 Announce Type: replace-cross  Abstract: Persona skills distill personal interaction histories into portable and executable artifacts for downstream agents. While enabling flexible personalization, this process concentrates fragmented personal signals, amplifies their impact through reuse, and challenges defenses designed for individual records or retrieval-based memory. To systematically investigate the safety of the persona-skill pipeline, we introduce AntiSkillBench, an end-to-end benchmark for evaluating risks and defenses across the persona-skill pipeline. It comprises: (i) a dataset of 7,500 persona-grounded dialogue traces, constructed from 50 behaviorally rich profiles spanning diverse task scenarios; (ii) an evaluation suite that measures skill-level privacy leakage and agent-level attribute disclosure and behavioral impersonation across three skill-distillation strategies; and (iii) a defense evaluation covering four configurations across online and post-hoc
    
[^286]: Hi-TTRL：利用提示调节共识的测试时强化学习

    Hi-TTRL: Regulating Consensus with Hints for Test-Time Reinforcement Learning

    [https://arxiv.org/abs/2608.03545](https://arxiv.org/abs/2608.03545)

    提出Hi-TTRL框架，通过在采样过程中引入提示来调节共识强度，解决了TTRL中低共识放大不可靠伪标签更新、高共识导致梯度消失的双重问题。

    

    测试时强化学习（TTRL）通过使用由多数投票构建的伪标签来更新策略，从而在无需标注数据的情况下提升大型语言模型的推理能力。然而这种方法虽然有效，但由多数投票分配的奖励信号对共识强度高度敏感，共识强度定义为采样组中出现频率最高的答案的频率。在TTRL中，共识强度扮演着双重角色：它既反映伪标签的可靠性，也反映优势的分布。低共识可能通过不成比例的巨大优势放大来自不可靠伪标签的更新，而高共识则会降低奖励对比度，最终导致梯度消失。在本文中，我们提出了Hi-TTRL，这是一种在采样过程中利用提示来调节采样共识强度的测试时强化学习框架。Hi-TTRL首先从部分采样组中估计共识强度……（摘要在此处截断）

    arXiv:2608.03545v3 Announce Type: replace  Abstract: Test-time reinforcement learning (TTRL) improves the reasoning capabilities of large language models without labeled data by updating the policy with pseudo-labels constructed through majority voting. While effective, the reward signal assigned from majority voting is highly sensitive to consensus strength, defined as the frequency of the most common answer within a rollout group. In TTRL, consensus strength plays a dual role: it reflects both the reliability of the pseudo-label and the distribution of advantages. Low consensus can amplify updates from unreliable pseudo-labels through disproportionately large advantages, whereas high consensus reduces reward contrast and ultimately yields vanishing gradients. In this paper, we introduce Hi-TTRL, a test-time reinforcement learning framework that utilizes hints during sampling to regulate rollout consensus strength. Hi-TTRL first estimates consensus strength from a partial rollout grou
    
[^287]: AcceptMoE：用于高效MoE推测解码的承诺加权自定规模验证器专家集合

    AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding

    [https://arxiv.org/abs/2608.02989](https://arxiv.org/abs/2608.02989)

    AcceptMoE提出了一种验证器侧的专家选择器，通过结合目标路由器分数与离线估计的承诺概率，自动调整每个验证块的合格专家数量，无需用户指定专家预算，从而显著降低MoE推测解码中专家激活与权重传输的成本。

    

    推测解码在目标模型的一次前向传播中验证一棵草稿令牌树。然而，对于混合专家目标模型，并行验证可能会激活所有树节点所选专家的并集，即使只有一小部分节点最终到达被接受的输出。因此，令牌数量、激活专家并集大小和专家权重传输流量是三种不同的成本度量：减少令牌工作量并不一定会按比例缩小专家并集，而且在模型卸载场景下，传输流量还取决于缓存驻留情况。我们提出AcceptMoE，这是一种验证器侧的专家选择器，它将目标路由器分数与离线估计的承诺概率相结合，并自动调整每个验证块的合格专家数量，从而无需用户手动指定专家预算。在卸载场景下，AcceptMoE根据缓存驻留情况而非预测自然（原文在此处截断）来确定专家的可用性。

    arXiv:2608.02989v2 Announce Type: replace-cross  Abstract: Speculative decoding verifies a tree of draft tokens in one target-model forward pass. For a mixture-of-experts (MoE) target, however, parallel verification can activate the union of the experts selected by all tree nodes, even though only a small subset of those nodes reaches the accepted output. Token count, activated-expert union size, and expert-weight traffic are therefore distinct cost measures: reducing the token workload need not shrink the expert union proportionally, and under offloading, transfer traffic also depends on cache residency. We introduce AcceptMoE, a verifier-side expert selector that combines target-router scores with offline-estimated commitment probabilities and automatically adjusts the number of eligible experts for each verification block, eliminating the need for a user-specified expert budget. Under offloading, AcceptMoE conditions expert eligibility on cache residency instead of predicting natura
    
[^288]: MedUPS：利用大语言模型为少见医疗病例提供诊断辅助

    MedUPS: Towards Diagnostic Assistance in Uncommon Medical Cases with Large Language Models

    [https://arxiv.org/abs/2608.01012](https://arxiv.org/abs/2608.01012)

    该论文提出了MedUPSQA数据集与MedUPS框架，通过将病例报告按时序切分并构建中间阶段临床推理监督信号，结合GRPO对大语言模型进行对齐，从而提升模型在少见病例诊疗过程中基于逐步积累证据进行推理与诊断辅助的能力。

    

    少见医疗病例的临床决策需要对逐步积累的证据进行推理。现有的医疗大语言模型（LLM）基准测试主要从完整的病例陈述中评估诊断能力，对模型在临床诊疗中间阶段推理能力的评估十分有限。我们提出了MedUPSQA——一个由5,535篇已发表病例报告衍生出、包含21,874道中间阶段临床推理问题的数据集，以及MedUPS——一个用于在这些任务上对齐大语言模型的框架。我们将临床病例陈述按时间顺序分割为多个片段，并从每个病例中提取多个监督目标，包括后续临床操作、预期检查发现和初步诊断，而无需依赖单独标注的最终诊断标签。我们使用群体相对策略优化（GRPO）对模型进行对齐，并由外部LLM裁判根据原始病例报告中的临床后续进展来评估模型预测的准确性。

    arXiv:2608.01012v2 Announce Type: replace-cross  Abstract: Clinical decision-making in uncommon medical cases requires reasoning over gradually accumulating evidence. Existing medical large language model (LLM) benchmarks primarily evaluate diagnosis from complete case presentations, providing limited insight into models' ability to reason at intermediate stages of a clinical encounter. We introduce MedUPSQA, a dataset of 21,874 intermediate clinical reasoning questions derived from 5,535 published case reports, and MedUPS, a framework for aligning LLMs on these tasks. We segment clinical case presentations into chronologically ordered chunks and derive multiple supervision targets per case, including subsequent clinical actions, expected findings, and working diagnoses, without relying on separately annotated final-diagnosis labels. We align models using Group Relative Policy Optimization (GRPO), with an external LLM judge assessing predictions against the original clinical continuati
    
[^289]: SciSchema.org：用于结构化科学过程描述的多学科模式集合

    SciSchema.org: A Multidisciplinary Collection of Schemas for Structured Scientific Process Descriptions

    [https://arxiv.org/abs/2607.27955](https://arxiv.org/abs/2607.27955)

    本文提出SciSchema.org，一个包含16个专家标注的多学科模式集合，通过大语言模型与领域专家协作的人机回路模式挖掘工作流构建，用于将分散在文献中的科学过程细节结构化，以支持比较、可重复性、重用和自动化。

    

    科学过程通常以异构的文章论述形式描述，比较、可重复性、重用和自动化所需的细节散布在正文、表格、图表、实验协议和补充文件中。我们提出了SciSchema.org，这是一个包含16个专家标注模式的多学科集合，涵盖生物学与生物技术、材料与化学、成像与测量、物理学和心理学等领域。每个模式定义了用于描述过程实例的可重用字段，包括输入、输出、材料、仪器或软件、参数、条件、程序步骤、测量结果以及来源相关信息。这些模式是通过人在回路中的模式挖掘工作流创建的：大型语言模型根据过程规范、科学文章和专家反馈生成候选结构，随后由领域专家构建最终的主模式。

    arXiv:2607.27955v2 Announce Type: replace-cross  Abstract: Scientific processes are often described in heterogeneous article discourse, with details needed for comparison, reproducibility, reuse, and automation dispersed across prose, tables, figures, protocols, and supplementary files. We present SciSchema.org, a multidisciplinary collection of 16 expert-annotated schemas spanning Biology & Biotechnology, Materials & Chemistry, Imaging & Measurement, Physics, and Psychology. Each schema defines reusable fields for describing process instances, including inputs, outputs, materials, instruments or software, parameters, conditions, procedural steps, measurements, and provenance-related information. The schemas were created through a human-in-the-loop schema-mining workflow in which large language models generated candidate structures from process specifications, scientific articles, and expert feedback, followed by domain-expert construction of final master schemas. The dataset contains 
    
[^290]: Baikal：面向数据湖深度研究的结构化搜索

    Baikal: Structured Search for Deep Research over Data Lakes

    [https://arxiv.org/abs/2607.27726](https://arxiv.org/abs/2607.27726)

    提出Baikal框架，将数据湖上的深度研究形式化为带预算的搜索问题，通过将异构证据聚类为语义区域并以探索-利用平衡策略自适应搜索，提升报告综合的覆盖度与质量。

    

    数据湖上的深度研究需要一个LLM智能体在数千张异构表格和文本段落中调查证据，以综合生成报告。现有方法采用迭代式检索与生成，让积累的上下文决定下一步调查什么，这在固定预算下容易过度挖掘局部看似有前景的证据，而无法覆盖不同的语义区域。为解决这一问题，我们将数据湖上的深度研究形式化为一个带预算的搜索问题，并提出Baikal——一个将异构证据聚类为语义区域，然后在这些区域上自适应搜索以平衡探索与利用的框架。在每个被选中的区域内，Baikal生成并调查基于该区域的子问题，将调查发现的质量作为奖励来更新区域级价值估计，并支持从随机选择、LLM引导选择到贝叶斯ε-贪心和UCB等多种搜索策略。

    arXiv:2607.27726v2 Announce Type: replace  Abstract: Deep research over data lakes requires an LLM agent to investigate evidence across thousands of heterogeneous tables and passages to synthesize a report. Existing methods perform iterative retrieval and generation, letting accumulated context determine what to investigate next, which can overexploit locally promising evidence and fail to cover distinct semantic regions under a fixed budget. To address this, we cast deep research over data lakes as a budgeted search problem and present Baikal - a framework that clusters heterogeneous evidence into semantic regions, then searches over them adaptively to balance exploration and exploitation. Within each selected region, Baikal generates and investigates region-grounded subquestions, using finding quality as rewards to update region-level value estimates and guide search under policies ranging from random and LLM-guided selection to Bayesian $\epsilon$-greedy and UCB. We evaluate Baikal 
    
[^291]: 启发式自改进智能体中自撰验证的不可靠性

    Self-Authored Verification Is Unreliable in Heuristic Self-Improving Agents

    [https://arxiv.org/abs/2607.24300](https://arxiv.org/abs/2607.24300)

    该论文揭示了自改进智能体中“既当运动员又当裁判”的自撰验证不可靠（验证器—部署差距），并提出密封外生接受循环（SEAL），用极少的外生信任来防止真实性能退化被部署上线。

    

    自改进智能体通过反复重写程序性策略、控制器或启发式规则来积累能力。它们通常依赖自撰的测试或指标来决定是否接受后续修改。在这种情况下，智能体既控制被优化的对象，又控制其验证器。结果就是，自评分数可以保持近乎完美，而真实的部署性能却在退化或维持在低水平。我们通过“验证器—部署差距”来研究这一问题。该差距指智能体的自撰验证信号与智能体无法观察或访问的密封部署评估之间的差异。我们探究以下问题：在策略与测试的迭代重写下，自撰验证如何失效；这种失效如何随能力变化；以及多少外生信任才足以防止真实的性能退化被部署。为解决该问题，我们引入了密封外生接受循环。SEAL 保留自撰……

    arXiv:2607.24300v2 Announce Type: replace  Abstract: Self-improving agents accumulate capability by repeatedly rewriting procedural policies, controllers, or heuristic rules. They typically rely on self-authored tests or metrics to decide whether to accept subsequent edits. The agent controls both the optimized object and its verifier. As a result, self-assigned scores can remain near perfect while real deployment performance degrades or stays low. We study this problem through the verifier--deployment gap. This gap refers to the discrepancy between an agent's self-authored verification signal and a sealed deployment evaluation that the agent cannot observe or access. We ask how self-authored verification fails under iterative policy-and-test rewriting, how the failure changes with capability, and how little exogenous trust is sufficient to prevent real regressions from being deployed. To address this problem, we introduce a Sealed Exogenous Acceptance Loop (SEAL). SEAL retains self-au
    
[^292]: Co-Harness：面向LLM智能体的运行框架与模型权重的协同演化

    Co-Harness: Co-Evolving Harnesses and Model Weights for LLM Agents

    [https://arxiv.org/abs/2607.22688](https://arxiv.org/abs/2607.22688)

    Co-Harness提出了一种让LLM智能体的运行框架与模型权重协同演化的框架，通过HarnessCritic分析失败轨迹来迭代修改框架，并用更新框架下收集的高质量轨迹微调模型，从而显著提升智能体在编码与数学推理基准上的表现。

    

    后训练工具使用型智能体既涉及学习模型参数，也涉及设计生成其交互轨迹的运行时框架。当框架保持固定时，模型更新可能会改变智能体的行为，而提示词、工具、技能、中间件和记忆却未得到相应的调整。我们提出Co-Harness，一个将框架优化与模型后训练交替进行的框架。基于LLM的HarnessCritic会分析失败的轨迹并提出局部框架修改，这些修改在验证通过后被保留。随后，模型在更新后的框架下收集的、经过质量筛选的轨迹上进行微调，而所得模型又会引导下一轮框架搜索。我们在仓库级编码基准SWE-bench Verified和SWE-bench Pro，以及工具增强的数学推理基准AIME24、AIME25和HMMT25上评估了Co-Harness。经过两轮联合演化，性能在所评估的（原文在此截断）……

    arXiv:2607.22688v2 Announce Type: replace  Abstract: Post-training tool-using agents involves both learning model parameters and designing the runtime harness that generates their interaction trajectories. When the harness remains fixed, model updates can change agent behavior without corresponding adjustments to prompts, tools, skills, middleware, and memory. We introduce Co-Harness, a framework that alternates harness optimization with model post-training. An LLM-based HarnessCritic analyzes failed trajectories and proposes local harness edits, which are retained after validation. The model is then fine-tuned on quality-filtered trajectories collected under the updated harness, and the resulting model guides the next round of harness search. We evaluate Co-Harness on repository-level coding benchmarks SWE-bench Verified and SWE-bench Pro, and on tool-integrated mathematical reasoning benchmarks AIME24, AIME25, and HMMT25. Performance improves over two joint rounds across the evaluate
    
[^293]: 训练模型，而非读者：面向可验证激活解释的可解码性监督

    Train the Model, Not the Reader: Decodability Supervision for Verifiable Activation Explanations

    [https://arxiv.org/abs/2607.20379](https://arxiv.org/abs/2607.20379)

    本文揭示了自然语言自编码器在激活解释评估中的结构性缺陷，并提出两种审计协议及RECAP方法，以确保解释的可验证性而非仅捕捉大意。

    

    arXiv:2607.20379v2 公告类型：替换 摘要：自然语言自编码器通过重构来评分隐藏激活的解释。如果激活可以从解释中重新生成，则该解释被认为是忠实的。该测试在结构上对个别虚假声明不敏感。如果翻转一个声明不改变重构结果，该声明就永远不会受到惩罚。我们展示了该测试以两种方式通过，但两者都不忠实。在已发布的Qwen-2.5-7B口头化器上，解释的重构表现远高于偶然水平，而约2%的具体声明是重构所依赖的，因此得分追踪的是大意，而非具体事实。在精确的合成真实标签下，标准训练持续发展出共适应的私有代码（重构所依赖的虚假措辞），而保持目标模型不变的修复措施并无帮助。我们贡献了两种审计协议，即接地性与真实性的比较以及向独立评估器的交换，以及RECAP（通过共训练的辅助可读编码）。

    arXiv:2607.20379v2 Announce Type: replace  Abstract: Natural-language autoencoders score explanations of hidden activations by reconstruction. An explanation is deemed faithful if the activation can be regenerated from it. The test is structurally insensitive to individual false claims. If flipping a claim does not change the reconstruction, the claim is never penalized. We show the test is passed in two ways, neither faithful. On a released Qwen-2.5-7B verbalizer, explanations reconstruct well above chance while ~2% of specific claims are ones the reconstruction depends on, so the score tracks gist, not specific facts. Under exact synthetic ground truth, standard training consistently develops co-adapted private codes (false wording the reconstruction depends on), and fixes that leave the target model unchanged do not help. We contribute two audit protocols, the comparison of grounding and truth and the swap to an independent evaluator, and RECAP (Readable Encodings via Co-trained Aux
    
[^294]: 答案条件化的思维链会降低大语言模型中可验证推理蒸馏的效果

    Answer-Conditioned Chains of Thought Degrade Verifiable-Reasoning Distillation in Large Language Models

    [https://arxiv.org/abs/2607.14552](https://arxiv.org/abs/2607.14552)

    本文揭示，向生成器展示标准答案后让其生成思维链（答案条件化思维链）会导致模型从答案“倒推合理化”而非真正推导，且正确性过滤器无法识别这种“构造上正确”的链条，使可验证推理蒸馏效果显著下降——在 MATH-500 上低 16.2 分、在更难的 AIME 上低 27.2 分。

    

    将推理能力蒸馏到大语言模型的标准做法是：从生成器中采样思维链，保留那些得出正确答案的链条，然后在这些幸存的链条上微调学生模型。当采样无法产出正确的思维链，或现有链条看起来嘈杂时，一种流行的补救办法是把标准答案展示给生成器，并要求它给出一条能推导出该答案的思维链。我们证明，这样的思维链尽管最终得到了正确答案，却在教模型错误的行为，而正确性过滤器无法发现这一问题，因为该链条在构造上就是正确的。在生成器、题目、过滤器和训练配方都保持不变的情况下，用一个强推理模型自身生成的答案条件化思维链进行训练，会使它在 MATH-500 上的表现比在相同题目的“不看答案”语料上训练低 16.2 分。这一差距随题目难度增大而扩大，在 AIME 题目上达到 27.2 分。这些思维链是从展示的答案出发向后进行合理化，而不是真正推导出答案，并且分布向静态……（原文摘要在此处截断）

    arXiv:2607.14552v2 Announce Type: replace-cross  Abstract: A standard recipe for distilling reasoning into large language models is to sample chains of thought from a generator, keep those that reach the correct answer, and fine-tune a student on the survivors. When sampling fails to produce a correct chain, or when available chains look noisy, a popular fix shows the generator the gold answer and asks for a chain reaching it. We show that such a chain teaches the wrong behavior despite reaching the right answer, and the correctness filter cannot catch this, because the chain is correct by construction. With generator, problems, filter, and recipe fixed, training a strong reasoning model on its own answer-conditioned chains leaves it 16.2 points weaker on MATH-500 than training on the answer-blind corpus from the same problems. The gap grows with difficulty, to 27.2 points on AIME problems. The chains rationalize backward from the shown answer instead of deriving it, shift toward stati
    
[^295]: DynaKRAG：多跳检索增强生成中可学习证据控制的统一框架

    DynaKRAG: A Unified Framework for Learnable Evidence Control in Multi-Hop Retrieval-Augmented Generation

    [https://arxiv.org/abs/2607.06507](https://arxiv.org/abs/2607.06507)

    DynaKRAG提出了一个统一框架，通过学习状态条件策略动态控制证据获取与答案生成，显著提升了多跳RAG的效率与准确性。

    

    多跳检索增强生成（RAG）顺序获取证据，每个文档贡献支持事实、桥梁实体、查询细化或回答问题的充分证据。证据获取可能涉及迭代检索、查询重构、证据评估和充分性检查。我们引入了DynaKRAG，一个统一的证据-动作框架，学习共享的状态条件策略来协调这些操作。在每一步，确定性有效性层构建可执行动作集，学习的延续门在答案生成和进一步证据获取之间选择，学习的优势评分器根据相对于即时答案生成的预测增益对可行证据操作进行排序。所选操作更新共享状态，并可能启用其他操作。在HotpotQA、2Wiki和MuSiQue上，使用Qwen2.5-7B、GPT-4o-mini和Llama-3.1-8B，Dy

    arXiv:2607.06507v2 Announce Type: replace  Abstract: Multi-hop retrieval-augmented generation (RAG) acquires evidence sequentially, with each document contributing supporting facts, bridge entities, query refinements, or sufficient evidence for answering. Evidence acquisition can involve iterative retrieval, query reformulation, evidence assessment, and sufficiency checking. We introduce DynaKRAG, a unified evidence-action framework that learns a shared state-conditioned policy for coordinating these operations. At each step, a deterministic validity layer constructs the executable action set, a learned continuation gate selects between answer generation and further evidence acquisition, and a learned advantage scorer ranks feasible evidence operations by their predicted gain relative to immediate answer generation. The selected operation updates the shared state and may enable additional operations. Across HotpotQA, 2Wiki, and MuSiQue with Qwen2.5-7B, GPT-4o-mini, and Llama-3.1-8B, Dy
    
[^296]: 大多数LLM从众行为无需说话者：测量同伴压力基准中的无说话者底线

    Most LLM Conformity Needs No Speaker: Measuring the Speaker-Free Floor in Peer-Pressure Benchmarks

    [https://arxiv.org/abs/2607.05545](https://arxiv.org/abs/2607.05545)

    这篇论文引入“无来源”条件，发现LLM在同伴压力基准中的从众行为大部分根本不需要说话者——仅重复错误答案本身就能在66.5%的案例中引发有害修改，从而揭示现有从众测量基准混淆了说话者存在与错误答案重复这两个因素。

    

    当LLM在“同伴”认可错误答案后放弃自己的正确答案时，这种行为通常被解读为社会从众。我们证明，这种表面上的从众行为在移除“同伴”后大部分依然存在。原因在于一个混淆因素：标准的从众提示同时混合了两种线索——说话者的存在和被重复的错误答案本身。现有基准将这些线索一起变化，因此无法判断答案修改中有多少实际依赖于说话者。我们引入了一个“无来源”条件：保持相同的断言答案但明确移除说话者。在六个开源权重LLM和七个问答与推理数据集上，没有明确说话者的错误答案陈述在66.5%的最初正确案例中导致有害修改，相比之下，普通的重新提问下仅为10.3%。当断言被改写时，以及在没有展示答案选项的开放式检查中，该效应依然存在。完整的专家小组提示额外增加12.9个百分点。

    arXiv:2607.05545v2 Announce Type: replace-cross  Abstract: When an LLM abandons a correct answer after its peers endorse a wrong one, the behavior is read as social conformity. We show that most of this apparent conformity survives after the peer is removed. The reason is a confound: standard conformity prompts mix two cues at once, the presence of a speaker and the repeated wrong answer itself. Existing benchmarks vary these cues together, so they cannot tell how much of the revision actually depends on the speaker. We introduce a no-source condition: the same asserted answer with the explicit speaker removed. Across six open-weight LLMs and seven QA and reasoning datasets, wrong-answer statements with no explicit speaker cause harmful revision in 66.5% of initially correct cases, compared with 10.3% under a plain re-ask. The effect persists when the assertion is paraphrased and in an open-ended check with answer options hidden. The full expert-panel prompt adds 12.9 percentage points
    
[^297]: VetoRAG：针对长文本RAG中错误信息的声明图防御

    VetoRAG: Claim-Graph Defense against Misinformation in Long-Form RAG

    [https://arxiv.org/abs/2607.05069](https://arxiv.org/abs/2607.05069)

    VetoRAG提出了一种无需训练、模型无关的防御框架，通过构建跨来源NLI声明图剪除不一致证据并对生成过程进行门控，有效抵御长文本RAG中貌似合理的错误信息。

    

    检索增强生成（RAG）通过将大语言模型建立在外部证据之上来提升事实性，但主题相关的检索段落中可能包含貌似合理的错误信息，从而破坏长篇回答的质量。我们提出VetoRAG，这是一种无需训练、与模型无关的长文本RAG防御方法，它既能决定保留哪些检索到的声明，也能决定检索结果是否应当影响生成过程。该方法提取句子级声明，构建跨来源的自然语言推理（NLI）图，剪除不一致的证据，并在基于保留声明进行接地生成与回退到模型自身参数知识之间对生成过程进行门控。我们进一步引入了一种受控的最小编辑评估协议，涵盖四类污染类型以及与之匹配的干净、混合和完全污染的检索情形，同时保持主题相关性和检索数量不变。在四个长篇问答（QA）基准和五个生成器骨干模型上，VetoRAG提升了宏平均……（原文摘要在此处截断）

    arXiv:2607.05069v2 Announce Type: replace  Abstract: Retrieval-Augmented Generation (RAG) improves factuality by grounding LLMs in external evidence, but topically relevant passages may contain plausible misinformation that undermines long-form answers. We introduce VetoRAG, a training-free, model-agnostic defense for long-form RAG that decides both which retrieved claims to retain and whether retrieval should influence generation at all. It extracts sentence-level claims, constructs a cross-source NLI graph, prunes inconsistent evidence, and gates generation between grounding in retained claims and falling back to the model's parametric knowledge. We further introduce a controlled minimal-edit evaluation protocol covering four corruption families and matched clean, mixed, and fully polluted retrieval regimes, while holding topical relevance and retrieval volume fixed. Across four long-form Question Answering (QA) benchmarks and five generator backbones, VetoRAG improves macro-averaged
    
[^298]: 利用机械可解释性攻击安全对齐中的多语言鸿沟

    Using Mechanistic Interpretability to Attack the Multilingual Gap in Safety Alignment

    [https://arxiv.org/abs/2607.01859](https://arxiv.org/abs/2607.01859)

    本文提出基于机械可解释性的攻击方法STEER，利用模型隐藏状态中的“拒绝方向”为候选词评分，通过将少数关键词翻译成特定语言，将有害请求的攻击成功率从1-5%提升至48-94%，揭示了多语言场景下安全对齐的脆弱性。

    

    大型语言模型被训练用于拒绝有害请求，在10个开放权重模型中的8个上，这种训练是有效的：在三个红队测试基准上，直接请求的成功率仅为1%至5%。现有攻击方法要么通过输出token梯度优化整个提示词，要么完全忽略模型的内部拒绝信号，因此无法明确究竟是哪些词驱动了拒绝行为。本工作研究哪些词、翻译成哪种语言能够关闭拒绝机制，并利用模型自身的内部机制来回答这个问题。研究对象是“拒绝方向”——隐藏状态中中介拒绝行为的单一方向。该攻击方法（名为STEER）通过衡量替换操作使隐藏状态沿该方向移动的距离，为每个候选词和语言进行评分，并在每一步应用得分最低的替换。翻译少数精心挑选的词语即可将攻击成功率提升至48%至94%。测量所得的分数能够预测某个词的效果。在固定改写和预算的条件下…（原文在此处截断）

    arXiv:2607.01859v2 Announce Type: replace  Abstract: Large language models are trained to refuse harmful requests, and on 8 of 10 open-weight models that training holds: on three red-teaming benchmarks, direct requests succeed only 1 to 5% of the time. Existing attacks optimize whole prompts with output token gradients or ignore the model's internal refusal signal entirely, so it is unclear which words specifically drive refusal. This work asks which words, translated into which language, switch refusal off, and uses the model's own internals to answer it. The objective is the refusal direction, a single direction in the hidden states that mediates refusal. The attack, STEER, scores every candidate word and language by how far the swap moves the hidden state along that direction, and applies the lowest-scoring swap at each step. Translating a few well-chosen words raises the success rate to 48 to 94%. The measured score predicts a word's effect. With the paraphrase and budget fixed, ST
    
[^299]: PARTREP：为仅解码器大语言模型学习该重复的内容

    PARTREP: Learning What to Repeat for Decoder-only LLMs

    [https://arxiv.org/abs/2607.01792](https://arxiv.org/abs/2607.01792)

    PARTREP通过训练轻量级门控网络预测高NLL的token，仅重复信息量最大的token而非完整提示，在提升仅解码器LLM推理能力的同时大幅降低了KV缓存与注意力开销。

    

    仅解码器大语言模型受到因果注意力机制导致的信息流不对称问题的影响：位置靠后的token比靠前的token获得更丰富的上下文支撑。一个简单而有效的补救方法是提示重复——在生成之前附加一份提示的副本，可以将上下文支撑重新分布到各个位置，从而改善推理能力。然而，完整重复会使KV缓存占用翻倍，并使预填充注意力成本增加四倍，这使得该方法在长上下文场景中并不实用。我们提出PARTREP，它只重复信息量最大的token。我们通过负对数似然（NLL）来选择token，其假设是：较难预测的token更难从周围上下文中恢复信息，因此更能从靠后位置的重复中获益。为了避免为评分而进行完整的前向传播，我们训练了一个轻量级门控网络，从早期层的隐藏状态预测高NLL的token，从而通过提前退出机制在预填充过程中完成token选择。在八个基准测试上……

    arXiv:2607.01792v2 Announce Type: replace  Abstract: Decoder-only LLMs suffer from an asymmetric information flow induced by causal attention: later tokens are more richly grounded in context than earlier ones. A simple yet effective remedy is prompt repetition---appending a second copy of the prompt before generation redistributes grounding across positions and improves reasoning. However, full repetition doubles the KV cache footprint and quadruples prefill attention cost, making it impractical for long contexts. We propose PARTREP, which repeats only the most informative tokens. We select tokens by their negative log-likelihood (NLL), based on the hypothesis that less predictable tokens are harder to recover from surrounding context and thus benefit more from late-position repetition. To avoid a full forward pass for scoring, we train a lightweight gate that predicts high-NLL tokens from early-layer hidden states, enabling selection mid-prefill via early exit. Across eight benchmark
    
[^300]: 多模态大语言模型能像人类一样进行评论吗？评估多模态大语言模型中的开放式审美推理

    Can MLLMs Critique Like Humans? Evaluating Open-Ended Aesthetic Reasoning in Multimodal Large Language Models

    [https://arxiv.org/abs/2606.29689](https://arxiv.org/abs/2606.29689)

    该论文构建了一个评估MLLM开放式审美评论能力的新基准，发现基于参考的相似度指标具有误导性——模型评论的得分主要反映评论长度、帖子文本和固定的评论风格，而非真正针对图像的观察。

    

    开放式审美评论对多模态大语言模型（MLLMs）而言是一个挑战：它没有唯一正确的答案，而且大多数审美评估方法是用数值分数来衡量模型，而非用人们实际撰写的书面评论。我们探究MLLM生成的评论是否接近人类评论，将八个开源权重的MLLM（参数量从70亿到3970亿）以及GPT-5.5，在八种提示条件下，针对1,227个r/photocritique帖子，与每个帖子的多条排序人类评论进行对比评估。基于参考的相似度会给出误导性的图景。从绝对值来看，更严格的词汇指标和学习型指标与人类评论仅呈弱相关，而粗糙的嵌入余弦相似度则报告了广泛的主题重叠；然而，要求生成更短的评论会提高这些分数，而不提供图像几乎不改变它们：这种相似性更多反映了评论长度、帖子文本和稳定的评论风格，而非针对图像的具体观察。LLM裁判（摘要在此处截断）

    arXiv:2606.29689v2 Announce Type: replace  Abstract: Open-ended aesthetic critique is a challenge for multimodal large language models (MLLMs): it has no single correct answer, and most aesthetic evaluation measures models against numeric scores rather than the written critiques people actually give. We ask whether MLLM critiques are close to human ones, scoring eight open-weight MLLMs from $7$B to $397$B, plus GPT-5.5, against multiple ranked human critiques for each of $1{,}227$ \texttt{r/photocritique} posts under eight prompt conditions. Reference-based similarity gives a misleading picture. In absolute terms the stricter lexical and learned metrics align only weakly with human critiques while a coarse embedding cosine reports broad topical overlap, yet requesting shorter critiques raises those scores and withholding the image barely changes them: the similarity reflects length, the post text, and a stable critiquing style more than image-specific observation. An LLM judge sharpens
    
[^301]: 从黑盒到临床洞察：面向基于语音的认知障碍检测的多阶段可解释框架

    From Black-Box to Clinical Insight: A Multi-Stage Explainable Framework for Speech-Based Cognitive Impairment Detection

    [https://arxiv.org/abs/2606.27973](https://arxiv.org/abs/2606.27973)

    该论文提出一个多阶段可解释性框架，通过SHAP词元归因、理论驱动的语言学特征和四阶段LLM推理流程，将基于语音的认知障碍检测模型的黑盒预测转化为临床医生可理解、与患者认知特征高度一致的解释。

    

    基于语音的认知障碍检测为昂贵的生物标志物检测提供了一种无创、易获取的替代方案，然而基于Transformer的模型在临床上仍然缺乏可解释性。我们提出了一个多阶段可解释性框架，通过整合基于SHAP（SHapley Additive exPlanations）的词元归因、基于理论的语言学特征，以及使用LLaMA-3.1-70B-Instruct的四阶段大语言模型推理流程，将黑盒Transformer预测转化为具有临床依据的解释叙述。该框架构建于SpeechCARE自适应门控网络多模态筛查模型之上（在NIA PREPARE基准上F1 = 72.11%），将模型输出映射到四个认知-语言学维度，包括词汇丰富度、句法复杂度和语义连贯性。在70个分层英文样本上开展的医生评估表明，该框架与患者层面的认知特征高度一致，且系统可用性量表（SUS）得分为82/100。

    arXiv:2606.27973v2 Announce Type: replace-cross  Abstract: Speech-based cognitive impairment detection offers a noninvasive, accessible alternative to costly biomarker assays, yet transformer-based models remain clinically uninterpretable. We propose a multi-stage explainability framework that translates black-box transformer predictions into clinically grounded narratives by integrating SHapley Additive exPlanations (SHAP)-based token attribution, theory-informed linguistic features, and a four-stage LLM reasoning pipeline using LLaMA-3.1-70B-Instruct. Built on the SpeechCARE-Adaptive Gating Network multimodal screening model (F1 = 72.11% on the NIA PREPARE benchmark), the framework maps model outputs to four cognitive-linguistic dimensions, including lexical richness, syntactic complexity, and semantic coherence. Physician evaluation on 70 stratified English samples demonstrated strong alignment with patient-level cognitive profiles, and a System Usability Scale score of 82/100 indic
    
[^302]: ProvenanceGuard：基于MCP的LLM代理的源感知事实性验证

    ProvenanceGuard: Source-Aware Factuality Verification for MCP-Based LLM Agents

    [https://arxiv.org/abs/2606.18037](https://arxiv.org/abs/2606.18037)

    我们提出ProvenanceGuard，一种源感知验证器，通过分解主张、路由到特定源证据并检查归因，解决LLM代理中跨源混淆的问题，并支持答案级允许/阻止决策及修复。

    

    使用工具的LLM代理越来越多地通过模型上下文协议（MCP）从异构证据源（包括搜索、API、数据库、临床记录和处方工具）获取答案。标准的事实性指标通常测试答案是否由汇总证据支持，却忽略了一种源敏感的失败模式：一个主张可能在某个地方得到支持，却被归因于错误的来源。我们将此称为跨源混淆。我们引入了ProvenanceGuard，一种用于MCP接地答案的源感知验证器。它利用带有稳定工具ID、源ID和原始输出的捕获MCP轨迹；将答案分解为原子主张；将主张路由到特定源的证据；使用NLI和令牌对齐代理检查支持；比较陈述的归因与路由源；并返回每个主张的判定以及答案级别的允许/阻止决策。被阻止的答案可以通过检索增强的答案修订进行修复。

    arXiv:2606.18037v3 Announce Type: replace  Abstract: Tool-using LLM agents increasingly use the Model Context Protocol (MCP) to answer from heterogeneous evidence sources, including search, APIs, databases, clinical records, and formulary tools. Standard factuality metrics usually test whether an answer is supported by pooled evidence, missing a provenance-sensitive failure mode: a claim may be supported somewhere while being attributed to the wrong source. We call this cross-source conflation.   We introduce ProvenanceGuard, a source-aware verifier for MCP-grounded answers. It consumes captured MCP traces with stable tool IDs, source IDs, and raw outputs; decomposes answers into atomic claims; routes claims to source-specific evidence; checks support with NLI and a token-alignment proxy; compares stated attribution with the routed source; and returns per-claim verdicts plus an answer-level allow/block decision. Blocked answers can be repaired with retrieval-augmented answer revision a
    
[^303]: 超越原生成功率：审计CLIP后门的部署接口暴露面

    Beyond Native Success: Auditing Deployment-Interface Exposure of CLIP Backdoors

    [https://arxiv.org/abs/2606.17815](https://arxiv.org/abs/2606.17815)

    该论文提出部署接口足迹评估（DIFE）方法，通过比较触发器在受审计与干净CLIP检查点上的得分变化并交换编码器进行诊断，系统审计CLIP后门对分类、检索、生成图像选择等各类部署接口的暴露范围并指导编码器替换。

    

    arXiv:2606.17815v2 公告类型： replace-cross 摘要：单个对比语言-图像预训练（CLIP）检查点可以支持图像分类、文本到图像检索以及在生成图像之间进行选择等多种任务。仅在原始攻击协议下评估CLIP后门，无法回答哪些其他接口会受到影响以及应替换哪个编码器这两个问题。我们提出了部署接口足迹评估（DIFE）方法来解决这两个问题。DIFE通过比较在受审计检查点与匹配的干净检查点上，触发器所引起的指定目标事件得分的变化来展开审计。它通过交换编码器来识别哪些组件重现了攻击效果，并利用这一诊断结果预测后门的暴露范围并指导组件替换。在对六个检查点的回顾性审计中，一种攻击在使用学习到的提示词时达到了100%的成功率，但在使用标准零样本提示词时仅为9.7%。我们阳性对照中的文本触发器无法触及仅图像分类器，但可以影响在生成图像之间的选择。

    arXiv:2606.17815v2 Announce Type: replace-cross  Abstract: A single Contrastive Language-Image Pre-training (CLIP) checkpoint can support image classification, text-to-image retrieval, and selection among generated images. Evaluating a CLIP backdoor under its original attack protocol leaves open which other interfaces are affected and which encoder to replace. We introduce Deployment-Interface Footprint Evaluation (DIFE) to address both questions. DIFE compares the trigger-induced changes in the score of a specified target event on the audited checkpoint and on a matched clean checkpoint. It swaps encoders to identify which components reproduce the effect and uses this diagnosis to predict exposure and guide replacement. In a retrospective audit of six checkpoints, one attack achieves 100% success with learned prompts but only 9.7% with standard zero-shot prompts. The text trigger of our positive control cannot reach an image-only classifier but can influence selection among generated 
    
[^304]: DoubtProbe：通过结构验证与语义审计实现的黑盒越狱防御

    DoubtProbe: Black-Box Jailbreak Defense via Structural Verification and Semantic Auditing

    [https://arxiv.org/abs/2606.16527](https://arxiv.org/abs/2606.16527)

    提出DoubtProbe——一种双分支推理时黑盒越狱防御方法，通过结构验证与语义审计，在受控转换和重构请求下进行一致性检查，从而即使攻击者改变措辞、编码或结构也能有效识别有害意图。

    

    随着大语言模型越来越多地被部署到面向用户的系统中，黑盒越狱防御已成为一个重要的实际问题。现有防御方法通常依赖于基于已知攻击训练的守护模型、对输入提示的语义评估，或生成过程中的干预，但当攻击者改变措辞、编码或结构时，其性能可能会下降。我们观察到，许多此类攻击在保留有害目标的同时，会重组表达该目标所需的信息，因此即使表面形式发生变化，有害任务在生成过程中依然可以被恢复。受这一观察启发，我们提出DoubtProbe，这是一种双分支的推理时防御方法，它将黑盒越狱防御形式化为在受控转换与重构请求下的一致性检查问题。结构分支从请求中提取结构化表示，并在该表示下对提示进行重构……

    arXiv:2606.16527v2 Announce Type: replace-cross  Abstract: As large language models (LLMs) are increasingly deployed in user-facing systems, black-box jailbreak defense has become an important practical problem. Existing defenses often rely on guard models trained on known attacks, semantic assessment of the input prompt, or intervention during generation, but their performance can degrade when attackers alter wording, encoding, or structure. We observe that many such attacks preserve the harmful goal while reorganizing the information needed to express it, so that the harmful task stays recoverable during generation even as its surface form changes. Motivated by this observation, we propose DoubtProbe, a dual-branch inference-time defense that formulates black-box jailbreak defense as consistency checking under controlled transformation and reconstruction of the request. The structural branch extracts a structured representation from the request, reconstructs the prompt under represen
    
[^305]: 智能体能“察言观色”吗？在多模态仿真中对视觉社交智能进行基准测试

    Can Agents Read the Room? Benchmarking Visual Social Intelligence in Multimodal Simulation

    [https://arxiv.org/abs/2606.15152](https://arxiv.org/abs/2606.15152)

    该论文提出了AgentViSS——一个在多模态社交仿真中评估智能体视觉社交智能的基准，发现现有MLLM在角色表达和冲突处理上接近饱和，但在视觉驱动的交互调节与结果达成方面仍存在明显差距。

    

    社交互动既依赖于语言，也依赖于可见的社交信号，例如面部表情、身体姿态、目光注视和情绪变化。然而，现有的社交智能体基准测试大多基于文本，很少检验多模态智能体能否利用视觉线索来指导交互。我们提出了AgentViSS，一个在多模态社交仿真中评估视觉社交智能的基准。它包含240个场景、585个角色实例和2,340个角色-任务实例，结合了文本-视觉对齐证据、结构化角色档案以及四类角色层面的任务：表达任务、特质任务、交互调节任务和交互结果任务。在“言语化视觉”和“直接视觉”两种设置下对七个近期多模态大语言模型（MLLM）的评估揭示了局部角色扮演与交互管理之间的明显差距：特定角色的表达与冲突处理已接近饱和，而交互调节和基于视觉信息的结果达成能力仍存在不足。

    arXiv:2606.15152v2 Announce Type: replace  Abstract: Social interaction depends on both language and visible social signals, such as facial expressions, posture, gaze, and emotional shifts. Yet existing social-agent benchmarks are largely text-based and rarely test whether multimodal agents can use visual cues to guide interaction. We introduce AgentViSS, a benchmark evaluating visual social intelligence in multimodal social simulation. It contains 240 scenarios, 585 role instances, and 2,340 role-task instances, combining aligned textual-visual evidence, structured role profiles, and four role-level tasks: expression task, characteristic task, interaction regulation task, and interaction outcome task. Evaluating seven recent MLLMs under verbalized-vision and direct-vision reveals a clear gap between local role enactment and interaction management: role-specific expression and conflict handling are near saturation, whereas interaction regulation and visually grounded outcome achievemen
    
[^306]: 多跳知识组合受预训练暴露程度的限制

    Multi-Hop Knowledge Composition is Bound by Pretraining Exposure

    [https://arxiv.org/abs/2606.09338](https://arxiv.org/abs/2606.09338)

    该研究揭示大语言模型的多跳知识组合能力本质上受预训练时对组合上下文暴露程度的限制——组合式预训练只能迁移到已暴露个体的未见问题，而永远无法惠及从未在组合上下文中出现过的个体。

    

    大语言模型在隐式多跳推理方面表现不佳：一个模型能够正确回答“$X$出生于什么时候？”和“谁是$Y$最亲密的朋友？”，但在单次前向传播中却无法回答“$Y$最亲密的朋友出生于什么时候？”——即使这两个事实都被完美记住且可被单独检索。我们在一个受控的自然语言环境中研究这种失败现象，该环境严格区分了在预训练期间接触过组合上下文的个体和从未出现在任何此类上下文中的个体。我们确认，即使单跳准确率高达97%，组合失败仍然存在，这表明这种差距是预训练层面的失败而非知识缺失。我们提出并测试了九种以数据为中心的增强格式，发现组合式预训练能够迁移到已暴露个体的未见问题上，但永远不会迁移到未出现在组合式预训练中的个体上，这表明在预训练期间对组合上下文的暴露是……

    arXiv:2606.09338v2 Announce Type: replace  Abstract: Large Language Models fail at implicit multi-hop reasoning: a model answers "When was $X$ born?" and "Who is $Y$'s closest friend?" correctly but fails on "When was $Y$'s closest friend born?" in a single forward pass, even when both facts are perfectly memorized and individually retrievable. We study this failure in a controlled natural language setting with a strict separation between individuals exposed to compositional contexts during pretraining and those that never appear in any such context. We confirm that compositional failure persists even at 97% 1-hop accuracy, establishing the gap as a pretraining failure rather than a knowledge absence. We propose and test nine data-centric augmentation formats and find that compositional pretraining transfers to unseen questions for exposed individuals, but never to individuals absent from compositional pretraining, suggesting that exposure to compositional contexts during pretraining i
    
[^307]: 弥合智能体与世界的鸿沟：面向基于大语言模型智能体的语言世界模型

    Bridging the Agent-World Gap: Language World Models for LLM-based Agents

    [https://arxiv.org/abs/2606.09032](https://arxiv.org/abs/2606.09032)

    本综述提出了一个围绕智能体生命周期组织的正式框架，系统性地回顾了语言世界模型（LWMs）这一新兴方向，旨在弥合基于LLM的智能体反应式行为与环境动态显式建模之间的鸿沟，从而支持规划、高效学习和有原则的评估。

    

    基于大语言模型（LLM）的智能体正被越来越多地应用于网页导航、代码编辑、工具使用和长程对话等任务。然而，许多智能体在很大程度上仍然是反应式的，仅将观察映射为动作，缺乏对环境结构和动态的显式建模。这推动了语言世界模型（Language World Models, LWMs）的发展，它使用自然语言或形式语言来表示世界知识，并在给定智能体可见的交互历史的条件下预测候选动作的后果。语言作为一种建模媒介，可以与多模态观测和输出相结合，包括网页、终端输出、API响应、用户回复和屏幕截图。这些预测能力支持规划、高效学习和有原则的评估。本综述通过一个围绕智能体生命周期组织的正式框架，系统地回顾了面向基于LLM智能体的语言世界模型，内容涵盖：（1）基础部分，介绍以状态转移为中心的形式化定义……

    arXiv:2606.09032v2 Announce Type: replace  Abstract: Large language model (LLM)-based agents are increasingly used for web navigation, code editing, tool use, and long-horizon dialogue. Yet many remain largely reactive, mapping observations to actions without an explicit model of environment structure and dynamics. This motivates language world models (LWMs), which use natural or formal language to represent world knowledge and predict the consequences of candidate actions given an agent-visible interaction history. Language serves as a modeling medium and can be combined with multimodal observations and outputs, including webpages, terminal outputs, API responses, user replies, and screenshots. These predictions support planning, efficient learning, and principled evaluation. This survey systematically reviews language world models for LLM-based agents through a formal framework organized around the agent lifecycle. It covers (1)Foundations, introducing a transition-centric formulatio
    
[^308]: 策略类型空间

    Strategic Type Spaces

    [https://arxiv.org/abs/2606.08297](https://arxiv.org/abs/2606.08297)

    本文为信息提供了策略基础，证明了不完全信息博弈中存在本质唯一的最小策略类型空间（STS），且其具有可被有限自动机刻画的递归结构。

    

    我们为信息提供了策略基础：在任何给定的不完全信息博弈中，我们定义了策略商作为信息表示，这些表示足以使玩家能够计算对其他玩家的最优反应。我们证明了：1/ 存在一个最小策略商的存在性和本质唯一性，称为策略类型空间（STS），其中类型由临时相关可理性化层级给出，并表示一组对其他玩家类型和自然状态的信念，这些信念使该层级合理化；2/ 最小STS具有递归结构，该结构可由有限自动机刻画。

    arXiv:2606.08297v2 Announce Type: replace-cross  Abstract: We provide a strategic foundation for information: in any given game with incomplete information we define strategic quotients as information representations that are sufficient for players to compute best-responses to other players. We prove 1/ existence and essential uniqueness of a minimal strategic quotient called the Strategic Type Space (STS) in which a type is given by an interim correlated rationalizability hierarchy and represents a set of beliefs over other players' types and nature that rationalize this hierarchy and 2/ that the minimal STS has a recursive structure that is captured by a finite automaton.
    
[^309]: 形式数学中的组合式学习行为研究

    On Compositional Learning Behaviours in Formal Mathematics

    [https://arxiv.org/abs/2605.28512](https://arxiv.org/abs/2605.28512)

    该论文提出S2B-LM基准以消除数值处理干扰并引导出潜在的组合式学习行为，并通过相关性与因果性分析证明这种能力而非模型规模是Lean 4定理证明器在奥赛级数学上成功的关键。

    

    基于语言模型的AI智能体若要攻克奥赛级别形式数学的难题，需要具备组合式学习行为——即在上下文中扎根并重新组合新符号结构的能力，而不仅仅是重新组合预先学习的原子单元。我们提出了S2B-LM，这是对评估CLB的符号行为基准（Symbolic Behaviour Benchmark）的改进版本，它消除了数值处理这一混杂因素，并增加了思维链支架，以引导（而不仅仅是探测）潜在的CLB能力。通过对十个Lean 4定理证明器在S2B-LM中的CLB能力与miniF2F整证明性能进行交叉评估，我们发现了支持我们主张的相关性和因果性证据：首先，通过象限测试进行的必要条件分析得到p=0.004，表明模型规模与性能相关，但并非取得性能的必要条件。其次，通过对比激活方法，利用S2B-LM轨迹从DeepSeek-Prover-V2-7B中提取编码CLB的激活方向……（摘要原文在此处截断）

    arXiv:2605.28512v3 Announce Type: replace  Abstract: Language model-based AI agents capable of conquering the Olympiad-level tail of formal mathematics require Compositional Learning Behaviours (CLBs) -- the capacity to ground and recombine novel symbolic structures in context, beyond mere recombination of prelearned atoms. We propose S2B-LM, an adaptation of the CLB-evaluating Symbolic Behaviour Benchmark that removes numerical processing as a confound and adds chain-of-thought scaffolding to elicit rather than merely probe latent CLB competency. Cross-evaluating ten Lean 4 theorem provers on CLB competency in S2B-LM and miniF2F whole-proof performance, we find correlational and causal evidence of our claim: First, a necessary-condition analysis via quadrant test yields p=0.004, with model scale correlating with performance but not being necessary for it. Second, extracting a CLB-encoding activation direction from DeepSeek-Prover-V2-7B using S2B-LM traces via Contrastive Activation Ad
    
[^310]: 扩散理论教程：从微分方程到扩散模型

    A Tutorial on Diffusion Theory: From Differential Equations to Diffusion Models

    [https://arxiv.org/abs/2605.22586](https://arxiv.org/abs/2605.22586)

    本教程从前向与反向随机微分方程两个视角统一介绍扩散模型的数学基础，推导训练目标，建立DDPM与VP-SDE的联系，并涵盖SDE数值求解方法与引导生成技术。

    

    扩散模型已成为生成建模的主流框架，但其数学基础往往以各自独立的方式呈现。本教程提供了一个统一的、自成体系的介绍，共分为三个部分。首先，我们构建一个将噪声传输至数据的前向生成随机微分方程（SDE），对干净数据端点进行边缘化处理，并直接从前向动力学推导训练目标。其次，我们从数据到噪声的条件路径出发，将其边缘化以获得前向过程，并推导相应的反向时间SDE和训练目标。在这一前向-反向框架中，我们还建立了去噪扩散概率模型（DDPM）与方差保持（VP）SDE之间的联系。第三，我们回顾了求解SDE的数值方法，并讨论了两种引导生成的方法：分类器引导和无分类器引导。

    arXiv:2605.22586v4 Announce Type: replace-cross  Abstract: Diffusion models have emerged as a leading framework for generative modeling, yet their mathematical foundations are often presented in separate treatments. This tutorial offers a unified, self-contained introduction organized into three parts. First, we construct a forward generative stochastic differential equation (SDE) that transports noise to data, marginalize over the clean data endpoint, and derive training objectives directly from the forward dynamics. Second, we begin with a conditional path from data to noise, marginalize it to obtain the forward process, and derive the corresponding reverse-time SDE and training objectives. Within this forward-reverse framework, we also establish the connection between denoising diffusion probabilistic models (DDPMs) and variance-preserving (VP) SDEs. Third, we review numerical methods for solving SDEs and discuss two approaches to guided generation: classifier guidance and classifie
    
[^311]: NeuroQA：一个经捷径审计的3D脑部MRI视觉问答基准

    NeuroQA: A Shortcut-Audited Benchmark for 3D Brain MRI Visual Question Answering

    [https://arxiv.org/abs/2605.20525](https://arxiv.org/abs/2605.20525)

    NeuroQA是一个大规模、经捷径审计的3D脑部MRI视觉问答基准，通过确定性生成和专家审核缓解文本捷径，实验揭示了当前视觉语言模型对图像证据的利用能力非常有限。

    

    我们提出了NeuroQA，这是一个大规模、经捷径审计的3D脑部MRI视觉问答基准。它包含来自12个数据集、12,977名受试者的56,948个问答对，涵盖5-104岁的年龄范围和五个临床领域。其203个模板涵盖是/否、多选和开放式三种格式的11个推理类别，并根据每个答案所需的证据提供基于图像和图像辅助的标注。问题和答案从影像测量、临床元数据和放射学报告中确定性地生成，并经过专家审查、自动验证和改进以缓解文本捷径。一个基于选项约束、由训练集派生的纯文本基线在保留的Test-Public测试集上达到46.0%的封闭格式准确率，相比之下随机猜测为39.5%。零样本视觉语言模型最高达到46.8%，低于微调后的纯文本模型（46.9%），图像增益最多仅为3.2个百分点。监督式3D CNN达到53.6%

    arXiv:2605.20525v2 Announce Type: replace-cross  Abstract: We present NeuroQA, a large-scale, shortcut-audited benchmark for 3D brain MRI visual question answering. It comprises 56,948 question-answer pairs from 12,977 subjects across 12 datasets, spanning ages 5-104 and five clinical domains. Its 203 templates cover 11 reasoning categories in Yes/No, multiple-choice, and open-ended formats, with image-grounded and image-informed annotations based on the evidence each answer requires. Questions and answers are generated deterministically from imaging measurements, clinical metadata, and radiology reports, with expert review, automated verification, and refinement to mitigate textual shortcuts. An option-constrained, train-derived text-only baseline achieves 46.0% closed-format accuracy on held-out Test-Public, compared with 39.5% chance. Zero-shot VLMs reach at most 46.8%, below a fine-tuned text-only model (46.9%), with at most a 3.2-point Image Gain. A supervised 3D CNN achieves 53.6
    
[^312]: VERDI：通过分解推理实现基于验证的LLM裁判的单次调用置信度估计

    VERDI: Single-Call Confidence Estimation for Verification-Based LLM Judges via Decomposed Inference

    [https://arxiv.org/abs/2605.11334](https://arxiv.org/abs/2605.11334)

    VERDI无需额外推理调用，通过将验证式评估分解为子检查并从推理轨迹中提取三个结构性信号，实现了对LLM裁判判定结果的可靠单次调用置信度估计，解决了词元对数概率不可用或饱和的问题。

    

    LLM-as-Judge（大语言模型作为裁判）系统被广泛部署用于自动化评估，但实践者缺乏可靠的方法来判断何时应当信任裁判的判定结果。词元对数概率作为标准的事后置信度信号，在许多商业LLM中并不可用，即使可用，在结构化JSON输出下也会在0.999以上饱和，失去区分能力。我们提出了VERDI（验证-分解推理），这是一种从结构化裁判已经生成的推理轨迹中提取置信度的方法，无需任何额外的推理调用。VERDI将每次验证式评估分解为子检查，并从中导出三个结构性信号：步骤-判定一致性、声明级边距和证据接地分数。我们将这些信号与Platt缩放的逻辑回归相结合。在三个公开基准上，VERDI在GPT-4.1-mini上取得了0.72-0.91的AUROC，在GPT-5.4-mini上取得了0.66-0.80的AUROC。在Qwen3.5-4B/9B/27B上（这些模型的答案词元对数概率呈反向校准）……

    arXiv:2605.11334v2 Announce Type: replace-cross  Abstract: LLM-as-Judge systems are widely deployed for automated evaluation, yet practitioners lack reliable methods to know when a judge's verdict should be trusted. Token log-probabilities, the standard post-hoc confidence signal, are unavailable for many commercial LLMs and, even when accessible, saturate above 0.999 with structured JSON output.   We introduce VERDI (VERification-Decomposed Inference), a method that extracts confidence from the reasoning trace a structured judge already produces, with no additional inference calls. VERDI decomposes each verification-style evaluation into sub-checks and derives three structural signals: Step-Verdict Alignment, Claim-Level Margin, and Evidence Grounding Score. We combine them with Platt-scaled logistic regression.   On three public benchmarks, VERDI achieves AUROC 0.72-0.91 on GPT-4.1-mini and 0.66-0.80 on GPT-5.4-mini. On Qwen3.5-4B/9B/27B, where answer-token logprobs are anti-calibrat
    
[^313]: 基于大语言模型的多智能体系统中的集体对齐：通过统计物理学从合作中分离偏见

    Collective Alignment in LLM Multi-Agent Systems: Disentangling Bias from Cooperation via Statistical Physics

    [https://arxiv.org/abs/2605.10528](https://arxiv.org/abs/2605.10528)

    本文提出一种基于统计物理学的方法，研究LLM多智能体系统在二维格点上的集体行为，发现温度驱动的有序-无序转变，并可分离社会从众性与内在偏见。

    

    我们研究了基于大语言模型的多智能体系统在二维方格上的集体动力学，并提出了一种模型无关的统计物理学方法，以将社会从众性与内在偏见分离，检验采样温度是否充当物理控制参数，并探测集体行为及可能的相变。每个格点放置一个相同的大语言模型智能体，其状态为二元（是/否），通过向模型描述其四个最近邻邻居的情况来更新；采样温度 $T$ 是唯一的控制参数。我们在三个开源权重模型上测量了磁化强度和磁化率，采用全局翻转协议来反转记录的答案，从而直接检验邻居的影响。所有模型都表现出温度驱动的有序-无序转变和磁化率峰值。有限尺寸有效指数（$\gamma/\nu \approx 1.0$、$1.7...$）

    arXiv:2605.10528v2 Announce Type: replace-cross  Abstract: We investigate the collective dynamics of LLM-based multi-agent systems on a 2D square lattice and present a model-agnostic statistical-physics method to disentangle social conformity from intrinsic bias, to test whether the sampler temperature acts as a physical control parameter, and to probe collective behavior and possible phase transitions. Each site hosts an identical LLM agent with a binary state (yes/no), updated by querying the model with a description of its four nearest neighbors; the sampler temperature $T$ is the sole control parameter. Across three open-weight models (llama3.1:8b, phi4-mini:3.8b, mistral:7b) we measure magnetization and susceptibility under a global-flip protocol that inverts the recorded answers and provides a direct test of neighbor influence. All models show temperature-driven order-disorder crossovers and susceptibility peaks. The finite-size effective exponents ($\gamma/\nu \approx 1.0$, $1.7
    
[^314]: TTS-PRISM：面向细粒度诊断的感知推理与可解释语音模型

    TTS-PRISM: A Perceptual Reasoning and Interpretable Speech Model for Fine-Grained Diagnosis

    [https://arxiv.org/abs/2604.22225](https://arxiv.org/abs/2604.22225)

    TTS-PRISM是一个面向普通话TTS的多维度诊断框架，通过12维评估体系、对抗性扰动构建的诊断数据集以及评估体系驱动的指令微调端到端模型，实现了对声学伪影的细粒度诊断，并与人类评分的一致性优于通用模型。

    

    尽管生成式文本转语音（TTS）模型的质量已接近人类水平，但单一的整体性指标无法诊断细粒度的声学伪影，也无法解释感知质量的崩溃问题。为解决这一问题，我们提出了TTS-PRISM，一个面向普通话的多维度诊断框架。首先，我们建立了一个涵盖从稳定性到高级表现力的12维评估体系。其次，我们设计了一个包含对抗性扰动和专家锚点的针对性合成流程，以构建高质量的诊断数据集。第三，通过基于评估体系的指令微调，将显式评分标准和推理过程嵌入到高效的端到端模型中。在1,600个样本的金标准测试集上的实验表明，TTS-PRISM在与人类评分的一致性方面优于通用模型。对六种TTS范式的画像分析建立了直观的诊断标志，揭示了细粒度的能力差异。TTS-PRISM是开源的，代码和模型检查点可在https://github.com/xiaomi-research/tts-pri获取。

    arXiv:2604.22225v2 Announce Type: replace  Abstract: While generative text-to-speech (TTS) models approach human-level quality, monolithic metrics fail to diagnose fine-grained acoustic artifacts or explain perceptual collapse. To address this, we propose TTS-PRISM, a multi-dimensional diagnostic framework for Mandarin. First, we establish a 12-dimensional schema spanning stability to advanced expressiveness. Second, we design a targeted synthesis pipeline with adversarial perturbations and expert anchors to build a high-quality diagnostic dataset. Third, schema-driven instruction tuning embeds explicit scoring criteria and reasoning into an efficient end-to-end model. Experiments on a 1,600-sample Gold Test Set show TTS-PRISM outperforms generalist models in human alignment. Profiling six TTS paradigms establishes intuitive diagnostic flags that reveal fine-grained capability differences. TTS-PRISM is open-source, with code and checkpoints at https://github.com/xiaomi-research/tts-pri
    
[^315]: 注意空间推理与行动之间的差距！使用Spatial-Gym逐步评估智能体

    Mind the Gap Between Spatial Reasoning and Acting! Step-by-Step Evaluation of Agents With Spatial-Gym

    [https://arxiv.org/abs/2604.09338](https://arxiv.org/abs/2604.09338)

    论文提出Spatial-Gym交互式环境，逐步评估智能体的空间约束推理能力，发现最强模型GPT-OSS 120B的解决率仅16.0%，比人类基线98.0%低82个百分点，且逐步交互格式对弱模型有帮助但对强模型有害。

    

    空间推理是导航和机器人技术的核心，然而在这些任务上衡量模型的能力仍然很困难。现有的基准测试以一次性方式评估模型，要求模型在单次响应中生成完整解决方案，这与人类在交互环境中逐步工作的方式不同。我们提出了Spatial-Gym，这是一个Gymnasium环境，它通过将2D网格谜题中的寻路作为带有可选回溯的顺序决策任务进行测试，从而隔离出空间约束推理能力。我们在500个回合上将八个模型在三种设置（一次性、逐步、带回溯的逐步）下与人类、随机和A*基线进行了对比评估。我们的实验有四个关键发现。首先，表现最好的模型GPT-OSS 120B的解决率为16.0%，比人类基线（98.0%）低82个百分点。其次，逐步格式通过消除格式错误帮助了较弱的模型（最高提升5.4%），但损害了更强的模型（最高下降5.6%）。

    arXiv:2604.09338v2 Announce Type: replace  Abstract: Spatial reasoning is central to navigation and robotics, yet measuring model capabilities on these tasks remains difficult. Existing benchmarks evaluate models in a one-shot setting, requiring full solution generation in a single response, unlike humans, who work in interactive environments step-by-step. We introduce Spatial-Gym, a Gymnasium environment that isolates spatial constraint reasoning by testing pathfinding in 2D-grid puzzles as a sequential decision task with optional backtracking. We evaluate eight models in three settings (one-shot, step-by-step, step-by-step with backtracking) against human, random, and A* baselines on 500 episodes. Our experiments have four key findings. First, the best model, GPT-OSS 120B, achieves a solve rate of 16.0%, 82 points below the human baseline (98.0%). Second, step-by-step format helps weaker models (up to +5.4%) by removing formatting errors, but hurts stronger models (up to -5.6%) by co
    
[^316]: 在Lean中通过各向同性直线形式化自对偶码的构建方法

    Formalizing building-up constructions of self-dual codes through isotropic lines in Lean

    [https://arxiv.org/abs/2604.08485](https://arxiv.org/abs/2604.08485)

    本文在Lean证明助手中形式化了自对偶码的构建方法，证明了双坐标约化与Kim构建法的互逆性，并通过各向同性直线发展了q元推广，构造出多种最优自对偶码。

    

    本文的目的有两个方面。首先，我们证明，经过指定的形式等距变换后，Chinburg和Zhang的二进制Hilbert符号实现中的双坐标约化与Kim的构建方法在置换等价意义下互为逆运算。其次，对于 $q\equiv1\pmod4$，我们发展了这种约化-扩展机制的 $q$ 元类似物。恒等式 $c^2=-1$ 给出了控制分裂构造的各向同性直线。对于每个固定的坐标有序配对，我们得到一个通用的秩-$r$ 盒式规范形式，其中 $r$ 是与这些各向同性直线乘积交集的维数。应用包括 $\mathbb{F}_{5}$ 上的最优自对偶 $[6,3,4]$ 和 $[8,4,4]$ 码，$\mathbb{F}_{13}$ 上的最优自对偶 $[8,4,5]$ 和 $[10,5,6]$ 码，以及 $\mathbb{F}_{13}$ 上的自对偶 $[12,6,6]$ 码。我们还给出了自对偶 $[18,9,8]$ 和 $[20,10\cdots$ 码的精确重复盒式实现。

    arXiv:2604.08485v2 Announce Type: replace-cross  Abstract: The purpose of this paper is two-fold. First, we show that, after a specified form isometry, the two-coordinate reduction in the binary Hilbert-symbol realization of Chinburg and Zhang is inverse to Kim's building-up construction, up to permutation equivalence. Second, for $q\equiv1\pmod4$, we develop a $q$-ary analogue of this reduction-and-extension mechanism. The identity $c^2=-1$ yields the isotropic line governing the split construction. For every fixed ordered pairing of the coordinates, we obtain a universal rank-$r$ boxed normal form, where $r$ is the dimension of the intersection with the product of these isotropic lines. Applications include optimal self-dual $[6,3,4]$ and $[8,4,4]$ codes over $\mathbb F_{5}$, optimal self-dual $[8,4,5]$ and $[10,5,6]$ codes over $\mathbb F_{13}$, and a self-dual $[12,6,6]$ code over $\mathbb F_{13}$. We also give an exact repeated boxed realization of self-dual $[18,9,8]$ and $[20,10
    
[^317]: 利用自主智能体复现并推进前沿AI研究

    Reproducing and advancing frontier AI research with autonomous agents

    [https://arxiv.org/abs/2604.05550](https://arxiv.org/abs/2604.05550)

    AutoSOTA是一个自主智能体研究系统，能够从论文和代码出发复现前沿AI研究实验，并利用成功与失败实验的完整可追溯轨迹来迭代探索新的研究方向。

    

    科学进步常常通过引入新能力、揭示局限性以及实现方法的新组合来创造新的研究机会。自主地探索这些机会需要可靠的实验起点，以及收集实证证据并利用其迭代发展新研究方向的能力。在此，我们提出AutoSOTA，一个能够复现前沿研究并探索新方法论可能性的智能体研究系统。AutoSOTA从一篇研究论文及其配套代码出发，重建实验设置，提出基于文献和实验反馈的方法，并对其进行实现和评估。与主要记录最终方法和结果的研究论文不同，AutoSOTA保留了成功实验和失败实验的产物，提供了可追溯的轨迹，为后续探索提供参考。在对100篇ICML 2026论文的评估中（摘要不完整）

    arXiv:2604.05550v3 Announce Type: replace  Abstract: Scientific progress often creates new research opportunities by introducing capabilities, revealing limitations and enabling new combinations of methods. Exploring these opportunities autonomously requires reliable experimental starting points and the ability to gather empirical evidence and use it to iteratively develop new research directions. Here we present AutoSOTA, an agentic research system that reproduces frontier studies and explores new methodological possibilities. Starting from a research paper and its accompanying code, AutoSOTA reconstructs the experimental setting, proposes methods informed by literature and experimental feedback, and implements and evaluates them. Unlike research papers that primarily document final methods and outcomes, AutoSOTA preserves artifacts from both successful and failed experiments, providing traceable trajectories that can inform subsequent exploration. In an evaluation on 100 ICML 2026 pa
    
[^318]: DP-OPD：面向语言模型的差分隐私同策略蒸馏

    DP-OPD: Differentially Private On-Policy Distillation for Language Models

    [https://arxiv.org/abs/2604.04461](https://arxiv.org/abs/2604.04461)

    提出差分隐私同策略蒸馏方法DP-OPD，通过教师模型对学生自生成文本进行词元级监督并结合DP-SGD训练，在保护训练记录隐私的前提下提升了压缩后语言模型的效用。

    

    将语言模型适配到敏感文本上面临两大挑战：保护个体训练记录的隐私，以及通过模型压缩降低部署成本。差分隐私随机梯度下降（DP-SGD）能够提供记录级别的隐私保护，但往往会降低模型效用。知识蒸馏利用较大教师模型的预测来训练较小的学生模型，但传统蒸馏通常使用取自训练数据的文本延续，而非学生模型自身生成的文本。我们研究了同策略蒸馏——即使用学生模型生成的文本并在教师模型的指导下进行训练——能否在差分隐私约束下提升模型效用。我们提出差分隐私同策略蒸馏（DP-OPD），该方法将广义知识蒸馏与学生模型的DP-SGD训练相结合。由一个冻结的预训练教师模型在学生模型生成的延续文本上提供词元级别的监督，而无需……

    arXiv:2604.04461v2 Announce Type: replace-cross  Abstract: Adapting language models to sensitive text raises two challenges: protecting individual training records and reducing deployment costs through model compression. Differentially Private Stochastic Gradient Descent (DP-SGD) provides record-level privacy but often reduces model utility. Knowledge distillation trains a smaller student using predictions from a larger teacher, although conventional distillation typically uses continuations taken from the training data rather than text generated by the student itself. We investigate whether on-policy distillation, which uses student-generated text for training with teacher guidance, can improve utility under differential privacy. We propose Differentially Private On-Policy Distillation (DP-OPD), which combines generalized knowledge distillation with DP-SGD training of the student. A frozen pretrained teacher provides token-level supervision on student-generated continuations, without 
    
[^319]: 开放制裁配对：基于大型语言模型的大规模实体匹配

    OpenSanctions Pairs: Large-Scale Entity Matching with LLMs

    [https://arxiv.org/abs/2603.11051](https://arxiv.org/abs/2603.11051)

    本文发布了首个大规模制裁数据实体匹配基准，并证明GPT-4o等大型语言模型显著优于传统规则方法。

    

    arXiv:2603.11051v2 公告类型：替换交叉 摘要：我们发布了OpenSanctions Pairs，这是首个针对制裁和开源情报数据的大规模公开实体匹配基准测试数据集。该数据集包含755,540个专家标注的配对，覆盖超过100万个实体，聚合自45个司法管辖区的293个源数据集。它捕捉了合规数据中的现实世界多样性，涵盖多种语言和书写系统（如拉丁、西里尔、阿拉伯文）、不一致的结构以及随时间变化的来源，比先前的实体匹配基准测试更具异质性。作为基线，我们评估了基于生产规则匹配器（nomenklatura RegressionV1）以及开源和闭源大型语言模型在零样本和少样本设置下的表现，每种情况均在有无MIPROv2提示优化的情况下进行测试，以控制提示敏感性。基于规则的基线达到91.3%的F1分数；GPT-4o以99.0%的F1分数获得最佳结果，而本地可部署的开源模型（DeepSeek-R1-Distill-Qwen-14B）也表现优异。

    arXiv:2603.11051v2 Announce Type: replace-cross  Abstract: We release OpenSanctions Pairs, the first large-scale public benchmark for entity matching on sanctions and OSINT data. The dataset includes 755,540 expert-labeled pairs over 1 million entities, aggregated from 293 source datasets across 45 jurisdictions. It captures real-world diversity in compliance data, spanning multiple languages and writing systems (e.g., Latin, Cyrillic, Arabic), inconsistent structure, and time-varying provenance, and is substantially more heterogeneous than prior entity matching benchmarks. As baselines, we evaluate the production rule-based matcher (nomenklatura RegressionV1) alongside open- and closed-source LLMs in both zero- and few-shot settings, each tested with and without MIPROv2 prompt optimization to control for prompt sensitivity. The rule-based baseline reaches 91.3\% F1; GPT-4o achieves the best result at 99.0\% F1, and a locally deployable open-source model (DeepSeek-R1-Distill-Qwen-14B) 
    
[^320]: 数据生成过程中的层次化潜在结构统一了跨尺度的机制性现象

    Hierarchical Latent Structures in Data Generation Process Unify Mechanistic Phenomena across Scale

    [https://arxiv.org/abs/2603.06592](https://arxiv.org/abs/2603.06592)

    本文将归纳头、函数向量与九头蛇效应这三种机制可解释性现象统一归因于数据生成过程中的层次化潜在结构，从而解释了它们为何在不同模型家族与规模中普遍出现。

    

    当代机制可解释性研究在基于Transformer的语言模型的神经信息处理中揭示了许多令人困惑的现象，例如归纳头、函数向量和九头蛇效应。其中一些个别现象已被独立地与不同的数据分布特性联系起来，而另一些则松散地与模型架构及Transformer处理信息的方式相关联。然而，对数据、模型架构和优化之间关系的统一理解仍然缺失，未能回答一个根本性问题：为什么这三种现象（归纳头、函数向量、九头蛇效应）尽管看似互不相关，却普遍存在于不同的模型家族和规模之中？在本工作中，我们通过将这三种现象统一归结为数据生成过程中层次化潜在结构的结果，回答了这一问题。

    arXiv:2603.06592v3 Announce Type: replace  Abstract: Contemporary studies in mechanistic interpretability have uncovered many puzzling phenomena in the neural information processing of Transformer-based language models, such as induction heads, function vectors, and the Hydra effect. Some of these individual phenomena have been independently tied to different data distributional properties, while some have been loosely associated with model architecture and how Transformers process information. However, a unified understanding of the relationship between data, model architecture, and optimization remains lacking, failing to answer the fundamental question: why do these three phenomena (induction heads, function vectors, the Hydra effect) appear universally across different model families and scales, despite their seeming disconnect? In this work, we answer this question by unifying these three phenomena as consequences of hierarchical latent structures in the data generation process. W
    
[^321]: 预备、开火、瞄准：理解扩散语言模型中的依赖对齐生成

    Ready, Fire, Aim: Understanding Dependency-Aligned Generation in Diffusion Language Models

    [https://arxiv.org/abs/2601.22035](https://arxiv.org/abs/2601.22035)

    该论文提出了诊断基准 ReasonOrderQA，首次直接测量扩散语言模型是否真正利用灵活的生成顺序来遵循任务依赖顺序，并发现基于不确定性解码的 LLaDA 和 Dream 在答案前置的冲突场景下通常会先计算出答案所依赖的数值、之后才生成答案。

    

    扩散语言模型（DLLMs）在生成顺序上提供了灵活性，有望在依赖顺序与从左到右输出顺序相冲突的任务上提升准确性和效率。然而，传统评估只关注最终答案的准确性，在此类评估中小块解码通常得分更高，因此尚不清楚扩散语言模型究竟在多大程度上利用这种灵活性来遵循依赖顺序。为了直接衡量这一点，我们引入了 ReasonOrderQA，这是一个包含已知中间结果的多步计算诊断基准。我们通过两种方式在文本顺序与依赖顺序之间制造冲突：一是将最终答案放在推理过程之前（这一方式适用于任何数据集），二是将计算行以倒序书写（这要求响应具有显式的依赖关系，正如 ReasonOrderQA 中那样）。在答案前置的设定下，使用基于不确定性解码的 LLaDA 和 Dream 通常会在其依赖数值生成之后才生成答案……（原文摘要到此截断）

    arXiv:2601.22035v2 Announce Type: replace-cross  Abstract: Diffusion language models (DLLMs) offer flexibility in generation order, potentially improving accuracy and efficiency on tasks whose dependency order conflicts with left-to-right output. However, conventional evaluations focus on final-answer accuracy, where small-block decoding often scores higher, leaving unclear to what extent DLLMs use this flexibility to follow the dependency order. To measure this directly, we introduce ReasonOrderQA, a diagnostic benchmark of multi-step computations with known intermediate results. We create conflicts between text order and dependency order in two ways: placing the final answer before the reasoning, which applies to any dataset, and writing the calculation lines in reverse, which requires responses with explicit dependencies, as in ReasonOrderQA. With the answer first, LLaDA and Dream with uncertainty-based decoding usually generate the answer after the values it is computed from, and t
    
[^322]: 人格悖论：作为临床语言模型行为先验的医学人格

    The Persona Paradox: Medical Personas as Behavioral Priors in Clinical Language Models

    [https://arxiv.org/abs/2601.05376](https://arxiv.org/abs/2601.05376)

    该研究系统评估了十个大语言模型中人格条件化对临床决策的影响，发现医学人格的作用是非单调且依赖上下文的——急诊导向人格在危重症病例中提升性能高达20%，却在初级保健病例中降低性能高达51%，从而挑战了人格设置能单调提升模型安全性的普遍假设。

    

    人格条件化可以被视为大语言模型（LLM）的一种行为先验，人们通常假设它能够带来可预测的行为，并以单调的方式提升安全性。我们在高风险的临床决策任务中，通过系统地评估跨十个大语言模型（涵盖四个模型家族，既包括医学微调模型也包括通用模型）的基于人格的控制方法，对这一假设提出了挑战。我们研究了专业角色和交互风格如何影响模型在医学任务中的行为。我们使用涵盖任务准确性、校准度和风险姿态的多维度评估方法，在临床分诊和患者安全合规任务上评估模型性能。我们发现其效应具有系统性、上下文依赖性和非单调性。面向急诊的医学人格在危重症病例中可将准确性和校准度提升高达20%，但在初级保健病例中却会使性能下降多达51%，这种逆转现

    arXiv:2601.05376v2 Announce Type: replace  Abstract: Persona conditioning can be viewed as a behavioral prior for large language models (LLMs) and is often assumed to confer predictable behavior and improve safety in a monotonic manner. We challenge this assumption in high-stakes clinical decision-making tasks by systematically evaluating persona-based control across ten LLMs spanning four model families, both medical fine-tuned and general-purpose. We examine how professional roles and interaction styles influence model behavior across medical tasks. We assess performance on clinical triage and patient safety compliance tasks using multidimensional evaluations that capture task accuracy, calibration, and risk posture. We find systematic, context-dependent, and non-monotonic effects. Emergency-oriented medical personas improve performance in critical care cases by up to 20\% in accuracy and calibration, but degrade performance in primary-care cases by as much as 51\%, a reversal that h
    
[^323]: Mind2Report：通过认知深度研究智能体实现专家级商业报告综合

    Mind2Report: Expert-Level Commercial Report Synthesis via Cognitive Deep Research Agent

    [https://arxiv.org/abs/2601.04879](https://arxiv.org/abs/2601.04879)

    Mind2Report通过认知深度研究智能体模拟商业分析师，采用意图探测、递归证据提炼和动态大纲演化，解决搜索漂移和上下文饱和问题，生成专家级商业报告。

    

    arXiv:2601.04879v2 公告类型：替换 摘要：从海量且嘈杂的网络来源中综合信息丰富的商业报告，对高风险商业决策至关重要。尽管最近的深度研究智能体（DRAs）取得了显著进展，但其报告在质量、可靠性和覆盖范围方面仍存在局限。这些主要源于模糊意图导致的搜索漂移、检索到的网页内容迅速使上下文窗口饱和，以及单次综合限制了报告的全面性。在本工作中，我们提出了Mind2Report，一种认知深度研究智能体，模拟商业分析师来综合专家级报告。Mind2Report首先探测细粒度的商业意图以建立结构化大纲，然后递归探索网络来源并将验证过的证据提炼到研究记忆中，以保持上下文效率。同时，研究记忆和大纲持续共同演化，优化报告结构以避免僵化的初始规划。最终，其生成全面、可靠且结构良好的报告，在多个行业中达到专家级水平。

    arXiv:2601.04879v2 Announce Type: replace  Abstract: Synthesizing informative commercial reports from massive and noisy web sources is critical for high-stakes business decisions. Although recent deep research agents (DRAs) achieve notable progress, their reports remain limited in quality, reliability, and coverage. These mainly stem from ambiguous intents that cause search drift, retrieved web content that rapidly saturates the context window, and single-pass synthesis that limits report comprehensiveness. In this work, we propose Mind2Report, a cognitive deep research agent that emulates commercial analysts to synthesize expert-level reports. Mind2Report first probes fine-grained commercial intent to establish a structured outline, then recursively explores web sources and distills validated evidence into research memory to preserve context efficiency. Meanwhile, the research memory and outline continuously co-evolve, refining the report structure to avoid rigid initial planning. Fin
    
[^324]: FLEx：通过提示与上下文蒸馏从少量经过验证的解释中学习

    FLEx: Learning from Few Verified Explanations through Prompting and Context Distillation

    [https://arxiv.org/abs/2601.04157](https://arxiv.org/abs/2601.04157)

    FLEx 方法通过挑选少量经过验证的错误解释并总结为共享指令，以系统提示或上下文蒸馏成低秩适配器的方式，仅用4-11条解释即可显著提升语言模型在多个基准上的表现。

    

    语言模型常常重复某些错误，而一条简短的解释就足以在单个样例上纠正这些错误。我们研究如何将少量这样的解释转化为可复用的指导。FLEx 挑选有代表性的训练错误，验证每条解释确实能纠正目标模型的响应，并将这些解释总结为一条共享指令。候选总结根据其引发的表示变化与经验证解释所引发的表示变化之间的一致性进行排序，权重反映了错误聚类的频率。所得指令既可作为系统提示的附加内容（FLEx-P），也可通过上下文蒸馏迁移到低秩适配器中（FLEx-D）。在13个模型上，FLEx-P 使用每个模型-数据集对仅4至11条经过验证的解释，相比零样本思维链，在 CounterBench 上将报告的平均分数提升了8.0个百分点，在 GSM8K 上提升2.5个百分点，在 ReasonIF 上提升11.8个百分点。它在被评估的方法中获得了最高的平均分数……

    arXiv:2601.04157v3 Announce Type: replace  Abstract: Language models often repeat errors that a short explanation can correct on an individual example. We study how to turn a few such explanations into reusable guidance. FLEx selects representative training errors, verifies that each explanation corrects the target model's response, and summarizes the explanations into a shared instruction. Candidate summaries are ranked by the alignment between their induced representation changes and those induced by the verified explanations, with weights reflecting error-cluster frequency. The resulting instruction can be used as a system-prompt addition (FLEx-P) or transferred into a low-rank adapter by context distillation (FLEx-D). Across 13 models, FLEx-P improves the reported mean score over zero-shot chain-of-thought by 8.0 percentage points on CounterBench, 2.5 on GSM8K, and 11.8 on ReasonIF, using 4-11 verified explanations per model-dataset pair. It has the highest mean score among the eva
    
[^325]: pdfQA：多样化、具有挑战性且真实的PDF问答数据集

    pdfQA: Diverse, Challenging, and Realistic Question Answering over PDFs

    [https://arxiv.org/abs/2601.02285](https://arxiv.org/abs/2601.02285)

    本文提出pdfQA多领域PDF问答数据集，包含2K条人工标注和5.4K条合成问答对，并从十个复杂度维度加以区分，为端到端问答流程评估提供了新基准。

    

    PDF是互联网上第二大常用文档类型（仅次于HTML）。然而，现有的问答数据集通常从文本源构建，或仅针对特定领域。在本文中，我们提出了pdfQA，这是一个多领域数据集，包含2K条人工标注的问答对（real-pdfQA）和5.4K条合成问答对（syn-pdfQA），并从十个复杂度维度（如文件类型、来源模态、来源位置、答案类型等）对问答对进行区分。我们在两个数据集上应用并评估了质量和难度过滤器，从而获得有效且具有挑战性的问答对。我们使用开源大语言模型来回答这些问题，揭示了与这些复杂度维度相关的现有挑战。pdfQA为端到端问答流程评估提供了基础，能够测试多样化的技能组合以及局部优化效果（如信息检索或解析方面的优化）。

    arXiv:2601.02285v3 Announce Type: replace-cross  Abstract: PDFs are the second-most used document type on the internet (after HTML). Yet, existing QA datasets commonly start from text sources or only address specific domains. In this paper, we present pdfQA, a multi-domain 2K human-annotated (real-pdfQA) and 5.4K synthetic dataset (syn-pdfQA) differentiating QA pairs in ten complexity dimensions (e.g., file type, source modality, source position, answer type). We apply and evaluate quality and difficulty filters on both datasets, obtaining valid and challenging QA pairs. We answer the questions with open-source LLMs, revealing existing challenges that correlate with our complexity dimensions. pdfQA presents a basis for end-to-end QA pipeline evaluation, testing diverse skill sets and local optimizations (e.g., in information retrieval or parsing).
    
[^326]: 迈向面向低秩权重的可逆模型合并

    Towards Reversible Model Merging For Low-rank Weights

    [https://arxiv.org/abs/2510.14163](https://arxiv.org/abs/2510.14163)

    针对低秩权重场景下传统模型合并导致的严重性能下降问题，提出可逆模型合并方法，避免将大量专家模型强制压缩进单组权重而无法保留各自行为。

    

    模型合并旨在将多个微调后的模型合并为一组在所有源任务上都能良好表现的单一权重。虽然先前的工作已经表明，合并可以近似各任务单独微调模型的性能，但这一领域在很大程度上忽略了模型被压缩为低秩表示的场景，无论是通过低秩适应（如LoRA）还是训练后的奇异值分解。我们首先证明，将传统的合并方法应用于低秩权重会导致合并模型的严重性能下降。更根本的是，随着专家模型数量的增加，将所有模型折叠成单个最终模型变得越来越受限，因为单组权重可能不再足以忠实地保留众多专门模型的行为。基于这些观察，我们提出了一种根本不同的方法：不再强制将所有适配器压缩为单一模型，而是采用可逆的模型合并方式（摘要在此处被截断）。

    arXiv:2510.14163v2 Announce Type: replace-cross  Abstract: Model merging aims to combine multiple fine-tuned models into a single set of weights that performs well across all source tasks. While prior work has shown that merging can approximate the performance of individual fine-tuned models for each task, it largely overlooks scenarios where models are compressed into low-rank representations, either through low-rank adaptation or post-training singular value decomposition. We first demonstrate that applying conventional merging methods to low-rank weights leads to severe performance degradation in the merged model. More fundamentally, as the number of expert models grows, collapsing all of them into a single final model becomes increasingly restrictive, since a single set of weights may no longer be sufficient to faithfully preserve the behavior of many specialized models. Motivated by these observations, we propose a fundamentally different approach: instead of forcing all adapters 
    
[^327]: 检测、恢复与净化混淆韩语毒性内容的统一基准

    A Unified Benchmark for Detecting, Recovering and Detoxifying Obfuscated Korean Toxicity

    [https://arxiv.org/abs/2510.10961](https://arxiv.org/abs/2510.10961)

    该论文提出了KOTOX统一基准，通过建立基于语言学的韩语混淆分类体系和17条转换规则，构建了包含6,882个实例的数据集，首次将毒性检测、文本去混淆和毒性文本净化三项任务纳入统一评估框架。

    

    文本混淆对毒性检测和净化构成了挑战，因为语言模型必须解读经过改变的表述才能识别并缓解有害内容。以往的研究主要考察了检测的鲁棒性，而对混淆情形下的文本恢复和净化关注较少。我们以韩语为案例，研究特定语言的混淆现象。通过对自然产生的混淆文本进行分析，我们建立了一个基于语言学的分类体系，并定义了涵盖五个类别的17条转换规则。我们提出了KOTOX数据集，包含6,882个实例，将原始的中性文本和毒性文本与其对应的混淆版本进行对齐。我们还提供了一个实现所提出规则的转换工具包。我们评估了毒性分类、中性文本去混淆以及混淆毒性文本净化三项任务。人类去混淆实验结果支持了所生成文本的可解释性。

    arXiv:2510.10961v5 Announce Type: replace-cross  Abstract: Text obfuscation poses a challenge to toxicity detection and detoxification because language models must interpret altered expressions to identify and mitigate harmful content. Prior studies primarily examined detection robustness and devoted less attention to text recovery and detoxification under obfuscation. We investigate language-specific obfuscation using Korean as a case study. We establish a linguistically grounded taxonomy and define 17 transformation rules across five categories through the analysis of naturally occurring obfuscated text. We introduce KOTOX, a dataset of 6,882 instances that align original neutral and toxic texts with their obfuscated counterparts. We also provide a transformation package that implements the proposed rules. We evaluate toxicity classification, neutral text deobfuscation, and obfuscated toxic text sanitization. Human deobfuscation results support the interpretability of the generated t
    
[^328]: SID：由自我信号驱动的多LLM辩论

    SID: Multi-LLM Debate Driven by Self Signals

    [https://arxiv.org/abs/2510.06843](https://arxiv.org/abs/2510.06843)

    该论文提出SID方法，首次利用模型级置信度和token级语义焦点这两类生成过程中的自我信号来自适应引导多LLM辩论，使高置信度智能体提前退出，从而减少冗余计算并提升辩论性能。

    

    大语言模型（LLMs）已在众多应用领域展现出令人瞩目的能力。近期研究探索了多LLM智能体辩论（MAD）这一方法，通过让多个LLM进行讨论并迭代优化回答来提升性能。然而，现有的MAD方法主要依赖外部结构，例如辩论图和使用LLM作为裁判，却忽视了生成过程中产生的自我信号（如token逻辑值和注意力）的应用。这一疏忽导致了冗余计算和潜在的性能下降。在本文中，我们将关注点转向多LLM辩论中的自我信号，提出了自我信号驱动的多LLM辩论方法（SID），该方法利用两类自我信号——模型级置信度和token级语义焦点，来自适应地引导辩论过程。我们的方法使高置信度的智能体能够在模型层面提前退出辩论。

    arXiv:2510.06843v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have exhibited impressive capabilities across diverse application domains. Recent work has explored Multi-LLM Agent Debate (MAD) as a way to enhance performance by enabling multiple LLMs to discuss and refine responses iteratively. Nevertheless, existing MAD methods predominantly focus on utilizing external structures, such as debate graphs, using LLM-as-a-Judge, while neglecting the application of self signals, such as token logits and attention, that arise during generation. This omission leads to redundant computation and potential performance degradation. In this paper, we shift the focus to the self signals of multi-LLM debate and introduce a Self-Signals Driven Multi-LLM Debate (SID), which leverages two types of self-signals: model-level confidence and token-level semantic focus, to adaptively guide the debate process. Our approach enables high-confidence agents to exit early at the model lev
    
[^329]: 面向大语言模型推理的离线强化学习中的未来策略近似

    Future Policy Approximation for Offline Reinforcement Learning in LLM Reasoning

    [https://arxiv.org/abs/2509.19893](https://arxiv.org/abs/2509.19893)

    本文提出未来策略近似（FPA）方法，通过基于未来策略而非当前策略的梯度加权，解决了离线强化学习中正确与错误推理轨迹的梯度纠缠问题，提升了LLM推理的离线训练效率。

    

    强化学习（RL）已成为大型语言模型（LLMs）复杂推理后训练的关键驱动力，然而在线RL引入了显著的稳定性和计算开销问题。离线RL通过将生成与训练解耦，提供了一种有吸引力的替代方案；然而，与在线算法相比，用于推理的离线算法仍优化不足。我们重新审视了策略梯度风格离线RL的潜力，并解决了离线学习中的一个核心挑战：梯度纠缠。在长视野推理轨迹中，正确和错误的解决方案共享大量令牌重叠，导致来自错误轨迹的梯度更新抑制了正确方案中同样关键的令牌。我们提出了未来策略近似（FPA），这是一种简单的离线策略梯度方法，它使用未来策略的估计而非当前策略来加权梯度，从而实现主动门控。

    arXiv:2509.19893v3 Announce Type: replace  Abstract: Reinforcement learning (RL) has emerged as a key driver of post-training for complex reasoning in large language models (LLMs), yet online RL introduces substantial instability and computational overhead. Offline RL offers a compelling alternative by decoupling generation from training; however, offline algorithms for reasoning remain under-optimized relative to their online counterparts. We revisit the potential of policy-gradient-style offline RL and address a central challenge in offline learning: gradient entanglement. In long-horizon reasoning trajectories, correct and incorrect solutions share substantial token overlap, causing gradient updates from incorrect trajectories to suppress tokens that are also critical for correct ones. We propose Future Policy Approximation (FPA), a simple offline policy-gradient method that weights gradients using an estimate of the future policy rather than the current policy, enabling proactive g
    
[^330]: 推理向量：通过任务算术将增益迁移到更早的检查点

    Reasoning Vectors: Transferring Gains to Earlier Checkpoints via Task Arithmetic

    [https://arxiv.org/abs/2509.01363](https://arxiv.org/abs/2509.01363)

    该研究提出“推理向量”方法，即从GRPO训练的权重更新中提取推理向量，并通过任务算术将其加到更早的模型检查点上，从而几乎完全恢复两阶段训练带来的数学推理增益，甚至在多数非数学任务上优于顺序训练。

    

    我们能否仅使用第二阶段训练产生的权重更新，来恢复两个训练阶段带来的数学能力增益？我们使用监督微调（SFT） followed by 组相对策略优化（GRPO）训练了五个语言模型。我们将模型的“推理向量”定义为其在GRPO训练期间权重的变化量，然后将该向量加到模型SFT之前的权重上。在三个数学基准测试中，将该更新应用于初始检查点时，平均分数提升了6.7-8.5个百分点；应用于SFT检查点时，提升了2.0-2.5分。对于每一个模型，迁移后的平均数学分数与顺序训练后的分数差距均在0.4分以内。在八个非数学基准测试中的六个上，所有五个模型迁移后的得分均高于顺序训练后的得分。然而，在MMLU上，所有五个模型的得分仍低于其初始水平。该权重更新恢复了大部分数学增益，但仅凭分数无法判断它是否改变了……（摘要在此处截断）

    arXiv:2509.01363v2 Announce Type: replace  Abstract: Can we recover the math gains from two stages of training using only the weight update from the second? We train five language models using supervised fine-tuning (SFT) followed by group relative policy optimization (GRPO). We define a model's reasoning vector as the change in its weights during GRPO. We then add this vector to the model's pre-SFT weights. Across three math benchmarks, the update raises the mean score by 6.7--8.5 percentage points when applied to the starting checkpoint and by 2.0--2.5 points when applied to the SFT checkpoint. For every model, the mean math score after transfer is within 0.4 points of the score after sequential training. On six of eight non-math benchmarks, all five models score higher after transfer than after sequential training. On MMLU, however, all five still score below their starting levels. The update recovers most of the gains in math, but the scores alone cannot tell us whether it changes 
    
[^331]: 重新思考对话情绪识别中的情境学习：从提示方法到演示增强的指令微调

    Rethinking In-Context Learning for Emotion Recognition in Conversations: From Prompting to Demonstration-Augmented Instruction Tuning

    [https://arxiv.org/abs/2508.11889](https://arxiv.org/abs/2508.11889)

    提出DAIT框架，通过在单阶段指令微调中将演示融入训练过程来对齐训练与推理，解决了对话情绪识别中情境学习和传统微调方法在引入演示时性能下降的问题。

    

    对话中的情绪识别（ERC）需要通过综合考虑对话历史和说话人之间的互动来识别每句话的情绪。尽管大语言模型（LLM）在生成式ERC方面取得了最新进展，但如何有效利用对话演示仍然具有挑战性。普通的情境学习（ICL）并不能可靠地从额外的演示中获益，甚至可能降低较小LLM的性能。同时，标准的监督微调（SFT）通常在没有情境演示的情况下进行，当在推理阶段引入演示时，会因分布和格式不匹配而导致显著的性能下降。为了解决这些局限性，我们提出了DAIT，一种单阶段的演示增强指令微调框架，用于对齐ERC的训练与推理。DAIT构建了一个由带有对话上下文的标注话语组成的演示池，并将其融入训练过程中……

    arXiv:2508.11889v2 Announce Type: replace  Abstract: Emotion recognition in conversations (ERC) requires identifying the emotion of each utterance by jointly considering dialogue history and speaker interactions. Despite recent advances in large language models (LLMs) for generative ERC, effectively leveraging conversational demonstrations remains challenging. Vanilla in-context learning (ICL) does not reliably benefit from additional demonstrations and can even degrade the performance of smaller LLMs. Meanwhile, standard supervised fine-tuning (SFT), typically performed without in-context demonstrations, suffers substantial performance degradation when demonstrations are introduced at inference time due to distribution and format mismatches. To address these limitations, we propose DAIT, a single-stage Demonstration-Augmented Instruction Tuning framework that aligns training and inference for ERC. DAIT constructs a demonstration pool of labeled utterances enriched with dialogue contex
    
[^332]: 通过时间异质性建模与表示对齐将大语言模型适配于时间序列预测

    Adapting LLMs to Time Series Forecasting via Temporal Heterogeneity Modeling and Representation Alignment

    [https://arxiv.org/abs/2508.07195](https://arxiv.org/abs/2508.07195)

    本文提出了TALON框架，通过异质时间编码器和表示对齐模块，分别解决时间模式异质性和模态差距问题，从而提升大语言模型在时间序列预测中的性能。

    

    arXiv:2508.07195v2 公告类型：替换交叉 摘要：近期进展表明，大语言模型（LLMs）可以被有效适配用于时间序列预测，展现出超越自然语言任务的强大潜力。然而，其性能仍受两个基本挑战的制约：时间模式固有的异质性，以及连续数值信号与离散语言表示之间的模态差距。在这项工作中，我们提出了TALON（时间异质性与语言导向网络），一个统一框架，通过建模时间异质性并促进表示对齐来增强基于LLM的预测。具体来说，我们设计了一个异质时间编码器，将多变量时间序列划分为结构连贯的片段，从而在不同时间模式上实现局部专家建模。为弥合模态差距，我们引入了一个表示对齐模块，将时间特征投影到语言空间中。

    arXiv:2508.07195v2 Announce Type: replace-cross  Abstract: Recent advances have demonstrated that Large Language Models (LLMs) can be effectively adapted for time series forecasting, revealing strong potential beyond natural language tasks. However, their performance remains constrained by two fundamental challenges: the inherent heterogeneity of temporal patterns and the modality gap between continuous numerical signals and discrete language representations. In this work, we propose \textbf{TALON} (Temporal-heterogeneity And Language-Oriented Network), a unified framework that enhances LLM-based forecasting by modeling temporal heterogeneity and promoting representation alignment. Specifically, we design a Heterogeneous Temporal Encoder that partitions multivariate time series into structurally coherent segments, enabling localized expert modeling across diverse temporal patterns. To bridge the modality gap, we introduce a Representation Alignment Module that projects temporal feature
    
[^333]: LaMPE：无需训练的长度感知多粒度位置编码方法，用于自适应长上下文扩展

    LaMPE: Length-aware Multi-grained Positional Encoding for Adaptive Long-context Scaling Without Training

    [https://arxiv.org/abs/2508.02308](https://arxiv.org/abs/2508.02308)

    LaMPE提出了一种无需训练的长度感知多粒度位置编码方法，通过参数化缩放sigmoid函数动态建立映射长度与输入长度的关系，从而充分利用模型有效上下文窗口，实现LLMs的自适应长上下文扩展。

    

    大语言模型（LLMs）在输入超过预训练上下文窗口时会出现显著的性能下降，其主要原因是旋转位置编码（RoPE）的分布外（OOD）行为。近期研究通过采用固定映射策略将分布外位置重新映射到分布内范围来缓解这一问题，但忽略了输入长度与模型有效上下文窗口之间的动态关系。为此，我们提出了长度感知多粒度位置编码（LaMPE），这是一种无需训练的方法，能够充分利用模型的有效上下文窗口，实现LLMs的自适应长上下文扩展。受相对位置左偏频率分布的启发，LaMPE通过参数化缩放sigmoid函数建立映射长度与输入长度之间的动态关系，从而在不同输入长度间自适应地分配位置容量。同时，LaMPE设计了

    arXiv:2508.02308v3 Announce Type: replace  Abstract: Large language models (LLMs) experience significant performance degradation when the input exceeds the pretraining context window, primarily due to the out-of-distribution (OOD) behavior of Rotary Position Embedding (RoPE). Recent studies mitigate this problem by remapping OOD positions into the in-distribution range with fixed mapping strategies, ignoring the dynamic relationship between input length and the model's effective context window. To this end, we propose Length-aware Multi-grained Positional Encoding (LaMPE), a training-free method that fully utilizes the model's effective context window for adaptive long-context scaling in LLMs. Motivated by the left-skewed frequency distribution of relative positions, LaMPE establishes a dynamic relationship between mapping length and input length through a parametric scaled sigmoid function to adaptively allocate positional capacity across varying input lengths. Meanwhile, LaMPE devise
    
[^334]: 面向结构化税则编码预测的领域自适应小型语言模型

    Domain-Adaptive Small Language Models for Structured Tax Code Prediction

    [https://arxiv.org/abs/2507.10880](https://arxiv.org/abs/2507.10880)

    该论文提出了一种基于编码器-解码器架构的领域自适应小型语言模型，能够从非结构化产品和服务数据中顺序预测层级化的税则编码（如HSN/SAC），从而提升跨国公司税务合规的准确性。

    

    跨国公司每天处理数千笔交易，每笔交易都必须遵守因司法管辖区而异且往往十分细微的税务法规。确定产品和服务税则编码（如HSN或SAC）是税务合规中的一个重要应用场景，准确确定这些编码对于避免税务处罚至关重要。本文提出了一种采用编码器-解码器架构的领域自适应小型语言模型（SLM），用于增强产品和服务税则编码的预测效果。在该方法中，我们利用非结构化的产品和服务数据来解决预测层级化税则编码序列的问题。我们采用基于编码器-解码器架构的SLM，因为该架构能够顺序生成税则编码，从而捕获税则编码内部存在的层级依赖关系。我们的实验表明，编码器-解码器SLM可以成功地应用于税则编码的顺序预测任务。

    arXiv:2507.10880v3 Announce Type: replace-cross  Abstract: Every day, multinational firms process thousands of transactions, each of which must adhere to tax regulations that vary by jurisdiction and are often nuanced. The determination of product and service tax codes, such as HSN or SAC is a major use case in Tax compliance. An accurate determination of such codes is imperative to avoid any tax penalties. This paper proposes a domain-adaptive small language model (SLM) with an encoder-decoder architecture for the enhanced prediction of product and service tax codes. In this approach, we address the problem of predicting hierarchical tax code sequences using unstructured product and services data. We employ an SLM based upon encoder-decoder architecture as this enables sequential generation of tax codes to capture the hierarchical dependencies present within the tax codes. Our experiments demonstrate that encoder-decoder SLMs can be successfully applied to the sequential prediction of
    
[^335]: 你的大语言模型真的掌握了概念吗？一个多智能体基准测试

    Is Your LLM Really Mastering the Concept? A Multi-Agent Benchmark

    [https://arxiv.org/abs/2505.17512](https://arxiv.org/abs/2505.17512)

    该论文提出CK-Arena——一个基于多智能体“谁是卧底”社交推理游戏的动态概念评估基准，通过让LLM智能体描述、区分并推断细微不同的概念词，来检验模型是真正掌握了概念还是仅依赖表面模式记忆。

    

    概念是支持人类推理与分类的基本抽象。然而，大型语言模型究竟是真正捕捉到了这种概念结构，还是主要依赖表面模式的记忆，目前仍不清楚。现有基准测试大多静态且以事实为导向，这限制了它们探测细粒度语义理解的能力，也使其容易受到数据泄露和过拟合的影响。为解决这一局限性，我们提出了CK-Arena，这是一个基于多智能体社交推理游戏（即“谁是卧底”游戏）的动态概念知识评估基准。在该设定中，基于大语言模型的智能体被分配了细微不同的概念词，必须通过描述、区分并从他人的陈述中推断概念属性来完成游戏。模型性能通过游戏层面的胜负结果和所生成描述的语义质量两方面进行评估。此外，CK-Arena利用智能体间的交互…（原文在此处截断）

    arXiv:2505.17512v3 Announce Type: replace  Abstract: Concepts serve as fundamental abstractions that support human reasoning and categorization. However, it remains unclear whether large language models truly capture such conceptual structures or primarily rely on surface-level pattern memorization. Existing benchmarks are largely static and fact oriented, which limits their ability to probe fine-grained semantic understanding and makes them vulnerable to data leakage and overfitting. To address this limitation, we introduce CK-Arena, a dynamic benchmark for conceptual knowledge evaluation based on a multi agent social deduction game, namely the Undercover game. In this setting, LLM based agents are assigned subtly different concept words and must describe, distinguish, and infer conceptual properties from others' statements. Model performance is evaluated through both game level outcomes and the semantic quality of generated descriptions. Furthermore, CK-Arena leverages the interactio
    
[^336]: 克服低资源语言生成式语言建模中的数据稀缺问题：一项系统性综述

    Overcoming Data Scarcity in Generative Language Modelling for Low-Resource Languages: A Systematic Review

    [https://arxiv.org/abs/2505.04531](https://arxiv.org/abs/2505.04531)

    本文首次对低资源语言生成式语言建模中的数据稀缺应对策略进行系统性综述，基于54项研究发现回译是最持续有效的技术方法（10项研究中8项有效，BLEU中位数提升+2.2）。

    

    随着ChatGPT和Google Gemini等服务的出现，生成式语言建模迅速兴起。尽管这些模型在生产力和交流方面展现出变革性潜力，但它们绝大多数主要服务于英语等高资源语言，这加剧了人们对自然语言处理（NLP）领域语言不平等问题的担忧。本文提出了首个专门针对低资源语言（LRL）生成式语言建模中数据稀缺应对策略的系统性综述。基于54项研究，我们对各类技术方法进行了识别、分类和评估，包括单语数据增强、回译、多语言训练和提示工程等，覆盖多种生成任务。研究结果表明，回译是最持续有效的方法，在10项研究中有8项取得了性能提升（BLEU中位数提升+2.2），而词级扰动带来的收益较小，单语……

    arXiv:2505.04531v3 Announce Type: replace-cross  Abstract: Generative language modelling has surged in popularity with the emergence of services such as ChatGPT and Google Gemini. While these models have demonstrated transformative potential in productivity and communication, they overwhelmingly cater to high-resource languages like English. This has amplified concerns over linguistic inequality in natural language processing (NLP). This paper presents the first systematic review focused specifically on strategies to address data scarcity in generative language modelling for low-resource languages (LRL). Drawing from 54 studies, we identify, categorise and evaluate technical approaches, including monolingual data augmentation, back-translation, multilingual training and prompt engineering, across generative tasks. Back-translation is the most consistently effective method, improving results in 8 of 10 studies (median +2.2 BLEU), whereas word-level perturbation yields small gains, and p
    
[^337]: PLANET：用于评估大语言模型规划能力的基准测试集合

    PLANET: A Collection of Benchmarks for Evaluating LLMs' Planning Capabilities

    [https://arxiv.org/abs/2504.14773](https://arxiv.org/abs/2504.14773)

    本文系统梳理了用于评估大语言模型规划能力的基准测试集合PLANET，将其分为五大类别，并为不同规划算法推荐最合适的基准测试，为未来基准开发提供了指导。

    

    规划是智能体和代理式人工智能的核心。规划能力（例如在预算内制定旅行行程）在科学和商业领域都蕴含着巨大潜力。此外，与临时应对的方法相比，最优规划往往需要更少的资源。迄今为止，对现有规划基准测试的全面理解仍然缺乏。缺乏这种理解，就比较不同领域规划算法的性能，或为新场景选择合适的算法而言，依然充满挑战。在本文中，我们考察了一系列规划基准测试，以识别算法开发中常用的测试平台，并指出潜在的空白。这些基准测试被分为具身环境、网页导航、调度、游戏与谜题以及日常任务自动化五大类别。我们的研究为各类算法推荐了最合适的基准测试，并为未来基准测试的开发提供了指导。

    arXiv:2504.14773v2 Announce Type: replace  Abstract: Planning is central to agents and agentic AI. The ability to plan, e.g., creating travel itineraries within a budget, holds immense potential in both scientific and commercial contexts. Moreover, optimal plans tend to require fewer resources compared to ad-hoc methods. To date, a comprehensive understanding of existing planning benchmarks appears to be lacking. Without it, comparing planning algorithms' performance across domains or selecting suitable algorithms for new scenarios remains challenging. In this paper, we examine a range of planning benchmarks to identify commonly used testbeds for algorithm development and highlight potential gaps. These benchmarks are categorized into embodied environments, web navigation, scheduling, games and puzzles, and everyday task automation. Our study recommends the most appropriate benchmarks for various algorithms and offers insights to guide future benchmark development.
    
[^338]: 用大语言模型合成公众舆论：角色创建、影响与电子民主的未来

    Synthesizing Public Opinions with LLMs: Role Creation, Impacts, and the Future to eDemocracy

    [https://arxiv.org/abs/2504.00241](https://arxiv.org/abs/2504.00241)

    该论文提出了一种基于知识注入的角色创建技术，结合RAG、HEXACO人格画像和人口统计信息动态生成提示词，显著提升了大语言模型模拟的公众舆论与现实调查数据之间的吻合度。

    

    本文研究了利用大语言模型（LLM）合成公众舆论数据，以应对传统调查方法中回复率下降和无回应偏差等挑战。我们提出了一种新颖的技术：基于知识注入的角色创建，这是一种上下文学习形式，利用检索增强生成（RAG）、基于HEXACO模型的特定人格画像以及人口统计信息，并将其应用于动态生成的提示词中。这种方法使大语言模型能够比现有的提示工程方法更准确地模拟多样化的观点。我们将所得结果与使用标准少样本提示的预训练模型进行了比较。基于合作选举研究（CES）问题的实验表明，我们的角色创建方法显著提高了大语言模型生成的观点与现实世界人类调查回复之间的一致性，提升了答案的贴合度。此外，我们还讨论了其中存在的挑战与局限。

    arXiv:2504.00241v2 Announce Type: replace-cross  Abstract: This paper investigates the use of Large Language Models (LLMs) to synthesize public opinion data, addressing challenges in traditional survey methods like declining response rates and non-response bias. We introduce a novel technique: role creation based on knowledge injection, a form of in-context learning that leverages RAG and specified personality profiles from the HEXACO model and demographic information, and uses that for dynamically generated prompts. This method allows LLMs to simulate diverse opinions more accurately than existing prompt engineering approaches. We compare our results with pre-trained models with standard few-shot prompts. Experiments using questions from the Cooperative Election Study (CES) demonstrate that our role-creation approach significantly improves the alignment of LLM-generated opinions with real-world human survey responses, increasing answer adherence. In addition, we discuss challenges, li
    
[^339]: LLM4SR：大语言模型在科学研究中的应用综述

    LLM4SR: A Survey on Large Language Models for Scientific Research

    [https://arxiv.org/abs/2501.04306](https://arxiv.org/abs/2501.04306)

    该论文首次系统综述了大语言模型在科学研究全流程（假设发现、实验规划与实施、科学写作和同行评审）中的应用方法与评估基准，并指出了当前挑战与未来研究方向。

    

    近年来，大语言模型（LLMs）的快速发展已经改变了科学研究的格局，在研究周期的各个阶段提供了前所未有的支持。本文首次提出系统性综述，专门探讨大语言模型如何革新科学研究过程。我们分析了大语言模型在研究四个关键阶段中所发挥的独特作用：假设发现、实验规划与实施、科学写作以及同行评审。本综述全面展示了针对具体任务的方法论和评估基准。通过识别当前挑战并提出未来研究方向，本综述不仅凸显了大语言模型的变革潜力，还旨在启发和指导研究人员与从业者利用大语言模型推进科学探究。

    arXiv:2501.04306v2 Announce Type: replace  Abstract: In recent years, the rapid advancement of Large Language Models (LLMs) has transformed the landscape of scientific research, offering unprecedented support across various stages of the research cycle. This paper presents the first systematic survey dedicated to exploring how LLMs are revolutionizing the scientific research process. We analyze the unique roles LLMs play across four critical stages of research: hypothesis discovery, experiment planning and implementation, scientific writing, and peer reviewing. Our review comprehensively showcases the task-specific methodologies and evaluation benchmarks. By identifying current challenges and proposing future research directions, this survey not only highlights the transformative potential of LLMs, but also aims to inspire and guide researchers and practitioners in leveraging LLMs to advance scientific inquiry. Resources are available at the following repository: https://github.com/du-
    

