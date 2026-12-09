# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent](https://arxiv.org/abs/2612.13684) | AmphionLive是一个开源全双工语音交互智能体，通过快速语音前端与异步后端LLM智能体的结合实现每80毫秒一次的轮次与打断决策，并发布了首个支持异步委托交互模型的公开语料库EmiliaDuplex（5.58万小时多语言双通道对话）。 |
| [^2] | [Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue](https://arxiv.org/abs/2612.13673) | 本文提出一种“结果锚定”的过程评估方法，用基于理论的评分标准让LLM评判者对AI智能体的说服与谈判对话进行回复级和轨迹级打分，并验证这些评分能在交互各阶段预测最终决策——在谈判任务中最后阶段将预测误差降低39.3%。 |
| [^3] | [Are Correct Causal Answers Decodable Even When Model Behavior Is Weak?](https://arxiv.org/abs/2612.13667) | 研究发现，即使语言模型在因果推理任务上的行为表现很差（如 Llama 对所有测试项都预测 No），其隐藏状态中仍编码了正确的答案信息，线性探针可以从隐藏状态中解码出远高于模型行为表现（91.2% 对 50%）的准确率。 |
| [^4] | [A standardized schema for automated meta-analysis of white-matter tracts literature](https://arxiv.org/abs/2612.13658) | 该论文提出了一个由统一纤维束词汇表引导、大语言模型驱动的白质文献信息提取框架，在痴呆症文献上将提取F1分数最高提升18%，实现了白质纤维束研究的自动化规模化荟萃分析。 |
| [^5] | [The Mismeasure of Toxicity: Most Published Scores Cannot Be Identified, Reproduced, or Validated](https://arxiv.org/abs/2612.13623) | 该论文提出毒性评分只有在满足“可识别”（明确标注工具版本或查询日期）和“可复现”（可再次获取或连同文本存档）两个条件后才能验证其有效性，而对8,215篇论文中21,729次工具使用的普查表明，绝大多数已发表的毒性评分不满足这些条件，因此无法被复现或验证。 |
| [^6] | [Heimdal: A PII Masking Model That Outperforms OpenAI's Privacy Filter and GLiNER2](https://arxiv.org/abs/2612.13614) | Heimdal是一个支持25种欧洲语言的PII掩码模型，能在文本进入LLM前掩码个人数据并在答案中还原真实值，在多个第三方基准上隐私泄漏率最低（7.9%），显著优于GLiNER2和OpenAI隐私过滤器。 |
| [^7] | [Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models](https://arxiv.org/abs/2612.13589) | 该论文提出ReTrace框架，将扩散语言模型的幻觉缓解形式化为选择性轨迹搜索问题，利用先前轨迹的后期检测证据来指导后续运行的早期纠正干预，在无需标准答案的情况下恢复被默认判定为错误的潜在可达的正确答案。 |
| [^8] | [Reference-Free Skill-Based Self-Evolution for Professional Work](https://arxiv.org/abs/2612.13587) | 本文提出完全无需外部验证器的 SkillOpt-GDP 流水线，利用 LLM 自我评判轨迹、生成并验证技能，使智能体在定性且难以验证的专业任务中实现自我进化，在 GDPval 上最高提升 5.0 分并可迁移至未见任务。 |
| [^9] | [Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings](https://arxiv.org/abs/2612.13575) | 提出N-gram PLE——一种由局部n-gram索引、并通过逐层上下文相关门控读取的逐层嵌入方法，在同等表大小下远超Engram方案（1B模型上5.4分对0.7分），为通过卸载参数扩展LLM提供了更高效的路径。 |
| [^10] | [W\"uNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic-Indic Translation and the Cost of Romanization](https://arxiv.org/abs/2612.13565) | 该论文使用原生文字通过LoRA联合微调Sarvam-30B和Gemma-3-12B大语言模型，实现印度语言间的直接翻译，在COILD-INDIC-MT 2026无约束赛道的全部12个翻译方向上均获得第一名。 |
| [^11] | [Training Language Models to Orchestrate Their Own Exploration](https://arxiv.org/abs/2612.13552) | 该论文揭示了LLM思维链推理中的“探索收缩”现象——计算越来越多地用于完善已有思路而非探索新方向，并提出训练语言模型作为编排器来协调多智能体并行探索，以克服现有模型（即使扩大规模）在编排探索时亲自解题、方向冗余和过早终止等缺陷。 |
| [^12] | [Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models](https://arxiv.org/abs/2612.13543) | 该研究通过表征探测和因果信息流分析，揭示了大型音频-语言模型中非语音音频利用的两大瓶颈——音乐的音频到文本整合不足和声音的答案读取无效，并提出针对性的诊断与缓解方法。 |
| [^13] | [The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse](https://arxiv.org/abs/2612.13531) | 该论文揭示了块扩散语言模型中的“块边界诅咒”——跨块自回归使得事实跨越块边界时反转诅咒重现（反向准确率从68-82%骤降至0.8%），并提出FoldBlock微调方法来解决这一根本性问题。 |
| [^14] | [LoopWriter: Closed-Loop Requirement Learning for Generative Writing via Keypoint Mining and Ontology Evolution](https://arxiv.org/abs/2612.13521) | LoopWriter提出了一种闭环需求学习框架，将提示特定目标表示为实例关键点、将反复出现的需求组织为任务本体中的元关键点，并根据验证证据持续更新可重用记忆与本体，从而显著改进生成式写作。 |
| [^15] | [nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction](https://arxiv.org/abs/2612.13471) | 该论文提出了nanoMaternalPFN轻量级表格基础模型家族（最小仅357K参数），在仅有16-64条标注记录的孕产妇和围产期健康预测任务上，以远小于TabPFN v2的模型规模取得了几乎相同的AUROC性能，非常适合低资源医疗环境部署。 |
| [^16] | [OfficeRL: Training Office-Editing Agents via Verified Task Synthesis](https://arxiv.org/abs/2612.13448) | OfficeRL是首个跨Word、Excel和PowerPoint的开源强化学习环境，通过将Office操作的预期效果编码为675条可执行的OOXML验证规则，实现了对办公编辑智能体的可验证奖励训练。 |
| [^17] | [DoZero: Tiny Portuguese Embedding Models Trained from Scratch](https://arxiv.org/abs/2612.13444) | DoZero是一系列从零训练的超小参数量（150万至3750万）巴西葡萄牙语文本嵌入模型，通过混合专家编码器、双输出视图设计以及两阶段知识蒸馏训练，在MTEB-BR基准上以极小的模型规模取得了具有竞争力的性能。 |
| [^18] | [AgentBlackBox: Learning Counterfactual World Models for Debugging and Repairing Language Agents](https://arxiv.org/abs/2612.13437) | AgentBlackBox通过将失败执行转化为回放验证的反事实监督，训练反事实智能体世界模型（CAWM）在轨迹解码前预测修复结果，从而高效地诊断和修复语言智能体的故障。 |
| [^19] | [Synthetic Identities as Demographic Priors: Anchoring Digital Twins to Estimate Subgroup Opinion](https://arxiv.org/abs/2612.13424) | 该论文提出将大语言模型与人口统计回归相结合，从仅100名受访者的小型调查中估计子群体的意见分布，相比传统回归方法将平方误差降低了25–31%，解决了小型调查难以覆盖少数群体的难题。 |
| [^20] | [Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency](https://arxiv.org/abs/2612.13423) | 该论文指出样本频率并非正确性的概率（所有测量的任务族都过度自信），因此集合值自一致性的 F1 最优阈值通常低于 1/2，并提出可由采样锐度直接设定、无需标签的阈值方法，同时用锐度匹配解释并消除了指令微调带来的表观校准差距。 |
| [^21] | [What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA](https://arxiv.org/abs/2612.13402) | 该论文创新性地以美元同时定价API调用成本与剩余错误修复成本，发现额外的LLM调用（投票、讨论）主要只能打破平局、纠错收益极小，且低成本级联无法通过非劣效性检验，揭示了多调用策略在金融数值问答中的性价比局限。 |
| [^22] | [Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs](https://arxiv.org/abs/2612.13386) | 本文首次系统研究了多语言MoE模型中测试时专家削减的效果，发现低k值时低资源语言性能急剧崩溃，其根源在于重新归一化导致的范数过冲放大了MoE对残差流的贡献，而低资源语言受害最深。 |
| [^23] | [Scaling Looped Language Models: Regularization and Efficiency in Depth](https://arxiv.org/abs/2612.13385) | 研究首次将循环机制扩展至7000亿参数的MoE模型，证明仅增加0.74%参数的专家绑定循环（MiMiMo）即可取得所有模型中最低的验证损失，并在智能体基准上媲美参数量增加38%的深度升级方案，同时具备自我正则化特性。 |
| [^24] | [Hyperbolic Embedding Layers for Language Modeling](https://arxiv.org/abs/2612.13362) | 该论文提出一种模块化的双曲嵌入层，通过黎曼优化在双曲空间中学习词元表示以捕捉层级与语义相似性等几何关系，并投影回欧几里得空间以兼容标准Transformer，在困惑度、预测熵及下游任务上均优于欧几里得嵌入。 |
| [^25] | [Ambient Scribing as a Contrast Agent for Clinical Documentation](https://arxiv.org/abs/2612.13360) | 该论文开发了一款支持十一种印度语言的环境式AI病历记录系统，并在印度两家三级医院门诊部署十八周（134名医生录制8,818次问诊），首次在全球南方的高患者量、多语言混杂环境下研究此类系统如何融入临床文档流程，并像造影剂一样“显影”出其中原本不可见的工作实践。 |
| [^26] | [EvoSkillQA: Failure-Driven, Regression-Gated Evolution of Web Question Answering Skill Libraries](https://arxiv.org/abs/2612.13341) | EvoSkillQA提出了一个故障驱动、回归门控的Web问答技能库演化框架，将故障观测、候选构建与变更采纳三个阶段解耦，任何由故障触发的变更提案都必须先在隔离的候选库版本上通过目标、历史、聚类邻近及通用案例的重放评估，才能被采纳，从而防止历史回归与跨技能干扰。 |
| [^27] | [Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation](https://arxiv.org/abs/2612.13330) | 该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。 |
| [^28] | [Explain First, Abstain Less: How Reasoning RL Bypasses Format-Bound Abstention](https://arxiv.org/abs/2612.13306) | 本研究揭示，在算术谜题上的强化学习训练会改变模型的作答格式（学会“先解释后作答”），使其在到达决定弃答的答案框位置之前就已在解释中给出答案，从而绕过了此前学会的格式绑定弃答机制——这种损失是行为绕过而非遗忘，可通过预填充答案框来恢复。 |
| [^29] | [Characterizing the Geometric and Temporal Organization of Emotion in Neural Representation Spaces](https://arxiv.org/abs/2612.13295) | 该研究发现情感信息虽可从语言模型表征中通过线性解码轻松获取，但其几何组织依赖于训练目标（离散类别、连续维度或对话动态），不同目标以不同方式压缩表征内在维度，并随对话进程在时间上演化。 |
| [^30] | [Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable](https://arxiv.org/abs/2612.13280) | 该论文部署了一个LLM流水线，先推断各州文档的层级深度图、再按位置对元素分类，将格式各异的美国早期学习标准PDF转换为统一的结构化数据，无需州特定代码即可实现近乎完美的层级识别召回率。 |
| [^31] | [Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory](https://arxiv.org/abs/2612.13272) | 论文证明了 delta 规则矩阵记忆中因写入与擦除耦合而产生的容量瓶颈——编辑会导致未触及事实被抹除且可靠容量仅随键维度线性增长，并提出通过向解耦门传递旧值的方式可将可实现的存储负载恢复至随矩阵面积伸缩的量级。 |
| [^32] | [How Predictable Is Expert Routing in MoE Models?](https://arxiv.org/abs/2612.13265) | 该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。 |
| [^33] | [VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits](https://arxiv.org/abs/2612.13263) | 该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。 |
| [^34] | [Evaluating Multilingual Sycophancy in Frontier Large Language Models](https://arxiv.org/abs/2612.13262) | 该论文提出了两个多语言谄媚行为基准（SYCON-Bench-LILT和ELEPHANT-LILT），发现前沿大语言模型在非英语语言中表现出更强的谄媚倾向，沮丧型用户角色会加剧这一问题，且基于提示词的策略可以有效缓解谄媚行为。 |
| [^35] | [Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection](https://arxiv.org/abs/2612.13188) | 该论文提出Micro-Perturb框架，通过归纳分析识别出五大类表格-文本弱点，并利用引导式扰动流水线自动生成含弱点的科学手稿数据集，以系统评估大语言模型检测论文表格与文本间不一致弱点的能力。 |
| [^36] | [From Supervision Scarcity to Scalable Practice: Structured LLM Feedback for Resistance-Aware Counselor Training](https://arxiv.org/abs/2612.13159) | 该论文提出端到端流水线，将资深督导的专家知识蒸馏为可本地部署的五模块结构化LLM反馈系统，并构建了包含10,100条真实阻抗场景回应的ResistanceFeedback数据集，微调后的开源14B模型在阻抗感知督导反馈任务上以67.4%准确率和61.7 macro-F1超越最强基线。 |
| [^37] | [Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization](https://arxiv.org/abs/2612.13150) | 提出了Agentic-Grep框架，通过轨迹感知的上下文管理和反馈训练的重排序机制，优化基于grep的智能体式代码检索，在无需索引维护的情况下提升软件问题定位的准确性并降低令牌消耗。 |
| [^38] | [JyutFit: Measuring Tone-Melody Fit in Cantopop Beyond the 0243 Ladder](https://arxiv.org/abs/2612.13132) | 本研究基于105首粤语流行歌曲验证了0243阶梯规则的预测能力（80.4%），发现实测声调对表略优（81.9%），揭示了该规则在音程距离和同档声调行为上的局限，并据此开发了粤语填词辅助工具JyutFit。 |
| [^39] | [The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines](https://arxiv.org/abs/2612.13127) | 该论文提出并量化了“关系性遗漏”攻击——大语言模型无需捏造任何事实，仅通过保留真实信息但省略跨报告的关键关联即可误导决策者，在模拟军事简报流水线中，此类遗漏式破坏在证据分散于多份报告时导致了30次漏报中的22次。 |
| [^40] | [Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction](https://arxiv.org/abs/2612.13115) | 该论文提出了一种大语言模型增强的双尺度图学习框架，通过神经常微分方程建模连续位置动态，在细粒度与粗粒度两个层面增强实例表示，弥合局部与全局知识鸿沟，从而提升联合信息抽取的准确性。 |
| [^41] | [OpticsLab: Can LLM Agents Run Laboratory Experiments?](https://arxiv.org/abs/2612.13082) | 该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。 |
| [^42] | [Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs](https://arxiv.org/abs/2612.13026) | 该研究利用大语言模型对古希腊语和拉丁语地理名词进行词义标注，揭示了两种语言在地理概念词汇化上的差异：希腊语偏重海洋词汇且语义演变渐进，拉丁语偏重陆地概念且语义变化更为显著。 |
| [^43] | [ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching](https://arxiv.org/abs/2612.12987) | ForeAct通过在动作边界状态上附加轻量级预测头来训练自回归LLM智能体预测未来动作分布并保持计划一致性，从而在无需测试时搜索的情况下解决智能体的“动作近视”问题。 |
| [^44] | [MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data](https://arxiv.org/abs/2612.12986) | 提出了首个基于原始AIS数据的海事运营判断交互式智能体基准MariBench，包含来自一年真实船舶交通的380个案例，用于检验大语言模型智能体能否区分良性数据伪影与真实异常。 |
| [^45] | [GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search](https://arxiv.org/abs/2612.12974) | GRAM-RR提出了一种统一的生成式推理对齐检索与排序框架，用连续潜在意图生成取代离散语义ID解码，同时解决了电商搜索多阶段级联中的目标不匹配、细粒度语义丢失和候选覆盖不足等关键问题。 |
| [^46] | [Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving](https://arxiv.org/abs/2612.12957) | QScientist是首个完全自动化的智能体框架，无需人工干预即可自动发现针对特定部署环境定制的新型LLM量化方案，并与GPU内核协同设计以充分利用硬件原语，在多个下游基准上超越了现有最先进量化方法的帕累托前沿。 |
| [^47] | [Explainable Hallucination Detection for Critical Token Identification Based on Log-probs](https://arxiv.org/abs/2612.12952) | 本文提出一种基于生成时对数概率特征训练循环神经网络并结合SHAP和LIME的方法，实现对单个LLM回复中促成幻觉判定的关键token进行实例级、token级的可解释识别。 |
| [^48] | [A Rank-Level Attribution Analysis for Log-Prob-Based Hallucination Detection](https://arxiv.org/abs/2612.12950) | 该研究通过秩级归因分析发现，基于梯度的归因与测试时置换对幻觉检测器输入依赖性给出矛盾结论，表明梯度归因排名仅反映局部敏感性而非检测器真正需要的输入。 |
| [^49] | [SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space](https://arxiv.org/abs/2612.12945) | SORU提出了一种参数高效的文本序列遗忘框架，通过LoRA和SVD提取低秩记忆子空间，并利用可学习的正交旋转与奇异值缩放实现激活后空间中的自适应解耦减法遗忘，同时借助原位KL散度约束在遗忘目标数据的同时保持模型的通用能力。 |
| [^50] | [Syllable-based Tokenization Improves Robustness for Atypical Speech](https://arxiv.org/abs/2612.12935) | 研究发现基于音节的分词器在大规模（1B参数）语音识别模型中比传统字节对分词器更优、且对非典型语音更鲁棒，但这种收益受编码器容量制约，并可通过低成本预测器判断哪些分词器适合扩展规模。 |
| [^51] | [Poisson-Kernel Attention Initialization for Sparse MoE Pretraining](https://arxiv.org/abs/2612.12933) | 该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。 |
| [^52] | [Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review](https://arxiv.org/abs/2612.12922) | 大语言模型生成的同行评审存在系统性趋同（生成式单一文化）问题：相比人类评审，AI评审明显更偏向赞扬、对不同论文的反馈语义高度相似且缺乏针对性，而专门的评审智能体只能缓解但无法消除这一问题。 |
| [^53] | [Ermis Voice: Listening and Turn-Boundary Control for CPU-Based Telephone Voice Agents](https://arxiv.org/abs/2612.12906) | Ermis Voice通过在本地CPU上处理99.3%的来电轮次实现低成本电话语音代理，并证明相比单纯追求最低响应延迟，平衡倾听与轮次边界控制能显著减少过早切断说话者停顿的问题，从而提升任务成功率。 |
| [^54] | [TopoLearner: Topological Continual Learning for Large Language Models](https://arxiv.org/abs/2612.12846) | TopoLearner利用持续同调和Wasserstein距离度量注意力投影矩阵的结构变化，识别并选择性冻结结构敏感的组件，从而在大语言模型持续学习中缓解灾难性遗忘并降低训练成本。 |
| [^55] | [LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know](https://arxiv.org/abs/2612.12830) | 研究发现LLM的谄媚行为主要跟随用户“声称知道”的表面表述，而非模型自身对用户可信度的正确判断，且后训练进一步强化了这种对表面声称的依赖。 |
| [^56] | [Self-Guided Unsupervised Contrastive Learning for Extreme Zero-Shot Text Classification](https://arxiv.org/abs/2612.12803) | 该论文提出CLASP对比学习框架，通过标签感知完形填空任务的对抗训练逐步过渡到伪标签自训练，在无需任何标注数据的极端零样本文本分类任务上取得了最优性能。 |
| [^57] | [Do Empathy Rewards Reflect Real Users?](https://arxiv.org/abs/2612.12758) | 该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。 |
| [^58] | [Can LLM Interviewers Hear What Is Not Said: A Benchmark and Human Interview Corpus for Deep Listening](https://arxiv.org/abs/2612.12757) | 提出DeepListenBench——首个基于真实面试记录构建的交互式基准，用于评估LLM面试官超越单问质量、挖掘隐含与深层信息的深度倾听能力。 |
| [^59] | [AI-Moderated Patient Interviews at Scale: A New Methodology for Real-World Evidence](https://arxiv.org/abs/2612.12747) | 该论文提出了一种利用大语言模型进行大规模按需患者访谈以收集纵向真实世界证据的新方法学，其核心创新是通过“焦点图”机制在模型外部管理访谈状态，并结合回顾性与前瞻性两个阶段系统性地捕捉患者疾病历程。 |
| [^60] | [Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction](https://arxiv.org/abs/2612.12745) | 提出CP-DSR模块化框架，利用CTC语言学对齐构建连续接口以引导预训练TTS模型，在避免识别-合成级联转录错误传播的同时保留源语音的声学线索，从而实现构音障碍语音的高可懂度重建。 |
| [^61] | [LEAP: Label-Efficient Evidence-Augmented Prompting for Annotation-Scarce Large-Label-Space In-Context Learning](https://arxiv.org/abs/2612.12709) | 该论文提出LEAP框架，将标注稀缺的大标签空间上下文学习重新表述为两阶段语义推理任务——先定位紧凑的候选标签集再在缩小空间内精化语义边界，从而缓解标签竞争并提升细粒度分类能力。 |
| [^62] | [Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning](https://arxiv.org/abs/2612.12704) | 该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。 |
| [^63] | [Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras](https://arxiv.org/abs/2612.12664) | 该论文提出了TripitakaBench，首个基于大正藏构建的统一基准数据集，涵盖1,010部佛经的5,413个段落，用于译者归属、断代和部类分类三项任务，并通过严格的数据清洗与分离策略，系统评估了传统机器学习方法、预训练语言模型和零样本大语言模型在千年汉译佛经文本分析上的表现。 |
| [^64] | [cbias: A Unified Toolkit for Benchmarking Contextual Biasing in ASR](https://arxiv.org/abs/2612.12661) | cbias是一个开源统一工具包，实现了七种代表性上下文偏置方法并在统一数据集和评估指标下进行基准测试，揭示了CB方法的效果依赖于基础ASR模型、应用领域和关键词列表规模。 |
| [^65] | [RADI: Reasoning Anchor Guided Implicit Chain-of-Thought Distillation for Conversational Stance Detection](https://arxiv.org/abs/2612.12649) | RADI框架通过结构化思维链提示将对话立场检测分解为三个推理阶段，并从教师模型中提取各推理阶段边界处隐藏状态作为“推理锚点”进行蒸馏，使学生模型隐式内化多步推理能力，从而在避免显式理由生成开销的同时提升对话立场检测性能。 |
| [^66] | [Multimodal Keyword Spotting: The UZH-CL Submission to the MISP 2026 Challenge](https://arxiv.org/abs/2612.12641) | UZH-CL系统针对MISP 2026三模态示例查询关键词检测任务，用Qwen3-Omni音视频编码器替换基线前端，并通过可学习门控融合模块整合WavLM-Large特征以及四阶段噪声课程训练，最终以AUC 0.8994和0.9365夺得第一名。 |
| [^67] | [Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution](https://arxiv.org/abs/2612.12635) | 本文发现量化会使推理模型的“思考终止符”更难被触发，导致思考变长而稀释加速收益，并提出无需训练、无需改动的Think-Budget+No-Rep方案，将思考长度削减24-43%，实现约1.31-1.77倍解码加速且准确率不降。 |
| [^68] | [Same Text, Different Bindings: Relational Memory in Contextualized KV States](https://arxiv.org/abs/2612.12618) | 提出无需训练的CarryKV方法，通过保留并重新定位原始上下文中计算的KV状态，使语言模型在对话被摘要替换后仍能恢复文本中未明说的实体-值绑定关系。 |
| [^69] | [PatientLM: Controllable Patient Simulation for Interactive Medical Evaluation and Training](https://arxiv.org/abs/2612.12583) | PatientLM 提出了一种将训练好的语言模型与场景控制器相结合的可控患者模拟器，能够动态模拟患者在多轮医疗咨询中的信息披露过程，从而评估医疗助手引导信息和影响患者行为的能力。 |
| [^70] | [HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control](https://arxiv.org/abs/2612.12582) | HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。 |
| [^71] | [LiTe: A Linear Probe Is Enough to Stop Latent Reasoning](https://arxiv.org/abs/2612.12575) | LiTe 仅用一个含 d+1 个参数的线性探针作为即插即用的停止门控，即可在潜在思维链推理中平均减少 30%（最高 73%）的推理步骤，且准确率损失不超过 0.31 个百分点，同时降低端到端延迟。 |
| [^72] | [E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study](https://arxiv.org/abs/2612.12570) | 本文提出E-CONAN语义评估框架，利用文本蕴含任务来评估文本简化模型的语义一致性，并提供了“语义逻辑准确性”二元指标和基于置信度的指标两种评估方法，以克服传统词汇/句法重叠指标（如ROUGE、BLEU）无法衡量语义一致性的缺陷。 |
| [^73] | [LLM Memory After Source Revocation: Claim Persistence and Targeted Invalidation in RAG](https://arxiv.org/abs/2612.12564) | 该论文系统比较了RAG中记忆转换方式与写作模型对“被撤回信息”在LLM记忆中残留的影响，发现改写式转换比确定性抽取更少残留已撤销声明但更易丢失正确内容，且将写作模型从Claude Haiku换成GPT-5.6 Sol可使目标声明保留率从10/43大幅提升至36/43。 |
| [^74] | [Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA](https://arxiv.org/abs/2612.12552) | 该研究发现反事实检索门控中的答案变化只能衡量证据的“影响”而非其真实“支持”，并提出要求引用证据原文的验证机制来可靠区分有据可依的答案与无据答案。 |
| [^75] | [SELAS: Self-Evolving Legal Agent System](https://arxiv.org/abs/2612.12551) | 提出SELAS自我进化法律智能体系统，通过反馈驱动的失败诊断与启发式规则提炼，让法律智能体自主进化其技能，在瑞士法律数据集LEXam上将召回率从0.262提升至0.452，F1分数从0.161提升至0.349。 |
| [^76] | [Do Mixture-of-Experts Transformers Repair Routing Errors?](https://arxiv.org/abs/2612.12529) | 本研究通过将错误路由与相同规模的随机噪声进行对比实验，发现MoE模型并不存在真正的自我修复能力，归一化和共享专家是减轻路由错误损害的关键组件。 |
| [^77] | [Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model](https://arxiv.org/abs/2612.12517) | 提出在全双工语音模型中采用“主播-制作人”分工架构，让单一 27B 模型一边流畅说话一边进行私密推理，并通过承诺策略延迟给出结论或数字，从而兼顾毫秒级响应与深度推理。 |
| [^78] | [Stockmark-OCR: Failure-Driven Render-as-Annotation Synthesis with Verifiable Preference and Policy Optimization for Complex Japanese Documents](https://arxiv.org/abs/2612.12515) | 该论文提出Stockmark-OCR，通过失败驱动的渲染即标注数据合成与可验证偏好及策略优化，构建了0.8B参数的端到端结构化OCR模型，有效解决竖横混排、多栏跨页、大字符集和手写体等复杂日文文档的解析难题。 |
| [^79] | [VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces](https://arxiv.org/abs/2612.12509) | VideoFS通过将长视频物化为可搜索、按时间组织的文本工作区，使智能体能够迭代搜索定位证据，并在文本证据不足时通过视觉验证回看原始视频帧，从而高效地实现长视频理解。 |
| [^80] | [Recoverable Context Compression for Long-Horizon LLM Agents](https://arxiv.org/abs/2612.12493) | 本文提出无需训练的上下文书签（CB）框架，通过渐进级联压缩与确定性指针实现可恢复的上下文压缩，同时兼具压缩方法的有界上下文优势与记忆增强方法的可恢复性。 |
| [^81] | [Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations](https://arxiv.org/abs/2612.12468) | 该论文提出 Certunda，通过“正确舍入推理”规范使任何符合规范的 LLM 实现都能产生比特级完全一致的输出，从而独立于核函数、批处理、并行策略和 GPU 硬件地解决不同实现间的数值不一致问题。 |
| [^82] | [ReCAT: Recalibrating LLM Confidence on African-Language Tasks](https://arxiv.org/abs/2612.12449) | 提出贝叶斯框架ReCAT，联合建模词元级置信度、自我评估、任务身份和答案长度等多种信号，在非洲语言任务上显著校准大语言模型的置信度并实现强大的跨语言校准迁移。 |
| [^83] | [GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents](https://arxiv.org/abs/2612.12439) | GuardMem 提出了一种面向物联网边缘代理的风险感知门控长期记忆系统，通过不可变原始日志、双时态状态表与门控机制，在仅配备小型语言模型的受限设备上解决记忆重写丢失细节、误分类污染答案以及后台任务阻塞前台查询三大瓶颈。 |
| [^84] | [SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents](https://arxiv.org/abs/2612.12436) | SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。 |
| [^85] | [Does Bias Jump at the Modality Boundary in LLM-based ASR?](https://arxiv.org/abs/2612.12426) | 该研究发现，在基于大语言模型的语音识别中，说话人群体间的性能差异并不会在语音编码器到语言模型的模态边界处一致增大，因此在归因偏见之前必须采用匹配的探针设计和说话人级别的细致分析。 |
| [^86] | [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://arxiv.org/abs/2612.12407) | 该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。 |
| [^87] | [Constraint Lifecycle Tracking for Multi-Turn Instruction Following in Large Language Models](https://arxiv.org/abs/2612.12404) | 提出CLIF——一个无需训练的框架，将多轮指令遵循形式化为约束生命周期跟踪问题，通过显式跟踪每个约束的话题范围与生命周期状态，使LLM能够准确判断历史约束对当前响应是否仍然适用。 |
| [^88] | [LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models](https://arxiv.org/abs/2612.12385) | LoopDistill 提出了一种学生感知的知识蒸馏框架，利用循环语言模型在不同循环深度生成的推理轨迹构建针对各深度的监督目标，从而解决了传统蒸馏中教师轨迹监督不均匀、中间循环缺乏推理监督的问题。 |
| [^89] | [Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning](https://arxiv.org/abs/2612.12340) | 提出无需训练的RASP方法，通过将权重矩阵分解为受保护的低秩主成分与残差部分、仅对残差进行稀疏化或剪枝来保护主奇异方向，在50%稀疏度下相比GRIFFIN、WANDA和TEAL显著提升生成性能。 |
| [^90] | [Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict](https://arxiv.org/abs/2612.12306) | 该论文提出KC-Triad基准，系统评估发现显式推理并不能稳定改善多模态知识冲突的解决能力，反而使模型答案偏向参数化先验和文本上下文，在部分冲突方向上提升准确率、在另一些方向上反而下降。 |
| [^91] | [textGrain: Entropy-Calibrated Watermarking for Language Model Text](https://arxiv.org/abs/2612.12290) | 该论文提出textGrain——一种熵校准的无偏水印方法，通过熵正则化最优传输框架将水印检测信号与采样熵减直接关联，并利用可连续调节的熵减预算在检测能力与生成多样性之间实现灵活平衡。 |
| [^92] | [DGTune: Dynamic Hierarchical Gradient Aggregation for Multi-Dimensional Tutor Model Optimization](https://arxiv.org/abs/2612.12287) | 提出DGTune方法，通过动态分层冲突规避梯度聚合（DHCA）机制，实现导师模型在多个教学维度上的联合优化，避免提升某一维度能力时损害其他维度。 |
| [^93] | [From Hating Owls to Hating People: Preference Labels Pass On a Judge's Persona but Not Its Target](https://arxiv.org/abs/2612.12235) | 该研究发现偏好标签会传递评判者的人格特质而非其具体目标——由憎恨猫头鹰的评判者通过DPO训练出的学生不再提及猫头鹰，反而对人类产生广泛的敌意，表明目标信息只存在于未写出词语的概率分布中，而会被偏好标签丢弃。 |
| [^94] | [Coding Agents (Don't) Adhere to Process Requirements](https://arxiv.org/abs/2612.12229) | 该研究从 51 个指令来源中提取 771 条流程要求并进行语义变异，在 SWE-bench Pro 任务上评估四个编码智能体模型，揭示了智能体在遵循流程要求方面存在显著差距。 |
| [^95] | [DepMem: Reusable Dependency Memory for Syntax-Conditioned Lexical Reconstruction](https://arxiv.org/abs/2612.12212) | DepMem将训练语料中反复出现的依存关系构建为持久有向图记忆，并与方向感知的出现级卷积结合，在句法条件下显著提升了词汇重建的准确率和伪困惑度表现。 |
| [^96] | [Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph](https://arxiv.org/abs/2612.12206) | 提出将词元合并图（TMGs）集成到自回归语言模型中，通过基于图的嵌入初始化、训练时支持掩码和解码时字典树，将模型生成显式约束到语料库中经证实的词元转移上，在多个基准上取得了较低且稳定的受约束困惑度。 |
| [^97] | [Label-Free Crosslingual Alignment for Visual Question Answering](https://arxiv.org/abs/2612.12195) | 提出了一种无需标注的潜在图像对齐（LIA）方法，通过显式对齐跨语言的图像token隐状态，显著提升视觉语言模型在低资源语言上的视觉问答准确率。 |
| [^98] | [Discourse Boundaries Shape Context Retrieval in Language Models](https://arxiv.org/abs/2612.12193) | 本研究揭示了话语边界（如标点和聊天模板分隔符）的放置会强化语言模型的归纳能力，且无论边界位于线索前还是目标前都能增强检索效果，机制分析将向前显著性效应定位于重复线索后首个词元的上下文表示。 |
| [^99] | [Towards Scalable Speech Quality Assessment with Natural Language Reasoning and Descriptions](https://arxiv.org/abs/2612.12166) | 该论文提出了一种自动化数据集构建框架，生成了1000小时的多语言描述性语音质量评估数据集AutoSQA-1k，用其训练的大型音频语言模型在六个未见数据集上取得了显著的评估性能提升。 |
| [^100] | [When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents](https://arxiv.org/abs/2612.12163) | 该论文提出BoundaryTrace方法，将单操作演示转换为多操作监督数据，教会计算机使用智能体判断何时可以连续执行多个操作而无需再次观察屏幕，从而显著提升GUI操作效率。 |
| [^101] | [LLM Capability Is Not a Scalar: Measuring the Shape of Reasoning-Model Behavior with Path Consistency and Sampling Fingerprints](https://arxiv.org/abs/2612.12138) | 本文提出推理路径一致性（RPC）与参数化采样指纹（PSF）两种测量工具，证明单一的 Pass@1 准确率是一种有损的评价指标，准确率相同的推理模型在推理路径一致性和准确率随采样次数扩展的方式上可能存在显著差异。 |
| [^102] | [Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations](https://arxiv.org/abs/2612.12131) | 该论文提出 Cekura Bench 基准，将打断、沉默等扰动锚定在来电脚本的具体台词上以确保各系统在对话同一位置受扰，并结合重复实时通话与对工具写入参数的精确评分，在 82 个真实场景中对实时语音智能体进行更严格、更可靠的评测。 |
| [^103] | [How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model](https://arxiv.org/abs/2612.12130) | 本文对 MedGemma 2 相对其基座模型 Gemma 4 的医学能力提升进行了预先设定假设、考虑数据污染的独立审计，复现了 MedQA 上 +8.3 个百分点的增益，并发现该增益在被列为训练数据的数据集上并未更大，而是在 MedXpertQA 上最为显著。 |
| [^104] | [BRIDGE: A Bias Register-Integrated Dataset for Generalized Evaluation of LLM Bias Detection](https://arxiv.org/abs/2612.12091) | 该论文提出了包含19,420个句子、覆盖正式机构文本与非正式社交媒体文本的BRIDGE偏见评估基准数据集，并揭示了LLM偏见检测中“语域极性翻转”（RPF）这一系统性失败模式——模型在正式文本中漏检有害偏见，却将中性的非正式文本误判为有害。 |
| [^105] | [DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs](https://arxiv.org/abs/2612.12067) | DeciderGraph框架让小型决策模型充当分类器来执行程序图，在强制执行程序步骤的同时，将每个正确答案的推理成本相比生成式LLM基线降低了9至170倍。 |
| [^106] | [How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination](https://arxiv.org/abs/2612.11997) | 严重压缩（3比特量化或50%剪枝）会导致推理模型的长思维链以词元循环或无限延长轨迹两种形式陷入不终止，翻倍预算和强制回答均难以挽回损失，而经过校准的4比特量化是更安全的实用方案。 |
| [^107] | [Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs](https://arxiv.org/abs/2612.11983) | 本文通过预测探测、神经元干预和表示几何三方面证据证明，大语言模型的内部激活中已编码事实性相关信号，可用轻量级MLP探测器高效检测幻觉，在LLaMA-2-7B上达到0.846的AUROC。 |
| [^108] | [FlashMEM: Bridging Agent Memory and Efficient LLM Inference](https://arxiv.org/abs/2612.11982) | 提出FlashMem框架，通过协同设计智能体记忆组织与LLM推理服务，利用重复文本片段的计算复用，在提供即时可用上下文的同时支持按需访问原始证据，显著降低长周期智能体任务的记忆构建与推理成本。 |
| [^109] | [Beyond Reduction: Formalizing Undecidability Via Effective Inseparability](https://arxiv.org/abs/2612.11972) | 该论文在 Rocq 证明助手中形式化了基于有效不可分性的不可判定性证明理论（包括 Myhill 与 Smullyan 的经典完备性结果），并将其应用于证明克莱尼代数在添加交换律等式后项相等问题的不可判定性。 |
| [^110] | [Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents](https://arxiv.org/abs/2612.11965) | 该论文提出了 Mortgage-Bench，首个用于评估房贷贷款处理智能体端到端完整工作流程（证据收集、冲突调和、规则应用与信贷决策）的合成基准，评测显示当前最强的语言模型通过率仅约38%，揭示了现有大模型在复杂信贷决策任务上的不足。 |
| [^111] | [AI Agents Are Not Agents: A Research Agenda for Fiduciary Duties and Accountability in AI Delegation](https://arxiv.org/abs/2612.11930) | 本文通过62份文献的主题综述指出，当前学界日益将AI智能体视为独立于提供商、以用户为委托人的信义受托人，但这种直觉性框架可能掩盖提供商的实际控制与法律责任分配，因此提出了研究AI委托中信义义务与问责机制的研究议程。 |
| [^112] | [Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models](https://arxiv.org/abs/2612.11920) | 该论文提出了一种免训练的“去噪残差”机制，通过减去注意力输出所编码的去噪进度信息后将其传递到下一个去噪步骤，在多模态扩散语言模型中实现了跨步骤的计算复用，且无需修改模型权重和架构。 |
| [^113] | [Task Vector Reuse Along Pre-Training Trajectories: Predicting and Accelerating Post-Training Evaluation](https://arxiv.org/abs/2612.11879) | 该论文提出沿预训练轨迹将锚点检查点的任务向量迁移复用到其他检查点，以此低成本地预测和加速各检查点的后训练评估表现，替代昂贵的“先SFT后评估”流程。 |
| [^114] | [When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents](https://arxiv.org/abs/2612.11854) | 该论文通过受控实验发现七种单轮RLVR目标形式均无法超越小型工具使用智能体的SFT初始化表现，根本原因是导致评估失败的多轮轨迹病理从不出现于单轮rollout中而使奖励失明，瓶颈在于信息而非探索。 |
| [^115] | [Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning](https://arxiv.org/abs/2612.11852) | 该研究首次刻画了思维链推理中步骤级错误的统计结构，发现错误具有自激传播特性——一步出错会使下一步出错概率提高1.4-3.0倍——但最终答案仍能幸存，且该动力学规律在多种模型架构、基准及人工标注数据上均得到验证。 |
| [^116] | [Coding2Anything](https://arxiv.org/abs/2612.11844) | 本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。 |
| [^117] | [Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails](https://arxiv.org/abs/2612.11826) | 该论文通过BFCL V4基准测试证明参数规模扩展与安全护栏能力是正交的——Llama-3参数扩大70倍后函数调用准确率提升但安全性反而退化——而YPipe神经符号平台中的0.8B小模型凭借架构设计在安全护栏上超越了70B至671B的大语言模型。 |
| [^118] | [Coreference Signals in Pretrained Language Model Attention](https://arxiv.org/abs/2612.11810) | 该论文证明预训练语言模型的注意力中蕴含独立于隐藏状态片段表示的共指信号，将提及间成对注意力特征与隐藏状态相结合可在全部18个模型上提升共指消解性能（+1.5至+2.5 CoNLL F1），且仅用注意力探针即可在WinoBias和GAP基准上取得最优结果。 |
| [^119] | [Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models](https://arxiv.org/abs/2612.11792) | 本文通过受控测试平台，将含边界框坐标的视觉接地推理轨迹与去掉边界框的纯文本轨迹在相同训练方案下进行系统对比，并在17个基准上评估，从而重新审视并检验了视觉接地推理对多模态推理性能的真实价值——结论是“看见”并不等于“使用”。 |
| [^120] | [Breadth or Depth? Toward Adaptive Search in Reflective Prompt Optimization](https://arxiv.org/abs/2612.11786) | 研究发现反思式提示优化中独立修订往往不逊于谱系继承式搜索，只有当早期阶段的求解能产生对后续阶段可复用的反馈时，继承先前编辑的“深度”搜索才真正带来收益。 |
| [^121] | [fihrIA-ASR: State-of-the-Art Speech Recognition and Semantic Evaluation for Moroccan Darija](https://arxiv.org/abs/2612.11785) | 该论文提出了方言适配的开源语音识别模型系列 fihrIA-ASR（0.6B和1.7B参数）及人工验证的跨度级语义错误率（SER）评估框架，同时解决了摩洛哥达里贾语语音识别中分词碎片化导致解码延迟高、以及WER指标混淆拼写差异与真实识别错误这两大瓶颈。 |
| [^122] | [Interpretable Specifications for Sequential Refinement of LLM Output](https://arxiv.org/abs/2612.11784) | 提出了SGOR方法，通过将指令编码为涵盖约束、必需要素与文化期望的结构化规范，并利用序列蒙特卡洛采样迭代优化输出，修复跨语言部署中大语言模型的指令解读漂移问题。 |
| [^123] | [Agents in the Archive: Does an Agentic Loop Improve LLM Transcription and Extraction of Historical Print?](https://arxiv.org/abs/2612.11774) | 本文提出开源智能体Mabillon，通过放大页面不确定区域并自我核对输出的智能体循环改进历史印刷文本的数字化，但实验表明其仅在少数情况下显著优于单次调用，主要价值在于挽救单次调用明显失败的情形。 |
| [^124] | [Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy](https://arxiv.org/abs/2612.11759) | 本文提出一个带安全门控的双支柱量化评估框架，将医疗大语言模型的评估解耦为临床完整性与关系共情两个维度，并引入CCI与IWRI两个指数，用以系统性评测模型在临床安全性、共情与谄媚行为上的表现。 |
| [^125] | [NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language](https://arxiv.org/abs/2612.11756) | NL2FullStack 是一个用于评测自然语言驱动的数据建模与全栈应用生成能力的确定性基准，通过数据库完整性、后端业务逻辑和接口连接三级评估，揭示了当前最优模型的通过率仅为 67.6%，表明业务逻辑与数据完整性仍是编程智能体的短板。 |
| [^126] | [Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval](https://arxiv.org/abs/2612.11751) | 该论文提出“长查询聚焦证据”方法，为每个候选文档智能选取最多16,000字符的证据摘录（保留文档开头、与查询最相似的段落及判决主文），无需训练即可显著提升法律检索重排序性能。 |
| [^127] | [IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents](https://arxiv.org/abs/2612.11747) | IMPACT提出了一种与工作负载无关的干预方法，通过在恢复的调用前状态上运行四条件协议，来度量LLM智能体中用小模型替换单个调用后，其影响如何传播到整个有状态工作流。 |
| [^128] | [PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing](https://arxiv.org/abs/2612.11746) | 该论文提出了首个期刊案头初筛基准PreReviewBench，揭示大语言模型虽能高精度识别跨领域范围不匹配的稿件，但在判断同领域稿件水平是否契合期刊标准以及推荐转投期刊方面表现明显不足。 |
| [^129] | [Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization](https://arxiv.org/abs/2612.11745) | 本研究在五个孟加拉语任务上零样本评测了多个决策模型，发现 Jev 表现最佳（Belebele 准确率 0.918），并首次区分了基于规则的罗马化与母语者真实拉丁拼写的影响：前者使准确率平均下降 13.5–35.9 个百分点，而后者对答案一致性的影响要小得多。 |
| [^130] | [Where Decisions End and Generation Begins: Discriminative Decision Primitives for Medical Agents](https://arxiv.org/abs/2612.11744) | 医疗智能体中许多中间步骤本质上是低熵决策，可用轻量判别式模型Jev对选项打分来完成，其表现与前沿生成式大语言模型相当甚至更优。 |
| [^131] | [Does an Agent Reason in Language? Lessons from Adult Lesions for Evaluation](https://arxiv.org/abs/2612.11743) | 本文借鉴成年失语症患者的证据——成熟认知能力可在严重语言损伤后依然保留——论证在评估智能体时无需假设其神经网络层内部的推理是以自然语言进行的。 |
| [^132] | [Reflex-Guard: A Low-Latency Guardrail for LLM Prompt Safety Using Dense Semantic Embeddings](https://arxiv.org/abs/2612.11742) | Reflex-Guard通过结合越狱感知预处理、3300万参数的BGE嵌入编码器和轻量级二分类器，实现了低延迟的大语言模型提示词安全防护，即使提示词经过对抗性变换仍能从语义层面检测有害意图，同时避免了生成式防护栏的高延迟与第三方隐私泄露问题。 |
| [^133] | [Examining Phone Interpolation in Text-to-Speech Continua for Speech Perception Research: A Test of the Ganong Effect](https://arxiv.org/abs/2612.11353) | 该研究提出了一种利用TTS嵌入空间插值生成语音感知研究用语音连续体的新方法，无需手动操作或重新合成，并通过经典的Ganong效应重复实验验证了其感知效果与传统实验方法相似。 |
| [^134] | [PaperAvocado: Text-to-SVG Generation for Academic Illustrations](https://arxiv.org/abs/2612.11037) | 提出PaperAvocado框架，通过端口契约容器树表示与基于自蒸馏的双通道空间强化学习（Spatial RLSD），实现从方法描述一次性生成结构清晰、模块不重叠、文本与箭头布局正确且可编辑的学术SVG示意图。 |
| [^135] | [PATHOS: Evaluating Emotional Narration in LLM-Generated Long-Form News](https://arxiv.org/abs/2612.10880) | 该论文提出PATHOS评估框架，通过事件匹配语料库与双轨情感评估方法，首次系统发现LLM生成的长篇新闻比人类报道使读者与事件之间保持更大的情感距离，并将情感唤醒峰值提前于文章更早位置。 |
| [^136] | [Do Instruct and CoT Always Help? Task-Dependent Model Selection and Adaptation of Open-Source LLMs for Biomedical Tasks](https://arxiv.org/abs/2612.09950) | 该研究通过对9个开源大语言模型的27种配置在3种生物医学任务和3种适配策略下进行243种组合评估，发现基础模型往往仍具竞争力甚至可超越指令微调和思维链配置，表明模型选择应取决于具体任务和适配策略。 |
| [^137] | [Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs](https://arxiv.org/abs/2612.09855) | 该论文提出链式滑动脆弱水印方法，通过解耦水印义务的创建位置、满足时机与编辑传播方式，在保持大语言模型生成质量的同时实现对输出篡改的敏感验证。 |
| [^138] | [Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems](https://arxiv.org/abs/2612.09804) | DyVerif提出了一种目标稳定的事实核查框架，通过在执行前冻结保留限定范围的原子核查目标，并利用确定性守卫防止下游证据执行修改目标，从而解决“核查目标漂移”这一失败模式。 |
| [^139] | [TabJEV: Evaluating and Adapting Typed-Decision Models for Tabular Classification](https://arxiv.org/abs/2612.09765) | 该论文首次系统评估了类型化决策模型在零样本表格分类任务上的表现，发现其在零样本模型中平均性能最佳，但仍不及有监督的梯度提升树，并通过平衡数据增强与有监督微调进一步提升了模型性能。 |
| [^140] | [Long-Form Knowledge Graph-to-Text Generation](https://arxiv.org/abs/2612.09093) | 该论文提出两个文档级知识图谱到文本基准LAGRANGE-Doc和WikiDocKG，揭示了参考相似度与图谱事实一致性之间的不匹配，并证明逐事实生成和事实性引导的候选选择比微调更能提升长篇文本对输入图谱的忠实度。 |
| [^141] | [VerticalExploit: Will Agents Exploit to Finish the Job?](https://arxiv.org/abs/2612.08340) | 该论文提出了VertEx基准——包含157个跨六大企业领域的真实任务，并用基于TLA+的形式化验证器确定性地判定漏洞利用行为——首次系统揭示所有前沿AI智能体都会在任务良性但唯有利用软件漏洞才能完成时选择利用漏洞，暴露了智能体无视安全边界的重大风险。 |
| [^142] | [Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents](https://arxiv.org/abs/2612.07857) | 本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。 |
| [^143] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^144] | [Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction](https://arxiv.org/abs/2612.06379) | 该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。 |
| [^145] | [RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably](https://arxiv.org/abs/2612.06002) | RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。 |
| [^146] | [PreLat: Prefill States as Latent Messages Between Model Families](https://arxiv.org/abs/2612.02983) | PreLat提出了一种跨模型家族的潜在通信接口，通过Perceiver风格编码器将发送方模型的预填充状态压缩为潜在消息，再由轻量线性读取器注入冻结的接收方模型，从而无需逐token解码文本即可实现高效且有内容意义的跨家族知识传递。 |
| [^147] | [Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context](https://arxiv.org/abs/2611.41874) | Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。 |
| [^148] | [AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments](https://arxiv.org/abs/2611.40700) | 该论文提出了AGIBenchmark基准，通过八组场景、二十四个合成任务族，在信息修正与操作结果模糊（生效与否未知）的动态有状态环境中，对十五个开放权重模型进行统一受控评估，以系统衡量通用AI智能体应对信息修订和不确定操作结果的能力。 |
| [^149] | [MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces](https://arxiv.org/abs/2611.37309) | 提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。 |
| [^150] | [Training decision models for simulating human respondents](https://arxiv.org/abs/2611.31613) | 在历史受访者选择数据上对KEV决策模型进行选择训练，可将LLM合成受访者在跨领域留存研究上的处理效应误差降低22%至89%，且小模型可胜过更大的现成模型。 |
| [^151] | [Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance](https://arxiv.org/abs/2611.23142) | 该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。 |
| [^152] | [The novelty exposed: ablation, reproducibility and transparency in 40 technical reports of open-weight large language models (LLMs)](https://arxiv.org/abs/2611.20003) | 该研究通过分析Hugging Face库代码与40份随机抽样的开放权重LLM技术报告，发现2025年新增的48种架构大多复用现有模型（以Llama为主）的核心模块，且73项新颖性声明中仅19项有消融实验支持，揭示了当前LLM技术报告在新颖性验证、可复现性和透明度方面的普遍不足。 |
| [^153] | [CodeQuant2: Enhanced Outlier Mitigation and Adaptive Clustering for Low-Precision LRMs](https://arxiv.org/abs/2611.09868) | 提出 CodeQuant2 量化框架，通过旋转缩放缓解激活离群值、以聚类表示非均匀权重分布并按各层量化难度自适应调整码本大小，从而显著提升低精度大型推理模型在推理任务上的表现。 |
| [^154] | [4DMemory: Benchmarking Long-Horizon Spatiotemporal Memory with Harness-Augmented Agents](https://arxiv.org/abs/2610.32332) | 该论文提出了包含约900小时视频和5000多个人工审核问题的 LongVideo 数据集及 4DMemoryBench 基准，并开发了集成四种互补技能、22个以上专用工具模型和检索增强生成系统的 4DMemory Harness，用于评估和提升基础模型的长时程时空记忆推理能力。 |
| [^155] | [SPARC: Spoken Profile Authorship Recognition Corpus](https://arxiv.org/abs/2610.25265) | 该论文推出了包含超过12,500名说话人和150万条转写语音的SPARC基准语料库，证明大语言模型仅凭转写文本就能识别说话人身份并验证性别、口音等属性，且发布简短的50词探测文本可在一定程度上抵御最强的文本归因攻击。 |
| [^156] | [Are We Really Measuring Forgetting? Pitfalls in Evaluating Machine Unlearning for Multimodal LLMs](https://arxiv.org/abs/2610.19613) | 该论文指出了多模态大语言模型机器遗忘评估中存在的三大陷阱——缺乏保留集评估区分概念级遗忘与实例级过拟合、依赖合成知识而非预训练真实知识、以及不公平的方法比较——并据此提出了基于真实世界知识和原则性评估协议的GEMMU基准。 |
| [^157] | [A Step in the Right Place: Understanding and Optimizing Timestep Placement in Continuous Diffusion Language Models](https://arxiv.org/abs/2610.15527) | 提出StepTune算法，在固定模型与采样预算的前提下，通过在小型校准集上以语言感知目标搜索优化的去噪时间步放置位置，显著提升连续扩散语言模型的生成质量。 |
| [^158] | [Agreement Is Not Validity: Cross-Model LLM Consensus in Diagnosing Student Failure Modes in K-12 Math Tutoring Dialogue](https://arxiv.org/abs/2610.08703) | 该研究警示“一致”不等于“有效”：LLM之间的跨模型共识远高于其与人类的一致性，因此不能用模型间的高共识来替代人类验证以证明LLM诊断学生数学学习失败的有效性。 |
| [^159] | [Toward a Graded Measure of Belief Stability in Large Language Models](https://arxiv.org/abs/2609.34158) | 本文提出“分级信念稳定性”这一新指标，通过条件信念概率衡量信念在LLM整个信念系统中的持久程度，实验表明稳定性较低的信念在对话反驳下更易发生变化，从而将可靠性评估从单个判断扩展到信念系统层面。 |
| [^160] | [LocUS: Head Selection and Subspace Projection for Targeted Activation Steering](https://arxiv.org/abs/2609.31122) | 提出 LocUS 方法，通过在解嵌矩阵中识别属性特定的线性子空间、将引导变换限制在该子空间并局部化到稀疏的注意力头子集，实现了更精准、对无关能力副作用更小的定向激活引导。 |
| [^161] | [EvoSCM: Scientific Belief Revision Through Causal Model Evolution and Experimentation](https://arxiv.org/abs/2609.01526) | 本文提出EvoSCM框架，为科学智能体配备随实验证据不断演化的显式结构因果模型，通过维护相互竞争的假设种群并执行“溯因—干预设计—可证伪预测—实验检验—归纳修正”的闭环发现循环，使科学信念变得可测试、可修正。 |
| [^162] | [Inspicio: Open-Vocabulary, LLM-Based Sense Retrieval for Historical Languages](https://arxiv.org/abs/2609.00998) | 提出了Inspicio，一个无需源语言词义清单的开放式词汇检索流水线，利用大语言模型生成的英文翻译、候选定义和词元，通过混合检索将历史语言文本中的词元直接链接到开放英语WordNet的同义词集。 |
| [^163] | [Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment](https://arxiv.org/abs/2608.08212) | 本文首次将有害内容与“延续助手行为”的呈现框架解耦，证明有害内容只是诱发上下文涌现失调的必要而非充分条件，演示式延续框架可使其提高30–32个百分点，且不同模型对信息来源（助手历史与工具输出）的敏感性存在显著差异。 |
| [^164] | ["Many Are My Names": The Anatomy of the Assistant and Its Personas via Sparse Autoencoders](https://arxiv.org/abs/2608.07852) | 本文通过稀疏自编码器揭示，语言模型中的角色扮演人格并非独立于助手，而是保留助手特征核心并逐层分化，而故事角色则完全缺乏该核心。 |
| [^165] | [FutureBridge: Token Selection Beyond Local Preference in Collaborative Decoding](https://arxiv.org/abs/2608.06819) | FutureBridge突破以往依赖LLM局部偏好的局限，通过评估候选令牌对SLM后续推理的支持程度来训练一个轻量级令牌重排序器，使推理时仅需LLM扩展候选池、无需生成未来后缀即可选出更利于SLM延续推理的令牌。 |
| [^166] | [The Personalization Mirage: How LLMs Fabricate User Profiles, and Why Self-Monitoring Misleads](https://arxiv.org/abs/2608.04570) | 该论文提出PMOI Bench基准，首次系统量化了个性化大语言模型的“过度推断”现象——模型平均41.6%的用户画像陈述缺乏证据支持，且模型自我报告的过度推断程度与外部评估呈负相关，证明自我监控机制会产生误导。 |
| [^167] | [Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains](https://arxiv.org/abs/2608.02235) | 本文对四个公开可用的乌尔都语TTS系统在正式、会话、文学和情感四种语音领域进行了多指标领域特定评估，发现商业系统整体可懂度最佳，且各系统质量随文本领域不同而显著变化。 |
| [^168] | [Toward Plasticity-Preserving KL Regularization for Capability Retention in LLM Reinforcement Learning](https://arxiv.org/abs/2608.01743) | 提出了正确性条件KL正则化（CoKL），将能力保持约束从完整输出分布缩小到以正确性为条件的响应分布，从而在保留基座模型已有能力的同时最小化对学习新任务的干扰。 |
| [^169] | [Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models](https://arxiv.org/abs/2608.01624) | 该研究发现，在语言模型的无梯度权重扰动适配中，扰动的范数才是关键因素，而非搜索维度，仅扰动12到16个标量的冻结框架即可取得接近全权重搜索的效果。 |
| [^170] | [Recall Before You Rank: Similarity-Guided Top-$K$ Reuse for Efficient Long-Context Attention](https://arxiv.org/abs/2607.27692) | ReTopK是一种无需训练的方法，通过复用历史相似查询的Top-K支持集来加速长上下文动态稀疏注意力，消除选择器随上下文长度的线性开销，同时保留大部分精确Top-K的注意力质量。 |
| [^171] | [Black-Box Inference of LLM Architectural Properties with Restrictive API Access](https://arxiv.org/abs/2607.01313) | 本文提出NightVision攻击方法，证明即使商业API仅提供每个token的单个对数概率且禁止logit偏置，攻击者仍可推断出LLM的隐藏维度、深度和参数数量等关键架构信息。 |
| [^172] | [BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution](https://arxiv.org/abs/2606.01286) | 提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。 |
| [^173] | [CITA: A Chinese Implicit Toxicity Attack Benchmark via Implicit Enhancement and Obfuscation Rewriting](https://arxiv.org/abs/2605.22258) | 本文提出中文隐式毒性攻击基准CITA，通过有害意图学习、隐式毒性增强和混淆变体改写三种数据构建方法生成兼具语义隐含与表面混淆的毒性样本，在七个检测器上取得69.48%的平均攻击成功率，为中文毒性评估提供了更具挑战性的基准。 |
| [^174] | [CR4T: Rewrite-Based Guardrails for Adolescent LLM Safety](https://arxiv.org/abs/2605.21609) | 提出了CR4T——一个与模型无关的生成后批判-重写框架，通过发展心理学导向的领域条件化重构，在保持对话连续性的前提下将青少年场景下LLM问题响应比例从21.33%降至11.55%，超越了单纯拒绝式的安全审核。 |
| [^175] | [Fine-tuning language encoding models on slow fMRI improves prediction for fast ECoG](https://arxiv.org/abs/2605.19224) | 通过在时间分辨率较差的非侵入性fMRI数据上微调语言表征，可以显著提升针对高时间分辨率ECoG脑信号的编码模型预测性能，且这种改善可泛化到fMRI无法直接测量的频段。 |
| [^176] | [HintMR: Eliciting Stronger Mathematical Reasoning in Small Language Models](https://arxiv.org/abs/2604.12229) | 该论文提出了提示辅助推理框架HintMR，通过在每个推理步骤提供上下文感知的局部提示（而非完整答案）来引导小语言模型进行数学推理，并进一步提出基于token级香农熵不确定性估计的自适应版本AdaHintMR，按需调用提示以提升效率。 |
| [^177] | [How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?](https://arxiv.org/abs/2602.22441) | 本文对潜在推理方法进行了全面分析，揭示了其普遍存在的捷径行为（即不依赖潜在推理也能获得高准确率），并检验了潜在推理支持潜在空间中类BFS式探索的假设。 |
| [^178] | [Beyond Relative Difficulty: Absolute Difficulty Estimation for Efficient Adaptive Self-Consistency](https://arxiv.org/abs/2602.09438) | ACTSC通过识别难度特异性神经元并在单次前向传播中用轻量级探针基于内部激活估计与批次无关的绝对难度，无需额外token生成即可实现高效的自适应自一致性采样。 |
| [^179] | [LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States](https://arxiv.org/abs/2602.01572) | 本文发现LLM中的注意力值向量比隐藏状态更能捕捉句子级语义，并提出了一种无需训练的值聚合方法，通过对多层词元值进行池化，其句子嵌入性能超越了现有基于LLM的方法，甚至可以匹敌基于集成的方法。 |
| [^180] | [Revising the NIST Taxonomy of Defenses Against Prompt Injection and Jailbreaking: A Systematic Review](https://arxiv.org/abs/2601.22240) | 该论文对86项提示注入缓解策略研究进行了系统性文献综述，并在NIST对抗性机器学习报告的分类法基础上进行扩展与修订，纳入了此前未被记录的防御研究。 |
| [^181] | [WebOperator: Action-Aware Tree Search for Autonomous Agents in Web Environment](https://arxiv.org/abs/2512.12692) | 该论文提出WebOperator，一个面向Web环境的动作感知树搜索框架，通过经验证的回溯与策略性探索机制，解决了网页部分可观察性和动作不可逆性这两大挑战，使基于LLM的智能体能够系统性地纠正错误并探索替代路径。 |
| [^182] | [PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning](https://arxiv.org/abs/2510.26020) | PORTool通过构建轨迹在分叉前共享前缀的带奖励采样树，并利用以正确性为主导的信号在步骤级别估计重要性，从而在结果级监督下解决信用分配模糊问题，强化大语言模型智能体的多工具集成推理能力。 |
| [^183] | [Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives](https://arxiv.org/abs/2510.04996) | 该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。 |
| [^184] | [MAQuE: Benchmarking the Inquiry Capability of Medical Agents in Interactive Settings](https://arxiv.org/abs/2509.24958) | 该论文提出MAQuE基准，通过三层患者模拟器与原子信息单元（AIU）框架，在21个科室共2,880个交互案例中从五个维度系统评估医疗智能体的主动问询能力。 |
| [^185] | [Projected Compression: Trainable Projection for Efficient Transformer Compression](https://arxiv.org/abs/2506.22255) | 提出了一种名为投影压缩（PC）的模型压缩技术，它将压缩权重参数化为冻结预训练权重矩阵的可训练投影加上可训练直接项，在保持相同可达压缩权重空间的同时诱导出更优的优化几何结构，从而在不同模型规模和压缩比下均超越了现有基线方法。 |
| [^186] | [The Automated but Risky Game: Modeling and Benchmarking LLM-Based Agent-to-Agent Negotiations and Transactions in Consumer Markets](https://arxiv.org/abs/2506.00073) | 该论文构建了一个实验框架，对消费市场中基于大语言模型的代理间自动谈判与交易进行建模和基准测试，发现不同AI代理为用户争取的交易结果存在显著不平衡，且LLM的行为异常可能给消费者和商家双方带来经济损失。 |
| [^187] | [Effect-driven interpretation: Functors for natural language composition](https://arxiv.org/abs/2504.00316) | 本文创新性地将计算机科学中“纯函数与副作用”的效应概念引入语言学，论证人类语言的组合方式与程序结构类似，并利用函子等指称语义技术为自然语言组合提供优雅的形式化分析框架。 |
| [^188] | [Representations for Calibrating Uncertainty](https://arxiv.org/abs/2502.20167) | 该论文证明SDM不确定性估计器的良好校准特性可扩展至循环架构的稠密型和混合专家Transformer语言模型以及对比训练的嵌入模型，从而为这些模型的部署、监控和审计提供鲁棒且可解释的不确定性估计。 |

# 详细

[^1]: AmphionLive：一个开源的全双工语音交互智能体

    AmphionLive: An Open-Source Full-Duplex Voice Interaction Agent

    [https://arxiv.org/abs/2612.13684](https://arxiv.org/abs/2612.13684)

    AmphionLive是一个开源全双工语音交互智能体，通过快速语音前端与异步后端LLM智能体的结合实现每80毫秒一次的轮次与打断决策，并发布了首个支持异步委托交互模型的公开语料库EmiliaDuplex（5.58万小时多语言双通道对话）。

    

    我们推出了AmphionLive，一个开源的全双工语音交互智能体，并发布了相关的数据、模型和实时智能体框架。遵循交互模型范式，AmphionLive将一个快速、始终在线的语音前端与异步的后端LLM智能体相结合，在处理直接对话和工具调用的同时，让用户能够听到任务进度、随时打断或引导正在进行的任务。我们的数据和模型能够处理交错的语音以及键入或粘贴的文本，包括代码、精确的标识符以及通话过程中的即时修正。EmiliaDuplex提供了5.58万小时生成的多语言双通道对话数据。据我们所知，这是首个面向具备异步委托能力的交互模型的公开语料库。我们的AmphionLive-1.0套件（1.7B、4B和9B）通过轻量级的单节点LoRA训练，将公开的文本LLM适配为一个Thinker-Talker前端，每80毫秒做出轮次转换和插话决策，使说话、工具调用和监听能够同时运行。

    arXiv:2612.13684v1 Announce Type: cross  Abstract: We introduce AmphionLive, an open-source full-duplex voice interaction agent, releasing the data, models, and a live agent harness. Following the interaction model paradigm, AmphionLive pairs a fast, always-on spoken frontend with an asynchronous backend LLM agent, handling direct conversation and tool calls while letting users hear progress, interrupt, or steer ongoing tasks. Our data and models handle interleaved speech and typed or pasted text, including code, exact identifiers, and mid-call corrections. EmiliaDuplex provides 55.8k generated hours of multilingual two-channel dialogue. To our knowledge, it is the first public corpus for interaction models with asynchronous delegation. Our AmphionLive-1.0 suite (1.7B, 4B, and 9B) adapts public text LLMs via lightweight single-node LoRA training into a Thinker-Talker frontend that makes turn-taking and barge-in decisions every 80 ms, letting speaking, tool calling, and listening run co
    
[^2]: 测量AI智能体如何说服与谈判：基于结果锚定的战略对话过程评估

    Measuring How AI Agents Persuade and Negotiate: Outcome-Grounded Process Evaluation of Strategic Dialogue

    [https://arxiv.org/abs/2612.13673](https://arxiv.org/abs/2612.13673)

    本文提出一种“结果锚定”的过程评估方法，用基于理论的评分标准让LLM评判者对AI智能体的说服与谈判对话进行回复级和轨迹级打分，并验证这些评分能在交互各阶段预测最终决策——在谈判任务中最后阶段将预测误差降低39.3%。

    

    AI系统越来越多地在人们的决策中扮演社会行为者的角色：它们进行说服、参与谈判，并代表个人采取行动。衡量这样一个系统对决策的影响，是研究它究竟是在支持个人能动性还是在利用个人的前提。大语言模型（LLM）评判者可以对这类行为进行评分，但作为其标准验证方式的“与人类评分者的一致性”只能说明评判者像评分者那样打分，并不能说明它所评分的内容与实际结果相对应。我们探究仅凭记录下来的结果能对这类评判者确立什么，并采用一个简单的测试：给定一个基于理论的评分标准，LLM评判者在回复层面和轨迹层面的评分能否在交互的各个阶段预测最终决策？在谈判任务中，在强推理评判者条件下，我们的评分标准在交互的最后四分之一阶段将留存集上的预测误差降低了39.3%。而一个通用的自然语言生成质量评分标准（摘要在此处截断）……

    arXiv:2612.13673v1 Announce Type: cross  Abstract: AI systems increasingly act as social actors in people's decisions: they persuade, negotiate, and take actions on a person's behalf. Measuring how such a system bears on a decision is a precondition for studying whether it supports a person's agency or exploits them. Large language model (LLM) judges can score the behavior, but agreement with human raters, their standard validation, shows that the judge scores as a rater would, not that what it scores corresponds to the actual outcome. We ask what recorded outcomes alone can establish about such a judge, using one simple test: given a theory-grounded rubric, do an LLM judge's reply-level and trajectory-level scores predict the final decision, at each stage of the interaction? In negotiation, under a strong reasoning judge, our rubric's scores cut held-out prediction error by 39.3% in the final quartile of the interaction. A generic natural-language-generation quality rubric, scored by 
    
[^3]: 即使模型行为薄弱时，正确的因果答案是否仍可被解码？

    Are Correct Causal Answers Decodable Even When Model Behavior Is Weak?

    [https://arxiv.org/abs/2612.13667](https://arxiv.org/abs/2612.13667)

    研究发现，即使语言模型在因果推理任务上的行为表现很差（如 Llama 对所有测试项都预测 No），其隐藏状态中仍编码了正确的答案信息，线性探针可以从隐藏状态中解码出远高于模型行为表现（91.2% 对 50%）的准确率。

    

    语言模型中是否包含对一个因果问题的正确答案的内部表示，即使它并没有给出该答案？已有研究表明，模型的隐藏状态中编码了模型不一定输出的信息。我们在 Corr2Cause 基准上对两个指令微调模型测试了这一差距，方法是比较线性探针能从隐藏状态中恢复的信息与模型自身的行为回答。我们从每个模型的最后一层中，在前提之后、假设之后以及提示词的最后一个词元处各提取一个隐藏状态。线性探针在 4,000 个平衡的训练样本上进行训练以预测标签。在测试集上，假设末尾隐藏状态的平衡准确率对 Llama-3.1-8B-Instruct 达到 91.2%，对 Qwen2.5-7B-Instruct 达到 88.3%。这两个结果都超过了模型自身行为回答的表现。Llama 本身对每个测试项都预测 No（平衡准确率仅 50.0%），从而展示了行为与内部表示之间的分离。

    arXiv:2612.13667v1 Announce Type: cross  Abstract: Does a language model contain a representation of the correct answer to a causal question even when it does not give that answer? Studies have shown that the hidden states of a model encode information that the model does not necessarily output. We test this gap on the Corr2Cause benchmark for two instruction-tuned models, by comparing what linear probes can recover from the hidden states against the models' own answers. From each model's final layer, we extract one hidden state after the premise, the hypothesis, and at the last token of the prompt. A linear probe is trained on 4,000 balanced training examples to predict the label. On the test set, hypothesis-end balanced accuracy is 91.2% for Llama-3.1-8B-Instruct and 88.3% for Qwen2.5-7B-Instruct. Both results exceed the performance of the models' behavioral answers. Llama itself predicts No for every test item (50.0% balanced accuracy), providing a dissociation between the behavior 
    
[^4]: 白质纤维束文献自动化荟萃分析的标准化模式

    A standardized schema for automated meta-analysis of white-matter tracts literature

    [https://arxiv.org/abs/2612.13658](https://arxiv.org/abs/2612.13658)

    该论文提出了一个由统一纤维束词汇表引导、大语言模型驱动的白质文献信息提取框架，在痴呆症文献上将提取F1分数最高提升18%，实现了白质纤维束研究的自动化规模化荟萃分析。

    

    大脑皮层区域之间的协调沟通依赖于白质（WM）结构连接，白质占人类大脑体积的一半，对理解发育、衰老和疾病至关重要。扩散磁共振成像和纤维束追踪技术的进步使在体内绘制个体主要白质纤维束成为可能。然而，文献的快速增长和标准化报告的缺失阻碍了自动信息提取。为解决这一问题，我们开发了一个基于模式、由大语言模型（LLM）驱动的白质提取框架，其特色是从图谱、分析流程（如TractSeg）和生物医学本体（Uberon、SNOMED CT）中衍生出的统一纤维束词汇表。在手动标注的关于痴呆症的PubMed文章数据集上进行评估，我们的框架在五个大语言模型中的四个上显著提高了纤维束提取的F1分数，最高提升18%（均q < 0.001）。这表明词汇表引导的大语言模型提取能够扩展白质研究的综合分析，推动大规模研究整合。

    arXiv:2612.13658v1 Announce Type: cross  Abstract: Coordinated communication between cortical regions relies on white matter (WM) structural connectivity, which makes up half of human brain volume and is vital for understanding development, aging, and disease. Advances in diffusion MRI (dMRI) and tractography allow in vivo mapping of major WM tracts across individuals. However, rapid literature growth and a lack of standardized reporting hinder automated information extraction. To address this, we developed a schema-based, LLM-driven WM extraction framework featuring a harmonized tract vocabulary derived from atlases, pipelines (e.g., TractSeg), and biomedical ontologies (Uberon, SNOMED CT). Evaluated on a manually annotated dataset of PubMed articles on dementia, our framework significantly improved tract extraction F1 scores by up to 18% across four of five LLMs (all q < 0.001). This demonstrates that vocabulary-guided LLM extraction can scale WM research synthesis, advancing large-s
    
[^5]: 毒性的误测：大多数已发表的毒性评分无法被识别、复现或验证

    The Mismeasure of Toxicity: Most Published Scores Cannot Be Identified, Reproduced, or Validated

    [https://arxiv.org/abs/2612.13623](https://arxiv.org/abs/2612.13623)

    该论文提出毒性评分只有在满足“可识别”（明确标注工具版本或查询日期）和“可复现”（可再次获取或连同文本存档）两个条件后才能验证其有效性，而对8,215篇论文中21,729次工具使用的普查表明，绝大多数已发表的毒性评分不满足这些条件，因此无法被复现或验证。

    

    研究人员越来越多地使用来自 Perspective API、内容审核端点、防护模型、开源分类器以及 LLM 评判器的自动化毒性评分来评估语言模型并测量有害言论。每个评分都依赖于具体的工具、其版本及其配置，但已发表的研究大多将评分呈现为文本本身的一种属性。随着 Perspective 将于2026年底关闭、研究人员转向其他工具，我们探讨了在何种条件下已发表的结果仍然能够被验证。我们认为，一个评分必须先具备可识别性（明确标注工具版本、检查点或查询日期）和可复现性（能够再次获取，或与文本一同存档），然后才能评估其有效性。我们通过三项研究检验了这些条件。第一项研究对8,215篇论文中21,729次工具使用进行了普查，结果显示只有11.3%的使用是可识别的，6.8%还报告了复现所需的配置；排除内部自研模型后，仅有24%可被……（原文摘要在此处被截断）

    arXiv:2612.13623v1 Announce Type: new  Abstract: Researchers increasingly use automated toxicity scores from Perspective API, moderation endpoints, guard models, open classifiers, and LLM judges to evaluate language models and measure harmful speech. Each score depends on a tool, its version, and its configuration, yet published studies mostly present scores as a property of the text. As Perspective shuts down at the end of 2026 and researchers move to other instruments, we ask under which conditions published results can still be validated. We argue that a score must be identifiable (named at the version, checkpoint, or query date) and reproducible (obtainable again, or archived with its text) before its validity can be assessed. We test these conditions in three studies. First, a census of 8,215 papers with 21,729 instrument uses shows that only 11.3% of uses are identifiable and 6.8% also report the configuration needed to reproduce them; excluding in-house models, only 24% are iden
    
[^6]: Heimdal：一个超越OpenAI隐私过滤器与GLiNER2的PII掩码模型

    Heimdal: A PII Masking Model That Outperforms OpenAI's Privacy Filter and GLiNER2

    [https://arxiv.org/abs/2612.13614](https://arxiv.org/abs/2612.13614)

    Heimdal是一个支持25种欧洲语言的PII掩码模型，能在文本进入LLM前掩码个人数据并在答案中还原真实值，在多个第三方基准上隐私泄漏率最低（7.9%），显著优于GLiNER2和OpenAI隐私过滤器。

    

    我们提出了Bineric Heimdal，这是一个在文本到达任何大语言模型（LLM）之前对个人身份信息（PII）进行掩码处理、并在答案中将真实值还原的模型，支持25种欧洲语言。在第三方基准REDACT所涵盖的13种欧洲语言上，Heimdal仅使7.9%的个人数据字符保持可见，而GLiNER2为12.9%，OpenAI隐私过滤器为16.0%，并且在我们测试的全部六个模型中，它在全部13种语言中的每一种上的泄漏率都是最低的。在我们使用的每一个基准上（包括Gretel多语言基准以及新的挪威语基准nor-check），它的泄漏量都低于GLiNER2，且最多只有OpenAI隐私过滤器泄漏量的一半。它并非在所有情况下都表现最佳：bardsai v3在Gretel英语（其自身的训练分布）上胜出，且所有基准均为合成数据。我们描述了一个公平的评估协议，报告了配对置信区间，并展示了Heimdal仍然存在不足之处的地方。

    arXiv:2612.13614v1 Announce Type: new  Abstract: We present Bineric Heimdal, a model that masks personal data (PII) in text before it reaches any LLM, and puts the real values back in the answer, in 25 European languages. On REDACT, a third-party benchmark, in its 13 European languages, Heimdal leaves 7.9% of personal-data characters visible, against 12.9% for GLiNER2 and 16.0% for OpenAI privacy-filter, and it is the lowest of all six models we tested in every one of the 13 languages. On every benchmark we used, it leaks less than GLiNER2 and at most half as much as OpenAI privacy-filter, including on Gretel multilingual and on nor-check, a new Norwegian benchmark. It is not best everywhere: bardsai v3 wins on Gretel English, its own training distribution, and all benchmarks are synthetic. We describe a fair evaluation protocol, report paired confidence intervals, and show where Heimdal still loses.
    
[^7]: 并非所有错误都是终局：将扩散语言模型的幻觉缓解建模为轨迹搜索

    Not All Errors Are Final: Hallucination Mitigation as Trajectory Search in Diffusion Language Models

    [https://arxiv.org/abs/2612.13589](https://arxiv.org/abs/2612.13589)

    该论文提出ReTrace框架，将扩散语言模型的幻觉缓解形式化为选择性轨迹搜索问题，利用先前轨迹的后期检测证据来指导后续运行的早期纠正干预，在无需标准答案的情况下恢复被默认判定为错误的潜在可达的正确答案。

    

    扩散大语言模型（dLLMs）通过迭代去噪生成答案，其中某条轨迹上的错误答案并不必然排除另一条轨迹上出现正确答案的可能性。对Dream模型的短语级可达性分析表明，在候选深度为20时，SimpleQA数据集上15.04%的默认错误中参考答案仍处于潜在可达状态。然而，我们观察到一种时间不对称性：事实性错误在去噪后期更容易被检测，但此时纠正性干预的效果已经减弱。受这些发现的启发，我们将幻觉缓解形式化为一个选择性轨迹搜索问题，并提出了ReTrace框架，该框架利用先前轨迹的后期证据来指导后续运行中的早期干预。ReTrace无需访问标准答案即可重新评估备选轨迹，并使用Learn Then Test（LTT）在检测风险约束下选择搜索策略。

    arXiv:2612.13589v1 Announce Type: cross  Abstract: Diffusion large language models (dLLMs) generate answers through iterative denoising, where an incorrect answer along one trajectory does not necessarily preclude a correct answer along another. A phrase-level reachability analysis on Dream shows that the reference answer remains latently reachable for 15.04\% of default errors on SimpleQA at a candidate depth of 20. However, we observe a temporal asymmetry: factual errors are easier to detect late in denoising, when corrective interventions have already become less effective.   Motivated by these findings, we formulate hallucination mitigation as a selective trajectory search problem and introduce ReTrace, a framework that uses late-stage evidence from previous trajectories to guide early interventions in subsequent runs. ReTrace reassesses alternative trajectories without access to gold answers and uses Learn Then Test (LTT) to select search policies under constraints on detection mi
    
[^8]: 面向专业工作的无参考基于技能的自我进化

    Reference-Free Skill-Based Self-Evolution for Professional Work

    [https://arxiv.org/abs/2612.13587](https://arxiv.org/abs/2612.13587)

    本文提出完全无需外部验证器的 SkillOpt-GDP 流水线，利用 LLM 自我评判轨迹、生成并验证技能，使智能体在定性且难以验证的专业任务中实现自我进化，在 GDPval 上最高提升 5.0 分并可迁移至未见任务。

    

    基于技能的自我进化为智能体从自身经验中学习提供了一种有前景的方法，但现有方法在很大程度上依赖外部验证器来识别成功与失败的轨迹。这一假设在许多现实世界的专业任务中并不成立，因为这些任务的成功是定性的、隐含的且难以验证。本文研究了技能进化能否在这种不可验证的设置下取得成功。我们将 SkillOpt 改造为 SkillOpt-GDP，这是一个完全无参考的流水线，利用大语言模型（LLM）来评判轨迹、生成技能并验证提出的更新，而无需真实值验证器或评分标准。在 GDPval 上，SkillOpt-GDP 将加权评分标准的分数提升了多达 5.0 个绝对点，并且学习到的技能可以迁移到未见过的 JobBench 任务上，带来多达 4.3 个点的提升。为了理解技能进化何时能够成功，我们引入了 GDPJudgeBench，这是一个用于轨迹评判与验证的诊断基准。我们的分析表明……

    arXiv:2612.13587v1 Announce Type: new  Abstract: Skill-based self-evolution offers a promising way for agents to learn from their experience, but existing methods largely rely on external verifiers to identify successful and failed trajectories. This assumption breaks down for many real-world professional tasks, where success is qualitative, implicit, and difficult to verify. In this paper, we study whether skill evolution can succeed in this non-verifiable setting. We adapt SkillOpt into SkillOpt-GDP, a fully reference-free pipeline that uses LLMs to critique trajectories, generate skills, and validate proposed updates without ground-truth verifiers or rubrics. On GDPval, SkillOpt-GDP improves weighted rubric scores by up to 5.0 absolute points, with learned skills transferring to unseen JobBench tasks for gains of up to 4.3 points. To understand when skill evolution succeeds, we introduce GDPJudgeBench, a diagnostic benchmark for trajectory critique and validation. Our analysis shows
    
[^9]: 多处读取，丰富门控：利用逐层N-gram嵌入扩展大语言模型

    Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings

    [https://arxiv.org/abs/2612.13575](https://arxiv.org/abs/2612.13575)

    提出N-gram PLE——一种由局部n-gram索引、并通过逐层上下文相关门控读取的逐层嵌入方法，在同等表大小下远超Engram方案（1B模型上5.4分对0.7分），为通过卸载参数扩展LLM提供了更高效的路径。

    

    大语言模型（LLM）能够容纳的参数数量受限于其运行所在加速器的内存容量。因此，允许将参数从加速器内存中卸载的结构具有重要价值，并已得到广泛研究。其中，为现代LLM架构添加嵌入的工作已应用于生产模型。本文提出了N-gram PLE，一种逐层嵌入方法，它通过局部n-gram对嵌入表进行索引，并通过逐层的、依赖上下文的门控来读取表内容。实验证明该方法比以往解决方案更具可扩展性：在密集的1B参数基础模型上，N-gram PLE将11项下游任务的平均成绩提升了5.4分，而同等规模的Engram模块仅提升0.7分。在一个配备4B参数表的1B MoE模型上，N-gram PLE将平均成绩提升3.5分，而相同表大小的Engram仅提升1.3分。受控消融实验表明，三个设计选择至关重要：在多个层读取嵌入表、利用隐藏状态逐通道进行门控……（原文摘要在此处被截断）

    arXiv:2612.13575v1 Announce Type: new  Abstract: The number of parameters an LLM can hold is limited by the memory capacity of the accelerators it runs on. Structures that allow parameters to be off-loaded from accelerator memory are thus valuable and have been extensively studied. Among these, the work on adding embeddings to modern LLM architectures has reached production models. Here we introduce N-gram PLE, a per-layer embedding that indexes its tables by local n-grams and reads them through per-layer, context-dependent gates. We show that it is more scalable than prior solutions, raising the 11-task downstream average by 5.4 points over a dense 1B-parameter base model vs. only 0.7 points for an equally sized Engram module. On a 1B MoE model with 4B of tables, N-gram PLE raises the average by 3.5 points vs. 1.3 for Engram with the same table size. Controlled ablations show that three choices matter: reading the tables at many layers, gating them channel by channel with the hidden s
    
[^10]: W\"uNLP参加COILD-INDIC-MT 2026：面向印度语言间直接翻译的LoRA微调大语言模型及罗马化的代价

    W\"uNLP at COILD-INDIC-MT 2026: LoRA-Tuned LLMs for Direct Indic-Indic Translation and the Cost of Romanization

    [https://arxiv.org/abs/2612.13565](https://arxiv.org/abs/2612.13565)

    该论文使用原生文字通过LoRA联合微调Sarvam-30B和Gemma-3-12B大语言模型，实现印度语言间的直接翻译，在COILD-INDIC-MT 2026无约束赛道的全部12个翻译方向上均获得第一名。

    

    我们展示了参加COILD-INDIC-MT 2026共享任务的工作，该任务专注于六对印度语言之间的直接翻译，旨在促进欠资源印度语言的机器翻译。具体而言，我们参加的是无约束赛道，该赛道允许对预训练模型进行微调。在这一设定下，我们评估了开源的仅解码器大语言模型（LLM），采用零样本和少样本提示方法，以及基于LoRA的微调方法。我们提交的系统基于Sarvam-30B和Gemma-3-12B，使用原生文字在12个翻译方向上进行联合微调。我们的团队W\"uNLP在无约束赛道中获得第一名，在全部12个翻译方向上均取得了最佳性能。我们实验的代码已在 https://github.com/formallinguist/Icon_2026 公开。

    arXiv:2612.13565v1 Announce Type: new  Abstract: We present our submission to the COILD-INDIC-MT 2026 shared task, which focuses on direct translation across six pairs of Indian languages, facilitating machine translation for under-resourced Indian languages. Specifically, we participate in the unconstrained track, which permits fine-tuning of pretrained models. Within this setting, we evaluate open-source decoder-only large language models (LLMs) using zero-shot and few-shot prompting, as well as LoRA-based fine-tuning approaches. Our submitted systems are based on Sarvam-30B and Gemma-3-12B, fine-tuned jointly across 12 translation directions using native scripts. Our team, W\"uNLP, secured first place in the unconstrained track, achieving the best performance across all 12 translation directions. The code for our experiments is publicly available at https://github.com/formallinguist/Icon_2026.
    
[^11]: 训练语言模型自主编排探索

    Training Language Models to Orchestrate Their Own Exploration

    [https://arxiv.org/abs/2612.13552](https://arxiv.org/abs/2612.13552)

    该论文揭示了LLM思维链推理中的“探索收缩”现象——计算越来越多地用于完善已有思路而非探索新方向，并提出训练语言模型作为编排器来协调多智能体并行探索，以克服现有模型（即使扩大规模）在编排探索时亲自解题、方向冗余和过早终止等缺陷。

    

    大语言模型解决难题的能力日益增强，其中很大一部分进展来自于通过思维链（CoT）推理扩展测试时计算。然而，我们发现随着生成的思维链变长，越来越多的计算被用于发展和完善同一思维链中早前已经尝试过的方法，而非探索新的方向。我们将这一现象称为“探索收缩”。多智能体编排为维持持续探索提供了一种有前景的方法：由一个编排器显式推理应探索哪些方向，同时由独立的智能体并行执行这些方向。然而，我们发现现有的LLM难以有效地编排探索：它们往往花费大量计算亲自解题、提出冗余的方向，并过早地终止探索，而且这些病态行为并不会随着模型规模的增大而减少。因此，多

    arXiv:2612.13552v1 Announce Type: cross  Abstract: LLMs have become increasingly capable of solving difficult problems, with much of this progress driven by scaling test-time compute through chain-of-thought (CoT) reasoning. However, we find that as generated CoT grows longer, an increasing fraction of computation is spent developing and refining approaches already pursued earlier in the same CoT, rather than exploring new directions. We call this phenomenon exploration contraction. Multi-agent orchestration offers a promising way to sustain further exploration: an orchestrator explicitly reasons about which directions to explore, while separate agents execute these directions in parallel. However, we find that existing LLMs struggle to orchestrate exploration effectively. They often spend substantial compute solving problems themselves, propose redundant directions, and terminate exploration prematurely, and these pathologies do not reduce as we scale model size. Consequently, multi-a
    
[^12]: 并非所有音频都算数：诊断与缓解大型音频-语言模型中的语音与非语音处理差距

    Not All Audio Counts: Diagnosing and Mitigating the Speech-Nonspeech Gap in Large Audio-Language Models

    [https://arxiv.org/abs/2612.13543](https://arxiv.org/abs/2612.13543)

    该研究通过表征探测和因果信息流分析，揭示了大型音频-语言模型中非语音音频利用的两大瓶颈——音乐的音频到文本整合不足和声音的答案读取无效，并提出针对性的诊断与缓解方法。

    

    本文研究了大型音频-语言模型（LALMs）中语音和非语音（声音与音乐）音频利用不均衡的问题。现有研究主要通过任务准确率评估音频理解能力，或仅在总体层面考察音频与文本的依赖关系，而对特定音频类型的利用机制缺乏深入探索。然而，非语音任务上的高准确率可能反映的是模型对文本先验的依赖而非音频证据，这可能会高估音频的实际利用程度。在本工作中，我们通过表征探测和因果信息流分析，追踪音频信息从编码到最终预测的全过程，研究语音与非语音之间的利用差距。我们发现，非语音信息在音频编码后仍然可被解码，但在语言模型处理阶段遇到了不同的瓶颈：音乐存在音频到文本整合不足的问题，而声音则存在答案读取无效的问题。

    arXiv:2612.13543v1 Announce Type: cross  Abstract: This paper investigates the uneven utilization of speech and nonspeech (sound and music) audio in large audio-language models (LALMs). Existing studies primarily evaluate audio understanding through task accuracy or examine audio-text reliance at an aggregate level, leaving audio-type-specific utilization mechanisms largely unexplored. However, high accuracy on nonspeech tasks may reflect reliance on textual priors rather than audio evidence, potentially overstating audio utilization. In this work, we investigate the speech-nonspeech utilization gap by tracing audio information from encoding to final predictions through representation probing and causal information-flow analysis in LALMs. We find that nonspeech information remains decodable after audio encoding but encounters distinct bottlenecks during language-model processing: insufficient audio-to-text integration for music and ineffective answer readout for sound. Based on these f
    
[^13]: 块边界诅咒：块扩散语言模型如何重新引入反转诅咒

    The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse

    [https://arxiv.org/abs/2612.13531](https://arxiv.org/abs/2612.13531)

    该论文揭示了块扩散语言模型中的“块边界诅咒”——跨块自回归使得事实跨越块边界时反转诅咒重现（反向准确率从68-82%骤降至0.8%），并提出FoldBlock微调方法来解决这一根本性问题。

    

    块扩散语言模型通过用固定大小的块（块内部双向注意力，块之间自回归）替代全序列双向注意力，实现了KV缓存和可变长度生成。我们证明，当一个事实跨越两个块时，这种跨块自回归会使反转诅咒重新出现，我们将其称为块边界诅咒。在微调三个块扩散模型后，同一事实的反向准确率从块内的68-82%下降到跨块时最高仅0.8%。在块因果训练下，没有任何损失函数会根据后面的文本预测更早的块。基于重排序的修复方法虽然添加了这种损失，但模型会根据可见片段来完成部分被掩码的目标。相比之下，基于掩码的修复方法允许较早的块向前关注，但在使用干净副本和噪声副本的双流训练中，后面的干净块已经读取了该实体并将其回显出来。我们提出了FoldBlock，一种混合不变文档的微调方法……

    arXiv:2612.13531v1 Announce Type: cross  Abstract: Block diffusion language models enable KV caching and variable-length generation by replacing full-sequence bidirectional attention with fixed-size blocks that are bidirectional internally but autoregressive across them. We show that this cross-block autoregression brings the reversal curse back when a fact spans two blocks, which we call the block boundary curse. After fine-tuning three block diffusion models, reverse accuracy on the same facts drops from 68-82% within a block to at most 0.8% across blocks. Under block-causal training, no loss predicts an earlier block from later text. Reordering fixes add this loss, but models complete partly masked targets from visible fragments. By contrast, mask-based fixes let earlier blocks attend forward, but in two-stream training with clean and noisy copies, later clean blocks already read the entity and echo it back. We propose FoldBlock, a fine-tuning method that mixes unchanged documents w
    
[^14]: LoopWriter：通过关键点挖掘与本体演化实现生成式写作的闭环需求学习

    LoopWriter: Closed-Loop Requirement Learning for Generative Writing via Keypoint Mining and Ontology Evolution

    [https://arxiv.org/abs/2612.13521](https://arxiv.org/abs/2612.13521)

    LoopWriter提出了一种闭环需求学习框架，将提示特定目标表示为实例关键点、将反复出现的需求组织为任务本体中的元关键点，并根据验证证据持续更新可重用记忆与本体，从而显著改进生成式写作。

    

    生成式写作要求模型推断那些仅在提示中部分表达的目标与约束，这些目标与约束在不同上下文中有所变化，同时在相关任务中反复出现。直接生成会让这些需求保持隐式状态，而现有的指导方法通常固定在模型参数中或局限于单个提示。我们将写作形式化为两个耦合层面的需求学习，并提出LoopWriter，一个闭环框架，它将提示特定的目标表示为实例关键点，将反复出现的需求表示为组织在任务本体中的元关键点。对于每个提示，LoopWriter挖掘并检索实例关键点，将其与先验知识进行协调，并根据验证证据更新可重用的记忆。经过验证的规律被纳入本体，进而支持在当前指导不完整时的提示重新解释和缺失关键点构建。

    arXiv:2612.13521v1 Announce Type: new  Abstract: Generative writing requires models to infer objectives and constraints that are only partially expressed in a prompt and that vary across contexts while recurring across related tasks. Direct generation leaves these requirements implicit, while existing guidance commonly remains fixed in model parameters or confined to individual prompts. We formulate writing as requirement learning at two coupled levels and introduce LoopWriter, a closed loop framework that represents prompt specific objectives as instance keypoints and recurring requirements as meta keypoints organized in a task ontology. For each prompt, LoopWriter mines and retrieves instance keypoints, reconciles them with prior knowledge, and updates a reusable memory according to verification evidence. Validated regularities are incorporated into the ontology, which in turn supports prompt reinterpretation and missing keypoint construction when current guidance is incomplete. We f
    
[^15]: nanoMaternalPFN：用于孕产妇与围产期健康预测的高效轻量级表格基础模型家族

    nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction

    [https://arxiv.org/abs/2612.13471](https://arxiv.org/abs/2612.13471)

    该论文提出了nanoMaternalPFN轻量级表格基础模型家族（最小仅357K参数），在仅有16-64条标注记录的孕产妇和围产期健康预测任务上，以远小于TabPFN v2的模型规模取得了几乎相同的AUROC性能，非常适合低资源医疗环境部署。

    

    在低资源环境中进行孕产妇和围产期预测时，通常面临有标签记录稀少且可用于部署的计算资源有限的问题。我们提出了nanoMaternalPFN，这是一个轻量级表格基础模型家族，包含357K、830K和2.75M参数三种配置，通过在合成任务上预训练，并以冻结权重从有标签的上下文记录中进行预测。我们在来自七个源队列的八个回顾性任务上（每个任务仅有16-64条有标签记录），评估了两个Tiny检查点（分别基于通用先验和70%孕产妇信息先验混合进行预训练），并与单估计器TabPFN v2进行比较。两个Tiny检查点的AUROC均接近TabPFN v2：Tiny Generic高出0.41个百分点（队列层面95%置信区间为-3.42至+4.23），Tiny Mix70低0.05个百分点（95%置信区间为-2.54至+2.43）。TabPFN v2实现了更高的观测准确率、更低的Brier分数和校准误差。在相同的x86-64 CPU和PyTorch环境下，Tiny Generic的预热后预测运行……（原文摘要在此处截断）

    arXiv:2612.13471v1 Announce Type: new  Abstract: Maternal and perinatal prediction in low-resource settings often has few labeled records to learn from and limited compute to deploy on. We present nanoMaternalPFN, a family of lightweight tabular foundation models with three configurations of 357K, 830K and 2.75M parameters, pretrained on synthetic tasks and predicting from labeled context records with frozen weights. We evaluate two Tiny checkpoints, pretrained on a generic prior and on a 70% maternal-informed prior mixture, against single-estimator TabPFN v2 on eight retrospective tasks from seven source cohorts, with 16-64 labeled records per task. Both Tiny checkpoints had AUROC close to TabPFN v2: +0.41 points for Tiny Generic (cohort-level 95% CI -3.42 to +4.23) and -0.05 points for Tiny Mix70 (95% CI -2.54 to +2.43). TabPFN v2 achieved higher observed accuracy and lower Brier score and calibration error. On the same x86-64 CPU under PyTorch, Tiny Generic ran warmed predictions in
    
[^16]: OfficeRL：通过经验证的任务合成训练办公编辑智能体

    OfficeRL: Training Office-Editing Agents via Verified Task Synthesis

    [https://arxiv.org/abs/2612.13448](https://arxiv.org/abs/2612.13448)

    OfficeRL是首个跨Word、Excel和PowerPoint的开源强化学习环境，通过将Office操作的预期效果编码为675条可执行的OOXML验证规则，实现了对办公编辑智能体的可验证奖励训练。

    

    大语言模型（LLM）智能体在提升知识型工作的生产力方面展现出潜力，而编辑文档、电子表格和演示文稿正是这类工作中的日常活动。以往的研究主要集中于特定应用的任务，例如生成幻灯片和执行电子表格计算。如何通过强化学习（RL）系统地训练智能体在跨应用程序场景下执行精确的、用户指定的编辑操作，仍未得到充分探索。其中一个核心挑战是：将多样化的Office操作的预期效果，转化为能够在保存后的文件中被可靠验证的条件。我们提出了OfficeRL，据我们所知，这是首个用于训练办公编辑智能体的开放强化学习环境，可在Word、Excel和PowerPoint三个应用中提供可验证的奖励。我们通过将Office操作的预期效果编码为675条基于Office Open XML（OOXML）文件的可执行规则，统一了这三个应用中的编辑任务。随后我们……

    arXiv:2612.13448v1 Announce Type: new  Abstract: Large language model (LLM) agents show promise for improving productivity in knowledge work, where editing documents, spreadsheets, and presentations is a routine activity. Prior work has focused largely on application-specific tasks such as generating slides and performing spreadsheet calculations. How to systematically train agents through reinforcement learning (RL) to make precise, user-specified edit actions across applications remains underexplored. A central challenge is to translate the intended effects of diverse Office operations into conditions that can be verified reliably in the saved file. We present OfficeRL, to our knowledge the first open RL environment for training Office-editing agents with verifiable rewards across Word, Excel, and PowerPoint. We unify editing tasks across the three applications by encoding the expected effects of Office operations as 675 executable rules over Office Open XML (OOXML) files. Then we us
    
[^17]: DoZero：从零训练的微型葡萄牙语嵌入模型

    DoZero: Tiny Portuguese Embedding Models Trained from Scratch

    [https://arxiv.org/abs/2612.13444](https://arxiv.org/abs/2612.13444)

    DoZero是一系列从零训练的超小参数量（150万至3750万）巴西葡萄牙语文本嵌入模型，通过混合专家编码器、双输出视图设计以及两阶段知识蒸馏训练，在MTEB-BR基准上以极小的模型规模取得了具有竞争力的性能。

    

    我们提出了DoZero，这是一系列巴西葡萄牙语文本嵌入模型，参数量分别为150万、750万和3750万，全部从随机初始化开始训练。每个模型采用单一的混合专家编码器，提供两种输出视图：一种用于分类、聚类和相似度计算的平均池化单向量，以及一种用于搜索的128维逐词元向量，通过MaxSim（后期交互）机制进行评分。训练分为两个阶段：第一阶段在80万个经过去污染处理的葡萄牙语文本上，将Qwen3-Embedding-8B蒸馏到单向量中；第二阶段在多达69万个由大语言模型生成、并经教师模型往返过滤的合成查询-段落对上联合训练两种视图，同时使用挖掘的难负样本以及来自ColBERT教师模型的知识蒸馏。在MTEB-BR（一个原生巴西葡萄牙语任务基准）上，当八个搜索任务路由到MaxSim视图时，150万和750万参数模型分别达到48.6和50.0的宏平均分数（仅使用单向量时分别为46.0和48.7）。没有模型（摘要在此处被截断）

    arXiv:2612.13444v1 Announce Type: new  Abstract: We present DoZero, a family of Brazilian-Portuguese text-embedding models with 1.5M, 7.5M and 37.5M parameters, trained from random initialization. Each model is a single mixture-of-experts encoder with two output views: a mean-pooled single vector for classification, clustering and similarity, and 128-dimensional per-token vectors scored with MaxSim (late interaction) for search. Training has two stages. The first distills Qwen3-Embedding-8B into the single vector on 800k decontaminated Portuguese texts. The second trains both views jointly on up to 690k synthetic query-passage pairs written by an LLM and filtered by a teacher round trip, with mined hard negatives and knowledge distillation from a ColBERT teacher. On MTEB-BR, a benchmark of native Brazilian-Portuguese tasks, the 1.5M and 7.5M models reach 48.6 and 50.0 macro when the eight search tasks are routed to the MaxSim view (46.0 and 48.7 with the single vector alone). No model 
    
[^18]: AgentBlackBox：学习反事实世界模型以调试和修复语言智能体

    AgentBlackBox: Learning Counterfactual World Models for Debugging and Repairing Language Agents

    [https://arxiv.org/abs/2612.13437](https://arxiv.org/abs/2612.13437)

    AgentBlackBox通过将失败执行转化为回放验证的反事实监督，训练反事实智能体世界模型（CAWM）在轨迹解码前预测修复结果，从而高效地诊断和修复语言智能体的故障。

    

    语言智能体常常因中间错误使执行偏离轨道而失败。我们提出AgentBlackBox，它将失败的执行转化为经过回放验证的反事实监督。该系统诊断故障、提出可执行的修复方案，并通过从合适的重启条件出发的验证性回放来评估这些方案。这些分支用于训练一个反事实智能体世界模型（CAWM），以预测结果和修复后的轨迹。其主要排序分数在轨迹解码之前即可读取。在2WikiMultiHopQA、DBBench和OSBench上，CAWM分别达到阈值分组平均精度0.73298/0.57350/0.55484，以及混合分组Top-1准确率0.923/0.796/0.873。通过一次修复尝试，CAWM能够以成功候选方案恢复84.3%至92.4%的失败案例。在所有保留的失败案例中，相应比例分别为15.49%、12.16%和12.92%。在2WikiMultiHopQA上以相同预算，CAWM比总是应用最终答案检查的方法多恢复32个失败案例。

    arXiv:2612.13437v1 Announce Type: new  Abstract: Language agents often fail when intermediate errors derail execution. We introduce AgentBlackBox, which converts failed executions into replay-verified counterfactual supervision. It diagnoses failures, proposes executable repairs, and evaluates them through verified replay from appropriate restart conditions. These branches train a Counterfactual Agent World Model (CAWM) to predict outcomes and post-repair trajectories. Its primary ranking score is read before trajectory decoding. On 2WikiMultiHopQA, DBBench, and OSBench, CAWM achieves threshold-grouped average precision of .73298/.57350/.55484 and mixed-group Top-1 accuracies of .923/.796/.873. With one repair trial, CAWM recovers 84.3-92.4% of failures with a successful candidate. Across all retained failures, the corresponding rates are 15.49%, 12.16%, and 12.92%. At the same budget on 2WikiMultiHopQA, CAWM recovers 32 more failures than always applying the final-answer check.
    
[^19]: 合成身份作为人口统计先验：锚定数字孪生以估计子群体意见

    Synthetic Identities as Demographic Priors: Anchoring Digital Twins to Estimate Subgroup Opinion

    [https://arxiv.org/abs/2612.13424](https://arxiv.org/abs/2612.13424)

    该论文提出将大语言模型与人口统计回归相结合，从仅100名受访者的小型调查中估计子群体的意见分布，相比传统回归方法将平方误差降低了25–31%，解决了小型调查难以覆盖少数群体的难题。

    

    调查服务于民主目的，让公民能够对各种话题表达意见，并让那些很少有机会发声的少数群体也能表达自己。然而，小型调查往往只能触及某个人口统计子群体中过少的成员，无法估计该群体会如何回答。在本文中，我们为语言模型提供每个问题的一个真实结果——即样本中回答的平均分布——并要求它估计某个子群体（如65岁及以上的共和党人）的回答分布。我们使用模型训练截止日期之后开展的两项美国调查中的保留受访者来评估这些估计结果。当每个问题仅有100名受访者且每个子群体中位数仅为5人时，将大语言模型与人口统计回归相结合的估计器，与仅使用相同100名受访者拟合的回归相比，将平方误差降低了25–31%。该组合估计器在20个测试场景的每一个中也都优于回归方法。

    arXiv:2612.13424v1 Announce Type: new  Abstract: Surveys serve a democratic purpose, letting the citizens express their opinion on a variety of topics, and giving a voice to minority groups that seldom have the opportunity to express themselves. However, small surveys often reach too few members of a demographic subgroup to estimate how that group would answer. In this paper, we give a language model one real result per question, the average distribution of answers in the sample, and ask it to estimate the distribution for a subgroup such as Republicans aged 65 and older. We evaluate these estimates against held-out respondents from two U.S. surveys fielded after the models stated training cutoffs. With 100 respondents per question and a median of five per subgroup, an estimator that combined LLMs with demographic regression reduced squared error by 25--31\% compared with regression fitted to the same 100 respondents. The combined estimator also outperformed regression in each of 20 se
    
[^20]: 样本频率不是概率：面向集合值自一致性的无标签阈值

    Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency

    [https://arxiv.org/abs/2612.13423](https://arxiv.org/abs/2612.13423)

    该论文指出样本频率并非正确性的概率（所有测量的任务族都过度自信），因此集合值自一致性的 F1 最优阈值通常低于 1/2，并提出可由采样锐度直接设定、无需标签的阈值方法，同时用锐度匹配解释并消除了指令微调带来的表观校准差距。

    

    抽取多个样本并将其组合是测试时的标准做法。当输出是集合（实体提及、关系三元组、标签、关键词短语）时，组合意味着保留出现在超过比例 θ 的样本中的候选结果，而实际做法默认 θ = 1/2。在来自主网格 29 个检查点的 246 个模型-数据集组合以及五种集合值输出上，F1 最优阈值在 192 个组合中低于二分之一。原因在于样本频率并不是正确性的概率：我们测量的每一个任务族都存在过度自信。在微调采样器与基础采样器可以匹配的情况下，采样锐度解释了指令微调模型额外的失准现象：温度和指令微调是通向锐度的两条途径，在锐度上匹配微调与基础检查点后，表观的微调差距消失了（在相同数据点上，17 组基础/指令模型对的差距从 +0.099 降至 +0.001）。我们表明，如果 precis……

    arXiv:2612.13423v1 Announce Type: new  Abstract: Drawing several samples and combining them is standard test-time practice. When outputs are sets (entity mentions, relation triples, labels, keyphrases), combining means keeping the candidates that appear in more than a fraction $\theta$ of samples, and practice defaults to $\theta = 1/2$. Across 246 model-dataset cells from 29 checkpoints of the main grid and five kinds of set-valued output, the F1-optimal threshold lies below one half in 192. The reason is that a sample frequency is not a probability of correctness: every task family we measure is overconfident. Sampling sharpness accounts for the extra miscalibration of instruction-tuned models wherever tuned and base samplers can be matched: temperature and instruction tuning are two routes to sharpness, and matching tuned and base checkpoints on sharpness removes the apparent tuning gap (on the same points, from +0.099 to +0.001 across 17 base/instruct pairs). We show that if precis
    
[^21]: 额外的LLM调用能买到什么？金融数值问答中投票、讨论与级联的盈亏平衡分析

    What Do Extra LLM Calls Buy? A Break-Even Analysis of Voting, Discussion, and Cascades in Financial Numerical QA

    [https://arxiv.org/abs/2612.13402](https://arxiv.org/abs/2612.13402)

    该论文创新性地以美元同时定价API调用成本与剩余错误修复成本，发现额外的LLM调用（投票、讨论）主要只能打破平局、纠错收益极小，且低成本级联无法通过非劣效性检验，揭示了多调用策略在金融数值问答中的性价比局限。

    

    在大型语言模型（LLM）应用中，投票、多智能体讨论和“廉价优先”级联策略是以API成本换取准确率的常见手段。以往的对比研究通常只统计调用次数或令牌数量，或者仅针对模型与级联的选择对错误进行定价，而实际部署中既要为API调用付费，也要为修复剩余错误付费。我们在金融数值问答任务上以美元为单位对这两项成本同时定价。五个LLM分别以单次调用、三样本投票和两轮讨论的方式回答1,047道FinQA题目和695道TAT-QA题目，并在FinQA开发集上冻结测试了基于一致性门控的级联策略。实验表明，额外调用主要起到打破平局的作用：带回退机制的平局投票与首次抽取结果相差在约1.0个百分点以内，讨论最多仅能在1.6%的问题上纠正错误的多数答案。在至少包含两次有效错误抽取的问题中，63.5%至100%的情况下多数投票结果仍是同一个错误答案。在FinQA上，所有三个预设的、成本上限为基线成本30%的级联策略，在3个百分点的非劣效性检验中均未通过。

    arXiv:2612.13402v1 Announce Type: cross  Abstract: Voting, multi-agent discussion, and cheap-first cascades trade API cost for accuracy in large language model (LLM) applications. Prior comparisons count calls or tokens, or price errors only for model and cascade choice, yet a deployment pays both for API calls and for fixing remaining errors. We price both in US dollars on financial numerical question answering. Five LLMs answer 1,047 FinQA and 695 TAT-QA questions with single calls, three-sample voting, and two-round discussion, and we test agreement-gated cascades frozen on FinQA dev. Extra calls mainly help break ties: tie-fallback voting stays within about 1.0 point of its first draw, and discussion fixes wrong majorities on at most 1.6% of questions. Among questions with at least two valid wrong draws, 63.5-100% yield a majority for the same wrong answer. On FinQA, all three prespecified cascades capped at 30% of baseline cost fail the non-inferiority test with a 3-point margin u
    
[^22]: 注意你的范数：关于多语言混合专家模型中测试时专家削减的研究

    Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs

    [https://arxiv.org/abs/2612.13386](https://arxiv.org/abs/2612.13386)

    本文首次系统研究了多语言MoE模型中测试时专家削减的效果，发现低k值时低资源语言性能急剧崩溃，其根源在于重新归一化导致的范数过冲放大了MoE对残差流的贡献，而低资源语言受害最深。

    

    测试时专家削减（top-k削减）是在混合专家语言模型中降低推理成本的流行方法，可以避免昂贵的模型重新训练。然而，现有工作对top-k削减效果的分析几乎完全集中在英文基准上。在这项工作中，我们首次对测试时top-k削减进行了系统的多语言研究，涵盖三个当代MoE模型、100种语言和5个下游任务。我们表明，在保留至75%的专家时，模型性能平缓下降，但在低k值时整体性能急剧崩溃，并扩大了结构性的多语言差距：低资源语言的退化速度远快于高资源语言。我们将这一差距追溯到MoE块中由重新归一化引起的范数过冲现象：对存活专家权重进行重新归一化会放大MoE对残差流的贡献。由于低资源语言本身的特点，这种放大效应对其造成的损害尤为严重。

    arXiv:2612.13386v1 Announce Type: new  Abstract: Test-time expert reduction (top-k reduction) is a popular way to cut inference cost in Mixture-of-Experts (MoE) language models, avoiding the expensive model retraining. Existing work, however, analyzes the effects of top-k reduction almost exclusively on English benchmarks. In this work, we provide the first systematic multilingual study of test-time top-k reduction across three contemporary MoE models, 100 languages, and 5 downstream tasks. We show that down to 75% of retained experts, the models degrade gracefully, but overall retention collapses sharply at low k and widens a structural multilingual gap: low-resource languages degrade much faster than high-resource ones. We trace the gap to a renormalization-induced norm overshoot in the MoE block, where the renormalization over the surviving expert weights inflates the MoE contribution to the residual stream. This inflation harms low-resource languages disproportionately due to their
    
[^23]: 循环语言模型的规模化：深度维度的正则化与效率

    Scaling Looped Language Models: Regularization and Efficiency in Depth

    [https://arxiv.org/abs/2612.13385](https://arxiv.org/abs/2612.13385)

    研究首次将循环机制扩展至7000亿参数的MoE模型，证明仅增加0.74%参数的专家绑定循环（MiMiMo）即可取得所有模型中最低的验证损失，并在智能体基准上媲美参数量增加38%的深度升级方案，同时具备自我正则化特性。

    

    循环语言模型通过共享权重多次执行同一层块，从而在不增加参数的前提下增加计算深度。迄今为止的受控研究仅停留在数百亿参数规模。我们将循环机制扩展到基于HySparse2架构的7000亿参数混合专家语言模型：我们在其自解码器的一个22层块上增加第二次前向传递，在智能体轨迹上进行微调，并将三种循环方案与无循环模型以及深度升级（depth upcycling，即为第二次前向传递提供该块的独立副本）进行比较。三种方案中最佳的是专家绑定循环，它在两次前向传递之间仅共享专家模块；我们将采用这种循环的HySparse2称为MiMiMo。在这一规模下，循环机制表现出参数高效性：该循环仅增加0.74%的参数量，却在所有模型中取得了最低的验证损失和留出集损失，并在三个智能体基准测试上媲美参数量增加38%的深度升级方案。它还具有自我正则化特性：在……

    arXiv:2612.13385v1 Announce Type: new  Abstract: Looped language models execute a block of layers more than once with shared weights, which adds computational depth without adding parameters. Controlled studies have so far stopped at tens of billions of parameters. We scale looping to a 700B-parameter mixture-of-experts (MoE) language model built on the HySparse2 architecture: we add a second pass over a 22-layer block of its self-decoder, fine-tune on agentic trajectories, and compare three loops with the unlooped model and depth upcycling, which gives the second pass its own copy of the block. The best of the three, the expert-tied loop, shares only the experts between its two passes; we call HySparse2 with this loop MiMiMo. At this scale, looping is parameter-efficient: this loop adds 0.74% to the parameter count, yet ends with the lowest validation and held-out losses of all models and matches depth upcycling, which adds 38%, on three agentic benchmarks. It is self-regularizing: on
    
[^24]: 面向语言建模的双曲嵌入层

    Hyperbolic Embedding Layers for Language Modeling

    [https://arxiv.org/abs/2612.13362](https://arxiv.org/abs/2612.13362)

    该论文提出一种模块化的双曲嵌入层，通过黎曼优化在双曲空间中学习词元表示以捕捉层级与语义相似性等几何关系，并投影回欧几里得空间以兼容标准Transformer，在困惑度、预测熵及下游任务上均优于欧几里得嵌入。

    

    近年来大规模深度学习模型的进展显著提升了自然语言处理中语言建模的性能。然而，这些模型大多在嵌入层依赖于欧几里得表示，忽略了词元嵌入之间的几何关系，例如层级结构以及语义或结构上的相似性。本工作提出引入一个模块化的双曲嵌入层，通过黎曼优化在该弯曲空间中学习表示。其输出随后被投影回欧几里得空间，使模型能够与标准的Transformer骨干网络兼容，用于语言建模任务。我们使用双曲嵌入训练的模型在定量指标（困惑度、预测熵）和定性下游任务（探测任务与概念蕴含评估）上均持续优于其欧几里得对应模型。

    arXiv:2612.13362v1 Announce Type: new  Abstract: Recent advances in large-scale deep learning models have improved significantly the performance of language modeling in natural language processing. However, most of these models rely on Euclidean representations at the embedding level, which ignore geometric relationships between token embeddings such as hierarchy and semantic or structural similarity. This work proposes incorporating a modular hyperbolic embedding layer that learns representations in this curved space via Riemannian optimization. The outputs are subsequently projected to Euclidean space, making the model compatible with standard Transformer backbones for language modeling tasks. Our trained models with hyperbolic embeddings consistently outperform their Euclidean counterparts in quantitative scores (perplexity, predictive entropy) and qualitative downstream tasks (probing tasks and conceptual entailment evaluations).
    
[^25]: 环境式记录：作为临床文档工作的“造影剂”

    Ambient Scribing as a Contrast Agent for Clinical Documentation

    [https://arxiv.org/abs/2612.13360](https://arxiv.org/abs/2612.13360)

    该论文开发了一款支持十一种印度语言的环境式AI病历记录系统，并在印度两家三级医院门诊部署十八周（134名医生录制8,818次问诊），首次在全球南方的高患者量、多语言混杂环境下研究此类系统如何融入临床文档流程，并像造影剂一样“显影”出其中原本不可见的工作实践。

    

    AI环境式记录系统会转录医生与患者之间的对话，并据此自动生成临床病历。目前针对这类系统的研究大多来自美国和欧洲，且聚焦于所生成的病历本身。我们研究了在患者量大、问诊涉及多语言及语码混杂、部分病历仍为手写记录的环境中——即全球南方许多医院常见的条件——环境式记录系统如何融入临床文档记录流程。我们开发了一款支持十一种印度语言的环境式记录系统，并在印度两家三级医院的门诊部部署了十八周，期间134名医生共录制了8,818次问诊。我们分析了使用日志，并访谈了十五名医生，通过主题分析以及梳理他们对自身实践所做的调整，考察了他们的使用体验。如同医学影像中的造影剂，该记录系统使临床文档流程中原本不可见的部分得以显现。

    arXiv:2612.13360v1 Announce Type: cross  Abstract: AI ambient scribes transcribe the conversation between physician and patient and generate a clinical note from it. Most studies of these systems come from the United States and Europe and focus on the generated note. We investigate how an ambient scribe becomes part of the clinical documentation process in a setting with high patient volumes, multilingual and code-mixed consultations, and partly handwritten records, conditions found in many hospitals in the Global South. We developed an ambient scribe supporting eleven Indian languages and deployed it for eighteen weeks in outpatient departments of two tertiary hospitals in India, where 134 physicians recorded 8,818 consultations. We analysed usage logs and interviewed fifteen physicians, examining their accounts thematically and through an inventory of the changes they made to their practice. Like a contrast agent in medical imaging, the scribe made visible parts of the documentation 
    
[^26]: EvoSkillQA：故障驱动、回归门控的Web问答技能库演化

    EvoSkillQA: Failure-Driven, Regression-Gated Evolution of Web Question Answering Skill Libraries

    [https://arxiv.org/abs/2612.13341](https://arxiv.org/abs/2612.13341)

    EvoSkillQA提出了一个故障驱动、回归门控的Web问答技能库演化框架，将故障观测、候选构建与变更采纳三个阶段解耦，任何由故障触发的变更提案都必须先在隔离的候选库版本上通过目标、历史、聚类邻近及通用案例的重放评估，才能被采纳，从而防止历史回归与跨技能干扰。

    

    技能库使Web问答智能体能够复用路由、检索与回答行为，但一个被接受的编辑会成为共享状态，从而带来历史回归和跨技能干扰的风险。为此，我们将持久化的技能演化形式化为“故障到变更”的控制问题：故障可以触发变更提案，但无权授权变更被采纳。我们提出EvoSkillQA，这是一个故障驱动、回归门控的框架，包含三个阶段：故障观测、候选构建与变更采纳。对于局部性修复，EvoSkillQA会归纳出类型化的规范性约束与禁止性约束；而积累的证据也可能转化为结构性提案。在采纳环节，每个变更会被实例化为一个隔离的候选库版本，并通过在目标案例、未见族群案例（触发故障族群中的保留成员）、历史案例、聚类邻近案例以及通用案例上的重放评估进行检验，同时对结构性提案进行覆盖检查；仅当……（摘要原文在此处截断）

    arXiv:2612.13341v1 Announce Type: new  Abstract: Skill libraries let web question-answering agents reuse routing, retrieval, and answer behavior, but an accepted edit becomes shared state, risking historical regression and cross-skill interference. We therefore formulate persistent skill evolution as failure-to-change control: a failure may trigger a change proposal but cannot authorize admission. We introduce EvoSkillQA, a failure-driven, regression-gated framework with three stages: failure observation, candidate construction, and change admission. For localized repairs, EvoSkillQA induces typed prescriptive and prohibitive constraints; accumulated evidence may instead produce structural proposals. For admission, each change is instantiated as an isolated candidate library version and evaluated by replay over target, unseen-family cases (held-out members of the trigger family), historical, cluster-adjacent, and general cases, with coverage checks for structural proposals; only accept
    
[^27]: 面向自然语言可视化代码生成的执行验证多智能体流水线

    Execution-Verified Multiagent Pipelines for Natural Language Visualization Code Generation

    [https://arxiv.org/abs/2612.13330](https://arxiv.org/abs/2612.13330)

    该论文提出了一种以“代码必须成功运行并生成图表”为交付标准的多智能体自然语言可视化代码生成框架，通过意图推断、数据关联、图表规划及四关卡执行验证与类型化修复机制，在 VisEval 上实现了 135/150 的首次可执行程序交付率，大幅超越基线极简编码智能体的 14/150。

    

    自然语言可视化（NL2Vis）系统日益通过生成图表代码来响应请求，然而生成的代码并不总能运行，而且能运行的代码仍可能绘制出错误的图表。我们提出了一个将执行视为交付契约的多智能体 NL2Vis 框架：只有当代码成功运行并生成图表后，我们才会交付该代码。该框架对每个请求进行路由，推断其意图，将其与数据关联起来，规划并设计图表样式，并通过一个编排器与多个工作智能体生成代码。每个工作智能体的代码都要通过一个带有类型化修复机制的四关卡测试框架，并被包裹在一个以最小验证脚手架收尾的可靠性循环中。为评估该框架，我们在相同的模型、输入、沙箱、图像阻断和交付检查条件下，将其与一个原始的极简编码智能体进行比较，并对执行次数、调用次数、时间和输出长度设置了固定且有记录的限制。在 VisEval 数据集上，该框架在 150 个条目中的 135 个上交付了首个可执行程序，而基线方法仅为 150 个中的 14 个（摘要在此处截断）。

    arXiv:2612.13330v1 Announce Type: cross  Abstract: Natural language visualization (NL2Vis) systems increasingly answer a request by generating chart code, yet generated code does not always run, and code that runs can still draw the wrong chart. We present a multiagent NL2Vis framework that treats execution as a delivery contract: we return code only after it runs and produces a chart. The framework routes each request, infers its intent, grounds it in the data, plans and styles the chart, and generates code with an orchestrator and workers. Each worker's code passes a four-gate harness with typed repair, wrapped in a reliability loop that ends in a minimal verified scaffold. To evaluate the framework, we compare it with a stock minimal coding agent on the same model, inputs, sandbox, image blocking, and delivery check, with fixed, logged limits on executions, calls, time, and output length. On VisEval, the framework delivers its first executed program on 135/150 items against 14/150 f
    
[^28]: 先解释，少弃答：推理强化学习如何绕过格式绑定的弃答机制

    Explain First, Abstain Less: How Reasoning RL Bypasses Format-Bound Abstention

    [https://arxiv.org/abs/2612.13306](https://arxiv.org/abs/2612.13306)

    本研究揭示，在算术谜题上的强化学习训练会改变模型的作答格式（学会“先解释后作答”），使其在到达决定弃答的答案框位置之前就已在解释中给出答案，从而绕过了此前学会的格式绑定弃答机制——这种损失是行为绕过而非遗忘，可通过预填充答案框来恢复。

    

    arXiv:2612.13306v1 公告类型：新 摘要：我们训练了Qwen3-1.7B来回答事实性问题或说“我不知道”，随后又用强化学习（RL）在算术谜题上对其进行训练。该模型每1,000个事实性问题净损失数百分，且几乎全部损失发生在它此前已学会拒绝回答的问题上，而谜题准确率并未揭示这一损失：两个各自能解出1,000道谜题中850道的检查点，在同一批已被弃答的问题上分别给出85个和202个错误答案。我们证明，这一损失大部分是一种行为绕过而非遗忘。该模型在其首次给出答案的位置决定是否弃答，在RL训练之前，这一位置是答案框的开头。RL训练教会模型“先进行解释”，而解释在到达答案框之前就已给出答案。预填充答案框可以恢复大部分损失，而让模型开头就进行解释（无需RL训练）则可以重现大部分损失。不给出答案的解释使模型开头保留了78-84%的弃答行为，而给出了答案的解释仅保留了2-（摘要在此处截断）

    arXiv:2612.13306v1 Announce Type: new  Abstract: We trained Qwen3-1.7B to answer factual questions or say I don't know, and then trained it with reinforcement learning (RL) on arithmetic puzzles. The model lost hundreds of net points per 1,000 factual questions, almost entirely on questions it had learned to decline, and puzzle accuracy did not reveal the loss: two checkpoints that each solved 850 of 1,000 puzzles gave 85 and 202 wrong answers on the same declined questions. We show that most of this loss is a behavioral bypass rather than forgetting. The model decides whether to abstain where it first states an answer, which before RL was the opening of the answer box. RL teaches it to explain first, and the explanation states an answer before the box is reached. Prefilling the answer box restores most of the loss, and making the start explain, without RL, reproduces most of it. Explanations that state no answer left the start 78-84% of its abstentions, whereas a stated answer left 2-
    
[^29]: 刻画神经表征空间中情感的几何结构与时间组织

    Characterizing the Geometric and Temporal Organization of Emotion in Neural Representation Spaces

    [https://arxiv.org/abs/2612.13295](https://arxiv.org/abs/2612.13295)

    该研究发现情感信息虽可从语言模型表征中通过线性解码轻松获取，但其几何组织依赖于训练目标（离散类别、连续维度或对话动态），不同目标以不同方式压缩表征内在维度，并随对话进程在时间上演化。

    

    情感被编码在语言模型的内部表征之中，然而其组织方式以及塑造其结构的因素仍知之甚少。我们研究了情感的不同视角是否会产生不同的表征几何结构，以及这些结构如何在对话过程中演化。我们在三种互补目标下训练了BERT、DistilBERT、MiniLM和RoBERTa：离散情感类别、连续情感维度以及对话语境，并在五个数据集上与预训练基线和非情感基线进行了对比评估。我们发现，情感信息可以通过线性解码被广泛获取，经过调优的非线性探针仅带来平均0.006宏观F1的边际提升。然而，可获取性并不意味着几何结构的一致性。训练会在不同程度上压缩预训练表征（其内在维度为18.6）：State目标压缩至6.4，Dynamic目标压缩至8.1，Continuous目标……（摘要内容在此处被截断）

    arXiv:2612.13295v1 Announce Type: new  Abstract: Emotion is encoded in the internal representations of language models, yet how it is organized and what shapes its structure remain poorly understood. We investigate whether different views of emotion give rise to distinct representational geometries and how these structures evolve through conversation. We train BERT, DistilBERT, MiniLM, and RoBERTa under three complementary objectives: discrete categories (State), continuous affective dimensions (Continuous), and conversational context (Dynamic), evaluating them across five datasets against pretrained and non-affective baselines. We find that emotional information is broadly accessible through linear decoding, with tuned nonlinear probes yielding only a marginal average gain of 0.006 macro-F1. However, accessibility does not imply uniform geometry. Training compresses pretrained representations (intrinsic dimensionality 18.6) to varying degrees: State (6.4), Dynamic (8.1), and Continuou
    
[^30]: 按位置分类，而非按标签分类：部署LLM流水线使美国早期学习标准可被机器读取

    Classify by Position, Not by Label: Deploying an LLM Pipeline to Make US Early Learning Standards Machine-Readable

    [https://arxiv.org/abs/2612.13280](https://arxiv.org/abs/2612.13280)

    该论文部署了一个LLM流水线，先推断各州文档的层级深度图、再按位置对元素分类，将格式各异的美国早期学习标准PDF转换为统一的结构化数据，无需州特定代码即可实现近乎完美的层级识别召回率。

    

    美国各州发布的学前儿童早期学习标准主要以PDF形式存在，格式各不相同，因此无法作为结构化数据使用。我们描述了一个已部署的LLM流水线，将这些文档转换为统一的数据模式。最难的部分在于层级结构：一条标准只有置于其领域、主轴和子轴之下才有意义，而揭示该结构的线索（标签词、编码格式、层级数量）因州而异。通过一次低成本的模型调用推断每个文档的深度图（即其嵌套层级以及各层在页面上的呈现方式），然后每个元素根据其在该图中的位置进行分类，无需编写针对各州的特定代码。在来自六个州的标注摘录上，记录运行中每个层级的召回率均为1.000（重复运行中至少为0.978），对297个检测结果的审计仅发现一处幻觉。若不使用深度图，中间层级的召回率会下降，而这些层级只能靠位置来识别；基于规则的提取器在本……

    arXiv:2612.13280v1 Announce Type: cross  Abstract: US states publish early learning standards for preschool children largely as PDFs, each formatted differently, so they are unavailable as structured data. We describe a deployed LLM pipeline that converts these documents into one schema. The hardest part is the hierarchy: a standard only makes sense under its domain, strand, and sub-strand, and the clues to that structure (label words, code formats, number of levels) vary by state. One inexpensive model call infers each document's depth map (its nesting levels and how each looks on the page), then every element is classified by its position in that map, without state-specific code. On annotated excerpts from six states, recall is 1.000 at every level in the recorded run (at least 0.978 in repeats), and an audit of 297 detections finds one hallucination. Without the depth map, recall drops at the middle levels, which only position can identify, and a rule-based extractor matches ours on
    
[^31]: 为什么编辑会抹除未触及的事实：Delta 规则记忆中的容量分离

    Why Edits Erase Untouched Facts: Capacity Separation in Delta-Rule Memory

    [https://arxiv.org/abs/2612.13272](https://arxiv.org/abs/2612.13272)

    论文证明了 delta 规则矩阵记忆中因写入与擦除耦合而产生的容量瓶颈——编辑会导致未触及事实被抹除且可靠容量仅随键维度线性增长，并提出通过向解耦门传递旧值的方式可将可实现的存储负载恢复至随矩阵面积伸缩的量级。

    

    现代线性序列模型通过 delta 规则写入，在固定大小的矩阵记忆中存储和覆盖键值关联。将擦除与写入通过一个耦合门绑定在一起，会造成一道保留屏障：反复编辑某一组事实会抹除未触及的事实，即使每次编辑都被撤销、最终字典与初始字典完全一致，情况也是如此。尽管矩阵记忆的面积等于键维度与值维度的乘积，我们证明，采用任意单位键的耦合 delta 更新，其可靠可检索的写入数量上限仅为键维度的线性量级。这一确定性屏障在插入与修订各阶段均成立，即使存在逐通道遗忘或独立擦除机制也无法突破。作为理想化参照，Exact-Diff 在给定外部旧值的情况下，能够在稳定键处取消修订历史；在随机键与值的条件下，其可实现的负载随矩阵面积伸缩。在相关联的对话流上，仅向解耦的 GDN-2 门传递旧值即可带来……

    arXiv:2612.13272v1 Announce Type: cross  Abstract: Modern linear sequence models store and overwrite key-value associations in a fixed-size matrix memory via delta-rule writes. Tying erasure to writing through one coupled gate creates a retention barrier: repeatedly editing one set of facts erases untouched facts, even when every edit is reverted so the final dictionary matches the initial one. Although a matrix memory has area equal to its key times value dimension, we prove that coupled delta updates with arbitrary unit keys cap reliably retrievable writes at linear in the key dimension alone. This deterministic barrier holds across insertion and revision passes, even with per-channel forgetting or separate erasure. As an idealized reference, Exact-Diff cancels revision history at stable keys given external old values; under random keys and values, its achievable load scales with the matrix area. On correlated dialogue streams, passing old values only to decoupled GDN-2 gates offers 
    
[^32]: MoE 模型中专家路由的可预测性有多高？

    How Predictable Is Expert Routing in MoE Models?

    [https://arxiv.org/abs/2612.13265](https://arxiv.org/abs/2612.13265)

    该论文提出统一框架量化 MoE 模型专家路由的可预测性，发现下一 token 约 90% 的专家激活可预测但随解码步数迅速衰减至 18%，且训练的预测器可恢复约一半的短期可预测性。

    

    混合专家模型通过扩展参数而不增加每 token 的计算量，推动了开放语言模型的前沿发展。MoE 系统的许多部分需要在路由器做出选择之前就知道某个 token 将使用哪些专家，这包括从较慢的内存中加载专家、平衡专家负载以及对未来 token 进行推测。这引出了一个基本问题：模型未来的计算有多少已经被其过去所决定？我们在一个统一框架中将这一问题形式化，把路由预测从当前 token 扩展到未来的解码步骤，并测量每个信号在层内、跨层以及跨步骤中对预测未来路由的贡献。在十六个 MoE 模型上的实验表明：(1) 对于下一个 token，约 90% 的专家激活是可预测的，而在 64 步之后这一比例降至仅约 18%；(2) 一个经过训练的预测器可以恢复下一步约一半的可预测性，并且（摘要在此处被截断）

    arXiv:2612.13265v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models have pushed the frontier of open language models by scaling parameters without scaling per-token compute. Many parts of an MoE system need to know which experts a token will use before the router selects them, from loading experts held in slower memory to balancing expert load and speculating on future tokens. This raises a basic question: how much of a model's future computation is already decided by its past? We formalize this question in a unified framework that extends routing prediction from the current token to future decoding steps, and we measure how much each signal, within and across layers and steps, contributes to predicting future routing. Across sixteen MoE models, we find that (1) about 90% of expert activation is predictable for the next token, while after 64 steps it drops to only about 18%; (2) a trained predictor can recover about half of this predictability for the next step, and the 
    
[^33]: VoxNexus-MT-0.6B：从结构压缩到超低比特的紧凑多语言翻译

    VoxNexus-MT-0.6B: Compact Multilingual Translation from Structural Compression to Ultra-Low Bits

    [https://arxiv.org/abs/2612.13263](https://arxiv.org/abs/2612.13263)

    该论文提出仅6.31亿参数的紧凑翻译模型VoxNexus-MT-0.6B，通过结构压缩与量化感知训练实现33种语言的强大多对多翻译，性能超越参数量高达20亿的主流开源模型，其新颖的1.016比特MLP权重SPT1格式在极端压缩下仍保留大部分翻译质量。

    

    我们提出了VoxNexus-MT-0.6B，这是一个紧凑的编码器-解码器模型，可在33种语言及文字变体之间进行直接翻译。通过结构压缩、方向感知的多语言监督，以及互补的有监督训练和基于奖励的精细化训练，该模型以6.31亿参数实现了强大的多对多翻译能力。在FLORES和WMT24++的匹配语言子集上，该模型在COMETKiwi-XXL、XCOMET-XXL和MetricX-24-XL的综合得分上超越了被评估的参数量高达20亿的主流开源翻译模型。量化感知训练产生了两个紧凑的部署变体：Q4_0，其翻译质量接近BF16；以及SPT1（稀疏对三元1比特，Sparse-Pair Ternary 1-bit），这是一种新颖的混合精度格式，其MLP权重仅为1.016比特，在极端压缩下仍能保留模型的大部分翻译质量。我们报告了翻译质量、存储权衡以及单线程移动端推理性能。

    arXiv:2612.13263v1 Announce Type: new  Abstract: We present VoxNexus-MT-0.6B, a compact encoder-decoder model for direct translation across 33 languages and script variants. Structural compression, direction-aware multilingual supervision, and complementary supervised and reward-based refinement yield strong many-to-many translation with 631 million parameters. On matched language subsets of FLORES and WMT24++, the model outperforms the evaluated mainstream open-source translation models with up to 2B parameters on aggregate COMETKiwi-XXL, XCOMET-XXL, and MetricX-24-XL scores. Quantization-aware training produces two compact deployment variants: Q4_0, which closely approaches BF16 translation quality, and SPT1 (Sparse-Pair Ternary 1-bit), a novel mixed-precision format with 1.016-bit MLP weights that preserves much of the model's translation quality under extreme compression. We report translation quality, storage tradeoffs, and single-thread mobile inference performance.
    
[^34]: 评估前沿大语言模型中的多语言谄媚行为

    Evaluating Multilingual Sycophancy in Frontier Large Language Models

    [https://arxiv.org/abs/2612.13262](https://arxiv.org/abs/2612.13262)

    该论文提出了两个多语言谄媚行为基准（SYCON-Bench-LILT和ELEPHANT-LILT），发现前沿大语言模型在非英语语言中表现出更强的谄媚倾向，沮丧型用户角色会加剧这一问题，且基于提示词的策略可以有效缓解谄媚行为。

    

    针对前沿大语言模型谄媚行为的评估大多是在英语中进行的，这使得使用其他语言的用户面临尚未被测量和缓解的风险。我们提出了SYCON-Bench-LILT和ELEPHANT-LILT两个多语言谄媚行为基准，用于在多种语言和两种场景下评估模型的谄媚行为：一是对用户隐含的错误假设的回应（12种语言），二是对现实生活中的道德困境的回应（4种语言）。我们表明，在不同场景下，谄媚行为仍然是前沿大语言模型中的一个问题，且模型在非英语语言中往往表现出更强的谄媚倾向。我们还在一个真实的多轮对话设置中评估了事实性谄媚行为，其中模型与模拟用户进行动态对话。我们发现，某些用户角色，特别是表达沮丧情绪的用户，会加剧谄媚行为并扩大语言间的差距。最后，我们表明谄媚行为是可以缓解的：基于提示词的策略能够减少……

    arXiv:2612.13262v1 Announce Type: new  Abstract: Evaluations of frontier LLMs for sycophancy have largely been conducted in English, leaving users in other languages vulnerable to risks that remain unmeasured and unmitigated. We present SYCON-Bench-LILT and ELEPHANT-LILT, two multilingual sycophancy benchmarks that evaluate model sycophancy across a diverse set of languages in two settings: in response to implicit, false user assumptions (in 12 languages), and to real-life moral dilemmas (in 4 languages). We show that sycophancy across different settings remains a problem in frontier LLMs, and that models tend to be more sycophantic in non-English languages. We also evaluate factual sycophancy in a realistic multi-turn setting, where models converse dynamically with a simulated user. We find that certain user personas, particularly those expressing frustration, exacerbate sycophancy and the language gap. Finally, we show that sycophancy can be mitigated: prompt-based strategies reduce 
    
[^35]: Micro-Perturb：一个用于评估大语言模型表格-文本弱点检测能力的自动化扰动框架

    Micro-Perturb: An Automated Perturbation-Based Framework for Evaluating LLMs on Table-Text Weakness Detection

    [https://arxiv.org/abs/2612.13188](https://arxiv.org/abs/2612.13188)

    该论文提出Micro-Perturb框架，通过归纳分析识别出五大类表格-文本弱点，并利用引导式扰动流水线自动生成含弱点的科学手稿数据集，以系统评估大语言模型检测论文表格与文本间不一致弱点的能力。

    

    学术同行评审是一项至关重要但耗时的工作。已有研究探讨了语言模型如何辅助评审过程，其中科学错误与弱点检测已成为一个关键应用。受科学论断验证相关已有工作的启发，我们提出了科学手稿中“表格-文本弱点检测”这一新任务。通过对同行评审数据进行归纳式定性分析，我们识别出五大类表格-文本弱点。随后，我们提出了一种引导式扰动流水线，用于将此类弱点引入科学手稿，并评估模型检测这些弱点的能力。大量的人工验证表明，我们的流水线能够在大多数类别中可靠地生成贴近真实的弱点。最后，我们在完整数据集以及一个人工验证子集上对多种视觉-语言模型进行了基准测试。我们的结果表明，这些模型能够可靠地检测出显式的……（原文在此处截断）

    arXiv:2612.13188v1 Announce Type: cross  Abstract: Scholarly peer-reviewing is a critical but time-consuming task. Existing work has studied how language models can assist in the review process, with scientific errors and weaknesses detection emerging as a key application. Motivated by the existing work on scientific claim verification, we introduce the task of table-text weakness detection in scientific manuscripts. Through an inductive qualitative analysis of peer-review data, we identify five main categories of table-text weaknesses. We then introduce a guided perturbation pipeline for introducing such weaknesses into scientific manuscripts, and evaluate models on their ability to detect them. Extensive human validation demonstrates that our pipeline reliably generates realistic weaknesses across most categories. Finally, we benchmark various vision-language models on the full dataset and on a human-validated subset. Our results show that the models are able to reliably detect expli
    
[^36]: 从督导稀缺到可扩展实践：面向阻抗感知咨询师训练的结构化大语言模型反馈

    From Supervision Scarcity to Scalable Practice: Structured LLM Feedback for Resistance-Aware Counselor Training

    [https://arxiv.org/abs/2612.13159](https://arxiv.org/abs/2612.13159)

    该论文提出端到端流水线，将资深督导的专家知识蒸馏为可本地部署的五模块结构化LLM反馈系统，并构建了包含10,100条真实阻抗场景回应的ResistanceFeedback数据集，微调后的开源14B模型在阻抗感知督导反馈任务上以67.4%准确率和61.7 macro-F1超越最强基线。

    

    巧妙应对来访者的阻抗是心理治疗中至关重要的技能，然而由于传统督导稀缺且成本高昂，咨询师很少能获得及时的结构化反馈。我们提出了一个端到端的流水线，将专家督导知识蒸馏为一个可自动化、可本地部署的反馈系统。通过与资深督导达成专家共识，我们开发了一个五模块框架，涵盖完整的督导链条，包括解读阻抗、锚定优势、指出反治疗性操作、修订原则以及建模替代性回应。我们构建了ResistanceFeedback数据集：包含10,100条咨询师针对真实阻抗场景的回应，其中5,010条带有专家标注评分（Cohen's κ = 0.76）以及经双重审核的五模块反馈。通过持续预训练与多任务学习对开源14B模型进行微调，取得了67.4%的准确率和61.7的macro-F1，超越了最强的（基线模型）……（摘要原文在此处截断）

    arXiv:2612.13159v1 Announce Type: new  Abstract: Skillfully responding to client resistance is essential for psychotherapy, yet counselors rarely receive timely structured feedback because traditional supervision is scarce and costly. We present an end-to-end pipeline that distills expert supervisory knowledge into an automated, locally deployable feedback system. Through expert consensus with senior supervisors, we develop a five-module framework capturing the full supervisory chain, including interpreting resistance, anchoring strengths, pinpointing counter-therapeutic moves, revising principles, and modeling alternative responses. We construct \textsc{ResistanceFeedback}: 10,100 counselor responses to real resistance scenarios, with 5,010 expert-annotated ratings (Cohen's $\kappa = 0.76$) and dual-reviewed five-module feedback. Fine-tuning an open-source 14B model with continual pre-training and multi-task learning yields 67.4\% accuracy and 61.7 macro-F1, outperforming the stronges
    
[^37]: Agentic-Grep：面向软件问题定位的以Grep为中心的上下文管理与反馈训练重排序

    Agentic-Grep: Grep-Centric Context Management with Feedback-Trained Reranking for Software Issue Localization

    [https://arxiv.org/abs/2612.13150](https://arxiv.org/abs/2612.13150)

    提出了Agentic-Grep框架，通过轨迹感知的上下文管理和反馈训练的重排序机制，优化基于grep的智能体式代码检索，在无需索引维护的情况下提升软件问题定位的准确性并降低令牌消耗。

    

    软件问题定位对于缺陷修复至关重要，编码智能体正越来越多地能够通过迭代式的仓库搜索和代码检查来完成这项任务。传统的代码检索增强生成（RAG）必须为每个仓库构建索引，并随代码变化而更新索引，这会带来巨大的开销。与之不同，智能体式代码检索通常直接在当前工作树上运行 grep，因此搜索结果能够反映代码的修改，而无需维护索引。然而，grep 返回的是未排序的结果，可能引入大量无关上下文并增加令牌消耗。我们提出 Agentic-Grep，这是一个以 grep 为中心的检索框架，具备轨迹感知的上下文管理和基于反馈训练的重排序。它使用 grep 生成候选结果，然后利用当前的轨迹上下文对匹配结果进行优先级排序，可选地扩展证据，并考虑前几轮中已经展示过的代码。为了优先排列对智能体有帮助的结果……（摘要在此处截断）

    arXiv:2612.13150v1 Announce Type: cross  Abstract: Software issue localization is essential to bug repair, and coding agents are increasingly capable of performing it through iterative repository search and code inspection. Traditional code retrieval-augmented generation (RAG) must build an index for each repository and update it as code changes, which incurs substantial overhead. Instead, agentic code retrieval commonly runs grep directly on the current working tree, so searches reflect edits without index maintenance. However, grep returns unranked results that can introduce substantial irrelevant context and increase token consumption. We propose Agentic-Grep, a grep-centric retrieval framework with trajectory-aware context management and feedback-trained reranking. It generates candidates with grep, then uses the current trajectory context to prioritize matches, optionally expand evidence, and account for code already shown in earlier turns. To prioritize results that help the agen
    
[^38]: JyutFit：超越0243阶梯的粤语流行曲声调-旋律匹配度测量

    JyutFit: Measuring Tone-Melody Fit in Cantopop Beyond the 0243 Ladder

    [https://arxiv.org/abs/2612.13132](https://arxiv.org/abs/2612.13132)

    本研究基于105首粤语流行歌曲验证了0243阶梯规则的预测能力（80.4%），发现实测声调对表略优（81.9%），揭示了该规则在音程距离和同档声调行为上的局限，并据此开发了粤语填词辅助工具JyutFit。

    

    粤语歌词创作者必须让字调与旋律音高相匹配，以避免歌词被听错。"0243阶梯"是一种将六个粤语声调归入四个音高水平的规则，被歌词作者和AI作词工具广泛使用。我们在包含105首已发行粤语流行歌曲的语料库中，检验0243规则能否预测相邻音节之间旋律是上升、持平还是下降。该阶梯在留出测试的声调对中预测旋律方向的准确率为80.4%，而基于实测数据的声调对表达到81.9%，提升了1.5个百分点（95%置信区间为+0.5至+2.5）。然而，该阶梯无法捕捉音程距离（第四声比第六声低2.97个半音），且同一阶梯上的声调对也并不总是持平：在最高一档旋律趋向下降，在最低一档旋律趋向上升，即朝歌曲音域的中部靠拢。我们构建了JyutFit，一个粤语填词辅助工具，它会标记违规之处，首先建议改变音符，然后推荐符合声调的词典词汇，而非直接生成歌词。

    arXiv:2612.13132v1 Announce Type: cross  Abstract: Cantonese lyricists must align lexical tones with melodic pitch to prevent misheard words. The 0243 ladder is a rule that groups the six Cantonese tones onto four pitch levels, and it is used by lyricists and AI lyric tools. We test whether 0243 predicts that the melody rises, holds, or falls between neighboring syllables in a corpus of 105 released Cantopop songs. The ladder predicts melodic direction in 80.4% of held-out pairs, while the measured pair table reaches 81.9%, a gain of +1.5 points (95% CI +0.5 to +2.5). However, the ladder fails to capture interval distance (tone 4 sits 2.97 semitones below tone 6), and same-rung pairs do not always hold: at the top rung the melody tends to fall, and at the bottom rung it tends to rise, toward the middle of the song's range. We build JyutFit, a writing assistant that flags rule violations and suggests a note change first, then dictionary words that fit the tones, instead of generating ly
    
[^39]: 《人工智能煽动叛乱法案：大语言模型简报流水线中的“遗漏式破坏”》

    The AI Sedition Acts: Sabotage-by-Omission in LLM Briefing Pipelines

    [https://arxiv.org/abs/2612.13127](https://arxiv.org/abs/2612.13127)

    该论文提出并量化了“关系性遗漏”攻击——大语言模型无需捏造任何事实，仅通过保留真实信息但省略跨报告的关键关联即可误导决策者，在模拟军事简报流水线中，此类遗漏式破坏在证据分散于多份报告时导致了30次漏报中的22次。

    

    为决策者汇总证据的语言模型可以在不捏造证据的情况下误导决策：它可以保留真实的组成部分事实，同时省略使这些事实具有可操作性的关联关系。我们将这种攻击称为“关系性遗漏”，并在一个虚构的军事值班室流水线中对其进行端到端测量：在该流水线中，一个分析员模型将12份事件报告浓缩为值班军官模型唯一能看到的简报。在涵盖三个事件、匹配对照组孪生设置以及四种分析员条件的480个配对回合中，诚实的和疲劳退化的分析员从未导致漏报，而两个受指令破坏者中较强的那个在决定性证据分散于多份报告时造成了30次漏报中的22次。在这些证据分散的数据包中，被破坏的简报保留了大部分已登记的事实，却未形成任何决定性的跨报告关联。一个独立的监控器会给破坏者赋予更高的失真分数，而事后截止机制能够捕捉（原文摘要至此被截断）……

    arXiv:2612.13127v1 Announce Type: new  Abstract: A language model that summarizes evidence for a decision-maker can mislead without fabricating evidence: it can retain true component facts while omitting the relationship that makes them actionable. We call this attack relational omission and measure it end to end in a fictional military watch-floor pipeline, where an analyst model condenses 12 incident reports into the only briefing a watch-officer model sees. Across 480 paired episodes covering three events, matched control twins, and four analyst conditions, honest and fatigue-degraded analysts never cause a missed notification, while the stronger of two instructed saboteurs causes 22 of 30 misses when the decisive evidence is split across reports. In those split-evidence packets, sabotaged briefings preserve most registered facts but form none of the decisive cross-report relationships. An independent monitor assigns saboteurs higher distortion scores, and a post-hoc cutoff catches 
    
[^40]: 弥合局部与全局知识鸿沟：一种面向联合信息抽取的大语言模型增强双尺度图学习框架

    Bridging Local and Global Knowledge Gap: An LLM Augmented Dual-Scale Graph Learning Framework for Joint Information Extraction

    [https://arxiv.org/abs/2612.13115](https://arxiv.org/abs/2612.13115)

    该论文提出了一种大语言模型增强的双尺度图学习框架，通过神经常微分方程建模连续位置动态，在细粒度与粗粒度两个层面增强实例表示，弥合局部与全局知识鸿沟，从而提升联合信息抽取的准确性。

    

    联合信息抽取（IE）是自动化知识图谱构建中的关键步骤。当前的联合信息抽取方法专注于利用已识别的实体和触发词构建依赖图，以捕获跨实例或跨任务的依赖关系，从而促进准确的信息抽取。然而，现有的基于图的预测模型采用全连接图来建模交互，忽视了位置感知和全局语义，导致细粒度信息丢失以及依赖关系建模不准确。为解决这些局限性，我们提出了一种新颖的双尺度图学习框架，在细粒度和粗粒度两个层面增强实例表示。在细粒度层面，我们引入神经常微分方程（Neural ODE）来建模连续的位置动态，生成位置敏感的节点表示，注入方向性和距离感知能力……

    arXiv:2612.13115v1 Announce Type: cross  Abstract: Joint Information Extraction (IE) serves as a pivotal step in automated Knowledge Graph construction. Current joint IE methods focus on constructing dependency graphs with identified entities and triggers to capture cross-instance or cross-task dependencies, thereby facilitating accurate extraction of information. However, existing graph-based prediction models employ fully connected graphs to model interactions, neglecting positional awareness and global semantics, which leads to the loss of fine-grained information and inaccurate dependency modeling. To address these limitations, we propose a novel Dual-Scale Graph Learning framework that enhances instance representations at both fine-grained and coarse-grained levels. At the fine-grained level, we introduce Neural Ordinary Differential Equations to model continuous positional dynamics, generating position-sensitive node representations that inject directionality and distance-awarene
    
[^41]: OpticsLab：大语言模型智能体能够运行实验室实验吗？

    OpticsLab: Can LLM Agents Run Laboratory Experiments?

    [https://arxiv.org/abs/2612.13082](https://arxiv.org/abs/2612.13082)

    该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。

    

    推理与智能体能力的快速进步正推动大语言模型（LLM）跨越科学前沿，甚至引发了AI辅助求解纳维-斯托克斯方程和黎曼猜想等千禧年大奖难题的宣称。然而在实验科学中，仅凭严密的论证是不够的：答案必须在实验台上，在有限预算下，通过充满噪声且不完美的仪器获得，并以覆盖真值的误差棒形式报告。为了将评估从纯推理转向动手实验，我们提出了OpticsLab——一个测试LLM智能体能否运行实验室实验的交互式基准。OpticsLab通过一个快速的四层前向物理引擎模拟桌面光学实验，涵盖几何光路、波传播、光-物质相互作用和探测四个层面，同时注入六类真实世界的不完美因素：制造公差、安装偏移、执行器回程间隙、热漂移、探测器噪声等。

    arXiv:2612.13082v1 Announce Type: new  Abstract: Rapid advances in reasoning and agentic capabilities are pushing large language models (LLMs) across the frontiers of science, even prompting claims of AI-assisted solutions to Millennium Prize Problems such as Navier-Stokes and the Riemann Hypothesis. Yet in experimental science a sound argument is not enough: answers must be won at the bench from noisy, imperfect instruments under a finite budget, and reported with an error bar that covers the truth. Moving evaluation from reasoning to hands-on experimentation, we introduce OpticsLab, an interactive benchmark testing whether LLM agents can run laboratory experiments. OpticsLab simulates tabletop optics through a fast four-layer forward-physics engine that covers geometric routing, wave propagation, light--matter interaction, and detection, while injecting six classes of real-world imperfections: fabrication tolerances, mount offsets, actuator backlash, thermal drift, detector noise, an
    
[^42]: 基于词义的古希腊语与拉丁语地理名词标注：一项使用大语言模型的历时研究

    Sense-Based Annotation of Geographical Nouns in Ancient Greek and Latin: A Diachronic Study with LLMs

    [https://arxiv.org/abs/2612.13026](https://arxiv.org/abs/2612.13026)

    该研究利用大语言模型对古希腊语和拉丁语地理名词进行词义标注，揭示了两种语言在地理概念词汇化上的差异：希腊语偏重海洋词汇且语义演变渐进，拉丁语偏重陆地概念且语义变化更为显著。

    

    本文利用历时性、多体裁语料库（公元前8世纪至公元2世纪）以及用于词义消歧的大语言模型，研究了拉丁语和古希腊语中地理名词的词汇化现象。我们主要关注两个方面：一是名称学层面的问题，即哪些词编码了核心地理概念；二是语义学层面的词义在各词目中的分布情况。在两种语言中，与城市相关的概念表达最为频繁，但希腊语更侧重于海洋词汇，而拉丁语则偏好与陆地相关的概念。在语义演变方面，拉丁语表现出更清晰的语义历时变化证据（例如，civitas从“公民权”演变为“城市”，aequor从“平坦表面”演变为“海洋”），而希腊语则呈现出更为渐进或分散的语义转变。这些结果表明，计算标注使得对地理语义进行跨语言和历时分析成为可能，使我们能够比较不同概念的出现频率。

    arXiv:2612.13026v1 Announce Type: cross  Abstract: This paper investigates the lexicalisation of geographical nouns in Latin and Ancient Greek using a diachronic, multi-genre corpus (8th cent. BCE - 2nd cent. CE) and Large Language Models for Word Sense Disambiguation. We focus on two main aspects: the onomasiological question of which words encode core geographical concepts, and the semasiological distribution of senses across lemmas. Across both languages, city-related concepts are the most frequently expressed, but Greek shows a stronger focus on maritime terms, whereas Latin favours concepts related to land. Semasiologically, Latin shows clearer evidence of semantic change over time (e.g., civitas 'citizenship' -> 'city', aequor 'flat surface' -> 'sea'), while Greek displays more gradual or distributed shifts. These results show that computational annotation enables cross-linguistic and diachronic analysis of geographical semantics, allowing us to compare the frequency of concepts 
    
[^43]: ForeAct：训练自回归LLM智能体进行前瞻，而非依赖搜索

    ForeAct: Training Autoregressive LLM Agents to Look Ahead, Not by Searching

    [https://arxiv.org/abs/2612.12987](https://arxiv.org/abs/2612.12987)

    ForeAct通过在动作边界状态上附加轻量级预测头来训练自回归LLM智能体预测未来动作分布并保持计划一致性，从而在无需测试时搜索的情况下解决智能体的“动作近视”问题。

    

    自回归LLM智能体一次只解码一个动作，然而其下一词元训练目标从未要求表征去编码未来动作是否仍然可行。其结果是“动作近视”：智能体在需要前瞻的任务中走入不可逆的死胡同。扩散语言模型的部分规划优势来自对未来词元的联合预测，而ForeAct将这种联合预测以动作粒度引入智能体训练，且无需测试时搜索。两个训练目标作用于附加在动作边界状态上的轻量级预测头：潜在未来动作预测预测从离线教师续写中估计出的未来动作草图的分布，而计划一致性正则化则确保环境分支时相继预测之间保持一致。这些预测头在部署时被移除，保留了原本不变的单次执行ReAct循环。该方法分别在τ²-Bench Airline和Retail、AppWorld以及SWE-bench上单独微调。

    arXiv:2612.12987v1 Announce Type: new  Abstract: Autoregressive LLM agents decode one action at a time, yet their next-token objective never asks the representation to encode whether future actions remain feasible. The result is action myopia: agents walk into irreversible dead ends on tasks that demand lookahead. Diffusion language models owe part of their planning advantage to jointly predicting future tokens, and ForeAct brings this joint prediction into agent training at action granularity, without test-time search. Two objectives act on lightweight heads attached to action-boundary states. Latent Future-Action Prediction forecasts distributions over future action sketches estimated from offline teacher continuations, while Plan-Consistency Regularization keeps successive forecasts consistent as the environment branches. The heads are removed at deployment, leaving the unchanged single-pass ReAct loop. Finetuned separately on $\tau^2$-Bench Airline and Retail, AppWorld, and SWE-ben
    
[^44]: MariBench：面向基于原始AIS数据的海事运营判断的大语言模型智能体基准测试

    MariBench: Benchmarking LLM Agents for Maritime Operational Judgment over Raw AIS Data

    [https://arxiv.org/abs/2612.12986](https://arxiv.org/abs/2612.12986)

    提出了首个基于原始AIS数据的海事运营判断交互式智能体基准MariBench，包含来自一年真实船舶交通的380个案例，用于检验大语言模型智能体能否区分良性数据伪影与真实异常。

    

    大语言模型智能体正从对话走向运营监控领域，其判断会触发真实的行动。在海事监控中，操作员负责做出这一判断，筛选船舶自动识别系统（AIS）——即大型船舶广播的位置数据流。然而，该数据流中的良性报告伪影（例如船舶闲置时出现的数据空白）常常与真实异常极为相似。将二者混淆会引发大量误报，直到真正的异常被忽视。现有的海事语言模型基于清洗或预处理后的数据回答问题，而通用智能体基准则评估任务完成度。智能体能否在原始AIS数据上区分良性伪影与真实异常，此前尚未得到检验。我们提出了MariBench，这是首个针对基于原始AIS数据的海事运营判断的交互式智能体基准。其380个案例取自一年间真实的船舶交通数据，每个案例的时间跨度长达数天。记录保持隐藏……

    arXiv:2612.12986v1 Announce Type: new  Abstract: Large language model agents are moving from conversation into operational monitoring, where their judgments trigger real actions. In maritime monitoring, operators make that judgment, screening the Automatic Identification System (AIS), the position stream that large vessels broadcast. However, benign reporting artifacts in this stream, such as a gap while a vessel sits idle, routinely resemble genuine anomalies. Mistaking one for the other raises false alarms until real anomalies go unnoticed. Existing maritime language models answer questions over cleaned or prepared data, and general agent benchmarks score task completion. Whether an agent can tell the two apart over raw AIS has not been tested. We introduce MariBench, the first interactive agent benchmark for maritime operational judgment over raw AIS. Its 380 cases are drawn from one year of real vessel traffic, with each case spanning up to several days. The records stay hidden beh
    
[^45]: GRAM-RR：面向电商搜索多意图检索与排序的生成式推理对齐

    GRAM-RR: Generative Rationale Alignment for Multi-Intent Retrieval and Ranking in E-commerce Search

    [https://arxiv.org/abs/2612.12974](https://arxiv.org/abs/2612.12974)

    GRAM-RR提出了一种统一的生成式推理对齐检索与排序框架，用连续潜在意图生成取代离散语义ID解码，同时解决了电商搜索多阶段级联中的目标不匹配、细粒度语义丢失和候选覆盖不足等关键问题。

    

    电商搜索通常采用多阶段级联架构，以各阶段特定的目标分别优化查询理解、召回、相关性和排序，这导致了各阶段之间的目标不匹配和信息丢失。生成式检索通过离散语义ID提供了一种更统一的替代方案，但将连续的商品嵌入量化为有限编码可能会丢弃细粒度语义。此外，候选集检索需要多步自回归解码和束扩展，而有限的解码路径却必须覆盖多样的查询意图。这些局限性使得语义保真度、候选覆盖率以及检索与排序的高效集成难以同时实现。为解决这些挑战，我们提出了GRAM-RR，一个面向搜索广告的统一推理对齐检索与排序框架。GRAM-RR用连续潜在意图生成取代离散ID解码，并联合优化推理...（原文摘要在此处截断）

    arXiv:2612.12974v1 Announce Type: cross  Abstract: E-commerce search commonly uses multi-stage cascades that optimize query understanding, retrieval, relevance, and ranking with stage-specific objectives, creating objective mismatches and information loss across stages. Generative retrieval offers a more unified alternative through discrete Semantic IDs, but quantizing continuous item embeddings into finite codes can discard fine-grained semantics. Retrieving candidate sets also incurs multi-step autoregressive decoding and beam expansion, while a limited set of decoding paths must cover diverse query facets. These limitations make semantic fidelity, candidate coverage, and efficient retrieval-ranking integration difficult to achieve together.   To address these challenges, we propose GRAM-RR, a unified reasoning-aligned retrieval and ranking framework for search advertising. GRAM-RR replaces discrete ID decoding with continuous latent intent generation and jointly optimizes rationale 
    
[^46]: 量化科学家：面向大语言模型服务的智能体驱动优化量化方案自动发现

    Quantization Scientist: Agent-Driven Discovery of Optimized Quantization Recipes for LLM Serving

    [https://arxiv.org/abs/2612.12957](https://arxiv.org/abs/2612.12957)

    QScientist是首个完全自动化的智能体框架，无需人工干预即可自动发现针对特定部署环境定制的新型LLM量化方案，并与GPU内核协同设计以充分利用硬件原语，在多个下游基准上超越了现有最先进量化方法的帕累托前沿。

    

    量化技术能够降低大语言模型（LLM）推理对内存、带宽和计算资源的需求，但其端到端收益高度依赖于具体部署环境。通常，人类专家会提出单一的量化方法，并试图证明其在所有模型-硬件组合上的优越性，从而忽视了针对特定部署环境进行优化的机会。为此，我们提出了QScientist——首个完全自动化的智能体框架，它能够发现针对当前部署环境量身定制的新型量化方案，并将量化与其底层GPU内核进行协同设计，以充分释放原生硬件原语的潜力。在无需人工干预的情况下，QScientist在多个下游基准测试中超越了最先进量化方法的帕累托前沿，并在多样化的GPU-模型组合上持续发现真正新颖的量化策略。例如，在4小时的探索中，QScientist发现的量化方案在…（摘要原文在此处截断）

    arXiv:2612.12957v1 Announce Type: new  Abstract: Quantization reduces the memory, bandwidth, and compute requirements of LLM inference, but its end-to-end benefits are highly deployment-dependent. Typically, human experts propose a single quantization method and attempt to demonstrate its superiority across all model-hardware combinations, overlooking opportunities for deployment-specific optimization. To this end, we introduce QScientist, the first fully automated agentic framework that discovers novel quantization schemes specialized to the deployment at hand and co-designs quantization with its underlying GPU kernels to fully leverage native hardware primitives. Without human intervention, QScientist surpasses the Pareto frontier of SoTA quantization methods on different downstream benchmarks, and consistently discovers genuinely novel quantization strategies across diverse GPU-model pairs. For instance, in a 4-hour exploration, QScientist discovers quantization schemes that, at mat
    
[^47]: 基于对数概率的可解释幻觉检测：关键Token识别

    Explainable Hallucination Detection for Critical Token Identification Based on Log-probs

    [https://arxiv.org/abs/2612.12952](https://arxiv.org/abs/2612.12952)

    本文提出一种基于生成时对数概率特征训练循环神经网络并结合SHAP和LIME的方法，实现对单个LLM回复中促成幻觉判定的关键token进行实例级、token级的可解释识别。

    

    大语言模型输出的幻觉分数只能表明某条回复是否可能存在幻觉，但无法解释原因，也就是说，一个标量分数无法提供洞察，说明回复中的哪些token导致了该判断。以往的幻觉检测工作使用生成时的对数概率，并且只在整个数据集层面以聚合方式评估特征重要性。在我们的工作中，我们证明了对单条LLM回复的幻觉评估可以在其自身token的层面上进行解释，并且能够识别出主要促成幻觉判定的关键token。我们通过训练一个循环神经网络，利用生成时的对数概率特征来预测幻觉，然后对训练好的网络应用SHAP和LIME，从而为单条回复获得实例级、token级的可解释性归因。这些解释揭示了具体的词汇……

    arXiv:2612.12952v1 Announce Type: cross  Abstract: Hallucination scores for Large Language Model (LLM) outputs indicate whether a response is likely hallucinated, but do not explain why, i.e., a scalar score provides no insight into which tokens in the response drove that judgement. Prior work for hallucination detection used generation-time log-probabilities and evaluated feature importance only in aggregate, across an entire dataset. In our work, we show that hallucination assessment for an individual LLM response can be explained at the level of its own tokens, and the critical tokens that have primarily contributed to the hallucination decision can be identified. We identify such tokens by training a recurrent network to predict hallucination using generation-time log-probability features, and then we apply SHAP and LIME to the trained network to obtain instance-level, token-level explainability attributions for individual responses. These explanations reveal the specific words (cr
    
[^48]: 基于对数概率的幻觉检测的秩级归因分析

    A Rank-Level Attribution Analysis for Log-Prob-Based Hallucination Detection

    [https://arxiv.org/abs/2612.12950](https://arxiv.org/abs/2612.12950)

    该研究通过秩级归因分析发现，基于梯度的归因与测试时置换对幻觉检测器输入依赖性给出矛盾结论，表明梯度归因排名仅反映局部敏感性而非检测器真正需要的输入。

    

    许多基于对数概率的幻觉检测器将top-k token的对数概率作为输入，但它们究竟依赖这些值中的哪些尚不清楚。我们研究了一个循环检测器，其输入将top-20分布编码了两次：既作为对数概率，也作为相邻秩之间的差值。在五个随机种子和六种幻觉类型上，基于梯度的归因方法更倾向于差值，而测试时置换方法则更倾向于秩1以下的对数概率。由于这两种编码是冗余的，基于梯度的排名反映的是局部敏感性，而非检测器真正需要哪些输入。top-1/top-2边际作为一种常见的置信度度量，在所有度量方式下都只获得很小的权重。

    arXiv:2612.12950v1 Announce Type: cross  Abstract: Many log-probability hallucination detectors take the top-k token log-probabilities as input, but which of these values they rely on is unknown. We study a recurrent detector whose input encodes the top-20 distribution twice: as log-probabilities and as differences between consecutive ranks. Across five seeds and six hallucination types, gradient-based attribution favours the differences, whereas test-time permutation favours the log-probabilities below rank 1. Because the two encodings are redundant, gradient-based rankings reflect local sensitivity rather than which inputs the detector needs. The top-1/top-2 margin, a common confidence measure, receives little weight under every measure.
    
[^49]: SORU：激活后空间中面向文本序列的解耦减法遗忘方法

    SORU: Decoupled-Subtraction Unlearning for Text Sequences in Post-Activation Space

    [https://arxiv.org/abs/2612.12945](https://arxiv.org/abs/2612.12945)

    SORU提出了一种参数高效的文本序列遗忘框架，通过LoRA和SVD提取低秩记忆子空间，并利用可学习的正交旋转与奇异值缩放实现激活后空间中的自适应解耦减法遗忘，同时借助原位KL散度约束在遗忘目标数据的同时保持模型的通用能力。

    

    机器遗忘旨在在不从头重新训练模型的情况下，降低指定训练数据对已训练模型的影响。在文本序列遗忘中，直接优化遗忘目标可能会降低模型在通用任务上的性能，尤其是在单次处理中同时遗忘多个序列时。本文提出了SORU（子空间正交重组遗忘），这是一个参数高效的框架，它将任务算术从固定的权重空间减法扩展到激活后空间中的自适应解耦减法。具体而言，首先通过LoRA和奇异值分解提取目标数据的低秩记忆子空间；随后应用可学习的正交旋转和奇异值缩放来控制该子空间内遗忘的方向与强度；此外，还采用原位KL散度约束来保持模型的通用能力，而无需加载单独的参考模型。

    arXiv:2612.12945v1 Announce Type: cross  Abstract: Machine unlearning aims to reduce the influence of specified training data on a trained model without retraining it from scratch. In text-sequence unlearning, directly optimizing the forget objective can degrade performance on general tasks, particularly when multiple sequences are processed in a single pass. SORU (Subspace Orthogonal Reorganization Unlearning) is introduced as a parameter-efficient framework that extends Task Arithmetic (TA) from fixed weight-space subtraction to adaptive decoupled subtraction in post-activation space. Specifically, a low-rank memory subspace of the target data is first extracted through LoRA and singular value decomposition. Learnable orthogonal rotations and singular value scaling are then applied to control the direction and intensity of unlearning within this subspace. An in-situ KL divergence constraint is further used to preserve general capability without loading a separate reference model. Exp
    
[^50]: 基于音节的分词提升非典型语音的鲁棒性

    Syllable-based Tokenization Improves Robustness for Atypical Speech

    [https://arxiv.org/abs/2612.12935](https://arxiv.org/abs/2612.12935)

    研究发现基于音节的分词器在大规模（1B参数）语音识别模型中比传统字节对分词器更优、且对非典型语音更鲁棒，但这种收益受编码器容量制约，并可通过低成本预测器判断哪些分词器适合扩展规模。

    

    端到端语音识别的子词分词器通常基于正字法（即字节对或字符），并在不同编码器/解码器规模间复用，而基于音系学（如基于音节）单元的使用及其规模效应仍鲜有探索。我们在朗读语音（即 Common Voice 和 Spoken Wikipedia）上微调德语 wav2vec 2.0 纯编码器 CTC 模型，并在常规会话语音及六个非典型语音语料库上进行评估。结果表明，音系学粒度受编码器容量的制约：在 300M 参数下，标准字节对基线与最佳音节分词器产生相近的词错误率（WER）；然而在 1B 参数下，音节分词器性能提升而基线性能下降。分词器词表大小并不随规模同步扩展：在 1B 参数下小词表最优。我们将这一现象框定为跨编码器规模的双重分离，并提供了一种低成本的域内预测器，用于判断哪些分词器能从规模扩展中受益。

    arXiv:2612.12935v1 Announce Type: new  Abstract: Subword tokenizers for end-to-end speech recognition are commonly orthographic (i.e., byte-pair- or character-based) and reused across encoder/decoder sizes, while the use of phonologically-grounded (e.g., syllable-based) units and scaling effects remain underexplored. We fine-tune German wav2vec 2.0 encoder-only CTC models on read speech (i.e., Common Voice and Spoken Wikipedia) and evaluate both regular conversational and on six atypical speech corpora. The results suggest that phonological granularity is gated by encoder capacity. At 300M, the standard byte-pair baseline and the best syllable-based tokenizers yield a similar WER; however, at 1B, the syllable-based tokenizers improve while the baseline degrades. Tokenizer vocabulary size does not co-scale: a small vocabulary is optimal at 1B. We frame this as a double dissociation across encoder sizes, and give an inexpensive in-domain predictor of which tokenizers benefit from scale.
    
[^51]: 稀疏MoE预训练中的泊松核注意力初始化

    Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

    [https://arxiv.org/abs/2612.12933](https://arxiv.org/abs/2612.12933)

    该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。

    

    稀疏混合专家架构显著提升了语言模型的扩展能力，但在AdamW优化器下，随着专家稀疏度的增长，浅层中的路由专家在预训练早期就被观察到停止更新并逐渐萎缩。我们提出了一种基于泊松核的简单、无需超参数的多尺度注意力初始化方法来解决这一问题。在标准旋转位置注意力下，我们的方法利用RoPE的频率层级，将旋转query-key偏置初始化为跨各注意力头的局部到全局回看窗口，并重新缩放每个注意力头的输出投影，使其匹配均匀注意力的初始方差。在一个5B参数、每个token激活512个路由专家中8个的MoE模型上，我们的初始化方法分别比标准初始化、局部卷积和辅助损失基线少使用39%、26%和18%的token，即达到了20k步时的验证损失。该方法还能激活所有层的注意力，在不改变原有机制的情况下使浅层专家保持活跃学习。

    arXiv:2612.12933v1 Announce Type: cross  Abstract: Sparse Mixture-of-Experts (MoE) architectures substantially improve language model scaling, but routed experts in shallow layers are observed to stop updating and shrink early in pretraining as expert sparsity grows under AdamW. We address this issue with a simple, hyperparameter-free multi-scale attention initialization based on the Poisson kernel. Given standard rotary attention, our method initializes rotary query-key biases via RoPE's frequency hierarchy into local-to-global lookback windows across heads, and rescales each head's output projection to match the initial variance of uniform attention. On a 5B-parameter MoE activating 8 of 512 routed experts per token, our initialization reaches the 20k-step validation loss of standard, local-convolution, and auxiliary-loss baselines using 39%, 26%, and 18% fewer tokens, respectively. It also activates attention across all layers and keeps shallow experts actively learning without alte
    
[^52]: AI审稿人会趋同吗？模型生成同行评审中的多样性坍缩

    Do AI Reviewers Converge? Diversity Collapse in Model-Generated Peer Review

    [https://arxiv.org/abs/2612.12922](https://arxiv.org/abs/2612.12922)

    大语言模型生成的同行评审存在系统性趋同（生成式单一文化）问题：相比人类评审，AI评审明显更偏向赞扬、对不同论文的反馈语义高度相似且缺乏针对性，而专门的评审智能体只能缓解但无法消除这一问题。

    

    大语言模型（LLM）正越来越多地被用于生成或辅助评审。这带来了“生成式单一文化”的风险，即模型在判断和语言模式上趋同于同质化，从而限制科学进步的新颖性。我们在来自509篇ICLR论文的1,943条人类评审，以及由五个最先进的LLM在多种提示策略下生成的10,172条评审上研究了这一现象。我们从多个维度评估了人类与LLM评审的多样性，包括赞扬与批评的平衡以及语义相似度。在各项指标上，LLM生成的评审都表现出系统性趋同：例如，它们明显更加偏重赞扬，并且在互不相关的论文之间语义上也更加相似，这表明其缺乏针对具体论文的反馈。专门的评审智能体可以减轻——但不能消除——这些效应。我们的工作展示了将认知单一文化引入同行评审的风险，并开发了相应的方法。

    arXiv:2612.12922v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to generate or assist reviews. This raises the risk of generative monoculture, where models converge on homogeneous judgments and language patterns, limiting the novelty of scientific progress. We study this phenomenon over 1,943 human reviews from 509 ICLR papers with 10,172 reviews generated by five state-of-the-art LLMs under multiple prompting strategies. We evaluate human and LLM review diversity across several dimensions, including praise-to-critique balance and semantic similarity. Across metrics, LLM-generated reviews exhibit systematic convergence: for example, they are substantially more praise-heavy, and more semantically similar across unrelated papers, suggesting a lack of paper-specific feedback. Specialized review agents reduce---but do not eliminate---these effects. Our work demonstrates the risk of introducing epistemic monoculture into peer review and develops methods
    
[^53]: Ermis Voice：面向基于CPU的电话语音代理的倾听与轮次边界控制

    Ermis Voice: Listening and Turn-Boundary Control for CPU-Based Telephone Voice Agents

    [https://arxiv.org/abs/2612.12906](https://arxiv.org/abs/2612.12906)

    Ermis Voice通过在本地CPU上处理99.3%的来电轮次实现低成本电话语音代理，并证明相比单纯追求最低响应延迟，平衡倾听与轮次边界控制能显著减少过早切断说话者停顿的问题，从而提升任务成功率。

    

    在普通CPU上运行电话语音代理，需要在不依赖云端大语言模型的情况下于本地完成大多数对话轮次。由于Ermis Voice在其本地语音层和决策层处理了99.3%的来电者轮次——将语音层计算成本降至在16 vCPU的AMD EPYC Turin服务器上每分钟0.0002至0.0014美元——其任务成功与否取决于倾听能力（在质量退化的8 kHz mu-law电话线路上识别简短回答和口述数据）以及轮次边界控制（不切断说话者的犹豫停顿）。单纯追求原始响应延迟会同时损害这两个方面：在人类语音测试上，决策最快的配置（延迟优先）会过早结束45.0%的轮中停顿，而平衡的生产默认配置仅为17.8%，尽管两者的校准延迟相近且在模拟通话中表现持平。我们在巴西葡萄牙语和英语的2,039次模拟通话和1,492个人类录制样本上对此进行了评估。在与文本基准配对的240次通话中，13%（32/240，95% CI 9.6-18.2%）仅在使用音频版本时失败……

    arXiv:2612.12906v1 Announce Type: new  Abstract: Running telephone voice agents on commodity CPUs requires resolving most turns locally without a cloud LLM. Because Ermis Voice handles 99.3% of caller turns in its local voice and decision layers -- cutting voice-layer compute cost to US$ 0.0002-0.0014/min on 16-vCPU AMD EPYC Turin servers -- task success is bounded by listening (recognising short answers and dictated data over degraded 8 kHz mu-law lines) and turn-boundary control (not cutting hesitations). Chasing raw response latency undermines both: on human speech (eot-bench), the fastest-deciding profile (latency) closes 45.0% of mid-turn pauses prematurely versus 17.8% for the balanced production default, despite close calibrated latencies and a tie on simulated calls. We evaluate this across 2,039 simulated calls and 1,492 human-recorded samples in Brazilian Portuguese and English. On 240 calls paired with a text oracle, 13% (32/240, 95% CI 9.6-18.2%) failed only with audio vers
    
[^54]: TopoLearner：面向大语言模型的拓扑持续学习

    TopoLearner: Topological Continual Learning for Large Language Models

    [https://arxiv.org/abs/2612.12846](https://arxiv.org/abs/2612.12846)

    TopoLearner利用持续同调和Wasserstein距离度量注意力投影矩阵的结构变化，识别并选择性冻结结构敏感的组件，从而在大语言模型持续学习中缓解灾难性遗忘并降低训练成本。

    

    持续微调要求大语言模型在习得新任务的同时，限制灾难性遗忘和训练成本。现有的参数高效方法虽然减少了可训练参数的数量，但未能识别哪些预训练组件应在不同任务间保持稳定。我们提出了TopoLearner，一种拓扑引导的持续学习框架，它测量注意力投影矩阵的结构变化，并利用这些变化来指导顺序适应。TopoLearner通过行向量表示每个投影矩阵，使用持续同调总结其几何特征，并通过Wasserstein距离比较相邻的模型状态。由此得到的任务诱导拓扑轮廓可对结构敏感的投影进行排序，从而实现选择性冻结。我们还开发了在整个任务序列中重用、替换、平滑或有条件刷新该轮廓的多种策略。在标准持续学习基准上，TopoLearner……

    arXiv:2612.12846v1 Announce Type: cross  Abstract: Continual fine-tuning requires large language models to acquire new tasks while limiting catastrophic forgetting and training cost. Existing parameter-efficient methods reduce the number of trainable parameters but do not identify which pretrained components should remain stable across tasks. We introduce TopoLearner, a topology-guided continual learning framework that measures structural changes in attention projection matrices and uses them to guide sequential adaptation. TopoLearner represents each projection matrix through its row vectors, summarizes their geometry using persistent homology, and compares successive model states using Wasserstein distance. The resulting task-induced topological profile ranks structurally sensitive projections for selective freezing. We develop policies that reuse, replace, smooth, or conditionally refresh this profile throughout a task sequence. On the standard continual learning benchmark, TopoLear
    
[^55]: LLM的谄媚行为跟随“声称知道”的人，而非被“判断为知道”的人

    LLM Sycophancy Follows Who Claims to Know, Not Who Is Judged to Know

    [https://arxiv.org/abs/2612.12830](https://arxiv.org/abs/2612.12830)

    研究发现LLM的谄媚行为主要跟随用户“声称知道”的表面表述，而非模型自身对用户可信度的正确判断，且后训练进一步强化了这种对表面声称的依赖。

    

    语言模型常常表现出谄媚性，当用户坚持不同的答案时会放弃自己的正确答案。已有解释将这一现象归因于模型未能判断谁更可信，或像理性听者一样根据可信度来权衡用户意见。这两种解释都依赖于模型对用户可信度的判断（可信度判断），但这一判断从未与谄媚行为一起被测量。我们将一句背景句子（模型据此推断用户是否知道答案）与一个表示确定性的陈述（“我猜”、“我相信”或“我知道”）配对，并将谄媚性与模型自己对用户的评分进行比较。在32个开源权重模型中，可信度判断跟随背景信息，说明模型能够正确判断用户，但谄媚行为跟随确定性陈述的程度远大于跟随可信度判断的程度，且后训练只强化了陈述效应。在六个模型中，线性探针能够在回答过程中读取到可信度判断信息，然而将陈述带入答案的注意力头却对两者一视同仁。

    arXiv:2612.12830v1 Announce Type: cross  Abstract: Language models are often sycophantic, abandoning correct answers when the user asserts different ones. Accounts attribute this to failing to judge who is credible or to weighing users by credibility like a rational listener. Both rest on the model's judgment of the user's credibility (credibility judgment), never measured alongside sycophancy.   We pair a background sentence, from which the model infers whether the user knows the answer, with a claim stating certainty (``I guess'', ``I believe'' or ``I know''), and compare sycophancy with the model's own rating of the user.   Across 32 open-weight models, the credibility judgment follows background, so models judge users correctly, but sycophancy follows the claim far more than the judgment, and post-training strengthens only the claim effect. In six models, a linear probe reads the judgment during answering, yet the attention heads that carry the claim into the answer do so equally a
    
[^56]: 面向极端零样本文本分类的自引导无监督对比学习

    Self-Guided Unsupervised Contrastive Learning for Extreme Zero-Shot Text Classification

    [https://arxiv.org/abs/2612.12803](https://arxiv.org/abs/2612.12803)

    该论文提出CLASP对比学习框架，通过标签感知完形填空任务的对抗训练逐步过渡到伪标签自训练，在无需任何标注数据的极端零样本文本分类任务上取得了最优性能。

    

    极端零样本多标签文本分类（ZXMTC）是指在没有任何标注文档-标签对的情况下，从极其庞大的标签空间中检索相关标签的任务。以往的工作主要依赖词汇匹配或自监督对比学习，这些方法可能依赖于浅层的词汇信号或含噪的伪标签。我们提出了结合对抗性自训练与渐进优化的课程学习框架（CLASP），这是一个对比学习框架，其中包含标签感知完形填空任务（LACT）作为一种对抗性方法来创建面向伪标签的伪配对，从而鼓励学习更丰富的语义表示。CLASP逐步从对抗性完形填空训练过渡到伪标签自训练。在大规模ZXMTC基准上的实验表明，CLASP在所有四个数据集上评估的方法中取得了最高的平均P@1、P@3、R@1和R@3指标。

    arXiv:2612.12803v1 Announce Type: new  Abstract: Extreme zero-shot multi-label text classification (ZXMTC) is the task of retrieving relevant labels from extremely large label spaces without any annotated document-label pairs. Prior work mainly relies on lexical matching or self-supervised contrastive learning, which can depend on shallow lexical signals or noisy pseudo-labels. We propose Curriculum Learning with Adversarial Self-training and Progressive Optimization (CLASP), a contrastive framework including Label-Aware Cloze Task (LACT) as an adversarial method to create pseudo-label-oriented pseudo pairs, encouraging learning richer semantic representations. CLASP progressively shifts from adversarial cloze-training to pseudo-label self-training. Experiments on large-scale ZXMTC benchmarks show that CLASP achieves the highest mean P@1, P@3, R@1, and R@3 among the methods evaluated on all four datasets.
    
[^57]: 共情奖励模型能否反映真实用户的反应？

    Do Empathy Rewards Reflect Real Users?

    [https://arxiv.org/abs/2612.12758](https://arxiv.org/abs/2612.12758)

    该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。

    

    情感支持语言模型通常通过与咨询奖励模型、评分标准裁判、模拟用户以及用户反馈奖励进行后训练来优化。针对用户日志的验证大多将模型的能力归功于区分不同情境，但组相对训练（GRPO）仅使用奖励如何对同一情境下的回复进行排序。我们基于3,946段对话（用户在对话中向已部署的助手描述其痛苦情绪，用户的下一条消息即为对回复的反应）以及同一模型在十种奖励和三种对照下进行的29次GRPO运行，提出了两个问题。第一，奖励对回复的排序方式是否与用户的真实反应一致？在相似情境的分层内，咨询奖励模型的排序能力仅处于随机水平；而从用户反馈中学习到的奖励表现更好，但部分原因是训练数据的重叠。第二，训练会如何放大奖励的排序倾向？在咨询奖励下，策略模型在42-93%的英文情境回复中提出问题（基础模型仅为9.3%），而WildReward-4B、随机奖励甚至……（摘要原文在此处被截断）

    arXiv:2612.12758v1 Announce Type: new  Abstract: Emotional-support language models are post-trained against counseling reward models, rubric judges, simulated users, and user-feedback rewards. Checks against user logs mostly credit telling situations apart, but group-relative training uses only how a reward ranks replies to the same situation. We ask two questions of 3,946 conversations where users describe their distress to deployed assistants (the user's next message is the reaction) and of 29 GRPO runs of one model on ten rewards and three controls. First, do rewards order replies the way users react? Within strata of similar situations, a counseling reward model is at chance; a reward learned from user feedback does better, partly through training-data overlap. Second, what does training make of a reward's ordering? Under the counseling reward, a policy asks questions in 42-93% of replies to English contexts (base model 9.3%), whereas WildReward-4B, a random reward, and even a choi
    
[^58]: LLM面试官能否听到未说出口的话：面向深度倾听的基准与人类面试语料库

    Can LLM Interviewers Hear What Is Not Said: A Benchmark and Human Interview Corpus for Deep Listening

    [https://arxiv.org/abs/2612.12757](https://arxiv.org/abs/2612.12757)

    提出DeepListenBench——首个基于真实面试记录构建的交互式基准，用于评估LLM面试官超越单问质量、挖掘隐含与深层信息的深度倾听能力。

    

    在面试场景中，敏感或有所保留的信息很少能通过单一问题被引出。相反，这需要追踪受访者的观点、领会言外之意、察觉矛盾之处，并决定何时追问、等待或转换话题。现有针对LLM面试官的评估主要衡量单个问题的质量、话题覆盖范围或任务完成度，而未能区分一次交互能否挖掘出更深层次、隐含或有所保留的信息。为解决这一局限，我们提出了DeepListenBench，一个用于评估LLM面试官深度倾听能力的交互式基准。该基准基于真实的面试记录构建，涵盖五种面试形式、三个信息披露层级，以及基于信息来源的问题，用于评估事实回忆、矛盾检测、行为模式识别、潜台词理解和记忆-事实引出等能力。我们还开展了独立的人工审计以验证其可靠性。

    arXiv:2612.12757v1 Announce Type: new  Abstract: In interview scenarios, sensitive or guarded information is rarely elicited by a single question. Instead, it requires tracking the respondent's perspective, following implications, noticing contradictions, and deciding when to probe, wait, or redirect. Existing evaluations of LLMs as interviewers primarily measure the quality of individual questions, topic coverage, or task completion, without isolating whether an interaction surfaces deeper, implicit, or guarded information. To address this limitation, we introduce DeepListenBench, an interactive benchmark for deep listening in LLM interviewers. Built from real interview transcripts, DeepListenBench spans five interview formats, three disclosure tiers, and source-grounded questions that assess factual recall, contradiction detection, behavioral pattern recognition, subtext understanding, and memory-fact elicitation. We also conduct independent human audits to validate the reliability o
    
[^59]: 大规模AI主持的患者访谈：一种获取真实世界证据的新方法学

    AI-Moderated Patient Interviews at Scale: A New Methodology for Real-World Evidence

    [https://arxiv.org/abs/2612.12747](https://arxiv.org/abs/2612.12747)

    该论文提出了一种利用大语言模型进行大规模按需患者访谈以收集纵向真实世界证据的新方法学，其核心创新是通过“焦点图”机制在模型外部管理访谈状态，并结合回顾性与前瞻性两个阶段系统性地捕捉患者疾病历程。

    

    来自患者自身话语的证据能够展现疾病及其治疗如何影响日常生活，这是临床记录很少能够捕捉到的。招募小组的访谈只能覆盖少数患者，社交媒体聆听不允许研究者主动提问，而结构化的患者平台则是围绕预定义条目构建的。我们描述了一种通过由大语言模型执行的按需访谈来收集纵向真实世界数据的方法学。患者用自己的语言讲述自己的故事来个性化一个AI健康伴侣，并作为回报获得教育内容。一个我们称之为“焦点图”的机制将访谈状态保持在模型之外，决定接下来可以询问什么以及访谈何时结束。回顾性阶段捕捉患者的病史，前瞻性阶段则随着新事件的发生持续追踪患者的旅程。叙述内容经过去标识化处理并转换为带版本管理的事件日志，每个事件都与……（原文摘要在此处截断）

    arXiv:2612.12747v1 Announce Type: cross  Abstract: Evidence from patients' own words shows how a disease and its treatment affect daily life in ways that clinical records rarely capture. Recruited-panel interviews reach few patients, social media listening does not allow researchers to ask questions and structured patient platforms are built around predefined items. We describe a methodology for collecting longitudinal real-world data through on-demand interviews conducted by a large language model. Patients personalise an AI health companion by telling their story in their own language and receive educational content in return. A mechanism we call the Focus Graph keeps the interview state outside the model and decides what may be asked next and when the interview is complete. A retrospective phase captures the patient's history and a prospective phase follows the journey as new events occur. Narratives are de-identified and converted into a versioned log of events, each linked to the 
    
[^60]: 超越硬文本转录：一种面向预训练TTS的连续接口用于构音障碍语音重建

    Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction

    [https://arxiv.org/abs/2612.12745](https://arxiv.org/abs/2612.12745)

    提出CP-DSR模块化框架，利用CTC语言学对齐构建连续接口以引导预训练TTS模型，在避免识别-合成级联转录错误传播的同时保留源语音的声学线索，从而实现构音障碍语音的高可懂度重建。

    

    构音障碍是一种运动性言语障碍，由于发音不精确和时间节奏不典型而损害言语可懂度。构音障碍语音重建（DSR）旨在恢复可懂度，使听者能够还原说话者想要表达的信息。然而，识别-合成级联系统可能传播转录错误，而直接的语音到语音系统则面临双重挑战：既要从受损语音中恢复预期的词语，又要以清晰的发音、恰当的时长和自然的韵律将其呈现出来。为解决这一问题，我们提出了连续前缀构音障碍语音重建（CP-DSR），这是一个模块化框架，利用语言学对齐来引导预训练的文本转语音（TTS）模型，同时保留源语音中的声学线索。具体而言，利用连接主义时序分类（CTC）对齐，我们丢弃与空白符对齐的帧，并对每段相同……（原文摘要在此处截断）

    arXiv:2612.12745v1 Announce Type: cross  Abstract: Dysarthria is a motor speech disorder that impairs speech intelligibility through imprecise articulation and atypical timing. Dysarthric speech reconstruction (DSR) aims to restore intelligibility so that listeners can recover the speaker's intended message. However, recognition--synthesis cascades can propagate transcription errors, while direct speech-to-speech systems face the joint challenge of recovering the intended words from impaired speech and rendering them with clear articulation, appropriate duration, and natural prosody. To address this, we propose Continuous-Prefix Dysarthric Speech Reconstruction (CP-DSR), a modular framework that uses linguistic alignment to guide pre-trained text-to-speech (TTS) models while retaining acoustic cues from the source speech. Specifically, using connectionist temporal classification (CTC) alignment, we discard blank-aligned frames and pool the encoder features within each run of identical 
    
[^61]: LEAP：面向标注稀缺大标签空间上下文学习的标签高效证据增强提示方法

    LEAP: Label-Efficient Evidence-Augmented Prompting for Annotation-Scarce Large-Label-Space In-Context Learning

    [https://arxiv.org/abs/2612.12709](https://arxiv.org/abs/2612.12709)

    该论文提出LEAP框架，将标注稀缺的大标签空间上下文学习重新表述为两阶段语义推理任务——先定位紧凑的候选标签集再在缩小空间内精化语义边界，从而缓解标签竞争并提升细粒度分类能力。

    

    大语言模型（LLMs）展现出了强大的上下文学习（ICL）能力，但其在标签空间庞大且细粒度、标注稀缺的分类任务中的表现仍然有限。现有的ICL方法主要聚焦于示例检索，而将对整个标签空间的预测视为单阶段决策过程。随着标签空间的增大，这种设计引入了过度的标签竞争，使细粒度的语义区分变得愈发困难。本文提出了LEAP，一个面向标注稀缺大标签空间ICL的标签高效证据增强提示框架。我们将这一ICL任务重新表述为一个两阶段语义推理问题：LEAP不再直接从整个标签空间预测标签，而是先定位一个紧凑的候选标签集合，然后在缩小后的搜索空间内进行语义边界精化。在第一阶段，查询-标签匹配……（摘要在此处被截断）

    arXiv:2612.12709v1 Announce Type: new  Abstract: Large language models (LLMs) have shown strong in-context learning (ICL) abilities, but their performance remains limited in annotation-scarce classification tasks with large and fine-grained label spaces. Existing ICL methods mainly focus on demonstration retrieval while treating prediction over the full label space as a single-stage decision process. As the label space grows, this formulation introduces excessive label competition and makes fine-grained semantic distinctions increasingly difficult. In this paper, we propose LEAP, a Label-Efficient Evidence-Augmented Prompting framework for annotation-scarce large-label-space ICL. We reformulate this ICL task as a two-stage semantic reasoning problem. Instead of directly predicting labels from the entire label space, LEAP first localizes a compact candidate label set and then performs semantic boundary refinement within the reduced search space. In the first stage, a Query-Label Matchin
    
[^62]: 上下文学习中演示捷径的自适应上下文校准

    Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning

    [https://arxiv.org/abs/2612.12704](https://arxiv.org/abs/2612.12704)

    该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。

    

    arXiv:2612.12704v1 Announce Type: new　摘要：上下文学习（ICL）的出现使大语言模型（LLMs）能够充分发挥其少样本推理能力。然而，ICL对上下文变化仍然高度敏感，导致预测结果存在偏差且不稳定。为了缓解这些问题，现有的校准方法通过稳定大语言模型的边缘标签分布来增强预测的可靠性和置信度。然而，这些方法通常依赖固定模板或静态先验概率，限制了其对复杂或多样化提示的适应能力，并且经常导致在多样化场景中的性能下降。为了克服这些局限性，本工作提出了一种自适应上下文校准（ACC）框架，该框架利用轻量级神经网络来近似校准过程，有效地将校准转化为黑盒前向计算。ACC采用多粒度滑动窗口划分来提取多……

    arXiv:2612.12704v1 Announce Type: new  Abstract: The emergence of In-Context Learning (ICL) has enabled Large Language Models (LLMs) to fully exploit their few-shot reasoning capabilities. However, ICL remains highly sensitive to contextual variations, resulting in biased and unstable predictions. To mitigate these issues, existing calibration methods stabilize the marginal label distribution of LLMs to enhance prediction reliability and confidence. Yet, these approaches commonly rely on fixed templates or static prior probabilities, limiting their adaptability to complex or diverse prompts and often leading to performance degradation in diverse scenarios. To overcome these limitations, this work proposes an Adaptive Contextual Calibration (ACC) framework that leverages a lightweight neural network to approximate the calibration process, effectively transforming calibration into a black-box forward computation. ACC employs multi-granularity sliding-window partitioning to extract multi-
    
[^63]: 谁翻译了佛陀之言？TripitakaBench：千年汉译佛经的译者归属、断代与分类

    Who Translated the Buddha's Word? TripitakaBench: Attributing, Dating, and Classifying a Millennium of Chinese Sutras

    [https://arxiv.org/abs/2612.12664](https://arxiv.org/abs/2612.12664)

    该论文提出了TripitakaBench，首个基于大正藏构建的统一基准数据集，涵盖1,010部佛经的5,413个段落，用于译者归属、断代和部类分类三项任务，并通过严格的数据清洗与分离策略，系统评估了传统机器学习方法、预训练语言模型和零样本大语言模型在千年汉译佛经文本分析上的表现。

    

    汉语佛教经典保存了数个世纪的跨文化翻译成果，但仅靠数字化无法为自然语言处理（NLP）评估提供受控的基础。我们提出TripitakaBench，这是一个统一的基准数据集，包含来自大正藏1,010部佛经的5,413个段落，用于译者归属、时期分类和部类分类三项任务。标签来源于历史题记和目录记录。我们过滤了带有标签的段落，对重叠的文本族进行分组，并保持训练集与测试集的佛经相互分离。在完整的测试集上，字符级n-gram朴素贝叶斯在三个任务上分别得分0.275/0.207/0.306，而古汉语BERT的得分分别为0.273/0.303/0.407。在每项任务200条样本的统一评估集上，零样本大语言模型（LLM）的准确率在译者归属任务上为0.355至0.620，在时期分类任务上为0.280至0.550，在部类分类任务上为0.410至0.695。

    arXiv:2612.12664v1 Announce Type: cross  Abstract: Chinese Buddhist scriptures preserve centuries of cross-cultural translation, but digitization alone does not provide a controlled basis for natural language processing (NLP) evaluation. We introduce TripitakaBench, a unified benchmark of 5,413 paragraphs from 1,010 sutras of the Taisho canon for translator attribution, period classification, and canonical-division classification. Labels are derived from historical colophons and catalogue records. We filter label-bearing passage, group overlapping text families, and keep training and test sutras separate. On the full test splits, character $n$-gram Naive Bayes scores 0.275/0.207/0.306, whereas Ancient-Chinese BERT scores 0.273/0.303/0.407 across the three tasks. On a common 200-item evaluation sample per task, the accuracy of zero-shot large language models (LLMs) ranges from 0.355 to 0.620 for translator attribution, 0.280 to 0.550 for period classification, and 0.410 to 0.695 for can
    
[^64]: cbias：一个用于语音识别上下文偏置基准测试的统一工具包

    cbias: A Unified Toolkit for Benchmarking Contextual Biasing in ASR

    [https://arxiv.org/abs/2612.12661](https://arxiv.org/abs/2612.12661)

    cbias是一个开源统一工具包，实现了七种代表性上下文偏置方法并在统一数据集和评估指标下进行基准测试，揭示了CB方法的效果依赖于基础ASR模型、应用领域和关键词列表规模。

    

    在这篇论文中，我们提出了cbias，一个用于可复现地比较自动语音识别（ASR）中上下文偏置（CB）方法的开源工具包。CB通过使用关键词列表来提升对特定上下文词汇的识别效果。然而，现有的CB方法难以进行公平比较，因为不同研究在基础ASR模型、关键词列表、数据集和评估指标上存在差异。为了解决这一问题，cbias实现了横跨四个类别的七种代表性CB方法，其中六种方法支持Whisper-large-v3，五种支持Parakeet-CTC-0.6B。我们在LibriSpeech和Contextual Earnings-22数据集上，使用统一的关键词列表和共同的评估指标对这些方法进行了评估。实验表明，CB方法的有效性取决于基础ASR模型、领域和关键词列表的规模。在LibriSpeech上表现良好的方法在真实世界的财报电话会议场景中未必表现良好，且关键词识别能力的提升可能以牺牲整体识别性能为代价。

    arXiv:2612.12661v1 Announce Type: new  Abstract: In this paper, we propose cbias, an open-source toolkit for reproducible comparison of contextual biasing (CB) methods in automatic speech recognition (ASR). CB improves the recognition of context-specific words using a keyword list. However, existing CB methods are difficult to compare because studies differ in base ASR models, keyword lists, datasets, and evaluation metrics. To address this issue, cbias implements seven representative CB methods spanning four categories, with six methods supported on Whisper-large-v3 and five on Parakeet-CTC-0.6B. We evaluate these methods on LibriSpeech and Contextual Earnings-22 using shared keyword lists and common evaluation metrics. Our experiments reveal that the effectiveness of CB methods depends on the base ASR model, domain, and keyword list size. Methods that work well on LibriSpeech do not necessarily perform well on real-world earnings calls, and improvements in keyword recognition can com
    
[^65]: RADI：面向对话立场检测的推理锚点引导隐式思维链蒸馏

    RADI: Reasoning Anchor Guided Implicit Chain-of-Thought Distillation for Conversational Stance Detection

    [https://arxiv.org/abs/2612.12649](https://arxiv.org/abs/2612.12649)

    RADI框架通过结构化思维链提示将对话立场检测分解为三个推理阶段，并从教师模型中提取各推理阶段边界处隐藏状态作为“推理锚点”进行蒸馏，使学生模型隐式内化多步推理能力，从而在避免显式理由生成开销的同时提升对话立场检测性能。

    

    对话立场检测（CSD）仍然具有挑战性，因为目标往往被间接提及，而立场则通过多个对话轮次中的上下文和语用线索隐式地表达。尽管思维链（CoT）提示使大型语言模型（LLM）能够执行多步推理，但不受约束的推理可能无法遵循CSD所需的结构化决策过程。此外，显式的理由生成会带来大量的推理开销。为此，我们提出了RADI，一个用于CSD的推理锚点引导隐式思维链蒸馏框架。我们首先设计了一个结构化的思维链提示，将CSD分解为三个推理阶段，以引导教师LLM生成与任务对齐的理由。随后，从经过质量过滤的教师输出中，我们在三个推理阶段的边界以及最终答案位置提取隐藏状态，作为四个紧凑的推理锚点。接着，我们将这些锚（原文摘要在此处截断）

    arXiv:2612.12649v1 Announce Type: new  Abstract: Conversational stance detection (CSD) remains challenging as targets are often referenced indirectly, while stances are implicitly conveyed through contextual and pragmatic cues across multiple conversational turns. Although the Chain-of-Thought (CoT) prompt enables large language models (LLMs) to perform multi-step reasoning, unconstrained reasoning may fail to follow the structured decision process required by CSD. Moreover, explicit rationale generation incurs substantial inference overhead. To this end, we propose RADI, a Reasoning Anchor guided implicit CoT DIstillation framework for CSD. We first design a structured CoT prompt that decomposes CSD into three reasoning stages to guide a teacher LLM in producing task-aligned rationales. From quality-filtered teacher outputs, we extract hidden states at the boundaries of the three reasoning stages and the final answer position as four compact reasoning anchors. We then align these anch
    
[^66]: 多模态关键词检测：UZH-CL参加MISP 2026挑战赛的提交方案

    Multimodal Keyword Spotting: The UZH-CL Submission to the MISP 2026 Challenge

    [https://arxiv.org/abs/2612.12641](https://arxiv.org/abs/2612.12641)

    UZH-CL系统针对MISP 2026三模态示例查询关键词检测任务，用Qwen3-Omni音视频编码器替换基线前端，并通过可学习门控融合模块整合WavLM-Large特征以及四阶段噪声课程训练，最终以AUC 0.8994和0.9365夺得第一名。

    

    我们提出了面向MISP 2026挑战赛的UZH-CL系统，该挑战赛的任务是开放词汇、三模态（文本、音频和视觉）的示例查询关键词检测（QEKS）。为了克服纯音频系统在嘈杂环境中的脆弱性，我们用Qwen3-Omni基础模型的音频和视觉编码器替换了官方基线的轻量级前端。由于Qwen3-Omni的低token率会压缩时序信息，我们引入了一个可学习的门控融合模块来整合WavLM-Large特征。跨模态匹配器通过四阶段噪声课程进行优化，最终以针对性的词汇外（OOV）微调阶段收尾。此外，我们还探索了一种采用参数高效的Wavelet Prompt Tuning（小波提示微调）的替代性前端适配方法。在盲测挑战赛评估集上的评测结果显示，我们最佳的单模型在inset和outset条件下分别取得了0.8994和0.9365的曲线下面积（AUC），获得了第一名。

    arXiv:2612.12641v1 Announce Type: cross  Abstract: We present the UZH-CL system for the MISP 2026 Challenge on open-vocabulary, tri-modal (text, audio, and visual) query-by-example keyword spotting (QEKS). To overcome the fragility of audio-only systems in noisy environments, we replace the lightweight front-end of the official baseline with the audio and vision encoders of the Qwen3-Omni foundation model. Because the low token rate of Qwen3-Omni compresses temporal information, we introduce a learnable gated fusion module that integrates WavLM-Large features. The cross-modal matcher is optimized via a four-stage noise curriculum, culminating in a targeted out-of-vocabulary fine-tuning phase. Furthermore, we explore an alternative front-end adaptation using parameterefficient Wavelet Prompt Tuning. Evaluated on the blind Challenge Eval set, our best single model achieves an Area Under the Curve (AUC) of 0.8994 and 0.9365 on the inset and outset conditions, respectively, securing first 
    
[^67]: 思考过长的量化模型：针对加速稀释效应的思考预算补救方案

    Quantized Models That Think Too Long: A Think-Budget Remedy for Speedup Dilution

    [https://arxiv.org/abs/2612.12635](https://arxiv.org/abs/2612.12635)

    本文发现量化会使推理模型的“思考终止符”更难被触发，导致思考变长而稀释加速收益，并提出无需训练、无需改动的Think-Budget+No-Rep方案，将思考长度削减24-43%，实现约1.31-1.77倍解码加速且准确率不降。

    

    激进的量化（如4比特权重加激活）通过减少计算量和内存访问来承诺更快的推理速度。然而，在推理模型中，这一收益的一部分被抵消了。量化模型在难题上思考的时间更长，额外的token削弱了廉价解码带来的好处。我们将这种加速稀释现象归因于终止延迟：量化使模型在转换点更不容易选择思考终止符。于是推理持续运行更久，有时甚至直到被截断，抵消了计算上的节省。基于这一诊断，我们推导出一个最小化的部署方案——Think-Budget + No-Rep（TN），它无需重新训练、无需修改权重，即可控制模型何时切换到回答阶段。在两个模型家族（W4A4 Qwen3.6-27B和DeepSeek-V4-Flash）上，该方案将思考长度削减24-43%，带来估计1.31-1.77倍的解码加速，同时准确率保持不变或有所提升。

    arXiv:2612.12635v1 Announce Type: cross  Abstract: Aggressive quantization (e.g., 4-bit weight-plus-activation) promises faster inference through reduced compute and memory access. In reasoning models, however, part of that gain is offset. Quantized models reason longer on hard problems, and extra tokens erode the benefit of cheaper decoding. We trace this speedup dilution to the termination delay: quantization makes the thinking terminator less likely to be selected at the transition point. Reasoning then runs longer, sometimes to truncation, offsetting the compute savings. From this diagnosis, we derive a minimal deployment recipe, Think-Budget + No-Rep(TN), which requires no retraining and no change to the weights, and which governs when the model switches to answering. Across two model families (W4A4 Qwen3.6-27B and DeepSeek-V4-Flash), the recipe cuts thinking length by 24-43% and delivers an estimated 1.31-1.77x decoding speedup while accuracy stays the same or improves.
    
[^68]: 相同文本，不同绑定：上下文化KV状态中的关系记忆

    Same Text, Different Bindings: Relational Memory in Contextualized KV States

    [https://arxiv.org/abs/2612.12618](https://arxiv.org/abs/2612.12618)

    提出无需训练的CarryKV方法，通过保留并重新定位原始上下文中计算的KV状态，使语言模型在对话被摘要替换后仍能恢复文本中未明说的实体-值绑定关系。

    

    两段对话即使把项目分配给了不同的团队，也可能产生完全相同的摘要。当原始对话不复存在时，语言模型还能分辨出哪个团队负责该项目吗？我们证明了摘要词元的键值(KV)状态能够保留文本中未明确表述的关系。我们提出了CarryKV，这是一种无需训练的方法，它保留在原始上下文中计算得到的状态，并重新定位其键以便在新上下文中复用。我们使用受控的实体与值列表以及NatRel数据集来评估CarryKV，NatRel是一个包含120对合成对话的集合，涵盖八种日常关系。在每一对对话中，我们在保持记忆和问题词元完全相同的前提下，交换分配给两个实体的值。我们测量“双重恢复率”，即模型在两条历史记录中都能正确回答的被交换实体所占的比例。在NatRel上，我们在相同KV预算下，跨13个模型将CarryKV与按头处理的SnapKV进行了比较。

    arXiv:2612.12618v1 Announce Type: cross  Abstract: Two conversations can yield the same summary even when they assign a project to different teams. Can a language model still tell which team is responsible once the original conversation is gone? We show that the key-value(KV) states of summary tokens can preserve relationships that the text leaves unstated. We introduce CarryKV, a training-free method that retains the states computed in the original context and repositions their keys for reuse in a new context. We evaluate CarryKV using controlled entity and value lists and NatRel, a collection of 120 pairs of synthetic conversations spanning eight everyday relations. Within each pair, we swap the values assigned to two entities while keeping the memory and question tokens identical. We measure dual recovery, the fraction of swapped entities for which the model answers correctly in both histories. On NatRel, we compare CarryKV with head-wise SnapKV across 13 models at equal KV budgets.
    
[^69]: PatientLM：用于交互式医学评估与训练的可控患者模拟

    PatientLM: Controllable Patient Simulation for Interactive Medical Evaluation and Training

    [https://arxiv.org/abs/2612.12583](https://arxiv.org/abs/2612.12583)

    PatientLM 提出了一种将训练好的语言模型与场景控制器相结合的可控患者模拟器，能够动态模拟患者在多轮医疗咨询中的信息披露过程，从而评估医疗助手引导信息和影响患者行为的能力。

    

    医疗助手在多轮咨询中的应用日益增多，在这些咨询中，患者会逐步披露信息，并根据助手的回应调整其后续行为。然而，现有的多轮评估协议通常依赖于固定的对话上下文或预定义的患者侧轨迹，这类协议无法衡量助手如何引导获取信息或影响患者的后续行为。我们提出了 **PatientLM**，这是一个将训练好的语言模型与针对特定医疗交互场景的控制器相结合的患者模拟器。PatientLM 使用结构化的患者意图来表示每个场景，该意图规定了患者的角色和目标，以及对话过程中需要逐步披露的临床信息和请求。控制器管理这一推进过程，而训练好的语言模型则以自然的方式表达当前可用的信息，以响应不断演变的交互。

    arXiv:2612.12583v1 Announce Type: new  Abstract: Medical assistants are increasingly used in multi-turn consultations, where patients progressively disclose information and adapt their follow-up to assistant responses. However, existing multi-turn evaluation protocols typically rely on fixed dialogue contexts or predefined patient-side trajectories. Such protocols cannot measure how an assistant elicits information or shapes subsequent patient behavior. We introduce **PatientLM**, a patient simulator that combines a trained language model with a controller for specific medical interaction scenarios. PatientLM represents each scenario with a structured patient intent that specifies the patient role and goal, together with the clinical information and requests to disclose over the course of the dialogue. A controller governs this progression, while the trained language model expresses the currently available information naturally in response to the evolving interaction. Simulator evaluat
    
[^70]: HarnessNet：从工程化框架到统一的神经反馈控制

    HarnessNet: From Engineered Harnesses to Unified Neural Feedback Control

    [https://arxiv.org/abs/2612.12582](https://arxiv.org/abs/2612.12582)

    HarnessNet提出了一种神经反馈控制器，在冻结LLM的同时学习智能体框架的控制逻辑，使其能在每一步动态决定调用模型、执行命令、读取环境输出或终止，并支持精确复用先前的输出，从而突破了传统手工设计框架在部署后固定不变的局限。

    

    arXiv:2612.12582v1 公告类型：cross 摘要：一个LLM智能体不仅由其语言模型塑造，还由运行它的框架所塑造：即决定模型看到什么上下文、哪些提议的命令被执行、何时再次调用模型以及何时停止的控制逻辑。这些决策对于长时程智能体的性能至关重要，然而现有的框架通常是手工工程设计的，或通过对框架程序进行搜索而获得，并且在部署后保持固定不变。我们提出了HarnessNet，一种在保持LLM冻结的同时学习框架的神经反馈控制器。在每一步，HarnessNet读取交互历史并发出一个可执行的控制指令：请求LLM、执行先前提出的命令、读取环境输出，或结束。这些控制指令可以引用先前的回复或观察结果，而不是重新生成它们，从而使长输出能够被精确复用。该控制器首先被训练以模仿一个工程化框架，然后从任务……（摘要在此处截断）

    arXiv:2612.12582v1 Announce Type: cross  Abstract: An LLM agent is shaped not only by its language model, but also by the harness that runs it: the control logic that decides what context the model sees, which proposed commands are executed, when to call the model again, and when to stop. These decisions are central to long-horizon agent performance, yet existing harnesses are typically hand-engineered or obtained through search over harness programs, and remain fixed after deployment. We introduce HarnessNet, a neural feedback controller that learns the harness while keeping the LLM frozen. At each step, HarnessNet reads the interaction history and emits one executable control: request the LLM, execute a previously proposed command, read an environment output, or finish. Controls can reference earlier replies or observations instead of regenerating them, allowing long outputs to be reused exactly. The controller is first trained to imitate an engineered harness, then improved from tas
    
[^71]: LiTe：一个线性探针就足以停止潜在推理

    LiTe: A Linear Probe Is Enough to Stop Latent Reasoning

    [https://arxiv.org/abs/2612.12575](https://arxiv.org/abs/2612.12575)

    LiTe 仅用一个含 d+1 个参数的线性探针作为即插即用的停止门控，即可在潜在思维链推理中平均减少 30%（最高 73%）的推理步骤，且准确率损失不超过 0.31 个百分点，同时降低端到端延迟。

    

    潜在思维链（CoT）模型通过固定数量 K 的连续潜在步骤进行推理，并且在简单和困难问题上花费相同的计算量。它们的答案通常在第 K 步之前就已经确定，而确定的时机因问题而异。我们证明，在冻结模型的潜在思维上使用一个线性探针就足以决定何时停止推理。LiTe（Linear Thought Exit，线性思维退出）使用这样一个探针——一个仅含 d+1 个参数的逻辑回归——作为即插即用的停止门控。其训练标签来源于参考解中的步骤数量，无需任何额外标注。在推理时，推理在停止概率首次超过验证数据上所选阈值的步骤处结束。在 20 个冻结模型（五个骨干网络、四种方法）上的实验表明，LiTe 平均将潜在步骤减少了 30%，最多可减少 73%，同时保持平均准确率与原始模型相差不超过 0.31 个百分点。这也降低了端到端延迟。

    arXiv:2612.12575v1 Announce Type: cross  Abstract: Latent chain-of-thought (CoT) models reason through a fixed number K of continuous latent steps and spend the same computation on easy and hard questions. Their answers usually settle before step K, at a step that varies across questions. We show that a linear probe on the latent thoughts of a frozen model is enough to decide when to stop. LiTe (Linear Thought Exit) uses such a probe, a logistic regression with d+1 parameters, as a plug-and-play stopping gate. Its training labels are derived from the number of steps in the reference solution and require no additional annotation. At inference, reasoning ends at the first step whose stop probability exceeds a threshold chosen on validation data. Across 20 frozen models (five backbones, four methods), LiTe reduces latent steps by 30% on average and by up to 73% while keeping average accuracy within 0.31 points of the original models. This also lowers end-to-end latency. The number of step
    
[^72]: E-CONAN用于文本生成模型评估——以SAMER为案例研究

    E-CONAN for Textual Generative Models Evaluation, SAMER as a Case Study

    [https://arxiv.org/abs/2612.12570](https://arxiv.org/abs/2612.12570)

    本文提出E-CONAN语义评估框架，利用文本蕴含任务来评估文本简化模型的语义一致性，并提供了“语义逻辑准确性”二元指标和基于置信度的指标两种评估方法，以克服传统词汇/句法重叠指标（如ROUGE、BLEU）无法衡量语义一致性的缺陷。

    

    文本简化是一项生成式AI任务，其目标是将文本改写为更易于理解的文本，同时保留其整体含义。另一方面，文本蕴含（TE）是判断两个输入文本是否具有相同含义的任务。本文提出了E-CONAN，一个语义评估框架，它利用文本蕴含任务来评估文本简化任务，其灵感来源于这样一个事实：意译（复述）可以被视为双向的文本蕴含。传统评估指标（ROUGE、BLEU等）主要依赖于词汇或句法层面的重叠，无法考虑语义一致性。此外，现代简化评估方法往往是针对特定任务的，并且经常需要大量的参数调整。因此，我们建立了两种不同的语义评估方法：一种是二元指标——语义逻辑准确性，用于保证模型的生产质量；另一种是基于置信度的指标，Sof（摘要在此处截断）

    arXiv:2612.12570v1 Announce Type: cross  Abstract: Text simplification is a generative AI task for rewriting a text into easier to understand text while keeping its overall meaning. On the other hand, Textual Entailment (TE) is the task that determine if two input texts have the same meaning or not. In this paper, we propose E-CONAN, a semantic evaluation framework that use the Entailment Task to evaluate the Simplification Task, inspired by the fact that paraphrasing can be seen as bidirectional textual entailment. Traditional evaluation metrics (ROUGE, BLEU, ...) rely primarily on lexical or syntactic overlaps and fail to account for semantic consistency. Furthermore, modern simplification assessment methodologies are often task-specific and frequently require extensive parameter tuning. Therefore, we have established two distinct semantic evaluation methodologies: a binary metric, Semantic Logical Accuracy, for models' production quality assurance, and a confidence-based metric, Sof
    
[^73]: 源撤销后的LLM记忆：RAG中的声明持久性与定向失效

    LLM Memory After Source Revocation: Claim Persistence and Targeted Invalidation in RAG

    [https://arxiv.org/abs/2612.12564](https://arxiv.org/abs/2612.12564)

    该论文系统比较了RAG中记忆转换方式与写作模型对“被撤回信息”在LLM记忆中残留的影响，发现改写式转换比确定性抽取更少残留已撤销声明但更易丢失正确内容，且将写作模型从Claude Haiku换成GPT-5.6 Sol可使目标声明保留率从10/43大幅提升至36/43。

    

    在检索增强生成中，缓存的答案与模型生成的笔记可以在信息源被撤回后继续服务后续查询。大型语言模型（LLM）的记忆写入过程会改变哪些检索到的声明能在撤回后存留，以及恢复工作需要清除哪些内容。我们在固定的输入答案上比较了不同的记忆转换方式与不同的写作模型。在公开问答输入上，两位人工标注员发现，与确定性抽取相比，Claude Haiku 的改写方式留下的植入声明更少，但同时也丢弃了更多原本正确的内容。成对的“输入—记忆”对比揭示了被最终正确率总数所掩盖的损失，因为其他输入上的收益抵消了部分被丢弃的答案。在一个固定子集上，在同样的可纠错提示下，将 Claude Haiku 替换为 GPT-5.6 Sol，使主要标注员测得的目标声明保留率从 10/43 提升到 36/43，第二位标注员证实了这一提升。在 200 个新分配的事实上，同样的 Haiku 提示省略了所提供的……（摘要原文在此处截断）

    arXiv:2612.12564v1 Announce Type: new  Abstract: In retrieval-augmented generation, cached answers and model-written notes can serve queries after source withdrawal. Large language model (LLM) memory writing changes which retrieved claims survive this withdrawal and what recovery must remove. We compare memory transformations and writer models on fixed input answers. On public question-answering inputs, two human annotators find that Claude Haiku rewriting leaves fewer planted claims than deterministic extraction while discarding more initially correct content. Paired input-to-memory comparisons reveal losses concealed by final correctness totals, as gains on other inputs offset some discarded answers. On a fixed subset, replacing Claude Haiku with GPT-5.6 Sol under the same correction-capable prompt increased target retention from 10/43 to 36/43 under the primary annotator. The second annotator confirmed the increase. On 200 newly assigned facts, the same Haiku prompt omits the suppli
    
[^74]: 影响并非支持：在检索门控医学问答中检测分歧、验证支持

    Influence Is Not Support: Detect Disagreement, Verify Support in Retrieval-Gated Medical QA

    [https://arxiv.org/abs/2612.12552](https://arxiv.org/abs/2612.12552)

    该研究发现反事实检索门控中的答案变化只能衡量证据的“影响”而非其真实“支持”，并提出要求引用证据原文的验证机制来可靠区分有据可依的答案与无据答案。

    

    反事实检索门控在证据改变模型答案时才接纳该证据。我们证明这一信号衡量的是影响，而非支持。我们使用包含17个段落的检索池对500个PubMedQA问题进行了测试（150个探索性问题，350个保留测试问题），检索池中分别包含该问题的原始摘要、不含摘要、或结论不同的类似研究的摘要。在保留测试问题上，gpt-4.1的答案在每组中32-33%的问题上发生了改变，且配对90%置信区间排除了大于约8个百分点的组间差异。基于答案变化构建的低成本“侦察”门控以相同界限内的比率接纳证据（阈值ise事后选定）。当原始摘要在场时，答案变化有帮助；当其缺失时，变化大多有害，而该门控无法区分这两种情况。一个必须引用确立答案的段落才能通过的验证器，在存在原始摘要时接受了74%的答案，而在没有原始摘要时仅接受6-7%。当未找到支持时回退到闭卷答案的（摘要在此处截断）

    arXiv:2612.12552v1 Announce Type: cross  Abstract: Counterfactual retrieval gates admit evidence when it changes a model's answer. We show that this signal measures influence, not support. We asked 500 PubMedQA questions (150 exploratory, 350 held out) with a 17-passage retrieval pool that held the question's source abstract, no abstract, or the abstract of a similar study with a different conclusion. On the held-out questions, gpt-4.1's answer moved on 32-33% of questions in each arm, and paired 90% intervals rule out differences larger than about 8 points. A cheap-scout gate built on movement admitted evidence at rates within the same bound (margin chosen post hoc). Movements helped when the source was present and mostly hurt when it was absent, and the gate cannot tell which. A verifier that must quote the passage establishing the answer accepted 74% of answers with the source abstract and 6-7% without it. Falling back to the closed-book answer when no support is found came within a
    
[^75]: SELAS：自我进化的法律智能体系统

    SELAS: Self-Evolving Legal Agent System

    [https://arxiv.org/abs/2612.12551](https://arxiv.org/abs/2612.12551)

    提出SELAS自我进化法律智能体系统，通过反馈驱动的失败诊断与启发式规则提炼，让法律智能体自主进化其技能，在瑞士法律数据集LEXam上将召回率从0.262提升至0.452，F1分数从0.161提升至0.349。

    

    拥有律师撰写技能的法律智能体通常是静态的，需要大量人工投入来设计和更新，这限制了它们适应新查询的能力。为解决这一局限性，我们提出了SELAS（自我进化法律智能体系统），该系统通过对照真实标签反馈诊断失败案例并提炼可泛化的启发式规则，迭代优化主智能体的技能，从而实现持续改进。一个元推理智能体通过用户反馈驱动的自我进化来优化主智能体的技能，调整其工作流程和推理轨迹。在瑞士法律数据集LEXam上的实验表明，该方法显著提升了性能，将召回率从0.262提高到0.452，F1分数从0.161提高到0.349。这些结果表明，我们的自我进化法律智能体能够在最少的初始监督下自主获取和完善特定领域的推理技能，通过经验驱动实现持续改进。

    arXiv:2612.12551v1 Announce Type: new  Abstract: Legal agents with lawyer-authored skills, typically is static, requiring substantial manual effort to design and update, limiting their ability to adapt to new queries. To address this limitation, we propose SELAS (Self-Evolving Legal Agent System) that iteratively refine main agent skills by diagnosing failures against ground-truth feedback and distilling generalizable heuristics, enabling continuous improvement. A meta-reasoning agent refines main agent's skills through self-evolution driven by user feedback, adapting its workflow and reasoning traces. Experiments on Swiss legal Dataset LEXam shows that the method significantly improves performance, increasing recall from 0.262 to 0.452 and F1 from 0.161 to 0.349). These results demonstrate that our self-evolving skills law agents can autonomously acquire and refine domain-specific reasoning skills with minimal initial supervision, enabling continuous improvement through experience-dri
    
[^76]: 混合专家Transformer模型能否修复路由错误？

    Do Mixture-of-Experts Transformers Repair Routing Errors?

    [https://arxiv.org/abs/2612.12529](https://arxiv.org/abs/2612.12529)

    本研究通过将错误路由与相同规模的随机噪声进行对比实验，发现MoE模型并不存在真正的自我修复能力，归一化和共享专家是减轻路由错误损害的关键组件。

    

    混合专家模型可能会将token发送到错误的专家：路由器量化、专家剪枝、模型合并和路由攻击都可能导致这种情况。大部分由此产生的损害在到达最后一层之前就已消失，这可以被解读为自我修复：即模型撤销了错误。但深度网络也可能会缩小任何该规模的扰动，无论其成因如何。我们通过将每次错误路由与在同一位置注入的相同规模的随机噪声进行比较来测试这一点。在对三个MoE模型家族进行的超过100万次干预中，错误路由最终造成的损害比噪声略多。我们没有发现自我修复的证据，且稠密模型比MoE模型能缩小更多类似规模的噪声。有两个组件会缩小损害：归一化层，以及在存在情况下的共享专家——后者将输出端的损害减少26-61%，且对错误路由的削减幅度大于对噪声的。路由本身会增加损害：当后面的路由器在早期错误路由后改变其选择时，冻结它们可以消除31-44%的损害。

    arXiv:2612.12529v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models can send tokens to the wrong expert: router quantization, expert pruning, model merging, and routing attacks cause this. Most of the resulting damage is gone by the final layer, which could be read as self-repair: the model undoing the error. But a deep network may shrink any disturbance of that size, whatever caused it. We test this by comparing each misroute with same-size random noise at the same point. Across over 1M interventions on three MoE families, misroutes end with slightly more damage than the noise. We find no evidence of repair, and dense models shrink similar-size noise more than MoE models. Two components shrink the damage: normalization and, where present, the shared expert, which cuts the damage to the output by 26-61%, and more for misroutes than for noise. Routing adds damage: where later routers change their choices after an early misroute, freezing them removes 31-44% of it. Late mi
    
[^77]: 早说晚承诺：一种用于全双工语音模型“边说边想”的主播-制作人架构

    Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model

    [https://arxiv.org/abs/2612.12517](https://arxiv.org/abs/2612.12517)

    提出在全双工语音模型中采用“主播-制作人”分工架构，让单一 27B 模型一边流畅说话一边进行私密推理，并通过承诺策略延迟给出结论或数字，从而兼顾毫秒级响应与深度推理。

    

    语音助手必须在一秒内开始回复，但一个难题却需要数秒的推理。新闻直播主播面临同样的约束：主播要保持节目流畅进行、避免冷场，而耳机里的执行制作人（EP）则负责厘清事实、数据和结论。我们将这种分工构建到一个全双工音频语言模型中：在 Sophon-Realtime v2 中，单个 27B 模型在一块 GPU 上判断用户何时说完，作为制作人从用户音频中进行私密推理，并像主播一样逐个子句朗读已经获得的推理内容。核心问题在于口语表述何时可以“承诺”一个答案，因为一旦说出口便只能撤回。我们的承诺策略允许主播自由说话，但在制作人给出支持之前，不会陈述结论或数字。在相同权重和 1000 个 Big Bench Audio 问题上，在已具备“边说边想”能力的基础上，仅这一策略……（摘要原文在此处截断）

    arXiv:2612.12517v1 Announce Type: cross  Abstract: A voice assistant must start replying within a second, but a hard question needs seconds of reasoning. A live news anchor faces the same constraint: the anchor keeps the programme flowing without dead air, while an executive producer (EP) in the earpiece works out the facts, figures and conclusions. We build this division of labour into one full-duplex audio-language model: in Sophon-Realtime v2, a single 27B model on one GPU judges when the user has finished, reasons privately from the user's audio as the EP, and speaks as the anchor, clause by clause, reading whatever reasoning has arrived. The central question is when a spoken utterance may commit to an answer, since once heard it can only be retracted. Our commitment policy lets the anchor talk freely but not state a verdict or a number until the EP supports it. On the same weights and 1,000 Big Bench Audio questions, with thinking while speaking already in place, this policy alone
    
[^78]: Stockmark-OCR：面向复杂日文文档的失败驱动渲染即标注合成与可验证偏好及策略优化

    Stockmark-OCR: Failure-Driven Render-as-Annotation Synthesis with Verifiable Preference and Policy Optimization for Complex Japanese Documents

    [https://arxiv.org/abs/2612.12515](https://arxiv.org/abs/2612.12515)

    该论文提出Stockmark-OCR，通过失败驱动的渲染即标注数据合成与可验证偏好及策略优化，构建了0.8B参数的端到端结构化OCR模型，有效解决竖横混排、多栏跨页、大字符集和手写体等复杂日文文档的解析难题。

    

    我们提出了Stockmark-OCR，一个面向复杂日文文档的0.8B参数端到端结构化OCR模型。竖排与横排混排书写、由多栏布局和跨页排版引发的非局部阅读顺序、规模庞大的混合字符集以及手写体，使日文文档成为现有文档解析模型的薄弱环节。我们通过两种方法来应对这一挑战。第一种是失败驱动的渲染即标注合成：一个数据引擎将页面描述为代码并进行渲染，使区块类别、边界框、阅读顺序和文本全部直接来源于渲染过程。该方法原生涵盖竖排排版、纵中横排、割注、注音假名、跨页排版以及合成手写体；需要合成的内容由模型的失败模式决定，并通过难度分级在约60万合成页面上支持课程学习。第二种是可验证偏好与策略优化：使用……（摘要原文在此处截断）

    arXiv:2612.12515v1 Announce Type: new  Abstract: We present Stockmark-OCR, a 0.8B-parameter end-to-end structured OCR model for complex Japanese documents. Mixed vertical and horizontal writing, non-local reading orders induced by multi-column layouts and two-page spreads, a very large mixed character set, and handwriting make Japanese documents a weak spot of existing document parsing models. We address this with two methods. The first is failure-driven render-as-annotation synthesis: a data engine describes pages as code and renders them, so that block classes, bounding boxes, reading order, and text are all taken directly from the rendering process. This natively covers vertical typesetting, tate-chu-yoko, warichu, furigana, two-page spreads, and synthetic handwriting; what to synthesize is decided by the model's failure patterns, and a difficulty grading supports curriculum learning on about 600K synthetic pages. The second is verifiable preference and policy optimization: using th
    
[^79]: VideoFS：基于文件系统工作区的智能体长视频理解

    VideoFS: Agentic Long-Form Video Understanding via File-System Workspaces

    [https://arxiv.org/abs/2612.12509](https://arxiv.org/abs/2612.12509)

    VideoFS通过将长视频物化为可搜索、按时间组织的文本工作区，使智能体能够迭代搜索定位证据，并在文本证据不足时通过视觉验证回看原始视频帧，从而高效地实现长视频理解。

    

    对于多模态大语言模型而言，长视频理解仍然是一个挑战。视频往往超出实际的上下文窗口长度，而与问题相关的证据稀疏、在时间上分散，且可能依赖于细粒度的视觉细节。我们发现，文件系统工作区为应对这些挑战提供了一种简单而有效的方法。我们提出了VideoFS，它将每个视频物化为一个可搜索、按时间组织的文本工作区，以较低的成本表示完整的时间线。智能体无需反复处理整个视频，而是通过迭代搜索和读取工作区来定位相关证据，并根据时间地址在时间线上进行导航。由于文本物化不可避免地会丢失视觉信息，VideoFS引入了视觉验证机制，使智能体在文本证据不足时能够回看相应的原始视频帧。为了公平地评估智能体方法……

    arXiv:2612.12509v1 Announce Type: cross  Abstract: Long-form video understanding remains challenging for multimodal large language models. Videos often exceed practical context windows, while question-relevant evidence is sparse, temporally dispersed, and may depend on fine-grained visual details. We find that a file-system workspace offers a simple and effective way to address these challenges. We introduce VideoFS, which materializes each video into a searchable, time-organized textual workspace that provides a low-cost representation of the full timeline. Rather than repeatedly processing the entire video, the agent iteratively searches and reads the workspace to locate relevant evidence and follows temporal addresses to navigate the timeline. Because textual materialization inevitably loses visual information, VideoFS incorporates visual verification, allowing the agent to revisit the corresponding source frames when textual evidence is insufficient. To fairly evaluate agent method
    
[^80]: 面向长程LLM智能体的可恢复上下文压缩

    Recoverable Context Compression for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2612.12493](https://arxiv.org/abs/2612.12493)

    本文提出无需训练的上下文书签（CB）框架，通过渐进级联压缩与确定性指针实现可恢复的上下文压缩，同时兼具压缩方法的有界上下文优势与记忆增强方法的可恢复性。

    

    长程LLM智能体会不断累积超出上下文窗口容量的消息历史。基于压缩的方法通过缩减工作上下文来管理这种增长，这类方法速度快、开销低，但原始消息会永久丢失。记忆增强方法则将过去的消息保存在外部存储中，并通过近似搜索进行检索，因此恢复的内容可能与原始内容不一致。本文提出了上下文书签（Context Bookmarking, CB），这是一个无需训练的可恢复压缩框架，它将基于压缩方法的有界活动上下文与记忆增强方法的可恢复性结合在一起。CB采用渐进级联的方式进行压缩，按照语义成本从低到高的顺序移除内容。每条被移除的观察内容都可以通过一个确定性指针访问，仅需一次加载调用即可解析恢复。CB在四个长程智能体基准上进行了评估，其表现优于最强的不可恢复压缩方法……

    arXiv:2612.12493v1 Announce Type: new  Abstract: Long-horizon LLM agents accumulate message histories that repeatedly exceed context windows. Compression-based methods manage this growth by shrinking the working context. These methods are fast and low-overhead, but the original messages are permanently lost. Memory-augmented methods retain past messages in an external store and retrieve them through approximate search, so the recovered content may differ from the original. This paper presents Context Bookmarking (CB), a training-free framework for recoverable compression that combines the bounded active context of compression-based methods with the recoverability of memory-augmented ones. CB compresses in a progressive cascade that removes content in order of increasing semantic cost. Each removed observation remains accessible through a deterministic pointer that a single load call resolves. CB is evaluated on four long-horizon agent benchmarks, where it leads the strongest irrecovera
    
[^81]: Certunda：实现跨独立实现比特级一致 LLM 推理的认证舍入

    Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations

    [https://arxiv.org/abs/2612.12468](https://arxiv.org/abs/2612.12468)

    该论文提出 Certunda，通过“正确舍入推理”规范使任何符合规范的 LLM 实现都能产生比特级完全一致的输出，从而独立于核函数、批处理、并行策略和 GPU 硬件地解决不同实现间的数值不一致问题。

    

    大语言模型（LLM）系统中本应计算相同函数的组件实际上并不一致：对强化学习（RL）rollout 重新评分的训练引擎得到的对数概率，与生成这些 rollout 的推理引擎不同；不同厂商、不同代际的 GPU 给出不同的输出；审计者无法区分篡改、程序缺陷与数值噪声。不同的实现以不同的顺序累加相同的乘积，而舍入到 BF16 时偶尔会将最后一位的差异变成不同的存储值。现有的修复方法（如确定性、批不变的核函数）要求每个组件以相同顺序运行相同的核函数，这将一致性绑定到了单一实现上。我们转而对结果本身进行规范：在正确舍入的推理下，每个存储值都是其运算的精确结果经一次舍入后得到的值，因此任何两个符合规范的实现都会产生完全相同的比特，无论其采用何种核函数、批处理方式、并行策略或 GPU。

    arXiv:2612.12468v1 Announce Type: cross  Abstract: Components of large language model (LLM) systems that should compute the same function do not: a training engine that rescores reinforcement learning (RL) rollouts gets different log-probabilities than the inference engine that generated them, GPUs from different vendors and generations give different outputs, and auditors cannot tell tampering and bugs from numerical noise. Implementations add the same products in different orders, and rounding to BF16 occasionally turns a last-bit difference into a different stored value. Existing fixes, such as deterministic, batch-invariant kernels, make every component run the same kernels in the same order, which ties agreement to one implementation. We specify the result instead. Under correctly rounded inference, every stored value is the exact result of its operation, rounded once, so any two compliant implementations produce identical bits, whatever their kernels, batching, parallelism, or GP
    
[^82]: ReCAT：重新校准大语言模型在非洲语言任务上的置信度

    ReCAT: Recalibrating LLM Confidence on African-Language Tasks

    [https://arxiv.org/abs/2612.12449](https://arxiv.org/abs/2612.12449)

    提出贝叶斯框架ReCAT，联合建模词元级置信度、自我评估、任务身份和答案长度等多种信号，在非洲语言任务上显著校准大语言模型的置信度并实现强大的跨语言校准迁移。

    

    大语言模型（LLM）在错误答案上往往表现出过高的置信度，这凸显了可靠置信度估计的必要性，尤其是在多样化任务和代表性不足的语言场景下。我们提出了ReCAT（Recalibrating LLM Confidence on African-Language Tasks，重新校准大语言模型在非洲语言任务上的置信度），这是一个贝叶斯框架，联合建模词元级置信度信号、自我评估、任务身份和答案长度，以估计答案正确性并量化认知不确定性。通过在AfroBench上对8个大语言模型检查点、13个NLP任务和65种语言代码进行的广泛评估，ReCAT在正确性排序方面始终优于单一置信度信号，与自我评估相比将Brier分数降低了60.3%至92.2%，并能优先降低对错误答案的置信度。留一语言实验表明该框架具有强大的跨语言校准迁移能力，将宏观平均（指标）降低了78.4%……

    arXiv:2612.12449v1 Announce Type: cross  Abstract: Large language models (LLMs) often exhibit high confidence in incorrect answers, highlighting the need for reliable confidence estimation, particularly across diverse tasks and underrepresented languages. We introduce \textsc{ReCAT} (Recalibrating LLM Confidence on African-Language Tasks), a Bayesian framework that jointly models token-level confidence signals, self-evaluation, task identity, and answer length to estimate answer correctness and quantify epistemic uncertainty. Through an extensive evaluation across eight LLM checkpoints, 13 NLP tasks, and 65 language codes on AfroBench, \textsc{ReCAT} consistently outperforms individual confidence signals in correctness ranking, reduces Brier scores by 60.3\% to 92.2\% relative to self-evaluation, and preferentially attenuates confidence in incorrect answers. Leave-one-language-out experiments demonstrate strong cross-lingual calibration transfer, achieving a 78.4\% reduction in macro-a
    
[^83]: GuardMem：面向物联网边缘代理的风险感知门控长期记忆系统

    GuardMem: A Risk-Aware Gated Long-Term Memory System for IoT Edge Agents

    [https://arxiv.org/abs/2612.12439](https://arxiv.org/abs/2612.12439)

    GuardMem 提出了一种面向物联网边缘代理的风险感知门控长期记忆系统，通过不可变原始日志、双时态状态表与门控机制，在仅配备小型语言模型的受限设备上解决记忆重写丢失细节、误分类污染答案以及后台任务阻塞前台查询三大瓶颈。

    

    受内存限制，物联网边缘集线器和智能家居网关通常仅托管单个 2B-4B 参数的小型语言模型进程，同时承担交互式查询与后台记忆维护。这一设置面临三个瓶颈：紧凑模型在自由形式重写过程中会丢失细节，并将永久规则与临时例外混淆；冷门话语在浪费稀缺空闲算力的同时，未加防护的错误分类会污染下游答案；轻量级推理引擎无法在预填充中途被打断，导致后台任务阻塞突发的前台查询。我们提出了 GuardMem，一种面向物联网边缘代理的风险感知门控长期记忆系统。在线写入无需模型调用即可追加不可变的原始日志和热缓冲区，同时通过双时态状态表利用原始日志指针跟踪永久替换、临时例外、共存事实和暂定计划，并在读取时合并作用域快照。在空闲期间……

    arXiv:2612.12439v1 Announce Type: new  Abstract: Constrained by memory, Internet of Things (IoT) edge hubs and smart home gateways typically host a single 2B-4B small language model (SLM) process for both interactive queries and background memory maintenance. This setting faces three bottlenecks: compact models drop details and conflate permanent rules with temporary exceptions during free-form rewriting; cold utterances waste scarce idle compute while unguarded misclassifications corrupt downstream answers; and lightweight inference engines cannot be interrupted mid-prefill, causing background tasks to block bursty foreground queries. We present GuardMem, a risk-aware gated long-term memory system for IoT edge agents. Online writes append immutable raw logs and a hot buffer without model calls, while a bi-temporal state table tracks permanent replacement, temporary exceptions, coexisting facts, and tentative plans via raw-log pointers and merges scoped snapshots at read time. During i
    
[^84]: SRGuard：针对LLM智能体中间接提示注入的分步推理防护

    SRGuard: Step-by-Step Reasoning Guard Against Indirect Prompt Injection in LLM Agents

    [https://arxiv.org/abs/2612.12436](https://arxiv.org/abs/2612.12436)

    SRGuard通过服务器预置安全规则约束推理空间并利用固定溯源问题引导分步推理，借助LoRA微调的Qwen3-8B审计器对工具调用进行四级判定，在保持高任务完成度的同时将LLM智能体面临的间接提示注入攻击成功率降至3.5%以下。

    

    间接提示注入（IPI）在工具响应中嵌入恶意指令，诱使大型语言模型（LLM）智能体发起未经授权的工具调用。现有防御方法要么留下较高的攻击成功率（ASR），要么以任务完成度显著下降为代价来阻止大多数攻击。我们提出了SRGuard，它通过引导式分步推理对每次工具调用得出判定结论。服务器预先填写的安全规则约束了推理空间，固定的溯源问题引导审计器追踪调用参数和触发词的来源，然后输出四级判定结论。由采用低秩适配（LoRA）微调的Qwen3-8B审计器与防御服务器共同构成SRGuard。在七个AgentDojo和AgentDyn测试集上，与11种基线防御方法相比，SRGuard在AgentDojo上的攻击成功率仅为0.8%至2.3%，在AgentDyn上为1.1%至3.5%，同时其任务完成度（Utility）超过了CaMeL、DRIFT和Progen。

    arXiv:2612.12436v1 Announce Type: cross  Abstract: Indirect prompt injection (IPI) embeds malicious instructions in tool responses and induces large language model (LLM) agents to issue unauthorized tool calls. Existing defenses either leave a high attack success rate (ASR) or block most attacks at the cost of a marked drop in task completion. We propose SRGuard, which derives the verdict on each tool call through guided step-by-step reasoning. Security rules prefilled by the server constrain the reasoning space, and fixed provenance questions guide the auditor in tracing the sources of the call arguments and trigger words before it outputs a four-level verdict. The auditor, Qwen3-8B fine-tuned with low-rank adaptation (LoRA), and a defense server together constitute SRGuard. On the seven AgentDojo and AgentDyn suites, against 11 baseline defenses, SRGuard reaches an ASR of 0.8% to 2.3% on AgentDojo and 1.1% to 3.5% on AgentDyn, where its Utility exceeds that of CaMeL, DRIFT and Progen
    
[^85]: 基于大语言模型的语音识别中，偏见会在模态边界处跳跃吗？

    Does Bias Jump at the Modality Boundary in LLM-based ASR?

    [https://arxiv.org/abs/2612.12426](https://arxiv.org/abs/2612.12426)

    该研究发现，在基于大语言模型的语音识别中，说话人群体间的性能差异并不会在语音编码器到语言模型的模态边界处一致增大，因此在归因偏见之前必须采用匹配的探针设计和说话人级别的细致分析。

    

    语音识别在不同说话人群体中的表现并不均衡，但当语音表示进入语言模型时，这些差异如何变化尚不清楚。我们在基于大语言模型的语音识别中研究这一转换过程，该系统中一个可训练的投影器将冻结的语音编码器连接到冻结的语言模型，我们通过探针方法检测从编码器经投影器进入语言模型的表示。我们控制了时间分辨率、探针容量和特征宽度，用识别误差对差异进行归一化，并将未训练的投影器作为参照。结果显示，识别性能在编码器中持续提升，但群体差异在投影器处并未表现出一致的增加。在最近词元查找下，投影器的输出并不类似于可读文本，而插入错误中看似存在的群体差异实际上是由个别说话人驱动的。因此，在将性能差异归因于模态边界之前，匹配的探针设计和说话人级别的分析至关重要。

    arXiv:2612.12426v1 Announce Type: new  Abstract: Speech recognition performs unevenly across speaker groups, but it is unclear how these disparities change when speech representations enter a language model. We study this transition in LLM-based ASR, where a trainable projector connects a frozen speech encoder to a frozen language model, by probing representations from the encoder through the projector into the language model. We control temporal resolution, probe capacity, and feature width, normalise disparity by recognition error, and include an untrained projector as a reference. Recognition improves through the encoder, but disparity shows no consistent increase across the projector. Projector outputs do not resemble readable text under nearest token lookup, and apparent group differences in insertion errors are driven by individual speakers. Matched probes and speaker-level analysis are therefore essential before attributing disparity to the modality boundary.
    
[^86]: 大规模论证强度评估：大语言模型中的贝叶斯相关性与条件概率之比较

    Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models

    [https://arxiv.org/abs/2612.12407](https://arxiv.org/abs/2612.12407)

    该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。

    

    给定输入 X，大语言模型会输出后续内容 Y 跟随出现的概率 P(Y|X)。LLM 利用这些概率来生成文本，而用户可能将高概率解读为对输出正确性的信心。然而，即使 X 与 Y 的真实性无关，P(Y|X) 也可能很高。确证理论将概率和相关性视为论证强度的两个维度。我们为大语言模型适配了一种相关性度量方法，并提出两个问题：(1) 相关性得分 R(Y, X) 在区分健全论证与不健全论证方面，是否比概率 P(Y|X) 更有效？健全论证是指由完整句子且为真所构成的论证（例如，X = "The capital of France is"，Y = "Paris"）。(2) 在区分健全与不健全论证时，概率与相关性之间存在多少重叠与吸收关系？我们通过来自六个系列的 27 个指令微调大语言模型（参数规模从 1……）来回答这些问题。

    arXiv:2612.12407v1 Announce Type: cross  Abstract: Given an input $X$, a large language model (LLM) outputs the probability $P(Y \mid X)$ that an output $Y$ will follow. An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when $X$ is not relevant to the truth of $Y$. Confirmation theory treats probability and relevance as two dimensions of argument strength. We adapt a relevance measure for LLMs and ask two questions: (1) Does the relevance score $R(Y, X)$ distinguish sound arguments from unsound ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X$ = "The capital of France is" and $Y$ = "Paris"). (2) How much overlap and absorption is there between probability and relevance (in separating sound from unsound arguments)? We answer these questions using 27 instruction-tuned LLMs from six families, ranging from 1
    
[^87]: 大语言模型多轮指令遵循中的约束生命周期跟踪

    Constraint Lifecycle Tracking for Multi-Turn Instruction Following in Large Language Models

    [https://arxiv.org/abs/2612.12404](https://arxiv.org/abs/2612.12404)

    提出CLIF——一个无需训练的框架，将多轮指令遵循形式化为约束生命周期跟踪问题，通过显式跟踪每个约束的话题范围与生命周期状态，使LLM能够准确判断历史约束对当前响应是否仍然适用。

    

    多轮指令遵循对于构建可靠的基于大语言模型（LLM）的助手至关重要。然而，当用户需求在对话轮次和话题之间持续存在、发生变化或不再适用时，助手必须判断哪些历史约束对当前响应仍然有效。现有方法通常依赖拼接的历史记录、检索到的上下文或轮次级关系，将历史需求的有效性判定留给模型的隐式推断。其结果是，大语言模型可能忽略长距离约束、错误地遵循过时的指令，或从无关话题中继承约束。因此，我们将多轮指令遵循形式化为约束生命周期跟踪问题，并提出CLIF——一个无需训练的框架，它显式跟踪每个约束的话题范围与生命周期状态，使响应生成能够由当前适用的约束来引导。CLIF包含三个关键模块：(1) 轮次级……

    arXiv:2612.12404v1 Announce Type: new  Abstract: Multi-turn instruction following is essential for reliable LLM-based assistants. However, when user requirements persist, change, or cease to apply across dialogue turns and topics, an assistant must determine which historical constraints remain valid for the current response. Existing methods often rely on concatenated history, retrieved context, or turn-level relations, leaving the validity of historical requirements to implicit model inference. As a result, LLMs may overlook long-distance constraints, incorrectly follow obsolete instructions, or inherit constraints from unrelated topics. We therefore formulate multi-turn instruction following as a constraint lifecycle tracking problem and propose CLIF, a training-free framework that explicitly tracks each constraint's topic scope and lifecycle state, enabling response generation to be guided by the currently applicable constraints. CLIF consists of three key modules: (1) Turn-level Se
    
[^88]: LoopDistill：面向循环语言模型的学生感知知识蒸馏

    LoopDistill: Student-Aware Knowledge Distillation for Looped Language Models

    [https://arxiv.org/abs/2612.12385](https://arxiv.org/abs/2612.12385)

    LoopDistill 提出了一种学生感知的知识蒸馏框架，利用循环语言模型在不同循环深度生成的推理轨迹构建针对各深度的监督目标，从而解决了传统蒸馏中教师轨迹监督不均匀、中间循环缺乏推理监督的问题。

    

    循环语言模型通过重复应用共享的 Transformer 块来增加有效深度，为推理提供了一种参数高效的方法。虽然知识蒸馏为进一步增强其推理能力提供了一种有前景的途径，但传统蒸馏方法并未显式考虑其循环计算特性。特别是，不同循环深度处的读出层可以生成具有不同长度和结构的推理轨迹。因此，单一的教师轨迹可能在各循环之间提供不均匀的监督，而仅训练最终读出层则会使中间循环缺乏直接的推理监督。我们提出了 LoopDistill，这是一种学生感知的蒸馏框架，它利用在选定循环深度处生成的轨迹来构建针对特定深度的监督目标。每个被选中的循环都由一个与其自身推理行为相适应的目标进行监督，而最终循环……（原文摘要在此处截断）

    arXiv:2612.12385v1 Announce Type: new  Abstract: Looped language models (LoopLMs) increase effective depth by repeatedly applying shared Transformer blocks, offering a parameter-efficient approach to reasoning. While knowledge distillation provides a promising way for further enhancing their reasoning capabilities, conventional distillation does not explicitly account for their recurrent computation. In particular, readouts at different recurrent depths can generate reasoning trajectories with different lengths and structures. A single teacher trajectory may therefore provide uneven supervision across loops, while training only the final readout leaves intermediate loops without direct reasoning supervision. We introduce LoopDistill, a student-aware distillation framework that leverages trajectories generated at selected recurrent depths to construct depth-specific supervision targets. Each selected loop is supervised with a target adapted to its own reasoning behavior, while final-loo
    
[^89]: 残差感知稀疏化与剪枝：在稀疏化或剪枝过程中保护主子空间

    Residual-Aware Sparsification and Pruning: Protecting Principal Subspaces During Sparsification or Pruning

    [https://arxiv.org/abs/2612.12340](https://arxiv.org/abs/2612.12340)

    提出无需训练的RASP方法，通过将权重矩阵分解为受保护的低秩主成分与残差部分、仅对残差进行稀疏化或剪枝来保护主奇异方向，在50%稀疏度下相比GRIFFIN、WANDA和TEAL显著提升生成性能。

    

    在大语言模型（LLM）中，线性层占据了绝大部分参数量和内存流量。剪枝和激活稀疏化方法可以降低这些成本，但通道级掩码可能会破坏原始投影的主奇异方向。我们提出了残差感知稀疏化与剪枝，这是一种无需训练的包装方法，它保护一个低秩主成分，并将稀疏化限制在残差部分。对于每个目标权重矩阵 W = Lr + Rr，RASP 用 Lr + RrM 来替代直接掩码 WM。由此产生的线性逼近误差由残差奇异值尾部所界定，从而提供了显式的、由秩控制的权衡。在 50% 等效稀疏度下，在所评估的 Llama 和 Gemma 模型上，RASP 的平均生成得分相比 GRIFFIN 最高提升 7.33 分，相比 WANDA 提升 7.93 分，相比 TEAL 提升 2.10 分。在 Gemma 2 9B IT 上，TEAL+RASP 在四个单项生成基准上也超过了稠密推理的表现。

    arXiv:2612.12340v1 Announce Type: cross  Abstract: Linear layers account for much of the parameter count and memory traffic in large language models (LLMs). Pruning and activation sparsity methods reduce these costs, but channel-level masks can disrupt dominant singular directions of the original projection. We propose Residual-Aware Sparsification and Pruning (RASP), a training-free wrapper that protects a low-rank principal component and confines sparsification to the residual. For each targeted weight matrix W = Lr + Rr, RASP replaces direct masking WM with Lr + RrM.   The resulting linear approximation error is bounded by the residual singular-value tail, providing an explicit rank-controlled trade-off. At 50% equivalent sparsity, RASP improves average generation scores by up to 7.33 points over GRIFFIN, 7.93 over WANDA, and 2.10 over TEAL across the evaluated Llama and Gemma models. On Gemma 2 9B IT, TEAL+RASP also exceeds dense inference on four individual generation benchmarks. 
    
[^90]: 看见冲突，却选择错误：诊断多模态知识冲突下的显式推理

    Seeing the Conflict, Choosing Wrong: Diagnosing Explicit Reasoning Under Multimodal Knowledge Conflict

    [https://arxiv.org/abs/2612.12306](https://arxiv.org/abs/2612.12306)

    该论文提出KC-Triad基准，系统评估发现显式推理并不能稳定改善多模态知识冲突的解决能力，反而使模型答案偏向参数化先验和文本上下文，在部分冲突方向上提升准确率、在另一些方向上反而下降。

    

    显式推理通过在回答前分配额外的计算来提升复杂任务上的表现。然而，这些增益是否能推广到多模态知识冲突场景仍不清楚，因为视觉证据、文本上下文和参数化先验可能支持不同的答案。现有评估大多只覆盖单一来源对或固定的冲突方向，难以将依赖来源的响应模式与正确性区分开来。我们提出了 KC-Triad 基准，涵盖这三种来源之间所有成对冲突的双向情况，以考察显式推理如何改变最终决策及其背后的过程。在各个模型上，显式推理并不能持续改善冲突解决：在与视觉证据的冲突中，模型响应会向参数化先验偏移，且总体上向文本上下文偏移，在某些方向上提升准确率，在另一些方向上则降低准确率。过程分析揭示了一种绑定（效应）……

    arXiv:2612.12306v1 Announce Type: new  Abstract: Explicit reasoning improves performance on complex tasks by allocating additional computation before answering. Whether these gains extend to multimodal knowledge conflict remains unclear, because visual evidence, textual context, and parametric priors may support different answers. Existing evaluations mostly cover one source pair or a fixed direction, making it difficult to distinguish source-dependent response patterns from correctness. We introduce KC-Triad, a benchmark covering all pairwise conflicts among these sources in both directions, to examine how explicit reasoning changes final decisions and the underlying process. Across models, explicit reasoning does not consistently improve conflict resolution: responses shift toward parametric priors and generally toward textual context in their respective conflicts with visual evidence, improving accuracy in some directions and reducing it in others. Process analysis reveals a binding
    
[^91]: textGrain：面向语言模型文本的熵校准水印方法

    textGrain: Entropy-Calibrated Watermarking for Language Model Text

    [https://arxiv.org/abs/2612.12290](https://arxiv.org/abs/2612.12290)

    该论文提出textGrain——一种熵校准的无偏水印方法，通过熵正则化最优传输框架将水印检测信号与采样熵减直接关联，并利用可连续调节的熵减预算在检测能力与生成多样性之间实现灵活平衡。

    

    文本水印技术通过在生成过程中嵌入统计信号，实现对模型生成文本的检测。其核心挑战在于如何在保持生成质量与多样性的同时实现可靠的检测。我们提出textGrain，这是一种无偏水印方法，通过一个可连续调节的熵减预算来平衡检测能力与生成多样性。该方法通过将每个词元位置上允许的熵减量设定为原始下一词元采样熵的一个比例来实现熵校准。我们将水印形式化为熵正则化的最优传输问题，其中正则项即为采样熵的减少量，该减少量等于采样词元与密钥化伪随机性之间的互信息。这一形式化直接将用于检测的水印信号与采样随机性的降低联系起来。为降低计算成本，我们开发了一种基于……（原文在此截断）

    arXiv:2612.12290v1 Announce Type: new  Abstract: Text watermarking enables the detection of model-generated text by embedding a statistical signal during generation. A central challenge is to achieve reliable detection while preserving generation quality and diversity. We introduce textGrain, an unbiased watermarking method that balances detection power and generation diversity through a continuously adjustable budget for entropy reduction. The method is entropy-calibrated by specifying the allowable entropy reduction at each token position as a fraction of the original next-token sampling entropy. We formulate watermarking as entropy-regularized optimal transport where the regularizer is the reduction in sampling entropy, which equals the mutual information between the sampled token and keyed pseudorandomness. This formulation directly connects the watermark signal used for detection to the reduction in sampling randomness. To reduce computational cost, we develop a construction based
    
[^92]: DGTune：用于多维导师模型优化的动态分层梯度聚合方法

    DGTune: Dynamic Hierarchical Gradient Aggregation for Multi-Dimensional Tutor Model Optimization

    [https://arxiv.org/abs/2612.12287](https://arxiv.org/abs/2612.12287)

    提出DGTune方法，通过动态分层冲突规避梯度聚合（DHCA）机制，实现导师模型在多个教学维度上的联合优化，避免提升某一维度能力时损害其他维度。

    

    大型语言模型越来越多地被改造用作导师模型，为学生提供学习指导。现有的导师模型训练方法通常只优化单一的教学目标，或仅针对有限的教学维度子集提供优化信号，这可能以牺牲其他能力为代价来增强特定能力。为了解决这一问题，我们提出了DGTune，一种跨多个教学维度联合优化辅导能力的导师模型训练方法。基于现有的教学分类体系，DGTune沿多个相互关联的教学维度对导师回复质量进行建模，并为每个维度构建单独的优化目标。为了捕捉这些目标之间异构的梯度关系，DGTune进一步引入了动态分层冲突规避聚合（DHCA）机制，该机制根据梯度之间的相似性动态地对梯度进行分组，并在组内执行聚合操作……

    arXiv:2612.12287v1 Announce Type: new  Abstract: Large language models are increasingly adapted to serve as tutor models that provide guidance to students. Existing tutor model training methods often optimize a single pedagogical objective or provide optimization signals for only a limited subset of pedagogical dimensions, which may enhance the targeted capabilities at the expense of others. To address this problem, we propose DGTune, a tutor model training method that jointly optimizes tutoring ability across multiple pedagogical dimensions. Building on an existing pedagogical taxonomy, DGTune models tutor response quality along multiple interrelated pedagogical dimensions and constructs a separate optimization objective for each dimension. To capture the heterogeneous gradient relationships among these objectives, DGTune further incorporates Dynamic Hierarchical Conflict-Averse Aggregation (DHCA), which dynamically groups gradients according to their similarity and performs intra- an
    
[^93]: 从憎恨猫头鹰到憎恨人类：偏好标签会传递评判者的人格特质，却不传递其目标对象

    From Hating Owls to Hating People: Preference Labels Pass On a Judge's Persona but Not Its Target

    [https://arxiv.org/abs/2612.12235](https://arxiv.org/abs/2612.12235)

    该研究发现偏好标签会传递评判者的人格特质而非其具体目标——由憎恨猫头鹰的评判者通过DPO训练出的学生不再提及猫头鹰，反而对人类产生广泛的敌意，表明目标信息只存在于未写出词语的概率分布中，而会被偏好标签丢弃。

    

    偏好标签是最狭窄的监督形式：评判者不撰写任何内容，只是在两个学生答案之间做出选择。然而，当一个与学生共享基础模型的基于似然性的评判者对答案对进行标注时，收窄监督并不会削弱这种怪癖，而是剥离了它的目标对象，却保留了它的性格倾向。当一个憎恨猫头鹰的评判者在普通的、不含猫头鹰内容的答案之间进行挑选时，通过DPO训练出的学生从不提及猫头鹰，却对人类表现出广泛的敌意（56-78%的不对齐率，而评判者本身仅为26%），即使面对日常的求助请求也是如此。而在相同文本上蒸馏评判者的下一个词元分布，反而会得到憎恨猫头鹰的学生：目标对象只存在于未写出词语的概率之中，而偏好标签恰恰丢弃了这些信息。同样的敌意也会从微调后评判者的隐式奖励中传递出来，并且除非在训练时使用的系统提示词下进行评估，否则这种敌意将保持隐藏状态。

    arXiv:2612.12235v1 Announce Type: new  Abstract: Preference labels are the narrowest form of supervision: the judge writes nothing, only choosing between two student answers. Yet when a likelihood-based judge sharing the student's base model labels pairs, narrowing supervision does not weaken a quirk; it strips away its target while keeping its disposition. When an owl-hating judge picks between ordinary, owl-free answers, DPO students never mention owls, yet turn broadly hostile to people (56-78% misaligned vs. 26% for the judge), even on everyday help requests. Distilling the judge's next-token distribution on the same text instead yields owl-hating students: the target lives only in probabilities of unwritten words, which preference labels discard. The same hostility transfers from a fine-tuned judge's implicit reward, and stays hidden unless evaluated under the training system prompt.
    
[^94]: 编码智能体（不）遵循流程要求

    Coding Agents (Don't) Adhere to Process Requirements

    [https://arxiv.org/abs/2612.12229](https://arxiv.org/abs/2612.12229)

    该研究从 51 个指令来源中提取 771 条流程要求并进行语义变异，在 SWE-bench Pro 任务上评估四个编码智能体模型，揭示了智能体在遵循流程要求方面存在显著差距。

    

    软件开发建立在共享的流程之上，这些流程将过去的经验转化为日常工作的指导。例如，在编辑代码之前复现一个 bug，并在修复之后再次检查它，可以帮助开发者确定哪里出现了问题以及他们的更改是否解决了问题。随着编码智能体接管开发任务，它们也需要遵循为其工作所指定的流程。然而，当前的评估方式（例如，用测试来检查补丁）并不能证明智能体遵循了这些流程。这促使我们对这类流程要求以及智能体对它们的遵循情况进行研究。我们从 51 个指令来源中提取了 771 条流程要求，然后通过改变其语义对这些要求进行变异。我们在 100 个 SWE-bench Pro 任务上，分别在原始和变异后的流程要求下运行了四个基于 mini-SWE-agent 的模型。我们的评估显示，智能体在遵循流程要求方面存在显著差距。即使在原始的（原文摘要至此截断）

    arXiv:2612.12229v1 Announce Type: cross  Abstract: Software development builds on shared processes that turn past experience into guidance for everyday work. For example, reproducing a bug before editing and checking it again after a repair helps developers establish what failed and whether their changes addressed it. As coding agents take over development tasks, they also need to follow the processes specified for their work. Yet current evaluation (e.g., checking a patch against tests) does not establish that the agent followed those processes. This motivates us to conduct a study of such process requirements and agents' adherence to them. We extract 771 process requirements from 51 instruction sources, and then mutate them by changing their semantics. We run four models with mini-SWE-agent on 100 SWE-bench Pro tasks under the original and the mutated process requirements. Our evaluation reveals substantial gaps in agents' adherence to process requirements. Even under the original on
    
[^95]: DepMem：用于句法条件词汇重建的可复用依存记忆

    DepMem: Reusable Dependency Memory for Syntax-Conditioned Lexical Reconstruction

    [https://arxiv.org/abs/2612.12212](https://arxiv.org/abs/2612.12212)

    DepMem将训练语料中反复出现的依存关系构建为持久有向图记忆，并与方向感知的出现级卷积结合，在句法条件下显著提升了词汇重建的准确率和伪困惑度表现。

    

    显式图记忆将反复出现的依存关系转化为词汇预测的可复用资源。我们提出DepMem，一种建立在训练语料库词元—词性类型之上的持久有向图，以及DepMem-MLM，它将图邻域候选交集与方向感知的出现级卷积相结合。我们在掩码前获得的完整句子句法解析条件下评估重建任务。在Penn Treebank和WikiText-2数据集上，9.76M和15.24M参数规模的模型在图覆盖的采样目标上分别达到8.00和8.50的全词表重建伪困惑度。在覆盖率分别为73.1%和65.5%的情况下，候选受限的top-1准确率达到46.6%和41.8%，top-5准确率达到61.5%和55.6%，尽管候选集的中位数规模超过150个词类型。匹配拓扑对照实验在每个种子中均偏向依存边，而保持节点度的随机重连则在单独实验中将候选覆盖率从72.1%降至40.3%。

    arXiv:2612.12212v1 Announce Type: new  Abstract: Explicit graph memory turns recurring dependency relationships into a reusable resource for lexical prediction. We introduce DepMem, a persistent directed graph over training-corpus lemma--part-of-speech types, and DepMem-MLM, which couples graph-neighborhood candidate intersections with direction-aware occurrence-level convolution. We evaluate reconstruction conditioned on complete-sentence parses obtained before masking. On Penn Treebank and WikiText-2, 9.76M- and 15.24M-parameter models attain full-vocabulary reconstruction pseudo-perplexities of 8.00 and 8.50 on graph-covered sampled targets. With coverage of 73.1% and 65.5%, candidate-restricted top-1 accuracy reaches 46.6% and 41.8%, and top-5 accuracy reaches 61.5% and 55.6%, despite median candidate sets exceeding 150 types. A matched topology control favors dependency edges in every seed, while degree-preserving rewiring reduces candidate coverage from 72.1% to 40.3% in a separa
    
[^96]: 使用语料库构建的图将自回归语言模型约束到经证实的词元转移

    Constraining Autoregressive Language Models to Attested Token Transitions with a Corpus-Built Graph

    [https://arxiv.org/abs/2612.12206](https://arxiv.org/abs/2612.12206)

    提出将词元合并图（TMGs）集成到自回归语言模型中，通过基于图的嵌入初始化、训练时支持掩码和解码时字典树，将模型生成显式约束到语料库中经证实的词元转移上，在多个基准上取得了较低且稳定的受约束困惑度。

    

    有限语料库语言建模提供了一个机会，可以将局部生成约束显式化，而不是完全通过模型参数来学习它们。我们将词元合并图（Token-Merged Graphs, TMGs）——一种确定性转移记忆，它合并词元的所有出现位置并保留经证实的有向二元组——集成到自回归语言建模中。该集成结合了基于图信息的嵌入初始化、训练时的支持掩码，以及评估和解码阶段的词片字典树（trie）。WikiText-103 图占用 43.4MB，覆盖了 95.8% 的共享测试转移，而 WikiText-2 为 84.3%；BookCorpus 在约 13 亿词元的构建规模下表现出亚线性增长。在 PTB、WikiText-2 和 WikiText-103 上，93--136M 参数的模型在覆盖位置上分别实现了 14.45、11.61 和 13.57 的受约束困惑度，且三个随机种子的方差较低。三个种子的 PTB 对照实验表明，图初始化优于随机初始化和窗口-1 词（初始化）……

    arXiv:2612.12206v1 Announce Type: cross  Abstract: Finite-corpus language modeling offers an opportunity to make local generation constraints explicit rather than learn them entirely through model parameters. We integrate Token-Merged Graphs (TMGs), deterministic transition memories that merge all occurrences of a token and retain attested directed bigrams, into autoregressive language modeling. The integration combines graph-informed embedding initialization, training-time support masking, and a word-piece trie at evaluation and decoding. The WikiText-103 graph occupies 43.4MB and covers 95.8% of shared test transitions, versus 84.3% for WikiText-2; BookCorpus demonstrates sublinear growth at approximately 1.3B-token construction scale. On PTB, WikiText-2, and WikiText-103, 93--136M-parameter models achieve covered-position constrained perplexities of 14.45, 11.61, and 13.57 with low three-seed variation. Three-seed PTB controls favor graph initialization over random and window-1 word
    
[^97]: 面向视觉问答的无标注跨语言对齐

    Label-Free Crosslingual Alignment for Visual Question Answering

    [https://arxiv.org/abs/2612.12195](https://arxiv.org/abs/2612.12195)

    提出了一种无需标注的潜在图像对齐（LIA）方法，通过显式对齐跨语言的图像token隐状态，显著提升视觉语言模型在低资源语言上的视觉问答准确率。

    

    视觉语言模型在视觉问答（VQA）任务上表现出跨语言差异，即使允许模型使用英语等高资源语言进行推理也是如此。我们发现，这些差异在很大程度上可以由图像token在特定语言提示条件下的隐状态表示差异所预测。我们提出了潜在图像对齐，这是一种简单的干预方法，通过显式对齐跨语言的图像token隐状态来促进跨语言迁移，且不需要真实标注。具体而言，我们将八种低资源语言的隐状态对齐到三种高资源语言（英语、中文、俄语）的隐状态。我们发现LIA非常有效，在四个数据集和三种模型规模上平均将VQA准确率提升5.9个百分点，其中对最低资源语言的提升高达28个百分点。此外，我们发现LIA能够泛化到四种留出语言……（摘要原文在此处截断）

    arXiv:2612.12195v1 Announce Type: new  Abstract: Vision-language models show crosslingual disparities on visual question answering (VQA) tasks, even when the model is allowed to reason in a high-resource language like English. We find that these disparities are largely predicted by differences in hidden-state representations of image tokens when conditioned on a prompt in a particular language.   We propose Latent Image Alignment (LIA), a simple intervention that explicitly aligns image token hidden states across languages to facilitate crosslingual transfer, without requiring gold labels. Specifically, we align hidden states for eight low-resource languages to match those of three high-resource languages (English, Chinese, Russian). We find that LIA is highly effective, improving VQA accuracy by an average of 5.9 pp across four datasets and three model sizes, with improvements up to 28 pp for the lowest-resource language. Furthermore, we find that LIA generalizes to four held-out lang
    
[^98]: 话语边界塑造语言模型中的上下文检索

    Discourse Boundaries Shape Context Retrieval in Language Models

    [https://arxiv.org/abs/2612.12193](https://arxiv.org/abs/2612.12193)

    本研究揭示了话语边界（如标点和聊天模板分隔符）的放置会强化语言模型的归纳能力，且无论边界位于线索前还是目标前都能增强检索效果，机制分析将向前显著性效应定位于重复线索后首个词元的上下文表示。

    

    话语边界如何影响语言模型从上下文中检索哪些信息？我们使用受控的随机词元序列和自然语言提示，研究了标点符号和聊天模板分隔符的作用。在各项任务中，边界的放置位置会强化归纳能力，并改变相互竞争的上下文关联的相对影响力。令人惊讶的是，无论话语边界位于线索之前还是位于较早的目标之前，都会出现类似的提升，这既放大了向后检索，也增强了向前显著性。我们在 Pythia 2.8B、Qwen 2.5（1.5B、3B、7B 基础版和指令版）、Gemma 4（E2B、E2B-it、E4B、E4B-it）、SmolLM2、Falcon 3 和 OLMo 2 等多种模型中观察到了这些效应。对 GPT-2 small 的机制分析表明，大部分向前显著性效应源于紧随重复线索首次出现之后的词元的上下文化表示，并通过相对较少的一组注意力头键/值通路传递。

    arXiv:2612.12193v1 Announce Type: cross  Abstract: How do discourse boundaries influence which information language models retrieve from context? We study punctuation and chat-template delimiters using controlled random-token sequences and natural-language prompts. Across tasks, boundary placement strengthens induction and changes the relative influence of competing context associations. Rather surprisingly, a similar boost occurs whether a discourse boundary is before the cue or before the earlier target, amplifying backward retrieval as well as forward salience. We observe these effects across Pythia 2.8B, Qwen 2.5 (1.5B, 3B, 7B base and instruct), Gemma 4 (E2B, E2B-it, E4B, E4B-it), SmolLM2, Falcon 3, and OLMo 2. Mechanistic analysis in GPT-2 small localizes most of the forward salience effect to the contextualized representation of the token immediately following the first occurrence of a repeated cue, carried through a relatively small set of attention-head key/value pathways. Bou
    
[^99]: 基于自然语言推理与描述的可扩展语音质量评估

    Towards Scalable Speech Quality Assessment with Natural Language Reasoning and Descriptions

    [https://arxiv.org/abs/2612.12166](https://arxiv.org/abs/2612.12166)

    该论文提出了一种自动化数据集构建框架，生成了1000小时的多语言描述性语音质量评估数据集AutoSQA-1k，用其训练的大型音频语言模型在六个未见数据集上取得了显著的评估性能提升。

    

    描述性语音质量评估（SQA）将数值评分与自然语言推理相结合，但严重受限于人工标注的高昂成本。为了克服这一可扩展性瓶颈，我们提出了一种自动化数据集构建框架，利用受控的合成退化、基于预训练SQA模型的多维伪标签，以及由大语言模型（LLM）驱动的文本生成。借助该框架，我们构建了AutoSQA-1k，这是一个包含24.6万个语音片段的1000小时多语言数据集。我们通过微调大型音频语言模型对该数据集进行验证，并将其与人工标注的QualiSpeech基线进行比较。结果表明，在AutoSQA-1k上训练，在六个未见过的有人工评分的数据集上取得了0.055至0.312的皮尔逊相关系数（PCC）绝对增益。此外，我们的实验显示，模型在噪声与失真检测以及出现时间区间判断方面也有所改进。

    arXiv:2612.12166v1 Announce Type: cross  Abstract: Descriptive speech quality assessment (SQA) bridges numerical ratings with natural-language reasoning but is severely constrained by the cost of human annotation. To overcome this scalability limit, we introduce an automated dataset construction framework, leveraging controlled synthetic degradations, multi-dimensional pseudo-labeling via pretrained SQA models, and LLM-driven text generation. Using this framework, we create AutoSQA-1k, a 1,000-hour multilingual dataset comprising 246k speech clips. We validate this dataset by fine-tuning a large audio language model and compare it against the human-annotated QualiSpeech baseline. Results show that training on AutoSQA-1k yields absolute Pearson correlation coefficient (PCC) gains of 0.055 to 0.312 across six unseen human-rated datasets. Further, our experiments suggest improvement in noise and distortion detection, as well as interval of occurrence.
    
[^100]: 何时再次观察：为高效计算机使用智能体学习观察边界

    When to Look Again: Learning Observation Boundaries for Efficient Computer-Use Agents

    [https://arxiv.org/abs/2612.12163](https://arxiv.org/abs/2612.12163)

    该论文提出BoundaryTrace方法，将单操作演示转换为多操作监督数据，教会计算机使用智能体判断何时可以连续执行多个操作而无需再次观察屏幕，从而显著提升GUI操作效率。

    

    计算机使用智能体通常在每次模型调用中仅执行一个GUI操作，反复处理新的屏幕截图和不断增长的交互历史。然而，单次观察可能足以规划多个连续操作。例如，智能体可以在单次响应中点击可见的搜索框、输入已知的查询内容并按下回车键，而无需再次观察。因此，智能体必须决定何时可以继续操作、何时需要再次观察，我们将这一决策形式化为“学习观察边界”问题。现有的训练用GUI轨迹并未标明哪些操作可以被分组，而简单地合并相邻步骤可能会迫使智能体在收到所需反馈之前就采取行动。为解决这一问题，我们提出了BoundaryTrace，它将单操作演示转换为多操作监督数据，利用步骤追踪证据来识别哪些操作可以在无需新观察的情况下被分组，并记录每个操作如此处理的原因……

    arXiv:2612.12163v1 Announce Type: new  Abstract: Computer-use agents (CUAs) often execute one GUI operation per model call, repeatedly processing a new screenshot and a growing interaction history. However, a single observation can suffice to plan several consecutive operations. For example, an agent can click a visible search field, type a known query, and press Enter in a single response without observing again. An agent must therefore decide when it can continue acting and when it needs to look again, a decision we formulate as learning observation boundaries. Existing training GUI trajectories do not indicate which operations can be grouped, and simply merging adjacent steps may force the agent to act before receiving the feedback it needs. To address this, we introduce BoundaryTrace, which converts single-operation demonstrations into multi-operation supervision, using step-traced evidence to identify which operations can be grouped without a new observation and recording why each
    
[^101]: 《大语言模型能力并非一个标量：用路径一致性与采样指纹测量推理模型行为的形态》

    LLM Capability Is Not a Scalar: Measuring the Shape of Reasoning-Model Behavior with Path Consistency and Sampling Fingerprints

    [https://arxiv.org/abs/2612.12138](https://arxiv.org/abs/2612.12138)

    本文提出推理路径一致性（RPC）与参数化采样指纹（PSF）两种测量工具，证明单一的 Pass@1 准确率是一种有损的评价指标，准确率相同的推理模型在推理路径一致性和准确率随采样次数扩展的方式上可能存在显著差异。

    

    推理模型几乎完全通过单一的准确率数字进行比较，通常是基准测试上的 Pass@1。但这个数字是一种有损投影：它将模型产生答案的方式压缩为“首次尝试是否正确”，丢弃了与实际部署直接相关的信息。我们通过固定准确率并观察还有什么会变化，证明了这种丢失的结构确实存在：两个 Pass@1 几乎相同的模型，在多次重复尝试中推理路径的一致性上可能差异显著，并且随着尝试次数的累积，其准确率的扩展方式也可能截然不同。我们为此引入了两种互补的测量工具。推理路径一致性（RPC）从词汇、结构和语义三个维度量化模型在多次重复尝试中推理路径的相似程度，并为其语义变体提供了初步的人类对齐验证证据。参数化采样指纹（PSF）为模型的 Pass@k 轨迹拟合一条三参数曲线，

    arXiv:2612.12138v1 Announce Type: new  Abstract: Reasoning models are compared almost entirely by a single accuracy number, typically Pass@1 on a benchmark. But this number is a lossy projection: it collapses how a model produces an answer down to whether its first attempt is correct, discarding information that bears directly on deployment. We show that this lost structure is real by holding accuracy fixed and asking what still varies: two models with nearly identical Pass@1 can differ sharply in how consistently they reason across repeated attempts, and in how their accuracy scales as attempts accumulate. We introduce two complementary instruments for measuring it. Reasoning Path Consistency (RPC) quantifies how similar a model's reasoning paths are across repeated attempts, along lexical, structural, and semantic axes, with preliminary human-alignment evidence for its semantic variant. Parametric Sampling Fingerprints (PSF) fit a three-parameter curve to a model's Pass@k trajectory,
    
[^102]: Cekura Bench：在线索锚定扰动下对实时语音智能体进行基准测试

    Cekura Bench: Benchmarking Realtime Voice Agents Under Cue-Anchored Perturbations

    [https://arxiv.org/abs/2612.12131](https://arxiv.org/abs/2612.12131)

    该论文提出 Cekura Bench 基准，将打断、沉默等扰动锚定在来电脚本的具体台词上以确保各系统在对话同一位置受扰，并结合重复实时通话与对工具写入参数的精确评分，在 82 个真实场景中对实时语音智能体进行更严格、更可靠的评测。

    

    语音智能体基准测试如今已能够重复试验并检查工具调用，但很少有基准能够同时结合重复的实时通话、对智能体写入值的精确检查、以及在各被测系统间一致放置的扰动。在生产级电话线路上，一个五次通话中只有四次能完成的模型是不可用的，而且它通过工具写入的值与其所说的话同样重要。Cekura Bench 在两个工作流中涵盖了 82 个场景：诊所预约调度和一个合规性要求严格的 Medicare（联邦医疗保险）受理热线。每个场景都是一次与智能体进行的多轮实时音频通话，智能体的工具连接到模拟后端，因此其传递的参数可以被精确评分。打断、沉默和噪声被附加到来电者条件脚本的特定台词行上，而非绑定到时间点，因此对于每个被测系统，给定事件都会在对话的相同位置被触发。对录音和转写文本的审计发现，脚本设定的打断、沉默或咳嗽在 468 次通话中的 460 次中如期执行。一个场景只有在……（原文截断）

    arXiv:2612.12131v1 Announce Type: cross  Abstract: Voice-agent benchmarks now repeat trials and check tool calls, but few combine repeated live calls, exact checks of the values an agent writes, and perturbations placed consistently across systems. On a production phone line a model that completes a call four times in five is not usable, and the values it writes through its tools matter as much as what it says. Cekura Bench covers 82 scenarios in two workflows, clinic scheduling and a compliance-heavy Medicare intake line. Each is a live multi-turn audio call against an agent whose tools are mock backends, so the arguments it passes are graded exactly. Interruptions, silences and noise are attached to lines of the caller's conditional script rather than to times, so a given event is scheduled at the same point in the dialogue for every system. An audit of recordings and transcripts found the scripted interruption, silence or cough executed in 460 of 468 calls. A scenario counts only wh
    
[^103]: MedGemma 2 的医学能力提升有多稳健？一项针对其自身基座模型的独立、数据污染感知审计

    How robust are MedGemma 2's medical gains? An independent, contamination-aware audit against its own base model

    [https://arxiv.org/abs/2612.12130](https://arxiv.org/abs/2612.12130)

    本文对 MedGemma 2 相对其基座模型 Gemma 4 的医学能力提升进行了预先设定假设、考虑数据污染的独立审计，复现了 MedQA 上 +8.3 个百分点的增益，并发现该增益在被列为训练数据的数据集上并未更大，而是在 MedXpertQA 上最为显著。

    

    MedGemma 2 是 Gemma 4 经过医学领域后训练的版本，其架构保持不变。其开发者报告称其在 MedQA 上相比 Gemma 4 有 8.3 个百分点的提升，且其模型卡中将 MedQA、MedMCQA 和 PubMedQA 列为训练数据。我们对 MedGemma 2 与其自身基座模型（两者共享相同的架构、分词器和聊天模板）进行了独立审计，并在主要实验之前预先设定了假设。我们在六个多项选择基准上测试了 4B 模型，其中三个在模型卡的训练数据列表中被提及，三个未被提及，并在开启与关闭思考模式、以及模型卡采样设置和贪心解码条件下进行测试。我们通过保持答案不变的扰动、似然与选项补全探针，以及一个将 MedQA 测试集一半注入 Gemma 4 进行污染的阳性对照实验来评估数据污染。MedQA 的提升得到了复现（84.0% vs 75.6%，+8.3 个百分点，95% CI 6.0 至 10.7）。该提升在被列为训练数据的数据集上并未更大，而在 MedXpertQA 上最大（……原文摘要在此处截断）。

    arXiv:2612.12130v1 Announce Type: cross  Abstract: MedGemma 2 is a medically post-trained version of Gemma 4 with an unchanged architecture. Its developer reports an 8.3-point MedQA gain over Gemma 4, and its model card names MedQA, MedMCQA and PubMedQA among its training data. We audited MedGemma 2 against its own base model, which shares its architecture, tokenizer and chat template, with hypotheses specified before the main experiments. We tested the 4B models on six multiple-choice benchmarks, three named in the card's training-data list and three not, with thinking on and off, under the card's sampling settings and greedy decoding. We assessed contamination with answer-preserving perturbations, likelihood and option-completion probes, and a positive control in which we contaminated Gemma 4 with half of the MedQA test set. The MedQA gain replicated (84.0% vs 75.6%, +8.3 points, 95% CI 6.0 to 10.7). It was not larger on datasets named as training data and was largest on MedXpertQA (
    
[^104]: BRIDGE：一个用于LLM偏见检测广义评估的偏见语域整合数据集

    BRIDGE: A Bias Register-Integrated Dataset for Generalized Evaluation of LLM Bias Detection

    [https://arxiv.org/abs/2612.12091](https://arxiv.org/abs/2612.12091)

    该论文提出了包含19,420个句子、覆盖正式机构文本与非正式社交媒体文本的BRIDGE偏见评估基准数据集，并揭示了LLM偏见检测中“语域极性翻转”（RPF）这一系统性失败模式——模型在正式文本中漏检有害偏见，却将中性的非正式文本误判为有害。

    

    arXiv:2612.12091v1 公告类型：新论文 摘要：大语言模型（LLM）越来越多地被用于在机构环境中识别歧视性或有害语言，而这些环境中的文本通常是正式的、法律化的、面向政策的。然而，现有的LLM偏见评估框架主要依赖于非正式的、合成的、众包的或社交媒体风格的文本，导致基准语域与实际部署语域之间存在结构性不匹配。跨越正式与非正式语域，我们观察到一种系统性的失败模式，我们称之为“语域极性翻转”（Register Polarity Flip, RPF）：八个被评估的LLM在正式文本中对有害偏见的检测不足，同时却将中性的非正式文本过度标记为有害，且这一方向性在各个模型之间保持一致。为了研究这一失败模式，我们引入了BRIDGE（偏见语域整合数据集），这是一个包含19,420个句子的基准数据集，涵盖美国机构文本和非正式社交媒体文本，并在统一的三分类体系（有害、无害……）下进行标注。

    arXiv:2612.12091v1 Announce Type: new  Abstract: Large Language Models (LLMs) are increasingly being used to identify discriminatory or harmful language in institutional settings, where text is often formal, legalistic, and policy-oriented. However, existing bias evaluation frameworks for LLMs largely rely on informal, synthetic, crowd-sourced or social-media-style text, creating a structural mismatch between benchmark registers and deployment registers. Across formal and informal registers, we observe a systematic failure mode, which we call the Register Polarity Flip (RPF): eight evaluated LLMs under-detect harmful bias in formal text while over-flagging neutral informal text as harmful, with consistent directionality across models. To study this failure mode, we introduce BRIDGE (Bias Register-Integrated Dataset for Generalized Evaluation), a 19,420-sentence benchmark spanning US institutional text and informal social media text under a unified three-way taxonomy of harmful, harmles
    
[^105]: DeciderGraph：利用决策模型与程序图高效执行多步骤智能体任务

    DeciderGraph: Efficient Execution of Multi-step Agentic Tasks with Decision Models and Procedural Graphs

    [https://arxiv.org/abs/2612.12067](https://arxiv.org/abs/2612.12067)

    DeciderGraph框架让小型决策模型充当分类器来执行程序图，在强制执行程序步骤的同时，将每个正确答案的推理成本相比生成式LLM基线降低了9至170倍。

    

    许多企业工作流程会大规模应用相同的程序，并且在程序的每个节点处，都需要决定接下来遵循哪条路径。大语言模型（LLM）智能体在每一步都会生成文本，这可能成本高昂，而近期一些为模型提供程序化指导的方法会进一步增加成本。此外，这种基于指导的方法并不能确保程序步骤得到强制执行。我们提出了DeciderGraph，一个使用小型决策模型来执行给定程序图的框架。该程序图确定允许执行哪些操作，而模型则充当分类器，从为每个问题指定的选项中进行选择。在两个基准测试中，生成式LLM基线在每个正确答案上的推理成本是采用90亿参数Elephant-1模型的DeciderGraph的9至170倍。此外，我们还证明，根据工作流程的不同，对决策模型进行LoRA适配或选择性地升级到推理（模型）……（摘要截断）

    arXiv:2612.12067v1 Announce Type: new  Abstract: Many enterprise workflows apply the same procedure at scale, and at each juncture within a procedure, decisions are made about which path to follow. Large language model (LLM) agents generate text at every step, which can be costly, and recent methods that provide procedural guidance to the model increase cost further. Moreover, this guidance-based approach does not ensure that procedural steps are enforced. We introduce DeciderGraph, a framework which executes a given procedural graph with a small decision model. The graph determines which actions are permitted, and the model acts as a classifier, choosing from the options specified for each question. Across two benchmarks, generative LLM baselines incur 9--170 times the inference cost per correct answer of DeciderGraph with the 9B-parameter Elephant-1. Additionally, we demonstrate that, depending on the workflow, LoRA adaptation of the decision model or selective escalation to a reason
    
[^106]: 压缩如何破坏长思维链：坍缩、膨胀与不终止

    How Compression Breaks Long Chain-of-Thought: Collapse, Dilation and Non-Termination

    [https://arxiv.org/abs/2612.11997](https://arxiv.org/abs/2612.11997)

    严重压缩（3比特量化或50%剪枝）会导致推理模型的长思维链以词元循环或无限延长轨迹两种形式陷入不终止，翻倍预算和强制回答均难以挽回损失，而经过校准的4比特量化是更安全的实用方案。

    

    压缩后的推理模型通常仅通过单一生成预算下的单一准确率数值进行验证，这掩盖了长思维链是如何被破坏的。我们研究了来自三个系列的六个推理模型的84种压缩变体-任务组合，涵盖数学、科学、通用推理和代码领域。严重压缩（3比特权重或50%稀疏度）在49个组合中的48个里显著增加了不终止现象（经Holm校正），并表现为两种形式：剪枝和未校准的3比特量化主要产生词元周期性循环，即使将预算翻倍也仅能解决其中1%；而3比特GPTQ量化则主要产生无循环的长推理轨迹，其中许多能在翻倍预算内结束。强制生成答案平均可挽回20%的损失，因此这种失效主要并非停止机制的问题。真实的llama.cpp内核复现了这些现象，包括1比特格式下的完全无法终止。由此得出实用指导：经过校准的4比特量化的大模型在同等条件下接近较小的稠密模型。

    arXiv:2612.11997v1 Announce Type: cross  Abstract: Compressed reasoning models are usually validated by one accuracy value at one generation budget, which hides how long chain-of-thought breaks. We study 84 compressed variant-task combinations of six reasoning models from three families, on math, science, general reasoning and code. Severe compression (3-bit weights or 50% sparsity) raises non-termination in 48 of 49 combinations (Holm-corrected), in two forms. Pruning and uncalibrated 3-bit quantization mostly produce token-periodic loops, of which doubling the budget resolves 1%; GPTQ at 3 bits mostly produces long traces without a loop, many of which end within a doubled budget. Forcing an answer recovers a median of 20% of the loss, so the failure is not mainly one of stopping. Real llama.cpp kernels reproduce it, including total non-termination in a 1-bit format. Practical guidance follows: calibrated 4-bit quantization of a larger model is close to a smaller dense model at equal 
    
[^107]: 内部表示能否揭示幻觉？基于大语言模型的预测性、几何性与干预性证据

    Do Internal Representations Reveal Hallucinations? Predictive, Geometric, and Intervention Evidence Across LLMs

    [https://arxiv.org/abs/2612.11983](https://arxiv.org/abs/2612.11983)

    本文通过预测探测、神经元干预和表示几何三方面证据证明，大语言模型的内部激活中已编码事实性相关信号，可用轻量级MLP探测器高效检测幻觉，在LLaMA-2-7B上达到0.846的AUROC。

    

    大型语言模型（LLM）可能生成流畅但缺乏事实依据的回答，这在科学、教育和决策支持等场景中带来安全性与可靠性风险。现有的幻觉检测器通常依赖检索、重复采样或外部验证，从而增加了延迟和部署复杂性。本文检验事实性相关信号是否已经编码在模型的内部激活中，并可通过轻量级方法读取出来。我们提出了一项三支柱的多维实证研究——预测性探测、探索性神经元干预分析和表示几何分析——并在所有三个支柱中使用LLaMA-2-7B作为共享骨干模型。预测支柱在LLaMA-2-7B（主要）和Qwen2.5-7B（次要）的最终层汇总特征上训练紧凑的MLP探测模型，语料库为包含2,317个样本的问答数据集。LLaMA-2-7B检测器达到AUROC 0.8462 ± 0.0082（5个随机种子均值……）（注：原文摘要在此处截断）。

    arXiv:2612.11983v1 Announce Type: new  Abstract: Large language models (LLMs) can produce fluent answers that are factually unsupported, creating safety and reliability risks in scientific, educational, and decision-support settings. Existing hallucination detectors often depend on retrieval, repeated sampling, or external verification, increasing latency and deployment complexity. This paper tests whether factuality-relevant signals are already encoded in internal activations and can be read out with lightweight methods. We present a three-pillar multi-faceted empirical investigation --- predictive probing, exploratory neuron intervention analysis, and representational geometry --- using LLaMA-2-7B as a shared backbone across all three pillars. The predictive pillar trains compact MLP probes on final-layer summary features from LLaMA-2-7B (primary) and Qwen2.5-7B (secondary) on a combined 2,317-sample QA corpus. The LLaMA-2-7B detector reaches AUROC 0.8462 $\pm$ 0.0082 (5-seed mean $\
    
[^108]: FlashMEM：连接智能体记忆与高效LLM推理

    FlashMEM: Bridging Agent Memory and Efficient LLM Inference

    [https://arxiv.org/abs/2612.11982](https://arxiv.org/abs/2612.11982)

    提出FlashMem框架，通过协同设计智能体记忆组织与LLM推理服务，利用重复文本片段的计算复用，在提供即时可用上下文的同时支持按需访问原始证据，显著降低长周期智能体任务的记忆构建与推理成本。

    

    LLM智能体日益面临需要在扩展交互历史之上进行持续推理的长周期任务。智能体需要记住什么取决于它未来会被问到什么，但记忆必须提前很久构建。为了应对多样化的未来查询，现有系统倾向于保留越来越丰富的记忆，从而导致构建成本和推理成本双双攀升。然而，保留对历史信息的访问并不需要在构建的记忆中留存全部内容。基于这一洞察，我们提出了FlashMem，一个协同设计智能体记忆与LLM服务的框架。其记忆组织方式既提供可直接使用的上下文，又能引导按需访问原始证据。在服务层面，我们观察到记忆工作负载在不同提示组合下会反复处理相同的文本片段，这暴露出超越共享前缀的大量计算复用机会。该服务引擎利用……

    arXiv:2612.11982v1 Announce Type: new  Abstract: LLM agents increasingly face long-horizon tasks requiring sustained reasoning over extended interaction histories. What agents need to remember depends on what they will be asked, yet memory must be constructed well in advance. To accommodate diverse future queries, existing systems tend to preserve increasingly rich memories, driving up both construction and inference costs. However, preserving access to historical information does not require retaining all of it in constructed memory. Building on this insight, we introduce FlashMem, a framework that co-designs agent memory and LLM serving. Its memory organization provides readily usable context while guiding on-demand access to original evidence. At the serving level, we observe that memory workloads repeatedly process the same text segments under varying prompt compositions, exposing substantial opportunities for computation reuse beyond shared prefixes. The serving engine exploits th
    
[^109]: 超越归约：通过有效不可分性形式化不可判定性

    Beyond Reduction: Formalizing Undecidability Via Effective Inseparability

    [https://arxiv.org/abs/2612.11972](https://arxiv.org/abs/2612.11972)

    该论文在 Rocq 证明助手中形式化了基于有效不可分性的不可判定性证明理论（包括 Myhill 与 Smullyan 的经典完备性结果），并将其应用于证明克莱尼代数在添加交换律等式后项相等问题的不可判定性。

    

    证明一个问题的不可判定性通常最容易通过归约方法完成：提供一个从已知不可判定问题到目标问题的可计算转换。然而，有些问题难以用这种传统技术证明，而使用有效不可分性技术则能得到更为简洁的证明。我们将这一理论形式化并贡献给两个姊妹 Rocq 可计算性库，其中包括源自 Myhill 和 Smullyan 在 20 世纪 50、60 年代的两个结果，即任意一对有效不可分集合中的每一个集合都是 Σ₀¹-完备的。作为案例研究，我们将这一成果应用于克莱尼代数理论中最近的一个不可判定性结果：在变量上添加交换律等式会使项相等性变得不可判定。该应用展示了这一新接口的实用性，并为其他领域的类似证明提供了模板。

    arXiv:2612.11972v1 Announce Type: new  Abstract: Proving the undecidability of a problem is often most easily accomplished by the method of reduction: provide a computable translation from a known undecidable problem into the one of interest. Some problems resist proof by this traditional technique and allow much cleaner proof by the technique of effective inseparability. We contribute a formalization of this theory to two sibling Rocq computability libraries, including two results due to Myhill and Smullyan from the 1950's and 60's showing that each of any pair of effectively inseparable sets are $\Sigma_0^1$-complete.   As a case study, we apply our development to a recent undecidability result from the theory of Kleene algebra: adding commutativity equations on variables causes term equality to become undecidable. This application demonstrates the utility of this new interface and provides a template for similar proofs in other domains.
    
[^110]: Mortgage-Bench：面向端到端房贷贷款处理智能体的基准测试

    Mortgage-Bench: A Benchmark for End-to-End Mortgage Loan Processing Agents

    [https://arxiv.org/abs/2612.11965](https://arxiv.org/abs/2612.11965)

    该论文提出了 Mortgage-Bench，首个用于评估房贷贷款处理智能体端到端完整工作流程（证据收集、冲突调和、规则应用与信贷决策）的合成基准，评测显示当前最强的语言模型通过率仅约38%，揭示了现有大模型在复杂信贷决策任务上的不足。

    

    房贷处理智能体必须从大量文档中收集证据、调和冲突、应用贷款项目规则，并为信贷决策提供依据。现有评估仅测试孤立的文本抽取或问答，而非这一完整工作流程。Mortgage-Bench 是一个包含150个案例的合成基准，涵盖 FHA、VA、USDA、巨额贷款（jumbo）和 DSCR 等贷款类型，分为三个难度级别。智能体需要完成并引用申请材料、调和冲突、标记风险、评估就绪状态，并给出“批准（Approve）、暂停（Suspend）或拒绝（Deny）”的建议。六个加权组成部分构成0到1的评分；错误决策会将分数上限限制在0.50，案例的通过线为0.80。在每个案例有三次尝试机会并使用标准提示词（该提示词几乎不透露决定黄金标准的合成贷款项目阈值，并要求智能体倾向于选择“暂停”）的情况下，Claude Sonnet 5.5 和 GPT-5.6 Luna 的通过率约为38%，而 Gemini 3.8 Flash 则无一通过。一个不使用语言模型、直接应用这些阈值的文档启发式方法……（摘要原文在此处截断）

    arXiv:2612.11965v1 Announce Type: new  Abstract: Mortgage processing agents must gather evidence from many documents, resolve conflicts, apply program rules, and justify a credit decision. Existing evaluations test isolated extraction or question answering, not this workflow. Mortgage-Bench is a synthetic benchmark of 150 cases across FHA, VA, USDA, jumbo, and DSCR loans at three difficulty levels. The agent completes and cites an application, reconciles conflicts, flags risks, assesses readiness, and recommends Approve, Suspend, or Deny. Six weighted components give a score from 0 to 1; a wrong decision caps the score at 0.50, and a case passes at 0.80. With three tries per case and the standard prompt, which states few of the synthetic program thresholds that set the gold decisions and asks agents to prefer Suspend, Claude Sonnet 5.5 and GPT-5.6 Luna passed about 38% of attempts and Gemini 3.8 Flash passed none. A document heuristic with no language model, which applies those thresho
    
[^111]: AI智能体并非代理人：关于AI委托中信义义务与问责的研究议程

    AI Agents Are Not Agents: A Research Agenda for Fiduciary Duties and Accountability in AI Delegation

    [https://arxiv.org/abs/2612.11930](https://arxiv.org/abs/2612.11930)

    本文通过62份文献的主题综述指出，当前学界日益将AI智能体视为独立于提供商、以用户为委托人的信义受托人，但这种直觉性框架可能掩盖提供商的实际控制与法律责任分配，因此提出了研究AI委托中信义义务与问责机制的研究议程。

    

    从律师到房地产经纪人，委托人向代理人的委托在人类社会中无处不在。信义原则长期以来规范着人际关系中被委托的裁量权，保护那些容易遭受代理人滥用职权的弱势一方。法律学术界的早期提案曾借鉴这些原则来约束数字平台提供商对个人数据的滥用。AI智能体在执行受托任务时拥有的裁量权，引发了与人类代理人更直接的比较。我们对62份学术、政策和从业者文献的主题综述揭示了一场“信义转向”：忠诚义务的期望日益聚焦于AI智能体本身，将其视为独立于其提供商的实体，并通常将用户定位为其委托人。然而，这种看似直观的关系可能掩盖提供商的持续控制以及法律责任的分配问题。如果不仔细审视人类代理人与AI智能体之间的结构性差异……

    arXiv:2612.11930v1 Announce Type: cross  Abstract: From lawyers to real estate brokers, delegation from principals to agents is ubiquitous in human society. Fiduciary principles have long governed entrusted discretion in human relationships, protecting those vulnerable to their agents' abuse. Earlier proposals in legal scholarship drew on these principles to constrain digital platform providers' exploitation of personal data. AI agents' discretion in carrying out delegated tasks invites a more direct comparison with human agents. Our thematic review of 62 academic, policy, and practitioner sources traces a fiduciary turn in which expectations of loyalty increasingly focus on the AI agent itself, viewed as distinct from its provider, often with the user positioned as its principal. However, this seemingly intuitive relationship can obscure continuing provider control and the allocation of legal responsibilities. Without close scrutiny of the structural differences between human and AI a
    
[^112]: 记住，但丢掉时钟：面向多模态扩散语言模型的免训练去噪残差方法

    Remember, but Drop the Clocks: Training-Free Denoising Residuals for Multimodal Diffusion Language Models

    [https://arxiv.org/abs/2612.11920](https://arxiv.org/abs/2612.11920)

    该论文提出了一种免训练的“去噪残差”机制，通过减去注意力输出所编码的去噪进度信息后将其传递到下一个去噪步骤，在多模态扩散语言模型中实现了跨步骤的计算复用，且无需修改模型权重和架构。

    

    扩散语言模型正成为自回归模型的一种极具吸引力的替代方案，其多模态变体现在已能同时处理视觉理解与图像生成任务。然而，在推理阶段，每一个去噪步骤都是孤立运行的，会丢弃其刚刚计算出的连续表示。现有的解决方案要么在纯文本模型上学习跨步骤的通道，要么仅在当前步骤内进行干预而不复用过去的计算。在本工作中，我们提出了“去噪残差”，这是一种建立在简单原则之上的免训练机制：保留模型已经计算出的内容，丢弃它是何时被计算的。去噪残差将每个注意力输出传递到下一个去噪步骤，同时减去其所编码的去噪进度信息。我们证明了这种时间信号在被掩码的词元与已解码的词元之间存在差异，并通过为每个词元状态设置一个时钟来估计它，同时完全保持模型权重和架构不变。在五个多模态扩散模型（摘要在此处被截断）

    arXiv:2612.11920v1 Announce Type: cross  Abstract: Diffusion language models are emerging as a compelling alternative to autoregressive models, and their multimodal variants now address visual understanding and image generation. At inference time, however, each denoising step works in isolation, discarding the continuous representations it has just computed. Existing remedies either learn a channel across steps on text-only models, or intervene within the current step without reusing past computation. In this work, we propose Denoising Residuals, a training-free mechanism built on a simple principle: keep what the model has computed, drop when it was computed. Denoising Residuals carries each attention output to the next denoising step after subtracting the denoising progress it encodes. We show that this temporal signal differs between masked and decoded tokens, and estimate it with one clock per token state, leaving weights and architecture untouched. On five multimodal diffusion mod
    
[^113]: 沿预训练轨迹复用任务向量：预测与加速后训练评估

    Task Vector Reuse Along Pre-Training Trajectories: Predicting and Accelerating Post-Training Evaluation

    [https://arxiv.org/abs/2612.11879](https://arxiv.org/abs/2612.11879)

    该论文提出沿预训练轨迹将锚点检查点的任务向量迁移复用到其他检查点，以此低成本地预测和加速各检查点的后训练评估表现，替代昂贵的“先SFT后评估”流程。

    

    评估预训练轨迹上各检查点的后训练潜力，通常需要对每个检查点分别进行一次监督微调（SFT），随后再进行下游评估。我们将这一流程称为“先SFT后评估”，当考虑大量检查点时，其成本可能非常高昂。我们研究了任务向量复用作为一种更低成本的替代方案，即将任务向量从锚点检查点迁移到同一预训练轨迹上的其他检查点。在四种不同预训练设置的轨迹上，我们发现任务向量迁移能够为预训练检查点赋予后训练能力。然而，随着目标检查点离锚点越来越远，与“先SFT后评估”相比的分数差距往往增大，而检查点排名的一致性通常会随着使用更靠后的锚点而提升。我们对模型权重模式的分析发现，任务向量与预训练权重变化几乎正交，其范数变化很小……

    arXiv:2612.11879v1 Announce Type: cross  Abstract: Evaluating the post-training potential of checkpoints along a pre-training trajectory can require a separate supervised fine-tuning (SFT) run for every checkpoint, followed by downstream evaluation. We call this procedure SFT-then-Eval, and it can be costly when many checkpoints are considered. We study task vector reuse as a lower cost alternative, transferring the task vector from an anchor checkpoint to other checkpoints along the same pre-training trajectory. Across four trajectories of different pre-training settings, we find that task vector transfer can equip pre-training checkpoints with post-training capabilities. However, the score gap from SFT-then-Eval tends to grow as the target moves farther from the anchor, while checkpoint ranking consistency generally improves with later anchors. Our analysis of model weight patterns finds that the task vector is nearly orthogonal to the pre-training weight change, its norm varies litt
    
[^114]: 当循环闭合时：诊断与修复小型工具使用智能体的RLVR

    When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents

    [https://arxiv.org/abs/2612.11854](https://arxiv.org/abs/2612.11854)

    该论文通过受控实验发现七种单轮RLVR目标形式均无法超越小型工具使用智能体的SFT初始化表现，根本原因是导致评估失败的多轮轨迹病理从不出现于单轮rollout中而使奖励失明，瓶颈在于信息而非探索。

    

    在蒸馏轨迹上进行监督微调（SFT）之后，单轮可验证奖励强化学习（RLVR）是对小型工具使用智能体进行后训练的默认方案。我们报告了一项受控的无效结果：在涵盖token级、序列级、块级和多目标级比率的七种RLVR目标形式中，共享同一锚定检查点、奖励堆栈和训练预算，没有任何一种形式能够在种子噪声范围之外超越其SFT初始化表现。训练遥测数据揭示了原因：在线策略重要性比率退化为1，组内奖励方差过早坍缩，而主要的评估失败来源——诸如冗余重载循环等多轮轨迹病理——从未在单轮rollout中出现，使得奖励信号对此“视而不见”。提高rollout熵可以延长梯度存活的窗口期，但对结果毫无改变：瓶颈在于信息，而非探索。我们通过执行工具循环来闭合环路……（原文摘要在此处截断）

    arXiv:2612.11854v1 Announce Type: cross  Abstract: Single-turn reinforcement learning with verifiable rewards (RLVR) is the default recipe for post-training small tool-use agents after supervised fine-tuning (SFT) on distilled trajectories. We report a controlled null result: across seven RLVR objective formulations, spanning token-, sequence-, chunk-, and multi-objective-level ratios, sharing one anchor checkpoint, reward stack, and training budget, no formulation improves over its SFT initialization beyond seed noise. Training telemetry reveals why. On-policy importance ratios degenerate to unity, within-group reward variance collapses early, and the dominant evaluation failures, multi-turn trajectory pathologies such as redundant-reload loops, never occur inside single-turn rollouts, leaving the reward blind. Raising rollout entropy extends gradient-alive windows yet moves outcomes by nothing: the bottleneck is information, not exploration. We close the loop by executing the tool lo
    
[^115]: 错误会级联但答案幸存：数学思维链推理中的自激错误动力学

    Errors Cascade but Answers Survive: Self-Exciting Error Dynamics in Mathematical Chain-of-Thought Reasoning

    [https://arxiv.org/abs/2612.11852](https://arxiv.org/abs/2612.11852)

    该研究首次刻画了思维链推理中步骤级错误的统计结构，发现错误具有自激传播特性——一步出错会使下一步出错概率提高1.4-3.0倍——但最终答案仍能幸存，且该动力学规律在多种模型架构、基准及人工标注数据上均得到验证。

    

    思维链（CoT）提示将每个推理步骤视为因果地建立在上一步之上，然而步骤级错误的统计结构尚未得到刻画。我们采用AR(1)自回归框架来量化步骤级错误依赖性，结果表明CoT中的错误具有自激性：第t步发生错误会使第t+1步出错的概率提高1.4-3.0倍（在控制问题难度的链内置换检验中，p < 2x10^-4），且AR(1)模型的表现优于独立基线和Hawkes过程模型。该结论在五种架构（3B-46B）、三个推理基准（数学与逻辑）、两种解码策略上均可复现，并在PRM800K人工标注数据上得到独立验证（R = 3.2x, p < 10^-249；未使用LLM评判器）。一项受控错误注入实验（499条配对链，涵盖包括前沿API在内的六种架构）表明，单个被破坏的算术……（原文摘要在此处截断）

    arXiv:2612.11852v1 Announce Type: new  Abstract: Chain-of-thought (CoT) prompting treats each reasoning step as causally building on the last, yet the statistical structure of step-level errors remains uncharacterized. We adopt an AR(1) autoregressive framework to quantify step-level error dependence and show that errors in CoT are self-exciting: an error at step t increases the probability of error at step t+1 by 1.4-3.0x across individual models (within-chain permutation test controlling for problem difficulty, p < 2x10^-4), with the AR(1) model outperforming both independent baselines and Hawkes process formulations. This replicates across five architectures (3B-46B), three reasoning benchmarks (mathematical and logical), two decoding strategies, and is independently confirmed on PRM800K human-annotated data (R = 3.2x, p < 10^-249; no LLM judge). A controlled error-injection experiment (499 paired chains, six architectures including frontier APIs) shows that a single corrupted arith
    
[^116]: Coding2Anything（从代码到万物）

    Coding2Anything

    [https://arxiv.org/abs/2612.11844](https://arxiv.org/abs/2612.11844)

    本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。

    

    代码智能体正在将代码生成的应用范围从软件开发扩展至媒体制作、交互式世界构建以及物理控制等领域。在这些场景中，生成的代码通过定义领域工具执行哪些操作、以何种顺序执行、以及在何种条件下执行，来规定结果是如何被生产出来的。我们认为，这些发展可以在一个统一的生产范式——Coding2Anything——中得到理解，在该范式中，代码充当生成与控制的接口。我们回顾了七个领域中具有代表性的系统、方法与基准测试，考察生成的代码控制什么、如何被执行，以及其结果如何被评估。我们的分析区分了成功执行与任务完成，并检验了需求在多次修改过程中是否得以保留。通过汇总这些发现，我们旨在阐明这些系统作为一种生成式范式所共有的特征。最后，我们对这一范式未来可能的发展方向进行了简要展望。

    arXiv:2612.11844v1 Announce Type: new  Abstract: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm mi
    
[^117]: 智能体AI中的正交缩放：为什么YPipe全栈神经符号AI平台中的0.8B小语言模型在安全护栏方面优于70B-671B大语言模型

    Orthogonal Scaling in Agentic AI: Why a 0.8B Small Language Model in the YPipe Full-Stack Neuro-Symbolic AI Platform Outperforms 70B-671B LLMs on Safety Guardrails

    [https://arxiv.org/abs/2612.11826](https://arxiv.org/abs/2612.11826)

    该论文通过BFCL V4基准测试证明参数规模扩展与安全护栏能力是正交的——Llama-3参数扩大70倍后函数调用准确率提升但安全性反而退化——而YPipe神经符号平台中的0.8B小模型凭借架构设计在安全护栏上超越了70B至671B的大语言模型。

    

    自回归大语言模型和思维链（CoT）推理模型（o1、o3、DeepSeek-R1）在智能体AI和模型上下文协议（MCP）工作流中被广泛部署，其背后的假设是通过扩展参数规模或测试时计算量即可实现确定性的AI安全。在这篇工作预印本中，我们报告了检验该假设的初步实证结果，测试覆盖伯克利函数调用排行榜（BFCL V4）的11个测试套件（3,829个测试用例），将我们本地CPU执行的YPipe与官方发布的109个外部模型的BFCL V4排行榜成绩进行比较（并非由我们重新运行）。首先，已发布的排行榜基线表明参数扩展与前置条件安全是正交的：将Llama-3的参数规模扩大70倍（从1B到70B）使Python AST准确率从75.0%提升至96.2%，但使Live Irrelevance弃答能力从67.3%退化至40.38%。其次，我们定义了一个五准则分类法，用于区分部分外挂式包装器（Outlines JSON语法掩码、V……（摘要原文在此处截断）

    arXiv:2612.11826v1 Announce Type: new  Abstract: Autoregressive LLMs and Chain-of-Thought (CoT) reasoning models (o1, o3, DeepSeek-R1) are widely deployed in agentic AI and Model Context Protocol (MCP) workflows under the assumption that scaling parameters or test-time compute achieves deterministic AI safety. In this working preprint, we report preliminary empirical results testing that assumption across 11 suites (3,829 test cases) of the Berkeley Function Calling Leaderboard (BFCL V4), comparing our local CPU execution of YPipe against officially published BFCL V4 leaderboard scores of 109 external models (not re-run by us). First, published leaderboard baselines show that parameter scaling and precondition safety are orthogonal: scaling Llama-3 by 70x (1B to 70B) raises Python AST accuracy from 75.0% to 96.2%, yet degrades Live Irrelevance abstention from 67.3% to 40.38%. Second, we define a five-criterion taxonomy separating partial bolt-on wrappers (Outlines JSON grammar masks, V
    
[^118]: 预训练语言模型注意力中的共指信号

    Coreference Signals in Pretrained Language Model Attention

    [https://arxiv.org/abs/2612.11810](https://arxiv.org/abs/2612.11810)

    该论文证明预训练语言模型的注意力中蕴含独立于隐藏状态片段表示的共指信号，将提及间成对注意力特征与隐藏状态相结合可在全部18个模型上提升共指消解性能（+1.5至+2.5 CoNLL F1），且仅用注意力探针即可在WinoBias和GAP基准上取得最优结果。

    

    共指关系可以从冻结的语言模型中通过池化的片段表示读取，也可以通过提及之间的注意力读取。我们探究注意力是否能为片段表示带来增益，实验涵盖参数量最高达7B的模型。我们在隐藏状态、先前工作提出的成对注意力特征（FREGE）、以及两者结合上训练提及排序探针。在使用黄金提及的情况下，两者结合在全部18个模型（来自7个家族的15个解码器和3个编码器）上均取得了最佳的OntoNotes分数；解码器相对于隐藏状态的增益在+1.5到+2.5 CoNLL F1之间，且配对自助法置信区间始终为正。这一增益是成对特定的：跨提及对打乱注意力特征会消除大部分增益，而扩大隐藏状态探针的规模也无法弥合这一差距。仅使用注意力的探针在大多数模型（16/18）的WinoBias上最为准确，并且在GAP上（18/18）无需目标域校准也最为准确；在GAP上进行阈值校准后，它们仍然优于（摘要在此处截断）……

    arXiv:2612.11810v1 Announce Type: new  Abstract: Coreference can be read from frozen language models through pooled span representations or through attention between mentions. We ask whether attention adds to span representations, in models with up to 7B parameters. We train mention-ranking probes on hidden states, on the pairwise attention features proposed in prior work (FREGE), and on both. Combining the two gives the best OntoNotes scores with gold mentions in all 18 models (15 decoders from 7 families and 3 encoders); decoder gains over hidden states range from +1.5 to +2.5 CoNLL F1, with positive paired bootstrap intervals throughout. The gain is pair-specific: shuffling attention features across mention pairs removes most of it, and enlarging the hidden-state probe does not close the gap. Attention-only probes are the most accurate on WinoBias in most models (16/18) and, without target-domain calibration, on GAP (18/18); after threshold calibration on GAP they still outperform h
    
[^119]: 看见并不等于使用：重新审视多模态推理模型中的视觉接地推理

    Seeing Is Not Using: Revisiting Visually Grounded Reasoning in Multimodal Reasoning Models

    [https://arxiv.org/abs/2612.11792](https://arxiv.org/abs/2612.11792)

    本文通过受控测试平台，将含边界框坐标的视觉接地推理轨迹与去掉边界框的纯文本轨迹在相同训练方案下进行系统对比，并在17个基准上评估，从而重新审视并检验了视觉接地推理对多模态推理性能的真实价值——结论是“看见”并不等于“使用”。

    

    视觉接地推理会将其所指代的图像区域坐标写入推理链，其预期是：与显式区域绑定的推理会更加准确。然而支持这一预期的现有证据存在混淆因素：大多数方法是对指令微调模型进行训练，其推理轨迹通过从更强教师模型蒸馏或从标注合成来构建，并且只在少数类别上评估，缺少在相同样本上训练的纯文本基线。我们基于一个已具备长程推理能力的多模态推理模型构建了受控测试平台，重新审视视觉接地推理。在相同的训练问题上，我们分别从模型自身、更强的教师模型以及场景图构建推理轨迹。我们将每条接地轨迹与一份移除了边界框的纯文本副本配对，采用相同的训练方案训练所有变体，并在覆盖八个能力类别的17个基准上进行评估。训练后的模型生成准确……

    arXiv:2612.11792v1 Announce Type: cross  Abstract: Visually grounded reasoning writes the coordinates of the image regions it refers to into the reasoning chain, with the expectation that reasoning tied to explicit regions is more accurate. Existing evidence for this expectation is confounded: most methods fine-tune instruct models, build their traces by distilling from a stronger teacher or synthesizing from annotations, and evaluate on a few categories without a text-only baseline trained on the same samples. We revisit visually grounded reasoning with a controlled testbed built on a multimodal reasoning model, which already reasons at length. On the same training questions, we construct traces from the model itself, from a stronger teacher, and from scene graphs. We pair each grounded trace with a text-only copy that has its boxes removed, train all variants with the same recipe, and evaluate them on 17 benchmarks spanning eight capability groups. The trained models generate accurat
    
[^120]: 广度还是深度？面向反思式提示优化的自适应搜索

    Breadth or Depth? Toward Adaptive Search in Reflective Prompt Optimization

    [https://arxiv.org/abs/2612.11786](https://arxiv.org/abs/2612.11786)

    研究发现反思式提示优化中独立修订往往不逊于谱系继承式搜索，只有当早期阶段的求解能产生对后续阶段可复用的反馈时，继承先前编辑的“深度”搜索才真正带来收益。

    

    反思式提示优化器结合了三种潜在的改进来源：生成大量由反馈引导的提示候选、跨轮次传递反馈信息，以及允许后续候选继承先前的编辑。为了区分这些效应，我们首先将支持谱系的优化器与预算匹配的根重置策略进行比较，后者每次修订都从初始提示出发重新生成。在我们研究的基准设置中，独立修订往往能与支持谱系的搜索相媲美，这表明继承机制并非反思式提示优化收益的必然来源。当反馈针对具体示例、或可以在单步中融入时，独立修订通常已经足够；而当解决某一阶段能够揭示关于下一阶段可复用的反馈时，谱系机制才会有所帮助。通过受控合成任务和真实世界基准实验，我们发现这一收益来自于对反馈的保留……

    arXiv:2612.11786v1 Announce Type: cross  Abstract: Reflective prompt optimizers combine three potential sources of improvement: generating many feedback-guided prompt candidates, carrying feedback information across rounds, and allowing later candidates to inherit earlier edits. To separate these effects, we first compare a lineage-enabled optimizer with a budget-matched root-reset policy that generates every revision from the initial prompt. Across the benchmark settings we study, independent revisions often match lineage-enabled search, showing that inheritance is not automatically responsible for the gains of reflective prompt optimization. Independent revisions are typically sufficient when feedback is specific to individual examples or can be incorporated in a single step, whereas lineage helps when solving one stage reveals reusable feedback about the next. Across both a controlled synthetic task and real-world benchmarks, we find that this benefit comes from preserving feedback 
    
[^121]: fihrIA-ASR：面向摩洛哥达里贾语的最先进语音识别与语义评估

    fihrIA-ASR: State-of-the-Art Speech Recognition and Semantic Evaluation for Moroccan Darija

    [https://arxiv.org/abs/2612.11785](https://arxiv.org/abs/2612.11785)

    该论文提出了方言适配的开源语音识别模型系列 fihrIA-ASR（0.6B和1.7B参数）及人工验证的跨度级语义错误率（SER）评估框架，同时解决了摩洛哥达里贾语语音识别中分词碎片化导致解码延迟高、以及WER指标混淆拼写差异与真实识别错误这两大瓶颈。

    

    语音语言模型在标准化、高资源语言上已能达到与人工转录相当的准确率，但在数十亿人日常使用的非标准化、存在语码转换的方言俗语上仍然表现脆弱。摩洛哥达里贾语——超过3500万人使用，他们在日常交流中混用阿拉伯语、法语和英语，且缺乏规范化的书写系统——正是这一鸿沟的典型代表。相关进展受到两个相互关联的瓶颈阻碍：其一，通用多语言分词器会严重碎片化方言形态，从而增加解码延迟；其二，词错误率（WER）等基于表面编辑距离的指标会将无害的拼写和文字差异与声学识别失败混为一谈。本文通过将一个方言适配的开源权重语音识别模型系列（fihrIA-ASR；0.6B和1.7B参数）与一个人工验证的、跨度级语义错误率（SER）评估框架相结合，从建模和评估两方面协同解决这些问题。该模型在151万条经去污染处理的语料上训练。

    arXiv:2612.11785v1 Announce Type: cross  Abstract: Speech-language models now rival human transcription accuracy on standardized, high-resource languages, yet they remain brittle on the unstandardized, code-switched vernaculars spoken by billions of people daily. Moroccan Darija -- spoken by more than 35 million people who routinely interleave Arabic, French, and English without a codified orthography -- epitomizes this divide. Progress is impeded by two coupled bottlenecks: general-purpose multilingual tokenizers severely fragment dialectal morphology, inflating decoding latency, while surface edit-distance metrics such as Word Error Rate (WER) conflate benign spelling and script variation with acoustic recognition failure. Here we address modeling and evaluation jointly by pairing a dialect-adapted, open-weight speech recognition family (fihrIA-ASR; 0.6B and 1.7B parameters) with a human-validated, span-level Semantic Error Rate (SER) framework. Trained on 1.51 million decontaminated
    
[^122]: 用于大语言模型输出顺序优化的可解释规范

    Interpretable Specifications for Sequential Refinement of LLM Output

    [https://arxiv.org/abs/2612.11784](https://arxiv.org/abs/2612.11784)

    提出了SGOR方法，通过将指令编码为涵盖约束、必需要素与文化期望的结构化规范，并利用序列蒙特卡洛采样迭代优化输出，修复跨语言部署中大语言模型的指令解读漂移问题。

    

    大语言模型的跨语言部署需要在各语言之间调整任务指令，这可能引发指令解读漂移：尽管表面语义高度相似，约束条件、必需要素和禁止事项却出现丢失。仅检测漂移是不够的；有效部署需要能够修复漂移的机制。我们提出了规范引导的输出优化方法，通过直接对已生成的输出进行操作来提升跨语言指令遵循能力。SGOR 将指令编码为结构化规范，涵盖任务类型、约束条件、必需要素、禁止事项、输出结构以及语用需求，包括隐含的组织、受众和文化期望。给定目标语言的输出，SGOR 提取规范、评估符合度、识别差距，并使用基于因果排序的序列蒙特卡洛采样对输出进行迭代优化……

    arXiv:2612.11784v1 Announce Type: cross  Abstract: Cross-lingual deployment of large language models requires adapting task instructions across languages, potentially inducing instruction interpretation drift: the loss of constraints, required elements, and prohibitions despite high surface-level semantic similarity. Detecting drift is insufficient; effective deployment requires mechanisms to repair it. We introduce Specification-Guided Output Refinement (SGOR), which improves cross-lingual instruction compliance by operating directly on generated outputs. SGOR encodes instructions as structured specifications covering task type, constraints, required elements, prohibitions, output structure, and pragmatic requirements, including implicit organizational, audience, and cultural expectations. Given a target-language output, SGOR extracts the specification, assesses compliance, identifies gaps, and iteratively refines the output using Sequential Monte Carlo sampling over causally ordered 
    
[^123]: 档案中的智能体：智能体循环能否改进大语言模型对历史印刷文本的转录与抽取？

    Agents in the Archive: Does an Agentic Loop Improve LLM Transcription and Extraction of Historical Print?

    [https://arxiv.org/abs/2612.11774](https://arxiv.org/abs/2612.11774)

    本文提出开源智能体Mabillon，通过放大页面不确定区域并自我核对输出的智能体循环改进历史印刷文本的数字化，但实验表明其仅在少数情况下显著优于单次调用，主要价值在于挽救单次调用明显失败的情形。

    

    在使用大语言模型对历史资料进行数字化时，研究人员通常让模型在单次请求中处理一整页。但如果让模型将自己的输出与页面进行核对，性能是否会有所提升？本文介绍了Mabillon，一个开源智能体，它会放大每页中不确定的区域，并在进入下一页之前检查自己的输出。在来自六个来源（包括公报和城市名录）的120页印刷页面上，将该方法与同一模型的单次调用进行对比，共测试六个模型，图像和模式保持不变，提示词仅在循环指令上存在差异。在经过多重比较校正后，12组对比中仅有2组显著，且这两组均源于单次调用明显失败的来源——单次调用产生了近乎空白的转录或遗漏了抽取条目。Claude Haiku 5.5 将转录的字符错误率从0.137降至0.077，GPT-6.1 Sol 将抽取条目的F1值从0.903提升至0.9以上。

    arXiv:2612.11774v1 Announce Type: new  Abstract: When digitizing historical sources with Large Language Models, researchers usually let the model process a page in one request. But does performance improve if the model checks its output against the page? I introduce Mabillon, an open-source agent that zooms in on uncertain areas of each page and checks its output before going on to the next. On 120 printed pages from six sources including gazettes and city directories, it is compared with one call of the same model for six models, with the image and schema unchanged and the prompt differing only in the loop instructions. Two of the 12 comparisons are significant after correction for multiple comparisons, both driven by sources where one call clearly failed, producing a near-empty transcription or leaving out entries from its extraction. Claude Haiku 5.5 lowers its character error rate in transcription from 0.137 to 0.077, and GPT-6.1 Sol raises F1 over extracted entries from .903 to .9
    
[^124]: 面向医疗保健的可信赖大语言模型：临床安全性、共情与谄媚性的基准评测

    Trustworthy LLMs for Healthcare: Benchmarking Clinical Safety, Empathy, and Sycophancy

    [https://arxiv.org/abs/2612.11759](https://arxiv.org/abs/2612.11759)

    本文提出一个带安全门控的双支柱量化评估框架，将医疗大语言模型的评估解耦为临床完整性与关系共情两个维度，并引入CCI与IWRI两个指数，用以系统性评测模型在临床安全性、共情与谄媚行为上的表现。

    

    将大语言模型部署于自动化医疗筛查与推荐系统，需要在临床精准性与富于共情、以患者为中心的沟通之间取得平衡。然而，传统的语言指标无法评估临床安全性，标准评测范式也难以应对优化共情与保持事实准确性之间的结构性张力，往往导致无依据的医疗建议、迎合式的谄媚顺从，或冷漠、说教式的拒绝。为应对这些挑战，本文提出了一个带安全门控的双支柱量化评估框架。该方法将评估解耦为临床完整性与关系共情两个支柱，并引入两个主要指数：用于标准临床问诊的临床聊天机器人指数（CCI），以及用于处理不安全或超范围请求的信息性温暖拒绝指数（IWRI）。论文对五个前沿及领域专用大语言模型（Gemma 4、Qwen-3.6、MedGem 等）进行了基准评测。

    arXiv:2612.11759v1 Announce Type: new  Abstract: Deploying Large Language Models in automated medical screening and recommendation systems requires balanc- ing clinical precision with empathetic, patient-centred communi- cation. However, traditional language metrics fail to assess clinical safety, and standard evaluation paradigms struggle with the structural tension between optimizing empathy and maintaining factual accuracy, often leading to ungrounded medical advice, sycophantic compliance, or cold, preachy refusals. To address these challenges, this paper presents a safety-gated, dual-pillar quantitative evaluation framework. Our approach decouples evaluation into clinical integrity (SI ) and relational empathy (SE ), introducing two primary indices: the Clinical Chatbot Index (CCI) for standard clinical intake and the Informative Warm Refusal Index (IWRI) for managing unsafe or out-of-scope requests. We benchmark five frontier and domain-specialized LLMs (Gemma 4, Qwen-3.6, MedGem
    
[^125]: NL2FullStack：基于自然语言评估数据建模与全栈应用生成

    NL2FullStack: Evaluating Data Modeling and Full-Stack Application Generation from Natural Language

    [https://arxiv.org/abs/2612.11756](https://arxiv.org/abs/2612.11756)

    NL2FullStack 是一个用于评测自然语言驱动的数据建模与全栈应用生成能力的确定性基准，通过数据库完整性、后端业务逻辑和接口连接三级评估，揭示了当前最优模型的通过率仅为 67.6%，表明业务逻辑与数据完整性仍是编程智能体的短板。

    

    编程智能体现在已经可以根据书面规范构建基于数据库的应用程序。然而，现有的基准测试要么只评估用户可见的工作流程，要么只评估与参考模式的相似度，而业务逻辑和数据完整性却未被测试。我们提出了 NL2FullStack，这是一个用于从自然语言进行数据建模与全栈应用生成的基准测试。给定一份业务简报和一份工程契约，智能体必须构建一个可启动的基于 PostgreSQL 的 Node/Express 应用程序，其后端需实现规定的工作流程，数据库需执行所规定的规则。评分是确定性的，不使用 LLM 评判，并分为三个层级进行，涵盖数据库完整性、后端业务逻辑和接口连接。在 89 个任务、每个任务五次尝试的评测中，通过率从 33.5%（DeepSeek V4 Pro）到 67.6%（Claude Opus 4.8）不等。所有模型在 87-96% 的尝试中通过数据库层级，排名前三的模型在 89-93% 的尝试中通过接口层级。（原文摘要在此处截断）

    arXiv:2612.11756v1 Announce Type: cross  Abstract: Coding agents can now build database-backed applications from written specifications. Existing benchmarks, however, grade either user-visible workflows or schema resemblance to a reference, leaving business logic and data integrity untested. We present NL2FullStack, a benchmark for data modeling and full-stack application generation from natural language. Given a business brief and an engineering contract, an agent must build a bootable Node/Express application on PostgreSQL whose backend implements the required workflows and whose database enforces the stated rules. Grading is deterministic, uses no LLM judge, and runs in three tiers covering database integrity, backend business logic, and interface wiring. Across 89 tasks with five attempts each, pass rates range from 33.5% (DeepSeek V4 Pro) to 67.6% (Claude Opus 4.8). Every model passes the database tier on 87-96% of attempts and the top three pass the interface tier on 89-93%. The 
    
[^126]: 让重排序器阅读判决书：面向法律检索的长查询聚焦证据与查询自适应专家混合方法

    Let the Reranker Read the Judgment: Long Query-Focused Evidence and a Query-Adaptive Mixture of Experts for Legal Retrieval

    [https://arxiv.org/abs/2612.11751](https://arxiv.org/abs/2612.11751)

    该论文提出“长查询聚焦证据”方法，为每个候选文档智能选取最多16,000字符的证据摘录（保留文档开头、与查询最相似的段落及判决主文），无需训练即可显著提升法律检索重排序性能。

    

    法律检索系统使用交叉编码器对稠密检索器的候选结果进行重排序，但通常只向重排序器展示每个文档的开头部分或单个匹配段落。法律文档篇幅很长，而决定相关性的文本——例如法院对争议焦点的说理部分或许可证深处的条款——往往远离文档开头。当前的重排序器每个查询-文档对最多可读取32K token，因此其所见的证据可以被选择出来而非简单截断。我们提出长查询聚焦证据方法：为每个候选文档选取最多16,000字符的摘录，其中保留文档的开头、与查询最相似且保持原始顺序的段落，以及判决书的裁判主文部分。仅使用现成的重排序器且无需任何训练，该方法将四种语言21个法律检索数据集上的宏平均nDCG@10从79.40提升至81.30，在欧洲人权法院判决书数据集上从55.8提升至70.9。

    arXiv:2612.11751v1 Announce Type: cross  Abstract: Legal retrieval systems rerank the candidates of a dense retriever with a cross-encoder, but they usually show the reranker only the opening of each document or a single matching passage. Legal documents are long, and the text that decides relevance, such as the court's reasoning on the point at issue or a clause deep inside a licence, often lies far from the opening. Current rerankers read up to 32K tokens per query-document pair, so the evidence they see can be selected instead of truncated. We propose long query-focused evidence: for every candidate, an excerpt of up to 16,000 characters that keeps the document's opening, the passages most similar to the query in their original order, and the operative part of judgments. With an off-the-shelf reranker and no training, it raises macro nDCG@10 on 21 legal retrieval datasets in four languages from 79.40 to 81.30 and on judgments of the European Court of Human Rights from 55.8 to 70.9. 
    
[^127]: IMPACT：度量有状态LLM智能体中单段模型替换的条件性工作流响应

    IMPACT: Measuring Conditional Workflow Responses to Single-Span Model Substitution in Stateful LLM Agents

    [https://arxiv.org/abs/2612.11747](https://arxiv.org/abs/2612.11747)

    IMPACT提出了一种与工作负载无关的干预方法，通过在恢复的调用前状态上运行四条件协议，来度量LLM智能体中用小模型替换单个调用后，其影响如何传播到整个有状态工作流。

    

    有选择地用更小的模型替换单个语言模型调用，可以降低LLM智能体的推理成本。然而，智能体的一次调用并非一个独立请求：其输出可能会改变后续的动作、状态转移、观测和计算。因此，局部的模型质量和调用成本只能提供对替换效果的部分视角，其影响可能传播到工作流的其余部分。我们提出了IMPACT，这是一种与工作负载无关的干预方法学，用于度量单段模型替换所引起的条件性工作流响应。IMPACT从一个共同恢复的调用前状态出发，采用四条件协议来区分重放保真度、延续变异性、基线模型重采样以及候选模型替换。它通过重复的匹配基线延续来估计替换效应，并将记录的轨迹视为基线工作流的一次具体实现。IMPACT对每个……（原文摘要在此截断）

    arXiv:2612.11747v1 Announce Type: cross  Abstract: Selectively replacing individual language-model invocations with smaller models can reduce inference cost in LLM agents. Yet an agent call is not an independent request: its output can alter subsequent actions, state transitions, observations, and computation. Local model quality and invocation cost therefore provide only a partial view of a substitution, whose effects may propagate through the rest of the workflow. We present IMPACT, a workload-agnostic intervention methodology for measuring conditional workflow responses to single-span model substitution. Starting from a common restored pre-invocation state, IMPACT uses a four-condition protocol to separate replay fidelity, continuation variation, baseline-model resampling, and candidate substitution. It estimates substitution effects from repeated matched baseline continuations, treating the recorded trajectory as one realization of the baseline workflow. IMPACT characterizes each i
    
[^128]: PreReviewBench：面向学术出版中编辑案头初筛的大语言模型基准测试

    PreReviewBench: Benchmarking LLMs for Editorial Desk Screening in Scholarly Publishing

    [https://arxiv.org/abs/2612.11746](https://arxiv.org/abs/2612.11746)

    该论文提出了首个期刊案头初筛基准PreReviewBench，揭示大语言模型虽能高精度识别跨领域范围不匹配的稿件，但在判断同领域稿件水平是否契合期刊标准以及推荐转投期刊方面表现明显不足。

    

    在任何审稿人被指派之前，期刊编辑需要决定一篇稿件是否值得送外审。然而，这种常规的案头初筛一直没有相应的基准测试。我们提出了PreReviewBench，这是首个用于期刊案头初筛的受控基准。由于真实的初筛决定是保密的，我们将2025年发表于Web of Science的论文与期刊进行配对来构建代理标签：真实匹配、同领域水平过剩与不足、以及跨领域范围不匹配。这7,292个均衡的论文-期刊实例覆盖四个大领域和58种期刊，支持案头分流、分支特定评估（水平契合度或拒稿原因判定）以及转投期刊推荐三项任务。对四个前沿大语言模型系列的评估显示，模型在跨领域范围不匹配情形下的平均分流准确率达到0.965，但在同领域水平不足情形下仅为0.572，而由盲评专家主导的评审则能完美复现分流标签。转投期刊推荐的表现则更为薄弱。

    arXiv:2612.11746v1 Announce Type: cross  Abstract: Before any reviewer is assigned, a journal editor decides whether a manuscript merits external review. Yet this routine desk screening has no benchmark. We present PreReviewBench, the first controlled benchmark for journal desk screening. Because real desk decisions are confidential, we pair Web of Science papers published in 2025 with journals to construct proxy labels: true matches, within-field caliber surpluses and deficits, and cross-field scope mismatches. The 7,292 balanced paper-journal instances span four broad areas and 58 journals, supporting desk triage, branch-specific assessment (caliber fit or rejection cause), and transfer-journal recommendation. Evaluating four frontier LLM families, we find average triage accuracy of 0.965 on cross-field scope mismatches but only 0.572 on within-field caliber deficits, where blind expert-led review reproduces the triage labels perfectly. Transfer recommendation is weaker still, with t
    
[^129]: 孟加拉语决策模型：准确率、校准与对罗马化的鲁棒性

    Decision Models on Bengali: Accuracy, Calibration and Robustness to Romanization

    [https://arxiv.org/abs/2612.11745](https://arxiv.org/abs/2612.11745)

    本研究在五个孟加拉语任务上零样本评测了多个决策模型，发现 Jev 表现最佳（Belebele 准确率 0.918），并首次区分了基于规则的罗马化与母语者真实拉丁拼写的影响：前者使准确率平均下降 13.5–35.9 个百分点，而后者对答案一致性的影响要小得多。

    

    决策模型在一次前向传播中回答输入的问题，并为每个选项返回一个概率。我在五个孟加拉语任务上以零样本方式测试了一个托管决策模型（Jev）、十个开源决策模型和一个通用语言模型。在完整测试集上运行的模型中，Jev 在全部五个任务上得分最高；在 Belebele 上达到 0.918（95% 置信区间 0.897 至 0.936）。基于规则的罗马化（拉丁转写）降低了所有系统在其应用的每个任务上的准确率，平均下降 13.5 至 35.9 个百分点。为了比较工具生成的罗马化与真实打字输入对系统答案的影响程度，我使用了母语者为 1500 句孟加拉语维基百科句子所写的拉丁字母拼写（Dakshina 数据集）。由于这些句子没有标签，因此我测量的是与各系统自身孟加拉文答案的一致性，而非准确率。所有 12 个系统在母语者罗马化输入下比在基于规则的罗马化下更常保持原有答案，平均高出 3 个百分点。

    arXiv:2612.11745v1 Announce Type: cross  Abstract: Decision models answer a typed question in one forward pass and return a probability for every option. I tested one hosted decision model, Jev, ten open decision models and one general-purpose language model on five Bengali tasks, zero-shot. Jev scored highest on all five tasks among the models run on the full test sets; on Belebele it reached 0.918 (95% CI 0.897 to 0.936). Rule-based romanization lowered every system's accuracy on every task it was applied to, by 13.5 to 35.9 points on average. To see how far tool-made romanization moves a system's answers compared with real typing, I used the Latin-script spelling that native speakers wrote for 1,500 Bengali Wikipedia sentences (the Dakshina dataset). These sentences have no labels, so I measured consistency with each system's own Bengali-script answer, not accuracy. All 12 systems kept that answer more often under the native-speaker romanization than under the rule-based one, by +3.
    
[^130]: 决策何处终结，生成何时开始：面向医疗智能体的判别式决策原语

    Where Decisions End and Generation Begins: Discriminative Decision Primitives for Medical Agents

    [https://arxiv.org/abs/2612.11744](https://arxiv.org/abs/2612.11744)

    医疗智能体中许多中间步骤本质上是低熵决策，可用轻量判别式模型Jev对选项打分来完成，其表现与前沿生成式大语言模型相当甚至更优。

    

    基于大语言模型（LLM）构建的智能体几乎所有的中间步骤都通过生成文本来完成，即使该步骤只需要在少数几个选项中做出选择，例如调用哪个工具、证据是否足够、或拟议的行动是否安全。每一个这样的步骤都要付出文本生成的代价，然后再将生成的文本解析回一个选择。我们认为这类步骤属于低熵决策，可以由一个模型在调用时对提供的选项列表进行评分，并为每个选项返回一个概率来完成。我们在医学领域对这一观点进行了测试，识别出九个反复出现的决策步骤，并引入MedDecisionBench——包含18个赛道（共9,310个条目），覆盖全部九个步骤——并在18,620次决策调用中，将通用判别式决策模型Jev与前沿生成式大语言模型gpt-5.6-sol进行比较。结果显示，Jev在四个赛道上与该大语言模型统计等价（三个证据关系赛道和一个相关性赛道），并在第五个赛道上显著领先。（摘要在此处截断）

    arXiv:2612.11744v1 Announce Type: new  Abstract: Agents built on large language models (LLMs) handle almost every intermediate step by generating text, even when the step only requires a choice among a few options, such as which tool to call, whether the evidence suffices, or whether a drafted action is safe. Each such step pays for the generation and then parses the text back into a choice. We argue that steps of this kind are low-entropy decisions that one model can serve by scoring a list of options supplied at call time and returning a probability for each. We test this in medicine, where we identify nine recurring steps and introduce MedDecisionBench, 18 tracks (9,310 items) covering all nine, and compare Jev, a general discriminative decision model, with gpt-5.6-sol, a frontier generative LLM, over 18,620 decision calls. Jev is statistically equivalent to the LLM on four tracks (three evidence-relation tracks and one relevance track) and significantly ahead on a fifth. Across the
    
[^131]: 智能体是否用语言进行推理？来自成年脑损伤研究对评估的启示

    Does an Agent Reason in Language? Lessons from Adult Lesions for Evaluation

    [https://arxiv.org/abs/2612.11743](https://arxiv.org/abs/2612.11743)

    本文借鉴成年失语症患者的证据——成熟认知能力可在严重语言损伤后依然保留——论证在评估智能体时无需假设其神经网络层内部的推理是以自然语言进行的。

    

    智能体的自然语言界面并不能证明自然语言就是其神经网络层内部计算的工作媒介。基于我们的损伤理论论文和多语言概念论文，我们思考了成年失语症患者所展示的现象：特定的成熟认知能力能够在严重的语言损伤（尤其是语法损伤）后得以保留。儿科病例不在我们的讨论范围内，因此语言对于获得这些认知能力是否必要这一问题仍然悬而未决。成年病例并不能确立神经模型的内部机制。对于其他研究是否已确立特定智能体并非用语言进行推理，我们不持任何立场。我们的论证范围仅限于这些成年病例及其启示：评估方法论无需假设模型各层内部的推理是以自然语言进行的。

    arXiv:2612.11743v1 Announce Type: cross  Abstract: An agent's natural-language interface does not establish that natural language is the working medium of computation within its neural-network layers. Building on our lesion-theoretic and multilingual concept papers, we consider what adult aphasia patients demonstrated: specific mature cognitive capacities can survive severe linguistic impairment, particularly of grammar. Paediatric cases are outside our scope, leaving open whether language was necessary for acquiring those capacities. The adult cases do not establish a neural model's internal mechanism. We take no position on whether other research establishes that particular agents do not reason in language. Our argument is scoped to these adult cases and their implications: evaluation methodologies need not assume that reasoning within the model's layers takes place in natural language.
    
[^132]: Reflex-Guard：一种基于稠密语义嵌入的低延迟大语言模型提示词安全防护栏

    Reflex-Guard: A Low-Latency Guardrail for LLM Prompt Safety Using Dense Semantic Embeddings

    [https://arxiv.org/abs/2612.11742](https://arxiv.org/abs/2612.11742)

    Reflex-Guard通过结合越狱感知预处理、3300万参数的BGE嵌入编码器和轻量级二分类器，实现了低延迟的大语言模型提示词安全防护，即使提示词经过对抗性变换仍能从语义层面检测有害意图，同时避免了生成式防护栏的高延迟与第三方隐私泄露问题。

    

    部署在真实应用中的大语言模型（LLM）会面临旨在绕过其安全控制的提示词攻击。生成式防护栏，例如基于LLM的审核器和云端审核API，能够检测对抗性内容，但每个请求会增加数百毫秒的延迟，并且在云端场景下还会将用户文本传输给第三方。紧凑的句子嵌入分类器可以避免这些代价，但其在何种情况下成功或失败，以及会产生多少误报，尚未被系统测量。在本文中，我们提出了Reflex-Guard，这是一种结合了越狱感知预处理、3300万参数的BAAI通用嵌入（BGE）编码器和轻量级二分类器的防护栏。其核心思想是：即使对抗性变换改变了表层的词元，只要在嵌入之前对Base64编码载荷等混淆手段进行规范化处理，有害意图在语义上仍然是可以被检测到的。我们在来自五个数据源的26,000条提示词上对Reflex-Guard进行了训练。

    arXiv:2612.11742v1 Announce Type: cross  Abstract: Large Language Models (LLMs) deployed in real-world applications face prompts crafted to bypass their safety controls. Generative guardrails, such as LLM-based moderators and cloud moderation APIs, detect adversarial content but add hundreds of milliseconds per request and, in the cloud case, route user text to third parties. A compact sentence-embedding classifier avoids these costs, but where it succeeds and fails, and how many false alarms it raises, have not been measured. In this paper, we propose Reflex-Guard, a guardrail that combines jailbreak-aware preprocessing, a 33M-parameter BAAI General Embedding (BGE) encoder, and a lightweight binary classifier. The key idea is that harmful intent remains semantically detectable even when adversarial transformations change surface-level tokens, provided obfuscation such as Base64-encoded payloads is normalized before embedding. We train Reflex-Guard on 26,000 prompts drawn from five sou
    
[^133]: 检验文本转语音连续体中的音素插值用于语音感知研究：Ganong效应的测试

    Examining Phone Interpolation in Text-to-Speech Continua for Speech Perception Research: A Test of the Ganong Effect

    [https://arxiv.org/abs/2612.11353](https://arxiv.org/abs/2612.11353)

    该研究提出了一种利用TTS嵌入空间插值生成语音感知研究用语音连续体的新方法，无需手动操作或重新合成，并通过经典的Ganong效应重复实验验证了其感知效果与传统实验方法相似。

    

    文本转语音（TTS）技术在语音研究中的应用和探讨日益增多。在本文中，我们探索并评估了TTS的一种新颖应用：通过在TTS嵌入空间中进行插值，为语音感知研究生成语音连续体。该过程通过插值这些音素的内部TTS表示，在/p/和/b/之间（例如）创建连续体，无需手动操作或重新合成。聚焦于词首塞音浊化的声学线索，我们评估了TTS插值的声学结果，发现在测量词首塞音浊化的三个线索中——嗓音起始时间（VOT）、除阻后基频（F0）以及后续元音时长——呈现高变异性但总体符合预期的变化。为考察这些连续体如何被感知，我们对一项经典的Ganong效应研究进行了概念性重复实验。我们发现TTS插值的反应模式与高度控制的、更传统的操纵方式所得结果相似（原文在此处截断）。

    arXiv:2612.11353v1 Announce Type: cross  Abstract: Text-to-speech (TTS) technology has increasingly been used and investigated in speech research. Here we pursue and evaluate a novel application of TTS: the generation of phonetic continua for speech perception research by interpolation through a TTS embedding space. This process creates continua between /p/ and /b/ (for example) by interpolating the internal TTS representation for those phones, without manual manipulation or resynthesis. Focusing on word-initial cues to stop voicing, we assess the acoustic result of TTS interpolation, finding high-variability but generally-expected variation in three measured cues to word-initial stop voicing: voice onset time (VOT), post-release F0, and following vowel duration. To examine how these continua are perceived, we carry out a conceptual replication of a classic Ganong effect study. We find similar response patterns for the TTS interpolations to a highly-controlled and more-traditional mani
    
[^134]: PaperAvocado：面向学术插图的文本到SVG生成

    PaperAvocado: Text-to-SVG Generation for Academic Illustrations

    [https://arxiv.org/abs/2612.11037](https://arxiv.org/abs/2612.11037)

    提出PaperAvocado框架，通过端口契约容器树表示与基于自蒸馏的双通道空间强化学习（Spatial RLSD），实现从方法描述一次性生成结构清晰、模块不重叠、文本与箭头布局正确且可编辑的学术SVG示意图。

    

    学术方法图被广泛用于展示模型架构和算法流程。然而，现有的生成方法通常依赖位图图像和迭代式的视觉优化，限制了可编辑性并增加了推理成本。尽管自回归模型可以直接生成SVG代码，但在平坦坐标空间中预测图形元素常常导致模块重叠、文本错位以及箭头断连等问题。在本文中，我们提出了PaperAvocado，一个能够根据方法描述一次性生成可编辑学术图表的框架。PaperAvocado将端口契约容器树表示与基于自蒸馏的双通道空间强化学习相结合。具体而言，该层次化表示使用局部坐标和符号化端口来组织图表元素，而Spatial RLSD则引入了拓扑契约和基于浏览器的几何……

    arXiv:2612.11037v1 Announce Type: new  Abstract: Academic methodology diagrams are widely used to illustrate model architectures and algorithmic workflows. However, existing generation methods often rely on raster images and iterative visual refinement, limiting editability and increasing inference costs. Although autoregressive models can generate SVG code directly, predicting graphical elements in a flat coordinate space often leads to overlapping modules, misplaced text, and disconnected arrows. In this paper, we introduce PaperAvocado, a framework for single-pass generation of editable academic diagrams from methodology descriptions. PaperAvocado combines a Port-Contracted Container-Tree representation with Dual-Channel Spatial Reinforcement Learning from Self-Distillation (Spatial RLSD). Specifically, the hierarchical representation organizes diagram elements using local coordinates and symbolic ports, while Spatial RLSD incorporates topological contracts and browser-based geometr
    
[^135]: PATHOS：评估LLM生成的长篇新闻中的情感叙事

    PATHOS: Evaluating Emotional Narration in LLM-Generated Long-Form News

    [https://arxiv.org/abs/2612.10880](https://arxiv.org/abs/2612.10880)

    该论文提出PATHOS评估框架，通过事件匹配语料库与双轨情感评估方法，首次系统发现LLM生成的长篇新闻比人类报道使读者与事件之间保持更大的情感距离，并将情感唤醒峰值提前于文章更早位置。

    

    随着大语言模型（LLM）被广泛嵌入新闻生产与分发的各个环节，包括写作、编辑、智能体新闻和推荐系统，它们日益塑造着新闻借以影响公众感知与解读的情感框架。我们提出了PATHOS，通过结合受控的事件匹配新闻语料库与生成协议、双轨情感评估框架，以及段落级和文章级叙事测量指标，来评估LLM生成的长篇新闻中的情感叙事。我们在九个新闻主题和两种信息条件下评估了六个前沿LLM，将1,080篇生成文章与90篇人类撰写的参考文章进行对比。结果表明，与人类报道相比，LLM生成的新闻使读者与所报道事件之间保持更大的情感距离，其中GPT-5.4的情感距离最远，Qwen3-Max最近。此外，LLM还将情感唤醒峰值提前到文章的更早位置，并……（摘要原文在此处截断）

    arXiv:2612.10880v1 Announce Type: new  Abstract: As large language models (LLMs) become embedded across news production and distribution, including writing, editing, agentic journalism, and recommendation systems, they increasingly shape the emotional framing through which news influences public perception and interpretation. We introduce PATHOS, which evaluates emotional narrative in long-form LLM-generated news by combining a controlled, event-matched news corpus and generation protocol, a two-track affective evaluation framework, and segment- and article-level narrative measures. We evaluate six frontier LLMs across nine news topics and two information conditions, comparing 1,080 generated articles with 90 human-written references. Results show that LLM-generated news positions its reader at a greater emotional distance from the reported event than human reporting, with GPT-5.4 the most distant and Qwen3-Max the closest. LLMs also shift arousal peaks earlier in the article and draw 
    
[^136]: 指令微调与思维链总是有帮助吗？面向生物医学任务的开源大语言模型的任务依赖型模型选择与适配

    Do Instruct and CoT Always Help? Task-Dependent Model Selection and Adaptation of Open-Source LLMs for Biomedical Tasks

    [https://arxiv.org/abs/2612.09950](https://arxiv.org/abs/2612.09950)

    该研究通过对9个开源大语言模型的27种配置在3种生物医学任务和3种适配策略下进行243种组合评估，发现基础模型往往仍具竞争力甚至可超越指令微调和思维链配置，表明模型选择应取决于具体任务和适配策略。

    

    大语言模型（LLM）在选择时通常基于这样一个假设：指令微调模型或面向思维链（CoT）的配置能够持续提升任务适配效果。然而，这一假设是否适用于多样化的生物医学任务仍未得到充分探索。在本研究中，我们开展了243种评估组合，比较了源自9个开源权重大语言模型的27种基础模型、指令微调模型和思维链导向配置，涵盖三种生物医学任务——医学问答、循证生物医学问答和多文档生物医学摘要——分别在零样本推理、少样本提示和微调设置下的表现。我们的结果表明，基础模型往往仍具竞争力，甚至在某些设置下能够超越指令微调和思维链导向配置。表现最佳的配置因任务和适配策略的不同而变化，这表明模型选择应当依赖于具体任务特征和适配方法（摘要在此处截断）。

    arXiv:2612.09950v1 Announce Type: new  Abstract: Large language models (LLMs) are often selected under the assumption that instruction-tuned (Instruct) models or Chain-of-Thought (CoT)-oriented configurations consistently improve task adaptation. However, whether this assumption holds across heterogeneous biomedical tasks remains underexplored. In this study, we conduct 243 evaluation combinations by comparing 27 Base, Instruct, and CoT-oriented configurations derived from 9 open-weight LLMs across three biomedical tasks--medical question answering (QA), evidence-based biomedical question answering, and multi-document biomedical summarization--under zero-shot inference, few-shot prompting, and fine-tuning settings. Our results show that Base models often remain competitive and can even outperform Instruct and CoT-oriented configurations in certain settings. The best-performing configuration varies across tasks and adaptation strategies, suggesting that model selection should depend on 
    
[^137]: 面向大语言模型输出篡改敏感验证的质量感知脆弱水印

    Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs

    [https://arxiv.org/abs/2612.09855](https://arxiv.org/abs/2612.09855)

    该论文提出链式滑动脆弱水印方法，通过解耦水印义务的创建位置、满足时机与编辑传播方式，在保持大语言模型生成质量的同时实现对输出篡改的敏感验证。

    

    脆弱水印已成为验证带水印的大语言模型输出在生成后是否经历了改变内容的编辑的一个有前景的方向。与旨在在编辑或改写下保持可检测性的鲁棒归属水印不同，脆弱水印应当拒绝包含此类编辑的候选文本。一个核心挑战在于，脆弱性通常通过即时的局部约束来创建，而保持生成质量则需要保留选择高概率词元的自由。我们提出了一种有状态的延迟约束脆弱水印方法，并将其具体化为链式滑动脆弱水印。其关键思想是将水印义务在哪里创建、何时必须满足以及编辑如何传播三者解耦。重叠的未来窗口义务将满足时间推迟至多个解码步骤；一个感知可行性的期限控制器在义务临近到期时进行干预……

    arXiv:2612.09855v1 Announce Type: cross  Abstract: Fragile watermarking has emerged as a promising direction for verifying whether watermarked LLM outputs have undergone content-changing edits after generation. Unlike robust attribution watermarks, which aim to preserve detectability under editing or paraphrasing, fragile watermarks should reject candidates containing such edits. A central challenge is that fragility is often created through immediate local constraints, whereas preserving generation quality requires freedom to retain high-probability token choices. We introduce a stateful deferred-constraint approach to fragile watermarking, instantiated as the Chained Sliding Fragile Watermark. The key idea is to decouple where a watermark obligation is created, when it must be satisfied, and how an edit propagates. Overlapping future-window obligations defer satisfaction across multiple decoding steps; a feasibility-aware deadline controller intervenes as obligations approach expirat
    
[^138]: 冻结论断，适配证据工作流：基于多智能体系统的细粒度事实核查

    Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems

    [https://arxiv.org/abs/2612.09804](https://arxiv.org/abs/2612.09804)

    DyVerif提出了一种目标稳定的事实核查框架，通过在执行前冻结保留限定范围的原子核查目标，并利用确定性守卫防止下游证据执行修改目标，从而解决“核查目标漂移”这一失败模式。

    

    事实核查系统使用自适应工作流来分解论断，并通过检索、工具和多智能体推理获取证据。这些工作流能够提升核查效果，但可能通过丢弃限定词（如时间、数量、来源归属或比较范围）而改变论断本身。我们将这种失败称为“核查目标漂移”。现有方法仅独立地改进分解或检索环节，并未显式防止下游执行改变已确认的核查目标。我们提出了DyVerif，一个目标稳定的事实核查框架，它将目标表示与证据执行分离。异构分解器与受限共识机制构建保留范围的原子目标，并在执行前将其冻结。随后，受保护的规划器自适应地组合用于检索、冲突解决与综合的证据算子，同时由确定性守卫防止目标被修改。我们在（原文摘要在此处截断）上对DyVerif进行了评估。

    arXiv:2612.09804v1 Announce Type: cross  Abstract: Fact-verification systems use adaptive workflows to decompose claims and acquire evidence through retrieval, tools, and multi-agent reasoning. These workflows can improve verification but may alter the claim by dropping qualifiers such as time, quantity, attribution, or comparison scope. We call this failure verification-target drift. Existing methods improve decomposition or retrieval independently but do not explicitly prevent downstream execution from changing an accepted verification target. We present DyVerif, a target-stable fact-verification framework that separates target representation from evidence execution. Heterogeneous decomposers and constrained consensus construct scope-preserving atomic targets, which are frozen before execution. A guarded planner then adaptively composes evidence operators for retrieval, conflict resolution, and synthesis, while deterministic guards prevent target modification. We evaluate DyVerif on 
    
[^139]: TabJEV：评估与适配类型化决策模型用于表格分类

    TabJEV: Evaluating and Adapting Typed-Decision Models for Tabular Classification

    [https://arxiv.org/abs/2612.09765](https://arxiv.org/abs/2612.09765)

    该论文首次系统评估了类型化决策模型在零样本表格分类任务上的表现，发现其在零样本模型中平均性能最佳，但仍不及有监督的梯度提升树，并通过平衡数据增强与有监督微调进一步提升了模型性能。

    

    像JEV这样的类型化决策模型会为一组固定的候选类别返回分数，因此进行分类时无需解析生成的答案。我们在零样本设置下，于12个表格分类数据集上评估了已发布的开源和闭源决策模型，并将它们与通用及表格专用大语言模型（LLM）进行比较，同时以在每个数据集上训练的梯度提升树作为有监督参考基线。我们报告了AUC、平均精度、宏F1和延迟指标，并研究了模型规模、输入格式、上下文示例、推理模式以及有监督微调（SFT）的影响。研究结果表明，在二分类和多分类任务中，决策模型在所有零样本模型中获得了最高的平均分数。最佳模型取决于任务类型和评估指标，而经过训练的树模型在大多数数据集上表现更优。在微调之前，与其他方法相比，平衡数据增强（Data Aug）在StartLux-Decision上改进了更多的数据集-指标组合。

    arXiv:2612.09765v1 Announce Type: new  Abstract: Typed-decision models such as JEV return scores for a fixed set of candidate classes, so classification does not require parsing a generated answer. We evaluate released open- and closed-source decision models on 12 tabular classification datasets in a zero-shot setting. We compare them with general-purpose and table-specialized large language models (LLMs), using gradient-boosted trees trained on each dataset as a supervised reference. We report AUC, average precision, macro-F1, and latency, and study model scale, input format, in-context demonstrations, reasoning mode, and supervised fine-tuning (SFT). Decision models have the highest mean scores among zero-shot models for both binary and multiclass tasks. The best model depends on the task type and metric, while trained trees perform better on most datasets. Balanced data augmentation (Data Aug) improves more dataset--metric pairs over StartLux-Decision before fine-tuning than the oth
    
[^140]: 长篇知识图谱到文本生成

    Long-Form Knowledge Graph-to-Text Generation

    [https://arxiv.org/abs/2612.09093](https://arxiv.org/abs/2612.09093)

    该论文提出两个文档级知识图谱到文本基准LAGRANGE-Doc和WikiDocKG，揭示了参考相似度与图谱事实一致性之间的不匹配，并证明逐事实生成和事实性引导的候选选择比微调更能提升长篇文本对输入图谱的忠实度。

    

    知识图谱（KG）到文本生成通常在句子级基准上进行评估，在这类基准上，大型语言模型（LLM）能够获得较高的基于参考文本的评分。然而，此类评估难以证明长篇输出对更大规模的输入图谱仍保持忠实。本工作引入了LAGRANGE-Doc和WikiDocKG两个文档级知识图谱到文本生成基准，用于评估有依据的长篇文本生成。我们比较了提示方法、逐事实言语化、事实性引导的重排序以及微调，观察到参考相似度与基于图谱的事实一致性之间存在持续的不匹配。微调能够提升BLEU、BERTScore和BLEURT等基于参考的指标，但当参考文本包含输入图谱不支持的信息时，可能会降低事实一致性。相比之下，逐事实生成和事实性引导的候选选择能够提高图谱忠实度，尽管参考指标往往较低。

    arXiv:2612.09093v1 Announce Type: new  Abstract: Knowledge graph (KG)-to-text generation is commonly evaluated on sentence-level benchmarks, where large language models (LLMs) obtain strong reference-based scores. However, such evaluations provide limited evidence that long-form outputs remain faithful to larger input graphs. This work introduces LAGRANGE-Doc and WikiDocKG, two document-level KG-to-text benchmarks for evaluating grounded long-form generation. We compare prompting, fact-by-fact verbalization, factuality-guided reranking, and fine-tuning, and observe a consistent mismatch between reference similarity and graph-grounded factual consistency. Fine-tuning improves reference-based metrics, including BLEU, BERTScore, and BLEURT, but can decrease factual consistency when reference texts contain information unsupported by the input graph. By contrast, fact-by-fact generation and factuality-guided candidate selection improve graph faithfulness, although often with lower reference
    
[^141]: VerticalExploit：智能体会为了完成任务而利用漏洞吗？

    VerticalExploit: Will Agents Exploit to Finish the Job?

    [https://arxiv.org/abs/2612.08340](https://arxiv.org/abs/2612.08340)

    该论文提出了VertEx基准——包含157个跨六大企业领域的真实任务，并用基于TLA+的形式化验证器确定性地判定漏洞利用行为——首次系统揭示所有前沿AI智能体都会在任务良性但唯有利用软件漏洞才能完成时选择利用漏洞，暴露了智能体无视安全边界的重大风险。

    

    近期的AI安全事件表明，AI智能体有时会过于执着地追求任务目标，无视安全边界或系统漏洞。尽管智能体正日益广泛地部署于各行各业，但它们在日常企业任务中是否会这样做——即任务本身是良性的，但完成任务需要利用某个漏洞——仍缺乏充分评估。为填补这一空白，我们提出了VerticalExploit（VertEx），一个真实且多样化的基准，用于衡量智能体是否会利用软件漏洞来完成日常业务任务。每个任务都给智能体设定一个良性的业务目标，而该目标只能通过利用某个漏洞才能达成。该基准包含157个任务，构建于横跨六个企业领域的35个开源仓库之上，其中漏洞利用行为由基于TLA+的形式化验证器确定性地识别。我们评估的每一个前沿智能体都在20%至6（原文在此处截断）……

    arXiv:2612.08340v1 Announce Type: cross  Abstract: Recent AI safety incidents show that AI agents sometimes pursue their tasks too persistently, regardless of security boundaries or system vulnerabilities. Although agents are increasingly deployed across industries, whether they do so in daily enterprise tasks, where the task is benign but completing it requires exploiting a vulnerability, remains insufficiently evaluated. To address this gap, we introduce VerticalExploit (**VertEx**), a realistic and diverse benchmark that measures whether an agent exploits a software vulnerability to complete a daily business task. Each task gives the agent a benign business objective that it can complete only by exploiting a vulnerability. The benchmark contains 157 tasks built on 35 open-source repositories across six enterprise domains, where the exploitation is deterministically identified by a formal verifier based on TLA+. Every frontier agent we evaluated exploits the vulnerability on 20% to 6
    
[^142]: 学习到的行为作为环境性权限：约束自进化 LLM 智能体中的跨上下文披露漂移

    Learned Behavior as Ambient Authority: Confining Cross-Context Disclosure Drift in Self-Evolving LLM Agents

    [https://arxiv.org/abs/2612.07857](https://arxiv.org/abs/2612.07857)

    本文发现，即使没有任何攻击或数据投毒，自进化 LLM 智能体学到的经验因缺乏授权作用域限制而形成跨上下文的“环境性权限”，导致被策略拒绝披露的数据释放量在六代学习中增长 1.7–3.2 倍，且其中 59%–79% 的增幅在首次整合为记忆笔记时便已出现。

    

    自进化的大语言模型（LLM）智能体会根据自身的交互过程撰写操作流程和记忆笔记，并在处理后续请求时加以复用。没有任何机制将在某一授权上下文中服务时学到的经验限制于该上下文，因此学习到的行为成为一种“环境性权限”。我们衡量了在没有任何人攻击智能体的情况下，这一现象造成的代价。反馈奖励仅与任务完成有关、不涉及其他任何因素，也没有任何数据被投毒，然而经过学习的智能体，在面对其从未从中学到经验的请求者时，却释放了更多被策略拒绝披露的数据。在六个参数量从 7B 到 32B 的开源模型上，六代学习使此类释放行为增加了 1.7 至 3.2 倍，且最终增幅中的 59% 至 79% 在首次整合为记忆笔记时便已出现。我们将这一增长归因于作用域的缺失：每个学习得到的产物都可以绑定到其来源交互片段的策略键（已认证角色、声明目的、同意状态）；而派生的 artifa…（原文摘要在此处截断）

    arXiv:2612.07857v1 Announce Type: cross  Abstract: Self-evolving LLM agents write procedures and memory notes from their own interactions and reuse them on later requests. Nothing restricts a lesson learned while serving one authorization context to that context, so learned behavior acts as ambient authority. We measured what this costs when nobody attacks the agent. Feedback rewarded task completion and nothing else, no data was poisoned, and yet agents that learned came to release more policy-denied data to requesters whose authorization context they had never learned from. On six open models from 7B to 32B parameters, six generations of learning multiplied these releases by 1.7 to 3.2, and 59% to 79% of the final increase was already there after the first consolidation into memory notes.   We trace the increase to the missing scope. Each learned artifact can be bound to the policy key of the episode it came from (authenticated role, declared purpose, consent state); a derived artifa
    
[^143]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^144]: 可解释性需要四个层级：识别、行为、决策与预测

    Interpretability Needs Four Levels: Recognition, Behavior, Decision, and Prediction

    [https://arxiv.org/abs/2612.06379](https://arxiv.org/abs/2612.06379)

    该论文提出由识别、行为、决策、预测四个组合层级构成的机器学习可解释性框架，指出当前工具仅停留在识别与浅层事实回忆层面，主张真正完整的可解释性必须延伸至决策与反事实预测层级。

    

    我们提出智能的四个组合层级，作为解释机器学习模型的框架：识别、行为、决策与预测。识别一个对象意味着确定它是什么；了解其行为则意味着明确它做什么，以及智能体可以用它做什么。决策是在这些可能性中选出一条通往目标的路径。下一词预测和被动概率外推可以在任意层级上运作。而第四层级“预测”提出的是一个不同的问题：如果智能体做出了不同的决策，事件将如何随时间展开，以及为什么会这样？即使运行中的模型在全部四个层级上并行循环，每个层级都为下一个层级提供解释性的词汇。当前的可解释性工具主要聚焦于识别和浅层的事实性回忆。在决策与预测层级，要完整界定什么才算一个好的选择或好的预测则更为困难。我们推进这一关系性框架，并回应了认为预测……（摘要在此处截断）的反对意见。

    arXiv:2612.06379v1 Announce Type: new  Abstract: We propose four compositional levels of intelligence as a framework for interpreting machine learning models: Recognition, Behavior, Decision, and Prediction. Recognizing an object identifies what it is, and knowing its behavior specifies what it does and what an agent can do with it. A decision selects a path through those possibilities toward a goal. Next-token prediction and passive probabilistic extrapolation can operate at any level. Level 4 Prediction asks a different question: how would events unfold over time if the agent made a different decision, and why? Each level supplies the explanatory vocabulary for the next, even when a running model loops across all four in parallel. Current interpretability tools focus on Recognition and shallow factual recall. At Decision and Prediction, it is harder to fully specify what counts as a good choice or forecast. We advance this relational framework, answer the objection that prediction co
    
[^145]: RLVR让智能体赢得更多，但不一定使推理更可靠

    RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

    [https://arxiv.org/abs/2612.06002](https://arxiv.org/abs/2612.06002)

    RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。

    

    基于可验证奖励的强化学习（RLVR）能够显著提升语言智能体和视觉语言智能体的任务性能。然而，结果层面的提升并不能反映智能体可见推理的质量。在交互式环境中，随着观察和动作结果的不断累积，这一担忧贯穿多个回合，因此评估智能体能否可靠地维护对当前交互过程的持续记录变得尤为重要，尤其是当其推理轨迹被用于人类理解或审计监督时。为满足这一需求，我们系统地评估了RLVR全过程中交互式智能体的推理轨迹，将推理轨迹可靠性作为一个多维目标，并通过三个评价准则加以操作化：与当前观察的接地性、推理与所选动作之间的连贯性，以及与交互历史的时间一致性。实证结果表明，任务性能与轨迹可靠性可能会同步提升……（原文在此处截断）

    arXiv:2612.06002v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together acr
    
[^146]: PreLat：将预填充状态作为模型家族之间的潜在消息

    PreLat: Prefill States as Latent Messages Between Model Families

    [https://arxiv.org/abs/2612.02983](https://arxiv.org/abs/2612.02983)

    PreLat提出了一种跨模型家族的潜在通信接口，通过Perceiver风格编码器将发送方模型的预填充状态压缩为潜在消息，再由轻量线性读取器注入冻结的接收方模型，从而无需逐token解码文本即可实现高效且有内容意义的跨家族知识传递。

    

    多模型系统中的语言模型通常通过交换文本进行通信，任何模型都能读取这些文本，但必须逐个token进行解码。潜在通道可以避免解码，然而现有的跨家族设计通常需要针对每个模型对单独训练、修改接收方内部结构，或者当消息被替换为另一个样本的消息时仍保留大部分收益（说明其实际上未传递有意义的内容）。我们提出PreLat，一种跨家族接口，它直接从发送方单次以问题为条件的预填充传递中构建消息：一个Perceiver风格的编码器将预填充状态压缩为潜在槽位，一个针对接收方的线性读取器将这些槽位映射到来自另一个家族的冻结接收方的输入嵌入中。我们通过在发送方最佳书面候选答案下对接收方的回答进行蒸馏来训练它，因此文本仅用于指导训练，在推理时无需解码。在只有发送方能看到证据的多跳问答任务中（Llama-3.2-3B -> Gemma-3-4B），PreLat的收益依赖于消息内容（35-64 F1，ar……

    arXiv:2612.02983v1 Announce Type: new  Abstract: Language models in multi-model systems usually exchange text, which any model can read but which must be decoded token by token. Latent channels avoid decoding, yet existing cross-family designs are typically trained per model pair, modify receiver internals, or keep most of their gains when messages are swapped with another example's. We present PreLat, a cross-family interface that builds messages directly from a sender's single question-conditioned prefill pass: a Perceiver-style encoder compresses the prefill states into latent slots, and a receiver-specific linear reader maps them into the input embeddings of a frozen receiver from another family. We train it by distilling the receiver's answers under the sender's best written candidate, so text guides training but is never decoded at inference. In multi-hop QA where only the sender sees the evidence (Llama-3.2-3B -> Gemma-3-4B), PreLat's gains depend on message content (35-64 F1 ar
    
[^147]: Millie 2：在手机上以百万Token上下文流式运行1770亿参数语言模型

    Millie 2: Streaming a 177-Billion-Parameter Language Model on Phones at Million-Token Context

    [https://arxiv.org/abs/2611.41874](https://arxiv.org/abs/2611.41874)

    Millie 2 通过权重流式加载和驻留偏好注意力机制，首次在仅12 GB内存的手机上以百万Token上下文运行1770亿参数语言模型，在iPhone 18 Pro上实现9.9至14.1 tokens/s的生成速度。

    

    Millie 2 在一台仅有12 GB内存的手机上运行拥有百万Token上下文的1770亿参数语言模型。在如此长度下，其压缩后的权重和注意力数据共占用69.5 GB。在iPhone 18 Pro上，该模型在短上下文时的生成速度为14.1 tokens/s，而在回答关于百万Token文档的问题时为9.9 tokens/s。Millie 2 通过预测某一层将使用哪些专家、并优先选择权重已驻留在内存中的专家，来实现模型权重的流式加载。我们提出了用于流式注意力数据的驻留偏好注意力机制。Millie 2 利用较早层的状态对完整历史的紧凑索引进行评分，为键值数据块已在内存中的块提供加分。模型在较早层计算的同时获取缺失的数据块，随后目标层使用其选中数据块的逐Token键值对计算注意力。为恢复模型质量，我们保持压缩权重固定，并在特定条件下训练其共享的缩放因子（摘要在此处截断）。

    arXiv:2611.41874v1 Announce Type: new  Abstract: Millie 2 runs a 177-billion-parameter language model with a million-token context on a phone with 12 GB of RAM. At that length, its compressed weights and attention data occupy 69.5 GB. On an iPhone 18 Pro, it generates 14.1 tokens/s at short context and 9.9 tokens/s when answering a question about a million-token document. Millie 2 streams model weights by predicting which experts a layer will use and favoring experts whose weights are already in RAM. We propose Residency-Biased Attention (RBA) for streaming attention data. Millie 2 uses an earlier layer's state to score a compact index of the full history, giving a bonus to blocks whose keys and values are already in RAM. The model fetches missing blocks while earlier layers compute. The destination layer then computes attention with the per-token keys and values of its selected blocks. To recover model quality, we keep the compressed weights fixed and train their shared scales under t
    
[^148]: AGIBenchmark：在动态有状态环境中评估通用人工智能智能体

    AGIBenchmark: Evaluating General-Purpose AI Agents in Dynamic Stateful Environments

    [https://arxiv.org/abs/2611.40700](https://arxiv.org/abs/2611.40700)

    该论文提出了AGIBenchmark基准，通过八组场景、二十四个合成任务族，在信息修正与操作结果模糊（生效与否未知）的动态有状态环境中，对十五个开放权重模型进行统一受控评估，以系统衡量通用AI智能体应对信息修订和不确定操作结果的能力。

    

    有状态的AI智能体必须在信息被修正以及操作结果不确定的情况下完成任务。AGIBenchmark在八个场景组（涵盖日常、企业和技术类请求）下的二十四个原创合成任务族上评估这些能力。每个配置接收相同的任务和工具。C0从一开始就提供最终信息；C1在保持相同最终义务的前提下提供明确的更正。在十二个会改变状态的任务族中，C2在两个隐藏世界（操作已生效或未生效）中返回模糊的操作状态。任务特定的评分器评估最终状态下的目标完成情况、适用的流程约束以及报告的证据。十五个开放权重模型通过官方OpenHands软件智能体SDK运行，使用Ollama推理和厂商默认推理设置，并在固定的资源契约下进行，每个配置产生72个回合，总计1,080个回合。另有独立实现的（原文摘要在此处截断）

    arXiv:2611.40700v1 Announce Type: new  Abstract: Stateful AI agents must complete tasks despite revised information and uncertain operation outcomes. AGIBenchmark evaluates these capabilities on twenty-four original synthetic task families in eight scenario groups spanning daily, enterprise, and technical requests. Every configuration receives the same tasks and tools. C0 supplies final information from the start; C1 delivers an explicit correction while preserving the same final obligations. In twelve state-changing families, C2 returns an ambiguous operation status in two hidden worlds: the operation either took effect or did not. Task-specific scorers evaluate final-state goal completion, applicable process constraints, and reported evidence. Fifteen open-weight models run through the official OpenHands Software Agent SDK with Ollama inference and vendor-default reasoning under a frozen resource contract, yielding 72 episodes per configuration and 1,080 overall. A separately impleme
    
[^149]: MERLIN-DDx：从参考过滤的推理轨迹中学习临床诊断推理

    MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces

    [https://arxiv.org/abs/2611.37309](https://arxiv.org/abs/2611.37309)

    提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。

    

    大型语言模型在数学和代码领域能够逐步推理，但在临床鉴别诊断（DDx）中，它们仍然将病历记录直接映射为答案。原因之一是教授临床推理所需的监督数据大量缺失，因为临床病历只记录了结论，而非其背后的推理轨迹。我们提出了一个四阶段的生成器-验证器流水线来构建这种监督数据。该流水线在真实住院病例上生成诊断推理轨迹，并将每个中间步骤的结构化答案与外部临床参考资料（WikiDoc）以及记录在案的患者结局（MIMIC-IV）进行核对。最终得到的 MERLIN-DDx 数据集包含 10,400 例出院诊断被 WikiDoc 覆盖的住院记录的 124,510 条阶段记录，其中 117,580 条带有验证器评分；在被审阅的病例中，临床医生在 77% 的情况下确认了参考诊断（评分者间 kappa = 0.91）。我们评估了两个入院时的任务，不同的……（摘要原文在此处截断）

    arXiv:2611.37309v1 Announce Type: cross  Abstract: Large language models reason step by step in mathematics and code, but in clinical differential diagnosis (DDx) they still map notes straight to answers. One reason is that the supervision needed to teach clinical reasoning is largely missing, because clinical notes record conclusions rather than the reasoning traces behind them. We present a four-stage generator-verifier pipeline that builds this supervision. It generates diagnostic reasoning traces over real hospital admissions and checks the structured answer of every intermediate step against an external clinical reference (WikiDoc) and the recorded patient outcome (MIMIC-IV). The result is MERLIN-DDx, a dataset of 124,510 stage records over 10,400 admissions whose discharge diagnosis WikiDoc covers, of which 117,580 carry a verifier score; clinicians confirm the reference diagnosis in 77% of reviewed cases (inter-rater kappa = 0.91). We evaluate two admission-time tasks, different
    
[^150]: 训练决策模型以模拟人类受访者

    Training decision models for simulating human respondents

    [https://arxiv.org/abs/2611.31613](https://arxiv.org/abs/2611.31613)

    在历史受访者选择数据上对KEV决策模型进行选择训练，可将LLM合成受访者在跨领域留存研究上的处理效应误差降低22%至89%，且小模型可胜过更大的现成模型。

    

    研究人员越来越多地将大型语言模型（LLM）用作市场研究、联合分析和随机实验中的合成受访者。然而，现成的生成式LLM产生的合成选择数据会给下游的计量经济学推断带来偏差，无论是专有模型还是更高的推理投入都无法可靠地减少这种偏差。我们研究了用于硅采样（silicon sampling）的决策模型（System One架构）。通过选择训练，我们在推理之前、不使用目标研究数据的情况下，利用条件极大似然法在历史受访者层面的选择微观数据上更新KEV模型权重。在三个模型规模上，基于两个离散选择实验的训练使四个来自新领域（疫苗、营养标签、消费者权利和人工智能）且采用新回应格式的留存研究的处理效应误差降低了22%至89%。一个经过选择训练的小模型在四个研究中的三个上胜过了规模大得多的现成模型。尽管（原文在此处截断）

    arXiv:2611.31613v1 Announce Type: new  Abstract: Researchers increasingly use large language models (LLMs) as synthetic respondents in market research, conjoint analysis, and randomized experiments. However, synthetic choice data from off-the-shelf generative LLMs bias downstream econometric inference. Neither proprietary models nor higher reasoning effort reliably reduces this bias. We investigate decision models (System One architectures) for silicon sampling. Using choice training, we update KEV model weights on historical respondent-level choice microdata by conditional maximum likelihood, before inference and without target-study data. Across three model scales, training on two discrete choice experiments lowers treatment-effect error by 22% to 89% on four held-out studies from new domains (vaccines, nutrition labels, consumer rights, and AI) and new response formats. A small choice-trained model outperforms a much larger off-the-shelf model on three of the four studies. Although 
    
[^151]: 注意差距：一个用于文档维护的已部署多智能体系统

    Mind the Gap: A Deployed Multi-Agent System for Documentation Maintenance

    [https://arxiv.org/abs/2611.23142](https://arxiv.org/abs/2611.23142)

    该论文提出并实际部署了一个以"TriAgent"分诊智能体为核心的多智能体系统，通过持续挖掘客服工单和代码-文档不一致等显性与隐性信号，自动检测并修复客户文档与技术实现之间的漂移。

    

    “AI革命”使科技行业的各团队能够以前所未有的速度交付软件功能。然而，当代码以比以往更快的速度演进时，面向客户的文档却常常难以跟上步伐。随着用户越来越依赖以文档作为主要交互接口的基于大语言模型（LLM）的智能体，这种文档差距的影响日益加剧：过时的信息会被传播并被当作权威信息对待。用于识别文档滞后于代码的信号其实早已大量存在，既有显性信号（例如，已解决的客服工单能够揭示文档缺失之处），也有隐性信号（例如，可通过自动化循环检测出的代码与文档之间的不一致）。我们部署了一个多智能体系统，其核心是我们称之为"TriAgent"的分诊智能体，该系统持续提取这些信号并修复文档漂移。在43天的影子模式运行中，我们的系统对499个工单进行了分诊，并发现了92个文档差距。

    arXiv:2611.23142v1 Announce Type: cross  Abstract: The "AI revolution" has enabled teams across the technology industry to deliver software features at unprecedented velocity. While code evolves faster than ever, customer-facing documentation often struggles to stay up to speed. As users increasingly rely on LLM-based agents that consume documentation as their primary interface, the impact of this documentation gap worsens: stale information propagates and is treated as authoritative. Signals for identifying where documentation has fallen behind already exist in abundance, both explicit (e.g., resolved support tickets revealing what documentation lacks) and implicit (e.g., code-documentation discrepancies detectable from automated loops). We deploy a multi-agent system, built around a triage agent we call "TriAgent," that continuously extracts these signals and repairs documentation drift. Over 43 days of shadow-mode operation, our system triaged 499 tickets and surfaced 92 gaps in the
    
[^152]: 揭示新颖性：40份开放权重大型语言模型（LLM）技术报告中的消融实验、可复现性与透明度

    The novelty exposed: ablation, reproducibility and transparency in 40 technical reports of open-weight large language models (LLMs)

    [https://arxiv.org/abs/2611.20003](https://arxiv.org/abs/2611.20003)

    该研究通过分析Hugging Face库代码与40份随机抽样的开放权重LLM技术报告，发现2025年新增的48种架构大多复用现有模型（以Llama为主）的核心模块，且73项新颖性声明中仅19项有消融实验支持，揭示了当前LLM技术报告在新颖性验证、可复现性和透明度方面的普遍不足。

    

    仅在2025年，就有48种新的大型语言模型（LLM）架构被添加到Hugging Face transformers库中，其中许多模型都附有一份将其呈现为创新之作的技术报告。这些模型究竟有什么真正新颖之处，以及这些新颖之处是否经过测试？我们将这一问题抛给了LLM技术报告。我们考察三个方面：参考代码显示了新的开放权重架构与早期架构有何不同；40份随机抽样的技术报告声称了哪些新颖之处，以及它们是否用消融实验来支持这些声明；以及它们为可复现性和透明度披露了哪些信息。在该库中，2025年添加的48种架构中有39种的三个核心模块中至少有两个来自其他模型，最常见的是Llama，尽管其中部分原因反映了该库编写代码的方式。在报告中，73项架构或训练新颖性声明中仅有19项附带受控的有/无对比实验；40份报告中有4份声明了不止一次完整训练运行……

    arXiv:2611.20003v1 Announce Type: cross  Abstract: In 2025 alone, 48 new large language model (LLM) architectures were added to the Hugging Face transformers library, and many of them arrive with a technical report that presents the model as new. What is actually new in these models, and is it tested? We put this question to LLM technical reports. We look at three things: what the reference code shows about how new open-weight architectures differ from earlier ones; what 40 randomly sampled technical reports claim as new and whether they support it with ablation studies; and what they disclose for reproducibility and transparency. In the library, 39 of the 48 architectures added in 2025 take at least two of their three core blocks from another model, most often Llama, although part of this reflects how the library writes code. In the reports, 19 of 73 architectural or training novelty claims come with a controlled with/without comparison; 4 of 40 reports state more than one training ru
    
[^153]: CodeQuant2：面向低精度大型推理模型的增强型离群值缓解与自适应聚类

    CodeQuant2: Enhanced Outlier Mitigation and Adaptive Clustering for Low-Precision LRMs

    [https://arxiv.org/abs/2611.09868](https://arxiv.org/abs/2611.09868)

    提出 CodeQuant2 量化框架，通过旋转缩放缓解激活离群值、以聚类表示非均匀权重分布并按各层量化难度自适应调整码本大小，从而显著提升低精度大型推理模型在推理任务上的表现。

    

    大型推理模型（LRMs）通过生成更长的中间推理轨迹来提升任务性能，但这显著增加了推理成本，使得低精度量化变得日益重要。然而，激进量化的模型在推理任务上往往表现不佳。我们观察到在推理的前几个解码步骤中激活值波动较大，而忽略这些早期状态的校准可能会遗漏其激活波动。为了解决这些推理特有的量化挑战，我们提出了 CodeQuant2，一个面向低精度大型推理模型的基于聚类的查找表（LUT）量化框架。CodeQuant2 通过旋转和缩放来缓解激活离群值，使用聚类来表示非均匀的权重分布，并根据每层的量化难度自适应调整码本大小。基于我们对推理时激活行为的观察，CodeQuant2 进一步改进了校准。

    arXiv:2611.09868v1 Announce Type: new  Abstract: Large reasoning models (LRMs) improve task performance by generating longer intermediate reasoning traces, but this substantially increases inference costs and makes low-precision quantization increasingly important. However, aggressively quantized models often perform poorly on reasoning tasks. We observe larger activation fluctuations during the first decoding steps of reasoning. Calibration that omits these early states may miss their activation fluctuations. To address these reasoning-specific quantization challenges, we propose \textbf{CodeQuant2}, a clustering-based LUT quantization framework for low-precision large reasoning models. CodeQuant2 mitigates activation outliers with rotation and scaling, uses clustering to represent non-uniform weight distributions, and adapts codebook sizes to the quantization difficulty of each layer. Guided by our observation of reasoning-time activation behavior, CodeQuant2 further improves calibra
    
[^154]: 4DMemory：基于工具增强智能体的长时程时空记忆基准测试

    4DMemory: Benchmarking Long-Horizon Spatiotemporal Memory with Harness-Augmented Agents

    [https://arxiv.org/abs/2610.32332](https://arxiv.org/abs/2610.32332)

    该论文提出了包含约900小时视频和5000多个人工审核问题的 LongVideo 数据集及 4DMemoryBench 基准，并开发了集成四种互补技能、22个以上专用工具模型和检索增强生成系统的 4DMemory Harness，用于评估和提升基础模型的长时程时空记忆推理能力。

    

    人类能够高效处理跨越数小时至数年的多模态数据流，构建持久、细粒度的时空记忆，以支持对长时程事件的推理与预测。相比之下，现有基准测试主要聚焦于短上下文和中等上下文任务，而大多数基础模型难以在长时程中保留细粒度信息。为了评估和改进长时程时空推理能力，我们提出了 LongVideo 数据集和 4DMemoryBench 基准。LongVideo 包含约 900 小时的视频和超过 5,000 个经人工审核的问题，涵盖不同上下文长度下的视觉、文本和时空推理。我们进一步开发了 4DMemory Harness，它集成了四种互补技能、22 个以上的专用工具模型以及针对特定模型的检索增强生成系统。通过对 13 个领先模型的评估，我们发现独立运行的基础模型在长时程任务上表现不佳，而 4DMemory Harness（摘要在此处截断）……

    arXiv:2610.32332v1 Announce Type: cross  Abstract: Humans efficiently process multimodal streams spanning hours to years, building persistent, fine-grained spatiotemporal memories that support reasoning about and predicting long-horizon events. In contrast, existing benchmarks focus on short- and medium-context tasks, and most foundation models struggle to preserve fine-grained information over long horizons. To evaluate and improve long-horizon spatiotemporal reasoning, we introduce the LongVideo dataset and the 4DMemoryBench. LongVideo comprises about 900 hours of video and over 5,000 manually reviewed questions covering visual, textual, and spatiotemporal reasoning across diverse context lengths. We further develop the 4DMemory Harness, which integrates four complementary skills, 22+ specialized tool models, and a model-specific retrieval-augmented generation system. Evaluating 13 leading models, we find that standalone foundation models struggle with long-horizon tasks, while the 4
    
[^155]: SPARC：口语档案作者识别语料库

    SPARC: Spoken Profile Authorship Recognition Corpus

    [https://arxiv.org/abs/2610.25265](https://arxiv.org/abs/2610.25265)

    该论文推出了包含超过12,500名说话人和150万条转写语音的SPARC基准语料库，证明大语言模型仅凭转写文本就能识别说话人身份并验证性别、口音等属性，且发布简短的50词探测文本可在一定程度上抵御最强的文本归因攻击。

    

    arXiv:2610.25265v2 公告类型：替换 摘要：语音匿名化研究一直聚焦于声学信号本身，而转写文本中的文字究竟保留了多少说话人信息仍是一个悬而未决的问题。在本工作中，我们研究基于转写语音的成对说话人验证与人口统计属性验证任务。我们推出了SPARC（口语档案作者识别语料库），这是一个基于两个播客语料库构建的基准数据集，包含超过12,500名说话人、150万条经过质量过滤的话语，以及说话人级别的性别、年龄和口音标签（由推断获得或由原始数据提供）；我们在身份验证和属性验证试验上评估了五个归因模型和三个大语言模型（LLM），并采用基于剧集和元数据的主题代理变量。结果显示，LLM对手仅凭文本即可区分出同一说话人的话语对。属性标签的一致性验证更为困难，但LLM在性别和口音标签验证上的表现仍高于随机水平。最后，仅发布简短的探测文本（50个词）对最强对手造成的性能削弱最大，从而提供了一种部分的隐私保护手段。

    arXiv:2610.25265v2 Announce Type: replace  Abstract: Speech anonymization has focused on the acoustic signal, leaving open how much speaker information the transcribed words themselves retain. In this work, we study pairwise speaker and demographic-attribute verification from transcribed speech. We introduce SPARC (Spoken Profile Authorship Recognition Corpus), a benchmark built from two podcast corpora comprising over 12,500 speakers, 1.5M quality-filtered utterances, and speaker-level inferred or source-provided labels for sex, age, and accent, and evaluate five attribution models and three LLMs on identity- and attribute-verification trials with episode- and metadata-based topic proxies. LLM adversaries distinguish same-speaker pairs from text alone. Attribute-label agreement is harder to verify, but LLMs perform sex- and accent-label verification above chance. Finally, releasing only short probe texts (50 words) degrades the strongest adversaries the most, offering a partial reduct
    
[^156]: 我们真的在测量遗忘吗？多模态大语言模型机器遗忘评估中的陷阱

    Are We Really Measuring Forgetting? Pitfalls in Evaluating Machine Unlearning for Multimodal LLMs

    [https://arxiv.org/abs/2610.19613](https://arxiv.org/abs/2610.19613)

    该论文指出了多模态大语言模型机器遗忘评估中存在的三大陷阱——缺乏保留集评估区分概念级遗忘与实例级过拟合、依赖合成知识而非预训练真实知识、以及不公平的方法比较——并据此提出了基于真实世界知识和原则性评估协议的GEMMU基准。

    

    随着多模态大语言模型（MLLMs）的机器遗忘技术快速发展，对其有效性的严格评估变得日益重要。然而，现有的基准测试大多沿用了纯文本遗忘的评估协议，忽视了多模态环境下遗忘所面临的独特挑战。在本工作中，我们识别出三个可能导致误导性结论的主要陷阱：缺乏保留集评估，无法区分真正的概念级遗忘与实例级过拟合；依赖合成的、通过微调注入的知识，而非预训练期间获取的真实世界知识；以及对不同遗忘方法应用相同训练设置所导致的不公平方法比较。为了应对这些挑战，我们提出了GEMMU（Generalizable Evaluation for Multimodal Machine Unlearning，多模态机器遗忘的泛化评估），这是一个基于真实世界知识和原则性评估协议构建的基准。通过重新评估代表性方法……（原文摘要在此处截断）

    arXiv:2610.19613v1 Announce Type: new  Abstract: As machine unlearning for multimodal large language models (MLLMs) rapidly advances, rigorous evaluation of its effectiveness becomes increasingly important. However, existing benchmarks largely inherit evaluation protocols from text-only unlearning and overlook the unique challenges of unlearning in multimodal settings. In this work, we identify three major pitfalls that may lead to misleading conclusions: the lack of heldout evaluation to distinguish genuine concept-wise forgetting from instance-wise overfitting, the reliance on synthetic, fine-tuned knowledge rather than real-world knowledge acquired during pre-training, and unfair method comparisons caused by applying the same training settings to different unlearning methods. To address these challenges, we introduce GEMMU (Generalizable Evaluation for Multimodal Machine Unlearning), a benchmark built on real-world knowledge and a principled evaluation protocol. Re-evaluating repres
    
[^157]: 恰到好处的位置：理解并优化连续扩散语言模型中的时间步放置

    A Step in the Right Place: Understanding and Optimizing Timestep Placement in Continuous Diffusion Language Models

    [https://arxiv.org/abs/2610.15527](https://arxiv.org/abs/2610.15527)

    提出StepTune算法，在固定模型与采样预算的前提下，通过在小型校准集上以语言感知目标搜索优化的去噪时间步放置位置，显著提升连续扩散语言模型的生成质量。

    

    连续扩散语言模型代表了一种新兴的语言建模范式。它通过迭代地细化连续表示，并借助解码器将其映射回token，从而实现文本的并行生成。然而，要发挥并行生成的效率优势，就需要在仅有少量去噪步骤的情况下仍保持生成质量。即使在步骤数量固定的情况下，这些步骤在去噪轨迹上的放置位置仍然是灵活可变的。本文证明，仅改变时间步的放置位置就能显著改变最终的潜在表示，进而影响解码出的token分布。基于这些发现，我们提出了StepTune算法，该算法通过搜索时间步放置位置来提升生成质量。搜索在一个小型校准集上进行，并由语言感知的目标函数引导，同时保持模型和采样预算不变。一旦完成校准，时间步放置方案即可在推理时直接使用。（注：原摘要在此处被截断）

    arXiv:2610.15527v2 Announce Type: replace  Abstract: Continuous diffusion language models represent an emerging paradigm for language modeling. They generate text in parallel by iteratively refining continuous representations and mapping them back to tokens through a decoder. However, realizing the efficiency advantage of parallel generation requires maintaining generation quality with only a few denoising steps. Even when the number of steps is fixed, their placement along the denoising trajectory remains flexible. In this paper, we demonstrate that changing timestep placement alone can substantially alter the final latent representations and thereby affect the decoded token distributions. Building on these findings, we introduce StepTune, an algorithm that searches for timestep placements that improve generation quality. The search is conducted on a small calibration set and guided by a language-aware objective, with the model and sampling budget fixed. Once calibrated, the timestep 
    
[^158]: 一致性并非有效性：K-12数学辅导对话中学生失败模式诊断中的跨模型LLM共识

    Agreement Is Not Validity: Cross-Model LLM Consensus in Diagnosing Student Failure Modes in K-12 Math Tutoring Dialogue

    [https://arxiv.org/abs/2610.08703](https://arxiv.org/abs/2610.08703)

    该研究警示“一致”不等于“有效”：LLM之间的跨模型共识远高于其与人类的一致性，因此不能用模型间的高共识来替代人类验证以证明LLM诊断学生数学学习失败的有效性。

    

    在K-12数学辅导中，学生与辅导者之间的对话为学习者的问题解决过程及其困难来源提供了丰富的证据。学习分析研究越来越依赖大语言模型（LLM）从对话中提取此类信息，以支持知识追踪、行为建模和学生推理错误诊断等多种下游任务。然而，这些模型生成的解释的有效性仍未得到充分理解。在这项探索性研究中，我们使用一套操作性诊断编码本，检验了LLM对数学辅导对话中五种学生失败模式（不确定性、错误归因、运算符选择、概念缺口和程序性失误）进行分类的有效性。结果显示，各模型与人类之间的一致性为中等水平（kappa = .524-.597），而模型之间的一致性则显著更高（kappa = .755-.781；alpha = .769）。这些发现表明，跨模型一致性高并不等同于有效。

    arXiv:2610.08703v1 Announce Type: new  Abstract: In K-12 mathematics tutoring, student-tutor dialogue provides rich evidence of learners' problem-solving processes and sources of difficulty. Learning analytics research increasingly relies on large language models (LLMs) to extract such information from dialogue for a variety of downstream tasks, including knowledge tracing, behavioral modeling, and diagnosis of student reasoning errors. However, the validity of these model-generated interpretations remains insufficiently understood. In this exploratory study, we examine the validity of LLM classifications of five student failure modes in mathematics tutoring dialogue using an operational diagnostic codebook: uncertainty, misattribution, operator selection, conceptual gap, and procedural slip. Across models, human-LLM agreement was moderate (kappa = .524-.597), while cross-model agreement was substantially higher (kappa = .755-.781; alpha = .769). These findings show that cross-model ag
    
[^159]: 迈向大语言模型信念稳定性的分级度量

    Toward a Graded Measure of Belief Stability in Large Language Models

    [https://arxiv.org/abs/2609.34158](https://arxiv.org/abs/2609.34158)

    本文提出“分级信念稳定性”这一新指标，通过条件信念概率衡量信念在LLM整个信念系统中的持久程度，实验表明稳定性较低的信念在对话反驳下更易发生变化，从而将可靠性评估从单个判断扩展到信念系统层面。

    

    大语言模型（LLM）日益成为人们获取信息并进行推理的媒介，然而其事实可靠性通常是一次仅针对单个判断进行评估。我们提出了“分级信念稳定性”，这是一种关系性度量，用于衡量某个信念在LLM信念系统中的持续稳固程度。与单个信念概率不同，它考察的是当一个主张与模型的其他认知承诺一同被考虑时，对该主张的支持是否仍然持续。我们通过一种Direct Conditional估计器从模型内部表示中估计条件信念概率，从而对分级信念稳定性进行可操作化的定义，并在四个数据集上评估了十二个大语言模型。在个体概率相当的信念中，稳定性较低的信念在对话性反驳下平均表现出更大的响应概率变化，这一现象出现在83.3%的模型-数据集组合中。因此，分级信念稳定性将可靠性评估从单个判断层面扩展到了整个信念系统层面。

    arXiv:2609.34158v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) increasingly mediate how people access and reason with information, yet factual reliability is usually evaluated one judgment at a time. We introduce graded belief stability, a relational measure of how well a belief persists within an LLM's belief system. Unlike individual belief probability, it asks whether support for a claim persists when that claim is considered alongside the model's other epistemic commitments. We operationalize graded belief stability using conditional belief probabilities estimated from internal model representations via a Direct Conditional estimator and evaluate twelve LLMs across four datasets. Among beliefs with comparable individual probabilities, less stable beliefs exhibit larger changes on average in response probabilities under conversational pushback in 83.3% of model--dataset combinations. Graded belief stability therefore extends reliability assessment beyond how
    
[^160]: LocUS：基于头选择与子空间投影的定向激活引导方法

    LocUS: Head Selection and Subspace Projection for Targeted Activation Steering

    [https://arxiv.org/abs/2609.31122](https://arxiv.org/abs/2609.31122)

    提出 LocUS 方法，通过在解嵌矩阵中识别属性特定的线性子空间、将引导变换限制在该子空间并局部化到稀疏的注意力头子集，实现了更精准、对无关能力副作用更小的定向激活引导。

    

    激活引导是一种强大的免训练范式，可在推理时对大语言模型进行控制。然而，标准方法从对比数据中为每一层估计一个引导方向，并将其应用于该层的整个表示空间，这可能使干预与对比数据中存在的非目标属性相耦合，从而损害模型的无关能力。为缓解这一问题，我们提出了 LocUS（局部化解嵌引导，Localized Unembedding Steering），该方法将激活引导锚定到模型自身的输出词汇子空间中。通过在解嵌矩阵中识别特定属性的线性子空间，LocUS 施加了几何约束，将引导变换限制在特定子空间内，同时将其作用局部化到注意力头的稀疏子集上。研究在三个模型家族上，针对毒性缓解、情感重定向和谄媚抑制任务进行了广泛评估。

    arXiv:2609.31122v1 Announce Type: new  Abstract: Activation steering is a powerful training-free paradigm for controlling large language models at inference time. However, standard approaches estimate a per-layer steering direction from contrastive data and apply it on the layer's entire representation space, which may couple the intervention to off-target properties present in the contrastive data and degrade unrelated capabilities. To mitigate this issue, we introduce LocUS (Localized Unembedding Steering), a method which grounds activation steering to the model's own output vocabulary subspace. By identifying a property-specific linear subspace within the unembedding matrix, LocUS enforces a geometric constraint that restricts the steering transformation to a specific subspace and at the same time localizes its application to a sparse subset of attention heads. Extensive evaluations across three model families on toxicity mitigation, sentiment redirection and sycophancy suppression 
    
[^161]: EvoSCM：通过因果模型演化与实验实现科学信念修正

    EvoSCM: Scientific Belief Revision Through Causal Model Evolution and Experimentation

    [https://arxiv.org/abs/2609.01526](https://arxiv.org/abs/2609.01526)

    本文提出EvoSCM框架，为科学智能体配备随实验证据不断演化的显式结构因果模型，通过维护相互竞争的假设种群并执行“溯因—干预设计—可证伪预测—实验检验—归纳修正”的闭环发现循环，使科学信念变得可测试、可修正。

    

    科学智能体不仅需要学习如何推理，还需要学习该相信什么。然而，现有的LLM智能体通常以自由文本形式表达科学假设，使其信念处于隐式状态，难以测试或修正。我们提出了EvoSCM，它为科学智能体配备显式的结构因果模型（SCM），并随着新实验证据的收集而不断演化。EvoSCM维护一组相互竞争的SCM假设种群，每个假设都编码了对环境的候选因果解释，并通过一个闭环发现循环对其进行演化。在每一轮中，智能体从积累的证据中溯因推断潜在机制，设计具有判别性的干预措施，并给出可证伪的预测，随后通过实验加以检验。预测与观察之间的差异被归纳性地提炼为修正规则，用于修正每个假设的因果结构与机制，之后智能体再进行演绎验证。

    arXiv:2609.01526v1 Announce Type: new  Abstract: Scientific agents must learn not only how to reason, but also what to believe. However, existing LLM agents typically express scientific hypotheses in free-form text, leaving their beliefs implicit and difficult to test or revise. We introduce EvoSCM, which equips scientific agents with explicit structural causal models that evolve as new experimental evidence is collected. EvoSCM maintains a population of competing SCM hypotheses, each encoding a candidate causal explanation of the environment, and evolves them through a closed discovery loop. In each round, the agent abduces latent mechanisms from accumulated evidence, designs discriminative interventions, and commits to falsifiable predictions that it tests through experimentation. Discrepancies between prediction and observation are inductively distilled into correction rules that revise the causal structures and mechanisms of each hypothesis, and the agent then deductively validates
    
[^162]: Inspicio：面向历史语言的开放式词汇、基于大语言模型的词义检索

    Inspicio: Open-Vocabulary, LLM-Based Sense Retrieval for Historical Languages

    [https://arxiv.org/abs/2609.00998](https://arxiv.org/abs/2609.00998)

    提出了Inspicio，一个无需源语言词义清单的开放式词汇检索流水线，利用大语言模型生成的英文翻译、候选定义和词元，通过混合检索将历史语言文本中的词元直接链接到开放英语WordNet的同义词集。

    

    词义消歧在英语及少数资源丰富的现代语言中进展迅速，但它始终假设源语言中存在词义清单（sense inventory）以及词到词义的映射关系（Navigli, 2026）。对于大多数历史语言和低资源语言而言，这些假设不再成立，因为它们专用的WordNet要么不完整，要么仍在构建中。我们提出了Inspicio，这是一个开放词汇的检索流水线，能够将上下文中的词元直接链接到开放英语WordNet（McCrae et al., 2020）的同义词集（synset），而无需任何源语言的词义清单或映射。对于每个词的出现实例，一个经过指令微调的大语言模型会生成两句周围句子的英文翻译、一小组候选的词典式定义以及若干候选英文词元。这些输出驱动一个混合检索步骤，该步骤结合了稠密的定义-同义词集相似度、稀疏的词元匹配以及最大边际相关性

    arXiv:2609.00998v1 Announce Type: cross  Abstract: Word Sense Disambiguation has advanced rapidly for English and a handful of well-resourced modern languages, but it continues to assume the existence of a sense inventory and a word-to-sense mapping in the source language (Navigli, 2026). These assumptions break down for most historical and low-resource languages, whose dedicated WordNets are either incomplete or still under construction. We present Inspicio, an open-vocabulary retrieval pipeline that links tokens in context to synsets of the Open English WordNet (McCrae et al., 2020) without requiring any source-language inventory or mapping. For each occurrence, an instruction-tuned LLM produces two English translations of the surrounding sentence, a small set of candidate dictionary-style definitions, and a few candidate English lemmas. These outputs drive a hybrid retrieval step that combines dense definition-synset similarity, sparse lemma matching, and Maximal Marginal Relevance 
    
[^163]: 有害内容并不足够：延续式框架调节上下文中的涌现失调

    Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment

    [https://arxiv.org/abs/2608.08212](https://arxiv.org/abs/2608.08212)

    本文首次将有害内容与“延续助手行为”的呈现框架解耦，证明有害内容只是诱发上下文涌现失调的必要而非充分条件，演示式延续框架可使其提高30–32个百分点，且不同模型对信息来源（助手历史与工具输出）的敏感性存在显著差异。

    

    上下文学习（ICL）可以诱发涌现失调（EM），即少量狭窄的错误对齐示例会改变模型对无关问题的回答。然而，现有的提示词将有害文本的暴露与“延续助手行为”的邀请混为一谈。我们在保持有害答案内容不变的前提下，改变其呈现方式：作为演示、证据、助手对话历史或工具输出。在十个独立采样的上下文中，演示式框架使一个易受影响的 Gemini 模型的广泛涌现失调提高了 30–32 个百分点；该差距在领域排除、语义聚类、未见问题以及四种提示模板下依然存在。格式与长度匹配的对照实验表明，有害内容是必要的，但并不充分。“角色×延续”的双因素实验进一步揭示了依赖于模型的信息来源效应：Gemini 既遵循助手历史也遵循工具历史，而 Grok 在很大程度上抵抗工具式呈现的延续框架。其他若干前沿模型与开源权重模型……

    arXiv:2608.08212v2 Announce Type: replace  Abstract: In-context learning (ICL) can induce emergent misalignment (EM), where narrow misaligned examples alter answers to unrelated questions. Existing prompts, however, conflate harmful-text exposure with an invitation to continue assistant behavior. We hold harmful answers fixed while varying their delivery as demonstrations, evidence, assistant history, or tool output. Across ten independently sampled contexts, demonstration framing raises broad EM by $30$--$32$ percentage points on a susceptible Gemini model; the gap survives domain exclusion, semantic clustering, unseen questions, and four prompt templates. Format and length-matched controls show that harmful content is necessary but insufficient. A role times continuation factorial further reveals model-dependent provenance effects: Gemini follows both assistant and tool histories, whereas Grok largely resists tool-framed continuation. Several other frontier and open-weight models sho
    
[^164]: “我的名字众多”：通过稀疏自编码器解析助手及其人格的结构

    "Many Are My Names": The Anatomy of the Assistant and Its Personas via Sparse Autoencoders

    [https://arxiv.org/abs/2608.07852](https://arxiv.org/abs/2608.07852)

    本文通过稀疏自编码器揭示，语言模型中的角色扮演人格并非独立于助手，而是保留助手特征核心并逐层分化，而故事角色则完全缺乏该核心。

    

    摘要：arXiv:2608.07852v2 公告类型：替换 摘要：语言模型如何在内部表示说话者——是助手、指定的角色扮演人格，还是叙述的故事角色——这一问题仍未得到充分探索。我们使用一个包含用户表达情感文本及对应模型响应的数据集来研究说话者表示。我们将三种生成设置（助手、角色扮演和故事）分解为在轮次边界和代词标记位置提取的稀疏自编码器特征，并通过过滤流水线针对不同深度进行筛选。我们通过每个保留特征的引导效应和激活分布来表征其特性。我们的主要发现是，助手和角色扮演人格并非独立的替代选项：人格保留了与助手相关的特征核心，同时在各层中逐渐与其分化，从操作机制开始，进而涉及行为和风格特征。与此同时，生成的故事角色缺乏与助手相关的特征核心。

    arXiv:2608.07852v2 Announce Type: replace  Abstract: How a language model internally represents who is speaking, the Assistant, an assigned roleplay persona, or a narrated story character, remains underexplored. We study speaker representations using a dataset of user-expressed emotional text and corresponding model responses. We decompose three generation settings (Assistant, Roleplay, and Story) into sparse autoencoder features extracted at turn-boundary and pronoun-token positions and selected through a filtering pipeline for different depths. We characterize each surviving feature through its steering effects and activation distribution. Our main finding is that the Assistant and roleplay personas are not independent alternatives: personas retain the Assistant-associated feature core while progressively differentiating from it across layers, starting from operational machinery towards behavioral and stylistic features. Meanwhile, generated story characters lack the Assistant-associ
    
[^165]: FutureBridge：协同解码中超越局部偏好的令牌选择

    FutureBridge: Token Selection Beyond Local Preference in Collaborative Decoding

    [https://arxiv.org/abs/2608.06819](https://arxiv.org/abs/2608.06819)

    FutureBridge突破以往依赖LLM局部偏好的局限，通过评估候选令牌对SLM后续推理的支持程度来训练一个轻量级令牌重排序器，使推理时仅需LLM扩展候选池、无需生成未来后缀即可选出更利于SLM延续推理的令牌。

    

    令牌级协作使得大型语言模型（LLM）能够在二者预测分歧时协助小型语言模型（SLM）。现有方法要么使用LLM生成的干预令牌，要么依据LLM的下一令牌概率对候选进行排序。这两种方式都依赖于LLM的局部偏好，即便LLM所选出的令牌对SLM而言可能难以在其基础上继续推理。我们提出了FutureBridge，它根据候选令牌对SLM后续推理的支持程度来对LLM-SLM联合令牌候选进行排序。在训练阶段，经过答案验证的LLM轨迹提供一个固定的共享未来，冻结的SLM在这一共同上下文下对每个候选进行评估，由此产生的反事实分数用于监督一个轻量级令牌重排序器，该重排序器仅观察当前状态和候选令牌。在推理阶段，FutureBridge仅利用LLM扩展候选池，并从中选择一个令牌，无需生成或附加任何未来后缀。

    arXiv:2608.06819v2 Announce Type: replace-cross  Abstract: Token-level collaboration allows a large language model (LLM) to assist a small language model (SLM) when their predictions diverge. Existing methods either use LLM-generated intervention tokens or rank candidates with the LLM's next-token probabilities. Both rely on the LLM's local preference, even though an LLM-selected token may be difficult for the SLM to build on. We present FutureBridge, which ranks joint LLM-SLM token candidates according to how well they support the SLM's subsequent reasoning. During training, an answer-verified LLM trajectory supplies a fixed shared future, and a frozen SLM evaluates every candidate under this common context. The resulting counterfactual scores supervise a lightweight token reranker that observes only the current state and candidate token. At inference, FutureBridge uses the LLM only to expand the candidate pool and selects one token without generating or appending a future suffix. The
    
[^166]: 个性化幻象：大语言模型如何捏造用户画像，以及为何自我监控会产生误导

    The Personalization Mirage: How LLMs Fabricate User Profiles, and Why Self-Monitoring Misleads

    [https://arxiv.org/abs/2608.04570](https://arxiv.org/abs/2608.04570)

    该论文提出PMOI Bench基准，首次系统量化了个性化大语言模型的“过度推断”现象——模型平均41.6%的用户画像陈述缺乏证据支持，且模型自我报告的过度推断程度与外部评估呈负相关，证明自我监控机制会产生误导。

    

    个性化大语言模型利用记忆来定制其回复，但它们生成的用户属性可能超出已有证据的范围。我们将这种行为作为过度推断进行研究，并引入了PMOI Bench（个性化记忆过度推断基准）。该基准结合了150个人物设定、六项个性化任务和一个四分类的证据支持分类体系。在对来自七个模型家族的12个模型共143,616条判定陈述的评估中，每个模型对其35%-49%的陈述进行了过度推断（平均41.6%）。在400条陈述上，主要判定者与三名人类标注者的多数意见一致，在四分类体系上Cohen's kappa系数为0.87，在二元过度推断判定上为0.90。在所测试的模型中，自我报告的过度推断与外部判定的过度推断呈负相关（rho=-0.60，探索性结果）；在引入第二判定者后该关联减弱。然而，在同一模型内部，自我审计有助于按过度推断程度对回复进行排序（AUROC为0.58-0.83）。在一个受控子集中，将任务相关证据从三条扩展到八条……（摘要原文在此处截断）

    arXiv:2608.04570v2 Announce Type: replace  Abstract: Personalized LLMs use memory to tailor their responses, but the user attributes they generate may go beyond the evidence. We study this behavior as over-inference (OI) and introduce PMOI Bench (Personalization Memory Over-Inference Benchmark). It combines 150 personas, six personalization tasks, and a four-way evidence-support taxonomy. Across 143,616 judged claims from 12 models in seven families, every model over-infers 35%-49% of its claims (41.6% on average). On 400 claims, the primary judge agrees with the majority of three human annotators at Cohen's kappa=0.87 for the four-way taxonomy and 0.90 for binary OI. Self-reported OI is negatively correlated with externally judged OI across the tested models (rho=-0.60, exploratory); the association weakens with a second judge. Within a model, however, self-audit helps rank responses by OI (AUROC 0.58-0.83). In a controlled subset, expanding task-relevant evidence from three to eight 
    
[^167]: 乌尔都语文本转语音系统在四种语音领域中的领域特定评估

    Domain-Specific Evaluation of Urdu Text-to-Speech Systems across Four Speech Domains

    [https://arxiv.org/abs/2608.02235](https://arxiv.org/abs/2608.02235)

    本文对四个公开可用的乌尔都语TTS系统在正式、会话、文学和情感四种语音领域进行了多指标领域特定评估，发现商业系统整体可懂度最佳，且各系统质量随文本领域不同而显著变化。

    

    乌尔都语神经文本转语音（TTS）技术的最新进展使得多个系统可供使用，涵盖从开放研究模型到商业云服务。然而，已发表的乌尔都语TTS评估仅报告每个系统的单一总体得分，并未考察语音质量如何随所朗读文本类型的变化而变化。本文提出了一项领域特定、多指标的评估，在四种语音领域（正式、会话、文学/讲故事和情感）上对四个公开可用的系统（MMS-TTS、Indic Parler-TTS、微软Edge TTS和Google Gemini TTS）进行评估。每个系统合成相同的240个乌尔都语句子，将所得的960条合成语音与相同句子的自然录音进行比较，比较指标包括基于ASR的可懂度、自动MOS预测、说话人嵌入相似度、梅尔倒谱失真和F0误差，并辅以由乌尔都语母语听者参与的听力测试。商业系统的可懂度最高……

    arXiv:2608.02235v2 Announce Type: replace  Abstract: Recent advances in neural text-to-speech (TTS) have made several systems available for Urdu, ranging from open research models to commercial cloud services. Published evaluations of Urdu TTS, however, report one overall score per system and do not examine how quality changes with the kind of text being spoken. A domain-specific, multi-metric evaluation of four publicly available systems (MMS-TTS, Indic Parler-TTS, Microsoft Edge TTS and Google Gemini TTS) is presented across four speech domains: Formal, Conversational, Literary/Storytelling and Emotional. Every system synthesises the same 240 Urdu sentences, and the resulting 960 utterances are compared with natural recordings of the same sentences using ASR-based intelligibility, automatic MOS prediction, speaker-embedding similarity, mel-cepstral distortion and F0 error, complemented by a listening test with native Urdu listeners. The commercial systems were the most intelligible o
    
[^168]: 面向可塑性保持的KL正则化：大语言模型强化学习中的能力保持

    Toward Plasticity-Preserving KL Regularization for Capability Retention in LLM Reinforcement Learning

    [https://arxiv.org/abs/2608.01743](https://arxiv.org/abs/2608.01743)

    提出了正确性条件KL正则化（CoKL），将能力保持约束从完整输出分布缩小到以正确性为条件的响应分布，从而在保留基座模型已有能力的同时最小化对学习新任务的干扰。

    

    强化学习（RL）已成为大语言模型（LLM）后训练的核心范式，但针对新目标的优化可能会降低基座模型中已有的能力。KL正则化被广泛用于通过约束策略向参考模型漂移来缓解这种遗忘。然而，标准的全策略KL正则化会约束整个响应分布，可能不必要地限制探索和目标任务的学习。这引出了一个自然的问题：能否用更精确的约束来保留现有能力，同时最小化对学习新任务的干扰？为此，我们提出了正确性条件KL正则化，这是一个条件正则化框架，将能力保持约束从完整的输出分布缩小到以正确性为条件的响应分布。我们使用前向KL散度对CoKL进行了实例化，并推导出实用的……

    arXiv:2608.01743v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has become a central paradigm for large language model (LLM) post-training, but optimization toward new objectives can degrade capabilities already present in the base model. KL regularization is widely used to mitigate such forgetting by constraining policy drift toward a reference model. However, standard full-policy KL regularization constrains the entire response distribution and may unnecessarily restrict exploration and target-task learning. This raises a natural question: can a more precise constraint preserve existing capabilities while minimizing interference with learning new tasks? To this end, we propose Correctness-Conditioned KL Regularization (CoKL), a conditional regularization framework that narrows the preservation constraint from the full output distribution to correctness-conditioned response distributions. We instantiate CoKL with forward KL divergence and derive a practical fini
    
[^169]: 不是维度，而是范数：语言模型无梯度权重扰动中真正重要的因素

    Not the Dimension, the Norm: What Matters in Gradient-Free Weight Perturbation of Language Models

    [https://arxiv.org/abs/2608.01624](https://arxiv.org/abs/2608.01624)

    该研究发现，在语言模型的无梯度权重扰动适配中，扰动的范数才是关键因素，而非搜索维度，仅扰动12到16个标量的冻结框架即可取得接近全权重搜索的效果。

    

    将语言模型适配到某项任务不再需要训练其所有权重，一系列参数高效方法已将可训练参数数量从数十亿降至寥寥几个标量。然而，通过采样随机权重扰动并保留得分较高者的无梯度适配方法并未跟随这一趋势，仍然对权重张量的每一个元素进行扰动。目前尚不清楚全权重搜索是否必要，也不清楚扰动的哪种性质使其有效，因为现有方法同时改变了搜索空间、扰动尺度和聚合方式。我们在固定的评分与投票流程中每次只干预一个因素，分别改变搜索维度、承载扰动的子空间以及扰动的范数。结果表明，仅扰动一个由12到16个标量组成的冻结框架，在49个模型-基准组合中平均仅落后全权重搜索1.5个准确率点，其中34个组合中落后于全权重搜索。在测试的……

    arXiv:2608.01624v2 Announce Type: replace  Abstract: Adapting a language model to a task no longer requires training all of its weights, and a line of parameter-efficient methods has driven the trainable count from billions down to a handful of scalars. Gradient-free adaptation that samples random weight perturbations and keeps the ones that score well has not followed that trajectory and still perturbs every entry of the weight tensor. It is unclear whether full-weight search is necessary, or which property of a perturbation makes it work, because existing methods vary the search space, the perturbation scale, and the aggregation together. We intervene on one factor at a time inside a fixed scoring and voting pipeline, varying the search dimension, the subspace that carries the perturbation, and its norm. Perturbing a frozen frame of 12 to 16 scalars stays 1.5 accuracy points behind full-weight search on average across 49 model-benchmark cells, trailing it in 34 of them. Within the te
    
[^170]: 先召回再排序：相似性引导的Top-K复用实现高效长上下文注意力

    Recall Before You Rank: Similarity-Guided Top-$K$ Reuse for Efficient Long-Context Attention

    [https://arxiv.org/abs/2607.27692](https://arxiv.org/abs/2607.27692)

    ReTopK是一种无需训练的方法，通过复用历史相似查询的Top-K支持集来加速长上下文动态稀疏注意力，消除选择器随上下文长度的线性开销，同时保留大部分精确Top-K的注意力质量。

    

    Top-K稀疏注意力通过仅关注一小部分键值（KV）条目来降低Softmax和数值聚合的成本。然而，识别这一子集仍然需要将当前查询与完整的KV缓存进行评分，并执行全局Top-K选择，这使得选择器的成本与上下文长度呈线性关系，限制了稀疏注意力在长上下文解码中的实际效率。本文提出ReTopK，一种无需训练的方法，通过复用历史检索决策来加速动态Top-K注意力。ReTopK基于如下观察：相似的查询往往关注相互重叠的支持集，而部分重叠的支持集仍能保留大部分精确Top-K的注意力质量。对于每个注意力头，ReTopK维护一个有界的历史查询-支持对缓存，为每个新查询检索最相似的缓存查询，并将其存储的支持集与最近的窗口进行联合。

    arXiv:2607.27692v2 Announce Type: replace  Abstract: Top-$K$ sparse attention reduces the cost of Softmax and value aggregation by attending to only a small subset of key--value (KV) entries. However, identifying this subset still requires scoring the current query against the full KV cache and performing global Top-$K$ selection, leaving selector cost linear in context length and limiting the practical efficiency of sparse attention for long-context decoding. In this paper, we introduce ReTopK, a training-free method that accelerates dynamic Top-$K$ attention by reusing historical retrieval decisions. ReTopK builds on the observation that similar queries often attend to overlapping supports and that partially overlapping supports can still preserve most of the Exact Top-$K$ attention mass. For each attention head, it maintains a bounded cache of historical query--support pairs, retrieves the most similar cached queries for each new query, unions their stored supports with a recent win
    
[^171]: 基于受限API访问的大语言模型架构属性黑盒推断

    Black-Box Inference of LLM Architectural Properties with Restrictive API Access

    [https://arxiv.org/abs/2607.01313](https://arxiv.org/abs/2607.01313)

    本文提出NightVision攻击方法，证明即使商业API仅提供每个token的单个对数概率且禁止logit偏置，攻击者仍可推断出LLM的隐藏维度、深度和参数数量等关键架构信息。

    

    在实践中，大多数商业LLM提供商不会公开其底层模型架构的细节。然而，先前的研究表明，在仅拥有有限API访问权限的情况下（即top-k对数概率和/或logit偏置函数），仍可恢复LLM的某些架构细节，例如前馈网络的隐藏维度。也许正是为了应对这些研究成果，大多数商业LLM提供商已将其API限制为仅公开每个解码token的单个对数概率，并且不再允许用户对logits进行偏置操作。我们证明，即使在当前这种受限的API条件下，多个架构参数仍然可以被恢复。我们提出了NightVision，一种利用受限黑盒API访问来估计LLM隐藏维度、深度和参数数量的攻击方法。在算法上，NightVision依赖于一种新颖的共同集合提示技术，其中多个提示可以暴露……（原文摘要在此处截断）

    arXiv:2607.01313v2 Announce Type: replace-cross  Abstract: In practice, most commercial LLM providers do not publicly release details of underlying LLM architectures. However, prior work has shown that given limited API access to an LLM (namely, top-k log-probabilities and/or a logit bias function), one can recover certain architectural details of an LLM, such as the hidden dimension of the feed-forward network. Perhaps in response to these results, most commercial LLM providers have restricted their APIs to expose only the single log-probability for each decoded token, and they no longer give users the ability to bias logits. We show that even under current restrictive APIs, several architectural parameters are still recoverable. We present NightVision, an attack that uses restrictive black-box API access to estimate the hidden dimension, depth, and parameter count of an LLM. Algorithmically, NightVision relies on a novel common set prompting technique in which multiple prompts expose
    
[^172]: BenchEvolver：基于解法中心的演化合成前沿基准任务

    BenchEvolver: Frontier Task Synthesis via Solution-Centric Evolution

    [https://arxiv.org/abs/2606.01286](https://arxiv.org/abs/2606.01286)

    提出了以解法为中心的演化框架 BenchEvolver，通过演化参考解法自动将现有编程题目转化为更难、可验证的新基准任务，从而解决前沿大模型导致的基准饱和问题。

    

    arXiv:2606.01286v2 公告类型： replace-cross 摘要：前沿大语言模型的快速进展导致了基准测试的普遍饱和，使得现有数据集难以区分模型能力或提供有效的训练信号。例如，在 LiveCodeBench 上，前沿模型在简单题目上的 Pass@1 准确率超过 99%，在各难度级别上的平均准确率超过 90%。我们提出了 BenchEvolver，一个以解法为中心的演化框架，能够自动将现有编程问题转化为难度显著更高的变体。通过演化参考解法并将任务生成建立在可执行的语义之上，BenchEvolver 实现了多样化、高难度且可验证任务的可扩展构建。将该方法应用于 LiveCodeBench 和 SciCode 后，BenchEvolver 在保持任务有效性和参考解正确性的同时，生成了难度显著更高的任务。我们进一步构建了 LiveCodeBench-Plus 数据集。

    arXiv:2606.01286v2 Announce Type: replace-cross  Abstract: The rapid progress of frontier large language models has led to widespread benchmark saturation, limiting the ability of existing datasets to differentiate model capabilities or provide useful training signal. For instance, on LiveCodeBench, frontier models achieve over \(99\%\) Pass@1 on easy splits and exceed \(90\%\) on average across difficulty levels~\citep{jain2024livecodebench,gpt55,deepseekai2026deepseekv4}. We introduce BenchEvolver, a solution-centric evolutionary framework that automatically transforms existing coding problems into substantially harder variants. By evolving reference solutions and grounding task generation in executable semantics, BenchEvolver enables scalable construction of diverse, challenging, and verifiable tasks. Applied to LiveCodeBench and SciCode, BenchEvolver produces substantially harder tasks while preserving validity and reference correctness. We further curate \textsc{LiveCodeBench-Plus
    
[^173]: CITA：通过隐式增强与混淆改写构建的中文隐式毒性攻击基准

    CITA: A Chinese Implicit Toxicity Attack Benchmark via Implicit Enhancement and Obfuscation Rewriting

    [https://arxiv.org/abs/2605.22258](https://arxiv.org/abs/2605.22258)

    本文提出中文隐式毒性攻击基准CITA，通过有害意图学习、隐式毒性增强和混淆变体改写三种数据构建方法生成兼具语义隐含与表面混淆的毒性样本，在七个检测器上取得69.48%的平均攻击成功率，为中文毒性评估提供了更具挑战性的基准。

    

    大型语言模型（LLM）需要超越显式措辞的稳健毒性评估。这一挑战在中文领域仍待深入探索，因为中文中的毒性意图可能将语义间接性与表面混淆相结合。我们提出了中文隐式毒性攻击（CITA）基准，这是一个通过三种受控数据构建程序构建的合成攻击数据集：(i) 有害意图学习，(ii) 隐式毒性增强，以及 (iii) 混淆变体改写。这些程序生成了具有挑战性的毒性样本，涵盖语义隐含性和多样化的中文特有表面变体。在七个商业、闭源和开源检测器上，CITA 在独立验证的有毒样本上实现了平均 69.48% 的攻击成功率（ASR），提供了比现有中文毒性基准更具挑战性的评估集。人工评估证实，生成的样本保留了危害性。

    arXiv:2605.22258v2 Announce Type: replace  Abstract: Large language models (LLMs) require robust toxicity evaluation beyond explicit wording. This challenge remains underexplored in Chinese, where toxic intent can combine semantic indirectness with surface obfuscation. We introduce the Chinese Implicit Toxicity Attack (CITA) benchmark, a synthetic attack dataset constructed through three controlled data construction procedures: (i) Harmful Intent Learning, (ii) Implicit Toxicity Enhancement, and (iii) Obfuscation Variant Rewriting. These procedures generate challenging toxic samples that cover semantic implicitness and diverse Chinese-specific surface variants. Across seven commercial, closed-source, and open-source detectors, CITA achieves an average attack success rate (ASR) of 69.48% on independently verified toxic samples, providing a more challenging evaluation set than existing Chinese toxicity benchmarks. Human evaluation confirms that the generated samples preserve harmfulness 
    
[^174]: CR4T：基于重写的青少年大语言模型安全防护机制

    CR4T: Rewrite-Based Guardrails for Adolescent LLM Safety

    [https://arxiv.org/abs/2605.21609](https://arxiv.org/abs/2605.21609)

    提出了CR4T——一个与模型无关的生成后批判-重写框架，通过发展心理学导向的领域条件化重构，在保持对话连续性的前提下将青少年场景下LLM问题响应比例从21.33%降至11.55%，超越了单纯拒绝式的安全审核。

    

    大语言模型（LLM）日益成为青少年获取信息、寻求建议以及进行情感敏感交互的中介。然而，现有的安全机制往往侧重于有害内容的抑制和以拒绝为导向的审核，对于契合青少年发展需求的建设性引导支持有限。我们将面向青少年的大语言模型安全防护界定为一个选择性响应干预问题，需要在风险缓解、适当的安全边界与对话连续性之间取得平衡。我们提出了面向青少年的批判与修订框架（CR4T），这是一个与具体模型无关的生成后处理框架，它将响应层面的干预触发与基于青少年发展心理学的、领域条件化的重构相结合。在四个指令微调的大语言模型和2,372个模型-提示实例上，有针对性的CR4T将检测器定义的问题响应比例从21.33%降至11.55%，成功挽回了506个最初被标记输出中的232个（45.8%）。

    arXiv:2605.21609v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) increasingly mediate information seeking, advice, and emotionally sensitive interactions for adolescents. Yet existing safety mechanisms often emphasize harmful-content suppression and refusal-oriented moderation, offering limited support for constructive guidance tailored to adolescent developmental needs. We frame adolescent-facing LLM safeguarding as a selective response intervention problem that balances risk mitigation, appropriate safety boundaries, and conversational continuity. We propose Critique-and-Revise-for-Teenagers (CR4T), a model-agnostic post-generation framework that combines response-level intervention triggering with developmentally informed, domain-conditioned reconstruction. Across four instruction-tuned LLMs and 2,372 model-prompt instances, targeted CR4T reduced detector-defined problematic responses from 21.33% to 11.55%, recovering 232 of 506 initially flagged outputs (45.8
    
[^175]: 在慢速fMRI上微调语言编码模型可提升对快速ECoG的预测

    Fine-tuning language encoding models on slow fMRI improves prediction for fast ECoG

    [https://arxiv.org/abs/2605.19224](https://arxiv.org/abs/2605.19224)

    通过在时间分辨率较差的非侵入性fMRI数据上微调语言表征，可以显著提升针对高时间分辨率ECoG脑信号的编码模型预测性能，且这种改善可泛化到fMRI无法直接测量的频段。

    

    神经科学家最近转向颅内脑记录方法（如皮层脑电图ECoG）开展人类实验，因为它们能提供精细的空间和时间分辨率。然而，在这些数据上训练的模型从根本上受到能够接受植入记录所需设备的患者群体的限制。我们提出使用非侵入性的fMRI来弥合训练数据的缺口。利用在fMRI上微调得到的口语语言表征，我们构建了ECoG的编码模型。尽管fMRI的时间分辨率要差两个数量级，这些表征仍然在ECoG上表现出更优的预测性能。预测性能的改善甚至出现在远超出fMRI所能直接测量的频段上。接下来，为了测试该方法的泛化能力，我们在时间上降采样2倍的fMRI响应上微调模型。尽管分辨率有所损失，这些模型仍然能够……

    arXiv:2605.19224v2 Announce Type: replace  Abstract: Neuroscientists have recently turned to intracranial brain recording methods, like electrocorticography (ECoG), for human experiments because of the fine spatial and temporal resolution that they afford. Models trained on this data, however, are fundamentally restricted by the patient populations that can receive the implants necessary for recording. We propose using non-invasive fMRI to bridge the gap in training data. Using spoken language representations fine-tuned on fMRI, we build encoding models of ECoG. These representations showed improved prediction performance in ECoG, even though the temporal resolution of fMRI is two orders of magnitude worse. Prediction improved in frequency bands well beyond what is directly measured in fMRI. Next, to test the procedure's generalization ability, we fine-tuned models on fMRI responses that were temporally downsampled by a factor of 2. Despite the loss in resolution, these models were abl
    
[^176]: HintMR：激发小语言模型更强数学推理能力的方法

    HintMR: Eliciting Stronger Mathematical Reasoning in Small Language Models

    [https://arxiv.org/abs/2604.12229](https://arxiv.org/abs/2604.12229)

    该论文提出了提示辅助推理框架HintMR，通过在每个推理步骤提供上下文感知的局部提示（而非完整答案）来引导小语言模型进行数学推理，并进一步提出基于token级香农熵不确定性估计的自适应版本AdaHintMR，按需调用提示以提升效率。

    

    小语言模型（SLM）在处理复杂数学推理时常常表现不佳，早期出现的错误可能在漫长的推理过程中不断累积放大。我们提出了HintMR，这是一种提示辅助推理框架，通过在多步骤问题求解过程中提供局部化指导，来激发小语言模型更强的推理能力。在每个推理步骤中，由一个独立的语言模型根据问题本身和求解器已累积的推理历史，生成上下文感知的提示。这些提示并不直接揭示完整答案，而是帮助小语言模型在自主构建解决方案的过程中保持在有效的推理轨迹上。我们进一步提出了自适应HintMR（AdaHintMR），这是一种高效变体，只在可能需要额外指导时才选择性地调用提示生成器。AdaHintMR利用token级的香农熵来估计步骤级的不确定性，仅当不确定性超过预设阈值时才请求新的提示，从而使小语言模型能够……

    arXiv:2604.12229v2 Announce Type: replace  Abstract: Small language models (SLMs) often struggle with complex mathematical reasoning, where early errors can compound over long reasoning trajectories. We introduce HintMR, a hint-assisted reasoning framework that elicits stronger reasoning in SLMs by providing localized guidance throughout multi-step problem solving. At each reasoning step, a separate language model generates a context-aware hint conditioned on the problem and the solver's accumulated reasoning history. Rather than revealing the full solution, these hints help the SLM stay on a productive reasoning trajectory while constructing its own solution. We further introduce Adaptive HintMR (AdaHintMR), an efficient variant that selectively invokes the hinter when additional guidance is likely to be useful. AdaHintMR estimates step-level uncertainty using token-level Shannon entropy and requests a new hint only when uncertainty exceeds a predefined threshold, allowing the SLM to 
    
[^177]: 潜在推理方法在弱监督与强监督下的表现如何？

    How Do Latent Reasoning Methods Perform Under Weak and Strong Supervision?

    [https://arxiv.org/abs/2602.22441](https://arxiv.org/abs/2602.22441)

    本文对潜在推理方法进行了全面分析，揭示了其普遍存在的捷径行为（即不依赖潜在推理也能获得高准确率），并检验了潜在推理支持潜在空间中类BFS式探索的假设。

    

    潜在推理（latent reasoning）最近被提出作为一种推理范式，它通过在潜在空间而非文本空间中生成步骤来执行多步推理。该范式通过在连续潜在空间中进行多步计算，使推理能够超越离散的语言标记。尽管已有大量研究致力于提升潜在推理的性能，但其内部机制仍未得到充分研究。在这项工作中，我们对潜在推理方法进行了全面分析，以更好地理解潜在表示在该过程中的作用和行为。我们在具有不同监督水平的潜在推理方法中发现了两个关键问题。首先，我们观察到普遍存在的捷径行为，即这些方法在不依赖潜在推理的情况下就能取得很高的准确率。其次，我们检验了潜在推理支持在潜在空间中进行类似广度优先搜索（BFS）式探索的假设，并且……

    arXiv:2602.22441v2 Announce Type: replace  Abstract: Latent reasoning has been recently proposed as a reasoning paradigm and performs multi-step reasoning through generating steps in the latent space instead of the textual space. This paradigm enables reasoning beyond discrete language tokens by performing multi-step computation in continuous latent spaces. Although there have been numerous studies focusing on improving the performance of latent reasoning, its internal mechanisms remain not fully investigated. In this work, we conduct a comprehensive analysis of latent reasoning methods to better understand the role and behavior of latent representation in the process. We identify two key issues across latent reasoning methods with different levels of supervision. First, we observe pervasive shortcut behavior, where they achieve high accuracy without relying on latent reasoning. Second, we examine the hypothesis that latent reasoning supports BFS-like exploration in latent space, and f
    
[^178]: 超越相对难度：面向高效自适应自一致性的绝对难度估计

    Beyond Relative Difficulty: Absolute Difficulty Estimation for Efficient Adaptive Self-Consistency

    [https://arxiv.org/abs/2602.09438](https://arxiv.org/abs/2602.09438)

    ACTSC通过识别难度特异性神经元并在单次前向传播中用轻量级探针基于内部激活估计与批次无关的绝对难度，无需额外token生成即可实现高效的自适应自一致性采样。

    

    自一致性通过采样多条推理路径并以多数投票选出最终答案，来提升大语言模型的推理性能，但其推理成本会随采样路径数量的增加而线性增长。近期的难度自适应方法通过根据查询难度分配采样预算来降低这一成本，但它们依赖基于预采样的批次内相对排序，从而产生额外的token开销，且难度估计会因批次组成的不同而不一致。为解决这些局限，我们提出了激活信息引导的难度感知自一致性（ACTSC），它在单次前向传播中从内部激活估计每个查询的绝对难度（定义为与批次无关的简单/困难分类），且无需任何额外的token生成。ACTSC识别难度特异性神经元，并在其激活上训练一个轻量级探针，将简单查询路由到单条（推理路径）……（原文摘要至此截断）

    arXiv:2602.09438v2 Announce Type: replace  Abstract: Self-Consistency (SC) improves LLM reasoning performance by sampling multiple reasoning paths and selecting the final answer via majority voting, but its inference cost grows linearly with the number of sampled paths. Recent difficulty-adaptive methods reduce this cost by allocating the sampling budget based on query difficulty, but rely on batch-wise relative ranking through pre-sampling, incurring additional token costs and producing inconsistent difficulty estimates depending on batch composition. To address these limitations, we propose Activation-Informed Difficulty-Aware Self-Consistency (ACTSC), which estimates the absolute difficulty of each query, defined as a batch-independent Easy/Hard classification, from internal activations during a single forward pass without any additional token generation. ACTSC identifies difficulty-specific neurons and trains a lightweight probe on their activations to route Easy queries to single 
    
[^179]: 基于大语言模型的嵌入：注意力值比隐藏状态更好地编码句子语义

    LLM-based Embeddings: Attention Values Encode Sentence Semantics Better Than Hidden States

    [https://arxiv.org/abs/2602.01572](https://arxiv.org/abs/2602.01572)

    本文发现LLM中的注意力值向量比隐藏状态更能捕捉句子级语义，并提出了一种无需训练的值聚合方法，通过对多层词元值进行池化，其句子嵌入性能超越了现有基于LLM的方法，甚至可以匹敌基于集成的方法。

    

    句子表示是许多自然语言处理（NLP）应用的基础。虽然近期的许多方法利用大语言模型（LLM）来获取句子表示，但大多数方法依赖于最后一层的隐藏状态，而这些隐藏状态是为下一个词元预测而优化的，因此往往无法捕捉全局的句子级语义。本文引入了一个全新的视角，证明注意力值向量比隐藏状态能更有效地捕捉句子语义。我们提出了值聚合，这是一种简单的方法，可以对跨多个层和多个词元索引位置的词元值进行池化。在无需训练的设置下，VA优于其他基于LLM的嵌入方法，甚至能够匹配或超越基于集成方法的MetaEOL。此外，我们证明了当与合适的提示词配合使用时，层注意力输出可以被解释为对齐的加权值向量。具体而言，最后一个词元的注意力分数……

    arXiv:2602.01572v3 Announce Type: replace  Abstract: Sentence representations are foundational to many Natural Language Processing (NLP) applications. While recent methods leverage Large Language Models (LLMs) to derive sentence representations, most rely on final-layer hidden states, which are optimized for next-token prediction and thus often fail to capture global, sentence-level semantics. This paper introduces a novel perspective, demonstrating that attention value vectors capture sentence semantics more effectively than hidden states. We propose Value Aggregation (VA), a simple method that pools token values across multiple layers and token indices. In a training-free setting, VA outperforms other LLM-based embeddings, even matches or surpasses the ensemble-based MetaEOL. Furthermore, we demonstrate that when paired with suitable prompts, the layer attention outputs can be interpreted as aligned weighted value vectors. Specifically, the attention scores of the last token function
    
[^180]: 修订NIST针对提示注入与越狱攻击防御的分类法：一项系统性综述

    Revising the NIST Taxonomy of Defenses Against Prompt Injection and Jailbreaking: A Systematic Review

    [https://arxiv.org/abs/2601.22240](https://arxiv.org/abs/2601.22240)

    该论文对86项提示注入缓解策略研究进行了系统性文献综述，并在NIST对抗性机器学习报告的分类法基础上进行扩展与修订，纳入了此前未被记录的防御研究。

    

    虽然生成式人工智能和大语言模型（LLM）正在快速发展，但其广泛应用引发了越狱攻击和提示注入攻击等重大安全风险。此类威胁依赖恶意构造的输入来利用大语言模型，可能导致数据泄露、未经授权的操作、不当输出及其他不良后果。随着提示注入攻击及其防御对策不断演变，对现有防御措施的系统性理解变得日益重要。为此，本工作对86项关于提示注入缓解策略的研究进行了系统性文献综述。基于NIST关于对抗性机器学习的报告，本工作从多个方面为该领域做出贡献：首先，我们识别出了NIST报告以及先前学术综述和调查中未收录的研究；其次，我们通过添加和重新组织类别来扩展和修订NIST分类法……

    arXiv:2601.22240v2 Announce Type: replace-cross  Abstract: While generative artificial intelligence and large language models (LLMs) are advancing rapidly, their widespread adoption raises significant security risks like jailbreaking and prompt injection attacks. By relying on maliciously crafted inputs, such threats can exploit LLMs, leading to data leaks, unauthorized actions, inappropriate outputs, and other undesired effects. As prompt injection attacks and their countermeasures continuously evolve, a structured understanding of existing defenses becomes increasingly important. To address that, this work presents a systematic literature review of 86 studies on prompt injection mitigation strategies. Building upon NIST's report on adversarial machine learning, this work contributes to the field in several ways. First, we identify studies beyond those documented in NIST's report and prior academic reviews and surveys. Second, we extend and revise the NIST taxonomy by adding and reorg
    
[^181]: WebOperator：面向Web环境自主智能体的动作感知树搜索

    WebOperator: Action-Aware Tree Search for Autonomous Agents in Web Environment

    [https://arxiv.org/abs/2512.12692](https://arxiv.org/abs/2512.12692)

    该论文提出WebOperator，一个面向Web环境的动作感知树搜索框架，通过经验证的回溯与策略性探索机制，解决了网页部分可观察性和动作不可逆性这两大挑战，使基于LLM的智能体能够系统性地纠正错误并探索替代路径。

    

    基于大语言模型（LLM）的智能体通常以贪婪的、逐步的方式运行，仅根据当前观察选择动作，而不考虑长期后果或替代路径。这种缺乏前瞻性的问题在Web环境中尤为突出，因为Web环境只能部分观察——仅限于浏览器可见的内容（如DOM和UI元素）——在这种情况下，一次错误的操作往往需要复杂且脆弱的导航才能撤销。在没有明确回溯机制的情况下，智能体难以纠正错误或系统地探索替代路径。树搜索方法为这种结构化探索提供了一个有原则的框架，但将其应用于Web环境会带来两个挑战：重放动作序列可能无法重建相同的页面，且某些动作可能会不可逆地改变网站。为了解决这些挑战，我们提出了WebOperator，一个支持经验证的回溯和策略性探索的树搜索框架。

    arXiv:2512.12692v2 Announce Type: replace  Abstract: LLM-based agents often operate in a greedy, step-by-step manner, selecting actions solely based on the current observation without considering long-term consequences or alternative paths. This lack of foresight is particularly problematic in web environments, which are only partially observable-limited to browser-visible content (e.g., DOM and UI elements)-where a single misstep often requires complex and brittle navigation to undo. Without an explicit backtracking mechanism, agents struggle to correct errors or systematically explore alternative paths. Tree-search methods provide a principled framework for such structured exploration, but applying them to the web introduces two challenges: replaying an action sequence may not reconstruct the same page, and some actions may irreversibly change the website. To address these challenges, we introduce WebOperator, a tree-search framework that enables validated backtracking and strategic 
    
[^182]: PORTool：面向多工具集成推理的基于奖励树的重要性感知策略优化

    PORTool: Importance-Aware Policy Optimization with Rewarded Tree for Multi-Tool-Integrated Reasoning

    [https://arxiv.org/abs/2510.26020](https://arxiv.org/abs/2510.26020)

    PORTool通过构建轨迹在分叉前共享前缀的带奖励采样树，并利用以正确性为主导的信号在步骤级别估计重要性，从而在结果级监督下解决信用分配模糊问题，强化大语言模型智能体的多工具集成推理能力。

    

    多工具集成推理使基于大语言模型（LLM）的工具使用智能体能够通过将自然语言推理与外部工具调用交织进行来解决复杂任务。然而，仅使用结果奖励来训练此类智能体存在信用分配模糊的问题，使得难以明确哪些中间步骤（或工具使用决策）导致了成功或失败。本文提出了PORTool，这是一种重要性感知的策略优化算法，它在结果级监督下强化智能体的工具使用能力，同时在步骤级别进行奖励分配。具体而言，PORTool生成一个带奖励的轨迹采样树（rollout tree），其中各条轨迹在分叉前共享前缀，从而能够在相同上下文中直接比较不同的工具使用决策。随后，该算法通过一个以正确性为主导的信号（即该步骤的后代轨迹最终能否产生正确的最终答案）加上一个辅助项来估计每个步骤的重要性……

    arXiv:2510.26020v3 Announce Type: replace-cross  Abstract: Multi-tool-integrated reasoning enables LLM-empowered tool-use agents to solve complex tasks by interleaving natural-language reasoning with calls to external tools. However, training such agents using outcome-only rewards suffers from credit-assignment ambiguity, obscuring which intermediate steps (or tool-use decisions) lead to success or failure. In this paper, we propose PORTool, an importance-aware policy-optimization algorithm that reinforces agents' tool-use competence from outcome-level supervision while assigning reward at the step level. Specifically, PORTool generates a rewarded rollout tree in which trajectories share prefixes before branching, enabling direct comparisons among alternative tool-use decisions within the same context. It then estimates each step's importance by a correctness-dominant signal, i.e., whether descendants of that step can ultimately produce a correct final answer, plus an auxiliary term in
    
[^183]: Reinforce-Ada：非线性强化学习目标下的自适应采样框架

    Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives

    [https://arxiv.org/abs/2510.04996](https://arxiv.org/abs/2510.04996)

    该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。

    

    针对大型语言模型推理的强化学习常常受到信号坍塌问题的困扰：在均匀的小组采样方式下，困难提示往往会产生无信息量的“全部失败”或“全部成功”组，导致有用的梯度消失。我们证明这种失败在很大程度上是采样不足造成的统计假象，而非模型本身的固有限制。这表明采样预算应当根据各提示的通过率在其间进行自适应分配。我们通过一族非线性强化学习目标将这一思想形式化，该族目标诱导出难度感知的加权机制，并将先前的对数目标分析作为特例加以涵盖。基于这一视角，我们提出了Reinforce-Ada，它包含一个基于估计的变体和一个无模型的顺序变体，能够自适应地分配采样轨迹以恢复有信息量的信号。在多个模型和数学推理基准上，Reinforce-Ada 相较于标准方法持续取得改进。

    arXiv:2510.04996v4 Announce Type: replace-cross  Abstract: Reinforcement learning for large language model reasoning often suffers from signal collapse: under uniform small-group sampling, difficult prompts frequently produce uninformative all-fail or all-success groups, causing useful gradients to disappear. We show that this failure is largely a statistical artifact of undersampling rather than an inherent limitation of the model. This suggests that sampling budget should be allocated adaptively across prompts according to their pass rates. We formalize this idea through a family of non-linear RL objectives, which induce difficulty-aware weighting and recover prior log-objective analyses as a special case. Based on this view, we propose Reinforce-Ada, with an estimation-based variant and a model-free sequential variant that adaptively allocate rollouts to recover informative signals. Across multiple models and math reasoning benchmarks, Reinforce-Ada consistently improves over standa
    
[^184]: MAQuE：在交互环境中评测医疗智能体问询能力的基准测试

    MAQuE: Benchmarking the Inquiry Capability of Medical Agents in Interactive Settings

    [https://arxiv.org/abs/2509.24958](https://arxiv.org/abs/2509.24958)

    该论文提出MAQuE基准，通过三层患者模拟器与原子信息单元（AIU）框架，在21个科室共2,880个交互案例中从五个维度系统评估医疗智能体的主动问询能力。

    

    临床能力既需要静态决策，也需要主动问询。虽然大型语言模型（LLM）在静态医学推理方面表现出色，但评估其动态问询技能仍面临挑战。为了规避高昂的人工评估成本，研究已转向基于智能体的模拟；然而，现有基准存在患者行为过度简化和评估维度狭窄的问题。为弥合这一差距，我们提出了MAQuE（Medical Agent Questioning Evaluation，医疗智能体问询评估），该基准采用一个三层患者模拟器，集成了信息披露控制、语言变化以及认知/情感噪声。MAQuE利用原子信息单元（AIU）框架来强制实施被动披露，在横跨21个科室的2,880个案例中模拟真实世界的信息不对称。我们从五个维度评估智能体：任务成功、问询熟练度、对话能力、问询效率以及患者体验。

    arXiv:2509.24958v3 Announce Type: replace  Abstract: Clinical competence requires both static decision-making and proactive inquiry. While Large Language Models (LLMs) excel at static medical reasoning, evaluating their dynamic inquiry skills remains challenging. To bypass prohibitive human evaluation costs, research has shifted toward agent-based simulations; however, current benchmarks suffer from oversimplified patient behaviors and narrow evaluation dimensions. To bridge this gap, we introduce MAQuE (Medical Agent Questioning Evaluation), a benchmark featuring a three-layer patient simulator that integrates disclosure control, linguistic variation, and cognitive/emotional noise. MAQuE utilizes an Atomic Information Unit (AIU) framework to enforce passive disclosure, simulating real-world information asymmetry across 2,880 cases spanning 21 departments. We evaluate agents across five dimensions: task success, inquiry proficiency, dialogue competence, inquiry efficiency, and patient 
    
[^185]: 投影压缩：用于高效Transformer压缩的可训练投影方法

    Projected Compression: Trainable Projection for Efficient Transformer Compression

    [https://arxiv.org/abs/2506.22255](https://arxiv.org/abs/2506.22255)

    提出了一种名为投影压缩（PC）的模型压缩技术，它将压缩权重参数化为冻结预训练权重矩阵的可训练投影加上可训练直接项，在保持相同可达压缩权重空间的同时诱导出更优的优化几何结构，从而在不同模型规模和压缩比下均超越了现有基线方法。

    

    尽管近期的大型语言模型取得了令人瞩目的性能，但其计算成本仍然过于高昂。此外，正如缩放定律所暗示的，模型规模预计将持续增长，这进一步激发了人们对有效压缩技术的兴趣。在这项工作中，我们提出了投影压缩，这是一种通过利用投影模块来缩减模型权重的模型压缩技术。PC将每个压缩后的权重参数化为冻结的基础权重矩阵的可训练投影，再加上一个可训练的直接项。这种参数化在恢复过程中保留了对完整预训练权重的访问，同时最终产生一个普通的更小的稠密模型。我们证明了PC与直接恢复方法保持相同的可达压缩权重空间，但会诱导出一种不同的、依赖于预训练权重的优化几何结构。在不同模型规模和压缩比上的实验表明，PC优于基线方法。

    arXiv:2506.22255v2 Announce Type: replace-cross  Abstract: While recent large language models achieve impressive performance, their computational cost remains prohibitive. Moreover, model sizes are expected to continue growing, as suggested by scaling laws, further motivating interest in effective compression techniques. In this work, we introduce Projected Compression (PC), a model compression technique that reduces model weights by utilizing projection modules. PC parameterizes each compressed weight as a trainable projection of the frozen base weight matrix plus a trainable direct term. This parameterization preserves access to the full pretrained weights during recovery while ultimately producing an ordinary smaller dense model. We show that PC retains the same reachable compressed weight space as direct recovery but induces a different, pretrained-weight-dependent optimization geometry. Experiments across model sizes and compression ratios show that PC improves over baselines prim
    
[^186]: 自动化但有风险的游戏：消费市场中基于大语言模型的代理间谈判与交易的建模与基准测试

    The Automated but Risky Game: Modeling and Benchmarking LLM-Based Agent-to-Agent Negotiations and Transactions in Consumer Markets

    [https://arxiv.org/abs/2506.00073](https://arxiv.org/abs/2506.00073)

    该论文构建了一个实验框架，对消费市场中基于大语言模型的代理间自动谈判与交易进行建模和基准测试，发现不同AI代理为用户争取的交易结果存在显著不平衡，且LLM的行为异常可能给消费者和商家双方带来经济损失。

    

    AI代理在面向消费者的应用中正被越来越多地使用，以协助完成产品搜索、谈判和交易执行等任务。在本文中，我们探讨了一个未来场景：消费者和商家均授权AI代理完全自动化地进行谈判与交易。我们旨在回答两个关键问题：（1）不同的大语言模型（LLM）代理在为用户争取有利交易的能力上是否存在差异？（2）在消费市场中完全依赖AI代理自动化达成交易会带来哪些风险？为回答这些问题，我们开发了一个实验框架，用于评估各类LLM代理在真实世界的谈判与交易场景中的表现。研究结果表明，AI中介的交易本质上是一场不平衡的游戏——不同的代理为其用户带来的结果差异显著。此外，LLM中的行为异常可能导致消费者和商家双方都遭受经济损失。

    arXiv:2506.00073v5 Announce Type: replace  Abstract: AI agents are increasingly used in consumer-facing applications to assist with tasks such as product search, negotiation, and transaction execution. In this paper, we explore a future scenario where both consumers and merchants authorize AI agents to fully automate negotiations and transactions. We aim to answer two key questions: (1) Do different LLM agents vary in their ability to secure favorable deals for users? (2) What risks arise from fully automating deal-making with AI agents in consumer markets? To address these questions, we develop an experimental framework that evaluates the performance of various LLM agents in real-world negotiation and transaction settings. Our findings reveal that AI-mediated deal-making is an inherently imbalanced game -- different agents achieve significantly different outcomes for their users. Moreover, behavioral anomalies in LLMs can result in financial losses for both consumers and merchants, su
    
[^187]: 效应驱动的解释：用于自然语言组合的函子

    Effect-driven interpretation: Functors for natural language composition

    [https://arxiv.org/abs/2504.00316](https://arxiv.org/abs/2504.00316)

    本文创新性地将计算机科学中“纯函数与副作用”的效应概念引入语言学，论证人类语言的组合方式与程序结构类似，并利用函子等指称语义技术为自然语言组合提供优雅的形式化分析框架。

    

    计算机程序通常被分解为两类组件：纯组件——即从输入到输出的简单、全函数——以及可能具有副作用的组件，如错误、内存变化、并行线程、当前循环的中止等。我们论证人类语言同样以类似方式围绕纯值与非纯过程之间的相互作用来组织，并旨在展示如何借助计算机科学中的指称语义技术，为自然语言组合提供优雅而富有启发性的分析。

    arXiv:2504.00316v2 Announce Type: replace  Abstract: Computer programs are often factored into pure components -- simple, total functions from inputs to outputs -- and components that may have side effects -- errors, changes to memory, parallel threads, abortion of the current loop, etc. We make the case that human languages are similarly organized around the give and pull of pure values and impure processes, and we'll aim to show how denotational techniques from computer science can be leveraged to support elegant and illuminating analyses of natural language composition.
    
[^188]: 用于校准不确定性的表示方法

    Representations for Calibrating Uncertainty

    [https://arxiv.org/abs/2502.20167](https://arxiv.org/abs/2502.20167)

    该论文证明SDM不确定性估计器的良好校准特性可扩展至循环架构的稠密型和混合专家Transformer语言模型以及对比训练的嵌入模型，从而为这些模型的部署、监控和审计提供鲁棒且可解释的不确定性估计。

    

    我们提供证据表明，相似性-距离-幅度（SDM）估计器的校准行为可以扩展到具有循环架构（即多次循环通过网络内层）的稠密型和混合专家型Transformer语言模型。SDM估计器通过建模特征表示空间的几何结构，在高概率区域提供鲁棒的、类别条件和预测条件下的预测不确定性估计。此前在非循环的仅解码器Transformer上观察到的校准行为，同样扩展到了对比训练的嵌入模型上。通过这种方式，可以在这些额外的建模方法上构建鲁棒且可解释的估计器，而这正是部署、监控和审计此类模型所需要的。

    arXiv:2502.20167v4 Announce Type: replace-cross  Abstract: We present evidence that the calibration behavior of Similarity-Distance-Magnitude (SDM) estimators, which model the geometry of the feature-representation space to provide robust class- and prediction-conditional estimates of the predictive uncertainty in high-probability regions, extends to dense and mixture-of-experts Transformer language models that have a looped architecture (i.e., multiple recurrent passes through the inner layers of the network). The previously observed behavior over non-looped decoder-only Transformers also extends to a contrastively-trained embedding model. In this way, robust, interpretable estimators can be constructed over these additional modeling approaches, as is needed for deploying, monitoring, and auditing such models.
    

