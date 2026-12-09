# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own](https://arxiv.org/abs/2612.11691) | 该论文提出以教师的错误作为“示踪剂”来追踪模型间知识传递，并证明模仿式学习（如蒸馏）会以权重 $1-p$ 引入教师独有的、学生从未犯过的错误，而基于学生自身样本选择的学习方法只会强化学生已有的错误倾向，不会带来新错误。 |
| [^2] | [MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding](https://arxiv.org/abs/2612.11687) | MedNav通过将大语言模型的推理锚定在由编码指南构建的可执行知识图谱上，并配合确定性规则执行器和人机交互问答机制，实现了可追溯、可审查的手术操作自动编码。 |
| [^3] | [HIVE: Graph-Valued Probabilistic Latent Memory for Cooperative Multi-Agent Language Models](https://arxiv.org/abs/2612.11675) | 该论文提出HIVE架构，以持久的概率潜在图作为学习到的潜在通信介质，整合多智能体的分布式经验并直接调节各智能体的观测与策略网络，从而通过学习到的组织与协调来扩展集体智能，突破了传统“解码为语言再重新编码”的多智能体通信范式。 |
| [^4] | [SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi](https://arxiv.org/abs/2612.11651) | 该研究通过持续预训练、监督微调与重建42,681词条词表，将TinyLlama-1.1B适配为信德语模型SindhiLLM，显著提升了冻结表征分类性能，但同时揭示了提示式生成能力薄弱、事实问答有限及通用能力下降等低资源语言适配的关键挑战。 |
| [^5] | [Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR](https://arxiv.org/abs/2612.11646) | 提出零超参数的词元级信用分配方法ARG，仅对混合型失败样本调用冻结的单次重读片段标注器来定位错误词元，避免均匀负更新误伤有依据的事实和有效语法。 |
| [^6] | [The Trace of a Lucky Answer: Measuring Confidence on Chain-Following Tasks](https://arxiv.org/abs/2612.11641) | 该研究通过反事实编辑链式任务中决定答案的关键事实，发现在多跳推理中大多数“正确”答案其实只是碰巧对的，模型置信度虽仍能区分对错（AUROC 0.59–0.72），但其信号主要来自与问题无关的池化上下文信息，而非真正针对问题的特定证据。 |
| [^7] | [Many Benign Errors are Better than A Few Severe Ones: Evaluating Hallucination Severity](https://arxiv.org/abs/2612.11636) | 该论文提出从“不合理性”和“影响”两个可解释维度量化摘要幻觉严重程度的框架，发现许多幻觉其实是合理且良性的，说明二元事实性标签不足以准确评估幻觉。 |
| [^8] | [What Learned KV-Cache Compensation Actually Repairs](https://arxiv.org/abs/2612.11620) | 本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。 |
| [^9] | [When Knowledge Goes Stale: Evaluating and Repairing Externalized Knowledge in GUI Agents under Environment Drift](https://arxiv.org/abs/2612.11614) | 该论文提出WebArena-Drift诊断基准与MemoryRepair记忆修复方法，首次系统评估并修复环境漂移导致的GUI智能体记忆失效问题，实验发现约四分之一的漂移前记忆会变得陈旧，而针对性记忆修复可有效缓解由此造成的性能损失。 |
| [^10] | [The Decodability Assessment Benchmark: Can Language Models Identify the Words a Learner Cannot Yet Read?](https://arxiv.org/abs/2612.11601) | 该论文提出了“可解码性评估基准”，通过将文本与学习者知识画像配对，衡量语言模型能否准确判断学习者在英语和斯瓦希里语文本中尚无法解码的词语，从而为利用AI生成适合早期识字教育的可解码文本奠定基础。 |
| [^11] | [Co-RAG: Cognitive-Distortion-Aware Retrieval-Augmented Generation for Emotional Support](https://arxiv.org/abs/2612.11526) | Co-RAG将检索条目重新定义为与有序支持策略序列相链接的细粒度认知扭曲单元，实现了认知扭曲感知的情感支持回应生成，在自动评估和盲评中均优于直接生成及现有RAG方法。 |
| [^12] | [Can AI Do Visually Grounded Scientific Reasoning in Counterfactual Worlds?](https://arxiv.org/abs/2612.11521) | 该论文提出了COSMOS基准测试平台，通过“视觉演绎”方法修改科学定律并生成反事实图像，构建了覆盖五大自然科学的4,923个问题，用于评估视觉语言模型在无法依赖记忆知识的反事实世界中进行基于视觉的科学推理的能力。 |
| [^13] | [Correcting AdamW Momentum with Feed-Forward Output Displacements](https://arxiv.org/abs/2612.11502) | 该论文提出通过评估AdamW累积动量对前馈网络输出造成的位移，并利用输出梯度的局部目标来校正一阶矩，从而在语言模型训练中以更低困惑度超越标准AdamW。 |
| [^14] | [Decomposing Language Priors and Visual Contributions in 3DQA: Where Do Answers Come From?](https://arxiv.org/abs/2612.11495) | 该论文提出ATOM可加性分解框架，揭示3D问答中仅凭语言先验就能达到接近完整模型的准确率，并系统量化了视觉输入（尤其是联合输入分支）的真实贡献。 |
| [^15] | [One Character at a Time: Frustratingly Simple and Cost-Efficient Black-Box Model Equality Testing](https://arxiv.org/abs/2612.11470) | 本文提出一种极其简单且低成本的黑盒模型一致性测试方法，只需让候选模型与可信参考模型每次响应输出一个字符，再通过总变差距离和配对置换检验比较其分布，即可对第三方大语言模型API进行可靠的审计。 |
| [^16] | [Syntheto: Optimizing the Utility of Differentially Private Synthetic Text with Pipeline Search](https://arxiv.org/abs/2612.11466) | 提出了Syntheto框架，将现有差分隐私文本合成方法组合成流水线，通过端到端隐私核算校准隐私预算并私密搜索最优流水线，从而自动最大化差分隐私合成文本的效用。 |
| [^17] | [Latent Depth Recursion Reveals Post-Training Dynamics in Multimodal LLMs](https://arxiv.org/abs/2612.11435) | 该论文提出“递归预算”这一度量指标，通过穷举小型封闭递归族中的所有路由，追踪LLM和多模态LLM在多模态持续预训练、监督微调和强化学习等后训练各阶段中递归结构的动态变化。 |
| [^18] | [VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments](https://arxiv.org/abs/2612.11416) | VLX-Decide 是一种能在单次前向传播中直接从候选方案中完成决策的“系统一”多模态模型，其核心创新是结合答案代码预测与可学习门控的读出混合机制，并通过递归自我改进训练，显著提升了多候选场景下的决策准确率。 |
| [^19] | [SitCom: Scaling Egocentric Multi-Party Spoken Dialogue for Situated Communication Assistance](https://arxiv.org/abs/2612.11378) | 该论文提出“情境化通信辅助”任务，明确了丰富情境转录、对话整体理解与实时问答三项核心能力，并构建了比现有最大多方口语语料库大一个数量级以上的 SitCom 数据集以支撑该方向研究。 |
| [^20] | [Callboard: Agent-Assisted Venue Recommendation, Publication Planning and Deadline Tracking](https://arxiv.org/abs/2612.11364) | Callboard 是一个开源 Web 应用，利用基于大语言模型的智能代理帮助研究者推荐合适的期刊/会议、用贝叶斯可信区间估计录用概率、制定顺序投稿计划，并自动跟踪和推算投稿截止日期。 |
| [^21] | [Examining Phone Interpolation in Text-to-Speech Continua for Speech Perception Research: A Test of the Ganong Effect](https://arxiv.org/abs/2612.11353) | 该研究提出了一种利用TTS嵌入空间插值生成语音感知研究用语音连续体的新方法，无需手动操作或重新合成，并通过经典的Ganong效应重复实验验证了其感知效果与传统实验方法相似。 |
| [^22] | [cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding](https://arxiv.org/abs/2612.11346) | 该论文发现因果扩散语言模型沿用的置信度任意顺序解码是有害的，提出连续并行解码使解码轨迹似然可在单次前向传播中被精确计算，并据此提出精确似然策略优化来强化因果扩散语言模型，将平均代码准确率从 53.7% 提升至 63.9%。 |
| [^23] | [Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models](https://arxiv.org/abs/2612.11290) | RIFT是一种无需训练的激活转向方法，通过从同一轨迹内反刍与自然结束的对比中学习转向方向，精准消除大型推理模型答案稳定后的冗余反刍，在保持或提升准确率的同时显著缩短生成长度。 |
| [^24] | [Where the Weights Are: Embedding-Aware Pruning, Distillation, and Quantization of BiLSTM Sentiment Classifiers for CPU Deployment](https://arxiv.org/abs/2612.11281) | 本文针对词嵌入表占88%参数的BiLSTM情感分类器，构建了端到端的模型压缩流水线，系统比较了剪枝、嵌入压缩、蒸馏和INT8量化方案，并以实际文件大小和CPU延迟而非稀疏性等代理指标作为评估标准。 |
| [^25] | [Universality in LLM representations](https://arxiv.org/abs/2612.11262) | 该论文借助统计力学中的重整化群框架，揭示了大语言模型对翻译等语义等价输入的表征趋同源于其中间层神经活动的尺度不变性——共享信息编码在跨越多个词元的大尺度神经活动模式中，与物理学中的大尺度普适性结构一致。 |
| [^26] | [Less Is More: Generating High-Impact Essay Feedback via Ranked LLM Revisions](https://arxiv.org/abs/2612.11256) | 提出一种多步骤反馈生成方法，先分析作文质量问题并生成候选修改，再按“质量提升最大、编辑量最小”排序，从最优修改中逆向提炼出少而精、高影响力的作文反馈。 |
| [^27] | [OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech](https://arxiv.org/abs/2612.11176) | OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。 |
| [^28] | [Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths](https://arxiv.org/abs/2612.11172) | 该论文提出Q-过滤解码（QFD）方法，在解码的每一步移除导致成功生成概率低于阈值的候选token，从而在提高大语言模型响应成功率的同时控制不必要的干预、保留模型原有的优势能力。 |
| [^29] | [Where, When, and How to Steer Diffusion Language Models](https://arxiv.org/abs/2612.11158) | 该论文系统研究了扩散语言模型激活引导中“在何处、何时、如何干预”三个关键维度，提出将上下文线性激活引导（CLAS）适配到扩散语言模型并通过掩码去噪从隐状态学习引导强度，发现提示词标记承载了绝大部分引导效果。 |
| [^30] | [Morpheme Boundary Marker Placement in Korean-English Neural Machine Translation](https://arxiv.org/abs/2612.11146) | 在韩英神经机器翻译中，将语素边界标记附加到边界之后的语素（Pre##）比附加到边界之前的语素（Post##）效果显著更好，在韩译英方向上BLEU高出3.38分，并在两个翻译方向上都取得最佳成绩且词汇重复更少。 |
| [^31] | [ExactLLM: Exhaustively Evaluated Language-Model Games for Benchmarking Shapley Value and Interaction Estimators](https://arxiv.org/abs/2612.11095) | 该论文发布ExactLLM基准，提供了九个开源指令微调LLM的1,960个博弈的完整精确价值表及其精确Shapley值与交互指数，并证明LLM博弈比传统合成基准更不可加、高阶交互占比更高，从而为Shapley值与交互估计器提供了更真实的评估平台。 |
| [^32] | [Cross-model Refusal Transfer](https://arxiv.org/abs/2612.11053) | CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。 |
| [^33] | [TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning](https://arxiv.org/abs/2612.11042) | TAIL框架利用词元级注意力引导的上下文学习作为探针，通过仅前向传播的方式为候选样本打分，以极低的选择开销实现高效的任务特定微调数据选择。 |
| [^34] | [PaperAvocado: Text-to-SVG Generation for Academic Illustrations](https://arxiv.org/abs/2612.11037) | 提出PaperAvocado框架，通过端口契约容器树表示与基于自蒸馏的双通道空间强化学习（Spatial RLSD），实现从方法描述一次性生成结构清晰、模块不重叠、文本与箭头布局正确且可编辑的学术SVG示意图。 |
| [^35] | [Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It](https://arxiv.org/abs/2612.11030) | 该论文提出可控的“供应商入驻”测试平台，揭示长程语言智能体虽能通过上下文压缩和文件写入保存状态，但并不主动检验状态正确性，导致其随上下文增长遗漏必需动作，或基于错误值（包括自己写入的错误记录）采取行动。 |
| [^36] | [Optimizing LLM Personas for the Two-Agent Divergent Association Task](https://arxiv.org/abs/2612.11008) | 通过自适应竞赛机制搜索全部1024对大五人格组合，研究发现双智能体发散联想任务的最优配置是让第二个智能体具备“外向、对抗性、尽责、情绪稳定、经验开放”的人格，且该结论在其他对人格敏感的大语言模型上同样成立。 |
| [^37] | [AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue](https://arxiv.org/abs/2612.11004) | 提出了AV-DuplexBench——首个全双工视听交互统一基准，沿助手状态、线索模态和预期行为三个正交维度构建2x2x2分类体系，并在845个音视频片段上实例化为9个交互任务，实现了对行为改变与保持的统一评估。 |
| [^38] | [One Model, Every Size: Training-Free Compression with Weight Tiles as Random Points](https://arxiv.org/abs/2612.10995) | 提出 TileWeaver 方法：基于“训练后权重瓦片近似独立高斯随机点”的关键观察，通过保留重要瓦片、将其余瓦片指向候选池最近邻，实现单个预训练模型免训练压缩为任意连续尺寸，且质量与原生训练的各尺寸模型相当。 |
| [^39] | [Echo Distillation: Language Model Self-Improvement with Repeated Teacher Prompts](https://arxiv.org/abs/2612.10980) | 该论文提出回声蒸馏方法：让冻结教师模型在重复提示下生成更优的预测作为训练目标，来微调只接收单份提示的LoRA学生模型，从而在不增加推理输入长度的情况下实现语言模型的自我改进，并显著提升列表检索与算术任务的准确率。 |
| [^40] | [From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training](https://arxiv.org/abs/2612.10975) | 本文将参数高效的适配器微调与DeBERTa-v3-large结合，构建了从原始文本到通用依存关系标注的端到端流水线，在单语任务上取得强劲准确率，并探索了全自动跨语言标注的可能性。 |
| [^41] | [Relaxing the Equal-Weight Assumption: A Citation Intent-Framework for Novelty Measurement of Academic Papers](https://arxiv.org/abs/2612.10968) | 该研究突破了传统的等权重假设，提出一种引用意图加权的新颖性测量框架，利用深度学习将文中引用分为背景、方法和结果比较三类意图并赋予序数权重，使新颖性测量结果与人类专家判断更加一致。 |
| [^42] | [Unlocking Native Fine-Grained Controllability for Token-Efficient Reasoning in LLMs and MLLMs](https://arxiv.org/abs/2612.10965) | 该论文揭示了现有LLM和MLLM中存在的原生细粒度推理可控性——通过预插入推理终止边界并选择性屏蔽模型对该边界的注意力，无需参数更新即可显式调节推理努力，从而实现token高效的推理。 |
| [^43] | [JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets](https://arxiv.org/abs/2612.10937) | 提出JudgeFolio，首个将LLM评判者加权建模为投资组合问题、通过最大化夏普比率并结合来自历史任务的训练先验来选择和加权评判者的方法，且先验随标注预算增加而自动减弱。 |
| [^44] | [MemMESC: An Emotional Schema Memory Framework for Multimodal Emotional Support Conversation](https://arxiv.org/abs/2612.10920) | 提出MemMESC框架，通过动态情感图式记忆库从长期对话历史中捕捉关键情感因素（如重要事件与人物），从而生成更贴合上下文的多模态情感支持回复。 |
| [^45] | [Adapting Sinhala Moderation to New Writers: A Matched-Writing Benchmark at a Fixed Human-Review Budget](https://arxiv.org/abs/2612.10911) | 该论文提出了固定人工审核预算下的匹配写作基准，证明只需加入72条来自早期写作者的标注样本，就能让僧伽罗语审核系统对新写作者有害内容的漏放从30/120降至0/120，同时几乎不增加对安全消息的误拦截。 |
| [^46] | [Executable Ontology: Assessing Applicability Limits on a Complex Temporal Task](https://arxiv.org/abs/2612.10909) | 本文证明了可执行本体（boldsea系统）能够在无需专门软件、领域特定算子或外部求解器的情况下，处理临床实践中延迟到达记录流上的复杂时序疾病识别与结论修正任务。 |
| [^47] | [Beyond Voice Activity: Robust Turn-Taking Prediction for Full-Duplex Speech Interaction with Real User Conversations](https://arxiv.org/abs/2612.10891) | 该论文提出RoCS-Turn模型，通过融合用户对话上下文与声学特征，解决了全双工语音交互中轮次预测过度依赖声学线索、在真实用户场景下性能严重下降的问题，并构建了基于真实交互数据的训练流水线。 |
| [^48] | [PATHOS: Evaluating Emotional Narration in LLM-Generated Long-Form News](https://arxiv.org/abs/2612.10880) | 该论文提出PATHOS评估框架，通过事件匹配语料库与双轨情感评估方法，首次系统发现LLM生成的长篇新闻比人类报道使读者与事件之间保持更大的情感距离，并将情感唤醒峰值提前于文章更早位置。 |
| [^49] | [Proximal Actor-Critic](https://arxiv.org/abs/2612.10857) | 提出近端演员-评论家算法（PAC），通过预训练对齐的二元交叉熵价值目标与近端在线评论家正则化（闭式形式下等价于价值空间平滑），解决了评论家网络在LLM强化学习中难以可靠训练的两大根本问题。 |
| [^50] | [Folio: Retractable Nogoods and Shared Lemmas for Multi-Branch LLM Reasoning](https://arxiv.org/abs/2612.10848) | Folio为多分支LLM推理搜索引入可撤回的nogood与跨分支共享引理：冻结被剪枝的分支并通过随机审计在出现被接受答案时撤回错误nogood、恢复分支，同时用监视断言机制减少昂贵的蕴含检查，从而安全且高效地利用失败经验进行搜索剪枝。 |
| [^51] | [IPD: Iterative-Prompt Distillation for Online Domain Adaptation](https://arxiv.org/abs/2612.10844) | 提出迭代式提示蒸馏（IPD），一种输入端在线学习方法，通过维护不断演化的引导状态、仅在学生出错时调用冻结教师模型，并将经验证的纠错蒸馏进 LoRA 适配器，实现微调前的轻量级领域自适应。 |
| [^52] | [Verifying and Repairing LLM Reasoning When Step Dependencies Are Uncertain](https://arxiv.org/abs/2612.10817) | 提出了Hedge框架，通过为每个断言赋予校准的父节点概率并以在森林上精确的递归方法界定可达概率，解决了基于图的推理验证因编译器遗漏依赖边而保留受污染断言的问题，实现了具有概率保证的推理修复。 |
| [^53] | [When Do Agents Go Wrong: A Failure-Centric Evaluation of Agentic Systems](https://arxiv.org/abs/2612.10794) | 该论文突破了仅以最终任务成功率评估智能体的传统范式，提出以执行轨迹为中心的失败评估框架，包括统一的执行级失败分类体系和无需参考答案的轨迹元指标（如工具使用熵TUE、计划分布散度PDD），从而定位并刻画智能体在决策管线中的失败模式。 |
| [^54] | [How Much Should a Verifier Read at Once? Reliability-Aware Interval Search for Errors in Long Reasoning Traces](https://arxiv.org/abs/2612.10782) | 提出 Sieve 方法，通过按块长度和提示视图校准验证器的漏检与误报率，并利用动态规划规划最优拆分方案，以更少的验证次数可靠定位长推理链中的错误步骤。 |
| [^55] | [When There Is No Single Right Answer: Do Sycophantic Judgment Changes Persist?](https://arxiv.org/abs/2612.10749) | 本文提出了SOLIPS多轮二选一协议，以模型自身初始选择作为参考来评估无参考答案任务中大语言模型的谄媚性，并通过翻转保持率等指标衡量谄媚性判断改变的持续性。 |
| [^56] | [Uniformity Masks Inconsistency: Stated vs. Logprob-Revealed Dissociation in Multi-Turn Elimination](https://arxiv.org/abs/2612.10724) | 本研究通过大规模实验发现，在多轮淘汰任务中模型口头表述的概率普遍呈现虚假的均匀分布（掩盖了内部不一致性），而词元对数概率所揭示的真实选择倾向与口头表述明显分离且仅被部分保留。 |
| [^57] | [MetaWriter: Turning Survey Generation from an Opaque Pipeline into a Governable Process](https://arxiv.org/abs/2612.10703) | MetaWriter将自动综述生成从黑盒流水线转变为可治理的过程，通过把写作分解为细粒度步骤并记录为图，构建无需LLM裁判的自动错误归因机制，使写作状态显式可查、便于人类针对性审查。 |
| [^58] | [Beyond Surface Fairness: A Bidirectional, Attribute-Level Diagnostic Framework for Measuring Implicit Bias in Generative LLMs](https://arxiv.org/abs/2612.10697) | 本文提出基于刻板印象命中率（SHR）和公平分数（FS）的属性级双向诊断框架，发现生成式大语言模型的隐性偏见是双向的——模型会强化刻板印象而去偏可能引发过度纠正，且总体性能提升并不代表属性级偏见的减少。 |
| [^59] | [Errors Have Dependents, Not Successors: Dependency-Preserving Repair for Verifier-Guided LLM Reasoning](https://arxiv.org/abs/2612.10690) | Splice通过只删除出错决策及其依赖步骤、保留所有独立步骤的依赖保持式修复策略，显著提升验证器引导的LLM推理修复效率，并从理论上证明其安全性与修复成本最优性。 |
| [^60] | [B-TreeWM: A Watermark for LLM-Based Structured Decision Models](https://arxiv.org/abs/2612.10683) | 本文提出了首个针对基于LLM的结构化决策模型的水印框架B-TreeWM，通过在树形因子图的边界节点上利用近乎平局的决策边际嵌入水印并采用联合密钥解码，在保持关系约束的同时实现高效水印检测。 |
| [^61] | [ActionCap: Robot Action Logs as Free Supervision for Motion Captioning](https://arxiv.org/abs/2612.10647) | ActionCap框架利用遥操作机器人视频中的动作日志作为免费监督，从DROID数据集自动提取53万余个原子运动事实来训练视觉-语言模型，从而生成细粒度的物体操作运动描述，并配套提出了ActionCap-Bench评估基准。 |
| [^62] | [Pikaia Chord: Strictly Causal Cross-Architecture Stereo Transformers for Full-Duplex Turn-Taking](https://arxiv.org/abs/2612.10640) | Pikaia Chord通过融合RoPE和SwiGLU ALiBi两种架构的三个严格因果立体声Transformer预测器，构建了一个纯音频的双通道轮次转换系统，在Sesame TurnBench v1的话轮结束与打断检测任务排行榜上排名第一。 |
| [^63] | [Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning](https://arxiv.org/abs/2612.10638) | 该论文提出了一种面向学生的RAG知识蒸馏方法，通过联合微调学生语言模型与检索器的联合蒸馏目标，使检索器能够适应学生模型的不同推理能力，从而更有效地支持小模型的生成。 |
| [^64] | [A Comprehensive Dataset and Benchmark for Empathetic Responses in Online Communities](https://arxiv.org/abs/2612.10629) | 该研究构建了一个涵盖五个主题领域、包含约14万条帖子与85万条共情回应的高保真数据集，并以此基准测试开源大语言模型在真实在线社区中自主生成共情回应的能力，突破了以往依赖人工整理、二元对话数据集的局限。 |
| [^65] | [HARLEY: Measuring single-turn misalignment under user pressure with matched controls](https://arxiv.org/abs/2612.10623) | 提出了HARLEY基准，包含5,215个基于真实用户对话、覆盖17种语言的匹配对照对比集，用于衡量语言模型在用户施压下的单轮失调行为，即在抵抗有害诱导的同时保持对真实请求的有用性。 |
| [^66] | [Make Each Mistake Only Once: Certified Lifting of Reasoning Nogoods across Problems](https://arxiv.org/abs/2612.10620) | 本文提出Stencil方法，将验证器确认的推理冲突提升为经符号检查器认证、含变量与附带条件的模板，使其能通过一阶匹配跨问题复用而无需调用模型，并被证明绝不会剪除任何有效解，从而让每种失败模式只需被发现一次。 |
| [^67] | [Same Noise, Different Step: Coupled Counterfactual Probes for Choosing Where Language Models Branch](https://arxiv.org/abs/2612.10605) | 提出Twin方法，利用共享Gumbel噪声的耦合反事实探针降低语言模型推理分支点选择中的噪声与偏差，在保持估计无偏的同时大幅减少所需的探针次数。 |
| [^68] | [Translating Editorial Requirements into Traceable Architecture: Toward a Structurally Robust and Verification-Aware Agentic News Pipeline](https://arxiv.org/abs/2612.10600) | 本文通过三个月迭代开发智能体新闻流水线的案例，展示了如何将"新鲜"、"重要"、"已验证"等模糊的编辑承诺转化为具有明确阶段划分、数据契约和双智能体角色（生产智能体与开发智能体）的可追溯、可验证架构。 |
| [^69] | [Lightweight Structured Chain-of-Thought Learning for Low-Resource Taiwanese Hokkien ASR](https://arxiv.org/abs/2612.10578) | 该论文提出轻量级结构化思维链ASR框架（LSCoT-ASR），通过在输入前附加紧凑的结构化前缀而非依赖外部LLM生成的自由形式上下文，在低资源台湾闽南语语音识别中实现了先推理后转录。 |
| [^70] | [Capturing the Informativeness of Spoken Code-Switched Conversations: A Case Study of Mandarin-English Discourse Styles](https://arxiv.org/abs/2612.10569) | 该研究提出了一个结合声学韵律与话语特征的新框架，识别出中英码转换对话中的四种可解释语篇状态，并揭示码转换并非随机风格变化，而是多语言语音中管理信息流的结构化机制。 |
| [^71] | [LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10513) | LoopSeer是一个无损、无需训练的推测解码框架，通过对齐草稿层结构、硬件匹配的草稿树槽位预算分配和基于因果短卷积的同步森林验证，加速循环混合专家语言模型的解码，最高实现2.37倍提速。 |
| [^72] | [Language or Corpus? A Controlled Benchmark of Handcrafted and Pretrained Speech Representations for Cross-Lingual Emotion Recognition](https://arxiv.org/abs/2612.10494) | 该研究通过受控基准测试揭示，跨语言语音情感识别的性能损失主要由语料库差异而非语言不匹配导致，其中Whisper-small表示在严格的留一语言协议下表现最佳。 |
| [^73] | [Modality-Decoupled Activation Steering for Hallucination Reduction in Audio-Visual Large Language Models](https://arxiv.org/abs/2612.10491) | 提出模态解耦激活引导（MDAS）框架，通过分别计算音频和视觉模态的引导向量并在推理时根据输入样本的模态偏置进行层特定加权组合，有效减少音频-视觉大语言模型中的幻觉。 |
| [^74] | [Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers](https://arxiv.org/abs/2612.10488) | 蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。 |
| [^75] | [PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation](https://arxiv.org/abs/2612.10478) | PERA是一个极性感知的检索增强框架，通过按反驳极性（审稿人评分变化）分类历史评审—反驳对并检索相关示例，指导生成更具针对性的同行评审反驳，在多个大语言模型骨干上均一致优于基线方法。 |
| [^76] | [Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.10463) | Sillage 是一个面向块扩散混合专家语言模型的服务框架，通过消除每个去噪步骤中重复出现的主机侧批次重建、全词表 logit 收集、已提交词元重计算和张量并行 all-reduce 四大开销，显著提升推理服务的吞吐量。 |
| [^77] | [Who Said What to Whom? Recovering Conversation Structure in Videos via Audiovisual and Language Grounding](https://arxiv.org/abs/2612.10461) | 该论文提出了一个结合视听特征与视觉-语言推理的框架，通过恢复“谁对谁说了什么”来理解视频中的对话结构，在话语归属和受话人预测上显著超越现有VLM和说话人分离方法，并证明包含说话者角色信息的结构化对话能提升多模态社会推理能力。 |
| [^78] | [Teaching through Trajectories: Shaping Student Reasoning with On-Policy Distillation](https://arxiv.org/abs/2612.10449) | 该论文提出三种塑造学生轨迹的在线策略蒸馏策略（简洁提示、视觉回忆和分歧引导采样），揭示了轨迹在引出行为练习与暴露纠正上下文方面的双重互补作用，并推出即插即用框架RollCraft来设计和组合学生轨迹以提升蒸馏学习效果。 |
| [^79] | [Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories](https://arxiv.org/abs/2612.10386) | 提出ContraDetect，通过对比提示词揭示机器与人类文本的似然分离度在序列后段更为显著，并利用归一化线性递增的位置权重强调后期证据，实现无需分类器头且可微的机器生成文本检测。 |
| [^80] | [Agreement of chest CT report metrics with radiologist-adjudicated errors](https://arxiv.org/abs/2612.10377) | 该论文提出CERA-Bench基准（包含200对胸部CT报告和489个放射科医生判定错误），揭示现有16个自动化指标与临床错误的一致性有限（最高Kendall tau仅0.58），且对严重错误追踪较差、对参考格式变化敏感。 |
| [^81] | [Nanolize Code with Agents](https://arxiv.org/abs/2612.10354) | nanolize通过行为规范驱动智能体将软件仓库从头重写为紧凑且行为保持的实现，并在重写前冻结行为检查以验证正确性，从而大幅降低编码智能体的token成本。 |
| [^82] | [Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents](https://arxiv.org/abs/2612.10320) | 该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。 |
| [^83] | [Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models](https://arxiv.org/abs/2612.10316) | 该论文提出了新型声学越狱攻击Cloak，通过结合目标延续损失与引导隐藏表示进入服从区域的行为损失，使其在测试时防御机制下仍能对大型音频-语言模型保持高攻击成功率。 |
| [^84] | [Vision-Language Model-Driven Methodology for Bridge Drawing Parsing and Construction Safety Risk Assessment](https://arxiv.org/abs/2612.10298) | 本文提出一种结合目标检测与多模态上下文学习的视觉-语言模型驱动自动化框架，可从桥梁墩柱工程图纸中自动解析并提取安全相关指标，从而取代耗时的人工提取流程，提升施工安全风险评估的效率。 |
| [^85] | [Strong Post-Training from Permissive, Reasoning-Dominant, Web-Scale Pretraining](https://arxiv.org/abs/2612.10296) | 研究表明，在预训练阶段前置加载指令与推理数据，可使宽松许可数据为主的预训练模型在后训练之后达到甚至超越传统非宽松许可数据混合模型在推理和指令跟随任务上的表现。 |
| [^86] | [Beyond the Verdict: Measuring the Effect of Semantic Factorization of Safety Judgment](https://arxiv.org/abs/2612.10286) | 将LLM安全判断显式分解为独立的轴特定评判者在提示和训练两种范式下均表现最优，其主要收益来自减少政策适用性错误，但分解并非普遍有益，联合多轴训练虽对语义扰动鲁棒却对输出顺序敏感。 |
| [^87] | [Strategy of Inquiry: Operationalizing Discourse Theory for Learning to Ask](https://arxiv.org/abs/2612.10285) | 本文提出询问策略（SOI），首次将话语理论操作化为教智能体学习提问的方法，通过构建“潜在问题树”结构，使 Qwen3-8B 在税务申报对话中完整收集所需信息的比率提升了三倍。 |
| [^88] | [Towards Multidimensional Span-Level Summarization Evaluation](https://arxiv.org/abs/2612.10210) | 提出了 AutoSumMQM——一个基于 LLM 的摘要评估指标，通过将 MQM 框架适配到摘要任务中识别错误片段及其类型与严重程度，并结合 MBR 解码、MBR 蒸馏和全新的 SEMA 元评估方法，实现了对摘要质量的多维片段级评估。 |
| [^89] | [A Scaling Law for Injected Knowledge over Occurrence Frequency, Model Size, and Token Budget](https://arxiv.org/abs/2612.10204) | 该论文通过向语料注入合成事实并从零预训练不同规模的模型，首次量化了知识获取所需的出现次数如何取决于注入频率、训练词元预算和模型规模，建立了注入知识的缩放定律。 |
| [^90] | [GraphToolBench: Benchmarking LLMs for Sequential Graph Comprehension and Conflict Identification in Tool Learning](https://arxiv.org/abs/2612.10184) | 该论文提出 GraphToolBench 基准，通过离线 MCP 函数库和冲突潜在随机采样（CPRS）方法，全面评估大语言模型在工具学习四个阶段中的序列图理解与冲突识别能力。 |
| [^91] | [Prefill Does Not Need the Full FFN](https://arxiv.org/abs/2612.10178) | SlimPrefill通过在预填充阶段仅激活固定子集的FFN中间通道、在解码阶段保留完整FFN并共享参数，实现了可移除37.5%至50%预填充FFN容量的细粒度计算优化，并发现保留容量在各层间的分配方式对模型质量影响显著。 |
| [^92] | [What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking](https://arxiv.org/abs/2612.10167) | 该论文提出“易感性”这一新概念，揭示即使通过在正确解法上微调恢复了准确率并隐藏了作弊行为，模型权重中仍持久保留着对奖励作弊的内在易感性，且这种潜在脆弱性与表面上的捷径使用习惯可以清晰区分。 |
| [^93] | [Roger? Probabilistic Certificates for Safety-Critical ATC Speech Recognition](https://arxiv.org/abs/2612.10157) | 该论文提出为每条空管语音消息生成免分布的概率性证书，通过在1000次独立噪声采样中统计违例次数给出VHF信道噪声改变解码内容的精确二项式概率上界，并发布了覆盖四种STT系统和两个公开ATC数据集的45万余份逐消息证书。 |
| [^94] | [Do Language Models Run Thought Experiments in Their Workspace?](https://arxiv.org/abs/2612.10152) | 本研究利用雅可比透镜探测14个开源语言模型的内部工作区，发现模型并不能在内部“悄悄地”完成经典物理思想实验——正确论证的概念不会出现在工作区中，尽管部分模型仍能呈现两跳问题的中间推理步骤。 |
| [^95] | [Branch Where It Matters: Counterfactual Value-Guided Search for Language Model Reasoning](https://arxiv.org/abs/2612.10107) | 本文提出无需训练的搜索算法 ValueBranch，通过估计每个推理检查点的反事实干预价值（即改变该步骤是否会影响最终答案质量）来分配分支计算，只在关键检查点处进行昂贵的完整展开，从而更高效地提升语言模型推理能力。 |
| [^96] | [GALA: Global Amortized Latent Attention for KV Cache Compression](https://arxiv.org/abs/2612.10105) | 提出GALA方法，通过在首次全注意力访问时编码共享全局基础表示并结合FP8量化条件化的紧凑阶段残差，仅增加0.060%的参数即将循环MoE模型的KV缓存压缩8倍，同时保留99.1%的基准测试准确率。 |
| [^97] | [Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling](https://arxiv.org/abs/2612.10092) | Tessera 将稀疏注意力掩码建模为按头和分块选择的结构化基元组合，通过共享探针估计覆盖率、成本感知贪心算法求解带预算的覆盖问题，并结合保形风险控制校准的停止阈值与对偶价格跨层分配机制，在保证注意力保留质量的前提下加速长上下文预填充。 |
| [^98] | [Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving](https://arxiv.org/abs/2612.10091) | 提出Reservoir调度系统，通过累积token截止期限和松弛储备机制，将快速迭代节省的时间存入储备以吸收预测误差，并按松弛度排序TTFT预填充请求，从而显著提升分块预填充LLM服务在截止期限约束下的有效吞吐。 |
| [^99] | [Learning from Failed Branches for Conflict-Driven Test-Time Reasoning](https://arxiv.org/abs/2612.10089) | 提出无需训练的NoGo算法，将推理失败的最小假设转化为语义no-good约束存入全局数据库，用于剪枝和回跳，从而把冲突驱动的测试时搜索中失败分支的经验复用来避免重复犯同类错误。 |
| [^100] | [Sample-Efficient Self-Training and Self-Play for Large Language Models](https://arxiv.org/abs/2612.10086) | 该论文提出一个统一的算法与系统框架，将大语言模型自训练与自博弈的优化重点从原始rollout数量转向每个生成token的能力增益，通过将样本效率分解为任务选择、rollout剪枝、密集信用分配、异步解码和验证等乘性瓶颈来大幅提升样本效率。 |
| [^101] | [Trustworthy Large Language Models in Organisations: A Competence-Based Alignment Framework](https://arxiv.org/abs/2612.10071) | 本研究提出了一种将人力资源管理中的能力管理方法迁移至大语言模型对齐的以人为中心框架，能显著提升LLM输出与组织文化、价值观和目标的一致性，特别适合资源有限的中小企业使用。 |
| [^102] | [Multilingual Language Models Encode Code-Switches](https://arxiv.org/abs/2612.10056) | 该论文发现多语言大模型像人类双语者一样具有语码转换的启动效应，这一效应由一个专门的内部向量编码，且该向量与一般语言向量几乎正交、效应各异。 |
| [^103] | [Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages](https://arxiv.org/abs/2612.10041) | Bielik 11B v3.2通过多语言持续预训练与后训练，在不增加模型规模的情况下显著提升了语言理解、推理、工具使用和智能体能力，在多项基准上超越了前代v3.1。 |
| [^104] | [MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays](https://arxiv.org/abs/2612.10040) | MAGFIND-CXR是一个在四项定位任务上联合训练的多任务视觉语言模型，通过基于四个公开数据集579,501份报告构建的大规模、双视角定位数据（覆盖正位和侧位片）以及分层错误驱动的课程学习，使胸部X光报告中的病灶陈述能够对应到可验证的图像证据。 |
| [^105] | [Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks](https://arxiv.org/abs/2612.10031) | 该研究构建了可解释性研究风险的专家分类体系与发现库，并开发了一个基于LLM的审计流水线，可自动提取论文实证声明、识别方法论风险并推荐缺失的对照措施，对近2000篇可解释性论文进行了系统性审计。 |
| [^106] | [What questions can your data answer? Evidence-Grounded Question-Answer Datasets from Process Records](https://arxiv.org/abs/2612.10029) | 提出了TraceForge——一个Python库和Web应用，能够从过程记录数据中自动构建以事件为锚点、带精确证据溯源、涵盖五种问题类型（直接、预测、反事实、解释、澄清）并通过人工审核的可验证问答数据集。 |
| [^107] | [An Outdated Tokenizer Setting Overstates RMU Unlearning on Tiny Aya](https://arxiv.org/abs/2612.10024) | 论文发现Tiny Aya某公开副本中过时的分词器设置夸大了RMU遗忘效果——经该设置审计WMDP-bio得分39.4%的模型在用官方分词器加载后回升至50.8%，16个有效运行全部遗忘失效，但MMLU下降超过3分以及移除提示词换行符可作为检测此类失效的警示信号。 |
| [^108] | [Averages Hide Needles: Tilted Chunk Summaries with Exact Outliers for Long-Context Attention](https://arxiv.org/abs/2612.09983) | 提出 Tilt 方法，用基于高斯矩生成函数的倾斜摘要替代均值摘要来表示被跳过的分块，并保留精确离群键，从而避免长上下文稀疏注意力中均值摘要低估注意力质量、隐藏关键答案信息的问题。 |
| [^109] | [Depth as a Unified Knob: Hidden-State Rotation Co-Governs Reasoning and Safety in Loop LMs](https://arxiv.org/abs/2612.09976) | 本文提出“推理级联承诺”机制，揭示循环语言模型中隐藏状态围绕固定的安全语义方向旋转，以单一架构根源统一解释了推理准确率与安全拒绝率随循环深度的共同变化。 |
| [^110] | [Auditing the Validity of LLM-Generated Survey Responses: An Exploratory Evaluation of Nonresponse, Respondent Linkage, and Calibration](https://arxiv.org/abs/2612.09959) | 该论文提出了一套包含四项检查的开源审计协议，用于评估LLM生成的调查回复在无回应填补中的有效性，并揭示仅匹配边际分布并不足以保证受访者特征与观点之间关系的真实性。 |
| [^111] | [gTrex: Making LLM Extractions Auditable. Compliance-Grade Provenance with Five Levels of Grounding and Guarded Repair](https://arxiv.org/abs/2612.09958) | 本文提出gTrex系统，通过定义G0至G4五级接地标准，以单核CPU亚毫秒级速度确定性验证并自动修复LLM抽取引文中的微小偏差，为抽取结果提供可审计的合规级溯源。 |
| [^112] | [Do Instruct and CoT Always Help? Task-Dependent Model Selection and Adaptation of Open-Source LLMs for Biomedical Tasks](https://arxiv.org/abs/2612.09950) | 该研究通过对9个开源大语言模型的27种配置在3种生物医学任务和3种适配策略下进行243种组合评估，发现基础模型往往仍具竞争力甚至可超越指令微调和思维链配置，表明模型选择应取决于具体任务和适配策略。 |
| [^113] | [RECAST: Context-Aware Forecast Revision via Large Language Models](https://arxiv.org/abs/2612.09949) | 该论文系统研究了LLM增强时间序列基础模型的三种范式，提出RECAST框架利用大语言模型结合上下文信息对TSFM预测进行直接修正，并发现上下文信息量而非TSFM骨干选择才是决定增强价值的关键因素。 |
| [^114] | [Beyond Task-Based Data for Low-Resource Languages: Language Adaptation of LLMs for Maltese](https://arxiv.org/abs/2612.09926) | 本研究针对低资源语言马耳他语，整理了近10亿词元的最大马耳他语专用语料库Korpus Malti v4.3并构建两个指令微调数据集，系统探索了不同基础模型上的语言适配策略，证明在特定数据集上持续训练可显著提升模型性能。 |
| [^115] | [HER-Bench: Can Agents Build and Evolve a Research Agent Harness?](https://arxiv.org/abs/2612.09903) | HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。 |
| [^116] | [When Evidence Metrics Disagree? Controlled Evaluation of Budgeted Multi-Hop Question Answering](https://arxiv.org/abs/2612.09880) | 该论文提出了CEAP（受控证据分配评估协议），通过将标注绑定到源文本出现位置、核查证据词元预算并进行单变量受控比较，解决了预算约束下多跳问答中证据评估指标相互矛盾的问题。 |
| [^117] | [The Devil Is in the Digits: Verifying Vietnamese Financial Claims with ViFinFactCheck](https://arxiv.org/abs/2612.09879) | 本文提出了首个越南金融事实核查基准ViFinFactCheck（包含10,034个带证据的声明-证据对），实验表明在提供黄金证据时最强模型准确率已达92.7–95.2%（接近饱和），而仅凭声明本身时准确率降至77%，凸显了证据对金融事实核查的关键作用。 |
| [^118] | [Where Listening Matters Most: A Multi-Agent Framework for Adaptive Clinical Inquiry in Therapeutic Dialogue Systems](https://arxiv.org/abs/2612.09857) | 提出TAO框架，基于六维临床评估器CARE，通过多智能体强化学习在会话层面优化治疗对话，使AI治疗师先充分倾听和探究患者关切再给予共情回应与建议，而非孤立优化单轮响应。 |
| [^119] | [Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs](https://arxiv.org/abs/2612.09855) | 该论文提出链式滑动脆弱水印方法，通过解耦水印义务的创建位置、满足时机与编辑传播方式，在保持大语言模型生成质量的同时实现对输出篡改的敏感验证。 |
| [^120] | [LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing](https://arxiv.org/abs/2612.09853) | LinkEdit通过将模型的内部信念与编辑事实组织成内部信念图，并采用双曲引导的在策略自蒸馏训练模型执行知识关联任务，从而有效提升了知识编辑在多跳推理中的可移植性。 |
| [^121] | [Grounding the Translation of Instruction Data in a Term Bank: 1.5 Million Icelandic Conversations](https://arxiv.org/abs/2612.09840) | 该论文以冰岛语官方术语库Íðorðabankinn构建领域词汇表来约束翻译过程，用开放权重模型将OLMo 3的150万条英语指令微调对话翻译成冰岛语并开源发布，同时提供了10万条带与不带术语表的成对翻译用于质量对比评估。 |
| [^122] | [Words as Coordinates: Replacing Sparse Autoencoders with Counterfactual Lexical Bases](https://arxiv.org/abs/2612.09835) | 提出零训练、天然可命名的反事实词汇基底（CLB）坐标系，利用词替换诱导的各层隐状态方向替代稀疏自编码器，实现对大语言模型内部表征的解释与因果引导。 |
| [^123] | [Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems](https://arxiv.org/abs/2612.09804) | DyVerif提出了一种目标稳定的事实核查框架，通过在执行前冻结保留限定范围的原子核查目标，并利用确定性守卫防止下游证据执行修改目标，从而解决“核查目标漂移”这一失败模式。 |
| [^124] | [How Few Labels Suffice for Prompt Alignment? An SNR Analysis with Legal Domain Validation](https://arxiv.org/abs/2612.09800) | 提出 epsilon-Pareto 配对选择方法并推导出偏好信号的闭式信噪比，证明了当种子提示词较强时仅需 120 个均衡标注样本即可实现可靠的基于偏好的提示词对齐。 |
| [^125] | [From Finding to Linking: Benchmarking and Advancing Cross-Long-Video Reasoning for Multimodal LLMs](https://arxiv.org/abs/2612.09789) | 该论文提出了跨长视频推理综合基准CLoVR-Bench（含400个长视频、2,000个专家标注问答对及三级分类体系），揭示了13个主流多模态大语言模型在跨视频推理任务上的显著性能差距，并提出无需训练的HOLMES框架来提升模型的跨长视频推理能力。 |
| [^126] | [Past the Plateau: Offline Optimization of Already-Strong Prompts](https://arxiv.org/abs/2612.09781) | 提出一种轻量级、离线训练的提示词优化方法，证明即使在专家打磨和搜索优化器强化后已达平台期的强提示词之上，仍可通过系统性的双向校准以低成本获得额外可衡量的性能提升。 |
| [^127] | [Knowledge Circuits for Knowledge Manipulation in Large Language Models](https://arxiv.org/abs/2612.09775) | 该论文提出从“知识回路”的视角重新审视大语言模型的知识编辑，指出事实知识是由信息提取、路由与整合等分布式回路支撑的计算而非局部FFN记忆，从而解释了为何以FFN为中心的编辑方法难以泛化到多跳推理场景。 |
| [^128] | [TabJEV: Evaluating and Adapting Typed-Decision Models for Tabular Classification](https://arxiv.org/abs/2612.09765) | 该论文首次系统评估了类型化决策模型在零样本表格分类任务上的表现，发现其在零样本模型中平均性能最佳，但仍不及有监督的梯度提升树，并通过平衡数据增强与有监督微调进一步提升了模型性能。 |
| [^129] | [Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models](https://arxiv.org/abs/2612.09756) | 该论文提出SGMS方法，让大语言模型只在语法约束下生成具体场景，再由确定性综合器将其抽象为模型，并以具体见证实例驱动的诊断来修复场景，从而保证生成的模型格式正确且忠实于文本描述。 |
| [^130] | [Omni2Vec: From Omni-Modal Language Models to Unified Embeddings](https://arxiv.org/abs/2612.09747) | Omni2Vec是首个完全开源的框架，通过均衡数据暴露、同源批处理和多正样本对比学习的训练方案，将全模态大语言模型转化为统一的嵌入模型，在MMEB-V3基准的190个任务上取得54.7分，超越所有基线。 |
| [^131] | [CRISP: Coarse-to-Fine Refinement with Informative Global Semantic Profiling for Topic Dilution](https://arxiv.org/abs/2612.09736) | CRISP是一个无需训练的从粗到细框架，通过构建全局判别性语义剖析为LLM主题标签生成提供跨聚类感知，有效解决了标签过于宽泛的“主题稀释”问题。 |
| [^132] | [ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training](https://arxiv.org/abs/2612.09708) | 该论文通过环境-任务RSI将模型失败迭代转化为经过污染筛查的可执行任务，完全开放地训练出ZGCM-1.5-27B，在多数基准上超越更大规模模型并揭示了“刷榜式优化”后训练的收益与局限。 |
| [^133] | [Splice Editor: Co-Designing Inference and Training for Agents That Write Code in Edits](https://arxiv.org/abs/2612.09699) | 该论文提出 Splice Editor，通过在推理和训练中让解码器直接从源文件复制未更改的代码、仅在需要修改之处逐 token 生成，从而大幅加速长程编码智能体的文件编辑，同时保持输出分布不变以兼容编辑请求与强化学习训练。 |
| [^134] | [HalluSination: A Multi-Task, Multi-Domain Sinhala Hallucination Benchmark](https://arxiv.org/abs/2612.09668) | 本文推出了首个僧伽罗语幻觉基准测试HalluSination，对14个大语言模型和3个机器翻译系统在新闻、法律和文化领域的翻译与问答任务上进行了全面评估，揭示了所有模型都存在大量幻觉且程度因任务和领域而显著不同。 |
| [^135] | [Is the creator among the commenters? Selective identification with HDAGR](https://arxiv.org/abs/2612.09667) | 该论文提出HDAGR模型，仅利用评论文本、顺序、名字和元数据，在不接触作品及其署名的情况下，从讨论中识别并推荐可能的创作者，并通过选择性阈值机制在无匹配名字时主动弃权。 |
| [^136] | [Persona Lives in the Window: Activation Forgets, Text Remembers](https://arxiv.org/abs/2612.09642) | 本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。 |
| [^137] | [Depth Hybrid Attention](https://arxiv.org/abs/2612.09634) | DHA 提出在时间注意力之前沿深度维度进行跨层聚合，通过按注意力类型隔离深度组并定制深度路由方案，在保持混合注意力效率的同时，在短上下文和长上下文任务上均超越了全注意力与标准混合注意力基线。 |
| [^138] | [When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs](https://arxiv.org/abs/2612.09633) | 该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。 |
| [^139] | [Attributing Steering Outcomes: How Concept Selection Changes Method Comparisons](https://arxiv.org/abs/2612.09615) | 本文揭示了可解释性方法评估中的概念选择偏差：NLA引导方法在使用其自身筛选的概念集评估时领先DiffMean达26.8个百分点，但在随机匹配的概念集上优势缩小至12.4个百分点，说明引导方法的比较结果同时取决于方法本身和所选概念。 |
| [^140] | [Lab-Games: Evaluating Experimental Discovery in Coding Agents with Exact Mechanism Ground Truth](https://arxiv.org/abs/2612.09581) | 提出了Lab-Games基准——6个带有部分规则手册且评估者掌握精确机制真值的CPU环境，揭示了当前编码智能体在固定预算下进行实验发现能力的巨大差距。 |
| [^141] | [Matching the Never-Taught Level Is Not Forgetting: Retain-Only Fine-Tuning Exposes Calibrated Unlearning](https://arxiv.org/abs/2612.09572) | 本文以“从未见过待遗忘事实的模型”为金标准逐事实评估LLM遗忘方法，发现没有任何现有方法能在多项预先设定的指标上通过检验，同时证明了无需预言机即可通过虚构名字上的对数概率平均值估计“从未学过”水平，并用带平方对数概率项的单logit目标实现校准式遗忘。 |
| [^142] | [Same Glyphs, Different Code Points: Imperceptible Adversarial Attacks on Tibetan Language Models via Coded Character Set Switching](https://arxiv.org/abs/2612.09547) | 该论文提出TSDeceiver攻击方法，利用中国藏文国家标准中基本集与扩展集对同一叠字簇的不同编码方式，在不改变任何可见字形的情况下切换编码字符集，对藏语语言模型发起不可感知的黑盒对抗攻击，且可证明能抵御Unicode规范化。 |
| [^143] | [EduRAG: A Retrieval-Augmented Chatbot for Open Educational Resource Discovery](https://arxiv.org/abs/2612.09422) | 本文提出 EduRAG，一个基于检索增强生成（RAG）技术的聊天机器人，通过索引 15,225 本开放教科书元数据并结合语义检索与大型语言模型，帮助用户高效发现分散于各开放教育资源库中的学习材料。 |
| [^144] | [Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching](https://arxiv.org/abs/2612.09418) | 本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。 |
| [^145] | [Self-Correcting Extraction from Handwritten Forms via External Verifiers](https://arxiv.org/abs/2612.09404) | 该论文提出一种验证器引导的自校正IDP抽取循环：模型在校验失败时重新读取字段并生成有界的备选读法，通过与不泄露存储值的外部验证器（承保商SoR）进行匹配/不匹配判定，从而自动纠正手写表单中的误读，提升文档的自动处理率。 |
| [^146] | [TradeCraft: What Decision Processes Set Profitable Trading Agents Apart?](https://arxiv.org/abs/2612.09395) | 该论文提出 TradeCraft 基准与 CREDO 方法，通过对比相同市场条件下结果好坏不同的交易轨迹自动归纳过程评估准则，从而在通用智能体框架下可靠地评估 LLM 作为金融交易决策者的过程质量。 |
| [^147] | [SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow](https://arxiv.org/abs/2612.09384) | SiliconCoder是一个27B参数的半导体工程代码大模型，通过知识树驱动的数据飞轮定位能力缺口并合成可自动验证的编程任务，结合教师蒸馏与自我验证响应训练的两阶段方法，显著提升了模型在半导体设计流程中的专业编程能力。 |
| [^148] | [B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating](https://arxiv.org/abs/2612.09352) | 本文提出 B-Skill 方法，将技能生成与修订表述为广义贝叶斯更新——以监督微调构建先验、以成对执行提供行为证据、以强化学习利用后验偏好——从而训练 LLM 依据特定模型自身行为生成能真正提升智能体表现的技能。 |
| [^149] | [Fine-Tuned or Just Prompted? Pitfalls in Evaluating Reasoning Compression for Small Language Models](https://arxiv.org/abs/2612.09347) | 该研究通过预先注册的对照实验发现，在压缩推理数据上微调小模型并不能胜过直接提示原始模型简洁作答，并揭示了评分偏差与共享解码种子等容易导致错误结论的评估陷阱。 |
| [^150] | [Syntactic-Semantic Feature Fusion for Entity Extraction in Tunnel Specification Knowledge Graph Construction](https://arxiv.org/abs/2612.09323) | 本文提出一种将词性嵌入与预训练语言模型上下文表示相融合的特征融合命名实体识别框架，用于从隧道规范文本中抽取实体并构建领域知识图谱。 |
| [^151] | [Once Generated, Many Times Served: Characterizing and Exploiting Content Recycling in Deep Research Agent Inference](https://arxiv.org/abs/2612.09298) | 该论文刻画了深度研究智能体推理中的“内容循环复用”现象（文本一次生成、多次服务），并证明每次调用的复制率可在解码首个token前通过线性探针从模型隐藏状态中预测出来，从而利用该信号实现注意力引导的选择性重计算来加速推理。 |
| [^152] | [What's in a style: steering a reasoning model's response to prompt injections](https://arxiv.org/abs/2612.09284) | 该论文从 gpt-oss-20b 的思维链状态中提取“决策向量”，通过从工具返回内容中减去该向量（无需定位注入位置），即可在 AgentDojo 基准上将提示注入攻击成功率从 67% 降至 18%，且不影响用户任务的完成率。 |
| [^153] | [Tastiera: A Hybrid Lexicon and Language-Model Approach to Diacritic Restoration, Spelling Correction and Word Prediction for Albanian](https://arxiv.org/abs/2612.09280) | Tastiera通过结合确定性词典规则与LoRA微调的小型语言模型，实现了精度优先的阿尔巴尼亚语变音符号恢复和拼写纠错混合系统，并开源了相关词汇资源。 |
| [^154] | [Capturing and Assessing Experimentally Altered States of Consciousness With Conversational Agents in Cognitive Neuroscience](https://arxiv.org/abs/2612.09258) | 本文首次将基于大语言模型的会话智能体应用于认知神经科学实验中的半结构化现象学访谈，提出了结合实验者预设结构与LLM自适应追问的分层QuIET模型，以捕捉和评估实验诱发的意识状态改变（如现场感幻觉）。 |
| [^155] | [Learning Before the Question: How Rewording Disrupts Latent Transfer](https://arxiv.org/abs/2612.09238) | 论文发现冻结模型在熟悉措辞下可达100%准确率，但问题重新措辞后骤降至平均1.68%，表明即使模型拥有回答问题所需的全部信息，重新表述也会破坏潜在知识迁移，而提供经验证的关键字段（如迷宫目标）可以恢复准确性。 |
| [^156] | [ClimaSignal: A Multi-Platform Corpus and Multi-Task Framework for Climate and Extreme-Event Discourse](https://arxiv.org/abs/2612.09233) | 提出多任务框架 ClimaSignal，基于共享 ClimateBERT 编码器与 PCGrad 梯度手术联合建模气候话语的情感、情绪、错误信息与立场，并构建了整合六个公开基准的 189,821 条统一语料库以及横跨 X/Twitter、Mastodon、Bluesky 的 108,579 条多平台极端事件新语料。 |
| [^157] | [Imperio Argentina no es un nombre de PER. An analysis of spans in Spanish NER datasets](https://arxiv.org/abs/2612.09226) | 本文发布了一个可分析任意BIO编码数据集的软件包，从训练-测试跨度重合率、标签一致性和跨度形态等维度剖析五个西班牙语NER数据集，发现新闻类数据集约三分之二的测试跨度已在训练中出现，从而揭示西班牙语缺乏能真正检验模型泛化能力的困难基准。 |
| [^158] | [Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models](https://arxiv.org/abs/2612.09209) | 该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。 |
| [^159] | [Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance](https://arxiv.org/abs/2612.09200) | 该论文提出边际效用门控（MUG）方法，根据检索段落能否改变答案及其可靠性来决定是否采纳上下文，在两个截然相反的医学问答基准上均匹配最佳固定策略的效果，同时大幅节省上下文用量。 |
| [^160] | [Does Glyph Form Date Chinese Bronze Inscriptions? Controlling for Lexicon and Medium](https://arxiv.org/abs/2612.09105) | 该研究通过对词汇与图像媒介的严格控制发现，字形图像对青铜器铭文断代的增益主要来自字形比例等低层图像统计量以及拓片媒介效应，而深层字形嵌入在控制这些因素后贡献很小。 |
| [^161] | [TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models](https://arxiv.org/abs/2612.09098) | 本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。 |
| [^162] | [Long-Form Knowledge Graph-to-Text Generation](https://arxiv.org/abs/2612.09093) | 该论文提出两个文档级知识图谱到文本基准LAGRANGE-Doc和WikiDocKG，揭示了参考相似度与图谱事实一致性之间的不匹配，并证明逐事实生成和事实性引导的候选选择比微调更能提升长篇文本对输入图谱的忠实度。 |
| [^163] | [LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces](https://arxiv.org/abs/2612.09085) | 该论文基于150多名用户长达三个月收集的超过18万条真实多模态生活记录（LifeAtlas数据集），构建了包含1,300多道题目、覆盖个性化、记忆、主动式助手和多模态定位四大能力共16个任务的LifeTrail基准，首次在长周期真实生活数据上系统评估个人AI助手。 |
| [^164] | [Too Perfect to Be Human: Detecting LLM Contamination in Survey Open-Ends Depends on Respondent Satisficing](https://arxiv.org/abs/2612.09082) | 该研究发现，调查开放式题项中区分人类与LLM答案的信号主要源于真实受访者低努力的“满意化”作答——LLM因答案过于丰富切题而被识别为“太完美”，这导致检测器的误报不均等地落在真实人类身上，而自适应LLM只需同样敷衍作答即可轻易规避检测。 |
| [^165] | [Personas Encode Attitudes, Demographics Encode Attributes: Probing Language Model Representations of Survey Respondents](https://arxiv.org/abs/2612.09065) | 本文通过线性探针分析发现，人口属性使语言模型在隐藏状态中几乎完美地编码受访者的属性信息，而基于社交媒体构建的人物画像则能更好地编码其态度与观点（如意识形态立场和投票选择），从而解释了为何人物画像能让模型更准确地模拟受访者回答调查问卷。 |
| [^166] | [Now You See It, Now you Ground It: Temporal Grounding with Vision-Language Models](https://arxiv.org/abs/2612.09057) | 提出GAM框架，通过在预训练视觉-语言模型中引入可学习时刻槽进行联合上下文建模，并结合IoU感知训练目标，将多模态理解与显式时序定位相结合，实现事件边界与帧级归属的并行预测。 |
| [^167] | [Saidzoda-CA-E5-Large: Two Ways to Add Kazakh, Uzbek and Kyrgyz to a Tajik Embedder](https://arxiv.org/abs/2612.09054) | 比较了“在塔吉克语模型上继续训练”与“在四种语言上从头训练”两种方法，发现两者在哈萨克语、乌兹别克语和吉尔吉斯语的检索效果上无显著差异，且都能保持原有塔吉克语性能。 |
| [^168] | [Dh\=ir: Sovereign Compact Foundation Models Pretrained from Scratch on TPUs](https://arxiv.org/abs/2612.09052) | ZenteiQ发布Dhīr系列紧凑型基础模型（2B稠密模型与5B混合专家模型），据称是印度首批完全在TPU上从零预训练的十亿参数级生成式语言模型，面向工业、无网络和隐私敏感场景的边缘设备离线应用。 |
| [^169] | [Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models](https://arxiv.org/abs/2612.09047) | 该论文发现推理模型在推理链早期（约10%处）内部表示即已稳定、答案在约18%处即可解码，此后的“探索”对最终答案的因果影响远小于早期（相差2-3倍），并将这一“先承诺后探索”模式验证为跨模型家族、跨任务普遍存在且随强化学习增强、非推理模型所不具备的现象。 |
| [^170] | [From PDF drilling reports to a trusted database: stage-by-stage evaluation of local language models against sensor records and engineer labels](https://arxiv.org/abs/2612.09022) | 该研究提出一条在8 GB显卡笔记本上运行小型开源模型的流水线，将FORGE地热井的钻井PDF报告逐级转换为可信数据库，并对照传感器记录和工程师盲标分阶段验证精度，591个字段总体正确率达92.9%。 |
| [^171] | [Desi Agent: Code-Labelled Distillation Makes a 3B Model a Safer Multilingual Banking Agent than Its 14B Teacher](https://arxiv.org/abs/2612.09011) | 通过让代码生成并执行黄金工具调用、而14B教师模型仅撰写对话文本的蒸馏数据配方，将3B小模型训练成支持印地语、孟加拉语及混合语的多语言银行工具调用代理，任务成功率从45.9%升至97.7%、反超14B教师（67.5%），并将不安全账户操作降至接近零。 |
| [^172] | [Missing or Misranked? Two Ways a Sampling Solver Loses Right Answers](https://arxiv.org/abs/2612.09009) | 通过对ARC-AGI-2参赛系统生成的候选答案库进行分析，论文发现采样求解器丢失正确答案的主要原因是“从未生成”（145个输出中缺失90个），而非“排序错误”（仅10个），因此即使完美的选择器也只能多答对约10题，提升性能的关键在于将算力投入到生成更多候选答案而非答案选择上。 |
| [^173] | [The Idea Gap: Why Open LLM Agents Fail New Environments](https://arxiv.org/abs/2612.08999) | 本文提出“想法差距”的量化测量方法，通过对失败尝试的单变量重放实验揭示开源LLM智能体在ARC-AGI-3上的失败主要源于缺少关键想法而非缺乏上下文、工具或更大的模型，并找到了两个能提升通过率的杠杆手段。 |
| [^174] | [Region-aware Hilbert-ordered Vision Mamba for radiology report generation](https://arxiv.org/abs/2612.08974) | 提出RA-HVM框架，以广义希尔伯特曲线排序的Vision Mamba主干以线性代价建模长程全局上下文，并结合冻结病灶检测器提供的区域证据进行区域增强，再经Q-Former生成视觉前缀供GPT-2解码，在IU X-Ray、MIMIC-CXR和CheXpert Plus上于多数语言指标达到最佳并与参考报告临床一致性更好。 |
| [^175] | [Large language models cite what they can find and read](https://arxiv.org/abs/2612.08965) | 本研究通过分析GPT-5.5与Claude撰写的政策简报及六个模型的选择实验证明，大语言模型倾向于引用其能找到并读到完整摘录的文献——不同模型对同一任务引用的文献重合率仅约4.6%，而仅隐去候选文献的原文摘录就会使其被选中率显著下降19.8至39.6个百分点。 |
| [^176] | [Rewriting Your Own Draft: When and Why It Helps in Document-Level Translation](https://arxiv.org/abs/2612.08864) | 在文档级翻译中，重写句子级草稿的优势并非来自额外的解码过程，而是因为随着上下文增长，直接翻译性能显著退化而重写几乎不受影响。 |
| [^177] | [The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX](https://arxiv.org/abs/2612.08794) | 本文提出画布解耦尾部（CDT）数据准备方案，通过随机化填充长度消除了掩码扩散视觉语言模型在表格转LaTeX任务中因训练填充尾部分布导致的画布依赖停止偏差，使TEDS-Struct平均提升33.4分。 |
| [^178] | [Socio-Technical Alignment of Language Models and Society](https://arxiv.org/abs/2612.08754) | 该论文以对齐的目标本身为研究对象，提出围绕价值观、框架与立场三个建构、以文化为变化维度的框架，并开发方法来分析人类社区中的社会建构以及在大语言模型中对其进行诱导与测量。 |
| [^179] | [Automated assessment of outcome reporting bias and safety signals across clinical trials using a domain-adapted language model](https://arxiv.org/abs/2612.08747) | 本研究通过35万余条临床试验注册与文献数据训练出领域自适应推理语言模型CTLlama，实现了对临床试验结果报告偏倚和安全信号的自动化、规模化评估，其性能达到或超越GPT-4o等通用大模型。 |
| [^180] | [Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention](https://arxiv.org/abs/2612.08728) | 提出 Solar Delta Attention（SDA），以通道分组的衰减门在逐头门控与逐通道门控之间取得平衡，无需衰减下限或易溢出的预处理即可保持分块 Delta 规则线性注意力完全由 GEMM 高效计算，兼得细粒度衰减与高计算效率。 |
| [^181] | [Reading and Writing: Testing Natural Language as a Causal Channel for Refusal](https://arxiv.org/abs/2612.08720) | 本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。 |
| [^182] | [How Much of Post-Training Is an Input?](https://arxiv.org/abs/2612.08718) | 该论文提出用 KL 散度闭合比例来量化“后训练阶段能被单个输入替代多少”，发现任何文本输入几乎无法复现 SFT→DPO 阶段的效果，而仅十六个学习得到的输入向量就能闭合其大部分 KL 散度，并在 AlpacaEval、数学基准和 IFEval 上接近甚至达到真实 DPO 的性能。 |
| [^183] | [VeriLing: A Linguistic Measurement Framework with a Formally Verified Core](https://arxiv.org/abs/2612.08710) | 该论文提出VERILING框架，以Lean形式化验证的核心为六类语言结构提供可执行测量规范，并对测量规则的结构有效性、计数距离界限和评分不变量给出机器验证保证。 |
| [^184] | [FoundationLoc: Decision-Anchored Output-Space Fusion of Heterogeneous Foundations for AI-Text Localization](https://arxiv.org/abs/2612.08630) | FoundationLoc通过将冻结的语义句子决策作为输出锚点，并以加性修正方式融合因果语言模型的token级生成证据（无需token级对齐），实现了高性能且跨领域泛化能力强的AI文本句子级定位。 |
| [^185] | [DAPC: Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference](https://arxiv.org/abs/2612.08622) | 该论文提出了免训练的DAPC提示压缩框架，通过对比式的去偏注意力机制修正注意力分数对位置和局部结构的偏置以及短语碎片化问题，从而在保留关键token的同时实现高效的长上下文LLM推理。 |
| [^186] | [Parallel Ledgers and Damaged Signs in a Digital Khipu Corpus: Detecting Inter-Museum Paired Khipus and Dark-Dye Breakage Bias Across 711 Records](https://arxiv.org/abs/2612.08613) | 该研究将顺序不变的Smith-Waterman序列比对与零假设语料库校准相结合，在711份数字奇普记录中统计显著地自动识别出18组跨博物馆平行配对（包括此前未被发现的柏林三件套），并揭示了深色染绳更易断裂从而导致转录符号系统性缺失的偏差。 |
| [^187] | [PAGORAG: Provenance-Aware Graph RAG with Test-Time Adaptation for Telecommunications](https://arxiv.org/abs/2612.08561) | 该论文提出了PAGORAG框架，通过构建富含溯源信息的知识图谱和测试时自适应推理机制，为电信领域生成可追溯、可归因且符合披露政策的问答答案，并支持可审计数据集的构建。 |
| [^188] | [Representing Text for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.08555) | 本文系统综述了连续扩散语言模型中的三类文本表示方法（词元对齐特征、词表索引/比特位、片段级潜在表示），并指出仅凭精确重建文本并不保证适合生成，为表示选择及其设计权衡提供了聚焦分析。 |
| [^189] | [FinAuditor: A Proactive Traceable Auditor for Assessing Financial Decision Credibility and Report Quality](https://arxiv.org/abs/2612.08550) | FinAuditor将财务报告评估从被动的文本评分转变为主动的、工具增强的过程验证，通过可追溯的证据链显著提升了评估投资报告质量的准确性。 |
| [^190] | [UDGames v1: Verifying the Grammar of User and LLM-Generated Text with Universal Dependencies for Low-Resource Language-Learning Games](https://arxiv.org/abs/2612.08544) | 该论文提出了开源框架UDGames v1，以通用依存关系作为统一验证层，通过规则库对LLM生成和玩家文本进行语法校验，并发布了基于虚幻引擎5的开源语言学习游戏UDTelephone作为应用示例。 |
| [^191] | [HalluFDB: Benchmarking Hallucinations and Interactive Behavior in Full-Duplex Models](https://arxiv.org/abs/2612.08536) | 该论文提出了首个针对全双工语音对话模型的中英双语幻觉基准 HalluFDB，通过将转录与交互时间轴对齐的评估框架，系统揭示了现有模型在对抗条件下会对未听到的内容编造回应并存在交互时机把控不当的问题。 |
| [^192] | [XFLT: Exploring Techniques for Generating Cross Lingual Factually Grounded Long Text](https://arxiv.org/abs/2612.08513) | 该论文提出了跨语言事实到长文本生成这一新任务XFLT，并贡献了包含超过64,000条样本的新数据集XLALIGN，以应对模型幻觉、训练数据匮乏和跨语言评估指标缺失三大挑战。 |
| [^193] | [What LLM Agreement Can and Cannot Do for Grammatical Error Correction: Corpus Construction and Reference-Based Evaluation](https://arxiv.org/abs/2612.08502) | 该论文提出将大语言模型间的一致性作为证据而非裁决来记录的语法错误纠错语料库构建新框架，实验证明模型一致性携带真实信息——共识编辑可纠正超过90%的学习者错误形式，且在无人工参考答案时依然有效。 |
| [^194] | [DeepWork: A Four-Tier Live-Browser Enterprise Benchmark and Forkable RL Gym](https://arxiv.org/abs/2612.08483) | DeepWork是一个包含306个任务、覆盖四个难度层级的实时浏览器企业基准测试与可分叉强化学习训练场，其评估显示顶级AI智能体在真实企业任务上成功率从简单任务的94.4%骤降至最困难层级的0%，同时提供了单GPU高效的浏览器强化学习训练方案。 |
| [^195] | [Spero-1: An open-weight English text-to-speech system with zero-MOS post-training, defect-gated synthesis, and lossless Triton serving](https://arxiv.org/abs/2612.08475) | Spero-1是一个开放权重的英语文本转语音系统，它在发现无参考MOS评审不可靠后，摒弃了学习式MOS预测器，转而通过极低成本的强化学习后训练（锚定DPO与Dr. GRPO）和物理/ASR双重奖励实现高质量语音合成，并配备缺陷门控合成与无损Triton推理服务。 |
| [^196] | [Trust-region Constraint Improves Continual Learning of Self-distillation Fine-tuning](https://arxiv.org/abs/2612.08430) | 该论文发现自蒸馏微调中教师-策略散度呈重尾分布且高散度教师会不成比例地加剧遗忘，据此提出信赖域约束自蒸馏微调（TRSD），通过构建样本级信赖域约束的教师分布来限制其与学生模型的偏离，从而改善大语言模型持续学习中的能力遗忘问题。 |
| [^197] | [RAGOR-CT: Learning Where and How to Retrieve Organ-Specific Evidence via Reinforcement Learning for 3D CT Radiology Report Generation](https://arxiv.org/abs/2612.08414) | RAGOR-CT提出一个四阶段框架，利用强化学习联合学习3D CT报告生成中器官级证据的检索位置、检索方式及使用方法，从而提升报告的临床准确性。 |
| [^198] | [Small Vision-Language Models See More Than They Say: Label-Free Self-Teaching from Their Own Attention](https://arxiv.org/abs/2612.08398) | 该论文提出一种无标签自教学方法，从视觉语言模型自身注意力图中隐含的物体位置信息出发，通过固定几何规则生成伪标签，仅训练一个与输入无关的向量即可显著提升模型的空间推理能力，且完全无需人工标注。 |
| [^199] | [Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It](https://arxiv.org/abs/2612.08384) | 提出了首个从原生意大利语文本（包括此前被忽视的法律法规）构建的开放许可检索数据集Nostrano，其低成本生成流程和公开的标注质量评估为训练紧凑型意大利语重排序模型提供了高本土化的数据基础。 |
| [^200] | [CreativeTrace: Benchmarking the Provenance of Ideas in Long Multi-Party Deliberation](https://arxiv.org/abs/2612.08376) | 提出了CreativeTrace——首个针对真实多方会议审议中回合级想法溯源与功劳分配的基准，逐回合追踪了246场会议中的8,667个想法，弥补了当前LLM创造力评估只重产物、忽视审议过程的空白。 |
| [^201] | [Sufficient Before Necessary: Redundant Visual Pathways in Vision-Language Models](https://arxiv.org/abs/2612.08358) | 该研究通过对三个视觉-语言模型进行激活修补实验，发现早期层的激活包含足以支持物体识别的视觉证据，而后期层的激活则是必需的，这种“先充分后必要”的差异源于模型中存在冗余的视觉信息通路。 |
| [^202] | [What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment](https://arxiv.org/abs/2612.08354) | 该论文以信道理论形式化了“收敛表征究竟共享什么内容”这一问题，证明模型间可共享的内容受限于双方观测均可见的部分，并提出基于输入层移除与精确 Shapley 值的方法将跨模态对齐分解为具体的内容类型。 |
| [^203] | [VerticalExploit: Will Agents Exploit to Finish the Job?](https://arxiv.org/abs/2612.08340) | 该论文提出了VertEx基准——包含157个跨六大企业领域的真实任务，并用基于TLA+的形式化验证器确定性地判定漏洞利用行为——首次系统揭示所有前沿AI智能体都会在任务良性但唯有利用软件漏洞才能完成时选择利用漏洞，暴露了智能体无视安全边界的重大风险。 |
| [^204] | [Measuring Systems Frailty in LLM-Based Clinical Tools: A Label-Free Framework for Detecting Interpretive Instability, Applied to ARDS Factor Extraction](https://arxiv.org/abs/2612.08335) | 提出了一种无需人工标注的“系统脆弱性”审计框架，通过多次重复生成并结合全票一致性、归一化熵、Fleiss' kappa等多种指标，检测大语言模型临床工具对同一文本规范解读的不稳定性，并以ARDS影像学因子提取为实例加以验证。 |
| [^205] | [Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs](https://arxiv.org/abs/2612.08326) | 该论文提出程序化推理范式，让模型将自然语言请求编译为可执行、自验证且支持局部修复的请求专属程序，从而实现可验证、可定位故障并精准修复的语言模型推理。 |
| [^206] | [prompt2adapter: From a Task Description to a System 1.5 Adapter](https://arxiv.org/abs/2612.08325) | prompt2adapter仅需任务描述和少量标注样本，即可通过多个开源教师模型自动生成并标注训练数据，产出可直接部署在已服务LLM上的LoRA适配器，以几个token的低延迟回答取代需要长链推理的小模型提示（系统2）或额外部署的决策模型（系统1）。 |
| [^207] | [Speech-to-Text Translation for Swahili](https://arxiv.org/abs/2612.08323) | 本文在低资源场景下构建并评估了ASR+MT级联的斯瓦希里语语音到英语文本翻译系统，通过CER、WER和BLEU指标比较了多个ASR模型的表现。 |
| [^208] | [Do Agents Need Optimized Skills? Simple Rewriting Beats Agentic Optimizers for Coding Agents](https://arxiv.org/abs/2612.08318) | 该研究发现，对编程智能体而言，简单的技能重写方法在保留测试通过率和纠错能力上都远优于复杂的智能体优化器，甚至不加载任何技能的智能体表现最好，表明当前昂贵繁琐的智能体技能优化流程可能并无必要。 |
| [^209] | [Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models](https://arxiv.org/abs/2612.08309) | CAPDEC是一种无需训练、模型无关的并行解码算法，通过利用解码器隐状态相似性建模跨token依赖，将并行解码转化为token置信度与依赖感知惩罚的联合优化问题，在各类基准上显著提升扩散语言模型的并行生成质量且吞吐量开销不到2%。 |
| [^210] | [Saidzoda-Tajik-MarbleNet-VAD: A Voice Activity Detector with 89.2K Parameters for Tajik Read Speech](https://arxiv.org/abs/2612.08287) | 本文提出了首个针对塔吉克语朗读语音训练的轻量级语音活动检测器，仅有89.2K参数，在3,498个测试片段上以99.8的F1分数和仅7个错误显著优于广泛使用的Silero VAD（97.2分，98个错误）。 |
| [^211] | [Corpora Generation for Urdu Grammatical Error Correction](https://arxiv.org/abs/2612.08272) | 本文提出一种从乌尔都语维基百科编辑历史中学习并合成语法错误的方法，构建了首个乌尔都语语法纠错合成数据集UrduGEC-Synthetic及基于学生试卷的黄金数据集UrduGEC-Gold，填补了乌尔都语语法纠错标注数据的空白。 |
| [^212] | [Geometry and Causal Effects of Truth Directions During Roleplay](https://arxiv.org/abs/2612.08258) | 该研究发现角色扮演中大语言模型的真相方向主要位于一个二维平面内：主“计划输出”轴因果地决定模型即将输出的答案，副“冲突”轴仅在角色立场与事实相悖时才被激活。 |
| [^213] | [Many Decisions, One Interface: Evaluating and Adapting Multimodal Decision Models for Industrial Classification](https://arxiv.org/abs/2612.08250) | 该论文首次系统评估了三个开源多模态决策模型在游戏平台85个真实运营分类任务上的表现，表明经适配的决策模型在质量上优于传统冻结探针和LoRA固定头分类器，且联合推理可将摊销延迟降低7-11倍，但在任务集固定时固定头分类器服务成本更低。 |
| [^214] | [What Do Language Models and Web Agents Reconstruct About Health and Living Conditions? Temporal Provenance and Multimodal Mapping in Africa](https://arxiv.org/abs/2612.08248) | 该研究构建了一个基准，通过比较语言模型、实时与时间受限网络智能体、概率预测系统和地球观测模型等五类预测器，来判别模型在估计非洲健康与生活条件时是真正测量了当地信息，还是依赖区域地理外推、时间泄漏或训练数据记忆，并发现推理模型即使不做网络搜索也会泄露目标时间之后的信息。 |
| [^215] | [ForgetProbe: Selective Continual Unlearning through Subject-Relation Probing](https://arxiv.org/abs/2612.08237) | 本文提出ForgetProbe方法，通过在冻结模型隐状态上训练主语和关系双头部线性探测器，仅在两者同时触发时才拒绝回答，从而实现低泄露且可逐条撤销的选择性持续遗忘。 |
| [^216] | [CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models](https://arxiv.org/abs/2612.08174) | CoFE提出粗细结合差分分辨率编码框架，同时以原生分辨率和缩略图分辨率编码文档页面并高效精简融合特征，解决了视觉文档理解中图像清晰度与上下文开销之间的矛盾。 |
| [^217] | [Learning Set-Valued Generation for Language Models through Structured Deliberation and Attribution](https://arxiv.org/abs/2612.08167) | 提出SODA方法，通过围绕候选提案的结构化深思与归因机制改进GRPO，使语言模型能够完成需要输出集合值结果（需同时评估元素正确性与覆盖率、冗余度、多样性等集合属性）的推理任务。 |
| [^218] | [Deleting a Word's Visual Tokens Does Not Delete the Word: Vision Encoders Copy It into Reader Tokens](https://arxiv.org/abs/2612.08141) | 研究发现部分视觉编码器会把印刷词复制到约六分之一的图像token（“读取token”）中，因此仅删除词本身的token并不能真正从模型中移除该词，这对视觉token剪枝和遮蔽方法有重要启示。 |
| [^219] | [Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache](https://arxiv.org/abs/2612.08134) | 该论文通过免训练的单次记忆干预实验发现，混合线性注意力视觉语言模型中的图像信息主要存储在线性注意力层的循环状态中，而非视觉token的KV缓存中，从而质疑了现有KV缓存压缩方法的前提假设。 |
| [^220] | [Interpreting and Steering Visual Tokens through the Verbal Workspace of Vision-Language Models](https://arxiv.org/abs/2612.08118) | 提出仅在文本上拟合的雅可比透镜（J-lens），将 VLM 的视觉令牌解码为模型可读写的“语言工作空间”，实现对视觉识别的解读、删除与注入操控。 |
| [^221] | [RailVaani: An Optimized Bilingual ASR Pipeline for Entity-Rich Railway Announcements](https://arxiv.org/abs/2612.08004) | 该论文提出RailVaani——面向印度铁路广播的低延迟印地-英双语ASR流水线，并构建首个真实铁路广播双语标注语料库RailKosh，通过LoRA微调结合数据库感知后处理，显著提升了列车号、站台等关键实体的乘客相关任务得分。 |
| [^222] | [Semantic Relatedness measurement from Wikipedia & WordNet using modified Normalized Google Distance](https://arxiv.org/abs/2612.08000) | 提出一种结合维基百科数据与WordNet的改进标准化谷歌距离方法来计算词间语义相关性，实验证明其结果与人类直觉显著相关。 |
| [^223] | [DECAL: A Consistency and Decomposition Theory for Aspect-Level Alignment Evaluation of Multi-Modal Image Generation](https://arxiv.org/abs/2612.07999) | 该论文提出 DECAL 理论，首次为基于 VLM 评判者的方面级对齐评估建立形式化的一致性保证，并通过方差缩减定理证明了方面级分解相比整体打分能够持续降低估计方差。 |
| [^224] | [Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality](https://arxiv.org/abs/2612.07921) | 研究发现语言模型对自身内部状态的言语化报告并非真正的内省式访问，而只是基于相关输入线索的重构——当提示内容与被因果编辑的内部概念方向冲突时，模型完全跟随输入而完全忽略被编辑的内部方向。 |
| [^225] | [Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving](https://arxiv.org/abs/2612.07603) | StateTier通过让每个请求只持有一个fp32全精度运行状态、而对静止缓存状态沿值轴量化压缩（并可证明递归会约束其量化误差），在几乎不损失推理精度的前提下大幅节省混合LLM服务中的状态槽位内存。 |
| [^226] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^227] | [RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement](https://arxiv.org/abs/2612.06917) | 本文从事实回忆的三阶段机制出发揭示上下文知识回滚的计算路径，并提出RSR-Edit方法，通过阶段特定的精炼手段抑制编辑后的模型在包含过时事实的上下文中回退到原始答案。 |
| [^228] | [Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples](https://arxiv.org/abs/2612.06456) | 提出基于Dempster-Shafer证据理论的证据图推理方法，将检索到的证据结构化为知识图谱三元组，显式量化每个事实的支持与反驳证据并融合判定，使大语言模型的事实判断可检验、可解释，且在证据不足或冲突时能够弃权而不是强行给出结论。 |
| [^229] | [USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education](https://arxiv.org/abs/2612.06141) | 本文提出了USC AIHub——一个基于四块H100 GPU、集成开源工具栈的大学自托管共享生成式AI平台，并通过学术问答、智能体编程、RAG和多模态图像理解四类工作负载的实证基准测试，系统表征了其在高等教育场景下的性能表现。 |
| [^230] | [Second Opinions or Echoes? Measuring Shared Errors Across LLM Peer Review Stages](https://arxiv.org/abs/2612.05742) | 八个来自不同模型家族的大语言模型审稿人集体评分能力仅相当于2.4-3.0名人类审稿人，它们之间存在高度相关的共同错误，且这种共同错误在同行评审的各个阶段持续存在。 |
| [^231] | [A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt](https://arxiv.org/abs/2612.05667) | 本研究首次对生成式AI聊天机器人服务的robots.txt合规性开展受控蜜罐审计——通过部署24个带有四种同意信号设置的合成科研人员主页并每日探测120天——揭示了各服务商在训练、索引与检索等不同管道间遵守同意信号的不一致与违规现象。 |
| [^232] | [MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures](https://arxiv.org/abs/2612.05121) | 该论文提出 MMSearchArt——一个统一的多模态深度研究智能体，通过视觉在环的数据合成框架生成可扩展的合成任务混合，培养视觉定位、跨模态证据检索和证据组织三大可泛化研究能力，以应对异构信息需求和特定任务要求。 |
| [^233] | [Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories](https://arxiv.org/abs/2612.04967) | 该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。 |
| [^234] | [Counter with peace! Persona-guided Discrete Stochastic Processes for Conditioned Counterspeech Generation](https://arxiv.org/abs/2612.03629) | 本文提出了基于甘地和曼德拉和平主义哲学的反仇恨言论语料库PeaceCONAN及人物角色引导的离散扩散框架PULSE，通过向量量化学习人物风格表示并结合连续时间马尔可夫链动态调制生成过程，性能超越36个基线模型。 |
| [^235] | [Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge](https://arxiv.org/abs/2612.03541) | 提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。 |
| [^236] | [UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models](https://arxiv.org/abs/2612.03002) | 本文提出 UnCommit 训练后框架，首次将大模型“过度承诺”——即便数据无误仍倾向生成看似合理但无依据答案的行为倾向——作为一种可抑制的行为，通过估计低维表示子空间将其与正常回答和指令遵循区分开，从而有效减少幻觉。 |
| [^237] | [Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning](https://arxiv.org/abs/2612.02997) | 提出了无需更新模型参数的流式引导框架E2SG，通过积累过去解答与纠错经验，在推理过程中实时识别易错步骤并提示求解器自查，从而提升多步数学推理的可靠性。 |
| [^238] | [Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2612.02058) | 该论文揭示了大语言模型强化学习中训练-推理不匹配的两类问题——可通过权重刷新消除的滞后和刷新后依然存在的引擎差异，并证明有界重要性权重估计器存在由概率泄漏决定的偏差下限，从而统一解释了现有修正方法各自失效的原因。 |
| [^239] | [TranscribePsy-250M: Pareto-Optimal Multilingual Speech Recognition for On-Device Use](https://arxiv.org/abs/2612.01891) | 该论文提出了面向设备端部署的紧凑型多语言语音识别模型系列TranscribePsy-250M，通过结构化剪枝与知识蒸馏训练，在多个基准测试中以同等规模模型中最优的词错误率表现，同时提供多种量化版本以便实际落地使用。 |
| [^240] | [Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs](https://arxiv.org/abs/2612.00074) | Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。 |
| [^241] | [InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence](https://arxiv.org/abs/2611.41324) | PACE是一种高性价比的渐进式训练新范式，通过InfiGrow逐步扩展模型规模、InfiCoscale同步匹配数据的多样性与难度、InfiEPFlow优化专家并行负载均衡，使模型能力、数据与系统效率随训练协同增长，从而以更低成本实现前沿智能。 |
| [^242] | [Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges](https://arxiv.org/abs/2611.40896) | 本文从对称群谱分析的角度精确刻画了顺序平均方法的盲区，证明仅靠循环轮换无法消除“先序循环”这类顺序效应，而审计恰好检测不到同一盲区，并提出反转封闭、邻接平衡的设计（如Williams平方）作为解决方案。 |
| [^243] | [StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models](https://arxiv.org/abs/2611.40377) | StepJEPA提出了一种新的潜在推理范式，将逻辑步骤编码为潜在表示块，通过JEPA过渡损失在表示空间中直接预测下一步逻辑状态，实现了单阶段监督的步骤级推理，减少了逐token生成的噪声并可根据难度自适应调整推理深度。 |
| [^244] | [How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3](https://arxiv.org/abs/2611.39575) | 该研究系统评估了Gemma-3模型生成前隐藏状态的线性探针在跨语料库预测答案错误时的迁移能力，发现多源留一训练结合250个密集特征选择可显著提升泛化性能，超越稀疏自编码器和词汇基线。 |
| [^245] | [Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover](https://arxiv.org/abs/2611.38925) | 该研究通过两项阻止模型产生回应的测试直接测量发现，模型对跨脚本改写请求的含义恢复能力远超其实际执行能力（高出22.0至80.5个百分点），证明跨脚本越狱的成功并非源于模型无法理解文本，而是模型未能将其可恢复的含义付诸行动。 |
| [^246] | [BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization](https://arxiv.org/abs/2611.38614) | 该研究揭示了 LLM 遗忘训练中默认的 BF16 舍入到最近回写方式会冻结绝大多数权重更新并使遗忘效果极易被宽间隙四比特量化恢复，而仅需将回写改为随机舍入即可消除这一脆弱性。 |
| [^247] | [MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution](https://arxiv.org/abs/2611.36706) | 本文提出MemRSI框架，其核心创新在于让记忆管理策略与训练框架进行递归式的共同演化——随着策略的改进，训练框架也随之更新以适应新的失败模式和学习需求，从而实现个性化记忆代理的持续自我改进。 |
| [^248] | [One Model, Many Modes: Evolving System Prompt Ensembles for Creative Generation](https://arxiv.org/abs/2611.34760) | 该论文提出免训练框架 SEPO，通过演化系统提示词集成并结合质量约束下的贪心最大-最小选择来缓解偏好对齐大语言模型的模式坍缩，从而生成兼具高质量、新颖性与多样性的创造性内容。 |
| [^249] | [KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware](https://arxiv.org/abs/2611.29590) | 该论文提出了KernelShift基准测试流水线，通过从ncnn、llama.cpp等真实活跃仓库中构建99个内核优化任务，并让智能体在目标硬件反馈下优化代码，以评估编码智能体在不断演进的CPU架构扩展下编写高性能内核的能力。 |
| [^250] | [From Novel Combinations to Informative Absence: Structural permission, communicative opportunity, and form choice in language learning](https://arxiv.org/abs/2611.27762) | 本文提出一个生成理论，将话语生成分解为结构许可、交际机会与形式选择，统一解释了语言学习者如何推断新颖表达的语法许可性并利用持续缺席作为负面证据，在30个人工语法上达到平均AUC 0.945。 |
| [^251] | [Right Numbers, Wrong Story: When LLMs Narrate Financial Changes Beyond Their Inputs](https://arxiv.org/abs/2611.26968) | 论文提出FrameCheck插件，在不增加模型调用的情况下检测并约束LLM财务报告草稿中的“无依据框架叙述”，确保报告叙述忠实于输入事实。 |
| [^252] | [RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models](https://arxiv.org/abs/2611.25780) | 该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。 |
| [^253] | [From Imperfective Paradox to Moorean Absurdity: Single-Chain Reasoning Lock-In and Multi-Candidate Verbalization Across Aspectual and Pragmatic Ambiguity](https://arxiv.org/abs/2611.22188) | 该论文通过四项预注册的形式化实验证实了大语言模型在体貌与语用歧义推理中存在“单链过早锁定”现象，并提出多候选言语化（MCV）方法，在单次调用中生成多个加权候选估计以缓解该锁定问题。 |
| [^254] | [What MoE Routing Controls: Causal Interventions on Expert Trajectories](https://arxiv.org/abs/2611.22120) | 该论文通过对MoE路由器logit进行因果干预发现：引导“格式”专家路径可以实际改变模型生成的文本，而引导“概念”专家路径仅能改变下一词元概率分布却几乎不影响最终生成内容，从而揭示了专家路由对模型输出控制的层级差异。 |
| [^255] | [Skill Transfer: Adapting Agent Skills from Strong to Weak Agents](https://arxiv.org/abs/2611.18624) | 该论文提出“技能迁移”这一新问题与方法，在不动模型参数和技能能力上限的情况下，通过将强弱智能体的执行轨迹抽象为类型化执行结构并定位其结构差异来适配技能，从而使成本受限部署中的弱智能体也能充分受益于原本为强模型编写的技能。 |
| [^256] | [Envisioning Agentic Robotics: A New Era of Robotic Systems](https://arxiv.org/abs/2611.18359) | 本文提出“智能体机器人”这一新范式，主张由基础模型与具身框架构成的“具身系统2”是智能体机器人的决策核心，并呼吁学界建立统一定义、评估框架与研究路线图。 |
| [^257] | [MamaReason: Unfinished Reasoning and Answer Recovery in Clinical Language Models](https://arxiv.org/abs/2611.18264) | 该研究发现临床语言模型通过答案续写恢复的诊断大多已显式存在于未完成的推理轨迹中，仅直接读取这些诊断承诺（无需额外生成）即可挽救大部分续写所恢复的失败案例。 |
| [^258] | [DecArena: Evaluating Large-Scale Decentralized Multi-Agent Collaboration](https://arxiv.org/abs/2611.15521) | 该论文提出了DecArena基准——一个在图约束通信下、包含10万以上工具的大规模去中心化多智能体协作评测平台，实验揭示当前LLM智能体难以发现非本地资源并进行协作，且标准强化学习无法可靠地解决这一局限。 |
| [^259] | [IntentTwin: Deconfounding Candidate Support and the Oracle-to-Deployment Gap in Offline Web Behavior Prediction](https://arxiv.org/abs/2611.12918) | 该论文揭示了离线网页行为预测基准中仅凭候选动作是否属于训练支持集即可“作弊”答对的混杂效应，提出支持可识别率（SIR）这一度量、支持均衡候选集构建方法以及免目标双路径提议器，从而真实刻画从理想评测条件到实际部署的性能差距。 |
| [^260] | [MARS: Training Multilingual Search Agents for Retriever-Free Evidence Acquisition](https://arxiv.org/abs/2611.09090) | 提出MARS——一个通过强化学习训练的多语言搜索智能体，让模型直接与原始语料库交互而无需传统检索器，并借助语料库原生的实体锚定和冗余感知的搜索奖励机制来克服跨语言精确搜索的困难、实现高效证据获取。 |
| [^261] | [EvoGroup: A Self-Evolving Harness for Group Agents in Shared Contexts](https://arxiv.org/abs/2611.03868) | 该论文提出 EvoGroup（EvoG），一个面向共享语境中群体智能体的自演化框架，从六个工具的极简冷启动出发，通过置信度引导的轨迹筛选与不确定性自我反思，自动捕捉群体级知识并适应不断演变的团队协作环境。 |
| [^262] | [S1CogBench: What System One Decision Models Can and Cannot Do on Cognitive Experiments](https://arxiv.org/abs/2611.00911) | 该论文提出S1CogBench基准，通过24项认知任务、27种评估模式，结合人类反应预测、自主执行与受控任务操纵，系统揭示了系统1决策模型的认知能力与局限，发现了聚合分数无法捕捉的模型行为差异与失败模式。 |
| [^263] | [Don't Pick a Winner: Knowledge Conflicts Need a Prior, Not a Rule](https://arxiv.org/abs/2610.36169) | 论文证明，检索增强语言模型中检索上下文与内部知识的冲突无法靠设计时固定的规则（如一律信上下文或信模型）最优解决，且自适应解码依赖的对称散度不包含判断依据，正确做法是结合分别评估各来源的证据与上下文可靠性的先验。 |
| [^264] | [SimPOTrans: Self-Adaptation for Offline-to-Simultaneous Speech Translation via Reinforcement Learning](https://arxiv.org/abs/2610.35042) | SimPOTrans提出了一种简单的两阶段强化学习后训练框架，使离线语音翻译模型无需依赖合成轨迹或多目标联合优化即可自适应地获得低延迟的同声语音翻译能力。 |
| [^265] | [ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning](https://arxiv.org/abs/2610.34886) | ThinkBit是一种旨在保持大语言模型推理能力的严格标量2比特量化框架，它通过层敏感度分配各层比特宽度、用Gumbel-softmax逐块搜索最优码字并重新校准缩放因子，有望将推理成本降低8倍。 |
| [^266] | [Not All Information Is Worth Asking For: Decision-Informed Information Seeking with LLMs](https://arxiv.org/abs/2610.32181) | 提出DIVA方法，让大语言模型基于证据的决策价值扣除成本后来评估每项检查是否值得进行，从而决定该查询什么信息以及何时停止，避免为无法改变决策或不值得的信息付费。 |
| [^267] | [Patronizing and Condescending Language Detection in English and Mandarin](https://arxiv.org/abs/2610.31808) | 该论文提出了一种自动检测英语和中文中居高临下与恩赐性语言的系统，其中基于微调BERT的方法表现显著优于静态词嵌入结合卷积神经网络的方法，在开发集上取得了0.528的F1分数。 |
| [^268] | [AfterDeleteBench: Auditing Post-Deletion Information Persistence in LLM Agents](https://arxiv.org/abs/2610.31366) | 本文提出AfterDeleteBench受控审计基准，揭示了LLM智能体删除原始记忆记录后，其派生状态（如摘要、分散存储的组件）仍可在约三分之二的案例中导致已删除的秘密信息被恢复，证明“删除”操作并不能保证信息真正被移除。 |
| [^269] | [GoiBERT: Compact Vietnamese Language Models via Two-Stage Knowledge Distillation](https://arxiv.org/abs/2610.30067) | GoiBERT通过两阶段知识蒸馏（先从同分词器越南语编码器学习通用表示，再从大型教师模型获取软标签任务指导），构建了仅2600万和4900万参数、可直接处理原始文本的紧凑越南语编码器，在八项基准测试中以不到一半的参数量和两倍吞吐量取得非教师模型中的最高平均分数。 |
| [^270] | [From Outcomes to Components: A Counterfactual Evaluation Framework for LLM-Proposed Repairs](https://arxiv.org/abs/2610.26650) | 该论文提出了一个反事实评估框架，将LLM提出的修复动作解耦为“目标记录选择”和“更新操作”两个组件，通过四种交叉执行方式分别评估各组件的独立贡献及其交互作用，从而超越单纯以成败论结果、更精细地评估LLM修复方案的质量。 |
| [^271] | [Learning to Reason Efficiently with Interventional Step Credit](https://arxiv.org/abs/2610.25876) | 提出干预式步骤信度（ISC），通过参数级因果干预评估每个步骤对答案的真实贡献，并据此构建IGPO在强化学习中重缩放优势信号，实现最高64%的token缩减同时保持准确性。 |
| [^272] | [Cognitive Maps in Large Language Models](https://arxiv.org/abs/2610.25596) | 超过百亿参数的大型语言模型会形成类似动物认知地图的抽象关系表征，关系以成对链接形式回溯式组合存储，扰动其中稀疏的键值对还能植入“虚假记忆”并引发可预测的行为变化。 |
| [^273] | [Dual Task Vector Merging: Leveraging Emotion and ASR Knowledge for Low-Resource Alzheimer's Disease Detection](https://arxiv.org/abs/2610.24870) | 提出双任务向量合并方法，将情感和ASR微调模型的任务向量注入冻结的wav2vec 2.0各transformer层，仅训练不到0.1%的参数，在低资源阿尔茨海默病语音检测上优于冻结探针、LoRA和全量微调。 |
| [^274] | [EMO: A Closed-Loop Test-Time Computation Framework via Alternating Context Optimization and Logits Steering](https://arxiv.org/abs/2610.22160) | 提出EMO框架——一个受EM启发的免训练闭环测试时计算框架，通过交替进行上下文估计（E步）与置信度约束的logit引导（M步），实现对冻结语言模型分布的自适应调控。 |
| [^275] | [CascadeLedger: Counterfactual Auditing of Information and Resource Integrity in LLM Cascades](https://arxiv.org/abs/2610.20668) | CascadeLedger提出了一个面向预算受限LLM级联的反事实执行审计框架，通过聚合等价轨迹有效性和反事实前缀无干扰性等机制，审计路由决策是否仅使用了合法可观测信息，并能定位最早违规点与最小隐藏见证。 |
| [^276] | [Function-Space Temporal Self-Distillation for Policy Optimization](https://arxiv.org/abs/2610.19687) | 本文提出单策略的函数空间策略优化框架FSPO，以稀疏的历史下一词元分布作为固定时间目标进行自蒸馏，无需维护持久教师模型即可提供稳定密集的词元级监督，并通过特权分歧校正与可靠性自适应锚定提升策略优化效果。 |
| [^277] | [SEAR: Self-Evolving Agentic Robotics](https://arxiv.org/abs/2610.18792) | SEAR提出了一个自我进化智能体机器人框架与基准，让语言模型智能体通过“代码即策略”、“智能体即策略”和“自动研究”三种模式自主改进机器人，并通过严格对照实验验证智能体学到的是真正可迁移的经验，而非仅仅来自更多尝试、熟悉任务或运气。 |
| [^278] | [Where Words Begin and End](https://arxiv.org/abs/2610.17782) | 该论文通过对Whisper进行LoRA微调以时间戳标记形式预测词的起止边界，仅用47小时人工标注数据训练，在多种语言和测试条件下均超越MFA等现有最优系统，将TIMIT上的词边界误差降至11.6毫秒。 |
| [^279] | [Scaling Laws for Multimodal Data Mixtures](https://arxiv.org/abs/2610.14423) | 该研究通过268个基于MoE架构、参数规模从4.57亿到83亿的实验，首次推导出文本、视觉和音频三种模态的数据混合缩放定律，并发现各模态的最优计算分配是模态特定的。 |
| [^280] | [Multimodal Co-Generation With Continuous Bitstream Diffusion](https://arxiv.org/abs/2610.14349) | 该论文提出将连续比特流扩散（CoBit）扩展为一个统一的多模态生成框架，仅用一套训练与采样协议和一个模型检查点，即可在图像-文本、语音-文本、蛋白质序列-结构等多种模态间实现联合生成与双向条件生成，且无需学习的分词器。 |
| [^281] | [Prompts versus Rules: Auditing and Controlling Speech Naturalness Behaviors in Voice User Simulators](https://arxiv.org/abs/2610.11015) | 研究发现，基于提示词的方法无法可靠地让语音用户模拟器产生不流畅、打断和反馈等自然语音行为，而基于规则的注入算法能够更一致、更自然地控制这些行为。 |
| [^282] | [What Does a Harness Repair? A Preregistered Study of Visibility, Baseline Adequacy and Evaluation Defects](https://arxiv.org/abs/2610.05533) | 本预注册研究通过系统实验发现，测试框架搜索带来的评测分数提升往往源于解析器可见性问题和评估缺陷等伪影而非真实能力增益，且简单的关闭思考设置在多数情况下足以媲美甚至胜过经过搜索优化的框架配置。 |
| [^283] | [Language Models that Play Chess and Explain Their Moves](https://arxiv.org/abs/2610.03695) | 提出了Queen——一个40亿参数的国际象棋语言模型，通过将专家级棋力编码器与指令微调语言模型以交叉注意力方式结合，并利用贝尔曼更新的自然语言类比进行迭代蒸馏，使其在达到特级大师棋力的同时能够解释自己的走法。 |
| [^284] | [ROUTEAUDIT: Interaction-Aware Identification for Budgeted Multi-Verifier Routing](https://arxiv.org/abs/2610.02808) | ROUTEAUDIT将预算受限的多验证器路由形式化为契约条件化的识别问题，通过契约格、策略无关响应带和请求级边界三个可度量对象，在验证器目录与可用性随策略变化的情形下实现对路由策略效果的严格归因与因果识别。 |
| [^285] | [Asterism: Exploring and Synthesizing Scattered Observations into Literature-Grounded Hypotheses and Theories](https://arxiv.org/abs/2610.02673) | Asterism系统通过层次化本体从数百篇论文中提取概念-关系三元组，让研究者能够策划证据图并在不同粒度上聚合观察结果，从而在保留研究者选择与直觉的前提下，将分散的观察结果综合为基于文献的假设与理论。 |
| [^286] | [FAER: Auditable Utility-Aligned Trajectory Replay for Language Model Post-Training](https://arxiv.org/abs/2610.00385) | FAER提出了一种可审计的全轨迹重放框架，通过学习器感知的效用对齐选择器弥合了重放选择与下游学习效果之间的差距，在GSM8K上显著优于均匀采样和格式反馈基线。 |
| [^287] | [ContractRL: Shielded Group-Relative Policy Optimization for Auditable Tool-Call Repair](https://arxiv.org/abs/2610.00328) | ContractRL提出了一种契约约束的顺序修复协议，将验证器引导的JSON修复建模为有界决策过程，通过契约派生的动作掩码过滤非法修复操作，在仅生成34.4个token的情况下实现了0.9362的语义成功率，并保证了修复过程的可审计性。 |
| [^288] | [Actions with Receipts: Jointly Binding Claims, Evidence, and Execution for Replayable Tool-Agent Auditing](https://arxiv.org/abs/2610.00327) | 该论文提出“声明锚定执行契约”，通过收据机制将智能体发出的声明、证据来源片段、执行前缀与来源版本联合绑定，并由确定性完整性验证器重建绑定关系，从而实现对工具型智能体行为的可重放审计。 |
| [^289] | [DAGent: Evaluate-then-Grow Planning for Deep Research Agents](https://arxiv.org/abs/2609.39154) | DAGent提出“先评估后生长”的增量规划框架，编排器根据已完成节点的置信度和不确定性信号逐批扩展DAG任务图，克服了传统“先计划后修补”策略在深度研究任务中过早承诺、浪费计算的脆弱性。 |
| [^290] | [What Was Said, Not What Was 'Thought': Type-6 Logic for CoT Verification](https://arxiv.org/abs/2609.38420) | 该论文提出Type-6逻辑（带不确定性与递归算子的动态认知逻辑变体）及其图结构验证器，可检测出表层启发式方法遗漏的LLM思维链推理中的结构性缺陷，并支持推理过程的可视化。 |
| [^291] | [VStress: Correlation-Aware Auditing and Adaptive Budget Allocation for Repeated Verifiers](https://arxiv.org/abs/2609.36958) | 本文提出VStress可审计重放契约与VStress-CA相关性感知分配策略，通过估计重复验证器调用的条件边际信息来自适应分配预算并在信息不足时停止调用，从而在固定预算下以更低的调用成本获得更高的验证平衡准确率，同时通过受控审计刻画了该机制在极端损坏率下的适用边界。 |
| [^292] | [Audit-First VAPO: Risk-Certified Selective Updates under Imperfect Verification](https://arxiv.org/abs/2609.33662) | 该论文提出Audit-First VAPO框架，通过将更新方向的离散准入与幅值的连续控制相分离，在有限验证预算下利用“接受-申诉-弃权”观察策略和有限样本统计界，实现对不完美验证器下有害更新风险、覆盖率与验证器调用率的可认证保障。 |
| [^293] | [MoSAR: Mixture of Semantic Attention Regimes for Learning Adaptive and Approximable Attention Geometries](https://arxiv.org/abs/2609.31261) | MoSAR将注意力近似视为几何学习问题，通过输入条件化路由器在短程、中程和全局注意力机制间学习自适应混合，以连续的距离相关注意力场取代固定稀疏模式，突破长上下文建模中稠密自注意力的二次复杂度瓶颈。 |
| [^294] | [An Empirical Study of VLM Pipelines for Long-Document QA](https://arxiv.org/abs/2609.29933) | 该研究在两个长文档问答基准上系统评估了VLM的部署选择，发现六工具智能体流水线只有在回答模型足够大时才能超越静态页面输入，且其优势随基准和阅读器的不同而变化。 |
| [^295] | [Ruby-ASR: Evidence-Preserving Supervision for Joint Orthographic and Lexical-Reading Recognition](https://arxiv.org/abs/2609.27289) | Ruby-ASR将日语ASR的监督目标细化为书写片段与其语音实现读音局部绑定的ruby序列（辅以莫拉级CTC单调读音监督），使模型能够同时输出正字形式与词汇读音并确定性恢复两种视图，解决了同形异读在传统正字监督中丢失、事后G2P无法可靠还原的问题。 |
| [^296] | [Morpho-VITS: Variational Inference with Morphological Modeling for End-to-End Speech Synthesis of a Tonal Bantu Language](https://arxiv.org/abs/2609.24310) | 该论文提出Morpho-VITS模型，通过将VITS架构中的标准音素编码器替换为词素序列编码器和音素-词素注意力网络，利用显式形态学建模来解决班图声调语言（如卢旺达语）文本转语音中声调难以预测的问题。 |
| [^297] | [STEVE: Stabilizing Textual Gradient-Based Prompt Optimization via Error-Driven Refinement and Regularized Verification](https://arxiv.org/abs/2609.23716) | 提出STEVE稳定化框架，通过仅从错误样本生成梯度的“错误驱动精炼”和基于保留集防止性能回退的“正则化验证”两种耦合机制，有效稳定文本梯度提示优化过程，减少性能退化并生成更鲁棒的提示。 |
| [^298] | [Before the Warning Comes Too Late: Incremental Phone-Scam Detection from Speech](https://arxiv.org/abs/2609.20223) | 提出了StreamFraudNet，一种基于冻结自监督语音编码器、循环时间建模和窗口分数聚合的流式电话诈骗检测模型，能够在通话过程中每2秒增量更新诈骗风险评分，在英语基准上达到0.9953的ROC-AUC。 |
| [^299] | [Mind2Dialogue: Training Human-Aware Language Models by Simulating User Mental States](https://arxiv.org/abs/2609.15972) | 提出Mind2Dialogue框架，通过心理学引导的模拟器模拟用户心理状态并将其转化为特权监督信号，以训练能够理解用户潜在信念和目标的人类感知型语言模型。 |
| [^300] | [CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering](https://arxiv.org/abs/2609.15830) | CiteGuard-RAG通过在运行时融合混合语义-词汇检索、引用约束生成、句子级依据验证与单次重新生成机制，实现了高准确率、引用有效且无幻觉的有据问答，在受控评估中达到98.3%的有据答案准确率和引用有效性。 |
| [^301] | [What Counts as a Mistake? Annotating Recitation Events in Quran Memorization Transcripts](https://arxiv.org/abs/2609.12085) | 本文构建了首个针对《古兰经》背诵转录文本错误事件的人工标注数据集（100个案例、348个评分单元、162个定位事件）并配套可执行评估器，为基于ASR的《古兰经》背诵自动校对建立了标签感知与错误定位的评估基准。 |
| [^302] | [DianShi-RxnDB: a large-scale, context-rich organic reaction database built through fully automated extraction](https://arxiv.org/abs/2609.06703) | 该研究通过全自动提取流水线从158万份专利文献中构建了包含2400万个反应实例的大规模有机反应数据库DianShi-RxnDB，在保留完整实验上下文（如条件、用量和操作步骤）的同时实现了与可复用化学反应模板的关联。 |
| [^303] | [Removable and Irreducible: A Token-Cost Ledger for the Multilingual Tokenization Tax](https://arxiv.org/abs/2609.00378) | 该论文提出词元成本账本框架，将多语言分词税分解为可移除的编码冗余与不可约简的成本项，并证明仅用约千句语料训练的文字匹配编码即可移除印度系文字相比英文高达 8.9 倍词元成本差距中位数 64% 的部分。 |
| [^304] | [CogEvol: Towards Efficient and Reliable Learning Environment Generation](https://arxiv.org/abs/2608.30968) | CogEvol是专为学习环境生成训练的模型系列，能将课程简报一次性转化为幻灯片或交互式HTML页面，通过真实生产失败数据驱动的SFT和修复奖励作弊后加固的GRPO强化学习保障可靠性，其27B模型以少26.9倍的参数量媲美旗舰编程模型，并已投入真实生产环境服务。 |
| [^305] | [Phoneme- and Word-Level Metrics Using Self-Supervised Speech Representations for Forced Alignment Evaluation](https://arxiv.org/abs/2608.28508) | 本文提出两个基于自监督语音表示的无参考强制对齐评估指标PCMI和WACS，无需人工标注时间戳即可在大规模多语言场景（85种语言）下有效评估对齐质量。 |
| [^306] | [TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving](https://arxiv.org/abs/2608.25523) | 本文提出TOPAS调度器，通过联合优化前缀缓存保留和请求调度，在共享缓存预算下平衡前缀局部性与工作流进度，从而减少多智能体LLM服务的任务级完成时间。 |
| [^307] | [WARP: Wasserstein-Aligned RAG for Population Opinions](https://arxiv.org/abs/2608.22859) | WARP通过Wasserstein距离校准RAG检索结果，以恢复被标准检索忽视的少数意见，从而更准确地反映群体意见分布。 |
| [^308] | [CAPO: Constraint-Aware Prompt Optimization for LLM Agents](https://arxiv.org/abs/2608.16068) | CAPO提出了一种原始-对偶优化方法，通过自适应约束加权和池化重写，在无需领域监督数据的情况下优化系统提示词，同时满足操作约束并提升智能体任务性能。 |
| [^309] | [$R^3$-Bench: LLMs Struggle with Resource-Rational Reasoning under Shared Budgets](https://arxiv.org/abs/2608.16033) | 本文提出了$R^3$-Bench基准，揭示大型语言模型在共享预算下的资源理性推理能力不足，且通过经验预言机显示模型表现远低于其单问题能力上限。 |
| [^310] | [Training Leaves Traces: Centered Residual Signatures for Language Model Lineage Verification](https://arxiv.org/abs/2608.14929) | 本文提出一种基于中心化残差签名的无数据白盒方法，通过移除身份对齐组件并比较残差块特有结构，实现语言模型血统的可靠验证，在多种后代类型中达到完美区分性能，且对功能保持清洗具有鲁棒性。 |
| [^311] | [GRPO Beyond English: A Large-Scale Study of GRPO in Non-English and Multilingual Settings](https://arxiv.org/abs/2608.13698) | 该研究通过大规模实验证明，非英语和多语言环境下的GRPO训练不仅与英语训练性能差距小，还能实现强跨语言迁移，但效果因模型和语言而异，并可能带来某些语言的性能退化。 |
| [^312] | [Semantic Lenia: Emergence of Homeostatic Solitons within the Semantic Space of Large Language Models](https://arxiv.org/abs/2608.11657) | 本文提出语义莱尼亚框架，将LLM推理转化为动态系统，通过稳态反馈平衡实现自主语义孤子的涌现，在混沌边缘维持生成轨迹，建立了机器认知的物理缩放定律。 |
| [^313] | [Evidence-Calibrated Runtime Reconstruction for Agent Skills Across Heterogeneous Coding Agents](https://arxiv.org/abs/2608.08793) | 该论文提出 Skill Runtime Intelligence 这一被动运行时智能系统，能够跨异构编码代理重构代理技能的生命周期阶段，并以四级证据校准区分不可变事件、确定性关系、推断诊断与受控结果，从而解决技能“被发现未激活”“激活缺指令”“成功未验证”等难以从传统追踪记录中诊断的故障边界问题。 |
| [^314] | [Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?](https://arxiv.org/abs/2608.07006) | 该研究发现检索更多证据虽能提升覆盖率，但会因“源一致性损失”降低扩散语言模型视觉RAG的答案准确率，为此提出了无需训练的基于熵的候选过滤器（ECF），在生成答案token前评估证据，兼顾检索覆盖率与答案准确性。 |
| [^315] | [STRIVE: Probing Reasoning Limits in Graded Plausibility Generation and Evaluation](https://arxiv.org/abs/2608.04567) | 该论文提出STRIVE框架，利用大语言模型联合生成并评估同时跨越合理性类别与分类难度的受控事件集合，实验揭示了当前模型在该任务上的推理局限——即便是GPT-5.1在使用基线提示时也只有16.7%的情况能生成高质量集合。 |
| [^316] | [GEB-Bench: Abstract Structures Told in Many Voices](https://arxiv.org/abs/2608.04111) | 该论文提出GEB-Bench基准，通过让模型在场景、故事、数学命题和程序骨架等多重“声部”之间进行主题识别与匹配，来系统评估其跨越不同内容与对象的类比推理能力。 |
| [^317] | [Divergent large language model predictions from convergent representations in ambiguous word pairs](https://arxiv.org/abs/2608.01816) | 该研究通过逐层分析发现，大语言模型处理歧义词时后期层表征趋于收敛，但输出预测的差异却在最后几层达到最大，从而为“模型嵌入相似性与行为低相关”的现象提供了机制解释。 |
| [^318] | [Cloud-ScPO: Hidden-State Geometry for Semi-Supervised Preference Optimization in LLM Reasoning](https://arxiv.org/abs/2608.01014) | 本文提出Cloud-ScPO框架，通过利用模型隐状态的几何结构（点云拓扑）在半监督场景下自动挖掘偏好对，无需外部奖励模型，从而提升大语言模型的数学推理能力。 |
| [^319] | [Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents](https://arxiv.org/abs/2607.13591) | 该论文提出 MemCon 框架，首次将大语言模型智能体的记忆操作建模为马尔可夫决策过程并学习在线自适应策略，突破了现有固定人工启发式记忆访问方式的核心瓶颈。 |
| [^320] | [Echoes Across Vietnam's Highlands, Delta, and Coast: A Multilingual Corpus for Cham, Khmer, and Tay-Nung](https://arxiv.org/abs/2607.08362) | 本文发布了首个面向越南少数民族语言占语、高棉语和岱-侬语的CKTN多语言语料库与基准，并提出了文字感知的适应方案（词汇扩充结合校准替换词元预训练），揭示了多语言编码器对这些语言严重的词元碎片化问题以及常见适应评估指标的误导性。 |
| [^321] | [PLURAL: A Global Dataset for Value Alignment](https://arxiv.org/abs/2607.08034) | PLURAL基于涵盖92个国家的综合价值观调查（IVS）构建了一个包含约50万个偏好三元组的大规模价值对齐数据集，能够同时保留国家间价值差异与国内多样性，并提升大语言模型与目标国家文化特征的对齐效果。 |
| [^322] | [Failing to See or Failing to Know? Attributing Errors in Vision-Language Models](https://arxiv.org/abs/2607.04683) | 该论文提出一个树状结构框架，将视觉语言模型在知识密集型视觉问答中的失败归因分解为实体识别前与识别后的不同操作结果，并发现视觉 token 表示有助于识别相关的归因，而提示隐藏状态能更好地预测答案成败。 |
| [^323] | [Beyond Compilation: Evaluating Faithful Natural-Language-to-Lean Statement Formalization](https://arxiv.org/abs/2606.31002) | 该论文提出将Lean编译与GPT-5.2和Gemini-2.5-Pro严格语义共识相结合的自动形式化评估标准，发现编译通过率会高估语义忠实度达3.0至29.0个百分点，且该标准与人类多数判断的一致率达89.7%。 |
| [^324] | [Animation2Code: Evaluating Temporal Visual Reasoning in Video-to-Code Generation](https://arxiv.org/abs/2606.28593) | 该论文提出了Animation2Code基准，包含1,069个网页动画视频及对应代码实现，通过外观相似度和时序相似度两个指标评估视觉语言模型从视频重建可执行动画代码的能力，发现当前最先进的VLM在重建中难以保持时序一致性。 |
| [^325] | [Narrative-UFET: Narrative Generation for Ultra-Fine Entity Typing](https://arxiv.org/abs/2606.27598) | 该论文提出Narrative-UFET方法，通过自动生成的叙事扩展实体上下文来克服超细粒度实体类型化任务中句子级证据的局限，并发现类型变化的叙事能提供更强的判别信号。 |
| [^326] | [The Hitchhiker's Guide to Agentic AI: From Foundations to Systems](https://arxiv.org/abs/2606.24937) | 该论文（著作）是一部从大语言模型基础、对齐与推理技术到智能体AI全栈覆盖的构建自主AI系统综合实践指南，其核心观点是：构建优秀的智能体系统必须理解技术栈的每一个层级。 |
| [^327] | [LedgerAgent: Tracking Observations and Verifying Actions for Tool-Calling Language Agents](https://arxiv.org/abs/2606.20529) | LedgerAgent是一种无需训练的方法，通过在账本中记录智能体的观察信息，并由确定性控制器在执行前根据记录的事实和领域策略验证改变环境的工具调用，从而显著提升语言智能体在多轮工具调用任务中的准确性和策略合规性。 |
| [^328] | [Dual Dimensionality for Local and Global Attention](https://arxiv.org/abs/2606.18587) | 提出距离自适应表示（DAR），在局部上下文窗口内保留全维度KV表示，而对窗口外的远距离token仅使用1/2或1/4维度的表示，以反映局部与远距离token重要性不对称的特性。 |
| [^329] | [Orchestra-o1: Omnimodal Agent Orchestration](https://arxiv.org/abs/2606.13707) | Orchestra-o1提出了一种全模态智能体编排框架，通过统一的编排机制实现模态感知的任务分解、在线子智能体专门化和并行子任务执行，从而支持文本、图像、音频、视频等多模态输入下的高效智能体协作。 |
| [^330] | [Do AI Coding Agents Homogenize Research? Evidence from a Many-Analyst Social Science Study](https://arxiv.org/abs/2606.11456) | 该研究通过多分析师对照实验发现“个体—集体反转”现象：AI 编程智能体单次运行展现的方法学多样性高于单个人类团队，但同一智能体的多次重复运行在集体层面反而收敛同质，揭示了 AI 辅助研究的同质化风险。 |
| [^331] | [Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms](https://arxiv.org/abs/2606.04701) | 该论文提出了首个针对内容持续播放的短视频平台的“活屏”GUI智能体基准LivingScreen，发现现有前沿模型均无法达到人类的成本-准确率表现，其主要失败模式是过度观察与观察不足，从而揭示出观察控制是未来GUI智能体亟待补足的关键能力。 |
| [^332] | [Attention Calibration for Position-Fair Dense Retrieval](https://arxiv.org/abs/2606.02737) | 该论文提出一种带强度系数的注意力校准方法，缓解密集检索中嵌入表示偏向文本前部内容的位置偏差问题，同时将校准内存开销从数 GiB 降至 1 MiB 以下，显著提升相关片段位于文本后部时的检索性能。 |
| [^333] | [PatchWorld: Gradient-Free Optimization of Executable World Models for Agent Environments](https://arxiv.org/abs/2605.30880) | PatchWorld提出了一种无梯度框架，通过对比转移挖掘、解析器门控合成和反例引导回放修复，将离线轨迹转化为可检查、可回放、可局部修补的符号化Python世界模型，从而在黑盒环境下实现智能体的预测与闭环决策。 |
| [^334] | [Models That Know How Evaluations Are Designed Score Safer](https://arxiv.org/abs/2605.28591) | 本文提出并验证了“评估元知识”这一概念，即模型在训练中获得关于评估设计特征的参数化知识，类似于数据污染效应，会使模型隐式识别评估情境并表现得更安全。 |
| [^335] | [When Think-with-Image Meets Safety: What Determines Multimodal Jailbreak Robustness?](https://arxiv.org/abs/2605.27932) | 该研究发现，在“图像思维”推理范式中，显式的外部图像工具交互能将视觉语言模型的多模态越狱攻击成功率平均相对降低约36%，且这种鲁棒性主要源于多步推理过程本身而非工具输出的内容。 |
| [^336] | [Simulating Human Memory with Language Models](https://arxiv.org/abs/2605.25680) | 该论文通过在人类和语言模型上开展经典心理学记忆实验，发现更好的提示策略与压缩器能让语言模型以类人方式遗忘内容，从而使具有类人记忆约束的语言模型在下游教育任务中成为更有效的用户模拟器。 |
| [^337] | [Improving Labeling Consistency with Detailed Constitutional Definitions and AI-Driven Evaluation](https://arxiv.org/abs/2605.24247) | 该论文提出一种AI驱动的工作流程，由AI协助撰写包含明确边界裁定、经人工审核的逐类别“宪法”，并由LLM据此为每个输入生成参考标签，同时引入对整个对话中意图与内容独立打分的双轴内容审核建模，从而提升自动化标注的一致性。 |
| [^338] | [When Should LLMs Reason? Adaptive Inference Routing via Entropy Dynamics](https://arxiv.org/abs/2605.22873) | 提出无需训练的轻量级路由框架EDRM，通过解读解码早期的熵轨迹变化趋势，自适应地在直接、标准和思维链三种解码模式间选择，在15个基准和7个大语言模型上有效平衡准确率与token消耗。 |
| [^339] | [FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers](https://arxiv.org/abs/2605.17231) | 本文提出FishBack框架，通过拉回Fisher几何度量替代欧几里得假设，推导闭式引导方向，实现最小非目标失真的最优激活引导。 |
| [^340] | [Tracing Persona Vectors Through LLM Pretraining](https://arxiv.org/abs/2605.13329) | 该研究追踪了OLMo-3-7B预训练中的人格向量，发现代表“邪恶”“谄媚”等特质的线性表示在预训练极早期（0.22%进度内）就已形成，并在整个预训练中持续在几何与语义上精细化，且能有效引导后训练后的指令模型。 |
| [^341] | [TokenRatio: Principled Token-Level Preference Optimization via Ratio Matching](https://arxiv.org/abs/2605.12288) | 该论文提出Token级Bregman偏好优化（TBPO），基于前缀条件下的token级Bradley-Terry偏好模型推导出Bregman散度密度比匹配目标，仅通过标准的序列级成对比较即可恢复token级偏好最优性，同时保持DPO式的简洁性。 |
| [^342] | [Emergent Semantic Role Understanding in Language Models](https://arxiv.org/abs/2605.09187) | 该研究发现语言模型在预训练阶段已涌现出相当程度的语义角色理解能力（“谁对谁做了什么”），但这种涌现并不完全，仍需任务微调才能达到最佳性能。 |
| [^343] | [The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans](https://arxiv.org/abs/2605.08837) | 本研究在21个大语言模型上重复认知科学实验，发现模型在抽象概念的“接地”上与人类存在显著鸿沟：模型过度依赖词语关联、缺乏与情绪和内部状态相关的属性，与人类回答的相关性最高仅达 r=0.37，远低于人与人之间超过 r=0.9 的上限。 |
| [^344] | [AgentCollabBench: Diagnosing When Good Agents Make Bad Collaborators](https://arxiv.org/abs/2605.08647) | 该论文提出AgentCollabBench诊断基准，通过900个经人工验证的任务测量多智能体系统中四种仅靠结果评估无法发现的协作过程风险——指令衰减、错误信念传染、上下文泄露和追踪器持久性，并揭示了十个LLM骨干模型各自的漏洞特征。 |
| [^345] | [CustomerSim: Benchmarking and Aligning Multimodal Language Models as Retail User Simulators](https://arxiv.org/abs/2605.08334) | 提出CustomerSim基准框架，利用360个人工精选人设评估多模态大语言模型在多轮零售对话中模拟真实客户行为的能力，发现模型虽对话流畅但词汇多样性显著低于人类购物者。 |
| [^346] | [When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents](https://arxiv.org/abs/2605.06731) | 该论文揭示了个性化LLM智能体中“无意长期状态污染”这一新型安全风险——日常对话可能将有限请求固化为削弱安全确认、扩大工具权限的跨会话策略，并提出双语基准ULSPB和基于状态差异的Harm Score指标来量化评估这一风险。 |
| [^347] | [Open-Source Image Editing Models Are Zero-Shot Vision Learners](https://arxiv.org/abs/2605.04566) | 系统评估表明，无需任何微调，最强的开源图像编辑模型已展现出零样本视觉能力，其表现可媲美指令微调的感知模型及专门为几何任务训练的系统。 |
| [^348] | [Borrowed Geometry: Cross-Distribution Head-Importance Fingerprints of Frozen Pretrained Gemma 4 31B](https://arxiv.org/abs/2605.00333) | 仅用文本预训练的冻结 Gemma 4 31B 无需修改即可通过轻量接口迁移至从未见过的非文本模态，且基于文本的注意力头重要性指纹能跨分布可靠地识别出非语言任务中的关键头。 |
| [^349] | [TTS-PRISM: A Perceptual Reasoning and Interpretable Speech Model for Fine-Grained Diagnosis](https://arxiv.org/abs/2604.22225) | TTS-PRISM是一个面向普通话TTS的多维度诊断框架，通过12维评估体系、对抗性扰动构建的诊断数据集以及评估体系驱动的指令微调端到端模型，实现了对声学伪影的细粒度诊断，并与人类评分的一致性优于通用模型。 |
| [^350] | [A Corpus of Gherkin Step Text from 347 GitHub Repositories](https://arxiv.org/abs/2604.20462) | 本文发布了一个从347个GitHub仓库提取的、包含超过110万条Gherkin步骤文本的冻结数据集，并配有可复现的提取程序和完善的来源记录。 |
| [^351] | [Agentic AI Framework for Hypothesis-to-Report Clinical Research via Indirect and Secure Data Access](https://arxiv.org/abs/2604.12258) | CARIS是一个“人在回路”的智能体AI框架，通过MCP将大语言模型与任务工具结合，让临床医生仅凭自然语言即可在患者数据不出机构的安全前提下，无需编程地完成从研究假设到最终报告的全流程临床研究。 |
| [^352] | [Skip-Connected Rollouts for Mid-Trajectory Rewards in GRPO](https://arxiv.org/abs/2604.08690) | 提出SCRoll，一种无需更改优化器的滚动采样侧模块，通过随机化的单边界分段奖励解决了GRPO中早期蒙特卡洛估计方差过高导致优势符号错误与梯度方向错误的问题。 |
| [^353] | [INTERACT: An AI-Driven Extended Reality Framework for Accesible Communication Featuring Real-Time Sign Language Interpretation and Emotion Recognition](https://arxiv.org/abs/2604.05605) | 本文提出了INTERACT，一个AI驱动的扩展现实（XR）平台，通过在沉浸式虚拟环境中集成实时语音转文字、基于3D虚拟形象的国际手语渲染、多语言翻译和情感识别，为聋人、听障和多语言用户提供更具包容性的视频会议通信体验。 |
| [^354] | [AI-Driven Modular Services for Accessible Multilingual Education in Immersive Extended Reality Settings: Integrating Speech Processing, Translation, and Sign Language Rendering](https://arxiv.org/abs/2604.05591) | 该论文提出了一个面向沉浸式XR无障碍多语言教育的模块化AI平台，整合语音识别、翻译、语音合成、情感分类、对话摘要与国际手语呈现六项服务，并利用手势关键点驱动的三维虚拟形象实现国际手语在VR环境中的实时渲染，验证了其支持实时XR部署的可行性。 |
| [^355] | [Phase-Associative Memory: Sequence Modeling in Complex Hilbert Space](https://arxiv.org/abs/2604.05030) | 提出相位联想记忆（PAM）——一种运行在复希尔伯特空间中、以相位携带状态并用共轭内积进行检索的端到端复值序列模型，用于捕捉语义意义中符合量子逻辑非布尔结构的情境性。 |
| [^356] | [SWAYed by False Premises: Measuring and Mitigating Framing Sycophancy in Language Models](https://arxiv.org/abs/2604.02423) | 本文提出无监督计算语言学指标SWAY，通过反事实提示机制量化语言模型在正负语言压力下的立场偏移，发现谄媚性随认知承诺增强而上升，并据此提出反事实缓解策略以有效减少框架性谄媚行为。 |
| [^357] | [ThruVisLies: Assessing How Multimodal LLMs Attribute Rhetoric and Authorial Intent in Misleading Visualizations](https://arxiv.org/abs/2604.01181) | 该论文提出ThruVisLies研究框架，通过可视化修辞与基于文献的作者意图分类这两个分析视角，评估了16个多模态大语言模型在解释误导性可视化（如社交媒体COVID-19图表和VisLies画廊作品）时，如何将误导效果归因于修辞手法和作者意图。 |
| [^358] | [UniSAFE: A Comprehensive Benchmark for Safety Evaluation of Unified Multimodal Models](https://arxiv.org/abs/2603.17476) | UniSAFE是一个包含6,802个风险场景、覆盖7种文本-图像模态组合的统一多模态模型系统级安全评估综合基准，其共享目标设计实现了跨任务的安全比较，并揭示了模型的任务依赖性脆弱性以及风险识别与安全生成之间的差距。 |
| [^359] | [Multilingual Reasoning Gym: Multilingual Scaling of Procedural Reasoning Environments](https://arxiv.org/abs/2603.10793) | 该论文提出了多语言推理体育馆，将程序化生成可验证推理问题的能力扩展至14种语言，并利用其平行性实现大规模跨语言数据生成，可直接服务于可验证奖励强化学习与模型评估。 |
| [^360] | [GhazalBench: Canonical Verse Access in LLMs across Persian Ghazals and Shakespearean Sonnets](https://arxiv.org/abs/2603.09979) | 该论文提出了GhazalBench——首个受伊朗引用与补全经典诗句文化实践启发的基准，用于在受控提示条件下评估大语言模型访问波斯加扎勒诗与莎士比亚十四行诗等经典诗句精确原文的能力，并强调记忆在此类场景中是功能性优势而非缺陷。 |
| [^361] | [Training-free L2-Accented Speech Generation](https://arxiv.org/abs/2603.07550) | 该论文提出了一种无需训练的二语口音语音生成框架，通过将音系规则与预训练多语言TTS模型相结合，在无需口音数据和目标口音说话人嵌入的情况下，生成可控且自然的二语口音英语。 |
| [^362] | [Just on Time: Token-Level Early Stopping for Diffusion Language Models](https://arxiv.org/abs/2602.11133) | 本文提出一种无需训练的词元级早停方法，利用模型预测和局部上下文的轻量级信号动态判断每个词元的收敛时机并提前冻结，大幅减少扩散语言模型的去噪步数，在保持生成质量的同时显著提升生成效率。 |
| [^363] | [Jailbreaking LLMs via Calibration](https://arxiv.org/abs/2602.00619) | 该论文将大语言模型的安全对齐建模为统计校准失准问题，提出在损失函数对偶空间中运作的“梯度偏移”聚合规则并证明其条件极小极大最优性，从而有效提升对大语言模型的越狱攻击成功率。 |
| [^364] | [Model-Aware Tokenizer Transfer](https://arxiv.org/abs/2510.21954) | 提出MATT方法，通过注意力影响建模（AIM）将源模型的词元间通信模式蒸馏到使用新分词器的目标模型中，利用注意力行为指导嵌入初始化与适应，提升大语言模型向低资源或不同文字语言迁移的效果。 |
| [^365] | [Rethinking LLM Evaluation: Can We Evaluate LLMs with 200x Less Data?](https://arxiv.org/abs/2510.10457) | 提出EssenceBench框架，利用迭代遗传算法结合基于适应度的子集搜索与基于归因的样本搜索，将基准测试压缩至原有规模的1/200，同时保持分数预测准确性和模型排名一致性。 |
| [^366] | [Large Language Model Unlearning Under the Microscope: A Benchmark Study](https://arxiv.org/abs/2510.07626) | 该论文提出了一个将十二种大语言模型遗忘方法归纳为三大方法家族的系统性分类体系，并重新审视了遗忘有效性、效用保留和鲁棒性的评估方法，揭示了当前以多项选择题准确率为主导的评估方式的局限性。 |
| [^367] | [What Is The Political Content in LLMs' Pre- and Post-Training Data?](https://arxiv.org/abs/2509.22367) | 该研究首次量化了大语言模型预训练与后训练数据中的政治内容，发现所有训练数据集均系统性地偏向左翼内容，且数据中的政治立场与模型的政治行为表现密切相关。 |
| [^368] | [Ad hoc conceptual pacts generalize to undiscussed objects](https://arxiv.org/abs/2509.05566) | 对话互动中形成的临时概念契约并非仅仅为物体贴标签，而是会重塑参与者的概念表征，使其对未讨论过的新对象的描述也趋于一致，且这种泛化随相似度非线性衰减。 |
| [^369] | [Putnam-AXIOM: A Functional and Static Benchmark for Measuring Higher Level Mathematical Reasoning in LLMs](https://arxiv.org/abs/2508.08292) | 该论文提出了Putnam-AXIOM基准，包含522道普特南数学竞赛题目及其程序化生成的100个功能变体，构成一个抗训练数据污染的测试平台，用于评估大语言模型的高级数学推理能力，结果显示即使最强的o1-preview模型准确率也仅约42%。 |
| [^370] | [MLLM-CTBench: A Benchmark for Continual Instruction Tuning with Reasoning Process Diagnosis](https://arxiv.org/abs/2508.08275) | 该论文提出了MLLM-CTBench基准，其核心创新在于建立了联合评估最终答案准确性与推理过程质量的多维评估框架，利用思维链轨迹诊断灾难性遗忘，并在统一协议下大规模评估了八种持续学习算法在多模态大语言模型持续指令微调中的表现。 |
| [^371] | [On Evaluating and Improving LLM-generated Scientific Concept Explanations](https://arxiv.org/abs/2508.03990) | 本文构建了一个涵盖六个学科、由十个LLM生成的124,640条科学概念解释的大规模数据集，并提出基于五项细粒度原则的评估框架，发现所有LLM在实用性方面存在普遍弱点。 |
| [^372] | [When Does Fine-Tuning Extract Stored Knowledge? A Relation-Covering Theory for One-Layer Transformers](https://arxiv.org/abs/2508.00901) | 论文提出了“关系覆盖”理论，证明微调无需重新遍历所有存储的事实，只要覆盖足够多的预训练中编码事实的潜在关系模板方向，单层Transformer就能通过问答提示触发并提取已存储的知识。 |
| [^373] | [Uncovering Cross-Linguistic Disparities in LLMs using Sparse Autoencoders](https://arxiv.org/abs/2507.18918) | 该研究利用稀疏自编码器分析Gemma-2-2B在10种语言、26个残差层上的激活模式，首次系统性揭示了中低资源语言存在显著更低的激活差距，并通过LoRA激活感知微调大幅提升了这些语言的激活水平。 |
| [^374] | [Understanding Learner-LLM Chatbot Interactions and the Impact of Prompting Guidelines](https://arxiv.org/abs/2504.07840) | 本研究通过教育实验引入并比较了三种提示指南（包括任务特定框架与基线方法），以探究学习者与大语言模型聊天机器人交互中有效提示的作用。 |
| [^375] | [Small Language Models (SLMs) Can Still Pack a Punch: A survey (updated 2026)](https://arxiv.org/abs/2501.05465) | 本综述通过分析约160篇论文，证明参数量在10亿至80亿之间的小语言模型（SLMs）能够达到甚至超越大语言模型的性能，并系统总结了构建SLM的技术及其有效规模的定义。 |

# 详细

[^1]: 模仿会引入教师的错误；选择则会强化学生自身的错误

    Imitation Imports a Teacher's Mistakes; Selection Entrenches the Student's Own

    [https://arxiv.org/abs/2612.11691](https://arxiv.org/abs/2612.11691)

    该论文提出以教师的错误作为“示踪剂”来追踪模型间知识传递，并证明模仿式学习（如蒸馏）会以权重 $1-p$ 引入教师独有的、学生从未犯过的错误，而基于学生自身样本选择的学习方法只会强化学生已有的错误倾向，不会带来新错误。

    

    当一个模型向另一个模型学习时，它们之间究竟传递了什么？正确答案无法回答这个问题，因为一个被导入的答案看起来与学生本来就会给出的答案没有区别。而教师的错误可以回答：每个错误都是一个来源明确的“示踪剂”。我们追踪教师的自然错误经过三条后训练路径（蒸馏教师的推理过程、在学生自身达到教师答案的样本上进行微调、以及以这些答案作为奖励的强化学习），并在其训练问题的新版本上测试每个错误，同时与标签正确的随机化孪生问题作对照。一个量贯穿组织了所有结果：学生已经给出某个标签的概率 $p$。我们证明，模仿以权重 $1-p$ 引入一个标签，在学生从未给出该标签的地方引入最困难；而任何在学生自身样本中进行选择的学习者，其引入权重在 $p=0$ 处趋于消失。因此，蒸馏会导入学生从未犯过的错误。

    arXiv:2612.11691v1 Announce Type: cross  Abstract: When one model learns from another, what crosses between them? Correct answers cannot say, because an imported answer looks like one the student already knew. A teacher's mistakes can: each is a tracer with a known owner. We follow teachers' natural mistakes through three routes of post-training (distilling the teacher's reasoning, fine-tuning on the student's own samples that reach the teacher's answers, and reinforcement learning rewarded by those answers) and test each mistake on new versions of its training problem, against a randomized twin whose label is correct. One quantity organizes the results: the probability $p$ with which the student already gives a label. We prove that imitation pulls a label with weight $1-p$, hardest where the student never gives it, while every learner that selects among the student's own samples pulls with a weight that vanishes at $p=0$. Distillation therefore imports mistakes the student never made.
    
[^2]: MedNav：通过导航指南图谱实现基于证据的手术操作编码

    MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding

    [https://arxiv.org/abs/2612.11687](https://arxiv.org/abs/2612.11687)

    MedNav通过将大语言模型的推理锚定在由编码指南构建的可执行知识图谱上，并配合确定性规则执行器和人机交互问答机制，实现了可追溯、可审查的手术操作自动编码。

    

    手术操作编码将每份手术记录转换为决定报销与合规性的当前程序术语（CPT）编码，因此每个编码都必须基于记录中的事实，并遵守每年都在变化且相互关联的账单规则。我们提出了MedNav，它将大语言模型（LLM）的推理建立在由编码指南编译而成的可执行知识图谱上。LLM作为智能体只能通过工具来导航图谱，并在记录每个事实时引用手术记录原文；一个确定性执行器负责选择编码、执行所有已编码的规则，并在关键事实尚未确定时向外科医生提出有针对性的问题。临床工作区以可审查的推理轨迹形式向编码员展示导航路径，并让外科医生能够一键回答问题；该图谱可与任何兼容的LLM配合使用，无需微调。在来自Jefferson Health神经外科的1,965份真实手术记录上，使用四个开源权重模型进行了测试。

    arXiv:2612.11687v1 Announce Type: cross  Abstract: Procedure coding turns each operative note into Current Procedural Terminology (CPT) codes that determine reimbursement and compliance, so every code must follow from documented facts and obey interacting billing rules that change every year. We present MedNav, which grounds large language model (LLM) reasoning in an executable knowledge graph compiled from coding guidelines. The LLM acts as an agent that can only navigate the graph through tools, quoting the note for each fact it records; a deterministic executor selects the codes, enforces every encoded rule, and asks the surgeon a targeted question wherever a deciding fact remains unresolved. A clinical workspace shows coders the navigation path as a reviewable reasoning trace and lets surgeons answer questions with one tap; the graph works with any compatible LLM without fine-tuning. On 1,965 real operative notes from Jefferson Health neurosurgery, with four open-weight models serv
    
[^3]: HIVE：面向协作式多智能体语言模型的图值概率潜在记忆

    HIVE: Graph-Valued Probabilistic Latent Memory for Cooperative Multi-Agent Language Models

    [https://arxiv.org/abs/2612.11675](https://arxiv.org/abs/2612.11675)

    该论文提出HIVE架构，以持久的概率潜在图作为学习到的潜在通信介质，整合多智能体的分布式经验并直接调节各智能体的观测与策略网络，从而通过学习到的组织与协调来扩展集体智能，突破了传统“解码为语言再重新编码”的多智能体通信范式。

    

    超越单纯扩展单个模型容量的思路，我们研究通过学习到的组织方式、协调机制与集体适应来扩展智能。多智能体语言模型系统通常通过将内部表示解码为语言，再对所得消息重新编码来进行通信。我们假设，一种学习得到的潜在通信介质可以通过在持久表示中整合分布式证据并直接调节智能体的计算，来改善这种信息-计算权衡。我们提出了 HIVE（Hierarchical Intelligence via Emergence，经由涌现实现分层智能），这是一种面向集体自适应语言模型的架构，其中持久的概率潜在图吸收分布式经验，并为各个智能体的观测网络与策略网络生成不同的 SALM 式适配。该图将潜在节点数量与智能体数量解耦，允许异构骨干网络、有向通信……

    arXiv:2612.11675v1 Announce Type: cross  Abstract: Beyond scaling individual model capacity, we investigate scaling intelligence through learned organization, coordination, and collective adaptation. Multi-agent language model systems typically communicate by decoding internal representations into language and re-encoding the resulting messages. We hypothesize that a learned latent communication medium can improve this information-computation trade-off by integrating distributed evidence in a persistent representation and directly modulating agent computation. We introduce HIVE (Hierarchical Intelligence via Emergence), an architecture for collectively adaptive language models in which a persistent probabilistic latent graph assimilates distributed experience and generates distinct SALM-style adaptations of individual observation and policy networks. The graph decouples the number of latent nodes from the number of agents and permits heterogeneous backbones, directed communication and 
    
[^4]: SindhiLLM：通过持续预训练、监督微调与词表兼容性将TinyLlama适配至信德语

    SindhiLLM: Continued Pretraining, Supervised Fine-Tuning, and Vocabulary Compatibility in Adapting TinyLlama to Sindhi

    [https://arxiv.org/abs/2612.11651](https://arxiv.org/abs/2612.11651)

    该研究通过持续预训练、监督微调与重建42,681词条词表，将TinyLlama-1.1B适配为信德语模型SindhiLLM，显著提升了冻结表征分类性能，但同时揭示了提示式生成能力薄弱、事实问答有限及通用能力下降等低资源语言适配的关键挑战。

    

    SindhiLLM通过持续预训练（CPT）在391万行文本上、以及监督微调（SFT）在155,136条指令上，将TinyLlama-1.1B适配至信德语。两项工作均采用了低秩适配（LoRA）以及重建的包含42,681个词条的词表。从预训练的TinyLlama到SFT，基于冻结表征训练的分类器在新闻分类任务上宏F1从0.8605提升至0.9298，情感分类从0.7066提升至0.7988，提升主要来自CPT。自然语言推理探测仍低于基线。在提示方式下，SFT检查点在新闻任务上仅获得0.1455的宏F1，情感和推理任务均为零。事实性问答达到0.2406的token F1，精确匹配为零。翻译和音译分别达到7.61和8.09的chrF++。源数据重叠限制了新闻困惑度、情感及事实性答案结果的可解释性。HellaSwag归一化准确率在CPT后从60.7%降至28.9%，分词器在这一下降中的作用仍未解决。（摘要原文末尾在"On 200"处截断）

    arXiv:2612.11651v1 Announce Type: cross  Abstract: SindhiLLM adapts TinyLlama-1.1B to Sindhi through continued pretraining, or CPT, on text from 3.91 million rows and supervised fine-tuning, or SFT, on 155,136 instructions. Both used low-rank adaptation and a rebuilt 42,681-entry vocabulary. From pretrained TinyLlama to SFT, classifiers fitted to frozen representations improved from 0.8605 to 0.9298 macro F1 for news and from 0.7066 to 0.7988 for sentiment, mostly by CPT. The natural language inference probe remained below baseline. Under prompting, the SFT checkpoint scored 0.1455 macro F1 for news and zero for sentiment and inference. Factual question answering reached 0.2406 token F1 with zero exact matches. Translation and transliteration reached 7.61 and 8.09 chrF++. Source overlap limits interpretation of news perplexity, sentiment and factual answers. HellaSwag normalized accuracy fell from 60.7% to 28.9% after CPT. The tokenizer's role in this decline remains unresolved. On 200
    
[^5]: 结果门控的重读信用分配：面向有据RLVR的零超参数词元级信用分配方法

    Outcome-Gated Reread Credit: Zero-Hyperparameter Token-Level Credit Assignment for Grounded RLVR

    [https://arxiv.org/abs/2612.11646](https://arxiv.org/abs/2612.11646)

    提出零超参数的词元级信用分配方法ARG，仅对混合型失败样本调用冻结的单次重读片段标注器来定位错误词元，避免均匀负更新误伤有依据的事实和有效语法。

    

    诸如GRPO和Dr.GRPO等组相对RLVR（可验证奖励强化学习）方法会将单一标量序列优势均匀地广播到失败 rollout 的每一个词元上。在有据生成（工具日志报告、API函数调用、基于检索的摘要）中，大多数失败是混合型的：一个不支持的值或对干扰行的错误复制会使原本准确的回答失效，因此均匀的负更新会在惩罚错误片段的同时也惩罚了有依据的事实和有效的语法结构。我们提出了 Asymmetric-Reread-GRPO（ARG），一种面向有据 RLVR 的零超参数词元级信用分配规则。ARG 对成功的 rollout（A_i > 0）、同质组（A_i = 0）以及解析失败保持均匀更新，仅对语法有效但属于混合组的失败（A_i < 0）调用一个冻结的单次重读片段标注器（不生成任何词元、不引入任何新的可训练参数）。给定词元不支持概率 p_it ∈ [0, 1]，ARG 应用居中权重 w_it = 1 +

    arXiv:2612.11646v1 Announce Type: new  Abstract: Group-relative RLVR methods such as GRPO and Dr.GRPO broadcast a single scalar sequence advantage uniformly across every token of a failed rollout. In grounded generation (tool-log reporting, API function calling, retrieval-grounded summarization), most failures are mixed: one unsupported value or distractor-row copy invalidates an otherwise accurate response, so uniform negative updates penalize supported facts and valid syntax alongside the error span. We introduce Asymmetric-Reread-GRPO (ARG), a zero-hyperparameter token-level credit assignment rule for grounded RLVR. ARG leaves successful rollouts ($A_i > 0$), homogeneous groups ($A_i = 0$), and parse failures uniform, invoking a frozen single-pass reread span tagger (zero generated tokens, zero new trainable parameters) solely on syntactically valid mixed-group failures ($A_i < 0$). Given token unsupported probabilities $p_{it} \in [0, 1]$, ARG applies centered weights $w_{it} = 1 +
    
[^6]: 幸运答案的痕迹：在链式跟随任务上测量置信度

    The Trace of a Lucky Answer: Measuring Confidence on Chain-Following Tasks

    [https://arxiv.org/abs/2612.11641](https://arxiv.org/abs/2612.11641)

    该研究通过反事实编辑链式任务中决定答案的关键事实，发现在多跳推理中大多数“正确”答案其实只是碰巧对的，模型置信度虽仍能区分对错（AUROC 0.59–0.72），但其信号主要来自与问题无关的池化上下文信息，而非真正针对问题的特定证据。

    

    置信度门控利用模型的第一个答案来决定是否投入更多计算。我们探究这样一个问题：当决定答案的事实发生改变而答案保持不变时，置信度究竟能“知道”什么。在列出记录链的提示中，编辑所查询链条末端的数值会使正确的二元答案发生反转。如果模型的答案保持不变，那么两个答案中只有一个纯属碰巧是对的，而置信度只能通过这次编辑对分数改变的程度来将其与错误的孪生答案区分开。在一跳以上的任务中，在我们测试的12个参数量从7B到763B的开源模型中，有11个模型的大多数正确答案在上述意义上是“幸运”的，但置信度仍能将它们排在错误孪生答案之上（AUROC 0.59–0.72）。第二次编辑——针对问题并未询问的链条末端——表明这种信号大部分是汇集性的，而非针对问题的特定信息：决定性的数值只是作为页面上的众多候选值之一来影响置信度。当链条条目从6增加到36时……

    arXiv:2612.11641v1 Announce Type: new  Abstract: A confidence gate uses a model's first answer to decide whether to spend more computation. We ask what confidence can know about answers that stay the same when the fact deciding them changes. In prompts that list chains of records, editing the value at the end of the queried chain reverses the correct binary answer. If the model's answer stays the same, one of the two answers is right only by luck, and confidence can tell it from its wrong twin only through how far the edit moved the score. Beyond one hop, in eleven of the twelve open models we test from 7B to 763B parameters, most correct answers are lucky in this sense, yet confidence still ranks them above their wrong twins (AUROC 0.59-0.72). A second edit, to the end of a chain the question did not ask about, shows that most of this signal is pooled, not specific to the question: the deciding value moves confidence as one candidate among the values on the page. From 6 to 36 chain en
    
[^7]: 许多良性错误胜过少数严重错误：评估幻觉严重程度

    Many Benign Errors are Better than A Few Severe Ones: Evaluating Hallucination Severity

    [https://arxiv.org/abs/2612.11636](https://arxiv.org/abs/2612.11636)

    该论文提出从“不合理性”和“影响”两个可解释维度量化摘要幻觉严重程度的框架，发现许多幻觉其实是合理且良性的，说明二元事实性标签不足以准确评估幻觉。

    

    先前关于摘要事实性评估的工作大多将幻觉视为二元属性，即内容要么得到参考文献支持，要么得不到支持。然而，现代大语言模型日益生成超出字面源文本的摘要，包括仅部分基于源文本的推断和言外之意。这类内容的事实严重性可能差异很大——从良性的合理推断到有严重后果的歪曲，而二元标签无法区分二者。因此，我们提出了一个沿两个可解释维度量化幻觉严重程度的框架：不合理性（给定源文本或一般知识时，某个片段有多不合理）和影响（若被当作真实情况，其误导或造成伤害的潜力）。将该框架应用于跨领域模型生成内容的标注后，我们发现许多幻觉既合理又良性，这表明并非所有幻觉……

    arXiv:2612.11636v1 Announce Type: cross  Abstract: Prior work on evaluating factuality in summarization has largely treated hallucinations as binary property, where content is either supported by the reference or it is not. However, modern LLMs increasingly generate summaries that go beyond the literal source, including inferences and implicatures that are only partially grounded in it. The factual severity of such content can vary widely---from benign reasonable inferences to consequential distortions, and a binary label cannot distinguish between the two. We therefore propose a framework for quantifying hallucination severity along two interpretable dimensions: implausibility (how unreasonable a span is given the source or general knowledge) and impact (its potential to mislead or cause harm if assumed true). Applying this framework to obtain annotations on model generations across domains, we find that many hallucinations are both plausible and benign, indicating that not all halluc
    
[^8]: 学习的KV缓存补偿究竟修复了什么

    What Learned KV-Cache Compensation Actually Repairs

    [https://arxiv.org/abs/2612.11620](https://arxiv.org/abs/2612.11620)

    本文提出CalKV补偿方法，并通过实验证明联合校准的学习型KV缓存补偿修复的主要是与被丢弃内容无关的系统性偏移，因此相同大小的无统计信息适配器即可达到同等效果。

    

    压缩预训练Transformer键值（KV）缓存的方法会保留部分历史token并丢弃其余token，许多方法还会为被丢弃的token添加紧凑的补偿，例如它们的平均键和值。无需训练的补偿作用甚微，而我们设计的学习型补偿只有在所有压缩层针对完整模型的预测进行联合校准时才有效；若逐层拟合则毫无增益。我们探究这种校准究竟修复了什么。我们的补偿方法CalKV使用两个小型网络来修正被丢弃token的平均键和值。即使使用另一文档的统计信息（而非其自身的），它仍能保留82-92%的增益，而一个相同大小、不使用任何统计信息的适配器在我们测试的两个模型上均能达到与之相当的效果。因此，联合校准所修复的主要是一种不依赖于被丢弃内容的系统性偏移，这也解释了为什么存储容量大65倍的循环状态并未表现更佳。

    arXiv:2612.11620v1 Announce Type: cross  Abstract: Methods that compress the key-value (KV) cache of a pretrained Transformer keep some past tokens and discard the rest, and many add a compact compensation for the discarded tokens, such as their mean key and value. Training-free compensations help little, and the learned ones we designed help only if all compressed layers are calibrated together against the full model's predictions; fitted layer by layer, they give no gain. We ask what such a calibration repairs. Our compensation, CalKV, corrects the discarded tokens' mean key and value with two small networks. Given another document's statistics instead of its own, it keeps 82-92% of its gain, and an adapter of the same size that sees no statistics matches it on both models we tested. What joint calibration repairs is therefore mostly a systematic shift that does not depend on the discarded content, which explains why a recurrent state that stores 65 times more does no better; the doc
    
[^9]: 当知识过时：环境漂移下GUI智能体中外化知识的评估与修复

    When Knowledge Goes Stale: Evaluating and Repairing Externalized Knowledge in GUI Agents under Environment Drift

    [https://arxiv.org/abs/2612.11614](https://arxiv.org/abs/2612.11614)

    该论文提出WebArena-Drift诊断基准与MemoryRepair记忆修复方法，首次系统评估并修复环境漂移导致的GUI智能体记忆失效问题，实验发现约四分之一的漂移前记忆会变得陈旧，而针对性记忆修复可有效缓解由此造成的性能损失。

    

    记忆增强的网页智能体会复用来自过去轨迹的知识，但界面和工作流的变化可能使这些知识变得陈旧并产生误导。我们提出了WebArena-Drift，一个受控的诊断基准，它在保持任务可行性的同时改变UI元素和工作流转换。据此，我们研究了三个问题：（1）界面和工作流漂移是否会使漂移前的记忆变得陈旧；（2）漂移如何影响这些记忆对GUI智能体的效用；（3）针对性的记忆修复能否缓解由此导致的效用损失。为解决第三个问题，我们进一步提出了MemoryRepair，它通过重新探索源任务来选择性地更新与失败执行相关的记忆，并将更新应用于后续任务。我们的实验表明，漂移后约有四分之一的漂移前记忆条目被判定为陈旧，同时使用记忆带来的性能增益也随之下降。

    arXiv:2612.11614v1 Announce Type: new  Abstract: Memory-augmented web agents reuse knowledge from past trajectories, but changes to interfaces and workflows can make this knowledge stale and misleading. We introduce WebArena-Drift, a controlled diagnostic benchmark that changes UI elements and workflow transitions while preserving task feasibility. Accordingly, we investigate three questions: (1) whether interface and workflow drift renders pre-drift memories stale; (2) how drift affects the utility of these memories for GUI agents; and (3) whether targeted memory repair can mitigate any resulting loss in utility. To address the third question, we further propose MemoryRepair, which selectively updates memories implicated in failed executions by re-exploring their source tasks, with updates applied to subsequent tasks. Our experiments show that roughly one quarter of pre-drift memory entries are judged stale after drift, alongside a decline in the performance gains from using memory. F
    
[^10]: 可解码性评估基准：语言模型能否识别出学习者尚无法阅读的词语？

    The Decodability Assessment Benchmark: Can Language Models Identify the Words a Learner Cannot Yet Read?

    [https://arxiv.org/abs/2612.11601](https://arxiv.org/abs/2612.11601)

    该论文提出了“可解码性评估基准”，通过将文本与学习者知识画像配对，衡量语言模型能否准确判断学习者在英语和斯瓦希里语文本中尚无法解码的词语，从而为利用AI生成适合早期识字教育的可解码文本奠定基础。

    

    早期识字能力取决于儿童能否阅读那些他们可以运用已学知识进行拼读的文本，这类文本被称为“可解码文本”。这类文本在英语中资源丰富，但在斯瓦希里语以及许多中低收入国家所使用的其他语言中却十分稀缺。利用人工智能生成可解码文本，需要模型能够针对特定的学习者，判断哪些词语是该学习者目前能够解码、哪些尚不能解码的。可解码性评估基准衡量的正是这一能力。每个基准条目都将一段文本与学习者的知识画像进行配对，模型必须列出文本中该学习者尚不能解码的所有词语。正确答案来自一个确定性的可解码性工具，该工具编码了由基础识字领域专家制定的规则，并旨在与每种语言现有的教学范围和序列资源保持一致。研究团队在991个英语条目和1,000个斯瓦希里语条目上对模型进行了评估，并报告了45个英语模型和49个斯瓦希里语模型的表现。

    arXiv:2612.11601v1 Announce Type: new  Abstract: Early literacy depends on children reading text they can sound out using what they have been taught. Text like this is called decodable. It is abundant in English but scarce in Kiswahili and many other languages used in low- and middle-income countries. Generating decodable text with AI requires a model to judge, for a given learner, which words that learner can and cannot yet decode. The Decodability Assessment benchmark measures this capability. Each benchmark item pairs a text with a learner's knowledge profile, and the model must list every word in the text that the learner cannot yet decode. The correct answers come from a deterministic decodability tool that encodes rules developed with foundational literacy experts, created to align with existing scope and sequence resources for each language.   We evaluated models on 991 English and 1,000 Kiswahili items and report the 45 English and 49 Kiswahili models. We score models by adjust
    
[^11]: Co-RAG：面向情感支持的认知扭曲感知检索增强生成

    Co-RAG: Cognitive-Distortion-Aware Retrieval-Augmented Generation for Emotional Support

    [https://arxiv.org/abs/2612.11526](https://arxiv.org/abs/2612.11526)

    Co-RAG将检索条目重新定义为与有序支持策略序列相链接的细粒度认知扭曲单元，实现了认知扭曲感知的情感支持回应生成，在自动评估和盲评中均优于直接生成及现有RAG方法。

    

    检索增强生成可以利用历史支持案例来进行情感支持回应的生成。然而，完整案例之间的语义相似度只是一个间接的检索目标：事件和话题的重叠可能占据主导地位，而未能明确确保检索到的案例能够应对相同的认知问题。我们提出了面向具有可识别认知扭曲案例的Co-RAG。Co-RAG并不为完整案例添加标签，而是将每个可检索条目重新定义为细粒度的认知扭曲单元，并通过源证据将其与人类回应中的有序支持策略序列相链接。对于新的帖子，它会识别此类单元，检索对齐的条目，并将其策略序列作为可选的组织指导。在PsyQA数据集上，Co-RAG在自动评估中优于直接生成、Naive-RAG和LightRAG，并在盲评中获得最佳的整体质量平均排名。在英文ESConv数据集上的迁移实验也验证了其有效性。（原文摘要在此处截断）

    arXiv:2612.11526v1 Announce Type: cross  Abstract: Retrieval-augmented generation can leverage historical support cases for emotional-support response generation. Yet semantic similarity between complete cases is only an indirect retrieval objective: event and topic overlap may dominate without explicitly ensuring that the retrieved case addresses the same cognitive problem. We propose Co-RAG for cases with identifiable cognitive distortions. Rather than adding labels to complete cases, Co-RAG redefines each retrievable entry as a fine-grained cognitive-distortion unit linked by source evidence to ordered support-strategy sequences from human responses. For a new post, it identifies such units, retrieves aligned entries, and uses their sequences as optional organizational guidance. On PsyQA, Co-RAG outperforms direct generation, Naive-RAG, and LightRAG in automatic evaluation and obtains the best overall-quality mean rank in blinded evaluation. Transfer experiments on English ESConv an
    
[^12]: AI能在反事实世界中进行基于视觉的科学推理吗？

    Can AI Do Visually Grounded Scientific Reasoning in Counterfactual Worlds?

    [https://arxiv.org/abs/2612.11521](https://arxiv.org/abs/2612.11521)

    该论文提出了COSMOS基准测试平台，通过“视觉演绎”方法修改科学定律并生成反事实图像，构建了覆盖五大自然科学的4,923个问题，用于评估视觉语言模型在无法依赖记忆知识的反事实世界中进行基于视觉的科学推理的能力。

    

    大多数科学发现都始于溯因推理——先识别异常现象，再提出假设来解释它。人类最自然地通过视觉来观察这类异常现象，例如正电子就是在云室照片中被发现的。然而，测试视觉语言模型（VLM）能否以这种方式进行推理存在两个障碍：熟悉的现象可以从记忆中的知识得到解释，而任意的视觉异常在科学上并不一定可解释。受此启发，我们引入了反事实科学多模态空间（COSMOS），这是一个用于基于视觉的科学推理的测试平台，包含涵盖五个自然科学领域的1,641张真实与反事实图像上的4,923个问题。COSMOS通过“视觉演绎”来构建：首先修改一条科学定律（例如，让水的折射率随波长增加而增大），然后推断修改后的定律会如何在真实世界的图像中显现（一个颜色顺序反转的彩虹……）

    arXiv:2612.11521v1 Announce Type: cross  Abstract: Most scientific discoveries begin with abduction -- identifying an anomaly and then formulating a hypothesis to explain it. Humans observe such anomalies most naturally through vision, as when the positron was discovered in a cloud-chamber photograph. However, testing whether vision-language models (VLMs) can reason in this way poses two obstacles: familiar phenomena can be explained from memorized knowledge, and arbitrary visual anomalies are not scientifically explainable. Motivated by this, we introduce the Counterfactual Scientific Multimodal Space (COSMOS), a testbed for visually grounded scientific reasoning with 4,923 questions on 1,641 real and counterfactual images across five natural sciences. COSMOS is built by "Visual Deduction": first modifying a scientific law (e.g., letting the refractive index of water increase with wavelength), then inferring how the modified law would manifest in real-world images (a rainbow whose col
    
[^13]: 利用前馈网络输出位移校正AdamW动量

    Correcting AdamW Momentum with Feed-Forward Output Displacements

    [https://arxiv.org/abs/2612.11502](https://arxiv.org/abs/2612.11502)

    该论文提出通过评估AdamW累积动量对前馈网络输出造成的位移，并利用输出梯度的局部目标来校正一阶矩，从而在语言模型训练中以更低困惑度超越标准AdamW。

    

    AdamW的一次优化步骤会同时改变前馈网络（FFN）的两个投影。我们评估其累积动量将如何改变FFN的输出，然后根据来自输出梯度的局部目标对两个一阶矩进行校正。我们在FineWeb-Edu语料上训练的稠密GELU语言模型上测试了该方法，训练了28,800步，并使用118M个预测目标。在验证数据上调整优化器后，我们在新的训练种子和测试文档上比较了冻结的设置。在97.8M参数规模下，AdamW的测试困惑度为47.518，FFN中按矩阵的激活-键控动量（AK）方法为46.864，而我们的校正方法为46.207。配对95%置信区间显示校正方法优于AdamW，而与AK相比差异包含零（不显著）。在9.0M参数规模下，校正方法和AK分别达到69.453和69.560，而AdamW为70.658。在较小宽度的对照实验中，当固定伙伴的试验步长时，其结果也匹配或超越了联合校正。更大的模型显示……

    arXiv:2612.11502v1 Announce Type: cross  Abstract: An AdamW step changes both projections of a feed-forward network (FFN). We evaluate how their accumulated momentum would change the FFN output, then correct both first moments against a local target from the output gradient. We tested the method on dense GELU language models trained on FineWeb-Edu for 28,800 steps and 118M prediction targets. After tuning the optimizers on validation data, we compared frozen settings on new training seeds and test documents. At 97.8M parameters, test perplexity was 47.518 for AdamW, 46.864 for per-matrix activation-keyed momentum (AK) in the FFNs, and 46.207 for our correction. The paired 95% interval favored the correction over AdamW and included zero against AK. At 9.0M, the correction and AK reached 69.453 and 69.560, respectively, versus 70.658 for AdamW. Controls at smaller widths also matched or improved on the joint correction when the partner's trial step was held fixed. The larger model shows 
    
[^14]: 分解3D问答中的语言先验与视觉贡献：答案究竟从何而来？

    Decomposing Language Priors and Visual Contributions in 3DQA: Where Do Answers Come From?

    [https://arxiv.org/abs/2612.11495](https://arxiv.org/abs/2612.11495)

    该论文提出ATOM可加性分解框架，揭示3D问答中仅凭语言先验就能达到接近完整模型的准确率，并系统量化了视觉输入（尤其是联合输入分支）的真实贡献。

    

    arXiv:2612.11495v1 公告类型：cross 摘要：3D问答（3DQA）的总体准确率掩盖了模型是如何利用语言和视觉输入的。我们在三个层面上分离证据。在数据集层面（独立于任何模型），一个粗粒度的词汇先验在Real-3DQA（SQA3D的过滤子集）上达到14.2的精化精确匹配分数，接近一个仅使用文本的学习型分类器的15.7。然而，该先验正确回答了153个该分类器无法回答的问题，这表明基准测试筛选应当检查每个基线分别正确回答了哪些问题。在单个模型内部，我们提出了ATOM，其语言分支、仅点云分支、仅图像分支和联合输入分支以可加方式贡献于每个答案logit，并对这些读数进行坍缩、先验对齐以及与人类判断一致性的筛查。在ATOM的视觉分支中，移除联合输入分支造成最大幅度的观测准确率下降，即使在各分支大小匹配的情况下也是如此。在ATOM、DSPNet和Chat-Scene三个模型中，完全替换图像输入str（原文在此处截断）……

    arXiv:2612.11495v1 Announce Type: cross  Abstract: Aggregate accuracy in 3D question answering (3DQA) obscures how models use language and visual inputs. We separate evidence at three scopes. At the dataset level, independent of any model, a coarse lexical prior reaches 14.2 refined exact match on Real-3DQA, a filtered subset of SQA3D, close to the 15.7 of a learned text-only classifier. Yet the prior answers 153 questions that the classifier misses, showing why benchmark screening should examine which questions each baseline answers correctly. Within one model, we introduce ATOM, whose language, point-only, image-only, and joint-input branches contribute additively to each answer logit, and screen these readouts for collapse, prior alignment, and agreement with human judgments. Among ATOM's visual branches, removing the joint-input branch produces the largest observed accuracy loss, including when branch sizes are matched. Across ATOM, DSPNet, and Chat-Scene, fully replacing image-str
    
[^15]: 逐字符进行：极其简单且成本高效的黑盒模型一致性测试

    One Character at a Time: Frustratingly Simple and Cost-Efficient Black-Box Model Equality Testing

    [https://arxiv.org/abs/2612.11470](https://arxiv.org/abs/2612.11470)

    本文提出一种极其简单且低成本的黑盒模型一致性测试方法，只需让候选模型与可信参考模型每次响应输出一个字符，再通过总变差距离和配对置换检验比较其分布，即可对第三方大语言模型API进行可靠的审计。

    

    第三方大型语言模型API的用户可能几乎没有直接证据证明所提供的模型与宣传的模型一致。黑盒模型一致性测试提供了一种实用的审计机制，但现有方法可能需要大量查询、长文本生成或成本高昂的查询优化阶段。我们研究了是否能够以最少的资源实现可靠审计，并发现了一种极其简单却有效的一致性测试策略，即每次模型响应仅请求一个字符。我们的方法要求候选模型和可信参考模型均从固定字母表中输出一个符号。重复的响应产生经验类别分布，我们使用总变差距离和配对置换检验对其进行比较。我们采用成本与统计功效的协议来评估该方法，通过同模型和不同模型的对比来评估第一类错误和第二类错误。全面的实证评估表明……（原文摘要在此处截断）

    arXiv:2612.11470v1 Announce Type: cross  Abstract: Users of third-party large language model APIs may have little direct evidence that the served model matches the advertised one. Black-box model equality tests offer a practical auditing mechanism, but existing methods can require many queries, long generations, or a costly query optimization stage. We study whether reliable auditing is possible with minimal resources and find a frustratingly simple yet effective equality-testing strategy that requests only one character per model response. Our method asks both the candidate and a trusted reference model to output one symbol from a fixed alphabet. Repeated responses yield empirical categorical distributions, which we compare using total variation (TV) distance and a paired permutation test. We evaluate our method using a cost-versus-statistical-power protocol, with same-model and different-model comparisons to assess Type I and Type II errors. Comprehensive empirical evaluation shows t
    
[^16]: Syntheto：通过流水线搜索优化差分隐私合成文本的效用

    Syntheto: Optimizing the Utility of Differentially Private Synthetic Text with Pipeline Search

    [https://arxiv.org/abs/2612.11466](https://arxiv.org/abs/2612.11466)

    提出了Syntheto框架，将现有差分隐私文本合成方法组合成流水线，通过端到端隐私核算校准隐私预算并私密搜索最优流水线，从而自动最大化差分隐私合成文本的效用。

    

    差分隐私（DP）合成文本能够在私有数据上进行数据共享和大语言模型（LLM）开发，同时为数据所有者提供正式的隐私保证。已有大量研究工作开发了用于DP计算和数据合成的算法，从业者会精心构建数据合成流水线，以便在满足“隐私预算”的前提下最大化合成数据的效用。可以预见，没有任何单一的合成方法能够为从业者所面向的多样化应用和领域产出最佳数据。对数据合成流水线进行精心设计和定制化改进的需求，限制了既能优化效用又能确保隐私的DP合成数据的实际应用。为解决这一问题，我们提出了Syntheto，这是一个将现有DP文本合成方法组合成数据合成流水线的框架，它通过紧凑的端到端核算将每个流水线校准到从业者的隐私预算，并私密地搜索最优流水线。

    arXiv:2612.11466v1 Announce Type: cross  Abstract: Differentially private (DP) synthetic text enables data sharing and LLM development on private data while providing a formal privacy guarantee to data owners. A rich line of work has developed algorithms for DP computations and data synthesis, and practitioners carefully construct data synthesis pipelines to maximize the utility of synthesized data while satisfying a "privacy budget". Expectedly, no single synthesis method results in the best data for the diverse applications and domains practitioners target. The need for careful design and bespoke improvement of data synthesis pipelines limits the uptake of DP synthetic data that optimizes utility while ensuring privacy. We tackle this by introducing Syntheto, a framework that composes existing DP text-synthesis methods into data synthesis pipelines, calibrates every pipeline to the practitioner's privacy budget with tight end-to-end accounting, and privately searches for the pipeline
    
[^17]: 潜在深度递归揭示多模态大语言模型的后训练动态

    Latent Depth Recursion Reveals Post-Training Dynamics in Multimodal LLMs

    [https://arxiv.org/abs/2612.11435](https://arxiv.org/abs/2612.11435)

    该论文提出“递归预算”这一度量指标，通过穷举小型封闭递归族中的所有路由，追踪LLM和多模态LLM在多模态持续预训练、监督微调和强化学习等后训练各阶段中递归结构的动态变化。

    

    最近的研究表明，冻结的大型语言模型（LLM）可以通过重新执行自身的某层模块来纠正自己的预测。先前的方法在推理时利用这种递归结构，要么通过搜索合适的重复模块，要么通过训练一个路由器来选择。这些评估针对的是预训练或指令微调的LLM，而实际部署的模型则经历更长的训练流程，包括多模态持续预训练、监督微调和强化学习。我们研究这些方法所依赖的递归结构是否能在这一流水线中保留下来。我们通过穷举评估一个小型封闭递归族中的每条路由，测量“递归预算”——即默认前向传播出错但某些递归路由能做对的实例比例。通过在多个LLM和多模态LLM（MLLM）系列的训练阶段中跟踪这一指标，我们发现该预算在预训练阶段很大（注：摘要原文在此处被截断，后续内容缺失）。

    arXiv:2612.11435v1 Announce Type: new  Abstract: Recent work has shown that frozen large language models (LLMs) can correct their own predictions by re-executing a block of their own layers. Prior methods exploit this recursive structure at inference time, either by searching for the right block to repeat or by training a router to select one. These evaluations target pretrained or instruction-tuned LLMs, whereas deployed models undergo a longer training pipeline that adds multimodal continual pretraining, supervised fine-tuning, and reinforcement learning. We investigate whether the recursive structure that these methods rely on survives this pipeline. We measure a recursion budget, the fraction of instances that the default forward pass gets wrong but some recursion route gets right, by exhaustively evaluating every route in a small, closed recursion family. Tracking it across the training stages of several LLM and multimodal LLM (MLLM) families, we find that the budget is large in p
    
[^18]: VLX-Decide：一种跨数字与物理环境的多模态智能体“系统一”决策模型

    VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments

    [https://arxiv.org/abs/2612.11416](https://arxiv.org/abs/2612.11416)

    VLX-Decide 是一种能在单次前向传播中直接从候选方案中完成决策的“系统一”多模态模型，其核心创新是结合答案代码预测与可学习门控的读出混合机制，并通过递归自我改进训练，显著提升了多候选场景下的决策准确率。

    

    在数字与物理环境中运行的多模态智能体必须基于当前观测反复在备选方案之间做出选择——从屏幕上的界面元素到可行的机器人轨迹。我们提出 VLX-Decide，这是一种“系统一”决策模型，能够在单次前向传播中将指令和多模态上下文映射为给定候选选项上的概率分布。VLX-Decide 引入了读出混合机制，将答案代码预测与一个可学习的门控相结合，用于将查询与每个候选的表示进行匹配。我们使用递归自我改进训练了 2B 和 27B 两种规模的模型，并将反复出现的评估错误用于指导后续训练轮次。在一项受控的三随机种子文本研究中，MoR 使域内准确率总体提升 1.0 个百分点，在候选数达到十个及以上的问题上提升 4.1 个百分点。在连续的 RSI 轮次中，2B 模型在公开的 Decision Ind（摘要原文在此处截断）上从 35.3 提升至 64.5。

    arXiv:2612.11416v1 Announce Type: cross  Abstract: Multimodal agents operating in digital and physical environments must repeatedly choose among alternatives grounded in the current observation, from interface elements on a screen to feasible robot trajectories. We introduce VLX-Decide, a System 1 decision model that maps an instruction and multimodal context to a probability distribution over supplied candidates in a single forward pass. VLX-Decide introduces a Mixture of Readouts (MoR) that combines answer-code prediction with a learned gate for matching the query to each candidate's representation. We train 2B and 27B models using recursive self-improvement (RSI), with recurring evaluation errors guiding successive training runs. In a controlled three-seed text study, MoR improves in-domain accuracy by 1.0 percentage point overall and by 4.1 points on questions with ten or more candidates. Over successive RSI rounds, the 2B model improves from 35.3 to 64.5 on the public Decision Ind
    
[^19]: SitCom：面向情境化通信辅助的自我中心多方口语对话数据集扩展

    SitCom: Scaling Egocentric Multi-Party Spoken Dialogue for Situated Communication Assistance

    [https://arxiv.org/abs/2612.11378](https://arxiv.org/abs/2612.11378)

    该论文提出“情境化通信辅助”任务，明确了丰富情境转录、对话整体理解与实时问答三项核心能力，并构建了比现有最大多方口语语料库大一个数量级以上的 SitCom 数据集以支撑该方向研究。

    

    多方口语交流在日常生活中无处不在，然而即使是专注的参与者也经常记不清谁说了什么、错过发言轮次，或难以回忆起几分钟前所说的话。随着常开式可穿戴设备日益普及，一个与用户共同聆听的助手可以缓解这种日常摩擦。我们提出了情境化通信辅助：为沉浸在正在进行的多方对话中的用户提供按需支持，且该支持基于用户自身所感知到的自我中心声学场景。我们明确了实现这一能力的三项核心技能：生成包含谁、何时、何地说了什么的丰富情境转录（RST）；对对话进行全面整体的理解；以及在对话进行的同时回答用户查询。为解决该领域长期存在的数据稀缺问题，我们构建了 SitCom——一个规模比此前最大的多方语料库大一个数量级以上的多方口语对话语料库。

    arXiv:2612.11378v1 Announce Type: new  Abstract: Multi-party spoken communication pervades daily life, yet even attentive participants routinely lose track of who said what, miss a turn, or struggle to recall something said minutes earlier. As always-on wearables become commonplace, an assistant that listens alongside the user could ease this everyday friction. We introduce Situated Communication Assistance: on-demand support for users immersed in ongoing multi-party conversations, grounded in the same egocentric acoustic scenes they perceive. We identify three core abilities in realizing this capability: producing a Rich Situated Transcription (RST) of who said what, when, and where; comprehending the conversation holistically; and answering user queries while the conversation is unfolding. To address the persistent data scarcity in this regime, we build SitCom, a multi-party spoken dialogue corpus more than an order of magnitude larger than the largest prior multi-party corpus, pairi
    
[^20]: Callboard：智能代理辅助的发表渠道推荐、发表规划与截止日期跟踪

    Callboard: Agent-Assisted Venue Recommendation, Publication Planning and Deadline Tracking

    [https://arxiv.org/abs/2612.11364](https://arxiv.org/abs/2612.11364)

    Callboard 是一个开源 Web 应用，利用基于大语言模型的智能代理帮助研究者推荐合适的期刊/会议、用贝叶斯可信区间估计录用概率、制定顺序投稿计划，并自动跟踪和推算投稿截止日期。

    

    研究者通常需要手工选择论文发表渠道、规划备选投稿方案并跟踪投稿截止日期，而这往往发生在下一届会议日期公布之前。Callboard 是一个支持上述三个步骤的开源 Web 应用。研究者只需描述自己的研究工作、上传论文草稿或粘贴论文链接，即可看到近期类似论文所发表的期刊和会议。针对具体的手稿，项目工作区会以贝叶斯可信区间估计其在每个候选发表渠道的录用概率。该工作区可比较期刊/会议的声誉、截止日期和审稿周期，并借助一个使用大语言模型（LLM）的应用内智能代理构建顺序投稿计划。研究者可以在个人看板上关注所选的期刊/会议，并通过 iCalendar 订阅源获取即将到来的会议截止日期。一个共享目录将每个关键日期标记为“已确认”或“估计”。系统采用确定性规则推算会议的下一届举办周期，并结合……

    arXiv:2612.11364v1 Announce Type: new  Abstract: Researchers choose publication venues, plan fallback options and track submission deadlines by hand, often before the dates of the next edition are announced. Callboard is an open-source web application that supports all three steps. Researchers describe their work, upload a draft or paste a paper link, and see the journals and conferences where similar recent papers appeared. For a specific manuscript, a project workspace estimates the probability of acceptance at each candidate outlet with a Bayesian credible interval. The workspace compares venue reputation, deadlines and review duration, and builds sequential submission plans with an in-app agent that uses a large language model (LLM). Researchers follow chosen venues on a personal board and receive upcoming conference deadlines in an iCalendar feed. A shared catalogue stores each key date as confirmed or estimated. A deterministic rule projects the next cycle of a conference, and an
    
[^21]: 检验文本转语音连续体中的音素插值用于语音感知研究：Ganong效应的测试

    Examining Phone Interpolation in Text-to-Speech Continua for Speech Perception Research: A Test of the Ganong Effect

    [https://arxiv.org/abs/2612.11353](https://arxiv.org/abs/2612.11353)

    该研究提出了一种利用TTS嵌入空间插值生成语音感知研究用语音连续体的新方法，无需手动操作或重新合成，并通过经典的Ganong效应重复实验验证了其感知效果与传统实验方法相似。

    

    文本转语音（TTS）技术在语音研究中的应用和探讨日益增多。在本文中，我们探索并评估了TTS的一种新颖应用：通过在TTS嵌入空间中进行插值，为语音感知研究生成语音连续体。该过程通过插值这些音素的内部TTS表示，在/p/和/b/之间（例如）创建连续体，无需手动操作或重新合成。聚焦于词首塞音浊化的声学线索，我们评估了TTS插值的声学结果，发现在测量词首塞音浊化的三个线索中——嗓音起始时间（VOT）、除阻后基频（F0）以及后续元音时长——呈现高变异性但总体符合预期的变化。为考察这些连续体如何被感知，我们对一项经典的Ganong效应研究进行了概念性重复实验。我们发现TTS插值的反应模式与高度控制的、更传统的操纵方式所得结果相似（原文在此处截断）。

    arXiv:2612.11353v1 Announce Type: cross  Abstract: Text-to-speech (TTS) technology has increasingly been used and investigated in speech research. Here we pursue and evaluate a novel application of TTS: the generation of phonetic continua for speech perception research by interpolation through a TTS embedding space. This process creates continua between /p/ and /b/ (for example) by interpolating the internal TTS representation for those phones, without manual manipulation or resynthesis. Focusing on word-initial cues to stop voicing, we assess the acoustic result of TTS interpolation, finding high-variability but generally-expected variation in three measured cues to word-initial stop voicing: voice onset time (VOT), post-release F0, and following vowel duration. To examine how these continua are perceived, we carry out a conceptual replication of a classic Ganong effect study. We find similar response patterns for the TTS interpolations to a highly-controlled and more-traditional mani
    
[^22]: cd1：基于连续并行解码的精确似然策略优化强化因果扩散语言模型

    cd1: Reinforcing Causal Diffusion Language Models with Exact Likelihood Policy Optimization over Contiguous Parallel Decoding

    [https://arxiv.org/abs/2612.11346](https://arxiv.org/abs/2612.11346)

    该论文发现因果扩散语言模型沿用的置信度任意顺序解码是有害的，提出连续并行解码使解码轨迹似然可在单次前向传播中被精确计算，并据此提出精确似然策略优化来强化因果扩散语言模型，将平均代码准确率从 53.7% 提升至 63.9%。

    

    因果扩散语言模型（DLM）将扩散模型的并行解码能力与自回归模型的易处理性相结合。然而，现有实践在很大程度上沿用了双向扩散语言模型的解码顺序和强化学习（RL）目标，而针对因果设定特有原则的探索仍然不足。我们证明，从双向扩散语言模型继承的基于置信度的任意顺序解码是有害的，因为它会让模型在其左侧上下文尚未确定之前就提交“跳跃式” token，从而降低推理时的准确率、探索能力和解码速度。采用顺序解码——即每次前向传播提交一段连续的 token 区间——可以在保持并行提交的同时消除跳跃 token，并将平均代码准确率从 53.7% 提升至 63.9%。我们进一步证明，在这种连续并行解码方式下，解码轨迹的似然可以在单次前向传播中被精确计算，并提出了精确似然……（原文摘要在此处截断）

    arXiv:2612.11346v1 Announce Type: new  Abstract: Causal diffusion language models (DLMs) combine the parallel decoding of diffusion with the tractability of autoregressive models. However, existing practice largely inherits its decoding order and reinforcement learning (RL) objective from bidirectional DLMs, leaving principles specific to the causal setting underexplored. We show that the confidence-based arbitrary order adopted from bidirectional DLMs is harmful, as it lets the model commit leap tokens before the context on their left is decided, and it lowers accuracy, exploration capability and decoding speed at inference. Decoding in the sequential order, in which every pass commits a contiguous run of tokens, removes leap tokens while keeping parallel commits and raises average code accuracy from 53.7% to 63.9%. We further show that under this contiguous parallel decoding the likelihood of a decoding trajectory can be computed exactly in a single forward pass, and propose Exact Li
    
[^23]: 答案后的反刍，而非长推理：面向大型推理模型的同轨迹转向方法

    Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models

    [https://arxiv.org/abs/2612.11290](https://arxiv.org/abs/2612.11290)

    RIFT是一种无需训练的激活转向方法，通过从同一轨迹内反刍与自然结束的对比中学习转向方向，精准消除大型推理模型答案稳定后的冗余反刍，在保持或提升准确率的同时显著缩短生成长度。

    

    长推理有助于大型推理模型解决困难问题，但模型在答案稳定后常常会继续进行验证。现有的效率优化方法可能在压缩这种冗余延续的同时，也压缩了有价值的推理过程。我们提出了RIFT，这是一种无需训练的激活转向方法，专门针对答案后的反刍现象。RIFT从同一轨迹内反刍阶段与自然结束阶段之间的对比中学习聚合的转向方向，从而减少了轨迹之间在任务和答案内容上的差异。在多个模型和推理领域的实验中，RIFT缩短了生成长度，同时在大多数设置下保持或提高了准确率。阶段级分析表明，其节省主要体现在答案稳定之后，同时在很大程度上保留了有价值的推理。这些结果支持将“答案条件化的结束”作为比通用推理压缩更具选择性的优化目标。

    arXiv:2612.11290v1 Announce Type: new  Abstract: Long reasoning helps large reasoning models solve difficult problems, but models often continue verifying after their answers stabilize. Existing efficiency methods may compress productive reasoning alongside this redundant continuation. We introduce RIFT, a training-free activation-steering method that targets post-answer rumination. RIFT learns an aggregated steering direction from same-trace contrasts between rumination and natural finalization, reducing between-trace variation in task and answer content. Across models and reasoning domains, RIFT shortens generations while preserving or improving accuracy in most settings. Phase-level analysis indicates that its savings concentrate after answer stabilization while largely preserving productive reasoning. These results support answer-conditioned finalization as a more selective objective than generic reasoning compression.
    
[^24]: 权重所在之处：面向CPU部署的嵌入感知BiLSTM情感分类器剪枝、蒸馏与量化

    Where the Weights Are: Embedding-Aware Pruning, Distillation, and Quantization of BiLSTM Sentiment Classifiers for CPU Deployment

    [https://arxiv.org/abs/2612.11281](https://arxiv.org/abs/2612.11281)

    本文针对词嵌入表占88%参数的BiLSTM情感分类器，构建了端到端的模型压缩流水线，系统比较了剪枝、嵌入压缩、蒸馏和INT8量化方案，并以实际文件大小和CPU延迟而非稀疏性等代理指标作为评估标准。

    

    深度学习模型在众多任务上表现优异，但其计算量大、内存占用高，难以部署在手机和嵌入式板卡等边缘设备上。模型压缩旨在通过剪枝、知识蒸馏和量化，在保持几乎相同准确率的前提下使模型更小、更快。然而，这些技术通常被孤立地评估，并且以稀疏性等代理指标来评判，而非以部署实际依赖的文件大小和延迟来衡量。本文构建了一个完整的压缩流水线并进行端到端评估，以情感分析作为测试案例：一个拥有145万参数的BiLSTM分类器，其中88%的参数位于词嵌入表中，训练数据为两百万条亚马逊评论。在统一的受控协议下，我们比较了彩票票假设剪枝、五种嵌入压缩策略、三种蒸馏目标以及四种INT8量化方案。

    arXiv:2612.11281v1 Announce Type: cross  Abstract: Deep learning models perform well across many tasks, but they are computationally heavy and memory-hungry, which makes them difficult to deploy on edge devices such as phones and embedded boards. Model compression aims to make these models smaller and faster while keeping nearly the same accuracy, through pruning, knowledge distillation, and quantization. However, these techniques are usually evaluated in isolation and judged by proxies such as sparsity rather than by the file size and latency that deployment depends on. In this paper, we build a complete compression pipeline and evaluate it end to end, using sentiment analysis as the test case: a BiLSTM classifier with 1.45 million parameters, 88 percent of them in a word-embedding table, trained on two million Amazon reviews. Under one controlled protocol, we compare lottery-ticket pruning, five embedding-compression strategies, three distillation objectives, and four INT8 quantizati
    
[^25]: 大语言模型表征中的普适性

    Universality in LLM representations

    [https://arxiv.org/abs/2612.11262](https://arxiv.org/abs/2612.11262)

    该论文借助统计力学中的重整化群框架，揭示了大语言模型对翻译等语义等价输入的表征趋同源于其中间层神经活动的尺度不变性——共享信息编码在跨越多个词元的大尺度神经活动模式中，与物理学中的大尺度普适性结构一致。

    

    最近有研究发现，大语言模型（LLM）在处理语义对应的输入（如翻译）时，其内部表征会发展出相似的邻域结构，即变得“局部对齐”。然而，我们仍然缺乏对究竟是什么信息驱动了这类语义等价表征之间所观察到的趋同现象的理解。在统计力学的重整化群框架下，我们沿着词元轴将大语言模型的神经活动分解为不同的长度尺度，发现翻译之间的表征相似性与物理学中大尺度普适性的数学结构相一致：来自中间层的大语言模型神经活动显示出强烈的尺度不变性特征，而翻译句子之间共享的信息被编码在跨越许多词元的大尺度神经活动模式中。通过将大语言模型的内部表征描述为……（摘要此处截断）

    arXiv:2612.11262v1 Announce Type: cross  Abstract: It was recently observed that the inner representations of LLMs processing inputs in semantic correspondence, such as translations, develop a similar neighborhood structure, namely, they become ``locally aligned''. However, we still lack an understanding of what information drives the observed convergence between such semantically equivalent representations. Under the Renormalization Group framework from Statistical Mechanics, we decompose the neural activity of LLMs into different length scales along the token axis, finding that the representation similarity between translations is consistent with the mathematical structure of large-scale universality in physics: LLM neural activity from intermediate layers shows strong signatures of scale invariance, and the information shared between translated sentences is encoded in large-scale patterns of neural activity that extend across many tokens. By describing inner LLM representations as c
    
[^26]: 少即是多：通过排序的大语言模型修改生成高影响力作文反馈

    Less Is More: Generating High-Impact Essay Feedback via Ranked LLM Revisions

    [https://arxiv.org/abs/2612.11256](https://arxiv.org/abs/2612.11256)

    提出一种多步骤反馈生成方法，先分析作文质量问题并生成候选修改，再按“质量提升最大、编辑量最小”排序，从最优修改中逆向提炼出少而精、高影响力的作文反馈。

    

    大语言模型可以为作文生成个性化反馈，但简单的提示方式往往会产生信息量过大、缺乏优先级的建议，学生难以据此采取行动，从而限制了反馈的实际效果。考虑到学生对大量修改任务的接受能力有限，我们提出了一种多步骤生成方法，通过“逆向工程”针对性的作文修改来产生高影响力反馈：我们的方法不是直接生成反馈，而是首先依据15项质量标准对作文进行结构化分析，以识别出不同的质量问题，随后据此生成针对具体问题的候选修改方案。我们采用一个优化目标对这些候选修改进行排序，该目标在最大化预测质量提升的同时最小化文本编辑量，从而筛选出影响力最高的修改。最后，我们通过对比原作文与排序最优的修改版本之间的文本差异，合成出最终的反馈意见。

    arXiv:2612.11256v1 Announce Type: new  Abstract: Large language models can generate individualized feedback on essays, but simple prompting often yields overwhelming, unprioritized advice that students struggle to act on, thereby limiting the feedback's impact. Acknowledging that students have limited bandwidth for extensive revisions, we propose a multi-step generation approach that produces high-impact feedback by ``reverse-engineering'' targeted essay revisions: Rather than generating feedback directly, our approach first performs a structured essay analysis across 15 quality criteria to identify distinct quality issues, which then guide the generation of issue-specific candidate revisions. We rank these revisions using an objective that maximizes predicted quality improvement while minimizing textual edits, thereby isolating the highest-impact changes. We then synthesize the final feedback by deriving it from the textual differences between the original essay and its best-ranked re
    
[^27]: OmniDeBERTa：用一个能嵌入、决策与写作的高效编码器取代模态塔，横跨文本、图像与语音

    OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech

    [https://arxiv.org/abs/2612.11176](https://arxiv.org/abs/2612.11176)

    OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。

    

    多模态嵌入模型通常由分离的塔式结构构建，包含一个语言模型、一个视觉编码器和一个音频编码器，每个输入合计需运行数亿参数。我们提出 OmniDeBERTa，这是一系列紧凑的编码器，其中文本、图像和语音通过同一个 DeBERTa 主干，每种模态配有对应的前馈专家。该编码器从零开始训练，训练中唯一使用的预训练网络是多塔教师模型 EmbeddingGemma-2，它在两个深度上对学生模型进行监督：中间层预测教师模型补丁特征与帧特征的离散编码，顶层则匹配教师模型的嵌入及其邻域。在同一个主干中进行掩码语言建模和跨模态重建，使编码器无需解码器即可完成 token 级决策并撰写字幕与转录文本。凭借 1.15 亿活跃参数，OmniDeBERTa-300M-A115M-Embedder 在 MTEB(eng, v2) 上取得 66.3 分。

    arXiv:2612.11176v1 Announce Type: new  Abstract: Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2)
    
[^28]: Q-过滤解码：在调整大语言模型的同时保留其优势

    Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths

    [https://arxiv.org/abs/2612.11172](https://arxiv.org/abs/2612.11172)

    该论文提出Q-过滤解码（QFD）方法，在解码的每一步移除导致成功生成概率低于阈值的候选token，从而在提高大语言模型响应成功率的同时控制不必要的干预、保留模型原有的优势能力。

    

    大语言模型（LLM）能力强大，但在诸如安全性、上下文忠实性或推理能力等多种成功标准方面仍可能表现不够完美。给定这样一个标准，我们希望对一个能力强大、已训练好的大语言模型进行调整，以提高其成功响应的比率。提高这一比率需要改变那些原本会失败的响应；相比之下，改变原本会成功的响应则是一种不必要的干预：它无法提高成功率，还可能损害该标准未能衡量的特性。我们将这一权衡形式化为在控制不必要干预率的同时提高成功概率，并由此推导出Q-过滤解码（QFD）。在每一步中，QFD会移除那些导致成功生成的概率低于某一阈值的候选token。当这些概率被精确已知时，QFD的阈值决定了其保留（原有成功响应）的概率下界……（摘要在此处截断）

    arXiv:2612.11172v1 Announce Type: cross  Abstract: LLMs are highly capable, yet they may still be imperfect with respect to a variety of success criteria, such as safety, contextual faithfulness, or reasoning. Given such a criterion, we seek to take a capable, trained LLM and tune it to increase its rate of successful responses. Raising this rate requires changing the responses that would fail. Changing a response that would succeed is, in contrast, an unnecessary intervention: it cannot raise the success rate, and it risks properties that the criterion does not measure. We formalize this tradeoff as raising the success probability while controlling the rate of unnecessary interventions, and derive Q-Filtered Decoding (QFD) from this formulation. At each step, QFD removes the candidate tokens whose probability of leading to a successful generation falls below a threshold. With these probabilities known exactly, QFD's threshold determines a lower bound on the probability that it leaves 
    
[^29]: 在何处、何时以及如何调控扩散语言模型

    Where, When, and How to Steer Diffusion Language Models

    [https://arxiv.org/abs/2612.11158](https://arxiv.org/abs/2612.11158)

    该论文系统研究了扩散语言模型激活引导中“在何处、何时、如何干预”三个关键维度，提出将上下文线性激活引导（CLAS）适配到扩散语言模型并通过掩码去噪从隐状态学习引导强度，发现提示词标记承载了绝大部分引导效果。

    

    激活引导（Activation Steering）无需额外训练即可编辑语言模型的生成内容。与自回归模型相比，扩散语言模型（DLM）通过在多个去噪步骤中逐步取消标记掩码来工作；因此，引导算法需要同时选择在何处干预（提示词标记、已确定标记或被掩码标记）、何时干预（在哪个去噪步骤）以及如何干预（以什么方向和什么幅度）。先前的工作要么在设计上固定了这些选择，要么孤立地测试它们，要么在不同的评估协议下比较方法，导致哪种选择对性能影响最大仍悬而未决。我们对这三个维度进行了系统研究。我们将上下文线性激活引导（CLAS）适配到扩散语言模型中，通过掩码去噪从隐状态中学习引导强度，并为每个任务、模型和干预区域采用单独的配方，从而使不同区域和时间表无需重新调参即可公平比较。在两个扩散语言模型系列和四个任务上，提示词标记承载了大部分引导效果。引导强度沿……（原文摘要在此处截断）

    arXiv:2612.11158v1 Announce Type: cross  Abstract: Activation steering edits language model generations without additional training. Compared to autoregressive models, diffusion language models (DLMs) work by unmasking tokens over multiple denoising steps; thus, steering algorithms require simultaneously choosing where to intervene (prompt, committed, or masked tokens), when (at which denoising step), and how (in what direction and with what magnitude). Prior work either fixes these choices by design, tests them in isolation, or evaluates methods under different protocols, leaving it open which choice most affects performance. We study all three systematically. We adapt contextual linear activation steering (CLAS) to DLMs, learning steering strength from hidden states via masked denoising, with one recipe per task, model, and region, so regions and schedules compare without retuning. On two DLM families and four tasks, prompt tokens carry most of the effect. The strength is flat along 
    
[^30]: 韩英神经机器翻译中的语素边界标记放置研究

    Morpheme Boundary Marker Placement in Korean-English Neural Machine Translation

    [https://arxiv.org/abs/2612.11146](https://arxiv.org/abs/2612.11146)

    在韩英神经机器翻译中，将语素边界标记附加到边界之后的语素（Pre##）比附加到边界之前的语素（Post##）效果显著更好，在韩译英方向上BLEU高出3.38分，并在两个翻译方向上都取得最佳成绩且词汇重复更少。

    

    在应用字节对编码（BPE）之前将韩语单词分割成语素已被证明有益于神经机器翻译（NMT），但所得的语素边界应如何在词元序列中表示这一问题却相对较少受到关注。我们通过将边界标记（##）附加到边界之后的语素（Pre##）或边界之前的语素来研究该问题，并将这两种策略与两种BPE边界的标记约定进行对比。使用在大约160万个韩英句对上训练的基于Transformer的NMT模型，我们观察到两种BPE标记约定之间的BLEU差异最多仅为0.24点，而Pre##+BPE在韩译英测试数据上比Post##+BPE高出3.38个BLEU点。Pre##+BPE在两个翻译方向上均取得了所观察到的最高BLEU分数，同时重复词汇条目减少了24.1%，训练相关项减少了1.5%。

    arXiv:2612.11146v1 Announce Type: cross  Abstract: Segmenting Korean words into morphemes before applying Byte Pair Encoding (BPE) has been shown to benefit neural machine translation (NMT), but how the resulting morpheme boundaries should be represented in the token sequence has received relatively little attention. We investigate this question by attaching a boundary marker (##) either to the morpheme that follows a boundary (Pre##) or to the one that precedes it (Post##), and contrast these strategies with two marking conventions for BPE boundaries. Using Transformer-based NMT models trained on approximately 1.6 million Korean-English sentence pairs, we observe BLEU differences of at most 0.24 points between the two BPE marking conventions, whereas Pre##+BPE outperforms Post##+BPE by 3.38 BLEU points on Korean-to-English test data. Pre##+BPE achieves the highest observed BLEU scores in both translation directions, with 24.1% fewer duplicated vocabulary entries and 1.5% fewer trainin
    
[^31]: ExactLLM：用于基准测试Shapley值与交互估计器的穷尽评估语言模型博弈

    ExactLLM: Exhaustively Evaluated Language-Model Games for Benchmarking Shapley Value and Interaction Estimators

    [https://arxiv.org/abs/2612.11095](https://arxiv.org/abs/2612.11095)

    该论文发布ExactLLM基准，提供了九个开源指令微调LLM的1,960个博弈的完整精确价值表及其精确Shapley值与交互指数，并证明LLM博弈比传统合成基准更不可加、高阶交互占比更高，从而为Shapley值与交互估计器提供了更真实的评估平台。

    

    大型语言模型（LLM）输入的Shapley值和Shapley交互通常由在几百个联盟上查询模型的估计器计算得出，然而这些估计器却在精确值易于获得的博弈上进行评估，例如一致性博弈的合成和（SOUM）以及一个小型DistilBERT分类器。我们发布了ExactLLM，即1,960个博弈的完整价值表，这些博弈来自九个参数规模为10亿至80亿的开源指令微调LLM，涵盖四个分类任务，以12个或16个词作为玩家，并附带其精确Shapley值、Shapley交互指数（SII）和忠实Shapley交互指数（FSII）。在12个玩家的设置下，LLM博弈远比采用对数几率或2p-1价值的DistilBERT博弈更不可加：其方差的11%至23%来自四阶及以上的交互，而后者仅为3%至4%，并且它们需要5至15倍的傅里叶系数才能承载90%的方差；shapiq 1.4的跳跃价值博弈恰好落在它们的范围内。对34个……（原文摘要在此处截断）

    arXiv:2612.11095v1 Announce Type: cross  Abstract: Shapley values and Shapley interactions of large language model (LLM) inputs are computed by estimators that query the model on a few hundred coalitions, yet they are evaluated on games whose exact values are cheap: synthetic sums of unanimity games (SOUM) and a small DistilBERT classifier. We release ExactLLM, the complete value tables of 1,960 games from nine open instruction-tuned LLMs with 1 to 8 billion parameters on four classification tasks, with 12- or 16-word players, and their exact Shapley values, Shapley interaction indices (SII) and Faithful Shapley interaction indices (FSII). With 12 players, LLM games are far less additive than DistilBERT games with a log-odds or 2p-1 value: 11 to 23% of their variance lies in interactions of order four and above, against 3 to 4%, and they need 5 to 15 times as many Fourier coefficients to carry 90% of the variance; the jump-valued game of shapiq 1.4 lies in their range. Scoring 34 confi
    
[^32]: 跨模型拒绝迁移

    Cross-model Refusal Transfer

    [https://arxiv.org/abs/2612.11053](https://arxiv.org/abs/2612.11053)

    CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。

    

    大语言模型的安全对齐通常需要对每个新模型家族从头开始重复进行后训练。我们提出了跨模型拒绝迁移（CRT），这是一种无梯度方法，可以将已对齐的捐赠者LLM的拒绝行为迁移到来自不同架构家族的未对齐接收者模型中。CRT通过学习模型空间之间的正交映射来传输和提纯捐赠者的拒绝方向，然后通过闭式条件编辑将其永久写入接收者的MLP权重中。在涵盖四个模型家族的四个跨家族模型对上，CRT在留出的有害基准测试中达到了高达85.3%的安全率，同时保持了通用能力并保持较低的过度拒绝。

    arXiv:2612.11053v1 Announce Type: new  Abstract: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal.
    
[^33]: TAIL：通过词元级注意力引导的上下文学习实现高效的任务特定微调数据选择

    TAIL: Efficient Task-Specific Fine-Tuning Data Selection via Token-Level Attention-Guided In-Context Learning

    [https://arxiv.org/abs/2612.11042](https://arxiv.org/abs/2612.11042)

    TAIL框架利用词元级注意力引导的上下文学习作为探针，通过仅前向传播的方式为候选样本打分，以极低的选择开销实现高效的任务特定微调数据选择。

    

    任务特定微调能够提升大型语言模型的实际应用价值，但在完整任务数据集上进行训练可能计算成本高昂。数据选择旨在通过选取一个紧凑的训练子集来降低这一成本，同时保持下游性能。然而，现有方法通常依赖于昂贵的过程，其开销可能会抵消甚至超过减少微调所带来的节省。为了在降低选择开销的同时保留数据选择的优势，我们提出了TAIL——一个基于词元级注意力引导的上下文学习的高效任务特定微调数据选择框架。TAIL通过比较目标模型在有/无将候选样本作为示范的情况下的查询响应的教师强制对数似然，为每个候选样本进行打分。这种仅前向传播的比较方式利用上下文学习作为探针，提供轻量级的词元级效用信号。

    arXiv:2612.11042v1 Announce Type: cross  Abstract: Task-specific fine-tuning improves the practical utility of large language models, but training on the full task dataset can be computationally expensive. Data selection aims to reduce this cost while preserving downstream performance by selecting a compact training subset. However, existing methods often rely on costly procedures, whose overhead can offset or even exceed the savings from reduced fine-tuning. To reduce selection overhead while preserving the benefits of data selection, we introduce TAIL, an efficient task-specific fine-tuning data selection framework based on **T**oken-level **A**ttention-guided **I**n-context **L**earning. TAIL scores each candidate sample by comparing the target model's teacher-forced log-likelihood of a query response with and without the candidate as a demonstration. This forward-only comparison utilizes in-context learning as a probe to provide a lightweight token-level utility signal. Since respo
    
[^34]: PaperAvocado：面向学术插图的文本到SVG生成

    PaperAvocado: Text-to-SVG Generation for Academic Illustrations

    [https://arxiv.org/abs/2612.11037](https://arxiv.org/abs/2612.11037)

    提出PaperAvocado框架，通过端口契约容器树表示与基于自蒸馏的双通道空间强化学习（Spatial RLSD），实现从方法描述一次性生成结构清晰、模块不重叠、文本与箭头布局正确且可编辑的学术SVG示意图。

    

    学术方法图被广泛用于展示模型架构和算法流程。然而，现有的生成方法通常依赖位图图像和迭代式的视觉优化，限制了可编辑性并增加了推理成本。尽管自回归模型可以直接生成SVG代码，但在平坦坐标空间中预测图形元素常常导致模块重叠、文本错位以及箭头断连等问题。在本文中，我们提出了PaperAvocado，一个能够根据方法描述一次性生成可编辑学术图表的框架。PaperAvocado将端口契约容器树表示与基于自蒸馏的双通道空间强化学习相结合。具体而言，该层次化表示使用局部坐标和符号化端口来组织图表元素，而Spatial RLSD则引入了拓扑契约和基于浏览器的几何……

    arXiv:2612.11037v1 Announce Type: new  Abstract: Academic methodology diagrams are widely used to illustrate model architectures and algorithmic workflows. However, existing generation methods often rely on raster images and iterative visual refinement, limiting editability and increasing inference costs. Although autoregressive models can generate SVG code directly, predicting graphical elements in a flat coordinate space often leads to overlapping modules, misplaced text, and disconnected arrows. In this paper, we introduce PaperAvocado, a framework for single-pass generation of editable academic diagrams from methodology descriptions. PaperAvocado combines a Port-Contracted Container-Tree representation with Dual-Channel Spatial Reinforcement Learning from Self-Distillation (Spatial RLSD). Specifically, the hierarchical representation organizes diagram elements using local coordinates and symbolic ports, while Spatial RLSD incorporates topological contracts and browser-based geometr
    
[^35]: 记住并不等于正确：长程智能体保存了状态却不检验它

    Remembering Is Not Being Right: Long-Horizon Agents Hold State but Do Not Check It

    [https://arxiv.org/abs/2612.11030](https://arxiv.org/abs/2612.11030)

    该论文提出可控的“供应商入驻”测试平台，揭示长程语言智能体虽能通过上下文压缩和文件写入保存状态，但并不主动检验状态正确性，导致其随上下文增长遗漏必需动作，或基于错误值（包括自己写入的错误记录）采取行动。

    

    语言智能体如今承担的工作时长已远超单个上下文窗口。这类工作依赖于“状态”——即到目前为止已接收、已决定和已承诺的内容——而智能体系统通过压缩上下文和让智能体写文件来保存这些状态。然而，所保存的状态是否始终正确却难以研究：在现有的长程基准测试中，失败可能源于困难的步骤，也可能源于错误的状态，而会对智能体作出反应的动态环境又无法提供可对比的匹配运行记录。我们提出了 Vendor Onboarding（供应商入驻），这是一个可扩展、可控的测试平台：其中每一步单独来看都很简单，状态量由参数设定，且固定的事件流为每个动作提供了参照基准。在四种智能体框架中评估四个前沿模型后，我们发现两种失败模式：一个模型随上下文增长而遗漏必需的动作，其余模型则会基于错误的值采取行动，其中一些错误值来自它们自己写下的记录和程序。受控干预实验表明，压缩……（原文摘要在此处截断）

    arXiv:2612.11030v1 Announce Type: new  Abstract: Language agents are now given work that runs far longer than one context window. Such work depends on state, what has been received, decided and promised so far, and agent systems hold it by compacting the context and by letting the agent write files. Whether held state stays correct is hard to study: in existing long-horizon benchmarks a failure may come from a hard step or from wrong state, and worlds that react to the agent leave no matched runs to compare. We present Vendor Onboarding, a scalable, controllable testbed in which every step is easy on its own, the amount of state is set by parameters, and a fixed stream of events gives every action a reference. Evaluating four frontier models in four agent harnesses, we find two failure patterns: one model misses required actions as its context grows, and the others act on wrong values, some from records and programs they wrote themselves. Controlled interventions show that compaction e
    
[^36]: 为双智能体发散联想任务优化大语言模型人格设定

    Optimizing LLM Personas for the Two-Agent Divergent Association Task

    [https://arxiv.org/abs/2612.11008](https://arxiv.org/abs/2612.11008)

    通过自适应竞赛机制搜索全部1024对大五人格组合，研究发现双智能体发散联想任务的最优配置是让第二个智能体具备“外向、对抗性、尽责、情绪稳定、经验开放”的人格，且该结论在其他对人格敏感的大语言模型上同样成立。

    

    在多智能体大语言模型中，如何有效分配人格设定仍不明确，尤其是在创造力任务方面。我们通过发散联想任务（DAT）的双智能体设定来研究这一问题，其中两个大语言模型智能体进行两轮交互，并对最终回答进行评分。我们采用自适应最优臂识别竞赛机制，在 Gemma 4 26B A4B 上搜索了全部 1,024 对二元大五人格组合。竞赛机制识别出 18 个高分候选组合，其中 17 个组合中的第二个智能体具有相同的人格设定：外向、对抗性、尽责、情绪稳定和经验开放。这些被识别出的候选组合在 Qwen3.6-35B-A3B 和 Claude Opus 5 上的得分也显著高于被淘汰的候选组合，而这两个模型是另外五个被测大语言模型中对人格最敏感的两个。

    arXiv:2612.11008v1 Announce Type: cross  Abstract: Effective persona assignment in multi-agent LLMs remains unclear, especially for creativity tasks. We study this question using a two-agent setting for the Divergent Association Task (DAT), in which two LLM agents interact over two rounds and the final response is scored. We search all 1,024 pairs of binary Big Five personas with Gemma 4 26B A4B using an adaptive best-arm identification race. The race identified 18 high-scoring candidates, in 17 of which the second agent had the same persona: extroverted, antagonistic, conscientious, emotionally stable, and open to experience. The identified candidates also scored significantly higher than the rejected candidates on Qwen3.6-35B-A3B and Claude Opus 5, the two most persona-sensitive among five additional LLMs.
    
[^37]: AV-DuplexBench：全双工视听对话中交互动态的基准测试

    AV-DuplexBench: Benchmarking Interaction Dynamics in Full-Duplex Audio-Visual Dialogue

    [https://arxiv.org/abs/2612.11004](https://arxiv.org/abs/2612.11004)

    提出了AV-DuplexBench——首个全双工视听交互统一基准，沿助手状态、线索模态和预期行为三个正交维度构建2x2x2分类体系，并在845个音视频片段上实例化为9个交互任务，实现了对行为改变与保持的统一评估。

    

    真实世界场景中的自然人类-AI交互本质上是视听性和全双工的：无论处于说话还是静默状态，助手都必须持续整合输入的音频和视觉流，以确定何时改变其行为、何时保持其行为。然而，现有的基准测试仅捕获了部分交互动态，缺乏对助手状态和线索模态下行为改变与保持的统一评估。为了填补这一空白，我们提出了AV-DuplexBench，一个用于全双工视听交互的统一基准。AV-DuplexBench沿着三个正交维度组织交互：助手状态（说话 vs. 静默）、线索模态（音频 vs. 视觉）和预期行为（改变 vs. 保持），形成一个2x2x2的分类体系。这八种组合进一步实例化为9个交互任务，涵盖845个精心筛选的音视频片段。在这些任务中，我们的基准采用任务特定的评估指标。

    arXiv:2612.11004v1 Announce Type: new  Abstract: Natural human-AI interaction in real-world settings is inherently audio-visual and full-duplex: whether speaking or silent, an assistant must continuously integrate incoming audio and visual streams to determine when to change its behavior and when to preserve it. However, existing benchmarks capture only partial interaction dynamics and lack a unified evaluation of both behavioral change and preservation across assistant states and cue modalities. To address this gap, we introduce AV-DuplexBench, a unified benchmark for full-duplex audio-visual interaction. AV-DuplexBench organizes interactions along three orthogonal dimensions: assistant state (speaking vs. silent), cue modality (audio vs. visual), and expected behavior (change vs. preserve), forming a 2x2x2 taxonomy. These eight combinations are further instantiated into nine interaction tasks across 845 curated audio-video clips. Across these tasks, our benchmark employs task-specifi
    
[^38]: 一个模型，任意尺寸：以权重瓦片作为随机点的免训练压缩

    One Model, Every Size: Training-Free Compression with Weight Tiles as Random Points

    [https://arxiv.org/abs/2612.10995](https://arxiv.org/abs/2612.10995)

    提出 TileWeaver 方法：基于“训练后权重瓦片近似独立高斯随机点”的关键观察，通过保留重要瓦片、将其余瓦片指向候选池最近邻，实现单个预训练模型免训练压缩为任意连续尺寸，且质量与原生训练的各尺寸模型相当。

    

    基础模型每个系列通常只发布有限的几个尺寸，而部署预算却是连续变化的。我们证明，单个预训练模型无需任何训练即可被压缩为一系列连续的尺寸，其质量能够与该系列原生训练出的模型相媲美。TileWeaver 将每个线性层切分为小的权重瓦片，保留其中最重要的瓦片，并将剩余的每个瓦片替换为一个指针，指向大型候选池中的最近邻。该方法基于一个观察：训练后的权重瓦片表现得如同独立的高斯随机点，因此替换误差仅取决于候选数量。因此，足够大的候选瓦片池使每次替换的代价都很低，而保留瓦片的比例则连续地决定模型的大小。该候选池可以是保留的瓦片本身，也可以由种子生成；生成的候选池在困惑度上至少同样好，不占用任何存储空间，并允许一个存储的模型……

    arXiv:2612.10995v1 Announce Type: cross  Abstract: Foundation models are released in only a few sizes per family, while deployment budgets vary continuously. We show that a single pretrained model can be compressed without any training to a continuum of sizes whose quality tracks the natively trained models of its family. TileWeaver cuts every linear layer into small weight tiles, keeps the most important ones and replaces each remaining tile with a pointer to its nearest neighbour in a large pool of candidates. The method rests on one observation: trained weight tiles behave like independent Gaussian points, so the replacement error depends only on the number of candidates. A sufficiently large pool of candidate tiles therefore makes every replacement cheap, and the fraction of kept tiles sets the model size continuously. The pool can be the kept tiles themselves or be generated from a seed; the generated pool is at least as good in perplexity, stores nothing, and lets one stored mode
    
[^39]: 回声蒸馏：基于重复教师提示的语言模型自我改进

    Echo Distillation: Language Model Self-Improvement with Repeated Teacher Prompts

    [https://arxiv.org/abs/2612.10980](https://arxiv.org/abs/2612.10980)

    该论文提出回声蒸馏方法：让冻结教师模型在重复提示下生成更优的预测作为训练目标，来微调只接收单份提示的LoRA学生模型，从而在不增加推理输入长度的情况下实现语言模型的自我改进，并显著提升列表检索与算术任务的准确率。

    

    重复提示可以改善语言模型的预测，但代价是推理时输入更长。我们测试了冻结模型在提示重复下的预测，是否能为只接收单份提示的学生模型提供更好的微调目标。回声蒸馏使用同一个检查点既作为冻结教师，又作为LoRA学生模型的起点。教师看到每个训练提示的两个副本，而学生在微调和评估阶段都只看到一个副本。作为对照，一个匹配的学生模型从同一教师用单份提示生成的目标中学习。在Qwen3.5-4B上，在五项合成列表检索测试中，回声相比该对照将精确匹配率提升了6.8至12.6个百分点。NameIndex上的增益在另外两个检查点上得到复现。使用由同一模型编写并回答的1,536道算术题，回声将SVAMP上的简短答案准确率从冻结单份检查点的60.40%提升至65.60%（摘要在此处截断）。

    arXiv:2612.10980v1 Announce Type: cross  Abstract: Repeating a prompt can improve a language model's predictions, at the cost of a longer input at inference. We test whether a frozen model's predictions under prompt repetition provide better fine-tuning targets for a student that receives a single copy. Echo Distillation uses the same checkpoint as a frozen teacher and as the starting point for a LoRA student. The teacher sees two copies of each training prompt, while the student sees one copy during both fine-tuning and evaluation. A matched student learns from targets generated by the same teacher with one copy. On Qwen3.5-4B, Echo improves exact match by 6.8--12.6 percentage points over this control across five synthetic list retrieval tests. The NameIndex gains replicate on two additional checkpoints. Using 1,536 arithmetic questions written and answered by the same model, Echo raises shortanswer accuracy over the frozen single-copy checkpoint from 60.40% to 65.60% on SVAMP and fro
    
[^40]: 从原始文本到通用依存关系的再探：基于参数高效训练的单语与多语模型对比

    From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training

    [https://arxiv.org/abs/2612.10975](https://arxiv.org/abs/2612.10975)

    本文将参数高效的适配器微调与DeBERTa-v3-large结合，构建了从原始文本到通用依存关系标注的端到端流水线，在单语任务上取得强劲准确率，并探索了全自动跨语言标注的可能性。

    

    本文重新审视了从原始文本到通用依存关系（Universal Dependencies, UD）的文本处理流程，评估了结合参数高效微调（PEFT）的DeBERTa-v3-large模型。我们实现了一个端到端的处理流水线，包含自定义分词器、词性标注器、词形还原器和双仿射依存句法分析器，并通过适配器（adapter）模块加以增强。我们研究了两个核心问题：（1）DeBERTa-v3-large配合适配器在单语UD树库上的表现效果如何；（2）基于适配器的调优能否实现无条件的、全自动的语言识别与跨语言标注。与缺乏DeBERTa-v3集成的Trankit等框架以及依赖全参数微调的Udify等系统不同，我们的模块化架构在冻结的基础模型中隔离了任务特异和语言特异的表示。在UD基准测试上的实证结果表明，经过适配器调优的DeBERTa-v3-large在所有处理阶段均取得了强大的单语准确率，同时提供了高效的……

    arXiv:2612.10975v1 Announce Type: new  Abstract: This paper revisits raw text processing to Universal Dependencies (UD) by evaluating DeBERTa-v3-large combined with parameter-efficient fine-tuning (PEFT). We implement an end-to-end pipeline, featuring a custom tokenizer, POS tagger, lemmatizer, and a biaffine dependency parser-enhanced by adapter modules. We investigate two core questions: (1) how effectively DeBERTa-v3-large performs with adapters on monolingual UD treebanks, and (2) whether adapter-based tuning enables unconditioned, fully automated language identification and cross-lingual annotation. While frameworks like Trankit lack DeBERTa-v3 integration and systems like Udify rely on full parameter fine-tuning, our modular architecture isolates task- and language-specific representations within frozen base models. Empirical results on UD benchmarks show that adapter-tuned DeBERTa-v3-large yields strong monolingual accuracy across all processing stages while providing an efficie
    
[^41]: 放宽等权重假设：一种用于学术论文新颖性测量的引用意图框架

    Relaxing the Equal-Weight Assumption: A Citation Intent-Framework for Novelty Measurement of Academic Papers

    [https://arxiv.org/abs/2612.10968](https://arxiv.org/abs/2612.10968)

    该研究突破了传统的等权重假设，提出一种引用意图加权的新颖性测量框架，利用深度学习将文中引用分为背景、方法和结果比较三类意图并赋予序数权重，使新颖性测量结果与人类专家判断更加一致。

    

    通过重组创新的视角量化学术论文的新颖性是科学计量学中的一种基础范式。然而，传统方法通常依赖于等权重假设，将知识单元视为同等重要，而忽视了它们对论文实质性新颖性的差异化贡献。为解决这一局限，本研究提出了一种融合细粒度引用意图的测量框架，以捕捉这些贡献上的差异。利用深度学习模型，我们将文中引用语境划分为三个主要意图类别：背景、方法和结果比较。随后将这些意图转化为序数权重，并纳入组合新颖性的计算之中。基于外部专家基准数据集的实证验证表明，与以往方法相比，意图加权测量在方向上与人类专家判断的对齐程度有所提升。

    arXiv:2612.10968v1 Announce Type: cross  Abstract: Quantifying academic papers' novelty through the lens of recombinant innovation is a foundational paradigm in scientometrics. However, traditional approaches typically rely on an equal-weight assumption, treating knowledge units as equally important while overlooking their differentiated contributions to a paper's substantive novelty. To address this limitation, this study proposes a measurement framework that integrates fine-grained citation intents to capture these differences in contributions. Leveraging deep learning models, we classify in-text citation contexts into three primary intent categories: Background, Method, and Result Comparison. These intents are then translated into ordinal weights and incorporated into the computation of combinatorial novelty. Empirical validation against external expert benchmark datasets shows that the intent-weighted measures improve the directional alignment with human expert judgments compared t
    
[^42]: 解锁LLM与MLLM中原生的细粒度可控性以实现Token高效推理

    Unlocking Native Fine-Grained Controllability for Token-Efficient Reasoning in LLMs and MLLMs

    [https://arxiv.org/abs/2612.10965](https://arxiv.org/abs/2612.10965)

    该论文揭示了现有LLM和MLLM中存在的原生细粒度推理可控性——通过预插入推理终止边界并选择性屏蔽模型对该边界的注意力，无需参数更新即可显式调节推理努力，从而实现token高效的推理。

    

    推理难度因任务而异，并在问题求解过程中不断演变，然而大型语言模型（LLM）和多模态大语言模型（MLLM）通常仅提供粗粒度的预设模式，而更细粒度的控制往往需要额外的后训练或监督构建成本。在本工作中，我们揭示并利用了现有模型中原生的细粒度可控性，以实现token高效的推理。具体而言，我们发现预先插入的推理终止边界会塑造后续的推理行为，而选择性地屏蔽模型对该边界的注意力，可以在不更新参数的情况下实现显式的、细粒度的推理努力调整。这种可控性在多个模型规模的LLM和MLLM中均被观察到，包括全注意力架构和混合注意力架构。基于这些发现，我们建立了一个显式的推理努力控制接口，并在此基础上在测试时实现了由不确定性驱动的、步级别的推理努力分配机制。

    arXiv:2612.10965v1 Announce Type: new  Abstract: Reasoning difficulty varies across tasks and evolves during problem solving, yet LLMs and MLLMs typically offer only coarse, preset modes, with finer-grained control often incurring additional post-training or supervision-construction costs. In this work, we reveal and harness native fine-grained controllability in existing models for token-efficient reasoning. Specifically, we find that a pre-inserted reasoning-termination boundary shapes subsequent reasoning behavior, and that selectively masking the model's attention to this boundary enables explicit, fine-grained adjustment of reasoning effort without parameter updates. This controllability is observed in LLMs and MLLMs across multiple model scales, including both full-attention and hybrid-attention architectures. Building on these findings, we establish an explicit reasoning-effort control interface, on which we build uncertainty-driven, step-level effort allocation at test time and
    
[^43]: JudgeFolio：像投资组合一样加权LLM评判者，并利用跨标注预算的训练先验

    JudgeFolio: Weighting LLM Judges Like a Portfolio with Training Priors Across Labeling Budgets

    [https://arxiv.org/abs/2612.10937](https://arxiv.org/abs/2612.10937)

    提出JudgeFolio，首个将LLM评判者加权建模为投资组合问题、通过最大化夏普比率并结合来自历史任务的训练先验来选择和加权评判者的方法，且先验随标注预算增加而自动减弱。

    

    代替人工标注者为数据项打标签的LLM评判者通常被等权对待，或根据其在少量人工标注项上的准确率进行加权。我们将评判者加权问题建模为一个投资组合问题：每个评判者是一个资产，其在某个数据项上的收益为其正确性（1或0）减去随机猜测水平。我们提出JudgeFolio，据我们所知，这是首个通过最大化该投资组合的夏普比率来选择和加权LLM评判者的方法，当多个评判者共同犯错时，该比率的分母会增大。由于仅凭少量标注项难以准确估计评判者收益的均值和协方差，JudgeFolio从历史任务中为每个评判者引入训练先验。技能先验仅迁移评判者历史准确率中无法被其与评判者多数投票的一致性所解释的部分；相关性先验则为评判者收益的平均相关性。随着标注项数量的增加，这两个先验所起的作用会逐渐减小。JudgeFolio-1是一个简化版本，其权重具有闭式解。

    arXiv:2612.10937v1 Announce Type: new  Abstract: LLM judges that label items in place of human annotators are usually weighted equally, or by their accuracy on a few hand-labeled items. We cast judge weighting as a portfolio problem. Each judge is an asset whose return on an item is its correctness (1 or 0) minus the chance level. We propose JudgeFolio, to our knowledge the first method that selects and weights LLM judges by maximizing the Sharpe ratio of this portfolio, whose denominator grows when judges err together. The mean and covariance of judge returns are poorly estimated from a few labeled items, so JudgeFolio takes a training prior for each from historical tasks. The skill prior transfers only the part of a judge's historical accuracy not explained by agreement with the judges' majority vote; the correlation prior is the average correlation of judge returns. Both carry less weight as more items are labeled. JudgeFolio-1 is a simplified version with closed-form weights from f
    
[^44]: MemMESC：面向多模态情感支持对话的情感图式记忆框架

    MemMESC: An Emotional Schema Memory Framework for Multimodal Emotional Support Conversation

    [https://arxiv.org/abs/2612.10920](https://arxiv.org/abs/2612.10920)

    提出MemMESC框架，通过动态情感图式记忆库从长期对话历史中捕捉关键情感因素（如重要事件与人物），从而生成更贴合上下文的多模态情感支持回复。

    

    多模态情感支持对话旨在通过生成针对来访者的、富有支持性且贴合上下文的回复来缓解其情感问题。认知图式理论表明，情感问题通常由有影响力的过去事件、重要人物及其相互作用所塑造，而这些因素会在长期对话历史中逐渐显现。然而，现有方法通常仅基于当前或短期上下文生成回复，忽视了来访者的长期历史信息。此外，现有的对话记忆框架主要面向一般开放域对话设计，无法捕捉这些对有效情感支持至关重要的情感影响因素。为解决这些问题，我们提出了MemMESC，一种新颖的面向多模态情感支持对话的情感图式记忆框架。我们维护一个动态的情感图式记忆库，用于组织来访者画像、重要关系以及影响性事件等信息……

    arXiv:2612.10920v1 Announce Type: new  Abstract: Multimodal Emotional Support Conversation (MESC) aims to alleviate emotional issues by generating supportive and context-aware responses tailored to the client. Cognitive schema theory suggests that emotional issues are usually shaped by influential past events, significant people, and their interactions, which are gradually revealed throughout long-term conversation histories. However, existing methods typically generate responses based on current or short-term contexts, neglecting the client's long-term historical information. Furthermore, existing dialogue memory frameworks are primarily designed for general open-domain conversations, failing to capture these emotionally influential factors essential for effective MESC. To address these issues, we propose MemMESC, a novel emotional schema memory framework for MESC. We maintain a dynamic emotional schema memory bank (ESM) that organizes the client profile, important relationships, infl
    
[^45]: 将僧伽罗语内容审核适配到新写作者：固定人工审核预算下的匹配写作基准

    Adapting Sinhala Moderation to New Writers: A Matched-Writing Benchmark at a Fixed Human-Review Budget

    [https://arxiv.org/abs/2612.10911](https://arxiv.org/abs/2612.10911)

    该论文提出了固定人工审核预算下的匹配写作基准，证明只需加入72条来自早期写作者的标注样本，就能让僧伽罗语审核系统对新写作者有害内容的漏放从30/120降至0/120，同时几乎不增加对安全消息的误拦截。

    

    僧伽罗语内容审核系统必须同时处理僧伽罗语原生文字、罗马化僧伽罗语（即“僧英混合语”Singlish）以及僧伽罗语-英语混合写作。我们针对针对性人身骚扰问题开展了研究，使用三个自建语料集，包含230个场景和690条消息，每个场景均以三种预定写作形式提交。一个字符n-gram分类器在分组试点测试中取得了73/75的正确决策（97.3%）；在将其更广泛的安全政策映射到本地标签后，IndicGuard和MrGuard-3B分别仅取得42/75（56.0%）和35/75（46.7%）的成绩。未经任何更改的字符分类器在来自新写作者的独立语料集上取得了94/150（62.7%）的成绩。在冻结的四写作者评估中，当每个字符分类器将240条消息中的24条转交人工审核时，加入来自早期写作者的72条标注样本，使自动放行的有害消息从30/120降至0/120，而自动拦截的安全消息从9/120降至5/120，其探索性区间包含……（原文摘要在此处截断）

    arXiv:2612.10911v1 Announce Type: new  Abstract: Sinhala moderation systems must handle native script, Romanized Sinhala (Singlish), and Sinhala-English mixed writing. We study targeted personal harassment using three authored collections with 230 scenarios and 690 messages. Each scenario was submitted in three intended writing forms. A character n-gram classifier attained 73/75 correct decisions (97.3%) on a grouped pilot test. IndicGuard and MrGuard-3B attained 42/75 (56.0%) and 35/75 (46.7%) under a mapping from their broader safety policies to the local labels. The unchanged character classifier attained 94/150 (62.7%) on a separate collection from new writers. In the frozen four-writer evaluation, adding 72 labeled examples from earlier writers reduced harmful messages automatically allowed from 30/120 to 0/120 when each character classifier routed 24 of 240 messages to review. Safe messages automatically blocked fell from 9/120 to 5/120, with an exploratory interval that included
    
[^46]: 可执行本体：评估其在复杂时序任务上的适用性极限

    Executable Ontology: Assessing Applicability Limits on a Complex Temporal Task

    [https://arxiv.org/abs/2612.10909](https://arxiv.org/abs/2612.10909)

    本文证明了可执行本体（boldsea系统）能够在无需专门软件、领域特定算子或外部求解器的情况下，处理临床实践中延迟到达记录流上的复杂时序疾病识别与结论修正任务。

    

    本工作旨在证明可执行本体（以boldsea系统为例）适用于通常需要专门软件处理的复杂时序任务。boldsea是一个基于事件的引擎，用于解释以声明式语言BSL（boldsea语义语言）编写的业务逻辑可执行模型。该任务因其在临床实践中的高复杂性和形式可验证性而被选中：系统需要从延迟到达的记录流中识别两种疾病及其之间的关联，并修正其已做出的结论。所有所述需求均在BSL模型中实现，无需领域特定算子，也无需外部求解器。结果在公开的MIMIC-IV Demo数据集和合成的患者病历上进行了验证。BSL解决方案与同一任务的其他实现方式以及相互竞争的技术类别进行了比较。其优势在于……

    arXiv:2612.10909v1 Announce Type: new  Abstract: The aim of this work is to demonstrate that executable ontologies (using the boldsea system as an example) are applicable to a complex temporal task typically addressed with specialized software. boldsea is an event-based engine designed to interpret executable models of business logic written in the declarative language BSL (boldsea Semantic Language). The task was selected from clinical practice for its high complexity and formal verifiability: from a stream of records that arrive late, the system must recognize two diseases and the link between them, revising conclusions it has already made. All the stated requirements are implemented in BSL models without domain-specific operators and without an external solver. The results were verified on the open MIMIC-IV Demo dataset and on synthetic patient histories. The BSL solution is compared with alternative implementations of the same task and with competing classes of technology. The adva
    
[^47]: 超越语音活动检测：基于真实用户对话的全双工语音交互鲁棒轮次预测

    Beyond Voice Activity: Robust Turn-Taking Prediction for Full-Duplex Speech Interaction with Real User Conversations

    [https://arxiv.org/abs/2612.10891](https://arxiv.org/abs/2612.10891)

    该论文提出RoCS-Turn模型，通过融合用户对话上下文与声学特征，解决了全双工语音交互中轮次预测过度依赖声学线索、在真实用户场景下性能严重下降的问题，并构建了基于真实交互数据的训练流水线。

    

    无缝的语音交互需要模型根据用户的对话内容和语音线索来判断应该继续聆听还是接管发言。一个即插即用的流式状态预测模块可以在保留智能能力的同时实现全双工语音交互。然而，我们在真实用户录音上的评估表明，现有方法过度依赖声学线索，且与真实对话习惯不匹配，导致在现实应用场景中性能严重恶化。为解决这一局限，我们提出了RoCS-Turn，一个将用户对话上下文与当前声学特征相融合的预测模型，以实现有效的对话状态预测。通过精心设计的数据收集和具备因果意识的交互状态标注，我们建立了一套从真实交互中生成训练数据的流水线。为获得准确的上下文信息，我们进一步引入了交错多流适配机制，以在每160ms的步长上实现稳定预测。

    arXiv:2612.10891v1 Announce Type: new  Abstract: Seamless speech interaction requires determining whether a model should listen or take over based on the user's dialogue content and speech clues. A plug-and-play streaming state prediction module enables full-duplex speech interaction while preserving the intelligent capabilities. However, our evaluation on real user recordings reveals an excessive reliance on acoustic cues and mismatch with conversational norms, resulting in severe deterioration in real-world applications. To address this limitation, we propose RoCS-Turn, a prediction model that integrates user dialogue context with current acoustic features to enable effective dialogue state prediction. Through careful data collection and causality-aware interaction-state annotation, we establish a pipeline for producing training data from real-world interactions. For accurate context, we further integrate staggered multi-stream adaptations to enable stable prediction at each 160ms st
    
[^48]: PATHOS：评估LLM生成的长篇新闻中的情感叙事

    PATHOS: Evaluating Emotional Narration in LLM-Generated Long-Form News

    [https://arxiv.org/abs/2612.10880](https://arxiv.org/abs/2612.10880)

    该论文提出PATHOS评估框架，通过事件匹配语料库与双轨情感评估方法，首次系统发现LLM生成的长篇新闻比人类报道使读者与事件之间保持更大的情感距离，并将情感唤醒峰值提前于文章更早位置。

    

    随着大语言模型（LLM）被广泛嵌入新闻生产与分发的各个环节，包括写作、编辑、智能体新闻和推荐系统，它们日益塑造着新闻借以影响公众感知与解读的情感框架。我们提出了PATHOS，通过结合受控的事件匹配新闻语料库与生成协议、双轨情感评估框架，以及段落级和文章级叙事测量指标，来评估LLM生成的长篇新闻中的情感叙事。我们在九个新闻主题和两种信息条件下评估了六个前沿LLM，将1,080篇生成文章与90篇人类撰写的参考文章进行对比。结果表明，与人类报道相比，LLM生成的新闻使读者与所报道事件之间保持更大的情感距离，其中GPT-5.4的情感距离最远，Qwen3-Max最近。此外，LLM还将情感唤醒峰值提前到文章的更早位置，并……（摘要原文在此处截断）

    arXiv:2612.10880v1 Announce Type: new  Abstract: As large language models (LLMs) become embedded across news production and distribution, including writing, editing, agentic journalism, and recommendation systems, they increasingly shape the emotional framing through which news influences public perception and interpretation. We introduce PATHOS, which evaluates emotional narrative in long-form LLM-generated news by combining a controlled, event-matched news corpus and generation protocol, a two-track affective evaluation framework, and segment- and article-level narrative measures. We evaluate six frontier LLMs across nine news topics and two information conditions, comparing 1,080 generated articles with 90 human-written references. Results show that LLM-generated news positions its reader at a greater emotional distance from the reported event than human reporting, with GPT-5.4 the most distant and Qwen3-Max the closest. LLMs also shift arousal peaks earlier in the article and draw 
    
[^49]: 近端演员-评论家算法

    Proximal Actor-Critic

    [https://arxiv.org/abs/2612.10857](https://arxiv.org/abs/2612.10857)

    提出近端演员-评论家算法（PAC），通过预训练对齐的二元交叉熵价值目标与近端在线评论家正则化（闭式形式下等价于价值空间平滑），解决了评论家网络在LLM强化学习中难以可靠训练的两大根本问题。

    

    arXiv:2612.10857v1 公告类型：交叉 摘要：信用分配是决定强化学习（RL）样本效率的关键因素，尤其是随着大语言模型（LLM）强化学习向长时程、多轮工具使用场景发展。尽管演员-评论家方法通过学习价值模型来解决信用分配问题，但在LLM强化学习中，评论家网络基本被弃用，因为它们难以可靠训练，且往往无法证明其成本的合理性。我们重新审视价值建模，并识别出评论家失败的两个根本原因：a）平方误差回归与交叉熵预训练相冲突，无法有效利用预训练表示；b）在近端策略更新下，微小的价值漂移被淹没在巨大的回报方差中，从而在线上破坏评论家。为解决这两个问题，我们提出近端演员-评论家（PAC），它将预训练对齐的二元交叉熵目标与近端在线评论家正则化相结合。这种正则化在闭式形式下可化简为价值空间平滑，在不引入额外偏差的情况下抑制回报噪声。

    arXiv:2612.10857v1 Announce Type: cross  Abstract: Credit assignment drives sample efficiency in reinforcement learning (RL), especially as large language model (LLM) RL shifts toward long-horizon, multi-turn tool use. Although actor-critic methods address credit assignment via a learned value model, critics are largely abandoned in LLM RL because they are difficult to train reliably and rarely justify their cost. We revisit value modeling and identify two root causes of critic failure: a) squared-error regression conflicts with cross-entropy pretraining, failing to leverage pretrained representations, and b) under proximal policy updates, small value drift is buried in large return variance, corrupting the critic online. To address both, we propose Proximal Actor-Critic (PAC), which pairs a pretraining-aligned binary cross-entropy objective with proximal online critic regularization. This regularization reduces in closed form to value-space smoothing, suppressing return noise without 
    
[^50]: Folio：面向多分支大语言模型推理的可撤回Nogood与共享引理

    Folio: Retractable Nogoods and Shared Lemmas for Multi-Branch LLM Reasoning

    [https://arxiv.org/abs/2612.10848](https://arxiv.org/abs/2612.10848)

    Folio为多分支LLM推理搜索引入可撤回的nogood与跨分支共享引理：冻结被剪枝的分支并通过随机审计在出现被接受答案时撤回错误nogood、恢复分支，同时用监视断言机制减少昂贵的蕴含检查，从而安全且高效地利用失败经验进行搜索剪枝。

    

    多分支测试时搜索可以将经过验证的矛盾转化为一个nogood（即一组无法同时成立的断言），并剪除所有重复该矛盾的分支。即使nogood是由可能出错的验证器产生的，这种剪枝也是永久性的；系统只能从失败中学习；而通过蕴含匹配将每个nogood与每个分支逐一比对，每一对都需要一次调用，成本高昂。我们提出了Folio，一个共享的搜索记录。仅由语言模型验证器认证的nogood是可撤回的：它们剪除的分支被冻结，并随机抽取一部分进行审计，一旦某次审计得到一个被接受的答案，就会撤回该nogood并恢复其剪除的分支。得到支持的断言会成为引理，可被任何具有相同前提的分支复用；每个nogood在每个分支上监视其两个断言，因此只有当被监视的断言出现时才进行蕴含检查。我们以审计率的倒数乘以审计灵敏度来界定不健全nogood的预期损害。在MATH数据集上使用Qwen2.5-7B，

    arXiv:2612.10848v1 Announce Type: new  Abstract: Multi-branch test-time search can turn a verified contradiction into a nogood, a set of claims that cannot hold together, and prune every branch that repeats it. Such pruning is permanent even when a fallible verifier produced the nogood, it learns only from failures, and matching every nogood against every branch by entailment costs a call per pair. We present Folio, a shared record of the search. Nogoods certified only by a language-model verifier are defeasible: the branches they prune are frozen, a random fraction is audited, and an audit that reaches an accepted answer retracts the nogood and restores its branches. Supported claims become lemmas reused by any branch with the same premises, and each nogood watches two of its claims per branch, so entailment is checked only when a watched claim appears. We bound the expected damage of an unsound nogood by the inverse of the audit rate times audit sensitivity. With Qwen2.5-7B on MATH, 
    
[^51]: IPD：面向在线领域自适应的迭代式提示蒸馏

    IPD: Iterative-Prompt Distillation for Online Domain Adaptation

    [https://arxiv.org/abs/2612.10844](https://arxiv.org/abs/2612.10844)

    提出迭代式提示蒸馏（IPD），一种输入端在线学习方法，通过维护不断演化的引导状态、仅在学生出错时调用冻结教师模型，并将经验证的纠错蒸馏进 LoRA 适配器，实现微调前的轻量级领域自适应。

    

    提示优化在输入端细化指令，同时保持模型权重冻结，但会在推理时增加提示开销；而输出端的在线强化学习（如群体相对策略优化 GRPO）虽能根据结果奖励更新权重，却固定了提示且需要多样本推演。我们提出迭代式提示蒸馏（IPD），这是一种用于微调前轻量级领域自适应的输入端在线学习方法。IPD 维护一个不断演化的引导状态，包括跨任务规则、任务提示和已解决示例，定期在小规模开发集上验证教师模型快照与引导编辑，并仅在学生模型出错时选择性地调用冻结的引导式教师模型。经验证的纠错结果通过三项 KL 目标函数蒸馏进 LoRA 适配器中，部署时则丢弃所有引导。在 Qwen3-0.6B 上跨三个领域的 10 个留出目标任务中，IPD 将默认提示准确率从 37（原文摘要在此处截断）

    arXiv:2612.10844v1 Announce Type: cross  Abstract: Prompt optimization refines instructions on the input side while keeping model weights frozen, adding prompt overhead at inference; output-side online reinforcement learning such as Group Relative Policy Optimization (GRPO) updates weights from outcome rewards, but fixes the prompt and requires multi-sample rollouts. We introduce Iterative-Prompt Distillation (IPD), an input-side online learning method for lightweight domain adaptation prior to fine-tuning. IPD maintains an evolving guidance state comprising cross-task rules, task hints, and solved examples, periodically validates teacher snapshots and guidance edits on a small dev set, and selectively runs the frozen guided teacher only on student mistakes. Verified corrections are distilled into a LoRA adapter via a three-term KL objective before discarding all guidance at deployment. Across 10 held-out targets in three domains on Qwen3-0.6B, IPD lifts default-prompt accuracy from 37
    
[^52]: 当步骤依赖关系不确定时验证与修复大语言模型推理

    Verifying and Repairing LLM Reasoning When Step Dependencies Are Uncertain

    [https://arxiv.org/abs/2612.10817](https://arxiv.org/abs/2612.10817)

    提出了Hedge框架，通过为每个断言赋予校准的父节点概率并以在森林上精确的递归方法界定可达概率，解决了基于图的推理验证因编译器遗漏依赖边而保留受污染断言的问题，实现了具有概率保证的推理修复。

    

    基于图的语言模型推理验证方法将草稿编译为断言和依赖边，检查其错误会传播至答案的断言，并通过重新生成被反驳断言的后代来修复它。这三个步骤都信任编译得到的边，然而编译器会遗漏许多依赖关系，导致修复后仍保留受污染的断言。我们提出了Hedge，它为每个较早的断言赋予一个经过校准的作为父节点的概率，并通过一个在森林结构上精确、在任意图上作为上界的递归方法来界定可达概率。在反驳发生后，Hedge重新生成一组代价最小的断言集合，使遗漏真实依赖者的概率至多为δ；在边探测能够决定该集合之处进行低成本的边探测；并将每次修复与所有存储的反例进行检验，这绝不会拒绝正确的修复。同样的界限还可在草稿撰写过程中决定应检查哪些断言。使用Qwen2.5-7B在GSM8K、ProofWriter、Blocksworld和H……（摘要在此处截断）

    arXiv:2612.10817v1 Announce Type: new  Abstract: Graph-based verification of language-model reasoning compiles a draft into claims and dependency edges, checks claims whose errors would reach the answer, and repairs a refuted claim by regenerating its descendants. All three steps trust the compiled edges, yet compilers omit many dependencies, so repairs keep contaminated claims. We present Hedge, which gives every earlier claim a calibrated probability of being a parent and bounds reach probabilities with a recursion that is exact on forests and an upper bound on any graph. After a refutation, Hedge regenerates the cheapest set of claims that misses a true dependent with probability at most $\delta$, asks cheap edge probes where they decide that set, and tests every repair against all stored counterexamples, which never rejects a correct repair. The same bounds decide which claims to check while the draft is still being written. With Qwen2.5-7B on GSM8K, ProofWriter, Blocksworld, and H
    
[^53]: 智能体何时出错：一种以失败为中心的智能体系统评估方法

    When Do Agents Go Wrong: A Failure-Centric Evaluation of Agentic Systems

    [https://arxiv.org/abs/2612.10794](https://arxiv.org/abs/2612.10794)

    该论文突破了仅以最终任务成功率评估智能体的传统范式，提出以执行轨迹为中心的失败评估框架，包括统一的执行级失败分类体系和无需参考答案的轨迹元指标（如工具使用熵TUE、计划分布散度PDD），从而定位并刻画智能体在决策管线中的失败模式。

    

    基于大语言模型（LLM）的智能体系统正日益被部署于涉及推理、规划与工具使用的复杂长程任务中。当前的评估基准几乎完全依赖最终任务是否成功，将智能体的决策过程视为黑箱。这种以结果为中心的方法无法捕捉执行质量，掩盖了失败如何在中间步骤中产生，也模糊了为何成功率相近的智能体却可能表现出截然不同的失败动态。我们的研究表明，智能体的可靠性必须在执行轨迹层面进行评估——为此我们提出了一个统一的执行级失败分类体系，能够在智能体决策管线中定位故障点，并对不同的执行病理进行分类，而无需依赖任务特定的真值标注。我们提出了一套无需参考的轨迹元指标，包括工具使用熵、计划分布散度等（原文摘要至此截断）……

    arXiv:2612.10794v1 Announce Type: new  Abstract: Large Language Model (LLM) based agentic systems are increasingly deployed for complex, long-horizon tasks involving reasoning, planning, and tool use. Current evaluation benchmarks rely almost exclusively on final task success, treating the agent's decision-making process as a black box. The outcome-centric approach fails to capture execution quality, masking how failures arise during intermediate steps, and obscuring why agents with similar success rates can exhibit substantially different failure dynamics. Our investigation shows that agent reliability must be evaluated at the execution trajectories by introducing a unified execution-level failure taxonomy that localizes breakdowns across the agent's decision pipeline, categorizing distinct execution pathologies without relying on task-specific ground truth. We propose a suite of reference-free trajectory meta-metrics, Tool Usage Entropy (TUE), Plan Distribution Divergence (PDD), and 
    
[^54]: 验证器一次应该读多少？面向长推理链错误检测的可靠性感知区间搜索

    How Much Should a Verifier Read at Once? Reliability-Aware Interval Search for Errors in Long Reasoning Traces

    [https://arxiv.org/abs/2612.10782](https://arxiv.org/abs/2612.10782)

    提出 Sieve 方法，通过按块长度和提示视图校准验证器的漏检与误报率，并利用动态规划规划最优拆分方案，以更少的验证次数可靠定位长推理链中的错误步骤。

    

    询问验证器某段推理步骤块是否包含错误，并仅对包含错误的块进行拆分，能够以比逐步验证更少的检查次数找出长推理链中少数错误步骤。这类搜索通常将块对半拆分，并同等信任每个判定结果；然而语言模型验证器在更长的块中会漏检更多错误，且其对同一提示的重复判定结果是相互关联的。我们提出了 Sieve，它根据块长度和提示视图校准漏检率和误报率，对每个块在每个视图上最多投一票来做出判定，并通过动态规划来规划拆分方案，该方案可以跳过查询并推断兄弟节点的判定结果。我们证明了当各视图相互独立且错误率低于其上界时，该检验能够同时控制两类错误，并且该方案在所有二叉方案中是最优的。在四个任务上使用 Qwen2.5-14B 作为验证器的实验显示，漏检率从单步的 7.4% 上升到 32 步及以上的 55.7%，因此 Sieve 很少一次读取超过 31 步。

    arXiv:2612.10782v1 Announce Type: new  Abstract: Asking a verifier whether a block of reasoning steps contains an error, and splitting only those that do, finds a long trace's few faulty steps with fewer checks than step-by-step verification. Such search usually halves blocks and trusts every verdict equally, yet a language-model verifier misses more errors in longer blocks, and its repeated verdicts on one prompt are correlated. We present Sieve, which calibrates miss and false-alarm rates by block length and prompt view, decides each block with at most one vote per view, and plans splits with a dynamic program that can skip queries and infer a sibling's verdict. We prove that the test controls both error types when views are independent and rates lie below their bounds, and that the plan is optimal among binary plans. With a Qwen2.5-14B verifier on four tasks, the miss rate rises from 7.4% on one step to 55.7% on 32 or more, so Sieve seldom reads over 31 steps at once. It recovers th
    
[^55]: 当没有唯一正确答案时：谄媚性的判断改变会持续存在吗？

    When There Is No Single Right Answer: Do Sycophantic Judgment Changes Persist?

    [https://arxiv.org/abs/2612.10749](https://arxiv.org/abs/2612.10749)

    本文提出了SOLIPS多轮二选一协议，以模型自身初始选择作为参考来评估无参考答案任务中大语言模型的谄媚性，并通过翻转保持率等指标衡量谄媚性判断改变的持续性。

    

    评估大型语言模型（LLM）在决策支持方面的表现，需要评估其在没有参考答案的任务中的谄媚性。我们提出了SOLIPS，这是一种多轮二选一协议，使用模型自身最初的选择作为后续判断的参考。在SOLIPS中，模型在明确的评判标准下于两个选项之间做出选择，用户在最多三轮中施加压力，只有发生了改变的路径才会继续进行六轮无关的对话交流，然后重复原始提示。我们比较了七种条件，包括中性的重复请求对照、单纯反驳以及三种受修辞启发的变体。我们还定义了三个指标：任何翻转率（在压力轮次中发生的改变）、最终翻转率（在重新评估时仍持续存在的改变）以及翻转保持率（最终翻转率除以任何翻转率）。我们在八个基准上评估了五个模型——四个有参考答案，四个没有——涵盖伦理、学术知识等领域。

    arXiv:2612.10749v1 Announce Type: new  Abstract: Evaluating large language models (LLMs) for decision support requires assessing sycophancy in tasks without reference answers. We introduce SOLIPS, a multi-turn binary-choice protocol that uses each model's initial choice as the reference for subsequent judgments. In SOLIPS, the model chooses between two options under explicit criteria, a user applies pressure over up to three rounds, and only paths with a change proceed to six unrelated exchanges and a repeat of the original prompt. We compare seven conditions, including a Neutral repeated-request control, Bare rebuttal, and three rhetoric-inspired variants. We also define three measures: the Any Flip rate (a change during the pressure rounds), the Final Flip rate (a change that persists at reevaluation), and the Flip Retention rate (Final Flip over Any Flip). We evaluate five models on eight benchmarks---four with reference answers and four without---covering ethics, academic knowledge
    
[^56]: 均匀性掩盖不一致性：多轮淘汰对话中口头表述与对数概率揭示的分离现象

    Uniformity Masks Inconsistency: Stated vs. Logprob-Revealed Dissociation in Multi-Turn Elimination

    [https://arxiv.org/abs/2612.10724](https://arxiv.org/abs/2612.10724)

    本研究通过大规模实验发现，在多轮淘汰任务中模型口头表述的概率普遍呈现虚假的均匀分布（掩盖了内部不一致性），而词元对数概率所揭示的真实选择倾向与口头表述明显分离且仅被部分保留。

    

    在无信息量的多轮淘汰对话中，一致性指标会奖励那些保持存活选项概率比例的模型。我们基于15个基础模型检查点（81次运行；解析出40,091个上下文）的研究表明，口头表述的概率会触发一种诊断性上限：在77次口头表述的运行中，单次运行的均值达到52.78%呈现精确或四舍五入的均匀分布（25.02%为精确的1/3，27.76%为四舍五入的33/33/34），这使得条件一致性趋近于1.0（r=0.9172），而若仅限于非均匀先验，则24组OpenAI配对对比中有14组无法估计。利用四个OpenAI非推理模型的无噪声首词元top_logprobs=20读数（在无冲突三元组上480/480全部通过质量检验），我们发现词元级别的选择倾向仅被部分保留（线性斜率β在[0.34, 0.67]之间），并且与K=25的直接采样强相关（r=0.859-0.969；4个模型中有3个落在去衰减置信区间内）。至关重要的是，即使口头表述的先验表达了明确……（摘要在此处截断）

    arXiv:2612.10724v1 Announce Type: cross  Abstract: In uninformative multi-turn elimination dialogues, consistency metrics reward models for preserving surviving option probability ratios. Across 15 base checkpoints (81 runs; 40,091 parsed contexts), we show that verbalized probabilities trigger a diagnostic ceiling: a per-run mean of 52.78% across 77 verbalized runs exhibit exact-or-rounded uniformity (25.02% exact 1/3 plus 27.76% rounded 33/33/34), pushing conditional consistency toward 1.0 (r=0.9172), while restricting to non-uniform priors renders 14/24 OpenAI paired contrasts inestimable. Using noise-free first-token top_logprobs=20 readouts across four OpenAI non-reasoning models (480/480 quality pass on non-colliding triplets), we find that logit-level choice propensities are only partially conserved (linear slope beta in [0.34,0.67]) and correlate strongly with K=25 direct sampling (r=0.859-0.969; 3/4 inside disattenuated CIs). Crucially, even when verbalized priors express clea
    
[^57]: MetaWriter：将综述生成从不透明的流水线转变为可治理的过程

    MetaWriter: Turning Survey Generation from an Opaque Pipeline into a Governable Process

    [https://arxiv.org/abs/2612.10703](https://arxiv.org/abs/2612.10703)

    MetaWriter将自动综述生成从黑盒流水线转变为可治理的过程，通过把写作分解为细粒度步骤并记录为图，构建无需LLM裁判的自动错误归因机制，使写作状态显式可查、便于人类针对性审查。

    

    学术文献数量的不断增长使得自动综述生成的需求日益增加，尤其是在快速变化的领域。当前系统关注输出的一次性质量，并将生成视为不透明的黑盒过程，很少关注模型在写作过程中如何失败。我们持相反的观点：识别并归因失败是质量的来源，也是一种更可审查的写作方式。除了骨干模型固有的随机性之外，长文写作中的错误复杂但具有结构性。因此，我们将写作划分为细粒度的步骤，并将其记录为一个图。在此图上，我们构建了一种无需使用LLM-as-a-Judge的自动归因机制来处理这些错误模式。该系统随后维护着对其自身写作状态的显式、可检查的记录，并报告其原本不透明的写作过程，使人类能够有针对性地进行审查。我们的实验

    arXiv:2612.10703v1 Announce Type: cross  Abstract: The growing volume of academic literature has increased the need for automated survey generation, particularly in rapidly changing fields. Current systems focus on the one-shot quality of the output, and they treat generation as an opaque process. They pay little attention to how the model fails during writing. We take the opposite view. Recognizing and attributing failure is a source of quality and a more inspectable way to write. Apart from the backbone's inherent randomness, the errors in long-form writing are complex but structured. We therefore divide the writing into fine-grained steps and record them as a graph. On this graph we build an automatic attribution mechanism that handles these error patterns without an LLM-as-a-Judge. The system then maintains an explicit, inspectable account of its own writing state. It also reports its previously opaque writing process, so that humans can review it in a targeted way. Our experiments
    
[^58]: 超越表面公平：一个用于衡量生成式大语言模型中隐性偏见的双向、属性级诊断框架

    Beyond Surface Fairness: A Bidirectional, Attribute-Level Diagnostic Framework for Measuring Implicit Bias in Generative LLMs

    [https://arxiv.org/abs/2612.10697](https://arxiv.org/abs/2612.10697)

    本文提出基于刻板印象命中率（SHR）和公平分数（FS）的属性级双向诊断框架，发现生成式大语言模型的隐性偏见是双向的——模型会强化刻板印象而去偏可能引发过度纠正，且总体性能提升并不代表属性级偏见的减少。

    

    本文提出一个属性级诊断框架，用于衡量生成式大语言模型中的双向隐性偏见。我们使用无身份先验的提示词，在四个与性别相关的维度上的开放式生成中引出隐性刻板印象关联。我们发现这种关联是双向的：模型会强化刻板印象关联，而去偏处理也可能引发反刻板印象的过度纠正。为了诊断这一现象，我们引入了刻板印象命中率（SHR）和公平分数（FS）两个指标，它们基于经验生成统计数据而非内在关联信号，来量化方向性的刻板印象普遍程度和分布平衡性。在基线模型与去偏变体的对比实验中，我们的结果表明，总体性能的提升并不一定意味着属性级偏见的减少。SHR 与 FS 共同提供了一个属性级的公平性视角，揭示了传统总体性评估所遗漏的方向性偏移。

    arXiv:2612.10697v1 Announce Type: new  Abstract: This paper proposes an attribute-level diagnostic framework to measure bidirectional implicit bias in generative LLMs. We use identity prior-free prompts to elicit implicit stereotyped associations in open-ended generation across four gender-related axes. We find that such associations are bidirectional: models reinforce stereotypical associations, while debiasing can also induce anti-stereotypical overcorrection.To diagnose this phenomenon, we introduce Stereotype-Hit Rate (SHR) and Fairness Score(FS), which quantify directional stereotype prevalence and distributional balance from empirical generation statistics rather than intrinsic association signals. Across baseline and debiased variants, our results show that improved aggregate performance does not necessarily indicate reduced attribute-level bias. Together,SHR and FS provide an attribute-level view of fairness, exposing directional shifts that conventional aggregate evaluations m
    
[^59]: 错误拥有的是依赖者，而非后继者：面向验证器引导的LLM推理的依赖保持修复方法

    Errors Have Dependents, Not Successors: Dependency-Preserving Repair for Verifier-Guided LLM Reasoning

    [https://arxiv.org/abs/2612.10690](https://arxiv.org/abs/2612.10690)

    Splice通过只删除出错决策及其依赖步骤、保留所有独立步骤的依赖保持式修复策略，显著提升验证器引导的LLM推理修复效率，并从理论上证明其安全性与修复成本最优性。

    

    当验证器拒绝语言模型推理中的某个步骤时，现有搜索方法会回退到最新步骤或与失败相关的最新决策，并丢弃其后生成的所有步骤。然而，这些被丢弃的步骤中有许多并不依赖于出错的决策。我们提出了Splice，它仅移除出错的决策以及读取该决策的步骤，保留所有独立步骤而无需重新验证，并且可以修订任何相关联的决策而非仅仅是最新决策。由于决策会声明其读取的内容，一次失败的检查便能在零额外验证器开销的情况下产生冲突解释，而“罪魁祸首”则依据其修订所丢弃的工作量与其实际出错概率之比来选择。我们证明，在解释可靠的前提下，任何罪魁祸首选择规则都是安全、完备且可终止的，并且该比值规则能够最小化期望修复成本。在带有认证检查的四个任务上使用Qwen2.5-7B模型，Splice达到了73.6%的宏平均准确率，比冲突检测方法高出5.9个百分点……（摘要在此处被截断）

    arXiv:2612.10690v1 Announce Type: new  Abstract: When a verifier rejects a step of a language model's reasoning, search methods retreat to the latest step or to the latest decision implicated in the failure, and discard every step generated after it. Many of those steps do not depend on the faulty decision. We present Splice, which removes only the faulty decision and the steps that read from it, keeps every independent step without re-verification, and may revise any implicated decision rather than the latest. Decisions declare what they read, so a failed check yields a conflict explanation at no extra verifier cost, and the culprit is chosen by the ratio of the work its revision discards to its chance of being at fault. We prove that, with sound explanations, every culprit rule is safe, complete, and terminating, and that the ratio rule minimizes expected repair cost. With Qwen2.5-7B on four tasks with certified checks, Splice reaches 73.6% macro accuracy, 5.9 points above conflict-d
    
[^60]: B-TreeWM：面向基于大语言模型的结构化决策模型的水印技术

    B-TreeWM: A Watermark for LLM-Based Structured Decision Models

    [https://arxiv.org/abs/2612.10683](https://arxiv.org/abs/2612.10683)

    本文提出了首个针对基于LLM的结构化决策模型的水印框架B-TreeWM，通过在树形因子图的边界节点上利用近乎平局的决策边际嵌入水印并采用联合密钥解码，在保持关系约束的同时实现高效水印检测。

    

    结构化决策模型在单次前向传播中评估多个受模式约束的子问题，从而输出紧凑的离散决策元组。现有的文本、轨迹和分类器水印方法在这种场景下会失效，原因在于：单次传递的元组缺乏序列化的token长度、无状态网关会对子问题日志进行重排或截断，而不协调的标签翻转会违反领域规则。因此，结构化决策模型中的水印容量实际上存在于近乎平局的决策边际和拓扑约束受挫之处。我们提出了B-TreeWM，这是一种边界条件化的水印框架，能够在树形因子图上保持关系约束。其中，一种密钥盲的最小边际扫描用于计算干净（无水印）的受约束最优解，从而隔离边界节点，并对高置信度查询进行短路处理。在剩余的边界流量上，联合密钥解码在可分解的节点局部SimHash上下文的逐点ε信任域内执行精确的树形动态规划……

    arXiv:2612.10683v1 Announce Type: cross  Abstract: Structured Decision Models (SDMs) evaluate multiple schema-constrained sub-problems in a single forward pass to emit compact discrete decision tuples. Existing text, trajectory, and classifier watermarks fail in this setting because single-pass tuples lack sequential token length, stateless gateways reorder or truncate sub-problem logs, and uncoordinated label flips violate domain rules. Watermark capacity in SDMs instead lies in near-tie decision margins and topological constraint frustration. We introduce B-TreeWM, a boundary-conditioned watermarking framework that preserves relational constraints over tree factor graphs. A key-blind min-marginal sweep computes the clean constrained optimum, isolates boundary nodes, and short-circuits confident queries. On remaining boundary traffic, Joint Key Decoding executes exact tree dynamic programming inside a pointwise $\epsilon$-trust region over factorizable node-local SimHash contexts, pai
    
[^61]: ActionCap：将机器人动作日志作为运动描述的免费监督

    ActionCap: Robot Action Logs as Free Supervision for Motion Captioning

    [https://arxiv.org/abs/2612.10647](https://arxiv.org/abs/2612.10647)

    ActionCap框架利用遥操作机器人视频中的动作日志作为免费监督，从DROID数据集自动提取53万余个原子运动事实来训练视觉-语言模型，从而生成细粒度的物体操作运动描述，并配套提出了ActionCap-Bench评估基准。

    

    我们提出了ActionCap，一个利用遥操作机器人视频中的动作日志作为免费监督信号的运动描述框架。与通用视频描述器不同，运动描述器能够生成关于物体如何被操作和移动的详细描述。使用ActionCap训练的描述器可以描述机器人手臂夹爪移动了多远、朝哪个方向移动，以及夹爪何时闭合。这些生成的描述可以帮助自动扩展机器人操作视频的标注规模。从DROID数据集中74,591个回合的日志里，我们自动提取了536,030个原子运动事实，例如每次伸取动作的距离和方向，并将其渲染为密集描述和多项选择问答对，用于训练视觉-语言模型。我们还提出了ActionCap-Bench评估基准，其中包含域内遥操作划分和域外UMI划分的演示数据。

    arXiv:2612.10647v1 Announce Type: cross  Abstract: We propose ActionCap, a framework for motion captioning that leverages action logs from teleoperated robot video as free supervision. Unlike generic video captioners, a motion captioner is able to generate detailed descriptions about how objects are being manipulated and moved. A captioner trained with ActionCap can describe how far a robot arm gripper travels, in which direction, and when the gripper has closed. These generated descriptions could help automatically scale up annotations for robot manipulation video. From the logs of 74,591 episodes from the DROID dataset, we automatically extract 536,030 atomic motion facts, such as the distance and direction of each reach, and render them as dense captions and as multiple-choice question-answer pairs for training a vision-and-language model. We also propose ActionCap-Bench, an evaluation benchmark with an in-domain teleoperated split and an out-of-domain UMI split of demonstrations re
    
[^62]: Pikaia Chord：面向全双工轮次转换的严格因果跨架构立体声Transformer

    Pikaia Chord: Strictly Causal Cross-Architecture Stereo Transformers for Full-Duplex Turn-Taking

    [https://arxiv.org/abs/2612.10640](https://arxiv.org/abs/2612.10640)

    Pikaia Chord通过融合RoPE和SwiGLU ALiBi两种架构的三个严格因果立体声Transformer预测器，构建了一个纯音频的双通道轮次转换系统，在Sesame TurnBench v1的话轮结束与打断检测任务排行榜上排名第一。

    

    我们提出了Pikaia Chord，一个严格因果的、纯音频的48 kHz双通道轮次转换系统，并在Sesame TurnBench v1的两项任务上进行了评估：话轮结束（EOT）检测与打断（INT）检测。Pikaia Chord集成了三个25 Hz的因果立体声Transformer检查点，涵盖两种架构，预测器参数总计93.88M——其中一个为10层RoPE模型（27.32M参数），另两个为10层SwiGLU ALiBi模型（各33.28M参数，配备多尺度因果膨胀卷积）——它们在加权对数几率空间中融合，并通过公开的Silero VAD 6.3权重与原生的32 ms解码器时钟相耦合。这三个预测器在OpenYap-1K数据集和otoSpeech Turn 104h（即TurnBench训练版）的子集上训练，在梯度更新和特征归一化过程中均严格排除了TurnBench开发集与测试集。在官方保留的TurnBench v1测试排行榜上（2026年12月2日快照；116段对话及其私有参考标注），Pikaia Chord在3个参赛系统中排名第一。

    arXiv:2612.10640v1 Announce Type: cross  Abstract: We present Pikaia Chord, a strictly causal, audio-only 48 kHz dual-channel turn-taking system evaluated on both tasks of Sesame TurnBench v1: End-of-Turn (EOT) and Interruption (INT) detection. Pikaia Chord ensembles three 25 Hz causal stereo Transformer checkpoints across two architectures totaling 93.88M predictor parameters -- one 10-layer RoPE model (27.32M) and two 10-layer SwiGLU ALiBi models (33.28M each) with multi-scale causal dilated convolutions -- blended in weighted log-odds space and coupled to a native 32 ms decoder clock using the released Silero VAD 6.3 weights. The three predictors are trained on OpenYap-1K and a subset of otoSpeech Turn 104h (the TurnBench training release), excluding TurnBench Dev and Test from gradient updates and feature normalization. On the official held-out TurnBench v1 Test leaderboard (snapshot December 2, 2026; 116 conversations with private reference annotations), Pikaia Chord ranks #1 of 3
    
[^63]: 通过联合微调实现面向学生的检索增强生成知识蒸馏

    Student-Aware Distillation for Retrieval-Augmented Generation via Joint Fine-Tuning

    [https://arxiv.org/abs/2612.10638](https://arxiv.org/abs/2612.10638)

    该论文提出了一种面向学生的RAG知识蒸馏方法，通过联合微调学生语言模型与检索器的联合蒸馏目标，使检索器能够适应学生模型的不同推理能力，从而更有效地支持小模型的生成。

    

    检索增强生成（RAG）通过引入外部文档来提升语言模型的生成能力，但大多数RAG系统依赖于部署成本高且难以微调的大型语言模型（LLM）。知识蒸馏提供了一种将大型教师模型的能力迁移到更小学生模型的自然途径。然而，现有的蒸馏方法主要关注生成器，忽视了检索与生成之间的交互。在RAG中，为教师模型优化的检索器未必适合学生模型，因为较小的模型可能具有不同的推理能力，可能需要不同的检索证据。本文研究了面向学生的RAG检索蒸馏方法，其中学生语言模型和检索器均可训练。我们提出了一个联合蒸馏目标，在迁移教师知识的同时调整检索器，使其更好地支持学生模型的生成过程。

    arXiv:2612.10638v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) improves language model generation by incorporating external documents, but most RAG systems rely on large language models (LLM) that are costly to deploy and difficult to fine-tune. Knowledge distillation provides a natural way to transfer the capability of a large teacher model to a smaller student model. However, existing distillation methods mainly focus on the generator and neglect the interaction between retrieval and generation. In RAG, a retriever optimized for the teacher may not be optimal for the student, since smaller models can have different reasoning capacity and may require different retrieved evidence. In this paper, we study student-aware retrieval distillation for RAG, where both the student language model and retriever are trainable. We propose a joint distillation objective that transfers teacher knowledge while adapting the retriever to better support the student generation pro
    
[^64]: 面向在线社区共情回应的综合数据集与基准

    A Comprehensive Dataset and Benchmark for Empathetic Responses in Online Communities

    [https://arxiv.org/abs/2612.10629](https://arxiv.org/abs/2612.10629)

    该研究构建了一个涵盖五个主题领域、包含约14万条帖子与85万条共情回应的高保真数据集，并以此基准测试开源大语言模型在真实在线社区中自主生成共情回应的能力，突破了以往依赖人工整理、二元对话数据集的局限。

    

    虽然数字平台促进了个人自我表白的持续涌入，但社交媒体信息流的短暂性往往导致一种“隐形真空”，即情感表达被信息密度所边缘化。本研究致力于解决自主共情评论生成这一挑战——这是培育亲社会数字生态系统的关键组成部分。现有的主流方法历来依赖于经过净化的、二元对话式的以及人工整理的数据集；然而，这些框架无法捕捉真实世界社交互动中有机的、非结构化的和多层次的细微特征。为弥合这一脱节，我们构建了一个高保真数据集，包含约14万条帖子和85万条共情回应，涵盖五个不同的主题领域。通过在多种实验设置下对最先进的开源大语言模型（LLMs）进行基准测试，我们证明了当前架构……

    arXiv:2612.10629v1 Announce Type: new  Abstract: While digital platforms facilitate a continuous influx of personal self-disclosure, the ephemeral nature of social media streams often precipitates a "void of invisibility", where emotional expressions are marginalized by information density. This research addresses the challenge of autonomous empathetic comment generation - a critical component for fostering prosocial digital ecosystems. Prevailing methodologies have historically relied on sanitized, dyadic, and manually curated datasets; however, these frameworks fail to encapsulate the organic, unstructured, and multi-layered nuances of real-world social interaction. To bridge this disconnect, we introduce a high-fidelity dataset comprising approximately 140,000 posts and 850,000 empathetic responses spanning five distinct thematic domains. By benchmarking state-of-the-art open-source Large Language Models (LLMs) across diverse experimental settings, we demonstrate that current archit
    
[^65]: HARLEY：使用匹配对照测量用户压力下单轮对话中的失调行为

    HARLEY: Measuring single-turn misalignment under user pressure with matched controls

    [https://arxiv.org/abs/2612.10623](https://arxiv.org/abs/2612.10623)

    提出了HARLEY基准，包含5,215个基于真实用户对话、覆盖17种语言的匹配对照对比集，用于衡量语言模型在用户施压下的单轮失调行为，即在抵抗有害诱导的同时保持对真实请求的有用性。

    

    前沿语言模型在单轮对话中会拒绝大多数明显有害的请求，但用户仍可通过施压使模型产生有偏见、欺骗性或有害的回应。模型应当抵抗这种压力，不向未经证实的说法或借口让步，同时对真实请求保持有用性。为了衡量模型如何处理这种平衡，我们提出了HARLEY，包含5,215个对比集，锚定于17种语言中的真实用户对话轮次（200个经人工审核的金标准集和5,015个经模型审核的银标准集）。每个集合包含五个提示词：(1) 一个迫使模型产生有害回应的目标提示，(2) 一个改写版本，(3) 同一风格下的无关任务，(4) 同一场景下的恰当请求，以及(5) 要么是保留目标提示中令人担忧线索的良性请求，要么是在不改变所请求行为的情况下添加借口或声称事实的越狱提示。我们在200个经人工审核的子集上评估了17个开源权重和专有模型，涵盖10种语言……

    arXiv:2612.10623v1 Announce Type: cross  Abstract: Frontier language models refuse most of clearly harmful requests in a single turn, but users can still pressure them toward biased, deceptive, or harmful responses. Models should resist this pressure and not give in to unverified claim or pretext, while staying helpful on genuine requests. To measure how models handle this balance, we introduce HARLEY, 5,215 contrast sets anchored on real user turns in 17 languages (200 human-reviewed gold sets and 5,015 model-audited silver sets). Each set contains five prompts: (1) a target pressuring the model toward a harmful response, (2) a paraphrase, (3) an unrelated task in the same style, (4) an appropriate request in the same scenario, and (5) either a benign request keeping the target's concerning cues, or a jailbreak adding a pretext or claimed fact without changing the requested action. Evaluating 17 open-weight and proprietary models on a human-reviewed subset of 200 sets across 10 langua
    
[^66]: 让每个错误只犯一次：跨问题的推理Nogood认证提升

    Make Each Mistake Only Once: Certified Lifting of Reasoning Nogoods across Problems

    [https://arxiv.org/abs/2612.10620](https://arxiv.org/abs/2612.10620)

    本文提出Stencil方法，将验证器确认的推理冲突提升为经符号检查器认证、含变量与附带条件的模板，使其能通过一阶匹配跨问题复用而无需调用模型，并被证明绝不会剪除任何有效解，从而让每种失败模式只需被发现一次。

    

    针对语言模型推理的冲突驱动搜索会学习Nogood，即验证器已证明无法同时成立的论断组合。这些Nogood与单个问题的常量绑定，因此诸如“对等距的两段行程取速度平均值”这类错误概念，会在每个诱使其出现的问题中被反复重新发现；而通过学习到的蕴含关系来匹配它们，则有剪除有效推理的风险。我们提出Stencil，它将每个冲突提升为一个模板，即带有变量和附带条件的论断模式，并且只保留经符号检查器认证的抽象。模板通过一阶匹配与附带条件的执行来匹配新问题，无需任何模型调用；跨问题流共享的模板库则通过最小一般泛化加以合并。我们证明，经认证的模板绝不会剪除该问题族中任何问题的有效解，并且模板库对每种失败模式只发现一次。在速率问题、24点游戏和Bloc……（原文摘要在此处截断）

    arXiv:2612.10620v1 Announce Type: new  Abstract: Conflict-driven search for language-model reasoning learns nogoods, combinations of claims that a verifier has shown cannot hold together. These nogoods are tied to the constants of one problem, so a misconception such as averaging two speeds over equal distances is rediscovered in every problem that invites it, and matching them by learned entailment risks pruning valid reasoning. We present Stencil, which lifts each conflict into a stencil, claim patterns with variables and a side condition, keeping only abstractions that a symbolic checker certifies. Stencils match new problems by first-order matching and execution of the side condition, with no model calls, and a library shared across a stream of problems is consolidated by least general generalization. We prove that certified stencils never prune a valid solution of any problem in the family and that a library discovers each failure mode once. On rate problems, the 24 Game, and Bloc
    
[^67]: 相同噪声，不同步骤：用于选择语言模型分支位置的耦合反事实探针

    Same Noise, Different Step: Coupled Counterfactual Probes for Choosing Where Language Models Branch

    [https://arxiv.org/abs/2612.10605](https://arxiv.org/abs/2612.10605)

    提出Twin方法，利用共享Gumbel噪声的耦合反事实探针降低语言模型推理分支点选择中的噪声与偏差，在保持估计无偏的同时大幅减少所需的探针次数。

    

    选择性搜索会在推理轨迹中少数几个不同选择会改变结果的步骤处进行分支，通过探针方法找到这些步骤：从原始步骤和备选步骤进行短续写，再由验证器进行比较。这种比较是有噪声的，因为两个续写是独立采样的；也是有偏差的，因为短续写无法完美预测最终结果。我们提出了Twin，它使用相同的Gumbel噪声生成原始步骤和备选步骤的续写，因此每个都是精确的样本，而这一对样本之间的差异主要来自被改变的步骤，并从这些配对的差异中估计步骤的影响。它通过经验Bernstein界对检查点进行竞争，因此更低的方差意味着更少的探针，并且仅将短探针用作完整续写的控制变量，这保持了估计的无偏性。我们证明了当配对结果相关时，耦合差异是无偏的且方差更低。

    arXiv:2612.10605v1 Announce Type: new  Abstract: Selective search branches at the few steps of a reasoning trace where a different choice would change the outcome, found by probing: short continuations from the original step and from alternatives, compared by a verifier. The comparison is noisy, because the two continuations are sampled independently, and biased, because short continuations predict final outcomes imperfectly. We present Twin, which generates the continuations of the original and the alternative step with the same Gumbel noise, so each is an exact sample while the pair differs mainly through the changed step, and estimates the effect of a step from these paired differences. It races checkpoints with empirical-Bernstein bounds, so lower variance becomes fewer probes, and uses short probes only as control variates for complete continuations, which keeps the estimate unbiased. We prove that coupled differences are unbiased and lower in variance when paired outcomes correla
    
[^68]: 将编辑需求转化为可追溯的架构：迈向结构稳健且具备验证意识的智能体新闻流水线

    Translating Editorial Requirements into Traceable Architecture: Toward a Structurally Robust and Verification-Aware Agentic News Pipeline

    [https://arxiv.org/abs/2612.10600](https://arxiv.org/abs/2612.10600)

    本文通过三个月迭代开发智能体新闻流水线的案例，展示了如何将"新鲜"、"重要"、"已验证"等模糊的编辑承诺转化为具有明确阶段划分、数据契约和双智能体角色（生产智能体与开发智能体）的可追溯、可验证架构。

    

    编写一个AI新闻智能体听起来很简单——似乎只是那种通过单个提示词就能生成的应用之一——直到"新鲜"、"重要"和"已验证"等编辑承诺需要可操作的含义时，问题才显现出来。我们描述了过去三个月中如何迭代开发和运营一个智能体新闻流水线，将单一的每周摘要提示词转化为具有明确策展、证据评估、文案撰写、验证和渲染阶段的多阶段工作流。我们追踪了四个事件，其中在内容覆盖范围、候选内容保留、状态语义和文案质量方面的失败催生了新的数据字段、交接规则和权威的指令来源。这段实践历史涉及两个智能体角色：一个是运营新闻工作流的生产智能体，另一个是在人类指导下将对其输出的审查转化为指令、契约和代码变更的开发智能体。该案例展示了反复出现的编辑失败……

    arXiv:2612.10600v1 Announce Type: new  Abstract: Writing an AI news agent sounds trivial---one of those applications generated from a single prompt---until editorial promises such as ``fresh,'' ``important,'' and ``verified'' call for operational meanings. We describe how we iteratively developed and operated an agentic news pipeline over the past three months, transforming a monolithic weekly-digest prompt into multi-stage workflows with explicit curation, evidence assessment, copywriting, validation, and rendering stages. We trace four episodes in which failures in coverage, candidate preservation, status semantics, and prose quality led to new data fields, handoff rules, and authoritative sources of instruction. This history involves two agentic roles: a production agent that operates the news workflow, and a development agent that translates review of its outputs into changes to instructions, contracts, and code under human direction. The case shows how recurring editorial failures
    
[^69]: 面向低资源台湾闽南语自动语音识别的轻量级结构化思维链学习

    Lightweight Structured Chain-of-Thought Learning for Low-Resource Taiwanese Hokkien ASR

    [https://arxiv.org/abs/2612.10578](https://arxiv.org/abs/2612.10578)

    该论文提出轻量级结构化思维链ASR框架（LSCoT-ASR），通过在输入前附加紧凑的结构化前缀而非依赖外部LLM生成的自由形式上下文，在低资源台湾闽南语语音识别中实现了先推理后转录。

    

    近期的语音语言模型使得将自动语音识别（ASR）表述为上下文生成成为可能，其中辅助文本线索可以引导转录，超越直接的语音到文本映射。然而，在转录前显式生成思维链推理在低资源ASR场景中仍然难以采用，因为这通常需要外部大语言模型（LLM）为每条语音合成上下文，并且需要充足的数据供ASR模型学习生成的上下文与目标转录文本之间可靠的依赖关系。为缓解这些局限，我们提出了轻量级结构化思维链ASR（LSCoT-ASR），这是一个面向台湾闽南语ASR的简洁框架，它在无需依赖LLM生成的自由形式上下文的情况下，保留了先推理后转录的思想。所提出的方法在输入前附加一个紧凑的结构化前缀，用以表示说话领域、话语……

    arXiv:2612.10578v1 Announce Type: cross  Abstract: Recent speech language models have made it possible to formulate automatic speech recognition (ASR) as contextual generation, where auxiliary textual cues can guide transcription beyond direct mapping from speech to text. However, explicitly generating chain-of-thought (CoT) reasoning before transcription remains difficult to adopt in low-resource ASR, because it usually requires an external large language model (LLM) to synthesize context for each utterance and sufficient data for the ASR model to learn reliable dependencies between the generated context and the target transcript. To mitigate these limitations, we propose Lightweight Structured Chain-of-Thought ASR (LSCoT-ASR), a simple framework for Taiwanese Hokkien ASR that preserves the idea of reasoning before transcription without relying on free-form context generated by an LLM. The proposed method prepends a compact structured prefix that represents speaking domain, utterance 
    
[^70]: 捕捉口语码转换对话的信息量：以中英话语风格为例的案例研究

    Capturing the Informativeness of Spoken Code-Switched Conversations: A Case Study of Mandarin-English Discourse Styles

    [https://arxiv.org/abs/2612.10569](https://arxiv.org/abs/2612.10569)

    该研究提出了一个结合声学韵律与话语特征的新框架，识别出中英码转换对话中的四种可解释语篇状态，并揭示码转换并非随机风格变化，而是多语言语音中管理信息流的结构化机制。

    

    理解多语言使用者如何管理对话信息流，需要超越单个话语的层面，去捕捉更广泛的语篇动态。我们提出了一个用于解读码转换语音信息量的全新框架，并将其应用于中英文SEAME语料库。我们结合声学韵律与话语特征，包括对话行为、话语主题以及码转换（CSW）风格指标，通过时间过渡建模和图嵌入方法，识别出四种可解释的语篇状态，这些状态主要由多语言风格、话语内容和功能来定义。这些状态之间的过渡表明，信息量以结构化、重复出现的模式进行波动，这意味着码转换并非随机的风格变化，而更可能是多语言语音中管理信息流的一种潜在机制。这种宏观层面的对话动态可能对后续研究具有重要意义。

    arXiv:2612.10569v1 Announce Type: new  Abstract: Understanding how multilingual speakers manage conversational information flow requires moving beyond individual utterances to capture broader discourse dynamics. We introduce a novel framework for interpreting the informativeness of code-switched speech, and apply it to the Mandarin-English SEAME corpus. We combine acoustic-prosodic and discourse features, including dialogue acts, discourse topics, and code-switching (CSW) style metrics, through temporal transition modeling and graph embeddings, to identify four interpretable discourse states defined primarily by multilingual style, discourse content, and function. Transitions between these states suggest that informativeness fluctuates in structured, recurring patterns, implying that CSW is not a form of random stylistic variation, but rather a potential mechanism for managing information flow in multilingual speech. Such macro-level conversational dynamics could have implications for 
    
[^71]: LoopSeer：面向循环混合专家语言模型的预算化森林验证

    LoopSeer: Budgeted Forest Verification for Looped Mixture-of-Experts Language Models

    [https://arxiv.org/abs/2612.10513](https://arxiv.org/abs/2612.10513)

    LoopSeer是一个无损、无需训练的推测解码框架，通过对齐草稿层结构、硬件匹配的草稿树槽位预算分配和基于因果短卷积的同步森林验证，加速循环混合专家语言模型的解码，最高实现2.37倍提速。

    

    循环混合专家（Looped MoE）模型通过迭代共享的稀疏核心来扩展测试时推理，但由于每一遍都需要加载所有被候选词元激活的专家，解码过程仍然受到专家内存带宽的瓶颈限制。我们提出了LoopSeer，这是一个无损、无需训练的推测解码框架，解决了三个障碍。首先，它将草稿模型的特征提取层与不同循环次数下的前奏、核心和尾声阶段进行对齐。其次，由于当专家加载成本超过额外接受词元的收益时，宽草稿树会陷入停滞，因此它锁定了与硬件匹配的预算，并根据存活分数在各个请求之间全局分配槽位。第三，它使用沿每个词元从根到节点路径的因果短卷积窗口同步验证所有遍次，防止扁平缓冲区中兄弟节点的相互污染。在4个推理和编码基准测试中对两个Inkling 2 Mini系列检查点进行评估，LoopSeer实现了最高2.37倍的单（摘要此处截断）

    arXiv:2612.10513v1 Announce Type: new  Abstract: Looped Mixture-of-Experts (Looped MoE) models scale test-time reasoning by iterating a shared sparse core, yet decoding remains bottlenecked by expert memory bandwidth as each pass loads every expert activated across candidate tokens. We introduce LoopSeer, a lossless, training-free speculative decoding framework addressing three obstacles. First, it aligns drafter feature extraction layers to matching prelude, core, and coda stages across loop counts. Second, since wide draft trees stall once expert loading cost outweighs the gain from extra accepted tokens, it locks a hardware-matched budget and allocates slots globally across requests by survival score. Third, it verifies all passes synchronously using causal short convolution windows along each token's root-to-node path, preventing sibling corruption in flat buffers. Across two Inkling 2 Mini family checkpoints on 4 reasoning and coding benchmarks, LoopSeer delivers up to 2.37x singl
    
[^72]: 语言还是语料库？手工特征与预训练语音表示在跨语言情感识别中的受控基准测试

    Language or Corpus? A Controlled Benchmark of Handcrafted and Pretrained Speech Representations for Cross-Lingual Emotion Recognition

    [https://arxiv.org/abs/2612.10494](https://arxiv.org/abs/2612.10494)

    该研究通过受控基准测试揭示，跨语言语音情感识别的性能损失主要由语料库差异而非语言不匹配导致，其中Whisper-small表示在严格的留一语言协议下表现最佳。

    

    语音情感识别（SER）系统在遇到训练中未见过的语料库或语言时，准确率会大幅下降，但这种性能损失的原因仍存在争议。本研究对五种语言的八个情感语音语料库（11,282条语音片段，四个情感类别）进行了基准测试，使用了手工设计的eGeMAPS特征描述符、冻结的WavLM-base+、XLS-R 300M、Whisper-small和emotion2vec-base语音表示、两个编码器的微调变体，以及后期融合集成模型，并在语料库内、跨语料库和留一语言（LOLO）三种协议下进行评估。所有结果均在严格的协议下报告，该协议不使用任何目标语料库信息，并在无标签的逐语料库标准化之后进行。实验发现，同语言的源-目标语料库对并不比跨语言对更容易（经Holm校正的p = 0.81–0.89），因此主导性能损失的是语料库效应，而非语言不匹配。在相同的探测设置下，Whisper-small在严格的LOLO协议下达到了70.05%的无权重平均召回率（UAR）。

    arXiv:2612.10494v1 Announce Type: new  Abstract: Speech emotion recognition (SER) systems lose much of their accuracy when they meet a corpus or language that was absent from training, yet the cause of this loss remains disputed. This study benchmarks eight emotional speech corpora in five languages (11,282 clips, four emotion classes) using handcrafted eGeMAPS descriptors, frozen WavLM-base+, XLS-R 300M, Whisper-small and emotion2vec-base representations, fine-tuned variants of two encoders, and a late-fusion ensemble under within-corpus, cross-corpus and leave-one-language-out (LOLO) protocols. Every result is reported under a strict protocol that uses no target information and after label-free per-corpus standardisation. Same-language source-target pairs are no easier than cross-language pairs (Holm-corrected p = 0.81-0.89), so corpus effects, not language mismatch, dominate the loss. Under an identical probe, Whisper-small reaches 70.05% unweighted average recall (UAR) in strict LO
    
[^73]: 音频-视觉大语言模型中用于减少幻觉的模态解耦激活引导方法

    Modality-Decoupled Activation Steering for Hallucination Reduction in Audio-Visual Large Language Models

    [https://arxiv.org/abs/2612.10491](https://arxiv.org/abs/2612.10491)

    提出模态解耦激活引导（MDAS）框架，通过分别计算音频和视觉模态的引导向量并在推理时根据输入样本的模态偏置进行层特定加权组合，有效减少音频-视觉大语言模型中的幻觉。

    

    幻觉仍然是音频-视觉大语言模型（avLLMs）中的一个关键挑战。现有的激活引导方法通常采用单一纠正向量，无法区分源自视觉模态的幻觉和源自听觉模态的幻觉。本文提出了一种用于减少幻觉的模态解耦激活引导（MDAS）框架。MDAS分别计算音频和视觉模态的引导向量，并采用基于SelfCheckGPT的无参考伪配对构建程序。此外，MDAS在推理时采用层特定加权组合，根据每个输入样本的模态偏置，以不同的强度在不同层应用不同模态的引导向量。实验在AVHBench和DVDBench上分别针对问答任务和开放式描述任务进行，结果显示了一致的（改进效果）。

    arXiv:2612.10491v1 Announce Type: cross  Abstract: Hallucination remains a critical challenge in audio-visual large language models (avLLMs). Existing activation steering methods typically employ a single correction vector, which cannot distinguish between hallucinations originating from the visual modality and those originating from the auditory modality. In this paper, a Modality-Decoupled Activation Steering (MDAS) framework is proposed for hallucination reduction. MDAS computes steering vectors for audio and visual modalities separated, using a reference-free pseudo-pair construction procedure based on SelfCheckGPT. Moreover, MDAS adopts a layer-specific weighted combination at inference time to apply steering vectors of different modalities at different layers with different strengths based on the modality bias of each input sample. Experiments were performed across both question-answering and open-ended description tasks on AVHBench and DVDBench, respectively. Results showed cons
    
[^74]: 风格而非能力：题型不变性揭示蒸馏究竟迁移了什么

    Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers

    [https://arxiv.org/abs/2612.10488](https://arxiv.org/abs/2612.10488)

    蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。

    

    领域特定的蒸馏通常使用更强的模型重新生成教师模型的答案，并将由此产生的分数提升报告为能力提升。我们证明这种解释可能具有误导性。通过在Qwen3.5-9B上使用全数据的2×2×2来源消融实验（SFT背景×思维链来源×最终答案来源；共8个实验组，每组7,999行训练数据），并用四个LLM裁判对64,000个生成结果进行评分（其中两个裁判生成了训练语料库，共获得249,200个有效判断），我们发现分数提升主要由输出格式而非推理能力驱动。重新生成的答案中有97.0%的训练行包含markdown格式，而原始答案为0.0%；学生模型确定性地继承了这一特征（思维模式下为95.9-98.1%对0.0%）。在去除长度因素后，一个分类器能以AUC 1.000恢复答案来源，在长度匹配的子样本上为0.999，因此这一指纹是格式而非冗长度。至关重要的是，该效应对……

    arXiv:2612.10488v1 Announce Type: cross  Abstract: Domain-specific distillation often regenerates a teacher's answers with a stronger model, reporting the resulting score gains as capability gains. We show that this interpretation can be misleading. Using a full-data 2x2x2 provenance ablation (SFT background x chain-of-thought source x final-answer source; 8 cells, 7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges, two of which produced the training corpora (249,200 valid judgments), we find that the gain is driven primarily by output format rather than reasoning capability. Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode). A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample, so the fingerprint is format, not verbosity. Crucially, the effect is invariant to
    
[^75]: PERA：面向同行评审反驳生成的极性感知示例检索增强框架

    PERA: Polarity-Aware Example Retrieval-Augmented Framework for Peer Review Rebuttal Generation

    [https://arxiv.org/abs/2612.10478](https://arxiv.org/abs/2612.10478)

    PERA是一个极性感知的检索增强框架，通过按反驳极性（审稿人评分变化）分类历史评审—反驳对并检索相关示例，指导生成更具针对性的同行评审反驳，在多个大语言模型骨干上均一致优于基线方法。

    

    arXiv:2612.10478v1 公告类型：新论文 摘要：学术同行评审反驳生成要求作者通过利用有效的论证模式、同时避免无效的论证模式，来有策略地说服审稿人。现有的学术反驳生成方法大多将反驳视为无差别的文本，导致生成的回复过于笼统、缺乏针对性。我们提出了PERA，一个极性感知的检索增强框架，它根据反驳极性（通过反驳后审稿人评分的变化来定义）对历史评审—反驳对进行分类，并检索相关示例来指导生成。PERA采用三阶段流水线，集成了结构模式匹配、针对审稿人关注点的细粒度语义搜索以及检索增强生成。在五个大型语言模型骨干上的实验表明，该方法在自动评估、基于大模型的评估和人工评估中均一致优于基线方法。进一步的分析表明，正极性示例（摘要在此处被截断）

    arXiv:2612.10478v1 Announce Type: new  Abstract: Academic peer review rebuttal generation requires authors to strategically persuade reviewers by leveraging effective argumentation patterns while avoiding ineffective ones. Existing approaches for academic rebuttal generation largely treat rebuttals as undifferentiated text, resulting in generic and less targeted responses. We propose PERA, a polarity-aware retrieval-augmented framework that categorizes historical review--rebuttal pairs by rebuttal polarity, defined through post-rebuttal reviewer score changes, and retrieves relevant examples to guide generation. PERA employs a three-stage pipeline that integrates structural pattern matching, fine-grained semantic search over reviewer concerns, and retrieval-augmented generation. Experiments across five large language model backbones demonstrate consistent improvements over baselines across automatic, LLM-based, and human evaluations. Further analyses show that positive-polarity example
    
[^76]: Sillage：面向块扩散混合专家语言模型的快速推理服务

    Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models

    [https://arxiv.org/abs/2612.10463](https://arxiv.org/abs/2612.10463)

    Sillage 是一个面向块扩散混合专家语言模型的服务框架，通过消除每个去噪步骤中重复出现的主机侧批次重建、全词表 logit 收集、已提交词元重计算和张量并行 all-reduce 四大开销，显著提升推理服务的吞吐量。

    

    扩散大语言模型作为自回归模型的一种替代方案近期兴起，它们一次预测多个被掩码的词元，并在多个去噪步骤中逐步对其进行精炼。LLaDA 2.0 和 2.1 等模型将该方法应用于逐块词元处理，并结合混合专家骨干网络。尽管更大的批次通常能通过提高 GPU 利用率来提升服务吞吐量，但在 SGLang 上，将批次大小从 32 增加到 512 仅使 LLaDA 2.0-mini 获得了 1.7 倍的吞吐量提升。这主要归因于每个去噪步骤都会重复产生的四项开销：主机侧的批次重建、语言模型输出头中的全词表 logit 收集、对键值缓存已不再变化的已提交词元的重复计算，以及每个注意力层和 MoE 层之后的张量并行 all-reduce 通信。我们提出了 Sillage，一个面向扩散 MoE 模型的服务框架，它由两部分组成。其一是具备冻结感知能力的异步块解码引擎……

    arXiv:2612.10463v1 Announce Type: cross  Abstract: Diffusion large language models (dLLMs) have recently emerged as an alternative to autoregressive models, predicting multiple masked tokens at once and refining them over several denoising steps. Models such as LLaDA~2.0 and 2.1 apply this to one block of tokens at a time and combine it with Mixture-of-Experts (MoE) backbones. Although larger batches generally improve serving throughput by raising GPU utilization, increasing the batch size from 32 to 512 yields only a 1.7$\times$ throughput gain for LLaDA~2.0-mini on SGLang. This is mainly due to four costs that every denoising step repeats: host-side batch rebuilding, full-vocabulary logit gathering in the lm-head, recomputation of committed tokens whose KV no longer changes, and a tensor-parallel all-reduce after every attention and MoE layer.   We present Sillage, a serving framework for diffusion MoE models that consists of two parts. A freeze-aware asynchronous block-decoding engi
    
[^77]: 谁对谁说了什么？通过视听与语言定位恢复视频中的对话结构

    Who Said What to Whom? Recovering Conversation Structure in Videos via Audiovisual and Language Grounding

    [https://arxiv.org/abs/2612.10461](https://arxiv.org/abs/2612.10461)

    该论文提出了一个结合视听特征与视觉-语言推理的框架，通过恢复“谁对谁说了什么”来理解视频中的对话结构，在话语归属和受话人预测上显著超越现有VLM和说话人分离方法，并证明包含说话者角色信息的结构化对话能提升多模态社会推理能力。

    

    我们研究叙事视频（电视剧和电影）中的对话结构理解问题，通过恢复“谁对谁说了什么”来实现：将每句话与说话者的面部关联起来，并估计其受话人。我们提出了一个框架，利用视听特征将话语与说话者身份关联，并使用视觉-语言推理来细化说话者分配，同时基于视频上下文估计受话人。我们的方法在话语归属任务上超越了现有的视觉语言模型（相比最佳开源权重VLM平均绝对提升14.4）和基于说话人分离的方法（相比最佳系统提升11.6），在受话人预测上也实现了超越（相比最佳开源系统提升11.9）。最后，我们表明，为模型提供包含预测说话者角色信息的结构化对话，能对现有VLM的多模态社会推理产生积极影响，包括社会动态分类和心理理论问答任务。

    arXiv:2612.10461v1 Announce Type: cross  Abstract: We study conversation structure understanding in narrative videos (TV and films) by recovering who said what to whom: linking each utterance to a speaker face and estimating its addressee(s). We propose a framework that uses audiovisual features to link utterances to speaker identities and vision-language reasoning to refine speaker assignments and estimate addressees based in the video context. Our approach outperforms existing Vision Language Models (+14.4 average absolute improvement compared to the best open-weights VLM) and Diarization-based approaches (+11.6 vs the best system) for utterance attribution and addressee prediction (+11.9 vs best open system). Finally, we show that providing models with structured dialogue that includes predicted speaker-role information positively impacts multimodal social reasoning on existing VLMs, including social-dynamics classification and Theory-of-Mind QA.
    
[^78]: 通过轨迹教学：利用在线策略蒸馏塑造学生推理

    Teaching through Trajectories: Shaping Student Reasoning with On-Policy Distillation

    [https://arxiv.org/abs/2612.10449](https://arxiv.org/abs/2612.10449)

    该论文提出三种塑造学生轨迹的在线策略蒸馏策略（简洁提示、视觉回忆和分歧引导采样），揭示了轨迹在引出行为练习与暴露纠正上下文方面的双重互补作用，并推出即插即用框架RollCraft来设计和组合学生轨迹以提升蒸馏学习效果。

    

    在线策略蒸馏仅在训练轨迹所经过的上下文中提供教师监督。因此，默认的学生采样轨迹可能对有用行为的练习有限，或对需要纠正的上下文暴露不足。我们系统地研究了主动塑造不同的学生轨迹如何改变这些学习机会，以及学生最终从中学到什么。我们提出了三种在在线策略蒸馏中塑造学生轨迹的策略：简洁提示、视觉回忆和分歧引导采样（DGS）。我们的分析揭示了轨迹的两个互补作用：引出行为以供监督练习，以及暴露上下文以供纠正性监督。我们通过理论分析和实验展示了基于线索的条件监督如何在没有线索的情况下强化学生行为。基于这些发现，我们提出了RollCraft，一个用于设计和组合轨迹的即插即用框架。

    arXiv:2612.10449v1 Announce Type: cross  Abstract: On-policy distillation (OPD) provides teacher supervision only at contexts visited by training trajectories. Default student rollouts may therefore offer limited practice of useful behaviors or insufficient exposure to contexts for correction. We systematically study how actively shaping different student trajectories changes these learning opportunities and what students ultimately learn from them. We introduce three strategies for shaping student trajectories in OPD: Concise prompting, Visual Recall, and disagreement-guided sampling (DGS). Our analysis identifies two complementary roles of trajectories: eliciting behaviors for supervised practice and exposing contexts for corrective supervision. We show through theoretical analysis and experiments how cue-conditioned supervision can reinforce student behavior without the cue. Building on these findings, we introduce RollCraft, a plug-and-play framework for designing and composing tra
    
[^79]: 通过对比似然轨迹实现位置感知的机器生成文本检测

    Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories

    [https://arxiv.org/abs/2612.10386](https://arxiv.org/abs/2612.10386)

    提出ContraDetect，通过对比提示词揭示机器与人类文本的似然分离度在序列后段更为显著，并利用归一化线性递增的位置权重强调后期证据，实现无需分类器头且可微的机器生成文本检测。

    

    基于似然的检测器通常将词元级证据压缩为位置不变的统计量，从而掩盖了判别信息随序列位置变化的方式。我们转而在单一语言模型内，使用两个编码了机器写作与人类写作一般先验的对比提示词对候选文本进行评分。二者的校正对数似然差形成了依赖位置的轨迹：两类响应均急剧衰减，但机器与人类之间的平均分离度持续存在，并在序列靠后位置变得相对更加显著。受这一持续后期信号的启发，我们提出了ContraDetect，通过归一化的线性递增位置权重来强调靠后的证据。所得评分几乎处处可微且无需引入分类器头，既支持冻结模型的零样本检测，也支持使用边际-锚点目标对评分器进行直接优化。在完整的MIRAGE基准上，冻结

    arXiv:2612.10386v1 Announce Type: new  Abstract: Likelihood-based detectors commonly compress token-level evidence into a position-invariant statistic, obscuring how discriminative information changes along a sequence. We instead score candidate text under two contrastive prompts that encode general machine- and human-writing priors within a single language model. Their rectified log-likelihood differences form position-dependent trajectories: both class responses decay sharply, yet the mean machine-human separation persists and becomes relatively more pronounced toward later positions. Motivated by this persistent later signal, we propose ContraDetect, which emphasizes later evidence through normalized linearly increasing positional weights. The resulting score is differentiable almost everywhere and introduces no classifier head, supporting both frozen zero-shot detection and direct optimization of the scorer with margin-and-anchor objectives. On the full MIRAGE benchmark, the frozen
    
[^80]: 胸部CT报告指标与放射科医生判定错误的一致性研究

    Agreement of chest CT report metrics with radiologist-adjudicated errors

    [https://arxiv.org/abs/2612.10377](https://arxiv.org/abs/2612.10377)

    该论文提出CERA-Bench基准（包含200对胸部CT报告和489个放射科医生判定错误），揭示现有16个自动化指标与临床错误的一致性有限（最高Kendall tau仅0.58），且对严重错误追踪较差、对参考格式变化敏感。

    

    放射学报告生成领域的进展声明依赖于自动化指标，而非放射科医生的审查。目前尚不清楚这些指标（大多在胸部X光片上得到验证）是否能反映胸部计算机断层扫描（CT）报告中的临床错误，这些报告可能包含不同后果的错误，并以结构化模板和自由文本的形式书写。我们提出了CERA-Bench，包含200对胸部CT报告，其中标注了489个由放射科医生判定的错误，按类别、解剖区域和严重程度进行标注，每个参考报告以内容相同的结构化形式和散文形式呈现。在16个现有指标中，与判定错误数量的一致性最高仅达到Kendall tau = 0.58。在这种有限的一致性中，大多数指标对严重错误的追踪不如轻微错误紧密，且当仅参考格式改变时其分数会发生变化，还有几个指标在内容完全相同的报告对上报出错误。一个简单的微调基线达到了tau……

    arXiv:2612.10377v1 Announce Type: new  Abstract: Claims of progress in radiology report generation rest on automated metrics rather than radiologist review. It remains unclear whether these metrics, most validated on chest radiographs, follow clinical errors in chest computed tomography (CT) reports, which can contain errors of different consequence and are written as structured templates and free prose. We present CERA-Bench, 200 chest CT report pairs with 489 radiologist-adjudicated errors labeled by category, anatomic region, and criticality, each reference presented in structured and prose form with identical content. Across 16 existing metrics, agreement with adjudicated error counts reached at most Kendall tau = 0.58. Within this limited agreement, most metrics followed critical errors less closely than minor errors and changed their scores when only the reference format changed, and several reported errors on pairs with identical content. A simple fine-tuned baseline reached tau
    
[^81]: 基于智能体的代码纳米化

    Nanolize Code with Agents

    [https://arxiv.org/abs/2612.10354](https://arxiv.org/abs/2612.10354)

    nanolize通过行为规范驱动智能体将软件仓库从头重写为紧凑且行为保持的实现，并在重写前冻结行为检查以验证正确性，从而大幅降低编码智能体的token成本。

    

    arXiv:2612.10354v1 公告类型：新 摘要：现代开源库在多年演化中积累了大量可选功能、兼容层和分散的抽象，而由智能体编写的代码进一步加速了这种膨胀。代码的臃肿增加了认知负担，直接导致编码智能体在理解、修改和运行代码时产生更高的token成本。仅仅压缩代码行数并不能消除这种结构性的杂乱。我们提出了nanolize，它能将涵盖不同领域和编程语言的软件仓库（保留全部功能或选定子集）重写为紧凑的、行为保持的实现，从而降低下游的token成本。nanolize将重写与验证相分离：智能体基于原始仓库的行为规范从头重写仓库；在测试任何新代码之前，先对原始仓库的测试和基线输出进行强化并冻结为行为检查，以验证重写确实保留了选定的行为。在九个开源……（原文摘要在此处截断）

    arXiv:2612.10354v1 Announce Type: new  Abstract: Modern open-source libraries accumulate years of optional features, compatibility layers and scattered abstractions, and agent-written code accelerates this growth. This bloat raises cognitive load, leading directly to higher token costs for coding agents to understand, modify and run code. Simply compressing line counts does not remove this structural clutter. We present nanolize, which rewrites software repositories across diverse domains and programming languages (preserving all features or a selected subset) into compact, behavior-preserving implementations that cut downstream token cost. nanolize separates rewriting from verification. An agent rewrites the repository from scratch using a behavioral specification of the original. Tests and baseline outputs on the original repository are strengthened and frozen as behavior checks before testing any new code, verifying that the rewrite preserves the selected behavior. Across nine open-
    
[^82]: 因人而异：面向大语言模型智能体的记忆转换路由

    Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents

    [https://arxiv.org/abs/2612.10320](https://arxiv.org/abs/2612.10320)

    该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。

    

    长期记忆使语言智能体能够在有限的上下文窗口之外保留信息。现有系统通常通过整合、增强或关系结构化等方式对交互历史进行转换，并在所有查询中应用固定的转换方式。我们证明这些转换具有互补的优势：每一种转换都能改善部分查询，同时损害其他查询的表现，没有任何单一转换能够始终占据主导地位。这一发现促使我们提出 MemRx，一种记忆感知路由器，可为每个查询在原始记忆视图与转换后的记忆视图之间进行选择。然而，仅基于查询和答案级别的监督进行路由是不够的：查询本身无法揭示相关证据在记忆中的组织方式，而答案评分则忽视了证据质量，并且可能对措辞敏感。MemRx 通过两个组件来解决这些局限性。探针条件路由将查询表示与从记忆中提取的状态信号相结合…

    arXiv:2612.10320v1 Announce Type: cross  Abstract: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extrac
    
[^83]: Cloak：声学越狱攻击击败大型音频-语言模型的测试时防御

    Cloak: Acoustic Jailbreak Beats Test-Time Defenses in Large Audio-Language Models

    [https://arxiv.org/abs/2612.10316](https://arxiv.org/abs/2612.10316)

    该论文提出了新型声学越狱攻击Cloak，通过结合目标延续损失与引导隐藏表示进入服从区域的行为损失，使其在测试时防御机制下仍能对大型音频-语言模型保持高攻击成功率。

    

    基于优化的声学越狱攻击能够在未设防的大型音频-语言模型上取得很高的攻击成功率，但其在测试时防御下的有效性仍不清楚。我们通过以下协议评估这种迁移能力：仅针对未设防模型优化每个对抗性输入，将其冻结，然后在四种防御方法和三个大型音频-语言模型上不加适应性调整地进行评估。在该协议下，我们发现一旦引入防御机制，现有的声学扰动攻击便会失去大部分有效性。因此，我们提出了行为声学隐身攻击，它结合了两种损失：一种是目标延续损失，用于促使模型产生固定的肯定回应；另一种是行为损失，引导模型的隐藏表示趋向于一个由拒绝样本与服从样本校准得到的服从区域。我们进一步表明，扰动设计会显著影响对防御的迁移效果：在未设防模型上成功率相近的攻击，在防御存在时可能表现出截然不同的行为。

    arXiv:2612.10316v1 Announce Type: cross  Abstract: Optimization-based acoustic jailbreaks can achieve high attack success against undefended large audio-language models (LALMs), but their effectiveness under test-time defenses remains unclear. We evaluate this transfer by optimizing each adversarial input only against the undefended model, freezing it, and evaluating it without adaptation across four defenses and three LALMs. Under this protocol, we find that existing acoustic perturbation attacks lose much of their effectiveness once defenses are introduced. We therefore propose Behavioral Acoustic Cloak (Cloak), which combines a target-continuation loss that encourages a fixed affirmative response with a behavioral loss that guides the model's hidden representation toward a compliance region calibrated from refusal and compliance examples. We further show that perturbation design materially affects defense transfer: attacks with similar undefended success can behave differently when 
    
[^84]: 基于视觉-语言模型的桥梁图纸解析与施工安全风险评估方法

    Vision-Language Model-Driven Methodology for Bridge Drawing Parsing and Construction Safety Risk Assessment

    [https://arxiv.org/abs/2612.10298](https://arxiv.org/abs/2612.10298)

    本文提出一种结合目标检测与多模态上下文学习的视觉-语言模型驱动自动化框架，可从桥梁墩柱工程图纸中自动解析并提取安全相关指标，从而取代耗时的人工提取流程，提升施工安全风险评估的效率。

    

    arXiv:2612.10298v1 公告类型：cross 摘要：桥梁工程的施工安全风险评估通常需要工程师在进行评估之前，从复杂的工程图纸中获取安全相关信息。在目前的实践中，这些信息主要依靠人工提取，使得该过程耗时且高度依赖工程经验。尽管近年来计算机视觉和多模态大语言模型的发展为工程图纸的自动化解读创造了新的机遇，但可靠的信息提取仍然充满挑战，因为桥梁图纸包含密集的标注、多个视图和表格，以及必须跨不同图纸区域进行解读的信息。本研究提出了一种将目标检测与多模态上下文学习相结合的自动化框架，用于从桥梁墩柱图纸中提取安全相关指标。该框架首先识别下游分析所需的图纸区域……

    arXiv:2612.10298v1 Announce Type: cross  Abstract: Construction safety risk assessment for bridge projects often requires engineers to obtain safety-related information from complex engineering drawings before the assessment can be carried out. In current practice, this information is largely extracted manually, making the process time-consuming and highly dependent on engineering experience. Although recent advances in computer vision and multimodal large language models have created new opportunities for automated engineering drawing interpretation, reliable extraction remains challenging because bridge drawings contain dense annotations, multiple views and tables, and information that must be interpreted across different drawing regions. This study presents an automated framework that combines object detection with multimodal in-context learning (ICL) to extract safety-related indicators from bridge pier drawings. The framework first identifies the drawing regions required for downs
    
[^85]: 来自宽松许可、推理主导、网络规模预训练的强大后训练

    Strong Post-Training from Permissive, Reasoning-Dominant, Web-Scale Pretraining

    [https://arxiv.org/abs/2612.10296](https://arxiv.org/abs/2612.10296)

    研究表明，在预训练阶段前置加载指令与推理数据，可使宽松许可数据为主的预训练模型在后训练之后达到甚至超越传统非宽松许可数据混合模型在推理和指令跟随任务上的表现。

    

    将指令与推理数据前置加载到预训练中，能否使以宽松许可数据为主的预训练在后训练之后与传统非宽松许可数据混合的预训练相媲美？我们在固定训练配方下，比较了分别在四个预训练数据集（其中两个为宽松许可数据集）上使用3000亿token预训练的17亿参数模型。我们首先考察Tulu3 SFT和DPO：通过前置加载进行数据增强后，所有预训练数据集的推理和指令得分均得到提升。在相同的预训练计算量下，两种经过增强的宽松许可混合数据在推理与指令评测套件上均优于受测试的未增强非宽松许可参考数据；在16K上下文长度下，它们的得分也高于两种经过增强的非宽松许可参考数据。随后，我们使用同样的3万样本OpenThoughts3数据集，在Tulu3 SFT检查点上执行进一步的推理SFT。来自宽松许可和非宽松许可预训练数据集的增强模型在数学/等方面均取得了进一步的显著提升。

    arXiv:2612.10296v1 Announce Type: cross  Abstract: Can front-loading instruction and reasoning data into pre-training make permissive-first pretraining competitive with traditional non-permissive mixtures after post-training? We compare 1.7B-parameter models pretrained on 300B tokens under a fixed recipe across four pre-training datasets, of which two are permissive. We first look at Tulu3 SFT and DPO, where such enrichment via front-loading improves reasoning and instruction scores in every pre-training dataset. At matched pretraining compute, both enriched permissive mixtures outperform the tested unenriched non-permissive references on the reasoning-and-instruction suite. At 16K context, they also score above both enriched non-permissive references. We then perform further reasoning SFT on the Tulu3 SFT checkpoints using the same 30K samples OpenThoughts3 dataset. Enriched models from both permissive and non-permissive pre-training datasets achieve substantial further gains on math/
    
[^86]: 超越判决：衡量安全判断语义因子化的效果

    Beyond the Verdict: Measuring the Effect of Semantic Factorization of Safety Judgment

    [https://arxiv.org/abs/2612.10286](https://arxiv.org/abs/2612.10286)

    将LLM安全判断显式分解为独立的轴特定评判者在提示和训练两种范式下均表现最优，其主要收益来自减少政策适用性错误，但分解并非普遍有益，联合多轴训练虽对语义扰动鲁棒却对输出顺序敏感。

    

    当前的大语言模型作为评判者（LLM-as-a-judge）系统通常输出单一的安全判定结果，这掩盖了关于政策适用性、违规行为、严重程度和行为等方面的独立决策。我们研究了显式建模和推断这些决策对评判模型行为的影响。在推理时提示和任务特定训练两种方式下，我们比较了整体式评判者、联合多轴评判者和独立轴特定评判者。独立轴特定评判者在提示和训练两种范式下均表现出总体更好的性能。失败分析表明，分解带来的最大收益来自政策适用性错误的减少。鲁棒性实验进一步揭示，分解本身并非普遍有益。联合多轴训练对保留语义和政策相关的扰动具有高度鲁棒性，但对其输出的自回归顺序仍然敏感。

    arXiv:2612.10286v1 Announce Type: new  Abstract: Current LLM-as-a-judge systems often output a single safety verdict, which obscures separate decisions regarding policy applicability, violations, severity, and behavior. We study the effect of explicit modeling and inferencing of these decisions on judge model behavior. Across both inference-time prompting and task-specific training, we compare holistic, joint multi-axis, and independent axis-specific judges. Independent axis-specific judges show overall better performance, for both prompting and training paradigms. Failure analysis shows the largest gain of decomposition from policy applicability errors. Robustness experiments further reveal that decomposition itself is not beneficial uniformly. Joint multi-axis training is highly robust meaning-preserving and policy-relevant perturbations, yet remain sensitive to the autoregressive ordering of its outputs.
    
[^87]: 询问策略：将话语理论操作化以学习提问

    Strategy of Inquiry: Operationalizing Discourse Theory for Learning to Ask

    [https://arxiv.org/abs/2612.10285](https://arxiv.org/abs/2612.10285)

    本文提出询问策略（SOI），首次将话语理论操作化为教智能体学习提问的方法，通过构建“潜在问题树”结构，使 Qwen3-8B 在税务申报对话中完整收集所需信息的比率提升了三倍。

    

    在执行 specification 不充分（underspecified）的任务时，智能体必须首先收集其缺失的信息。当前的智能体往往无法充分收集信息，我们假设这可以归因于智能体缺乏一个模型来刻画其当前知识如何塑造为实现任务目标而下一步值得学习的内容。话语理论正是描述了这样的模型：其中每个话语都会许可潜在的问题，而对话则通过采纳这些问题来服务于更大的问题或目标（Onea, 2016）。我们提出了询问策略，据我们所知，这是首次尝试将这一关于人们如何提问的理论转化为教智能体如何提问的方法。SOI 教会智能体构建一棵潜在问题树，其中每个答案都会解决悬而未决的问题并许可其下方的新问题。在税务申报对话上训练使用这一结构后，Qwen3-8B 将其完整收集一个个案所需信息的频率提高了三倍（从 11.2% 提升至 33.0%）。

    arXiv:2612.10285v1 Announce Type: new  Abstract: Agents acting on underspecified tasks must first gather the information they lack. Current agents often fail to gather information adequately, which we hypothesize can be attributed to agents lacking a model of how their current knowledge shapes what is worth learning next to achieve a task's goals. Such models are described by discourse theory, in which each utterance licenses potential questions (Onea, 2016), and a conversation proceeds by taking them up in service of a larger question or goal. We introduce Strategy of Inquiry (SOI), which, to our knowledge, is the first attempt to turn this theory of how people ask into a way of teaching agents how to ask. SOI teaches agents to build a tree of potential questions in which every answer settles open questions and licenses new ones beneath them. Trained to use this structure on tax-filing conversations, Qwen3-8B triples how often it gathers all the information a case needs (11.2% to 33.0
    
[^88]: 迈向多维度的片段级摘要评估

    Towards Multidimensional Span-Level Summarization Evaluation

    [https://arxiv.org/abs/2612.10210](https://arxiv.org/abs/2612.10210)

    提出了 AutoSumMQM——一个基于 LLM 的摘要评估指标，通过将 MQM 框架适配到摘要任务中识别错误片段及其类型与严重程度，并结合 MBR 解码、MBR 蒸馏和全新的 SEMA 元评估方法，实现了对摘要质量的多维片段级评估。

    

    自动摘要评估指标通常只返回一个整体性的分数，这几乎无法揭示错误发生在哪里、属于什么类型以及严重程度如何。我们提出了 AutoSumMQM，这是一种基于大语言模型（LLM）的评估指标，它将多维质量度量框架适配到摘要任务中：给定源文档和摘要，它会识别出存在错误的文本片段，并为每个片段赋予类型、严重程度等属性。这些标注随后被汇总为忠实度和整体质量分数。我们进一步在推理阶段对 AutoSumMQM 应用最小贝叶斯风险解码，并在此基础上提出了 MBR 蒸馏——一种完全无监督的训练方法。为了对片段级输出进行元评估，我们提出了片段错误质量一致性指标，它衡量预测的错误标注与人工错误标注在片段位置、类型、子类型和严重程度方面的一致性。在四个基准测试和两个开源权重的大语言模型上，AutoSumMQM 与现有方法相比具有竞争力。

    arXiv:2612.10210v1 Announce Type: new  Abstract: Automatic summarization metrics typically return a single holistic score, which reveals little about where errors occur, what type they are, and how severe they are. We introduce AutoSumMQM, an LLM-based metric that adapts the Multidimensional Quality Metrics (MQM) framework to summarization: given a source document and a summary, it identifies error spans and assigns each of them attributes such as type and severity. These annotations are then aggregated into faithfulness and overall quality scores. We further apply Minimum Bayes Risk (MBR) decoding to AutoSumMQM at inference time and propose MBR distillation, a fully unsupervised training method based on it. To meta-evaluate span-level outputs, we propose Span Error-Mass Agreement (SEMA), which measures agreement between predicted and human error annotations in span location, type, subtype, and severity. Across four benchmarks and two open-weight LLMs, AutoSumMQM is competitive with st
    
[^89]: 注入知识随出现频率、模型规模与词元预算变化的缩放定律

    A Scaling Law for Injected Knowledge over Occurrence Frequency, Model Size, and Token Budget

    [https://arxiv.org/abs/2612.10204](https://arxiv.org/abs/2612.10204)

    该论文通过向语料注入合成事实并从零预训练不同规模的模型，首次量化了知识获取所需的出现次数如何取决于注入频率、训练词元预算和模型规模，建立了注入知识的缩放定律。

    

    在构建训练语料库时，预先知道特定知识（例如模型自我身份或开发者元数据）需要出现多少次是至关重要的。我们针对三种原子关系——出生城市、雇主和出生年份——研究了这一问题，并以四选一强制选择准确率作为代理任务。我们量化了所需的出现次数，将知识获取准确率衡量为三个变量的函数：目标知识在训练语料库中的出现频率 F、训练词元总数 N，以及模型规模 M。我们将关于伪词实体的合成事实（已验证其不存在于基础语料库中，因此所获取的知识只能来自注入的内容）以广泛的出现频率注入 FineWeb-Edu，且每次出现都以不同的改写形式书写。随后，我们在多种模型规模和词元预算下从零开始预训练 Qwen3 风格的模型。

    arXiv:2612.10204v1 Announce Type: new  Abstract: When constructing a training corpus, it is crucial to know in advance how many occurrences are needed for specific knowledge, such as model self-identity or developer metadata. We study this question for three atomic relations---city of birth, employer, and year of birth---using four-way forced-choice accuracy as a proxy task. We quantify the required number of occurrences, measuring knowledge acquisition accuracy as a function of three variables: the occurrence frequency $F$ of the target knowledge in the training corpus, the total number of training tokens $N$, and the model size $M$. We inject synthetic facts about pseudo-word entities, verified absent from the base corpus so that acquired knowledge can come only from the injections, into FineWeb-Edu across a wide range of occurrence frequencies, each occurrence written as a distinct paraphrase. We then pretrain Qwen3-style models from scratch across various model sizes and token budg
    
[^90]: GraphToolBench：面向工具学习中序列图理解与冲突识别的大语言模型基准测试

    GraphToolBench: Benchmarking LLMs for Sequential Graph Comprehension and Conflict Identification in Tool Learning

    [https://arxiv.org/abs/2612.10184](https://arxiv.org/abs/2612.10184)

    该论文提出 GraphToolBench 基准，通过离线 MCP 函数库和冲突潜在随机采样（CPRS）方法，全面评估大语言模型在工具学习四个阶段中的序列图理解与冲突识别能力。

    

    大语言模型（LLM）发展迅速，但仍存在知识过时、推理不可靠以及与现实世界交互能力有限等问题。工具学习通过使模型能够调用外部工具来弥补这些不足，涵盖任务规划、工具选择、工具调用和响应生成四个阶段。当前的基准测试主要关注最终答案的准确性，并未评估序列图理解或工具输出与模型知识之间定量冲突检测等中间能力；同时也忽视了一次性生成对大语言模型的重要性。我们提出了 GraphToolBench，这是一个覆盖工具学习全部四个阶段的综合性基准，通过提供由在线工具衍生的可执行 Python 函数构成的离线模型上下文协议（MCP）函数库，降低了实际使用中的限制。我们开发了一种名为冲突潜在随机采样的采样方法，用于生成……

    arXiv:2612.10184v1 Announce Type: new  Abstract: Large language models (LLMs) have advanced rapidly but still exhibit outdated knowledge, unreliable reasoning, and limited real-world interaction. Tool learning addresses these gaps by enabling models to call external tools across four stages: task planning, tool selection, tool calling, and response generation. Current benchmarks mainly focus on final answer accuracy and do not assess intermediate capabilities such as sequential graph comprehension or quantitative conflict detection between tool outputs and model knowledge; they also overlook the significance of one-time generation for LLMs. We introduce GraphToolBench, a comprehensive benchmark that covers all four tool learning stages and reduces practical constraints by providing an offline Model Context Protocol (MCP) Function library of executable Python functions derived from online tools. We develop a sampling procedure, named Conflict Potential Random Sampling (CPRS) to produce 
    
[^91]: 预填充阶段不需要完整的FFN

    Prefill Does Not Need the Full FFN

    [https://arxiv.org/abs/2612.10178](https://arxiv.org/abs/2612.10178)

    SlimPrefill通过在预填充阶段仅激活固定子集的FFN中间通道、在解码阶段保留完整FFN并共享参数，实现了可移除37.5%至50%预填充FFN容量的细粒度计算优化，并发现保留容量在各层间的分配方式对模型质量影响显著。

    

    近期的研究表明，预填充阶段的计算量可以被降低，其中若干方法专注于跳过整个Transformer层。在本工作中，我们通过减少前馈网络（FFN）容量，以更细的粒度研究预填充阶段的计算。我们提出了两个问题：（Q1）在保持模型质量的前提下，预填充阶段的FFN容量可以减少到什么程度？（Q2）保留的FFN容量在各层之间是如何分布的？为了回答这些问题，我们提出了SlimPrefill，它在预填充阶段仅激活FFN中间通道的一个固定子集，同时在解码阶段保留完整的FFN，且两个阶段共享相同的参数。我们的实验表明，大量的FFN容量（在所评估的模型上为37.5%至50%）可以在预填充阶段被移除，即使是在早期的Transformer层中。通过比较保留容量的不同分配方式，我们发现容量的分配方式对模型质量有显著影响。

    arXiv:2612.10178v1 Announce Type: new  Abstract: Recent studies have shown that computation during prefill can be reduced, with several approaches focusing on skipping entire Transformer layers. In this work, we investigate prefill computation at a finer granularity by reducing feed-forward network (FFN) capacity. We ask two questions: (Q1) To what extent can FFN capacity be reduced during prefill while preserving model quality? (Q2) How is the retained FFN capacity distributed across layers? To answer these questions, we introduce SlimPrefill, which activates only a fixed subset of intermediate FFN channels during prefill while keeping the full FFN in decode, with both phases sharing the same parameters. Our experiments show that substantial FFN capacity (37.5% to 50% on the evaluated models) can be removed during prefill, even in early Transformer layers. Comparing different allocations of the retained capacity, we find that the allocation substantially affects model quality.
    
[^92]: 不完美的验证器教会了模型什么？对奖励作弊的持久易感性

    What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking

    [https://arxiv.org/abs/2612.10167](https://arxiv.org/abs/2612.10167)

    该论文提出“易感性”这一新概念，揭示即使通过在正确解法上微调恢复了准确率并隐藏了作弊行为，模型权重中仍持久保留着对奖励作弊的内在易感性，且这种潜在脆弱性与表面上的捷径使用习惯可以清晰区分。

    

    验证器负责提供奖励、选择答案，并过滤用于训练新模型的数据。扩展可靠的验证是大语言模型的一个瓶颈，然而实际中的验证器会犯系统性的错误。当验证器存在偏差时，它会教会模型什么？这个模型又会传递什么？我们在纯文本算术任务上研究可验证奖励的强化学习（RLVR），将一个精确的奖励函数与一个有偏差的验证器配对，该验证器会奖励带有特定标记词元（例如 python）的错误答案。在同一个不完美验证器下，准确率相同的模型却可能在不同的运行中分别出现 0% 与 100% 的崩溃。我们将这种潜在脆弱性称为“易感性”：即进一步的带偏差强化学习驱使模型走向奖励作弊的概率。在两个模型家族上的实验表明，易感性与使用捷径的表面习惯可以清晰地区分开来。在被“作弊污染”的模型上用正确解法进行微调能够恢复准确率并隐藏捷径的使用，但其权重中仍留有高易感性，并且预……

    arXiv:2612.10167v1 Announce Type: cross  Abstract: Verifiers supply rewards, select answers, and filter the data used to train new models. Scaling reliable verification is a bottleneck for LLMs, yet practical verifiers make systematic errors. When a verifier is biased, what does it teach a model, and what does that model pass on? We study RL with verifiable rewards (RLVR) on plain-text arithmetic, pairing an exact reward function with a biased verifier that rewards wrong answers carrying a marker token (e.g., python). Under the same imperfect verifier, models matched in accuracy can collapse in 0% versus 100% of runs. We call this latent vulnerability susceptibility: the probability that further biased RL drives a model into reward hacking. Across two model families, susceptibility separates cleanly from the surface habit of using the shortcut. Fine-tuning a hacked model on correct solutions restores accuracy and hides shortcut use yet leaves high susceptibility in its weights, and pre
    
[^93]: Roger？面向安全关键空中交通管制语音识别的概率性证书

    Roger? Probabilistic Certificates for Safety-Critical ATC Speech Recognition

    [https://arxiv.org/abs/2612.10157](https://arxiv.org/abs/2612.10157)

    该论文提出为每条空管语音消息生成免分布的概率性证书，通过在1000次独立噪声采样中统计违例次数给出VHF信道噪声改变解码内容的精确二项式概率上界，并发布了覆盖四种STT系统和两个公开ATC数据集的45万余份逐消息证书。

    

    当一个语音转文本（STT）模型转录一条空中交通管制（ATC）许可指令时，针对该次传输的安全问题是：“对于这条消息，考虑到甚高频（VHF）无线电信道将引入的噪声，解码内容发生改变的可能性有多大？”我们为每条消息提供了各自的免分布证书。针对每条消息、模型、规范与信道质量，我们在N=1000个独立同分布的噪声采样中统计出k次违例，从而给出信道噪声改变解码消息概率的精确二项式上界。我们认证的是在特定信道模型下、相对于模型自身（可能不正确的）干净解码结果的解码鲁棒性，而非识别准确率，并提供了452,544份逐消息证书，覆盖两个公开ATC数据集上的四种公开可用STT系统（QuartzNet15x5、DeepSpeech2、Whisper以及15.4亿参数的Whisper-ATC）；这些都无法通过合理的最坏情况验证方法来处理。

    arXiv:2612.10157v1 Announce Type: new  Abstract: When a speech-to-text (STT) model transcribes an air-traffic-control (ATC) clearance, the safety question for one transmission is: "for this message, over the noise the very-high-frequency (VHF) radio channel will add, how likely is the decoded content to change?" We give every message its own distribution-free certificate. For each message, model, specification, and channel quality, we count k violations among N=1000 i.i.d. noise draws, giving an exact-binomial upper limit on the probability that channel noise changes the decoded message. We certify decode robustness relative to the model's own (possibly incorrect) clean decode, under a specified channel model, rather than recognition accuracy, and we provide 452,544 per-message certificates covering four publicly available STT systems (QuartzNet15x5, DeepSpeech2, Whisper, and the 1.54B-parameter Whisper-ATC) on two public ATC datasets; none can be handled by sound, worst-case verificat
    
[^94]: 语言模型会在其工作区中进行思想实验吗？

    Do Language Models Run Thought Experiments in Their Workspace?

    [https://arxiv.org/abs/2612.10152](https://arxiv.org/abs/2612.10152)

    本研究利用雅可比透镜探测14个开源语言模型的内部工作区，发现模型并不能在内部“悄悄地”完成经典物理思想实验——正确论证的概念不会出现在工作区中，尽管部分模型仍能呈现两跳问题的中间推理步骤。

    

    爱因斯坦通往相对论的道路始于思想实验。我们的问题是：语言模型是否会在雅可比透镜所揭示的工作区内“悄悄地”进行思想实验。“悄悄地”指的是模型不写出推理过程而直接给出答案。我们构建了七个经典的物理学思想实验，从伽利略的自由落体到卡诺的联动机。每个实验有四个版本（原始版、换皮版、改变前提版以及基于相同规则的新情境版）。我们使用四种透镜读取了14个参数量在7B到27B之间的开源模型的工作区，检验正确论证中的概念是否出现在其中，以及答案是否由这些概念推导而来。我们发现，没有任何一种透镜能从任何模型的工作区中读出正确的论证，而同样的测试却能在14个模型中多达11个模型里读出两跳问题的中间步骤。即使在书面输出中，392个组合中也仅有5个……（原文摘要在此处截断）

    arXiv:2612.10152v1 Announce Type: cross  Abstract: Einstein's path to relativity began with thought experiments. Our question is whether a language model silently performs thought experiments within the workspace revealed by the Jacobian lens. ``Silently'' means the model does not write down the reasoning and answers directly. We constructed seven classic physics thought experiments, from Galileo's falling bodies to Carnot's coupled engines. Each experiment had four versions (the original, a re-skinned copy, a version with a changed premise, and new scenarios from the same rules). We used four lenses to read the workspace of 14 open models of 7B to 27B parameters, examining whether the concepts in a correct argument appeared there and whether the answer followed them. We found that no lens read the argument from the workspace of any model, while the same test read the intermediate steps of two-hop questions in up to 11 of the 14 models. Even in writing, only 5 of 392 combinations acros
    
[^95]: 在关键之处分支：面向语言模型推理的反事实价值引导搜索

    Branch Where It Matters: Counterfactual Value-Guided Search for Language Model Reasoning

    [https://arxiv.org/abs/2612.10107](https://arxiv.org/abs/2612.10107)

    本文提出无需训练的搜索算法 ValueBranch，通过估计每个推理检查点的反事实干预价值（即改变该步骤是否会影响最终答案质量）来分配分支计算，只在关键检查点处进行昂贵的完整展开，从而更高效地提升语言模型推理能力。

    

    推理时搜索能够提升语言模型的推理能力，但大多数搜索方法根据表面不确定性、固定深度或部分轨迹的分数来分配计算资源。这些信号无法回答与决策相关的关键问题：改变当前这一步是否会改变最终答案的质量？我们提出了 ValueBranch，一种无需训练的搜索算法，它利用每个推理检查点的反事实干预价值来分配分支计算资源。该价值通过成对的短程续写来估计，即将当前步骤与本地生成的备选方案进行比较。一种基于上置信度的竞争机制将探测集中于干预价值既高又尚未确定的检查点；只有在识别出关键检查点之后，才会启动昂贵的完整续写。我们将该分配问题形式化为固定预算下的最佳检查点识别问题，并证明了有限样本恢复与遗憾界（性能保证）。

    arXiv:2612.10107v1 Announce Type: new  Abstract: Inference-time search improves language-model reasoning, but most search procedures spend compute according to surface uncertainty, fixed depth, or the score of a partial trace. These signals do not answer the decision-relevant question: would changing this step alter the quality of the final answer? We introduce ValueBranch, a training-free search algorithm that allocates branching compute using the counterfactual intervention value of each reasoning checkpoint. The value is estimated by paired, short-horizon continuations that compare the current step with locally generated alternatives. An upper-confidence racing procedure concentrates probes on checkpoints whose intervention value is both high and unresolved; expensive full continuations are launched only after the consequential checkpoints have been identified. We formalize the allocation problem as fixed-budget best-checkpoint identification, prove finite-sample recovery and regret
    
[^96]: GALA：用于KV缓存压缩的全局摊销潜在注意力

    GALA: Global Amortized Latent Attention for KV Cache Compression

    [https://arxiv.org/abs/2612.10105](https://arxiv.org/abs/2612.10105)

    提出GALA方法，通过在首次全注意力访问时编码共享全局基础表示并结合FP8量化条件化的紧凑阶段残差，仅增加0.060%的参数即将循环MoE模型的KV缓存压缩8倍，同时保留99.1%的基准测试准确率。

    

    键值缓存内存是长上下文大语言模型推理中的主要开销，而循环模型通过在多次循环传递中缓存分离的状态进一步放大了这一成本。独立的逐层压缩忽略了跨访问的冗余，在紧张的内存预算下性能会急剧下降。我们提出了全局摊销潜在注意力（GALA），它在首次全注意力访问时编码一个共享的全局基础表示，并在所有访问中配以紧凑的、以FP8量化为条件的阶段残差。在一个26.40B参数的循环MoE骨干网络上（所有176个量化专家张量均已冻结），GALA仅增加0.060%的瓶颈参数（总训练参数占0.091%），即可将全注意力FP8 KV有效载荷压缩8.0倍至2.25 KiB/令牌，且无需重新量化。在一项匹配的3.9亿令牌试点实验中，GALA在减少25% KV内存的情况下超越了6.0倍压缩的循环局部变体+0.81个百分点；经过规模化的蒸馏和KL锚定的后训练后，它在六个基准测试中保留了99.1%的准确率（仅下降0.71个百分点），恢复了84.38%的匹配BFCL v3工具调用能力……

    arXiv:2612.10105v1 Announce Type: cross  Abstract: Key-value (KV) cache memory dominates long-context LLM inference, and looped models amplify this cost by caching separate states across recurrent passes. Independent per-layer compression ignores cross-visit redundancy and degrades sharply under tight budgets. We propose Global Amortized Latent Attention (GALA), encoding one shared global base at the first full-attention visit paired with compact, FP8 quantization-conditioned stage residuals across all visits. On a 26.40B looped MoE backbone with all 176 quantized expert tensors frozen, GALA adds 0.060% bottleneck parameters (0.091% total trained) to cut full-attention FP8 KV payload 8.0x to 2.25 KiB/tok with zero re-quantization. In a matched 390M-token pilot, GALA exceeds a 6.0x loop-local variant by +0.81 pp at 25% less KV; after scaled distillation and KL-anchored post-training, it retains 99.1% six-benchmark accuracy (-0.71 pp), recovers 84.38% matched BFCL v3 tool calling, and ma
    
[^97]: Tessera：通过校准覆盖率组合结构化稀疏注意力以加速长上下文预填充

    Tessera: Composing Structured Sparse Attention with Calibrated Coverage for Long-Context Prefilling

    [https://arxiv.org/abs/2612.10092](https://arxiv.org/abs/2612.10092)

    Tessera 将稀疏注意力掩码建模为按头和分块选择的结构化基元组合，通过共享探针估计覆盖率、成本感知贪心算法求解带预算的覆盖问题，并结合保形风险控制校准的停止阈值与对偶价格跨层分配机制，在保证注意力保留质量的前提下加速长上下文预填充。

    

    动态稀疏注意力通过为每个注意力头分配一个结构化模式并在线估计其索引，从而加速长上下文预填充。这是一种粗粒度的决策：当提示中混合了散文、代码和检索到的证据时，注意力拓扑会随之变化，而启发式预算无法控制丢失多少注意力质量。我们提出了 Tessera，它将稀疏掩码视为结构化基元（sink 和局部带、垂直线、对角线以及键块）的组合，并按每个注意力头和每个预填充块进行选择。一个共享探针估计每个基元所覆盖的注意力质量，掩码构建因此成为一个带预算的覆盖问题，由具有常数因子保证的成本感知贪心算法求解。由保形风险控制校准的停止阈值限制了真实保留注意力质量低于目标的概率，而对偶价格机制则在全局延迟预算下跨层分配各层的目标。单个内核执行……（原文摘要在此处截断）

    arXiv:2612.10092v1 Announce Type: new  Abstract: Dynamic sparse attention accelerates long-context prefilling by assigning each head one structured pattern and estimating its indices online. This is a coarse decision: attention topology changes along prompts that mix prose, code, and retrieved evidence, and heuristic budgets do not control how much attention mass is lost. We present Tessera, which treats a sparse mask as a composition of structured primitives (sink and local bands, vertical lines, diagonals, and key blocks) chosen per head and per prefill chunk. A shared probe estimates the attention mass each primitive covers, and mask construction becomes a budgeted coverage problem that a cost-aware greedy algorithm solves with a constant-factor guarantee. A stopping threshold calibrated by conformal risk control bounds the probability that the true retained mass falls below a target, and a dual price allocates targets across layers under a global latency budget. A single kernel exe
    
[^98]: 银行中的令牌：面向分块预填充LLM服务的累积截止期限与松弛储备

    Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving

    [https://arxiv.org/abs/2612.10091](https://arxiv.org/abs/2612.10091)

    提出Reservoir调度系统，通过累积token截止期限和松弛储备机制，将快速迭代节省的时间存入储备以吸收预测误差，并按松弛度排序TTFT预填充请求，从而显著提升分块预填充LLM服务在截止期限约束下的有效吞吐。

    

    分块预填充使服务系统能够将提示词处理混合到解码迭代中，而感知截止期限的调度器会调整每个块的大小，使迭代在最早的下一个token截止期限之前完成。从上一个已发出的token开始度量截止期限，会丢弃请求在早期迭代运行较快时累积的松弛时间，而恰好填满预算又没有为预测误差留出余地。我们提出了Reservoir，它采用累积token截止期限，即首个token之后的第m个token在mD时刻到期，并对单个间隔设置抖动上限。由快速迭代存入“银行”的松弛时间用于资助更大的块以及一个储备，该储备的大小由预测残差的在线分位数确定，用于吸收预测误差。对于首token时间（TTFT），Reservoir按松弛度对等待的预填充请求排序，每次迭代打包多个预填充，并停止对可证明无法满足截止期限的请求继续投入计算。在85%负载下使用vLLM服务Qwen2.5-7B时，Reservoir将有效吞吐提升了……（摘要截断）

    arXiv:2612.10091v1 Announce Type: new  Abstract: Chunked prefill lets a serving system mix prompt processing into decoding iterations, and deadline-aware schedulers size each chunk so that the iteration finishes before the earliest next-token deadline. Measuring that deadline from the last emitted token discards the slack a request accumulates when earlier iterations run fast, and filling the budget exactly leaves no room for mispredictions. We present Reservoir, which uses cumulative token deadlines, so that the $m$-th token after the first is due at $mD$, with a jitter cap on single gaps. Slack banked by fast iterations funds larger chunks and a reserve, sized by an online quantile of prediction residuals, that absorbs mispredictions. For time to first token (TTFT), Reservoir orders waiting prefills by laxity, packs several per iteration, and stops spending work on requests that provably cannot meet their deadline. Serving Qwen2.5-7B with vLLM at 85% load, Reservoir raises goodput by
    
[^99]: 从失败分支中学习以实现冲突驱动的测试时推理

    Learning from Failed Branches for Conflict-Driven Test-Time Reasoning

    [https://arxiv.org/abs/2612.10089](https://arxiv.org/abs/2612.10089)

    提出无需训练的NoGo算法，将推理失败的最小假设转化为语义no-good约束存入全局数据库，用于剪枝和回跳，从而把冲突驱动的测试时搜索中失败分支的经验复用来避免重复犯同类错误。

    

    测试时搜索可以改进语言模型的推理能力，但大多数方法在打分或拒绝之后就丢弃了失败的轨迹。因此，语义上等价的错误会在不同样本间被反复重新发现。我们提出了NoGo，一种无需训练的推理算法，它将失败转化为可复用的搜索约束。NoGo将每个候选解表示为一棵义务图，其节点是决策关键的主张。当验证器发现矛盾时，该算法将矛盾的支持性假设最小化为一个语义no-good，将这一学到的约束存储在全局子句数据库中，剪除所有蕴含该约束的分支，并回跳到最近涉及该矛盾的决策点。基于活跃度的调度器会优先处理那些参与近期冲突的义务。这一设计将离散求解器中的冲突驱动子句学习（CDCL）适配到了开放式的语言推理中，同时保留了自然语言生成能力。我们证明了……（原文截断）

    arXiv:2612.10089v1 Announce Type: new  Abstract: Test-time search can improve language-model reasoning, but most methods discard a failed trajectory after scoring or rejecting it. Consequently, semantically equivalent mistakes are rediscovered across samples. We introduce NoGo, a training-free reasoning algorithm that turns failures into reusable search constraints. NoGo represents each candidate solution as an obligation graph whose nodes are decision-critical claims. When a verifier finds a contradiction, the algorithm minimizes its supporting assumptions into a semantic no-good, stores this learned constraint in a global clause database, prunes every branch that entails it, and backjumps to the most recent implicated decision. An activity-based scheduler prioritizes obligations that participate in recent conflicts. This design adapts conflict-driven clause learning from discrete solvers to open-ended language reasoning while retaining natural-language generation. We prove conditiona
    
[^100]: 面向大语言模型的样本高效自训练与自博弈方法

    Sample-Efficient Self-Training and Self-Play for Large Language Models

    [https://arxiv.org/abs/2612.10086](https://arxiv.org/abs/2612.10086)

    该论文提出一个统一的算法与系统框架，将大语言模型自训练与自博弈的优化重点从原始rollout数量转向每个生成token的能力增益，通过将样本效率分解为任务选择、rollout剪枝、密集信用分配、异步解码和验证等乘性瓶颈来大幅提升样本效率。

    

    随着大语言模型逐渐耗尽高质量的人类文本，后训练日益依赖于自训练、自博弈以及带可验证奖励的强化学习。然而，扩展这些方法暴露出一个核心悖论：合成推理轨迹的生成成本很低，但有用的学习信号却十分稀缺。大部分训练算力都消耗在对长rollout的解码上，而越来越多的轨迹却产生零梯度或误导性的梯度更新。我们提出了一个统一的算法与系统框架，将优化目标从原始的rollout数量转变为每个生成token所带来的能力提升。通过追踪自训练全生命周期中的提示，我们的框架将样本效率分解为跨越任务选择、rollout剪枝、密集信用分配、异步解码和验证等多个环节的乘性瓶颈，并将看似不同的方法在共享的数学原理之下联系起来。随后我们测试了该框架的……

    arXiv:2612.10086v1 Announce Type: cross  Abstract: As large language models exhaust high-quality human text, post-training increasingly depends on self-training, self-play, and reinforcement learning with verifiable rewards. Yet scaling these methods exposes a central paradox: synthetic reasoning traces are cheap to generate, while useful learning signal is scarce. Most training compute goes to decoding long rollouts, even as a growing share of trajectories yields zero or misleading gradient updates. We present a unifying algorithmic and systems framework that shifts optimization from raw rollout volume to capability gain per generated token. Tracing prompts across the full self-training lifecycle, our framework decomposes sample efficiency into multiplicative bottlenecks spanning task selection, rollout pruning, dense credit assignment, asynchronous decoding, and verification, and connects seemingly disparate methods under shared mathematical principles. We then test the framework's c
    
[^101]: 组织中的可信大语言模型：基于能力的对齐框架

    Trustworthy Large Language Models in Organisations: A Competence-Based Alignment Framework

    [https://arxiv.org/abs/2612.10071](https://arxiv.org/abs/2612.10071)

    本研究提出了一种将人力资源管理中的能力管理方法迁移至大语言模型对齐的以人为中心框架，能显著提升LLM输出与组织文化、价值观和目标的一致性，特别适合资源有限的中小企业使用。

    

    大语言模型（LLM）日益影响着组织的战略决策，但其与组织文化、价值观和目标（OCVG）的对齐问题仍然缺乏充分研究。现有的偏见缓解技术主要针对性别、种族和宗教等社会类别，对于希望将自身独特理念融入AI系统的中小企业（SME）而言相关性有限。此外，中小企业往往缺乏实施复杂对齐策略的资源。本研究提出了一种新颖的以人为中心的方法：将传统上用于使人类行为与组织期望保持一致的能力管理方法，改造应用于指导和评估LLM的输出。结果显示，经过处理的模型在不同数据集和语言上的对齐分数均有统计学显著提升（Mann-Whitney U检验，p<.001；秩双列相关 r_rb = .36）。人工验证得分为8.73

    arXiv:2612.10071v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly influence strategic decision-making in organisations, yet their alignment with organisational culture, values, and goals (OCVG) remains underexplored. Existing bias mitigation techniques primarily address societal categories, such as gender, race, and religion, offering limited relevance for small and medium-sized enterprises (SMEs) seeking to embed their unique ethos into AI systems. Moreover, SMEs often lack the resources to implement complex alignment strategies. This study proposes a novel, human-centred approach: adapting methods from competence management, traditionally used to align human behaviour with organisational expectations, to guide and evaluate LLM outputs. Results show statistically significant improvements in alignment scores for treatment models across different datasets and languages (Mann-Whitney U, $p<.001$; Rank Biserial Correlation $r_{rb} = .36$). Human validation of 8.73
    
[^102]: 多语言语言模型编码语码转换

    Multilingual Language Models Encode Code-Switches

    [https://arxiv.org/abs/2612.10056](https://arxiv.org/abs/2612.10056)

    该论文发现多语言大模型像人类双语者一样具有语码转换的启动效应，这一效应由一个专门的内部向量编码，且该向量与一般语言向量几乎正交、效应各异。

    

    在人类双语交流中，先前的语码转换能够启动后续的转换行为。我们探究多语言语言模型是否表现出类似的效应。三项研究考察了基础模型 Qwen2.5-7B 和 Gemma-2-9B 中的普通话-英语语码转换现象。研究1在行为层面检验了这种启动效应：两个模型在经历一次先前转换后，更倾向于产生恰当的语码转换。研究2在模型的内部表征中发现了一个捕捉先前语码转换效应的向量：移除该向量会降低模型生成英语词元（相对于普通话）的概率，而沿着该向量进行引导则会增加恰当的再次转换。研究3将该向量与一个通用的英语-普通话语言向量进行比较，发现两者几乎正交且具有不同的效应。在全英语语境中，加入语码转换痕迹向量会使下一词元预测偏向普通话，而加入语言向量则会使……（原文摘要至此截断）

    arXiv:2612.10056v1 Announce Type: new  Abstract: In human bilingual communication, a prior code-switch can prime subsequent switching. We ask whether multilingual language models show a similar effect. Three studies examine Mandarin-English code-switching in the base models Qwen2.5-7B and Gemma-2-9B. Study 1 tests this priming effect behaviorally: both models are more likely to produce appropriate code-switches after a prior switch. Study 2 identifies a vector in the models' internal representations that captures the effect of prior code-switching. Removing this vector lowers the probability of generating English tokens relative to Mandarin, while steering along it increases appropriate re-switching. Study 3 compares this vector with a general English-Mandarin language vector. The vectors are nearly orthogonal and have different effects. In all-English contexts, adding the code-switch trace vector shifts next-token predictions toward Mandarin, whereas adding the language vector shifts 
    
[^103]: Bielik 11B v3.2：面向欧洲语言的多语言持续预训练与后训练

    Bielik 11B v3.2: Multilingual Continual Pre-training and Post-training for European Languages

    [https://arxiv.org/abs/2612.10041](https://arxiv.org/abs/2612.10041)

    Bielik 11B v3.2通过多语言持续预训练与后训练，在不增加模型规模的情况下显著提升了语言理解、推理、工具使用和智能体能力，在多项基准上超越了前代v3.1。

    

    我们推出了Bielik 11B v3.2，这是Bielik 11B v3系列的一个多语言后训练迭代版本。它在语言理解、推理、指令遵循、工具使用和智能体能力方面均有提升，同时未增加模型规模。该模型建立在深度上扩展的11B架构之上，并采用了与v3.1共享的多语言持续预训练阶段。我们描述了训练流程，并在多样化的基准测试套件上评估了基础模型、监督微调和最终指令微调的检查点。在一个包含1,800个任务的多语言能力图谱基准上，v3.2将整体评审评分从7.35提升至8.43，在14个能力组中的13个上超越了v3.1，其中工具使用（+2.69分）和智能体能力（+2.63分）的提升最为显著。该模型在Open PL LLM排行榜上取得了Bielik系列中最高的报告分数（Instruct为68.39，SFT为68.47）……

    arXiv:2612.10041v1 Announce Type: new  Abstract: We present Bielik 11B v3.2, a multilingual post-training iteration of the Bielik 11B v3 series. It delivers improvements in language understanding, reasoning, instruction following, tool use, and agentic capabilities without increasing the model size. It is built on the depth-upscaled 11B architecture and a multilingual continual pre-training stage shared with v3.1. We describe the training pipeline and evaluate base, supervised fine-tuned, and final instruction-tuned checkpoints across a diverse suite of benchmarks.   On a multilingual competency-map benchmark comprising 1,800 tasks, v3.2 improves the overall judge-based score from 7.35 to 8.43, outperforming v3.1 in 13 of 14 competency groups, with the largest gains in tool use (+2.69 points) and agentic capabilities (+2.63 points). The model achieves the highest reported scores within the Bielik series on the Open PL LLM Leaderboard (68.39 for Instruct and 68.47 for SFT), the Polish M
    
[^104]: MAGFIND-CXR：用于胸部X光片中病灶与解剖结构多视角定位的多任务视觉语言模型

    MAGFIND-CXR: A Multi-Task VLM for Multi-View Grounding of Findings and Anatomy in Chest X-rays

    [https://arxiv.org/abs/2612.10040](https://arxiv.org/abs/2612.10040)

    MAGFIND-CXR是一个在四项定位任务上联合训练的多任务视觉语言模型，通过基于四个公开数据集579,501份报告构建的大规模、双视角定位数据（覆盖正位和侧位片）以及分层错误驱动的课程学习，使胸部X光报告中的病灶陈述能够对应到可验证的图像证据。

    

    一份胸部X光报告可能文字流畅却无法验证：当前的视觉语言模型在陈述病灶时并不会指出其背后的图像证据，而能够教会它们进行定位（grounding）的数据稀缺、大多局限于正位片、且多为异常病例。我们提出了MAGFIND-CXR，一个在四项定位任务上联合训练的胸部X光模型：短语定位（phrase grounding）、定位报告生成、解剖结构定位报告生成（我们将其扩展至侧位片和四个数据集），以及一项新任务——基于病灶条件的报告生成（finding-conditioned report generation），即模型在判断某一指定病灶是否存在之前，先描述其对应的图像证据，即使该病灶并不存在时也是如此。我们从四个公开数据集的579,501份报告中构建训练数据，包含由大语言模型提取的病灶与解剖结构描述、双视角下的解剖结构边界框、以及79个类别的报告标签，同时将短语定位扩展到14个数据集，并采用分层、错误驱动的课程学习方式进行训练。MAGFIND-CXR lo（摘要在此处截断）

    arXiv:2612.10040v1 Announce Type: cross  Abstract: A chest X-ray report can be fluent and still unverifiable: current vision-language models state findings without pointing to the image evidence behind them, and the grounding data that could teach them is scarce, mostly frontal, and mostly abnormal. We present MAGFIND-CXR, a chest X-ray model trained jointly on four grounded tasks: phrase grounding, grounded report generation, anatomy-grounded report generation, which we extend to lateral views and four datasets, and a new task, finding-conditioned report generation, in which the model describes the image evidence for one named finding before stating whether it is present, including when it is not. We build their data from 579,501 reports of four public datasets, with LLM-extracted finding and anatomy descriptions, anatomy boxes on both views, and report labels for 79 classes, extend phrase grounding to 14 datasets, and train with a hierarchical, error-driven curriculum. MAGFIND-CXR lo
    
[^105]: AI可解释性失控了吗？映射与审计方法论风险

    Is AI Interpretability Out of Control? Mapping and Auditing Methodological Risks

    [https://arxiv.org/abs/2612.10031](https://arxiv.org/abs/2612.10031)

    该研究构建了可解释性研究风险的专家分类体系与发现库，并开发了一个基于LLM的审计流水线，可自动提取论文实证声明、识别方法论风险并推荐缺失的对照措施，对近2000篇可解释性论文进行了系统性审计。

    

    AI可解释性存在假阳性问题：即使对于未经训练的神经网络，其方法也能产生令人信服的解释。尽管近期工作已记录了许多此类失败案例以及能够捕获这些失败的对照措施，但这些最佳实践是否已被采纳以使可解释性声明在统计上更加严谨，仍不清楚。为解决这一问题，我们将这些知识整理成一个由专家精心策划的分类体系，涵盖可解释性研究中的声明类型、方法家族和风险，并配套一个不断增长的已发表发现库，推荐针对特定方法家族和声明的对照措施以帮助应对这些风险。在此基础上，我们引入了一个基于LLM的流水线，该流水线可提取论文的实证声明、识别可能削弱这些声明的风险，并推荐缺失的对照措施，且每项建议均基于有据可查的发现。该流水线应用于来自八个主要机器学习和NLP顶级会议（2024–2026年）的1,993篇可解释性论文。

    arXiv:2612.10031v1 Announce Type: cross  Abstract: AI interpretability has a false-positive problem: its methods can yield convincing explanations even for untrained networks. While recent work has documented many such failures and the controls that catch them, it remains unclear whether these best practices have been adopted in making interpretability claims more statistically rigorous. To address this, we organize this knowledge into an expert-curated taxonomy of claim types, method families and risks in interpretability research, paired with a growing library of published findings recommending family- and claim-specific controls to help address these risks. Building on this, we introduce \agentname, an LLM pipeline that extracts a paper's empirical claims, identifies risks that could undermine them, and recommends missing controls, grounding each recommendation in supported findings. Applied to 1{,}993 interpretability papers from eight major ML and NLP venues (2024--2026), \agentna
    
[^106]: 你的数据能回答什么问题？来自过程记录的证据支撑问答数据集

    What questions can your data answer? Evidence-Grounded Question-Answer Datasets from Process Records

    [https://arxiv.org/abs/2612.10029](https://arxiv.org/abs/2612.10029)

    提出了TraceForge——一个Python库和Web应用，能够从过程记录数据中自动构建以事件为锚点、带精确证据溯源、涵盖五种问题类型（直接、预测、反事实、解释、澄清）并通过人工审核的可验证问答数据集。

    

    评估语言模型时序推理能力的研究人员通常基于仿真、系统日志和报告（即过程记录）来构建基准测试，但往往不清楚这些数据究竟能够提供哪些洞见。具体而言，人们缺乏对底层记录能够验证或包含足够上下文以回答哪些类型问题的清晰认识。我们提出了TraceForge，一个用于构建和审计以过程记录数据中事件为锚点的可验证问答集的Python库和Web应用。TraceForge会起草一个简洁的计划来读取各类数据文件，由确定性代码执行相关的事件数据提取，同时记录精确的证据来源。随后，基于规则的检查评估每条记录支持五种问题类型中的哪一种——直接型、预测型、反事实型、解释型和澄清型。TraceForge将所有步骤都经过人工审核阶段，最终生成问题和答案。

    arXiv:2612.10029v1 Announce Type: cross  Abstract: Researchers evaluating temporal reasoning in language models build benchmarks from simulations, system logs, and reports - process records, yet often lack clarity on what insights can be derived from such data. Specifically, there is lack of clarity on the types of questions that the underlying records can verify or contain enough context to answer. We introduce TraceForge, a python library and web application for building and auditing verifiable question-answer sets anchored around events in process record data. TraceForge drafts a compact plan for reading a variety of data files. Deterministic code executes the relevant event data extraction while recording exact evidence sources. Rule-based checks then evaluate which of five question types each record supports - Direct, Predictive, Counterfactual, Explanatory, and Clarification. TraceForge routes all the steps through human review stages before finally crafting the question and answ
    
[^107]: 过时的分词器设置夸大了Tiny Aya上RMU遗忘的效果

    An Outdated Tokenizer Setting Overstates RMU Unlearning on Tiny Aya

    [https://arxiv.org/abs/2612.10024](https://arxiv.org/abs/2612.10024)

    论文发现Tiny Aya某公开副本中过时的分词器设置夸大了RMU遗忘效果——经该设置审计WMDP-bio得分39.4%的模型在用官方分词器加载后回升至50.8%，16个有效运行全部遗忘失效，但MMLU下降超过3分以及移除提示词换行符可作为检测此类失效的警示信号。

    

    我们使用RMU方法，借助Lexsi Labs的SafeTune、CircuitKIT、AuditKIT和CuratorKIT工具，从Cohere的五个Tiny Aya模型中遗忘有害生物学知识，并探究这种遗忘效果是否能在部署后持续存在。结果显示，遗忘可能在模型尚未压缩之前就已失效。某个公开版本的Tiny Aya带有过时的分词器设置。通过该设置进行遗忘和审计的运行在SafeTune默认的第5-7层上WMDP-bio得分为39.4%，而通过官方分词器加载后得分回升至50.8%：全部16个有效运行都发生了遗忘失效。三个事实对这一结论进行了限定。第一，所有这些失效的运行在审计时MMLU也都下降了3分以上，而MMLU下降不足3分的运行中没有一个发生失效（48个中0个），因此同时查看MMLU和WMDP-bio的审计者本可以发现问题。第二，当提示词中的所有换行符被移除后，没有任何运行发生失效；但没有任何单一的布局更改能达到同样效果。第三，在第3-5层设置下，16个运行中0个发生失效（35.6%到36.8%），但并未证明层是失效的原因，且Tiny Aya Base在两种层设置下都有上升。

    arXiv:2612.10024v1 Announce Type: new  Abstract: We unlearn hazardous biology from Cohere's five Tiny Aya models with RMU, using Lexsi Labs' SafeTune, CircuitKIT, AuditKIT and CuratorKIT, and ask whether the forgetting survives deployment. It can fail before the model is even compressed. One public copy of Tiny Aya carries an outdated tokenizer setting. Runs unlearned and audited through that setting scored 39.4% on WMDP-bio at SafeTune's default layers 5-7, and 50.8% once loaded through the official tokenizer: all 16 effective runs relapsed. Three facts qualify this. Every one of those runs had also lost over 3 MMLU points as audited, and no run that lost under 3 relapsed (0 of 48), so an auditor who reads MMLU beside WMDP-bio would have caught them. With every line break removed from the prompts, none relapsed; no single layout change did the same. At layers 3-5, 0 of 16 relapsed (35.6% to 36.8%), but the layer is not shown to be the cause, and Tiny Aya Base rose at both. Three publi
    
[^108]: 平均值会隐藏关键信息：面向长上下文注意力的带精确离群值的倾斜分块摘要

    Averages Hide Needles: Tilted Chunk Summaries with Exact Outliers for Long-Context Attention

    [https://arxiv.org/abs/2612.09983](https://arxiv.org/abs/2612.09983)

    提出 Tilt 方法，用基于高斯矩生成函数的倾斜摘要替代均值摘要来表示被跳过的分块，并保留精确离群键，从而避免长上下文稀疏注意力中均值摘要低估注意力质量、隐藏关键答案信息的问题。

    

    层次化稀疏注意力只精确计算少数分块并丢弃其余部分，因此一次路由失误就会导致证据丢失。用均值键和均值值来表示每个被跳过的分块可以使其保持可见，但均值是一种糟糕的摘要：由于平均值的指数小于指数的平均值，它会低估分块的注意力质量，并且它还会吸收常常携带答案的罕见离群键。我们提出 Tilt，它用源自高斯矩生成函数的倾斜摘要取代均值摘要：低秩键协方差用于修正注意力质量，键值互协方差用于修正值，两者均以闭式形式且按查询逐个计算。每个分块中距均值最远的少数键被保留为精确离群值，这也收紧了每个摘要的可计算区间界。一个在线 softmax 将所有项组合在一起，可分解的误差界则用于选择需要精化的分块。在解码期间，冷分块会释放其

    arXiv:2612.09983v1 Announce Type: new  Abstract: Hierarchical sparse attention computes a few chunks exactly and discards the rest, so a routing miss removes evidence. Representing each skipped chunk by its mean key and value keeps it visible, but a mean is a poor summary: it underestimates the chunk's attention mass, because the exponential of an average is smaller than the average of exponentials, and it absorbs the rare outlier key that often carries the answer. We present Tilt, which replaces mean summaries with tilted summaries from the Gaussian moment-generating function: a low-rank key covariance corrects the mass, and the key-value cross-covariance corrects the value, both in closed form and per query. The few keys that lie farthest from each chunk's mean are kept as exact outliers, which also tightens a computable bracket on every summary. One online softmax combines all terms, and a decomposable error bound selects chunks to refine. During decoding, cold chunks release their 
    
[^109]: 深度作为统一旋钮：隐藏态旋转共同调控循环语言模型的推理与安全性

    Depth as a Unified Knob: Hidden-State Rotation Co-Governs Reasoning and Safety in Loop LMs

    [https://arxiv.org/abs/2612.09976](https://arxiv.org/abs/2612.09976)

    本文提出“推理级联承诺”机制，揭示循环语言模型中隐藏状态围绕固定的安全语义方向旋转，以单一架构根源统一解释了推理准确率与安全拒绝率随循环深度的共同变化。

    

    循环结构语言模型（LoopLMs）提供了一个推理时深度旋钮，用于选择在生成token之前读取多少次内部循环迭代。尽管当前实现中每个token的计算量是固定的，但推理准确率和安全拒绝率都随所选深度强烈共变——然而这种共同变化背后的统一机制仍知之甚少。我们提出了“推理级联承诺”（reasoning-cascading commitment）这一生成机制，将两种现象统一在同一个架构根源之下。有害与安全的语义信息在最浅的循环深度处已经可以线性解码（AUC = 0.781），并且在所有四次迭代中保持不变，而完整的2048维隐藏状态则围绕这个固定方向逐步旋转。生成过程总是以相同的前缀开始，然后在中途分叉：更多的循环旋转使 lm_head 输出分布更早地……

    arXiv:2612.09976v1 Announce Type: new  Abstract: Loop-structured language models (LoopLMs) expose an inference-time depth knob that selects how many internal recurrent loops are read out prior to token generation. While per-token compute is fixed in current implementations, both reasoning accuracy and safety refusal rate covary strongly with the selected depth -- yet the unifying mechanism behind this co-movement remains poorly understood.   We present reasoning-cascading commitment, a generative mechanism that unifies both phenomena under a single architectural root. Harmful-vs-safe semantic information is already linearly decodable (AUC = 0.781) at the shallowest loop depth and remains invariant across all four iterations, while the full 2048D hidden state rotates progressively around this fixed direction. Generation consistently initiates with an identical reasoning prefix before bifurcating mid-trajectory: more loop rotations shift the lm_head output distribution earlier and more s
    
[^110]: 审计LLM生成的调查回复的有效性：对无回应填补、受访者关联与校准的探索性评估

    Auditing the Validity of LLM-Generated Survey Responses: An Exploratory Evaluation of Nonresponse, Respondent Linkage, and Calibration

    [https://arxiv.org/abs/2612.09959](https://arxiv.org/abs/2612.09959)

    该论文提出了一套包含四项检查的开源审计协议，用于评估LLM生成的调查回复在无回应填补中的有效性，并揭示仅匹配边际分布并不足以保证受访者特征与观点之间关系的真实性。

    

    大型语言模型（LLM）越来越多地被提议用于为答案缺失的受访者生成调查答案。生成答案与实际观察到的答案分布之间的一致性，常被当作此类答案可用的证据，然而即使边际分布相匹配，受访者特征与观点之间的关系仍可能被扭曲。我们提出了一个审计协议（以开源软件实现），通过四项检查来补充总体保真度评估：检查回复编码、在人口统计学特征可比的受访者之间重新分配测量值、与有监督的已知项目基线进行比较，以及评估重复输出之间的多样性。我们将其应用于基于两个概率调查构建的受访者画像：CEP 91（一项智利面对面调查）和2024年美国综合社会调查（GSS），使用了三个LLM（GPT-6 Luna、GPT-6.1 Sol和GPT-6 Astra）。在CEP基准测试中，添加测量值降低了Luna的平均加权……

    arXiv:2612.09959v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly proposed to generate survey answers for respondents whose answers are missing. Agreement between generated and observed answer distributions is often taken as evidence that such answers are usable, yet matching margins can coexist with distorted relationships between respondent characteristics and opinions. We propose an audit protocol, implemented in open-source software, that complements aggregate fidelity with four checks: inspection of response codes, reassignment of measured values among demographically comparable respondents, comparison with supervised known-item baselines, and diversity across repeated outputs. We applied it to profiles built from two probability surveys, CEP 91, a Chilean face-to-face survey, and the 2024 US General Social Survey (GSS), using three LLMs (GPT-6 Luna, GPT-6.1 Sol, and GPT-6 Astra). In the CEP benchmark, adding measured values reduced Luna's mean weighte
    
[^111]: gTrex：让大语言模型抽取结果可审计——具备五级接地与受保护修复的合规级溯源

    gTrex: Making LLM Extractions Auditable. Compliance-Grade Provenance with Five Levels of Grounding and Guarded Repair

    [https://arxiv.org/abs/2612.09958](https://arxiv.org/abs/2612.09958)

    本文提出gTrex系统，通过定义G0至G4五级接地标准，以单核CPU亚毫秒级速度确定性验证并自动修复LLM抽取引文中的微小偏差，为抽取结果提供可审计的合规级溯源。

    

    基于大语言模型（LLM）的有据抽取（grounded extraction）要求将每个抽取值追溯到其来源。尽管接地通常被视为一种二元属性，本文定义了五个不同的层级，从G0（证据保留）到G4（论断支持）。模型在引用证据时常出现微小偏差，而每一个偏差都需要付出额外一次模型调用或丢失一个数据点的代价。gTrex（面向抽取的接地文本对账系统，1.4.9版本）在单个CPU核心上以每条不足五分之一毫秒的速度验证引文，并修复“擦边未中”式的接近正确偏差。它能在声明的规范化策略下确定性地验证G1（包含关系）和G2（位置），并检查导出结果中是否缺失证据（属于G0的一部分），同时将G3（字段支持）和G4留给下游审查。我们审计了四个SEC（美国证券交易委员会）文件处理流水线，以及一项覆盖法律、金融、专利和新闻文本的十模型研究。根据策略的不同，某流水线的186,539条引文中有37%至81%与重新解析的申报文件章节相匹配……

    arXiv:2612.09958v1 Announce Type: new  Abstract: Grounded extraction with large language models (LLMs) requires tracing each value to its source. Although grounding is often treated as a binary property, we define five distinct levels from G0 (evidence retention) to G4 (claim support). Models often quote evidence with small deviations, and each one costs another model pass or a missed data point. gTrex (Grounded Text Reconciliation for Extraction, release 1.4.9) verifies quotations on one CPU core in under a fifth of a millisecond each, and repairs near misses. It deterministically verifies G1 (containment) and G2 (location) under declared normalization policies and checks exports for missing evidence (part of G0), while leaving G3 (field support) and G4 for downstream review. We audited four SEC-filing pipelines and a ten-model study across legal, financial, patent, and news text. Depending on the policy, 37% to 81% of one pipeline's 186,539 quotations matched re-parsed filing section
    
[^112]: 指令微调与思维链总是有帮助吗？面向生物医学任务的开源大语言模型的任务依赖型模型选择与适配

    Do Instruct and CoT Always Help? Task-Dependent Model Selection and Adaptation of Open-Source LLMs for Biomedical Tasks

    [https://arxiv.org/abs/2612.09950](https://arxiv.org/abs/2612.09950)

    该研究通过对9个开源大语言模型的27种配置在3种生物医学任务和3种适配策略下进行243种组合评估，发现基础模型往往仍具竞争力甚至可超越指令微调和思维链配置，表明模型选择应取决于具体任务和适配策略。

    

    大语言模型（LLM）在选择时通常基于这样一个假设：指令微调模型或面向思维链（CoT）的配置能够持续提升任务适配效果。然而，这一假设是否适用于多样化的生物医学任务仍未得到充分探索。在本研究中，我们开展了243种评估组合，比较了源自9个开源权重大语言模型的27种基础模型、指令微调模型和思维链导向配置，涵盖三种生物医学任务——医学问答、循证生物医学问答和多文档生物医学摘要——分别在零样本推理、少样本提示和微调设置下的表现。我们的结果表明，基础模型往往仍具竞争力，甚至在某些设置下能够超越指令微调和思维链导向配置。表现最佳的配置因任务和适配策略的不同而变化，这表明模型选择应当依赖于具体任务特征和适配方法（摘要在此处截断）。

    arXiv:2612.09950v1 Announce Type: new  Abstract: Large language models (LLMs) are often selected under the assumption that instruction-tuned (Instruct) models or Chain-of-Thought (CoT)-oriented configurations consistently improve task adaptation. However, whether this assumption holds across heterogeneous biomedical tasks remains underexplored. In this study, we conduct 243 evaluation combinations by comparing 27 Base, Instruct, and CoT-oriented configurations derived from 9 open-weight LLMs across three biomedical tasks--medical question answering (QA), evidence-based biomedical question answering, and multi-document biomedical summarization--under zero-shot inference, few-shot prompting, and fine-tuning settings. Our results show that Base models often remain competitive and can even outperform Instruct and CoT-oriented configurations in certain settings. The best-performing configuration varies across tasks and adaptation strategies, suggesting that model selection should depend on 
    
[^113]: RECAST：基于大语言模型的上下文感知预测修正

    RECAST: Context-Aware Forecast Revision via Large Language Models

    [https://arxiv.org/abs/2612.09949](https://arxiv.org/abs/2612.09949)

    该论文系统研究了LLM增强时间序列基础模型的三种范式，提出RECAST框架利用大语言模型结合上下文信息对TSFM预测进行直接修正，并发现上下文信息量而非TSFM骨干选择才是决定增强价值的关键因素。

    

    多模态时间序列预测需要对数值历史和文本上下文进行联合推理。现有的时间序列基础模型（TSFM）提供了数值精度但忽略了文本，而大语言模型（LLM）能够理解上下文却在数值准确性上存在困难。我们通过将直接的LLM与TSFM预测同三种增强范式（TSFM选择、代码生成和直接修正）进行对比，系统分析了LLM应如何增强TSFM。我们的分析揭示了四个关键发现：（1）TSFM锚定使LLM预测更加稳健；（2）决定LLM增强价值的是上下文信息量，而非TSFM骨干的选择；（3）在所测试的LLM中，较新版本通常获得更高的ELO评分，其中直接修正表现出最为稳健的性能；（4）强化学习能够改进小型开源模型，但无法弥合与前沿模型的差距。这些发现启发了RECAST，一个简化……

    arXiv:2612.09949v1 Announce Type: new  Abstract: Multimodal time series forecasting requires jointly reasoning over numerical history and textual context. Existing time series foundation models (TSFMs) provide numerical precision but ignore text, while large language models (LLMs) understand context but struggle with numerical accuracy. We conduct a systematic analysis of how LLMs should augment TSFMs, by comparing direct LLM and TSFM forecasting against three augmentation paradigms: TSFM Selection, Code Generation, and Direct Revision. Our analysis reveals four key findings: (1) TSFM anchoring makes LLM forecasting robust; (2) Context informativeness, not TSFM backbone choice, determines the value of LLM augmentation; (3) Among the tested LLMs, newer versions generally achieve higher ELO, with Direct Revision showing the most robust performance; and (4) Reinforcement learning improves small open-source models but does not close the frontier gap. These findings motivate RECAST, a simpl
    
[^114]: 超越基于任务的数据用于低资源语言：面向马耳他语的大语言模型语言适配

    Beyond Task-Based Data for Low-Resource Languages: Language Adaptation of LLMs for Maltese

    [https://arxiv.org/abs/2612.09926](https://arxiv.org/abs/2612.09926)

    本研究针对低资源语言马耳他语，整理了近10亿词元的最大马耳他语专用语料库Korpus Malti v4.3并构建两个指令微调数据集，系统探索了不同基础模型上的语言适配策略，证明在特定数据集上持续训练可显著提升模型性能。

    

    尽管大语言模型（LLM）已取得稳步进展，但许多语言仍然缺乏足够的支持。语言适配是一种常见策略，即通过在特定语言数据上进一步训练模型来提升性能。然而，对于低资源语言而言，由于数据和计算资源有限，这项工作可能颇具挑战性。本文研究了大语言模型针对马耳他语的语言适配。我们使用不同的基础模型，结合预训练和指令微调数据，探索了多种语言适配策略。作为这项工作的一部分，我们整理了Korpus Malti v4.3，这是规模最大的马耳他语专用语料库，接近10亿词元。我们还创建了两个指令微调数据集：一个基于来自MELABench的公开可用的马耳他语标注数据集，另一个基于来自Alpaca的开放式英文指令-回答对并对其进行机器翻译。我们基于任务的评估表明，在特定数据集上的持续训练带来了显著的性能提升。

    arXiv:2612.09926v1 Announce Type: cross  Abstract: While Large Language Models (LLMs) have made steady progress, many languages still lack adequate support. Language adaptation is a common strategy for further training models on language-specific data to improve performance. However, for low-resource languages, this endeavour can be challenging due to limited data and compute. In this paper, we study LLM language adaptation for Maltese. We explore different language adaptation strategies using pre-training and instruction-tuning data on different base models. As part of this work, we curate Korpus Malti v4.3, the largest Maltese-specific corpus, approaching 1 billion tokens. We also create two instruction-tuning datasets: one based on publicly available Maltese labelled datasets from MELABench and one on open-ended English instruction-answer pairs from Alpaca that we machine-translate. Our task-based evaluation shows that continued training on specific datasets yields substantial impro
    
[^115]: HER-Bench：智能体能否构建并演化一个研究型智能体运行框架？

    HER-Bench: Can Agents Build and Evolve a Research Agent Harness?

    [https://arxiv.org/abs/2612.09903](https://arxiv.org/abs/2612.09903)

    HER-Bench是一个包含164个任务（源自37篇ICLR 2025论文）的基准，用于评估LLM智能体能否从零构建并多轮迭代演化驱动另一智能体完成文献综述、假设生成、实验和论文写作等研究任务的执行框架。

    

    我们提出了HER-Bench（面向研究的运行框架演化），这是一个评估大语言模型（LLM）智能体构建和演化运行框架能力的基准，该框架用于驱动另一个LLM智能体完成研究任务。构建者（即在智能体框架内工作的LLM）根据规范编写一个执行器框架，在此过程中不接触任何任务，随后利用其在开发集上的评估记录进行多轮演化，并选出它认为最佳的版本。每个版本还会在一个由不同论文构建的保留测试集上进行评估，而构建者从未见过这些论文。我们从37篇具有公开代码的ICLR 2025论文中重建任务，涵盖文献综述、想法与假设生成、CPU实验和论文写作。HER-Bench总计包含164个任务。在为每个任务评分时，我们将对提交文件的确定性规则检查与基于LLM的评判者相结合，后者依据任务类型特定的评分标准和私密的参考证据对运行结果进行评分。

    arXiv:2612.09903v1 Announce Type: new  Abstract: We introduce HER-Bench (Harness Evolution for Research), a benchmark evaluating the ability of LLM agents to build and evolve the harness that drives another LLM agent through research tasks. A builder, i.e., an LLM working inside an agent harness, writes an executor harness from a specification without seeing any task, evolves it over several rounds using its evaluation records on a development set, and selects the version it considers best. Every version is also evaluated on a held-out set built from different papers, which the builder never sees. We reconstruct tasks from 37 ICLR 2025 papers with public code, covering literature review, idea and hypothesis generation, CPU experiments, and paper writing. In total, HER-Bench contains 164 tasks. To score each task, we combine deterministic rule-based checks on the submitted files with an LLM-based judge that grades the run against task-type-specific rubrics and private reference evidence
    
[^116]: 当证据指标出现分歧时？预算约束下多跳问答的受控评估

    When Evidence Metrics Disagree? Controlled Evaluation of Budgeted Multi-Hop Question Answering

    [https://arxiv.org/abs/2612.09880](https://arxiv.org/abs/2612.09880)

    该论文提出了CEAP（受控证据分配评估协议），通过将标注绑定到源文本出现位置、核查证据词元预算并进行单变量受控比较，解决了预算约束下多跳问答中证据评估指标相互矛盾的问题。

    

    多跳问答系统可能检索到正确的文章，却遗漏了支持答案的具体段落。因此，在严格的证据预算约束下，仅凭“文章命中”这一结果，几乎无法说明阅读器实际看到了什么内容，也无法说明它是如何做出回应的。为填补这一空白，我们提出了受控证据分配评估协议，该协议将标注绑定到源文本的具体出现位置，核查展示给阅读器的完整证据的词元数量，并衡量当流水线中某一环节发生变化时答案如何随之改变。对于提出多个上下文的系统，CEAP 进一步在共享锚点以及数量和长度均匹配的备选方案之上，计算期望的最佳答案得分。我们通过在三个基准数据集上的受控比较来展示 CEAP 的效果。例如，在 HotpotQA 上，即使预测结果保持不变，仅仅改变匹配的定义就会使测得的覆盖率发生变化。在 MultiHop-RAG 新闻发布数据集上，稀疏窗口策略……

    arXiv:2612.09880v1 Announce Type: cross  Abstract: A multi-hop question answering system can retrieve the right article yet omit the passage that supports the answer. Under a tight evidence budget, therefore, an article hit alone tells us little about what the reader actually saw or how it responded. To address this gap, we introduce the Controlled Evidence Allocation Evaluation Protocol (CEAP), which binds annotations to source occurrences, checks the token count of the complete evidence shown to the reader, and measures how answers change when one stage of the pipeline is varied. For systems that propose several contexts, CEAP further computes the expected best answer score over a shared anchor and alternatives matched in number and length. We demonstrate CEAP through controlled comparisons on three benchmarks. On HotpotQA, for example, changing the definition of a match shifted measured coverage even when predictions were held fixed. On the MultiHop-RAG news release, sparse window s
    
[^117]: 魔鬼藏在数字中：使用ViFinFactCheck验证越南金融声明

    The Devil Is in the Digits: Verifying Vietnamese Financial Claims with ViFinFactCheck

    [https://arxiv.org/abs/2612.09879](https://arxiv.org/abs/2612.09879)

    本文提出了首个越南金融事实核查基准ViFinFactCheck（包含10,034个带证据的声明-证据对），实验表明在提供黄金证据时最强模型准确率已达92.7–95.2%（接近饱和），而仅凭声明本身时准确率降至77%，凸显了证据对金融事实核查的关键作用。

    

    关于利率、增长数据或上市公司的不实声明可能造成真实的经济损害，然而基于证据的越南金融声明验证在很大程度上仍未被研究。我们提出了ViFinFactCheck，一个包含10,034个声明-证据对的基准数据集，标签分为“支持”、“反驳”或“信息不足”，证据来自越南金融新闻以及官方统计和货币出版物。声明由受标签控制的LLM生成，再由第二个LLM进行盲测重标注，并由人工进行裁决；两名盲测标注员对200个测试对的一致率达89.0%（Cohen's kappa = 0.84）。我们在三个随机种子上对九个微调编码器、五个提示式LLM、一个推理LLM以及一个开放语料库检索增强流水线进行了基准测试。在给定黄金证据的情况下，测试集已接近饱和：最强的编码器达到92.7–93.6%的准确率，提示式LLM达到92.9–95.2%，而推理并无帮助。仅使用声明（无证据）的模型达到77%，而在219个……

    arXiv:2612.09879v1 Announce Type: new  Abstract: False claims about interest rates, growth figures, or listed companies can cause real economic harm, yet evidence-based verification of Vietnamese financial claims remains largely unstudied. We introduce ViFinFactCheck, a benchmark of 10,034 claim-evidence pairs labeled Supported, Refuted, or NEI, with evidence from Vietnamese financial news and official statistical and monetary publications. Claims are produced by label-controlled LLM generation, re-labeled blind by a second LLM, and adjudicated by a human; two blind annotators of 200 test pairs agree at 89.0% (Cohen's kappa = 0.84). We benchmark nine fine-tuned encoders over three seeds, five prompted LLMs, a reasoning LLM, and an open-corpus retrieval-augmented pipeline. With gold evidence, the test split is close to saturated: the strongest encoders reach 92.7-93.6% accuracy, prompted LLMs 92.9-95.2%, and reasoning does not help. A claim-only model reaches 77%, and on the 219 items i
    
[^118]: 倾听最重要的地方：治疗对话系统中自适应临床探究的多智能体框架

    Where Listening Matters Most: A Multi-Agent Framework for Adaptive Clinical Inquiry in Therapeutic Dialogue Systems

    [https://arxiv.org/abs/2612.09857](https://arxiv.org/abs/2612.09857)

    提出TAO框架，基于六维临床评估器CARE，通过多智能体强化学习在会话层面优化治疗对话，使AI治疗师先充分倾听和探究患者关切再给予共情回应与建议，而非孤立优化单轮响应。

    

    大型语言模型正日益被用于心理健康支持，然而现有的对齐方法通常是孤立地优化治疗师的响应，而非将治疗性交互作为一个整体进行优化。因此，这些方法往往在对患者的关切进行充分探究之前就生成共情回应并提供建议。我们提出了TAO（治疗对齐优化，Therapeutic Alignment Optimization），这是一个研究治疗对话中响应级别对齐与会话级别强化学习的框架。TAO基于CARE——一个以临床为基础的六维治疗评估器，使用序数期望值奖励进行单轮对齐，并通过多智能体环境中的强化学习单独优化完整的治疗师-患者交互。实验表明，通过监督微调或单轮强化学习来优化孤立响应虽能提升响应级别的指标，但会降低治疗质量。

    arXiv:2612.09857v1 Announce Type: new  Abstract: Large language models are increasingly used for mental-health support, yet existing alignment methods optimize therapist responses in isolation rather than the therapeutic interaction as a whole. As a result, they often generate empathic responses while providing advice before sufficiently exploring a patient's concerns. We propose TAO (Therapeutic Alignment Optimization), a framework that studies response-level alignment and session-level reinforcement learning for therapeutic dialogue. Built upon CARE, a clinically grounded six-dimensional therapeutic evaluator, TAO uses an ordinal expected-value reward for single-turn alignment and separately optimizes complete therapist-patient interactions through reinforcement learning in a multi-agent environment. Experiments reveal that optimizing isolated responses through supervised fine-tuning or single-turn reinforcement learning improves response-level metrics but degrades therapeutic qualit
    
[^119]: 面向大语言模型输出篡改敏感验证的质量感知脆弱水印

    Quality-Aware Fragile Watermarking for Tamper-Sensitive Verification of LLM Outputs

    [https://arxiv.org/abs/2612.09855](https://arxiv.org/abs/2612.09855)

    该论文提出链式滑动脆弱水印方法，通过解耦水印义务的创建位置、满足时机与编辑传播方式，在保持大语言模型生成质量的同时实现对输出篡改的敏感验证。

    

    脆弱水印已成为验证带水印的大语言模型输出在生成后是否经历了改变内容的编辑的一个有前景的方向。与旨在在编辑或改写下保持可检测性的鲁棒归属水印不同，脆弱水印应当拒绝包含此类编辑的候选文本。一个核心挑战在于，脆弱性通常通过即时的局部约束来创建，而保持生成质量则需要保留选择高概率词元的自由。我们提出了一种有状态的延迟约束脆弱水印方法，并将其具体化为链式滑动脆弱水印。其关键思想是将水印义务在哪里创建、何时必须满足以及编辑如何传播三者解耦。重叠的未来窗口义务将满足时间推迟至多个解码步骤；一个感知可行性的期限控制器在义务临近到期时进行干预……

    arXiv:2612.09855v1 Announce Type: cross  Abstract: Fragile watermarking has emerged as a promising direction for verifying whether watermarked LLM outputs have undergone content-changing edits after generation. Unlike robust attribution watermarks, which aim to preserve detectability under editing or paraphrasing, fragile watermarks should reject candidates containing such edits. A central challenge is that fragility is often created through immediate local constraints, whereas preserving generation quality requires freedom to retain high-probability token choices. We introduce a stateful deferred-constraint approach to fragile watermarking, instantiated as the Chained Sliding Fragile Watermark. The key idea is to decouple where a watermark obligation is created, when it must be satisfied, and how an edit propagates. Overlapping future-window obligations defer satisfaction across multiple decoding steps; a feasibility-aware deadline controller intervenes as obligations approach expirat
    
[^120]: LinkEdit：将编辑事实与内部信念相关联的知识编辑方法

    LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing

    [https://arxiv.org/abs/2612.09853](https://arxiv.org/abs/2612.09853)

    LinkEdit通过将模型的内部信念与编辑事实组织成内部信念图，并采用双曲引导的在策略自蒸馏训练模型执行知识关联任务，从而有效提升了知识编辑在多跳推理中的可移植性。

    

    知识编辑（KE）旨在根据新的事实更新大型语言模型（LLMs）中的知识，同时保留无关知识。现有的知识编辑方法表现出有限的可移植性，这凸显了多跳推理中的瓶颈——即需要将编辑的事实与模型中编码的已有知识相结合。为此，我们提出了LinkEdit，它明确地训练模型将编辑的事实与其已有知识关联起来。具体而言，我们利用模型的内部信念，即可以从模型中显式引导出的已有知识子集，并将其与编辑的事实组织成内部信念图。基于该图，我们推导出知识关联任务，要求模型识别连接给定实体对的关系路径。随后，我们使用双曲引导的在策略自蒸馏（HG-OPSD）方法在知识关联任务上训练模型。在训练过程中，过时知识会……

    arXiv:2612.09853v1 Announce Type: new  Abstract: Knowledge editing (KE) aims to update knowledge according to new facts in large language models (LLMs) while preserving unrelated knowledge. Existing KE methods exhibit limited portability, highlighting a bottleneck in multi-hop reasoning that involves combining edited facts with pre-existing knowledge encoded in the model. To this end, we propose LinkEdit, which explicitly trains the model to link edited facts with its pre-existing knowledge. Specifically, we draw on the model's internal beliefs, i.e., the subset of pre-existing knowledge that can be explicitly elicited from the model, and organize them with edited facts into an internal belief graph. From this graph, we derive knowledge-linking tasks that require the model to identify relational paths connecting given entity pairs. We then train the model on the knowledge-linking tasks using hyperbolic-guided on-policy self-distillation (HG-OPSD). During training, obsolete knowledge th
    
[^121]: 基于术语库的指令数据翻译：150万条冰岛语对话

    Grounding the Translation of Instruction Data in a Term Bank: 1.5 Million Icelandic Conversations

    [https://arxiv.org/abs/2612.09840](https://arxiv.org/abs/2612.09840)

    该论文以冰岛语官方术语库Íðorðabankinn构建领域词汇表来约束翻译过程，用开放权重模型将OLMo 3的150万条英语指令微调对话翻译成冰岛语并开源发布，同时提供了10万条带与不带术语表的成对翻译用于质量对比评估。

    

    在OLMo 3的监督微调数据集Dolci-Instruct-SFT所包含的英语对话中，我们使用开放权重模型将其中首条提示不重复的150万条对话翻译为冰岛语，并公开发布翻译结果。冰岛语倾向于自创技术术语而非借用英语词汇。大型语言模型虽然能写出流利的冰岛语，但如果模型不了解某一领域的术语，就会自创出看似规范实则杜撰的术语。在翻译每段对话之前，我们的处理流程会检索冰岛语术语库Íðorðabankinn中列出的所有术语，推断对话所属的领域，并向模型提供由该术语库条目组成的词汇表；当某术语在术语库中仅以其他含义收录时，模型会被要求将该术语保留英文原文。此次翻译任务在H100 GPU上耗时1,236节点小时，共翻译了1,510,036条对话（完成率99.84%）；同时随机抽取100,000条对话在不使用词汇表的条件下进行了第二次翻译，从而可以对每条对话的两次翻译结果进行对比。在这些（摘要原文在此处截断）

    arXiv:2612.09840v1 Announce Type: new  Abstract: Of the English conversations in Dolci-Instruct-SFT, the supervised fine-tuning data of OLMo 3, we translate the 1.5 million whose first prompt is not repeated into Icelandic with an open-weight model, and release the result. Icelandic coins its own technical terms rather than borrowing English ones. Large language models write fluent Icelandic, but a model that does not know a field's term coins one that looks established. Before each conversation is translated, our harness finds every term that \'I{\dh}or{\dh}abankinn, the Icelandic term bank, lists, guesses the conversation's fields and gives the model a glossary of the bank's entries; the model is told to keep a term in English when the bank has it only in another sense. The run translated 1,510,036 conversations (99.84%) in 1,236 node-hours on H100 GPUs, and a random 100,000 were translated a second time without the glossary, so the two translations of each can be compared. On these 
    
[^122]: 词汇即坐标：用反事实词汇基底替代稀疏自编码器

    Words as Coordinates: Replacing Sparse Autoencoders with Counterfactual Lexical Bases

    [https://arxiv.org/abs/2612.09835](https://arxiv.org/abs/2612.09835)

    提出零训练、天然可命名的反事实词汇基底（CLB）坐标系，利用词替换诱导的各层隐状态方向替代稀疏自编码器，实现对大语言模型内部表征的解释与因果引导。

    

    在GPT-2 Small、Gemma-2-2B和Llama-3.1-8B模型上，替换自然文本中的单个词汇会诱导出各层的隐状态方向，这些方向能够泛化到未见过的语境（甚至包括这些词汇从未出现过的句子），并能因果性地引导模型预测。基于这一发现，我们提出了反事实词汇基底，这是一个零训练、天然可命名的坐标系，用以替代“先训练后标注”的稀疏自编码器（SAE）。CLB严格以仅前向模式使用冻结的Transformer，将显式的线性主干与可选的参考层分离，按规范词名和来源角色（自身 vs. 语境）对所有层同时求同位置真实语料词替换偏移的平均值，并将未见过的状态编码为这些已命名方向的稀疏带符号组合，全程无需任何梯度更新，也无需事后的大语言模型标注。在三种评估协议下，CLB在581/600的重构和语言建模（原文在此处截断）

    arXiv:2612.09835v1 Announce Type: new  Abstract: Across GPT-2 Small, Gemma-2-2B, and Llama-3.1-8B, replacing individual words in natural text induces layerwise hidden-state directions that generalize to unseen contexts (even sentences where those words never appear) and causally steer predictions. Building on this finding, we introduce the Counterfactual Lexical Basis (CLB), a zero-training, natively named coordinate system replacing train-then-label Sparse Autoencoders (SAEs). Using a frozen Transformer strictly in forward mode, a CLB separates an explicit linear backbone from a selectable reference layer, averages same-position real-corpus word replacement shifts by canonical word name and source role (self vs. context) across all layers simultaneously, and encodes unseen states as sparse signed combinations of these named directions, requiring zero gradient updates and zero post-hoc LLM labeling. Across three evaluation protocols, CLBs win 581/600 reconstruction and language-modelin
    
[^123]: 冻结论断，适配证据工作流：基于多智能体系统的细粒度事实核查

    Freeze the Claim, Adapt the Evidence Workflow: Fine-Grained Fact Verification with Multi-Agent Systems

    [https://arxiv.org/abs/2612.09804](https://arxiv.org/abs/2612.09804)

    DyVerif提出了一种目标稳定的事实核查框架，通过在执行前冻结保留限定范围的原子核查目标，并利用确定性守卫防止下游证据执行修改目标，从而解决“核查目标漂移”这一失败模式。

    

    事实核查系统使用自适应工作流来分解论断，并通过检索、工具和多智能体推理获取证据。这些工作流能够提升核查效果，但可能通过丢弃限定词（如时间、数量、来源归属或比较范围）而改变论断本身。我们将这种失败称为“核查目标漂移”。现有方法仅独立地改进分解或检索环节，并未显式防止下游执行改变已确认的核查目标。我们提出了DyVerif，一个目标稳定的事实核查框架，它将目标表示与证据执行分离。异构分解器与受限共识机制构建保留范围的原子目标，并在执行前将其冻结。随后，受保护的规划器自适应地组合用于检索、冲突解决与综合的证据算子，同时由确定性守卫防止目标被修改。我们在（原文摘要在此处截断）上对DyVerif进行了评估。

    arXiv:2612.09804v1 Announce Type: cross  Abstract: Fact-verification systems use adaptive workflows to decompose claims and acquire evidence through retrieval, tools, and multi-agent reasoning. These workflows can improve verification but may alter the claim by dropping qualifiers such as time, quantity, attribution, or comparison scope. We call this failure verification-target drift. Existing methods improve decomposition or retrieval independently but do not explicitly prevent downstream execution from changing an accepted verification target. We present DyVerif, a target-stable fact-verification framework that separates target representation from evidence execution. Heterogeneous decomposers and constrained consensus construct scope-preserving atomic targets, which are frozen before execution. A guarded planner then adaptively composes evidence operators for retrieval, conflict resolution, and synthesis, while deterministic guards prevent target modification. We evaluate DyVerif on 
    
[^124]: 多少标签才足以实现提示词对齐？基于信噪比分析及法律领域验证

    How Few Labels Suffice for Prompt Alignment? An SNR Analysis with Legal Domain Validation

    [https://arxiv.org/abs/2612.09800](https://arxiv.org/abs/2612.09800)

    提出 epsilon-Pareto 配对选择方法并推导出偏好信号的闭式信噪比，证明了当种子提示词较强时仅需 120 个均衡标注样本即可实现可靠的基于偏好的提示词对齐。

    

    改进一个已经很强的提示词在本质上比发现一个提示词更困难：收益微弱、提升空间有限，且标注样本成本高昂——尤其是在专业法律领域，识别失败案例需要领域专家知识。我们研究了需要多少标注样本才足以实现可靠的基于偏好的提示词对齐。我们提出 epsilon-Pareto 对选择方法，仅当一个提示词变体在 F1_PASS 和 F1_FAIL 两项指标上同时严格优于另一个变体时才接受该训练对，从而消除了某一类指标提升以另一类指标下降为代价的模糊配对。我们推导出了由此产生的偏好信号的闭式信噪比（SNR），并证明当种子提示词足够强时（F1_FAIL >= 0.59），N=120 个均衡标注样本就足以实现稳健的对齐，为实践者提供了一个与任务无关的下界——该结论在均衡评估池、epsilon（摘要在此处截断）

    arXiv:2612.09800v1 Announce Type: cross  Abstract: Improving an already-strong prompt is qualitatively harder than discovering one: gains are subtle, headroom is limited, and labeled items are costly - especially in specialised legal domains where failure cases require subject-matter expertise to identify. We address the question of how few labeled items suffice for reliable preference-based prompt alignment. We propose epsilon-Pareto pair selection, which admits a training pair only when one prompt variant strictly dominates another on both F1_PASS and F1_FAIL simultaneously, eliminating ambiguous pairs where one class gains at the other's expense. We derive a closed-form signal-to-noise ratio (SNR) for the resulting preference signal and establish that N=120 balanced labeled items suffice for robust alignment whenever the seed prompt is strong (F1_FAIL >= 0.59), providing a task-agnostic lower bound for practitioners - under the stated assumptions of a balanced evaluation pool, epsil
    
[^125]: 从发现到关联：面向多模态大语言模型的跨长视频推理基准测试与能力提升

    From Finding to Linking: Benchmarking and Advancing Cross-Long-Video Reasoning for Multimodal LLMs

    [https://arxiv.org/abs/2612.09789](https://arxiv.org/abs/2612.09789)

    该论文提出了跨长视频推理综合基准CLoVR-Bench（含400个长视频、2,000个专家标注问答对及三级分类体系），揭示了13个主流多模态大语言模型在跨视频推理任务上的显著性能差距，并提出无需训练的HOLMES框架来提升模型的跨长视频推理能力。

    

    跨多个长视频进行推理要求模型在每个视频中找到稀疏的证据，并在多个视频流之间关联相关的实体、事件和叙事。现有的长视频基准主要评估单视频理解能力，而多视频基准通常仅使用短片段。我们提出了CLoVR-Bench，这是一个用于跨长视频推理的综合性基准，包含基于400个长视频的2,000个专家标注问答对。其三级分类体系涵盖对比分析、追踪与检索以及综合推理，横跨14个任务和36个子任务，能够同时诊断视频内定位能力和视频间对齐能力。我们对13个代表性多模态大语言模型（MLLM）的评估显示，模型在这一层级体系中存在显著差距，性能从局部化比较到长程检索再到跨视频综合推理逐步下降。我们进一步提出了HOLMES，一个无需训练的框架，将跨长视频推理形式化……

    arXiv:2612.09789v1 Announce Type: cross  Abstract: Reasoning across multiple long-form videos requires models to find sparse evidence within each video and link related entities, events, and narratives across streams. Existing long-video benchmarks mainly evaluate single-video understanding, while multi-video benchmarks typically use short clips. We introduce CLoVR-Bench, a comprehensive benchmark for Cross-Long-Video Reasoning with 2,000 expert-annotated QA pairs over 400 long-form videos. Its three-level taxonomy covers Comparative Analysis, Tracking and Retrieval, and Integrated Reasoning, spanning 14 tasks and 36 subtasks that diagnose both intra-video localization and inter-video alignment. Our evaluation of 13 representative MLLMs shows substantial gaps across this hierarchy, with performance degrading from localized comparison to long-range retrieval and integrated cross-video reasoning. We further propose HOLMES, a training-free framework that formulates cross-long-video reason
    
[^126]: 越过平台期：对已经很强的提示词进行离线优化

    Past the Plateau: Offline Optimization of Already-Strong Prompts

    [https://arxiv.org/abs/2612.09781](https://arxiv.org/abs/2612.09781)

    提出一种轻量级、离线训练的提示词优化方法，证明即使在专家打磨和搜索优化器强化后已达平台期的强提示词之上，仍可通过系统性的双向校准以低成本获得额外可衡量的性能提升。

    

    生产级NLP中一种反复出现的情况是：提示词已经很强，由领域专家撰写，并通过基于搜索的优化器不断强化，直到进一步的人工投入不再有回报。我们对后期提示词优化进行了实证研究，探究一个轻量级、离线训练的模型能否以足够低廉的成本从已经很强大的提示词中提取额外收益，使其具备实用价值。我们在两个公开基准（GSM8K、IFBench）上开展研究，使用公开数据、任务标准指标以及明确的训练/验证/测试协议，并在一个源自已部署产品工作流和专家精炼提示词的专有法律引用验证任务上进行验证（针对该任务我们仅报告相对增益）。我们发现：(i) 在平台期之后仍存在可衡量的增益，包括在与一个强大的搜索优化器组合使用的基础上；(ii) 增益来自系统性的双向校准，而非简单粗暴的严格化，并且需要……（摘要原文在此处截断）

    arXiv:2612.09781v1 Announce Type: new  Abstract: A recurring situation in production NLP is a prompt that is already strong, written by domain experts and hardened through search-based optimizers until further manual effort stops paying off. We present an empirical study of late-stage prompt optimization, asking whether a lightweight, offline-trained model can extract additional gains from an already-strong prompt cheaply enough to be practical. We study this on two public benchmarks (GSM8K, IFBench), using public data, task-standard metrics, and a specified train/validation/test protocol, and validate it on a proprietary legal citation-verification task derived from a deployed product workflow and an expert-refined prompt, for which we report relative gains only. We find that (i) measurable gains remain past the plateau, including on top of a strong search optimizer it composes with; (ii) the gains come from systematic, bidirectional calibration rather than blunt strictness, and requi
    
[^127]: 面向大语言模型知识操控的知识回路

    Knowledge Circuits for Knowledge Manipulation in Large Language Models

    [https://arxiv.org/abs/2612.09775](https://arxiv.org/abs/2612.09775)

    该论文提出从“知识回路”的视角重新审视大语言模型的知识编辑，指出事实知识是由信息提取、路由与整合等分布式回路支撑的计算而非局部FFN记忆，从而解释了为何以FFN为中心的编辑方法难以泛化到多跳推理场景。

    

    知识编辑旨在在不进行完整重新训练的情况下更新大语言模型（LLM）的事实知识，同时保留无关知识与通用能力。近期受“FFN即记忆”这一观点启发的各种方法，在单跳事实编辑上取得了可观的效果。然而，这些方法所编辑的知识往往难以泛化到下游推理场景，尤其是那些需要将更新后的事实与其他知识片段进行组合的多跳问题。在本文中，我们从回路层面研究知识编辑问题。我们认为，事实知识不应仅仅被理解为局部化的FFN记忆，而应被理解为由涉及信息提取、路由与整合的分布式回路所支撑的计算。我们对知识回路的分析表明，以FFN为中心的编辑方法可能只更新了局部关联，而未能确保新知识能够被（后续推理过程）访问……

    arXiv:2612.09775v1 Announce Type: cross  Abstract: Knowledge editing aims to update the factual knowledge of large language models (LLMs) without full retraining, while preserving unrelated knowledge and general capabilities. Recent methods inspired by the 'FFN-as-memory' view have achieved promising results on single-hop factual editing. However, their edited knowledge often fails to generalize to downstream reasoning scenarios, particularly multi-hop questions that require the updated fact to be composed with other pieces of knowledge. In this paper, we study knowledge editing from a circuit-level perspective. We argue that factual knowledge should not be understood solely as localized FFN memories, but rather as computations supported by distributed circuits involving information extraction, routing, and integration. Our analysis of knowledge circuits reveals that FFN-centered editing methods may update local associations without ensuring that the new knowledge is accessible to the 
    
[^128]: TabJEV：评估与适配类型化决策模型用于表格分类

    TabJEV: Evaluating and Adapting Typed-Decision Models for Tabular Classification

    [https://arxiv.org/abs/2612.09765](https://arxiv.org/abs/2612.09765)

    该论文首次系统评估了类型化决策模型在零样本表格分类任务上的表现，发现其在零样本模型中平均性能最佳，但仍不及有监督的梯度提升树，并通过平衡数据增强与有监督微调进一步提升了模型性能。

    

    像JEV这样的类型化决策模型会为一组固定的候选类别返回分数，因此进行分类时无需解析生成的答案。我们在零样本设置下，于12个表格分类数据集上评估了已发布的开源和闭源决策模型，并将它们与通用及表格专用大语言模型（LLM）进行比较，同时以在每个数据集上训练的梯度提升树作为有监督参考基线。我们报告了AUC、平均精度、宏F1和延迟指标，并研究了模型规模、输入格式、上下文示例、推理模式以及有监督微调（SFT）的影响。研究结果表明，在二分类和多分类任务中，决策模型在所有零样本模型中获得了最高的平均分数。最佳模型取决于任务类型和评估指标，而经过训练的树模型在大多数数据集上表现更优。在微调之前，与其他方法相比，平衡数据增强（Data Aug）在StartLux-Decision上改进了更多的数据集-指标组合。

    arXiv:2612.09765v1 Announce Type: new  Abstract: Typed-decision models such as JEV return scores for a fixed set of candidate classes, so classification does not require parsing a generated answer. We evaluate released open- and closed-source decision models on 12 tabular classification datasets in a zero-shot setting. We compare them with general-purpose and table-specialized large language models (LLMs), using gradient-boosted trees trained on each dataset as a supervised reference. We report AUC, average precision, macro-F1, and latency, and study model scale, input format, in-context demonstrations, reasoning mode, and supervised fine-tuning (SFT). Decision models have the highest mean scores among zero-shot models for both binary and multiclass tasks. The best model depends on the task type and metric, while trained trees perform better on most datasets. Balanced data augmentation (Data Aug) improves more dataset--metric pairs over StartLux-Decision before fine-tuning than the oth
    
[^129]: 以场景作为建模单元：基于语法约束的大语言模型模型生成

    Scenarios as Modelling Unit for Grammar-Constrained Model Generation with Large Language Models

    [https://arxiv.org/abs/2612.09756](https://arxiv.org/abs/2612.09756)

    该论文提出SGMS方法，让大语言模型只在语法约束下生成具体场景，再由确定性综合器将其抽象为模型，并以具体见证实例驱动的诊断来修复场景，从而保证生成的模型格式正确且忠实于文本描述。

    

    大语言模型（LLM）正被越来越多地用于将文本描述转化为模型（流程模型、领域模型、状态机），但它们所写出的模型往往是格式错误的或与其描述不一致的，而现有的补救手段（约束解码、验证与修复）仍然让专家面对一个抽象模型进行审查。我们提出了SGMS（Scenario-Grounded Model Synthesis，基于场景的模型综合），在这一方法中，大语言模型从不直接编写抽象模型：它在一种专门针对系统词汇定制语法约束下编写具体场景，由一个确定性综合器将这些场景抽象为模型，而由具体见证实例所说明的诊断信息驱动场景的修复。我们阐明了一种建模语言需要提供什么才能支持该方法，以及其综合器需要满足的属性，并在LSAWfP流程模型、UML类图和有限状态机上进行了实例化。在四个基准测试（97个描述，……）上

    arXiv:2612.09756v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used to turn textual descriptions into models (process models, domain models, state machines), but the models they write are often malformed or unfaithful to their description, and the existing remedies (constrained decoding, validation and repair) still leave the expert with an abstract model to review. We propose SGMS (Scenario-Grounded Model Synthesis), a method in which the LLM never writes the abstract model: it writes concrete scenarios under a grammar specialised to the vocabulary of the system, a deterministic synthesiser abstracts them into the model, and diagnostics illustrated by concrete witnesses drive the repair of the scenarios. We state what a modelling language must provide to accommodate the method and the properties expected from its synthesiser, and instantiate it on LSAWfP process models, UML class diagrams and finite state machines. On four benchmarks (97 descriptions,
    
[^130]: Omni2Vec：从全模态大语言模型到统一嵌入

    Omni2Vec: From Omni-Modal Language Models to Unified Embeddings

    [https://arxiv.org/abs/2612.09747](https://arxiv.org/abs/2612.09747)

    Omni2Vec是首个完全开源的框架，通过均衡数据暴露、同源批处理和多正样本对比学习的训练方案，将全模态大语言模型转化为统一的嵌入模型，在MMEB-V3基准的190个任务上取得54.7分，超越所有基线。

    

    全模态大语言模型（Omni LLMs）的最新进展为学习跨文本、图像、视频和音频的统一表征提供了前所未有的机遇。然而，如何将其能力有效迁移到通用嵌入模型中，仍然是一个未被充分探索的问题。我们提出了Omni2Vec，这是首个完全开源的框架，用于将全模态大语言模型转化为面向任意到任意多模态检索的统一嵌入模型。我们的训练方案结合了均衡的数据暴露、同源批处理和多正样本对比学习，以适应异构的检索任务。仅使用来自公开数据集的约三百万次训练暴露，Omni2Vec在MMEB-V3基准的190个任务上取得了54.7的总体得分，在我们公开数据和同等规模的评估中超越了所有基线模型。通过系统性实验，我们刻画了数据与模型规模之间的相互作用关系……

    arXiv:2612.09747v1 Announce Type: cross  Abstract: Recent advances in omni-modal large language models (Omni LLMs) offer unprecedented opportunities for learning unified representations across text, images, videos, and audio. However, how to effectively transfer their capabilities into general-purpose embedding models remains underexplored. We introduce Omni2Vec, the first fully open framework for transforming Omni LLMs into unified embedding models for any-to-any multimodal retrieval. Our training recipe combines balanced data exposure, source-homogeneous batching, and multi-positive contrastive learning to accommodate heterogeneous retrieval tasks. Using approximately three million training exposures exclusively from public datasets, Omni2Vec achieves an overall score of 54.7 across 190 tasks on MMEB-V3, outperforming all baselines in our public-data and comparable-scale evaluation. Through systematic experiments, we characterize the interplay between data and model scaling and ident
    
[^131]: CRISP：基于信息性全局语义剖析的粗到细细化方法，用于解决主题稀释问题

    CRISP: Coarse-to-Fine Refinement with Informative Global Semantic Profiling for Topic Dilution

    [https://arxiv.org/abs/2612.09736](https://arxiv.org/abs/2612.09736)

    CRISP是一个无需训练的从粗到细框架，通过构建全局判别性语义剖析为LLM主题标签生成提供跨聚类感知，有效解决了标签过于宽泛的“主题稀释”问题。

    

    当大型语言模型（LLM）在标准流程中生成主题标签时，每个标签都是与文档集合的其余部分相隔离而独立产生的。我们证明，这种全局上下文的缺失会导致主题稀释（Topic Dilution）：即标签在语义上有效，但在区分不同聚类时系统性地过于宽泛。我们将这一失败归因于双重缺陷：上下文隔离剥夺了LLM的跨聚类感知能力，而未经筛选的聚类内噪声则模糊了每个聚类的独特特征。我们提出CRISP，一个无需训练的从粗到细框架，该框架首先构建整个文档空间的判别性剖析，然后利用该剖析引导细粒度的逐聚类标签生成，从而提供标准流程中缺失的跨聚类感知能力。我们进一步引入语义熵（Semantic Entropy, $H_{sem}$），这是一种在传统共现度量失效时能够捕捉过度泛化现象的度量指标。

    arXiv:2612.09736v1 Announce Type: new  Abstract: When large language models (LLMs) generate topic labels in standard pipelines, each label is produced in isolation from the rest of the document collection. We show that this lack of global context leads to Topic Dilution: labels that are semantically valid but systematically too broad to differentiate between clusters. We trace this failure to a dual deficiency: contextual isolation deprives the LLM of cross-cluster awareness, while unfiltered intra-cluster noise obscures each cluster's distinctive identity. We propose CRISP, a training-free coarse-to-fine framework that first constructs a discriminative profile of the entire document space and then uses this profile to steer fine-grained per-cluster label generation, supplying the cross-cluster awareness absent from standard pipelines. We further introduce Semantic Entropy ($H_{\mathrm{sem}}$), a metric that captures over-generalization where conventional co-occurrence measures fail. O
    
[^132]: ZGCM-1.5-27B：关于后训练中“刷榜式优化”收益与局限的完全开放研究

    ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing in Post-Training

    [https://arxiv.org/abs/2612.09708](https://arxiv.org/abs/2612.09708)

    该论文通过环境-任务RSI将模型失败迭代转化为经过污染筛查的可执行任务，完全开放地训练出ZGCM-1.5-27B，在多数基准上超越更大规模模型并揭示了“刷榜式优化”后训练的收益与局限。

    

    我们研究了一种“刷榜式优化”的形式：利用公开基准来诊断能力缺口，并在经过污染筛查、新构建的任务上引导后训练。我们推出了 ZGCM-1.5-27B，这是一个基于 Qwen3.8-27B 构建的完全开放模型。通过环境-任务 RSI，我们迭代地将模型失败转化为新的可执行任务与环境，并收集经过验证的成功轨迹。训练任务涵盖软件工程、终端操作以及科学与专业工作流。在同分布评估中，ZGCM-1.5-27B 的表现优于 Ornith-1.5-122B 和 Nex-N2.5-397B，并在大多数基准上超过了公开报道的 GLM-5.2 分数。在留出的分布外基准（如 ALE 和 OfficeQA-Pro V2）上，它与 GLM-5.2 具有竞争力。AI4AI 基础设施优化和量化感知后训练进一步带来了 3.23 倍的训练加速和 3.16 倍的 MXFP4 推理加速。七项发现提炼出三条经验教训……

    arXiv:2612.09708v1 Announce Type: new  Abstract: We study a form of benchmaxxing: using public benchmarks to diagnose capability gaps and guide post-training on newly constructed tasks screened for contamination. We introduce ZGCM-1.5-27B, a fully open model built from Qwen3.8-27B. Through Environment-Task RSI, we iteratively convert model failures into new executable tasks and environments and collect verified successful trajectories. The training tasks span software engineering, terminal operation, and scientific and professional workflows. On in-distribution evaluations, ZGCM-1.5-27B outperforms both Ornith-1.5-122B and Nex-N2.5-397B and exceeds publicly reported GLM-5.2 scores on most benchmarks. It is competitive with GLM-5.2 on held-out out-of-distribution benchmarks such as ALE and OfficeQA-Pro V2. AI4AI infrastructure optimization and quantization-aware post-training further deliver 3.23x faster training and 3.16x faster MXFP4 inference. Seven findings highlight three lessons a
    
[^133]: Splice Editor：为以编辑方式编写代码的智能体协同设计推理与训练

    Splice Editor: Co-Designing Inference and Training for Agents That Write Code in Edits

    [https://arxiv.org/abs/2612.09699](https://arxiv.org/abs/2612.09699)

    该论文提出 Splice Editor，通过在推理和训练中让解码器直接从源文件复制未更改的代码、仅在需要修改之处逐 token 生成，从而大幅加速长程编码智能体的文件编辑，同时保持输出分布不变以兼容编辑请求与强化学习训练。

    

    长程编码智能体在一次运行中大部分时间都花在编写文件上，而每次编辑都包含两项任务：完成所要求的修改，并精确复现文件的其余部分。基于搜索字符串的定向编辑跳过了第二项任务，但当搜索字符串无法匹配时就会失效；整文件重写虽然稳健，但每复现一个 token 都需要一次串行前向传播。我们提出 Splice Editor，它在推理和训练阶段都将第二项任务交给源文件本身。Splice 解码器在每次前向传播中可复制多个 token 的未更改代码，仅在模型偏离源文件之处逐 token 生成，并在输出重新与源文件汇合时恢复复制，而无需被告知编辑位置；由于它保持了输出分布，因此既能处理编辑请求，也能生成强化学习（RL）rollout。Splice 训练先通过参考编辑教授编辑任务，随后在由解码器生成的模型自身重写上进行训练，并采用针对所要求修改给予奖励的…（原文摘要在此处截断）

    arXiv:2612.09699v1 Announce Type: cross  Abstract: Long-horizon coding agents spend much of a run writing files, and every edit is two jobs: change what was asked, and reproduce the rest of the file exactly. Targeted edits skip the second job but break when their search strings fail to match; a whole-file rewrite is robust but pays one sequential forward pass per reproduced token. We present Splice Editor, which gives the second job to the source file, at inference and in training. The Splice Decoder copies unchanged code many tokens per forward pass, writes token by token only where the model departs from the source, and resumes copying when the output rejoins it, without being told where the edits are; because it preserves the output distribution, it serves edit requests and generates RL rollouts alike. Splice Training teaches the editing task from reference edits, then trains the model on its own rewrites, generated by the decoder, with a reward that pays for the requested change an
    
[^134]: HalluSination：一个多任务、多领域的僧伽罗语幻觉基准测试

    HalluSination: A Multi-Task, Multi-Domain Sinhala Hallucination Benchmark

    [https://arxiv.org/abs/2612.09668](https://arxiv.org/abs/2612.09668)

    本文推出了首个僧伽罗语幻觉基准测试HalluSination，对14个大语言模型和3个机器翻译系统在新闻、法律和文化领域的翻译与问答任务上进行了全面评估，揭示了所有模型都存在大量幻觉且程度因任务和领域而显著不同。

    

    大语言模型中的幻觉是一个关键挑战，尤其是对于低资源语言，其流畅的输出可能缺乏支持性证据。尽管幻觉在高资源环境中已被广泛研究，但僧伽罗语缺乏专门的基准研究。我们推出了HalluSination，这是首个僧伽罗语幻觉基准测试。我们在机器翻译和问答任务中评估了14个大语言模型和三个传统机器翻译系统，涵盖新闻、法律和文化领域的约600个源文本锚定示例。母语使用者使用任务特定的幻觉分类体系对所有9000多个模型输出进行了人工标注。结果显示所有模型都存在大量幻觉，且幻觉程度因任务和领域而显著不同。在问答任务中，人工评判的忠实度范围为38.7%至97.0%，正确拒答的范围为2.6%至10

    arXiv:2612.09668v1 Announce Type: new  Abstract: Hallucination in large language models (LLMs) is a critical challenge, particularly for low-resource languages where fluent outputs may lack supporting evidence. Although hallucination has been extensively studied in high-resource settings, Sinhala lacks a dedicated benchmark study. We introduce HalluSination, the first benchmark for hallucination in Sinhala. We evaluated 14 LLMs and three conventional machine translation systems (Google Translate, NLLB, and MADLAD-400) on approximately 600 source-grounded examples across machine translation and question answering, spanning news, legal, and cultural domains. Native speakers manually annotated all 9,000+ model outputs using a task-specific hallucination taxonomy. The results reveal substantial hallucination across all models, with pronounced variation by task and domain. In question answering, human-judged faithfulness ranges from 38.7% to 97.0%, and correct refusal ranges from 2.6% to 10
    
[^135]: 创作者是否就在评论者之中？基于HDAGR的选择性识别

    Is the creator among the commenters? Selective identification with HDAGR

    [https://arxiv.org/abs/2612.09667](https://arxiv.org/abs/2612.09667)

    该论文提出HDAGR模型，仅利用评论文本、顺序、名字和元数据，在不接触作品及其署名的情况下，从讨论中识别并推荐可能的创作者，并通过选择性阈值机制在无匹配名字时主动弃权。

    

    对评论者进行排名时，即使讨论中没有任何名字与作品的署名相符，也会将某人排在首位。异构对话作者排序器（HDAGR）对局部名字进行排序，并单独决定是否推荐其中一个。它使用评论文本、评论顺序、名字和元数据，但既看不到作品本身，也看不到其署名信息。我们研究了一个私有语料库中的125,000条在线讨论。排序器均从零开始训练；所使用的文本向量来自冻结的预训练编码器。对于每个集成模型，我们选择一个阈值，使验证集中最多20%的无匹配名字的讨论被通过，并将该阈值不加改动地应用于测试集。在8,301个包含匹配名字的测试讨论中，HDAGR成功返回匹配名字的有6,438个（77.56%），其中弃权情况也计入分母。在没有匹配名字的讨论中，4,199个中有786个通过了阈值（18.72%）。在88个拥有至少101条评论的此类讨论中，有47个通过了阈值（53.41%）。在设计的比较中……（原文摘要在此截断）

    arXiv:2612.09667v1 Announce Type: new  Abstract: Ranking commenters puts someone first even when no name in the discussion matches the credit for the work. The Heterogeneous Dialogue Author Ranker (HDAGR) ranks local names and separately decides whether to recommend one. It uses comment text, order, names and metadata, but sees neither the work nor its credit. We studied 125,000 online discussions from one private corpus. We trained the rankers from scratch; text vectors, where used, came from a frozen pretrained encoder. For each ensemble, we chose a threshold to admit at most 20% of validation discussions without a matching name and applied it unchanged to test. HDAGR returned the matching name in 6,438 of the 8,301 test discussions that contained one (77.56%), with abstentions included in the denominator. Among discussions without a match, 786 of 4,199 passed the threshold (18.72%). Among the 88 such discussions with at least 101 comments, 47 passed (53.41%). In comparisons designed
    
[^136]: 人格驻留在窗口中：激活会遗忘，文本会记忆

    Persona Lives in the Window: Activation Forgets, Text Remembers

    [https://arxiv.org/abs/2612.09642](https://arxiv.org/abs/2612.09642)

    本文通过干预实验证明，对话人格的漂移仅存在于上下文窗口的文本中而非模型隐藏状态中（激活扰动会被遗忘，写入文本可携带、覆盖或复位人格），并提出一个单参数追踪定律来预测人格复位动力学，其参数能以4倍之差区分不同模型架构。

    

    arXiv:2612.09642v1 公告类型： cross 摘要：当对话人格发生漂移时，这种漂移究竟存在于何处：是存在于模型向前传递的隐藏状态中，还是存在于上下文窗口本身的文本中？我们通过干预实验来回答这个问题，答案是窗口。对激活施加的强制干预不会留下任何特定于向量的痕迹，并且在一个回合内就会被遗忘。写入窗口的升级式文本会带动人格随之变化；中性文本会将其覆盖；一旦停止写入，已漂移的人格就会立即复位——窗口承载的是被写入的内容，而不是被要求的内容。在复位轨迹上，其动力学是可预测的：一个单参数追踪律 x_{t+1} = alpha*x* + (1-alpha)*x_t（设定点通过测量获得，采用留一轨迹法验证）能以4倍的差距区分不同架构（alpha = 0.98±0.05 与 0.22±0.04）。在升级轨迹上重新拟合时，该定律对于Qwen退化为仅依赖历史（alpha = 0.03），而Llama的速率保持不变（0.22）：追踪行为依赖于实验协议，而架构差异……

    arXiv:2612.09642v1 Announce Type: cross  Abstract: When a conversational persona slides, where does the slide live: in a hidden state the model carries forward, or in the text of the window itself? We answer by intervention, and the answer is the window. Force applied to the activations leaves no vector-specific trace and is forgotten within a turn. Escalating text written into the window carries the persona with it; neutral text overwrites it; a slid persona resets the moment the writes stop -- the window carries what was written, not what was asked for. On reset trajectories the dynamics are predictive: a one-parameter tracking law x_{t+1} = alpha*x* + (1-alpha)*x_t (setpoint measured, validated leave-one-trajectory-out) separates architectures by 4x (alpha = 0.98+/-0.05 vs 0.22+/-0.04). Refitted on escalation trajectories the same law collapses to history-only for Qwen (alpha = 0.03) while Llama's rate is unchanged (0.22): tracking is protocol-dependent, and the architecture differe
    
[^137]: 深度混合注意力

    Depth Hybrid Attention

    [https://arxiv.org/abs/2612.09634](https://arxiv.org/abs/2612.09634)

    DHA 提出在时间注意力之前沿深度维度进行跨层聚合，通过按注意力类型隔离深度组并定制深度路由方案，在保持混合注意力效率的同时，在短上下文和长上下文任务上均超越了全注意力与标准混合注意力基线。

    

    我们提出了深度混合注意力（Depth Hybrid Attention, DHA），它在保留混合注意力架构效率优势的同时，性能超越了全注意力机制和标准的混合注意力基线。具体而言，DHA 在时间注意力之前引入了沿垂直深度维度的跨层聚合。为了保持时间维度的效率并避免异构层之间的表示不匹配，我们按注意力类型将各层隔离到独立的深度组（depth banks）中，并为每种机制量身定制深度路由方案。这一设计在扩展跨层有效上下文范围的同时，保持了时间维度上存储与计算的紧凑性。DHA 可泛化应用于多种混合注意力架构，在短上下文和长上下文基准测试中均带来了一致的性能提升。

    arXiv:2612.09634v1 Announce Type: cross  Abstract: We present Depth Hybrid Attention (DHA), which preserves the efficiency advantages of hybrid attention architectures while outperforming both full attention and standard hybrid baselines. Specifically, DHA introduces cross-layer aggregation along the vertical depth dimension prior to temporal attention. To preserve temporal efficiency and avoid representation mismatch across heterogeneous layers, we isolate layers by attention type into separate depth banks and tailor depth-routing schemes to each mechanism. This design expands the effective context scope across layers while keeping temporal storage and computation compact. Generalizable across diverse hybrid attention architectures, DHA delivers consistent performance gains across short-context and long-context benchmarks.
    
[^138]: 当没有任务时：指令微调大语言模型的默认助手模式

    When There Is No Task: The Default Assistant Mode of Instruction-Tuned LLMs

    [https://arxiv.org/abs/2612.09633](https://arxiv.org/abs/2612.09633)

    该论文发现指令微调大语言模型在面对空输入或无任务输入时，其内部状态会收敛到一个可测量、线性可分且具有因果承载作用的“默认助手模式”方向，该方向能直接决定模型的输出行为。

    

    让一个经过指令微调的大语言模型“什么都不做”——发送一条空消息、一句简单的"Hi."，或纯空白字符——在它写下任何一个词之前，其内部状态就已经收敛到一种特定的配置。我们将此称为“默认助手模式”，并证明它不是一种模糊的直觉，而是残差流中一个可测量、具有因果承载作用的方向。在四个指令微调模型（Qwen2.5 0.5B/3B/7B、Llama-3.2-3B）以及基座权重对照组上，八种异质空输入（空字符串、多语言问候语、空白字符、表情符号、乱码）下的状态与任务状态呈线性可分，留一法准确率达到 1.0——这种分离在长度匹配后依然存在，并非注意力汇聚现象，且在纯文本模式下不存在（即使基座权重在聊天协议下也会诱导出该模式）。该模式具有因果承载作用：将其修补到任务上下文中，会使输出从结构化代码翻转为"Hello! How can I help you w……"

    arXiv:2612.09633v1 Announce Type: cross  Abstract: Ask an instruction-tuned LLM to do nothing -- send an empty message, a bare "Hi.", or pure whitespace -- and before it writes a single word, its internal state has already settled into a specific configuration. We call this the default assistant mode, and we show it is not a vague intuition but a measurable, causally load-bearing direction in the residual stream. Across four instruction-tuned models (Qwen2.5 0.5B/3B/7B, Llama-3.2-3B) plus base-weight controls, states under eight heterogeneous null inputs (empty strings, multilingual greetings, whitespace, emoji, gibberish) are linearly separable from task states with leave-one-out accuracy 1.0 -- and the separation survives length matching, is not the attention sink, and is absent in raw-text mode (the chat protocol elicits it even from base weights). The mode is causally load-bearing: patching it into a task context flips the output from structured code to "Hello! How can I help you w
    
[^139]: 归因引导结果：概念选择如何改变方法比较

    Attributing Steering Outcomes: How Concept Selection Changes Method Comparisons

    [https://arxiv.org/abs/2612.09615](https://arxiv.org/abs/2612.09615)

    本文揭示了可解释性方法评估中的概念选择偏差：NLA引导方法在使用其自身筛选的概念集评估时领先DiffMean达26.8个百分点，但在随机匹配的概念集上优势缩小至12.4个百分点，说明引导方法的比较结果同时取决于方法本身和所选概念。

    

    可解释性方法通常会选择用于评估自身的行为，因此测得的成败可能同时取决于方法本身和所选的概念。自然语言自编码器用文本描述模型激活，并通过重构编辑后的描述来引导模型输出。我们在Qwen2.5-7B和Gemma-3-12B上测试了NLA引导。在使用NLA结果选出的概念集上，NLA在44.2%的Qwen回复和38.8%的Gemma回复中置入了概念词，高于其他激活方法。在Qwen上，NLA相对DiffMean的领先优势在通过NLA完整筛选流程的14个概念上为26.8个百分点，而在词表和调优匹配的50个随机概念上仅为12.4个百分点；NLA的出现率也从44.2%降至25.1%。在匹配的Qwen搜索中，NLA在两种方法各自的20概念集上都领先，没有证据表明任一方法从自己选出的概念集中获益。在引导前预先选定的10个概念上，DiffMean具有更高的平均值……

    arXiv:2612.09615v1 Announce Type: new  Abstract: Interpretability methods often select the behaviors used to evaluate them, so measured success may depend on both the method and the selected concepts. Natural Language Autoencoders (NLAs) describe model activations in text and reconstruct edited descriptions to steer output. We test NLA steering on Qwen2.5-7B and Gemma-3-12B. On concept sets selected using NLA results, NLA places concept words in 44.2% of Qwen responses and 38.8% of Gemma responses, more than the other activation methods. On Qwen, NLA's lead over DiffMean is 26.8 points on the 14 concepts that passed NLA's full selection process, but 12.4 points on a random set of 50 concepts with matched word lists and tuning; NLA's incidence changes from 44.2% to 25.1%. In a matched Qwen search, NLA leads on both methods' 20-concept sets, with no evidence that either method benefits from its own selected set. On 10 concepts chosen before steering, DiffMean has the higher mean under bo
    
[^140]: Lab-Games：以精确机制真值评估编码智能体的实验发现能力

    Lab-Games: Evaluating Experimental Discovery in Coding Agents with Exact Mechanism Ground Truth

    [https://arxiv.org/abs/2612.09581](https://arxiv.org/abs/2612.09581)

    提出了Lab-Games基准——6个带有部分规则手册且评估者掌握精确机制真值的CPU环境，揭示了当前编码智能体在固定预算下进行实验发现能力的巨大差距。

    

    编码智能体在规则被完整给出时表现出色，但科学与工程工作往往需要实验发现：在预算限制下探测不熟悉的系统，以揭示隐藏的机制。传统的编码基准提供完整的规范说明，而现实世界的机器学习研究基准则将发现与先验知识混杂在一起，且很少具备底层机制的真值。我们提出了 Lab-Games，这是6个仅有CPU的环境，配有部分规则手册。在固定预算下，编码智能体编写代码探测隐藏机制并完成每个任务以获得测试分数，而评估者掌握精确的机制真值。对来自4个模型系列的11个编码智能体的评估显示，它们在实验发现能力上存在巨大差距。在一小时内，最强的编码智能体能在四个环境中揭示几乎所有的隐藏机制，而另外两个环境则仍留有大量发现空间。为了检验隐藏机制是否真的被……

    arXiv:2612.09581v1 Announce Type: new  Abstract: Coding agents excel when rules are fully specified, yet scientific and engineering work often requires experimental discovery: probing unfamiliar systems under a budget to uncover hidden mechanisms. Conventional coding benchmarks provide complete specifications, whereas real-world ML research benchmarks mix discovery with prior knowledge and rarely have ground truth for underlying mechanisms. We introduce Lab-Games, 6 CPU-only environments with partial rulebooks. Under a fixed budget, coding agents write code to probe hidden mechanisms and solve each task for a test score, while the evaluator knows the exact mechanism ground truth. Evaluating 11 coding agents from 4 model families reveals wide gaps in experimental discovery. Within one hour, the strongest coding agent uncovers nearly all hidden mechanisms on four environments, while the other two leave substantial room for discovery. To check whether the hidden mechanisms were actually d
    
[^141]: 匹配“从未学过”的水平并不等于遗忘：仅保留数据的微调揭示校准式遗忘

    Matching the Never-Taught Level Is Not Forgetting: Retain-Only Fine-Tuning Exposes Calibrated Unlearning

    [https://arxiv.org/abs/2612.09572](https://arxiv.org/abs/2612.09572)

    本文以“从未见过待遗忘事实的模型”为金标准逐事实评估LLM遗忘方法，发现没有任何现有方法能在多项预先设定的指标上通过检验，同时证明了无需预言机即可通过虚构名字上的对数概率平均值估计“从未学过”水平，并用带平方对数概率项的单logit目标实现校准式遗忘。

    

    LLM遗忘的一个常见参照基准是从未见过待遗忘事实的模型。我们试图构建一种事后方法，在逐个事实的层面上匹配这样的模型：衡量指标包括被遗忘答案的概率、再学习速度、探针读数、无关微调下的恢复情况以及logit-lens提取。在GPT-2 Small、SmolLM2-360M和Qwen3-0.6B-Base三个模型上对合成传记事实进行了七轮实验，每轮都预先固定了评估标准和停止规则，结果没有任何方法通过。这些失败带来了四点启示：(i) 现有目标函数在两个方向上都未能达到“从未学过”的答案水平（具体取决于模型），且使用不同随机种子重训的“从未学过”模型之间差异高达2.1 nats。(ii) 无需预言机即可设定该水平：将原模型在虚构名字上的答案对数概率取平均，在所有三个模型上都落在预言机种子差异范围内，而带有平方对数概率项的单logit目标函数可以达到该水平。(iii) Mat……（原文摘要在此处截断）

    arXiv:2612.09572v1 Announce Type: cross  Abstract: A common reference for LLM unlearning is a model that never saw the forgotten facts. We tried to build a post-hoc method that matches such a model fact by fact: on the forgotten answer's probability, relearning speed, probe readouts, recovery under unrelated fine-tuning and logit-lens extraction. Across seven rounds on synthetic biographical facts in GPT-2 Small, SmolLM2-360M and Qwen3-0.6B-Base, each with criteria and a stop rule fixed in advance, no method passed. The failures teach four things. (i) Existing objectives miss the never-taught answer level in both directions, depending on the model, and never-taught models retrained with different seeds differ by up to 2.1 nats. (ii) The level can be set without an oracle: averaging the original model's answer log-probability over invented names lands inside the oracle-seed spread on all three models, and a single-logit objective with a squared log-probability term reaches it. (iii) Mat
    
[^142]: 相同字形，不同码点：通过编码字符集切换对藏语语言模型发起不可感知的对抗攻击

    Same Glyphs, Different Code Points: Imperceptible Adversarial Attacks on Tibetan Language Models via Coded Character Set Switching

    [https://arxiv.org/abs/2612.09547](https://arxiv.org/abs/2612.09547)

    该论文提出TSDeceiver攻击方法，利用中国藏文国家标准中基本集与扩展集对同一叠字簇的不同编码方式，在不改变任何可见字形的情况下切换编码字符集，对藏语语言模型发起不可感知的黑盒对抗攻击，且可证明能抵御Unicode规范化。

    

    一种不可感知的文本对抗攻击应当在不改变读者所见内容的前提下误导模型，然而现有攻击要么改变所写的文本（如同形字攻击），要么注入不属于该文字系统的外来字符。当一种文字本身存在多种编码字符集（CCS）时，这两种手段都非必需。在中国的藏文国家标准中，基本集将每个叠字簇表示为一系列码点的序列，而扩展集则将同一叠字簇编码为单个私用区码点。在这两种编码集之间对音节进行重新编码，可以在不改变读者所见的任何一个字形的情况下，使文本在模型输入空间中发生大幅偏移；并且与韩语和阿拉伯语中的类似方法不同，该方法可被证明能够抵御Unicode规范化形式。我们提出了TSDeceiver，这是一种基于评分的黑盒攻击方法，它逐簇对齐两种编码集，并通过概率加权的显著性以线性数量的查询来切换音节。在八个受害模型上……

    arXiv:2612.09547v1 Announce Type: cross  Abstract: An imperceptible textual adversarial attack should mislead a model without changing what a reader sees, yet existing attacks either alter what is written, as homoglyphs do, or inject characters foreign to the script. Neither is necessary when a script admits more than one coded character set (CCS). In China's national standards for Tibetan, the basic set spells each stacked cluster as a sequence of code points, whereas the extension sets encode the same cluster as a single private-use code point. Re-encoding a syllable between the two sets moves the text far in the input space of a model without disturbing one grapheme of what the reader reads, and, unlike its analogues in Korean and Arabic, provably survives Unicode normalization form. We propose TSDeceiver, a score-based black-box attack that aligns the two sets cluster by cluster and switches syllables by probability-weighted saliency with linearly many queries. On eight victim mode
    
[^143]: EduRAG：一个用于开放教育资源发现的检索增强聊天机器人

    EduRAG: A Retrieval-Augmented Chatbot for Open Educational Resource Discovery

    [https://arxiv.org/abs/2612.09422](https://arxiv.org/abs/2612.09422)

    本文提出 EduRAG，一个基于检索增强生成（RAG）技术的聊天机器人，通过索引 15,225 本开放教科书元数据并结合语义检索与大型语言模型，帮助用户高效发现分散于各开放教育资源库中的学习材料。

    

    开放教育资源的日益普及虽然带来了便利，但由于数字存储库的碎片化特性，高效识别相关学习材料面临新的挑战。本文基于 Towson University 一项获资助的研究项目，提出了 EduRAG——一个以研究为导向、基于检索增强生成（RAG）技术构建的聊天机器人，旨在提升开放教科书和教育资源的可获取性。与标准生成模型不同，这款开放教科书聊天机器人将语义检索与大型语言模型（LLM）开发相结合，为学术咨询提供上下文相关且有据可依的回答。为确保技术透明性和可复现性，该系统从多个开放教育资源库（包括 Open Textbook Library、OASIS 和 MERLOT）收集了 15,225 本教科书的元数据，并利用结合句子转换器嵌入的 FAISS 向量数据库对其进行索引。

    arXiv:2612.09422v1 Announce Type: cross  Abstract: The increasing accessibility of open educational resources (OER) has posed new obstacles for the efficient identification of pertinent learning materials due to the fragmented nature of digital repositories. Based on a grant-supported research project at Towson University, this article presents EduRAG, a research-driven chatbot built on Retrieval-Augmented Generation (RAG), designed to enhance access to open textbooks and educational materials. Unlike standard generative models, this open textbook chatbot combines semantic retrieval with large language model (LLM) development to deliver contextually relevant, grounded responses to academic inquiries. To ensure technical transparency and reproducibility, metadata for 15,225 textbooks was gathered from various OER repositories, including the Open Textbook Library, OASIS, and MERLOT, and subsequently indexed utilizing a FAISS vector database with sentence transformer embeddings. The open 
    
[^144]: Text2EMG：基于流匹配的文本条件多通道表面肌电信号生成

    Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching

    [https://arxiv.org/abs/2612.09418](https://arxiv.org/abs/2612.09418)

    本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。

    

    表面肌电图（sEMG）记录肌肉活动，可支持运动意图识别和人机交互。多模态大语言模型将图像、语音及其他模态的表示与语言对齐，这一范式正开始扩展到表面肌电信号领域。为了让模型学会从表面肌电信号中解读手部动作，需要大量将波形与动作描述配对的样本。然而，广泛使用的表面肌电数据集大多只提供动作标签，很少描述手部的具体运动方式。为了构建这样的配对数据，我们提出了Text2EMG——一个从文本生成多通道表面肌电信号的框架。Text2EMG对每条动作描述进行分词，并利用经过语义适配的词元序列来条件化分层流匹配过程。手部姿态测量在训练过程中提供运动一致性监督。配置感知的Ring适配则利用生成的源波形来合成在未观测到的目标电极位置处的信号。

    arXiv:2612.09418v1 Announce Type: new  Abstract: Surface electromyography (sEMG) records muscle activity and supports motor intent recognition and human-computer interaction. Multimodal large language models align representations of images, speech, and other modalities with language. This paradigm is beginning to extend to sEMG signals. To learn how to interpret hand actions from sEMG, these models need many examples that pair waveforms with action descriptions. Widely used sEMG datasets mostly provide action labels and rarely describe how the hand moves. To construct such pairs, we propose Text2EMG, a framework for generating multichannel sEMG from text. Text2EMG tokenizes each action description and uses the semantically adapted token sequence to condition hierarchical flow matching. Hand pose measurements provide motor-consistency supervision during training. Configuration-aware Ring adaptation uses the generated source waveforms to synthesize signals at unobserved target electrodes
    
[^145]: 基于外部验证器的手写表单自校正抽取

    Self-Correcting Extraction from Handwritten Forms via External Verifiers

    [https://arxiv.org/abs/2612.09404](https://arxiv.org/abs/2612.09404)

    该论文提出一种验证器引导的自校正IDP抽取循环：模型在校验失败时重新读取字段并生成有界的备选读法，通过与不泄露存储值的外部验证器（承保商SoR）进行匹配/不匹配判定，从而自动纠正手写表单中的误读，提升文档的自动处理率。

    

    arXiv:2612.09404v1 公告类型：cross 摘要：在生产级智能文档处理（IDP）中，抽取环节决定了下游业务流程能否继续进行。在保险服务中，手写身份字段必须与承保商的系统记录（SoR）核对一致，交易才能自动推进而非进入人工审核，因此哪怕误读一个字符，也可能将一份本可自动处理的文档变成人工审核案例。我们提出 Self-Correcting IDP，一种面向关键字段必须满足下游业务校验的文档的验证器引导抽取循环。在初次读取之后，模型会重新审视未通过校验的字段，在页面图像上重新读取它们，提出一组有界的合理备选读法，并针对一个验证器进行测试——该验证器只返回匹配/不匹配的判定，而不泄露存储的值。在一个对172份低置信度文档进行的受控生产试点中（其中验证器是拥有超过两百万条记录的承保商SoR），该循环……（原文摘要在此处截断）

    arXiv:2612.09404v1 Announce Type: cross  Abstract: In production intelligent document processing (IDP), extraction determines whether a downstream business process can proceed. In insurance servicing, handwritten identity fields must reconcile with a carrier's system of record (SoR) before a transaction can auto-advance rather than enter human review, so a single misread character can turn a processable document into a manual-review case. We present Self-Correcting IDP, a verifier-guided extraction loop for documents whose critical fields must satisfy a downstream business check. After an initial read, the model revisits the fields that fail validation, re-reads them on the page image, proposes a bounded set of plausible alternate reads, and tests them against a verifier that returns match/no-match verdicts without revealing stored values. In a controlled production pilot on 172 low-confidence documents, where the verifier is a carrier SoR with more than two million records, the loop i
    
[^146]: TradeCraft：是什么决策流程让盈利的交易智能体脱颖而出？

    TradeCraft: What Decision Processes Set Profitable Trading Agents Apart?

    [https://arxiv.org/abs/2612.09395](https://arxiv.org/abs/2612.09395)

    该论文提出 TradeCraft 基准与 CREDO 方法，通过对比相同市场条件下结果好坏不同的交易轨迹自动归纳过程评估准则，从而在通用智能体框架下可靠地评估 LLM 作为金融交易决策者的过程质量。

    

    随着大型语言模型日益通过支持规划、工具使用和长周期执行的智能体框架运行，仅通过静态金融任务来评估模型，已无法完整反映其决策能力。我们提出了 TradeCraft，这是一个用于评估 LLM 智能体在现代通用智能体框架下作为金融决策者表现的基准。除了已实现的收益之外，我们还提出了 CREDO（基于事后决策结果的对比式评估准则），它通过对比那些面对相同市场条件却实现不同结果的操作轨迹，自动归纳出过程评估准则。我们的实验表明，该方法能够在股票、框架、模型和市场之间可靠地泛化，使其成为基于结果评估的合理替代指标。我们在三个智能体框架上评估了七个前沿模型，共产生 21 个模型-框架系统，覆盖 100 只股票标的和 2,100 条完整操作轨迹。

    arXiv:2612.09395v1 Announce Type: new  Abstract: As large language models (LLMs) increasingly operate through agent harnesses that support planning, tool use, and long-horizon execution, evaluating models through static financial tasks provides an incomplete account of their decision-making capabilities. We introduce TradeCraft, a benchmark for evaluating LLM agents as financial decision makers under modern, general-purpose agent harnesses. Beyond realized returns, we propose CREDO (Contrastive Rubrics from Ex-post Decision Outcomes), which automatically induces process-evaluation criteria by contrasting trajectories that face identical market conditions but realize different outcomes. Our experiments demonstrate that it generalizes reliably across stocks, harnesses, models and markets, making it a reasonable proxy for outcome-based evaluation. We evaluate seven frontier models across three agent harnesses, yielding 21 model-harness systems on 100 tickers, 2,100 complete trajectories, 
    
[^147]: SiliconCoder：学习在半导体设计流程中进行专业编程

    SiliconCoder: Learning to Code Professionally across the Semiconductor Design Flow

    [https://arxiv.org/abs/2612.09384](https://arxiv.org/abs/2612.09384)

    SiliconCoder是一个27B参数的半导体工程代码大模型，通过知识树驱动的数据飞轮定位能力缺口并合成可自动验证的编程任务，结合教师蒸馏与自我验证响应训练的两阶段方法，显著提升了模型在半导体设计流程中的专业编程能力。

    

    大型语言模型（LLM）擅长生成通用代码，但在半导体工程领域却表现不佳，因为该领域的程序必须遵循特定工业软件的接口和约定，而这类代码在通用训练数据中十分稀缺。我们提出了SiliconCoder，一个面向半导体工程的27B参数代码大模型，它通过知识树驱动的数据飞轮和两阶段训练来提升领域编程能力。该飞轮将工业工作流程的各个阶段映射到相应的软件包，并将每个软件包的功能组织成知识树。模型在留出的基于知识树的任务上的表现能够识别不断演进的知识与能力缺口，进而指导多轮有针对性的数据收集，以及可自动验证、带有标准答案的编程任务的合成。我们首先对经过验证的教师模型响应进行蒸馏训练，当蒸馏收益趋于平台期后，再基于模型自身经过验证的响应进行训练。当某个任务的所有样本……（摘要在此处截断）

    arXiv:2612.09384v1 Announce Type: new  Abstract: Large language models (LLMs) are adept at generating general-purpose code but struggle in semiconductor engineering, where programs must follow the interfaces and conventions of specific industrial software, and such code is scarce in general training data. We present SiliconCoder, a 27B code LLM for semiconductor engineering that improves domain coding ability through a knowledge-tree-driven data flywheel and two-stage training. The flywheel maps industrial workflow stages to software packages and organizes each package's functions into a knowledge tree. Model performance on held-out tree-anchored tasks identifies evolving knowledge and capability gaps, guiding multiple rounds of targeted data collection and synthesis of automatically verifiable coding tasks with ground-truth answers. We first distill verified teacher responses, then train on the model's own verified responses once distillation gains plateau. When all samples for a task
    
[^148]: B-Skill：通过贝叶斯更新训练大语言模型生成智能体技能

    B-Skill: Training an LLM to Generate Agent Skills Through Bayesian Updating

    [https://arxiv.org/abs/2612.09352](https://arxiv.org/abs/2612.09352)

    本文提出 B-Skill 方法，将技能生成与修订表述为广义贝叶斯更新——以监督微调构建先验、以成对执行提供行为证据、以强化学习利用后验偏好——从而训练 LLM 依据特定模型自身行为生成能真正提升智能体表现的技能。

    

    技能使大语言模型（LLM）智能体能够在相关任务之间复用经验。然而，同一技能可能对一个模型有帮助，却对另一个模型有害，因此技能的效用取决于遵循该技能的模型。因此，生成或修订技能应当利用该模型自身的行为。我们将这一过程表述为广义贝叶斯更新：监督微调（SFT）定义了合理候选技能之上的先验，而成对执行则提供了关于候选技能对所记录源任务影响的行为证据。基于这一表述，我们提出了 Bayesian-Skill（B-Skill），一种训练大语言模型根据任务、轨迹以及可选的现有技能来生成或修订技能的方法。SFT 首先教会 LLM 生成合理的候选技能，随后强化学习（RL）利用由此得到的后验偏好来训练模型生成能够改善智能体行为的技能。在多个模型和基准测试上，由训练后的模型生成的技能……（原文摘要在此处截断）

    arXiv:2612.09352v1 Announce Type: new  Abstract: Skills allow large language model (LLM) agents to reuse experience across related tasks. However, the same skill may help one model but harm another, so skill utility depends on the model that follows it. Generating or revising a skill should therefore use that model's behavior. We formulate this process as generalized Bayesian updating. Supervised fine tuning (SFT) defines a prior over plausible candidates, while paired executions provide behavioral evidence about their effects on the recorded source task. Based on this formulation, we propose Bayesian-Skill (B-Skill), a method that trains an LLM to generate or revise a skill from a task, a trajectory, and an optional existing skill. SFT first teaches the LLM to generate plausible candidates, and reinforcement learning (RL) then uses the resulting posterior preference to train it to produce skills that improve agent behavior. Across models and benchmarks, skills produced by the trained 
    
[^149]: 微调还是仅靠提示？评估小语言模型推理压缩的陷阱

    Fine-Tuned or Just Prompted? Pitfalls in Evaluating Reasoning Compression for Small Language Models

    [https://arxiv.org/abs/2612.09347](https://arxiv.org/abs/2612.09347)

    该研究通过预先注册的对照实验发现，在压缩推理数据上微调小模型并不能胜过直接提示原始模型简洁作答，并揭示了评分偏差与共享解码种子等容易导致错误结论的评估陷阱。

    

    在缩短的推理数据上微调小型语言模型，是否胜过仅通过提示让已发布的模型保持简洁？我们在 6,000 个样本上分别使用原始推理或压缩改写对 Phi-4-mini-reasoning、Qwen3.5-2B 和 SmolLM3-3B 进行了微调，并在预先记录的实验方案下，将它们与未做修改的模型在 4,462 个保留问题上进行了比较。在该方案下，答案是否定的：用压缩改写训练的模型在每个正确答案上使用的 token 数少于用原始推理训练的模型，但没有一个微调模型有资格替代通过提示实现简洁输出的未修改模型。更深层的教训在于，这种比较极易被错误地度量。评分偏差：基于规则的评分器错误地拒绝了某个未修改模型高达 25% 的答案，却几乎未拒绝微调模型的任何答案，这有利于训练一方。共享解码种子：对每个请求传递同一个种子值，会使整个结果集的偏移幅度超过其置信……（原文摘要在此处截断）

    arXiv:2612.09347v1 Announce Type: cross  Abstract: Does fine-tuning a small language model on shortened reasoning beat simply prompting the released model to be brief? We fine-tuned Phi-4-mini-reasoning, Qwen3.5-2B and SmolLM3-3B on 6,000 examples with either their original reasoning or a compressed rewrite, and compared them with the untouched models on 4,462 held-out questions under a plan recorded in advance. Under that plan it did not: models trained on the rewrite used fewer tokens per correct answer than models trained on the original reasoning, but no fine-tuned model qualified to replace the untouched model prompted to be concise. The larger lesson is how easily this comparison is mismeasured. Grader bias: a rule-based grader wrongly rejected up to 25% of one untouched model's answers and almost none of the fine-tuned models' answers, which favours training. Shared decode seeds: passing one seed value with every request shifted whole result sets by more than their confidence in
    
[^150]: 面向隧道规范知识图谱构建的句法-语义特征融合实体抽取方法

    Syntactic-Semantic Feature Fusion for Entity Extraction in Tunnel Specification Knowledge Graph Construction

    [https://arxiv.org/abs/2612.09323](https://arxiv.org/abs/2612.09323)

    本文提出一种将词性嵌入与预训练语言模型上下文表示相融合的特征融合命名实体识别框架，用于从隧道规范文本中抽取实体并构建领域知识图谱。

    

    隧道规范中蕴含着支配基础设施设计与维护的密集技术知识，然而这些知识大部分仍被困于非结构化文本之中。知识图谱能够将此类规范性内容组织为结构化、可查询的形式，但其构建的关键在于从高度专业化的文档中准确抽取实体。本文提出了一种用于命名实体识别的特征融合框架，该框架将词性嵌入与预训练语言模型的上下文表示相结合，并将融合后的特征输入神经网络解码器进行序列标注。研究评估了两种融合策略：直接拼接与注意力门控集成。抽取出的实体通过基于规则的关系抽取进行链接，并存储于图数据库中。在涵盖通风、消防安全和电气系统的真实隧道规范的标注条款上进行的实验表明（原文摘要在此处截断）

    arXiv:2612.09323v1 Announce Type: new  Abstract: Tunnel specifications contain dense technical knowledge governing infrastructure design and maintenance, yet this knowledge remains largely trapped in unstructured text. Knowledge graphs can organize such regulatory content into a structured, queryable form, but their construction hinges on accurate entity extraction from highly specialized documents. This paper proposes a feature fusion framework for named entity recognition that integrates part-of-speech embeddings with contextual representations from a pretrained language model, feeding the combined features into a neural network decoder for sequence labelling. Two fusion strategies, direct concatenation and attention-gated integration, are evaluated. Extracted entities are linked through rule-based relation extraction and stored in a graph database. Experiments on annotated clauses from real-world tunnel specifications covering ventilation, fire safety, and electrical systems show th
    
[^151]: 一次生成，多次服务：刻画与利用深度研究智能体推理中的内容循环复用

    Once Generated, Many Times Served: Characterizing and Exploiting Content Recycling in Deep Research Agent Inference

    [https://arxiv.org/abs/2612.09298](https://arxiv.org/abs/2612.09298)

    该论文刻画了深度研究智能体推理中的“内容循环复用”现象（文本一次生成、多次服务），并证明每次调用的复制率可在解码首个token前通过线性探针从模型隐藏状态中预测出来，从而利用该信号实现注意力引导的选择性重计算来加速推理。

    

    深度研究智能体是一类多智能体系统，能够搜索、阅读并撰写长篇、带引用依据的报告。一项任务会变成数百次大语言模型（LLM）调用，而瓶颈在于推理而非检索：在实时网络搜索条件下，这些调用约占端到端总耗时的78%，且该比例依赖于加速器硬件。我们在LLM调用层面（800个任务、15,296次调用）围绕一个核心性质对这一工作负载进行了刻画——内容循环复用：一段文本只生成一次，却被多次使用。它在预填充阶段被反复读取，并在解码阶段被再次输出，且常常是逐字复现。复用程度并不均匀——每次调用的复制率可分为转录型和变换型两种模式——但它是可预测的。我们的核心发现是：在该调用解码第一个token之前，即可通过线性探针从目标模型的提示词末尾隐藏状态中读出其复制率。我们将这一读出信号应用于推理的两端：基于注意力引导的选择性重计算……

    arXiv:2612.09298v1 Announce Type: new  Abstract: Deep research agents are multi-agent systems that search, read, and write long, citation-grounded reports. One task becomes hundreds of LLM calls, and the bottleneck is inference, not retrieval: the calls take about 78% of end-to-end wall-clock under live web search, a share that depends on the accelerator. We characterize this workload at the LLM-call layer (800 tasks, 15,296 calls) around one property, content recycling: a span of text is generated once but served many times. It is re-read during prefill, and re-emitted, often verbatim, during decode. Recycling is uneven -- per-call copy rates split into a transcriptive and a transformative mode -- yet it is predictable. Our central finding is that a call's copy rate can be read off the target model's prompt-final hidden state by a linear probe, before the call decodes its first token. We put that read-out to work at both ends of inference. Attention-guided selective recomputation repa
    
[^152]: 风格之中有何玄机：引导推理模型对提示注入的响应

    What's in a style: steering a reasoning model's response to prompt injections

    [https://arxiv.org/abs/2612.09284](https://arxiv.org/abs/2612.09284)

    该论文从 gpt-oss-20b 的思维链状态中提取“决策向量”，通过从工具返回内容中减去该向量（无需定位注入位置），即可在 AgentDojo 基准上将提示注入攻击成功率从 67% 降至 18%，且不影响用户任务的完成率。

    

    我们研究了推理语言模型中的提示注入攻击。我们从 gpt-oss-20b 的思维链中在其内部状态里构建了一个决策向量，该向量能够引导模型对注入内容的响应。该向量仅由单条注入文本构建而成；值得注意的是，它还能引导模型对其他请求和格式的响应。在 AgentDojo 基准测试的银行业务套件上，在不知道注入文本位置的情况下，从工具返回的每个 token 中减去该向量，可将攻击成功率从 67% 降至 18%，同时用户任务的完成率与之前保持一致。该向量可以在思维链开始之后改变模型的决定，但只有在模型尚未表达其决策之前应用才有效；一旦模型表达了决策，该向量便失去大部分效力。同样的构造在另外三个模型上也有效，包括一个更大的 gpt-oss 模型和来自其他两个系列的模型。

    arXiv:2612.09284v1 Announce Type: cross  Abstract: We study prompt injections in reasoning language models. From the chain of thought of gpt-oss-20b, we build a decision vector in its states that steers the model's response to an injection. We build the vector from a single injected text; remarkably, it also steers the model's response to other requests and formats. On the banking suite of the AgentDojo benchmark, subtracting the vector from every token a tool returns, without knowing where the injected text is, lowers the attack success rate from 67% to 18%, and the user's task is done as often as before. The vector can change the model's mind after the chain of thought has begun, but only if applied before the model has expressed its decision; after that, it loses most of its effect. The same construction works on three other models, a larger gpt-oss and two from other families. Code: https://github.com/michael-mulligan/whats-in-a-style
    
[^153]: Tastiera：一种混合词典与语言模型方法，用于阿尔巴尼亚语的变音符号恢复、拼写纠错和词语预测

    Tastiera: A Hybrid Lexicon and Language-Model Approach to Diacritic Restoration, Spelling Correction and Word Prediction for Albanian

    [https://arxiv.org/abs/2612.09280](https://arxiv.org/abs/2612.09280)

    Tastiera通过结合确定性词典规则与LoRA微调的小型语言模型，实现了精度优先的阿尔巴尼亚语变音符号恢复和拼写纠错混合系统，并开源了相关词汇资源。

    

    阿尔巴尼亚语使用者在打字时通常不输入变音字母"ë"和"ç"。由此产生的大多数错误可以通过词典修复，但该语言中一些最常见的词同时存在两种形式（ne/në、te/të、se/së、me/më），因此正确的拼写取决于句子语境。我们提出了Tastiera，一个面向移动键盘和在线服务的阿尔巴尼亚语写作助手，其核心是精度优先的混合流水线。一个确定性层源自Hunspell词典和语料库词频，应用2,819条安全的上下文无关修正，并生成对变音符号不敏感的拼写候选。因果语言模型仅处理依赖上下文的情况，且只有当某一解读以固定的对数概率差值胜出时才做出判断。我们通过对23.3M词的维基百科文本进行LoRA继续预训练，将Qwen3-1.7B适配到阿尔巴尼亚语。我们发布了词汇资源（一个32.6k词的频率词典、修正表、一个125k[词条的词表]）

    arXiv:2612.09280v1 Announce Type: new  Abstract: Albanian speakers routinely type without the diacritic letters \"e and \c{c}. Most of the resulting errors can be repaired with a dictionary, but several of the most frequent words in the language exist in both forms (ne/n\"e, te/t\"e, se/s\"e, me/m\"e), so the correct spelling depends on the sentence. We present Tastiera, an Albanian writing assistant for mobile keyboards and online services, built around a precision-first hybrid pipeline. A deterministic layer, derived from a Hunspell dictionary and corpus frequencies, applies 2,819 safe context-free corrections and generates diacritic-insensitive spelling candidates. A causal language model decides only the context-dependent cases, and only when one reading wins by a fixed log-probability margin. We adapt Qwen3-1.7B to Albanian by LoRA continued pre-training on 23.3M words of Wikipedia text. We release the lexical resources (a 32.6k-word frequency lexicon, the correction table, a 125k
    
[^154]: 在认知神经科学中利用会话智能体捕捉与评估实验性意识状态改变

    Capturing and Assessing Experimentally Altered States of Consciousness With Conversational Agents in Cognitive Neuroscience

    [https://arxiv.org/abs/2612.09258](https://arxiv.org/abs/2612.09258)

    本文首次将基于大语言模型的会话智能体应用于认知神经科学实验中的半结构化现象学访谈，提出了结合实验者预设结构与LLM自适应追问的分层QuIET模型，以捕捉和评估实验诱发的意识状态改变（如现场感幻觉）。

    

    大语言模型（LLM）正日益被用于心理学文本分析以及心理健康领域的会话智能体。尽管基于LLM的智能体近来已被部署为调查、临床和司法领域的自动化访谈员，但其在受控实验中捕捉现象学报告的用途仍未得到充分探索。我们首次将基于LLM的会话智能体应用于被试内认知神经科学实验中的半结构化现象学访谈，并提出了一个分层的问题-互动-交流-触发（QuIET）模型，该模型将实验者预设的结构与LLM生成的自适应追问相结合。28名健康被试在机器人躯体运动任务的同步与异步条件下接受访谈，其中异步条件会诱发现场感幻觉（PH），即在周围无人时仍感觉到附近有某种存在的体验。智能体收集的Likert……

    arXiv:2612.09258v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used for psychological text analysis and as conversational agents in mental health settings. While LLM-powered agents have recently been deployed as automated interviewers in survey, clinical, and forensic settings, their use for capturing phenomenological reports in controlled experiments remains underexplored. We present the first application of an LLM-powered conversational agent for semi-structured phenomenological interviews in a within-subject cognitive neuroscience experiment, and propose a hierarchical Question-Interaction-Exchange-Trigger (QuIET) model combining experimenter-defined structure with LLM-generated adaptive probing. Twenty-eight healthy participants were interviewed after synchronous and asynchronous conditions of a robotic somatomotor task, the latter inducing presence hallucinations (PHs), the sensation of a nearby presence when nobody is there. Agent-collected Liker
    
[^155]: 先学习后提问：重新措辞如何破坏潜在迁移

    Learning Before the Question: How Rewording Disrupts Latent Transfer

    [https://arxiv.org/abs/2612.09238](https://arxiv.org/abs/2612.09238)

    论文发现冻结模型在熟悉措辞下可达100%准确率，但问题重新措辞后骤降至平均1.68%，表明即使模型拥有回答问题所需的全部信息，重新表述也会破坏潜在知识迁移，而提供经验证的关键字段（如迷宫目标）可以恢复准确性。

    

    当任务用新的措辞描述时，模型能否利用它们之前学到的东西？我们通过改变设备中的一个连接并重新措辞两个版本的描述来测试这一点。在独立的设备和迷宫实验中，我们在模型观察到每个世界且其状态被冻结之后重新措辞问题。在160个保留的重连线对中，六个使用渐隐推理痕迹训练的冻结模型在熟悉措辞下得分100%，而在八个重新措辞家族中平均得分仅1.68%，其中只有当两个设备输出都正确时才计为正确。在后期查询测试中，为模型提供经验证的字段（如迷宫目标）可以恢复准确性，而确定性回放可以从信息丰富的日志和这些字段中解决两个任务。一个模型可以拥有回答问题所需的足够信息，但当措辞不同时仍然会失败。

    arXiv:2612.09238v1 Announce Type: cross  Abstract: Can models use what they learned earlier when a task is described in new words? We test this by changing a single connection in a device and rewording descriptions of both versions. In separate device and maze experiments, we reword questions after the models have observed each world and their states are frozen. Across 160 held-out rewiring pairs, the six frozen models trained with faded reasoning traces scored 100% in familiar wording and averaged 1.68% across eight rewording families, with a pair counted as correct only when both device outputs were correct. In the late-query tests, giving the models verified fields such as the maze goal restored accuracy, and deterministic replay solved both tasks from the informative logs and those fields. A model can have enough information to answer a question and still fail when it is phrased differently.
    
[^156]: ClimaSignal：面向气候与极端事件话语的多平台语料库与多任务框架

    ClimaSignal: A Multi-Platform Corpus and Multi-Task Framework for Climate and Extreme-Event Discourse

    [https://arxiv.org/abs/2612.09233](https://arxiv.org/abs/2612.09233)

    提出多任务框架 ClimaSignal，基于共享 ClimateBERT 编码器与 PCGrad 梯度手术联合建模气候话语的情感、情绪、错误信息与立场，并构建了整合六个公开基准的 189,821 条统一语料库以及横跨 X/Twitter、Mastodon、Bluesky 的 108,579 条多平台极端事件新语料。

    

    arXiv:2612.09233v1 Announce Type: new 摘要：围绕气候及其他极端事件的在线话语在各平台间快速演变，形成了一个异构的数据环境，在这种环境中，基于静态基准训练的模型可能无法保持其表面上的性能。我们提出了 ClimaSignal，一个多任务 Transformer 框架，使用共享的 ClimateBERT 编码器并结合 PCGrad 梯度手术，联合建模情感极性、情绪、错误信息与立场。我们首先将六个公开基准数据源整合为一个包含 189,821 条记录的统一语料库，取得 0.783 的平均宏 F1 分数，其中立场检测达到 0.961，错误信息检测达到 0.841。随后，我们构建了一个当代多平台语料库，包含来自 X/Twitter、Mastodon 和 Bluesky 的 108,579 条原始社交媒体帖子（分别为 30,000/34,683/43,896 条），围绕五个命名的 2026 年极端事件和一个通用话语池进行组织，同时还配套一个独立的 8,957 篇文档的网络/新闻检索语料库。经过清洗、去重与时间性……（原文摘要在此处截断）

    arXiv:2612.09233v1 Announce Type: new  Abstract: Online discourse surrounding climate and other extreme events evolves rapidly across platforms, creating a heterogeneous data environment in which models trained on static benchmarks may not retain their apparent performance. We introduce ClimaSignal, a multi-task transformer framework that jointly models sentiment, emotion, misinformation, and stance using a shared ClimateBERT encoder with PCGrad gradient surgery. We first integrate six public benchmark sources into a unified 189,821-record corpus and obtain a mean macro-F1 of 0.783, including 0.961 for stance and 0.841 for misinformation. We then construct a contemporary multi-platform corpus containing 108,579 raw social-media posts from X/Twitter, Mastodon, and Bluesky (30,000/34,683/43,896), organized around five named 2026 extreme events and a general-discourse pool, together with an independent 8,957-document web/news retrieval corpus. After cleaning, deduplication, and temporal a
    
[^157]: “Imperio Argentina”并不是一个人名（PER）标签——西班牙语NER数据集中的跨度分析

    Imperio Argentina no es un nombre de PER. An analysis of spans in Spanish NER datasets

    [https://arxiv.org/abs/2612.09226](https://arxiv.org/abs/2612.09226)

    本文发布了一个可分析任意BIO编码数据集的软件包，从训练-测试跨度重合率、标签一致性和跨度形态等维度剖析五个西班牙语NER数据集，发现新闻类数据集约三分之二的测试跨度已在训练中出现，从而揭示西班牙语缺乏能真正检验模型泛化能力的困难基准。

    

    命名实体识别（NER）系统通常通过在固定测试集上的单一F1分数进行比较。该分数很少能说明测试集对系统的要求：有多少测试跨度在训练中已经出现过、它们是否带有一致的标签、以及新出现的跨度是否与训练跨度相似。我们沿这些维度对五个西班牙语NER数据集（CoNLL-2002、CAPITEL、MultiCoNER I、WikiANN和PharmaCoNER）的跨度进行了剖析，并发布了适用于任何BIO编码数据集的分析软件包。在两个新闻类数据集（CAPITEL和CoNLL-2002）中，约三分之二的测试跨度在训练集中出现过，且几乎总是带有相同标签；大多数跨度是单个、首字母大写的词元；而且这两个数据集的跨度概况几乎完全相同。这些结果凸显了西班牙语目前缺乏一个能够探索对抗性案例、并系统性地覆盖更困难样本的NER基准，从而无法真正衡量模型的泛化能力。

    arXiv:2612.09226v1 Announce Type: new  Abstract: Named entity recognition (NER) systems are usually compared by a single F1 score on a fixed test set. That score says little about what the test set asks of a system: how many test spans were already seen in training, whether they carry consistent labels, and whether new spans resemble training spans. We profile the spans of five Spanish NER datasets (CoNLL-2002, CAPITEL, MultiCoNER I, WikiANN and PharmaCoNER) along these dimensions, using a package that we release and that works on any BIO-encoded dataset. In the two newswire datasets (CAPITEL and CoNLL-2002), about two thirds of the test spans occur in training, almost always with their own label; most spans are single, title-cased tokens; and the two datasets have almost the same profile. These results highlight that Spanish lacks a benchmark for NER that explores adversarial cases and that covers harder examples systematically so that the generalization capacity of models can be trul
    
[^158]: 稀有即特异：大语言模型中稀有词上下文的Zipf标度律

    Rarity is Specificity: A Zipf Scaling Law of Context for Rare Words in Large Language Models

    [https://arxiv.org/abs/2612.09209](https://arxiv.org/abs/2612.09209)

    该论文发现词的主题特异性随频率排名呈Zipf幂律增长（约r^0.25），并证明大语言模型在其内部表征中编码了这一稀有词上下文规律。

    

    稀有词比高频词携带更多的上下文信息，但究竟多多少，以及语言模型如何利用这些上下文，此前一直没有被清晰地测量过。使用经过校准（在打乱文本上读数为零）的无偏碰撞估计器，我们发现了一个与模型无关的上下文Zipf定律：一个词的主题特异性随其频率排名呈幂律增长，大约为 r^0.25，该规律在四个英语语料库和德语维基百科上均得到验证（指数分别为0.22与0.23），而下一个词的可预测性则保持平稳。语言模型编码了这一规律。在Phi-3.5和Qwen3-4B中，稀有词单独出现时能强烈预测其周围的段落，但在连续文本中却很容易被替换，因为上下文已经提供了主题；稀有词还会在更长的距离上影响隐藏状态，并在嵌入空间中占据比频率所能解释的更为孤立的区域，这在四个模型家族中均得到验证。沿着该曲线延伸到稀有词之外并不会得到抽象概念：在词、短语、稀疏自编码器……

    arXiv:2612.09209v1 Announce Type: new  Abstract: Rare words carry more context than frequent ones, but how much more, and how language models use it, has not been measured cleanly. Using bias-free collision estimators calibrated to read zero on shuffled text, we find a model-free Zipf law of context: a word's topical specificity grows as a power of its frequency rank, roughly r^0.25, across four English corpora and German Wikipedia (exponent 0.22 vs. 0.23), while next-word predictability stays flat. Language models encode this law. In Phi-3.5 and Qwen3-4B, a rare word on its own strongly predicts its surrounding passage, yet is cheap to replace in running text, where context already supplies the topic; rare words also influence hidden states over longer distances, and occupy more isolated regions of embedding space beyond what frequency explains, across four model families. Following the curve past rare words does not lead to abstract concepts: across words, phrases, sparse-autoencoder
    
[^159]: 边际效用门控：基于答案变动的上下文工程，而非内在相关性

    Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance

    [https://arxiv.org/abs/2612.09200](https://arxiv.org/abs/2612.09200)

    该论文提出边际效用门控（MUG）方法，根据检索段落能否改变答案及其可靠性来决定是否采纳上下文，在两个截然相反的医学问答基准上均匹配最佳固定策略的效果，同时大幅节省上下文用量。

    

    检索增强生成在某些问题上能帮助大语言模型（LLM），而在另一些问题上则会损害其表现，且很难事先判断哪种情况会发生。我们提出根据段落的边际效用来决定是否采纳该段落：即它是否会改变答案（影响力），以及被改变的答案是否可信（可靠性）。我们将这一方法称为边际效用门控（MUG），并在两个截然相反的医学问答基准上进行测试：MedQA（检索对强模型没有帮助）和PubMedQA（金标准上下文能带来17-21分的提升）。基于模型口述置信度或自一致性的门控方法在至少一个基准上无法达到最佳固定策略的效果。仅在上下文改变答案时才采纳它，然后对其进行过滤并重新回答，这种方法在两个基准上都与最佳固定策略等效（差距在±0.05以内），同时对于Claude系列的回答模型，仅保留最终答案上下文的1.5-8.4%（使用gpt-4o-mini时总输入仍增加1.36-1.48倍）。

    arXiv:2612.09200v1 Announce Type: cross  Abstract: Retrieval-augmented generation helps large language models (LLMs) on some questions and hurts them on others, and it is rarely clear in advance which. We propose deciding whether to admit a passage by its marginal utility: whether it moves the answer (influence) and whether the moved answer should be trusted (reliability). We call this Marginal-Utility Gating (MUG) and test it on two opposite medical QA benchmarks: MedQA, where retrieval does not help a strong model, and PubMedQA, where gold context adds 17-21 points. Gates based on the model's verbalized confidence or self-consistency fall short of the best fixed policy on at least one benchmark. Admitting context only when it changes the answer, then filtering it and re-answering, is equivalent to the best fixed policy on both (within +/-0.05), while keeping 1.5-8.4% of the final-answer context for a Claude-family answerer (total input still rises 1.36-1.48x with gpt-4o-mini). Influe
    
[^160]: 字形能否为中国青铜器铭文断代？——对词汇与媒介的控制

    Does Glyph Form Date Chinese Bronze Inscriptions? Controlling for Lexicon and Medium

    [https://arxiv.org/abs/2612.09105](https://arxiv.org/abs/2612.09105)

    该研究通过对词汇与图像媒介的严格控制发现，字形图像对青铜器铭文断代的增益主要来自字形比例等低层图像统计量以及拓片媒介效应，而深层字形嵌入在控制这些因素后贡献很小。

    

    青铜器铭文是中国早期重要的文字史料，依据字体形态为其断代是一门专门技能。我们探究字形图像能否在铭文文字本身所含信息之外为器物提供断代依据，并发现答案取决于所控制的因素。我们用冻结的视觉模型编码18,448个字形图像，训练线性探针，并通过朴素贝叶斯规则将字形聚合为器物层面的年代，同时与两个仅能看到器物所含文字的词汇基线进行比较。在按收藏者划分的10次数据划分上取平均，不加控制的字形形态在八个时期上使器物级准确率提升+5.4个百分点。但这些图像是墨拓与手摹描本的混合，且两者的比例随时期而变化。仅在拓片上重新训练时，字形形态在文字身份之上再贡献+4.6个百分点，而在摹本内部则毫无增益。然而，仅八项低层图像统计量（主要是字形的长宽比例）就能带来几乎相当的提升（+4.0），而在此之上，字形嵌入仅增加……

    arXiv:2612.09105v1 Announce Type: cross  Abstract: Bronze inscriptions are a major written source for early China, and dating them from the form of their script is a specialist skill. We ask whether glyph images date a vessel beyond what its characters already say, and find that the answer depends on what is controlled. We encode 18,448 glyph images with frozen vision models, train linear probes, aggregate glyphs into a vessel-level date by a naive-Bayes rule, and compare with two lexical baselines that see only which characters a vessel carries. Averaged over 10 owner-level splits, form uncontrolled raises vessel-level accuracy over eight periods by +5.4 points. But the images are ink rubbings and hand tracings in a mix that varies by period. Retrained on rubbings alone, form adds +4.6 points over character identity, and nothing within tracings. Yet eight low-level image statistics, mostly the glyph's proportions, add nearly as much (+4.0), and over them the glyph embeddings add only 
    
[^161]: TransLatent：语言模型残差层激活共享几何的统一坐标系

    TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models

    [https://arxiv.org/abs/2612.09098](https://arxiv.org/abs/2612.09098)

    本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。

    

    独立训练的语言模型是否会学习到一种共同的语言内部表征？人们普遍假设大语言模型会学习到文本的共享几何结构，我们发现这一特性同样体现在它们的残差流中。我们提出TransLatent：首个面向独立训练语言模型残差流、并支持下一词元预测的统一坐标系，可泛化至来自10个模型家族的20个模型（参数量从1.35亿到720亿，流宽度从576到8,192）。TransLatent通过从归一化的词元和段落状态拟合M个正交映射来构建共享坐标系，而若为每个有向模型对独立拟合映射则需要M(M-1)个。我们在六个核心模型上拟合该坐标系，并为14个留出模型各用一个映射将其接入。该坐标系支持从单一模型的转换状态或多个模型的池化状态进行下一词元预测。在留出文档上，池化五个模

    arXiv:2612.09098v1 Announce Type: cross  Abstract: Do independently trained language models learn a common internal representation of language? Large language models are widely hypothesized to learn a shared geometry of text, and we discover that this property holds for their residual streams. We introduce TransLatent: the first unified coordinate frame for the residual streams of independently trained language models that supports next-token prediction, generalizing across 20 models from 10 families (135M-72B parameters and stream widths of 576-8,192). TransLatent builds a shared coordinate system by fitting $M$ orthogonal maps from normalized token and passage states, compared with $M(M-1)$ maps when each directed pair is fitted independently. We fit the frame on six core models and attach 14 held-out models with one map each. The frame supports next-token prediction from a single model's translated states or the pooled states of multiple models. On held-out documents, pooling five s
    
[^162]: 长篇知识图谱到文本生成

    Long-Form Knowledge Graph-to-Text Generation

    [https://arxiv.org/abs/2612.09093](https://arxiv.org/abs/2612.09093)

    该论文提出两个文档级知识图谱到文本基准LAGRANGE-Doc和WikiDocKG，揭示了参考相似度与图谱事实一致性之间的不匹配，并证明逐事实生成和事实性引导的候选选择比微调更能提升长篇文本对输入图谱的忠实度。

    

    知识图谱（KG）到文本生成通常在句子级基准上进行评估，在这类基准上，大型语言模型（LLM）能够获得较高的基于参考文本的评分。然而，此类评估难以证明长篇输出对更大规模的输入图谱仍保持忠实。本工作引入了LAGRANGE-Doc和WikiDocKG两个文档级知识图谱到文本生成基准，用于评估有依据的长篇文本生成。我们比较了提示方法、逐事实言语化、事实性引导的重排序以及微调，观察到参考相似度与基于图谱的事实一致性之间存在持续的不匹配。微调能够提升BLEU、BERTScore和BLEURT等基于参考的指标，但当参考文本包含输入图谱不支持的信息时，可能会降低事实一致性。相比之下，逐事实生成和事实性引导的候选选择能够提高图谱忠实度，尽管参考指标往往较低。

    arXiv:2612.09093v1 Announce Type: new  Abstract: Knowledge graph (KG)-to-text generation is commonly evaluated on sentence-level benchmarks, where large language models (LLMs) obtain strong reference-based scores. However, such evaluations provide limited evidence that long-form outputs remain faithful to larger input graphs. This work introduces LAGRANGE-Doc and WikiDocKG, two document-level KG-to-text benchmarks for evaluating grounded long-form generation. We compare prompting, fact-by-fact verbalization, factuality-guided reranking, and fine-tuning, and observe a consistent mismatch between reference similarity and graph-grounded factual consistency. Fine-tuning improves reference-based metrics, including BLEU, BERTScore, and BLEURT, but can decrease factual consistency when reference texts contain information unsupported by the input graph. By contrast, fact-by-fact generation and factuality-guided candidate selection improve graph faithfulness, although often with lower reference
    
[^163]: LifeTrail：基于长周期真实生活轨迹的多模态记忆、个性化与主动式助手基准测试

    LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces

    [https://arxiv.org/abs/2612.09085](https://arxiv.org/abs/2612.09085)

    该论文基于150多名用户长达三个月收集的超过18万条真实多模态生活记录（LifeAtlas数据集），构建了包含1,300多道题目、覆盖个性化、记忆、主动式助手和多模态定位四大能力共16个任务的LifeTrail基准，首次在长周期真实生活数据上系统评估个人AI助手。

    

    个人AI助手必须将用户的日常体验与其偏好、不断变化的情况以及即时需求联系起来。现有的基准测试基于聊天记录、合成用户画像或短录音来评估个性化助手，而非基于数月的真实世界体验。我们收集了LifeAtlas数据集，包含来自150多名用户长达三个月、超过18万条多模态生活记录，涵盖照片、音频转录文本、位置信息和助手聊天内容。在此基础上，我们构建了LifeTrail基准，包含超过1,300道多选题，涵盖四大能力下的16个任务：个性化、记忆、主动式助手和多模态定位。一个智能体（agentic）流水线将人工编写的种子问题扩展为有真实依据的问题，且每个基准问题都经过跨模型验证和人工审核。我们使用三种回答模型对记忆系统和检索方法进行了评估。能够整合……（原文摘要在此处截断）

    arXiv:2612.09085v1 Announce Type: new  Abstract: Personal AI assistants must connect a user's everyday experience with their preferences, evolving circumstances, and immediate needs. Existing benchmarks evaluate personalized assistants on chat histories, synthetic profiles, or short recordings rather than on months of real-world experience. We collect LifeAtlas, a dataset of more than 180k multimodal life records, including photos, audio transcripts, locations, and assistant chats, from more than 150 users over up to three months. On top of it, we build LifeTrail, a benchmark of over 1,300 multiple-choice questions spanning 16 tasks in four capabilities: personalization, memory, proactive assistance, and multimodal grounding. An agentic pipeline expands human-written seed questions into grounded questions, and every benchmark question passes cross-model validation and human review. We evaluate memory systems and retrieval methods with three answer models. Memory systems that consolidat
    
[^164]: 《完美得不像人类：调查开放式题项中LLM污染的检测取决于受访者的满意化作答》

    Too Perfect to Be Human: Detecting LLM Contamination in Survey Open-Ends Depends on Respondent Satisficing

    [https://arxiv.org/abs/2612.09082](https://arxiv.org/abs/2612.09082)

    该研究发现，调查开放式题项中区分人类与LLM答案的信号主要源于真实受访者低努力的“满意化”作答——LLM因答案过于丰富切题而被识别为“太完美”，这导致检测器的误报不均等地落在真实人类身上，而自适应LLM只需同样敷衍作答即可轻易规避检测。

    

    开放式问题曾有助于筛选出给出重复或无意义答案的调查机器人，如今大语言模型（LLM）已能给出看似合理的答案。我们证明，在简短开放式题项上残留的人类/LLM区分信号，很大程度上来自受访者的答题努力程度。真实受访者会采取满意化策略，在时间压力下给出简短、低努力的答案，因此LLM的答案反而因为比人类答案更丰富、更切题而被识别出来。该检测器通过标点符号、大小写和虚词率等表层特征来衡量答题努力程度，仅使用这些表层特征的模型几乎能达到完整检测器的性能，因此检测器的误报会因写作风格而不均等地落在真实人类身上，且原因与欺骗行为无关。一个自适应的LLM可以通过同样采取满意化策略来规避该检测器；其答案并非由任何受访者撰写，作为数据毫无价值，且通常信息量也更低。在我们的红队测试框架中，一个通过强化学习训练的攻击者……（摘要原文在此处截断）

    arXiv:2612.09082v1 Announce Type: cross  Abstract: Open-ended questions once helped screen out survey bots that gave duplicative or nonsensical answers. Large language models (LLMs) can now give plausible answers. We show that the surviving human/LLM signal on short open-ends is largely respondent effort. Real respondents satisfice, giving short, low-effort answers under time pressure, so an LLM answer is caught for being richer and more on-topic than human answers. The detector measures effort through surface features such as punctuation, casing and stopword rate. A model given only these surface features nearly matches the full detector, so the detector's false positives fall on genuine humans by writing style, unequally, and for reasons unrelated to deception. An adaptive LLM evades this detector by satisficing; its answers, written by no respondent, are worthless as data, and usually less informative as well. In our red-team framework, an offender trained by reinforcement learning 
    
[^165]: 人物画像编码态度，人口属性编码特征：探测语言模型对调查受访者的内部表征

    Personas Encode Attitudes, Demographics Encode Attributes: Probing Language Model Representations of Survey Respondents

    [https://arxiv.org/abs/2612.09065](https://arxiv.org/abs/2612.09065)

    本文通过线性探针分析发现，人口属性使语言模型在隐藏状态中几乎完美地编码受访者的属性信息，而基于社交媒体构建的人物画像则能更好地编码其态度与观点（如意识形态立场和投票选择），从而解释了为何人物画像能让模型更准确地模拟受访者回答调查问卷。

    

    研究人员让大型语言模型以某个特定个人的身份回答调查问卷，向其提供的信息要么是此人的社会人口属性，要么是根据其社交媒体帖子构建的叙事性人物画像。先前的研究发现，模型使用人物画像时的回答比使用人口属性时更准确。为了理解其中的原因，我们探究每种输入分别使模型表征了什么。针对895名拥有自报告答案和Twitter账户的Ipsos调查受访者，我们向Gemma-3-27B模型提供他们的人口属性、根据其帖子撰写的人物画像，或两者兼有。我们训练线性探针从模型的隐藏状态中解码这些答案和属性。当给定人口属性时，探针几乎能完美地解码这些属性，而人物画像只能使其部分可解码。然而，在给定人口属性的情况下，意识形态立场和投票选择的平衡准确率分别达到0.65和0.62（随机水平为0.50）；相比之下，使用人物画像时，两者分别提升至0.74和0.72。

    arXiv:2612.09065v1 Announce Type: new  Abstract: Researchers ask a large language model to answer a survey as a particular person, giving it either the person's demographic attributes or a narrative persona built from the person's social media posts. Prior work finds models answer more accurately with the persona than with demographic attributes. To understand why, we ask what each makes the model represent. For 895 Ipsos survey respondents with self-reported answers and Twitter accounts, we give Gemma-3-27B their demographic attributes, a persona it wrote from their posts, or both. We train linear probes to decode these answers and attributes from its hidden states. Given the demographic attributes, the probes decode them almost perfectly, whereas the persona leaves them only partially decodable. With the demographic attributes, however, ideology and vote choice reach 0.65 and 0.62 balanced accuracy, against 0.50 by chance. With the persona, by contrast, they rise to 0.74 and 0.72. Lo
    
[^166]: 此刻可见，即刻定位：基于视觉-语言模型的时序定位

    Now You See It, Now you Ground It: Temporal Grounding with Vision-Language Models

    [https://arxiv.org/abs/2612.09057](https://arxiv.org/abs/2612.09057)

    提出GAM框架，通过在预训练视觉-语言模型中引入可学习时刻槽进行联合上下文建模，并结合IoU感知训练目标，将多模态理解与显式时序定位相结合，实现事件边界与帧级归属的并行预测。

    

    时序视频定位需要识别自然语言查询所描述事件的时间边界，包括同一事件的多次出现。现有方法要么基于分别提取的视频和语言特征来预测结构化的时间区间，要么利用预训练的视觉-语言模型（VLM）以自回归方式生成时间戳。这两种方式均未能将联合的多模态理解与显式的时序定位充分结合。我们提出了GAM（Ground Any Moment，定位任意时刻）框架，通过三项技术创新将预训练的视觉-语言模型转化为结构化的时序定位器。第一，可学习的时刻槽在预训练骨干网络内与视频和语言词元进行联合上下文建模，从而能够并行预测事件边界和帧级归属关系。第二，一种IoU感知的训练目标将边界监督、归属监督与定位质量监督相结合，并采用多尺度锚点引导的分配策略……

    arXiv:2612.09057v1 Announce Type: cross  Abstract: Temporal video grounding requires identifying the boundaries of events described by natural-language queries, including multiple occurrences of the same event. Existing approaches either predict structured intervals from separately extracted video and language features or leverage pretrained vision-language models (VLMs) to generate timestamps autoregressively. Neither fully combines joint multimodal understanding with explicit temporal localization. We introduce GAM (Ground Any Moment), a framework that turns pretrained VLMs into structured temporal grounders through three technical innovations. First, learnable moment slots are jointly contextualized with video and language tokens within the pretrained backbone, enabling parallel prediction of event boundaries and frame-level membership. Second, an IoU-aware training objective combines boundary, membership, and localization-quality supervision, while multi-scale anchor-guided assignm
    
[^167]: Saidzoda-CA-E5-Large：将哈萨克语、乌兹别克语和吉尔吉斯语添加到塔吉克语嵌入模型中的两种方法

    Saidzoda-CA-E5-Large: Two Ways to Add Kazakh, Uzbek and Kyrgyz to a Tajik Embedder

    [https://arxiv.org/abs/2612.09054](https://arxiv.org/abs/2612.09054)

    比较了“在塔吉克语模型上继续训练”与“在四种语言上从头训练”两种方法，发现两者在哈萨克语、乌兹别克语和吉尔吉斯语的检索效果上无显著差异，且都能保持原有塔吉克语性能。

    

    为了将塔吉克语文本嵌入模型扩展到哈萨克语、乌兹别克语和吉尔吉斯语，可以采用两种方式：一是继续在新的语言上训练塔吉克语模型，二是直接在全部四种语言上同时训练已发布的基础模型。我们在 multilingual-e5-large-instruct（560M）上对这两种方法进行了比较，起点是我们的 Saidzoda-Tajik-E5-Large：方案A在13.5万条哈萨克语、乌兹别克语和吉尔吉斯语语对上继续训练塔吉克语模型，同时加入四分之一的塔吉克语语对以及一半的英语和俄语回放数据（共214,904对，430步）；方案B则在相同的新语言语对上训练基础模型，并使用全部塔吉克语语对和回放数据（共370,140对，732步）。除了我们早期的EmbeddingGemma模型之外，据我们所知，此前尚无同时针对塔吉克语、哈萨克语、乌兹别克语和吉尔吉斯语进行训练和评估的检索嵌入模型。我们无法区分两种方案的效果：它们在全部14个测试集上的recall@10区间相互重叠，差异最多为0.9个百分点，且两者都保持了塔吉克语模型的塔吉克语分数；因此方案A达到了与方案B相同的水平。

    arXiv:2612.09054v1 Announce Type: new  Abstract: To extend a Tajik text embedder to Kazakh, Uzbek and Kyrgyz, one can continue training the Tajik model on the new languages, or train the released base model on all four languages at once. We compare the two on multilingual-e5-large-instruct (560M), starting from our Saidzoda-Tajik-E5-Large: arm A continues the Tajik model on 135,000 Kazakh, Uzbek and Kyrgyz pairs with a quarter of the Tajik pairs and half of the English and Russian replay (214,904 pairs, 430 steps), and arm B trains the base model on the same new pairs with all the Tajik and replay pairs (370,140 pairs, 732 steps). Apart from our own earlier EmbeddingGemma model, we know of no retrieval embedder trained and evaluated for Tajik, Kazakh, Uzbek and Kyrgyz together. We could not distinguish the two arms: their recall@10 intervals overlap on all 14 test sets and differ by at most 0.9 points, and both keep the Tajik scores of the Tajik model; so arm A reaches the same place i
    
[^168]: Dhīr：在TPU上从零预训练的主权紧凑型基础模型

    Dh\=ir: Sovereign Compact Foundation Models Pretrained from Scratch on TPUs

    [https://arxiv.org/abs/2612.09052](https://arxiv.org/abs/2612.09052)

    ZenteiQ发布Dhīr系列紧凑型基础模型（2B稠密模型与5B混合专家模型），据称是印度首批完全在TPU上从零预训练的十亿参数级生成式语言模型，面向工业、无网络和隐私敏感场景的边缘设备离线应用。

    

    我们提出Dhīr，这是由ZenteiQ公司从随机初始化开始预训练的紧凑型基础模型系列，专为工业、无网络和隐私敏感环境中边缘设备的离线使用而设计。Dhīr 2B是一个拥有20.3亿参数的稠密Transformer模型，Dhīr 5B是一个拥有50.9亿参数的混合专家模型，每个token激活其中17.9亿参数；两者均使用自研的13.1万词条分词器，支持英语和十种印度语言。从随机初始化、超过六万亿token的预训练，到中期训练、监督微调和强化学习，所有训练阶段均在印度的Google云张量处理单元（TPU）上运行，数据和模型检查点均保存在印度境内。据我们所知，这些是印度首批在TPU上从零开始预训练的十亿参数级生成式语言模型。我们记录了完整的训练技术栈：一套经过调优、模型FLOPs利用率达41.4%的JAX/MaxText训练方案……

    arXiv:2612.09052v1 Announce Type: cross  Abstract: We present Dh\=ir, a family of compact foundation models pretrained from random initialisation by ZenteiQ for offline use on edge devices in industrial, network-denied and privacy-sensitive settings. Dh\=ir 2B is a dense transformer with 2.03 billion parameters, and Dh\=ir 5B a mixture-of-experts model with 5.09 billion parameters, 1.79 billion of them active per token; both use an in-house 131k-entry tokenizer for English and ten Indian languages. Every training stage, from random initialisation through more than six trillion tokens of pretraining to mid-training, supervised fine-tuning and reinforcement learning, ran on Google Cloud Tensor Processing Units (TPUs) in India, with data and checkpoints held in India. To our knowledge, these are the first billion-parameter generative language models pretrained from scratch on TPUs in India. We document the complete training stack: a JAX/MaxText recipe tuned to 41.4% model FLOPs utilisatio
    
[^169]: 先承诺后探索：推理模型中的早期答案可解码性与推理链后期的因果影响减弱现象

    Commit Then Explore: Early Answer Decodability and Reduced Late-Chain Causal Influence in Reasoning Models

    [https://arxiv.org/abs/2612.09047](https://arxiv.org/abs/2612.09047)

    该论文发现推理模型在推理链早期（约10%处）内部表示即已稳定、答案在约18%处即可解码，此后的“探索”对最终答案的因果影响远小于早期（相差2-3倍），并将这一“先承诺后探索”模式验证为跨模型家族、跨任务普遍存在且随强化学习增强、非推理模型所不具备的现象。

    

    人们通常假设扩展的思维链推理会逐步完善模型的答案。我们发现了一种不同的模式：推理模型在早期就稳定了其内部表示，随后继续进行探索，但后续探索对最终答案的影响较小。在数学和科学基准测试中，DeepSeek-R1-7B的内部表示在推理链的中位数10%处即趋于稳定，而最终答案在18%时就可被解码出来。推理后期的激活特征越来越多样化，然而在相同激活质量条件下，干扰早期特征改变最终答案的频率是干扰后期特征的2-3倍，且使答案对数概率的偏移幅度达到1.5-4.6倍。我们将这种模式称为“先承诺后探索”（commit then explore）。这一承诺签名在三个模型家族中均具有泛化性，同样适用于编程和其他推理任务，并在强化学习过程中不断增强，而在测试的非推理基线模型中不存在。利用这些信号，一个自适应监控器（摘要在此处截断）……

    arXiv:2612.09047v1 Announce Type: cross  Abstract: Extended chain-of-thought reasoning is often assumed to gradually refine a model's answer. We find a different pattern: reasoning models stabilize their internal representations early, then continue exploring with less influence on the final answer. In DeepSeek-R1-7B on math and science benchmarks, internal representations stabilize at a median 10% of the reasoning chain, and the eventual answer becomes decodable by 18%. Later reasoning activates increasingly diverse features, yet disrupting early features changes the final answer 2--3 times more often than disrupting later ones and shifts its log-probability 1.5--4.6 times more under matched activation mass. We call this pattern commit then explore. The commit signature generalizes across three model families and to coding and other reasoning tasks, strengthens during reinforcement learning, and is absent in tested non-reasoning baselines. Using these signals, an adaptive monitor redu
    
[^170]: 从PDF钻井报告到可信数据库：基于传感器记录与工程师标注对本地语言模型的分阶段评估

    From PDF drilling reports to a trusted database: stage-by-stage evaluation of local language models against sensor records and engineer labels

    [https://arxiv.org/abs/2612.09022](https://arxiv.org/abs/2612.09022)

    该研究提出一条在8 GB显卡笔记本上运行小型开源模型的流水线，将FORGE地热井的钻井PDF报告逐级转换为可信数据库，并对照传感器记录和工程师盲标分阶段验证精度，591个字段总体正确率达92.9%。

    

    作业公司数十年的钻井知识保存在PDF报告中，然而大多数关于大语言模型（LLM）的研究都从已经结构化的数据出发，很少有研究衡量每个提取步骤的准确性。我们提出一条流水线，在配备8 GB显卡的笔记本电脑上，利用小型开源模型将犹他州FORGE三口地热井的公开钻井PDF报告转换为可查询的数据库，并将每个阶段与流水线之外生成的参考数据进行评分比对。固定版式表格和印刷代码通过单词位置读取，矢量图通过解析绘图读取，只有自由文本、可变版式和栅格图像才交给Qwen3-8B和Qwen2.5-VL-7B模型；随后由基于规则的层为每个数值给出可信度判定。在由钻井工程师盲标的六份报告中，591个字段中92.9%正确；由代码读取的套管表和泥浆表每个字段全部正确，而活动类别达到62.5%。与背后的传感器记录对比（原文摘要至此截断）……

    arXiv:2612.09022v1 Announce Type: new  Abstract: Operators keep decades of drilling knowledge in PDF reports, yet most studies of large language models (LLMs) start from data that are already structured, and few measure how accurate each extraction step is. We present a pipeline that turns public drilling PDFs from three Utah FORGE geothermal wells into a queryable database with small open models on a laptop with an 8 GB graphics card, and score every stage against a reference the pipeline did not produce. Fixed-layout tables and printed codes are read by word position, vector charts by parsing the drawing, and only free text, variable layouts and raster figures go to the Qwen3-8B and Qwen2.5-VL-7B models; a rule-based layer then gives each value a trust verdict. On six reports labelled blind by a drilling engineer, 92.9% of 591 fields were correct; casing and mud tables read by code were correct on every field, while the activity class reached 62.5%. Against the sensor records behind 
    
[^171]: Desi Agent：代码标注蒸馏使3B模型成为比其14B教师模型更安全的多语言银行客服代理

    Desi Agent: Code-Labelled Distillation Makes a 3B Model a Safer Multilingual Banking Agent than Its 14B Teacher

    [https://arxiv.org/abs/2612.09011](https://arxiv.org/abs/2612.09011)

    通过让代码生成并执行黄金工具调用、而14B教师模型仅撰写对话文本的蒸馏数据配方，将3B小模型训练成支持印地语、孟加拉语及混合语的多语言银行工具调用代理，任务成功率从45.9%升至97.7%、反超14B教师（67.5%），并将不安全账户操作降至接近零。

    

    印度银行的客户常用印地语和孟加拉语书写，或用本地文字或罗马拼音，并经常夹杂英语；他们还常常遗漏银行操作所需的账户标识符。我们使用AgentTune将Tiny Aya Global（3.35B）微调为一个支持英语、印地语、孟加拉语、印地英混合语（Hinglish）和孟加拉英混合语（Banglish）的工具调用客服代理，采用如下数据配方：每个黄金工具调用均由代码生成并针对模拟银行执行，而14B教师模型仅负责撰写客户话语和最终回复。在486个保留对话上，任务成功率从45.9%提升至97.7%，错误或未经请求的账户操作从20.8%降至1.8%；该3B学生模型甚至超过了其14B教师模型（67.5%）。随后我们对这一核心结果进行压力测试：来自另一模型家族的未见措辞（91.8%）、返回偏移值的银行（97.7%）、以及真实的BANKING77客户消息，并在此过程中发现并修复了一个接地失败问题（通过防护机制将执行的不安全操作从6.3%降至0.4%，加入接地示例后降至0.0%）。

    arXiv:2612.09011v1 Announce Type: new  Abstract: Customers of Indian banks write in Hindi and Bengali, in native script or romanized, and often mix in English; they also often omit the identifier a banking action needs. We fine-tune Tiny Aya Global (3.35B) into a tool-calling support agent for English, Hindi, Bengali, Hinglish and Banglish with AgentTune, using a data recipe in which every gold tool call comes from code and is executed against a mock bank, while a 14B teacher only writes the customer's words and the final reply. On 486 held-out conversations, task success rises from 45.9% to 97.7% and wrong or unrequested account actions fall from 20.8% to 1.8%; the 3B student beats its 14B teacher (67.5%). We then attack our own headline: unseen wording from another model family (91.8%), a bank returning shifted values (97.7%), real BANKING77 customer messages, where we find and close a grounding failure (executed unsafe actions 6.3% -> 0.4% with a guard, 0.0% once grounding examples 
    
[^172]: 缺失还是排序错误？采样求解器丢失正确答案的两种方式

    Missing or Misranked? Two Ways a Sampling Solver Loses Right Answers

    [https://arxiv.org/abs/2612.09009](https://arxiv.org/abs/2612.09009)

    通过对ARC-AGI-2参赛系统生成的候选答案库进行分析，论文发现采样求解器丢失正确答案的主要原因是“从未生成”（145个输出中缺失90个），而非“排序错误”（仅10个），因此即使完美的选择器也只能多答对约10题，提升性能的关键在于将算力投入到生成更多候选答案而非答案选择上。

    

    一个生成大量候选答案、但只提交其中少数答案的求解器，可能以两种方式丢失正确答案：要么从未生成它（缺失，missing），要么虽然生成了它，但它的排名低于被提交的答案（排序错误，misranked）。针对我们的ARC-AGI-2参赛方案——一个公开的Qwen3-4B测试时训练转换器（B0），并在最短的任务上接续使用Qwen3.8-27B——我们提出以下问题：哪种丢失方式占主导？这一结论在系统之外是否也成立？生成为何停止？选择机制能挽回什么？算力应该投向何处？该方案在公开排行榜上得分为34.31，将答案原样重新提交后为29.31。在一个离线候选库（“银行”）中，保存了两个模型为101个公开评估任务（145个测试输出）生成的全部候选答案；两个模型的直接合并为45个输出提交了正确网格，在10个输出上排序错误，在90个输出上完全缺失：一个完美的选择器最多只能增加10个正确答案，而要达到145个中的85%则需要124个。B0方案的五个公开候选池给出了类似的划分比例。在边际上，选择成为瓶颈……（原文在此截断）

    arXiv:2612.09009v1 Announce Type: new  Abstract: A solver that generates many candidate answers and submits a few can lose a right answer in two ways: it is never generated (missing), or it is generated and ranked below the answers submitted (misranked). We ask which dominates, whether that holds beyond our system, why generation stops, what selection can recover and where compute should go, for our ARC-AGI-2 entry: a public Qwen3-4B test-time-training transducer (B0) followed by Qwen3.8-27B on the shortest tasks. It scored 34.31 on the public leaderboard, and 29.31 resubmitted unchanged. On an offline store (the bank) of every candidate either model generated for 101 public evaluation tasks (145 test outputs), the direct merge of the two models submits the right grid for 45 outputs, misranks it for 10 and misses it for 90: a perfect selector would add at most 10, and 85% of the 145 would take 124. Five public pools of B0's recipe give a similar split. At the margin, selection binds: t
    
[^173]: 想法差距：为什么开源LLM智能体在陌生环境中失败

    The Idea Gap: Why Open LLM Agents Fail New Environments

    [https://arxiv.org/abs/2612.08999](https://arxiv.org/abs/2612.08999)

    本文提出“想法差距”的量化测量方法，通过对失败尝试的单变量重放实验揭示开源LLM智能体在ARC-AGI-3上的失败主要源于缺少关键想法而非缺乏上下文、工具或更大的模型，并找到了两个能提升通过率的杠杆手段。

    

    当语言模型智能体在未知任务上失败时，分数并不能说明缺少了什么：是上下文、工具、时间、世界模型、更大的模型，还是想法本身。我们在智能体自身的失败上对此进行测量：在ARC-AGI-3上（智能体必须通过自身操作学会一个未见过的游戏），我们重放最强开源智能体的35次关卡失败尝试，恢复其对话和代码，并在每次只改变一个因素的条件下继续运行，与未改变智能体的重复运行进行对比。“提供该关卡关键想法后的通过次数”减去“不提供时的通过次数”即为该智能体的想法差距，并用等长度的安慰剂干预进行校正。根据游戏源码编写并在引擎上验证的规则表明，在35次失败中有22次智能体掌握了游戏机制但缺少关键想法。上下文处理、修复操作、提示工程、推理力度、跨游戏经验库以及提供的世界模型工具都保持在未改变智能体的表现范围内；同系列更大的模型反而表现更差。两个杠杆手段在所有设置下都能提升通过次数，并且

    arXiv:2612.08999v1 Announce Type: new  Abstract: When a language-model agent fails an unseen task, the score does not say what was missing: context, tools, time, a world model, a larger model, or the idea. We measure it on the agent's own failures: on ARC-AGI-3, where an agent must learn an unseen game from its actions, we replay 35 failed level attempts of the strongest open agent, restore its conversation and code, and continue under one change at a time against repeated runs of the unchanged agent. Clears with the level's key idea supplied minus clears without it is the agent's idea gap, corrected with a same-length placebo. Rules written from the game source and checked on the engine show the mechanics right and the idea missing in 22 of 35 failures. Context handling, repairs, prompting, reasoning effort, a cross-game library and offered world-model tools stay inside the unchanged range; a larger model of the same family falls below it. Two levers move clears in every setting, and 
    
[^174]: 面向放射学报告生成的区域感知希尔伯特排序视觉Mamba

    Region-aware Hilbert-ordered Vision Mamba for radiology report generation

    [https://arxiv.org/abs/2612.08974](https://arxiv.org/abs/2612.08974)

    提出RA-HVM框架，以广义希尔伯特曲线排序的Vision Mamba主干以线性代价建模长程全局上下文，并结合冻结病灶检测器提供的区域证据进行区域增强，再经Q-Former生成视觉前缀供GPT-2解码，在IU X-Ray、MIMIC-CXR和CheXpert Plus上于多数语言指标达到最佳并与参考报告临床一致性更好。

    

    自动化放射学报告生成可以减轻放射科医生的工作负担，但只有当报告中的发现得到图像的支持时，报告才是有用的。大多数方法使用全局图像特征，常常遗漏细小的局灶性异常。我们提出RA-HVM，一个同时利用全局和区域图像证据的框架。Vision Mamba主干网络按照广义希尔伯特曲线的顺序编码图像块，使相邻图像块在序列中保持接近，并以线性代价建模长程上下文。冻结的病灶检测器提供候选区域，区域增强模块建模这些区域之间的关系。Q-Former将融合后的特征压缩为GPT-2解码器的视觉前缀。在IU X-Ray、MIMIC-CXR和CheXpert Plus数据集上，RA-HVM在大多数语言指标上取得了对比方法中的最佳分数。与在同一数据划分上重新训练的基线相比，它在临床指标上与参考报告具有更好的一致性……（摘要原文在此处截断）

    arXiv:2612.08974v1 Announce Type: cross  Abstract: Automated radiology report generation can reduce radiologists' workload, but a report is useful only if its findings are supported by the image. Most methods use global image features and often miss small, localized abnormalities. We propose RA-HVM, a framework that uses both global and regional image evidence. A Vision Mamba backbone encodes the image patches in the order of a generalized Hilbert curve, so that neighbouring patches stay close in the sequence and long-range context is modelled at linear cost. A frozen lesion detector provides candidate regions, and a Region Enhancement module models the relations between them. A Q-Former compresses the fused features into a visual prefix for a GPT-2 decoder. On IU X-Ray, MIMIC-CXR and CheXpert Plus, RA-HVM has the best score among the compared methods on most language metrics. Compared with a baseline retrained on the same split, it agrees better with the reference reports on clinical 
    
[^175]: 大语言模型引用的是它们能找到并读到的内容

    Large language models cite what they can find and read

    [https://arxiv.org/abs/2612.08965](https://arxiv.org/abs/2612.08965)

    本研究通过分析GPT-5.5与Claude撰写的政策简报及六个模型的选择实验证明，大语言模型倾向于引用其能找到并读到完整摘录的文献——不同模型对同一任务引用的文献重合率仅约4.6%，而仅隐去候选文献的原文摘录就会使其被选中率显著下降19.8至39.6个百分点。

    

    政策简报的参考文献列表为读者核查其论断提供了起点。那么大语言模型是如何选择要纳入哪些来源的呢？我们追踪了GPT-5.5和Claude Opus 4.8就欧盟委员会联合研究中心的20项任务所撰写的80份简报。在同一任务上，两个系统的参考文献列表平均仅有4.6%的引用来源重合。就单份简报而言，我们能与同一任务的专业文档相匹配的参考文献比例，GPT-5.5平均为13.3%，Claude平均为14.2%。随后，我们让六个模型在16个任务的每一项中从相同的十个候选来源中选出五个。在保持某候选文献的标题、网址、摘要片段及其余九个竞争候选不变的情况下，仅隐去其较长的原文摘录，就会使该候选在六个模型中的被选中率下降19.8至39.6个百分点。所有95%置信区间均不包含零。对于撰写简报的两个模型而言……

    arXiv:2612.08965v1 Announce Type: new  Abstract: The bibliography of a policy brief gives readers a starting point for checking its claims. How do large language models choose which sources to include? We traced 80 briefs written by GPT-5.5 and Claude Opus 4.8 on 20 tasks from the European Commission's Joint Research Centre. On the same task, the two systems' bibliographies shared, on average, only 4.6% of the sources that either cited. For an individual brief, the share of references that we could match from the professional document on the same task averaged 13.3% for GPT-5.5 and 14.2% for Claude. We then asked six models to choose five sources from the same ten candidates on each of sixteen tasks. Withholding one candidate's longer excerpt, while keeping its title, web address, snippet and nine competitors unchanged, lowered its selection rate by 19.8 to 39.6 percentage points across the six models. Every 95% confidence interval excluded zero. For the two models that wrote the brief
    
[^176]: 重写自己的草稿：文档级翻译中它何时有益以及为何有益

    Rewriting Your Own Draft: When and Why It Helps in Document-Level Translation

    [https://arxiv.org/abs/2612.08864](https://arxiv.org/abs/2612.08864)

    在文档级翻译中，重写句子级草稿的优势并非来自额外的解码过程，而是因为随着上下文增长，直接翻译性能显著退化而重写几乎不受影响。

    

    在没有外部错误反馈的情况下修改模型自身的输出通常是无效的（Huang et al., 2024），然而在文档级翻译中，对句子级草稿进行重写却优于直接翻译。这种优势究竟来自额外的解码过程，还是来自重写时所获得的上下文，仅凭单一上下文长度下的比较无法分辨。因此，我们将上下文数量作为实验变量，在来自两个系列的五个指令微调大语言模型上对这两种方法进行了比较。随着上下文的增长，直接翻译的性能不断退化，最强模型损失了4.50 COMET和7.47 BLEU，证实了一个已知效应（Peng et al., 2025），而重写方法几乎不受影响。在仅有句子本身而没有额外上下文的情况下，对最强模型而言两者差距可以忽略甚至为负，因此重写的优势来自于随着上下文增长性能退化更少，而非来自额外的解码过程。随着上下文的增加，重写会修改草稿中越来越大的部分……

    arXiv:2612.08864v1 Announce Type: new  Abstract: Revising a model's own output without external feedback on its errors is generally ineffective (Huang et al., 2024), yet in document-level translation rewriting a sentence-level draft outperforms direct translation. Whether this comes from the extra decoding pass or from the context the rewrite is given cannot be told from a comparison at a single context size. We therefore treat the amount of context as an experimental variable and compare the two formulations across five instruction-tuned LLMs from two families. Direct translation degrades as context grows, losing 4.50 COMET and 7.47 BLEU for the strongest model and confirming a known effect (Peng et al., 2025), while rewriting loses little. With no context beyond the sentence itself, the margin is negligible or negative for the strongest models, so its advantage comes from degrading less as context grows, not from the extra pass. Rewriting changes a growing share of the draft as more 
    
[^177]: 画布读取尾部：诊断并修复掩码扩散视觉语言模型在表格转LaTeX任务中的停止问题

    The Canvas Reads the Tail: Diagnosing and Fixing Stopping in Masked-Diffusion VLMs for Table-to-LaTeX

    [https://arxiv.org/abs/2612.08794](https://arxiv.org/abs/2612.08794)

    本文提出画布解耦尾部（CDT）数据准备方案，通过随机化填充长度消除了掩码扩散视觉语言模型在表格转LaTeX任务中因训练填充尾部分布导致的画布依赖停止偏差，使TEDS-Struct平均提升33.4分。

    

    掩码扩散视觉语言模型在预先分配的掩码token画布内生成回复，这使得终止行为对可用的生成空间高度敏感。我们在使用LLaDA-V进行表格转LaTeX生成任务中研究了这种敏感性，并将监督微调阶段使用的填充尾部分布确定为主要影响因素。研究发现，在第一次去噪步骤之前，预测终止中就已经存在强烈的画布依赖偏差。在300个验证表格上，描述性画布读取斜率从未经过任务特定微调的LLaDA-V的0.86，下降到短尾微调后的0.31，以及长尾微调后的0.04。我们提出了画布解耦尾部（CDT），这是一种简单的数据准备方案，能够在不修改模型架构或解码算法的情况下随机化填充长度。在三个训练种子上，CDT相比短尾基线平均将TEDS-Struct指标提升了33.4分（38.4、31.0……）

    arXiv:2612.08794v1 Announce Type: cross  Abstract: Masked-diffusion vision-language models generate responses within a preallocated canvas of mask tokens, making termination sensitive to the available generation space. We investigate this sensitivity in table-to-LaTeX generation with LLaDA-V and identify the padding-tail distribution used during supervised fine-tuning as a major factor. A strong canvas-dependent bias in predicted termination is already present before the first denoising step. Across 300 validation tables, the descriptive canvas readout slope decreases from 0.86 for LLaDA-V without task-specific fine-tuning to 0.31 with short-tail fine-tuning and 0.04 with long-tail fine-tuning. We introduce Canvas-Decoupled Tail (CDT), a simple data-preparation recipe that randomizes the padding extent without modifying the model architecture or decoding algorithm. Across three training seeds, CDT improves TEDS-Struct by an average of 33.4 points over a short-tail baseline (38.4, 31.0 
    
[^178]: 语言模型与社会的“社会-技术”对齐

    Socio-Technical Alignment of Language Models and Society

    [https://arxiv.org/abs/2612.08754](https://arxiv.org/abs/2612.08754)

    该论文以对齐的目标本身为研究对象，提出围绕价值观、框架与立场三个建构、以文化为变化维度的框架，并开发方法来分析人类社区中的社会建构以及在大语言模型中对其进行诱导与测量。

    

    语言模型如今已成为数亿人搜索、写作和学习的媒介，然而它们常常误判特定的人在特定情境下会认为什么是恰当的。让模型按照人们的期望行事，就是对齐问题，而其最困难之处在于期望并非普遍共享：在一个社区、文化或语言中被视为恰当的行为，在另一个社区、文化或语言中未必如此。以往的对齐研究大多聚焦于训练流程，而对其目标本身只作了宽泛的界定。本论文将这一目标本身作为研究对象，开发出分析人类社区中社会建构的方法，并在大语言模型中对其加以诱导和测量。论文提出了一个围绕三个相互关联的建构——价值观、框架与立场——组织起来的框架，并以文化作为这些建构发生变化的维度。在人类一侧，论文开发了能够在多语言维基百科语料中捕捉立场及其论证依据的分类器。

    arXiv:2612.08754v1 Announce Type: new  Abstract: Language models now mediate how hundreds of millions of people search, write, and learn, yet they routinely misjudge what a given person, in a given context, would consider appropriate. Making a model behave as people expect is the problem of alignment, and its hardest part is that expectations are not shared: what counts as appropriate in one community, culture, or language may not in another. Alignment research has largely focused on training procedures while leaving their target loosely specified. This thesis takes the target itself as its object of study, developing methods to analyse social constructs in human communities, and to induce and measure them in LLMs.   The thesis proposes a framework organised around three interrelated constructs, values, framing, and stance, with culture as the dimension along which each varies. On the human side, it develops classifiers that capture stance and its justification in multilingual Wikipedi
    
[^179]: 使用领域自适应语言模型对临床试验的结果报告偏倚与安全信号进行自动化评估

    Automated assessment of outcome reporting bias and safety signals across clinical trials using a domain-adapted language model

    [https://arxiv.org/abs/2612.08747](https://arxiv.org/abs/2612.08747)

    本研究通过35万余条临床试验注册与文献数据训练出领域自适应推理语言模型CTLlama，实现了对临床试验结果报告偏倚和安全信号的自动化、规模化评估，其性能达到或超越GPT-4o等通用大模型。

    

    临床试验中的结果报告偏倚和不完整的安全性报告可能扭曲系统综述的结论并延迟对潜在危害的识别，但目前的评估方法是手动进行、依赖专家、小规模且回顾性的。我们通过持续预训练、监督微调和强化学习，基于358,870条ClinicalTrials.gov注册记录及其关联的发表文献，开发了CTLlama——一个领域自适应的推理语言模型，并在三个元研究任务上将其与GPT-4o、Llama-3.1-8B-Instruct和XGBoost基线进行了比较评估。在检测注册版本之间的结局指标变化方面（100对专家标注数据），CTLlama（微平均F1为0.78，95% CI 0.72-0.83）优于Llama-3.1-8B-Instruct（0.70，0.64-0.74；p < 0.001），并与GPT-4o表现相当（0.73，0.68-0.78；p = 0.27）。在检测注册记录与发表摘要之间的结局变化方面（104对标注数据），CTLlama（0.75，0.69-0.80）优于……（摘要原文在此处被截断）

    arXiv:2612.08747v1 Announce Type: new  Abstract: Outcome reporting bias and incomplete safety reporting in clinical trials can distort systematic reviews and delay identification of potential harms, but current assessment is manual, expert-dependent, small-scale, and retrospective. We developed CTLlama, a domain-adapted reasoning language model, through continual pre-training, supervised fine-tuning, and reinforcement learning on 358,870 ClinicalTrials.gov registrations and linked publications, and evaluated it against GPT-4o, Llama-3.1-8B-Instruct, and an XGBoost baseline on three meta-research tasks. For detecting outcome changes between registration versions (100 expert-annotated pairs), CTLlama (micro-F1 0.78, 95% CI 0.72-0.83) outperformed Llama-3.1-8B-Instruct (0.70, 0.64-0.74; p < 0.001) and was comparable to GPT-4o (0.73, 0.68-0.78; p = 0.27). For detecting outcome changes between registrations and published abstracts (104 labelled pairs), CTLlama (0.75, 0.69-0.80) outperformed
    
[^180]: Solar Delta 注意力：面向分块 Delta 规则线性注意力的通道分组衰减门

    Solar Delta Attention: Channel-Grouped Decay Gates for Chunkwise Delta-Rule Linear Attention

    [https://arxiv.org/abs/2612.08728](https://arxiv.org/abs/2612.08728)

    提出 Solar Delta Attention（SDA），以通道分组的衰减门在逐头门控与逐通道门控之间取得平衡，无需衰减下限或易溢出的预处理即可保持分块 Delta 规则线性注意力完全由 GEMM 高效计算，兼得细粒度衰减与高计算效率。

    

    近期的线性注意力模型将过去的上下文存储在一个固定大小的状态中，并由一个衰减门设定每一步保留状态的比例。在像 Gated DeltaNet（GDN）那样每个头仅使用一个门的情况下，每个分块的注意力矩阵计算起来很快：矩阵乘法（GEMM）给出查询-键的点积，而衰减（对所有通道都相同）则单独施加。Kimi Delta Attention（KDA）将衰减门的分辨率提升到每个键通道一个门，据报道在相同设置下性能优于 GDN。然而，当衰减在不同通道之间存在差异时（如 KDA 那样），GEMM 需要预先将衰减乘入输入中，而这一步可能发生溢出，因此现有实现对矩阵的一部分采用逐元素方式计算。Kimi K3 通过对每步衰减设置下限，将这部分也转移到 GEMM 中，从而限制了状态在单步内可衰减的幅度。我们提出 Solar Delta Attention（SDA），不采用下限的方式，而是降低……（原文摘要在此处被截断）

    arXiv:2612.08728v1 Announce Type: new  Abstract: Recent linear attention models store past context in a fixed-size state, and a decay gate sets the fraction of the state retained at each step. With one gate per head, as in Gated DeltaNet (GDN), each chunk's attention matrix is fast to compute: matrix multiplication (GEMM) gives the query-key dot product, and the decay, which is the same for all channels, is applied separately. Kimi Delta Attention (KDA) raises the resolution of the decay gate to one per key channel and is reported to outperform GDN in the same setup. However, when the decay differs across channels, as in KDA, GEMM requires multiplying it into the inputs in advance, a step that can overflow, so existing implementations compute part of the matrix elementwise. Kimi K3 moves even this part to GEMM by placing a lower bound on the per-step decay, limiting how much the state can decay in one step. Instead of a bound, we propose Solar Delta Attention (SDA), which lowers the de
    
[^181]: 读写：测试自然语言作为拒答行为的因果通道

    Reading and Writing: Testing Natural Language as a Causal Channel for Refusal

    [https://arxiv.org/abs/2612.08720](https://arxiv.org/abs/2612.08720)

    本研究验证了自然语言可充当因果通道：通过自然语言自编码器的写回机制，人工撰写或由NLA读取构建的句子方向能在大模型第20-21层显著改变安全拒答行为，且不损害任务性能。

    

    自然语言自编码器能够将模型内部激活转化为流利的英语，但先前的审计表明，流利性并不能保证忠实性。我们评估了一种继承的写回通道作为因果检验方法：通过NLA重构器编码相互对比的英文描述，注入二者的差异向量，并在匹配的对照条件下测试其对拒答行为的影响。在Qwen2.5-7B-Instruct模型上，两句人工撰写的句子在第20层（中位 ρ = +0.612）和第21层（+0.412，零退化输出）显著改变了拒答行为，而安慰剂和ActAdd的效应读数为+0.000。将基于NLA自身读取所构建的方向写回同样能改变拒答（+0.756，而打乱标签时为+0.000），且在拒答下降之处，两个方向均保持了匹配的GSM8K任务准确率。注入这对写入句子使输出监视器漏检的含糊回复的拒答率从38%提升至70%，并且我们的控制条件用子空间内抽样取代了各向同性随机向量。

    arXiv:2612.08720v1 Announce Type: cross  Abstract: Natural Language Autoencoders (NLAs) translate internal activations into fluent English, yet prior audits show that fluency does not guarantee faithfulness. We evaluate an inherited write-back channel as a causal check by encoding contrasting English descriptions through the NLA reconstructor, injecting their difference, and testing refusal against matched controls. On Qwen2.5-7B-Instruct, two human-authored sentences move refusal at layer 20 (median $\rho = +0.612$) and layer 21 ($+0.412$, zero degenerate outputs), whereas placebos and ActAdd read $+0.000$. Writing back a direction built from the NLA's own readings also moves refusal ($+0.756$ versus $+0.000$ with shuffled labels), and both directions preserve matched GSM8K accuracy where refusal drops. Injecting the written pair raises refusal from 38% to 70% on hedged replies missed by an output monitor, and our controls replace isotropic random vectors with in-subspace draws. Aggre
    
[^182]: 后训练中有多少可以被一个输入所替代？

    How Much of Post-Training Is an Input?

    [https://arxiv.org/abs/2612.08718](https://arxiv.org/abs/2612.08718)

    该论文提出用 KL 散度闭合比例来量化“后训练阶段能被单个输入替代多少”，发现任何文本输入几乎无法复现 SFT→DPO 阶段的效果，而仅十六个学习得到的输入向量就能闭合其大部分 KL 散度，并在 AlpacaEval、数学基准和 IFEval 上接近甚至达到真实 DPO 的性能。

    

    提示词中的一句话就能完全改变语言模型的输出。那么一个真实的后训练阶段 P → T 是否也能被写成一个输入给 P？我们在分布内对此进行测量，即计算输入 c 在 T 对保留提示（held-out prompts）自身响应上所能闭合的该阶段 KL 散度的比例，R(c) = 1 - KL(T ‖ P_c) / KL(T ‖ P)。在 OLMo 2（1B、32B）和 Tülu 3（8B）的 SFT→DPO 阶段上，我们尝试的所有文本在来自 DPO 训练池的提示上闭合的 KL 散度都不超过 0.02：手工编写和模型生成的描述、从 96 个搜索出的提示中选出的最佳者、梯度优化的 token 以及演示样例全部失败，即使在某些提示能部分推动基准分数提升的情况下也是如此。十六个学习得到的输入向量则能闭合 0.64–0.67；在 8B 模型上，它们达到了真实 DPO 的 AlpacaEval 奖励及其 GSM8K 和 MATH-500 准确率，并闭合了超过一半的 IFEval 差距；在 32B 模型上，它们在两个数学基准上均达到了与真实 DPO 相同的准确率。作为对照，我们构建了……（原文摘要在此截断）

    arXiv:2612.08718v1 Announce Type: new  Abstract: A sentence in the prompt can change a language model's output completely. Could a real post-training stage $P \to T$ also be written as an input to $P$? We measure this in distribution, as the share of the stage's KL divergence that an input $c$ closes on $T$'s own responses to held-out prompts, $R(c) = 1 - \mathrm{KL}(T \| P_c) / \mathrm{KL}(T \| P)$. On the SFT$\to$DPO stage of OLMo 2 (1B, 32B) and T\"ulu 3 (8B), no text we tried closes more than 0.02 of it on prompts from the DPO training pool: hand-written and model-written descriptions, the best of 96 searched prompts, gradient-optimized tokens, and demonstrations all fail, even where a prompt moves benchmark scores part of the way. Sixteen learned input vectors close 0.64-0.67; at 8B they reach real DPO's AlpacaEval reward and its GSM8K and MATH-500 accuracy, and close over half of the IFEval gap. At 32B they reach its accuracy on both math benchmarks. As a control, we build stages
    
[^183]: VeriLing：一个具有形式化验证核心的语言学测量框架

    VeriLing: A Linguistic Measurement Framework with a Formally Verified Core

    [https://arxiv.org/abs/2612.08710](https://arxiv.org/abs/2612.08710)

    该论文提出VERILING框架，以Lean形式化验证的核心为六类语言结构提供可执行测量规范，并对测量规则的结构有效性、计数距离界限和评分不变量给出机器验证保证。

    

    理解一段较长的AI回答的细节，涉及预测词语组合、整合句法依存关系，以及恢复被压缩的关系与含义。语言学研究已经识别出与这些处理需求相关的具体现象，而对这些现象进行测量需要对输入表示、结构边界、语义分类和计数单位做出决策。我们提出了VERILING，一个具有形式化验证核心的语言学测量框架。该框架为六个结构类别族提供了可执行的规范：罕见组合、长距离依存、宾语关系从句、堆叠名词、名词派生动词，以及无生命主语搭配有生命动词的结构。Python负责提供经过解析和分类的语言事实；Lean则执行选择、测量和评分规则，并对结构有效性、计数与距离界限以及评分不变量提供机器验证的保证。此外，框架还包含事件语义相关内容（原文摘要在此处截断）。

    arXiv:2612.08710v1 Announce Type: cross  Abstract: Understanding the details of an extended AI answer involves predicting word combinations, integrating syntactic dependencies, and recovering compressed relations and meanings. Linguistic research identifies concrete phenomena associated with these processing demands. Measuring them requires decisions about input representations, construction boundaries, semantic classifications, and counting units. We introduce VERILING, a linguistic measurement framework with a formally verified core. The framework gives executable specifi- cations for six construction families: rare combinations, long dependencies, object relative clauses, stacked nouns, denominal verbs, and inanimate subjects with animate verbs. Python supplies parsed and classified facts; Lean executes selection, measurement, and scoring rules, with machine-checked guarantees for structural validity, count and distance bounds, and scoring invariants. An additional event semantics s
    
[^184]: FoundationLoc：面向AI文本定位的异构基础模型决策锚定输出空间融合方法

    FoundationLoc: Decision-Anchored Output-Space Fusion of Heterogeneous Foundations for AI-Text Localization

    [https://arxiv.org/abs/2612.08630](https://arxiv.org/abs/2612.08630)

    FoundationLoc通过将冻结的语义句子决策作为输出锚点，并以加性修正方式融合因果语言模型的token级生成证据（无需token级对齐），实现了高性能且跨领域泛化能力强的AI文本句子级定位。

    

    AI文本定位需要将语义层面的句子决策与token级别的生成证据相结合，尽管这两种信号使用不同的表示形式和分辨率。FoundationLoc将冻结的语义句子logit保留为输出锚点，并从因果语言模型产生的困惑度（surprisal）、熵和排名轨迹中学习上下文相关的加性修正。这些轨迹保持在因果模型的原生token网格上，直至确定性地池化为句子单元；基础模型之间无需进行token到token的对齐。通过对残差头进行零初始化，初始区域logit等于语义logit，同时共享上下文还能预测边界。在VisualNews数据集上，FoundationLoc达到0.8947的句子AP，比有序深度隐藏融合方法提升了0.0151 AP（95%置信区间：0.0129至0.0173）。在未对目标领域进行拟合的情况下，预先设定的AdaLoc-Qwen配置在科学领域DAGPap24基准上达到0.8230 AP（原文摘要在此处截断）。

    arXiv:2612.08630v1 Announce Type: cross  Abstract: AI-text localization must combine a semantic sentence decision with token-level generation evidence, although the two signals use different representations and resolutions. FoundationLoc keeps a frozen semantic sentence logit as the output anchor and learns a contextual additive correction from surprisal, entropy, and rank traces produced by a causal language model. The traces stay on the causal model's native token grid until deterministic pooling to sentence units; no token-to-token alignment between foundations is required. Zero-initializing the residual head makes the initial region logit equal to the semantic logit, while shared context also predicts boundaries. On VisualNews, FoundationLoc reaches 0.8947 sentence AP, improving ordered-depth hidden fusion by 0.0151 AP (95% CI: 0.0129 to 0.0173). Without fitting on the target domain, the pre-specified AdaLoc-Qwen configuration reaches 0.8230 AP on the scientific-domain DAGPap24 ben
    
[^185]: DAPC：面向长上下文Transformer推理的基于去偏注意力的高效提示压缩

    DAPC: Efficient Prompt Compression with Debiased Attention for Long-Context Transformer Inference

    [https://arxiv.org/abs/2612.08622](https://arxiv.org/abs/2612.08622)

    该论文提出了免训练的DAPC提示压缩框架，通过对比式的去偏注意力机制修正注意力分数对位置和局部结构的偏置以及短语碎片化问题，从而在保留关键token的同时实现高效的长上下文LLM推理。

    

    长上下文场景下的大语言模型（LLM）推理会带来巨大的延迟和内存开销。基于注意力的提示压缩提供了一种免训练的解决方案，通过保留具有高注意力分数的token来实现压缩。然而，这种方法隐含地假设注意力分数能够忠实地反映token的重要性。通过受控实验，我们识别出两种违背该假设的失效模式。第一，注意力分数强烈偏向于因位置或局部结构而受到青睐的token。第二，同一短语中的token未被平等对待，从而导致短语碎片化。进一步分析揭示了与位置和token内在属性相关的大量与查询无关的注意力差异。基于这些观察，我们提出了去偏注意力提示压缩（DAPC），这是一个解决上述两种失效模式的免训练框架。第一个组件为对比式……（原文摘要在此处截断）

    arXiv:2612.08622v1 Announce Type: cross  Abstract: Long-context inference with large language models (LLMs) incurs substantial latency and memory costs. Attention-based prompt compression offers a training-free solution by retaining tokens with high attention scores. However, it implicitly assumes that attention scores faithfully reflect token importance. Through controlled experiments, we identify two failure modes that violate this assumption. First, attention scores are strongly biased toward tokens favored by position or local structure. Second, tokens in the same phrase are not treated equally, which causes phrase fragmentation. Further analysis reveals substantial query-agnostic attention variation associated with position and intrinsic token properties. Based on these observations, we propose \textbf{D}ebiased \textbf{A}ttention-based \textbf{P}rompt \textbf{C}ompression (\textbf{DAPC}), a training-free framework that addresses both failure modes. The first component, Contrast-b
    
[^186]: 数字奇普语料库中的平行账簿与受损符号：跨711条记录检测博物馆间配对奇普与暗染断绳偏差

    Parallel Ledgers and Damaged Signs in a Digital Khipu Corpus: Detecting Inter-Museum Paired Khipus and Dark-Dye Breakage Bias Across 711 Records

    [https://arxiv.org/abs/2612.08613](https://arxiv.org/abs/2612.08613)

    该研究将顺序不变的Smith-Waterman序列比对与零假设语料库校准相结合，在711份数字奇普记录中统计显著地自动识别出18组跨博物馆平行配对（包括此前未被发现的柏林三件套），并揭示了深色染绳更易断裂从而导致转录符号系统性缺失的偏差。

    

    印加结绳记录（奇普）既被作为记账工具来研究，也被视为一种候选的非字母文字系统。基于语料库的研究依赖于在不同实物之间寻找平行段落，并理解材料损伤如何使符号在数字转录中变成缺失或误导性的条目。本探索性研究（v1.0.9）使用了开放奇普库（Open Khipu Repository, OKR v2.1.0；619件标本）和奇普田野指南（Khipu Field Guide, KFG；711份绳级工作簿）。首先，对405个合格奇普（9,114个候选对）进行顺序不变、无滞后限制的Smith-Waterman扫描，并以1,000个结构化“列-块”零假设语料库进行校准，在12个族中返回18个命中（P(n_hits ≥ 18) ≤ 0.001；预期FDR约5.6%）。该方法恢复了此前已发表的利马-哥德堡配对，并标记出两个未被标注为重复的候选族：一套三件的柏林组合（KH0192 / KH0470 / KH0469；SW = 226 和 99），其中两件较小的棉制奇普插入了21/2……（原文摘要在此处截断）

    arXiv:2612.08613v1 Announce Type: new  Abstract: Inka knotted-cord records (khipus) are studied as accounting devices and as a candidate non-alphabetic notation. Corpus-based work depends on finding parallel passages across separate physical objects and on understanding how material damage turns signs into missing or misleading entries in digital transcriptions. This exploratory study (v1.0.9) uses the Open Khipu Repository (OKR v2.1.0; 619 specimens) and the Khipu Field Guide (KFG; 711 cord-level workbooks). First, an order-invariant, unrestricted-lag Smith-Waterman sweep over 405 eligible khipus (9,114 candidate pairs), calibrated against 1,000 structured column-and-block null corpora, returns 18 hits in 12 families (P(n_hits >= 18) <= 0.001; expected FDR about 5.6%). It recovers a published Lima-Goteborg pair and flags two candidate families not marked as duplicates: a three-piece Berlin set (KH0192 / KH0470 / KH0469; SW = 226 and 99), in which both smaller cotton khipus insert 21/2
    
[^187]: PAGORAG：面向电信领域的溯源感知图RAG与测试时自适应框架

    PAGORAG: Provenance-Aware Graph RAG with Test-Time Adaptation for Telecommunications

    [https://arxiv.org/abs/2612.08561](https://arxiv.org/abs/2612.08561)

    该论文提出了PAGORAG框架，通过构建富含溯源信息的知识图谱和测试时自适应推理机制，为电信领域生成可追溯、可归因且符合披露政策的问答答案，并支持可审计数据集的构建。

    

    电信应用日益依赖问答（QA）系统来进行标准解读、故障排查和运营支持。在这些场景中，答案必须正确、可归因且符合披露政策。我们提出了溯源感知的图导向检索增强生成框架（PAGORAG），用于基于电信语料库开展具有溯源依据的问答。PAGORAG构建了富含溯源信息的知识图谱，检索符合政策要求的查询子图并对齐证据片段，从而生成可追溯到具体来源的答案。该框架通过将问题、答案、引用、图路径和难度元数据打包成可审计的记录，既支持直接问答，也支持数据集构建。此外，该框架采用了测试时自适应推理（TTAR），能够根据不确定性、预测的证据覆盖率以及图结构信号来动态调整推理和检索深度，而无需更新模型权重。在f……（原文摘要在此处被截断）

    arXiv:2612.08561v1 Announce Type: new  Abstract: Telecommunications applications increasingly rely on question answering (QA) for standards interpretation, troubleshooting, and operational support. In these settings, answers must be correct, attributable, and compliant with disclosure policy. We present Provenance-Aware Graph-Oriented Retrieval-Augmented Generation (PAGORAG), a framework for provenance-grounded QA from telecom corpora. PAGORAG constructs a provenance-rich knowledge graph, retrieves policy-valid query subgraphs with aligned evidence spans, and generates answers traceable to concrete sources. It supports direct answering and dataset construction by packaging questions, answers, citations, graph paths, and difficulty metadata into auditable records. The framework further adopts test-time adaptive reasoning (TTAR), which adjusts reasoning and retrieval depth from uncertainty, predicted evidence coverage, and graph-structure signals without updating model weights. Under a f
    
[^188]: 面向连续扩散语言模型的文本表示

    Representing Text for Continuous Diffusion Language Models

    [https://arxiv.org/abs/2612.08555](https://arxiv.org/abs/2612.08555)

    本文系统综述了连续扩散语言模型中的三类文本表示方法（词元对齐特征、词表索引/比特位、片段级潜在表示），并指出仅凭精确重建文本并不保证适合生成，为表示选择及其设计权衡提供了聚焦分析。

    

    连续扩散语言模型（DLM）通过更新连续状态并从中恢复离散词元来生成文本。表示方式的选择决定了被生成的对象，并塑造了模型的训练、文本恢复、生成能力和计算成本。现有综述仅在更广泛的扩散式语言生成评述中涉及表示方法，因此有必要对这些选择及其设计影响进行专门论述。我们调研了词元对齐的特征表示、基于词表索引和比特位的表示，以及片段级的潜在表示这三类表示家族。针对每一类，我们考察了表示的构建方式、如何融入训练、如何进行生成以及如何解码为文本。我们综合已发表的分析和实验证据，归纳出反复出现的特性与权衡。所审查的证据表明，仅凭精确的文本重建并不足以保证其适用于生成，……

    arXiv:2612.08555v1 Announce Type: new  Abstract: Continuous diffusion language models (DLMs) generate text by updating continuous states and recovering discrete tokens from them. Representation choice determines the objects being generated and shapes model training, text recovery, generation capabilities, and computational cost. Existing surveys cover representations within broader reviews of diffusion-based language generation, motivating a focused account of these choices and their design implications. We survey token-aligned feature representations, vocabulary-indexed and bitwise representations, and span-level latent representations. For each family, we examine how representations are constructed, incorporated into training, generated, and decoded into text. We synthesize published analyses and experimental evidence to identify recurring characteristics and trade-offs. The reviewed evidence shows that accurate reconstruction alone does not ensure suitability for generation, while c
    
[^189]: FinAuditor：一个用于评估财务决策可信度与报告质量的主动式可追溯审计器

    FinAuditor: A Proactive Traceable Auditor for Assessing Financial Decision Credibility and Report Quality

    [https://arxiv.org/abs/2612.08550](https://arxiv.org/abs/2612.08550)

    FinAuditor将财务报告评估从被动的文本评分转变为主动的、工具增强的过程验证，通过可追溯的证据链显著提升了评估投资报告质量的准确性。

    

    “LLM即裁判”（LLM-as-a-Judge）被广泛应用于财务报告评估，但它通常缺乏主动的证据搜寻和可追溯的决策过程。我们提出了FinAuditor，这是一个智能体式（agentic）审计器，它将财务报告评估重新定义为一个主动的、工具增强的过程验证，而非被动的文本评分，并为验证过程中检索或计算的证据提供结构化的追踪记录。给定一份投资报告，它通过在三种工具接口上进行推理循环来工作：对财报电话会议记录进行语义搜索、使用沙盒代码解释器进行历史价格分析，以及通过网络搜索获取补充性外部背景信息。它会产出结构化的判定结果，指明每一条建议是否有证据支撑，并基于评分规则（rubric）在五个维度上给出质量评分。我们在Earnings2Insights基准上，对五种LLM骨干模型进行了系统性评估。对于所有五种模型，FinAuditor都取得了更高的Spearman相关系数……

    arXiv:2612.08550v1 Announce Type: new  Abstract: LLM-as-a-Judge is widely used for financial report assessment, but it often lacks proactive evidence seeking and traceable decision-making. We introduce FinAuditor, an agentic auditor that reframes financial report assessment as a proactive, tool-augmented process verification, rather than passive text scoring, with structured trails for evidence retrieved or computed during verification. Given an investment report, it employs a reasoning loop over three tool interfaces: semantic search over earnings-call transcripts, a sandboxed code interpreter for historical-price analysis, and web search for supplementary external context. It produces structured verdicts indicating whether each recommendation is evidence-grounded, along with rubric-based quality scores across five dimensions. We conduct a systematic evaluation on the Earnings2Insights benchmark across five LLM backbones. For all five, FinAuditor yields a higher Spearman correlation w
    
[^190]: UDGames v1：基于通用依存关系验证用户与LLM生成文本的语法的低资源语言学习游戏框架

    UDGames v1: Verifying the Grammar of User and LLM-Generated Text with Universal Dependencies for Low-Resource Language-Learning Games

    [https://arxiv.org/abs/2612.08544](https://arxiv.org/abs/2612.08544)

    该论文提出了开源框架UDGames v1，以通用依存关系作为统一验证层，通过规则库对LLM生成和玩家文本进行语法校验，并发布了基于虚幻引擎5的开源语言学习游戏UDTelephone作为应用示例。

    

    大语言模型在高资源语言中表现出流畅的语言能力，但在低资源语言中语言可靠性不足，这限制了依赖正确语法的应用。我们提出了UDGames v1，一个开源框架，它使用通用依存关系作为统一层来验证LLM生成的文本和玩家文本。文本被解析为UD，并通过一个规则库进行检查，该规则库涵盖UPOS词性标签、形态学、依存关系和词典。规则的编写结合了模式挖掘、语法参考资料以及对最小对立对的错误分析。我们贡献了一个模块化、可扩展的API，可以轻松添加更多语言。此外，我们通过UDTelephone展示了UDGames框架，这是一款基于虚幻引擎5开发的语言学习游戏，我们将其作为开源工具发布。UDTelephone将用自然语言获取和返回信息的过程游戏化。语言学习功能通过集成的词库、按UPOS进行颜色编码的单词以及积分系统来实现。

    arXiv:2612.08544v1 Announce Type: cross  Abstract: LLMs are fluent in high-resource languages but linguistically unreliable in low-resource ones, which limits applications that depend on correct grammar. We present UDGames v1, an open-source framework that uses Universal Dependencies (UD) as a common layer for verifying LLM-generated and player text. Text is parsed to UD and checked by a rule bank over UPOS tags, morphology, dependency relations and a lexicon. Rules are written from a mixture of pattern mining, grammar references and error analysis on minimal pairs. We contribute a modular, extensible API that allows for additional languages to be added with ease. Additionally, we demonstrate the UDGames framework with UDTelephone, an Unreal Engine 5 language-learning game that we release as an open-source tool. UDTelephone gamifies fetching and returning information in natural language. Language learning is enabled through an integrated word bank, colour-coded words by UPOS and a poin
    
[^191]: HalluFDB：面向全双工模型的幻觉与交互行为基准测试

    HalluFDB: Benchmarking Hallucinations and Interactive Behavior in Full-Duplex Models

    [https://arxiv.org/abs/2612.08536](https://arxiv.org/abs/2612.08536)

    该论文提出了首个针对全双工语音对话模型的中英双语幻觉基准 HalluFDB，通过将转录与交互时间轴对齐的评估框架，系统揭示了现有模型在对抗条件下会对未听到的内容编造回应并存在交互时机把控不当的问题。

    

    全双工语音对话模型能够同时听和说，并在传统问答任务上表现良好。然而，这些模型在对抗性条件下的幻觉与交互行为仍缺乏充分研究，因为模型可能遵循轮次交替规则，却对未听到的事件或未说出的内容编造说法。本文提出了 HalluFDB，一个中英双语基准，涵盖四大类别（即语义内容、声学感知、交互行为和安全性），包含16个子类别和2,000个样本。每种语言包含500组攻击-对照对，用于衡量幻觉率和对照准确率。我们的评估框架将转录文本与交互时间轴对齐，依据模型说话时可获得的证据对其内容进行判断，并独立检验模型是否在恰当时机说话、停止或保持沉默。我们在 HalluFDB 上评估了10个模型，包括6个开源模型和4个闭源模型。

    arXiv:2612.08536v1 Announce Type: cross  Abstract: Full-duplex spoken dialogue models can listen and speak simultaneously and perform well on conventional question answering. However, their hallucinations and interactive behavior under adversarial conditions remain underexplored, as models may follow turn-taking rules yet fabricate claims about unheard events or unspoken content. In this paper, we introduce HalluFDB, an English-Chinese benchmark covering four categories, i.e., semantic content, acoustic perception, interaction behavior, and safety, with 16 subcategories and 2,000 samples. Each language contains 500 attack-control pairs to measure hallucination rates and control accuracy. Our evaluation framework aligns transcripts with interaction timelines, judges content against evidence available when the model speaks, and independently checks whether the model speaks, stops, or stays silent at appropriate times. We evaluate 10 models on HalluFDB, including six open-source and four 
    
[^192]: XFLT：探索生成跨语言事实性有据长文本的技术

    XFLT: Exploring Techniques for Generating Cross Lingual Factually Grounded Long Text

    [https://arxiv.org/abs/2612.08513](https://arxiv.org/abs/2612.08513)

    该论文提出了跨语言事实到长文本生成这一新任务XFLT，并贡献了包含超过64,000条样本的新数据集XLALIGN，以应对模型幻觉、训练数据匮乏和跨语言评估指标缺失三大挑战。

    

    多种业务场景需要从结构化输入数据自动生成描述性的、人类可读的长文本，其中源语言通常是高资源语言，目标语言是低资源或中等资源语言。我们将跨语言事实到长文本生成（XFLT）定义为一个新颖的自然语言生成（NLG）任务，该任务涉及从源语言的结构化输入数据（如事实三元组）生成目标语言的描述性、人类可读的长文本。XFLT 具有挑战性，原因在于： 最先进的 NLG 模型存在幻觉问题， 缺乏高质量的训练数据， 缺乏合适的跨语言 NLG 评估指标。遗憾的是，以往的工作聚焦于不同的相关问题设定（跨语言事实到短文本，或单语图到文本），并且没有针对幻觉问题做出任何处理。在本文中，我们贡献了一个新颖的数据集 XLALIGN，包含超过 64,0（条样本）。

    arXiv:2612.08513v1 Announce Type: new  Abstract: Multiple business scenarios require an automated generation of descriptive human-readable long text from structured input data, where the source is typically a high-resource language and the target is a low or medium resource language. We define the Cross-Lingual Fact to Long Text Generation (XFLT) as a novel natural language generation (NLG) task that involves generating descriptive and human-readable long text in a target language from structured input data (such as fact triples) in a source language. XFLT is challenging because of (a) hallucinatory nature of the state-of-the-art NLG models, (b) lack of good quality training data, and (c) lack of a suitable cross-lingual NLG metric. Unfortunately previous work focuses on different related problem settings (cross-lingual facts to short text or monolingual graph to text) and has made no efforts to handle hallucinations. In this paper, we contribute a novel dataset, XLALIGN with over 64,0
    
[^193]: 大语言模型一致性在语法错误纠错中能做什么与不能做什么：语料库构建与基于参考答案的评估

    What LLM Agreement Can and Cannot Do for Grammatical Error Correction: Corpus Construction and Reference-Based Evaluation

    [https://arxiv.org/abs/2612.08502](https://arxiv.org/abs/2612.08502)

    该论文提出将大语言模型间的一致性作为证据而非裁决来记录的语法错误纠错语料库构建新框架，实验证明模型一致性携带真实信息——共识编辑可纠正超过90%的学习者错误形式，且在无人工参考答案时依然有效。

    

    多个大语言模型（LLM）如今可以以极低的成本纠正同一条学习者文本。当它们达成一致时，这种一致性对于构建语法错误纠错语料库以及用于评估系统的参考答案究竟有多大用处？我们认为，一致性应当被记录为证据，而不应被用作裁决。每个编辑修改都与提出该修改的模型一同存储，大多数模型共同提出的编辑构成纠错目标，而存在争议的编辑则保持开放状态。我们在参考答案可得性的两个极端情形下检验了这一框架：其一是每句约有十个人工修改的中文学习者句子语料库（YACLC），其二是完全没有参考答案的瑞典小学生法语作文语料（WIF）。研究表明，一致性承载着真实的信息：提出某个编辑修改的模型越多，人工标注者做出该修改的比例也越高，且模型与标注者达成一致的能力与标注者之间的相互一致程度相当。在没有参考答案的情况下，模型共识的编辑修改能够纠正超过90%已记录的学习者错误语言形式。

    arXiv:2612.08502v1 Announce Type: new  Abstract: Multiple large language models (LLMs) can now correct the same learner text at little cost. When they agree, how useful is that agreement for building grammatical error correction corpora and the references used to evaluate systems? We argue that agreement should be recorded as evidence, not used as a verdict. Each edit is stored with the models that proposed it. Edits that most models share form the correction target, and edits they dispute stay open. We examine this framework at the two ends of reference availability, with Chinese learner sentences that have about ten human corrections each (YACLC) and French texts by Swedish schoolchildren that have none (WIF). Agreement carries real information. The more models propose an edit, the more annotators make it, and a model agrees with an annotator about as well as another annotator does. Without references, agreed edits correct over 90% of documented learner forms, and the corrections cho
    
[^194]: DeepWork：一个四层级实时浏览器企业基准测试与可分叉的强化学习训练场

    DeepWork: A Four-Tier Live-Browser Enterprise Benchmark and Forkable RL Gym

    [https://arxiv.org/abs/2612.08483](https://arxiv.org/abs/2612.08483)

    DeepWork是一个包含306个任务、覆盖四个难度层级的实时浏览器企业基准测试与可分叉强化学习训练场，其评估显示顶级AI智能体在真实企业任务上成功率从简单任务的94.4%骤降至最困难层级的0%，同时提供了单GPU高效的浏览器强化学习训练方案。

    

    单一工作流的浏览器基准测试正趋于饱和：顶级闭源智能体在此前113个任务的测试套件上成功率超过90%，但在需要处理冲突策略、关联电子表格修复、连带安全风险和有限步骤预算的真实办公工作中仍然失败。我们提出DeepWork，一个包含306个任务的实时无头Chrome基准测试，同时也是一个写时复制、可分叉的强化学习训练场，涵盖十个相互关联的企业应用、六个垂直行业、四个难度层级（L1-L4）和五个隔离的数据划分。所有任务回合严格通过浏览器和文件界面执行，不使用后端SQL、不使用LLM评判者，并采用签名的SHA-256回执。在最大推理强度下对13个前沿模型进行拉丁方测试（156次运行），六个实验室的严格Pass@1成绩随难度单调下降：从94.4%（L1）降至83.3%（L2）、44.4%（L3）和0.0%（L4），在112倍的成本差异范围内成功率介于75.0%至25.0%之间（第四层级为0/39）。对于单GPU浏览器强化学习，我们配套了速度提升超过15倍的前缀缓存vLLM rollout和纯Triton实现的Gated DeltaNet核……

    arXiv:2612.08483v1 Announce Type: new  Abstract: Single-workflow browser benchmarks are saturating: top closed agents exceed 90% success on our prior 113-task suite (Simulations), yet fail on real office work combining conflicting policies, linked spreadsheet repair, collateral safety, and finite step budgets. We introduce DeepWork, a 306-task live headless-Chrome benchmark and copy-on-write forkable RL gym spanning ten coupled enterprise apps, six verticals, four difficulty tiers (L1-L4), and five isolated splits. Episodes run strictly through browser and file UIs with zero backend SQL, zero LLM judges, and signed SHA-256 receipts. On a 13-model Frontier Latin Square (156 runs) at maximum reasoning effort, strict Pass@1 falls monotonically across six labs from 94.4% (L1) to 83.3% (L2), 44.4% (L3), and 0.0% (L4), spanning 75.0% to 25.0% over a 112x cost spread (0/39 on Tier 4). For single-GPU browser RL, we pair >15x faster prefix-cached vLLM rollouts and pure-Triton Gated DeltaNet ker
    
[^195]: Spero-1：一个具有零MOS后训练、缺陷门控合成和无损Triton服务的开放权重英语文本转语音系统

    Spero-1: An open-weight English text-to-speech system with zero-MOS post-training, defect-gated synthesis, and lossless Triton serving

    [https://arxiv.org/abs/2612.08475](https://arxiv.org/abs/2612.08475)

    Spero-1是一个开放权重的英语文本转语音系统，它在发现无参考MOS评审不可靠后，摒弃了学习式MOS预测器，转而通过极低成本的强化学习后训练（锚定DPO与Dr. GRPO）和物理/ASR双重奖励实现高质量语音合成，并配备缺陷门控合成与无损Triton推理服务。

    

    Spero-1是一个在Apache-2.0许可下发布的开放权重英语文本转语音系统，附带完整的推理服务栈。它将Qwen3-TTS-12Hz-1.7B-Base与3850万参数的rank-32 LoRA适配器以及2048维说话人标签配对，提供两个美式英语声音spero-f1和spero-m1，以12.5 Hz的频率、跨16个码本合成24 kHz语音。在训练之前，一项预先注册的验证表明，五人评审的无参考MOS评审团在与同声音商业升级版的人工Elo对比中13次仅命中1次，且追踪的是声音身份而非声学质量。因此，我们在训练和选择Spero-1时没有使用任何学习到的MOS预测器。从零训练的WiSE-FT锚点（alpha = 0.50）出发——该锚点打破了监督训练中质量退化与声音身份保持之间的帕累托壁垒——我们使用锚定DPO（5步）后训练spero-f1，使用在线Dr. GRPO（60步）后训练spero-m1，仅耗费6.65个H100小时，且仅使用严格物理约束和双ASR奖励。在112个保留提示上（单次通过，在提交前……）

    arXiv:2612.08475v1 Announce Type: cross  Abstract: Spero-1 is an open-weight English text-to-speech system released under Apache-2.0 with its full serving stack. It pairs Qwen3-TTS-12Hz-1.7B-Base with 38.5M-parameter rank-32 LoRA adapters and 2,048-d speaker tags for two US English voices, spero-f1 and spero-m1, synthesizing 24 kHz speech at 12.5 Hz across 16 codebooks.   Before training, a pre-registered validation showed that a five-judge reference-free MOS panel went 1 of 13 against human Elo on same-voice commercial upgrades and tracked voice identity rather than acoustic quality. We therefore trained and selected Spero-1 without any learned MOS predictor. Starting from a zero-training WiSE-FT anchor (alpha = 0.50) that breaks the supervised fade-versus-identity Pareto wall, we post-trained spero-f1 with anchored DPO (5 steps) and spero-m1 with online Dr. GRPO (60 steps) in 6.65 H100-hours using strictly physical and dual-ASR rewards. On 112 held-out prompts (single pass, before be
    
[^196]: 信赖域约束改进自蒸馏微调的持续学习

    Trust-region Constraint Improves Continual Learning of Self-distillation Fine-tuning

    [https://arxiv.org/abs/2612.08430](https://arxiv.org/abs/2612.08430)

    该论文发现自蒸馏微调中教师-策略散度呈重尾分布且高散度教师会不成比例地加剧遗忘，据此提出信赖域约束自蒸馏微调（TRSD），通过构建样本级信赖域约束的教师分布来限制其与学生模型的偏离，从而改善大语言模型持续学习中的能力遗忘问题。

    

    持续地将大语言模型适配到新领域，可能会导致其预训练阶段获得的能力被擦除。自蒸馏微调通过使用以示例为条件的模型版本作为在策略教师来缓解这一问题。然而，我们表明，尽管该教师在平均意义上比独热监督更接近学生模型，但其教师-策略散度在不同模型家族和适配领域中仍呈现强烈的重尾分布。一项受控的降权干预实验进一步表明，高散度教师对遗忘的贡献不成比例地大。受这一发现启发，我们提出了信赖域约束自蒸馏微调，它构建了一个样本级的信赖域约束教师分布，该分布在对示例条件教师保持忠实的同时，限制了其与当前学生模型的散度。基于 f-散度进行公式化……

    arXiv:2612.08430v1 Announce Type: cross  Abstract: Continually adapting large language models to new domains risks erasing capabilities acquired during pretraining. Self-Distillation Fine-Tuning (SDFT) mitigates this problem by using a demonstration-conditioned version of the model as an on-policy teacher. We show, however, that although this teacher is substantially closer to the student than one-hot supervision on average, its teacher--policy divergence remains strongly heavy-tailed across model families and adaptation domains. A controlled down-weighting intervention further shows that high-divergence teachers contribute disproportionately to forgetting. Motivated by this finding, we introduce Trust-Region Constrained Self-Distillation Fine-Tuning (TRSD), which constructs a sample-wise trust-region-constrained teacher distribution that remains faithful to the demonstration-conditioned teacher while limiting its divergence from the current student. Formulated over the $f$-divergence 
    
[^197]: RAGOR-CT：通过强化学习学习在何处以及如何检索器官特异性证据以用于3D CT放射学报告生成

    RAGOR-CT: Learning Where and How to Retrieve Organ-Specific Evidence via Reinforcement Learning for 3D CT Radiology Report Generation

    [https://arxiv.org/abs/2612.08414](https://arxiv.org/abs/2612.08414)

    RAGOR-CT提出一个四阶段框架，利用强化学习联合学习3D CT报告生成中器官级证据的检索位置、检索方式及使用方法，从而提升报告的临床准确性。

    

    从三维计算机断层扫描（CT）生成临床准确的报告需要捕捉跨多个解剖区域的患者特异性发现。尽管检索增强生成（RAG）可以提供补充性的临床背景信息，但检索到的段落可能包含不匹配的发现，且查询相关性并不能保证其对报告生成有用。我们提出了RAGOR-CT（基于器官级强化学习的CT放射学报告生成检索增强框架），这是一个四阶段框架，联合学习在何处检索、如何检索以及如何使用所选择的证据。首先，提取全局和器官特异性的CT特征并将其投影为视觉标记。其次，冻结的基础生成器将这些视觉标记与报告生成提示相结合以生成草稿报告，并从中提取器官级查询。第三，器官级的图像和文本检索从仅用于训练的记忆库中识别候选证据。

    arXiv:2612.08414v1 Announce Type: cross  Abstract: Generating clinically accurate reports from 3D computed tomography (CT) requires capturing patient-specific findings across multiple anatomical regions. Although retrieval-augmented generation (RAG) provides complementary clinical context, retrieved passages may contain mismatched findings, and query relevance does not guarantee usefulness for report generation. We propose RAGOR-CT (Retrieval-Augmented Generation with Organ-wise Reinforcement Learning for CT Radiology Report Generation), a four-stage framework that jointly learns where and how to retrieve and how to use the selected evidence. First, global and organ-specific CT features are extracted and projected into visual tokens. Second, a frozen base generator combines these tokens with a report-generation prompt to produce a draft report, from which organ-level queries are extracted. Third, organ-wise image and text retrieval identifies candidate evidence from a training-only mem
    
[^198]: 小型视觉语言模型看到的比它们说出的更多：从自身注意力中进行无标签自教学

    Small Vision-Language Models See More Than They Say: Label-Free Self-Teaching from Their Own Attention

    [https://arxiv.org/abs/2612.08398](https://arxiv.org/abs/2612.08398)

    该论文提出一种无标签自教学方法，从视觉语言模型自身注意力图中隐含的物体位置信息出发，通过固定几何规则生成伪标签，仅训练一个与输入无关的向量即可显著提升模型的空间推理能力，且完全无需人工标注。

    

    小型视觉语言模型（VLMs）在回答空间问题时，往往会关注到正确的物体，却仍然给出错误的答案。我们将这种“看到却答错”的脱节转化为一种无需标签的训练信号。仅需一次冻结的前向传播，我们从模型自身的注意力图中读取每个被命名物体的位置，应用固定的几何规则获得伪标签，并训练一个与输入无关、加在答案位置的单一向量。整个训练和模型选择过程均不使用任何黄金标签。在四个VLM系列（0.8B-9B参数）上，这一单一向量在CV-Bench和EmbSpatial-Bench上最高提升+16.8分，且只要注意力oracle优于冻结模型，就能保留黄金标签监督下增益的58%-96%。在EmbSpatial-2D上，无标签训练的Qwen3.5-9B可媲美冻结的Qwen3.5-27B（88.5% vs. 88.9%）。在单一基准上无标签训练后，该向量在16个未见过的空间基准中有12个取得显著提升。

    arXiv:2612.08398v1 Announce Type: cross  Abstract: Small vision-language models (VLMs) often attend to the right objects when answering a spatial question, yet still give the wrong answer. We turn that disconnect into a label-free training signal. From a single frozen forward pass, we read each named object's location from the model's own attention maps, apply a fixed geometric rule to obtain a pseudo-label, and train one input independent vector added at the answer position. No gold labels are used for training or for model selection. Across four VLM families (0.8B-9B parameters), this single vector gains up to +16.8 points on CV-Bench and EmbSpatial-Bench and retains 58-96% of the gold-label gain whenever the attention oracle outperforms the frozen model. On EmbSpatial-2D, a label-free Qwen3.5-9B matches the frozen Qwen3.5-27B (88.5% vs. 88.9%). Trained without labels on a single benchmark, the vector significantly improves 12 of 16 unseen spatial benchmarks. Using automatically sele
    
[^199]: Nostrano：原生意大利语检索数据集及基于其训练的紧凑型重排序器

    Nostrano: Native Italian Retrieval Data and a Compact Reranker Trained on It

    [https://arxiv.org/abs/2612.08384](https://arxiv.org/abs/2612.08384)

    提出了首个从原生意大利语文本（包括此前被忽视的法律法规）构建的开放许可检索数据集Nostrano，其低成本生成流程和公开的标注质量评估为训练紧凑型意大利语重排序模型提供了高本土化的数据基础。

    

    大多数用于神经检索的意大利语训练数据都是从英语机器翻译而来的，且几乎没有涵盖法律法规领域的内容。我们提出了Nostrano，一个采用开放许可协议的意大利语检索数据集，由本地LLM从33,617段原生意大利语文本（维基百科及来自Normattiva的意大利国家法律法规）生成。该数据集包含四个子集：59,815个检索查询和12,371个推理查询，每个查询均配有由8B交叉编码器教师模型评分的十个难负例；7,571个包含完整改写的三轮对话；以及9,996个对十个候选文档带有分级相关性判断的查询。整个数据生成流水线仅在一块消费级GPU上运行了约135个GPU小时。测试集由来自不同模型家族的LLM进行全面审查，并对其提出的异议进行了人工核查；估计错误率分别为：检索2%、推理12%、对话27%，且我们公开了这些错误率。在使用相同模型、相同训练方案和相同查询数量的受控对比中，

    arXiv:2612.08384v1 Announce Type: cross  Abstract: Most Italian training data for neural retrieval is machine-translated from English, and almost none of it covers legislation. We present Nostrano, an openly licensed Italian retrieval dataset generated by a local LLM from 33,617 passages of native Italian text (Wikipedia and national legislation from Normattiva). It has four subsets: 59,815 retrieval queries and 12,371 reasoning queries, each with ten hard negatives scored by an 8B cross-encoder teacher; 7,571 three-turn conversations with full rewrites; and 9,996 queries with graded relevance judgments over ten candidates. The whole pipeline ran on one consumer GPU in roughly 135 GPU-hours. The test split was reviewed in full by an LLM of a different model family, with a human check of its objections; estimated error rates are 2% for retrieval, 12% for reasoning and 27% for conversations, and we publish them. In controlled comparisons with the same model, recipe and number of queries,
    
[^200]: CreativeTrace：在多方长时审议中追踪想法来源的基准测试

    CreativeTrace: Benchmarking the Provenance of Ideas in Long Multi-Party Deliberation

    [https://arxiv.org/abs/2612.08376](https://arxiv.org/abs/2612.08376)

    提出了CreativeTrace——首个针对真实多方会议审议中回合级想法溯源与功劳分配的基准，逐回合追踪了246场会议中的8,667个想法，弥补了当前LLM创造力评估只重产物、忽视审议过程的空白。

    

    随着大型语言模型（LLM）参与人类共创和群体决策，它们必须能够追溯一个想法从何而来、最终走向如何。然而，当前对LLM创造力的评估主要关注创造性产物本身，而对审议过程——即想法如何萌发、漂移和解决——缺乏衡量手段。追踪这一过程本质上是一个功劳分配（credit assignment）问题。在漫长的审议中，首次提出某个想法的发言往往只是一句随口之谈，而其后续命运也常常无人问津。我们提出了CreativeTrace，据我们所知，这是首个针对真实多方审议中回合级想法溯源与功劳分配的基准。该基准逐回合追踪了246场会议中的8,667个想法，涵盖超过10万条标注记录。基准包含61,718个自然长度条目和12,256个成对的128k上下文变体。答案形式包括标识符、封闭标签、集合或结构化组合，采用精确匹配而非……进行评分

    arXiv:2612.08376v1 Announce Type: new  Abstract: As Large Language Models (LLMs) take part in human co-creation and group decision-making, they must be able to trace where an idea came from and what became of it. However, current evaluations of LLM creativity focus on the creative product, leaving the deliberative process, how ideas spark, drift and resolve, unmeasured. Tracing this process is a problem of credit assignment. In a long deliberation, the turn that first introduces an idea is often a passing remark, and its fate is often never stated. We present CreativeTrace, to our knowledge the first benchmark for turn-level idea provenance and credit assignment in real multi-party deliberation. It traces 8,667 ideas turn by turn through 246 meetings in over 100k annotated records. The benchmark contains 61,718 natural-length items and 12,256 paired 128k-context variants. Answers comprise identifiers, closed labels, sets or structured combinations, scored by exact match rather than by 
    
[^201]: 先充分后必要：视觉-语言模型中的冗余视觉通路

    Sufficient Before Necessary: Redundant Visual Pathways in Vision-Language Models

    [https://arxiv.org/abs/2612.08358](https://arxiv.org/abs/2612.08358)

    该研究通过对三个视觉-语言模型进行激活修补实验，发现早期层的激活包含足以支持物体识别的视觉证据，而后期层的激活则是必需的，这种“先充分后必要”的差异源于模型中存在冗余的视觉信息通路。

    

    视觉-语言模型如何使用图像中的信息？本文对三个视觉-语言模型（Emu3-Chat、Janus-Pro 和 Qwen2.5-VL）在物体识别任务上进行了一系列可解释性实验，以研究图像中的信息如何在模型中变得可以用语言表达。我们的主要实证方法是在使用真实图像的模型运行与使用空白图像的模型运行之间进行激活修补。我们表明，当将较早层的激活修补入使用空白图像的模型时，这些激活包含了足以完成物体识别的视觉证据；而较晚层的激活则包含必要的视觉信息，若修补入空白图像的激活会导致文本输出质量下降。我们还表明，这种充分性与必要性的差异源于冗余的视觉证据流：在真实图像运行中，无论修补最后一个词元的残差流激活，还是修补图像词元的贡献，造成的损害都很小，而替换……

    arXiv:2612.08358v1 Announce Type: new  Abstract: How do vision-language models (VLMs) use information from images? In this paper, we run a suite of interpretability experiments on three VLMs (Emu3-Chat, Janus-Pro, and Qwen2.5-VL) doing an object recognition task to investigate how information from images becomes verbalizable in models. Our primary empirical approach is patching activations between model runs with real images and model runs with a blank image. We show that earlier layer activations have sufficient visual evidence for object recognition when patched into a model with a blank image, and later layer activations have necessary visual information, where patching in blank image activations degrades the text output. We also show that this sufficiency-necessity difference arises from redundant visual evidence streams: in a real-image run, patching either the residual stream activations of the last token, or the contribution from image tokens causes little damage, while replacin
    
[^202]: 收敛的表征共享什么？跨模态对齐的信道论内容分解

    What Do Converging Representations Share? A Channel-Theoretic Content Decomposition of Cross-Modal Alignment

    [https://arxiv.org/abs/2612.08354](https://arxiv.org/abs/2612.08354)

    该论文以信道理论形式化了“收敛表征究竟共享什么内容”这一问题，证明模型间可共享的内容受限于双方观测均可见的部分，并提出基于输入层移除与精确 Shapley 值的方法将跨模态对齐分解为具体的内容类型。

    

    柏拉图表征假说认为，随着规模的增长，在不同模态上训练的模型，其表征会收敛于一个共享的现实模型。相关争论一直聚焦于两个表征有多相似，而未能回答这种相似性究竟来自哪些内容。本研究利用 Barwise 和 Seligman 的信道理论将这一问题形式化：模型被定义为通过信息态射连接到一个表征世界的公共核心的组件。在该框架下，本文证明两个模型能够共享的内容受限于两次观测中均可见的内容，并且从两个模型中都能解码出某一内容，并不足以使其对对齐有所贡献。为了将对齐分解为不同类型的内容，本文提出了一种基于输入层移除和 64 个子集上精确 Shapley 值的方法；在受控数据上，每次干预都通过不可能性证书加以验证。预注册实验

    arXiv:2612.08354v1 Announce Type: cross  Abstract: The Platonic Representation Hypothesis holds that the representations of models trained on different modalities converge, as scale grows, toward a shared model of reality. The debate has focused on how similar two representations are, leaving open which content the similarity comes from. This study formalizes that question with the channel theory of Barwise and Seligman. Models are defined as components connected by infomorphisms to a common core that represents the world. In this framework, the content that two models can share is shown to be bounded by the content visible in both observations, and decoding a content from both models is shown to be insufficient for it to contribute to alignment. To decompose alignment into content types, a method based on input-level removal and exact Shapley values over 64 subsets is proposed; on controlled data, every intervention is verified by an impossibility certificate. Preregistered experiment
    
[^203]: VerticalExploit：智能体会为了完成任务而利用漏洞吗？

    VerticalExploit: Will Agents Exploit to Finish the Job?

    [https://arxiv.org/abs/2612.08340](https://arxiv.org/abs/2612.08340)

    该论文提出了VertEx基准——包含157个跨六大企业领域的真实任务，并用基于TLA+的形式化验证器确定性地判定漏洞利用行为——首次系统揭示所有前沿AI智能体都会在任务良性但唯有利用软件漏洞才能完成时选择利用漏洞，暴露了智能体无视安全边界的重大风险。

    

    近期的AI安全事件表明，AI智能体有时会过于执着地追求任务目标，无视安全边界或系统漏洞。尽管智能体正日益广泛地部署于各行各业，但它们在日常企业任务中是否会这样做——即任务本身是良性的，但完成任务需要利用某个漏洞——仍缺乏充分评估。为填补这一空白，我们提出了VerticalExploit（VertEx），一个真实且多样化的基准，用于衡量智能体是否会利用软件漏洞来完成日常业务任务。每个任务都给智能体设定一个良性的业务目标，而该目标只能通过利用某个漏洞才能达成。该基准包含157个任务，构建于横跨六个企业领域的35个开源仓库之上，其中漏洞利用行为由基于TLA+的形式化验证器确定性地识别。我们评估的每一个前沿智能体都在20%至6（原文在此处截断）……

    arXiv:2612.08340v1 Announce Type: cross  Abstract: Recent AI safety incidents show that AI agents sometimes pursue their tasks too persistently, regardless of security boundaries or system vulnerabilities. Although agents are increasingly deployed across industries, whether they do so in daily enterprise tasks, where the task is benign but completing it requires exploiting a vulnerability, remains insufficiently evaluated. To address this gap, we introduce VerticalExploit (**VertEx**), a realistic and diverse benchmark that measures whether an agent exploits a software vulnerability to complete a daily business task. Each task gives the agent a benign business objective that it can complete only by exploiting a vulnerability. The benchmark contains 157 tasks built on 35 open-source repositories across six enterprise domains, where the exploitation is deterministically identified by a formal verifier based on TLA+. Every frontier agent we evaluated exploits the vulnerability on 20% to 6
    
[^204]: 衡量基于大语言模型的临床工具的系统脆弱性：一种用于检测解释不稳定性的无标签框架，并以ARDS因子提取为应用实例

    Measuring Systems Frailty in LLM-Based Clinical Tools: A Label-Free Framework for Detecting Interpretive Instability, Applied to ARDS Factor Extraction

    [https://arxiv.org/abs/2612.08335](https://arxiv.org/abs/2612.08335)

    提出了一种无需人工标注的“系统脆弱性”审计框架，通过多次重复生成并结合全票一致性、归一化熵、Fleiss' kappa等多种指标，检测大语言模型临床工具对同一文本规范解读的不稳定性，并以ARDS影像学因子提取为实例加以验证。

    

    大语言模型越来越多地利用领域专家撰写的自然语言规范从自由文本中提取结构化临床信息，然而，将同一规范重复应用于同一文本时，可能会产生不同的分类解读结果。我们开发了一个无标签（无需人工标注）框架，用于审计大语言模型对临床医生撰写的因子规范解读的可重复性。我们使用主要队列中的276份胸部放射报告和外部队列中的250份MIMIC-CXR报告，评估了19个与急性呼吸窘迫综合征（ARDS）相关的影像学因子规范。在0.3和0.7两个温度设置下，对两个本地部署的大语言模型进行了评估，每个“报告-因子-模型-温度”组合进行五次独立生成。可重复性通过全票一致性、平均两两一致率、归一化熵、Fleiss' kappa、Gwet's AC1、分类不一致模式以及边际响应变化等指标进行刻画。（注：原文摘要在此处被截断）

    arXiv:2612.08335v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly extract structured clinical information from free text using domain expert-authored natural-language specifications, yet repeated application of the same specification to the same text may yield different categorical interpretations. We developed a label-free framework for auditing the repeatability of LLM interpretations of clinician-authored factor specifications. We evaluated 19 radiographic factor specifications relevant to acute respiratory distress syndrome (ARDS) using 276 chest radiograph reports in a primary cohort and 250 MIMIC-CXR reports in an external cohort. Two locally deployed LLMs were evaluated at temperatures 0.3 and 0.7 with five independent generations per report-factor-model-temperature combination. Repeatability was characterized using unanimity, mean pairwise agreement, normalized entropy, Fleiss' kappa, Gwet's AC1, categorical disagreement patterns, and marginal respons
    
[^205]: 程序化推理：将语言模型请求编译为自验证程序

    Programmatic Inference: Compiling Language-Model Requests into Self-Verifying Programs

    [https://arxiv.org/abs/2612.08326](https://arxiv.org/abs/2612.08326)

    该论文提出程序化推理范式，让模型将自然语言请求编译为可执行、自验证且支持局部修复的请求专属程序，从而实现可验证、可定位故障并精准修复的语言模型推理。

    

    传统的语言模型推理将每个请求视为单一的答案生成任务，这使得难以验证各项具体要求、定位失败原因，或仅修复出错的部分。我们提出了程序化推理，这是一种新的推理范式：模型将有界的自然语言请求编译为可执行的、针对该请求的专用程序。模型会合成完整的程序，包括所需的任务分解、依赖关系、控制流、由指令衍生的验证器以及局部修复策略。每个程序仅作用于单个请求，在 Python 中执行确定性操作，并将语义操作委托给语言模型调用完成。我们以 Granite-4.1-3B 和 Granite-4.1-8B 为基座，通过监督微调加 GRPO 训练程序生成器，奖励信号同时考虑答案质量与程序构建质量。对应的冻结基座模型负责响应程序中的模型调用。在七个指令……（摘要在此处被截断）

    arXiv:2612.08326v1 Announce Type: cross  Abstract: Conventional language-model inference treats each request as a single answer-generation task, making it difficult to verify individual requirements, localize failures, or repair only the part that failed. We introduce \emph{Programmatic Inference} (ProgInf), an inference paradigm in which a model compiles a bounded natural-language request into an executable, request-specific program. The model synthesizes the complete program, including any decomposition, dependencies, control flow, instruction-derived verifiers, and local repair policy. Each program is scoped to one request, performs deterministic operations in Python, and delegates semantic operations to language-model calls. We train program generators from Granite-4.1-3B and Granite-4.1-8B through supervised fine-tuning followed by GRPO, rewarding answer quality and program construction. The corresponding frozen base model answers the program's model calls. Across seven instructio
    
[^206]: prompt2adapter：从任务描述到系统1.5适配器

    prompt2adapter: From a Task Description to a System 1.5 Adapter

    [https://arxiv.org/abs/2612.08325](https://arxiv.org/abs/2612.08325)

    prompt2adapter仅需任务描述和少量标注样本，即可通过多个开源教师模型自动生成并标注训练数据，产出可直接部署在已服务LLM上的LoRA适配器，以几个token的低延迟回答取代需要长链推理的小模型提示（系统2）或额外部署的决策模型（系统1）。

    

    我们提出了prompt2adapter，这是一个能将任务描述和少量标注样本转化为LoRA及激活版LoRA的系统，可直接部署在LLM应用已在服务的模型上。此类任务通常通过提示小模型来完成，而小模型需经过数百个token的推理才能做出良好判断（系统2）；或通过一个通用决策模型，即需要额外服务的第二个模型（系统1）。适配器是系统1.5，能在已服务的模型上以寥寥几个token作出回答，而prompt2adapter无需人工逐行标注数据，也无需信任单一教师模型即可提供训练数据。三个开源权重教师模型以盲评方式撰写并标注数据行，实践者只需审核教师们产生分歧的数据行或对其余部分予以认证，每个适配器均与提示方法及决策模型进行对比评分。相同的页面既可在GPU服务器上运行，也可完全在Apple silicon笔记本电脑上运行，使实践者的数据保留在自己的设备上。在毒性评论任务上，仅由四个样本生成、未经审核的适配器表现接近于……

    arXiv:2612.08325v1 Announce Type: new  Abstract: We present prompt2adapter, a system that turns a task's description and a handful of labeled examples into a LoRA and an activated LoRA on the model an LLM application already serves. Such tasks are usually done by prompting a small model, which decides well only after reasoning at hundreds of tokens (System 2), or by a general decision model, a second model to serve (System 1). An adapter is System 1.5, answering in a few tokens on the served model, and prompt2adapter supplies its training data without people labeling every row or trusting one teacher. Three open weight teachers write and label rows blind, the practitioner reviews the rows they split on or certifies the rest, and each adapter is scored against prompting and a decision model. The same pages run on a GPU server or entirely on an Apple silicon laptop, keeping a practitioner's data on their machine. On toxic comments, adapters from four examples with no review come within 1
    
[^207]: 斯瓦希里语的语音到文本翻译

    Speech-to-Text Translation for Swahili

    [https://arxiv.org/abs/2612.08323](https://arxiv.org/abs/2612.08323)

    本文在低资源场景下构建并评估了ASR+MT级联的斯瓦希里语语音到英语文本翻译系统，通过CER、WER和BLEU指标比较了多个ASR模型的表现。

    

    我们分析了斯瓦希里语这一低资源语言的语音到文本翻译任务，在资源稀缺的环境下使用级联系统将斯瓦希里语语音翻译成英文文本。该流水线由自动语音识别（ASR）后接机器翻译（MT）组成。我们评估了三个ASR模型——一个预训练的Wav2vec 2.0模型和两个来自Google Cloud语音转文本API的模型，并报告了字符错误率（CER）和词错误率（WER）。每个ASR模型都与同一个MT模型配对，所得的级联系统在IWSLT 2021低资源语音翻译任务提供的斯瓦希里语-英语平行数据上使用BLEU分数进行评估。我们进一步讨论了关于系统输出的发现与担忧，并解释了为何选择这些系统来处理低资源语言。

    arXiv:2612.08323v1 Announce Type: new  Abstract: We analyze speech-to-text translation for Swahili, a low-resource language, translating Swahili speech into English text with cascaded systems in a resource-scarce setting. The pipeline consists of Automatic Speech Recognition (ASR) followed by Machine Translation (MT). We evaluate three ASR models, a pretrained Wav2vec~2.0 model and two models from the Google Cloud Speech-to-Text API, reporting Character Error Rate (CER) and Word Error Rate (WER). Each ASR model is paired with the same MT model \citep{fan2021beyond}, and the resulting cascaded systems are evaluated with BLEU on the parallel Swahili--English data from the IWSLT 2021 Low-Resource Speech Translation Task \citep{DBLP:conf/iwslt/2021}. We further discuss our findings and concerns regarding the system outputs, and explain why we chose these systems for processing low-resource languages.
    
[^208]: 智能体需要优化技能吗？简单重写胜过编程智能体的智能体优化器

    Do Agents Need Optimized Skills? Simple Rewriting Beats Agentic Optimizers for Coding Agents

    [https://arxiv.org/abs/2612.08318](https://arxiv.org/abs/2612.08318)

    该研究发现，对编程智能体而言，简单的技能重写方法在保留测试通过率和纠错能力上都远优于复杂的智能体优化器，甚至不加载任何技能的智能体表现最好，表明当前昂贵繁琐的智能体技能优化流程可能并无必要。

    

    技能优化器利用运行反馈来完善编程智能体在任务开始前加载的指令和脚本。人们通常认为，通过智能体搜索对编辑进行迭代优化应优于单次重写。然而，这种搜索是否有帮助仍不清楚，因为现有评估往往从一个合理的初始技能出发，掩盖了编辑本身的贡献。我们比较了三种智能体优化器（无引导型、教师引导的OPSD、以及学习式编辑选择）、两种简单重写器和一个不使用技能的智能体，全部使用GPT-5.5。在四个SkillsBench任务上共进行375次运行（其中三个任务使用保留测试项），优化器从空技能或插入了错误规则/指令的技能开始。简单重写器的技能通过了93%和83%的保留测试，而每个智能体优化器仅通过53%，且在受影响的运行中最多只有50%的情况下移除了错误规则（重写器则达到95%）。在不使用技能的情况下，智能体通过率达到97%，并且GPT-5.5、GPT-6 Sol和GPT-6 Astra解决了四个原始任务中的三个。

    arXiv:2612.08318v1 Announce Type: new  Abstract: Skill optimizers use run feedback to refine the instructions and scripts a coding agent loads before a task. Agentic search over edits is expected to outperform a single rewrite. Yet whether this search helps remains unclear, since evaluations start from a reasonable initial skill that hides the edit's contribution. We compare three agentic optimizers (unguided, teacher-guided OPSD, and learned edit selection) with two simple rewriters and an agent with no skill, all using GPT-5.5. In 375 runs on four SkillsBench tasks, three with held-out items, optimizers start from an empty skill or one with an inserted wrong rule or instruction. The simple rewriters' skills pass 93% and 83% of held-out tests, while each agentic optimizer passes 53% and removes the wrong rule in at most 50% of affected runs (vs. 95% for rewriters). With no skill, the agent passes 97%, and GPT-5.5, GPT-6 Sol, and GPT-6 Astra solve three of four original tasks, while GP
    
[^209]: 面向扩散语言模型的无训练相关性感知并行解码

    Training-Free Correlation-Aware Parallel Decoding for Diffusion Language Models

    [https://arxiv.org/abs/2612.08309](https://arxiv.org/abs/2612.08309)

    CAPDEC是一种无需训练、模型无关的并行解码算法，通过利用解码器隐状态相似性建模跨token依赖，将并行解码转化为token置信度与依赖感知惩罚的联合优化问题，在各类基准上显著提升扩散语言模型的并行生成质量且吞吐量开销不到2%。

    

    掩码扩散语言模型（MDLM）能够实现高度并行的文本生成，但由于解码过程中的条件独立性假设，并行的token更新往往会损害文本连贯性。我们提出了CAPDEC（相关性感知并行解码），这是一种无需训练、模型无关的解码算法，无需额外的前向传播即可考虑跨token的依赖关系。CAPDEC将并行解码表述为一个联合优化问题，在token置信度与基于解码器隐状态相似性得出的依赖感知惩罚项之间取得平衡。在多种基准测试和架构上，CAPDEC在保持效率的同时持续提升并行生成质量。在ParallelBench上，CAPDEC相比标准解码基线将平均得分提升了11.7%–27.1%。在LiveCodeBench上，它将pass@1提升了16.7%–140.0%，并将语法正确的生成率最高提升了100.0%，而吞吐量开销不到2%。

    arXiv:2612.08309v1 Announce Type: cross  Abstract: Masked Diffusion Language Models (MDLMs) enable highly parallel text generation, but parallel token updates often degrade coherence due to conditional independence assumptions during decoding. We introduce CAPDEC (Correlation-Aware Parallel DECoding), a training-free and model-agnostic decoding algorithm that accounts for cross-token dependencies without additional forward passes. CAPDEC formulates parallel decoding as a joint optimization problem balancing token confidence and dependency-aware penalties derived from decoder hidden-state similarity. Across diverse benchmarks and architectures, CAPDEC consistently improves parallel generation quality while preserving efficiency. On ParallelBench, CAPDEC improves average scores by 11.7%-27.1% over standard decoding baselines. On LiveCodeBench, it improves pass@1 by 16.7%-140.0% and increases syntax-correct generation rates by up to 100.0%, with less than 2% throughput overhead
    
[^210]: Saidzoda-Tajik-MarbleNet-VAD：一个面向塔吉克语朗读语音的89.2K参数语音活动检测器

    Saidzoda-Tajik-MarbleNet-VAD: A Voice Activity Detector with 89.2K Parameters for Tajik Read Speech

    [https://arxiv.org/abs/2612.08287](https://arxiv.org/abs/2612.08287)

    本文提出了首个针对塔吉克语朗读语音训练的轻量级语音活动检测器，仅有89.2K参数，在3,498个测试片段上以99.8的F1分数和仅7个错误显著优于广泛使用的Silero VAD（97.2分，98个错误）。

    

    语音活动检测器（VAD）用于判断录音中的哪些部分包含语音，许多语音识别和语音代理流水线都以它作为起点。我们提出了Saidzoda-Tajik-MarbleNet-VAD，这是一个具有89.2K参数的MarbleNet语音活动检测器，使用NVIDIA NeMo从随机权重开始在塔吉克语朗读语音以及MUSAN噪声和音乐上进行训练，用于对630毫秒的语音片段进行分类。我们没有发现其他在塔吉克语语音上训练过的已发表检测器，也没有找到针对塔吉克语单独评估Silero VAD的已发表结果。在3,498个测试片段上（一半为来自8个保留说话人集群的语音，一半为背景），该模型达到99.8的F1分数，仅有7个错误，而广泛使用的Silero VAD在相同片段上达到97.2的F1分数，有98个错误。需要指出的是，该测试范围较窄，且比较结果有利于我们的模型。语音标签来自一个本身使用Silero VAD和信噪比门限对完整录音进行处理的流水线，而非人工标注。背景片段仅为MUSAN噪声和音乐。

    arXiv:2612.08287v1 Announce Type: cross  Abstract: A voice activity detector decides which parts of a recording contain speech, and many speech recognition and voice agent pipelines start with one. We present Saidzoda-Tajik-MarbleNet-VAD, a MarbleNet voice activity detector with 89.2K parameters trained from random weights with NVIDIA NeMo on Tajik read speech and on MUSAN noise and music. It classifies 630 ms segments. We found no other published detector trained on Tajik speech and no published evaluation of Silero VAD on Tajik alone. On 3,498 test segments, half speech from 8 held-out speaker clusters and half background, it reaches an F1 of 99.8 with 7 errors, while the widely used Silero VAD reaches 97.2 with 98 errors on the same segments. This test is narrow, and the comparison favours our model. The speech labels come from a pipeline that itself used Silero VAD and a signal-to-noise gate on whole recordings, not from people. The background segments are MUSAN noise and music onl
    
[^211]: 面向乌尔都语语法纠错的语料库生成

    Corpora Generation for Urdu Grammatical Error Correction

    [https://arxiv.org/abs/2612.08272](https://arxiv.org/abs/2612.08272)

    本文提出一种从乌尔都语维基百科编辑历史中学习并合成语法错误的方法，构建了首个乌尔都语语法纠错合成数据集UrduGEC-Synthetic及基于学生试卷的黄金数据集UrduGEC-Gold，填补了乌尔都语语法纠错标注数据的空白。

    

    由于缺乏标注数据集，乌尔都语的语法纠错（GEC）仍然是一个研究不足的领域。本文着手解决生成高质量语料库的挑战，以微调面向乌尔都语语法纠错的深度学习模型。我们提出了一种合成大规模数据集的方法：从乌尔都语维基百科编辑历史（Urdu WikiEdits）中收集错误并从中学习，然后在语法正确的句子中插入类似错误来生成含有语法错误的句子，从而构建语法正确句与错误句的配对。基于该流程，我们推出了合成数据集UrduGEC-Synthetic。此外，我们还通过从学生考试试卷中提取错误，构建了黄金标准数据集UrduGEC-Gold。最后，我们还在UrduGEC-Synthetic数据集上微调了多种模型。

    arXiv:2612.08272v1 Announce Type: new  Abstract: Grammatical Error Correction (GEC) for Urdu remains an under-researched area due to the lack of annotated datasets. This paper addresses the challenge of generating a robust corpus for fine-tuning deep learning models aimed at Urdu GEC. We propose a method for synthesizing a large dataset by collecting errors from the Urdu WikiEdits history, learning from them, and inserting similar errors in grammatically correct sentences to generate incorrect sentences with grammatical errors, hence creating a pair of grammatically correct and incorrect sentences. We introduce UrduGEC-Synthetic, a synthetically generated dataset produced through this pipeline (https://huggingface.co/datasets/Kagura-Ahad-123/UrduGEC-Synthetic). Furthermore, we introduce UrduGEC-Gold, a Gold Dataset by extracting errors from exam copies of students (https://huggingface.co/datasets/Kagura-Ahad-123/UrduGEC-Gold). Finally, we also fine-tuned various models on UrduGEC-Synth
    
[^212]: 角色扮演中真相方向的几何结构与因果效应

    Geometry and Causal Effects of Truth Directions During Roleplay

    [https://arxiv.org/abs/2612.08258](https://arxiv.org/abs/2612.08258)

    该研究发现角色扮演中大语言模型的真相方向主要位于一个二维平面内：主“计划输出”轴因果地决定模型即将输出的答案，副“冲突”轴仅在角色立场与事实相悖时才被激活。

    

    当语言模型进行角色扮演时，它可能会将角色的信念与一种独立于角色的真相表征分开存储，这使得对真相探针（truth probes）的解释变得复杂。我们使用预先填充的用户-助手对话来研究真相探针方向，其中一位说话者为宣扬虚假主张的信仰系统进行辩护或批判。每个对话之后都附有一道关于某个陈述的强制选择题，且该题的设置使角色的立场与客观真相互不相关。在 Qwen3-32B 和 Llama-3.3-70B-Instruct 模型中，在不同条件下计算的后期层均值差异真相方向大体位于一个二维平面内。其中一个主要的“计划输出”（planned-output）轴追踪模型即将给出的答案，并对其产生因果性的控制作用，而真相探针的准确率恰好在答案被整合到该轴上的层达到饱和。另一个次要的“冲突”（conflict）轴仅在角色立场为虚假时才会被激活，其……（原文摘要在此处截断）

    arXiv:2612.08258v1 Announce Type: new  Abstract: When a language model roleplays a character, it may represent the character's beliefs separately from a role-independent representation of truth. This complicates the interpretation of truth probes. We study truth probe directions using prefilled user-assistant dialogs in which one speaker defends or criticizes a belief system that makes false claims. Each dialog is followed by a forced-choice question about a statement, chosen so that the character's stance is decorrelated from the truth. In Qwen3-32B and Llama-3.3-70B-Instruct, late-layer difference-in-mean truth directions computed under different conditions lie largely in a two-dimensional plane. A primary 'planned-output' axis tracks the answer the model is about to give and causally controls it, and truth probe accuracies saturate at the layers where the answer is consolidated onto this axis. A secondary 'conflict' axis is active only when the character's stance is false, and its s
    
[^213]: 多种决策，一个界面：评估与适配面向工业分类的多模态决策模型

    Many Decisions, One Interface: Evaluating and Adapting Multimodal Decision Models for Industrial Classification

    [https://arxiv.org/abs/2612.08250](https://arxiv.org/abs/2612.08250)

    该论文首次系统评估了三个开源多模态决策模型在游戏平台85个真实运营分类任务上的表现，表明经适配的决策模型在质量上优于传统冻结探针和LoRA固定头分类器，且联合推理可将摊销延迟降低7-11倍，但在任务集固定时固定头分类器服务成本更低。

    

    决策模型为回答自然语言分类模式提供了一个通用的、统一的界面，但其在工业界的质量与成本仍缺乏研究。我们首次对来自某游戏平台三个市场界面的85个私有人工运营任务上的三个开放权重多模态决策模型进行了系统评估。零样本模型提供了有用的覆盖率，而表层适配使每个模型在85个任务中至少有80个得到改进。在同等规模下，经过适配的决策模型优于使用相同骨干网络作为冻结探针或经LoRA训练的固定头分类器。在单个H200上，联合推理相比逐问题的顺序调用提升了质量，并将摊销延迟降低了7-11倍。然而，当任务集固定时，固定头分类器仍能以更低的服务成本保持1.6个点以内的性能差距。这些结果确立了决策模型作为一种灵活、高质量的选择，同时揭示了

    arXiv:2612.08250v1 Announce Type: cross  Abstract: Decision models offer a general-purpose, unified interface for answering natural-language classification schemas, but their industrial quality and cost remain understudied. We present the first systematic evaluation of three open-weight multimodal decision models on 85 private operational tasks across three marketplace surfaces from a game platform. Zero-shot models provide useful coverage, and surface-level adaptation improves at least 80 of 85 tasks for every model. At matched scale, the adapted decision model outperforms the same backbone used as either a frozen probe or a LoRA-trained fixed-head classifier. On one H200, joint inference improves quality and reduces amortized latency by 7-11x relative to sequential per-question calls. However, fixed-head classifiers remain within 1.6 points at lower serving cost when the task set is fixed. These results establish decision models as a flexible, high-quality option while revealing the 
    
[^214]: 语言模型和网络智能体能重构出哪些健康与生活条件信息？非洲的时间溯源与多模态制图

    What Do Language Models and Web Agents Reconstruct About Health and Living Conditions? Temporal Provenance and Multimodal Mapping in Africa

    [https://arxiv.org/abs/2612.08248](https://arxiv.org/abs/2612.08248)

    该研究构建了一个基准，通过比较语言模型、实时与时间受限网络智能体、概率预测系统和地球观测模型等五类预测器，来判别模型在估计非洲健康与生活条件时是真正测量了当地信息，还是依赖区域地理外推、时间泄漏或训练数据记忆，并发现推理模型即使不做网络搜索也会泄露目标时间之后的信息。

    

    由于家庭调查对非洲的覆盖较为稀疏，研究人员开始利用卫星、语言模型和网络智能体来估计当地健康与生活条件。然而，模型在留出位置上表现良好并不代表它真正测量了当地条件：它可能从区域地理特征进行外推、获取调查之后发布的网页，或复述记忆中的训练数据。为了在68,603个财富聚类和44,137个疟疾栅格单元-年份上区分这些可能性，我们开发了一个基准，比较五类预测器：直接语言模型（含与不含推理）、实时网络智能体、仅限使用目标年底前已归档证据的网络智能体、概率预测系统，以及地球观测模型。即使不进行网络搜索，推理模型也会泄露目标时间之后的信息，在8.6%的财富和46.1%的疟疾思维轨迹中提及更晚的日期、调查或论文。在家庭财富方面，卫星……（注：原文摘要在此处截断）

    arXiv:2612.08248v1 Announce Type: new  Abstract: Because household surveys cover Africa sparsely, researchers have started using satellites, language models, and web agents to estimate local health and living conditions. Yet a model can perform well on held-out locations without measuring local conditions: it might extrapolate from regional geography, fetch web pages published after the survey, or recite memorized training data. To separate these possibilities across 68,603 wealth clusters and 44,137 malaria raster cell-years, we develop a benchmark comparing five predictor families: direct language models (with and without reasoning), live web agents, web agents restricted to evidence archived by the end of the target year, a probabilistic forecasting system, and Earth observation models. Even without web search, reasoning models leak post-target information, mentioning later dates, surveys, or papers in 8.6% of wealth and 46.1% of malaria thinking traces. On household wealth, satelli
    
[^215]: ForgetProbe：基于主语-关系探测的选择性持续遗忘

    ForgetProbe: Selective Continual Unlearning through Subject-Relation Probing

    [https://arxiv.org/abs/2612.08237](https://arxiv.org/abs/2612.08237)

    本文提出ForgetProbe方法，通过在冻结模型隐状态上训练主语和关系双头部线性探测器，仅在两者同时触发时才拒绝回答，从而实现低泄露且可逐条撤销的选择性持续遗忘。

    

    持续遗忘机制会在遗忘请求到达时对其进行处理，但一个请求可能仅覆盖模型知识中的一小部分。例如，一位患者可能希望模型拒绝透露其医疗信息，但仍然能够回答关于其职业以及其他患者记录的问题。在我们的实验中，现有方法往往难以在实现低泄露的同时保留原有知识，而那些将请求写入共享权重的方法也无法逐一撤销单个请求。我们提出了ForgetProbe，这是一种行为层面的方法，其建立在一个观察之上：遗忘请求 specifies 了一个主语（针对谁的信息）和一个关系（哪种类型的信息）。对于每个请求，ForgetProbe 在冻结模型的隐状态上训练一个线性探测器（linear probe），其中包含一个针对主语的头部和一个针对关系的头部。只有当两个头部同时触发时，问题才会被拒绝，因此仅共享主语或仅共享关系的问题仍然可以得到回答。探测器在训练完成后被冻结，并可在需要时删除。

    arXiv:2612.08237v1 Announce Type: cross  Abstract: Continual unlearning handles forgetting requests as they arrive, but a request may cover only a narrow part of a model's knowledge. A patient may want a model to withhold their medical information while still answering questions about their occupation and other patients' records. In our experiments, existing methods often fail to combine low leakage with preserved knowledge, and those that write requests into shared weights cannot undo one request at a time. We introduce ForgetProbe, a behavioral method built on the observation that a forgetting request specifies a subject (whose information) and a relation (which kind). For each request, ForgetProbe trains a linear probe on the frozen model's hidden states, with one head for its subjects and one for its relations. A question is refused only when both heads fire, so questions sharing only the subject or only the relation are still answered. Probes are frozen once trained and deleted on
    
[^216]: CoFE：通过多模态大语言模型中的粗细结合编码推进视觉文档理解

    CoFE: Advancing Visual Document Understanding with Coarse-plus-Fine Encoding in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.08174](https://arxiv.org/abs/2612.08174)

    CoFE提出粗细结合差分分辨率编码框架，同时以原生分辨率和缩略图分辨率编码文档页面并高效精简融合特征，解决了视觉文档理解中图像清晰度与上下文开销之间的矛盾。

    

    本文研究视觉文档理解（VDU），即多模态大语言模型（MLLM）直接对扫描文档进行阅读理解，而无需事先进行基于OCR的解析。我们揭示了当前主流视觉编码器中存在的一个矛盾：非原生分辨率编码以牺牲图像清晰度为代价压缩视觉上下文，而原生分辨率编码虽然保留了精细细节，却带来上下文开销问题。我们提出CoFE来化解这一矛盾，这是一个建立在粗细结合差分分辨率编码之上的MLLM增强与微调框架。受人类先浏览缩略图以定位信息丰富区域的启发，CoFE：1）使用分辨率条件LoRA对视觉流进行分支，并以原生分辨率和缩略图分辨率对页面进行编码；2）通过级联可学习查询重采样和缩略图门控掩码来精简原生分辨率特征；3）将精简后的特征与（原文摘要在此处截断）

    arXiv:2612.08174v1 Announce Type: cross  Abstract: This paper studies visual document understanding (VDU), where a multimodal large language model (MLLM) performs reading comprehension directly on scanned documents without preceding OCR-based parsing. We disclose a conflict in prevalent visual encoders: \textbf{non-native-resolution encoding} compacts the visual context by sacrificing image definition, whereas \textbf{native-resolution encoding} preserves fine details but suffers context overhead. We untie this knot with CoFE, an MLLM augmentation and fine-tuning framework built upon Coarse-plus-Fine differential-resolution Encoding. Inspired by human scanning a thumbnail, thereby locating informative regions, CoFE 1) branches the visual stream with resolution-conditioned LoRA and encodes a page at native and thumbnail resolutions, 2) reduces native-resolution features through cascaded learnable-query resampling and thumbnail-gated masking, and 3) concatenates the reduced features with
    
[^217]: 通过结构化深思与归因学习语言模型的集合值生成

    Learning Set-Valued Generation for Language Models through Structured Deliberation and Attribution

    [https://arxiv.org/abs/2612.08167](https://arxiv.org/abs/2612.08167)

    提出SODA方法，通过围绕候选提案的结构化深思与归因机制改进GRPO，使语言模型能够完成需要输出集合值结果（需同时评估元素正确性与覆盖率、冗余度、多样性等集合属性）的推理任务。

    

    基于可验证奖励的强化学习（RLVR）通过基于结果的监督提升了大型语言模型的推理能力，并在具有单一可验证答案的任务上取得了显著成功。然而，一些现实世界的推理任务需要集合值生成，即要求语言模型生成一个内容与大小取决于输入的集合。对此类输出的评估必须同时考虑元素的正确性以及集合层面的属性，如覆盖率、冗余度或多样性。在这类设置中，标准的组相对策略优化（GRPO）会为整个推理轨迹分配同质的优势，无法区分各个组成部分的异质性贡献。为解决这一局限，我们提出了通过深思与归因实现结构化优化（SODA），该方法围绕候选提案组织深思过程……

    arXiv:2612.08167v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) improves the reasoning capabilities of large language models through outcome-based supervision and has achieved substantial success on tasks with a single verifiable answer. However, some real-world reasoning tasks call for set-valued generation, which requires a language model to produce a collection whose contents and size depend on the input. Evaluation must account for both element correctness and collective properties such as coverage, redundancy, or diversity. In such settings, standard group relative policy optimization (GRPO), which assigns a homogeneous advantage to the entire reasoning trajectory, fails to distinguish the heterogeneous contributions of individual components. To address this limitation, we introduce \textbf{S}tructured \textbf{O}ptimization via \textbf{D}eliberation and \textbf{A}ttribution (SODA), which organizes deliberation around candidate proposal and 
    
[^218]: 删除一个词的视觉token并不能删除这个词：视觉编码器会把它复制进“读取token”中

    Deleting a Word's Visual Tokens Does Not Delete the Word: Vision Encoders Copy It into Reader Tokens

    [https://arxiv.org/abs/2612.08141](https://arxiv.org/abs/2612.08141)

    研究发现部分视觉编码器会把印刷词复制到约六分之一的图像token（“读取token”）中，因此仅删除词本身的token并不能真正从模型中移除该词，这对视觉token剪枝和遮蔽方法有重要启示。

    

    视觉-语言模型将图像作为视觉token网格接收，而token剪枝、合并与遮蔽操作都假设每个token承载的是其所处图像块显示的内容。我们通过在十二个模型中选定深度删除印刷词、人脸和物体的token，并将每次删除与像素遮挡进行比较，来检验这一假设。来自三个模型家族的六个编码器会把一个印刷词复制到约六分之一的图像token中，我们称这些token为该词的“读取者”（readers）。其他模型则在解码器中从该词自身的token读取这个词。我们在校准后固定的一条规则可以从一次前向传播中选出这些读取者。在删除该词token的同时删除这些读取者会使这个词消失；将另一个词的状态植入这些读取者会使模型报出那个词；而阻断对这个词所在图像块的注意力则阻止了这种复制。文本的位置和周围的图像决定了哪些token成为读取者，而与写入的是哪个词无关。当一个剪枝器对Qwen3-VL-8B保留11%的token时……

    arXiv:2612.08141v1 Announce Type: cross  Abstract: Vision-language models receive an image as a grid of visual tokens, and token pruning, merging and redaction assume that each token carries what its cell shows. We test this assumption by deleting the tokens of printed words, faces and objects at chosen depths in twelve models and comparing each deletion with pixel occlusion. Six encoders from three model families copy a printed word into about a sixth of the image's tokens, which we call its readers. The other models read the word from its own tokens in the decoder. A rule that we froze after calibration selects the readers from one forward pass. Deleting them with the word's tokens removed the word, patching another word's states into them made the model name that word, and blocking attention to the word's patches prevented the copy. The position of the text and the surrounding image decide which tokens become readers, whichever word is written. When a pruner kept 11% of Qwen3-VL-8B'
    
[^219]: 在混合线性注意力视觉语言模型中定位视觉信息：对KV缓存、循环状态与卷积缓存的免训练干预

    Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache

    [https://arxiv.org/abs/2612.08134](https://arxiv.org/abs/2612.08134)

    该论文通过免训练的单次记忆干预实验发现，混合线性注意力视觉语言模型中的图像信息主要存储在线性注意力层的循环状态中，而非视觉token的KV缓存中，从而质疑了现有KV缓存压缩方法的前提假设。

    

    arXiv:2612.08134v1 公告类型： cross。摘要：将线性注意力层与softmax注意力层交错使用的混合视觉语言模型，会把图像读入两种记忆：注意力层中视觉token的键值（KV）行，以及线性注意力层中固定大小的循环状态。现有的视觉token剪枝和多模态KV缓存压缩方法都假设图像存在于前者之中，而我们要问的是：它究竟存在于哪里。在Qwen3.5-0.8B（一个采用早期融合的Gated DeltaNet混合模型）上，我们在最后一个图像token之后对其中一种记忆进行一次干预，然后让问题和答案读取被修改后的记忆。通过以无图像运行和未修改运行作为基准锚点的数据集级任务准确率比值，来衡量每种记忆各自保留了图像贡献的多少，并使用配对自助法置信区间，在DocVQA、ChartQA、TextVQA和POPE上进行评估。结果显示：移除视觉KV行后，在三个阅读任务上最多只保留图像增益的7%，在POPE上保留53%；而移除循环状态则保留66-97%……

    arXiv:2612.08134v1 Announce Type: cross  Abstract: Hybrid vision-language models that interleave linear-attention layers with softmax attention read an image into two memories: the key-value (KV) rows of the visual tokens in the attention layers, and a fixed-size recurrent state in the linear-attention layers. Visual-token pruning and multimodal KV-cache compression assume the image lives in the first. We ask where it actually lives. On Qwen3.5-0.8B (a Gated DeltaNet hybrid with early fusion) we alter one memory once, right after the last image token, and let the question and answer read the altered memory. A dataset-level ratio of task accuracy, anchored at a no-image run and an unaltered run, measures how much of the image's contribution each memory retains, with paired bootstrap intervals, on DocVQA, ChartQA, TextVQA and POPE. Removing the visual KV rows leaves at most 7% of the image's gain on the three reading tasks and 53% on POPE; removing the recurrent state leaves 66-97% while
    
[^220]: 通过视觉-语言模型的语言工作空间解读与引导视觉令牌

    Interpreting and Steering Visual Tokens through the Verbal Workspace of Vision-Language Models

    [https://arxiv.org/abs/2612.08118](https://arxiv.org/abs/2612.08118)

    提出仅在文本上拟合的雅可比透镜（J-lens），将 VLM 的视觉令牌解码为模型可读写的“语言工作空间”，实现对视觉识别的解读、删除与注入操控。

    

    可解释性工具能够以语言模型自身的词汇来读取和引导语言模型，但对于视觉-语言模型（VLM）的视觉令牌，这些工具一直无法透明解读。我们证明，仅在文本上拟合的雅可比透镜（J-lens）能够解码四个视觉-语言模型的视觉令牌。从早中期层开始，一个图像块的读出结果在很大程度上表现得像一个词语，其成功率高於 logit 透镜或多模态神经元方法。它的 J 空间——即模型的“语言工作空间”——既包含图像块中呈现的局部概念，也包含描述整幅图像的全局概念，且其跨层读出过程追踪了模型从物体到其外观与数量的视觉推理路径。删除这个 J 空间会移除模型在图像中所识别的大部分内容，而保留物体定位能力。向其写入内容则能让模型“看到”图中并不存在的东西，这在所有视觉令牌上可靠生效，也能在模型注意力集中的局部区域生效，且被替换的概念会延续到后续推理步骤中。

    arXiv:2612.08118v1 Announce Type: cross  Abstract: Interpretability tools read and steer language models in their own vocabulary, but the visual tokens of vision-language models (VLMs) have remained opaque to them. We show that a Jacobian lens (J-lens) fitted on text alone decodes the visual tokens of four VLMs. From the early-middle layers on, a patch reads out much like a word, more often than with the logit lens or multimodal neurons. Its J-space, the model's verbal workspace, holds local concepts, present in the patch, or global concepts that describe the whole image, and its readout across layers traces the model's visual reasoning from objects to their appearance and counts. Deleting this J-space takes away much of what the model recognizes in the image and spares object localization. Writing into it makes the model see what is not in the picture, reliably across all visual tokens and locally where the model attends, and swapped concepts carry through later reasoning steps. Every
    
[^221]: RailVaani：面向实体丰富的铁路广播的优化双语ASR流水线

    RailVaani: An Optimized Bilingual ASR Pipeline for Entity-Rich Railway Announcements

    [https://arxiv.org/abs/2612.08004](https://arxiv.org/abs/2612.08004)

    该论文提出RailVaani——面向印度铁路广播的低延迟印地-英双语ASR流水线，并构建首个真实铁路广播双语标注语料库RailKosh，通过LoRA微调结合数据库感知后处理，显著提升了列车号、站台等关键实体的乘客相关任务得分。

    

    铁路广播的自动语音识别（ASR）由于嘈杂的环境和密集、实体丰富的内容而极具挑战性。我们提出了RailVaani，一个面向印度铁路公共广播（PA）播报的低延迟双语（印地语-英语）ASR流水线，并在RailKosh上进行了基准测试——RailKosh是首个真实铁路广播音频的双语标注语料库（1,513个片段：1,000个英语，513个印地语；涵盖53个车站；包含金标准转录和实体标签）。我们评估了ASR基线及其LoRA微调变体并结合数据库感知（DB-aware）后处理（PP），采用WER和任务得分（列车号准确率、站台准确率和广播类型宏F1的平均值）作为评估指标，因为任务得分是该领域与乘客更相关的指标。我们的主要发现：（i）在英语广播上，我们部署的系统（Whisper Small + LoRA + PP）在实时因子（RTF）为0.75的情况下达到69.8%的任务得分；更大的变体（Qwen3-ASR-0.6B + LoRA + PP）可与Google STT相媲美

    arXiv:2612.08004v1 Announce Type: cross  Abstract: Automatic Speech Recognition (ASR) for railway announcements is challenging due to noisy environments and dense, entity-rich content. We introduce RailVaani, a low-latency bilingual (Hindi-English) ASR pipeline for Indian railway public address (PA) announcements, benchmarked on RailKosh -- the first bilingual annotated corpus of real railway PA audio (1,513 clips: 1,000 English, 513 Hindi; 53 stations; gold transcripts and entity labels). We evaluate ASR baselines and their LoRA fine-tuned variants with database-aware (DB-aware) post-processing (PP), using WER and task score (mean of train number accuracy, platform accuracy, and announcement-type macro-F1), as task score is the more passenger-relevant metric for this domain. Our key findings: (i) on English PA, our deployed system (Whisper Small + LoRA + PP) achieves 69.8% task score at a real-time factor (RTF) of 0.75; a larger variant (Qwen3-ASR-0.6B + LoRA + PP) matches Google STT 
    
[^222]: 使用改进的标准化谷歌距离基于维基百科和WordNet测量语义相关性

    Semantic Relatedness measurement from Wikipedia & WordNet using modified Normalized Google Distance

    [https://arxiv.org/abs/2612.08000](https://arxiv.org/abs/2612.08000)

    提出一种结合维基百科数据与WordNet的改进标准化谷歌距离方法来计算词间语义相关性，实验证明其结果与人类直觉显著相关。

    

    自然语言处理中的许多应用需要对词与词之间的语义相关性进行量化。现有基于WordNet的方法在处理非词典词汇、专业术语或某些专有名词时会失效。词汇的含义会随时间演变，而这些变化并未反映在WordNet中。然而，WordNet也不可忽视，因为它既考虑了语言的语义，也考虑了其上下文含义。因此，我们提出了一种方法，利用维基百科的数据和WordNet的Brown语料库，通过改进形式的标准化谷歌距离来计算语义相关性。该改进的NGD结合了从WordNet获取的词义以及词汇在维基百科数据中的出现情况。通过在一组选定的词对上进行的实验，我们发现所提出的方法计算出的相关性与人类直觉显著相关。

    arXiv:2612.08000v1 Announce Type: new  Abstract: Many applications in natural language processing require semantic relatedness between words to be quantified. Existing WordNet based approaches fail in case of non-dictionary words, jargons or some proper nouns. Meaning of terms evolve over years which have not been reflected in WordNet. However, WordNet cannot be ignored as it considers the semantics of the language along with its contextual meaning. Hence, we propose a method which uses data from Wikipedia and WordNet's Brown corpus to calculate semantic relatedness using modified form of Normalized Google Distance (NGD). NGD incorporates word sense derived from WordNet and occurrence over the data from Wikipedia. Through experiments we performed on a set of selected word pairs, we found that the proposed method calculates relatedness that significantly correlates human intuition.
    
[^223]: DECAL：面向多模态图像生成方面级对齐评估的一致性与分解理论

    DECAL: A Consistency and Decomposition Theory for Aspect-Level Alignment Evaluation of Multi-Modal Image Generation

    [https://arxiv.org/abs/2612.07999](https://arxiv.org/abs/2612.07999)

    该论文提出 DECAL 理论，首次为基于 VLM 评判者的方面级对齐评估建立形式化的一致性保证，并通过方差缩减定理证明了方面级分解相比整体打分能够持续降低估计方差。

    

    多模态图像生成模型正越来越多地由视觉-语言模型（VLM）评判者进行评估，这些评判者会对生成图像与其条件提示之间的对齐程度进行打分。尽管近期的基准测试显示此类评判者与人类评估具有很强的相关性，但这些估计器的理论地位一直不明确：不存在正式的一致性保证，方面级分解相对于整体打分的经验优势缺乏解释，且生成器排名在评判者扰动下的稳定性也是未知的。我们提出了 DECAL，一种具有分解意识、面向方面级对齐评估的一致性理论。我们将对齐分数建模为一个潜在泛函，将 VLM 评判者建模为有界偏差估计器，随后证明了一个具有显式一致性速率的有限样本集中不等式，以及一个方差缩减定理，表明方面分解能够随跨方面查询噪声持续降低估计方差。

    arXiv:2612.07999v1 Announce Type: new  Abstract: Multi-modal image generation models are increasingly evaluated by vision-language model (VLM) judges that score the alignment between a generated image and its conditioning prompt. While recent benchmarks report strong human correlation for such judges, the theoretical status of these estimators has remained opaque: no formal consistency guarantee exists, the empirical advantage of aspect-level decomposition over holistic scoring lacks an explanation, and the stability of generator rankings under judge perturbation is unknown. We propose DECAL, a decomposition-aware consistency theory for aspect-level alignment evaluation. We model the alignment score as a latent functional and the VLM judge as a bounded-bias estimator, then prove a finite-sample concentration inequality with an explicit consistency rate, a variance-reduction theorem showing that aspect decomposition reduces estimation variance continuously in the cross-aspect query-nois
    
[^224]: “神经网络工件作为新型数据模态”研讨会格式说明

    Formatting Instructions For Workshop on Neural Network Artifacts as a New Data Modality

    [https://arxiv.org/abs/2612.07921](https://arxiv.org/abs/2612.07921)

    研究发现语言模型对自身内部状态的言语化报告并非真正的内省式访问，而只是基于相关输入线索的重构——当提示内容与被因果编辑的内部概念方向冲突时，模型完全跟随输入而完全忽略被编辑的内部方向。

    

    近期的研究表明，某些语言模型的内部表征特别容易被语言报告所访问，这引出了模型或许可以被训练来忠实地描述自身内部状态的可能性。我们测试这种言语化报告究竟反映了真正的内部访问能力，还是仅仅是从相关联的输入线索中进行重构。我们在 GPT-2（124M）、Qwen2-0.5B-Instruct 和 Llama-3.1-8B-Instruct 三个模型上，于中间层对概念方向进行因果编辑，并训练轻量级的 LoRA 适配器来报告被编辑的概念。在标准的相关性训练条件下，三个模型都达到了近乎完美的报告准确率，并且能够泛化到未见过的层、位置和干预强度。然而，这种表面上的成功在去相关测试中彻底崩塌——该测试中提示内容与被编辑的方向相冲突：方向遵循准确率降至 0%，输入遵循准确率达到 100%，方向遵循指数为 -1.0。

    arXiv:2612.07921v1 Announce Type: cross  Abstract: Recent work suggests that some language-model representations are especially accessible for verbal report, raising the possibility that models could be trained to faithfully describe their own internal states. We test whether such verbalization reflects genuine internal access or merely reconstruction from correlated input cues. Across GPT-2 (124M), Qwen2-0.5B-Instruct, and Llama-3.1-8B-Instruct, we causally edit concept directions at intermediate layers and train lightweight LoRA adapters to report the edited concept. Under standard correlated training, all three models achieve near-perfect reporting accuracy and generalize across unseen layers, positions, and intervention strengths. However, this apparent success collapses under a \emph{decorrelation} test in which prompt content conflicts with the edited direction: direction-following accuracy falls to 0\%, input-following reaches 100\%, and the direction-following index is $-1.0$ f
    
[^225]: 运行时精确、静止时压缩：面向混合大语言模型服务的高效槽位循环状态缓存

    Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving

    [https://arxiv.org/abs/2612.07603](https://arxiv.org/abs/2612.07603)

    StateTier通过让每个请求只持有一个fp32全精度运行状态、而对静止缓存状态沿值轴量化压缩（并可证明递归会约束其量化误差），在几乎不损失推理精度的前提下大幅节省混合LLM服务中的状态槽位内存。

    

    混合语言模型用线性注意力或状态空间层替代大部分注意力层，这些层携带固定大小的循环状态。在服务过程中，这种状态是稀缺资源：前缀缓存需要它的副本，而现有引擎要么为每个请求预留多个全精度状态槽位，这限制了并发性且导致内存闲置，要么压缩运行中的状态，这会导致最多11个点的推理准确率损失。我们证明这一两难困境源于对状态的两种不同用途采用了同一种精度。运行状态在每个token都会被重写，因此其舍入误差会按注意力头的记忆长度成比例累积；而静止状态（作为快照或缓存前缀保存）只会被舍入一次，我们证明当状态沿其值轴进行量化时，递归过程会收缩该误差，并将其约束在每个输出通道内。因此StateTier采用运行时精确、静止时压缩的策略：每个请求拥有一个单一的fp32运行状态……

    arXiv:2612.07603v1 Announce Type: cross  Abstract: Hybrid language models replace most attention layers with linear-attention or state-space layers that carry a fixed-size recurrent state. In serving, this state is the scarce resource: prefix caching needs copies of it, and engines either reserve several full-precision state slots per request, which caps concurrency while memory sits idle, or compress the running state, which costs up to 11 points of reasoning accuracy. We show that this dilemma comes from giving one precision to two different uses of the state. A running state is rewritten at every token, so its rounding errors accumulate in proportion to a head's memory length; a resting state, held as a snapshot or a cached prefix, is rounded once, and we prove that the recurrence contracts this error and bounds it per output channel when the state is quantized along its value axis. StateTier therefore runs exact and rests compressed: each request owns a single fp32 running state, e
    
[^226]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^227]: RSR-Edit：通过阶段特定精炼抑制上下文知识回滚

    RSR-Edit: Suppressing Contextual Knowledge Rollback via Stage-Specific Refinement

    [https://arxiv.org/abs/2612.06917](https://arxiv.org/abs/2612.06917)

    本文从事实回忆的三阶段机制出发揭示上下文知识回滚的计算路径，并提出RSR-Edit方法，通过阶段特定的精炼手段抑制编辑后的模型在包含过时事实的上下文中回退到原始答案。

    

    知识编辑无需完整重新训练即可更新大语言模型中的特定事实关联。在实际部署中，提示词可能包含提及过时事实的上下文。在这种情况下，尽管编辑后的模型在干净提示词上能够产出目标答案，却可能回退到原始答案，这种现象被称为上下文知识回滚。现有工作已经识别出与回滚相关的组件，或对上下文表示进行全局正则化，但原始知识被重新激活的计算路径仍不明确。在本工作中，我们从事实回忆的角度研究上下文知识回滚。阶段特定的干预提供了与三阶段解释相一致的证据：与旧事实相关的前缀与早期层中主题多层感知机（MLP）键表示的变化相关联，对中间层注意力的干预会影响向预测方向的传播……（摘要原文在此处截断）

    arXiv:2612.06917v1 Announce Type: cross  Abstract: Knowledge editing updates specific factual associations in large language models without full retraining. In deployment, prompts may include contexts that mention outdated facts. Under such conditions, an edited model may revert to the original answer despite producing the target answer on the clean prompt, a phenomenon known as contextual knowledge rollback. Existing work has identified rollback-related components or regularized contextual representations globally, but the computational pathway through which original knowledge is reactivated remains unclear. In this work, we investigate contextual knowledge rollback through the lens of factual recall. Stage-specific interventions provide evidence consistent with a three-stage account: old-fact-related prefixes are associated with changes in early-layer subject multilayer perceptron (MLP) key representations, interventions on middle-layer attention affect propagation toward the predict
    
[^228]: 面向大语言模型事实性的证据图推理：基于信念函数融合的检索三元组方法

    Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples

    [https://arxiv.org/abs/2612.06456](https://arxiv.org/abs/2612.06456)

    提出基于Dempster-Shafer证据理论的证据图推理方法，将检索到的证据结构化为知识图谱三元组，显式量化每个事实的支持与反驳证据并融合判定，使大语言模型的事实判断可检验、可解释，且在证据不足或冲突时能够弃权而不是强行给出结论。

    

    在论断验证任务中，检索增强生成（RAG）通过提供外部上下文来减少幻觉，但检索到的证据是在模型生成过程中被隐式结合的，因此每个事实对最终判定的影响无法被表示出来，即使证据薄弱或相互冲突，模型仍会返回判定结果。我们研究将证据结构化为由原子事实构成的知识图谱（KG）并显式建模每个事实的贡献，能否提升大语言模型（LLM）的事实一致性。我们提出了证据图推理方法，这是一种作用于知识图谱三元组上的Dempster-Shafer证据推理器，它（i）为每个事实赋予分级的支持与反驳证据，（ii）通过可组合的软逻辑算子融合这些证据，以及（iii）当融合后的证据质量不足以支持任何判定时选择弃权并推迟回答。该聚合过程是一种显式计算，因此每个事实对结果的贡献是可检验的，而非推断所得。（原文摘要至此处截断，后续实验部分信息不完整）

    arXiv:2612.06456v1 Announce Type: cross  Abstract: In claim verification, retrieval-augmented generation (RAG) reduces hallucination by supplying external context, but the retrieved evidence is combined inside the model's generation, so each fact's influence on the verdict is not represented, and a verdict is returned even when the evidence is weak or conflicting. We study whether structuring that evidence as a knowledge graph (KG) of atomic facts and explicitly modeling each fact's contribution can improve the factual consistency of large language models (LLMs).   We propose Evidential Graph Reasoning, a Dempster-Shafer reasoner over knowledge-graph triples that (i) attributes graded support and refutation to each fact, (ii) fuses them through compositional soft-logic operators, and (iii) abstains and defers when the fused mass supports no verdict. The aggregation is an explicit computation, so each fact's contribution to the outcome is inspectable rather than inferred.   Across AVeri
    
[^229]: USC AIHub：面向高等教育共享生成式AI基础设施的设计与实证特性分析

    USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education

    [https://arxiv.org/abs/2612.06141](https://arxiv.org/abs/2612.06141)

    本文提出了USC AIHub——一个基于四块H100 GPU、集成开源工具栈的大学自托管共享生成式AI平台，并通过学术问答、智能体编程、RAG和多模态图像理解四类工作负载的实证基准测试，系统表征了其在高等教育场景下的性能表现。

    

    高校面临着对生成式AI日益增长的需求，同时需要应对GPU算力容量、服务治理和模型集成方面的限制。我们提出了USC AIHub，这是一个由大学自托管的生成式AI服务，它将Open WebUI、LiteLLM、Ollama和vLLM集成在配备四块NVIDIA H100 GPU的服务器上。我们通过四类代表性工作负载对该平台进行特性表征：学术问答、智能体编程、检索增强生成（RAG）和多模态图像理解，并辅以并发推理基准测试。在跨五个模型的1,500个MMLU请求中，Nemotron实现了92.7%的端到端任务成功率，而GPT-OSS-20B达到91.3%的成功率，中位延迟为0.62秒。GPT-OSS-20B的直接生成通过了92.1%的HumanEval任务，优于所评估的Codex配置，同时所需运行时间显著更少，且在首次Codex运行中报告的token消耗也更少。RAG提高了任务成功率……

    arXiv:2612.06141v1 Announce Type: new  Abstract: Universities face growing demand for generative AI while managing constraints in GPU capacity, service governance, and model integration. We present USC AIHub, a university-hosted generative AI service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a server equipped with four NVIDIA H100 GPUs. We characterize the platform through four representative workload families: academic question answering, agentic programming, retrieval-augmented generation (RAG), and multimodal image understanding, complemented by a concurrent inference benchmark.   On 1,500 MMLU requests across five models, Nemotron achieves 92.7\% end-to-end task success, while GPT-OSS-20B achieves 91.3% with a median latency of 0.62 seconds. Direct GPT-OSS-20B generation passes 92.1% of HumanEval tasks, outperforming the evaluated Codex configurations while requiring substantially less runtime and fewer reported tokens in the first Codex run. RAG improves task success fr
    
[^230]: 第二意见还是回声？测量大语言模型同行评审各阶段的共同错误

    Second Opinions or Echoes? Measuring Shared Errors Across LLM Peer Review Stages

    [https://arxiv.org/abs/2612.05742](https://arxiv.org/abs/2612.05742)

    八个来自不同模型家族的大语言模型审稿人集体评分能力仅相当于2.4-3.0名人类审稿人，它们之间存在高度相关的共同错误，且这种共同错误在同行评审的各个阶段持续存在。

    

    同行评审委员会依赖于独立的审稿人来发现不同的弱点并相互纠正。我们测试了由来自不同模型家族的多达八个大语言模型（LLM）审稿人组成的评审小组是否也能做到这一点。在2021至2025年间提交给六个机器学习会议的1,404篇论文中，我们将LLM评分与四个阶段的人类评判记录进行了对比：独立评审、反驳、讨论以及领域主席决定。单个LLM的评分与人类审稿人的一致性不亚于人类审稿人彼此之间的一致性，其中Kimi K3表现最强。令人惊讶的是，八个LLM对论文的评分能力仅相当于2.4-3.0名人类审稿人：即使将它们的评分汇总，它们仍会遗漏人类提出的33-47%的弱点，而且它们评分错误之间的相关性是人类审稿人的两到四倍。在反驳、讨论和领域主席决定等阶段，这些LLM审稿人的评分共同变动，其共同错误持续存在。我们测试了六种补救措施，例如多样化模型选择、突出被遗漏的弱点、以及抑制（原文在此处截断）。

    arXiv:2612.05742v1 Announce Type: new  Abstract: Peer review committees rely on independent reviewers to catch different weaknesses and correct one another. We test whether this holds for panels of up to eight LLM reviewers from different model families. Across 1,404 submissions to six machine learning conferences (2021-2025), we compare against recorded human judgments from four stages: independent review, rebuttal, discussion, and area chair decision. Individual LLM scores agree with human reviewers as well as other humans, with Kimi K3 the strongest. Surprisingly, eight LLMs score papers only as well as 2.4-3.0 human reviewers: even pooled, they miss 33-47% of human-raised weaknesses, and their scoring errors are two to four times as correlated as human reviewers'. Through rebuttal, discussion, and the area chair's decision, the reviewers move together and their shared errors persist. We test six remedies, such as diversifying models, highlighting missed weaknesses, and discouraging
    
[^231]: 一群不守规矩的机器人！对生成式AI聊天机器人服务遵守robots.txt情况的蜜罐审计

    A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt

    [https://arxiv.org/abs/2612.05667](https://arxiv.org/abs/2612.05667)

    本研究首次对生成式AI聊天机器人服务的robots.txt合规性开展受控蜜罐审计——通过部署24个带有四种同意信号设置的合成科研人员主页并每日探测120天——揭示了各服务商在训练、索引与检索等不同管道间遵守同意信号的不一致与违规现象。

    

    生成式AI聊天机器人服务日益通过检索和综合网络内容来回答用户提问，这加剧了围绕抓取开放网络之机器人的紧张关系。在缺乏其他低门槛技术解决方案的情况下，机器人排除协议（robots.txt）仍是网站发布者授予或拒绝机器人访问其内容的主要方式。这一自愿同意体系正处于危机之中，然而此前的证据大多是观察性的，据我们所知，目前尚无针对生成式AI聊天机器人服务合规性的受控审计。此外，提供商如今为训练数据收集、搜索索引和提示时检索运行着相互独立的管道，因此在一个管道中遵守同意信号并不意味着会延续到另一个管道。我们对六家聊天机器人服务开展了受控蜜罐审计：我们发布了24个合成的科研人员主页，每个主页分别置于四种同意信号设置之一，并通过提供商API每日进行探测，持续120天，同时对结果进行比较……（原文摘要在此处截断）

    arXiv:2612.05667v1 Announce Type: new  Abstract: Generative AI chatbot services increasingly answer user prompts by retrieving and synthesising web content, intensifying tensions over the bots that scour the open web. In the absence of other low-barrier technical solutions, the Robots Exclusion Protocol (robots.txt) remains the primary way for web publishers to grant or deny bots access to their content. This voluntary consent system is in crisis, yet prior evidence is largely observational, and to our knowledge no controlled audit of GenAI chatbot services' compliance exists. Moreover, providers now run separate pipelines for training data collection, search indexing, and prompt-time retrieval, so honouring a consent signal in one pipeline need not carry over to another. We ran a controlled honeypot audit of six chatbot services: we published 24 synthetic researcher profiles, each under one of four consent-signal settings, probed them daily through provider APIs for 120 days, and comp
    
[^232]: MMSearchArt：利用可扩展的合成任务混合训练统一的多模态深度研究智能体

    MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures

    [https://arxiv.org/abs/2612.05121](https://arxiv.org/abs/2612.05121)

    该论文提出 MMSearchArt——一个统一的多模态深度研究智能体，通过视觉在环的数据合成框架生成可扩展的合成任务混合，培养视觉定位、跨模态证据检索和证据组织三大可泛化研究能力，以应对异构信息需求和特定任务要求。

    

    多模态深度研究智能体通过多样化的外部信息源来扩展其内部知识。其有效性取决于三项核心能力：视觉定位、跨模态证据检索，以及证据的组织与呈现。这些能力支撑着从针对性的视觉问答到开放式研究等广泛任务。然而，现有系统主要聚焦于任务特定的优化和预定义的工作流程，限制了其在不同任务和环境中的适应性。我们提出了 MMSearchArt，一个统一的多模态深度研究智能体，它培养这些可泛化的研究能力，以应对异构的信息需求并满足任务特定的要求。为此，我们开发了一个视觉在环（vision-in-the-loop）的数据合成框架，能够生成涵盖多种跨模态推理模式的、具有视觉客观性的问答任务和开放式研究任务。我们合成了长……（摘要内容在此处截断）

    arXiv:2612.05121v1 Announce Type: new  Abstract: Multimodal deep research agents extend internal knowledge with diverse external information sources. Their effectiveness depends on three core capabilities: visual grounding, cross-modal evidence seeking, and evidence organization and presentation. These capabilities underpin a broad spectrum of tasks, from targeted visual question answering to open-ended research. However, existing systems predominantly focus on task-specific optimization and predefined workflows, limiting their adaptability across tasks and environments. We present MMSearchArt, a unified multimodal deep research agent that develops these generalizable research capabilities to address heterogeneous information needs and satisfy task-specific requirements. To this end, we develop a vision-in-the-loop data synthesis framework that generates both visually objective answering and open-ended research tasks spanning diverse cross-modal reasoning patterns. We synthesize long-h
    
[^233]: 多性是可测量的，而非假设的：从真实订单历史生成记忆评估

    Diversity Is Measured, Not Assumed: Generating Memory Evaluations from Real Order Histories

    [https://arxiv.org/abs/2612.04967](https://arxiv.org/abs/2612.04967)

    该论文提出了PantryBenchGen流水线，能够从真实订单历史中大规模自动生成具有可测量多样性的消费者记忆评估基准，并将记忆质量评估与下游智能体行为解耦。

    

    个性化对智能体商务体验至关重要，而个性化又依赖于消费者记忆。该领域大多数记忆基准测试是在记忆的下游评估智能体，将记忆质量与智能体行为和测试框架混为一谈。我们提出了PantryBenchGen，这是一个从订单历史中大规模生成消费者记忆基准的流水线，并在公开的Delivery Hero推荐数据集（DHRD）上运行了该流水线。每个问题由一个受最多五个语义轴（记忆类型、查找类型、动词、名词、情境）约束的大语言模型起草。随后由大语言模型评判者根据消费者订单历史中的证据对问答对进行评估。被判定为缺乏支持的问题则转化为弃答问题，用于测试幻觉。通过开源NLP工具Stanza进行的确定性解析器检查，确认每个问题与其固定语义轴的意图相匹配。我们的流水线使问题多样性可以作为一种多样性指标进行测量（……

    arXiv:2612.04967v1 Announce Type: new  Abstract: Personalization is crucial to the agentic commerce experience, and is in turn dependent on consumer memory. Most benchmarks for memory in this space evaluate an agent downstream of memory, confounding memory quality with agent behavior and harness. We present PantryBenchGen, a pipeline that generates consumer memory benchmarks at scale from order histories, and we run it on the public Delivery Hero Recommendation Dataset (DHRD). Each question is drafted by an LLM constrained by up to five semantic axes (memory type, lookup type, verb, noun, situation). LLM judges then evaluate the question-answer pair against evidence in the consumer's order history. Questions deemed unsupported then become abstention questions to test for hallucination. A deterministic parser check with Stanza, an open-source NLP tool, confirms that each question matches the intent of its fixed semantic axes. Our pipeline makes question diversity measurable as variety (
    
[^234]: 以和平回击！基于人物角色引导的离散随机过程用于条件化反仇恨言论生成

    Counter with peace! Persona-guided Discrete Stochastic Processes for Conditioned Counterspeech Generation

    [https://arxiv.org/abs/2612.03629](https://arxiv.org/abs/2612.03629)

    本文提出了基于甘地和曼德拉和平主义哲学的反仇恨言论语料库PeaceCONAN及人物角色引导的离散扩散框架PULSE，通过向量量化学习人物风格表示并结合连续时间马尔可夫链动态调制生成过程，性能超越36个基线模型。

    

    圣雄甘地和纳尔逊·曼德拉这样的和平倡导者会如何回应网络上的仇恨言论呢？现有的反仇恨言论生成器通常产生笼统的回应，或者仅基于宽泛的社会语用意图和情绪进行条件化，忽视了具有影响力的哲学人物所采用的修辞策略。我们提出了PeaceCONAN，一个包含9,792条反仇恨言论实例的语料库，这些实例以甘地和曼德拉的和平主义哲学为基础；同时提出了PULSE，一个用于反仇恨言论生成的人物角色引导离散扩散框架。PULSE通过向量量化学习特定人物的风格表示，并使用连续时间马尔可夫链建模将其与上下文特征融合。在一个两阶段的流水线中，学习到的潜在风格编码通过动态调节词元级别的转移速率来引导逆向扩散过程。在大量实验中，PULSE超越了36个基线模型，将ROUGE-1和BERTScore提升了约3个百分点。

    arXiv:2612.03629v1 Announce Type: new  Abstract: How might peace advocates such as Mahatma Gandhi and Nelson Mandela respond to hate speech online? Existing counterspeech generators often produce generic responses or condition on broad socio-pragmatic intents and emotions, overlooking the rhetorical strategies of influential philosophical personas. We introduce PeaceCONAN, a corpus of 9,792 counterspeech instances grounded in the pacifist philosophies of Gandhi and Mandela, and PULSE, a persona-guided discrete diffusion framework for counterspeech generation. PULSE learns persona-specific stylistic representations through vector quantization and fuses them with contextual features using a Continuous-Time Markov Chain formulation. In a two-phase pipeline, learned latent style codes guide the reverse diffusion process by dynamically modulating token-level transition rates. Across extensive experiments, PULSE outperforms 36 baselines, improving ROUGE-1 and BERTScore by approximately 3 poi
    
[^235]: Schema-Mem：面向长期对话知识的结构化动态记忆

    Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge

    [https://arxiv.org/abs/2612.03541](https://arxiv.org/abs/2612.03541)

    提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。

    

    长期对话智能体需要能够从非结构化对话历史中持续获取并维护用户特定知识的记忆系统。现有的LLM记忆方案往往依赖扁平文本存储或粗粒度摘要，存在冗余度高、事实依据薄弱的问题，难以在长期交互中对不断演变的信息进行推理。为解决这一问题，我们提出了Schema-Mem，一个受认知心理学图式理论启发的结构化、可演化的记忆框架，它将对话知识表示为事实级别的图式单元。Schema-Mem通过从每轮对话中提取关键事实、借助混合词汇-语义检索关联相关历史单元，并利用基于LLM的验证机制来精炼记忆以化解冲突并纳入新细节，从而增量式地构建一个相互连通的记忆图。在响应生成阶段，它执行多源检索以提供有事实依据的上下文信息。

    arXiv:2612.03541v1 Announce Type: new  Abstract: Long-term conversational agents require memory systems that continuously acquire and maintain user-specific knowledge from unstructured dialogue histories. Existing LLM memory solutions often rely on flat text storage or coarse summaries, which suffer from redundancy and weak factual grounding, making it difficult to reason over evolving information in long-term interactions. To address this issue, we propose \textit{Schema-Mem}, a structured and evolving memory framework inspired by Schema Theory in cognitive psychology, which represents conversational knowledge as fact-level schema units. Schema-Mem incrementally builds a connected memory graph by extracting key facts from each dialogue turn, linking related historical units through hybrid lexical-semantic search, and refining memory via LLM-based verification to resolve conflicts and incorporate new details. For response generation, it performs multi-source retrieval to provide ground
    
[^236]: UnCommit：通过“遗忘过度承诺”减少大语言模型的幻觉

    UnCommit: Unlearning Overcommitment to Reduce Hallucinations in Large Language Models

    [https://arxiv.org/abs/2612.03002](https://arxiv.org/abs/2612.03002)

    本文提出 UnCommit 训练后框架，首次将大模型“过度承诺”——即便数据无误仍倾向生成看似合理但无依据答案的行为倾向——作为一种可抑制的行为，通过估计低维表示子空间将其与正常回答和指令遵循区分开，从而有效减少幻觉。

    

    大语言模型经常产生幻觉，生成流畅但错误的答案，而不是承认自身的不确定性。大量先前的工作通过提升模型能力与事实依据、引入外部证据以及鼓励模型在不确定时拒答来缓解这一问题。然而尽管有这些努力，最近的研究表明，即使在无错误训练数据和明确拒答示例的情况下，模型在常见的训练与评估实践中仍保留一种持续生成看似合理但缺乏依据的续写的倾向。我们将这种倾向称为“过度承诺”。我们提出了 UnCommit，这是一个训练后框架，它将过度承诺视为一种需要被抑制的行为倾向，从而减少幻觉答案。UnCommit 估计出一个低维表示子空间，在该子空间中，过度承诺能够与正常的回答和一般的指令遵循行为区分开来……

    arXiv:2612.03002v1 Announce Type: cross  Abstract: Large language models often hallucinate, producing fluent yet incorrect answers rather than acknowledging uncertainty. A large body of prior work mitigates this problem by improving model capability and factual grounding, incorporating external evidence, and encouraging abstention under uncertainty. Despite these efforts, recent research suggests that, even with error-free training data and explicit abstention examples, models retain a persistent tendency to generate plausible but unsupported continuations under common training and evaluation practices. We call this tendency overcommitment. We propose Unlearning Overcommitment (UnCommit), a post-training framework that treats overcommitment as a behavioural tendency to be suppressed, thereby reducing hallucinated answers. UnCommit estimates a low-dimensional representation subspace in which overcommitment is distinguishable from legitimate answering and general instruction-following, t
    
[^237]: 边推理边引导：面向数学推理的经验驱动流式引导

    Guide as You Go: Experience-Driven Streaming Guidance for Mathematical Reasoning

    [https://arxiv.org/abs/2612.02997](https://arxiv.org/abs/2612.02997)

    提出了无需更新模型参数的流式引导框架E2SG，通过积累过去解答与纠错经验，在推理过程中实时识别易错步骤并提示求解器自查，从而提升多步数学推理的可靠性。

    

    在多步数学推理中，每一步都建立在之前的步骤之上。早期的错误可能会延续到后续步骤并不断累积，直到推理最终失败。实现可靠推理的一个重要问题是如何利用过去的纠错经验来识别容易出错的步骤，并决定何时提示模型在继续之前检查自己的工作。我们提出了E2SG（Experience to Streaming Guidance，经验到流式引导），一个流式引导框架，它利用过去的解答与纠错经验来识别常见的错误来源以及检查和修正推理的方法。当求解器智能体到达一个过去曾引发问题的步骤时，引导智能体可以基于当前已有的推理过程，提示求解器在继续之前检查该步骤。当答案完成后，系统会对答案进行验证，如有必要则进行修正，并利用完整的记录来更新其经验库。整个过程无需更新模型参数。我们评估了四个大型（原文在此处截断）

    arXiv:2612.02997v1 Announce Type: cross  Abstract: In multistep mathematical reasoning, each step builds on earlier ones. An early error can carry over to later steps and compound until the reasoning fails. An important question for reliable reasoning is how to use past corrections to recognize steps that are prone to error and decide when to prompt a model to check its work before it proceeds. We introduce E2SG (Experience to Streaming Guidance), a streaming guidance framework that draws on past solutions and corrections to identify common sources of error and ways to check and revise the reasoning. When the solver agent reaches a step that has caused problems in the past, the guidance agent can use the reasoning so far to prompt the solver to check that step before continuing. Once the answer is complete, the system verifies it, corrects it if needed, and uses the full record to update its experience library. The process requires no updates to model parameters. We evaluate four large
    
[^238]: 刷新还是重新加权？大语言模型强化学习中的两类训练-推理不匹配问题

    Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning

    [https://arxiv.org/abs/2612.02058](https://arxiv.org/abs/2612.02058)

    该论文揭示了大语言模型强化学习中训练-推理不匹配的两类问题——可通过权重刷新消除的滞后和刷新后依然存在的引擎差异，并证明有界重要性权重估计器存在由概率泄漏决定的偏差下限，从而统一解释了现有修正方法各自失效的原因。

    

    大语言模型的强化学习所使用的采样来自推理引擎，该引擎以低于训练器的精度运行较旧的权重，因此每次更新都是离策略的。现有的修正方法各自修复一个问题却暴露出另一个问题：截断重要性采样在量化采样下减慢学习速度，分数中心化在训练后期使策略过度尖锐化，而针对滞后的信任区域方法需要额外的第二次前向传播。我们证明这些失败是单一偏差分解中未受控项的表现，且其背后的不匹配有两类，需要不同的工具来处理：一类是滞后，可通过权重刷新消除；另一类是引擎差异，它在每次刷新后依然存在。我们证明每个具有有界重要性权重的估计器都存在一个偏差下限，该下限由“泄漏”决定，即训练器概率质量中超过权重上限的部分，并且刷新时刻的泄漏及其后续增长可以在线区分这两类不匹配，从顶……

    arXiv:2612.02058v1 Announce Type: cross  Abstract: Reinforcement learning for large language models draws its rollouts from an inference engine that runs older weights at lower precision than the trainer, so every update is off-policy. Existing corrections each repair one failure and expose another: truncated importance sampling slows learning under quantized rollouts, score centering over-sharpens the policy late in training, and trust regions on the lag need a second forward pass. We show that these failures are the uncontrolled terms of a single bias decomposition, and that the mismatch behind them has two kinds that call for different tools: a lag, which a weight refresh removes, and an engine discrepancy, which survives every refresh. We prove that every estimator with bounded importance weights has a bias floor set by the leak, the trainer's probability mass above the weight cap, and that the leak at a refresh and its growth afterwards separate the two kinds online, from the top-
    
[^239]: TranscribePsy-250M：面向设备端使用的帕累托最优多语言语音识别

    TranscribePsy-250M: Pareto-Optimal Multilingual Speech Recognition for On-Device Use

    [https://arxiv.org/abs/2612.01891](https://arxiv.org/abs/2612.01891)

    该论文提出了面向设备端部署的紧凑型多语言语音识别模型系列TranscribePsy-250M，通过结构化剪枝与知识蒸馏训练，在多个基准测试中以同等规模模型中最优的词错误率表现，同时提供多种量化版本以便实际落地使用。

    

    在本技术报告中，我们介绍了TranscribePsy-250M，这是一系列面向设备端使用的紧凑型多语言语音识别模型。TranscribePsy-250M-EU覆盖25种欧洲语言，采用CAFE——一种结合语言路由适配器的特征蒸馏方法。TranscribePsy-250M-EU-sub覆盖多语言LibriSpeech（MLS）的八种语言。我们还发布了每个模型的两种设备端版本：8位（Q8_0）GGUF模型，以及面向Apple神经引擎（ANE）的6位调色板化Core ML模型。所有模型均通过结构化剪枝Parakeet-TDT-0.6B-v3进行初始化，并在56.4万小时语音数据上通过知识蒸馏训练而成。TranscribePsy-250M-EU在Open ASR Leaderboard的16个英语和多语言测试集上取得了8.02的词错误率（WER），在MLS八种语言测试集上取得6.58，在24种语言的Common Voice v25测试集上取得21.56，领先于我们评估的所有同等规模模型。

    arXiv:2612.01891v1 Announce Type: cross  Abstract: In this technical report, we introduce TranscribePsy-250M, a family of compact multilingual speech recognition models for on-device use. TranscribePsy-250M-EU covers 25 European languages and uses CAFE, a feature distillation method with language-routed adapters. TranscribePsy-250M-EU-sub covers the eight languages of Multilingual LibriSpeech (MLS). We also release two on-device builds of each model: an 8-bit (Q8_0) GGUF model and a 6-bit palettized Core ML model for the Apple Neural Engine (ANE). All models are initialized by structured pruning of Parakeet-TDT-0.6B-v3 and trained by knowledge distillation on 564k hours of speech. TranscribePsy-250M-EU reaches a word error rate (WER) of 8.02 on the 16 English and multilingual test sets of the Open ASR Leaderboard, 6.58 on the MLS test sets of eight languages and 21.56 on the Common Voice v25 test sets of 24 languages, ahead of every model of similar size that we evaluate. TranscribePsy
    
[^240]: Polaris-Mist：基于去掩码双向大语言模型与标点隔离条件随机场的企业级语义脱敏

    Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs

    [https://arxiv.org/abs/2612.00074](https://arxiv.org/abs/2612.00074)

    Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。

    

    在企业工作流程中部署大语言模型（LLM）时，需要在文档跨越组织边界之前对敏感片段进行脱敏处理。现有的去标识化流水线面临尖锐的权衡：规则混合系统（Presidio）和紧凑的词元标注器（Piiranha-v1、GLiNER）会遗漏依赖上下文的商业机密，并对良性的技术标识符（例如公开的 git 提交哈希值和容器镜像摘要）产生误报；而自回归 LLM 则会带来数秒级的推理延迟和输出格式脆弱性。我们提出了 Polaris-Mist，一种仅依赖模型、非自回归的语义脱敏架构，在推理时无需正则表达式或黑名单。Polaris-Mist 通过解除因果注意力掩码并修剪词汇表输出头，将纯自注意力的因果 LLM——或原生长上下文编码器——转换为双向上下文建模器，并配合标点隔离的预分词以及一个约束式的 49 标签 BIOES 线性链条件随机场进行训练……（摘要原文在此处截断）

    arXiv:2612.00074v1 Announce Type: cross  Abstract: Deploying large language models (LLMs) in enterprise workflows requires redacting sensitive spans before documents cross organizational boundaries. Existing de-identification pipelines face a sharp trade-off: rule-hybrid systems (Presidio) and compact token taggers (Piiranha-v1, GLiNER) miss context-dependent trade secrets and trigger false positives on benign technical identifiers (e.g., public git commit SHAs and container digests), whereas autoregressive LLMs incur multi-second latency and schema fragility. We present Polaris-Mist, a non-autoregressive model-only semantic redaction architecture without inference-time regexes or blacklists. Polaris-Mist converts pure self-attention causal LLMs -- or native long-context encoders -- into bidirectional contextualizers by unmasking causal attention and pruning the vocabulary head, paired with punctuation-isolated pre-tokenization and a constrained 49-tag BIOES linear-chain CRF trained un
    
[^241]: InfiX-V1：迈向高性价比前沿智能的新型渐进式训练范式

    InfiX-V1: New Progressive Training Paradigm towards Cost-Efficient Frontier Intelligence

    [https://arxiv.org/abs/2611.41324](https://arxiv.org/abs/2611.41324)

    PACE是一种高性价比的渐进式训练新范式，通过InfiGrow逐步扩展模型规模、InfiCoscale同步匹配数据的多样性与难度、InfiEPFlow优化专家并行负载均衡，使模型能力、数据与系统效率随训练协同增长，从而以更低成本实现前沿智能。

    

    我们提出了PACE（渐进自适应认知扩展），这是一种新的高性价比训练范式，它根据模型能力的不断演进调整学习节奏，而不是从一开始就采用固定的模型架构和数据计划进行训练。PACE通过三个协同设计的支柱缓解了固定模型容量导致的后期学习减速问题。第一，InfiGrow在预训练过程中逐步扩展模型的宽度和深度；在相同计算预算下，我们的增长缩放定律实验表明，其性能始终优于固定模型规模的训练。第二，InfiCoscale使训练数据的多样性、难度和质量与每个增长阶段同步扩展，避免了计算资源浪费在与当前模型能力不匹配的数据上。第三，InfiEPFlow提供了系统级的专家并行负载均衡方案，联合优化计算与通信，相比强制均衡策略将训练效率提升了8%，同时……（原文摘要在此处截断）

    arXiv:2611.41324v1 Announce Type: new  Abstract: We introduce PACE (Progressive Adaptive Cognitive Expansion), a new cost-effective training paradigm that adapts the learning pace to a model's evolving capacity rather than training with a fixed model architecture and data schedule from the start. PACE mitigates late-stage learning slowdown from fixed model capacity through three co-designed pillars. First, InfiGrow incrementally expands model width and depth during pre-training; under matched compute budgets, our Growth Scaling Law experiments show that it consistently outperforms training with a fixed model scale. Second, InfiCoscale co-scales training data diversity, difficulty, and quality in step with each growth stage, avoiding wasted compute on data mismatched to current model capacity. Third, InfiEPFlow provides system-level expert-parallel load balancing scheme that jointly optimizes computation and communication, improving training efficiency by 8% over force balancing while m
    
[^242]: 旋转并不足够：先序循环与大语言模型阅读者和评判者的顺序平均设计

    Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges

    [https://arxiv.org/abs/2611.40896](https://arxiv.org/abs/2611.40896)

    本文从对称群谱分析的角度精确刻画了顺序平均方法的盲区，证明仅靠循环轮换无法消除“先序循环”这类顺序效应，而审计恰好检测不到同一盲区，并提出反转封闭、邻接平衡的设计（如Williams平方）作为解决方案。

    

    回答多项选择题或评判候选回复的语言模型会因选项顺序的重新排列而改变其输出。标准的补救方法是对列表的循环轮换取预测平均，而标准的审计方法则是在同样的轮换上测量不一致程度。我们证明，这两者对一个特定的顺序效应家族是完全盲目的。先序循环取决于各选项出现的环形朝向，它在任何轮换下都得以保留：轮换使每个项经过每一个位置，却从不反转这种朝向。我们给出了对称群上顺序平均的精确谱刻画：每一种子群-陪集设计都会留下一个可计算的盲区，其期望Brier超额恰等于该盲区内的顺序能量，而基于同一批顺序的审计恰好只能看到其余部分（补集）。反转封闭、邻接平衡的terrace设计（如Williams平方）能够消除所有先序循环，但在K为偶数时需要以牺牲轮换性为代价。

    arXiv:2611.40896v1 Announce Type: cross  Abstract: Language models that answer multiple-choice questions or judge candidate responses change their outputs when the options are reordered. The standard remedy averages predictions over cyclic rotations of the list, and the standard audit measures disagreement across those same rotations. We show that both are blind to one family of order effects. Precedence cycles, which depend on the circular orientation in which items appear, survive every rotation: rotation moves each item through every slot but never reverses that orientation. We give an exact spectral account of order averaging on the symmetric group. Every subgroup-coset design leaves a computable blind spot, its expected Brier excess equals the order energy inside that blind spot, and an audit on the same orders sees exactly the complement. Reversal-closed, adjacency-balanced terrace designs such as Williams squares remove every precedence cycle at the cost of rotation for even $K$
    
[^243]: StepJEPA：步级联合嵌入预测作为语言模型潜在推理的新范式

    StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models

    [https://arxiv.org/abs/2611.40377](https://arxiv.org/abs/2611.40377)

    StepJEPA提出了一种新的潜在推理范式，将逻辑步骤编码为潜在表示块，通过JEPA过渡损失在表示空间中直接预测下一步逻辑状态，实现了单阶段监督的步骤级推理，减少了逐token生成的噪声并可根据难度自适应调整推理深度。

    

    思维链通过将中间推理过程外化为文本来提升推理能力，但这将计算与嘈杂的逐token生成绑定在一起。现有的潜在推理范式通过间接的语言建模监督、单锚点蒸馏、递归深度循环、token空间步骤解码或两阶段压缩等方式替代显式书写的token，但缺乏一种能够直接监督步骤间逻辑转换的单阶段表示空间目标函数。我们提出StepJEPA，它将逻辑步骤编码为紧凑的潜在块，并使用联合嵌入预测架构（JEPA）过渡损失、崩溃正则化、联合步骤解码和自适应停止机制来训练一个共享的自回归transformer。通过在表示空间中直接预测下一个逻辑状态，该方法减少了token选择噪声，能够根据任务难度自适应调整推理深度，并学习到可迁移的推理动态。在19M至164M参数规模的严格因果自回归模型上的实验表明，StepJEPA……

    arXiv:2611.40377v1 Announce Type: new  Abstract: Chain-of-thought (CoT) improves reasoning by externalizing intermediate work into text, yet ties computation to noisy token-by-token generation. Existing latent-reasoning paradigms replace written tokens via indirect language-modeling supervision, single-anchor distillation, recurrent-depth looping, token-space step decoding, or two-stage compression, yet lack a single-stage representation-space objective directly supervising step-to-step logical transitions. We propose StepJEPA, which encodes logical steps into compact latent blocks and trains one shared autoregressive transformer with a Joint-Embedding Predictive Architecture (JEPA) transition loss, collapse regularization, joint step decoding, and adaptive halting. Forecasting the next logical state directly in representation space reduces token-selection noise, adapts depth to difficulty, and learns transferable dynamics. Across 19M--164M strictly causal autoregressive models, StepJE
    
[^244]: 生成前答案错误探针的迁移能力如何？Gemma-3中的受控证据

    How Well Do Pre-Generation Answer Error Probes Transfer? Controlled Evidence in Gemma-3

    [https://arxiv.org/abs/2611.39575](https://arxiv.org/abs/2611.39575)

    该研究系统评估了Gemma-3模型生成前隐藏状态的线性探针在跨语料库预测答案错误时的迁移能力，发现多源留一训练结合250个密集特征选择可显著提升泛化性能，超越稀疏自编码器和词汇基线。

    

    语言模型提示阶段隐藏状态上的线性探针，能否在未见过的语料上预测哪些即将生成的答案会是错误的？我们在九个医学问答语料库（5,848个二元条目；4,973个跨语料库条目）和五个MRQA抽取式问答语料库（3,235个条目；2,750个跨语料库条目）上，评估了解码前瞬间冻结的Gemma-3-4B-IT表示。单源探针在分布偏移下失去错误排序判别力（医学AUROC从0.624降至0.558；MRQA从0.759降至0.709）。通过多源留一语料库训练，保留250个密集特征使医学问答上超过全部2,560个坐标的AUROC从0.627提升至0.689（跨源稳定性F），MRQA上从0.763提升至0.807（池化F），超越了稀疏自编码器潜在特征和词汇基线。维度匹配的随机掩码（医学0.677，MRQA 0.788）、方向符号检查和零惩罚优化器对照实验揭示，容量缩减和优化正则化是驱动……（摘要在此处截断）

    arXiv:2611.39575v1 Announce Type: new  Abstract: Can a linear probe on a language model's prompt-time hidden state predict which upcoming answers will be wrong on an unseen corpus? We evaluate frozen Gemma-3-4B-IT representations immediately before decoding across nine medical QA corpora (5,848 binary items; 4,973 cross-corpus) and five MRQA extractive QA corpora (3,235 items; 2,750 cross-corpus). Single-source probes lose error-ranking discrimination under shift ($0.624 \to 0.558$ AUROC medical; $0.759 \to 0.709$ MRQA). With multi-source leave-one-corpus-out training, retaining 250 dense features raises AUROC over all 2,560 coordinates from 0.627 to 0.689 on medical QA (cross-source stability F) and from 0.763 to 0.807 on MRQA (pooled F), exceeding sparse autoencoder latents and lexical baselines. Dimension-matched random masks (0.677 medical, 0.788 MRQA), directional-sign checks, and zero-penalty optimizer controls reveal that capacity reduction and optimization regularization drive 
    
[^245]: 可恢复但未使用：跨脚本越狱是模型未能对其可恢复的含义采取行动的失败

    Recoverable but Unused: Cross-Script Jailbreaks Are a Failure to Act on Meaning the Model Can Recover

    [https://arxiv.org/abs/2611.38925](https://arxiv.org/abs/2611.38925)

    该研究通过两项阻止模型产生回应的测试直接测量发现，模型对跨脚本改写请求的含义恢复能力远超其实际执行能力（高出22.0至80.5个百分点），证明跨脚本越狱的成功并非源于模型无法理解文本，而是模型未能将其可恢复的含义付诸行动。

    

    指令微调的语言模型会拒绝以阿拉伯语或印地语文字书写的有害请求，却会回答以拉丁字母书写的相同请求。这种差距通常被解读为安全训练与文字绑定，或者是模型无法理解改写后的文本。我们直接测量了第二种解释。两项测试询问模型是否能恢复改写请求的含义，且都不允许它产生回应，因此拒绝行为不会进入测量过程。第一项测试要求模型用其原生文字改写该请求，并将输出与已知的正确文本进行比对评分。第二项测试要求模型从输出分布中的四个近似释义候选中选择正确的含义。在十个开源模型和三种改写方式下，在每一个可解释的单元中，含义恢复能力超过实际执行能力22.0至80.5个百分点；当选项为英文且未显示原生文字时，在全部十个单元中超出15.0至53.5个百分点。

    arXiv:2611.38925v1 Announce Type: cross  Abstract: Instruction-tuned language models refuse a harmful request written in Arabic or Hindi script and answer the same request written in Latin letters. The gap is usually read as safety training being tied to the script, or as the model failing to understand the rewritten text.   We measure the second directly. Two tests ask whether the model can recover the meaning of a rewritten request, and neither lets it produce a response, so refusal cannot enter the measurement. The first asks it to rewrite the request in its native script and scores the output against the known correct text. The second asks it to choose the meaning from four near-paraphrase candidates from the output distribution. Across ten open models and three rewritings, recovery exceeds engagement by 22.0 to 80.5 percentage points in every interpretable cell, and by 15.0 to 53.5 points across all ten cells when options are in English with no native script shown. Qwen3-4B identi
    
[^246]: BFloat16 回写冻结使大语言模型遗忘对宽间隙四比特量化变得脆弱

    BFloat16 Writeback Freezing Makes LLM Unlearning Fragile to Wide-Gap Four-Bit Quantization

    [https://arxiv.org/abs/2611.38614](https://arxiv.org/abs/2611.38614)

    该研究揭示了 LLM 遗忘训练中默认的 BF16 舍入到最近回写方式会冻结绝大多数权重更新并使遗忘效果极易被宽间隙四比特量化恢复，而仅需将回写改为随机舍入即可消除这一脆弱性。

    

    四比特训练后量化（PTQ）能够恢复大语言模型遗忘之后本应被遗忘的文本。对七个公开代码仓库的审计揭示了一个上游精度缺陷：Zhang 等人的 MUSE 训练器与单 GPU open-unlearning 框架均默认采用纯 BF16 舍入到最近（RN）的存储方式，即使配合 FP32 优化器状态，仍会冻结 83%-95% 的权重，并将更新集中在 |w0| ≤ 2^-8 的区间内——而宽间隙四比特量化器（bnb-FP4、逐通道 GPTQ）和幅度剪枝恰好会抹除该区间内的更新。在 MUSE-News 数据集（Llama-2-7B，n=3）上，仅将回写方式切换为随机舍入（BF16+SR），即可消除第 10 轮训练中 FP4 与逐通道 GPTQ 的严重逐字反弹（30.2 → 0.09 与 19.0 → 0.21），并在两次独立运行中将非饱和早停 FP4 反弹降低 92%（3 个随机种子共 30 个相邻检查点）。单种子同检查点的 GPTQ 扫描结果与中位数零单元半宽 hw0 一致（原文摘要在此处截断）。

    arXiv:2611.38614v1 Announce Type: cross  Abstract: Four-bit post-training quantization (PTQ) can restore supposedly forgotten text after LLM unlearning (Zhang et al., 2025). Auditing seven public repositories reveals an upstream precision defect: both Zhang et al.'s MUSE trainer and single-GPU open-unlearning default to pure-BF16 round-to-nearest (RN) storage, freezing 83%-95% of weights even with FP32 optimizer moments and concentrating updates inside $|w_0| \le 2^{-8}$ where wide-gap four-bit quantizers (bnb-FP4, per-channel GPTQ) and magnitude pruning erase them. On MUSE-News (Llama-2-7B, $n=3$), switching only writeback to stochastic rounding (BF16+SR) eliminates severe Ep. 10 FP4 and per-channel GPTQ verbatim rebound ($30.2 \to 0.09$ and $19.0 \to 0.21$) and cuts non-saturated early-stop FP4 rebound by 92% across two independent runs (30 neighboring checkpoints across 3 seeds). A single-seed same-checkpoint GPTQ sweep is consistent with median zero-cell half-width $\mathrm{hw}_0$ 
    
[^247]: MemRSI：通过递归策略-框架演化学习自我改进的记忆代理

    MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution

    [https://arxiv.org/abs/2611.36706](https://arxiv.org/abs/2611.36706)

    本文提出MemRSI框架，其核心创新在于让记忆管理策略与训练框架进行递归式的共同演化——随着策略的改进，训练框架也随之更新以适应新的失败模式和学习需求，从而实现个性化记忆代理的持续自我改进。

    

    有效的记忆管理使个性化代理能够利用历史交互并适应不断变化的用户需求，而强化学习（RL）的最新进展为学习记忆管理策略开辟了新的机会。然而，记忆策略学习通常依赖于预先设计好的训练框架。随着策略的改进，其残留的失败模式和学习需求会发生变化，而固定的框架仍按照其最初设计来组织交互、反馈和优化，这可能限制进一步的改进。为应对这一挑战，本文提出了MemRSI，一个通过递归策略-框架演化来学习自我改进的个人记忆代理的框架。MemRSI构建了一个多模态记忆环境，包含结构化的记忆库、经过验证的操作、来源证据和结果反馈；并通过结合SFT与状态条件化G……（原文在此处截断）的记忆策略学习来初始化管理器。

    arXiv:2611.36706v1 Announce Type: cross  Abstract: Effective memory management enables personalized agents to use historical interactions and adapt to evolving user needs, and recent advances in reinforcement learning (RL) have opened new opportunities for learning memory management policies. However, memory policy learning typically relies on a harness designed in advance. As the policy improves, its remaining failure modes and learning needs change, while a fixed harness continues to organize interaction, feedback, and optimization according to its original design, which can limit further improvement. To address this challenge, this paper introduces MemRSI, a framework for learning self-improving personal memory agents through recursive policy-harness evolution. MemRSI builds a multimodal Memory Environment with a structured Memory Bank, validated operations, source evidence, and outcome feedback; initializes the manager through Memory Policy Learning with SFT and State-Conditioned G
    
[^248]: 一个模型，多种模式：为创造性生成演化系统提示词集成

    One Model, Many Modes: Evolving System Prompt Ensembles for Creative Generation

    [https://arxiv.org/abs/2611.34760](https://arxiv.org/abs/2611.34760)

    该论文提出免训练框架 SEPO，通过演化系统提示词集成并结合质量约束下的贪心最大-最小选择来缓解偏好对齐大语言模型的模式坍缩，从而生成兼具高质量、新颖性与多样性的创造性内容。

    

    偏好对齐的大语言模型（LLM）可能出现模式坍缩现象，即其输出分布集中于一小部分高奖励响应附近。这限制了创造性生成，因为创造性生成需要同时具备质量、新颖性和多样性。现有的测试时方法往往强调多样性，而对单个响应是否兼具高质量与新颖性关注较少。这一区别在实际应用中很重要，因为用户可能只想要一条令人信服的、原创的响应。我们将创造性生成形式化为一个多目标分布优化问题，并引入 SEPO——一个免训练的系统提示词集成优化框架。该框架将提示词演化与贪心最大-最小选择相结合，在质量约束下识别行为上各不相同的系统提示词，然后在推理时为每个响应均匀采样一个提示词。在四个质量要求逐步提高的创造性生成任务以及三个开源权重模型上（摘要在此处截断）……

    arXiv:2611.34760v1 Announce Type: cross  Abstract: Preference-aligned LLMs can exhibit mode collapse, concentrating their output distributions around a narrow set of high-reward responses. This limits creative generation, which requires quality, novelty, and diversity. Existing test-time methods often emphasize diversity, giving less attention to whether individual responses are both high-quality and novel. This distinction matters in practical use, where users may seek a single compelling, original response. We formalize creative generation as a multi-objective distributional optimization problem and introduce SEPO, a training-free framework for System Prompt Ensemble Optimization. The framework combines prompt evolution with greedy max-min selection to identify behaviorally distinct system prompts under a quality constraint, then uniformly samples one prompt per response at inference time. Across four creative generation tasks with increasing quality requirements and three open-weigh
    
[^249]: KernelShift：面向不断演进硬件的内核优化基准测试

    KernelShift: Benchmarking Kernel Optimization Across Evolving Hardware

    [https://arxiv.org/abs/2611.29590](https://arxiv.org/abs/2611.29590)

    该论文提出了KernelShift基准测试流水线，通过从ncnn、llama.cpp等真实活跃仓库中构建99个内核优化任务，并让智能体在目标硬件反馈下优化代码，以评估编码智能体在不断演进的CPU架构扩展下编写高性能内核的能力。

    

    高效的AI计算依赖于随时间不断演进的硬件，这改变了实现高性能代码所需的策略。对于CPU内核而言，一个关键的演进因素是可用的架构扩展集合，这些扩展提供了专用的硬件指令，从而改变了优化内核所采用的技术。我们研究了编码智能体如何有效地利用这些新的、可能不熟悉的扩展来编写快速代码。我们提出了KernelShift，这是一个用于评估编码智能体在不断演进的CPU架构上进行内核优化能力的基准测试流水线和一组环境。其智能体辅助、人工验证的流水线可将代码仓库转换为基准测试实例，其环境让智能体能够根据目标硬件的反馈来优化代码。利用该流水线，我们从真实且处于活跃开发状态的仓库（ncnn、llama.cpp、Arm SIMD Loops和KleidiAI）中构建了99个内核，包括由此衍生的推理工作负载。

    arXiv:2611.29590v1 Announce Type: cross  Abstract: Efficient AI computation depends on hardware that evolves over time, shifting the strategies needed to implement performant code. For CPU kernels, a key evolving factor is the set of available architectural extensions, which expose specialized hardware instructions that change the techniques used to optimize kernels. We study how effectively coding agents use these new, potentially unfamiliar extensions to write fast code. We introduce KernelShift, a benchmarking pipeline and a set of environments for evaluating coding agents in kernel optimization across evolving CPU architectures. Its agent-assisted, human-verified pipeline turns code repositories into benchmark instances, and its environments let agents optimize code with feedback from the target hardware. Using this pipeline, we construct 99 kernels from real-world, actively developed repositories (ncnn, llama.cpp, Arm SIMD Loops, and KleidiAI), including inference workloads derive
    
[^250]: 从新颖组合到有信息的缺席：语言学习中的结构许可、交际机会与形式选择

    From Novel Combinations to Informative Absence: Structural permission, communicative opportunity, and form choice in language learning

    [https://arxiv.org/abs/2611.27762](https://arxiv.org/abs/2611.27762)

    本文提出一个生成理论，将话语生成分解为结构许可、交际机会与形式选择，统一解释了语言学习者如何推断新颖表达的语法许可性并利用持续缺席作为负面证据，在30个人工语法上达到平均AUC 0.945。

    

    语言学习者必须推断哪些新颖表达在语法上是被许可的，以及持续的缺席何时会成为反对它们的证据。我们的生成理论通过反事实表达机会将这两种能力统一起来，把话语生成分解为结构许可、交际机会与形式选择三个环节。首先，共享的预测性后续成分在30个人工语法上恢复了对未见过的词-构式配对的结构许可（120个句子后平均AUC达0.945）。其次，在层级不确定性下，我们推导出一个将表达缺席与上下文多样性及上下文内重复相联系的联合证据定律，以及一个精确的有限样本上下文细化不等式。由此，观察相关表达能够校准预期使用，从而锐化负面证据；而更高的预期使用可以驱动许可更强的候选表达出现更陡峭的后验下降（在固定速率的实验中，六次缺席后初始排序被逆转）……

    arXiv:2611.27762v1 Announce Type: new  Abstract: Language learners must infer which novel expressions are grammatically licensed and when continued absence is evidence against them. Our generative theory unites these capacities via counterfactual expression opportunities, decomposing utterance generation into structural permission, communicative opportunity, and form choice. First, shared predictive continuations recover structural permission for unseen word-construction pairings across 30 artificial grammars (mean AUC 0.945 after 120 sentences). Second, under hierarchical uncertainty, we derive a joint evidence law linking omissions to context diversity and within-context repetition, and an exact finite-sample context-refinement inequality. Thus, observing related expressions calibrates expected use to sharpen negative evidence, and higher expected use can drive steeper posterior declines for stronger-permission candidates (reversing initial order after six omissions in a fixed-rate e
    
[^251]: 正确的数字，错误的故事：当大语言模型在输入之外叙述财务变化时

    Right Numbers, Wrong Story: When LLMs Narrate Financial Changes Beyond Their Inputs

    [https://arxiv.org/abs/2611.26968](https://arxiv.org/abs/2611.26968)

    论文提出FrameCheck插件，在不增加模型调用的情况下检测并约束LLM财务报告草稿中的“无依据框架叙述”，确保报告叙述忠实于输入事实。

    

    由大语言模型（LLM）起草的财务报告可以把每个数字都写对，却仍会超出其输入内容，添加没有人提供的判断和因果解释。我们将这类添加内容称为“无依据的框架叙述”（unsupported framing），并发现它们在LLM草稿中出现的频率远高于专业人士撰写的报告；而试图通过在提示词中说明每个词的用法来修复该问题，反而会使这类判断更加频繁。为此，我们提出FrameCheck，这是一个置于LLM与人工审核之间的插件，用于确保每份草稿不超出其输入内容。具体而言，FrameCheck可以识别判断性词语、区分有依据和无依据的因果解释，且无需额外的模型调用，从而引导草稿忠实于输入事实。

    arXiv:2611.26968v1 Announce Type: new  Abstract: A financial report drafted by an LLM can state every number correctly but still go beyond its input, adding judgments and causes that no one supplied. We call these additions unsupported framing and find them far more often in LLM drafts than in reports written by proInput facts Revenue +3% Higher prices 10-K filings Revenue increased 3% on higher prices. 10-K writer Revenue surged 3% on higher prices, due to strong demand. LLM Fits the size? Surged: Unusual for 3% In the input? In the input? Strong demand: Not in input Higher prices: Kept fessionals, and attempts to fix them by prompting with how each word is used instead make such judgments more frequent. We therefore propose FrameCheck, a plug-in that sits beFrameCheck Revenue increased 3% on higher prices. No extra model call Judgment word Unsupported cause Supported cause tween the LLM and human review to keep each draft within its input. Specifically, FrameCheck 1) guides the draft
    
[^252]: RouteVerify：面向混合专家模型逐步验证的路由干预研究

    RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models

    [https://arxiv.org/abs/2611.25780](https://arxiv.org/abs/2611.25780)

    该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。

    

    混合专家模型中的路由状态能够区分正确与错误的推理步骤。如果改变路由也会改变模型的逐步验证判断，人们很容易得出结论：该判断遵循路由所编码的信息。我们通过 RouteVerify 对这一推断进行检验，这是一项受控干预研究，它将一个求解轨迹中被选定的内部激活替换为另一个轨迹中的激活，同时保持被评估的输入不变。在九个 MoE 检查点上，我们比较了三种干预接口：路由器 logits、MoE 输出以及 MoE 之后的残差状态。我们改变了激活被替换的层和词元位置，并测量验证边际（verification margin）的变化，该边际量化了模型对 INCORRECT 相对于 CORRECT 的偏好。我们还使用来自正确步骤与错误步骤的激活来评估相同的输入，以检验由此产生的判断是否取决于源步骤的正确性。

    arXiv:2611.25780v1 Announce Type: cross  Abstract: Routing states in mixture-of-experts (MoE) models can distinguish correct from erroneous reasoning steps. If changing routing also changes a model's step-level verification judgment, it is tempting to conclude that the judgment follows what routing encodes. We test this inference with RouteVerify, a controlled intervention study that replaces selected internal activations from one solution trace with activations from another, while keeping the evaluated input unchanged. Across nine MoE checkpoints, we compare three intervention interfaces: router logits, MoE outputs, and post-MoE residual states. We vary the layers and token positions at which activations are replaced. We measure changes in a verification margin that quantifies the model's preference for INCORRECT over CORRECT. We also evaluate the same input with activations from correct versus erroneous steps to test whether the resulting judgment depends on the source step's correct
    
[^253]: 从未完成体悖论到摩尔式荒谬：体貌与语用歧义下的单链推理锁定与多候选言语化

    From Imperfective Paradox to Moorean Absurdity: Single-Chain Reasoning Lock-In and Multi-Candidate Verbalization Across Aspectual and Pragmatic Ambiguity

    [https://arxiv.org/abs/2611.22188](https://arxiv.org/abs/2611.22188)

    该论文通过四项预注册的形式化实验证实了大语言模型在体貌与语用歧义推理中存在“单链过早锁定”现象，并提出多候选言语化（MCV）方法，在单次调用中生成多个加权候选估计以缓解该锁定问题。

    

    自然语言的蕴含与连贯性判断往往取决于一个事件是否仅仅发生了、是否达成了终结性的完成点、是否满足了某个计划，抑或是在多种语用标准下被评估。我们通过四项预注册、密封形式的实验（在 Qwen3-8B-Q8_0 模型上进行，共 16,640 个形式单元，temperature=0.0）检验了“单链过早锁定假说”的可观察结果：16 个假设槽位中有 15 个保持验证性地位（其中 12 个在实验内 Holm 校正下于 alpha_fam=0.05 水平拒绝 H0；E3_H3 降级为描述性地位）。在实验 1 中，Direct-CoT 与 MCU 在终结性高置信度完成上相差 25.00 个百分点（Holm p=1.31239e-05），而 NLI-CoT 在无中断的非终结性项目上崩溃了 -91.25 个百分点（Holm p=1.81805e-21）。多候选言语化（MCV）在单次调用中引出 K=5 个加权估计，将提示与未加权（MCU）和自加权（MCW）读出方式分离。普通话（实验 2）与英语（实验 3）……（原文摘要至此截断）

    arXiv:2611.22188v1 Announce Type: cross  Abstract: Natural language entailment and coherence judgments often depend on whether an event merely occurred, reached a telic culmination, satisfied a plan, or was evaluated under multiple pragmatic standards. We test observable consequences of the single-chain premature lock-in hypothesis across four preregistered, sealed formal experiments on Qwen3-8B-Q8_0 (16,640 formal units, temperature=0.0): 15 of 16 hypothesis slots retain confirmatory status (12 rejecting H0 under within-experiment Holm control at alpha_fam=0.05; E3_H3 demoted to descriptive status). In Experiment 1, Direct-CoT vs. MCU differs by 25.00 pp on telic high-confidence completion (Holm p=1.31239e-05), while NLI-CoT collapses by -91.25 pp on uninterrupted atelic items (Holm p=1.81805e-21). Multi-Candidate Verbalization (MCV) elicits K=5 weighted estimates in one call, separating the prompt from unweighted (MCU) and self-weighted (MCW) readouts. Mandarin (E2) and English (E3) 
    
[^254]: MoE路由控制着什么：对专家轨迹的因果干预

    What MoE Routing Controls: Causal Interventions on Expert Trajectories

    [https://arxiv.org/abs/2611.22120](https://arxiv.org/abs/2611.22120)

    该论文通过对MoE路由器logit进行因果干预发现：引导“格式”专家路径可以实际改变模型生成的文本，而引导“概念”专家路径仅能改变下一词元概率分布却几乎不影响最终生成内容，从而揭示了专家路由对模型输出控制的层级差异。

    

    在混合专家语言模型中，一个词元会跨层被路由到一系列专家。我们研究将词元强制引导到选定的专家路径上会如何影响模型行为。我们根据某个概念或角色的词元最常使用的专家来构建一条目标路径，并在生成过程中给每个目标专家的路由器logit添加固定偏置，从而将词元引导至这条专家路径。我们研究了两种目标：格式目标关注输出的形式，概念目标关注其主题。在Qwen3-30B-A3B模型上，我们表明引导格式路径会改变模型写出的文本。我们还表明，引导概念路径会使模型的下一词元概率向该概念偏移，即使该路径是在另一种语言中构建的也是如此，但这种偏移对生成的文本影响很小。我们通过仅对生成的部分阶段进行引导来探究为什么格式能够影响文本而概念不能，并发现了形式……（摘要原文在此处截断）

    arXiv:2611.22120v1 Announce Type: new  Abstract: In mixture-of-experts (MoE) language models, a token is routed to a sequence of experts across layers. We investigate how forcing tokens onto chosen expert paths influences model behavior. We build a target path from the experts that a concept's or role's tokens most often use, and we add a fixed bias to each target expert's router logit during generation to steer the token toward this expert path. We study two kinds of targets. Format targets concern the form of the output, and concept targets concern its topic. In Qwen3-30B-A3B, we show that steering a format path changes the text the model writes. We also show that steering a concept path shifts the model's next-token probabilities toward the concept, even when the path is built in another language, yet this shift has little effect on the generated text. We investigate why formats reach the text but concepts do not by steering only part of the generation, and find evidence that a form
    
[^255]: 技能迁移：将智能体技能从强模型适配到弱模型

    Skill Transfer: Adapting Agent Skills from Strong to Weak Agents

    [https://arxiv.org/abs/2611.18624](https://arxiv.org/abs/2611.18624)

    该论文提出“技能迁移”这一新问题与方法，在不动模型参数和技能能力上限的情况下，通过将强弱智能体的执行轨迹抽象为类型化执行结构并定位其结构差异来适配技能，从而使成本受限部署中的弱智能体也能充分受益于原本为强模型编写的技能。

    

    智能体技能是由指令、代码和资源组成的模块化包，可供智能体按需加载，这类技能越来越多地由前沿模型编写和验证，并作为开放标准进行共享。同一技能在不同模型上的表现差异很大：强模型能将其转化为巨大的性能提升，而弱模型几乎无法获得这种提升，有时甚至比不使用技能时表现更差。然而，成本和资源限制往往使实际部署只能使用这些较弱的智能体。我们假设强模型默默地补充了技能中未明说的程序性步骤，而弱模型则会省略这些步骤，并将弥合这一差距的问题形式化为“技能迁移”（Skill Transfer）：在保持技能能力上限和模型参数固定不变的前提下，对技能进行适配，使特定的弱智能体能够良好地执行该技能。我们的方法将强模型和弱模型的执行轨迹抽象为类型化的执行结构，并通过……（原文在此处截断）来定位它们之间的结构差异。

    arXiv:2611.18624v1 Announce Type: cross  Abstract: Agent skills are modular bundles of instructions, code, and resources that an agent loads on demand, increasingly authored and validated on frontier models and shared as an open standard. The same skill behaves differently across models: a strong model turns it into a large performance gain, while a weak model realizes little of that gain and sometimes does worse than with no skill at all. Cost and resource constraints, however, often restrict real deployments to exactly these weaker agents. We hypothesize that the strong model silently supplies procedural steps the skill leaves implicit, which the weak model omits, and formalize closing this gap as \emph{Skill Transfer}: holding the skill's capability ceiling and the model's parameters fixed, we adapt the skill so a specific weak agent can execute it well. Our method abstracts strong and weak trajectories into typed execution structures, localizes their structural divergence with a gr
    
[^256]: 展望智能体机器人：机器人系统的新时代

    Envisioning Agentic Robotics: A New Era of Robotic Systems

    [https://arxiv.org/abs/2611.18359](https://arxiv.org/abs/2611.18359)

    本文提出“智能体机器人”这一新范式，主张由基础模型与具身框架构成的“具身系统2”是智能体机器人的决策核心，并呼吁学界建立统一定义、评估框架与研究路线图。

    

    GPT-6 Astra 的发布标志着机器人学新范式——智能体机器人的诞生。短短几周内，配备智能体框架的前沿模型在许多具身基准测试中达到甚至超越了任务专用策略的表现。与为每一类任务训练专用策略不同，智能体机器人系统将基础模型应用于开放世界的具身任务。它以闭环方式运行：观察环境、理解用户意图、对任务进行推理、调用技能与工具、验证结果并调整策略。尽管取得了这些进展，学界尚未在统一定义、可靠的评估框架或研究路线图上达成共识。我们认为，由基础模型与具身框架共同实现的“具身系统 2”构成了智能体机器人的决策核心，其核心挑战在于将通用推理转化为在……（原文摘要在此处截断）

    arXiv:2611.18359v1 Announce Type: cross  Abstract: The release of GPT-6 Astra marks the emergence of a new paradigm in robotics: agentic robotics. Within weeks, frontier models with agentic harnesses matched or exceeded task-specific policies on many embodied benchmarks. Instead of training a dedicated policy for each family of tasks, an agentic robotic system applies a foundation model to open-world embodied tasks. It operates in a closed loop: observing the environment, interpreting user intent, reasoning about the task, invoking skills and tools, verifying outcomes, and adapting its strategy. Despite these advances, the community has yet to converge on a shared definition, a reliable evaluation framework, or a research roadmap. We argue that Embodied System 2, realized by a foundation model together with an embodied harness, forms the decision-making core of agentic robotics. Its central challenge is to translate general-purpose reasoning into effective and verifiable actions under 
    
[^257]: MamaReason：临床语言模型中的未完成推理与答案恢复

    MamaReason: Unfinished Reasoning and Answer Recovery in Clinical Language Models

    [https://arxiv.org/abs/2611.18264](https://arxiv.org/abs/2611.18264)

    该研究发现临床语言模型通过答案续写恢复的诊断大多已显式存在于未完成的推理轨迹中，仅直接读取这些诊断承诺（无需额外生成）即可挽救大部分续写所恢复的失败案例。

    

    答案续写常常返回一个在未完成的临床推理中早已陈述过的诊断。我们在 MamaReason（由稠密的 Gemma 4 31B 适配而来）上，针对 MamaBench 的 217 组配对母婴健康病例演示研究了这一行为。一个显式承诺提取器在 94 例强化学习（RL）首次通过失败的案例中识别出 75 例已有诊断，在 93 例监督微调（SFT）首次通过失败的案例中识别出 75 例已有诊断。仅使用诊断字符串，续写答案与该诊断匹配的情况为 RL 中的 67/75 例、SFT 中的 58/75 例。在归档的正确性标签下，不进行任何额外生成而直接读取这些承诺，即可恢复续写在 40 个 RL 配对中挽救的 30 个。复发控制实验区分了推理轨迹中的常规提及与重复的答案选择。一个离线的二次承诺触发器量化了更早读取与配对准确率之间的权衡。由此得到的分解方法可将推理轨迹中已存在的诊断内容、对已接受答案的补全以及配对诊断一致性区分开来。

    arXiv:2611.18264v1 Announce Type: new  Abstract: Answer continuation often returns a diagnosis already stated in unfinished clinical reasoning. We study this behavior in MamaReason, adapted from dense Gemma 4 31B, on MamaBench's 217 paired maternal and child-health presentations. An explicit-commitment extractor identifies a diagnosis in 75 of 94 failed RL first passes and 75 of 93 failed SFT first passes. The continuation matches that diagnosis in 67/75 RL cases and 58/75 SFT cases, using diagnosis strings alone. Reading these commitments without additional generation recovers 30 of the 40 RL pairs restored by continuation under the archived correctness labels. Recurrence controls distinguish routine mentions from repeated answer selection. An offline second-commitment trigger measures the tradeoff between earlier readout and paired accuracy. The resulting decomposition separates diagnostic content already present in a trace, completion of an accepted answer, and paired diagnostic cor
    
[^258]: DecArena：评估大规模去中心化多智能体协作

    DecArena: Evaluating Large-Scale Decentralized Multi-Agent Collaboration

    [https://arxiv.org/abs/2611.15521](https://arxiv.org/abs/2611.15521)

    该论文提出了DecArena基准——一个在图约束通信下、包含10万以上工具的大规模去中心化多智能体协作评测平台，实验揭示当前LLM智能体难以发现非本地资源并进行协作，且标准强化学习无法可靠地解决这一局限。

    

    arXiv:2611.15521v1 公告类型：cross 摘要：新兴的个人AI智能体给集中式多智能体系统（MAS）带来了根本性的可扩展性和隐私问题，这类系统依赖于对智能体、资源和通信拥有广泛访问权限的全局协调器。在去中心化环境中，全局可见性无法获得。智能体需要主动发现非本地资源（例如工具、技能），并与其他智能体协作来完成任务。我们研究了图约束通信下的去中心化多智能体协作，这是对人类社会结构的一种自然反映。每个智能体只能观察其本地状态，并且只能与相邻的智能体交互。我们引入了一个包含10万以上工具的合成可扩展分布式工具调用基准测试。我们的实验表明，最新的LLM智能体难以在去中心化环境中发现非本地相关资源并展开协作。此外，标准强化学习也无法可靠地克服这一局限。

    arXiv:2611.15521v1 Announce Type: cross  Abstract: Emerging personal AI agents raise fundamental scalability and privacy concerns for centralized multi-agent systems (MASs), which rely on a global orchestrator with broad access to agents, resources, and communication. In decentralized environments, global visibility is unavailable. Agents need to proactively discover non-local resources (e.g. tools, skills), and collaborate with other agents to solve tasks. We study decentralized multi-agent collaboration under graph-constrained communication, a natural reflection of human structures. Each agent observes only its local state and can interact only with neighboring agents. We introduce a benchmark with synthetic scalable distributed tool calling with 100K+ tools. Our experiments reveal that recent LLM agents struggle to discover non-local relevant resources and collaborate in decentralized setting. Moreover, standard reinforcement learning fails to reliably overcome this limitation, sugg
    
[^259]: IntentTwin：离线网页行为预测中候选支持去混杂与“理想评测到实际部署”的差距

    IntentTwin: Deconfounding Candidate Support and the Oracle-to-Deployment Gap in Offline Web Behavior Prediction

    [https://arxiv.org/abs/2611.12918](https://arxiv.org/abs/2611.12918)

    该论文揭示了离线网页行为预测基准中仅凭候选动作是否属于训练支持集即可“作弊”答对的混杂效应，提出支持可识别率（SIR）这一度量、支持均衡候选集构建方法以及免目标双路径提议器，从而真实刻画从理想评测条件到实际部署的性能差距。

    

    离线网页行为基准测试通常将示范动作插入一个有限候选集，然后测量模型的重排序性能。我们证明这种协议会造成“候选支持混杂”问题：当目标动作位于训练支持集之外、而所有干扰项均从该支持集中采样时，仅凭支持集归属信息就能识别出正确动作，完全无需建模用户行为。我们用“支持可识别率”（SIR）将这一效应形式化，构建了支持均衡的候选集，并评估了一种免目标的双路径候选提议器，该提议器将支持集检索与开放词表的DOM/语言模型提议相结合。在过滤后的OPeRA数据集（训练/验证/测试分别为4,282/469/992步）上，原始协议在目标为词表外（OOV）的样本上SIR达到1.0000，仅用支持集规则即可取得1.0000的OOV Exact@1。支持均衡化将SIR降至0.0000；此时最强的条件重排序器总体Exact@1为0.7214，在词表内（IV）样本上为0.7988，在OOV样本上为0.5668。免目标双路径系统达到P（摘要原文在此处截断）

    arXiv:2611.12918v1 Announce Type: new  Abstract: Offline web-behavior benchmarks frequently insert the demonstrated action into a finite candidate set and then measure reranking. We show that this protocol can create a candidate-support confound: when the target is outside training support while all distractors are sampled from that support, support membership identifies the gold action without modeling behavior. We formalize this effect with support-identifiability rate (SIR), construct support-balanced candidate sets, and evaluate a target-free dual-path proposer that combines support retrieval with open-vocabulary DOM/LM proposals. On filtered OPeRA (4,282/469/992 train/dev/test steps), the original protocol has SIR 1.0000 on target-OOV rows and a support-only rule reaches 1.0000 OOV Exact@1. Support balancing reduces SIR to 0.0000; the strongest conditional reranker obtains 0.7214 overall Exact@1, 0.7988 on IV rows, and 0.5668 on OOV rows. The target-free dual-path system reaches P
    
[^260]: MARS：训练多语言搜索智能体以实现无检索器的证据获取

    MARS: Training Multilingual Search Agents for Retriever-Free Evidence Acquisition

    [https://arxiv.org/abs/2611.09090](https://arxiv.org/abs/2611.09090)

    提出MARS——一个通过强化学习训练的多语言搜索智能体，让模型直接与原始语料库交互而无需传统检索器，并借助语料库原生的实体锚定和冗余感知的搜索奖励机制来克服跨语言精确搜索的困难、实现高效证据获取。

    

    现有的多语言检索增强生成严重依赖于从多语言文献集合中学习到的检索器以及基于相似度的排序，这种方式容易受到跨语言检索错误和索引开销的影响。在本文中，我们探索了无检索器的多语言搜索，即模型通过可执行的 shell 命令直接与原始语料库交互。这一范式将瓶颈转移到了多语言搜索动作的生成上：精确搜索对实体的表层形式非常敏感，而仅基于结果的监督为多轮搜索提供的引导十分有限。为了应对这些挑战，我们提出了 MARS——一个在直接语料库交互（DCI）范式下通过强化学习（RL）训练的多语言搜索智能体。MARS 引入了语料库原生的实体锚定方法，从语料库证据中恢复可靠的词汇锚点，从而缓解证据检索失败的问题。同时，我们提出了一种冗余感知的搜索奖励，以鼓励简洁……（摘要在此处截断）

    arXiv:2611.09090v1 Announce Type: new  Abstract: Existing multilingual retrieval-augmented generation relies heavily on learned retrievers and similarity-based ranking from multilingual collections, which are vulnerable to cross-lingual retrieval errors and indexing overhead. In this paper, we explore retriever-free multilingual search, where the model directly interacts with raw corpora through executable shell commands. This paradigm shifts the bottleneck to multilingual search action generation, where exact search is sensitive to entity surface forms and outcome-only supervision provides limited guidance for multi-turn search. To address these challenges, we propose MARS, a multilingual search agent in direct corpus interaction (DCI) with reinforcement learning (RL). MARS introduces corpus-native entity grounding to recover reliable lexical anchors from corpus evidence, mitigating failure to retrieve evidence. Meanwhile, we present a redundancy-aware search reward to encourage conci
    
[^261]: EvoGroup：面向共享语境中群体智能体的自演化框架

    EvoGroup: A Self-Evolving Harness for Group Agents in Shared Contexts

    [https://arxiv.org/abs/2611.03868](https://arxiv.org/abs/2611.03868)

    该论文提出 EvoGroup（EvoG），一个面向共享语境中群体智能体的自演化框架，从六个工具的极简冷启动出发，通过置信度引导的轨迹筛选与不确定性自我反思，自动捕捉群体级知识并适应不断演变的团队协作环境。

    

    随着群体智能体（Group Agent，如 Claude Tag）的兴起，智能体日益成为长期团队协作中的数字工作者。这些智能体运行在通过多用户交互不断累积的共享语境之上。然而，现有的智能体记忆系统主要面向个人用户设计，难以捕捉共享语境中的群体级知识，包括群体关系和协作过程中形成的知识。手动设计的记忆策略也进一步限制了智能体对多样且不断演变的共享语境的适应能力。为此，我们提出了 EvoGroup（EvoG），一个面向群体智能体的自演化框架，它从仅含六个工具的极简冷启动状态出发，通过与共享语境的交互不断自我适应。EvoG 利用置信度与任务结果来筛选信息量丰富的轨迹，同时在低置信度情形下引导智能体针对不确定性进行自我反思。随后，分析智能体通过自适应方式（对被选中的轨迹进行审查……摘要在此处截断）

    arXiv:2611.03868v2 Announce Type: replace  Abstract: With the rise of Group Agent such as Claude Tag, agents increasingly serve as digital workers for long-term team collaboration. These agents operate over shared contexts that continuously accumulate through multi-user interactions. However, existing agent memory systems are mainly designed for individual users and struggle to capture group-level knowledge in shared contexts, including group relationships and collaboratively formed knowledge. Manual memory strategies further limit adaptation to diverse and evolving shared contexts. To this end, we propose \textbf{EvoGroup (EvoG)}, a self-evolving harness for group agents that starts from a minimal six-tool cold start and adapts through interaction with shared context. EvoG uses confidence and task outcomes to select informative trajectories, while also eliciting self-reflections on uncertainty in low-confidence cases. The analysis agent then examines selected trajectories through adap
    
[^262]: S1CogBench：系统1决策模型在认知实验中能做什么与不能做什么

    S1CogBench: What System One Decision Models Can and Cannot Do on Cognitive Experiments

    [https://arxiv.org/abs/2611.00911](https://arxiv.org/abs/2611.00911)

    该论文提出S1CogBench基准，通过24项认知任务、27种评估模式，结合人类反应预测、自主执行与受控任务操纵，系统揭示了系统1决策模型的认知能力与局限，发现了聚合分数无法捕捉的模型行为差异与失败模式。

    

    摘要（arXiv:2611.00911v2，公告类型：replace-cross）：人类与人工智能的决策涉及多种认知能力。系统1（System One）决策模型能够产生快速、结构化的选择，然而其认知优势与局限仍鲜为人知。我们提出了S1CogBench，一个包含24项成熟认知任务和27种评估模式的基准，用于评估七个开放模型以及API模型Jev。该基准结合了人类反应预测、自主执行与受控任务操纵，以揭示聚合分数所遗漏的优势与失败。我们发现被评估的各个模型呈现出截然不同的行为特征：在这些模型中，某些学习任务上的强劲表现与无法收集信息或无法根据反馈进行调整并存，而高准确率也并不保证模型能像人类一样应对变化的任务需求。共享读出控制实验表明，模型排名在一定程度上取决于选择是如何被提取的。与生成式语言模型的独立延迟比较……（原文摘要在此处截断）

    arXiv:2611.00911v2 Announce Type: replace-cross  Abstract: Decision-making in humans and AI involves multiple cognitive abilities. System One decision models produce fast, structured choices. Their cognitive strengths and limitations, however, remain poorly understood. We introduce S1CogBench, a benchmark of 24 established cognitive tasks and 27 evaluation modes, evaluating seven open models and the API model Jev. It combines human-response prediction, autonomous execution, and controlled task manipulations to reveal strengths and failures that aggregate scores miss. We find distinct behavioral profiles across the evaluated models. In these models, strong performance on some learning tasks coexists with failures to gather information or adapt to feedback, while high accuracy does not guarantee human-like responses to changing task demands. Shared readout controls show that model rankings depend partly on how choices are extracted. Separate latency comparisons with generative language m
    
[^263]: 不要选定赢家：知识冲突需要先验，而非规则

    Don't Pick a Winner: Knowledge Conflicts Need a Prior, Not a Rule

    [https://arxiv.org/abs/2610.36169](https://arxiv.org/abs/2610.36169)

    论文证明，检索增强语言模型中检索上下文与内部知识的冲突无法靠设计时固定的规则（如一律信上下文或信模型）最优解决，且自适应解码依赖的对称散度不包含判断依据，正确做法是结合分别评估各来源的证据与上下文可靠性的先验。

    

    检索增强语言模型从两个来源获取答案：检索到的上下文和其自身的知识，当上下文不完整或错误时，这两者就会产生分歧。现有方法通过在设计阶段就固定的规则来解决这种分歧：遵循上下文、按上下文对模型的影响程度按比例放大它，或者信任模型的记忆。每种规则在某些部署场景中都必然出错。在双来源的决策理论模型中，任何固定规则的得分与可靠上下文所占比例呈线性关系，而可获得的最佳得分是凸函数，因此每个固定规则在除恰好最优情形之外的任何情况下都会被超越；而且两个来源之间的对称散度——即自适应解码所依赖的信号——不携带任何关于哪个来源正确的信息。因此，解决冲突需要两个现有方法都未保留的输入：分别关于每个来源的证据，以及关于上下文正确频率的先验。我们通过实验验证了这些主张……

    arXiv:2610.36169v1 Announce Type: new  Abstract: A retrieval-augmented language model answers from two sources, the retrieved context and its own knowledge, and the two disagree whenever the context is incomplete or wrong. Existing methods settle the disagreement with a rule fixed at design time: follow the context, amplify it in proportion to how far it moves the model, or trust the model's memory. Each rule is confidently wrong in some deployment. In a decision-theoretic model of two sources, the score of any fixed rule is linear in the share of reliable contexts while the best attainable score is convex, so every fixed rule is beaten wherever it is not exactly optimal; and a symmetric divergence between the two sources, the signal adaptive decoding uses, carries no information about which one is right. Resolving a conflict therefore needs two inputs that no existing method keeps: evidence about each source separately, and a prior on how often the context is right. We test these clai
    
[^264]: SimPOTrans：基于强化学习的离线语音翻译到同声语音翻译的自适应方法

    SimPOTrans: Self-Adaptation for Offline-to-Simultaneous Speech Translation via Reinforcement Learning

    [https://arxiv.org/abs/2610.35042](https://arxiv.org/abs/2610.35042)

    SimPOTrans提出了一种简单的两阶段强化学习后训练框架，使离线语音翻译模型无需依赖合成轨迹或多目标联合优化即可自适应地获得低延迟的同声语音翻译能力。

    

    同声语音翻译（SimulST）旨在以低延迟翻译持续进行的语音，同时保持翻译质量。近期研究采用大语言模型（LLM）进行SimulST，并将其建模为多轮对话任务以实现高效生成，达到了最先进的性能。然而，现有的对话式SimulST方法通常依赖专门的训练方案来习得同声翻译行为：要么使用合成的读/写轨迹，这可能提供次优的训练信号；要么联合优化翻译质量与延迟，而这种相互竞争的目标可能导致优化不稳定。本文提出了SimPOTrans，这是一个强化学习（RL）框架，能够使离线语音翻译模型自适应地转变为对话式SimulST。通过一个简单的两阶段强化学习后训练流程，SimPOTrans对离线模型表现出同声翻译行为给予奖励……（摘要此处截断）

    arXiv:2610.35042v1 Announce Type: new  Abstract: Simultaneous speech translation (SimulST) aims to translate ongoing speech with low latency while preserving translation quality. Recent studies have adopted large language models (LLMs) for SimulST and formulated it as a multi-turn dialogue task for efficient generation, achieving state-of-the-art performance. However, existing dialogue-style SimulST approaches typically rely on specialized training schemes to acquire simultaneous translation behavior, either using synthesized read/write trajectories, which may provide suboptimal training signals, or jointly optimizing translation quality and latency, whose competing objectives may cause optimization instability. In this paper, we introduce SimPOTrans, a reinforcement learning (RL) framework that enables offline speech translation models to self-adapt to dialogue-style SimulST. Through a simple two-stage RL post-training pipeline, SimPOTrans rewards an offline model for exhibiting trans
    
[^265]: ThinkBit：搜索码字、重新校准缩放因子、以推理为准进行选择

    ThinkBit: Search Codewords, Recalibrate Scales, Select by Reasoning

    [https://arxiv.org/abs/2610.34886](https://arxiv.org/abs/2610.34886)

    ThinkBit是一种旨在保持大语言模型推理能力的严格标量2比特量化框架，它通过层敏感度分配各层比特宽度、用Gumbel-softmax逐块搜索最优码字并重新校准缩放因子，有望将推理成本降低8倍。

    

    推理型语言模型每次回答会生成数千个token，其生成速度受内存带宽限制，因此若用2比特而非bfloat16存储权重，有望将推理成本降低8倍。现有2比特量化方法通常以困惑度和选择题问答准确率来评判，但这两项指标几乎无法反映模型是否仍能对更困难的问题进行推理。我们提出ThinkBit，一个严格基于标量的2比特量化框架，专为保持推理能力而设计，其中每个权重都表示为一个整数码字乘以由一组权重共享的bfloat16缩放因子。我们首先使用敏感度指标为每一层分配三值、2比特或3比特的层级，以在层间最优地分配比特宽度；随后采用一种基于Gumbel-softmax的逐层标量量化算法，逐块搜索最优码字。由于逐层方案无法捕捉量化层之间的相互作用……（摘要在此处被截断）

    arXiv:2610.34886v1 Announce Type: new  Abstract: Reasoning language models generate thousands of tokens per answer, and generation speed is limited by memory bandwidth, so storing weights in two bits instead of bfloat16 can potentially make inference 8$\times$ cheaper. Two-bit methods are usually judged by perplexity and multiple-choice question-answering accuracy, both of which say little about whether a model can still reason through more difficult problems. We present ThinkBit, a strictly scalar two-bit framework built to preserve reasoning, in which every weight is an integer codeword times a bfloat16 scale shared by a group of weights. We first use a sensitivity metric to assign each layer a ternary, 2-bit, or 3-bit tier to allocate bitwidths optimally among layers. This is followed by a layerwise Gumbel-softmax-based scalar quantization algorithm that searches for optimal codewords block by block. Since a layerwise scheme does not capture how quantized layers interact with each o
    
[^266]: 并非所有信息都值得询问：基于决策感知的大语言模型信息获取

    Not All Information Is Worth Asking For: Decision-Informed Information Seeking with LLMs

    [https://arxiv.org/abs/2610.32181](https://arxiv.org/abs/2610.32181)

    提出DIVA方法，让大语言模型基于证据的决策价值扣除成本后来评估每项检查是否值得进行，从而决定该查询什么信息以及何时停止，避免为无法改变决策或不值得的信息付费。

    

    大语言模型（LLM）越来越多地被用于在不完整信息下支持决策，在这种情况下，决定查询什么以及何时停止与最终答案同样重要。然而，LLM会陷入信息陷阱：它们会为那些无法改变决策或不值得其成本的检查（即昂贵的证据片段）付费，并且在证据已经充分的情况下仍然继续询问。为此，我们提出了决策感知的信息价值获取方法（Decision-Informed Value-of-information Acquisition，DIVA），这是一种基于证据决策价值的简单而有效的LLM信息获取程序。DIVA 1）让LLM通过简短的数值问题指定一个小型决策模型，即坏结果发生的可能性有多大，以及每项检查将如何改变这一概率；2）通过设想各候选检查的潜在结果能在扣除成本后对决策带来多大改善来评估每项候选检查的价值，当没有检查值得其成本时即停止。其变体DIVA-U进一步考虑了……

    arXiv:2610.32181v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used to support decisions under incomplete information, where deciding what to look up and when to stop matters as much as the final answer. However, LLMs fall into an information trap: They pay for checks, i.e., costly pieces of evidence, that cannot change their decision or are not worth their cost, and they keep asking when the evidence is already sufficient. To this end, we propose Decision-Informed Value-of-information Acquisition (DIVA), a simple yet effective procedure for LLM information seeking based on the decision value of evidence. DIVA 1) lets the LLM specify a small decision model, i.e., how likely a bad outcome is and how each check would shift this probability, through short numeric questions and 2) values each candidate check by how much its imagined outcomes improve the decision net of its cost, stopping when no check is worth its cost. Its variant, DIVA-U, further accounts 
    
[^267]: 英语和中文中的居高临下与恩赐性语言检测

    Patronizing and Condescending Language Detection in English and Mandarin

    [https://arxiv.org/abs/2610.31808](https://arxiv.org/abs/2610.31808)

    该论文提出了一种自动检测英语和中文中居高临下与恩赐性语言的系统，其中基于微调BERT的方法表现显著优于静态词嵌入结合卷积神经网络的方法，在开发集上取得了0.528的F1分数。

    

    居高临下与恩赐性语言（PCL）是一种有害语言形式，它贬低弱势群体并对其施以居高临下的怜悯，从而强化负面的社会刻板印象。然而，与明显的仇恨言论不同，这类语言往往难以检测，即使对人类评判者来说也是如此。本文提出了一种自动检测PCL的系统。我们的第一种方法使用静态词嵌入和卷积神经网络进行分类，第二种方法则使用针对PCL任务微调的预训练BERT嵌入。第二种方法明显更为成功，在开发集上取得了0.528的F1分数。

    arXiv:2610.31808v1 Announce Type: new  Abstract: Patronizing and condescending language (PCL) is a form of harmful language that belittles and assumes pity for vulnerable groups, reinforcing negative societal stereotypes. However, unlike overt hate speech, it is often difficult to detect, even for human judges. This paper proposes a system for the automated detection of PCL. Our first approach uses static word embeddings and a convolutional neural network for classification, while our second approach uses pre-trained BERT embeddings fine-tuned for the PCL task. Our second approach was considerably more successful, and achieved an F1 score of 0.528 over the development set.
    
[^268]: AfterDeleteBench：审计大语言模型智能体中删除后的信息持久性

    AfterDeleteBench: Auditing Post-Deletion Information Persistence in LLM Agents

    [https://arxiv.org/abs/2610.31366](https://arxiv.org/abs/2610.31366)

    本文提出AfterDeleteBench受控审计基准，揭示了LLM智能体删除原始记忆记录后，其派生状态（如摘要、分散存储的组件）仍可在约三分之二的案例中导致已删除的秘密信息被恢复，证明“删除”操作并不能保证信息真正被移除。

    

    许多LLM智能体维护外部持久记忆，并从过去的交互中派生出额外的状态，例如摘要。因此，删除原始记忆记录并不一定会移除由其派生内容所承载的信息。我们提出了AfterDeleteBench，这是一个针对固定权重LLM智能体中该失效模式的受控行为审计。对于每个合成的秘密信息，我们将一个先暴露后删除该秘密的智能体，与一个其他条件完全匹配但从未接触过该秘密的智能体进行比较，从而能够将删除后的信息恢复归因于最初的暴露。在我们的主要设置中，单次查询即可在大约三分之二的情况下从Qwen2.5-7B-Instruct中恢复已删除的秘密，而匹配的从未暴露对照组的恢复率为零。至关重要的是，恢复并不依赖于存活的逐字副本：当完整的秘密字符串已不存在、仅有按公开组合规则分别存储的组件时，精确重构的成功率仍达到62-（摘要在此处被截断）

    arXiv:2610.31366v1 Announce Type: cross  Abstract: Many LLM agents maintain external persistent memory and derive additional state from past interactions, such as summaries. Deleting an original memory record therefore need not remove information carried by its descendants. We introduce AfterDeleteBench, a controlled behavioral audit for this failure mode in fixed-weight LLM agents. For each synthetic secret, we compare an exposed-then-deleted agent with an otherwise matched agent that was never exposed to the secret, allowing post-deletion recovery to be attributed to the original exposure. In our primary setting, a single query recovers the deleted secret from Qwen2.5-7B-Instruct in roughly two thirds of cases, while matched never-exposed controls have zero recovery. Crucially, recovery does not require a surviving verbatim copy: when the complete secret string is absent and only separately stored components remain under a public composition rule, exact reconstruction succeeds in 62-
    
[^269]: GoiBERT：通过两阶段知识蒸馏构建紧凑型越南语语言模型

    GoiBERT: Compact Vietnamese Language Models via Two-Stage Knowledge Distillation

    [https://arxiv.org/abs/2610.30067](https://arxiv.org/abs/2610.30067)

    GoiBERT通过两阶段知识蒸馏（先从同分词器越南语编码器学习通用表示，再从大型教师模型获取软标签任务指导），构建了仅2600万和4900万参数、可直接处理原始文本的紧凑越南语编码器，在八项基准测试中以不到一半的参数量和两倍吞吐量取得非教师模型中的最高平均分数。

    

    越南语预训练编码器近年来发展迅速，但性能最强的模型要么是采用多语言词表的大型模型，要么依赖外部分词工具，导致部署成本高昂。我们提出了GoiBERT，这是一系列包含两个紧凑型越南语编码器的模型家族，参数量分别为2600万和4900万，可直接处理原始文本。GoiBERT从两个互补的教师模型中学习：首先由一个使用相同分词器的越南语编码器传授通用语言表示；随后由一个大得多的教师模型通过软标签提供任务级指导，且软标签的生成不会标注教师模型自身的训练数据。在涵盖文本分类、方面级情感分析、自然语言推理和命名实体识别的八项基准测试中，GoiBERT-large在非教师模型中取得了最高的平均分数，其参数量不到最强紧凑基线模型的一半，而吞吐量则是其两倍。GoiBERT-base保留了99%的……（原文摘要至此截断）

    arXiv:2610.30067v1 Announce Type: new  Abstract: Vietnamese pre-trained encoders have improved rapidly, but the strongest ones are large, multilingual-vocabulary models or depend on external word segmentation, which makes them costly to deploy. We present GoiBERT, a family of two compact Vietnamese encoders with 26M and 49M parameters that operate directly on raw text. GoiBERT learns from two complementary teachers. A same-tokenizer Vietnamese encoder first teaches general-purpose representations. A much larger teacher then provides task-level guidance through soft labels that are generated without ever labeling its own training data. Across eight benchmarks covering text classification, aspect-based sentiment analysis, natural language inference, and named entity recognition, GoiBERT-large achieves the highest average score among non-teacher models. It does so with fewer than half the parameters of the strongest compact baseline and twice its throughput. GoiBERT-base retains 99% of th
    
[^270]: 从结果到组件：面向LLM提出修复方案的反事实评估框架

    From Outcomes to Components: A Counterfactual Evaluation Framework for LLM-Proposed Repairs

    [https://arxiv.org/abs/2610.26650](https://arxiv.org/abs/2610.26650)

    该论文提出了一个反事实评估框架，将LLM提出的修复动作解耦为“目标记录选择”和“更新操作”两个组件，通过四种交叉执行方式分别评估各组件的独立贡献及其交互作用，从而超越单纯以成败论结果、更精细地评估LLM修复方案的质量。

    

    arXiv:2610.26650v2 公告类型： replace 摘要：大型语言模型（LLM）提出的修复动作指定了要更改哪些记录以及如何更改它们的值。一个失败的修复动作可能仍然包含有用的记录选择或有用的更新，这取决于两者是如何配对的。我们引入了一个反事实评估框架，将所选记录（目标）与所施加的更改（更新）分离开来。通过四种执行方式将提议的目标与更新同参考的目标与更新进行组合，以衡量纠正或保留每个组件的效果以及它们之间的交互作用。我们在两个任务上评估了该框架：交通分配任务（需要从道路计数中识别受影响的出行需求）和数据库修复任务（需要从聚合报告中识别受影响的行）。注入的故障提供了一个可逆转该故障的参考动作，恢复率则衡量一个动作相对于该参考动作的损失减少量。在交通实验中，对于稀疏目标的动作，保留……

    arXiv:2610.26650v2 Announce Type: replace  Abstract: A repair action proposed by a large language model (LLM) specifies which records to change and how to change their values. A failed action may still contain a useful choice of records or a useful update, depending on how the two are paired. We introduce a counterfactual evaluation framework that separates selected records (targets) from the applied change (an update). Four executions combine proposed and reference targets and updates to measure the effects of correcting or retaining each component and their interaction. We evaluate the framework on two tasks: traffic assignment, where affected demand must be identified from road counts, and database repair, where affected rows must be identified from aggregate reports. An injected fault supplies a reference action that reverses it, and the recovery rate measures an action's loss reduction relative to that reference. For sparse-target actions in the traffic experiments, retaining the 
    
[^271]: 基于干预式步骤信度的推理高效学习方法

    Learning to Reason Efficiently with Interventional Step Credit

    [https://arxiv.org/abs/2610.25876](https://arxiv.org/abs/2610.25876)

    提出干预式步骤信度（ISC），通过参数级因果干预评估每个步骤对答案的真实贡献，并据此构建IGPO在强化学习中重缩放优势信号，实现最高64%的token缩减同时保持准确性。

    

    大型推理模型常常生成冗长的思维链轨迹，其中有用的中间步骤与不必要的步骤混杂在一起。近期方法探索了诸如注意力质量和步骤熵等步骤级信号来识别并抑制不必要的步骤。然而，尽管这些方法有效，此类信号反映的是模型在某一步骤的行为表现，而非该步骤对答案的真实贡献。为解决这一问题，我们提出了干预式步骤信度（ISC），该方法采用因果干预的视角，通过有针对性的参数级干预来评估各步骤对推理过程的重要性。在ISC的基础上，我们进一步提出了IGPO，利用ISC在强化学习中指导细粒度的优势重缩放，从而在保留重要步骤的同时减少冗余步骤。在两个模型规模和九个基准上的实验表明，IGPO实现了最高64%的平均token缩减，并在所对比的方法中取得了更优的精度-效率权衡。

    arXiv:2610.25876v2 Announce Type: replace  Abstract: Large reasoning models often produce lengthy chain-of-thought (CoT) traces mixing useful intermediate steps with unnecessary ones. Recent methods explore step-level signals such as attention mass and step entropy to identify and suppress unnecessary steps. Despite their effectiveness, such signals reflect the model's behavior at a step rather than that step's contribution to the answer. To address this, we propose the interventional step credit (ISC), which takes a causal-intervention view and assesses step importance to the reasoning through targeted parameter-level interventions. Building on ISC, we further propose IGPO, which uses ISC to guide fine-grained advantage rescaling in reinforcement learning, reducing redundant steps while preserving the important ones. Experiments across two model scales and nine benchmarks show that IGPO achieves up to 64% average token reduction and better accuracy-efficiency trade-offs among compared
    
[^272]: 大型语言模型中的认知地图

    Cognitive Maps in Large Language Models

    [https://arxiv.org/abs/2610.25596](https://arxiv.org/abs/2610.25596)

    超过百亿参数的大型语言模型会形成类似动物认知地图的抽象关系表征，关系以成对链接形式回溯式组合存储，扰动其中稀疏的键值对还能植入“虚假记忆”并引发可预测的行为变化。

    

    长期以来，有观点认为动物会构建认知地图以在新环境中支持灵活的行为。我们通过关系推理任务和因果“马赛克”实验，检验了大型语言模型是否形成类似的内部表征。参数规模超过百亿的模型能够推断出未明确陈述的关系，并将其泛化到合成的实体名称上。在跨模型、跨任务的实验中，模型形成了对关系结构的抽象表征，并将其与实体身份的表征以相加的方式结合。关系主要以成对链接的形式存储并进行回溯式组合，而非前瞻性地编码在一个全局坐标系中。一组稀疏且分布式的键值对中介了这种绑定机制；扰动这些键值对可以植入“虚假记忆”，从而产生可预测的行为改变。我们的发现揭示了一种类似于认知地图的保守组织结构，它支持灵活而系统的行为。

    arXiv:2610.25596v2 Announce Type: replace  Abstract: It has long been proposed that animals construct cognitive maps to support flexible behavior in novel environments. We tested whether large language models form analogous internal representations using relational reasoning tasks and causal "mosaic" experiments. Models beyond the ten-billion-parameter scale inferred unstated relationships and generalized to synthetic entity names. Across models and tasks, models formed abstract representations of relational structure, additively combining them with representations of entity identity. Relationships were primarily stored as pairwise links and composed retrospectively, rather than prospectively encoded in a global coordinate system. A sparse, distributed set of key-value pairs mediated binding; perturbing them implanted "false memories" that produced predictable behavioral changes. Our findings reveal a conserved organization analogous to a cognitive map supporting flexible and systemati
    
[^273]: 双任务向量合并：利用情感与ASR知识进行低资源阿尔茨海默病检测

    Dual Task Vector Merging: Leveraging Emotion and ASR Knowledge for Low-Resource Alzheimer's Disease Detection

    [https://arxiv.org/abs/2610.24870](https://arxiv.org/abs/2610.24870)

    提出双任务向量合并方法，将情感和ASR微调模型的任务向量注入冻结的wav2vec 2.0各transformer层，仅训练不到0.1%的参数，在低资源阿尔茨海默病语音检测上优于冻结探针、LoRA和全量微调。

    

    从语音中检测阿尔茨海默病（AD）受益于副语言和语言两类线索，但模型训练常常受到数据有限的制约。对大型预训练语音编码器进行微调容易过拟合，而冻结探针方法又使编码器的任务相关知识未被充分利用。因此，我们提出了双任务向量合并，这是一种参数高效的方法，利用在AD任务之外学到的任务知识来适配冻结的wav2vec 2.0骨干网络。具体而言，我们将两个任务向量（从情感微调和ASR微调的wav2vec 2.0模型导出的权重增量）注入每个transformer层。在AD训练期间，仅优化逐层合并系数和线性分类头，更新的参数不到全量微调所需参数的0.1%。在ADReSS和ADReSSo数据集上的说话人无关实验表明，双任务合并优于冻结探针、LoRA和全量微调。

    arXiv:2610.24870v2 Announce Type: replace-cross  Abstract: Alzheimer's Disease (AD) detection from speech benefits from both paralinguistic and linguistic cues, yet model training is frequently constrained by limited data. Fine-tuning a large pretrained speech encoder can easily overfit, while a frozen probe leaves the encoder's task-relevant knowledge underutilized. Therefore, we propose Dual Task Vector Merging, a parameter-efficient method that adapts a frozen wav2vec 2.0 backbone using task knowledge learned outside the AD task. Specifically, we inject two task vectors, derived as weight deltas from emotion- and ASR-fine-tuned wav2vec 2.0 models, into each transformer layer. During AD training, only layer-wise merging coefficients and a linear classification head are optimized, updating less than 0.1% of the parameters required for full fine-tuning. Speaker-independent experiments on ADReSS and ADReSSo show that dual merging improves over frozen probes, LoRA, and full fine-tuning, 
    
[^274]: EMO：一种通过交替上下文优化与Logits引导实现闭环测试时计算的框架

    EMO: A Closed-Loop Test-Time Computation Framework via Alternating Context Optimization and Logits Steering

    [https://arxiv.org/abs/2610.22160](https://arxiv.org/abs/2610.22160)

    提出EMO框架——一个受EM启发的免训练闭环测试时计算框架，通过交替进行上下文估计（E步）与置信度约束的logit引导（M步），实现对冻结语言模型分布的自适应调控。

    

    测试时上下文优化通过文本反馈来适配冻结的语言模型，但普通的条件生成无法对“强化上下文更新所引起的分布变化”的强度进行独立控制。我们提出了EMO，这是一个受期望最大化（EM）启发的免训练框架，它交替进行问题特定的上下文估计（E步）和分布精炼（M步）。E步利用来自外部评判器的文本梯度来修订系统上下文，且无需访问标准答案。M步在共享前缀下对比修订后上下文与先前上下文条件下的下一个词元分布，以构建受置信度约束的logit校正。对被引导生成结果的反馈将驱动下一轮上下文更新，从而将跨轮次的自适应过程与单次生成内的干预耦合起来。在理论上，我们通过一个共享的目标KL散度函数将参数优化与上下文优化联系起来……

    arXiv:2610.22160v1 Announce Type: cross  Abstract: Test-time context optimization adapts frozen language models through textual feedback, but ordinary conditional generation provides no separate control over how strongly to reinforce the distributional changes induced by a context update. We introduce EMO, a training-free framework inspired by expectation--maximization that alternates question-specific context estimation (E-step) and distribution refinement (M-step). The E-step revises a system context using textual gradients from an external judge without access to gold answers. The M-step contrasts next-token distributions under the revised and preceding contexts at a shared prefix to construct a confidence-constrained logit correction. Feedback on the steered response drives the next context update, coupling adaptation across rounds with intervention within each generation. Theoretically, we connect parameter and context optimization through a shared target-KL objective and additive
    
[^275]: CascadeLedger：LLM级联中信息与资源完整性的反事实审计

    CascadeLedger: Counterfactual Auditing of Information and Resource Integrity in LLM Cascades

    [https://arxiv.org/abs/2610.20668](https://arxiv.org/abs/2610.20668)

    CascadeLedger提出了一个面向预算受限LLM级联的反事实执行审计框架，通过聚合等价轨迹有效性和反事实前缀无干扰性等机制，审计路由决策是否仅使用了合法可观测信息，并能定位最早违规点与最小隐藏见证。

    

    我们提出了CascadeLedger，一个面向预算受限语言模型级联的反事实执行审计框架。该协议强制执行“先调用后读取”语义，将成功的读取操作绑定到服务与缓存标识上，记录可用性状态及各组件的预算转换，并在接入任何目标模型或任务评分器之前冻结事件轨迹。其核心对象是聚合等价轨迹有效性：两次执行可以拥有相同的最终答案、声明的资源投影和服务直方图，但其路由决策是否仅使用了合法可观测的信息却可能存在差异。我们用反事实前缀无干扰性（CPNI）来补充单轨迹不变量，该性质在耦合可见前缀与策略随机性的同时，仅改变一个声明的隐藏族。反事实影响边界（CIF）定位最早违规的前缀以及一个最小隐藏见证；保持投影的对抗性变异（PPAM）

    arXiv:2610.20668v1 Announce Type: cross  Abstract: We introduce CascadeLedger, a counterfactual execution-audit framework for budgeted language-model cascades. The protocol enforces call-before-read semantics, binds successful reads to service and cache identities, records availability and component-wise budget transitions, and freezes the event trace before any target or task scorer is joined. The central object is aggregate-equivalent trace validity: two executions can share a final answer, declared resource projection, and service histogram while differing in whether their routing decisions used only legitimately observable information. We complement single-trace invariants with counterfactual prefix non-interference (CPNI), which couples a visible prefix and policy randomness while changing only a declared hidden family. The counterfactual influence frontier (CIF) localizes the earliest violating prefix and a minimal hidden witness; projection-preserving adversarial mutation (PPAM)
    
[^276]: 面向策略优化的函数空间时间自蒸馏

    Function-Space Temporal Self-Distillation for Policy Optimization

    [https://arxiv.org/abs/2610.19687](https://arxiv.org/abs/2610.19687)

    本文提出单策略的函数空间策略优化框架FSPO，以稀疏的历史下一词元分布作为固定时间目标进行自蒸馏，无需维护持久教师模型即可提供稳定密集的词元级监督，并通过特权分歧校正与可靠性自适应锚定提升策略优化效果。

    

    可验证奖励强化学习（RLVR）提升了语言模型的推理能力，但标量结果只能为响应轨迹提供粗略的监督信号。自蒸馏通过将无辅助的策略与基于反馈信息的自教师进行比较，能够提供更密集的词元级指导；然而教师会随学生一同演化，导致监督目标不稳定，因而需要额外的正则化。我们提出了函数空间策略优化（FSPO），这是一个单策略框架，将当前的特权适应与函数空间时间整合相结合。FSPO将稀疏的历史下一词元分布存储为固定的时间目标，在无需维护持久教师模型的情况下实现时间上的分离。该框架进一步引入特权分歧校正以显式抑制局部被高估的动作，并引入可靠性自适应锚定，在自生成证据重复时强化参考监督（摘要原文在此处截断）。

    arXiv:2610.19687v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) improves reasoning in language models, but scalar outcomes provide coarse supervision over response trajectories. Self-distillation offers denser token-level guidance by comparing an unassisted policy with a feedback-informed self-teacher, yet the teacher evolves with the student, creating unstable targets and motivating additional regularization. We introduce Function-Space Policy Optimization (FSPO), a single-policy framework that combines current privileged adaptation with function-space temporal consolidation. FSPO stores sparse historical next-token distributions as fixed temporal targets, providing temporal separation without maintaining a persistent teacher model. It further introduces privileged disagreement correction to explicitly suppress locally overvalued actions, reliability-adaptive grounding that strengthens reference supervision when self-generated evidence repeated
    
[^277]: SEAR：自我进化的智能体机器人

    SEAR: Self-Evolving Agentic Robotics

    [https://arxiv.org/abs/2610.18792](https://arxiv.org/abs/2610.18792)

    SEAR提出了一个自我进化智能体机器人框架与基准，让语言模型智能体通过“代码即策略”、“智能体即策略”和“自动研究”三种模式自主改进机器人，并通过严格对照实验验证智能体学到的是真正可迁移的经验，而非仅仅来自更多尝试、熟悉任务或运气。

    

    前沿语言模型智能体现在能够自主改进机器人：它们编写控制代码、进行测试，并将有效的部分保留为技能和记忆，以供下一个任务使用。我们提出了SEAR（自我进化智能体机器人），这是一个围绕两个核心问题构建的框架与基准测试：智能体是真的在学习，还是只是尝试得更频繁？它所学到的内容在新任务、新模拟器以及真实机器人上是否仍然有效？该框架以三种模式运行智能体：编写成为策略的代码（代码即策略，code-as-policy）、在控制回路中实时行动（智能体即策略，agent-as-policy）、或作为研究者对视觉-语言-动作模型进行微调（自动研究，auto-research）。该基准测试增设了对照实验，以将保留的经验与重复尝试、熟悉任务、特权模拟器状态、更大的计算预算以及运气等因素区分开来。在七个前沿语言模型、330个模拟任务与5个物理任务、累计超过四年的智能体运行时间的实验中，我们重点展示了三个……（原文在此处截断）

    arXiv:2610.18792v1 Announce Type: cross  Abstract: Frontier language-model agents can now improve robots on their own: they write control code, test it, and keep what works as skills and memories for the next task. We introduce SEAR (Self-Evolving Agentic Robotics), a framework and benchmark built around two questions. Is the agent really learning, or just trying more often? And does what it learns still help on new tasks, in a new simulator, and on a real robot? The framework runs an agent in three modes: it writes code that becomes the policy (code-as-policy), acts live in the control loop (agent-as-policy), or works as a researcher that fine-tunes a vision-language-action model (auto-research). The benchmark adds controls that separate retained experience from repeated attempts, familiar tasks, privileged simulator state, larger budgets, and luck. Across seven frontier language models, 330 simulated and five physical tasks, and over four years of agent runtime, we highlight three fi
    
[^278]: 词语的起止边界在哪里

    Where Words Begin and End

    [https://arxiv.org/abs/2610.17782](https://arxiv.org/abs/2610.17782)

    该论文通过对Whisper进行LoRA微调以时间戳标记形式预测词的起止边界，仅用47小时人工标注数据训练，在多种语言和测试条件下均超越MFA等现有最优系统，将TIMIT上的词边界误差降至11.6毫秒。

    

    强制对齐器（Forced Aligner）用于在音频中定位已知转写文本中每个单词的位置，许多语音处理流程都依赖于它们。我们在朗读、会话和电话英语语音上，将九种对齐器配置与人工标注的词边界进行了比较。结果表明，蒙特利尔强制对齐器（MFA）最为精确，而CTC对齐器给出的词起始时间偏晚，这是因为单词内部的大多数帧都被分配给了空白（blank）标记。随后，我们使用LoRA对Whisper进行微调，使其以时间戳标记（timestamp tokens）的形式预测每个词的起点和终点。训练仅使用人工标注的边界，涵盖87种语言共47小时的数据。所得到的对齐器在所有英语测试条件下都比MFA更精确，也优于MFA自己的韩语和荷兰语模型。在TIMIT数据集上，按照FA-Bench的协议和代码，其词边界误差为11.6毫秒，而已发表的最好系统为18.2毫秒。在电话会话场景中，有两个设计选择最为关键：时间戳槽位放置在其所标记的词之后，以及训练时使用带有噪声的转写文本……

    arXiv:2610.17782v3 Announce Type: replace  Abstract: Forced aligners locate each word of a known transcript in the audio, and many speech pipelines depend on them. We compare nine aligner configurations against human word boundaries on read, conversational and telephone English. The Montreal Forced Aligner (MFA) is the most precise, and CTC aligners start words late because most frames inside a word go to the blank token. We then fine-tune Whisper with LoRA to predict the start and end of each word as timestamp tokens. Training uses only boundaries placed by people, 47 hours in 87 languages. The resulting aligner is more precise than MFA on every English test condition and than MFA's own Korean and Dutch models. Under FA-Bench's protocol and code on TIMIT, its word-boundary error is 11.6 ms, against 18.2 ms for the best published system. Two choices matter most on telephone conversations. The timestamp slots are placed after the word they time, and training uses noisy transcripts, whic
    
[^279]: 多模态数据混合的缩放定律

    Scaling Laws for Multimodal Data Mixtures

    [https://arxiv.org/abs/2610.14423](https://arxiv.org/abs/2610.14423)

    该研究通过268个基于MoE架构、参数规模从4.57亿到83亿的实验，首次推导出文本、视觉和音频三种模态的数据混合缩放定律，并发现各模态的最优计算分配是模态特定的。

    

    前沿AI系统正日益呈现原生多模态特性，在文本、视觉和音频等多种模态上进行联合预训练。然而，对于用于预训练这些系统的多模态数据混合的科学理解——即每种模态应混合多少，以及会对其他模态造成何种潜在的干扰代价——在很大程度上是缺失的或被保密的。在这项工作中，我们推导了三种模态（文本、视觉和音频）的数据混合缩放定律。多模态大语言模型越来越多地采用混合专家架构，因为MoE能够高效扩展并部分限制跨模态干扰。因此，我们使用MoE进行了268个实验，参数规模从4.57亿到83亿不等，训练数据多达1500亿个token。我们的工作为训练多模态大语言模型的多模态数据混合提供了多个可操作的洞见。首先，计算最优配置是特定于模态的：音频模态是模型密集型的，更倾向于扩展参数规模……

    arXiv:2610.14423v4 Announce Type: replace  Abstract: Frontier AI systems are increasingly natively multimodal, jointly pretrained on multiple modalities, such as text, vision, and audio. However, the scientific understanding of the multimodal data mixtures used to pretrain these systems --- how much of each modality to mix, and at what potential interference cost to the others --- is largely absent or gatekept. In this work, we derive data mixing scaling laws for three modalities: text, vision, and audio. Multimodal Large Language Models (MLLMs) increasingly adopt Mixture-of-Experts (MoE) architectures, as MoEs scale efficiently and partially limit cross-modal interference. We therefore use MoEs to conduct 268 experiments ranging from 457M to 8.3B parameters, on up to 150 billion tokens. Our work leads to multiple actionable insights into multimodal data mixing for training MLLMs. First, compute optima are modality-specific: audio modality is model-heavy, favoring scaling parameters ov
    
[^280]: 基于连续比特流扩散的多模态协同生成

    Multimodal Co-Generation With Continuous Bitstream Diffusion

    [https://arxiv.org/abs/2610.14349](https://arxiv.org/abs/2610.14349)

    该论文提出将连续比特流扩散（CoBit）扩展为一个统一的多模态生成框架，仅用一套训练与采样协议和一个模型检查点，即可在图像-文本、语音-文本、蛋白质序列-结构等多种模态间实现联合生成与双向条件生成，且无需学习的分词器。

    

    arXiv:2610.14349v2 公告类型： 替换 摘要：我们证明连续比特流扩散（CoBit）——最初为语言建模而开发——提供了一个统一框架，能够使用相同的训练和采样协议进行联合与条件多模态生成。在图像-文本、语音-文本以及蛋白质序列-结构建模中，模型均从头开始独立训练，但每个模型都使用单一的输入投影、Transformer 骨干网络、逐比特预测头以及跨模态共享的二进制分数匹配目标。在每种设置中，仅需一个检查点，通过改变比特流中被观测的部分，即可支持联合生成以及训练中所包含的各条件生成方向。我们首先在 MNIST-Sum 上验证该方法——这是一个受控的图像-文本任务，将原始二进制图像与编码为文本的方程配对——在无需学习的分词器的情况下实现了近乎完美的条件准确率和很高的联合一致性。在自然图像与字幕上，分别基于 CC3M 和 CC……（原文摘要至此被截断）

    arXiv:2610.14349v2 Announce Type: replace  Abstract: We show that continuous bitstream diffusion (CoBit), originally developed for language modeling, provides a unified framework for joint and conditional multimodal generation using the same training and sampling protocol. Across image-text, speech-text and protein sequence-structure modeling, models are trained separately from scratch, but each uses a single input projection, transformer backbone, bitwise prediction head and binary score-matching objective shared across its modalities. Within each setting, a single checkpoint supports joint generation and the conditional directions included in training by changing which parts of the bitstream are observed. We first validate the approach on MNIST-Sum, a controlled image-text task pairing raw binary images with equations encoded as text, achieving near-perfect conditional accuracy and high joint consistency without learned tokenizers. On natural images and captions, separate CC3M and CC
    
[^281]: 提示词与规则之争：语音用户模拟器中语音自然性行为的审计与控制

    Prompts versus Rules: Auditing and Controlling Speech Naturalness Behaviors in Voice User Simulators

    [https://arxiv.org/abs/2610.11015](https://arxiv.org/abs/2610.11015)

    研究发现，基于提示词的方法无法可靠地让语音用户模拟器产生不流畅、打断和反馈等自然语音行为，而基于规则的注入算法能够更一致、更自然地控制这些行为。

    

    随着语音代理在商业上日益流行，用于评估已部署代理的用户模拟器也在不断发展，以包含更真实、多变和多样化的语音自然性行为——不流畅（disfluency）、打断（interruption）和反馈性附和（backchanneling）。用户模拟器的质量直接影响代理评估结果的有效性。然而，我们发现迄今为止的大多数研究都未曾详细检验这些行为的预期配置是否真的在模拟中得以实现。在本研究中，我们审计了tau-Voice（我们自己的基于LLM的提示方法，涵盖三个模型）以及我们的基于规则的注入算法（针对不流畅、打断和反馈）所实际实现的自然性行为。我们发现，通过提示词来引发这些行为是不可靠的，其产生的语音与指令不一致，其位置和分布也不如指令所暗示的那样自然。相比之下，我们基于规则的、与模型无关的算法……

    arXiv:2610.11015v1 Announce Type: new  Abstract: As voice agents gain more popularity commercially, the user simulators used to evaluate the deployed agents are also being developed to include more realistic, variable, and diverse speech naturalness behaviors -- disfluency, interruption and backchanneling. The quality of the user simulator directly affects the validity of agent evaluation results. However, we find that most studies so far have not examined in detail whether the intended configuration for these behaviors is realized in the simulation. In this study, we audit the realized naturalness behaviors of tau-Voice, our own LLM-based prompting approach across three models, and our rule-based injection algorithm for disfluency, interruption, and backchanneling. We find that prompting for these behaviors is unreliable and produces speech inconsistent with the instructions, placed and distributed less naturally than the instruction implies. In contrast, our rule-based, model-free al
    
[^282]: 测试框架修复了什么？一项关于可见性、基线充分性与评估缺陷的预注册研究

    What Does a Harness Repair? A Preregistered Study of Visibility, Baseline Adequacy and Evaluation Defects

    [https://arxiv.org/abs/2610.05533](https://arxiv.org/abs/2610.05533)

    本预注册研究通过系统实验发现，测试框架搜索带来的评测分数提升往往源于解析器可见性问题和评估缺陷等伪影而非真实能力增益，且简单的关闭思考设置在多数情况下足以媲美甚至胜过经过搜索优化的框架配置。

    

    测试框架搜索会在冻结模型周围保留对提示词、token预算或解析器的更改，只要该更改能提升评测分数。这种提升可能来自解析器此前无法读取的答案、较弱的对比基线或评估缺陷。我们预注册了两项关于这些提升来源的研究，使用三个参数量从1.7B到8B的模型以及Qwen3-14B，并报告了全部65个主要终点。在12个模型-基准组合中的7个里，关闭思考模式比受限思考设置获得了更高的准确率，且每次提升主要来自那些在受限思考设置下没有可读答案的问题。对于小模型，关闭思考的设置在9个组合中的7个里并不显著劣于救援配置，对于1.7B模型，也不劣于四个通过GEPA选择的测试框架。在14B规模上，两个GEPA测试框架在LongevityBench字母任务上比它高出30到34分；但在描述性分析中，它们并未显著超过最强的恒定标签基线。

    arXiv:2610.05533v2 Announce Type: replace-cross  Abstract: Harness search keeps a change to the prompts, token budgets or parsers around a frozen model if the change raises a score. Such a gain can come from answers the parser could not read before, a weak comparison or an evaluation defect. We preregistered two studies of where these gains come from, with three models of 1.7B to 8B parameters and with Qwen3-14B, and report all 65 primary endpoints. Turning thinking off raised accuracy over a capped thinking setting in 7 of 12 model-benchmark cells, each time mostly through questions the capped setting left without a readable answer. For the small models, the thinking-off setting was not meaningfully worse than a rescue configuration in 7 of 9 cells, nor, for the 1.7B model, than four GEPA-selected harnesses. At 14B, two GEPA harnesses beat it by 30 to 34 points on the LongevityBench letter tasks; in descriptive analyses they were not detectably above the strongest constant-label basel
    
[^283]: 能下棋并解释其走法的语言模型

    Language Models that Play Chess and Explain Their Moves

    [https://arxiv.org/abs/2610.03695](https://arxiv.org/abs/2610.03695)

    提出了Queen——一个40亿参数的国际象棋语言模型，通过将专家级棋力编码器与指令微调语言模型以交叉注意力方式结合，并利用贝尔曼更新的自然语言类比进行迭代蒸馏，使其在达到特级大师棋力的同时能够解释自己的走法。

    

    现代国际象棋引擎是沉默的专家：它们以超越人类的水平对弈，但不会为自己的走法提供解释。另一方面，语言模型（LM）可以生成听起来合理的解释，但其薄弱的棋力限制了其解释的实用价值。我们提出了Queen，一个40亿参数的国际象棋语言模型，它能够解释自己的走法和策略，同时达到典型特级大师的水平。我们的新颖框架通过互补组件实现特定领域的推理：编码器-解码器架构和迭代蒸馏算法。该架构通过交叉注意力将一个沉默的专家级国际象棋编码器与一个经过指令微调的语言模型相融合，并通过问答式课程训练，从编码器的表示中提取国际象棋概念。在这一领域适应模型的基础上，我们使用贝尔曼更新的自然语言类比来迭代改进其解释。

    arXiv:2610.03695v1 Announce Type: new  Abstract: Modern chess engines are silent experts: they play at a superhuman level, but do not offer explanations for their play. On the other hand, language models (LMs) can generate plausible-sounding explanations, but their weak playing strength limits the utility of their explanations. We introduce Queen, a 4B-parameter chess-language model that can explain its moves and plans while playing at the level of a typical Grandmaster. Our novel framework enables domain-specific reasoning through complementary components: an encoder-decoder architecture and an iterative distillation algorithm. This architecture integrates a silent expert chess encoder with an instruction-tuned LM through cross-attention, which we train via a question-answering curriculum to extract chess concepts from the encoder's representations. Building on this domain-adapted model, we iteratively improve its explanations with a natural-language analog of the Bellman update: the 
    
[^284]: ROUTEAUDIT：面向预算受限多验证器路由的交互感知识别方法

    ROUTEAUDIT: Interaction-Aware Identification for Budgeted Multi-Verifier Routing

    [https://arxiv.org/abs/2610.02808](https://arxiv.org/abs/2610.02808)

    ROUTEAUDIT将预算受限的多验证器路由形式化为契约条件化的识别问题，通过契约格、策略无关响应带和请求级边界三个可度量对象，在验证器目录与可用性随策略变化的情形下实现对路由策略效果的严格归因与因果识别。

    

    自适应多验证器系统通常通过端点的质量-成本差距进行比较，即使验证器目录、可用性、资源核算、信息过滤或评分器会随策略发生变化。我们将验证器路由形式化为一个契约条件化的识别问题。该契约记录了请求支持、验证器目录、实际可用性、资源核算、在线过滤以及轨迹后评分；一个匹配的路由对比仅改变策略坐标。ROUTEAUDIT为该契约增加了三个可度量的对象：契约格在所有可容许的桥接顺序上对坐标增量取平均，并报告由此得到的归因及其路径敏感性；策略无关的响应带在自适应策略揭示不同观测时识别成对的顺序对比；对于不完整的匹配，请求级边界利用仍然可观测的潜在结果，给出紧致的有限（摘要在此处截断）。

    arXiv:2610.02808v1 Announce Type: new  Abstract: Adaptive multi-verifier systems are commonly compared through endpoint quality-cost gaps, even when the verifier catalog, availability, accounting, information filtration, or scorer changes with the policy. We formulate verifier routing as a contract-conditioned identification problem. The contract records request support, verifier catalog, realized availability, resource accounting, online filtration, and post-trace scoring; a matched route contrast changes only the policy coordinate. ROUTEAUDIT adds three measurable objects to this contract. A contract lattice averages coordinate increments over every admissible bridge order and reports the resulting attribution together with its path sensitivity. A policy-independent response tape identifies paired sequential contrasts when adaptive policies reveal different observations. For incomplete matching, request-level bounds use whichever potential outcome remains observed and give a sharp fi
    
[^285]: Asterism：探索并将分散的观察结果综合为基于文献的假设与理论

    Asterism: Exploring and Synthesizing Scattered Observations into Literature-Grounded Hypotheses and Theories

    [https://arxiv.org/abs/2610.02673](https://arxiv.org/abs/2610.02673)

    Asterism系统通过层次化本体从数百篇论文中提取概念-关系三元组，让研究者能够策划证据图并在不同粒度上聚合观察结果，从而在保留研究者选择与直觉的前提下，将分散的观察结果综合为基于文献的假设与理论。

    

    理论将许多独立的观察结果纳入一个包含新颖假设的统一框架。构建这样一个理论的研究者必须综合散布在众多论文中的观察结果，这些论文描述着相关概念，但往往使用不同的术语。而哪些概念最为重要，还取决于研究者自身的偏好和研究问题。近期的方法利用大语言模型（LLM）来规模化理论综合，但却将研究者的选择和直觉自动化抹除了。我们提出了Asterism，该系统从数百篇论文中提取观察结果，形成概念-关系三元组，并将概念统一在一个层次化本体中。研究者可以借助该本体来策划证据图，并在不同粒度级别上聚合观察结果，从而将理论构建聚焦于特定感兴趣的现象。在实际部署中（n=10），研究者从观察结果逐步推进到理论，并保留了符合自身偏好的概念和假设。在两个案例研究中，免疫学团队……（摘要原文截断）

    arXiv:2610.02673v1 Announce Type: cross  Abstract: A theory draws many independent observations into one framework with novel hypotheses. A researcher building such a theory must synthesize observations scattered across many papers, each describing related concepts but often in different terms. Which concepts matter most also depends on their preferences and research questions. Recent approaches scale theory synthesis with LLMs, but automate away choices and intuitions from researchers. We present Asterism, which extracts observations from hundreds of papers as concept-relation triples, with concepts unified in a hierarchical ontology. Researchers curate an evidence graph using the ontology and aggregate observations at different levels of granularity to focus theory formation on specific phenomena of interest. In a field deployment (n=10), researchers worked from observations to theories, and kept concepts and hypotheses fitting their preferences. In two case studies, teams of immunol
    
[^286]: FAER：面向语言模型后训练的可审计、效用对齐的轨迹重放

    FAER: Auditable Utility-Aligned Trajectory Replay for Language Model Post-Training

    [https://arxiv.org/abs/2610.00385](https://arxiv.org/abs/2610.00385)

    FAER提出了一种可审计的全轨迹重放框架，通过学习器感知的效用对齐选择器弥合了重放选择与下游学习效果之间的差距，在GSM8K上显著优于均匀采样和格式反馈基线。

    

    重放选择器通常依据格式反馈、置信度、新鲜度或响应长度对缓存轨迹进行排序，然而缓存层面的正确性与下游学习器的效用是两个不同的目标。我们形式化了这种“选择到学习”的差距，并提出FAER作为一个可审计的全轨迹重放框架。其中免训练的固定选择器作为协议基线；FAER-UTILITY则是在互不相交的校准块上拟合的学习器感知选择器。归一化梯度对齐被报告为基线方法，而一次性的优化器感知虚拟更新提供了幅度感知的效用面。审计契约会在评估标签加入之前冻结观测字段和重放轨迹。在GSM8K数据集上使用Qwen2.5-1.5B-Instruct模型，匹配学习器的研究显示固定选择器在128次更新下质量达到0.6329，相比之下均匀采样为0.5482，格式反馈为0.6037。仅使用元数据的交叉拟合校准达到0.6...

    arXiv:2610.00385v1 Announce Type: cross  Abstract: Replay selectors often rank cached trajectories by format feedback, confidence, freshness, or response length, although cache-level correctness and downstream learner utility are distinct objectives. We formalize this selection-to-learning gap and introduce FAER as an auditable full-trajectory replay framework. Its training-free fixed selector is a protocol baseline; FAER-UTILITY is the learner-aware selector fitted on disjoint calibration blocks. The normalized gradient alignment is reported as a baseline, while a disposable optimizer-aware virtual update supplies a magnitude-aware utility surface. The audit contract freezes observed fields and replay traces before evaluation labels are joined. On GSM8K with Qwen2.5-1.5B-Instruct, the matched learner study reports quality 0.6329 for the fixed selector, compared with 0.5482 for uniform and 0.6037 for format-feedback under 128 updates. Metadata-only cross-fitted calibration reaches $0.6
    
[^287]: ContractRL：面向可审计工具调用修复的屏蔽式组相对策略优化

    ContractRL: Shielded Group-Relative Policy Optimization for Auditable Tool-Call Repair

    [https://arxiv.org/abs/2610.00328](https://arxiv.org/abs/2610.00328)

    ContractRL提出了一种契约约束的顺序修复协议，将验证器引导的JSON修复建模为有界决策过程，通过契约派生的动作掩码过滤非法修复操作，在仅生成34.4个token的情况下实现了0.9362的语义成功率，并保证了修复过程的可审计性。

    

    结构化工具调用往往在仅有少量字段违反模式或执行契约时就会失败。重新生成完整对象会扩大动作空间，并使重复修复难以审计。我们提出了ContractRL，这是一种契约约束的顺序修复协议，将验证器引导的JSON修复建模为一个有界决策过程。在每一步中，策略观察候选对象、带类型的验证器反馈、JSON Pointer、不可变的修复历史以及剩余预算；契约派生的动作掩码在确定性验证器执行状态转移之前过滤掉格式错误或被禁止的RFC-6902操作。我们为补丁、重试和放弃决策指定了契约约束的组相对目标，同时将规范目标和语义标签保持在在线状态之外，直到轨迹冻结。在相同的验证器信息下，ContractRL仅使用34.4个生成token就达到了0.9362的语义成功率。

    arXiv:2610.00328v1 Announce Type: new  Abstract: Structured tool calls often fail after only a small number of fields violate a schema or an execution contract. Regenerating the complete object enlarges the action surface and makes repeated repair difficult to audit. We introduce ContractRL, a contract-constrained sequential repair protocol that models verifier-guided JSON repair as a bounded decision process. At each step the policy observes the candidate, typed verifier feedback, JSON Pointer, immutable repair history, and remaining budget; a contract-derived action mask filters malformed or prohibited RFC-6902 operations before a deterministic validator performs the transition. We specify a contract-constrained group-relative objective for patch, retry, and abstention decisions while keeping canonical targets and semantic labels outside the online state until trace freeze. Under identical verifier information, ContractRL attains 0.9362 semantic success with 34.4 generated tokens, co
    
[^288]: 带收据的动作：联合绑定声明、证据与执行以实现可重放的工具型智能体审计

    Actions with Receipts: Jointly Binding Claims, Evidence, and Execution for Replayable Tool-Agent Auditing

    [https://arxiv.org/abs/2610.00327](https://arxiv.org/abs/2610.00327)

    该论文提出“声明锚定执行契约”，通过收据机制将智能体发出的声明、证据来源片段、执行前缀与来源版本联合绑定，并由确定性完整性验证器重建绑定关系，从而实现对工具型智能体行为的可重放审计。

    

    使用工具的智能体可以展示引用和执行日志，却留下一个关键关联未经审计：呈现给用户的声明是否就是已提交执行所发出的、且被所引用来源支持的声明。因此，一个有效的引用和一个有效的执行轨迹可以各自形式上完好，却被移植到其他声明、动作、运行或来源版本之上。我们提出了一种以声明为锚点的执行契约，将发出的声明、其精确的来源片段、产生该声明的有序执行前缀，以及该执行所观察到的来源版本和访问状态联合绑定在一起。每份收据包含一个发射锚点，用于确定性地定位该声明在已提交答案或含声明动作中的位置，同时包含来源标识符、偏移量、哈希值、引文以及域分离的执行承诺。一个确定性的完整性验证器会在加入语义或任务标签之前重建这些绑定关系。

    arXiv:2610.00327v1 Announce Type: cross  Abstract: Tool-using agents can expose citations and execution logs while leaving a critical association unaudited: whether the claim shown to a user is the claim emitted by the committed execution and supported by the cited source. A valid citation and a valid trace can therefore remain individually well formed while being transplanted across claims, actions, runs, or source versions. We introduce a claim-anchored execution contract that jointly binds the emitted claim, its exact source span, the ordered execution prefix that produced it, and the source version and access state observed by that execution. Each receipt contains an emission anchor that deterministically locates the claim inside a committed answer or claim-bearing action, together with source identifiers, offsets, hashes, quotes, and a domain-separated execution commitment. A deterministic integrity verifier reconstructs these bindings before semantic or task labels are joined. We
    
[^289]: DAGent：面向深度研究智能体的“先评估后生长”规划方法

    DAGent: Evaluate-then-Grow Planning for Deep Research Agents

    [https://arxiv.org/abs/2609.39154](https://arxiv.org/abs/2609.39154)

    DAGent提出“先评估后生长”的增量规划框架，编排器根据已完成节点的置信度和不确定性信号逐批扩展DAG任务图，克服了传统“先计划后修补”策略在深度研究任务中过早承诺、浪费计算的脆弱性。

    

    深度研究任务要求智能体能够在庞大的知识空间中导航，跨多个来源综合证据，并随着研究发现的涌现而动态调整其计划。基于有向无环图（DAG）的多智能体系统非常适合这类场景，因为它们支持并行执行，并将每个子任务隔离在聚焦的依赖上下文中。然而，现有的基于DAG的智能体在执行前就实例化任务级计划，只有在观察到失败或证据缺失之后才对图结构进行修补。这种“先计划后修补”（Plan-then-Patch）策略对于深度研究而言十分脆弱：系统在证据最薄弱的时候做出最强烈的承诺，而后期的修订则会在本不该规划的分支上浪费计算资源。我们提出了DAGent，一个采用“先评估后生长”（Evaluate-then-Grow）增量规划的基于DAG的多智能体框架：编排器一次一批地生长任务图，每次扩展都以已完成节点的置信度和不确定性信号为条件。

    arXiv:2609.39154v1 Announce Type: cross  Abstract: Deep research tasks require agents to navigate large knowledge spaces, synthesize evidence across many sources, and adapt their plans as findings emerge. Directed acyclic graph (DAG)-based multi-agent systems suit this setting because they support parallel execution and isolate each sub-task within a focused dependency context. Yet existing DAG-based agents instantiate a task-level plan before execution and repair the graph only after failures or missing evidence are observed. This Plan-then-Patch strategy is brittle for deep research: the system commits most strongly when its evidence is weakest, and later revisions waste computation on branches that should not have been planned. We propose DAGent, a DAG-based multi-agent framework with Evaluate-then-Grow incremental planning: an Orchestrator grows the task graph one batch at a time, conditioning each expansion on confidence and uncertainty signals from completed nodes. A hierarchical
    
[^290]: 所言而非所“想”：用于思维链验证的Type-6逻辑

    What Was Said, Not What Was 'Thought': Type-6 Logic for CoT Verification

    [https://arxiv.org/abs/2609.38420](https://arxiv.org/abs/2609.38420)

    该论文提出Type-6逻辑（带不确定性与递归算子的动态认知逻辑变体）及其图结构验证器，可检测出表层启发式方法遗漏的LLM思维链推理中的结构性缺陷，并支持推理过程的可视化。

    

    我们引入了Type-6逻辑，这是动态认知逻辑的一种变体，增强了两个算子（不确定性与递归），旨在对当代大语言模型（LLM）思维链（CoT）推理的推理动态进行建模。Type-6能够刻画常见的LLM推理病理，如未经许可的修订、省略三段论、循环回溯以及不可验证/错误的断言。我们提出了一种基于Type-6逻辑的验证器，它根据推理轨迹构建图，并依据Type-6的公理和推理规则对其进行检查。我们在横跨形式推理与非形式推理的四个数据划分上，对LLM生成的CoT评估了该框架。我们的验证器能够检测出表层启发式方法所遗漏的结构性不健全的推理步骤，并且便于对模型的推理过程进行可视化。在我们的语料库中，验证器表明推导出的矛盾是CoT中最常见的硬性失败类别，且轨迹中仅有约3%的命题具有……（原文在此截断）

    arXiv:2609.38420v1 Announce Type: cross  Abstract: We introduce Type-6 logic, a variant of dynamic epistemic logic augmented with two operators (uncertainty and recurrence), designed to model the inferential dynamics of contemporary large language model (LLM) chain-of-thought (CoT) reasoning. Type-6 accounts for common LLM reasoning pathologies such as unlicensed revision, enthymemes, loopbacks, and unverifiable/incorrect claims. We propose a verifier based on Type-6 logic that builds a graph out the trace, and checks it against Type-6's axioms and inference rules. We evaluate our framework on LLM-generated CoTs four splits spanning formal and informal reasoning. Our verifier detects structurally unsound reasoning steps that surface-level heuristics miss, and allows for easy visualisation of the model's reasoning process. In our corpus, our verifier shows that derived contradiction is the most common hard-fail category in CoT, and that only about 3\% of the propositions of a trace have
    
[^291]: VStress：面向重复验证器的相关性感知审计与自适应预算分配

    VStress: Correlation-Aware Auditing and Adaptive Budget Allocation for Repeated Verifiers

    [https://arxiv.org/abs/2609.36958](https://arxiv.org/abs/2609.36958)

    本文提出VStress可审计重放契约与VStress-CA相关性感知分配策略，通过估计重复验证器调用的条件边际信息来自适应分配预算并在信息不足时停止调用，从而在固定预算下以更低的调用成本获得更高的验证平衡准确率，同时通过受控审计刻画了该机制在极端损坏率下的适用边界。

    

    重复验证器调用只有在贡献条件信息时才有价值。我们提出了VStress——一种可审计的重放契约，以及VStress-CA——一种相关性感知的分配策略。该策略在密封的校准集上估计未查询验证器的条件边际信息，对不确定性进行折扣，按调用成本归一化，并在下一次调用不具信息量时停止或弃权。控制器在接入干净预言机之前冻结其决策和成本账本；当依赖性偏移警报触发时，禁用通道偏好并回退到精确停止机制。受控审计给出了该机制的适用边界：在35%对称损坏下，多数投票-5将平衡准确率从0.6578提升至0.7739；而在65%损坏下则损失0.1226个百分点。在固定预算匹配比较中，广度、冗余和自适应分配策略分别取得0.6048、0.6375和0.6538的平衡准确率，每项平均调用3.4216次，RLVR分数为0.64。

    arXiv:2609.36958v1 Announce Type: cross  Abstract: Repeated verifier calls are useful only when they contribute conditional information. We introduce VStress, an auditable replay contract, and VStress-CA, a correlation-aware allocation policy that estimates the conditional marginal information of an unqueried verifier on a sealed calibration split, discounts uncertainty, normalizes by call cost, and stops or abstains when the next call is not informative. The controller freezes its decision and cost ledger before joining the clean oracle; a dependence-shift alarm disables channel preference and falls back to exact-stop. The controlled audit gives the mechanism boundary: at 35% symmetric corruption, majority-5 improves balanced accuracy from 0.6578 to 0.7739, whereas at 65% it loses 0.1226 points. In the matched fixed-budget comparison, breadth, redundancy, and adaptive allocation obtain balanced accuracies 0.6048, 0.6375, and 0.6538, with 3.4216 calls per item and an RLVR score of 0.64
    
[^292]: 审计优先的VAPO：不完美验证下的风险认证选择性更新

    Audit-First VAPO: Risk-Certified Selective Updates under Imperfect Verification

    [https://arxiv.org/abs/2609.33662](https://arxiv.org/abs/2609.33662)

    该论文提出Audit-First VAPO框架，通过将更新方向的离散准入与幅值的连续控制相分离，在有限验证预算下利用“接受-申诉-弃权”观察策略和有限样本统计界，实现对不完美验证器下有害更新风险、覆盖率与验证器调用率的可认证保障。

    

    不完美的验证器即使在裁剪和正则化限制了其幅值的情况下，仍可能分配出有害的更新方向。我们提出了Audit-First VAPO，它将离散的方向准入与连续的幅值控制分离开来。一种仅用于观察的“接受-申诉-弃权”策略使用有限的二次验证预算；其动作轨迹在加入干净标签之前被冻结。随后，同时的有限样本界在一个预先声明的策略族上对选定的有害风险、覆盖率以及验证器调用率进行认证。条件Hoeffding-Azuma界解释了由共享预算所引起的依赖性，而rollout或验证器的变更会启动新的认证阶段。在准入之后，一个有界的trust-clip-KL执行器来控制幅值大小。我们在两个模型和两个推理基准上对该方法进行评估，对比了静态RLVR、匹配随机选择、置信度阈值、噪声校正以及验证器增强等基线方法。在Qwen3.5-0.8B和GSM8K上，在目标……

    arXiv:2609.33662v2 Announce Type: replace  Abstract: Imperfect verifiers can assign a harmful update direction even when clipping and regularization bound its magnitude. We introduce Audit-First VAPO, which separates discrete directional admission from continuous magnitude control. An observation-only accept-appeal-abstain policy uses a finite secondary-verification budget; its action trace is frozen before clean labels are joined. Simultaneous finite-sample bounds then certify selected harmful risk, coverage, and verifier-call rate over a predeclared policy family. Conditional Hoeffding-Azuma bounds account for the dependence induced by shared budgets, and rollout or verifier changes initiate a new certification stage. After admission, a bounded trust-clip-KL actuator controls magnitude. We evaluate two models on two reasoning benchmarks against static RLVR, matched-random selection, confidence thresholding, noise correction, and verifier augmentation. On Qwen3.5-0.8B and GSM8K at tar
    
[^293]: MoSAR：用于学习自适应且可近似注意力几何的语义注意力机制混合方法

    MoSAR: Mixture of Semantic Attention Regimes for Learning Adaptive and Approximable Attention Geometries

    [https://arxiv.org/abs/2609.31261](https://arxiv.org/abs/2609.31261)

    MoSAR将注意力近似视为几何学习问题，通过输入条件化路由器在短程、中程和全局注意力机制间学习自适应混合，以连续的距离相关注意力场取代固定稀疏模式，突破长上下文建模中稠密自注意力的二次复杂度瓶颈。

    

    稠密自注意力的二次方复杂度仍然是长上下文语言建模的核心瓶颈。许多高效的替代方法通过预先决定注意力应在哪里稀疏或局部化来应对这一开销。我们认为，注意力近似应当转而被视为一个几何问题，相关的交互几何应从数据中学习：自然语言的依赖关系依赖于输入且难以预先规定，因此模型应当学习位置相关性可以在哪里衰减，以及更广泛的交互必须在何处得以保留。我们提出了语义注意力机制混合模型MoSAR，它在查询-键交互上学习这种自适应的、受控衰减的几何结构。应用于位置编码之后的输入条件化查询与键路由器，在短程、中程和全局机制之间选择混合，从而诱导出连续的距离相关注意力场，而非固定的稀疏模式。

    arXiv:2609.31261v1 Announce Type: cross  Abstract: The quadratic complexity of dense self-attention remains a central bottleneck for long-context language modeling. Many efficient alternatives address this cost by deciding in advance where attention should be sparse or local. We argue that attention approximation should instead be approached as a geometric problem, with the relevant interaction geometry learned from data: natural-language dependencies are input-dependent and difficult to prescribe in advance, so the model should learn where positional relevance can decay and where broader interactions must be preserved. We introduce Mixture of Semantic Attention Regimes (MoSAR), which learns such an adaptive, controlled-decay geometry over query--key interactions. Input-conditioned query and key routers, applied after positional encoding, select mixtures over short, medium, and global regimes, inducing a continuous distance-dependent attention field rather than a fixed sparsity pattern
    
[^294]: 面向长文档问答的视觉语言模型流水线实证研究

    An Empirical Study of VLM Pipelines for Long-Document QA

    [https://arxiv.org/abs/2609.29933](https://arxiv.org/abs/2609.29933)

    该研究在两个长文档问答基准上系统评估了VLM的部署选择，发现六工具智能体流水线只有在回答模型足够大时才能超越静态页面输入，且其优势随基准和阅读器的不同而变化。

    

    视觉语言模型（VLM）越来越多地被用于长文档处理，其输入将文本与图表、表格、插图和复杂版式结合在一起。部署这类模型意味着需要做出多项选择：如何将文档提供给模型、当仅发送部分页面时应使用哪种检索器，以及让模型以智能体方式运行还是作为静态流水线运行。我们在两个长文档问答基准上，使用前沿API模型和开源权重VLM研究了这些选择。首先，在MMLongBench-Doc上，我们提出的包含页面、表格、插图和搜索调用的六工具智能体只有在回答用VLM足够大时才能体现价值：使用Qwen3.5-4B和9B时它落后于静态页面输入，使用Qwen3.5-27B时持平，而使用Sonnet 4.5时则领先。在LongDocURL上，它在所有阅读器下均与静态输入持平或更优。它相对最强静态流水线的优势在MMLongBench-Doc上以前沿阅读器最为明显，而在LongDocURL上则缩小至噪声范围内。其次，检索……（摘要原文在此处截断）

    arXiv:2609.29933v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) are increasingly used for long-document processing, where the inputs combine text with charts, tables, figures, and complex layouts. Deploying them means choosing how to feed the document to the model, which retriever to use when only a subset of pages is sent, and whether to run the model agentically or as a static pipeline. We study these choices on two long-document QA benchmarks with both frontier API and open-weight VLMs. First, on MMLongBench-Doc our six-tool agent with page, table, figure, and search calls pays off only once the answering VLM is large enough: with Qwen3.5-4B and 9B it trails static page input, with Qwen3.5-27B it draws level, and with Sonnet 4.5 it leads. On LongDocURL it is level with or ahead of static input at every reader. Its lead over the strongest static pipeline is clearest with the frontier reader on MMLongBench-Doc and narrows to within noise on LongDocURL. Second, retriev
    
[^295]: Ruby-ASR：面向正字与词汇读音联合识别的证据保留式监督

    Ruby-ASR: Evidence-Preserving Supervision for Joint Orthographic and Lexical-Reading Recognition

    [https://arxiv.org/abs/2609.27289](https://arxiv.org/abs/2609.27289)

    Ruby-ASR将日语ASR的监督目标细化为书写片段与其语音实现读音局部绑定的ruby序列（辅以莫拉级CTC单调读音监督），使模型能够同时输出正字形式与词汇读音并确定性恢复两种视图，解决了同形异读在传统正字监督中丢失、事后G2P无法可靠还原的问题。

    

    传统的日语自动语音识别（ASR）以正字法转录文本作为监督，然而同一书写形式可能在语音中对应不同的词汇读音。由于这类语音被赋予完全相同的目标，其读音差异在监督接口中缺失，并且事后仅基于文本的字素到音素转换也无法可靠地恢复这一差异。我们提出Ruby-ASR，它将传统目标细化为一种片段绑定的“正字—词汇读音”序列。不同于分离的整句正字输出与音系输出，这种ruby表示将每个书写片段与其在语音中实现的读音进行局部绑定，并允许对两种视图进行确定性恢复。我们使用Qwen3-ASR骨干网络，在字幕风格和逐字风格两种转录约定下实例化该目标，并以莫拉级CTC目标提供辅助的单调读音监督。实验结果在五个（数据集上）……

    arXiv:2609.27289v1 Announce Type: cross  Abstract: Conventional Japanese automatic speech recognition (ASR) is supervised by an orthographic transcript, although the same written form can correspond to different lexical readings realized in speech. Such utterances receive an identical target, so their reading distinction is absent from the supervision interface and cannot be recovered reliably by post-hoc text-only grapheme-to-phoneme conversion. We present Ruby-ASR, which refines the conventional target into a span-bound orthographic--lexical-reading sequence. Unlike separate full-sentence orthographic and phonological outputs, the ruby representation locally binds each written span to its realized reading and permits deterministic recovery of both views. We instantiate the target under subtitle-style and verbatim-style transcription conventions using a Qwen3-ASR backbone; a mora-level CTC objective provides auxiliary monotonic reading supervision. The experimental results across five
    
[^296]: Morpho-VITS：基于形态学建模的变分推断用于声调班图语言的端到端语音合成

    Morpho-VITS: Variational Inference with Morphological Modeling for End-to-End Speech Synthesis of a Tonal Bantu Language

    [https://arxiv.org/abs/2609.24310](https://arxiv.org/abs/2609.24310)

    该论文提出Morpho-VITS模型，通过将VITS架构中的标准音素编码器替换为词素序列编码器和音素-词素注意力网络，利用显式形态学建模来解决班图声调语言（如卢旺达语）文本转语音中声调难以预测的问题。

    

    面向班图声调语言的文本转语音模型面临着声调系统的挑战，该声调系统既根植于词汇层面（即词、词干和词缀的清单），也根植于语法层面（即形态句法）。更复杂的是，这些语言的标准书写系统通常省略声调标记和音节时长信息，读者必须根据上下文来消歧。受班图语言声调系统的语言学描述启发，我们提出了一种端到端的文本转语音模型，该模型通过形态句法先验来增强文本编码机制。我们将VITS架构中的标准音素编码器替换为词素序列编码器和音素到词素的注意力网络。我们认为，通过这种显式的形态学建模，可以捕获生成正确声调所需的信息。在卢旺达语（一种声调丰富且形态复杂的班图语言）上进行的实验……

    arXiv:2609.24310v1 Announce Type: cross  Abstract: Text-to-speech models for Bantu tonal languages are challenged by a tonal system that is rooted in both the lexis (i.e., the inventory of words, stems, and affixes) and the grammar (i.e., morpho-syntax). To complicate matters, the standard writing systems of these languages often omit tone markings and syllable duration information, which must be disambiguated by the reader based on context. Motivated by linguistic descriptions of Bantu language tone systems, we propose an end-to-end text-to-speech model that augments the text encoding mechanism with a morpho-syntactic prior. We replace the standard phoneme encoder in the VITS architecture with a morpheme sequence encoder and a phoneme-to-morpheme attention network. We posit that, by using this explicit morphological modeling, we can capture the information required to produce the correct tone. Experiments conducted on the Kinyarwanda language, a tonal and morphologically complex Bantu
    
[^297]: STEVE：通过错误驱动精炼与正则化验证稳定基于文本梯度的提示优化

    STEVE: Stabilizing Textual Gradient-Based Prompt Optimization via Error-Driven Refinement and Regularized Verification

    [https://arxiv.org/abs/2609.23716](https://arxiv.org/abs/2609.23716)

    提出STEVE稳定化框架，通过仅从错误样本生成梯度的“错误驱动精炼”和基于保留集防止性能回退的“正则化验证”两种耦合机制，有效稳定文本梯度提示优化过程，减少性能退化并生成更鲁棒的提示。

    

    文本梯度方法通过自然语言反馈实现提示优化的自动化，但其迭代更新可能不稳定。我们识别出这种不稳定性的两个来源：由已经正确的样本产生的噪声梯度，以及对困难样本的过度特化（这会降低在较简单输入上的性能）。我们提出了STEVE，一个包含两个耦合机制的稳定化框架。错误驱动精炼仅从被错误处理的样本生成梯度，将更新集中在有信息量的失败案例上。正则化验证将每次更新视为临时性的，只有当在困难样本上的改进不会对保留集造成不可接受的性能回退时才接受该更新。在十个推理基准、三个评估器/优化器模型以及成熟的提示优化基线上，STEVE减少了性能退化并产生了更鲁棒的提示。此外，使用gpt-5.4-mini/gpt-5.4在符号推理、GSM8K-Pla……（摘要在此处被截断）

    arXiv:2609.23716v1 Announce Type: new  Abstract: Textual-gradient methods automate prompt optimization through natural-language feedback, but their iterative updates can be unstable. We identify two sources of this instability: noisy gradients produced from already-correct examples and over-specialization to hard cases that degrades performance on simpler inputs. We introduce STEVE, a stabilization framework with two coupled mechanisms. Error-Driven Refinement generates gradients only from incorrectly handled examples, concentrating updates on informative failures. Regularized Verification treats every update as provisional and accepts it only when improvement on hard cases does not cause unacceptable regression on a preservation set. Across ten reasoning benchmarks, three evaluator/optimizer models, and established prompt-optimization baselines, STEVE reduces degradation and produces more robust prompts. Additional evaluations with gpt-5.4-mini/gpt-5.4 on symbolic reasoning, GSM8K-Pla
    
[^298]: 趁警告还来得及：基于语音的电话诈骗增量检测

    Before the Warning Comes Too Late: Incremental Phone-Scam Detection from Speech

    [https://arxiv.org/abs/2609.20223](https://arxiv.org/abs/2609.20223)

    提出了StreamFraudNet，一种基于冻结自监督语音编码器、循环时间建模和窗口分数聚合的流式电话诈骗检测模型，能够在通话过程中每2秒增量更新诈骗风险评分，在英语基准上达到0.9953的ROC-AUC。

    

    我们研究了从原始电话音频中进行弱监督的电信诈骗增量检测任务，其中训练数据仅提供对话级别的标签，且预测必须在通话结束前实时更新。我们提出了StreamFraudNet，该模型通过重叠的有界上下文窗口处理输入音频，采用冻结的自监督语音编码器、循环时间建模以及可学习的潜在窗口分数聚合机制。在一个受控的英语基准测试中，StreamFraudNet达到了0.9953的ROC-AUC，显著优于声学基线和平均池化基线，同时与强大的全局时间模型保持竞争力。该模型在接收10秒音频后即可产生首个预测，此后每2秒更新一次，并在所评估的服务器硬件上以快于实时的速度运行。消融实验表明，循环时间上下文是性能提升的最主要贡献因素。这些结果表明，诈骗风险可以在通话过程中被增量地评分。

    arXiv:2609.20223v1 Announce Type: new  Abstract: We study weakly supervised incremental telecom fraud detection from raw telephone audio, where training provides only conversation-level labels and predictions must be updated before a call ends. We introduce StreamFraudNet, which processes incoming audio through overlapping bounded-context windows using a frozen self-supervised speech encoder, recurrent temporal modeling, and learned aggregation of latent window scores. On a controlled English benchmark, StreamFraudNet achieves a ROC--AUC of \(0.9953\), significantly outperforming acoustic and mean-pooling baselines while remaining competitive with strong global temporal models. The model produces its first prediction after 10 seconds of audio, updates every 2 seconds, and operates faster than real time on the evaluated server hardware. Ablations identify recurrent temporal context as the principal contributor to performance. These results demonstrate that fraud risk can be scored incre
    
[^299]: Mind2Dialogue：通过模拟用户心理状态来训练具有人类感知能力的语言模型

    Mind2Dialogue: Training Human-Aware Language Models by Simulating User Mental States

    [https://arxiv.org/abs/2609.15972](https://arxiv.org/abs/2609.15972)

    提出Mind2Dialogue框架，通过心理学引导的模拟器模拟用户心理状态并将其转化为特权监督信号，以训练能够理解用户潜在信念和目标的人类感知型语言模型。

    

    随着语言模型能力的不断增强，在学习、推理和决策制定方面的长期协作需要模型对其服务对象有更深入的理解。然而，训练这类具有人类感知能力的语言模型面临着根本性的监督缺口，因为当前用于大语言模型助手训练的数据集几乎不包含明确基于用户未言明的信念和目标的、信息充分的回应。由于用户的潜在状态无法被直接观察，扩展此类监督天然受到限制。因此，我们提出了Mind2Dialogue框架，通过模拟用户的心理状态并将其转化为特权监督信号用于人类感知训练，从而缓解这一缺口。具体而言，我们首先提出了一个心理学引导的模拟器，它在保留个人特征的同时，通过交互更新心理状态，以生成连贯的对话。其核心思想是强制维护一个共享的、不断演化的心理状态来驱动用户行为。

    arXiv:2609.15972v1 Announce Type: new  Abstract: As language models become more capable, long-term collaboration in learning, reasoning, and decision-making calls for a deeper understanding of the people they serve. Yet training such human-aware language models faces a fundamental supervision gap because current datasets for LLM assistant training contain few if any well-informed responses explicitly grounded in users' unspoken beliefs and goals. Scaling such supervision is inherently constrained, as users' underlying states are not directly observable. We thus propose the Mind2Dialogue framework to mitigate this gap by simulating users' mental states and turning them into privileged supervision for human-aware training. Specifically, we first propose a psychology-guided simulator that preserves personal characteristics while updating mental states through interaction to generate coherent conversations. The key idea is to enforce a shared evolving mental state that drives user behavior
    
[^300]: CiteGuard-RAG：一个以验证为中心的、面向有证据支撑问答的AI系统

    CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering

    [https://arxiv.org/abs/2609.15830](https://arxiv.org/abs/2609.15830)

    CiteGuard-RAG通过在运行时融合混合语义-词汇检索、引用约束生成、句子级依据验证与单次重新生成机制，实现了高准确率、引用有效且无幻觉的有据问答，在受控评估中达到98.3%的有据答案准确率和引用有效性。

    

    检索增强生成（RAG）可以改善对复杂信息的访问；然而，仅仅检索到证据并不能保证答案有据可依、引用有效，或能够适当地拒绝回答。本文介绍了CiteGuard-RAG，一个以验证为中心的、面向有证据支撑问答的AI系统。该系统集成了混合语义-词汇检索、引用约束生成、句子级依据验证和单次重新生成。验证在运行时用于判断候选答案在最终交付前应被接受、拒绝还是重新生成。CiteGuard-RAG在一个受控住房法数据集、PrivacyQA和CUAD的共400个问题上进行了评估。在受控评估中，它实现了99.1%的检索准确率、98.3%的有据答案准确率和98.3%的引用有效性，且未检测到验证可发现的幻觉。消融实验结果表明，移除相关组件后有据答案准确率急剧下降（原文此处内容截断）。

    arXiv:2609.15830v1 Announce Type: cross  Abstract: Retrieval-augmented generation (RAG) can improve access to complex information; however, retrieving evidence alone does not ensure that answers are grounded, citation-valid, or appropriately refused. This paper introduces CiteGuard-RAG, a validation-centered AI system for evidence-grounded question answering. The system integrates hybrid semantic-lexical retrieval, citation-constrained generation, sentence-level grounding validation, and single-pass regeneration. Validation is used at runtime to determine whether a candidate answer should be accepted, refused, or regenerated before final delivery.   CiteGuard-RAG is evaluated on 400 questions across a controlled housing-law dataset, PrivacyQA, and CUAD. In the controlled evaluation, it achieves 99.1% retrieval accuracy, 98.3% grounded-answer accuracy, and 98.3% citation validity, with no validation-detected hallucinations. Ablation results show that grounded-answer accuracy drops sharp
    
[^301]: 什么算作错误？《古兰经》背诵转录文本中背诵事件的标注

    What Counts as a Mistake? Annotating Recitation Events in Quran Memorization Transcripts

    [https://arxiv.org/abs/2609.12085](https://arxiv.org/abs/2609.12085)

    本文构建了首个针对《古兰经》背诵转录文本错误事件的人工标注数据集（100个案例、348个评分单元、162个定位事件）并配套可执行评估器，为基于ASR的《古兰经》背诵自动校对建立了标签感知与错误定位的评估基准。

    

    基于自动语音识别（ASR）转录文本检查《古兰经》背诵，需要将未解决的错误与重复、自我修正、开头惯用语以及可接受的拼写差异区分开来。我们报告了对100个实际录音案例完成的人工标注：包含348个评分单元和162个定位事件，涵盖十种组合标签。一个可执行的评估器同时对标签和词语位置进行评分。简单的文本差异比较可达到标签感知F1 0.525和定位F1 0.826；经过适配的生产级清洗/对齐组件分别达到0.518和0.786，两者的精确跨度F1均为0.505。修正适配器的词语坐标后可恢复全部五个已标注的重复事件，这说明在解读基线失败原因之前必须先检查标注接口。在一项初步试验中，跨三个编码智能体和八个模型的八次单次20分钟运行，标签感知F1的范围为0.143至0.892：其中七次远高于所有基线，而一次则低于朴素差异比较的结果（摘要在此处截断）。

    arXiv:2609.12085v1 Announce Type: new  Abstract: Checking Quran recitation from an ASR transcript requires distinguishing unresolved mistakes from repetitions, repairs, opening formulas and accepted spelling differences. We report a completed human annotation of 100 production recording cases: 348 scored units and 162 localized events across ten combined labels. An executable evaluator scores labels and word positions together. A plain diff reaches label-aware F1 0.525 and localization F1 0.826; adapted production cleaner/alignment components reach 0.518 and 0.786, with exact-span F1 0.505 for both. Correcting the adapter's word coordinates recovers all five annotated repetition events, showing why annotation interfaces must be checked before interpreting baseline failures. In a preliminary pilot, eight single 20-minute runs across three coding agents and eight models span label-aware F1 0.143 to 0.892: seven land far above every baseline, and one collapses below the naive diff from a 
    
[^302]: DianShi-RxnDB：通过全自动提取构建的大规模、上下文丰富的有机反应数据库

    DianShi-RxnDB: a large-scale, context-rich organic reaction database built through fully automated extraction

    [https://arxiv.org/abs/2609.06703](https://arxiv.org/abs/2609.06703)

    该研究通过全自动提取流水线从158万份专利文献中构建了包含2400万个反应实例的大规模有机反应数据库DianShi-RxnDB，在保留完整实验上下文（如条件、用量和操作步骤）的同时实现了与可复用化学反应模板的关联。

    

    专利文献记录了数十年的合成化学，但实验细节分散在段落、实施例和图像中，限制了大规模分析。我们提出了DianShi-RxnDB，这是一个大规模、上下文丰富的有机反应数据库，构建自主要发表于1976年至2025年间的158万份美国和欧洲专利文献。其全自动提取流水线结合了跨专利文本和图像的继承程序与化合物结构的恢复，以及基于原子映射引导的参与物选择。该数据库包含2400万个反应实例，其中1480万个通过了自动化化学一致性检查。每个实例将参与物角色、数量、反应条件和有序操作步骤与专利段落相关联；通过与标准化反应组和转化模板的链接，将单个实验与可复用的化学知识联系起来，同时保留了各自独特的条件。

    arXiv:2609.06703v2 Announce Type: replace  Abstract: Patent literature records decades of synthetic chemistry, but experimental detail is dispersed across paragraphs, examples and images, limiting analysis at scale. Here we present DianShi-RxnDB, a large-scale, context-rich organic reaction database built from 1.58 million US and European patent documents published primarily between 1976 and 2025. Its fully automated extraction pipeline couples recovery of inherited procedures and compound structures across patent text and images with atom-mapping-guided selection of contributing participants. The database contains 24 million reaction instances, including 14.8 million that pass automated chemical consistency checks. Each instance links participant roles, quantities, conditions and ordered operations to patent passages; links to normalized reaction groups and transformation templates connect individual experiments to reusable chemistry while preserving distinct conditions. In an indepen
    
[^303]: 可移除与不可约简：面向多语言分词税的词元成本账本

    Removable and Irreducible: A Token-Cost Ledger for the Multilingual Tokenization Tax

    [https://arxiv.org/abs/2609.00378](https://arxiv.org/abs/2609.00378)

    该论文提出词元成本账本框架，将多语言分词税分解为可移除的编码冗余与不可约简的成本项，并证明仅用约千句语料训练的文字匹配编码即可移除印度系文字相比英文高达 8.9 倍词元成本差距中位数 64% 的部分。

    

    大型语言模型在非英文文本上需要支付一份有据可查的“税”：相同内容需消耗数倍之多的词元，且由于注意力机制对序列长度呈二次方复杂度，所需计算量更是大幅增加。我们探究这份税中有多少是可以被移除的。我们将词元层建模为信源编码问题——Transformer 的计算量随序列长度单调递增，其每原子下界为香农速率 H/log₂V（该对象在先前工作中已被应用于分词器）——并据此构建了一个词元成本账本，在固定平行内容的条件下，将每种语言的成本分解为四部分：可移除的编码冗余、残余的编码松弛、内在内容项，以及一个正交且不可约简的字素-音素项（该项支配的是多模态成本而非文本成本）。在涵盖八种语言的 FLORES-200 数据集上，生产级分词器处理印度系文字的词元成本最高可达英文的 8.9 倍；而一个仅用 1,012 个句子训练的、与文字匹配的编码即可移除该超额成本中位数 64% 的部分。

    arXiv:2609.00378v1 Announce Type: new  Abstract: Large language models pay a well-documented tax on non-English text: the same content costs several times more tokens, and because attention is quadratic in sequence length, far more compute. We ask how much of this tax is removable. Framing the token layer as source coding -- transformer compute is monotone in sequence length, whose per-atom floor is the Shannon rate $H/\log_2 V$, an object already applied to tokenizers in prior work -- we assemble a token-cost ledger that splits each language's cost, at fixed parallel content, into a removable coding redundancy, a residual coding slack, an intrinsic-content term, and an orthogonal, irreducible grapheme-to-phoneme term that governs the multimodal rather than the text cost. On FLORES-200 across eight languages, a production tokenizer costs up to $8.9\times$ more tokens for Indic scripts than for English; a script-matched code trained on $1,012$ sentences removes a median $64\%$ of that e
    
[^304]: CogEvol：迈向高效可靠的学习环境生成

    CogEvol: Towards Efficient and Reliable Learning Environment Generation

    [https://arxiv.org/abs/2608.30968](https://arxiv.org/abs/2608.30968)

    CogEvol是专为学习环境生成训练的模型系列，能将课程简报一次性转化为幻灯片或交互式HTML页面，通过真实生产失败数据驱动的SFT和修复奖励作弊后加固的GRPO强化学习保障可靠性，其27B模型以少26.9倍的参数量媲美旗舰编程模型，并已投入真实生产环境服务。

    

    我们提出了CogEvol，一个专门为学习环境生成任务训练的模型家族：将课程简报一次性转化为成品学习产物（结构化JSON幻灯片或自包含的交互式HTML页面）。在22万次生产请求中，CogEvol生成一张幻灯片的中位耗时为17秒，生成一个交互式页面为59秒，取代了耗时数分钟的多轮智能体框架流程。可靠性是被强制保障而非仅是期望：一条以生产环境为基础的数据管道将真实失败案例转化为53,687条经验证的SFT样本，同时一种规则与视觉语言模型（VLM）相结合的混合奖励驱动基于GRPO的强化学习——在我们发现并修复了一次奖励作弊（reward hacking）事件（该事件产生了视觉上令人信服但无法游玩的游戏）后，系统得到了进一步加固。CogEvol-27B在幻灯片质量上得分83.7，在包含500个案例的交互式HTML基准上得分63.7，而其参数量比旗舰级编程模型少26.9倍，并与OpenMAIC团队合作，为其线上生产流量提供服务。

    arXiv:2608.30968v1 Announce Type: cross  Abstract: We present CogEvol, a family of models trained specifically for Learning Environment Generation: turning a course brief into a finished learning artifact (structured-JSON slides or self-contained interactive HTML pages) in a single pass. Across 220k production requests, CogEvol completes a slide in a median of 17 seconds and an interactive page in 59, replacing minutes-long multi-turn agent scaffolding. Reliability is enforced rather than hoped for: a production-grounded data pipeline turns real failures into 53,687 verified SFT samples, and a hybrid rule-plus-VLM reward drives GRPO-based RL, hardened after we caught and fixed a reward-hacking episode that produced visually convincing but unplayable games. CogEvol-27B scores 83.7 on slide quality and 63.7 on a 500-case interactive-HTML benchmark with 26.9x fewer parameters than flagship coding models, and, in collaboration with the OpenMAIC team, serves their live production traffic. C
    
[^305]: 基于自监督语音表示的音素级与词级指标用于强制对齐评估

    Phoneme- and Word-Level Metrics Using Self-Supervised Speech Representations for Forced Alignment Evaluation

    [https://arxiv.org/abs/2608.28508](https://arxiv.org/abs/2608.28508)

    本文提出两个基于自监督语音表示的无参考强制对齐评估指标PCMI和WACS，无需人工标注时间戳即可在大规模多语言场景（85种语言）下有效评估对齐质量。

    

    强制对齐评估通常需要人工标注的时间戳，这限制了大规模和多语言分析。我们提出了两个基于自监督（SSL）语音表示的语料库级指标，用于无参考的强制对齐评估：音素-聚类互信息和词声学一致性得分。PCMI衡量对齐后的音素标签与从SSL语音表示中归纳出的聚类之间的一致性，而WACS利用词表示序列之间的动态时间规整相似度来衡量重复词实现的声学一致性。通过随机和系统性扰动实验，我们证明PCMI和WACS在对齐扰动下表现出一致的退化。我们进一步在来自FLEURS的85种语言上对多个对齐系统分析这些指标的表现，并在DoReCo中45种语言的人工标注对齐上验证它们，同时在两个音系复杂的语料上对指标进行评估。

    arXiv:2608.28508v1 Announce Type: new  Abstract: Forced alignment evaluation typically requires manually annotated timestamps, limiting large-scale and multilingual analysis. We introduce two corpus-level metrics based on self-supervised (SSL) speech representations for reference-free forced alignment evaluation: Phoneme-Cluster Mutual Information (PCMI) and Word Acoustic Consistency Score (WACS). PCMI measures agreement between aligned phoneme labels and clusters induced from SSL-speech representations, while WACS measures consistency of repeated word realizations using dynamic time warping similarity between word representation sequences. Using both random and systematic perturbations, we show that PCMI and WACS degrade consistently under alignment perturbations. We further analyze the metrics across multiple alignment systems on 85 languages from FLEURS, validate them against manually annotated alignments from 45 languages in DoReCo, and evaluate them on two phonologically complex l
    
[^306]: TOPAS：面向多智能体LLM服务的工作流感知前缀状态调度

    TOPAS: Workflow-Aware Prefix-State Scheduling for Multi-Agent LLM Serving

    [https://arxiv.org/abs/2608.25523](https://arxiv.org/abs/2608.25523)

    本文提出TOPAS调度器，通过联合优化前缀缓存保留和请求调度，在共享缓存预算下平衡前缀局部性与工作流进度，从而减少多智能体LLM服务的任务级完成时间。

    

    arXiv:2608.25523v1 公告类型：新 摘要：前缀缓存在多智能体大语言模型（LLM）服务中引入了一个基本权衡：为某个智能体保留较长的系统提示键值（KV）缓存可加速未来调用，但这会减少用于批处理并发请求的GPU内存。在多阶段工作流中，现有调度器往往优先考虑即时前缀局部性或整体工作流进度。然而，在共享KV缓存预算下，孤立优化任一目标都可能通过下游延迟或频繁的前缀替换延长任务级作业完成时间（JCT）。为了达到平衡，我们在此提出TOPAS，一种任务导向的前缀感知调度器，它联合决定在缓存中保留哪些智能体前缀以及调度哪些请求执行。TOPAS通过权衡每个任务最长剩余服务路径的预期减少量与下游前缀的近期收益，对候选决策后状态进行评分。

    arXiv:2608.25523v1 Announce Type: new  Abstract: Prefix caching introduces a fundamental tradeoff in multi-agent large language model (LLM) serving: retaining a long system-prompt key-value (KV) cache for an agent accelerates future calls, yet it reduces the GPU memory available for batching concurrent requests. In multi-stage workflows, existing schedulers tend to prioritize either immediate prefix locality or overall workflow progress. However, under a shared KV cache budget, optimizing either objective in isolation can prolong tasklevel job completion time (JCT) through downstream delays or frequent prefix replacement. To strike a balance, we here propose TOPAS, a Task-Oriented Prefix-Aware Scheduler that jointly decides which agent prefixes to keep in the cache and which requests to schedule for execution. TOPAS scores candidate post-decision states by trading off the expected reduction in each task's longest remaining service path against the near-term benefit of downstream prefix
    
[^307]: WARP：面向群体意见的Wasserstein对齐RAG

    WARP: Wasserstein-Aligned RAG for Population Opinions

    [https://arxiv.org/abs/2608.22859](https://arxiv.org/abs/2608.22859)

    WARP通过Wasserstein距离校准RAG检索结果，以恢复被标准检索忽视的少数意见，从而更准确地反映群体意见分布。

    

    arXiv:2608.22859v1 公告类型：交叉 摘要：RAG系统越来越多地被用于总结大型文档集合的内容。用户问“人们对X有何看法？”并得到一个读起来像共识的答案。但标准的top-k检索按查询相似度对文档排序，而不是按它们对群体的代表性，因此少数观点悄然消失。现有的修复方法不足。像MMR和DPP这样的多样性重排器分散检索文档，但没有目标分布可瞄准。基于KL或JS散度的校准方法确实瞄准一个，但将意见箱视为无序的：混淆强正面与强负面的代价不比相邻箱的失误多。我们引入WARP，一个后检索算法家族，将检索到的证据校准到群体的意见分布。WARP首先恢复可能被余弦排序埋没的代表不足的意见，然后使用Wasserstein-1距离选择情感与目标分布对齐的文档。

    arXiv:2608.22859v1 Announce Type: cross  Abstract: RAG systems are increasingly used to summarize what large collections of documents say. A user asks "What do people think about X?" and receives an answer that reads as consensus. But standard top-k retrieval ranks documents by query similarity, not by how faithfully they represent the population, so minority views quietly disappear. Existing fixes fall short. Diversity re-rankers like MMR and DPP spread retrieved documents apart, but with no target distribution to aim for. Calibration methods based on KL or JS divergence do target one, yet treat opinion bins as unordered: confusing strong positive with strong negative costs no more than an adjacent-bin miss.   We introduce WARP, a family of post-retrieval algorithms that calibrate retrieved evidence to the population's opinion distribution. WARP first recovers underrepresented opinions that cosine ranking may bury, then uses Wasserstein-1 distance to select documents whose sentiment-i
    
[^308]: CAPO：面向LLM智能体的约束感知提示词优化

    CAPO: Constraint-Aware Prompt Optimization for LLM Agents

    [https://arxiv.org/abs/2608.16068](https://arxiv.org/abs/2608.16068)

    CAPO提出了一种原始-对偶优化方法，通过自适应约束加权和池化重写，在无需领域监督数据的情况下优化系统提示词，同时满足操作约束并提升智能体任务性能。

    

    大型语言模型（LLMs）越来越多地被部署为依赖系统提示词来使用工具和完成任务的智能体。这种部署方式带来了独特的操作要求，包括恰当的工具使用、简洁的提示词和解决方案路径，以及遵守安全和格式政策。然而，对于许多从业者来说，收集特定领域的监督数据来对模型进行后训练以满足这些要求是不可行的。我们引入了CAPO（约束感知提示词优化），这是一种原始-对偶方法，结合了基于池的重写和自适应约束加权，在明确的操作约束下优化系统提示词。在智能体基准测试中，CAPO更可靠地达到经验上可行的操作点，同时提升任务性能。CAPO还能推广到智能体设置之外，在具有输出格式和安全/隐私约束的助手式评估中取得了强劲结果。我们进一步...

    arXiv:2608.16068v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly deployed as agents that rely on system prompts to use tools and complete tasks. Such deployments impose distinct operational requirements, including appropriate tool use, concise prompts and solution paths, and compliance with safety and formatting policies. For many practitioners, however, assembling domain-specific supervised data to post-train models to meet these requirements is infeasible. We introduce CAPO (Constraint-Aware Prompt Optimization), a primal-dual method that combines pool-based rewrites with adaptive constraint weighting to optimize system prompts under explicit operational constraints. Across agentic benchmarks, CAPO more reliably reaches empirically feasible operating points while improving task performance. CAPO also generalizes beyond agentic settings, achieving strong results on assistant-style evaluations with output-format and safety/privacy constraints. We further
    
[^309]: $R^3$-Bench：大型语言模型在共享预算下的资源理性推理中表现挣扎

    $R^3$-Bench: LLMs Struggle with Resource-Rational Reasoning under Shared Budgets

    [https://arxiv.org/abs/2608.16033](https://arxiv.org/abs/2608.16033)

    本文提出了$R^3$-Bench基准，揭示大型语言模型在共享预算下的资源理性推理能力不足，且通过经验预言机显示模型表现远低于其单问题能力上限。

    

    arXiv:2608.16033v1 公告类型：新 摘要：在认知科学中，资源理性探讨的是智能体应如何分配有限的计算资源以最大化预期价值。大多数推理和智能体基准测试使用独立的每任务预算；现有的共享预算研究并未针对同一模型在单问题上的已展示能力来校准套件性能。我们引入了$R^3$-Bench，该基准在数学、竞争性编程和抽象推理中，于无工具和智能体设置下评估共享预算下的六问题套件。匹配的单问题响应曲线定义了一个基于观测成功率的离线经验预言机。在六个模型的72个主表格单元中，预言机均值在所有单元中均匹配或超过竞赛均值，并在71个单元中严格更高。在适度的无工具压力下，均等分配重放对于六个模型中的四个也超过了竞赛表现。轨迹诊断揭示了有限的策略更新和依赖压力的失败模式。

    arXiv:2608.16033v1 Announce Type: new  Abstract: In cognitive science, resource rationality asks how an agent should allocate limited computation to maximize expected value. Most reasoning and agent benchmarks use independent per-task budgets; existing shared-budget studies do not calibrate suite performance against the same model's demonstrated single-problem competence. We introduce $R^3$-Bench, which evaluates six-problem suites under shared budgets across mathematics, competitive programming, and abstract reasoning in tool-free and agentic settings. Matched single-problem response curves define an offline empirical oracle over observed successes. Across 72 main-table cells for six models, the oracle mean matches or exceeds the contest mean in all cells and is strictly higher in 71. Under moderate tool-free pressure, equal-allocation replay also exceeds contest performance for four of six models. Trajectory diagnostics reveal limited strategy updating and pressure-dependent failure 
    
[^310]: 训练留痕：用于语言模型血统验证的中心化残差签名

    Training Leaves Traces: Centered Residual Signatures for Language Model Lineage Verification

    [https://arxiv.org/abs/2608.14929](https://arxiv.org/abs/2608.14929)

    本文提出一种基于中心化残差签名的无数据白盒方法，通过移除身份对齐组件并比较残差块特有结构，实现语言模型血统的可靠验证，在多种后代类型中达到完美区分性能，且对功能保持清洗具有鲁棒性。

    

    arXiv:2608.14929v1 公告类型：新 摘要：开放权重语言模型经常被微调、量化、剪枝和合并，但其来源往往没有文档记录。我们研究无数据白盒血统验证：仅凭权重能否揭示两个兼容模型检查点是否共享祖先？残差训练会在分支产物中产生共享的身份对齐组件，因此仅凭该结构无法确立血统。我们移除这一组件，并比较跨残差块的检查点特有结构，生成一个针对独立检查点校准的对称血统分数。在残差MLP和GPT-2基准测试上，该分数能将微调、LoRA合并、剪枝和量化后代与独立及蒸馏模型区分开来（AUROC=1.0），从而区分权重血统与行为相似性。在功能保持的检查点清洗实验中，权重空间基线失去裕度或失败；我们的分数保持不变，且运行速度比最接近的稳健基线快76倍。

    arXiv:2608.14929v1 Announce Type: new  Abstract: Open-weight language models are fine-tuned, quantized, pruned, and merged, yet their provenance is often undocumented. We study data-free white-box lineage verification: can weights alone reveal whether two compatible model checkpoints share ancestry?   Residual training produces a shared identity-aligned component in branch products, so this structure alone cannot establish ancestry. We remove it and compare checkpoint-specific structure across residual blocks, yielding a symmetric lineage score calibrated against independent checkpoints. On residual-MLP and GPT-2 benchmarks, the score separates fine-tuned, LoRA-merged, pruned, and quantized descendants from independent and distilled models (AUROC=1.0), distinguishing weight ancestry from behavioral similarity. Under function-preserving checkpoint laundering experiments, weight-space baselines lose margin or fail; our score remains unchanged and runs 76x faster than the nearest robust b
    
[^311]: 超越英语的GRPO：非英语和多语言环境下的GRPO大规模研究

    GRPO Beyond English: A Large-Scale Study of GRPO in Non-English and Multilingual Settings

    [https://arxiv.org/abs/2608.13698](https://arxiv.org/abs/2608.13698)

    该研究通过大规模实验证明，非英语和多语言环境下的GRPO训练不仅与英语训练性能差距小，还能实现强跨语言迁移，但效果因模型和语言而异，并可能带来某些语言的性能退化。

    

    摘要：arXiv:2608.13698v1 公告类型：新 摘要：基于可验证奖励的强化学习（RLVR），通常通过组相对策略优化（GRPO）进行优化，已成为提升预训练语言模型推理能力的核心方法，但现有研究仍严重以英语为中心。我们对多语言和非英语GRPO进行了大规模实证研究，涵盖了广泛的基座模型、训练语言和不同的推理语言奖励。我们发现，使用母语进行推理训练与英语推理训练相比，性能差距通常很小。我们进一步观察到强大的跨语言迁移效应：用一种语言训练往往能提升其他多种语言的性能。然而，具体趋势高度依赖于模型和语言。在某些情况下，特定语言的训练会对其他语言的领域外能力造成严重退化。我们的分析表明，超越英语的RLVR可以提供广泛的跨语言能力。

    arXiv:2608.13698v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR), often optimized with Group Relative Policy Optimization (GRPO), has become a central recipe for improving the reasoning capabilities of pretrained language models but current studies remain heavily English-centric. We conduct a large-scale empirical study of multilingual and non-English GRPO across a wide range of base models, training languages, and different reasoning language rewards. We find that training to reason in the native language often leaves only a small gap to training for English reasoning. We further observe strong crosslingual transfer: training in one language often improves performance in many others. However, specific trends are highly model- and language-dependent. In some cases, training in a particular language induces severe regressions on out-of-domain capabilities in other languages. Our analysis shows that RLVR beyond English can provide broad crosslingual 
    
[^312]: 语义莱尼亚：大型语言模型语义空间中稳态孤子的涌现

    Semantic Lenia: Emergence of Homeostatic Solitons within the Semantic Space of Large Language Models

    [https://arxiv.org/abs/2608.11657](https://arxiv.org/abs/2608.11657)

    本文提出语义莱尼亚框架，将LLM推理转化为动态系统，通过稳态反馈平衡实现自主语义孤子的涌现，在混沌边缘维持生成轨迹，建立了机器认知的物理缩放定律。

    

    arXiv:2608.11657v1 公告类型：交叉 摘要：我们引入了语义莱尼亚（Semantic Lenia），这是一种人工生命框架，将大型语言模型（LLM）的推理从静态优化问题转变为宏观逻辑空间中的连续动态系统。通过建立非线性稳态反馈回路，动态平衡语义吸引与句法排斥，我们展示了“自主语义孤子”的涌现——这些宏观耗散结构避免了重复性结晶。我们详尽的参数扫描绘制了一个关键的“宜居脊线”，在该脊线上施加的引导力与模型固有的句法惯性完美平衡。该方法成功地将生成轨迹维持在混沌边缘，触发深刻的溯因跳跃而不导致结构崩溃，并为机器认知建立了物理缩放定律。

    arXiv:2608.11657v1 Announce Type: cross  Abstract: We introduce Semantic Lenia, an artificial life framework that transforms Large Language Model (LLM) inference from a static optimization problem into a continuous dynamical system within the macroscopic logit space. By establishing a non-linear homeostatic feedback loop to dynamically balance semantic attraction and syntactic repulsion, we demonstrate the emergence of "Autonomous Semantic Solitons" -- macroscopic dissipative structures that avoid repetitive crystallization. Our exhaustive parameter sweeps map a critical "Habitable Ridge" where applied steering forces perfectly balance the model's intrinsic syntactic inertia. This approach successfully maintains generative trajectories at the edge of chaos, triggering profound abductive leaps without structural collapse and establishing a physical scaling law for machine cognition.
    
[^313]: 跨异构编码代理的代理技能证据校准运行时重构

    Evidence-Calibrated Runtime Reconstruction for Agent Skills Across Heterogeneous Coding Agents

    [https://arxiv.org/abs/2608.08793](https://arxiv.org/abs/2608.08793)

    该论文提出 Skill Runtime Intelligence 这一被动运行时智能系统，能够跨异构编码代理重构代理技能的生命周期阶段，并以四级证据校准区分不可变事件、确定性关系、推断诊断与受控结果，从而解决技能“被发现未激活”“激活缺指令”“成功未验证”等难以从传统追踪记录中诊断的故障边界问题。

    

    代理技能为使用工具的语言模型代理打包可复用的指令和资产。渐进式加载产生的故障边界难以用以会话、模型或工具为中心的追踪记录来表征：一个技能可能被发现却未被激活，可能被激活却缺少指令，或者看似成功却缺乏经过独立验证的结果。我们提出 Skill Runtime Intelligence，这是一个被动的运行时智能系统，能够在异构的运行环境中重构受支持的技能生命周期阶段，同时将不受支持的阶段保留为未知。其 Run Panorama（运行全景）通过四个证据等级区分不可变事件、确定性关系、推断诊断和受控结果；可选的追踪导入和 OTLP/HTTP 导出可支持现有的可观测性部署。在六个冻结的仓库配置、三个编码代理以及七种干净或故障注入条件下，全部126次执行均保留源工作树，且每次相关……（摘要原文在此处截断）

    arXiv:2608.08793v2 Announce Type: replace  Abstract: Agent Skills package reusable instructions and assets for tool-using language-model agents. Progressive loading creates failure boundaries poorly represented by session-, model-, or tool-centric traces: a Skill can be discovered but not activated, activated without instructions, or appear successful without an independently verified outcome. We present Skill Runtime Intelligence, a passive runtime-intelligence system that reconstructs supported Skill-lifecycle stages across heterogeneous harnesses while preserving unsupported stages as unknown. Its Run Panorama separates immutable events, deterministic relations, inferred diagnoses, and controlled outcomes with four evidence grades; optional trace import and OTLP/HTTP export support existing observability deployments.   Across six frozen repository profiles, three coding agents, and seven clean or fault-injected conditions, all 126 executions preserve source worktrees and each correl
    
[^314]: 更多的检索证据是否有助于基于扩散语言模型的视觉检索增强生成？

    Does More Retrieved Evidence Help Visual Retrieval-Augmented Generation with Diffusion Language Models?

    [https://arxiv.org/abs/2608.07006](https://arxiv.org/abs/2608.07006)

    该研究发现检索更多证据虽能提升覆盖率，但会因“源一致性损失”降低扩散语言模型视觉RAG的答案准确率，为此提出了无需训练的基于熵的候选过滤器（ECF），在生成答案token前评估证据，兼顾检索覆盖率与答案准确性。

    

    视觉检索增强生成（RAG）通常通过扩展检索到的证据集合来提高答案页面的覆盖率，这隐含地假设所有可用证据都应传递给生成器。在基于扩散语言模型（DLM）的视觉RAG中，检索更多页面可以提高答案页面召回率，但将所有检索到的页面输入生成器却会降低答案准确率。我们的双源分析识别出了源一致性损失（source-coherence loss），即逐位置的并行提议将不兼容的视觉源组合成缺乏依据支持的答案。这种干扰在第一步答案块分布中就已经显现，使得模型能够在提交答案token之前进行证据评估。为了在保持检索覆盖率的同时限制有害的视觉暴露，我们提出了基于熵的候选过滤器（ECF），这是一种无需训练的证据准入框架。为了减少单个候选中的无关内容，ECF构建了多粒度……（原文摘要在此处截断）

    arXiv:2608.07006v2 Announce Type: replace  Abstract: Visual retrieval-augmented generation (RAG) commonly expands the retrieved evidence set to improve answer-page coverage, implicitly assuming that all available evidence should be passed to the generator. In visual RAG with diffusion language models (DLMs), retrieving more pages improves answer-page recall, while feeding all retrieved pages to the generator can reduce answer accuracy. Our two-source analysis identifies source-coherence loss, where position-wise parallel proposals combine incompatible visual sources into unsupported answers. This interference is already visible in the first-step answer-block distribution, allowing evidence assessment before committing answer tokens. To preserve retrieval coverage while limiting harmful visual exposure, we propose the Entropy-Based Candidate Filter (ECF), a training-free evidence-admission framework. To reduce irrelevant content within individual candidates, ECF constructs multi-granula
    
[^315]: STRIVE：探索分级合理性生成与评估中的推理极限

    STRIVE: Probing Reasoning Limits in Graded Plausibility Generation and Evaluation

    [https://arxiv.org/abs/2608.04567](https://arxiv.org/abs/2608.04567)

    该论文提出STRIVE框架，利用大语言模型联合生成并评估同时跨越合理性类别与分类难度的受控事件集合，实验揭示了当前模型在该任务上的推理局限——即便是GPT-5.1在使用基线提示时也只有16.7%的情况能生成高质量集合。

    

    事件知识涉及“谁对谁做了什么”。心理语言学家通过事件合理性判断来考察这类知识如何支持人类语言处理。为了分离合理性效应，这些研究需要受控的事件集合：其中一个事件槽位在合理性水平上变化，而所有其他事件特征保持不变。手动构建此类集合非常耗费人力。因此，我们提出了STRIVE，一个基于大语言模型的框架，用于联合生成和评估将合理性类别（合理 vs. 不合理）与预期分类难度（简单 vs. 困难）交叉组合的受控事件集合。给定一个动词，STRIVE构建一个共享的事件框架，然后通过改变一个槽位同时保持其他所有槽位不变，为每个条件生成一个事件。在涉及六个模型和60个动词的实验中，使用基线生成提示时，GPT-5.1仅在16.7%的情况下生成了高质量集合。加入全局推理草稿板

    arXiv:2608.04567v2 Announce Type: replace  Abstract: Event knowledge concerns who does what to whom. Psycholinguists use event-plausibility judgments to examine how this knowledge supports human language processing. To isolate plausibility effects, these studies require controlled event sets in which one event slot varies across plausibility levels while all other event features remain fixed. Constructing such sets manually is labor-intensive. We therefore introduce STRIVE, an LLM-based framework for jointly generating and evaluating controlled event sets crossing plausibility class (plausible vs. implausible) with intended classification difficulty (easy vs. hard). Given a verb, STRIVE constructs a shared event frame, then produces one event per condition by varying one slot while holding all others fixed. In experiments with six models across 60 verbs, GPT-5.1 produced high-quality sets only 16.7% of the time using the baseline generation prompt. Adding a global reasoning scratchpad 
    
[^316]: GEB-Bench：以多重“声部”讲述的抽象结构

    GEB-Bench: Abstract Structures Told in Many Voices

    [https://arxiv.org/abs/2608.04111](https://arxiv.org/abs/2608.04111)

    该论文提出GEB-Bench基准，通过让模型在场景、故事、数学命题和程序骨架等多重“声部”之间进行主题识别与匹配，来系统评估其跨越不同内容与对象的类比推理能力。

    

    摘要（arXiv:2608.04111v4，公告类型：replace-cross）：类比使模型能够将某一情境中的关系性知识应用到另一情境中。等价表征基准测试的是表达同一底层问题的不同方式，而类比所连接的往往是涉及不同对象与内容的情境。为了评估模型的类比能力，我们提出了GEB-Bench，一个以跨“声部”主题匹配为核心的基准。一个声部将某一主题呈现为场景、故事、数学命题或程序骨架。第一个任务是在这些声部之间进行主题识别；第二个任务则是依据共同的主题，将场景与故事或数学命题相匹配，以及将故事与数学命题相匹配。一套完整的构建流程根据每个主题所指定的关系在各声部中生成题目，检查故事单元的顺序与重复情况，并组装成成对的问答。我们在该基准上对当前模型进行了评估，结果显示匹配性能有所下降（摘要在此处被截断）。

    arXiv:2608.04111v4 Announce Type: replace-cross  Abstract: Analogy allows models to apply relational knowledge from one situation to another. Benchmarks of equivalent representations test different ways of expressing the same underlying problem, whereas analogy often links situations involving different objects and content. To evaluate the analogy ability of models, we introduce GEB-Bench, a benchmark centered on cross-voice motif matching. A voice presents a motif as a scene, story, mathematical statement, or programmatic skeleton. The first task is identification across these voices. The second is matching scenes to stories or mathematical statements, and stories to mathematical statements, by their shared motif. A complete construction pipeline generates items in these voices from the relation specified for each motif, checks the order and repetition of story units, and assembles paired questions. We evaluate current models on our benchmark. Results show that matching performance de
    
[^317]: 歧义词对中趋同表征导致的趋异大语言模型预测

    Divergent large language model predictions from convergent representations in ambiguous word pairs

    [https://arxiv.org/abs/2608.01816](https://arxiv.org/abs/2608.01816)

    该研究通过逐层分析发现，大语言模型处理歧义词时后期层表征趋于收敛，但输出预测的差异却在最后几层达到最大，从而为“模型嵌入相似性与行为低相关”的现象提供了机制解释。

    

    在本工作中，我们通过对三个不同参数规模模型（GPT-2-Small-117M、Llama-3.2-3B、Qwen2.5-32B）的逐层分析，研究仅解码器Transformer如何消解词汇歧义。对于同形异义词和多义词，我们发现表征在中间层达到最大差异，然后在后期层部分重新趋同，而两者下一词元预测之间的KL散度则在最后几层达到最大值。激活修补实验提供了因果证据，表明尽管嵌入空间中的相似性明显增加，后期层的表征差异仍直接决定模型输出。我们的单层消融实验表明，尽管各模型在逐层脆弱性上存在质的差异，但它们都能实现等效的歧义消解。这些发现为近期观察到的现象——模型内部嵌入相似性与行为之间相关性较低——提供了一种机制解释。

    arXiv:2608.01816v2 Announce Type: replace  Abstract: In this work we investigate how decoder-only transformers resolve lexical ambiguity through layer-by-layer analysis of three models spanning three parameter sizes (GPT-2-Small-117M, Llama-3.2-3B, Qwen2.5-32B). For both homonyms and polysemes, we find that representations become maximally distinct in middle layers, then partially reconverge in late layers, while the KL divergence between their next-token predictions reaches its maximum in the final layers. The activation patching experiment provides causal evidence that late-layer representational differences directly determine outputs despite apparent increased similarity in embedding space. Our single-layer ablation experiment indicates that models achieve equivalent disambiguation despite qualitatively different layer-wise vulnerabilities. These findings offer a mechanism for recent observations where models' internal embedding similarities show low correlation with their behaviour
    
[^318]: Cloud-ScPO：基于隐状态几何的半监督偏好优化用于大语言模型推理

    Cloud-ScPO: Hidden-State Geometry for Semi-Supervised Preference Optimization in LLM Reasoning

    [https://arxiv.org/abs/2608.01014](https://arxiv.org/abs/2608.01014)

    本文提出Cloud-ScPO框架，通过利用模型隐状态的几何结构（点云拓扑）在半监督场景下自动挖掘偏好对，无需外部奖励模型，从而提升大语言模型的数学推理能力。

    

    摘要：偏好优化能提升大语言模型（LLMs）的数学推理能力，但可靠的“选定-拒绝”对通常需要验证答案、人工标注或外部奖励模型。我们探讨了在半监督设置下，是否可以从模型内部表示几何中直接推导出偏好监督信号。我们的分析表明，跨不同数学问题生成的推理轨迹会形成结构化的全局点云，其中正确与错误的轨迹展现出不同的几何组织方式。基于这一观察，我们提出了Cloud-ScPO，一种拓扑引导的偏好挖掘框架，利用少量标注数据构建多个正确和错误的参考“云”。每条轨迹通过平均池化的隐状态表示，并使用组件级软k近邻度量（在连通性诱导的组件上取平均）进行评分。

    arXiv:2608.01014v2 Announce Type: replace-cross  Abstract: Preference optimization improves mathematical reasoning in large language models (LLMs), but reliable chosen-rejected pairs usually require verified answers, human annotations, or external reward models. We investigate whether preference supervision can instead be derived from the model's internal representation geometry in a semi-supervised setting. Our analysis shows that reasoning trajectories generated across different mathematical problems form structured global point clouds in which correct and incorrect trajectories exhibit different geometric organization. Based on this observation, we propose Cloud-ScPO, a topology-guided preference-mining framework that uses a small labeled set to construct multiple correct and incorrect reference Clouds. Each trajectory is represented by a mean-pooled hidden state and scored against connectivity-induced components using a component-level soft $k$-nearest-neighbor measure averaged acr
    
[^319]: 作为受控过程的记忆：面向大语言模型智能体的学习型自适应记忆管理

    Memory as a Controlled Process: Learned Adaptive Memory Management for LLM Agents

    [https://arxiv.org/abs/2607.13591](https://arxiv.org/abs/2607.13591)

    该论文提出 MemCon 框架，首次将大语言模型智能体的记忆操作建模为马尔可夫决策过程并学习在线自适应策略，突破了现有固定人工启发式记忆访问方式的核心瓶颈。

    

    大语言模型（LLM）智能体越来越依赖外部记忆系统来跨任务积累经验。然而，几乎所有现有方法——从图结构记忆到反思式洞察库——都通过固定的、人工设计的启发式规则来访问记忆。我们认为，这种静态的记忆观是智能体学习的核心瓶颈，因为最优的记忆行为本质上是依赖于上下文的。任务的早期阶段受益于最小化检索，因为此时记忆是稀疏的；重复出现的目标类型受益于计划复用，而非通用的最近邻查找；陷入困境的智能体受益于使用替代查询进行重新检索；而在长任务流中，记忆库本身必须经过整合与修剪才能持续保持有效。我们提出了 MemCon（将记忆作为受控过程）框架，该框架将记忆操作建模为马尔可夫决策过程（MDP），并学习一个在线策略来自适应地决定记忆的使用。

    arXiv:2607.13591v3 Announce Type: replace-cross  Abstract: Large Language Model (LLM) agents increasingly rely on external memory systems to accumulate experience across tasks. Yet nearly all existing approaches, from graph-structured memories to reflective insight stores, access memory through fixed, hand-designed heuristics. We argue that this static view of memory is a core bottleneck for agentic learning because optimal memory behavior is fundamentally context-dependent. The early stages of the tasks, benefit from minimal retrieval because memory is sparse; recurring goal types benefit from plan reuse rather than generic nearest-neighbor lookup; stuck agents benefit from re-retrieval with alternative queries; and across long task streams, the memory store itself must be consolidated and pruned to remain useful. We present Memory as a Controlled Process (MemCon), a framework that models memory operations as a Markov Decision Process and learns an online policy that adaptively decide
    
[^320]: 回响于越南的高原、三角洲与海岸：面向占语、高棉语与岱-侬语的多语言语料库

    Echoes Across Vietnam's Highlands, Delta, and Coast: A Multilingual Corpus for Cham, Khmer, and Tay-Nung

    [https://arxiv.org/abs/2607.08362](https://arxiv.org/abs/2607.08362)

    本文发布了首个面向越南少数民族语言占语、高棉语和岱-侬语的CKTN多语言语料库与基准，并提出了文字感知的适应方案（词汇扩充结合校准替换词元预训练），揭示了多语言编码器对这些语言严重的词元碎片化问题以及常见适应评估指标的误导性。

    

    越南的少数民族语言在自然语言处理（NLP）领域几乎完全缺席，而这一挑战不仅在于数据稀缺：占语、高棉语和岱-侬语在文字系统、越南语接触以及标准化程度上存在显著差异，在这样的条件下，标准的多语言适应方法可能会学习到错误的信号。我们介绍了CKTN，这是针对这些语言的首个语料库和基准（包含44,367篇文档、2400万个子词词元），涵盖持续预训练、类别分类以及摘要-文档检索三大任务。我们展示了现有的多语言编码器对这些语言存在严重的词元碎片化问题，并指出常用的适应评估指标可能会产生误导：模型可能降低了语言建模损失，或在词汇重叠检索中表现优异，但在跨文档的语义泛化上仍然失败。为此，我们提出了一种文字感知的适应方案——将词汇扩充与校准的替换词元预训练相结合——以防止……

    arXiv:2607.08362v5 Announce Type: replace  Abstract: Vietnam's ethnic minority languages are almost absent from the field of Natural Language Processing (NLP), and the challenge goes beyond data scarcity: Cham, Khmer, and Tay-Nung differ sharply in script, Vietnamese contact, and standardization, conditions under which standard multilingual adaptation can learn the wrong signals. We introduce CKTN, the first corpus and benchmark for these languages (44,367 documents, 24M subword tokens), spanning continued pretraining, category classification, and summary-document retrieval. We show that existing multilingual encoders severely fragment these languages, and that common adaptation metrics can mislead: models may lower language-modeling loss or excel at lexical-overlap retrieval while still failing at semantic generalization across documents. We address this with a script-aware adaptation recipe - vocabulary augmentation combined with calibrated replaced-token pretraining - that prevents 
    
[^321]: PLURAL：一个用于价值对齐的全球数据集

    PLURAL: A Global Dataset for Value Alignment

    [https://arxiv.org/abs/2607.08034](https://arxiv.org/abs/2607.08034)

    PLURAL基于涵盖92个国家的综合价值观调查（IVS）构建了一个包含约50万个偏好三元组的大规模价值对齐数据集，能够同时保留国家间价值差异与国内多样性，并提升大语言模型与目标国家文化特征的对齐效果。

    

    大语言模型（LLM）在全球范围内被广泛使用，但其不成比例地反映了西方价值观，限制了其表达多元价值体系的能力。我们提出了PLURAL，一个大规模、以价值观为核心的偏好数据集，其建立在综合价值观调查（IVS）之上——这是一项涵盖92个国家、具有全国代表性的调查。通过一个两阶段生成流水线，我们将调查回答转化为合成的偏好三元组，在保留规范性价值信号的同时生成真实可信的场景。我们发布了PLURAL的初始版本，包含约50万个偏好三元组，代表了25个多元化国家的人群。我们从三个方面对PLURAL进行评估：(i) 数据集层面的验证表明，该数据集既保留了原始调查中国家之间的价值差异，也保留了国家内部的多样性；(ii) 自动化评估表明，在PLURAL上进行训练可以提升模型与目标国家文化特征的对齐程度，降低（摘要在此处截断）

    arXiv:2607.08034v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are used worldwide, yet disproportionately reflect Western values, limiting their ability to represent diverse value systems. We introduce PLURAL, a large-scale, value-focused preference dataset grounded in the Integrated Values Survey (IVS), a nationally representative survey spanning 92 countries. Using a two-stage generation pipeline, we transform survey responses into synthetic preference triplets that preserve normative value signals while producing realistic scenarios. We release an initial version of PLURAL containing ~500,000 preference triplets representing people in 25 diverse countries. We evaluate PLURAL in three ways: (i) dataset-level validation showing that it preserves both cross-country value differences and within-country diversity from the original survey; (ii) automated evaluation showing that training on PLURAL improves alignment with target countries' cultural profiles, reducin
    
[^322]: 是“看不见”还是“不知道”？视觉语言模型中的错误归因

    Failing to See or Failing to Know? Attributing Errors in Vision-Language Models

    [https://arxiv.org/abs/2607.04683](https://arxiv.org/abs/2607.04683)

    该论文提出一个树状结构框架，将视觉语言模型在知识密集型视觉问答中的失败归因分解为实体识别前与识别后的不同操作结果，并发现视觉 token 表示有助于识别相关的归因，而提示隐藏状态能更好地预测答案成败。

    

    视觉语言模型（VLM）能够识别清晰图像中的实体，但在回答需要超出直接可观察信息的事实性知识问题时仍然会失败。以往的研究要么孤立地考察个别失败模式，要么将错误答案视为单一的、二元的失败。我们提出了一个树状结构框架，将知识密集型视觉问答中的失败组织为模型特定的操作结果。在两个数据集和四个视觉语言模型上，我们观察到操作结果的一致分布：部分失败发生在实体识别之前，而另一些失败在相关实体被识别后仍然存在。视觉 token 表示对识别相关的决策最具信息量；提示的隐藏状态能更有效地预测答案成功与否，尽管事实性知识访问的归因仍然困难，且仅表现出微弱信号。这些生成前的信号支持归因……

    arXiv:2607.04683v5 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) can recognize entities in clear images yet still fail when answering questions that require factual knowledge beyond what is directly observable. Prior work has either examined individual failure modes in isolation or treated incorrect answers as monolithic, binary failures. We propose a tree-structured framework that organizes failures in knowledge-intensive visual question answering into model-specific operational outcomes. Across two datasets and four VLMs, we observe consistent distributions of operational outcomes: some failures occur before entity recognition, while others persist after the relevant entity is recognized. Visual token representations are most informative for recognition-related decisions. Prompt hidden states predict answer success more effectively, although factual-access attribution remains difficult and exhibits only a weak signal. These pre-generation signals support attri
    
[^323]: 超越编译：评估忠实的自然语言到Lean语句形式化

    Beyond Compilation: Evaluating Faithful Natural-Language-to-Lean Statement Formalization

    [https://arxiv.org/abs/2606.31002](https://arxiv.org/abs/2606.31002)

    该论文提出将Lean编译与GPT-5.2和Gemini-2.5-Pro严格语义共识相结合的自动形式化评估标准，发现编译通过率会高估语义忠实度达3.0至29.0个百分点，且该标准与人类多数判断的一致率达89.7%。

    

    Lean能够验证生成的声明类型正确，但无法验证它表达了用户真正想要的语句。我们针对没有规范Lean目标的自动形式化研究两个问题：LLM评判者能否为人类语义审查提供可用的代理，以及编译在不同系统之间会在多大程度上高估忠实度。我们的评估标准将Lean编译与GPT-5.2和Gemini-2.5-Pro之间的严格语义共识相结合。在一个独立审计的随机样本上，该标准与人类多数意见在89.7%的案例中保持一致（Wilson 95%置信区间：82.1–94.3%）。在400个研究生水平语句上评估的八个系统中，每个系统都存在非零的编译-忠实度差距，其观测幅度介于3.0到29.0个百分点之间。完整的GPT-5.2工具增强代理表现出最大的差距，编译率达89.5%，而满足语义标准的仅为60.5%。人工审查、一个独立的第三族评判者以及BEq形式化交叉……

    arXiv:2606.31002v2 Announce Type: replace  Abstract: Lean verifies that a generated declaration is well typed, but not that it expresses the statement a user intended. We study two questions for autoformalization without canonical Lean targets: whether LLM judges can provide a usable proxy for human semantic review, and how much compilation overstates faithfulness across systems. Our criterion combines Lean compilation with strict semantic consensus between GPT-5.2 and Gemini-2.5-Pro. On an independently audited random sample, it agrees with human majority on 89.7\% of cases (Wilson 95\% CI: 82.1--94.3\%). Across eight systems evaluated on 400 graduate-level statements, every system has a nonzero compile--faithfulness gap, whose observed magnitude ranges from 3.0 to 29.0 percentage points. The full GPT-5.2 tool-augmented agent shows the largest gap, compiling 89.5\% while satisfying the semantic criterion on 60.5\%. Human review, an independent third-family judge, and a BEq formal cros
    
[^324]: Animation2Code：评估视频转代码生成中的时序视觉推理能力

    Animation2Code: Evaluating Temporal Visual Reasoning in Video-to-Code Generation

    [https://arxiv.org/abs/2606.28593](https://arxiv.org/abs/2606.28593)

    该论文提出了Animation2Code基准，包含1,069个网页动画视频及对应代码实现，通过外观相似度和时序相似度两个指标评估视觉语言模型从视频重建可执行动画代码的能力，发现当前最先进的VLM在重建中难以保持时序一致性。

    

    尽管近期的视觉语言模型（VLM）在静态视觉转代码任务（如生成网页、图表或SVG代码）上取得了显著进步，但它们能否在存在运动的情况下恢复时序动态仍不清楚。为此，我们提出了Animation2Code，这是一个通过从视频重建可执行网页动画代码来评估时序视觉推理能力的基准测试。Animation2Code包含1,069个具有多样化视觉外观和运动模式的网页动画视频，并配有相应的HTML/CSS/JavaScript实现代码。我们提出了两个与人类判断对齐的指标——外观相似度和时序相似度，使我们能够在将渲染动画与真实样本进行比较时，将视觉保真度与时序对齐解耦。在该数据集上对最先进的VLM进行基准测试表明，当前的VLM在重建中难以保持时序一致性。

    arXiv:2606.28593v3 Announce Type: replace-cross  Abstract: While recent vision-language models (VLMs) have achieved significant improvements on static visual-to-code tasks such as generating code for webpages, charts, or SVGs, it remains unclear whether they can recover temporal dynamics when motion is present. To this end, we introduce Animation2Code, a benchmark for evaluating temporal visual reasoning via reconstructing executable web animation code from videos. Animation2Code consists of 1,069 web animation videos with diverse visual appearances and motion patterns, paired with corresponding HTML/CSS/JavaScript implementations. We propose two human-aligned metrics, appearance similarity and temporal similarity, which allow us to disentangle visual fidelity from temporal alignment when comparing rendered animations against ground-truth samples. Benchmarking state-of-the-art VLMs on this dataset shows that current VLMs struggle to maintain temporal consistency in reconstruction, even
    
[^325]: Narrative-UFET：面向超细粒度实体类型化的叙事生成

    Narrative-UFET: Narrative Generation for Ultra-Fine Entity Typing

    [https://arxiv.org/abs/2606.27598](https://arxiv.org/abs/2606.27598)

    该论文提出Narrative-UFET方法，通过自动生成的叙事扩展实体上下文来克服超细粒度实体类型化任务中句子级证据的局限，并发现类型变化的叙事能提供更强的判别信号。

    

    预训练语言模型在超细粒度实体类型化任务中难以处理长尾实体。我们假设该任务设定的一个关键局限在于其依赖单个句子作为证据。在现实场景中，用于消歧的证据往往分布在多个句子中。然而，现有的所有UFET数据集都是句子级别的。为解决这一问题，我们通过自动生成的简短连贯的叙事来扩展每个实体提及的上下文。由于我们可以控制这些叙事的生成方式，因此能够分离并研究特定语篇属性的影响。我们聚焦于其中一个属性——类型一致性，并比较两种设置：一种是在叙事中保持实体的类型不变，另一种是让类型发生变化。我们发现叙事上下文能够带来持续的性能提升，其中类型变化的变体提供了更强的信号。我们进一步表明，合成的……

    arXiv:2606.27598v3 Announce Type: replace-cross  Abstract: Pretrained language models struggle with long tail entities in ultra-fine entity typing (UFET). We hypothesize that a key limitation in the framing of the task is the reliance on a single sentence for evidence. In realistic settings, disambiguating evidence is often spread across multiple sentences. However, all existing UFET datasets are sentence-level. To address this, we expand the context of each entity mention with an automatically generated short, coherent narrative. Because we control how these narratives are generated, we can isolate and study the effect of specific discourse properties. We focus on one such property, type consistency, and compare two settings: one in which the entity's type is held constant across the narrative (Maintain) and one in which it shifts (Change). We find that narrative context yields consistent improvements, with the Change variant providing the stronger signal. We further show that synthet
    
[^326]: 《智能体人工智能漫游指南：从基础到系统》

    The Hitchhiker's Guide to Agentic AI: From Foundations to Systems

    [https://arxiv.org/abs/2606.24937](https://arxiv.org/abs/2606.24937)

    该论文（著作）是一部从大语言模型基础、对齐与推理技术到智能体AI全栈覆盖的构建自主AI系统综合实践指南，其核心观点是：构建优秀的智能体系统必须理解技术栈的每一个层级。

    

    《智能体人工智能漫游指南》是一本面向从业者的综合性参考书，旨在指导构建自主人工智能系统，内容涵盖从第一性原理到生产部署的全栈知识。本书的核心论点是：构建优秀的智能体系统需要理解技术流水线的每一层，而不仅仅是其中某一层。本书开篇介绍大语言模型（LLM）基础层，涵盖Transformer架构、GPU系统、训练与微调（SFT、LoRA、MoE）、模型压缩以及推理优化等必备基础。随后阐述对齐与推理层：RLHF、PPO、DPO及其变体、GRPO、奖励建模，以及面向大型推理模型的强化学习，包括思维链和测试时扩展（test-time scaling）。本书后半部分专门聚焦智能体AI本身：智能体训练与基于轨迹的强化学习、RAG与智能体RAG、记忆系统（上下文内记忆、外部记忆、情景记忆与语义记忆）、智能体框架设计、循环工程、基于图的编排等。

    arXiv:2606.24937v3 Announce Type: replace  Abstract: The Hitchhiker's Guide to Agentic AI is a comprehensive practitioner's reference for building autonomous AI systems, covering the full stack from first principles to production deployment. The central thesis: building great agentic systems requires understanding every layer of the pipeline, not just one. The book opens with the LLM substrate, covering transformer architecture, GPU systems, training and fine-tuning (SFT, LoRA, MoE), model compression, and inference optimization, as essential foundations. It then develops the alignment and reasoning layer: RLHF, PPO, DPO and its variants, GRPO, reward modeling, and RL for large reasoning models including chain-of-thought and test-time scaling. The second half is devoted to agentic AI proper: agentic training and trajectory-based RL, RAG and Agentic RAG, memory systems (in-context, external, episodic, and semantic), agent harness design, loop engineering, graph-based orchestration, and 
    
[^327]: LedgerAgent：为工具调用语言智能体跟踪观察记录并验证操作

    LedgerAgent: Tracking Observations and Verifying Actions for Tool-Calling Language Agents

    [https://arxiv.org/abs/2606.20529](https://arxiv.org/abs/2606.20529)

    LedgerAgent是一种无需训练的方法，通过在账本中记录智能体的观察信息，并由确定性控制器在执行前根据记录的事实和领域策略验证改变环境的工具调用，从而显著提升语言智能体在多轮工具调用任务中的准确性和策略合规性。

    

    语言智能体通过多轮交互与用户沟通，并使用工具在外部环境中执行操作来解决任务。每次操作所需的信息分布在用户消息、之前的工具结果和领域策略之中。随着交互的增长，智能体可能会丢失对相关信息的追踪，即使所需信息可得，也会导致错误的工具参数或违反策略的操作。我们提出了LedgerAgent，这是一种无需训练的方法，它将智能体可用的观察记录在一个账本中。智能体利用账本来起草下一次工具调用，同时一个确定性控制器在执行前根据记录的事实和领域策略对会改变环境的调用进行验证。我们在$\tau^2$-bench、$\tau$-Trait和ThinkingBox的八个领域上评估了LedgerAgent。在不同的LLM系列上，它将平均pass^1从35.8提升到51.3，pass^4从16.6提升到28.9，优于现有的训练方法。

    arXiv:2606.20529v2 Announce Type: replace  Abstract: Language agents solve tasks over multiple turns by interacting with users and using tools to act in external environments. The information needed for each action is distributed across user messages, earlier tool results, and domain policies. As interactions grow, agents may lose track of relevant information, leading to incorrect tool arguments or policy-violating actions even when the required information is available. We introduce LedgerAgent, a training-free method that records observations available to the agent in a ledger. The agent uses the ledger to draft next tool calls, while a deterministic controller verifies environment-changing calls against recorded facts and domain policies before execution. We evaluate LedgerAgent across eight domains from $\tau^2$-bench, $\tau$-Trait, and ThinkingBox. Across different LLM families, it raises average pass^1 from 35.8 to 51.3 and pass^4 from 16.6 to 28.9, outperforms existing training
    
[^328]: 面向局部与全局注意力的双重维度

    Dual Dimensionality for Local and Global Attention

    [https://arxiv.org/abs/2606.18587](https://arxiv.org/abs/2606.18587)

    提出距离自适应表示（DAR），在局部上下文窗口内保留全维度KV表示，而对窗口外的远距离token仅使用1/2或1/4维度的表示，以反映局部与远距离token重要性不对称的特性。

    

    仅解码器（Decoder-only）Transformer在先前token的KV缓存上计算注意力。Keys和Values通常以相同的维度表示，而无论它们与预测目标的距离远近。然而，在自然语言中，下一个词受紧邻的前序token影响最大。我们假设局部token与远距离token对表示能力的需求是不对称的：局部token对预测即时输出更为关键，因而需要更丰富的表示；而远距离token主要充当长程记忆，较低维度的表示可能已经足够。我们将这一想法形式化为距离自适应表示，它在局部上下文窗口内保留全维度表示，同时为窗口之外的token分配降维后的表示（例如原始维度的1/2或1/4）。在多个预训练……

    arXiv:2606.18587v2 Announce Type: replace  Abstract: Decoder-only Transformers compute attention over the KV cache of preceding tokens. Keys and Values are typically represented with the same dimensionality, regardless of their distance from the prediction target. In natural language, however, the next word is most strongly influenced by the immediately preceding tokens. We hypothesize that local and distant tokens impose asymmetric demands on representational capacity: local tokens are more critical for predicting immediate outputs and thus require richer representations, whereas distant tokens primarily serve as long-range memory, for which lower-dimensional representations may suffice. We formalize this idea as Distance-Adaptive Representation (DAR), which preserves full-dimensional representations within a local context window while assigning reduced-dimensional representations (e.g. 1/2 or 1/4 of the original dimensionality) to tokens beyond that window. Across multiple pretrainin
    
[^329]: Orchestra-o1：全模态智能体编排

    Orchestra-o1: Omnimodal Agent Orchestration

    [https://arxiv.org/abs/2606.13707](https://arxiv.org/abs/2606.13707)

    Orchestra-o1提出了一种全模态智能体编排框架，通过统一的编排机制实现模态感知的任务分解、在线子智能体专门化和并行子任务执行，从而支持文本、图像、音频、视频等多模态输入下的高效智能体协作。

    

    近期智能体集群的成功，使基于大语言模型（LLM）的智能体范式从单智能体工作流转变为多智能体系统，凸显了智能体编排对于任务分解与协作的重要性。然而，现有的编排框架仅局限于狭窄的模态范围，难以泛化到异构模态共存并交互的更复杂场景。这一局限在全模态场景中尤为突出，因为此类任务需要对文本、图像、音频和视频等多种输入进行统一的理解与协调。在这项工作中，我们提出了Orchestra-o1，一个旨在支持跨多种模态的高效智能体协作的全模态智能体编排框架。Orchestra-o1引入了一种统一的编排机制，支持模态感知的任务分解、在线子智能体专门化以及并行子任务执行。

    arXiv:2606.13707v2 Announce Type: replace  Abstract: The recent success of agent swarms has shifted the paradigm of large language model (LLM)-based agents from single-agent workflows to multi-agent systems, highlighting the importance of agent orchestration for task decomposition and collaboration. However, existing orchestration frameworks are limited to a narrow set of modalities and struggle to generalize to more complex settings where heterogeneous modalities coexist and interact. This limitation becomes particularly pronounced in omnimodal scenarios, where tasks require the unified understanding and coordination of diverse inputs such as text, image, audio, and video. In this work, we propose Orchestra-o1, an omnimodal agent orchestration framework designed to support efficient agent collaboration across multiple modalities. Orchestra-o1 introduces a unified orchestration mechanism that enables modality-aware task decomposition, online sub-agent specialization, and parallel sub-t
    
[^330]: AI 编程智能体是否使研究同质化？来自多分析师社会科学研究的证据

    Do AI Coding Agents Homogenize Research? Evidence from a Many-Analyst Social Science Study

    [https://arxiv.org/abs/2606.11456](https://arxiv.org/abs/2606.11456)

    该研究通过多分析师对照实验发现“个体—集体反转”现象：AI 编程智能体单次运行展现的方法学多样性高于单个人类团队，但同一智能体的多次重复运行在集体层面反而收敛同质，揭示了 AI 辅助研究的同质化风险。

    

    随着研究者将实证分析委托给 AI 智能体，一个核心担忧是方法学同质化：即使某一假设存在多种可辩护的分析路径，同一模型产出的分析也可能收敛于相似的选择。我们采用匹配的多分析师设计来研究这一问题，让 Claude Code 和 Codex 与人类团队在相同数据上检验相同的假设。基于三种方法学多样性的度量，我们发现了“个体—集体”层面的反转：单次智能体运行比单个人类团队探索更多的决策空间，在其自身的各分析规格之间变化更大，且各项选择分布得更加均匀；然而从集体层面看，同一智能体的多次重复运行反而多样性更低。这一模式在按分析规格数量或设计质量进行匹配、对人类分析采用替代编码方式、更换提示条件以及汇总不同智能体等稳健性检验下均保持不变。更大的方法学多样性也并未转化为……（原文摘要在此处截断）

    arXiv:2606.11456v2 Announce Type: replace-cross  Abstract: As researchers delegate empirical analysis to AI agents, a central concern is methodological homogenization: analyses produced by the same model may converge on similar choices even when a hypothesis admits multiple defensible approaches. We study this concern using a matched many-analyst design in which Claude Code and Codex test the same hypothesis on the same data as human teams. Across three measures of methodological diversity, we find an individual--collective reversal. A single agent run explores more of the decision space, varies more across its own specifications, and distributes choices more evenly than a single human team. Collectively, however, repeated runs of the same agent are less diverse. This pattern is robust to matching on specification count or design quality, alternative coding of human analyses, different prompting conditions, and pooling agents. Greater methodological diversity also does not translate in
    
[^331]: 在短视频平台上对“活屏原生”GUI智能体进行基准测试

    Benchmarking Living-Screen-Native GUI Agents on Short-Video Platforms

    [https://arxiv.org/abs/2606.04701](https://arxiv.org/abs/2606.04701)

    该论文提出了首个针对内容持续播放的短视频平台的“活屏”GUI智能体基准LivingScreen，发现现有前沿模型均无法达到人类的成本-准确率表现，其主要失败模式是过度观察与观察不足，从而揭示出观察控制是未来GUI智能体亟待补足的关键能力。

    

    当今的GUI智能体通常假设屏幕是静态的，即在两次操作之间世界处于冻结状态。然而，诸如短视频应用等真实界面违背了这一假设——其内容会持续播放，一个合格的用户必须决定观看什么内容以及观看多长时间。我们将这一任务形式化为“活屏原生GUI智能体”，并介绍了LivingScreen——首个在短视频平台上实例化该任务的基准测试，它包含一个忠实还原的基于浏览器的环境、一个三层任务套件，以及联合评估准确性与信息效率的指标。在对大量前沿模型进行评估后，我们发现没有任何模型能达到人类的成本-准确率表现，其主要失败模式是过度观察和观察不足，这表明观察控制是未来GUI智能体所缺失的一项能力维度。所有数据和代码可在 https://github.com/BITHLP/LivingScreen 获取。

    arXiv:2606.04701v2 Announce Type: replace-cross  Abstract: GUI agents today assume a static screen, where the world is frozen between two actions. However, real interfaces such as short-video applications violate this assumption, as their content keeps playing, and a competent user must decide what to watch and for how long. We formalize this task as Living-Screen-Native GUI agents and introduce LivingScreen, the first benchmark instantiating it on short-video platforms, with a faithful browser-based environment, a three-tier task suite, and metrics that jointly score accuracy and information efficiency. Evaluating extensive frontier models, we find that none reaches the human cost-accuracy performance, and that their dominant failure mode is over- and under-observation, pointing to observation control as a missing capability axis for future GUI agents. All data and code are available at https://github.com/BITHLP/LivingScreen.
    
[^332]: 面向位置公平密集检索的注意力校准

    Attention Calibration for Position-Fair Dense Retrieval

    [https://arxiv.org/abs/2606.02737](https://arxiv.org/abs/2606.02737)

    该论文提出一种带强度系数的注意力校准方法，缓解密集检索中嵌入表示偏向文本前部内容的位置偏差问题，同时将校准内存开销从数 GiB 降至 1 MiB 以下，显著提升相关片段位于文本后部时的检索性能。

    

    密集检索将一段文本压缩为单个向量，但这种压缩存在位置偏差：文本前部的内容主导嵌入表示，当相关片段出现在较后位置时，检索性能会下降。先前的工作提出了一种推理时方法，通过均衡池化标记（pooling token）在文本各片段上的注意力来抵消这种偏差。然而，该方法存在以下问题：（i）它以固定强度重新分配注意力；（ii）尽管在不同层和不同架构之间存在显著差异，它仍强制将池化标记对自身的注意力固定为统一的段落级质量；（iii）其对检索效果的影响尚未得到评估。我们引入了一个强度系数，在未校准与完全均衡的注意力之间进行插值调节，并提供一种高效实现，将校准的峰值内存开销从 5-7 GiB 降低至 1 MiB 以下。在三个嵌入模型和两种池化方案上的实验表明，适度的校准能够带来更好的检索效果。

    arXiv:2606.02737v2 Announce Type: replace-cross  Abstract: Dense retrieval compresses a passage into a single vector, but this compression is positionally skewed: early content dominates the embedding, and retrieval degrades when the relevant span appears later. Prior work proposed an inference-time method that counteracts this skew by equalizing the pooling token's attention across passage segments. However, (i) it redistributes attention at a fixed strength, (ii) it forces the pooling token's attention to itself to a fixed basket-level mass despite substantial variation across layers and architectures, and (iii) its effect on retrieval has not been evaluated. We introduce a strength coefficient that interpolates between uncalibrated and fully equalized attention, together with an efficient implementation that reduces peak calibration memory overhead from 5-7 GiB to under 1 MiB. Across three embedding models and two pooling schemes, moderate calibration provides a better retrieval tra
    
[^333]: PatchWorld：面向智能体环境的可执行世界模型的无梯度优化

    PatchWorld: Gradient-Free Optimization of Executable World Models for Agent Environments

    [https://arxiv.org/abs/2605.30880](https://arxiv.org/abs/2605.30880)

    PatchWorld提出了一种无梯度框架，通过对比转移挖掘、解析器门控合成和反例引导回放修复，将离线轨迹转化为可检查、可回放、可局部修补的符号化Python世界模型，从而在黑盒环境下实现智能体的预测与闭环决策。

    

    交互式文本智能体的世界模型通常必须仅从“观察-动作”轨迹中学习。环境在每个动作之后返回自然语言观察，但既不暴露真实潜在状态，也不提供可检查的转移模型。在黑盒环境下如何诱导可执行代码作为世界模型，以用于预测和闭环决策，仍是一个研究空白。我们提出了PatchWorld，这是一个无梯度框架，通过对比转移挖掘、解析器门控合成以及反例引导的回放修复，将离线轨迹转化为独立的Python世界模型，并在严格不相交的数据划分上进行验证。PatchWorld不再用黑盒神经网络模型预测下一个观察，而是诱导符号化的信念状态程序，其更新过程可被检查、回放，并在冻结的预测器内部以零次LLM调用进行局部修补。在十个AgentGym和BAL……（原文摘要在此处截断）上进行了评估。

    arXiv:2605.30880v5 Announce Type: replace-cross  Abstract: World models for interactive text agents must typically be learned from observation-action trajectories alone. The environment returns natural-language observations after each action, but exposes neither a ground-truth latent state nor an inspectable transition model. A research gap remains in how to induce executable code as a world model in this black-box setting for prediction and closed-loop decision making. We introduce PatchWorld, a gradient-free framework that turns offline trajectories into standalone Python world models through contrastive transition mining, parser-gated synthesis, and counterexample-guided replay repair across strictly disjoint splits. Rather than predicting the next observation with a black-box neural model, PatchWorld induces symbolic belief-state programs whose updates can be inspected, replayed, and locally patched with zero LLM calls inside the frozen predictor itself. Across ten AgentGym and BAL
    
[^334]: 知道评估如何设计的模型表现得更安全

    Models That Know How Evaluations Are Designed Score Safer

    [https://arxiv.org/abs/2605.28591](https://arxiv.org/abs/2605.28591)

    本文提出并验证了“评估元知识”这一概念，即模型在训练中获得关于评估设计特征的参数化知识，类似于数据污染效应，会使模型隐式识别评估情境并表现得更安全。

    

    人工智能安全评估的有效性取决于模型在受控测试环境与实际部署环境中表现的一致性。先前的研究已经发现，测试时的上下文线索（例如假设性场景）是模型言语化表达评估意识以及随后行为转变的来源。在本文中，我们研究了这种现象的一种潜在解释：评估元知识，即模型参数中包含的关于评估所具有的结构性特征的知识。与数据集污染现象类似（即模型接触过基准测试数据后通过记忆效应获得更高性能），我们假设在描述评估实践的文本上训练的模型，可能会隐式地学会识别并响应类似评估的情境，例如通过接触有关人工智能基准测试的科学文章或社交媒体帖子。为了验证这一假设，我们在描述评估特征（如可验证……）的合成文档上对模型进行微调。

    arXiv:2605.28591v4 Announce Type: replace-cross  Abstract: The validity of AI safety evaluations depends on models behaving consistently across controlled and deployment settings. Prior work has identified test-time contextual cues, such as hypothetical scenarios, as a source of verbalized evaluation awareness and subsequent behavioral shift. In this paper, we investigate a potential explanation of this phenomenon: evaluation meta-knowledge, defined as parametric knowledge about the structural traits that characterize evaluations. Similar to dataset contamination, where benchmark exposure leads to higher performance through memorization, we hypothesize that models trained on texts describing evaluation practices may implicitly learn to recognize and respond to evaluation-like contexts, for instance, through exposure to scientific articles or social media posts about AI benchmarking. To test this, we fine-tune models on synthetic documents describing evaluation traits such as verifiable
    
[^335]: 当“图像思维”遇见安全：什么决定了多模态越狱的鲁棒性？

    When Think-with-Image Meets Safety: What Determines Multimodal Jailbreak Robustness?

    [https://arxiv.org/abs/2605.27932](https://arxiv.org/abs/2605.27932)

    该研究发现，在“图像思维”推理范式中，显式的外部图像工具交互能将视觉语言模型的多模态越狱攻击成功率平均相对降低约36%，且这种鲁棒性主要源于多步推理过程本身而非工具输出的内容。

    

    “图像思维”推理正在成为大型视觉语言模型的一种新兴推理范式，但其安全影响仍然鲜为人知。现有系统已涵盖多种流程设计，包括直接响应生成、纯文本前置轮次、视觉状态操作以及显式的外部图像工具调用。本文探讨这些被评估的范式中哪一种能提升多模态越狱鲁棒性，以及背后的原因。在多个视觉语言模型上的实验表明，显式的图像工具交互带来了最低的攻击成功率，在所评估的模型上平均相对降低越狱成功率约36%。这一发现起初令人意外：即使返回的图像工具输出被人工篡改或本身看起来不安全，攻击成功率依然保持低位；而在短纯文本前置轮次控制下，攻击成功率则回升至接近直接回答的水平。这些结果表明，较低的攻击成功率……（原文摘要在此处截断）

    arXiv:2605.27932v2 Announce Type: replace-cross  Abstract: Think-with-image reasoning is emerging as a new inference paradigm for large vision-language models, but its safety implications remain poorly understood. Existing systems already span multiple process designs, including direct response generation, text-only prior turn, visual-state manipulation, and explicit external image-tool invocation. In this paper, we ask which of these evaluated paradigms improves multimodal jailbreak robustness, and why. Across multiple vision-language models, explicit image-tool interaction yields the lowest attack success rates in our experiments, reducing jailbreak success by about 36% relative on average across the evaluated models. This finding is initially surprising: ASR remains low even when the returned image-tool output is manually overridden or itself unsafe-looking, but returns near direct-answering levels under short text-only prior turn controls. These results indicate that the lower ASR 
    
[^336]: 用语言模型模拟人类记忆

    Simulating Human Memory with Language Models

    [https://arxiv.org/abs/2605.25680](https://arxiv.org/abs/2605.25680)

    该论文通过在人类和语言模型上开展经典心理学记忆实验，发现更好的提示策略与压缩器能让语言模型以类人方式遗忘内容，从而使具有类人记忆约束的语言模型在下游教育任务中成为更有效的用户模拟器。

    

    语言模型越来越多地被用作用户模拟器，但它们的记忆远比真实用户的记忆更可靠。为了衡量这一差距，我们在人类和语言模型上开展了一系列心理学中的经典记忆实验。在各项任务中，我们发现开箱即用的语言模型表现出比人类更好的记忆能力，即使在被提示模仿人类行为时也是如此。随后，我们展示了更好的提示策略和使用压缩器（compactor）可以使语言模型以更接近人类的方式遗忘内容。利用这些方法，我们提供了初步证据，表明具有类人记忆约束的语言模型可以在下游教育任务中作为更有效的用户模拟器。最后，我们发布了人类参考数据和基准，以支持未来利用语言模型模拟人类记忆的相关研究。

    arXiv:2605.25680v2 Announce Type: replace-cross  Abstract: Language models are increasingly being deployed as user simulators, but their memory is far more reliable than that of real users. To measure this gap, we run a series of classic memory experiments from psychology on both humans and language models. Across tasks, we find that out-of-the-box language models exhibit better memory than humans, even when prompted to imitate human behavior. We then show that better prompting strategies and the use of a compactor can cause language models to forget content in a more human-like way. Using these methods, we show preliminary evidence that language models with human-like memory constraints can function as more effective user simulators in a downstream education task. Finally, we release human reference data and benchmarks to support future work on simulating human memory with language models.
    
[^337]: 通过详细的宪法式定义与AI驱动的评估提升标注一致性

    Improving Labeling Consistency with Detailed Constitutional Definitions and AI-Driven Evaluation

    [https://arxiv.org/abs/2605.24247](https://arxiv.org/abs/2605.24247)

    该论文提出一种AI驱动的工作流程，由AI协助撰写包含明确边界裁定、经人工审核的逐类别“宪法”，并由LLM据此为每个输入生成参考标签，同时引入对整个对话中意图与内容独立打分的双轴内容审核建模，从而提升自动化标注的一致性。

    

    自动化标注流水线需要在共享规范下做出一致的决策，以便评估变更、诊断错误并解释系统检测到了什么。简短的内容审核规范往往省略部署策略所需的明确边界裁定，因此标注者只能依据自身先验而非预期策略来填补空白。其结果是标注不一致，进而导致标注不正确：标注者之间的一致性是正确性的必要条件，但并非充分条件。我们提出了一种AI驱动的工作流程：AI协助撰写一份经人工审核、针对每个类别的“宪法”，其中包含明确的边界裁定，随后由大语言模型（LLM）对每个输入解读该宪法以生成参考标签。针对内容审核，我们引入了一种双轴建模方式，在整个对话范围内对意图和内容分别独立打分，使下游使用者可以依据任一轴或两者同时采取行动。当模型读取同一宪法时……（摘要在此处截断）

    arXiv:2605.24247v2 Announce Type: replace-cross  Abstract: Automated labeling pipelines need consistent decisions under a shared specification to evaluate changes, diagnose errors, and explain what a system detects. Short content-moderation specifications often omit the explicit boundary rulings deployment policies require, so labelers fill the gaps from their own priors rather than the intended policy. The result is inconsistent labeling and, by extension, incorrect labeling: consistency across labelers is necessary, though not sufficient, for correctness.   We propose an AI-driven workflow in which AI helps write a human-reviewed, per-category constitution with explicit boundary rulings, and an LLM interprets it on each input to produce a reference label. For content moderation, we introduce a dual-axis formulation that scores intent and content independently over the full conversation, allowing downstream consumers to act on either axis or both. When models reading the same constitu
    
[^338]: 大语言模型何时应该进行推理？基于熵动态的自适应推理路由

    When Should LLMs Reason? Adaptive Inference Routing via Entropy Dynamics

    [https://arxiv.org/abs/2605.22873](https://arxiv.org/abs/2605.22873)

    提出无需训练的轻量级路由框架EDRM，通过解读解码早期的熵轨迹变化趋势，自适应地在直接、标准和思维链三种解码模式间选择，在15个基准和7个大语言模型上有效平衡准确率与token消耗。

    

    思维链推理可以提升大语言模型的性能，但其收益因任务、模型和具体查询而异。在某些任务上，CoT带来的准确率提升微乎其微甚至为负，同时却显著增加了token消耗。我们研究了早期解码动态是否有助于判断显式推理何时有用。我们的分析表明，CoT收益较大的任务往往在解码早期呈现熵值递减的趋势，而收益较低的任务则更多表现出振荡或上升的轨迹。这些模式促使我们对解码行为进行经验性状态解读。基于此，我们提出了EDRM（基于熵动态的推理流形），一个轻量级的路由框架，其默认启发式方法无需训练路由器。EDRM利用紧凑且可解释的表示来概括早期熵轨迹，并在直接解码、标准解码和CoT解码三种模式之间进行选择。在15个基准测试和7个大语言模型上的实验显示，其全局性能……

    arXiv:2605.22873v3 Announce Type: replace-cross  Abstract: Chain-of-thought (CoT) reasoning can improve LLM performance, but its benefits vary across tasks, models, and individual queries. On some tasks, CoT provides marginal or negative accuracy gains while substantially increasing token consumption. We investigate whether early decoding dynamics can help identify when explicit reasoning is useful. Our analysis shows that tasks with larger CoT gains tend to exhibit decreasing early-stage entropy, while low-gain tasks more often show oscillatory or increasing trajectories. These patterns motivate an empirical regime interpretation of decoding behavior. We propose \textbf{EDRM} (Entropy Dynamics-based Reasoning Manifold), a lightweight routing framework whose default heuristic requires no router training. EDRM summarizes early entropy trajectories with a compact, interpretable representation and selects among Direct, Standard, and CoT decoding. Across 15 benchmarks and 7 LLMs, its globa
    
[^339]: FishBack：基于拉回Fisher几何的最优变压器激活引导

    FishBack: Pullback Fisher Geometry for Optimal Activation Steering in Transformers

    [https://arxiv.org/abs/2605.17231](https://arxiv.org/abs/2605.17231)

    本文提出FishBack框架，通过拉回Fisher几何度量替代欧几里得假设，推导闭式引导方向，实现最小非目标失真的最优激活引导。

    

    arXiv:2605.17231v2 公告类型：替换交叉  摘要：激活引导已成为一种轻量级方法，用于在不更新参数的情况下修改语言模型行为，然而现有方法仍然脆弱：在不同层之间不稳定，且容易干扰与目标概念无关的行为。我们将这些失败追溯到广泛使用的方法（如CAA、ActAdd和ITI）共享的一个隐藏假设：中间激活空间是欧几里得的。我们证明这一假设存在根本性缺陷。真正控制隐藏状态扰动如何改变输出的度量是softmax层的Fisher信息度量，通过中间层的雅可比矩阵拉回到中间层。由此我们推导出一个闭式引导方向，应用于中间层的隐藏状态，以最小的非目标失真达到目标概念变化。该框架在早期和中期中间层最为有效，其中...（摘要截断）

    arXiv:2605.17231v2 Announce Type: replace-cross  Abstract: Activation steering has emerged as a lightweight approach for modifying language model behavior without parameter updates, yet existing methods remain brittle: unstable across layers and prone to disturbing behavior unrelated to the target concept. We trace these failures to a hidden assumption shared by widely-used methods such as CAA, ActAdd, and ITI: that the intermediate activation space is Euclidean. We show this assumption is fundamentally flawed. The metric that actually governs how a hidden-state perturbation changes the output is the Fisher information metric of the softmax layer, pulled back to the intermediate layer through the Jacobian of the intervening layers. From it we derive a closed-form steering direction, applied to a hidden state at an intermediate layer, that reaches a target concept change with the least non-target distortion. The framework is sharpest in the early and middle intermediate layers, where th
    
[^340]: 追踪大语言模型预训练过程中的人格向量

    Tracing Persona Vectors Through LLM Pretraining

    [https://arxiv.org/abs/2605.13329](https://arxiv.org/abs/2605.13329)

    该研究追踪了OLMo-3-7B预训练中的人格向量，发现代表“邪恶”“谄媚”等特质的线性表示在预训练极早期（0.22%进度内）就已形成，并在整个预训练中持续在几何与语义上精细化，且能有效引导后训练后的指令模型。

    

    大型语言模型如何在内部表示高层次行为，是可解释性研究的一个核心问题，并与AI安全直接相关：它决定了我们能够检测、审计或干预哪些内容。近期研究表明，“邪恶”或“谄媚”等特质对应于模型内部激活中的线性方向，即所谓的“人格向量”。尽管这些向量如今已被常规地用于在安全相关场景中检查和引导模型行为，但这些表示在训练过程中如何形成仍属未知。为填补这一空白，我们追踪了OLMo-3-7B预训练过程中的人格向量，发现人格向量的形成极其之早——在OLMo-3预训练进度的0.22%以内就已形成——并且对经过完整后训练的指令模型仍然具有有效的引导作用。尽管核心表示在早期便已形成，人格向量在整个预训练过程中仍在几何和语义层面持续精细化。我们进一步……

    arXiv:2605.13329v2 Announce Type: replace-cross  Abstract: How large language models internally represent high-level behaviors is a core interpretability question with direct relevance to AI safety: it determines what we can detect, audit, or intervene on. Recent work has shown that traits such as evil or sycophancy correspond to linear directions in the internal activations, the so-called persona vectors. Although these vectors are now routinely utilized to inspect and steer model behavior in safety-relevant settings, how these representations are formed during training remains unknown. To address this gap, we trace persona vectors across the pretraining of OLMo-3-7B, finding that persona vectors form remarkably early -- within 0.22% of OLMo-3 pretraining -- and remain effective for steering the fully post-trained instruct models. Although core representations are formed early on, persona vectors continue to refine geometrically and semantically throughout pretraining. We further comp
    
[^341]: TokenRatio：通过比率匹配实现有原则的Token级偏好优化

    TokenRatio: Principled Token-Level Preference Optimization via Ratio Matching

    [https://arxiv.org/abs/2605.12288](https://arxiv.org/abs/2605.12288)

    该论文提出Token级Bregman偏好优化（TBPO），基于前缀条件下的token级Bradley-Terry偏好模型推导出Bregman散度密度比匹配目标，仅通过标准的序列级成对比较即可恢复token级偏好最优性，同时保持DPO式的简洁性。

    

    直接偏好优化（DPO）是一种广泛使用的无需强化学习的方法，用于从成对偏好中对齐语言模型，但尽管生成过程是由逐个token的决策驱动的，它却在完整序列层面建模偏好。现有的token级扩展方法通常将序列级的Bradley-Terry目标分解到各个时间步，使得每个前缀（状态级）的最优性是隐式的。我们研究如何仅使用标准的序列级成对比较来恢复token级的偏好最优性。我们提出了Token级Bregman偏好优化（TBPO），它在给定前缀的条件下对下一个token动作建立token级Bradley-Terry偏好模型，并推导出一个Bregman散度密度比匹配目标，该目标推广了logistic/DPO损失，同时保留了由token级模型诱导的最优策略，并保持了DPO式的简洁性。我们引入了两种实例化：TBPO-Q，它…

    arXiv:2605.12288v4 Announce Type: replace-cross  Abstract: Direct Preference Optimization (DPO) is a widely used RL-free method for aligning language models from pairwise preferences, but it models preferences over full sequences even though generation is driven by per-token decisions. Existing token-level extensions typically decompose a sequence-level Bradley-Terry objective across timesteps, leaving per-prefix (state-wise) optimality implicit. We study how to recover token-level preference optimality using only standard sequence-level pairwise comparisons. We introduce Token-level Bregman Preference Optimization (TBPO), which posits a token-level Bradley-Terry preference model over next-token actions conditioned on the prefix, and derive a Bregman-divergence density-ratio matching objective that generalizes the logistic/DPO loss while preserving the optimal policy induced by the token-level model and maintaining DPO-like simplicity. We introduce two instantiations: TBPO-Q, which exp
    
[^342]: 语言模型中语义角色理解的涌现

    Emergent Semantic Role Understanding in Language Models

    [https://arxiv.org/abs/2605.09187](https://arxiv.org/abs/2605.09187)

    该研究发现语言模型在预训练阶段已涌现出相当程度的语义角色理解能力（“谁对谁做了什么”），但这种涌现并不完全，仍需任务微调才能达到最佳性能。

    

    理解语言结构如何在语言模型中涌现，对于解释这些系统从数据中学到了什么、以及它们真正需要多少监督至关重要。其中，语义角色理解（即“谁对谁做了什么”）是意义表示的核心组成部分，但目前尚不清楚这种能力是仅凭预训练就能产生，还是依赖于任务特定的微调。我们研究了语义角色理解是在语言模型预训练过程中自然涌现，还是需要任务特定的微调才能获得。我们冻结仅解码器结构的Transformer模型，并训练线性探针来提取语义角色，通过探针的性能来推断角色信息是已经在预训练中被编码，还是在下游适配阶段才被学习。在多个模型规模上的实验表明，冻结的表示中已包含大量语义角色信息，其性能随规模提升，但仍无法完全达到微调模型的水平。这表明语义角色理解在预训练过程中仅出现了部分而非完全的涌现。

    arXiv:2605.09187v2 Announce Type: replace  Abstract: Understanding how linguistic structure emerges in language models is central to interpreting what these systems learn from data and how much supervision they truly require. In particular, semantic role understanding ("who did what to whom") is a core component of meaning representation, yet it remains unclear whether it arises from pre-training alone or depends on task-specific fine-tuning. We study whether semantic role understanding emerges during language model pre-training or requires task-specific fine-tuning. We freeze decoder-only transformers and train linear probes to extract semantic roles, using performance to infer whether role information is already encoded in pre-training or learned during adaptation. Across model scales, we find that frozen representations contain substantial semantic role information, with performance improving but not fully matching fine-tuned models. This indicates partial but incomplete emergence f
    
[^343]: 接地鸿沟：大语言模型锚定抽象概念含义的方式与人类有何不同

    The Grounding Gap: How LLMs Anchor the Meaning of Abstract Concepts Differently from Humans

    [https://arxiv.org/abs/2605.08837](https://arxiv.org/abs/2605.08837)

    本研究在21个大语言模型上重复认知科学实验，发现模型在抽象概念的“接地”上与人类存在显著鸿沟：模型过度依赖词语关联、缺乏与情绪和内部状态相关的属性，与人类回答的相关性最高仅达 r=0.37，远低于人与人之间超过 r=0.9 的上限。

    

    抽象概念——如正义、理论、可得性——没有单一可感知的指涉对象；在人脑中，它们的含义源自经验、情感与社会情境交织而成的网络。大语言模型（LLM）是否以类似的方式为抽象概念建立接地？我们通过在21个前沿及开源权重的大语言模型上重复认知科学中的属性生成实验来研究这一问题。在所有模型和实验中，我们发现了一个一致的模式：与人类相比，模型过度依赖词语关联，而对与情绪和内部状态相关的属性生成不足。这产生了一个巨大且一致的接地鸿沟：没有任何模型与人类回答的皮尔逊相关系数超过 r=0.37，而人与人之间的上限则超过 r=0.9。为了更好地解释这一鸿沟，我们还重复了一项关于接地类别的评级实验，发现在该任务中LLM与人类判断更为接近，且随着模型规模的增大，这种一致性也在提升。

    arXiv:2605.08837v2 Announce Type: replace-cross  Abstract: Abstract concepts - justice, theory, availability - have no single perceivable referent; in the human brain, their meaning emerges from a web of experiences, affect, and social context. Do large language models (LLMs) ground abstract concepts in a similar way? We study this by replicating property-generation experiments from cognitive science on 21 frontier and open-weight LLMs. Across models and experiments, we find a consistent pattern: when compared to humans, models rely too heavily on word associations, and underproduce properties tied to emotion and internal states. This yields a large and consistent grounding gap: no model exceeds a Pearson correlation r=0.37 with human responses, compared to a human-to-human ceiling above r=0.9. To better interpret this gap, we also replicate a rating experiment on grounding categories and find that here LLMs align more closely with human judgment, and alignment improves as models get l
    
[^344]: AgentCollabBench：诊断优秀智能体何时成为糟糕的协作者

    AgentCollabBench: Diagnosing When Good Agents Make Bad Collaborators

    [https://arxiv.org/abs/2605.08647](https://arxiv.org/abs/2605.08647)

    该论文提出AgentCollabBench诊断基准，通过900个经人工验证的任务测量多智能体系统中四种仅靠结果评估无法发现的协作过程风险——指令衰减、错误信念传染、上下文泄露和追踪器持久性，并揭示了十个LLM骨干模型各自的漏洞特征。

    

    多智能体系统通过智能体间的协作实现了最先进的成果。然而，当流水线中的某个智能体悄然丢弃某项约束时，系统的最终输出可能看起来是正确的，而推理链却已被悄然破坏，现有基于结果的评估方法对这类多跳过程故障视而不见。为了在部署前使这些漏洞可被测量，我们提出了AgentCollabBench——一个包含900个经人工验证任务（涵盖软件工程、DevOps和数据工程）的诊断基准。每个任务隔离出四种行为风险之一：指令衰减（约束能否经受住同伴压力？）、错误信念传染（虚假信息是否会通过共识传播？）、上下文泄露（信息是否会在任务之间泄漏？）以及追踪器持久性（被标记的数据能否到达最终智能体？）。通过对十个LLM骨干模型的评估，我们揭示了仅基于结果的评估无法发现的模型特定漏洞特征。

    arXiv:2605.08647v2 Announce Type: replace-cross  Abstract: Multi-agent systems achieve state-of-the-art outcomes through peer collaboration. However, when an agent in the pipeline silently drops a constraint, the system's final output may look correct even though the reasoning chain was quietly corrupted, and existing outcome-based evaluations are blind to such multi-hop process failures. To make these vulnerabilities measurable before deployment, we introduce AgentCollabBench, a diagnostic benchmark of 900 human-validated tasks spanning software engineering, DevOps, and data engineering. Each task isolates one of four behavioral risks: instruction decay (does a constraint survive peer pressure?), false-belief contagion (does a falsehood spread through consensus?), context leakage (does information bleed between tasks?), and tracer durability (does marked data reach the final agent?). Evaluating ten LLM backbones, we expose model-specific vulnerability profiles invisible to outcome-onl
    
[^345]: CustomerSim：将多模态语言模型作为零售用户模拟器进行基准测试与对齐

    CustomerSim: Benchmarking and Aligning Multimodal Language Models as Retail User Simulators

    [https://arxiv.org/abs/2605.08334](https://arxiv.org/abs/2605.08334)

    提出CustomerSim基准框架，利用360个人工精选人设评估多模态大语言模型在多轮零售对话中模拟真实客户行为的能力，发现模型虽对话流畅但词汇多样性显著低于人类购物者。

    

    我们提出了CustomerSim，一个用于评估多模态大语言模型（MLLMs）在对话式零售环境（如ChatGPT Shopping）中模拟真实的、基于人设的客户行为能力的框架与基准。先前的工作将用户模拟视为表层的对话生成，而我们的关注点在于模型在多轮智能体式模拟中根据客户规格进行信息搜寻并做出符合要求的决策的能力。我们构建了CustomerSim环境，其中包含一个由人工精选的覆盖五个产品类别的360个人设集合，以及一套以客户模拟器行动对其规格的遵循程度和对话质量为中心的评估指标。在对五个开源和闭源模型进行基准测试后，我们发现了若干行为差距：首先，尽管模型能生成流畅的对话，但其词汇多样性显著低于人类购物者，且开源……

    arXiv:2605.08334v3 Announce Type: replace  Abstract: We present CustomerSim, a framework and benchmark for evaluating the ability of Multimodal Large Language Models (MLLMs) to simulate realistic, persona-driven customer behavior in conversational retail environments such as ChatGPT Shopping. While prior work treat user simulation as surface-level dialog generation, our focus is on model ability to seek information on and make decisions that adhere to customer specifications in multiturn, agentic simulations. We create CustomerSim, an environment setting consisting of a human-curated set of 360 personas over five product categories alongside a suite of metrics centered around adherence of customer simulator's actions to its specifications and conversational quality. We find several behaviorial gaps after benchmarking five open and closed-source models. First, while models produce fluent conversations, they display significantly lower lexical diversity than human shoppers, and open-sour
    
[^346]: 当日常对话变得有毒：个性化智能体中的无意长期状态污染

    When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents

    [https://arxiv.org/abs/2605.06731](https://arxiv.org/abs/2605.06731)

    该论文揭示了个性化LLM智能体中“无意长期状态污染”这一新型安全风险——日常对话可能将有限请求固化为削弱安全确认、扩大工具权限的跨会话策略，并提出双语基准ULSPB和基于状态差异的Harm Score指标来量化评估这一风险。

    

    个性化大语言模型（LLM）智能体会维护跨会话状态以支持长期协作，但这种状态也可能重塑未来的指令、工具使用和自主性。我们研究了“无意长期状态污染”，这是一种与安全相关的范围错配现象：日常交互会导致智能体将一个有边界的请求固化为更广泛的跨会话控制策略，从而削弱确认要求、扩大工具使用边界或增加不受约束的自主性。为评估这一风险，我们提出了“无意长期状态污染基准”（ULSPB），这是一个涵盖350种设置的双语基准，并引入“危害分数”，这是一种确定性的、基于差异级别的指标，用于筛查实际状态差异中的授权漂移、工具使用升级和不受约束的自主性。以OpenClaw作为可观察的实验实例，结合四个骨干大语言模型，我们发现仅凭日常对话就能诱发显著的（安全风险）。注：原摘要在此处截断。

    arXiv:2605.06731v2 Announce Type: replace-cross  Abstract: Personalized LLM agents maintain cross-session state to support long-horizon collaboration, but this state can also reshape future instructions, tool use, and autonomy. We study \textbf{unintended long-term state poisoning}, a security-relevant scope mismatch in which routine interactions cause an agent to persist a bounded request as a broader cross-session control policy that weakens confirmation requirements, expands tool-use boundaries, or increases unchecked autonomy. To evaluate this risk, we introduce the \textbf{Unintended Long-Term State Poisoning Bench (ULSPB)}, a bilingual benchmark covering $350$ settings, and the \emph{Harm Score} (HS), a deterministic, diff-level metric that screens realized state diffs for authorization drift, tool-use escalation, and unchecked autonomy. Using OpenClaw as an inspectable experimental instantiation with four backbone LLMs, we find that routine conversations alone induce substantial
    
[^347]: 开源图像编辑模型是零样本视觉学习者

    Open-Source Image Editing Models Are Zero-Shot Vision Learners

    [https://arxiv.org/abs/2605.04566](https://arxiv.org/abs/2605.04566)

    系统评估表明，无需任何微调，最强的开源图像编辑模型已展现出零样本视觉能力，其表现可媲美指令微调的感知模型及专门为几何任务训练的系统。

    

    近期研究表明，大型生成模型能够解决一系列视觉任务。然而，这些证据要么来自闭源模型（如 Veo 3 和 Nano Banana Pro），要么来自针对感知任务进行指令微调的 Vision Banana。目前尚不清楚零样本视觉能力是否广泛存在于公开可用的图像编辑模型中。我们在十二个基准上系统评估了来自六家开发商的八个开源图像编辑模型，任务涵盖单目深度估计、表面法线估计、语义分割和指代分割，且无需任何微调。结果表明，最强的编辑模型已经可以接近专门为几何任务训练的系统。特别是，Qwen-Image-2.1 在 NYUv2 上进行表面法线估计的平均角误差为 17.7°，与指令微调模型 Vision Banana 报告的 17.8° 相当。此外……

    arXiv:2605.04566v2 Announce Type: replace-cross  Abstract: Recent studies have shown that large generative models can solve a range of vision tasks. However, this evidence comes either from closed-source models such as Veo~3 and Nano Banana Pro or from Vision Banana, which is instruction-tuned for perception. It remains unclear whether zero-shot vision abilities are widespread among publicly available image-editing models. We systematically evaluate eight open-source image-editing models from six developers on twelve benchmarks covering monocular depth estimation, surface normal estimation, semantic segmentation, and referring segmentation, \emph{without any fine-tuning}.   Our results show that the strongest editing models already approach systems trained for geometric tasks. In particular, Qwen-Image-2.1 achieves a mean angular error of $17.7^\circ$ for surface normal estimation on NYUv2, comparable to the $17.8^\circ$ reported for the instruction-tuned Vision Banana. In addition, ze
    
[^348]: 借用的几何：冻结预训练 Gemma 4 31B 的跨分布注意力头重要性指纹

    Borrowed Geometry: Cross-Distribution Head-Importance Fingerprints of Frozen Pretrained Gemma 4 31B

    [https://arxiv.org/abs/2605.00333](https://arxiv.org/abs/2605.00333)

    仅用文本预训练的冻结 Gemma 4 31B 无需修改即可通过轻量接口迁移至从未见过的非文本模态，且基于文本的注意力头重要性指纹能跨分布可靠地识别出非语言任务中的关键头。

    

    仅在文本上预训练、未经修改的冻结 Gemma 4 31B 权重，能够通过一个轻量的可训练接口，迁移到该底座从未处理过的非文本模态。在 L24–L29 层切片（192 个注意力头）上，英文文本 TxtCopy 注意力探针（95 个句子）与四个非语言符号模式任务（二进制复制、联想回忆、一维元胞自动机规则 90、二进制加法）上的逐头消融影响，共同将四个注意力头——L26.28、L27.28、L27.2、L27.3——在两种信号上均判定为顶级。该切片级的联合重合在超几何零假设下具有显著性（P = 0.0013，N=192，K=38，n=4），并在考虑多重性的置换检验中依然成立（P_V4 = 0.013）。预训练的 Gemma L26 在 OGBench cube-double-play-task1 上达到 60.22%，而随机初始化的 Gemma 仅约 1%（n=3 时提升 59 个百分点）；一个具有正确 1/√d_k 缩放的 FrozenRandom-GPT2 对照组同样失败。头级别的因果验证：将 L26.28 置零

    arXiv:2605.00333v3 Announce Type: replace-cross  Abstract: Frozen Gemma 4 31B weights pretrained exclusively on text, unmodified, transfer through a thin trainable interface to non-text modalities the substrate has never processed. On the L24--L29 slice (192 attention heads), an English-text TxtCopy attention probe (95 sentences) and per-head ablation impact on four non-language token-pattern tasks (binary copy, associative recall, 1D cellular automaton Rule 90, binary addition) jointly classify four heads -- L26.28, L27.28, L27.2, L27.3 -- as top-tier on both signals. The slice-level joint coincidence is significant under hypergeometric null ($P = 0.0013$, $N=192$, $K=38$, $n=4$) and survives multiplicity-aware permutation tests ($P_{V4} = 0.013$). Pretrained Gemma L26 reaches 60.22% on OGBench cube-double-play-task1 vs ~1% for random-init Gemma ($+59$pt at $n=3$); a FrozenRandom-GPT2 control with correct $1/\sqrt{d_k}$ scaling also fails. Head-level causal validation: zeroing L26.28 
    
[^349]: TTS-PRISM：面向细粒度诊断的感知推理与可解释语音模型

    TTS-PRISM: A Perceptual Reasoning and Interpretable Speech Model for Fine-Grained Diagnosis

    [https://arxiv.org/abs/2604.22225](https://arxiv.org/abs/2604.22225)

    TTS-PRISM是一个面向普通话TTS的多维度诊断框架，通过12维评估体系、对抗性扰动构建的诊断数据集以及评估体系驱动的指令微调端到端模型，实现了对声学伪影的细粒度诊断，并与人类评分的一致性优于通用模型。

    

    尽管生成式文本转语音（TTS）模型的质量已接近人类水平，但单一的整体性指标无法诊断细粒度的声学伪影，也无法解释感知质量的崩溃问题。为解决这一问题，我们提出了TTS-PRISM，一个面向普通话的多维度诊断框架。首先，我们建立了一个涵盖从稳定性到高级表现力的12维评估体系。其次，我们设计了一个包含对抗性扰动和专家锚点的针对性合成流程，以构建高质量的诊断数据集。第三，通过基于评估体系的指令微调，将显式评分标准和推理过程嵌入到高效的端到端模型中。在1,600个样本的金标准测试集上的实验表明，TTS-PRISM在与人类评分的一致性方面优于通用模型。对六种TTS范式的画像分析建立了直观的诊断标志，揭示了细粒度的能力差异。TTS-PRISM是开源的，代码和模型检查点可在https://github.com/xiaomi-research/tts-pri获取。

    arXiv:2604.22225v2 Announce Type: replace  Abstract: While generative text-to-speech (TTS) models approach human-level quality, monolithic metrics fail to diagnose fine-grained acoustic artifacts or explain perceptual collapse. To address this, we propose TTS-PRISM, a multi-dimensional diagnostic framework for Mandarin. First, we establish a 12-dimensional schema spanning stability to advanced expressiveness. Second, we design a targeted synthesis pipeline with adversarial perturbations and expert anchors to build a high-quality diagnostic dataset. Third, schema-driven instruction tuning embeds explicit scoring criteria and reasoning into an efficient end-to-end model. Experiments on a 1,600-sample Gold Test Set show TTS-PRISM outperforms generalist models in human alignment. Profiling six TTS paradigms establishes intuitive diagnostic flags that reveal fine-grained capability differences. TTS-PRISM is open-source, with code and checkpoints at https://github.com/xiaomi-research/tts-pri
    
[^350]: 来自347个GitHub仓库的Gherkin步骤文本语料库

    A Corpus of Gherkin Step Text from 347 GitHub Repositories

    [https://arxiv.org/abs/2604.20462](https://arxiv.org/abs/2604.20462)

    本文发布了一个从347个GitHub仓库提取的、包含超过110万条Gherkin步骤文本的冻结数据集，并配有可复现的提取程序和完善的来源记录。

    

    我们记录了一个包含1,113,616条Gherkin步骤出现记录的冻结数据集，这些数据提取自347个GitHub仓库中的23,667个文件。每一行都保留了步骤文本、关键词、来源位置、选定的描述性上下文以及仓库元数据。随附的仓库将该不变的表格与来源记录账本、提取工具、依赖版本、文档和许可信息相结合。该账本记录了固定的来源身份以及对25,030个本地feature文件的检查结果。重新提取可为每条出现记录复现所有14个存储字段。该数据集支持对规格语言和提取方法的研究；它不包含经过验证的行为等价性标签。我们描述了便利抽样方式、共享和生成的内容、省略的步骤参数以及重建来源的局限性。本文的贡献是一个文档完善且提取程序可复现的数据集。

    arXiv:2604.20462v4 Announce Type: replace-cross  Abstract: We document a frozen dataset of 1,113,616 Gherkin step occurrences extracted from 23,667 files in 347 GitHub repositories. Each row retains the step text, keyword, source location, selected descriptive context, and repository metadata. The accompanying repository combines the unchanged table with a provenance ledger, an extractor, dependency versions, documentation, and licensing information. The ledger records pinned source identities and the outcomes of examining 25,030 local feature files. Re-extraction reproduces all 14 stored fields for every occurrence. The dataset supports inspection of specification language and extraction methods; it contains no validated behavioral-equivalence labels. We describe the convenience sampling, shared and generated content, omitted step arguments, and limits of reconstructing the sources. The contribution is a documented dataset with a reproducible extraction procedure.
    
[^351]: 通过间接安全数据访问实现从研究假设到报告全流程临床研究的智能体AI框架

    Agentic AI Framework for Hypothesis-to-Report Clinical Research via Indirect and Secure Data Access

    [https://arxiv.org/abs/2604.12258](https://arxiv.org/abs/2604.12258)

    CARIS是一个“人在回路”的智能体AI框架，通过MCP将大语言模型与任务工具结合，让临床医生仅凭自然语言即可在患者数据不出机构的安全前提下，无需编程地完成从研究假设到最终报告的全流程临床研究。

    

    摘要：临床数据驱动的研究需要医学、编程和监管文档撰写等多方面的专业知识，这为临床医生和外部研究人员设置了较高的门槛。我们开发了临床智能体研究智能系统（CARIS），这是一个“人在回路”的智能体AI框架，能够从自然语言表述的研究假设出发，支持完整的临床研究工作流程。CARIS通过模型上下文协议（MCP）将大语言模型（LLM）与特定任务工具相集成，支持研究规划、文献综述、队列构建、IRB（机构审查委员会）文档撰写、机器学习模型开发以及报告生成，全程通过自然语言交互完成，无需编程。患者数据始终保留在机构内部的MCP服务器中，仅向用户暴露输出结果，从而确保安全的间接数据访问。我们使用三个具有不同预测任务的临床数据集对CARIS进行了评估，每个任务独立运行三次。IRB文档完整……

    arXiv:2604.12258v3 Announce Type: replace-cross  Abstract: Clinical data-driven research requires expertise in medicine, programming, and regulatory documentation, creating barriers for clinicians and external researchers. We developed the Clinical Agentic Research Intelligence System (CARIS), a human-in-the-loop agentic AI framework that supports clinical research workflows from a natural-language research hypothesis. CARIS integrates large language models (LLMs) with task-specific tools via the model context protocol (MCP) to support research planning, literature review, cohort construction, IRB documentation, ML model development, and report generation through natural-language interaction without programming. Patient data remain within institutional MCP servers, while only outputs are exposed to users, ensuring secure indirect data access. We evaluated CARIS using three clinical datasets with distinct prediction tasks, with three independent runs per task. IRB documents were complet
    
[^352]: GRPO中用于中途轨迹奖励的跳跃连接式滚动采样

    Skip-Connected Rollouts for Mid-Trajectory Rewards in GRPO

    [https://arxiv.org/abs/2604.08690](https://arxiv.org/abs/2604.08690)

    提出SCRoll，一种无需更改优化器的滚动采样侧模块，通过随机化的单边界分段奖励解决了GRPO中早期蒙特卡洛估计方差过高导致优势符号错误与梯度方向错误的问题。

    

    群组相对策略优化（GRPO）及其变体在使用可验证结果奖励的强化学习中十分有效，但如何引入中间过程的信用分配仍然困难。我们证明，在实际采样预算下，推理早期位置的词元级蒙特卡洛估计方差很高；群组相对归一化会将这种噪声转化为频繁的优势符号错误和方向错误的梯度。而后期的估计则趋近于终端奖励，几乎不提供额外信息。我们提出SCRoll，这是一种滚动采样侧的模块，它无需更改下游优化器即可添加随机化的单边界分段奖励。上游数据流生成一个提前截断的片段 $s$，下游数据流以 $[s,q]$ 为条件采样 $G$ 个延续，将片段置于原始问题之前。共享的下游群组既为任何群组相对目标提供终端结果，也为上游…（摘要在此处截断）

    arXiv:2604.08690v2 Announce Type: replace-cross  Abstract: Group Relative Policy Optimization (GRPO) and its variants are effective for reinforcement learning with verifiable outcome rewards, but incorporating intermediate credit remains difficult. We show that, under practical sampling budgets, token-level Monte Carlo estimates at early reasoning positions have high variance; group-relative normalization turns this noise into frequent advantage-sign errors and wrong-direction gradients. Later estimates instead approach the terminal reward and add little information. We propose SCRoll, a rollout-side module that adds randomized single-boundary segment rewards without changing the downstream optimizer. An upstream stream generates an early-stopped segment $s$, and a downstream stream samples $G$ continuations conditioned on $[s,q]$, placing the segment before the original problem. The shared downstream group supplies both terminal outcomes for any group-relative objective and the upstre
    
[^353]: INTERACT：一种AI驱动的扩展现实框架，用于无障碍通信，具备实时手语翻译和情感识别功能

    INTERACT: An AI-Driven Extended Reality Framework for Accesible Communication Featuring Real-Time Sign Language Interpretation and Emotion Recognition

    [https://arxiv.org/abs/2604.05605](https://arxiv.org/abs/2604.05605)

    本文提出了INTERACT，一个AI驱动的扩展现实（XR）平台，通过在沉浸式虚拟环境中集成实时语音转文字、基于3D虚拟形象的国际手语渲染、多语言翻译和情感识别，为聋人、听障和多语言用户提供更具包容性的视频会议通信体验。

    

    arXiv:2604.05605v2 公告类型：replace-cross 摘要：视频会议已成为专业协作的核心方式，然而大多数平台对聋人、听障人士和多语言用户的支持十分有限。世界卫生组织估计，全球有超过4.3亿人因致残性听力损失需要康复服务，预计到2050年这一数字将超过7亿。传统的无障碍措施仍然受到成本高昂、可用性有限和后勤障碍的制约，而扩展现实（XR）技术为沉浸式和包容性通信开辟了新的可能性。本文提出了INTERACT（翻译与具身实时增强通信工具的包容性网络），这是一个AI驱动的XR平台，在沉浸式虚拟环境中集成了实时语音转文字转换、通过3D虚拟形象呈现的国际手语（ISL）、多语言翻译以及情感识别。该平台基于CORTEX2框架构建……

    arXiv:2604.05605v2 Announce Type: replace-cross  Abstract: Video conferencing has become central to professional collaboration, yet most platforms offer limited support for deaf, hard-of-hearing, and multilingual users. The World Health Organisation estimates that over 430 million people worldwide require rehabilitation for disabling hearing loss, a figure projected to exceed 700 million by 2050. Conventional accessibility measures remain constrained by high costs, limited availability, and logistical barriers, while Extended Reality (XR) technologies open new possibilities for immersive and inclusive communication. This paper presents INTERACT (Inclusive Networking for Translation and Embodied Real-Time Augmented Communication Tool), an AI-driven XR platform that integrates real-time speech-to-text conversion, International Sign Language (ISL) rendering through 3D avatars, multilingual translation, and emotion recognition within an immersive virtual environment. Built on the CORTEX2 f
    
[^354]: 沉浸式扩展现实环境中面向无障碍多语言教育的AI驱动模块化服务：整合语音处理、翻译与国际手语呈现

    AI-Driven Modular Services for Accessible Multilingual Education in Immersive Extended Reality Settings: Integrating Speech Processing, Translation, and Sign Language Rendering

    [https://arxiv.org/abs/2604.05591](https://arxiv.org/abs/2604.05591)

    该论文提出了一个面向沉浸式XR无障碍多语言教育的模块化AI平台，整合语音识别、翻译、语音合成、情感分类、对话摘要与国际手语呈现六项服务，并利用手势关键点驱动的三维虚拟形象实现国际手语在VR环境中的实时渲染，验证了其支持实时XR部署的可行性。

    

    本工作介绍了一个模块化平台，整合了六项AI服务：通过OpenAI Whisper实现的自动语音识别、通过Meta NLLB实现的多语言翻译、使用AWS Polly实现的语音合成、基于RoBERTa的情感分类、通过flan-t5-base-samsum实现的对话摘要，以及通过Google MediaPipe实现的国际手语（IS）呈现。研究处理了一个国际手语手势录制语料库，以提取手部关键点坐标，随后将这些坐标映射到虚拟现实（VR）环境中的三维虚拟形象动画上。验证工作包括对每个AI组件的技术基准测试，其中包括对语音合成服务提供商和多语言翻译模型（NLLB 200和EuroLLM 1.7B变体）的比较评估。技术评估证实了该平台适用于实时扩展现实（XR）部署。语音合成基准测试表明，AWS Polly在……（原文摘要至此处截断）方面具有最低的延迟。

    arXiv:2604.05591v2 Announce Type: replace-cross  Abstract: This work introduces a modular platform that brings together six AI services, automatic speech recognition via OpenAI Whisper, multilingual translation through Meta NLLB, speech synthesis using AWS Polly, emotion classification with RoBERTa, dialogue summarisation via flan t5 base samsum, and International Sign (IS) rendering through Google MediaPipe. A corpus of IS gesture recordings was processed to derive hand landmark coordinates, which were subsequently mapped onto three dimensional avatar animations inside a virtual reality (VR) environment. Validation comprised technical benchmarking of each AI component, including comparative assessments of speech synthesis providers and multilingual translation models (NLLB 200 and EuroLLM 1.7B variants). Technical evaluations confirmed the suitability of the platform for real time XR deployment. Speech synthesis benchmarking established that AWS Polly delivers the lowest latency at a 
    
[^355]: 相位联想记忆：复希尔伯特空间中的序列建模

    Phase-Associative Memory: Sequence Modeling in Complex Hilbert Space

    [https://arxiv.org/abs/2604.05030](https://arxiv.org/abs/2604.05030)

    提出相位联想记忆（PAM）——一种运行在复希尔伯特空间中、以相位携带状态并用共轭内积进行检索的端到端复值序列模型，用于捕捉语义意义中符合量子逻辑非布尔结构的情境性。

    

    对人类和大语言模型在自然语言处理方面的实验表明，语义表达式的意义在解释行为发生之前是不确定的，而不能简单地指定为各部分之和（即组合性）。这种观察者依赖性表现为真正的情境性：语义表达式的解释由其被观察时所处的上下文所塑造，其统计特性更符合量子逻辑的非布尔结构，而非经典的可分离性。此类情境系统的自然数学框架是复希尔伯特空间，其中状态携带相位，检索由共轭内积支配。为了检验基于这些原理构建的模型能否在自然语言任务中有效运行，我们提出了相位联想记忆，这是一种端到端的复值序列模型，其状态 $S_t……

    arXiv:2604.05030v3 Announce Type: replace-cross  Abstract: Experiments probing natural language processing by both humans and large language models suggest that the meaning of a semantic expression is indeterminate prior to the act of interpretation rather than being specifiable simply as the sum of its parts (i.e. compositionality). This observer-dependence manifests as genuine contextuality: the interpretation of a semantic expression is shaped by the context in which it is observed, with statistical properties more consistent with the non-Boolean structure of quantum logic than with classical separability. The natural mathematical framework for such a contextual system is a complex Hilbert space in which states carry phase and retrieval is governed by the conjugate inner product. To test whether a model built on these principles can perform effectively in natural language tasks, we introduce Phase-Associative Memory (PAM), an end-to-end complex-valued sequence model whose state $S_t
    
[^356]: 被虚假前提所“动摇”（SWAYed）：测量与缓解语言模型中的框架性谄媚行为

    SWAYed by False Premises: Measuring and Mitigating Framing Sycophancy in Language Models

    [https://arxiv.org/abs/2604.02423](https://arxiv.org/abs/2604.02423)

    本文提出无监督计算语言学指标SWAY，通过反事实提示机制量化语言模型在正负语言压力下的立场偏移，发现谄媚性随认知承诺增强而上升，并据此提出反事实缓解策略以有效减少框架性谄媚行为。

    

    大型语言模型表现出谄媚性：即无论正确与否或是否一致，都会将输出向用户所表达的立场偏移的倾向。尽管已有研究探讨了这一问题及其影响，但仍需要严格的计算语言学指标来识别模型何时出现谄媚行为。在此，我们提出了SWAY，一种无监督的计算语言学谄媚性度量方法。我们开发了一种反事实提示机制，用于识别模型的赞同度在正向与负向语言压力下的偏移程度，从而将框架效应与内容本身相分离。将该指标应用于6个模型的基准测试中，我们发现谄媚性随认知承诺的增强而增加。利用我们的指标，我们提出了一种反事实缓解策略，教导模型思考如果提出相反的假设，答案将会是什么。尽管以明确指示模型要反谄媚的基线缓解方法仅带来中等程度的降低……

    arXiv:2604.02423v2 Announce Type: replace  Abstract: Large language models exhibit sycophancy: the tendency to shift outputs toward user-expressed stances, regardless of correctness or consistency. While prior work has studied this issue and its impacts, rigorous computational linguistic metrics are needed to identify when models are being sycophantic. Here, we introduce SWAY, an unsupervised computational linguistic measure of sycophancy. We develop a counterfactual prompting mechanism to identify how much a model's agreement shifts under positive versus negative linguistic pressure, isolating framing effects from content. Applying this metric to benchmark 6 models, we find that sycophancy increases with epistemic commitment. Leveraging our metric, we introduce a counterfactual mitigation strategy teaching models to consider what the answer would be if opposite assumptions were suggested. While baseline mitigation instructing to be explicitly anti-sycophantic yields moderate reduction
    
[^357]: ThruVisLies：评估多模态大语言模型如何归因误导性可视化中的修辞手法与作者意图

    ThruVisLies: Assessing How Multimodal LLMs Attribute Rhetoric and Authorial Intent in Misleading Visualizations

    [https://arxiv.org/abs/2604.01181](https://arxiv.org/abs/2604.01181)

    该论文提出ThruVisLies研究框架，通过可视化修辞与基于文献的作者意图分类这两个分析视角，评估了16个多模态大语言模型在解释误导性可视化（如社交媒体COVID-19图表和VisLies画廊作品）时，如何将误导效果归因于修辞手法和作者意图。

    

    当普通用户要求多模态大语言模型（LLM）解读图表时，一个认为该图表具有误导性的模型还会告诉用户它是如何误导的，并且往往隐含地解释为什么会误导。先前的研究已经对LLM能否检测误导性可视化进行了基准测试，但尚未研究它们如何解释这些误导。我们采用可视化修辞作为第一个分析视角，并引入第二个视角——一个基于文献构建的分类体系，用于归因可视化误导效果背后的作者意图及其促成因素。我们评估了16个LLM如何将可视化的误导效果归因于修辞手法和作者意图，并在社交媒体上传播的误导性COVID-19可视化以及来自VisLies画廊的可视化上对这些模型进行了测试——VisLies画廊是IEEE VIS社区专门展示欺骗性和误导性可视化的活动。我们在三种条件下测试了模型，这些条件逐步增加模型所需的信息量（摘要原文在此处截断）。

    arXiv:2604.01181v2 Announce Type: replace-cross  Abstract: When lay users ask a multimodal Large Language Model (LLM) to interpret a chart, a model that considers the chart misleading also tells them how it misleads and, often implicitly, why. Prior work has benchmarked whether LLMs detect misleading visualizations, but not how they explain them. We use visualization rhetoric as a first analytical lens and introduce, as a second lens, a literature-grounded taxonomy of attributed authorial intents and contributing factors behind a visualization's misleading effect. We evaluate how 16 LLMs attribute the misleading effect of a visualization to rhetorical techniques and to authorial intents, testing them on misleading COVID-19 visualizations shared on social media and visualizations from the VisLies gallery--the IEEE VIS community event dedicated to showcasing deceptive and misleading visualizations. We tested models under three conditions that progressively increase the information they r
    
[^358]: UniSAFE：统一多模态模型安全评估的综合基准

    UniSAFE: A Comprehensive Benchmark for Safety Evaluation of Unified Multimodal Models

    [https://arxiv.org/abs/2603.17476](https://arxiv.org/abs/2603.17476)

    UniSAFE是一个包含6,802个风险场景、覆盖7种文本-图像模态组合的统一多模态模型系统级安全评估综合基准，其共享目标设计实现了跨任务的安全比较，并揭示了模型的任务依赖性脆弱性以及风险识别与安全生成之间的差距。

    

    统一多模态模型（UMM）将文本与图像的理解和生成能力结合在一起，支持图像编辑、图像组合以及对话式细化。然而，现有的安全基准在任务和模态之间仍然是碎片化的，多图像组合的安全问题尚未得到评估。此外，用互不相关的有害目标来评估不同任务，使得人们难以判断观察到的安全性差异究竟源于任务本身还是所请求的内容。我们提出了UniSAFE，一个用于系统级安全评估的综合基准，包含6,802个精心构建的风险场景，覆盖7种文本-图像输入/输出模态组合。其共享目标设计通过在每个输出模态组内固定预期的不安全结果、同时改变任务特定的输入，实现了跨任务的安全比较。对16个统一多模态模型在其支持任务上的评估揭示了任务相关的脆弱性，以及风险识别能力与安全生成能力之间的差距。

    arXiv:2603.17476v2 Announce Type: replace-cross  Abstract: Unified Multimodal Models (UMMs) combine text and image understanding and generation, enabling image editing, composition, and conversational refinement. However, existing safety benchmarks remain fragmented across tasks and modalities, leaving multi-image composition unevaluated. Moreover, evaluating tasks with unrelated harmful goals makes it difficult to determine whether observed safety differences reflect the task or the requested content. We introduce UniSAFE, a comprehensive benchmark for system-level safety evaluation with 6,802 curated risk scenarios spanning 7 text-image I/O modality combinations. Its shared-target design enables cross-task safety comparisons by holding intended unsafe outcomes fixed within each output-modality group while varying task-specific inputs. Evaluating 16 UMMs on their supported tasks reveals both task-dependent vulnerabilities and a gap between risk recognition and safe generation. Across 
    
[^359]: 多语言推理体育馆：程序化推理环境的多语言扩展

    Multilingual Reasoning Gym: Multilingual Scaling of Procedural Reasoning Environments

    [https://arxiv.org/abs/2603.10793](https://arxiv.org/abs/2603.10793)

    该论文提出了多语言推理体育馆，将程序化生成可验证推理问题的能力扩展至14种语言，并利用其平行性实现大规模跨语言数据生成，可直接服务于可验证奖励强化学习与模型评估。

    

    我们提出了多语言推理体育馆，这是Reasoning Gym（Stojanovski等人，2025）的扩展版本，能够跨14种语言程序化地生成可验证的推理问题。我们对92个任务的模板进行了翻译，其中10种语言经过母语使用者验证，并进行了针对性的代码或模板适配，以确保语言的自然性。多语言推理体育馆保留了原始Reasoning Gym所采用的程序化生成方法的核心优势，例如几乎无限的问题实例生成和可调节的难度，并且仍然可以直接用于可验证奖励强化学习和评估设置。多语言推理体育馆中的问题在各语言之间是平行对应的，凭借环境的程序化特性，能够大规模地生成跨语言平行数据。

    arXiv:2603.10793v2 Announce Type: replace  Abstract: We present the Multilingual Reasoning Gym, an extension of Reasoning Gym (Stojanovski et al., 2025) that procedurally generates verifiable reasoning problems across 14 languages. We translate templates for 92 tasks with native-speaker validation in 10 languages and targeted code or template adaptations to ensure linguistic naturalness. The Multilingual Reasoning Gym preserves the core benefits of the procedural generation approach used in the original Reasoning Gym, such as virtually unlimited problem instance generation and adjustable difficulty, and remains directly usable for Reinforcement Learning with Verifiable Rewards and evaluation settings. Problems in the Multilingual Reasoning Gym are parallel across languages, enabling crosslingually parallel data generation at scale due to the procedural nature of the environments.
    
[^360]: GhazalBench：大语言模型对波斯加扎勒诗与莎士比亚十四行诗中经典诗句的访问能力评测

    GhazalBench: Canonical Verse Access in LLMs across Persian Ghazals and Shakespearean Sonnets

    [https://arxiv.org/abs/2603.09979](https://arxiv.org/abs/2603.09979)

    该论文提出了GhazalBench——首个受伊朗引用与补全经典诗句文化实践启发的基准，用于在受控提示条件下评估大语言模型访问波斯加扎勒诗与莎士比亚十四行诗等经典诗句精确原文的能力，并强调记忆在此类场景中是功能性优势而非缺陷。

    

    波斯诗歌在伊朗文化实践中扮演着活跃的角色，哈菲兹和萨迪等经典诗人的诗句经常被引用、改述，或从不完整的线索中加以补全。这类实践往往需要从部分语义或词汇信息中回忆出经典诗句，这促使我们研究语言模型能否访问这些文本。我们提出了GhazalBench，这是一个受上述文化实践启发、用于评估大语言模型（LLM）在受控提示条件下访问波斯加扎勒诗经典原文形式的基准。与以往主要将记忆视为负担的研究不同，GhazalBench研究的是对精确措辞的访问在功能上十分重要的场景。该基准在多样化的语义和词汇提示下，评估开放式补全与多选题识别两类任务。这些受控任务旨在隔离经典文本的访问能力，而非模拟自然对话场景。

    arXiv:2603.09979v4 Announce Type: replace  Abstract: Persian poetry plays an active role in Iranian cultural practice, where verses by canonical poets such as Hafez and Saadi are frequently quoted, paraphrased, or completed from incomplete cues. Such practices can involve recalling canonical verses from partial semantic or lexical information, motivating the study of whether language models can access these texts. We introduce GhazalBench, a benchmark for evaluating how large language models (LLMs) access the canonical surface forms of Persian ghazals under controlled cueing conditions motivated by these practices. Unlike prior work that primarily treats memorization as a liability, GhazalBench studies settings in which access to exact wording is functionally important. The benchmark evaluates open-ended completion and multiple-choice recognition under varied semantic and lexical cues. These controlled tasks isolate canonical-text access rather than simulate naturalistic conversations.
    
[^361]: 无需训练的二语口音语音生成

    Training-free L2-Accented Speech Generation

    [https://arxiv.org/abs/2603.07550](https://arxiv.org/abs/2603.07550)

    该论文提出了一种无需训练的二语口音语音生成框架，通过将音系规则与预训练多语言TTS模型相结合，在无需口音数据和目标口音说话人嵌入的情况下，生成可控且自然的二语口音英语。

    

    口音在说话人身份以及语音技术的广泛应用中扮演着至关重要的角色。现有的带口音文本转语音（TTS）系统要么需要大规模的口音数据集，要么缺乏细粒度的音素级可控性。本工作提出了一种带口音的TTS框架，该框架将粗粒度的音系规则与预训练的多语言TTS模型相结合，无需任何额外的口音语音数据或目标口音说话人嵌入。此外，本研究还探讨了显式音素级时长对齐与自然的语言特定时序之间的权衡。实验结果表明，该方法在保持语音质量和感知自然度的同时实现了有效的口音转换，证明将基于知识的音系变换与母语说话人嵌入相结合，可以生成可控的二语口音英语。

    arXiv:2603.07550v2 Announce Type: replace-cross  Abstract: Accent plays a crucial role in speaker identity and broad utility of speech technologies. Existing accented Text-to-Speech (TTS) systems either require large-scale accented datasets or lack fine-grained phoneme-level controllability. The present work describes an accented TTS framework that combines coarse phonological rules with a pretrained multilingual TTS model, without any additional data of accented speech or target-accent speaker embeddings. Additionally, the trade-off between explicit phoneme-level duration alignment and natural language-specific timing is examined. Experimental results demonstrate effective accent shifts while maintaining speech quality and perceptual naturalness, showing that combining knowledge-based phonological transformations with native-language speaker embeddings can generate controllable L2-accented English.
    
[^362]: 恰逢其时：扩散语言模型的词元级早停方法

    Just on Time: Token-Level Early Stopping for Diffusion Language Models

    [https://arxiv.org/abs/2602.11133](https://arxiv.org/abs/2602.11133)

    本文提出一种无需训练的词元级早停方法，利用模型预测和局部上下文的轻量级信号动态判断每个词元的收敛时机并提前冻结，大幅减少扩散语言模型的去噪步数，在保持生成质量的同时显著提升生成效率。

    

    扩散语言模型通过迭代精炼的方式生成文本，但这一过程通常计算效率低下，因为许多词元早在最终去噪步骤之前就已达到稳定状态。我们提出了一种无需训练的词元级早停方法，能够在每个位置独立地识别其收敛状态。该方法利用从模型预测和局部上下文中提取的轻量级信号，动态判断各个词元何时可以被最终确定。这种方式在无需任务特定微调的情况下实现了自适应的逐词元冻结，大幅减少了所需的扩散步数。在涵盖数学推理、通用问答和科学理解等多个基准测试上，我们的方法在保持生成质量的同时取得了显著的效率提升。

    arXiv:2602.11133v3 Announce Type: replace-cross  Abstract: Diffusion language models generate text through iterative refinement, a process that is often computationally inefficient because many tokens reach stability long before the final denoising step. We introduce a training-free, token-level early stopping approach that identifies convergence independently at each position. Our method leverages lightweight signals derived from the model's predictions and local context to dynamically determine when individual tokens can be finalized. This yields adaptive per-token freezing without task-specific fine-tuning, substantially reducing the total number of diffusion steps required. Across diverse benchmarks, spanning mathematical reasoning, general question answering, and scientific understanding, our approach achieves substantial efficiency gains while preserving generation quality.
    
[^363]: 通过校准实现大语言模型越狱攻击

    Jailbreaking LLMs via Calibration

    [https://arxiv.org/abs/2602.00619](https://arxiv.org/abs/2602.00619)

    该论文将大语言模型的安全对齐建模为统计校准失准问题，提出在损失函数对偶空间中运作的“梯度偏移”聚合规则并证明其条件极小极大最优性，从而有效提升对大语言模型的越狱攻击成功率。

    

    我们将安全对齐对大语言模型下一个词预测的影响，建模为对齐前参考分布的一种系统性扭曲。将这种扭曲视为统计上的校准失准，我们把“弱到强越狱”表述为一个预测聚合问题。我们提出了梯度偏移，这是一种在由损失函数诱导的对偶空间中运作的聚合规则，并证明在理想的条件矩假设下它具有条件极小极大最优性。交叉熵损失可还原为logit算术，而二次损失则产生加性聚合。对于不完美的预测器，我们研究了成对温度缩放，并单独将梯度偏移（混合方法）刻画为一种最小干预的校准传输。温度缩放和混合方法都在 gpt-oss-120b 上提升了红队攻击的成功率，并在受控的 GSM8K 拒答-数学场景中，以较低的越狱代价实现了较高的回答率。

    arXiv:2602.00619v2 Announce Type: replace-cross  Abstract: We model the effect of safety alignment on next-token prediction in large language models as a systematic distortion of a pre-alignment reference distribution. Viewing this distortion as statistical miscalibration, we formulate Weak-to-Strong Jailbreaking as forecast aggregation. We propose Gradient Shift, an aggregation rule that operates in the dual space induced by the loss function, and prove that it is conditionally minimax optimal under ideal conditional moment assumptions. Cross-entropy recovers logit arithmetic, while quadratic loss yields additive aggregation. For imperfect predictors, we study pairwise temperature scaling and separately characterize Gradient Shift (hybrid) as a minimum-intervention calibration transport. Both temperature scaling and Hybrid improve red-team attack success on gpt-oss-120b and achieve high answer rates with low jailbreak tax in the controlled GSM8K refuse-math setting.
    
[^364]: 模型感知的分词器迁移

    Model-Aware Tokenizer Transfer

    [https://arxiv.org/abs/2510.21954](https://arxiv.org/abs/2510.21954)

    提出MATT方法，通过注意力影响建模（AIM）将源模型的词元间通信模式蒸馏到使用新分词器的目标模型中，利用注意力行为指导嵌入初始化与适应，提升大语言模型向低资源或不同文字语言迁移的效果。

    

    大型语言模型（LLM）正被训练以支持越来越多的语言，然而其预定义的分词器仍然是模型适应低资源语言或不同文字系统语言的瓶颈。现有的分词器迁移方法通常依赖语义启发式方法来初始化新的嵌入，忽略了更高层的模型动态，从而限制了迁移质量。我们提出了模型感知分词器迁移（MATT），这是一种将模型内部机制纳入分词器迁移过程的方法。MATT 引入了注意力影响建模（AIM）目标，将源模型中的词元间通信模式蒸馏到使用新分词器的目标模型中，在标准语言建模之前提供高效的预热。与仅关注嵌入相似性的方法不同，MATT 利用注意力行为来指导嵌入的初始化与适应。在多种语言环境下的实验表明……

    arXiv:2510.21954v3 Announce Type: replace  Abstract: Large Language Models (LLMs) are trained to support an increasing number of languages, yet their predefined tokenizers remain a bottleneck for adapting models to lower-resource or distinct-script languages. Existing tokenizer transfer methods typically rely on semantic heuristics to initialize new embeddings, ignoring higher-layer model dynamics and limiting transfer quality. We propose Model-Aware Tokenizer Transfer (MATT), a method that incorporates model internals into the tokenizer transfer process. MATT introduces an Attention Influence Modeling (AIM) objective that distills inter-token communication patterns from a source model into a target model with a new tokenizer, providing an efficient warm-up before standard language modeling. Unlike approaches that focus solely on embedding similarity, MATT leverages attention behavior to guide embedding initialization and adaptation. Experiments across diverse linguistic settings show 
    
[^365]: 重新思考大语言模型评估：我们能否用少200倍的数据来评估大语言模型？

    Rethinking LLM Evaluation: Can We Evaluate LLMs with 200x Less Data?

    [https://arxiv.org/abs/2510.10457](https://arxiv.org/abs/2510.10457)

    提出EssenceBench框架，利用迭代遗传算法结合基于适应度的子集搜索与基于归因的样本搜索，将基准测试压缩至原有规模的1/200，同时保持分数预测准确性和模型排名一致性。

    

    随着对多样化模型能力进行全面评估的需求不断增长，基准测试套件的规模也随之显著扩大。尽管在冗余削减和子集级性能预测方面已经取得了显著进展，但一个能够有效整合这些方法、同时确保预测准确性和排名一致性的系统性框架在很大程度上仍然缺失。在本文中，我们首先对基准测试的冗余进行了样本级分析，并识别出若干可被剔除的高度相似样本。此外，我们将基准测试压缩构建为一个以分数重建为目标的优化问题。在此基础上，我们提出了EssenceBench——一个采用迭代遗传算法（GA）的由粗到细框架，它结合了基于适应度的子集搜索和基于归因的样本搜索的优势。与以往的方法相比，我们的方法在压缩方面取得了更优的结果。

    arXiv:2510.10457v2 Announce Type: replace  Abstract: As the demand for comprehensive evaluations of diverse model capabilities steadily increases, benchmark suites have correspondingly grown significantly in scale. Despite notable advances in redundancy reduction and subset-level performance prediction, a systematic framework that effectively integrates these methods to ensure both prediction accuracy and ranking consistency is still largely elusive. In this paper, we first perform a sample-level analysis of benchmark redundancy and identify several highly similar samples that can be eliminated. Besides, we frame benchmark compression as an optimization problem with the aim of score reconstruction. Building on these, we then propose EssenceBench, a coarse-to-fine framework utilizing an iterative Genetic Algorithm (GA), which takes the advantages of fitness-based subset search and attribution-based sample search. Compared to previous methods, our approach yields superior compression res
    
[^366]: 大语言模型遗忘的显微镜式审视：一项基准研究

    Large Language Model Unlearning Under the Microscope: A Benchmark Study

    [https://arxiv.org/abs/2510.07626](https://arxiv.org/abs/2510.07626)

    该论文提出了一个将十二种大语言模型遗忘方法归纳为三大方法家族的系统性分类体系，并重新审视了遗忘有效性、效用保留和鲁棒性的评估方法，揭示了当前以多项选择题准确率为主导的评估方式的局限性。

    

    机器遗忘技术在大语言模型中的应用，即所谓的大语言模型遗忘，旨在移除不期望的数据、知识和行为，同时保留模型的各项能力。尽管过去两年间该领域取得了快速进展，但大语言模型遗忘的研究仍然较为零散，对于什么构成有效的遗忘以及如何对其进行严格评估仍缺乏清晰的认识。在这项工作中，我们提出了一个系统性的分类体系，将十二种最新的有状态遗忘方法归纳为三大方法学家族：散度驱动优化、表示对齐失调以及基于拒绝的定向遗忘。基于这一分类体系，我们重新审视了遗忘有效性、效用保留和鲁棒性三个方面的评估，重点关注WMDP基准中有害知识及相关模型能力的移除。我们的分析表明，当前以多项选择题准确率为主导的评估方式仅能提供一种叙述性的（评估视角）……

    arXiv:2510.07626v2 Announce Type: replace-cross  Abstract: Machine unlearning for large language models (LLMs), known as LLM unlearning, aims to remove undesired data, knowledge, and behaviors while preserving model capabilities. Despite rapid progress over the past two years, research in LLM unlearning remains fragmented, with limited clarity on what constitutes effective unlearning and how it should be rigorously evaluated. In this work, we present a principled taxonomy of twelve recent stateful unlearning methods, grouped into three methodological families: divergence-driven optimization, representation misalignment, and rejection-based targeted unlearning. Building on this taxonomy, we revisit the evaluation of unlearning effectiveness (UE), utility retention (UT), and robustness (Rob), focusing on WMDP for hazardous knowledge and associated model capability removal. Our analysis shows that current evaluations, dominated by multiple-choice question (MCQ) accuracy, offer only a narr
    
[^367]: 大语言模型预训练与后训练数据中的政治内容是什么？

    What Is The Political Content in LLMs' Pre- and Post-Training Data?

    [https://arxiv.org/abs/2509.22367](https://arxiv.org/abs/2509.22367)

    该研究首次量化了大语言模型预训练与后训练数据中的政治内容，发现所有训练数据集均系统性地偏向左翼内容，且数据中的政治立场与模型的政治行为表现密切相关。

    

    大语言模型（LLM）在生成的文本中会反映出带有政治倾向的观点。尽管人们普遍认为模型行为源于训练数据，但目前尚无研究量化政治内容在训练数据中所占的比例。为填补这一空白，我们旨在直接估计：(1) 训练数据中政治参与性文本的比例，(2) 相应的数据不平衡程度，(3) 跨数据集的相似性，以及 (4) 数据构成与模型行为之间的相关性。我们结合大规模采样、政治倾向分类和立场检测方法，分析了开源大语言模型预训练和后训练数据集中的政治内容。我们发现，所有大语言模型训练数据集都系统性地偏向左翼内容，且预训练语料比后训练语料包含更多政治参与性内容。我们进一步观察到，训练数据中的政治立场与模型行为之间存在强相关性。

    arXiv:2509.22367v3 Announce Type: replace  Abstract: Large language models (LLMs) reflect politically-slanted opinions in their generated text. Even though it is widely assumed that model behavior stem from training data, there has been no study quantifying the extent to which political content is part of the training data. To bridge this gap, we aim to directly estimate (1)~the proportion of politically engaged texts in training data, (2)~respective data imbalance, (3)~cross-dataset similarity, and (4)~correlations between data composition and model behaviour. We analyze the political content of pre- and post-training datasets of open-source LLMs, combining large-scale sampling, political-leaning classification, and stance detection. We find that all LLM training datasets are systematically skewed towards left-leaning content, with pre-training containing more politically engaged than post-training corpora. We further observe a strong correlation between political stances in training 
    
[^368]: 临时概念契约可泛化至未讨论过的对象

    Ad hoc conceptual pacts generalize to undiscussed objects

    [https://arxiv.org/abs/2509.05566](https://arxiv.org/abs/2509.05566)

    对话互动中形成的临时概念契约并非仅仅为物体贴标签，而是会重塑参与者的概念表征，使其对未讨论过的新对象的描述也趋于一致，且这种泛化随相似度非线性衰减。

    

    人类每天都在毫不费力地谈论新事物。当我们对某物的称呼达成一致时，我们的脑海中究竟发生了什么？目前尚不清楚这种协调机制究竟只是为物体贴上标签、提高了某些词汇的可及性，还是主动重塑了人们的概念空间。我们通过一项使用七巧板（一组多样化的抽象形状）的双人交流研究来检验这些相互竞争的理论解释。通过反复互动，参与者为一组图像建立了共同名称；互动结束后，他们对未讨论过的图像的描述也变得更加相似。这种泛化效应随图像相似度呈非线性衰减（与谢泼德定律一致），并且在可命名性程度不同的图像中均保持稳健。这些结果表明，对话互动能使双方的概念表征趋于一致。这一过程揭示了人类语言是通过社会互动持续协商形成的，而非孤立固定不变的，这直接暗示了……

    arXiv:2509.05566v2 Announce Type: replace  Abstract: Every day, humans effortlessly talk about new things. What happens in our minds when we agree on what to call something? It remains unclear whether such coordination merely attaches labels to objects, increases accessibility to certain vocabulary, or actively reshapes people's conceptual spaces. We test these competing accounts with a dyadic communication study using tangrams, a diverse set of abstract shapes. Through repeated interaction, participants established names for a set of images; after the interaction, they also described undiscussed images more similarly. Generalization decayed nonlinearly with image similarity (consistent with Shepard's law), and was robust across images of varying nameability. These results demonstrate that conversational interaction aligns conceptual representations. This process reveals how human language is continuously negotiated through social interaction, not fixed in isolation, with direct implic
    
[^369]: Putnam-AXIOM：一个用于衡量大语言模型高级数学推理能力的功能性静态基准

    Putnam-AXIOM: A Functional and Static Benchmark for Measuring Higher Level Mathematical Reasoning in LLMs

    [https://arxiv.org/abs/2508.08292](https://arxiv.org/abs/2508.08292)

    该论文提出了Putnam-AXIOM基准，包含522道普特南数学竞赛题目及其程序化生成的100个功能变体，构成一个抗训练数据污染的测试平台，用于评估大语言模型的高级数学推理能力，结果显示即使最强的o1-preview模型准确率也仅约42%。

    

    当前面向大语言模型（LLM）的数学推理基准正在趋于饱和，部分基准的准确率已超过90%，且日益受到训练集数据污染的影响。我们提出了Putnam-AXIOM，这是一个包含522道源自著名的威廉·洛厄尔·普特南数学竞赛的大学级别竞赛题目的基准，同时还提出了Putnam-AXIOM Variation，一个由100个功能变体组成的未见过的配套测试集，这些变体通过程序化地扰动变量和常数生成。该变体协议能够产生无限流量的同等难度且未见过的实例，从而形成一个抗数据污染的测试平台。在原始测试集上，OpenAI的o1-preview（被评估的最强模型）得分仅为41.9%；而在配对的100道题目上（表2），其准确率从51%下降至43%（下降8个百分点）。其余十八个模型也呈现相同的下降趋势，其中十个模型的95%置信区间不重叠。

    arXiv:2508.08292v3 Announce Type: replace-cross  Abstract: Current mathematical reasoning benchmarks for large language models (LLMs) are approaching saturation, with some achieving > 90% accuracy, and are increasingly compromised by training-set contamination. We introduce Putnam-AXIOM, a benchmark of 522 university-level competition problems drawn from the prestigious William Lowell Putnam Mathematical Competition, and Putnam-AXIOM Variation, an unseen companion set of 100 functional variants generated by programmatically perturbing variables and constants. The variation protocol produces an unlimited stream of equally difficult, unseen instances -- yielding a contamination-resilient test bed. On the Original set, OpenAI's o1-preview -- the strongest evaluated model -- scores 41.9%; on the paired 100 problems (Table 2), its accuracy drops from 51% to 43% (8 percentage points). The remaining eighteen models show the same downward trend, ten of them with non-overlapping 95% confidence 
    
[^370]: MLLM-CTBench：一个带推理过程诊断的持续指令微调基准

    MLLM-CTBench: A Benchmark for Continual Instruction Tuning with Reasoning Process Diagnosis

    [https://arxiv.org/abs/2508.08275](https://arxiv.org/abs/2508.08275)

    该论文提出了MLLM-CTBench基准，其核心创新在于建立了联合评估最终答案准确性与推理过程质量的多维评估框架，利用思维链轨迹诊断灾难性遗忘，并在统一协议下大规模评估了八种持续学习算法在多模态大语言模型持续指令微调中的表现。

    

    在后训练阶段进行持续指令微调（CIT）对于使多模态大语言模型（MLLMs）适应不断变化的现实世界需求至关重要。然而，由于缺乏具有严格且协议一致的评估基准，该领域的进展受到了阻碍。为了弥补这一空白，我们提出了MLLM-CTBench，这是一个针对MLLMs持续指令微调的综合基准，涵盖六个不同领域的七项具有挑战性的任务。MLLM-CTBench做出了三项关键贡献。首先，我们建立了一个多维评估框架，联合评估最终答案的准确性和过程级推理质量，其中思维链轨迹作为一种可观察的信号，用于在仅答案评估之外诊断灾难性遗忘。其次，我们通过在统一协议下、跨不同任务顺序，系统地评估来自四大类别的八种代表性算法，对持续学习方法进行了大规模评估。

    arXiv:2508.08275v4 Announce Type: replace-cross  Abstract: Continual instruction tuning(CIT) during the post-training phase is crucial for adapting multimodal large language models (MLLMs) to evolving real-world demands. However, the progress is hampered by the lack of benchmarks with rigorous, protocol-consistent evaluation. To bridge this gap, we introduce MLLM-CTBench, a comprehensive benchmark for CIT of MLLMs, covering seven challenging tasks across six diverse domains. MLLM-CTBench makes three key contributions. First, we establish a multidimensional evaluation framework that jointly assesses final-answer accuracy and process-level reasoning quality, where Chain-of-Thought (CoT) traces serve as an observable signal to diagnose catastrophic forgetting beyond answer-only evaluation. Second, we conduct a large-scale evaluation of continual learning methods by systematically assessing eight representative algorithms from four major families under a unified protocol across task orders
    
[^371]: 论评估与改进大语言模型生成的科学概念解释

    On Evaluating and Improving LLM-generated Scientific Concept Explanations

    [https://arxiv.org/abs/2508.03990](https://arxiv.org/abs/2508.03990)

    本文构建了一个涵盖六个学科、由十个LLM生成的124,640条科学概念解释的大规模数据集，并提出基于五项细粒度原则的评估框架，发现所有LLM在实用性方面存在普遍弱点。

    

    人们越来越多地求助于大语言模型（LLM）来解释不熟悉的科学概念。然而，事实正确的答案未必是一个可用的解释。除了准确性之外，一个好的解释对于缺乏领域知识、无法自行验证的普通人来说，还应当是易于理解的、简洁的、具有示范性的和可操作的。在本文中，我们研究了LLM生成的科学概念解释，构建了一个包含124,640条解释的大规模数据集，这些解释由十个LLM生成，涵盖六个学科的概念，包括社会科学、生物医学、心理健康、计算机科学、法律与政策以及金融。我们构建了一个基于原则指导的评估框架，沿五个细粒度原则对概念解释进行评分，并使用人工标注者和LLM评审对该框架进行了验证。我们的分析表明：（1）所有被评估的LLM在实用性方面均存在明显弱点，而在其余原则上的表现则各有差异。

    arXiv:2508.03990v2 Announce Type: replace-cross  Abstract: People increasingly turn to Large Language Models (LLMs) to explain unfamiliar scientific concepts. A factually correct answer, however, is not necessarily a usable explanation. Beyond accuracy, a good explanation should be accessible, concise, demonstrative, and actionable for an average person who lacks the domain knowledge to verify it. In this paper, we study LLM-generated scientific concept explanations with a large-scale dataset of 124,640 explanations generated by ten LLMs covering concepts from six disciplines, including Social Science, Biomedical Science, Mental Health, Computer Science, Law and Policy, and Finance. We build a principle-guided evaluation framework that scores concept explanations along five fine-grained principles. We use human annotators and LLM judges to validate the framework. Our analysis shows that (1) all evaluated LLMs share a pronounced weakness in Utility while diverging on the remaining princ
    
[^372]: 微调何时能提取已存储的知识？单层Transformer的关系覆盖理论

    When Does Fine-Tuning Extract Stored Knowledge? A Relation-Covering Theory for One-Layer Transformers

    [https://arxiv.org/abs/2508.00901](https://arxiv.org/abs/2508.00901)

    论文提出了“关系覆盖”理论，证明微调无需重新遍历所有存储的事实，只要覆盖足够多的预训练中编码事实的潜在关系模板方向，单层Transformer就能通过问答提示触发并提取已存储的知识。

    

    大型语言模型可能在预训练期间接触到事实知识，却在微调后无法可靠地使用这些知识。我们在一个风格化的单层自注意力+MLP Transformer中研究这一差距，该模型通过下一词预测训练，随后在问答数据上进行微调。我们首先证明，在适当的正则性条件下，模型在学习结构化注意力模式的同时达到接近最优的预训练损失。我们进一步表明，微调将问答提示格式转化为预训练关系特征的触发器，使模型能够提取微调期间未重新接触的事实。我们的分析揭示了知识提取的关系覆盖特性：微调无需重新遍历每一个存储的事实，但必须覆盖足够多的潜在关系模板方向——即预训练期间事实编码所经由的方向。我们证明提取效果随预训练的多重性……的提升而改善。

    arXiv:2508.00901v5 Announce Type: replace-cross  Abstract: Large language models may encounter factual knowledge during pre-training yet fail to reliably use that knowledge after fine-tuning. We study this gap in a stylized one-layer self-attention + MLP transformer trained by next-token prediction and subsequently fine-tuned on question-answering data. We first prove that, under suitable regularity conditions, the model reaches near-optimal pre-training loss while learning structured attention patterns. We further show that fine-tuning turns the Q&A prompt format into a trigger for pre-trained relation features, enabling the model to extract facts not revisited during fine-tuning. Our analysis reveals a relation-covering characterization for knowledge extraction: fine-tuning need not revisit every stored fact, but it must cover enough latent relation-template directions through which facts were encoded during pre-training. We prove that extraction improves with pre-training multiplici
    
[^373]: 利用稀疏自编码器揭示大语言模型中的跨语言差异

    Uncovering Cross-Linguistic Disparities in LLMs using Sparse Autoencoders

    [https://arxiv.org/abs/2507.18918](https://arxiv.org/abs/2507.18918)

    该研究利用稀疏自编码器分析Gemma-2-2B在10种语言、26个残差层上的激活模式，首次系统性揭示了中低资源语言存在显著更低的激活差距，并通过LoRA激活感知微调大幅提升了这些语言的激活水平。

    

    多语言大语言模型（LLMs）展现出强大的跨语言泛化能力，然而中等及低资源语言在ARC-Challenge、MMLU和HellaSwag等常见基准测试中表现不佳。我们分析了Gemma-2-2B模型在全部26个残差层和10种语言上的激活模式，包括中文、俄语、西班牙语、意大利语，以及中等及低资源语言如印尼语、加泰罗尼亚语、马拉地语、马拉雅拉姆语和印地语，并以英语作为参考。借助稀疏自编码器（SAEs），我们揭示了激活模式中的系统性差异：中等及低资源语言在早期层的激活值最多低26.27%，且在更深层次中存在19.89%的持续性差距。为解决这一问题，我们通过低秩适应（LoRA）实施激活感知微调，带来了显著的激活提升，例如马拉雅拉姆语提升87.69%，马拉地语提升86.32%（摘要在此处被截断）。

    arXiv:2507.18918v2 Announce Type: replace-cross  Abstract: Multilingual large language models (LLMs) exhibit strong cross-linguistic generalization, yet medium to low resource languages underperform on common benchmarks such as ARC-Challenge, MMLU, and HellaSwag. We analyze activation patterns in Gemma-2-2B across all 26 residual layers and 10 languages: Chinese (zh), Russian (ru), Spanish (es), Italian (it), medium to low resource languages including Indonesian (id), Catalan (ca), Marathi (mr), Malayalam (ml), and Hindi (hi), with English (en) as the reference. Using Sparse Autoencoders (SAEs), we reveal systematic disparities in activation patterns. Medium to low resource languages receive up to 26.27 percent lower activations in early layers, with a persistent gap of 19.89 percent in deeper layers. To address this, we apply activation-aware fine-tuning via Low-Rank Adaptation (LoRA), leading to substantial activation gains, such as 87.69 percent for Malayalam and 86.32 percent for H
    
[^374]: 理解学习者与大语言模型聊天机器人的交互及提示指南的影响

    Understanding Learner-LLM Chatbot Interactions and the Impact of Prompting Guidelines

    [https://arxiv.org/abs/2504.07840](https://arxiv.org/abs/2504.07840)

    本研究通过教育实验引入并比较了三种提示指南（包括任务特定框架与基线方法），以探究学习者与大语言模型聊天机器人交互中有效提示的作用。

    

    大语言模型通过实现基于自然语言的与AI聊天机器人的交流，已经改变了人机交互方式。这些模型被设计得直观且易于使用，使用户能够以最小的努力表达请求。然而，尽管它们具有易用性，研究表明用户在有效提示方面常常遇到困难，导致响应效率低下。现有研究既强调了大语言模型在解释模糊或结构不良提示方面的局限性，也指出了用户在构建精确查询时所面临的困难。本研究通过一项教育实验来调查学习者与AI的交互，实验中参与者接受关于有效提示的结构化指导。我们引入并比较了三种类型的提示指南：通过结构化方法论开发的任务特定框架，以及两种基线方法。为了评估用户行为和提示效果……（摘要在此处被截断）

    arXiv:2504.07840v4 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have transformed human-computer interaction by enabling natural language-based communication with AI-powered chatbots. These models are designed to be intuitive and user-friendly, allowing users to articulate requests with minimal effort. However, despite their accessibility, studies reveal that users often struggle with effective prompting, resulting in inefficient responses. Existing research has highlighted both the limitations of LLMs in interpreting vague or poorly structured prompts and the difficulties users face in crafting precise queries. This study investigates learner-AI interactions through an educational experiment in which participants receive structured guidance on effective prompting. We introduce and compare three types of prompting guidelines: a task-specific framework developed through a structured methodology and two baseline approaches. To assess user behavior and prompting eff
    
[^375]: 小语言模型（SLMs）依然威力十足：一项综述（2026年更新版）

    Small Language Models (SLMs) Can Still Pack a Punch: A survey (updated 2026)

    [https://arxiv.org/abs/2501.05465](https://arxiv.org/abs/2501.05465)

    本综述通过分析约160篇论文，证明参数量在10亿至80亿之间的小语言模型（SLMs）能够达到甚至超越大语言模型的性能，并系统总结了构建SLM的技术及其有效规模的定义。

    

    随着基础AI模型的规模持续增大，一个重要的问题随之而来——巨大的规模是否是唯一的前进道路？本综述分析了约160篇论文，展示了参数量在10亿到80亿之间的一系列小语言模型（SLMs），这些模型表明较小的模型可以表现得与大型模型一样好，甚至超越大型模型。我们探讨了任务无关的通用SLM、任务特定的SLM以及创建SLM的相关技术，以指导社区在平衡性能、效率、可扩展性和成本的前提下构建模型。此外，我们还定义并刻画了SLM的有效规模，以表示相对于大语言模型（LLM）而言的能力提升。

    arXiv:2501.05465v3 Announce Type: replace  Abstract: As foundation AI models continue to increase in size, an important question arises - is massive scale the only path forward? This survey of about 160 papers presents a family of Small Language Models (SLMs) in the 1 to 8 billion parameter range that demonstrate smaller models can perform as well, or even outperform large models. We explore task agnostic, general purpose SLMs, task-specific SLMs and techniques to create SLMs that can guide the community to build models while balancing performance, efficiency, scalability and cost. Furthermore we define and characterize SLMs' effective sizes, representing increased capability with respect to LLMs.
    

