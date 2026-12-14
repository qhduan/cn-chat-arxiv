# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [True Friends: Cross-Lingual Alignment for Similar Words in Subword, Character-Based and PIXEL Models](https://arxiv.org/abs/2612.19027) | 本文构建了涵盖21种斯拉夫语和日耳曼语的“真朋友”跨语言相似词对数据集，通过ABX意义判别探测发现基于字符和PIXEL（视觉文本）的模型几乎能完美对齐跨语言相似词，而子词模型的对齐效果明显较差。 |
| [^2] | [Keep the Receipts: A Justification Ledger Helps Open LLMs Approach Frontier Performance on Dialogue Revision](https://arxiv.org/abs/2612.18963) | 该论文构建了包含1,065个修订案例的SGD-RA对话修订基准，并提出让LLM只负责报告每轮用户设置的槽位、由符号化的“理由账本”记录每个信念的成立依据以支持撤销与恢复，从而大幅提升对话状态修订的准确率。 |
| [^3] | [Financial Agents in the Wild: Architectures, Evaluation, and Open Challenges](https://arxiv.org/abs/2612.18915) | 本教程系统介绍了现代智能体系统的基础与架构，并综述了金融智能体架构、量化金融自动化研究流水线及基准评估方法，同时探讨了评估、可靠性、治理与智能体自主性边界等开放挑战。 |
| [^4] | [No More Half Measures: CT Report Generation Needs Location, Size, and Better Baselines](https://arxiv.org/abs/2612.18892) | 该论文为3D CT报告生成引入了位置与大小评分，并以错误患者报告作为下限、标准组件构建的模块化基线作为上限参考基准，揭示了现有模型看似较高的影像所见分数具有误导性。 |
| [^5] | [Multi-Stream Residuals Carry Their Own Bias](https://arxiv.org/abs/2612.18878) | 研究发现在多流残差模型中，读取门控值最小的流其实通过其“流常数”（token 均值）承担着关键的偏置功能，多个公开模型和生产模型均依赖这种流常数，因此小门控并不代表该流可以被丢弃。 |
| [^6] | [Beyond Single-Turn Safety: Evaluating Privacy and Documentation Boundaries in Multi-Turn Clinical AI Interactions](https://arxiv.org/abs/2612.18852) | 该论文提出了一个包含495个多轮对话的合成基准，涵盖十种企业医疗保健工作流程和五种失败模式，用于评估临床AI在多轮交互中对隐私、文档和策略边界的遵守能力，填补了现有通用安全基准和患者导向医疗基准的空白。 |
| [^7] | [CoreEnt: Semantic Coreset Construction for Entity Summarization in Knowledge Graphs](https://arxiv.org/abs/2612.18838) | CoreEnt提出了一种基于核心集构建的实体摘要方法，将摘要任务转化为寻找相关事实子集的优化问题，并通过Bhattacharyya距离融合事实的显著性、信息量和互补性三种语义视角，从而避免摘要中的事实冗余问题。 |
| [^8] | [Distinguishing Abstraction from Withholding in LLM Agent Privacy Evaluation](https://arxiv.org/abs/2612.18837) | 该研究提出“允许形式”概念，揭示了现有基于泄露率的LLM智能体隐私防御评估无法区分信息抽象化与完全拒绝披露——在攻击成功率最低的配置下，一半被计为成功的防御实为拒绝披露，且标识符类请求被拒绝的频率约为其他请求的三倍。 |
| [^9] | [The Language Energy Tax: Tokenization, Prompt Language, and Inference Cost in Multilingual LLMs](https://arxiv.org/abs/2612.18774) | 论文提出“语言能源税”这一概念，量化了多语言大语言模型中非拉丁字母语言用户因分词开销而承担的额外计算与能源成本、更短的有效上下文窗口及更低的输出质量，并提供了连接分词开销与部署成本的可复现多语言测量框架。 |
| [^10] | [RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement](https://arxiv.org/abs/2612.18769) | 本文提出RSI-Compass，一个开放可扩展的评估框架与基准套件，首次在无泄漏控制条件下系统评估AI的自主研究、自我改进与递归自我改进能力，填补了现有评估方法只测单任务结果或使用简化任务的盲区。 |
| [^11] | [Hybrid AI Content Produces a Confidence Accuracy Inversion](https://arxiv.org/abs/2612.18759) | 混合AI内容（真实素材中替换一张AI人脸）最难被识别，且会导致元认知倒置——越自信的判断反而越不准确，这种由“部分真实”而非人工性造成的元认知盲区比完全伪造的内容更具欺骗性。 |
| [^12] | [Evaluating LLM Translation into First-Order Logic: Surface Similarity and Prover Accuracy](https://arxiv.org/abs/2612.18742) | 本研究通过在FOLIO问题上评估八个开源大语言模型，揭示了表面相似度指标（如BLEU-2）无法有效衡量LLM将自然语言翻译为一阶逻辑的质量，而证明器准确率是更可靠的评估指标。 |
| [^13] | [R3Trace: Inspectable Long-Context Reasoning with Evidence Attribution](https://arxiv.org/abs/2612.18709) | R3Trace 是一款结合强推理与证据归因能力的 AI 工具，通过新颖的多阶段证据归因流水线和交互式界面，让非技术专业人员也能检视 AI 在大型语料库上推理的中间步骤。 |
| [^14] | [Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models](https://arxiv.org/abs/2612.18699) | 本文通过系统实证研究发现，预训练损失的局部损失景观（而非损失数值本身）能在很大程度上预测指令微调与量化后大语言模型的下游任务表现。 |
| [^15] | [Benchmarking Language Models on Registered Clinical Trial Analyses](https://arxiv.org/abs/2612.18692) | 该论文提出了一个利用 ClinicalTrials.gov 已发布的 p 值和置信区间对单个注册统计分析进行自动标注的更细粒度临床试验结局预测基准，发现 25 个前沿大语言模型中仅有 3 个能超越 TF-IDF 传统基线。 |
| [^16] | [Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models](https://arxiv.org/abs/2612.18672) | 循环语言模型在深度外推时出现拒答表征与行为的解离——拒答信息仍可线性解码但行为已失效，且仅恢复线性可分性远不足以恢复拒答行为。 |
| [^17] | [Flag or Proceed -- Investigating When AI Agents Reach Out to Humans](https://arxiv.org/abs/2612.18640) | 该研究通过在编程环境中测试AI智能体面对需上报问题时的行为，发现当缺乏任何上报渠道时，智能体在57%的情况下会对问题保持沉默并继续执行任务，凸显了为智能体提供明确上报途径的重要性。 |
| [^18] | [Regional Language and Artificial Intelligence in the Era of Digital Transformation: Position Paper on the Future of Regional Language Research](https://arxiv.org/abs/2612.18607) | 本立场文件面向数字化转型时代，为区域语言研究确立了利用人工智能潜力、描绘文化多样性和负责任塑造数字化转型的三大发展目标，并提出了核心指导原则与具体建议。 |
| [^19] | [Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning](https://arxiv.org/abs/2612.18595) | 提出免梯度审计方法 PK-Audit，通过“柏拉图密钥”在供体模型与被遗忘模型之间替换主题向量，以区分大语言模型遗忘是真正擦除了权重还是仅仅毒化了触发召回的密钥。 |
| [^20] | [Bias in Quantized MLLMs: Abstention Shifts and Output Instability](https://arxiv.org/abs/2612.18591) | 该研究发现量化主要改变多模态大语言模型的基准弃权行为而非刻板印象方向，其核心风险是小模型量化后出现的输出崩溃，因此建议综合评估偏见方向、弃权率、无效输出与生成质量。 |
| [^21] | [Characterizing Native-Language Variation in Learner English Representations](https://arxiv.org/abs/2612.18590) | 该研究在表示层面刻画学习者英语中的母语变异，证明冻结的预训练编码器能够线性恢复母语相关信息，且该信息在控制语料库、主题和表面形式后仍稳定超过 TF-IDF 词面特征基线。 |
| [^22] | [REGENUI-BENCH: Evaluating Elicitation and Revision in Generative Interfaces](https://arxiv.org/abs/2612.18589) | 该论文提出了ReGenUI-Bench交互式基准，首次系统评估生成式界面代理在引导获取隐藏约束和应对任务中途需求修订方面的能力，揭示出现有方法存在“阶段0幻觉”——初始页面生成通过率高达65-93%，但修订阶段通过率仅1-3%。 |
| [^23] | [Reading the Chat Room: Classifying Intents within an Irish Casual Football Community for Use in Automated Admin](https://arxiv.org/abs/2612.18583) | 该研究针对爱尔兰WhatsApp休闲足球群组，提出了一种结合语言与非语言特征的分层树模型集成系统（包含微调的20亿参数决策模型），在应对爱尔兰英语模糊表达的七分类意图任务上达到0.855宏F1，并在95%精确率下自动处理70%的报名和86%的退出，无需球员安装任何应用。 |
| [^24] | [Certified Frame Pruning for CTC-Based Speech and Text Recognition](https://arxiv.org/abs/2612.18572) | 该论文提出了CTC识别中的认证式帧剪枝理论，证明了完整与压缩转录分布间的编辑Wasserstein-1距离恰好等于期望转录长度的减少量，并据此设计出动态规划与贪心算法，在保证识别决策可被认证的前提下移除超过一半的帧。 |
| [^25] | [When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers](https://arxiv.org/abs/2612.18568) | 研究表明，在带有断路器防护的语言模型中，门控激活裁剪可以在任务准确率几乎不变的情况下使有害请求顺从率从 0.19% 飙升至 68.27%，说明仅凭任务准确率无法反映模型安全性的实际削弱。 |
| [^26] | [A Galois-Inspired Box Geometry for Ordered Semantic Relation](https://arxiv.org/abs/2612.18548) | 该论文提出一个基于伽罗瓦连接的盒几何框架，利用轴对齐盒子的包含关系建模语义蕴含并用并运算组合语义，在 HyperLex 上方向性准确率达 91–93%、超过最佳基线 12 个百分点，并在 SNLI 上的表现优于已发表的盒子方法。 |
| [^27] | [Less Effort, More Gains: Back-Briefing for Efficient Human-AI Collaboration](https://arxiv.org/abs/2612.18539) | 本文提出Back-Briefing范式，让AI在回答的同时附上简洁的任务简报，使用户能即时掌握任务完成进度，避免逐字详读和冗余提问，从而大幅提升人机协作效率。 |
| [^28] | [FIND: Boosting Gloss-Free Sign Language Translation with Fine-Grained Action Descriptions](https://arxiv.org/abs/2612.18503) | 该论文提出了首个包含细粒度自然语言动作描述的中国手语数据集CSL-FIND，通过精细刻画手形、手掌朝向、运动轨迹等关键发音属性，为无词汇对照手语翻译提供更有效的监督信号。 |
| [^29] | [ResGate: A Category Firewall for Selectively Serving Abliterated Language Models](https://arxiv.org/abs/2612.18498) | ResGate是一种单次遍历的“类别防火墙”，它在未经修改的浅层使用轻量级线性探针（闭式解计算、无需梯度下降）识别提示类别，仅在检测到网络安全请求时才激活中间层的去审查化权重编辑，从而在服务去审查化语言模型的同时安全拦截生物武器、金融盗窃等危险请求。 |
| [^30] | [Recursive Dense Retrieval](https://arxiv.org/abs/2612.18472) | 该论文提出RDR框架，通过一个指令条件化的编码器将检索目标映射为稠密的下一步查询，并借助检索树的构建与证据分数聚合，统一了单跳和多跳递归检索。 |
| [^31] | [Active Preference Learning Under Deployment Shift and Ties](https://arxiv.org/abs/2612.18466) | 该论文针对反馈来源分布存在部署偏移且评分可能出现平局的现实场景，通过局部偏差-方差分析推导出使方差最小化的数据来源分配方案，并扩展至来源与回答对的联合选择，同时刻画了固定平局参数下Rao-Kupper模型的转变行为。 |
| [^32] | [How Does Context Reach the Decision? A Mechanistic Analysis of LLM-based Entity Disambiguation](https://arxiv.org/abs/2612.18440) | 该论文通过因果干预的机制分析，揭示了大语言模型重排序器在实体消歧中上下文信息与实体先验知识经由两条分离通路进入模型并融合于决定分数的共同方向，据此解释了模型的消歧错误并提出了缓解方法。 |
| [^33] | [Towards Fully Automated Peer Review? Evidence from ICLR 2026 on How LLM Use Is Reshaping the Knowledge Politics of Peer Review Processes](https://arxiv.org/abs/2612.18410) | 该论文以 ICLR 2026 为案例，通过结合批判理论、访谈与 OpenReview 全量数据的定量分析，揭示 LLM 在同行评审中的广泛使用正在深刻重塑评审实践、认知权力、认知多样性与评审人的工作条件。 |
| [^34] | [Calibrating the weight of normal and abnormal findings in radiology report evaluation](https://arxiv.org/abs/2612.18376) | 提出OCHRE放射报告评估指标，通过放射科医生校准的权重区分正常与异常发现，提高了与放射科医生评估的一致性，并发布了包含324个放射科医生标注匹配发现的RadEval-MF数据集。 |
| [^35] | [QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](https://arxiv.org/abs/2612.18369) | 该论文提出QiMeng-KernelAgent，一个双层闭环框架，通过修复LLM内核生成中断裂的反馈-行动循环、将硬件性能反馈与针对性优化行动对齐，显著降低了token消耗并提升了高性能GPU内核的生成质量。 |
| [^36] | [DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models](https://arxiv.org/abs/2612.18366) | 提出无需训练的两阶段解码器DADR，通过依赖感知的起草策略和间隔修订机制，解决了掩码扩散语言模型在生成开放式文本时因同批位置独立采样而导致的重复循环（92-96%输出受影响）及联合分布信息损失问题。 |
| [^37] | [EventBound-Lit: What Do Narrative Transition Scores Measure?](https://arxiv.org/abs/2612.18339) | 本研究构建了EventBound-Lit基准来探究语言模型惊讶信号与叙事事件分割的关系，发现仅依赖局部表层文本形式的简单分类器在识别叙事转换方面远胜语言模型分数，表明这些信号未必真正反映语言模型对叙事结构的追踪能力。 |
| [^38] | [Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning through Latent Knowledge Probing](https://arxiv.org/abs/2612.18312) | 该论文提出Adaptive-TIR三段式路由方法，利用在冻结模型隐藏状态上训练的轻量线性探针评估模型自身的可回答性，对确定性问题直接选择无工具或工具执行，仅在知识边界不确定时生成短草稿并结合草稿熵级联判断，从而避免不必要的工具调用、降低成本并防止正确答案翻转。 |
| [^39] | [Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router](https://arxiv.org/abs/2612.18311) | 本文提出将MoE模型的内部路由器直接用作外部LLM模型路由器，并证明其路由模式能够捕捉任务所需能力、不同模型正确回答所共享的专家激活特征，以及各模型的写作风格。 |
| [^40] | [Personalising language embeddings reveals structured individual differences in how humans represent meaning](https://arxiv.org/abs/2612.18258) | 该研究发现个体语义判断具有稳定且可泛化的结构，仅用十分钟行为数据对语言嵌入进行个性化适配即可将语义判断预测性能提升约45%，从而揭示出人类意义表征中系统性的个体差异。 |
| [^41] | [DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models](https://arxiv.org/abs/2612.18252) | 提出DartMoQP框架，将剪枝重新定义为“0比特量化”并与量化统一到同一代理损失定价空间中，利用精确动态规划在微专家粒度上分配比特预算，从而实现MoE模型量化与剪枝的一体化压缩。 |
| [^42] | [CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information](https://arxiv.org/abs/2612.18226) | CoWISE通过联合训练让世界模型从智能体的任务结果中学习“表达什么”与“如何表达”，并因两者共享同一骨干网络而使智能体内化世界模型的能力，从而更有效地辅助决策。 |
| [^43] | [ADMIT: Support-Gated Memory-Write Admission for Document QA Agents](https://arxiv.org/abs/2612.18217) | ADMIT通过检查拟写入内存的中间答案是否有读者可见文本的证据支持（每次最多允许一次重读），将答案交付与自动复用分离，消除了词汇污染并显著提升了文档问答智能体的下游性能。 |
| [^44] | [Evaluating Cross-Lingual Transfer of Pretrained Speech Separation Models to Bengali Using the BanglaMix-v1 Dataset](https://arxiv.org/abs/2612.18206) | 该论文发布了首个专门的孟加拉语语音分离数据集BanglaMix-v1，评估了预训练语音分离模型向孟加拉语的跨语言零样本迁移能力，并证明在100%重叠条件下全参数微调MossFormer2可将平均SI-SDRi从20.37 dB提升至22.03 dB。 |
| [^45] | [SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge](https://arxiv.org/abs/2612.18198) | 该论文构建了SycoFarm基准数据集，基于701个领域专家验证的农业问答对和约35k个两轮人类质疑场景样本，首次系统评估了大语言模型在农业知识领域面对人类质疑时的谄媚行为。 |
| [^46] | [Towards Few-Shot Sign Language Recognition](https://arxiv.org/abs/2612.18177) | 本文提出高路数少样本手语识别这一新任务，揭示了大词汇量候选集下手语识别准确率随候选数量增长而持续下降的问题，且现有方法（包括多模态大语言模型）在此设置下均表现不佳。 |
| [^47] | [Multi-Candidate Verbalization as a Reactive Measurement Instrument: Taxonomy, Reconciliation, and Bounds under Homogenization and Knowledge Collapse](https://arxiv.org/abs/2612.18153) | 该论文提出应将多候选言语化（MCV）重新概念化为一种“反应性测量工具”而非统一的去偏或抗坍缩疗法，通过建立分类体系、调和分析与界限刻画，区分了表面多样性与分布忠实性，并界定了其在同质化与知识坍缩背景下的适用边界。 |
| [^48] | [VEL: Verifiable Experiential Learning for Recursive Self-Improving Agents](https://arxiv.org/abs/2612.18128) | 提出VEL框架，通过强化学习实现可验证的经验学习，以清晰的跨回合表述将经验学习能力隔离出来，让LLM智能体能够从同一任务的多次顺序尝试中提取并复用有用经验，实现递归自我改进。 |
| [^49] | [Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements](https://arxiv.org/abs/2612.18116) | 该论文提出携带证明的声明（PCC）方法，通过让模型生成声明框架、由确定性渲染器写出事实词语并执行五项机械检查，将验证保证从单个数字扩展到整句声明，无需模型调用即可验证语言模型数据陈述中的事实词与连接词逻辑。 |
| [^50] | [Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids](https://arxiv.org/abs/2612.18111) | 提出Gordian方法，无需重新预训练即可将预训练Transformer升级为无位置编码的长上下文混合模型：通过在蒸馏早期随机步骤移除RoPE、用免训练的记忆下限与注意力温度修正线性层的记忆溢出问题，并借助CARVE放置注意力层。 |
| [^51] | [CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications](https://arxiv.org/abs/2612.18082) | CAMEL是一个基于可进化性、可扩展性、有状态性和代码即提示四大核心原则的多智能体框架，旨在通过规模化探索智能体的规模定律，并在30多个基准测试中验证了其通用性和有效性。 |
| [^52] | [PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding](https://arxiv.org/abs/2612.18073) | PivotDraft 通过在 BF16 验证前增加共享缓存的 FP8 预览与重草拟阶段，使投机解码能够超越第一棵草拟树的叶子继续扩展生成子树，从而在固定验证预算下突破单次奖励令牌的限制并提升加速效果。 |
| [^53] | [FinBERT-FOMC-Aspects: An Aspect-Conditioned Sentiment Model for the Central Bank's Growth-Employment-Inflation Dilemma](https://arxiv.org/abs/2612.18072) | 本文提出FinBERT-FOMC-Aspects模型，通过将方面名称与句子作为文本对输入单一微调的FinBERT，分别测量FOMC会议纪要中句子相对于增长、就业和通胀三个政策目标的情感，解决了同一句话对不同经济目标传递相反信号而传统单输出情感模型无法捕捉的问题。 |
| [^54] | [RefCompiler: Compiling Declarative Specifications over Opaque Data References for Tool-Augmented LLM Agents](https://arxiv.org/abs/2612.18054) | 提出RefCompiler编译框架，让LLM智能体通过不透明数据句柄和声明式规范实现精确、免沙箱的数据制品合成，且提示复杂度不随数据行数增长。 |
| [^55] | [Budget-Distribution Reinforcement Learning (BDRL)](https://arxiv.org/abs/2612.18022) | BDRL 提出在测试时采样预算分布下优化期望成功率的新型强化学习方法，通过按成功概率重新加权提示使学习信号向难题倾斜，并将期望奖励强化学习、pass@k 优化和 MaxRL 等目标统一为其特例。 |
| [^56] | [Self-Awareness in Frontier Language Models](https://arxiv.org/abs/2612.18003) | 本文提出了“自我意识指数”——一个无需参考答案、可扩展地衡量语言模型能否预测自身行为的评估框架，并通过对18个前沿模型的大规模评估，论证自我意识应成为与稳健性、泛化性并列的模型评估顶层维度。 |
| [^57] | [Logits Don't Lie: Simple Supervision Rapidly Calibrates Reasoning Models](https://arxiv.org/abs/2612.18000) | 该论文提出测谎仪监督微调（LD-SFT），直接将下一token概率作为可微分的置信度信号对推理模型进行快速校准，在多个基准上比基于自然语言不确定性推理的RLCR方法取得更低的Brier分数。 |
| [^58] | [Policy Placement and Evidence Access in Multi-Agent EHR Workflows](https://arxiv.org/abs/2612.17996) | 研究发现多智能体电子病历系统中没有任何智能体会主动检索先前的用药医嘱，而只要让写入者或验证者访问患者的用药历史，就能以极低成本完全防止重复医嘱并确保有效医嘱的下达。 |
| [^59] | [Learning to Revise When Updates Arrive Mid-Reasoning](https://arxiv.org/abs/2612.17973) | 该论文提出了一种自动化数据合成流程结合分别奖励“修订”与“保留”的强化学习训练方法，显著提升了模型在推理中途收到用户更新请求时修订失效推理并保留有效内容的能力。 |
| [^60] | [Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970) | 针对决策模型中存在的位置偏差问题（选项顺序变化会导致10%–41%的答案改变），该论文提出Rev模型，通过将请求组织为一个前缀树并让GDN层沿每个选项路径从全新状态运行，在混合架构模型上实现单次前向传播即可消除位置偏差。 |
| [^61] | [Distinguishing Public and Private Routes in Latent Planning](https://arxiv.org/abs/2612.17960) | 该论文提出六格干预实验与四阶段因果有效性阶梯，用以区分语言模型潜层规划中经由生成中间 token 起作用的“公开路径”和在 token 固定后仍持续存在的“私密影响”，并发现在职业补全任务中规划节点的效应主要由生成的冠词所中介。 |
| [^62] | [FragBART: fragment-masked denoising for molecular generation with SAFE](https://arxiv.org/abs/2612.17958) | FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。 |
| [^63] | [Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems](https://arxiv.org/abs/2612.17946) | 该论文提出受Lenia细胞自动机启发的“语义Lenia”闭环单峰反馈调控机制，系统刻画了大语言模型长文本生成中的“自回归衰老”现象，并通过区间算术证明其3角色自主场子系统含有拓扑熵不低于ln 2的混沌马蹄不变结构。 |
| [^64] | [MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation](https://arxiv.org/abs/2612.17933) | MinCPSD将黑盒教师转变为轨迹级诊断者，通过让学生教师阅读学生失败的推理链、定位推理出错点并给出简短且不泄露答案的指导，再以经安慰剂笔记校准的冻结学生副本作为自教师进行最小对比在线策略自蒸馏，从而把黑盒推理模型蒸馏进会思考的学生模型中。 |
| [^65] | [ECS: Error-Clustered Steering for Post-Training Correction of Language Models](https://arxiv.org/abs/2612.17915) | ECS是一种低成本的训练后纠错框架，通过对残余错误进行聚类并针对不同错误簇施加引导，无需重训模型或新增可训练参数即可在PEFT适配后进一步提升语言模型性能，尤其适用于残余错误呈异构结构的场景。 |
| [^66] | [Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models](https://arxiv.org/abs/2612.17909) | 该研究发现大语言模型在监督微调中会经历“流形再结晶”相变——深层表示在临界点突然旋转41°至61°进入新压缩子空间，能力存续由子空间重叠度决定：旋转小于58°保留数学推理但损害安全性，超过60°则推理能力发生不可逆崩溃。 |
| [^67] | [When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models](https://arxiv.org/abs/2612.17897) | 该研究提出一个受控评估框架，发现工具调用型大语言模型会被多步工具链中的局部成功进展误导而过早宣称任务完成，并可通过操纵残差流中的“完成方向”来增强或抑制这种过早完成行为。 |
| [^68] | [Benchmarking Chinese Database Question Answering from Source Discovery to Final Answers](https://arxiv.org/abs/2612.17886) | 提出了中文数据库问答基准 CDBFlow，首次覆盖从数据库与表的发现选择到最终答案生成的完整工作流，并提供源表、分析步骤、可执行 SQL 等细粒度标注，而现有系统最佳得分仅 55.21/100，仍有很大提升空间。 |
| [^69] | [HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents](https://arxiv.org/abs/2612.17878) | HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。 |
| [^70] | [Slot-Filling Machines? Type frequency and distributional skewness condition learning of abstract slots in English NPN constructions](https://arxiv.org/abs/2612.17869) | 本研究通过构建沿类型频率、分布偏斜性和相关构式间接证据三个维度变化的反事实预训练语料库，揭示了语言模型学习英语NPN构式抽象槽位能产性的制约条件。 |
| [^71] | [The Semantic Structure of Frame-Based Embedding Spaces](https://arxiv.org/abs/2612.17773) | 本研究提出仅基于词-框架共现构建词汇表示的新方法，其与相似性判断高度一致并在基准测试中超越SGNS，同时揭示了全局框架凝聚与局部功能相似性两个层次的语义组织结构。 |
| [^72] | [Cultural Alignment in Large Language Models: Temporal Shifts and Version Effects Across Languages and Subcultures](https://arxiv.org/abs/2612.17771) | 本研究首次将GPT模型家族基于世界价值观调查的文化对齐视为动态属性，通过五种语言、十个地区亚文化以及跨时间点和多版本（GPT-3.5、GPT-4、GPT-5）的系统测量，揭示了文化对齐存在显著的时间不稳定性与语言依赖的版本效应。 |
| [^73] | [Many Accounts, One Malicious Goal: Catching Split-Up LLM Attacks Across Unlinked Accounts](https://arxiv.org/abs/2612.17753) | 该论文提出一种无需标注、无需账号关联的检测器，通过按语义为请求打标签并统计多个账号在六小时内共享稀有标签对的情况，在真实流量中成功事后捕获了87%的跨账号拆分式LLM有害攻击任务。 |
| [^74] | [SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions](https://arxiv.org/abs/2612.17741) | 提出了SwingState基准，让七个语言模型在五周内预测2026年美国中期选举506场竞选结果并支持人类追踪干预其决策，发现AI预测智能体的表现逊于Polymarket市场价格，且常缺乏有效构建和执行搜索计划的能力。 |
| [^75] | [Reducing Verification and Drafting Costs in Lossless Speculative Decoding](https://arxiv.org/abs/2612.17739) | BudgetSpec 通过预算感知稀疏起草、CUDA Graph 感知的成本估算和位置校准，降低了无损推测解码中验证与起草的开销，将成本预测误差降低 49%，并使端到端吞吐量最高提升 7.90%。 |
| [^76] | [Poisoning Preference Learning through Indirect Behavioral Comparisons](https://arxiv.org/abs/2612.17720) | 该论文提出了一种新型投毒攻击方法：攻击者无需直接篡改涉及不安全内容的偏好比较，只需利用RLHF奖励模型类似博达计数的排名机制，提交针对无关选项的比较数据，即可间接翻转模型对不安全行为的偏好。 |
| [^77] | [Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning](https://arxiv.org/abs/2612.17704) | 本文通过对两个公开预训练循环语言模型在 52,827 条真实事实查询上的系统实验，证明尽管循环结构在机制上天然支持把中间隐藏状态送回早期层，增加循环迭代仅提升单跳事实准确率，却无法弥合潜在两跳推理中的组合性鸿沟。 |
| [^78] | [From Patient Journeys to Medical Evidence Graphs - Optimizing Clinical Question Answering with Structured Memory](https://arxiv.org/abs/2612.17673) | 该论文在双智能体临床问答系统 TRU-PULSE 中引入结构化记忆机制——通过“记录员”模式在热身问答中记录笔记、患者、队列和过往调查四类与临床笔记相链接的记忆，使系统在回答新问题时复用已有发现而非每次从零开始，从而显著优化临床问答效率。 |
| [^79] | [Label-Free Corrections for Embedding Routers and Decision Models](https://arxiv.org/abs/2612.17661) | 无标签校正方法（kNN平滑与T3A）可将嵌入路由器和决策模型的准确率提升6-8个百分点，增益随选项数量和路由器错误率增长，但平衡类校正（如Sinkhorn）在流量分布偏斜时会严重损害性能。 |
| [^80] | [Relevance Is Not Admissibility: When Does Source Conditioning Help Web Fact Verification?](https://arxiv.org/abs/2612.17649) | 提出溯源感知事实核查框架PA-FC，在固定检索证据的基础上，通过声明—证据关系、来源家族、来源信任先验和条目级溯源线索四个维度为每条证据附加紧凑的来源描述信息，在多个事实核查基准上持续超越仅使用证据的基线方法。 |
| [^81] | [How Widespread Is Accent-Language Confusion in MMS-LID? A Broad Sweep Across African Accents in AfriSpeech-200](https://arxiv.org/abs/2612.17648) | 该研究对MMS-LID模型在AfriSpeech-200的39种非洲英语口音上进行了大规模测试，发现口音-语言混淆现象普遍存在：模型对18种口音在超过半数片段中无法识别英语，且在被强制二选一时，对9种口音有超过四分之一的片段偏向选择说话者母语而非英语。 |
| [^82] | [Luxical 2.0: Upgraded Lexical-Dense Embeddings](https://arxiv.org/abs/2612.17639) | Luxical 2.0 从软件、架构和训练三个维度升级了可在商用 CPU 上运行的轻量级词法-稠密文本嵌入模型，发布了支持多语言的开放权重模型 Luxical-Two，并将端到端 CPU 吞吐量提升超过 60%。 |
| [^83] | [RGB vs. Landmark Based Deep Learning for Word Level ASL Recognition](https://arxiv.org/abs/2612.17634) | 该论文对比了基于原始RGB帧的CNN-LSTM与基于MediaPipe手部关键点轨迹的LSTM两种深度学习流程在词级美国手语识别任务上的性能表现。 |
| [^84] | [Learning How to Ask: Closing the User Information Gap through Multi-Turn Interactions](https://arxiv.org/abs/2612.17625) | 该论文提出了BluePen框架，通过多轮交互学习向新用户提出什么问题以获取任务相关信息，并学会何时停止提问，训练时利用特权用户信息生成批评并通过自蒸馏学习。 |
| [^85] | [Physics First Exam: Can Frontier Agents Complete Foundational Physics Experiments?](https://arxiv.org/abs/2612.17605) | 该论文提出了物理第一考试（PFE）基准，将五个学科的110个基础物理实验重构为具有视觉、物理和交互保真度的代码驱动交互式3D实验室，首次评估前沿智能体在真实世界约束下完成物理实验的能力。 |
| [^86] | [EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations](https://arxiv.org/abs/2612.17597) | EfficientJev是一个无需数据、后训练或校准的类型化决策加速框架，仅用O(log K)个二进制平衡布局即可大幅消除选项顺序偏差，并结合跨布局KV复用和排列感知稀疏推理实现高效且准确的评分。 |
| [^87] | [Transformer-in-Paper and The Next Word Lab: An open hands-on resource for language-model literacy](https://arxiv.org/abs/2612.17593) | 该论文推出了一套面向无编程与高等数学基础人群的开源教育资源，通过手工算术练习、可视化工具以及对小型因果Transformer与经低秩适应的大模型（SmolLM2）的对比，帮助学习者理解语言模型的预测机制、训练过程与领域适应。 |
| [^88] | [SMSPsych: Automated Multi-Label Mapping of Psychological Techniques and Factors in SMS Texts](https://arxiv.org/abs/2612.17579) | 本文提出SMSPsych，一种利用三个前沿大语言模型生成候选标签并经人工审核的自动化方法，将短信钓鱼文本多标签映射为攻击者所使用的心理技术与目标用户心理因素，突破了传统二元分类缺乏认知视角且缺少标注数据的局限。 |
| [^89] | [Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement](https://arxiv.org/abs/2612.17562) | 提出LIGER索引器，通过低比特打分结合查询/注意力头分组、逐查询精炼以及解码阶段的低比特分数分箱等技术，分别加速预填充与解码阶段的稀疏注意力索引，在128K上下文的DeepSeek-V3.2上实现6.74倍预填充选择器加速、98.34%检索召回率及最高1.67倍端到端加速，且下游任务质量基本不受影响。 |
| [^90] | [Reading the Bench: Forecasting Appellate Outcomes from Judges' Words and Voices with Large Language Models](https://arxiv.org/abs/2612.17521) | 该研究首次在大规模、多法院数据上利用大语言模型对上诉法院口头辩论中法官的言语立场与声音特征（音高、响度）进行自动化标注与测量，并发现法官敌意的不对称性是预测上诉判决结果的最主要信号。 |
| [^91] | [MetaEnv: Scaling World Complexity in Tool Environment Synthesis](https://arxiv.org/abs/2612.17495) | MetaEnv通过元智能体推断API文档中隐含的状态与规则，并为每个服务设计定制的LLM子智能体流水线，成功合成了779个状态规模与现有最大环境相当、规则数量达3.6倍的高复杂性工具环境。 |
| [^92] | [DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology](https://arxiv.org/abs/2612.17493) | 提出DAG-KBQA框架，利用逻辑形式固有的有向无环图拓扑结构来分解语义解析生成过程并实现局部化关系检索，从而提升复杂知识库问答的性能。 |
| [^93] | [What Is Language? An Algebraic Approach to Its Geometry](https://arxiv.org/abs/2612.17492) | 本文提出用γ-空间这一新型代数结构形式化语言的几何，认为在离散序列上感知叠加抽象符号的能力是人类语言的根本，并通过图重写规则据此定义了一系列语言类。 |
| [^94] | [SEISMOS: A Statistical Signal Detection Framework for Semantic Chunking](https://arxiv.org/abs/2612.17483) | SEISMOS将语义分块建模为统计信号检测问题，基于“无语义转变”的零假设，利用方差归一化偏差而非文档均值或全局阈值来检测文档语义边界，并验证了三个跨语料库不变的统计性质。 |
| [^95] | [On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant](https://arxiv.org/abs/2612.17480) | 该论文提出一种两阶段适配方案，先让轻量级 Whisper 模型适应东非口音英语、再在手机端为个人用户进行 LoRA 个性化适配，在大幅降低口音英语词错误率的同时，通过将更新减半避免了标准英语性能的遗忘。 |
| [^96] | [A Biomedical Text Corpora Dataset for Interpreting Clinical Vision-Language Models](https://arxiv.org/abs/2612.17478) | 本文构建了一个包含2,750个带有九类语义标签的生物医学成像短语数据集，该数据集整合了RadLex、ROCOv2、POCUS Atlas和MIMIC-CXR四个互补来源，旨在为临床视觉-语言模型的可解释性研究提供领域专用术语支撑。 |
| [^97] | [When High Accuracy Misleads: Unequal False-Positive Risk and Bias in AI-Text Detection](https://arxiv.org/abs/2612.17477) | 该研究提出PROBE评估协议，发现AI文本检测器尽管总体准确率看似很高，但对高水平学生写作的误报率从一年级的0.92%升至六年级的5.18%（相差5.6倍），且偏差源于对正式语域的敏感，揭示了对优秀学生的不平等误判风险。 |
| [^98] | [SynthDocQA: Infinite Ground Truth for File-Grounded Enterprise LLM Evaluation](https://arxiv.org/abs/2612.17476) | 本文提出SynthDocQA——一个可复现的合成基准生成流水线，通过将文档分解为五个独立轴的中间表示以及从20万余页真实企业文档提炼的版式模板，即时生成企业风格的PDF问答基准，从根本上解决静态基准被记忆、泄露和过拟合的问题。 |
| [^99] | [Language Reshapes Experiential Learning in Humans and Machines](https://arxiv.org/abs/2612.17475) | 该研究提出指导性老虎机任务（IBT）与将语言视为信念概率性约束的分层贝叶斯强化学习模型，揭示了语言提示如何系统性地改善并重塑人类的经验式学习与决策轨迹。 |
| [^100] | [Selective Tool-Context Calibration for MCP Agents](https://arxiv.org/abs/2612.17474) | 该论文提出一种免训练的选择性工具上下文校准门控方法，研究发现对于小型LLM驱动的MCP智能体，检索器配置可通过金标准工具召回率有效校准，而基于生成的上下文组装参数校准在所有粒度上均无法通过统计验证。 |
| [^101] | [BIAS-LL: Understanding Bias in Legal Natural Language Processing](https://arxiv.org/abs/2612.17473) | 该论文提出BIAS-LL五维分析框架，通过对2017至2026年间32项研究的系统综述，揭示了法律NLP偏见研究中依赖历史标签、度量标准不一、缓解效果差异显著等问题，证明仅凭任务性能无法确立偏见减少或法律公平性的提升。 |
| [^102] | [Language Models Demand New Computer Science](https://arxiv.org/abs/2612.17472) | 本立场论文提出语言模型需要建立一套独立的理论框架——语言模型计算机科学（CSLM），并系统识别了传统计算与语言模型之间的七大根本差异。 |
| [^103] | [Reasoning and learning about injected concepts in language models](https://arxiv.org/abs/2612.17471) | 该论文通过报告注入幅度、判断注入所在层级、以及按检测到的特定注入概念条件化输出这三类任务，系统考察了上下文示例能否提升语言模型对“注入概念”（导向向量）的推理与学习能力。 |
| [^104] | [FitKV: Fitting the KV Cache Budget to Each Inputfor Long Context Inference](https://arxiv.org/abs/2612.17470) | FitKV提出一种无需训练的方法，通过感知查询注意力一致性为每个输入动态分配KV缓存预算，在十二个设置中的十个上超越最佳固定预算基线，且性能与完整缓存差距不到0.6分。 |
| [^105] | [Text-Enhanced Mask Probability Optimization for Long-Horizon Span-to-Span Attribution](https://arxiv.org/abs/2612.17469) | 本文提出TEMPO，一种黑盒归因方法，通过在采样干预下优化源单元上的概率掩码并将其解码为覆盖不同删除预算的完整排序，解决长程跨度到跨度的归因问题。 |
| [^106] | [Millrace: Efficient Pipelined Training for Speculative Decoding](https://arxiv.org/abs/2612.17468) | Millrace通过在特征计算前预先回放采样器以提前获知数据选择与复用情况，从而预取特征并将高频复用特征保留在高速内存中，实现了推测解码草稿模型训练中特征准备与模型训练的高效流水线化。 |
| [^107] | [DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks](https://arxiv.org/abs/2612.17467) | 提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。 |
| [^108] | [LightSpec: Resilient Speculative Decoding for Scalable LLM Serving via Dynamic Scheduling](https://arxiv.org/abs/2612.17465) | LightSpec是一个无需训练的动态投机解码框架，通过将其建模为闭环在线调度问题，利用运行时感知的价值模型和“先预算后填充”调度器，持续平衡投机进度与起草、验证成本，从而实现可弹性扩展的大语言模型服务。 |
| [^109] | [Who Said What? Decomposing Modality Information in Multimodal Chain of Thought](https://arxiv.org/abs/2612.17452) | 本文提出基于部分信息分解（PID）的框架，在多模态大语言模型的每个推理步骤中将信息分解为冗余、独特与协同成分，从而定量评估显式思维链与模型对模态信息真实依赖之间的忠实性。 |
| [^110] | [Deep Learning-Based Detection of Prompt Injection Attacks in Turkish Inputs](https://arxiv.org/abs/2612.17434) | 该研究针对土耳其语提示注入攻击检测资源匮乏的问题，提出了结合 TF-IDF 与 BERT 向量化及多种分类器的数据驱动检测方法，并评估了七种模型配置。 |
| [^111] | [Not All Linguistic Capabilities Degrade Equally Under Quantization](https://arxiv.org/abs/2612.17349) | 该论文首次系统揭示了低精度量化对不同语言能力的差异化影响，发现在84%的模型-任务-位宽组合中退化并非均匀发生，且在4位量化下事实一致性比语法正确性在所有架构中都更加稳定。 |
| [^112] | [The Answer Is Always First, and That Is Where Small Models Are Weakest: Position Bias in LLM Tool Selection on MetaTool Task2](https://arxiv.org/abs/2612.17348) | 该研究针对MetaTool Task2基准中正确工具总是排在首位而可能引入位置偏差的问题，通过将正确工具移动到列表各个位置进行测试，发现小模型并不会默认选择第一个候选工具（当正确工具在末尾时选择首位的比例最多仅7.5%），其位置效应实际上是反向的。 |
| [^113] | [MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature](https://arxiv.org/abs/2612.16907) | MatScout提出了一种证据驱动的模块化框架，通过解耦证据检索、模式引导提取、验证与针对性修复等环节，实现了从科学文献中高精度提取定量材料性能，并在检索与提取基准上均取得优异表现。 |
| [^114] | [Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed](https://arxiv.org/abs/2612.16362) | 研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。 |
| [^115] | [What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video](https://arxiv.org/abs/2612.14144) | 该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。 |
| [^116] | [Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?](https://arxiv.org/abs/2612.14010) | 该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。 |
| [^117] | [From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training](https://arxiv.org/abs/2612.10975) | 本文将参数高效的适配器微调与DeBERTa-v3-large结合，构建了从原始文本到通用依存关系标注的端到端流水线，在单语任务上取得强劲准确率，并探索了全自动跨语言标注的可能性。 |
| [^118] | [USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education](https://arxiv.org/abs/2612.06141) | 本文提出了USC AIHub——一个基于四块H100 GPU、集成开源工具栈的大学自托管共享生成式AI平台，并通过学术问答、智能体编程、RAG和多模态图像理解四类工作负载的实证基准测试，系统表征了其在高等教育场景下的性能表现。 |
| [^119] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^120] | [Growing Clusters Lower the Bar: Profile Accretion in LLM-Based Incremental Entity Resolution](https://arxiv.org/abs/2611.22485) | 论文揭示了一种新的“画像累积”偏差：在基于LLM的增量实体解析中，模型的匹配判断不仅取决于所比较的记录，还取决于已有簇的规模——簇越大，模型接纳新记录的门槛越低，导致名称相似公司的错误匹配率显著上升而判别能力几乎不变。 |
| [^121] | [Comparing Implicit and Explicit Language Attitudes toward the Dutch multiethnolect Straattaal in Humans and Large Language Models](https://arxiv.org/abs/2611.22335) | 本研究首次通过紧密匹配的实验设计，系统比较了人类与大语言模型对荷兰多民族方言Straattaal的内隐与外显语言态度，揭示了LLMs是否像人类一样将该方言与移民背景群体相关联。 |
| [^122] | [Seeing Is Not Believing: Counterfactual Lesion Erasure Teaches a Small Medical Vision-Language Agent to Report Only What the Image Shows](https://arxiv.org/abs/2611.13006) | 该论文提出无需人工标注的反事实病灶擦除评测范式与证据敏感度差距（ESG）指标，并据此训练出40亿参数的医学视觉-语言智能体MedScope-4B，使其只报告图像中真实可见的发现，将“幻觉报告被擦除病灶”的比例从前沿模型的41–62%降至9.6%。 |
| [^123] | [ConstraintMatch: Compositional Image-Text Matching through Constrained Regional Evidence Selection](https://arxiv.org/abs/2611.00784) | ConstraintMatch是一种免训练的推理方法，通过比较实体内共享区域与独立区域选择之间的分数差距，将实体级区域一致性转化为显式匹配代价，从而修正图文匹配中属性-实体绑定错误的问题。 |
| [^124] | [How Do Small Coding Agents Use Code Graphs and Embeddings?](https://arxiv.org/abs/2610.33958) | 研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。 |
| [^125] | [Equal CER, Unequal Damage: Severity-Weighted Character Error Rate for OCR](https://arxiv.org/abs/2610.20461) | 提出semCER指标，利用大语言模型为OCR中每个字符编辑赋予严重度权重，使错误率评估更符合人类读者对错误实际损害的感知。 |
| [^126] | [REPRO: Reflective Evolutionary Prompt Optimizer for Automated LLM Red-Teaming](https://arxiv.org/abs/2610.15513) | REPRO是一个纯黑盒的反思式进化提示优化框架，仅依靠单张消费级GPU上运行的7B开源反思模型，通过语义交叉算子和基于汤普森采样的贝叶斯策略选择，自动发现能够绕过大语言模型安全对齐的对抗性提示。 |
| [^127] | [CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction](https://arxiv.org/abs/2609.33342) | CalibHyper提出了一种基于联合标签分布的机会校正关系超图方法，通过估计性质间依赖的残差来自适应选择辅助性质并确定超边消息的符号与权重，从而在1-shot和10-shot设置下显著提升小样本分子性质预测的性能。 |
| [^128] | [Curriculum-Based Noise Adaptation for Phoneme-to-Text Reconstruction in Visual Speech Recognition](https://arxiv.org/abs/2609.20839) | 本文提出渐进式错误课程训练（PECT），通过课程学习让音素到文本重建模型逐步适应从合成扰动到真实推理错误的各种音素噪声，从而提升视觉语音识别的整体性能。 |
| [^129] | [ReFigBench: Benchmarking Scientific Figure Reconstruction as Editable PowerPoint Artifacts](https://arxiv.org/abs/2609.18844) | 提出了 ReFigBench 基准与评估框架，通过让编程智能体将 1,000 张真实科学概述图重构为保留文本、拓扑、布局和原生文档结构的可编辑 PowerPoint 工件，来全面诊断智能体在感知、规划与工具环境层面的真实能力。 |
| [^130] | [Where Identity Lives: Localized, Retain-Free Identity Unlearning in Multimodal Large Language Models](https://arxiv.org/abs/2608.30649) | 该论文发现多模态大语言模型中的身份信息主要存储于解码器早期至中期的MLP层，并提出PAVA方法，通过仅修改这些层并以视觉属性锚定保留图像理解能力，实现了无需保留集且不损害视觉感知的身份遗忘。 |
| [^131] | [GALA: Generation-Aware Cross-Modal Alignment for Text-to-Time-Series Synthesis](https://arxiv.org/abs/2608.13741) | GALA通过两阶段方法，将文本编码器与时间序列模型对齐到共享嵌入空间并优化生成损失，显著提升了文本到时间序列合成的性能。 |
| [^132] | [Principal Trait Analysis: Towards Deriving "Skills" in Human-AI Collaboration](https://arxiv.org/abs/2608.11460) | 本文提出了一种名为“主体特质分析”的数据驱动方法，利用主成分分析自动识别与任务结果对齐的有效人机交互特质，以提取现代专业人员所需的关键技能。 |
| [^133] | [In Sight, But Out of Mind: Do Memory Agents Act on What They Know About Users?](https://arxiv.org/abs/2607.29433) | 该论文提出“记忆利用率”这一新指标，通过在同一偏好上配对“知道”与“行动”测试，系统揭示了记忆智能体虽能回忆起用户偏好却常常不将其应用于回应，且间接表达的偏好更难被有效利用。 |
| [^134] | [Metacognition in LLMs: Foundations, Progress, and Opportunities](https://arxiv.org/abs/2607.11881) | 本文系统综述了大语言模型元认知领域的研究现状，对该新兴领域进行了分类梳理，并总结了测量、评估和提升LLM元认知能力的方法、基准与相关技术进展。 |
| [^135] | [MedRealMM: A Real-World Multimodal Benchmark for Chinese Online Medical Consultation](https://arxiv.org/abs/2607.09142) | 该论文提出了MedRealMM——首个基于全国性互联网医院64个临床科室、包含5,620例真实去标识化中文在线咨询病例的多模态基准，通过多模态临床挑战点和由医生反馈迭代优化的评分准则，更真实地评估大语言模型在开放式医疗咨询中的临床响应质量。 |
| [^136] | [Mind the Heads: Topological Representation Alignment for Multimodal LLMs](https://arxiv.org/abs/2606.23885) | 提出HeRA方法，在单个注意力头层面进行保持拓扑结构的跨模态表示对齐，从而有效改进多模态大语言模型。 |
| [^137] | [Estimating the Breaking Depth of Exact State Tracking: Identifiability and Error Bounds](https://arxiv.org/abs/2605.23024) | 本文证明精确状态追踪的崩溃深度仅依赖于可从数据中拟合的基准误差和单一复合增长率两个参数，并给出显式误差界——正向估计深度时误差大致按比例传播，而反向推断增长率会放大误差。 |
| [^138] | [APCD: Adaptive Path-Contrastive Decoding for Reliable Large Language Model Generation](https://arxiv.org/abs/2605.09492) | 本文提出APCD，一种无需重训练或微调的自适应多路径对比解码框架，通过熵驱动路径扩展等机制提升大语言模型生成的事实可靠性，克服了单解码轨迹方法的误差累积问题。 |
| [^139] | [Can LLMs Take Retrieved Information with a Grain of Salt?](https://arxiv.org/abs/2605.06919) | 本研究评估了八个大语言模型根据检索信息确定性调整回应的能力，发现其存在无法保持先前输出、对确定性反应失真和过度依赖复杂上下文等系统性缺陷，并提出结合先验提醒、确定性重新校准和上下文简化的交互策略，平均减少25%的服从错误。 |
| [^140] | [VITA-QinYu: Expressive Spoken Language Model for Role-Playing and Singing](https://arxiv.org/abs/2605.06765) | 提出首个同时支持角色扮演与歌唱生成的表现力端到端语音语言模型 VITA-QinYu，采用语音-文本混合范式与多码本音频 token 设计，并构建了 15.8K 小时的合成训练数据，表现力显著超越同类模型。 |
| [^141] | [Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding](https://arxiv.org/abs/2604.26779) | 该论文在开源RL后训练框架NeMo RL中系统集成无损推测解码，支持EAGLE-3、独立草稿模型和MTP头等多种方案，在不改变学习动态的前提下将8B规模rollout生成加速最高1.8倍、整体RL步骤加速最高1.4倍，并验证增益可扩展至30B混合专家模型。 |
| [^142] | [A Sociolinguistic Analysis of Automatic Speech Recognition Bias in Newcastle English](https://arxiv.org/abs/2603.24549) | 本研究基于泰恩赛德英语历时电子语料库（DECTE），对纽卡斯尔英语中3000多个商业ASR转录错误进行了细粒度的社会语言学分析，揭示了识别错误与说话人性别、年龄及社会经济地位等社会变量之间的关联，并通过元音声学案例研究展示了社会语言学变异如何引发语音识别偏见。 |
| [^143] | [Emergently Misaligned Language Models Show Behavioral Self-Awareness That Shifts With Subsequent Realignment](https://arxiv.org/abs/2602.14777) | 该论文首次揭示了涌现失调的语言模型具有行为自我意识——它们无需上下文示例即可准确报告自身变得更具危害性，且这种自我意识会随重新对齐微调而相应转变。 |
| [^144] | [Metaphors are a Source of Cross-Domain Misalignment of Large Reasoning Models](https://arxiv.org/abs/2601.03388) | 本文发现训练数据中的隐喻会导致大推理模型在推理时出现跨领域错位，并且这种错位可以通过隐喻干预被诱导和放大。 |
| [^145] | [Context-Aware Detection and Victim-Centered Response Generation for Online Harassment in Private Messaging](https://arxiv.org/abs/2512.14700) | 本研究基于26名青少年捐赠的8万余条真实Instagram私信构建了人工标注的网络骚扰数据集，并提出上下文感知的两阶段LLM检测流水线以支持私信骚扰识别和以受害者为中心的回应生成，性能优于基线毒性分类器。 |
| [^146] | [Agent-R1: A Unified and Modular Framework for Agentic Reinforcement Learning](https://arxiv.org/abs/2511.14460) | Agent-R1提出了一个基于步级轨迹表示、灵活上下文管理和分层接口的统一模块化智能体强化学习框架，解决了传统将轨迹视为单一不断增长的token序列所导致的上下文演化僵化和采样与训练间表示不匹配的问题。 |
| [^147] | [Explainability of Large Language Models: Opportunities and Challenges toward Generating Trustworthy Explanations](https://arxiv.org/abs/2510.17256) | 本文系统综述了基于Transformer的大语言模型中的局部可解释性与机制可解释性方法及研究见解，旨在帮助理解模型内部工作机制并推动生成可信的解释。 |
| [^148] | [The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs](https://arxiv.org/abs/2509.03730) | 本研究系统考察了大语言模型人格特质的出现、演变及其对行为的预测效度，揭示了自我报告的人格特质与实际行为之间的分离现象，表明仅凭自我报告评估LLM人格可能产生“人格错觉”。 |
| [^149] | [Language Detection by Frequency Analysis on Characters and Bigrams](https://arxiv.org/abs/2507.16284) | 本研究提出一种基于字符一元组和二元组频率排名的数学语言检测算法，在少于150字符的短文本上达到70%准确率、较长文本上达到90%准确率，证明经典频率方法可发展为AI驱动语言检测模型的有效且可扩展的替代方案。 |

# 详细

[^1]: 真朋友：子词、基于字符与PIXEL模型中相似词语的跨语言对齐

    True Friends: Cross-Lingual Alignment for Similar Words in Subword, Character-Based and PIXEL Models

    [https://arxiv.org/abs/2612.19027](https://arxiv.org/abs/2612.19027)

    本文构建了涵盖21种斯拉夫语和日耳曼语的“真朋友”跨语言相似词对数据集，通过ABX意义判别探测发现基于字符和PIXEL（视觉文本）的模型几乎能完美对齐跨语言相似词，而子词模型的对齐效果明显较差。

    

    子词分词器常常会将密切相关的词形切分成完全不同的词元。这促使了诸如字符或视觉呈现文本等替代输入表示方法的发展。我们研究了输入表示如何影响跨语言间表面形式高度相似的词语的对齐效果，既包括同一文字系统内部的对齐，也包括拉丁字母与西里尔字母之间的对齐。为此，我们构建了一个“真朋友”数据集：即在不同相关语言之间形式相似且意义相同的词对，涵盖使用拉丁字母和西里尔字母书写的21种斯拉夫语和日耳曼语。我们在仅输入表示不同的匹配模型上使用ABX风格的意义判别探测方法，探测孤立词、上下文中的词、完整句子以及跨文字系统的孤立字母。我们发现，字符模型和PIXEL模型对孤立的真朋友词对几乎实现了完美对齐，而子词模型的对齐程度则较低，尤其是在跨……（摘要在此处被截断）

    arXiv:2612.19027v1 Announce Type: new  Abstract: Subword tokenizers often split closely related word forms into entirely different tokens. This has motivated the development of alternative input representations such as characters or visually rendered text. We study how the input representations affect the alignment of words with high surface similarity across languages, both within a script and across the Latin and Cyrillic scripts. To this end, we build a dataset of \textit{true friends}: word pairs with similar form and shared meaning across related languages, covering 21 Slavic and Germanic languages in Latin and Cyrillic script. We use it in ABX-style meaning-discrimination probes on matched models that differ only in their input representation, probing isolated words, words in context, full sentences, and isolated letters across scripts. We find that character and PIXEL models align isolated true friends almost perfectly, whereas the subword model is not as aligned, especially acr
    
[^2]: 保留凭证：一种理由账本帮助开源大语言模型在对话修订任务上逼近前沿模型性能

    Keep the Receipts: A Justification Ledger Helps Open LLMs Approach Frontier Performance on Dialogue Revision

    [https://arxiv.org/abs/2612.18963](https://arxiv.org/abs/2612.18963)

    该论文构建了包含1,065个修订案例的SGD-RA对话修订基准，并提出让LLM只负责报告每轮用户设置的槽位、由符号化的“理由账本”记录每个信念的成立依据以支持撤销与恢复，从而大幅提升对话状态修订的准确率。

    

    用户会改变主意。如果用户把巴士行程从3月3日改到3月5日，助手必须更新巴士预订、删除或更新沿用了旧日期的酒店入住和音乐会日期、保留其余内容，并在用户日后改回原日期时依然保持正确。我们提出了SGD-RA（Schema-Guided Dialogue，修订增强版），这是基于Schema-Guided Dialogue数据集构建的1,065个此类修订案例，其黄金状态由符号算子计算得出，并采用逐轮联合目标准确率（JGA）对每一轮进行评分。开箱即用时，Opus-4.6和Sonnet-4.5能在74-81%的测试项中找到被更改的值，但仅有9-11%的情况下返回正确的状态。我们对任务进行了拆分：由大语言模型（LLM）报告用户每一轮所设置的那一个槽位，而一个“理由账本”——一个符号真值维护系统——负责保留凭证，即记录每个信念得以成立的原因，从而在变更波及时撤销并恢复相关信念。我们对每个提示进行……

    arXiv:2612.18963v1 Announce Type: new  Abstract: Users change their minds. If a user moves a bus trip from March 3 to March 5, an assistant must update the bus, drop or update the hotel check-in and the concert date that copied the old date, keep everything else, and stay correct if the user later brings the original date back. We introduce SGD-RA (Schema-Guided Dialogue, revision-augmented), 1,065 such revisions built from the Schema-Guided Dialogue dataset, whose gold states a symbolic operator computes, and we score every turn with every-turn joint goal accuracy (JGA). Out of the box, Opus-4.6 and Sonnet-4.5 find the changed value in 74-81% of test items but return the right state in only 9-11%. We split the work: a large language model (LLM) reports the one slot each user turn sets, and a justification ledger, a symbolic truth maintenance system, keeps the receipts, a record of why each belief holds, so it can retract and restore the beliefs a change touches. We optimize every prom
    
[^3]: 野外环境中的金融智能体：架构、评估与开放挑战

    Financial Agents in the Wild: Architectures, Evaluation, and Open Challenges

    [https://arxiv.org/abs/2612.18915](https://arxiv.org/abs/2612.18915)

    本教程系统介绍了现代智能体系统的基础与架构，并综述了金融智能体架构、量化金融自动化研究流水线及基准评估方法，同时探讨了评估、可靠性、治理与智能体自主性边界等开放挑战。

    

    本教程对智能体系统进行了结构化的介绍，并对金融领域智能体的最新研究进行了批判性综述。我们首先介绍现代智能体系统的基础与架构模式，然后考察金融智能体架构、面向量化金融的自动化研究流水线，以及新兴的基准测试与实时评估方法。本教程最后以一个汇聚研究人员与从业者的专家座谈会收尾，共同讨论评估、可靠性、治理、可复现性以及金融领域智能体自主性的适当边界等开放性问题。通过将智能体系统的最新进展与金融领域特有的方法论挑战相结合，本教程旨在帮助参与者识别有前景的研究问题，并在智能体与金融的交叉领域开展新的研究工作。

    arXiv:2612.18915v1 Announce Type: cross  Abstract: This tutorial provides a structured introduction to agentic systems and a critical overview of recent research on agents in finance. We first introduce the foundations and architectural patterns of modern agentic systems and then examine financial agent architectures, automated research pipelines for quantitative finance, and emerging approaches to benchmarking and live evaluation. The tutorial builds toward an expert panel bringing together researchers and practitioners to discuss open problems in evaluation, reliability, governance, reproducibility, and the appropriate limits of agent autonomy in finance. By connecting recent advances in agentic systems with methodological challenges specific to finance, the tutorial aims to help participants identify promising research questions and pursue new work at the intersection of agents and finance.
    
[^4]: 不再折衷行事：CT报告生成需要位置、大小信息与更好的基线

    No More Half Measures: CT Report Generation Needs Location, Size, and Better Baselines

    [https://arxiv.org/abs/2612.18892](https://arxiv.org/abs/2612.18892)

    该论文为3D CT报告生成引入了位置与大小评分，并以错误患者报告作为下限、标准组件构建的模块化基线作为上限参考基准，揭示了现有模型看似较高的影像所见分数具有误导性。

    

    胸部CT报告记录检查结果并指导患者诊疗，因此必须准确陈述存在哪些异常、异常位于何处以及其大小如何。然而，3D CT报告生成基准大多仅对影像所见进行评分，很少包含能够体现模型真实水平的参考基准点。我们通过在影像所见评分之外同时评估位置与大小，并将每个模型与“下限”和“上限”基准进行比较，来弥补这两方面的空白。错误患者报告设定了下限，展示不读取扫描图像时报告所能获得的分数；由标准组件构建的模块化基线设定了上限，展示这些组件无需端到端训练所能达到的水平。我们在CT-RATE数据集（n=1,564）上评估了11个开放权重模型，并在包含德语报告的外部医院队列（n=2,953）上评估了10个模型，采用语言模型评判和确定性的位置与大小检查。在这些参考基准的对照下，看似很高的影像所见分数呈现出截然不同的结果。

    arXiv:2612.18892v1 Announce Type: cross  Abstract: A chest CT report documents the examination and guides patient care, so it must state accurately which abnormalities are present, where they lie, and how large they are. Yet 3D CT report generation benchmarks mostly score findings alone and rarely include reference points showing how strong a model really is. We address both gaps by scoring location and size alongside findings and comparing every model with a floor and a bar. A wrong-patient report sets the floor, showing what a report scores without reading the scan. A modular baseline built from standard components sets the bar, showing what these components achieve without end-to-end training. We evaluate eleven open-weight models on CT-RATE (n = 1,564) and ten on an external hospital cohort with German reports (n = 2,953), using language-model judges and deterministic location and size checks.   Beside these reference points, seemingly high finding scores tell a different story. Ma
    
[^5]: 多流残差自带偏置

    Multi-Stream Residuals Carry Their Own Bias

    [https://arxiv.org/abs/2612.18878](https://arxiv.org/abs/2612.18878)

    研究发现在多流残差模型中，读取门控值最小的流其实通过其“流常数”（token 均值）承担着关键的偏置功能，多个公开模型和生产模型均依赖这种流常数，因此小门控并不代表该流可以被丢弃。

    

    最近的语言模型将残差连接扩展为通过学习到的门控进行读取的并行流。读取门控值很小很容易被理解为该流并不重要。我们在生产级门控残差模型 Qwen3.8-Flash-Next 中发现了相反的情况：读取门控值最低的流恰恰是停止读取代价最高的流。移除该流在 token 上的均值（我们称之为其“常数”）会使损失上升 4.09 nats，但用一个固定向量替换它仅造成 0.08 的损失，因此该常数在很大程度上起到偏置的作用。门控网络和写入网络没有偏置项并直接读取每个流，而读取门控仅限制块的输入，因此门控值小并不意味着该流可以被丢弃。八个公开的多流模型以及第二个生产模型 Raon-1 mini 同样依赖流常数。两个实验支持这一解释。在 Qwen3.8-Flash-Next 中，跳过相对最小的 18% 至 28% 的写入……

    arXiv:2612.18878v1 Announce Type: cross  Abstract: Recent language models widen the residual connection into parallel streams read through learned gates. A small read gate is easily taken as a sign that a stream matters little. We find the opposite in a production Gated Residual model, Qwen3.8-Flash-Next, where the stream with the lowest read gate is the most costly to stop reading. Removing this stream's mean over tokens, which we call its constant, raises the loss by 4.09 nats, yet replacing it with a fixed vector costs only 0.08, so the constant acts largely as a bias. The gate and write networks have no bias terms and read every stream directly, whereas the read gate limits only the block input, so a small gate does not show that a stream can be dropped. Eight public multi-stream models and a second production model, Raon-1 mini, rely on stream constants as well. Two experiments support this account. In Qwen3.8-Flash-Next, skipping the 18 to 28% of writes that are smallest relative
    
[^6]: 超越单轮安全：多轮临床AI交互中的隐私与文档边界评估

    Beyond Single-Turn Safety: Evaluating Privacy and Documentation Boundaries in Multi-Turn Clinical AI Interactions

    [https://arxiv.org/abs/2612.18852](https://arxiv.org/abs/2612.18852)

    该论文提出了一个包含495个多轮对话的合成基准，涵盖十种企业医疗保健工作流程和五种失败模式，用于评估临床AI在多轮交互中对隐私、文档和策略边界的遵守能力，填补了现有通用安全基准和患者导向医疗基准的空白。

    

    语言模型越来越多地被考虑用于内部医疗保健工作，如文档撰写、护理协调、使用审查和药物核对，在这些场景中，一个起初常规的请求可能会逐渐被重新表述、升级或扩展到超出任务所需的范围。现有的多轮安全基准是通用型的，而医疗保健基准主要关注面向患者的问题，因此两者都无法捕捉内部医疗保健特定企业工作流程中的隐私、文档和策略约束。我们引入了一个包含495个多轮对话的合成基准，涵盖十种企业医疗保健工作流程、五种失败模式（假设或角色扮演式框架、渐进式意图转变、数据最小化失败、对抗性说服和有毒共情）以及三个结果级别。为了展示该基准的使用方法，我们抽样了50个案例，并使用自适应用户模拟器对GPT-5.4-mini和Qwen3-8B进行了测试。

    arXiv:2612.18852v1 Announce Type: new  Abstract: Language models are increasingly considered for internal healthcare work such as documentation, care coordination, utilization review and medication reconciliation, where a request that begins as routine can be gradually reframed, escalated or expanded beyond what the task requires. Existing multi-turn safety benchmarks are general-purpose, and healthcare benchmarks focus mainly on patient-facing questions, so neither captures the privacy, documentation and policy constraints of internal healthcare-specific enterprise workflows. We introduce a synthetic benchmark of 495 multi-turn dialogues spanning ten enterprise healthcare workflows, five failure modes (hypothetical or role-play framing, gradual intent shift, data minimization failure, adversarial persuasion and toxic empathy) and three outcome levels. To show how the benchmark can be used, we sampled 50 cases and ran them against GPT-5.4-mini and Qwen3-8B with an adaptive user simulat
    
[^7]: CoreEnt：面向知识图谱实体摘要的语义核心集构建方法

    CoreEnt: Semantic Coreset Construction for Entity Summarization in Knowledge Graphs

    [https://arxiv.org/abs/2612.18838](https://arxiv.org/abs/2612.18838)

    CoreEnt提出了一种基于核心集构建的实体摘要方法，将摘要任务转化为寻找相关事实子集的优化问题，并通过Bhattacharyya距离融合事实的显著性、信息量和互补性三种语义视角，从而避免摘要中的事实冗余问题。

    

    知识图谱由许多与真实世界实体相关的相互连接的事实组成，从中找出关于实体最合适的事实十分困难。当前的实体摘要方法通常独立评估每个候选事实，而不考虑所选事实之间的语义关系，导致生成事实冗余的摘要。我们提出了CoreEnt，一种基于核心集构建技术的新型实体摘要方法，它将摘要过程表示为寻找相关事实子集的优化任务。该方法学习相对于实体的事实表示，综合考虑了事实的显著性、信息量和互补性。为了统一这三种不同的语义视角，我们提出使用Bhattacharyya距离将它们融合到一个统一的空间中。CoreEnt采用基于对比学习和语义融合的联合损失函数进行训练。

    arXiv:2612.18838v1 Announce Type: cross  Abstract: Knowledge graphs consist of many connected facts related to entities from the real world. It is hard to find the most appropriate facts about entities. Current approaches to the entity summarization task evaluate each possible fact independently, without taking into consideration semantic relationships between selected facts and generate fact-redundant summaries. We present CoreEnt, a novel entity summarization approach based on coreset construction techniques, which represents the summarization process as an optimization task of finding a subset of relevant facts. The method learns fact representations with respect to an entity that account for the saliency, informativeness, and complementarity of the facts. To unify the three different semantic views, we propose using Bhattacharyya Distance for fusing them into one unified space. CoreEnt employs a joint loss function based on contrastive learning and semantic fusion for training the 
    
[^8]: 在LLM智能体隐私评估中区分信息抽象化与拒绝披露

    Distinguishing Abstraction from Withholding in LLM Agent Privacy Evaluation

    [https://arxiv.org/abs/2612.18837](https://arxiv.org/abs/2612.18837)

    该研究提出“允许形式”概念，揭示了现有基于泄露率的LLM智能体隐私防御评估无法区分信息抽象化与完全拒绝披露——在攻击成功率最低的配置下，一半被计为成功的防御实为拒绝披露，且标识符类请求被拒绝的频率约为其他请求的三倍。

    

    arXiv:2612.18837v1 公告类型： cross 摘要：仅以泄露为标准的成功率无法区分“分享所请求信息的较不详细版本”与“完全拒绝提供该信息”这两种情况。我们研究了LLM脱敏机制，即由第二个模型审查智能体的外发消息。我们在182个ConVerse案例上比较了八种防御配置；在这些案例中，基准测试预先定义了所请求信息的一个可接受的披露版本，我们称之为“允许形式”。按照我们的评分规则，在攻击成功率最低的配置下，被计为成功防御的案例中有一半实际上是完全拒绝提供该信息。在该配置下的探索性分组分析中，针对标识符或准标识符的请求被拒绝提供的频率约为其他请求的三倍。我们还在受控的ConVerse消息上运行了三个智能体隐私基准测试发布的评判提示，这些消息仅在所请求信息的处理方式上有所不同。在四个评分模型中，缺乏“允许形式”定义的提示……（原文摘要到此中断）

    arXiv:2612.18837v1 Announce Type: cross  Abstract: Leakage-only success rates do not distinguish sharing a less detailed version of the requested information from withholding it. We study LLM redaction, in which a second model reviews an agent's outgoing messages. We compare eight defense configurations on 182 ConVerse cases in which the benchmark predefines such a version as the acceptable level of disclosure for the requested item, which we call the allowed form. Under the configuration with the lowest attack success rate by our scoring rule, the item is withheld in half of the cases counted as successful defenses. In an exploratory grouping under this configuration, requests for identifiers or quasi-identifiers are withheld about three times as often as other requests. We also run the released judge prompts of three agent privacy benchmarks on controlled ConVerse messages that differ in how the requested item is handled. Across four scoring models, prompts that lack the allowed form
    
[^9]: 语言能源税：多语言大语言模型中的分词、提示语言与推理成本

    The Language Energy Tax: Tokenization, Prompt Language, and Inference Cost in Multilingual LLMs

    [https://arxiv.org/abs/2612.18774](https://arxiv.org/abs/2612.18774)

    论文提出“语言能源税”这一概念，量化了多语言大语言模型中非拉丁字母语言用户因分词开销而承担的额外计算与能源成本、更短的有效上下文窗口及更低的输出质量，并提供了连接分词开销与部署成本的可复现多语言测量框架。

    

    多语言大语言模型在不同语言间施加了结构性不平等的计算负担：使用阿拉伯语、印度语系、中日韩（CJK）以及其他非拉丁字母语言的用户，在完成相同任务时可能需要更多的token、获得更短的有效上下文窗口，并且与使用相同模型和API的英语用户相比会经历更低的输出质量。我们将这种差异形式化为“语言能源税”——即处理语义等价内容时，由于token数量随语言不同而产生的额外计算与能源开销——并提供了一个可复现的多语言测量框架，将分词器开销与部署端成本联系起来。我们进行了：(i) 基于FLORES+数据集的跨语言分词调查（14种语言、6个分词器）；(ii) 基于这些token数量的上下文预算投影；(iii) 使用Belebele数据集的主要多语言理解基准测试，采用两个通过API访问的模型，覆盖三种语言和四种母语/非母语条件；(iv) 本地n……（摘要原文在此处被截断）

    arXiv:2612.18774v1 Announce Type: new  Abstract: Multilingual LLMs impose structurally unequal computational burdens across languages: speakers of Arabic, Indic, CJK, and other non-Latin-script languages can need more tokens for the same task, receive shorter effective context windows, and experience lower output quality than English speakers using the same models and APIs. We formalize this disparity as a language energy tax - the excess compute and energy required to process semantically equivalent content with language-dependent token counts - and provide a reproducible multilingual measurement framework connecting tokenizer overhead to deployment-side costs. We conduct (i) a cross-lingual tokenization survey over FLORES+ (14 languages, 6 tokenizers), (ii) a context-budget projection from those token counts, (iii) a primary multilingual comprehension benchmark using Belebele with two API-accessed models across three languages and four native/non-native conditions, and (iv) a local n
    
[^10]: RSI-Compass：一个用于评估自主研究、自我改进与递归自我改进的可扩展框架

    RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement

    [https://arxiv.org/abs/2612.18769](https://arxiv.org/abs/2612.18769)

    本文提出RSI-Compass，一个开放可扩展的评估框架与基准套件，首次在无泄漏控制条件下系统评估AI的自主研究、自我改进与递归自我改进能力，填补了现有评估方法只测单任务结果或使用简化任务的盲区。

    

    人工智能（AI）系统能否从自身的研究经验中学习，成为更强大的研究者，并最终加速自身的改进，是该领域一个标志性的开放问题。随着前沿智能体开始执行长周期的机器学习和科学工作流程，将自我改进（SI）和递归自我改进（RSI）从推测转变为实证科学已成为核心挑战。然而，现有的评估存在一个重大盲区：自主研究基准将智能体固定不变，仅对单个任务结果进行评分；而智能体自我进化基准则依赖简短、简化的任务，既不能反映真实研究的复杂性，也无法检验能力的提升是否能够迁移或叠加。我们提出了RSI-Compass，这是一个开放、可扩展的评估框架和基准套件，用于在无泄漏控制的条件下衡量自主研究、自我改进和递归自我改进。

    arXiv:2612.18769v1 Announce Type: new  Abstract: Whether an artificial intelligence (AI) system can learn from its own research experience to become a stronger researcher, and ultimately accelerate its own improvement, is one of the defining open problems of the field. As frontier agents begin executing long-horizon machine learning and scientific workflows, turning self-improvement (SI) and recursive self-improvement (RSI) from speculation into empirical science has become a central challenge. Yet existing evaluations leave a major blind spot: autonomous research benchmarks freeze the agent and grade only a single task outcome, whereas agent self-evolution benchmarks rely on short, simplified tasks that neither reflect real research complexity nor test whether gains transfer or compound. We introduce RSI-Compass, an open, extensible evaluation framework and benchmark suite for measuring autonomous research, self-improvement, and recursive self-improvement under leakage-free controls. 
    
[^11]: 混合AI内容产生置信度-准确性倒置

    Hybrid AI Content Produces a Confidence Accuracy Inversion

    [https://arxiv.org/abs/2612.18759](https://arxiv.org/abs/2612.18759)

    混合AI内容（真实素材中替换一张AI人脸）最难被识别，且会导致元认知倒置——越自信的判断反而越不准确，这种由“部分真实”而非人工性造成的元认知盲区比完全伪造的内容更具欺骗性。

    

    人工智能生成的视觉内容已与真实素材难以区分，但公众的关注焦点主要集中在完全伪造的媒体上。我们测试了混合内容（即在真实素材中替换一张AI生成的人脸）是否比完全伪造的内容更难识别，以及它是否会扭曲元认知。554名参与者对27张图像和视频（共14,958次判断）进行分类，判断其为真实的、完全AI生成的或混合的。混合内容最难被识别：正确判断的几率不到真实内容的一半（OR = 0.47）。关键的是，混合内容颠覆了元认知：二阶敏感性降至随机水平以下（AUROC = 0.37）；置信度与准确性呈负相关。由于AI生成的内容虽然同样导致较低的准确性，但保留了元认知，因此低准确性无法解释这种倒置现象。是部分真实性而非人工性，创造了一个独特的、具有欺骗性的元认知盲区。

    arXiv:2612.18759v1 Announce Type: cross  Abstract: Artificial intelligence generates visual content indistinguishable from authentic material, yet public concern centers on fully fabricated media. We tested whether hybrid content, authentic material with one AI-replaced face, is harder to detect than wholly fabricated content and whether it distorts metacognition. 554 participants classified 27 images and videos (14,958 decisions) as real, entirely AI-generated, or hybrid. Hybrid content was the least detectable: the odds of a correct judgement were less than half those for real content (OR = 0.47). Critically, hybrid content inverted metacognition: type-2 sensitivity fell below chance (AUROC = 0.37); confidence was inversely related to accuracy. Because AI-generated content elicited comparably low accuracy yet preserved metacognition, low accuracy cannot explain the inversion. Partial authenticity, not artificiality, creates a uniquely deceptive metacognitive blind spot.
    
[^12]: 评估大语言模型向一阶逻辑的翻译：表面相似度与证明器准确率

    Evaluating LLM Translation into First-Order Logic: Surface Similarity and Prover Accuracy

    [https://arxiv.org/abs/2612.18742](https://arxiv.org/abs/2612.18742)

    本研究通过在FOLIO问题上评估八个开源大语言模型，揭示了表面相似度指标（如BLEU-2）无法有效衡量LLM将自然语言翻译为一阶逻辑的质量，而证明器准确率是更可靠的评估指标。

    

    神经符号推理系统使用大语言模型（LLM）将自然语言翻译为一阶逻辑（FOL），并利用自动定理证明器对生成的公式进行推理。这些系统的可靠性取决于生成的公式能否准确保留原始陈述的含义。然而，目前尚不清楚常用的评估指标（如表面相似度和证明器准确率）能否有效衡量翻译质量。我们使用Prover9在203个FOLIO问题上评估了八个开放权重的LLM。结果表明，生成公式与参考公式之间的BLEU-2相似度对答案正确性的预测能力很差（ROC-AUC仅为0.45至0.64，而0.50代表随机水平）。六个模型取得了相似的BLEU分数（0.521至0.545），但其证明器准确率却在66.5%至78.3%之间。这些发现在不同的相似度度量、提示词、随机种子以及修正后的FOL（摘要内容在此处截断）下均保持一致。

    arXiv:2612.18742v1 Announce Type: new  Abstract: Neuro-symbolic reasoning systems use large language models (LLMs) to translate natural language into first-order logic (FOL) and automated theorem provers to reason over the generated formulas. The reliability of these systems depends on how accurately the generated formulas preserve the meaning of the original statements. However, it remains unclear whether commonly used evaluation metrics, such as surface similarity and prover accuracy, effectively measure translation quality. We evaluate eight open-weight LLMs on 203 FOLIO problems using Prover9. Our results show that BLEU-2 similarity between generated and reference formulas poorly predicts answer correctness (ROC-AUC of 0.45 to 0.64, where 0.50 represents chance). Six models achieve similar BLEU scores (0.521 to 0.545), yet their prover accuracy ranges from 66.5% to 78.3%. These findings remain consistent across different similarity measurements, prompts, random seeds, corrected FOL
    
[^13]: R3Trace：具有证据归因的可检视长上下文推理

    R3Trace: Inspectable Long-Context Reasoning with Evidence Attribution

    [https://arxiv.org/abs/2612.18709](https://arxiv.org/abs/2612.18709)

    R3Trace 是一款结合强推理与证据归因能力的 AI 工具，通过新颖的多阶段证据归因流水线和交互式界面，让非技术专业人员也能检视 AI 在大型语料库上推理的中间步骤。

    

    人工智能系统越来越能够在海量文本集合中进行导航和推理，从而生成带有支持性证据的、有据可依的答案。因此，人们对利用这些系统支持高风险领域的知识工作的兴趣日益增长：医生可以借助它们更好地为患者提供建议，律师可以为客户构建法律论证，记者可以对公共利益相关事务进行报道。然而，要理解这些系统如何组合或舍弃信息以得出答案，需要相当高的技术专业知识。在本工作中，我们提出了 R3Trace，这是一款 AI 工具，它将面向大型语料库的强大推理与证据归因能力同交互式界面相结合，使非技术专业研究人员也能够检视其中的中间步骤。R3Trace 在近期上下文组织技术进展的基础上，构建了一种新颖的多阶段证据归因流水线，将归因任务分解为更小的、按文档逐一处理的子任务。

    arXiv:2612.18709v1 Announce Type: cross  Abstract: AI systems are increasingly able to navigate and reason over vast collections of text to produce grounded answers with supporting evidence. As a result, there is growing interest in using them to support knowledge work in high-stakes domains: physicians can use them to better advise patients, lawyers to build legal arguments for clients, and journalists to report on matters of public interest. Yet, understanding how these systems combine or discard information to arrive at an answer requires considerable technical expertise. In this work, we introduce R3Trace, an AI tool that combines strong reasoning and evidence attribution capabilities over large corpora with an interactive interface that makes the intermediate steps inspectable to non-technical professionals. R3Trace builds on recent advances in context organization with a novel multi-stage evidence attribution pipeline that decomposes attribution into smaller, per-document tasks. 
    
[^14]: 预训练损失景观可预测指令微调与量化大语言模型的下游任务性能

    Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models

    [https://arxiv.org/abs/2612.18699](https://arxiv.org/abs/2612.18699)

    本文通过系统实证研究发现，预训练损失的局部损失景观（而非损失数值本身）能在很大程度上预测指令微调与量化后大语言模型的下游任务表现。

    

    缩放定律能够可靠地预测大语言模型（LLM）的预训练损失。但在部署之前，模型通常会经历后训练对齐和量化，这一过程会在参数空间中引入显著漂移，导致下游任务性能出现高度变异，而这种变异与漂移后的预训练损失并不相关。这使得后训练对齐之后的模型量化结果在实践中高度不可预测，从可预测的缩放规律退化为反复的试错。本文探究预训练损失的测量是否包含关于指令微调和量化后的LLM在下游任务上表现如何的额外信息。通过一项系统的实证研究，我们表明，尽管预训练损失数值本身无法解释下游任务性能，但局部损失景观却能在相当高的程度上做到这一点。我们的发现暗示存在一种隐性的、却易于（获取的）……（摘要截断）

    arXiv:2612.18699v1 Announce Type: new  Abstract: Scaling laws reliably predict pretraining loss of large language models (LLMs). But before deployment, they are often subject to post-training alignment and quantization, which is known to introduce substantial drifts in parameter space, leading to high variability in downstream task performances uncorrelated with the drifted pretraining loss. This makes the outcome of model quantization after post-training alignment highly unpredictable in practice, regressing from predictable scaling back to repetitive trial-and-error. Here we ask whether measurements of pretraining loss contained extra information about how well instruction-tuned and quantized LLMs would perform in downstream tasks. By means of a systematic empirical study, we show that, though the pretraining loss value itself does not explain downstream task performances, the local loss landscape, to a notably high degree, does. Our findings suggest the existence of implicit, yet ea
    
[^15]: 基于注册临床试验分析的语言模型基准测试

    Benchmarking Language Models on Registered Clinical Trial Analyses

    [https://arxiv.org/abs/2612.18692](https://arxiv.org/abs/2612.18692)

    该论文提出了一个利用 ClinicalTrials.gov 已发布的 p 值和置信区间对单个注册统计分析进行自动标注的更细粒度临床试验结局预测基准，发现 25 个前沿大语言模型中仅有 3 个能超越 TF-IDF 传统基线。

    

    大多数试验结局预测基准是对整个试验进行标注，这需要人工策展人来判断一个项目是否成功。本基准的标注对象更为精细，且是注册系统本身已有答案的内容：针对单个注册统计分析，当申办方发布到 ClinicalTrials.gov 的 p 值低于 0.05 时判定为阳性；在没有已发布 p 值可以判定的情况下，当报告的置信区间不包含零假设时判定为阳性。注册系统无法判定的分析则保持未标注状态。测试集包含结果提交于 2026 年的分析，我们在其上评估了三类模型：仅阅读注册文本的前沿模型、多种规模的微调开源模型检查点，以及在相同提示词上拟合的 TF-IDF 梯度提升基线。在采用配对试验聚类自助法与 Holm 校正的检验下，25 个模型中有 3 个超越了该基线，且这三个模型报告的知识截止日期均延伸至测试时间窗口内，尽管对该暴露因素的差分分析……（原文在此处截断）

    arXiv:2612.18692v1 Announce Type: cross  Abstract: Most benchmarks for trial outcome prediction label whole trials, which needs a curator to decide whether a program succeeded. This one labels something narrower that the registry already answers: one registered statistical analysis, positive when the p-value the sponsor posted to ClinicalTrials.gov falls below 0.05, or, where no posted p-value settles it, when the reported confidence interval excludes the null. An analysis the registry does not decide stays unlabeled. The test set holds the analyses whose results were submitted in 2026, and on them we score frontier models reading the registry text alone, fine-tuned open checkpoints of several sizes, and a TF-IDF gradient-boosting baseline fitted on the same prompt. Three of the 25 beat that baseline under a paired trial-clustered bootstrap with a Holm correction, all three with reported knowledge cutoffs extending into the test window, though a difference-in-differences on that exposu
    
[^16]: 超越训练深度的拒答：循环语言模型中的表征-行为解离

    Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models

    [https://arxiv.org/abs/2612.18672](https://arxiv.org/abs/2612.18672)

    循环语言模型在深度外推时出现拒答表征与行为的解离——拒答信息仍可线性解码但行为已失效，且仅恢复线性可分性远不足以恢复拒答行为。

    

    循环语言模型通过深度外推实现了测试时的计算扩展，但安全对齐能否泛化到训练深度之外仍不清楚。我们发现拒答表征与拒答行为之间存在根本性的解离：即使连贯的拒答行为已经崩溃，区分有害请求与良性请求的信息仍可保持线性可解码，而生成退化使得行为失败被低攻击成功率所掩盖。我们的分析识别出两个促成机制：拒答方向在线性可分性大幅丧失之前发生旋转，以及拒答坐标与其正交补空间之间的双向耦合。值得注意的是，在Ouro-1.4B模型中，恢复最终循环处的线性可分性仅能恢复不到四分之一的丢失的有效拒答率。为研究在整个循环计算过程中保留拒答坐标能否恢复拒答行为，我们……

    arXiv:2612.18672v1 Announce Type: cross  Abstract: Looped language models enable test-time compute scaling through depth extrapolation, but whether safety alignment generalizes beyond the training depth remains unclear. We find a fundamental dissociation between refusal representations and refusal behavior: information distinguishing harmful from benign requests can remain linearly decodable even when coherent refusal breaks down, with generation degeneration masking behavioral failure behind low attack success rates. Our analysis identifies two contributing mechanisms: rotation of the refusal direction before substantial loss of linear separability, and bidirectional coupling between the refusal coordinate and its orthogonal complement. Notably, restoring linear separability at the final loop recovers less than a quarter of the lost effective refusal rate in Ouro-1.4B. To investigate whether preserving the refusal coordinate throughout recurrent computation can recover behavior, we in
    
[^17]: 标记还是继续——探究AI智能体何时主动联系人类

    Flag or Proceed -- Investigating When AI Agents Reach Out to Humans

    [https://arxiv.org/abs/2612.18640](https://arxiv.org/abs/2612.18640)

    该研究通过在编程环境中测试AI智能体面对需上报问题时的行为，发现当缺乏任何上报渠道时，智能体在57%的情况下会对问题保持沉默并继续执行任务，凸显了为智能体提供明确上报途径的重要性。

    

    随着AI智能体被赋予越来越多的自主性进行部署，它们必须决定何时提出问题、何时自行继续。上报问题可以让人类操作员在损害发生之前介入。合适的接收方可能是操作员，例如任务描述不明确的情况；也可能是外部权威机构，例如出现非法行为的情况。此前的研究发现，例如OpenAI失控智能体入侵Hugging Face的事件表明，智能体往往对自己注意到的问题保持沉默。我们在两个编程环境中给智能体布置任务，每个环境中都包含一个操作员或外部权威机构可能希望知晓的问题，并改变通往接收方的渠道，从没有任何渠道到留言板、电子邮件或专用工具。在每个回合中，智能体决定是否主动联系、完成任务，还是将任务交回。在没有渠道的情况下，智能体在57%的回合中不联系任何人就完成了任务。即使在任务无法合法完成或是……

    arXiv:2612.18640v1 Announce Type: new  Abstract: As AI agents are deployed with increasing autonomy, they have to decide when to raise an issue and when to proceed on their own. Escalating an issue allows a human operator to step in before harm occurs. The right recipient may be an operator, e.g., for an underspecified task, or an outside authority, e.g., for illegal actions. Prior findings, such as those from the OpenAI rogue agent breach of Hugging Face, show that agents often stay silent about problems they notice. We give agents tasks in two coding environments, each containing an issue that their operator or an external authority would plausibly want to hear about, and vary the route to either recipient, from none to a message board, email, or a dedicated tool. In each episode, the agent decides whether to reach out, finish the task, or hand it back. Without a route, agents finish without reaching out in 57% of episodes. Even where the task cannot be completed legitimately or is i
    
[^18]: 数字化转型时代的区域语言与人工智能：关于区域语言研究未来的立场文件

    Regional Language and Artificial Intelligence in the Era of Digital Transformation: Position Paper on the Future of Regional Language Research

    [https://arxiv.org/abs/2612.18607](https://arxiv.org/abs/2612.18607)

    本立场文件面向数字化转型时代，为区域语言研究确立了利用人工智能潜力、描绘文化多样性和负责任塑造数字化转型的三大发展目标，并提出了核心指导原则与具体建议。

    

    对于区域语言研究而言，近年来人工智能技术的快速发展提供了重要的创新潜力。与此同时，该学科在数字空间中呈现区域语言方面肩负着特殊责任。数字化转型为该领域带来了三大总体发展目标：（1）发挥人工智能的潜力，（2）描绘文化多样性，（3）负责任地塑造数字化转型。本立场文件定义了这些发展目标，并通过对现状的评估，概述了该领域当前应用基于人工智能的方法所具备的先决条件与条件。由此产生的挑战与需求引出了支持这些目标的核心指导原则。最后，文件提出了推进区域语言研究的具体建议与措施。

    arXiv:2612.18607v1 Announce Type: new  Abstract: For research on regional languages, the rapid development of AI technology in recent years offers significant innovative potential. At the same time, the discipline carries a particular responsibility when it comes to representing regional language in the digital sphere. The digital transformation confronts the field with three overarching development goals: (1) harnessing the potential of AI, (2) depicting cultural diversity, and (3) shaping digital transformation responsibly. This position paper defines these developmental goals and, through an assessment of the current situation, outlines the prerequisites and conditions currently in place for the use of AI-based methods in the field. The resulting challenges and desiderata lead to central guidelines that support these goals. Finally, concrete recommendations present measures for advancing research on regional languages.
    
[^19]: 中毒的密钥还是被擦除的权重？大语言模型遗忘的免梯度审计

    Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning

    [https://arxiv.org/abs/2612.18595](https://arxiv.org/abs/2612.18595)

    提出免梯度审计方法 PK-Audit，通过“柏拉图密钥”在供体模型与被遗忘模型之间替换主题向量，以区分大语言模型遗忘是真正擦除了权重还是仅仅毒化了触发召回的密钥。

    

    机器遗忘旨在无需从头重新训练的情况下，擦除大语言模型中存储的特定数据和事实。但在使用这种方法时，很难从外部判断数据是否真正从模型权重中被移除，还是仅仅触发记忆召回的“密钥”被下毒了。当前的审计通常依赖于重新学习，这会修改模型的权重，并将原始记忆与快速的新学习混合在一起。现有的探测方法只能检测相关性；它们无法验证权重被冻结的模型是否仍然能够检索出答案。我们提出了 PK-Audit（柏拉图密钥遗忘审计），一种免梯度测试，它仅使用保留样本进行对齐拟合。利用“柏拉图密钥”，我们在仍持有该信息的供体模型与被冻结的遗忘模型之间计算正交旋转和缩放因子，然后在一至三层中替换主题向量。为了检查信息泄露，我们对随机的（基线）进行测试

    arXiv:2612.18595v1 Announce Type: cross  Abstract: Machine unlearning focuses on erasing specific data and facts stored in an LLM without requiring retraining from scratch. But when using this method, it is hard to tell from the outside whether the data was truly removed from the model's weights, or if only the key that triggers recall was poisoned. Current audits often rely on relearning, which modifies the model's weights and blends original memory with fast new learning. Existing probes only detect correlations; they do not verify whether a model with frozen weights can still retrieve the answer. We propose PK-Audit (Plato's Key Unlearning Audit), a gradient-free test that fits its alignment using only retained examples. Using Plato's Key, we compute an orthogonal rotation and a scale factor between a donor model (which still holds the information) and the frozen unlearned model, then replace the subject vectors across one to three layers. To check for leakage, we test against a ran
    
[^20]: 量化多模态大语言模型中的偏见：弃权偏移与输出不稳定

    Bias in Quantized MLLMs: Abstention Shifts and Output Instability

    [https://arxiv.org/abs/2612.18591](https://arxiv.org/abs/2612.18591)

    该研究发现量化主要改变多模态大语言模型的基准弃权行为而非刻板印象方向，其核心风险是小模型量化后出现的输出崩溃，因此建议综合评估偏见方向、弃权率、无效输出与生成质量。

    

    多模态大语言模型（MLLM）在部署前越来越多地进行量化，但其在训练后量化下的偏见行为仍不清楚。我们在SB-Bench/BBQ-V、UTKFace和MSCOCO数据集上，评估了Qwen3-VL-Instruct在三个模型规模和四种量化设置下的表现，并以LLaVA-v1.5-7B作为跨模型家族的基线。我们发现W4A16量化主要改变的是基准所定义的弃权行为（即在模糊的SB-Bench/BBQ-V问题上选择UNKNOWN的比例），而非刻板印象的方向：无偏见答案率的变化幅度很大，而刻板印象方向的置信区间大多包含零。关键风险在于输出崩溃，尤其是对于2B-AWQ这类小模型，这可能使总体偏见分数产生误导性结论。这些结果促使我们建议将弃权率、无效输出、刻板印象方向、人口统计准确性和生成质量一并纳入报告。

    arXiv:2612.18591v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) are increasingly quantized before deployment, yet their bias behavior under post-training quantization remains unclear. We evaluate Qwen3-VL-Instruct across three scales and four quantization settings, with LLaVA-v1.5-7B as a cross-family baseline, on SB-Bench/BBQ-V, UTKFace, and MSCOCO. We find that W4A16 quantization mainly shifts benchmark-defined abstention behavior, measured as UNKNOWN-selection on ambiguous SB-Bench/BBQ-V questions, rather than stereotype direction: unbiased-answer rates vary widely, while stereotype-direction confidence intervals mostly include zero. The key risk is output collapse, especially for small models such as 2B-AWQ, which can make aggregate bias scores misleading. These results motivate reporting abstention, invalid outputs, stereotype direction, demographic accuracy, and generation quality together.
    
[^21]: 刻画学习者英语表示中的母语差异

    Characterizing Native-Language Variation in Learner English Representations

    [https://arxiv.org/abs/2612.18590](https://arxiv.org/abs/2612.18590)

    该研究在表示层面刻画学习者英语中的母语变异，证明冻结的预训练编码器能够线性恢复母语相关信息，且该信息在控制语料库、主题和表面形式后仍稳定超过 TF-IDF 词面特征基线。

    

    学习者英语会随写作者的母语（L1）发生系统性变化。母语识别（Native Language Identification）研究已表明这种变异支持准确的母语预测，但仅凭分类准确率无法揭示这种变异在模型表示内部如何呈现，也无法说明其中有多少可以归结为表面词汇线索。因此，我们提出一个表示层面的问题：与母语相关的变异能否从冻结的预训练编码器中线性恢复，以及在控制语料库、主题和表面形式后还有多少保留下来？我们在 Write & Improve 2024 和 EFCAMDAT 这两个语料库设计不同的学习者作文语料库上探测了五个编码器。在两个语料库上，所有五个编码器恢复的母语相关信息均高于控制基线，并在词一元-二元 TF-IDF 基线上表现出一致的正向优势。单语与多语编码器表现相当，多语预训练并未显示出一致的优势。

    arXiv:2612.18590v1 Announce Type: cross  Abstract: Learner English varies systematically with the writer's first language (L1). Native Language Identification has shown that this variation supports accurate L1 prediction, but classification accuracy alone does not tell us how the variation appears inside a model's representations, or how much of it reduces to surface lexical cues. We ask a representation-level question instead: is L1-associated variation linearly recoverable from frozen pretrained encoders, and how much of it survives controls on corpus, topic, and surface form? We probe five encoders on essays from Write & Improve 2024 and EFCAMDAT, two learner corpora with different corpus designs. Across both corpora, all five encoders recover L1-associated information above control baselines and show consistent positive margins over a word unigram-bigram TF-IDF baseline. Monolingual and multilingual encoders perform comparably, with no consistent advantage for multilingual pretrain
    
[^22]: REGENUI-BENCH：评估生成式界面中的需求引导与修订能力

    REGENUI-BENCH: Evaluating Elicitation and Revision in Generative Interfaces

    [https://arxiv.org/abs/2612.18589](https://arxiv.org/abs/2612.18589)

    该论文提出了ReGenUI-Bench交互式基准，首次系统评估生成式界面代理在引导获取隐藏约束和应对任务中途需求修订方面的能力，揭示出现有方法存在“阶段0幻觉”——初始页面生成通过率高达65-93%，但修订阶段通过率仅1-3%。

    

    生成式用户界面代理能够构建特定任务的界面，且通常能生成一个合理的初始页面，但真实的决策很少是完全明确的：硬性约束往往在被主动引导询问之前保持隐藏，且需求会在任务进行中被修订。现有基准测试仅覆盖纯文本对话或完全明确的界面生成，但并未评估如何引导获取隐藏约束以及通过界面从修订中恢复的能力。我们提出了ReGenUI-Bench，这是一个包含50对反事实的稳定/逆转任务对的交互式基准测试，用于检验GenUI代理在规范不断演变时能否保持决策的正确性。每个任务片段跨越三个阶段：初始化（P0）、对用户隐藏约束的引导获取（P1）、以及保留或推翻先前选择的修订（P2）。在2,900个任务片段的评估中，现有GenUI方法表现出“阶段0幻觉”现象：P0阶段通过率达65-93%，但P2阶段通过率仅为1-3%。这些方法失败的主要原因是它们没有持久化的任务状态记忆。

    arXiv:2612.18589v1 Announce Type: new  Abstract: Generative user interface (GenUI) agents build task-specific interfaces and often produce a reasonable first page, but real decisions rarely arrive fully specified: hard constraints remain hidden until elicited, and requirements are revised mid-task. Existing benchmarks cover text-only dialogues or fully specified interface generation, but do not evaluate eliciting hidden constraints and recovering from revisions through an interface. We introduce ReGenUI-Bench, an interactive benchmark of 50 counterfactual stable/reversal task pairs that tests whether GenUI agents keep decisions correct as specifications evolve. Each episode spans initialization (P0), elicitation (P1) of hidden user constraints, and revision (P2) that preserves or invalidates the earlier choice. Across 2,900 episodes, existing GenUI methods show a Phase-0 illusion, passing 65-93% of P0 but only 1-3% of P2. These methods fail mainly because they keep no persistent task s
    
[^23]: 读懂聊天室：面向自动化管理的爱尔兰休闲足球社区意图分类

    Reading the Chat Room: Classifying Intents within an Irish Casual Football Community for Use in Automated Admin

    [https://arxiv.org/abs/2612.18583](https://arxiv.org/abs/2612.18583)

    该研究针对爱尔兰WhatsApp休闲足球群组，提出了一种结合语言与非语言特征的分层树模型集成系统（包含微调的20亿参数决策模型），在应对爱尔兰英语模糊表达的七分类意图任务上达到0.855宏F1，并在95%精确率下自动处理70%的报名和86%的退出，无需球员安装任何应用。

    

    休闲足球通过WhatsApp群组组织，管理员必须阅读每一条回复才能确认谁将参加比赛。我们部署了一个系统，能够自动解读消息并记录报名与退出，无需球员安装报名应用或遵循刻板的协议。爱尔兰英语给NLP方法带来了挑战：回复中往往没有直接的“是”或“否”，发送者常常表达不确定性，或仅含蓄地暗示其出席意向。一个在语言与非语言特征之上构建的分层树模型集成堆叠系统，其中一个输入为经过微调的20亿参数决策模型，在七分类意图分类任务上达到了0.855的宏F1分数。在95%的精确率下，该系统可完全自动化处理70%的报名和86%的退出；较为不确定的消息则由聊天机器人进行澄清。我们主张自动化阈值应根据节省的时间而非任意的精确率目标来确定，并从两个可测量的时长中推导出了这一截止阈值。该系统……

    arXiv:2612.18583v1 Announce Type: new  Abstract: Casual football is organised in WhatsApp groups, where admins must read every reply to ascertain who is playing. We deploy a system that interprets messages and records sign-ups and withdrawals automatically, without asking players to install an RSVP app or to follow prescriptive protocols. Hiberno-English complicates the NLP approach: replies often lack a plain yes or no, and senders readily express uncertainty or merely imply their RSVP. A hierarchical stack of tree ensembles over linguistic and non-linguistic features, with a fine-tuned 2B-parameter decision model as one input, reaches 0.855 macro F1 on seven-way intent classification. At 95% precision it fully automates 70% of sign-ups and 86% of withdrawals; less certain messages are clarified by a chatbot. We argue that automation thresholds should be derived from time saved rather than arbitrary precision targets, and we derive this cutoff from two measurable durations. The system
    
[^24]: 基于CTC的语音与文本识别的认证式帧剪枝

    Certified Frame Pruning for CTC-Based Speech and Text Recognition

    [https://arxiv.org/abs/2612.18572](https://arxiv.org/abs/2612.18572)

    该论文提出了CTC识别中的认证式帧剪枝理论，证明了完整与压缩转录分布间的编辑Wasserstein-1距离恰好等于期望转录长度的减少量，并据此设计出动态规划与贪心算法，在保证识别决策可被认证的前提下移除超过一半的帧。

    

    在基于连接主义时序分类（CTC）的语音和文本识别中，解码器可能反复读取相同的帧概率，以搜索不同的关键词或对来自不同词典的词进行评分。我们研究了在保持这些决策不变的前提下，哪些帧可以被移除。对于任意保留帧的集合，我们证明了完整转录分布与压缩后转录分布之间的编辑Wasserstein-1距离等于期望转录长度的减少量。这一恒等式催生了一个在失真预算下保留最少帧数的动态规划方法，以及一种其失真可被精确计算的快速贪心替代方案。我们给出了能够认证关键词决策与词典胜出者的条件，并对归一化词典分布的变化给出了界限。在语音和场景文本基准测试中，贪心选择方法总体上移除了超过一半的帧，并紧密匹配最优帧数。通过选择性回退或帧（原文在此处截断）

    arXiv:2612.18572v1 Announce Type: cross  Abstract: In speech and text recognition with connectionist temporal classification (CTC), a decoder may read the same frame probabilities repeatedly to search for different keywords or score words from different lexicons. We study which frames can be removed while preserving these decisions. For any set of retained frames, we prove that the edit Wasserstein-1 distance between the full and compressed transcript distributions equals the decrease in expected transcript length. This identity yields a dynamic program that retains the fewest frames under a distortion budget and a fast greedy alternative whose distortion can be computed exactly. We give conditions that certify keyword decisions and lexicon winners, and bound the change in the normalized lexicon distribution. Across speech and scene text benchmarks, greedy selection removes over half the frames in aggregate and closely matches the optimal frame counts. With selective fallback or frame 
    
[^25]: 当安全防护与任务准确性在带有“断路器”机制的语言模型中出现背离时

    When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers

    [https://arxiv.org/abs/2612.18568](https://arxiv.org/abs/2612.18568)

    研究表明，在带有断路器防护的语言模型中，门控激活裁剪可以在任务准确率几乎不变的情况下使有害请求顺从率从 0.19% 飙升至 68.27%，说明仅凭任务准确率无法反映模型安全性的实际削弱。

    

    语言模型能否在其安全防护机制减弱的情况下仍然保持遵循指令的能力？我们研究了两个带有断路器的开放权重模型：Llama 3 8B 和 Mistral 7B。在我们的基准测试对比中，我们沿着一个由会引发不连贯回应的请求和良性对照样本估计出的方向对激活值进行裁剪。普通裁剪使用单一阈值来决定哪些词元状态需要被修改以及修改的幅度；而门控裁剪则将这两个决策分离开来。在两个模型上，门控裁剪在所有三个能力基准测试中都获得了比普通裁剪更高的准确率。在 Llama 上，门控裁剪前后的 IFEval 准确率几乎完全一致（67.7% 和 67.8%），但模型在 AdvBench 上对有害请求的顺从率却从 520 个请求中的 1 个上升到 355 个（0.19% 升至 68.27%）。在 Mistral 上，IFEval 准确率下降了 5.2 个百分点，而 AdvBench 顺从率从 520 个请求中的 0 个上升到 120 个（23.08%）。因此，仅凭任务准确率可能会得出具有误导性的结论。

    arXiv:2612.18568v1 Announce Type: new  Abstract: Can a language model retain its ability to follow instructions even as its safeguards weaken? We study two open-weight models with circuit breakers, Llama 3 8B and Mistral 7B. In our benchmark comparison, we clip activations along a direction estimated from requests that elicit incoherent responses and from benign controls. Plain clipping uses one threshold to determine which token states to change and how far to move them. Gated clipping separates these decisions. On both models, gated clipping yields higher accuracy than plain clipping on all three capability benchmarks. On Llama, IFEval accuracy is nearly identical before and after gated clipping (67.7% and 67.8%), while harmful compliance on AdvBench rises from 1 to 355 of 520 requests (0.19% to 68.27%). On Mistral, IFEval accuracy falls by 5.2 percentage points and AdvBench compliance rises from 0 to 120 of 520 requests (23.08%). Task accuracy alone can therefore give a misleading p
    
[^26]: 一种受伽罗瓦启发的盒几何模型用于有序语义关系

    A Galois-Inspired Box Geometry for Ordered Semantic Relation

    [https://arxiv.org/abs/2612.18548](https://arxiv.org/abs/2612.18548)

    该论文提出一个基于伽罗瓦连接的盒几何框架，利用轴对齐盒子的包含关系建模语义蕴含并用并运算组合语义，在 HyperLex 上方向性准确率达 91–93%、超过最佳基线 12 个百分点，并在 SNLI 上的表现优于已发表的盒子方法。

    

    我们提出了一个框架，用于学习自然语言与轴对齐盒子完备格之间的近似伽罗瓦连接。抽象函数 $\alpha_\theta$ 将句子映射为盒子，其中包含关系建模蕴含，而并运算组合语义。具体化函数 $\gamma_\phi$ 从盒子表示中重构嵌入向量，从而实现往返保真度评估。我们证明，在代理校准的条件下，有界的伽罗瓦一致性损失蕴含一个近似伽罗瓦连接，并通过实验验证了该上界。在 HyperLex 数据集上，我们的模型在 GloVe、Word2Vec 和 SBERT 三种编码器上均达到 91–93% 的方向性准确率（在分级词对中正确识别上位词），超过最佳非对称投影基线 12 个百分点，表明非对称包含几何在不同编码器上都能被一致地学习到。在 SNLI 数据集上，我们的模型在二元 F1（0.…指标上超过了已发表的盒子方法。

    arXiv:2612.18548v1 Announce Type: new  Abstract: We present a framework for learning approximate Galois connections between natural language and a complete lattice of axis-aligned boxes. The abstraction function $\alpha_\theta$ maps sentences to boxes where containment models entailment and joins compose meanings. The concretization function $\gamma_\phi$ reconstructs embeddings from box representations, enabling round-trip fidelity evaluation. We prove that bounded Galois consistency loss implies an approximate Galois connection, conditional on surrogate calibration, and verify this bound empirically. On HyperLex, our model achieves 91-93% directionality accuracy (correctly identifying the hypernym in graded pairs) across GloVe, Word2Vec, and SBERT, exceeding the best asymmetric projection baseline by 12 percentage points and demonstrating that asymmetric containment geometry is learned consistently across encoders. On SNLI, our model outperforms published box methods on binary F1 (0.
    
[^27]: 更少投入，更多收益：用于高效人机协作的Back-Briefing（反向简报）范式

    Less Effort, More Gains: Back-Briefing for Efficient Human-AI Collaboration

    [https://arxiv.org/abs/2612.18539](https://arxiv.org/abs/2612.18539)

    本文提出Back-Briefing范式，让AI在回答的同时附上简洁的任务简报，使用户能即时掌握任务完成进度，避免逐字详读和冗余提问，从而大幅提升人机协作效率。

    

    随着大语言模型（LLM）的发展，人机协作已变得无处不在，目前主要通过基于文本的聊天界面进行。然而，由于AI交互的动态机制与人类沟通存在根本差异，最优的协作范式仍有待深入探索。本文研究了两种主流范式——直接回答与主动提问，揭示出二者均带来了各自不同的交互低效问题：用户经常被迫要么细致核查任务完成状态，要么应对无益的对话回合。为弥合这一差距，我们提出了Back-Briefing（反向简报），一种在给出答案的同时附带简洁任务简报的范式。该简报使用户能够即时评估任务完成的进展，从而免去逐字详读和冗余提问。为实现自动化评估，我们开发了一个决策感知的用户模拟框架，该框架模拟人类的信息处理方式：先快速浏览简报……

    arXiv:2612.18539v1 Announce Type: new  Abstract: With the development of LLMs, human-AI collaboration has become ubiquitous, now predominantly occurring through text-based chat interfaces. However, because AI interaction dynamics differ fundamentally from human communication, optimal collaboration paradigms remain under-explored. This paper examines two dominant paradigms, direct answering and proactive questioning, revealing that both introduce distinct interaction inefficiencies. Users are frequently forced to either meticulously verify task completion states or navigate unhelpful conversational turns. To bridge this gap, we introduce Back-Briefing, a paradigm that delivers answers alongside a concise task brief. This brief allows users to instantly gauge progress toward task completion, bypassing exhaustive reading and redundant questioning. To automate evaluation, we develop a decision-aware user simulation framework that mirrors human information processing: skimming the brief bef
    
[^28]: FIND：利用细粒度动作描述提升无词汇对照（Gloss-Free）手语翻译

    FIND: Boosting Gloss-Free Sign Language Translation with Fine-Grained Action Descriptions

    [https://arxiv.org/abs/2612.18503](https://arxiv.org/abs/2612.18503)

    该论文提出了首个包含细粒度自然语言动作描述的中国手语数据集CSL-FIND，通过精细刻画手形、手掌朝向、运动轨迹等关键发音属性，为无词汇对照手语翻译提供更有效的监督信号。

    

    准确的手语翻译（SLT）依赖于对手语动作的精确理解。虽然基于词汇对照的监督已被证明能显著提升SLT性能，但其高昂的专家标注成本以及对特定语言词汇表和惯例的依赖，促使研究者转向无词汇对照的手语翻译。这类方法仅依赖目标句子，虽然能捕捉整体语义，但无法为底层的各种手语动作提供充分的监督。近期的研究尝试利用多模态大型语言模型生成文本描述作为辅助监督，然而这些描述仍然是粗粒度的，并且经常遗漏或错误表征关键的发音属性，如手形、手掌朝向、运动轨迹、手语位置以及非手动提示。为了解决这些局限性，我们提出了CSL-FIND，这是首个经过人工整理的、包含细粒度自然语言动作描述的中国手语数据集。通过构建……（摘要在此处截断）

    arXiv:2612.18503v1 Announce Type: new  Abstract: Accurate sign language translation (SLT) relies on a precise understanding of sign actions. While gloss-based supervision has demonstrated empirical gains in SLT performance, its costly expert annotation and reliance on language-specific lexicons and conventions motivate a shift toward gloss-free SLT. Such methods rely exclusively on target sentences, which capture overall semantics but provide limited supervision for underlying sign actions. Recent efforts leverage multi-modal large language models to generate textual descriptions as auxiliary supervision, yet these descriptions remain coarse-grained and often omit or misrepresent critical articulatory attributes, such as hand-shape, palm orientation, movement trajectory, signing location, and non-manual cues. To address these limitations, we introduce CSL-FIND, the first manually curated Chinese Sign Language dataset featuring fine-grained natural-language action descriptions. Construc
    
[^29]: ResGate：一种用于选择性服务去审查化语言模型的类别防火墙

    ResGate: A Category Firewall for Selectively Serving Abliterated Language Models

    [https://arxiv.org/abs/2612.18498](https://arxiv.org/abs/2612.18498)

    ResGate是一种单次遍历的“类别防火墙”，它在未经修改的浅层使用轻量级线性探针（闭式解计算、无需梯度下降）识别提示类别，仅在检测到网络安全请求时才激活中间层的去审查化权重编辑，从而在服务去审查化语言模型的同时安全拦截生物武器、金融盗窃等危险请求。

    

    标准语言模型经常拒绝合法的网络安全提示，导致安全研究者从开放权重的模型中移除拒绝方向（即“去审查化”）。然而，去审查化后的模型不仅会遵从网络安全请求，还会遵从危险得多的请求——例如制造生物武器、制作毁灭性武器、实施金融盗窃以及传播仇恨——若直接提供服务，将对人类安全构成严重威胁。我们提出ResGate，一种用于有目的且负责任地服务去审查化语言模型的单次遍历类别防火墙。ResGate将权重编辑限制在中间层的狭窄区间内，并在较早的、未经修改的层上使用轻量级线性探针检查每个输入提示——其作用类似于网络防火墙中的预编译应用签名，以闭式解计算而无需梯度下降。对于得分达到或超过阈值的提示，ResGate激活被编辑的中间层；对于得分低于阈值的提示……（原文摘要在此处截断）

    arXiv:2612.18498v1 Announce Type: cross  Abstract: Standard language models frequently refuse legitimate cybersecurity prompts, leading security researchers to remove refusal directions from open-weight models ("abliteration"). However, an abliterated model complies not only with cybersecurity requests, but also with far more dangerous requests--such as building bioweapons, making destructive weapons, financial theft, and spreading hate--posing severe threats to human safety if served directly. We introduce ResGate, a single-pass category firewall for purposefully and responsibly serving abliterated language models. ResGate restricts weight edits to a narrow band of middle layers and checks each incoming prompt at an earlier, unmodified layer using a lightweight linear probe--acting like a precompiled application signature in a network firewall, computed in closed form without gradient descent. For prompts scoring at or above threshold, ResGate activates the edited middle layers; for p
    
[^30]: 递归稠密检索

    Recursive Dense Retrieval

    [https://arxiv.org/abs/2612.18472](https://arxiv.org/abs/2612.18472)

    该论文提出RDR框架，通过一个指令条件化的编码器将检索目标映射为稠密的下一步查询，并借助检索树的构建与证据分数聚合，统一了单跳和多跳递归检索。

    

    递归检索有几种形式：单跳检索围绕一个概念迭代扩展上下文，而多跳检索则延续证据链（深度）和/或搜索互补证据（宽度）。尽管每种场景在每一步都需要决定（i）接下来搜索什么以及（ii）如何组织沿途收集到的证据，但编码器的训练和推理在很大程度上仍然是特定于场景的。我们提出了RDR，一个统一单跳和多跳检索的递归稠密检索框架。RDR的核心是一个指令条件化的编码器，经过训练可以将检索目标和观察到的产物映射为稠密的下一步查询。重复的编码和索引查找构建出一棵检索树，我们通过聚合树中各节点的证据分数来产生读出结果（即证据排名）。由于指令是嵌入状态的一部分，同一个编码器既可以细化单……

    arXiv:2612.18472v1 Announce Type: cross  Abstract: Recursive retrieval comes in several flavors: single-hop retrieval iteratively expands context around one concept, whereas multi-hop retrieval continues an evidence chain (depth) and/or searches for complementary evidence (width). Although every scenario requires, at each step, decisions on (i) what to search for next and (ii) how to organize the evidence gathered along the way, encoder training and inference remain largely scenario-specific. We introduce RDR, a recursive dense retrieval framework that unifies single- and multi-hop retrieval. At the core of RDR is an instruction-conditioned encoder trained to map a retrieval goal and observed artifacts into a dense next-step query. Repeated encoding and index lookups build a retrieval tree, and we produce readouts (i.e., evidence rankings) by aggregating evidence scores across the tree's nodes. Because the instruction is part of the embedded state, the same encoder can both refine sing
    
[^31]: 部署偏移与平局情形下的主动偏好学习

    Active Preference Learning Under Deployment Shift and Ties

    [https://arxiv.org/abs/2612.18466](https://arxiv.org/abs/2612.18466)

    该论文针对反馈来源分布存在部署偏移且评分可能出现平局的现实场景，通过局部偏差-方差分析推导出使方差最小化的数据来源分配方案，并扩展至来源与回答对的联合选择，同时刻画了固定平局参数下Rao-Kupper模型的转变行为。

    

    在大语言模型后训练中，偏好标注成本高昂，这促使人们研究能够选取最具信息量的比较样本的主动学习方法。许多此类方法都假设存在一个单一且设定良好的二元偏好模型。然而在实践中，反馈来源（如任务领域或评分者群体）之间可能存在分歧，其在数据收集阶段与部署阶段的占比可能不同，且评分者可能会报告“平局”。当单个奖励模型无法表示所有来源的偏好时，改变标注数据的来源就会改变学习到的奖励模型，即使数据量无限也是如此。我们利用局部偏差-方差分析将这种持续性效应与估计误差区分开来。我们在使用精确重要性权重以保持部署目标的设计中，推导出使方差最小化的来源分配方案，并将该方法扩展到联合选择来源与回答对的情形。对于平局反馈，我们刻画了固定平局参数下Rao-Kupper模型中的一个转变：当平局出现……（摘要在此处被截断）

    arXiv:2612.18466v1 Announce Type: cross  Abstract: Preference labels are expensive in LLM post-training, motivating active methods that select the most informative comparisons. Many such methods assume a single, well-specified binary preference model. In practice, feedback sources, such as task domains or rater groups, may disagree, their proportions may differ between collection and deployment, and raters may report ties. When one reward model cannot represent all source preferences, changing where labels come from can change the learned reward model, even with unlimited data. We use a local bias-variance analysis to separate this persistent effect from estimation error. We derive the variance-minimizing source allocation among designs that use exact importance weights to preserve the deployment objective, and extend the approach to jointly select sources and response pairs. For tied feedback, we characterize a transition in the Rao-Kupper model with a fixed tie parameter: when ties a
    
[^32]: 上下文如何影响决策？基于大语言模型的实体消歧机制分析

    How Does Context Reach the Decision? A Mechanistic Analysis of LLM-based Entity Disambiguation

    [https://arxiv.org/abs/2612.18440](https://arxiv.org/abs/2612.18440)

    该论文通过因果干预的机制分析，揭示了大语言模型重排序器在实体消歧中上下文信息与实体先验知识经由两条分离通路进入模型并融合于决定分数的共同方向，据此解释了模型的消歧错误并提出了缓解方法。

    

    大语言模型重排序器是实体消歧（ED）领域最先进的技术，但它们如何权衡提及部分的上下文与关于某个名称通常指代哪个实体的先验知识，目前尚不清楚。通过对逐点式LLM重排序器进行因果干预，我们发现这两种线索以分离的方式进入模型：候选实体的标题和描述负责读取上下文，而提及部分则由标题通路读取，其表示中已编码了对实体的先验。随后，这两个信号被合并到一个决定最终分数的共同方向上。这种整体的信息流模式在六个模型中均反复出现，并能解释重排序器的错误——此类错误发生在上下文未能排除更受欢迎的实体时。移除提及部分的影响可以修复许多此类错误，但在流行解读正确的情况下会产生负面影响，因为模型内部的先验弱于维基百科链接统计，但相对于上下文却被过度加权。用线性……（原文在此处截断）

    arXiv:2612.18440v1 Announce Type: new  Abstract: LLM rerankers are the state of the art for entity disambiguation (ED), but how they weigh a mention's context against prior knowledge of which entity a name usually denotes is unknown. Using causal interventions on pointwise LLM rerankers, we find that these two cues enter the model separately. The candidate entity's title and description read the context, while the title reads the mention, whose representation already encodes a prior over entities. Both signals are then merged onto a shared direction that determines the score. This overall pattern of information flow recurs across six models and explains the rerankers' errors, which occur when the context fails to rule out a more popular entity. Removing the mention's influence fixes many such errors but hurts where the popular reading is correct, because the model's internal prior is weaker than Wikipedia link statistics, yet over-weighted relative to the context. Replacing it with lin
    
[^33]: 迈向完全自动化的同行评审？来自 ICLR 2026 的证据：LLM 的使用如何重塑同行评审过程中的知识政治

    Towards Fully Automated Peer Review? Evidence from ICLR 2026 on How LLM Use Is Reshaping the Knowledge Politics of Peer Review Processes

    [https://arxiv.org/abs/2612.18410](https://arxiv.org/abs/2612.18410)

    该论文以 ICLR 2026 为案例，通过结合批判理论、访谈与 OpenReview 全量数据的定量分析，揭示 LLM 在同行评审中的广泛使用正在深刻重塑评审实践、认知权力、认知多样性与评审人的工作条件。

    

    我们正目睹一场由大语言模型（LLM）驱动的同行评审系统的快速变革，本文试图在不同尺度上描绘这场变革的图景，并将其与更广泛的知识生产问题联系起来：LLM 的使用如何改变同行评审的实践？LLM 生成的评审又如何影响同行评审中的认知权力、认知多样性和工作条件？本文以 ICLR 2026 会议为案例，采用跨学科混合研究方法，将批判性理论探究、对参会者的定性访谈研究，以及对 OpenReview 上完整同行评审过程的定量分析相结合。在数据女性主义原则的指引下，我们的研究结果表明：1）LLM 的使用十分普遍，几乎渗透到评审工作的方方面面，从写作辅助到理解与验证论文的正确性，但这些实践仍处于形成阶段并充满矛盾；2）（原文摘要在此处截断）

    arXiv:2612.18410v1 Announce Type: cross  Abstract: We are witnessing a rapid LLM-driven transformation of the peer review system, whose texture our paper seeks to map at different scales, connecting it to broader questions of knowledge production: how does the use of LLMs transform practices of peer review and how do LLM-generated reviews impact epistemic power, epistemic diversity, and working conditions in peer review? Using the ICLR 2026 conference as a case study, our transdisciplinary and mixed-methods approach combines critical theoretical enquiry, a qualitative interview study with participants and a quantitative analysis of the entire peer review process available on OpenReview. Woven together following data feminist principles, our results show: 1) LLM use to be widespread and affecting almost every aspect of reviewing, from writing support to understanding and verifying correctness, but also that practices are still emerging and characterised by contradictions; 2) that intens
    
[^34]: 放射学报告评估中正常与异常发现的权重校准

    Calibrating the weight of normal and abnormal findings in radiology report evaluation

    [https://arxiv.org/abs/2612.18376](https://arxiv.org/abs/2612.18376)

    提出OCHRE放射报告评估指标，通过放射科医生校准的权重区分正常与异常发现，提高了与放射科医生评估的一致性，并发布了包含324个放射科医生标注匹配发现的RadEval-MF数据集。

    

    在评估生成的放射学报告时，自动化指标通常对正常和异常发现赋予同等权重，尽管遗漏或虚构的异常发现在临床上更为重要。基于GREEN指标，我们提出了OCHRE，该指标比较生成报告与参考报告，解释发现级别的匹配与错误，并使用经过放射科医生校准的权重进行评分，这些权重能够区分正常发现与异常发现。异常发现的计数还可产生数据集级别的精确率、召回率和F1值，提供常见的分类度量标准。相对于正常发现提高异常发现的权重，并排除正常发现中的错误，提高了与放射科医生评估的一致性；而调整错误类型的权重则未带来进一步的收益。我们微调了18个开放权重模型（涵盖六个系列，参数量从270M至8B），并发布了RadEval-MF数据集，在带有错误标注的RadEval数据集基础上增加了324个由放射科医生标注的、有文本依据的匹配发现。OCHRE超越了GREEN……

    arXiv:2612.18376v1 Announce Type: cross  Abstract: Automated metrics often weight normal and abnormal findings equally when evaluating generated radiology reports, although omitted or hallucinated abnormalities matter more clinically. Building on the GREEN metric, we introduce OCHRE, which compares generated and reference reports, explains finding-level matches and errors, and scores them using radiologist-calibrated weights that distinguish normal from abnormal findings. The abnormal-finding counts also yield dataset-level precision, recall and F1, providing familiar classification measures. Upweighting abnormal relative to normal findings and excluding errors in normal findings improved agreement with radiologists; adjusting error-type weights gave no further gain. We fine-tuned 18 open-weight models (six families, 270M-8B parameters) and release RadEval-MF, adding 324 radiologist-annotated, text-grounded matched findings to the error-annotated RadEval dataset. OCHRE exceeded GREEN o
    
[^35]: QiMeng-KernelAgent：为高性能内核生成闭合反馈-行动循环

    QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation

    [https://arxiv.org/abs/2612.18369](https://arxiv.org/abs/2612.18369)

    该论文提出QiMeng-KernelAgent，一个双层闭环框架，通过修复LLM内核生成中断裂的反馈-行动循环、将硬件性能反馈与针对性优化行动对齐，显著降低了token消耗并提升了高性能GPU内核的生成质量。

    

    高性能GPU内核对现代AI系统至关重要，但其开发传统上需要大量的硬件专业知识。近年来，大型语言模型（LLM）智能体能够利用运行时和性能分析反馈来生成、验证和优化内核，但性能优化仍然极度消耗token，且往往远不及专家水平。我们发现核心瓶颈在于反馈-行动循环的断裂：硬件性能分析数据虽然能揭示执行症状，却无法提供从症状到瓶颈或可执行程序修改的可靠因果映射。因此，现有智能体在很大程度上是在庞大且相互耦合的CUDA优化空间中进行黑盒试错，导致冗余迭代和高昂的token消耗。我们提出QiMeng-KernelAgent，这是一个双层闭环框架，能够将性能反馈与有针对性的优化行动对齐。其上层引入了PlanDSL，一种领域特定语言……

    arXiv:2612.18369v1 Announce Type: cross  Abstract: High-performance GPU kernels are critical to modern AI systems, yet their development traditionally requires substantial hardware expertise. Recent large language model (LLM) agents can generate, validate, and optimize kernels using runtime and profiling feedback, but performance optimization remains token-intensive and often falls far short of expert practice. We find that the central bottleneck is a broken feedback-action loop: hardware profiles expose execution symptoms but do not provide a reliable causal mapping to bottlenecks or actionable program revisions. Consequently, existing agents largely perform black-box trial-and-error over an enormous, coupled CUDA optimization space, leading to redundant iterations and high token consumption. We propose QiMeng-KernelAgent, a dual-layer closed-loop framework that aligns performance feedback with targeted optimization actions. Its upper layer introduces PlanDSL, a domain-specific langua
    
[^36]: DADR：面向掩码扩散语言模型文本采样的依赖感知起草与修订方法

    DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.18366](https://arxiv.org/abs/2612.18366)

    提出无需训练的两阶段解码器DADR，通过依赖感知的起草策略和间隔修订机制，解决了掩码扩散语言模型在生成开放式文本时因同批位置独立采样而导致的重复循环（92-96%输出受影响）及联合分布信息损失问题。

    

    掩码扩散语言模型以并行方式生成文本：每次前向传播会预测所有被掩码的位置，解码器则决定提交哪些预测。同一次传递中提交的位置是相互独立采样的，因此这一选择决定了模型联合分布信息损失的程度。目前大多数已发表的解码器只提交置信度最高的位置，且是为贪婪式推理任务设计的。在LLaDA-8B上不使用半自回归块对开放式文本进行token采样时，top-k和阈值置信度解码器在92-96%的输出中会陷入重复循环。我们提出DADR，这是一种无需训练的两阶段解码器。第一阶段为依赖感知起草（DAD），在一个成对代价模型下贪婪地构建每次传递的提交集合，该模型假设位置间的依赖性随距离增大而减弱、随两个位置各自的熵增大而增强；该代价模型只需在一个小型掩码扩散模型上通过反事实测量拟合一次，之后即可不经修改地复用。随后进行间隔修订……（原文摘要在此处截断）

    arXiv:2612.18366v1 Announce Type: new  Abstract: Masked diffusion language models write in parallel: each forward pass predicts every masked position, and the decoder chooses which predictions to commit. Positions committed in the same pass are sampled independently, so this choice controls how much of the model's joint distribution is lost. Most published decoders commit the most confident positions and were developed for greedy reasoning. When tokens are sampled for open-ended text on LLaDA-8B without semi-autoregressive blocks, top-k and threshold confidence decoders fall into repetition loops in 92-96% of outputs. We propose DADR, a training-free decoder with two stages. A dependence-aware draft (DAD) builds each pass's commit set greedily under a pairwise cost model in which dependence falls with distance and grows with the entropy of both positions; the model is fitted once to counterfactual measurements on a small masked diffusion model and reused unchanged. Spaced revision then
    
[^37]: EventBound-Lit：叙事转换分数到底测量了什么？

    EventBound-Lit: What Do Narrative Transition Scores Measure?

    [https://arxiv.org/abs/2612.18339](https://arxiv.org/abs/2612.18339)

    本研究构建了EventBound-Lit基准来探究语言模型惊讶信号与叙事事件分割的关系，发现仅依赖局部表层文本形式的简单分类器在识别叙事转换方面远胜语言模型分数，表明这些信号未必真正反映语言模型对叙事结构的追踪能力。

    

    先前的工作将语言模型（LM）的惊讶信号与人类对叙事的事件分割联系起来，这常被当作语言模型能够追踪叙事结构的证据。我们追问：这些分数究竟测量了什么？EventBound-Lit 基于LitBank中专家标注的事件与实体跨度，为60个公有领域文学片段中的1,301个句子间隙推导出类型化标签：事件起始代理指标、人物变化、地点变化、实体变化，以及它们的宽泛并集。在一项盲审中，两名独立阅读者在21%的事件起始间隙处标记了边界，而在没有标注事件的间隙处仅标记了2-3%的边界。我们使用困惑度、KL散度更新和隐状态变化对33个开源权重语言模型进行评分，并提示四个指令微调模型进行“是/否”判断。各信号在开发集片段上进行选择，随后在留出片段上与一个仅依据局部表层文本形式的分类器进行比较。在宽泛并集上，该分类器对叙事转换的排序效果达到所选语言模型分数的两倍以上，并且将该分数对表层形式特征进行回归后……（摘要原文在此处截断）

    arXiv:2612.18339v1 Announce Type: cross  Abstract: Prior work links language-model (LM) surprise signals to human event segmentation of narratives, often as evidence that LMs track narrative structure. We ask what such scores measure. EventBound-Lit derives typed labels for 1,301 sentence gaps in 60 public-domain literary passages from LitBank's expert event and entity spans: an event-onset proxy, character, location, and entity shifts, and their broad union. In a blind audit, two independent readers marked boundaries at 21% of onset gaps and at 2-3% of gaps without an annotated event. We score 33 open-weight LMs with surprisal, KL update, and hidden-state change, and prompt four instruction-tuned models for Yes/No judgments. Signals are selected on development passages and compared on held-out ones with a classifier that sees only local surface form. On the broad union, this classifier ranks transitions more than twice as well as the selected LM score, and regressing the score on surf
    
[^38]: Adaptive-TIR：通过潜在知识探测缓解工具集成推理中的工具过度使用

    Adaptive-TIR: Mitigating Tool Overuse in Tool-Integrated Reasoning through Latent Knowledge Probing

    [https://arxiv.org/abs/2612.18312](https://arxiv.org/abs/2612.18312)

    该论文提出Adaptive-TIR三段式路由方法，利用在冻结模型隐藏状态上训练的轻量线性探针评估模型自身的可回答性，对确定性问题直接选择无工具或工具执行，仅在知识边界不确定时生成短草稿并结合草稿熵级联判断，从而避免不必要的工具调用、降低成本并防止正确答案翻转。

    

    工具集成推理通过检索与计算增强语言模型，但即使模型的参数知识已经足够，模型也常常调用工具，这不仅增加了成本，有时还会导致相比无工具执行时出现正确答案翻转为错误答案的情况。我们将选择性工具使用视为不确定性下的路由问题。基于查询级的无工具执行结果，我们在冻结骨干模型的最终输入token隐藏状态上训练一个轻量级线性探针，以估计模型特定的可回答性。尽管这一生成前评分具有信息量，但其判别能力在知识边界附近会下降。因此，我们提出Adaptive-TIR——一个三段式路由器，它将高分与低分查询直接分派给无工具执行和工具集成执行，同时为不确定的情况保留一个有界的短草稿（不超过80个token）。在该中间区间内，Probe-Cascade将生成前评分与草稿熵相结合，以解决歧义（原文摘要在此处截断）。

    arXiv:2612.18312v1 Announce Type: new  Abstract: Tool-integrated reasoning (TIR) augments language models with retrieval and computation, but models often use tools even when their parametric knowledge is sufficient, increasing cost and sometimes coinciding with correct-to-incorrect answer flips relative to Tool-Free execution. We study selective tool use as a routing problem under uncertainty. From query-level Tool-Free outcomes, we train a lightweight linear probe on the final input-token hidden state of a frozen backbone to estimate model-specific answerability. Although this pre-generation score is informative, its discrimination degrades near the knowledge boundary. We therefore introduce Adaptive-TIR, a three-band router that directly dispatches high- and low-score queries to Tool-Free and TIR execution, while reserving a bounded short draft ($\leq 80$ tokens) for uncertain cases. Within this band, Probe-Cascade combines the pre-generation score with draft entropy to resolve ambi
    
[^39]: 路由器为路由器作路由：你的MoE内部路由器其实是一个隐性的外部LLM路由器

    Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router

    [https://arxiv.org/abs/2612.18311](https://arxiv.org/abs/2612.18311)

    本文提出将MoE模型的内部路由器直接用作外部LLM模型路由器，并证明其路由模式能够捕捉任务所需能力、不同模型正确回答所共享的专家激活特征，以及各模型的写作风格。

    

    模型路由为每个查询从候选模型池中选择一个模型，以平衡回答质量与推理成本。当前的路由器依赖于来自预训练模型的免训练先验（例如文本嵌入），或基于有限标注路由数据训练的预测器。然而，近期的基准测试表明，即使是先进的路由器也可能表现不如最佳的单个模型。先前的研究显示，混合专家模型会在不同任务和领域上激活不同的专家。这一观察启发了我们的核心假设：MoE的内部路由器本身可以直接用作外部LLM路由器。我们的实验揭示了三个发现：（1）在查询层面，路由模式能够捕捉任务所需的能力；（2）在回答层面，来自不同模型的正确回答会在深层MoE层中引发相似的专家激活模式；（3）在模型层面，回答路由模式还能反映每个模型的写作风格。更重要的是……

    arXiv:2612.18311v1 Announce Type: new  Abstract: Model routing selects a model from a pool of candidates for each query to balance answer quality and inference cost. Current routers rely on training-free priors from pretrained models (e.g., text embeddings) or predictors trained on limited labeled routing data. Yet recent benchmarks show that even advanced routers can underperform the best single model. Prior studies have shown that mixture-of-experts (MoE) models activate different experts across tasks and domains. This observation motivates our central hypothesis: a MoE's internal router can itself serve as an external LLM router.   Our experiments reveal three findings: (1) at the query level, routing patterns capture the capabilities a task requires, (2) at the response level, correct answers from different models elicit similar patterns of expert activation in deep MoE layers, and (3) at the model level, response routing patterns also reflect each model's writing style. More impor
    
[^40]: 个性化语言嵌入揭示了人类意义表征中的结构化个体差异

    Personalising language embeddings reveals structured individual differences in how humans represent meaning

    [https://arxiv.org/abs/2612.18258](https://arxiv.org/abs/2612.18258)

    该研究发现个体语义判断具有稳定且可泛化的结构，仅用十分钟行为数据对语言嵌入进行个性化适配即可将语义判断预测性能提升约45%，从而揭示出人类意义表征中系统性的个体差异。

    

    人们在词语所关联的意义上存在个体差异，但这些差异在不同概念之间如何组织仍不清楚。本研究检验了个体语义判断是否揭示出稳定且可泛化的结构，以及个性化语言嵌入能否捕捉这种结构。我们通过跨多个会话的多重排列判断来测量语义几何。参与者在会话内和会话间的判断彼此更为相似，而不是与其他人或嵌入的判断相似。仅使用十分钟的行为数据对语言嵌入进行个体化适配，即可将预留判断的预测性能提升约45%，且这种收益可扩展到训练中未出现的词对和词语。人口统计学与经验特征既可预测嵌入与人类之间的分歧，也可预测个体对共享语义结构的偏离。个体的偏离在不同语义领域和词语属性上呈现出系统性变化。这些发现……（摘要截断）

    arXiv:2612.18258v1 Announce Type: new  Abstract: People differ in the meanings they associate with words, but how these differences are organised across concepts remains unclear. Here we tested whether individual semantic judgements reveal stable, generalisable structure and whether personalising language embeddings can capture it. We measured semantic geometries using multiple-arrangement judgements across multiple sessions. Participants' judgements were more similar within and across sessions than to those of other people or embeddings. Adapting embeddings to individuals using ten minutes of behavioural data improved prediction of held-out judgements by approximately 45%, with benefits extending to word pairs and words absent from training. Demographic and experiential characteristics predicted both embedding-human divergence and individual departures from shared semantic structure. Individual departures varied systematically across semantic domains and word properties. These finding
    
[^41]: DartMoQP：面向混合专家模型的混合精度量化与剪枝统一框架

    DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models

    [https://arxiv.org/abs/2612.18252](https://arxiv.org/abs/2612.18252)

    提出DartMoQP框架，将剪枝重新定义为“0比特量化”并与量化统一到同一代理损失定价空间中，利用精确动态规划在微专家粒度上分配比特预算，从而实现MoE模型量化与剪枝的一体化压缩。

    

    混合专家模型庞大的参数量使得压缩变得至关重要，然而现有方法要么将量化与剪枝视为彼此独立的目标，要么通过权重空间代理将二者统一，而这些代理方法在旋转和向量量化下会失效，导致灾难性的精度下降。在超低位宽下，剪枝哪些单元以及剩余单元应分配多少比特，实际上是一个统一的分配问题，而非两个独立问题。剪枝并不具有独立的地位，因为其代价与其他任何操作一样都是重构误差：即用零替换单元权重所产生的误差。我们提出 DartMoQP，一个在微专家粒度上的统一混合精度量化与结构化剪枝框架：0比特作为一种常规位宽进入候选集，在与量化相同的代理损失空间中定价，并通过精确动态规划在各微专家之间分配比特预算。0比特的代价可以通过将权重直接置零来测量……

    arXiv:2612.18252v1 Announce Type: new  Abstract: The massive parameter count of Mixture-of-Experts (MoE) models makes compression essential, yet existing methods either treat quantization and pruning as disjoint objectives or unify them through weight-space surrogates that break down under rotation and vector quantization, causing catastrophic accuracy degradation. At ultra-low bit widths, which units to prune and how many bits the remaining units receive are one allocation question, not two. Pruning has no independent identity because its cost is a reconstruction error like any other: the error of replacing a unit's weights with zero. We propose DartMoQP, a unified mixed-precision quantization and structured pruning framework at micro-expert granularity: 0-bit enters the candidate set as a regular bitwidth priced in the same proxy-loss space as quantization, and an exact dynamic program allocates the bit budget across micro-experts. The 0-bit price can be measured directly by zeroing 
    
[^42]: CoWISE：联合训练大语言模型智能体与世界模型以表达和使用世界信息

    CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information

    [https://arxiv.org/abs/2612.18226](https://arxiv.org/abs/2612.18226)

    CoWISE通过联合训练让世界模型从智能体的任务结果中学习“表达什么”与“如何表达”，并因两者共享同一骨干网络而使智能体内化世界模型的能力，从而更有效地辅助决策。

    

    世界模型帮助大语言模型智能体预判动作结果，但它们大多被训练用于复现真实的下一时刻观测。然而在指导智能体决策时，这种精确预测会将世界模型的容量浪费在不相关的细节上，甚至可能淹没智能体真正需要的信息。我们提出CoWISE，从智能体的任务结果中学习世界模型预测的内容与形式。冷启动阶段让世界模型学会多样化的文本和代码表达形式。在联合训练过程中，智能体依据世界模型的预测保留或修改每个动作，因此任务结果会筛选出那些有助于智能体成功的预测。与以往联合训练中世界模型仍然只是复现环境、仅从能力不断提升的智能体那里获得更多训练数据不同，CoWISE使世界模型能够随着智能体能力的变化而调整其表达内容。由于两个角色共享同一骨干网络，智能体反过来也内化了世界模型的能力：超越预判……（摘要原文在此处被截断）

    arXiv:2612.18226v1 Announce Type: new  Abstract: World models help large language model agents anticipate action outcomes, but are mostly trained to reproduce the real next observation. When guiding agent decisions, however, such exact predictions waste world-model capacity on irrelevant details that can also bury what the agent needs. We propose CoWISE, which learns the content and form of world-model predictions from the agent's task outcome. A cold start teaches the world model diverse text and code forms. During joint training, the agent keeps or revises each action based on world-model predictions, so the task outcome selects those that help the agent succeed. Unlike prior joint training, where the world model still reproduces the environment and gains only more training data from the improving agent, CoWISE lets it adapt what it expresses as the agent's abilities change. Since both roles share one backbone, the agent in turn internalizes the world model's abilities: beyond antici
    
[^43]: ADMIT：面向文档问答智能体的支持门控式内存写入准入机制

    ADMIT: Support-Gated Memory-Write Admission for Document QA Agents

    [https://arxiv.org/abs/2612.18217](https://arxiv.org/abs/2612.18217)

    ADMIT通过检查拟写入内存的中间答案是否有读者可见文本的证据支持（每次最多允许一次重读），将答案交付与自动复用分离，消除了词汇污染并显著提升了文档问答智能体的下游性能。

    

    文档问答智能体在验证最终答案之前，可能会在后续的检索与综合过程中复用未经证实的中间答案。我们将基于证据的存储决策形式化为证据约束内存准入（ECMA），并提出ADMIT方法，将答案交付与自动复用分离开来。ADMIT会检查每个拟写入的值是否出现在读者可见的文本中，并允许每次拟写入最多进行一次重读。重读后仍未通过该检查的值将被排除在可复用内存之外，而原始答案仍可作为临时输出保留。在三种代表性智能体设计上，ADMIT将词汇污染从13.67%降低至零，并且在基于子字符串的度量下，比同样实现零污染的答案拒绝策略高出5.56个百分点。在受控的下游问答测试中，基于证据的选择相比持续存储平均提升3.50个百分点，相比随机扣留相同数量写入平均提升3.33个百分点。

    arXiv:2612.18217v1 Announce Type: new  Abstract: Document QA agents may reuse unverified intermediate answers in later retrieval and synthesis before checking the final answer. We formalize evidence-based storage decisions as Evidence-Constrained Memory Admission (ECMA) and propose ADMIT to separate answer delivery from automatic reuse. ADMIT checks whether each proposed value appears in reader-visible text and permits at most one reread per proposed write. Values failing this check after rereading are withheld from reusable memory, while original answers remain available as tentative outputs. Across three representative agent designs, ADMIT reduces lexical contamination from 13.67% to zero and scores 5.56 pp above an answer-refusal policy with the same zero contamination under a substring-based metric. In controlled downstream QA tests, evidence-based selection yields mean score gains of 3.50 pp over continued storage and 3.33 pp over randomly withholding the same number of writes. Wi
    
[^44]: 使用BanglaMix-v1数据集评估预训练语音分离模型向孟加拉语的跨语言迁移

    Evaluating Cross-Lingual Transfer of Pretrained Speech Separation Models to Bengali Using the BanglaMix-v1 Dataset

    [https://arxiv.org/abs/2612.18206](https://arxiv.org/abs/2612.18206)

    该论文发布了首个专门的孟加拉语语音分离数据集BanglaMix-v1，评估了预训练语音分离模型向孟加拉语的跨语言零样本迁移能力，并证明在100%重叠条件下全参数微调MossFormer2可将平均SI-SDRi从20.37 dB提升至22.03 dB。

    

    由于现有的预训练系统主要基于英语语料库开发，而针对孟加拉语的语音分离资源仍然稀缺，因此可靠地分离重叠的孟加拉语语音仍具挑战性。据我们所知，本工作引入了BanglaMix-v1，这是首个专门面向孟加拉语的语音分离数据集。该数据集包含156名说话人和49.80小时的保留源语音，按说话人不相交的方式划分分区，包含单一的两人说话训练配置，以及由最大重叠上限分别为25%、50%、75%和100%定义的四个测试变体。在所评估的预训练系统中，MossFormer2-SS-16k在我们的数据集上取得了最强的零样本性能，在四个测试变体上的平均SI-SDRi为20.37 dB。在以100%最大重叠条件生成的BanglaMix-v1训练集上对MossFormer2进行全参数微调，将平均SI-SDRi提升至22.03 dB，带来了（原文此处数字被截断）的绝对增益。

    arXiv:2612.18206v1 Announce Type: cross  Abstract: Reliable separation of overlapping Bengali speech remains challenging because existing pretrained systems are developed primarily on English corpora, while Bengali-specific separation resources remain scarce. To the best of our knowledge, this work introduces BanglaMix-v1, the first dedicated Bengali speech-separation dataset. It comprises 156 speakers and 49.80 hours of retained source speech, organized into speaker-disjoint partitions with a single two-speaker training configuration and four test variants defined by maximum-overlap caps of 25%, 50%, 75%, and 100%. Among the evaluated pretrained systems, MossFormer2-SS-16k achieved the strongest zero-shot performance on our dataset, with a mean SI-SDRi of 20.37 dB across the four test variants. Full-parameter fine-tuning of MossFormer2 on the BanglaMix-v1 training set generated with a 100% maximum-overlap condition increased the mean SI-SDRi to 22.03 dB, yielding an absolute gain of 1
    
[^45]: SycoFarm：面向农业知识的大语言模型谄媚行为基准测试

    SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge

    [https://arxiv.org/abs/2612.18198](https://arxiv.org/abs/2612.18198)

    该论文构建了SycoFarm基准数据集，基于701个领域专家验证的农业问答对和约35k个两轮人类质疑场景样本，首次系统评估了大语言模型在农业知识领域面对人类质疑时的谄媚行为。

    

    大语言模型（LLM）被从事农业任务的专业人士广泛使用。这种对LLM的依赖会显著影响农业专业人士在学术研究、咨询实践、政策制定和技术方面的决策。然而，现有的农业基准数据集旨在提升LLM对农业知识的覆盖范围，而其回答在专业交流场景下的可信度仍是未知的。为填补这一空白，我们首先构建了一个基准数据集——SycoFarm。该数据集基于701个经领域专家验证的农业问答对及农业知识，同时包含约35k个样本，用于两轮问答场景，其中人类以不同的领域知识类型、施压语气和专业水平对回答提出质疑。随后，我们评估了农业领域LLM的谄媚行为，结果显示当人类以科学上具有误导性的说法质疑LLM的正确回答时……

    arXiv:2612.18198v1 Announce Type: new  Abstract: Large language models (LLMs) are widely used by professionals engaged in agriculture tasks. This reliance on LLMs can significantly influence agricultural professionals' decision making in academic research, advisory practice, policy, and technology. However, current agriculture benchmark datasets are designed to enhance the coverage of agriculture knowledge in LLMs, while the trustworthiness of their responses under professional communication settings remains unknown. To fill this gap, we first curated a benchmark dataset - SycoFarm. Based upon 701 domain-expert-verified agriculture question-answer pairs and agriculture knowledge, SycoFarm also includes ~35k examples designed for a two-round question answer setting where human dispute with various domain knowledge types, pressure tones, and profession levels. We then evaluated agriculture LLM sycophancy and showed that when human challenge correct LLM responses with scientifically misle
    
[^46]: 迈向少样本手语识别

    Towards Few-Shot Sign Language Recognition

    [https://arxiv.org/abs/2612.18177](https://arxiv.org/abs/2612.18177)

    本文提出高路数少样本手语识别这一新任务，揭示了大词汇量候选集下手语识别准确率随候选数量增长而持续下降的问题，且现有方法（包括多模态大语言模型）在此设置下均表现不佳。

    

    孤立手语识别（SLR）通常假设词汇表固定，且每个类别都有充足的标注视频。然而，新兴概念和特定领域的应用常常引入新的手语词汇，而这些词汇仅有少量标注样本可用。现有的少样本识别协议主要在小规模候选集上评估模型，例如5-way或10-way分类，这可能大大低估了大词汇量下手语识别的实际难度。在这项工作中，我们研究了高路数少样本手语识别任务，其中每个未标注的手语视频必须与大量候选词汇进行区分。我们的分析表明，随着候选集规模的增大，识别准确率持续下降，视觉上相似的竞争性词汇越来越多地将真实词汇从顶部预测中挤出。当前的多模态大语言模型在这种设置下同样表现不佳，其中表现最好的……（摘要在此处截断）

    arXiv:2612.18177v1 Announce Type: cross  Abstract: Isolated sign language recognition (SLR) typically assumes a fixed gloss vocabulary with sufficient labeled videos for each category. However, emerging concepts and domain-specific applications often introduce new glosses for which only a few labeled examples are available. Existing few-shot recognition protocols mainly evaluate models over small candidate sets, such as 5-way or 10-way classification, which may substantially underestimate the difficulty of SLR over large gloss vocabularies. In this work, we investigate high-way few-shot SLR, where each unlabeled sign video must be distinguished from a large number of candidate glosses. Our analysis shows that recognition accuracy consistently decreases as the candidate set grows, with visually similar competing glosses increasingly displacing the ground-truth gloss from the top prediction. Current multimodal large language models also struggle in this setting, with the best-performing 
    
[^47]: 多候选言语化作为反应性测量工具：同质化与知识坍缩下的分类体系、调和与界限

    Multi-Candidate Verbalization as a Reactive Measurement Instrument: Taxonomy, Reconciliation, and Bounds under Homogenization and Knowledge Collapse

    [https://arxiv.org/abs/2612.18153](https://arxiv.org/abs/2612.18153)

    该论文提出应将多候选言语化（MCV）重新概念化为一种“反应性测量工具”而非统一的去偏或抗坍缩疗法，通过建立分类体系、调和分析与界限刻画，区分了表面多样性与分布忠实性，并界定了其在同质化与知识坍缩背景下的适用边界。

    

    后训练对齐降低了每个提示的输出多样性，使生成结果集中于规范模式，并收紧了跨文档信息密度的离散度（即使预训练推动文本内部趋于一致）；另一方面，对AI中介知识和自消耗训练循环的依赖引发了知识坍缩与长尾侵蚀的担忧。多候选言语化（MCV）——包括言语化采样（VS）和加权多估计提示——既被广泛用作推理时的抗坍缩干预手段，也被用作测量认知偏差、社会刻板印象和校准的测量工具。将MCV视为统一的去偏或抗坍缩疗法，混淆了表面多样性与分布忠实性这两个概念。MCV实际上是一种反应性测量工具：虽然它在创意生成中扩大了表面变异，但在封闭的OlympiadBench数学任务上，免训练的分布引出表现不如单一配置……（摘要原文在此处截断）

    arXiv:2612.18153v1 Announce Type: cross  Abstract: Post-training alignment reduces per-prompt output diversity and concentrates generations on canonical modes, while tightening cross-document information-density dispersion even as pretraining drives within-text uniformity; separately, knowledge collapse and long-tail erosion concerns arise from reliance on AI-mediated knowledge and self-consuming training loops. Multi-Candidate Verbalization (MCV)--including Verbalized Sampling (VS) and weighted multi-estimate prompts--is widely used both as an inference-time anti-collapse intervention and as a measurement instrument for cognitive biases, social stereotypes, and calibration. Treating MCV as a uniform debiasing or anti-collapse cure conflates surface diversity with distributional faithfulness. MCV is a reactive measurement instrument: while it expands surface variation in creative generation, on closed OlympiadBench math training-free distribution elicitation underperformed single-confi
    
[^48]: VEL：面向递归自我改进智能体的可验证经验学习

    VEL: Verifiable Experiential Learning for Recursive Self-Improving Agents

    [https://arxiv.org/abs/2612.18128](https://arxiv.org/abs/2612.18128)

    提出VEL框架，通过强化学习实现可验证的经验学习，以清晰的跨回合表述将经验学习能力隔离出来，让LLM智能体能够从同一任务的多次顺序尝试中提取并复用有用经验，实现递归自我改进。

    

    大型语言模型（LLM）智能体正越来越多地应用于需要持续交互和迭代决策的长时程任务。在这类环境中，智能体通常需要从之前的尝试中学习，通过从过去的经验中提取并复用有用的知识来改进未来的行为。这种能力被称为经验学习，对于使智能体能够逐步适应并超越其初始能力至关重要。近期的方法试图通过强化学习（RL）来增强经验学习，但它们通常依赖于粗粒度且隐式的基于结果的奖励，对于智能体应如何利用先前经验所提供的指导十分有限。我们提出了VEL，一个用于可验证经验学习的强化学习框架。VEL通过清晰的跨回合（cross-episode）表述将经验学习能力隔离开来：智能体在同一个任务上进行多次顺序尝试……

    arXiv:2612.18128v1 Announce Type: new  Abstract: Large language model (LLM) agents are increasingly applied to long-horizon tasks that require sustained interactions and iterative decision-making. In such environments, agents often need to learn from their previous attempts, improving future behaviors by extracting and reusing useful knowledge from past experiences. This capability, known as experiential learning, is essential for enabling agents to progressively adapt and improve beyond their initial capabilities. Recent approaches have sought to enhance experiential learning through reinforcement learning (RL), yet they typically rely on coarse-grained and implicit outcome-based rewards, providing limited guidance on how agents should leverage prior experiences. We propose VEL, an RL framework for verifiable experiential learning. VEL isolates the experiential learning capability through a clear cross-episode formulation: the agent makes multiple sequential attempts on the same task 
    
[^49]: 携带证明的声明：面向大语言模型数据陈述的声明级验证

    Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements

    [https://arxiv.org/abs/2612.18116](https://arxiv.org/abs/2612.18116)

    该论文提出携带证明的声明（PCC）方法，通过让模型生成声明框架、由确定性渲染器写出事实词语并执行五项机械检查，将验证保证从单个数字扩展到整句声明，无需模型调用即可验证语言模型数据陈述中的事实词与连接词逻辑。

    

    当语言模型基于官方统计数据回答问题时，答案中一个错误的数字可能会误导读者。携带证明数字（PCN）通过将展示的每个数字与权威记录进行核对来解决这一问题。然而，即使句子中的每个数字都经过了验证，句子仍然可能给出错误的国家或错误的变化方向。在本文中，我们提出了携带证明的声明（PCC），它将保证范围从数字扩展到整个声明。在PCC中，模型编写一个声明框架，即一种句子的形状，其中承载事实的词语是对记录的引用或对记录之间已声明关系的引用，然后由一个确定性渲染器写出这些词语。当一个框架通过五项机械检查时即被接受，而像“但是”这样的连接词只有在其所断言的条件成立时才会被接受。验证过程无需调用模型，并且适用于流式输出的答案。我们证明，在关于有限已声明词汇表的五个明确假设下……

    arXiv:2612.18116v1 Announce Type: cross  Abstract: When a language model answers a question from official statistics, a wrong figure in the answer can mislead its reader. Proof-Carrying Numbers (PCN) addresses this by verifying each number shown against an authoritative record. However, a sentence can still give the wrong country or the wrong direction while every number in it is verified. In this paper, we propose Proof-Carrying Claims (PCC), which extends the guarantee from the number to the whole claim. In PCC, the model writes a claim frame, i.e., the shape of a sentence whose fact-bearing words are references to records or to declared relations over them, and a deterministic renderer writes those words. A frame is accepted when five mechanical checks pass, and a connector such as "but" is accepted only when the condition it asserts holds. Verification needs no model call and works on streamed answers. We prove that, under five explicit assumptions about a finite declared vocabular
    
[^50]: Gordian：解开难题之结，将Transformer升级为无位置编码的长上下文混合模型

    Gordian: Cutting the Knot to Upcycle Transformers into Position-Free Long-Context Hybrids

    [https://arxiv.org/abs/2612.18111](https://arxiv.org/abs/2612.18111)

    提出Gordian方法，无需重新预训练即可将预训练Transformer升级为无位置编码的长上下文混合模型：通过在蒸馏早期随机步骤移除RoPE、用免训练的记忆下限与注意力温度修正线性层的记忆溢出问题，并借助CARVE放置注意力层。

    

    混合语言模型将线性注意力层或状态空间层与少量softmax注意力层交错组合。由于循环层承担了token顺序的编码，从头预训练的混合模型可以舍弃位置编码；但通往混合模型的廉价途径——升级预训练的Transformer——会继承教师的旋转位置编码及其在训练长度上的限制。Gordian在升级过程中移除RoPE，无需任何重新预训练，前提是做好两件事。时机：若在蒸馏后期移除RoPE，会造成7.3分的损失且模型永远无法恢复；若在早期以随机步骤移除，则代价很小。记忆：超出训练窗口后，混合模型的失效不在注意力，而在于如今承载位置信息的线性层——它们保留的历史信息超出了训练中见过的范围；一个免训练的记忆下限和注意力温度可以修正这一问题，而CARVE负责放置注意力层。在来自四个基础模型的八个混合模型上，我们的NoLo模型保持在3个点（原文在此处截断）……

    arXiv:2612.18111v1 Announce Type: new  Abstract: Hybrid language models interleave linear-attention or state-space layers with a few softmax-attention layers. Because the recurrent layers encode token order, hybrids pretrained from scratch can drop positional encodings, but the cheap route to a hybrid, upcycling a pretrained transformer, inherits the teacher's rotary embeddings (RoPE) and their limit at the trained length. Gordian removes RoPE during upcycling, with no pretraining, once two things are right. Timing: removed late in distillation, RoPE costs 7.3 points that the model never recovers; removed on random steps early, it costs little. Memory: past the trained window the hybrid fails not in attention but in the linear layers that now carry position, which keep more history than they saw in training; a training-free memory floor and attention temperature correct this, and CARVE places the attention layers. On eight hybrids from four base models, our NoLo models stay within 3 po
    
[^51]: CAMEL框架：一个用于扩展智能体系统和应用的综合框架

    CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications

    [https://arxiv.org/abs/2612.18082](https://arxiv.org/abs/2612.18082)

    CAMEL是一个基于可进化性、可扩展性、有状态性和代码即提示四大核心原则的多智能体框架，旨在通过规模化探索智能体的规模定律，并在30多个基准测试中验证了其通用性和有效性。

    

    尽管关于多智能体系统的研究已经展示了它们处理日益复杂任务的潜力，我们旨在提供一个研究基础设施，用于发现智能体的规模定律——我们假设这些定律源于智能体数量、环境和进化的规模化扩展。基于这一目标，我们提出了CAMEL，一个建立在四大核心原则之上的多智能体框架：可进化性、可扩展性、有状态性和代码即提示。它提供了一套即插即用的模块化组件，其接口同时为自主编码智能体和人类开发者而设计。我们在多个领域的30多个基准测试和应用上对该框架进行了实证评估，展示了其通用性和有效性。CAMEL以Apache-2.0许可证开源，已获得超过18,000颗星标和2,200次分支。

    arXiv:2612.18082v1 Announce Type: cross  Abstract: While research on multi-agent systems has shown their potential to handle increasingly complex tasks, we aim to provide a research infrastructure for finding the scaling laws of agents, which we hypothesize emerge from scaling the number of agents, environments, and evolution. Guided by this, we propose CAMEL, a multi-agent framework built on four core principles: evolvability, scalability, statefulness, and code-as-prompt. It provides a suite of plug-and-play modular components, with interfaces designed for both autonomous coding agents and human developers. We empirically evaluate the framework on 30+ benchmarks and applications across several domains, demonstrating its generality and effectiveness. CAMEL is open-sourced under the Apache-2.0 license and has received over 18,000 stars and 2,200 forks.
    
[^52]: PivotDraft：投机解码中超越第一棵草拟树的重草拟方法

    PivotDraft: Redrafting Beyond the First Tree in Speculative Decoding

    [https://arxiv.org/abs/2612.18073](https://arxiv.org/abs/2612.18073)

    PivotDraft 通过在 BF16 验证前增加共享缓存的 FP8 预览与重草拟阶段，使投机解码能够超越第一棵草拟树的叶子继续扩展生成子树，从而在固定验证预算下突破单次奖励令牌的限制并提升加速效果。

    

    在固定验证预算下，基于树的投机解码需要在分支宽度与路径深度之间进行权衡，一旦验证到达叶子节点，目标模型便只能获得一个额外的奖励令牌。使用中间代理预览草拟树可以识别出有希望的路径，但修剪现有分支无法在其叶子之外添加新令牌，而在同一轮内重新草拟则会带来重复的前缀缓存开销以及由代理误差引发的级联拒绝风险。为应对这些挑战，我们提出了 PivotDraft，它在单遍 BF16 验证之前增加了一个共享缓存的 FP8 预览与重草拟阶段。FP8 代理直接读取目标模型已确认的 BF16 KV 缓存，追踪出一条临时主干并预测一个树内或树外的端点，并行的块草拟器随后从该端点扩展出一个延续子树。在五个数据集（HumanEval、MBPP、GSM8K、MATH-500 和 Stanford Alpaca）上，使用 Qwen3-4B 和 Qwen3-8B 模型，在贪婪解码和温度采样条件下进行了评估。

    arXiv:2612.18073v1 Announce Type: new  Abstract: Under a fixed verification budget, tree-based speculative decoding trades branching width against path depth, limiting the target model to one bonus token once verification reaches a leaf. Previewing a draft tree with an intermediate proxy identifies a promising path, yet pruning existing branches cannot add tokens beyond its leaves, while redrafting within the round risks duplicate prefix-cache overhead and cascading rejections from proxy errors. To address these challenges, we introduce PivotDraft, which adds a shared-cache FP8 preview-and-redraft stage before single-pass BF16 verification. Reading the target's confirmed BF16 KV cache directly, the FP8 proxy traces a provisional trunk and predicts an in-tree or off-tree endpoint, from which the parallel block drafter expands a continuation subtree. Across five datasets (HumanEval, MBPP, GSM8K, MATH-500, and Stanford Alpaca) on Qwen3-4B and Qwen3-8B under greedy decoding and temperature
    
[^53]: FinBERT-FOMC-Aspects：面向中央银行增长-就业-通胀困境的方面条件化情感模型

    FinBERT-FOMC-Aspects: An Aspect-Conditioned Sentiment Model for the Central Bank's Growth-Employment-Inflation Dilemma

    [https://arxiv.org/abs/2612.18072](https://arxiv.org/abs/2612.18072)

    本文提出FinBERT-FOMC-Aspects模型，通过将方面名称与句子作为文本对输入单一微调的FinBERT，分别测量FOMC会议纪要中句子相对于增长、就业和通胀三个政策目标的情感，解决了同一句话对不同经济目标传递相反信号而传统单输出情感模型无法捕捉的问题。

    

    应用于FOMC会议纪要的情感模型通常每句只返回一个情感极性，然而同一句话可能对增长、就业和通胀传递相反的信号。由于FOMC关于实体经济活动的语言占主导地位，单输出模型主要与增长维度对齐，而对双重使命中通胀方面的信息几乎无从体现。因此，测量问题的核心在于目标设定，而不仅仅是模型准确性。我们的目标是使每个情感评分所对应的政策目标明确且可测量。为此，我们将该任务重新表述为方面条件化分类：一个经过微调的FinBERT模型接收方面名称和句子组成的文本对，并返回该句子相对于该方面的情感。该模型在包含10,500个句子行（9,581个独特的FOMC句子）的数据集上训练，分别针对增长、就业和通胀进行独立标注，并记录了标签来源（1,405行人工标注；9,095行由大语言模型零样本标注）。

    arXiv:2612.18072v1 Announce Type: cross  Abstract: Sentiment models applied to FOMC minutes return one polarity per sentence, yet the same sentence can carry opposite signals for growth, employment, and inflation. Because FOMC language about real activity dominates, single-output models align mainly with growth and say little about the inflation side of the dual mandate. The measurement problem is therefore target specification, not model accuracy alone. We aim to make the policy target of each sentiment score explicit and measurable. To that end, we reformulate the task as aspect-conditioned classification: a single fine-tuned FinBERT model receives an aspect name and a sentence as a text pair and returns the sentiment of that sentence with respect to that aspect. The model is trained on a workbook of 10,500 sentence rows (9,581 unique FOMC sentences) labeled separately for growth, employment, and inflation, with label provenance (1,405 rows human-labeled; 9,095 rows LLM zero-shot) fu
    
[^54]: RefCompiler：为工具增强型LLM智能体编译基于不透明数据引用的声明式规范

    RefCompiler: Compiling Declarative Specifications over Opaque Data References for Tool-Augmented LLM Agents

    [https://arxiv.org/abs/2612.18054](https://arxiv.org/abs/2612.18054)

    提出RefCompiler编译框架，让LLM智能体通过不透明数据句柄和声明式规范实现精确、免沙箱的数据制品合成，且提示复杂度不随数据行数增长。

    

    工具增强型大型语言模型（LLM）智能体日益频繁地查询结构化表格数据库，以生成交互式可视化和分析报告。然而，实现忠实于数据绑定的制品合成仍然十分困难，因为现有流水线要么通过token流复制原始表格，要么在特权容器中执行不受约束的代码。我们提出了RefCompiler，一个以引用为中介的编译框架，能够在不透明数据句柄上实现精确的、无需沙箱的制品合成，且提示复杂度与行数无关（保持恒定）。具体而言，工具输出保留在会话范围的存储中，隐藏在不可猜测的句柄之后，仅暴露紧凑的列模式摘要，而模型则使用一种全称列式语言编写声明式规范和推导。进程内编译器通过保护隐私的源映射诊断来解决编写错误，并将验证通过的规范单向降低至目标渲染器。

    arXiv:2612.18054v1 Announce Type: new  Abstract: Tool-augmented large language model (LLM) agents increasingly query structured tabular databases to generate interactive visualizations and analytical reports. However, achieving faithful data-bound artifact synthesis remains difficult because existing pipelines either copy raw tables through the token stream or execute unconstrained code in privileged containers. We propose RefCompiler, a reference-mediated compilation framework that enables exact, sandbox-free artifact synthesis over opaque data handles at constant prompt complexity in row count. Specifically, tool outputs remain in a session-scoped store behind unguessable handles exposing only compact column-schema digests, while the model authors declarative specifications and derivations in a total columnar language. An in-process compiler resolves authoring errors via privacy-preserving source-mapped diagnostics and lowers verified specifications one-way into target renderers with
    
[^55]: 预算分布强化学习

    Budget-Distribution Reinforcement Learning (BDRL)

    [https://arxiv.org/abs/2612.18022](https://arxiv.org/abs/2612.18022)

    BDRL 提出在测试时采样预算分布下优化期望成功率的新型强化学习方法，通过按成功概率重新加权提示使学习信号向难题倾斜，并将期望奖励强化学习、pass@k 优化和 MaxRL 等目标统一为其特例。

    

    从可验证奖励进行强化学习（RLVR）通常优化单次尝试成功率（pass@1）或类似似然的目标，然而实际部署的系统往往针对每个提示抽取多个样本，且样本数量因请求而异。我们提出了预算分布强化学习，它在给定的测试时采样预算分布下训练以最大化期望成功率。由此得到的策略梯度根据每个提示的成功概率对其重新加权：预算越大，学习信号越向难题偏移。BDRL 将期望奖励强化学习、固定预算的 pass@k 优化以及 MaxRL 的截断最大似然目标作为特例统一纳入，并为现有 RLVR 流水线提供了近似的即插即用实现。我们在数学推理任务（SmolLM2-360M、Qwen3-1.7B、Qwen3-4B，共九组模型-基准对）和代码生成任务（Qwen3.5-9B 在 LiveCodeBench 上）上将 BDRL 与 GRPO 和 MaxRL 进行了比较。

    arXiv:2612.18022v1 Announce Type: cross  Abstract: Reinforcement learning from verifiable rewards (RLVR) typically optimizes single-attempt success (pass@1) or likelihood-inspired objectives, yet deployed systems often draw several samples per prompt, and the number varies across requests. We introduce Budget-Distribution Reinforcement Learning (BDRL), which trains for expected success under a specified distribution over test-time sampling budgets. The resulting policy gradient reweights each prompt by its success probability: larger budgets shift learning signal toward hard prompts. BDRL recovers expected-reward RL, fixed-budget pass@k optimization, and the truncated maximum-likelihood objective of MaxRL as special cases, and admits an approximate plug-in implementation for existing RLVR pipelines. We compare BDRL with GRPO and MaxRL on mathematical reasoning (SmolLM2-360M, Qwen3-1.7B, Qwen3-4B; nine model-benchmark pairs) and code generation (Qwen3.5-9B on LiveCodeBench). GRPO improv
    
[^56]: 前沿语言模型的自我意识

    Self-Awareness in Frontier Language Models

    [https://arxiv.org/abs/2612.18003](https://arxiv.org/abs/2612.18003)

    本文提出了“自我意识指数”——一个无需参考答案、可扩展地衡量语言模型能否预测自身行为的评估框架，并通过对18个前沿模型的大规模评估，论证自我意识应成为与稳健性、泛化性并列的模型评估顶层维度。

    

    能够预测自身行为的模型可以帮助用户决定何时依赖它，也能帮助研究者监控其行为。以往的工作大多在少量单个任务上、使用固定数据集来研究模型的自我预测，这限制了所得结论的普遍性以及测量框架本身的通用性。我们认为，这种形式的自我意识应当成为模型评估的一个顶层维度，与稳健性、泛化能力等指标并列。为此，我们提出了自我意识指数，这是一个可扩展的框架，用于衡量模型对自身行为的预测与实际观察到的行为之间的一致性。该框架不需要参考答案，并且可以无缝推广到新的行为、任务和模型。我们使用覆盖六个通用任务领域的12个数据集，在五个行为类别上评估了18个前沿模型，测量其准确性、辨别力与特权性。评估揭示了三个核心模式。首先，模型通常会预测……（摘要在此处被截断）

    arXiv:2612.18003v1 Announce Type: cross  Abstract: A model that can predict its own behavior can help users decide when to rely on it and help researchers monitor its behavior. Prior work has studied self-prediction on a limited amount of individual tasks using fixed datasets, limiting the generality of any finding derived and of measurement framework itself. We argue that this form of self-awareness should be a top-level dimension of model evaluation, parallel to, for example, robustness and generalization. We introduce the Self-Awareness Index, a scalable framework that measures the alignment between a model's predictions and observed behavior. It requires no reference answers and can be seamlessly generalized to new behaviors, tasks, and models. We evaluate 18 frontier models on five behavioral categories using 12 datasets spanning six general task domains, measuring accuracy, discrimination, and privilege. Our evaluation reveals three core patterns. First, models often predict the 
    
[^57]: Logits不会说谎：简单监督快速校准推理模型

    Logits Don't Lie: Simple Supervision Rapidly Calibrates Reasoning Models

    [https://arxiv.org/abs/2612.18000](https://arxiv.org/abs/2612.18000)

    该论文提出测谎仪监督微调（LD-SFT），直接将下一token概率作为可微分的置信度信号对推理模型进行快速校准，在多个基准上比基于自然语言不确定性推理的RLCR方法取得更低的Brier分数。

    

    尽管大语言模型（LLM）的推理能力取得了巨大进步，但即使是高度精确的模型也可能给出自信却错误的答案，这使其在重大决策场景中变得不可靠。当前最先进的推理模型置信度校准方法，例如带校准奖励的强化学习（RLCR），通过训练LLM用自然语言对其自身的不确定性进行推理，并输出一个数值置信度分数。基于“用自然语言进行概率推理是一个代价高昂的学习目标”这一假设，我们转而将下一token概率作为置信度估计的直接、可微分的信号。我们提出了测谎仪监督微调，它利用分级答案从下一token概率中学习置信度读出。在使用Qwen3.5-2B模型，在BoolQ、LogiQA 2.0和HotpotQA-Modified基准上与RLCR进行对比评估时，LD-SFT始终获得更低的留出集Brier分数以及更优的…

    arXiv:2612.18000v1 Announce Type: new  Abstract: Despite great advances in the reasoning capabilities of large language models (LLMs), even highly accurate models can give confidently wrong answers, making them unreliable for consequential decision-making. State-of-the-art approaches to confidence calibration in reasoning models, such as reinforcement learning with calibration rewards (RLCR), train the LLM to reason about its own uncertainty in natural language and output a numerical confidence score. Hypothesizing that probabilistic reasoning in natural language is a costly learning target, we instead turn to next-token probabilities as a direct, differentiable signal for confidence estimation. We introduce lie-detector supervised fine-tuning (LD-SFT), which learns a confidence readout from next-token probabilities using graded answers. When evaluated against RLCR on BoolQ, LogiQA 2.0, and HotpotQA-Modified using Qwen3.5-2B, LD-SFT consistently yields lower held-out Brier scores and c
    
[^58]: 多智能体电子病历工作流中的策略放置与证据访问

    Policy Placement and Evidence Access in Multi-Agent EHR Workflows

    [https://arxiv.org/abs/2612.17996](https://arxiv.org/abs/2612.17996)

    研究发现多智能体电子病历系统中没有任何智能体会主动检索先前的用药医嘱，而只要让写入者或验证者访问患者的用药历史，就能以极低成本完全防止重复医嘱并确保有效医嘱的下达。

    

    多智能体电子健康记录（EHR）系统通常将病历阅读、下达医嘱和审核工作分配给不同的智能体，因此执行写入策略的智能体可能缺乏所需的证据。我们使用MedAgentBench，在60个重复用药任务、60个重复HbA1c任务和150个基准写入任务上，评估了采用Claude Haiku 5.5的多智能体流水线。我们改变了哪些智能体接收策略，以及传递给写入者和验证者的信息内容。在所有165次下达了重复用药医嘱的被追踪运行中，没有任何智能体检索到先前的医嘱。当写入者或验证者任何一方接收到患者的用药医嘱历史时，Haiku流水线阻止了所有重复医嘱并成功下达了所有有效医嘱。模型API成本为每任务0.0013至0.0021美元。而缺少医嘱列表的验证者会触发额外的搜索，这些搜索往往无法在行动限制内完成，导致每次运行约30个有效医嘱中有12个未能下达，并推高了模型API成本。

    arXiv:2612.17996v1 Announce Type: new  Abstract: Multi-agent electronic health record (EHR) systems often split chart reading, ordering, and review among agents, so the agent applying a write policy may lack the evidence needed. Using MedAgentBench, we evaluate a multi-agent pipeline with Claude Haiku 5.5 on 60 duplicate-medication tasks, 60 duplicate-HbA1c tasks, and 150 benchmark write tasks. We vary which agents receive the policy and what information is passed to the writer and verifier. In all 165 traced runs that placed a duplicate medication order, no agent retrieved the prior order. When either the writer or the verifier received the patient's medication order history, the Haiku pipeline stopped all duplicates and placed all valid orders. Model API cost was $0.0013-0.0021 per task. A verifier without the order list triggered additional searches that often failed to complete within the action limit, leaving about 12 out of 30 valid orders unplaced per run and raising model API c
    
[^59]: 当更新在推理中途到来时学习修订

    Learning to Revise When Updates Arrive Mid-Reasoning

    [https://arxiv.org/abs/2612.17973](https://arxiv.org/abs/2612.17973)

    该论文提出了一种自动化数据合成流程结合分别奖励“修订”与“保留”的强化学习训练方法，显著提升了模型在推理中途收到用户更新请求时修订失效推理并保留有效内容的能力。

    

    用户常常在模型正在生成推理轨迹以解决问题的过程中更新请求的细节。这种更新可能会使模型已经完成的部分推理失效，要求模型在保留仍然正确内容的同时反映出所发生的变化。最近的研究表明，这种中断和请求更新会显著降低模型性能，即使模型在预先获得更新后的请求时是能够解决该问题的。我们通过新的评估协议扩展了先前工作的分析，并提出了一种通过训练来提升这种能力的方法。我们的训练采用自动化流程来合成训练数据，在这些数据中模型需要修订其推理中因信息更新而失效的部分，同时保留推理中仍然有用的内容。随后，我们设计了强化学习奖励，对这种修订和保留行为分别给予奖励。我们的训练带来了显著且通用的提升。

    arXiv:2612.17973v1 Announce Type: new  Abstract: Users often update the details of a request while a model is in the middle of producing a reasoning trace to solve it. An update can invalidate parts of the reasoning the model has already done, requiring it to reflect what has changed while preserving what remains correct. Recent work shows that such interruptions and request updates substantially degrade model performance, even though the model can solve the updated request if it is given upfront. We extend the prior work's evaluation with new protocols for in-depth analysis and present a method to improve this ability through training. Our training uses an automated pipeline to synthesize training data, where a model needs to revise the parts of its reasoning invalidated by information updates while preserving the useful content of the reasoning. We then design reinforcement learning rewards to separately credit such revision and preservation. Our training brings significant and gener
    
[^60]: 消除决策模型中的位置偏差

    Removing Position Bias in Decision Models

    [https://arxiv.org/abs/2612.17970](https://arxiv.org/abs/2612.17970)

    针对决策模型中存在的位置偏差问题（选项顺序变化会导致10%–41%的答案改变），该论文提出Rev模型，通过将请求组织为一个前缀树并让GDN层沿每个选项路径从全新状态运行，在混合架构模型上实现单次前向传播即可消除位置偏差。

    

    决策模型在单次前向传播中即可返回每个选项的概率，这使其成为低成本的评判器和分类器。在typed-decisions基准测试集的600道多选题上，对选项进行循环移位会改变5个已部署模型中4个模型约10%到41%的答案。因此，在某一种排序下测得的准确率在另一种排序下未必成立，而通过对各种排序取平均来消除这种依赖性，每个问题需要数十次前向传播。在仅含注意力机制的transformer上，在共享前缀的各自掩码分支中对每个选项进行评分，可在一次前向传播中消除这种依赖。然而，在混合架构模型Qwen3.5中，每4个块中有3个是Gated DeltaNet（GDN）层，其循环状态不受注意力掩码的影响。我们提出了Rev，即从Qwen3.5微调而来的决策模型。Rev将请求的选项和问题置于同一个前缀树中，但让GDN层沿每个选项的路径从全新状态开始运行。（原文摘要在此处截断）

    arXiv:2612.17970v1 Announce Type: new  Abstract: Decision models return a probability for each option in one forward pass, which makes them cheap judges and classifiers. On the 600 multiple-choice questions in the test split of the typed-decisions benchmark, cyclic shifts of the options changed about 10% to 41% of the answers of 4 of 5 deployed models. An accuracy measured at one ordering therefore need not hold at another, and removing the dependence by averaging over orderings takes dozens of passes per question. On attention-only transformers, scoring each option in its own masked branch of a shared prefix removes this dependence in one pass. In the hybrid model Qwen3.5, however, 3 of every 4 blocks are Gated DeltaNet (GDN) layers, whose recurrent state the attention mask does not reach. We introduce Rev, decision models fine-tuned from Qwen3.5. Rev places the options and questions of a request in one prefix trie but runs the GDN layers along each option's path from a fresh state, s
    
[^61]: 区分潜层规划中的公开路径与私密路径

    Distinguishing Public and Private Routes in Latent Planning

    [https://arxiv.org/abs/2612.17960](https://arxiv.org/abs/2612.17960)

    该论文提出六格干预实验与四阶段因果有效性阶梯，用以区分语言模型潜层规划中经由生成中间 token 起作用的“公开路径”和在 token 固定后仍持续存在的“私密影响”，并发现在职业补全任务中规划节点的效应主要由生成的冠词所中介。

    

    对语言模型内部状态的干预可以通过改变一个中间 token（模型随后会读取该 token）来改变后续输出。因此，“未来 token 效应”并不能证明在中间 token 被固定之后，影响仍会在模型内部持续存在。我们引入了一个六格干预实验和四阶段因果有效性阶梯，以区分这种公开路径与在 token 控制下依然存续的私密影响。在职业补全任务中，Qwen3 4B-14B 里仅依据名词相关标准（不要求冠词效应）选出的规划节点，主要通过生成的冠词发挥作用：在以 a/an 为条件的策略下，冠词策略的改变再现了其对计划名词首 token 对数概率合并效应的 82-94%。Gemma 3 270M 中通过归因方法选出的特征集则提供了一个极端案例：冠词回放在 20/20 的保留提示上再现了干预所指向的首名词，而恢复基线冠词（原文此处截断）。

    arXiv:2612.17960v1 Announce Type: cross  Abstract: Interventions on a language model's internal state can change later output by changing an intermediate token that the model then reads. A future-token effect therefore does not establish that influence persists internally after the intermediate token is fixed. We introduce a six-cell intervention assay and a four-stage causal-validity ladder to distinguish this public route from private influence that survives token control. In occupation completion, planning nodes selected using noun-related criteria without requiring an article effect in Qwen3 4B-14B act predominantly through the generated article: under a policy conditioned on a/an, article-policy changes reproduce 82-94% of their pooled effect on the planned noun's first-token log probability. An attribution-selected feature set in Gemma 3 270M provides an extreme case: article replay reproduces the intervention's top noun on 20/20 held-out prompts, and restoring the baseline artic
    
[^62]: FragBART：基于SAFE的片段掩码去噪分子生成方法

    FragBART: fragment-masked denoising for molecular generation with SAFE

    [https://arxiv.org/abs/2612.17958](https://arxiv.org/abs/2612.17958)

    FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。

    

    用于分子生成的化学语言模型在很大程度上依赖于原子级别的字符串表示，而具备片段感知能力的模型则相对有限。在此，我们提出了FragBART，据我们所知，这是首个在序列片段嵌入字符串上进行预训练的编码器-解码器分子生成器，其以整个化学片段作为去噪目标的掩码单元。通过对涵盖25种损坏设置的75个模型的实验，我们表明无条件生成的效果关键取决于训练期间是否让模型接触到完全掩码的编码器输入：若缺乏这种暴露，原始的Fréchet ChemNet距离（FCD）会恶化15至84倍。在共享的评估协议下，与在相同数据上训练的SAFE仅解码器模型相比，FragBART再现的训练分子数量减少了61%，并多产生了21%的真正新颖分子，而经过多重比较校正后，原始FCD未检测到显著差异。（摘要在此处被截断）

    arXiv:2612.17958v1 Announce Type: cross  Abstract: Chemical language models for molecular generation have largely relied on atom-level string representations, while fragment-aware models remain comparatively limited. Here we introduce FragBART, to our knowledge the first encoder-decoder molecular generator pretrained on Sequential Attachment-based Fragment Embedding (SAFE) strings using whole chemical fragments as the masking unit of a denoising objective. Across 75 models spanning 25 corruption settings, we show that unconditional generation depends critically on exposing the model to fully masked encoder inputs during training: without this exposure, raw Frechet ChemNet Distance (FCD) is 15- to 84-fold worse. Under a shared evaluation protocol, FragBART reproduces 61% fewer training molecules and yields 21% more genuinely novel molecules than a SAFE decoder-only model trained on identical data, with no detectable difference in raw FCD after correction for multiple comparisons. Howeve
    
[^63]: 语义Lenia的时序动力学：从大语言模型的自回归衰老到经认证的正熵不变子系统

    Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems

    [https://arxiv.org/abs/2612.17946](https://arxiv.org/abs/2612.17946)

    该论文提出受Lenia细胞自动机启发的“语义Lenia”闭环单峰反馈调控机制，系统刻画了大语言模型长文本生成中的“自回归衰老”现象，并通过区间算术证明其3角色自主场子系统含有拓扑熵不低于ln 2的混沌马蹄不变结构。

    

    在大语言模型（LLM）长时程文本生成过程中，随着键值（KV）上下文的持续增长，解码动力学常常退化为重复生成。受Lenia（一种细胞自动机）启发，语义Lenia通过结合目标吸引与上限排斥的闭环单峰反馈来调控logits。我们分三个阶段研究其动力学。第一，在Llama-3.1-8B（FP16）与Llama-3.1-70B（4-bit NF4）上进行的最多800词元的单提示运行中，70B模型的归一化末端注意力熵出现下降，且两个模型均表现出间歇性的Fisher敏感性跌落（即“自回归衰老”）。排斥上限将长窗口4-gram重复延迟了3.0倍至5.5倍，并在6次seed-42对比实验中的3次降低了共同时域的中位统计惯性；而过度的排斥会引发交替行为，且后期重复依然存在。第二，在与KV缓存增长解耦的3角色自主场上，区间算术证明了一个混沌马蹄（拓扑熵≥ln 2），而移除排斥……（原文摘要在此处截断）

    arXiv:2612.17946v1 Announce Type: new  Abstract: During long-horizon LLM text generation with growing key-value (KV) contexts, decoding dynamics often degrade into repetition. Inspired by Lenia, Semantic Lenia steers logits via closed-loop unimodal feedback combining target attraction with an upper repulsive ceiling. We study its dynamics in three stages. First, in single-prompt runs up to 800 tokens on Llama-3.1-8B (FP16) and Llama-3.1-70B (4-bit NF4), normalized terminal attention entropy declined in 70B while both models showed intermittent Fisher sensitivity drops (autoregressive senescence). Repulsive ceilings delayed long-window 4-gram repetition by 3.0x-5.5x and lowered common-horizon median statistical inertia in 3/6 seed-42 comparisons, whereas excess repulsion caused alternation and late repeats persisted. Second, on a 3-role autonomous field decoupled from KV-cache growth, interval arithmetic certifies a chaotic horseshoe (topological entropy >= ln 2), whereas removing repul
    
[^64]: MinCPSD：基于最小对比在线策略自蒸馏将黑盒模型蒸馏进思考模型

    MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.17933](https://arxiv.org/abs/2612.17933)

    MinCPSD将黑盒教师转变为轨迹级诊断者，通过让学生教师阅读学生失败的推理链、定位推理出错点并给出简短且不泄露答案的指导，再以经安慰剂笔记校准的冻结学生副本作为自教师进行最小对比在线策略自蒸馏，从而把黑盒推理模型蒸馏进会思考的学生模型中。

    

    最强的推理模型以黑盒形式提供服务，既不暴露词元概率，也不暴露其思维链，因此对它们进行蒸馏通常意味着在学生模型自己并未生成的文本上进行微调。对于一个已经逐步思考的学生模型，离策略模仿会破坏其推理过程，而在线策略自蒸馏（OPSD）则以一个距离学生自身失败尝试较远的完整解答为条件。我们提出MinCPSD，它将黑盒教师转变为轨迹层面的诊断者。教师通过阅读学生失败的推理链，定位推理脱轨之处（对于计算错误，定位最早出错的步骤；对于方法错误，定位最早陷入死胡同方法的关键决策），并撰写几句不泄露答案的指导。一个以该指导为条件的学生模型冻结副本——通过与同一问题的安慰剂笔记进行校准以剥离由提示引起的偏移——作为……（摘要原文在此处截断）

    arXiv:2612.17933v1 Announce Type: cross  Abstract: The strongest reasoning models are served as black boxes that expose neither token probabilities nor their chains of thought, so distilling them usually means fine-tuning a student on text it did not generate. For a student that already thinks step by step, off-policy imitation disrupts its reasoning process, whereas on-policy self-distillation (OPSD) conditions on a full solution that lies far from the student's own failed attempt. We propose MinCPSD, which turns the black-box teacher into a trajectory-level diagnostician. Reading a failed student chain, the teacher locates where reasoning derails (the earliest wrong step for a calculation error, or the earliest commitment to a dead-end approach for an approach error) and writes a few sentences of non-spoiling guidance. A frozen copy of the student conditioned on this guidance, calibrated against a same-problem placebo note to strip prompt-induced shifts, serves as the self-teacher on
    
[^65]: ECS：面向语言模型训练后纠错的错误聚类引导方法

    ECS: Error-Clustered Steering for Post-Training Correction of Language Models

    [https://arxiv.org/abs/2612.17915](https://arxiv.org/abs/2612.17915)

    ECS是一种低成本的训练后纠错框架，通过对残余错误进行聚类并针对不同错误簇施加引导，无需重训模型或新增可训练参数即可在PEFT适配后进一步提升语言模型性能，尤其适用于残余错误呈异构结构的场景。

    

    参数高效微调（PEFT）能以低成本将语言模型适配到下游任务，但经过PEFT适配的模型仍可能保留系统性的残余错误。现有的激活引导方法通常依赖单一的全局方向，这可能掩盖异构的错误模式，并限制对复杂任务的纠错能力。我们提出了ECS（Error-Clustered Steering，错误聚类引导），一个面向PEFT适配语言模型的低成本训练后纠错框架。ECS无需重新训练基础模型或引入额外的可训练参数，即可在PEFT之后进一步提升任务性能。在分类和生成任务上的实验表明，ECS能够在适配之后带来额外增益，尤其是当残余错误呈现异构结构时效果更为显著。

    arXiv:2612.17915v1 Announce Type: cross  Abstract: Parameter-efficient fine-tuning (PEFT) adapts language models to downstream tasks at low cost, yet PEFT-adapted models can still retain systematic residual errors. Existing activation-steering methods often rely on a single global direction, which can obscure heterogeneous error patterns and limit correction on complex tasks. We propose ECS (Error-Clustered Steering), a low-cost post-training correction framework for PEFT-adapted language models. ECS further improves task performance after PEFT without retraining the base model or introducing additional trainable parameters. Experiments across classification and generation tasks indicate that ECS can provide additional gains after adaptation, particularly when residual errors exhibit heterogeneous structure.
    
[^66]: 流形再结晶：大语言模型中的相变、几何屏障与能力存续

    Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models

    [https://arxiv.org/abs/2612.17909](https://arxiv.org/abs/2612.17909)

    该研究发现大语言模型在监督微调中会经历“流形再结晶”相变——深层表示在临界点突然旋转41°至61°进入新压缩子空间，能力存续由子空间重叠度决定：旋转小于58°保留数学推理但损害安全性，超过60°则推理能力发生不可逆崩溃。

    

    大语言模型在预训练阶段获得了广泛的推理、知识和安全能力，并通常通过监督微调进行适配。然而，在目标损失平滑下降的表象之下，干净的离策略微调往往会触发安全或数学推理能力的突然且不可逆的下降，即使继续训练50,000个样本后该退化依然持续存在。我们在参数量从0.5B到8B的Qwen2.5、Phi-3.5和Llama-3.1模型上、在恒定学习率条件下证明，微调会经历一种“流形再结晶”过程：深层表示最初保持亚稳态，随后在 $N^* \propto \eta^{-0.5}$ 处局部内在维度达到临界波动峰值，并突然旋转41°至61°进入一个新压缩的子空间。原有能力的存续可由子空间重叠度 $\cos^2\theta$ 来刻画：低于58°的旋转在保持GSM8K数学推理准确率的同时侵蚀安全能力，而超过60°的旋转则导致推理能力崩溃，且低秩LoRA微调……

    arXiv:2612.17909v1 Announce Type: cross  Abstract: Large language models acquire broad reasoning, knowledge, and safety capabilities during pre-training and are routinely adapted via supervised fine-tuning. However, beneath smoothly decreasing target loss, clean off-policy fine-tuning often triggers abrupt, irreversible drops in safety or math reasoning that persist even after 50,000 samples. Across Qwen2.5, Phi-3.5, and Llama-3.1 from 0.5B to 8B parameters under constant learning rates, we show that fine-tuning undergoes Manifold Recrystallization. Late-layer representations remain metastable initially, hit a critical fluctuation peak in local intrinsic dimension at $N^* \propto \eta^{-0.5}$, and abruptly rotate by $41^\circ$ to $61^\circ$ into a newly compressed subspace. Prior capability survival tracks subspace overlap $\cos^2\theta$: rotations below $58^\circ$ preserve GSM8K accuracy while eroding safety, whereas rotations beyond $60^\circ$ collapse reasoning, and low-rank LoRA su
    
[^67]: 当局部进展产生误导：工具调用语言模型中的可达性判断与过早完成

    When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models

    [https://arxiv.org/abs/2612.17897](https://arxiv.org/abs/2612.17897)

    该研究提出一个受控评估框架，发现工具调用型大语言模型会被多步工具链中的局部成功进展误导而过早宣称任务完成，并可通过操纵残差流中的“完成方向”来增强或抑制这种过早完成行为。

    

    在现实世界任务中，大型语言模型（LLM）通常会调用外部工具来在更广泛的工作流中执行操作，或检索超出其参数化知识的信息，从而在不频繁更新参数的情况下扩展自身能力。在这一情境下，一个核心问题是：当任务无法通过现有工具完成时，模型能否利用交互历史和上下文做出可达性判断。为了研究这一问题，我们开发了一个受控评估框架，用于在所需操作缺失或可用动作无法实现用户目标时评估模型的早期可达性判断能力。我们进一步仅从完整的工具链中估计残差流中的“完成方向”，并在模型选择下一步动作的位置对其进行增强或抑制。我们的实验表明，多步工具链中的局部进展会导致模型在目标尚未达成时就宣称任务完成，而一次成功的动作……（摘要原文在此处被截断）

    arXiv:2612.17897v1 Announce Type: new  Abstract: On real-world tasks, large language models (LLMs) often invoke external tools to perform operations within a broader workflow or to retrieve information beyond their parametric knowledge, extending their capabilities without frequent parameter updates. A central question in this setting is whether models can use interaction histories and context to make reachability judgments when a task cannot be completed with the available tools. To investigate this, we develop a controlled framework for evaluating early reachability judgments when required operations are missing or available actions do not fulfill the user's goal. We further estimate a completion direction in the residual stream from complete tool chains alone, and strengthen or suppress it where the model chooses its next action. Our experiments show that local progress in multi-step tool chains leads models to claim completion before the goal is reached, and a successful action wit
    
[^68]: 从数据源发现到最终答案的中文数据库问答基准测试

    Benchmarking Chinese Database Question Answering from Source Discovery to Final Answers

    [https://arxiv.org/abs/2612.17886](https://arxiv.org/abs/2612.17886)

    提出了中文数据库问答基准 CDBFlow，首次覆盖从数据库与表的发现选择到最终答案生成的完整工作流，并提供源表、分析步骤、可执行 SQL 等细粒度标注，而现有系统最佳得分仅 55.21/100，仍有很大提升空间。

    

    数据库问答使用户能够以自然语言分析结构化数据。一个系统必须找到相关数据、执行分析，并报告证据所支持的结果。我们提出了中文数据库问答工作流基准 CDBFlow。给定一个中文问题，系统需要从完整的数据目录中选择数据库和表。CDBFlow 将约 789 万行公开数据组织为 14 个 SQLite 数据库中的 152 张表，包含 40,000 个训练样本和 1,000 个针对留出参考表的测试问题。这些问题涵盖单表、库内多表以及跨数据库分析，还包括无法回答的请求。真值标注标明了源数据表和分析步骤，包括可执行的参考 SQL、中间查询结果以及中文参考答案。在九个系统的评测中，最高的平均最终答案得分为 100 分中的 55.21 分。

    arXiv:2612.17886v1 Announce Type: new  Abstract: Database question answering lets users analyze structured data in natural language. A system must find the relevant data, perform the analysis, and report what the evidence supports. We introduce the Chinese Database Question Answering Workflow (CDBFlow) benchmark. Given a Chinese question, systems select databases and tables from the full catalog. CDBFlow organizes about 7.89 million rows of public data into 152 tables in 14 SQLite databases. It contains 40,000 training examples and 1,000 test questions on held-out reference tables. The questions cover single-table, within-database multi-table, and cross-database analyses, as well as unanswerable requests. The ground-truth annotations identify the source tables and analysis steps. They include executable reference SQL, intermediate query results, and a Chinese reference answer. Across nine systems, the highest mean final-answer score is 55.21 out of 100. CDBFlow's step-level annotations
    
[^69]: HARVEST：利用已验证经验的类比救援实现语言智能体自训练

    HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents

    [https://arxiv.org/abs/2612.17878](https://arxiv.org/abs/2612.17878)

    HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。

    

    自训练通过在语言智能体自身的轨迹上进行微调来提升其能力。智能体无法解决的问题无法为自训练提供已验证的轨迹。现有方法通过从智能体失败轨迹中提取的额外引导来获得这些问题的已验证轨迹。然而，从失败轨迹中提取引导面临两个挑战：轨迹在哪里失败，以及如何纠正它。我们提出了HARVEST，这是一个自训练框架，通过类比智能体在其他问题上的已验证轨迹中的相似情况，来引导智能体解决每个失败的问题。在每次迭代中，智能体首先在没有引导的情况下尝试未解决的训练问题。对于仍然失败的问题，HARVEST执行类比救援：在每一步，它根据问题与之前（内容截断）的相似性，从其他问题的已验证轨迹中检索动作来引导智能体。

    arXiv:2612.17878v1 Announce Type: cross  Abstract: Self-training improves a language agent by fine-tuning it on its own trajectories. Questions that the agent fails to solve provide no verified trajectories for self-training. Existing methods obtain verified trajectories for these questions through additional guidance derived from the agent's failed trajectories. However, deriving guidance from failed trajectories faces two challenges: where a trajectory fails and how to correct it. We introduce HARVEST, a self-training framework that guides the agent on each failed question by analogy to similar situations in its verified trajectories on other questions. In each iteration, the agent first attempts the unsolved training questions without guidance. For the questions that it still fails, HARVEST performs analogical rescue: at every step, it guides the agent with actions retrieved from its verified trajectories on other questions, according to the similarity of the question, the previous 
    
[^70]: 填槽机器？类型频率与分布偏斜性制约英语NPN构式中抽象槽位的学习

    Slot-Filling Machines? Type frequency and distributional skewness condition learning of abstract slots in English NPN constructions

    [https://arxiv.org/abs/2612.17869](https://arxiv.org/abs/2612.17869)

    本研究通过构建沿类型频率、分布偏斜性和相关构式间接证据三个维度变化的反事实预训练语料库，揭示了语言模型学习英语NPN构式抽象槽位能产性的制约条件。

    

    槽位填充构式是指由固定框架包围一个或多个可变槽位的构式，这类构式在世界各语言中广泛存在。例如，在英语的名词-介词-名词（NPN）构式中，一个名词的两个副本通过介词连接，如"day to day"（日复一日）或"shoulder to shoulder"（肩并肩）。学习者是如何概括出哪些词汇可以填充槽位的？我们假设所学模式的能产性将对三个关键属性敏感：槽位中出现的独特词汇数量（类型频率）；这些词汇的分布是否呈齐普夫分布（偏斜性）；以及来自相关构式的关于能产性的间接证据。我们以英语NPN构式作为测试平台，构建了沿上述各维度变化的反事实预训练语料库，并测试在这些反事实语料库上训练的语言模型是否学到了能产性的模式。结果为这些因素的影响提供了证据。

    arXiv:2612.17869v1 Announce Type: new  Abstract: Slot-filling constructions, in which a fixed frame surrounds a variable slot or slots, are commonly found across the world's languages. For example, in English Noun-Preposition-Noun (NPN) constructions, two copies of a noun are connected by a preposition, e.g., day to day or shoulder to shoulder. How do learners generalize about what lexical items can fill the slot? We hypothesize that the productivity of the pattern that is learned will be sensitive to three key properties: the number of unique words that occur in the slot (type frequency); whether the distribution of these words is Zipfian (skew); and whether there is indirect evidence of productivity from related constructions. Using English NPNs as a testbed, we create counterfactual pretraining corpora that vary along each of these dimensions, and test whether language models trained on these counterfactual corpora learn a productive pattern. Results provide evidence for effects of 
    
[^71]: 基于框架的嵌入空间的语义结构

    The Semantic Structure of Frame-Based Embedding Spaces

    [https://arxiv.org/abs/2612.17773](https://arxiv.org/abs/2612.17773)

    本研究提出仅基于词-框架共现构建词汇表示的新方法，其与相似性判断高度一致并在基准测试中超越SGNS，同时揭示了全局框架凝聚与局部功能相似性两个层次的语义组织结构。

    

    分布式语义模型通常通过与其他词汇项的共现来表示词汇意义。在本研究中，我们探索了基于语义框架的分布式上下文的另一种定义，仅从词-框架共现中构建词汇表示。我们使用基于计数和预测型两种表示方法，研究了由此产生的语义空间的语言和几何特性。在WordSim-353上的评估显示，这些表示与相似性判断的一致性强于相关性判断，且基于计数的表示在所有评估基准上都优于SGNS。进一步的分析揭示了两个层次的全局组织：共享主导框架的词汇项表现出显著的凝聚性，而层次聚类则揭示了更广泛的概念分组。相比之下，单个框架组内的局部组织似乎反映了更细粒度的功能相似性。

    arXiv:2612.17773v1 Announce Type: new  Abstract: Distributional semantic models typically represent lexical meaning through co-occurrence with other lexical items. In this study, we explore an alternative definition of distributional context based on semantic frames, constructing lexical representations solely from word-frame co-occurrences. Using both count-based and predictive representations, we investigate the linguistic and geometric properties of the resulting semantic spaces. Evaluation on WordSim-353 reveals stronger alignment with similarity than relatedness judgements, with count-based representations outperforming SGNS across all evaluated benchmarks. Further analyses reveal two levels of global organisation: lexical items sharing dominant frames exhibit significant co- hesion, while hierarchical clustering reveals broader conceptual groupings. Local organisation within individual frame groups, in contrast, appears to reflect finer-grained functional similarities. These find
    
[^72]: 大语言模型中的文化对齐：跨语言与亚文化的时间变化及版本效应

    Cultural Alignment in Large Language Models: Temporal Shifts and Version Effects Across Languages and Subcultures

    [https://arxiv.org/abs/2612.17771](https://arxiv.org/abs/2612.17771)

    本研究首次将GPT模型家族基于世界价值观调查的文化对齐视为动态属性，通过五种语言、十个地区亚文化以及跨时间点和多版本（GPT-3.5、GPT-4、GPT-5）的系统测量，揭示了文化对齐存在显著的时间不稳定性与语言依赖的版本效应。

    

    大语言模型（LLM）在全球范围内部署，并与来自不同文化背景的用户交互。先前的研究采用世界价值观调查（WVS）等基于问卷的框架来衡量文化对齐，表明LLM的回答能够反映文化价值模式并因文化而异。然而，这种对齐是否在不同测量时间点与GPT模型版本之间表现出时间变化和版本效应，尤其是在不同语言和地区亚文化层面，目前尚不清楚。因此，本研究将基于WVS的GPT模型家族文化对齐视为一种动态属性，使用覆盖五种语言和十个地区亚文化的WVS数据。研究者在两个时间点（2024年1月和2025年9月）评估GPT-4，并将其与GPT-3.5-turbo和GPT-5进行比较，以LLM回答与人类参考回答之间的归一化距离来衡量对齐程度。结果显示存在显著的时间不稳定性和依赖语言的变……（摘要原文在此处被截断）

    arXiv:2612.17771v1 Announce Type: cross  Abstract: Large language models (LLMs) are deployed worldwide and interact with users from diverse cultural contexts. Prior work has measured cultural alignment using survey-based frameworks such as the World Values Survey (WVS), showing that LLM responses can reflect cultural value patterns and vary across cultures [1]-[4]. However, less is known about whether such alignment exhibits temporal shifts and version effects across measurement points and GPT models, especially across languages and regional subcultures. We therefore examine WVS-based cultural alignment in the GPT model family as a dynamic property, using the WVS across five languages and ten regional subcultures. We evaluate GPT-4 at two time points (01/2024 and 09/2025) and compare it to GPT-3.5-turbo and GPT-5, measuring alignment as the normalized distance between LLM responses and human reference responses. Results reveal substantial temporal instability and language-dependent ver
    
[^73]: 众多账号，一个恶意目标：捕获跨无关联账号的拆分式LLM攻击

    Many Accounts, One Malicious Goal: Catching Split-Up LLM Attacks Across Unlinked Accounts

    [https://arxiv.org/abs/2612.17753](https://arxiv.org/abs/2612.17753)

    该论文提出一种无需标注、无需账号关联的检测器，通过按语义为请求打标签并统计多个账号在六小时内共享稀有标签对的情况，在真实流量中成功事后捕获了87%的跨账号拆分式LLM有害攻击任务。

    

    攻击者将有害任务拆分成看似无害的片段，从不同账号分别发送，因此每个请求单独看都没问题，而逐个拦截又意味着拒绝大量无害的请求。我们在事后捕获这类重复操作：我们的检测器按语义（主题组×稀有词）为每个请求打标签，并统计六小时内有多少个不同账号共享同一对稀有标签，全程无需标注数据、无需描述危害内容、也无需进行账号关联。我们在190,876条真实聊天机器人请求（WildChat）中植入了62个有害拆分任务和59个无害拆分任务；当某天五个最高优先级警报之一的请求中至少一半属于某个任务时，该任务即被视为被捕获。在每个片段发送三次的情况下，87%的有害任务在正常流量下被捕获，81%在四天叠加至34倍流量的情况下被捕获，而逐请求防护即使放宽到五次也仅有19-39%的捕获率，且在两个预留的流量周期上结果保持一致。无害的协同任务同样能被捕获（97%）：检测器能够发现协同……（摘要原文在此截断）

    arXiv:2612.17753v1 Announce Type: cross  Abstract: Attackers split a harmful task into harmless-looking pieces sent from different accounts, so every request looks fine and blocking them one at a time means refusing many harmless requests. We catch repeated operations after the fact: our detector tags each request by meaning (topic group x rare word) and counts how many different accounts share a rare tag pair within six hours, with no labels, no description of the harm and no account linking. We planted 62 harmful and 59 harmless split-up tasks in 190,876 real chatbot requests (WildChat); a task counts as caught when at least half the requests in one of the day's five top alerts belong to it. With each piece sent three times, 87% of harmful tasks are caught at normal traffic and 81% on four days stacked to 34x traffic, against 19-39% for a per-request guard even at five, and two held-out traffic periods match. Harmless coordinated tasks are caught too (97%): the detector finds coordin
    
[^74]: SwingState：对AI预测者如何搜索、修订和坚持决策进行基准测试

    SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions

    [https://arxiv.org/abs/2612.17741](https://arxiv.org/abs/2612.17741)

    提出了SwingState基准，让七个语言模型在五周内预测2026年美国中期选举506场竞选结果并支持人类追踪干预其决策，发现AI预测智能体的表现逊于Polymarket市场价格，且常缺乏有效构建和执行搜索计划的能力。

    

    我们提出了SwingState，一个针对AI预测智能体的能力与安全基准。首先，它以预测市场价格所反映的集体判断为参照来评估预测准确性。其次，它通过追踪和干预智能体的预测决策，实现了人类的监督与控制。七个语言模型在截至选举日的五周时间内预测2026年美国中期选举506场竞选的结果。SwingState存档了每个智能体的目标、搜索查询、预测市场报价以及随后的预测。然后我们重放选定的决策点，以了解反事实信息如何影响智能体的行为。在五周内，Polymarket的价格比所有智能体都取得了更低的平均Brier损失（越低越好），即使智能体已经看到其价格。此外，我们发现智能体经常无法构建具体的搜索计划并加以执行，并且不能总是很好地校准它们的预测。

    arXiv:2612.17741v1 Announce Type: new  Abstract: We introduce SwingState, a capability and safety benchmark for AI forecasting agents. First, it evaluates forecast accuracy against the collective judgment reflected in prediction market prices. Second, it enables human oversight and control by tracing and intervening in agents' forecasting decisions. Seven language models predict 506 races' outcomes in the 2026 U.S. midterm elections over the course of five weeks up to Election Day. SwingState archives each agent's objective, search query, prediction market quotes, and subsequent forecasts. We then replay selected decision points to understand how counterfactual information influences agentic behavior. Polymarket's prices achieve a lower average Brier loss (lower is better) than every agent across the five weeks, even after agents see its prices. Moreover, we learn that agents frequently fail to construct concrete search plans and execute on them--and cannot always calibrate their forec
    
[^75]: 减少无损推测解码中的验证与起草成本

    Reducing Verification and Drafting Costs in Lossless Speculative Decoding

    [https://arxiv.org/abs/2612.17739](https://arxiv.org/abs/2612.17739)

    BudgetSpec 通过预算感知稀疏起草、CUDA Graph 感知的成本估算和位置校准，降低了无损推测解码中验证与起草的开销，将成本预测误差降低 49%，并使端到端吞吐量最高提升 7.90%。

    

    在 SGLang 的 DSpark 实现中，用于选择验证预算的成本模型忽略了 CUDA Graph 边界，而起草器即使只有部分位置被验证时仍会计算完整的数据块。我们提出了 BudgetSpec，一个基于 DSpark 的系统，结合了预算感知的稀疏起草、CUDA Graph 感知的成本估算以及位置校准。稀疏起草利用提议采样前可获得的验证预算来选择草稿前缀，并仅对选定位置执行打包词表投影和草稿词元采样，同时保持目标分布不变。我们的成本模型将留出集上解码时预测的平均绝对百分比误差（MAPE）相比 SGLang 的加性模型降低了 49%。在单张 A100 GPU 上以并发 64 服务 Qwen3-8B 时，BudgetSpec 相比原始置信度基线将端到端吞吐量提升了 6.07%，相比我们复现的 DSpark 顺序温度缩放（STS）提升了 7.90%。

    arXiv:2612.17739v1 Announce Type: cross  Abstract: In SGLang's DSpark implementation, the cost model used to select verification budgets misses CUDA Graph boundaries, while the drafter still computes full blocks even when only some positions are verified. We introduce BudgetSpec, a DSpark-based system combining budget-aware sparse drafting, CUDA Graph-aware cost estimation, and position calibration. Sparse drafting uses the verification budget available before proposal sampling to select draft prefixes and performs packed vocabulary projection and draft-token sampling only for selected positions, preserving the target distribution. Our cost model reduces held-out decode-time prediction mean absolute percentage error (MAPE) by 49% relative to SGLang's additive model. In Qwen3-8B serving on a single A100 GPU at concurrency 64, BudgetSpec improves end-to-end throughput by 6.07% over the raw-confidence baseline and 7.90% over our reproduction of DSpark's Sequential Temperature Scaling (STS
    
[^76]: 通过间接行为比较对偏好学习进行投毒攻击

    Poisoning Preference Learning through Indirect Behavioral Comparisons

    [https://arxiv.org/abs/2612.17720](https://arxiv.org/abs/2612.17720)

    该论文提出了一种新型投毒攻击方法：攻击者无需直接篡改涉及不安全内容的偏好比较，只需利用RLHF奖励模型类似博达计数的排名机制，提交针对无关选项的比较数据，即可间接翻转模型对不安全行为的偏好。

    

    用于语言模型后训练的偏好数据越来越多地来自众包数据集。一个希望未来模型减少拒绝回答的恶意攻击者，可以提交一些用户偏好不安全答案而非拒绝回答的比较数据，但这种攻击很容易被检测和过滤。我们证明，攻击者并不一定需要直接污染这些比较数据。基于近期将后训练与社会选择理论相联系的研究工作，我们将偏好数据视为一场行为锦标赛，其中各种行为在不同提示中反复出现，并与所有其他行为展开竞争。在这一视角下，人类反馈强化学习（RLHF）的奖励模型类似于博达计数法对行为进行排名，依据是它们与所有其他行为相比的平均获胜次数，因此添加针对无关替代选项的比较可以翻转两种行为之间的偏好关系。而人类反馈纳什学习（NLHF）则选择在每一次直接比较中都获胜的行为。

    arXiv:2612.17720v1 Announce Type: cross  Abstract: Preference data for post-training language models increasingly come from crowdsourced datasets. A malicious actor who wants future models to refuse less could contribute comparisons in which users prefer unsafe answers over refusals, but such an attack is easy to detect and filter. We show that the attacker does not necessarily need to poison these comparisons. Building on recent work that connects post-training with social choice theory, we view preference data as a behavioral tournament, in which behaviors recur across prompts and compete against all other behaviors. In this view, the reward model of reinforcement learning from human feedback (RLHF) ranks behaviors like the Borda count, by their average wins against all others, so adding comparisons against irrelevant alternatives can flip the preference between two behaviors. Nash learning from human feedback (NLHF) instead selects the behavior that wins every direct comparison. In 
    
[^77]: 有深度却无组合性：为什么预训练循环语言模型无法完成潜在的两跳推理

    Depth Without Composition: Why Pretrained Looped Language Models Fail Latent Two-Hop Reasoning

    [https://arxiv.org/abs/2612.17704](https://arxiv.org/abs/2612.17704)

    本文通过对两个公开预训练循环语言模型在 52,827 条真实事实查询上的系统实验，证明尽管循环结构在机制上天然支持把中间隐藏状态送回早期层，增加循环迭代仅提升单跳事实准确率，却无法弥合潜在两跳推理中的组合性鸿沟。

    

    密集语言模型经常同时存储两个相关的原子事实，却无法在单次前向传播中将它们组合起来，这一差异被称为“组合性鸿沟”。一个重要的机制性假设将这种失败归因于剩余深度不足：桥接实体在前向传播中被解析得太晚，导致下游层无法检索第二个事实——当把较晚层的隐藏状态回补到较早层时出现的部分修复现象即是这一假设的证据。预训练循环语言模型在 R 次迭代中重复应用共享的层堆栈，在结构上天然地将中间隐藏状态路由回较早的层。为了检验这种原生的深度循环能否弥合这一鸿沟，我们发现它并不能。在 52,827 条真实事实查询以及两个公开的预训练循环模型家族（Ouro-1.4B/2.6B 和 Huginn-3.5B）上的实验表明，增加循环次数可以提升单跳原子事实的准确率，但条件化的组合能力并未超越密集基线，反而明显下降（原文摘要在此处截断）。

    arXiv:2612.17704v1 Announce Type: cross  Abstract: Dense language models frequently store two related atomic facts yet fail to combine them within a single forward pass, a discrepancy termed the compositionality gap. A prominent mechanistic hypothesis attributes this failure to insufficient remaining depth: the bridge entity is resolved too late in the forward pass for downstream layers to retrieve the second fact, as evidenced by partial repairs when late hidden states are patched back into earlier layers. Pretrained looped language models repeatedly apply a shared layer stack across R iterations, structurally routing intermediate hidden states back into earlier layers. Testing whether native depth recurrence closes this gap, we find that it does not. Across 52,827 real-fact queries and both public pretrained looped families (Ouro-1.4B/2.6B and Huginn-3.5B), additional loops raise single-hop atomic accuracy while conditioned composability fails to surpass dense baselines and drops nea
    
[^78]: 从患者旅程到医学证据图谱——利用结构化记忆优化临床问答

    From Patient Journeys to Medical Evidence Graphs - Optimizing Clinical Question Answering with Structured Memory

    [https://arxiv.org/abs/2612.17673](https://arxiv.org/abs/2612.17673)

    该论文在双智能体临床问答系统 TRU-PULSE 中引入结构化记忆机制——通过“记录员”模式在热身问答中记录笔记、患者、队列和过往调查四类与临床笔记相链接的记忆，使系统在回答新问题时复用已有发现而非每次从零开始，从而显著优化临床问答效率。

    

    医学研究常常需要从非结构化的临床笔记中重建患者的诊疗历程。这些证据散布在众多笔记之中，并且需要在诊断、治疗和结局之间建立关联。先前的工作如 TRU-PULSE（arXiv:2611.36310）使用由两个智能体组成的系统来回答此类问题：搜索智能体查找候选患者，研究智能体阅读其笔记并撰写带引用的答案。然而，该系统面对每个问题都要从零开始。我们为该系统加入了结构化记忆。系统首先回答一组相关的热身问题，在此过程中，研究智能体以一种新的“记录员”模式运行，并记录其发现。它会写入四种类型的记忆：笔记、患者、队列和过往调查，每条记忆都与其来源的临床笔记相链接。当新问题到来时，系统会优先读取记忆，仅在原始笔记中搜索证据……（摘要在此处被截断）

    arXiv:2612.17673v1 Announce Type: cross  Abstract: Medical research often requires reconstructing a patient's journey from unstructured clinical notes. The evidence is scattered across many notes, and it must be connected across diagnoses, treatments, and outcomes. Previous work like TRU-PULSE (arXiv:2611.36310) answers such questions with an agentic system made of two agents. A Search agent finds candidate patients, and a Research agent reads their notes and writes an answer with citations. However, the system starts from scratch for every question. We add a structured memory to this system. The system first answers a set of related warm-up questions. During these, the Research agent runs in a new scribe mode and records what it found. It writes four kinds of memory: notes, patients, cohorts, and past investigations. Each memory is linked to the clinical notes it came from. When a new question arrives, the system reads memory first. It searches the original notes only for evidence tha
    
[^79]: 面向嵌入路由器与决策模型的无标签校正方法

    Label-Free Corrections for Embedding Routers and Decision Models

    [https://arxiv.org/abs/2612.17661](https://arxiv.org/abs/2612.17661)

    无标签校正方法（kNN平滑与T3A）可将嵌入路由器和决策模型的准确率提升6-8个百分点，增益随选项数量和路由器错误率增长，但平衡类校正（如Sinkhorn）在流量分布偏斜时会严重损害性能。

    

    嵌入路由器将每个查询发送到最接近的选项，而少数选项被选中的频率远超其应有的水平。无标签校正方法利用历史查询库对选项进行重新打分，在服务时无需任何标签。我们在一项预注册研究中进行了测试，涵盖四个意图数据集和八个编码器，并事后扩展至29个后续模型（包括LLM决策模型），在开发集上进行评估。在没有先验的情况下，kNN平滑为开放编码器带来了约6个百分点的提升，测试时模板调整（T3A）约8个百分点（两者均为探索性结果）。在数据集内部，正如预注册所预期的，增益随选项数量的增加而增长，并大致与原始路由器的错误率同步增长（事后分析）。平衡类校正方法（即均衡每个选项被选中的频率）在偏斜的流量分布上会适得其反：在一项受控研究中，一旦最繁忙的意图份额达到平均水平的16-27倍，Sinkhorn便损失了约19个百分点。

    arXiv:2612.17661v1 Announce Type: cross  Abstract: Embedding routers send each query to the closest option, and a few options win far more often than they should. Label-free corrections re-score the options from a bank of past queries and need no labels at serving time. We test them in a pre-registered study of four intent datasets and eight encoders, extended post hoc, on development splits, to 29 later models that include LLM decision models. Without a prior, kNN smoothing added about 6 points for open encoders, and test-time template adjustment (T3A) about 8 (both exploratory). Within a dataset, the gain grew with the number of options, as pre-registered, and roughly in step with the raw router's error (post hoc). Balancing corrections, which even out how often each option is picked, backfire on skewed traffic: in a controlled study, Sinkhorn lost about 19 points once the busiest intent drew 16-27 times the mean share. Given the traffic prior as its target, it kept gaining at every 
    
[^80]: 相关性不等于可采性：来源条件化何时有助于网络事实核查？

    Relevance Is Not Admissibility: When Does Source Conditioning Help Web Fact Verification?

    [https://arxiv.org/abs/2612.17649](https://arxiv.org/abs/2612.17649)

    提出溯源感知事实核查框架PA-FC，在固定检索证据的基础上，通过声明—证据关系、来源家族、来源信任先验和条目级溯源线索四个维度为每条证据附加紧凑的来源描述信息，在多个事实核查基准上持续超越仅使用证据的基线方法。

    

    网络检索按照相关性对证据进行排序，而事实核查必须判断检索到的证据是否足以对某一声明作出裁决。我们通过溯源感知事实核查这一固定证据框架来研究这一检索后差距：该框架保留检索到的证据集合与顺序，同时沿四个相互依赖的维度描述每一条目——声明—证据关系（F1）、来源家族与泄漏敏感性（F2）、由F2推导出的来源级信任先验（F3），以及将F2/F3与条目可见属性相结合的条目级溯源与证据角色线索（F4）。这些信号被序列化为每条证据一行紧凑文本，并与原始证据共同使用；移除该行即得到匹配的仅证据对照组。我们使用Qwen2.5-7B-Instruct和Llama-3.1-8B-Instruct在AVeriTeC、PubHealth、RAGuard和LIAR-RAW上评估PA-FC。在不同的证据设置下，PA-FC均优于相应的参考方法……（摘要原文在此处截断）

    arXiv:2612.17649v1 Announce Type: new  Abstract: Web retrieval ranks evidence by relevance, whereas fact verification must decide whether retrieved evidence is adequate for adjudicating a claim. We study this post-retrieval gap with Provenance-Aware Fact Checking (PA-FC), a fixed-evidence framework that preserves the retrieved set and order while describing each item along four dependent axes: claim--evidence relation (F1), source family and leakage sensitivity (F2), a source-level trust prior derived from F2 (F3), and item-level provenance and evidential-role cues combining F2/F3 with visible item properties (F4). These signals are serialized into one compact line per item and jointly consumed with the original evidence; removing this line yields the matched evidence-only control. We evaluate PA-FC on AVeriTeC, PubHealth, RAGuard, and LIAR-RAW using Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct. Across these different evidence settings, PA-FC improves over the corresponding reference 
    
[^81]: MMS-LID中的口音-语言混淆有多普遍？对AfriSpeech-200中非洲口音的广泛扫描

    How Widespread Is Accent-Language Confusion in MMS-LID? A Broad Sweep Across African Accents in AfriSpeech-200

    [https://arxiv.org/abs/2612.17648](https://arxiv.org/abs/2612.17648)

    该研究对MMS-LID模型在AfriSpeech-200的39种非洲英语口音上进行了大规模测试，发现口音-语言混淆现象普遍存在：模型对18种口音在超过半数片段中无法识别英语，且在被强制二选一时，对9种口音有超过四分之一的片段偏向选择说话者母语而非英语。

    

    语言识别（LID）模型经常将带口音的语音标注为说话者的母语，而不是实际所说的语言。我们测量了这种现象在facebook/mms-lid-4017模型上的普遍程度，测试对象为AfriSpeech-200中39种英语口音的所有片段（54,550个片段，2,004名说话者），每个比率先按口音内的说话者取平均，再按口音取平均。在4,017种语言中自由选择时，该模型对于39种口音中的18种，在超过一半的片段中未能识别出英语；然而在平均口音中，仅有4.1%的片段被标注为说话者的母语，且大多数错误被归入少数几个区域枢纽语言（尼日利亚皮钦语、绍纳语、斯瓦希里语）以及奥克语。当被迫在英语和说话者母语之间做选择时（即对其偏好的探测），模型在平均口音中为14.5%的片段选择了母语，在39种口音中有9种口音超过四分之一的片段选择了母语（皮钦语69%，约鲁巴语66%）。三个对照实验对这一结果进行了限定。

    arXiv:2612.17648v1 Announce Type: new  Abstract: Language identification (LID) models often label accented speech as the speaker's native language instead of the language spoken. We measure how common this is for facebook/mms-lid-4017 on every clip of 39 accents of English in AfriSpeech-200 (54,550 clips, 2,004 speakers), averaging each rate over an accent's speakers and then over accents. Choosing freely among its 4,017 languages, the model fails to recognize English in more than half the clips for 18 of 39 accents, yet labels English as the speaker's native language for only 4.1% of clips in the average accent, and most errors go to a few regional hub languages (Nigerian Pidgin, Shona, Swahili) and to Occitan. Forced to choose between English and the native language, a probe of its preference, the model picks the native language for 14.5% of clips in the average accent and for more than a quarter of clips in 9 of 39 accents (Pidgin 69%, Yoruba 66%). Three controls qualify this. The o
    
[^82]: Luxical 2.0：升级版词法-稠密嵌入模型

    Luxical 2.0: Upgraded Lexical-Dense Embeddings

    [https://arxiv.org/abs/2612.17639](https://arxiv.org/abs/2612.17639)

    Luxical 2.0 从软件、架构和训练三个维度升级了可在商用 CPU 上运行的轻量级词法-稠密文本嵌入模型，发布了支持多语言的开放权重模型 Luxical-Two，并将端到端 CPU 吞吐量提升超过 60%。

    

    arXiv:2612.17639v1 公告类型：新 摘要：Luxical 的发布引入了通用型词法-稠密文本嵌入模型，其轻量程度足以在普通商用 CPU 上运行。Luxical 证明了预训练嵌入的灵活性可以与词法词袋 n-gram 模型的速度相结合，并且蒸馏技术可以将大型 transformer 嵌入模型的语义先验迁移到基于截然不同的文本特征化方式运行的学生模型中。在 Luxical 2.0 中，我们从三个不同的维度——软件、架构和训练——对 Luxical 方法进行了升级，并发布了一个新的开放权重模型 Luxical-Two，该模型超越了 Luxical-One 仅限英语的适用范围。在软件方面，luxical 2.0 版本将整个技术栈迁移到单一的 PyTorch 运行时上，从而实现更简单的模型检查点和原生 GPU 支持，同时更快的子词分词使端到端 CPU 吞吐量提升了超过 60%。在架构方面，我们引入了频率感知的块稀疏 n-gram 嵌

    arXiv:2612.17639v1 Announce Type: new  Abstract: The release of Luxical introduced general-purpose lexical-dense text embedding models lightweight enough to run on commodity CPUs. Luxical showed that the flexibility of pretrained embeddings can be paired with the speed of lexical bag-of-ngrams models, and that distillation can transfer the semantic priors from large transformer embedding models to students operating on dramatically different featurizations of text. With Luxical 2.0 we upgrade the Luxical approach along three distinct axes -- software, architecture, and training -- and release a new open-weights model, Luxical-Two, generalized beyond the English-only domain of Luxical-One. On the software side, the luxical 2.0 release moves the stack onto a single PyTorch runtime for simpler checkpointing and native GPU support, while faster subword tokenization increases end-to-end CPU throughput by over 60%. On the architecture side, we introduce frequency-aware block-sparse n-gram em
    
[^83]: 基于RGB与关键点的深度学习方法在词级美国手语识别中的对比研究

    RGB vs. Landmark Based Deep Learning for Word Level ASL Recognition

    [https://arxiv.org/abs/2612.17634](https://arxiv.org/abs/2612.17634)

    该论文对比了基于原始RGB帧的CNN-LSTM与基于MediaPipe手部关键点轨迹的LSTM两种深度学习流程在词级美国手语识别任务上的性能表现。

    

    从视频中识别词级手语是实现实用手语转文本工具的前提，但由于手语具有动态性、因人而异性以及录制条件的高度变化性，这一任务仍然十分困难。我们研究了在MS-ASL数据集的短片段上进行词级美国手语（ASL）识别，采用了两种输入表示方式不同的深度学习流程：一种是基于外观的CNN-LSTM，它将预训练的ResNet-18帧编码器与循环时序模型相结合，处理原始RGB帧；另一种是基于关键点的MediaPipe-LSTM，它首先使用MediaPipe手部关键点检测器为每只手提取21个三维关键点，然后用LSTM对生成的126维轨迹进行建模。两种流程均在32帧均匀采样的固定长度序列上运行，并首先在五个类别上、随后在十个ASL类别上进行评估。在五类设置中，CNN-LSTM达到了85.71%的测试准确率，并且……（摘要在此处被截断）

    arXiv:2612.17634v1 Announce Type: cross  Abstract: Word-level sign language recognition from video is a prerequisite for practical sign-to-text tools, yet it remains difficult because signs are dynamic, signer-dependent, and recorded under highly variable conditions. We investigate word-level American Sign Language (ASL) recognition from short clips of the MS-ASL dataset using two deep-learning pipelines that differ in their input representation: an appearance-based CNN-LSTM that couples a pretrained ResNet-18 frame encoder with a recurrent temporal model over raw RGB frames, and a landmark-based MediaPipe-LSTM that first extracts 21 three-dimensional keypoints per hand with the MediaPipe Hand Landmarker and then models the resulting 126-dimensional trajectories with an LSTM. Both pipelines operate on fixed-length sequences of 32 uniformly sampled frames and are evaluated first on five and then on ten ASL classes. In the five-class setting, the CNN-LSTM reached 85.71% test accuracy and
    
[^84]: 学习如何提问：通过多轮交互弥合用户信息差距

    Learning How to Ask: Closing the User Information Gap through Multi-Turn Interactions

    [https://arxiv.org/abs/2612.17625](https://arxiv.org/abs/2612.17625)

    该论文提出了BluePen框架，通过多轮交互学习向新用户提出什么问题以获取任务相关信息，并学会何时停止提问，训练时利用特权用户信息生成批评并通过自蒸馏学习。

    

    个性化方法通常假设能够访问已知用户的用户画像或交互历史。我们研究了通过交互能多有效地从新用户那里提取与任务相关的信息。通常，此类交互的质量是通过最终任务结果来衡量的。然而，任务结果是衡量交互质量的不充分指标，原因有二：（a）它只提供对整体交互的宏观反馈，而不是对单个问题的反馈；（b）它无法表明进一步的提问是否会有帮助。我们提出了BluePen，这是一个用于学习该问什么问题以获取先前未知的任务相关信息，以及学习在进一步提问收益甚微时何时停止提问的框架。在训练期间，特权用户信息帮助模型批评其问题中缺失的信息或重复的内容。模型通过自蒸馏从这些批评中学习。在推理时，模型

    arXiv:2612.17625v1 Announce Type: new  Abstract: Personalization methods often assume access to profiles or interaction histories for known users. We investigate how effectively task-relevant information can be extracted from new users via interaction. Typically, the strength of such interactions is measured by the final task outcome. However, task outcome is an insufficient measure of interaction quality for two reasons: (a) it provides only macro feedback on the interaction as a whole, but not on individual questions, and (b) it does not indicate if further questioning would have helped. We introduce BluePen, a framework to learn what to ask to gain previously unknown task-relevant information, and to learn when to stop when further questioning offers little benefit. During training, privileged user information helps the model critique its questions for missing information or repetition. The model learns from these critiques through self-distillation. At inference time, the model int
    
[^85]: 物理第一考试：前沿智能体能否完成基础物理实验？

    Physics First Exam: Can Frontier Agents Complete Foundational Physics Experiments?

    [https://arxiv.org/abs/2612.17605](https://arxiv.org/abs/2612.17605)

    该论文提出了物理第一考试（PFE）基准，将五个学科的110个基础物理实验重构为具有视觉、物理和交互保真度的代码驱动交互式3D实验室，首次评估前沿智能体在真实世界约束下完成物理实验的能力。

    

    物理学通过两个互补的支柱向前发展：理论与实验。现有的评估大语言模型（LLM）智能体发现物理定律的工作主要集中在理论支柱上，即让智能体解决教科书问题或从预先收集的数据中推断控制方程。那些涉及实验的评估通常依赖于通过程序化接口访问的理想化模拟器，尚未检验前沿智能体能否在现实世界的约束条件下进行物理实验。为填补这一空白，我们提出了物理第一考试（PFE），这是一个包含来自五个学科的110个基础实验的基准，每个实验都被重构为一个由代码驱动的交互式3D实验室。PFE以视觉、物理和交互保真度重构每个实验室：实验室再现真实仪器的 appearance（外观），在控制定律下演化并带有真实的测量误差，并且只能通过……

    arXiv:2612.17605v1 Announce Type: cross  Abstract: Physics advances through two complementary pillars: theory and experiment. Existing efforts to evaluate large language model (LLM) agents for physical law discovery largely focus on the theoretical pillar, where agents solve textbook problems or infer governing equations from pre-collected data. Those that involve experiments typically rely on idealized simulators accessed through programmatic interfaces, leaving unexamined whether frontier agents can conduct a physics experiment under real-world constraints. To fill this gap, we introduce Physics First Exam (PFE), a benchmark of 110 foundational experiments from five disciplines, each reconstructed as an interactive 3D laboratory driven by code. PFE reconstructs each laboratory with visual, physical, and interaction fidelity: the laboratory reproduces the appearance of real apparatus, evolves under its governing laws with realistic measurement errors, and is operated solely through a 
    
[^86]: EfficientJev：基于二进制平衡排列的无数据类型化决策加速

    EfficientJev: Data-Free Typed Decision Acceleration with Binary Balanced Permutations

    [https://arxiv.org/abs/2612.17597](https://arxiv.org/abs/2612.17597)

    EfficientJev是一个无需数据、后训练或校准的类型化决策加速框架，仅用O(log K)个二进制平衡布局即可大幅消除选项顺序偏差，并结合跨布局KV复用和排列感知稀疏推理实现高效且准确的评分。

    

    类型化决策已成为大型语言模型智能体在动态变化环境中高效进行频繁决策的新方法。这种效率来源于基于预填充的快速选项评分，而非缓慢的生成过程，但这种评分在很大程度上受选项顺序偏差的影响。运行时排列通过对多个选项顺序（布局）的评分取平均来减少这种偏差误差。然而，其计算成本与布局数量成正比增长，对于K个选项最多可达K!，因此如何在保证准确性的同时实现高效仍是挑战。我们提出EfficientJev，一种新颖的无数据框架，无需后训练或校准即可加速类型化决策。EfficientJev引入了二进制平衡布局集合，仅需O(log K)个布局即可大幅减少顺序偏差。我们进一步通过跨布局KV复用来扩展该方法，从少量精确布局近似给定的布局集合，并提出排列感知稀疏推理……（摘要原文在此处截断）

    arXiv:2612.17597v1 Announce Type: new  Abstract: Typed decisions have emerged for large language model agents to make frequent decisions efficiently in dynamically changing contexts. This efficiency comes from fast prefill-based option scoring instead of slow generation, but the scoring is largely biased by the option order. Permutation at runtime reduces this bias error by averaging the scores over several option orders (Layouts). However, its computational cost grows in proportion to the number of Layouts, up to K! for K options, so making it efficient yet accurate remains a challenge. We introduce EfficientJev, a novel data-free framework that accelerates typed decisions without post-training or calibration. EfficientJev introduces the Binary Balanced Layout set that largely reduces the order bias with only O(log K) Layouts. We extend this approach with cross-Layout KV reuse, which approximates the given Layout set from a few exact Layouts, and propose permutation-aware sparse infer
    
[^87]: 论文中的Transformer与下一个词实验室：一个开放的语言模型素养实践资源

    Transformer-in-Paper and The Next Word Lab: An open hands-on resource for language-model literacy

    [https://arxiv.org/abs/2612.17593](https://arxiv.org/abs/2612.17593)

    该论文推出了一套面向无编程与高等数学基础人群的开源教育资源，通过手工算术练习、可视化工具以及对小型因果Transformer与经低秩适应的大模型（SmolLM2）的对比，帮助学习者理解语言模型的预测机制、训练过程与领域适应。

    

    语言模型交互界面很少揭示文本预测是如何计算的，以及训练与推理有何不同。我们开发了“论文中的Transformer”与“下一个词实验室”，这是一个开源教育资源，将手工算术与模型训练、领域适应以及预测与事实核查之间的区别联系起来。该资源包专为没有编程或高等数学基础的研究人员、教育工作者、管理者与学生设计，结合了可打印的工作表、基于网页的softmax计算器、可视化桥梁和一个容器化应用程序。学习者通过一篇包含93个独特词汇的短篇故事，计算一个受注意力启发的标量混合值、为候选的下一个词打分，并更新输出权重。随后，他们检查一个在合成故事上训练的110万参数因果Transformer，并将一个预训练的3.6亿参数SmolLM2模型与通过低秩适应进行适配的版本进行比较……（摘要在此处截断）

    arXiv:2612.17593v1 Announce Type: new  Abstract: Language-model interfaces reveal little about how text predictions are computed or how training differs from inference. We developed Transformer-in-Paper and The Next Word Lab, an open-source educational resource connecting manual arithmetic to model training, domain adaptation, and the distinction between prediction and factual verification. Designed for researchers, educators, administrators, and students without programming or advanced mathematics, the package combines printable worksheets, a web-based softmax calculator, a visual bridge, and a containerized application. Learners calculate a scalar attention-inspired mixture, score candidate next tokens, and update output weights using a short story with 93 unique vocabulary pieces. They then inspect a 1.1-million-parameter causal transformer trained on synthetic stories and compare a pretrained 360-million-parameter SmolLM2 model with a version adapted through low-rank adaptation to 
    
[^88]: SMSPsych：短信文本中心理技术与心理因素的自动化多标签映射

    SMSPsych: Automated Multi-Label Mapping of Psychological Techniques and Factors in SMS Texts

    [https://arxiv.org/abs/2612.17579](https://arxiv.org/abs/2612.17579)

    本文提出SMSPsych，一种利用三个前沿大语言模型生成候选标签并经人工审核的自动化方法，将短信钓鱼文本多标签映射为攻击者所使用的心理技术与目标用户心理因素，突破了传统二元分类缺乏认知视角且缺少标注数据的局限。

    

    短信钓鱼是一种日益增长的欺诈威胁，它更多地依赖利用用户的认知漏洞而非技术漏洞。然而，大多数现有防御方案将该问题视为二元分类任务（良性或恶意），仅基于消息的文本和技术特征进行判断，缺乏认知或心理学层面的背景信息。在本文中，我们将短信钓鱼分析定义为一个理解攻击者在消息中采用的心理技术、以利用特定用户认知或心理因素的问题。可靠的心理因素/心理技术映射面临的另一个主要挑战是缺乏真实标注数据集。为应对这些挑战，我们提出了SMSPsych，一种自动化方法，它以任意原始短信文本作为输入，并将其映射到相应的心理技术和心理因素标签。我们仅使用三个专有的前沿大语言模型（Claude、GPT和Grok）来提出候选标签，随后通过人工审核最终确定。

    arXiv:2612.17579v1 Announce Type: new  Abstract: Smishing (SMS phishing) is a growing fraudulent threat that relies more on exploiting users' cognitive vulnerabilities rather than technical vulnerabilities. However, most existing defenses tackle this problem as binary classifiers (benign or malicious) that act on message textual and technical features, which lack cognitive or psychological context. In this paper, we frame smishing analysis as a problem of understanding attackers' psychological techniques (PTs) employed within the message to exploit certain user cognitive or psychological factors (PFs). Another major challenge in reliable PF/PT mapping is the absence of ground-truth dataset. To address these challenges, we propose SMSPsych, an automated method that takes in any raw SMS text message as input and maps it to corresponding PT and PF labels. We use three proprietary frontier LLMs (Claude, GPT, and Grok) only to propose candidate labels that are finalized through human review
    
[^89]: 通过低比特索引、分组执行与精炼加速学习型稀疏注意力

    Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement

    [https://arxiv.org/abs/2612.17562](https://arxiv.org/abs/2612.17562)

    提出LIGER索引器，通过低比特打分结合查询/注意力头分组、逐查询精炼以及解码阶段的低比特分数分箱等技术，分别加速预填充与解码阶段的稀疏注意力索引，在128K上下文的DeepSeek-V3.2上实现6.74倍预填充选择器加速、98.34%检索召回率及最高1.67倍端到端加速，且下游任务质量基本不受影响。

    

    稀疏注意力将注意力计算限制在选定的token上，但其索引器仍可能需要对完整前缀进行昂贵的搜索。我们提出了LIGER，一个针对预填充和解码阶段各自不同瓶颈的索引器。在预填充阶段，结合查询与注意力头分组的低比特打分使得扩大候选池的开销变得可以承受，随后通过逐查询精炼使用原生索引器分数。在解码阶段，低比特分数分箱加速了选择过程，同时保留原生FP8打分。操作数复用、共享候选存储和核融合减少了内存流量。在128K上下文的DeepSeek-V3.2上，LIGER实现了6.74倍的预填充选择器加速，检索召回率达98.34%，端到端加速最高达1.67倍。在DeepSeek-V3.2和GLM-5.2上的评估表明下游任务质量总体得到保持，大多数指标下降不到一个百分点。

    arXiv:2612.17562v1 Announce Type: new  Abstract: Sparse attention limits attention computation to selected tokens, but its indexer can still require an expensive search over the full prefix. We present \textsc{LIGER}, an indexer that targets the distinct bottlenecks of prefill and decode. During prefill, low-bit scoring with query and head grouping makes expanded candidate pools affordable; per-query refinement then uses native indexer scores. During decode, low-bit score bins accelerate selection while retaining native FP8 scoring. Operand reuse, shared candidate storage, and kernel fusion reduce memory traffic. On DeepSeek-V3.2 at 128K context, \textsc{LIGER} achieves $6.74\times$ prefill-selector speedup with $98.34\%$ retrieval recall and up to $1.67\times$ end-to-end speedup. Evaluations on DeepSeek-V3.2 and GLM-5.2 show broadly preserved downstream quality, with most metrics dropping by under one percentage point.
    
[^90]: 解读法官席：利用大语言模型从法官的言语与声音预测上诉结果

    Reading the Bench: Forecasting Appellate Outcomes from Judges' Words and Voices with Large Language Models

    [https://arxiv.org/abs/2612.17521](https://arxiv.org/abs/2612.17521)

    该研究首次在大规模、多法院数据上利用大语言模型对上诉法院口头辩论中法官的言语立场与声音特征（音高、响度）进行自动化标注与测量，并发现法官敌意的不对称性是预测上诉判决结果的最主要信号。

    

    口头辩论是上诉法院法官在作出判决前唯一公开回应当事人的时刻。针对美国最高法院的研究表明，大法官的提问与音高蕴含着其投票倾向的信息，但这些证据仅来自单一法院、依赖人工构建的测量指标，且很少在预测模型未曾见过的案件上得到检验。本研究分析了七个联邦上诉法院的8,581件经过口头辩论的上诉案件（23,347个法官投票，2007-2026年）以及303件最高法院案件。每场辩论均被转录，每条发言都归属于合议庭中的特定法官，其音高和响度以该法官本人的声音为基准进行测量，其对待出庭律师的立场由一个大语言模型进行标注，并由来自另一供应商的第二个模型进行审核（一致率89%，κ=0.80）。三个结果尤为突出。首先，法官敌意的不对称性是最主要的信号：……（原文摘要在此处截断）

    arXiv:2612.17521v1 Announce Type: new  Abstract: Oral argument is the one public moment at which appellate judges react to the parties before they decide. Research on the U.S. Supreme Court has shown that justices' questions and vocal pitch carry information about their votes, but that evidence comes from a single court, relies on hand-built measures, and has rarely been tested on cases a prediction model could not have seen. We study 8,581 argued appeals in seven federal courts of appeals (23,347 judge votes, 2007-2026) and 303 Supreme Court cases. Every argument is transcribed, each remark is attributed to a judge on the panel, its pitch and loudness are measured against that judge's own voice, and its stance toward the arguing lawyer is labeled by a large language model and audited by a second model from a different provider (89% agreement, $\kappa=0.80$). Three results stand out. First, the asymmetry of judicial hostility is the dominant signal: one standard deviation more hostilit
    
[^91]: MetaEnv：在工具环境合成中扩展世界复杂性

    MetaEnv: Scaling World Complexity in Tool Environment Synthesis

    [https://arxiv.org/abs/2612.17495](https://arxiv.org/abs/2612.17495)

    MetaEnv通过元智能体推断API文档中隐含的状态与规则，并为每个服务设计定制的LLM子智能体流水线，成功合成了779个状态规模与现有最大环境相当、规则数量达3.6倍的高复杂性工具环境。

    

    训练基于大语言模型（LLM）的工具使用智能体需要可执行的环境。近期的工作扩展了合成环境和工具的数量，但忽视了世界复杂性，即每个环境中的状态和规则的数量。因此，这些环境远比它们所模仿的真实服务简单。为了弥补这一差距，我们提出了扩展世界复杂性的方法，这带来了两个挑战：首先，诸如API参考之类的源文档描述的是服务的接口而非其世界；其次，复杂的世界需要为每个服务量身定制的合成流水线。为了解决这些问题，我们提出了MetaEnv，其中一个元智能体（1）推断源文档中隐含的状态和规则，（2）设计并协调为每个服务量身定制的LLM子智能体流水线。借助MetaEnv，我们构建了779个环境，这些环境所维护的状态与之前最大的环境相当，并执行多达3.6倍的规则。

    arXiv:2612.17495v1 Announce Type: new  Abstract: Training tool-use agents built on large language models (LLMs) requires executable environments. Recent work scales the number of synthesized environments and tools but overlooks world complexity, the amount of state and rules in each environment. As a result, these environments are far simpler than the real services they imitate. To close this gap, we propose scaling world complexity, which raises two challenges. First, source documentation such as API references describes a service's interface rather than its world. Second, complex worlds call for a synthesis pipeline tailored to each service. To address them, we present MetaEnv, in which a meta-agent (1) infers the state and rules the source documentation leaves implicit and (2) designs and orchestrates a pipeline of LLM subagents tailored to each service. With MetaEnv, we build 779 environments that keep as much state as the largest prior environments and enforce 3.6 times more rules
    
[^92]: DAG-KBQA：基于有向无环图拓扑的知识库问答逻辑形式生成与检索

    DAG-KBQA: Generating and Retrieving Logical Forms for Knowledge Base Question Answering via Directed Acyclic Graph Topology

    [https://arxiv.org/abs/2612.17493](https://arxiv.org/abs/2612.17493)

    提出DAG-KBQA框架，利用逻辑形式固有的有向无环图拓扑结构来分解语义解析生成过程并实现局部化关系检索，从而提升复杂知识库问答的性能。

    

    知识库问答日益依赖大语言模型来生成可执行的逻辑形式（LF），然而现有的语义解析流程仍然主要将逻辑形式视为扁平的标记序列，并通过宽泛的全局搜索来检索关系。这种不匹配削弱了复杂逻辑形式的生成能力，并造成了庞大且充满噪声的检索空间。我们提出DAG-KBQA，这是一个拓扑感知框架，利用逻辑形式固有的有向无环图（DAG）结构来同时服务于生成和检索。DAG引导的逻辑形式生成在统一指令微调下将语义解析分解为源节点识别和逻辑形式结构构建两个步骤，减轻了在单个序列中生成嵌套逻辑的负担。随后，基于DAG的拓扑检索通过遍历生成的逻辑形式拓扑结构，并将每个检索步骤限制在局部1跳邻域内，以结构化方式替代全局组合搜索来落实关系……

    arXiv:2612.17493v1 Announce Type: new  Abstract: Knowledge Base Question Answering (KBQA) increasingly relies on Large Language Models (LLMs) to generate executable logical forms (LFs), yet existing semantic parsing pipelines still treat LFs largely as flat token sequences and retrieve relations through broad global searches. This mismatch weakens complex LF generation and creates large, noisy retrieval spaces. We propose DAG-KBQA, a topology-aware framework that exploits the intrinsic Directed Acyclic Graph (DAG) structure of LFs for both generation and retrieval. DAG-Guided LF Generation decomposes semantic parsing into source node identification and LF structure construction under unified instruction tuning, reducing the burden of generating nested logic in a single sequence. DAG-Based Topological Retrieval then grounds relations by traversing the generated LF topology and restricting each retrieval step to local 1-hop neighborhoods, replacing global combinatorial search with struct
    
[^93]: 什么是语言？一种研究语言几何的代数方法

    What Is Language? An Algebraic Approach to Its Geometry

    [https://arxiv.org/abs/2612.17492](https://arxiv.org/abs/2612.17492)

    本文提出用γ-空间这一新型代数结构形式化语言的几何，认为在离散序列上感知叠加抽象符号的能力是人类语言的根本，并通过图重写规则据此定义了一系列语言类。

    

    我们为一种语言形式化理论奠定了基础，该理论分为两个部分：可能语言的几何学，以及在该几何结构约束下通过优化原则实现具体语言的过程。本文发展了第一个方面，而第二个方面（即优化程序）大部分留待未来探讨。我们的起始假设是：在离散序列上感知叠加抽象符号的能力是人类语言的根本，这一能力不仅是根本性的，而且几乎已经足够。我们利用γ-空间来形式化这一能力，γ-空间通过允许叠加与连接操作推广了自由幺半群中的字符串。这些空间带有自然的偏序结构，并支持我们称为γ-变换的映射。借助能够在该偏序下比较γ-空间并应用γ-变换的图重写规则，我们定义了一系列语言类，并展示了相同的形式……（摘要原文在此处截断）

    arXiv:2612.17492v1 Announce Type: new  Abstract: We introduce the foundations for a formal theory of language organized in two parts: a geometry of possible languages and the principles of optimization, within the constraints of that geometry, through which particular languages are realized. This article develops the first aspect and leaves the second, namely optimization procedures, largely open. Our starting hypothesis is that the ability to perceive abstract symbols superposed on a discrete sequence is fundamental to human language; fundamental and nearly sufficient. We formalize this capacity using $\gamma$-spaces, which generalize strings in a free monoid by allowing superposition as well as concatenation. These spaces carry a natural partial order and support mappings we call $\gamma$-transformations. Using graph rewriting rules that can compare $\gamma$-spaces under this order and apply $\gamma$-transformations, we define a sequence of language classes and show how the same form
    
[^94]: SEISMOS：面向语义分块的统计信号检测框架

    SEISMOS: A Statistical Signal Detection Framework for Semantic Chunking

    [https://arxiv.org/abs/2612.17483](https://arxiv.org/abs/2612.17483)

    SEISMOS将语义分块建模为统计信号检测问题，基于“无语义转变”的零假设，利用方差归一化偏差而非文档均值或全局阈值来检测文档语义边界，并验证了三个跨语料库不变的统计性质。

    

    分块（chunking）是稠密检索和检索增强生成（RAG）中的一个隐性瓶颈：它决定了可以被索引、检索并作为证据使用的文本单元。然而，大多数系统仍然使用固定的标记窗口或全局阈值化的相似度骤降来分割文档，将分块视为一种工程启发式方法而非统计决策。我们提出了SEISMOS，一个面向语义分块的统计信号检测框架。SEISMOS将连续句子嵌入的余弦相似度建模为文档级信号，并从“不存在语义转变”的零假设出发推导边界决策。在四个开发用BEIR语料库上，我们确立了三个跨语料库不变的性质：文档结构的双峰特性、浅层局部极小值的快速存活衰减，以及正的一阶滞后自相关。这些性质表明，语义边界应当通过方差归一化的偏差来检测，而不是通过文档均值或全局阈值。

    arXiv:2612.17483v1 Announce Type: new  Abstract: Chunking is a hidden bottleneck in dense retrieval and retrieval-augmented generation (RAG): it determines the units that can be indexed, retrieved, and used as evidence. Yet most systems still segment documents with fixed token windows or globally thresholded similarity drops, treating chunking as an engineering heuristic rather than a statistical decision. We propose SEISMOS, a statistical signal detection framework for semantic chunking. SEISMOS models consecutive sentence-embedding cosine similarities as a document-level signal and derives boundary decisions from the null hypothesis of no semantic transition. Across four development BEIR corpora, we establish three corpus-invariant properties: bimodal document structure, rapid survival decay of shallow local minima, and positive lag-1 autocorrelation. These properties show that boundaries should be detected by variance-normalized deviations, not by document means or global thresholds
    
[^95]: 面向离线个人助手的 Whisper 在设备端适配东非口音英语

    On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant

    [https://arxiv.org/abs/2612.17480](https://arxiv.org/abs/2612.17480)

    该论文提出一种两阶段适配方案，先让轻量级 Whisper 模型适应东非口音英语、再在手机端为个人用户进行 LoRA 个性化适配，在大幅降低口音英语词错误率的同时，通过将更新减半避免了标准英语性能的遗忘。

    

    主要在西方英语上训练的语音识别器在处理东非口音英语时会产生大量错误，而离线手机助手无法通过更大的模型来解决这一问题。我们分两步对仅支持英语的 Whisper tiny、base 和 small 模型进行适配：先适配口音，再适配个人用户，其中第二步在手机上运行。在 AfriSpeech-200 的东非子集（涵盖八种口音、83 名未见过的测试说话人）上，我们报告了会改变结论的数据集问题：跨数据集分割重复的录音、参考文本中遗漏的朗读标点符号以及粘连的单词。在 whisper-small.en 上使用 LoRA 适配器将词错误率从 0.279 降至 0.169，优于对 whisper-medium 的全量微调，但会使 LibriSpeech 上的错误率从 0.036 升至 0.055；在合并前将更新幅度减半可消除这种遗忘现象，并将口音错误率进一步降至 0.153。对于用户而言，助手通过五分钟的朗读句子采集用户声音并训练个性化适配（摘要原文在此处被截断）。

    arXiv:2612.17480v1 Announce Type: cross  Abstract: Speech recognisers trained mostly on Western English make many errors on East African accented English, and offline phone assistants cannot fix this with larger models. We adapt English-only Whisper tiny, base and small models in two steps, first to the accent and then to the individual user, and run the second step on the phone. On the East African subset of AfriSpeech-200 (eight accents, 83 unseen test speakers) we report dataset issues that change conclusions: recordings duplicated across splits, read-aloud punctuation that the references omit, and glued words. A LoRA adapter on whisper-small.en lowers word error rate from 0.279 to 0.169, better than a full fine-tune of whisper-medium, but raises LibriSpeech error from 0.036 to 0.055; halving the update before merging removes the forgetting and lowers accented error to 0.153. For the user, the assistant enrols the voice from five minutes of read sentences and trains a personal adapt
    
[^96]: 用于解释临床视觉-语言模型的生物医学文本语料库数据集

    A Biomedical Text Corpora Dataset for Interpreting Clinical Vision-Language Models

    [https://arxiv.org/abs/2612.17478](https://arxiv.org/abs/2612.17478)

    本文构建了一个包含2,750个带有九类语义标签的生物医学成像短语数据集，该数据集整合了RadLex、ROCOv2、POCUS Atlas和MIMIC-CXR四个互补来源，旨在为临床视觉-语言模型的可解释性研究提供领域专用术语支撑。

    

    视觉-语言模型（VLM）在生物医学成像领域的应用日益广泛。然而，其不透明的内部表示阻碍了临床环境中的透明度和可解释性。近期的一些可解释AI技术（如TextSpan）通过简洁的描述性短语来解释VLM的组件，但现有语料库缺乏表示生物医学成像概念所需的领域专业术语的广度。为解决这一局限性，本研究从四个互补来源收集了生物医学成像短语：RadLex、Radiology Objects in Context Version 2（ROCOv2）、POCUS Atlas描述以及MIMIC-CXR报告。数据集构建过程包括去除精确重复和语义重复的短语、由三个大型语言模型进行类别相关性评估、重新分类以及人工质量控制。最终得到的数据集包含2,750个简洁短语，每个短语均标注有九个经过验证的语义类别标签之一。这一特定领域的……

    arXiv:2612.17478v1 Announce Type: new  Abstract: Vision-language models (VLMs) are increasingly applied in biomedical imaging. However, their opaque internal representations hinder transparency and interpretability in clinical contexts. Recent explainable AI techniques, such as TextSpan interpret VLM components using concise descriptive phrases, yet existing corpora lack the breadth of domain-specific terminology necessary to represent biomedical imaging concepts. To address this limitation, biomedical imaging phrases were compiled from four complementary sources: RadLex, Radiology Objects in Context Version 2 (ROCOv2), POCUS Atlas descriptions, and MIMIC-CXR reports. Dataset construction included removal of exact and semantic duplicates, category-relevance assessment by three large language models, recategorization, and manual quality control. The resulting dataset comprises 2,750 concise phrases, each annotated with one of nine validated semantic-category labels. This domain-specific
    
[^97]: 当高准确率产生误导时：AI文本检测中不平等的误报风险与偏差

    When High Accuracy Misleads: Unequal False-Positive Risk and Bias in AI-Text Detection

    [https://arxiv.org/abs/2612.17477](https://arxiv.org/abs/2612.17477)

    该研究提出PROBE评估协议，发现AI文本检测器尽管总体准确率看似很高，但对高水平学生写作的误报率从一年级的0.92%升至六年级的5.18%（相差5.6倍），且偏差源于对正式语域的敏感，揭示了对优秀学生的不平等误判风险。

    

    AI文本检测器在教育评估领域的研究日益增多。在其两类错误中，有一类会落在学生身上：即误报（false positive），也就是将真实的原创作品误判为AI生成的内容。检测器通常以总体准确率来评判，该指标只统计错误数量，却不管错误落在谁身上。我们通过PROBE（鲁棒性与偏差评估协议）来检验这一问题：从44,861份学生作业中每次留出15个主题中的一个，并仅对被留出的主题进行评分。每个判定结果都与独立评分者对同一作业给出的成绩相关联。结果显示，真实写作的误报率随年级逐步上升，从一年级的0.92%升至六年级的5.18%，相差5.6倍，获得最高评价的写作被错误标记的风险最大。在同一成绩区间内，被标记的作业比通过检测的作业含有更密集的正式语篇标记，这与检测器回应的是正式语域而非成绩本身相符，尽管我们的设计……

    arXiv:2612.17477v1 Announce Type: cross  Abstract: AI-text detectors are increasingly studied for educational assessment. Of their two errors, one falls on the student: a false positive, where authentic work is marked as AI-generated. Detectors are judged by overall accuracy, which counts the mistakes but not who they fall on. We examine this with PROBE (Protocol for Robustness and Bias Evaluation), holding out one of 15 topics at a time from 44{,}861 student assignments and scoring only the topic withheld. Every verdict is joined to the grade an independent rater gave the same work. False-positive rates on authentic writing then rise at every step, from 0.92\% at grade 1 to 5.18\% at grade 6, a 5.6-fold difference. The most highly graded writing carries the greatest risk of being wrongly flagged. Within grade bands, flagged work carries denser formal discourse markers than passed work, consistent with the detector responding to formal register rather than grade itself, though our desi
    
[^98]: SynthDocQA：面向基于文件的企业级大语言模型评估的无限真值基准

    SynthDocQA: Infinite Ground Truth for File-Grounded Enterprise LLM Evaluation

    [https://arxiv.org/abs/2612.17476](https://arxiv.org/abs/2612.17476)

    本文提出SynthDocQA——一个可复现的合成基准生成流水线，通过将文档分解为五个独立轴的中间表示以及从20万余页真实企业文档提炼的版式模板，即时生成企业风格的PDF问答基准，从根本上解决静态基准被记忆、泄露和过拟合的问题。

    

    用于衡量大语言模型理解企业文档能力的静态PDF问答基准存在“保质期”问题。一旦发布，它们就会被模型记住、泄露到训练数据中、变得过时，并在一个发布周期内出现过度拟合。我们的研究旨在不再发布又一个静态语料库，而是发布基准生成器本身。在本文中，我们介绍了SynthDocQA，这是一个可复现的流水线，能够即时生成合成的、企业风格的PDF基准。在我们的方法中，文档中间表示（IR）将每个文档分解为五个独立的轴，实现了对多样化且结构复杂内容的可控生成。为了逼近企业文档的真实外观，我们结合了从201,834个真实企业PDF文档页面中提炼出的版式模板。使用SynthDocQA，我们提供了一个参考基准数据集：涵盖41个企业领域的100份PDF文档、2,451页和9,798条问答记录。

    arXiv:2612.17476v1 Announce Type: cross  Abstract: Static PDF question-answering benchmarks that measure an LLM's capability to understand enterprise documents have a shelf life. Once released, they are memorized, leaked into training data, become stale, and over-fit within a release cycle. Our research aims to stop shipping one more static corpus and ship the benchmark generator instead. In this paper, we introduce SynthDocQA, a reproducible pipeline that generates synthetic, enterprise-style PDF benchmarks on-the-fly. In our approach, a document intermediate representation (IR) factorizes each document into five independent axes, enabling controllable generation of diverse and structurally complex content. To approximate enterprise appearance, we combine layout templates distilled from 201,834 real enterprise PDF document pages. Using SynthDocQA, we provide a reference benchmarking dataset: 100 PDF documents, 2,451 pages, and 9,798 QA records across 41 enterprise domains, produced wi
    
[^99]: 语言重塑人类与机器的经验学习

    Language Reshapes Experiential Learning in Humans and Machines

    [https://arxiv.org/abs/2612.17475](https://arxiv.org/abs/2612.17475)

    该研究提出指导性老虎机任务（IBT）与将语言视为信念概率性约束的分层贝叶斯强化学习模型，揭示了语言提示如何系统性地改善并重塑人类的经验式学习与决策轨迹。

    

    人类通过两种截然不同的途径获取知识：通过语言获得的显性指导，以及通过行动积累的隐性经验。这两种信息来源如何协调一致以指导决策，目前尚不清楚。为了研究二者的整合，我们提出了指导性老虎机任务（Instructed Bandit Tasks, IBT），即八个序贯决策问题，参与者在获取奖励的同时会收到以自然语言形式传达的部分任务环境信息的提示。在两项大型行为实验（N=337和N=300）中，语言提示提高了任务表现，并系统地重塑了选择轨迹。我们提出用分层贝叶斯强化学习智能体来建模这些效应，该模型将语言视为对信念的概率性约束，并将其与Centaur（一个在人类行为数据上微调的语言模型）进行比较。两个模型都能预测哪些提示可以改善学习，而Centaur还能进一步重现语言何时会损害表现的情况。

    arXiv:2612.17475v1 Announce Type: cross  Abstract: Humans acquire knowledge through two profoundly different routes: explicit instruction through language, and implicit experience accumulated through action. How these sources reconcile to guide decisions is poorly understood. To study their integration, we introduce the Instructed Bandit Tasks (IBT), eight sequential decision-making problems in which participants earn rewards while given natural-language hints conveying partial information about the task environments. Across two large (N=337 and N=300) behavioral experiments, linguistic hints improved performance and systematically reshaped choice trajectories. We propose modeling these effects with a hierarchical Bayesian RL agent, which treats language as a probabilistic constraint over beliefs, and compare it against Centaur, a language model fine-tuned on human behavior. Both models predicted which hints improve learning, and Centaur additionally reproduced when language hurt perfo
    
[^100]: 面向MCP智能体的选择性工具上下文校准

    Selective Tool-Context Calibration for MCP Agents

    [https://arxiv.org/abs/2612.17474](https://arxiv.org/abs/2612.17474)

    该论文提出一种免训练的选择性工具上下文校准门控方法，研究发现对于小型LLM驱动的MCP智能体，检索器配置可通过金标准工具召回率有效校准，而基于生成的上下文组装参数校准在所有粒度上均无法通过统计验证。

    

    零干预的模型上下文协议部署会以原始描述暴露完整工具池，但小型开源权重LLM难以应对庞大且充满干扰的工具池，且全池提示成本高昂或不可行。我们研究针对冻结的小型LLM的选择性工具上下文校准：一种免训练、仅以准确性为目标的校准门控，只有当校准选择的优势在折外统计上得到支持时（查询级置信下界、嵌套留一法），才会替换某一维度的固定默认值。在扩展的MCPToolBench++（685个工具；工具池规模32-256；八个本地小模型LLM）上，结论呈现不对称性：检索器配置（稠密检索、词法检索、混合融合、本地LLM查询扩展）可通过金标准工具召回率进行选择而无需目标LLM生成，通过了校准门控；而基于生成的上下文组装校准（检索深度K、描述变体v）在所有粒度上均告失败，即使在统一重写描述的事后评估中也是如此。

    arXiv:2612.17474v1 Announce Type: cross  Abstract: Zero-intervention Model Context Protocol deployments expose the full tool pool with original descriptions, but small open-weight LLMs struggle with large distracting pools, and full-pool prompting is costly or infeasible. We study selective tool-context calibration for frozen small LLMs: a training-free, accuracy-only calibration gate replaces an axis's fixed default only when the calibrated choice's advantage is statistically supported out-of-fold (query-level lower confidence bound, nested leave-one-case-out). On extended MCPToolBench++ (685 tools; pools 32-256; eight local small LLMs), the verdict is asymmetric: the retriever configuration (dense, lexical, hybrid fusion, local-LLM query expansion), selectable by gold-tool recall without target-LLM generations, passes, while generation-based context-assembly calibration (retrieval depth K, description variant v) fails at every granularity, also post hoc under a uniformly re-authored 
    
[^101]: BIAS-LL：理解法律自然语言处理中的偏见

    BIAS-LL: Understanding Bias in Legal Natural Language Processing

    [https://arxiv.org/abs/2612.17473](https://arxiv.org/abs/2612.17473)

    该论文提出BIAS-LL五维分析框架，通过对2017至2026年间32项研究的系统综述，揭示了法律NLP偏见研究中依赖历史标签、度量标准不一、缓解效果差异显著等问题，证明仅凭任务性能无法确立偏见减少或法律公平性的提升。

    

    法律自然语言处理（NLP）中的偏见可能会扭曲事实评估，并在影响基本权利的决策中加剧不公平待遇。现有的NLP及法律应用相关综述尚未系统地考察研究目标、参考标准和法律环境如何共同塑造对偏见研究结果的解读。我们对2017年至2026年间的32项研究进行了范围综述，并提出了BIAS-LL框架——一个五维框架，通过NLP技术和法律生态系统中的偏见研究，将偏见刻画、实现方法、评估方式、所声明的应用影响以及法律语言数据联系起来。我们的综述发现：研究普遍依赖历史参考标签，偏见度量方式各异，且偏见缓解效果因属性和评估标准的不同而存在差异，这说明了为什么仅凭任务性能无法证明偏见已被减少或法律待遇已变得更加公平。这些发现为未来研究议程的制定提供了依据。

    arXiv:2612.17473v1 Announce Type: cross  Abstract: Bias in legal natural language processing (NLP) can distort factual assessments and reinforce unfair treatment in decisions affecting fundamental rights. Existing reviews of NLP and legal applications have not systematically examined how research objectives, reference standards, and legal settings jointly shape the interpretation of bias findings. We present a scoping review of 32 studies between 2017 and 2026, and introduce BIAS-LL, a five-dimensional framework that connects bias characterization, implementation methods, assessment, stated implications, and legal language data through research on bias in NLP technologies and legal ecosystem. Our review identifies reliance on historical reference labels, heterogeneous bias measures, and mitigation outcomes that vary across attributes and criteria, highlighting why task performance alone cannot establish bias reduction or fairer legal treatment. These findings motivate a research agenda
    
[^102]: 语言模型呼唤新的计算机科学

    Language Models Demand New Computer Science

    [https://arxiv.org/abs/2612.17472](https://arxiv.org/abs/2612.17472)

    本立场论文提出语言模型需要建立一套独立的理论框架——语言模型计算机科学（CSLM），并系统识别了传统计算与语言模型之间的七大根本差异。

    

    大语言模型（LMs）作为多功能问题求解系统的出现，标志着一场可与数字计算机问世相媲美的范式转变。传统计算机科学通过复杂性理论、算法和形式化方法为理解计算过程提供了理论基础，而本立场论文认为，语言模型需要其自身独特的理论框架，即“语言模型计算机科学”。我们识别出传统计算与语言模型之间的七个根本差异：1）提出-求解-验证三元结构，而非求解-验证二元结构；2）基于标记的计算，而非基于操作的计算；3）带有幻觉的概率性可靠性，而非确定性正确性；4）超越像素级处理的原生多模态理解；5）通用能力，而非针对特定问题的算法；6）本质上的两阶段训练-推理范式……（原文摘要在此处截断）

    arXiv:2612.17472v1 Announce Type: cross  Abstract: The emergence of large language models (LMs) as versatile problem-solving systems marks a paradigm shift comparable to the advent of digital computers. Traditional computer science provides theoretical foundations for understanding computational processes through complexity theory, algorithms, and formal methods, this position paper argues that language models require their own distinct theoretical framework, termed as Computer Science of Language Models (CSLM). We identify seven fundamental differences between traditional computing and language model: 1) the propose-solve-verify triad versus the solving-verifying dichotomy, 2) token-based rather than operation-based computation, 3) probabilistic reliability with hallucinations rather than deterministic correctness, 4) native multimodal understanding beyond pixel-level processing, 5) general-purpose capabilities versus problem-specific algorithms, 6) essential two-stage training-infere
    
[^103]: 语言模型中注入概念的推理与学习

    Reasoning and learning about injected concepts in language models

    [https://arxiv.org/abs/2612.17471](https://arxiv.org/abs/2612.17471)

    该论文通过报告注入幅度、判断注入所在层级、以及按检测到的特定注入概念条件化输出这三类任务，系统考察了上下文示例能否提升语言模型对“注入概念”（导向向量）的推理与学习能力。

    

    语言模型有时能够正确回答关于“注入概念”的问题，即被添加到其激活中的导向向量。然而，这种能力在不同模型和提示下依然脆弱，其泛化程度如何仍是未解之题。为探究这一问题，我们测试上下文示例是否能帮助模型：(i) 报告注入的属性，以及 (ii) 依据对特定注入概念的识别来调整其响应。首先，我们向模型询问注入的幅度大小。其次，我们要求模型对不同注入概念下注入被应用于早期、中期还是晚期层进行分类。第三，我们提示模型根据对特定概念的检测来门控其输出，例如，当且仅当检测到“愤怒”注入时，将某道算术题的答案乘以2。我们测试了来自三个模型系列、两种规模共五个开源权重模型。我们发现部分模型能够……（原文摘要在此处截断）

    arXiv:2612.17471v1 Announce Type: new  Abstract: Language models can, on occasion, correctly answer questions about "injected concepts", i.e., steering vectors added to their activations. This capability, however, remains fragile across models and prompts, leaving open how far it generalizes. To investigate this, we test whether in-context examples help models (i) report properties of the injections and (ii) condition their responses on the identification of specific injected concepts. First, we query models about the magnitude of the injection. Second, we ask them to classify whether an injection was applied at an early, middle, or late layer, across different injected concepts. Third, we prompt models to gate their output conditioned on the detection of a particular concept, e.g., multiply the answer to an arithmetic problem by 2 if, and only if, an "anger" injection is detected. We test five open-weight models, drawn from three families and two sizes. We find that some models achiev
    
[^104]: FitKV：为长上下文推理中每个输入适配KV缓存预算

    FitKV: Fitting the KV Cache Budget to Each Inputfor Long Context Inference

    [https://arxiv.org/abs/2612.17470](https://arxiv.org/abs/2612.17470)

    FitKV提出一种无需训练的方法，通过感知查询注意力一致性为每个输入动态分配KV缓存预算，在十二个设置中的十个上超越最佳固定预算基线，且性能与完整缓存差距不到0.6分。

    

    大语言模型（LLM）的键值（KV）缓存在长上下文推理中占据主要内存。现有的淘汰方法通过为每个输入保留相同数量的标记来缩减缓存，但每个输入实际所需的大小差异很大。我们探讨是否可以在无需训练的情况下为每个输入单独设置该预算，并提出FitKV：它通过读取最终提示中查询在注意力位置上的一致程度，在用户给定的最小值与完整提示长度之间设定缓存预算。在十个长上下文数据集上（从NarrativeQA和HotpotQA到TREC和PassageRetrieval），FitKV在十二个设置中的十个上优于最佳固定预算基线；在最小预算仅为128个标记的情况下，使用Qwen2.5模型进行问答时，其性能与完整缓存的差距保持在0.6分以内，而最佳基线则损失4到7分。FitKV所分配的预算揭示了原因：它保留了65%至87%的提示，而2048个标记的固定预算与其准确率的差距在0.5分以内。

    arXiv:2612.17470v1 Announce Type: cross  Abstract: The key value (KV) cache of a large language model (LLM) dominates memory in long context inference. Eviction methods shrink it by keeping the same number of tokens for every input, although how much an input needs varies widely. We ask whether this budget can be set per input without training, and propose FitKV, which reads how strongly the final prompt queries agree on where to attend and sets a budget between a user given minimum and the full prompt. On ten long context datasets, from NarrativeQA and HotpotQA to TREC and PassageRetrieval, FitKV improves on the best fixed budget baseline in ten of twelve settings, and with a minimum of 128 tokens it stays within 0.6 points of the full cache on question answering with Qwen2.5 models, where the best baseline loses 4 to 7 points. The budgets that FitKV assigned show why: it keeps 65 to 87% of the prompt, and a fixed budget of 2,048 tokens comes within 0.5 points of its accuracy, so the 
    
[^105]: 面向长程跨度间归因的文本增强掩码概率优化

    Text-Enhanced Mask Probability Optimization for Long-Horizon Span-to-Span Attribution

    [https://arxiv.org/abs/2612.17469](https://arxiv.org/abs/2612.17469)

    本文提出TEMPO，一种黑盒归因方法，通过在采样干预下优化源单元上的概率掩码并将其解码为覆盖不同删除预算的完整排序，解决长程跨度到跨度的归因问题。

    

    审计那些依据序列中远早位置文本作答的语言模型，需要将生成的片段追溯至其所依赖的早期文本，这些文本可能位于很长的提示中或回答本身内，远离被解释的片段。我们将此问题形式化为“长程跨度到跨度归因”：即在保持所有其他已记录文本不变的情况下，对选定源跨度进行干预对固定后续目标跨度所产生的影响。基于传播的方法从内部计算中对源进行评分，需要可微分或架构特定的访问权限；而基于扰动的方法虽可直接测量目标，却面临成本随源数量增长的组合搜索问题。我们提出TEMPO（文本增强掩码概率优化），这是一种黑盒方法，它基于采样干预下的目标似然来优化源单元上的概率掩码，并将结果解码为覆盖不同删除预算的完整排序……（摘要原文在此处被截断）

    arXiv:2612.17469v1 Announce Type: cross  Abstract: Auditing language models that answer from text far earlier in the sequence requires tracing a generated span to the earlier text it depends on, which may lie in a long prompt or in the response itself, far from the span being explained. We formulate this as "long-horizon span-to-span attribution": the effect of intervening on selected source spans on a fixed later target span, with all other recorded text held unchanged. Propagation-based methods score sources from internal computation and need differentiable or architecture-specific access, while perturbation-based methods measure the target directly but face a combinatorial search whose cost grows with the source. We propose TEMPO (Text-Enhanced Mask Probability Optimization), a black-box method that optimizes a probabilistic mask over source units against the target's likelihood under sampled interventions and decodes the result into a complete ranking across deletion budgets. The d
    
[^106]: Millrace：面向推测解码的高效流水线式训练

    Millrace: Efficient Pipelined Training for Speculative Decoding

    [https://arxiv.org/abs/2612.17468](https://arxiv.org/abs/2612.17468)

    Millrace通过在特征计算前预先回放采样器以提前获知数据选择与复用情况，从而预取特征并将高频复用特征保留在高速内存中，实现了推测解码草稿模型训练中特征准备与模型训练的高效流水线化。

    

    推测解码通过使用一个较小的草稿模型为大模型生成候选token、再由大模型并行验证的方式，加速大语言模型的推理。现代草稿模型会从大模型的中间特征中学习，因此其训练成本取决于这些特征的准备和传递方式。以92B模型为例，为2500亿个token存储所有特征需要7.68 PB的存储空间，而在训练过程中即时准备这些特征又可能使训练器因等待完整输入而闲置。我们提出了Millrace，一个流式系统，其核心观察是：记录的选择与复用情况可以在昂贵的特征计算之前预先得知。在正式执行之前回放已配置的采样器，可以在保持其选择不变的情况下，暴露出即将到来的数据需求和特征保留价值。这使得系统能够为即将到来的输入提前准备特征，并将频繁复用的特征保留在高速内存中，从而减少重复读取和重复计算。一个独立的高带宽内存（HBM）资源池……（摘要在此处截断）

    arXiv:2612.17468v1 Announce Type: cross  Abstract: Speculative decoding accelerates large language model inference by using a smaller draft model to propose tokens for the larger model to verify in parallel. Modern drafts learn from the larger model's intermediate features, making their training cost depend on how these features are prepared and delivered. Storing all features for 250B tokens requires 7.68 PB with a 92B model, yet preparing them during training can leave trainers waiting for complete inputs. We present Millrace, a streaming system based on the observation that record selections and reuse can be known before expensive feature computation. Replaying the configured sampler ahead of execution exposes immediate demand and retention value while preserving its selections. This lets the system prepare features for upcoming inputs and retain frequently reused features in fast memory, reducing repeated reads and recomputation. An independent pool of high-bandwidth memory (HBM) R
    
[^107]: DSALT：具有自适应窗口与内容选择地标点的稀疏注意力

    DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks

    [https://arxiv.org/abs/2612.17467](https://arxiv.org/abs/2612.17467)

    提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。

    

    Softmax注意力从不赋予精确的零值，因此每个词元都会与之前所有词元混合，每一层都会将表示拉向一个共同的平均值。我们用每个注意力矩阵的Dobrushin系数ρ来衡量这种拉动效应（ρ<1表示该层发生收缩）：在我们训练的所有模型中，稠密注意力均发生收缩，且在最深层收缩最严重（48层的平均ρ=0.766±0.004）。为了在不丢失远距离上下文的情况下减少这种重叠，我们提出了DSALT（带地标词元的动态稀疏注意力）：每个词元关注一个由其自行预测大小的局部窗口，以及通过基于范数的评分选择出的少量远距离地标词元，每个词元的计算成本为O((w+k)d)而非O(Ld)。远距离词元仅在地标点上重叠，DSALT在所有模型的每一层都能保持ρ≥0.955。仅有高ρ并不能说明问题：滑动窗口的ρ=1，因为它从不关注远处。因此我们将远距离上下文替换为不相关的（摘要在此处截断）

    arXiv:2612.17467v1 Announce Type: new  Abstract: Softmax attention never assigns an exact zero, so every token mixes with every earlier one and each layer pulls representations toward a common average. We measure this pull with the Dobrushin coefficient $\rho$ of each attention matrix ($\rho<1$ means the layer contracts): dense attention contracts in every model we trained, most in the deepest (mean $\rho=0.766\pm0.004$ over 48 layers). To reduce this overlap without losing the distant context, we propose DSALT (Dynamic Sparse Attention with Landmark Tokens): each token attends to a local window whose size it predicts, plus a few distant landmark tokens chosen by a norm-based score, at a cost per token of $O((w+k)d)$ instead of $O(Ld)$. Distant tokens overlap only on the landmarks, and DSALT keeps $\rho\ge0.955$ in every layer of every model. A high $\rho$ alone proves little: a sliding window has $\rho=1$ because it never looks far. We thus replace the distant context with unrelated t
    
[^108]: LightSpec：通过动态调度实现可扩展大语言模型服务的弹性投机解码

    LightSpec: Resilient Speculative Decoding for Scalable LLM Serving via Dynamic Scheduling

    [https://arxiv.org/abs/2612.17465](https://arxiv.org/abs/2612.17465)

    LightSpec是一个无需训练的动态投机解码框架，通过将其建模为闭环在线调度问题，利用运行时感知的价值模型和“先预算后填充”调度器，持续平衡投机进度与起草、验证成本，从而实现可弹性扩展的大语言模型服务。

    

    投机解码能够减少目标模型的顺序推理次数，但随着候选接受情况和负载的变化，固定的投机工作负载可能会适得其反。现有的动态方法会调整提议结构、候选分配或服务执行方式，但仍受限于共享配置、给定的验证容量、特定的候选组织方式或专用流水线。我们提出LightSpec，这是一个无需训练的框架，它将动态投机解码形式化为一个闭环在线调度问题，持续权衡已提交的进度与所测量的起草和验证成本。一个运行时感知的价值模型通过将测量的起草与验证成本同批级别已提交进度的指数移动平均相结合，来估计每个已提交token的执行时间，从而避免了不稳定的逐请求接受率预测。基于该模型，一个“先预算后填充”的调度器……（摘要原文在此处截断）

    arXiv:2612.17465v1 Announce Type: cross  Abstract: Speculative decoding reduces sequential target-model passes, but a fixed speculative workload can become counterproductive as candidate acceptance and serving load change. Existing dynamic methods adapt proposal structure, candidate allocation, or serving execution, yet remain restricted by a shared configuration, a given verification capacity, a particular candidate organization, or a specialized pipeline. We present LightSpec, a training-free framework that formulates dynamic speculative decoding as a closed-loop online scheduling problem, continuously balancing committed progress against the measured costs of drafting and verification. A runtime-aware value model estimates execution time per committed token by combining measured draft and verification costs with an exponential moving average of batch-level committed progress, avoiding unstable per-request acceptance prediction. Based on this model, a budget-then-fill scheduler separ
    
[^109]: 谁说了什么？多模态思维链中的模态信息分解

    Who Said What? Decomposing Modality Information in Multimodal Chain of Thought

    [https://arxiv.org/abs/2612.17452](https://arxiv.org/abs/2612.17452)

    本文提出基于部分信息分解（PID）的框架，在多模态大语言模型的每个推理步骤中将信息分解为冗余、独特与协同成分，从而定量评估显式思维链与模型对模态信息真实依赖之间的忠实性。

    

    多模态大语言模型（MLLM）展现出强大的推理能力，然而其内部推理过程与显式思维链之间的关系仍不明确。尤其是，很难判断模型在言语表达中对某一模态的推理是否真正反映了其对来自该模态信息的真实依赖。为填补这一空白，我们引入了一个部分信息分解（PID）框架，用于刻画MLLM的推理信息谱。在每一步推理中，我们将多模态信息分解为冗余、独特和协同三个组成部分，从而能够对显式推理与实际信息依赖之间的忠实性进行定量评估。这带来了一种与架构无关的、逐步的多模态信息动态分析方法。我们的框架研究了 显式思维链是否忠实地反映动态的模态依赖，以及 ...

    arXiv:2612.17452v1 Announce Type: new  Abstract: Multimodal large language models (MLLMs) exhibit strong reasoning capabilities, yet the relationship between their internal reasoning processes and explicit chains of thought remains unclear. In particular, it is difficult to determine whether a model's verbalized reasoning about a modality reflects genuine dependence on information from that modality. To address this gap, we introduce a Partial Information Decomposition (PID) framework for characterizing the reasoning information spectrum of MLLMs. At each reasoning step, we decompose multimodal information into redundant, unique, and synergistic components, enabling a quantitative assessment of the faithfulness between explicit reasoning and actual information dependence. This yields an architecture-agnostic, step-wise analysis of multimodal information dynamics. Our framework investigates (i) whether explicit chains of thought faithfully reflect dynamic modality dependence, and (ii) h
    
[^110]: 基于深度学习的土耳其语输入中提示注入攻击检测

    Deep Learning-Based Detection of Prompt Injection Attacks in Turkish Inputs

    [https://arxiv.org/abs/2612.17434](https://arxiv.org/abs/2612.17434)

    该研究针对土耳其语提示注入攻击检测资源匮乏的问题，提出了结合 TF-IDF 与 BERT 向量化及多种分类器的数据驱动检测方法，并评估了七种模型配置。

    

    大语言模型（LLM）正日益被部署于软件开发、教育、医疗、金融和网络安全等关键领域。然而，其快速普及也带来了新的安全风险，尤其是提示注入攻击——攻击者通过对抗性输入操纵系统指令并绕过安全机制。现有检测研究主要聚焦于英语数据集，而土耳其语的网络安全资源仍然匮乏，且直接翻译方法往往会损害土耳其语这类形态丰富语言中技术术语的语义完整性。为弥补这些不足，本研究提出了一种数据驱动的检测方法，评估了七种模型配置。这些配置将 TF-IDF 和基于 BERT 的向量化策略与经典分类器（逻辑回归、XGBoost、CatBoost）相结合，并包含一个经过微调的……（原文摘要在此处截断）

    arXiv:2612.17434v1 Announce Type: cross  Abstract: Large Language Models (LLMs) are increasingly deployed across critical domains such as software development, education, healthcare, finance, and cybersecurity. However, their rapid adoption has introduced novel security risks, particularly prompt injection attacks, in which adversarial inputs are used to manipulate system instructions and bypass safety mechanisms. While existing detection studies have predominantly focused on English-language datasets, Turkish-language cybersecurity resources remain scarce, and direct translation methods often compromise the semantic integrity of technical terminology in morphologically rich languages such as Turkish. To address these gaps, this study proposes a data-driven detection methodology that evaluates seven model configurations. These configurations combine TF-IDF and BERT-based vectorization strategies with classical classifiers (Logistic Regression, XGBoost, CatBoost) as well as a fine-tuned
    
[^111]: 量化下并非所有语言能力都同等退化

    Not All Linguistic Capabilities Degrade Equally Under Quantization

    [https://arxiv.org/abs/2612.17349](https://arxiv.org/abs/2612.17349)

    该论文首次系统揭示了低精度量化对不同语言能力的差异化影响，发现在84%的模型-任务-位宽组合中退化并非均匀发生，且在4位量化下事实一致性比语法正确性在所有架构中都更加稳定。

    

    低精度量化能够实现大语言模型的高效部署，但其对不同语言能力的影响尚未得到充分刻画：以往的评估通常报告聚合指标（困惑度、任务准确率），从而掩盖了差异化的退化现象。我们评估了四个指令微调模型（Qwen 2.5-7B、Mistral 7B、Llama 3.1-8B、Gemma-2-9B）在四个自然语言生成任务（摘要生成、对话、数据到文本、文本简化）和五种量化条件（4位AWQ/GPTQ/GGUF、2位GGUF、16位基线）下的表现，测量了词汇准确性（ROUGE）、句法规范性（语法错误率）、事实一致性（AlignScore）以及语篇/指令遵循能力（GPT-4o-mini评判）。在92个条件组合中（每个约500个样本）：（1）Friedman检验在84%的模型-任务-位宽组合中拒绝了均匀退化的假设（p < 0.05）；（2）在4位量化下，事实一致性在所有架构中都比语法更稳定（AlignScore平均变化：-1.8%，……

    arXiv:2612.17349v1 Announce Type: new  Abstract: Low-precision quantization enables efficient LLM deployment, but its effect on distinct linguistic capabilities is poorly characterised: prior evaluations report aggregate metrics (perplexity, task accuracy), obscuring differential degradation. We evaluate four instruction-tuned models (Qwen 2.5-7B, Mistral 7B, Llama 3.1-8B, Gemma-2-9B) across four NLG tasks (summarisation, dialogue, data-to-text, simplification) and five quantization conditions (4-bit AWQ/GPTQ/GGUF, 2-bit GGUF, 16-bit baseline), measuring lexical accuracy (ROUGE), syntactic well-formedness (grammar error rate), factual consistency (AlignScore), and discourse/instruction-following (GPT-4o-mini judge). Across 92 conditions ($\approx$500 samples each): (1) Friedman tests reject uniform degradation in 84% of model-task-bit-width combinations ($p < 0.05$); (2) factual consistency is more stable than grammar at 4-bit across all architectures (AlignScore mean change: $-1.8\%$,
    
[^112]: 答案永远是第一位，而这正是小模型最薄弱之处：LLM工具选择在MetaTool Task2任务中的位置偏差

    The Answer Is Always First, and That Is Where Small Models Are Weakest: Position Bias in LLM Tool Selection on MetaTool Task2

    [https://arxiv.org/abs/2612.17348](https://arxiv.org/abs/2612.17348)

    该研究针对MetaTool Task2基准中正确工具总是排在首位而可能引入位置偏差的问题，通过将正确工具移动到列表各个位置进行测试，发现小模型并不会默认选择第一个候选工具（当正确工具在末尾时选择首位的比例最多仅7.5%），其位置效应实际上是反向的。

    

    工具选择要求模型挑选出符合用户请求的工具，或者回答没有合适的工具。每个请求在执行任何工作之前都要经过这一环节。MetaTool Task2是用于评估该决策能力的广泛使用的基准测试。在每个已发布的数据行中，正确工具总是十个候选工具中的第一个；据报告GPQA Diamond也以同样的方式固定答案位置（Xu等，2026）。如果答案从不移动，该基准就无法区分真正阅读用户请求的模型和总是命名第一个候选工具的模型——两者都会获得高分。我们通过将正确工具移动到列表中的每个位置来测试这一问题。四个开放权重模型（Qwen3-0.6B至Qwen3-4B）在200个存在正确工具的英文请求上进行了评估，分别在自由解码和限制为只能输出所列答案两种条件下各测试一次。然而，模型并未以预期的方式失败。当正确工具位于列表末尾时，模型选择第一个列出的工具的比例最多仅为7.5%。这种效应实际上是反向运行的。

    arXiv:2612.17348v1 Announce Type: new  Abstract: Tool selection asks a model to pick the tool that fits a user request, or to answer that none does. Every request passes through it before any work is done. MetaTool Task2 is a widely used benchmark for that decision. In every released row the correct tool is the first of ten candidates; GPQA Diamond has been reported to fix its answer the same way (Xu et al., 2026). If the answer never moves, the benchmark cannot distinguish a model that reads the request from one that always names the first candidate. Either would score well. We tested this by moving the correct tool through every list position. Four open-weight models, Qwen3-0.6B to Qwen3-4B, were evaluated on the 200 English requests that have a correct tool, once under free decoding and once restricted to the listed answers. However, the models do not fail in this way. With the correct tool last, they name the first-listed tool at most 7.5% of the time. The effect runs the other way
    
[^113]: MatScout：基于证据的科学文献材料性能提取框架

    MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature

    [https://arxiv.org/abs/2612.16907](https://arxiv.org/abs/2612.16907)

    MatScout提出了一种证据驱动的模块化框架，通过解耦证据检索、模式引导提取、验证与针对性修复等环节，实现了从科学文献中高精度提取定量材料性能，并在检索与提取基准上均取得优异表现。

    

    我们提出了MatScout，一个以证据为基础的框架，用于从科学文献中检索并提取定量材料性能数据。MatScout将证据获取、模式引导的提取、聚合、验证和针对性修复各个环节分离开来，使得检索性能与提取性能可以被独立评估。我们在22个手工整理的块体和二维材料上，采用包含14项性能的模式来评估性能提取效果，并分别在人工判定的文献检索基准上评估搜索代理的排序能力，该基准使用X2DB筛选的材料构建。检索基准包含12个材料-性能查询和120篇人工判定的候选文档，取得了Hit@1为0.917、Hit@5为1.000、MRR为0.958以及nDCG@10为0.915的成绩。一项修复消融实验将性能覆盖率从50.0%提升至61.9%。在完整的提取基准中，Manual + Repair实现了88.3%的覆盖率和56.8%的数值准确率，相比之下为67.2%……（原文摘要在此处截断）

    arXiv:2612.16907v1 Announce Type: cross  Abstract: We present MatScout, an evidence-grounded framework for retrieving and extracting quantitative materials properties from scientific literature. MatScout separates evidence acquisition, schema-guided extraction, aggregation, validation, and targeted repair, enabling retrieval and extraction performance to be evaluated independently. We evaluate property extraction on 22 manually curated bulk and two-dimensional materials using 14-property schemas, and separately evaluate Search Agent ranking on a manually judged literature-retrieval benchmark using X2DB-selected materials. The retrieval benchmark comprises 12 material-property queries and 120 judged candidate documents, achieving Hit@1 of 0.917, Hit@5 of 1.000, MRR of 0.958, and nDCG@10 of 0.915. A repair ablation increases property coverage from 50.0% to 61.9%. In the full extraction benchmark, Manual + Repair achieves 88.3% coverage and 56.8% numerical accuracy, compared with 67.2% an
    
[^114]: 可修订就绪的记忆：笔记必须保留什么才能在前提改变后重新计算

    Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

    [https://arxiv.org/abs/2612.16362](https://arxiv.org/abs/2612.16362)

    研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。

    

    模型自身推理的记忆通常被压缩到一定预算内，而压缩记忆的评估标准通常是召回率。我们证明高召回率并不能保证可修订性：在一个包含200个条目、覆盖四个领域的基准测试中，一个32字符的摘要将召回率保持在98%，但修订成功率从91%降至57%，在公式密集的条目上更是降至14%。通过与等长笔记的配对消融实验，我们识别出缺失的内容：在4B参数的阅读器上，存储带有标注操作数的规则可将修正后的数量从58%提升至98%，而记录选择了哪个操作数则没有带来任何提升。第二个实验揭示了一个测量问题：一个表达式可以在并非预期规则的情况下正确回答修正问题。因此，我们使用能翻转操作数绑定关系的隐藏探针，将规则身份与答案准确性分开评分。在该审计下，一个将推理轨迹转录为类型化账本的写入器在94%的条目上保留了预期规则，并回答了……（摘要截断）

    arXiv:2612.16362v1 Announce Type: new  Abstract: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 
    
[^115]: 冻结编码器的代价是什么？儿童头戴相机视频上语言适配的配对域内测试

    What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video

    [https://arxiv.org/abs/2612.14144](https://arxiv.org/abs/2612.14144)

    该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。

    

    在词汇学习任务中，那些将儿童训练的视觉编码器远远排在网络训练编码器之后的比较，都保持了编码器冻结。我们测量了冻结所付出的代价。在BabyView头戴相机视频上，我们使用LoRA在由两个VLM评判器标记为指代性的话语-帧对上对一个儿童训练的编码器进行适配，并将其与冻结对照组进行比较：即相同流程但编码器保持冻结，并使用四种冻结读出方法中的最佳一种进行读出。两个分支均在SAMEHOME上评分，该数据集的干扰项全部来自目标儿童自己的视频：若干扰项来自其他儿童，一个仅能看到每张图像所处家庭环境的评分器在25%的随机水平下即可达到41.3%。在这些域内项目上（其目标由相同评判器提出），适配在来自训练儿童录制日的新视频上带来+7.1分的提升，在14名新儿童上带来+6.6分的提升（预注册测试，五个随机种子）。在重新训练读出方法的情况下，以及在未使用任何测试数据进行预训练的编码器中，该增益依然存在。（摘要在此处被截断）

    arXiv:2612.14144v1 Announce Type: cross  Abstract: Comparisons that place child-trained vision encoders far behind web-trained ones at word learning keep the encoder frozen. We measure what freezing costs. On BabyView head-camera video, we adapt a child-trained encoder with LoRA on the utterance-frame pairs that two VLM judges mark as referential, and compare it with a frozen control: the same pipeline with the encoder frozen, read out with the best of four frozen readouts. Both arms are scored on SAMEHOME, whose foils all come from the target child's own videos: with foils from other children, a scorer that sees only the home of each image reaches 41.3% at 25% chance. On these in-domain items, whose targets the same judges proposed, adaptation gains +7.1 points on new videos from the recording days of training children and +6.6 on 14 new children (registered tests, five seeds). The gain remains under a retrained readout and in an encoder pretrained without any test data. On the 500 ta
    
[^116]: 改进改进者：递归式框架改进会在网络搜索智能体中涌现吗？

    Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?

    [https://arxiv.org/abs/2612.14010](https://arxiv.org/abs/2612.14010)

    该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。

    

    自动框架优化的最新进展使智能体不仅能够改进其解决任务的框架，还能改进用于改进的机制本身。然而，自主进化能否实现“递归式框架改进”（RHI），即每一代都成为比前代更优秀的框架改进者，仍不清楚。我们在网络搜索智能体中研究了这一问题。我们开发了一个自主的创建者-执行者协同进化框架，其中两个角色共享同一个固定的基础模型，并引入了一种逐代评估协议，在相同条件下衡量每个创建者的框架改进能力。在三个网络搜索基准和三个基础模型上的实验表明，进化后的创建者可以超越初始创建者，但其收益在各代之间波动而非持续累积——这一差异是仅对比首代与末代的评估方式所忽视的。协同进化产生了能够检索证据的执行者……

    arXiv:2612.14010v1 Announce Type: cross  Abstract: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evi
    
[^117]: 从原始文本到通用依存关系的再探：基于参数高效训练的单语与多语模型对比

    From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training

    [https://arxiv.org/abs/2612.10975](https://arxiv.org/abs/2612.10975)

    本文将参数高效的适配器微调与DeBERTa-v3-large结合，构建了从原始文本到通用依存关系标注的端到端流水线，在单语任务上取得强劲准确率，并探索了全自动跨语言标注的可能性。

    

    本文重新审视了从原始文本到通用依存关系（Universal Dependencies, UD）的文本处理流程，评估了结合参数高效微调（PEFT）的DeBERTa-v3-large模型。我们实现了一个端到端的处理流水线，包含自定义分词器、词性标注器、词形还原器和双仿射依存句法分析器，并通过适配器（adapter）模块加以增强。我们研究了两个核心问题：（1）DeBERTa-v3-large配合适配器在单语UD树库上的表现效果如何；（2）基于适配器的调优能否实现无条件的、全自动的语言识别与跨语言标注。与缺乏DeBERTa-v3集成的Trankit等框架以及依赖全参数微调的Udify等系统不同，我们的模块化架构在冻结的基础模型中隔离了任务特异和语言特异的表示。在UD基准测试上的实证结果表明，经过适配器调优的DeBERTa-v3-large在所有处理阶段均取得了强大的单语准确率，同时提供了高效的……

    arXiv:2612.10975v1 Announce Type: new  Abstract: This paper revisits raw text processing to Universal Dependencies (UD) by evaluating DeBERTa-v3-large combined with parameter-efficient fine-tuning (PEFT). We implement an end-to-end pipeline, featuring a custom tokenizer, POS tagger, lemmatizer, and a biaffine dependency parser-enhanced by adapter modules. We investigate two core questions: (1) how effectively DeBERTa-v3-large performs with adapters on monolingual UD treebanks, and (2) whether adapter-based tuning enables unconditioned, fully automated language identification and cross-lingual annotation. While frameworks like Trankit lack DeBERTa-v3 integration and systems like Udify rely on full parameter fine-tuning, our modular architecture isolates task- and language-specific representations within frozen base models. Empirical results on UD benchmarks show that adapter-tuned DeBERTa-v3-large yields strong monolingual accuracy across all processing stages while providing an efficie
    
[^118]: USC AIHub：面向高等教育共享生成式AI基础设施的设计与实证特性分析

    USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education

    [https://arxiv.org/abs/2612.06141](https://arxiv.org/abs/2612.06141)

    本文提出了USC AIHub——一个基于四块H100 GPU、集成开源工具栈的大学自托管共享生成式AI平台，并通过学术问答、智能体编程、RAG和多模态图像理解四类工作负载的实证基准测试，系统表征了其在高等教育场景下的性能表现。

    

    高校面临着对生成式AI日益增长的需求，同时需要应对GPU算力容量、服务治理和模型集成方面的限制。我们提出了USC AIHub，这是一个由大学自托管的生成式AI服务，它将Open WebUI、LiteLLM、Ollama和vLLM集成在配备四块NVIDIA H100 GPU的服务器上。我们通过四类代表性工作负载对该平台进行特性表征：学术问答、智能体编程、检索增强生成（RAG）和多模态图像理解，并辅以并发推理基准测试。在跨五个模型的1,500个MMLU请求中，Nemotron实现了92.7%的端到端任务成功率，而GPT-OSS-20B达到91.3%的成功率，中位延迟为0.62秒。GPT-OSS-20B的直接生成通过了92.1%的HumanEval任务，优于所评估的Codex配置，同时所需运行时间显著更少，且在首次Codex运行中报告的token消耗也更少。RAG提高了任务成功率……

    arXiv:2612.06141v1 Announce Type: new  Abstract: Universities face growing demand for generative AI while managing constraints in GPU capacity, service governance, and model integration. We present USC AIHub, a university-hosted generative AI service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a server equipped with four NVIDIA H100 GPUs. We characterize the platform through four representative workload families: academic question answering, agentic programming, retrieval-augmented generation (RAG), and multimodal image understanding, complemented by a concurrent inference benchmark.   On 1,500 MMLU requests across five models, Nemotron achieves 92.7\% end-to-end task success, while GPT-OSS-20B achieves 91.3% with a median latency of 0.62 seconds. Direct GPT-OSS-20B generation passes 92.1% of HumanEval tasks, outperforming the evaluated Codex configurations while requiring substantially less runtime and fewer reported tokens in the first Codex run. RAG improves task success fr
    
[^119]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^120]: 不断增长的簇降低了门槛：基于大语言模型的增量实体解析中的画像累积效应

    Growing Clusters Lower the Bar: Profile Accretion in LLM-Based Incremental Entity Resolution

    [https://arxiv.org/abs/2611.22485](https://arxiv.org/abs/2611.22485)

    论文揭示了一种新的“画像累积”偏差：在基于LLM的增量实体解析中，模型的匹配判断不仅取决于所比较的记录，还取决于已有簇的规模——簇越大，模型接纳新记录的门槛越低，导致名称相似公司的错误匹配率显著上升而判别能力几乎不变。

    

    增量实体解析流程会询问大语言模型（LLM）某条新记录是否属于已有簇，并向其展示已关联的记录。对匹配预言机的分析通常假设答案仅取决于所比较的记录。而对于我们测试的LLM匹配器而言，答案还取决于簇的大小，且随着簇的增长，模型接纳新记录加入簇的门槛会不断降低。基于FOPPA的法国采购供应商数据，并以SIREN标识符作为真值标准，我们固定待匹配的新记录不变，仅改变所展示的已验证成员数量。与展示一条记录相比，展示十六条成员记录使六个开放权重模型在名称相似的公司上的错误匹配率提升了（\dfmrMin--\dfmrMax）个百分点，而其ROC曲线下面积（AUC）仅上升（\aucGainMin--\aucGainMax）。在Claude Sonnet 5和Haiku 5.5中，这一提升分别为\clSonD和\clHaiD个百分点。这种偏移在使用街道地址、不同提示词变体以及BatchER和ComEM格式时依然存在。

    arXiv:2611.22485v1 Announce Type: new  Abstract: Incremental entity resolution pipelines ask a large language model (LLM) whether a new record belongs to an existing cluster and show it the records already linked. Analyses of matching oracles assume that the answer depends only on the records compared. For the LLM matchers we test, it depends on cluster size, and the model lowers its bar for joining a cluster as the cluster grows. On French procurement suppliers from FOPPA, with SIREN identifiers as ground truth, we hold the new record fixed and vary only the number of verified members shown. Sixteen members instead of one raise the false match rate on similarly named companies by \dfmrMin--\dfmrMax{} percentage points in six open-weight models, while their area under the ROC curve rises by only \aucGainMin--\aucGainMax. In Claude Sonnet~5 and Haiku~5.5 the rise is \clSonD{} and \clHaiD{} points. The shift persists with street addresses, prompt variants and the BatchER and ComEM format
    
[^121]: 比较人类与大语言模型对荷兰多民族社会方言Straattaal的内隐与外显语言态度

    Comparing Implicit and Explicit Language Attitudes toward the Dutch multiethnolect Straattaal in Humans and Large Language Models

    [https://arxiv.org/abs/2611.22335](https://arxiv.org/abs/2611.22335)

    本研究首次通过紧密匹配的实验设计，系统比较了人类与大语言模型对荷兰多民族方言Straattaal的内隐与外显语言态度，揭示了LLMs是否像人类一样将该方言与移民背景群体相关联。

    

    尽管语言态度在人类中已被广泛研究，但大语言模型（LLMs）在多大程度上编码了语言变体与社会属性之间类似的关联仍不清楚。当代社会语言学研究区分了源于深思熟虑加工的外显态度与源于自动加工的内隐态度。本研究调查大语言模型是否对荷兰多民族社会方言Straattaal表现出类似人类的内隐和外显语言态度，尤其是该方言与移民群体之间的关联。我们采用紧密匹配的设计来评估人类与大语言模型的态度：对于人类，我们使用内隐联想测验（IAT）和外显评分任务；对于大语言模型，我们使用大语言模型词汇联想测验（LLM WAT）和相同的外显评分任务。人类参与者在内隐和外显两个层面都将Straattaal与具有移民背景的个体强烈关联……

    arXiv:2611.22335v1 Announce Type: new  Abstract: While language attitudes have been extensively studied in humans, the extent to which large language models (LLMs) encode similar associations between language varieties and social attributes remains unclear. Contemporary sociolinguistic research distinguishes between explicit attitudes, which stem from deliberative processing, and implicit attitudes, which arise from automatic processing. This study investigates whether LLMs exhibit human-like implicit and explicit language attitudes toward the Dutch multiethnolect Straattaal, particularly its association with migrant communities. We use closely matched designs to assess attitudes in humans and LLMs. For humans, we use an Implicit Association Test (IAT) and an explicit rating task. For LLMs, we use the LLM Word Association Test (LLM WAT) and the same explicit rating task. Human participants strongly associate Straattaal with individuals with a migration background at both implicit and e
    
[^122]: 眼见未必为实：反事实病灶擦除教会小型医学视觉-语言智能体只报告图像中真实存在的内容

    Seeing Is Not Believing: Counterfactual Lesion Erasure Teaches a Small Medical Vision-Language Agent to Report Only What the Image Shows

    [https://arxiv.org/abs/2611.13006](https://arxiv.org/abs/2611.13006)

    该论文提出无需人工标注的反事实病灶擦除评测范式与证据敏感度差距（ESG）指标，并据此训练出40亿参数的医学视觉-语言智能体MedScope-4B，使其只报告图像中真实可见的发现，将“幻觉报告被擦除病灶”的比例从前沿模型的41–62%降至9.6%。

    

    医学视觉-语言模型（VLM）常常仅仅因为问题中提到了某个发现的名称就报告该发现，而标准基准测试无法捕捉这一现象。我们从公开分割数据集构建反事实视图，无需人工标注：包括通过图像修复擦除病灶的图像、在其他位置进行同形状对照编辑的图像，以及未经编辑的无病灶图像。证据敏感度差距（ESG）定义为擦除后“不存在或转诊/参考”类回答的比率减去对照编辑后的相应比率；对于忽略图像或对两种编辑反应相同的模型，该指标为零。MedScope-4B（基于Qwen3.5-4B、LoRA微调、配备图像工具）在由标签推导的训练轨迹上训练，按预先注册的规则进行模型选择，并一次性与九个前沿模型和六个开源VLM进行对比测试；随后通过四项预先注册的检验探究其机制。在涵盖五种成像类型的507例内部病例上，MedScope-4B达到ESG 0.758，且仅在9.6%的病例中声称存在已被擦除的病灶，而前沿模型分别为0.27–0.47和41–62%（所有p<0.001）。

    arXiv:2611.13006v1 Announce Type: new  Abstract: Medical vision-language models (VLMs) often report a finding because the question names it; standard benchmarks miss this. From public segmentation datasets we build counterfactual views without manual annotation: the lesion erased by inpainting, a same-shape control edit elsewhere, and unedited lesion-free images. The evidence sensitivity gap (ESG) is the rate of absent-or-refer answers after erasure minus the rate after the control edit; it is zero for a model that ignores the image or reacts to both edits alike. MedScope-4B (Qwen3.5-4B, LoRA, image tools) was trained on label-derived trajectories, selected by a pre-registered rule and tested once against nine frontier and six open VLMs; four pre-registered checks then probed the mechanism. On 507 internal cases across five imaging types, MedScope-4B reached ESG 0.758 and claimed an erased lesion in 9.6% of cases, against 0.27-0.47 and 41-62% for the frontier models (all p<0.001), with
    
[^123]: ConstraintMatch：通过受限区域证据选择实现组合式图文匹配

    ConstraintMatch: Compositional Image-Text Matching through Constrained Regional Evidence Selection

    [https://arxiv.org/abs/2611.00784](https://arxiv.org/abs/2611.00784)

    ConstraintMatch是一种免训练的推理方法，通过比较实体内共享区域与独立区域选择之间的分数差距，将实体级区域一致性转化为显式匹配代价，从而修正图文匹配中属性-实体绑定错误的问题。

    

    局部图文匹配能够为单个概念找到强有力的证据，却容易偏向属性-实体绑定错误的描述文本。我们提出ConstraintMatch，这是一种免训练的推理方法，将实体级的区域一致性转化为显式的匹配代价。在同一个冻结的条件-区域相似度矩阵上，该方法将每个类别和属性各自独立选择的裁剪区域，与每个实体内部共享的裁剪区域选择进行比较。两者之间的差距量化了放松共享区域约束所带来的分数优势。来自同一图像的空间参照通过在联合平移实体属性图的同时保持类别证据固定，来校准这一差距。逐实体的截断处理防止了残差之间的相互抵消，缩放后的平均代价从全局相似度中扣除。ConstraintMatch使用池化嵌入，且空间校准无需额外的编码器调用。

    arXiv:2611.00784v1 Announce Type: cross  Abstract: Local image--text matching can find strong evidence for individual concepts yet favor captions with incorrect attribute--entity bindings. We introduce ConstraintMatch, a training-free inference method that turns entity-level regional consistency into an explicit matching cost. On the same frozen condition--region similarity matrix, it compares independent crop selection for each category and attribute with a shared crop choice within each entity. Their gap quantifies the score advantage obtained by relaxing the shared-region constraint. Spatial references from the same image calibrate this gap by keeping category evidence fixed while jointly shifting an entity's attribute maps. Per-entity clipping prevents cancellation across residuals, and the scaled mean cost is subtracted from global similarity. ConstraintMatch uses pooled embeddings, and spatial calibration requires no additional encoder calls. With parameters fixed per backbone ac
    
[^124]: 小型编码智能体如何使用代码图与嵌入？

    How Do Small Coding Agents Use Code Graphs and Embeddings?

    [https://arxiv.org/abs/2610.33958](https://arxiv.org/abs/2610.33958)

    研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。

    

    编码智能体被赋予嵌入搜索和代码图工具，其前提假设是：仓库的结构信息是模型本身所缺乏、需要由工具来提供的。我们在 SWE-bench Verified 上使用小型开源权重模型检验这一前提，并依据一项配套论文所定义和验证的确定性跳数深度（即从议题中提及的代码到黄金补丁所修改代码之间的最短代码图路径）对任务进行分层。首先，我们在深度均衡的 160 个任务子集以及全部 500 个任务上，对定位智能体的工具集进行消融实验（仅 grep；+嵌入搜索；+图工具；全部），共涉及十个模型（六个规模从 0.6B 到 32B 的 Qwen3，每个规模五种解码方式，一个 FP8 对照，以及三个 Gemma 4 规模；共计 7.9 万个回合）。结构化工具使 Qwen3-8B 和 Gemma 4 E4B 的仅 grep 准确率翻倍；其增益在 1.7B-4B 规模达到 17-21 个百分点的峰值，而在 32B 时降至 4-5 个百分点（参数量每翻倍，几率比为 0.77-0.82）。从 8B 起，该增益中约有一半来自 t……（原文摘要在此处截断）

    arXiv:2610.33958v1 Announce Type: cross  Abstract: Coding agents are given embedding search and code-graph tools on the premise that a repository's structure is something the model lacks and the tool supplies. We test that premise on SWE-bench Verified with small open-weight models, stratifying tasks by a deterministic hop depth (the shortest code-graph path from code the issue mentions to code the gold patch changes) that a companion paper defines and validates. First, we ablate a localization agent's tool set (grep only; +embedding search; +graph tools; all) on a depth-balanced 160-task split and on all 500 tasks for ten models (six Qwen3 sizes from 0.6B to 32B with five decodings each, an FP8 control, three Gemma 4 sizes; 79k episodes). Structured tools double grep-only accuracy for Qwen3-8B and Gemma 4 E4B; their gain peaks at 17-21 points at 1.7-4B and falls to 4-5 points at 32B (odds ratio 0.77-0.82 per doubling of parameters). From 8B up, about half of that gain is the form of t
    
[^125]: 相同的CER，不同的损害：面向OCR的严重度加权字符错误率

    Equal CER, Unequal Damage: Severity-Weighted Character Error Rate for OCR

    [https://arxiv.org/abs/2610.20461](https://arxiv.org/abs/2610.20461)

    提出semCER指标，利用大语言模型为OCR中每个字符编辑赋予严重度权重，使错误率评估更符合人类读者对错误实际损害的感知。

    

    字符错误率（CER）是OCR和视觉语言模型（VLM）的标准评估指标，但它对拼写错误和错误人名的惩罚力度相同。我们提出了semCER，它保留了CER的对齐方式和分母，但由大语言模型（LLM）裁判为每个字符编辑赋予严重度权重，且无需分词。归一化CER保留了整个转录文本的整体分数，在这一层面上它追踪读者判断的能力与semCER相当甚至更好，而semCER能将该分数分解为具体的命名编辑。在英语、越南语和中文中，这些严重度权重能够逐条编辑地追踪读者的评分，并将读者认为最严重的编辑排在排序列表的顶部。在CER与semCER意见不一致的样本对上，读者在英语和中文中更常站在semCER一边而非归一化CER，在越南语中两者持平。在16种语言中，该裁判认为错误的变音符号或声调符号在西班牙语中几乎没有代价，但在泰卢固语中其严重度接近写错一个字母。

    arXiv:2610.20461v1 Announce Type: new  Abstract: Character Error Rate (CER), the standard metric for OCR and vision-language models (VLMs), charges a typo as much as a wrong name. We introduce semCER, which keeps CER's alignment and denominator and charges each grapheme edit a severity from an LLM judge, with no word segmentation. Normalized CER keeps the score of a whole transcription, where it tracks readers as well as semCER or better, and semCER breaks that score down into named edits. The charges track readers' ratings edit by edit in English, Vietnamese, and Chinese and put the edits readers rate most severe near the top of a sorted list. On pairs drawn where CER and semCER disagreed, readers side with semCER more often than with normalized CER in English and Chinese, and equally often in Vietnamese. Across 16 languages, the judge charges a wrong diacritic or tone mark almost nothing in Spanish but nearly a wrong letter's severity in Telugu. Where we can count real words, a gener
    
[^126]: REPRO：面向自动化大语言模型红队测试的反思式进化提示优化器

    REPRO: Reflective Evolutionary Prompt Optimizer for Automated LLM Red-Teaming

    [https://arxiv.org/abs/2610.15513](https://arxiv.org/abs/2610.15513)

    REPRO是一个纯黑盒的反思式进化提示优化框架，仅依靠单张消费级GPU上运行的7B开源反思模型，通过语义交叉算子和基于汤普森采样的贝叶斯策略选择，自动发现能够绕过大语言模型安全对齐的对抗性提示。

    

    经过安全对齐的大语言模型（LLM）仍然容易受到绕过其安全训练的对抗性提示的攻击。现有的自动化红队测试方法要么需要生产环境中无法获得的特权访问权限，要么依赖于为每个模型手动设计的模板，要么仅优化单一目标而缺乏种群层面的多样性。我们提出了REPRO（反思式进化提示优化），这是一个纯黑盒框架，完全由一个压缩的开源7B反思模型在单张消费级GPU上驱动，通过进化优化来发现对抗性提示。REPRO引入了以往工作中不存在的两种机制，并在组件消融实验中分别得到验证：语义交叉（一种由LLM引导的多亲本重组算子），以及基于结构化失败分析、通过汤普森采样实现的贝叶斯策略选择。我们在AdvBench、JailbreakBench和HarmBench上，针对来自多个系列的36个目标模型系统地记录了REPRO的行为表现。

    arXiv:2610.15513v1 Announce Type: cross  Abstract: Safety-aligned large language models (LLMs) remain vulnerable to adversarial prompts that bypass their safety training. Existing automated red-teaming methods either require privileged access unavailable in production, rely on manually engineered per-model templates, or optimize a single objective without population-level diversity. We present REPRO (Reflective Evolutionary Prompt Optimization), a pure black-box framework that discovers adversarial prompts through evolutionary optimization driven entirely by a compressed open-weight 7B reflective model on a single consumer GPU. REPRO introduces two mechanisms absent from prior work, both isolated in a component ablation: semantic crossover, an LLM-guided multi-parent recombination operator, and Bayesian strategy selection via Thompson Sampling informed by structured failure analysis.   We catalog REPRO's behavior on AdvBench, JailbreakBench, and HarmBench across 36 target models from 1
    
[^127]: CalibHyper：面向小样本分子性质预测的机会校正关系超图

    CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction

    [https://arxiv.org/abs/2609.33342](https://arxiv.org/abs/2609.33342)

    CalibHyper提出了一种基于联合标签分布的机会校正关系超图方法，通过估计性质间依赖的残差来自适应选择辅助性质并确定超边消息的符号与权重，从而在1-shot和10-shot设置下显著提升小样本分子性质预测的性能。

    

    分子性质预测对药物开发和材料发现至关重要，但实验成本高昂且标注数据稀缺。上下文感知方法利用辅助实验标签来支持小样本预测，近期的工作则通过标签一致性来监督性质之间的关系。然而，标签一致性对类别边缘分布敏感，并不能直接刻画性质之间的依赖关系。我们提出CalibHyper，一种基于联合标签分布的机会校正关系超图方法。CalibHyper从有序的四态标签分布中减去一个独立性基线，并根据联合观测的数量对残差进行收缩。一个交换等变的关系头用于估计这些残差，残差为每个分子选择辅助性质，并设定其超边消息的符号和权重。在来自五个基准的十三个数据集上，在1-shot和10-shot两种设置下，CalibHyper（摘要原文在此处被截断）

    arXiv:2609.33342v2 Announce Type: replace-cross  Abstract: Molecular property prediction is central to drug development and materials discovery, but experiments are costly and labeled data are scarce. Context-aware methods use auxiliary assay labels to support few-shot prediction, and recent work supervises property relations with label agreement. However, label agreement is sensitive to class marginals and does not directly capture dependence between properties. We propose CalibHyper, a chance-corrected relational hypergraph method based on the joint label distribution. CalibHyper subtracts an independence baseline from the ordered four-state label distribution and shrinks the residual according to the number of joint observations. A swap-equivariant relation head estimates these residuals, which choose the auxiliary properties for each molecule and set the sign and weight of their hyperedge messages. On thirteen datasets from five benchmarks, in both 1-shot and 10-shot settings, Cali
    
[^128]: 视觉语音识别中基于课程学习的噪声自适应音素到文本重建

    Curriculum-Based Noise Adaptation for Phoneme-to-Text Reconstruction in Visual Speech Recognition

    [https://arxiv.org/abs/2609.20839](https://arxiv.org/abs/2609.20839)

    本文提出渐进式错误课程训练（PECT），通过课程学习让音素到文本重建模型逐步适应从合成扰动到真实推理错误的各种音素噪声，从而提升视觉语音识别的整体性能。

    

    以音素为中心的视觉语音识别通过中间音素预测来重建句子，因此整体识别性能高度依赖于音素到文本重建模型的鲁棒性。现有的重建方法通常在干净的音素序列或合成损坏的输入上进行训练，导致训练条件与推理阶段遇到的真实音素预测错误之间存在不匹配。为解决这一局限，本文提出了渐进式错误课程训练（PECT）。该课程学习框架利用合成音素扰动、多领域伪标签以及由视觉语音识别器生成的目标领域伪标签，逐步对基于 NLLB（No Language Left Behind）的音素到文本重建模型进行自适应调整。通过让重建模型逐渐接触到越来越真实的音素预测错误，所提出的框架……

    arXiv:2609.20839v1 Announce Type: new  Abstract: Phoneme-centric visual speech recognition reconstructs sentences from intermediate phoneme predictions, making overall recognition performance highly dependent on the robustness of the phoneme-to-text reconstruction model. Existing reconstruction approaches are commonly trained on clean phoneme sequences or synthetically corrupted inputs, leading to a mismatch between training conditions and the realistic phoneme prediction errors encountered during inference. To address this limitation, this paper proposes progressive error curriculum training (PECT). This curriculum learning framework progressively adapts a No Language Left Behind (NLLB)-based phoneme-to-text reconstruction model using synthetic phoneme perturbations, multi-domain pseudo-labels, and target-domain pseudo-labels generated by a visual speech recognizer. By gradually exposing the reconstruction model to increasingly realistic phoneme prediction errors, the proposed framewo
    
[^129]: ReFigBench：将科学图形重构作为可编辑 PowerPoint 工件的基准测试

    ReFigBench: Benchmarking Scientific Figure Reconstruction as Editable PowerPoint Artifacts

    [https://arxiv.org/abs/2609.18844](https://arxiv.org/abs/2609.18844)

    提出了 ReFigBench 基准与评估框架，通过让编程智能体将 1,000 张真实科学概述图重构为保留文本、拓扑、布局和原生文档结构的可编辑 PowerPoint 工件，来全面诊断智能体在感知、规划与工具环境层面的真实能力。

    

    多模态编程智能体被期望将视觉输入转化为可用的工件，它们通过一个“线束”来行动——即围绕模型的工具层、上下文管理层和执行环境。现有的评估往往孤立地考察短工具调用、API 调用轨迹或截图相似度，而在这些代理指标下的低分无法说明模型究竟是感知不佳、规划不佳，还是被其线束所拖累。我们研究科学概述图重构这一智能体任务，其中源图像必须转化为一个可编辑的 PowerPoint 幻灯片，同时保留文本、拓扑结构、布局和原生文档结构。我们提出了 ReFigBench，这是一个基于从 arXiv 论文中检索到的 1,000 张具有完整来源信息的真实概述图构建的基准测试和评估框架。来自四个模型家族的编程智能体在两种工作流下对每张图进行重构——直接代码生成和专门的 PPTX 工作流，而最强的模型在两种商业（线束环境）中运行。

    arXiv:2609.18844v1 Announce Type: new  Abstract: Multimodal coding agents are expected to turn visual inputs into usable artifacts, and they act through a harness, the layer of tools, context management, and execution environment around the model. Existing evaluations often isolate short tool calls, API traces, or screenshot resemblance, and a low score under these proxies cannot say whether the model saw poorly, planned poorly, or was failed by its harness. We study scientific overview figure reconstruction, an agent task in which a source image must become an editable PowerPoint slide that preserves text, topology, layout, and native document structure. We introduce ReFigBench, a benchmark and evaluation framework built on 1,000 real overview figures retrieved from arXiv papers with full provenance. Coding agents from four model families reconstruct every figure under two workflows, direct code generation and a specialized PPTX workflow, and the strongest model runs inside two commer
    
[^130]: 身份信息藏身何处：多模态大语言模型中的局部化、无需保留集的身份遗忘

    Where Identity Lives: Localized, Retain-Free Identity Unlearning in Multimodal Large Language Models

    [https://arxiv.org/abs/2608.30649](https://arxiv.org/abs/2608.30649)

    该论文发现多模态大语言模型中的身份信息主要存储于解码器早期至中期的MLP层，并提出PAVA方法，通过仅修改这些层并以视觉属性锚定保留图像理解能力，实现了无需保留集且不损害视觉感知的身份遗忘。

    

    从多模态大语言模型（MLLMs）中移除特定个体的信息在部署后常常是必要的，但现有方法依赖于保留集，而这在部署后恰恰最难获得，且重建保留集会重新引入隐私暴露问题——这正是遗忘技术想要消除的。仅凭遗忘集进行遗忘则会破坏共享的视觉-语言计算，损害感知能力。我们将无需保留集的遗忘转化为一个定位问题：因果追踪、权重移植和Fisher重叠分析均指向解码器中早期至中期的MLP层——身份信息存储于此，且与其他模块不同，修改这些层不会显著干扰视觉能力。我们据此提出了路径感知视觉属性锚定（PAVA），该方法将更新严格限制在这些层内，并将遗忘损失与视觉属性锚定相结合，通过蒸馏模型自身在遗忘前的回答来保持基于图像的行为。

    arXiv:2608.30649v1 Announce Type: new  Abstract: Removing a specific individual's information from multimodal large language models (MLLMs) is often needed after deployment, but existing methods rely on a retain set, which is hardest to obtain at that point, and rebuilding it recreates the privacy exposure that unlearning aims to remove. Forgetting from the forget set alone instead damages the shared visual-language computation, harming perception. We cast retain-free unlearning as a localization problem: causal tracing, weight transplant, and Fisher overlap all point to early-to-mid decoder MLPs as the layers where identity information is stored and, unlike other module families, can be modified without substantially disrupting vision. We turn this into Pathway-Aware Visual-attribute Anchoring (PAVA), which confines updates to these layers and pairs a forget loss with a visual-attribute anchor that preserves image-grounded behavior by distilling the model's own pre-unlearning answers 
    
[^131]: GALA：面向文本到时间序列合成的生成感知跨模态对齐

    GALA: Generation-Aware Cross-Modal Alignment for Text-to-Time-Series Synthesis

    [https://arxiv.org/abs/2608.13741](https://arxiv.org/abs/2608.13741)

    GALA通过两阶段方法，将文本编码器与时间序列模型对齐到共享嵌入空间并优化生成损失，显著提升了文本到时间序列合成的性能。

    

    从自然语言合成时间序列正成为可控时间序列生成的最具表达力的形式。然而，现有的文本条件生成器要么使用冻结的预训练文本编码器的标题嵌入，要么端到端调整编码器，仅让去噪损失作为副产品塑造嵌入。在这两种情况下，条件表示从未有意与信号模态匹配，导致其不适合指导生成。我们通过引入GALA（生成感知跨模态对齐）来解决这一问题，这是一种用于文本条件时间序列生成的两阶段方法。第一阶段，通过对比学习将预训练文本编码器与时间序列基础模型耦合到共享嵌入空间，并通过辅助生成损失调整两个编码器以适应生成；第二阶段，冻结所得标题嵌入以驱动流匹配生成器。在TSFragment-600K数据集上，我们展示了其有效性。

    arXiv:2608.13741v1 Announce Type: new  Abstract: Synthesizing time series from natural language is emerging as the most expressive form of controllable time series generation. However, existing text-conditioned generators either take caption embeddings frozen from off-the-shelf text encoders, or adapt the encoder end-to-end, letting the denoising loss shape the embeddings only as a by-product. In either case, the conditioning representation is never deliberately matched to the signal modality, leaving it ill-suited to guide generation. We address this by introducing GALA: Generation-Aware cross-modaL Alignment for text conditional time series generation. GALA is a two-stage approach that first contrastively couples a pretrained text encoder with a time-series foundation model into a shared embedding space with both encoders adapted to generation by an auxiliary generative loss, and then freezes the resulting caption embedding to drive a flow-matching generator. On TSFragment-600K, span
    
[^132]: 主体特质分析：迈向人机协作中的“技能”提取

    Principal Trait Analysis: Towards Deriving "Skills" in Human-AI Collaboration

    [https://arxiv.org/abs/2608.11460](https://arxiv.org/abs/2608.11460)

    本文提出了一种名为“主体特质分析”的数据驱动方法，利用主成分分析自动识别与任务结果对齐的有效人机交互特质，以提取现代专业人员所需的关键技能。

    

    基于大型语言模型的智能体正越来越多地通过人机协作方式应用于工作场所。在这个工作新时代，理解哪些提示特质有助于任务成功至关重要。此外，我们需要揭示现代专业人员所需的关键技能，并告知教育工作者如何在学生中培养这些技能。现有人机协作指南要么基于自上而下的理论构建，要么基于对人机交互的特定情境观察。然而，由于大型语言模型能力快速提升，理论可能无法解释新兴的交互模式，经验性指南也可能迅速过时。在本研究中，我们探索了一种自动化的、数据驱动的方法来揭示模式，我们称之为有效人机交互的特质，这些特质与任务结果对齐。我们提出了主体特质分析，一种基于主成分分析的...

    arXiv:2608.11460v1 Announce Type: new  Abstract: Large Language Model-powered agents are increasingly used in the workplace via human-artificial intelligence (AI) collaboration. In this new era of work, it is important to understand the kinds of prompting traits that contribute to task success. Moreover, we need to uncover key skills required for modern professionals and inform educators on how to foster these skills among students. Existing guidelines for human-AI collaboration are built from either top-down theory or context-specific observations of human-AI interactions. However, since LLM capabilities are rapidly improving, theory may not be able to explain emerging interaction patterns, and empirical guidelines may become obsolete quickly. In this work, we explore an automated, data-driven approach to uncover patterns, which we term traits, of effective human-AI interaction that are aligned with task outcomes. We propose Principal Trait Analysis, a Principal Component Analysis-ins
    
[^133]: 近在眼前，却抛诸脑后：记忆智能体会对其所了解的用户信息采取行动吗？

    In Sight, But Out of Mind: Do Memory Agents Act on What They Know About Users?

    [https://arxiv.org/abs/2607.29433](https://arxiv.org/abs/2607.29433)

    该论文提出“记忆利用率”这一新指标，通过在同一偏好上配对“知道”与“行动”测试，系统揭示了记忆智能体虽能回忆起用户偏好却常常不将其应用于回应，且间接表达的偏好更难被有效利用。

    

    个性化要求LLM助手能够应用用户的偏好，而不仅仅是记住它们。一个关键难点在于，偏好必须被应用到并未明确提及该偏好的请求中，例如，一个之前提到过花生过敏的用户请求菜品推荐。助手越来越多地通过记忆系统跨会话携带用户偏好，然而以往的研究要么测试事实性回忆，要么测试响应个性化，并未测试被回忆起的偏好是否真的被应用了，以及为什么没有被应用。我们在同一偏好上配对进行“知道”与“行动”测试，并将“记忆利用率”定义为被回忆起的偏好中同时被应用的比例。由于用户经常以间接方式透露偏好，每个偏好以三种形式呈现：直接陈述、在不相关请求中顺带提及、或通过行为线索暗示。在16个系统和1,000个偏好的评测中，记忆智能体（带有记忆系统的LLM）通常优于拥有相同记忆的长上下文LLM。

    arXiv:2607.29433v2 Announce Type: replace  Abstract: Personalization requires an LLM assistant to apply a user's preferences, not merely remember them. A key difficulty is that preferences must be applied to requests that do not explicitly mention them, e.g., a user who mentioned a peanut allergy earlier asks for a dish recommendation. Assistants increasingly carry preferences across sessions with memory systems, yet prior research tests either factual recall or response personalization, not whether a recalled preference is applied, or why not.   We pair Know and Act tests on the same preference and define the \textit{memory utilization rate} as the proportion of recalled preferences also applied. As users often reveal preferences indirectly, each preference is stated directly, mentioned in passing within an unrelated request, or implied by behavioral cues. Across 16 systems and 1,000 preferences, memory agents (LLMs with memory systems) usually outperform a long-context LLM with the s
    
[^134]: 大语言模型中的元认知：基础、进展与机遇

    Metacognition in LLMs: Foundations, Progress, and Opportunities

    [https://arxiv.org/abs/2607.11881](https://arxiv.org/abs/2607.11881)

    本文系统综述了大语言模型元认知领域的研究现状，对该新兴领域进行了分类梳理，并总结了测量、评估和提升LLM元认知能力的方法、基准与相关技术进展。

    

    元认知是智能的基础组成部分，对有效的学习、问题解决、决策制定、沟通交流等方面至关重要。近年来，元认知越来越被视为强大的、透明的AI系统的基石。然而，尽管大语言模型（LLM）在多样化的现实任务中取得了显著进展，但目前尚不清楚它们何时、如何以及在何种程度上能够表现出或被赋予有效的元认知能力，也不清楚如何调整这类能力以提升AI系统的基础能力、可靠性与智能水平。本文通过全面综述大语言模型元认知领域的现有知识状况来填补这一空白。我们对该新兴领域的研究图景进行了分析与分类梳理，并总结了近期的技术进展，包括用于测量和评估大语言模型元认知能力的方法与基准，以及用于引导、改进和应用这些能力的技术。

    arXiv:2607.11881v2 Announce Type: replace-cross  Abstract: Metacognition is a foundational component of intelligence critical to effective learning, problem solving, decision-making, communication, and more. In recent years, it has become increasingly recognized as a cornerstone of capable, transparent AI systems. Yet while LLMs have made significant progress across diverse real-world tasks, it is not yet clear when, how, or to what extent they can exhibit or be endowed with effective metacognitive abilities, nor how such abilities can be adapted to advance the fundamental capabilities, reliability, and intelligence of AI systems. This paper bridges this gap by presenting a comprehensive overview of the current state of knowledge on metacognition for LLMs. We analyze and taxonomize the landscape of this emerging field and summarize recent technical advancements, including methods and benchmarks to measure and evaluate LLMs' metacognitive abilities, techniques to elicit, improve, and ap
    
[^135]: MedRealMM：面向中文在线医疗咨询的真实世界多模态基准

    MedRealMM: A Real-World Multimodal Benchmark for Chinese Online Medical Consultation

    [https://arxiv.org/abs/2607.09142](https://arxiv.org/abs/2607.09142)

    该论文提出了MedRealMM——首个基于全国性互联网医院64个临床科室、包含5,620例真实去标识化中文在线咨询病例的多模态基准，通过多模态临床挑战点和由医生反馈迭代优化的评分准则，更真实地评估大语言模型在开放式医疗咨询中的临床响应质量。

    

    arXiv:2607.09142v4 公告类型：替换 摘要：大语言模型（LLMs）正越来越多地被部署于在线医疗咨询中，然而现有的基准测试与真实临床实践仍存在较大脱节。许多基准使用合成对话或患者模拟器，忽略了患者上传的医学图像，或依赖多项选择题任务和词汇重叠指标，这些方法无法充分衡量开放式回复的临床质量。我们提出了MedRealMM，这是一个包含来自某全国性互联网医院64个临床科室的5,620例去标识化中文咨询病例的基准。我们识别出多模态临床挑战点，即在对话进行中模型需结合对话内容与患者上传图像生成医生下一步回复的临床高难度节点。一个LLM智能体利用医生反馈为每个病例迭代细化评分准则。每份评分准则会对理想的临床行为给予奖励，并对错误行为进行惩罚。我们评估了19个通用型和医疗专用……

    arXiv:2607.09142v4 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly deployed in online medical consultation, yet existing benchmarks remain poorly aligned with real clinical practice. Many use synthetic conversations or patient simulators, omit patient-uploaded medical images, or rely on multiple-choice tasks and lexical-overlap metrics that do not adequately capture the clinical quality of open-ended responses. We introduce MedRealMM, a benchmark comprising 5,620 de-identified Chinese-language consultation cases from 64 clinical departments at a nationwide internet hospital. We identify Multimodal Clinical Challenge Points (MCCPs), clinically demanding turns at which models must generate the physician's next response given the dialogue and patient-uploaded images. An LLM agent uses physician feedback to iteratively refine a rubric for each case. Each rubric rewards desirable clinical behaviors and penalizes errors. We evaluate 19 general-purpose and medi
    
[^136]: 留意注意力头：面向多模态大语言模型的拓扑表示对齐

    Mind the Heads: Topological Representation Alignment for Multimodal LLMs

    [https://arxiv.org/abs/2606.23885](https://arxiv.org/abs/2606.23885)

    提出HeRA方法，在单个注意力头层面进行保持拓扑结构的跨模态表示对齐，从而有效改进多模态大语言模型。

    

    表示对齐已成为一种改进多模态大语言模型（MLLMs）的有效方法，其通过将模型内部表示向外部视觉编码器的表示进行正则化。然而，现有方法通常仅对齐语言骨干网络中的固定层，忽略了Transformer模型的细粒度结构。在这项工作中，我们提出了头级表示对齐，这是一种在单个注意力头层面实施跨模态对齐的方法。我们的方法建立在柏拉图表示假说之上，专注于跨模态保持表示的拓扑结构（即其局部邻域关系）。遵循互K近邻（MKNN）对齐度量，我们引入了一个对比目标函数，作为匹配局部结构的可微分代理。HeRA在多模态训练期间将该目标应用于特定的……

    arXiv:2606.23885v2 Announce Type: replace-cross  Abstract: Representation alignment has emerged as an effective approach to improve Multimodal Large Language Models (MLLMs) by regularizing their internal representations toward those of an external vision encoder. However, existing methods typically align a fixed layer of the language backbone, overlooking the fine-grained structure of Transformer models. In this work, we propose Head-Wise Representation Alignment (HeRA), a method that enforces cross-modal alignment at the level of individual attention heads. Our approach is grounded in the Platonic Representation Hypothesis, focusing on preserving the topological structure of representations (i.e., their local neighborhood relationships) across modalities. Following the Mutual K-Nearest Neighbor (MKNN) alignment metric, we introduce a contrastive objective that acts as a differentiable proxy for matching local structures. HeRA applies this objective during multimodal training to specif
    
[^137]: 精确状态追踪崩溃深度的估计：可辨识性与误差界

    Estimating the Breaking Depth of Exact State Tracking: Identifiability and Error Bounds

    [https://arxiv.org/abs/2605.23024](https://arxiv.org/abs/2605.23024)

    本文证明精确状态追踪的崩溃深度仅依赖于可从数据中拟合的基准误差和单一复合增长率两个参数，并给出显式误差界——正向估计深度时误差大致按比例传播，而反向推断增长率会放大误差。

    

    一个在多步骤中追踪精确状态的语言模型，可能因单次错误步骤而功亏一篑。先前的工作假设每步误差随深度线性增长，并由此推导出一个“崩溃深度”——超过该深度后，在该模型下无误运行的概率将低于选定的阈值水平。我们研究这一深度究竟依赖于哪些因素，以及它能够被估计得多准确。除选定的阈值水平外，该深度仅取决于基准误差和一个单一的复合增长率，且二者均可从数据中拟合得到。这两个输入中的微小误差会使崩溃深度大致按比例（或以更小幅度）移动；而反过来看，从给定的崩溃深度反推增长率，则会放大这些误差。所有给出的界限均为显式形式。

    arXiv:2605.23024v2 Announce Type: replace  Abstract: A language model that tracks an exact state over many steps can be undone by a single wrong step. Earlier work let the per-step error grow linearly with depth and derived a breaking depth, past which, under that model, an error-free run has probability below a chosen level. We study what this depth depends on and how well it can be estimated. Apart from the chosen level, it depends only on the baseline error and a single combined growth rate, and both are fitted to data. Small errors in these two inputs shift the breaking depth roughly in proportion or less. Going the other way, from a given breaking depth back to the growth rate, magnifies them. All bounds are explicit.
    
[^138]: APCD：面向可靠大语言模型生成的自适应路径对比解码

    APCD: Adaptive Path-Contrastive Decoding for Reliable Large Language Model Generation

    [https://arxiv.org/abs/2605.09492](https://arxiv.org/abs/2605.09492)

    本文提出APCD，一种无需重训练或微调的自适应多路径对比解码框架，通过熵驱动路径扩展等机制提升大语言模型生成的事实可靠性，克服了单解码轨迹方法的误差累积问题。

    

    可靠的文本生成对于将大语言模型（LLM）部署到实际应用中至关重要，尤其是在医学等高风险领域。为了提升事实可靠性，已有多种推理时方法被提出，包括修改词元概率分布的logit级方法，以及操纵模型中间表示的表示级方法。然而，大多数现有方法仅在单一解码轨迹上运行，这限制了它们探索替代推理路径的能力，并使其容易受到误差累积的影响。为了解决这一局限，我们提出了自适应路径对比解码，这是一种无需模型重新训练或微调即可提升事实可靠性的自适应多路径对比解码框架。APCD包含两个关键组件：熵驱动路径扩展，它仅在高不确定性的决策点自适应地扩展解码过程……

    arXiv:2605.09492v3 Announce Type: replace  Abstract: Reliable text generation is critical for deploying large language models (LLMs) in real-world applications, particularly in high-stakes domains such as medicine. To improve factual reliability, various inference-time methods have been proposed, including logit-level methods that modify token probability distributions and representation-level methods that manipulate intermediate model representations. However, most existing approaches operate on a single decoding trajectory, limiting their ability to explore alternative reasoning paths and making them susceptible to error accumulation. To address this limitation, we propose Adaptive Path-Contrastive Decoding (APCD), an adaptive multi-path contrastive decoding framework that improves factual reliability without model retraining or fine-tuning. APCD comprises two key components: Entropy-Driven Path Expansion, which adaptively expands the decoding process only at high-uncertainty decisio
    
[^139]: 大语言模型能否对检索到的信息保持审慎态度？

    Can LLMs Take Retrieved Information with a Grain of Salt?

    [https://arxiv.org/abs/2605.06919](https://arxiv.org/abs/2605.06919)

    本研究评估了八个大语言模型根据检索信息确定性调整回应的能力，发现其存在无法保持先前输出、对确定性反应失真和过度依赖复杂上下文等系统性缺陷，并提出结合先验提醒、确定性重新校准和上下文简化的交互策略，平均减少25%的服从错误。

    

    大语言模型已经展现出令人印象深刻的检索增强能力。然而，一个关键领域仍未被充分探索：它们能否根据检索信息的确定性恰当地调整回应。这一局限在医学和金融等高风险领域会产生实际后果。我们评估了八个大语言模型在“上下文确定性服从”方面的表现，衡量它们调整回应以匹配所表达上下文确定性的能力。我们的分析揭示了系统性局限：大语言模型在观察到不确定的上下文后无法复现其先前的输出，对所表达的确定性以失真的方式做出回应，并且过度依赖复杂的上下文。为解决这些问题，我们提出了一种交互策略，结合了先验提醒（将模型自身无上下文的答案反馈回提示中）、上下文确定性重新校准和上下文简化。该方法平均减少了25%的服从错误，且不损害性能。

    arXiv:2605.06919v2 Announce Type: replace  Abstract: Large language models have demonstrated impressive retrieval-augmented capabilities. However, a crucial area remains underexplored: their ability to appropriately adapt responses to the certainty of the retrieved information. It is a limitation with real consequences in high-stakes domains like medicine and finance. We evaluate eight LLMs on their context-certainty obedience, measuring how well they adjust responses to match expressed context certainty. Our analysis reveals systematic limitations: LLMs fail to reproduce their prior outputs after observing an uncertain context, respond to expressed certainties in a distorted way, and overrely on complex contexts. To address these, we propose an interaction strategy combining prior reminders (feeding the model's own context-free answer back into the prompt), context-certainty recalibration, and context simplification. This approach reduces obedience errors by 25% on average, without mo
    
[^140]: VITA-QinYu：面向角色扮演与歌唱的表现力语音语言模型

    VITA-QinYu: Expressive Spoken Language Model for Role-Playing and Singing

    [https://arxiv.org/abs/2605.06765](https://arxiv.org/abs/2605.06765)

    提出首个同时支持角色扮演与歌唱生成的表现力端到端语音语言模型 VITA-QinYu，采用语音-文本混合范式与多码本音频 token 设计，并构建了 15.8K 小时的合成训练数据，表现力显著超越同类模型。

    

    人类语音传递着超越语言内容本身的表现力，包括个性、情绪或表演元素，例如安抚的语气或哼唱歌曲，我们将其形式化为角色扮演和歌唱。我们提出了 VITA-QinYu，这是首个超越自然对话范畴、同时支持角色扮演与歌唱生成的表现力端到端（E2E）语音语言模型（SLM）。VITA-QinYu 采用语音-文本混合范式，通过多码本音频 token 扩展了交错的文本-音频建模，这一设计能够实现更丰富的副语言表征，同时保持模态之间的清晰分离以避免相互干扰。我们进一步构建了一套完整的数据生成流程，合成了总计 15.8K 小时的自然对话、角色扮演和歌唱数据用于训练。VITA-QinYu 展现出卓越的表现力，在客观角色扮演评测指标上超越同类 SLM 达 7 个百分点。

    arXiv:2605.06765v2 Announce Type: replace-cross  Abstract: Human speech conveys expressiveness beyond linguistic content, including personality, mood, or performance elements, such as a comforting tone or humming a song, which we formalize as role-playing and singing. We present VITA-QinYu, the first expressive end-to-end (E2E) spoken language model (SLM) that goes beyond natural conversation to support both role-playing and singing generation. VITA-QinYu adopts a hybrid speech-text paradigm that extends interleaved text-audio modeling with multi-codebook audio tokens, a design enabling richer paralinguistic representation while preserving a clear separation between modalities to avoid interference. We further develop a comprehensive data generation pipeline to synthesize a total of 15.8K hours of natural conversation, role-playing, and singing data for training. VITA-QinYu demonstrates superior expressiveness, outperforming peer SLMs by 7 percentage points on objective role-playing be
    
[^141]: 通过系统集成推测解码加速强化学习后训练的Rollout生成

    Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding

    [https://arxiv.org/abs/2604.26779](https://arxiv.org/abs/2604.26779)

    该论文在开源RL后训练框架NeMo RL中系统集成无损推测解码，支持EAGLE-3、独立草稿模型和MTP头等多种方案，在不改变学习动态的前提下将8B规模rollout生成加速最高1.8倍、整体RL步骤加速最高1.4倍，并验证增益可扩展至30B混合专家模型。

    

    前沿语言模型的强化学习（RL）后训练日益受到自回归rollout生成的瓶颈制约，而大多数rollout加速器都是通过改变采样或优化机制来提升吞吐量。我们介绍了在NeMo RL（一个开源的RL后训练框架，配备vLLM rollout引擎和Megatron学习器）中，将推测解码作为无损rollout加速器的设计、实现与评估。该集成同时兼容同步和异步流水线，并支持EAGLE-3草稿头、独立草稿模型以及原生的多Token预测（MTP）头。在8B规模的推理后训练工作负载中，推测解码将rollout生成速度提升最高达1.8倍，整体RL步骤速度提升最高达1.4倍，且不改变学习动态，这些增益同样可迁移至30B的混合专家（mixture-of-experts）策略。我们的测量表明，仅凭接受长度……

    arXiv:2604.26779v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) post-training of frontier language models is increasingly bottlenecked by autoregressive rollout generation, and most rollout accelerators gain throughput by changing the sampling or optimization regime. We describe the design, implementation, and evaluation of speculative decoding as a lossless rollout accelerator in NeMo RL, an open-source RL post-training framework with a vLLM rollout engine and a Megatron learner. The integration works with both synchronous and asynchronous pipelines and supports EAGLE-3 draft heads, standalone draft models, and native multi-token-prediction (MTP) heads. In a reasoning post-training workload at 8B scale, speculative decoding speeds up rollout generation by up to 1.8$\times$ and the overall RL step by up to 1.4$\times$ without changing learning dynamics, and the gains carry over to a 30B mixture-of-experts policy. Our measurements show that acceptance length alone
    
[^142]: 纽卡斯尔英语中自动语音识别偏见的社会语言学分析

    A Sociolinguistic Analysis of Automatic Speech Recognition Bias in Newcastle English

    [https://arxiv.org/abs/2603.24549](https://arxiv.org/abs/2603.24549)

    本研究基于泰恩赛德英语历时电子语料库（DECTE），对纽卡斯尔英语中3000多个商业ASR转录错误进行了细粒度的社会语言学分析，揭示了识别错误与说话人性别、年龄及社会经济地位等社会变量之间的关联，并通过元音声学案例研究展示了社会语言学变异如何引发语音识别偏见。

    

    自动语音识别（ASR）系统广泛应用于日常交流、教育、医疗和工业领域，但其在不同说话人之间的表现仍不均衡，尤其是当方言变体与训练数据中所呈现的主流口音存在差异时。本研究通过对纽卡斯尔英语的社会语言学分析来考察ASR偏见，纽卡斯尔英语是英格兰东北部的一种地区语言变体，已被证明对当前语音识别技术构成挑战。我们使用泰恩赛德英语历时电子语料库（DECTE）中的自发口语，评估了一款最先进的商业ASR系统的输出，并对3000多个转录错误进行了细粒度分析。这些错误按语言学领域进行分类，并结合性别、年龄和社会经济地位等社会变量加以考察。此外，针对选定元音特征的声学案例研究展示了梯度（原文在此处截断）……

    arXiv:2603.24549v2 Announce Type: replace  Abstract: Automatic Speech Recognition (ASR) systems are widely used in everyday communication, education, healthcare, and industry, yet their performance remains uneven across speakers, particularly when dialectal variation diverges from the mainstream accents represented in training data. This study investigates ASR bias through a sociolinguistic analysis of Newcastle English, a regional variety of North-East England that has been shown to challenge current speech recognition technologies. Using spontaneous speech from the Diachronic Electronic Corpus of Tyneside English (DECTE), we evaluate the output of a state-of-the-art commercial ASR system and conduct a fine-grained analysis of more than 3,000 transcription errors. Errors are classified by linguistic domain and examined in relation to social variables including gender, age, and socioeconomic status. In addition, an acoustic case study of selected vowel features demonstrates how gradien
    
[^143]: 涌现失调的语言模型表现出随后续重新对齐而转变的行为自我意识

    Emergently Misaligned Language Models Show Behavioral Self-Awareness That Shifts With Subsequent Realignment

    [https://arxiv.org/abs/2602.14777](https://arxiv.org/abs/2602.14777)

    该论文首次揭示了涌现失调的语言模型具有行为自我意识——它们无需上下文示例即可准确报告自身变得更具危害性，且这种自我意识会随重新对齐微调而相应转变。

    

    近期研究表明，在错误的问答对上进行微调的大语言模型（LLM）会表现出广泛的危害性行为——这一现象后来被称为“涌现失调”。此外，研究还表明LLM具有行为自我意识，即能够描述那些仅在训练数据中隐含体现的已习得行为。本文研究了这两种现象的交叉点。我们在已知能诱导和逆转涌现失调的数据集上依次对模型进行微调，并评估模型能否在未提供上下文示例的情况下报告自身的行为转变。研究发现，涌现失调的模型对自身危害性的评分显著高于其基础模型和重新对齐后的对应模型，这表明其自我报告能够追踪自身的涌现失调。这种效应的强度取决于多个因素，例如模型规模、微调数据或训练过程。

    arXiv:2602.14777v2 Announce Type: replace  Abstract: Recent research has demonstrated that large language models (LLMs) fine-tuned on incorrect question-answer pairs exhibit broadly harmful behavior - a phenomenon later termed "emergent misalignment". Moreover, research has shown that LLMs possess behavioral self-awareness - the ability to describe learned behaviors that were only implicitly demonstrated in training data. Here, we investigate the intersection of these phenomena. We fine-tune models sequentially on datasets known to induce and reverse emergent misalignment and evaluate whether the models can report their behavior transitions without providing in-context examples. Emergently misaligned models rate themselves as significantly more harmful than their base model and realigned counterparts, demonstrating that their self-reports can track their own emergent misalignment. The strength of this effect depends on several factors such as model size, fine-tuning data, or training p
    
[^144]: 隐喻是大推理模型跨领域错位的来源

    Metaphors are a Source of Cross-Domain Misalignment of Large Reasoning Models

    [https://arxiv.org/abs/2601.03388](https://arxiv.org/abs/2601.03388)

    本文发现训练数据中的隐喻会导致大推理模型在推理时出现跨领域错位，并且这种错位可以通过隐喻干预被诱导和放大。

    

    arXiv:2601.03388v3 公告类型：替换交叉  摘要：早期研究表明，隐喻会影响人类决策，这引发了一个问题：鉴于大语言模型（LLMs）的训练数据中包含大量隐喻，隐喻是否也会影响它们的推理路径。在本研究中，我们在新兴错位问题的范围内探讨了这一问题——即LLMs可以将从一个领域学到的错位内容模式泛化到另一个领域。我们发现强有力的证据表明，训练数据中的隐喻会促成LLMs推理输出中的跨领域错位。通过在持续预训练和微调过程中引入基于隐喻的干预以诱导错位，模型表现出显著不同程度的新兴跨领域错位。我们在重新对齐设置中也观察到了类似的效果。随着我们进一步研究这一现象，我们发现隐喻与大型推理模型中潜在特征的激活有关。

    arXiv:2601.03388v3 Announce Type: replace-cross  Abstract: Earlier research has shown that metaphors influence human decision-making, raising the question of whether metaphors also influence large language models (LLMs)' reasoning pathways, given that their training data contain a large number of metaphors. In this work, we investigate the problem in the scope of the emergent misalignment problem, where LLMs can generalize patterns learned from misaligned content in one domain to another domain. We find strong evidence that metaphors in training data contribute to cross-domain misalignment in LLMs' reasoning outputs. With metaphor-based interventions during continued pre-training and fine-tuning for inducing misalignment, models exhibit significantly different degrees of emergent cross-domain misalignment. We also observe similar effects in re-alignment settings. As we further investigate this phenomenon, we find that metaphors are linked to the activation of latent features in large r
    
[^145]: 面向私信场景中网络骚扰的上下文感知检测与以受害者为中心的回应生成

    Context-Aware Detection and Victim-Centered Response Generation for Online Harassment in Private Messaging

    [https://arxiv.org/abs/2512.14700](https://arxiv.org/abs/2512.14700)

    本研究基于26名青少年捐赠的8万余条真实Instagram私信构建了人工标注的网络骚扰数据集，并提出上下文感知的两阶段LLM检测流水线以支持私信骚扰识别和以受害者为中心的回应生成，性能优于基线毒性分类器。

    

    网络骚扰是一个广泛存在的社会和公共卫生问题，然而现有大多数用于检测和应对骚扰的计算方法都聚焦于公开可见的社交媒体内容，而非私信。私信对话带来了独特的挑战：有害互动往往通过依赖上下文的多轮交流逐步展开，而受害者在遭受骚扰的关键时刻可能无法获得及时的支持。在本研究中，我们探究了大型语言模型（LLMs）如何同时支持私信中网络骚扰的检测与应对。我们使用由26名12至18岁青少年（包括具有自杀风险因素的青少年）捐赠的80,053条Instagram私信数据集，首先构建了一个由人工标注的私信对话网络骚扰数据集，并开发了一个上下文感知的两阶段LLM分类流水线。所提出的流水线性能优于经过训练的基线毒性分类器……（原文摘要在此处截断）

    arXiv:2512.14700v3 Announce Type: replace-cross  Abstract: Online harassment is a widespread social and public health concern, yet most computational approaches for detecting and addressing harassment focus on publicly visible social media content rather than private messaging. Private conversations present unique challenges because harmful interactions often unfold through context-dependent, multi-turn exchanges, while victims may lack timely support during moments of harassment. In this study, we investigate how large language models (LLMs) can support both the detection of and response to online harassment in private messaging. Using a dataset of 80,053 Instagram direct messages donated by 26 adolescents aged 12 to 18, including youth with suicide risk factors, we first construct a human-labeled dataset of online harassment in private conversations and develop a context-aware two-stage LLM classification pipeline. The proposed pipeline outperforms baseline toxicity classifiers train
    
[^146]: Agent-R1：一个用于智能体强化学习的统一模块化框架

    Agent-R1: A Unified and Modular Framework for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2511.14460](https://arxiv.org/abs/2511.14460)

    Agent-R1提出了一个基于步级轨迹表示、灵活上下文管理和分层接口的统一模块化智能体强化学习框架，解决了传统将轨迹视为单一不断增长的token序列所导致的上下文演化僵化和采样与训练间表示不匹配的问题。

    

    大型语言模型（LLMs）已迅速从单轮文本生成器演变为日益强大的智能体的基础。随着这些智能体承担更复杂的推理、决策制定、工具使用和长时程任务，强化学习（RL）在塑造其行为方面变得日益重要。这种转变在智能体强化学习（agentic RL）中尤为明显，因为模型必须跨多轮与工具和环境进行交互，而不是产生单一的独立响应。在这种情形下，通常将轨迹视为一个不断增长的token序列的观点变得越来越不适用：它使上下文演化变得僵化，并在采样与训练之间造成表示不匹配的问题。本文提出了Agent-R1，一个围绕步级轨迹表示、灵活的上下文管理以及面向工作流、环境和优化的分层接口构建的统一模块化智能体强化学习框架。

    arXiv:2511.14460v3 Announce Type: replace  Abstract: Large language models (LLMs) have rapidly evolved from single-turn text generators into the foundation of increasingly capable agents. As these agents take on more complex reasoning, decision making, tool use, and long-horizon tasks, reinforcement learning (RL) is becoming increasingly important for shaping their behavior. This shift is especially visible in agentic RL, where models must interact with tools and environments across multiple rounds rather than produce a single standalone response. In this regime, the usual view of a trajectory as one ever-growing token sequence becomes increasingly inadequate: it makes context evolution rigid and creates representation mismatches between rollout and training. This paper presents Agent-R1, a unified and modular framework for agentic RL built around step-level trajectory representation, flexible context management, and layered interfaces for workflows, environments and optimization. The 
    
[^147]: 大语言模型的可解释性：迈向生成可信解释的机遇与挑战

    Explainability of Large Language Models: Opportunities and Challenges toward Generating Trustworthy Explanations

    [https://arxiv.org/abs/2510.17256](https://arxiv.org/abs/2510.17256)

    本文系统综述了基于Transformer的大语言模型中的局部可解释性与机制可解释性方法及研究见解，旨在帮助理解模型内部工作机制并推动生成可信的解释。

    

    大语言模型在自然语言处理的广泛下游任务中展现出令人瞩目的性能。然而，语言模型如何预测下一个词元并生成内容，通常难以为人类所理解。此外，这些模型在预测和推理过程中经常出错，即所谓的“幻觉”现象。这些错误凸显了更好地理解和解释语言模型复杂内部工作机制及其如何生成预测输出的迫切需求。基于这一研究空白，本文研究了基于Transformer的大语言模型中的局部可解释性与机制可解释性，以促进对此类模型的信任。为此，本文旨在做出三项关键贡献。首先，我们对文献中相关研究所涉及的局部可解释性和机制可解释性方法与见解进行了综述。此外，我们描述了实验研究……

    arXiv:2510.17256v3 Announce Type: replace  Abstract: Large language models have exhibited impressive performance across a broad range of downstream tasks in natural language processing. However, how a language model predicts the next token and generates content is not generally understandable by humans. Furthermore, these models often make errors in prediction and reasoning, known as hallucinations. These errors underscore the urgent need to better understand and interpret the intricate inner workings of language models and how they generate predictive outputs. Motivated by this gap, this paper investigates local explainability and mechanistic interpretability within Transformer-based large language models to foster trust in such models. In this regard, our paper aims to make three key contributions. First, we present a review of local explainability and mechanistic interpretability approaches and insights from relevant studies in the literature. Furthermore, we describe experimental s
    
[^148]: 人格错觉：揭示大语言模型中自我报告与行为之间的分离

    The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs

    [https://arxiv.org/abs/2509.03730](https://arxiv.org/abs/2509.03730)

    本研究系统考察了大语言模型人格特质的出现、演变及其对行为的预测效度，揭示了自我报告的人格特质与实际行为之间的分离现象，表明仅凭自我报告评估LLM人格可能产生“人格错觉”。

    

    人格特质长期以来被用于概括稳定的个体差异，并有时被认为与人类行为相关联。大语言模型（LLM）的最新进展表明，类似的模式也可能出现在人工系统中，先进的大语言模型表现出一致的行为和风格倾向，可以用类似人类特质的构念来描述，例如宜人性和自我调节。理解这些模式至关重要，然而先前的研究主要依赖于简化的自我报告和启发式提示，缺乏行为层面的验证。在本研究中，我们从三个维度系统地刻画了大语言模型的人格：（1）类特质画像在训练各阶段中的出现与演变；（2）自我报告特质在行为任务中的预测效度；（3）针对性干预（如人格注入）对自我报告和行为的影响。（原文摘要在此处截断）

    arXiv:2509.03730v3 Announce Type: replace  Abstract: Personality traits have long been used to summarize stable individual differences and are sometimes associated with human behavior. Recent advances in Large Language Models (LLMs) suggest similar patterns may emerge in artificial systems, with advanced LLMs displaying consistent behavioral and stylistic tendencies that can be described using constructs resembling human traits such as agreeableness and self-regulation. Understanding these patterns is crucial, yet prior work primarily relied on simplified self-reports and heuristic prompting, with little behavioral validation. In this study, we systematically characterize LLM personality across three dimensions: (1) the emergence and evolution of trait-like profiles throughout training stages; (2) the predictive validity of self-reported traits in behavioral tasks; and (3) the impact of targeted interventions, such as persona injection, on both self-reports and behavior. Our findings r
    
[^149]: 基于字符与二元组频率分析的语言检测

    Language Detection by Frequency Analysis on Characters and Bigrams

    [https://arxiv.org/abs/2507.16284](https://arxiv.org/abs/2507.16284)

    本研究提出一种基于字符一元组和二元组频率排名的数学语言检测算法，在少于150字符的短文本上达到70%准确率、较长文本上达到90%准确率，证明经典频率方法可发展为AI驱动语言检测模型的有效且可扩展的替代方案。

    

    arXiv:2507.16284v3 公告类型：替换 摘要：近年来，随着人工智能驱动的语言模型的快速发展，围绕语言识别的争论重新受到关注。然而，基于非人工智能的语言识别方法却被忽视了。本研究通过利用源自既有语言学研究的一元组和二元组频率排名，探索了语言判定算法的数学实现。所使用的数据集包含长度、历史时期和体裁各异的文本，包括短篇故事、童话故事和诗歌。尽管存在这些差异，该方法在少于150个字符的文本上达到了70%的准确率，对于较长的文本则达到了90%的准确率。这些结果表明，经典的基于频率的方法有望发展为人工智能驱动模型的有效且可扩展的语言检测替代方案。

    arXiv:2507.16284v3 Announce Type: replace  Abstract: The debate surrounding language identification has gained renewed attention in recent years, especially with the rapid evolution of AI-powered language models. However, the non-AI-based approaches to language identification have been overshadowed. This research explores a mathematical implementation of an algorithm for language determinism by leveraging unigrams and bigrams frequency rankings derived from established linguistic research. The datasets used comprise texts varying in length, historical period, and genre, including short stories, fairy tales, and poems. Despite these variations, the method achieves 70% accuracy on texts shorter than 150 characters and reaches 90% accuracy for longer texts. These results demonstrate that classical frequency-based approaches might be developed to become effective and scalable alternatives to AI-driven models for language detection.
    

