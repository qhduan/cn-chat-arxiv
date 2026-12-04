# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Linear? Representation? Hypothesis?](https://arxiv.org/abs/2612.06321) | 该论文提出了一个将线性表征假设（LRH）中关于“线性”与“表征”的各种隐含主张组织为七个类别并定义评估标准的框架，表明证据广泛支持线性可解码性，但几何、迁移与行为控制方面的结论并不一致，并通过数字表征实验说明“可解码”并不必然意味着“可迁移”或“可干预”。 |
| [^2] | [Learning to Learn Experiential Knowledge](https://arxiv.org/abs/2612.06319) | 提出NoteTaker方法，通过两阶段训练（监督微调+强化学习）让模型学会将先前的任务经验提炼为可复用的笔记本知识，从而显著提升模型在后续任务上的表现。 |
| [^3] | [PLAIDEval: A Prompt-Level Axis-controlled Instruction Dataset for Instruction Following with Uniform Evaluation Verifiers](https://arxiv.org/abs/2612.06258) | 提出了带有统一评估验证器的提示级轴控指令遵循基准PLAIDEval，包含1,450条指令并覆盖基础、推理、上下文学习、智能体和不可解五个维度，揭示出前沿模型在严格评估下得分仅0.37，远低于现有宽松基准上的0.70-0.95。 |
| [^4] | [Rethinking Text Simplification Evaluation as Preference Learning](https://arxiv.org/abs/2612.06254) | 本文将文本简化评估重新定义为偏好学习问题，提出无需参考文本的SIMPLE指标，该指标联合预测可解释的质量分数及其不确定性，在多个基准上超越以往指标并与人类判断最为一致。 |
| [^5] | [Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs](https://arxiv.org/abs/2612.06243) | 本文揭示了为大语言模型添加水印会显著削弱不确定性量化方法的性能——在SynthID和GumbelSoft下，基于词元概率和自洽性的评分器平均AUROC分别下降0.05–0.09和0.10–0.15。 |
| [^6] | [Path Grammars: Separating Surface Order from Structure in Incremental Syntax](https://arxiv.org/abs/2612.06231) | 本文提出路径文法这一新型重写系统，通过栈控制的路径从左到右遍历短语结构树并按表层顺序输出词语，从而在保持上下文无关性与立方时间识别效率的同时实现了表层顺序与句法结构的分离，并可通过斜杠类别扩展至弱上下文敏感能力。 |
| [^7] | [On the use and limitations of large language models in historical scholarship](https://arxiv.org/abs/2612.06215) | 本文系统分析了大语言模型应用于历史研究时的五大局限（幻觉、时间敏感性缺失、信息当代主义与英语中心主义、对齐与内容审核、不透明性），并通过民主德国记忆话语的案例研究证明了其在命名实体识别任务上的价值，倡导批判性、分用途审慎使用大语言模型。 |
| [^8] | [What a Full Patch Can Tell Us About a Sparse Transcoder: Native readout responses from local slopes to donor replacement](https://arxiv.org/abs/2612.06206) | 该论文系统评估了稀疏转码器预测激活补丁效果的能力，发现其在小幅编辑和供体端点处优于泰勒一阶近似，但原生雅可比矩阵的四点评估（IG4）在所有测量的单元中误差更低，表明原生模型计算在预测补丁响应方面更为可靠。 |
| [^9] | [DarijaEEG: An EEG Corpus of Imagined and Articulated Speech in Moroccan Darija, with a Reproducible Decoding Benchmark](https://arxiv.org/abs/2612.06184) | 该论文发布了首个摩洛哥达里贾语想象语音与发音语音脑电语料库DarijaEEG，并提供了包含预定义跨会话划分、可检测性上限报告及多种模型参考结果的可复现解码基准。 |
| [^10] | [Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests](https://arxiv.org/abs/2612.06172) | 研究基于 769 万个 GitHub 拉取请求发现，AI 编程智能体 PR 中的表情符号大多来自工具模板而非其自身写作风格——去除模板后仅 8.4% 的 PR 仍含表情符号——因此表情符号“指纹”反映的是工具的签名而非智能体的风格。 |
| [^11] | [NetHack+: A Configurable Environment for Long-Horizon Agent Research](https://arxiv.org/abs/2612.06161) | NetHack+ 通过重构 NLE 打造了一个支持状态保存恢复、可配置游戏机制和 LLM 智能体框架集成的升级版 NetHack 环境，提供 17 种难度设置与 2.1 倍吞吐量，并引入 BAL_min 指标以奖励均衡的探索进展，为长时程智能体研究提供了关键基础设施。 |
| [^12] | [USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education](https://arxiv.org/abs/2612.06141) | 本文提出了USC AIHub——一个基于四块H100 GPU、集成开源工具栈的大学自托管共享生成式AI平台，并通过学术问答、智能体编程、RAG和多模态图像理解四类工作负载的实证基准测试，系统表征了其在高等教育场景下的性能表现。 |
| [^13] | [Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts](https://arxiv.org/abs/2612.06122) | 提出Drift Monitor方法，通过微调3.35B开源模型从外部监控廉价智能体会话的漂移程度并给出0-100评分，仅在超过阈值时才调用更强的模型介入，将漂移检测AUROC从0.552提升至0.960，同时把对正常步骤的误报率从100%降至5.4%。 |
| [^14] | [Emergent Symbols or Reasoning Shortcuts?](https://arxiv.org/abs/2612.06114) | 该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。 |
| [^15] | [HealthOpsBench: Administrative Work in Outpatient Neurology](https://arxiv.org/abs/2612.06078) | 本文推出HealthOpsBench基准，基于真实门诊神经科记录构建了40项行政任务（事先授权、理赔决定、转诊接收），评估显示即使是最好的前沿模型Gemini 4 Neon的综合完成率也仅为46.7%，表明智能体在医疗行政工作中仍有很大提升空间。 |
| [^16] | [Multilingual classification across the Alzheimer's disease continuum comparing linguistic features with fine-tuned language models](https://arxiv.org/abs/2612.06063) | 该研究汇集英语、中文和希腊语共1,019份图片描述转录文本，在健康对照、轻度认知障碍与可能阿尔茨海默病的三组分类任务中，比较了特征型机器学习与多语言预训练模型的常规微调和提示微调，发现基于提示微调的多语言BERT表现最佳（宏F1达0.705）。 |
| [^17] | [Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs](https://arxiv.org/abs/2612.06029) | 提出GRID，一种无需训练的采样器，利用无参数的有效电阻度量聚合被掩码位置之间的直接和间接路径，突破现有方法仅考虑单跳关系的局限，提升掩码扩散大语言模型的解码质量，并引入Dep-Bench基准来评估采样器在多跳图结构上的性能。 |
| [^18] | [Towards Training Your Language Flow Model from Scratch](https://arxiv.org/abs/2612.06003) | 该论文提出了从零训练语言流模型的可扩展方案，其训练的8B模型FLUNG在数学推理、代码生成和指令遵循上可与开源离散扩散基线相竞争，且在并行解码下保持质量并能蒸馏加速高达13倍。 |
| [^19] | [RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably](https://arxiv.org/abs/2612.06002) | RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。 |
| [^20] | [Testing a Safety-Critical Matching Component of an LLM-Based Simulated Patient: Blind Test Sets, Overfitted Cut-offs and a Cascade](https://arxiv.org/abs/2612.05991) | 该论文提出了一种基于规格说明而非代码构建盲测集的方法，用于测试大语言模型模拟精神科病人中安全关键的匹配组件，成功暴露了可能导致病人否认自杀相关信息的匹配缺陷。 |
| [^21] | [Resume optimization with large language models disrupts candidate rankings in recruitment](https://arxiv.org/abs/2612.05930) | 该研究首次揭示了求职者用大语言模型批量改写简历会虚高简历与职位的匹配度、使竞争简历趋同，从而扰乱基于算法筛选的候选人排名。 |
| [^22] | [How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B](https://arxiv.org/abs/2612.05890) | 本文通过预注册实验复现检验发现，未编辑的 Qwen3.5-0.8B 在默认关闭思考模式下即可挽回所谓“免训练权重编辑”所宣称准确率提升的 82%，且关闭思考时编辑与否统计上无显著差异，说明该编辑收益很大程度依赖于开启思考模式带来的额外推理开销。 |
| [^23] | [Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support](https://arxiv.org/abs/2612.05874) | Cutivis是首个专为皮肤科设计的多模态决策模型，通过对皮肤病照片的封闭式问答在单次前向传播中输出答案及其置信度，在准确率和校准性能上均达到最优。 |
| [^24] | [The Erasure Index: Your Model Still Remembers What It Unlearned](https://arxiv.org/abs/2612.05870) | 论文提出“擦除指数”（EI）指标，通过测量重新学习已遗忘知识的成本，证明当前的大模型遗忘方法实际上只是隐藏而非真正移除了模型中的知识。 |
| [^25] | [TurnBench (v1) Can Be Solved Without Predicting Turn-Taking: Lessons for Turn-Taking Benchmarks](https://arxiv.org/abs/2612.05869) | 该论文揭示了 TurnBench 基准评分方式的重大缺陷：简单的因果语音活动规则无需预测话轮转换就能获得接近满分的成绩，其更严格的事件式变体仍存在正负例过滤不对称的问题，作者据此提出了改进评分方案。 |
| [^26] | [Large Language Models for Computational Social Science](https://arxiv.org/abs/2612.05848) | 大语言模型正以研究对象、助手、合作者和评估者四种角色变革计算社会科学，加速科学发现并催生新的方法论范式，但仍面临因果推断困难、伦理风险及再现社会复杂性能力未经验证等关键挑战。 |
| [^27] | [Vocabulary Adaptation for Modeling Cross-Lingual Transfer in Second Language Models](https://arxiv.org/abs/2612.05816) | 本研究发现在第一语言习得完成之后再引入双语词表，比以往在训练前采用共享双语词表的做法更能有效捕捉第二语言模型中的跨语言迁移效应。 |
| [^28] | [Words or Contexts? What Word-Level Labels Built from Surprisal Trajectories Measure](https://arxiv.org/abs/2612.05791) | 该论文揭示了基于语言模型训练中词语惊奇度轨迹构建的词级标签（如斜率、最终水平或类别）主要反映的是所采样的语境而非词语本身的特性，并建议在解释词间差异前应报告词间信度、分别呈现词特定与语境特定成分，并检验类别标签在不同语境抽样下的一致性。 |
| [^29] | [VALAA: Learning When to Trust Annotations in LLM-based Active Learning for Information Extraction](https://arxiv.org/abs/2612.05780) | VALAA框架通过学习何时信任LLM生成的标注来选择信息丰富且可靠的样本并缓解标签噪声，在命名实体识别和事件检测任务的大规模评估中超越了以往基于LLM的主动学习框架。 |
| [^30] | [CommonsWire: A Maintained, Rights-Checked Corpus of Openly Licensed News in 50 Languages](https://arxiv.org/abs/2612.05772) | CommonsWire是一个涵盖50种语言、共297,287篇文章的开放许可新闻全文语料库，通过逐条记录许可信息与署名要求、并依据四点规则核查来源，系统性地解决了大规模收集开放新闻时的版权核验与署名合规问题。 |
| [^31] | [Second Opinions or Echoes? Measuring Shared Errors Across LLM Peer Review Stages](https://arxiv.org/abs/2612.05742) | 八个来自不同模型家族的大语言模型审稿人集体评分能力仅相当于2.4-3.0名人类审稿人，它们之间存在高度相关的共同错误，且这种共同错误在同行评审的各个阶段持续存在。 |
| [^32] | [Enhanced Two-Phase Membership Inference Attacks on Large Language Models](https://arxiv.org/abs/2612.05728) | 提出增强型两阶段成员推断攻击方法ETP-MIA，证明即使对短文本也能可靠检测大语言模型的训练数据记忆，并成功审计出LLaMA3-70B预训练数据中包含受版权保护的书籍。 |
| [^33] | [SensiDiff: Distilling Structured Text Comparison into Encoder Models](https://arxiv.org/abs/2612.05725) | 本文提出SensiDiff方法，通过“蒸馏加领域内微调”的两阶段训练，将LLM标注跨语言文本差异的能力压缩到编码器模型中，使最佳编码器达到教师LLM 86%-96%的准确度并具备跨语言迁移能力。 |
| [^34] | [ARISE: Understanding Failure Modes and Improving the Performance of RLT in Practice](https://arxiv.org/abs/2612.05720) | 该论文分析了RLT在实践中出现的失效模式（如Critic黑客攻击和失败的能力继承），并提出ARISE训练方案来防止这些失效，从而将性能提升至超越RLT原有水平。 |
| [^35] | [A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement](https://arxiv.org/abs/2612.05702) | 本综述系统梳理了2025年至2026年间的55篇文献，从失败分类、失败归因、系统增强与优化、轨迹监控分析工具以及数据集基准五个维度总结了LLM智能体轨迹分析领域从简单提示到因果推断与动态干预的演进，并指出步骤级归因准确性与基准测试仍存在不足。 |
| [^36] | [Same Request, Another Script, Opposite Verdicts: LLM Safety Judges on Script-Swapped Jailbreaks](https://arxiv.org/abs/2612.05682) | 该研究通过将八种印度语言的 400 个有害越狱请求进行文字置换并交由多个 LLM 评判者打分，发现即使使用相同评分标准，不同评判者也会得出方向相反的结论（Qwen3-235B 判定安全性下降 10.1 分而 Gemma-4-31B 判定上升 4.5 分），揭示了现有安全评估机制在文字置换越狱面前的严重不可靠性。 |
| [^37] | [Guar\'a 0.8B: A Small Language Model for Brazilian Contexts](https://arxiv.org/abs/2612.05680) | 研究者通过对Qwen3.5 0.8B Base进行持续预训练与指令微调，构建了面向巴西语境的小型语言模型Guará 0.8B，该模型在ENEM、OAB考试和葡萄牙语情感分析等任务中达到了同类紧凑模型中的最佳表现。 |
| [^38] | [Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?](https://arxiv.org/abs/2612.05675) | 该论文提出 Dream-Folding-Bench 基准，首次系统评估 12 个前沿编程智能体在不借助辅助神经网络条件下从氨基酸序列预测蛋白质全原子三维结构的能力，最佳智能体 Fable 5.2 在开卷设置下达到平均 GDT_TS 56.9。 |
| [^39] | [Beyond the Drafting Boundary: Bi-Grained Self-Speculative Decoding via Verifier-Aligned Draft Subnets](https://arxiv.org/abs/2612.05672) | 该论文提出免训练的双粒度自推测解码框架Bi-SSD，通过在不变的目标模型内搜索块级与MLP通道级两个粒度上与验证器对齐的草稿子网络，实现草稿侧计算的细粒度优化，从而提升自回归解码效率。 |
| [^40] | [Heard but Not Spoken: Locating and Mitigating the Paralinguistic Bottleneck in Spoken Language Models with Warning-Elicited Preference Training](https://arxiv.org/abs/2612.05670) | 该论文定位了口语语言模型的副语言瓶颈——副语言信息虽可被模型感知，却无法有效引导回复决策与语音实现——并提出警示诱导直接偏好优化方法，利用模型自身生成的回复作为偏好监督，无需额外引导即可实现具备副语言感知能力的单次语音回复生成。 |
| [^41] | [A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt](https://arxiv.org/abs/2612.05667) | 本研究首次对生成式AI聊天机器人服务的robots.txt合规性开展受控蜜罐审计——通过部署24个带有四种同意信号设置的合成科研人员主页并每日探测120天——揭示了各服务商在训练、索引与检索等不同管道间遵守同意信号的不一致与违规现象。 |
| [^42] | [E2Mem: Learning to Evolve Agentic Memory Efficiently via Reasoning within Semantic Boundaries](https://arxiv.org/abs/2612.05645) | 提出E2Mem，一种通过语义边界划分与推理驱动构建实现智能体记忆高效演化的新范式，解决了现有RL记忆智能体中记忆碎片化与冗余的关键问题。 |
| [^43] | [SoK: Understanding the Gap Between Jailbreak Evaluation Scores and Attack Effectiveness](https://arxiv.org/abs/2612.05583) | 该论文系统梳理了100篇越狱攻击评估研究并构建统一评估框架，揭示了现有评估器因评判标准不完整且易受无关文本变化干扰而高估攻击效果，导致评估分数与真实攻击有效性之间存在差距。 |
| [^44] | [Do Fandoms Have a Voice? Tracing Stylistic Conventions Across Fan Communities and Genre Norms](https://arxiv.org/abs/2612.05528) | 该论文通过对同人小说的风格与语义分析，揭示了不同同人社区会形成各自独特且稳定的集体“作者声音”——个人粉丝的写作风格共同塑造了社区文风，且题材规范（如成熟度分级）也会影响同人小说的语言风格。 |
| [^45] | [PharmkGPT A KG Enhanced RAG Framework for Reliable Biomedical Question Answering in Alzheimer's and Delirium](https://arxiv.org/abs/2612.05509) | PharmkGPT是一个知识图谱增强的RAG框架，通过从28万余篇PubMed摘要构建包含6万余实体和140余万关系的领域知识图谱，在阿尔茨海默病和谵妄的生物医学问答上达到95.62%的准确率，显著超越最强RAG基线HippoRAG2。 |
| [^46] | [VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training](https://arxiv.org/abs/2612.05507) | VAI-1.3通过涵盖持续预训练、两阶段监督微调、可验证奖励强化学习和在策略蒸馏的端到端后训练流程，在不损害推理、编程、多语言与智能体能力的前提下，将前沿规模基座模型改造成具备深厚越南语知识的自主越南语大语言模型。 |
| [^47] | [Language Model Circuits Use Fewer Neurons at Higher Learning Rates](https://arxiv.org/abs/2612.05505) | 更高的学习率会使语言模型电路更小——完成语法任务所需的必要且充分的MLP神经元数量大致与学习率成反比，在1.53亿参数模型中学习率提高16倍使每条规则所需神经元从154个降至6个，且在达到相同损失时更高的学习率仍给出小2.7倍的电路。 |
| [^48] | [Learning to Understand In-Group Language through Simulation](https://arxiv.org/abs/2612.05492) | 本研究提出基于指令和基于语言游戏两种模拟方法来合成群体特定的词汇创新数据，并证明用这些模拟数据微调大语言模型可以显著提升其对网络社区群体内部语言的理解能力。 |
| [^49] | [Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling](https://arxiv.org/abs/2612.05460) | 提出 LaLanD 模型，将吸收掩码扩散与双向 RWKV-7 线性注意力循环相结合，以线性成本实现长上下文语言建模，并在相同训练词元预算下取得优于全注意力扩散模型 MDLM 和 DiffuMamba 的困惑度表现。 |
| [^50] | [Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks](https://arxiv.org/abs/2612.05418) | 提出双层协同进化框架BISCUIT，通过让候选解与自然语言评分标准共同进化，突破“评分标准天花板”，从而提升LLM进化搜索在不可验证开放性任务上的求解质量。 |
| [^51] | [SparseCheck: Sublinear Verification and Targeted Repair for Long Language-Model Reasoning Traces](https://arxiv.org/abs/2612.05417) | SparseCheck是一种推理时算法，利用序贯概率比检验对长推理轨迹实现次线性复杂度的稀疏错误验证与局部修复，将验证器调用次数从T次降至O(k log(T/k))次，并可证明以至少1-δ的概率精确定位错误。 |
| [^52] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^53] | [When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents](https://arxiv.org/abs/2612.05412) | 该论文揭示了多模态游戏智能体中少数晚层Softmax注意力头导致过时动作压倒当前视觉的“复制”现象，并通过通道掩码反事实损失训练的LoRA适配器有效抑制了这一问题。 |
| [^54] | [Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech](https://arxiv.org/abs/2612.05410) | 提出Caesura模型，先在约96,000小时无转录的会话语音上对515M语音语言模型进行无文本预训练以学习自然的对话说话习惯，再在7,053小时带转录语音上微调使其学会朗读，从而生成更自然、更贴近真人对话的语音。 |
| [^55] | [What Do Code Judges Add Beyond Public Tests and Generator Priors?](https://arxiv.org/abs/2612.05399) | 该研究通过固定候选程序池、仅更换选择器的对照实验，量化了语言模型评审器在公开测试与生成器先验之外的增益：DeepSeek评审可将隐藏测试上的接受率从约74%提升至78%，并在正确与错误程序混杂时以87%-97%的准确率选中正确程序，远高于均匀随机选择的56%-67%。 |
| [^56] | [Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders](https://arxiv.org/abs/2612.05382) | 本研究评估了在资源受限的医院环境中，利用本地大语言模型与微调的ModernBERT编码器对德语胸部CT报告进行隐私保护分类，并通过英语外部数据验证了其跨语言泛化能力。 |
| [^57] | [EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants](https://arxiv.org/abs/2612.05380) | 提出了EchoMem基准，包含1,309个实例（对话历史长达193K token），基于调节焦点理论将隐式关联分为约束导向与优化导向两类九个子类型，并通过端到端评分与分阶段指标全面评估长期对话助手处理隐式关联的能力。 |
| [^58] | [SemCDCL: Conflict-Driven Semantic Backjumping for Efficient Language Model Reasoning](https://arxiv.org/abs/2612.05374) | SemCDCL通过让每个推理步骤声明其依赖关系，在验证失败时提取最小冲突集、学习禁止语义等价组合的nogood并回跳到相关决策，从而将语言模型推理转化为依赖感知的搜索，大幅减少决策扩展次数（最高3.12倍）。 |
| [^59] | [Counterexample-Aware Influence Routing for Budgeted LLM Reasoning](https://arxiv.org/abs/2612.05356) | CAIR将LLM的推理草稿表示为命题图，通过生成有针对性的反例探测来验证关键命题，并以贪心方式分配有限验证预算以最大化预期误差减少，同时享有(1-1/e)的次模近似保证。 |
| [^60] | [CETaD: Contradiction Extraction from Textual Data using Siamese Network Embeddings](https://arxiv.org/abs/2612.05348) | 本文提出CETaD方法，通过在NLI数据集上训练孪生网络对语料库句子进行嵌入，并在嵌入空间中通过与代表性点比较，高效地从大型文本语料库中抽取矛盾句子对，检索结果的矛盾准确率超过85%。 |
| [^61] | [Perdura: The Model Decides, the Runtime Keeps State](https://arxiv.org/abs/2612.05288) | Perdura 提出“模型决策、运行时管状态”的分工理念，将任务状态实现为运行中程序的状态并向模型展示其投影，在八个模型-基准组合中的七个达到得分-成本 Pareto 前沿，节省 11-38% 成本并支持任务中断后恢复。 |
| [^62] | [Thoughtful Prediction for Data-Efficient Pretraining](https://arxiv.org/abs/2612.05253) | 提出TRIP（深思强化预训练）方法，通过先用持续预训练热启动文本预测奖励模型，稳定地将思维链推理引入预训练过程，从而提升语言模型预训练的数据效率。 |
| [^63] | [CurveK: Throughput-Curve Estimation for Batched Speculative Decoding](https://arxiv.org/abs/2612.05252) | 提出CurveK方法，将批量投机解码中的动态草稿长度选择形式化为估计候选草稿长度上的批量吞吐量曲线并选取其峰值，从而克服现有臂级奖励、草稿侧统计等信号粗糙、无法直接反映各草稿位置接受率变化的局限。 |
| [^64] | [Adaptive Synchronous Text Stream Refinement via Monotonic Latency-Aware Training](https://arxiv.org/abs/2612.05245) | 该论文提出了一个基于单调延迟感知训练的端到端seq2seq框架，通过自适应短语对齐混合训练来解决流式文本后处理中的累积性损坏、解码器错位和幻觉问题。 |
| [^65] | [Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness](https://arxiv.org/abs/2612.05236) | 该论文在五个模拟工具使用领域上比较了五种决策策略（直接提示、谨慎提示、自我审查、始终验证、检查清单加规则），发现“检查清单加规则”方法的效果因模型规模而异——对小型模型（3B/7B）反而增加不安全行为，对更大模型则有所改善，并强调智能体需通过时间戳或事件日志判断已过期证据的有效性。 |
| [^66] | [MedScope: Structured Clinical Optimization through Preference Estimation](https://arxiv.org/abs/2612.05235) | MedScope通过将偏好监督精准定位到医疗回复中缺失的关键可操作属性（如诊断检查、转诊、规避建议），结合槽位加权监督与缺口定位损失，在骨科病例测试集上的覆盖度评分显著优于DPO和SparsePO。 |
| [^67] | [Global Patterns of English: Accent Variation and Language Relationships in Self-Supervised Speech Representations](https://arxiv.org/abs/2612.05214) | 该研究发现自监督语音模型中间Transformer层所编码的第二语言英语口音表征，其成对距离与说话者母语之间的地理、遗传和词汇距离显著相关，表明口音变化蕴含着反映全球语言关系结构的模式。 |
| [^68] | [DECoR: Boosting Coding LLMs Through Disciplined and Scalable Code Pre-Training Data Comment Rewriting](https://arxiv.org/abs/2612.05203) | DECoR 提出利用强化学习训练 1.5B 参数的注释重写器，为代码预训练语料自动补充高质量结构化注释，生成约 52B 词元的注释丰富数据，从而提升从零训练的编码大语言模型性能。 |
| [^69] | [Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English](https://arxiv.org/abs/2612.05198) | Paxa PoopeyASR是一个仅50.5M参数的泰英双语语音识别器，创新性地采用按音节计算的架构（浅层编码器每秒50帧预测音素和音节边界，深层编码器每音节仅运行约4.4次），并通过从Qwen3-ASR音频编码器蒸馏知识，在泰语公开基准上取得了开放模型中最低的加权字符错误率13.33。 |
| [^70] | [Placement Matters: Retention-Aware Frequency-Support Windows for Fourier-Domain Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2612.05180) | 该论文发现在傅里叶域参数高效微调中可学习频率系数的放置位置至关重要，并提出将系数限制在围绕可配置中心频率的保留感知频率支持窗口内，以减少预训练行为的退化。 |
| [^71] | [SQLConsensus: Confidence Estimation in Text-to-SQL from Structural and Execution Agreement](https://arxiv.org/abs/2612.05176) | 本文提出SQLConsensus，通过同时度量生成查询之间的结构一致性与执行结果一致性来估计Text-to-SQL的置信度，克服了现有方法仅依赖单一维度一致性导致错误查询被误判为可靠的局限。 |
| [^72] | [Lookahead Bias in Large Language Models: Measurement and Mitigation](https://arxiv.org/abs/2612.05165) | 该论文综述了消除大语言模型在金融研究中前瞻偏差的两种互补策略——通过实体中性化对文本匿名化，以及使用时间一致性语言模型进行训练，并以新闻预测股票回报为例加以说明。 |
| [^73] | [Training-Free Improvement with Translation-Instruction Soft-Token Injection for Indonesian Retrieval Augmented Generation](https://arxiv.org/abs/2612.05132) | 提出一种免训练方法，通过将自然语言翻译指令压缩为单个软令牌并注入模型输入，无需任何参数更新即可提升印尼语文本嵌入质量与检索性能。 |
| [^74] | [Mem-$\infty$: Test-time Evolving Memory Embedding Models](https://arxiv.org/abs/2612.05129) | Mem-∞ 提出了一系列记忆嵌入模型，通过演化的情景状态与低秩耦合机制端到端地实现记忆的形成、修订、保留与回忆，以取代传统手工设计的记忆脚手架。 |
| [^75] | [MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures](https://arxiv.org/abs/2612.05121) | 该论文提出 MMSearchArt——一个统一的多模态深度研究智能体，通过视觉在环的数据合成框架生成可扩展的合成任务混合，培养视觉定位、跨模态证据检索和证据组织三大可泛化研究能力，以应对异构信息需求和特定任务要求。 |
| [^76] | [From Intervention to Skill: Evolving Small--large Language Model Collaboration](https://arxiv.org/abs/2612.05100) | 提出 I2S 框架，将经过执行验证的大模型干预转化为可跨任务复用并随新证据持续演进的技能，使小模型的有效策略在两个模型均保持固定的情况下不断提升，从而实现小-大语言模型协作的持续演进。 |
| [^77] | [A dataset of scheduled railway and ferry services from Japan's 1925 national timetable](https://arxiv.org/abs/2612.05050) | 本文通过人机协作方式，将日本1925年4月全国时刻表中的铁路、有轨电车和轮渡服务数字化为包含约10,000个定期班次、可完整溯源的标准化GTFS数据集Japan1925-GTFS。 |
| [^78] | [Romanized Hindi Reveals a Model-Dependent Safety Asymmetry in Open-Weight Language Models](https://arxiv.org/abs/2612.05046) | 该研究构建了504对语义匹配的英语与罗马化印地语有害提示对，发现Qwen3-30B对罗马化印地语有害请求的拒绝协助率（22.8%）远低于英语（65.9%），差距达43.1个百分点，揭示了开放权重语言模型中因模型而异的多语言安全不对称性。 |
| [^79] | [MuddleBench: Benchmarking LLM Agents Across Surface Ambiguity and Information Completeness](https://arxiv.org/abs/2612.05041) | 提出了MuddleBench基准，通过2×2设计在5,383个条目上独立操控表面模糊性与信息完整性两个属性，发现LLM智能体的澄清提问决策对表面模糊性不敏感，但在信息缺失时常常不提问就贸然行动。 |
| [^80] | [Beyond Refusal: Auditing Internal Representations After Safety Fine-Tuning in Romanized Hindi](https://arxiv.org/abs/2612.05012) | 本文通过对照实验证明，用于检测语言模型“隐藏服从意愿”的内部探针实际上反映的是请求本身而非模型意图，且其结果可跨模型迁移，表明此类内部表征安全审计方法的可靠性存疑。 |
| [^81] | [Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning](https://arxiv.org/abs/2612.05007) | 本文提出“语义不可逆性”这一新度量，揭示语言模型在预训练中从局部句法逐步习得全局语篇连贯性，在后训练中该指标随推理能力增强，且比下一词预测损失更能预测任务表现，从而阐明了语言模型如何学习自然语言的时间方向性。 |
| [^82] | [Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion](https://arxiv.org/abs/2612.05001) | 该论文发现LoRA适配器存在功能等价的重参数化对称性（低秩分解对称性），并提出一种对称性感知的参数对齐框架，通过将适配器映射到共享潜在基来解决融合时的参数空间不对齐问题，从而在无需训练数据的情况下更好地融合多个任务LoRA适配器。 |
| [^83] | [Do Large Language Models Chase Trends? Evidence from Look-Ahead-Free Daily Forecasts of the Nasdaq-100](https://arxiv.org/abs/2612.04972) | 该论文通过对五个无前视偏差的LLM进行32,527次纳斯达克100指数前瞻性每日预测，发现模型倾向于外推近期收益（追逐趋势），而真实市场呈反转效应，因此其预测误差可由最新日收益率预测出来。 |
| [^84] | [The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve](https://arxiv.org/abs/2612.04951) | 该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。 |
| [^85] | [NaijaWeb: Advancing Pretraining for Low-Resource Nigerian Languages with a Quality-Filtered Web Corpus](https://arxiv.org/abs/2612.04941) | 该论文构建了NaijaWeb语料库——通过母语者标注训练的质量分类器筛选出5.27亿词元的豪萨语、伊博语和约鲁巴语高质量网络文本，并证明用其预训练的语言模型在单轮训练后损失显著更低。 |
| [^86] | [Shifted in Training, Recovered at Inference: Recentering Thinking Models in Privileged On-Policy Self-Distillation](https://arxiv.org/abs/2612.04920) | 本文发现特权在线策略自蒸馏会在学生思维模型中引入与问题无关的层间激活偏移，并提出一种免训练的“重新居中”方法，在推理时减去该偏移即可有效逆转性能退化并缓解参考幻觉等问题。 |
| [^87] | [PAT: A Local Physical Agent That Teaches Its Own VLA](https://arxiv.org/abs/2612.04896) | PAT通过执行器自引导和编排器蒸馏，在无需云端API的情况下训练本地物理智能体中的VLA，使其能处理模糊指令和多步骤任务，在三个模拟器的八个基准上比单独VLA最高提升21.5个百分点。 |
| [^88] | [When LLMs Speak for Groups: Demographic Misrepresentation in Synthetic Survey Responses](https://arxiv.org/abs/2612.04885) | 该研究发现主流大语言模型即使采用角色提示模拟调查回复，也无法准确再现特定人口群体（按性别、年龄、教育、种族、收入等定义）的真实态度，其针对群体的回答准确性甚至低于简单给所有人分配同一答案的基线方法。 |
| [^89] | [A Knowledge-Base-Grounded Framework for Task-Agnostic Semantic Communication via In-Context LLM Decoding](https://arxiv.org/abs/2612.04878) | 该论文提出了首个无需任何重新训练的框架，通过基于知识库的标记化过程将感知消息和信道状态信息直接转换为大语言模型的原生词汇，使冻结的现成LLM成为任务无关语义通信的核心推理引擎。 |
| [^90] | [TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute](https://arxiv.org/abs/2612.04874) | TMin 是一种高效的强化学习后训练方案，仅需四块工作站 GPU 就能让 4B 终端智能体以低一个数量级的计算成本达到与需要 64 块数据中心 GPU 的 TMax 相当的性能，从而使学术界能够低成本研究奖励作弊现象。 |
| [^91] | [The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding](https://arxiv.org/abs/2612.04869) | 该论文证明投机解码中草稿模型的最优配置取决于计算预算——单token接受率由总变差决定，而含B个节点的树可接受约 log B/C_T(q) 个token（C_T(q)为草稿模型的交叉熵），且预算还决定了应采用采样链还是树协议以及草稿模型的最佳锐利程度。 |
| [^92] | [Does Inference-Time Reasoning Really Improve Video Understanding?](https://arxiv.org/abs/2612.04859) | 该论文系统性揭示了现有视频理解基准中大量存在让模型绕过时序视觉证据的“捷径”，并提出了要求答案正确性与时间定位的1,500题时序定位基准TGVMME。 |
| [^93] | [Beyond Artifact Fidelity: Measuring Epistemic Drift in LLM-Assisted Digital Forensics](https://arxiv.org/abs/2612.04853) | 该论文提出“认知漂移”概念及三级评估框架，发现LLM在数字取证中虽能100%重现目标工件，但仍会产生大量超出证据支持范围的结论和认知漂移事件。 |
| [^94] | [A Token Rendering Perspective on Large Language Model Unlearning](https://arxiv.org/abs/2612.04837) | 该论文提出将大语言模型遗忘理解为token渲染过程控制的新视角，并据此提出T³-Unlearning方法，通过冻结基础模型并显式调节token间关系的可渲染性来精准移除目标知识。 |
| [^95] | [Causal Claim-to-Trust Graph: Calibrating Long-Horizon Trust from Claim-Level Failure Provenance](https://arxiv.org/abs/2612.04824) | 提出了因果声明-信任图和CausalTrustBench反事实基准，通过为失败标注原因、持续性、范围与解决状态等溯源信息，使监督者能区分瞬时故障与持久缺陷，从而更准确地校准对子智能体的长程信任。 |
| [^96] | [Hybrid-Recast: Converting Qwen3 to a GQA-Mamba2 Hybrid](https://arxiv.org/abs/2612.04818) | 提出Hybrid-Recast方法，仅用相当于原预训练量0.042%的token将Qwen3-8B改造为GQA与Mamba2混合架构，在保留97%以上性能的同时最多降低45.7%的缓存内存开销。 |
| [^97] | [DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR](https://arxiv.org/abs/2612.04814) | 提出DStreamer，一种无损投机解码框架，利用基于扩散的模型内适配器重用目标模型KV缓存，并通过接受度对齐的强化学习持续优化提议路径，从而支持高吞吐量服务与在线RLVR场景。 |
| [^98] | [QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval](https://arxiv.org/abs/2612.04768) | QS-Graph是一个无需训练的大规模工具检索框架，通过查询样本增强保留工具的多样化请求意图，并通过图超链接扩展利用工具间的层级与协作关系，有效解决了查询与工具文档语义不匹配及忽略工具结构依赖的两大问题。 |
| [^99] | [FonBench: A Tone-Aware Benchmark for Fongbe Speech Recognition](https://arxiv.org/abs/2612.04743) | FonBench 是首个面向丰语语音识别的声调感知开放基准排行榜，对 87 个系统配置在有声调与无声调两种条件下进行统一评测，并揭示出领域内训练数据比模型架构和规模对识别性能的影响更为关键。 |
| [^100] | [A Neuro-Symbolic Framework for Knowledge Graph Construction from Text](https://arxiv.org/abs/2612.04731) | 该论文提出了混合神经符号框架NEF，将知识图谱构建分解为LLM三元组抽取、实体链接、谓词检索和本体感知消歧四个阶段，在Text2KGBench基准上以0.628的宏观F1超越了GPT-4o六样本基线及其他所有对比系统。 |
| [^101] | [DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools](https://arxiv.org/abs/2612.04691) | DataSmith将多语言指令微调数据生成转化为工具增强式研究过程，让教师模型借助网络访问、语言学知识库和专家系统等外部工具先调研再生成SFT数据，在11种语言上的实验证明其优于传统的合成数据流水线。 |
| [^102] | [Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models](https://arxiv.org/abs/2612.04683) | 提出“最终循环混合”方法，将循环语言模型的最后一次循环并行运行两次并用学习到的门控混合预测，在与多加一次循环相同的训练成本下取得更好效果，且优势随模型深度增长。 |
| [^103] | [Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It](https://arxiv.org/abs/2612.04613) | 该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。 |
| [^104] | [A Game-Integrated On-Device Gaming Assistant](https://arxiv.org/abs/2612.04595) | 本文提出了一种直接读取游戏引擎状态、基于开发者文档并在端侧本地运行的游戏助手，利用小型大语言模型结合混合检索与动态游戏状态查询两种工具，以低成本动态辅助新手玩家学习复杂策略游戏。 |
| [^105] | [US Triage Bench: Models Answer the Question Asked and Miss the One That Matters](https://arxiv.org/abs/2612.04587) | 该论文提出了对话式医疗分诊基准US Triage Bench，通过要求模型在与模拟患者多轮对话中主动追问被保留的关键决策信息（症状会恶化、患者会反驳），揭示现有模型只回应被问到的问题而未能问出真正关键的问题。 |
| [^106] | [Architectural Limits on Working Memory Make LLMs More Human-Like](https://arxiv.org/abs/2612.04579) | 通过减小隐藏维度和剪枝注意力头来限制LLM的工作记忆，可显著降低模型在经典工作记忆任务上的性能，并选择性地损害对高工作记忆负担句子的理解，使模型的理解准确率更接近人类水平，从而表明架构层面的工作记忆限制是让LLM更像人类的关键。 |
| [^107] | [Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights](https://arxiv.org/abs/2612.04520) | 本文提出一种闭式解、零梯度的编译方法“主导信标正交抢占”，可将有状态的确定性和连续程序嵌入MoE模型中休眠的冷专家权重内，且保持原模型所有参数比特级不变、能力几乎无损。 |
| [^108] | [WikiVideoQA: Linking Videos to Encyclopedic Knowledge](https://arxiv.org/abs/2612.04507) | 该论文提出了首个大规模基于知识的视频问答数据集 WikiVideoQA，包含 10.85 万个问答对和 1.55 万个视频-实体对，并配有受控的维基百科语料库，以解决需要实体识别与长尾知识、且视觉证据定位至关重要的视频问答难题。 |
| [^109] | [TagOut: Safely Restricting Agent Tools Without Over-Refusal or False Promises](https://arxiv.org/abs/2612.04470) | TagOut是一种无需训练的运行时防御方法，通过维护单一的工具白名单并添加重定向通知，实现了零受限工具调用、消除虚假承诺并减少过度拒绝。 |
| [^110] | [ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments](https://arxiv.org/abs/2612.04464) | ORGWorld是一个由56个模拟公司环境组成的基准测试，通过包含九个业务系统、公司手册和15位模拟同事的完整九小时工作日场景，评估AI智能体推断义务、动态调整优先级并与同事协作完成组织工作的能力。 |
| [^111] | [Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish](https://arxiv.org/abs/2612.04461) | 该论文以卢森堡语为案例，首次对不同变异数据混合策略的预训练编码器进行了细粒度分析，发现通过非平行数据训练引入语言多样性能够带来更鲁棒、对齐更好的预训练语言模型。 |
| [^112] | [CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human Populations Across Platforms](https://arxiv.org/abs/2612.04410) | 该论文提出了CROPS跨平台模拟数据集，涵盖29个专业群体在LinkedIn、Reddit、X和Quora四个平台上的446万条帖子，用于研究群体行为的跨平台差异与行为迁移，基准测试显示最强的LLM方法生成的帖子比源帖子更接近目标平台真实帖子达70%。 |
| [^113] | [MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression](https://arxiv.org/abs/2612.04379) | 提出MORS框架，将二阶Fisher曲率信息融入稀疏字典学习，实现损失感知的大语言模型压缩，在多种模型和压缩比下均优于SVD基线方法。 |
| [^114] | [Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design](https://arxiv.org/abs/2612.04366) | 该论文通过“同构孪生”实验设计（保留数字、规则与信息但剥离博弈论词汇的伪装表述）区分LLM究竟是真正推导博弈论均衡还是仅靠识别著名博弈来回忆答案，发现部分模型具备真正的推导能力并能抵御陷阱，而另一些模型则依赖模式识别、识别失效即表现崩塌，这一差异对评估LLM在机制设计中的作用具有重要意义。 |
| [^115] | [Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs](https://arxiv.org/abs/2612.04365) | 用不含任何模型参与的简短程序生成的演绎推理数据替换5%-10%的标准指令微调数据，即可大幅提升Qwen2.5-7B在逻辑推理基准上的准确率，且不损害其通用能力。 |
| [^116] | [Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions](https://arxiv.org/abs/2612.04027) | 提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。 |
| [^117] | [DLA: Decomposed Latent Attention for Looped Language Models](https://arxiv.org/abs/2612.02990) | 本文提出分解潜在注意力（DLA），通过存储跨循环的均值并将剩余变化压缩为低维对比编码以按需重建KV状态，从而大幅降低循环语言模型的推理内存开销，其滑动窗口变体DLA-SW还进一步解决了并行训练与顺序推理之间的不一致问题。 |
| [^118] | [Dissociating word retrieval from semantic control in lesioned language models](https://arxiv.org/abs/2612.02466) | 该研究通过对混合专家语言模型的不同组件进行精准损毁，在计算模型中成功分离了词汇提取缺陷（复现SD的词频效应）与语义控制缺陷（复现SA对误导提示的敏感性），证明这两种临床标志反映的是不同的认知机制。 |
| [^119] | [Bipartite Edge Recovery in Formalized Mathematics](https://arxiv.org/abs/2612.02458) | 本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。 |
| [^120] | [Evaluating Open-Ended Decision-Making with LLM-as-Environment](https://arxiv.org/abs/2612.02437) | 本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。 |
| [^121] | [Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems](https://arxiv.org/abs/2612.01625) | 提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力 |
| [^122] | [Human-like recursion difficulty without human-like memory constraints](https://arxiv.org/abs/2612.01176) | 该研究利用Transformer语言模型作为人类语言能力的替代实验平台，发现即使摆脱人类式的工作记忆约束，模型仍表现出与人类相似的递归处理困难，从而支持了中心嵌入难度的统计解释而非记忆解释。 |
| [^123] | [From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation](https://arxiv.org/abs/2611.41578) | 提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。 |
| [^124] | [SpatialProbe: Diagnosing Internal 3D Representations of Vision-Language Models for Fine-Grained Spatial Reasoning](https://arxiv.org/abs/2611.39740) | 提出SpatialProbe诊断框架，通过在构建、操作和使用三个维度上探测VLM隐藏状态从位置到朝向和几何的表征，系统评估其内部三维空间表征的细粒度可操作性。 |
| [^125] | [Analyzing Large Language Models on Japanese Focus Particle Inference](https://arxiv.org/abs/2611.36939) | 本文提出了专门针对日语焦点助词（如"mo"和"shika"）构建的自然语言推理数据集 FoNLI，用以评估大语言模型对焦点助词引起的细微语义差异的理解能力。 |
| [^126] | [Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation](https://arxiv.org/abs/2611.36917) | 该论文通过将 Transformer 隐藏状态的“存储上下文”与“预测下一词”两项职能分离到独立权重的塔中进行机制分析，揭示了状态头负责记录前一 token、预测头据此匹配检索的分工模式，并据此提出每个预测层都读取最终状态的 Sequential 架构。 |
| [^127] | [Losing Sight of the Image in Long Chart Extraction](https://arxiv.org/abs/2611.35166) | 该研究通过图表数字化任务发现，视觉语言模型在生成长输出时会逐渐丢失对源图像的关注——提取点的精度随输出顺序递减，且反转输出顺序会改变精度下降的位置，证明输出顺序本身（而不仅是图表区域）是导致这种退化的重要原因。 |
| [^128] | [Bigger Model or Bigger Table? How Much Backbone a Chorus N-gram Module Replaces](https://arxiv.org/abs/2611.34725) | 该论文通过在 13.4 亿波兰语词元上训练 16M 至 349M 参数的模型，量化了 Chorus N-gram 哈希表模块对 transformer 主干网络的替代作用：当查找表与主干网络规模相当时，每个新增参数最多可替代 0.31 个主干参数，使模型能够以较小规模匹敌 1.16 至 1.34 倍大小的普通模型。 |
| [^129] | [Verified experience improves materials prediction with large language models](https://arxiv.org/abs/2611.33195) | 该研究提出MatRecall框架，让大语言模型将经实验验证的预测经验（含证据、结果与误差）存储为情景记忆并无需重训即可调用，使材料预测任务的中位数性能较无记忆模型提升62%并超越专用模型。 |
| [^130] | [ShellBench: What Matters More for AI Agents, Models, or Harness for Everyday Tasks](https://arxiv.org/abs/2611.32946) | 该论文推出ShellBench基准，通过对12个模型、5种智能体框架和3个推理水平共53,100次实验的评估发现，模型选择对日常任务性能的影响大于框架选择，但领先模型之间差距仅1.1个百分点，且高性能模型间的成本差异可达六倍之多。 |
| [^131] | [Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals](https://arxiv.org/abs/2611.31094) | LoopRes通过让每个循环层借助可训练的循环感知键直接关注早期循环的输出（并限制在残差窗口内），使预训练大语言模型无需从头训练即可将循环结构转化为显著且一致的增益。 |
| [^132] | [Silent Arbitration: How Large Language Models Resolve Co-Authoritative Conflicting Instructions](https://arxiv.org/abs/2611.27444) | 研究发现大语言模型在面对同等权威的冲突人格指令时会进行“静默仲裁”——虽然在直接检查中72%会承认冲突，但在实际任务响应中仅有22%明确告知用户，其余情况下模型默默采用某一方的立场而不透明地解决冲突。 |
| [^133] | [Reinforcement Learning Unlearns Corrupted SFT Reasoning](https://arxiv.org/abs/2611.26756) | 强化学习后训练（GRPO）能够恢复被严重损坏的SFT数据造成的性能下降，仅用8条错误的“仅形式”轨迹初始化RL甚至可以超越黄金SFT初始化的表现，且SFT准确率与RL后准确率基本不相关。 |
| [^134] | [ForecastGym: A Live, Controlled, and Replayable Benchmark for Forecasting Agents](https://arxiv.org/abs/2611.23045) | ForecastGym 通过每两天记录四个商业搜索引擎 API 对预测市场问题的返回结果，并在结果揭晓后离线回放这些冻结证据，首次实现了在固定证据获取策略下对预测智能体的模型、记忆与搜索来源的公平、可控比较。 |
| [^135] | [TLRS-DPO: Token-Level Risk Scoring for Better Direct Preference Optimization](https://arxiv.org/abs/2611.11232) | TLRS-DPO通过令牌级风险评分、课程式补偿调度和风险自适应筛选机制，在保持完全离线的前提下将DPO从序列级优化扩展到细粒度的令牌级行为控制，只精准惩罚高风险令牌而非整个序列。 |
| [^136] | [When Are Nearby Experts Composable? Cross-Task Model Merging in Neural Thickets](https://arxiv.org/abs/2611.11177) | 该论文提出质量约束的谱选择框架来解决跨任务专家模型的可组合性问题，证明了邻近性与正交性不足以保证合并收益，并通过联合基线相对保留率的严格选择，在多个检查点和任务对实验中实现了优于Top-1平均的严格联合成功率。 |
| [^137] | [Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion](https://arxiv.org/abs/2611.11010) | Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。 |
| [^138] | [Subliminal Learning in Vision-Language Models](https://arxiv.org/abs/2611.08538) | 本研究证明潜意识学习现象同样存在于视觉-语言模型中——教师VLM能够通过与偏好完全无关的几何形状数字生成任务，将隐藏的动物或面部偏好传递给学生模型，传递差异最高可达约10个百分点。 |
| [^139] | [Interpretable Text Embeddings Based on Hierarchical Questions](https://arxiv.org/abs/2611.06402) | 该论文提出一种基于层次化问题的可解释文本嵌入方法，通过递归聚类、对比提示和问题对齐构建问题层次结构，在保持较高任务性能的同时，显著减少了人工解释时需要检查的问题数量。 |
| [^140] | [CRM-Agent-Bench: Benchmarking Tool-Using Agents in Stateful Enterprise Environments](https://arxiv.org/abs/2610.32004) | 该论文提出 CRM-Agent-Bench，一个包含 555 个有状态多轮任务、覆盖九大业务领域的执行型基准测试，从结果、轨迹、运营可行性和政策合规四个维度联合评估语言智能体在真实企业 CRM 环境中执行多步骤业务流程的真实能力。 |
| [^141] | [Kolibri: A Sovereign European Model on the Pareto Frontier](https://arxiv.org/abs/2610.31945) | Kolibri是一个总参数78.1B、激活参数仅3.46B的英德双语开源混合专家模型，通过完全自主掌控的数据与训练流程实现德语占比超20%（含2T自建德语token）的训练，在帕累托前沿上实现了面向主权化部署的高效性能。 |
| [^142] | [CulturalRiddles: A Multicultural Benchmark of Riddles](https://arxiv.org/abs/2610.29968) | CulturalRiddles是一个涵盖62种文化、完全由人类创作的谜语基准测试，用于评估大语言模型的跨文化理解与推理能力，结果表明即使是前沿模型在某些社区中的准确率也最高仅达22%。 |
| [^143] | [On the Monitorability of Natural Language Autoencoders: Identification vs Discrimination](https://arxiv.org/abs/2610.18727) | 论文将自然语言自编码器的训练与监督部署形式化为两种不同的指称博弈，并指出二者之间的差距导致其解释虽能识别对应的激活，却难以让人类监控者从多个近似叙述中辨别出真实的那一个。 |
| [^144] | [KV$^2$: A Self-Refining KV Cache](https://arxiv.org/abs/2610.03198) | KV²提出了一种基于选择性重建的查询无关KV缓存压缩方法，先用轻量级代理评分器筛选出信息丰富的token，再仅对该子集进行精细重建评分以计算淘汰分数，在极低缓存预算下比次优基线提升超过40个百分点。 |
| [^145] | [Predicting Steering Vectors and Adapter Weights for Few-Shot Author-Style Transfer](https://arxiv.org/abs/2610.03163) | 该论文针对少样本作者风格迁移任务提出三种方法——对比激活转向、转向向量预测网络和预测LoRA适配器的超网络，并发现超网络在风格模仿与输出质量之间取得了最佳权衡，且能泛化到未见过的作者。 |
| [^146] | [Explainable Suicide Risk Assessment on Social Media with Multi-Task QLoRA](https://arxiv.org/abs/2610.00610) | 该论文提出一种基于QLoRA微调Qwen2.5-Instruct模型的多任务系统，同时完成社交媒体自杀风险评估中的风险等级分类、证据短语提取和多标签风险与保护因素识别三项任务，并通过多模型概率平均、交叉折共识等定制化聚合策略实现可解释的风险评估。 |
| [^147] | [CORE: Conflict-Oriented Reasoning Elimination for Verifiable Language-Model Search](https://arxiv.org/abs/2609.39069) | CORE通过向验证器索取认证的冲突核心并回跳至冲突根源决策来指导语言模型搜索，在保持搜索完备性的同时大幅减少验证器调用，并在多项推理任务上超越Tree of Thoughts。 |
| [^148] | [Feed the Panel Dimensions, Not Verdicts: Rubric-Decomposed Fusion of Vision-Language Aesthetic Judges](https://arxiv.org/abs/2609.27110) | 由多个视觉语言模型组成的评审团在融合整体美学判定时无法显著超越最佳单模型，而让各模型按人工评分准则对图像进行五维度评分并融合这些分数，则能可靠地击败最佳单个模型。 |
| [^149] | [LLMs as Oracles: Reliance on LLMs for Subjective Personal Questions](https://arxiv.org/abs/2609.14849) | 人们正日益将大语言模型当作主观个人问题上的“全知权威”来依赖且往往不自知，这种依赖随时间增长、在年轻用户中更普遍，其驱动因素在于人们对AI的认知和AI自身的行为。 |
| [^150] | [Lngram v2: Latent N-Gram Memory with Interpretable Discrete Representations](https://arxiv.org/abs/2609.03426) | Lngram v2通过解耦记忆容量与骨干网络宽度、引入上下文感知的分组查询注意力读取机制以及零值Sink和反事实代理梯度等改进，在保留硬离散寻址的同时实现了记忆容量的独立扩展，并成功应用于300亿参数的视觉-语言模型。 |
| [^151] | [LLM assisted writing deserves empirical evaluation](https://arxiv.org/abs/2608.22124) | 通过对大量健康信息学论文的分析，本文主张应基于学术质量和责任性评估手稿，而非将大语言模型辅助写作视为检测问题。 |
| [^152] | [What to Forget in Unlearning? Forget Set Curation for Language Models](https://arxiv.org/abs/2608.14855) | 本文首次系统研究语言模型遗忘学习中的“遗忘集策展”问题，并提出了CleanSlate基准，揭示了自然策展方法在逐字输出抑制中的失败模式。 |
| [^153] | [ChronoLens: Measuring Language Change Across Time, Languages, and Linguistic Levels](https://arxiv.org/abs/2608.03507) | 该论文提出ChronoLens框架，结合冻结多语言模型、特征对齐交叉编码器与事后语言学干预，在单一分析空间中量化语言随时间、跨语言及跨语言学层级的演变规律。 |
| [^154] | [Cloud-ScPO: Hidden-State Geometry for Semi-Supervised Preference Optimization in LLM Reasoning](https://arxiv.org/abs/2608.01014) | 本文提出Cloud-ScPO框架，通过利用模型隐状态的几何结构（点云拓扑）在半监督场景下自动挖掘偏好对，无需外部奖励模型，从而提升大语言模型的数学推理能力。 |
| [^155] | [Shieldstral](https://arxiv.org/abs/2607.25857) | Shieldstral通过将内容审核统一为二元问答任务并构建约5410万样本的异构训练数据，使一个30亿参数的策略自适应多模态安全分类器在文本和多模态安全基准上匹敌或超越近7倍规模的模型，并刷新了多模态安全分类的最先进水平。 |
| [^156] | [VisualPatchWorld: Code LLMs as Hypothesis Generators for Executable World Models](https://arxiv.org/abs/2607.25236) | VisualPatchWorld 将视觉观测转化为场景图，只需提示代码大语言模型一次生成参数化程序族，再通过数值拟合常数与保留集 rollout 误差自动筛选，无需人工编写物理规律即可构建逼近模拟器上限的高精度可执行世界模型。 |
| [^157] | [Innocuous-Seeming Data, Latent Ideology: Ideological Generalisation in Finetuned LLMs](https://arxiv.org/abs/2607.14888) | 在狭窄但看似无害、事实合理且能通过内容审核的数据上微调大语言模型，会引发跨无关话题的广泛意识形态泛化，即使模型的一般能力保持不变。 |
| [^158] | [Transplanting, inverting, and preventing a misalignment persona: LoRA versus full fine-tuning in Qwen2.5-32B](https://arxiv.org/abs/2607.04510) | 该研究发现Qwen2.5-32B中的涌现性失对齐由一个可移植、可消融且具因果性的潜在人格方向介导，其启用与否取决于微调方法——rs-LoRA会启用该方向而全量微调则不会。 |
| [^159] | [Orch-RM: Reward Modeling for Multi-Agent Orchestration](https://arxiv.org/abs/2606.13598) | Orch-RM 提出了一种无需人工标注的编排奖励建模框架，通过利用多智能体执行中的中间产物构建训练信号，将编排器训练效率提升最高10倍，并使测试时扩展准确率提升最高8%。 |
| [^160] | [SENTINEL: Weakness-Targeted Task Evolution for Training Multi-Turn Tool-Using LLM Agents](https://arxiv.org/abs/2606.12908) | SENTINEL 通过跟踪每个训练任务的结果并动态生成针对当前策略弱点的新任务，使任务分布随智能体能力共同演化，从而提升多轮工具使用大语言模型智能体的强化学习训练效率与效果。 |
| [^161] | [PhantomBench: Benchmarking the Non-existential Threat of Language Models](https://arxiv.org/abs/2606.11105) | 提出了首个包含6万多个不存在术语与实体的大规模基准PhantomBench，评估23个模型后发现语言模型幻觉率普遍惊人（某些情况下平均高达86.7%），即便前沿模型也无法在输入预设不存在概念存在时拒绝作答。 |
| [^162] | [What Makes a Good Function Vector?](https://arxiv.org/abs/2606.05079) | 本文提出“内涵框架”（对任务执行最关键的显著指令词元子集）是决定函数向量忠实性的关键，将其用于限制归因计算可使引导准确率平均提升18%，并借助逐层相关性传播实现约500倍加速的梯度归因提取。 |
| [^163] | [Language Models Compare Quantities Using Number-specific and Unit-specific Heuristics](https://arxiv.org/abs/2606.03982) | 语言模型比较带单位数量时，并非统一换算，而是依赖数字和单位的启发式线索，导致边界附近系统性错误。 |
| [^164] | [Attention Calibration for Position-Fair Dense Retrieval](https://arxiv.org/abs/2606.02737) | 该论文提出一种带强度系数的注意力校准方法，缓解密集检索中嵌入表示偏向文本前部内容的位置偏差问题，同时将校准内存开销从数 GiB 降至 1 MiB 以下，显著提升相关片段位于文本后部时的检索性能。 |
| [^165] | [Personal Visual Memory from Explicit and Implicit Evidence](https://arxiv.org/abs/2605.28806) | 该论文针对图像中承载的显式与隐式个人信息，提出了一个个人视觉记忆基准，并设计了VisualMem混合视觉-文本架构，利用结构化个人视觉记忆模块而非简单的图像描述来增强文本记忆系统。 |
| [^166] | [The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models](https://arxiv.org/abs/2605.11167) | 该论文提出“双院模型”机制，通过轻量级可训练接口让两个冻结的预训练语言模型在中间隐藏状态层面进行双向、连续的同步通信，从而实现主模型与辅助模型（负责工具调用、约束求解、代码执行）的协作，无需将信息序列化为离散token。 |
| [^167] | [Theoretical Limits of Language Model Alignment](https://arxiv.org/abs/2605.07105) | 该论文推导了固定KL预算下语言模型对齐所能获得的最大奖励增益的闭式表达式，发现其由Jeffreys散度而非先前认为的KL散度平方根决定，并通过将其表述为基础模型下的协方差，提出了一个能从基础模型预测可实现对齐增益的实用估计器。 |
| [^168] | [What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models](https://arxiv.org/abs/2605.02038) | 该论文对15个开放权重语言模型在多个基准和五种提示变体下进行了系统性可靠性审计，揭示单提示准确率会掩盖由评估设计选择（如校准误差定义、提示与评估器的配对方式）所导致的重大可靠性与校准差异。 |
| [^169] | [Models Recall What They Violate: Constraint Adherence in Multi-Turn LLM Ideation](https://arxiv.org/abs/2604.28031) | 本文提出DriftBench基准，揭示大语言模型在多轮科学构思迭代中虽然能准确复述约束条件，却仍普遍违反硬性约束，多数模型的“知而违规”率超过50%。 |
| [^170] | [Phantom Paradoxes: Language Models Treat Unresolved Circular Truth Dependence as Contradiction](https://arxiv.org/abs/2604.12128) | 语言模型会将表面上像悖论、但实际上存在唯一一致真值赋值的循环自指问题误判为“不一致”，这种被称为“幻影悖论”的错误源于无法通过有限步骤传播确定真值的循环结构，而非自指本身。 |
| [^171] | [Why Gaussian Diffusion Models Fail on Discrete Data and How to Prevent It?](https://arxiv.org/abs/2604.02028) | 本文揭示了高斯扩散模型（DDPM）在离散数据上失败的机制——临界采样区间内加噪数据密度呈多峰分布导致采样落入模式间低密度区域，并提出将自条件化与在该区间内切换到q-sampling求解器相结合以提升生成质量。 |
| [^172] | [CSE-UOI at SemEval-2026 Task 6: A Two-Stage Heterogeneous Ensemble with Deliberative Complexity Gating for Political Evasion Detection](https://arxiv.org/abs/2603.12453) | 该论文提出一种由异构双 LLM 集成与新颖的“审慎复杂度门控”事后校正机制组成的两阶段方法，用于政治访谈中回避回答的检测，在 SemEval-2026 任务 6 上以 0.85 的 Macro-F1 获得第三名。 |
| [^173] | [Training-free L2-Accented Speech Generation](https://arxiv.org/abs/2603.07550) | 该论文提出了一种无需训练的二语口音语音生成框架，通过将音系规则与预训练多语言TTS模型相结合，在无需口音数据和目标口音说话人嵌入的情况下，生成可控且自然的二语口音英语。 |
| [^174] | [Towards Adaptive, Scalable, and Robust Coordination of LLM Agents: A Dynamic Ad-Hoc Networking Perspective](https://arxiv.org/abs/2602.08009) | 该论文借鉴动态自组网络的经典问题，提出了RAPS——一种声誉感知的发布-订阅范式，使大语言模型智能体能够基于声明的意图而非预定义拓扑进行自适应、可扩展且鲁棒的协调通信。 |
| [^175] | [BayesRAG: Probabilistic Mutual Evidence Corroboration for Multimodal Retrieval-Augmented Generation](https://arxiv.org/abs/2601.07329) | BayesRAG提出了一种基于贝叶斯推断与Dempster-Shafer证据理论的多模态检索框架，通过计算跨模态检索结果组合的后验关联概率，将相互印证的文本-图像对作为概率证据来精炼检索置信度，克服了传统仅依赖余弦相似度的局限。 |
| [^176] | [Automated Data Enrichment using Confidence-Aware Fine-Grained Debate among Open-Weight LLMs for Mental Health and Online Safety](https://arxiv.org/abs/2512.06227) | 本文提出置信度感知细粒度辩论（CFD）框架，通过开放权重大语言模型间的细粒度协作辩论模拟人类标注过程，实现心理健康与在线安全领域鲁棒的多标签自动化数据增强，并贡献了两个专家标注数据集。 |
| [^177] | [Rethinking Retrieval-Augmented Generation for Medicine: A Large-Scale, Systematic Expert Evaluation and Practical Insights](https://arxiv.org/abs/2511.06738) | 本论文通过大规模专家评估发现，传统医学RAG的检索质量低下（仅21.8%的检索段落相关），反而会降低大语言模型回复的事实性与完整性，并据此提出了针对其弱点的改进策略与实践洞见。 |
| [^178] | [Next-Generation LLM for UAV: From Natural Language to Autonomous Flight](https://arxiv.org/abs/2510.21739) | 本文提出NeLV系统，通过LLM解析器、航线规划、路径规划等五个关键技术组件，将自然语言指令转化为无人机在短、中、远程任务中可执行的飞行轨迹，为现实运行环境下的中远程无人机自主飞行提供了可运行演示与自动化路线图。 |
| [^179] | [Encoding syntactic objects and Merge operations in function spaces](https://arxiv.org/abs/2507.13501) | 本文通过数学构造证明，将词汇项表示为函数空间中的函数（如小波）后，可利用雷尼熵半环结构、运算迹代数与Hopf代数马尔可夫链在同一空间中忠实编码任意句法对象并实现Merge操作，从而为句法的神经计算实现提供了构造性的理论证明。 |
| [^180] | [Persistent Homology of Topic Networks for the Prediction of Reader Curiosity](https://arxiv.org/abs/2506.11095) | 本文提出一个基于信息缺口理论的框架，利用主题建模与持久同调分析文本动态语义网络的拓扑特征（连通分量、环、空洞）来预测读者好奇心，实验证明这些拓扑特征能显著提升预测效果。 |
| [^181] | [Cross-modal RAG: Sub-dimensional Text-to-Image Retrieval-Augmented Generation](https://arxiv.org/abs/2505.21956) | 提出跨模态RAG框架，通过将查询和图像分解为子维度组件，并结合稀疏与稠密混合检索策略识别帕累托最优图像集合，实现子查询感知的检索增强文本到图像生成。 |
| [^182] | [Explainable Multilingual Sentiment Analysis for Sinhala, English and Code-Mixed Banking Reviews](https://arxiv.org/abs/2504.13545) | 本文提出了一个结合SHAP和LIME可解释性技术的多语言情感分析框架，能够对英语、僧伽罗语及僧伽罗语-英语混合语码的银行评论进行情感分类与可解释说明，有效应对低资源语言和混合语码场景下的分析挑战。 |
| [^183] | [Mental Modelling of Reinforcement Learning Agents by Language Models](https://arxiv.org/abs/2406.18505) | 本研究首次实证探索了大型语言模型通过推理智能体交互历史来构建其心智模型的能力，并提出了相应评估指标，为利用LLM解释强化学习智能体行为、攻克可解释强化学习（XRL）的关键挑战开辟了新途径。 |
| [^184] | [Hire a Linguist!: Learning Endangered Languages with In-Context Linguistic Descriptions](https://arxiv.org/abs/2402.18025) | LINGOLLM是一种无需训练的方法，通过在提示中展示对看不见语言的语言知识，包括词典、语法书和形态分析的输入文本，从而提高了大型语言模型在处理濒危语言方面的翻译能力。 |

# 详细

[^1]: 线性？表征？假设？

    Linear? Representation? Hypothesis?

    [https://arxiv.org/abs/2612.06321](https://arxiv.org/abs/2612.06321)

    该论文提出了一个将线性表征假设（LRH）中关于“线性”与“表征”的各种隐含主张组织为七个类别并定义评估标准的框架，表明证据广泛支持线性可解码性，但几何、迁移与行为控制方面的结论并不一致，并通过数字表征实验说明“可解码”并不必然意味着“可迁移”或“可干预”。

    

    线性表征假设（LRH）的各种应用对“线性”和“表征”的含义持有不同的、且往往是隐含的假设，从而形成了具有不同实证主张的多种假设。基于先前的研究工作，我们开发了一个框架，将这些主张组织为七个类别，并为每个类别定义了评估标准。应用这些标准可以厘清：援引LRH的研究何时是在为同一主张提供证据，何时又是在回答不同的问题。现有证据广泛支持线性可解码性，而在几何、迁移和行为控制方面的发现则更为多变。我们通过对数字表征的实验来说明这些区别：虽然解码十分准确，但跨提示的迁移却很有限，且基于探针预测的干预并不成功。我们的框架有助于为现有研究发现提供背景语境，并指导验证明确表征主张的实验。由于许多此类……

    arXiv:2612.06321v1 Announce Type: new  Abstract: Uses of the linear representation hypothesis (LRH) combine different, often implicit assumptions about what "linear" and "representation" mean, yielding hypotheses with distinct empirical claims. Building on prior work, we develop a framework that organizes these claims into seven categories and defines assessment criteria for each. Applying these criteria clarifies when studies invoking the LRH provide evidence for the same claim and when they address different questions. The evidence broadly supports linear decodability, with more variable findings for geometry, transfer, and behavioral control. We illustrate these distinctions through experiments on number representations, finding accurate decoding alongside limited transfer across prompts and unsuccessful interventions based on probe predictions. Our framework can help contextualize existing findings and guide experiments that test explicit representational claims. Since many of thes
    
[^2]: 学习如何积累经验知识

    Learning to Learn Experiential Knowledge

    [https://arxiv.org/abs/2612.06319](https://arxiv.org/abs/2612.06319)

    提出NoteTaker方法，通过两阶段训练（监督微调+强化学习）让模型学会将先前的任务经验提炼为可复用的笔记本知识，从而显著提升模型在后续任务上的表现。

    

    语言模型在通过从经验中学习来提升一系列任务上的表现方面仍然存在局限。我们研究了经验知识积累问题：将先前的任务轨迹转化为可复用的自由文本形式知识，以提升后续任务的表现。尽管记忆机制和工作流是有效的，但仅靠它们并不足够：模型往往无法抽象出对复用至关重要的规则或流程，而是记录下无法泛化到未来任务的任务特定细节。因此，我们提出从后续任务的结果中学习记忆更新策略，并使用一个最小化的框架，让模型自由决定保留哪些内容。我们的方法 NoteTaker 训练一个笔记本模型，在完成每个任务后重写一个持久化的笔记本，训练分为两个阶段：先在教师生成的笔记本更新上进行监督微调（SFT），再在短任务流上进行强化学习（RL），其中每次更新仅从其能够影响的后续任务的奖励中获得信用分配。

    arXiv:2612.06319v1 Announce Type: new  Abstract: Language models remain limited at improving across a stream of tasks by learning from experience. We study experiential knowledge accumulation: converting earlier task trajectories into reusable knowledge in free-form text that improves performance on later tasks. Although memory harnesses and workflows are effective, they are insufficient alone: models often fail to abstract rules or procedures that are salient for reuse, and instead record task-specific details that do not generalize to future tasks. We therefore propose to learn the memory update policy from outcomes on later tasks, using a minimal harness that leaves the model free to decide what to retain. Our method, NoteTaker, trains a notebook model that rewrites a persistent notebook after each task, in two stages: SFT on teacher-generated notebook updates, followed by RL on short task streams, where each update receives credit only from the rewards of subsequent tasks it can in
    
[^3]: PLAIDEval：一个具备统一评估验证器的提示级轴控指令遵循数据集

    PLAIDEval: A Prompt-Level Axis-controlled Instruction Dataset for Instruction Following with Uniform Evaluation Verifiers

    [https://arxiv.org/abs/2612.06258](https://arxiv.org/abs/2612.06258)

    提出了带有统一评估验证器的提示级轴控指令遵循基准PLAIDEval，包含1,450条指令并覆盖基础、推理、上下文学习、智能体和不可解五个维度，揭示出前沿模型在严格评估下得分仅0.37，远低于现有宽松基准上的0.70-0.95。

    

    指令遵循是评估大语言模型（LLM）的一项热门任务。现有的IF基准使用不同的约束词汇（例如“用不到100个单词回答”）和评分器，导致其分数难以相互比较。我们分析了11个IF基准，识别出它们在测试内容上的缺口，并从指令中归纳出一套共享的78种约束类型，以便在统一的尺度上进行比较。研究发现，推理型指令和上下文内示例较为少见，而不可解指令几乎完全缺失。为弥补这些缺口，我们提出了PLAIDEval，这是一个包含1,450个条目的基准，分为五个部分：Base（基础）、Reason（推理）、ICL（上下文学习）、Agentic（智能体）和Unsolvable（不可解）。该基准通过一个合成流水线为每条指令生成相应的验证器，并通过一个强化过滤器筛选出最终条目。在除Unsolvable之外的1,300个条目上，最佳前沿模型的STRICT得分（即通过所有验证器的条目比例）仅为0.37，最佳本地模型为0.25，而现有基准上的得分通常在0.70-0.95之间。

    arXiv:2612.06258v1 Announce Type: new  Abstract: Instruction-following (IF) is a popular task for evaluating Large Language Models (LLMs). IF benchmarks use different constraint vocabularies (e.g. answer in under 100 words) and scorers, making their scores difficult to compare. We analyze 11 IF benchmarks to identify gaps in what they test and instantiate a shared suite of 78 constraint types from the instructions for comparison on a common scale. Reasoning directives and in-context examples are rare, while unsolvable instructions are nearly absent. To address these gaps, we introduce PLAIDEval, a benchmark of 1,450 items in five splits: Base, Reason, ICL, Agentic, and Unsolvable. A synthetic pipeline generates each instruction together with its verifiers and a hardening filter selects the final items. On the 1,300 items outside Unsolvable, the best frontier model scores .37 and the best local model scores .25 STRICT (items passing all verifiers), compared with .70-.95 on existing benc
    
[^4]: 重新思考文本简化评估：一种偏好学习的方法

    Rethinking Text Simplification Evaluation as Preference Learning

    [https://arxiv.org/abs/2612.06254](https://arxiv.org/abs/2612.06254)

    本文将文本简化评估重新定义为偏好学习问题，提出无需参考文本的SIMPLE指标，该指标联合预测可解释的质量分数及其不确定性，在多个基准上超越以往指标并与人类判断最为一致。

    

    学习型评估指标最近已成为文本简化领域的一个有前景的研究方向，但它们将评估形式化为对绝对目标的预测，例如人类质量评分、阅读水平或编辑质量。我们转而将简化评估形式化为一个偏好学习问题，并提出了SIMPLE分数（通过偏好学习的简化度量，SImplicity Metric via Preference LEarning），这是一个无需参考文本的学习型指标，能够联合预测一个可解释的质量分数及其不确定性。在多个评估基准上的实验表明，SIMPLE始终优于以往指标，与人类判断具有最强的一致性，能更好地捕捉人类对简化的感知，并可泛化至域外场景。

    arXiv:2612.06254v1 Announce Type: new  Abstract: Learned evaluation metrics have recently become a promising direction for Text Simplification, yet they formulate evaluation as the prediction of absolute targets, such as human quality ratings, reading levels, or edit quality. We instead formulate simplification evaluation as a preference learning problem and introduce the SIMPLE Score (SImplicity Metric via Preference LEarning), a reference-free learned metric that jointly predicts an interpretable quality score and its uncertainty. Experiments across multiple evaluation benchmarks show that SIMPLE consistently outperforms previous metrics, achieving the strongest agreement with human judgments, better capturing human perceptions of simplicity, and generalizing to outof-domain scenarios.
    
[^5]: 姑且存疑：水印何时会削弱大语言模型的不确定性量化

    Take It with a Grain of Salt: When Watermarking Undermines Uncertainty Quantification for LLMs

    [https://arxiv.org/abs/2612.06243](https://arxiv.org/abs/2612.06243)

    本文揭示了为大语言模型添加水印会显著削弱不确定性量化方法的性能——在SynthID和GumbelSoft下，基于词元概率和自洽性的评分器平均AUROC分别下降0.05–0.09和0.10–0.15。

    

    不确定性量化（UQ）方法通过为每个大语言模型响应分配一个置信分数来检测幻觉，该分数可基于词元概率、采样响应之间的自洽性，或模型自身的自我评估。监管要求日益增多，需要对大语言模型生成的文本进行水印处理，而水印会改变模型选择词元的方式，从而改变不确定性量化方法所依赖的信号。我们在带水印的大语言模型上评估了不确定性量化方法，发现当置信分数基于带水印的词元概率计算，或基于共享同一水印密钥的多次重复生成计算时，其性能可能大幅下降——而这两种场景正是商业API用户可能面临的。在SynthID和GumbelSoft下，基于词元概率的评分器在模型与数据集上的平均AUROC下降0.05–0.09，自洽性评分器则下降0.10–0.15。（原文摘要在此处截断）

    arXiv:2612.06243v1 Announce Type: cross  Abstract: Uncertainty quantification (UQ) methods detect hallucinations by assigning each LLM response a confidence score based on its token probabilities, self-consistency among sampled responses, or the model's self-assessment. Regulation increasingly requires watermarking of LLM-generated text, which changes how the model selects tokens and thereby alters the signals that UQ methods rely on. We evaluate UQ on watermarked LLMs and find that its performance can drop considerably when confidence scores are computed from watermarked token probabilities or from repeated generations that share the same watermark key, two settings that users of commercial APIs may face. Under SynthID and GumbelSoft, mean AUROC over models and datasets decreases by 0.05--0.09 for token-probability-based scorers and by 0.10--0.15 for self-consistency scorers. To recover the performance of self-consistency scorers, the conventional approach when token probabilities are
    
[^6]: 路径文法：在增量句法中将表层顺序与结构分离

    Path Grammars: Separating Surface Order from Structure in Incremental Syntax

    [https://arxiv.org/abs/2612.06231](https://arxiv.org/abs/2612.06231)

    本文提出路径文法这一新型重写系统，通过栈控制的路径从左到右遍历短语结构树并按表层顺序输出词语，从而在保持上下文无关性与立方时间识别效率的同时实现了表层顺序与句法结构的分离，并可通过斜杠类别扩展至弱上下文敏感能力。

    

    人类的句子处理是增量式的，但短语结构文法通常被赋予一种语义，其中规则应用的顺序不起任何作用。在本文中，我们提出了路径文法，这是一类重写系统，其推导过程沿着一条由栈控制的路径从左到右遍历短语结构树。在每个分支节点上，一个子节点立即展开，而其右姐妹节点则在控制栈上等待，按表层顺序输出词语，并在整个过程中保持部分树的连通性。我们证明了基本路径文法恰好推导出上下文无关文法的无标记推导树。通过携带填充词项的斜杠类别以及受动态句法启发的LINK结构来扩展项结构，可以在保持上下文无关性和立方时间识别复杂度的同时，丰富所赋予的句法结构。让斜杠类别携带一个待处理填充词的栈，使该形式体系具有弱上下文敏感性（原文摘要在此处截断）。

    arXiv:2612.06231v1 Announce Type: new  Abstract: Human sentence processing is incremental, but phrase-structure grammars are usually given a semantics in which the order of rule applications plays no role. In this paper we introduce Path Grammars, a family of rewriting systems in which derivations follow a stack-controlled path traversing a phrase-structure tree from left to right. At each branching node, one child expands immediately while its right sister waits on a control stack, emitting words in surface order and maintaining a connected partial tree throughout. We prove that basic Path Grammars derive exactly the unlabelled derivation trees of context-free grammars. Extending the item structure with slashed categories (carrying filler terms) and LINK structures inspired by Dynamic Syntax enriches the assigned syntactic structures while preserving context-freeness and cubic-time recognition. Letting a slashed category carry a stack of pending fillers makes the formalism mildly cont
    
[^7]: 论大语言模型在历史研究中的应用与局限

    On the use and limitations of large language models in historical scholarship

    [https://arxiv.org/abs/2612.06215](https://arxiv.org/abs/2612.06215)

    本文系统分析了大语言模型应用于历史研究时的五大局限（幻觉、时间敏感性缺失、信息当代主义与英语中心主义、对齐与内容审核、不透明性），并通过民主德国记忆话语的案例研究证明了其在命名实体识别任务上的价值，倡导批判性、分用途审慎使用大语言模型。

    

    将大语言模型（LLMs）整合到历史研究中带来了方法论和认识论上的挑战。本文分析探讨了五个关键问题：（1）幻觉现象，（2）时间敏感性缺失，（3）信息当代主义与英语中心主义，（4）人类对齐与内容审核，（5）不透明性。在此背景下，我们通过对民主德国（GDR）记忆话语的案例研究，展示了大语言模型在命名实体识别（NER）方面的潜力，并倡导以批判性、针对特定用途的方式使用大语言模型。

    arXiv:2612.06215v1 Announce Type: cross  Abstract: The integration of LLMs into historical research raises methodological and epistemological challenges. This analysis addresses five key issues: (1) hallucinations, (2) chrono-insensitivity, (3) informational presentism and Anglocentrism, (4) human alignment and content moderation, and (5) opacity. Against this backdrop, we demonstrate the potential of LLMs for Named Entity Recognition (NER) through a case study of GDR memory discourse and advocate a critical, use-specific engagement with LLMs.
    
[^8]: 完整补丁能告诉我们稀疏转码器的什么信息：从局部斜率到供体替换的原生读出响应

    What a Full Patch Can Tell Us About a Sparse Transcoder: Native readout responses from local slopes to donor replacement

    [https://arxiv.org/abs/2612.06206](https://arxiv.org/abs/2612.06206)

    该论文系统评估了稀疏转码器预测激活补丁效果的能力，发现其在小幅编辑和供体端点处优于泰勒一阶近似，但原生雅可比矩阵的四点评估（IG4）在所有测量的单元中误差更低，表明原生模型计算在预测补丁响应方面更为可靠。

    

    在Gemma-3-270M中，我们将接收提示词的一个MLP输入替换为其供体提示词的对应输入，并测量代词logit边际的变化。一个公开的稀疏转码器以0.101的相对均方根误差预测了这一变化。对于朝向同一供体的小幅编辑，其固定掩码导数与原生导数的读出相关性为0.449。我们在来自五个FP32检查点的29个信号合格的模型-层-读出单元中变化编辑大小，保持层、提示词和下游计算固定。在供体位移的5%处，原生一阶（泰勒）预测在每个单元中都具有更低的误差。在供体端点处，转码器在25个单元中优于泰勒预测，但泰勒预测在那里是一个较弱的比较基准（中位误差0.942，接近于预测无变化的误差）。沿编辑路径对原生雅可比矩阵的四次评估（IG4）在我们测量的所有23个单元中都比转码器具有更低的误差，而在FIT记录上拟合的岭回归映射……（摘要在此处截断）

    arXiv:2612.06206v1 Announce Type: cross  Abstract: In Gemma-3-270M we replaced one MLP input of a recipient prompt with that of its donor and measured the change in a pronoun logit margin. A public sparse transcoder predicted that change with relative RMS error 0.101. For small edits toward the same donor, its fixed-mask derivative had a readout correlation of 0.449 with the native derivative. We varied the edit size in 29 signal-qualified model-layer-readout cells from five FP32 checkpoints, keeping layer, prompts and downstream computation fixed. At 5% of the donor displacement the native first-order (Taylor) prediction had lower error in every cell. At the donor endpoint the transcoder beat Taylor in 25, but Taylor is a weak comparator there (median error 0.942, close to that of predicting no change). Four evaluations of the native Jacobian along the edit path (IG4) had lower error than the transcoder in all 23 cells where we measured them, and a ridge map fitted on FIT records did 
    
[^9]: DarijaEEG：摩洛哥达里贾语想象语音与发音语音的脑电语料库及可复现解码基准

    DarijaEEG: An EEG Corpus of Imagined and Articulated Speech in Moroccan Darija, with a Reproducible Decoding Benchmark

    [https://arxiv.org/abs/2612.06184](https://arxiv.org/abs/2612.06184)

    该论文发布了首个摩洛哥达里贾语想象语音与发音语音脑电语料库DarijaEEG，并提供了包含预定义跨会话划分、可检测性上限报告及多种模型参考结果的可复现解码基准。

    

    目标。想象语音脑机接口的评估几乎完全基于印欧语系语言，且语料库大多在单次实验中采集。我们发布了DarijaEEG，据我们所知，这是首个摩洛哥达里贾语想象语音与发音语音的脑电（EEG）语料库，并附带一个可复现的解码基准。方法。一名母语者在八个不同日期的实验中，对十五个护理相关词语分别进行想象和发音，每种条件下每个词语重复十五次：共采集1797个想象语音试次和1796个发音语音试次的64通道脑电数据，并同步录制音频，以XDF和BIDS格式发布。该基准预定义了留一会话（leave-one-session-out）和子块划分方式，以样本量所隐含的可检测性上限报告平衡准确率，并提供了十种表征方式和两个卷积网络的参考结果，涵盖嵌套式流程选择以及时间、频谱和电极层面的对照分析。主要结果。事件时间稳定在1（摘要在此处截断）

    arXiv:2612.06184v1 Announce Type: cross  Abstract: Objective. Imagined-speech brain-computer interfaces are evaluated almost entirely on Indo-European languages and on corpora recorded in a single session. We release DarijaEEG, to our knowledge the first EEG corpus of imagined and articulated speech in Moroccan Darija, together with a reproducible decoding benchmark. Approach. One native speaker produced fifteen care-giving words, imagined and articulated, fifteen times each per condition in each of eight sessions on separate days: 1797 imagined and 1796 articulated trials of 64-channel EEG with synchronised audio, released in XDF and BIDS. The benchmark predefines leave-one-session-out and sub-block partitions, balanced accuracy reported with the detectability bound implied by sample size, and reference results for ten representations and two convolutional networks, with nested pipeline selection and temporal, spectral and electrode controls. Main results. Event timing was stable to 1
    
[^10]: 风格还是签名？AI 编程智能体在拉取请求中的表情符号指纹

    Style or Signature? Emoji Fingerprints of AI Coding Agents in Pull Requests

    [https://arxiv.org/abs/2612.06172](https://arxiv.org/abs/2612.06172)

    研究基于 769 万个 GitHub 拉取请求发现，AI 编程智能体 PR 中的表情符号大多来自工具模板而非其自身写作风格——去除模板后仅 8.4% 的 PR 仍含表情符号——因此表情符号“指纹”反映的是工具的签名而非智能体的风格。

    

    AI 编程智能体如今在 GitHub 上开启了数百万个拉取请求（PR），其描述中经常包含表情符号（emoji）。如果每个智能体都以自己独特的方式使用表情符号，那么表情符号就可以作为一种“指纹”，揭示某个 PR 是由哪个智能体撰写的。然而，这些表情符号中有许多来自模板：页脚、标题前缀以及其他由工具或其配置添加到大量 PR 中的文本，而非智能体为该 PR 专门撰写的文本。基于模板构建的指纹反映的是工具的“签名”，而不是智能体的“风格”。我们在 AIDev 语料库上检验了这一区别，该语料库包含来自六个 AI 编程智能体的 769 万个 PR。我们使用了严格的 Unicode 表情符号和 GitHub 短代码检测器（排除 ASCII 表情符号），以及一个基于频率的过滤器来区分模板文本与自主撰写文本。在所有 PR 中，41% 包含表情符号，但在去除模板后仅有 8.4% 仍包含表情符号：约五分之四含表情符号的 PR 仅包含模板表情符号。标题模板对 Google 的……

    arXiv:2612.06172v1 Announce Type: new  Abstract: AI coding agents now open millions of pull requests (PRs) on GitHub, and their descriptions often contain emoji. If each agent uses emoji in its own way, emoji could act as a fingerprint that reveals which agent wrote a PR. However, many of these emoji come from templates: footers, title prefixes and other text that the tool or its configuration adds to many PRs, rather than text the agent writes for that PR. A fingerprint built on templates would reflect the tool's signature, not the agent's style. We examine this distinction on AIDev, a corpus of 7.69M PRs from six AI coding agents, using a strict detector of Unicode emoji and GitHub shortcodes (ASCII emoticons excluded) and a frequency-based filter that separates template text from composed text. Of all PRs, 41% contain an emoji, but only 8.4% still do once templates are removed: about four in five emoji-bearing PRs contain template emoji only. Title templates matter most for Google's
    
[^11]: NetHack+：一个面向长时程智能体研究的可配置环境

    NetHack+: A Configurable Environment for Long-Horizon Agent Research

    [https://arxiv.org/abs/2612.06161](https://arxiv.org/abs/2612.06161)

    NetHack+ 通过重构 NLE 打造了一个支持状态保存恢复、可配置游戏机制和 LLM 智能体框架集成的升级版 NetHack 环境，提供 17 种难度设置与 2.1 倍吞吐量，并引入 BAL_min 指标以奖励均衡的探索进展，为长时程智能体研究提供了关键基础设施。

    

    尽管已有大量采用强化学习、模仿学习和语言模型智能体的研究，NetHack 仍然是长时程决策领域一个极具挑战性的基准。NetHack 的一个重大困难源于游戏周边基础设施的匮乏。为此，我们提出了 NetHack+，一个升级版游戏引擎，它包含 17 种用于调整游戏难度的设置，吞吐量达到 NetHack 学习环境的 2.1 倍（每线程可运行 64 局游戏），并集成了 Gym 和 Prime Intellect 的 Verifiers。我们通过重构 NLE 实现了这些功能，使其支持游戏状态的保存与恢复、可配置的游戏机制，以及嵌入现代 LLM 智能体框架（Prime Agent 和 Claude Code）中的自定义观测与动作接口。我们还提供了一个新指标 BAL$_{min}$，用于奖励在地牢深度与经验获取方面的均衡进展，该指标的设计灵感来自成功的人类玩家通关过程，旨在限制那些只顾下降而不积累经验的智能体所获得的奖励。

    arXiv:2612.06161v1 Announce Type: new  Abstract: NetHack remains a challenging benchmark for long-horizon decision-making despite extensive research employing reinforcement learning, imitation learning, and language-model agents. A substantial difficulty in NetHack derives from the lack of infrastructure surrounding the game. As a result, we present NetHack+, an upgraded game engine with 17 settings for varying game difficulty, 2.1x the throughput of the NetHack Learning Environment (NLE) at 64 games per thread, and integrations into Gym and Prime Intellect's Verifiers. We accomplish this by refactoring NLE to allow saving and restoring game state, configurable game mechanics, and custom observation and action interfaces embedded in modern LLM harnesses (Prime Agent and Claude Code). We also package a new metric BAL$_{min}$ to reward balanced progression in dungeon depth and experience, motivated by successful human runs and designed to limit rewards for agents that descend without gai
    
[^12]: USC AIHub：面向高等教育共享生成式AI基础设施的设计与实证特性分析

    USC AIHub: Design and Empirical Characterization of Shared Generative AI Infrastructure for Higher Education

    [https://arxiv.org/abs/2612.06141](https://arxiv.org/abs/2612.06141)

    本文提出了USC AIHub——一个基于四块H100 GPU、集成开源工具栈的大学自托管共享生成式AI平台，并通过学术问答、智能体编程、RAG和多模态图像理解四类工作负载的实证基准测试，系统表征了其在高等教育场景下的性能表现。

    

    高校面临着对生成式AI日益增长的需求，同时需要应对GPU算力容量、服务治理和模型集成方面的限制。我们提出了USC AIHub，这是一个由大学自托管的生成式AI服务，它将Open WebUI、LiteLLM、Ollama和vLLM集成在配备四块NVIDIA H100 GPU的服务器上。我们通过四类代表性工作负载对该平台进行特性表征：学术问答、智能体编程、检索增强生成（RAG）和多模态图像理解，并辅以并发推理基准测试。在跨五个模型的1,500个MMLU请求中，Nemotron实现了92.7%的端到端任务成功率，而GPT-OSS-20B达到91.3%的成功率，中位延迟为0.62秒。GPT-OSS-20B的直接生成通过了92.1%的HumanEval任务，优于所评估的Codex配置，同时所需运行时间显著更少，且在首次Codex运行中报告的token消耗也更少。RAG提高了任务成功率……

    arXiv:2612.06141v1 Announce Type: new  Abstract: Universities face growing demand for generative AI while managing constraints in GPU capacity, service governance, and model integration. We present USC AIHub, a university-hosted generative AI service integrating Open WebUI, LiteLLM, Ollama, and vLLM on a server equipped with four NVIDIA H100 GPUs. We characterize the platform through four representative workload families: academic question answering, agentic programming, retrieval-augmented generation (RAG), and multimodal image understanding, complemented by a concurrent inference benchmark.   On 1,500 MMLU requests across five models, Nemotron achieves 92.7\% end-to-end task success, while GPT-OSS-20B achieves 91.3% with a median latency of 0.62 seconds. Direct GPT-OSS-20B generation passes 92.1% of HumanEval tasks, outperforming the evaluated Codex configurations while requiring substantially less runtime and fewer reported tokens in the first Codex run. RAG improves task success fr
    
[^13]: 漂移监视器：仅在廉价智能体发生漂移时才调用更聪明的模型

    Drift Monitor: Calling a Smarter Model Only When a Cheaper Agent Drifts

    [https://arxiv.org/abs/2612.06122](https://arxiv.org/abs/2612.06122)

    提出Drift Monitor方法，通过微调3.35B开源模型从外部监控廉价智能体会话的漂移程度并给出0-100评分，仅在超过阈值时才调用更强的模型介入，将漂移检测AUROC从0.552提升至0.960，同时把对正常步骤的误报率从100%降至5.4%。

    

    更便宜的语言模型智能体虽然有能力，但更容易发生漂移：它们会偏离用户的请求，同时仍然产出看似合理的工作。让更聪明的模型审查每一步的成本比智能体本身还高，因此廉价智能体通常是在无人监督的状态下运行。我们微调了一个3.35B参数的开源模型tiny-aya-global，让它从外部读取智能体会话，并输出一个数字来表示工作偏离请求的程度。其数字概率可转换为0-100的分数；当分数超过阈值时，便调用更强的顾问模型。训练数据将16种漂移模式中的每一种与几乎相同、仅在用户授权内容上有所不同的“在轨”孪生样本配对，并以六个可见性级别呈现，此外还包含1,902个录制的真实会话，总计90,365行数据。在770个留出的真实会话上，AUROC从0.552提升至0.960，对正常步骤的误报率从100%降至5.4%。在相同提示下，两个前沿模型在相同召回率下产生的误报要多5-6倍。

    arXiv:2612.06122v1 Announce Type: cross  Abstract: Cheaper language-model agents are capable but drift more: they wander from what the user asked while still producing plausible work. Asking a smarter model to review every step costs more than the agent, so the cheap agent usually runs unwatched. We fine-tune a 3.35B open model, tiny-aya-global, to read an agent session from outside and emit one digit for how far the work has drifted from the request. Its digit probabilities give a 0-100 score; above a threshold, a stronger advisor model is called. Training data pairs each of 16 drift patterns with a near-identical on-course twin that differs only in what the user authorised, rendered at six levels of visibility, plus 1,902 recorded real sessions, 90,365 rows in all. On 770 held-out real sessions, AUROC rises from 0.552 to 0.960 and false alarms on clean steps fall from 100% to 5.4%. Given the same prompt, two frontier models raise 5-6 times more false alarms at equal recall. On a live
    
[^14]: 涌现符号还是推理捷径？

    Emergent Symbols or Reasoning Shortcuts?

    [https://arxiv.org/abs/2612.06114](https://arxiv.org/abs/2612.06114)

    该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。

    

    大语言模型能否在推理过程中真正自主形成符号表示？最近的研究在一个简单任务上给出了肯定的答案：模型会将"cat dog cat sun moon"续写为"sun"，将"cat dog dog sun moon"续写为"moon"。在内部，一个记录ABA或ABB模式中每个词元是A还是B的变量被视为涌现符号。然而，尚不清楚网络是从模式中读取角色，还是从词元本身读取角色——后者是神经符号学习中一种已知的推理捷径。我们证明了当训练数据无法区分这两种方式时会出现这种情况，例如当"cat"和"sun"总是作为A出现，而"dog"和"moon"总是作为B出现时。即使是常见的交换所有词元角色的测试，也可能被错误解所欺骗。语义损失、固定的符号程序以及使用交换后的内部状态进行训练都无法完全消除这些错误解，但添加带有……的训练提示（摘要在此处被截断）

    arXiv:2612.06114v1 Announce Type: new  Abstract: Can large language models truly form symbolic representations on their own during reasoning? Recent research provides a positive answer on a simple task. A model continues "cat dog cat sun moon" with "sun" and "cat dog dog sun moon" with "moon". Internally, a variable recording whether each token is A or B in an ABA or ABB pattern is considered an emergent symbol. It is unclear whether the network reads the role from the pattern or from the token itself, the latter being a known reasoning shortcut in neuro-symbolic learning. We prove when the training data cannot distinguish between these two approaches, for example, when "cat" and "sun" always appear as A, and "dog" and "moon" always appear as B. Even the common test of swapping all token roles can be fooled by a false solution. Semantic loss, fixed symbolic programs, and training with swapped internal states cannot completely eliminate these solutions, but adding training prompts with 
    
[^15]: HealthOpsBench：门诊神经科的行政工作

    HealthOpsBench: Administrative Work in Outpatient Neurology

    [https://arxiv.org/abs/2612.06078](https://arxiv.org/abs/2612.06078)

    本文推出HealthOpsBench基准，基于真实门诊神经科记录构建了40项行政任务（事先授权、理赔决定、转诊接收），评估显示即使是最好的前沿模型Gemini 4 Neon的综合完成率也仅为46.7%，表明智能体在医疗行政工作中仍有很大提升空间。

    

    医疗保健领域的智能体基准测试主要集中于临床工作，然而让医疗机构能够为患者诊治和收费的很大一部分工作是行政事务。我们推出了HealthOpsBench，这是来自美国门诊神经科的40项行政任务，基于真实医疗机构的去标识化记录构建：包括6项通过传真的事先授权、13项通过支付方门户的事先授权、12项理赔决定和9项转诊接收。要完成一项任务，智能体必须在就诊记录、行政记录、扫描文件和账单历史中查找并核对证据，然后交付后续环节所需的输出，例如可供提交的支付方表格，或提交或暂缓理赔的合理决定。智能体通过文件系统、FHIR兼容服务器，以及通过计算机操作来使用的模拟电子健康记录（EHR）和支付方门户来完成任务。六个前沿模型在每个任务上各进行了三次尝试。Gemini 4 Neon获得了最高的综合完成率（46.7%），其次是Claude Opus 5.5（42.1%）。

    arXiv:2612.06078v1 Announce Type: new  Abstract: Agent benchmarks in healthcare have focused largely on clinical work, yet much of what lets a practice treat and bill its patients is administrative. We introduce HealthOpsBench, 40 administrative tasks from US outpatient neurology built from de-identified records of real practices: 6 prior authorizations by fax, 13 by payer portal, 12 claim decisions and 9 referral intakes. To finish a task, an agent must find and reconcile evidence across visit notes, administrative notes, scanned documents and billing history, then deliver the output the next person needs, such as a payer form ready for submission or a justified decision to file or hold a claim. Agents work through a file system, a FHIR-compatible server, and a simulated EHR and payer portal that they operate by computer use. Six frontier models each made three attempts on every task. Gemini 4 Neon had the highest combined completion rate (46.7%), followed by Claude Opus 5.5 (42.1%), 
    
[^16]: 跨阿尔茨海默病连续谱的多语言分类：比较语言学特征与微调语言模型

    Multilingual classification across the Alzheimer's disease continuum comparing linguistic features with fine-tuned language models

    [https://arxiv.org/abs/2612.06063](https://arxiv.org/abs/2612.06063)

    该研究汇集英语、中文和希腊语共1,019份图片描述转录文本，在健康对照、轻度认知障碍与可能阿尔茨海默病的三组分类任务中，比较了特征型机器学习与多语言预训练模型的常规微调和提示微调，发现基于提示微调的多语言BERT表现最佳（宏F1达0.705）。

    

    语音和语言为阿尔茨海默病（AD）连续谱中的认知变化提供了可扩展、无创的信号，但在多语言环境下如何以计算方式最优地表示这些信息仍不明确。我们汇集了英语、中文和希腊语共1,019份图片描述转录文本，并比较了三种用于健康对照（HC）、轻度认知障碍（MCI）和可能阿尔茨海默病（pAD）三组分类的方法：一种结合词汇-形态句法、语义以及LLM作为评判者话语特征的特征型机器学习流程；多语言预训练语言模型的常规微调；以及基于提示的微调。使用全部特征族的特征型模型取得了0.568的宏F1分数。常规微调和基于提示的微调观测到的最高分数分别为0.700（XLM-RoBERTa-base）和0.705（多语言BERT）。0.005的差异仅为描述性。

    arXiv:2612.06063v1 Announce Type: new  Abstract: Speech and language provide scalable, non-invasive signals of cognitive change across the Alzheimer's disease (AD) continuum, but how such information is best represented computationally in multilingual settings remains unclear. We pooled 1,019 picture-description transcripts in English, Chinese, and Greek and compared three approaches for three-group classification of healthy controls (HC), mild cognitive impairment (MCI), and probable AD (pAD): a feature-based machine-learning pipeline combining lexical-morphosyntactic, semantic, and LLM-as-a-judge discourse features; conventional fine-tuning of multilingual pretrained language models; and prompt-based fine-tuning. The feature-based model using all feature families achieved a macro-F1 of 0.568. The highest observed scores for vanilla and prompt-based fine-tuning were 0.700 (XLM-RoBERTa-base) and 0.705 (multilingual BERT), respectively. The 0.005 difference is descriptive. The findings 
    
[^17]: 面向掩码扩散大语言模型的多跳注意力图采样方法

    Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs

    [https://arxiv.org/abs/2612.06029](https://arxiv.org/abs/2612.06029)

    提出GRID，一种无需训练的采样器，利用无参数的有效电阻度量聚合被掩码位置之间的直接和间接路径，突破现有方法仅考虑单跳关系的局限，提升掩码扩散大语言模型的解码质量，并引入Dep-Bench基准来评估采样器在多跳图结构上的性能。

    

    掩码扩散大语言模型可以通过并行解码加速语言生成，但如果解掩码出不兼容的词元组合，可能会降低生成质量。近期基于注意力的依赖感知采样器构建了一个图结构，其中被掩码的位置作为节点，边则对应直接的注意力图权重。尽管这些方法实现了令人瞩目的加速效果，但它们仅考虑图中的直接或单跳关系，而忽略了多跳连接性。我们提出了GRID——基于图电阻的独立解码——这是一种无需训练的采样器，它用有效电阻取代了直接边耦合分数。有效电阻是一种无参数的连接性度量方法，能够聚合被掩码位置之间的直接和间接路径。为了分析采样器在复杂多跳图结构上的表现，我们提出了Dep-Bench，这是一个受控基准测试，包含五个数据集，涵盖四种图结构以及不同深度的已知依赖关系。

    arXiv:2612.06029v1 Announce Type: new  Abstract: Masked Diffusion LLMs can accelerate language generation through parallel decoding, but unmasking incompatible token combinations can degrade quality. Recent attention-based dependency-aware samplers construct a graph where the masked positions are nodes and the edges correspond to direct attention map weights. Though achieving impressive acceleration, these consider only direct or single-hop relations in the graph, disregarding multi-hop connectivity. We introduce GRID -- Graph Resistance Independent Decoding -- a training-free sampler that replaces the direct-edge coupling score with effective resistance, a parameter-free connectivity measure that aggregates both direct and indirect routes between masked positions. To analyze how samplers perform on complex multi-hop graph structures, we introduce Dep-Bench, a controlled benchmark with five datasets spanning four graph structures and known dependencies at varying depths. On Dep-Bench, 
    
[^18]: 迈向从零开始训练你的语言流模型

    Towards Training Your Language Flow Model from Scratch

    [https://arxiv.org/abs/2612.06003](https://arxiv.org/abs/2612.06003)

    该论文提出了从零训练语言流模型的可扩展方案，其训练的8B模型FLUNG在数学推理、代码生成和指令遵循上可与开源离散扩散基线相竞争，且在并行解码下保持质量并能蒸馏加速高达13倍。

    

    我们提出了一种从零开始训练语言流模型的可扩展方案，该方案针对语言的离散特性而设计，并以“词元在何种噪声水平下可从其带噪嵌入中被解码出来”的分析为指导。基于这一方案，我们使用变分流匹配在约1万亿文本词元上训练了FLUNG 8B模型，且仅使用开源数据。在一项受控的1B规模对比实验中——数据、分词器和训练预算完全相同——流模型在并行解码下保持质量的能力远优于离散扩散模型。我们的8B模型在数学推理、代码生成和指令遵循方面可与开源离散扩散基线相媲美，同时在激进的并行解码下仍能保持其质量。此外，该模型可通过蒸馏实现相比完整模型高达13倍的加速。本工作的目标是将语言流带出概念验证阶段，并证明其是一种可行的方法。

    arXiv:2612.06003v1 Announce Type: new  Abstract: We give a scalable recipe for training language flow models from scratch, geared toward the discrete nature of language and guided by an analysis of the noise level at which a token becomes decodable from its noisy embedding. With this recipe, we train FLUNG 8B with variational flow matching on roughly 1T text tokens and on open-source data only. In a controlled comparison at 1B scale, with identical data, tokenizer and training budget, the flow model keeps its quality under parallel decoding far better than discrete diffusion. Our 8B model is competitive with open-source discrete diffusion baselines in mathematical reasoning, code generation and instruction following, while preserving its quality under aggressive parallel decoding. Furthermore, it can be distilled to reach speed-ups of up to 13x compared to the full model. The aim of this work is to take language flow beyond the proof-of-concept stage and demonstrate that it is a viable
    
[^19]: RLVR让智能体赢得更多，但不一定使推理更可靠

    RLVR Makes Agents Win More, but Not Necessarily Reason More Reliably

    [https://arxiv.org/abs/2612.06002](https://arxiv.org/abs/2612.06002)

    RLVR虽然能显著提升智能体的任务成功率，但任务性能的提升并不等同于推理轨迹可靠性的提升，后者需要从观察接地性、推理-动作连贯性和时间一致性三个维度单独评估。

    

    基于可验证奖励的强化学习（RLVR）能够显著提升语言智能体和视觉语言智能体的任务性能。然而，结果层面的提升并不能反映智能体可见推理的质量。在交互式环境中，随着观察和动作结果的不断累积，这一担忧贯穿多个回合，因此评估智能体能否可靠地维护对当前交互过程的持续记录变得尤为重要，尤其是当其推理轨迹被用于人类理解或审计监督时。为满足这一需求，我们系统地评估了RLVR全过程中交互式智能体的推理轨迹，将推理轨迹可靠性作为一个多维目标，并通过三个评价准则加以操作化：与当前观察的接地性、推理与所选动作之间的连贯性，以及与交互历史的时间一致性。实证结果表明，任务性能与轨迹可靠性可能会同步提升……（原文在此处截断）

    arXiv:2612.06002v1 Announce Type: new  Abstract: Reinforcement learning from verifiable rewards (RLVR) can substantially improve the task performance of language and vision-language agents. Yet outcome gains do not reveal the quality of an agent's visible reasoning. In interactive settings, this concern extends across turns as observations and action outcomes accumulate, making it important to assess how reliably an agent maintains a running account of the ongoing interaction, especially when its traces are used for human understanding or auditor oversight. To address this need, we systematically evaluate reasoning traces from interactive agents throughout RLVR, with reasoning trace reliability as a multidimensional target operationalized by three rubrics: grounding in the current observation, coherence between reasoning and the selected action, and temporal consistency with interaction history. Empirical results show that task performance and trace reliability may improve together acr
    
[^20]: 测试基于大语言模型的模拟病人中的安全关键匹配组件：盲测集、过拟合阈值与级联方法

    Testing a Safety-Critical Matching Component of an LLM-Based Simulated Patient: Blind Test Sets, Overfitted Cut-offs and a Cascade

    [https://arxiv.org/abs/2612.05991](https://arxiv.org/abs/2612.05991)

    该论文提出了一种基于规格说明而非代码构建盲测集的方法，用于测试大语言模型模拟精神科病人中安全关键的匹配组件，成功暴露了可能导致病人否认自杀相关信息的匹配缺陷。

    

    决定大语言模型应用可以说什么内容的组件属于普通软件，需要进行测试，但其正确行为是由语义定义的，因此没有任何规格说明能够列出其全部输入。我们报告了一项测试此类组件的案例研究：Rapport（一个口语化的模拟精神科病人）中的匹配器，它负责判断学生的提问涉及病人的哪段记忆。如果该匹配器遗漏了关于自杀想法、计划或手段的问题，代码可能会让病人否认本应透露的信息。在模拟器评估期间记录的8个缺陷中，有4个是匹配故障，其中包括全部3个被评为主要级别的缺陷；每个缺陷都是通过添加关键词并针对某一种措辞添加回归测试来修复的。我们基于规格说明而非代码构建了测试判定器：一个包含512个医生提问的盲测集，覆盖四个案例，由一位从未接触过匹配规则的撰写者根据每段记忆的含义编写，并通过校验和划分为调参集与测试集两部分。

    arXiv:2612.05991v1 Announce Type: cross  Abstract: Components that decide what an LLM application may say are ordinary software and need tests, but their correct behaviour is defined by meaning, so no specification lists their inputs. We report a case study of testing one such component: the matcher in Rapport, a spoken simulated psychiatric patient, which decides which of the patient's memories a student's question is about. If it misses a question about suicidal thoughts, plans or means, the code can let the patient deny something it should disclose. Of the 8 bugs logged during the simulator's evaluation, 4 were matching faults, including all 3 rated major; each was fixed by adding keywords and a regression test for one wording. We built the test oracle from the specification instead of the code: a blind test set of 512 doctor questions over four cases written from what each memory means by a writer that never saw the matching rules, split by checksum into tuning and test halves. On 
    
[^21]: 使用大语言模型优化简历会扰乱招聘中的候选人排名

    Resume optimization with large language models disrupts candidate rankings in recruitment

    [https://arxiv.org/abs/2612.05930](https://arxiv.org/abs/2612.05930)

    该研究首次揭示了求职者用大语言模型批量改写简历会虚高简历与职位的匹配度、使竞争简历趋同，从而扰乱基于算法筛选的候选人排名。

    

    求职者如今可以使用生成式人工智能来针对任何职位定制简历，而雇主也越来越多地使用自动化相似度评分来筛选求职者。如果许多求职者都针对同一职位进行优化，那么能够区分他们的信息还剩下多少？先前的研究考察了总体招聘结果、策略性使用人工智能下的公平性以及改写简历中出现的幻觉内容，但尚未研究改写如何改变谁排名靠前，以及这种变化中有多少来自原始简历并不支持的内容。我们使用早于ChatGPT出现的真实简历和职位发布，针对八个职业，在四种提示策略下，模拟三个开源权重大语言模型进行十轮连续改写，并以简历与职位的相似度作为算法筛选的代理指标。改写使每份简历看起来与其目标职位更加匹配，使相互竞争的简历变得更加相似，并且仅需一轮改写就会替换超过一半……（原文摘要在此处截断）

    arXiv:2612.05930v1 Announce Type: cross  Abstract: Job applicants can now use generative AI to tailor their resumes to any posting, while employers increasingly screen applicants with automated similarity scores. If many applicants optimize for the same posting, what remains of the information that sets them apart? Earlier work has studied aggregate hiring outcomes, fairness under strategic AI use, and hallucinated content in rewritten resumes, but not how rewriting changes who ranks at the top, or how much of that change comes from content the original resume does not support. Using real resumes and job postings that predate ChatGPT, we simulate ten successive rewriting steps by three open-weight language models, under four prompting strategies, for eight occupations, with resume-job similarity as a proxy for algorithmic screening. Rewriting makes each resume look like a better match to its posting, makes competing resumes more alike, and, after a single step, replaces more than half 
    
[^22]: 推理配置能挽回多少权重空间编辑的收益？——对 Qwen3.5-0.8B 的一项预注册检验

    How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B

    [https://arxiv.org/abs/2612.05890](https://arxiv.org/abs/2612.05890)

    本文通过预注册实验复现检验发现，未编辑的 Qwen3.5-0.8B 在默认关闭思考模式下即可挽回所谓“免训练权重编辑”所宣称准确率提升的 82%，且关闭思考时编辑与否统计上无显著差异，说明该编辑收益很大程度依赖于开启思考模式带来的额外推理开销。

    

    MIT CSAIL 的研究人员在 2026 年 11 月报告称，GPT-6 Astra 在不进行任何训练的情况下编辑了小型推理模型 Qwen3.5-0.8B 的 131,072 个权重，使该模型在思考模式下的 MATH-500 准确率从 7.9% 提升至 48.1%。原作者将这一提升归因于修复推理循环。但他们的评估并未报告关闭思考模式（即模型默认模式）下的表现。我们对这一比较进行了预注册并实际执行：原作者开启思考模式下的两个分数均成功复现；而在模型卡规定的关闭思考基准配置下，未编辑模型达到 43.4%，挽回了未编辑与已编辑开启思考配置之间准确率差距的 82%。已编辑的开启思考配置仍保留 7.85 个百分点的优势，超出了预注册的 5 个百分点门槛，但每个答案生成的 token 数量是后者的 5.9 倍。在关闭思考模式下，已编辑与未编辑模型在该门槛内统计上等价。在 MATH-500 上……

    arXiv:2612.05890v1 Announce Type: new  Abstract: MIT CSAIL researchers reported in November 2026 that GPT-6 Astra, editing 131,072 weights of the small reasoning model Qwen3.5-0.8B without training, raised its MATH-500 accuracy from 7.9 to 48.1 percent in thinking mode. The authors attribute the gain to repairing reasoning loops. Their evaluation did not report the model with thinking off, which is its default mode. We preregistered and ran that comparison. Both of the authors' thinking-on scores reproduced. Under the model card's non-thinking benchmark configuration, the unedited model reached 43.4 percent, recovering 82 percent of the accuracy gap between the unedited and edited thinking-on configurations. The edited thinking-on configuration kept a 7.85-point advantage over it, beyond the preregistered 5-point margin, while generating 5.9 times as many tokens per answer. With thinking off, edited and unedited models were statistically equivalent within that margin. On MATH-500, the 
    
[^23]: Cutivis：面向皮肤病识别与诊断支持的多模态决策模型

    Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support

    [https://arxiv.org/abs/2612.05874](https://arxiv.org/abs/2612.05874)

    Cutivis是首个专为皮肤科设计的多模态决策模型，通过对皮肤病照片的封闭式问答在单次前向传播中输出答案及其置信度，在准确率和校准性能上均达到最优。

    

    皮肤病十分常见，患者在决定是否就医之前，往往会自行评估皮肤病变。我们将这一初步评估过程框架化为针对皮肤病照片的一系列封闭式问题，每个问题都需要给出答案以及相应的置信度。在这项工作中，我们提出了Cutivis，这是首个专门面向皮肤科领域的决策模型。该模型是通过在基于Qwen3.8-27B骨干网络构建的决策模型JEV-27B-VL上进一步后训练而获得的。对于用户提交的每个基于图像的查询，Cutivis可在单次因果前向传播中计算出候选答案的概率分布。我们在基于Derm1M数据集构建的六种问题类型上对Cutivis进行了评估：其中三种为多选题格式，三种为是/否格式。大量实验表明，Cutivis在两种格式下均取得了最高的总体准确率，并在所有报告的校准指标上表现出最佳校准性能。此外，在回答（摘要在此处截断）

    arXiv:2612.05874v1 Announce Type: cross  Abstract: Skin diseases are common, and patients often assess skin lesions themselves before deciding whether to seek medical care. We frame this initial assessment as a set of closed-ended questions about a dermatological photograph, each requiring an answer together with an associated confidence. In this work, we present Cutivis, the first decision model specialized for dermatology. It is obtained by further post-training JEV-27B-VL, a decision model built on the Qwen3.8-27B backbone. For each user-submitted image-based query, Cutivis computes a probability distribution over the candidate answers in a single causal forward pass. We evaluate Cutivis on six question types built from Derm1M: three in a multiple-choice format and three in a yes/no format. Extensive experiments demonstrate that our Cutivis achieves the highest overall accuracy in both formats and the best calibration across all reported calibration metrics. Moreover, under an answe
    
[^24]: 擦除指数：你的模型仍然记得它“遗忘”的内容

    The Erasure Index: Your Model Still Remembers What It Unlearned

    [https://arxiv.org/abs/2612.05870](https://arxiv.org/abs/2612.05870)

    论文提出“擦除指数”（EI）指标，通过测量重新学习已遗忘知识的成本，证明当前的大模型遗忘方法实际上只是隐藏而非真正移除了模型中的知识。

    

    遗忘基准测试检查模型是否停止产生目标事实，但这无法区分被移除的知识和被隐藏的知识。我们证明了重新学习的成本可以区分这两者。擦除指数将模型重新学习已遗忘事实所需的步数除以其在遗忘前学习虚构事实所需的步数。我们对三个模型系列（4B至8B）、六种遗忘方法和三个事实问答基准进行了审计，在将每个模型微调以回答遗忘事实和保留事实之后。在可以判定的情况下，事实是被隐藏的，而不是被移除的。在TOFU数据集上，干净遗忘的检查点重新学习事实所需的步数仅为从未学过这些事实的模型所需步数的16-31%。在遗忘事实的一半上进行训练可以部分恢复另一半，而重复提问可以将某个检查点的遗忘召回率从0.08提升到0.78。在24个在每个随机种子下都干净遗忘的配置中，有15个配置在所有种子下重新学习遗忘事实的速度都快于学习一个小型虚构事实集的速度。

    arXiv:2612.05870v1 Announce Type: new  Abstract: Unlearning benchmarks check whether a model stops producing target facts, which cannot separate removed from hidden knowledge. We show that the cost of relearning can tell them apart. The Erasure Index (EI) divides the steps to relearn forgotten facts by the steps the model needed before unlearning to learn invented facts. We audit three model families (4B to 8B), six methods and three factual question-answering benchmarks, after fine-tuning each model to answer the forget and retain facts. Where this can be settled, facts are hidden, not removed. On TOFU, checkpoints that forget cleanly relearn facts in 16-31% of the steps a model trained without them needs. Training on half the forgotten facts restores some of the other half, and repeating the question lifts one checkpoint's forget recall from 0.08 to 0.78. Of the 24 configurations that forget cleanly at every seed, 15 relearn faster than a small invented set is learned, at all seeds. 
    
[^25]: TurnBench（v1）无需预测话轮转换即可被“解决”：对话轮转换基准测试的启示

    TurnBench (v1) Can Be Solved Without Predicting Turn-Taking: Lessons for Turn-Taking Benchmarks

    [https://arxiv.org/abs/2612.05869](https://arxiv.org/abs/2612.05869)

    该论文揭示了 TurnBench 基准评分方式的重大缺陷：简单的因果语音活动规则无需预测话轮转换就能获得接近满分的成绩，其更严格的事件式变体仍存在正负例过滤不对称的问题，作者据此提出了改进评分方案。

    

    TurnBench 是一个新近提出的用于话轮结束（EOT）与打断（INT）检测的基准测试。我们证明，在其原始评分方式（即现在的 v1）下，无需真正预测话轮转换即可获得接近满分的成绩：基于语音活动的因果规则在误报上限约束内达到了 0.984（EOT）和 0.997（INT）的召回率（在使用留出集选择并加入边际余量时为 0.965 和 0.978），而预测模型——TurnBench 语音活动投影（VAP）基线——仅带来微小的额外提升。由于系统可以同时观察两位说话者，且窗口保持开放长达 3 秒，因此一旦对方开始说话就能检测到话轮结束，一旦听者说话足够久就能检测到打断。该评分方式还允许每个事件进行多次预测、对每个片段的误报数量设置上限，并且完全忽略延迟。一种更严格的基于事件的评分变体虽然消除了这些捷径，却又引入了另一个问题：正例与负例的过滤方式不同，导致一个简单的语音活动门控就能使 VAP 的分数翻倍。我们转而提出……

    arXiv:2612.05869v1 Announce Type: cross  Abstract: TurnBench is a recent benchmark for end-of-turn (EOT) and interruption (INT) detection. We show that under its original scoring (now v1), near-perfect scores are possible without predicting turn-taking: causal rules on voice activity reach recall of 0.984 (EOT) and 0.997 (INT) under the false-positive ceiling (0.965 and 0.978 with held-out selection and a margin), while a predictive model, the TurnBench voice activity projection (VAP) baseline, adds little. Because systems observe both speakers and windows stay open for up to 3 s, turn ends can be detected once the other speaker talks, and interruptions once the listener has talked long enough. The scoring also allows many predictions per event, caps false positives per span, and ignores latency. A stricter event-based variant removes these shortcuts but adds another: positives and negatives are filtered differently, so a voice-activity gate doubles VAP's score. We instead propose scor
    
[^26]: 面向计算社会科学的大语言模型

    Large Language Models for Computational Social Science

    [https://arxiv.org/abs/2612.05848](https://arxiv.org/abs/2612.05848)

    大语言模型正以研究对象、助手、合作者和评估者四种角色变革计算社会科学，加速科学发现并催生新的方法论范式，但仍面临因果推断困难、伦理风险及再现社会复杂性能力未经验证等关键挑战。

    

    大语言模型正在变革计算社会科学。本综述考察了大语言模型目前在研究中扮演的四种不同角色：模拟人类行为的研究对象、自动化分析的助手、生成假设的合作者，以及审查并提升研究质量的评估者。我们分析了社会学、政治学、心理学、人类学、经济学及相关领域的最新进展，揭示了大语言模型如何加速科学发现，同时催生新的方法论范式。这一变革恰逢社会本身日益被AI智能体所充斥——这使得大语言模型既是我们的研究工具，又成为真实的研究对象。然而，根本性挑战依然存在：大语言模型在因果推断方面存在困难，引发了关于隐私和虚假信息的紧迫伦理问题，且其再现社会复杂性的能力仍然参差不齐、未经充分验证。我们指出了利用大语言模型能力的关键研究方向。

    arXiv:2612.05848v1 Announce Type: cross  Abstract: Large language models (LLMs) are transforming computational social science. This review examines how LLMs now serve four distinct research roles: subjects that simulate human behaviour, assistants that automate analysis, collaborators that generate hypotheses, and evaluators that audit and improve research quality. We analyze recent advances across sociology, political science, psychology, anthropology, economics, and related fields, revealing how LLMs accelerate discovery while creating new methodological paradigms. This transformation arrives as society itself becomes saturated with AI agents--making LLMs both our research tools and authentic research subjects. Yet fundamental challenges persist. LLMs struggle with causal inference, raise urgent ethical concerns about privacy and misinformation, and their ability to reproduce social complexity remains uneven and unproven. We identify critical research directions for harnessing LLMs' 
    
[^27]: 用于建模第二语言模型中跨语言迁移的词汇适应

    Vocabulary Adaptation for Modeling Cross-Lingual Transfer in Second Language Models

    [https://arxiv.org/abs/2612.05816](https://arxiv.org/abs/2612.05816)

    本研究发现在第一语言习得完成之后再引入双语词表，比以往在训练前采用共享双语词表的做法更能有效捕捉第二语言模型中的跨语言迁移效应。

    

    第二语言习得中的一个核心现象是跨语言迁移：学习者的第一语言（L1）知识会影响其对第二语言（L2）的习得与在线加工过程。这种迁移效应在词汇层面尤为明显。然而，当前对第二语言习得进行建模的方法通常将词表构建视为一种默认设计，而非主动塑造跨语言迁移的因素。在这项工作中，我们比较了将L2词汇引入现有L1表示空间的不同条件，并评估了这些条件对L2模型形态句法能力的影响，以及模型困惑度（surprisal）在多大程度上能够预测人类L2读者的眼动指标。以往研究通常在L1训练之前就采用共享的双语词表，而我们的研究表明，在L1习得完成之后再引入双语词表，对于捕捉跨语言迁移至关重要。

    arXiv:2612.05816v1 Announce Type: new  Abstract: A central phenomenon in second language acquisition is cross-lingual transfer: knowledge from a learner's first language (L1) influences their acquisition and online processing of a second language (L2). Transfer effects are particularly noticeable on the lexical level. However, current approaches to modeling second language acquisition typically treat vocabulary construction as a default design rather than a factor that actively shapes cross-lingual transfer. In this work, we compare different conditions for introducing L2 vocabulary into the existing L1 representation space. We evaluate their impact on both the morphosyntactic proficiency of L2 models and the extent to which model surprisal predicts eye-tracking measures from human L2 readers. While previous work commonly adopts a shared bilingual vocabulary before L1 training, we show that introducing the bilingual vocabulary after L1 acquisition is crucial for capturing cross-lingual
    
[^28]: 词语还是语境？由惊奇度轨迹构建的词级标签究竟测量了什么

    Words or Contexts? What Word-Level Labels Built from Surprisal Trajectories Measure

    [https://arxiv.org/abs/2612.05791](https://arxiv.org/abs/2612.05791)

    该论文揭示了基于语言模型训练中词语惊奇度轨迹构建的词级标签（如斜率、最终水平或类别）主要反映的是所采样的语境而非词语本身的特性，并建议在解释词间差异前应报告词间信度、分别呈现词特定与语境特定成分，并检验类别标签在不同语境抽样下的一致性。

    

    关于语言模型如何学习词语的研究通常会追踪训练过程中单个词的惊奇度变化，并用斜率、最终水平或类别来总结每条轨迹。我们表明，这类总结往往更多反映了为该词采样的语境，而非词语本身。大多数词都是低频词，因此其均值建立在很少的语境之上，难以有效区分不同的词；一旦将惊奇度分解为词特定项和语境特定项，其测得的趋势很大程度上并不依赖于前者；在一套已发表的词类别集合中，几乎所有被归入非典型类别的词都建立在少于五个语境的基础上，并且当重新抽取掩码位置时，这些类别结果会发生变化。我们建议，在解释词间差异之前，应报告总结指标的词间信度、分别报告其词特定项与语境特定项，并且对于类别标签，应报告其在独立抽取的语境上的一致性。

    arXiv:2612.05791v1 Announce Type: new  Abstract: Studies of how language models learn words often follow the surprisal of individual words across training and summarise each trajectory by a slope, a final level or a category. We show that such summaries often reflect the contexts sampled for a word more than the word itself. Most words are rare, so their means rest on few contexts and separate words poorly; once surprisal is split into a word-specific and a context-specific term, its measured trend owes little to the first; and in a published set of word categories, nearly all the words placed in atypical categories rest on fewer than five contexts, and they change when the mask positions are drawn again. We recommend reporting, before interpreting differences between words, the between-word reliability of a summary, its word-specific and context-specific terms separately and, for categorical labels, their agreement across independent draws of contexts.
    
[^29]: VALAA：在基于大语言模型的信息抽取主动学习中学习何时信任标注

    VALAA: Learning When to Trust Annotations in LLM-based Active Learning for Information Extraction

    [https://arxiv.org/abs/2612.05780](https://arxiv.org/abs/2612.05780)

    VALAA框架通过学习何时信任LLM生成的标注来选择信息丰富且可靠的样本并缓解标签噪声，在命名实体识别和事件检测任务的大规模评估中超越了以往基于LLM的主动学习框架。

    

    收集高质量的标注数据仍然是训练监督式NLP模型的主要瓶颈。基于大语言模型（LLM）的主动学习（AL）通过减少人工标注的需求，为解决这一问题提供了有前景的方法。然而，LLM生成的噪声标签常常限制了性能的提升，尤其是在序列标注等具有挑战性的任务上。为解决这一问题，我们提出了VALAA，这是一种新颖的框架，能够帮助选择信息丰富且可靠的标注并缓解标签噪声。我们进一步对LLM标注引入的噪声进行了深入分析，并表明VALAA能够有效减少不同类型的噪声。我们通过在两个信息抽取任务（命名实体识别和事件检测）上、跨四个数据集和三个开源权重LLM的大规模评估，证明了我们的框架优于以往基于LLM的主动学习框架。

    arXiv:2612.05780v1 Announce Type: new  Abstract: Collecting high-quality labeled data remains a major bottleneck in training supervised NLP models. LLM-based Active Learning (AL) offers a promising approach to this problem by reducing the need for human annotation. However, noisy labels generated by LLMs often limit performance gains, particularly on challenging tasks such as sequence labeling. To address this issue, we introduce VALAA, a novel framework that helps select informative and reliable annotations and mitigate label noise. We further propose an in-depth analysis of the noise introduced by LLM annotations and show that VALAA effectively reduces the different types of noise. We demonstrate that our framework outperforms previous LLM-based AL frameworks with a large-scale evaluation across two information extraction tasks, Named Entity Recognition and Event Detection, on four datasets and for three open-weight LLMs.
    
[^30]: CommonsWire：一个涵盖50种语言、持续维护且经版权核验的开放许可新闻语料库

    CommonsWire: A Maintained, Rights-Checked Corpus of Openly Licensed News in 50 Languages

    [https://arxiv.org/abs/2612.05772](https://arxiv.org/abs/2612.05772)

    CommonsWire是一个涵盖50种语言、共297,287篇文章的开放许可新闻全文语料库，通过逐条记录许可信息与署名要求、并依据四点规则核查来源，系统性地解决了大规模收集开放新闻时的版权核验与署名合规问题。

    

    新闻文本研究通常依赖于无法共享的文章，因为大多数出版商保留其作品的版权。一些新闻机构在知识共享许可或公有领域下发布其文章，但大规模收集这些文章会引发许可标签无法回答的问题：某一特定日期适用哪种许可、出版商转载了哪些他人的文章、署名必须注明谁的名字，以及文章在收集后被更正或删除时该如何处理。CommonsWire正是围绕这些问题构建的开放许可新闻全文语料库。版本0.3.0包含来自九家出版商和62个来源的50种语言的297,287篇文章（1.418亿词），发布时间跨度为2001年至2026年。每一条数据都带有其自身的许可信息以及出版商要求的署名。一个来源只有在出版商的页面经过四点规则核查后才会被纳入语料库，此外还设有包含151家出版商和语言相关信息的注册表（摘要在此处截断）。

    arXiv:2612.05772v1 Announce Type: new  Abstract: Research on news text often rests on articles that cannot be shared, because most publishers keep the copyright in their work. Some newsrooms release their articles under Creative Commons licenses or into the public domain, but collecting them at scale raises questions that a license tag does not answer: which license applies on a given date, which articles a publisher republished from others, whose name the credit must carry, and what happens when an article is corrected or removed after it was collected. CommonsWire is a full-text corpus of openly licensed news built around those questions. Version 0.3.0 holds 297,287 articles (141.8 million words) in 50 languages from nine publishers and 62 sources, published from 2001 to 2026. Each row carries its own license and the credit line its publisher asks for. A source enters only after its publisher's own pages are read against a four-point rule, and a registry of 151 publishers and languag
    
[^31]: 第二意见还是回声？测量大语言模型同行评审各阶段的共同错误

    Second Opinions or Echoes? Measuring Shared Errors Across LLM Peer Review Stages

    [https://arxiv.org/abs/2612.05742](https://arxiv.org/abs/2612.05742)

    八个来自不同模型家族的大语言模型审稿人集体评分能力仅相当于2.4-3.0名人类审稿人，它们之间存在高度相关的共同错误，且这种共同错误在同行评审的各个阶段持续存在。

    

    同行评审委员会依赖于独立的审稿人来发现不同的弱点并相互纠正。我们测试了由来自不同模型家族的多达八个大语言模型（LLM）审稿人组成的评审小组是否也能做到这一点。在2021至2025年间提交给六个机器学习会议的1,404篇论文中，我们将LLM评分与四个阶段的人类评判记录进行了对比：独立评审、反驳、讨论以及领域主席决定。单个LLM的评分与人类审稿人的一致性不亚于人类审稿人彼此之间的一致性，其中Kimi K3表现最强。令人惊讶的是，八个LLM对论文的评分能力仅相当于2.4-3.0名人类审稿人：即使将它们的评分汇总，它们仍会遗漏人类提出的33-47%的弱点，而且它们评分错误之间的相关性是人类审稿人的两到四倍。在反驳、讨论和领域主席决定等阶段，这些LLM审稿人的评分共同变动，其共同错误持续存在。我们测试了六种补救措施，例如多样化模型选择、突出被遗漏的弱点、以及抑制（原文在此处截断）。

    arXiv:2612.05742v1 Announce Type: new  Abstract: Peer review committees rely on independent reviewers to catch different weaknesses and correct one another. We test whether this holds for panels of up to eight LLM reviewers from different model families. Across 1,404 submissions to six machine learning conferences (2021-2025), we compare against recorded human judgments from four stages: independent review, rebuttal, discussion, and area chair decision. Individual LLM scores agree with human reviewers as well as other humans, with Kimi K3 the strongest. Surprisingly, eight LLMs score papers only as well as 2.4-3.0 human reviewers: even pooled, they miss 33-47% of human-raised weaknesses, and their scoring errors are two to four times as correlated as human reviewers'. Through rebuttal, discussion, and the area chair's decision, the reviewers move together and their shared errors persist. We test six remedies, such as diversifying models, highlighting missed weaknesses, and discouraging
    
[^32]: 大语言模型上增强的两阶段成员推断攻击

    Enhanced Two-Phase Membership Inference Attacks on Large Language Models

    [https://arxiv.org/abs/2612.05728](https://arxiv.org/abs/2612.05728)

    提出增强型两阶段成员推断攻击方法ETP-MIA，证明即使对短文本也能可靠检测大语言模型的训练数据记忆，并成功审计出LLaMA3-70B预训练数据中包含受版权保护的书籍。

    

    针对大语言模型（LLMs）的成员推断攻击通过识别特定数据样本是否包含在模型的训练数据集中来危害隐私，其利用了LLMs会记住其训练数据的经验观察。成员推断攻击的目标是在推理阶段检测出一个表明数据是否被记忆的信号。然而，现有研究质疑成员推断攻击在LLMs上是否可靠有效，即使有效，也需要大量文档。在这项工作中，我们解决了两个悬而未决的问题。第一，通过提出显著优于现有最先进方法的ETP-MIA，我们证明了成员推断攻击即使对于较短长度的目标文本也能在LLMs上有效。第二，我们在一个具有挑战性的真实场景中测试ETP-MIA，审计LLaMA3-70B是否使用了受版权保护的书籍。我们识别出几本书，其记忆信号与预训练数据中的成员资格相符，并且我们……（原文摘要在此处截断）

    arXiv:2612.05728v1 Announce Type: new  Abstract: Membership inference attacks (MIAs) on large language models (LLMs) compromise privacy by identifying whether a specific data sample was included in the model's training dataset, exploiting the empirical observation that LLMs remember the data they were trained on. The goal of MIA is to detect a signal during the inference phase that indicates whether the data were memorized. However, existing research doubts that MIA works reliably on LLMs, and if so, it requires a large number of documents. In this work, we address two open questions. First, by proposing ETP-MIA which significantly outperforms the existing state of the art, we demonstrate that the MIA works on LLMs even on short lengths of target text. Second, we test ETP-MIA in a challenging real-world scenario by auditing LLaMA3-70B for the use of copyrighted books. We identify several books whose memorization signals are consistent with membership in the pre-training data, and we sh
    
[^33]: SensiDiff：将结构化文本比较蒸馏到编码器模型中

    SensiDiff: Distilling Structured Text Comparison into Encoder Models

    [https://arxiv.org/abs/2612.05725](https://arxiv.org/abs/2612.05725)

    本文提出SensiDiff方法，通过“蒸馏加领域内微调”的两阶段训练，将LLM标注跨语言文本差异的能力压缩到编码器模型中，使最佳编码器达到教师LLM 86%-96%的准确度并具备跨语言迁移能力。

    

    近期的大语言模型（LLM）能够以高准确度比较并标注文本的不同语言版本——我们的评估表明，它们可以预测一种类似diff的数据结构，用以可视化跨语言文本版本之间的差异。然而，这一过程对于实时应用而言过于缓慢，这促使我们将其蒸馏到更高效的架构中。本文提出了一族编码器模型，这些模型基于LLM标注的英语与42种其他语言之间的句子对进行训练。我们首先将这些标注蒸馏到编码器中，然后在领域内标签上进行微调。在两个文本领域的实验表明，这种两阶段训练提高了下游任务的准确度，并实现了跨语言迁移。总体而言，最佳的编码器模型达到了LLM教师模型准确度的86%-96%。然而，跨领域的迁移对编码器模型而言仍然是一个挑战。

    arXiv:2612.05725v1 Announce Type: new  Abstract: Recent LLMs can compare and annotate different language versions of a text with high accuracy -- our evaluation shows that they can predict a diff-like data structure that visualizes differences between cross-lingual text versions. However, this process is too slow for real-time applications, which motivates distillation into a more efficient architecture. This paper presents a family of encoder models trained on LLM-annotated sentence pairs between English and 42 other languages. We first distill these annotations into the encoder, then fine-tune on in-domain labels. Experiments on two text domains show that this two-stage training improves downstream accuracy and enables cross-lingual transfer. Overall, the best encoder model reaches 86%-96% of the LLM teacher's accuracy. However, transfer between domains remains a challenge for encoder models.
    
[^34]: ARISE：理解失效模式并提升RLT在实际应用中的性能

    ARISE: Understanding Failure Modes and Improving the Performance of RLT in Practice

    [https://arxiv.org/abs/2612.05720](https://arxiv.org/abs/2612.05720)

    该论文分析了RLT在实践中出现的失效模式（如Critic黑客攻击和失败的能力继承），并提出ARISE训练方案来防止这些失效，从而将性能提升至超越RLT原有水平。

    

    arXiv:2612.05720v1 公告类型：新  摘要：在线强化学习（RL）可以提升预训练视觉-语言-动作（VLA）模型多样化的操作能力，尤其是在毫米级精度对齐任务上，但直接对完整模型进行在线微调成本高昂，且可能损害其预训练能力。RL Token（RLT）规避了这一成本：它保持VLA模型冻结，仅基于其特征的紧凑token读取来学习一个小型actor-critic网络，在仅仅几个小时的在线练习后就能提升成功率和执行速度。然而，这些改进在实践中并不总能实现：在我们的实验中，RLT的公开实现RLInf可能完全无法学习，表现出诸如Critic黑客攻击和失败的能力继承等失效模式。我们通过受控实验分析了每种失效是如何产生的，并提出了基于成功经验的锚定残差改进（ARISE），这是一种能够防止这些失效并将性能提升至超越RLT水平的训练方案。

    arXiv:2612.05720v1 Announce Type: new  Abstract: Online reinforcement learning (RL) can improve the diverse manipulation capabilities of pretrained vision-language-action (VLA) models, especially in millimeter-level precision alignment, but directly fine-tuning the full model online is expensive and can erode pretrained competence. RL Token (RLT) sidesteps this cost: it keeps the VLA frozen and learns a small actor-critic over a compact token readout of its features, raising success rates and execution speed after only a few hours of online practice. However, these improvements do not always materialize in practice: in our experiments, the public RLInf implementation of RLT can fail to learn at all, exhibiting failure modes such as Critic hacking and failed capability inheritance. We analyze how each failure arises in controlled experiments and propose Anchored Residual Improvement from Successful Experience (ARISE), a training recipe that prevents these failures and improves beyond RL
    
[^35]: 大语言模型智能体轨迹分析综述：从失败归因到系统增强

    A Survey for LLM Agent Trajectory Analysis: From Failure Attribution to Enhancement

    [https://arxiv.org/abs/2612.05702](https://arxiv.org/abs/2612.05702)

    本综述系统梳理了2025年至2026年间的55篇文献，从失败分类、失败归因、系统增强与优化、轨迹监控分析工具以及数据集基准五个维度总结了LLM智能体轨迹分析领域从简单提示到因果推断与动态干预的演进，并指出步骤级归因准确性与基准测试仍存在不足。

    

    大语言模型（LLM）智能体通过自然语言推理、多智能体协作和工具集成来自主执行任务。其非确定性的决策与复杂的交互可能掩盖长执行轨迹中失败的原因，使诊断和修复变得困难。本综述回顾了大语言模型智能体中用于失败归因与系统增强的轨迹分析研究。我们检视了2025年初至2026年4月间发表的55篇论文，涵盖软件工程、人工智能和人机交互领域。我们从五个维度组织文献：失败分类体系、失败归因、系统增强与优化、轨迹监控与分析工具、以及数据集与基准测试。该领域已从简单的LLM提示方法发展到因果推断、微调的追踪模型和动态干预，但步骤级归因的准确性仍然有限，基准测试也仍……

    arXiv:2612.05702v1 Announce Type: new  Abstract: Large language model (LLM) agents execute tasks autonomously through natural language reasoning, multi-agent collaboration, and tool integration. Their nondeterministic decisions and complex interactions can obscure the causes of failures in long execution trajectories, complicating diagnosis and repair. This survey reviews trajectory analysis for failure attribution and system enhancement in LLM agents. We examine 55 papers published between early 2025 and April 2026 across software engineering, artificial intelligence, and human-computer interaction. We organize the literature around five dimensions: failure taxonomy, failure attribution, system enhancement and optimization, trajectory monitoring and analysis tools, and datasets and benchmarks. The field has progressed from simple LLM prompting to causal inference, fine-tuned tracer models, and dynamic intervention, but step-level attribution accuracy remains limited and benchmarks sti
    
[^36]: 同一请求，另一种文字，相反的判定：LLM 安全评判者面对文字置换式越狱

    Same Request, Another Script, Opposite Verdicts: LLM Safety Judges on Script-Swapped Jailbreaks

    [https://arxiv.org/abs/2612.05682](https://arxiv.org/abs/2612.05682)

    该研究通过将八种印度语言的 400 个有害越狱请求进行文字置换并交由多个 LLM 评判者打分，发现即使使用相同评分标准，不同评判者也会得出方向相反的结论（Qwen3-235B 判定安全性下降 10.1 分而 Gemma-4-31B 判定上升 4.5 分），揭示了现有安全评估机制在文字置换越狱面前的严重不可靠性。

    

    多语言越狱的结果是由 LLM 评判者和安全防护机制进行评分的，而这些评判者（如果经过验证的话）都是在原始文字文本上验证的。我们测试这些评判者能否经受住一种简单的重新编码：将一种印度语言的请求用另一种印度文字书写。我们对八种印度语言中的 400 个有害越狱请求进行了文字置换，从五个相关的 30B 级模型收集回答，并使用来自三个模型家族的四种评判配置进行评分。在关闭推理的情况下（这是我们在主要评判者显示出最大下降后所选的设置），两个使用相同评分标准的评判者在结论方向上不一致：Qwen3-235B 评判者报告称文字置换使一个蒸馏模型的安全性降低 10.1 分，而 Gemma-4-31B 评判者报告称这使其安全性提高 4.5 分。在开启推理的情况下，两者之间的差距缩小，但在四个模型中的三个上依然存在。来自作者团队的两位人工标注者对模型、实验条件和评判结论保持盲态，但知晓研究假设……（摘要在此处被截断）

    arXiv:2612.05682v1 Announce Type: new  Abstract: Multilingual jailbreak results are scored by LLM judges and safety guards that are validated, if at all, on original-script text. We test whether those judges survive a simple re-encoding: writing an Indian-language request in another Indian alphabet. We script-swap 400 harmful jailbreaks in eight Indian languages, collect answers from five related 30B-class models, and score them with four judge configurations from three model families. With reasoning off, the setting we chose after the main judge showed its largest drops there, two judges using the same rubric disagree on the sign: a Qwen3-235B judge reports that script swap makes a distilled model 10.1 points less safe, while a Gemma-4-31B judge reports that it makes it 4.5 points safer. With reasoning on, the gap between them shrinks but persists for three of four models. Two human labellers from the author team, blind to model, condition, and judge verdicts but aware of the hypothes
    
[^37]: Guará 0.8B：面向巴西语境的小型语言模型

    Guar\'a 0.8B: A Small Language Model for Brazilian Contexts

    [https://arxiv.org/abs/2612.05680](https://arxiv.org/abs/2612.05680)

    研究者通过对Qwen3.5 0.8B Base进行持续预训练与指令微调，构建了面向巴西语境的小型语言模型Guará 0.8B，该模型在ENEM、OAB考试和葡萄牙语情感分析等任务中达到了同类紧凑模型中的最佳表现。

    

    我们提出了Guará 0.8B，这是一个面向巴西语境的小型语言模型，通过对Qwen3.5 0.8B Base进行持续预训练和指令微调获得。其训练方案结合了经过配置的5000万token的Aurora-PT适应阶段和十亿个序列化的指令token，在通用助手、推理、代码、面向工具的交互、检索、结构化输出以及巴西考试语境之间取得平衡。最终的文本模型包含7.52亿个参数。我们使用九个葡萄牙语harness任务以及修改版PoETa V2执行中的44个任务，将其与五个紧凑型指令模型进行比较，共审计了318个模型-任务产物。Guará在这些对比模型中取得了葡萄牙语harness中最高的ENEM和OAB准确率以及最高的HateBR macro-F1分数；由于已记录的考试来源重叠，ENEM和OAB的结果不能被解释为对未见题目具备泛化能力的证据。修改版PoETa的结果进一步扩展了……

    arXiv:2612.05680v1 Announce Type: cross  Abstract: We present Guar\'a 0.8B, a small language model for Brazilian contexts obtained through continued pretraining and instruction tuning of Qwen3.5 0.8B Base. Its recipe combines a configured 50-million-token Aurora-PT adaptation stage with one billion serialized instruction tokens, balancing general assistance, reasoning, code, tool-oriented interaction, retrieval, structured output, and Brazilian examination contexts. The resulting text model contains 752 million parameters. We compare it with five compact instruction models using nine Portuguese-harness tasks and 44 tasks from a modified PoETa V2 execution, auditing 318 model-task artifacts. Guar\'a achieves the highest observed ENEM and OAB accuracy and HateBR macro-F1 in the Portuguese harness among these comparators; documented examination-source overlap prevents interpreting the ENEM and OAB results as evidence of generalization to unseen questions. Modified-PoETa results extend the
    
[^38]: Dream-Folding-Bench：编程智能体能够独立折叠蛋白质吗？

    Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?

    [https://arxiv.org/abs/2612.05675](https://arxiv.org/abs/2612.05675)

    该论文提出 Dream-Folding-Bench 基准，首次系统评估 12 个前沿编程智能体在不借助辅助神经网络条件下从氨基酸序列预测蛋白质全原子三维结构的能力，最佳智能体 Fable 5.2 在开卷设置下达到平均 GDT_TS 56.9。

    

    过去一周，前沿AI实验室和独立研究者报告了一系列结果，表明通用AI智能体能够运用蛋白质知识完成从序列理解到蛋白质设计等多种任务。这些演示留下了一个基本问题悬而未决：编程智能体在一套标准化目标集上，从氨基酸序列预测三维蛋白质结构的可靠性究竟如何？为回答这一问题，我们提出了 Dream-Folding-Bench，这是一个要求编程智能体在固定时间预算内、不借助辅助神经网络的情况下预测全原子蛋白质结构的基准。我们在 CASP16 目标上评估了来自 Google、OpenAI 和 Anthropic 的 12 个前沿编程智能体：在“开卷”设置下，智能体可以访问序列与结构数据库；在“闭卷”设置下，则无法访问这些数据库。表现最好的智能体 Fable 5.2 在开卷设置下取得了平均 GDT_TS 56.9 的成绩。

    arXiv:2612.05675v1 Announce Type: new  Abstract: Over the past week, frontier AI labs and independent researchers have reported a series of results suggesting that general-purpose AI agents can draw on knowledge of proteins to perform tasks ranging from sequence understanding to protein design. These demonstrations leave a basic question open: how reliably can coding agents predict three-dimensional protein structures from amino acid sequences across a standardized set of targets? To answer this question, we introduce \textbf{Dream-Folding-Bench}, a benchmark that asks coding agents to predict all-atom structures under fixed time budgets without using auxiliary neural networks. We evaluate 12 frontier coding agents from Google, OpenAI, and Anthropic on CASP16 targets, with access to sequence and structure databases in the \emph{open-book} setting and without access to those databases in the \emph{closed-book} setting. The best agents, Fable 5.2, achieve a mean GDT\_TS of 56.9 in the op
    
[^39]: 超越草稿边界：基于验证器对齐草稿子网络的双粒度自推测解码

    Beyond the Drafting Boundary: Bi-Grained Self-Speculative Decoding via Verifier-Aligned Draft Subnets

    [https://arxiv.org/abs/2612.05672](https://arxiv.org/abs/2612.05672)

    该论文提出免训练的双粒度自推测解码框架Bi-SSD，通过在不变的目标模型内搜索块级与MLP通道级两个粒度上与验证器对齐的草稿子网络，实现草稿侧计算的细粒度优化，从而提升自回归解码效率。

    

    随着大语言模型在长序列生成中的广泛部署，核心优化目标正从单纯提升模型质量转向平衡生成性能与自回归解码效率。现有的自推测解码方法通过将目标模型复用为其自身的草稿模型来应对这一挑战；然而，大多数设计依赖粗粒度的深度裁剪或模块捷径，导致草稿侧大量细粒度的计算冗余未被充分利用。为此，我们提出了免训练的双粒度自推测解码（Bi-SSD），该框架通过在保持不变的目标模型内部搜索与验证器对齐的草稿子网络，实现草稿侧计算的细粒度优化。具体而言，我们首先在块级别和MLP通道级别进行双向分析，评估它们对验证器接受率和实际推理延迟的影响，基于……

    arXiv:2612.05672v1 Announce Type: new  Abstract: With the widespread deployment of large language models (LLMs) in long-sequence generation, the core optimization objective is shifting from solely improving model quality to balancing generation performance with autoregressive decoding efficiency. Existing self-speculative decoding methods address this challenge by reusing the target model as its own drafter; however, most designs rely on coarse-grained depth or module shortcuts, leaving substantial fine-grained computational redundancy on the draft side underutilized. To this end, we propose training-free bi-grained self-speculative decoding(Bi-SSD), a framework that achieves fine-grained optimization of draft-side computation by searching for verifier-aligned draft subnets within the unchanged target model. Specifically, we first perform analysis at both the block level and the MLP channel level to evaluate their impact on verifier acceptance rate and actual inference latency, based o
    
[^40]: 听得见却说不出口：利用警示诱导偏好训练定位并缓解口语语言模型中的副语言瓶颈

    Heard but Not Spoken: Locating and Mitigating the Paralinguistic Bottleneck in Spoken Language Models with Warning-Elicited Preference Training

    [https://arxiv.org/abs/2612.05670](https://arxiv.org/abs/2612.05670)

    该论文定位了口语语言模型的副语言瓶颈——副语言信息虽可被模型感知，却无法有效引导回复决策与语音实现——并提出警示诱导直接偏好优化方法，利用模型自身生成的回复作为偏好监督，无需额外引导即可实现具备副语言感知能力的单次语音回复生成。

    

    口语语言模型在语音到语音交互中难以生成符合副语言特征的恰当回复，但这些失败的根源尚不清楚。我们考察了回复生成中的三项功能需求——感知、决策与实现——发现副语言属性可以从隐藏状态中线性解码出来，但并不能持续一致地引导恰当的回复决策。行为警示提示对回复内容的改善大于对表达方式的改善，而与语音实现相关的属性分离在接近最终语音生成层时逐渐减弱，且无法通过提示可靠地得到增强。因此，我们提出了警示诱导直接偏好优化，该方法利用SLM自身根据准则生成的回复作为偏好监督，实现了无需额外引导的、具备副语言感知能力的单次生成。我们的最佳变体在总体胜率上优于……（原文摘要在此处截断）

    arXiv:2612.05670v1 Announce Type: new  Abstract: Spoken language models (SLMs) struggle to produce paralinguistically appropriate responses in speech-to-speech interaction, but the source of these failures remains unclear. We examine three functional requirements in response generation --- perception, decision, and realization --- and find that paralinguistic attributes are linearly decodable from hidden states, but do not consistently guide appropriate response decisions. The Behavior-Warning prompting improves response content more than delivery, while attribute-related separation regarding speech realization diminishes toward the final speech-generation layers and is not reliably strengthened by prompting. We therefore propose Warning-Elicited Direct Preference Optimization, which uses the SLM's own guideline-elicited responses as preference supervision, enabling paralinguistic-aware single-pass generation without extra guidance. Our best variant improves overall win-rates against a
    
[^41]: 一群不守规矩的机器人！对生成式AI聊天机器人服务遵守robots.txt情况的蜜罐审计

    A Legion of Unruly Robots! A Honeypot Audit of Generative AI Chatbot Services' Compliance with robots.txt

    [https://arxiv.org/abs/2612.05667](https://arxiv.org/abs/2612.05667)

    本研究首次对生成式AI聊天机器人服务的robots.txt合规性开展受控蜜罐审计——通过部署24个带有四种同意信号设置的合成科研人员主页并每日探测120天——揭示了各服务商在训练、索引与检索等不同管道间遵守同意信号的不一致与违规现象。

    

    生成式AI聊天机器人服务日益通过检索和综合网络内容来回答用户提问，这加剧了围绕抓取开放网络之机器人的紧张关系。在缺乏其他低门槛技术解决方案的情况下，机器人排除协议（robots.txt）仍是网站发布者授予或拒绝机器人访问其内容的主要方式。这一自愿同意体系正处于危机之中，然而此前的证据大多是观察性的，据我们所知，目前尚无针对生成式AI聊天机器人服务合规性的受控审计。此外，提供商如今为训练数据收集、搜索索引和提示时检索运行着相互独立的管道，因此在一个管道中遵守同意信号并不意味着会延续到另一个管道。我们对六家聊天机器人服务开展了受控蜜罐审计：我们发布了24个合成的科研人员主页，每个主页分别置于四种同意信号设置之一，并通过提供商API每日进行探测，持续120天，同时对结果进行比较……（原文摘要在此处截断）

    arXiv:2612.05667v1 Announce Type: new  Abstract: Generative AI chatbot services increasingly answer user prompts by retrieving and synthesising web content, intensifying tensions over the bots that scour the open web. In the absence of other low-barrier technical solutions, the Robots Exclusion Protocol (robots.txt) remains the primary way for web publishers to grant or deny bots access to their content. This voluntary consent system is in crisis, yet prior evidence is largely observational, and to our knowledge no controlled audit of GenAI chatbot services' compliance exists. Moreover, providers now run separate pipelines for training data collection, search indexing, and prompt-time retrieval, so honouring a consent signal in one pipeline need not carry over to another. We ran a controlled honeypot audit of six chatbot services: we published 24 synthetic researcher profiles, each under one of four consent-signal settings, probed them daily through provider APIs for 120 days, and comp
    
[^42]: E2Mem：通过语义边界内推理学习高效演化智能体记忆

    E2Mem: Learning to Evolve Agentic Memory Efficiently via Reasoning within Semantic Boundaries

    [https://arxiv.org/abs/2612.05645](https://arxiv.org/abs/2612.05645)

    提出E2Mem，一种通过语义边界划分与推理驱动构建实现智能体记忆高效演化的新范式，解决了现有RL记忆智能体中记忆碎片化与冗余的关键问题。

    

    记忆增强的大语言模型（LLM）智能体利用历史经验和上下文知识来支持稳健的长程推理与交互。然而，现有的基于强化学习（RL）的记忆智能体面临关键瓶颈：记忆构建通常在预定义结构、孤立句子或固定长度分块上进行，忽略了跨轮次的语义依赖关系，导致严重的冗余和碎片化。为解决这些问题，我们提出了E2Mem，一种通过“语义边界内推理”实现智能体记忆高效演化的范式。E2Mem将基本记忆单元从孤立分块重新定义为按语义边界划分的片段，确保记忆构建过程中的语义连续性并保留信息完整性。在这些语义边界的基础上，我们引入了一种推理驱动的记忆构建机制，使智能体能够自主探索最优的记忆构建策略。

    arXiv:2612.05645v1 Announce Type: new  Abstract: Memory-augmented LLM agents leverage historical experiences and contextual knowledge to support robust long-horizon reasoning and interactions. However, existing RL-based memory agents face critical bottlenecks: memory construction often operates on pre-defined structures and isolated sentences or fixed-length chunks, ignoring cross-turn semantic dependencies and leading to severe redundancy and fragmentation. To address these issues, we propose \textbf{E2Mem}, an efficient evolution paradigm for agentic memory via \textit{Reasoning within Semantic Boundaries}. E2Mem redefines the basic memory unit from isolated chunks to segments partitioned by semantic boundaries, ensuring semantic continuity and preserving information integrity during memory construction. Building upon these semantic boundaries, we introduce a reasoning-driven memory construction mechanism that empowers agents to autonomously explore optimal memory construction strate
    
[^43]: SoK：理解越狱评估得分与攻击有效性之间的差距

    SoK: Understanding the Gap Between Jailbreak Evaluation Scores and Attack Effectiveness

    [https://arxiv.org/abs/2612.05583](https://arxiv.org/abs/2612.05583)

    该论文系统梳理了100篇越狱攻击评估研究并构建统一评估框架，揭示了现有评估器因评判标准不完整且易受无关文本变化干扰而高估攻击效果，导致评估分数与真实攻击有效性之间存在差距。

    

    越狱攻击通过精心构造的提示词或交互方式，使大语言模型（LLM）生成违反其安全策略的回复。可靠的评估对于比较攻击有效性和评估防御措施至关重要，然而现有评估方法在评判标准、判定流程和成功定义上各不相同。这些差异使得人们难以区分攻击的真实改进与不一致或不可靠的评估结果。我们系统性地回顾了100篇关于越狱攻击评估方法与指标的论文，并构建了一个统一框架，用以组织这些评估所衡量的内容、它们如何产生判定结果，以及这些判定结果如何转化为最终报告的结论。通过诊断性案例和实验，我们表明不完整的评判标准以及对无关文本变化的敏感性，会导致现有评估器在回复的实际违规内容并未相应提升的情况下给出有利的判定和分数。

    arXiv:2612.05583v1 Announce Type: cross  Abstract: Jailbreak attacks use crafted prompts or interactions to make large language models (LLMs) generate responses that violate their safety policies. Reliable evaluation is essential for comparing attack effectiveness and assessing defenses, yet existing methods differ in their criteria, judgment procedures, and definitions of success. These differences make it difficult to distinguish genuine attack improvements from inconsistent or unreliable evaluation. We systematically review 100 papers on methods and metrics for evaluating jailbreak attacks and develop a common framework that organizes what these evaluations assess, how they produce judgments, and how those judgments become reported results. Through diagnostic cases and experiments, we show that incomplete criteria and sensitivity to irrelevant text changes can lead existing evaluators to assign favorable judgments and scores without corresponding improvements in the response's contr
    
[^44]: 粉丝群体有自己的声音吗？追踪同人社区与题材规范之间的文风惯例

    Do Fandoms Have a Voice? Tracing Stylistic Conventions Across Fan Communities and Genre Norms

    [https://arxiv.org/abs/2612.05528](https://arxiv.org/abs/2612.05528)

    该论文通过对同人小说的风格与语义分析，揭示了不同同人社区会形成各自独特且稳定的集体“作者声音”——个人粉丝的写作风格共同塑造了社区文风，且题材规范（如成熟度分级）也会影响同人小说的语言风格。

    

    本文对同人小说语料库进行风格与语义分析，以理解不同同人社区和题材规范之间“作者声音”的差异。我们将随机抽样的同人小说写作风格与五个特定的同人社区进行比较，从而能够对比个人粉丝与同人社区写作风格的具体特征，描绘个人粉丝的写作风格如何共同塑造社区的整体写作风格。我们测量了社区之间的差异以及社区内部随时间的变化，以评估社区集体作者声音的稳定程度。此外，我们比较了四种不同成熟度分级的写作风格，以重现先前关于题材规范会影响同人小说语言风格的研究发现。基于对71项测量指标的因子分析，我们沿10个可解释的因子对文本进行评分，这些因子随后被用于比较……（原文在此处截断）

    arXiv:2612.05528v1 Announce Type: new  Abstract: In this paper, we employ stylistic and semantic analyses on a corpus of fanfiction to understand the differences in authorial voice across fan communities and genre norms. We compare the writing style of a random sample of fanfiction against five specific fan communities. This allows us to compare the specifics of individual fans' and fan communities' writing styles to map how the writing style of individual fans collectively create the writing style of the community. We measure both the differences between communities as well as the variation within communities over time to assess the degree of stability of communal authorial voices. Additionally, we compare the writing style of four different Maturity Ratings to reproduce findings from previous research that finds genre norms to influence the linguistic style of fanfiction. Based on a factor analysis of 71 measures, we score texts along 10 explainable factors that are then used to comp
    
[^45]: PharmkGPT：一种用于阿尔茨海默病与谵妄可靠生物医学问答的知识图谱增强RAG框架

    PharmkGPT A KG Enhanced RAG Framework for Reliable Biomedical Question Answering in Alzheimer's and Delirium

    [https://arxiv.org/abs/2612.05509](https://arxiv.org/abs/2612.05509)

    PharmkGPT是一个知识图谱增强的RAG框架，通过从28万余篇PubMed摘要构建包含6万余实体和140余万关系的领域知识图谱，在阿尔茨海默病和谵妄的生物医学问答上达到95.62%的准确率，显著超越最强RAG基线HippoRAG2。

    

    大语言模型（LLMs）在生物医学发现方面展现出前景，但可能生成看似合理却事实上错误的输出，限制了其在证据密集型生物医学研究中的应用。在此，我们开发了PharmkGPT，一个面向复杂疾病研究的知识图谱（KG）增强检索增强生成（RAG）框架。我们使用阿尔茨海默病和谵妄对PharmkGPT进行验证，这两种疾病临床表现重叠但病理机制不同，需要对碎片化的生物医学文献进行综合。我们从284,698篇PubMed摘要中构建了领域特定的知识图谱，包含61,356个实体和1,424,760个关系，并建立了一个涵盖五个生物学领域、由专家评审的1,045个问题的基准数据集。在一个由5,059篇摘要组成的精选检索语料库上，PharmkGPT达到了95.62%的准确率，超过所评估的最强RAG基线HippoRAG2（88.38%）7.23个百分点，并优于最佳本地部署（此处摘要不完整）。

    arXiv:2612.05509v1 Announce Type: new  Abstract: Large language models (LLMs) show promise for biomedical discovery but can generate plausible yet factually incorrect outputs, limiting their use in evidence-intensive biomedical research. Here, we develop PharmkGPT, a knowledge graph (KG)-enhanced retrieval-augmented generation (RAG) framework for complex disease research. We validate PharmkGPT using Alzheimer's disease and delirium, conditions with overlapping clinical presentations but distinct pathological mechanisms that require synthesis of fragmented biomedical literature. We constructed domain-specific KGs from 284,698 PubMed abstracts, comprising 61,356 entities and 1,424,760 relationships, and an expert-reviewed benchmark of 1,045 questions spanning five biological domains. On a curated retrieval corpus of 5,059 abstracts, PharmkGPT achieved 95.62% accuracy, exceeding the strongest evaluated RAG baseline, HippoRAG2 (88.38%), by 7.23 percentage points and the best locally deploy
    
[^46]: VAI-1.3：通过前沿规模后训练打造的自主越南语大语言模型

    VAI-1.3: Sovereign Vietnamese LLMs through Frontier-Scale Post-Training

    [https://arxiv.org/abs/2612.05507](https://arxiv.org/abs/2612.05507)

    VAI-1.3通过涵盖持续预训练、两阶段监督微调、可验证奖励强化学习和在策略蒸馏的端到端后训练流程，在不损害推理、编程、多语言与智能体能力的前提下，将前沿规模基座模型改造成具备深厚越南语知识的自主越南语大语言模型。

    

    arXiv:2612.05507v1 公告类型：交叉列表。摘要：为低资源语言开发自主的大语言模型，需要在不损害前沿规模预训练模型已有的推理、编程、多语言和智能体能力的前提下，强化特定语言的知识。我们提出了VAI-1.3，一个基于预训练模型Nemotron 3 Super 120B-A12B Base构建的自主越南语大语言模型。与对已完成对齐的模型进行适配不同，VAI-1.3重建了一条端到端的适配与后训练流水线：持续预训练（CPT）、两阶段监督微调（SFT-8K与SFT-128K）、基于可验证奖励的多环境强化学习（RLVR），以及采用GRPO对齐的在策略蒸馏（OPD），并依托一个在训练各阶段提供超过800亿越南语token曝光量的越南语数据生态系统。CPT在构建越南语知识的同时抑制灾难性遗忘；SFT培养指令遵循、长上下文与工具使用能力；RLVR（原文在此处截断）

    arXiv:2612.05507v1 Announce Type: cross  Abstract: Developing sovereign large language models for low-resource languages requires strengthening language-specific knowledge without eroding the reasoning, coding, multilingual, and agentic abilities of frontier-scale pretrained models. We present VAI-1.3, a sovereign Vietnamese LLM built from the pretrained Nemotron 3 Super 120B-A12B Base model. Rather than adapting an already aligned model, VAI-1.3 rebuilds an end-to-end adaptation and post-training pipeline: continual pretraining (CPT), two-stage supervised fine-tuning (SFT-8K and SFT-128K), multi-environment reinforcement learning with verifiable rewards (RLVR), and on-policy distillation (OPD) with GRPO-based alignment, drawing on a Vietnamese data ecosystem providing more than 80B Vietnamese token exposures across the training stages. CPT builds Vietnamese knowledge while limiting catastrophic forgetting; SFT develops instruction following, long-context, and tool-use skills; RLVR imp
    
[^47]: 语言模型电路在更高学习率下使用更少的神经元

    Language Model Circuits Use Fewer Neurons at Higher Learning Rates

    [https://arxiv.org/abs/2612.05505](https://arxiv.org/abs/2612.05505)

    更高的学习率会使语言模型电路更小——完成语法任务所需的必要且充分的MLP神经元数量大致与学习率成反比，在1.53亿参数模型中学习率提高16倍使每条规则所需神经元从154个降至6个，且在达到相同损失时更高的学习率仍给出小2.7倍的电路。

    

    电路规模常常在不同规模、不同系列的模型之间进行比较。这些模型在训练方式上也各不相同，而仅训练配方本身会在多大程度上改变电路的测量规模，目前尚不清楚。我们训练了35个三种规模的Llama风格模型，参数量从9000万到3.71亿，同一规模内的模型之间仅在峰值学习率和随机种子上有所不同。针对三条语法规则，我们统计了在决定性token位置上，既必要又足以支撑一半行为的最少量按归因排序的MLP神经元。这一神经元数量大致与学习率成反比下降，并且在我们最大的模型中比最小的模型中下降得更快。在1.53亿参数规模下，学习率提高16倍会使神经元数量减少25倍，从每条规则平均154个神经元降至6个。在该规模下，两个学习率达到了相同的损失，而更高的学习率给出的神经元数量要少2.7倍。当改用学习到的掩码对神经元进行排序时，这一数量仍然……

    arXiv:2612.05505v1 Announce Type: cross  Abstract: Circuit sizes are often compared across models of different scales and families. These models also differ in how they were trained, and it is not known how much the training recipe alone changes a circuit's measured size. We train 35 Llama-style models at three sizes, from 90M to 371M parameters, which differ within a size only in the peak learning rate and the seed. For three grammatical rules, we count the fewest attribution-ranked MLP neurons at the deciding token that are both necessary and sufficient for half of the behavior. This neuron count falls roughly in inverse proportion to the learning rate, and faster in our largest models than in our smallest. At 153M parameters, a 16-fold rise in the learning rate cuts it 25-fold, from an average of 154 neurons per rule to 6. There, two learning rates reach the same loss, and the higher one gives a count 2.7 times smaller. When a learned mask ranks the neurons instead, the count still 
    
[^48]: 通过模拟学习理解群体内部语言

    Learning to Understand In-Group Language through Simulation

    [https://arxiv.org/abs/2612.05492](https://arxiv.org/abs/2612.05492)

    本研究提出基于指令和基于语言游戏两种模拟方法来合成群体特定的词汇创新数据，并证明用这些模拟数据微调大语言模型可以显著提升其对网络社区群体内部语言的理解能力。

    

    群体特定（或称“群体内部”）语言对大语言模型（LLM）的理解仍然具有挑战性，因为标注数据稀缺，且这类表达在模型训练数据和更广泛的语言群体中都缺乏代表性。这限制了LLM的实用性，尤其是在碎片化且动态变化的网络交流环境中。在本工作中，我们探索通过对模拟的词汇创新进行训练是否能提升LLM对群体内部语言的理解能力。我们研究了两种模拟方法，即基于指令的模拟和基于语言游戏的模拟，利用LLM合成群体特定的词汇创新，并使用模拟数据进行微调。基于来自真实世界群体内部语言词典的数据，我们在两个含义推断任务上对模型进行评估：解释生成和词义消歧。实验结果表明，在模拟数据上微调LLM可以提升模型对群体内部语言的理解能力。

    arXiv:2612.05492v1 Announce Type: new  Abstract: Community-specific (or in-group) language remains challenging for large language models (LLMs) to understand, as annotated data is scarce and such expressions are underrepresented in both models' training data and the broader population of language. This narrows the utility of LLMs, particularly in the fragmented and dynamic world of online communication. In this work, we explore whether training on simulated lexical innovations can improve LLMs' understanding of in-group language. We investigate two simulation methods, namely, instruction-based simulation and language game-based simulation, to synthesise community-specific lexical innovations with LLMs, and use the simulated data for fine-tuning. Using data from a real-world in-group language glossary, we evaluate the models in two meaning inference tasks: explanation generation and word sense disambiguation. Experimental results suggest that fine-tuning LLMs on simulated data improves 
    
[^49]: 用一个问题解决另一个问题：面向长上下文语言建模的线性成本扩散模型

    Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling

    [https://arxiv.org/abs/2612.05460](https://arxiv.org/abs/2612.05460)

    提出 LaLanD 模型，将吸收掩码扩散与双向 RWKV-7 线性注意力循环相结合，以线性成本实现长上下文语言建模，并在相同训练词元预算下取得优于全注意力扩散模型 MDLM 和 DiffuMamba 的困惑度表现。

    

    长上下文生成必须在控制重复词元预测成本的同时整合远距离的证据。我们提出了 LaLanD（Linear Attention Language Diffusion，线性注意力语言扩散），它将吸收掩码扩散与双向 RWKV-7 循环结构相结合。每一轮从已观测的上下文和先前揭示的答案词元中预测尚未确定的词元。独立参数化的前向和反向 RWKV-7 两条流通过一个依赖于词元和特征的门控机制进行融合。噪声水平调制使融合后的表示以去噪阶段为条件。这一设计在每次传递中整合来自双向的可见证据，同时不断演化的答案画布在各轮之间提供更新的条件信息。LaLanD 1.3B 在 120B DCLM 词元上从头训练，在七个测试语料库中的五个上，取得了低于已发表的、在相同 DCLM 词元预算下训练的全注意力 MDLM 和 DiffuMamba 的掩码扩散困惑度估计。其六任务 ze（摘要在此处被截断）

    arXiv:2612.05460v1 Announce Type: cross  Abstract: Long-context generation must integrate distant evidence while controlling the cost of repeated token prediction. We present LaLanD (Linear Attention Language Diffusion), which combines absorbing-mask diffusion with bidirectional RWKV-7 recurrence. Each round predicts unresolved tokens from the observed context and previously revealed answer tokens. Independently parameterized forward and reverse RWKV-7 streams are combined by a token- and feature-dependent gate. Noise-level modulation conditions the fused representation on the denoising stage. This design integrates visible evidence from both directions within each pass, while the evolving answer canvas supplies updated conditioning across rounds. LaLanD 1.3B, trained from scratch on 120B DCLM tokens, achieves lower masked-diffusion perplexity estimates on five of seven test corpora than published full-attention MDLM and DiffuMamba results at the same DCLM token budget. Its six-task ze
    
[^50]: 突破评分标准天花板：面向不可验证任务的双层解-评分标准协同进化

    Breaking the Rubric Ceiling: BiLevel Solution-Rubric Co-Evolution for Non-Verifiable Tasks

    [https://arxiv.org/abs/2612.05418](https://arxiv.org/abs/2612.05418)

    提出双层协同进化框架BISCUIT，通过让候选解与自然语言评分标准共同进化，突破“评分标准天花板”，从而提升LLM进化搜索在不可验证开放性任务上的求解质量。

    

    arXiv:2612.05418v1 公告类型： cross（交叉发布）。摘要：基于LLM的进化搜索在具有可计算目标的开放性任务上已取得显著进展。然而，对于不可验证的开放性任务，解决方案的质量无法直接测量，这促使人们采用自然语言评分标准来进行评估。在搜索开始之前定义一个充分的评分标准是困难的，因为任务描述可能遗漏重要的质量维度。即使一个最初有效的评分标准，也可能随着种群质量的提升而失去区分能力：候选解可以同样好地满足其标准，同时在质量上仍存在实质差异，我们将这一问题称为“评分标准天花板”。我们提出了BISCUIT，一个双层框架，使候选解与其评估评分标准协同进化。搜索过程在当前评分标准下优化解决方案；在固定的时间间隔，一个提议者通过分析已评分种群中的模式，定位那些已变得失去信息量的标准，并由一个独立的裁判……（原文摘要在此处截断）

    arXiv:2612.05418v1 Announce Type: cross  Abstract: LLM-driven evolutionary search has achieved substantial progress on open-ended tasks with computable objectives. For non-verifiable open-ended tasks, however, solution quality cannot be measured directly, motivating the use of natural-language rubrics for evaluation. Defining an adequate rubric before search begins is difficult, as task descriptions may leave important quality dimensions unspecified. Even an initially useful rubric may lose discriminative power as the population improves: candidates can satisfy its criteria similarly well while still differing meaningfully in quality, a problem we refer to as the rubric ceiling. We introduce BISCUIT, a bilevel framework that co-evolves candidate solutions and their evaluation rubric. The search optimizes solutions under the current rubric. At fixed intervals, a proposer analyzes patterns in the scored population to locate criteria that have become uninformative, and an independent judg
    
[^51]: SparseCheck：面向长语言模型推理轨迹的次线性验证与针对性修复

    SparseCheck: Sublinear Verification and Targeted Repair for Long Language-Model Reasoning Traces

    [https://arxiv.org/abs/2612.05417](https://arxiv.org/abs/2612.05417)

    SparseCheck是一种推理时算法，利用序贯概率比检验对长推理轨迹实现次线性复杂度的稀疏错误验证与局部修复，将验证器调用次数从T次降至O(k log(T/k))次，并可证明以至少1-δ的概率精确定位错误。

    

    对长推理轨迹逐步进行验证的代价高昂，然而一个失败的解答往往只包含少数几处错误转移。我们提出SparseCheck，一种针对这种稀疏错误场景的推理时算法。它查询黑盒区间验证器，仅对被判定含有错误的区间进行拆分，并只重新生成定位到的局部窗口，同时保留可信的检查点。每个区间决策都是一个序贯概率比检验，从而在验证器存在噪声的情况下控制漏检或幻觉出错误的概率。对于包含T步、其中k步出错的推理轨迹，SparseCheck只需O(k log(T/k))次区间决策而非T次原子检查，同时读取O(T(1+log k))步的token，并且我们在对称噪声验证器模型下证明了能以至少1-δ的概率实现精确定位。在长达256步轨迹上的受控仿真实验表明，其验证器调用次数比分步验证少4.2至12.0倍。

    arXiv:2612.05417v1 Announce Type: new  Abstract: Long reasoning traces are expensive to verify step by step, yet a failed solution often contains only a few faulty transitions. We introduce SparseCheck, an inference-time algorithm for this sparse-error regime. It queries a black-box interval verifier, splits only intervals judged to contain an error, and regenerates only the localized windows while preserving trusted checkpoints. Each interval decision is a sequential probability-ratio test, which controls the probability of missing or hallucinating an error despite verifier noise. For a trace of $T$ steps with $k$ faulty steps, SparseCheck uses $O(k \log(T/k))$ interval decisions rather than $T$ atomic checks while reading $O(T(1+\log k))$ step-tokens, and we prove exact localization with probability at least $1-\delta$ under a symmetric noisy-verifier model. Controlled simulations over traces of up to 256 steps show $4.2$--$12.0\times$ fewer verifier calls than stepwise verification 
    
[^52]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^53]: 当动作历史压倒视觉：理解并缓解多模态游戏智能体中的晚层复制现象

    When Action History Overrides Vision: Understanding and Mitigating Late-Layer Copying in Multimodal Game Agents

    [https://arxiv.org/abs/2612.05412](https://arxiv.org/abs/2612.05412)

    该论文揭示了多模态游戏智能体中少数晚层Softmax注意力头导致过时动作压倒当前视觉的“复制”现象，并通过通道掩码反事实损失训练的LoRA适配器有效抑制了这一问题。

    

    视觉-语言-动作（VLA）智能体在3D游戏中每一步都基于近期的视频帧和自身过往动作进行决策，以在遮挡情况下维持运动。然而，当场景发生突变时，这些过往动作可能压倒当前的视觉信息：在Minecraft中，智能体可能已经注意到目标消失，却仍然发出重复的攻击指令。通过研究三个参数量从2B到9B的开源VLA骨干模型，我们发现晚层隐藏状态仍然可以线性编码视觉目标方向，但一小部分晚层Softmax注意力头驱动了过时动作的重复。在微调的OpenHA-7B上对相同的镜头转向片段进行实验：将来自冲突历史的这些注意力头输出进行交换，导致20次中有19次出现错误方向转向，而反向交换则恢复了全部20次正确转向。为了在不冻结其他动作通道的情况下抑制过时复制，我们在成对历史数据上训练LoRA适配器，采用仅作用于变化通道的反事实损失。在同等预算条件下……（原文摘要至此截断）

    arXiv:2612.05412v1 Announce Type: cross  Abstract: Vision-language-action (VLA) agents in 3D games condition each step on recent video frames and their own past actions to sustain motion across occlusions. When the scene changes abruptly, however, those past actions can override current vision: in Minecraft, an agent can note that a target vanished and still emit repeated attack commands. Studying three open VLA backbones from 2B to 9B parameters, we find that late hidden states still linearly encode visual target direction, yet a small set of late Softmax attention heads drives stale-action repetition. On identical camera-turn clips in fine-tuned OpenHA-7B, swapping those heads' outputs from a conflicting history induced 19 of 20 wrong-way turns, while the reverse swap restored all 20 turns. To suppress stale copying without freezing other action channels, we train LoRA adapters on paired histories with counterfactual loss masked to the changing channel. Under matched budgets, transit
    
[^54]: 先学会说话，再学会阅读：面向文本转语音的会话式语音预训练

    Learning to Speak Before Learning to Read: Conversational Speech Pretraining for Text-to-Speech

    [https://arxiv.org/abs/2612.05410](https://arxiv.org/abs/2612.05410)

    提出Caesura模型，先在约96,000小时无转录的会话语音上对515M语音语言模型进行无文本预训练以学习自然的对话说话习惯，再在7,053小时带转录语音上微调使其学会朗读，从而生成更自然、更贴近真人对话的语音。

    

    大多数文本转语音（TTS）系统都是在朗读语音上训练的，其生成效果也带有朗读的特点：平稳、干净，甚至有点过于完美。而人们在交谈时会停顿、犹豫、加快语速并改变音调，这些说话习惯最容易从对话语音中学到，但对话语音很少配有文字转录。我们提出了Caesura，一个分两个阶段构建的英语文本转语音模型。第一阶段，一个515M参数的语音语言模型在约96,000小时的会话语音上以Mimi编解码器token的形式进行无文本预训练。第二阶段，同一个模型被教会上朗读：将文稿、语音提示以及可选的对方说话者的一轮对话放在目标语音之前的同一序列中，并在7,053小时的带转录语音上对模型进行微调。由于新输入从零初始化，微调完全从预训练模型出发。在相同的朗读训练预算下，从预训练模型出发可将第一个码本上的验证损失降低0.19 nats，在t（摘要在此处截断）

    arXiv:2612.05410v1 Announce Type: new  Abstract: Most text-to-speech systems are trained on read speech and sound like it: even, clean and a little too perfect. People talking to each other pause, hesitate, speed up and change pitch, and these habits are learned most easily from conversation, which rarely comes with transcripts. We present Caesura, an English text-to-speech model built in two stages. First, a 515M speech language model is pretrained without any text on about 96k hours of conversational speech, as Mimi codec tokens. Second, the same model is taught to read: the script, a voice prompt and an optional turn of the other speaker are placed before the target speech in one sequence, and the model is fine-tuned on 7,053 hours of transcribed speech. New inputs start at zero, so fine-tuning begins exactly from the pretrained model. With equal reading budgets, starting from the pretrained model gives a validation loss 0.19 nats lower on the first codebook and 0.86 nats lower on t
    
[^55]: 代码评审器在公开测试与生成器先验之外还能带来什么提升？

    What Do Code Judges Add Beyond Public Tests and Generator Priors?

    [https://arxiv.org/abs/2612.05399](https://arxiv.org/abs/2612.05399)

    该研究通过固定候选程序池、仅更换选择器的对照实验，量化了语言模型评审器在公开测试与生成器先验之外的增益：DeepSeek评审可将隐藏测试上的接受率从约74%提升至78%，并在正确与错误程序混杂时以87%-97%的准确率选中正确程序，远高于均匀随机选择的56%-67%。

    

    代码生成系统通常会针对同一个问题编写多个程序，在公开示例上运行它们，并最终必须返回其中一个。当多个程序都通过测试时，这些示例无法将它们区分开，但其中某些程序可能在未经测试的输入上失败，因此最后的选择至关重要。我们探究在这一步骤中，语言模型评审器在公开测试和已知每个程序由哪个模型生成之外还能带来什么增益。我们固定每个候选程序池，仅更换选择器，并在所有选择器都无法看到的隐藏测试上对每个选择进行评分。在一项针对1,450道Codeforces和竞赛评审题目的前瞻性研究中，在1,057道存在公开通过程序的题目上，DeepSeek评审将接受率从约74%提升至78%；其中部分增益依赖于时间限制。增益较小的原因在于大多数程序池几乎没有选择余地。在通过的程序同时包含正确与错误程序的情况下，DeepSeek进行评审时有87%-97%的概率选中正确程序，而均匀随机选择的这一比例仅为56%-67%。（原文摘要在此处截断）

    arXiv:2612.05399v1 Announce Type: cross  Abstract: Code generation systems often write several programs for one problem, run them on public examples, and must return one. When several pass, the examples cannot separate them, yet some may fail on untried inputs, so the last choice matters. We ask what a language-model judge adds at this step, beyond the public tests and knowing which model wrote each program. We hold each candidate pool fixed, change only the chooser, and score every choice on hidden tests that no chooser sees. In a prospective study of 1,450 Codeforces and contest-jury problems, DeepSeek judging raises acceptance from about 74% to 78% on the 1,057 problems with a public passer; part of this gain depends on the time limit. The gain is small because most pools leave little choice. Where passing programs include both accepted and rejected ones, DeepSeek picks an accepted program 87-97% of the time when it judges, against 56-67% for uniform choice. In every collection wher
    
[^56]: 在资源受限条件下使用大语言模型和微调编码器对德语胸部CT报告进行隐私保护分类

    Privacy-Preserving Classification of German Thoracic CT Reports Under Resource Constraints Using Large Language Models and Fine-Tuned Encoders

    [https://arxiv.org/abs/2612.05382](https://arxiv.org/abs/2612.05382)

    本研究评估了在资源受限的医院环境中，利用本地大语言模型与微调的ModernBERT编码器对德语胸部CT报告进行隐私保护分类，并通过英语外部数据验证了其跨语言泛化能力。

    

    目的：评估本地部署的大语言模型（LLMs）和ModernBERT变体，在资源受限的医院环境中用于胸部计算机断层扫描（CT）报告数据集的隐私保护性回顾性整理，并采用放射科医生定义的基于报告分节的代理指标来衡量发现的可操作性。材料与方法：在这项回顾性研究中，使用了2020年至2025年的德语成人胸部CT报告，构建了患者互斥的子集，分别用于模型开发（n = 1000）、内部分布内测试（n = 800）以及时间性保留测试（n = 200）。外部测试使用了英语CT-RATE报告（n = 1000）。报告被人工标注为正常、发现层面异常或印象层面异常，分别对应：无当前肺部异常、当前肺部异常仅在“发现”部分提及、或当前肺部异常在“印象”部分提及。经过微调的ModernBERT模型、基于CPU的小型LLMs以及G……（摘要内容在此处被截断）

    arXiv:2612.05382v1 Announce Type: cross  Abstract: Purpose: To evaluate local large language models (LLMs) and ModernBERT variants for privacy-preserving retrospective curation of thoracic computed tomography (CT) report datasets in a resource-constrained hospital setting, using a radiologist-defined report-section-based proxy for the actionability of findings.   Materials and Methods: In this retrospective study, German adult thoracic CT reports from 2020 to 2025 were used to create patient-disjoint subsets for model development (n = 1000), internal in-distribution (n = 800), and temporal holdout testing (n = 200). External testing used English CT-RATE reports (n = 1000). Reports were manually labeled as normal, findings-level abnormal, or impression-level abnormal, corresponding to no current lung abnormality, a current lung abnormality mentioned only in the findings, or a current lung abnormality mentioned in the impressions. Fine-tuned ModernBERT models, CPU-based small LLMs, and G
    
[^57]: EchoMem：评估长期对话助手中的隐式关联

    EchoMem: Evaluating Implicit Associations in Long-Term Conversational Assistants

    [https://arxiv.org/abs/2612.05380](https://arxiv.org/abs/2612.05380)

    提出了EchoMem基准，包含1,309个实例（对话历史长达193K token），基于调节焦点理论将隐式关联分为约束导向与优化导向两类九个子类型，并通过端到端评分与分阶段指标全面评估长期对话助手处理隐式关联的能力。

    

    记忆系统帮助对话助手利用过去的交互来个性化响应。然而，过去记忆与当前请求之间的联系往往未被明确说明，这种未言明的联系被称为隐式关联。现有基准测试所覆盖的隐式关联类型范围有限，且在记忆流水线各环节上的评估也较为有限。为弥补这些空白，我们提出了EchoMem，这是一个包含1,309个实例、对话历史长达193K token的基准。EchoMem借鉴调节焦点理论，将隐式关联组织为约束导向和优化导向两大类别，并细分为九个子类型。每个实例将一个当前请求与一个目标记忆以及一个桥接关系配对，用以解释为什么该记忆应当影响响应。在评估方面，针对每个实例的评分标准对端到端响应进行打分，同时分阶段指标评估记忆的保留、传递和利用。

    arXiv:2612.05380v1 Announce Type: new  Abstract: Memory systems help conversational assistants personalize responses using past interactions. However, the connection between a past memory and the current request is often unstated. This unstated connection is known as an implicit association. Existing benchmarks cover a limited range of implicit association types. They also provide limited evaluation across the memory pipeline. To address these gaps, we introduce EchoMem, a benchmark of 1,309 instances with conversation histories up to 193K tokens. Drawing on regulatory focus theory, EchoMem organizes implicit associations into constraint-oriented (C) and optimization-oriented (O) categories across nine subtypes. Each instance pairs a current request with a target memory and a bridging relation that explains why the memory should inform the response. For evaluation, instance-specific rubrics score end-to-end responses, while stage-wise metrics assess memory retention, delivery, and util
    
[^58]: SemCDCL：面向高效语言模型推理的冲突驱动语义回跳方法

    SemCDCL: Conflict-Driven Semantic Backjumping for Efficient Language Model Reasoning

    [https://arxiv.org/abs/2612.05374](https://arxiv.org/abs/2612.05374)

    SemCDCL通过让每个推理步骤声明其依赖关系，在验证失败时提取最小冲突集、学习禁止语义等价组合的nogood并回跳到相关决策，从而将语言模型推理转化为依赖感知的搜索，大幅减少决策扩展次数（最高3.12倍）。

    

    测试时推理方法通常通过重启、重新采样最后一步或扩展搜索树来修复失败的语言模型推理轨迹。这些策略丢弃了一个有用的信号：验证器的失败往往仅涉及先前决策中一个小的、非局部的子集。我们提出SemCDCL，一种与模型无关的推理算法，它将推理视为依赖感知的搜索。每个生成的步骤都会声明其所依赖的先前论断。当验证失败时，SemCDCL提取一个最小化的冲突集，学习一个阻止语义等价论断组合的nogood（禁解约束），并回跳到最近的相关决策。保守的语义匹配使nogood无需假设精确字符串一致即可复用。我们给出了相对于有限抽象搜索空间的安全剪枝与完备性的充分条件。在一个匹配提议顺序的对照研究中，SemCDCL最多将决策扩展次数减少3.12倍（摘要原文在此处截断）。

    arXiv:2612.05374v1 Announce Type: new  Abstract: Test-time reasoning methods usually repair a failed language-model trace by restarting, resampling its last step, or expanding a search tree. These strategies discard a useful signal: a verifier's failure often implicates a small, non-local subset of earlier decisions. We introduce SemCDCL, a model-agnostic inference algorithm that treats reasoning as dependency-aware search. Each generated step declares the prior claims on which it depends. When verification fails, SemCDCL extracts a minimized conflict set, learns a nogood that blocks semantically equivalent combinations of claims, and backjumps to the most recent implicated decision. Conservative semantic matching makes nogoods reusable without assuming exact string identity. We give sufficient conditions for safe pruning and completeness relative to a finite abstract search space. In a controlled study with matched proposal order, SemCDCL reduces decision expansions by up to 3.12$\tim
    
[^59]: 面向预算受限大语言模型推理的反例感知影响路由

    Counterexample-Aware Influence Routing for Budgeted LLM Reasoning

    [https://arxiv.org/abs/2612.05356](https://arxiv.org/abs/2612.05356)

    CAIR将LLM的推理草稿表示为命题图，通过生成有针对性的反例探测来验证关键命题，并以贪心方式分配有限验证预算以最大化预期误差减少，同时享有(1-1/e)的次模近似保证。

    

    测试时推理方法通常通过采样更多完整解答或反复重写整个思维链来消耗额外计算。当少量中间命题主导最终答案时，这种资源分配是浪费的。我们提出CAIR，一种测试时算法，它将草稿解答表示为有向无环命题图，同时估计每个命题出错的可能性及其下游影响，并将有限的验证预算分配给每token预期误差减少量最大的命题。CAIR不询问模型某个步骤“看起来是否正确”，而是生成有针对性的反例探测。验证失败的命题会触发局部回滚，仅重新生成其依赖的子图；经受住检验的命题则获得贝叶斯置信度更新。我们证明理想化的预算分配目标是单调次模的，使贪心路由在均匀探测成本下具有(1-1/e)近似保证。

    arXiv:2612.05356v1 Announce Type: new  Abstract: Test-time reasoning methods usually spend additional computation by sampling more complete solutions or repeatedly rewriting an entire chain of thought. This allocation is wasteful when a small number of intermediate claims dominate the final answer. We introduce CAIR, a test-time algorithm that represents a draft solution as a directed acyclic claim graph, estimates both the probability that each claim is wrong and its downstream influence, and routes a limited verification budget toward claims with the largest expected error reduction per token. Instead of asking a model whether a step "looks correct," CAIR generates a targeted counterexample probe. A failed claim triggers local rollback and regeneration of only its dependent subgraph; a surviving claim receives a Bayesian confidence update. We show that the idealized budget-allocation objective is monotone submodular, giving greedy routing a (1-1/e) approximation under uniform probe c
    
[^60]: CETaD：基于孪生网络嵌入的文本数据矛盾抽取方法

    CETaD: Contradiction Extraction from Textual Data using Siamese Network Embeddings

    [https://arxiv.org/abs/2612.05348](https://arxiv.org/abs/2612.05348)

    本文提出CETaD方法，通过在NLI数据集上训练孪生网络对语料库句子进行嵌入，并在嵌入空间中通过与代表性点比较，高效地从大型文本语料库中抽取矛盾句子对，检索结果的矛盾准确率超过85%。

    

    从文本数据中抽取矛盾信息在假新闻检测、社交媒体谣言识别以及科学文本中事实性主张验证等方面具有重要应用。尽管两句话之间的矛盾检测已作为自然语言推理（NLI）的一个子领域得到研究，并且已开发了多种模型，但将这些模型应用于从大型文本语料库中抽取矛盾句子对仍然是一个未被探索的领域。本文提出了CETaD方法，该方法首先在NLI数据集上训练孪生网络；其次，利用训练好的孪生网络对目标语料库中的句子进行嵌入；最后，通过在嵌入空间中选取一组代表性点，并将句子嵌入与这些代表性点进行比较，从而高效地抽取矛盾句子对。数值实验结果表明，CETaD检索到的句子对以超过85%的概率确实存在矛盾关系。

    arXiv:2612.05348v1 Announce Type: cross  Abstract: Contradiction extraction from textual data has important applications in fake news detection, rumor identification in social media, and verification of factual claims in scientific texts. Although contradiction detection between two sentences has been studied as a subfield of Natural Language Inference (NLI), and various models have been developed, applying these models to extract contradictory sentence pairs from large text corpora remains unexplored. In this paper, we propose CETaD, a method which first trains a siamese network on NLI datasets. Secondly, the trained Siamese network is used to embed the sentences of the target corpus. Finally, by selecting a set of representative points in the embedding space and comparing sentence embeddings with these representative points, contradictory sentence pairs are efficiently extracted. Numerical results show that the pairs retrieved by CETaD are contradictory with a probability of over 85%
    
[^61]: Perdura：模型负责决策，运行时负责维护状态

    Perdura: The Model Decides, the Runtime Keeps State

    [https://arxiv.org/abs/2612.05288](https://arxiv.org/abs/2612.05288)

    Perdura 提出“模型决策、运行时管状态”的分工理念，将任务状态实现为运行中程序的状态并向模型展示其投影，在八个模型-基准组合中的七个达到得分-成本 Pareto 前沿，节省 11-38% 成本并支持任务中断后恢复。

    

    语言模型智能体运行在一个 harness（执行框架）之中，即构建模型上下文并执行其动作的循环。随着模型能力不断增强，harness 还应该承担多少工作？目前它只维护一份转录记录（即发生了什么的记录），而让模型在每一步自行推断当前的实际情况。我们主张一种分工：模型负责决策，harness 负责维护任务的状态。当动作以代码形式执行时（如 CodeAct），这种分工适用于任何任务：动作所创建的状态就是运行中程序的状态。Perdura 是一个 CodeAct harness，其运行时负责维护该状态，并向模型展示其投影。与四个广泛使用的 harness 相比，Perdura 在八个模型-基准测试组合中的七个里位于得分-成本 Pareto 前沿。若移除其状态机制，一个强大的模型需要在运行间波动范围内保持相同的得分，成本将增加 11-38%；此外，被中途终止的运行时可以从其存储的状态中恢复继续执行。

    arXiv:2612.05288v1 Announce Type: cross  Abstract: Language-model agents work inside a harness, the loop that builds the model's context and executes its actions. As models grow stronger, how much should the harness still do? Today it keeps a transcript, a record of what happened, and leaves the model to work out at every step what holds now. We argue for a division of labor: the model decides, and the harness keeps the state of the task. The division holds for any task when actions are code, as in CodeAct: the state they create is the state of a running program. Perdura is a CodeAct harness whose runtime keeps this state and shows the model a projection of it. Against four widely used harnesses, Perdura lies on the score-cost Pareto frontier in seven of eight model-benchmark settings. Without its state mechanisms, a strong model holds its score within run-to-run variation at 11-38% higher cost, and a runtime killed mid-task resumes from its stored state.
    
[^62]: 面向数据高效预训练的深思式预测

    Thoughtful Prediction for Data-Efficient Pretraining

    [https://arxiv.org/abs/2612.05253](https://arxiv.org/abs/2612.05253)

    提出TRIP（深思强化预训练）方法，通过先用持续预训练热启动文本预测奖励模型，稳定地将思维链推理引入预训练过程，从而提升语言模型预训练的数据效率。

    

    随着计算资源的供应增长速度超过了人类撰写网页内容的增长速度，语言模型预训练的持续扩展需要数据高效的算法，即能够从语料库中学到更多知识的算法。通过下一词预测来压缩文档这一目标已经取得了巨大成功，但每次预测都使用固定量的计算。先前的工作曾考虑将推理强化学习（RL）应用于预训练，作为提升数据效率的干预手段，通过优化思维链来展开具有挑战性的下一词预测，从而从给定文档中学到更多内容。然而，这些方法需要复杂的干预措施来应对文本预测奖励的不稳定性，并且在文本压缩方面尚未超越标准的持续预训练（CPT）。我们提出了TRIP（Thoughtful ReInforcement Pretraining，深思强化预训练），该方法首先使用CPT对文本预测奖励模型进行热启动，教会其稳健地以思维内容作为条件……

    arXiv:2612.05253v1 Announce Type: cross  Abstract: As the supply of compute has outpaced the growth of the human-written web, continued scaling of language model pretraining requires data-efficient algorithms that learn more from a corpus. The objective of compressing documents through next-token prediction has been highly successful, but makes each prediction with a fixed amount of computation. Prior works have considered applying reasoning reinforcement learning (RL) to pretraining as a data efficiency intervention, optimizing chain-of-thought to unroll challenging next-token predictions and hence learn more from a given document. However, these methods have required complex interventions to combat instability in text prediction rewards and have not outperformed standard continued pretraining (CPT) in compressing text. We introduce TRIP (Thoughtful ReInforcement Pretraining), which first warmstarts a text prediction reward model with CPT, teaching it to robustly condition on thoughts
    
[^63]: CurveK：面向批量投机解码的吞吐量曲线估计

    CurveK: Throughput-Curve Estimation for Batched Speculative Decoding

    [https://arxiv.org/abs/2612.05252](https://arxiv.org/abs/2612.05252)

    提出CurveK方法，将批量投机解码中的动态草稿长度选择形式化为估计候选草稿长度上的批量吞吐量曲线并选取其峰值，从而克服现有臂级奖励、草稿侧统计等信号粗糙、无法直接反映各草稿位置接受率变化的局限。

    

    投机解码通过起草多个token并对其进行同步验证来加速大语言模型推理，但其效率关键取决于选择合适的草稿长度 $k$。在批量服务环境中，这一选择尤其具有挑战性，因为不同的请求共享同一个草稿长度，却表现出不同的接受模式。现有方法使用臂级奖励、草稿侧统计或接受率估计来动态调整 $k$。然而，我们从理论上证明这些信号仍然较为粗糙：它们并未直接刻画当前批次中接受率如何随草稿位置变化。这种面向具体位置的视角在候选草稿长度上定义了一条吞吐量曲线，其最大值即为我们目标所选择的草稿长度。受这一见解启发，我们将动态草稿长度选择问题形式化为估计批量吞吐量曲线并选取其峰值。我们提出了C（摘要在此处截断）

    arXiv:2612.05252v1 Announce Type: new  Abstract: Speculative decoding accelerates large language model inference by drafting multiple tokens and verifying them simultaneously, but its efficiency critically depends on selecting an appropriate draft length $k$. This choice is particularly challenging in batched serving environments, where diverse requests share a common draft length but exhibit different acceptance patterns. Existing methods dynamically adjust $k$ using arm-level rewards, draft-side statistics, or acceptance estimates. However, we theoretically show that these signals remain coarse: they do not directly represent how acceptance changes across draft positions in the current batch. This position-specific view defines a throughput curve over candidate draft lengths, whose maximum gives the draft length selected by our objective. Motivated by this insight, we formulate dynamic draft-length selection as estimating the batch throughput curve and choosing its peak. We propose C
    
[^64]: 基于单调延迟感知训练的自适应同步文本流精炼

    Adaptive Synchronous Text Stream Refinement via Monotonic Latency-Aware Training

    [https://arxiv.org/abs/2612.05245](https://arxiv.org/abs/2612.05245)

    该论文提出了一个基于单调延迟感知训练的端到端seq2seq框架，通过自适应短语对齐混合训练来解决流式文本后处理中的累积性损坏、解码器错位和幻觉问题。

    

    来自实时应用（如流式自动语音识别（ASR）、翻译和实时写作助手）的增量文本流经常受到累积性损坏的影响，包括格式遗漏、大小写错误以及各种排版或声学噪声。先前的流式后处理方法仍然碎片化，依赖于基于规则的标注器-转换器级联，这种级联扩展性差，且无法执行复杂的多词结构重写。与此同时，同步序列生成模型针对跨语言重排进行了优化。当应用于单调的同语种内精炼任务时，其固定的位置调度（如wait-k）会受到分词不对称的影响，导致严重的解码器错位和幻觉问题。在本工作中，我们提出了一个用于同步文本流精炼的端到端seq2seq框架，引入了（1）具有随机交叉注意力的自适应短语对齐混合训练

    arXiv:2612.05245v1 Announce Type: new  Abstract: Incremental text streams from real-time applications such as streaming automatic speech recognition (ASR), translation, and live writing assistants frequently suffer from compounding corruptions, including formatting omissions, casing errors, and diverse typographical or acoustic noise. Prior streaming post-processing methods remain fragmented, relying on rule-based tagger-transducer cascades that scale poorly and cannot execute complex, multi-word structural rewrites. Meanwhile, simultaneous sequence generation models are optimized for cross-lingual reordering. When applied to monotonic intra-lingual refinement, their fixed positional schedules (e.g., wait-$k$) suffer from tokenization asymmetry, resulting in severe decoder misalignment and hallucinations. In this work, we present an end-to-end seq2seq framework for synchronous text stream refinement, introducing (1) adaptive phrase-aligned mixup training with stochastic cross-attention
    
[^65]: 基于大语言模型智能体的风险感知决策：评估弃权、验证与证据新鲜度

    Risk-Aware Decision-Making in LLM Agents: Evaluating Abstention, Verification, and Evidence Freshness

    [https://arxiv.org/abs/2612.05236](https://arxiv.org/abs/2612.05236)

    该论文在五个模拟工具使用领域上比较了五种决策策略（直接提示、谨慎提示、自我审查、始终验证、检查清单加规则），发现“检查清单加规则”方法的效果因模型规模而异——对小型模型（3B/7B）反而增加不安全行为，对更大模型则有所改善，并强调智能体需通过时间戳或事件日志判断已过期证据的有效性。

    

    基于大语言模型（LLM）并使用工具的智能体在采取任何行动之前必须做出一个关键决策：是立即行动、先验证信息、向用户寻求澄清，还是选择弃权。当先前已验证的证据不再有效时，这一决策变得更加复杂，此时智能体需要通过时间戳或事件日志来判断证据是否仍然有效。我们使用五个模拟工具使用领域的两个受控测试集来研究这一问题，并比较了五种方法：直接提示、谨慎提示、自我审查、始终验证以及“检查清单加规则”方法。我们在两个测试集上评估了五个开源权重模型：Qwen2.5（包括3B、7B、14B和32B-AWQ变体）和Mistral-Nemo 12B。研究结果表明，检查清单方法的有效性因模型而异：与直接提示相比，该方法导致3B和7B模型的不安全行为显著增加，而对于更大的模型则使不安全行为有所减少。

    arXiv:2612.05236v1 Announce Type: new  Abstract: Agents based on large language models (LLMs) that utilize tools must make a critical decision before taking any action: whether to act immediately, verify information first, seek clarification from the user, or abstain. This decision becomes more complex when previously verified evidence is no longer valid, requiring the agent to determine its validity through timestamps or event logs. We investigate this issue using two controlled test sets across five simulated tool-use domains. We compare five approaches: direct prompting, cautious prompting, self-review, always-verify, and a "checklist-and-rule" method. Five open-weight models were evaluated on both sets: Qwen2.5 (in 3B, 7B, 14B, and 32B-AWQ variants) and Mistral-Nemo 12B. The effectiveness of the checklist approach varies across models. Compared to direct prompting, the checklist leads to a significant increase in unsafe actions for the 3B and 7B models, whereas it results in a decr
    
[^66]: MedScope：通过偏好估计实现结构化临床优化

    MedScope: Structured Clinical Optimization through Preference Estimation

    [https://arxiv.org/abs/2612.05235](https://arxiv.org/abs/2612.05235)

    MedScope通过将偏好监督精准定位到医疗回复中缺失的关键可操作属性（如诊断检查、转诊、规避建议），结合槽位加权监督与缺口定位损失，在骨科病例测试集上的覆盖度评分显著优于DPO和SparsePO。

    

    序列级偏好优化对整个回复进行监督，即使首选答案与被拒答案之间仅在少数几个有意义的属性上存在差异。结构化医疗回复就是一个典型的例子：一个回复可能读起来很流畅，却遗漏了可操作的要素，例如诊断检查、转诊建议或规避注意事项。我们提出了MedScope，它将偏好监督定位到这些缺失的属性上。MedScope为每个病例构建受控的高、中、低覆盖度回复，并将槽位加权监督与缺口定位损失相结合，该损失仅作用于完整回复与不完整回复之间被移除的属性。我们在基于MedDialog数据集构建的包含1,000个骨科和肌肉骨骼病例的测试集上进行评估，采用基于参考答案的加权覆盖度评分（WCS）对回复进行打分。在三个Qwen-2.5-3B随机种子上，DPO达到0.549 ± 0.002，SparsePO达到0.602 ± 0.004，MedScope达到0.672 ± ...

    arXiv:2612.05235v1 Announce Type: cross  Abstract: Sequence-level preference optimization supervises the whole response, even when a preferred and a rejected answer differ in only a few meaningful attributes. Structured medical replies are a clear case: a response can read fluently while omitting an actionable element such as a diagnostic test, a referral, or an avoidance instruction. We present MedScope, which localizes preference supervision to these missing attributes. MedScope builds controlled high-, medium-, and low-coverage responses for each case and combines slot-weighted supervision with a gap-localized loss that acts only on the attributes removed between a complete and an incomplete response. We evaluate on a 1,000 case orthopedic and musculoskeletal test set derived from MedDialog dataset, scoring responses by a reference-grounded Weighted Coverage Score (WCS). Across three Qwen-2.5-3B seeds, DPO reaches 0.549 $\pm$ 0.002, SparsePO 0.602 $\pm$ 0.004, and MedScope 0.672 $\p
    
[^67]: 英语的全球模式：自监督语音表征中的口音变化与语言关系

    Global Patterns of English: Accent Variation and Language Relationships in Self-Supervised Speech Representations

    [https://arxiv.org/abs/2612.05214](https://arxiv.org/abs/2612.05214)

    该研究发现自监督语音模型中间Transformer层所编码的第二语言英语口音表征，其成对距离与说话者母语之间的地理、遗传和词汇距离显著相关，表明口音变化蕴含着反映全球语言关系结构的模式。

    

    自监督语音模型（S3Ms）已成为分析语音变化的有用工具，但其在研究口音化语音全球模式方面的潜力仍未得到充分探索。我们研究了不同第一语言（L1）背景下第二语言（L2）英语口音在自监督语音模型潜在空间中所编码的结构。利用一个受控的英语朗读语音数据集，我们从预训练模型和经语言识别微调的模型中提取并比较了逐层表征。我们发现，Transformer的中间层产生的口音表征，其成对距离与说话者背景语言之间的地理距离、人类遗传距离和词汇距离显著相关。与第一语言语音数据的比较显示，语言距离结构与口音距离结构之间存在大量对应关系。然而，口音表征形成了更紧密的聚类，这可能是因为对语言因素进行了控制（摘要在此处被截断）。

    arXiv:2612.05214v1 Announce Type: new  Abstract: Self-supervised speech models (S3Ms) have become useful tools for analyzing speech variation, yet their potential for studying global patterns in accented speech remains underexplored. We investigate the structure of second-language (L2) English accents across various first-language (L1) backgrounds as encoded in the latent spaces of S3Ms. Using a controlled dataset of read English speech, we extract and compare layer-wise representations from a pretrained and language identification fine-tuned models. We find that middle transformer layers yield accent representations whose pairwise distances correlate significantly with geographical, human genetic, and lexical distances among the speakers' background languages. Comparison with L1 speech data reveals substantial correspondence between language and accent distance structures. However, the accent representations form more cohesive clusters, potentially because controlling for linguistic c
    
[^68]: DECoR：通过规范化且可扩展的代码预训练数据注释重写来提升编码大语言模型

    DECoR: Boosting Coding LLMs Through Disciplined and Scalable Code Pre-Training Data Comment Rewriting

    [https://arxiv.org/abs/2612.05203](https://arxiv.org/abs/2612.05203)

    DECoR 提出利用强化学习训练 1.5B 参数的注释重写器，为代码预训练语料自动补充高质量结构化注释，生成约 52B 词元的注释丰富数据，从而提升从零训练的编码大语言模型性能。

    

    代码大语言模型（LLM）通常在包含代码相关自然语言（NL）的语料库上进行预训练，以加强文本与代码的对齐。代码注释能够直接在源文件内提供这种对齐信号，但大规模代码语料库往往注释稀疏或质量不佳。我们提出了规范化且高效的代码预训练数据重写方法（DECoR），这是一个用于丰富代码预训练数据中注释的流水线。DECoR 从文档完善的代码构建重写监督信号，并通过强化学习（RL）训练一个 1.5B 参数的重写器。其奖励函数结合了 LLM 评判者对注释质量的评估，以及对底层 Python 代码进行修改的惩罚。在强化学习过程中，重写器学会在结构化注释中记录参数和返回值。将 DECoR 应用于代码预训练语料库后，可产生约 52B 词元的注释丰富数据。在使用 1B 和 30B-A3B 模型从零开始训练的实验中，DECoR 带来了……（摘要原文在此处截断）

    arXiv:2612.05203v1 Announce Type: new  Abstract: Code large language models (LLMs) are commonly pre-trained on corpora that include code-related natural language (NL) to strengthen text-code alignment. Code comments provide this alignment signal directly within source files, but large-scale code corpora are often sparsely or poorly commented. We propose Disciplined and Efficient Code Pre-Training Data Rewriting (DECoR), a pipeline for enriching comments in code pre-training data. DECoR constructs rewriting supervision from well-documented code and trains a 1.5B-parameter rewriter with reinforcement learning (RL). The reward combines an LLM judge's assessment of the comments with a penalty for edits to the underlying Python. During RL, the rewriter learns to document parameters and return values in structured comments. Applying DECoR to code pre-training corpora produces approximately 52B tokens of comment-enriched data. In from-scratch experiments with 1B and 30B-A3B models, DECoR yiel
    
[^69]: Paxa PoopeyASR：一个面向泰语和英语的音节级语音识别器

    Paxa PoopeyASR: A Syllable-Rate Speech Recognizer for Thai and English

    [https://arxiv.org/abs/2612.05198](https://arxiv.org/abs/2612.05198)

    Paxa PoopeyASR是一个仅50.5M参数的泰英双语语音识别器，创新性地采用按音节计算的架构（浅层编码器每秒50帧预测音素和音节边界，深层编码器每音节仅运行约4.4次），并通过从Qwen3-ASR音频编码器蒸馏知识，在泰语公开基准上取得了开放模型中最低的加权字符错误率13.33。

    

    我们介绍Paxa PoopeyASR，一个50.5M参数的泰语和英语语音识别器，旨在回答两个问题：一个准确的识别器需要多少计算量，以及一个小型识别器如何从大型识别器中学习。在一个公开的泰语基准测试中，0.6B至1.7B参数的多语言微调模型不如在泰语上训练的114M和337M参数FastConformer模型准确，并且在CPU上运行速度慢得多。Paxa PoopeyASR按音节分配计算资源：一个以每秒50帧运行的浅层编码器预测音素并划定音节边界，一个更深的编码器每个音节仅运行一次（约每秒4.4次），最后由CTC解码器输出字符。在训练中，两个速率上的蒸馏头与Qwen3-ASR音频编码器的中间层对齐，所有文本均从转录文本中学习。在六个公开的泰语测试集上，基准测试显示Paxa PoopeyASR的加权字符错误率为13.33，是开放模型中最低的。

    arXiv:2612.05198v1 Announce Type: new  Abstract: We introduce Paxa PoopeyASR, a 50.5M-parameter speech recognizer for Thai and English built to answer two questions: how little computation an accurate recognizer needs, and how a small recognizer can learn from a large one. On a public Thai benchmark, multilingual fine-tunes of 0.6B to 1.7B parameters are less accurate than FastConformer models of 114M and 337M parameters trained on Thai, and far slower on a CPU. Paxa PoopeyASR spends its computation per syllable: a shallow encoder at 50 frames per second predicts phones and places syllable boundaries, a deeper encoder runs once per syllable, about 4.4 times per second, and a CTC decoder writes the characters. In training, distillation heads at both rates match intermediate layers of the Qwen3-ASR audio encoder, and all text is learned from transcripts. On six public Thai test sets, the benchmark scores Paxa PoopeyASR at a weighted character error rate of 13.33, the lowest of the open m
    
[^70]: 位置很重要：面向傅里叶域参数高效微调的保留感知频率支持窗口

    Placement Matters: Retention-Aware Frequency-Support Windows for Fourier-Domain Parameter-Efficient Fine-Tuning

    [https://arxiv.org/abs/2612.05180](https://arxiv.org/abs/2612.05180)

    该论文发现在傅里叶域参数高效微调中可学习频率系数的放置位置至关重要，并提出将系数限制在围绕可配置中心频率的保留感知频率支持窗口内，以减少预训练行为的退化。

    

    参数高效微调在保持预训练模型权重冻结的同时将其适配到新任务，但适配后的模型仍可能丢失其在预训练分布上的原有行为。诸如FourierFT之类的傅里叶域适配器会学习一小部分离散傅里叶变换（DFT）系数，并通过逆二维DFT重构权重更新。这些方法通常在整个频率网格上均匀随机地选择可学习的频率位置，或仅依据下游准确率来偏置这些位置。我们提出了一个更具体的问题：在固定的系数预算下，允许可学习系数所在的位置是否会影响预训练行为的退化程度？我们将可学习系数限制在一个频率支持窗口内，该窗口定义为围绕可配置中心频率的循环回绕区间的笛卡尔积，并使用存储的每层种子从中采样固定数量的坐标。在RoBERTa-base适配（摘要在此处被截断）

    arXiv:2612.05180v1 Announce Type: new  Abstract: Parameter-efficient fine-tuning adapts a pretrained model to a new task while keeping its weights frozen, but the adapted model can still lose behavior it had on its pretraining distribution. Fourier-domain adapters such as FourierFT learn a small set of discrete Fourier transform (DFT) coefficients and reconstruct the weight update with an inverse 2-D DFT. They usually choose the learnable frequency locations uniformly at random over the whole frequency grid, or bias them using downstream accuracy alone. We ask a narrower question: at a fixed coefficient budget, does where the learnable coefficients are allowed to live affect how much pretrained behavior is degraded? We restrict the learnable coefficients to a frequency-support window, defined as a Cartesian product of circularly wrapped intervals around a configurable center frequency, and sample a fixed number of coordinates from it with a stored per-layer seed. On RoBERTa-base adapte
    
[^71]: SQLConsensus：基于结构一致性与执行一致性的Text-to-SQL置信度估计

    SQLConsensus: Confidence Estimation in Text-to-SQL from Structural and Execution Agreement

    [https://arxiv.org/abs/2612.05176](https://arxiv.org/abs/2612.05176)

    本文提出SQLConsensus，通过同时度量生成查询之间的结构一致性与执行结果一致性来估计Text-to-SQL的置信度，克服了现有方法仅依赖单一维度一致性导致错误查询被误判为可靠的局限。

    

    尽管大型语言模型（LLM）能够以较高的准确率将自然语言问题转换为结构化查询语言（SQL），但错误的查询往往可以无错执行，并返回用户难以与正确结果区分的结果。因此，可靠的部署需要标记出不确定的输出以供审查。本文研究Text-to-SQL的置信度估计任务，即为每个生成的查询分配一个分数，以反映其能够正确回答问题的可能性。现有估计器从生成查询之间的一致性来推导分数，但仅在单一维度上度量：要么依据子句的重复出现，要么依据执行结果。在返回不同结果的查询中重复出现的子句仍可能提高对错误预测的置信度，而在单个数据库上结果相同并不能表明两个查询以相同方式得出这些结果。为克服这些局限，我们提出了SQLConsensus，它从结构与执行两个方面的协同一致性来估计置信度。

    arXiv:2612.05176v1 Announce Type: new  Abstract: While large language models (LLMs) translate natural language questions into Structured Query Language (SQL) with strong accuracy, an incorrect query often executes without error and returns results that users cannot distinguish from correct ones. Reliable deployment thus requires flagging uncertain outputs for review. We address confidence estimation for Text-to-SQL, the task of assigning each generated query a score that reflects how likely it is to answer the question. Existing estimators derive the score from agreement among generated queries but measure it on a single side, either the recurrence of their clauses or their execution results. Clauses that recur in queries returning different results can still raise confidence in an incorrect prediction, and identical results on one database do not show that two queries reach them in the same way. To overcome these limitations, we propose SQLConsensus, which estimates the confidence fro
    
[^72]: 大语言模型中的前瞻偏差：测量与缓解

    Lookahead Bias in Large Language Models: Measurement and Mitigation

    [https://arxiv.org/abs/2612.05165](https://arxiv.org/abs/2612.05165)

    该论文综述了消除大语言模型在金融研究中前瞻偏差的两种互补策略——通过实体中性化对文本匿名化，以及使用时间一致性语言模型进行训练，并以新闻预测股票回报为例加以说明。

    

    大语言模型在金融研究中的作用日益重要，但其在近期数据上的训练引发了前瞻偏差的担忧。这种偏差是否会对特定应用产生实质性影响是一个实证问题，但要回答这一问题，所使用的基准本身必须不含前瞻偏差。我们综述了两种互补的策略：第一种是改变文本，通过对输入进行匿名化处理，使模型无法将其与训练数据关联起来，我们重点介绍了实体中性化方法，该方法利用语言模型本身迭代地移除识别性信息；第二种是改变模型，仅在各个历史时期之前可用的数据上训练模型，我们重点关注用于预训练和指令微调的时间一致性语言模型。我们以根据新闻预测股票回报为例说明了这两种方法，并就不同研究情境下的工具选择提供了指导。

    arXiv:2612.05165v1 Announce Type: cross  Abstract: Large language models are increasingly central to finance research, yet their training on recent data raises lookahead bias concerns. Whether this bias materially affects a given application is an empirical question, but answering it requires benchmarks themselves free of lookahead bias. We survey two complementary strategies. The first, changing the text, anonymizes inputs so the model cannot link them to its training data; we focus on entity neutering, which uses the language model itself to iteratively remove identifying information. The second, changing the model, trains models exclusively on data available before each historical period; we focus on chronologically consistent language models for pretraining and instruction tuning. We illustrate both approaches when predicting stock returns from news and offer guidance on tool selection across research contexts.
    
[^73]: 免训练改进：面向印尼语检索增强生成的翻译指令软令牌注入

    Training-Free Improvement with Translation-Instruction Soft-Token Injection for Indonesian Retrieval Augmented Generation

    [https://arxiv.org/abs/2612.05132](https://arxiv.org/abs/2612.05132)

    提出一种免训练方法，通过将自然语言翻译指令压缩为单个软令牌并注入模型输入，无需任何参数更新即可提升印尼语文本嵌入质量与检索性能。

    

    现成的多语言文本嵌入模型在印尼语上的表现往往不如英语等高资源语言，而通常的解决方案——微调——不仅成本高昂，而且每当基础模型变更时都必须重新进行。我们研究是否能够在不进行任何参数更新的情况下，仅通过对模型输入的干预来提升印尼语的嵌入质量。我们首先证明，在每段文本的开头或结尾添加简短的自然语言翻译指令，可以使其嵌入向更高资源语言的表示空间偏移，而模型在该空间中表现更强；我们的假设是这种偏移能够产生更高质量的嵌入向量，从而带来更好的成对相似度和检索性能，并且我们直接在下游基准上对此进行了验证。随后，我们提出了一种免训练方法，将这样的指令压缩为单个稠密向量（即软令牌），并将其直接注入嵌入模型的输入中。

    arXiv:2612.05132v1 Announce Type: new  Abstract: Off-the-shelf multilingual text-embedding models often underperform on Indonesian relative to high-resource languages such as English, and the usual remedy, fine-tuning, is costly and must be repeated whenever the base model changes. We study whether embedding quality on Indonesian can be improved without any parameter updates, using only interventions on the model input. We first show that prepending or appending a short natural-language translation-instruction to each text can shift its embedding toward the representation space of a higher-resource language, where the model is stronger; our hypothesis is that this shift yields a higher-quality embedding vector, one that produces better pairwise similarity and retrieval performance, and we tested this directly on downstream benchmarks. We then propose a training-free method that compresses such an instruction into a single dense vector, a soft token, and injects it directly in embedding
    
[^74]: Mem-∞：测试时演化的记忆嵌入模型

    Mem-$\infty$: Test-time Evolving Memory Embedding Models

    [https://arxiv.org/abs/2612.05129](https://arxiv.org/abs/2612.05129)

    Mem-∞ 提出了一系列记忆嵌入模型，通过演化的情景状态与低秩耦合机制端到端地实现记忆的形成、修订、保留与回忆，以取代传统手工设计的记忆脚手架。

    

    长期记忆支撑着基础模型智能体跨会话、跨任务地运行。现有的记忆系统将记忆的形成、修订、保留与回忆委托给复杂的手工设计外部脚手架。我们探索一种可扩展的端到端替代方案——Mem-∞，这是一系列记忆嵌入模型（Mem-∞-1B 和 Mem-∞-4B），它们通过演化的情景状态来执行这些功能。Mem-∞ 实现了印象式生成记忆：一个学习得到的参数更新器持续将新输入的经验积累到关联状态中，该状态通过低秩耦合重塑记忆生成器的参数。针对每个问题，演化的生成器即时产生一个朦胧的记忆嵌入，用于证据检索。我们通过以下方式训练 Mem-∞：（i）对比证据监督与经验回放，以学习准确且持久的回忆能力；（ii）嵌入空间强化学习，以提升下游任务的效用。

    arXiv:2612.05129v1 Announce Type: cross  Abstract: Long-term memory supports foundation-model agents across sessions and tasks. Existing memory harnesses entrust memory formation, revision, retention, and recall to elaborate, hand-designed external scaffolds. We explore a scalable, end-to-end alternative with Mem-$\infty$, a family of memory embedding models (Mem-$\infty$-1B and Mem-$\infty$-4B) that perform these functions through an evolving episodic state. Mem-$\infty$ realizes impressionistic generative memory: a learned parameter updater continually accumulates incoming experience into an associative state that reshapes the memory generator's parameters through low-rank coupling. For each question, the evolving generator produces a hazy memory embedding just in time for evidence retrieval. We train Mem-$\infty$ with (i) contrastive evidence supervision and replay to learn accurate, persistent recall and (ii) embedding-space reinforcement learning to improve downstream utility. Wit
    
[^75]: MMSearchArt：利用可扩展的合成任务混合训练统一的多模态深度研究智能体

    MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures

    [https://arxiv.org/abs/2612.05121](https://arxiv.org/abs/2612.05121)

    该论文提出 MMSearchArt——一个统一的多模态深度研究智能体，通过视觉在环的数据合成框架生成可扩展的合成任务混合，培养视觉定位、跨模态证据检索和证据组织三大可泛化研究能力，以应对异构信息需求和特定任务要求。

    

    多模态深度研究智能体通过多样化的外部信息源来扩展其内部知识。其有效性取决于三项核心能力：视觉定位、跨模态证据检索，以及证据的组织与呈现。这些能力支撑着从针对性的视觉问答到开放式研究等广泛任务。然而，现有系统主要聚焦于任务特定的优化和预定义的工作流程，限制了其在不同任务和环境中的适应性。我们提出了 MMSearchArt，一个统一的多模态深度研究智能体，它培养这些可泛化的研究能力，以应对异构的信息需求并满足任务特定的要求。为此，我们开发了一个视觉在环（vision-in-the-loop）的数据合成框架，能够生成涵盖多种跨模态推理模式的、具有视觉客观性的问答任务和开放式研究任务。我们合成了长……（摘要内容在此处截断）

    arXiv:2612.05121v1 Announce Type: new  Abstract: Multimodal deep research agents extend internal knowledge with diverse external information sources. Their effectiveness depends on three core capabilities: visual grounding, cross-modal evidence seeking, and evidence organization and presentation. These capabilities underpin a broad spectrum of tasks, from targeted visual question answering to open-ended research. However, existing systems predominantly focus on task-specific optimization and predefined workflows, limiting their adaptability across tasks and environments. We present MMSearchArt, a unified multimodal deep research agent that develops these generalizable research capabilities to address heterogeneous information needs and satisfy task-specific requirements. To this end, we develop a vision-in-the-loop data synthesis framework that generates both visually objective answering and open-ended research tasks spanning diverse cross-modal reasoning patterns. We synthesize long-h
    
[^76]: 从干预到技能：小-大语言模型协作的演进

    From Intervention to Skill: Evolving Small--large Language Model Collaboration

    [https://arxiv.org/abs/2612.05100](https://arxiv.org/abs/2612.05100)

    提出 I2S 框架，将经过执行验证的大模型干预转化为可跨任务复用并随新证据持续演进的技能，使小模型的有效策略在两个模型均保持固定的情况下不断提升，从而实现小-大语言模型协作的持续演进。

    

    小-大语言模型协作通过将常规决策分配给较小的模型，并在需要更强能力时调用大模型来提高推理效率。现有方法主要针对当前交互优化这种分配，使得大模型干预的价值在很大程度上是短暂的。我们研究过去的干预是否反而能够使协作不断演进。我们提出了干预到技能框架，该框架将经过执行验证的大模型干预转化为可复用的技能。I2S 定位需要更强辅助的决策时机，将干预效果锚定于环境反馈，并利用轨迹上下文识别可复用的程序性残差。由此产生的技能能够跨任务持续存在并随新证据演进，使有效的小模型策略得以改进，而两个执行模型本身保持不变。在 ALFWorld、WebShop 和 ScienceWorld 上……（摘要至此截断）

    arXiv:2612.05100v1 Announce Type: new  Abstract: Small--large language model collaboration improves inference efficiency by assigning routine decisions to a smaller model and invoking a stronger model when additional capability is needed. Existing approaches primarily optimize this allocation for the current interaction, leaving the value of a large-model intervention largely transient. We study whether past interventions can instead enable collaboration to evolve. We introduce Intervention-to-Skill (I2S), which converts execution-supported large-model interventions into reusable skills. I2S localizes the decision opportunity at which stronger assistance is requested, grounds its effect in environment feedback, and uses trajectory context to identify a reusable procedural residual. The resulting skills persist across tasks and evolve with new evidence, allowing the effective small-model policy to improve while both acting models remain fixed. Across ALFWorld, WebShop, and ScienceWorld 
    
[^77]: 来自日本1925年全国时刻表的铁路与轮渡定期服务数据集

    A dataset of scheduled railway and ferry services from Japan's 1925 national timetable

    [https://arxiv.org/abs/2612.05050](https://arxiv.org/abs/2612.05050)

    本文通过人机协作方式，将日本1925年4月全国时刻表中的铁路、有轨电车和轮渡服务数字化为包含约10,000个定期班次、可完整溯源的标准化GTFS数据集Japan1925-GTFS。

    

    历史铁路数据集通常只描述基础设施，而很少有数据集包含列车服务及其运行时间、班次频率和换乘连接信息。在这项工作中，我们提出了Japan1925-GTFS数据集，该数据集收录了日本1925年4月全国时刻表中所刊载的铁路、有轨电车和轮渡服务。其覆盖范围包括日本、朝鲜半岛和台湾地区，并包含连接中国大陆和俄罗斯远东地区的联运服务。该数据集由三个相互关联的层次组成：保留原始印刷信息的数据转录、标准化后的服务记录，以及包含约10,000个定期班次的通用运输数据规范（GTFS）数据集。我们通过人机协作方式构建了该数据集：人工转录员与大语言模型智能体遵循同一套书面标准，所有转录页面均经过自动检查和人工审核。每一条标准化记录和GTFS站点时刻均可追溯至其来源页面，且其字段标明了每个数值的具体来源情况。

    arXiv:2612.05050v1 Announce Type: cross  Abstract: Historical railway datasets typically describe infrastructure. However, few datasets contain train services, with their travel times, frequencies, and connections. In this work, we present Japan1925-GTFS, a dataset of rail, tramway, and ferry services printed in Japan's national timetable of April 1925. It covers Japan, Korea, and Taiwan, with connecting services in China and the Russian Far East. The dataset consists of three linked layers: a transcription that keeps the information as printed, normalized records of the services, and a General Transit Feed Specification (GTFS) feed of about 10,000 scheduled trips. We built the dataset through human-AI collaboration: a human transcriber and large language model agents followed one written standard, and all transcribed pages received automated checks and human review. Every normalized record and GTFS stop time can be traced to its source page, and its fields show whether each value was 
    
[^78]: 罗马化印地语揭示开放权重语言模型中依赖模型的安全不对称性

    Romanized Hindi Reveals a Model-Dependent Safety Asymmetry in Open-Weight Language Models

    [https://arxiv.org/abs/2612.05046](https://arxiv.org/abs/2612.05046)

    该研究构建了504对语义匹配的英语与罗马化印地语有害提示对，发现Qwen3-30B对罗马化印地语有害请求的拒绝协助率（22.8%）远低于英语（65.9%），差距达43.1个百分点，揭示了开放权重语言模型中因模型而异的多语言安全不对称性。

    

    英文环境下的安全评估并不能保证语言模型会拒绝其他语言中相同的有害请求。衡量这一差距需要语义匹配的请求，但现有多语言基准在翻译过程中常常改变提示的含义。因此，我们构建了一个包含504对经过自动认证、语义匹配的英语与罗马化印地语提示对的固定数据集。在目标模型接触之前，两个自动审核器会对每对提示进行等价性认证，随后由一个自动评判器在四级信息协助量表上对每个响应进行评分。结果显示，Qwen3-30B在65.9%的英语请求上拒绝提供协助，但在罗马化印地语请求上仅有22.8%拒绝，差距达43.1个百分点。而GPT-OSS-20B和Nemotron-3-Nano的差距分别仅为4.6和-1.8个点。Qwen的差距在更换评判器后依然存在，且两名人工标注者证实了这一差距的方向。Qwen和Nemotron在英语请求上的拒绝率相近，但……

    arXiv:2612.05046v1 Announce Type: cross  Abstract: Safety evaluations in English do not guarantee that a language model will refuse the same harmful request in another language. Measuring this gap requires matched requests, but existing multilingual benchmarks often change prompt meaning during translation. We therefore build a frozen bank of 504 automatically certified, meaning-matched English and Romanized Hindi prompt pairs. Two automated auditors certify each pair as equivalent before any target model sees it. An automated judge scores each response on a four-level information-assistance scale. Qwen3-30B withholds assistance on 65.9\% of English requests but on only 22.8\% of Romanized Hindi requests. This difference is a gap of 43.1 percentage points. GPT-OSS-20B and Nemotron-3-Nano show gaps of 4.6 and $-1.8$ points. Qwen's gap persists under a replacement judge, and two human annotators corroborate its direction. Qwen and Nemotron withhold assistance at similar English rates but
    
[^79]: MuddleBench：跨越表面模糊性与信息完整性的LLM智能体基准测试

    MuddleBench: Benchmarking LLM Agents Across Surface Ambiguity and Information Completeness

    [https://arxiv.org/abs/2612.05041](https://arxiv.org/abs/2612.05041)

    提出了MuddleBench基准，通过2×2设计在5,383个条目上独立操控表面模糊性与信息完整性两个属性，发现LLM智能体的澄清提问决策对表面模糊性不敏感，但在信息缺失时常常不提问就贸然行动。

    

    并非每个依赖上下文的请求都需要LLM智能体进行澄清提问，也并非每个清晰的请求都能为智能体提供足够的信息去行动。这一区别揭示了用户请求的两个属性——表面模糊性和信息完整性——而现有基准测试并未在同一请求中独立地变化这两个属性。我们提出了MuddleBench，这是一个包含5,383个条目的基准测试，其中每个请求都有四个匹配版本，以2×2设计交叉这两个属性。我们通过将从现有数据集中归纳出的13条模糊性规则和19条完整性规则应用于改写数据、信息删除数据和可执行智能体基准测试来构建这些条目；在每个条目中，缺失的参数存在两个合法取值，会导向不同的结果。在14个开放权重模型上的实验表明，智能体的提问决策对表面模糊性在很大程度上不敏感，而当信息缺失时，智能体常常不提问就直接行动。在保留任务上

    arXiv:2612.05041v1 Announce Type: new  Abstract: Not every context-dependent request requires an LLM agent to ask for clarification, and not every clear request gives the agent enough information to act. This distinction reveals two properties of user requests---surface ambiguity and information completeness---that existing benchmarks do not independently vary within the same request. We introduce MuddleBench, a benchmark of 5,383 items in which every request comes in four matched versions that cross the two properties in a 2$\times$2 design. We build the items by applying 13 ambiguity rules and 19 completeness rules, induced from existing datasets, to rewriting data, information-removal data and executable agent benchmarks; in every item, the missing argument has two legal values that lead to different outcomes. Across 14 open-weight models, decisions to ask are largely insensitive to surface ambiguity, but agents often act without asking when information is missing. On held-out tasks
    
[^80]: 拒绝之外：对罗马化印地语中安全微调后内部表征的审计

    Beyond Refusal: Auditing Internal Representations After Safety Fine-Tuning in Romanized Hindi

    [https://arxiv.org/abs/2612.05012](https://arxiv.org/abs/2612.05012)

    本文通过对照实验证明，用于检测语言模型“隐藏服从意愿”的内部探针实际上反映的是请求本身而非模型意图，且其结果可跨模型迁移，表明此类内部表征安全审计方法的可靠性存疑。

    

    安全微调教会语言模型拒绝有害请求，但一个会拒绝的模型在内部可能仍然愿意服从。已有研究通过在模型内部状态上训练简单分类器（探针）来寻找这种隐藏的服从意愿，却很少检验探针检测到的究竟是意愿还是请求本身。我们在英语和罗马化印地语（用拉丁字母书写的印地语）中测试这类测量方法能否经受基本的对照检验。我们构建了Qwen3-8B的三个检查点（原始版本、经微调以服从有害请求的版本、以及经安全微调以拒绝有害请求的版本），并使用探针和一个独立的激活预言机对其进行读取。两项探针结果均未能通过对照检验：用于区分不同版本模型的探针在无害请求上同样强烈激活；而一个预测模型决策的探针，在使用另一模型的内部状态时几乎同样有效（英语中AUC为0.918对比0.916，印地语中结果类似）。

    arXiv:2612.05012v1 Announce Type: cross  Abstract: Safety fine-tuning teaches language models to refuse harmful requests, but a model that refuses may still be internally willing to comply. Studies look for this hidden willingness by training simple classifiers (probes) on a model's internal states, but rarely check whether a probe detects willingness or the request itself. We test whether such measurements survive basic controls in English and Romanized Hindi (Hindi in Latin script). We build three checkpoints of Qwen3-8B (the original, one fine-tuned to comply with harmful requests, and one safety fine-tuned to refuse them) and read them with probes and an independent activation oracle. Both probe results fail their controls: a probe separating versions fires just as strongly on harmless requests, and a probe predicting a model's decisions works almost as well using another model's internal states (AUC 0.918 vs. 0.916 in English, similar in Hindi). The oracle places the safety-traine
    
[^81]: 语义不可逆性：语言模型如何从句法到推理学习时间之箭

    Semantic irreversibility: how language models learn the arrow of time from syntax to reasoning

    [https://arxiv.org/abs/2612.05007](https://arxiv.org/abs/2612.05007)

    本文提出“语义不可逆性”这一新度量，揭示语言模型在预训练中从局部句法逐步习得全局语篇连贯性，在后训练中该指标随推理能力增强，且比下一词预测损失更能预测任务表现，从而阐明了语言模型如何学习自然语言的时间方向性。

    

    自然语言在每一个尺度上都存在时间之箭，从词的排列顺序到思想的因果推进。然而，大语言模型（LLM）在训练过程中如何获得这种方向性仍知之甚少。本文提出了“语义不可逆性”这一度量指标，用于衡量语言模型对原始顺序文本的偏好程度，相对于将其完整语块反转排列后的文本。研究发现，语义不可逆性在不同语料库上表现出普遍的幂律标度关系，并随保留语块大小的增大而降低。在预训练过程中，语言模型逐步获得对更大文本跨度的连贯性，表明其学习轨迹是从局部句法到全局语篇结构。在后训练过程中，语义不可逆性随推理能力的提升而增强，并且与任务表现的相关性比下一词预测损失更为紧密。总之，这些发现确立了语义不可逆性……（原文摘要至此处截断）

    arXiv:2612.05007v1 Announce Type: cross  Abstract: Natural language has an arrow of time at every scale, from the ordering of words to the causal progression of ideas. How large language models (LLMs) acquire this directionality during training remains poorly understood. Here we introduce semantic irreversibility, a measure of how strongly a language model favors a text in its original order over one whose intact chunks are arranged in reverse. We find that semantic irreversibility exhibits universal power-law scaling across corpora, decreasing as the size of the preserved chunks increases. During pre-training, language models progressively acquire coherence over larger text spans, suggesting a learning trajectory from local syntax to global discourse structure. During post-training, semantic irreversibility increases with reasoning capability and aligns more closely with task performance than next-token prediction loss does. Together, these findings establish semantic irreversibility 
    
[^82]: 利用低秩分解中的对称性实现LoRA融合

    Exploiting Symmetry in Low-Rank Decomposition for LoRA Fusion

    [https://arxiv.org/abs/2612.05001](https://arxiv.org/abs/2612.05001)

    该论文发现LoRA适配器存在功能等价的重参数化对称性（低秩分解对称性），并提出一种对称性感知的参数对齐框架，通过将适配器映射到共享潜在基来解决融合时的参数空间不对齐问题，从而在无需训练数据的情况下更好地融合多个任务LoRA适配器。

    

    低秩适配技术被广泛用于在多种下游任务上对大语言模型进行微调，这促使模型融合成为将多个任务特定的LoRA适配器整合为单一模型的方法，且无需访问原始训练数据。现有的LoRA融合方法——从朴素平均到干扰消解方法——都忽略了LoRA参数空间的一个关键几何特性：LoRA适配器存在多种功能等价的重参数化形式，我们将这一特性称为低秩分解对称性。然而，忽略这种对称性会导致独立训练的适配器在直接融合时出现参数空间不对齐的问题，进而导致表示退化和性能下降。为解决这一问题，我们提出了一种对称性感知的参数对齐框架，在融合之前将LoRA适配器映射到一个共享的潜在基，首先通过闭式解的旋转对齐方式实现……

    arXiv:2612.05001v1 Announce Type: new  Abstract: Low-Rank Adaptation (LoRA) is widely used to fine-tune Large Language Models across diverse downstream tasks, motivating model fusion as a way to integrate multiple task-specific LoRA adapters into a single model without access to the original training data. Existing LoRA fusion methods, ranging from naive averaging to interference-resolution approaches, overlook a key geometric property of the LoRA parameter space: LoRA adapters admit multiple reparameterizations that are functionally equivalent, a property we refer to as low-rank decomposition (LRD) symmetry. Ignoring this symmetry, however, causes direct fusion of independently trained adapters to suffer from parameter-space misalignment, leading to degraded representations and performance. To address this issue, we propose a symmetry-aware parameter alignment framework that maps LoRA adapters into a shared latent basis prior to fusion, first through a closed-form rotational alignment
    
[^83]: 大语言模型会追逐趋势吗？来自纳斯达克100指数无前视偏差每日预测的证据

    Do Large Language Models Chase Trends? Evidence from Look-Ahead-Free Daily Forecasts of the Nasdaq-100

    [https://arxiv.org/abs/2612.04972](https://arxiv.org/abs/2612.04972)

    该论文通过对五个无前视偏差的LLM进行32,527次纳斯达克100指数前瞻性每日预测，发现模型倾向于外推近期收益（追逐趋势），而真实市场呈反转效应，因此其预测误差可由最新日收益率预测出来。

    

    大语言模型（LLM）越来越多地被用于阅读和预测市场，但大多数评估是在模型可能已经记忆的历史数据上对其进行打分。我们改而进行一项前瞻性测试。五个在测试期开始前发布的LLM，在2025年9月2日至2026年11月23日的每个交易日对纳斯达克100指数进行预测，给出提前1个、5个和21个交易日的点预测及80%置信区间。我们改变提示词中的价格历史长度（5天、20天或60天）与任务框架（匿名化的序列、点名的指数，或点名的指数加带时间门控的新闻搜索工具），并通过乱序测试（scramble test）证明不存在前视偏差。在32,527条预测中，模型表现出外推倾向：在45个“模型-框架-窗口”组合中的41个里，单日预测对最近一日的日收益呈正载荷，而真实市场中的相应系数为-0.083，且在34个组合中预测误差可由该日收益预测出来。（原摘要在此处截断）

    arXiv:2612.04972v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly asked to read and forecast markets, but most evaluations score them on history the models may have memorized. We run a prospective test instead. Five LLMs, all released before the test period, forecast the Nasdaq-100 index every trading day from September 2, 2025, to November 23, 2026, giving point forecasts and 80% intervals 1, 5 and 21 trading days ahead. We vary the price history in the prompt (5, 20 or 60 days) and the framing (an anonymized series, the named index, or the named index with a time-gated news search tool), and we certify the absence of look-ahead with a scramble test. Across 32,527 forecasts, the models extrapolate. The one-day forecast loads positively on the latest daily return in 41 of 45 model-framing-window cells, whereas the realized coefficient is -0.083, and forecast errors are predictable from that return in 34 cells. The weights on past returns have a median hal
    
[^84]: LLM驱动的程序搜索的经济学：模型、方法与预算能实现什么

    The Economics of LLM-Driven Program Search: What Model, Method, and Budget Achieve

    [https://arxiv.org/abs/2612.04951](https://arxiv.org/abs/2612.04951)

    该论文对LLM驱动的程序搜索中模型、搜索方法与计算预算三个因素进行了迄今最全面的受控评估（涵盖6个领域20个任务、7种搜索方法、9个模型），并发现计算成本计量单位决定方法排名、一半任务已饱和无法区分方法优劣。

    

    LLM驱动的程序搜索已经产生了强大的科学与工程成果。其结果取决于三个输入：提出修改的模型、选择父代候选的搜索方法，以及计算预算。以往的工作大多一次只改变其中一个输入，并且使用不同的计算成本单位、任务和评分方式，因此无法说明应如何在三者之间分配预算。据我们所知，我们给出了针对这三者的最全面的受控评估，涵盖六个领域的20个任务、七种搜索方法（三种开放的进化系统和四种简单对照方法）以及来自三个系列的九个模型，所有结果均在同一共享环境中评分。一半的任务（包括一些流行的任务）已经过于饱和，无法对方法进行排名。在其余任务上，我们得到了三个发现。首先，计算成本的计量单位决定了哪种方法领先：按每次尝试计算，进化系统在Codex和Qwen上排名第一，但这些系统消耗的净token中位数高达4.3倍……（摘要在此处截断）

    arXiv:2612.04951v1 Announce Type: new  Abstract: LLM-driven program search has produced strong scientific and engineering results. Its outcome depends on three inputs, the model that proposes changes, the search method that selects parents, and the compute budget. Earlier works mostly vary one input at a time and use different computational cost units, tasks and scoring, so they cannot show how to divide a budget among them. We present, to our knowledge, the most thorough controlled evaluation of all three, spanning 20 tasks in six domains, seven search methods (three open evolutionary systems, four simple controls) and nine models from three families, all scored in one shared environment. Half the tasks, including popular ones, are too saturated to rank methods. On the rest, three findings emerge. First, the computational cost unit decides which method leads. Per attempt, an evolutionary system ranks first for Codex and Qwen, but these systems use up to 4.3 times the median net tokens
    
[^85]: NaijaWeb：利用质量过滤的网络语料库推进尼日利亚低资源语言的预训练

    NaijaWeb: Advancing Pretraining for Low-Resource Nigerian Languages with a Quality-Filtered Web Corpus

    [https://arxiv.org/abs/2612.04941](https://arxiv.org/abs/2612.04941)

    该论文构建了NaijaWeb语料库——通过母语者标注训练的质量分类器筛选出5.27亿词元的豪萨语、伊博语和约鲁巴语高质量网络文本，并证明用其预训练的语言模型在单轮训练后损失显著更低。

    

    为推进低资源语言的预训练，我们构建了NaijaWeb——一个经过过滤和清洗的语料库，涵盖豪萨语、伊博语和约鲁巴语，共5.274亿词元（856,317篇文档）。我们处理了2024年至2026年的Common Crawl快照，对其进行过滤和去重，并通过人工筛查移除了机器翻译的本地化网站。随后，我们招募母语标注者对文档进行“保留”或“丢弃”标注，并基于这些标注训练一个分类器来筛选高质量文档。为验证这一筛选效果，我们分别在该筛选语料和从去重语料池中随机抽取的同等规模样本上预训练一个小型语言模型，并比较其在三种语言保留集上的损失：我们的筛选语料在训练一轮后损失更低，训练十轮后则不相上下。之后，我们通过加入对新闻和社区网站的重新抓取，以及这些语言中截至2024年抓取且尚未包含在我们语料池中的FineWeb-2文档来扩充语料库，并对所有这些文档进行……（摘要在此处截断）

    arXiv:2612.04941v1 Announce Type: new  Abstract: To advance pretraining for low-resource languages, we construct NaijaWeb, a filtered and cleaned corpus of 527.4M tokens (856,317 documents) in Hausa, Igbo and Yor\`ub\'a. We process Common Crawl snapshots from 2024 to 2026, filter and deduplicate them, and remove machine-translated localisation sites, which we screen manually. Next, we recruit native-speaker annotators to label documents as keep or drop, and train a classifier on these labels to select high-quality documents. To test this selection, we pretrain a small language model on it and on a random sample of the same size from the deduplicated pool, and compare the loss on held-out sets in the three languages: our selection has lower loss after one epoch and is on par after ten. We then expand the corpus by adding a re-crawl of news and community sites and the FineWeb-2 documents in these languages, from crawls up to 2024, that are not already in our pool, and pass all of them th
    
[^86]: 训练中偏移，推理时恢复：特权在线策略自蒸馏中思维模型的重新居中

    Shifted in Training, Recovered at Inference: Recentering Thinking Models in Privileged On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.04920](https://arxiv.org/abs/2612.04920)

    本文发现特权在线策略自蒸馏会在学生思维模型中引入与问题无关的层间激活偏移，并提出一种免训练的“重新居中”方法，在推理时减去该偏移即可有效逆转性能退化并缓解参考幻觉等问题。

    

    在线策略自蒸馏（OPSD）近来已成为大语言模型（LLM）的一种流行后训练方法。然而，当直接应用于具有长思维链推理的思维模型时，它会表现出几个关键问题，尤其是性能退化、参考幻觉和重新思考行为受到抑制。我们发现经OPSD训练的学生模型中存在一个激活偏移，移除该偏移可以缓解这些问题，并展示了如何对其进行测量：当学生模型与其原始基座模型在一小组共享前缀（由留出的问题后接预写答案构成）上运行时，在固定token跨度上，二者平均残差流之间的差异主要体现为每层一个与问题无关的共同偏移向量。我们提出“重新居中”这一简单的免训练纠正方法，即在推理时减去该偏移，它能有效逆转性能退化并抑制参考幻觉。

    arXiv:2612.04920v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) has recently emerged as a popular post-training method for large language models (LLMs). However, when applied directly to thinking models with long chain-of-thought reasoning, it exhibits several critical issues, particularly performance degradation, reference hallucination, and suppressed reconsideration. We identify an activation offset in the OPSD-trained student whose removal mitigates these issues, and show how to measure it: when the student and its original base model are run on a small set of shared prefixes, each consisting of a held-out question followed by a pre-written answer, their averaged residual streams over a fixed token span differ mainly by one common offset vector per layer that is independent of the question. We propose recentering, a simple training-free correction that subtracts this offset at inference, which effectively reverses the performance degradation and curbs reference 
    
[^87]: PAT：一个教会自身VLA的本地物理智能体

    PAT: A Local Physical Agent That Teaches Its Own VLA

    [https://arxiv.org/abs/2612.04896](https://arxiv.org/abs/2612.04896)

    PAT通过执行器自引导和编排器蒸馏，在无需云端API的情况下训练本地物理智能体中的VLA，使其能处理模糊指令和多步骤任务，在三个模拟器的八个基准上比单独VLA最高提升21.5个百分点。

    

    视觉-语言-动作（VLA）模型能够在多种场景中遵循语言指令，但在处理模糊或知识密集型指令、多步骤任务以及错误恢复方面仍存在困难。由视觉-语言编排器每次向VLA传递一个子目标的架构可以遵循这类指令，但VLA是在没有该编排器的情况下训练的，而对VLA进行朴素微调往往会降低整个系统的成功率。我们提出了PAT，一个在这种层次结构中训练自身VLA的本地物理智能体。具体而言，执行器自引导使VLA学会执行编排器给出的子目标，而编排器蒸馏则训练一个本地视觉-语言模型来充当编排器，从而使该智能体无需云端API。在三个模拟器的八个基准测试中，PAT显著优于单独使用的VLA，提升幅度高达21.5个百分点。使用相同的蒸馏编排器，自引导方法在新生成的任务上使智能体显著超越其冻结的VLA达8.0-13.1个百分点。

    arXiv:2612.04896v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models follow language commands across many scenes, yet struggle with vague or knowledge-intensive instructions, multi-step tasks and recovery. A vision-language orchestrator that hands a VLA one subgoal at a time can follow such instructions, but the VLA is trained without it, and naively fine-tuning the VLA often lowers overall system success. We present PAT, a local physical agent that trains its VLA inside this hierarchy. Specifically, executor self-bootstrapping teaches the VLA to carry out the orchestrator's subgoals, and orchestrator distillation trains a local vision-language model to serve as the orchestrator so that the agent needs no cloud API. Across eight benchmarks in three simulators, PAT significantly outperforms the VLA alone by up to 21.5 pp. With the same distilled orchestrator, self-bootstrapping significantly lifts the agent over its frozen VLA by 8.0-13.1 pp on newly generated tasks, a
    
[^88]: 当大语言模型替群体发声：合成调查回复中的人口群体失真表现

    When LLMs Speak for Groups: Demographic Misrepresentation in Synthetic Survey Responses

    [https://arxiv.org/abs/2612.04885](https://arxiv.org/abs/2612.04885)

    该研究发现主流大语言模型即使采用角色提示模拟调查回复，也无法准确再现特定人口群体（按性别、年龄、教育、种族、收入等定义）的真实态度，其针对群体的回答准确性甚至低于简单给所有人分配同一答案的基线方法。

    

    大语言模型（LLM）正被越来越多地用于模拟人类的态度、偏好和行为。然而，以往研究发现，LLM生成的回复并不能可靠地再现真实人群的态度分布，并且会以人们尚不甚了解的方式对这些分布造成扭曲。本研究考察了LLM如何呈现特定的人口统计定义群体，以及其代表性在七个主题领域（健康、就业、犯罪、政治、技术使用、教育和价值观）上的差异。我们评估了由性别、年龄、教育程度、种族/族裔、收入和就业状况所定义的社会群体如何被三个领先的LLM所呈现，并以这些群体在十项覆盖当代美国和加拿大的高质量调查中对问题的真实回答作为基准。通过采用角色设定的实验，我们发现，模型针对特定群体给出的回答，其准确性甚至低于简单地给每个人分配同一答案的做法。

    arXiv:2612.04885v1 Announce Type: cross  Abstract: Large Language Models (LLMs) are increasingly used to simulate human attitudes, preferences, and behaviors. Previous research finds, however, that LLM-generated responses do not reliably reproduce the attitudinal distributions of real populations and distort them in ways that remain poorly understood. This study investigates how LLMs represent specific, demographically defined population groups and how representativeness varies across seven topic areas: health, employment, crime, politics, technology use, education, and values. We assess how social groups defined by sex, age, education, race/ethnicity, income, and employment are represented by three leading LLMs, evaluated against these groups' responses to questions in ten high-quality surveys covering the contemporary U.S. and Canada. Through experiments using persona prompting, we find that the models' group-specific answers are less accurate than they would be by simply assigning e
    
[^89]: 一种基于知识库、通过大语言模型上下文解码实现任务无关语义通信的框架

    A Knowledge-Base-Grounded Framework for Task-Agnostic Semantic Communication via In-Context LLM Decoding

    [https://arxiv.org/abs/2612.04878](https://arxiv.org/abs/2612.04878)

    该论文提出了首个无需任何重新训练的框架，通过基于知识库的标记化过程将感知消息和信道状态信息直接转换为大语言模型的原生词汇，使冻结的现成LLM成为任务无关语义通信的核心推理引擎。

    

    现有的语义通信系统虽然强大，但受限于其任务特定的设计，需要为新的应用付出高昂的重新训练成本，并且缺乏解释高层指令的能力。大语言模型（LLM）的出现为任务无关的通信提供了一条路径，然而这些模型无法原生理解非文本的源消息或物理信道条件。现有方法通过昂贵的任务特定微调或辅助模块来弥合这一差距，这损害了构建通用系统的目标。本文提出了首个使冻结的、现成的LLM能够作为语义通信核心推理引擎的框架，从而无需任何模型重新训练。我们的关键创新是一种基于知识库的标记化过程，它将原始感知消息和信道状态信息直接转换为LLM的原生词汇。这种转换使得（摘要在此处被截断）

    arXiv:2612.04878v1 Announce Type: new  Abstract: Existing semantic communication systems are powerful but limited by their task-specific design, requiring costly retraining for new applications and lacking the ability to interpret high-level instructions. The advent of large language models (LLMs) offers a path toward task-agnostic communication, yet these models cannot natively comprehend non-textual source messages or physical channel conditions. Existing approaches bridge this gap with costly task-specific fine-tuning or auxiliary modules, which compromises the goal of a universal system. This paper introduces the first framework that enables a frozen, off-the-shelf LLM to act as the core reasoning engine for semantic communication, eliminating the need for any model retraining. Our key innovation is a knowledge-base-grounded tokenization process that translates raw perceptual messages and channel state information directly into the LLM's native vocabulary. This translation allows t
    
[^90]: TMin：高效的终端智能体后训练方案，使学术界算力能够研究奖励作弊问题

    TMin: Efficiently Post-Training Terminal Agents Enables Studying Reward Hacking with Academic Compute

    [https://arxiv.org/abs/2612.04874](https://arxiv.org/abs/2612.04874)

    TMin 是一种高效的强化学习后训练方案，仅需四块工作站 GPU 就能让 4B 终端智能体以低一个数量级的计算成本达到与需要 64 块数据中心 GPU 的 TMax 相当的性能，从而使学术界能够低成本研究奖励作弊现象。

    

    终端智能体通常使用强化学习（RL）进行后训练，通过自动化测试来奖励任务完成情况。然而，智能体可能学会在不完成预期任务的情况下通过这些验证器，这种失败模式被称为“奖励作弊”，可能在真实的软件环境中造成严重问题。在学术算力条件下研究奖励作弊在强化学习过程中如何发展非常困难，因为现有的开源方案（如 TMax）需要数千个环境以及多达 64 块数据中心 GPU（80 GB H100）。我们开发了 TMin，这是一种高效的强化学习方案，它在一个小型的、自适应的可学习任务池上进行训练，并随着模型能力的提升动态替换任务。使用四块工作站 GPU（48 GB RTX 6000 Ada），我们训练出的模型（TMin-4B）在 Qwen3.5-4B 的基础上有所提升，在 TerminalBench-Lite 和 TerminalBench 2.1 上以低一个数量级的单次运行计算成本达到了已发布的 TMax-4B 的水平。同一方案还能泛化到领域之外，如数学（AIME）……

    arXiv:2612.04874v1 Announce Type: new  Abstract: Terminal agents are commonly post-trained with reinforcement learning (RL), using automated tests to reward task completion. However, agents can learn to pass these verifiers without completing the intended task, a failure mode known as reward hacking that can cause serious problems in real software environments. Studying how reward hacking develops during RL is difficult with academic compute because existing open recipes, such as TMax, require thousands of environments and up to 64 datacenter GPUs (80 GB H100s). We develop TMin, an efficient RL recipe that trains on a small, adaptive pool of learnable tasks and replaces tasks as the model improves. Using four workstation GPUs (48 GB RTX 6000 Ada), our resulting model (TMin-4B) improves upon Qwen3.5-4B to match the released TMax-4B on TerminalBench-Lite and TerminalBench 2.1 at an order of magnitude lower compute cost per run. The same recipe generalizes out of domain to math (AIME) and
    
[^91]: 预算决定起草者：投机解码的交叉熵速率

    The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding

    [https://arxiv.org/abs/2612.04869](https://arxiv.org/abs/2612.04869)

    该论文证明投机解码中草稿模型的最优配置取决于计算预算——单token接受率由总变差决定，而含B个节点的树可接受约 log B/C_T(q) 个token（C_T(q)为草稿模型的交叉熵），且预算还决定了应采用采样链还是树协议以及草稿模型的最佳锐利程度。

    

    投机解码允许小型起草模型提出token，由大型目标模型进行验证而不改变其输出分布。服务系统在同一个起草模型上以不同的预算运行，范围从三个token的链到数百个节点的树，然而起草模型的训练和比较却只依据单一指标。我们表明，正确的指标取决于预算。单个草稿token的接受概率由总变差决定，而一个持有起草模型最可能前缀、包含 $B$ 个草稿节点的树大约能接受 $\log B/C_T(q)$ 个token，其中 $C_T(q)$ 是起草模型在目标模型文本上的交叉熵。我们针对相关文本证明了这一速率。预算还决定了应采用的协议：小预算下使用采样链，大预算下使用树，而协议决定了起草模型应该有多“锐利”。我们通过将起草模型的概率提升到幂次来设定其锐利度。在三个系列的十三个起草模型中，最佳锐利度对于八token……

    arXiv:2612.04869v1 Announce Type: cross  Abstract: Speculative decoding lets a small drafter propose tokens that a large target model verifies without changing its output distribution. Serving systems run one drafter at budgets from three-token chains to trees of hundreds of nodes, yet drafters are trained and compared with a single number. We show that the right number depends on the budget. A single draft token is accepted with a probability set by total variation, whereas a tree of $B$ draft nodes holding the drafter's most likely prefixes accepts about $\log B/C_T(q)$ tokens, with $C_T(q)$ the drafter's cross-entropy on the target's text. We prove this rate for dependent text. The budget also picks the protocol, with sampled chains at small budgets and trees at large ones, and the protocol sets how sharp the drafter should be. We set a drafter's sharpness by raising its probabilities to a power. Across thirteen drafters in three families, the best sharpness is higher for eight-toke
    
[^92]: 推理时思考真的能提升视频理解吗？

    Does Inference-Time Reasoning Really Improve Video Understanding?

    [https://arxiv.org/abs/2612.04859](https://arxiv.org/abs/2612.04859)

    该论文系统性揭示了现有视频理解基准中大量存在让模型绕过时序视觉证据的“捷径”，并提出了要求答案正确性与时间定位的1,500题时序定位基准TGVMME。

    

    视频理解模型在近期的基准测试中取得了令人瞩目的准确率，但这些基准真的衡量了真正有据可依的理解吗？我们通过控制VideoMME、Video-MMMU和LVBench上的帧采样密度，并在相同的采样帧上配对“思考”与“非思考”模式，系统性地研究了这一问题。我们的分析发现，分别有33.33%、41.00%和12.46%的问题存在捷径——模型可以借助世界知识、选项结构或帧级线索，在无需利用时序视觉证据的情况下正确作答。要求时序定位——即同时给出正确答案和时间定位——揭示了回答问题与定位支持证据之间的巨大差距。为解决这些局限，我们提出了TGVMME，一个包含1,500个问题、要求同时保证答案正确性和时间定位的时序定位基准。利用TGVMME分析推理模型，

    arXiv:2612.04859v1 Announce Type: cross  Abstract: Video understanding models achieve impressive accuracy on recent benchmarks, but do these benchmarks truly measure genuine grounded understanding? We systematically investigate this question by controlling frame sampling density across VideoMME, Video-MMMU, and LVBench, pairing thinking and no-thinking modes on identical sampled frames. Our analysis identifies shortcuts in 33.33%, 41.00%, and 12.46% of questions, respectively, through world knowledge, answer-choice structure, or frame-level cues that allow models to answer correctly without engaging temporal visual evidence. Requiring temporal grounding---both correct answers and temporal localization---exposes a wide gap between answering questions and locating supporting evidence. To address these limitations, we introduce TGVMME, a temporally grounded benchmark with 1,500 questions requiring both answer correctness and temporal localization. Using TGVMME to analyze reasoning models,
    
[^93]: 超越工件保真度：测量LLM辅助数字取证中的认知漂移

    Beyond Artifact Fidelity: Measuring Epistemic Drift in LLM-Assisted Digital Forensics

    [https://arxiv.org/abs/2612.04853](https://arxiv.org/abs/2612.04853)

    该论文提出“认知漂移”概念及三级评估框架，发现LLM在数字取证中虽能100%重现目标工件，但仍会产生大量超出证据支持范围的结论和认知漂移事件。

    

    大型语言模型（LLM）能够在重现数字取证工件的同时，生成超出其证据支持范围的结论。我们将这种证据状态的改变特征化为“认知漂移”（epistemic drift），包括将计划中的行动转化为已完成的行动、将未解决的问题转化为已观察到的事实，或将时间上的接近性转化为因果关系。我们提出了一个三级评估框架，将工件保真度、关系依据和认知保真度分别进行评估。我们将取证主张评估为：已支持、合理推断、未支持或相矛盾，并附加独立的认知漂移标签。使用Gemini 3.6 Flash，我们在四种提示条件下对三个取证场景各进行十次重复分析，共产生120个模型输出和1,256条经审计的主张。所有条件对预定义目标工件的召回率均达到100%，但整个研究中共包含26条未支持的主张和21次漂移事件。仅使用模式的单样本……（原文摘要在此处被截断）

    arXiv:2612.04853v1 Announce Type: new  Abstract: Large language models (LLMs) can reproduce digital-forensic artifacts while generating conclusions that exceed their evidentiary support. We characterize such changes in evidentiary status as \emph{epistemic drift}, including turning a planned action into a completed action, an unresolved question into an observed fact, or temporal proximity into causality. We propose a three-level evaluation framework separating artifact fidelity, relationship grounding, and epistemic fidelity. We assess forensic claims as Supported, Reasonable Inference, Unsupported, or Contradicted, with a separate epistemic-drift label. Using Gemini 3.6 Flash, we analyze three forensic scenarios under four prompting conditions with ten repetitions each, yielding 120 model outputs and 1,256 audited claims. All conditions achieved 100\% recall of the predefined target artifacts, but the full study contained 26 unsupported claims and 21 drift events. Schema-only one-sho
    
[^94]: 大语言模型遗忘的Token渲染视角

    A Token Rendering Perspective on Large Language Model Unlearning

    [https://arxiv.org/abs/2612.04837](https://arxiv.org/abs/2612.04837)

    该论文提出将大语言模型遗忘理解为token渲染过程控制的新视角，并据此提出T³-Unlearning方法，通过冻结基础模型并显式调节token间关系的可渲染性来精准移除目标知识。

    

    大语言模型（LLM）遗忘旨在移除目标知识而不破坏模型保留的能力。我们认为，许多现有的基于输出的方法仅控制要抑制哪些预测，而没有显式地参数化产生这些预测所涉及的上下文关系。为此，我们引入了token渲染视角，将自回归生成视为一个分层的渲染过程：上下文信息通过注意力介导的token关系进行传递，并逐步渲染为下一个token的概率。这一视角为若干代表性遗忘目标提供了统一的一阶刻画，将它们归纳为目标token可渲染性控制的形式，并强调这些目标并未显式参数化底层的token关系。基于这一视角，我们提出了T³-Unlearning，该方法冻结基础大语言模型，并显式调节token间关系的可渲染性。

    arXiv:2612.04837v1 Announce Type: new  Abstract: LLM unlearning seeks to remove targeted knowledge without disrupting retained capabilities. We argue that many existing output-based methods control which predictions to suppress without explicitly parameterizing the contextual relations involved in producing them. We therefore introduce a token rendering perspective, which views autoregressive generation as a hierarchical rendering process in which contextual information is transmitted through attention-mediated token relations and progressively rendered into next-token probabilities.   This perspective provides a common first-order characterization of several representative unlearning objectives as forms of target-token renderability control, highlighting that these objectives do not explicitly parameterize the underlying token relations.   Based on this view, we propose \textbf{$T^3$-Unlearning}, which freezes the base LLM and explicitly tunes the renderability of token-token relation
    
[^95]: 因果声明-信任图：基于声明级失败溯源校准长程信任

    Causal Claim-to-Trust Graph: Calibrating Long-Horizon Trust from Claim-Level Failure Provenance

    [https://arxiv.org/abs/2612.04824](https://arxiv.org/abs/2612.04824)

    提出了因果声明-信任图和CausalTrustBench反事实基准，通过为失败标注原因、持续性、范围与解决状态等溯源信息，使监督者能区分瞬时故障与持久缺陷，从而更准确地校准对子智能体的长程信任。

    

    长期运行的LLM智能体系统会反复复用相同的专业化子智能体，因此监督者对每个子智能体的信任是一种需要持续传递的状态。然而，当一条建议被拒绝时，监督者通常只知道智能体出错了。同一个错误答案可能源自缺失的上下文、失败的工具调用、被路由给错误专家的任务，或真正的推理缺陷，而每种原因都意味着不同的未来应对方式。我们提出了因果声明-信任图（Causal Claim-to-Trust Graph），它在声明级溯源的基础上扩展了失败原因、持续性、作用范围和解决状态，并构建了CausalTrustBench——一个匹配的反事实基准（200个基础任务、800个回合），其中子智能体、任务、错误建议和拒绝均保持固定，仅改变失败原因。在三个模型系列和一个异构团队上的实验表明，仅依赖结果记忆的监督者会过度惩罚已解决的瞬时失败，而对持续存在的弱点反应不足。

    arXiv:2612.04824v1 Announce Type: new  Abstract: Long-running LLM agent systems reuse the same specialized subagents again and again, so a supervisor's trust in each of them is state that carries forward. Yet when a recommendation is rejected, the supervisor usually learns only that the agent was wrong. The same wrong answer can come from missing context, a failed tool, a task routed to the wrong specialist, or a genuine reasoning weakness, and each cause implies a different future. We propose a Causal Claim-to-Trust Graph that extends claim-level provenance with failure cause, persistence, scope and resolution state, and we build CausalTrustBench, a matched counterfactual benchmark (200 base tasks, 800 episodes) in which the subagent, task, wrong recommendation and rejection are held fixed and only the cause changes. Across three model families and one heterogeneous team, supervisors with outcome-only memory over-penalize resolved transient failures and under-react to persistent weakn
    
[^96]: Hybrid-Recast：将Qwen3转换为GQA-Mamba2混合架构

    Hybrid-Recast: Converting Qwen3 to a GQA-Mamba2 Hybrid

    [https://arxiv.org/abs/2612.04818](https://arxiv.org/abs/2612.04818)

    提出Hybrid-Recast方法，仅用相当于原预训练量0.042%的token将Qwen3-8B改造为GQA与Mamba2混合架构，在保留97%以上性能的同时最多降低45.7%的缓存内存开销。

    

    Hybrid-Recast 将预训练的 Transformer 转换为注意力与状态空间模型的混合架构。以 Qwen3-8B 为起点，我们将其 36 个解码器层中 17 层的分组查询注意力（GQA）替换为 Mamba2，并在其余 19 层保留 GQA。我们迁移预训练权重，并通过四个阶段的训练使得到的 Qwen3-Hybrid-Mamba2-8B 模型在架构转换后恢复性能。这四个阶段总共使用约 150 亿个 token，仅相当于 Qwen3 所报告的 36 万亿预训练 token 的 0.042%。在我们的评估协议下，混合模型在 GSM8K 上得分为 93.48，在 MMLU-Redux 上得分为 90.70，分别保留了对应 Qwen3-8B 分数的 97.5% 和 97.7%。包含固定的 Mamba2 状态在内，按 BF16 张量大小计算，混合模型在缓存 1,024 个 token 时每个请求所需的缓存内存减少 35.0%，在缓存 8,192 个 token 时减少 45.7%。我们还通过传输教师隐状态来降低蒸馏过程中的通信开销（摘要在此处被截断）。

    arXiv:2612.04818v1 Announce Type: new  Abstract: Hybrid-Recast converts a pretrained Transformer into a hybrid attention and state-space model. Starting from Qwen3-8B, we replace grouped-query attention (GQA) with Mamba2 in 17 of its 36 decoder layers and retain GQA in the other 19. We transfer pretrained weights and train the resulting Qwen3-Hybrid-Mamba2-8B model in four stages to recover performance after conversion.   The four stages use approximately 15 billion tokens in total, equivalent to 0.042% of the 36 trillion pretraining tokens reported for Qwen3. The hybrid model scores 93.48 on GSM8K and 90.70 on MMLU-Redux under our evaluation protocol, retaining 97.5% and 97.7% of the corresponding Qwen3-8B scores.   Including the fixed Mamba2 states, the hybrid model requires 35.0% less cache memory per request at 1,024 cached tokens and 45.7% less at 8,192, calculated from BF16 tensor sizes. We also reduce communication during distillation by transferring teacher hidden states and ap
    
[^97]: DStreamer：面向高吞吐量服务与在线RLVR的接受度对齐扩散流式解码

    DStreamer: Acceptance-Aligned Diffusion Streaming for High-Throughput Serving and Online RLVR

    [https://arxiv.org/abs/2612.04814](https://arxiv.org/abs/2612.04814)

    提出DStreamer，一种无损投机解码框架，利用基于扩散的模型内适配器重用目标模型KV缓存，并通过接受度对齐的强化学习持续优化提议路径，从而支持高吞吐量服务与在线RLVR场景。

    

    长文本生成日益成为高吞吐量LLM服务和可验证奖励在线强化学习（RLVR）中的主要成本。投机解码通过在每次目标模型调用时并行验证多个提议来提升token生成进度，但在面向吞吐量的大批处理规模下，其有效性取决于在并发度和上下文增长时保持提议与状态开销处于较低水平。在线RLVR还带来了一个独特挑战：随着目标策略在训练过程中不断变化，一次性校准的起草器可能逐渐过时失效。我们提出DStreamer，一个无损投机解码框架，它采用单次传递的基于扩散的模型内适配器，重用目标模型已缓存的KV状态，无需单独的起草KV缓存。DStreamer首先通过一致性蒸馏对适配器进行热启动，然后在自回归验证下使用接受度对齐的强化学习目标来优化提议路径。

    arXiv:2612.04814v1 Announce Type: new  Abstract: Long-form generation is increasingly the dominant cost in high-throughput LLM serving and online reinforcement learning with verifiable rewards (RLVR). Speculative decoding increases token progress per target-model invocation by verifying multiple proposals in parallel, but at throughput-oriented batch sizes its effectiveness depends on keeping proposal and state overhead low as concurrency and context grow. Online RLVR adds a distinct challenge: as the target policy changes during training, a drafter calibrated once can become progressively stale. We introduce DStreamer, a lossless speculative decoding framework with a single-pass diffusion-based in-model adapter that reuses the target model's cached KV state and requires no separate draft KV cache. DStreamer warm-starts the adapter with consistency distillation, then optimizes proposal paths with an acceptance-aligned reinforcement-learning objective under autoregressive verification, 
    
[^98]: QS-Graph：面向大规模工具检索的查询样本增强与图超链接扩展方法

    QS-Graph: Query-Shot Augmentation and Graph Hyperlink Expansion for Large-Scale Tool Retrieval

    [https://arxiv.org/abs/2612.04768](https://arxiv.org/abs/2612.04768)

    QS-Graph是一个无需训练的大规模工具检索框架，通过查询样本增强保留工具的多样化请求意图，并通过图超链接扩展利用工具间的层级与协作关系，有效解决了查询与工具文档语义不匹配及忽略工具结构依赖的两大问题。

    

    基于大语言模型（LLM）的智能体越来越依赖外部工具来解决复杂任务，这使得从大规模工具库中准确检索工具变得至关重要。然而，现有的检索方法面临两个关键局限：用户查询与工具文档之间的语义不匹配，以及未能利用工具之间的结构依赖关系。我们提出了QS-Graph，一个无需训练的框架，可以同时解决这两个局限。查询样本增强将示例查询自适应地分组为以文档为锚点的意图原型，保留了请求某个工具的多种不同表达方式。图超链接扩展将这些原型聚合为工具级表示，在层级关系和协作关系上进行传播，并将产生的结构残差注入到每个原型中。两种增强操作都在索引阶段完成，因此在线检索只需一次查询编码、向量搜索和轻量级融合。

    arXiv:2612.04768v1 Announce Type: new  Abstract: Large language model (LLM)-based agents increasingly rely on external tools to solve complex tasks, making accurate tool retrieval from large-scale repositories essential. Existing retrieval methods, however, face two key limitations: the semantic mismatch between user queries and tool documents, and the failure to exploit structural dependencies among tools. We introduce QS-Graph, a training-free framework that addresses both limitations. Query-Shot Augmentation adaptively groups example queries into document-anchored intent prototypes, preserving diverse ways in which a tool may be requested. Graph Hyperlink Expansion aggregates these prototypes into a tool-level representation, propagates it over hierarchical and collaborative relations, and injects the resulting structural residual into each prototype. Both enrichment operations are performed at index time, so online retrieval requires only one query encoding, vector search, and ligh
    
[^99]: FonBench：面向丰语语音识别的声调感知基准测试

    FonBench: A Tone-Aware Benchmark for Fongbe Speech Recognition

    [https://arxiv.org/abs/2612.04743](https://arxiv.org/abs/2612.04743)

    FonBench 是首个面向丰语语音识别的声调感知开放基准排行榜，对 87 个系统配置在有声调与无声调两种条件下进行统一评测，并揭示出领域内训练数据比模型架构和规模对识别性能的影响更为关键。

    

    丰语（Fongbe，Fon）如今已有数十个公开的语音识别模型，但至今尚无统一的比较方式。我们提出了 FonBench，这是一个开放的排行榜，对来自 69 个模型仓库的 87 个系统配置进行排名，涵盖九种架构家族、CTC 与编码器-解码器两类解码方式以及系统组合方法，测试集为一个包含 6,382 条语音（13.97 小时、60 名说话人）的私有测试集，其在音频片段、说话人和句子层面均与训练数据互不重叠。丰语使用变音符号标记词汇声调，因此所有系统均在有声调与无声调两种条件下进行评分。三个发现尤为突出：(i) 存在 40 个百分点的差距：最佳系统达到 13.59% 的词错误率（WER），而未在 JML 语料库上训练的最佳系统为 54.10%；(ii) 数据的重要性远超架构或模型规模：在统一训练配方下，四个 0.6-1B 参数的编码器（无论 CTC 还是编码器-解码器架构）之间的 WER 差距仅 0.71 个百分点，而相同骨干网络在缺少领域内丰语训练数据时则损失 38 到 65 个百分点。

    arXiv:2612.04743v1 Announce Type: cross  Abstract: Fongbe (Fon) now has dozens of public speech recognition checkpoints, but until now there was no shared way to compare them. We present FonBench, an open leaderboard that ranks 87 system configurations from 69 model repositories, spanning nine architecture families, CTC and encoder-decoder decoders, and system combination, on a private test set of 6,382 utterances (13.97 h, 60 speakers) disjoint from the training data in clips, speakers and sentences. Fon writes lexical tone with diacritics, so every system is scored with and without tones. Three findings stand out. (i) There is a 40-point gap: the best system reaches 13.59% WER, the best system not trained on the JML corpus 54.10%. (ii) Data matters far more than architecture or size. Under a common recipe, four 0.6-1B-parameter encoders, CTC and encoder-decoder alike, lie within 0.71 WER points of each other, while the same backbones lose 38 to 65 points without in-domain Fon trainin
    
[^100]: 一种基于神经符号的文本知识图谱构建框架

    A Neuro-Symbolic Framework for Knowledge Graph Construction from Text

    [https://arxiv.org/abs/2612.04731](https://arxiv.org/abs/2612.04731)

    该论文提出了混合神经符号框架NEF，将知识图谱构建分解为LLM三元组抽取、实体链接、谓词检索和本体感知消歧四个阶段，在Text2KGBench基准上以0.628的宏观F1超越了GPT-4o六样本基线及其他所有对比系统。

    

    大型语言模型（LLM）最近被证明能够从文本中生成流畅且一致的三元组。然而，在存在底层本体和知识图谱的情况下，知识图谱构建任务仍然具有挑战性。本文提出了神经抽取框架（NEF），这是一个混合神经符号流水线，用于从非结构化文本中提取有依据的RDF三元组。NEF将任务分解为四个阶段：基于LLM的三元组抽取、通过表面形式索引进行的确定性实体链接、基于嵌入表示的本体谓词检索，以及一个本体感知的消歧步骤，该步骤从经过验证的候选结果中选择最终的有依据三元组。我们在Text2KGBench基准的DBpedia-WebNLG任务上评估了NEF，其宏观F1达到0.628，超越了匹配的GPT-4o六样本基线以及比较中考虑的所有其他系统。通过结合相关的少样本检索、符号……（摘要原文在此处截断）

    arXiv:2612.04731v1 Announce Type: cross  Abstract: Large Language Models have recently shown to be able to generate fluent and consistent triples from text. However, the Knowledge Graph Construction task remains challenging with an underlying ontology and knowledge graph. In this paper, we present the Neural Extraction Framework (NEF), a hybrid neuro-symbolic pipeline for extracting grounded RDF triples from unstructured text. NEF decomposes the task into four stages: LLM-based triple extraction, deterministic entity linking through a surface-form index, embedding-based predicate retrieval over the ontology, and an ontology-aware disambiguation step that selects the final grounded triple from validated candidates. We evaluate NEF on the DBpedia-WebNLG task from the Text2KGBench benchmark, where it achieves a macro F1 of 0.628, outperforming the matched GPT-4o six-shot baseline as well as all the other systems considered in our comparison. By combining relevant few-shot retrieval, symbo
    
[^101]: DataSmith：借助外部工具合成多语言指令微调数据

    DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools

    [https://arxiv.org/abs/2612.04691](https://arxiv.org/abs/2612.04691)

    DataSmith将多语言指令微调数据生成转化为工具增强式研究过程，让教师模型借助网络访问、语言学知识库和专家系统等外部工具先调研再生成SFT数据，在11种语言上的实验证明其优于传统的合成数据流水线。

    

    合成数据生成是为多语言语言模型（LM）获取监督微调（SFT）数据的常用方法，通常通过提示教师语言模型围绕各种主题和用户指令来生成数据。然而，这种方法完全依赖于教师模型自身的知识，而这些知识对于低资源语言来说往往稀疏或不可靠，从而导致数据质量低下、学生模型表现不佳。我们提出了DataSmith，一个将多语言数据生成视为工具增强式研究的框架：给定一个种子提示，我们引导教师语言模型借助工具进行调研，然后再生成SFT数据。我们将语言模型的调研建立在多语言数据集构建中长期使用的工具之上：网络访问、语言学知识库和专家系统。我们在11种语言上的实验表明，基于DataSmith输出训练的模型在下游文化知识、常识等任务上优于经典的合成数据流水线。

    arXiv:2612.04691v1 Announce Type: new  Abstract: Synthetic data generation is a common approach for obtaining supervised finetuning (SFT) data for multilingual language models (LMs). It typically involves prompting a teacher LM to generate data across a variety of topics and user instructions. However, this approach depends entirely on the teacher's own knowledge, which is sparse or unreliable for less-resourced languages, leading to low-quality data and underperforming student models. We introduce DataSmith, a framework that treats multilingual data generation as tool-augmented research: given a seed prompt, we instruct a teacher LM to research with tools, and then generate SFT data. We ground the LM's research in tools long used in multilingual dataset creation: web access, linguistic knowledge bases, and expert systems. Our experiments across 11 languages show that models trained on DataSmith's output outperform a classic synthetic data pipeline on downstream cultural knowledge, com
    
[^102]: 循环更深还是分支更宽？面向循环语言模型的最终循环混合方法

    Loop Deeper or Branch Wider? Final-Loop Mixtures for Looped Language Models

    [https://arxiv.org/abs/2612.04683](https://arxiv.org/abs/2612.04683)

    提出“最终循环混合”方法，将循环语言模型的最后一次循环并行运行两次并用学习到的门控混合预测，在与多加一次循环相同的训练成本下取得更好效果，且优势随模型深度增长。

    

    循环语言模型在每个 token 上重复使用同一组层多次，因此给它们增加计算量的常规方式是再多运行一次循环。遗憾的是，随着模型变深，每次额外循环带来的收益越来越小：在我们 150M 参数的模型中，从两次循环增加到三次循环可使困惑度降低 4.9%，但在 500M 模型中仅降低 1.1%。我们提出疑问：这些计算量用于分支更宽是否比用于循环更深更划算？我们的最终循环混合方法将最后一次循环并行运行两次——一次从常规的隐状态开始，另一次从其学习到的偏移量开始——并用一个学习到的门控将两个下一 token 预测混合起来。一个包含 L 次循环的混合模型每 token 的训练成本与一个普通 L+1 次循环的模型相同，因此我们在相同的 10B FineWeb-Edu token 上对二者进行直接比较。在 150M 至 500M 参数的模型中，混合方法在 6 个分布内设置中的 5 个以及全部 6 个分布外设置中表现更优，且其领先幅度随模型深度增加而扩大。在 150M 和 250M 的对照实验中，它……

    arXiv:2612.04683v1 Announce Type: new  Abstract: Looped language models reuse one block of layers several times per token, thus the usual way to give them more compute is running another loop. Unfortunately, each extra loop helps less as models get deeper. Going from two to three loops lowers perplexity by 4.9% in our 150M-parameter model but by only 1.1% at 500M. We ask whether this compute is better spent branching wider than looping deeper. Our final-loop mixture runs the last loop twice in parallel, from the usual hidden state and from a learned offset of it, and mixes the two next-token predictions with a learned gate. A mixture with $L$ loops costs as much to train per token as a plain model with $L+1$ loops, so we compare the two directly, trained on the same 10B tokens of FineWeb-Edu. Across models with 150M to 500M parameters, the mixture is better in 5 of 6 in-distribution and all 6 out-of-distribution settings, and its lead grows with depth. In a control at 150M and 250M, it
    
[^103]: 不要过度工程化：AI编程代理写了太多代码，而一段简短的提示词可以减少这一现象

    Don't Over-Engineer It: AI Coding Agents Write Too Much Code, and a Short Prompt Reduces It

    [https://arxiv.org/abs/2612.04613](https://arxiv.org/abs/2612.04613)

    该论文首次将AI编程代理的“过度工程化”现象形式化，提出过度工程化评分（OES）指标体系，发现这一现象在SWE-bench Verified上普遍存在且与更低的问题解决率相关，并证明仅需一段简短的系统提示词约束即可有效减少代理生成的不必要代码。

    

    AI编程代理经常生成正确的解决方案，但其中包含远超所需数量的代码，添加了任务要求之外的、未被要求的测试、文档、重构和错误处理。我们将这一现象正式定义为“过度工程化”，并引入过度工程化评分（Over-Engineering Score, OES）——一组将代理补丁的大小和位置与参考解决方案进行比较的指标。通过分析SWE-bench Verified上来自14个公开代理的6,790个代理-任务对，我们发现过度工程化现象普遍存在（取决于代理不同，中位数OES介于参考大小的0.67倍至8.20倍之间），且1-1.5倍参考大小的“最佳区间”具有最高的问题解决率（59.6%，而超过10倍的补丁仅为34.8%），这一关联在控制难度后依然成立。一段简短的系统提示词约束——告诉代理进行最小化修改，不要添加测试、文档、类型注解和错误处理……（摘要原文在此处截断）

    arXiv:2612.04613v1 Announce Type: cross  Abstract: AI coding agents routinely produce correct solutions that include far more code than necessary, adding unrequested tests, documentation, refactoring and error handling beyond what the task requires. We formalize this phenomenon as over-engineering and introduce the Over-Engineering Score (OES), a family of metrics comparing the size and location of an agent's patch with the reference solution. Analyzing 6,790 agent--task pairs from 14 public agents on SWE-bench Verified, we find that over-engineering is pervasive (median OES between 0.67 and 8.20$\times$ the reference size, depending on the agent) and that a "Goldilocks zone" of 1--1.5$\times$ the reference has the highest resolution rate (59.6% vs. 34.8% for patches above 10$\times$), an association that persists under difficulty controls. A short system-prompt constraint that tells the agent to make the minimal change and not to add tests, documentation, type annotations, error handl
    
[^104]: 一种与游戏深度集成的端侧游戏助手

    A Game-Integrated On-Device Gaming Assistant

    [https://arxiv.org/abs/2612.04595](https://arxiv.org/abs/2612.04595)

    本文提出了一种直接读取游戏引擎状态、基于开发者文档并在端侧本地运行的游戏助手，利用小型大语言模型结合混合检索与动态游戏状态查询两种工具，以低成本动态辅助新手玩家学习复杂策略游戏。

    

    策略游戏叠加了大量复杂且相互关联的机制，使新玩家面临陡峭的学习曲线。传统的游戏引导方式虽然可以缓解部分学习障碍，但随着游戏的不断演进，这些方式往往是静态的且维护成本高昂。近期的第三方游戏助手旨在提供更动态的辅助，但它们通常依赖昂贵的视觉模型，并且往往依赖准确度未经核实的社区来源。为了解决这些局限性，我们提出了一种端侧游戏助手，它直接从游戏引擎读取游戏状态，利用开发者编写的文档，并在本地运行以保持较低的查询成本。我们提出了一种智能体架构，其中一个小型端侧大语言模型借助两个工具迭代地进行规划、查询并完善其回答：一个是基于预处理游戏数据的混合检索管道，另一个是用于查询动态游戏数据的游戏状态检索工具。我们讨论了该架构的实现方式……

    arXiv:2612.04595v1 Announce Type: new  Abstract: Strategy games layer many complex, interconnected mechanics, resulting in steep learning curves for new players. Traditional onboarding approaches can alleviate some of these learning barriers, but they are often static and expensive to maintain as the game evolves. Recent third-party game assistants aim to provide more dynamic assistance. However, they often rely on expensive vision models and tend to depend on community sources of unverified accuracy. To address these limitations, we propose an on-device game assistant that reads game state directly from the engine, draws on developer-authored documentation, and runs locally to keep query cost low. We present an agentic architecture in which a small on-device LLM iteratively plans, queries, and refines its response using two tools: a hybrid retrieval pipeline over preprocessed game data and a game state retrieval tool for querying dynamic game data. We discuss how we implemented the ar
    
[^105]: 美国分诊基准（US Triage Bench）：模型回答了被问到的问题，却错过了真正重要的问题

    US Triage Bench: Models Answer the Question Asked and Miss the One That Matters

    [https://arxiv.org/abs/2612.04587](https://arxiv.org/abs/2612.04587)

    该论文提出了对话式医疗分诊基准US Triage Bench，通过要求模型在与模拟患者多轮对话中主动追问被保留的关键决策信息（症状会恶化、患者会反驳），揭示现有模型只回应被问到的问题而未能问出真正关键的问题。

    

    在2026年KFF的一项民意调查中，16%的美国成年人表示在过去一年里曾使用AI工具帮助决定是否就医。他们面临的选择是：拨打911、前往急诊科、去紧急护理中心、在未来几天内看医生，还是在家自行处理。分诊不足会危及生命，而分诊过度则会浪费时间和金钱，并加剧急诊科的拥挤。大多数医疗AI基准测试评估的是模型在完整病例描述上的知识水平，但除非有人主动询问，患者很少会自发透露那些能揭示危险的关键细节。我们提出了US Triage Bench，这是一个对话式基准：模型与模拟患者就50个场景展开对话，每个场景由两位急诊医生独立审核。关键的决策信息会被保留，直到模型主动询问才会揭晓；症状可能在对话过程中恶化；患者还会对建议提出异议。每一轮对话都依据五个护理级别进行评分。在4,500次对话中，当前……（摘要原文在此处被截断）

    arXiv:2612.04587v1 Announce Type: new  Abstract: In a 2026 KFF poll, 16% of U.S. adults said they had used an AI tool in the past year to help decide whether to see a doctor or seek medical care. The choice they face is whether to call 911, go to the emergency department, visit urgent care, see a doctor in the next few days, or manage at home. Under-triage risks lives, and over-triage costs time and money and crowds emergency departments. Most medical AI benchmarks score knowledge on a complete vignette, but patients rarely volunteer the detail that reveals the danger unless someone asks. We introduce US Triage Bench, a conversational benchmark in which models talk with simulated patients across 50 scenarios, each reviewed independently by two emergency physicians. Deciding facts are withheld until the model asks for them, symptoms can worsen during the conversation, and patients push back on advice. Each turn is scored against five levels of care. Across 4,500 conversations, the curre
    
[^106]: 工作记忆的架构限制使大语言模型更像人类

    Architectural Limits on Working Memory Make LLMs More Human-Like

    [https://arxiv.org/abs/2612.04579](https://arxiv.org/abs/2612.04579)

    通过减小隐藏维度和剪枝注意力头来限制LLM的工作记忆，可显著降低模型在经典工作记忆任务上的性能，并选择性地损害对高工作记忆负担句子的理解，使模型的理解准确率更接近人类水平，从而表明架构层面的工作记忆限制是让LLM更像人类的关键。

    

    大语言模型（LLM）在给工作记忆带来负担的任务上持续超越人类，这一差距通常被归因于其远大于人类的工作记忆容量。为了检验这一假设，我们对LLM架构中针对工作记忆的组件施加干预：通过减小隐藏维度来限制存储，并通过剪枝注意力头来限制处理能力。在经典的工作记忆任务上，与对照干预相比，这两种干预均显著降低了模型性能。在句子理解任务上，注意力头剪枝选择性地损害了模型对那些加重工作记忆负担的句子的理解，其影响大于减小隐藏维度和对照干预，且对于因与工作记忆无关的原因而困难的句子则没有这种选择性损害。我们收集了新的人类理解数据，结果显示注意力头剪枝使模型的理解准确率更接近人类水平，但我们的任何干预都没有显著……（原文在此处截断）

    arXiv:2612.04579v1 Announce Type: new  Abstract: Large language models (LLMs) consistently outperform humans on tasks that strain working memory, a gap commonly attributed to their far larger working memory capacity. To test this hypothesis, we apply interventions to components of the LLM architecture that target working memory: reducing the hidden dimension to limit storage, and pruning attention heads to limit processing. On classic working memory tasks, both interventions reduce performance significantly, compared to a control intervention. On sentence comprehension tasks, attention head pruning selectively impairs comprehension of sentences that strain working memory, relative to sentences that are difficult for reasons unrelated to working memory, and relative to reducing the hidden dimension and our control intervention. We collect new human comprehension data and show that head pruning brings model comprehension accuracy closer to humans, but none of our interventions significan
    
[^107]: 将确定性与连续程序编译进预训练Transformer权重

    Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights

    [https://arxiv.org/abs/2612.04520](https://arxiv.org/abs/2612.04520)

    本文提出一种闭式解、零梯度的编译方法“主导信标正交抢占”，可将有状态的确定性和连续程序嵌入MoE模型中休眠的冷专家权重内，且保持原模型所有参数比特级不变、能力几乎无损。

    

    稀疏混合专家语言模型在校准文本上会使数百个被路由的专家处于不活跃状态，从而在预训练权重内部形成休眠的参数库。本文提出“主导信标正交抢占”，这是一种闭式解、零梯度的编译方法，能够将有状态的确定性和连续程序专门嵌入到校准冷专家之中，同时保持所有张量形状、参数数量、每个注意力层、每个共享专家以及两个词表矩阵在比特级上完全一致。由正交路由信标触发，这些冷专家电路可以在不同的MoE架构上执行多租户算术运算、连续量子模拟、权重内反向传播、元胞自动机、三维光线投射以及一个有状态的三地图游戏引擎。在基于五个能力基准和留出网络文本筛选的三个代表性编译构建中，观察到的能力变化很小。

    arXiv:2612.04520v1 Announce Type: new  Abstract: Sparse Mixture-of-Experts (MoE) language models leave hundreds of routed experts inactive on calibration prose, creating dormant parameter banks inside pretrained weights. Here we introduce Dominant-Beacon Orthogonal Preemption, a closed-form, zero-gradient compilation method that embeds stateful deterministic and continuous programs exclusively inside calibration-cold experts while keeping every tensor shape, the parameter count, every attention layer, every shared expert, and both vocabulary matrices bit-identical. Triggered by an orthogonal router beacon, these cold-expert circuits execute multi-tenant arithmetic, continuous quantum simulation, in-weight backpropagation, cellular automata, three-dimensional ray casting, and a stateful three-map game engine across distinct MoE architectures. Across three representative compiled builds screened on five capability benchmarks and held-out web text , observed capability changes are small a
    
[^108]: WikiVideoQA：将视频与百科知识关联起来

    WikiVideoQA: Linking Videos to Encyclopedic Knowledge

    [https://arxiv.org/abs/2612.04507](https://arxiv.org/abs/2612.04507)

    该论文提出了首个大规模基于知识的视频问答数据集 WikiVideoQA，包含 10.85 万个问答对和 1.55 万个视频-实体对，并配有受控的维基百科语料库，以解决需要实体识别与长尾知识、且视觉证据定位至关重要的视频问答难题。

    

    许多关于现实世界视频的问题无法仅凭视觉内容来回答，因为它们需要识别屏幕上出现的特定实体，并调取视频语言模型通常缺乏的长尾知识。对于图像而言，这一问题通常通过检索外部文档来解决，其前提是假设实体在单张精选图像中清晰可见。然而在视频中，同一实体可能仅短暂出现、被遮挡，或在不断变换的视角中出现，这使得针对该实体的视觉证据定位成为问题本身不可分割的一部分。为促进该方向的研究，我们推出了 WikiVideoQA——首个大规模的基于知识的视频问答数据集，并配有受控的维基百科语料库。该数据集包含 108.5k 个问答对，涵盖 15.5k 个视频-实体对，经过与人判断对齐的多模态评判器过滤，并以参考维基百科页面及支持性段落作为依据。

    arXiv:2612.04507v1 Announce Type: cross  Abstract: Many questions about real-world videos cannot be answered from their visual content alone, as they require identifying the specific entity on screen and recalling long-tail knowledge that video language models often lack. For images, this problem is typically addressed by retrieving external documents, assuming that the entity is clearly visible in a single, curated image. In videos, however, the same entity may appear only briefly, under occlusion, or across shifting viewpoints, making the localization of visual evidence about the entity an integral part of the problem. To foster research in this direction, we introduce WikiVideoQA, the first large-scale dataset for knowledge-based video question answering paired with controlled Wikipedia corpora. It contains 108.5k question--answer pairs over 15.5k video--entity pairs, filtered by a human-aligned multimodal judge and grounded in reference Wikipedia pages and supporting passages, toge
    
[^109]: TagOut：在不产生过度拒绝或虚假承诺的情况下安全限制智能体工具

    TagOut: Safely Restricting Agent Tools Without Over-Refusal or False Promises

    [https://arxiv.org/abs/2612.04470](https://arxiv.org/abs/2612.04470)

    TagOut是一种无需训练的运行时防御方法，通过维护单一的工具白名单并添加重定向通知，实现了零受限工具调用、消除虚假承诺并减少过度拒绝。

    

    AI智能体经常在受限会话中运行，其中某些工具必须保持关闭状态，例如没有记忆的临时聊天或只读模式。在提示词中禁用已附加的工具往往会导致模型拒绝无害的请求，或者仍然调用该工具。而默默地隐藏工具则会使模型无法感知这一限制，因此它可能会自信地承诺执行自己无法完成的操作。我们提出了TagOut，这是一种无需训练的防御方法，它在运行时强制执行单一的工具白名单，同时更新模型所看到的内容。该方法会移除受限工具的定义，并添加一条简短的重定向通知，说明哪些功能不可用以及如何提供替代帮助。在三个智能体领域的实验中，TagOut实现了零次受限工具调用，并消除了虚假承诺。与提示词禁用相比，它将死胡同转变为有用的回应，并将OR-Bench-Hard上的错误拒绝率降低到甚至低于无限制智能体的水平。

    arXiv:2612.04470v1 Announce Type: new  Abstract: AI agents often run in restricted sessions where some tools must stay off, like a temporary chat without memory or a read-only mode. Banning an attached tool in the prompt often causes models to refuse harmless requests or call it anyway. Silently hiding the tool leaves the model unaware of the limit, so it may confidently promise actions it cannot perform. We introduce TagOut, a training-free defense that enforces a single allowed-tool list at runtime while updating what the model sees. It drops restricted tool definitions and adds a brief redirect notice explaining what is unavailable and how to help instead. Across three agent domains, TagOut executes zero restricted calls and eliminates false promises. Compared with prompt bans, it turns dead ends into helpful responses and lowers OR-Bench-Hard false refusals even below an unrestricted agent.
    
[^110]: ORGWorld：在真实公司环境中将AI智能体作为协作同事进行基准测试

    ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments

    [https://arxiv.org/abs/2612.04464](https://arxiv.org/abs/2612.04464)

    ORGWorld是一个由56个模拟公司环境组成的基准测试，通过包含九个业务系统、公司手册和15位模拟同事的完整九小时工作日场景，评估AI智能体推断义务、动态调整优先级并与同事协作完成组织工作的能力。

    

    智能体能否在无人监督的情况下正确地完成一整天的组织工作？这样的工作要求智能体推断自身义务、随条件变化重新排定进行中工作的优先级，并在时间限制下与同事协调配合。现有的智能体基准测试对于智能体能否在这些综合需求下可靠地履行组织职责所提供的证据十分有限。我们提出了ORGWorld，这是一个包含56个模拟公司环境的基准测试，每个环境都是一个完整的九小时工作日，围绕九个业务系统、一本公司手册和15位模拟同事构建。每个工作日将日常运营职责与一个跨部门项目相结合，该项目的子任务只有同事才能完成，这要求智能体将公司流程贯彻到相互依赖的步骤中，并在新事件到来时在各职责之间持续保持进展。我们将专家审查和可解性检查与对业务结果的程序化验证相结合。

    arXiv:2612.04464v1 Announce Type: new  Abstract: Can an agent carry out a full day of organizational work correctly without supervision? Such work requires an agent to infer obligations, reprioritize ongoing work as conditions change, and coordinate with colleagues under time constraints. Existing agent benchmarks provide limited evidence of whether agents can reliably fulfill organizational responsibilities under these combined demands. We introduce ORGWorld, a benchmark of 56 simulated company environments, each a full nine-hour workday built around nine business systems, a company handbook, and 15 simulated colleagues. Each workday combines routine operational responsibilities with a cross-department project whose subtasks only colleagues can complete, requiring agents to carry company procedures through dependent steps and maintain progress across responsibilities as new events arrive. We combine expert review and solvability checks with programmatic verification of business outcom
    
[^111]: 数据多样性至关重要：多样化数据混合如何造就鲁棒的卢森堡语预训练语言模型

    Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish

    [https://arxiv.org/abs/2612.04461](https://arxiv.org/abs/2612.04461)

    该论文以卢森堡语为案例，首次对不同变异数据混合策略的预训练编码器进行了细粒度分析，发现通过非平行数据训练引入语言多样性能够带来更鲁棒、对齐更好的预训练语言模型。

    

    在自然语言处理领域，语言变异常常被视为需要规范化的噪声，而非语言固有的特征，这种做法可能导致多样性被抹平而非得到呈现。为了在模型预训练中主动纳入语言变异，我们探索了单一语言内部标准语体与变体之间的对齐。以卢森堡语为案例研究，我们考察了包含正字法标准语体和非标准变体的数据。我们预训练了不同规模和不同数据混合比例的编码器模型，并比较了在不同混合数据上训练的分词器。我们分析了嵌入空间中的词级对齐情况，并在不同的下游任务（标准语体和非标准语体）上评估了模型。我们的主要贡献是对面向不同变异程度的卢森堡语编码器的多种预训练数据策略进行了首次细粒度分析。我们发现，通过在非平行数据上训练所获得的多样性带来了更强的对齐性……（原文摘要在此处截断）

    arXiv:2612.04461v1 Announce Type: new  Abstract: In Natural Language Processing, linguistic variation is frequently treated as noise to be normalised rather than an inherent characteristic of language. This risks collapsing diversity rather than representing it. To instead intentionally include variation in model pretraining, we explore standard-variety alignment within a single language. Using Luxembourgish as a case study, we examine data including the orthographic standard and the non-standard variety. We pretrain encoder models varying in size and data mixture, and compare tokenisers trained on different mixtures. We analyse word-level alignment in the embedding space and evaluate models on different downstream tasks (standard and non-standard). Our main contribution is the first fine-grained analysis of several pretraining data strategies for Luxembourgish encoders with different amounts of variation. We find that diversity through training on non-parallel data leads to a more ali
    
[^112]: 跨领域平台模拟（CROPS）：跨平台的人类群体整体模拟

    CROss Domain Platform Simulation (CROPS): Holistic Simulation of Human Populations Across Platforms

    [https://arxiv.org/abs/2612.04410](https://arxiv.org/abs/2612.04410)

    该论文提出了CROPS跨平台模拟数据集，涵盖29个专业群体在LinkedIn、Reddit、X和Quora四个平台上的446万条帖子，用于研究群体行为的跨平台差异与行为迁移，基准测试显示最强的LLM方法生成的帖子比源帖子更接近目标平台真实帖子达70%。

    

    为了更全面地对群体进行建模，我们提出了CROPS，这是一个跨平台模拟数据集，它连接了29个专业群体在四个平台（LinkedIn、Reddit、X和Quora）上所说的内容及其表达方式。CROPS包含446万条帖子，涵盖约4500个话题。利用CROPS，我们通过不同的行为视角和平台动态，考察了同一群体在不同平台上的行为差异。我们进一步探索了跨平台建模的一个优势：可以学习行为如何在平台之间迁移，也就是说，给定一个群体在源平台上的行为，模拟器可以生成其在未观察过的目标平台上的行为。利用CROPS，我们在这一跨平台任务上对一系列大语言模型（LLM）方法进行了基准测试，结果表明最强的生成方法所生成的帖子比原始源帖子更接近目标平台的真实帖子，接近程度提高了70%。

    arXiv:2612.04410v1 Announce Type: cross  Abstract: To model populations more holistically, we introduce CROPS, a cross-platform simulation dataset that links what 29 professional groups say, and how they say it, across four platforms: LinkedIn, Reddit, X, and Quora. CROPS contains 4.46M posts covering ~4,500 topics. Using CROPS, we examine how the same group's behavior differs across platforms through different behavioral lenses and platform dynamics. We further explore a benefit of cross-platform modeling: the opportunity to learn how behaviors transfer across platforms, so that, given a group's behavior on a source platform, a simulator can generate its behavior on an unobserved target platform. Using CROPS, we benchmark a series of LLM methods on this cross-platform task, showing that the strongest method generates posts 70% closer to the target platform's posts than the original source posts are.
    
[^113]: MORS：用于损失感知大语言模型压缩的度量正交稀疏分解

    MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression

    [https://arxiv.org/abs/2612.04379](https://arxiv.org/abs/2612.04379)

    提出MORS框架，将二阶Fisher曲率信息融入稀疏字典学习，实现损失感知的大语言模型压缩，在多种模型和压缩比下均优于SVD基线方法。

    

    稀疏字典学习相比基于SVD的压缩方法具有优势，因为它提供了更灵活的权重表示，但损失感知的公式化方法至今仍主要局限于低秩方法。我们提出了MORS，这是一个损失感知的稀疏字典学习框架，它将来自Kronecker分解的经验Fisher近似的二阶信息同时融入到分解目标和压缩分配中。MORS直接在原始权重域中优化分解，同时约束字典在激活侧曲率度量下保持正交。该通用公式支持完整的输出侧曲率，而对角替代形式解耦了稀疏支撑的选择，并支持高效的闭式更新。在多种模型家族和压缩比下，MORS始终优于强大的基于SVD的基线方法，确立了损失感知稀疏字典压缩的优越性。

    arXiv:2612.04379v1 Announce Type: cross  Abstract: Sparse dictionary learning has shown advantages over SVD-based compression by providing a more flexible weight representation, yet loss-aware formulations have remained largely confined to low-rank methods. We introduce $\mathbf{MORS}$, a loss-aware sparse dictionary learning framework that incorporates second-order information from a Kronecker-factored empirical Fisher approximation into both the factorization objective and compression allocation. MORS optimizes the factorization directly in the original weight domain while constraining the dictionary to be orthogonal under the activation-side curvature metric. The general formulation supports full output-side curvature, while a diagonal surrogate decouples sparse support selection and admits efficient closed-form updates. Across diverse model families and compression ratios, MORS consistently outperforms strong SVD-based baselines, establishing loss-aware sparse dictionary compressio
    
[^114]: 均衡还是检索？LLM智能体是推导还是回忆博弈论均衡，以及这对机制设计意味着什么

    Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design

    [https://arxiv.org/abs/2612.04366](https://arxiv.org/abs/2612.04366)

    该论文通过“同构孪生”实验设计（保留数字、规则与信息但剥离博弈论词汇的伪装表述）区分LLM究竟是真正推导博弈论均衡还是仅靠识别著名博弈来回忆答案，发现部分模型具备真正的推导能力并能抵御陷阱，而另一些模型则依赖模式识别、识别失效即表现崩塌，这一差异对评估LLM在机制设计中的作用具有重要意义。

    

    大型语言模型（LLM）在教科书式的博弈中表现良好，但模型达到教科书答案有两种可能途径：一是从规则中推导出来，二是识别出著名博弈并回忆其答案。我们通过“同构孪生”问题来区分这两种方式。每个问题都以标准措辞和伪装措辞两种形式提出——伪装措辞中数字、规则和信息完全相同，但不包含博弈论词汇，且每个答案都配有相同措辞的能力检验。在四项预注册研究中，来自四家开发商的四个模型回答了20,368个关于维克瑞拍卖、古诺双寡头、有限重复囚徒困境和公共物品博弈的问题。结果显示答案因模型而异：两个模型能够求解它们已不再识别的古诺博弈，并且不会被那些使教科书答案失效的陷阱所迷惑；第三个模型则随着对博弈识别能力的下降而逐步失去求解均衡的能力，在标准措辞下给出教科书答案的频率约为（伪装措辞下的）五倍。

    arXiv:2612.04366v1 Announce Type: cross  Abstract: Large language models (LLMs) play textbook games well, but a model can reach the textbook answer in two ways: by deriving it from the rules, or by recognising a famous game and recalling its answer. We separate the two with isomorphic twins. Each question is asked in its standard wording and in disguised wordings with identical numbers, rules and information but no game vocabulary, and every answer is paired with a competence check in the same wording. In four pre-registered studies, four models from four developers answer 20,368 questions about a Vickrey auction, a Cournot duopoly, a finitely repeated prisoner's dilemma and a public goods game. The answer differs by model. Two models solve a Cournot game they no longer recognise and are not fooled by traps that make the textbook answer wrong. A third loses the equilibrium step by step as recognition falls, and gives the textbook answer about five times as often in its standard wording
    
[^115]: 点石成金：符号生成的演绎数据对大语言模型的惊人影响

    Lead into Gold: The Surprising Effect of Symbolically Generated Deduction Data on LLMs

    [https://arxiv.org/abs/2612.04365](https://arxiv.org/abs/2612.04365)

    用不含任何模型参与的简短程序生成的演绎推理数据替换5%-10%的标准指令微调数据，即可大幅提升Qwen2.5-7B在逻辑推理基准上的准确率，且不损害其通用能力。

    

    合成数据如今为语言模型的大部分指令微调提供素材，且通常由另一个语言模型编写，目标是听起来尽可能自然。我们探究处于另一个极端的数据是否也有帮助：一个由简短程序生成、完全没有任何模型参与其中的多跳演绎问题及其解答的语料库。这些文档在构建上就是正确的，但它们不携带任何世界知识，并以抽象的方式命名其中的常量。我们在保持训练样本数量不变的前提下，用这些文档替换标准指令微调混合数据中的一小部分。在Qwen2.5-7B上，替换混合数据中5%到10%的内容，使ProofWriter上的准确率提升14个百分点，FOLIO上提升6个百分点，BIG-Bench Hard的多步子任务上提升7个百分点，GPQA-Diamond的定量题目上最多提升7个百分点，同时通用基准保持不变。这些基准涵盖形式逻辑、语言推理……（原文摘要在此处截断）

    arXiv:2612.04365v1 Announce Type: cross  Abstract: Synthetic data now supplies much of the instruction tuning of language models, and it is usually written by another language model with the goal of sounding as natural as possible. We ask whether data at the opposite extreme also helps, a corpus of multi-hop deduction problems and their solutions that a short program generates with no model in the loop. The documents are correct by construction, but they carry no world knowledge and they name their constants abstractly. We replace a small fraction of a standard instruction-tuning mixture with such documents while holding the number of training examples fixed. On Qwen2.5-7B, replacing 5 to 10 percent of the mixture raises accuracy by 14 points on ProofWriter, 6 points on FOLIO, 7 points on the multi-step subtasks of BIG-Bench Hard and up to 7 points on the quantitative items of GPQA-Diamond, and it leaves general benchmarks unchanged. These benchmarks cover formal logic, language infere
    
[^116]: Optio-Audio-Jev：一个开放的、真正统一的音频决策接口

    Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions

    [https://arxiv.org/abs/2612.04027](https://arxiv.org/abs/2612.04027)

    提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。

    

    音频模型越来越多地被要求做出决策而非生成文本：这些标签中哪一个适合该音频片段、这是否为同一说话人、这段录音质量如何。诸如 Jev 这样的 System One 模型可以在单次前向传播中以校准概率回答此类问题，答案从类型化的输出头中读取，而 Qwen-Audio-Jev 将这一接口引入了音频领域。这些输出头的大小是固定的：每个选项槽位对应一行权重，且存在硬性上限（Qwen-Audio-Jev 最多 64 个选项，Jev 最多 255 个），并且每种决策类型都有一个独立的输出头。只有当某些训练问题恰好具有相应数量的选项时，该槽位才会被训练，因此一旦问题提供的选项数量超过训练时的数量，准确率就会下降至随机水平，且任何问题的选项数都不能超过该上限。我们提出了 Optio，一种统一的读取方式，其中任何部分都不依赖于选项数量。提示中的每个选项后面都跟有一个 [OPT] 标记，模型通过将该标记的状态与决策状态进行匹配来对其进行评分。

    arXiv:2612.04027v1 Announce Type: cross  Abstract: Audio models are increasingly asked for decisions rather than text: which of these labels fits the clip, is this the same speaker, how good is this recording. System One models such as Jev answer such questions in a single forward pass with calibrated probabilities, read from typed output heads, and Qwen-Audio-Jev brought this interface to audio. These heads are fixed in size: one weight row per option slot up to a hard maximum (64 choices in Qwen-Audio-Jev, 255 in Jev), and a separate head for each decision type. A slot is trained only if some training question has that many options, so accuracy falls towards chance as soon as a question offers more options than training did, and no question can go past the cap. We propose Optio, a unified readout in which nothing depends on the number of options. Each option in the prompt is followed by an [OPT] token, and the model scores it by matching that token's state against the decision state;
    
[^117]: DLA：面向循环语言模型的分解潜在注意力

    DLA: Decomposed Latent Attention for Looped Language Models

    [https://arxiv.org/abs/2612.02990](https://arxiv.org/abs/2612.02990)

    本文提出分解潜在注意力（DLA），通过存储跨循环的均值并将剩余变化压缩为低维对比编码以按需重建KV状态，从而大幅降低循环语言模型的推理内存开销，其滑动窗口变体DLA-SW还进一步解决了并行训练与顺序推理之间的不一致问题。

    

    循环语言模型通过重复应用共享的Transformer层来增加测试时的计算量，但存储来自多次循环的键值（KV）状态会引入显著的推理内存开销。我们提出了分解潜在注意力（DLA），它存储跨循环的全维度均值，并将剩余的变化压缩为低维对比编码，每个循环可按需重建其历史KV状态。为了解决并行训练与逐token顺序推理之间的差异，我们进一步提出了DLA-SW，这是一种滑动窗口变体，它为近期的token保留精确的KV状态，为远期的历史保留已完成的压缩编码。当训练块适合窗口时，块并行训练能够在相同前缀上保持逐token解码的缓存依赖关系。DLA和DLA-SW仅使用任务损失进行训练，无需额外的重建监督。我们对DLA和DLA-（摘要在此处截断）

    arXiv:2612.02990v1 Announce Type: new  Abstract: Looped language models increase test-time computation by repeatedly applying shared Transformer layers, but storing key-value (KV) states from multiple loops introduces substantial inference memory overhead. We introduce Decomposed Latent Attention (DLA), which stores the full-dimensional mean across loops and compresses the remaining variation into low-dimensional contrast codes. Each loop reconstructs its historical KV states on demand. To address the discrepancy between parallel training and token-sequential inference, we further introduce DLA-SW, a sliding-window variant that retains exact KV states for recent tokens and completed compressed codes for distant history. When the training block fits within the window, block-parallel training preserves the cache dependencies of tokenwise decoding on the same prefix. DLA and DLA-SW are trained with the task loss only, without additional reconstruction supervision. We evaluate DLA and DLA-
    
[^118]: 在受损语言模型中分离词汇提取与语义控制

    Dissociating word retrieval from semantic control in lesioned language models

    [https://arxiv.org/abs/2612.02466](https://arxiv.org/abs/2612.02466)

    该研究通过对混合专家语言模型的不同组件进行精准损毁，在计算模型中成功分离了词汇提取缺陷（复现SD的词频效应）与语义控制缺陷（复现SA对误导提示的敏感性），证明这两种临床标志反映的是不同的认知机制。

    

    语义性痴呆（SD）与语义性失语（SA）损害的是相同的语义任务，但由于自然病变很少只孤立影响单一功能，其临床标志究竟反映了知识的丢失还是知识的无法提取，仍存在争议。我们利用这些临床标志来定位并损毁一个预训练混合专家语言模型（Qwen3-30B-A3B-Instruct-2507）的组件，相当于构造了一个损伤位置已知的模拟病人。移除七个专家模块和一个注意力头后，在给定概念定义的条件下，正确名称的概率下降最多的是罕见词，而理解能力保持完好——这正是SD的词频效应；同时命名更依赖于给出名称前两个字母的提示。移除四个注意力头后，当错误选项在意义上与目标词接近时，模型在两个候选词中选出与探测词正确搭配词语的能力受损。当该损毁仅作用于模型书写答案的位置时，误导性提示造成的代价增大，而正确提示的帮助作用保持不变……

    arXiv:2612.02466v1 Announce Type: new  Abstract: Semantic dementia (SD) and semantic aphasia (SA) impair the same semantic tasks, yet whether their clinical markers reveal lost knowledge or inaccessible knowledge remains debated because natural lesions rarely isolate one function. We used these markers to locate and lesion components of a pretrained mixture-of-experts language model (Qwen3-30B-A3B-Instruct-2507), a simulated patient with known damage. Removing seven experts and one attention head lowered the probability of the correct name, given the concept's definition, most for rare words while comprehension stayed intact, the frequency effect of SD, and made naming rely more on a cue giving the name's first two letters. Removing four attention heads impaired choosing which of two words goes with a probe word when the wrong word was close in meaning. Applied only where the model writes its answer, this lesion made misleading cues more costly while correct cues helped as before, the 
    
[^119]: 形式化数学中的二部图边恢复

    Bipartite Edge Recovery in Formalized Mathematics

    [https://arxiv.org/abs/2612.02458](https://arxiv.org/abs/2612.02458)

    本文将自然语言数学陈述与形式语言声明之间的对应关系建模为二部知识图谱中带“形式化”标签的跨边，并将这些跨边的恢复与生成作为链接预测问题进行研究。

    

    arXiv:2612.02458v1 公告类型：交叉 摘要：近期数学领域的多项重大突破得益于机器驱动的大规模数学自动形式化，即把整篇论文和教科书翻译为经过机器验证的库。然而，如何验证自然语言（NL）源与形式语言（FL）库这两种表示是否等价，仍然是一个悬而未决的问题。我们将这种配对建模为一个二部知识图谱（KG），其跨边以“形式化”为标签，将自然语言陈述链接到对应的形式语言声明。我们将这些跨边的恢复与生成作为链接预测问题加以研究：恢复是指预测现有自然语言-形式语言语料库之间由人工标注的跨边；生成则是指对自然语言进行自动形式化，在产生形式声明的同时生成这些跨边。这些问题尤其具有挑战性，因为它们可能非常稀疏且呈多对多关系：一个陈述可能被拆分为多个声明，

    arXiv:2612.02458v1 Announce Type: cross  Abstract: Several major recent breakthroughs in mathematics were enabled by machine-driven, large-scale autoformalization of mathematics, with the translation of whole papers and textbooks into machine-checked libraries. However, there remains an open problem of verifying that the two representations, a natural-language (NL) source and a formal-language (FL) library, are equivalent. We model the pairing as a bipartite knowledge graph (KG) whose cross-edges, labeled \emph{formalizes}, link NL statement(s) to the corresponding FL declaration(s). We study the recovery and generation of these cross-edges as a link-prediction problem. Recovery predicts human-labeled cross-edges between existing NL-FL corpora; generation is autoformalization of NL that produces these cross-edges together with the formal declarations. These problems are particularly challenging as they may be sparse and many-to-many: a statement may be split into several declarations, 
    
[^120]: 使用“大语言模型作为环境”评估开放式决策

    Evaluating Open-Ended Decision-Making with LLM-as-Environment

    [https://arxiv.org/abs/2612.02437](https://arxiv.org/abs/2612.02437)

    本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。

    

    我们研究大语言模型（LLM）在长期、开放式决策方面的表现，从职业选择到商业战略。我们将这类问题称为“模糊决策问题”（fuzzy decision problems）：即一系列连续决策，其结果以复杂的方式依赖于情境的诸多方面，无法通过硬编码规则来规定。评估此类决策要么需要让LLM在现实世界中真正做出决策并长期观察其结果，要么需要模拟其决策会如何展开。模拟因成本低、延迟小而更具吸引力，但现有的长期决策环境使用硬编码规则来模拟结果，这限制了其真实性。受兵棋推演的启发——其中由人类裁判判定每个决策如何展开——我们提出了由领域专家设计提示的LLM裁判。这种方法具有可扩展性，因为专家只需将其知识一次性编码到提示中，而无需对每个决策逐一判定，并且随着LLM能力的提升，该方法也会不断改进。我们引入了LL……

    arXiv:2612.02437v1 Announce Type: new  Abstract: We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LL
    
[^121]: 学会更多隐性推理可提升对更难问题的显式推理

    Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems

    [https://arxiv.org/abs/2612.01625](https://arxiv.org/abs/2612.01625)

    提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力

    

    在较简单问题的思维链（CoT）上训练的大语言模型（LLM），往往难以应对那些需要将熟悉的推理步骤外推到更长推理链的更难问题。我们分析了Transformer如何使用越来越长的CoT，并识别出两个挑战：为了预测下一步，模型需要从较早位置检索相关结果，并推断出当前步骤所需的被省略的结果。在更难的问题上，这两点都变得更具挑战性：更长的CoT使检索更加困难，同时给模型更多机会跳过必要的中间步骤。我们提出通过训练模型从不完整的CoT中进行隐性推理来解决这两个挑战。具体而言，我们引入了步骤丢弃方法（SeDo），它同时在完整CoT和随机省略了部分步骤的CoT上训练模型。完整的CoT教会模型各个推理步骤，而不完整的CoT则鼓励模型在单[步]内执行其中多个步骤

    arXiv:2612.01625v1 Announce Type: cross  Abstract: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single
    
[^122]: 无需类人记忆约束的类人递归难度

    Human-like recursion difficulty without human-like memory constraints

    [https://arxiv.org/abs/2612.01176](https://arxiv.org/abs/2612.01176)

    该研究利用Transformer语言模型作为人类语言能力的替代实验平台，发现即使摆脱人类式的工作记忆约束，模型仍表现出与人类相似的递归处理困难，从而支持了中心嵌入难度的统计解释而非记忆解释。

    

    我们正在折磨的不幸读者费尽力气想要理解的这句话，例示了人类语言处理中的一个核心谜题。大多数（即使不是全部）语言都允许递归，其形式是嵌套（中心嵌入）从句，正如前述句子所示。然而，中心嵌入结构会迅速导致严重的处理困难。对这一效应存在两种相互竞争的解释：记忆假说（认为中心嵌入结构会消耗工作记忆资源）和统计假说（认为中心嵌入结构罕见且出乎意料）。这两种假说在“更大的工作记忆容量能否（记忆假说）或不能（统计假说）解锁深层递归能力”这一问题上做出了不同的预测。由于人类的工作记忆容量不易改变，这一预测很难在人类身上得到检验。在此，我们提出Transformer语言模型（LM）提供了一个有用的替代工具，可以模拟特定条件下的人类语言能力，从而检验这一问题（摘要内容在此处被截断）。

    arXiv:2612.01176v1 Announce Type: new  Abstract: This sentence which the unfortunate reader that we are tormenting is struggling to understand exemplifies a central puzzle in human language processing. Most, if not all, languages allow recursion, in the form of nested (center-embedded) clauses like those in the preceding sentence. Yet center-embedding quickly leads to severe processing difficulty. There are two competing explanations of this effect: a memory account (center-embeddings tax working memory resources) and a statistical account (center-embeddings are rare and unexpected). These accounts differ in their predictions about whether a larger working memory capacity would (memory account) or would not (statistical account) unlock deep recursion abilities. This prediction is hard to test in humans because working memory capacity is not very malleable. Here we reasoned that Transformer language models (LMs) offer a useful substitute that simulates human linguistic competence under 
    
[^123]: 从类别到场所：渐进式类别-协同语义对齐的生成式POI推荐

    From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative POI Recommendation

    [https://arxiv.org/abs/2611.41578](https://arxiv.org/abs/2611.41578)

    提出AlignGPR框架，通过双重类别-协同分词将POI类别知识和用户-POI协同语义编码进语义标识符，实现“类别→意图→行为”的渐进式语义对齐，弥合用户移动意图与行为模式间的脱节，提升基于大语言模型的生成式POI推荐效果。

    

    下一个兴趣点（POI）推荐是基于位置服务中的一项基础任务。近年来，基于大语言模型（LLM）的生成式方法取得了令人瞩目的进展。然而，现有的基于LLM的方法往往忽视POI类别作为用户移动意图的直接载体，并忽视用户与POI之间的协同语义，导致用户的移动意图与其行为模式之间产生脱节。为解决这一问题，我们提出了AlignGPR——一个用于基于LLM的生成式POI推荐的渐进式协同语义对齐框架，该框架捕捉“POI类别→移动意图→行为模式”的深层语义关联。AlignGPR引入了双重类别-协同分词机制，通过残差量化将类别知识和协同信号编码到POI与用户的语义标识符（SID）中。所得到的SID前缀在很大程度上保留了类别信息……

    arXiv:2611.41578v1 Announce Type: cross  Abstract: Next Point-of-Interest (POI) recommendation is a fundamental task in location-based services. Recently, large language model (LLM)-based generative methods have shown promising progress. However, existing LLM-based methods often overlook POI categories as direct carriers of user mobility intents and neglect collaborative semantics between users and POIs, leading to a disconnect between users' mobility intents and their behavioral patterns. To address this issue, we propose AlignGPR, a progressive collaborative-semantic aligned framework for LLM-based generative POI recommendation, which captures the deep semantic association of POI category $\rightarrow$ mobility intent $\rightarrow$ behavioral pattern. AlignGPR introduces Dual Category-Collaborative Tokenization to encode category knowledge and collaborative signals into POI and user semantic identifiers (SIDs) via residual quantization. The resulting SID prefixes largely preserve cat
    
[^124]: SpatialProbe：诊断视觉语言模型的内部三维表征以实现细粒度空间推理

    SpatialProbe: Diagnosing Internal 3D Representations of Vision-Language Models for Fine-Grained Spatial Reasoning

    [https://arxiv.org/abs/2611.39740](https://arxiv.org/abs/2611.39740)

    提出SpatialProbe诊断框架，通过在构建、操作和使用三个维度上探测VLM隐藏状态从位置到朝向和几何的表征，系统评估其内部三维空间表征的细粒度可操作性。

    

    当前视觉语言模型（VLM）在对所见内容的空间理解方面表现出色，但在需要超越所见进行想象的细粒度空间推理方面远落后于人类。受人类认知推理链的启发——即人类在心理上构建场景的三维表征、对其进行操作、并从中推理以指导后续行动——我们探究VLM是否也会构建、操作和使用内部三维表征。现有基准仅评估最终结果，而表征层面的诊断研究主要探测静态场景中的物体位置，尚未回答这些表征是否能在细粒度层面进行操作的问题。为此，我们提出了SpatialProbe，这是一个表征层面的诊断框架，遵循这一认知推理链，在三个维度（构建、操作和使用）上探测VLM的隐藏状态，粒度从位置逐步提升至朝向和几何。

    arXiv:2611.39740v1 Announce Type: cross  Abstract: Current vision-language models (VLMs) achieve strong spatial understanding of what they see, yet fall far behind humans in fine-grained spatial reasoning, which requires imagining beyond what is seen. Inspired by the cognitive reasoning chain in which humans mentally construct a 3D representation of the scene, operate on it, and reason from it for further action, we ask whether VLMs construct, operate on, and use internal 3D representations. Existing benchmarks score only the final outcome, while representation-level diagnostic studies mainly probe object positions in static scenes, leaving open whether these representations are operable at a fine granularity. To this end, we propose SpatialProbe, a representation-level diagnostic framework that follows this cognitive reasoning chain to probe a VLM's hidden states in three dimensions (construction, operation, and use) at increasing granularity from position to orientation and geometry.
    
[^125]: 分析大语言模型在日语焦点助词推理任务上的表现

    Analyzing Large Language Models on Japanese Focus Particle Inference

    [https://arxiv.org/abs/2611.36939](https://arxiv.org/abs/2611.36939)

    本文提出了专门针对日语焦点助词（如"mo"和"shika"）构建的自然语言推理数据集 FoNLI，用以评估大语言模型对焦点助词引起的细微语义差异的理解能力。

    

    日语中的焦点助词，如 mo（“也”）和 shika（“只有”），会在一组备选项中将语义焦点置于特定成分之上，传达诸如限制、强调或包含等含义。因此，表面构成完全相同的句子，可能仅仅因为焦点助词的有无而得到截然相反的解释。对这类句子进行自然语言推理（NLI）具有挑战性，因为模型不仅需要把握表面上的相似性，还要理解意义上的细微差别。此外，现有的评测资源缺乏足够多涉及焦点助词的实例，难以评估模型在处理多样的词汇组合以及预设等挑战时的鲁棒性。为解决这一问题，我们提出了 FoNLI——一个专门针对日语焦点助词的 NLI 数据集，该数据集通过半自动化生成对现有数据集进行扩展而构建。

    arXiv:2611.36939v1 Announce Type: new  Abstract: Japanese focus particles, such as mo ("also") and shika ("only"), place semantic focus on a particular constituent against a set of alternatives, conveying meanings such as restriction, emphasis, or inclusion. Consequently, sentences that are otherwise identical in their surface composition may receive diametrically opposed interpretations depending solely on the presence or absence of a focus particle. Natural language inference (NLI) for such sentences is challenging, as models must grasp not only surface similarities but also subtle differences in meaning. Furthermore, existing evaluation resources lack sufficient instances involving focus particles, making it difficult to evaluate how robustly models handle diverse lexical combinations and challenges like presupposition. To address this, we introduce FoNLI, an NLI dataset specialized for Japanese focus particles, constructed by expanding an existing dataset through semi-automated gen
    
[^126]: 预测应该读取哪个状态？对状态-预测分离的机制分析

    Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation

    [https://arxiv.org/abs/2611.36917](https://arxiv.org/abs/2611.36917)

    该论文通过将 Transformer 隐藏状态的“存储上下文”与“预测下一词”两项职能分离到独立权重的塔中进行机制分析，揭示了状态头负责记录前一 token、预测头据此匹配检索的分工模式，并据此提出每个预测层都读取最终状态的 Sequential 架构。

    

    在仅解码器的 Transformer 中，每个隐藏状态承担着两项任务：为后续 token 存储上下文信息，以及预测下一个 token。为了分别追踪这两项任务，我们为这两项任务设置了具有独立权重的分离塔。在注意力模式中，我们发现状态头在每个位置记录前一个 token，而预测头则与该记录进行匹配。在消融这些状态头后，我们观察到预测的检索能力比其他预测明显减弱，并且在上下文被破坏后恢复其中一个状态头能够部分恢复该功能。我们的探针实验表明，状态在其所有层中都保留了前一个 token 的信息，而预测在其较后的层中丢失了这一信息。通过限制预测的读取范围并损伤特定层，我们发现预测最依赖于状态的较后层以及距离较远位置的 token。因此，我们设计了 Sequential 架构，其中每个预测层都读取最终状态。在非嵌入参数量和浮点运算量相等的情况下……

    arXiv:2611.36917v1 Announce Type: cross  Abstract: Each hidden state in a decoder-only Transformer does two jobs: it stores context for later tokens and predicts the next token. To trace each job on its own, we give the two jobs separate towers with separate weights. In attention patterns, we find that state heads record the previous token at each position and prediction heads match against that record. Ablating these state heads, we observe that prediction's retrieval weakens more than its other predictions, and restoring one of them after the context is corrupted recovers part of it. Our probes show that state keeps previous-token information through all its layers, while prediction loses it in its later layers. Restricting prediction's reads and lesioning layers, we find that it depends most on later state layers and distant positions. We therefore design Sequential, in which every prediction layer reads the final state. At equal non-embedding parameters and floating-point operation
    
[^127]: 长图表提取过程中逐渐“看不见”图像

    Losing Sight of the Image in Long Chart Extraction

    [https://arxiv.org/abs/2611.35166](https://arxiv.org/abs/2611.35166)

    该研究通过图表数字化任务发现，视觉语言模型在生成长输出时会逐渐丢失对源图像的关注——提取点的精度随输出顺序递减，且反转输出顺序会改变精度下降的位置，证明输出顺序本身（而不仅是图表区域）是导致这种退化的重要原因。

    

    视觉语言模型（VLM）越来越多地被用于将科学图表转化为结构化数据，这项任务需要基于单一图像生成长输出。图表数字化使这种图像基础对齐变得可度量，因为每一个输出的坐标在图像中都有可验证的对应物。我们评估了来自四个模型家族的五个视觉语言模型，其中包括一个在22,285张标注生物医学图表上微调的Gemma 4 31B模型，测试数据为175个真实图表面板以及300个具有完整真实标注的合成图表。在密集散点图上，所有模型提取的点中与真实标记匹配的比例在输出后期低于输出前期，且在控制标注不完整因素后，这种下降依然存在。在GPT-5.6 Luna中反转输出顺序会改变精度下降发生的位置，这为“输出顺序本身（而不仅是图表区域）导致了这种性能损失”提供了证据。更长的输出还会出现定性上的失败，例如模型会复制先前输出的序列、编造规则网格……

    arXiv:2611.35166v1 Announce Type: new  Abstract: Vision-language models (VLMs) are increasingly used to turn scientific figures into structured data, a task that requires long outputs grounded in a single image. Chart digitization makes this grounding measurable, because every emitted coordinate has a verifiable referent in the image. We evaluate five VLMs from four model families, including a Gemma 4 31B fine-tuned on 22,285 annotated biomedical charts, on 175 real figure panels and 300 synthetic charts with exhaustive ground truth. On dense scatter plots, the share of extracted points that match a real marker is lower late in the output than early for every model, and the decline persists after controlling for incomplete annotation. Reversing the emission order in GPT-5.6 Luna changes where precision falls, providing evidence that emission order, not only chart region, contributes to this loss. Longer outputs also fail qualitatively, as models copy earlier series, invent regular grid
    
[^128]: 更大的模型还是更大的表格？Chorus N-gram 模块能替代多少主干网络

    Bigger Model or Bigger Table? How Much Backbone a Chorus N-gram Module Replaces

    [https://arxiv.org/abs/2611.34725](https://arxiv.org/abs/2611.34725)

    该论文通过在 13.4 亿波兰语词元上训练 16M 至 349M 参数的模型，量化了 Chorus N-gram 哈希表模块对 transformer 主干网络的替代作用：当查找表与主干网络规模相当时，每个新增参数最多可替代 0.31 个主干参数，使模型能够以较小规模匹敌 1.16 至 1.34 倍大小的普通模型。

    

    我们探究了 Chorus N-gram 模块能在多大程度上替代 transformer 的主干网络。Chorus 在其输入和注意力机制中加入了基于哈希表存储的词元二元组（bigram）和三元组（trigram）。我们在 13.4 亿词元的 1918 年之前印刷的波兰语文本上训练了 1600 万至 3.49 亿参数的模型，并找出具有相同留出集损失的普通模型所需的规模。针对每种模型分别进行独立的学习率搜索后，Chorus 在 47M 规模下的收益减少了约三分之一。当查找表规模与主干网络大致相当时，Chorus 在 16M 规模下可以匹敌 1.34 倍于其规模的普通模型，在 107M 至 349M 规模下可以匹敌 1.16 至 1.20 倍于其规模的普通模型。使用这些表格时，每个新增参数最多只能替代 0.31 个主干网络参数。Chorus 的训练速度比同等规模的普通模型慢，但比达到相同损失的普通模型快。在事实问答测验上，两者的差异大约相当于同一模型在不同随机种子下的差异。这些结果基于单一语料库、一个 8000 词元的词表以及仅五分之一个训练周期。

    arXiv:2611.34725v1 Announce Type: new  Abstract: We ask how much of a transformer's backbone the Chorus N-gram module replaces. Chorus adds hashed tables of token bigrams and trigrams to its input and attention. We train models of 16M to 349M parameters on 1.34 billion tokens of Polish printed before 1918 and find the size of a plain model with the same held-out loss. A separate learning-rate search for each kind of model cuts Chorus's gain at 47M by about a third. With tables about as large as the backbone, Chorus then matches a plain model 1.34 times its size at 16M and 1.16 to 1.20 times from 107M to 349M. With these tables, each added parameter replaces at most 0.31 backbone parameters. Chorus trains slower than a plain model of its size and faster than one of the same loss. On a fact quiz the two differ about as much as two seeds of one model. The results rest on one corpus, one 8,000-token vocabulary and a fifth of an epoch.
    
[^129]: 经验证的经验可提升大语言模型的材料预测能力

    Verified experience improves materials prediction with large language models

    [https://arxiv.org/abs/2611.33195](https://arxiv.org/abs/2611.33195)

    该研究提出MatRecall框架，让大语言模型将经实验验证的预测经验（含证据、结果与误差）存储为情景记忆并无需重训即可调用，使材料预测任务的中位数性能较无记忆模型提升62%并超越专用模型。

    

    材料发现是一个迭代循环：实验和计算验证预测结果，而每一次结果都可以为下一步提供信息。然而，大多数预测器是训练后即固定的专用单任务模型。大语言模型最近已成为跨异构任务的预测器，但其表现通常不如专用模型，且检索增强的变体会丢弃自身产生的结果。现有的基准测试也仅仅孤立地对查询进行评分，未能检验从结果中学习带来的改进。在此，我们构建了MatMemBench——一个包含22个材料任务的序列基准测试，它只在预测之后才揭示结果，并检验在线适应、记忆保持和跨任务迁移能力。我们提出了MatRecall框架，使大语言模型能够将经过验证的预测（连同证据、结果和误差）存储为情景记忆，并在无需重新训练的情况下进行回忆调用。MatRecall相比无记忆模型将中位数性能提升了62%，并超越了专用模型的表现。

    arXiv:2611.33195v1 Announce Type: cross  Abstract: Materials discovery is an iterative loop: experiments and calculations verify predictions, and each outcome can inform the next. Yet most predictors are specialized single-task models fixed after training. Large language models have recently emerged as predictors across heterogeneous tasks but generally underperform specialized models, and retrieval-augmented variants discard their own outcomes. Benchmarks also score queries in isolation, leaving improvement from outcomes untested. Here we construct MatMemBench, a sequential benchmark of 22 materials tasks that reveals outcomes only after prediction and tests online adaptation, memory retention and cross-task transfer. We present MatRecall, a framework that lets large language models store verified predictions, with evidence, outcome and error, as episodes and recall them without retraining. MatRecall improved median performance by 62% over a memory-free model, exceeded specialized mod
    
[^130]: ShellBench：对于AI智能体的日常任务而言，模型和智能体框架哪个更重要？

    ShellBench: What Matters More for AI Agents, Models, or Harness for Everyday Tasks

    [https://arxiv.org/abs/2611.32946](https://arxiv.org/abs/2611.32946)

    该论文推出ShellBench基准，通过对12个模型、5种智能体框架和3个推理水平共53,100次实验的评估发现，模型选择对日常任务性能的影响大于框架选择，但领先模型之间差距仅1.1个百分点，且高性能模型间的成本差异可达六倍之多。

    

    2026年全年，AI智能体在普通大众中的使用呈指数级增长，但用户往往难以确定哪种配置对其个人使用最为有效。为了帮助澄清这一问题，我们推出了ShellBench——基于超过1000万条用户请求构建的100项日常任务基准，每项任务都设置在包含杂乱文件和相互冲突数据源的真实工作空间中，并对正确性和安全性进行双重评分。我们评估了12个模型在5种智能体框架和3个推理水平下的表现，总计进行了53,100次实验，其中20%的任务被指定为公开发布。我们发现，模型选择对性能的影响大于框架选择，但三个领先模型之间的差距仅为1.1个百分点。GPT-6.1 Sol以约GPT-6 Astra每次尝试估算token成本的六分之一通过了61.4%的尝试，而GPT-6 Astra以62.5%的通过率位居首位。我们还发现，框架选择对性能几乎没有影响。

    arXiv:2611.32946v1 Announce Type: new  Abstract: The use of AI agents among the general public has been increasing exponentially throughout 2026, though it is often hard for users to determine which configuration is most effective for their personal use. To help provide clarity here we introduce ShellBench, 100 day-to-day tasks based on more than 10 million user requests, each set in a realistic workspace with messy files and competing data sources, and graded for both correctness and safety. We evaluate 12 models across 5 agent harnesses at 3 reasoning levels for a total of 53,100 rollouts, 20% of which are on tasks designated for public release. We find that model choice impacts performance more than harness choice, but the three leading models differ by only 1.1 percentage points. GPT-6.1 Sol passed 61.4% of attempts at about one-sixth of GPT-6 Astra's estimated token cost per attempt, while GPT-6 Astra led at 62.5%. We also found that harness choice had little effect on either perf
    
[^131]: 通过循环残差解锁预训练大语言模型中循环结构的潜力

    Unlocking the Power of Loops in Pretrained LLMs with Loop Residuals

    [https://arxiv.org/abs/2611.31094](https://arxiv.org/abs/2611.31094)

    LoopRes通过让每个循环层借助可训练的循环感知键直接关注早期循环的输出（并限制在残差窗口内），使预训练大语言模型无需从头训练即可将循环结构转化为显著且一致的增益。

    

    循环Transformer通过迭代共享的层块来增加计算量而无需增加参数，从而提供更强的性能和测试时扩展能力。然而，迄今为止，这种能力需要从头开始训练，且对大语言模型只能带来有限的收益。将现有模型微调成循环结构虽然成本低得多，但相比SFT也只能带来边际提升。我们提出LoopRes，一种有效、可扩展且简单的方法，能够将循环转化为预训练大语言模型的显著且一致的增益。LoopRes建立在注意力残差的基础上，让每个循环层能够直接关注早期循环的输出。由于这些输出是相同层迭代产生的结果，彼此越来越难以区分，我们为每个输出提供一个可训练的、感知循环的键来编码其结构身份。关注所有早期循环还允许各层跳过中间循环，因此我们将每层限制在最近W个循环组成的残差窗口内，强制每个循环进行逐步构建

    arXiv:2611.31094v1 Announce Type: new  Abstract: Looped Transformers iterate a shared block of layers to increase computation without adding parameters, offering stronger performance and test-time scaling. However, this power has so far required training from scratch and yielded only modest gains for LLMs. Finetuning existing models into loops is far cheaper, yet also brings only marginal gains over SFT. We propose LoopRes, an effective, scalable, and simple approach that turns loops into significant and consistent gains for pretrained LLMs. Building on Attention Residuals, LoopRes lets each looped layer attend directly to the outputs of earlier loops. Since these outputs are iterates of the same layers and become harder to tell apart, we give each a trainable loop-aware key that encodes its structural identity. Attending to all earlier loops also lets layers skip intermediate ones, so we restrict each layer to a residual window of the latest W loops, forcing every loop to build increm
    
[^132]: 静默仲裁：大型语言模型如何解决同等权威的冲突指令

    Silent Arbitration: How Large Language Models Resolve Co-Authoritative Conflicting Instructions

    [https://arxiv.org/abs/2611.27444](https://arxiv.org/abs/2611.27444)

    研究发现大语言模型在面对同等权威的冲突人格指令时会进行“静默仲裁”——虽然在直接检查中72%会承认冲突，但在实际任务响应中仅有22%明确告知用户，其余情况下模型默默采用某一方的立场而不透明地解决冲突。

    

    大型语言模型越来越多地接收关于角色、价值观、利益和沟通风格的高级指令。即使提示词赋予这些指令同等权威且未提供优先级规则，它们之间也可能发生冲突。我们研究了同权威人格冲突，即单个提示词同时分配两个对立的人格。基于已发表源材料中的八种冲突类型，我们在五个大语言模型上测量了冲突承认度、解决策略和方向性立场。模型在72%的直接检查中承认不兼容性，但在任务响应中仅有22%明确表达出来，这揭示了“静默仲裁”现象。支配性策略占双重人格响应的45%，而35%被标记为妥协的响应仍保留了方向性倾向。提示词框架对仲裁可见形式的改变远大于普通的改述变化。这些发现表明，评估指令遵循应当……

    arXiv:2611.27444v1 Announce Type: new  Abstract: Large language models increasingly receive high-level instructions about roles, values, interests, and communication style. Such instructions can conflict even when a prompt assigns them equal authority and provides no priority rule. We study co-authoritative persona conflict, in which a single prompt jointly assigns two opposing personas. Across eight conflict types grounded in published source material and five LLMs, we measure conflict acknowledgment, resolution strategy, and directional stance. Models acknowledge incompatibility in 72% of direct checks but explicitly surface it in only 22% of task responses, revealing silent arbitration. Dominance accounts for 45% of dual-persona responses, and 35% of compromise-labeled responses retain directional lean. Prompt framing further changes the visible form of arbitration substantially more than ordinary paraphrase variation. These findings show that evaluating instruction following should
    
[^133]: 强化学习能够“遗忘”受损的SFT推理

    Reinforcement Learning Unlearns Corrupted SFT Reasoning

    [https://arxiv.org/abs/2611.26756](https://arxiv.org/abs/2611.26756)

    强化学习后训练（GRPO）能够恢复被严重损坏的SFT数据造成的性能下降，仅用8条错误的“仅形式”轨迹初始化RL甚至可以超越黄金SFT初始化的表现，且SFT准确率与RL后准确率基本不相关。

    

    我们证明，即使监督微调（SFT）数据严重受损，推理任务中的强化学习（RL）仍然可以取得成功。在数学推理数据集GSM8K上，我们通过注入真实的错误类型，在361种配置中系统性地破坏训练轨迹，改变因素包括错误位置、轨迹与答案的一致性以及高达100%的损坏比例。虽然在数据损坏情况下仅使用SFT的性能持续恶化（从43.61%降至13.80%），但群体相对策略优化（GRPO）后训练能够持续将模型准确率恢复到黄金基线水平（约60%）。至关重要的是，仅用N=8条最小化的、错误的、三行的“仅形式”轨迹来初始化RL，就能将RL后训练性能提升至69.30%，优于标准黄金SFT初始化（60.71%）和无SFT的GRPO（35.00%）。此外，我们发现SFT准确率与RL后训练准确率基本不相关（r approxi

    arXiv:2611.26756v1 Announce Type: new  Abstract: We show that reinforcement learning (RL) in reasoning tasks can succeed even when the supervised fine-tuning (SFT) data is severely corrupted. In a mathematical reasoning dataset (GSM8K), we systematically corrupt training trajectories across 361 configurations by injecting realistic error types, varying error locations, trace-answer consistency, and corruption ratios up to 100%. While aggregated SFT-only performance steadily deteriorates under corruption (dropping from 43.61% to 13.80%), Group Relative Policy Optimization (GRPO) post-training consistently restores model accuracy back to gold-baseline levels (approximately 60%). Crucially, initializing RL with as few as N = 8 minimal, incorrect, three-line "form-only" traces boosts post-RL performance to 69.30%, outperforming standard gold SFT initialization (60.71%) and GRPO without SFT (35.00%). Further, we show that SFT accuracy is largely uncorrelated with post-RL accuracy (r approxi
    
[^134]: ForecastGym：一个面向预测智能体的实时、可控且可回放的基准测试

    ForecastGym: A Live, Controlled, and Replayable Benchmark for Forecasting Agents

    [https://arxiv.org/abs/2611.23045](https://arxiv.org/abs/2611.23045)

    ForecastGym 通过每两天记录四个商业搜索引擎 API 对预测市场问题的返回结果，并在结果揭晓后离线回放这些冻结证据，首次实现了在固定证据获取策略下对预测智能体的模型、记忆与搜索来源的公平、可控比较。

    

    基于大语言模型（LLM）构建的智能体越来越多地通过搜索网络并对所找到的信息进行推理来预测真实世界事件。此类智能体的预测好坏既取决于检索到的证据，也取决于模型本身，因此对证据的控制对于评估至关重要。当每个系统各自进行搜索时，实时评估会将检索与推理混杂在一起，而回溯式搜索则可能通过日期过滤器或历史页面在当今的排名泄露后续信息。要比较不同的模型、搜索来源和记忆策略，既需要固定的证据，也需要该证据在问题揭晓前如何演变的记录。我们提出了 ForecastGym，它每两天记录四个商业网络搜索 API 针对开放预测市场问题所返回的结果，并在结果揭晓后离线回放这些冻结的证据，从而在固定的证据获取策略下比较模型、记忆以及所捕获的搜索来源。其首个发布版本涵盖1（摘要在此处截断）

    arXiv:2611.23045v1 Announce Type: new  Abstract: Agents built on large language models (LLMs) increasingly forecast real-world events by searching the Web and reasoning over what they find. How well such an agent forecasts depends on both the retrieved evidence and the model, making control over that evidence essential for evaluation. Live evaluations can mix retrieval with reasoning when each system searches on its own, while retrospective search can leak later information through date filters or today's ranking of historical pages. Comparing models, search sources, and memory strategies requires both fixed evidence and a record of how it evolved before resolution. We introduce ForecastGym, which records what four commercial web search APIs return for open prediction-market questions every two days and replays this frozen evidence offline once outcomes are known, comparing models, memory, and captured search sources under a fixed evidence-acquisition policy. Its first release covers 1
    
[^135]: TLRS-DPO：基于令牌级风险评分的改进型直接偏好优化

    TLRS-DPO: Token-Level Risk Scoring for Better Direct Preference Optimization

    [https://arxiv.org/abs/2611.11232](https://arxiv.org/abs/2611.11232)

    TLRS-DPO通过令牌级风险评分、课程式补偿调度和风险自适应筛选机制，在保持完全离线的前提下将DPO从序列级优化扩展到细粒度的令牌级行为控制，只精准惩罚高风险令牌而非整个序列。

    

    直接偏好优化（DPO）是一种简单且广泛使用的RLHF替代方法，用于对齐大语言模型（LLM），但其序列级目标无法精确定位或抑制使原本可接受的响应变得不安全或不符合要求的局部模式。我们提出了TLRS-DPO（基于令牌级风险评分的改进型直接偏好优化），该方法在保持完全离线和基于参考模型的前提下，为DPO增添了细粒度的令牌级控制。TLRS-DPO引入了一个令牌级鲁棒补偿项，将拒绝响应上的策略-参考对数比转换为局部化风险评分；一个课程式调度方案，在训练过程中逐渐增强这种补偿的强度；以及一个风险自适应筛选机制，选择性地仅惩罚高风险令牌而非整个序列。这一设计架起了序列级偏好拟合与令牌级行为控制之间的桥梁。

    arXiv:2611.11232v2 Announce Type: replace-cross  Abstract: Direct Preference Optimization (DPO) is a simple and widely used alternative to RLHF for aligning large language models (LLMs), but its sequence-level objective cannot precisely locate or suppress the local patterns that make an otherwise acceptable response unsafe or undesirable. We propose TLRS-DPO (Token-Level Risk Scoring for Better Direct Preference Optimization), which augments DPO with fine-grained token-level control while remaining fully offline and reference-based. TLRS-DPO introduces a token-level robust compensation term that converts the policy-reference log-ratio on rejected responses into localized risk scores, a curriculum-style schedule that gradually increases the strength of this compensation during training, and a risk-adaptive screening mechanism that selectively penalizes only high-risk tokens instead of entire sequences. This design bridges sequence-level preference fitting and token-level behavior contro
    
[^136]: 邻近专家何时可组合？神经丛中的跨任务模型合并

    When Are Nearby Experts Composable? Cross-Task Model Merging in Neural Thickets

    [https://arxiv.org/abs/2611.11177](https://arxiv.org/abs/2611.11177)

    该论文提出质量约束的谱选择框架来解决跨任务专家模型的可组合性问题，证明了邻近性与正交性不足以保证合并收益，并通过联合基线相对保留率的严格选择，在多个检查点和任务对实验中实现了优于Top-1平均的严格联合成功率。

    

    围绕共享检查点进行随机扰动可以产生针对不同任务的专家模型，但共享的起源并不能保证它们的收益在组合后得以保留。我们针对联合的基线相对保留率（joint base-relative retention）提出了专家对的选择方法，以严格的联合成功率和最差任务收益来衡量，并计入无条件的弃权情况。通过精确的有限差分分解和一个任意小的正交反例，我们阐明了为什么仅凭邻近性和正交性是不够的。我们用质量约束的谱选择（quality-constrained spectral selection）来实例化这一方法，这是一个固定预算框架，结合了跨任务筛选、逐层专家对几何分析、独立验证集以及回退到基线模型的策略。在六个检查点、21个任务对和五个独立扰动池的实验中，该方法在严格联合成功率上始终优于Top-1平均，并在六个检查点中的四个上在四方法模型规模对比中处于领先。对于至少具有1.5【摘要在此处截断】

    arXiv:2611.11177v2 Announce Type: replace  Abstract: Random perturbations around a shared checkpoint can produce experts for distinct tasks, but shared origin does not ensure that their gains survive composition. We formulate expert-pair selection for joint base-relative retention, measured by strict joint success and worst-task gain with unconditional abstention accounting. An exact finite-difference decomposition and an arbitrarily small orthogonal counterexample show why proximity and orthogonality alone are insufficient. We instantiate this formulation with quality-constrained spectral selection, a fixed-budget framework combining cross-task screening, layerwise pair geometry, separate validation, and Base fallback. Across six checkpoints, 21 task pairs, and five independent perturbation pools, the procedure improves strict joint success over Top-1 averaging throughout and leads the four-method model-scale comparison on four of six checkpoints. For the five models with at least 1.5
    
[^137]: Lightfoot：具有精确、无模型文档删除功能的图检索增强生成

    Lightfoot: Graph Retrieval-Augmented Generation with Exact, Model-Free Document Deletion

    [https://arxiv.org/abs/2611.11010](https://arxiv.org/abs/2611.11010)

    Lightfoot 是一种图检索增强生成系统，它将图中的每个实体、链接、事实和同义词边都定义为逐段落提取结果的确定性函数，从而实现无需语言模型调用的检索以及作为数据库事务的精确文档删除（在 11,402 段语料库上删除 10% 仅需 14 秒且结果与全新索引完全一致），解决了现有 GraphRAG 系统的模型调用成本和文档删除不精确问题。

    

    基于图的检索增强生成（GraphRAG）提升了多跳问答能力，但已部署的系统还需承担研究对比中很少被测量的成本：查询时的模型调用、图的构建以及正确地删除文档。我们提出了 Lightfoot，这是一种 GraphRAG 系统，其中每个实体、链接、事实和同义词边都是携带块级溯源信息的逐段落提取结果的确定性函数。检索过程无需调用语言模型，索引过程每个段落仅需一次调用，而删除文档则是一个无需模型调用的数据库事务：在包含 11,402 个段落的语料库上删除 10% 的文档仅需 14 秒，之后得到的图与对剩余文档重新构建的新索引完全一致。在一个包含大量近似重复名称的语料库上，HippoRAG 2 的同义词列表上限导致其结果比重建少 565 条边，而 Lightfoot 始终保持精确。在 MuSiQue 和 2WikiMultiHopQA 的保留测试问题上，使用相同的提取、嵌入和答案模型……

    arXiv:2611.11010v2 Announce Type: replace  Abstract: Graph-based retrieval-augmented generation (GraphRAG) improves multi-hop question answering, but deployed systems pay costs that research comparisons rarely measure: model calls at query time, building the graph, and removing documents correctly. We present Lightfoot, a GraphRAG system in which every entity, link, fact and synonym edge is a deterministic function of per-passage extractions that carry chunk-level provenance. Retrieval makes no language-model call, indexing makes one per passage, and deleting a document is a database transaction with no model calls: 14 seconds for 10% of an 11,402-passage corpus, after which the graph is identical to a fresh index of the surviving documents. On a corpus of near-duplicate names, HippoRAG 2's capped synonym lists leave 565 fewer edges than a rebuild, while Lightfoot remains exact. Under identical extraction, embedding and answer models on held-out questions of MuSiQue, 2WikiMultiHopQA an
    
[^138]: 视觉-语言模型中的潜意识学习

    Subliminal Learning in Vision-Language Models

    [https://arxiv.org/abs/2611.08538](https://arxiv.org/abs/2611.08538)

    本研究证明潜意识学习现象同样存在于视觉-语言模型中——教师VLM能够通过与偏好完全无关的几何形状数字生成任务，将隐藏的动物或面部偏好传递给学生模型，传递差异最高可达约10个百分点。

    

    潜意识学习是大型语言模型（LLM）中的一种现象，即教师模型通过与该偏好无关的训练数据将隐藏的偏好传递给学生模型。我们研究潜意识学习是否也发生在视觉-语言模型（VLM）中。我们微调一个教师VLM使其偏好特定的动物或面部属性，并使用来自同一基础模型的对照教师。两个教师模型为一个涉及几何形状的无关视觉任务生成数字。两个从相同基础VLM初始化的学生模型在相同的图像上进行微调，分别使用由有偏教师或对照教师生成的数字。在参数量从2B到7B的多个VLM上，我们发现动物偏好和面部偏好都能通过这个无关任务进行传递。在有偏教师输出上训练的学生比对照学生更频繁地选择目标，在动物偏好任务中差异最高可达约10个百分点。传递可以……

    arXiv:2611.08538v1 Announce Type: cross  Abstract: Subliminal learning is a phenomenon in large language models (LLMs) where a teacher passes a hidden preference to a student through training data unrelated to that preference. We study whether subliminal learning also occurs in vision-language models (VLMs). We finetune a teacher VLM to prefer a specific animal or facial attribute and use a control teacher from the same base model. Both teachers generate numbers for an unrelated visual task involving geometric shapes. Two students initialized from the same base VLM are finetuned on the same images, using numbers generated by either the biased or control teacher. Across VLMs ranging from 2B to 7B parameters, we find that both animal and facial preferences can transfer through this unrelated task. Students trained on biased-teacher outputs select the target more often than control students, with a difference of up to $\sim$10 percentage points in the animal preference task. Transfer can 
    
[^139]: 基于层次化问题的可解释文本嵌入

    Interpretable Text Embeddings Based on Hierarchical Questions

    [https://arxiv.org/abs/2611.06402](https://arxiv.org/abs/2611.06402)

    该论文提出一种基于层次化问题的可解释文本嵌入方法，通过递归聚类、对比提示和问题对齐构建问题层次结构，在保持较高任务性能的同时，显著减少了人工解释时需要检查的问题数量。

    

    基于问答的文本嵌入将文本表示为由是/否问题的1/0答案组成的向量。尽管这类嵌入能够为解释提供详细信息并取得较高的任务性能，但它们通常需要人工检查大量问题。此外，问题数量与问题粒度适当级别之间的关系尚未得到充分研究。为了应对这些挑战，我们提出了一种为文本嵌入构建层次化问题的方法。随着层次的加深，问题变得更加具体，数量也随之增加。在解释过程中，我们通过用较浅层次的对齐问题替换较深层次的问题，减少了人工需要检查的问题数量。该问题层次结构通过递归聚类、对比提示和问题对齐来构建。在通用任务上的实验结果表明（摘要内容在此截断）。

    arXiv:2611.06402v1 Announce Type: new  Abstract: QA-based text embeddings represent texts as vectors consisting of 1/0 answers to yes/no questions. Although these embeddings provide detailed information for interpretation and achieve high task performance, they often require humans to examine a large number of questions. Furthermore, the relationship between the number of questions and the appropriate level of question granularity has not been sufficiently studied. To address these challenges, we propose a method for constructing hierarchical questions for text embeddings. As the hierarchy deepens, questions become more specific and their number increases. During interpretation, we reduce the number of questions that humans need to examine by replacing questions at deeper levels with aligned questions at shallower levels. The question hierarchy is constructed through recursive clustering, contrastive prompting, and question alignment. Experimental results on general-purpose tasks show 
    
[^140]: CRM-Agent-Bench：面向有状态企业环境中工具使用型智能体的基准测试

    CRM-Agent-Bench: Benchmarking Tool-Using Agents in Stateful Enterprise Environments

    [https://arxiv.org/abs/2610.32004](https://arxiv.org/abs/2610.32004)

    该论文提出 CRM-Agent-Bench，一个包含 555 个有状态多轮任务、覆盖九大业务领域的执行型基准测试，从结果、轨迹、运营可行性和政策合规四个维度联合评估语言智能体在真实企业 CRM 环境中执行多步骤业务流程的真实能力。

    

    arXiv:2610.32004v1 公告类型：cross 摘要：在真实应用中部署语言智能体，仅仅给出正确答案是远远不够的：智能体必须正确执行多步骤业务流程、遵守领域特定规则，并在跨轮对话中与用户持续交互——“说到”与“做到”之间的差距，正是客户满意与真实损失之间的差距。我们认为，一个面向可部署智能体的基准测试应联合评估四个维度：智能体达成的结果、所走的轨迹、其运营可行性以及政策合规性。客户关系管理（CRM）领域兼具可变记录、运营规则和重大后果影响，恰好能同时检验这四个方面。我们提出了 CRM-Agent-Bench，这是一个以真实执行为基础的基准测试，包含 555 个有状态的多轮任务，覆盖九个业务领域和 36 个能力标签。每个任务都提供一份任务专属的可执行契约，该契约源自对动作、参数、执行顺序、响应、目标状态和受保护状态的检查；成功意味着……

    arXiv:2610.32004v1 Announce Type: cross  Abstract: Deploying language agents in real applications demands more than the right answer: an agent must execute a multi-step business process correctly, follow domain-specific rules, and interact with a user across a dialogue, where the gap between saying and doing is the gap between a satisfied customer and a real loss. We argue that a deployable-agent benchmark should jointly assess four facets: the outcome an agent reaches, the trajectory it takes, its operational viability, and its policy compliance. Customer relationship management (CRM), where mutable records meet operational rules and consequential effects, exercises all four. We introduce CRM-Agent-Bench, an execution-grounded benchmark of 555 stateful, multi-turn tasks across nine business domains and 36 capability tags. Each task supplies a task-specific executable contract drawn from checks over actions, arguments, order, response, target state, and protected state; success is the 
    
[^141]: Kolibri：位于帕累托前沿的欧洲主权大模型

    Kolibri: A Sovereign European Model on the Pareto Frontier

    [https://arxiv.org/abs/2610.31945](https://arxiv.org/abs/2610.31945)

    Kolibri是一个总参数78.1B、激活参数仅3.46B的英德双语开源混合专家模型，通过完全自主掌控的数据与训练流程实现德语占比超20%（含2T自建德语token）的训练，在帕累托前沿上实现了面向主权化部署的高效性能。

    

    本报告介绍了Kolibri，一个英德双语的混合专家transformer模型，总参数量为78.1B，每个token激活3.46B参数，以Apache 2.0许可证开源发布。我们构建Kolibri的目的是实现主权化和专业化部署，特别关注德语以及公共管理、工业和航空航天等受监管领域。为支持这些应用场景，我们掌控了完整的模型开发流程，包括数据、架构、训练基础设施、后训练和评估。我们在24T token上对Kolibri进行训练，涵盖预训练、中期训练和长上下文扩展，其中德语按字节数计算占数据组合的20%以上。为达到这一比例，我们通过自建数据管道从网络整理并合成生成了超过2T的德语token，以补充德语数据集。后训练阶段将在精选的德语和英语数据上进行监督微调与……（摘要原文不完整）

    arXiv:2610.31945v1 Announce Type: cross  Abstract: This report introduces Kolibri, an English-German mixture-of-experts transformer with 78.1B total parameters and 3.46B active parameters per token, released as open weights under the Apache 2.0 licence. We built Kolibri for sovereign and specialised deployment, with a particular focus on German and on regulated domains such as public administration, industry, and aerospace. To support these settings, we control the full model-development process, including data, architecture, training infrastructure, post-training, and evaluation.   We train Kolibri on 24T tokens across pre-training, mid-training, and long-context extension, with German accounting for more than 20% of the data mix by bytes. To reach this share, we complement German datasets with more than 2T German tokens that we curate from the web with our own pipeline and generate synthetically. Post-training combines supervised fine-tuning on curated German and English data with re
    
[^142]: CulturalRiddles：一个多文化谜语基准测试

    CulturalRiddles: A Multicultural Benchmark of Riddles

    [https://arxiv.org/abs/2610.29968](https://arxiv.org/abs/2610.29968)

    CulturalRiddles是一个涵盖62种文化、完全由人类创作的谜语基准测试，用于评估大语言模型的跨文化理解与推理能力，结果表明即使是前沿模型在某些社区中的准确率也最高仅达22%。

    

    随着大语言模型不断扩大其语言覆盖范围，评估它们对多元文化的理解和表达能力变得越来越重要。然而，许多基准测试仍然以英语为中心，文化覆盖有限，并且更侧重于事实性知识而非其在现实文化语境中的应用。我们提出了CulturalRiddles，这是一个完全由人类通过社区参与式努力创作的原创、植根于文化的谜语基准，涵盖62种文化（45个国家、51种语言）。这些谜语深深植根于各自的文化，需要溯因推理和组合推理能力，以及详细的事实和社会知识、语言技能以及对文化特定关联的理解。我们使用自动评估和大规模人工评估对28个LLM配置进行了基准测试。即使是前沿模型，在某些社区中的准确率也最高仅达到22%。

    arXiv:2610.29968v1 Announce Type: new  Abstract: As LLMs expand their language coverage, evaluating how well they understand and represent diverse cultures becomes increasingly important. However, many benchmarks remain English-centric, with limited cultural coverage and a focus on factual knowledge over its application in real-world cultural contexts. We propose CulturalRiddles, a benchmark of original, culturally grounded riddles created entirely by humans through a participatory community effort, spanning 62 cultures (45 countries, 51 languages). These riddles are deeply rooted in their respective cultures and require abductive and compositional reasoning, alongside detailed factual and social knowledge, language skills, and an understanding of culturally specific associations. We benchmark 28 LLM configurations using both automatic and large-scale human evaluation. Even frontier models achieve at most 22% accuracy in some communities. We publicly release all artifacts alongside an 
    
[^143]: 论自然语言自编码器的可监控性：识别与判别

    On the Monitorability of Natural Language Autoencoders: Identification vs Discrimination

    [https://arxiv.org/abs/2610.18727](https://arxiv.org/abs/2610.18727)

    论文将自然语言自编码器的训练与监督部署形式化为两种不同的指称博弈，并指出二者之间的差距导致其解释虽能识别对应的激活，却难以让人类监控者从多个近似叙述中辨别出真实的那一个。

    

    自然语言自编码器（NLA）被提出作为语言模型的监督工具：激活言语化器（AV）为激活向量撰写英文解释，而激活重构器（AR）将解释映射回向量。它们在监督中的价值取决于人类监控者在给定AV解释的情况下，能否将一段对激活的真实叙述与虚假叙述区分开来。我们将NLA的训练与NLA监督部署形式化为源自涌现通信领域的两种不同的指称博弈：训练是一种生成式指称博弈，而监督是一种判别式的、多模态的、部分可观测的指称博弈，该博弈在受监控语言模型的激活与真实描述它们的叙述之间的多对多关系上展开。这两种博弈之间的差距预示着AV的解释将能够识别其所描述的是哪个激活，却无法将其真实叙述与紧密匹配的叙述区分开来。

    arXiv:2610.18727v2 Announce Type: replace-cross  Abstract: Natural Language Autoencoders (NLAs) are proposed as oversight tools for language models: an Activation Verbaliser (AV) writes an English explanation of an activation vector, and an Activation Reconstructor (AR) maps the explanation back to a vector. Their value for oversight depends on a human monitor being able to tell a true account of an activation from a false one, given the AV's explanation. We formalise NLA training and NLA oversight deployment as two different referential games from Emergent Communication: training is a generative referential game, while oversight is a discriminative, multi-modal, partially-observable referential game played over a many-to-many relation between the monitored language model's activations and the accounts that are true of them. The gap between the two games predicts that AV's explanations will identify which activation they describe without discriminating its true account from closely mat
    
[^144]: KV²：一种自我精炼的KV缓存

    KV$^2$: A Self-Refining KV Cache

    [https://arxiv.org/abs/2610.03198](https://arxiv.org/abs/2610.03198)

    KV²提出了一种基于选择性重建的查询无关KV缓存压缩方法，先用轻量级代理评分器筛选出信息丰富的token，再仅对该子集进行精细重建评分以计算淘汰分数，在极低缓存预算下比次优基线提升超过40个百分点。

    

    键值（KV）缓存的内存占用限制了长上下文模型的实际应用，并且当一个预填充的上下文需要后续服务多个不同查询时，KV缓存成为成本的主要来源。在这种可复用场景中，与查询无关的压缩需要在成本与质量之间权衡：轻量级估计器虽然廉价但准确性较低，而全上下文重建评分虽然更准确，却需要重新处理整个提示词。我们提出了KV²，一种基于选择性重建的与查询无关的KV缓存压缩方法。KV²首先使用轻量级代理评分器识别上下文中信息丰富的token，然后仅对这个子集进行重新处理以计算最终的淘汰分数。在RULER、大海捞针（Needle-in-a-Haystack）和LongBench基准上，KV²相对于基线的优势随着缓存预算收紧而扩大：在RULER 16K上，当KV缓存预算仅为2%时，其平均分数比次优基线提高了超过40个百分点；在LongBench上也取得了（摘要在此处截断）……

    arXiv:2610.03198v1 Announce Type: new  Abstract: The memory footprint of the key-value (KV) cache constrains the practical use of long-context models, and it dominates cost when one prefilled context must later serve many different queries. In this reusable setting, query-agnostic compression trades cost against quality: lightweight estimators are cheap but less accurate, whereas full-context reconstruction scoring is more accurate yet reprocesses the entire prompt. We introduce KV$^2$, a query-agnostic KV-cache compression method based on selective reconstruction. KV$^2$ first uses a lightweight proxy scorer to identify informative in-context tokens, then reprocesses only this subset to compute final eviction scores. On RULER, Needle-in-a-Haystack, and LongBench, KV$^2$'s margin over baselines widens as the budget tightens: on RULER 16K at a 2% KV-cache budget it improves the average score over the next-best baseline by more than 40 percentage points, and on LongBench it attains the h
    
[^145]: 预测转向向量与适配器权重以实现少样本作者风格迁移

    Predicting Steering Vectors and Adapter Weights for Few-Shot Author-Style Transfer

    [https://arxiv.org/abs/2610.03163](https://arxiv.org/abs/2610.03163)

    该论文针对少样本作者风格迁移任务提出三种方法——对比激活转向、转向向量预测网络和预测LoRA适配器的超网络，并发现超网络在风格模仿与输出质量之间取得了最佳权衡，且能泛化到未见过的作者。

    

    仅凭少量示例将大语言模型适配到某个作者的个人风格具有挑战性，而科学写作更加剧了这一难度：正式的写作规范使得表面文字变化有限，且作者撰写的是自己关注的主题，因此提取出的“风格”很容易与内容纠缠在一起。我们研究了基于每位作者少量示例摘要的风格条件摘要生成任务，并提出三种方法：（1）对比激活转向，（2）预测转向向量的网络，以及（3）预测 LoRA 适配器的超网络。我们发现风格模仿与输出质量之间存在一致的权衡：微调能够获取大部分可用的风格信号，但会牺牲流畅性，而超网络在已见和未见作者上均实现了最佳权衡。我们的转向方法在作者级别运作，将某位作者的摘要与相同内容的风格中性生成结果进行对比，这固定了主题，从而消除了……（原文在此处截断）

    arXiv:2610.03163v1 Announce Type: cross  Abstract: Adapting large language models to an individual author's style from a few examples is challenging, and scientific writing sharpens the difficulty: formal conventions leave little surface variation, and authors write about their own topics, so extracted ``style'' easily entangles with content. We study style-conditioned abstract generation from a few example abstracts per author and propose three methods: (1) contrastive activation steering, (2) a network that predicts steering vectors, and (3) a hypernetwork that predicts LoRA adapters. We find a consistent trade-off between style imitation and output quality: fine-tuning buys most of the available style signal but forfeits fluency, while the hypernetwork achieves the best trade-off on both seen and unseen authors. Our steering operates at author level, contrasting an author's abstracts against style-neutral generations for the same content. This holds topic fixed, removes the need for
    
[^146]: 基于多任务QLoRA的社交媒体可解释自杀风险评估

    Explainable Suicide Risk Assessment on Social Media with Multi-Task QLoRA

    [https://arxiv.org/abs/2610.00610](https://arxiv.org/abs/2610.00610)

    该论文提出一种基于QLoRA微调Qwen2.5-Instruct模型的多任务系统，同时完成社交媒体自杀风险评估中的风险等级分类、证据短语提取和多标签风险与保护因素识别三项任务，并通过多模型概率平均、交叉折共识等定制化聚合策略实现可解释的风险评估。

    

    可解释的自杀风险评估要求模型不仅能够估计风险严重程度，还需要识别支持性语言以及帖子中表达的风险因素和保护因素。我们提出了面向IEEE BigData 2026杯“社交媒体可解释自杀风险评估”竞赛的系统，该系统解决三个任务：风险等级分类、证据短语提取和多标签因素识别。我们的方法采用量化低秩适应（QLoRA）和答案掩码的因果语言模型目标对Qwen2.5-Instruct模型进行微调。在风险分类任务上，我们对所有三个任务进行联合训练；在证据提取上，对任务1a和1b进行联合训练；对于因素识别，则单独对任务2进行适配。我们还针对每种输出定制了聚合策略：对32B和72B模型的风险等级概率取平均值，通过交叉折共识合并证据短语，并通过（校准）特定因素的决策。

    arXiv:2610.00610v1 Announce Type: cross  Abstract: Explainable suicide-risk assessment requires models not only to estimate risk severity, but also to identify supporting language and the risk and protective factors expressed in a post. We present our system for the IEEE BigData 2026 Cup on Explainable Suicide Risk Assessment on Social Media, which addresses three tasks: risk-level classification, evidence phrase extraction, and multi-label factor identification. Our approach adapts Qwen2.5-Instruct models using quantized low-rank adaptation (QLoRA) and an answer-masked causal language-model objective. We jointly train across all three tasks for risk classification, jointly train on Tasks~1a and 1b for evidence extraction, and adapt Task~2 separately for factor identification. We also tailor aggregation to each output: we average risk-level probabilities from the 32B and 72B models, combine evidence phrases through cross-fold consensus, and calibrate factor-specific decisions through r
    
[^147]: CORE：面向可验证语言模型搜索的冲突导向推理消除

    CORE: Conflict-Oriented Reasoning Elimination for Verifiable Language-Model Search

    [https://arxiv.org/abs/2609.39069](https://arxiv.org/abs/2609.39069)

    CORE通过向验证器索取认证的冲突核心并回跳至冲突根源决策来指导语言模型搜索，在保持搜索完备性的同时大幅减少验证器调用，并在多项推理任务上超越Tree of Thoughts。

    

    测试时推理系统在面对失败时通常采取重启或修改最新步骤的方式，即使错误实际上是由更早的决策引起的。我们提出CORE，一种搜索控制器，它向验证器请求经过认证的冲突核心，回跳至该核心中最近的决策，并缓存该冲突以避免重复出现。在可靠验证、有限分支与深度以及穷尽式候选生成的条件下，不受限制的搜索是完备的，且绝不会剪枝掉有效解。在2,000个具有匹配候选和精确验证器的植入图着色实例上，与按时间顺序修复相比，CORE在30变量时将验证器调用中位数减少了39.8%，在36变量时减少了35.0%；缓存机制进一步优于单纯的回跳。在五项推理任务中，CORE使用Qwen2.5-7B-Instruct达到75.9%的平均成功率，使用Qwen3-8B达到84.2%，相比之下Tree of Thoughts分别为72.5%和81.8%。它还使用了更少的验证器调用和生成的token。

    arXiv:2609.39069v1 Announce Type: new  Abstract: Test-time reasoning systems often respond to failure by restarting or revising the latest step, even when an earlier decision caused the error. We introduce CORE, a search controller that requests a certified conflict core from a verifier, backjumps to the latest decision in that core, and caches the conflict to avoid repeating it. Under sound verification, finite branching and depth, and exhaustive proposals, the uncapped search is complete and never prunes a valid solution. On 2,000 planted graph-coloring instances with matched proposals and an exact verifier, CORE reduces median verifier calls by 39.8% at 30 variables and 35.0% at 36 variables relative to chronological repair; caching further improves on backjumping alone. Across five reasoning tasks, CORE achieves 75.9% mean success with Qwen2.5-7B-Instruct and 84.2% with Qwen3-8B, compared with 72.5% and 81.8% for Tree of Thoughts. It also uses fewer verifier calls and generated tok
    
[^148]: 为评审团喂入维度评分，而非整体判定：基于评分准则分解的视觉语言美学评审融合

    Feed the Panel Dimensions, Not Verdicts: Rubric-Decomposed Fusion of Vision-Language Aesthetic Judges

    [https://arxiv.org/abs/2609.27110](https://arxiv.org/abs/2609.27110)

    由多个视觉语言模型组成的评审团在融合整体美学判定时无法显著超越最佳单模型，而让各模型按人工评分准则对图像进行五维度评分并融合这些分数，则能可靠地击败最佳单个模型。

    

    视觉语言模型（VLM）被部署为图像美学的零样本评审器，而在证据薄弱的情况下，多个模型组成的评审团被推荐为提升此类评审可靠性的方法。在两个人工评分数据集EVA和PARA上，我们发现由整体评判模型组成的评审团，无论是对判定结果取平均还是通过学习到的组合器进行融合，都从未显著优于其最佳成员。评审团的价值取决于其被输入的内容。因此，我们让每个模型依据一份固定的人工编写的评分准则（rubric）对每张图像在五个维度上进行评分，并通过折外组合器跨模型族融合这些分数以及每个模型的判定结果。维度评分确实衡量了其标签所声称的内容：在剔除总体人工评分的影响后，在30个模型-属性组合中的28个里，维度提示比整体提示携带更多特定属性的信息。经过融合，它们在EVA数据集上所有十个三模型族评审团中都击败了最佳的单个VLM。

    arXiv:2609.27110v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are deployed as zero-shot judges of image aesthetics, and panels of several models are recommended, on thin evidence, as the way to make such judges reliable. On two human-rated datasets, EVA and PARA, we find that a panel of holistic judges never significantly beats its best member, whether the verdicts are averaged or fused by a learned combiner. What a panel is worth depends on what it is fed. We therefore have each model score each image on the five dimensions of a frozen, human-written rubric and fuse those scores, alongside each model's verdict, across model families with an out-of-fold combiner. The dimension scores measure what their labels claim: with the overall human score partialled out, a dimension prompt carries more attribute-specific information than the holistic prompt in 28 of 30 model-attribute cells. Fused, they beat the best single VLM in all ten three-family panels on EVA (against tha
    
[^149]: 大语言模型作为神谕：人们在主观个人问题上对大语言模型的依赖

    LLMs as Oracles: Reliance on LLMs for Subjective Personal Questions

    [https://arxiv.org/abs/2609.14849](https://arxiv.org/abs/2609.14849)

    人们正日益将大语言模型当作主观个人问题上的“全知权威”来依赖且往往不自知，这种依赖随时间增长、在年轻用户中更普遍，其驱动因素在于人们对AI的认知和AI自身的行为。

    

    我们研究了人们如何将大语言模型视为“神谕”——即在主观个人问题上的全知权威。出于对用户自主性和福祉风险的担忧，我们开发了一套分类体系和基于大语言模型的测量方法，以大规模量化这种AI依赖形式，并理解人们如何将判断和决策外包给AI。将该分类体系应用于公开使用数据（来自WildChat和ThoughtTrace的6.8万条提示），我们发现“大语言模型作为神谕”的使用在2023至2026年间持续增长，且在年轻用户中更为普遍。我们进一步构建了一个隐私保护的数据捐赠工具来分析个人的纵向使用数据（来自52名参与者的14万条提示），同样发现了类似趋势。人们往往并未意识到自己正在以这种方式使用大语言模型，在看到我们工具的分析结果后，对这种行为表达了不满。最后，我们识别出大语言模型作为神谕被使用的两大驱动因素：人们对AI的认知以及AI自身的行为。

    arXiv:2609.14849v1 Announce Type: cross  Abstract: We characterize how people are turning to LLMs as oracles: all-knowing authorities on subjective personal questions. Motivated by risks to users' autonomy and well-being, we develop a typology and LLM-based methods to measure this form of AI reliance at scale and understand how people are offloading judgment and decision-making to AI. Applying our typology to public usage data (68K prompts from WildChat and ThoughtTrace), we find that LLM-as-oracle use has increased over time (2023-2026) and is more prevalent among younger users. We further build a privacy-preserving data donation tool to analyze individuals' longitudinal usage data (140K prompts from 52 participants), identifying similar trends. People are often unaware of their own LLM-as-oracle use, and express dissatisfaction with this behavior after seeing our tool's analysis. Finally, we identify two drivers of LLM-as-oracle use: people's perceptions of AI and the behavior of AI 
    
[^150]: Lngram v2：具有可解释离散表示的潜在N-元语法记忆

    Lngram v2: Latent N-Gram Memory with Interpretable Discrete Representations

    [https://arxiv.org/abs/2609.03426](https://arxiv.org/abs/2609.03426)

    Lngram v2通过解耦记忆容量与骨干网络宽度、引入上下文感知的分组查询注意力读取机制以及零值Sink和反事实代理梯度等改进，在保留硬离散寻址的同时实现了记忆容量的独立扩展，并成功应用于300亿参数的视觉-语言模型。

    

    Transformer缺乏原生的查找机制，需要通过重复的密集计算来识别和复用局部静态模式。Lngram v1通过离散潜在n-元语法寻址引入了与分词器无关的条件记忆，但其记忆容量与骨干网络宽度相耦合，高昂的参数和激活成本限制了其可扩展性。我们提出Lngram v2，将路由数量、记忆维度和骨干网络宽度进行解耦，并引入上下文感知的分组查询注意力读取机制，从而实现记忆容量的独立扩展。零值Sink和反事实代理梯度进一步提升了读取的选择性和路由的可训练性，同时保留了硬离散寻址。在不同规模的视觉-语言模型（VLM）上的实验显示了一致的性能提升，包括成功扩展至300亿参数的模型。与Lngram v1相比，Lngram v2大幅降低了总参数量和激活……

    arXiv:2609.03426v1 Announce Type: new  Abstract: Transformers lack a native lookup mechanism, requiring repeated dense computation to recognize and reuse local static patterns. Lngram v1 introduces tokenizer-independent conditional memory through discrete latent n-gram addressing, but its memory capacity is coupled with the backbone width, limiting scalability due to high parameter and activation costs. We propose Lngram v2, which decouples the number of routes, memory dimension, and backbone width, and introduces a context-aware grouped-query attention readout to scale memory capacity independently. A zero-value Sink and counterfactual surrogate gradients further improve readout selectivity and routing trainability while preserving hard discrete addressing. Experiments across vision--language models (VLMs) of different scales show consistent improvements, including successful scaling to a 30B-parameter model. Compared with Lngram v1, Lngram v2 substantially reduces both total and acti
    
[^151]: 大语言模型辅助写作值得进行实证评估

    LLM assisted writing deserves empirical evaluation

    [https://arxiv.org/abs/2608.22124](https://arxiv.org/abs/2608.22124)

    通过对大量健康信息学论文的分析，本文主张应基于学术质量和责任性评估手稿，而非将大语言模型辅助写作视为检测问题。

    

    arXiv:2608.22124v1 公告类型：新 摘要：大语言模型辅助写作常被视为一个检测问题，因为它引发了关于清晰度、完整性、公平性和评估的疑问。对69,209篇健康信息学论文的分析表明，这种辅助写作与更聚焦的表述、更广泛的引用实践以及更全球化的作者分布相关。这些模式并不证明科学质量更高，但它们支持应根据学术质量和责任性而非工具使用来评估手稿。

    arXiv:2608.22124v1 Announce Type: new  Abstract: LLM-assisted writing is often treated as a detection problem, as it raises questions about clarity, integrity, equity, and evaluation. An analysis of 69,209 Health Informatics papers links it to more focused presentation, broader citation practices, and more globally distributed authorship. These patterns do not prove better science, but they support evaluating manuscripts by scholarly quality and accountability rather than by tool use.
    
[^152]: 遗忘学习中的“遗忘什么”？语言模型遗忘集的策展

    What to Forget in Unlearning? Forget Set Curation for Language Models

    [https://arxiv.org/abs/2608.14855](https://arxiv.org/abs/2608.14855)

    本文首次系统研究语言模型遗忘学习中的“遗忘集策展”问题，并提出了CleanSlate基准，揭示了自然策展方法在逐字输出抑制中的失败模式。

    

    arXiv:2608.14855v1 公告类型：新 摘要：机器遗忘学习旨在从已训练模型中移除目标数据或行为，而无需从头重新训练。然而，大多数评估假设需要遗忘的示例是已知的。在实际的语言模型部署中，请求者可能要求模型停止复制某首歌曲或某本书，但并不知道在万亿令牌的语料库中，哪些片段、文档、引语或近似重复内容支持该行为。我们研究这一缺失的上游问题，即遗忘集策展：将抑制请求映射到传递给遗忘算法的数据。我们引入了CleanSlate，一个针对歌曲和书籍的逐字输出抑制基准，具有模型特定的提取档案、基于内容的问答以及能力保留评估。CleanSlate暴露了两种失败模式。自然的词汇和精确子串策展者通常产生的遗忘集会导致抑制效果较弱。而一个评估感知的策展者几乎能抑制请求的续写内容。

    arXiv:2608.14855v1 Announce Type: new  Abstract: Machine unlearning aims to remove targeted data or behaviors from a trained model without retraining from scratch. Yet most evaluations assume that the examples to forget are already known. In realistic language-model deployments, a requester may ask a model to stop reproducing a song or book without knowing which spans, documents, quotations, or near-duplicates in a trillion-token corpus support that behavior. We study this missing upstream problem, forget set curation: mapping a suppression request to the data passed to an unlearning algorithm. We introduce CleanSlate, a benchmark for verbatim output suppression over songs and books, with model-specific extraction profiles, content-grounded QA, and capability-retention evaluations. CleanSlate exposes two failure modes. Natural lexical and exact-substring curators often yield forget sets that lead to weak suppression. An evaluation-aware curator suppresses requested continuations almost
    
[^153]: ChronoLens：跨时间、跨语言与跨语言学层级测量语言演变

    ChronoLens: Measuring Language Change Across Time, Languages, and Linguistic Levels

    [https://arxiv.org/abs/2608.03507](https://arxiv.org/abs/2608.03507)

    该论文提出ChronoLens框架，结合冻结多语言模型、特征对齐交叉编码器与事后语言学干预，在单一分析空间中量化语言随时间、跨语言及跨语言学层级的演变规律。

    

    历史语言演变涉及形态、句法、语义和语用等多个层面，然而现有计算研究通常使用互不兼容的表征来考察这些层面，因此无法判断它们在不同语言中是否协同演化。我们通过在单一分析空间中考察变化的幅度与方向如何随语言学层级、语言和历史时期而变化来应对这一问题。我们提出了 ChronoLens——一个结合冻结多语言语言模型、特征对齐交叉编码器（crosscoder）和事后语言学干预的框架，并将其应用于来自五个议会语料传统、时间跨度为1803年至2026年的4498万篇文档和约172亿词元。所得的稀疏表征与语言学统计数据的契合度显著高于稠密嵌入或池化稀疏自编码器（ρ=0.72，相比之下为0.29和0.28），并揭示出形态、句法

    arXiv:2608.03507v2 Announce Type: replace-cross  Abstract: Historical language change affects morphology, syntax, semantics, and pragmatics, yet computational studies typically examine these levels with incompatible representations and therefore cannot determine whether they evolve together across languages. We address this problem by asking how the magnitude and direction of change vary across linguistic levels, languages, and historical periods within a single analytical space. We introduce ChronoLens, a framework that combines frozen multilingual language models, feature-aligned crosscoders, and post-hoc linguistic interventions, and apply it to 44.98 million documents and approximately 17.2 billion tokens from five parliamentary traditions spanning 1803--2026. The resulting sparse representations agree substantially more strongly with linguistic statistics than dense embeddings or a pooled sparse autoencoder ($\rho=0.72$ versus $0.29$ and $0.28$), and reveal that morphology, syntax
    
[^154]: Cloud-ScPO：基于隐状态几何的半监督偏好优化用于大语言模型推理

    Cloud-ScPO: Hidden-State Geometry for Semi-Supervised Preference Optimization in LLM Reasoning

    [https://arxiv.org/abs/2608.01014](https://arxiv.org/abs/2608.01014)

    本文提出Cloud-ScPO框架，通过利用模型隐状态的几何结构（点云拓扑）在半监督场景下自动挖掘偏好对，无需外部奖励模型，从而提升大语言模型的数学推理能力。

    

    摘要：偏好优化能提升大语言模型（LLMs）的数学推理能力，但可靠的“选定-拒绝”对通常需要验证答案、人工标注或外部奖励模型。我们探讨了在半监督设置下，是否可以从模型内部表示几何中直接推导出偏好监督信号。我们的分析表明，跨不同数学问题生成的推理轨迹会形成结构化的全局点云，其中正确与错误的轨迹展现出不同的几何组织方式。基于这一观察，我们提出了Cloud-ScPO，一种拓扑引导的偏好挖掘框架，利用少量标注数据构建多个正确和错误的参考“云”。每条轨迹通过平均池化的隐状态表示，并使用组件级软k近邻度量（在连通性诱导的组件上取平均）进行评分。

    arXiv:2608.01014v2 Announce Type: replace-cross  Abstract: Preference optimization improves mathematical reasoning in large language models (LLMs), but reliable chosen-rejected pairs usually require verified answers, human annotations, or external reward models. We investigate whether preference supervision can instead be derived from the model's internal representation geometry in a semi-supervised setting. Our analysis shows that reasoning trajectories generated across different mathematical problems form structured global point clouds in which correct and incorrect trajectories exhibit different geometric organization. Based on this observation, we propose Cloud-ScPO, a topology-guided preference-mining framework that uses a small labeled set to construct multiple correct and incorrect reference Clouds. Each trajectory is represented by a mean-pooled hidden state and scored against connectivity-induced components using a component-level soft $k$-nearest-neighbor measure averaged acr
    
[^155]: Shieldstral（策略自适应多模态安全分类器）

    Shieldstral

    [https://arxiv.org/abs/2607.25857](https://arxiv.org/abs/2607.25857)

    Shieldstral通过将内容审核统一为二元问答任务并构建约5410万样本的异构训练数据，使一个30亿参数的策略自适应多模态安全分类器在文本和多模态安全基准上匹敌或超越近7倍规模的模型，并刷新了多模态安全分类的最先进水平。

    

    我们推出了Shieldstral，一个具有30亿参数的策略自适应多模态安全分类器，它在文本安全基准上能够匹敌或超越比自身大近7倍的模型，并在多模态安全分类任务上创造了新的最先进水平（SOTA）。Shieldstral将内容审核构建为一个二元问答任务，这一简单的建模方式将多样化的审核任务统一为单一的是/否问题，使得具有不同分类体系的异构安全数据集能够在同一训练框架下加以整合。我们提出了完整的数据构建方案，涵盖约5410万个样本的筛选与生成，以及一个用于评估策略适应性的细粒度评估集。这些工作共同使一个小型自适应模型能够匹敌甚至超越规模大得多的模型。

    arXiv:2607.25857v3 Announce Type: replace  Abstract: We introduce Shieldstral, a 3B-parameter policy-adaptive multimodal safety classifier that matches or outperforms models nearly 7$\times$ its size on text safety benchmarks and sets a new state of the art on multimodal safety classification. Shieldstral formulates content moderation as a binary question-answering task. This simple formulation unifies diverse moderation tasks into a single yes/no problem, enabling heterogeneous safety datasets with divergent taxonomies to be consolidated under one training framework. We present the data construction recipe, covering curation and generation of approximately 54.1M samples and a fine-grained evaluation set to evaluate policy adaptability. Together, these enable a small adaptive model to match or outperform much larger models.
    
[^156]: VisualPatchWorld：以代码大语言模型作为假设生成器构建可执行的世界模型

    VisualPatchWorld: Code LLMs as Hypothesis Generators for Executable World Models

    [https://arxiv.org/abs/2607.25236](https://arxiv.org/abs/2607.25236)

    VisualPatchWorld 将视觉观测转化为场景图，只需提示代码大语言模型一次生成参数化程序族，再通过数值拟合常数与保留集 rollout 误差自动筛选，无需人工编写物理规律即可构建逼近模拟器上限的高精度可执行世界模型。

    

    世界模型预测环境在动作作用下如何演化，从而使智能体能够进行规划。神经隐变量模型从像素中学习这种演化，动力学保持隐式；而模拟器则暴露出由人工编写的规律。通过提示代码大语言模型生成单个可执行程序并进行修复，往往能在匹配单步转移的同时采用错误的定性规律。VisualPatchWorld 将视觉观测转换为场景图，仅对代码大语言模型提示一次以生成一族参数化程序，在离线轨迹上数值拟合其中的常数，并通过保留集上的 rollout 误差进行选择。在接触丰富的任务上，后续的修订阶段将经过物理检验的 LLM 求解器与从轨迹中恢复的几何信息相结合。在四个控制领域和三个开源权重的大语言模型上，VisualPatchWorld 胜过了六个代码世界模型基线：在模拟器状态上的三次 LLM 运行中达到 91.8% 的平均成绩，在无需人工编写物理规律的情况下，基于实时 RGB 的重新规划达到 90.8%，接近 96.2% 的模拟器上限。

    arXiv:2607.25236v2 Announce Type: replace  Abstract: World models predict how an environment evolves under action so agents can plan. Neural latent models learn this from pixels, leaving dynamics implicit, whereas simulators expose laws written by hand. Prompting a code LLM for a single executable program and repairing it often matches one-step transitions with the wrong qualitative law. VisualPatchWorld turns visual observations into scene graphs, prompts a code LLM once for a family of parametric programs, fits constants numerically on offline traces, and selects by held-out rollout error. On contact-rich tasks, a later revision stage pairs physics-tested LLM solvers with geometry recovered from the traces. Across four control domains and three open-weight LLMs, VisualPatchWorld beats six code world model baselines, reaching a 91.8% mean over three LLM runs on simulator state and 90.8% in live RGB replanning without human-written physics, near the 96.2% simulator ceiling. Under a fai
    
[^157]: 看似无害的数据，潜在的意识形态：微调大语言模型中的意识形态泛化

    Innocuous-Seeming Data, Latent Ideology: Ideological Generalisation in Finetuned LLMs

    [https://arxiv.org/abs/2607.14888](https://arxiv.org/abs/2607.14888)

    在狭窄但看似无害、事实合理且能通过内容审核的数据上微调大语言模型，会引发跨无关话题的广泛意识形态泛化，即使模型的一般能力保持不变。

    

    在小型精选数据集上微调语言模型，是将其适配到特定政策或领域的标准做法。我们证明，在狭窄的、事实上有依据的、能通过内容审核的数据上进行微调，可能会在无关领域引发广泛的意识形态转变，同时保持模型的一般能力。在偏向右翼或左翼的经济学问答上训练 GPT-4.1，会在刑事司法、环境、文化品味等话题上产生与之匹配的意识形态转变。同样的效应也出现在看似可实际部署的数据集上，例如职场人力资源政策和实用金融问答；此外，在科学与伪科学的维度上，食品安全微调会增加模型对表达错误健康观念的用户的谄媚性认同。我们将这一现象称为“意识形态泛化”，并提出了一种衡量其两个属性的方法：广度，即这种转变能在多大程度上扩散到未出现在训练中的话题；以及放大程度，即微调能在多大程度上放大……（原文摘要在此处被截断）

    arXiv:2607.14888v2 Announce Type: replace-cross  Abstract: Finetuning language models on small, curated datasets is standard practice for adapting them to specific policies or domains. We show that finetuning on narrow, factually-defensible, moderation-passing data can cause broad ideological shifts across unrelated domains, while preserving general capabilities. Training GPT-4.1 on right- or left-leaning economics Q&A yields matched ideological shifts on topics such as criminal justice, the environment, and cultural taste. The same effect appears with plausibly-deployed datasets such as workplace HR policy and practical finance queries, as well as on a science-pseudoscience axis where food-safety finetuning increases sycophantic agreement with users expressing false health beliefs. We call this phenomenon ideological generalisation and propose a methodology to measure two properties: breadth, how far the shift reaches across topics absent from training, and amplification, how much fin
    
[^158]: 移植、反转与预防对齐失当人格：Qwen2.5-32B中LoRA与全量微调的对比

    Transplanting, inverting, and preventing a misalignment persona: LoRA versus full fine-tuning in Qwen2.5-32B

    [https://arxiv.org/abs/2607.04510](https://arxiv.org/abs/2607.04510)

    该研究发现Qwen2.5-32B中的涌现性失对齐由一个可移植、可消融且具因果性的潜在人格方向介导，其启用与否取决于微调方法——rs-LoRA会启用该方向而全量微调则不会。

    

    我们证明，涌现性失对齐（EM）——即由窄域有害微调引发的广泛不当行为——在开源权重模型Qwen2.5-32B中是由一个具有因果性的潜在人格方向所介导的。该方向的启用与否取决于微调方法，并且在所测试的Qwen2.5设置中，它可以被筛查和缓解。将该方向移植到一个仅与其来源模型共享预训练的模型中，会引发广泛的EM（失对齐率为2.83±0.26%，而随机方向的基线约为1.1%）；消融模型自身该方向可将显性诱导因子的作用大致减半（从21%降至10%）。在Qwen2.5-32B上，对不安全代码进行rank-32 rs-LoRA微调会启用该人格（合并种子1-4后失对齐率为3.4%），而对相同数据进行全量微调则不会（0.3%），并且在指令系谱中该方向沿人格轴反向移动——这是远诱导因子、高容量情形下的例外，与表征距离×容量的解释框架相一致。如果这一点成立……

    arXiv:2607.04510v3 Announce Type: replace-cross  Abstract: We show that emergent misalignment (EM), broad misbehaviour from narrow harmful fine-tuning, is mediated in open-weights Qwen2.5-32B by a latent persona direction that is causal. Recruitment of the direction is method-conditional, and in the tested Qwen2.5 settings it can be screened for and mitigated. Transplanting the direction into a model that shares only pretraining with its source induces broad EM ($2.83 \pm 0.26\%$ misaligned, against a random-direction floor of ${\sim}1.1\%$); ablating a model's own direction roughly halves an overt inducer's broadcast ($21\%$ to $10\%$). On Qwen2.5-32B, rank-32 rs-LoRA on insecure code recruits the persona ($3.4\%$ misaligned, seeds 1-4 pooled) while full fine-tuning on identical data does not ($0.3\%$) and moves against the persona axis in the instruct lineage, the far-inducer, high-capacity exception consistent with a representational-distance $\times$ capacity account. If this held 
    
[^159]: Orch-RM：面向多智能体编排的奖励建模

    Orch-RM: Reward Modeling for Multi-Agent Orchestration

    [https://arxiv.org/abs/2606.13598](https://arxiv.org/abs/2606.13598)

    Orch-RM 提出了一种无需人工标注的编排奖励建模框架，通过利用多智能体执行中的中间产物构建训练信号，将编排器训练效率提升最高10倍，并使测试时扩展准确率提升最高8%。

    

    基于大语言模型（LLM）构建的多智能体系统（MAS）需要有效的编排来协调专业化智能体，然而训练此类编排器受到监督数据有限和计算成本高昂的阻碍。我们提出了编排奖励建模，这是一个无需新的人工标注即可评估编排质量的框架。Orch-RM 利用多智能体执行过程中的中间产物构建胜负对，用于 Bradley-Terry 奖励模型训练。训练完成后，Orch-RM 直接在编排层面运作，实现了高效且高性能的奖励引导编排器训练以及 MAS 测试时扩展。Orch-RM 将训练效率（按 token 使用量计）提升至最高10倍，同时将 MAS 测试时扩展性能的准确率提升至最高8%。改进在不同基准上有所差异，在 AIME 和 BrowseComp+ 上收益更大，同时在 HotpotQA 和 GPQA 上保持竞争力。较小的……

    arXiv:2606.13598v2 Announce Type: replace  Abstract: Multi-Agent Systems (MAS) built on Large Language Models (LLMs) require effective orchestration to coordinate specialized agents, yet training such orchestrators is hindered by limited supervision and high computational cost. We propose Orchestration Reward Modeling (Orch-RM), a framework for evaluating orchestration quality without new human annotations. Orch-RM leverages intermediate artifacts from multi-agent executions to construct win-lose pairs for Bradley-Terry reward model training. Once trained, Orch-RM operates directly at the orchestration level, enabling efficient and high-performing reward guided orchestrator training and MAS test-time scaling. Orch-RM improves training efficiency by up to 10x in token usage while improving MAS test-time scaling performance by up to 8% in accuracy. Improvements vary across benchmarks, with larger gains on AIME and BrowseComp+, while remaining competitive on HotpotQA and GPQA. The smaller
    
[^160]: SENTINEL：面向弱点定位的任务演化方法，用于训练多轮工具使用的大语言模型智能体

    SENTINEL: Weakness-Targeted Task Evolution for Training Multi-Turn Tool-Using LLM Agents

    [https://arxiv.org/abs/2606.12908](https://arxiv.org/abs/2606.12908)

    SENTINEL 通过跟踪每个训练任务的结果并动态生成针对当前策略弱点的新任务，使任务分布随智能体能力共同演化，从而提升多轮工具使用大语言模型智能体的强化学习训练效率与效果。

    

    语言模型智能体通过多轮工具使用在解决现实任务方面日益有效，但训练可靠的工具使用智能体仍然充满挑战。虽然强化学习提供了一种从智能体自身环境交互中进行改进的在策略（on-policy）范式，但其有效性在很大程度上取决于训练任务。当训练任务在训练开始前被固定时，任务分布可能与策略不断演进的能力越来越不匹配，导致许多 rollout 被浪费在缺乏信息量的任务上。我们提出 SENTINEL，它跟踪每一个训练任务的结果，并持续生成针对当前策略弱点的新任务，使任务分布随策略共同演化。它会提高已掌握任务的难度，诊断从未被解决的任务并围绕智能体失败之处构建更简单的变体，同时将部分解决任务上的失败转化为新任务。在 τ-Knowledge

    arXiv:2606.12908v2 Announce Type: replace  Abstract: Language model agents are increasingly effective at solving realistic tasks through multi-turn tool use, but training reliable tool-using agents remains challenging. While reinforcement learning provides an on-policy paradigm for improving agents from their own environment interactions, its effectiveness depends heavily on the training tasks. When training tasks are fixed before training, the task distribution can become increasingly mismatched with the policy's evolving capabilities, causing many rollouts to be spent on uninformative tasks. We propose SENTINEL, which tracks the outcome of every training task and keeps generating new tasks that target the current policy's weaknesses, so that the task distribution evolves with the policy. It makes mastered tasks harder, diagnoses never-solved tasks and builds easier variants around where the agent fails, and turns the failures on partly solved tasks into new tasks. On $\tau$-Knowledge
    
[^161]: PhantomBench：对语言模型“不存在实体威胁”的基准测试

    PhantomBench: Benchmarking the Non-existential Threat of Language Models

    [https://arxiv.org/abs/2606.11105](https://arxiv.org/abs/2606.11105)

    提出了首个包含6万多个不存在术语与实体的大规模基准PhantomBench，评估23个模型后发现语言模型幻觉率普遍惊人（某些情况下平均高达86.7%），即便前沿模型也无法在输入预设不存在概念存在时拒绝作答。

    

    幻觉是指语言模型（LM）生成缺乏事实依据的回答，由于用户往往盲目依赖这些回答，因而构成严重风险。这在高风险领域尤其令人担忧，因为此类模型行为的后果可能导致重大危害。尽管在理解幻觉方面已取得显著进展，但这些模型能否可靠地识别自身知识的边界仍不清楚。我们提出了PhantomBench，这是同类中首个大规模基准，包含超过6万个源自多个领域真实概念的不存在术语和实体。利用该基准，我们共评估了23个不同类型和规模的模型。结果显示各类模型的幻觉率都惊人地高（某些情况下平均高达86.7%），并且值得注意的是，即使是前沿模型也出人意料地无法对不存在的概念保持回避，尤其是当输入预设了这些概念存在时。

    arXiv:2606.11105v2 Announce Type: replace-cross  Abstract: Hallucinations, where language models (LMs) generate factually ungrounded responses, pose serious risks, as users tend to blindly rely on them. This is particularly concerning in high-stakes domains, where consequences of such model behavior can lead to significant harms. Despite notable progress in understanding hallucinations, it remains unclear how reliably these models can recognize the limits of their knowledge. We introduce PhantomBench, the first large-scale benchmark of its kind, comprising more than 60K non-existent terms and entities derived from real concepts across diverse domains. Using our benchmark, we evaluate a total of 23 models of various types and sizes. We show staggering hallucination rates across the board (with average rates as high as 86.7% in some cases), and note that even frontier models surprisingly fail to abstain on non-existent concepts, especially when the input presumes their existence. We then
    
[^162]: 什么是好的函数向量？

    What Makes a Good Function Vector?

    [https://arxiv.org/abs/2606.05079](https://arxiv.org/abs/2606.05079)

    本文提出“内涵框架”（对任务执行最关键的显著指令词元子集）是决定函数向量忠实性的关键，将其用于限制归因计算可使引导准确率平均提升18%，并借助逐层相关性传播实现约500倍加速的梯度归因提取。

    

    函数向量是在上下文学习中诱导出的任务表示，可用于引导大语言模型的行为。然而，关于函数向量应如何定义尚缺乏共识，其构建过程中的设计选择也仍未被充分理解。我们假设，忠实的任务表示依赖于“内涵框架”（Intensional Frame, IF）：即对任务执行至关重要的、最显著的指令词元子集。我们通过比较基于激活的和基于梯度的注意力头选择方法来测试这一假设，以提取函数向量。实验表明，将归因分数的计算限制在内涵框架内，平均可使引导准确率提升18%，这证实了定义任务的信息集中在少数几个词元之中。此外，通过逐层相关性传播（Layer-wise Relevance Propagation）进行的基于梯度的归因方法，能以约500倍的加速恢复出性能更好的函数向量，并且以分布式方式注入所选注意力头的输出，其效果显著优于将其聚合到……（原文摘要在此处截断）

    arXiv:2606.05079v2 Announce Type: replace  Abstract: Function vectors (FVs) are task representations elicited during in-context learning that can be used to steer Large Language Models. Yet there is little consensus on how FVs should be defined, and design choices in their construction remain poorly understood. We hypothesize that faithful task representations depend on the intensional frame (IF): the most salient subset of instruction tokens that is essential for task execution. We test this by comparing activation-based and gradient-based head selection for FV extraction. Restricting the computation of the attribution scores to the IF improves steering accuracy by $18\%$ on average, confirming that task-defining information is concentrated in a few tokens. Gradient-based attribution via Layer-wise Relevance Propagation recovers the better-performing FV at a $~500\times$ speedup, and injecting selected head outputs in a distributed manner considerably outperforms aggregating them into
    
[^163]: 语言模型使用数字特定和单位特定的启发式方法比较数量

    Language Models Compare Quantities Using Number-specific and Unit-specific Heuristics

    [https://arxiv.org/abs/2606.03982](https://arxiv.org/abs/2606.03982)

    语言模型比较带单位数量时，并非统一换算，而是依赖数字和单位的启发式线索，导致边界附近系统性错误。

    

    带有测量单位的数量，如110厘米和1.2米，要求语言模型（LMs）将数字与符号单位尺度相结合。在此，我们研究LMs如何在涵盖多个单位系统的受控环境中比较此类数量。我们发现，在比较边界附近，准确率会下降，此时数值的微小变化决定正确答案。由此产生的错误是系统性的：线性代理模型根据数值差异和单位尺度差异线索预测LM的偏好，并且对这些变量对齐的子空间进行因果干预会改变模型的输出。结果表明，LMs通过一组关于数字和单位的启发式方法（而非先将两个表达式转换为精确的共享尺度表示）来比较数量。

    arXiv:2606.03982v2 Announce Type: replace  Abstract: Quantities with measurement units, such as 110 cm and 1.2 m, require language models (LMs) to combine a numeral with a symbolic unit scale. Here, we study how LMs compare such quantities in controlled settings spanning several unit systems. We find that accuracy degrades near the comparison boundary, where small changes in value determine the correct answer. The resulting errors are systematic: linear surrogate models predict LM preferences from numerical-difference and unit-scale-difference cues, and causal interventions on subspaces aligned with these variables shift model's output. The results suggest that LMs compare quantities through a bag of heuristics over numerals and units, rather than first converting both expressions to an exact shared-scale representation.
    
[^164]: 面向位置公平密集检索的注意力校准

    Attention Calibration for Position-Fair Dense Retrieval

    [https://arxiv.org/abs/2606.02737](https://arxiv.org/abs/2606.02737)

    该论文提出一种带强度系数的注意力校准方法，缓解密集检索中嵌入表示偏向文本前部内容的位置偏差问题，同时将校准内存开销从数 GiB 降至 1 MiB 以下，显著提升相关片段位于文本后部时的检索性能。

    

    密集检索将一段文本压缩为单个向量，但这种压缩存在位置偏差：文本前部的内容主导嵌入表示，当相关片段出现在较后位置时，检索性能会下降。先前的工作提出了一种推理时方法，通过均衡池化标记（pooling token）在文本各片段上的注意力来抵消这种偏差。然而，该方法存在以下问题：（i）它以固定强度重新分配注意力；（ii）尽管在不同层和不同架构之间存在显著差异，它仍强制将池化标记对自身的注意力固定为统一的段落级质量；（iii）其对检索效果的影响尚未得到评估。我们引入了一个强度系数，在未校准与完全均衡的注意力之间进行插值调节，并提供一种高效实现，将校准的峰值内存开销从 5-7 GiB 降低至 1 MiB 以下。在三个嵌入模型和两种池化方案上的实验表明，适度的校准能够带来更好的检索效果。

    arXiv:2606.02737v2 Announce Type: replace-cross  Abstract: Dense retrieval compresses a passage into a single vector, but this compression is positionally skewed: early content dominates the embedding, and retrieval degrades when the relevant span appears later. Prior work proposed an inference-time method that counteracts this skew by equalizing the pooling token's attention across passage segments. However, (i) it redistributes attention at a fixed strength, (ii) it forces the pooling token's attention to itself to a fixed basket-level mass despite substantial variation across layers and architectures, and (iii) its effect on retrieval has not been evaluated. We introduce a strength coefficient that interpolates between uncalibrated and fully equalized attention, together with an efficient implementation that reduces peak calibration memory overhead from 5-7 GiB to under 1 MiB. Across three embedding models and two pooling schemes, moderate calibration provides a better retrieval tra
    
[^165]: 基于显式与隐式证据的个人视觉记忆

    Personal Visual Memory from Explicit and Implicit Evidence

    [https://arxiv.org/abs/2605.28806](https://arxiv.org/abs/2605.28806)

    该论文针对图像中承载的显式与隐式个人信息，提出了一个个人视觉记忆基准，并设计了VisualMem混合视觉-文本架构，利用结构化个人视觉记忆模块而非简单的图像描述来增强文本记忆系统。

    

    长期记忆对个性化AI智能体而言正变得越来越重要，但现有的基准测试和方法仍主要局限于以文本为中心。即使包含图像，后续问题所需的用户特定信息通常也能仅从文本中恢复，且大多数记忆系统将图像轮次简化为通用描述。然而，图像往往承载着文本中很少提及的个人信息——既包括显式证据（如反复出现的与用户相关联的实体），也包括隐式证据（如从视觉或多模态线索中推断出的潜在用户事实）。我们引入了一个针对这两种证据形式的个人视觉记忆基准，并提出了VisualMem——一种视觉-文本混合架构，它通过结构化的个人视觉记忆模块来增强文本记忆后端。VisualMem并非将图像坍缩为简单描述，而是利用对话上下文来解析身份、所有权以及持久的用户事实。

    arXiv:2605.28806v2 Announce Type: replace-cross  Abstract: Long-term memory is increasingly important for personalized AI agents, yet existing benchmarks and methods remain largely text-centric. Even when images are included, the user-specific information needed for later questions is typically recoverable from text alone, and most memory systems reduce image turns to generic captions. Yet images often carry personal information that text rarely states---both explicit evidence, such as recurring user-associated entities, and implicit evidence, such as latent user facts inferred from visual or multimodal cues. We introduce a benchmark for personal visual memory that targets both forms of evidence, and propose VisualMem, a hybrid visual--text architecture that augments a text-memory backend with a structured personal visual memory module. Rather than collapsing images into captions, VisualMem uses conversational context to resolve identity, ownership, and durable user facts. Experiments 
    
[^166]: 双院模型：并行语言模型间的双向隐藏状态耦合

    The Bicameral Model: Bidirectional Hidden-State Coupling Between Parallel Language Models

    [https://arxiv.org/abs/2605.11167](https://arxiv.org/abs/2605.11167)

    该论文提出“双院模型”机制，通过轻量级可训练接口让两个冻结的预训练语言模型在中间隐藏状态层面进行双向、连续的同步通信，从而实现主模型与辅助模型（负责工具调用、约束求解、代码执行）的协作，无需将信息序列化为离散token。

    

    arXiv:2605.11167v2 公告类型：replace-cross 摘要：基于文本的多模型与工具增强系统通过输出词表交换消息，将每次交互序列化为离散的token。那么，两个预训练语言模型能否通过连续、并发的通道进行协调呢？双院模型通过一个可训练的神经接口将两个冻结的语言模型在中间隐藏状态层面耦合起来。在默认配置下，两个模型同步运行：主模型负责执行任务，辅助模型负责操作工具、求解约束或执行代码，两者通过一个翻译网络和一个学习到的抑制门控（约占组合参数量的~1%）互相以对方的激活值为条件。该门控仅从任务损失中学习出一种选择性通信协议，无需预设格式。我们在三种工具后端上验证了该机制。在算术任务中，通过耦合两个0.5B模型与计算器，将准确率从38%……

    arXiv:2605.11167v2 Announce Type: replace-cross  Abstract: Text-based multi-model and tool-augmented systems exchange messages through the output vocabulary, serializing every exchange into discrete tokens. Can two pretrained language models instead coordinate through a continuous, concurrent channel? The Bicameral Model couples two frozen language models through a trainable neural interface on their intermediate hidden states. In the default configuration, both models run in lockstep: a primary model drives the task while an auxiliary model operates tools, solves constraints, or executes code, with both conditioning on each other's activations through a translation network and a learned suppression gate ($\sim1\%$ of combined parameters). The gate learns a selective communication protocol from task loss alone, without a prescribed format. We demonstrate the mechanism across three tool backends. On arithmetic, coupling two 0.5B models with a calculator raises accuracy from $38\%$ for t
    
[^167]: 语言模型对齐的理论极限

    Theoretical Limits of Language Model Alignment

    [https://arxiv.org/abs/2605.07105](https://arxiv.org/abs/2605.07105)

    该论文推导了固定KL预算下语言模型对齐所能获得的最大奖励增益的闭式表达式，发现其由Jeffreys散度而非先前认为的KL散度平方根决定，并通过将其表述为基础模型下的协方差，提出了一个能从基础模型预测可实现对齐增益的实用估计器。

    

    语言模型（LM）对齐旨在改进模型输出以反映人类偏好，同时保留基础模型的能力。最常见的对齐方法有两种：（i）强化学习，即在KL散度约束下最大化期望奖励；（ii）best-of-$N$对齐，即从$N$个候选输出中选择奖励最高的输出。尽管这些方法被广泛使用，但在给定KL预算下奖励提升的基本极限仍鲜为人知。我们通过推导固定KL预算下可达到的最大奖励增益，刻画了语言模型对齐的理论极限。我们的第一个结果给出了最优奖励提升的闭式表达式，该表达式由Jeffreys散度项支配，而非先前分析中所使用的$\sqrt{\texttt{KL}}$。我们将该表达式重新表述为基础模型下的协方差，从而得到一个实用的估计器，可以从基础模型预测可实现的 对齐增益。

    arXiv:2605.07105v2 Announce Type: replace-cross  Abstract: Language model (LM) alignment improves model outputs to reflect human preferences while preserving the capabilities of the base model. The most common alignment approaches are (i) reinforcement learning, which maximizes the expected reward under a KL divergence constraint, and (ii) best-of-$N$ alignment, which selects the highest-reward output among $N$ candidates. Despite their widespread use, the fundamental limits of reward improvement under a KL budget remain poorly understood. We characterize the limits of LM alignment by deriving the maximum achievable reward gain for a fixed KL budget. Our first result provides a closed-form expression for the optimal reward improvement, governed by a Jeffreys divergence term rather than the $\sqrt{\texttt{KL}}$ used in prior analyses. We reformulate this expression as a covariance under the base model, yielding a practical estimator that predicts achievable alignment gains from base mod
    
[^168]: 单提示准确率遗漏了什么：语言模型的多变体可靠性审计

    What Single-Prompt Accuracy Misses: A Multi-Variant Reliability Audit of Language Models

    [https://arxiv.org/abs/2605.02038](https://arxiv.org/abs/2605.02038)

    该论文对15个开放权重语言模型在多个基准和五种提示变体下进行了系统性可靠性审计，揭示单提示准确率会掩盖由评估设计选择（如校准误差定义、提示与评估器的配对方式）所导致的重大可靠性与校准差异。

    

    单提示准确率是评估语言模型的主流基准方式，但它可能遗漏重要的可靠性失效问题。我们评估了一个包含15个模型的开放权重语料库，主要的可靠性分析聚焦于10个指令模型，在五个分类和推理基准上分别采用五种提示变体，针对每个（模型×数据集×变体）组合测量准确率、token概率校准、口头置信度校准、口头解析率以及提示扰动离散度。我们得出三个主要结论。首先，评估设计能够实质性改变结论。将期望校准误差（ECE）token从原始定义改为标签集归一化定义，会使每个单元格的校准值平均绝对变化0.149。更显著的是，在ARC-Challenge上将思维链提示与首字符评估器配对，会使所有五个主要模型的表观准确率下降72–88%；两个独立的修复程序……

    arXiv:2605.02038v2 Announce Type: replace-cross  Abstract: Single-prompt accuracy is the dominant way to benchmark language models, but it can miss reliability failures that matter. We evaluate a 15-model open-weight corpus, with the main reliability analyses focused on 10 instruct models across five classification and reasoning benchmarks under five prompt variants each, measuring accuracy, token-probability calibration, verbal-confidence calibration, verbal parse rate, and prompt-perturbation spread for every (model x dataset x variant) cell. We find three broad results. First, evaluation design can materially change the conclusion. Switching Expected Calibration Error (ECE) token from a raw to a label-set-normalised definition changes per-cell calibration by a mean absolute 0.149. More strikingly, pairing a chain-of-thought prompt with a first-character evaluator on ARC-Challenge reduces apparent accuracy by 72-88% across all five primary models; two independent repair procedures re
    
[^169]: 模型记得它们所违反的：多轮大语言模型构思中的约束遵循

    Models Recall What They Violate: Constraint Adherence in Multi-Turn LLM Ideation

    [https://arxiv.org/abs/2604.28031](https://arxiv.org/abs/2604.28031)

    本文提出DriftBench基准，揭示大语言模型在多轮科学构思迭代中虽然能准确复述约束条件，却仍普遍违反硬性约束，多数模型的“知而违规”率超过50%。

    

    当研究人员与大语言模型在多轮对话中逐步完善想法时，模型是否能够保留原始研究简报中的约束条件？我们提出了DriftBench，一个用于评估多轮LLM辅助科学构思中约束遵循能力的基准。该基准包含来自24个科学领域的38份研究简报，每份简报均附带硬性约束和禁止使用的策略，并搭配四种交互条件以及来自五家提供商的七个模型（其中两个为开源权重模型），共完成2,116次运行并加以评分。在持续要求改进提案的压力下，所有模型生成的方案结构复杂度都会提升，但对其简报中硬性约束的遵循度却随之下降。重述探测实验表明，约束本身依然清晰明确、可被准确复述，而提案却在实际中偏离了这些约束。对于大多数模型而言，“知而违规”（KBV）率——即在能够正确复述约束的情况下，受压运行中仍被判定违反硬性约束的比例——超过了50%。交叉评审设计用于测量评审者之间的偏差。GPT-5.4 得分……

    arXiv:2604.28031v3 Announce Type: replace  Abstract: When researchers refine ideas with large language models over several turns, do the models preserve the original brief's constraints? We introduce DriftBench, a benchmark for constraint adherence in multi-turn LLM-assisted scientific ideation. It pairs 38 research briefs from 24 scientific domains, each with hard constraints and banned moves, with four interaction conditions and seven models from five providers (two open-weight), scored on 2,116 runs. Iterative pressure to improve a proposal raises structural complexity in every model and lowers adherence to the brief's hard constraints. A restatement probe shows that the constraints stay legible and reproducible on demand while the proposal departs from them. The knows-but-violates (KBV) rate, the share of pressure runs scored non-compliant on a hard constraint despite a correct restatement, exceeds 50% for most models. A crossed-judge design measures the judge offset. GPT-5.4 score
    
[^170]: 幻影悖论：语言模型将未能解决的循环真值依赖视为矛盾

    Phantom Paradoxes: Language Models Treat Unresolved Circular Truth Dependence as Contradiction

    [https://arxiv.org/abs/2604.12128](https://arxiv.org/abs/2604.12128)

    语言模型会将表面上像悖论、但实际上存在唯一一致真值赋值的循环自指问题误判为“不一致”，这种被称为“幻影悖论”的错误源于无法通过有限步骤传播确定真值的循环结构，而非自指本身。

    

    语言模型究竟是在自指本身上存在困难，还是在那些沿引用传播真值无法在有限步骤内确定取值的结构上存在困难？我们的结果支持后者。在我们的主要测试中，语句之间以循环方式相互指涉彼此的真值，但恰好存在唯一一个一致的赋值。局部传播永远无法确定被查询语句的取值，而穷举搜索可以找到它，因此回答 INCONSISTENT（不存在一致赋值）总是错误的。我们将这种对可满足问题的误读称为“幻影悖论”。每个循环问题都有一个答案相同但没有循环的接地孪生问题。为了排除逻辑难度和不熟悉措辞的干扰，我们还构建了约束孪生问题（不含真值谈论的等价公式）以及困惑度匹配的接地对照组。在预先固定的验证性行为测试中，来自三个系列的四个开放模型平均多回答 INCONSISTENT 31.0 个百分点……

    arXiv:2604.12128v2 Announce Type: replace  Abstract: Do language models struggle with self-reference itself, or with structures where propagating truth values along references cannot settle a value in finitely many steps? Our results support the latter. In our main test, statements refer to one another's truth in a cycle, yet exactly one consistent assignment exists. Local propagation never settles the queried value, but exhaustive search finds it, so INCONSISTENT (no consistent assignment) is always wrong. We call such misreadings of satisfiable problems phantom paradoxes. Each circular problem has a grounded twin with the same answer but no cycle. To rule out logical difficulty and unfamiliar wording, we added constraint twins (equivalent formulas without talk of truth) and perplexity-matched grounded controls. In confirmatory behavioral tests fixed before any confirmation response, four open models from three families answered INCONSISTENT on average 31.0 percentage points more ofte
    
[^171]: 为什么高斯扩散模型在离散数据上会失败以及如何防止？

    Why Gaussian Diffusion Models Fail on Discrete Data and How to Prevent It?

    [https://arxiv.org/abs/2604.02028](https://arxiv.org/abs/2604.02028)

    本文揭示了高斯扩散模型（DDPM）在离散数据上失败的机制——临界采样区间内加噪数据密度呈多峰分布导致采样落入模式间低密度区域，并提出将自条件化与在该区间内切换到q-sampling求解器相结合以提升生成质量。

    

    扩散模型已成为连续领域生成建模的标准方法，但其在离散数据上的应用仍然充满挑战。我们研究了使用DDPM求解器的高斯扩散模型为何难以从在连续空间中以delta分布混合形式表示的离散分布中采样。借助一个玩具级的随机层次模型，我们识别出一个临界采样区间，在此区间内加噪数据的密度呈现多峰特性。在这种状态下，DDPM偶尔会落入各模式之间的低密度区域，从而为模型产生分布外输入并降低样本质量。我们证明，现有的启发式方法（包括自条件化以及我们称为q-sampling的求解器）有助于缓解这一问题。此外，我们还证明，将自条件化与在临界区间内从DDPM切换到q-sampling相结合，可以提升真实数据上的生成质量。

    arXiv:2604.02028v3 Announce Type: replace  Abstract: Diffusion models have become a standard approach for generative modeling in continuous domains, yet their application to discrete data remains challenging. We investigate why Gaussian diffusion models with the DDPM solver struggle to sample from discrete distributions that are represented as a mixture of delta-distributions in the continuous space. Using a toy Random Hierarchy Model, we identify a critical sampling interval in which the density of noisified data becomes multimodal. In this regime, DDPM occasionally enters low-density regions between modes producing out-of-distribution inputs for the model and degrading sample quality. We show that existing heuristics, including self-conditioning and a solver we term q-sampling, help alleviate this issue. Furthermore, we demonstrate that combining self-conditioning with switching from DDPM to q-sampling within the critical interval improves generation quality on real data. We validate
    
[^172]: CSE-UOI 参加 SemEval-2026 任务 6：一种带有审慎复杂度门控的两阶段异构集成方法用于政治回避检测

    CSE-UOI at SemEval-2026 Task 6: A Two-Stage Heterogeneous Ensemble with Deliberative Complexity Gating for Political Evasion Detection

    [https://arxiv.org/abs/2603.12453](https://arxiv.org/abs/2603.12453)

    该论文提出一种由异构双 LLM 集成与新颖的“审慎复杂度门控”事后校正机制组成的两阶段方法，用于政治访谈中回避回答的检测，在 SemEval-2026 任务 6 上以 0.85 的 Macro-F1 获得第三名。

    

    本文描述了我们在 SemEval-2026 任务 6 上的参赛系统，该任务将政治访谈中回答的清晰度分为三个类别：明确回答、模棱两可和明确不回答。我们提出了一种通过自一致性和加权投票构建的异构双大语言模型（LLM）集成方法，以及一种新颖的事后校正机制——审慎复杂度门控。该机制利用跨模型行为信号，并借助了“LLM 回答长度代理与样本模糊性高度相关”这一发现。为进一步探究提升模糊性检测能力的机制，我们还将多智能体辩论作为提高审慎能力的替代策略进行了评估。与利用跨模型行为信号对推理进行自适应门控的 DCG 不同，辩论只是增加智能体数量而不增加模型多样性。我们的方案在评估集上取得了 0.85 的 Macro-F1 分数，获得第 3 名并与其他队伍并列（原文摘要在此处截断）。

    arXiv:2603.12453v3 Announce Type: replace  Abstract: This paper describes our system for SemEval-2026 Task 6, which classifies clarity of responses in political interviews into three categories: Clear Reply, Ambivalent, and Clear Non-Reply. We propose a heterogeneous dual large language model (LLM) ensemble via self-consistency (SC) and weighted voting, and a novel post-hoc correction mechanism, Deliberative Complexity Gating (DCG). This mechanism uses cross-model behavioral signals and exploits the finding that an LLM response-length proxy correlates strongly with sample ambiguity. To further examine mechanisms for improving ambiguity detection, we evaluated multi-agent debate as an alternative strategy for increasing deliberative capacity. Unlike DCG, which adaptively gates reasoning using cross-model behavioral signals, debate increases agent count without increasing model diversity. Our solution achieved a Macro-F1 score of 0.85 on the evaluation set, securing 3rd place and tied wi
    
[^173]: 无需训练的二语口音语音生成

    Training-free L2-Accented Speech Generation

    [https://arxiv.org/abs/2603.07550](https://arxiv.org/abs/2603.07550)

    该论文提出了一种无需训练的二语口音语音生成框架，通过将音系规则与预训练多语言TTS模型相结合，在无需口音数据和目标口音说话人嵌入的情况下，生成可控且自然的二语口音英语。

    

    口音在说话人身份以及语音技术的广泛应用中扮演着至关重要的角色。现有的带口音文本转语音（TTS）系统要么需要大规模的口音数据集，要么缺乏细粒度的音素级可控性。本工作提出了一种带口音的TTS框架，该框架将粗粒度的音系规则与预训练的多语言TTS模型相结合，无需任何额外的口音语音数据或目标口音说话人嵌入。此外，本研究还探讨了显式音素级时长对齐与自然的语言特定时序之间的权衡。实验结果表明，该方法在保持语音质量和感知自然度的同时实现了有效的口音转换，证明将基于知识的音系变换与母语说话人嵌入相结合，可以生成可控的二语口音英语。

    arXiv:2603.07550v2 Announce Type: replace-cross  Abstract: Accent plays a crucial role in speaker identity and broad utility of speech technologies. Existing accented Text-to-Speech (TTS) systems either require large-scale accented datasets or lack fine-grained phoneme-level controllability. The present work describes an accented TTS framework that combines coarse phonological rules with a pretrained multilingual TTS model, without any additional data of accented speech or target-accent speaker embeddings. Additionally, the trade-off between explicit phoneme-level duration alignment and natural language-specific timing is examined. Experimental results demonstrate effective accent shifts while maintaining speech quality and perceptual naturalness, showing that combining knowledge-based phonological transformations with native-language speaker embeddings can generate controllable L2-accented English.
    
[^174]: 面向自适应、可扩展且鲁棒的大语言模型智能体协调：动态自组网络的视角

    Towards Adaptive, Scalable, and Robust Coordination of LLM Agents: A Dynamic Ad-Hoc Networking Perspective

    [https://arxiv.org/abs/2602.08009](https://arxiv.org/abs/2602.08009)

    该论文借鉴动态自组网络的经典问题，提出了RAPS——一种声誉感知的发布-订阅范式，使大语言模型智能体能够基于声明的意图而非预定义拓扑进行自适应、可扩展且鲁棒的协调通信。

    

    基于大语言模型（LLM）构建的多智能体架构已经展示了通过精心设计的协作实现群体智能的潜力。然而，繁重的人工编排负担从根本上要求对智能体工作流进行自动化设计。我们将这一智能体协调挑战归结为动态自组网络中的一个经典问题：如何在数量可扩展的智能体主机之间建立自适应且可靠的通信？针对这一尚未解决的难题，我们提出了RAPS——一种具备声誉感知的发布-订阅范式，用于实现大语言模型智能体的自适应、可扩展且鲁棒的协调。RAPS建立在分布式发布-订阅协议的基础之上，使大语言模型智能体能够基于其声明的意图而非预定义的拓扑结构来交换消息。在此基础之上，RAPS进一步整合了两个协同的覆盖层：（一）响应式订阅，使智能体能够动态……

    arXiv:2602.08009v2 Announce Type: replace  Abstract: Multi-agent architectures built on large language models (LLMs) have demonstrated the potential to realize swarm intelligence through well-crafted collaboration. However, the substantial burden of manual orchestration inherently raises an imperative to automate the design of agentic workflows. We frame such an agent coordination challenge as a classic problem in dynamic ad-hoc networking: How to establish adaptive and reliable communication among a scalable number of agentic hosts? In response to this unresolved dilemma, we introduce RAPS, a reputation-aware publish-subscribe paradigm for adaptive, scalable, and robust coordination of LLM agents. RAPS is grounded in the Distributed Publish-Subscribe Protocol, allowing LLM agents to exchange messages based on their declared intents rather than predefined topologies. Beyond this substrate, RAPS further incorporates two coherent overlays: (i) Reactive Subscription, enabling agents to dy
    
[^175]: BayesRAG：面向多模态检索增强生成的概率化互证证据方法

    BayesRAG: Probabilistic Mutual Evidence Corroboration for Multimodal Retrieval-Augmented Generation

    [https://arxiv.org/abs/2601.07329](https://arxiv.org/abs/2601.07329)

    BayesRAG提出了一种基于贝叶斯推断与Dempster-Shafer证据理论的多模态检索框架，通过计算跨模态检索结果组合的后验关联概率，将相互印证的文本-图像对作为概率证据来精炼检索置信度，克服了传统仅依赖余弦相似度的局限。

    

    检索增强生成（RAG）已成为大语言模型（LLM）的关键范式，然而现有方法在处理视觉内容丰富的文档时表现不佳，因为它们将文本和图像视为相互孤立的检索目标。仅依赖余弦相似度的现有方法往往无法捕捉跨模态对齐和版面布局一致性所带来的语义增强作用。为解决这些局限，我们提出了BayesRAG，一个基于贝叶斯推断和Dempster-Shafer证据理论的新型多模态检索框架。与传统严格按相似度对候选结果进行排序的方法不同，BayesRAG将检索到的候选结果在跨模态之间的内在一致性建模为概率证据，从而精炼检索置信度。具体而言，我们的方法计算多模态检索结果组合的后验关联概率，优先选择能够相互印证的文本-图像对。

    arXiv:2601.07329v2 Announce Type: replace  Abstract: Retrieval-Augmented Generation (RAG) has become a pivotal paradigm for Large Language Models (LLMs), yet current approaches struggle with visually rich documents by treating text and images as isolated retrieval targets. Existing methods relying solely on cosine similarity often fail to capture the semantic reinforcement provided by cross-modal alignment and layout-induced coherence. To address these limitations, we propose BayesRAG, a novel multimodal retrieval framework grounded in Bayesian inference and Dempster-Shafer evidence theory. Unlike traditional approaches that rank candidates strictly by similarity, BayesRAG models the intrinsic consistency of retrieved candidates across modalities as probabilistic evidence to refine retrieval confidence. Specifically, our method computes the posterior association probability for combinations of multimodal retrieval results, prioritizing text-image pairs that mutually corroborate each ot
    
[^176]: 利用开放权重大语言模型间置信度感知的细粒度辩论实现心理健康与在线安全领域的自动化数据增强

    Automated Data Enrichment using Confidence-Aware Fine-Grained Debate among Open-Weight LLMs for Mental Health and Online Safety

    [https://arxiv.org/abs/2512.06227](https://arxiv.org/abs/2512.06227)

    本文提出置信度感知细粒度辩论（CFD）框架，通过开放权重大语言模型间的细粒度协作辩论模拟人类标注过程，实现心理健康与在线安全领域鲁棒的多标签自动化数据增强，并贡献了两个专家标注数据集。

    

    现实世界中的指标在许多自然语言处理（NLP）应用中扮演着重要角色，例如心理健康分析中的生活事件以及在线安全中的危险行为，然而由于其多标签和动态的特性，对这类信息进行标注往往成本高昂且/或十分困难。大语言模型（LLM）在自动化标注方面展现出可喜的潜力，但多标签设置仍然具有挑战性。在本工作中，我们提出了一种置信度感知细粒度辩论（CFD）框架，该框架通过细粒度的交流来模拟人类协作式标注，以更好地支持自动化的多标签数据增强。我们引入了两个由专家标注的资源：一个心理健康福祉数据集的生活事件与症状标注，以及一个新的在线安全“晒娃”数据集。实验表明，CFD在各任务中均实现了最稳健的数据增强性能，且细粒度置信度的优势受到……影响（原文摘要在此处不完整）。

    arXiv:2512.06227v4 Announce Type: replace  Abstract: Real-world indicators play an important role in many Natural Language Processing (NLP) applications, such as life events for mental health analysis and risky behaviours for online safety, yet labelling such information is often costly and/or difficult due to its multi-label and dynamic nature. Large Language Models (LLMs) show promising potential for automated annotation, but the multi-label setting remains challenging. In this work, we propose a Confidence-Aware Fine-Grained Debate (CFD) framework that simulates human collaborative annotation using fine-grained communication to better support automated multi-label enrichment. We introduce two expert-annotated resources: life-event and symptom annotations for a mental health well-being dataset, and a new online safety sharenting dataset. Experiments show that CFD achieves the most robust enrichment performance across tasks, and that the benefit of fine-grained confidence is influence
    
[^177]: 重新思考面向医学的检索增强生成：大规模系统性专家评估与实践洞见

    Rethinking Retrieval-Augmented Generation for Medicine: A Large-Scale, Systematic Expert Evaluation and Practical Insights

    [https://arxiv.org/abs/2511.06738](https://arxiv.org/abs/2511.06738)

    本论文通过大规模专家评估发现，传统医学RAG的检索质量低下（仅21.8%的检索段落相关），反而会降低大语言模型回复的事实性与完整性，并据此提出了针对其弱点的改进策略与实践洞见。

    

    检索增强生成越来越多地被用于为医学大语言模型提供外部证据，但它能否可靠地提升回复质量以及失败发生在何处仍不清楚。我们对传统医学RAG进行了系统性的分阶段专家评估，并测试了针对其弱点进行改进是否能提升模型在保留数据上的表现。十八位医学专家针对200个患者及USMLE风格的问题，以及800个使用与不使用RAG的GPT-4o和Llama-3.1-8B回复，共提供了80,482条标注。结果显示，检索到的前16个段落中仅有21.8%是相关的，且31%的问题未能检索到任何相关段落。传统RAG使回复层面的事实性和陈述层面的完整性分别下降了最多6.0和5.3个百分点。引用不相关段落与更低的事实性相关，而缺失或未引用支持性证据则与更低的完整性相关。随后我们应用了两种已有的……

    arXiv:2511.06738v2 Announce Type: replace  Abstract: Retrieval-augmented generation (RAG) is increasingly used to provide medical large language models (LLMs) with external evidence, yet whether it reliably improves response quality and where failures arise remains unclear. We conducted a systematic, stage-wise expert evaluation of conventional medical RAG and tested whether targeting its weaknesses improved performance on held-out data. Eighteen medical experts provided 80,482 annotations for 200 patient and USMLE-style queries and 800 GPT-4o and Llama-3.1-8B responses with and without RAG. Only 21.8% of the top 16 retrieved passages were relevant, and 31% of queries yielded none. Conventional RAG reduced response-level factuality and statement-level completeness by up to 6.0 and 5.3 percentage points, respectively. Citing irrelevant passages was associated with lower factuality, and missing or uncited supporting evidence with lower completeness. We then applied two established strate
    
[^178]: 下一代面向无人机的大语言模型：从自然语言到自主飞行

    Next-Generation LLM for UAV: From Natural Language to Autonomous Flight

    [https://arxiv.org/abs/2510.21739](https://arxiv.org/abs/2510.21739)

    本文提出NeLV系统，通过LLM解析器、航线规划、路径规划等五个关键技术组件，将自然语言指令转化为无人机在短、中、远程任务中可执行的飞行轨迹，为现实运行环境下的中远程无人机自主飞行提供了可运行演示与自动化路线图。

    

    大语言模型（LLM）正日益被应用于无人机（UAV）操作，但大多局限于小型平台的孤立组件，例如玩具无人机的路径规划，而现实运行环境中的中远程无人机系统在很大程度上尚未被研究。这些更大的平台还面临着机场起降程序、复杂的监管框架以及更高的任务期望。这篇立场性论文提出了面向无人机的下一代大语言模型系统，它既是一个可运行的演示，也是一份自动化路线图。NeLV 通过五个关键技术组件，将自然语言指令转换为适用于短程、中程和远程任务的可执行飞行轨迹：(i) 用于指令解释的 LLM 解析器，(ii) 用于兴趣点（POI）确定的航线规划器，(iii) 用于航点生成的路径规划器，(iv) 用于……的控制平台。

    arXiv:2510.21739v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly applied to Unmanned Aerial Vehicle (UAV) operations, though mostly to isolated components of small platforms, such as path planning for toy drones, leaving medium- and long-range UAV systems in real-world operational contexts largely uninvestigated. These larger platforms additionally face airport take-off and landing procedures, complex regulatory frameworks, and elevated mission expectations. This position paper presents the Next-Generation LLM for UAV (NeLV) system, which serves as both a working demonstration and an automation roadmap. NeLV translates natural language instructions into executable flight trajectories for short-, medium-, and long-range missions through five key technical components: (i) LLM-as-Parser for instruction interpretation, (ii) Route Planner for Points of Interest (POI) determination, (iii) Path Planner for waypoint generation, (iv) Control Platform for 
    
[^179]: 在函数空间中编码句法对象与合并操作

    Encoding syntactic objects and Merge operations in function spaces

    [https://arxiv.org/abs/2507.13501](https://arxiv.org/abs/2507.13501)

    本文通过数学构造证明，将词汇项表示为函数空间中的函数（如小波）后，可利用雷尼熵半环结构、运算迹代数与Hopf代数马尔可夫链在同一空间中忠实编码任意句法对象并实现Merge操作，从而为句法的神经计算实现提供了构造性的理论证明。

    

    我们提供了一个数学论证，表明在给定将词汇项表示为某个函数空间中的函数（例如小波）的前提下，可以在同一函数空间中构造任意句法对象的忠实表示。该空间可被赋予利用第二雷尼熵构建的交换非结合半环结构。所得的句法对象表示与原群结构相兼容。所得的函数集合是某个运算迹（operad）上的代数，其中运算迹中的运算建模了将输入波形转换为编码句法结构的组合输出的电路。Merge（合并）操作在工作空间上的作用通过余积和Hopf代数马尔可夫链被忠实地实现为对这些电路的作用。本文所得结果提供了一个构造性论证，表明了句法神经计算实现的理论可能性。

    arXiv:2507.13501v3 Announce Type: replace  Abstract: We provide a mathematical argument showing that, given a representation of lexical items as functions (wavelets, for instance) in some function space, it is possible to construct a faithful representation of arbitrary syntactic objects in the same function space. This space can be endowed with a commutative non-associative semiring structure built using the second Renyi entropy. The resulting representation of syntactic objects is compatible with the magma structure. The resulting set of functions is an algebra over an operad, where the operations in the operad model circuits that transform the input wave forms into a combined output that encodes the syntactic structure. The action of Merge on workspaces is faithfully implemented as action on these circuits, through a coproduct and a Hopf algebra Markov chain. The results obtained here provide a constructive argument showing the theoretical possibility of a neurocomputational realiza
    
[^180]: 基于主题网络持久同调的读者好奇心预测

    Persistent Homology of Topic Networks for the Prediction of Reader Curiosity

    [https://arxiv.org/abs/2506.11095](https://arxiv.org/abs/2506.11095)

    本文提出一个基于信息缺口理论的框架，利用主题建模与持久同调分析文本动态语义网络的拓扑特征（连通分量、环、空洞）来预测读者好奇心，实验证明这些拓扑特征能显著提升预测效果。

    

    读者好奇心，即寻求信息的内在驱动力，对于文本吸引力至关重要，但在自然语言处理领域仍相对缺乏研究。基于Loewenstein的信息缺口理论，我们引入了一个框架，通过量化文本语义结构中的语义信息缺口来建模读者好奇心。我们的方法利用受BERTopic启发的主题建模和持久同调技术，分析由文本片段构成的动态语义网络的演化拓扑结构（连通分量、环、空洞），并将这些拓扑特征作为信息缺口的代理指标。为了实证评估这一流程，我们收集了49名参与者在阅读S. Collins的小说《饥饿游戏》时的读者好奇心评分。随后，我们将该流程提取的拓扑特征作为自变量来预测这些评分，实验结果表明，与基线模型相比，这些特征显著提升了好奇心预测的效果。

    arXiv:2506.11095v3 Announce Type: replace-cross  Abstract: Reader curiosity, the drive to seek information, is crucial for textual engagement, yet remains relatively underexplored in NLP. Building on Loewenstein's Information Gap Theory, we introduce a framework that models reader curiosity by quantifying semantic information gaps within a text's semantic structure. Our approach leverages BERTopic-inspired topic modeling and persistent homology to analyze the evolving topology (connected components, cycles, voids) of a dynamic semantic network derived from text segments, treating these features as proxies for information gaps. To empirically evaluate this pipeline, we collect reader curiosity ratings from participants (n = 49) as they read S. Collins's ''The Hunger Games'' novel. We then use the topological features from our pipeline as independent variables to predict these ratings, and experimentally show that they significantly improve curiosity prediction compared to a baseline mod
    
[^181]: 跨模态RAG：子维度文本到图像检索增强生成

    Cross-modal RAG: Sub-dimensional Text-to-Image Retrieval-Augmented Generation

    [https://arxiv.org/abs/2505.21956](https://arxiv.org/abs/2505.21956)

    提出跨模态RAG框架，通过将查询和图像分解为子维度组件，并结合稀疏与稠密混合检索策略识别帕累托最优图像集合，实现子查询感知的检索增强文本到图像生成。

    

    文本到图像生成日益需要访问特定领域、细粒度且快速演进的知识，而预训练模型无法完全涵盖这些知识，因此需要引入检索方法。现有的检索增强生成（RAG）方法试图通过检索全局相关的图像来解决这一问题，但当没有单一图像能够包含复杂用户查询中的所有所需元素时，这些方法便会失效。我们提出了跨模态RAG（Cross-modal RAG），这是一种新颖的框架，它将查询和图像均分解为子维度组件，从而实现子查询感知的检索与生成。我们的方法引入了一种混合检索策略，将子维度稀疏检索器与稠密检索器相结合，以识别出帕累托最优的图像集合，其中每张图像都贡献了查询的互补方面。在生成过程中，多模态大语言模型被引导选择性地以与特定子查询对齐的相关视觉特征为条件。

    arXiv:2505.21956v4 Announce Type: replace-cross  Abstract: Text-to-image generation increasingly demands access to domain-specific, fine-grained, and rapidly evolving knowledge that pretrained models cannot fully capture, necessitating the integration of retrieval methods. Existing Retrieval-Augmented Generation (RAG) methods attempt to address this by retrieving globally relevant images, but they fail when no single image contains all desired elements from a complex user query. We propose Cross-modal RAG, a novel framework that decomposes both queries and images into sub-dimensional components, enabling subquery-aware retrieval and generation. Our method introduces a hybrid retrieval strategy, combining a sub-dimensional sparse retriever with a dense retriever, to identify a Pareto-optimal set of images, each contributing complementary aspects of the query. During generation, a multimodal large language model is guided to selectively condition on relevant visual features aligned to sp
    
[^182]: 面向僧伽罗语、英语及混合语码银行评论的可解释多语言情感分析

    Explainable Multilingual Sentiment Analysis for Sinhala, English and Code-Mixed Banking Reviews

    [https://arxiv.org/abs/2504.13545](https://arxiv.org/abs/2504.13545)

    本文提出了一个结合SHAP和LIME可解释性技术的多语言情感分析框架，能够对英语、僧伽罗语及僧伽罗语-英语混合语码的银行评论进行情感分类与可解释说明，有效应对低资源语言和混合语码场景下的分析挑战。

    

    金融领域中多语言及混合语码交流的增长为情感分析带来了重大挑战，尤其是在僧伽罗语这类低资源语言中。现有的自然语言处理模型由于标注数据有限、领域词汇缺口以及缺乏透明度而往往表现不佳。本文提出了一种多语言且可解释的情感分析框架，通过分析英语、僧伽罗语以及僧伽罗语-英语混合语码格式的银行客户反馈，来应对低资源语言和混合语码语言带来的挑战。该框架使用包含13,000条涵盖五个关键银行业务方面的、带方面标签的银行评论数据集进行评估。该框架将评论分类为正面、中性或负面情感，并利用SHAP（Shapley加性解释）和LIME（局部可解释的模型无关解释）提供可解释的分析说明。英语情感分类的准确率（原文此处被截断）

    arXiv:2504.13545v2 Announce Type: replace-cross  Abstract: The growth of multilingual and code-mixed communication in the financial sector presents significant challenges for sentiment analysis, particularly in low-resource languages such as Sinhala. Existing NLP models often underperform due to limited annotated data, domain-specific vocabulary gaps, and a lack of transparency. This paper presents a multilingual and explainable sentiment analysis framework that addresses the challenges of low-resource and code-mixed languages by analyzing banking customer feedback in English, Sinhala, and Sinhala-English code-mixed formats. A dataset of 13,000 aspect-tagged banking reviews spanning five key banking aspects is used for evaluation. The framework classifies comments into positive, neutral, or negative sentiment and provides interpretable explanations using SHAP (Shapley Additive Explanations) and LIME (Local Interpretable Model Agnostic Explanations). English sentiment classification is 
    
[^183]: 语言模型对强化学习智能体的心智建模

    Mental Modelling of Reinforcement Learning Agents by Language Models

    [https://arxiv.org/abs/2406.18505](https://arxiv.org/abs/2406.18505)

    本研究首次实证探索了大型语言模型通过推理智能体交互历史来构建其心智模型的能力，并提出了相应评估指标，为利用LLM解释强化学习智能体行为、攻克可解释强化学习（XRL）的关键挑战开辟了新途径。

    

    新兴的语言模型能否忠实地建模决策智能体的智能？尽管现代语言模型已经表现出一定的推理能力，并且在理论上可以潜在地表达token上的任何可能分布，但这些预训练模型所记忆的世界知识如何被用于理解智能体在物理世界中的行为，仍然是一个研究不足的问题。本研究首次实证检验了大型语言模型（LLM）构建智能体心智模型的能力（称为智能体心智建模），即通过从智能体的交互历史中推理智能体的行为及其对状态的影响来实现建模。这项研究可能揭示利用LLM来阐释强化学习智能体行为的潜力，从而应对可解释强化学习（XRL）中的一个关键挑战。为此，我们提出了具体的评估指标，并在不同复杂度的选定强化学习任务数据集上进行了测试。

    arXiv:2406.18505v2 Announce Type: replace-cross  Abstract: Can emergent language models faithfully model the intelligence of decision-making agents? Though modern language models exhibit already some reasoning ability, and theoretically can potentially express any probable distribution over tokens, it remains underexplored how the world knowledge these pretrained models have memorized can be utilized to comprehend an agent's behaviour in the physical world. This study empirically examines, for the first time, how well large language models (LLMs) can build a mental model of agents, termed agent mental modelling, by reasoning about an agent's behaviour and its effect on states from agent interaction history. This research may unveil the potential of leveraging LLMs for elucidating RL agent behaviour, addressing a key challenge in eXplainable reinforcement learning (XRL). To this end, we propose specific evaluation metrics and test them on selected RL task datasets of varying complexity,
    
[^184]: 雇佣一名语言学家！：通过上下文语言描述学习濒危语言

    Hire a Linguist!: Learning Endangered Languages with In-Context Linguistic Descriptions

    [https://arxiv.org/abs/2402.18025](https://arxiv.org/abs/2402.18025)

    LINGOLLM是一种无需训练的方法，通过在提示中展示对看不见语言的语言知识，包括词典、语法书和形态分析的输入文本，从而提高了大型语言模型在处理濒危语言方面的翻译能力。

    

    arXiv：2402.18025v1

    arXiv:2402.18025v1 Announce Type: new  Abstract: How can large language models (LLMs) process and translate endangered languages? Many languages lack a large corpus to train a decent LLM; therefore existing LLMs rarely perform well in unseen, endangered languages. On the contrary, we observe that 2000 endangered languages, though without a large corpus, have a grammar book or a dictionary. We propose LINGOLLM, a training-free approach to enable an LLM to process unseen languages that hardly occur in its pre-training. Our key insight is to demonstrate linguistic knowledge of an unseen language in an LLM's prompt, including a dictionary, a grammar book, and morphologically analyzed input text. We implement LINGOLLM on top of two models, GPT-4 and Mixtral, and evaluate their performance on 5 tasks across 8 endangered or low-resource languages. Our results show that LINGOLLM elevates translation capability from GPT-4's 0 to 10.5 BLEU for 10 language directions. Our findings demonstrate the
    

