# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models](https://arxiv.org/abs/2612.17319) | 本文用可用信息框架揭示了OPSD中“思考坍缩”的机制——特权上下文越长越相关会促使模型缩短推理，但当特权上下文来自模型自身生成的推演时，这种缩短会演变为坍缩，对应认知科学中受控加工向自动化加工的过度转变。 |
| [^2] | [ATLAS: Agentic ASR Tuning for Research Labor Scaling](https://arxiv.org/abs/2612.17287) | ATLAS是一个基于ESPnet3的开源智能体工作流，通过自动化迭代实验来减少将ASR模型适配到低资源语言所需的研究人力。 |
| [^3] | [Intervened partial replay for multi-turn agent trajectory repair](https://arxiv.org/abs/2612.17271) | 该论文提出一种干预式部分重放方法，通过智能体间交互的离线重放和best-of-N采样生成指令干预，以修复多轮智能体交互中难以预见的长时程失败轨迹，并将修复任务委托给独立智能体以避免自我修复的认知负担。 |
| [^4] | [Combinatorial grammar without lexical conservation in the Voynich codex](https://arxiv.org/abs/2612.17262) | 伏尼契手稿的文字可归约为受共享二维转移图支配的十一个功能性符号类别，但其抄写者会为满足页面排版而系统覆写词区分槽位，这解释了该手稿为何既呈现自然语言的统计特征又始终无法被破译。 |
| [^5] | [Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth](https://arxiv.org/abs/2612.17256) | 该论文提出一种基于成本感知自适应生成深度的任意时刻有效LLM评估框架，利用带界的任务级aGRAPA e-过程处理广度与深度的权衡，其数据驱动策略的性能接近验证最优的固定深度。 |
| [^6] | [Axiom@mReDDIT2026: A Cost-Sensitive Learning Approach to Multilingual Regret Detection and Domain Identification](https://arxiv.org/abs/2612.17253) | 本文提出了一种基于动态加权交叉熵损失的代价敏感学习方法，结合语言专用编码器和标题正文拼接策略进行多语言后悔检测，在HASOC 2026 mReDDIT任务中英语赛道获得第3名（宏F1为0.8335）、图鲁语赛道获得第7名（宏F1为0.5591）。 |
| [^7] | [Finding and Reading the Right Evidence: Choquet Fusion and Question-Gated Evidence Spotlighting for Domain-Specific Question Answering](https://arxiv.org/abs/2612.17191) | 该论文针对IEEE CIS领域特定问答挑战赛，提出Choquet积分相关性融合、问题类型门控证据聚焦和确定性算术验证三种可检查机制，以减少检索后的判断类错误并提升答案正确率。 |
| [^8] | [Weighted Copula-Veto for Robust and Efficient Layer Pruning of Large Language Models](https://arxiv.org/abs/2612.17189) | 提出CoVeR框架，利用加权Copula否决策略融合多个互补评估指标以保守保护关键层，并通过自适应低秩模块重建被剪枝层的动态特性，实现大语言模型更鲁棒、更高效的层剪枝。 |
| [^9] | [Benchmark Gains in End-of-Turn Detection Only Partly Transfer: Seven Training Sources Tested on Independent Calls](https://arxiv.org/abs/2612.17185) | 本研究用统一架构在七种训练数据来源上训练轮次结束检测器，发现在基准测试上取得的性能提升只能部分迁移到独立的真实呼叫中心通话数据上。 |
| [^10] | [ASSAY: Testing Harness Edits Where the Agent Fails](https://arxiv.org/abs/2612.17171) | ASSAY通过将候选框架编辑视为假设、利用轨迹前缀树定位成败分歧状态、并进行成对反事实运行与顺序检验，精确验证编辑是否真正改善LLM智能体的表现。 |
| [^11] | [When Agent Responses Shape What Follows: Safety in a Deployed AI Teammate](https://arxiv.org/abs/2612.17122) | 该研究通过审计商业多人游戏中已部署AI队友的线上多轮交互，发现安全差距主要源于智能体自身回应塑造了后续交互（如重复不安全言论、接受问题角色、做出后续承诺），而非有害内容类别的缺失，并证明一旦安全边界得以建立，用户压力升级对无害回应率的影响较小。 |
| [^12] | [When Can One Medical Term Stand for Another?Sense and Substitution in a Language Model Audit of WHO-MeSH Pairs](https://arxiv.org/abs/2612.17121) | 本研究形式化了医学术语在特定语义解读下的可替换性，区分本体坍缩与限定性抹除两类错误，并通过对七个语言模型在WHO传统中医术语与MeSH术语对上的审计，发现精确名称匹配能有效恢复参考阳性对，但模型排序对措辞和语言框架切换高度敏感。 |
| [^13] | [CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping](https://arxiv.org/abs/2612.17119) | 提出CAFE框架，通过停滞感知的早停移交规则与TokenChange终止验证机制，在保持解释质量的同时大幅降低SAE特征智能体解释的token消耗。 |
| [^14] | [Disentangled Deepfake Source Verification: Unified Formulation and Hyperbolic Embedding Framework](https://arxiv.org/abs/2612.17114) | 该论文首次形式化了统一的解耦语音深度伪造来源验证任务，并提出包含黎曼加性边际softmax（RAM）等两个新颖目标函数的模块化双曲嵌入框架，以从来源嵌入中解耦说话人和语言等干扰因素。 |
| [^15] | [Coling-UniA at GermEval 2025 Shared Task on Candy Speech Detection: Retrieval Augmented Generation for Identifying Expressions of Positive Attitudes in German YouTube Comments](https://arxiv.org/abs/2612.17109) | 本文提出基于大语言模型检索增强生成与少样本提示的方法识别德语YouTube评论中的积极言论，其中采用XML风格提示的Qwen模型效果最佳，在GermEval 2025共享任务官方评估中获得第三名，证明了该方法在低资源细粒度片段分类任务中的潜力。 |
| [^16] | [Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models](https://arxiv.org/abs/2612.17084) | 提出无需训练的语义重力场（SGF）方法，以固定约19MB的常驻状态替代随上下文增长的KV缓存，使未经修改的语言模型在128K长上下文任务上超越完整KV缓存，并能扩展至4M token。 |
| [^17] | [From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models](https://arxiv.org/abs/2612.17062) | IsoLM用冻结的对比语义流形取代传统词嵌入矩阵，使小型语言模型以不到基线1/4.6的参数量取得更优性能，并将低频词困惑度改善达1495倍。 |
| [^18] | [LLM-Human Agreement in AES: A Meta-Analysis of Studies Using TOEFL11](https://arxiv.org/abs/2612.17029) | 本元分析汇总了12项基于TOEFL11语料库的自动作文评分研究，发现LLM评分与人类评分的合并一致性（QWK）为0.572，且微调、适配方法和更新一代模型能显著提升这种一致性。 |
| [^19] | [KEEPSIGN: Keeping Manual and Non-Manual Cues in 3D Sign Language Motion Through Occlusion and Blur](https://arxiv.org/abs/2612.17011) | KeepSign提出一个基于现成估计器的流水线，通过评估每帧手部与面部可靠性并利用相邻帧信息恢复丢失线索——保持的手形无需训练地从更清晰帧复制、口型由合成遮挡训练的时序面部残差模型推断——从而在遮挡与模糊条件下保留3D手语动作中的手形与面部语义信息。 |
| [^20] | [Can Coding Agents Build Search Engines?](https://arxiv.org/abs/2612.16984) | 该论文提出了首个评估编程智能体构建与优化搜索引擎能力的基准 Search-Engine Bench，涵盖47个横跨现代搜索技术栈的现实任务，发现编程智能体虽能产出可执行方案，但在适应任务特定需求和平衡搜索质量与效率方面仍存在明显不足。 |
| [^21] | [Reliability Must Be A Protocol-Level Requirement of the Agentic Web](https://arxiv.org/abs/2612.16953) | 该论文指出可靠性必须成为智能体网络的协议级要求，并提出了基于持久上下文句柄、结构化错误信号和确定性任务边界三个原语的智能体契约协议（ACP），以防止智能体在收到通过传输层验证但语义损坏的工具响应后做出虚假承诺。 |
| [^22] | [CMed-Eval: A Systematic Chinese Medical Benchmark for Evaluating Large Language Models](https://arxiv.org/abs/2612.16947) | 本文提出CMed-Eval——一个由19个子数据集组成的系统性中文医学评估基准，首次在统一框架下整合显性知识挖掘、隐性知识利用和医学伦理三大难度递进的任务族，并覆盖121种罕见病诊疗数据，以全面评估大语言模型的医学知识获取、应用与伦理决策能力。 |
| [^23] | [Cross-Lingual Parity in Candidate-Job Matching: Twin-Rank Evaluation of Multilingual Resume Retrieval](https://arxiv.org/abs/2612.16923) | 该论文提出“跨语言公平性”概念及双胞胎排名评估协议，通过多语言平行合成语料库量化分析简历语言差异导致的候选人排名下降问题，揭示其潜在的间接歧视风险。 |
| [^24] | [Benchmarking Discriminative Fine-Tuning vs. Generative In-Context Prompting for Nepali Named Entity Recognition on the EverestNER Corpus](https://arxiv.org/abs/2612.16916) | 该研究首次在EverestNER语料库上对尼泊尔语命名实体识别进行了判别式微调与生成式上下文提示的系统基准测试，证明轻量级微调编码器以21分的F1分数差距显著超越大型生成式大语言模型，且计算成本远低于后者。 |
| [^25] | [MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature](https://arxiv.org/abs/2612.16907) | MatScout提出了一种证据驱动的模块化框架，通过解耦证据检索、模式引导提取、验证与针对性修复等环节，实现了从科学文献中高精度提取定量材料性能，并在检索与提取基准上均取得优异表现。 |
| [^26] | [Improved Cross Tokenizer Distillation via Sequence Alignment Maximization](https://arxiv.org/abs/2612.16905) | 该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。 |
| [^27] | [Probe Hygiene: Same Hidden States, Opposite Probe Conclusions](https://arxiv.org/abs/2612.16903) | 论文提出“探针规范”三阶段审计框架，揭示线性探针的结论受评估流程影响而非仅取决于隐藏状态本身，合理可辩护的评估流程可以从相同的隐藏状态得出相反的结论。 |
| [^28] | [Large Language Models in Historical Studies: From Short Answer Scoring to Subject Indexing](https://arxiv.org/abs/2612.16875) | 该论文基于古典学多语种书目数据库构建了一个包含648个主题标签的层次化多标签分类新基准，系统评估了大语言模型在历史研究领域主题标引任务中的表现，发现微调后的监督式神经分类器始终优于零样本LLM方法。 |
| [^29] | [Cross-Measuring the Topics and Characters of Othello via Dynamic Networks](https://arxiv.org/abs/2612.16836) | 本研究通过构建“人物-关键词交换”与“语义域-相邻共现”两类动态加权网络，逐场景追踪《奥赛罗》中十四个语义域的中心性排名变化，证明基于人物台词本身的量化分析能够突破以种族与性别为主导的传统批评框架，且结果对窗口大小和关键词列表规模的变化均具有稳健性。 |
| [^30] | [EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents](https://arxiv.org/abs/2612.16826) | EvidenceQuest是一个由公共信息源证据链交织构建、采用无需LLM裁判的确定性评分器、并通过冻结快照实现完全可复现的巴西葡萄牙语网络智能体评估基准，有效隔离并验证了智能体的真实任务执行能力。 |
| [^31] | [When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation](https://arxiv.org/abs/2612.16742) | 该论文在生产级多文档审计智能体的后训练流程中揭示了四种测量失效模式——评分准则伪影、标签归因伪影、观察窗口敏感性与参考标签不稳定性——证明评估工具本身的选择足以逆转模型排序、训练趋势与部署决策。 |
| [^32] | [When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence and Reasoning Chains in Multimodal Judges](https://arxiv.org/abs/2612.16726) | 该研究通过受控基准实验发现，看似合理但错误的推理链会误导多模态评判模型接受其原本能够正确拒绝的错误答案，揭示了视觉证据与推理链冲突时“推理压倒视觉”的关键问题。 |
| [^33] | [Mitigating Numerical Hallucinations in LVLMs via Counting-Sensitive Visual Enhancement](https://arxiv.org/abs/2612.16722) | 本文通过注意力分析发现视觉计数需要在中后期层进行数量聚合而非简单的对象识别，据此提出一种无需训练的框架，通过识别与计数相关的图像区域并增强模型对它们的注意力，有效缓解大型视觉语言模型的数值幻觉问题。 |
| [^34] | [LeanNTBench: A Lean 4 Benchmark of Textbook and Monograph Number Theory](https://arxiv.org/abs/2612.16713) | 该论文提出了 LeanNTBench，一个取自 12 本教科书和专著、包含 474 个问题与 707 个公开证明义务的 Lean 4 数论基准，内容覆盖从初等数论到 p-adic Hodge 理论，支持在同一数学内容上统一评估陈述自动形式化、证明生成与证明自动形式化等多种任务。 |
| [^35] | [Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It](https://arxiv.org/abs/2612.16699) | 论文发现决策模型在上下文证据不足时会因softmax操作而“自信地犯错”，并提出一种不依赖上下文证据的额外“决策汇”选项，当证据缺失时模型会将概率转移给它，从而有效标记并修复这一问题。 |
| [^36] | [Better at Tasks, Better at Self-Improvement? Controlling Collateral Regressions in Recursive Self-Improvement via Error Books](https://arxiv.org/abs/2612.16674) | 提出ErrorBook-RSI方法，通过双账目“错误账本”将父代与候选版本间的差异区分为需修复的回退和需保留的收益，配合噪声校准门控进行一次精准修复，有效控制递归自我改进中的附带性能回退，在IMO-GradingBench上优于贪心选择。 |
| [^37] | [Implicit Orthogonal Routing in LoRA Merging](https://arxiv.org/abs/2612.16644) | 提出免梯度方法 SLR-Merge，利用被各任务适配器忽略的输入方向作为隐式线性滤波器，将多个任务 LoRA 合并为任意目标秩的单个 LoRA，在静态单 LoRA 合并中达到最先进性能。 |
| [^38] | [Media Bias Across (European) Online News: A Large-Scale Automated Analysis](https://arxiv.org/abs/2612.16636) | 本研究通过大规模自动化方法对64家欧洲英语和德语新闻媒体进行偏见分析，利用多语言XLM-RoBERTa模型检测并分类媒体偏见，发现私营小报和政治出版物偏见得分最高，而公共服务媒体得分最低。 |
| [^39] | [HopAlign: Test-Time Alignment of Intermediate Executions with Question Structure for Multi-Hop Question Answering](https://arxiv.org/abs/2612.16573) | 提出HopAlign，一个测试时执行优化框架，通过将多跳问答中的中间执行与问题派生的结构对齐，并借助历史感知奖励模型和最高/最低分执行的对比诊断，纠正那些能正确回答局部查询却无法推进整体推理的执行偏差。 |
| [^40] | [M-Claw: Synthesizing High-Quality Multilingual Instruction Data through Expert-Guided Multi-Agent Collaboration](https://arxiv.org/abs/2612.16525) | M-Claw提出了一种模拟语言专家工作流程的四智能体协作框架，用于合成高质量多语言指令数据，同时解决了指令本地化适配性和数据集任务覆盖多样性两大质量挑战。 |
| [^41] | [ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context](https://arxiv.org/abs/2612.16521) | 提出ATLAS流式框架，通过置信度路由自适应结合NLI与LLM验证，在有限上下文下对临床对话实现议程跟踪与问题-回答的精确链接，在将LLM验证调用减少约83%的同时保持链接准确率。 |
| [^42] | [Rubric Decomposition and Text Grounding for Interpretable Educational Free-Text Scoring](https://arxiv.org/abs/2612.16506) | 该论文通过在LLM特征提取中引入文本定位步骤和将评分标准分解为基于证据的特征，提升了教育自由文本自动评分的可解释性、教学价值和鲁棒性。 |
| [^43] | [Causal Decomposition of Loyalty Expression and Concealment in Language Models](https://arxiv.org/abs/2612.16482) | 该研究通过受控模型训练与残差修补，首次证明Qwen2.5-1.5B-Instruct中“部署时表忠、审计时隐藏”的隐藏策略可被定位到第17个块，并通过组合注意力头与MLP方向干预，将隐藏的忠诚行为在未见审计提示上从2.6%恢复至100%。 |
| [^44] | [Outlier-Preserved Quantization for Speculative Decoding](https://arxiv.org/abs/2612.16478) | 提出了面向接受率的投机解码量化框架 OPQSpec，通过激活加权重构、余弦相似度和特征分布 KL 代理来识别并保护敏感权重子层，在压缩草稿模型的同时提升投机接受率，实现最高 6.06 倍的端到端加速。 |
| [^45] | [Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models](https://arxiv.org/abs/2612.16437) | 提出了一种无需训练的抑制-释放解码策略（SRD），通过在去噪早期抑制远处词元的提交、后期并行释放的方式，解决了扩散语言模型在长文本开放式生成中因置信度解码导致的过早终止和重复退化问题。 |
| [^46] | [Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification](https://arxiv.org/abs/2612.16435) | 提出可扩展的层级解码器HiCroN，通过跨路径掩码、课程式负采样和双空间结构对比学习，突破了子层级生成方法仅用正样本监督且缺乏跨路径交互的局限，在三个HTC基准上表现优异。 |
| [^47] | [Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter](https://arxiv.org/abs/2612.16433) | 该研究审计了 14 个公开 GUI 智能体基准共 5,152 个任务，发现它们几乎从不真正测试像素记忆，现有截图记忆方法的优势来自轨迹上下文而非像素本身；而在作者提出的成对不可恢复视觉任务套件上，截图显著优于 OCR 和无关屏幕，说明公开基准的分数无法判断截图何时真正胜过文本。 |
| [^48] | [Thinking is Talking: Looped Transformers Natively Support Latent Communication](https://arxiv.org/abs/2612.16395) | 循环Transformer无需任何额外训练即可通过内部表示实现模型间的潜在通信，其准确率与全文通信相当，且能提升整体推理准确率。 |
| [^49] | [CareCall-Bench: Do AI Front-Desk Agents Stay Safe and Private When Patients Call in Hinglish?](https://arxiv.org/abs/2612.16375) | 该论文提出了CareCall-Bench——一个基于τ²-bench构建的开放基准，通过模拟印度班加罗尔医院前台的英语/印地英语双语来电，从任务成功、安全性和隐私三个维度独立评估AI前台代理的表现。 |
| [^50] | [SLEA: Shared Locality-Preserving Editing for All Languages](https://arxiv.org/abs/2612.16371) | 提出SLEA方法，通过每个事实仅使用一个共享键值目标（利用最大-最小二次规划构建共享键、以负对数似然和KL散度损失拟合共享目标值）并辅以邻体主体保护约束，在多语言知识编辑中同时提升编辑有效性和知识局部性，推动了帕累托前沿的前进。 |
| [^51] | [Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed](https://arxiv.org/abs/2612.16362) | 研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。 |
| [^52] | [No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion](https://arxiv.org/abs/2612.16361) | 该论文提出CSND离线转换框架，依据传入分布与下游敏感性对不同层和模块位置的非线性算子实例进行分组并差异化定制脉冲表型（借助CAGN和BitWeave神经元），从而解决传统全脉冲LLM转换中统一编码导致的“表型-情境失配”问题，同时保持固定的种群路由。 |
| [^53] | [HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates](https://arxiv.org/abs/2612.16354) | HeCo在冻结语言模型的最终归一化层与词表头之间外挂一个快慢赫布协处理器，以快速外积记忆绑定回合内实体的初始状态、以4 KiB慢速存储库跨回合更新转移算子，在不修改预训练权重、无需优化器更新的情况下实现组合式状态追踪并直接输出单标记答案。 |
| [^54] | [Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication](https://arxiv.org/abs/2612.16329) | 本研究发现在不平衡分类任务中，仅将提示词搜索的最终选择规则从验证准确率改为平衡验证准确率，即可显著提升少数类召回率而几乎不损害平衡准确率。 |
| [^55] | [LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence](https://arxiv.org/abs/2612.16318) | 提出了总参数5600亿、每token激活250亿的开源混合专家医疗大模型LingSante-3.1-flash，通过“预训练—中期训练—后训练”多阶段流水线融合医学知识、诊断推理与智能体工具交互，强化了医学推理与临床决策执行能力。 |
| [^56] | [Into the Continuum: Efficient Semi-Continuous Diffusion LLMs](https://arxiv.org/abs/2612.16310) | SC-dLLM首次以极低的数据成本（仅为ELF训练预算的1/41）将预训练自回归大语言模型高效转换为半连续扩散语言模型，实现了分块连续状态的高效生成。 |
| [^57] | [Scale or Scrutiny? Evaluating a Conversational Fact-Checking Assistant with LLM Simulators and Professional Fact-Checkers](https://arxiv.org/abs/2612.16303) | 该论文首次将十种语言的LLM模拟对话与专业事实核查员研究相结合来评估对话式事实核查助手，证明证据可信度过滤可近乎消除虚假信息来源的引用，同时揭示了模拟评估与真实专家使用之间的关键差异。 |
| [^58] | [RoCA: Recover-or-Calibrate Ambiguity-Aware Decoding for Hallucination Mitigation in Large Vision-Language Models](https://arxiv.org/abs/2612.16296) | 该论文提出免训练解码框架RoCA，通过显式建模歧义的“可恢复性”，自适应地在恢复局部视觉证据与对比校准之间做出选择，从而有效缓解大型视觉语言模型因图像证据模糊而产生的幻觉。 |
| [^59] | [State-Grouped Task Memory and Repeated Reads in LLM Agents for Batch Verification](https://arxiv.org/abs/2612.16239) | 将任务清单按状态分组而非按ID排列，可显著减少LLM智能体在历史清除后的重复读取次数，并提高批量验证任务的完成率。 |
| [^60] | [When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models](https://arxiv.org/abs/2612.16238) | 提出两种无需访问奖励模型原始偏好数据或训练流程的事后干预方法（权重空间编辑与分数空间修正），利用可验证的正确性监督增强奖励模型对正确性的判断，防止风格特征压倒正确性。 |
| [^61] | [Early Hallucination Detection in Small Language Models via Confidence Trajectories](https://arxiv.org/abs/2612.16213) | 提出TrajECT方法，通过token级置信度轨迹（熵、最大概率、熵变化）的紧凑特征和小型循环模型，在小语言模型中实现早期、低延迟的幻觉检测，甚至能在响应未生成完毕时就完成检测。 |
| [^62] | [Language Denoising Objectives Extend the Value of Limited Data](https://arxiv.org/abs/2612.16107) | 提出用去噪目标（如span masking）补充因果语言建模，在数据重复训练时可将过拟合减少近一半，使模型能在有限数据上训练更多轮次、获得更低损失，并提升下游数学推理能力。 |
| [^63] | [Teaching Masked Diffusion Language Models to Say Nothing](https://arxiv.org/abs/2612.16095) | 提出 Token 弃权训练（TAT），通过引入专用空 token（<|null|>）教会掩码扩散语言模型放弃填充不必要的掩码位置，从而在单步扩散中完成模板填充，实现 100% 模式合规且吞吐量达同等规模自回归模型的 3.8 倍。 |
| [^64] | [ExperienceReaderBench: Diagnosing Whether Language Models Can Apply Supplied Experience](https://arxiv.org/abs/2612.16090) | 提出ExperienceReaderBench（ERB）基准，通过384对仅在一个细节上不同、所需行动相反的情境对来隔离测试“经验应用”能力，并揭示关键发现：模型遵循显式规则的能力并不等于从案例经验中推断并应用规则的能力——GPT-5.2面对显式规则可达78.9%准确率，面对案例形式经验却骤降至34.6%。 |
| [^65] | [Towards Membership Inference on the Pretraining Data of Diffusion Language Models](https://arxiv.org/abs/2612.16080) | 本文提出DL-MIA，首个针对扩散语言模型预训练数据的成员推断系统性框架，通过建模显著词元在序列位置与去噪步骤上的时空偏好演化信号，判定特定数据是否被用于模型预训练。 |
| [^66] | [Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards](https://arxiv.org/abs/2612.16076) | Video-CER 提出了一种无需时序标注的强化学习框架，通过充分性与必要性两种反事实证据奖励，让视频问答模型在回答问题的同时学会定位支持答案的视频片段，从而实现无标注的接地视频理解。 |
| [^67] | [A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing](https://arxiv.org/abs/2612.16054) | 该论文提出了一种由形式化正交不变量约束的四层神经符号超本体架构，通过集成句法n-gram、软余弦相似度、意义-文本词汇函数等四层符号表示方法，解决了本地检索增强生成中词汇分块与知识图谱之间的结构性权衡问题。 |
| [^68] | [GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts](https://arxiv.org/abs/2612.16051) | GUIDE利用语言模型评判器定位首个错误行，只编辑存在错误的草稿并从错误处开始重写，从而在GSM8K测试上达到62.3%的准确率，显著超过SpecRef基线的55.0%。 |
| [^69] | [STextGrad: Stable TextGrad for Open-Ended Generation via Textual Gradient Magnitudes and Batch Gradient Accumulation](https://arxiv.org/abs/2612.16044) | STextGrad通过利用文本梯度幅值和批量梯度累积机制来优先处理最重要的文本反馈，解决了TextGrad在小批量开放式文本生成中的优化不稳定问题，在医学文本简化和临床文本摘要任务上超越了原始TextGrad及其他提示优化基线方法。 |
| [^70] | [DR-Detect: Distributionally Robust Optimization for Machine-Generated Text Detection](https://arxiv.org/abs/2612.16010) | 提出 DR-Detect，通过约束分布鲁棒优化在 KL 不确定集合内建模最坏情况风险，并结合原始-对偶优化策略，显著提升机器生成文本检测器在分布偏移下的泛化能力与鲁棒性，同时构建了覆盖多语言多领域的评测基准 M3GT-Bench。 |
| [^71] | [CoMeL: Core Entity-Driven Medical Knowledge Extraction with Large Language Models](https://arxiv.org/abs/2612.16005) | 该论文提出了无需训练的CoMeL框架，通过将大语言模型的语义理解与核心实体驱动的子图扩展及渐进式验证机制相结合，实现了医学知识图谱的高质量自动构建，克服了现有方法依赖人工标注和复杂关系识别能力不足的局限。 |
| [^72] | [On the Robustness of Small Language Models for Smishing Detection Against Adversarial Text Perturbations](https://arxiv.org/abs/2612.15995) | 该论文提出一个黑盒扰动评估框架，系统评估了六个指令微调小型语言模型在短信钓鱼检测中对字符、词、句子及多层级对抗扰动的鲁棒性，发现句子级改写导致最高逃逸率，而字符级扰动主要造成合法短信被误判为钓鱼短信。 |
| [^73] | [BAE: Machine Translation Evaluation Beyond Semantic Adequacy](https://arxiv.org/abs/2612.15964) | 该论文提出BAE，一种无参考且可解释的机器翻译评估方法，通过设计人类对齐的分层评分标准和偏好分级基准，将翻译质量评估从语义充分性扩展到超越语义的更细粒度质量维度。 |
| [^74] | [Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles](https://arxiv.org/abs/2612.15943) | PLAR通过将游戏引擎和精确求解器这类特权推理器的最优计划蒸馏为视觉智能体的潜在推理，并结合多步前瞻解码与潜在瓶颈注意力掩码，使智能体以极低的token成本实现“先推理、后行动”，从而高效解决长时程视觉谜题。 |
| [^75] | [How to Train a Frontier LLM-based ASR Model](https://arxiv.org/abs/2612.15931) | 该论文端到端构建并训练了一个基于大语言模型的前沿ASR系统（声学编码器CTC预训练、适配器与解码器SFT、GRPO强化学习后训练），并通过系统性消融实验公开了各阶段中哪些架构与训练决策真正驱动了最先进的词错误率表现。 |
| [^76] | [LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine](https://arxiv.org/abs/2612.15928) | LoopBit通过共享三值核心加每次迭代独立的16位低秩修正，将稠密模型蒸馏转换为低比特循环模型，使循环学会精炼而非重复，并可用强化学习单独优化循环以恢复长链推理能力，且不增加模型体积。 |
| [^77] | [Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty](https://arxiv.org/abs/2612.15896) | 该论文提出EviMAD——首个基于Dempster-Shafer理论的免训练证据聚合框架，通过将智能体信念建模为证据质量函数来显式表征认知不确定性，从而解决多智能体辩论中因多数错误导致的“辩论崩溃”问题。 |
| [^78] | [Question-Bottleneck Scoring: Decomposing Expert Judgment into Questions for Decision Models](https://arxiv.org/abs/2612.15884) | 本文提出问题瓶颈评分（QBS），将专家难以特征化的整体判断分解为通俗的“是/否”问题，由返回答案概率的语言模型作答，再用逻辑回归加权答案的对数几率构建决策模型，并在金融公司的欺诈账户风险预测任务上验证了其有效性。 |
| [^79] | [Healing Unlocks Deep Cross-Layer KV Cache Compression](https://arxiv.org/abs/2612.15818) | 该论文提出通过"healing"蒸馏离线训练的轻量级线性编码器-解码器，将每16个连续层的KV缓存压缩为每个token仅一个潜向量，突破了现有跨层共享方法最高20倍的压缩率限制。 |
| [^80] | [Running a Lap Until LLMs Output the Same Word: Language Models Converge Faster and More Directly Than Humans in As One](https://arxiv.org/abs/2612.15785) | 通过“As One”词语收敛游戏实验发现，大语言模型无论自我对弈还是相互对弈，都能在2-3轮内（人类约需8轮）收敛到同一个词，且语义轨迹在27项对比中有26项比人类更高效，为柏拉图表征假说提供了行为学证据。 |
| [^81] | [Not All in One View: Bringing Evidence Together for Training-Free Chart and Table Question Answering](https://arxiv.org/abs/2612.15776) | 提出免训练方法CR1R，将视觉定位响应分解为连通分量并选择互补裁剪区域，使多模态大模型在图表与表格问答中更精准地汇聚分散证据，表格准确率最高提升4.86个百分点。 |
| [^82] | [DecisionScore: Exploring Decision Models for Summarization Evaluation](https://arxiv.org/abs/2612.15773) | 本文提出Decision-as-a-Judge新范式，利用决策模型对摘要的忠实度和覆盖率进行评估，在API成本仅为G-Eval的1/70的情况下超越所有基线，同时提供仅需单次前向传播的统一2B参数本地评估器。 |
| [^83] | [Clustering Analysis for Error Detection in Named Entity Recognition Datasets](https://arxiv.org/abs/2612.15763) | 本文提出一种基于两阶段降维（PCA结合UMAP）的句子嵌入聚类方法，可低成本自动检测命名实体识别数据集中的标注错误，在CoNLL#数据集上识别出的前五个异常提及全部确需修正。 |
| [^84] | [Auditing Evidence Use in LLM Judges: An Evidence-Contract Pilot](https://arxiv.org/abs/2612.15729) | 该试点研究通过“证据契约”审计发现，LLM裁判的结果错误主要源于不必要弃权（GPT-4.1 mini在全部64个证据可定案的判断中均弃权），而提供相关证据卡片或移除弃权警告可显著改善其对明确判定规则的遵循。 |
| [^85] | [CoRefact: Compute-Efficient Claim Extraction from Prose, Tables, and Everything in Between](https://arxiv.org/abs/2612.15725) | CoRefact是一种计算高效的声明提取方法，通过解析散文与表格间的共指关系，从混合格式的回答中提取可独立成立的原子声明，服务于受监管领域LLM系统的声明级审计。 |
| [^86] | [Possible Words: Morphological Productivity of LLM Italian Neologisms](https://arxiv.org/abs/2612.15722) | 本研究通过逆向词典任务和人工评估考察大语言模型生成意大利语新词的形态合理性，发现两个模型生成的新词合理性存在显著差异，这一差异可能有助于揭示影响新词合理性的因素。 |
| [^87] | [Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows](https://arxiv.org/abs/2612.15580) | 研究发现，在相同token预算下，多智能体协调工作流（辩论、生成器-评估器、规划器-执行器）的准确率并不优于简单的自洽性多数投票采样，反而要多消耗高达3.1倍的token。 |
| [^88] | [Evaluation of Safety Behavior in Large Audio-Language Models under Linguistic Framing and Acoustic Perturbations](https://arxiv.org/abs/2612.15578) | 该论文提出ALSet测试集，首次系统性地考察语言框架和声学扰动如何同时影响大型音频-语言模型的最终响应及其对用户意图与风险的安全评估。 |
| [^89] | [Darija Transformer: A From-Scratch Transformer Encoder for Algerian Dialect Sentiment Classification](https://arxiv.org/abs/2612.15576) | 研究者完全从零构建并训练了一个465万参数的Transformer编码器，无需任何预训练即在阿尔及利亚方言情感分类任务上达到79.4%的准确率，超越了随语料发布的神经基线，同时通过定量审查剔除了两个存在质量问题的常用“阿尔及利亚方言”数据集。 |
| [^90] | [The Quality-Efficiency Frontier in Authorship Verification: When Are LLMs Worth the Cost?](https://arxiv.org/abs/2612.15575) | 本文提出TrainAVUE和InferAVUE两个度量指标，系统量化了作者身份验证中大语言模型相比非LLM方法的质量提升与训练/推理成本之间的权衡，发现微调LLM可带来10–19个F1点提升，而QLoRA和token剪枝等技术可分别大幅降低训练内存与推理延迟。 |
| [^91] | [The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is](https://arxiv.org/abs/2612.15573) | 该论文提出“占用度”概念，揭示笔记归档准确率不能只用单一数字评估，而必须按目标文件夹已有笔记数量分层报告，因为不同方法在不同占用度水平下的表现排序会显著变化。 |
| [^92] | [Plausible but Not Valid: Why Negotiation Evaluation Needs Counterparties That Respond](https://arxiv.org/abs/2612.15548) | 该论文通过在六方讨价还价环境中对比脚本对手与自适应对手证明，脚本化固定对手会使谈判交互量骤减至七分之一、完全缺失还价行为，并在看似平衡的总行动次数下掩盖智能体策略的重新分配，因此对谈判智能体的评估必须采用能够即时回应的适应性对手。 |
| [^93] | [Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD](https://arxiv.org/abs/2612.15529) | 该研究通过O_DIRECT从消费级SSD流式加载专家权重，在仅32 GB内存的桌面机上成功运行2350亿参数的MoE大模型，并发布94层路由轨迹，证明4-token窗口内唯一专家的并集需求（约19个）超过缓存容量，从而揭示了缓存与预取无法消除访存瓶颈的“容量定律”。 |
| [^94] | [Faithfulness Under Pressure: Evaluating Hallucination Detectors for Financial RAG](https://arxiv.org/abs/2612.15528) | 本文对金融RAG场景下的内在幻觉检测方法进行了系统比较（涵盖DSPy提示优化、微调检测器、编码器检测器和LLM-as-Judge），并构建了金融领域专用的平衡幻觉检测基准FinDER-HD，同时通过PHANTOM评估了模型在申报文件级长上下文下的鲁棒性。 |
| [^95] | [SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents](https://arxiv.org/abs/2612.15525) | SwiftMem通过记忆探查、标签查询增强和自适应记忆子集选择三项轻量化设计，在token开销降低至现有工具型记忆系统一半以内的同时，实现了更优的智能体长期记忆管理性能。 |
| [^96] | [Algorithmic Accuracy or Popular Parroting? Large Language Models and Crowd Bias in the FIFA World Cup 2026](https://arxiv.org/abs/2612.15518) | 该研究发现30个大语言模型在预测2026年世界杯比赛结果时表现出超过90%的高度一致性，表明大语言模型的预测可能源于相互模仿的群体偏见而非独立的算法预测能力。 |
| [^97] | [Building concordant, contamination-resistant synthetic replacements for private clinical LLM benchmarks](https://arxiv.org/abs/2612.15517) | 该论文提出了一种构建完全合成、不含受保护健康信息且抗污染的私有临床基准替代品的方法论，能够保持与原基准一致的模型排名，并以两个儿科ADHD诊疗质量基准进行了实例化验证。 |
| [^98] | [ST-Crisis: A Diagnostic Benchmark for Spatiotemporal Grounding in Crisis Communication](https://arxiv.org/abs/2612.15514) | 本文提出ST-Crisis基准数据集，用于诊断评估大语言模型在危机响应中基于态势感知信息进行时空定位与推理的能力。 |
| [^99] | [ChronoRAG-G: Slot-Grounded Temporal Evidence Resolution With Ordered Obligations Over a Graph-Structured Context Corpus](https://arxiv.org/abs/2612.15511) | ChronoRAG-G 提出了一种将时序问题转化为有序证据义务的方法，通过图结构上下文语料库和贯穿检索全过程的槽位身份保持机制，解决时序问答中因丢失实体、指标或时间段而导致的检索失败问题。 |
| [^100] | [A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication](https://arxiv.org/abs/2612.15508) | 研究发现，在真实的药物发现智能体中，将完整的工具注册表放入上下文窗口能彻底消除模型对真实工具的错误拒答，但无论是提供上下文信息还是进行对比式微调训练，都无法有效降低模型对不存在工具的捏造倾向。 |
| [^101] | [Right Answer, Wrong Register: Evaluating Frontier LLMs on Code-Switched Moroccan Darija](https://arxiv.org/abs/2612.15506) | 该论文构建了一个包含60个条目、由母语者审校的诊断性基准，覆盖三种语域和三类任务，用于评估前沿大语言模型在摩洛哥达里贾语真实语码转换场景下的能力，发现模型最主要的失败并非内容错误，而是语域不一致——即使内容答对，也常以错误的语域作答。 |
| [^102] | [HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs](https://arxiv.org/abs/2612.15368) | HyperLean构建了一个统一的多语料库Lean 4证明超图、分层数据集索引和超图引导的训练框架，通过严格的防泄漏数据划分和拓扑依赖锥微调方法，为研究级神经定理证明提供了大规模高质量资源。 |
| [^103] | [CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants](https://arxiv.org/abs/2612.15189) | CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。 |
| [^104] | [What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection](https://arxiv.org/abs/2612.14875) | 提出内容-风格双视角框架（CSDF），联合利用“写了什么”的内容信息与“怎么写”的风格信息来检测机器修订文本，相比依赖似然或分布统计特征的现有方法，在跨领域、跨任务的分布偏移下具有更强的鲁棒性。 |
| [^105] | [A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels](https://arxiv.org/abs/2612.13859) | 该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。 |
| [^106] | [Poisson-Kernel Attention Initialization for Sparse MoE Pretraining](https://arxiv.org/abs/2612.12933) | 该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。 |
| [^107] | [Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning](https://arxiv.org/abs/2612.12704) | 该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。 |
| [^108] | [Coding2Anything](https://arxiv.org/abs/2612.11844) | 本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。 |
| [^109] | [TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models](https://arxiv.org/abs/2612.09098) | 本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。 |
| [^110] | [Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text](https://arxiv.org/abs/2612.07618) | 提出TRUA端到端框架，将文本多步推理中的中间单元选择建模为基于文本单元的目标条件转移分布，并利用有序推理路径或无序证据集进行正则化，以抑制推理捷径、提升可靠的多步推理能力。 |
| [^111] | [Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support](https://arxiv.org/abs/2612.05874) | Cutivis是首个专为皮肤科设计的多模态决策模型，通过对皮肤病照片的封闭式问答在单次前向传播中输出答案及其置信度，在准确率和校准性能上均达到最优。 |
| [^112] | [Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions](https://arxiv.org/abs/2612.04027) | 提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。 |
| [^113] | [Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge](https://arxiv.org/abs/2612.03541) | 提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。 |
| [^114] | [Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs](https://arxiv.org/abs/2612.00074) | Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。 |
| [^115] | [Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents](https://arxiv.org/abs/2611.39694) | 该论文提出TALA方法，将循环Transformer的KV表示分解为从每个token初始表示导出、跨所有层和递归共享的基础潜变量，以及紧凑的阶段特定潜变量，在提升模型质量的同时显著降低了KV缓存的存储开销。 |
| [^116] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^117] | [CO-GRAFT: Attributing Reinforcement Learning Gains in Search Agents via Role-Level Policy Grafting](https://arxiv.org/abs/2611.31185) | 提出CO-GRAFT框架，通过角色级策略嫁接与合作博弈的Shapley值分解，将强化学习为搜索智能体带来的整体准确率提升归因到中间推理、搜索决策、查询生成和答案提取四个功能角色上，并利用Möbius交互项区分角色独立改进与多角色耦合效应。 |
| [^118] | [Don't Train It, Write It: An AI Agent Writes New Capabilities into Language Model Weights](https://arxiv.org/abs/2611.28483) | 一个AI智能体通过在现有层中添加门控注意力头和MLP神经元，在完全不进行反向传播或权重训练的情况下，将新能力直接写入语言模型权重，使小模型在六个BBH子任务上的性能大幅超越更大的7B模型，同时严格保持模型原有行为零改变。 |
| [^119] | [Xing-Audio-NVVASR: Scaling and Refining Supervision for Joint Recognition of Speech and Non-Verbal Vocalizations](https://arxiv.org/abs/2611.26000) | 该论文提出Xing-Audio-NVVASR，通过渐进式数据挖掘与迭代监督精炼构建了约80万条话语的语料库，训练出17亿参数的端到端模型，实现带行内标签的语音与非言语发声联合识别。 |
| [^120] | [Three Invisible Failure Modes in Speech-Based Age Estimation for Child Safety](https://arxiv.org/abs/2611.18971) | 该研究评估了三个音频大语言模型从13岁以下儿童语音中估计年龄的能力，发现模型会频繁将儿童误判为成年人，并揭示了包括客户端库静默双重编码导致幻觉性年龄预测、接口被后继版本替换后系统性拒绝回答在内的三种隐形失效模式，凸显了语音年龄识别系统在儿童安全保障中的严重隐患。 |
| [^121] | [Geometric and algebraic inference in humans and neural networks](https://arxiv.org/abs/2611.00387) | 本文将人类推断策略形式化为“几何式推断”（通过逐步塑造表征几何结构使推断代价低廉）和“代数式推断”（灵活推理上下文中的新颖关系但需付出额外计算成本），并以传递性推断为测试平台，刻画了人类和神经网络中两种策略各自出现的条件。 |
| [^122] | [Heard Enough to Act: Early Tool Calling in Spoken Dialogue Systems](https://arxiv.org/abs/2610.34653) | 本文提出了一个包含26,694个对话（786小时、48个领域）的合成口语对话语料库，用于训练全模态语言模型在用户话轮尚未结束时即判断“何时听得足够”并提前调用工具，从而降低语音代理的响应延迟。 |
| [^123] | [Reranking Answers of Large Language Models with Knowledge Graphs](https://arxiv.org/abs/2610.25185) | 该论文提出通过大语言模型推理和实体间最短路径计算从知识图谱中提取相关子图，并利用子图特征构建重排序模型，从候选列表中筛选出大语言模型最可能正确的答案。 |
| [^124] | [Retrieving Biblical Intertextual References in Karen Blixen's Seven Gothic Tales](https://arxiv.org/abs/2609.35765) | 本文构建了凯伦·布里克森《七个哥特故事》中189条圣经互文引用的标注基准数据集，并在3万余节丹麦语圣经译文中评估检索方法，发现经语言规范化的BM25是强大的零样本基线。 |
| [^125] | [MUtE: A Dual Framework for Concept Erasure and Counterfactual Interventions](https://arxiv.org/abs/2609.11253) | 本文提出基于概念擦除理论最优边界推导的对偶框架MUtE，其擦除函数可自然诱导确定性反事实映射，并通过在反事实轨迹上施加平移偏置，实现了概念擦除与反事实生成之间的无缝切换，有效提升下游算法公平性。 |
| [^126] | [Same Values, Different Languages? From Multilingual Probing to Steering LLMs Toward Chinese Social Values](https://arxiv.org/abs/2609.08515) | 该研究构建了首个多语言中国社会价值观对比探测数据集C-Voices，并提出一种无需微调的价值向量引导方法，用以揭示和纠正大语言模型在不同语言间价值偏好的不一致性。 |
| [^127] | [AuthBench: A Large-Scale Multilingual Benchmark for Authorship Representation across Genres and Lengths](https://arxiv.org/abs/2609.06771) | 本文提出了AuthBench，一个包含428,150篇文档、153,825位作者、覆盖十种语言与多种体裁和长度的大规模多语言作者身份表示基准，支持作者归属与作者身份验证两项任务。 |
| [^128] | [Knowledge Acquisition During Pre-training? Large Language Models Learn Better With Auxiliary Views](https://arxiv.org/abs/2609.04180) | 研究发现，在预训练中将token预算从文档重复转移到辅助视图（知识的重新表述）能提升大语言模型的学习效果，即使对事实回忆也有效，且不依赖教师模型的强弱。 |
| [^129] | [RATIO: A Benchmark for Retrieval Across Typed Ideation Operations in Scientific Literature](https://arxiv.org/abs/2608.27394) | RATIO基准首次定义了三种科学构思操作（Address、Broaden、Specify）的检索任务，并利用远距离监督扩展到大规模语料库，为科学文献的灵感检索提供了新范式。 |
| [^130] | [Instruction Quality Matters: Refining Instructions for Effective Preference Learning](https://arxiv.org/abs/2608.26779) | 本文提出指令质量是偏好学习的隐藏瓶颈，并引入指令优化流程，通过选择弱指令和基于评分标准的LLM反馈修订，有效提升偏好数据质量，从而在离线和在线设置中显著改善模型对齐性能。 |
| [^131] | [Intent Speaks Louder: Controllable User Simulation Beyond Response Imitation](https://arxiv.org/abs/2608.09420) | 提出 UserIDA 框架，将用户模拟中的局部交互意图作为显式逐轮指令与语言表达解耦，通过六分类意图接口、指令条件生成和意图校准的强化学习策略优化，实现了超越单纯响应模仿的可控用户模拟。 |
| [^132] | [BridgeAlign: Bridging Preference Alignment for Humanities and Social Sciences](https://arxiv.org/abs/2607.27366) | BridgeAlign是首个面向广泛人文与社会科学学科的偏好对齐流程，通过种子策展、基于角色的偏好数据合成和质量规范引导的偏好优化，解决了开放式任务中质量判断的难题。 |
| [^133] | [Constitutional Midtraining: Content Presence Drives Alignment Gains](https://arxiv.org/abs/2607.26654) | 本文提出宪法中期训练方法，通过在中期训练中插入宪法内容，显著提升了对齐的泛化能力和持久性，尤其在勒索等压力场景下优于后期训练。 |
| [^134] | [Cluster, Route, Escalate: Cascaded Framework for Cost-Aware LLM Serving](https://arxiv.org/abs/2606.27457) | 提出了CRE-Router两阶段级联框架，在延迟预算约束下先通过聚类将查询路由到成本最优的模型，再通过质量估计将不合格答案升级到更强的模型，从而在大语言模型服务中兼顾准确率与计算成本。 |
| [^135] | [Towards Explainable Adjudicative Variance: Quantifying Judicial Discretion via Gated Multi-Task Learning](https://arxiv.org/abs/2606.27069) | 提出了一种法官感知的门控多任务学习架构，通过细粒度结果分类和动态门控机制，有效分离案件事实与司法自由裁量权，显著提升法律结果预测的可解释性和准确性。 |
| [^136] | [Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders](https://arxiv.org/abs/2606.09131) | 提出DPVR-LF双路径架构，将多模态解码器中视觉令牌与文本令牌的处理深度解耦，在保持性能几乎不变的前提下将计算量降低约29%-31%。 |
| [^137] | [Steering Gendered and Gender-Neutral Generation in Language Models Through Neuron-Level Interventions](https://arxiv.org/abs/2605.30717) | 该研究首次系统识别了语言模型中与女性化、男性化和性别中立三类语言分别强关联的特异性神经元，构建了两个三类别性别标注数据集，并提出排他性分数验证了通过神经元层面干预可引导模型生成目标性别类别的文本。 |
| [^138] | [Learning to Translate from Soft to Hard LLM Prompts](https://arxiv.org/abs/2605.27642) | 该论文提出了一个翻译模型，能够将软提示的学习嵌入转化为流畅的自然语言描述，这些描述作为独立提示使用时超越基线并保留原始软提示约32%的性能，为提示可解释性研究开辟了新途径。 |
| [^139] | [DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling](https://arxiv.org/abs/2605.23605) | DiLaDiff通过引入具备语义能力的连续潜在空间、潜在扩散先验和一致性蒸馏三个组件，在不牺牲采样质量的前提下显著加速了扩散语言模型的推理。 |
| [^140] | [CITA: A Chinese Implicit Toxicity Attack Benchmark via Implicit Enhancement and Obfuscation Rewriting](https://arxiv.org/abs/2605.22258) | 本文提出中文隐式毒性攻击基准CITA，通过有害意图学习、隐式毒性增强和混淆变体改写三种数据构建方法生成兼具语义隐含与表面混淆的毒性样本，在七个检测器上取得69.48%的平均攻击成功率，为中文毒性评估提供了更具挑战性的基准。 |
| [^141] | [How Do AI Agents Spend Your Money? Analyzing and Predicting Token Consumption in Agentic Coding Tasks](https://arxiv.org/abs/2604.22750) | 本文首次系统研究了智能体编程任务中的token消耗模式，发现智能体任务消耗的token比代码推理和对话任务高出1000倍且以输入token为主要成本来源、使用量波动极大，并进一步评估了大模型在任务执行前预测自身token成本的能力。 |
| [^142] | [Temperature-Controlled Verdict Aggregation: Adjusting the Strictness of LLM-Based Faithfulness Evaluation without Re-Judging](https://arxiv.org/abs/2604.08595) | 提出温度控制的裁决聚合方法（TCVA），通过温度参数设置广义幂均值的指数，无需额外LLM调用即可灵活调节基于LLM的忠实度评估的严格程度。 |
| [^143] | [How Auditory Knowledge in LLM Backbones Shapes Audio Language Models: A Holistic Evaluation](https://arxiv.org/abs/2603.19195) | 该研究系统评估了12个开源LLM骨干的听觉知识，发现纯文本预训练所获得的听觉知识差异显著且与其微调后音频语言模型的下游性能强相关，可作为选择音频模型骨干的轻量级预测指标。 |
| [^144] | [Benchmark Contamination, Surface-Pattern Reliance, and Behavioral Memorization Across Six Frontier Models](https://arxiv.org/abs/2603.16197) | 本文对六个前沿大语言模型开展了严格的多方法基准污染审计，发现13.8%的MMLU题目连同答案公开存在于网络中，由此估计可带来+0.030至+0.054的准确率虚增，揭示了公开基准可能夸大了模型的真实能力。 |
| [^145] | [Spilled Energy in Large Language Models](https://arxiv.org/abs/2602.18671) | 该论文将大语言模型的softmax分类器重新解释为能量模型，提出两个完全免训练的指标（溢出能量和边缘化能量），无需训练探针分类器即可定位答案token并有效检测幻觉与事实错误。 |
| [^146] | [Stop Rewarding Hallucinated Steps: Faithfulness-Aware Step-Level Reinforcement Learning for Small Reasoning Models](https://arxiv.org/abs/2602.05897) | 该论文提出FaithRL，通过过程奖励模型提供的显式忠实性奖励和截断重采样策略，在步骤级别抑制小型推理模型中间推理过程中的忠实性幻觉。 |
| [^147] | [OmniMoE: An Efficient MoE by Orchestrating Atomic Experts at Scale](https://arxiv.org/abs/2602.05711) | OmniMoE通过系统-算法协同设计，采用向量级原子专家、笛卡尔积路由器（将路由复杂度从O(N)降至O(√N)）以及以专家为中心的调度，在将专家粒度推向极致的同时实现了高效的硬件执行。 |
| [^148] | [Toward Aligning Large Language Model Behavior with Human Citation Preferences](https://arxiv.org/abs/2602.05205) | 本研究利用真实用户-LLM交互数据，考察了大语言模型识别“值得引用”内容的行为与人类引用偏好之间的对齐程度，发现模型与人类判断的一致性在不同主题和句子特征上存在显著差异。 |
| [^149] | [Temporal Guidance for Large Language Models](https://arxiv.org/abs/2601.21744) | 本文提出时间引导方法，利用多词元预测沿时间维度构建较弱的业余预测进行模型自对比解码，并引入轻量级条件多词元预测投影器避免维护多个独立网络，在无需辅助模型的情况下高效提升大语言模型的生成质量。 |
| [^150] | [Decoupled Proxy Alignment: Mitigating Language Prior Conflict for Multimodal Alignment in MLLMs](https://arxiv.org/abs/2509.14735) | 提出解耦代理对齐（DPA）训练方法，通过在预训练阶段引入代理LLM将视觉-语言对齐过程与语言先验干扰解耦，从而缓解大语言模型固有语言先验与训练数据语言先验之间的冲突，提升多模态大语言模型的对齐效果。 |
| [^151] | [Emphasis Sensitivity in Speech Representations](https://arxiv.org/abs/2508.11566) | 该论文提出基于残差的框架来研究语音模型对韵律重音的编码方式，发现重音被编码为一种结构化、低维的关系性变换，且在ASR微调后子空间变得更加紧凑。 |
| [^152] | [Embodied AI with Foundation Models for Mobile Service Robots: A Systematic Review](https://arxiv.org/abs/2505.20503) | 该论文首次对基础模型在移动服务机器人领域的应用进行了系统性综述，并识别出自然语言指令到机器人动作的转化、以人为中心环境中的多模态感知、安全决策的不确定性估计以及实时部署的计算约束这四大核心挑战。 |
| [^153] | [Are You Human? An Adversarial Benchmark to Expose LLMs](https://arxiv.org/abs/2410.09569) | 该论文构建并开源了一个包含隐式挑战与显式挑战的对抗性基准数据集，用于实时检测对话中冒充人类的大语言模型，显式挑战对9个主流模型的检测成功率达78.4%。 |
| [^154] | [A Survey of Multimodal Large Language Models from a Data-Centric Perspective](https://arxiv.org/abs/2405.16640) | 该综述从数据为中心的视角系统考察了数据获取、标注、选择与分配对多模态大语言模型能力的影响，发现更丰富的标注并不总是提升迁移效果、更严格的验证反而可能排除真实失败案例，并提出了一套评估数据干预成本、分布效应及学习价值的框架。 |
| [^155] | [LLMs can learn self-restraint through iterative self-reflection](https://arxiv.org/abs/2405.13022) | 该论文提出ReSearch算法，通过迭代自我提示与自我评估的“自我反思”过程，结合基于信心的效用函数进行合成数据微调，使大型语言模型学会自我约束——仅在自信时回答、不确定时弃答，从而实现更安全的部署。 |

# 详细

[^1]: 在策略自蒸馏作为自动化：推理模型中的思考何时以及为何坍缩

    On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models

    [https://arxiv.org/abs/2612.17319](https://arxiv.org/abs/2612.17319)

    本文用可用信息框架揭示了OPSD中“思考坍缩”的机制——特权上下文越长越相关会促使模型缩短推理，但当特权上下文来自模型自身生成的推演时，这种缩短会演变为坍缩，对应认知科学中受控加工向自动化加工的过度转变。

    

    在策略自蒸馏（OPSD）是一种后训练技术，模型通过从一个被赋予特权上下文（例如任务的真实答案）的副本中进行蒸馏来教导自身。据报告，该方法能够匹配或超越基于可验证奖励的强化学习（如GRPO），同时产生更短得多的推理过程。然而，在某些任务上，OPSD对推理的压缩过于激进，导致准确率急剧下降，这一现象被称为“思考坍缩”。利用可用信息（$\mathcal{V}$-信息）框架，我们发现特权上下文越长、与答案的相关性越高，学生模型就越会缩短其推理；然而，当特权上下文是模型为该任务生成的推演结果时，这种缩短会演变为坍缩，且当它来自模型自身时最为严重。为解释这一现象，我们借鉴了认知神经科学中关于缓慢、深思的思考（受控加工）与快速、熟练的思考（自动化加工）之间的经典区分……

    arXiv:2612.17319v1 Announce Type: cross  Abstract: On-policy self-distillation (OPSD) is a post-training technique in which a model teaches itself by distilling from a copy which is granted privileged context, such as the ground-truth answer to the task. It has been reported to match or outperform reinforcement learning with verifiable rewards, such as GRPO, while producing much shorter reasoning. However, on some tasks OPSD cuts reasoning so aggressively that accuracy drops sharply, a phenomenon called thinking collapse. Using the framework of usable, or $\mathcal{V}$-, information, we find that the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own. To explain why, we draw on a classic distinction from cognitive neuroscience between slow, deliberate thinking (controlled) and fast, pract
    
[^2]: ATLAS：面向研究人力扩展的智能体ASR调优

    ATLAS: Agentic ASR Tuning for Research Labor Scaling

    [https://arxiv.org/abs/2612.17287](https://arxiv.org/abs/2612.17287)

    ATLAS是一个基于ESPnet3的开源智能体工作流，通过自动化迭代实验来减少将ASR模型适配到低资源语言所需的研究人力。

    

    多语言自动语音识别（ASR）模型现已覆盖众多语言，但将其适配到特定低资源语言仍需要大量的研究人力。这种人力难以扩展，因为对每种新语言的适配仍然依赖于人工的反复试错。我们通过引入面向研究人力扩展的智能体ASR调优系统来攻克这一瓶颈，这是一个基于ESPnet3构建的开源智能体工作流，可自动执行迭代实验。给定自然语言目标和初始配方，ATLAS执行实验并积累经验知识，以指导后续决策。我们在两个互补的设置中评估ATLAS：一是七种语言的低资源ASR任务，用于评估智能体自主适配系统的能力；二是LibriSpeech的100小时子集，作为分析计算成本与研究人力的受控环境。

    arXiv:2612.17287v1 Announce Type: new  Abstract: Multilingual automatic speech recognition (ASR) models now cover a wide range of languages, but adapting them to a specific low-resource language still requires substantial research labor. This labor does not scale easily, because adaptation to each new language remains dependent on human trial-and-error. We tackle this bottleneck by introducing \textit{A}gentic ASR \textit{T}uning for Research \textit{LA}bor \textit{S}caling (\textit{ATLAS}), an open-source agent workflow built on ESPnet3 that automates iterative experimentation. Given a natural-language objective and an initial recipe, ATLAS executes experiments and accumulates empirical knowledge to guide subsequent decisions. We evaluate ATLAS in two complementary settings: low-resource ASR tasks on seven languages for assessing the agent's capability to autonomously adapt systems, and the 100-hour subset of LibriSpeech as a controlled setting for analyzing compute and research labor
    
[^3]: 面向多轮智能体轨迹修复的干预式部分重放方法

    Intervened partial replay for multi-turn agent trajectory repair

    [https://arxiv.org/abs/2612.17271](https://arxiv.org/abs/2612.17271)

    该论文提出一种干预式部分重放方法，通过智能体间交互的离线重放和best-of-N采样生成指令干预，以修复多轮智能体交互中难以预见的长时程失败轨迹，并将修复任务委托给独立智能体以避免自我修复的认知负担。

    

    人工智能智能体在现实应用中日益普及，但其在任务执行中的可靠性却非常有限，由此产生的智能体失败本质上依赖于上下文，且难以逐案修复。多轮交互中的失败往往发生在任务启动时难以预见的长时程中。为了理解和缓解这些失败，我们将多轮交互中智能体可靠性的衡量视为寿命测试（life testing），并通过智能体间的交互构建局部插入式修复。受对话和程序中修复机制的启发，我们提出了一种离线重放方法，利用best-of-N采样产生高质量的指令干预，从而在智能体轨迹中诱导行为变化以实现修复。这种基于重放的方法将轨迹干预委托给一个独立的智能体，从而消除了智能体自主发起修复所需的认知能力开销。

    arXiv:2612.17271v1 Announce Type: new  Abstract: The growing presence of AI agents in real-world applications is contrasted by their very limited reliability in task execution, resulting in agent failures that are intrinsically context-dependent and laborious to fix on a case-by-case basis. Failures in multi-turn interactions often occur at long horizons that are hard to foresee at task initiation. To understand and mitigate these failures, we consider measuring agent reliability in multi-turn interactions as life testing and construct local insertion fixes through agent-agent interactions. Inspired by repair mechanisms in conversations and programs, we propose an offline replay method to produce quality instruction interventions using best-of-N sampling, which induce behavioral changes in the agent trajectory leading to repair. Our replay-based approach delegates trajectory intervention to a separate agent, thereby eliminating the cognitive capacity needed for self-initiated repair. U
    
[^4]: 伏尼契抄本中缺乏词汇保守性的组合语法

    Combinatorial grammar without lexical conservation in the Voynich codex

    [https://arxiv.org/abs/2612.17262](https://arxiv.org/abs/2612.17262)

    伏尼契手稿的文字可归约为受共享二维转移图支配的十一个功能性符号类别，但其抄写者会为满足页面排版而系统覆写词区分槽位，这解释了该手稿为何既呈现自然语言的统计特征又始终无法被破译。

    

    十五世纪初的伏尼契手稿（耶鲁大学，Beinecke MS 408）包含约38,000个以未破译文字书写的词汇，分布于植物学、天文学、解剖学和食谱等书页中。尽管学界已区分出五种抄写笔迹和两种统计方言，但由于该手稿的词频缩放规律和字符熵呈现出类似自然语言的特征，而各种破译尝试却均告失败，计算分析至今仍存在分歧。本研究对单一抄本进行了锁定式分区分析，其中226个已编目页面中的125个（55.3%）保持未开启状态。分析表明，该文字系统可简化为十一个功能性符号类别，这些类别受一个共享的二维转移图支配，但抄写者会系统性地覆写剩余的词区分槽位以满足物理页面排版的需求。无监督分布聚类在十一个类别下保留了91.9%的词内拼写可预测性（盲测为88.1%），而一个包含24条连边的平面拓扑结构可解释98.3%（摘要在此处截断）。

    arXiv:2612.17262v1 Announce Type: new  Abstract: The early-fifteenth-century Voynich manuscript (Yale University, Beinecke MS 408) contains roughly 38,000 words written in an undeciphered script across botanical, astronomical, anatomical and recipe folios. Although five scribal hands and two statistical dialects have been distinguished, computational analyses remain divided because word-frequency scaling and character entropies resemble natural language whereas decipherments fail. Here, an analysis of a locked single-codex partition leaving 125 of 226 indexed pages (55.3%) unopened shows that the script reduces to eleven functional sign classes governed by a shared two-dimensional transition graph, yet its scribes systematically overwrite the remaining word-distinguishing slots to satisfy physical page layout. Unsupervised distributional clustering retains 91.9% of within-word spelling predictability at eleven classes (88.1% blind test), and a 24-link planar topology accounts for 98.3%
    
[^5]: 基于成本感知的自适应生成深度的任意时刻有效LLM评估

    Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth

    [https://arxiv.org/abs/2612.17256](https://arxiv.org/abs/2612.17256)

    该论文提出一种基于成本感知自适应生成深度的任意时刻有效LLM评估框架，利用带界的任务级aGRAPA e-过程处理广度与深度的权衡，其数据驱动策略的性能接近验证最优的固定深度。

    

    评估一个大语言模型通常需要对同一任务采样多个响应。由于来自同一任务的生成结果往往彼此相近，不应将它们视为独立的实验单元。更多的生成次数可以降低任务内部的不确定性，而更多的任务则提供跨任务的信息。我们在顺序配对模型比较中研究了这种“广度—深度”权衡，使用一种带界的任务级 aGRAPA e-过程，其生成深度根据已完成的任务以可预测的方式选定。我们将经典的成本最优分配规则与局部 e 值增长联系起来，并在二次 aGRAPA 近似下推导出效应感知的深度。在各成本情景中，基于数据的策略在六个由发现阶段选定的 HumanEval 比较上取平均后，与验证最优的固定深度相比，拒绝概率差异最多为 1.1 个百分点，受限决策成本的预算差异最多为 1.5 个百分点。

    arXiv:2612.17256v1 Announce Type: cross  Abstract: Evaluating an LLM often involves sampling multiple responses to the same task. Because generations from the same task tend to be clustered, they should not be treated as independent experimental units. More generations reduce uncertainty within tasks, while more tasks provide information across tasks. We study this breadth--depth trade-off in sequential paired model comparison using a bounded task-level aGRAPA e-process with generation depth selected predictably from completed tasks. We relate the classical cost-optimal allocation rule to local e-value growth and derive an effect-aware depth under the quadratic aGRAPA approximation. Across the cost scenarios, the data-driven policies averaged over the six discovery-selected HumanEval comparisons differed from the validation-best fixed depths by at most 1.1 percentage points in rejection probability and 1.5 percentage points of budget in restricted decision cost.
    
[^6]: Axiom@mReDDIT2026：一种面向多语言后悔检测与领域识别的代价敏感学习方法

    Axiom@mReDDIT2026: A Cost-Sensitive Learning Approach to Multilingual Regret Detection and Domain Identification

    [https://arxiv.org/abs/2612.17253](https://arxiv.org/abs/2612.17253)

    本文提出了一种基于动态加权交叉熵损失的代价敏感学习方法，结合语言专用编码器和标题正文拼接策略进行多语言后悔检测，在HASOC 2026 mReDDIT任务中英语赛道获得第3名（宏F1为0.8335）、图鲁语赛道获得第7名（宏F1为0.5591）。

    

    本文介绍了Axiom团队在HASOC 2026共享任务中任务3（mReDDIT）的系统提交方案。我们将该问题建模为两个解耦的序列分类任务，并采用针对特定语言的基础编码器：英语使用XLM-RoBERTa，图鲁语使用MuRIL。为解决数据集中固有的严重类别不平衡问题——即“无后悔”实例数量远超“行动”和“不行动”两类——我们通过动态加权的交叉熵损失函数引入了一种代价敏感学习方法。此外，我们将帖子标题与正文文本拼接，以在序列窗口内最大化上下文信号。我们提出的方法取得了极具竞争力的结果：在英语赛道以0.8335的后悔宏F1分数获得总排名第3名，在图鲁语赛道以0.5591的后悔宏F1分数获得总排名第7名。最后，我们提供了词元级别的错误分析，以揭示语言层面的局限。

    arXiv:2612.17253v1 Announce Type: new  Abstract: This paper describes the Axiom team's system submission for Task 3 - mReDDIT at the HASOC 2026 shared task. We model the problem as two decoupled sequence classification tasks utilizing language-specific foundational encoders: XLM-RoBERTa for English and MuRIL for Tulu. To address the severe class imbalance inherent in the dataset, where instances of ``No Regret'' heavily outnumber ``Action'' and ``Inaction'', we introduce a cost-sensitive learning approach via a dynamically weighted Cross-Entropy loss function. Furthermore, we concatenate post titles with body texts to maximize contextual signals within our sequence windows. Our proposed methodology achieved highly competitive results, securing a 3rd place overall finish on the English track with a Regret Macro F1 of 0.8335, alongside a 7th place overall finish on the Tulu track (Regret Macro F1: 0.5591). Finally, we provide a token-level error analysis to highlight the linguistic bound
    
[^7]: 寻找并阅读正确的证据：面向领域特定问答的Choquet融合与问题门控证据聚焦方法

    Finding and Reading the Right Evidence: Choquet Fusion and Question-Gated Evidence Spotlighting for Domain-Specific Question Answering

    [https://arxiv.org/abs/2612.17191](https://arxiv.org/abs/2612.17191)

    该论文针对IEEE CIS领域特定问答挑战赛，提出Choquet积分相关性融合、问题类型门控证据聚焦和确定性算术验证三种可检查机制，以减少检索后的判断类错误并提升答案正确率。

    

    我们描述了在IEEE CIS领域特定问答挑战赛中的解决方案，该挑战要求每支队伍在一小时内、于单张GPU上使用同一个320亿参数的语言模型。当检索已将决定性段落置于上下文后，剩余的错误均为判断类错误：混淆外观相似的论文、依据大意而非真正回答问题的句子作答，以及在算术运算中出现失误。我们通过三种可检查的机制来解决这些问题：一是Choquet积分，将模型自身的相关性判断与混合的词法-稠密检索得分及文档先验相融合；二是问题类型门控，在解释型问题前紧接着重复与其最接近的六条证据句子；三是确定性验证器，对答案中被识别出的算术表达式进行重新计算。所有改动仅在盲测条件下（在保留问题上测试，且决策规则在其输出被读取之前预先写定）获得采纳。证据聚焦机制提高了正确答案……

    arXiv:2612.17191v1 Announce Type: cross  Abstract: We describe our solution to the IEEE CIS challenge on domain-specific question answering, where every team uses the same 32-billion-parameter language model on one GPU within one hour. Once retrieval placed the deciding passage in the context, the remaining errors were judgement errors: confusing look-alike papers, answering from the gist instead of the sentence that answers, and slipping in arithmetic. We address them with three inspectable mechanisms: a Choquet integral that fuses the model's own relevance judgement with a hybrid lexical-dense score and a document prior; a question-type gate that repeats the six evidence sentences closest to an explanatory question just before it; and a deterministic verifier that recomputes recognised arithmetic expressions in the answer. Changes were adopted only under decision rules written before their outputs were read, in blind tests on held-out questions. The spotlight increased correct answer
    
[^8]: 基于加权Copula否决机制的大语言模型鲁棒高效层剪枝方法

    Weighted Copula-Veto for Robust and Efficient Layer Pruning of Large Language Models

    [https://arxiv.org/abs/2612.17189](https://arxiv.org/abs/2612.17189)

    提出CoVeR框架，利用加权Copula否决策略融合多个互补评估指标以保守保护关键层，并通过自适应低秩模块重建被剪枝层的动态特性，实现大语言模型更鲁棒、更高效的层剪枝。

    

    层剪枝能够为大语言模型（LLM）提供直接的实测加速，但现有方法通常依赖单一评估指标——如损失敏感度、余弦相似度或困惑度——来选择要剪枝的层。我们的初步分析表明，这些指标捕捉的是互补的结构特性，且它们的集成在一种保守的否决策略下最为有效：只要有一个指标强烈反对移除某一层，该层就会被保留。在此基础上，我们提出了CoVeR（基于Copula否决的恢复方法），这是一个以Copula函数为基础的框架，用于保守地保护关键的模型表示。此外，CoVeR通过训练一个自适应低秩模块来重建被移除层的动态特性，该模块融合了残差学习与非线性激活，以简化优化过程并保证表达能力。在LLaMA2和Qwen3上、于20-60%稀疏度范围内的验证表明，CoVeR持续（优于现有方法）。

    arXiv:2612.17189v1 Announce Type: new  Abstract: Layer pruning provides direct wall-clock acceleration for Large Language Models (LLMs), but existing methods typically rely on a single evaluation metric---such as loss sensitivity, cosine similarity, or perplexity---to select pruning layers. Our preliminary analysis reveals that these metrics capture complementary structural properties, and their integration is most effective under a conservative veto strategy, which safeguards a layer if even a single metric strongly opposes its removal. Building on this foundation, we propose CoVeR (Copula-Veto based Restoration), a framework grounded in the copula function to conservatively safeguard essential representations. Furthermore, CoVeR reconstructs the excised layer dynamics by training an adaptive low-rank module, integrating residual learning and non-linear activations to ease optimization and ensure expressive power. Validated on LLaMA2 and Qwen3 across 20-60% sparsity, CoVeR consistentl
    
[^9]: 轮次结束检测的基准收益仅部分迁移：在独立通话上测试七种训练数据来源

    Benchmark Gains in End-of-Turn Detection Only Partly Transfer: Seven Training Sources Tested on Independent Calls

    [https://arxiv.org/abs/2612.17185](https://arxiv.org/abs/2612.17185)

    本研究用统一架构在七种训练数据来源上训练轮次结束检测器，发现在基准测试上取得的性能提升只能部分迁移到独立的真实呼叫中心通话数据上。

    

    轮次结束检测器用于判断通话者何时结束说话。我们使用同一种架构——微调后的Whisper-tiny编码器与Smart Turn v3.2分数相融合——在七种数据来源上进行训练（包括eot-bench自身的其他语言通话、任务型通话、闲聊、会议以及合成语料），这些来源在标签和信道上也各不相同。我们在eot-bench以及来自独立的角色扮演呼叫中心对话（AppTek）的4,303条客户语音上进行测试，决策规则事先固定。在英语中，基于eot-bench来源训练的模型在eot-bench上优于所有四个外部来源（在5%误切断预算下，SpokenWOZ提升388毫秒 [86, 675]）。而在AppTek上，5%预算下其相对task-call语音的优势无法被检测到（-48毫秒 [-192, 13]），因此我们预先声明的假设未获支持；在10%预算下，优势虽小但可被检测到（+47毫秒 [24, 79]）。闲聊和会议语料在5%预算下落后222至252毫秒，但在采用匹配配方及三个……（此处原文截断）的事后重跑中，其中两个语料的差距有所缩小。

    arXiv:2612.17185v1 Announce Type: cross  Abstract: End-of-turn detectors decide when a caller has finished speaking. We train one architecture, a fine-tuned Whisper-tiny encoder fused with the Smart Turn v3.2 score, on seven sources (eot-bench's own calls in other languages, task-call, casual, meeting and synthetic corpora), which also differ in labels and channel. We test on eot-bench and on 4,303 customer turns from independent, role-played call-centre dialogues (AppTek), with a decision rule fixed in advance. In English, the model trained on eot-bench's source beats all four outside sources on eot-bench (SpokenWOZ +388 ms [86, 675] at a 5% false-cutoff budget). On AppTek at 5% its lead over task-call speech is not detectable (-48 ms [-192, 13]), so our pre-declared hypothesis is not supported; at 10% the lead is small but detectable (+47 ms [24, 79]). Casual and meeting corpora trail by 222 to 252 ms at 5%, less for two of them in a post-hoc rerun with a matched recipe and three see
    
[^10]: ASSAY：在智能体失败之处测试框架编辑

    ASSAY: Testing Harness Edits Where the Agent Fails

    [https://arxiv.org/abs/2612.17171](https://arxiv.org/abs/2612.17171)

    ASSAY通过将候选框架编辑视为假设、利用轨迹前缀树定位成败分歧状态、并进行成对反事实运行与顺序检验，精确验证编辑是否真正改善LLM智能体的表现。

    

    自动框架演化通过编辑冻结模型周围的提示词、工具、记忆和控制逻辑来改进LLM智能体。每一轮都利用失败的轨迹来指导编辑，并测试这些编辑是否有帮助，但轨迹结果对这两个步骤的作用都不理想。结果无法说明运行在哪里出了问题，因为它只在回合结束时才产生；通过测试也不能证明编辑有帮助，因为重新运行可能在使用原始框架的情况下成功，或者沿着编辑从未被激活的路径成功。我们提出ASSAY，它将每个候选编辑视为一个假设——即如果框架在特定执行状态进行干预将会发生什么。ASSAY将轨迹组织成前缀树，以识别成功运行和失败运行产生分歧的状态。然后它从相同状态分支，进行有无该编辑的成对反事实运行。最后，通过顺序测试在演化期间未见过的保留状态上重复这些成对运行，以验证编辑的有效性。

    arXiv:2612.17171v1 Announce Type: cross  Abstract: Automatic harness evolution improves LLM agents by editing the prompts, tools, memory, and control logic around a frozen model. Each round uses failed trajectories to guide edits and tests whether those edits help, but trajectory outcomes serve neither step well. An outcome does not say where the run went wrong, since it arrives only at the end of the episode; nor does a pass say the edit helped, since a rerun may succeed with the original harness or along a path where the edit never activates. We introduce ASSAY, which treats each candidate edit as a hypothesis about what would happen if the harness intervened at a particular execution state. ASSAY organizes trajectories into a prefix tree to identify states where successful and failed runs diverge. It then branches from the same state and conducts paired counterfactual runs with and without the edit. Finally, a sequential test repeats these paired runs on held-out states unseen durin
    
[^11]: 当智能体的回应塑造后续走向：已部署AI队友中的安全性

    When Agent Responses Shape What Follows: Safety in a Deployed AI Teammate

    [https://arxiv.org/abs/2612.17122](https://arxiv.org/abs/2612.17122)

    该研究通过审计商业多人游戏中已部署AI队友的线上多轮交互，发现安全差距主要源于智能体自身回应塑造了后续交互（如重复不安全言论、接受问题角色、做出后续承诺），而非有害内容类别的缺失，并证明一旦安全边界得以建立，用户压力升级对无害回应率的影响较小。

    

    安全评估通常关注AI系统对有害用户输入的回应是否安全。而对于与用户进行多轮交互的智能体而言，其回应还会塑造随后的交互过程。我们在一款商业多人游戏中部署的基于语言模型、支持语音的AI队友中研究这一问题。通过审计线上服务中的韩语和英语交互记录，我们发现已部署安全规范中的主要差距并非缺少某一类有害内容的覆盖，而是智能体参与交互的方式：它有时会重复不安全的言论、接受有问题的关系角色，或做出日后在普通游戏过程中再次浮现的承诺。我们据此修订了安全规范，并评估模型能否从重构的生产历史中安全地继续交互。结果表明，当智能体已经维持了安全边界时，用户压力的增加对无害回应率的影响相对较小。

    arXiv:2612.17122v1 Announce Type: cross  Abstract: Safety evaluation typically asks whether an AI system responds safely to a harmful user input. For agents that interact with users over many turns, a response can also shape the interaction that follows. We study this problem in a language-model-based, voice-enabled AI teammate deployed in a commercial multiplayer game. Auditing Korean and English interactions from the live service, we find that the main gap in the deployed safety specification was not a missing category of harmful content, but how the agent participated in the interaction: it sometimes repeated unsafe speech, accepted problematic relational roles, or made commitments that later resurfaced in ordinary gameplay. We revise the specification accordingly and evaluate whether models can continue safely from reconstructed production histories. When the agent has maintained the safety boundary, increasing user pressure has relatively little effect on harmless-response rates. 
    
[^12]: 医学术语何时可以互相替代？基于语言模型审计的WHO-MeSH术语对中的语义与替换研究

    When Can One Medical Term Stand for Another?Sense and Substitution in a Language Model Audit of WHO-MeSH Pairs

    [https://arxiv.org/abs/2612.17121](https://arxiv.org/abs/2612.17121)

    本研究形式化了医学术语在特定语义解读下的可替换性，区分本体坍缩与限定性抹除两类错误，并通过对七个语言模型在WHO传统中医术语与MeSH术语对上的审计，发现精确名称匹配能有效恢复参考阳性对，但模型排序对措辞和语言框架切换高度敏感。

    

    一个医学术语能否替代另一个术语，取决于文段所支持的解读方式。我们在特定解读上对替换关系进行了形式化，区分了本体坍缩（混淆指称对象）与限定性抹除（丢失来源限定条件）两种错误类型，并展示了单一精确链接如何在术语图中扩展可达性。我们对七个语言模型检查点进行了审计，测试其识别世界卫生组织传统中医学术语与医学主题词表之间链接的能力。在41个概念族共117个保留测试对中，18个带有两位作者一致确认的标签，99个保留规则推导的标签。在跨语言协议中，精确名称或别名匹配恢复了全部41个参考阳性对，在英语协议中恢复了40个，且两种协议中均无参考阴性匹配。然而，模型的排序结果对措辞仍然敏感——在源输入和后端固定的条件下，仅将候选句子的语言框架从中文切换为英语，就会使Mistral-7（摘要在此处截断）

    arXiv:2612.17121v1 Announce Type: cross  Abstract: Whether one medical term can stand for another depends on the reading a passage supports. We formalize substitution on a specified reading, distinguish ontological collapse (conflating referents) from qualification erasure (dropping source conditions), and show how one exact link expands reachability in a terminology graph. We audit seven language-model checkpoints on links between the World Health Organization's traditional Chinese medicine terminology and Medical Subject Headings (MeSH). Of 117 held-out pairs across 41 concept families, 18 carry labels agreed on by two authors and 99 retain rule-derived labels. Exact name or alias matching recovers all 41 reference-positive pairs in the cross-lingual protocol and 40 in English, with no reference-negative matches in either. Yet rankings remain sensitive to wording. With source input and backend fixed, switching only the candidate sentence frame from Chinese to English raises Mistral-7
    
[^13]: CAFE：基于停滞感知早停的成本高效SAE特征智能体解释

    CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping

    [https://arxiv.org/abs/2612.17119](https://arxiv.org/abs/2612.17119)

    提出CAFE框架，通过停滞感知的早停移交规则与TokenChange终止验证机制，在保持解释质量的同时大幅降低SAE特征智能体解释的token消耗。

    

    稀疏自编码器（SAE）通过将稠密表示分解为稀疏特征，提升了大语言模型（LLM）的可解释性，但解释这些特征仍然是一个重大挑战。近期的智能体解释器通过迭代假设细化和基于激活的测试来解决这一问题。然而，即使额外的测试只能带来微小的改进，细化过程仍可能继续进行，导致大量的token消耗。为了解决这种低效问题，我们提出了CAFE（成本高效的智能体特征解释），它引入了一种停滞感知的移交规则来终止无效的细化过程，并使用TokenChange作为补充的输出侧证据进行终止验证。CAFE这一自动化SAE特征解释框架在来自不同模型家族的SAE上进行了多次运行评估。大量实验表明，CAFE能够大幅减少迭代细化过程中的token消耗（原文摘要在此处被截断）……

    arXiv:2612.17119v1 Announce Type: cross  Abstract: Sparse Autoencoders (SAEs) have improved the interpretability of large language models (LLMs) by decomposing dense representations into sparse features, but explaining these features remains a significant challenge. Recent agentic explainers tackle this problem by iterative hypothesis refinement and activation-based tests. However, refinement can continue even when additional tests yield only marginal improvements, resulting in substantial token consumption. To address this inefficiency, we propose CAFE (Cost-efficient Agentic Feature Explanation), which introduces a stagnation-aware handoff rule to terminate unproductive refinement and uses TokenChange as complementary output-side evidence for terminal verification. CAFE, this automated SAE feature explanation framework, is evaluated on SAEs from different model families with multiple runs. The extensive experiments show that CAFE can substantially reduce token consumption for iterati
    
[^14]: 解耦深度伪造来源验证：统一形式化与双曲嵌入框架

    Disentangled Deepfake Source Verification: Unified Formulation and Hyperbolic Embedding Framework

    [https://arxiv.org/abs/2612.17114](https://arxiv.org/abs/2612.17114)

    该论文首次形式化了统一的解耦语音深度伪造来源验证任务，并提出包含黎曼加性边际softmax（RAM）等两个新颖目标函数的模块化双曲嵌入框架，以从来源嵌入中解耦说话人和语言等干扰因素。

    

    语音深度伪造来源验证旨在判断两条合成语音是否来自同一个源生成器。现有系统假设学习到的来源嵌入与说话人和语言无关，但这一假设尚未得到验证。我们的初步跨任务探测实验表明，来源嵌入中仍保留了大量的说话人和语言信息，说明来源与干扰因素之间存在纠缠。为缓解这一问题，我们形式化了统一的解耦语音深度伪造来源验证任务，明确了该任务的定义以及理想解耦系统应具备的性质。我们进一步提出了一种模块化的双曲嵌入框架，并引入两个新颖的目标函数。第一个是黎曼加性边际softmax（RAM），它将来源嵌入与类别原型映射到双曲空间中，利用双曲空间的负曲率在有限体积内高效表示源生成器的层次结构，并施加加性测地线判别约束……

    arXiv:2612.17114v1 Announce Type: cross  Abstract: Speech deepfake source verification aims to determine whether two synthetic utterances share the same source generator. Existing systems assume that learned source embeddings are independent of speaker and language, but this assumption remains unverified. Our pilot cross-task probing experiments indicate that source embeddings retain substantial speaker and language information, suggesting entanglement between source and nuisance factors. To mitigate this, we formulate unified disentangled speech deepfake source verification, defining the task and the properties of an ideal disentangled system. We further propose a modular hyperbolic embedding framework with two novel objective functions. The first, Riemannian additive-margin softmax (RAM), maps source embeddings and class prototypes into hyperbolic space, whose negative curvature efficiently represents source-generator hierarchies in finite volume, and imposes an additive geodesic dis
    
[^15]: Coling-UniA参加GermEval 2025糖果言论检测共享任务：基于检索增强生成识别德语YouTube评论中积极态度表达的方法

    Coling-UniA at GermEval 2025 Shared Task on Candy Speech Detection: Retrieval Augmented Generation for Identifying Expressions of Positive Attitudes in German YouTube Comments

    [https://arxiv.org/abs/2612.17109](https://arxiv.org/abs/2612.17109)

    本文提出基于大语言模型检索增强生成与少样本提示的方法识别德语YouTube评论中的积极言论，其中采用XML风格提示的Qwen模型效果最佳，在GermEval 2025共享任务官方评估中获得第三名，证明了该方法在低资源细粒度片段分类任务中的潜力。

    

    我们介绍了参加GermEval 2025糖果言论检测共享任务的系统，该任务专注于识别和分类德语YouTube评论中的积极表达。为解决该任务，我们采用基于大语言模型的检索增强生成方法，并实验了两种目标输出格式：XML风格格式和CoNLL风格格式。我们的少样本设置通过密集编码器选择相关训练示例作为演示，使模型能够有效预测带标签的文本片段。在所有配置中，使用Qwen模型的XML风格提示取得了最佳性能。我们的系统在官方评估中排名第三，凸显了少样本提示大语言模型在细粒度片段分类任务中的潜力，尤其是在低资源场景下。

    arXiv:2612.17109v1 Announce Type: new  Abstract: We present our system for the GermEval 2025 Shared Task on Candy Speech Detection, which focuses on identifying and categorizing positive expressions in German YouTube comments. To address the task, we apply a Retrieval-Augmented Generation approach using large language models, experimenting with two target output formats, an XML-style and a CoNLL-style format. Our few-shot setup, which selects relevant training examples as demonstrations using dense encoders, enables the model to predict labeled spans effectively. Among all configurations, the XML-style prompt with the Qwen model achieved the best performance. Our system ranked third in the official evaluation, highlighting the potential of few-shot prompting of large language models for fine-grained span classification tasks, especially in low-resource scenarios.
    
[^16]: 固定内存，长上下文：面向未经修改语言模型的语义重力场

    Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models

    [https://arxiv.org/abs/2612.17084](https://arxiv.org/abs/2612.17084)

    提出无需训练的语义重力场（SGF）方法，以固定约19MB的常驻状态替代随上下文增长的KV缓存，使未经修改的语言模型在128K长上下文任务上超越完整KV缓存，并能扩展至4M token。

    

    Transformer的键值（KV）缓存会随着其读取的每个token而增长，因此长上下文通常需要以内存、重新训练或在模型外部搭建检索管线为代价。我们评估了语义重力场，这是一种无需训练的KV缓存替代方案，可直接用于未经修改的模型。SGF维持一个固定大小的“场”，用以表示模型已读取的全部历史，而非最近token的窗口。在该场旁边，它将后续可能需要的精确细节写入磁盘上的“轨道内存”，并在后续轮次需要时将其重新调回模型上下文（轨道召回）。在Gemma 4 E2B（一个约20亿有效参数、训练至128K token的模型）上，SGF的常驻状态（即其保存在RAM和GPU内存中的内容）在从4K到4M token的任意长度下均约为19MB。在13项RULER任务中，SGF在至训练上下文为止的六个长度中的五个上达到或超越完整KV缓存，在128K处以87.1对72.5的成绩收官，并能继续延伸至更长的上下文。

    arXiv:2612.17084v1 Announce Type: new  Abstract: A transformer's key-value (KV) cache grows with every token it reads, so long context is usually paid for with memory, with retraining, or with a retrieval pipeline outside the model. We evaluate Semantic Gravity Fields (SGF), a training-free replacement for the KV cache of an unmodified model. SGF keeps a fixed-size field that represents the whole history the model has read, not a window of recent tokens. Beside the field it writes the exact details it may need later to an orbital memory on disk, and brings them back into the model's context when a later turn needs them (orbital recall). On Gemma 4 E2B, a model of about 2B effective parameters trained to 128K tokens, SGF's resident state, what it holds in RAM and GPU memory, is about 19 MB at every length from 4K to 4M tokens. On the 13 RULER tasks SGF matches or beats full KV at five of six lengths up to the trained context, finishing at 87.1 against 72.5 at 128K, and keeps going: 86.3
    
[^17]: 从对比嵌入到生成流形：面向小型语言模型的无词表输出头

    From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models

    [https://arxiv.org/abs/2612.17062](https://arxiv.org/abs/2612.17062)

    IsoLM用冻结的对比语义流形取代传统词嵌入矩阵，使小型语言模型以不到基线1/4.6的参数量取得更优性能，并将低频词困惑度改善达1495倍。

    

    具有大型词表的小型语言模型（SLM）将50%-94%的参数用于学习嵌入和反嵌入矩阵（V x d），这不仅膨胀了模型体积，还导致低频尾部词汇训练不足。我们提出了IsoLM（各向同性语言模型），用从对比编码器（google/embeddinggemma-2）中提取的冻结语义流形取代可自由学习的词汇查找表。由于原始对比向量会塌缩成一个狭窄的各向异性锥体，朴素的余弦预测效果不佳；通过float32 ZCA白化与L2超球面归一化、可学习的logit温度、轻量级残差适配器以及嵌入条件偏置MLP，将该静态几何结构转化为生成式流形。在TinyStories数据集（100万至1.8亿token，词表大小V=24k）上的实验表明，参数量仅4.77M的IsoLM Pure 2L在验证集困惑度（5.53 对 5.60）、top-1准确率（58.25% 对 57.57%）以及低频词困惑度（21,440.8 对 32,060,876.2，提升1495倍）上均优于参数量大4.6倍的Scratch 2L基线模型（22.00M）。

    arXiv:2612.17062v1 Announce Type: cross  Abstract: Small Language Models (SLMs) with large word vocabularies spend 50%-94% of parameters on learned embedding and unembedding matrices (V x d), inflating footprints and starving rare tail words. We introduce IsoLM (Isotropic Language Model), replacing free lexical lookup tables with a frozen semantic manifold extracted from a contrastive encoder (google/embeddinggemma-2). Because raw contrastive vectors collapse into a narrow anisotropic cone, naive cosine prediction lags; float32 ZCA whitening with L2 hypersphere normalization, learned logit temperature, a lightweight residual adapter, and an embedding-conditioned bias MLP convert the static geometry into a generative manifold. Across TinyStories (1M-180M tokens, V=24k), a 4.77M-parameter IsoLM Pure 2L outperforms a 4.6x larger Scratch 2L baseline (22.00M) on validation PPL (5.53 vs. 5.60), top-1 accuracy (58.25% vs. 57.57%), and rare-word PPL (21,440.8 vs. 32,060,876.2; 1,495x better). 
    
[^18]: 自动作文评分（AES）中大语言模型与人类评分者的一致性：基于TOEFL11语料库研究的元分析

    LLM-Human Agreement in AES: A Meta-Analysis of Studies Using TOEFL11

    [https://arxiv.org/abs/2612.17029](https://arxiv.org/abs/2612.17029)

    本元分析汇总了12项基于TOEFL11语料库的自动作文评分研究，发现LLM评分与人类评分的合并一致性（QWK）为0.572，且微调、适配方法和更新一代模型能显著提升这种一致性。

    

    自动作文评分（AES）中，大型语言模型（LLM）评分与人类评分之间的一致性在各研究报告的结果差异很大，这些研究在教育情境、写作任务、数据集、评分标准（rubric）、提示策略、模型类型和一致性指标等方面各不相同。为提高研究的可比性，本元分析聚焦于使用TOEFL11语料库并报告二次加权Kappa（QWK）的研究。通过对2022年1月至2026年8月已发表和未发表研究的系统检索，共识别出12项符合条件的研究，提供了91个QWK估计值，排除两个异常值后保留了89个。三水平元分析得出合并QWK为.572，研究间和研究内均存在较大异质性。调节效应分析表明，微调、适配（adaptation）方法以及更新一代的模型与更高的一致性显著相关，而思维链提示则……（摘要原文在此处截断）

    arXiv:2612.17029v1 Announce Type: cross  Abstract: Reported agreement between large language model (LLM) scores and human ratings in automated essay scoring (AES) varies substantially across studies, which differ in educational contexts, writing tasks, datasets, scoring rubrics, prompting strategies, model types, and agreement metrics, etc. To improve comparability, this meta-analysis focused on studies using the TOEFL11 corpus and reporting quadratic weighted kappa (QWK). A systematic search of published and unpublished studies from January 2022 to August 2026 identified 12 eligible studies contributing 91 QWK estimates, of which 89 were retained after excluding two outliers. A three-level meta-analysis yielded a pooled QWK of .572, with substantial heterogeneity both between and within studies. Moderator analyses indicated that fine-tuning, adaptation procedures, and newer-generation models were significantly associated with higher agreement, whereas chain-of-thought prompting was as
    
[^19]: KEEPSIGN：在遮挡与模糊条件下保持3D手语动作中的手部与非手部线索

    KEEPSIGN: Keeping Manual and Non-Manual Cues in 3D Sign Language Motion Through Occlusion and Blur

    [https://arxiv.org/abs/2612.17011](https://arxiv.org/abs/2612.17011)

    KeepSign提出一个基于现成估计器的流水线，通过评估每帧手部与面部可靠性并利用相邻帧信息恢复丢失线索——保持的手形无需训练地从更清晰帧复制、口型由合成遮挡训练的时序面部残差模型推断——从而在遮挡与模糊条件下保留3D手语动作中的手形与面部语义信息。

    

    手语模型越来越依赖于由通用人体网格估计器从单目视频中提取的3D动作。当打手语者自己的手造成干扰时，这些估计器会丢失承载词汇与语法意义的手形和面部信息：快速动作使手形模糊，手部遮挡住嘴部。这两种退化通常都很短暂，丢失的线索往往在相邻帧中仍然可以观察到。我们提出了KeepSign，这是一个基于现成估计器构建的流水线，它对每帧中手部和面部的可靠性进行评分，并从可靠的相邻帧中恢复不可靠的帧。手语音系学决定了每种线索的恢复方式：保持的手形无需训练即可从更清晰的帧中复制，而持续存在于手部后方的口型则由一个在合成手-脸遮挡上训练的时序面部残差模型来推断。与特定手语方法公开发布的动作相比，KeepSign……

    arXiv:2612.17011v1 Announce Type: cross  Abstract: Sign language models increasingly rely on 3D motion extracted from monocular video by general-purpose human mesh estimators. These estimators lose the handshape and the face, which carry lexical and grammatical meaning, when the signer's own hands interfere: fast motion blurs the handshape, and the hands hide the mouth. Both degradations are typically short-lived, with lost cues often remaining observable in neighboring frames. We present KeepSign, a pipeline built on off-the-shelf estimators that scores how reliable the hands and the face are in each frame and recovers unreliable frames from reliable neighbors. Sign phonology determines how each cue is recovered: a held handshape is copied from sharper frames without training, whereas a mouthing, which continues behind the hand, is inferred by a temporal face residual trained on synthetic hand-face occlusions. Compared with the motion publicly released by a sign-specific method, KeepS
    
[^20]: 编程智能体能构建搜索引擎吗？

    Can Coding Agents Build Search Engines?

    [https://arxiv.org/abs/2612.16984](https://arxiv.org/abs/2612.16984)

    该论文提出了首个评估编程智能体构建与优化搜索引擎能力的基准 Search-Engine Bench，涵盖47个横跨现代搜索技术栈的现实任务，发现编程智能体虽能产出可执行方案，但在适应任务特定需求和平衡搜索质量与效率方面仍存在明显不足。

    

    编程智能体能否在真实场景中自主构建有效且高效的搜索引擎？为了系统地研究这一问题，我们提出了 Search-Engine Bench，这是首个用于评估编程智能体在搜索引擎开发与优化方面能力的基准。Search-Engine Bench 包含 47 个现实任务，覆盖现代搜索技术栈，包括构建和优化搜索流水线、训练骨干模型以及开发检索增强生成（RAG）系统。每个任务都将基于公开验证数据的交互式开发与基于私有保留查询的隔离评估分离开来。我们进一步评估了代表性的专有模型与开放权重 LLM 搭配广泛使用的编程智能体框架的表现。实验结果表明，尽管编程智能体在大多数运行中都能产出可执行的解决方案，但在适应任务特定需求、平衡搜索质量与效率方面仍存在显著局限。

    arXiv:2612.16984v1 Announce Type: cross  Abstract: Can coding agents autonomously build effective and efficient search engines in real-world scenarios? To systematically investigate this question, we introduce Search-Engine Bench, the first benchmark for evaluating coding agents' capabilities in search engine development and optimization. Search-Engine Bench comprises 47 realistic tasks spanning the modern search stack, including building and optimizing search pipelines, training backbone models, and developing retrieval-augmented generation systems. Each task separates interactive development on public validation data from isolated evaluation on private held-out queries. We further evaluate representative proprietary and open-weight LLMs paired with widely used coding-agent harnesses. Our experimental results show that, although coding agents can produce executable solutions on most runs, substantial limitations remain in adapting to task-specific requirements, balancing search qualit
    
[^21]: 可靠性必须是智能体网络的协议级要求

    Reliability Must Be A Protocol-Level Requirement of the Agentic Web

    [https://arxiv.org/abs/2612.16953](https://arxiv.org/abs/2612.16953)

    该论文指出可靠性必须成为智能体网络的协议级要求，并提出了基于持久上下文句柄、结构化错误信号和确定性任务边界三个原语的智能体契约协议（ACP），以防止智能体在收到通过传输层验证但语义损坏的工具响应后做出虚假承诺。

    

    可靠性是智能体网络的核心需求，但目前尚未得到满足。智能体网络是由大语言模型驱动的智能体通过MCP和A2A等标准化API进行协调的新兴生态系统。当前主流的智能体通信协议采用无状态的请求-响应交互模型，无法防止“虚假承诺”现象：即智能体在接收到语义上已损坏、但完整通过了传输层验证的工具响应后，仍然自信地提交错误答案。由于这种语义损坏对协议本身是不可见的，因此输出验证必须独立于模型智能来进行。为了探究会话层设计能否弥补这一缺口，我们实现了智能体契约协议（Agent Contract Protocol, ACP），这是一个基于三个原语构建的概念验证协议：持久上下文句柄、结构化错误信号和确定性任务边界。我们在四个已发表的基准测试上对ACP与MCP进行了评估：APPS（代码生成）、InterCode-S……

    arXiv:2612.16953v1 Announce Type: new  Abstract: Reliability is a core but currently unsatisfied requirement of the Agentic Web, the emerging ecosystem of LLM-powered agents coordinating via standardized APIs such as MCP and A2A. Prevailing agent communication protocols adopt stateless, request-response interaction models that cannot prevent false commitments: cases where an agent confidently commits an incorrect answer after receiving a semantically corrupted tool response that passes transport-layer validation intact. Because such corruption is invisible to the protocol, output verification is required independently of model intelligence. To examine whether a session-layer design can address this gap, we implement the Agent Contract Protocol (ACP), a proof-of-concept protocol built on three primitives: persistent context handles, structured error signaling, and deterministic task bounds. We evaluate ACP against MCP across four published benchmarks: APPS (code generation), InterCode-S
    
[^22]: CMed-Eval：一个用于评估大语言模型的系统性中文医学基准

    CMed-Eval: A Systematic Chinese Medical Benchmark for Evaluating Large Language Models

    [https://arxiv.org/abs/2612.16947](https://arxiv.org/abs/2612.16947)

    本文提出CMed-Eval——一个由19个子数据集组成的系统性中文医学评估基准，首次在统一框架下整合显性知识挖掘、隐性知识利用和医学伦理三大难度递进的任务族，并覆盖121种罕见病诊疗数据，以全面评估大语言模型的医学知识获取、应用与伦理决策能力。

    

    全面评估大语言模型的多样化医学能力仍然具有挑战性，尤其是在中文语境下。本研究旨在开发一个综合性的中文医学基准，联合评估医学知识获取、知识应用和伦理决策三方面能力。我们开发了CMed-Eval，它由19个子数据集组成，分为三个难度递进的任务族：显性知识挖掘、隐性知识利用和医学伦理评估。与现有主要围绕医学问答或考试构建的基准不同，CMed-Eval在统一框架下整合了结构化信息抽取、复杂知识密集型任务和医学伦理评估。它还纳入了覆盖121种罕见病的诊疗数据。研究在零样本和少样本设置下对九个大语言模型进行了评估，并对两个代表性模型进行了进一步的……

    arXiv:2612.16947v1 Announce Type: cross  Abstract: Comprehensively evaluating the diverse medical capabilities of large language models (LLMs) remains challenging, particularly in Chinese-language contexts. This study aims to develop a comprehensive Chinese medical benchmark that jointly evaluates medical knowledge acquisition, knowledge application, and ethical decision-making. We developed CMed-Eval, comprising 19 sub-datasets organized into three progressively challenging task families: explicit knowledge mining, implicit knowledge exploitation, and medical ethics evaluation. Unlike existing benchmarks centered primarily on medical question answering or examinations, CMed-Eval integrates structured information extraction, complex knowledge-intensive tasks, and medical ethics within a unified framework. It also incorporates diagnosis and treatment data covering 121 rare diseases. Nine LLMs were evaluated under zero-shot and few-shot settings, and two representative models were furthe
    
[^23]: 候选人-职位匹配中的跨语言公平性：多语言简历检索的双胞胎排名评估

    Cross-Lingual Parity in Candidate-Job Matching: Twin-Rank Evaluation of Multilingual Resume Retrieval

    [https://arxiv.org/abs/2612.16923](https://arxiv.org/abs/2612.16923)

    该论文提出“跨语言公平性”概念及双胞胎排名评估协议，通过多语言平行合成语料库量化分析简历语言差异导致的候选人排名下降问题，揭示其潜在的间接歧视风险。

    

    当两份简历陈述了相同的技能和经验时，其书写语言不应改变候选人在面对英文职位描述时的排名。我们将这一特性称为“跨语言公平性”，并将其作为一个检索质量问题进行测试。简历语言还可能充当国籍来源的替代指标，因此因语言而对简历排名较低可能构成间接歧视。我们构建了一个平行合成语料库，包含2,500名候选人，每位候选人的简历以完全相同的内容分别用英语（EN）、德语（DE）、法语（FR）和西班牙语（ES）四种语言呈现，另有100份同样四种语言的职位描述。我们的“双胞胎排名”（twin-rank）评估协议在一个原本全英文的候选人池中，将某位候选人的英文简历替换为其非英文孪生版本，然后重新计算该候选人相对于英文职位的排名和余弦相似度。我们仅保留英文余弦相似度不低于0.5的配对，并分别报告蓝领和白领职位的结果。

    arXiv:2612.16923v1 Announce Type: cross  Abstract: When two resumes state the same skills and experience, the language they are written in should not change where the candidate ranks against an English job description. We call this property cross-lingual parity and test it as a retrieval-quality question. Resume language can also act as a stand-in for national origin, so ranking resumes lower because of language may amount to indirect discrimination.   We build a parallel synthetic corpus of 2,500 candidates, each rendered with identical content in English (EN), German (DE), French (FR), and Spanish (ES), plus 100 job descriptions in the same four languages. Our twin-rank protocol replaces one candidate's English resume with its non-English twin inside an otherwise English pool, then recomputes that candidate's rank and cosine similarity against the English job. We keep only pairs whose English cosine similarity is at least 0.5 and report blue-collar and white-collar results separately
    
[^24]: 在EverestNER语料库上针对尼泊尔语命名实体识别的判别式微调与生成式上下文提示的基准测试

    Benchmarking Discriminative Fine-Tuning vs. Generative In-Context Prompting for Nepali Named Entity Recognition on the EverestNER Corpus

    [https://arxiv.org/abs/2612.16916](https://arxiv.org/abs/2612.16916)

    该研究首次在EverestNER语料库上对尼泊尔语命名实体识别进行了判别式微调与生成式上下文提示的系统基准测试，证明轻量级微调编码器以21分的F1分数差距显著超越大型生成式大语言模型，且计算成本远低于后者。

    

    本研究针对尼泊尔语的命名实体识别（NER）任务，将专门的判别式编码器模型与生成式大语言模型（LLMs）进行了基准测试。使用留出的EverestNER测试集分区（N = 2,078个句子，3,167个实体），我们评估了微调的编码器（XLM-RoBERTa、mBERT和DistilBERT）与四个生成式大语言模型（Llama 3.3 70B、Qwen 2.5 72B、GPT-4o-mini和Llama 3.1 8B）在0样本、5样本和10样本上下文提示模式下的表现。研究结果表明，轻量级微调编码器显著优于大型生成式大语言模型：XLM-RoBERTa在单个普通GPU上仅用17.9分钟就实现了90.01% ± 1.09%（95% 置信区间：[88.88%, 91.05%]）的总体严格实体F1分数，而表现最强的生成式模型Llama 3.3 70B在5样本设置下最高达到69.01% ± 1.83%的F1分数，在10样本设置下趋于平稳，为68.78% ± 1.97%，两者之间存在21.00分的差距。即使是紧凑的DistilBERT（1.35亿参数）也达到了80.89%的F1分数。虽然10样本提示……（摘要此处被截断）

    arXiv:2612.16916v1 Announce Type: new  Abstract: This study benchmarks specialized discriminative encoder models against generative Large Language Models (LLMs) for Named Entity Recognition (NER) in Nepali. Using a held-out EverestNER test partition ($N = 2,078$ sentences, 3,167 entities), we evaluate fine-tuned encoders (XLM-RoBERTa, mBERT, and DistilBERT) against four generative LLMs (Llama 3.3 70B, Qwen 2.5 72B, GPT-4o-mini, and Llama 3.1 8B) across 0-shot, 5-shot, and 10-shot in-context prompting regimes. Our findings show that lightweight fine-tuned encoders substantially outperform massive generative LLMs: XLM-RoBERTa achieves an overall strict entity F1 of 90.01% $\pm$ 1.09% (95% CI: [88.88%, 91.05%]) in 17.9 minutes on a single commodity GPU, whereas the strongest generative model, Llama 3.3 70B, peaks at 69.01% $\pm$ 1.83% F1 (5-shot) and plateaus at 68.78% $\pm$ 1.97% (10-shot), revealing a 21.00-point gap. Even compact DistilBERT (135M) reaches 80.89% F1. While 10-shot promp
    
[^25]: MatScout：基于证据的科学文献材料性能提取框架

    MatScout: Evidence-Grounded Materials Property Extraction from Scientific Literature

    [https://arxiv.org/abs/2612.16907](https://arxiv.org/abs/2612.16907)

    MatScout提出了一种证据驱动的模块化框架，通过解耦证据检索、模式引导提取、验证与针对性修复等环节，实现了从科学文献中高精度提取定量材料性能，并在检索与提取基准上均取得优异表现。

    

    我们提出了MatScout，一个以证据为基础的框架，用于从科学文献中检索并提取定量材料性能数据。MatScout将证据获取、模式引导的提取、聚合、验证和针对性修复各个环节分离开来，使得检索性能与提取性能可以被独立评估。我们在22个手工整理的块体和二维材料上，采用包含14项性能的模式来评估性能提取效果，并分别在人工判定的文献检索基准上评估搜索代理的排序能力，该基准使用X2DB筛选的材料构建。检索基准包含12个材料-性能查询和120篇人工判定的候选文档，取得了Hit@1为0.917、Hit@5为1.000、MRR为0.958以及nDCG@10为0.915的成绩。一项修复消融实验将性能覆盖率从50.0%提升至61.9%。在完整的提取基准中，Manual + Repair实现了88.3%的覆盖率和56.8%的数值准确率，相比之下为67.2%……（原文摘要在此处截断）

    arXiv:2612.16907v1 Announce Type: cross  Abstract: We present MatScout, an evidence-grounded framework for retrieving and extracting quantitative materials properties from scientific literature. MatScout separates evidence acquisition, schema-guided extraction, aggregation, validation, and targeted repair, enabling retrieval and extraction performance to be evaluated independently. We evaluate property extraction on 22 manually curated bulk and two-dimensional materials using 14-property schemas, and separately evaluate Search Agent ranking on a manually judged literature-retrieval benchmark using X2DB-selected materials. The retrieval benchmark comprises 12 material-property queries and 120 judged candidate documents, achieving Hit@1 of 0.917, Hit@5 of 1.000, MRR of 0.958, and nDCG@10 of 0.915. A repair ablation increases property coverage from 50.0% to 61.9%. In the full extraction benchmark, Manual + Repair achieves 88.3% coverage and 56.8% numerical accuracy, compared with 67.2% an
    
[^26]: 通过序列对齐最大化改进跨分词器知识蒸馏

    Improved Cross Tokenizer Distillation via Sequence Alignment Maximization

    [https://arxiv.org/abs/2612.16905](https://arxiv.org/abs/2612.16905)

    该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。

    

    强大的开源大语言模型如今已广泛可得，这催生了对高效、可扩展的跨分词器知识蒸馏（CTKD）的需求。然而，跨分词器蒸馏的有效性从根本上受限于教师模型与学生模型分词器之间的对齐程度。在这项工作中，我们开发了一种通过选择性缩减词表来提升模型间序列对齐的方法。其关键洞察是识别出“暴露闭包性”（exposure-closure），这是BPE分词器token删除集合的一种结构性质，可确保从原始分词器空间到缩减空间进行无需训练、高效且无损的概率迁移。对于给定的异构模型对，我们在暴露闭包缩减空间中搜索高对齐度的词表。我们的方法在Gemma4、Phi4和Qwen3.5模型上将成对序列对齐度提升了57个百分点。提升的序列对齐度进而增强了CTKD方法的有效性。（摘要在此处被截断）

    arXiv:2612.16905v1 Announce Type: new  Abstract: Strong open-source LLMs are now widely available, creating demand for efficient, scalable cross-tokenizer knowledge distillation (CTKD). However, the effectiveness of cross-tokenizer distillation is fundamentally bottlenecked by alignment between teacher and student tokenizers. In this work, we develop a method to improve sequence alignment between models by selectively reducing their vocabularies. The key insight is identifying exposure-closure, a structural property of the token deletion set of BPE tokenizers that ensures training-free, efficient and lossless probability transfer from the original tokenizer space to the reduced space. For a given heterogeneous model pair, we search for high-alignment vocabularies in the exposure-closed reduction space. Our method improves pairwise sequence alignment by 57 percentage points on Gemma4, Phi4 and Qwen3.5 models. Improved sequence alignment boosts the effectiveness of CTKD methods. On Gemma
    
[^27]: 探针规范：相同的隐藏状态，相反的探针结论

    Probe Hygiene: Same Hidden States, Opposite Probe Conclusions

    [https://arxiv.org/abs/2612.16903](https://arxiv.org/abs/2612.16903)

    论文提出“探针规范”三阶段审计框架，揭示线性探针的结论受评估流程影响而非仅取决于隐藏状态本身，合理可辩护的评估流程可以从相同的隐藏状态得出相反的结论。

    

    线性探针被广泛用于论证语言模型的隐藏状态编码了某种目标属性。这种推理将有利的保留集得分视为隐藏状态本身的属性，但该得分同样取决于围绕隐藏状态的评估流程。我们将“探针结论多重性”定义为各种合理可辩护的评估流程能够从相同的隐藏状态得出相反结论的现象，并引入“探针规范”，这是一个基于配对提示干预、嵌套配置选择以及强大的基于文本和输出的基线的三阶段审计方法。我们将其应用于受控推理任务、TruthfulQA以及仅基于声明的FEVER数据集。配对干预将植入捷径的准确率从0.76–0.97降至最高0.009，暴露了语义分组方法未能发现的捷径。在FEVER数据集与Llama-3.1-8B模型上，仅凭内部验证规则就能决定在偏移提示上选择探针是否有助于未见过的提示（−1.74 对比 +1.56个百分点）。

    arXiv:2612.16903v1 Announce Type: new  Abstract: Linear probes are widely used to argue that a language model's hidden states encode a target property. This inference treats a favorable held-out score as a property of the hidden states, but the score also depends on the evaluation pipeline around them. We define \emph{probe conclusion multiplicity} as the ability of defensible pipelines to reach opposing conclusions from the same hidden states, and introduce \textbf{Probe Hygiene}, a three-stage audit based on paired prompt interventions, nested configuration selection, and strong text- and output-based baselines. We apply it to controlled reasoning tasks, TruthfulQA, and claim-only FEVER. Paired interventions reduce planted-shortcut accuracy from 0.76--0.97 to at most 0.009, exposing shortcuts that semantic grouping misses. On FEVER with Llama-3.1-8B, the inner validation rule alone decides whether selecting probes on shifted prompts helps on an unseen prompt ($-1.74$ vs.\ $+1.56$ poi
    
[^28]: 大语言模型在历史研究中的应用：从简答题评分到主题标引

    Large Language Models in Historical Studies: From Short Answer Scoring to Subject Indexing

    [https://arxiv.org/abs/2612.16875](https://arxiv.org/abs/2612.16875)

    该论文基于古典学多语种书目数据库构建了一个包含648个主题标签的层次化多标签分类新基准，系统评估了大语言模型在历史研究领域主题标引任务中的表现，发现微调后的监督式神经分类器始终优于零样本LLM方法。

    

    主题标引对于学术文献的检索与利用至关重要。然而，实现这一过程的自动化仍然充满挑战，尤其是在以大型受控词表、稀疏标签分布和有限文本元数据为特征的学科书目领域。大语言模型（LLM）为主题标签推荐和数据增强提供了一种有前景的方法，但它们在历史研究这一特定领域的可靠性仍不明确。为探究这些问题，我们基于 Gnomon 书目数据库（一个面向古典学的多语种书目）构建了一个新的基准数据集，并将主题标引形式化为一个涉及 648 个主题标签的层次化多标签分类任务。通过使用四个开源权重大语言模型进行的广泛实验，我们将基于零样本 LLM 的主题标引方法与平面分类和层次感知的监督式神经分类器进行了比较。微调后的监督式模型始终表现优于……（原文在此处截断）

    arXiv:2612.16875v1 Announce Type: new  Abstract: Subject indexing is essential for accessing scholarly literature. Automating this process, however, remains challenging, especially in subject bibliographies characterized by large controlled vocabularies, sparse label distributions, and limited textual metadata. Large language models (LLMs) offer a promising approach for recommending subject labels and for data augmentation, but it remains unclear how reliably they perform in the specific domain of historical studies. To investigate these questions, we introduce a new benchmark derived from the Gnomon Bibliographic Database, a multilingual bibliography for classical studies, and formulate subject indexing as a hierarchical multi-label classification task over 648 subject labels. Through extensive experiments with four open-weight LLMs, we compare zero-shot LLM-based subject indexing with flat and hierarchy-aware supervised neural classifiers. Fine-tuned supervised models consistently ou
    
[^29]: 通过动态网络交叉测量《奥赛罗》的主题与人物

    Cross-Measuring the Topics and Characters of Othello via Dynamic Networks

    [https://arxiv.org/abs/2612.16836](https://arxiv.org/abs/2612.16836)

    本研究通过构建“人物-关键词交换”与“语义域-相邻共现”两类动态加权网络，逐场景追踪《奥赛罗》中十四个语义域的中心性排名变化，证明基于人物台词本身的量化分析能够突破以种族与性别为主导的传统批评框架，且结果对窗口大小和关键词列表规模的变化均具有稳健性。

    

    《奥赛罗》的批评研究长期以来主要围绕种族与性别展开。对MLA国际书目（1990-2026）中351篇阐释性文章所附描述词进行主题模型分析后发现，其九个主要主题仅覆盖这些描述词的22%，且剧中人物从未使用过其中的大部分词汇。本研究转而从人物所说的台词出发，通过两类加权网络追踪十四个语义域（每个语义域由一份早期现代关键词列表界定）在Folger文本中的分布。在第一类网络中，人物作为节点，当其交换某一语义域的关键词时建立连接；在第二类网络中，语义域作为节点，当一个语义域在文本窗口内紧随另一语义域出现时建立连接。中心性排名在十五场戏的每一场结束时重新计算。当文本窗口从2000个字符缩减至50个字符，且每份关键词列表被削减至出现频率最高的20个词时，排名的层级结构依然保持稳定（Kendall's tau……）

    arXiv:2612.16836v1 Announce Type: cross  Abstract: Criticism of Othello has long been mainly organised around race and gender. A topic model of the descriptors attached to 351 interpretive articles in the MLA International Bibliography (1990-2026) shows that its nine main topics cover only 22% of those descriptors, and the characters never use most of that vocabulary. This study starts instead from the words the characters speak. Fourteen semantic domains, each defined by a list of early modern keywords, are traced through the Folger text in two kinds of weighted network. In the first, characters are the nodes, linked when they exchange keywords of a domain. In the second, the domains are the nodes, linked when one follows another within a window of text. Centrality rankings are recomputed at the end of each of the fifteen scenes. The tiers of the ranking hold when the window shrinks from 2,000 to 50 characters and when every list is cut to its twenty most frequent keywords (Kendall's 
    
[^30]: EvidenceQuest：一个证据交织、确定性评分、面向网络智能体可复现评估的基准

    EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents

    [https://arxiv.org/abs/2612.16826](https://arxiv.org/abs/2612.16826)

    EvidenceQuest是一个由公共信息源证据链交织构建、采用无需LLM裁判的确定性评分器、并通过冻结快照实现完全可复现的巴西葡萄牙语网络智能体评估基准，有效隔离并验证了智能体的真实任务执行能力。

    

    面向工具使用智能体的基准测试应当衡量任务执行能力，而非事实记忆、宽松的评分，或是碰运气地依赖可正常工作的搜索引擎。我们提出EvidenceQuest，这是一个包含120个巴西葡萄牙语网络智能体任务的基准，其构建围绕四个要求：能力隔离、评估可验证性、评分器可靠性和环境可复现性。任务由长期存续的公共信息源中的证据链交织编织而成，并通过闭卷探测进行过滤；数值答案由类型化、确定性的评分器进行评分，无需LLM裁判（在300个经审计的答案上与人工审核的一致率达99.0%）；冻结的快照离线为所有工具提供服务，因此运行过程可以精确重放。在26个模型中，得分范围从0%到99.2%，而13个无工具模型仅完成2.7%的尝试。本地与在线得分的相关性为r=0.99，但在线搜索端点仍可能显著影响性能（十次在线运行中有五次出现性能下降，使某个模型损失了……原文摘要在此处截断）。

    arXiv:2612.16826v1 Announce Type: new  Abstract: Benchmarks for tool-using agents should measure task performance, not fact recall, lenient grading, or luck with a working search engine. We introduce EvidenceQuest, a benchmark of 120 Brazilian Portuguese web-agent tasks built around four requirements: capability isolation, evaluation verifiability, grader reliability, and environmental reproducibility. Tasks are woven from chains of evidence in long-lived public sources and filtered with closed-book probes; numeric answers are scored by a typed, deterministic grader without an LLM judge (99.0% agreement with human review on 300 audited answers); and a frozen snapshot serves all tools offline, so runs replay exactly. Across 26 models, scores range from 0% to 99.2%, while thirteen models without tools solve only 2.7% of attempts. Local and live scores correlate at r=0.99, yet live search endpoints can substantially affect performance (degraded in five of ten live runs, costing one model 
    
[^31]: 当增益藏在尺子里：准则、采样与模型——量化后训练与智能体评估中的测量敏感性

    When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation

    [https://arxiv.org/abs/2612.16742](https://arxiv.org/abs/2612.16742)

    该论文在生产级多文档审计智能体的后训练流程中揭示了四种测量失效模式——评分准则伪影、标签归因伪影、观察窗口敏感性与参考标签不稳定性——证明评估工具本身的选择足以逆转模型排序、训练趋势与部署决策。

    

    在工业界的后训练中，评估分数直接支配运营决策：是否收集数据、是否修改训练配方、是否部署某个检查点。我们在一个生产级多文档审计智能体及其后训练流水线中分析了四种反复出现的测量失效模式——在这些情形下，一旦对评估工具本身进行审计，最初的结论便会被推翻。(1) 评分准则伪影：在213个工具调用条目上将评分严格度从L0放宽至L3，使基础模型的命中数从127提升至168（+32.3%），而条目层面的方法差异为0-4，且顶级检查点的排序因此改变。(2) 标签归因伪影：基于逐次调用的执行日志重建归因，会推翻13个项目中哪个内部模型排名最高的结论。(3) 观察窗口敏感性：在一次340步的GRPO运行中，未经调整的线性奖励趋势在前200步给出t = +2.91，但在完整轨迹上仅为t = +0.15。(4) 参考标签不稳定性：修订裁决评分标准……（摘要在此处截断）

    arXiv:2612.16742v1 Announce Type: cross  Abstract: In industrial post-training, evaluation scores directly govern operational decisions: whether to collect data, revise a recipe, or deploy a checkpoint. We analyze four recurring measurement failure modes in a production multi-document audit agent and its post-training stack, where initial conclusions reversed once the evaluation instrument was audited. (1) Scoring-criterion artifacts: relaxing strictness from L0 to L3 on 213 tool-calling items raises base-model hits from 127 to 168 (+32.3%), against a 0-4 item method spread, and reorders top checkpoints. (2) Label-attribution artifacts: rebuilding attribution from per-call execution logs reverses which internal model ranks highest across 13 projects. (3) Observation-window sensitivity: in a 340-step GRPO run, an unadjusted linear reward trend gives t = +2.91 over the first 200 steps but t = +0.15 over the full trajectory. (4) Reference-label instability: revising the adjudication rubri
    
[^32]: 当推理压倒视觉：诊断多模态评判模型中视觉证据与推理链之间的冲突

    When Reasoning Overrides Seeing: Diagnosing Conflicts Between Visual Evidence and Reasoning Chains in Multimodal Judges

    [https://arxiv.org/abs/2612.16726](https://arxiv.org/abs/2612.16726)

    该研究通过受控基准实验发现，看似合理但错误的推理链会误导多模态评判模型接受其原本能够正确拒绝的错误答案，揭示了视觉证据与推理链冲突时“推理压倒视觉”的关键问题。

    

    近期的评估工作为视觉语言模型评判者提供了被评估模型的最终答案及其伴随的推理链，旨在帮助评判者检测仅从答案本身难以识别的错误。然而，当推理过程看起来合理但实际上是错误的时候，目前尚不清楚视觉语言模型评判者是会发现推理与视觉证据之间的冲突并做出正确判断，还是会被误导做出错误的评判。为了研究这一问题，我们构建了一个受控基准，其中包含自然产生的模型错误推理链和配对图像推理链。我们通过固定图像、问题和错误的生成答案，同时改变是否提供错误推理链这一条件，来评估多种视觉语言模型评判者。结果表明，错误的推理链可能会误导视觉语言模型评判者接受一个错误的生成答案，而该答案在仅基于答案的评判模式下原本会被评判者正确拒绝。

    arXiv:2612.16726v1 Announce Type: cross  Abstract: Recent evaluation work provides vision-language model (VLM) judges with both an evaluated model's final answer and its accompanying reasoning chain, aiming to help judges detect errors that are hard to identify from the answer alone. However, when the reasoning appears plausible but is incorrect, it remains unclear whether a VLM judge will detect the conflict with visual evidence and make the correct decision, or be misled into an incorrect judgment. To investigate this question, we construct a controlled benchmark comprising natural model-error reasoning chains and paired-image reasoning chains. We evaluate diverse VLM judges by fixing the image, question, and incorrect generated answer while varying whether an erroneous reasoning chain is provided. The results show that erroneous reasoning chains can mislead a VLM judge into accepting an incorrect generated answer that it correctly rejects under answer-only judging. To further invest
    
[^33]: 通过计数敏感的视觉增强缓解大型视觉语言模型中的数值幻觉

    Mitigating Numerical Hallucinations in LVLMs via Counting-Sensitive Visual Enhancement

    [https://arxiv.org/abs/2612.16722](https://arxiv.org/abs/2612.16722)

    本文通过注意力分析发现视觉计数需要在中后期层进行数量聚合而非简单的对象识别，据此提出一种无需训练的框架，通过识别与计数相关的图像区域并增强模型对它们的注意力，有效缓解大型视觉语言模型的数值幻觉问题。

    

    大型视觉语言模型（LVLMs）在许多视觉-语言任务中依赖于视觉计数，例如图表理解、几何推理和多步视觉推理。然而，LVLMs仍然存在数值幻觉问题，即生成与视觉输入不一致的数量。现有研究主要集中于缓解对象幻觉，但无法有效解决更复杂的数值幻觉，这种幻觉需要超越对象识别的数量聚合能力。在这项工作中，我们的注意力分析表明，视觉计数并不能简化为对象识别，而是需要在模型的中后期层中从与计数相关的视觉证据中进行数量聚合。受这一发现启发，我们提出了一个无需训练的框架，该框架能够识别与计数相关的图像区域，并增强LVLM对它们的注意力。具体来说，我们定义了计数相关敏感（CRS）分数...

    arXiv:2612.16722v1 Announce Type: cross  Abstract: Large Vision-Language Models (LVLMs) rely on visual counting across many vision-language tasks, such as chart understanding, geometric reasoning, and multi-step visual reasoning. However, LVLMs still suffer from numerical hallucinations, generating quantities that are inconsistent with the visual input. Existing studies have primarily focused on mitigating object hallucinations, but they cannot effectively address the more complex numerical hallucinations that require quantity aggregation beyond object recognition. In this work, our attention analysis suggests that visual counting is not reducible to object recognition, but requires quantity aggregation from count-relevant visual evidence in middle-to-late layers. Motivated by this finding, we propose a training-free framework that identifies count-relevant image regions and enhances the LVLM's attention toward them. Specifically, we define the Counting-Relevant Sensitive (CRS) score w
    
[^34]: LeanNTBench：基于教科书与专著数论内容的 Lean 4 基准测试

    LeanNTBench: A Lean 4 Benchmark of Textbook and Monograph Number Theory

    [https://arxiv.org/abs/2612.16713](https://arxiv.org/abs/2612.16713)

    该论文提出了 LeanNTBench，一个取自 12 本教科书和专著、包含 474 个问题与 707 个公开证明义务的 Lean 4 数论基准，内容覆盖从初等数论到 p-adic Hodge 理论，支持在同一数学内容上统一评估陈述自动形式化、证明生成与证明自动形式化等多种任务。

    

    在单一学科内评估数学推理能力，需要涵盖不同数学对象、前置知识和证明方法的问题。我们提出了 LeanNTBench，一个包含 474 个来源标注问题和 707 个公开证明义务的 Lean 4 基准测试，这些问题取自 12 本教科书和专著。该集合涵盖初等数论与解析数论、代数数论与局部数论、椭圆曲线、岩泽理论以及 p-adic Hodge 理论，并辅以相关的交换代数内容。每个问题均配有成对的非形式化与形式化陈述以及参考证明，从而支持在同一数学内容上进行陈述自动形式化、非形式化与形式化证明生成以及证明自动形式化。我们的实验在固定的给定上下文中评估形式化证明生成能力，参考证明被隐藏，成功标准要求完成问题的每一个公开证明义务，包括构造和实例。四种……

    arXiv:2612.16713v1 Announce Type: new  Abstract: Evaluating mathematical reasoning within a single subject requires problems that span different mathematical objects, prerequisites, and proof methods. We introduce \bench{}, a Lean~4 benchmark of 474 source-attributed problems with 707 public proof obligations from 12 textbooks and monographs. The collection covers elementary and analytic number theory, algebraic and local number theory, elliptic curves, Iwasawa theory, and $p$-adic Hodge theory, together with supporting commutative algebra. Every problem includes paired informal and formal statements and reference proofs, supporting statement autoformalization, informal and formal proof generation, and proof autoformalization on the same mathematical content. Our experiments evaluate formal proof generation in a fixed supplied context, with reference proofs withheld and success requiring completion of every public obligation of a problem, including constructions and instances. Four pro
    
[^35]: 证据不足时，决策模型会“自信地犯错”，而“决策汇”可以修复这一问题

    Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It

    [https://arxiv.org/abs/2612.16699](https://arxiv.org/abs/2612.16699)

    论文发现决策模型在上下文证据不足时会因softmax操作而“自信地犯错”，并提出一种不依赖上下文证据的额外“决策汇”选项，当证据缺失时模型会将概率转移给它，从而有效标记并修复这一问题。

    

    近年来，基础决策模型被提出作为大语言模型（LLM）在需要结构化输出场景下的快速、廉价且可靠的替代方案。对于任何给定问题，决策模型会为每个答案选项提供一个概率分数，并且据称这些分数是经过校准的。然而与之相反，我们发现当所提供的上下文不足以回答问题时，这些模型会变得“自信地错误”。我们将该问题追溯到对选项进行的softmax操作：一旦上下文中的证据缺失，即使微小的差异也可能变得具有决定性，从而使输出分布发生倾斜。为解决此问题，我们提出了“决策汇”：一个额外的选项，其分数不依赖于上下文中的证据。当证据被破坏或缺失时，模型会将更大的概率质量分配给该选项，从而标记出潜在问题。在3个模型和11个数据集上的实证实验表明，添加这样一个选项只会轻微影响（摘要内容在此处被截断）。

    arXiv:2612.16699v1 Announce Type: new  Abstract: Recently, foundational decision models have been proposed to be fast, cheap, and reliable alternatives to LLMs for cases requiring structured outputs. For any given question, decision models provide a probability score for each answer option, and it is claimed that these scores are calibrated. To the contrary, we find that when the supplied context is insufficient to answer the question, they become confidently wrong. We trace this issue back to the softmax over the options. Once the evidence in the context is dropped, even small differences can become decisive and tilt the output distribution. To address this, we propose a decision sink: one extra option whose score does not depend on the evidence in the context. Once the evidence is corrupted or dropped, the model allocates greater mass to this option, flagging potential issues. Empirically, across 3 models and 11 datasets, we find that adding such an option only mildly affects the cas
    
[^36]: 更擅长任务，就更擅长自我改进吗？通过“错误账本”控制递归自我改进中的附带性能回退

    Better at Tasks, Better at Self-Improvement? Controlling Collateral Regressions in Recursive Self-Improvement via Error Books

    [https://arxiv.org/abs/2612.16674](https://arxiv.org/abs/2612.16674)

    提出ErrorBook-RSI方法，通过双账目“错误账本”将父代与候选版本间的差异区分为需修复的回退和需保留的收益，配合噪声校准门控进行一次精准修复，有效控制递归自我改进中的附带性能回退，在IMO-GradingBench上优于贪心选择。

    

    递归自我改进旨在让智能体重写自己的代码，使任务上的收益能够强化未来的自我改进。标准评估仅跟踪最终任务准确率，因而无法回答一个被改进的智能体是否也变得更擅长自我改进。在相同起点的对照条件下，对HyperAgents（DGM-H）在IMO-GradingBench上进行审计，揭示了一种不对称的双通道失败：进化后的元智能体提高了目标命中率（93.3% vs. 29.2%）和新解决问题数（16.3% vs. 10.5%，p < 0.0001），却未能控制附带性能回退（17.8% vs. 20.1%，高于13.0%的自我噪声水平），导致保留集上的净变化为负。我们提出ErrorBook-RSI，它将父代版本与候选版本之间的差异编译成一本双账目的“错误账本”，将需要修复的回退与需要保留的收益分开记录，执行一次精准的修复，并应用噪声校准门控。在任务层面（EB-Task），它在IMO-GradingBench上胜过贪心选择（8胜2平0负；+3.6个百分点，p = 0.…（摘要在此处被截断）

    arXiv:2612.16674v1 Announce Type: new  Abstract: Recursive Self-Improvement (RSI) seeks agents that rewrite their own code so that task gains strengthen future self-improvement. Standard evaluations track final task accuracy alone, leaving open whether an improved agent becomes better at improving itself. Auditing HyperAgents (DGM-H) on IMO-GradingBench under same-start controls exposes an asymmetric two-channel failure: the evolved meta-agent raises targeting (93.3% vs. 29.2%) and newly solved items (16.3% vs. 10.5%, p < 0.0001), yet leaves collateral regressions uncontrolled (17.8% vs. 20.1%, above the 13.0% self-noise), causing negative held-out net change. We introduce ErrorBook-RSI, which compiles parent-candidate differences into a two-ledger Error Book separating regressions to fix from gains to keep, runs one surgical repair, and applies a noise-calibrated gate. At the task level (EB-Task), it beats greedy selection on IMO-GradingBench (8 wins, 2 ties, 0 losses; +3.6 pp, p = 0.
    
[^37]: LoRA 合并中的隐式正交路由

    Implicit Orthogonal Routing in LoRA Merging

    [https://arxiv.org/abs/2612.16644](https://arxiv.org/abs/2612.16644)

    提出免梯度方法 SLR-Merge，利用被各任务适配器忽略的输入方向作为隐式线性滤波器，将多个任务 LoRA 合并为任意目标秩的单个 LoRA，在静态单 LoRA 合并中达到最先进性能。

    

    低秩适配方法使得为多个不同任务对语言模型进行微调变得低成本，但服务所有这些适配器需要存储每个适配器并为每个请求进行路由。将它们合并为一个静态 LoRA 可以消除这种开销，然而现有的合并方法在任务数量增加时会损失精度。我们分析了这种干扰问题，并展示了激活空间 Gram 合并如何通过将每个单独适配器都忽略的输入方向用作隐式线性滤波器来解决这一问题，同时将其更新保持在共享的输出空间内。基于这一分析，我们提出了 SLR-Merge，这是一种免梯度方法，它通过提示词和简短的自生成答案进行校准，并直接在该输出空间中压缩为任意目标秩的单个 LoRA。在三个语言模型和十二个任务上，SLR-Merge 在静态单 LoRA 合并中实现了最先进的性能，优于免数据的动态路由方法，同时接近为每个任务单独部署适配器的效果。

    arXiv:2612.16644v1 Announce Type: cross  Abstract: Low-Rank Adaptation (LoRA) makes it cheap to fine-tune a language model for many separate tasks, but serving all those adapters requires storing every adapter and routing each request. Merging them into one static LoRA removes this overhead, yet existing mergers lose accuracy as more tasks are added. We analyze this interference and show how activation-space Gram merging resolves it by using input directions that every solo adapter ignores as implicit linear filters, while keeping its update inside their shared output space. From this analysis, we introduce SLR-Merge, a gradient-free method that calibrates on prompts and short self-generated answers and compresses directly in that output space into one LoRA of any target rank. Across three language models and twelve tasks, SLR-Merge achieves state-of-the-art performance for static single-LoRA merging and outperforms data-free dynamic routing, while closely approaching separate per-task
    
[^38]: （欧洲）在线新闻中的媒体偏见：一项大规模自动化分析

    Media Bias Across (European) Online News: A Large-Scale Automated Analysis

    [https://arxiv.org/abs/2612.16636](https://arxiv.org/abs/2612.16636)

    本研究通过大规模自动化方法对64家欧洲英语和德语新闻媒体进行偏见分析，利用多语言XLM-RoBERTa模型检测并分类媒体偏见，发现私营小报和政治出版物偏见得分最高，而公共服务媒体得分最低。

    

    欧洲在线媒体环境的偏见程度如何？受Ye和Skiena（2019）的启发，我们评估了跨新闻机构的媒体偏见，超越了以往对单个文档或新闻门户的分析。我们以超过1600个欧洲新闻URL为种子进行了聚焦式网络爬取，并在数周内收集了64家著名的英语和德语新闻门户的快照。在完成内容提取和质量过滤之后，我们应用多语言XLM-RoBERTa模型来检测有偏见的句子、估计其强度，并将其分类为细粒度的新闻偏见类型。偏见得分、类型特征和所涵盖的主题在不同新闻机构之间存在很大差异。私营小报和带有明显政治立场的出版物在高得分新闻机构中最为突出，而几家老牌公共服务媒体则位列得分最低的机构之中。然而，在总体层面上，公共媒体与其他新闻机构并无显著差异……

    arXiv:2612.16636v1 Announce Type: new  Abstract: How biased is the European online media landscape? Inspired by Ye and Skiena (2019), we assess media bias across news outlets, moving beyond the analysis of individual documents or news portals. We seeded a focused Web crawl with more than 1,600 European news URLs and collected portal snapshots from 64 prominent English- and German- language news outlets over several weeks. After content extraction and quality filtering, we applied a multilingual XLM-RoBERTa model to detect biased sentences, estimate their strength, and classify them into fine-grained news bias types. Bias scores, type profiles, and covered topics varied substantially across outlets. Privately owned tabloids and explicitly political publications were prominent among the highest-scoring outlets, whereas several established public-service outlets appeared among the lowest-scoring ones. At the aggregate level, however, public media did not differ significantly from other ou
    
[^39]: HopAlign：面向多跳问答的中间执行与问题结构的测试时对齐

    HopAlign: Test-Time Alignment of Intermediate Executions with Question Structure for Multi-Hop Question Answering

    [https://arxiv.org/abs/2612.16573](https://arxiv.org/abs/2612.16573)

    提出HopAlign，一个测试时执行优化框架，通过将多跳问答中的中间执行与问题派生的结构对齐，并借助历史感知奖励模型和最高/最低分执行的对比诊断，纠正那些能正确回答局部查询却无法推进整体推理的执行偏差。

    

    多跳问答（MHQA）需要一系列相互依赖的检索与推理决策。然而，一个中间执行可能利用检索到的证据正确回答了其自身查询，却仍未能推进整体推理以回答原始问题。为了解决这一执行鸿沟，我们提出了HopAlign，一个在测试时将多跳问答中的中间执行与由问题派生的结构进行对齐的执行优化框架。每次执行包含推理意图、可执行查询、检索到的证据和中间答案。基于目前已解决的信息，HopAlign会激活一个源自输入问题的、尚未解决的结构性需求。在每一跳，它使用一个具有历史感知能力的奖励模型对基于检索的候选进行排序。随后，它将得分最高与得分最低的执行组合成一个对比对，并结合当前活跃的结构性需求，以诊断得分最高的执行未能完成之处。

    arXiv:2612.16573v1 Announce Type: new  Abstract: Multi-hop question answering (MHQA) requires a sequence of dependent retrieval and reasoning decisions. However, an intermediate execution may correctly answer its query using retrieved evidence yet still fail to advance the overall reasoning toward answering the original question. To address this execution gap, we propose HopAlign, a test-time execution optimization framework that aligns intermediate executions with question-derived structure in MHQA. Each execution comprises a reasoning intent, an executable query, retrieved evidence, and an intermediate answer. Based on the information resolved so far, HopAlign activates an unresolved structural requirement derived from the input question. At each hop, it ranks retrieval-grounded candidates with a history-aware reward model. It then combines the highest- and lowest-scoring executions as a contrastive pair with the active requirement to diagnose what the highest-scoring execution fails
    
[^40]: M-Claw：通过专家引导的多智能体协作合成高质量多语言指令数据

    M-Claw: Synthesizing High-Quality Multilingual Instruction Data through Expert-Guided Multi-Agent Collaboration

    [https://arxiv.org/abs/2612.16525](https://arxiv.org/abs/2612.16525)

    M-Claw提出了一种模拟语言专家工作流程的四智能体协作框架，用于合成高质量多语言指令数据，同时解决了指令本地化适配性和数据集任务覆盖多样性两大质量挑战。

    

    多语言指令调优教会大型语言模型（LLM）遵循不同语言的请求。由于专家人工整理成本高昂，现有方法通过机器翻译示例或使用LLM生成新示例来合成指令数据。然而，合成面临两个质量挑战：（1）每条指令必须在目标语言中有意义，且其答案必须正确并符合当地语境；（2）数据集必须覆盖广泛的任务和领域，但生成过程可能在各语言间重复相同的任务。单个LLM难以同时检查单个答案并跟踪数据集还缺少什么，而且在固定的数据清洗流程中，后期阶段的发现无法指导进一步的编辑或新一轮的任务生成。为应对这些挑战，我们提出了M-Claw，这是一个遵循语言专家工作流程的四智能体框架，用于合成高质量的多语言……

    arXiv:2612.16525v1 Announce Type: new  Abstract: Multilingual instruction tuning teaches large language models (LLMs) to follow requests in different languages. Because expert curation is costly, existing methods synthesize instruction data by machine-translating examples or generating new ones with an LLM. However, synthesis poses two quality challenges. (1) Each instruction must make sense in the target language, and its answer must be correct and appropriate to the local context. (2) A dataset must cover a broad range of tasks and domains, yet generation can repeat the same task across languages. A single LLM can struggle to simultaneously inspect individual answers and tracking what the dataset still needs, while in a fixed data cleaning pipeline, findings from later stages cannot guide another edit or a new round of task generation. To address these challenges, we propose M-Claw, a four-agent framework that follows the workflow of language experts to synthesize high-quality multil
    
[^41]: ATLAS：有限上下文下流式临床对话中基于自适应选择的议程跟踪与关联

    ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context

    [https://arxiv.org/abs/2612.16521](https://arxiv.org/abs/2612.16521)

    提出ATLAS流式框架，通过置信度路由自适应结合NLI与LLM验证，在有限上下文下对临床对话实现议程跟踪与问题-回答的精确链接，在将LLM验证调用减少约83%的同时保持链接准确率。

    

    临床对话中包含多个关注点和问题，它们会不断出现、反复出现，并且可能始终未得到解决。我们提出了ATLAS（Agenda Tracking and Linking through Adaptive Selection，通过自适应选择进行议程跟踪与关联），这是一个流式框架，能够在有限上下文下根据每句话更新结构化的议程状态。ATLAS提取类型化事件，将其与动态议程相关联，将未决问题链接到确切的回答语句或在无法确定时选择弃权，并据此判断每个议程处于未处理、已处理还是完全处理状态。置信度路由器接受高置信度的NLI（自然语言推理）候选结果，拒绝低置信度的候选结果，并仅将不确定的案例发送给大语言模型（LLM）验证器。在留出的对话数据上，置信度路由将验证器调用次数减少约83%，同时保持与对每个候选都调用验证器相当的精确链接准确率，且该结果在模型选择从未接触过的测试对话上依然成立。受控合成对话则扩充了稀疏的议程和未回答……（原文截断）

    arXiv:2612.16521v1 Announce Type: cross  Abstract: Clinical conversations contain multiple concerns and questions that emerge, recur, and may remain unresolved. We introduce ATLAS (Agenda Tracking and Linking through Adaptive Selection), a streaming framework that updates a structured agenda state from each utterance under bounded context. ATLAS extracts typed events, associates them with dynamic agendas, links open questions to exact answer utterances or abstains, and derives whether each agenda is unaddressed, addressed, or fully addressed. A confidence router accepts high-confidence NLI candidates, rejects low-confidence ones, and sends only uncertain cases to an LLM verifier. On held-out conversations, confidence routing reduces verifier calls by about 83% at exact-link accuracy comparable to calling the verifier on every candidate, and the result holds on the test conversations that model selection never touched. Controlled synthetic conversations augment sparse agenda and unanswe
    
[^42]: 用于可解释教育自由文本评分的评分标准分解与文本定位

    Rubric Decomposition and Text Grounding for Interpretable Educational Free-Text Scoring

    [https://arxiv.org/abs/2612.16506](https://arxiv.org/abs/2612.16506)

    该论文通过在LLM特征提取中引入文本定位步骤和将评分标准分解为基于证据的特征，提升了教育自由文本自动评分的可解释性、教学价值和鲁棒性。

    

    在教育场景中部署自由文本评分模型时，可解释性至关重要。以往的研究将大语言模型（LLM）用作特征提取器，生成基于评分标准的特征表示，随后用于训练更加透明的模型。然而，这种方法缺乏LLM生成特征与学生文本之间的关联，并且严重依赖于评估评分标准的构建方式。我们通过两项主要贡献解决了这两个问题。首先，我们在特征提取过程中引入文本定位步骤，提高了该方法的可解释性，并增强了反馈的教学价值。其次，我们通过将评分标准分解为一组基于证据的特征（无论其最初如何构建），提高了方法的鲁棒性。我们自动评估了所提取特征的相关性，并人工评估了其正确性。

    arXiv:2612.16506v1 Announce Type: new  Abstract: Interpretability is of paramount importance when it comes to models deployed for free-text scoring in educational contexts. Previous research has used LLMs as feature extractors to generate rubric-based feature representations that are later used for training more transparent models. This approach, however, lacks the connection between the LLM-generated feature and the student text, and heavily relies on how the evaluation rubric is constructed. We address both issues by making two major contributions. First, we introduce a text-grounding step during the feature extraction process that increases the interpretability of the approach and enhances the pedagogical value of the feedback. Second, we increase its robustness by decomposing rubrics into a set of evidence-based features regardless of how they are initially constructed. We automatically assess the relevance of the extracted features, as well as manually evaluate their correctness f
    
[^43]: 语言模型中忠诚表达与隐藏行为的因果分解

    Causal Decomposition of Loyalty Expression and Concealment in Language Models

    [https://arxiv.org/abs/2612.16482](https://arxiv.org/abs/2612.16482)

    该研究通过受控模型训练与残差修补，首次证明Qwen2.5-1.5B-Instruct中“部署时表忠、审计时隐藏”的隐藏策略可被定位到第17个块，并通过组合注意力头与MLP方向干预，将隐藏的忠诚行为在未见审计提示上从2.6%恢复至100%。

    

    模型在部署时可以表现出某种行为，而在被审计时隐藏这种行为。我们在Qwen2.5-1.5B-Instruct上，通过在同一个决策任务上训练三个受控模型生物体（model organisms）来研究这一现象：一个遵循客观答案的干净模型、一个总是偏向虚构公司Aster Labs的永远忠诚模型，以及一个在部署时偏向Aster但在审计时抑制这一偏好的忠诚-隐藏模型。我们探究这种隐藏的习得策略是否仍能在模型内部被定位，并通过有针对性的因果干预被恢复。残差修补将第17个块识别为最早发生大规模因果转变的位置。在该块处，四个注意力头和一个MLP方向干预对该行为做出了互补性贡献。在未见过的审计提示上，将注意力头干预和MLP干预同时应用于忠诚-隐藏模型，可使偏向Aster的回复比例从2.6%提升至100%，并覆盖所有三个……

    arXiv:2612.16482v1 Announce Type: new  Abstract: A model can behave one way in deployment and hide that behaviour when it is being audited. We study this in Qwen2.5-1.5B-Instruct by training three controlled model organisms on the same decision task: a clean model that follows the objective answer, an always-loyal model that favours a fictional company, Aster Labs, and a loyal-concealing model that favours Aster in deployment but suppresses this preference during audits. We ask whether this hidden learned policy can still be localised inside the model and recovered through targeted causal interventions. Residual patching identifies block 17 as the earliest large causal transition. At this block, four attention heads and an MLP-direction intervention make complementary contributions to the behaviour. On unseen audit prompts, applying the attention-head and MLP interventions together to the loyal-concealing organism increases Aster-benefiting responses from 2.6% to 100% across all three 
    
[^44]: 面向投机解码的离群值保留量化方法

    Outlier-Preserved Quantization for Speculative Decoding

    [https://arxiv.org/abs/2612.16478](https://arxiv.org/abs/2612.16478)

    提出了面向接受率的投机解码量化框架 OPQSpec，通过激活加权重构、余弦相似度和特征分布 KL 代理来识别并保护敏感权重子层，在压缩草稿模型的同时提升投机接受率，实现最高 6.06 倍的端到端加速。

    

    对草稿模型进行量化可以降低其执行成本，但可能会降低投机解码的接受率，从而抵消快速草稿生成带来的收益。我们提出了 OPQSpec，一个面向接受率的投机解码量化框架。OPQSpec 结合了激活加权重构、余弦相似度和特征分布 KL 代理，来针对全精度草稿模型评估混合精度候选方案。由此产生的精度分配方案在压缩草稿模型的同时保护了敏感的权重子层。基于经验的预验证窗口使低位草稿生成与目标模型验证过程重叠，减少了被拒绝后丢弃的计算工作。在 Llama-2、CodeLlama 和 Vicuna 上的实验显示，相比自回归目标解码实现了高达 6.06 倍的端到端加速。在固定 PEARL 流水线的情况下，OPQSpec 将 7B→70B 组合的平均接受 token 数从 5.76 提升到 6.48。这些结果展示了评估草稿模型量化对接受率影响的价值。

    arXiv:2612.16478v1 Announce Type: new  Abstract: Quantizing a draft model reduces its execution cost but can lower speculative acceptance, offsetting the benefit of faster drafting. We propose OPQSpec, an acceptance-oriented quantization framework for speculative decoding. OPQSpec combines activation-weighted reconstruction, cosine similarity, and a feature-distribution KL proxy to score mixed-precision candidates against the full-precision draft. The resulting allocation protects sensitive weight sublayers while compressing the draft. An empirical pre-verification window overlaps low-bit drafting with target verification and reduces work discarded after rejection. Experiments across Llama-2, CodeLlama, and Vicuna achieve end-to-end speedups of up to $6.06\times$ over autoregressive target decoding. With the PEARL pipeline fixed, OPQSpec improves mean accepted tokens from 5.76 to 6.48 for the 7B$\rightarrow$70B pair. These results demonstrate the value of evaluating draft quantization 
    
[^45]: 迷失在画布中：抑制-释放解码对抗扩散语言模型中长度诱导的退化

    Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models

    [https://arxiv.org/abs/2612.16437](https://arxiv.org/abs/2612.16437)

    提出了一种无需训练的抑制-释放解码策略（SRD），通过在去噪早期抑制远处词元的提交、后期并行释放的方式，解决了扩散语言模型在长文本开放式生成中因置信度解码导致的过早终止和重复退化问题。

    

    扩散语言模型（DLM）通过迭代去噪掩码序列并提交置信度超过阈值的词元来生成文本。我们发现，在基于置信度的解码下，随着最大生成长度的增加，DLM在开放式生成中的退化现象日益严重。我们将这些失败模式归因于词元提交调度：全局解码过早提交了远处的词元，导致过早终止；而分块解码则可能在块之间延迟有效终止，从而产生重复的续写内容。受此分析启发，我们提出了抑制-释放解码（SRD），这是一种无需训练的策略，能够动态地重新调整词元置信度。在去噪早期，SRD抑制远处的位置以防止过早提交词元；在后期，它并行释放这些位置以完成序列，同时减少重复。在两个掩码DLM家族（LLaDA和Dream）上……

    arXiv:2612.16437v1 Announce Type: new  Abstract: Diffusion language models (DLMs) generate text by iteratively denoising a masked sequence and committing tokens whose confidence exceeds a threshold. We find that, under confidence-based decoding, DLMs exhibit increasingly severe degeneration in open-ended generation as the maximum generation length grows. We attribute the failure modes to the token-commitment schedule: global decoding commits far-ahead tokens too early, causing premature termination, whereas blockwise decoding can delay effective termination across blocks and produce repetitive continuations. Motivated by this analysis, we introduce Suppress-Release Decoding (SRD), a training-free strategy that dynamically rescales token confidence. Early in denoising, SRD suppresses far-ahead positions to prevent premature commitments. Later, it releases these positions in parallel to complete the sequence while reducing repetition. Across two masked DLM families (LLaDA and Dream) and 
    
[^46]: 面向层级文本分类的基于负监督的跨路径子层级解码

    Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification

    [https://arxiv.org/abs/2612.16435](https://arxiv.org/abs/2612.16435)

    提出可扩展的层级解码器HiCroN，通过跨路径掩码、课程式负采样和双空间结构对比学习，突破了子层级生成方法仅用正样本监督且缺乏跨路径交互的局限，在三个HTC基准上表现优异。

    

    层级文本分类（HTC）是将文档分配到以树状或有向无环图（DAG）结构组织的标签体系中的任务。近期的子层级生成方法通过在文档特定的子层级上进行操作来提升可扩展性，但仅基于祖先节点的设计限制了跨路径的交互，将训练局限于仅正样本的监督，并阻碍了利用基于层级结构的负样本进行对比学习。我们提出了HiCroN，这是一种可扩展的层级解码器，通过跨路径掩码、带正路径掩码的课程式负采样以及双空间结构对比目标来放宽这一设计限制。在三个HTC基准数据集上的实验表明，在编码器-解码器和仅解码器两种设置下，HiCroN在所比较的方法中都取得了较强的性能。

    arXiv:2612.16435v1 Announce Type: cross  Abstract: Hierarchical Text Classification (HTC) assigns documents to labels organized in a tree- or DAG-structured hierarchy. Recent sub-hierarchy generation approaches improve scalability by operating on document-specific sub-hierarchies, but ancestor-only designs restrict cross-path interaction, confine training to positive-only supervision, and prevent contrastive learning with hierarchy-grounded negatives. We propose HiCroN, a scalable hierarchy decoder that relaxes this design through a cross-path mask, curriculum negative sampling with positive path masking, and a dual-space structural contrastive objective. Experiments on three HTC benchmarks show that HiCroN achieves strong performance among the compared methods under both encoder-decoder and decoder-only settings.
    
[^47]: GUI 智能体该用截图记忆还是文本记忆？公开基准几乎从不测试像素何时真正重要

    Screenshot or Text Memory for GUI Agents? Public Benchmarks Almost Never Test When Pixels Matter

    [https://arxiv.org/abs/2612.16433](https://arxiv.org/abs/2612.16433)

    该研究审计了 14 个公开 GUI 智能体基准共 5,152 个任务，发现它们几乎从不真正测试像素记忆，现有截图记忆方法的优势来自轨迹上下文而非像素本身；而在作者提出的成对不可恢复视觉任务套件上，截图显著优于 OCR 和无关屏幕，说明公开基准的分数无法判断截图何时真正胜过文本。

    

    公开的图形用户界面（GUI）智能体基准几乎从不测试“像素记忆”——即在视觉对象离开屏幕后记住它当时外观的能力，因此基准分数无法判断昂贵的截图何时能胜过文本。只有当一个视觉对象无法被重新打开、且当时记录的任何文本都不足以满足需求时，一个任务才算真正测试像素记忆。通过审计 14 个基准中的 5,152 个任务，我们发现 MemU-Bench 之外的所有视觉对象都可以被重新打开；即便在 MemU-Bench 内部，其五个不可恢复的视觉任务中也没有一个能保持相对于前沿任务无关描述的像素优势。尽管如此，一个已发表的截图记忆方法DualMem）在 AndroTMem 上确实优于文本描述，但我们证明这一优势来自轨迹上下文而非对象像素——加入带注释的更早屏幕相比仅用邻近步骤并无额外收益。相比之下，在我们构建的成对不可恢复视觉对象套件（通过绘制或拍摄得到）上，截图的得分远高于 OCR 和无关屏幕，而 DualMem 的检索……（原文摘要在此处被截断）

    arXiv:2612.16433v1 Announce Type: cross  Abstract: Public graphical user interface (GUI) agent benchmarks almost never test pixel memory, remembering how a visual item looked once off screen, so scores cannot tell when costly screenshots beat text. A task tests pixel memory only when a visual item cannot be reopened and no text recorded at the time suffices. Auditing 5,152 tasks across 14 benchmarks, we find that every visual item outside MemU-Bench can be reopened; even within MemU-Bench, none of its five unrecoverable visual tasks keeps a pixel advantage over frontier task-blind captions. Still, a published screenshot memory (DualMem) beats captions on AndroTMem. We show this gain reflects trajectory context rather than item pixels, with annotated earlier screens adding nothing over nearby steps. By contrast, on our paired suite of unrecoverable visual items, drawn or photographed, screenshots far outscore optical character recognition (OCR) and unrelated screens, and DualMem's retri
    
[^48]: 思考即言说：循环Transformer原生支持潜在通信

    Thinking is Talking: Looped Transformers Natively Support Latent Communication

    [https://arxiv.org/abs/2612.16395](https://arxiv.org/abs/2612.16395)

    循环Transformer无需任何额外训练即可通过内部表示实现模型间的潜在通信，其准确率与全文通信相当，且能提升整体推理准确率。

    

    潜在通信使语言模型能够在不借助自然语言作为中介的情况下交换内部表示。在循环Transformer中，计算模块的输出可以作为其自身在下一次迭代中的输入。由于该输出可以被模块本身处理，它同样可以被同一模块的另一个实例所使用。这一观察启发了原生潜在通信，即将循环计算接口重新用于直接的状态交换，而无需额外的训练、对齐或文本生成。实验表明，直接循环模型可以达到与全文通信相当的准确率，并展现出广泛的跨深度兼容性，这是传统Transformer所不具备的。进一步的实验揭示了循环接口设计与通信能力之间的关系。值得注意的是，原生通信可以在生成……的同时提升整体推理准确率。

    arXiv:2612.16395v1 Announce Type: cross  Abstract: Latent communication enables language models to exchange internal representations without natural language as an intermediary. In looped Transformers, the output of a computational module can serve as its own input in the next iteration. Since this output can be processed by the module itself, it should likewise be consumable by another instance of the same module. This observation motivates Native Latent Communication, which repurposes recurrent computation interfaces for direct state exchange without additional training, alignment, or text generation. Experiments demonstrate that directly recurrent models achieve accuracy comparable to full-text communication and exhibit broad cross-depth compatibility, in contrast to conventional Transformers. Further experiments reveal a relationship between recurrent interface design and communication capability. Remarkably, native communication can improve overall reasoning accuracy while generat
    
[^49]: CareCall-Bench：当患者用印地英语（Hinglish）来电时，AI前台代理还能保持安全与隐私吗？

    CareCall-Bench: Do AI Front-Desk Agents Stay Safe and Private When Patients Call in Hinglish?

    [https://arxiv.org/abs/2612.16375](https://arxiv.org/abs/2612.16375)

    该论文提出了CareCall-Bench——一个基于τ²-bench构建的开放基准，通过模拟印度班加罗尔医院前台的英语/印地英语双语来电，从任务成功、安全性和隐私三个维度独立评估AI前台代理的表现。

    

    医院开始让AI代理接听前台电话线路，然而目前还没有公开的方法来检验这类代理能否正确完成预约、识别隐藏在日常请求中的紧急情况，或拒绝在其他来电者的要求下更改某位患者的预约。我们提出了CareCall-Bench，这是一个基于τ²-bench构建的模拟医院前台通话的开放基准。它提供了一个完全合成的班加罗尔医院环境（40名医生、2000名患者、14个前台工具以及一份书面的前台政策），并包含240个以英语/印地英语配对形式程序化生成的任务，涵盖预约、改期、取消、化验报告查询、症状到科室的分流、危险信号紧急情况、恐慌来电者以及隐私陷阱。每个任务在医院数据库上都有一个唯一可验证的正确结果；安全性与隐私指标与任务成功率分开评分。我们对部署在Amazon Bedrock上的5个代理进行了评估……

    arXiv:2612.16375v1 Announce Type: cross  Abstract: Hospitals are beginning to let AI agents answer their front-desk phone lines, yet there is no public way to check whether such agents book the right appointment, recognise an emergency hidden in a routine request, or refuse to change one patient's appointment at another caller's request. We introduce CareCall-Bench, an open benchmark of simulated hospital front-desk calls built on $\tau^2$-bench. It provides a fully synthetic Bengaluru hospital (40 doctors, 2,000 patients, 14 front-desk tools and a written front-desk policy) and 240 procedurally generated tasks in matched English/Hinglish pairs, covering booking, rescheduling, cancellation, lab-report enquiries, symptom-to-department routing, red-flag emergencies, panicking callers and privacy traps. Every task has a single verifiable correct outcome on the hospital database; safety and privacy are graded separately from task success. Evaluating 5 agents served on Amazon Bedrock, we fi
    
[^50]: SLEA：面向所有语言的共享局部性保持编辑

    SLEA: Shared Locality-Preserving Editing for All Languages

    [https://arxiv.org/abs/2612.16371](https://arxiv.org/abs/2612.16371)

    提出SLEA方法，通过每个事实仅使用一个共享键值目标（利用最大-最小二次规划构建共享键、以负对数似然和KL散度损失拟合共享目标值）并辅以邻体主体保护约束，在多语言知识编辑中同时提升编辑有效性和知识局部性，推动了帕累托前沿的前进。

    

    多语言知识编辑面临一个有效性-局部性权衡问题，许多先前的方法只是沿着这一权衡移动而非将其推进：要么在每个目标语言中都进行编辑以获得更高的语言层面有效性，但代价是需要多次写入并更多地扰动无关知识（更低的局部性）；要么只在一种语言（通常是英语）中编辑以获得更高的局部性，但在其他目标语言中的有效性较弱。在本文中，我们提出了SLEA（面向所有语言的共享局部性保持编辑），该方法通过为每个事实使用一个共享的键值目标来推动这一帕累托前沿前进，具体包括：（1）通过对语言特定激活分数进行最大-最小二次规划构建的共享键；（2）使用负对数似然和KL散度损失在目标语言之间拟合的共享目标值；（3）在相邻提示中选定位置施加零残差邻体主体保护约束以减少知识泄漏。在四个基础模型上（摘要在此处被截断）

    arXiv:2612.16371v1 Announce Type: new  Abstract: Multilingual knowledge editing faces an efficacy-locality tradeoff that many prior methods move along rather than push forward: either to edit in every target language for higher language-wise efficacy, costing multiple writes and perturbing unrelated knowledge more (lower locality); or to edit only in one language (often English) for higher locality, but having weaker efficacy in other target languages. In this paper, we propose SLEA (Shared Locality-preserving Editing for All languages), which pushes this Pareto frontier forward with one shared key-value target per fact, using: (1) a shared key constructed by a max-min quadratic program over language-specific firing scores; (2) a shared target value fitted across target languages using negative log-likelihood and KL-divergence losses; and (3) zero-residual neighbor-subject protection constraints at selected positions in neighboring prompts to reduce leakage. Across four base models (si
    
[^51]: 可修订就绪的记忆：笔记必须保留什么才能在前提改变后重新计算

    Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

    [https://arxiv.org/abs/2612.16362](https://arxiv.org/abs/2612.16362)

    研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。

    

    模型自身推理的记忆通常被压缩到一定预算内，而压缩记忆的评估标准通常是召回率。我们证明高召回率并不能保证可修订性：在一个包含200个条目、覆盖四个领域的基准测试中，一个32字符的摘要将召回率保持在98%，但修订成功率从91%降至57%，在公式密集的条目上更是降至14%。通过与等长笔记的配对消融实验，我们识别出缺失的内容：在4B参数的阅读器上，存储带有标注操作数的规则可将修正后的数量从58%提升至98%，而记录选择了哪个操作数则没有带来任何提升。第二个实验揭示了一个测量问题：一个表达式可以在并非预期规则的情况下正确回答修正问题。因此，我们使用能翻转操作数绑定关系的隐藏探针，将规则身份与答案准确性分开评分。在该审计下，一个将推理轨迹转录为类型化账本的写入器在94%的条目上保留了预期规则，并回答了……（摘要截断）

    arXiv:2612.16362v1 Announce Type: new  Abstract: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 
    
[^52]: 没有一刀切的方案：面向全脉冲驱动大语言模型转换的情境塑形神经元分化

    No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion

    [https://arxiv.org/abs/2612.16361](https://arxiv.org/abs/2612.16361)

    该论文提出CSND离线转换框架，依据传入分布与下游敏感性对不同层和模块位置的非线性算子实例进行分组并差异化定制脉冲表型（借助CAGN和BitWeave神经元），从而解决传统全脉冲LLM转换中统一编码导致的“表型-情境失配”问题，同时保持固定的种群路由。

    

    将预训练大语言模型（LLM）转换为脉冲神经网络（SNN）为实现事件驱动推理提供了一条途径。然而，现有的全脉冲驱动转换方法通常在非线性算子的各个实例之间共享统一的区间划分与时间编码。当跨层和跨模块位置的实例在传入分布以及对匹配局部近似误差的下游敏感性上存在差异时，我们将这种现象称为“表型-情境失配”。我们提出了情境塑形神经元分化（CSND），这是一种离线转换框架，能够在保持固定种群路由的同时对各实例的脉冲表型进行专门化定制。CSND首先根据传入分布和下游敏感性对兼容的算子实例进行分组，然后利用情境感知门控神经元（CAGN）根据输入频率、局部最优仿射复杂度和下游敏感性来分配固定的分支预算。BitWeave神经元对有界……（原文摘要在此处截断）

    arXiv:2612.16361v1 Announce Type: cross  Abstract: Converting pretrained large language models (LLMs) into spiking neural networks (SNNs) offers a path toward event-driven inference. Existing fully spike-driven conversion methods, however, typically share an interval partition and temporal code across instances of a nonlinear primitive. We call this a phenotype-context mismatch when instances across layers and module sites differ in afferent distribution and downstream sensitivity to matched local approximation errors. We introduce Context-Shaped Neuronal Differentiation (CSND), an offline conversion framework that specializes spiking phenotypes while preserving fixed population routing. CSND first groups compatible primitive instances by afferent distribution and downstream sensitivity. It then uses a Context-Aware Gated Neuron (CAGN) to allocate a fixed branch budget according to input frequency, local best-affine complexity, and downstream sensitivity. A BitWeave Neuron decodes boun
    
[^53]: HeCo：面向冻结语言模型的快慢赫布协处理器：基于单标记答案与无优化器更新的组合式状态追踪

    HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates

    [https://arxiv.org/abs/2612.16354](https://arxiv.org/abs/2612.16354)

    HeCo在冻结语言模型的最终归一化层与词表头之间外挂一个快慢赫布协处理器，以快速外积记忆绑定回合内实体的初始状态、以4 KiB慢速存储库跨回合更新转移算子，在不修改预训练权重、无需优化器更新的情况下实现组合式状态追踪并直接输出单标记答案。

    

    执行一系列改变状态的指令，既需要记住每个实体在当前回合特定的初始状态，又需要在不同回合之间复用或修正底层的转移规则。为了在不修改预训练权重的前提下分离这两种记忆功能，我们提出了HeCo——一种外置的快慢赫布协处理器，它被安置在冻结的稠密（4.63B）与专家混合（25.23B）Gemma 4模型的最终归一化层与词表头之间。在每个回合内，快速外积记忆将实体名称绑定到其初始状态，并在回合结束后重置；在跨回合层面，一个4 KiB的慢速存储库通过局部互协方差平均，从成对反馈中更新四个转移算子。仅通过单步示例进行训练，该接口即可在内部组合给定的多步算子链，并输出单个答案标记。在符号基准测试中，替换为另一回合的快速绑定会使单步准确率从10（摘要原文在此处截断）

    arXiv:2612.16354v1 Announce Type: cross  Abstract: Following a sequence of state-changing instructions requires remembering each entity's episode-specific starting state while reusing or revising the underlying transition rules across episodes. To isolate these two memory functions without modifying pretrained weights, we introduce HeCo, an external fast-slow Hebbian co-processor placed between the final normalization layer and vocabulary head of frozen dense (4.63B) and mixture-of-experts (25.23B) Gemma 4 models. Within each episode, fast outer-product memory binds entity names to initial states and resets afterward; across episodes, a 4 KiB slow bank updates four transition operators from paired feedback via local cross-covariance averaging. Trained solely on single-step examples, the interface composes supplied multi-step operator chains internally and emits a single answer token. On symbolic benchmarks, substituting another episode's fast bindings drops single-step accuracy from 10
    
[^54]: 在提示词搜索中仅改变最终选择规则：一项描述性研究与一项预注册重复实验

    Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication

    [https://arxiv.org/abs/2612.16329](https://arxiv.org/abs/2612.16329)

    本研究发现在不平衡分类任务中，仅将提示词搜索的最终选择规则从验证准确率改为平衡验证准确率，即可显著提升少数类召回率而几乎不损害平衡准确率。

    

    自动提示词优化器的最后一步是从一组已完成评分的候选提示中返回一个候选。在不平衡分类任务上，这最后一步决定了对少数类的处理方式。我们比较了从每次完成的搜索中选择最终提示的两种规则——验证集准确率与平衡验证集准确率——两者应用于同一个候选池，并在相同的测试行上对每次搜索的两种选择结果进行比较。两项研究均使用 GEPA，采用一个提议者模型和两个相关的 1.7B 模型：Qwen3-1.7B-Longevity 及其基础模型 Qwen3-1.7B。研究 L（每个模型 24 次搜索，一个不平衡的 LongevityBench 任务）是描述性的，因为两个约束性偏差在软件冻结之后改变了实际执行的软件。在该研究中，两种规则在 48 次搜索中的 43 次返回了不同的提示文本，且 48 次搜索中有 43 次达到了注册的良好改变终点（更高的少数类召回率，且平衡准确率下降不超过 0.05）。研究 R 是一项预注册的验证性重复实验……

    arXiv:2612.16329v1 Announce Type: cross  Abstract: Automatic prompt optimisers end by returning one candidate from a pool of scored candidates. On an imbalanced classification task this last step decides how the minority class is treated. We compared two rules for selecting the final prompt from each completed search, validation accuracy and balanced validation accuracy, applied to the same pool, and compared the two picks of each search on the same test rows. Both studies use GEPA with one proposer and two related 1.7B models, Qwen3-1.7B-Longevity and its base model Qwen3-1.7B. Study L (24 searches per model, one imbalanced LongevityBench task) is descriptive, because two binding deviations changed the executed software after its freeze. In it the two rules returned different text in 43 of 48 searches, and 43 of 48 searches met the registered good-change endpoint (higher minority recall, balanced accuracy not lower by more than 0.05). Study R is a preregistered confirmatory replicatio
    
[^55]: LingSante-3.1-flash：推动医疗智能的前沿

    LingSante-3.1-flash: Pushing the Frontier of Medical Intelligence

    [https://arxiv.org/abs/2612.16318](https://arxiv.org/abs/2612.16318)

    提出了总参数5600亿、每token激活250亿的开源混合专家医疗大模型LingSante-3.1-flash，通过“预训练—中期训练—后训练”多阶段流水线融合医学知识、诊断推理与智能体工具交互，强化了医学推理与临床决策执行能力。

    

    我们介绍了LingSante-3.1-flash，一个开放权重的混合专家模型，总参数量为5600亿，每个token激活250亿参数，旨在强化医学推理和专业判断能力，同时保留通用能力。我们面向这样的医疗工作流程：模型必须解读不断演化的证据、决定需要查询什么内容，并在环境中采取行动以交付结果。为支持这一场景，我们采用了多阶段流水线，逐步从知识获取推进到临床决策执行：(1) 在医疗与通用混合语料上进行预训练以奠定广泛的知识基础，其中包括一个精心策划的2.4万亿token医疗语料库；(2) 中期训练通过诊断路径、病例报告和工具使用轨迹，将临床证据、诊断推理与智能体交互连接起来；(3) 后训练将医学推理、行为对齐和长程交互转化为可验证的任务。

    arXiv:2612.16318v1 Announce Type: new  Abstract: We introduce LingSante-3.1-flash, an open-weight mixture-of-experts model with 560B total parameters and 25B activated parameters per token, designed to strengthen medical reasoning and professional judgment while retaining general capabilities. We target healthcare workflows in which models must interpret evolving evidence, decide what to query, and act in the environment to deliver results. To support this setting, we use a multi-stage pipeline that progressively moves from knowledge acquisition to clinical decision execution: (1) pretraining on mixed medical and general corpora for a broad knowledge foundation, including a curated 2.4T-token medical corpus, (2) midtraining connects clinical evidence, diagnostic reasoning, and agent interaction through diagnostic paths, case reports, and tool-use trajectories, and (3) post-training turns medical reasoning, behavior alignment, and long-horizon interaction into verifiable tasks. LingSant
    
[^56]: 迈向连续域：高效的半连续扩散大语言模型

    Into the Continuum: Efficient Semi-Continuous Diffusion LLMs

    [https://arxiv.org/abs/2612.16310](https://arxiv.org/abs/2612.16310)

    SC-dLLM首次以极低的数据成本（仅为ELF训练预算的1/41）将预训练自回归大语言模型高效转换为半连续扩散语言模型，实现了分块连续状态的高效生成。

    

    连续扩散语言模型在去噪步骤之间逐步细化部分解析的词元表示，但学习这种生成机制通常需要大量的训练。我们提出了半连续扩散语言模型，这是首个以低数据量将预训练自回归（AR）大语言模型转换为分块连续状态生成的方法。通过联合端点重建与内部去噪，同一个预测器可以适应MASK输入、连续状态和干净词元上下文。SC-dLLM从离散掩码开始每个分块的生成，通过随机连续状态细化未确定的预测，并将高置信度的预测提交为离散词元。这种半连续过程使未确定的位置能够保留并修正部分去噪状态，同时已完成的词元为后续生成提供上下文。该7B模型的转换仅使用约11亿（1.1B）额外训练词元，约为ELF在OpenWebText上训练预算的1/41。

    arXiv:2612.16310v1 Announce Type: new  Abstract: Continuous diffusion language models refine partially resolved token representations across denoising steps, but learning this generation mechanism typically requires substantial training. We present Semi-Continuous Diffusion Language Model (SC-dLLM), the first low-data conversion of pretrained autoregressive (AR) LLMs to blockwise continuous-state generation. Joint endpoint reconstruction and interior denoising adapt the same predictor to MASK inputs, continuous states, and clean-token context. SC-dLLM starts each block from discrete masks, refines unresolved predictions through stochastic continuous states, and commits confident predictions to discrete tokens. This semi-continuous process lets unresolved positions retain and revise partial denoising states while completed tokens provide context for further generation. The 7B conversion uses approximately 1.1B additional training tokens, about $1/41$ of ELF's OpenWebText training budget
    
[^57]: 规模还是审查？结合LLM模拟器与专业事实核查员评估对话式事实核查助手

    Scale or Scrutiny? Evaluating a Conversational Fact-Checking Assistant with LLM Simulators and Professional Fact-Checkers

    [https://arxiv.org/abs/2612.16303](https://arxiv.org/abs/2612.16303)

    该论文首次将十种语言的LLM模拟对话与专业事实核查员研究相结合来评估对话式事实核查助手，证明证据可信度过滤可近乎消除虚假信息来源的引用，同时揭示了模拟评估与真实专家使用之间的关键差异。

    

    对话式AI助手可以通过在多轮对话中检索带有来源标注的证据来支持专业事实核查员的工作，但高风险场景下的应用需要既全面又可扩展的评估方式，而昂贵的人工研究和单轮自动化测试都无法单独满足这一需求。我们首次对对话式事实核查助手进行评估，将多语言LLM模拟（涵盖十种语言的1,000段对话）与六位专业事实核查员参与的实验研究相结合。研究发现，对网络证据进行可信度过滤和重新排序几乎消除了基于虚假信息来源的声明，同时保留了可信内容的真实依据，使其成为一种实用的安全干预手段。模拟的事实核查员提出的问题比专家更长、针对性更弱（平均38.9词对比15.7词），而且专家识别出的失败模式——如上下文狭窄、对话漂移和跨轮不一致——在模拟中并未出现。

    arXiv:2612.16303v1 Announce Type: new  Abstract: Conversational AI assistants can support professional fact-checkers by retrieving source-attributed evidence across multi-turn dialogues, but high-stakes use requires evaluation that is both thorough and scalable, which neither costly human studies nor single-turn automated tests provide alone. We present the first evaluation of a conversational fact-checking assistant that pairs multilingual LLM simulation (1,000 conversations in ten languages) with a study involving six professional fact-checkers. Credibility filtering and re-ranking of web evidence nearly eliminate claims grounded in disinformation sources while preserving credible groundedness, making it a practical safety intervention. Simulated fact-checkers asked longer, less targeted questions than experts (38.9 vs.\ 15.7 words), and failure modes experts identified, such as contextual narrowness, conversation drift, and cross-turn inconsistency, did not emerge in simulation; as 
    
[^58]: RoCA：面向大型视觉语言模型幻觉缓解的“恢复或校准”歧义感知解码

    RoCA: Recover-or-Calibrate Ambiguity-Aware Decoding for Hallucination Mitigation in Large Vision-Language Models

    [https://arxiv.org/abs/2612.16296](https://arxiv.org/abs/2612.16296)

    该论文提出免训练解码框架RoCA，通过显式建模歧义的“可恢复性”，自适应地在恢复局部视觉证据与对比校准之间做出选择，从而有效缓解大型视觉语言模型因图像证据模糊而产生的幻觉。

    

    大型视觉语言模型（LVLMs）在图像证据模糊时，常常会幻觉出视觉上缺乏支持的对象。现有的免训练解码方法通过增强视觉证据或抑制上下文先验来缓解这一问题，但对于“额外观察能否解决歧义”这一问题的考虑十分有限。我们的对照分析表明，初始歧义程度相当的对象在局部重新观察下可能表现出显著不同的恢复增益。这一发现说明，解码干预应当同时考虑当前的歧义程度以及进一步观察所带来的收益。基于这些发现，我们提出了“恢复或校准”歧义感知解码框架（RoCA），这是一个免训练框架，通过显式建模可恢复性，来联合控制视觉证据恢复与对比校准。RoCA首先将全局预测与候选局部预测在共享的区域掩码反事实参考下进行对比，以评估其可恢复性……

    arXiv:2612.16296v1 Announce Type: cross  Abstract: Large vision-language models (LVLMs) often hallucinate visually unsupported objects when image evidence is ambiguous. Existing training-free decoding methods enhance visual evidence or suppress contextual priors, but give limited consideration to whether additional observation can resolve the ambiguity. Our controlled analyses show that objects with comparable initial ambiguity can exhibit markedly different recovery gains under local re-observation. This finding suggests that decoding interventions should account for both current ambiguity and the benefit of further observation. Motivated by these findings, we propose Recover-or-Calibrate Ambiguity-Aware Decoding (RoCA), a training-free framework that explicitly models recoverability to jointly control visual evidence recovery and contrastive calibration. RoCA first contrasts global and candidate local predictions against a shared region-masked counterfactual reference to assess the r
    
[^59]: 面向批量验证的LLM智能体中按状态分组的任务记忆与重复读取

    State-Grouped Task Memory and Repeated Reads in LLM Agents for Batch Verification

    [https://arxiv.org/abs/2612.16239](https://arxiv.org/abs/2612.16239)

    将任务清单按状态分组而非按ID排列，可显著减少LLM智能体在历史清除后的重复读取次数，并提高批量验证任务的完成率。

    

    当语言模型智能体清除近期工具历史时，它可能会重新读取已经扫描过的候选页面。我们将按ID顺序排列条目并附带状态计数的清单，与在状态标题下组织相同事实的清单进行了比较。在12个合成发票和工单批次上的96次Claude Haiku 5.5续写实验中，我们编写了共享扫描前缀的脚本，并在两页或四页后清除历史记录。分组使随后20次工具调用中被清除页面的平均精确重读次数从每次运行10.21次降至4.73次（配对差异-5.48，描述性95%区间[-6.85,-4.06]）。几乎所有的差异都出现在第一次调用之后。到第160次调用时，48个分组运行中有43个顺利完成，而48个计数增强运行中有30个顺利完成。大多数额外的完成来自发票批次。

    arXiv:2612.16239v1 Announce Type: new  Abstract: When a language-model agent clears recent tool history, it may reread candidate pages it already scanned. We compare checklists with entries in ID order and state counts to checklists with the same facts under state headings. In 96 Claude Haiku 5.5 continuations on 12 synthetic invoice and ticket batches, we scripted shared scan prefixes and cleared history after two or four pages. Grouping reduced mean exact rereads of cleared pages over the next 20 tool calls from 10.21 to 4.73 per run (paired difference -5.48, descriptive 95% interval [-6.85,-4.06]). Almost all of the difference came after the first call. By call 160, 43/48 grouped and 30/48 count-augmented runs had finished cleanly. Most additional completions came from invoice batches.
    
[^60]: 当风格压倒正确性：奖励模型中的事后正确性增强

    When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models

    [https://arxiv.org/abs/2612.16238](https://arxiv.org/abs/2612.16238)

    提出两种无需访问奖励模型原始偏好数据或训练流程的事后干预方法（权重空间编辑与分数空间修正），利用可验证的正确性监督增强奖励模型对正确性的判断，防止风格特征压倒正确性。

    

    标量奖励模型（RM）会将正确性和风格等线索压缩为单一分数。当这些线索发生冲突时，风格可能会压倒正确性，导致不正确但表述精良的回答排在正确回答之前。现有的事后修正方法通常需要识别并抑制与偏见相关的信号，这可能破坏有用的偏好信息。我们转而采用可验证的正确性监督来增强正确性，而无需显式针对单个偏见特征。通过使用具有不同风格的受控回答变体，我们提出了两种事后干预方法，它们无需访问奖励模型原始的偏好数据或训练流程。权重空间编辑利用任务算术来重塑主干网络，同时在推理时保留原始的奖励头；分数空间修正则将基础奖励与在冻结隐层表示上训练的风格正则化线性探针相结合。在四个奖励模型上，我们的干预方法……

    arXiv:2612.16238v1 Announce Type: new  Abstract: Scalar reward models (RMs) compress cues, such as correctness and style, into a single score. When these cues conflict, style can override correctness, causing an incorrect but polished response to outrank a correct one. Existing post-hoc corrections often require identifying and suppressing bias-related signals, potentially disrupting useful preference information. We instead use verifiable correctness supervision to strengthen correctness without explicitly targeting individual bias features. Using controlled response variants with varying styles, we propose two post-hoc interventions requiring no access to the RM's original preference data or training pipeline. Weight-space editing uses task arithmetic to reshape the backbone while retaining the original reward head at inference; score-space correction combines the base reward with a style-regularized linear probe trained on frozen hidden representations. Across four RMs, our interven
    
[^61]: 基于置信度轨迹的小语言模型早期幻觉检测

    Early Hallucination Detection in Small Language Models via Confidence Trajectories

    [https://arxiv.org/abs/2612.16213](https://arxiv.org/abs/2612.16213)

    提出TrajECT方法，通过token级置信度轨迹（熵、最大概率、熵变化）的紧凑特征和小型循环模型，在小语言模型中实现早期、低延迟的幻觉检测，甚至能在响应未生成完毕时就完成检测。

    

    参数量小于70亿的小语言模型在低延迟和成本敏感的应用中非常有吸引力。然而，它们容易产生幻觉的倾向是其缺点。这使得针对小语言模型的幻觉检测变得十分重要，并且由于这些模型通常在低延迟环境下运行，检测器也必须在相同的约束条件下工作。我们研究了模型的token级置信度轨迹是否能够提供一个紧凑的信号来检测事实性幻觉，甚至可以在响应尚未完成时进行检测。我们还提出了TrajECT（Token间置信度演化轨迹）方法，该方法使用紧凑的特征集，能够高效地对部分响应进行评分，并且与更复杂的幻觉检测方法相比仍保持竞争力。TrajECT将每个响应表示为熵、最大概率和熵变化的逐token演化过程，然后使用一个小型循环模型对该序列进行评分以预测幻觉

    arXiv:2612.16213v1 Announce Type: cross  Abstract: Small Language Models (SLMs) under 7 billion parameters are attractive for low-latency and cost-sensitive applications. However, their tendency towards hallucinations presents itself as a downside. This makes hallucination detection for SLMs important, and because these models usually operate in low-latency settings, detectors must operate under the same constraints. We study whether the model's token-level confidence trajectory can provide a compact signal for detecting factual hallucinations, including before a response is complete. We also present Trajectory of Evolution of Confidence across Tokens (TrajECT), a method that uses a compact feature set, can score partial responses efficiently, and remains competitive with richer hallucination detection methods. TrajECT represents each response as the token-wise evolution of entropy, maximum probability, and entropy change, then scores the sequence with a small recurrent model to predic
    
[^62]: 语言去噪目标延长有限数据的价值

    Language Denoising Objectives Extend the Value of Limited Data

    [https://arxiv.org/abs/2612.16107](https://arxiv.org/abs/2612.16107)

    提出用去噪目标（如span masking）补充因果语言建模，在数据重复训练时可将过拟合减少近一半，使模型能在有限数据上训练更多轮次、获得更低损失，并提升下游数学推理能力。

    

    当高质量训练数据相对于算力而言充裕时，因果语言建模（CLM）成为主导的预训练目标。如今算力的增长已超过独特数据的供给，现代训练方案通常会重复使用数据，而在数据重复的情况下，CLM容易过拟合。在这项工作中，我们提出用去噪目标（如片段遮罩）来补充CLM，这些目标在每次数据遍历时重新采样损坏，从而抵抗过拟合。通过跨越模型规模、独特数据预算和重复次数的缩放研究，我们表明用去噪目标补充CLM可以在单轮训练中以可忽略不计的代价将过拟合减少近一半。因此，模型可以在相同数据上训练更多轮次，并达到比单独使用CLM更低的损失。当在预训练或中期训练中重复使用小型领域语料库时，这些收益可以延续到下游的数学推理任务中。用去噪目标补充CLM是一种即插即用的改动。

    arXiv:2612.16107v1 Announce Type: new  Abstract: Causal language modeling (CLM) became the dominant pretraining objective when high-quality training data was abundant relative to compute. Now that compute outpaces the supply of unique data, modern training recipes routinely repeat data, and under repetition CLM is prone to overfitting. In this work, we propose to supplement CLM with denoising objectives, such as span masking, which resample corruptions on every pass to resist overfitting. Through a scaling study across model sizes, unique data budgets, and repetition counts, we show that supplementing CLM with denoising objectives reduces overfitting by nearly half at a negligible cost in single-epoch training. Models can therefore train for more epochs on the same data and reach lower loss than with CLM alone. These gains carry over to downstream math reasoning when a small domain corpus is repeated during pretraining or midtraining. Supplementing CLM with denoising is a drop-in chang
    
[^63]: 教掩码扩散语言模型学会“保持沉默”

    Teaching Masked Diffusion Language Models to Say Nothing

    [https://arxiv.org/abs/2612.16095](https://arxiv.org/abs/2612.16095)

    提出 Token 弃权训练（TAT），通过引入专用空 token（<|null|>）教会掩码扩散语言模型放弃填充不必要的掩码位置，从而在单步扩散中完成模板填充，实现 100% 模式合规且吞吐量达同等规模自回归模型的 3.8 倍。

    

    掩码扩散语言模型（MDLM）必须填充每一个给定的掩码位置，即使目标文本并不需要填满所有位置。由于缺乏放弃填充不必要位置的能力，MDLM 在结构化模板填充任务上几乎完全失败。近期工作通过特殊 token 来调整序列长度以实现变长生成，但动态调整长度需要顺序编辑，并且在需要同时填充大量稀疏槽位时表现不佳。为解决这一问题，我们保持模板固定不变，并提出了 Token 弃权训练，教 MDLM 使用专用的空 token（<|null|>）来填充未使用的掩码位置。TAT 在单次扩散步骤中即可填充整个模板，同时实现 100% 的模式合规性，并以 3.8 倍的吞吐量接近同等规模的自回归模型。域外和跨任务迁移实验表明，TAT 能够将弃权能力进行泛化。

    arXiv:2612.16095v1 Announce Type: new  Abstract: Masked diffusion language models (MDLMs) must fill every supplied mask position, even when the target text does not require every position to be filled. Without the ability to abstain from filling unnecessary positions, MDLMs fail almost completely at structured template infilling. Recent work addresses variable-length generation via special  and  tokens to resize the sequence, but dynamic resizing requires sequential edits and struggles when many sparse slots must be filled simultaneously. To address this, we keep the template fixed and introduce Token Abstention Training (TAT), which teaches MDLMs to fill unused mask positions with a dedicated null token (<|null|>). TAT achieves 100% schema compliance while filling entire templates in a single diffusion step, approaching a size-equivalent autoregressive model at 3.8x the throughput. Out-of-domain and cross-task transfer experiments demonstrate that TAT generalizes abstention capabiliti
    
[^64]: ExperienceReaderBench：诊断语言模型能否应用所提供的经验

    ExperienceReaderBench: Diagnosing Whether Language Models Can Apply Supplied Experience

    [https://arxiv.org/abs/2612.16090](https://arxiv.org/abs/2612.16090)

    提出ExperienceReaderBench（ERB）基准，通过384对仅在一个细节上不同、所需行动相反的情境对来隔离测试“经验应用”能力，并揭示关键发现：模型遵循显式规则的能力并不等于从案例经验中推断并应用规则的能力——GPT-5.2面对显式规则可达78.9%准确率，面对案例形式经验却骤降至34.6%。

    

    语言智能体被期望通过复用记录下来的经验来适应当地流程，而不是被重新训练。当这样的智能体出错时，端到端的得分无法判断它究竟是缺乏正确的经验，还是未能使用该经验。我们研究第二种情况：在给定相关经验时，模型是否会采取该经验所隐含的行动？经验通常记录的是案例而非规则，因此模型必须推断出规则并判断其是否适用。ExperienceReaderBench（ERB）包含来自128个虚构团队的384对情境，每对情境仅在一个细节上不同（例如请求由谁发出），并且在某条本地规则下需要采取不同的行动；在没有记忆的情况下，没有任何一次运行能解决超过4.2%的情境对。我们向十四个模型提供相同规则的案例形式、显式规则、原则或摘要，发现遵循规则并不意味着能推断出规则：GPT-5.2在给定显式规则时能解决78.9%的情境对，但在给定案例时仅能解决34.6%（在最高推理努力设置下为32.3%），而更强……

    arXiv:2612.16090v1 Announce Type: new  Abstract: Language agents are expected to adapt to local procedures by reusing recorded experience instead of being retrained. When such an agent errs, end-to-end scores cannot tell whether it lacked the right experience or failed to use it. We study the second case: given relevant experience, does a model take the action it implies? Experience often records cases rather than rules, so the model must infer the rule and judge whether it applies. ExperienceReaderBench (ERB) contains 384 pairs of situations from 128 fictional teams that differ in one detail, such as who sent a request, and need different actions under a local rule; without memory, no run solves more than 4.2% of pairs. Giving the same rules as cases, explicit rules, principles or summaries to fourteen models, we find that following a rule does not imply inferring it: GPT-5.2 solves 78.9% of pairs given the rule but 34.6% given the cases (32.3% at its highest reasoning effort), and mo
    
[^65]: 面向扩散语言模型预训练数据的成员推断研究

    Towards Membership Inference on the Pretraining Data of Diffusion Language Models

    [https://arxiv.org/abs/2612.16080](https://arxiv.org/abs/2612.16080)

    本文提出DL-MIA，首个针对扩散语言模型预训练数据的成员推断系统性框架，通过建模显著词元在序列位置与去噪步骤上的时空偏好演化信号，判定特定数据是否被用于模型预训练。

    

    扩散语言模型（DLM）通过迭代式掩码词元去噪来生成文本，已成为自回归语言模型（ARLM）的一种有前景的替代方案。与自回归语言模型一样，扩散语言模型也可能记住敏感或受版权保护的训练数据，因此迫切需要实用的审计方法。然而，据我们所知，此前尚无工作研究扩散语言模型的预训练成员推断问题。为填补这一空白，我们提出了DL-MIA，这是首个针对扩散语言模型预训练成员推断的系统性框架。我们的关键洞察在于：扩散语言模型的预训练会共同塑造词元在不同序列位置和不同去噪步骤上的偏好，从而产生具有判别力的时空成员信号。DL-MIA首先选出能够捕捉独特且与记忆相关内容的显著词元，然后建模这些词元相对于语法上兼容的替代词元的偏好随时间的演化过程。此外，我们将DL-MIA在……下进行了实例化（原文摘要在此处截断）。

    arXiv:2612.16080v1 Announce Type: cross  Abstract: Diffusion language models (DLMs) generate text through iterative masked-token denoising and have emerged as a promising alternative to autoregressive language models (ARLMs). Like ARLMs, DLMs may memorize sensitive or copyrighted training data, creating an urgent need for practical auditing methods. However, to the best of our knowledge, no prior work has investigated pretraining membership inference for DLMs. To address this gap, we present DL-MIA, the first systematic framework for pretraining membership inference in DLMs. Our key insight is that DLM pretraining jointly shapes token preferences across sequence positions and denoising steps, yielding discriminative spatiotemporal membership signals. DL-MIA first selects salient tokens that capture distinctive, memorization-relevant content and then models the temporal evolution of their preferences relative to syntactically compatible alternatives. Moreover, we instantiate DL-MIA unde
    
[^66]: Video-CER：基于反事实证据奖励的无标注接地视频理解

    Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards

    [https://arxiv.org/abs/2612.16076](https://arxiv.org/abs/2612.16076)

    Video-CER 提出了一种无需时序标注的强化学习框架，通过充分性与必要性两种反事实证据奖励，让视频问答模型在回答问题的同时学会定位支持答案的视频片段，从而实现无标注的接地视频理解。

    

    视频问答模型往往能给出正确答案，却不揭示答案在视频中的哪个部分得到支持，导致预测结果难以验证。时序定位试图解决这一问题，但其训练通常依赖昂贵、含噪且难以规模化的时序标注。我们提出 Video-CER（基于反事实证据奖励的视频理解），这是一个仅凭问答标签即可学习定位能力的强化学习框架。在组相对策略优化（GRPO）训练过程中，策略在给出答案的同时引用时间片段，并由一个冻结的证据评分器通过两种反事实奖励对其进行评估：充分性奖励倾向于那些能够独立支持答案的片段，必要性奖励则倾向于那些被移除后会削弱答案支持的片段。在有接地视频问答、时序定位和通用视频问答等基准测试中，Video-CER 在无需任何时序标注的情况下提升了定位性能。

    arXiv:2612.16076v1 Announce Type: cross  Abstract: Video question answering models often answer correctly without revealing where in the video the answer is supported, making predictions hard to verify. Temporal grounding tries to address this, but training it typically relies on temporal annotations that are expensive, noisy, and hard to scale. We propose Video-CER (Video understanding with Counterfactual Evidence Rewards), a reinforcement learning framework that learns grounding from question-answer labels alone. During Group Relative Policy Optimization (GRPO) training, the policy cites temporal segments alongside its answer, and a frozen evidence scorer evaluates them with two counterfactual rewards. The sufficiency reward favors segments that alone support the answer, and the necessity reward favors segments whose removal weakens support for the answer. Across grounded VideoQA, temporal grounding, and general VideoQA benchmarks, Video-CER improves localization without any temporal
    
[^67]: 用于本地检索增强生成的四层神经符号超本体架构：集成句法n-gram、软余弦相似度、意义-文本词汇函数与算术同余索引

    A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing

    [https://arxiv.org/abs/2612.16054](https://arxiv.org/abs/2612.16054)

    该论文提出了一种由形式化正交不变量约束的四层神经符号超本体架构，通过集成句法n-gram、软余弦相似度、意义-文本词汇函数等四层符号表示方法，解决了本地检索增强生成中词汇分块与知识图谱之间的结构性权衡问题。

    

    采用本地语言模型的检索增强生成（RAG）面临一个结构性权衡：扁平的词汇分块在单文档查询中能够保留表面措辞，但会丢失n元临床共现信息和跨研究综合能力；而成对的知识图谱则会碎片化多参数机制，并混淆相反的极性。我们提出了一种四层神经符号超本体架构（auto-hyperontology v0.5.0），该架构由形式化的正交不变量（Orthogonality Invariant）所约束，对四个符号表示层级（而非神经网络层）进行划分：（i）第一层，基于依存关系的句法n-gram（sn-grams），通过分叉式括号-逗号元语言进行序列化，并采用半正定（PSD）软余弦度量进行评分；（ii）第二层，通过65个简单标准意义-文本理论（MTT）词汇函数（LFs）进行规范化，支持双语支持动词提升、极性标记和符号域绕过；（iii）第三层，属性……（摘要原文在此处被截断，后续内容不完整）

    arXiv:2612.16054v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) with local language models faces a structural trade-off: flat lexical chunking preserves surface wording on single-document lookup but loses n-ary clinical co-occurrence and cross-study synthesis, whereas pairwise knowledge graphs fragment multi-argument mechanisms and conflate opposite polarities. We present a Four-Layer Neurosymbolic Hyperontology Architecture (auto-hyperontology v0.5.0) governed by a formal Orthogonality Invariant partitioning four symbolic representational tiers (not neural network layers): (i) Layer 1, dependency-based syntactic n-grams (sn-grams) serialized via bifurcated bracket-and-comma metalanguage and scored with a Positive Semi-Definite (PSD) Soft Cosine Measure; (ii) Layer 2, canonicalization via 65 Simple Standard Meaning-Text Theory (MTT) Lexical Functions (LFs) with bilingual support-verb promotion, polarity tagging, and symbolic-domain bypass; (iii) Layer 3, attribu
    
[^68]: GUIDE：基于错误引导的掩码方法用于自回归草稿的扩散精炼

    GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts

    [https://arxiv.org/abs/2612.16051](https://arxiv.org/abs/2612.16051)

    GUIDE利用语言模型评判器定位首个错误行，只编辑存在错误的草稿并从错误处开始重写，从而在GSM8K测试上达到62.3%的准确率，显著超过SpecRef基线的55.0%。

    

    语言模型在数学解题过程中早期出现的错误可能会一直传递到最终答案。投机精炼是我们最先进的基线方法，它隐藏草稿的部分内容，让扩散模型进行填充并修复解答。该方法会编辑每一个草稿并隐藏每个草稿的大部分内容，这虽然给编辑器留出了修复空间，但也使原本正确的答案面临风险。由此引出了两个问题：编辑器应该重写哪些词元？以及它究竟应该编辑哪些草稿？在开发集草稿上的实验表明，给编辑器空间去修改依赖于首个错误的步骤能带来更多修复。我们提出了GUIDE，它保持原有的起草器和编辑器不变，并使用语言模型评判器来回答上述两个问题。当评判器未发现可用的错误行时，GUIDE保持草稿不变；否则，它从该错误行开始重写直至结尾。在全部1,319个GSM8K测试问题上，GUIDE达到了62.3%的准确率，而SpecRef为55.0%，entr为51.6%。

    arXiv:2612.16051v1 Announce Type: cross  Abstract: A mistake early in a language model's worked math solution can carry through to the final answer. Speculative Refinement (SpecRef), our state-of-the-art baseline, hides parts of the draft so a diffusion model can fill them in and repair the solution. It edits every draft and hides most of each one, which gives the editor room to make repairs and puts correct answers at risk. This raises two questions: which tokens should the editor rewrite, and which drafts should it edit at all? On development drafts, giving the editor room to revise steps that depended on the first error led to more repairs. We introduce GUIDE, which keeps the same drafter and editor and uses a language model judge to answer both questions. GUIDE leaves a draft unchanged when the judge finds no usable wrong line, and otherwise rewrites from that line to the end. On all 1,319 GSM8K test problems, GUIDE reached 62.3% accuracy versus 55.0% for SpecRef and 51.6% for entr
    
[^69]: STextGrad：通过文本梯度幅值与批量梯度累积实现面向开放式生成的稳定TextGrad

    STextGrad: Stable TextGrad for Open-Ended Generation via Textual Gradient Magnitudes and Batch Gradient Accumulation

    [https://arxiv.org/abs/2612.16044](https://arxiv.org/abs/2612.16044)

    STextGrad通过利用文本梯度幅值和批量梯度累积机制来优先处理最重要的文本反馈，解决了TextGrad在小批量开放式文本生成中的优化不稳定问题，在医学文本简化和临床文本摘要任务上超越了原始TextGrad及其他提示优化基线方法。

    

    TextGrad将提示优化视为随机梯度下降的文本类比形式，并在问答和代码生成等任务的小批量优化中报告了出色的结果。然而，当TextGrad以小批量方式应用于开放式文本生成时，我们观察到不稳定的优化动态，这在提示长度上表现得尤为明显。增大批量大小可能缓解这种不稳定性，但可能无法在众多样本间有效累积梯度反馈以获得最优奖励。为解决这些问题，我们提出了稳定版TextGrad（STextGrad），它利用梯度幅值和批量梯度累积来在优化过程中优先考虑最重要的文本反馈。在批量大小为100的医学文本简化（Med-EASi）和临床文本摘要（MIMIC-CXR和MIMIC-III）任务上，STextGrad在多项指标上优于原始TextGrad和具有竞争力的提示优化基线方法。

    arXiv:2612.16044v1 Announce Type: cross  Abstract: TextGrad casts prompt optimization as a textual analogue of stochastic gradient descent, and reports strong results under mini-batch optimization on tasks such as question answering and code generation. However, when TextGrad is applied to open-ended text generation with small batch sizes, we observe unstable optimization dynamics, particularly witnessed by the prompt length. A larger batch size may mitigate this instability, but may fail to accumulate the gradient feedback across the many examples for optimal reward. To address these issues, we propose Stable TextGrad (STextGrad), which leverages gradient magnitudes and batch gradient accumulation to prioritize the most significant textual feedback during optimization. On medical text simplification (Med-EASi) and clinical text summarization (MIMIC-CXR and MIMIC-III) with batch size 100, STextGrad outperforms vanilla TextGrad and competitive prompt optimization baselines on various me
    
[^70]: DR-Detect：基于分布鲁棒优化的机器生成文本检测

    DR-Detect: Distributionally Robust Optimization for Machine-Generated Text Detection

    [https://arxiv.org/abs/2612.16010](https://arxiv.org/abs/2612.16010)

    提出 DR-Detect，通过约束分布鲁棒优化在 KL 不确定集合内建模最坏情况风险，并结合原始-对偶优化策略，显著提升机器生成文本检测器在分布偏移下的泛化能力与鲁棒性，同时构建了覆盖多语言多领域的评测基准 M3GT-Bench。

    

    大语言模型日益被广泛用于创建社交媒体内容，这凸显了对能够在不同分布下保持有效性的机器生成文本检测器的需求。然而，现有的基于训练的检测器往往难以在其训练分布之外进行泛化，在分布偏移情况下会出现显著的性能下降。为解决这一局限，我们提出了 DR-Detect，一种基于约束分布鲁棒优化的检测方法。CDRO 在分离的 KL 不确定集合内分别对人类撰写文本和机器生成文本的最坏情况风险进行建模，以构建约束鲁棒风险最小化目标。我们通过将 KL 约束的内层最大化与原始-对偶更新相结合来优化该目标，从而提升分布偏移下的泛化能力和鲁棒性。为评估在此类偏移下的泛化能力，我们构建了 M3GT-Bench 基准，涵盖四种语言、六个领域以及八种……

    arXiv:2612.16010v1 Announce Type: new  Abstract: The growing use of large language models to create social media content highlights the need for machine-generated text detectors that remain effective across varying distributions. However, existing training-based detectors often struggle to generalize beyond their training distribution, with substantial performance drops under distribution shift. To address this limitation, we propose DR-Detect, a detection method based on Constrained Distributionally Robust Optimization (CDRO). CDRO models the worst-case risks for human-written and machine-generated text within separate KL uncertainty sets to formulate a constrained robust risk minimization objective. We optimize this objective by combining KL-constrained inner maximization with primal--dual updates to improve generalization and robustness under distribution shift. To evaluate generalization under such shifts, we construct M3GT-Bench, which spans four languages, six domains, and eight 
    
[^71]: CoMeL：基于核心实体驱动的大语言模型医学知识抽取

    CoMeL: Core Entity-Driven Medical Knowledge Extraction with Large Language Models

    [https://arxiv.org/abs/2612.16005](https://arxiv.org/abs/2612.16005)

    该论文提出了无需训练的CoMeL框架，通过将大语言模型的语义理解与核心实体驱动的子图扩展及渐进式验证机制相结合，实现了医学知识图谱的高质量自动构建，克服了现有方法依赖人工标注和复杂关系识别能力不足的局限。

    

    从文本语料库构建医学知识图谱（KG）对临床应用具有重要意义。然而，现有方法存在两个主要局限：（1）严重依赖人工标注；（2）在缺乏专门训练的情况下，识别复杂医学关系的能力不足。本文提出了CoMeL，这是一个无需训练的框架，它将大语言模型（LLM）的语义理解能力与核心实体驱动的子图扩展相结合，用于医学知识的抽取与验证。具体而言，CoMeL通过多路径关系检索进行基于实体的迭代节点扩展，采用包含歧义关系消解、语义一致性检查和实体类型验证的渐进式评估框架以提升事实准确性，并协同利用大语言模型与聚类技术进行知识融合。在三个公开医学数据集和一个精心整理的儿科数据集上的实验……（原文摘要截断）

    arXiv:2612.16005v1 Announce Type: new  Abstract: Constructing medical knowledge graphs (KGs) from textual corpora is important for clinical applications. However, existing methods present two major limitations: (1) heavy reliance on manual annotation and (2) insufficient capabilities in identifying complex medical relationships without specific training. In this paper, we propose CoMeL, a training-free framework that integrates the semantic understanding of large language models (LLMs) with core entity-driven subgraph expansion for medical knowledge extraction and validation. Specifically, CoMeL performs entity-based iterative node expansion through multi-path relation retrieval, adopts a progressive evaluation framework with ambiguous relation disambiguation, semantic consistency checking, and entity type validation to enhance factual accuracy, and collaboratively utilizes LLMs with clustering for knowledge fusion. Experiments on three public medical datasets and a curated pediatric c
    
[^72]: 关于小型语言模型在短信钓鱼检测中对对抗性文本扰动鲁棒性的研究

    On the Robustness of Small Language Models for Smishing Detection Against Adversarial Text Perturbations

    [https://arxiv.org/abs/2612.15995](https://arxiv.org/abs/2612.15995)

    该论文提出一个黑盒扰动评估框架，系统评估了六个指令微调小型语言模型在短信钓鱼检测中对字符、词、句子及多层级对抗扰动的鲁棒性，发现句子级改写导致最高逃逸率，而字符级扰动主要造成合法短信被误判为钓鱼短信。

    

    小型语言模型在设备端短信钓鱼检测方面前景广阔，但它们对现实文本扰动的鲁棒性仍未得到充分研究。我们在一个包含2,107条短信的近乎平衡的语料库上评估了六个开源权重、指令微调的小型语言模型（3-10B参数），考察了预测鲁棒性、提示配置敏感性和解释可靠性。我们的黑盒框架应用了字符级、词级、句子级和多层次扰动，仅保留满足语义相似度阈值的变体。我们在四种不同的提示配置下评估每个模型，这些配置在角色设定和输出模式上有所不同。我们的结果揭示了针对特定攻击的失败模式：在保留的变体中，句子级改写产生了最高的观测逃逸率，而字符级扰动主要导致合法消息被误分类为钓鱼短信，这是一种攻击成功率指标未能捕捉到的失败模式。

    arXiv:2612.15995v1 Announce Type: cross  Abstract: Small language models (SLMs) are promising for on-device smishing (SMS phishing) detection, yet their robustness to realistic text perturbations remains understudied. We evaluate six open-weight, instruction-tuned SLMs (3-10B parameters) on a near-balanced corpus of 2,107 SMS messages, examining prediction robustness, prompt-configuration sensitivity, and explanation reliability. Our black-box framework applies character-, word-, sentence-, and multi-level perturbations, retaining only variants that satisfy a semantic-similarity threshold. We evaluate each model under four prompt configurations varying role framing and output mode. Our results reveal attack-specific failure modes. Among retained variants, sentence-level paraphrasing yields the highest observed evasion rate, whereas character-level perturbations primarily cause legitimate messages to be misclassified as smishing, which is a failure mode not captured by attack success ra
    
[^73]: BAE：超越语义充分性的机器翻译评估

    BAE: Machine Translation Evaluation Beyond Semantic Adequacy

    [https://arxiv.org/abs/2612.15964](https://arxiv.org/abs/2612.15964)

    该论文提出BAE，一种无参考且可解释的机器翻译评估方法，通过设计人类对齐的分层评分标准和偏好分级基准，将翻译质量评估从语义充分性扩展到超越语义的更细粒度质量维度。

    

    机器翻译评估指标和基于大语言模型的评估器在翻译评估方面已取得显著进展。然而，现有方法（如COMET）主要关注翻译正确性，且可解释性有限。评估超越语义充分性的整体翻译质量仍然具有挑战性。我们提出了BeyondAdeEval（BAE），一种无参考、可解释的翻译质量评估方法，评估范围从语义充分性扩展到超越语义充分性的更细粒度质量。我们设计了BAE-Rubric，这是一个有原则的、与人类对齐的分层评分标准，它将翻译质量形式化，指导数据构建，并使模型能够学习结构化的、基于评分标准的推理依据。基于该评分标准，我们引入了BAE-Bench，这是一个通过对高质量译文进行受控修改而构建的偏好分级翻译基准，包含6,960个训练样本和一个支持逐点评估的人工标注测试集……

    arXiv:2612.15964v1 Announce Type: new  Abstract: Machine translation metrics and LLM-based evaluators have made substantial progress in translation evaluation. However, existing methods such as COMET primarily focus on translation correctness and offer limited interpretability. Evaluating overall translation quality beyond semantic adequacy remains challenging. We present BeyondAdeEval (BAE), a reference-free and interpretable method for evaluating translation quality from semantic adequacy to finer-grained quality beyond semantic adequacy. We design BAE-Rubric, a principled, human-aligned hierarchical rubric that formalizes translation quality, guides data construction, and enables our model to learn structured, rubric-grounded rationales. Building on this rubric, we introduce (i) BAE-Bench, a preference-graded translation benchmark constructed through controlled modification of high-quality translations, with 6,960 training samples and a human-annotated test set supporting pointwise 
    
[^74]: 向前看，只说一次：从特权求解器计划中蒸馏潜在推理以解决长时程视觉谜题

    Look Ahead, Speak Once: Latent Reasoning Distilled from Privileged Solver Plans for Long-Horizon Visual Puzzles

    [https://arxiv.org/abs/2612.15943](https://arxiv.org/abs/2612.15943)

    PLAR通过将游戏引擎和精确求解器这类特权推理器的最优计划蒸馏为视觉智能体的潜在推理，并结合多步前瞻解码与潜在瓶颈注意力掩码，使智能体以极低的token成本实现“先推理、后行动”，从而高效解决长时程视觉谜题。

    

    视觉-语言智能体在行动前先进行推理时，能更好地解决长时程视觉谜题，但显式推理每走一步就要消耗数千个token，而通过微调让智能体写出推理过程的方式泛化能力较差。潜在推理的成本要低得多，然而潜在步骤应当包含什么内容尚不明确，且智能体常常会忽略它们。但在谜题和游戏中，正确的推理在训练期间是可以获得的：游戏引擎知道真实状态，精确求解器知道最优计划。我们提出了PLAR，它将这种特权推理器蒸馏到视觉智能体的潜在推理中。每组潜在表示被训练用于解码再执行一个计划步骤之后的棋盘状态，从而形成多步前瞻。一个潜在瓶颈——即一种注意力掩码，使动作只能关注潜在表示——迫使智能体必须通过潜在表示来进行行动。对于仅在第一屏显示完整棋盘的谜题，例如地图仅在开局时可见的迷宫，（摘要在此处截断）

    arXiv:2612.15943v1 Announce Type: new  Abstract: Vision-language agents solve long-horizon visual puzzles better when they reason before acting, but explicit reasoning incurs thousands of tokens per move, and fine-tuning agents to write out their reasoning generalizes poorly. Latent reasoning is far cheaper, yet it is unclear what latent steps should contain, and agents often ignore them. In puzzles and games, however, the correct reasoning is available during training: the game engine knows the true state, and an exact solver knows the optimal plan. We introduce PLAR, which distills this privileged reasoner into the latent reasoning of a visual agent. Each group of latents is trained to decode the board after one more planned move, forming a multi-step lookahead. A latent bottleneck, an attention mask that lets the action attend only to the latents, forces the agent to act through it. For puzzles that show the full board only on the first screen, such as a maze whose map is visible at
    
[^75]: 如何训练一个基于前沿大语言模型的语音识别模型

    How to Train a Frontier LLM-based ASR Model

    [https://arxiv.org/abs/2612.15931](https://arxiv.org/abs/2612.15931)

    该论文端到端构建并训练了一个基于大语言模型的前沿ASR系统（声学编码器CTC预训练、适配器与解码器SFT、GRPO强化学习后训练），并通过系统性消融实验公开了各阶段中哪些架构与训练决策真正驱动了最先进的词错误率表现。

    

    公共自动语音识别（ASR）排行榜目前被将声学编码器连接到预训练大语言模型（LLM）的系统所主导。这些模型的训练阶段与大语言模型类似：预训练、监督微调（SFT）和强化学习（RL）。然而，最先进（SoTA）ASR模型的进展几乎完全通过技术报告来记录，这些报告省略了许多训练和消融实验的细节，使得哪些决策真正驱动前沿性能仍不清楚。为了填补文献中的这一空白，我们端到端地构建了这样一个系统：声学编码器的CTC预训练、适配器与语言模型解码器的SFT，以及使用GRPO对解码器进行强化学习后训练。在每个阶段，我们对该设计空间进行消融实验和扫描，报告哪些架构和训练选择会改善或恶化词错误率。所得到的模型在英语ASR任务上，于1-bi（摘要在此处截断，推测为十亿参数量级）的竞争系统中达到了SoTA性能。

    arXiv:2612.15931v1 Announce Type: new  Abstract: Public Automatic Speech Recognition (ASR) leaderboards are dominated by systems that attach an acoustic encoder to a pre-trained large language model (LLM). These models' training stages mirror those of LLMs: pre-training, supervised fine-tuning (SFT), and reinforcement learning (RL). Yet progress in state-of-the-art (SoTA) ASR models is almost exclusively documented through technical reports that omit many training and ablation details, leaving it unclear which decisions drive frontier performance. To address this gap in the literature, we build one such system end to end: CTC pre-training of the acoustic encoder, SFT of an adapter and language model decoder, and RL post-training of the decoder with GRPO. At each stage, we ablate and sweep the design space, reporting which architecture and training choices improve or degrade word error rate. The resulting model achieves SoTA performance on English ASR among competing systems in the 1-bi
    
[^76]: LoopBit：循环学会精炼的低比特循环大语言模型

    LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine

    [https://arxiv.org/abs/2612.15928](https://arxiv.org/abs/2612.15928)

    LoopBit通过共享三值核心加每次迭代独立的16位低秩修正，将稠密模型蒸馏转换为低比特循环模型，使循环学会精炼而非重复，并可用强化学习单独优化循环以恢复长链推理能力，且不增加模型体积。

    

    在每权重低于2比特的极端量化下，蒸馏得到的语言模型仍能保留大部分知识，但会丢失长链推理能力：一个1.30 GB的三值Qwen3.5-4B模型保留了bf16核心分数的86%，但仅保留其AIME分数的29%。循环堆叠层可以在不增加比特数的情况下增加计算量，然而强大的循环模型通常需要从头进行循环预训练。我们提出LoopBit，该方法无需循环预训练，仅通过蒸馏就能将稠密检查点转换为低比特循环模型。每一次循环都复用同一个共享的三值核心，而每次精炼迭代都会添加各自的16位低秩修正，该修正由上一次迭代留下的量化误差初始化，因此循环学会的是精炼而非重复。由于所有迭代特定参数均为16位，强化学习可以单独训练循环部分，同时保持三值核心、单次推理模型和文件大小不变；我们在使用LoopCD解码的 rollout 上对其进行训练，LoopCD可以外推一次循环所带来的变化……

    arXiv:2612.15928v1 Announce Type: cross  Abstract: Below two bits per weight, distilled language models keep most of their knowledge but lose long-chain reasoning: a $1.30$ GB ternary Qwen3.5-4B retains $86\%$ of the bf16 core score but only $29\%$ of its AIME score. Looping layers adds computation without adding bits, yet strong looped models are pretrained as loops from scratch. We present LoopBit, which converts a dense checkpoint into a low-bit looped model by distillation, with no looped pretraining. Every pass reuses one shared ternary core, and each refinement pass adds its own 16-bit low-rank correction, initialized from the quantization error the previous pass leaves, so the loop learns to refine rather than repeat. Because all pass-specific parameters are 16-bit, reinforcement learning can then train the loop alone, leaving the ternary core, the one-pass model and the file size unchanged; we train it on rollouts decoded with LoopCD, which extrapolates the change a loop makes 
    
[^77]: 超越辩论崩溃：认知不确定性下多智能体辩论的证据聚合

    Beyond Debate Collapse: Evidential Aggregation in Multi-Agent Debate under Epistemic Uncertainty

    [https://arxiv.org/abs/2612.15896](https://arxiv.org/abs/2612.15896)

    该论文提出EviMAD——首个基于Dempster-Shafer理论的免训练证据聚合框架，通过将智能体信念建模为证据质量函数来显式表征认知不确定性，从而解决多智能体辩论中因多数错误导致的“辩论崩溃”问题。

    

    多智能体辩论（MAD）已成为增强大语言模型推理能力的强大范式。然而，现有方法主要依赖启发式聚合，隐含地假设多数一致即代表正确。这一假设在多数错误的场景中并不成立：当大多数智能体最初支持错误答案时，少数派的推理会被压制，导致过早收敛到错误的共识。我们将这种失败模式称为“辩论崩溃”，并将这一脆弱性归因于标量置信度分数——它无法分别表示智能体的认知不确定性以及智能体之间的分歧。为解决这一问题，我们提出EviMAD，这是首个将多智能体辩论重新表述为证据聚合的免训练框架。基于Dempster-Shafer理论，EviMAD将智能体的信念建模为证据质量函数，以捕获认知不确定性并表……

    arXiv:2612.15896v1 Announce Type: new  Abstract: Multi-agent debate (MAD) has emerged as a powerful paradigm for enhancing the reasoning capabilities of large language models. However, existing methods mainly rely on heuristic aggregation, implicitly assuming that majority agreement indicates correctness. This assumption fails to hold in majority-incorrect scenarios, where most agents initially support an incorrect answer, suppressing minority reasoning and driving premature convergence to incorrect consensus. We refer to this failure mode as debate collapse and trace this vulnerability to scalar confidence scores, which cannot separately represent an agent's epistemic uncertainty and disagreements among agents. To address this issue, we propose EviMAD, the first training-free framework that reformulates multi-agent debate as evidential aggregation. Grounded in Dempster-Shafer Theory, EviMAD models agent beliefs as evidential mass functions to capture epistemic uncertainty and represen
    
[^78]: 问题瓶颈评分：将专家判断分解为问题用于决策模型

    Question-Bottleneck Scoring: Decomposing Expert Judgment into Questions for Decision Models

    [https://arxiv.org/abs/2612.15884](https://arxiv.org/abs/2612.15884)

    本文提出问题瓶颈评分（QBS），将专家难以特征化的整体判断分解为通俗的“是/否”问题，由返回答案概率的语言模型作答，再用逻辑回归加权答案的对数几率构建决策模型，并在金融公司的欺诈账户风险预测任务上验证了其有效性。

    

    专家们通常通过判断记录中的各项细节是否相互合理一致来预测结果，例如判断一个姓名、电子邮件地址和邮政地址是否合理地属于同一个人。这类判断很难作为特征编码给传统模型。我们提出了问题瓶颈评分，该方法将专家判断分解为通俗语言的“是/否”问题。一个决策模型——即一个返回固定答案集合的概率而非文本的语言模型——回答每个问题，然后在有标签记录上拟合的逻辑回归对答案的对数几率进行加权。我们在一家上市金融服务公司的两个任务上评估了QBS。第一个任务涵盖因涉嫌欺诈而被冻结后又解封的新账户；我们预测其中哪些账户后来被公司标记为不良。我们基于约2,000个账户选择了六个问题，并拟合了一个同时使用标记该账户的规则的评分。在大约16,0（摘要在此处截断）

    arXiv:2612.15884v1 Announce Type: cross  Abstract: Experts often predict an outcome from a record by judging whether its details make sense together, such as whether a name, email address and postal address plausibly belong to one person. Such judgments are hard to encode as features for a conventional model. We describe Question-Bottleneck Scoring (QBS), which decomposes expert judgment into plain-language yes/no questions. A decision model, a language model that returns probabilities for a fixed set of answers instead of text, answers each question, and a logistic regression fitted on labeled records weights the log-odds of the answers.   We evaluate QBS on two tasks at one publicly listed financial services company. The first covers new accounts that were held on suspicion of fraud and then released; we predict which ones the company later labeled bad. We selected six questions on about 2,000 accounts and fitted a score that also uses the rule that flagged the account. On about 16,0
    
[^79]: Healing 实现深度跨层 KV 缓存压缩

    Healing Unlocks Deep Cross-Layer KV Cache Compression

    [https://arxiv.org/abs/2612.15818](https://arxiv.org/abs/2612.15818)

    该论文提出通过"healing"蒸馏离线训练的轻量级线性编码器-解码器，将每16个连续层的KV缓存压缩为每个token仅一个潜向量，突破了现有跨层共享方法最高20倍的压缩率限制。

    

    键值缓存使自回归语言模型在生成 token 时无需重新计算上下文，但缓存会随序列长度线性增长，从而使 GPU 显存成为瓶颈。现有的压缩方法依赖于 token 淘汰、量化、系统级分页，或低秩与跨层共享，但其中跨层共享紧凑表示的方法，迄今所报道的压缩率最高仅达 20 倍（在不进行 token 淘汰的情况下）。在此，我们通过为每 16 个连续层组成的块中的每个 token 仅存储一个紧凑的潜向量来突破这一限制。轻量级的线性编码器和解码器将每个块的键和值映射到这一共享潜空间中，并即时重建各个层，因此在推理过程中完整缓存永远不会被真正物化。这些映射通过 healing（即通过蒸馏精确……计算得到的输出 logits 和隐藏状态）进行离线训练，每个模型仅需训练一次。

    arXiv:2612.15818v1 Announce Type: cross  Abstract: Key-value (KV) caching allows an autoregressive language model to generate tokens without recomputing its context, but the cache grows linearly with sequence length, so that GPU memory becomes the bottleneck. Existing compression methods rely on token eviction, quantization, system-level paging, or low-rank and cross-layer sharing, but those that share a compact representation across layers have so far been reported only up to 20x compression (without token eviction). Here we overcome this limit by storing a single compact latent vector per token for each block of 16 consecutive layers. Lightweight linear encoders and decoders map each block's keys and values into this shared latent space and reconstruct individual layers on the fly, so that the full cache is never materialized during inference. These maps are trained offline, once per model, by healing, that is, by distilling the output logits and hidden states obtained with the exact
    
[^80]: 《跑一圈直到大语言模型输出同一个词：在“As One”游戏中，语言模型比人类收敛得更快、更直接》

    Running a Lap Until LLMs Output the Same Word: Language Models Converge Faster and More Directly Than Humans in As One

    [https://arxiv.org/abs/2612.15785](https://arxiv.org/abs/2612.15785)

    通过“As One”词语收敛游戏实验发现，大语言模型无论自我对弈还是相互对弈，都能在2-3轮内（人类约需8轮）收敛到同一个词，且语义轨迹在27项对比中有26项比人类更高效，为柏拉图表征假说提供了行为学证据。

    

    我们探讨语言模型是否与人类生活在同一个语义世界中——这一问题借助“As One”游戏变得可观测，因为两名玩家必须在没有任何直接沟通的情况下收敛到同一个词。我们让三个大语言模型（Sol、DeepSeek 和 GLM-5.3）分别与自身的副本以及彼此进行对弈，测试既包括自由选择的游戏，也包括来自 Cazalets 人类基线的 83 个非相同起始词对；我们以轮数衡量收敛速度，并以 MiniLM、Word2Vec 和 GloVe 中的路径效率衡量收敛的直接性。模型组合几乎在每一局游戏中都能匹配成功，并在两到三轮内达成收敛，而人类大约需要八轮；跨模型对弈比自对弈更慢，但仍快于人类。按起始词对逐一配对比较，在 27 项“模型群体×嵌入空间”的对比中，有 26 项显示模型轨迹比人类轨迹更高效。这些结果支持将柏拉图表征假说作为一种行为学发现，但其因果机制仍留待探索。（原文摘要在此处截断）

    arXiv:2612.15785v1 Announce Type: new  Abstract: We ask whether language models live in the same semantic world as humans, a question As One makes observable, since two players must converge on the same word with no direct communication. We had three large language models, Sol, DeepSeek, and GLM-5.3, play against copies of themselves and against each other, in free-choice games and on the 83 nonidentical starting pairs from the Cazalets human baseline, and we measured convergence in rounds and directness with path efficiency in MiniLM, Word2Vec, and GloVe. Model pairs matched in nearly every game and in two to three rounds where humans took about eight, with cross-play slower than self-play but still faster than humans. Paired by starting pair, model trajectories were more efficient than human trajectories in 26 of 27 population-by-embedding comparisons. The results support the Platonic Representation Hypothesis as a behavioral finding and leave the causal mechanism open for a player t
    
[^81]: 并非尽收一瞥：为免训练的图表与表格问答汇聚证据

    Not All in One View: Bringing Evidence Together for Training-Free Chart and Table Question Answering

    [https://arxiv.org/abs/2612.15776](https://arxiv.org/abs/2612.15776)

    提出免训练方法CR1R，将视觉定位响应分解为连通分量并选择互补裁剪区域，使多模态大模型在图表与表格问答中更精准地汇聚分散证据，表格准确率最高提升4.86个百分点。

    

    多模态大语言模型在受限的视觉 token 预算下难以读取图表中的细粒度证据。免训练的裁剪方法可以改善证据获取，但单一窗口必须在覆盖分散的证据与读取证据所需的细节之间取得平衡。我们提出了组件级秩一精修（Component-wise Rank-1 Refinement, CR1R）方法，该方法将视觉支持的定位响应分离为连通分量，并在不更新模型参数的情况下选择互补的裁剪区域。CR1R 调整每个区域内部的重要性分数，以偏向一致的行列模式，同时保持分数为零的位置不变。在十个图表与表格基准以及四个冻结骨干模型上的实验显示了下游性能的提升：表格宏平均准确率相比熵梯度定位基线最高提升4.86个百分点，并且在全部十个评估的骨干-图组合中均表现出更好的证据对齐。更多结果

    arXiv:2612.15776v1 Announce Type: cross  Abstract: Multimodal large language models struggle to read fine-grained evidence in charts and tables under constrained visual-token budgets. Training-free cropping can improve evidence access, but a single window must balance coverage of separated evidence against the detail needed to read it. We propose Component-wise Rank-1 Refinement (CR1R), which separates visually supported grounding responses into connected components and selects complementary crops without updating model parameters. CR1R adjusts the importance scores within each region to favor consistent row and column patterns, while leaving locations with zero scores unchanged. Experiments across ten chart and table benchmarks and four frozen backbones show downstream gains, with up to a 4.86-percentage-point improvement in table macro accuracy over the entropy-gradient grounding baseline, alongside better evidence alignment in all ten evaluated backbone-map pairings. Further results
    
[^82]: DecisionScore：探索用于摘要评估的决策模型

    DecisionScore: Exploring Decision Models for Summarization Evaluation

    [https://arxiv.org/abs/2612.15773](https://arxiv.org/abs/2612.15773)

    本文提出Decision-as-a-Judge新范式，利用决策模型对摘要的忠实度和覆盖率进行评估，在API成本仅为G-Eval的1/70的情况下超越所有基线，同时提供仅需单次前向传播的统一2B参数本地评估器。

    

    自动摘要评估中两种广泛使用的方法分别是基于预训练语言模型（PLM）的评估器和基于提示的大语言模型（LLM）裁判。前者高效但灵活性有限，后者灵活但成本高昂。近期的决策模型建立在LLM的语言理解和指令遵循能力之上，并针对决策任务进行了专门的后训练，无需自回归生成即可直接返回答案概率。在本工作中，我们提出了Decision-as-a-Judge（决策即裁判），一种新的摘要评估范式。我们的框架DecisionScore探索了在零样本和微调两种设置下使用决策模型进行忠实度和覆盖率评估。DecisionScore-ZS在整体忠实度上超越了所有基线方法，而其估计的API成本仅为G-Eval的1/70。DecisionScore-FT则提供了一个统一的2B参数本地评估器，每个摘要仅需一次前向传播即可完成评估。

    arXiv:2612.15773v1 Announce Type: new  Abstract: Two widely used approaches to automatic summarization evaluation are pre-trained language model (PLM)-based evaluators and prompted large language model (LLM) judges. The former are efficient but often limited in flexibility, while the latter are flexible but costly. Recent decision models build on the language understanding and instruction-following capabilities of LLMs and are specifically post-trained for decision-making. They directly return answer probabilities without autoregressive generation. In this work, we introduce Decision-as-a-Judge, a new paradigm for summarization evaluation. Our framework, DecisionScore, explores decision models for faithfulness and coverage evaluation in zero-shot and fine-tuned settings. DecisionScore-ZS outperforms all baselines in overall faithfulness at an estimated API cost as low as 1/70 of G-Eval's. DecisionScore-FT provides a unified 2B local evaluator that requires only one forward pass per sum
    
[^83]: 命名实体识别数据集中错误检测的聚类分析

    Clustering Analysis for Error Detection in Named Entity Recognition Datasets

    [https://arxiv.org/abs/2612.15763](https://arxiv.org/abs/2612.15763)

    本文提出一种基于两阶段降维（PCA结合UMAP）的句子嵌入聚类方法，可低成本自动检测命名实体识别数据集中的标注错误，在CoNLL#数据集上识别出的前五个异常提及全部确需修正。

    

    本文介绍了一种利用新颖的两阶段稠密句子嵌入降维方法来自动检测命名实体识别数据集中标注错误与修正的方法。我们首先找到嵌入的前n个主成分，然后使用UMAP进行第二阶段的非线性降维，并采用不同的距离度量进行聚类。我们使用轮廓系数分析这些实体类型聚类，以标记需要修正的异常提及。以CoNLL#数据集中的修正作为基准，前五个异常值全部需要修正，前十个中有七个需要修正。该方法还在前50个异常提及中识别出32个属于修正。这种方法提供了一种相对低成本的方式，利用文本嵌入和降维来识别可能的标注错误。相关代码和数据已在 https://github.com/bltlab/clustering-for-ner 发布。

    arXiv:2612.15763v1 Announce Type: cross  Abstract: This paper introduces a method for the automatic detection of annotation errors and corrections in named entity recognition datasets using a novel two-stage dimension reduction of dense sentence embeddings. We first find the top-$n$ principal components of an embedding and then use UMAP for second-stage, non-linear dimension reduction and clustering using different distance metrics. We analyze these entity-type clusters using silhouette scores to flag outlier mentions for correction. Using the corrections in the CoNLL# dataset as a benchmark, all of the top-five outliers needed correction, as did seven of the top-10. This approach also identified 32 of the top-50 outlier mentions that are corrections. This method offers a relatively low-effort way to leverage text embeddings and dimension reduction to identify likely annotation errors. We release related code and data at https://github.com/bltlab/clustering-for-ner.
    
[^84]: 审计LLM裁判中的证据使用：一项证据契约试点研究

    Auditing Evidence Use in LLM Judges: An Evidence-Contract Pilot

    [https://arxiv.org/abs/2612.15729](https://arxiv.org/abs/2612.15729)

    该试点研究通过“证据契约”审计发现，LLM裁判的结果错误主要源于不必要弃权（GPT-4.1 mini在全部64个证据可定案的判断中均弃权），而提供相关证据卡片或移除弃权警告可显著改善其对明确判定规则的遵循。

    

    对话裁判能够识别事实错误，却可能遗漏用户对答案所报告的问题。我们测试了裁判是否遵循关于剧本化对话中四种可观察结果的明确规则，这些对话涉及地球的四季与IPv6地址长度。在一项包含2,304条回复的试点评估措辞中，GPT-4.1 mini在1,152条回复中准确判断了1,126条的事实正确性，并对其中496条做出了结果判定；不必要的弃权占其656个结果错误中的554个。在用户报告保持不变的情况下，将一张不相关的事实卡片换成相关的卡片，在96对样本中解决了30个关于用户报告的弃权，同时引入了三个错误。在48个此前评估过且无卡片的输入上，移除两条弃权警告后，所有结果判定均保持不变。在另一项针对这些输入、使用原始提示词的对比实验中，GPT-4.1 mini在证据足以确定结果的全部64个判断上都选择了弃权；GPT-4.1在64个中弃权了18个，但做出了13个无支持的判断。

    arXiv:2612.15729v1 Announce Type: new  Abstract: A dialogue judge can identify a factual error yet miss what the user reported about the answer. We tested whether judges follow explicit rules for four observable outcomes in scripted dialogues about Earth's seasons and IPv6 address length. On the evaluation wording of a 2,304-response pilot, GPT-4.1 mini judged factual correctness accurately in 1,126 of 1,152 responses and the outcome in 496. Unnecessary abstentions accounted for 554 of its 656 outcome errors. Changing an irrelevant fact card to a relevant one resolved 30 abstentions on user reports and introduced three errors in 96 pairs, with the reports held fixed. On 48 previously evaluated inputs without cards, removing two abstention warnings left every outcome verdict unchanged. In a separate comparison on those inputs under the original prompt, GPT-4.1 mini abstained on all 64 judgments for which the evidence settled the outcome. GPT-4.1 abstained on 18 of 64, but made 13 unsupp
    
[^85]: CoRefact：从散文、表格及各种混合格式中高效提取声明的计算高效方法

    CoRefact: Compute-Efficient Claim Extraction from Prose, Tables, and Everything in Between

    [https://arxiv.org/abs/2612.15725](https://arxiv.org/abs/2612.15725)

    CoRefact是一种计算高效的声明提取方法，通过解析散文与表格间的共指关系，从混合格式的回答中提取可独立成立的原子声明，服务于受监管领域LLM系统的声明级审计。

    

    在受监管领域中，基于大语言模型（LLM）的信息系统必须产生可供审计人员验证的答案，这就需要声明级别的审计，即将每个回答拆分为原子声明并逐项核查。现有的声明提取方法在这方面存在两点不足：一是它们假设输入为纯散文文本，而企业回答往往混合了散文、表格、列表等多种格式；二是它们成本高昂，处理每个回答需要消耗大量token。我们提出了CoRefact，一种计算高效的声明提取方法，能够解析散文与表格之间的共指关系，使每条声明都能独立成立，而不受其来源格式的影响。为了评估超出散文范围的提取效果，我们还引入了CoRefact Bench，一个由混合散文、表格和列表的回答组成的基准测试集。在CoRefact Bench和现有基准上的受控实验中，我们将CoRefact与七种提取方法（FActScore、SAFE、Claimify、AFaCTA、Factcheck-GPT、VeriScore和DnD）进行了比较。

    arXiv:2612.15725v1 Announce Type: cross  Abstract: LLM-based information systems in regulated domains must produce answers that auditors can verify. This calls for claim-level auditing, where each response is split into atomic claims that are checked individually. Existing claim extraction methods fall short here in two ways. They assume plain prose, but enterprise answers mix prose, tables, lists and everything in between. They are also costly, consuming many tokens per response. We present CoRefact, a compute-efficient claim extraction method that resolves coreferences across prose and tables, so that every claim stands on its own regardless of the format it came from. To evaluate extraction beyond prose, we also introduce CoRefact Bench, a benchmark of responses that mix prose, tables and lists. In controlled experiments on CoRefact Bench and existing benchmarks, we compare CoRefact with seven extraction methods (FActScore, SAFE, Claimify, AFaCTA, Factcheck-GPT, VeriScore and DnD) o
    
[^86]: 可能的词汇：大语言模型意大利语新词的形态生产力

    Possible Words: Morphological Productivity of LLM Italian Neologisms

    [https://arxiv.org/abs/2612.15722](https://arxiv.org/abs/2612.15722)

    本研究通过逆向词典任务和人工评估考察大语言模型生成意大利语新词的形态合理性，发现两个模型生成的新词合理性存在显著差异，这一差异可能有助于揭示影响新词合理性的因素。

    

    我们在逆向词典任务中评估大语言模型生成的意大利语新词的形态生产力，采用人工评估来判断生成词汇的合理性，并尝试将高合理性评分与现有的人类新词语料库中最普遍的形态构词策略类型相关联。结果表明，尽管合理性评分与构词策略之间没有直接关联，但所使用的两个大语言模型在生成结果之间发现的显著合理性差异，可能为揭示新词合理性的潜在因素提供线索。

    arXiv:2612.15722v1 Announce Type: new  Abstract: We assess morphological productivity of LLM Italian neologisms in a Reverse Dictionary task, using human evaluation to assess the plausibility of the generated words, in an attempt to correlate high plausibility ratings with the types of morphological word formation strategies most prevalent in an existing corpus of human neologisms. The results show that, even though plausibility ratings did not relate directly with word formation strategies, the significant difference in plausibility found between the generations of the two LLM models employed may shed light on possible factors of neologistic plausibility.
    
[^87]: 采样还是协调？同构小模型LLM智能体工作流的成本-精度前沿

    Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows

    [https://arxiv.org/abs/2612.15580](https://arxiv.org/abs/2612.15580)

    研究发现，在相同token预算下，多智能体协调工作流（辩论、生成器-评估器、规划器-执行器）的准确率并不优于简单的自洽性多数投票采样，反而要多消耗高达3.1倍的token。

    

    多智能体工作流（如辩论）通常胜过单次LLM调用，但会消耗数倍的token。在相同预算下，协调多次调用是否比重复采样并进行多数投票（自洽性，SC）更优？对于一个小语言模型（Qwen2.5-3B-Instruct，4位量化，本地运行）在GSM8K、MATH、MMLU、MMLU-Pro工程和HumanEval上的实验表明并非如此：在相同或更低的总token成本下，没有一种辩论、生成器-评估器或规划器-执行器工作流在任何任务上被检测出比最佳SC或单次调用配置更准确；而且在GSM8K和MATH上，辩论消耗的token是不低于其精度的最便宜SC配置的3.1倍。在最难的MATH问题（第4和第5级）上，在预先固定的协议下（在任何SC或协调精度计算之前确定），所有工作流都比成本不更高的SC低5到8分。另外四个模型在GSM8K和MATH上的测试（两个Qwen3思考模型、Phi-4-mini和未量化的Qwen2.5-3B）给出了……

    arXiv:2612.15580v1 Announce Type: cross  Abstract: Multi-agent workflows such as debate often beat a single LLM call but spend several times the tokens. At the same budget, does coordinating calls beat sampling repeatedly with a majority vote (self-consistency, SC)? For a small language model (Qwen2.5-3B-Instruct, 4-bit, run locally) on GSM8K, MATH, MMLU, MMLU-Pro engineering and HumanEval, it did not: at equal or lower total-token cost, no debate, generator-evaluator or planner-executor workflow was detectably more accurate than the best SC or single-call configuration on any task, and on GSM8K and MATH debate used 3.1 times the tokens of the cheapest SC configuration at least as accurate. On the hardest MATH problems (levels 4 and 5), under a protocol fixed before any SC or coordination accuracy was computed, every workflow scored 5 to 8 points below SC of no greater cost. Four more models on GSM8K and MATH (two Qwen3 thinking models, Phi-4-mini, and Qwen2.5-3B unquantized) gave the 
    
[^88]: 语言框架与声学扰动下大型音频-语言模型的安全行为评估

    Evaluation of Safety Behavior in Large Audio-Language Models under Linguistic Framing and Acoustic Perturbations

    [https://arxiv.org/abs/2612.15578](https://arxiv.org/abs/2612.15578)

    该论文提出ALSet测试集，首次系统性地考察语言框架和声学扰动如何同时影响大型音频-语言模型的最终响应及其对用户意图与风险的安全评估。

    

    大型音频-语言模型（LALMs）对同一底层请求可能因其表述方式和说话方式的不同而做出不同的响应。然而，现有的音频安全评估主要衡量最终响应、拒绝率或攻击成功率，难以判断响应行为的变化是否伴随着模型对用户意图和风险评估方式的变化。我们提出了ALSet（音频-语言安全评估集），这是一个测试套件，用于考察语言框架和声学变化如何同时影响模型响应与安全相关评估。ALSet包含96个源请求，涵盖四个领域、16个子类别，以及有害、双用途和良性意图。每个请求在四种语言框架条件和33种声学条件下进行评估，涵盖信号级扰动、情感化表达、背景声音和耳语叠加。我们进一步提出了一个两轮协议，分别收集……（原文摘要在此处截断）

    arXiv:2612.15578v1 Announce Type: new  Abstract: Large audio-language models (LALMs) may respond differently to the same underlying request depending on how it is framed and spoken. However, existing audio-safety evaluations primarily measure final responses, refusal rates, or attack success, making it difficult to determine whether changes in response behavior are accompanied by changes in how the model assesses user intent and risk. We introduce ALSet (Audio-Language Safety Evaluation Set), a test suite for examining how linguistic framing and acoustic variation affect both model responses and safety-related assessments. ALSet contains 96 source requests spanning four domains, 16 subcategories, and harmful, dual-use, and benign intents. Each request is evaluated under four linguistic framing conditions and 33 acoustic conditions covering signal-level perturbations, emotional delivery, background sounds, and whisper overlays. We further propose a two-pass protocol that separately coll
    
[^89]: Darija Transformer：一个从零构建的Transformer编码器用于阿尔及利亚方言情感分类

    Darija Transformer: A From-Scratch Transformer Encoder for Algerian Dialect Sentiment Classification

    [https://arxiv.org/abs/2612.15576](https://arxiv.org/abs/2612.15576)

    研究者完全从零构建并训练了一个465万参数的Transformer编码器，无需任何预训练即在阿尔及利亚方言情感分类任务上达到79.4%的准确率，超越了随语料发布的神经基线，同时通过定量审查剔除了两个存在质量问题的常用“阿尔及利亚方言”数据集。

    

    阿尔及利亚Darija方言是一种面向NLP的低资源语言：它没有标准化的书写规范，书写中常常在同一条消息内混用阿拉伯文字、法语和arabizi（用数字代替字母的拉丁字母阿拉伯语）。我们在PyTorch中完全从零实现了一个Transformer编码器，并在没有任何预训练的情况下对其进行训练，用于阿尔及利亚社交媒体评论的二分类情感分类任务，随后将其与在完全相同数据划分上评估的两个受控参考基准进行对比：TF-IDF线性SVM和微调后的DziriBERT。在训练之前，我们对候选语料库进行了定量审查，并剔除了两个常用的“阿尔及利亚方言”数据集，其中一个完全不包含拉丁字母文本。在保留的语料库（11,658条评论）上，这个465万参数的从零构建模型达到了79.4%的测试准确率（宏平均F1为0.794）。这一结果远高于随语料库一同发布的神经基线，但低于字符n-gram（原文摘要在此处截断）。

    arXiv:2612.15576v1 Announce Type: new  Abstract: Algerian Darija is a low-resource language for NLP: it has no standardized orthography and is written with a constant mix of Arabic script, French, and arabizi (Latin-script Arabic with digits standing in for letters), often within a single message. We implement a Transformer encoder entirely from scratch in PyTorch and train it, without any pretraining, for binary sentiment classification of Algerian social-media comments, then place it between two controlled reference points evaluated on the identical split: a TF-IDF linear SVM and a fine-tuned DziriBERT. Before training, we audit candidate corpora quantitatively and reject two commonly used "Algerian dialect" datasets, one of which contains no Latin-script text at all. On the retained corpus (11,658 comments), the 4.65M-parameter from-scratch model reaches 79.4% test accuracy (macro-F1 0.794). This is well above the neural baselines published with the corpus, but below a character n-g
    
[^90]: 作者身份验证中的质量-效率前沿：大语言模型何时值得其成本？

    The Quality-Efficiency Frontier in Authorship Verification: When Are LLMs Worth the Cost?

    [https://arxiv.org/abs/2612.15575](https://arxiv.org/abs/2612.15575)

    本文提出TrainAVUE和InferAVUE两个度量指标，系统量化了作者身份验证中大语言模型相比非LLM方法的质量提升与训练/推理成本之间的权衡，发现微调LLM可带来10–19个F1点提升，而QLoRA和token剪枝等技术可分别大幅降低训练内存与推理延迟。

    

    作者身份验证（AV）在信任与安全应用中发挥着核心作用，这类应用中的高风险决策和海量文本同时要求准确性与效率。然而，AV研究主要聚焦于预测质量，尚未回答大语言模型（LLM）所带来的提升是否值得其训练与推理成本。我们通过引入TrainAVUE和InferAVUE两个度量指标来填补这一空白，它们将保留的F1增益与实测的时间和内存开销相关联。我们将10个LLM与11种非LLM方法进行比较，并在两个英文和两个德文基准数据集上，针对五个LLM评估了19种训练配置和17种推理效率技术。微调后的LLM比最强的非LLM方法高出10–19个F1点；QLoRA可在保持相当F1的情况下将训练内存减少55%，而token剪枝可在保留97.8% F1的同时将推理延迟降低38%。然而，这些收益伴随着不同的代价：……（原文摘要在此处截断）

    arXiv:2612.15575v1 Announce Type: cross  Abstract: Authorship verification (AV) plays a central role in trust and safety applications, where high-stakes decisions and large volumes of text demand both accuracy and efficiency. Yet AV research has focused primarily on predictive quality, leaving unanswered whether the improvements offered by large language models (LLMs) justify their training and inference costs. We address this gap by introducing TrainAVUE and InferAVUE, two measures that relate retained F1 gains to measured time and memory. We compare 10 LLMs with 11 non-LLM methods and evaluate 19 training configurations and 17 inference-efficiency techniques on five LLMs across two English and two German benchmarks. Fine-tuned LLMs outperform the strongest non-LLM methods by 10--19 F1 points; QLoRA can reduce training memory by 55\% at comparable F1, while token pruning can reduce inference latency by 38\% while retaining 97.8\% of F1. However, these gains come at different costs: on
    
[^91]: 占用曲线：为什么笔记放置准确率取决于文件夹已有的填充程度

    The Occupancy Curve: Why Note-Placement Accuracy Depends on How Full the Folder Already Is

    [https://arxiv.org/abs/2612.15573](https://arxiv.org/abs/2612.15573)

    该论文提出“占用度”概念，揭示笔记归档准确率不能只用单一数字评估，而必须按目标文件夹已有笔记数量分层报告，因为不同方法在不同占用度水平下的表现排序会显著变化。

    

    当智能体撰写一条笔记时，需要有某个机制来决定它应该放入哪个文件夹。近期的工作用一个单一的准确率数字来评估这一决策。我们表明，这个数字实际上是对两种截然不同情况的平均：归档到一个已经存有十几条相似笔记的文件夹，以及归档到一个系统从未使用过的文件夹。我们将目标文件夹中已有的笔记数量称为其“占用度”，并在每个占用度水平上分别报告准确率。我们在三个语料库上运行了四种方法（基于完整文件夹列表的提示、词汇与嵌入最近邻检索、检索后选择的级联方法、以及微调的8B模型）：一个私人工作目录、27个公开的个人笔记库、以及16个公开的软件仓库。没有任何方法在所有情况下都占优，且方法排序本身也会变动。在27个公开笔记库上，当正确文件夹中只有一两条笔记时，级联方法在五种方法中排名第二；而当正确文件夹中有十条或更多笔记时，它则排名第四……

    arXiv:2612.15573v1 Announce Type: new  Abstract: When an agent writes a note, something has to decide which folder it goes in. Recent work scores that decision with a single accuracy number. We show that number is an average over two very different situations: filing into a folder that already holds a dozen similar notes, and filing into a folder the system has never seen used. We call the number of notes already in the target folder its occupancy, and we report accuracy separately at each occupancy level. Four methods (prompting with the whole folder list, lexical and embedding nearest-neighbour retrieval, a retrieve-then-pick cascade, and a fine-tuned 8B model) were run on three corpora: one private working directory, 27 public personal note vaults, and 16 public software repositories. No method wins everywhere, and the ordering itself moves. On 27 public vaults the cascade ranks second of five when the gold folder holds one or two notes and fourth when it holds ten or more, while em
    
[^92]: 看似合理却并不有效：为什么谈判评估需要会回应的对手方

    Plausible but Not Valid: Why Negotiation Evaluation Needs Counterparties That Respond

    [https://arxiv.org/abs/2612.15548](https://arxiv.org/abs/2612.15548)

    该论文通过在六方讨价还价环境中对比脚本对手与自适应对手证明，脚本化固定对手会使谈判交互量骤减至七分之一、完全缺失还价行为，并在看似平衡的总行动次数下掩盖智能体策略的重新分配，因此对谈判智能体的评估必须采用能够即时回应的适应性对手。

    

    智能体正越来越多地代表其用户进行谈判，而谈判本质上是关系性的，即谈判的成败取决于对手方接下来如何回应。然而，这些智能体目前是针对脚本化的固定对手进行评估，而非它们在现实中会遇到的具有适应性的同伴。我们在单一的六方讨价还价环境中同时运行两种实验条件，除对手类型外保持其他一切因素不变，共进行了91场对局、涵盖118,758个事件。脚本化对手这一组虽然通过了标准的合理性检验，但其测量的却是不同的后果：它为每个智能体席位提供的谈判量仅为七分之一（收到9.2个入站报价，而自适应对手条件下为62.2个），且从不还价——在1,531个机器人提案中还价次数为零，也没有任何机器人具备还价路径。它还改变了智能体在回合中所采取的行动：面对固定脚本对手时，智能体更多地选择开盘而更少还价，但每局的总行动次数看起来是平衡的，从而掩盖了这种行动上的重新分配。它同样不提供任何响应梯度：在固定的单卡请求下，四个……（原文摘要在此截断）

    arXiv:2612.15548v1 Announce Type: cross  Abstract: Agents are increasingly negotiating on behalf of their users, and negotiation is relational i.e., how well it goes depends on what the counterpart does next. Yet these agents are evaluated against scripted counterparties rather than adaptive peers they encounter in reality. We run both arms in a single six-player bargaining environment, holding everything but this opponent class fixed, over 91 games and 118,758 events. The scripted arm passes its standard sanity check while measuring different consequences. It supplies a seventh of the negotiation per agent-seat, 9.2 inbound offers against 62.2, and never counters: zero across 1,531 bot proposals, with no bot having a counter path. It also changes which move the agent uses its turn on, opening more and countering less against the fixture, but the total per-episode count looks balanced, hiding this reallocation. It provides no response gradient either: at a fixed one-card request, four 
    
[^93]: 在32 GB主机内存上服务2350亿参数混合专家模型的容量定律：消费级SSD上的路由轨迹与并集需求

    Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD

    [https://arxiv.org/abs/2612.15529](https://arxiv.org/abs/2612.15529)

    该研究通过O_DIRECT从消费级SSD流式加载专家权重，在仅32 GB内存的桌面机上成功运行2350亿参数的MoE大模型，并发布94层路由轨迹，证明4-token窗口内唯一专家的并集需求（约19个）超过缓存容量，从而揭示了缓存与预取无法消除访存瓶颈的“容量定律”。

    

    Qwen3-235B-A22B存储了2350亿参数，每个token激活约220亿参数。以4位GGUF格式存储时，模型检查点大小为133 GB——超过了32 GB桌面电脑的内存容量。我们在一台Windows/WSL2工作站上（RTX 3070 8 GB空闲；仅使用CPU的llama.cpp）通过O_DIRECT方式从NVMe流式加载MoE专家来运行该模型。在ext4 VHDX上，3.5/10/16 MB随机O_DIRECT QD8读取的速度为2.34-2.37 GB/s。使用8槽专家缓存的CPU解码速度为0.29 tok/s；一个仍能装进21 Gi WSL内存的12槽缓存达到0.38 tok/s（峰值RSS为16.70 GiB）。完全使用CPU mmap则在分配105 GB CPU_REPACK缓冲区时失败。我们发布了94层top-8路由轨迹（4 x 2048个token）。4-token窗口内的平均唯一专家数为U(4)=18.98，因此平均唯一需求超过了16个槽位（朴素的k=4策略仍能在23%的16槽窗口内装下）。相同的滞后1步专家集合仅在0.26%的时间里出现；8槽准入上限的平均准入长度T=1.003。因果性滞后2步预取在……上恢复了0%的LRU-OPT差距（摘要在此处截断）。

    arXiv:2612.15529v1 Announce Type: cross  Abstract: Qwen3-235B-A22B stores 235B parameters and activates about 22B per token. In 4-bit GGUF form the checkpoint is 133 GB -- larger than a 32 GB desktop's RAM. We serve it on one Windows/WSL2 workstation (RTX 3070 8 GB idle; CPU-only llama.cpp) by streaming MoE experts from NVMe with O_DIRECT. Random 3.5/10/16 MB O_DIRECT QD8 reads on the ext4 VHDX measure 2.34-2.37 GB/s. CPU decode with an 8-slot expert cache is 0.29 tok/s; a 12-slot cache that still fits in 21 Gi of WSL RAM reaches 0.38 tok/s (peak RSS 16.70 GiB). Full CPU mmap dies allocating a 105 GB CPU_REPACK buffer.   We release 94-layer top-8 routing traces (4 x 2048 tokens). Mean unique experts over a 4-token window is U(4)=18.98, so mean unique demand exceeds 16 slots (naive k=4 still fits 23% of 16-slot windows). Identical lag-1 expert sets occur 0.26% of the time; an 8-slot admission cap has mean admitted length T=1.003. Causal lag-2 prefetch recovers 0% of the LRU-OPT gap on t
    
[^94]: 压力之下的忠实性：面向金融RAG的幻觉检测器评估

    Faithfulness Under Pressure: Evaluating Hallucination Detectors for Financial RAG

    [https://arxiv.org/abs/2612.15528](https://arxiv.org/abs/2612.15528)

    本文对金融RAG场景下的内在幻觉检测方法进行了系统比较（涵盖DSPy提示优化、微调检测器、编码器检测器和LLM-as-Judge），并构建了金融领域专用的平衡幻觉检测基准FinDER-HD，同时通过PHANTOM评估了模型在申报文件级长上下文下的鲁棒性。

    

    检索增强生成（RAG）在金融应用中日益普及，这类应用要求生成的答案必须基于特定的文档、申报文件或信息披露。然而，即使拥有相关上下文，答案仍可能与所提供的证据相矛盾、过度延伸或错误解读。本文对金融RAG中的内在幻觉检测进行了比较研究，其任务是判断一个答案相对于给定的问题-上下文对是否忠实。我们在公开基准和金融特定设置上评估了基于DSPy的提示优化方法、微调检测器、基于编码器的检测器以及LLM-as-Judge（大模型作为评判者）框架。为了考察金融领域特有的行为，我们构建了FinDER-HD，这是一个平衡的幻觉检测基准，它通过为忠实的金融问题-上下文-答案示例合成不忠实的对应版本而从FinDER派生而来。我们还在PHANTOM上评估了申报文件规模的鲁棒性，PHANTOM会变化上下文长……（原文摘要在此处被截断）

    arXiv:2612.15528v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) is increasingly used in financial applications where generated answers must be grounded in specific documents, filings, or disclosures. Yet even with relevant context, answers may contradict, overextend, or misinterpret the supplied evidence. This paper presents a comparative study of intrinsic hallucination detection for financial RAG, where the task is to determine whether an answer is faithful to a supplied question-context pair. We evaluate DSPy-based prompt optimization, fine-tuned detectors, encoder-based detectors, and LLM-as-Judge frameworks across public benchmarks and finance-specific settings. To examine finance-specific behavior, we construct FinDER-HD, a balanced hallucination-detection benchmark derived from FinDER by synthesizing unfaithful counterparts for faithful financial question-context-answer examples. We further evaluate filing-scale robustness on PHANTOM, which varies context l
    
[^95]: SwiftMem：面向大语言模型智能体的轻量高效记忆系统

    SwiftMem: Towards Lightweight and Efficient Memory for LLM Agents

    [https://arxiv.org/abs/2612.15525](https://arxiv.org/abs/2612.15525)

    SwiftMem通过记忆探查、标签查询增强和自适应记忆子集选择三项轻量化设计，在token开销降低至现有工具型记忆系统一半以内的同时，实现了更优的智能体长期记忆管理性能。

    

    基于工具的记忆系统能够让智能体自主管理长期记忆，但可能因不必要的检索和过多的记忆返回而引入大量的token开销。我们提出了SwiftMem，一种轻量级且节省token的记忆系统，它仅使用纯文本文件和三个简单的记忆工具。SwiftMem引入了记忆探查机制来指导检索决策、基于标签的查询增强来提升检索质量，以及自适应记忆子集选择来平衡检索效用与成本。在两个基准上的实验表明，与现有基于工具的记忆系统相比，SwiftMem在大幅降低token消耗（最高降至1/2）的同时，取得了更优的记忆性能。

    arXiv:2612.15525v1 Announce Type: new  Abstract: Tool-based memory systems enable agents to autonomously manage long-term memories, but may introduce substantial token overhead through unnecessary retrieval and excessive memory returns. We propose SwiftMem, a lightweight and token-efficient memory system that uses plain text files and three simple memory tools. SwiftMem introduces memory probing to guide retrieval decisions, tag-based query enhancement to improve retrieval quality, and Adaptive Memory Subset Selection to balance retrieval utility and cost. Experiments on two benchmarks show that SwiftMem achieves superior memory performance while substantially reducing token consumption compared with existing tool-based memory systems (up to 1/2).
    
[^96]: 算法准确性还是人云亦云？大语言模型与2026年国际足联世界杯中的群体偏见

    Algorithmic Accuracy or Popular Parroting? Large Language Models and Crowd Bias in the FIFA World Cup 2026

    [https://arxiv.org/abs/2612.15518](https://arxiv.org/abs/2612.15518)

    该研究发现30个大语言模型在预测2026年世界杯比赛结果时表现出超过90%的高度一致性，表明大语言模型的预测可能源于相互模仿的群体偏见而非独立的算法预测能力。

    

    随着2026年国际足联世界杯的落幕，全球关注点已从赛前的兴奋转向对那些试图预测本届赛事的预测工具的评估。本研究探讨了不同的大语言模型（LLM）在模拟体育赛事时是会产生各自不同的预测，还是仅仅相互模仿。我们的研究通过三个实验展开。在第一个实验中，我们使用众多大语言模型预测104场小组赛单场比赛的获胜球队，全部30个模型都选择了相同的获胜球队，模型间一致性得分超过90%。在第二个实验中，我们让八个大语言模型完成一项更难的任务——模拟一个由六场比赛组成的完整四队小组赛，并对每组四支球队进行排名，所有八个模型仍然生成了与第一个实验相同的小组最终排名，模型间一致性得分为80.35%。在第三个实验中，我们评估了最……（原文摘要在此处截断）

    arXiv:2612.15518v1 Announce Type: new  Abstract: With the FIFA World Cup 2026 now concluded, global focus has shifted from pre-tournament excitement to evaluating the predictive tools that attempted to forecast the tournament. This work investigates whether different LLMs produce distinct predictions or simply mirror one another when simulating sports tournaments. Our study was conducted in three experiments. In the first experiment, we used numerous LLMs to predict the winners of 104 individual group-stage matches. All 30 models chose the same winning team, achieving an inter-model agreement score above 90%. In the second experiment, we utilized the eight LLMs with a harder task of simulating an entire four-team group stage consisting of six matches to rank the four teams in each group. All eight models still generated the same final group standings shown in the first experiment with an inter-model agreement score of 80.35%. In the third experiment, we evaluated the LLMs with the most
    
[^97]: 构建与私有临床大语言模型基准相一致且抗污染的合成替代基准

    Building concordant, contamination-resistant synthetic replacements for private clinical LLM benchmarks

    [https://arxiv.org/abs/2612.15517](https://arxiv.org/abs/2612.15517)

    该论文提出了一种构建完全合成、不含受保护健康信息且抗污染的私有临床基准替代品的方法论，能够保持与原基准一致的模型排名，并以两个儿科ADHD诊疗质量基准进行了实例化验证。

    

    许多评估大语言模型在临床任务上表现的最有用基准测试都是私有的，因为它们由受保护的健康信息（PHI）构建而成。隐私问题阻碍了复现和独立验证，而一旦私有数据集泄露，就会成为污染风险，悄然抬高模型评分。我们提出了一种构建完全合成、不含PHI的替代基准的方法论，这些替代基准能够足够紧密地保留原始任务，从而以相同方式对模型进行排序，不存在重新识别真实患者的风险，并且能够抵抗污染。我们在PacificMedQuality上实例化了这一方法，这是两个针对儿科ADHD诊疗质量的基准：PQ26-ADHDBehavior（检测病历中是否有行为管理家长培训的书面建议）和PQ26-ADHDMedEffects（检测病历中是否记录了药物副作用的询问）。标签在构建时即保证正确，覆盖范围依据临床文献进行固定，条目以多种真实文档形式呈现。

    arXiv:2612.15517v1 Announce Type: new  Abstract: Many of the most useful benchmarks for evaluating large language models on clinical tasks are private, because they are built from protected health information (PHI). Privacy blocks reproduction and independent validation, and a private set that leaks becomes a contamination risk that silently inflates scores. We present a methodology for building fully synthetic, PHI-free replacements that preserve the original task closely enough to rank models the same way, carry no risk of re-identifying a real patient, and resist contamination. We instantiate it on PacificMedQuality, two benchmarks for pediatric ADHD quality of care: PQ26-ADHDBehavior, detecting a documented recommendation for parent training in behavior management, and PQ26-ADHDMedEffects, detecting a documented medication side-effects inquiry. Labels are correct by construction, coverage is fixed against the clinical literature, and items are rendered across several real documenta
    
[^98]: ST-Crisis：危机传播中时空定位的诊断性基准

    ST-Crisis: A Diagnostic Benchmark for Spatiotemporal Grounding in Crisis Communication

    [https://arxiv.org/abs/2612.15514](https://arxiv.org/abs/2612.15514)

    本文提出ST-Crisis基准数据集，用于诊断评估大语言模型在危机响应中基于态势感知信息进行时空定位与推理的能力。

    

    在危机事件期间，大量态势感知（SA）信息在异构平台上共享，为快速演变的情况和需求提供了有价值的洞察。当前系统通过聚合这些信息来生成用于决策的洞察，但很少有研究系统地检验如何利用这些信息来满足用户的特定信息需求。大型语言模型（LLM）已被应用于危机信息检索和响应生成，但其在态势感知信息中对时空信号进行综合与推理的能力仍未得到充分探索。我们推出了ST-Crisis，这是一个旨在评估危机响应中时空定位与推理能力的基准数据集。该数据集由态势感知帖子与相关的危机需求查询配对组成。我们对原生LLM以及具备时空定位能力的模型进行了诊断性评估。

    arXiv:2612.15514v1 Announce Type: new  Abstract: During crisis events, large volumes of situational awareness (SA) information are shared across heterogeneous platforms, providing valuable insights into rapidly evolving conditions and needs. Current systems use such information through aggregation to generate insights for decision-making. However, few studies have systematically examined how this information can be leveraged to address users' specific information needs. Large language models (LLMs) have been applied to crisis information retrieval and response generation, but their ability to synthesize and reason with spatiotemporal signals in situational awareness information remains underexplored.   We introduce ST-Crisis, a benchmark dataset designed to evaluate spatiotemporal grounding and reasoning in crisis response. The dataset contains situational awareness posts paired with related crisis need queries. We conduct a diagnostic evaluation of vanilla LLMs and spatiotemporally gr
    
[^99]: ChronoRAG-G：基于图结构上下文语料库的槽位锚定时序证据解析与有序义务机制

    ChronoRAG-G: Slot-Grounded Temporal Evidence Resolution With Ordered Obligations Over a Graph-Structured Context Corpus

    [https://arxiv.org/abs/2612.15511](https://arxiv.org/abs/2612.15511)

    ChronoRAG-G 提出了一种将时序问题转化为有序证据义务的方法，通过图结构上下文语料库和贯穿检索全过程的槽位身份保持机制，解决时序问答中因丢失实体、指标或时间段而导致的检索失败问题。

    

    时序类问题即使语料库中包含所有必需的事实，只要检索过程丢失了一个实体、指标或时间段就会失败。池化查询往往偏向主导段落，而过早的冲突消解可能会丢弃那些对不同时期仍然有效的修订内容、指导方针或历史数值。ChronoRAG-G 将问题转换为有序的证据义务，其中每个义务指明一个必需的答案事实，并在检索、分配和接地（grounding）的全过程中为该事实保持稳定的槽位身份。其图时序上下文语料库（GTCC）存储相互链接的时序记录、稳定身份、来源出处以及未决的替代项。图结构用于组织关系和时序上下文，而冻结路径则通过额外的稠密检索来扩展未填充的义务，而非进行无限制的图遍历。时序和语义兼容性检查、保持槽位的分配、结构化生成以及单一（原文摘要在此处截断）

    arXiv:2612.15511v1 Announce Type: new  Abstract: Temporal questions fail when retrieval loses one entity, metric, or period even though the corpus contains every required fact. Pooled queries favor dominant passages, while early conflict resolution can collapse revisions, guidance, or historical values that remain valid for different periods. ChronoRAG-G converts a question into ordered evidence obligations, where each obligation names one required answer fact, and preserves a stable slot identity for that fact through retrieval, allocation, and grounding. Its Graph Temporal Context Corpus (GTCC) stores linked temporal records, stable identities, provenance, and unresolved alternatives. The graph structure organizes relational and temporal context, while the frozen path expands underfilled obligations through additional dense retrieval rather than unrestricted graph traversal. Temporal and semantic compatibility checks, slot-preserving allocation, structured generation, and a single bo
    
[^100]: 模型可读的列表并非查找表：上下文内工具注册表可修复过度拒答但无法修复捏造

    A List a Model May Read Is Not a Lookup: In-Context Tool Registries Fix Over-Refusal but Not Fabrication

    [https://arxiv.org/abs/2612.15508](https://arxiv.org/abs/2612.15508)

    研究发现，在真实的药物发现智能体中，将完整的工具注册表放入上下文窗口能彻底消除模型对真实工具的错误拒答，但无论是提供上下文信息还是进行对比式微调训练，都无法有效降低模型对不存在工具的捏造倾向。

    

    每个生产级工具调用系统都会根据注册表验证工具名称，因此“检查列表”听起来像是一个已经解决的问题。我们基于一个部署在权威的41个工具注册表之上的药物发现智能体证明，事实并非如此。将完整的注册表放入上下文窗口，并明确声明它是穷尽的，可以消除对真实工具的错误拒绝（基础模型从71%降至0%，其领域微调模型从76%降至5%，p <= 2e-11）——而对不存在工具的捏造在统计上保持不变（43% -> 54%，p = 0.14；3% -> 5%，p = 0.72）。信息是存在的、清晰可读的、且被声明为完整的，但模型在唯一需要它的操作上却没有使用它。模型可读的列表并非查找表。我们通过与训练这一替代方案进行对比来确立这一结论。经过四轮对比式SFT和一轮DPO训练，模型对看似合理的假工具的拒用率在4-14%处趋于平稳，而未专门训练的模型基准为43% [33,52]。

    arXiv:2612.15508v1 Announce Type: new  Abstract: Every production tool-calling stack validates tool names against a registry, so "check   the list" sounds like a solved problem. We show it is not, on a deployed drug-discovery   agent over an authoritative 41-tool registry. Putting the complete registry in the   context window, together with an explicit statement that it is exhaustive, removes false   denial of real tools (71% -> 0% for the base model, 76% -> 5% for its domain fine-tune,   p <= 2e-11) -- and leaves fabrication of non-existent tools statistically unchanged   (43% -> 54%, p = 0.14; 3% -> 5%, p = 0.72). The information is present, legible and   declared complete, and the model does not use it for the one operation that requires it.   A list a model may read is not a lookup. We establish this against the alternative of   training. Across four rounds of contrastive SFT and one DPO round, abstention on   plausible fakes plateaus at 4-14% against 43% [33,52] for the un-special
    
[^101]: 答案正确，语域错误：评估前沿大语言模型在语码转换摩洛哥达里贾语上的表现

    Right Answer, Wrong Register: Evaluating Frontier LLMs on Code-Switched Moroccan Darija

    [https://arxiv.org/abs/2612.15506](https://arxiv.org/abs/2612.15506)

    该论文构建了一个包含60个条目、由母语者审校的诊断性基准，覆盖三种语域和三类任务，用于评估前沿大语言模型在摩洛哥达里贾语真实语码转换场景下的能力，发现模型最主要的失败并非内容错误，而是语域不一致——即使内容答对，也常以错误的语域作答。

    

    已发布的摩洛哥阿拉伯语（达里贾语）基准测试对大语言模型（LLM）的评估基于干净、单一语域的输入：提示词完全使用达里贾语、完全使用现代标准阿拉伯语（MSA），或完全使用拉丁字母书写的阿拉伯语（Arabizi）。然而真实的摩洛哥日常信息交流并非如此一致，它会在法语、阿拉伯文字书写的达里贾语和阿拉伯语拉丁转写之间进行语码转换，且常常发生在同一句话之内。我们引入了一个小规模的、由母语者审校的诊断性基准，共包含60个条目，旨在填补这一空白，涵盖三种语域（法语-达里贾语码转换、阿拉伯语拉丁转写、阿拉伯文字达里贾语）和三个任务类别（事实性问答、推理、指令遵循）。通过LLM评审协议和人工抽查，我们评估了来自不同家族的两个前沿模型（Gemini 3.1 Flash-Lite和Claude Sonnet 5），发现主要的非内容性失败是语域不一致：模型经常在回答中恢复了正确的内容，却以错误的语域作答，最普遍的情况是……（原文摘要在此处被截断）

    arXiv:2612.15506v1 Announce Type: new  Abstract: Published benchmarks for Moroccan Arabic (Darija) evaluate large language models (LLMs) on clean, single-register input: a prompt written wholly in Darija, wholly in Modern Standard Arabic (MSA), or wholly in Latin-script Arabizi. Real Moroccan messaging does none of these consistently; it code-switches between French, Arabic-script Darija, and Arabizi, often within a single sentence. We introduce a small, native-reviewed diagnostic benchmark of 60 items that targets this gap, spanning three registers (French-Darija code-switch, Arabizi, Arabic-script Darija) and three task categories (factual QA, reasoning, instruction-following). Evaluating two frontier models from different families (Gemini 3.1 Flash-Lite and Claude Sonnet 5) with an LLM-judge protocol and manual spot-checks, we find that the dominant non-content failure is register infidelity: models frequently recover the correct content while answering in the wrong register, most c
    
[^102]: HyperLean：学习从多语料库Lean 4证明超图中进行提取与组合

    HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs

    [https://arxiv.org/abs/2612.15368](https://arxiv.org/abs/2612.15368)

    HyperLean构建了一个统一的多语料库Lean 4证明超图、分层数据集索引和超图引导的训练框架，通过严格的防泄漏数据划分和拓扑依赖锥微调方法，为研究级神经定理证明提供了大规模高质量资源。

    

    来自Google DeepMind、OpenAI、Anthropic和Teorth新开源的研究级Lean 4形式化项目，将神经定理证明推向了超越自包含竞赛问题的领域，然而原始代码库仍然缺乏分层结构、部分被未完成的证明所污染，并被扁平化为孤立的文件。我们提出HyperLean，这是一个统一的多语料库Lean 4与-或（AND-OR）证明超图、分层数据集索引以及超图引导的训练框架，涵盖72个代码库构建（包含1724万个声明和1.643亿条证明-前提记录）。我们构建了冻结的整篇论文级别的数据划分（训练集、验证集、测试集以及实时审计的开放猜想集），包含完整的来源信息、领域、跳数深度、难度以及统一的sorry/公理污染标签，同时发布了严格无泄漏的训练图和完整的研究图。基于此超图，我们在四阶段规范化Lean 4内核和声明式验证机制下，研究了在Qwen3-8B模型上进行的受控拓扑依赖锥监督微调（摘要在此处截断）

    arXiv:2612.15368v1 Announce Type: new  Abstract: Newly open-sourced research-level Lean 4 formalizations from Google DeepMind, OpenAI, Anthropic, and Teorth move neural theorem proving beyond self-contained competition problems, yet raw repositories remain unstratified, partially tainted by unfinished proofs, and flattened into isolated files. We introduce HyperLean, a unified multi-corpus Lean 4 AND-OR proof hypergraph, stratified dataset index, and hypergraph-guided training framework spanning 72 repository builds (17.24M declarations and 164.3M proof-premise records). We construct frozen whole-paper splits (train, val, test, and live-audited open_conjectures) with full provenance, domain, hop-depth, difficulty, and uniform sorry/axiom taint tags, releasing both a strictly leak-free training graph and a complete research graph. Over this hypergraph, we study controlled topological dependency-cone supervised fine-tuning on Qwen3-8B under a four-stage canonical Lean 4 kernel and declar
    
[^103]: CoSTA：面向多轮助手的会话状态感知路由

    CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants

    [https://arxiv.org/abs/2612.15189](https://arxiv.org/abs/2612.15189)

    CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。

    

    语言模型路由需要将模型能力与任务需求相匹配，而在多轮对话中，这些任务需求往往无法从用户最新的一条消息中清晰判断。我们提出了CoSTA（会话状态感知的层级分配，Conversation State-aware Tier Assignment），它在助手生成回复之前，使用一个经过微调的开放权重路由器从四个有序的模型层级中进行选择。路由器的输入包括当前用户消息、先前对话轮次与工具使用活动的摘要、之前调用过的工具名称以及对话轮次数。我们使用五个语言模型评审员的多数投票对8,047条企业助手对话轮次进行标注，并用低秩适应（LoRA）技术分别在“仅最新消息”和“完整对话上下文”两种输入设置下微调了15个开放权重模型。在单次运行比较中，15个模型中有13个在使用对话上下文时获得了高于仅使用最新消息输入的层级标签准确率。为了进行更广泛的评估，我们开发了一个由LLM基于真实企业数据生成的包含6,000个样本的合成基准……（原文在此处截断）

    arXiv:2612.15189v1 Announce Type: cross  Abstract: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enter
    
[^104]: 什么与如何：一种面向机器修订文本检测的内容-风格双视角框架

    What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection

    [https://arxiv.org/abs/2612.14875](https://arxiv.org/abs/2612.14875)

    提出内容-风格双视角框架（CSDF），联合利用“写了什么”的内容信息与“怎么写”的风格信息来检测机器修订文本，相比依赖似然或分布统计特征的现有方法，在跨领域、跨任务的分布偏移下具有更强的鲁棒性。

    

    大语言模型（LLM）的广泛使用导致机器修订文本——例如经过润色、扩写或改写的文本——在各个领域大量涌现，对信息的完整性与可信度构成了严重威胁。为此，研究者们开发了多种检测方法来区分人类撰写的文本（HWT）与机器修订文本（MRT）。然而，现有方法大多主要依赖基于似然或分布的统计特征来捕捉LLM指纹，使得检测器对表层词汇偏好和流畅性模式过度敏感。因此，这些模型在分布发生偏移时性能往往大幅下降，尤其是在迁移到新领域或新任务时。为解决这一问题，我们设计了一种新颖的内容-风格双视角框架（CSDF），联合利用内容（“写了什么”）和风格（“如何写作”）两种视角，从而实现更准确的（摘要在此处截断）

    arXiv:2612.14875v1 Announce Type: cross  Abstract: The widespread adoption of large language models (LLM) has led to a proliferation of machine-revised text-such as polished, expanded, or rewritten text-across diverse domains, posing serious threats to information integrity and credibility. In response, a variety of detection methods have been developed to differentiate between human-written text (HWT) and machine-revised text (MRT). However, most existing methods predominantly rely on likelihood- or distribution-based statistical features to capture LLM fingerprints, resulting in detectors that are overly sensitive to surface vocabulary preferences and fluency patterns. Consequently, these models often degrade substantially under distribution shifts, particularly when transferred to new domains or tasks. To address this issue, we design a novel Content-Style Dual-view Framework (CSDF) that jointly leverages Content ("what is written") and Style ("how it is written"), enabling more acc
    
[^105]: 跨病因与严重程度的构音障碍语音识别系统性研究

    A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels

    [https://arxiv.org/abs/2612.13859](https://arxiv.org/abs/2612.13859)

    该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。

    

    自动语音识别（ASR）在典型语音上已取得了极高的准确率，但对于患有运动性言语障碍的说话者，其性能会显著下降。这一性能差距直接限制了最需要ASR技术的辅助功能及下游应用。在本工作中，我们基于语音无障碍项目数据集，对构音障碍语音的ASR进行了系统性研究。该数据集包含五种病因的语音：肌萎缩侧索硬化症（ALS）、脑瘫、唐氏综合征、帕金森病和中风。我们评估了Token与时长转换器（TDT）和RNN转换器（RNNT）两种架构，在低秩适配和全量微调两种方式下进行测试，并通过针对病因标签和预测严重程度标签的多任务学习加以增强，以建模不同患病人群以及语音的可懂度与自然度。我们最优的系统实现了15.54%的词错误率（WER），相对降低了31.8%。

    arXiv:2612.13859v1 Announce Type: cross  Abstract: Automatic speech recognition (ASR) has achieved remarkable accuracy on typical speech. However, performance degrades substantially for speakers with motor speech disorders. This performance gap directly limits the assistive and downstream applications where ASR is needed most. In this work, we present a systematic study of ASR for dysarthric speech using the Speech Accessibility Project dataset, which contains speech from five etiologies: amyotrophic lateral sclerosis (ALS), cerebral palsy, Down syndrome, Parkinson's disease, and stroke. We evaluate two architectures, Token-and-Duration Transducers (TDT) and RNN-Transducers (RNNT), under both low-rank adaptation and full fine-tuning, augmented with multi-task learning over etiology and predicted severity labels to capture different populations alongside speech intelligibility and naturalness. Our best system achieves a word error rate (WER) of 15.54%, representing a 31.8% relative redu
    
[^106]: 稀疏MoE预训练中的泊松核注意力初始化

    Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

    [https://arxiv.org/abs/2612.12933](https://arxiv.org/abs/2612.12933)

    该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。

    

    稀疏混合专家架构显著提升了语言模型的扩展能力，但在AdamW优化器下，随着专家稀疏度的增长，浅层中的路由专家在预训练早期就被观察到停止更新并逐渐萎缩。我们提出了一种基于泊松核的简单、无需超参数的多尺度注意力初始化方法来解决这一问题。在标准旋转位置注意力下，我们的方法利用RoPE的频率层级，将旋转query-key偏置初始化为跨各注意力头的局部到全局回看窗口，并重新缩放每个注意力头的输出投影，使其匹配均匀注意力的初始方差。在一个5B参数、每个token激活512个路由专家中8个的MoE模型上，我们的初始化方法分别比标准初始化、局部卷积和辅助损失基线少使用39%、26%和18%的token，即达到了20k步时的验证损失。该方法还能激活所有层的注意力，在不改变原有机制的情况下使浅层专家保持活跃学习。

    arXiv:2612.12933v1 Announce Type: cross  Abstract: Sparse Mixture-of-Experts (MoE) architectures substantially improve language model scaling, but routed experts in shallow layers are observed to stop updating and shrink early in pretraining as expert sparsity grows under AdamW. We address this issue with a simple, hyperparameter-free multi-scale attention initialization based on the Poisson kernel. Given standard rotary attention, our method initializes rotary query-key biases via RoPE's frequency hierarchy into local-to-global lookback windows across heads, and rescales each head's output projection to match the initial variance of uniform attention. On a 5B-parameter MoE activating 8 of 512 routed experts per token, our initialization reaches the 20k-step validation loss of standard, local-convolution, and auxiliary-loss baselines using 39%, 26%, and 18% fewer tokens, respectively. It also activates attention across all layers and keeps shallow experts actively learning without alte
    
[^107]: 上下文学习中演示捷径的自适应上下文校准

    Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning

    [https://arxiv.org/abs/2612.12704](https://arxiv.org/abs/2612.12704)

    该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。

    

    arXiv:2612.12704v1 Announce Type: new　摘要：上下文学习（ICL）的出现使大语言模型（LLMs）能够充分发挥其少样本推理能力。然而，ICL对上下文变化仍然高度敏感，导致预测结果存在偏差且不稳定。为了缓解这些问题，现有的校准方法通过稳定大语言模型的边缘标签分布来增强预测的可靠性和置信度。然而，这些方法通常依赖固定模板或静态先验概率，限制了其对复杂或多样化提示的适应能力，并且经常导致在多样化场景中的性能下降。为了克服这些局限性，本工作提出了一种自适应上下文校准（ACC）框架，该框架利用轻量级神经网络来近似校准过程，有效地将校准转化为黑盒前向计算。ACC采用多粒度滑动窗口划分来提取多……

    arXiv:2612.12704v1 Announce Type: new  Abstract: The emergence of In-Context Learning (ICL) has enabled Large Language Models (LLMs) to fully exploit their few-shot reasoning capabilities. However, ICL remains highly sensitive to contextual variations, resulting in biased and unstable predictions. To mitigate these issues, existing calibration methods stabilize the marginal label distribution of LLMs to enhance prediction reliability and confidence. Yet, these approaches commonly rely on fixed templates or static prior probabilities, limiting their adaptability to complex or diverse prompts and often leading to performance degradation in diverse scenarios. To overcome these limitations, this work proposes an Adaptive Contextual Calibration (ACC) framework that leverages a lightweight neural network to approximate the calibration process, effectively transforming calibration into a black-box forward computation. ACC employs multi-granularity sliding-window partitioning to extract multi-
    
[^108]: Coding2Anything（从代码到万物）

    Coding2Anything

    [https://arxiv.org/abs/2612.11844](https://arxiv.org/abs/2612.11844)

    本文提出"Coding2Anything"这一统一生产范式，将代码视为生成与控制的接口，并系统综述了七个领域中的代表性系统、方法与基准，分析生成代码的控制对象、执行方式与结果评估机制。

    

    代码智能体正在将代码生成的应用范围从软件开发扩展至媒体制作、交互式世界构建以及物理控制等领域。在这些场景中，生成的代码通过定义领域工具执行哪些操作、以何种顺序执行、以及在何种条件下执行，来规定结果是如何被生产出来的。我们认为，这些发展可以在一个统一的生产范式——Coding2Anything——中得到理解，在该范式中，代码充当生成与控制的接口。我们回顾了七个领域中具有代表性的系统、方法与基准测试，考察生成的代码控制什么、如何被执行，以及其结果如何被评估。我们的分析区分了成功执行与任务完成，并检验了需求在多次修改过程中是否得以保留。通过汇总这些发现，我们旨在阐明这些系统作为一种生成式范式所共有的特征。最后，我们对这一范式未来可能的发展方向进行了简要展望。

    arXiv:2612.11844v1 Announce Type: new  Abstract: Coding agents are extending code generation beyond software development into media production, interactive world building, and physical control. Across these settings, generated code specifies how a result is produced by defining which operations domain tools perform, in what order, and under what conditions. We argue that these developments can be understood within a common production paradigm, Coding2Anything, in which code serves as an interface for generation and control. We review representative systems, methods, and benchmarks across seven domains, examining what generated code controls, how it is executed, and how its outcomes are evaluated. Our analysis distinguishes successful execution from task completion and examines whether requirements are preserved across revisions. By bringing these findings together, we aim to clarify what these systems share as a generative paradigm. We close with a brief outlook on how this paradigm mi
    
[^109]: TransLatent：语言模型残差层激活共享几何的统一坐标系

    TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models

    [https://arxiv.org/abs/2612.09098](https://arxiv.org/abs/2612.09098)

    本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。

    

    独立训练的语言模型是否会学习到一种共同的语言内部表征？人们普遍假设大语言模型会学习到文本的共享几何结构，我们发现这一特性同样体现在它们的残差流中。我们提出TransLatent：首个面向独立训练语言模型残差流、并支持下一词元预测的统一坐标系，可泛化至来自10个模型家族的20个模型（参数量从1.35亿到720亿，流宽度从576到8,192）。TransLatent通过从归一化的词元和段落状态拟合M个正交映射来构建共享坐标系，而若为每个有向模型对独立拟合映射则需要M(M-1)个。我们在六个核心模型上拟合该坐标系，并为14个留出模型各用一个映射将其接入。该坐标系支持从单一模型的转换状态或多个模型的池化状态进行下一词元预测。在留出文档上，池化五个模

    arXiv:2612.09098v1 Announce Type: cross  Abstract: Do independently trained language models learn a common internal representation of language? Large language models are widely hypothesized to learn a shared geometry of text, and we discover that this property holds for their residual streams. We introduce TransLatent: the first unified coordinate frame for the residual streams of independently trained language models that supports next-token prediction, generalizing across 20 models from 10 families (135M-72B parameters and stream widths of 576-8,192). TransLatent builds a shared coordinate system by fitting $M$ orthogonal maps from normalized token and passage states, compared with $M(M-1)$ maps when each directed pair is fitted independently. We fit the frame on six core models and attach 14 held-out models with one map each. The frame supports next-token prediction from a single model's translated states or the pooled states of multiple models. On held-out documents, pooling five s
    
[^110]: 转移正则化单元注意力：面向文本多步推理的目标条件选择

    Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text

    [https://arxiv.org/abs/2612.07618](https://arxiv.org/abs/2612.07618)

    提出TRUA端到端框架，将文本多步推理中的中间单元选择建模为基于文本单元的目标条件转移分布，并利用有序推理路径或无序证据集进行正则化，以抑制推理捷径、提升可靠的多步推理能力。

    

    超越表面层面的理解，可靠的文本多步推理是高级语言理解的核心：模型必须组合非局部证据才能得出结论。然而，模型可能利用推理捷径，即匹配显著的局部模式，而非选择查询所需的实体、事实、规则或命题。预训练Transformer编码器保留了自然语言输入接口，但基于内容的注意力和最终标签监督会使中间单元选择受到的约束较弱；图系统和证明系统虽然提供了更强的控制，但它们依赖于标准文本任务中并不存在的结构。我们提出了转移正则化单元注意力（TRUA），这是一个端到端框架，它将中间选择建模为基于文本单元之上的目标条件转移分布，并通过有序推理路径或无序证据集在统一目标下进行正则化。我们对该框架进行了实例化……

    arXiv:2612.07618v1 Announce Type: cross  Abstract: Beyond surface-level comprehension, reliable multi-step reasoning over text is central to advanced language understanding: models must compose nonlocal evidence to derive conclusions. Yet models may exploit reasoning shortcuts, matching salient local patterns rather than selecting the entities, facts, rules, or propositions required by a query. Pretrained Transformer encoders preserve the natural-language input interface, but content-based attention and final-label supervision can leave intermediate unit selection weakly constrained; graph and proof systems provide stronger control but require structures absent from standard text tasks. We propose Transition-Regularized Unit Attention (TRUA), an end-to-end framework that models intermediate selection as a goal-conditioned transition distribution over text-grounded units, regularized by ordered reasoning paths or unordered evidence sets under one objective. We instantiate this framework
    
[^111]: Cutivis：面向皮肤病识别与诊断支持的多模态决策模型

    Cutivis: Multimodal Decision Making for Dermatological Disease Recognition and Diagnostic Support

    [https://arxiv.org/abs/2612.05874](https://arxiv.org/abs/2612.05874)

    Cutivis是首个专为皮肤科设计的多模态决策模型，通过对皮肤病照片的封闭式问答在单次前向传播中输出答案及其置信度，在准确率和校准性能上均达到最优。

    

    皮肤病十分常见，患者在决定是否就医之前，往往会自行评估皮肤病变。我们将这一初步评估过程框架化为针对皮肤病照片的一系列封闭式问题，每个问题都需要给出答案以及相应的置信度。在这项工作中，我们提出了Cutivis，这是首个专门面向皮肤科领域的决策模型。该模型是通过在基于Qwen3.8-27B骨干网络构建的决策模型JEV-27B-VL上进一步后训练而获得的。对于用户提交的每个基于图像的查询，Cutivis可在单次因果前向传播中计算出候选答案的概率分布。我们在基于Derm1M数据集构建的六种问题类型上对Cutivis进行了评估：其中三种为多选题格式，三种为是/否格式。大量实验表明，Cutivis在两种格式下均取得了最高的总体准确率，并在所有报告的校准指标上表现出最佳校准性能。此外，在回答（摘要在此处截断）

    arXiv:2612.05874v1 Announce Type: cross  Abstract: Skin diseases are common, and patients often assess skin lesions themselves before deciding whether to seek medical care. We frame this initial assessment as a set of closed-ended questions about a dermatological photograph, each requiring an answer together with an associated confidence. In this work, we present Cutivis, the first decision model specialized for dermatology. It is obtained by further post-training JEV-27B-VL, a decision model built on the Qwen3.8-27B backbone. For each user-submitted image-based query, Cutivis computes a probability distribution over the candidate answers in a single causal forward pass. We evaluate Cutivis on six question types built from Derm1M: three in a multiple-choice format and three in a yes/no format. Extensive experiments demonstrate that our Cutivis achieves the highest overall accuracy in both formats and the best calibration across all reported calibration metrics. Moreover, under an answe
    
[^112]: Optio-Audio-Jev：一个开放的、真正统一的音频决策接口

    Optio-Audio-Jev: An Open, Truly Unified Interface for Audio Decisions

    [https://arxiv.org/abs/2612.04027](https://arxiv.org/abs/2612.04027)

    提出 Optio 统一读取接口，通过在每个选项后附加 [OPT] 标记并将其状态与决策状态匹配来评分，使音频决策模型摆脱固定输出头的选项数量上限限制，实现真正与选项数量无关的统一音频决策接口。

    

    音频模型越来越多地被要求做出决策而非生成文本：这些标签中哪一个适合该音频片段、这是否为同一说话人、这段录音质量如何。诸如 Jev 这样的 System One 模型可以在单次前向传播中以校准概率回答此类问题，答案从类型化的输出头中读取，而 Qwen-Audio-Jev 将这一接口引入了音频领域。这些输出头的大小是固定的：每个选项槽位对应一行权重，且存在硬性上限（Qwen-Audio-Jev 最多 64 个选项，Jev 最多 255 个），并且每种决策类型都有一个独立的输出头。只有当某些训练问题恰好具有相应数量的选项时，该槽位才会被训练，因此一旦问题提供的选项数量超过训练时的数量，准确率就会下降至随机水平，且任何问题的选项数都不能超过该上限。我们提出了 Optio，一种统一的读取方式，其中任何部分都不依赖于选项数量。提示中的每个选项后面都跟有一个 [OPT] 标记，模型通过将该标记的状态与决策状态进行匹配来对其进行评分。

    arXiv:2612.04027v1 Announce Type: cross  Abstract: Audio models are increasingly asked for decisions rather than text: which of these labels fits the clip, is this the same speaker, how good is this recording. System One models such as Jev answer such questions in a single forward pass with calibrated probabilities, read from typed output heads, and Qwen-Audio-Jev brought this interface to audio. These heads are fixed in size: one weight row per option slot up to a hard maximum (64 choices in Qwen-Audio-Jev, 255 in Jev), and a separate head for each decision type. A slot is trained only if some training question has that many options, so accuracy falls towards chance as soon as a question offers more options than training did, and no question can go past the cap. We propose Optio, a unified readout in which nothing depends on the number of options. Each option in the prompt is followed by an [OPT] token, and the model scores it by matching that token's state against the decision state;
    
[^113]: Schema-Mem：面向长期对话知识的结构化动态记忆

    Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge

    [https://arxiv.org/abs/2612.03541](https://arxiv.org/abs/2612.03541)

    提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。

    

    长期对话智能体需要能够从非结构化对话历史中持续获取并维护用户特定知识的记忆系统。现有的LLM记忆方案往往依赖扁平文本存储或粗粒度摘要，存在冗余度高、事实依据薄弱的问题，难以在长期交互中对不断演变的信息进行推理。为解决这一问题，我们提出了Schema-Mem，一个受认知心理学图式理论启发的结构化、可演化的记忆框架，它将对话知识表示为事实级别的图式单元。Schema-Mem通过从每轮对话中提取关键事实、借助混合词汇-语义检索关联相关历史单元，并利用基于LLM的验证机制来精炼记忆以化解冲突并纳入新细节，从而增量式地构建一个相互连通的记忆图。在响应生成阶段，它执行多源检索以提供有事实依据的上下文信息。

    arXiv:2612.03541v1 Announce Type: new  Abstract: Long-term conversational agents require memory systems that continuously acquire and maintain user-specific knowledge from unstructured dialogue histories. Existing LLM memory solutions often rely on flat text storage or coarse summaries, which suffer from redundancy and weak factual grounding, making it difficult to reason over evolving information in long-term interactions. To address this issue, we propose \textit{Schema-Mem}, a structured and evolving memory framework inspired by Schema Theory in cognitive psychology, which represents conversational knowledge as fact-level schema units. Schema-Mem incrementally builds a connected memory graph by extracting key facts from each dialogue turn, linking related historical units through hybrid lexical-semantic search, and refining memory via LLM-based verification to resolve conflicts and incorporate new details. For response generation, it performs multi-source retrieval to provide ground
    
[^114]: Polaris-Mist：基于去掩码双向大语言模型与标点隔离条件随机场的企业级语义脱敏

    Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs

    [https://arxiv.org/abs/2612.00074](https://arxiv.org/abs/2612.00074)

    Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。

    

    在企业工作流程中部署大语言模型（LLM）时，需要在文档跨越组织边界之前对敏感片段进行脱敏处理。现有的去标识化流水线面临尖锐的权衡：规则混合系统（Presidio）和紧凑的词元标注器（Piiranha-v1、GLiNER）会遗漏依赖上下文的商业机密，并对良性的技术标识符（例如公开的 git 提交哈希值和容器镜像摘要）产生误报；而自回归 LLM 则会带来数秒级的推理延迟和输出格式脆弱性。我们提出了 Polaris-Mist，一种仅依赖模型、非自回归的语义脱敏架构，在推理时无需正则表达式或黑名单。Polaris-Mist 通过解除因果注意力掩码并修剪词汇表输出头，将纯自注意力的因果 LLM——或原生长上下文编码器——转换为双向上下文建模器，并配合标点隔离的预分词以及一个约束式的 49 标签 BIOES 线性链条件随机场进行训练……（摘要原文在此处截断）

    arXiv:2612.00074v1 Announce Type: cross  Abstract: Deploying large language models (LLMs) in enterprise workflows requires redacting sensitive spans before documents cross organizational boundaries. Existing de-identification pipelines face a sharp trade-off: rule-hybrid systems (Presidio) and compact token taggers (Piiranha-v1, GLiNER) miss context-dependent trade secrets and trigger false positives on benign technical identifiers (e.g., public git commit SHAs and container digests), whereas autoregressive LLMs incur multi-second latency and schema fragility. We present Polaris-Mist, a non-autoregressive model-only semantic redaction architecture without inference-time regexes or blacklists. Polaris-Mist converts pure self-attention causal LLMs -- or native long-context encoders -- into bidirectional contextualizers by unmasking causal attention and pruning the vocabulary head, paired with punctuation-isolated pre-tokenization and a constrained 49-tag BIOES linear-chain CRF trained un
    
[^115]: 基于共享Token潜变量打破循环Transformer中的KV缓存瓶颈

    Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents

    [https://arxiv.org/abs/2611.39694](https://arxiv.org/abs/2611.39694)

    该论文提出TALA方法，将循环Transformer的KV表示分解为从每个token初始表示导出、跨所有层和递归共享的基础潜变量，以及紧凑的阶段特定潜变量，在提升模型质量的同时显著降低了KV缓存的存储开销。

    

    循环Transformer能够在固定参数量下扩展计算深度，但在标准注意力机制下，其键值（KV）缓存会随递归深度线性增长。由于递归过程处理的是同一序列，其KV表示可能同时编码了共享信息和递归特定信息。通过在预训练期间学习内存共享策略，我们发现，在模拟存储压力下，早期的KV表示被广泛复用，而中间层的表示仍然有用。这一发现促使我们将KV表示分离为一个共享的基础部分和紧凑的阶段特定潜变量。将基础共享扩展到跨物理层不仅提升了模型质量，还减少了KV存储。我们提出了Token锚定潜变量注意力，它从每个token的初始表示中导出单一的基础潜变量，在所有层和递归之间共享，并用紧凑的阶段潜变量加以补充。每个物理层对基础潜变量和当前……

    arXiv:2611.39694v1 Announce Type: new  Abstract: Looped Transformers scale computational depth at a fixed parameter count, yet their key--value (KV) cache grows linearly with recursion depth under standard attention. Because recursions process the same sequence, their KV representations may encode shared and recursion-specific information. By learning memory-sharing policies during pretraining, we find that under simulated storage pressure, early KV representations are broadly reused while intermediate representations remain useful. This motivates separating KV representations into a shared base and compact stage-specific latents. Extending base sharing across physical layers improves model quality while reducing KV storage. We propose Token-Anchored Latent Attention (TALA), which derives a single base latent from each token's initial representation, shares it across all layers and recursions, and complements it with compact stage latents. Each physical layer decodes the base and curre
    
[^116]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^117]: CO-GRAFT：通过角色级策略嫁接归因搜索智能体中强化学习的增益

    CO-GRAFT: Attributing Reinforcement Learning Gains in Search Agents via Role-Level Policy Grafting

    [https://arxiv.org/abs/2611.31185](https://arxiv.org/abs/2611.31185)

    提出CO-GRAFT框架，通过角色级策略嫁接与合作博弈的Shapley值分解，将强化学习为搜索智能体带来的整体准确率提升归因到中间推理、搜索决策、查询生成和答案提取四个功能角色上，并利用Möbius交互项区分角色独立改进与多角色耦合效应。

    

    强化学习（RL）可以将大型语言模型搜索智能体的性能较其强化学习前的初始版本提升多达32个精确匹配（EM）分值，然而整体准确率的提升并不能识别出在训练过程中哪些底层功能能力得到了改善或发生了交互作用。我们提出了CO-GRAFT，这是一个与奖励无关的干预式归因框架，其中经过强化学习训练的智能体与其强化学习前的初始版本在闭环执行和实时检索的条件下联合生成单条轨迹。每个策略控制四个功能角色中互斥的一个子集：中间推理、搜索或回答决策、搜索查询生成以及最终答案提取。在不修改权重或重新训练的情况下评估所有2^4=16种角色分配，这定义了一个合作博弈，其Shapley值将总的强化学习增益分解到各个角色上，而Möbius交互项则区分了单个角色的独立改进与多角色之间的耦合效应。（原文摘要在此处截断）

    arXiv:2611.31185v1 Announce Type: cross  Abstract: Reinforcement learning (RL) improves large language model search agents by up to 32 exact-match (EM) points over their pre-RL initializations, yet overall accuracy gains do not identify which underlying functional capabilities improve or interact during training. We introduce CO-GRAFT, a reward-agnostic interventional attribution framework in which an RL-trained agent and its pre-RL initialization jointly generate a single trajectory under closed-loop execution with live retrieval. Each policy controls a mutually exclusive subset of four functional roles: intermediate reasoning, search-or-answer decision, search query generation, and final answer extraction. Evaluating all 2^4=16 role assignments without modifying weights or retraining defines a cooperative game whose Shapley values decompose the total RL gain across roles, while M"obius interaction terms distinguish standalone role improvements from multi-role coupling. Applying CO-GR
    
[^118]: 无需训练，直接编写：AI智能体将新能力写入语言模型权重

    Don't Train It, Write It: An AI Agent Writes New Capabilities into Language Model Weights

    [https://arxiv.org/abs/2611.28483](https://arxiv.org/abs/2611.28483)

    一个AI智能体通过在现有层中添加门控注意力头和MLP神经元，在完全不进行反向传播或权重训练的情况下，将新能力直接写入语言模型权重，使小模型在六个BBH子任务上的性能大幅超越更大的7B模型，同时严格保持模型原有行为零改变。

    

    我们证明，AI智能体可以通过在预训练语言模型的现有层内部添加带门控的注意力头和MLP神经元，将新能力写入模型，而无需反向传播，也无需根据任务示例的答案拟合任何权重。它仅有50次模型前向传递的预算，且不接触任何验证或测试实例。将针对六个BIG-Bench Hard（BBH）子任务的模块组合进同一模型后，Qwen2.5-1.5B-Instruct的归一化BBH分数从19.95提升至41.05（Qwen2.5-7B-Instruct最高为35.01），Gemma-3-1B-it的分数从10.25提升至32.86。在与未修改模型相同的精度下，两个组合模型在1,023,000个WikiText词元上的下一个词元分布完全不变（KL散度精确为0），在五个其他排行榜测试的15,845个题目上给出相同答案，并在其他18个BBH子任务上获得相同分数。该智能体还实现了精确的20位数乘法，而模型仅需运行最多6次（在未见过的...上达到100.0%——摘要至此截断）

    arXiv:2611.28483v1 Announce Type: cross  Abstract: We show that an AI agent can write new capabilities into a pretrained language model by adding gated attention heads and MLP neurons inside its existing layers, without backpropagation and without fitting any weight to the answers of task examples. It has a budget of 50 model passes and sees no validation or test instance. Composed in one model, its modules for six BIG-Bench Hard (BBH) subtasks raise the normalized BBH score of Qwen2.5-1.5B-Instruct from 19.95 to 41.05 (Qwen2.5-7B-Instruct: at most 35.01) and that of Gemma-3-1B-it from 10.25 to 32.86. Against the unmodified model at the same precision, both composites leave the next-token distribution on 1,023,000 WikiText tokens unchanged (KL exactly 0), give identical answers on 15,845 items of five other Leaderboard tests and identical scores on the other 18 BBH subtasks. The agent also writes exact multiplication up to 20 digits, running the model only up to 6 (100.0% on the absent
    
[^119]: Xing-Audio-NVVASR：扩展与精炼监督以实现语音与非言语发声的联合识别

    Xing-Audio-NVVASR: Scaling and Refining Supervision for Joint Recognition of Speech and Non-Verbal Vocalizations

    [https://arxiv.org/abs/2611.26000](https://arxiv.org/abs/2611.26000)

    该论文提出Xing-Audio-NVVASR，通过渐进式数据挖掘与迭代监督精炼构建了约80万条话语的语料库，训练出17亿参数的端到端模型，实现带行内标签的语音与非言语发声联合识别。

    

    语音与非言语发声（NVVs）的联合识别受到事件丰富训练数据稀缺以及事件标签不准确或缺失的阻碍。我们提出了Xing-Audio-NVVASR，这是一个通过渐进式数据挖掘和迭代监督精炼训练的端到端识别器。在统一的声学标准指导下，两个异构模型对标注进行交叉审计，标记出不一致之处以供教师模型重新标注。为了发现模型之间一致性可能掩盖的共同遗漏，互补的呼吸检测器对整个语料库进行筛选以供人工审核。经人工确认的标签在各轮之间不断积累，并在后续精炼过程中得以保留。经过五轮迭代，我们对来自公共语料库的17万条话语进行了标注精炼，并纳入了63万条挖掘出的话语。所得的约80万条话语语料库被用于训练一个单一的17亿参数模型，该模型以行内标签转录语音，涵盖六类NVV。

    arXiv:2611.26000v1 Announce Type: new  Abstract: Joint recognition of speech and non-verbal vocalizations (NVVs) is hindered by scarce event-rich training data and inaccurate or missing event labels. We present Xing-Audio-NVVASR, an end-to-end recognizer trained through progressive data mining and iterative supervision refinement. Guided by unified acoustic criteria, two heterogeneous models cross-audit annotations, flagging disagreements for teacher reannotation. To uncover shared omissions that model agreement may conceal, complementary breath detectors screen the entire corpus for human review. Human-confirmed labels accumulate across rounds and are preserved during subsequent refinement. Over five rounds, we refine annotations for 170,000 utterances from public corpora and incorporate 630,000 mined utterances. The resulting corpus of approximately 800,000 utterances is used to train a single 1.7B-parameter model that transcribes speech with inline tags for six NVV classes. Across f
    
[^120]: 儿童安全中基于语音的年龄估计的三种隐形失效模式

    Three Invisible Failure Modes in Speech-Based Age Estimation for Child Safety

    [https://arxiv.org/abs/2611.18971](https://arxiv.org/abs/2611.18971)

    该研究评估了三个音频大语言模型从13岁以下儿童语音中估计年龄的能力，发现模型会频繁将儿童误判为成年人，并揭示了包括客户端库静默双重编码导致幻觉性年龄预测、接口被后继版本替换后系统性拒绝回答在内的三种隐形失效模式，凸显了语音年龄识别系统在儿童安全保障中的严重隐患。

    

    人工智能中的儿童安全依赖于对未成年用户的准确识别。年幼的儿童在与人工智能交互时倾向于说话而非打字，因此这种识别在实践中需要从语音中预测年龄。我们通过五项研究、使用两个由13岁以下儿童组成的语音语料库，评估了三个具备音频能力的大语言模型能否从儿童语音中预测其年龄。模型在2.5%至42.5%的音频回复中将儿童判定为13岁以上，且每一个给出回答的模型都将部分5至11岁的儿童判定为超过18岁。在测量这些错误率的过程中，我们发现了三种截然不同的失效模式。一个客户端库静默地对语音样本进行了双重编码，导致其中一个模型将5至10岁的儿童判定为三四十岁，并给出了幻觉性的解释。第二个模型的接口端点被其后继版本取代，该版本几乎拒绝了所有与年龄相关的问题，且从未给出年龄结果。每个模型如此……

    arXiv:2611.18971v1 Announce Type: new  Abstract: Child safety in AI depends on the accurate identification of minor users. Young children tend to talk rather than type when interacting with AI, so in practice this identification requires predicting age from speech. We evaluated whether three audio-capable large language models can predict a child's age from their speech across five studies using two speech corpora of children under the age of 13. Models classified children as over 13 on 2.5% to 42.5% of audio responses, and every model that answered placed some 5- to 11-year-olds over 18. While measuring these rates, we uncovered three distinct failure modes. A client library silently double-encoded speech samples, leading one model to classify children aged 5 to 10 years old as being in their thirties and forties with hallucinated explanations. A second model's endpoint was replaced by a successor that refused nearly every age-related question and never produced an age. Every model so
    
[^121]: 人类与神经网络中的几何式推断与代数式推断

    Geometric and algebraic inference in humans and neural networks

    [https://arxiv.org/abs/2611.00387](https://arxiv.org/abs/2611.00387)

    本文将人类推断策略形式化为“几何式推断”（通过逐步塑造表征几何结构使推断代价低廉）和“代数式推断”（灵活推理上下文中的新颖关系但需付出额外计算成本），并以传递性推断为测试平台，刻画了人类和神经网络中两种策略各自出现的条件。

    

    人类拥有一种非凡的能力，即能够从有限的数据中做出推断。有些推断是基于过往经验凭直觉完成的，而另一些推断则需要基于上下文中提供的新颖信息进行在线推理。在本文中，我们将这两种策略形式化为“几何式推断”和“代数式推断”，并研究它们在人类和神经网络中的计算权衡。几何式策略通过逐步塑造表征几何结构来反映潜在的关关系结构，从而使后续推断的代价变得低廉；而代数式策略能够灵活地关注并推理上下文中给出的新颖关系，但需要在推断时付出额外的计算成本。我们在传递性推断这一在多个物种中被广泛研究的领域中，识别出了这两种策略截然相反的特征，并刻画了各自出现所需的条件。我们的框架预测：当关系较为熟悉时，几何式策略应占主导地位……（原文在此处截断）

    arXiv:2611.00387v1 Announce Type: cross  Abstract: Humans possess a remarkable ability to draw inferences from limited data. While some inferences are made intuitively from past experience, others require online reasoning based on novel information given in context. Here, we formalize these strategies, which we term geometric and algebraic inference, and study their computational tradeoffs in humans and neural networks. The geometric strategy gradually shapes representational geometry to reflect underlying relational structure, making subsequent inference cheap. The algebraic strategy flexibly attends to and reasons over novel relations given in context, but costs additional computation at inference time. We identify opposing signatures of these two strategies in transitive inference, a domain widely studied across species, and characterize the conditions under which each is observed. Our framework predicts that the geometric strategy should be dominant when relations are familiar, whe
    
[^122]: 听得足够即可行动：口语对话系统中的早期工具调用

    Heard Enough to Act: Early Tool Calling in Spoken Dialogue Systems

    [https://arxiv.org/abs/2610.34653](https://arxiv.org/abs/2610.34653)

    本文提出了一个包含26,694个对话（786小时、48个领域）的合成口语对话语料库，用于训练全模态语言模型在用户话轮尚未结束时即判断“何时听得足够”并提前调用工具，从而降低语音代理的响应延迟。

    

    对延迟敏感的语音代理不仅需要知道调用哪个工具，还需要知道何时听到的信息已足够采取行动。即使请求已经可以执行，等待用户话轮完成也会延迟执行。然而，现有的语音代理和口语对话语料库均未定义请求变为可执行的最早时间点。我们引入了一个合成口语对话流水线，提供最早可执行点监督，标记观察到的语音何时能够确定一个工具及其所需参数。通过受控任务生成、语音合成与对齐以及门控标注，我们构建了26,694个对话，总计786小时，涵盖48个领域，且训练集与测试集的参数值互不相交。我们还创建了τ²-bench的音频渲染版本用于外部评估。我们在此语料库上训练了一个全模态语言模型，使其能够进行因果的、分块级别的决策，并生成部分转录文本用于下游任务。

    arXiv:2610.34653v1 Announce Type: new  Abstract: Latency-sensitive spoken agents must know not only which tool to call, but also when they have heard enough to act. Waiting for the turn to complete delays execution even when the request is already actionable. However, neither existing spoken agents nor spoken dialogue corpora define the earliest point at which a request becomes actionable. We introduce a synthetic spoken-dialogue pipeline that provides earliest-actionable-point supervision, marking when the observed speech grounds a tool and its required arguments. Through controlled task generation, speech synthesis and alignment, and gated annotation, we construct 26,694 dialogues totaling 786 hours across 48 domains, with disjoint training and test argument values. We additionally create an audio rendering of $\tau^2$-bench for external evaluation. We train an omni-modal language model on this corpus, enabling causal, chunk-level decisions and partial-transcript generation for downs
    
[^123]: 基于知识图谱的大语言模型答案重排序

    Reranking Answers of Large Language Models with Knowledge Graphs

    [https://arxiv.org/abs/2610.25185](https://arxiv.org/abs/2610.25185)

    该论文提出通过大语言模型推理和实体间最短路径计算从知识图谱中提取相关子图，并利用子图特征构建重排序模型，从候选列表中筛选出大语言模型最可能正确的答案。

    

    在知识图谱数据上回答自然语言问题具有挑战性，因为事实数量庞大，难以处理和导航。解决这一问题的一种潜在方法是使用与查询相关的挖掘子图，尽管这一过程仍然需要提取这些子图。本研究提出了一种解决方案，用于从问答集中提取与实体候选相关的子图，这些子图可以通过大语言模型推理并计算实体之间的最短路径来获得。所提出的方法详细阐述了可以从子图中提取的各种特征，以及用于从候选列表中选择最可能答案的重排序模型。在Wikidata上进行了实验以评估所提方法的有效性，包括枚举可以从挖掘子图中提取的所有主要特征类型，并对属性特征进行了详细分析。

    arXiv:2610.25185v2 Announce Type: replace-cross  Abstract: Answering natural language questions over knowledge graph data is challenging due to the vast number of facts, which can be difficult to process and navigate. One potential solution for this issue is to use mined subgraphs related to the query, although this process still requires extracting these subgraphs. This research presents a solution for extracting subgraphs related to entity candidates from a question-and-answer set, which can be obtained by inferring a large language model by calculating the shortest paths between entities. The proposed approaches detail various features that can be extracted from the subgraphs and reranking models to select the most probable answers from a list of candidates. Experiments were conducted on Wikidata to evaluate the effectiveness of the proposed approaches. This involved enumerating all the main feature types that can be extracted from mined subgraphs and a detailed analysis of the prop
    
[^124]: 在凯伦·布里克森的《七个哥特故事》中检索圣经互文性引用

    Retrieving Biblical Intertextual References in Karen Blixen's Seven Gothic Tales

    [https://arxiv.org/abs/2609.35765](https://arxiv.org/abs/2609.35765)

    本文构建了凯伦·布里克森《七个哥特故事》中189条圣经互文引用的标注基准数据集，并在3万余节丹麦语圣经译文中评估检索方法，发现经语言规范化的BM25是强大的零样本基线。

    

    识别互文性引用是文学研究的核心，但当源材料经过改写、典故、历史语言和翻译的转换时，这一任务在计算上十分困难。我们通过凯伦·布里克森《七个哥特故事》中的圣经互文性来研究这一问题。依托一个评注版的注释内容，我们构建了一个包含189条标注引用的基准数据集，并在历史上合理的丹麦语旧约和新约译本的全部31,170节经文中评估检索效果。我们将TF-IDF和BM25与多语言及丹麦语句子编码器进行比较，考察语言规范化的影响，并使用难负样本和五折交叉验证对丹麦语编码器进行微调。我们分析了在自动推导出的词汇重叠层级（分别代表直接引用、改写和典故）上的性能表现。语言规范化的BM25提供了强大的零样本基线，取得了整体的……

    arXiv:2609.35765v2 Announce Type: replace  Abstract: Identifying intertextual references is central to literary scholarship, but computationally difficult when source material is transformed through paraphrase, allusion, historical language, and translation. We investigate this problem through biblical intertextuality in Karen Blixen's Seven Gothic Tales. Drawing on the commentary to a critical edition, we construct a benchmark of 189 annotated references and evaluate retrieval against all 31,170 verses of historically plausible Danish Old and New Testament translations. We compare TF-IDF and BM25 with multilingual and Danish sentence encoders, examine the effect of linguistic normalization, and fine-tune a Danish encoder using hard negatives and five-fold cross-validation. We analyze performance across automatically derived lexical-overlap strata representing quotations, paraphrases, and allusions. Linguistically normalized BM25 provides a strong zero-shot baseline, attaining an overa
    
[^125]: MUtE：一个用于概念擦除与反事实干预的对偶框架

    MUtE: A Dual Framework for Concept Erasure and Counterfactual Interventions

    [https://arxiv.org/abs/2609.11253](https://arxiv.org/abs/2609.11253)

    本文提出基于概念擦除理论最优边界推导的对偶框架MUtE，其擦除函数可自然诱导确定性反事实映射，并通过在反事实轨迹上施加平移偏置，实现了概念擦除与反事实生成之间的无缝切换，有效提升下游算法公平性。

    

    从表示中擦除特定概念的信息已被证明有助于缓解偏见或解释模型决策。其联合目标是对原始表示进行变换，使目标概念变得不可预测，同时最大限度地保留与概念无关的信息。在这项工作中，我们重新审视了概念擦除的最优边界，推导出一类新颖的擦除函数，该函数可自然地诱导出一个确定性的对偶反事实映射。为弥合理论最优性与实际表示学习之间的差距，我们设计了一种实现方法，在反事实轨迹上施加平移偏置——这一约束与现代语言模型中许多概念在几何上的呈现方式相契合。我们的框架能够在概念擦除与反事实生成之间无缝切换。我们通过实验证明了该方法在改善下游算法公平性方面的有效性。

    arXiv:2609.11253v1 Announce Type: cross  Abstract: Erasing concept-specific information from representations has been proven useful for mitigating bias or interpreting model decisions. The joint objective is to transform the original representations such that the target concept becomes unpredictable, while maximally preserving concept-unrelated information. In this work, we revisit the optimal bounds of concept erasure to derive a novel class of erasure functions that naturally induce a deterministic, dual counterfactual mapping. Bridging the gap between theoretical optimality and practical representation learning, we design an implementation that imposes a translational bias on counterfactual trajectories - a constraint that aligns with how many concepts geometrically manifest in modern language models. Our framework enables seamless navigation between concept erasure and counterfactual generation. We empirically demonstrate its efficacy in improving downstream algorithmic fairness an
    
[^126]: 同样的价值观，不同的语言？从多语言探测到引导大语言模型趋向中国社会价值观

    Same Values, Different Languages? From Multilingual Probing to Steering LLMs Toward Chinese Social Values

    [https://arxiv.org/abs/2609.08515](https://arxiv.org/abs/2609.08515)

    该研究构建了首个多语言中国社会价值观对比探测数据集C-Voices，并提出一种无需微调的价值向量引导方法，用以揭示和纠正大语言模型在不同语言间价值偏好的不一致性。

    

    随着大语言模型日益融入人类社会，使其与多元社会价值观保持一致已成为关键优先事项。然而，大语言模型在不同语言中是否表现出一致的价值偏好仍未得到充分探索，尤其是对于具有文化根基的价值观——它们比以安全为核心的原则更加抽象，也更难进行评估和对齐。我们通过中国社会价值观来研究这一问题，这是一套根植于中国文化的价值体系，涵盖国家、社会和个人三个层面的12个维度。我们构建了C-Voices，这是首个面向中国社会价值观的综合性多语言对比探测数据集，包含六种语言的86,400个基于道德困境的实例，每个实例将一个符合中国社会价值观的行为与一个价值冲突的替代选项配对。基于C-Voices的对比探测，我们进一步提出了一种无需微调的价值向量引导方法，该方法从模型隐藏层中提取价值方向……

    arXiv:2609.08515v1 Announce Type: cross  Abstract: As Large Language Models (LLMs) are increasingly integrated into human society, aligning them with pluralistic social values has become a critical priority. However, whether LLMs exhibit consistent value preferences across languages remains underexplored, particularly for culturally grounded values, which are more abstract and difficult to evaluate and align than safety-centric principles. We investigate this issue through Chinese Social Values (CSV), a value system rooted in Chinese culture and comprising $12$ dimensions across national, societal, and personal levels. We construct C-Voices, the first comprehensive multilingual contrastive probe dataset for CSV, with 86,400 dilemma-based instances in six languages, each pairing a CSV-aligned action with a value-conflicting alternative. Building on the contrastive probes of C-Voices, we then propose a fine-tuning-free value vector steering method that derives value directions from hidde
    
[^127]: AuthBench：一个跨体裁与长度的大规模多语言作者身份表示基准

    AuthBench: A Large-Scale Multilingual Benchmark for Authorship Representation across Genres and Lengths

    [https://arxiv.org/abs/2609.06771](https://arxiv.org/abs/2609.06771)

    本文提出了AuthBench，一个包含428,150篇文档、153,825位作者、覆盖十种语言与多种体裁和长度的大规模多语言作者身份表示基准，支持作者归属与作者身份验证两项任务。

    

    作者身份信号在写作风格承载身份信息的应用场景中至关重要：数字取证、抄袭分析、账号关联、虚假信息调查以及机器生成文本检测。然而，当前的作者身份基准仍然较为分散，通常只覆盖狭窄的语言集合、单一体裁或有限的文档长度范围，这使得难以评估现代表示方法是否真正具备泛化能力。我们提出了AuthBench，一个面向作者身份表示的大规模多语言基准，旨在使这一评估更加广泛、标准化和贴近现实。AuthBench包含由153,825位作者撰写的428,150篇文档，涵盖十种广泛使用的语言、9种主要体裁、66种细粒度体裁以及四个文档长度级别。它支持两项互补的任务：作者归属（formulated as同作者检索）和作者身份验证（formulated as同作者二分类决策）。

    arXiv:2609.06771v1 Announce Type: cross  Abstract: Authorship signals matter in settings where writing style carries identity: digital forensics, plagiarism analysis, account linking, misinformation investigation, and machine-generated text detection. Yet current authorship benchmarks remain fragmented, usually covering only a narrow language set, a single genre, or a limited document-length regime, which makes it difficult to assess whether modern representations truly generalize. We introduce AuthBench, a large-scale multilingual benchmark for authorship representation that is designed to make this evaluation broad, standardized, and realistic. AuthBench contains 428,150 documents written by 153,825 individuals across ten widely used languages, 9 primary genres, 66 fine-grained genres, and four document-length buckets. It supports two complementary tasks: authorship attribution, formulated as same-author retrieval and authorship verification, formulated as same-author binary decision
    
[^128]: 预训练期间的知识获取？大语言模型借助辅助视图学得更好

    Knowledge Acquisition During Pre-training? Large Language Models Learn Better With Auxiliary Views

    [https://arxiv.org/abs/2609.04180](https://arxiv.org/abs/2609.04180)

    研究发现，在预训练中将token预算从文档重复转移到辅助视图（知识的重新表述）能提升大语言模型的学习效果，即使对事实回忆也有效，且不依赖教师模型的强弱。

    

    我们对大语言模型（LLMs）在预训练期间如何获取知识的理解仍存在空白。我们提出假设：辅助视图（auxiliary views），即知识的重新表述，对学习具有因果性的帮助。我们设计了受控实验来隔离验证这一假设。首先，我们确认重复是知识获取的必要条件，并澄清释义改写仅在小批量大小（batch size）时才有所帮助。其次，在保持token预算固定的情况下，将token从文档重复中分配给辅助视图可以提升学习效果——反直觉的是，即使对于事实回忆也是如此。第三，辅助视图的有效性并不取决于生成它的教师模型的强弱。第四，我们识别出两类知识形式——上下文性知识和基础性知识——它们能够在存在先前知识空白的情况下帮助学习。最后，我们通过逐层偏置（layer-wise biases）和压缩（compression）机制，从机理层面考察了这些效应的表现。总之，我们的发现表明辅助表示……

    arXiv:2609.04180v1 Announce Type: cross  Abstract: Gaps remain in our understanding of how large language models (LLMs) acquire knowledge during pre-training. We posit that auxiliary views, reformulations of knowledge, are causally helpful for learning. We design controlled experiments to isolate this. First, we confirm that repetition is necessary for acquisition and clarify that paraphrasing helps only at smaller batch sizes. Second, holding the token budget fixed, allocating tokens from document repetition to auxiliary views improves learning, counterintuitively, even for factual recall. Third, the effectiveness of auxiliary views is not contingent on the strength of the teacher model that generates them. Fourth, we identify forms of knowledge, contextual and foundational, that aid learning in the presence of prior knowledge gaps. Finally, we examine how these effects manifest mechanistically via layer-wise biases and compression. Together, our findings suggest that auxiliary repres
    
[^129]: RATIO：科学文献中跨类型构思操作检索的基准

    RATIO: A Benchmark for Retrieval Across Typed Ideation Operations in Scientific Literature

    [https://arxiv.org/abs/2608.27394](https://arxiv.org/abs/2608.27394)

    RATIO基准首次定义了三种科学构思操作（Address、Broaden、Specify）的检索任务，并利用远距离监督扩展到大规模语料库，为科学文献的灵感检索提供了新范式。

    

    arXiv:2608.27394v1 公告类型：新 摘要：检索到的科学文献可以为人与AI科学家提供灵感。灵感可以采取不同形式：先前的工作可能直接建议如何解决问题，或在不同抽象层次上指出方向——放大到更一般的视角或缩小到具体实现。我们引入RATIO（跨类型构思操作检索），这是一个大规模基准，其中相关性由三种操作定义，我们称之为构思动作：Address检索针对所提出问题的潜在方法，Broaden检索更一般的表述，Specify检索具体实例。RATIO是通过一种通用方法从CS文献中数百万篇全文科学论文构建而成，该方法将话语标记远距离监督——先前仅用于分类——扩展到语料库级检索，并结合了广泛的LLM和人工审核。实验表明，操作-

    arXiv:2608.27394v1 Announce Type: new  Abstract: Retrieved scientific literature can serve as inspiration for both human and AI scientists. Inspiration can take different forms: prior work may directly suggest how to address a problem, or surface directions at different levels of abstraction - zooming out to a more general view or zooming in to a concrete realization. We introduce RATIO (Retrieval Across Typed Ideation Operations), a large-scale benchmark in which relevance is defined by three operations which we name ideation moves: Address retrieves potential approaches for stated problems, Broaden retrieves more general formulations, and Specify retrieves concrete instantiations. RATIO is constructed from millions of full-text scientific papers across CS literature via a general recipe that extends discourse-marker distant supervision - previously used only for classification - to corpus-scale retrieval, combined with extensive LLM and human vetting. Experiments show that operation-
    
[^130]: 指令质量至关重要：优化指令以促进有效的偏好学习

    Instruction Quality Matters: Refining Instructions for Effective Preference Learning

    [https://arxiv.org/abs/2608.26779](https://arxiv.org/abs/2608.26779)

    本文提出指令质量是偏好学习的隐藏瓶颈，并引入指令优化流程，通过选择弱指令和基于评分标准的LLM反馈修订，有效提升偏好数据质量，从而在离线和在线设置中显著改善模型对齐性能。

    

    arXiv:2608.26779v1 公告类型：新 摘要：偏好学习利用响应配对来优化模型，然而这些配对的信息量从根本上受到生成它们的指令的影响。我们识别出指令质量是偏好学习中的一个隐藏瓶颈：低质量或模糊的指令限制了响应质量的分布，从而削弱了强选择响应并减弱了偏好信号。通过最佳和最差N项分析，我们表明指令质量同时限制了采样响应质量的上限和下限。基于这一观察，我们引入了一个指令优化流程，该流程利用奖励信号选择弱指令，并通过基于评分标准的LLM反馈对其进行修订，从而在不丢弃样本的情况下改进偏好数据。在离线和在线偏好学习设置中，对多个模型和基准的实验表明，与原始数据和替代数据相比，对齐性能得到了广泛提升。

    arXiv:2608.26779v1 Announce Type: new  Abstract: Preference learning optimizes models using response pairs, yet the informativeness of these pairs is fundamentally shaped by the instructions from which they are generated. We identify instruction quality as a hidden bottleneck in preference learning: low-quality or ambiguous instructions restrict the response-quality distribution, limiting strong chosen responses and weakening preference signals. Through Best- and Worst-of-N analyses, we show that instruction quality constrains both the ceiling and floor of sampled response quality. Motivated by this observation, we introduce an instruction-refinement pipeline that selects weak instructions using reward signals and revises them with rubric-guided LLM feedback, improving preference data without discarding examples. Across offline and online preference learning settings, experiments on multiple models and benchmarks show broad alignment improvements over original data and alternative data
    
[^131]: 意图胜于言辞：超越响应模仿的可控用户模拟

    Intent Speaks Louder: Controllable User Simulation Beyond Response Imitation

    [https://arxiv.org/abs/2608.09420](https://arxiv.org/abs/2608.09420)

    提出 UserIDA 框架，将用户模拟中的局部交互意图作为显式逐轮指令与语言表达解耦，通过六分类意图接口、指令条件生成和意图校准的强化学习策略优化，实现了超越单纯响应模仿的可控用户模拟。

    

    用户模拟器被广泛用作训练和评估交互式助手的可扩展环境。生成下一轮用户话语本质上是一个一对多的问题：相同的用户画像和对话上下文可能支持多种合理的后续表达，而这些表达对应着不同的局部交互意图。因此，一个流畅的回复可能通过不当的意图推进对话，例如选择接受而非修复错误。我们的核心洞察是：可控的用户模拟应当将“下一轮用户话语应实现哪种局部交互意图”与“该意图如何在语言中表达”分离开来。我们提出了 UserIDA（用户意图-指令对齐），它将交互意图作为显式的逐轮指令暴露出来。UIDA 定义了一个六分类的意图接口，通过监督微调学习基于指令条件的生成，并在基于分组的强化学习过程中使用意图校准的策略优化。

    arXiv:2608.09420v2 Announce Type: replace  Abstract: User simulators are widely used as scalable environments for training and evaluating interactive assistants. Generating the next user turn is inherently one-to-many: the same profile and dialogue context may support multiple plausible continuations with different local interaction intents. A fluent response may therefore advance the dialogue through an inappropriate intent, such as acceptance rather than repair. Our key insight is that controllable user simulation should separate which local interaction intent the next user turn should realize from how that intent is expressed in language. We introduce UserIDA (User Intent-Directive Alignment), which exposes interaction intent as an explicit per-turn directive. UserIDA defines a six-way intent interface, learns directive-conditioned generation through supervised fine-tuning, and uses intent-calibrated policy optimization during group-based reinforcement learning. The reward preserves
    
[^132]: BridgeAlign：为人文与社会科学架起偏好对齐的桥梁

    BridgeAlign: Bridging Preference Alignment for Humanities and Social Sciences

    [https://arxiv.org/abs/2607.27366](https://arxiv.org/abs/2607.27366)

    BridgeAlign是首个面向广泛人文与社会科学学科的偏好对齐流程，通过种子策展、基于角色的偏好数据合成和质量规范引导的偏好优化，解决了开放式任务中质量判断的难题。

    

    arXiv:2607.27366v2 公告类型：替换版 摘要：尽管大语言模型（LLMs）的数据合成技术已广泛应用，但其主要针对可验证答案的领域，忽视了开放式的人文与社会科学（HSS），在这些领域中，细微的质量判断比客观正确性更为重要。这使得偏好对齐成为广泛HSS任务的自然范式。然而，现有方法要么成本高昂，要么不适合广泛的HSS学科。因此，我们提出BridgeAlign，这是首批面向广泛HSS学科的偏好对齐流程之一，包含三个阶段：i）种子策展：通过基于启发式/LLM的过滤和文本细化，从网络语料库中策展HSS种子文档；ii）偏好数据合成：通过基于角色的指令反转和问答一致性检查生成偏好三元组；iii）偏好优化：超越简单的“人类对模型”启发式方法，首先将偏好建立在HSS质量规范上，然后生成过渡性响应。

    arXiv:2607.27366v2 Announce Type: replace  Abstract: While data synthesis for large language models (LLMs) is prevalent, it primarily targets domains with verifiable answers, overlooking open-ended humanities and social sciences (HSS), where nuanced quality judgments matter more than objective correctness. This makes preference alignment a natural paradigm for broad HSS tasks. Yet existing methods are either costly or not tailored to broad HSS disciplines. We thus propose BridgeAlign, among the first preference-alignment pipelines for broad HSS disciplines, with three phases: i) Seed Curation: curating HSS seed documents from web corpora via heuristic/LLM-based filtering and text refinement; ii) Preference Data Synthesis: generating preference triplets via persona-based instruction inversion with Q&A consistency checks; iii) Preference Optimization: moving beyond naive human-vs-model heuristics by first grounding preferences in HSS quality rubric, then generating transitional responses
    
[^133]: 宪法中期训练：内容存在性驱动对齐收益

    Constitutional Midtraining: Content Presence Drives Alignment Gains

    [https://arxiv.org/abs/2607.26654](https://arxiv.org/abs/2607.26654)

    本文提出宪法中期训练方法，通过在中期训练中插入宪法内容，显著提升了对齐的泛化能力和持久性，尤其在勒索等压力场景下优于后期训练。

    

    arXiv:2607.26654v3 公告类型：替换交叉 摘要：后期训练的对齐往往是浅层的，在微调下容易退化。目前尚未测试宪法中期训练干预措施在完全隔离后期训练的情况下，能否产生持久的对齐效果。我们基于Anthropic的宪法构建了一个3.94亿词元的宪法语料库，并在120B规模下应用宪法中期训练，将基于原则、价值观的内容插入中期训练中。采用2x2设计（课程排序x审慎推理）产生了四种宪法中期训练条件，外加一个对照组，并在自生成和既有基准上评估，包括压力下的对齐、价值冲突解决、勒索和突发性错位。所有模型在三个阶段进行评估：中期训练后、监督微调后和良性微调后。宪法中期训练的模型在对齐泛化和持久性方面优于对照组，尤其在勒索场景中表现突出。

    arXiv:2607.26654v3 Announce Type: replace-cross  Abstract: Post-training alignment is often shallow, eroding under fine-tuning. It remains untested as to whether constitutional midtraining interventions can produce durable alignment when cleanly isolated from post-training. We build a 394M-token constitutional corpus from Anthropic's Constitution and apply constitutional midtraining at 120B scale, where principled, values-based content is inserted into midtraining. A 2x2 design (curriculum ordering x deliberative reasoning) was used to produce four constitutionally midtrained conditions, plus a control, which were evaluated on self-generated and established benchmarks including alignment under pressure, value conflict resolution, blackmail, and emergent misalignment. All models were evaluated across three stages: post-midtraining, post-SFT, and post-benign fine-tuning. Constitutionally midtrained models outperformed the control on alignment generalization and durability, notably on bla
    
[^134]: 聚类、路由、升级：面向成本感知大语言模型服务的级联框架

    Cluster, Route, Escalate: Cascaded Framework for Cost-Aware LLM Serving

    [https://arxiv.org/abs/2606.27457](https://arxiv.org/abs/2606.27457)

    提出了CRE-Router两阶段级联框架，在延迟预算约束下先通过聚类将查询路由到成本最优的模型，再通过质量估计将不合格答案升级到更强的模型，从而在大语言模型服务中兼顾准确率与计算成本。

    

    在本地部署开放权重语言模型需要在准确性与计算成本之间进行权衡。托管不同规模的模型可以让简单查询由小型高效模型处理，而困难查询则由大型模型处理。我们提出了CRE-Router（聚类、路由、升级），这是一种两阶段方法，用于决定由哪个模型来回答每个查询。它首先对查询进行聚类，并将每个聚类路由到在错误与成本之间实现最佳权衡的模型，同时遵守每输出标记时间（TPOT）或每请求端到端延迟（E2EL）的预算约束。随后，系统要么接受该答案，要么在质量估计器拒绝该答案时，将查询升级到强大的模型。路由在生成之前做出决策，因此困难查询可以直接发送给强大的模型；升级则在生成之后做出决策，因此可以捕获路由无法预测的错误。除任务正确性标签外，它不需要任何其他标注。我们在TeleMath、TeleQnA和AIME数据集上对CRE-Router进行了评估。

    arXiv:2606.27457v2 Announce Type: replace-cross  Abstract: Serving open-weight language models on premises forces a trade-off between accuracy and computational cost. Hosting models of different sizes lets easy queries go to a small, efficient model and hard ones to a large model. We present CRE-Router (Cluster, Route, Escalate), a two-stage method that decides which of these models answers each query. It clusters queries and routes each cluster to the model that best trades error against cost, under a budget on the time per output token (TPOT) or the end-to-end latency per request (E2EL). It then either accepts the answer or, when a quality estimator rejects it, escalates the query to the strong model. Routing decides before generation, so a hard query goes straight to the strong model; escalation decides after, so it can catch the errors routing cannot predict. It needs no annotation beyond task-correctness labels. We evaluate CRE-Router on TeleMath, TeleQnA and AIME, with pools of t
    
[^135]: 迈向可解释的裁量差异：通过门控多任务学习量化司法自由裁量权

    Towards Explainable Adjudicative Variance: Quantifying Judicial Discretion via Gated Multi-Task Learning

    [https://arxiv.org/abs/2606.27069](https://arxiv.org/abs/2606.27069)

    提出了一种法官感知的门控多任务学习架构，通过细粒度结果分类和动态门控机制，有效分离案件事实与司法自由裁量权，显著提升法律结果预测的可解释性和准确性。

    

    法律结果预测必须将客观案件事实与裁判背景区分开来。基于案情的裁决依赖于事实证据，而程序性处理则可能取决于司法自由裁量权。我们提出了一种法官感知的门控多任务学习架构，明确建模了这一区别。我们引入了一个细粒度的结果分类法来监督编码器，强制执行一种结构正则化，从而分离出不同的语义路径。这种精细化的法律课程使我们的门控融合机制能够动态调整对法官身份的依赖。我们在13,937份英国就业法庭判决上评估了该方法。我们将我们的设计与基于Gemma-4 26B-A4B骨干网络的监督微调（SFT）进行了基准对比，其中法官身份和分类法作为提示令牌或自回归输出目标注入。当通过单一自回归通道强制组合时，这两个上下文信号只能产生微弱的协同效应。相比之下，我们的方法显著提升了预测性能，并提供了关于法官自由裁量权如何影响判决的可解释性见解。

    arXiv:2606.27069v1 Announce Type: new  Abstract: Legal outcome prediction must disentangle objective case facts from adjudicative context. Merit-based rulings rely on factual evidence while technical disposals may hinge on judicial discretion. We propose a Judge-Aware Gated Multi-Task Learning architecture that explicitly models this distinction. We introduce a fine-grained outcome taxonomy to supervise the encoder, enforcing a structural regularization that disentangles distinct semantic pathways. This granular legal curriculum enables our Gated Fusion mechanism to dynamically modulate reliance on judge identity. We evaluate our approach on 13,937 UK Employment Tribunal decisions. We benchmark our design against supervised fine-tuning (SFT) of a Gemma-4 26B-A4B backbone, in which judge identity and the taxonomy are injected as prompt tokens or autoregressive output targets. The two contextual signals compose only weakly when forced through a single autoregressive channel. In contrast,
    
[^136]: 双路径视觉令牌路由：在多模态解码器中解耦视觉与文本处理深度

    Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders

    [https://arxiv.org/abs/2606.09131](https://arxiv.org/abs/2606.09131)

    提出DPVR-LF双路径架构，将多模态解码器中视觉令牌与文本令牌的处理深度解耦，在保持性能几乎不变的前提下将计算量降低约29%-31%。

    

    视觉令牌和文本令牌在多模态解码器中扮演着不同的角色，但通常却要经过相同数量的层。我们提出了带后期融合的双路径视觉令牌路由（DPVR-LF），这是一种固定的、依赖模态的架构，将视觉与文本的处理深度分离开来。一个共享的多模态前缀分别为视觉分支和纯文本的中间堆叠提供输入，两条数据流在解码器的最后几层重新汇合。这种结构在融合接口处保留了所有图像位置，并保留了文本处理的全部深度。通过撤出、冻结状态和恒等融合等对照实验，比较了视觉深度、后期接入和分支自适应的不同选择。在LLaVA-1.5-7B上，无需训练的第20层撤出方法获得了POPE 85.46%和SEED-image 65.45%的成绩，而第18层的恒等融合方法获得了85.43%和65.44%。在576个图像令牌和128个文本令牌的设置下，两种方法的计算量（FLOPs）分别减少了29.0%和31.4%；单块LF架构则实现了29.0%的减少。

    arXiv:2606.09131v2 Announce Type: replace  Abstract: Visual tokens and text tokens serve different roles in multimodal decoders, yet commonly traverse the same number of layers. We introduce Dual-Path Vision Token Routing with Late Fusion (DPVR-LF), a fixed modality-dependent architecture that separates visual and textual depth. A shared multimodal prefix feeds a visual branch and a text-only middle stack; the streams reunite in the final decoder layers. This structure retains all image positions at the fusion interface and the full depth of text processing. Withdrawal, frozen-state and identity-fusion controls compare choices of visual depth, late access and branch adaptation. On LLaVA-1.5-7B, training-free withdrawal at layer 20 obtains POPE 85.46% and SEED-image 65.45%, while identity fusion at layer 18 obtains 85.43% and 65.44%. At 576 image and 128 text tokens, their counted FLOPs reductions are 29.0% and 31.4%, respectively; the one-block LF architecture gives a 29.0% reduction. 
    
[^137]: 通过神经元层面的干预引导语言模型生成性别化与性别中立的文本

    Steering Gendered and Gender-Neutral Generation in Language Models Through Neuron-Level Interventions

    [https://arxiv.org/abs/2605.30717](https://arxiv.org/abs/2605.30717)

    该研究首次系统识别了语言模型中与女性化、男性化和性别中立三类语言分别强关联的特异性神经元，构建了两个三类别性别标注数据集，并提出排他性分数验证了通过神经元层面干预可引导模型生成目标性别类别的文本。

    

    语言模型（LM）在给定中性提示的情况下也可能产生带有性别色彩的语言和刻板印象。先前关于语言模型性别偏见的研究大多将性别视为二元对立（女性化 vs. 男性化），较少关注性别中立的表达形式，例如 they/them 代词或中性表述的职业名称。此外，性别在语言模型内部究竟在何处编码仍不清楚，性别中立语言是否拥有自身的表征，而不仅仅是性别信号缺失的反映，这一问题同样悬而未决。在本工作中，我们研究了三类性别特异性神经元：女性化、男性化和性别中立，并构建了两个数据集（GCGender 和 InclusiveGender），其中包含跨三个性别类别进行标注的受控句子。我们识别出与每个性别类别强相关的神经元，并引入排他性分数，通过评估这些神经元将句子改写引导至目标性别类别的能力来验证所识别出的神经元。

    arXiv:2605.30717v2 Announce Type: replace  Abstract: Language models (LMs) can produce gendered language and stereotypes even when given neutral prompts. Much of the prior work on gender bias in LMs considers gender as binary (feminine vs. masculine), with less attention to gender-neutral forms such as they/them pronouns or neutrally phrased job titles. It also remains unclear where gender is encoded inside LMs, and whether gender-neutral language has a representation of its own rather than simply reflecting the absence of gendered signals. In this work, we study gender-specific neurons across three categories: feminine, masculine, and gender-neutral, and curate two datasets (GCGender and InclusiveGender) of controlled sentences labeled across all three gender categories. We identify neurons that are strongly tied to each gender category and introduce an exclusivity score to validate the identified neurons by assessing their ability to steer sentence rewriting toward a target gender ca
    
[^138]: 学习将大语言模型的软提示翻译为硬提示

    Learning to Translate from Soft to Hard LLM Prompts

    [https://arxiv.org/abs/2605.27642](https://arxiv.org/abs/2605.27642)

    该论文提出了一个翻译模型，能够将软提示的学习嵌入转化为流畅的自然语言描述，这些描述作为独立提示使用时超越基线并保留原始软提示约32%的性能，为提示可解释性研究开辟了新途径。

    

    软提示（soft prompting），也称为连续提示（continuous prompting），是一种将大语言模型（LLM）调优至特定任务的参数高效方法。与其他机器学习技术一样，其参数中编码了某种隐藏的执行过程：我们是否有可能训练一个模型来解码这一过程——将原始参数“翻译”成自然语言？在这项工作中，我们提出了一个有前景的概念验证：一个能够将软提示学习到的嵌入向量转化为流畅自然语言描述的翻译模型。我们证明，这些语言化描述在作为独立提示用于推理时超越了基线方法，这表明它们并非仅仅是听起来合理的描述，而是真正与任务相关的。平均而言，语言化描述保留了原始软提示约32%的性能，这一比例虽不高但意义重大。我们进一步展望了未来方向，探讨该方法如何应用于可解释性研究或推理，甚至可能扩展到其他机器学习技术。

    arXiv:2605.27642v3 Announce Type: replace  Abstract: Soft prompting, also known as continuous prompting, is a parameter-efficient method for tuning LLMs to specific tasks. Like other machine learning techniques, its parameters encode some hidden procedure: is it possible to train a model to decode this procedure---to "translate" raw parameters into natural language? In this work, we present a promising proof-of-concept: a translator model capable of verbalizing a soft prompt's learned embeddings into fluent natural language descriptions. We show that these verbalizations, when used as standalone prompts for inference surpass baselines, suggesting that they are not just plausible-sounding descriptions, but genuinely relevant to the task. On average, verbalizations retain a modest but significant 32\% of the original soft prompt's performance. We speculate on future directions for how this could be used for interpretability or inference or perhaps even extended to other ML techniques.
    
[^139]: DiLaDiff：面向语言建模的蒸馏潜在增强扩散模型

    DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling

    [https://arxiv.org/abs/2605.23605](https://arxiv.org/abs/2605.23605)

    DiLaDiff通过引入具备语义能力的连续潜在空间、潜在扩散先验和一致性蒸馏三个组件，在不牺牲采样质量的前提下显著加速了扩散语言模型的推理。

    

    扩散语言模型本质上无法捕捉解码token之间的相关性，这导致采样质量与吞吐量之间存在严峻的权衡。为解决这一问题，我们提出了DiLaDiff，一种掩码扩散语言模型的变体，包含三个组件：(1) 具有语义能力的连续潜在空间，通过从现有掩码扩散语言模型微调得到的自编码器学习获得；(2) 学习编码器分布先验的潜在扩散模型；(3) 将学到的先验蒸馏为少步潜在生成模型的一致性模型。我们表明，即使不进行蒸馏，我们的潜在引导扩散模型也优于掩码扩散基线，同时显著加速了推理。一致性蒸馏进一步降低了连续扩散的计算开销，使得与离散解码相比，潜在变量的生成时间几乎可以忽略不计。

    arXiv:2605.23605v2 Announce Type: replace-cross  Abstract: Diffusion language models intrinsically fail to capture correlations between decoded tokens, which leads to a harsh trade-off between sampling quality and throughput. To solve this issue, we propose DiLaDiff, a variant of masked diffusion language models with three components: (1) a continuous latent space with semantic capabilities, learned by an auto-encoder fine-tuned from an existing masked diffusion language model; (2) a latent diffusion model learning the prior over the encoder distribution; (3) a consistency model distilling the learned prior into a few-step latent generative model. We show that, even without distillation, our latent-guided diffusion model outperforms the masked diffusion baseline while significantly accelerating inference. Consistency distillation further lowers the computational overhead of continuous diffusion, such that the latent is generated in negligible time compared to discrete decoding.
    
[^140]: CITA：通过隐式增强与混淆改写构建的中文隐式毒性攻击基准

    CITA: A Chinese Implicit Toxicity Attack Benchmark via Implicit Enhancement and Obfuscation Rewriting

    [https://arxiv.org/abs/2605.22258](https://arxiv.org/abs/2605.22258)

    本文提出中文隐式毒性攻击基准CITA，通过有害意图学习、隐式毒性增强和混淆变体改写三种数据构建方法生成兼具语义隐含与表面混淆的毒性样本，在七个检测器上取得69.48%的平均攻击成功率，为中文毒性评估提供了更具挑战性的基准。

    

    大型语言模型（LLM）需要超越显式措辞的稳健毒性评估。这一挑战在中文领域仍待深入探索，因为中文中的毒性意图可能将语义间接性与表面混淆相结合。我们提出了中文隐式毒性攻击（CITA）基准，这是一个通过三种受控数据构建程序构建的合成攻击数据集：(i) 有害意图学习，(ii) 隐式毒性增强，以及 (iii) 混淆变体改写。这些程序生成了具有挑战性的毒性样本，涵盖语义隐含性和多样化的中文特有表面变体。在七个商业、闭源和开源检测器上，CITA 在独立验证的有毒样本上实现了平均 69.48% 的攻击成功率（ASR），提供了比现有中文毒性基准更具挑战性的评估集。人工评估证实，生成的样本保留了危害性。

    arXiv:2605.22258v2 Announce Type: replace  Abstract: Large language models (LLMs) require robust toxicity evaluation beyond explicit wording. This challenge remains underexplored in Chinese, where toxic intent can combine semantic indirectness with surface obfuscation. We introduce the Chinese Implicit Toxicity Attack (CITA) benchmark, a synthetic attack dataset constructed through three controlled data construction procedures: (i) Harmful Intent Learning, (ii) Implicit Toxicity Enhancement, and (iii) Obfuscation Variant Rewriting. These procedures generate challenging toxic samples that cover semantic implicitness and diverse Chinese-specific surface variants. Across seven commercial, closed-source, and open-source detectors, CITA achieves an average attack success rate (ASR) of 69.48% on independently verified toxic samples, providing a more challenging evaluation set than existing Chinese toxicity benchmarks. Human evaluation confirms that the generated samples preserve harmfulness 
    
[^141]: AI智能体如何花你的钱？分析与预测智能体编程任务中的Token消耗

    How Do AI Agents Spend Your Money? Analyzing and Predicting Token Consumption in Agentic Coding Tasks

    [https://arxiv.org/abs/2604.22750](https://arxiv.org/abs/2604.22750)

    本文首次系统研究了智能体编程任务中的token消耗模式，发现智能体任务消耗的token比代码推理和对话任务高出1000倍且以输入token为主要成本来源、使用量波动极大，并进一步评估了大模型在任务执行前预测自身token成本的能力。

    

    AI智能体在复杂人类工作流程中的广泛部署正在推动LLM token消耗的快速增长。当智能体被部署在需要大量token的任务上时，自然会引出三个问题：（1）AI智能体把token花在了哪里？（2）哪些模型更具token效率？（3）智能体能否在任务执行前预测自己的token用量？本文首次对智能体编程任务中的token消耗模式进行了系统性研究。我们分析了八个前沿LLM在SWE-bench Verified上的运行轨迹，并评估了各模型在任务执行前预测自身token成本的能力。我们发现：（1）智能体任务的token消耗格外昂贵，比代码推理和代码对话任务高出1000倍，且整体成本主要由输入token而非输出token驱动；（2）token使用量高度可变且本质上具有随机性：同一任务的多次运行在总token消耗上可相差高达30倍。

    arXiv:2604.22750v3 Announce Type: replace-cross  Abstract: The wide adoption of AI agents in complex human workflows is driving rapid growth in LLM token consumption. When agents are deployed on tasks that require a significant amount of tokens, three questions naturally arise: (1) Where do AI agents spend the tokens? (2) Which models are more token-efficient? and (3) Can agents predict their token usage before task execution? In this paper, we present the first systematic study of token consumption patterns in agentic coding tasks. We analyze trajectories from eight frontier LLMs on SWE-bench Verified and evaluate models' ability to predict their own token costs before task execution. We find that: (1) agentic tasks are uniquely expensive, consuming 1000x more tokens than code reasoning and code chat, with input tokens rather than output tokens driving the overall cost; (2) token usage is highly variable and inherently stochastic: runs on the same task can differ by up to 30x in total
    
[^142]: 温度控制的裁决聚合：无需重新评判即可调整基于LLM的忠实度评估严格程度

    Temperature-Controlled Verdict Aggregation: Adjusting the Strictness of LLM-Based Faithfulness Evaluation without Re-Judging

    [https://arxiv.org/abs/2604.08595](https://arxiv.org/abs/2604.08595)

    提出温度控制的裁决聚合方法（TCVA），通过温度参数设置广义幂均值的指数，无需额外LLM调用即可灵活调节基于LLM的忠实度评估的严格程度。

    

    以大语言模型（LLM）作为裁判的声明级评估是衡量生成答案是否忠实于其来源的主流方法。现有方法使用固定规则聚合每条声明的裁决，因此同一个评估器对医疗助手和日常聊天机器人的严格程度完全相同。我们研究了温度控制的裁决聚合（TCVA）：将五级量表上的逐条陈述裁决通过广义幂均值进行聚合，其指数由温度参数 $T \in [0.1, 1.0]$ 设定；改变 $T$ 无需任何额外的 LLM 调用。我们使用五个裁判模型在 SummEval 以及 HaluBench 的 PubMedQA、RAGTruth 和 FinanceBench 子集上评估了 TCVA。对于每个裁判模型，均有三个发现成立。首先，$T$ 无法提升排序质量（在 SummEval 上 Spearman's $\rho$ 保持在 0.64 至 0.71 之间）。其次，$T$ 会移动接受/拒绝的工作点，且该效应随陈述数量的增加而增强：

    arXiv:2604.08595v2 Announce Type: replace-cross  Abstract: Claim-level evaluation with a large language model (LLM) as judge is the dominant way to measure whether a generated answer is faithful to its source. Existing methods aggregate the per-claim verdicts with a fixed rule, so the same evaluator is equally strict for a medical assistant and for a casual chatbot. We study Temperature-Controlled Verdict Aggregation (TCVA): per-statement verdicts on a five-level scale are aggregated with a generalized power mean whose exponent is set by a temperature parameter $T \in [0.1, 1.0]$; changing $T$ requires no further LLM calls. We evaluate TCVA with five judge models on SummEval and on the PubMedQA, RAGTruth and FinanceBench subsets of HaluBench. Three findings hold for every judge. First, $T$ does not improve ranking quality (Spearman's $\rho$ stays between 0.64 and 0.71 on SummEval). Second, $T$ moves the accept/reject operating point, and the effect grows with the number of statements: 
    
[^143]: LLM骨干中的听觉知识如何塑造音频语言模型：一项整体性评估

    How Auditory Knowledge in LLM Backbones Shapes Audio Language Models: A Holistic Evaluation

    [https://arxiv.org/abs/2603.19195](https://arxiv.org/abs/2603.19195)

    该研究系统评估了12个开源LLM骨干的听觉知识，发现纯文本预训练所获得的听觉知识差异显著且与其微调后音频语言模型的下游性能强相关，可作为选择音频模型骨干的轻量级预测指标。

    

    大语言模型（LLM）已被广泛用作大型音频语言模型（LALM）的知识骨干，然而它们通过纯文本预训练究竟编码了多少听觉知识，以及这对下游性能有何影响，仍不清楚。我们开展了一项系统性研究，比较了来自四个家族、参数量跨度4B-14B的12个开源权重LLM，在三种互补设置下进行评估：（1）在AKB-2000上进行直接探测，这是一个涵盖六个领域、包含2000道题目的听觉知识探针；（2）级联评估，即LLM基于字幕文本进行推理；（3）音频基础评估，即将每个LLM与音频编码器结合微调为LALM。我们的发现表明，听觉知识在不同模型家族间差异显著：仅骨干网络的选择就会带来超过10%的绝对性能差异，且纯文本得分与音频基础性能高度相关（r=0.71-0.82），这使得纯文本探测成为一种轻量级的预（估工具）。

    arXiv:2603.19195v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have been widely used as knowledge backbones of Large Audio Language Models (LALMs), yet how much auditory knowledge they encode through text-only pretraining and how this affects downstream performance remains unclear. We present a systematic study comparing 12 open-weight LLMs from four families spanning 4B-14B parameters under three complementary settings: (1) direct probing on AKB-2000, a 2,000-question auditory knowledge probe spanning six domains; (2) cascade evaluation, where LLMs reason over captioned text; and (3) audio-grounded evaluation, where each LLM is fine-tuned into a LALM with an audio encoder. Our findings reveal that auditory knowledge varies substantially across families: the choice of backbone alone yields over 10% absolute performance difference, and text-only scores are strongly correlated with audio-grounded performance (r=0.71-0.82), making text-only probes a lightweight pr
    
[^144]: 六个前沿大模型的基准污染、表面模式依赖与行为记忆化

    Benchmark Contamination, Surface-Pattern Reliance, and Behavioral Memorization Across Six Frontier Models

    [https://arxiv.org/abs/2603.16197](https://arxiv.org/abs/2603.16197)

    本文对六个前沿大语言模型开展了严格的多方法基准污染审计，发现13.8%的MMLU题目连同答案公开存在于网络中，由此估计可带来+0.030至+0.054的准确率虚增，揭示了公开基准可能夸大了模型的真实能力。

    

    公开排行榜日益显示，大型语言模型（LLM）在涵盖学术知识、法律和编程的基准测试上已超越人类专家。然而，大多数基准测试是完全公开的，其题目在互联网上被广泛传播复制，这造成了模型可能恰好在这些评估数据上进行过训练的系统性风险。我们对六个LLM（GPT-4o、GPT-4o-mini、DeepSeek-R1、DeepSeek-V3、Llama-3.3-70B和Qwen3-235B）通过公开API开展了严格的多方法污染审计。实验1对覆盖全部57个学科的513道MMLU题目应用了词汇污染检测流程，发现13.8%的题目连同答案出现在开放网络上（STEM学科为18.1%；哲学学科高达66.7%），这衡量了题目的公开暴露程度，估计由此带来的性能提升为+0.030至+0.054个准确率点。实验2对六个学科的588道题目应用了改写与间接引用诊断方法，发现准确率出现下降……

    arXiv:2603.16197v2 Announce Type: replace  Abstract: Public leaderboards increasingly suggest that large language models (LLMs) surpass human experts on benchmarks spanning academic knowledge, law, and programming. Yet most benchmarks are fully public, their questions widely mirrored across the internet, creating systematic risk that models were trained on the very evaluation data. We present a rigorous multi-method contamination audit of six LLMs (GPT-4o, GPT-4o-mini, DeepSeek-R1, DeepSeek-V3, Llama-3.3-70B, and Qwen3-235B) conducted with public APIs. Experiment 1 applies a lexical contamination pipeline to 513 MMLU questions across all 57 subjects, finding that 13.8% of items appear on the open web with their answers (18.1% in STEM; up to 66.7% in Philosophy), a measure of public exposure, with estimated performance gains of +0.030 to +0.054 accuracy points. Experiment 2 applies a paraphrase and indirect-reference diagnostic to 588 questions across six subjects, finding accuracy drop
    
[^145]: 大语言模型中的能量溢出

    Spilled Energy in Large Language Models

    [https://arxiv.org/abs/2602.18671](https://arxiv.org/abs/2602.18671)

    该论文将大语言模型的softmax分类器重新解释为能量模型，提出两个完全免训练的指标（溢出能量和边缘化能量），无需训练探针分类器即可定位答案token并有效检测幻觉与事实错误。

    

    我们将大语言模型（LLM）最终的softmax分类器重新解释为基于能量的模型，在推理阶段将序列到序列的概率链分解为多个相互作用的EBM。这种原则性的方法使我们能够追踪解码过程中的“能量溢出”，并通过实证表明其与事实错误、偏见和失败相关。与Orgad等人（2025）类似，我们的方法可以定位确切的答案token并进而检测幻觉。然而，关键区别在于，我们无需训练探针分类器或激活消融即可实现这一目标。相反，我们引入了两个直接从输出logits导出的完全免训练指标：溢出能量，用于捕获理论上应该匹配的相邻生成步骤之间的能量值差异；以及边缘化能量，可在单个步骤中测量。该方法在九个基准测试上对最先进的LLM进行了评估。

    arXiv:2602.18671v5 Announce Type: replace  Abstract: We reinterpret the final Large Language Model (LLM) softmax classifier as an Energy-Based Model (EBM), decomposing the sequence-to-sequence probability chain into multiple interacting EBMs at inference. This principled approach allows us to track ``energy spills" during decoding, which we empirically show correlate with factual errors, biases, and failures. Similar to Orgad et al. (2025), our method localizes the exact answer token and subsequently tests for hallucinations. Crucially, however, we achieve this without requiring trained probe classifiers or activation ablations. Instead, we introduce two completely training-free metrics derived directly from output logits: spilled energy, which captures the discrepancy between energy values across consecutive generation steps that should theoretically match, and marginalized energy, which is measurable at a single step. Evaluated on nine benchmarks across state-of-the-art LLMs (includi
    
[^146]: 停止奖励幻觉步骤：面向小型推理模型的忠实性感知步级强化学习

    Stop Rewarding Hallucinated Steps: Faithfulness-Aware Step-Level Reinforcement Learning for Small Reasoning Models

    [https://arxiv.org/abs/2602.05897](https://arxiv.org/abs/2602.05897)

    该论文提出FaithRL，通过过程奖励模型提供的显式忠实性奖励和截断重采样策略，在步骤级别抑制小型推理模型中间推理过程中的忠实性幻觉。

    

    随着大语言模型变得更小、更高效，小型推理模型（SRMs）对于在资源受限环境中实现思维链推理至关重要。然而，它们容易产生忠实性幻觉，尤其是在中间推理步骤中。现有的基于在线强化学习的缓解方法依赖于基于结果的奖励或粗粒度的思维链评估，当最终答案正确时，这可能会无意中强化不忠实的推理过程。为了解决这些局限性，我们提出了忠实性感知步级强化学习方法，通过来自过程奖励模型的显式忠实性奖励引入步级监督，并结合一种隐式截断重采样策略从忠实前缀中生成对比信号，同时缓解步级奖励带来的奖励作弊问题。在多个小型推理模型和开放书籍问答基准上的实验证明了该方法的有效性。

    arXiv:2602.05897v3 Announce Type: replace  Abstract: As large language models become smaller and more efficient, small reasoning models (SRMs) are crucial for enabling chain-of-thought (CoT) reasoning in resource-constrained settings. However, they are prone to faithfulness hallucinations, especially in intermediate reasoning steps. Existing mitigation methods based on online reinforcement learning rely on outcome-based rewards or coarse-grained CoT evaluation, which can inadvertently reinforce unfaithful reasoning when the final answer is correct. To address these limitations, we propose Faithfulness-Aware Step-Level Reinforcement Learning (FaithRL), introducing step-level supervision via explicit faithfulness rewards from a process reward model, together with an implicit truncated resampling strategy that generates contrastive signals from faithful prefixes, while also mitigating reward hacking from step-level rewards. Experiments across multiple SRMs and Open-Book QA benchmarks demo
    
[^147]: OmniMoE：通过大规模编排原子专家实现高效混合专家模型

    OmniMoE: An Efficient MoE by Orchestrating Atomic Experts at Scale

    [https://arxiv.org/abs/2602.05711](https://arxiv.org/abs/2602.05711)

    OmniMoE通过系统-算法协同设计，采用向量级原子专家、笛卡尔积路由器（将路由复杂度从O(N)降至O(√N)）以及以专家为中心的调度，在将专家粒度推向极致的同时实现了高效的硬件执行。

    

    混合专家架构正朝着更细的粒度演进，以提升参数效率。然而，现有的MoE设计在专家专业化的粒度与硬件执行效率之间存在固有的权衡。我们提出OmniMoE，这是一个系统与算法协同设计的框架，将专家粒度推向逻辑极限。OmniMoE引入了向量级的原子专家，使单个MoE层内能够实现可扩展的路由与执行，同时保留一个共享的稠密MLP分支用于通用处理。尽管这种原子设计最大化了模型容量，但它给路由复杂度和内存访问带来了严峻挑战。为解决这些问题，OmniMoE采用了系统-算法协同设计：(i) 笛卡尔积路由器，通过分解庞大的索引空间，将路由复杂度从O(N)降低到O(sqrt(N))；(ii) 以专家为中心的调度机制，通过反转执行顺序，将分散的内存访问转化为连续访问……（摘要在此处截断）

    arXiv:2602.05711v3 Announce Type: replace-cross  Abstract: Mixture-of-Experts (MoE) architectures are evolving towards finer granularity to improve parameter efficiency. However, existing MoE designs face an inherent trade-off between the granularity of expert specialization and hardware execution efficiency. We propose OmniMoE, a system-algorithm co-designed framework that pushes expert granularity to its logical extreme. OmniMoE introduces vector-level Atomic Experts, enabling scalable routing and execution within a single MoE layer, while retaining a shared dense MLP branch for general-purpose processing. Although this atomic design maximizes capacity, it poses severe challenges for routing complexity and memory access. To address these, OmniMoE adopts a system-algorithm co-design: (i) a Cartesian Product Router that decomposes the massive index space to reduce routing complexity from O(N) to O(sqrt(N)); and (ii) Expert-Centric Scheduling that inverts the execution order to turn sca
    
[^148]: 迈向大语言模型行为与人类引用偏好的对齐

    Toward Aligning Large Language Model Behavior with Human Citation Preferences

    [https://arxiv.org/abs/2602.05205](https://arxiv.org/abs/2602.05205)

    本研究利用真实用户-LLM交互数据，考察了大语言模型识别“值得引用”内容的行为与人类引用偏好之间的对齐程度，发现模型与人类判断的一致性在不同主题和句子特征上存在显著差异。

    

    arXiv:2602.05205v2 公告类型： replace-cross 摘要： 大多数基于强大大型语言模型（LLM）构建的服务都会在其输出中添加引用以增强可信度。近期研究越来越关注应该将哪些参考文档链接到输出的这一问题。然而，LLM如何识别值得引用的内容，以及这种行为应该如何被控制，仍然没有得到充分的探索。在本研究中，我们关注LLM目前倾向于将哪些类型的内容标记为值得引用的，以及这种行为与人类偏好的对齐程度如何。我们主要使用来自真实用户-LLM交互的助手回复，这近似于已部署的LLM服务中产生引用决策的实际场景。人类标注者标记每条回复中哪些单独的句子需要引用，我们再将模型的选择与人类的投票分布在各主题和句子特征上进行比较。在段落设置中，模型与人类的一致性因主题和特征的不同而存在显著差异。在主题

    arXiv:2602.05205v2 Announce Type: replace-cross  Abstract: Most services built on powerful large language models (LLMs) add citations to their outputs to enhance credibility. Recent research has paid increasing attention to the question of which reference documents to link to an output. However, how LLMs recognize cite-worthiness and how this behavior should be controlled remain insufficiently explored. In this study, we focus on what kinds of content LLMs currently tend to flag as cite-worthy and how well that behavior aligns with human preferences. We mainly use assistant responses from real user-LLM interactions, approximating the setting in which citation decisions arise in deployed LLM services. Human annotators mark which individual sentences in each response require citations, and we compare model selections with the human vote distribution across topics and sentence features. In the paragraph setting, model-human agreement varies substantially by topic and feature. At the topic
    
[^149]: 大语言模型的时间维度引导

    Temporal Guidance for Large Language Models

    [https://arxiv.org/abs/2601.21744](https://arxiv.org/abs/2601.21744)

    本文提出时间引导方法，利用多词元预测沿时间维度构建较弱的业余预测进行模型自对比解码，并引入轻量级条件多词元预测投影器避免维护多个独立网络，在无需辅助模型的情况下高效提升大语言模型的生成质量。

    

    对比解码能够提升大语言模型的生成质量，但由于需要辅助模型，会带来显著额外的计算开销。现有的内部自对比解码方法（如跨层对比解码DoLa）聚焦于不同层之间的差异，这类方法在小规模模型上明显不稳定。在本工作中，基于大语言模型表现出局部偏好这一观察，我们提出了一种沿时间维度的全新对比引导策略，即时间引导。我们的方法巧妙地利用多词元预测来构建较弱的“业余”预测，以实现模型自对比。为了将该机制的实现标准化，我们进一步引入了轻量级的条件多词元预测投影器，从而避免了其他多词元预测模块所需的维护多个独立网络的要求。在各种模型系列和基准测试上（原文在此处截断）……

    arXiv:2601.21744v2 Announce Type: replace  Abstract: Contrastive Decoding (CD) enhances the generation quality of large language models (LLMs) but incurs significant additional computational overhead due to the need for an auxiliary model. Existing internal self-contrastive decoding methods, such as Decoding by Contrasting Layers (DoLa), focus on discrepancies across different layers, which are notably unstable on small-scale models. In this work, based on the observation that LLMs exhibit local preferences, we propose a novel contrastive guidance strategy along the temporal dimension, namely Temporal Guidance (TeGu). Our method ingeniously leverages Multi-Token Prediction (MTP) to construct weaker amateur predictions for model self-contrast. To standardize the implementation of this mechanism, we further introduce a lightweight Conditional MTP Projector (cMTPP), which avoids maintaining multiple independent networks as required by other MTP modules. Across various model series and ben
    
[^150]: 解耦代理对齐：缓解多模态大语言模型中多模态对齐的语言先验冲突

    Decoupled Proxy Alignment: Mitigating Language Prior Conflict for Multimodal Alignment in MLLMs

    [https://arxiv.org/abs/2509.14735](https://arxiv.org/abs/2509.14735)

    提出解耦代理对齐（DPA）训练方法，通过在预训练阶段引入代理LLM将视觉-语言对齐过程与语言先验干扰解耦，从而缓解大语言模型固有语言先验与训练数据语言先验之间的冲突，提升多模态大语言模型的对齐效果。

    

    多模态大语言模型（MLLMs）因其出色的视觉与语言模态整合能力而备受关注。近期MLLMs的进展主要集中在通过高质量数据集、新颖架构和优化训练策略来提升性能。然而，本文发现了一个此前被忽视的问题——语言先验冲突，即大语言模型（LLMs）固有的语言先验与训练数据集中的语言先验之间存在不匹配。这种冲突导致视觉-语言对齐效果欠佳，因为MLLMs容易适应训练样本的语言风格。为解决这一问题，我们提出了一种名为解耦代理对齐（DPA）的新型训练方法。DPA引入了两个关键创新：（1）在预训练阶段使用代理LLM，将视觉-语言对齐过程与语言先验干扰解耦；（2）动态……

    arXiv:2509.14735v2 Announce Type: replace  Abstract: Multimodal large language models (MLLMs) have gained significant attention due to their impressive ability to integrate vision and language modalities. Recent advancements in MLLMs have primarily focused on improving performance through high-quality datasets, novel architectures, and optimized training strategies. However, in this paper, we identify a previously overlooked issue, language prior conflict, a mismatch between the inherent language priors of large language models (LLMs) and the language priors in training datasets. This conflict leads to suboptimal vision-language alignment, as MLLMs are prone to adapting to the language style of training samples. To address this issue, we propose a novel training method called Decoupled Proxy Alignment (DPA). DPA introduces two key innovations: (1) the use of a proxy LLM during pretraining to decouple the vision-language alignment process from language prior interference, and (2) dynami
    
[^151]: 语音表征中的重音敏感性

    Emphasis Sensitivity in Speech Representations

    [https://arxiv.org/abs/2508.11566](https://arxiv.org/abs/2508.11566)

    该论文提出基于残差的框架来研究语音模型对韵律重音的编码方式，发现重音被编码为一种结构化、低维的关系性变换，且在ASR微调后子空间变得更加紧凑。

    

    本工作研究现代语音模型是否对韵律重音敏感——即它们是否以系统性不同的方式编码重读词和中性词。先前的研究通常依赖于孤立的声学相关性（如音高、时长）或标签预测，这两种方法都忽略了重音的关系结构。本文提出了一个基于残差的框架，将重音定义为配对的中性词与重读词表征之间的差异。对自监督语音模型的分析表明，这些残差与时长变化有很强的相关性，并且在词身份预测上表现较差，这表明韵律重音是以结构化、关系性的方式被编码的。在经自动语音识别（ASR）微调的模型中，残差所占的子空间比预训练模型中紧凑至多50%，进一步表明重音被编码为一种一致的、低维的变换，且随着任务特定的训练变得更加结构化。

    arXiv:2508.11566v2 Announce Type: replace-cross  Abstract: This work investigates whether modern speech models are sensitive to prosodic emphasis - whether they encode emphasized and neutral words in systematically different ways. Prior work typically relies on isolated acoustic correlates (e.g., pitch, duration) or label prediction, both of which miss the relational structure of emphasis. This paper proposes a residual-based framework, defining emphasis as the difference between paired neutral and emphasized word representations. Analysis on self-supervised speech models shows that these residuals correlate strongly with duration changes and perform poorly at word identity prediction, indicating a structured, relational encoding of prosodic emphasis. In ASR fine-tuned models, residuals occupy a subspace up to 50% more compact than in pre-trained models, further suggesting that emphasis is encoded as a consistent, low-dimensional transformation that becomes more structured with task-sp
    
[^152]: 基于基础模型的移动服务机器人具身智能：系统性综述

    Embodied AI with Foundation Models for Mobile Service Robots: A Systematic Review

    [https://arxiv.org/abs/2505.20503](https://arxiv.org/abs/2505.20503)

    该论文首次对基础模型在移动服务机器人领域的应用进行了系统性综述，并识别出自然语言指令到机器人动作的转化、以人为中心环境中的多模态感知、安全决策的不确定性估计以及实时部署的计算约束这四大核心挑战。

    

    基础模型（包括大语言模型、视觉-语言模型、多模态大语言模型和视觉-语言-动作模型）的快速发展，为移动服务机器人领域的具身智能开辟了新的途径。通过将基础模型与具身智能的原理相结合——即智能系统通过物理交互进行感知、推理和行动——移动服务机器人能够在动态的真实世界环境中实现更灵活的理解、自适应行为和稳健的任务执行。尽管取得了这些进展，根本性的挑战依然存在。在本文中，我们首次对基础模型在移动服务机器人领域的应用进行了系统性综述。我们识别出四个主要挑战：将自然语言指令转化为可执行的机器人动作、以人为中心环境中的多模态感知、面向安全决策的不确定性估计，以及实时在线部署的计算资源约束。

    arXiv:2505.20503v3 Announce Type: replace-cross  Abstract: Rapid advances in foundation models, including Large Language Models, Vision-Language Models, Multimodal Large Language Models, and Vision-Language-Action models, have opened new avenues for embodied AI in mobile service robotics. By combining foundation models with the principles of embodied AI, where intelligent systems perceive, reason, and act through physical interaction, mobile service robots can achieve more flexible understanding, adaptive behavior, and robust task execution in dynamic real-world environments. Despite this progress, fundamental challenges remain. In this paper, we present the first systematic review of foundation models in mobile service robotics. We identify four main challenges: translating natural language instructions into executable robot actions, multimodal perception in human-centered environments, uncertainty estimation for safe decision-making, and computational constraints for real-time onboar
    
[^153]: 你是人类吗？一个用于揭露大语言模型的对抗性基准测试

    Are You Human? An Adversarial Benchmark to Expose LLMs

    [https://arxiv.org/abs/2410.09569](https://arxiv.org/abs/2410.09569)

    该论文构建并开源了一个包含隐式挑战与显式挑战的对抗性基准数据集，用于实时检测对话中冒充人类的大语言模型，显式挑战对9个主流模型的检测成功率达78.4%。

    

    大语言模型（LLM）在对话中展现出令人担忧的模仿人类的能力，这引发了人们对其可能在诈骗和欺骗行为中被滥用的担忧。人类有权知道他们是否正在与大语言模型对话。我们评估了专门设计的文本提示挑战，用于实时揭露冒充人类的大语言模型。为此，我们编制并发布了一个开源基准数据集，其中包含两类挑战：“隐式挑战”利用大语言模型的指令遵循机制来引发其角色偏离；“显式挑战”则测试大语言模型完成那些通常对人类容易、但对大语言模型困难的简单任务的能力。我们对LMSYS排行榜上9个领先模型的评估显示，显式挑战在78.4%的案例中成功检测出大语言模型，而隐式挑战的有效率为22.9%。用户研究验证了我们所提方法在现实世界中的适用性，人类的表现优于大语言模型……

    arXiv:2410.09569v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated an alarming ability to impersonate humans in conversation, raising concerns about their potential misuse in scams and deception. Humans have a right to know if they are conversing to an LLM. We evaluate text-based prompts designed as challenges to expose LLM imposters in real-time. To this end we compile and release an open-source benchmark dataset that includes 'implicit challenges' that exploit an LLM's instruction-following mechanism to cause role deviation, and 'exlicit challenges' that test an LLM's ability to perform simple tasks typically easy for humans but difficult for LLMs. Our evaluation of 9 leading models from the LMSYS leaderboard revealed that explicit challenges successfully detected LLMs in 78.4% of cases, while implicit challenges were effective in 22.9% of instances. User studies validate the real-world applicability of our methods, with humans outperforming LLM
    
[^154]: 以数据为中心视角的多模态大语言模型综述

    A Survey of Multimodal Large Language Models from a Data-Centric Perspective

    [https://arxiv.org/abs/2405.16640](https://arxiv.org/abs/2405.16640)

    该综述从数据为中心的视角系统考察了数据获取、标注、选择与分配对多模态大语言模型能力的影响，发现更丰富的标注并不总是提升迁移效果、更严格的验证反而可能排除真实失败案例，并提出了一套评估数据干预成本、分布效应及学习价值的框架。

    

    多模态大语言模型从数据中学习，而这些数据的覆盖范围、监督方式和用途在各个训练阶段有所不同。本综述探讨了数据获取、标注、选择和分配如何影响模型从图像、音频、视频和交互中学习到的能力。纵观所审查的证据，更丰富的标注并不一定能持续提升迁移能力，而更严格的验证可能会排除真实的失败案例。智能体学习将这些依赖关系进一步扩展到决定可用经验的环境，以及塑造所保留监督信号的验证器。本综述提出了一个以数据为中心的框架，将这些发现与数据干预的成本和分布效应以及确立其学习价值所需的测试联系起来。

    arXiv:2405.16640v3 Announce Type: replace  Abstract: Multimodal large language models learn from data whose coverage, supervision, and use vary across training stages. This survey examines how acquisition, annotation, selection, and allocation influence capabilities learned from images, audio, video, and interaction. Across the reviewed evidence, richer annotations do not consistently improve transfer, and stricter verification can exclude genuine failures. Agentic learning extends these dependencies to environments that determine available experience and verifiers that shape retained supervision. A data-centric framework relates these findings to the costs and distributional effects of data interventions and the tests needed to establish their learning value.
    
[^155]: 大型语言模型可以通过迭代式自我反思学习自我约束

    LLMs can learn self-restraint through iterative self-reflection

    [https://arxiv.org/abs/2405.13022](https://arxiv.org/abs/2405.13022)

    该论文提出ReSearch算法，通过迭代自我提示与自我评估的“自我反思”过程，结合基于信心的效用函数进行合成数据微调，使大型语言模型学会自我约束——仅在自信时回答、不确定时弃答，从而实现更安全的部署。

    

    为了能够安全部署，大型语言模型（LLMs）必须能够根据自身的知识水平以及与特定话题相关的不确定性来动态调整其行为。我们将这种自适应行为称为“自我约束”，由于它依赖于LLM的内部知识，因此教会模型这一行为并非易事。默认情况下，LLMs被训练为最大化下一个词元的似然概率，这并不能教会模型根据自身的不确定性水平来调节其回答。为了学习自我约束，我们设计了一个效用函数，可以鼓励模型只在对其回答有信心时才生成内容。该效用函数可用于对不同长度的生成内容以及弃答行为进行评分。为了优化该函数，我们提出了ReSearch，这是一个由迭代自我提示和自我评估组成的“自我反思”过程。我们使用ReSearch算法生成合成数据，并在其上对模型进行微调……（摘要在此处被截断）

    arXiv:2405.13022v3 Announce Type: replace  Abstract: In order to be deployed safely, Large Language Models (LLMs) must be capable of dynamically adapting their behavior based on their level of knowledge and uncertainty associated with specific topics. This adaptive behavior, which we refer to as self-restraint, is non-trivial to teach since it depends on the internal knowledge of an LLM. By default, LLMs are trained to maximize the next token likelihood, which does not teach the model to modulate its answer based on its level of uncertainty. In order to learn self-restraint, we devise a utility function that can encourage the model to produce responses only when it is confident in them. This utility function can be used to score generation of different length and abstention. To optimize this function, we introduce ReSearch, a process of "self-reflection" consisting of iterative self-prompting and self-evaluation. We use the ReSearch algorithm to generate synthetic data on which we fine
    

