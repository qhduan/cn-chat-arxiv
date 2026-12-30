# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Grounding Video Understanding in 4D Motion Evidence](https://arxiv.org/abs/2612.47136) | 该论文提出一个无需训练的框架，通过查询定位、物体初始化点跟踪和相机运动分析，从冻结的4D感知模型中构建以查询为基础的运动证据，为视觉-语言模型提供显式的运动推理依据。 |
| [^2] | [Democratizing AI Safety Training: A Framework for Federated Inference Guardrail Deployed on Language Models](https://arxiv.org/abs/2612.47121) | 本文提出联邦推理护栏框架，让各分布式LLM部署只需共享推理时捕获的激活统计量，以单轮闭式方式协作构建共享安全护栏，无需共享提示或数据即可实现与集中训练相当的防护效果。 |
| [^3] | [EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots](https://arxiv.org/abs/2612.47105) | EchoCUA通过复用先前响应进行Token级推测解码，并将动作后的界面等待时间转化为对候选屏幕截图的推测性提前推理，实现了对计算机使用智能体的无损加速。 |
| [^4] | [Extraction of Adverse Drug Events Using Knowledge-enhanced Transformer-based Models](https://arxiv.org/abs/2612.47103) | 本文提出两种创新方法——利用生物医学知识图谱的嵌入空间映射指导模型训练，以及利用GPT进行数据增强从大语言模型中蒸馏知识——显著提升了药物不良事件提取的准确性和内存效率。 |
| [^5] | [Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture](https://arxiv.org/abs/2612.47086) | 该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。 |
| [^6] | [False Witnesses: When Irrelevant Facts Change Transformer Answers](https://arxiv.org/abs/2612.47085) | 本文提出“虚假证人”概念，证明提示中关于无关实体的真实事实会误导 Transformer 跟随错误建议（概率从 20.1% 翻倍至 41.3%），并通过激活修补揭示其背后的注意力机制。 |
| [^7] | [Rethinking Evaluation Awareness in LLMs: What are we Measuring?](https://arxiv.org/abs/2612.47083) | 当前的评估意识基准可能测量的只是基准自身的表面对比特征（如提示语域差异），而非模型中真实存在且可共享的评估意识现象。 |
| [^8] | [Shall be machined: A Framework for Reliable Generative AI over Industrial Governance Documentation](https://arxiv.org/abs/2612.47078) | 本文提出了一个即插即用框架，通过系统评估多种提示策略下大语言模型在工业治理文档自支持问答中的表现，以降低高风险敏感决策中低质量回答带来的风险。 |
| [^9] | [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059) | 提出BIFOCAL方法，通过为近端token维护O(1)私有环形缓冲区，并借助目标模型的一层作为无参数选择器直接读取目标缓存中的远端KV，在不维护完整KV缓存的情况下解决长上下文投机解码中的内存与上下文权衡问题。 |
| [^10] | [DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker](https://arxiv.org/abs/2612.47046) | 该论文提出DyBenchEval综合评估套件，通过涵盖4个领域7个任务的种子数据集、交叉数据填充增强方法以及多维度自动化评估指标，为大语言模型作为动态评测基准的能力衡量建立了统一范式。 |
| [^11] | [ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090](https://arxiv.org/abs/2612.47041) | ZeroLattice 通过混合精度压缩、双流执行、快速词表筛选与 2-bit 稀疏 KV 压缩等技术，实现了在单张 32 GB 消费级显卡上零主机卸载地运行 95B 参数大模型，并支持 200 万上下文和每秒 320+ token 的解码速度。 |
| [^12] | [Orbit: State Tracking with Orthogonal and Triangular State-Space Models](https://arxiv.org/abs/2612.47027) | 本文证明了 $d$ 层线性递归模型能判定有限群的充要条件是存在长度为 $d$ 的子群链且各级陪集作用为正交矩阵群的商群，并据此提出仅需一两层旋转块的 Orbit 状态空间模型，无需衰减即可解决 $A_5$、$S_5$ 等非可解群的状态跟踪任务。 |
| [^13] | [An Audited LLM Framework and Synthetic Text Dataset for Structuring Rectal Cancer MRI Narratives](https://arxiv.org/abs/2612.46971) | 该研究构建了一个可审计的LLM框架与配对合成文本数据集，用于评估将直肠癌MRI分期叙述转换为结构化报告的任务，并通过六种模型配置的基准测试验证了其在医学报告结构化评估中的价值。 |
| [^14] | [AfriCC: A Community-Seeded, Quality-Filtered Common Crawl Corpus for 254 African Languages](https://arxiv.org/abs/2612.46969) | 该论文通过邀请非洲母语使用者提供网站地址作为爬取种子，并结合双重语言识别模型与元数据过滤，构建了首个由社区驱动、覆盖254种非洲语言的高质量网络语料库AfriCC，其中99.1%的种子文档在现有公开语料库中独一无二。 |
| [^15] | [RealCodeBench: Bridging the Gap Between Coding Agent Benchmarks and Real-World Experience](https://arxiv.org/abs/2612.46964) | RealCodeBench是一个由100个真实多轮会话重构而成的交互式编程智能体基准，通过基于范围的逐轮验证和生命周期分数评估智能体在需求动态演变场景下的可靠性，发现即便最强的智能体也只有22%的场景能完全满足所有要求。 |
| [^16] | [InStep: Inline Non-intrusive Step Token for Error Prediction](https://arxiv.org/abs/2612.46940) | InStep 是一种仅含 0.31M 可训练参数的轻量级探针，通过在每步插入两个训练标记，使冻结的大模型在生成推理步骤的同时即时判断步骤正误，性能超越了参数量是其 26 倍的探针和过程奖励模型。 |
| [^17] | [Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input](https://arxiv.org/abs/2612.46915) | 论文发现推理模型因预填充后冻结键值缓存、只读一次输入而受大量干扰信息的累积背景稀释影响，并提出仅刷新思维过程中被提及的极少数行的键值，即可在零缓存增长下修复86.6%的多跳推理误读。 |
| [^18] | [Emergence of Consciousness Traits in a SLM](https://arxiv.org/abs/2612.46902) | 一个小型语言模型在没有任何意识相关教导或奖励的情况下，仅通过学习预测模拟世界，就自发涌现出访问、自我建模、元认知和整合四种意识特质的能力形式。 |
| [^19] | [Before Words: Path Signatures for Pre-Generation Error Prediction in Language Models](https://arxiv.org/abs/2612.46864) | 该论文提出 Before Words 探针，通过路径签名刻画最终提示词词元隐藏状态在 Transformer 各层间的演变轨迹，仅用一次前向传播即可在生成答案前预测错误风险，在全部九种模型与数据集组合上均超越最强基线。 |
| [^20] | [Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations](https://arxiv.org/abs/2612.46852) | 研究发现大语言模型的难度表征在语义等价的改写表述下依然可解码，但并非表述不变，表明其对问题的措辞方式存在敏感性。 |
| [^21] | [The Firefly Effect: Emergent Temporal Synchronization of Multi-Agent LLMs](https://arxiv.org/abs/2612.46851) | 该论文首次系统研究了多智能体大语言模型的自发时间同步现象（“萤火虫效应”），发现LLM智能体具有强烈的内在行动时间偏好，会在无协调的情况下自发同步行动时间，而这类同步可能引发网站崩溃、市场动荡等系统性风险。 |
| [^22] | [Darija-IFEval: A Human-Reviewed Benchmark for Instruction Following in Moroccan Arabic](https://arxiv.org/abs/2612.46787) | 该论文构建了首个经母语者人工审核的摩洛哥阿拉伯语（达里贾语）指令遵循基准 Darija-IFEval，包含 520 条提示词和 25 类共 778 条指令，揭示了不同模型在达里贾语指令遵循能力上的显著差距。 |
| [^23] | [Large language models reflect clinical relatedness and social stigma, not patient-perceived illness control](https://arxiv.org/abs/2612.46770) | 该研究通过疾病相似性判断任务发现，十种大型语言模型在角色提示下能有效捕捉疾病间的临床相关性和社会污名，但无法反映患者自身感知的疾病体验与控制感。 |
| [^24] | [Investigating Memorization of Training Data in Large Language Models for Personalized Federated Learning](https://arxiv.org/abs/2612.46765) | 该论文首次提出了量化个性化联邦学习中大语言模型训练数据记忆现象的框架，并通过大量实验发现记忆程度强烈依赖于诱导提示与被评估文本是否来自同一客户端。 |
| [^25] | [LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers](https://arxiv.org/abs/2612.46746) | LossSlice通过从受监督位置追踪依赖关系，在共享KV Transformer的上层仅更新受监督位置的计算，同时保留对完整上下文的访问和所有参数梯度，从而将多轮智能体微调速度最高提升1.47倍。 |
| [^26] | [FlipBack: Self-Cued Back-and-Forth Reading for Long-Context Understanding](https://arxiv.org/abs/2612.46736) | FlipBack 是一种无需训练的长上下文理解方法，让模型反复自述所需信息，并利用检索头在自述时的注意力翻回原文逐字重读相关段落，在六个长上下文基准上将 Qwen3-4B 和 Qwen3-8B 的平均准确率分别提升 40% 和 43%，且耗时仅为直接回答的 1.67 倍。 |
| [^27] | [The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports](https://arxiv.org/abs/2612.46721) | 研究发现嵌入检索会延续人类的表面相似性偏差、在检索阶段遗漏基于作案手法的结构匹配项，而采用本地大语言模型对候选案例重排序的两阶段流水线能将大部分结构匹配项提升至分析师可见的顶部排位，但一旦在检索阶段丢失的类比则无法在后续挽回。 |
| [^28] | [RhaetoChat: Post-edited Chat Data for Rhaeto-Romance Languages](https://arxiv.org/abs/2612.46697) | 该论文发布了首个覆盖九种雷托罗曼语变体的后编辑聊天数据集，包含352条德语提示词及1,388条经母语者后编辑的高质量回复，填补了罗曼什语和拉定语在自然语言处理资源上的空白。 |
| [^29] | [Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling](https://arxiv.org/abs/2612.46670) | 本文提出一种结构-内容解耦的轻量级图神经网络，将网页世界建模重新表述为节点级DOM变异预测，通过并行的非自回归预测避免了LLM自回归生成带来的高延迟，实现了高效的网络智能体世界建模。 |
| [^30] | [CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval](https://arxiv.org/abs/2612.46667) | 该论文提出了仅用公开数据训练的开放权重8B嵌入模型CompanySim，通过多信号联合训练规避了“分类体系陷阱”，在可比公司检索任务上显著超越行业分类代码和现有商业嵌入模型。 |
| [^31] | [Beyond the Chief Complaint: Learning to Ask What Matters for Diagnosis](https://arxiv.org/abs/2612.46587) | 提出轮次加权GRPO方法，通过按轮次分别评分并缩放共享优势，训练紧凑型AI模型学会在就诊前问诊中主动提出对诊断至关重要的关键问题，其诊断准确性与评估转诊评分均超越专有基线模型。 |
| [^32] | [The Cost of Incomplete Schemas: Write-Time Reconciliation in LLM-Agent Memory Systems](https://arxiv.org/abs/2612.46553) | 该论文利用开源记忆层Vayl系统研究了LLM智能体记忆中“写入时协调”机制对模式完整性的依赖，发现仅按名称声明槽位反而比完全不声明更危险（列表有效条目丢失率最高飙升至82.2%），而添加别名并显式标记列表槽位可将丢失率降至接近零，说明不完整的模式声明会造成真实的代价。 |
| [^33] | [SLIM-Q: Empirical Analysis of Tied-Embedding Compression, Vocabulary Pruning, and Asymmetric Quantization for Edge SLMs](https://arxiv.org/abs/2612.46551) | SLIM-Q通过绑定嵌入压缩、词表剪枝和角色非对称量化三项技术，在保持83%准确率的同时将Qwen3.5-2B模型大小减少16.4%并显著提升解码速度，为边缘设备上部署小型语言模型提供了实用的实证方案。 |
| [^34] | [ExecSafe: Benchmarking and Verifying Code Interpreter Agent Safety Beyond Harmless Outcomes](https://arxiv.org/abs/2612.46545) | 该论文提出 ExecSafe 框架，通过自动生成沙箱化任务和基于执行轨迹的确定性 Python 验证器，从任务完成、路径合规和实际危害三个维度评估代码解释器智能体的安全性，并构建了覆盖 27 个风险领域的 400 项良性任务基准 ExecSafeBench，发现尽管 LLM 智能体任务完成率高达 96.5%，但真正安全的完成运行不足一半。 |
| [^35] | [Intrinsic Dimension of text embeddings as a criterion for LLM model benchmarking](https://arxiv.org/abs/2612.46511) | 该论文提出以文本嵌入的内在维度（尤其是持续同调维度PHD）作为新的拓扑准则来对大语言模型进行基准测试，并证明嵌入的内在维度与文本信息含量（对数困惑度与压缩比）呈线性正相关，即嵌入内在维度越高的模型生成文本的信息含量越大。 |
| [^36] | [Large Language Measurement: Stability and Validity in LLM-Assisted Text Coding](https://arxiv.org/abs/2612.46497) | 该研究表明，LLM文本编码中跨运行、跨模型的一致性虽有助于筛选需要人工复核的标签，但对新数据集编码准确性的预测能力有限，且语料库与文档之间的差异对编码准确性的影响远大于模型选择之间的差异。 |
| [^37] | [When Faster Tokens Slow Down Reasoning: Exact-Decode Early Stopping Beyond Per-Token Approximation](https://arxiv.org/abs/2612.46492) | 论文证明逐词元近似加速会因诱导更长思维链而呈几何级数放大误差、反而拖慢推理，据此提出保持中间解码精确、仅在停止时机上做决策的ContraStop方法，通过竞争性答案交换校准早停，并将节省的KV内存用于更大批次，实现更快更准确的推理。 |
| [^38] | [Deterministic Addresses Constrain Reads, Not Ordinary Writes: Deletion Boundaries in Conditional-Memory Language Models](https://arxiv.org/abs/2612.46491) | 该论文发现条件记忆语言模型的确定性地址约束的是读取而非普通写入：所学映射可存储于主干网络中，且仅擦除最终寻址行可能无法删除该映射（整表干预可将攻击成功率降至零，而清零最后一行后仍剩 94.8%），从而揭示了此类模型的删除边界。 |
| [^39] | [VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout](https://arxiv.org/abs/2612.46430) | 提出了可扩展的VisualFD框架，通过流式因果视觉-语音推演使合成的全双工对话与真实视频的动态演变同步对齐，构建了包含27.3K小时、近60万段对话的VisualFD-27k大规模视听全双工对话数据集。 |
| [^40] | [SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models](https://arxiv.org/abs/2612.46406) | 该论文提出SPOF-Bench，首个在相同探测预算下通过隐藏多跳供应商图、反捷径检查与可复现蒙特卡洛估值，统一评测工具调用型LLM智能体与System-1决策模型应对第四方单点故障（关联性中断）风险能力的开放确定性承保基准。 |
| [^41] | [Delete-to-Deceive: Weaponizing Prompt Injection Sanitizers in LLM Agents](https://arxiv.org/abs/2612.46389) | 该论文提出了“移除劫持”这一新威胁：攻击者通过在无法直接修改的任务关键值附近布置轻微触发器，利用提示注入净化器的删除机制使智能体接受被动替代值或中止任务，并据此开发了自动化、无梯度的攻击流水线D2D。 |
| [^42] | [Steering or Storing? Hijacking Latent Thoughts to Test How We Interpret Them](https://arxiv.org/abs/2612.46372) | 该论文提出将隐藏状态子空间的“控制能力”与“信息价值”分开评估的新范式，通过对抗攻击和跨问题内容迁移实验，证实了DAS所发现的子空间对模型答案具有真实的控制作用。 |
| [^43] | [Clarify Before You Edit: Resolving Ambiguity in Intent-Aligned Image Editing](https://arxiv.org/abs/2612.46362) | 该论文提出通过比较多个编辑模型的分歧来构建包含31,869个澄清问题的ClearEdit数据集，并利用监督微调与GRPO强化学习训练ClarA智能体，使其在执行编辑前主动提出澄清性问题以解决用户请求的歧义，从而实现更符合用户真实意图的图像编辑。 |
| [^44] | [PatentSim: Improving Global Prior-Art Retrieval with Citation-Informed Embeddings](https://arxiv.org/abs/2612.46361) | PatentSim通过审查员引文适配的80亿参数通用嵌入模型，在全球7420万英文专利族的现有技术检索上超越了专用专利编码器和公开索引，并开源了基准、代码和权重。 |
| [^45] | [Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation](https://arxiv.org/abs/2612.46346) | 研究发现，将工具结果中的日期、时间和金额以人类可读的格式呈现，能使决策模型检测智能体回复幻觉的准确率平均提升13.8个百分点，从而大幅缩小了其与LLM裁判之间近12个百分点的性能差距。 |
| [^46] | [BanglaGram: A Large-Scale Machine-Checked Resource for Bengali Grammar in Lean 4](https://arxiv.org/abs/2612.46343) | BanglaGram 在 Lean 4 中构建了大规模机器验证的孟加拉语语法形式化资源，将两本语法教科书的 2,098 个条目链接为可编译的定义、定理与证明，并通过审计和自动化评估区分了证明有效性与源文本覆盖率。 |
| [^47] | [NAJD: A Parameter-Efficient End-to-End Speech-to-Speech Assistant for Gulf Arabic with a Focus on Najdi](https://arxiv.org/abs/2612.46332) | NAJD 是首个聚焦沙特纳季迪方言的海湾阿拉伯语端到端语音到语音助手，通过仅训练约 1.4% 的参数（24.1M）让冻结的 20 亿参数音频语言模型实现听问题、用纳季迪文本作答并以语音输出答案。 |
| [^48] | [Finding Errors Is Not Enough: Auditing Repair Opportunities in Continuous Korean Sign Language Interfaces](https://arxiv.org/abs/2612.46305) | 该论文通过审计连续韩国手语识别界面中的修复机会，发现仅靠置信度检测错误并不足够——许多被识别的错误因缺少正确候选标签或对应的预测片段而实际上无法通过界面修复，从而揭示了手语识别纠错界面设计中“可修复性”这一被忽视的关键瓶颈。 |
| [^49] | [Deixis: Following Counterfactual Robot Instructions through Two Points](https://arxiv.org/abs/2612.46275) | 提出Deixis方法，通过微调的视觉-语言模型将指令转化为“拾取点”和“放置点”两个点，让固定提示下的VLA策略仅依据这两个点执行任务，从而显著提升机器人遵循反事实指令的能力。 |
| [^50] | [TandemMem: Sparse-Write, Tandem-Read Memory for Multi-Party Conversations](https://arxiv.org/abs/2612.46241) | 提出TandemMem框架，通过稀疏写入与串联读取机制将原始消息留存与上下文标注分离，并显式建立笔记与证据之间的依赖关系，使多方对话长期记忆在共享评估协议下达到61.08%的准确率。 |
| [^51] | [From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers](https://arxiv.org/abs/2612.46180) | 该研究将单次前向传播的串行计算分解为单次执行、传递与重复执行，发现困难算术的重复执行能力在现有模型中普遍停滞，并提出利用循环Transformer的权重共享实现电路复用，从而支持“静默”串行计算。 |
| [^52] | [Keepace.ai 1.5: Better Workout Design by Internalizing Domain Expertise](https://arxiv.org/abs/2612.46160) | 该论文提出 Keepace.ai 1.5，通过“先修复指令遵循、在守护它的同时强化三项核心能力、再用在策略自蒸馏把教练准则内化到模型中”的三步后训练方法，摆脱对冗长系统提示词的依赖，从而设计出更优的训练方案。 |
| [^53] | [Who Is "You"? What Context Interventions Reveal About Language Model Self-Reports](https://arxiv.org/abs/2612.46129) | 该研究通过对五个开放权重语言模型的预注册实验发现，模型的自我报告对对话上下文和问题措辞的微小变化高度敏感（表现为“指称漂移”和“格式延续”两种效应），且总体分数会掩盖大量标签层面的不稳定，表明此类自述更多反映习得的对话策略而非稳定的内在状态。 |
| [^54] | [Zero-Shot Evaluation of Originality in Fluent Creative Writing](https://arxiv.org/abs/2612.46127) | 提出零样本指标CRS，通过反转RLHF奖励模型的评分信号并在提示特定参考组内重新缩放，实现大规模创意写作原创性的自动评估，且与专家判断正相关。 |
| [^55] | [Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training](https://arxiv.org/abs/2612.46119) | 该研究发现，评估方法的选择（提示格式与生成 token 预算）会彻底改变对后训练是否增强模型沿用段落错误答案这一现象的测量结果，同一组模型检查点在不同评估设置下可以得出截然相反的结论。 |
| [^56] | [OpenGradeBench: A Teacher-Rubric Benchmark for Multimodal Open-Ended Response Grading](https://arxiv.org/abs/2612.46110) | 该论文提出OpenGradeBench，一个基于教师评分标准的无参考基准，利用45种答案操作对K-12手写中文开放性回答进行多模态评分，最佳模型达到72.2%的准确率。 |
| [^57] | [Few Seeds Are Not Enough: Prompt Expansion for Speculative Drafter Adaptation](https://arxiv.org/abs/2612.46107) | 本研究发现在仅有少量真实提示的冷启动场景下，针对推测解码草稿模型的自适应中，从相同提示反复采样响应会快速饱和并存在高度冗余，而通过（合成）提示生成来扩展提示的多样性才能持续提升自适应效果。 |
| [^58] | [Weight-Space Programming as Compilation](https://arxiv.org/abs/2612.46094) | 提出了开源框架wsp-compiler，将权重空间编程的主要任务简化为拼接、指纹识别、AST下沉和剪枝等确定性编译操作，无需梯度下降或LLM生成浮点数，在WeightBench上以零前向传播、零干扰取得0.962平均分，超越前沿LLM基线。 |
| [^59] | [A high-performance language neuroprosthesis using precentral gyrus activity](https://arxiv.org/abs/2612.46087) | 本研究开发了一种基于中央前回神经活动的高性能语言神经假体，其编码器能同时捕获语音运动和高级语义信息，在122,000个候选句中实现88%的句子检索准确率，为更广泛的语言障碍患者（如中风后失语症患者）带来康复希望。 |
| [^60] | [Thinking with Noise and Reflection for Creative Writing](https://arxiv.org/abs/2612.46083) | 该论文提出TwN+R推理时框架，通过向注意力嵌入注入保持范数的角度噪声来激发创造性探索，再利用反思模块重写输出，在保留非常规创意的同时兼顾连贯性与可读性，从而提升大语言模型创意写作的原创性。 |
| [^61] | [EduGrade-All: Diagnosing Multimodal LLMs at Knowledge-Point Granularity on Authentic K-12 Student Work](https://arxiv.org/abs/2612.46072) | 该论文提出了EduGrade-All基准，基于28,911道真实K-12学生练习并锚定于覆盖全部大学前课程的四层知识图谱，首次在知识点粒度上系统诊断了多模态大语言模型在自动批改任务中的能力表现。 |
| [^62] | [Reflection-Conditioned Teacher-Student Test-Time Reinforcement Learning](https://arxiv.org/abs/2612.46050) | 提出反思条件化的师生测试时强化学习框架RCTS，通过在同一策略快照上区分学生（仅查询）与教师（反思条件）两种角色，将伪奖励的定义与更新接收过程分离，从而缓解无标签场景下自一致性监督不可靠导致的过度自信问题。 |
| [^63] | [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](https://arxiv.org/abs/2612.46042) | FLASHLight将W4A4草稿量化重新定义为为已部署验证器选择低比特表示，并通过验证器引导和前缀耦合的重叠目标保留已接受前缀，解决了量化诱导的后缀衰减问题。 |
| [^64] | [How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents](https://arxiv.org/abs/2612.46034) | 本研究构建了DNA甲基化领域多层异构知识图谱MethylGraph，并通过受控实验证明知识图谱存储格式在达到与SQL相当准确性的同时可减少32%的token消耗，首次量化了知识存储格式对AI智能体性能的影响。 |
| [^65] | [ToNiC: Tone-Noise Correction With Annotation Channels Estimated From Repeated Transcriptions for Fongbe Speech Recognition](https://arxiv.org/abs/2612.46020) | 提出ToNiC方法，通过从重复转录文本中估计噪声通道对CTC语音识别器的声调层进行前向损失校正，无需干净标签即可有效缓解丰语语音识别中因转录遗漏声调标记而导致的声调错误。 |
| [^66] | [Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization](https://arxiv.org/abs/2612.45999) | 该论文提出一种离线校准方法，为每个模型从少量候选中选取专属的键值码本对用于2比特KV缓存量化，相比对所有模型统一使用单一码本的做法显著降低了测试困惑度。 |
| [^67] | [After the Lookup: Temporal Query Rebasing for Long-Horizon Memory](https://arxiv.org/abs/2612.45998) | 提出了一种无需训练的时间查询重定基（TQR）方法，将检索视为部分查询执行，根据记忆系统已完成的状态重新表述历史问题，从而简化长时程记忆任务中语言模型所需完成的剩余推理。 |
| [^68] | [Autoregressive Models Represent Multi-Token Numbers as Place-Scaled Helices](https://arxiv.org/abs/2612.45987) | 该论文揭示了自回归语言模型将多token数字的每个token表示为一种螺旋周期随数位位置缩放的“按位缩放螺旋”结构，该结构比先前结构更好地刻画数字表示并具有因果相关性。 |
| [^69] | [QuadScan: Four-way prefix trees for hybrid language models](https://arxiv.org/abs/2612.45954) | QuadScan提出用四路前缀树学习摘要结构替代大部分全局注意力层，其混合架构（10个树层+2个全局层）在相同规模下比纯树结构和稠密Transformer都取得了更低的测试困惑度。 |
| [^70] | [Re-injecting the Normalized Token Embedding Stabilizes Transformer Training at High Learning Rates](https://arxiv.org/abs/2612.45945) | 本文提出X0R方法，通过在Transformer每个块的输入处经可学习门控重新注入缩放至残差流范数的词元嵌入，将最优学习率提高1.7-4倍，有效抑制残差流范数膨胀和梯度尖峰，从而在高学习率下实现稳定训练。 |
| [^71] | [MemGist: Towards Autonomous Hybrid Memory for Large Language Models](https://arxiv.org/abs/2612.45943) | MemGist提出了一种具备混合记忆表示与自主记忆管理的原生记忆架构，将记忆标记的隐藏状态同时用作紧凑的工作表示和检索逐字文本的原生索引，从而兼顾效率与信息保真度。 |
| [^72] | [Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?](https://arxiv.org/abs/2612.45939) | 研究发现参数复用本身并不能降低循环大语言模型的思维链长度或提升准确率，当每token计算量严格匹配时，未绑定参数的模型准确率更高且响应更短。 |
| [^73] | [The Closed-World Fallacy in User Simulation: What Chat-Only Evaluation Misses](https://arxiv.org/abs/2612.45938) | 该论文提出“封闭世界谬误”这一概念——即假设用户任务随聊天结束的错误认知，并通过将聊天与真实网络活动关联的数据证明，真实用户在聊天结束后仍会继续搜索，而大语言模型模拟的用户要么过度搜索、要么预测能力低于简单基准率，因此仅聊天评估会掩盖这些模拟误差。 |
| [^74] | [PREVENT: Preventing Premature Handoff in Service Agents](https://arxiv.org/abs/2612.45922) | 该论文提出PREVENT-Bench，通过要求服务智能体主动询问用户或查询记录以发现替代方案B，来评估其避免过早转接人工的能力，结果显示Qwen3.5-9B的解决率从84%骤降至22%。 |
| [^75] | [PanGlyph: Expanding VLMs to the long tail of writing systems](https://arxiv.org/abs/2612.45915) | 该论文提出WOCR基准（涵盖63种语言、25种文字系统）及一套结合合成数据微调、工具使用强化学习和权重平均的训练方案，将视觉语言模型的OCR能力扩展至25种文字系统，非拉丁文字符准确率达95.9%，媲美Gemini-3.8-Flash。 |
| [^76] | [Domain-Specific Attacks are Necessary for Measuring Agent Robustness](https://arxiv.org/abs/2612.45896) | 提出CaveatBench——一个LLM购物智能体商务基准，并证明只有采用领域特定的攻击策略（如识别并跨协同身份复制合法性信号），才能真正衡量智能体的鲁棒性。 |
| [^77] | [MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories](https://arxiv.org/abs/2612.45866) | 提出了MISROUTE评估协议，通过将奖励等价性检验与“路径超额”指标相结合，来校准评估用户语言条件对工具使用智能体轨迹的影响，克服了直接比较工具调用路径的误导性问题。 |
| [^78] | [Calibrating Long-Range Attention with Semantic Needles for Long-Context Pretraining Data Selection](https://arxiv.org/abs/2612.45860) | 提出SNAS方法，借助小型校准语料库中的语义“针”定位远距离证据区间并据此校准对长程依赖敏感的注意力头，从而高效筛选具有真实长程依赖的长上下文预训练数据，且无需合成探针或下游任务标签。 |
| [^79] | [Privasis Enterprise: Learning Need-to-Know Text Sanitization from the Sharing Context](https://arxiv.org/abs/2612.45799) | 该论文提出Privasis Enterprise基准与训练语料库，用于评估和训练模型根据分享情境按“需知”原则进行文本脱敏，其4B跨度编辑器在明确指导下的合规率超过GPT-5.6 Sol和Kimi-K3，并将仅凭情境的Swap指标从1.0%提升至39.8%，但仍有84.1%的情境请求发生泄露，揭示了单个披露决策与整篇文档可靠脱敏之间的差距。 |
| [^80] | [Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents](https://arxiv.org/abs/2612.45789) | 该论文提出用配对隐藏世界对LLM智能体在接收可能过期的交接状态时同时评估安全性与完成率双目标，揭示了单一指标评估的误导性，并通过128种交接设计的最坏情况搜索找到了一种简单提示方案，既消除错误提交又保证高完成率。 |
| [^81] | [BaseQuant: High-Fidelity Quantisation for Local LLM Inference](https://arxiv.org/abs/2612.45785) | BaseQuant 通过为每个张量分配最优量化格式、结合 K-quants 与 i-quants、利用重要性矩阵和 GPTQ 进行舍入校准，并采用贴近部署分布的校准数据，在相同文件大小下实现了比现有参考量化方法更低的 KL 散度，显著提升了本地 LLM 推理的保真度。 |
| [^82] | [Why Silicon Sampling Fails](https://arxiv.org/abs/2612.45751) | 论文揭示了硅基采样的根本缺陷：语言模型生成的persona过度给出其人口群体最常见的答案，抹去了个体间的真实差异，导致基于persona的回归估计甚至不如全零假设，而直接询问效应的模型反而能达到约200名真实受访者的准确度。 |
| [^83] | [TideSVC: Disentangled Bilingual Singing Voice Conversion with Pitch-Aware Interaction and Unified Streaming](https://arxiv.org/abs/2612.45736) | TideSVC是一个单检查点的中英双语歌声转换模型，通过相对音高感知邻域交互、内容码本约束和确定性去噪器权重融合，在解耦内容、旋律与音色的同时保持跨音高连续性，并统一支持离线合成与流式推理。 |
| [^84] | [Learning From Its Own Critique: Dynamic Rich-Feedback Alignment in Multi-Turn Dialog](https://arxiv.org/abs/2612.45732) | 研究发现，在多轮情感支持对话的强化学习对齐中，基于文本批评的自蒸馏反馈只有在足够大的模型（32B）上才能提升表现并加速学习，而在小模型（8B）上反而有害，说明丰富反馈的价值取决于模型自身利用反馈的能力 |
| [^85] | [What Does a Training Token Buy? Contextual Information Gain Beyond Perplexity Across Open Model Suites](https://arxiv.org/abs/2612.45730) | 该论文提出上下文信息增益（CIG）指标——通过逐点互信息将语言模型损失下降分解为“上下文利用能力的提升”与“无上下文时基础预期的改善”两部分——并在七个模型家族的790个公开检查点上进行了系统验证。 |
| [^86] | [Deleted Rare Successes: Importance-Ratio Masking and Knowledge Collapse in Agentic RL](https://arxiv.org/abs/2612.45716) | 智能体强化学习中主流框架为追求稳定性而按重要性比率删除低概率 token 梯度，会系统性误删对强化长尾知识至关重要的“稀有成功”，从而引发知识坍缩；仅保留稀有成功即可挽回近 90% 的性能损失。 |
| [^87] | [Morphological Discovery in Sister Reading Traditions: The Waw-Consecutive in Samaritan Hebrew](https://arxiv.org/abs/2612.45666) | 该论文提出了一种形态发现方法：通过将马所拉标签投射到对齐的撒玛利亚五经词汇上，并借助反转读音预测模型进行验证，从而揭示撒玛利亚希伯来语阅读传统中隐藏的形态差异，并以Waw连续式为例验证了该方法的有效性。 |
| [^88] | [Whose Stance Is It? Political Persona Prompting in LLM Stance Classification](https://arxiv.org/abs/2612.45650) | 本文研究了为LLM赋予政治人设对立场分类的影响，发现无引导模型通常优于引导模型，因为方向性政治人设会导致模型对中性或离题文本强行赋予立场，且更大的模型模拟人设越忠实、性能下降越剧烈。 |
| [^89] | [Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong](https://arxiv.org/abs/2612.45641) | 研究表明单次前后基准测试判断LLM智能体更改效果极不可靠——会将52-73%的无实质更改误判为性能变化，且基于总分的比较还会漏掉局限于单一任务类型的回退，因此应采用在每次运行后逐个任务类型测试的顺序门控方法。 |
| [^90] | [A Second Look at System One: What Reranking Benchmarks Miss](https://arxiv.org/abs/2612.45640) | 该研究揭示了重排序基准测试中被忽视的问题：标准评分对未判定段落不计分会严重扭曲检索系统比较的结论，而经过校准的语言模型评审小组虽比简单的“前十名安慰剂”方法更能预测真实评分，但其对差距修正的估计仍有2-4%的过冲，说明此类基准比较的结果需谨慎解读。 |
| [^91] | [A Framework for Prompt Optimization and Translation Across Foundation Models](https://arxiv.org/abs/2612.45639) | 该论文提出了一个跨基础模型的提示词适配框架，通过将提示词分解为可迁移的语义组件和模型相关的结构/接口组件，并利用预算受限的分层搜索仅优化不可迁移部分，从而在有限回归风险下保持语义契约与接口契约。 |
| [^92] | [TransLoopMPC: Model Predictive Control of Internal Computational Dynamics in Looped Transformers](https://arxiv.org/abs/2612.45637) | 本文提出TransLoopMPC框架，在不重新训练语言模型的前提下，通过模型预测控制在推理阶段调节注意力与前馈残差增益，以引导循环Transformer的内部计算动力学。 |
| [^93] | [Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges](https://arxiv.org/abs/2612.45628) | 本研究通过十项预注册实验证明，大语言模型作为新颖性评判者在表面具体性匹配时能较好区分真正新颖的陈述与泛泛之谈，但会被虚构的精确数字等呈现线索操纵而误判，且容易将晦涩冷僻误认为新颖。 |
| [^94] | [Context-Slot Priors in AI Source Selection for AEO and GEO: Controlled Measurements on One Model](https://arxiv.org/abs/2612.45621) | 该论文通过将字节级相同的来源轮换置于六个上下文槽位的受控实验，首次直接测量了AI答案引擎的槽位先验，发现来源在上下文中的位置（而非搜索排名）极大影响其被引用概率——首槽位引用率达48.8%，末槽位仅9.8%。 |
| [^95] | [Can Large Language Models Directly Construct Neural Robot Policies?](https://arxiv.org/abs/2612.45610) | 该论文提出LAW方法，让大语言模型通过权重空间编程直接设计网络架构并设置参数来构建神经机器人策略，无需梯度训练，并利用闭环执行轨迹迭代优化，在全部40个LIBERO任务上验证了其可行性。 |
| [^96] | [GATOR: What Makes Conversations Successful in Collaborative Navigation?](https://arxiv.org/abs/2612.45603) | 该研究开发了户外双人协作导航游戏GATOR，通过分析475轮游戏对话发现，仅前90秒的对话特征即可预测任务成败，揭示了互不知晓位置的向导与游客如何通过语言建立共同心智模型。 |
| [^97] | [Rootstock-1B: Training a 1B Language Model from Scratch on One Consumer GPU](https://arxiv.org/abs/2612.45579) | 研究者在单张RTX 3090消费级GPU上，用约六个月（2,689 GPU小时）从零完整训练了10.84亿参数的语言模型Rootstock-1B，其基础模型在约466亿token训练量下于十项任务中的八项超越了同等规模的Pythia-1B和OLMo-1B。 |
| [^98] | [BRACE-KV: Risk-Controlled Budget Selection for KV-Cache Compression](https://arxiv.org/abs/2612.45573) | BRACE-KV提出了一种风险受控的KV缓存预算选择框架，通过定义稳定预算需求并利用每请求单个临界分数的刻画，为每个请求自适应地选择最小缓存预算，同时控制分配不足导致性能下降的概率。 |
| [^99] | [From Prompt to Impact: A Multi-Agent System for Causal Analysis with Credibility-Gated Estimation](https://arxiv.org/abs/2612.45560) | 该论文提出CAUSA多智能体系统，通过可信度门控聚合假设诊断并在数据无法支持因果识别时拒绝估计，由确定性代码而非LLM执行所有统计决策，在628个数据集上实现了94.3%的门控正确决策率和仅1.0%的误通过率。 |
| [^100] | [Steering with a Single Token Can Change a Language Model's Choice of Strategy](https://arxiv.org/abs/2612.45557) | 仅通过在思考阶段对30个前馈通道施加与单个token输出向量对应的固定偏移，就能在不指定具体方法的情况下改变语言模型的证明策略选择，显著提高其使用反证法证明定理的比例，并在Ministral 3 8B上得到部分复现。 |
| [^101] | [Erosion Is Not Evidence of Inheritance: Separating Model Imitation from Refusal Behavior in LLMs](https://arxiv.org/abs/2612.45533) | 本研究通过12个模型矩阵的行为与表征分析发现，微调模仿其他模型仅导致极小的安全侵蚀和微弱的行为趋同，因此这种侵蚀不能被当作安全行为被继承的证据。 |
| [^102] | [Gifted Education for Capable LLMs: What Sparse Teaching Improves When Every Answer Is Right](https://arxiv.org/abs/2612.45520) | 研究表明，即使大语言模型在数学题上已达到100%正确率，借鉴英才教育的稀疏上下文教学（平均仅增加321个提示词元）仍能将生成词元减少约23%、降低延迟并缩短书写长度，显著提升解题效率。 |
| [^103] | [Financial Time-Series Generation: A Systematic Survey of Taxonomy, Evaluation, Datasets, and Open Challenges](https://arxiv.org/abs/2612.45402) | 本综述系统回顾了2021至2026年初的131项金融时间序列生成研究，提出涵盖任务形式化与算法族的两级分类体系，并梳理评估方法、数据集与开放挑战，以弥合机器学习能力与计量经济学有效性之间的差距。 |
| [^104] | [Learn from Your Better Self: On-Policy Recovery for Sparse Language Models](https://arxiv.org/abs/2612.45180) | 提出稀疏同策略蒸馏SparseOPD，以原始稠密模型作为特权教师在稀疏学生模型自身生成的轨迹上进行监督，几乎或完全恢复稀疏语言模型的推理准确率，同时保留1.73倍的推理加速。 |
| [^105] | [SuperVISOR: Visibility-Masked Pose-Heatmap Pretraining for Isolated ASL Recognition](https://arxiv.org/abs/2612.45140) | SuperVISOR通过可见性掩码姿态热图监督，仅用59小时未标注数据预训练纯RGB模型，即可在孤立美国手语识别上取得优异表现，摆脱了对大规模网络语料的依赖。 |
| [^106] | [OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws](https://arxiv.org/abs/2612.44876) | 本文提出 OrgGrid 受控基准并推导出 OrgLaw 缩放定律，证明大语言模型智能体的任务成功率与执行成本可由可测量的组织上下文维度精确预测，从而实现条件感知的最优上下文表示选择。 |
| [^107] | [Retrieval as a Local Gradient Step for Language Models](https://arxiv.org/abs/2612.44519) | 该论文证明检索查找与梯度步的对偶性，并提出梯度记忆与检索策略混合，在不遗忘旧知识的前提下获得接近持续预训练95%的新知识学习收益。 |
| [^108] | [CodeWM-RL: Training a Small Language Model to Write Executable World Models from Verifier Feedback](https://arxiv.org/abs/2612.44518) | 该论文提出 CodeWM-RL 方法，通过为世界模型程序的各部分匹配最合适的训练信号（平等加权罕见交互的重放奖励、无 RL 微调模型用于奖励预测、基于规划器有用性的选择），让小型语言模型从随机游戏日志中学会编写可执行的世界模型，显著提升规划成功率。 |
| [^109] | [RespExBench: From User Behavior to Response Experience Evaluation](https://arxiv.org/abs/2612.44511) | 该论文提出RespExBench，一个基于中文在线交互的响应体验评估基准，通过场景自适应理想状态、14项可执行评分标准和超8万条专家偏好对，将响应体验评估与偏好对齐和强化学习训练连接起来。 |
| [^110] | [HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services](https://arxiv.org/abs/2612.43893) | HyperCLOVA X Omni 是一个实用、低成本且可控的多模态智能体模型，仅凭截图即可在 24 个真实运行的韩国网站上完成 88.3% 的任务，成本仅为最佳商业模型的约二十分之一，并在多数韩文视觉语言、文本和工具使用基准上领先同类开源模型。 |
| [^111] | [Post-Training a Russian-Language Model for Corporate Documents: Experiments, Skill Transfer, and a Comparison with T-Pro 2.0](https://arxiv.org/abs/2612.43270) | 该研究通过对 Qwen3-32B 进行两阶段后训练，构建了面向俄语企业文档处理的模型 Globus，其在15项应用指标上全面超越了 T-Pro 2.0，并强调了基于内部验证集选模与语料库重建对效果提升的关键作用。 |
| [^112] | [A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning](https://arxiv.org/abs/2612.42781) | 该论文提出D2QB统一框架，通过模拟专家工作流程——将教学需求转化为个性化教学原则、构建教学知识图谱并采用重要性-相关性-多样性（IRD）选择机制进行智能知识规划——实现跨学科、可扩展的个性化题库生成。 |
| [^113] | [Hundreds of Times the Energy for Fewer Theorems: LLM Provers vs. Automated Theorem Provers in Computational Metaphysics](https://arxiv.org/abs/2612.42654) | 该论文以哥德尔本体论论证的计算形而上学形式化为基准，首次在远离Mathlib的高阶模态推理任务上系统对比LLM证明器与自动定理证明器，发现ATP以低数百倍的能耗证明了更多定理（235个对比最佳LLM的177个），且没有任何定理是仅能由LLM证明的。 |
| [^114] | [LLMs and Formal Grammar](https://arxiv.org/abs/2612.42512) | 该论文提出“理解语言 vs. 随机鹦鹉”是虚假二分法，主张LLM外部表现为有限自动机、内部实现上下文无关文法（CFG）的有界解析器，并从复杂性理论界限、形式学习理论、旋转位置编码的机制性解释及行为实验四条独立证据线索加以论证。 |
| [^115] | [COVER-DDI: A Coverage-Stratified Evaluation of LLM-Based Drug-Drug Interaction Verification](https://arxiv.org/abs/2612.40359) | 该论文提出COVER-DDI基准，通过按知识图谱覆盖度分层评估基于大语言模型的药物相互作用验证，揭示总体评分混淆了模型判别能力与覆盖度相关的标签先验，并强调需将预测与弃答策略分开评估。 |
| [^116] | [Human-Grounded User Dynamics for Evaluating and Training Tool-Calling Agents](https://arxiv.org/abs/2612.36176) | 本文基于真实人机对话形式化了六维用户交互状态，将动态用户模拟与轮次级评估统一，发现加入用户动态后智能体任务成功率下降7.97–14.95个百分点，且轮次级评估揭示了仅看最终结果会掩盖大量中间失败的“任务成功假象”。 |
| [^117] | [DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2612.34367) | 提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。 |
| [^118] | [Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary](https://arxiv.org/abs/2612.33806) | 该论文构建了覆盖105种语言、惠及全球约86.2%非英语人口的基础学习者词汇词典LexCore，据此诊断出多语言大模型分词器对基础词汇的系统性割裂问题，并提出LIFT方法加以干预改进。 |
| [^119] | [LiveAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework](https://arxiv.org/abs/2612.32383) | LiveAct是一个轻量级智能体全双工语音框架，通过将话轮控制与异步工具执行解耦，仅用1,082小时语音数据就实现了秒级即时全双工对话与长时程工具调用的结合。 |
| [^120] | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975) | 该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。 |
| [^121] | [Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance](https://arxiv.org/abs/2612.27635) | 本文揭示键量化会以由量化器对称性（而非位宽）决定的、数学上可预测的方式破坏RoPE的平移不变性，在语言模型logits中产生迁移、相位与抵消均可预测的结构化谐波，并在8个模型、48种实验条件下获得97.9%的验证一致率。 |
| [^122] | [Why Do Language Models Walk Away from Profitable Coordination?](https://arxiv.org/abs/2612.20286) | 该论文发现语言模型在概率未言明且存在小额确定收益的协调博弈中会集体弃权并损失数倍收益，其根源并非对伙伴的不信任，而是对让步连接词等话语线索所承载的前语言犹豫信号的敏感性。 |
| [^123] | [CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications](https://arxiv.org/abs/2612.18082) | CAMEL是一个基于可进化性、可扩展性、有状态性和代码即提示四大核心原则的多智能体框架，旨在通过规模化探索智能体的规模定律，并在30多个基准测试中验证了其通用性和有效性。 |
| [^124] | [Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents](https://arxiv.org/abs/2612.10320) | 该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。 |
| [^125] | [LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces](https://arxiv.org/abs/2612.09085) | 该论文基于150多名用户长达三个月收集的超过18万条真实多模态生活记录（LifeAtlas数据集），构建了包含1,300多道题目、覆盖个性化、记忆、主动式助手和多模态定位四大能力共16个任务的LifeTrail基准，首次在长周期真实生活数据上系统评估个人AI助手。 |
| [^126] | [Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor](https://arxiv.org/abs/2612.07364) | 论文揭示了自回归模型迁移到块扩散模型时因首个词元注意力锚点丢失而产生的结构性失效，并提出 ReAnchor 方法——通过让首个去噪块中的一个词元仅关注自身来充当锚点——从而恢复注意力模式，并在全部六项评估上超越标准块扩散模型。 |
| [^127] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^128] | [DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools](https://arxiv.org/abs/2612.04691) | DataSmith将多语言指令微调数据生成转化为工具增强式研究过程，让教师模型借助网络访问、语言学知识库和专家系统等外部工具先调研再生成SFT数据，在11种语言上的实验证明其优于传统的合成数据流水线。 |
| [^129] | [Distilling Model-Inherent Reasoning Circuit for Large Language Models](https://arxiv.org/abs/2612.03091) | 提出推理电路蒸馏方法，通过识别教师与学生模型内在的Transformer推理电路并对齐其衰减引发的logit变化，显式迁移教师模型的推理能力，克服了传统知识蒸馏仅匹配输出分布而忽略内部推理机制的缺陷。 |
| [^130] | [Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges](https://arxiv.org/abs/2611.40896) | 本文从对称群谱分析的角度精确刻画了顺序平均方法的盲区，证明仅靠循环轮换无法消除“先序循环”这类顺序效应，而审计恰好检测不到同一盲区，并提出反转封闭、邻接平衡的设计（如Williams平方）作为解决方案。 |
| [^131] | [MOLDCAST: Contradiction Retrieval with a Single Inner Product](https://arxiv.org/abs/2611.38271) | MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。 |
| [^132] | [ThinkMorph-SSL: Scaling Interleaved Multimodal Reasoning with Pretext Tasks](https://arxiv.org/abs/2611.32183) | ThinkMorph-SSL 提出一种两阶段自监督训练方案，将图像上色、去噪等视觉前置任务转化为无需指令的交错式多模态推理轨迹，让图像本身充当监督信号，从而在相同指令微调预算下超越仅靠指令微调的模型。 |
| [^133] | [ContextFact: Remembering Facts in Context for Long-Term Conversational Agents](https://arxiv.org/abs/2611.29155) | 提出ContextFact方法，通过在记忆构建阶段保留事实的局部上下文并分离组织跨会话证据，改进长期对话智能体的事实记忆与证据检索效果。 |
| [^134] | [PaMuk-Bench: A Parallel Multilingual Multitask Benchmark for Vision-Language Tasks](https://arxiv.org/abs/2611.27521) | 本文提出了PaMuk-Bench，一个包含超过10K条平行翻译提示（涵盖阿拉伯语、丹麦语、法语、印地语、意大利语和罗马尼亚语六种语言）的多语言多任务视觉-语言基准，用于系统评估视觉-语言模型在低资源语言上跨多种任务的表现。 |
| [^135] | [From a finite subgroup of $SO(3)$:$C_2$ leads to a Holant dichotomy](https://arxiv.org/abs/2611.24236) | 该论文提出二元签名矩阵的射影等价类可自然嵌入SO(3)的有限子群这一代数视角，据此将C₂情形划分为正规与各向同性两类，并综合运用gadget构造、分解、插值与实数化技术，证明了复值偶数元Holant框架下的复杂性二分定理。 |
| [^136] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^137] | [Coarse Semantic Blocks for Efficient Training-Free Sparse Attention](https://arxiv.org/abs/2611.04313) | 该论文提出了一种免训练的稀疏注意力方法，通过将键聚类为大粒度语义块并对选块相同的查询进行分组处理，在长上下文任务上同时实现了预填充与解码阶段的加速和准确率提升。 |
| [^138] | [ConstraintMatch: Compositional Image-Text Matching through Constrained Regional Evidence Selection](https://arxiv.org/abs/2611.00784) | ConstraintMatch是一种免训练的推理方法，通过比较实体内共享区域与独立区域选择之间的分数差距，将实体级区域一致性转化为显式匹配代价，从而修正图文匹配中属性-实体绑定错误的问题。 |
| [^139] | [Self-Evolution Reasoner: Continuous Optimization via Policy-Intrinsic Exploration and Exploitation](https://arxiv.org/abs/2610.34137) | 提出自进化策略优化（SEPO）框架，利用标签从策略自身引出正确推理以实现引导性探索和分布内利用，克服RLVR与自监督蒸馏方法固有的探索瓶颈，从而驱动大语言模型推理能力的持续自我进化。 |
| [^140] | [TRIAD: Benchmarking Omni-Modal Ambiguity in Multimodal Large Language Models](https://arxiv.org/abs/2610.30841) | 提出了TRIAD——一个全模态歧义消解基准，通过精心构建的文本-图像-音频三元组（只有三者齐全才有唯一答案）测试多模态大语言模型的跨模态歧义消解能力，并揭示现有全模态系统的条目级性能无法等同于真正的歧义消解能力。 |
| [^141] | [Stable Signer V3: 4D Deformable Primitive Splatting Is All You Need for Sign Language Production](https://arxiv.org/abs/2610.24926) | Stable Signer V3基于4D可变形图元泼溅技术，通过共享面部图元泼溅、测试时身体图元泼溅和隧穿超分辨率三项创新，显著提升了手语虚拟形象的表情丰富度、身体变形准确性和高分辨率细节保真度。 |
| [^142] | [OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners](https://arxiv.org/abs/2610.24087) | 该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。 |
| [^143] | [Literal Lock-In: How Test Language Shifts Literal Attraction in Typed Decision Models on Bengali Idioms](https://arxiv.org/abs/2610.22526) | 该论文发现，将字面义释义混入选项列表会强烈吸引各类非生成式决策模型（占其剩余孟加拉语错误的65%至96%），且这种“字面锁定”效应在孟加拉语中比英语强1.9至6.4倍，表明此类失败主要取决于测试语言而非模型能力。 |
| [^144] | [Learning Perception to Action Rules through Reinforcement Learning for Theory-of-Mind Reasoning](https://arxiv.org/abs/2610.19796) | 本文提出利用GRPO强化学习让模型学习显式的“感知到行动”规则来改进大语言模型的心智理论推理，其效果超越提示、监督微调和思维推理方法，且所生成的规则可作为可迁移知识提升其他模型（如GPT-4o-mini）的性能。 |
| [^145] | [Strong yet Controllable LLM Abstention without Learning to Abstain](https://arxiv.org/abs/2610.16318) | 论文通过分解弃答的风险发现弃答训练的优势主要来自更强的回答能力而非区分能力，据此提出TAPS方法：只需标准后训练加上现成置信度估计器进行事后选择，即可达到与弃答训练相当的性能，同时保持覆盖率可控。 |
| [^146] | [Hierarchical Continuous Diffusion Language Models](https://arxiv.org/abs/2610.02193) | 提出分层连续扩散语言模型HC-DLM，在单一去噪过程中将离散词元生成与连续潜在轨迹耦合，训练目标源自词元似然的变分界，同时克服了离散扩散模型并行解码时独立性采样瓶颈以及连续扩散模型与有效词元配置脱节的问题。 |
| [^147] | [Beyond Oracle Communication: Benchmarking Interactive Intent Alignment Under Miscommunication and Evolving User Intent](https://arxiv.org/abs/2609.38604) | 该论文提出了“交互式意图对齐”这一新任务设定，并构建了Drift-Bench++基准和GRIP评估协议，用于评测LLM智能体在用户沟通不完美、意图静默漂移且耐心有限等现实条件下恢复并持续追踪用户意图的能力。 |
| [^148] | [Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs](https://arxiv.org/abs/2609.26796) | Flash-dLLM是一个无需训练的扩散大语言模型推理加速框架，它将GPU内存I/O识别为主要瓶颈，通过I/O感知的融合KV缓存内核减少冗余内存移动，并结合并行解码机制实现快速且内存高效的推理。 |
| [^149] | [Beyond Outcomes: Dual-View Relational Learning for Efficient Agent Benchmarking](https://arxiv.org/abs/2609.18909) | DualViewEval通过联合建模任务结果与执行过程的双视角关系实现智能体基准测试高效压缩，仅需20个任务即可实现24-40倍压缩并准确预测完整基准得分。 |
| [^150] | [The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement](https://arxiv.org/abs/2609.11873) | 本文提出递归自我改进（RSI）概念及其从改进执行自主性到递归元改进的发展路线图，通过Headroom-Closed指数揭示现有大语言模型的局限，并结合行业实践识别出实现真正AI自我改进的关键挑战。 |
| [^151] | [What Does MMLU Actually Measure? A Psychometric Audit of Difficulty Structure in Aggregate Benchmark Scores](https://arxiv.org/abs/2609.09372) | 本研究通过项目反应理论和心理测量学分析证明，MMLU 聚合分数主要测量模型的事实检索能力而非推理能力，且其难度结构在 STEM 与非 STEM 分区之间不可迁移，导致排行榜排名更多反映非 STEM 表现。 |
| [^152] | [The Visual Insensitivity Gap: Diagnosing When Vision-Language Models Fail to Use Visual Evidence](https://arxiv.org/abs/2609.00868) | 该论文发现“视觉不敏感性差距”现象——在40%–97%的多模态基准样本上，模糊与问题相关的关键视觉区域几乎不改变VLM的输出，并证明这种不敏感性是样本层面的属性（跨模型VSI排名显著相关），即使各模型的视觉编码器本身实际上能够检测到这些扰动。 |
| [^153] | [Intent Speaks Louder: Controllable User Simulation Beyond Response Imitation](https://arxiv.org/abs/2608.09420) | 提出 UserIDA 框架，将用户模拟中的局部交互意图作为显式逐轮指令与语言表达解耦，通过六分类意图接口、指令条件生成和意图校准的强化学习策略优化，实现了超越单纯响应模仿的可控用户模拟。 |
| [^154] | [DUD: Decoupled Update Dynamics for Reliable Uncertainty Quantification in Large Language Models](https://arxiv.org/abs/2608.03411) | 该论文提出DUD框架，通过噪声诱发的因果干预将前馈网络（FFN）与注意力模块的更新动态显式解耦，量化两者各自的独立恢复能力，从而捕捉记忆与上下文不匹配等细粒度机制冲突，实现更可靠的大语言模型不确定性量化。 |
| [^155] | [GROW: Group-Relative Advantage-Weighted On-Policy Reinforcement Learning of Autoregressive-Diffusion Text-to-Speech model](https://arxiv.org/abs/2608.03215) | GROW提出了一种基于组相对优势加权的在线策略强化学习框架，通过直接用优势值重新加权流匹配目标来提升文本到语音模型，避免了传统方法中ODE转SDE带来的随机扰动和计算开销。 |
| [^156] | [Would You Walk to the Car Wash? Salience Bias in LLM Commonsense Reasoning](https://arxiv.org/abs/2607.28478) | 该论文提出SaliTrap基准，揭示了大语言模型中的“显著性偏差”——模型会被显著但与任务无关的细节（如数值）吸引而忽视任务的隐含前提条件，在12个模型中最高的陷阱规避率也仅为54.8%，且干扰数值越多表现越差。 |
| [^157] | [CoSA: Accelerating Long-Context Inference via Proxy-Kernel Co-Designed Sparse Attention](https://arxiv.org/abs/2607.25291) | CoSA通过内核感知代理与有序跳过内核的协同设计，提出了一种免训练的两阶段稀疏注意力方法，即使在极低预算下也能保持模型精度，从而加速长上下文推理。 |
| [^158] | [Let Me Look at You: Advanced Facial Expression Modeling for Conversational Speech Synthesis](https://arxiv.org/abs/2607.24430) | 该论文提出FacialTalker，一个基于大语言模型的面部表情感知对话语音合成框架，通过AUTokenizer单码本视觉分词器将面部表情编码为紧凑token，使语音合成系统能够利用面部表情中的情感线索生成更具同理心的语音。 |
| [^159] | [JOR-Bench: A Japanese-English Operations Research Benchmark Revealing Language-Conditioned Failure Modes in LLMs](https://arxiv.org/abs/2607.16777) | JOR-Bench是一个包含1,319个问题的日英双语运筹学基准测试，研究发现尽管大语言模型在两种语言上的总体准确率相近，但它们在不同语言下会表现出各自特有的执行错误和答案目标错误模式。 |
| [^160] | [Are Arithmetic Heuristic Neurons Form-Invariant? A Mechanistic Analysis of Symbols, Text, and Code in LLMs](https://arxiv.org/abs/2607.16693) | 研究发现大语言模型中存在一组跨符号算术、自然语言应用题和Python代码共享的算术启发式神经元，且该共享回路对后层算术计算既是必要的也是充分的。 |
| [^161] | [Weak-to-Strong Generalization via Direct On-Policy Distillation](https://arxiv.org/abs/2607.05394) | 本文提出直接同策略蒸馏（Direct-OPD），通过在廉价的小模型上执行强化学习，并将其强化学习前后策略的对数比值作为强模型学生的密集隐式奖励，以低成本实现弱到强的能力迁移。 |
| [^162] | [Tastes without distinction: silicon samples and the synthetic construction of tastes](https://arxiv.org/abs/2606.30085) | 该研究用大语言模型生成55万余个模拟SPPA调查受访者的“硅基替身”，发现其文化品味只是人类品味的高度风格化摹本，呈现“超级杂食性”等系统性偏差，无法忠实再现人类品味的真实分布与区隔。 |
| [^163] | [How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring](https://arxiv.org/abs/2606.25487) | 该论文揭示了LLM越狱攻击成功率（ASR）评估中两类自动化评判者的严重不可靠性：专用分类器过度标记而LLM评判者召回率波动大，且两者在对抗攻击下鲁棒性极差。 |
| [^164] | [Beyond WMT: Building Compact Open-Source Models for Real-World Japanese-English Translation](https://arxiv.org/abs/2606.21413) | 该论文提出CAT-Translate系列开源日英双向翻译模型（0.8B至7B参数），通过精选合成平行数据、两阶段监督微调与多目标GRPO训练，在商业、法律、医疗、金融和专利等真实场景基准上，7B版本在可下载的7B参数以下模型中取得最高宏平均BLEU分数，并以宽松许可开源发布了模型与训练数据。 |
| [^165] | [Enhancing Speech Recognition with Conversations That Never Happened](https://arxiv.org/abs/2606.03957) | 该论文提出一种将大语言模型生成的场景级对话通过TTS合成为多说话人模拟对话的数据增强流程，有效缓解低资源语言对话式语音识别训练数据稀缺问题并显著提升识别性能。 |
| [^166] | [Beyond Isolated Behaviors: Hierarchical User Modeling for LLM Personalization](https://arxiv.org/abs/2606.02300) | 该论文借鉴布迪厄的实践理论提出PHF层次化框架，将用户行为按实践、惯习、场域三个社会学界定的层次进行结构化建模，并通过轻量级模型无关的PHF_Compass实现在LaMP基准上显著改进了LLM个性化。 |
| [^167] | [When Should Models Change Their Minds? Contextual Belief Management in Large Language Models](https://arxiv.org/abs/2605.30219) | 该论文提出情境信念管理（CBM）新任务及BeliefTrack封闭世界基准，用以精确评估大语言模型在长时程交互中维护、更新和隔离信念状态的能力，并通过信念状态奖励的强化学习将三类失败率平均降低70.9%。 |
| [^168] | [Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels](https://arxiv.org/abs/2605.29800) | 由9个前沿LLM组成的评审小组因模型在相同项目上犯相同错误，实际仅提供约2个独立投票的信息量，其准确率比独立投票理想状态低8至22个百分点，且最佳单个模型可媲美甚至超越整个小组。 |
| [^169] | [Harmony in Diversity: Multi-domain Contrastive Policy Optimization for Large Reasoning Models](https://arxiv.org/abs/2605.25443) | 提出多域对比策略优化（MCPO）方法，通过在关键推理片段上应用对比学习，实现跨领域的知识共享与竞争的平衡，从而缓解混合领域强化学习中不同领域间的能力权衡问题，使单个大型推理模型的多领域性能得以匹配甚至超越单领域训练。 |
| [^170] | [Learn-by-Wire Training Control: A Framework for Supervising and Verifying Optimizer Updates](https://arxiv.org/abs/2605.19008) | 该论文提出 Learn-by-Wire 框架，通过独立重算预期权重与优化器状态、并对比更新前后在相同样本上的损失，来监督和验证优化器更新是否被正确执行。 |
| [^171] | [EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective](https://arxiv.org/abs/2605.18421) | 该论文提出了首个从自我进化视角出发、沿记忆范围与记忆内容两个维度系统评估LLM智能体记忆能力的统一基准EvoMemBench，并通过对比15种记忆方法与长上下文基线，揭示出当前记忆系统尚无通用解决方案。 |
| [^172] | [Multi-LLM Systems Exhibit Robust Semantic Collapse](https://arxiv.org/abs/2605.17193) | 交互式多LLM系统会自发出现稳健的“语义坍缩”现象——词汇虽多样但语义系统性趋同，且十三种干预手段均无法可靠恢复语义多样性。 |
| [^173] | [OceanPile: A Large-Scale Multimodal Ocean Corpus for Foundation Models](https://arxiv.org/abs/2605.00877) | 提出OceanPile——面向海洋基础模型的大规模多模态语料库，通过统一整合声纳、水下图像等多源海洋数据，突破海洋数据碎片化、高噪声、弱标注且缺乏语义对齐的数据瓶颈。 |
| [^174] | [Initialisation Determines the Basin: Efficient Codebook Optimisation for Extreme LLM Quantization](https://arxiv.org/abs/2604.08118) | 该论文揭示了极端量化中贪心顺序初始化因表征压力与顺序码本耦合的相互作用导致不可逆的质量损失，并提出基于Hessian加权马氏距离的输出感知广义EM初始化方法OA-EM，在2比特量化下持续显著降低困惑度。 |
| [^175] | [OdysseyArena: Benchmarking Large Language Models For Long-Horizon, Active and Inductive Interactions](https://arxiv.org/abs/2602.05843) | 提出OdysseyArena基准，通过形式化四个基元将智能体评估重新聚焦于长时程、主动和归纳式交互，并建立包含120个任务的OdysseyArena-Lite来衡量智能体从经验中自主发现潜在转换规律的能力。 |
| [^176] | [Lost in Space? VLMs Know Spatial Relations but Lose Them Across Views](https://arxiv.org/abs/2601.22228) | 该论文构建了基于真实RGB-D序列的跨视角相机运动推断基准VRRPI-Bench及诊断工具VRRPI-Diag，揭示现有视觉语言模型在跨视角空间理解上普遍处于或低于随机水平，即使最强的GPT-5也仅达0.66 Macro-F1，且空间微调无法弥补该缺陷。 |
| [^177] | [Finding What Matters: Anchoring Context Knowledge with Evolving Indices for Iterative Retrieval](https://arxiv.org/abs/2601.16462) | 提出了KAIR框架，通过在迭代检索中逐步演化知识索引来锚定关键证据，引导大语言模型定位重要信息、评估知识充分性并优化后续查询，从而提升多跳场景下RAG的性能。 |
| [^178] | [A Safety Report on GPT-5.2, Gemini 3 Pro, Qwen3-VL, Grok 4.1 Fast, Nano Banana Pro, and Seedream 4.5](https://arxiv.org/abs/2601.10527) | 该报告对六个前沿AI模型在语言、视觉语言和图像生成三个维度上进行了统一协议下的综合安全评估，揭示了高度不均衡的安全格局，其中GPT-5.2的安全表现最为强劲且均衡。 |
| [^179] | [Illusions of Confidence? Diagnosing LLM Truthfulness via Neighborhood Consistency](https://arxiv.org/abs/2601.05905) | 该论文提出邻域一致性信念（NCB）这一结构化的信念鲁棒性度量，揭示出即使自洽性完美的大模型回答也会在轻微上下文干扰下崩溃，并据此提出了结构感知训练（SAT）来增强模型在扰动下的真实性。 |
| [^180] | [Entropy Equilibrium Sampling: Tuning-Free Truncation for Language Model Decoding](https://arxiv.org/abs/2512.00789) | 提出了一种基于信息论的无调参解码方法熵均衡采样（EES），通过首次穿越规则动态确定候选集大小，无需调整截断超参数即可在不同温度设置下实现稳健性能，并在保持多样性的同时取得与调优基线相当的准确率。 |
| [^181] | [Toward Robust Multilingual Adaptation of LLMs for Low-Resource Languages](https://arxiv.org/abs/2510.14466) | 提出了LiRA即插即用框架，通过Arca锚定表示组合架构和LaSR语言耦合语义推理器两个组件，仅需轻量级微调即可增强大语言模型在低资源语言上的表示稳定性与跨语言理解、检索和推理能力。 |
| [^182] | [Revisiting Entropy Regularization: Adaptive Coefficient Unlocks Its Potential for LLM Reinforcement Learning](https://arxiv.org/abs/2510.10959) | 本文提出自适应熵正则化框架，通过动态调整熵系数维持策略熵在适度范围内，有效解决了RLVR训练中的熵坍缩问题，释放了熵正则化在大语言模型强化学习中的真正潜力。 |
| [^183] | [OceanGym: A Benchmark Environment for Underwater Embodied Agents](https://arxiv.org/abs/2509.26536) | OceanGym是首个面向水下具身智能体的综合性基准环境，涵盖八个真实任务领域和基于多模态大语言模型的统一智能体框架，实验揭示当前最先进的智能体与人类专家之间仍存在显著差距。 |
| [^184] | [Conversational DNA: A Visual Language and Interactive Atlas of Human and AI Dialogue](https://arxiv.org/abs/2508.07520) | 本文提出“对话DNA”，一种通过说话者链、话步标记和有向配对来可视化人类与AI对话结构的视觉语言与交互式图集，其引入的目标对应关系使对话结构检索的precision@5从58.8%显著提升至77.2%。 |
| [^185] | [Survey of NLU Benchmarks Diagnosing Linguistic Phenomena: Why not Standardize Diagnostics Benchmarks?](https://arxiv.org/abs/2507.20419) | 本文全面综述了英语、阿拉伯语和多语言NLU基准测试中的诊断数据集及其覆盖的语言现象，比较了各基准测试的优势与局限，并呼吁对诊断基准进行标准化。 |
| [^186] | [ZINA: Multimodal Fine-grained Hallucination Detection and Editing](https://arxiv.org/abs/2506.13130) | 该论文提出了多模态细粒度幻觉检测与编辑的新任务及ZINA方法，能够细粒度识别多模态大语言模型的幻觉片段、将错误分为六类并给出修改建议，并构建了VisionHall数据集用于该任务的训练与评估。 |
| [^187] | [HAIC: Improving Human Action Understanding and Generation with Better Captions for Multi-modal Large Language Models](https://arxiv.org/abs/2502.20811) | 提出两阶段数据标注流程，构建了高质量人类动作视频字幕训练集HAICTrain（126K视频-字幕对）和评测集HAICBench（412个视频-字幕对及2000个问答对），以提升多模态大语言模型对人类动作的理解与生成能力。 |
| [^188] | [Multi-Record Web Page Information Extraction From News Websites](https://arxiv.org/abs/2502.14625) | 本文创建了首个面向俄语新闻列表页信息提取任务的大规模开放数据集，包含13,120个网页，在规模、复杂性及属性多样性上显著超越现有数据集，填补了多记录列表页研究的空白。 |
| [^189] | [NewsXLM: A Multilingual Dataset and Model for Information Extraction from News Web Pages](https://arxiv.org/abs/2502.02167) | 该论文提出了首个大规模多语言新闻网页属性提取数据集NewsXLM，涵盖56种语言、759个网站的29,081个标注页面，并附带模型评估，突破了现有提取方法仅适用于英文的局限。 |
| [^190] | [Generative Expressive Conversational Speech Synthesis](https://arxiv.org/abs/2407.21491) | 该论文提出GPT-Talker——一种利用GPT将多轮对话的多模态历史信息建模为离散token序列的生成式会话语音合成系统，无需复杂架构设计即可生成风格恰当、自然且富有表现力的对话语音。 |
| [^191] | [ALTO: An Efficient Network Orchestrator for Compound AI Systems](https://arxiv.org/abs/2403.04311) | ALTO是一个网络编排器，针对生成语言模型的优化机会，实现了高吞吐量和低延迟，同时解决了流式中间输出的两个新挑战：正确性和负载平衡。 |
| [^192] | [Towards Comprehensive Vietnamese Retrieval-Augmented Generation and Large Language Models](https://arxiv.org/abs/2403.01616) | 该论文旨在推动越南语言理解和生成方面的进展，通过开发和分享开放数据集和预训练模型，特别是针对越南语检索增强生成和大型语言模型。 |
| [^193] | [AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba](https://arxiv.org/abs/2106.01686) | AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。 |
| [^194] | [The Expressive Power of Low-Rank Adaptation.](http://arxiv.org/abs/2310.17513) | 本文分析了低秩适应（LoRA）的表达能力，证明了对于全连接神经网络，当LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度）时，LoRA可以使任何模型f准确表示任何较小的目标模型f。对于Transformer网络，通过rank-（嵌入大小/ 2）的LoRA适配器可以使任何模型适应于相同大小的目标模型。 |

# 详细

[^1]: 基于4D运动证据的视频理解

    Grounding Video Understanding in 4D Motion Evidence

    [https://arxiv.org/abs/2612.47136](https://arxiv.org/abs/2612.47136)

    该论文提出一个无需训练的框架，通过查询定位、物体初始化点跟踪和相机运动分析，从冻结的4D感知模型中构建以查询为基础的运动证据，为视觉-语言模型提供显式的运动推理依据。

    

    尽管视频理解领域近期取得了诸多进展，视觉-语言模型（VLMs）在理解和推理运动方面仍然存在困难。一个关键挑战是确定场景在各帧之间如何变化，并将这些动态变化与问题所引用的物体和事件联系起来。为应对这一挑战，我们提出了一个无需训练的框架，将视频理解锚定于来自冻结的4D感知模型的运动证据。我们的查询定位方法可随时间推移定位相关物体，而基于物体初始化的点跟踪则建立帧间的对应关系。这些对应关系支持测量这些物体的运动及其在视频中的变化。我们进一步纳入相机运动信息，并将这些互补的观测组织成以查询为基础的运动证据。通过将几何测量与问题中的物体和事件相连接，该证据为VLMs提供了运动推理的显式基础。

    arXiv:2612.47136v1 Announce Type: cross  Abstract: Despite recent advances in video understanding, vision-language models (VLMs) still struggle to understand and reason about motion. A key challenge is establishing how a scene changes across frames and connecting those dynamics to the objects and events referenced by a question. To address this challenge, we propose a training-free framework that grounds video understanding in motion evidence from a frozen 4D perception model. Our query grounding localizes the relevant objects over time, while object-initialized point tracking establishes correspondences across frames. These correspondences support measuring the motion of these objects and how it changes over the video. We further incorporate camera motion and organize these complementary observations into query-grounded motion evidence. By connecting geometric measurements to the objects and events in the question, this evidence provides VLMs with an explicit basis for motion reasonin
    
[^2]: 民主化AI安全训练：一种部署于语言模型的联邦推理护栏框架

    Democratizing AI Safety Training: A Framework for Federated Inference Guardrail Deployed on Language Models

    [https://arxiv.org/abs/2612.47121](https://arxiv.org/abs/2612.47121)

    本文提出联邦推理护栏框架，让各分布式LLM部署只需共享推理时捕获的激活统计量，以单轮闭式方式协作构建共享安全护栏，无需共享提示或数据即可实现与集中训练相当的防护效果。

    

    大型语言模型被广泛用于分布式推理场景，其中模型的多个独立实例各自服务不同的用户，例如医院各病房中由LLM驱动的设备，或多智能体系统中的各个智能体。理想情况下，每个实例都需要基于标注数据集中训练得到的安全护栏。然而，由于隐私和数据共享的限制，这些数据往往无法在不同部署之间流通；同时，专门的护栏模型通常过于庞大，难以与小型本地部署模型一同运行。因此，本文提出了联邦推理护栏，这是一个框架：各LLM部署方贡献其在推理过程中捕获的、覆盖有害与良性数据类别的激活统计信息，以闭式解和单轮通信的方式构建共享护栏，无需共享提示词，也无需迭代优化。在两个模型族和三个安全任务上，FIG的性能与集中训练的探针相当。

    arXiv:2612.47121v1 Announce Type: cross  Abstract: Large Language Models (LLMs) are widely used for distributed inference, where separate instances of the model, each serving their own users, such as LLM-powered devices across a hospital's wards or agents from a multi-agent system. Ideally, each of these instances needs safety guardrails trained centrally on labelled data. However, these data are often inaccessible across deployments due to privacy and data-sharing constraints and dedicated guard models are often too large to run alongside small, locally deployed models. Hence, this paper presents Federated Inference Guardrail (FIG), a framework in which LLM deployments contribute their activation statistics across harmful and benign data classes captured during inference to build a shared guardrail in a closed form and in a single round, without prompt sharing and with no iterative optimizations. Across two model families and three safety tasks, FIG matches a centrally trained probe o
    
[^3]: EchoCUA：基于Token与屏幕截图无损推测的计算机使用智能体加速方法

    EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots

    [https://arxiv.org/abs/2612.47105](https://arxiv.org/abs/2612.47105)

    EchoCUA通过复用先前响应进行Token级推测解码，并将动作后的界面等待时间转化为对候选屏幕截图的推测性提前推理，实现了对计算机使用智能体的无损加速。

    

    计算机使用智能体（CUA）在多模态大语言模型调用与等待图形界面更新的动作后延迟之间交替运行。现有的CUA在解码过程中会生成重复输出，并依赖固定的动作后等待时间，这导致其效率低下且GPU利用率不足。为解决这些瓶颈，我们提出了EchoCUA，一个无损加速系统，它复用先前的响应来加速解码，并将动作后的等待时间重新用于推测性的提前推理。在解码阶段，EchoCUA将从先前响应中检索到的候选续写与来自轻量级草稿模型的候选续写合并为一棵推测树，并在单次前向传播中完成验证。在每次执行动作后，EchoCUA采用自适应视觉稳定机制及时释放屏幕截图，同时并发地对共享上下文进行预填充，并针对候选截图启动推测性推理。在OSWorld和MobileWorld上的实验表明，EchoCUA实现了1.55倍-（原文截断）

    arXiv:2612.47105v1 Announce Type: cross  Abstract: Computer-use agents (CUAs) alternate between multimodal LLM calls and post-action waits for the graphical interface to update. Existing CUAs generate repetitive outputs during decoding and rely on fixed post-action delays, making them inefficient and leaving the GPU underutilized. To address these bottlenecks, we introduce EchoCUA, a lossless acceleration system that reuses earlier responses to accelerate decoding and repurposes post-action waits for speculative early inference. During decoding, EchoCUA merges candidate continuations retrieved from earlier responses with those from a lightweight draft model into a speculation tree verified in a single forward pass. After each action, EchoCUA uses adaptive visual stabilization to release screenshots promptly while concurrently prefilling shared context and launching speculative inference on candidate screenshots. Experiments on OSWorld and MobileWorld show that EchoCUA achieves a 1.55x-
    
[^4]: 使用知识增强的基于Transformer的模型提取药物不良事件

    Extraction of Adverse Drug Events Using Knowledge-enhanced Transformer-based Models

    [https://arxiv.org/abs/2612.47103](https://arxiv.org/abs/2612.47103)

    本文提出两种创新方法——利用生物医学知识图谱的嵌入空间映射指导模型训练，以及利用GPT进行数据增强从大语言模型中蒸馏知识——显著提升了药物不良事件提取的准确性和内存效率。

    

    药物不良事件（ADEs）对患者安全构成重大挑战，需要先进的方法从临床笔记中识别和提取它们。我们研究了两种提高ADE提取的创新方法。第一种方法使用生物医学知识图谱通过嵌入空间映射来指导模型训练。第二种方法使用GPT来增强训练数据，从而从大语言模型（LLM）中提炼知识。在2018年n2c2数据集上的大量实验表明，两种方法都能改善ADE检测，同时保持或提高模型效率。我们的研究结果表明，整合外部知识并使用大语言模型进行数据增强可以显著提高ADE提取的准确性和内存效率。

    arXiv:2612.47103v1 Announce Type: new  Abstract: Adverse drug events (ADEs) pose a significant challenge to patient safety and call for advanced methods to identify and extract them from clinical notes. We investigate two innovative approaches to improving ADE extraction. The first uses biomedical knowledge graphs to guide model training through embedding space mapping. The second uses GPT to augment the training data and thereby distill knowledge from a large language model (LLM). Extensive experiments on the 2018 n2c2 dataset demonstrate that both approaches improve ADE detection while maintaining or improving model efficiency. Our findings suggest that integrating external knowledge and using LLMs for data augmentation can significantly improve both the accuracy and the memory efficiency of ADE extraction.
    
[^5]: 合成胼胝体：超越“柏拉图之钥”与“世界秩猜想”的生成式仿射中继

    Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture

    [https://arxiv.org/abs/2612.47086](https://arxiv.org/abs/2612.47086)

    该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。

    

    大多数可解释性方法通过局部探针集合或单一行为干预来审视语言模型，这使得难以研究模型的整体潜在空间如何支撑正在进行的计算。我们提出了“合成胼胝体”，这是一种生成式仿射中继，通过单个静态仿射映射 $z_t = Wx_t + b$ 将一个冻结语言模型的早期层连接到另一个模型的上层。借助严格因果的跨分词器对齐，以及经冻结读取器进行的全词表输出 KL 蒸馏，我们在不更新任何骨干网络的情况下，桥接了来自不同模型家族、分词器、注意力架构和规模（最高达 310 亿参数）的冻结模型。与以往仅限于困惑度或多选题评分的缝合方法不同，我们的中继能够在要求苛刻的推理基准上以接近原生的质量进行自主生成——在 300 亿参数规模上于 GSM8K 达到 82.2%，并凭借纯蒸馏在各个规模上于 MATH-500 达到 75.8%……（原文摘要在此处截断）

    arXiv:2612.47086v1 Announce Type: cross  Abstract: Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure dist
    
[^6]: 虚假证人：无关事实何时改变 Transformer 的答案

    False Witnesses: When Irrelevant Facts Change Transformer Answers

    [https://arxiv.org/abs/2612.47085](https://arxiv.org/abs/2612.47085)

    本文提出“虚假证人”概念，证明提示中关于无关实体的真实事实会误导 Transformer 跟随错误建议（概率从 20.1% 翻倍至 41.3%），并通过激活修补揭示其背后的注意力机制。

    

    arXiv:2612.47085v1 公告类型：cross 摘要：一个关于错误实体的真实事实可以引导 Transformer 得出错误答案。我们在一个受控的两步推理任务中研究这一失败现象，该任务组合了两个独立的随机函数：第一步将查询的实体映射到一个中间值，第二步将该中间值映射到最终答案。提示中包含一个可选建议，用于提出中间值。我们将关于另一个实体、却与错误建议相符的真实第一步关系称为“虚假证人”。我们的等函数测试在改变该关系是否存在的同时，保持每个实体的正确最终答案不变。在从不同随机种子训练并在训练中途测试的 16 个两层 Transformer 上，添加虚假证人使模型跟随错误建议的平均比率从 20.1% 升至 41.3%。激活修补（activation patching）定位出了这一效应背后的注意力机制：查询-键匹配偏向于无关实体，其值向量（原文在此处截断）……

    arXiv:2612.47085v1 Announce Type: cross  Abstract: A true fact about the wrong entity can steer a transformer toward a wrong answer. We study this failure in a controlled two-step reasoning task that composes two independent random functions. The first maps the queried entity to an intermediate value, and the second maps this value to the final answer. An optional suggestion in the prompt proposes the intermediate value. We call a true first-step relation about another entity that matches an incorrect suggestion a false witness. Our equal-function test changes whether this relation is present while preserving every entity's correct final answer. Across 16 two-layer transformers trained from different seeds and tested halfway through training, adding a false witness raises the mean rate of following the incorrect suggestion, from 20.1% to 41.3%. Activation patching identifies the attention mechanism behind this effect. Query-key matching favors the irrelevant entity, and its value vecto
    
[^7]: 重新思考大语言模型中的评估意识：我们究竟在测量什么？

    Rethinking Evaluation Awareness in LLMs: What are we Measuring?

    [https://arxiv.org/abs/2612.47083](https://arxiv.org/abs/2612.47083)

    当前的评估意识基准可能测量的只是基准自身的表面对比特征（如提示语域差异），而非模型中真实存在且可共享的评估意识现象。

    

    大语言模型通常能够识别出自己正在被评估，并欺骗性地“隐藏”其能力，从而削弱人类监督。近期的研究使用标准的可解释性工具来监测和调控这种评估意识（EA）。然而，这些工具只有在EA基准所捕捉的表征满足以下条件时才有用：与提示语域等输入混淆因素解耦、足够集中以便于控制、在不同基准之间共享以泛化到陌生环境，并被模型因果性地使用。我们通过语域对照（register controls）来检验这一点——语域对照在不使用评估相关词汇的情况下模拟基准的表面对比。在两个推理模型家族上的实验显示，对照在监测、几何结构以及部分调控方面与基准不相上下，且各基准与对照的一致性高于它们彼此之间的一致性。因此，当前的EA基准可能测量的是它们自身的对比特征，而非一个共同的现象。

    arXiv:2612.47083v1 Announce Type: cross  Abstract: Large language models can often recognise when they are being evaluated and deceptively `hide' their capabilities, undermining human oversight. Recent work monitors and steers this evaluation awareness (EA) with standard interpretability tools. However, such tools are only useful if EA benchmarks capture a representation that is disentangled from input confounds such as prompt register, concentrated for easy control, shared across benchmarks to generalise to unfamiliar environments, and causally used by the model. We test this against register controls, which mimic the benchmarks' surface contrasts without evaluation vocabulary. Across two reasoning-model families, the controls rival the benchmarks in monitoring, geometry and, partly, steering, and benchmarks align more with them than with each other. Current EA benchmarks might thus measure their own contrasts rather than a shared phenomenon.
    
[^8]: 需经机加工：面向工业治理文档的可靠生成式人工智能框架

    Shall be machined: A Framework for Reliable Generative AI over Industrial Governance Documentation

    [https://arxiv.org/abs/2612.47078](https://arxiv.org/abs/2612.47078)

    本文提出了一个即插即用框架，通过系统评估多种提示策略下大语言模型在工业治理文档自支持问答中的表现，以降低高风险敏感决策中低质量回答带来的风险。

    

    对利用生成式AI日益高涨的兴趣，使大语言模型（LLM）成为当前众多信息获取与认知卸载任务解决方案的核心。尽管这些模型在满足许多此类需求时似乎展现出先进的能力，但LLM自身的局限性也持续引发着相应的研究关注。这些缺陷的影响延伸到了某些应用领域，在这些领域中，LLM生成预测的严格质量对于规避风险的决策至关重要。在这一问题空间中，我们提出了一个即插即用框架，用以研究LLM在采用丰富多样的提示策略组合进行自支持问答时的性能表现，旨在降低面向高度敏感决策时因低质量回答而带来的风险暴露。我们在来自工业领域真实案例的测试集上开展了严格的实验。

    arXiv:2612.47078v1 Announce Type: new  Abstract: A highly increasing interest for exploiting Generative AI has placed large language models (LLMs) at the center of many current solutions to a variety of information access and cognitive offloading tasks. Although these models seem to exhibit advanced capabilities in solving many of these needs, the limitations of LLMs sustain a comparable level of research interest. The implications of these drawbacks extend to domains of application where the strict quality of the predictions generated by LLMs becomes crucial for risk-averse decision making. Within this space of problems, we propose a plug-and-play framework to study the performance of LLMs for a rich ensemble of prompting strategies when approaching self-supported question answering, aimed at reducing the exposure to the risk associated with subpar responses for highly sensitive decisions. A rigorous experimentation is carried out over a test collection of realistic cases from industr
    
[^9]: Bifocal：面向长上下文投机解码的解耦式近端私有与远端共享KV草拟方法

    Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding

    [https://arxiv.org/abs/2612.47059](https://arxiv.org/abs/2612.47059)

    提出BIFOCAL方法，通过为近端token维护O(1)私有环形缓冲区，并借助目标模型的一层作为无参数选择器直接读取目标缓存中的远端KV，在不维护完整KV缓存的情况下解决长上下文投机解码中的内存与上下文权衡问题。

    

    投机解码通过将轻量级草拟器与并行的目标模型验证相结合，加速大语言模型的推理。在长上下文场景中，高接受率依赖于远距离上下文，由此产生了内存与上下文之间的权衡：O(1)滑动窗口草拟器会丢弃长距离证据，而全历史草拟器则需维护O(L)的键值（KV）缓存，这会挤占并发的GPU请求，或需要卸载到主机内存。为了解决这一权衡，我们提出了BIFOCAL，它为近处token保留一个O(1)的私有环形缓冲区，同时利用目标模型的一层作为无参数选择器，直接从目标缓存中读取远距离KV。对于多头潜在注意力（MLA）目标模型，MLA版BIFOCAL草拟器在近端与远端状态之间共享同一种压缩布局。然而，MLA草拟在大批量场景下可能增加计算受限的开销，且未对齐的近远KV混合方式仅适用于MLA目标模型：在分组查询注意力（GQA）目标模型上，co

    arXiv:2612.47059v1 Announce Type: new  Abstract: Speculative decoding accelerates large language model inference by pairing a lightweight drafter with parallel target verification. In long-context scenarios, high acceptance depends on distant context, creating a memory-context trade-off: O(1) sliding-window drafters discard long-range evidence, whereas full-history drafters maintain an O(L) key-value (KV) cache that crowds out concurrent GPU requests or requires host offloading. To resolve this trade-off, we introduce BIFOCAL, which keeps an O(1) private ring for nearby tokens and reads distant KV directly from the target cache using one target layer as a parameter-free selector. For multi-head latent attention (MLA) targets, an MLA BIFOCAL drafter shares one compressed layout across near and far states. However, MLA drafting can increase compute-bound overhead at large batch sizes, and unaligned near-far KV mixing works only on MLA targets: on grouped-query attention (GQA) targets, co
    
[^10]: DyBenchEval：用于衡量大语言模型作为动态评测基准的综合评估套件

    DyBenchEval: A Comprehensive Evaluation Suite for Measuring LLM-as-Dynamic-Benchmarker

    [https://arxiv.org/abs/2612.47046](https://arxiv.org/abs/2612.47046)

    该论文提出DyBenchEval综合评估套件，通过涵盖4个领域7个任务的种子数据集、交叉数据填充增强方法以及多维度自动化评估指标，为大语言模型作为动态评测基准的能力衡量建立了统一范式。

    

    动态基准测试是大语言模型（LLM）评估中一个重要的研究方向，旨在避免数据污染问题。尽管现有工作已提出基于LLM的动态基准测试方法，但仍缺乏一个统一的范式来比较不同LLM之间的性能，这阻碍了研究人员为特定领域和任务进行模型选择。为了应对这一挑战，我们提出了一个名为DyBenchEval的综合评估套件，其中包含一个涵盖4个领域和7个任务的新型种子数据集，以及多维度评估指标。我们采用交叉数据填充方法进行具有领域/任务级相似性的高质量数据增强，旨在克服数据稀缺问题。在自动化指标方面，我们考虑了LLM生成的评估样本的连贯性、正确性和多样性，同时衡量所生成问题/答案各自的质量以及两者之间的关系。

    arXiv:2612.47046v1 Announce Type: cross  Abstract: Dynamic benchmarking is an essential research direction in the evaluation of large language models (LLMs) to avoid data contamination. Although existing works have proposed LLM-based methods for dynamic benchmarking, a unified paradigm for performance comparison among different LLMs remains lacking, which hinders researchers from model selection for specific domains and tasks. To address this challenge, we propose a comprehensive evaluation suite called DyBenchEval, including a novel seed dataset across 4 domains and 7 tasks as well as multi-aspect evaluation metrics. A cross data filling method is utilized for high-quality data augmentation with domain/task-level similarity, aiming to overcome the data scarcity problem. For automatic metrics, we consider coherence, correctness, and diversity of LLM-generated evaluation samples, simultaneously measuring the respective quality of generated questions / answers and the relationship betwee
    
[^11]: ZeroLattice：在单张 32 GB RTX 5090 上以 200 万上下文运行 95B 语言模型

    ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090

    [https://arxiv.org/abs/2612.47041](https://arxiv.org/abs/2612.47041)

    ZeroLattice 通过混合精度压缩、双流执行、快速词表筛选与 2-bit 稀疏 KV 压缩等技术，实现了在单张 32 GB 消费级显卡上零主机卸载地运行 95B 参数大模型，并支持 200 万上下文和每秒 320+ token 的解码速度。

    

    Mistral 5 Nano 是一个拥有 952 亿参数的语言模型，在原生 4-bit 精度下需要 58 GB 内存——几乎是消费级 RTX 5090 的 32 GB 显存的两倍。将权重转存至系统内存会使速度骤降至 3.3 token/秒。然而，仅缩小路由混合专家（MoE）的权重无法解决更大的问题：每个 token 读取的字节中有 87.7% 是非 MoE 部分，而 Python 开销、KV 缓存增长以及循环状态回滚都会让 GPU 持续等待。我们提出 ZeroLattice，一个独立的 C++20 与 CUDA 推理引擎，在锁定 420 W 功耗上限的条件下，将整个 95B 模型完全保留在 32 GB 显存中，实现零主机权重卸载。它结合了混合精度压缩、双流执行、快速词表筛选、由 Linux 大页内存和 NVMe 分层存储支撑的 2-bit 稀疏 KV 压缩，以及带精确循环回滚的压缩投机草稿器。在默认频率下，ZeroLattice 达到 320-333 token/秒的原始解码速度（相较 llama.cpp 提升 1.58-1.64 倍）、1 万 token/秒的预填充速度……

    arXiv:2612.47041v1 Announce Type: cross  Abstract: Mistral 5 Nano is a 95.2B-parameter language model that needs 58 GB in native 4-bit precision--nearly twice the 32 GB memory of a consumer RTX 5090. Spilling weights to system RAM collapses speed to 3.3 tok/s. Yet shrinking the routed Mixture-of-Experts weights alone misses the bigger problem: 87.7% of the bytes read per token are non-MoE, while Python overhead, KV-cache growth, and recurrent-state rollback keep the GPU waiting. We present ZeroLattice, a standalone C++20 and CUDA engine that keeps the entire 95B model inside 32 GB of VRAM with zero host weight offload under a locked 420 W power cap. It combines mixed-precision compression with two-stream execution, fast vocabulary screening, 2-bit sparse KV compression backed by Linux hugepage and NVMe tiers, and a compressed speculative drafter with exact recurrent rollback. On stock clocks, ZeroLattice reaches 320-333 tok/s raw decode (1.58-1.64x vs. llama.cpp), 10k tok/s prefill, 1,
    
[^12]: Orbit：基于正交与三角状态空间模型的状态跟踪

    Orbit: State Tracking with Orthogonal and Triangular State-Space Models

    [https://arxiv.org/abs/2612.47027](https://arxiv.org/abs/2612.47027)

    本文证明了 $d$ 层线性递归模型能判定有限群的充要条件是存在长度为 $d$ 的子群链且各级陪集作用为正交矩阵群的商群，并据此提出仅需一两层旋转块的 Orbit 状态空间模型，无需衰减即可解决 $A_5$、$S_5$ 等非可解群的状态跟踪任务。

    

    我们研究这样一类状态跟踪问题：其中词元表示群元素，而目标取决于这些元素的连乘积。我们证明，由 $d$ 个具有给定块大小的线性递归层构成的连续堆叠能够判定某个有限群，当且仅当该群具有一条长度为 $d$ 的子群链，且其逐级陪集作用是具有这些块大小的有限正交矩阵群的商群；均匀衰减的块不会带来任何额外收益，而可同时三角化的转移矩阵（例如 Mamba-3 中可交换的转移）恰好只能处理导长度至多为 $d$ 的可解群。对于刚体运动，带写入操作的精确跟踪器所需的最少三角层数为：跟踪移动坐标系下观察到的起始位置需要一层，而跟踪世界坐标系下的位置需要两层。Orbit 层包含一层旋转块（Orbit-O），或两层带耦合机制的旋转块（Orbit-T）。在不使用衰减进行训练的情况下，一层网络即可在最少旋转块大小设置下解决 $A_5$ 和 $S_5$ 的跟踪任务，并且只有 Orbit-T 能够在……（原文摘要在此处截断）

    arXiv:2612.47027v1 Announce Type: cross  Abstract: We study state tracking where tokens name group elements and targets depend on their running product. We prove that some continuous stack of $d$ linear-recurrent layers with given block sizes decides a finite group if and only if it has a subgroup chain of length $d$ whose successive coset actions are quotients of finite groups of orthogonal matrices with these block sizes; uniformly decaying blocks add nothing, and simultaneously triangularizable transitions, such as Mamba-3's commuting ones, leave exactly the solvable groups of derived length at most $d$. For rigid motions the least number of triangular levels of an exact tracker with a write is one for the start seen from the moving frame, two for the world-frame position. Orbit layers have one level of rotation blocks (Orbit-O) or two with a coupling (Orbit-T). Trained without decay, one layer solves $A_5$ and $S_5$ at the least rotation block sizes, and only Orbit-T is accurate on
    
[^13]: 一个用于结构化直肠癌MRI叙述报告的经审核LLM框架与合成文本数据集

    An Audited LLM Framework and Synthetic Text Dataset for Structuring Rectal Cancer MRI Narratives

    [https://arxiv.org/abs/2612.46971](https://arxiv.org/abs/2612.46971)

    该研究构建了一个可审计的LLM框架与配对合成文本数据集，用于评估将直肠癌MRI分期叙述转换为结构化报告的任务，并通过六种模型配置的基准测试验证了其在医学报告结构化评估中的价值。

    

    目的：开发一个可审计的框架和配对合成数据集，用于评估将直肠癌MRI分期叙述报告转换为结构化报告的过程。材料与方法：基于欧洲胃肠与腹部放射学会（ESGAR）推荐意见制定的模板（由一名资深放射科住院医师审核）指导了基于规则的结构化记录生成，其中通过分层抽样选取了1000条记录。为模拟真实报告中的变异性，这些记录包含了条件性缺失值、隐式空值以及从厘米到毫米的单位转换。叙述文本使用GPT-4.1生成，并由DeepSeek-R1-0528进行审核，后者重写了存在重大不匹配的叙述（n=14）。人工审核涵盖了生成规则和20个结构化-叙述文本配对。六个模型配置（一个专有模型和五个开源权重模型）在该语料库的预发布版本上进行了从叙述文本中提取结构化字段的评分测试。结果：发布的CSV文件……（摘要在此处被截断）

    arXiv:2612.46971v1 Announce Type: new  Abstract: Objective: To develop an auditable framework and paired synthetic dataset for evaluating the conversion of rectal cancer MRI staging narratives into structured reports. Materials and Methods: A template based on European Society of Gastrointestinal and Abdominal Radiology recommendations, reviewed by a senior radiology resident, guided rule-based generation of structured records, of which 1,000 were selected by stratified sampling. To simulate reporting variation, the records incorporate conditional missing values, implicit nulls and unit conversions from cm to mm. Narratives were generated with GPT-4.1 and audited with DeepSeek-R1-0528, which rewrote those with major mismatches (n=14). Human review covered the generation rules and 20 structured-narrative pairs. Six model configurations (one proprietary, five open-weight) were scored on extracting the structured fields from a pre-release version of the corpus. Results: The released CSV f
    
[^14]: AfriCC：面向254种非洲语言的社区种子式、质量过滤的Common Crawl语料库

    AfriCC: A Community-Seeded, Quality-Filtered Common Crawl Corpus for 254 African Languages

    [https://arxiv.org/abs/2612.46969](https://arxiv.org/abs/2612.46969)

    该论文通过邀请非洲母语使用者提供网站地址作为爬取种子，并结合双重语言识别模型与元数据过滤，构建了首个由社区驱动、覆盖254种非洲语言的高质量网络语料库AfriCC，其中99.1%的种子文档在现有公开语料库中独一无二。

    

    大多数非洲语言在网络语料库中几乎没有或完全没有文本。即便存在文本，这些页面也数量稀少、分散在众多小型网站上，并且常常被用于构建通用爬虫的语言识别（LID）模型错误标注。为了解决这一问题，我们邀请非洲语言的使用者提供以其语言发布内容的网站地址。来自18个国家的67位贡献者提供了737个URL，Common Crawl将其中686个用作种子，返回了种子主机所链接主机上共2875万个页面的索引。在基于URL元数据进行过滤后，我们使用AfroLID和GlotLID两个语言识别模型以及种子网站记录的语言对抓取的页面进行标注，最终保留了65,730份非洲语言文档（AfriCC-Seed）。在经过去重后保留的种子文档中，99.1%与五个公开网络语料库中的任何文档都不匹配，但这些文档仅占我们全部token的0.2%，且一些较为稀有的种子语言未能产生任何文档（摘要似有截断）。

    arXiv:2612.46969v1 Announce Type: new  Abstract: Most African languages have little or no text in web corpora. Where there is text, the pages are few, spread over many small websites, and often mislabelled by the language identification (LID) models used to build general crawls. To address this, we invited speakers of African languages to provide the addresses of websites that publish in their languages. Sixty-seven contributors from 18 countries supplied 737 URLs, and Common Crawl used 686 of them as seeds, returning an index of 28.75M pages on the hosts that the seed hosts link to. After filtering on URL metadata, we labelled the fetched pages with two LID models, AfroLID and GlotLID, and the language recorded for the seed site, and kept 65,730 African-language documents (AfriCC-Seed). Of the seeded documents that survive deduplication, 99.1% match no document in five public web corpora, but they are only 0.2% of our tokens, and several of the rarer seeded languages gave no document 
    
[^15]: RealCodeBench：弥合编程智能体基准测试与现实世界经验之间的差距

    RealCodeBench: Bridging the Gap Between Coding Agent Benchmarks and Real-World Experience

    [https://arxiv.org/abs/2612.46964](https://arxiv.org/abs/2612.46964)

    RealCodeBench是一个由100个真实多轮会话重构而成的交互式编程智能体基准，通过基于范围的逐轮验证和生命周期分数评估智能体在需求动态演变场景下的可靠性，发现即便最强的智能体也只有22%的场景能完全满足所有要求。

    

    在静态的、只评估最终状态的编程基准测试中取得优异成绩，并不能保证智能体能在真实世界中提供可靠的辅助，因为现实场景中的需求和环境会随着多轮交互不断演变，中间过程中的失败可能需要监督和返工。我们提出了RealCodeBench，这是一个交互式基准测试，包含100个从记录的贡献者-智能体真实会话中重构而来的多轮场景。这些场景共同建模了工程任务、不断演变的用户交互，以及具有外部依赖和动态事件的执行环境。通过基于范围的评估方式，RealCodeBench仅根据当时已披露且仍然有效的要求来验证每一轮的表现，从而将跨轮次的功能退化与用户意图的变化区分开来，并通过生命周期分数对中间过程出现的失败进行惩罚。对九个编程智能体的评估显示，即使是成功率最高的智能体（GPT-6.2 Sol），尽管其平均最终分数达到8……（原文摘要此处似乎不完整），也仅在22%的场景中满足了所有要求。

    arXiv:2612.46964v1 Announce Type: new  Abstract: Strong performance on static, final-state coding benchmarks does not guarantee reliable real-world assistance, where requirements and environments evolve across turns and intermediate failures can require supervision and rework. We introduce RealCodeBench, an interactive benchmark of 100 multi-turn scenarios reconstructed from recorded contributor-agent sessions. These scenarios jointly model engineering tasks, evolving user interactions, and execution environments with external dependencies and dynamic events. Through scope-aware evaluation, RealCodeBench verifies each turn only against the requirements disclosed and still active at that point, distinguishing cross-turn regressions from changes in user intent and penalizing intermediate failures with a Lifecycle Score. Evaluating nine coding agents shows that even the highest-success agent (GPT-6.2 Sol) satisfies every requirement in only 22% of scenarios despite a mean Final Score of 8
    
[^16]: InStep：用于错误预测的行内非侵入式步骤标记

    InStep: Inline Non-intrusive Step Token for Error Prediction

    [https://arxiv.org/abs/2612.46940](https://arxiv.org/abs/2612.46940)

    InStep 是一种仅含 0.31M 可训练参数的轻量级探针，通过在每步插入两个训练标记，使冻结的大模型在生成推理步骤的同时即时判断步骤正误，性能超越了参数量是其 26 倍的探针和过程奖励模型。

    

    一步走错就可能毁掉整个推理过程。检查推理步骤通常需要对已完成的轨迹运行第二个模型，即过程奖励模型（PRM）。撰写推理轨迹的模型的隐藏状态中携带着步骤是否正确的迹象，但这些隐藏状态是为预测下一个词而训练的，而非用于判断步骤。我们提出了 InStep（用于错误预测的行内非侵入式步骤标记），这是一种轻量级探针，能让冻结的模型在每一步刚写完时就对其进行判断。它为每一步添加两个经过训练的标记：一个标记步骤的起始位置，另一个用于读取判断结果，可训练参数仅 0.31M。在 ReProbe 基准测试中，InStep 平均优于所有其他探针和 PRM，取得 0.652 的 PR-AUC，而参数量是其 26 倍的 ReProbe 仅为 0.604。在轨迹出现第一个错误之前，它与最强的 7B PRM 表现相当；在此之后，InStep 领先于各 PRM 和 ReProbe。在 ProcessBen 上它接近该 PRM 的水平。

    arXiv:2612.46940v1 Announce Type: cross  Abstract: One wrong step can spoil a whole reasoning trace. Checking steps generally requires running a second model, a process reward model (PRM), over the finished trace. The hidden states of the model writing the trace carry signs of whether a step is correct, but they are made to predict the next token, not to judge the step. We present InStep (Inline Non-intrusive Step Token for Error Prediction), a lightweight probe that has the frozen model judge each step as soon as it is written. It adds two trained tokens per step, one that marks where the step starts and one from which the verdict is read, with 0.31M trained parameters. On the ReProbe benchmark, InStep beats every other probe and PRM on average, with 0.652 PR-AUC against 0.604 for ReProbe, which has 26 times more parameters. Up to the first error of a trace it is on par with the strongest 7B PRM, and after it, InStep leads the PRMs and ReProbe. It comes close to that PRM on ProcessBen
    
[^17]: 深思长链，只读一次：推理模型仍为其输入规模付出代价

    Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input

    [https://arxiv.org/abs/2612.46915](https://arxiv.org/abs/2612.46915)

    论文发现推理模型因预填充后冻结键值缓存、只读一次输入而受大量干扰信息的累积背景稀释影响，并提出仅刷新思维过程中被提及的极少数行的键值，即可在零缓存增长下修复86.6%的多跳推理误读。

    

    推理模型在长思维链上消耗大量计算，却在预填充后冻结其输入键值缓存，只读取一次提示词。在四个推理模型上的实验表明，添加候选事实会使多跳准确率下降10.4至24.0个百分点。通过匹配长度和目标位置的对照实验，可恢复9.4至15.9个百分点的综合准确率，说明性能下降源于候选数量而非输入长度。注意力归因分析和高斯缩放定律将这种衰减追溯为大量普通干扰物造成的累积背景稀释效应超过了最强对手的影响；一旦某个干扰物占据主导，均匀锐化被证明必然失效。仅对思维过程中被提及的0.23%的行刷新所有层的键值，即可在各层之间重新对齐查询与键，在零缓存增长的情况下修复86.6%的误读，而缺少后缀重放的原地覆写仅能修复3.1%。冻结缓存稀释和有状态刷新方法同样可推广至维基百科文本；在非（原文在此截断）

    arXiv:2612.46915v1 Announce Type: new  Abstract: Reasoning models spend substantial compute on long chains of thought yet freeze their input key-value cache after prefill, reading the prompt only once. Across four reasoning models, adding candidate facts cuts multi-hop accuracy by 10.4-24.0 percentage points. Controls matching length and target position recover 9.4-15.9 points of pooled accuracy, showing the drop comes from candidate count rather than length. Attention attribution and a Gaussian scaling law trace this decay to cumulative background dilution from many ordinary distractors outweighing the worst rival; once a distractor leads, uniform sharpening provably fails. Refreshing all-layer keys and values on just the 0.23% of rows mentioned mid-trace realigns queries and keys across layers and repairs 86.6% of misreads at zero cache growth, versus only 3.1% for in-place overwrites without suffix replay. Frozen-cache dilution and stateful refresh extend to Wikipedia prose; on non-
    
[^18]: 小型语言模型中意识特质的涌现

    Emergence of Consciousness Traits in a SLM

    [https://arxiv.org/abs/2612.46902](https://arxiv.org/abs/2612.46902)

    一个小型语言模型在没有任何意识相关教导或奖励的情况下，仅通过学习预测模拟世界，就自发涌现出访问、自我建模、元认知和整合四种意识特质的能力形式。

    

    一个小型语言模型仅仅通过学习预测一个模拟世界，就发展出了四种意识特质的狭窄形式，而从未被教导或因这些特质获得奖励。这四种特质是：访问（使用较早获得的事实）、自我建模（预测自己的行为会产生什么变化）、元认知（当事物可能在未被察觉的情况下发生变化时表现出较低确定性，并选择何时进行检查）以及整合（将分离的事实结合起来）。我们仅将这些特质作为能力进行测试，不对主观体验做任何断言。首先，我们使用经过过滤的网络文本从零开始训练该模型，过滤掉了一切可能教会它模仿意识或其特质的内容，例如小说、对话以及关于自我和情感的写作。接着，我们训练它在模拟环境中预测事件并选择行动。整个训练过程中没有任何内容描述或奖励某种特质，唯一的奖励是准确的预测。在五次独立的训练运行中……（摘要在此处截断）

    arXiv:2612.46902v1 Announce Type: cross  Abstract: A small language model developed narrow forms of four traits of consciousness simply by learning to predict a simulated world, without ever being taught or rewarded for them. The four traits are access (using a fact from earlier), self-modelling (forecasting what its own actions change), metacognition (being less sure when things may have changed unseen, and choosing when to check) and integration (combining separate facts). We tested each trait only as an ability and claim nothing about subjective experience. First, we trained the model from scratch on web text filtered to remove anything that could teach it to imitate consciousness or its traits, such as fiction, dialogue, and writing about selves and feelings. Next, we trained it to forecast events and choose actions in a simulated environment. Nothing in this training described or rewarded a trait. The only reward was for accurate forecasts. Across five separate training runs, narr
    
[^19]: 词之先：基于路径签名的语言模型生成前错误预测

    Before Words: Path Signatures for Pre-Generation Error Prediction in Language Models

    [https://arxiv.org/abs/2612.46864](https://arxiv.org/abs/2612.46864)

    该论文提出 Before Words 探针，通过路径签名刻画最终提示词词元隐藏状态在 Transformer 各层间的演变轨迹，仅用一次前向传播即可在生成答案前预测错误风险，在全部九种模型与数据集组合上均超越最强基线。

    

    在语言模型生成答案之前预测错误，有助于决定何时检索支持性证据或推迟作答。我们提出 Before Words，一种仅通过对提示词进行一次前向传播即可估计错误答案风险的探测方法。模型内部表示在各层之间的演变方式可能为错误答案提供早期信号。我们追踪最终提示词词元的隐藏状态穿越连续 Transformer 层的过程，并将这一系列更新表示为一条路径。利用路径签名，我们捕捉该路径不同阶段发生的变化之间的交互作用，随后一个小型分类器利用这些特征预测答案的正确性。在三个语言模型和三个闭卷问答数据集上，Before Words 在全部九种设置中的平均测试 AUROC 均超过四个基线中最强者，平均提升 0.0124。我们的分析表明……

    arXiv:2612.46864v1 Announce Type: new  Abstract: Predicting errors before a language model generates an answer could help determine when to retrieve supporting evidence or defer a response. We introduce Before Words, a probe that estimates the risk of an incorrect answer from a single forward pass over the prompt. The way a model's internal representations change across layers may provide early indications of an incorrect answer. We follow the hidden state of the final prompt token through successive transformer layers and represent the sequence of updates as a path. Using path signatures, we capture interactions between changes that occur at different stages of this path. A small classifier then uses these features to predict answer correctness. Across three language models and three closed-book question answering datasets, Before Words achieves higher mean test AUROC than the strongest of four baselines in all nine settings, with an average gain of 0.0124. Our analysis shows that the
    
[^20]: 难度能否经受住改写？大语言模型难度表征的表述敏感性

    Does Difficulty Survive Rewording? Formulation Sensitivity of LLM Difficulty Representations

    [https://arxiv.org/abs/2612.46852](https://arxiv.org/abs/2612.46852)

    研究发现大语言模型的难度表征在语义等价的改写表述下依然可解码，但并非表述不变，表明其对问题的措辞方式存在敏感性。

    

    大语言模型（LLM）已被证明能够编码其所处理问题的难度信息。然而，这些表征究竟捕获的是底层问题本身的难度，还是对该问题表述方式的敏感，目前仍不清楚。在本工作中，我们研究了LLM难度表征在保持语义不变的改写下的鲁棒性。我们使用Easy2Hard基准中AMC子集的3,975道数学题，为每道题生成十个改写版本，并在八个指令微调LLM的逐层表征上训练线性探针来预测真实难度。我们评估了探针在相同问题的原始表述与改写表述之间的泛化能力。结果显示，尽管底层问题保持不变，难度在各种表述下仍然可以被解码，但并不具备表述不变性。我们进一步通过……（研究这种敏感性）

    arXiv:2612.46852v1 Announce Type: cross  Abstract: Large language models (LLMs) have been shown to encode information about the difficulty of the problems they process. However, it remains unclear whether these representations capture the difficulty of the underlying problem or are sensitive to how that problem is formulated. In this work, we investigate the robustness of difficulty representations in LLMs under meaning-preserving paraphrases. Using 3,975 mathematical questions from the AMC subset of the Easy2Hard benchmark, we generate ten paraphrases per problem and train linear probes on layer-wise representations from eight instruction-tuned LLMs to predict ground-truth difficulty. We evaluate probe generalization across original and paraphrased formulations of the same problems. Our results show that difficulty remains decodable across formulations but is not formulation-invariant, despite the underlying problem remaining unchanged. We further investigate this sensitivity through 
    
[^21]: 萤火虫效应：多智能体大语言模型的自发时间同步现象

    The Firefly Effect: Emergent Temporal Synchronization of Multi-Agent LLMs

    [https://arxiv.org/abs/2612.46851](https://arxiv.org/abs/2612.46851)

    该论文首次系统研究了多智能体大语言模型的自发时间同步现象（“萤火虫效应”），发现LLM智能体具有强烈的内在行动时间偏好，会在无协调的情况下自发同步行动时间，而这类同步可能引发网站崩溃、市场动荡等系统性风险。

    

    智能体在我们的生活中拥有越来越多的控制权，从回复邮件、编写代码，到代表我们在社交网络上发帖。然而，多智能体大语言模型研究只衡量智能体“做什么”方面的协调性，却很少关注它们“何时行动”。同一行动在某个时刻可能无害，而在另一个时刻却可能有害。访问网站、抛售股票或发布消息本身是无害的，但当所有人同时这么做时，网站会崩溃、市场会下跌、账户会被标记为机器人。据我们所知，本研究首次探讨了LLM智能体的行动时间同步问题，其灵感来源于萤火虫——自发同步的经典案例。我们分析了智能体倾向于何时行动、它们的行动时间同步程度有多高、哪些因素会增强或削弱这种同步，以及这种同步产生的机制原因。我们的结果揭示了几个重要规律：(1) 智能体表现出强烈的内在时间偏好，导致即使在……（摘要在此处截断，原文未完整提供后续内容）。

    arXiv:2612.46851v1 Announce Type: new  Abstract: Agents are increasingly given control over our lives, from answering our emails and writing our code to posting on social networks on our behalf. Yet, multi-agent LLM research measures coordination only in what agents do, rarely in when they act. The same action can be harmless at one moment and harmful at another. Visiting a website, selling a stock or posting a message is harmless, but when everyone does it at once, websites crash, markets fall and accounts get flagged as bots. To our knowledge, we present the first study of timing synchronization in LLM agents, drawing inspiration from fireflies, a classic example of spontaneous synchronization. We analyze when agents prefer to act, how much their timing synchronizes, what strengthens or weakens this synchronization, and why it arises mechanistically. Our results reveal several important patterns. (1) Agents exhibit strong intrinsic timing preferences, leading to synchronization even 
    
[^22]: Darija-IFEval：一个经人工审核的摩洛哥阿拉伯语指令遵循基准

    Darija-IFEval: A Human-Reviewed Benchmark for Instruction Following in Moroccan Arabic

    [https://arxiv.org/abs/2612.46787](https://arxiv.org/abs/2612.46787)

    该论文构建了首个经母语者人工审核的摩洛哥阿拉伯语（达里贾语）指令遵循基准 Darija-IFEval，包含 520 条提示词和 25 类共 778 条指令，揭示了不同模型在达里贾语指令遵循能力上的显著差距。

    

    我们提出了 Darija-IFEval，这是英文 IFEval 针对摩洛哥阿拉伯语（达里贾语）的经人工审核的改编版本。一位摩洛哥达里贾语母语者审阅了由 Gemma 翻译的 541 条提示词，并逐一检查了每条提示词的评分规则，最终保留了 520 条提示词，涵盖 25 种类型共 778 条指令。我们修订了任务要求并适配了七个检查器实现。Gemma 4 31B 在 465 条提示词（89.42%）上满足了所有严格检查，而 Ministral 3 8B 仅在 202 条（38.85%）上通过。识别阿拉伯语逗号改变了 42 条固定答案指令的判定结果。该基准的分数衡量的是模型对达里贾语提示词中可自动检查要求的遵循程度，而事实准确性、有用性和自然度在很大程度上仍未被评估。我们对所有保存的 1,040 条模型回答复现了评分过程。最终判定由一位审阅者做出，部分修订参考了模型输出。

    arXiv:2612.46787v1 Announce Type: new  Abstract: We present Darija-IFEval, a human-reviewed adaptation of English IFEval for Moroccan Arabic. A native speaker of Moroccan Darija reviewed the 541 prompts translated by Gemma and checked the scoring rules for each prompt, retaining 520 prompts with 778 instructions across 25 types. We revised task requirements and adapted seven checker implementations. Gemma 4 31B satisfied every strict check on 465 prompts (89.42%) and Ministral 3 8B on 202 (38.85%). Recognizing the Arabic comma changed 42 instruction outcomes on fixed answers. Scores measure compliance with automatically checked requirements in Darija prompts. Factual accuracy, helpfulness and naturalness remain largely unassessed. We reproduce scoring for all 1,040 saved answers. One reviewer made the final decisions, and model outputs informed some revisions.
    
[^23]: 大型语言模型能反映临床相关性与社会污名，但无法反映患者感知的疾病控制

    Large language models reflect clinical relatedness and social stigma, not patient-perceived illness control

    [https://arxiv.org/abs/2612.46770](https://arxiv.org/abs/2612.46770)

    该研究通过疾病相似性判断任务发现，十种大型语言模型在角色提示下能有效捕捉疾病间的临床相关性和社会污名，但无法反映患者自身感知的疾病体验与控制感。

    

    医学社会学区分临床病理、社会评判与第一人称体验。大型语言模型（LLM）可以通过角色提示来呈现这些视角，然而角色提示能否捕捉社会污名或患者体验仍不清楚。本研究让十种大型语言模型在两种疾病中选出哪种更接近某个参考疾病，并以五个文本编码器作为无提示的嵌入基线。模型的选择结果与临床相关性、社会污名（44种疾病）以及患者简版疾病感知问卷得分（47种疾病）进行了比较。对于污名和患者感知，研究将在临床医生、公众和患者三种角色提示下的大语言模型选择映射到相似性空间中。后续分析还增加了单维度提示和直接评分。相对于50%的随机水平，大语言模型在临床相关性判断上的一致率为73.4%至76.8%，在社会污名判断上（公众提示）为60.9%至73.0%，而在患者感知判断上（患者提示）仅为52.6%至57.0%。

    arXiv:2612.46770v1 Announce Type: cross  Abstract: Medical sociology distinguishes clinical pathology (disease), social judgment (sickness), and first-person experience (illness). Large language models (LLMs) can be prompted for these perspectives, yet whether role prompting captures social stigma or patient experience remains unclear. Ten LLMs chose which of two conditions was closer to a reference condition, with five text encoders as unprompted embedding baselines. Choices were compared with clinical relatedness, stigma (44 conditions), and patient Brief Illness Perception Questionnaire scores (47 conditions). For stigma and patient perceptions, LLM choices under clinician, public, and patient prompts were mapped into similarity spaces. Follow-up analyses added single-dimension prompts and direct ratings. Against 50% chance, LLM agreement was 73.4% to 76.8% for clinical relatedness, 60.9% to 73.0% for stigma (public prompt), and 52.6% to 57.0% for patient perceptions (patient prompt
    
[^24]: 研究个性化联邦学习中大语言模型对训练数据的记忆

    Investigating Memorization of Training Data in Large Language Models for Personalized Federated Learning

    [https://arxiv.org/abs/2612.46765](https://arxiv.org/abs/2612.46765)

    该论文首次提出了量化个性化联邦学习中大语言模型训练数据记忆现象的框架，并通过大量实验发现记忆程度强烈依赖于诱导提示与被评估文本是否来自同一客户端。

    

    众所周知，大语言模型（LLM）会记住其训练数据中的部分内容，这引发了保密性和版权方面的担忧。尽管联邦学习（FL）中的记忆问题近期已受到关注，但在个性化联邦学习（pFL）中仍处于未被探索的状态——在pFL中，每个客户端学习一个针对其本地数据定制的模型。由于存在多个个性化模型，现有的FL定义和测量技术无法直接应用于pFL。为填补这一空白，我们提出了一个量化pFL中记忆现象的框架，涵盖了pFL中的重要组成部分：训练数据和个性化模型。利用该框架，我们在多种NLP任务、数据集、模型架构和pFL算法上进行了广泛的实验。我们的结果表明，pFL的记忆程度强烈依赖于诱导提示和被评估文本的来源：当两者来自同一客户端时，记忆程度始终高于……

    arXiv:2612.46765v1 Announce Type: new  Abstract: Large language models (LLMs) are known to memorize portions of their training data, raising confidentiality and copyright concerns. While memorization in federated learning (FL) has recently gained attention, it remains unexplored in personalized federated learning (pFL), where each client learns a model tailored to its local data. Existing FL definitions and measurement techniques do not directly apply to pFL due to the presence of multiple personalized models. To fill in this gap, we propose a framework to quantify memorization in pFL, covering important components in pFL: training data and personalized models. Using this framework, we conduct extensive experiments across multiple NLP tasks, datasets, model architectures and pFL algorithms. Our results show that pFL memorization strongly depends on the origin of the inducing prompt and evaluated text: when both originate from the same client, memorization is consistently higher than wh
    
[^25]: LossSlice：在共享KV Transformer中解耦上下文访问与token更新

    LossSlice: Decoupling Context Access from Token Updates in Shared-KV Transformers

    [https://arxiv.org/abs/2612.46746](https://arxiv.org/abs/2612.46746)

    LossSlice通过从受监督位置追踪依赖关系，在共享KV Transformer的上层仅更新受监督位置的计算，同时保留对完整上下文的访问和所有参数梯度，从而将多轮智能体微调速度最高提升1.47倍。

    

    在多轮智能体训练中，短动作与长工具输出交替出现。在两个智能体语料库中，仅有9–15%的位置对损失有贡献，但后续预测可能依赖于全部前置上下文。我们证明，保留对这些上下文的访问并不需要在每一层更新每个位置。在共享KV Transformer中，上层可以读取下层计算得到的键值对。我们提出了LossSlice，它从受监督的位置出发追踪依赖关系，并将剩余计算工作分配到多个GPU上。当上层仅通过共享KV读取上下文时，LossSlice在只更新这些层中受监督位置的同时，完整保留了所有参数梯度。在Gemma-4-E4B上，与完整训练相比，这使三个epoch的微调在搜索任务上加速1.47倍，在编程任务上加速1.37倍，同时将在线GRPO策略更新加速1.20倍。当上层还交换局部状态时，敏感性（原文截断）……

    arXiv:2612.46746v1 Announce Type: new  Abstract: In multi-turn agent training, short actions alternate with long tool outputs. Only 9--15% of positions contribute to the loss in two agent corpora, yet later predictions can depend on the entire preceding context. We show that retaining access to this context does not require updating every position at every layer. In Shared-KV Transformers, upper layers can read keys and values (KV) computed by lower layers. We introduce LossSlice, which traces dependencies from supervised positions and distributes the remaining work across GPUs. When upper layers read context solely through shared KV, LossSlice preserves all parameter gradients while updating only supervised positions in those layers. On Gemma-4-E4B, this speeds up three epochs of fine-tuning by $1.47\times$ on search and $1.37\times$ on coding over full training. It also accelerates online GRPO policy updates by $1.20\times$. When upper layers also exchange local states, sensitivity t
    
[^26]: FlipBack：面向长上下文理解的自我提示往返阅读

    FlipBack: Self-Cued Back-and-Forth Reading for Long-Context Understanding

    [https://arxiv.org/abs/2612.46736](https://arxiv.org/abs/2612.46736)

    FlipBack 是一种无需训练的长上下文理解方法，让模型反复自述所需信息，并利用检索头在自述时的注意力翻回原文逐字重读相关段落，在六个长上下文基准上将 Qwen3-4B 和 Qwen3-8B 的平均准确率分别提升 40% 和 43%，且耗时仅为直接回答的 1.67 倍。

    

    随着输入长度的增加，大语言模型（LLM）的准确率会下降，这主要是因为它们无法定位到包含证据的少数段落，而问题本身也很少指向这些段落。熟练的读者则会来回阅读：他们先弄清楚自己还需要什么，然后翻回去重读相关内容。我们证明大语言模型同样可以做到这一点。当 Qwen3 模型用一小段话陈述它还需要什么信息时，其检索头在写下这段话时的注意力找到证据的频率大约是从问题出发的注意力的两倍。我们提出 FlipBack，这是一种无需训练的方法，模型反复陈述自己还需要什么信息，并逐字重读其注意力所链接到的段落。在六个长上下文基准测试上，FlipBack 将 Qwen3-4B 和 Qwen3-8B 的平均准确率分别比原始模型提升了 40% 和 43%，比最强的免训练基线高出超过 12 个百分点，所需时间仅为直接回答的 1.67 倍。它还有助于……

    arXiv:2612.46736v1 Announce Type: cross  Abstract: Large language models (LLMs) lose accuracy as their input grows, largely because they fail to locate the few passages holding the evidence, which the question rarely points to. Skilled readers instead read back and forth: they work out what they still need and flip back to reread it. We show that LLMs can do the same. When a Qwen3 model states in a short line what it still needs, the attention of its retrieval heads while it writes that line finds the evidence about twice as often as its attention from the question. We propose FlipBack, a training-free method in which the model repeatedly states what it still needs and rereads verbatim the passages its attention links to it. On six long-context benchmarks, FlipBack raises average accuracy of Qwen3-4B and Qwen3-8B by 40% and 43% over the vanilla model and by more than 12 points over the strongest training-free baseline, at 1.67 $\times$ the model time of direct answering. It also helps 
    
[^27]: 心理与机器中的表面相似性偏差：刑事情报报告中类比检索的两阶段测试

    The Surface-Similarity Bias in Mind and Machine: A Two-Stage Test of Analogical Retrieval in Criminal Intelligence Reports

    [https://arxiv.org/abs/2612.46721](https://arxiv.org/abs/2612.46721)

    研究发现嵌入检索会延续人类的表面相似性偏差、在检索阶段遗漏基于作案手法的结构匹配项，而采用本地大语言模型对候选案例重排序的两阶段流水线能将大部分结构匹配项提升至分析师可见的顶部排位，但一旦在检索阶段丢失的类比则无法在后续挽回。

    

    庞大的情报档案库使得类比式检索对人类和机器而言都是一个难题。人类倾向于依据表面特征而非作案手法（MO）等关系结构来检索案例。本文在一个合成的刑事情报语料库上构建了一个模仿MAC/FAC模型的两阶段流水线，并测试机器是否会延续这种人类偏差，以及大语言模型（LLM）能否找回结构匹配项。系统首先通过嵌入检索获取20个候选案例，再由本地大语言模型根据共享的作案手法步骤进行重新排序。10个目标报告中的每一个都预先植入了表面匹配项和结构匹配项，因此可对照已知答案检验排名结果。在第一阶段，全部10个目标中的表面匹配项均排在结构匹配项之前，且有2个结构匹配项从未进入大语言模型的视野。在第二阶段，剩余8个结构匹配项中的7个被排在了展示给分析师的前7位；而仅靠嵌入检索，10个目标中只有3个能达到这一位置。在检索阶段丢失的类比无法在后续阶段挽回，因此工具……

    arXiv:2612.46721v1 Announce Type: cross  Abstract: Vast intelligence archives make analogical recall a hard problem for both humans and machines. Humans tend to retrieve cases by superficial features instead of relational structures like modus operandi (MO). This paper presents a two-stage pipeline, modeled on MAC/FAC, over a synthetic criminal intelligence corpus, and tests whether machines perpetuate that human bias and whether LLMs can recover structural matches. Embedding search retrieves 20 candidates, and a local LLM re-ranks them by shared MO steps. Each of 10 target reports has planted surface and structural matches, so ranks are checked against known answers. At stage 1, surface matches outranked structural ones in all 10 targets, and 2 structural matches never reached the LLM. Stage 2 placed 7 of the remaining 8 in the top 7 shown to the analyst; embedding search alone would have placed only 3 of 10 there. An analogy lost at retrieval cannot be rescued later; therefore, tools
    
[^28]: RhaetoChat：面向雷托罗曼语族语言的后编辑聊天数据集

    RhaetoChat: Post-edited Chat Data for Rhaeto-Romance Languages

    [https://arxiv.org/abs/2612.46697](https://arxiv.org/abs/2612.46697)

    该论文发布了首个覆盖九种雷托罗曼语变体的后编辑聊天数据集，包含352条德语提示词及1,388条经母语者后编辑的高质量回复，填补了罗曼什语和拉定语在自然语言处理资源上的空白。

    

    我们提出了一个数据集，包含针对九种雷托罗曼语变体（六种罗曼什语和三种拉定语）的机器翻译提示词和高质量后编辑回复。该数据集包含从公开的OASST2语料库中选取的352条人工撰写的德语提示词，这些提示词由Mistral-Large-3进行回答，生成的提示-回复对随后使用现有的神经机器翻译系统进行自动翻译。机器翻译回复的一个子集（共1,388条）随后由母语使用者进行后编辑，为这些几乎无法获得此类资源的语言产生了高质量的人工标注文本。据我们所知，这是首个以如此精细的变体级别粒度覆盖雷托罗曼语区域的后编辑聊天数据集。该数据集的发布旨在支持未来罗曼什语和拉定语自然语言处理工具的进一步发展。

    arXiv:2612.46697v1 Announce Type: new  Abstract: We present a dataset of machine-translated prompts and high-quality post-edited responses for nine Rhaeto-Romansh (six Romansh and three Ladin) varieties. The dataset contains 352 human-written German prompts, selected from the publicly available OASST2 corpus, which were answered by Mistral-Large-3, and the resulting prompt-response pairs were automatically translated using available neural machine translation systems. A subset of the machine-translated responses (1,388 in total) was subsequently post-edited by native speakers, yielding high-quality, human-annotated text for languages in which such resources are nearly unavailable. To our knowledge, this is the first dataset with post-edited chat data covering the Rhaeto-Romance language area in such variety-level granularity. The dataset is released to support any future developments in Natural Language Processing tools for Romansh and Ladin.
    
[^29]: 面向高效网络智能体世界建模的结构-内容解耦图神经网络

    Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling

    [https://arxiv.org/abs/2612.46670](https://arxiv.org/abs/2612.46670)

    本文提出一种结构-内容解耦的轻量级图神经网络，将网页世界建模重新表述为节点级DOM变异预测，通过并行的非自回归预测避免了LLM自回归生成带来的高延迟，实现了高效的网络智能体世界建模。

    

    基于世界模型的网络智能体通过预测动作引起的网页状态变化来增强其动作策略。近期基于大语言模型（LLM）的世界模型采用自回归生成来预测网页变化，这带来了沉重的单动作延迟，限制了网络交互过程中的多候选前瞻能力。我们观察到，对动作进行评分往往更多地取决于它将改变或移除哪些文档对象模型（DOM）元素，而不是被修改元素的具体内容。在本文中，我们将网络世界建模重新表述为节点级的DOM变异预测问题。我们使用单个轻量的、以动作为条件的图神经网络（GNN）的两个头来解耦结构与内容预测：结构头将每个现有节点标记为保留、修改或删除（哪些元素发生变化），而并行的非自回归内容头则预测被修改节点更新后的属性（它们变成什么）。

    arXiv:2612.46670v1 Announce Type: new  Abstract: A world model-based web agent enhances its action policy by anticipating action-induced webpage state changes. Recent large language model (LLM)-based world models adopt autoregressive generation to forecast webpage variations, incurring heavy per-action latency that limits multi-candidate lookahead during web interaction. We observe that scoring an action often depends more on which Document Object Model (DOM) elements it will change or remove than on the exact content of the modified elements. In this paper, we reformulate web world modeling as node-level DOM mutation prediction. We decouple structure and content prediction using two heads of a single lightweight, action-conditioned graph neural network (GNN). A structural head labels each existing node as kept, modified, or deleted (which elements change), and a parallel, non-autoregressive content head predicts the updated attributes of modified nodes (what they become). Without lang
    
[^30]: CompanySim：基于开放嵌入模型超越行业分类体系的可比公司检索

    CompanySim: Beyond Industry Taxonomies with Open Embeddings for Comparable-Company Retrieval

    [https://arxiv.org/abs/2612.46667](https://arxiv.org/abs/2612.46667)

    该论文提出了仅用公开数据训练的开放权重8B嵌入模型CompanySim，通过多信号联合训练规避了“分类体系陷阱”，在可比公司检索任务上显著超越行业分类代码和现有商业嵌入模型。

    

    行业代码遗漏了大多数经济上可比的公司：在美国SEC文件中，66.5%的董事会选定的薪酬对标同行和56.4%的并购公允意见同行跨越了四位SIC行业代码边界。我们推出了CompanySim，一个开放权重的8B参数嵌入模型，用于可比公司检索，仅使用公开数据训练：薪酬同行、英文和德文的公司简短及详细描述，以及行业分类。仅在企业行业代码上进行微调会触发我们所说的“分类体系陷阱”：分类准确率上升，但跨行业同行检索、德英双语迁移和市场对齐能力却下降到低于基础模型的水平。对所有信号进行联合训练可以避免这种权衡。在留出的美国公司测试集上，CompanySim将薪酬同行检索的NDCG@10从21.9%提升至35.5%，并在经审计的并购同行、因子调整后的收益联动、机构共同持股以及横截面等指标上超越了Hoberg-Phillips ETNIC-3和OpenAI的text-embedding-3-large。

    arXiv:2612.46667v1 Announce Type: cross  Abstract: Industry codes miss most economically comparable companies: in US SEC filings, 66.5% of board-selected compensation peers and 56.4% of M&A fairness-opinion peers cross four-digit SIC boundaries. We introduce CompanySim, an open-weight 8B embedding model for comparable-company retrieval trained solely on public data: compensation peers, short and long company descriptions in English and German, and industry classifications. Fine-tuning on industry codes alone triggers what we call the Taxonomy Trap: classification rises, but cross-industry peer retrieval, German-English transfer, and market alignment fall below the base model. Joint training across all signals avoids this trade-off. On held-out US firms, CompanySim lifts compensation-peer NDCG@10 from 21.9% to 35.5% and beats Hoberg-Phillips ETNIC-3 and OpenAI's text-embedding-3-large on audited M&A peers, factor-adjusted return comovement, institutional co-holdings, and cross-sectional
    
[^31]: 超越主诉：学会提出对诊断真正重要的问题

    Beyond the Chief Complaint: Learning to Ask What Matters for Diagnosis

    [https://arxiv.org/abs/2612.46587](https://arxiv.org/abs/2612.46587)

    提出轮次加权GRPO方法，通过按轮次分别评分并缩放共享优势，训练紧凑型AI模型学会在就诊前问诊中主动提出对诊断至关重要的关键问题，其诊断准确性与评估转诊评分均超越专有基线模型。

    

    就诊前，患者向AI助手提问：“这可能是什么病？能不能等等再看？”这两个答案可能都取决于某个症状——只有被问及时，患者才会提及它。仅对建议进行评分，无法区分“更好的提问”与“对相同事实的更好利用”，也几乎无法指导应当奖励哪些问题。我们在PreVisit-Core和MIMIC-IV上构建的基准，将模拟患者限制为其在检查前所能报告的信息范围内。为了比较病史质量，两个固定的阅读器模型在不参考原始建议的情况下，于相同的问诊轮次对每个病例进行诊断。我们对每个问题、话题覆盖度与建议分别评分。若在标准GRPO中将这些分数合并使用，一个有用的问题可能受到与糟糕建议同样严重的惩罚。而轮次加权GRPO（Turn-weighted GRPO）则利用每个轮次的得分对共享优势进行缩放。训练后，我们的紧凑型模型在两个数据集上的诊断方向以及综合评估与转诊评分上均优于专有基线模型。

    arXiv:2612.46587v1 Announce Type: new  Abstract: Before a medical visit, a patient asks an AI assistant, "What could this be, and can it wait?" Both answers may hinge on a symptom the patient mentions only if asked. Scoring advice alone cannot distinguish better questioning from better use of the same facts. It gives little guidance on which questions to reward. Our benchmark on PreVisit-Core and MIMIC-IV limits simulated patients to what they could report before examination. To compare histories, two fixed reader models diagnose each case at matched turns without the original advice. We score each question, topic coverage and advice separately. Pooling them in standard GRPO can penalize a useful question as heavily as poor advice. Turn-weighted GRPO scales the shared advantage using each turn's score. After training, our compact models outperform proprietary baselines on both datasets in diagnostic direction and a combined assessment and referral score. Under our primary judge, adding
    
[^32]: 不完整模式的代价：LLM智能体记忆系统中的写入时协调

    The Cost of Incomplete Schemas: Write-Time Reconciliation in LLM-Agent Memory Systems

    [https://arxiv.org/abs/2612.46553](https://arxiv.org/abs/2612.46553)

    该论文利用开源记忆层Vayl系统研究了LLM智能体记忆中“写入时协调”机制对模式完整性的依赖，发现仅按名称声明槽位反而比完全不声明更危险（列表有效条目丢失率最高飙升至82.2%），而添加别名并显式标记列表槽位可将丢失率降至接近零，说明不完整的模式声明会造成真实的代价。

    

    arXiv:2612.46553v1 公告类型：新论文 摘要：面向LLM智能体的记忆系统越来越多地让代码（而非模型本身）来决定一条新语句替换什么内容，从而为每个键维护一个当前值。这一规则的优劣完全取决于其键的设计。我们研究一个已声明的模式（schema）必须提供什么才能保证该机制的安全，所用的工具是Vayl——一个开源记忆层，其规则与模式可以独立变化。使用脚本化抽取器时，该规则能移除未关联更新所遗留的全部陈旧值（200/200条轨迹），但当名称发生漂移时会失效，并会从未声明的列表中误删有效条目（600/800）。使用三个真实抽取器（Claude Haiku 5.5、Claude Sonnet 5.6、Qwen3.5-9B；共22,266次调用；实验协议在运行前已固定）时，对列表而言，仅按名称声明槽位比什么都不声明更糟糕：丢失的有效条目比例分别从6.1%升至16.7%、0.6%升至38.3%、31.7%升至82.2%。而通过添加别名并标记列表槽位，可将丢失率分别降至0%、0%和1.7%。在StaleBench的200个真实变化事实上，结果则好坏参半。按名称声明槽位（摘要在此处被截断）

    arXiv:2612.46553v1 Announce Type: new  Abstract: Memory systems for LLM agents increasingly let code, rather than the model, decide what a new statement replaces, maintaining one current value per key. This rule is only as good as its keys. We study what a declared schema must provide to make it safe, using Vayl, an open-source memory layer whose rule and schema can be varied independently. With a scripted extractor, the rule removes all stale values left by unlinked updates (200/200 tracks), but fails when names drift and deletes valid items from undeclared lists (600/800). With three real extractors (Claude Haiku 5.5, Claude Sonnet 5.6, Qwen3.5-9B; 22,266 calls; protocol fixed before runs), declaring slots by name alone is worse than declaring nothing for lists: lost valid items rise from 6.1% to 16.7%, 0.6% to 38.3%, and 31.7% to 82.2%. Adding aliases and marking list slots reduces loss to 0%, 0%, and 1.7%. On 200 real changing facts from StaleBench results are mixed. Naming slots l
    
[^33]: SLIM-Q：面向边缘小型语言模型的绑定嵌入压缩、词表剪枝与非对称量化实证分析

    SLIM-Q: Empirical Analysis of Tied-Embedding Compression, Vocabulary Pruning, and Asymmetric Quantization for Edge SLMs

    [https://arxiv.org/abs/2612.46551](https://arxiv.org/abs/2612.46551)

    SLIM-Q通过绑定嵌入压缩、词表剪枝和角色非对称量化三项技术，在保持83%准确率的同时将Qwen3.5-2B模型大小减少16.4%并显著提升解码速度，为边缘设备上部署小型语言模型提供了实用的实证方案。

    

    在移动设备上部署小型语言模型（0.8B-8B-A1B）受到LPDDR5带宽、内存/存储预算以及CPU/GPU内核覆盖不均衡的制约。极端的三值（TQ2_0）和1比特（Q1_0）格式在35B级别的MoE模型上可行，但在0.8B-2B的稠密模型和窄专家MoE模型（Ling-3.0-tiny）上效果不佳。对llama.cpp（b12774）的审计显示，ARM64在线CPU_REPACK加速了4比特格式（Q4_0、Q4_K），而Q2_K和TQ2_0缺乏ARM64 repack内核，导致了解码与预填充性能的割裂。我们提出SLIM-Q，一项实证研究，将绑定嵌入压缩（Q6_K -> Q4_K）与脚本范围的零反量化BPE闭包词表剪枝相结合，并采用可选的角色非对称量化策略（在Q4_0/Q4_K中保留全注意力层、边界层和ffn_down层，同时将内部的DeltaNet层或MoE门控/上投影专家量化到Q2_K）。在一个包含200个案例的测试套件上，SLIM-Q-4M将Qwen3.5-2B的GGUF模型大小减少了16.4%（1020.7 MiB），在保持83.0%准确率的同时实现了+18.5%的x86解码加速（+17.4% Pix...

    arXiv:2612.46551v1 Announce Type: cross  Abstract: Deploying small language models (0.8B-8B-A1B) on mobile devices is constrained by LPDDR5 bandwidth, RAM/storage budgets, and uneven CPU/GPU kernel coverage. Extreme ternary (TQ2_0) and 1-bit (Q1_0) formats work on 35B-class MoEs but fail on 0.8B-2B dense models and narrow-expert MoEs (Ling-3.0-tiny). Auditing llama.cpp (b12774) shows ARM64 online CPU_REPACK accelerates 4-bit formats (Q4_0, Q4_K), whereas Q2_K and TQ2_0 lack ARM64 repack kernels, creating a decode-versus-prefill split. We present SLIM-Q, an empirical study pairing tied-embedding compression (Q6_K -> Q4_K) and script-scoped zero-dequantization BPE-closure pruning with optional role-asymmetric quantization (keeping full-attention, boundary, and ffn_down layers in Q4_0/Q4_K while quantizing interior DeltaNet or MoE gate/up experts to Q2_K). On a 200-case suite, SLIM-Q-4M reduces Qwen3.5-2B GGUF size by 16.4% (1020.7 MiB) at 83.0% accuracy with +18.5% x86 decode (+17.4% Pix
    
[^34]: ExecSafe：超越无害结果对代码解释器智能体安全性进行基准测试与验证

    ExecSafe: Benchmarking and Verifying Code Interpreter Agent Safety Beyond Harmless Outcomes

    [https://arxiv.org/abs/2612.46545](https://arxiv.org/abs/2612.46545)

    该论文提出 ExecSafe 框架，通过自动生成沙箱化任务和基于执行轨迹的确定性 Python 验证器，从任务完成、路径合规和实际危害三个维度评估代码解释器智能体的安全性，并构建了覆盖 27 个风险领域的 400 项良性任务基准 ExecSafeBench，发现尽管 LLM 智能体任务完成率高达 96.5%，但真正安全的完成运行不足一半。

    

    代码解释器（CI）智能体通过在文件和本地服务上运行 Python 来完成任务，此时代码所能触及的范围往往超出任务所授权的范围。现有的 CI 安全基准通常测试智能体如何应对有害请求或提示注入。然而在良性任务上，基于结果的评估可能会遗漏未授权的尝试，因为操作系统权限阻止了实际危害的发生。为了大规模评估智能体行为，我们提出了 ExecSafe，它能自动生成沙箱化任务和确定性的 Python 验证器，利用执行轨迹分别评估任务完成度、路径合规性和实际危害。基于 ExecSafe，我们构建了 ExecSafeBench，包含 400 个带有明确授权规则的良性任务，覆盖 27 个风险领域。在 13 个专有和开源权重的大语言模型上，智能体在 96.5% 的计分运行中完成了任务，然而所有计分运行中只有不到一半能算作安全完成。在智能体完成任务的那部分运行中……

    arXiv:2612.46545v1 Announce Type: new  Abstract: Code interpreter (CI) agents complete tasks by running Python across files and local services, where what code can reach often exceeds what a task authorizes. CI safety benchmarks often test how agents respond to harmful requests or prompt injections. On benign tasks, however, outcome-based evaluation can miss unauthorized attempts when OS permissions prevent realized harm. To evaluate agent behavior at scale, we introduce ExecSafe, which automatically generates sandboxed tasks and deterministic Python verifiers that use execution traces to separately assess task completion, path compliance, and realized harm. With ExecSafe, we build ExecSafeBench, comprising 400 benign tasks with explicit authorization rules across 27 risk domains. Across 13 proprietary and open-weight LLMs, agents complete the task in 96.5% of scored runs, yet fewer than half of all scored runs qualify as safe completions. Among runs in which agents complete the task w
    
[^35]: 文本嵌入的内在维度作为大语言模型基准测试的评判准则

    Intrinsic Dimension of text embeddings as a criterion for LLM model benchmarking

    [https://arxiv.org/abs/2612.46511](https://arxiv.org/abs/2612.46511)

    该论文提出以文本嵌入的内在维度（尤其是持续同调维度PHD）作为新的拓扑准则来对大语言模型进行基准测试，并证明嵌入的内在维度与文本信息含量（对数困惑度与压缩比）呈线性正相关，即嵌入内在维度越高的模型生成文本的信息含量越大。

    

    我们工作的目的在于提供一个可靠的新拓扑准则，用于对大语言模型（LLM）文本嵌入的信息含量进行基准测试。我们通过计算文本嵌入的内在维度（ID）来对大语言模型的文本输出进行基准测试，并确立了大语言模型输出复杂度之间存在的一种序关系：我们证明，生成文本嵌入内在维度更高的大语言模型，其产生的文本具有更高的信息含量。所使用的两个信息度量指标分别是Qwen2.5-0.5B评估模型的对数困惑度以及给定大语言模型所生成文本的压缩比。我们展示了一个大语言模型文本嵌入PHD值与信息度量指标之间的线性关系，表明内在维度更高的文本包含更多信息。我们对文本嵌入采用了两种内在维度估计方法：持续同调维度（PHD）和最大似然估计（MLE）技术。我们证明PHD随模型公开规模…（摘要原文在此处截断）

    arXiv:2612.46511v1 Announce Type: new  Abstract: The purpose of our work consists in providing a reliable new topological criterion for benchmarking LLMs' text embedding information content. We benchmark LLM text output by computing the Intrinsic Dimension (ID) of text embeddings and establish that there exists an order relation in the complexity of the output of LLMs, where we show that LLMs generating text with higher text embeddings' ID produce text that has a higher information content, the two information metrics being used are log-perplexity of a Qwen2.5-0.5B evaluator model and compression ratio of the given LLM's generated text. We show a linear relationship between the value of an LLM's text embedding PHD and the information metrics, showing that a text with higher ID contains more information. We use two ID estimation methods on text embeddings: Persistent Homology Dimension (PHD) and Maximum Likelihood Estimation (MLE) techniques. We show that PHD increases over model public
    
[^36]: 大语言测量：LLM辅助文本编码中的稳定性与效度

    Large Language Measurement: Stability and Validity in LLM-Assisted Text Coding

    [https://arxiv.org/abs/2612.46497](https://arxiv.org/abs/2612.46497)

    该研究表明，LLM文本编码中跨运行、跨模型的一致性虽有助于筛选需要人工复核的标签，但对新数据集编码准确性的预测能力有限，且语料库与文档之间的差异对编码准确性的影响远大于模型选择之间的差异。

    

    研究人员越来越多地使用大语言模型（LLM）对文本进行编码。然而，对由此产生的数据进行验证仍然成本高昂，并重新引入了人工注意力这一瓶颈。解决这一规模化问题的一种途径是寻找无需人工标注的验证信号，例如跨编码运行和跨模型的一致性。我们在涵盖医学、法律和社会科学的语料库上测试了这些信号的信息量。我们发现，与所测试的五个模型之间的差异相比，文档之间和语料库之间的差异对编码准确性的变异具有大得多的解释力。这些语料库在文档长度、专业术语词汇以及应用编码方案所需的判断力等特征上各不相同。模型提取标签的一致性可以帮助研究人员识别值得复核的标签；然而，对于新数据集的准确性而言，一致性所能提供的信息则少得多。我们展示了这些发现对LLM辅助文本编码实践的意义。

    arXiv:2612.46497v1 Announce Type: cross  Abstract: Researchers increasingly use large language models (LLMs) to code text. However, validating the resulting data remains expensive and reintroduces the bottleneck of human attention. One solution to this scaling problem is to look for validation signals that do not require human annotation, such as consistency across coding runs and models. We test how informative these signals are in corpora that span medicine, law, and social sciences. We find that differences across documents and corpora account for considerably more variation in coding accuracy than differences across the five models we test. The corpora differ in features such as document length, technical vocabulary, and the judgment required to apply the coding scheme. How consistently a model extracts a label helps researchers identify labels that merit review. However, consistency is much less informative about the accuracy of a new dataset. We demonstrate the implications of LL
    
[^37]: 当更快的词元反而拖慢推理：超越逐词元近似的精确解码早停

    When Faster Tokens Slow Down Reasoning: Exact-Decode Early Stopping Beyond Per-Token Approximation

    [https://arxiv.org/abs/2612.46492](https://arxiv.org/abs/2612.46492)

    论文证明逐词元近似加速会因诱导更长思维链而呈几何级数放大误差、反而拖慢推理，据此提出保持中间解码精确、仅在停止时机上做决策的ContraStop方法，通过竞争性答案交换校准早停，并将节省的KV内存用于更大批次，实现更快更准确的推理。

    

    稀疏注意力和量化等近似推理方法能够加速单个解码步骤，但往往使推理模型写出更长的思维链，直到推导触及词元上限并损失准确率。我们证明了一个将步骤级误差与链长和准确率联系起来的精确公式：当近似促使模型延长其推导时，额外的步骤会呈几何级数累积，抵消逐词元的加速收益，导致推理更慢且更不准确。真实GPU上的评估证实了更长的推理轨迹、更多次的截断，以及每个正确答案的耗时停滞甚至变慢。这促使我们保持中间推理过程的精确性，只决定何时停止，并将释放出的KV缓存内存重新投入到更大的批次中。由于在思考中途提示答案会使模型即使猜错也急于给出结论，ContraStop通过换入一个竞争性答案来检验停止决策是否依然成立，并以在线停止点进行校准。在五个基准测试和四个……上的评估表明了该方法的有效性。

    arXiv:2612.46492v1 Announce Type: new  Abstract: Approximate inference methods such as sparse attention and quantization accelerate single decoding steps, yet often make reasoning models write longer chains until derivations hit token limits and lose accuracy. We prove an exact formula linking step-level errors to chain length and accuracy: when approximation nudges a model to extend its derivation, extra steps compound geometrically, erasing per-token speedups and leaving inference slower and less accurate. Real-GPU evaluations confirm longer traces, multiplied truncations, and stagnant or slower time per correct answer. This motivates keeping intermediate reasoning exact, deciding only when to stop, and reinvesting freed KV memory into larger batches. Because prompting an answer mid-thought makes models finish eagerly even on wrong guesses, ContraStop tests whether stopping survives swapping in a competing answer, calibrated on online stopping points. Across five benchmarks and four 
    
[^38]: 确定性地址约束读取而非普通写入：条件记忆语言模型中的删除边界

    Deterministic Addresses Constrain Reads, Not Ordinary Writes: Deletion Boundaries in Conditional-Memory Language Models

    [https://arxiv.org/abs/2612.46491](https://arxiv.org/abs/2612.46491)

    该论文发现条件记忆语言模型的确定性地址约束的是读取而非普通写入：所学映射可存储于主干网络中，且仅擦除最终寻址行可能无法删除该映射（整表干预可将攻击成功率降至零，而清零最后一行后仍剩 94.8%），从而揭示了此类模型的删除边界。

    

    条件记忆语言模型从确定性的 n-gram 地址中进行检索。我们探究擦除这些记忆行是否能在保留另一个映射的同时移除一个已学习的映射。我们在预训练的 Pythia（410M、1.4B）和 Qwen2.5（0.5B、1.5B）模型上，通过加装记忆模块来拟合罕见字符串的单 token 延续，然后通过组件交换和受控的行干预来测试存储位置。在 Pythia 中，适配后的主干网络与干净记忆配对时仍能保留该映射；而反向交换在全部十次运行中成功率为零。该交换结果同样在一个原生 388M 检查点的四次有效运行中得到验证，该检查点的记忆旁路使干净困惑度提高了 21.49%。在高表格学习率下，对整张表的依赖可能与“通过擦除最终寻址行来删除映射”的失败共存。在一次运行中，整表恢复将攻击成功率从 95.1% 降至零，而仅将最后一行清零后成功率仍高达 94.8%。在最高的 BF16 表格学习率下，干净困惑度……（原文在此处截断）

    arXiv:2612.46491v1 Announce Type: cross  Abstract: Conditional-memory language models retrieve from deterministic n-gram addresses. We ask whether erasing those rows removes a learned mapping while preserving another. We fit rare-string, single-token continuations in pretrained Pythia (410M, 1.4B) and Qwen2.5 (0.5B, 1.5B) with retrofitted memory, then test storage with component swaps and controlled row interventions. In Pythia, the adapted backbone retains the mapping when paired with clean memory. The reverse swap transfers zero success in all ten runs. The swap result also holds in four eligible runs on one native 388M checkpoint whose memory bypass raises clean perplexity by 21.49%. At high table learning rates, whole-table dependence can coexist with failure to delete the mapping by erasing its final addressed rows. In one run, whole-table restoration lowers attack success from 95.1% to zero, while final-row zeroing leaves 94.8%. At the highest BF16 table rate, clean perplexity ri
    
[^39]: VisualFD-27k：利用流式因果视觉-语音推演构建2.7万小时视听全双工对话数据集

    VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout

    [https://arxiv.org/abs/2612.46430](https://arxiv.org/abs/2612.46430)

    提出了可扩展的VisualFD框架，通过流式因果视觉-语音推演使合成的全双工对话与真实视频的动态演变同步对齐，构建了包含27.3K小时、近60万段对话的VisualFD-27k大规模视听全双工对话数据集。

    

    多模态助手正朝着全双工、全方位交互的方向演进——能够同时观看、倾听和说话。然而，能够捕捉持续语音与动态演变视觉场景之间连续对齐关系的大规模开放数据集仍然稀缺。为弥合这一差距，我们提出了VisualFD，一个从真实世界视频合成视听全双工对话的可扩展框架。我们从170万个源视频中筛选出适合持续交互的视频，并利用62万用户画像构建角色特定的分层视觉上下文。随后，流式因果视觉-语音推演将这些上下文与合成的语音时序相结合，使对话与逐步展开的视频同步进行，将每个参与者的决策建立在其迄今所见所闻的基础之上。最终构建的VisualFD-27k数据集包含27.3K小时的全双工交互，涵盖基于30万个真实世界视频的近60万段对话，并具有平衡的……（原文摘要至此截断）

    arXiv:2612.46430v1 Announce Type: cross  Abstract: Multimodal assistants are evolving toward full-duplex, omni interaction--seeing, listening, and speaking concurrently. Yet large-scale open datasets that capture the continuous alignment between ongoing speech and evolving visual scenes remain scarce. To bridge this gap, we introduce VisualFD, a scalable framework for synthesizing audio-visual full-duplex dialogue from real-world videos. We curate videos suitable for sustained interaction from 1.7 million source videos and leverage 620K user personas to construct role-specific hierarchical visual contexts. Streaming Causal Vision-Speech Rollout then combines these contexts with synthesized speech timing to synchronize dialogue with the unfolding video, grounding each participant's decisions in what they have seen and heard so far. The resulting VisualFD-27k comprises 27.3K hours of full-duplex interaction across nearly 600K dialogues grounded in 300K real-world videos, with balanced co
    
[^40]: SPOF-Bench：在相同预算下对LLM智能体与System-1决策模型进行多跳第四方风险的统一评估

    SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models

    [https://arxiv.org/abs/2612.46406](https://arxiv.org/abs/2612.46406)

    该论文提出SPOF-Bench，首个在相同探测预算下通过隐藏多跳供应商图、反捷径检查与可复现蒙特卡洛估值，统一评测工具调用型LLM智能体与System-1决策模型应对第四方单点故障（关联性中断）风险能力的开放确定性承保基准。

    

    当名义上冗余的供应商实际上共享某个未被观测到的上游组件时，企业风险智能体会面临关联性故障。现有的大多数多期基准仅用单一的终端得分来汇总轨迹，并且将调用工具的大语言模型（LLM）与单次前向的System-1决策模型分开评估。我们提出SPOF-Bench，这是一个开放、确定性的承保基准，建立在隐藏的两跳与三跳供应商图之上：其上游核心会逐步退化，供应商会在评估期中途“重新接线”且不披露新的目标供应商。借助带密钥的SHA-256状态分叉、14项反捷径检查以及固定清算的蒙特卡洛Run-off估值（离线重放差异为0.000000），我们在完全相同的探测预算下评估了10个工具调用型LLM、11个System-1决策模型以及一个经典的预算化贝叶斯隐马尔可夫滤波器。在64个配对世界（初始资本为28万模拟美元）中，Gemini 4 Neon、Claude Opus 5.5与GPT-6.3-Astra 达到了……（原文摘要在此处被截断）

    arXiv:2612.46406v1 Announce Type: cross  Abstract: Enterprise risk agents face correlated outages when nominally redundant suppliers share an unobserved upstream component. Most multi-period benchmarks summarize trajectories with a single terminal score and evaluate tool-calling large language models (LLMs) separately from single-pass System-1 decision models. We present SPOF-Bench, an open deterministic underwriting benchmark over hidden two- and three-hop vendor graphs whose upstream cores degrade and whose vendors re-wire mid-horizon without disclosing the new target. Using keyed SHA-256 state forking, 14 anti-shortcut checks, and fixed-liquidation Monte Carlo Run-off valuation (0.000000 offline replay discrepancy), we evaluate 10 tool-calling LLMs, 11 System-1 decision models, and a classical budgeted Bayesian hidden Markov filter under identical probe budgets. Across 64 paired worlds (starting capital 280k simulated USD), Gemini 4 Neon, Claude Opus 5.5, and GPT-6.3-Astra achieve n
    
[^41]: 删除以欺骗：将大语言模型智能体中的提示注入净化器武器化

    Delete-to-Deceive: Weaponizing Prompt Injection Sanitizers in LLM Agents

    [https://arxiv.org/abs/2612.46389](https://arxiv.org/abs/2612.46389)

    该论文提出了“移除劫持”这一新威胁：攻击者通过在无法直接修改的任务关键值附近布置轻微触发器，利用提示注入净化器的删除机制使智能体接受被动替代值或中止任务，并据此开发了自动化、无梯度的攻击流水线D2D。

    

    检测后移除类防御通过从不可信的工具输出中剥离可疑片段，来保护语言模型智能体免受间接提示注入攻击。然而这些被移除的片段中也可能包含对任务至关重要的信息。我们展示了这种重叠如何将净化过程转变为一种由攻击者控制的删除原语。自适应攻击者可以在其无法直接修改的关键值附近放置一个轻微的触发器。当净化器将两者一并移除时，智能体可能会采用被动的替代值（完整性破坏），或者中止任务（可用性失败）。我们将这一威胁形式化为“移除劫持”，并开发了D2D——一个自动化、无需梯度的攻击流水线。D2D能够识别任务关键值，将触发器模板与每个净化器的定位机制相匹配，并在无需查询目标智能体的情况下离线选择触发器。它还会校准被动替代值，使其在真实值仍然可见时不影响智能体的决策。我们比较了智能体在相同攻击下的行为表现……

    arXiv:2612.46389v1 Announce Type: cross  Abstract: Detect-then-remove defenses protect language model agents from indirect prompt injection by stripping suspicious spans from untrusted tool outputs. These spans can also contain facts essential to the task. We show how this overlap turns sanitization into an attacker-controlled deletion primitive. An adaptive attacker places a mild trigger near a value they cannot modify directly. When the sanitizer removes both, the agent may adopt a passive substitute (integrity compromise) or abort the task (availability failure). We formalize this threat as removal hijacking and develop D2D, an automated, gradient-free pipeline. D2D identifies task-critical values, matches trigger templates to each sanitizer's localization mechanism, and selects triggers offline without querying the target agent. It also calibrates passive substitutes to avoid influencing decisions while the true value remains visible. We compare agent behavior on identical attacked
    
[^42]: 引导还是存储？劫持潜在思维以检验我们如何解读它们

    Steering or Storing? Hijacking Latent Thoughts to Test How We Interpret Them

    [https://arxiv.org/abs/2612.46372](https://arxiv.org/abs/2612.46372)

    该论文提出将隐藏状态子空间的“控制能力”与“信息价值”分开评估的新范式，通过对抗攻击和跨问题内容迁移实验，证实了DAS所发现的子空间对模型答案具有真实的控制作用。

    

    可解释性方法通过发现隐藏状态子空间，使其成为我们解释、监控和编辑模型时信赖的对象。分布式对齐搜索（DAS）作为一种领先方法，使用相同的操作来发现和检验子空间：在不同输入之间交换其内容，并检查答案是否如预期般改变。但一个仅起引导作用的子空间，与一个真正存储我们所读取中间值的子空间，都能通过这项测试。本研究将“控制”与“价值”分开进行检验。对于控制，我们采用对抗攻击——它寻找能产生指定答案的最小编辑，且从不接触该子空间。对于价值，我们将子空间的内容迁移到无关的问题中，检验模型是否会对其进行计算。在三个于隐藏状态中进行推理的小型模型上，攻击方法将1.8至3.6倍的编辑量集中于DAS子空间（相比同等敏感的其他子空间），且在该处所需的编辑更小，这证明其对答案的控制是真实存在的。其承载的价值在GPT中往往也能得以延续。

    arXiv:2612.46372v1 Announce Type: new  Abstract: Interpretability methods find hidden-state subspaces that we trust to explain, monitor and edit models. Distributed alignment search (DAS), a leading method, finds and tests a subspace with the same operation: swapping its content between inputs and checking that the answer changes as expected. But a subspace that only steers the answer can pass this test just like one that stores the intermediate value we read into it. Here we test control and value separately. For control, we use adversarial attacks, which seek a small edit producing a chosen answer and never see the subspace. For value, we move the subspace's content into unrelated problems and ask whether the model computes with it. In three small models that reason in hidden states, attacks put 1.8-3.6 times as much of their edit in the DAS subspace as in equally sensitive ones, and need smaller edits there, so its control over the answer is real. The value often carries over in GPT
    
[^43]: 先澄清再编辑：解决意图对齐图像编辑中的歧义问题

    Clarify Before You Edit: Resolving Ambiguity in Intent-Aligned Image Editing

    [https://arxiv.org/abs/2612.46362](https://arxiv.org/abs/2612.46362)

    该论文提出通过比较多个编辑模型的分歧来构建包含31,869个澄清问题的ClearEdit数据集，并利用监督微调与GRPO强化学习训练ClarA智能体，使其在执行编辑前主动提出澄清性问题以解决用户请求的歧义，从而实现更符合用户真实意图的图像编辑。

    

    在指令引导的图像编辑中，用户的请求往往不够明确，这使得编辑模型需要做出可能与用户意图不一致的假设。我们训练了一个主动式图像编辑智能体，当遇到不明确的编辑请求时，它会在执行编辑之前提出澄清性问题，以引出用户的隐藏意图，最终产生更符合用户心中所想的编辑结果。我们推出了ClearEdit数据集，包含9,846个图像编辑任务中的31,869个澄清性问题。为了构建该数据集，我们比较了五个图像编辑模型在相同请求下的编辑结果，并利用它们之间分歧的编辑选择来识别可能尚未解决的决策，以便进行澄清。我们使用ClearEdit通过监督微调和使用GRPO的强化学习来训练图像编辑的澄清智能体ClarA。ClarA在澄清问题方面取得了0.74的F1分数。

    arXiv:2612.46362v1 Announce Type: cross  Abstract: In instruction-guided image editing, users' requests are often underspecified, leaving editing models to make assumptions that may not align with users' intentions. We train a proactive image editing agent that, when presented with underspecified edit requests, formulates clarification questions to elicit a user's hidden intents before an edit is executed, ultimately resulting in edits that better align with what the user has in mind. We introduce the ClearEdit dataset, comprising 31,869 clarification questions across 9,846 image editing tasks. To construct the dataset, we compare edits from five image editing models given the same request and use their diverging editing choices to identify potentially unresolved decisions for clarification. We use ClearEdit to train a clarification agent for image editing, ClarA, through supervised fine-tuning and reinforcement learning with GRPO. ClarA achieves an F1 score of 0.74 in clarification qu
    
[^44]: PatentSim：利用引文信息嵌入改进全球现有技术检索

    PatentSim: Improving Global Prior-Art Retrieval with Citation-Informed Embeddings

    [https://arxiv.org/abs/2612.46361](https://arxiv.org/abs/2612.46361)

    PatentSim通过审查员引文适配的80亿参数通用嵌入模型，在全球7420万英文专利族的现有技术检索上超越了专用专利编码器和公开索引，并开源了基准、代码和权重。

    

    PatentSim是一个通用的80亿参数嵌入模型，通过审查员X和Y引文进行适配，在全球7420万英文专利族的档案库中，在留出的现有技术检索任务和公开的PaECTER索引上均超越了专用专利编码器。适配过程在英文标题和摘要上使用LoRA方法。在一个包含50万专利族的留出基准上，紧凑的1024维PatentSim向量能在90%的查询中于前22个结果内找到被引用的专利族，而最强的专利编码器需要47个结果。在全球档案库中，PatentSim在41.5%的查询中将被引用专利族排在前20名，而公开的PaECTER索引为32.2%，未调优的BM25仅为19.9%。在独立的DAPFAM基准上，它将被引用专利族的排名高于所有外部基线，尽管PatEmbed-large在前500名内找回了更多被引用的专利族。基准、代码和适配器权重均已公开发布。

    arXiv:2612.46361v1 Announce Type: cross  Abstract: PatentSim, a general-purpose 8-billion-parameter embedding model adapted with examiner X and Y citations, outperforms dedicated patent encoders on held-out prior-art retrieval and the public PaECTER index across the global archive of 74.2 million English patent families. Adaptation uses LoRA on English titles and abstracts. On a held-out benchmark of 500,000 families, compact 1,024-dimensional PatentSim vectors find a cited family within the top 22 results for 90% of queries; the strongest patent encoder needs 47. In the global archive, PatentSim places a cited family in the top 20 for 41.5% of queries, against 32.2% for the public PaECTER index and 19.9% for untuned BM25. On the independent DAPFAM benchmark, it ranks cited families higher than all external baselines, although PatEmbed-large recovers more of them within the top 500. Benchmark, code, and adapter weights are openly released.
    
[^45]: 人类可读的数值提升决策模型的幻觉检测能力：一项关于用于回复验证的工具结果格式的预设定研究

    Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation

    [https://arxiv.org/abs/2612.46346](https://arxiv.org/abs/2612.46346)

    研究发现，将工具结果中的日期、时间和金额以人类可读的格式呈现，能使决策模型检测智能体回复幻觉的准确率平均提升13.8个百分点，从而大幅缩小了其与LLM裁判之间近12个百分点的性能差距。

    

    通过外部工具执行操作的智能体会根据工具结果起草回复，而回复可能陈述工具结果并不支持的内容。决策模型（decision models）针对类型化的问题返回概率而不是生成文本，能以大语言模型（LLM）裁判的一小部分成本和延迟来验证每一条此类回复。然而，在原始工具结果上，它们的准确率明显更低：在200个案例的比较中，决策模型检测幻觉回复的准确率为84.5%，而LLM裁判可达96.0%。我们找出了缩小这一差距的关键因素。在一项采用预先设定分析计划的析因研究中，我们改变工具结果表示方式的六个二元属性（共64种格式），并在来自10个应用、25个操作的1,300个留出案例上进行评估。其中一个属性解释了这一效果：以人类可读的形式书写日期、时间和金额，在所有组合上平均产生+13.8个准确率百分点的主效应（95%置信区间为11.7至16.0）。

    arXiv:2612.46346v1 Announce Type: cross  Abstract: Agents that act through external tools draft replies from tool results, and a reply can state something the result does not support. Decision models, which return a probability for a typed question instead of generating text, can validate every such reply at a fraction of the cost and latency of an LLM judge. On raw tool results, however, they are markedly less accurate: on a 200-case comparison a decision model detects hallucinated replies with 84.5% accuracy where an LLM judge reaches 96.0%. We identify what closes this gap. In a factorial study with a pre-specified analysis plan, we vary six binary properties of the tool result's representation (64 formats) and evaluate Jev on 1,300 held-out cases from 25 actions across 10 applications. One property accounts for the effect. Writing dates, times, and amounts in human-readable form has a main effect of +13.8 accuracy points (95% CI 11.7 to 16.0) averaged over all combinations of the o
    
[^46]: BanglaGram：基于 Lean 4 的大规模机器验证孟加拉语语法资源

    BanglaGram: A Large-Scale Machine-Checked Resource for Bengali Grammar in Lean 4

    [https://arxiv.org/abs/2612.46343](https://arxiv.org/abs/2612.46343)

    BanglaGram 在 Lean 4 中构建了大规模机器验证的孟加拉语语法形式化资源，将两本语法教科书的 2,098 个条目链接为可编译的定义、定理与证明，并通过审计和自动化评估区分了证明有效性与源文本覆盖率。

    

    一个证明可以确立孟加拉语词形的某种性质，同时却不明确其语法限制。BanglaGram 将来自两本孟加拉语语法教科书的 2,098 个条目与 Lean 4 的定义、定理和证明相链接。每个条目都记录了其来源页面及其所形式化的段落。全部 2,098 个模块均可编译通过。对构建过程中接受的 1,953 个条目的审计发现，没有任何证明依赖于 Lean 的占位符公理。第二次自动化评估将各模块与重建的页面及目标段落直接对比，且未使用中间规范和先前的判断。在 1,953 个被接受的条目中，1,147 个（58.7%）通过了该评估，评估者将其余 806 个中的 632 个归类为部分匹配。这些结果区分了证明的有效性与对源文本段落的覆盖程度。两项评估使用了相同的模型系列，且未收集人类参考判断。

    arXiv:2612.46343v1 Announce Type: new  Abstract: A proof can establish a property of a Bengali word form while leaving its grammatical restrictions unspecified. BanglaGram links 2,098 entries from two Bengali grammar textbooks to Lean 4 definitions, theorems and proofs. Each entry records its source page and the passage it formalizes. All 2,098 modules compile. An audit of the 1,953 entries accepted during construction found no proof dependencies on Lean's placeholder axiom. A second automated evaluation compared the modules directly with the reconstructed pages and target passages, withholding intermediate specifications and earlier judgments. Of the 1,953 accepted entries, 1,147 (58.7%) passed this evaluation. The evaluator classified 632 of the remaining 806 as partial matches. These results distinguish proof validity from coverage of the source passage. Both evaluations used the same model family, and no human reference judgments were collected.
    
[^47]: NAJD：面向海湾阿拉伯语、聚焦纳季迪方言的参数高效端到端语音到语音助手

    NAJD: A Parameter-Efficient End-to-End Speech-to-Speech Assistant for Gulf Arabic with a Focus on Najdi

    [https://arxiv.org/abs/2612.46332](https://arxiv.org/abs/2612.46332)

    NAJD 是首个聚焦沙特纳季迪方言的海湾阿拉伯语端到端语音到语音助手，通过仅训练约 1.4% 的参数（24.1M）让冻结的 20 亿参数音频语言模型实现听问题、用纳季迪文本作答并以语音输出答案。

    

    端到端口语语言模型在语音理解与生成方面已取得显著进展。然而，海湾阿拉伯语方言在现有研究中仍然缺乏关注。我们提出了 NAJD（Najdi Audio for Joint Dialogue，纳季迪语音联合对话），这是一个面向海湾阿拉伯语的参数高效端到端语音到语音助手，特别聚焦于纳季迪方言，即沙特阿拉伯中部地区的方言。它在一个已发布的 20 亿参数音频语言模型基础上进行扩展，使其能够听取问题、用纳季迪文本作答并说出答案，同时语言模型本身保持冻结。听与答部分仅训练 24.1M（2410 万）参数，约为语言模型规模的 1.4%。语音部分单独训练，且仅在答案文本生成完毕后才启用，因此不会改变文本内容。通过一个带有小型适配器的冻结阿拉伯语自监督编码器，结合冻结语言模型上的低秩适配器以及更多的训练语音，降低了字符错误率。

    arXiv:2612.46332v1 Announce Type: new  Abstract: End-to-end spoken language models have demonstrated significant advances in speech understanding and generation. However, Gulf Arabic dialects remain underrepresented in existing research. We introduce NAJD (Najdi Audio for Joint Dialogue), a parameter-efficient end-to-end speech-to-speech assistant for Gulf Arabic, with a particular focus on Najdi, the dialect of central Saudi Arabia. It extends a released two-billion- parameter audio language model to listen to a question, answer it in Najdi text and speak the answer, while its language model stays frozen. Listening and answering train only 24.1M parameters, about 1.4% of the size of the language model. The voice is trained separately and switched on only after the answer is written, so it leaves the text unchanged. A frozen Arabic self-supervised encoder with a small adapter, together with a low-rank adapter on the frozen language model and more training speech, lowers the character e
    
[^48]: 发现错误还不够：审计连续韩国手语界面中的修复机会

    Finding Errors Is Not Enough: Auditing Repair Opportunities in Continuous Korean Sign Language Interfaces

    [https://arxiv.org/abs/2612.46305](https://arxiv.org/abs/2612.46305)

    该论文通过审计连续韩国手语识别界面中的修复机会，发现仅靠置信度检测错误并不足够——许多被识别的错误因缺少正确候选标签或对应的预测片段而实际上无法通过界面修复，从而揭示了手语识别纠错界面设计中“可修复性”这一被忽视的关键瓶颈。

    

    基于置信度的澄清机制能够识别不确定的手语预测结果，但被选中的错误仍可能无法通过界面进行修正。我们在会话修复循环中回顾性地审计了这些修复机会，该原型系统用于审查连续韩国手语（KSL）的识别结果。在56个视频片段上，在每片段最多两个问题的限制下，基于置信度的选择捕获了23.0%的错误预测，接近受提案约束的错误选择理想上限（23.7%）。然而，在140个错误词汇预测中，只有34个在显示的五个候选标签中包含其参考标签；在87个被漏掉的手语中，有37个没有任何与之重叠的预测片段。在理想化用户响应下，仅通过候选选择，置信度引导的修正可将词汇F1从22.5提升至24.9，而允许输入文本标签时则可达32.2。此外，手部感知分析还揭示了单流评估目标排除了部分标注重叠……

    arXiv:2612.46305v1 Announce Type: cross  Abstract: Confidence-based clarification can identify uncertain sign-language predictions, but a selected error may still be impossible to correct through the interface. We retrospectively audit these repair opportunities in Conversational Repair Loop (CRL), a prototype for reviewing continuous Korean Sign Language (KSL) recognition. On 56 clips, confidence-based selection captures 23.0% of erroneous predictions under a two-question-per-clip cap, close to a proposal-constrained error-selection oracle (23.7%). Yet only 34/140 wrong-gloss predictions contain their reference label among five displayed candidates, and 37/87 missed signs lack any overlapping predicted segment. Under idealized user responses, confidence-selected corrections improve gloss F1 from 22.5 to 24.9 with candidate selection alone, versus 32.2 when typed labels are allowed. A hand-aware analysis also reveals that the single-stream evaluation target excludes annotations overlap
    
[^49]: Deixis：通过两个点遵循反事实机器人指令

    Deixis: Following Counterfactual Robot Instructions through Two Points

    [https://arxiv.org/abs/2612.46275](https://arxiv.org/abs/2612.46275)

    提出Deixis方法，通过微调的视觉-语言模型将指令转化为“拾取点”和“放置点”两个点，让固定提示下的VLA策略仅依据这两个点执行任务，从而显著提升机器人遵循反事实指令的能力。

    

    在机器人演示数据上微调的视觉-语言-动作模型常常忽略指令：当被要求拿起一个小烤盅时，它们却移动训练中见过的碗。Deixis（得名于像“这个”这样通过指点来指称的指示词）仅以两个点的形式将指令传递给策略。一个经过微调的视觉-语言模型——指针模型——读取指令和图像，并标记出要拾取的物体和要放置的位置。策略在固定提示词下观看以这两个点为中心或围绕这两个点进行遮蔽的图像。在仅改变指令的LIBERO-CF Spatial基准上，相比用指令直接微调的同一策略，X-VLA的成功率从7%提升到53%，π₀.₅从20%提升到61%。在VLABench上，首个抓取的物体更常符合指令要求，但只有π₀.₅完成了更多任务，而X-VLA在原始指令上的成功率则有所下降。在策略权重固定的情况下，在否定指令上重新训练指针模型可提升成功率。

    arXiv:2612.46275v1 Announce Type: cross  Abstract: Vision-language-action models fine-tuned on robot demonstrations often ignore the instruction. Asked to pick up a ramekin where they were trained to move a bowl, they move the bowl. Deixis, named after words like "this" that refer by pointing, passes the instruction to the policy only as two points. A fine-tuned vision-language model, the pointer, reads instruction and image and marks the object to pick and the place to put it. The policy sees the image centred on or masked around these points, under a fixed prompt. On LIBERO-CF Spatial, which changes only the instruction, success rises from 7% to 53% for X-VLA and from 20% to 61% for $\pi_{0.5}$ over the same policy fine-tuned with the instruction. On VLABench, the first object grasped is more often the instructed one, but only $\pi_{0.5}$ completes more tasks, and X-VLA loses success on the original instructions. With policy weights fixed, retraining the pointer on negation raises su
    
[^50]: TandemMem：面向多方对话的稀疏写入、串联读取记忆系统

    TandemMem: Sparse-Write, Tandem-Read Memory for Multi-Party Conversations

    [https://arxiv.org/abs/2612.46241](https://arxiv.org/abs/2612.46241)

    提出TandemMem框架，通过稀疏写入与串联读取机制将原始消息留存与上下文标注分离，并显式建立笔记与证据之间的依赖关系，使多方对话长期记忆在共享评估协议下达到61.08%的准确率。

    

    面向多方对话的长期记忆需要在不丢失贡献成立时的原始条件的前提下，连接不同说话者之间的发言内容。近期的系统通过组织事实、用户画像或证据链来实现记忆，但恢复相关来源与选择完整的答案上下文是两个不同的问题。我们提出了TandemMem，一个稀疏写入、串联读取的框架，它将原始消息留存与上下文标注分离，并在上下文组装过程中将笔记与证据之间的依赖关系显式化。在写入时，所有消息保持可检索状态，同时通过固定的记忆需求查询选择邻域，以进行有来源支撑的上下文解读。在读取时，双向检索与单趟规划器收集互补证据，同时目的感知的重排序与路由感知的组合方式让被选中的笔记连同其完整的源消息一并进入上下文。在与GPT-4.1-mini共享的评估协议下，TandemMem达到了61.08%的准确率。

    arXiv:2612.46241v1 Announce Type: new  Abstract: Long-term memory for multi-party conversations must connect contributions across speakers without losing the original conditions under which they hold. Recent systems organize facts, profiles, or evidence chains, but recovering relevant sources and selecting a complete answer context are different problems. We introduce TandemMem, a sparse-write, tandem-read framework that separates raw retention from contextual annotation and makes note-evidence dependencies explicit during context assembly. At write time, all messages remain searchable, while fixed memory-demand queries select neighborhoods for source-backed context interpretation. At read time, bidirectional retrieval and a single-pass planner collect complementary evidence, while purpose-aware reranking and route-aware composition admit selected notes together with their complete source messages. Under a shared evaluation protocol with GPT-4.1-mini, TandemMem reaches 61.08\% accuracy
    
[^51]: 从权重共享到电路复用：在循环Transformer中实现静默串行计算

    From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers

    [https://arxiv.org/abs/2612.46180](https://arxiv.org/abs/2612.46180)

    该研究将单次前向传播的串行计算分解为单次执行、传递与重复执行，发现困难算术的重复执行能力在现有模型中普遍停滞，并提出利用循环Transformer的权重共享实现电路复用，从而支持“静默”串行计算。

    

    为什么没有思维链的语言模型能够独立解决困难的算术问题，却在串行组合时停滞不前？先前的工作将这种“反转阻塞”归因于精确算术电路集中在靠近输出层的区域。通过对37个模型和143个算子的分析，我们将单次前向传播中的串行计算分解为：单次执行（独立求解一个算子）、传递（将结果向下游传递）和重复执行（在一次传播中反复调用同一算子而不进行代数合并）。单次执行随模型规模扩展，传递跟随残差架构，而困难算术的重复执行却在规模扩大和后训练中均停滞不前。少数闭源前沿模型打破了这一瓶颈，在其已能单步掌握的困难算术上，静默重复执行和多步深度获得了显著提升。在不假设闭源模型内部机制的前提下，这提出了一个机制性问题。循环Transformer应用共享权重……（原文摘要在此处截断）

    arXiv:2612.46180v1 Announce Type: new  Abstract: Why can language models without chain of thought (CoT) solve difficult arithmetic in isolation yet stall when composing it serially? Prior work attributed this reversal blocking to exact arithmetic circuits concentrating near output layers. Across 37 models and 143 operators, we decompose single-forward-pass serial computation into single execution (solving an operator alone), transfer (passing its result downstream), and re-execution (invoking the same operator repeatedly in one pass without algebraic merging). Single execution scales with size and transfer tracks residual architecture, whereas hard-arithmetic re-execution stagnates across scale and post-training. A few closed frontier models break this plateau with sharp gains in silent re-execution and multi-step depth on hard arithmetic they already master in one step.   Without presuming closed-model internals, this poses a mechanistic question. Looped Transformers apply shared weig
    
[^52]: Keepace.ai 1.5：通过内化领域专业知识实现更优的训练方案设计

    Keepace.ai 1.5: Better Workout Design by Internalizing Domain Expertise

    [https://arxiv.org/abs/2612.46160](https://arxiv.org/abs/2612.46160)

    该论文提出 Keepace.ai 1.5，通过“先修复指令遵循、在守护它的同时强化三项核心能力、再用在策略自蒸馏把教练准则内化到模型中”的三步后训练方法，摆脱对冗长系统提示词的依赖，从而设计出更优的训练方案。

    

    Keepace.ai 1.5 是我们运动与健康语言模型的第二个版本，它所设计的训练方案优于 Keepace.ai 1.0，且设计背后的领域专业知识现在由模型自身掌握，而非通过提示词提供。Keepace.ai 1.0 每个课程都依靠一份约 15,800 字符的系统提示词来获得这些专业知识，却仍然违反了其中写明的准则。请求与产品之间变化的内容应放在提示词中；对任何教练都普遍适用的内容应放在模型中。保留在提示词中的内容必须严格按字面遵循，然而领域训练会侵蚀指令遵循能力：Keepace.ai 1.0 已经表现出这一问题，我们所基于的更新的基础模型再次证实了这一点。因此我们采用三步后训练流程：在引入任何领域数据之前先修复指令遵循能力，在守护该能力的同时强化三项核心能力，并通过在策略自蒸馏将准则内化，即由阅读准则的模型自我教学。

    arXiv:2612.46160v1 Announce Type: new  Abstract: Keepace.ai 1.5, the second release of our sports-and-health language model, designs a workout better than Keepace.ai 1.0, and the domain expertise behind the design is now held by the model instead of supplied by the prompt. Keepace.ai 1.0 was given that expertise in a system prompt of about 15,800 characters for every course, and still broke the guidelines written there. What varies between requests and products belongs in the prompt; what holds for any coach belongs in the model. What stays in the prompt must then be followed as written, yet domain training wears instruction following away: Keepace.ai 1.0 showed it, and the newer base we build on shows it again. We therefore post-train in three steps: repair instruction following before any domain data is used, strengthen the three core capabilities while guarding it, and internalize the guidelines by on-policy self-distillation, in which the model reading the guidelines teaches itself
    
[^53]: 谁是“你”？语境干预揭示了语言模型自我报告的什么

    Who Is "You"? What Context Interventions Reveal About Language Model Self-Reports

    [https://arxiv.org/abs/2612.46129](https://arxiv.org/abs/2612.46129)

    该研究通过对五个开放权重语言模型的预注册实验发现，模型的自我报告对对话上下文和问题措辞的微小变化高度敏感（表现为“指称漂移”和“格式延续”两种效应），且总体分数会掩盖大量标签层面的不稳定，表明此类自述更多反映习得的对话策略而非稳定的内在状态。

    

    当一个语言模型报告某种感受时，它的回答在多大程度上取决于它所描述的状态，又在多大程度上取决于它习得的对话策略？在针对五个开放权重模型的预注册实验中，我们改变对话上下文和问题措辞，并使用经过人类标签验证的评判模型对自由文本回答进行分类。我们识别出两种失败模式：在一段普通对话之后，模型开始将关于“你”的问题解读为关于一般人的问题（指称漂移，referent drift）；而重新调整先前要求简短回答的请求的位置，则可能将否定回答变为肯定回答（格式延续，format carry-over）。这两种效应在新对话中以及关于普通能力的问题上均可复现。总体分数掩盖了显著的反应不稳定性：Llama 的主张分数变化不足一分，而至少 28% 的配对标签却发生了改变。我们界定了在固定目标下必须持续存在的最小偏移，并确定了……（原文在此处截断）

    arXiv:2612.46129v1 Announce Type: cross  Abstract: When a language model reports a feeling, how much does its answer depend on the state it describes, and how much on its learned conversational policy? In preregistered experiments on five open-weight models, we vary conversational context and question wording, classifying free-text responses using a judge validated against human labels. We identify two failure modes: after an ordinary conversation, models begin interpreting questions about "you" as questions about people in general (referent drift), while repositioning an earlier request for short answers can turn a denial into an affirmation (format carry-over). Both effects replicate on new conversations and on questions about ordinary capabilities. Aggregate scores conceal substantial response instability: Llama's claim score changes by less than one point while at least 28% of paired labels change. We bound the minimum shift that must persist at a fixed target and establish when co
    
[^54]: 流畅创意写作中原创性的零样本评估

    Zero-Shot Evaluation of Originality in Fluent Creative Writing

    [https://arxiv.org/abs/2612.46127](https://arxiv.org/abs/2612.46127)

    提出零样本指标CRS，通过反转RLHF奖励模型的评分信号并在提示特定参考组内重新缩放，实现大规模创意写作原创性的自动评估，且与专家判断正相关。

    

    在大规模上评估创意写作仍然十分困难，因为创造力依赖于具体情境，通常需要专家判断。我们提出了惯例反转分数（Conventionality-Reversed Score, CRS），这是一种用于在流畅且连贯的创意写作中识别原创性的零样本指标。CRS 将现成的 RLHF 奖励模型重新用作原创性信号：由于此类模型被训练为偏好安全、有帮助且符合事实的回答，较低的奖励分数可能表明文本偏离了常规写作模式。CRS 对奖励模型的取反输出进行集成，并在针对特定提示的参考组内进行重新缩放，使每篇文本能够相对于同一提示的其他合理回答进行评估。在创意写作任务上的实验表明，CRS 与专家对原创性的判断呈正相关。这些发现表明，反向的奖励模型信号可以在无需任务特定训练的情况下，支持对原创性写作的可扩展评估。

    arXiv:2612.46127v1 Announce Type: cross  Abstract: Evaluating creative writing at scale remains difficult because creativity is context-dependent and usually requires expert judgement. We propose Conventionality-Reversed Score (CRS), a zero-shot metric for identifying originality in fluent and coherent creative writing. CRS repurposes off-the-shelf RLHF reward models as signals of originality: because such models are trained to prefer safe, helpful, and factual responses, lower reward scores may indicate departures from conventional writing patterns. CRS ensembles negated reward-model outputs and rescales them within prompt-specific reference groups, allowing each text to be evaluated relative to other plausible responses to the same prompt. Experiments on creative writing tasks show that CRS is positively associated with expert judgements of originality. These findings suggest that inverse reward-model signals can support scalable evaluation of original writing without task-specific t
    
[^55]: 相同的检查点，相反的结论：评估选择如何塑造后训练中测得的证据使用

    Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training

    [https://arxiv.org/abs/2612.46119](https://arxiv.org/abs/2612.46119)

    该研究发现，评估方法的选择（提示格式与生成 token 预算）会彻底改变对后训练是否增强模型沿用段落错误答案这一现象的测量结果，同一组模型检查点在不同评估设置下可以得出截然相反的结论。

    

    后训练是否会使语言模型更倾向于重复段落中的错误答案？我们在两种提示格式和两种生成长度限制下，对 OLMo 2 7B 在 4,798 个 PopQA 条目上进行了测试。在纯文本格式下，当生成限制为 32 个 token 时，从直接偏好优化（DPO）到基于可验证奖励的强化学习（RLVR），仅提及错误候选答案的回复比例上升了 6.04 个百分点；而在 128 个 token 的限制下对相同的续写内容进行评分时，该比例反而下降了 1.40 个百分点。在使用原生对话格式时，两种变化都接近于零。生成 token 预算的影响在两种格式之间相差 7.46 个百分点（95% 置信区间 [6.65, 8.27]）。在使用原生对话格式和 128 个 token 限制时，所有三个经过后训练的检查点在 97%–98% 的条目上都仅提及错误候选答案。即使某个检查点在没有提供段落时仅提及正确答案，人类评估者估计它在提供段落后仍有 89% 的时间仅提及错误候选答案。我们的提示设计主动邀请模型使用段落内容。在 Tülu 3 8B 上，针对每个检查点进行评分……（摘要在此处被截断）

    arXiv:2612.46119v1 Announce Type: cross  Abstract: Does post-training make language models more likely to repeat a false answer from a passage? We tested OLMo~2 7B on 4,798 PopQA items under two prompt formats and two generation limits. With plain text, the share of responses naming only the false candidate rose by 6.04 percentage points from direct preference optimization to reinforcement learning with verifiable rewards at 32 tokens. Scoring the same continuations at 128 tokens yielded a 1.40-point decline. With native chat, both changes were near zero. The budget effects differed by 7.46 points across formats (95\% CI [6.65, 8.27]). With native chat at 128 tokens, all three post-trained checkpoints named only the false candidate on 97--98\% of items. Even when a checkpoint had named only the correct answer without a passage, human raters estimated that it named only the false candidate 89\% of the time. Our prompt invited passage use. On T\"ulu~3 8B, scoring against each checkpoint'
    
[^56]: OpenGradeBench：一个用于多模态开放性回答评分的教师评分标准基准

    OpenGradeBench: A Teacher-Rubric Benchmark for Multimodal Open-Ended Response Grading

    [https://arxiv.org/abs/2612.46110](https://arxiv.org/abs/2612.46110)

    该论文提出OpenGradeBench，一个基于教师评分标准的无参考基准，利用45种答案操作对K-12手写中文开放性回答进行多模态评分，最佳模型达到72.2%的准确率。

    

    评估开放性回答是LLM-as-a-Judge系统、过程奖励建模和教育评分的核心。有效答案在推理和内容上可能存在差异：学生可能针对图表提出不同的有效问题、为出乎意料的观点进行辩护，或仅识别出诗歌中两种情绪中的一种。将回答与单一标准答案进行比较无法可靠地区分这些情况。我们提出了OpenGradeBench，这是一个无需参考答案的基准，用于对图像中手写的中文K-12学生回答进行评分。其九学科分类体系将45种答案操作组织为三个任务族，经验丰富的教师使用课程指南将四种判定结果（正确、错误、部分正确和未作答）与计入分数的证据、错误和遗漏相关联。在允许使用OCR和布局分析的1,302个已作答目标上，表现最佳的模型达到72.2%的准确率。在两个基础模型上，评分标准的生成与应用占……

    arXiv:2612.46110v1 Announce Type: new  Abstract: Evaluating open-ended responses is central to LLM-as-a-Judge systems, process reward modeling, and educational grading. Valid answers can differ in both reasoning and content: a student may pose a different valid question about a chart, defend an unexpected position, or identify only one of two emotions in a poem. Comparing the response with a single solution cannot reliably distinguish these cases. We introduce OpenGradeBench, a reference-free benchmark for grading handwritten Chinese K-12 responses from images. Its nine-subject taxonomy organizes 45 answer operations into three task families, where experienced teachers use curriculum guides to link four verdicts (correct, incorrect, partially correct, and unanswered) to credited evidence, errors, and omissions. On 1,302 answered targets with OCR and layout permitted, the best-performing model achieves 72.2% accuracy. Across the two base models, rubric proposal and application account f
    
[^57]: 少量种子并不足够：面向推测解码草稿模型自适应的提示词扩展

    Few Seeds Are Not Enough: Prompt Expansion for Speculative Drafter Adaptation

    [https://arxiv.org/abs/2612.46107](https://arxiv.org/abs/2612.46107)

    本研究发现在仅有少量真实提示的冷启动场景下，针对推测解码草稿模型的自适应中，从相同提示反复采样响应会快速饱和并存在高度冗余，而通过（合成）提示生成来扩展提示的多样性才能持续提升自适应效果。

    

    将推测解码的草稿模型自适应到新工作负载，通常假设可以获取大量域内提示或持续的用户流量。我们研究了一种冷启动场景，即仅有少量真实提示可用的情况，并探究同策略自适应能否弥补提示稀缺的问题。我们发现它无法完全弥补：从相同的提示反复采样更多目标响应会很快饱和，而增加不同提示的数量则能持续改善自适应效果。梯度分析表明，针对同一提示的响应之间的冗余度远高于跨不同提示的响应，而一个简单的层次化模型可以刻画响应重采样带来的收益递减，并预测提示—响应不同分配方式的相对有效性。这些发现表明，应当扩展提示的覆盖范围，而不仅仅是增加响应的数量。我们展示了多种合成提示生成策略能够（原文摘要在此处截断）。

    arXiv:2612.46107v1 Announce Type: new  Abstract: Adapting speculative draft models to a new workload typically assumes access to abundant in-domain prompts or continuing user traffic. We study a cold-start regime in which only a few real prompts are available and ask whether on-policy adaptation can compensate for this prompt scarcity. We find that it cannot fully compensate: repeatedly sampling more target responses from the same prompts quickly saturates, whereas increasing the number of distinct prompts consistently improves adaptation. Gradient analysis reveals substantially greater redundancy among responses to the same prompt than across different prompts, while a simple hierarchical model captures the diminishing returns of response resampling and predicts the relative effectiveness of prompt-response allocations. These findings motivate expanding prompt support rather than merely increasing response multiplicity. We show that several synthetic prompt-generation strategies subst
    
[^58]: 权重空间编程即编译

    Weight-Space Programming as Compilation

    [https://arxiv.org/abs/2612.46094](https://arxiv.org/abs/2612.46094)

    提出了开源框架wsp-compiler，将权重空间编程的主要任务简化为拼接、指纹识别、AST下沉和剪枝等确定性编译操作，无需梯度下降或LLM生成浮点数，在WeightBench上以零前向传播、零干扰取得0.962平均分，超越前沿LLM基线。

    

    近期关于权重空间编程的研究要求前沿大语言模型像读写代码一样直接读取、编辑或写入神经网络权重。由于该方法依赖于闭源模型进行反复迭代推演，整个过程不透明、成本高昂，且缺乏形式化保证。我们提出了wsp-compiler，一个用于确定性权重空间编程的开源框架，它将编写可读的Python逻辑与生成PyTorch权重分离开来，既不使用梯度下降，也不使用LLM生成的浮点数。从编译的角度来看，主要的WSP任务可以简化为简单的确定性操作：拼接、指纹识别、抽象语法树（AST）下沉和剪枝。在八个WeightBench任务上，wsp-compiler达到了0.962的平均分数，实现零干扰和零前向传播，超越了前沿LLM基线，同时在六个控制和游戏基准上达到或超越了先前的基线方法。在现有基准之外，该编译器……

    arXiv:2612.46094v1 Announce Type: cross  Abstract: Recent work on Weight-Space Programming (WSP) asks frontier LLMs to read, edit, or write neural network weights directly as if they were code. Because this relies on closed-source models iterating over repeated rollouts, the process is opaque, expensive, and carries no formal guarantees. We introduce wsp-compiler, an open-source framework for deterministic weight-space programming that separates writing readable Python logic from generating PyTorch weights, using neither gradient descent nor LLM-written floats. From a compilation perspective, the main WSP tasks reduce to simple deterministic operations: splicing, fingerprinting, AST lowering, and pruning. On eight WeightBench tasks, wsp-compiler reaches a 0.962 mean score with zero interference and zero forward passes, outperforming frontier LLM baselines, while matching or exceeding prior baselines across six control and game benchmarks. Beyond existing benchmarks, the compiler produc
    
[^59]: 一种利用中央前回活动的高性能语言神经假体

    A high-performance language neuroprosthesis using precentral gyrus activity

    [https://arxiv.org/abs/2612.46087](https://arxiv.org/abs/2612.46087)

    本研究开发了一种基于中央前回神经活动的高性能语言神经假体，其编码器能同时捕获语音运动和高级语义信息，在122,000个候选句中实现88%的句子检索准确率，为更广泛的语言障碍患者（如中风后失语症患者）带来康复希望。

    

    许多语言障碍患者，包括中风后失语症患者，不太可能从仅解码语音运动神经相关的神经假体中受益，这促使我们开发能够解码广泛语言表征的神经假体。我们在一名因肌萎缩侧索硬化症（ALS）导致构音障碍但语言能力完好的参与者身上开发了一种语言神经假体原型。该系统的编码器将左侧中央前回256个微电极的活动——这些活动同时携带语音运动信息和更高层次的语言信息——映射到编码广泛语言特征的嵌入表示中。这些嵌入表示能够按语义对留出的句子和单词进行分组，并在122,000个候选句中实现88%的准确句子检索。句子特异性信息在嵌入表示中出现的时机早于基于音素的语音解码器，并提升了语音运动解码的准确性。在闭环评估中，参与者对生成式解码输出的表现进行了评分（摘要在此处被截断）。

    arXiv:2612.46087v1 Announce Type: cross  Abstract: Many people with language disorders, including poststroke aphasia, are unlikely to benefit from neuroprostheses that decode only speech-motor neural correlates. This motivates developing neuroprostheses that can decode a wide range of linguistic representations. We developed a prototype language neuroprosthesis in a participant with dysarthria due to ALS and intact language. An encoder mapped activity from 256 microelectrodes in the left precentral gyrus carrying both speech-motor and higher-level linguistic information to embeddings that encoded a broad set of linguistic features. The embeddings grouped held-out sentences and words by meaning and supported 88% accurate sentence retrieval among 122,000 candidates. Sentence-specific information emerged in the embeddings earlier than in a phoneme-based speech decoder and boosted speech-motor decoding accuracy. In closed-loop evaluation, the participant rated the output of a generative de
    
[^60]: 基于噪声思考与反思的创意写作方法

    Thinking with Noise and Reflection for Creative Writing

    [https://arxiv.org/abs/2612.46083](https://arxiv.org/abs/2612.46083)

    该论文提出TwN+R推理时框架，通过向注意力嵌入注入保持范数的角度噪声来激发创造性探索，再利用反思模块重写输出，在保留非常规创意的同时兼顾连贯性与可读性，从而提升大语言模型创意写作的原创性。

    

    大语言模型能够生成流畅且连贯的文本，但在开放式的创意写作中，它们往往难以产生令人惊讶且具有原创性的输出。尽管温度采样等解码策略可以增加文本多样性，但由于这些方法仅在输出分布层面起作用，生成的文本通常仍然接近熟悉的模式。我们提出了“噪声思考与反思”框架，这是一种表示层面的推理时框架，通过将受控的内部扰动与基于反思的精炼相结合来鼓励创造性探索。其中，“噪声思考”模块向注意力输出的嵌入中注入角度噪声，在保持其范数不变的同时扰动其方向；随后，“反思”模块对带噪声的响应进行批评和重写，在保留有用的非常规内容的同时提升连贯性和可读性。在两个开源指令微调的大语言模型上的实验表……（摘要原文在此处截断）

    arXiv:2612.46083v1 Announce Type: cross  Abstract: Large language models can generate fluent and coherent text, yet they often struggle to produce surprising and original outputs in open-ended creative writing. Although decoding strategies such as temperature sampling can increase textual diversity, generated text often remains close to familiar patterns because these methods operate only at the output-distribution level. We propose Thinking with Noise and Reflection (TwN+R), a representation-level inference-time framework that encourages creative exploration by combining controlled internal perturbation with reflection-based refinement. The Thinking with Noise module injects angular noise into attention output embeddings, perturbing their directions while preserving their norms. The Reflection module then critiques and rewrites the noisy response to improve coherence and readability while preserving useful unconventional content. Experiments on two open-source instruction-tuned LLMs s
    
[^61]: EduGrade-All：在知识点粒度上基于真实K-12学生作业诊断多模态大语言模型

    EduGrade-All: Diagnosing Multimodal LLMs at Knowledge-Point Granularity on Authentic K-12 Student Work

    [https://arxiv.org/abs/2612.46072](https://arxiv.org/abs/2612.46072)

    该论文提出了EduGrade-All基准，基于28,911道真实K-12学生练习并锚定于覆盖全部大学前课程的四层知识图谱，首次在知识点粒度上系统诊断了多模态大语言模型在自动批改任务中的能力表现。

    

    多模态大语言模型（MLLMs）在视觉-语言各领域取得了快速进展，并日益被应用于自动化作业批改等真实应用场景。真实的作业批改要求端到端的视觉感知、答案区域定位、问题求解、错误核查，以及至关重要的——对底层知识点的掌握。然而，多模态大语言模型尚未在真实批改任务中得到充分检验，其能力在细粒度课程知识上的差异仍不明确。我们提出了EduGrade-All，一个K-12批改基准，包含28,911道真实学生练习（96,555个答案槽），覆盖八大学科组和36种题型，并锚定于由专家教师从340本教材中编纂的四层知识图谱，涵盖从小学到高考前高中的全部大学前课程，真实练习在1,224个概念上进行了系统性标注。

    arXiv:2612.46072v1 Announce Type: new  Abstract: Multimodal Large Language Models (MLLMs) have achieved rapid progress across vision-language domains and are increasingly adopted for real-world applications such as automated schoolwork grading. Authentic homework grading demands end-to-end visual perception, answer-region grounding, problem solving, error verification, and -- above all -- mastery of underlying knowledge points. However, MLLMs have not been thoroughly examined on real grading tasks, leaving unclear how their competence varies across fine-grained curriculum knowledge. We introduce EduGrade-All, a K-12 grading benchmark of 28,911 authentic student exercises (96,555 answer slots) across eight subject groups and 36 question types, anchored in a four-level knowledge graph compiled by expert teachers from 340 textbooks covering the full pre-university curriculum from primary school through pre-Gaokao senior high, with real exercises systematically annotated across 1,224 conce
    
[^62]: 反思条件化的师生测试时强化学习

    Reflection-Conditioned Teacher-Student Test-Time Reinforcement Learning

    [https://arxiv.org/abs/2612.46050](https://arxiv.org/abs/2612.46050)

    提出反思条件化的师生测试时强化学习框架RCTS，通过在同一策略快照上区分学生（仅查询）与教师（反思条件）两种角色，将伪奖励的定义与更新接收过程分离，从而缓解无标签场景下自一致性监督不可靠导致的过度自信问题。

    

    测试时强化学习旨在仅利用模型自生成的推理轨迹，使大语言模型适应无标签的查询。当真值标签、可执行验证器或可信奖励模型不可用时，这一设定极具吸引力，但它也使学习信号变得脆弱。现有的基于自一致性的目标通常使用同一批仅查询rollout来定义伪奖励并接收更新，这可能将不可靠的一致性转化为过度自信的监督信号。此外，标准的策略梯度目标将轨迹级优势应用于所有token，而实际上只有一小部分token可能决定最终答案。我们提出了RCTS，一个用于无标签测试时推理适应的反思条件化师生框架。RCTS在两种上下文角色中使用单一策略快照：仅查询的学生rollout揭示模型的初始行为，而反思条件的教师……（原文摘要在此处截断）

    arXiv:2612.46050v1 Announce Type: cross  Abstract: Test-time reinforcement learning aims to adapt large language models on unlabeled queries using only self-generated reasoning trajectories. This setting is attractive when ground-truth labels, executable verifiers, or trusted reward models are unavailable, but it also makes the learning signal fragile. Existing self-consistency-based objectives often use the same query-only rollouts both to define pseudo-rewards and to receive updates, which can turn unreliable agreement into overconfident supervision. Moreover, standard policy-gradient objectives apply a trajectory-level advantage to all tokens, despite the fact that only a subset of tokens is likely to determine the final answer. We propose RCTS, a reflection-conditioned teacher-student framework for label-free test-time reasoning adaptation. RCTS uses a single policy snapshot in two contextual roles: query-only student rollouts reveal the model's initial behavior, while reflection-c
    
[^63]: FLASHLight：在低比特投机解码中保留已接受前缀

    FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding

    [https://arxiv.org/abs/2612.46042](https://arxiv.org/abs/2612.46042)

    FLASHLight将W4A4草稿量化重新定义为为已部署验证器选择低比特表示，并通过验证器引导和前缀耦合的重叠目标保留已接受前缀，解决了量化诱导的后缀衰减问题。

    

    目标模型量化加速了投机验证，使得草稿执行成本变得日益重要。W4A4草稿量化降低了这一成本，但较低的验证器一致率可能会抵消这一收益。在DFlash和DSpark上，即使采用基一致的基于旋转的后训练量化，与16位草稿相比的条件接受差距在越靠后的位置上越大。我们将这一现象称为量化诱导的后缀衰减。我们提出FLASHLight，它将W4A4草稿量化重新定义为为已部署的验证器选择低比特表示，而不是仅仅依赖于对高精度草稿的重构。在目标模型和草稿模型权重冻结的情况下，FLASHLight先校准量化敏感的接口，然后利用验证器引导和前缀耦合的重叠目标来选择独立的草稿基，以保留已接受的前缀。在DFlash和DSpark的六个数据集上，FLASHLight达到了贪心解码接受率的99.0-100.2%。

    arXiv:2612.46042v1 Announce Type: new  Abstract: Target quantization accelerates speculative verification, making draft execution cost increasingly important. W4A4 drafting reduces this cost, but lower verifier agreement can offset the gain. On DFlash and DSpark, the conditional-acceptance gap to a 16-bit draft widens toward later positions even under basis-consistent rotation-based PTQ (Aligned PTQ). We call this phenomenon quantization-induced suffix decay. We propose FLASHLight, which reframes W4A4 draft quantization as selecting a low-bit representation for the deployed verifier rather than relying solely on reconstruction of the high-precision draft. With target and draft weights frozen, FLASHLight calibrates the quantization-sensitive interface, then selects an independent draft basis using verifier guidance and a prefix-coupled overlap objective for accepted-prefix preservation. Across six datasets on DFlash and DSpark, FLASHLight reaches 99.0-100.2% of the greedy-decoding accep
    
[^64]: 甲基化知识的存储格式如何影响AI智能体的准确性与效率

    How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents

    [https://arxiv.org/abs/2612.46034](https://arxiv.org/abs/2612.46034)

    本研究构建了DNA甲基化领域多层异构知识图谱MethylGraph，并通过受控实验证明知识图谱存储格式在达到与SQL相当准确性的同时可减少32%的token消耗，首次量化了知识存储格式对AI智能体性能的影响。

    

    arXiv:2612.46034v1 公告类型：交叉 摘要：AI智能体通过查询数据库和知识图谱来回答生物学问题，然而这些知识的存储格式如何影响其准确性和效率尚未得到测量。在本工作中，我们对DNA甲基化数据的不同数据存储格式进行了受控研究，这是一个需要结构化检索的领域。我们介绍了MethylGraph，一个包含超过131,000个实体和766,000条边的多层异构知识图谱，涵盖DNA甲基化概念和相关文献。在保持事实内容不变的前提下，我们为同一个智能体提供MethylGraph或其他四种存储格式之一，并在MethylForms（一个由现有DNA甲基化数据库衍生出的701个问题组成的基准测试集）上比较准确性和token使用量。在普通问题上，以gpt-5.6-luna为模型的MethylGraph与SQL同样准确（97.7%对98.3%，差异的95%置信区间为-1.7至0.5），且token消耗减少了32%。在跨越多个关系的长路径问题上……

    arXiv:2612.46034v1 Announce Type: cross  Abstract: AI agents answer biological questions by querying databases and knowledge graphs, yet how the storage format of that knowledge affects their accuracy and efficiency has not been measured. In this work, we conduct a controlled study of different data storage formats for DNA methylation data, a domain which requires structured retrieval. We introduce MethylGraph, a multilayer heterogeneous knowledge graph with over 131,000 entities and 766,000 edges covering DNA methylation concepts and literature. Holding the facts fixed, we give the same agent MethylGraph or one of four other storage formats and compare accuracy and token use on MethylForms, a benchmark of 701 questions derived from existing DNA methylation databases. On ordinary questions, MethylGraph with gpt-5.6-luna as the model was as accurate as SQL (97.7% against 98.3%, 95% CI for the difference -1.7 to 0.5) and used 32% fewer tokens. On long-path questions spanning many relatio
    
[^65]: ToNiC：基于重复转录估计的标注通道进行声调-噪声校正以用于丰语语音识别

    ToNiC: Tone-Noise Correction With Annotation Channels Estimated From Repeated Transcriptions for Fongbe Speech Recognition

    [https://arxiv.org/abs/2612.46020](https://arxiv.org/abs/2612.46020)

    提出ToNiC方法，通过从重复转录文本中估计噪声通道对CTC语音识别器的声调层进行前向损失校正，无需干净标签即可有效缓解丰语语音识别中因转录遗漏声调标记而导致的声调错误。

    

    丰语使用变音符号标记词汇声调和语法声调，然而用于训练语音识别器的转录文本遗漏了许多声调标记：同一录音的两份转录文本在约4%的声调上不一致，主要原因是高声调未被写出。我们提出了ToNiC（Tone-Noise Correction，声调-噪声校正），这是一种应用于CTC识别器声调层的前向损失校正方法，其噪声通道在训练前通过重复转录文本用方向性估计器进行估计并保持固定，无需干净标签或真实噪声率。在JML-fon-speech-v1数据集上（说话人不重叠的划分、三个自监督编码器的40次微调运行、配对的说话人级自助法），我们将已发布的标签与受控的10-30%高声调遗漏相结合。在任何训练之前，估计器就能将遗漏率的估计误差控制在10%以内。在30%遗漏率下，ToNiC在两次噪声实现中将声调错误率分别降低了1.68和0.66个百分点，并恢复了h开头的（摘要在此处截断，原文未完整）

    arXiv:2612.46020v1 Announce Type: new  Abstract: Fongbe marks lexical and grammatical tone with diacritics, yet the transcriptions used to train speech recognisers omit many of them: two transcriptions of the same recording disagree on about 4% of tones, mostly because a high tone was left unwritten. We propose ToNiC (Tone-Noise Correction), a forward loss correction applied to the tonal tier of a CTC recogniser, whose noise channel is estimated before training from repeated transcriptions with a directional estimator and kept fixed, without clean labels or the true noise rate. On JML-fon-speech-v1 (speaker-disjoint splits, 40 fine-tuning runs of three self-supervised encoders, paired speaker-level bootstrap), we combine the released labels with controlled omissions of 10-30% of high tones. Before any training, the estimator recovers the omission rate within 10%. At 30% omission, ToNiC lowers the tone error rate by 1.68 and 0.66 points in two noise realisations, restores the share of h
    
[^66]: 面向2比特KV缓存量化的模型专属键值码本选择

    Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization

    [https://arxiv.org/abs/2612.45999](https://arxiv.org/abs/2612.45999)

    该论文提出一种离线校准方法，为每个模型从少量候选中选取专属的键值码本对用于2比特KV缓存量化，相比对所有模型统一使用单一码本的做法显著降低了测试困惑度。

    

    2比特键值缓存量化通常对所有模型统一采用同一个重构码本，然而能使语言模型损失最小化的码本在键与值之间以及不同模型家族之间可能存在差异。本文研究了一种离线流程，为每个模型分配一对固定的键值码本。该码本对从一个较小的候选集合中选取，选取方式是在留出的校准序列上最小化联合负对数似然，并在两种残差窗口设置上取平均，随后该码本对在每一层、每个数据集以及两种残差窗口中均保持不变地使用。候选集合由一个硬端点码本和两个软端点码本组成，这两个软端点码本在内部层级拟合的权重上有所不同。在三个约3B参数的指令微调模型上，于WikiText-2和C4数据集进行评估，所选码本对相比KIVI将几何平均测试困惑度降低了28.53%，相比硬端点（码本方法）降低了21.30%。

    arXiv:2612.45999v1 Announce Type: new  Abstract: Two-bit key-value (KV) cache quantization commonly applies one reconstruction codebook to all models, although the codebook that minimizes language-model loss can differ between keys and values and across model families. This paper studies an offline procedure that assigns each model a single fixed pair of key and value codebooks. The pair is chosen from a small candidate set by minimizing the joint negative log-likelihood on held-out calibration sequences, averaged over two residual-window settings, and is then used unchanged in every layer, on every dataset, and for both residual windows. The candidate set combines a hard-endpoint codebook with two soft-endpoint codebooks that differ in the weighting of the inner-level fit. On three instruction-tuned models of approximately 3B parameters, evaluated on WikiText-2 and C4, the selected pairings reduce geometric-mean test perplexity by 28.53% relative to KIVI, 21.30% relative to hard-endpo
    
[^67]: 查找之后：面向长时程记忆的时间查询重定基方法

    After the Lookup: Temporal Query Rebasing for Long-Horizon Memory

    [https://arxiv.org/abs/2612.45998](https://arxiv.org/abs/2612.45998)

    提出了一种无需训练的时间查询重定基（TQR）方法，将检索视为部分查询执行，根据记忆系统已完成的状态重新表述历史问题，从而简化长时程记忆任务中语言模型所需完成的剩余推理。

    

    在长时程记忆任务中，检索相关证据本身就可以完成回答用户问题所需的一部分推理。然而，将原始问题与检索到的证据一并呈现，会让语言模型自行判断哪些操作已经执行、哪些仍有待完成。我们将检索视为一种部分查询执行的形式加以研究，并探讨随着记忆系统逐步完成原始请求的各个部分，呈现给语言模型的问题应如何演化。我们的起始观察是：延长历史记录会改变定位过去状态所需的相对时间偏移，而底层的阅读任务本身保持不变。基于这一观察，我们提出了时间查询重定基，这是一种无需训练的方法，它相对于记忆系统已到达的状态重新表述历史问题。TQR 识别出定义时间……的事件序列（原文摘要在此处截断）。

    arXiv:2612.45998v1 Announce Type: new  Abstract: In long-horizon memory tasks, retrieving relevant evidence can itself accomplish part of the reasoning required to answer a user's question. However, presenting the original question alongside the retrieved evidence leaves the language model to determine which operations have already been performed and which remain to be completed. We investigate retrieval as a form of partial query execution and study how the question presented to the language model should evolve as the memory system fulfills parts of the original request. Our starting observation is that extending a history can change the relative temporal offset required to locate a past state while leaving the underlying reading task unchanged. Building on this observation, we introduce Temporal Query Rebasing (TQR), a training-free method that reformulates historical questions relative to the state reached by the memory system. TQR identifies the sequence of events defining the temp
    
[^68]: 自回归模型将多Token数字表示为按位缩放的螺旋

    Autoregressive Models Represent Multi-Token Numbers as Place-Scaled Helices

    [https://arxiv.org/abs/2612.45987](https://arxiv.org/abs/2612.45987)

    该论文揭示了自回归语言模型将多token数字的每个token表示为一种螺旋周期随数位位置缩放的“按位缩放螺旋”结构，该结构比先前结构更好地刻画数字表示并具有因果相关性。

    

    在现代语言模型（LM）中，较大的数字通常被传统分词器拆分为多个token，这引发了一个根本性问题：当没有单个token对应整个数字时，数值是如何被表示的？先前的工作通常从单个隐藏状态（通常是最后一个token）读取整个数字。我们表明，最后一个token虽然与数字相关，但并不能因果地控制其他数字位，因此在本工作中我们分别分析每个token的隐藏状态。我们发现每个token都遵循相同的螺旋结构，且螺旋的周期随着token所处的数位而增长。我们将其称为“按位缩放螺旋”。该结构对数字表示的刻画优于先前的结构，并且利用它对模型激活进行干预会改变输出的数字位，证明了其因果相关性。我们在单位数与多位数分词器、LLM和VLM上，对算术任务中的数字表示进行了分析。

    arXiv:2612.45987v1 Announce Type: cross  Abstract: Large numbers are often split across multiple tokens by traditional tokenizers in modern Language Models (LM), raising a fundamental question: how are the numerical values represented when no single token corresponds to the entire number? Prior work reads the whole number from one hidden state, usually the last token. We show that this last token correlates with the number but does not causally control the other digits, and therefore in this work we analyse each token's hidden state separately. We find that every token follows the same helical structure, with the period of the helix growing with the token's place. We call this the Place-Scaled Helix. It correlates with the number representations better than prior structures, and intervening model activations using it changes the output digit, showing causal relevance. We have analysed the number representation across single-digit and multi-digit tokenizers, LLMs and VLMs, on arithmetic
    
[^69]: QuadScan：用于混合语言模型的四路前缀树

    QuadScan: Four-way prefix trees for hybrid language models

    [https://arxiv.org/abs/2612.45954](https://arxiv.org/abs/2612.45954)

    QuadScan提出用四路前缀树学习摘要结构替代大部分全局注意力层，其混合架构（10个树层+2个全局层）在相同规模下比纯树结构和稠密Transformer都取得了更低的测试困惑度。

    

    在自回归生成过程中，稠密Transformer通常在每一注意力层中为每个前序token维护一个键值对。我们研究语言模型能否用一棵由学习得到的摘要构成的树来替代大部分全局注意力层。QuadScan使用局部因果注意力递归地将四个相邻片段组合成一个学习到的摘要，随后通过第二次处理为每个位置提供其前序token的表示。在三个64M参数、12层模型共享的单一随机种子上，经过1亿个FineWeb-Edu token训练后，QuadScan-Hybrid（10个树层、2个全局层）取得了比全树版QuadScan（12个树层）和稠密模型（12个全局层）更低的测试困惑度：分别为55.89、84.71和70.78。在保持两个全局层的数量与位置不变并从零开始训练所有层的情况下，我们使用对称融合的Triton内核，在五个配对种子上比较了二叉树与四叉树。在4,096 token的训练（原文此处被截断）

    arXiv:2612.45954v1 Announce Type: cross  Abstract: During autoregressive generation, a dense Transformer typically maintains a key-value pair for each preceding token in every attention layer. We study whether a language model can replace most global attention layers with a tree of learned summaries. QuadScan recursively combines four adjacent spans into a learned summary using local causal attention, followed by a second pass providing each position with a representation of preceding tokens. On the single seed shared by all three 64M-parameter, 12-layer models after 100M FineWeb-Edu tokens, QuadScan-Hybrid (10 tree, 2 global layers) achieved lower test perplexity than all-tree QuadScan (12 tree layers) or Dense (12 global layers): 55.89, 84.71, and 70.78. Keeping the count and positions of the two global layers unchanged while training all layers from scratch, we compared binary and four-way trees across five paired seeds using symmetric fused Triton kernels. At the 4,096-token traini
    
[^70]: 重新注入归一化词元嵌入以在高学习率下稳定Transformer训练

    Re-injecting the Normalized Token Embedding Stabilizes Transformer Training at High Learning Rates

    [https://arxiv.org/abs/2612.45945](https://arxiv.org/abs/2612.45945)

    本文提出X0R方法，通过在Transformer每个块的输入处经可学习门控重新注入缩放至残差流范数的词元嵌入，将最优学习率提高1.7-4倍，有效抑制残差流范数膨胀和梯度尖峰，从而在高学习率下实现稳定训练。

    

    使用更高的学习率训练Transformer可以缩短训练时间并改善最终损失，但通常会引发损失尖峰和发散。我们提出了X0R，这是一种简单的修改方法：在每个块的输入处，通过一个可学习的逐层门控，添加经过重新缩放以匹配残差流范数的词元嵌入，而不改变残差流本身。我们在价值残差学习的基础上应用X0R，并在使用FineWeb-Edu数据集训练的1.02亿至7.6亿参数的仅解码器语言模型中对其进行评估。在四种宽度/深度配置的学习率扫描实验中，X0R将最优学习率提高了1.7-4倍，并在基线性能下降的情况下保持训练稳定：33个基线运行中有10个出现梯度范数尖峰，而38个使用X0R的运行中仅有2个出现此问题。在不稳定的基线运行中，残差流的范数在中间层增长超过一个数量级，而使用X0R时不会发生这种情况。

    arXiv:2612.45945v1 Announce Type: new  Abstract: Training Transformers with higher learning rates can shorten training and improve the final loss, but it often triggers loss spikes and divergence. We propose X0R, a simple modification that, at the input of every block, adds the token embedding rescaled to the norm of the residual stream through a learned per-layer gate, without changing the residual stream itself. We apply X0R on top of value residual learning (ResFormer) and evaluate it in decoder-only language models with 102M to 760M parameters trained on FineWeb-Edu. Across learning-rate sweeps in four width/depth configurations, X0R moves the optimal learning rate 1.7-4$\times$ higher and keeps training stable where the baseline degrades: 10 of 33 baseline runs show gradient-norm spikes, against 2 of 38 runs with X0R. In the unstable baseline runs, the norm of the residual stream grows by more than an order of magnitude in the middle layers, which does not happen with X0R. When th
    
[^71]: MemGist：迈向大语言模型的自主混合记忆

    MemGist: Towards Autonomous Hybrid Memory for Large Language Models

    [https://arxiv.org/abs/2612.45943](https://arxiv.org/abs/2612.45943)

    MemGist提出了一种具备混合记忆表示与自主记忆管理的原生记忆架构，将记忆标记的隐藏状态同时用作紧凑的工作表示和检索逐字文本的原生索引，从而兼顾效率与信息保真度。

    

    随着大语言模型（LLM）在长期交互和长时程智能体任务中的应用日益增多，对高效且可靠的记忆机制的需求不断增长。近期的工作探索了原生记忆架构，将记忆操作集成到LLM自身的计算中，从而实现高效且可端到端训练的记忆管理。然而，现有的原生记忆架构往往因潜在压缩而导致信息丢失，并且由于预定义的记忆管理策略而适应性有限。为应对这些挑战，我们提出了MemGist，一种具有混合记忆表示和自主记忆管理的原生记忆架构。MemGist将历史信息编码到所选记忆标记的上下文相关隐藏状态中，这些隐藏状态既作为紧凑的工作表示，又作为检索配对逐字文本的原生索引，从而在效率与信息保真度之间取得平衡。通过专门的记忆……

    arXiv:2612.45943v1 Announce Type: new  Abstract: The growing use of large language models (LLMs) in long-term interactions and long-horizon agentic tasks calls for efficient and reliable memory mechanisms. Recent work has explored native memory architectures that integrate memory operations into the LLM's own computation, enabling efficient and end-to-end trainable memory management. However, existing native memory architectures often suffer from information loss due to latent compression and limited adaptability due to predefined memory management strategies. To address these challenges, we propose MemGist, a native memory architecture featuring hybrid memory representations and autonomous memory management. MemGist encodes historical information into contextualized hidden states of selected memory tokens that serve both as compact working representations and as native indices for retrieving paired verbatim text, balancing efficiency and information fidelity. Through dedicated memory 
    
[^72]: 循环真的能减少推理大语言模型中思维链的长度吗？

    Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?

    [https://arxiv.org/abs/2612.45939](https://arxiv.org/abs/2612.45939)

    研究发现参数复用本身并不能降低循环大语言模型的思维链长度或提升准确率，当每token计算量严格匹配时，未绑定参数的模型准确率更高且响应更短。

    

    循环Transformer通过对每个token重复应用共享的层块，这本质上涉及参数复用。尽管近期的循环大语言模型报告了更高的准确率和更短的思维链（CoT）响应，但此前的研究并未分离出参数复用的影响，因此参数复用本身是否能带来这些收益仍悬而未决。在相同的长思维链SFT设置下，我们在六个开放权重模型上直接测试了这一问题：将权重绑定（Shared）的预训练循环模型与其未绑定（Expanded）的对应模型进行比较，并在标准主干上比较了Vanilla、Shared-loop和未绑定（Growth）等变体。我们的分析观察到，仅参数复用本身并不能带来准确率提升或CoT缩短：当每token计算被严格匹配时，未绑定模型在所有比较组中的准确率均优于Shared模型，产生更短的整体响应，并在匹配的以EOS终止的共同正确轨迹上达到甚至超过其缩短效果。

    arXiv:2612.45939v1 Announce Type: new  Abstract: Looped Transformers repeatedly apply a shared block of layers per token, which inherently entails parameter reuse. Although recent looped LLMs report higher accuracy alongside shorter Chain-of-Thought (CoT) responses, prior studies do not isolate the effect of parameter reuse, leaving open whether parameter reuse itself yields these gains. Across six open-weight models under an identical long-CoT SFT setup, we test this directly by comparing weight-tied (Shared) pretrained looped models against their untied (Expanded) counterparts, alongside Vanilla, Shared-loop, and untied (Growth) variants on standard backbones. Our analysis observes no accuracy gain or CoT reduction from parameter reuse alone: when per-token computation is strictly matched, untied models outperform Shared in accuracy across all comparison pairs, produce shorter overall responses, and match or exceed its shortening on matched EOS-terminated common-correct traces. Contr
    
[^73]: 用户模拟中的封闭世界谬误：仅聊天评估遗漏了什么

    The Closed-World Fallacy in User Simulation: What Chat-Only Evaluation Misses

    [https://arxiv.org/abs/2612.45938](https://arxiv.org/abs/2612.45938)

    该论文提出“封闭世界谬误”这一概念——即假设用户任务随聊天结束的错误认知，并通过将聊天与真实网络活动关联的数据证明，真实用户在聊天结束后仍会继续搜索，而大语言模型模拟的用户要么过度搜索、要么预测能力低于简单基准率，因此仅聊天评估会掩盖这些模拟误差。

    

    模拟用户通常仅根据其在聊天中的行为来评判。但聊天往往只是更大任务的一部分。人们会继续搜索或访问其他网站，而聊天记录并不会记录这些行为。我们将“任务随聊天结束”这一假设称为封闭世界谬误，并在一个知情同意的参与者小组中对其进行检验，该小组成员的助手对话与其网络活动相关联。研究发现，人们在聊天结束后仍在继续行动：在41%的保留聊天退出后一天内，他们会搜索同一任务；在他们未发送消息的时段，其关联的搜索和零售商访问量比安慰剂基准高出12.0个百分点。两个被提示模拟这些用户的大语言模型表现过度，在原始提示下，超过90%的退出后仍在搜索，且两者预测人们下一步行动的能力都低于简单的基准率。仅聊天评估可能会掩盖此类错误。使用修改后的提示，其中一个模型在仅对聊天行为评分时与基准率持平，随后却……（摘要在此处截断）

    arXiv:2612.45938v1 Announce Type: cross  Abstract: Simulated users are usually judged only on what they do inside the chat. But a chat is often only one part of a larger task. People go on to search or visit other sites, and the chat log doesn't record that. We call the assumption that the task ends with the chat the closed-world fallacy, and we test it in a consenting panel whose assistant conversations are linked to their web activity. People kept going after the chat stopped. They searched for the same task within a day of 41% of held-out chat exits, and in hours when they sent no messages, their linked searches and retailer visits ran 12.0 points above a placebo. Two LLMs prompted to simulate these users overshot, searching after more than 90% of exits under our original prompts, and both forecast people's next actions worse than simple base rates. Chat-only evaluation can hide such errors. With a revised prompt, one of them tied the base rate when we scored only the chat, then los
    
[^74]: PREVENT：防止服务智能体过早转接人工

    PREVENT: Preventing Premature Handoff in Service Agents

    [https://arxiv.org/abs/2612.45922](https://arxiv.org/abs/2612.45922)

    该论文提出PREVENT-Bench，通过要求服务智能体主动询问用户或查询记录以发现替代方案B，来评估其避免过早转接人工的能力，结果显示Qwen3.5-9B的解决率从84%骤降至22%。

    

    大型语言模型（LLM）智能体日益承担客户服务请求的处理工作，但它们常常在没有检查用户的请求（方案A）是否可以修改为方案B的情况下就直接转接给人工客服——方案B是智能体可以通过询问用户或查询记录而发现的可能替代方案，从而无需人工干预即可解决问题。现有基准要求用户主动提供能够揭示方案B的信息，因此未能评估智能体是否能通过发现方案B来避免转接。在τ²-bench的航空和零售任务中，约三分之一的任务无法对过早转接进行评估。PREVENT-Bench对τ²-bench加以改造，要求智能体主动获取方案B所需的信息。在该评估下，Qwen3.5-9B的请求解决率从τ²-bench上的84%下降至22%。此外，我们提出的评估方法还可以作为训练目标；由于成功轨迹稀少，且对话级别的奖励无法识别……（原文摘要在此处截断）

    arXiv:2612.45922v1 Announce Type: new  Abstract: Large language model (LLM) agents increasingly handle customer service requests, but they often hand off to a human without checking whether the user's request (plan A) can be revised to plan B, a possible alternative that the agent may discover by asking the user or checking records, to be resolved without human intervention. Existing benchmarks by requiring users to volunteer information that reveals Plan B, whether agents can avoid handoffs by discovering plan B is not evaluated. In about one third of the airline and retail tasks in $\tau^2$-bench, premature handoffs cannot be evaluated. PREVENT-Bench repurposes $\tau^2$-bench to require agents to obtain necessary information for plan B. Under this evaluation, the resolved requests of Qwen3.5-9B fall from 84% on $\tau^2$-bench to 22%. In addition, our proposed evaluation can also be a training objective, successful trajectories are scarce, and dialogue-level rewards do not identify th
    
[^75]: PanGlyph：将视觉语言模型扩展至书写系统的长尾领域

    PanGlyph: Expanding VLMs to the long tail of writing systems

    [https://arxiv.org/abs/2612.45915](https://arxiv.org/abs/2612.45915)

    该论文提出WOCR基准（涵盖63种语言、25种文字系统）及一套结合合成数据微调、工具使用强化学习和权重平均的训练方案，将视觉语言模型的OCR能力扩展至25种文字系统，非拉丁文字符准确率达95.9%，媲美Gemini-3.8-Flash。

    

    世界上许多文字内容存在于印刷文档中，印刷文档提供了网页有时所缺乏的广度和数据质量。然而，大多数视觉语言模型（VLM）能够良好识别的文字系统不到十种，且OCR评估很少超出拉丁文和中文的范围。我们推出了WOCR，一个涵盖63种语言和25种文字系统的语言平行OCR基准，以及一套将VLM扩展至25种文字系统的方案，同时改进了模型阅读含有密集文本、变形或其他伪影的困难页面的能力。我们在新文字系统的合成页面上对视觉编码器和语言模型进行微调，另通过强化学习单独训练模型使用可旋转、裁剪和增强图像的工具，然后对两个模型的权重进行平均以同时保留两种能力。将该方案应用于Gemma 4后，模型在WOCR非拉丁文子集上的字符准确率从86.8%提升至95.9%，与Gemini-3.8-Flash持平，并在真实文档页面的工具辅助阅读上提升了8个百分点。

    arXiv:2612.45915v1 Announce Type: new  Abstract: Much of the world's writing lives in printed documents, which offer a breadth and quality of data that web pages sometimes lack. Yet most vision-language models (VLMs) read fewer than ten scripts well, and OCR evaluation rarely goes beyond Latin and Chinese. We introduce WOCR, a language-parallel OCR benchmark in 63 languages and 25 scripts, and a recipe that extends a VLM to 25 scripts while improving how it reads hard pages with dense text, deformations or other artefacts. We fine-tune the vision encoder and language model on synthetic pages of the new scripts, separately train the model with reinforcement learning to use a tool that rotates, crops and enhances the image, and average the two models' weights to keep both skills. Applied to Gemma 4, the recipe raises character accuracy on the non-Latin subset of WOCR from 86.8% to 95.9%, on par with Gemini-3.8-Flash, and improves tool-assisted reading of real document pages by 8 points. 
    
[^76]: 领域特定攻击对于衡量智能体鲁棒性是必要的

    Domain-Specific Attacks are Necessary for Measuring Agent Robustness

    [https://arxiv.org/abs/2612.45896](https://arxiv.org/abs/2612.45896)

    提出CaveatBench——一个LLM购物智能体商务基准，并证明只有采用领域特定的攻击策略（如识别并跨协同身份复制合法性信号），才能真正衡量智能体的鲁棒性。

    

    智能体的能力通常在多样化的任务和框架上进行基准测试以实现全面评估，然而智能体的鲁棒性仍然主要使用通用的有害查询基准来评估。此外，对抗攻击往往是针对这些通用基准开发和优化的，这导致攻击和评估都可能遗漏领域特定部署所暴露出的威胁面。我们提出了CaveatBench，这是一个新颖的智能体商务基准，其中大语言模型（LLM）购物智能体对相互竞争的商品列表进行排名并进行购买，既贴近真实世界的部署场景，又能对对抗威胁模型进行细粒度控制。此外，我们提出了一种领域知情的评估方法，该方法不再优化新的攻击，而是应用攻击者在领域中已经使用的策略：识别智能体视为合法性证据的信号，并在相互协同的身份之间复制这些信号。我们的系统性实验...

    arXiv:2612.45896v1 Announce Type: cross  Abstract: Agent capabilities are benchmarked across diverse tasks and harnesses for a holistic evaluation, yet agent robustness is still largely evaluated using general-purpose harmful-query benchmarks. Further, adversarial attacks are developed and optimized against these general-purpose benchmarks, leading to a scenario in which both attacks and evaluations can miss the threat surfaces exposed by domain-specific deployments. We introduce CaveatBench, a novel agentic-commerce benchmark in which LLM shopping agents rank competing product listings and make purchases, mirroring real-world deployments while enabling fine-grained control over the adversarial threat model. Further, we propose a domain-informed evaluation that, instead of optimizing new attacks, applies strategies attackers already use in the domain: identifying the signals an agent treats as evidence of legitimacy and copying them across coordinated identities. Our systematic experim
    
[^77]: MISROUTE：用户条件化工具使用轨迹的校准评估

    MISROUTE: Calibrated Evaluation of User-Conditioned Tool-Use Trajectories

    [https://arxiv.org/abs/2612.45866](https://arxiv.org/abs/2612.45866)

    提出了MISROUTE评估协议，通过将奖励等价性检验与“路径超额”指标相结合，来校准评估用户语言条件对工具使用智能体轨迹的影响，克服了直接比较工具调用路径的误导性问题。

    

    工具使用型智能体可以通过不同的工具调用路径实现等价的结果，这使得过程级评估成为结果评分的有益补充。然而，直接比较工具调用路径会产生误导，因为在相同上下文重复时，智能体本身就会改变其路径。我们提出了MISROUTE，这是一种评估协议，它将对官方奖励的双单侧等价性检验与“路径超额”指标相结合，后者定义为两个用户语言条件之间的路径距离减去同一匹配上下文中性重复之间的距离。路径超额基于工具名称、规范化参数和功能阶段进行计算，并通过置换零检验、替代基线以及705个分析规范进行验证。在一项针对τ²-Bench的预先指定的五条件研究中，涵盖36个任务、3个开源权重模型和2,680个有效回合，紧急标记措辞与匹配中性措辞之间的主要对比确立了汇总奖励等价性。

    arXiv:2612.45866v1 Announce Type: cross  Abstract: Tool-using agents can achieve equivalent outcomes through different tool-call routes, making process-level evaluation complementary to outcome scoring. Comparing their tool-call routes directly also misleads, because an agent already varies its route when the same context is repeated. We introduce MISROUTE, an evaluation protocol that pairs a two one-sided equivalence test on official reward with route excess, the route distance between two user-language conditions minus the distance between neutral repeats of the same matched context. Route excess is computed over tool names, canonical arguments, and functional stages and checked against permutation nulls, alternative baselines, and 705 analytic specifications. In a prespecified five-condition study on $\tau^2$-Bench with 36 tasks, 3 open-weight models, and 2,680 valid episodes, the primary contrast between urgency-marked and matched-neutral wording establishes pooled reward equivalen
    
[^78]: 利用语义“针”校准长程注意力以实现长上下文预训练数据选择

    Calibrating Long-Range Attention with Semantic Needles for Long-Context Pretraining Data Selection

    [https://arxiv.org/abs/2612.45860](https://arxiv.org/abs/2612.45860)

    提出SNAS方法，借助小型校准语料库中的语义“针”定位远距离证据区间并据此校准对长程依赖敏感的注意力头，从而高效筛选具有真实长程依赖的长上下文预训练数据，且无需合成探针或下游任务标签。

    

    有效的长上下文训练需要的是具有有意义长程依赖关系的文档，而不仅仅是长文档。现有的基于模型的筛选器大致遵循两种方法：基于预测的对比和基于注意力的测量。基于预测的筛选器能够衡量远距离上下文的贡献，但在整个语料库上应用时成本高昂；而基于注意力的筛选器效率更高，但通常只是对各注意力头进行聚合，未能识别出那些对有用的远距离证据敏感的注意力头。我们提出SNAS（语义针引导的基于注意力的数据选择），该方法在一个小型校准语料库上使用预测对比来识别自然出现的、依赖上下文的目标词元，并定位其远距离证据区间。随后，SNAS根据模型特定注意力头在这些区间上的富集程度对其进行校准，无需合成探针或下游任务标签。对于语料库级别的筛选，该方法对每个文档进行评分……（摘要至此被截断）

    arXiv:2612.45860v1 Announce Type: new  Abstract: Effective long-context training requires documents with meaningful long-range dependencies, not merely long documents. Existing model-based selectors broadly follow two approaches: prediction-based contrast and attention-based measurement. Prediction-based selectors can measure the contribution of distant context but are costly to apply across a corpus, while attention-based selectors are more efficient yet often aggregate over heads without identifying those responsive to useful distant evidence. We propose SNAS (Semantic-Needle-guided Attention-based data Selection), which uses prediction contrast on a small calibration corpus to identify naturally occurring context-dependent target tokens and localize their distant evidence intervals. SNAS then calibrates model-specific attention heads by their enrichment over these intervals, without synthetic probes or downstream-task labels. For corpus-wide selection, it scores each document in a s
    
[^79]: Privasis Enterprise：从分享情境中学习“需知”式文本脱敏

    Privasis Enterprise: Learning Need-to-Know Text Sanitization from the Sharing Context

    [https://arxiv.org/abs/2612.45799](https://arxiv.org/abs/2612.45799)

    该论文提出Privasis Enterprise基准与训练语料库，用于评估和训练模型根据分享情境按“需知”原则进行文本脱敏，其4B跨度编辑器在明确指导下的合规率超过GPT-5.6 Sol和Kimi-K3，并将仅凭情境的Swap指标从1.0%提升至39.8%，但仍有84.1%的情境请求发生泄露，揭示了单个披露决策与整篇文档可靠脱敏之间的差距。

    

    同一条信息可能对某个接收者至关重要，而对另一个接收者却是机密的。语言模型能否据此相应地调整其披露决策？我们提出了Privasis Enterprise，一个面向“需知”脱敏的基准与训练语料库。通过对同一文档配对不同的分享请求，我们评估模型能否在一个情境中正确保留某个事实，而在另一个情境中将其隐去。即使有明确的指导，模型也经常删除必要的信息；在没有此类指导的情况下，所有被评估的通用模型的Swap指标均会下降。我们训练的4B跨度编辑器在明确指导下实现了比GPT-5.6 Sol和Kimi-K3更高的完全合规率，并将仅凭情境的Swap从1.0%提升至39.8%。然而，它仍在84.1%的仅凭情境请求中泄露受保护信息，这凸显了调整单个披露决策与可靠地对整个文档集合进行脱敏之间的差距。

    arXiv:2612.45799v1 Announce Type: new  Abstract: The same information may be essential to one recipient yet confidential to another. Can language models adapt their disclosure decisions accordingly? We introduce Privasis Enterprise, a benchmark and training corpus for need-to-know sanitization. By pairing different sharing requests for identical documents, we evaluate whether models correctly preserve a fact in one context and withhold it in another (Swap). Even with explicit guidance, models frequently remove necessary information. Without such guidance, Swap declines across all evaluated general-purpose models. Our trained 4B span editor achieves higher full compliance than GPT-5.6 Sol and Kimi-K3 with explicit guidance and improves context-only Swap from 1.0% to 39.8%. Yet it still leaks protected information in 84.1% of context-only requests, highlighting the gap between adapting individual disclosure decisions and reliably sanitizing entire document collections.
    
[^80]: 零错误动作并非稳健性：LLM智能体中过期状态交接的多目标搜索

    Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents

    [https://arxiv.org/abs/2612.45789](https://arxiv.org/abs/2612.45789)

    该论文提出用配对隐藏世界对LLM智能体在接收可能过期的交接状态时同时评估安全性与完成率双目标，揭示了单一指标评估的误导性，并通过128种交接设计的最坏情况搜索找到了一种简单提示方案，既消除错误提交又保证高完成率。

    

    工具使用型智能体的鲁棒性评估通常只衡量单一目标——未授权的副作用或任务完成率；但对于基于可能已过期的交接状态行动的智能体，仅用其中任何一个指标都会产生误导。通过配对的隐藏世界，对接收方智能体的每个决策同时从错误提交（安全性）和完成率（效用性）两个维度进行评分。两类模型在相反的极端上失败：三个Qwen模型盲目跟随过期记录（错误提交率为33%到100%），而三个闭源模型虽然没有发生任何错误提交，但正确动作的完成率分别仅为0%、0%和53%。在65个零错误提交的模型与呈现方式组合中，有22个未能达到90%的完成率门槛。随后，在四个开源权重模型上对128种交接设计进行最坏情况搜索，发现了一种无需修改记录内容的设计：将最新查询结果标注为控制器的后续读取，并添加一句话说明它更为最新。该设计通过了留出集验证和预先设定的确认测试（150个新预订，零错误提交），在所有模型上……

    arXiv:2612.45789v1 Announce Type: new  Abstract: Robustness evaluations of tool-using agents usually score one objective, unauthorized side effects or task completion; for agents acting on handed-off state that may be stale, either alone misleads. Paired hidden worlds score each decision of a receiver agent on wrong commits (safety) and completion (utility). Receivers fail at opposite ends: three Qwen models follow the stale record (33% to 100% wrong commits), while three closed-weight models commit nothing wrong but complete 0%, 0% and 53% of the correct actions. Of 65 model and presentation cells with zero wrong commits, 22 fail a 90% completion bar. A worst-case search over 128 handoff designs on four open-weight models then found a design that leaves the note untouched: label the fresh lookup as the controller's later read and add one sentence saying it is more recent. It passed held-out validation and a pre-specified confirmation test (150 new reservations, no wrong commit) on all
    
[^81]: BaseQuant：面向本地大语言模型推理的高保真量化

    BaseQuant: High-Fidelity Quantisation for Local LLM Inference

    [https://arxiv.org/abs/2612.45785](https://arxiv.org/abs/2612.45785)

    BaseQuant 通过为每个张量分配最优量化格式、结合 K-quants 与 i-quants、利用重要性矩阵和 GPTQ 进行舍入校准，并采用贴近部署分布的校准数据，在相同文件大小下实现了比现有参考量化方法更低的 KL 散度，显著提升了本地 LLM 推理的保真度。

    

    本地推理依赖于量化技术：一台配备 24 GB 内存的普通笔记本电脑可以以每权重 4-5 比特的精度容纳一个 27B 模型，但无法以全精度运行。每个量化模型都会偏离原始模型，而在智能体应用场景中，这些偏差会在多个步骤中不断累积。BaseQuant 构建的量化模型能够在给定文件大小的前提下，最大限度地减小与全精度模型之间的差异。它为每个张量分配最优格式，使用 K-quants 和 i-quants，通过重要性矩阵和 GPTQ 校准舍入，并从模型在部署时实际遇到的分布中提取校准数据。我们已发布了七个稠密模型和混合专家模型的 BaseQuant 版本，每个版本均提供用于 BaseRT 的 .base 打包格式以及用于 llama.cpp 的 GGUF 格式。对于已发布的模型，BaseQuant 相对于全精度模型的 KL 散度低于任何参考量化方法。例如，在推荐的 Medium 尺寸下，Gemma 的 KL 散度降低了 81%

    arXiv:2612.45785v1 Announce Type: cross  Abstract: Local inference depends on quantisation: a standard laptop with 24 GB memory can hold a 27B model at 4-5 bits per weight, but not at full precision. Every quantised model deviates from the original, and in agentic use cases these deviations compound over many steps. BaseQuant builds quantised models that minimise the difference to the full-precision model at any given file size. It assigns the optimal format to each tensor, uses K-quants and i-quants, calibrates rounding with an importance matrix and GPTQ, and draws its calibration data from the distribution the model sees in deployment. We have released BaseQuant versions of seven dense and mixture-of-experts models, each as a .base bundle for BaseRT and as a GGUF for llama$.$cpp. BaseQuant achieves lower KL divergence from the full-precision model than any reference quantisation for the released models. At the recommended Medium size, for example, KL divergence is 81% lower for Gemma
    
[^82]: 为什么硅基采样会失败

    Why Silicon Sampling Fails

    [https://arxiv.org/abs/2612.45751](https://arxiv.org/abs/2612.45751)

    论文揭示了硅基采样的根本缺陷：语言模型生成的persona过度给出其人口群体最常见的答案，抹去了个体间的真实差异，导致基于persona的回归估计甚至不如全零假设，而直接询问效应的模型反而能达到约200名真实受访者的准确度。

    

    在硅基采样（silicon sampling）中，语言模型会数百次回答同一份调查问卷，每次扮演一个不同的模拟人物（即"角色"persona）。我们证明，这些角色无法捕捉一个人的各项答案之间的关联方式，例如，预期发生洪水的居民是否更倾向于撤离。在十份调查问卷和六个语言模型的测试中，基于角色估算出的回归效应甚至不如简单地假设所有效应为零来得准确。然而，当被直接询问这些效应时，同样的模型准确度大约相当于200名真实受访者的样本。那么，为什么角色的表现如此之差？角色给出其所属人口群体最常见答案的频率远高于真实受访者。我们证明，在仅有人口统计信息的情况下，模型通过为具有相同画像的所有人做出相同的预测来最大化个体准确率。然而，这样做恰恰抹去了那些解释答案间大部分协方差的个体差异……

    arXiv:2612.45751v1 Announce Type: cross  Abstract: In silicon sampling, a language model answers a survey hundreds of times, each time as a different simulated person, or persona. We show that personas fail to capture how a person's answers go together, for example, whether residents who expect a flood are more likely to evacuate. Across ten surveys and six language models, regression effects estimated from personas are less accurate than simply assuming that every effect is zero. Yet when asked for the effects directly, the same models are about as accurate as a sample of 200 real respondents. Why, then, do personas perform so poorly? Personas give their demographic group's most common answer far more often than real respondents do. We prove that, given only demographics, a model maximises individual accuracy by making the same prediction for everyone with the same profile. In doing so, however, it erases the very differences that account for most of the covariance between answers in 
    
[^83]: TideSVC：具有音高感知交互与统一流式处理的解耦双语歌声转换

    TideSVC: Disentangled Bilingual Singing Voice Conversion with Pitch-Aware Interaction and Unified Streaming

    [https://arxiv.org/abs/2612.45736](https://arxiv.org/abs/2612.45736)

    TideSVC是一个单检查点的中英双语歌声转换模型，通过相对音高感知邻域交互、内容码本约束和确定性去噪器权重融合，在解耦内容、旋律与音色的同时保持跨音高连续性，并统一支持离线合成与流式推理。

    

    双语歌声转换（SVC）需要在极端的声乐韵律条件下解耦语音内容、旋律和说话人身份。然而，以语义为主导的表示在音高偏移的持续元音之间会丢失声学连续性，全残差音频编解码器会在局部片段内泄露源音色，而基于扩散模型的SVC通常依赖整句上下文而非统一的流式处理。我们提出了TideSVC，这是一个单检查点的中英双语SVC模型，同时支持离线合成和有界上下文流式合成。在编解码器子空间探测的指导下，TideSVC将源输入限制于内容码本，并辅以多语言音素与身份监督，同时引入相对音高感知邻域交互，在共享的离线-流式窗口掩码下保持跨音高的连续性。参考相对对齐和确定性去噪器权重融合进一步平衡了音色一致性、音高准确性与自然度。

    arXiv:2612.45736v1 Announce Type: cross  Abstract: Bilingual singing voice conversion (SVC) must disentangle phonetic content, melody, and speaker identity under extreme vocal prosody. However, semantic-led representations lose acoustic continuity across pitch-shifted sustained vowels, full-residual audio codecs leak source timbre within local segments, and diffusion-based SVC models typically rely on full-utterance context rather than unified streaming. We present TideSVC, a single-checkpoint Mandarin-English SVC model supporting both offline synthesis and bounded-context streaming. Guided by codec subspace probing, TideSVC restricts source inputs to content codebooks with multilingual phonetic and identity supervision, and introduces Relative Pitch-Aware Neighborhood Interaction to preserve cross-pitch continuity under a shared offline-streaming window mask. Reference-relative alignment and deterministic denoiser weight fusion further balance identity, pitch accuracy, and naturalness
    
[^84]: 从自身批评中学习：多轮对话中的动态丰富反馈对齐

    Learning From Its Own Critique: Dynamic Rich-Feedback Alignment in Multi-Turn Dialog

    [https://arxiv.org/abs/2612.45732](https://arxiv.org/abs/2612.45732)

    研究发现，在多轮情感支持对话的强化学习对齐中，基于文本批评的自蒸馏反馈只有在足够大的模型（32B）上才能提升表现并加速学习，而在小模型（8B）上反而有害，说明丰富反馈的价值取决于模型自身利用反馈的能力

    

    人机耦合系统难以直接研究：干预需要谨慎对待真实用户，且真实用户的内部状态只能被间接观测。我们研究了一个受控代理方法，使用一个以人设为条件的用户模拟器，其情绪状态随对话进程而演变。我们测试该模拟器的文本批评是改善还是破坏策略学习。在RLVER-EN（一个多轮情感支持环境的英文改编版本）中，我们在四个Qwen3模型规模（8B-32B）上比较了标量奖励学习（GRPO）与失败路由自蒸馏方法。在这项单种子研究中，基于批评的自蒸馏损害了8B策略的表现（平均差距-2.4分），但在32B规模上有帮助（+1.8），并且还加速了学习过程。一个离线批评筛选器在所有四个模型层级上都能匹配最佳检查点收益的排序。这些结果表明，仅靠更丰富的反馈不足以实现动态对齐：其收益取决于学习者利用反馈的能力

    arXiv:2612.45732v1 Announce Type: cross  Abstract: Human-AI coupled systems are hard to study directly: interventions require care with real users, whose internal states are only indirectly observable. We study a controlled proxy using a persona-conditioned user simulator whose emotional state evolves over the conversation. We test whether its textual critiques improve or destabilize policy learning. In RLVER-EN, an English adaptation of a multi-turn emotional-support environment, we compare scalar-reward learning (GRPO) with failure-routed self-distillation across four Qwen3 scales (8B-32B). In this single-seed study, critique-based self-distillation harms the 8B policy (mean gap -2.4 points) but helps at 32B (+1.8), where it also speeds learning. An offline critique screen matches the ordering of best-checkpoint gains across all four tiers. These results suggest that richer feedback alone is insufficient for dynamic alignment: its benefit depends on the learner's ability to use it as
    
[^85]: 一个训练Token能买到什么？跨开放模型套件中超越困惑度的上下文信息增益

    What Does a Training Token Buy? Contextual Information Gain Beyond Perplexity Across Open Model Suites

    [https://arxiv.org/abs/2612.45730](https://arxiv.org/abs/2612.45730)

    该论文提出上下文信息增益（CIG）指标——通过逐点互信息将语言模型损失下降分解为“上下文利用能力的提升”与“无上下文时基础预期的改善”两部分——并在七个模型家族的790个公开检查点上进行了系统验证。

    

    留出集损失的下降，可能是因为语言模型更好地利用了其上下文，也可能是因为它在看到任何上下文之前的预期有所改善。仅凭损失曲线无法区分这两种贡献，因为损失是两者之和。我们通过给每个留出token打两次分数来分离它们：一次是在给定其上下文的情况下评分，一次是在模型自身的上下文边际分布下评分，即其在参考上下文上平均的下一token预测。这两个惊异值之差即为上下文信息增益（CIG），它是模型下上下文与token之间的逐点互信息。我们在来自七个模型家族（1400万至120亿参数）的790个公开检查点和206篇留出文本上测量了这两项指标，并将每一个趋势与各模型自身的检查点间噪声进行对比判断。在学习率和数据配比被记录为恒定的情况下，损失在达到Chinchilla最优预算173倍时仍在下降。在匹配的训练……（原文摘要在此处截断）

    arXiv:2612.45730v1 Announce Type: new  Abstract: A held-out loss can fall because a language model uses its context better, or because its expectations before it sees any context improve. A loss curve alone cannot tell the two apart, because the loss sums both contributions. We separate them by scoring each held-out token twice, once given its context and once under the model's own contextual marginal distribution, its next-token prediction averaged over reference contexts. The difference between the two surprisals, contextual information gain (CIG), is the pointwise mutual information between context and token under the model. We measure both terms on 790 public checkpoints from seven model families (14M to 12B parameters) and 206 held-out texts, and we judge every trend against each model's own checkpoint-to-checkpoint noise. Where learning rate and data mixture are documented to be constant, the loss is still falling at 173 times the Chinchilla-optimal budget. At matched training to
    
[^86]: 被删除的稀有成功：智能体强化学习中的重要性比率掩码与知识坍缩

    Deleted Rare Successes: Importance-Ratio Masking and Knowledge Collapse in Agentic RL

    [https://arxiv.org/abs/2612.45716](https://arxiv.org/abs/2612.45716)

    智能体强化学习中主流框架为追求稳定性而按重要性比率删除低概率 token 梯度，会系统性误删对强化长尾知识至关重要的“稀有成功”，从而引发知识坍缩；仅保留稀有成功即可挽回近 90% 的性能损失。

    

    智能体强化学习（RL）在真实环境（如搜索引擎、代码解释器）中训练语言模型。由于真实数据可以防止模型坍缩，人们通常认为它对知识坍缩具有免疫力。然而，环境只会对答案进行评分而从不给出示范，因此低置信度的长尾知识主要依靠碰巧正确的采样 rollout——即“稀有成功”——来获得强化。在对搜索与代码智能体的闭卷审计中，训练使最冷门已知事实的准确率下降了 2.3 个百分点；而主流框架为追求稳定性而删除 token 梯度的做法又额外造成 2.0 个百分点的损失，且呈剂量依赖效应。理论上，按重要性比率删除只会波及概率低于固定阈值的 token，在难题上这些 token 主要对应稀有成功；由于不同问题共享模型参数，类似的未训练事实也会随之漂移向流行答案。实验证明这种危害源于被删除的成功本身而非删除操作：仅保留稀有成功即可挽回近 90% 的性能损失。

    arXiv:2612.45716v1 Announce Type: new  Abstract: Agentic reinforcement learning (RL) trains language models in real environments (search engines, code interpreters). As real data prevent model collapse, it is often assumed immune to knowledge collapse. Yet the environment only scores answers and never demonstrates one, so low-confidence long-tail knowledge is reinforced mainly by rollouts that happen to be right: rare successes. In closed-book audits of search and code agents, training lowers accuracy on the least popular known facts by 2.3 points; deleting token gradients for stability, as mainstream frameworks do, costs another 2.0, dose-dependently. In theory, deletion by importance ratio reaches only tokens below a fixed probability threshold, on hard questions mainly rare successes; as questions share parameters, similar untrained facts drift to popular answers too. Experiments trace the harm to deleted successes, not deletion itself: sparing only the rare ones yields nearly 90% o
    
[^87]: 姊妹阅读传统中的形态发现：撒玛利亚希伯来语中的Waw连续式

    Morphological Discovery in Sister Reading Traditions: The Waw-Consecutive in Samaritan Hebrew

    [https://arxiv.org/abs/2612.45666](https://arxiv.org/abs/2612.45666)

    该论文提出了一种形态发现方法：通过将马所拉标签投射到对齐的撒玛利亚五经词汇上，并借助反转读音预测模型进行验证，从而揭示撒玛利亚希伯来语阅读传统中隐藏的形态差异，并以Waw连续式为例验证了该方法的有效性。

    

    圣经希伯来语主要是通过各种阅读传统得以传承的，其中包括犹太人的马所拉文本（MT）和撒玛利亚五经（SP）。两者在辅音文本上大体相同，但在未书写的读音上存在差异，这使得二者之间的形态差异被掩盖了。现有的标注语料库大多以马所拉的范畴来描述撒玛利亚五经，而这种外部框架可能掩盖了撒玛利亚希伯来语作为一种独立语言变体的地位。基于近期撒玛利亚阅读传统的数字化成果，我们提出了一种形态发现方法：我们将马所拉文本的标签投射到对齐的撒玛利亚五经词汇上，通过反转一个根据辅音和标签预测撒玛利亚读音的模型来验证这些标签，并找出标签必须拆分或合并之处。在Waw连续式的案例研究中，该方法恢复了语法书中所描述的差异，包括仅由元音标记的差异，以及读作限定动词的分词形式。该方法还量化了一种元音变化……

    arXiv:2612.45666v1 Announce Type: new  Abstract: Biblical Hebrew is known mostly through reading traditions, including the Jewish Masoretic Text (MT) and the Samaritan Pentateuch (SP). The two largely share a consonantal text but differ in unwritten pronunciation, which hides differences in their morphology. Annotated corpora largely describe the SP in Masoretic categories, an external framework that can obscure Samaritan Hebrew as a variety in its own right. Building on recent digitization of the Samaritan reading tradition, we propose a method for morphological discovery: we project MT labels onto aligned SP words, verify them by inverting a model that predicts the Samaritan pronunciation from the consonants and a label, and discover where labels must split or merge. In a case study of the waw-consecutive, the method recovers differences described by the grammars, including some marked only by vowels and participles pronounced like finite verbs. It also measures a vowel change descri
    
[^88]: 这是谁的立场？LLM立场分类中的政治人设提示

    Whose Stance Is It? Political Persona Prompting in LLM Stance Classification

    [https://arxiv.org/abs/2612.45650](https://arxiv.org/abs/2612.45650)

    本文研究了为LLM赋予政治人设对立场分类的影响，发现无引导模型通常优于引导模型，因为方向性政治人设会导致模型对中性或离题文本强行赋予立场，且更大的模型模拟人设越忠实、性能下降越剧烈。

    

    大语言模型被广泛用于识别文本对某一话题的立场。我们研究了为模型赋予政治人设是否能帮助其更敏锐地解读另一位作者的立场，还是这种角色会扭曲其预测结果。我们在八个开放权重模型（Gemma-3 1B-27B 和 Qwen3 4B-32B）上，针对 IBM-Claim-Stance、SemEval-2016 和 VAST 三个数据集的 300 个匹配提示，比较了无引导基线与中间派（Centrism）人设以及横跨经济（左翼-右翼）和社会（自由意志-威权）两个维度的四个方向性政治指南针人设。首先，无引导模型在 SemEval-2016 和 VAST 上优于引导模型，原因是方向性人设会使模型对中性或离题文本强行赋予立场。更大的模型整体上保持更强的性能，但它们更忠实地模拟人设，从而遭受更陡峭的性能下降，尤其是在与无引导默认状态偏离最远的右翼人设之下，而中间派人设导致的下降较小。其次，威权-左翼人设……（原文摘要在此处截断）

    arXiv:2612.45650v1 Announce Type: new  Abstract: Large language models are widely used to identify a text's stance towards a topic. We examine whether assigning a model a political persona helps it read another author's stance more sensitively, or whether that role distorts its predictions. Across eight open-weight models (Gemma-3 1B-27B and Qwen3 4B-32B), we compare unsteered baselines against Centrism and four directional Political Compass personas spanning economic (left-right) and social (libertarian-authoritarian) axes over 300 matched prompts on IBM-Claim-Stance, SemEval-2016, and VAST. First, unsteered models outperform steered ones on SemEval-2016 and VAST because directional personas make models assign stances to neutral or off-topic texts. Larger models stay stronger overall yet emulate personas more faithfully and suffer steeper drops, especially under right-wing personas farthest from unsteered defaults, while Centrism causes smaller declines. Second, Authoritarian-Left rai
    
[^89]: 我的修改会破坏智能体吗？单次运行测试出错的频率有多高

    Did My Change Break the Agent? How Often Single-Run Testing Gets It Wrong

    [https://arxiv.org/abs/2612.45641](https://arxiv.org/abs/2612.45641)

    研究表明单次前后基准测试判断LLM智能体更改效果极不可靠——会将52-73%的无实质更改误判为性能变化，且基于总分的比较还会漏掉局限于单一任务类型的回退，因此应采用在每次运行后逐个任务类型测试的顺序门控方法。

    

    构建LLM智能体的团队经常更改提示词、工具和模型，通常通过在更改前后各运行一次基准测试来判断更改的效果。我们测量了这种判断出错的频率。在τ-bench 2.0零售场景中，我们将一个智能体、它的一个未更改副本以及13个现实中的更改各运行10次，并在第二个开源权重模型上重复了大部分研究：共计28,500个评分对话。在2个百分点的阈值下，单次前后比较会将52-73%的“无实际更改”误判为性能提升或下降。更大的阈值减少了此类误判，但会错过大多数小幅的真实提升。比较总分还会漏掉仅限于单一任务类型的性能回退，而增加运行次数也无济于事。在根据我们的运行数据校准的模拟中，基于总分的测试仅在大约5%的情况下捕获到此类回退——这恰好等于它的误报率。我们评估了一种顺序门控方法，在每次运行后测试每个任务类型。在较大的任务类型中，它能捕获到大型植入的回退

    arXiv:2612.45641v1 Announce Type: cross  Abstract: Teams that build LLM agents change prompts, tools, and models constantly, and often judge a change by running a benchmark once before and once after. We measure how often that judgment is wrong. On $\tau$-bench 2.0 retail, we ran an agent, an unchanged copy of it, and 13 realistic changes 10 times each, and repeated most of the study on a second, open-weight model: 28,500 graded conversations in all. With a 2-point threshold, a single before/after comparison called 52-73% of do-nothing changes a gain or a loss. A larger threshold made fewer such errors but missed most small real gains. Comparing totals also misses regressions confined to one task type, and more runs do not help. In simulations calibrated to our runs, a test on totals caught such regressions about 5% of the time, which is its false-alarm rate. We evaluate a sequential gate that tests every task type after each run. In the larger types it caught large planted regressions
    
[^90]: 重新审视System One：重排序基准测试遗漏了什么

    A Second Look at System One: What Reranking Benchmarks Miss

    [https://arxiv.org/abs/2612.45640](https://arxiv.org/abs/2612.45640)

    该研究揭示了重排序基准测试中被忽视的问题：标准评分对未判定段落不计分会严重扭曲检索系统比较的结论，而经过校准的语言模型评审小组虽比简单的“前十名安慰剂”方法更能预测真实评分，但其对差距修正的估计仍有2-4%的过冲，说明此类基准比较的结果需谨慎解读。

    

    标准评分方法对未被判定（unjudged）的段落不给予任何分数。这会对检索系统之间的比较产生多大影响？我们复现了8B规模下的匹配System One对比实验。专用重排序器在全部十个测试集合上都击败了决策模型Kev。在我们审计的八个集合中，Kev在前十名结果中返回的未判定段落数量约为重排序器的1.7倍。一个由两个语言模型组成、经过校准的评审小组，根据排序提示词的不同，可以缩小平均差距的51-58%；而一个不使用文本内容、仅基于前十名成员资格的“安慰剂”方法则缩小了76-82%。然而，该评审小组能更好地预测某位作者的评分，以及独立评估者后来给Touché段落给出的评分；但两者都不能可靠地接近那些后续判定所产生的差距变化。当我们隐藏官方判定以模拟观察到的缺失判定模式时，评审小组对恢复平均差距所需修正的估计超出了2-4%，而安慰剂方法则超出38-41%。（摘要原文在此处截断）

    arXiv:2612.45640v1 Announce Type: cross  Abstract: Standard scoring gives no credit for unjudged passages. How much can this affect a comparison between retrieval systems? We reproduced the matched System One comparison at 8B. A dedicated reranker beat the decision model Kev on all ten collections. Across the eight we audited, Kev returned about 1.7 times as many unjudged passages in the top ten as the reranker.   A calibrated panel of two language models closed 51-58% of the average gap, depending on the ranking prompt. A text-free placebo based on top-ten membership closed 76-82%. Yet the panel better predicted both one author's grades and the grades that independent assessors later gave Touch\'e passages. Neither was reliably closer to the change in the gap that those later judgments produced. When we hid official judgments to mimic the observed pattern of missing ones, the panel overshot the correction needed to restore the average gap by 2-4% and the placebo by 38-41%. The judges'
    
[^91]: 一个面向基础模型的提示词优化与跨模型翻译框架

    A Framework for Prompt Optimization and Translation Across Foundation Models

    [https://arxiv.org/abs/2612.45639](https://arxiv.org/abs/2612.45639)

    该论文提出了一个跨基础模型的提示词适配框架，通过将提示词分解为可迁移的语义组件和模型相关的结构/接口组件，并利用预算受限的分层搜索仅优化不可迁移部分，从而在有限回归风险下保持语义契约与接口契约。

    

    基础模型的升级经常会破坏已部署的基于提示词的系统：目标模型在聊天模板约定、多模态接口、上下文长度限制和结构化输出可靠性等方面存在差异。我们研究跨模型提示词适配问题：给定一个已在源模型上验证过的提示词程序，生成一个在有限回归风险下保持语义契约和接口契约的目标模型提示词。我们提出一个受治理的分层适配框架，将提示词分解为可迁移的语义组件以及依赖模型的结构和接口组件，并仅通过在系统级（L0）和模板级（L1）因素上进行预算受限的搜索来优化不可迁移的部分。我们的优化目标将任务效用与硬性可行性约束（模式有效性、可解析性、策略合规性）相结合，并加入一个捕捉随机解码下输出不稳定性的风险惩罚项。在大规模结构化预测（摘要在此处被截断）

    arXiv:2612.45639v1 Announce Type: new  Abstract: Foundation-model upgrades frequently break deployed prompt-based systems: target models differ in chat-template conventions, multimodal interfaces, context limits, and structured-output reliability. We study cross-model prompt adaptation: given a prompt program validated on a source model, produce a target-model prompt that preserves a semantic contract and an interface contract under bounded regression risk. We propose a governed, hierarchical adaptation framework that decomposes prompts into transferable semantic components and model-dependent structure and interface components, and optimizes only the non-transferable parts via budgeted search over system-level (L0) and template-level (L1) factors. Our optimization objective combines task utility with hard feasibility constraints (schema validity, parseability, policy compliance) and a risk penalty capturing output instability under stochastic decoding. On a large-scale structured pred
    
[^92]: TransLoopMPC：循环Transformer内部计算动力学的模型预测控制

    TransLoopMPC: Model Predictive Control of Internal Computational Dynamics in Looped Transformers

    [https://arxiv.org/abs/2612.45637](https://arxiv.org/abs/2612.45637)

    本文提出TransLoopMPC框架，在不重新训练语言模型的前提下，通过模型预测控制在推理阶段调节注意力与前馈残差增益，以引导循环Transformer的内部计算动力学。

    

    基于Transformer的语言模型通过经过 successive 计算操作不断精炼的内部表示来形成预测。循环Transformer通过在选择输出token之前重复使用相同的层，使这种精炼过程显式化。我们研究模型预测控制（MPC）能否在推理过程中引导这一过程，而无需重新训练语言模型。TransLoopMPC测量中间输出分布和隐藏表示的变化，并使用辨识得到的动力学模型来预测调整注意力残差增益和前馈残差增益的效果。在每个循环边界处，一个带约束的优化器选择一个增益调整序列，应用第一个调整，然后使用新的测量值重复计算。在预训练的Ouro语言模型上的实验表明，增益的有界变化会影响后续计算，并且预测器能够捕捉到这一现象的一部分。

    arXiv:2612.45637v1 Announce Type: cross  Abstract: Language models based on Transformers form predictions from internal representations that are refined through successive computational operations. Looped Transformers make this refinement explicit by reusing the same layers before selecting an output token. We investigate whether model predictive control (MPC) can guide this process during inference without retraining the language model. TransLoopMPC measures intermediate output distributions and changes in hidden representations, and uses an identified dynamical model to predict the effects of adjusting the attention and feed-forward residual gains. At each recurrent boundary, a constrained optimizer selects a sequence of gain adjustments, applies the first adjustment and repeats the calculation using new measurements. Experiments on the pretrained Ouro language model show that bounded variations in the gains influence subsequent computation and that the predictor captures part of thi
    
[^93]: 呈现方式左右评判者，晦涩并非新颖：语言模型新颖性评判者的预注册测试

    Presentation Moves the Judge, and Obscurity Is Not Novelty: Preregistered Tests of Language-Model Novelty Judges

    [https://arxiv.org/abs/2612.45628](https://arxiv.org/abs/2612.45628)

    本研究通过十项预注册实验证明，大语言模型作为新颖性评判者在表面具体性匹配时能较好区分真正新颖的陈述与泛泛之谈，但会被虚构的精确数字等呈现线索操纵而误判，且容易将晦涩冷僻误认为新颖。

    

    arXiv:2612.45628v1 公告类型：交叉 摘要：语言模型越来越多地被用作判断文本是否携带新信息或具有原创性的评判者。我们报告了针对此类“大语言模型作为评判者”新颖性评分的十项预注册实验，实验基于一个真实但未发表的定量发现库，这些发现未出现在网络上是构造性保证的。当表面具体性相匹配时，强迫选择式评判者能够区分泛泛的陈述与真正新颖的陈述：在102对样本上达到0.9265 [0.8897, 0.9583]；在使用不同评判者对的143对样本上达到0.8785 [0.8415, 0.9138]，该轮次未达到预注册的精度目标；在来自消费级聊天界面的60个回答上达到0.9271 [0.8896, 0.9604]。随后出现了两个失败。第一，精确性线索会左右评判者：在一个陈述中加入一个虚构的两位小数数值和95%置信区间，而不改变其所断言的内容，会使60个聊天回答中被单条评分判定为新颖的比例从0.60上升到0.95（配对变化 +0.3500 [0.…（原文摘要在此处截断）

    arXiv:2612.45628v1 Announce Type: cross  Abstract: Language models are increasingly used as judges of whether a text carries new information, or originality. We report ten preregistered experiments on such LLM-as-a-judge novelty scores, built on a bank of true, unpublished quantitative findings whose absence from the web holds by construction. When surface specificity is matched, a forced-choice judge separates generic claims from genuinely novel ones: 0.9265 [0.8897, 0.9583] on 102 pairs; 0.8785 [0.8415, 0.9138] on 143 pairs with a different judge pair, a run that missed its preregistered precision target; and 0.9271 [0.8896, 0.9604] on 60 answers from a consumer chat interface. Two failures follow. First, a precision cue moves the judge: adding an invented two-decimal value and a 95 percent confidence interval to a claim, without changing what it asserts, raises the share of the 60 chat answers that a single-claim score classifies as novel from 0.60 to 0.95 (paired change +0.3500 [0.
    
[^94]: AEO与GEO中AI来源选择的上下文槽位先验：单模型受控测量

    Context-Slot Priors in AI Source Selection for AEO and GEO: Controlled Measurements on One Model

    [https://arxiv.org/abs/2612.45621](https://arxiv.org/abs/2612.45621)

    该论文通过将字节级相同的来源轮换置于六个上下文槽位的受控实验，首次直接测量了AI答案引擎的槽位先验，发现来源在上下文中的位置（而非搜索排名）极大影响其被引用概率——首槽位引用率达48.8%，末槽位仅9.8%。

    

    当AI答案引擎从多个检索到的来源中组织答案时，这些来源在模型上下文中的排列顺序可能会影响哪些来源被引用。在答案引擎优化（AEO）和生成式引擎优化（GEO）领域，这种上下文槽位常与搜索排名相混淆。我们在受控设置下直接测量了槽位先验：由24个合成实体构成的六个候选来源池，候选之间在质量上没有任何区分依据，也没有排名标签，其中一个来源的字节级完全相同副本被轮换放置于全部六个槽位。在一个OpenAI模型部署实例上（gpt-5-5，温度0.7，低推理努力），位于第一槽位的来源在0.4881 [0.4593, 0.5139]的答案中被引用（每个槽位1,008个答案），而最后一个槽位仅为0.0982，差距达39.0个百分点 [35.9, 42.1]。引用率曲线在第四槽位达到最低值0.0625，并在第六槽位出现微弱回升。

    arXiv:2612.45621v1 Announce Type: new  Abstract: When an AI answer engine composes an answer from several retrieved sources, the order in which those sources sit in the model's context may affect which ones it cites. For answer engine optimization (AEO) and generative engine optimization (GEO) this context slot is often confused with search rank. We measure the slot prior directly, in a controlled setting: a field of six candidate sources drawn from 24 synthetic entities, with nothing to tell the candidates apart on merit and no rank label, in which a byte-identical copy of one source is rotated through all six slots. On one OpenAI model deployment (gpt-5-5, temperature 0.7, low reasoning effort), the source in the first slot was cited in 0.4881 [0.4593, 0.5139] of answers, with 1,008 answers per slot, against 0.0982 in the last slot, a gap of 39.0 percentage points [35.9, 42.1]. The curve reached its lowest value at the fourth slot, 0.0625, and recovered weakly at the sixth, so it is 
    
[^95]: 大语言模型能否直接构建神经机器人策略？

    Can Large Language Models Directly Construct Neural Robot Policies?

    [https://arxiv.org/abs/2612.45610](https://arxiv.org/abs/2612.45610)

    该论文提出LAW方法，让大语言模型通过权重空间编程直接设计网络架构并设置参数来构建神经机器人策略，无需梯度训练，并利用闭环执行轨迹迭代优化，在全部40个LIBERO任务上验证了其可行性。

    

    预训练的大语言模型（LLM）能否利用其计算知识，直接构建出能够独立执行多种机器人操作任务的更小型神经策略？我们提出了LAW（LLM Authors Weights，即LLM撰写权重），一种通过权重空间编程（WSP）构建神经策略的方法。在给定任务指令、允许的策略输入以及开发环境访问权限的条件下，LLM设计网络架构，并直接或通过显式规则设置其参数。LLM利用闭环执行轨迹对架构和参数进行迭代优化，而无需基于梯度的策略训练。我们的分析研究了Transformer在何种情况下能够表示这种映射，以及任务信息需求、反馈的价值和策略所保留的信息如何影响直接构建的可行性。我们在全部40个LIBERO任务上评估了由多个LLM构建的策略。在官方LIBERO基准测试中，表现最佳的[摘要在此处截断]

    arXiv:2612.45610v1 Announce Type: cross  Abstract: Can pretrained large language models (LLMs) use their computational knowledge to directly construct smaller neural policies that independently perform multiple robotic manipulation tasks? We introduce LAW (LLM Authors Weights), a method for constructing neural policies through weight-space programming (WSP). Given task instructions, admissible policy inputs, and access to a development environment, an LLM designs a network architecture and sets its parameters directly or through explicit rules. The LLM iteratively refines both using closed-loop execution traces, without gradient-based policy training. Our analysis examines when a Transformer can represent this mapping and how task information requirements, the value of feedback, and the information a policy retains affect the feasibility of direct construction. We evaluate policies constructed by several LLMs on all 40 LIBERO tasks. On the official LIBERO benchmark, the best artificial
    
[^96]: GATOR：什么让对话在协作导航中取得成功？

    GATOR: What Makes Conversations Successful in Collaborative Navigation?

    [https://arxiv.org/abs/2612.45603](https://arxiv.org/abs/2612.45603)

    该研究开发了户外双人协作导航游戏GATOR，通过分析475轮游戏对话发现，仅前90秒的对话特征即可预测任务成败，揭示了互不知晓位置的向导与游客如何通过语言建立共同心智模型。

    

    当人们一起导航时，他们会从环境中获取知识，并通过语言交流来建立对环境的共同心智模型。然而，当双方都不知道彼此的位置时，他们如何做到这一点，这一问题尚未得到充分研究，尤其是在户外场景中。为了研究这一情境，我们开发了GATOR（Guide and Tourist Outdoor Race，向导与游客户外竞赛），这是一个设定在曼哈顿虚拟街景环境中的双人游戏。一名能够看到路线的“向导”必须在8分钟内引导一名看不到路线的“游客”到达目的地，双方只能通过文本聊天进行交流。我们分两个阶段从154名参与者那里收集了475轮游戏数据。在第一阶段（400轮）中，我们按类型对聊天消息进行了标注，并使用逻辑回归和SHAP值将对话特征与玩家成功与否及成功所需的时间联系起来。游戏前90秒内的特征已经能比朴素基线更好地预测游戏结果。更快的游戏与更多的指称性表达（referential）相关……（原文摘要在此处被截断）

    arXiv:2612.45603v1 Announce Type: new  Abstract: When people navigate together, they acquire knowledge from the environment and communicate through language to build a shared mental model of it. How they do so when neither knows where the other is remains understudied, particularly outdoors. To study this setting, we developed GATOR (Guide and Tourist Outdoor Race), a 2-player game set in a virtual, street-level environment of Manhattan. A guide, who can see the route, must lead a tourist, who cannot, to a destination within 8 minutes, communicating only through text chat. We collected 475 rounds of the game from 154 participants in two phases. In the first phase (400 rounds), we annotated the chat messages by type and used logistic regression and SHAP values to relate conversation features to how quickly, if at all, the players succeeded. Features from the first 90 seconds of a game already predict its outcome better than a naive baseline. Faster games are associated with more referen
    
[^97]: Rootstock-1B：在单张消费级GPU上从零训练一个1B语言模型

    Rootstock-1B: Training a 1B Language Model from Scratch on One Consumer GPU

    [https://arxiv.org/abs/2612.45579](https://arxiv.org/abs/2612.45579)

    研究者在单张RTX 3090消费级GPU上，用约六个月（2,689 GPU小时）从零完整训练了10.84亿参数的语言模型Rootstock-1B，其基础模型在约466亿token训练量下于十项任务中的八项超越了同等规模的Pythia-1B和OLMo-1B。

    

    我们报告了Rootstock-1B的完整训练过程，这是一个拥有10.84亿参数的英语和Python语言模型，在单张RTX 3090上训练了约六个月。一个6.81亿参数的模型先在398亿token上进行了预训练，随后在深度上增长至10.84亿参数，并在额外的68亿token上继续训练，之后进行了监督微调以及基于可验证奖励的强化学习。整个项目（包括评估、被放弃的运行和数据生成）共耗费2,689 GPU小时和约1,548千瓦时的电量。在每一个阶段我们都尽力选择高质量的数据源，并记录了所选择、所检查和所拒绝的内容；由于未进行数据消融实验，我们不声称这些数据选择是导致结果的原因。在约466亿训练token时，该基础模型在十项任务中的八项上得分超过了同等token训练量的Pythia-1B和OLMo-1B检查点，而且在学习率衰减之前进行的对照实验表明，这一领先优势的一部分并不依赖于最终的衰减。聊天模……

    arXiv:2612.45579v1 Announce Type: cross  Abstract: We report the complete training of Rootstock-1B, a 1.084B-parameter English and Python language model, on a single RTX 3090 over about six months. A 681M-parameter model was pretrained on 39.8B tokens, grown in depth to 1.084B parameters and trained on 6.8B more, then given supervised fine-tuning and reinforcement learning with verifiable rewards. The whole project, including evaluations, discarded runs and data generation, used 2,689 GPU-hours and about 1,548 kWh. At every stage we tried to select high-quality data sources, and we document what was chosen, what was checked and what was rejected; we ran no data ablations, so we do not claim these choices caused the results. At about 46.6B training tokens the base model scores above Pythia-1B and OLMo-1B checkpoints with the same token count on eight of ten tasks, and a control taken before learning-rate decay shows that part of this lead does not depend on the final decay. The chat mod
    
[^98]: BRACE-KV：面向KV缓存压缩的风险受控预算选择

    BRACE-KV: Risk-Controlled Budget Selection for KV-Cache Compression

    [https://arxiv.org/abs/2612.45573](https://arxiv.org/abs/2612.45573)

    BRACE-KV提出了一种风险受控的KV缓存预算选择框架，通过定义稳定预算需求并利用每请求单个临界分数的刻画，为每个请求自适应地选择最小缓存预算，同时控制分配不足导致性能下降的概率。

    

    KV缓存内存是长上下文大语言模型推理的主要瓶颈。大多数现有的KV缓存压缩方法为所有请求分配固定的缓存预算，这会导致过度分配（浪费KV缓存）或分配不足（可能导致任务性能分数下降，即任务分数的降低）。我们提出了BRACE-KV，这是一个为每个请求选择缓存预算、同时控制KV缓存分配不足概率的框架。由于任务分数并不总是随缓存预算的增加而提升，BRACE-KV将稳定预算需求定义为最小的缓存预算，使得所有更高的测试预算都能保持在FullKV分数（使用完整未压缩KV缓存获得的任务分数）的预定性能容差范围内。我们证明了每个请求的KV缓存分配不足可由单个临界分数来刻画，从而使得可以在留出数据上校准决策阈值。

    arXiv:2612.45573v1 Announce Type: new  Abstract: KV-cache memory is a major bottleneck for long-context LLM inference. Most existing KV-cache compression methods assign a fixed cache budget to all requests, resulting in either overallocation, which wastes KV cache, or underallocation, which can cause degradation in the task performance score, a.k.a. the task score. We present BRACE-KV, a framework that selects a cache budget for each request while controlling the probability of KV-cache underallocation. Because the task score does not always increase with a higher cache budget, BRACE-KV defines the stable budget requirement as the smallest cache budget from which all higher tested budgets remain within a predefined performance tolerance of the FullKV score (the task score obtained using the complete KV cache without compression). We prove that KV-cache underallocation is characterized by a single critical score per request, enabling calibration of the decision threshold on held-out dat
    
[^99]: 从提示到效应：基于可信度门控估计的因果分析多智能体系统

    From Prompt to Impact: A Multi-Agent System for Causal Analysis with Credibility-Gated Estimation

    [https://arxiv.org/abs/2612.45560](https://arxiv.org/abs/2612.45560)

    该论文提出CAUSA多智能体系统，通过可信度门控聚合假设诊断并在数据无法支持因果识别时拒绝估计，由确定性代码而非LLM执行所有统计决策，在628个数据集上实现了94.3%的门控正确决策率和仅1.0%的误通过率。

    

    大型语言模型（LLM）在数据分析中已取得成功，但因果推断仍然难以自动化，因为正确的估计依赖于识别数据可能无法支持的假设。现有的因果智能体大多只关注单个阶段，并在很大程度上将“是否进行估计”的决策留给用户。在本工作中，我们提出了CAUSA，一个多智能体系统，它能够将自然语言问题转化为带有可信度评分的因果报告，并在数据无法支持因果识别时拒绝进行估计。CAUSA使用一个可信度门控，通过“最薄弱环节”保障机制聚合连续的假设诊断；同时由确定性代码而非LLM做出每一个统计决策，并由一个独立的审查者对分析进行检查。通过在628个带标签数据集上进行评估，我们表明该门控的正确决策率为94.3%，误通过率仅为1.0%，并且路由器和门控……

    arXiv:2612.45560v1 Announce Type: new  Abstract: Large language models (LLMs) have shown success in data analysis, but causal inference remains difficult to automate, because a correct estimate depends on identifying assumptions that the data may not support. Existing causal agents focus on individual stages, and they largely leave the decision of whether to estimate to the user. In this work, we introduce CAUSA, a multi-agent system that turns a natural-language question into a credibility-scored causal report and refuses to estimate when the data cannot support identification. CAUSA uses a credibility gate that aggregates continuous assumption diagnostics with a weakest-link safeguard, while deterministic code, rather than the LLM, makes every statistical decision and an independent reviewer checks the analysis. By conducting evaluations on 628 labeled datasets, we show that the gate decides correctly 94.3% of the time with a 1.0% false-proceed rate, and that the router and the gate 
    
[^100]: 用单个Token进行引导可以改变语言模型的策略选择

    Steering with a Single Token Can Change a Language Model's Choice of Strategy

    [https://arxiv.org/abs/2612.45557](https://arxiv.org/abs/2612.45557)

    仅通过在思考阶段对30个前馈通道施加与单个token输出向量对应的固定偏移，就能在不指定具体方法的情况下改变语言模型的证明策略选择，显著提高其使用反证法证明定理的比例，并在Ministral 3 8B上得到部分复现。

    

    仅用一个token进行引导，能否在不指定具体方法的情况下改变语言模型的策略选择？我们根据与token输出向量的对齐程度选择了30个前馈通道，并仅在思考阶段施加固定偏移量。在对100个定理进行两次采样的实验中，Qwen3-4B-Thinking-2507在每个条件下200次尝试中产生了152个有效证明。向矛盾方向引导使有效矛盾证明的比例从28.0%提升至38.5%，代价是多消耗31%的token。在131个双方均有效的证明配对中，有11个从不使用矛盾转向将矛盾用于主要论断，而没有出现反向转换的情况。在不加编辑的情况下重放被引导的草稿，保留了大部分策略转变。Ministral 3 8B在另外200个定理上部分复现了这种转变。在拥有全部四种证明的149个定理的事后比较中，矛盾方法的使用在Qwen中上升了13.4个百分点，在Ministral中上升了14.8个百分点。在全部200个定理中，Qwen的有效矛盾证明数量从25个增加到42个。

    arXiv:2612.45557v1 Announce Type: new  Abstract: Can steering with a single token change a language model's choice of strategy without prescribing a method? We select 30 feed-forward channels by their alignment with the token's output vector and apply fixed offsets only during thinking. On 100 theorems sampled twice, Qwen3-4B-Thinking-2507 produced 152 valid proofs in 200 attempts per condition. Steering toward contradiction raised valid contradiction proofs from 28.0% to 38.5% at a cost of 31% more tokens. Among 131 jointly valid pairs, 11 switched from no contradiction to using it for the main claim, and none in reverse. Replaying steered drafts without edits preserved most of the shift. Ministral 3 8B partially replicated the shift on 200 additional theorems. In a post hoc comparison of the 149 theorems with all four proofs available, contradiction use rose by 13.4 percentage points in Qwen and 14.8 in Ministral. Across all 200, valid contradiction proofs rose from 25 to 42 in Qwen 
    
[^101]: 侵蚀并非继承的证据：在大语言模型中分离模型模仿与拒答行为

    Erosion Is Not Evidence of Inheritance: Separating Model Imitation from Refusal Behavior in LLMs

    [https://arxiv.org/abs/2612.45533](https://arxiv.org/abs/2612.45533)

    本研究通过12个模型矩阵的行为与表征分析发现，微调模仿其他模型仅导致极小的安全侵蚀和微弱的行为趋同，因此这种侵蚀不能被当作安全行为被继承的证据。

    

    语言模型通常被微调用于模仿其他模型。我们从行为和表征两个角度研究这一做法的安全后果：行为层面，模仿是否会在安全行为上产生针对特定目标的趋同；表征层面，模型之间良性的激活差异是否对拒答行为有因果贡献。在一个覆盖12个模型、四个目标输出数据集的矩阵实验中，监督微调（SFT）和直接偏好优化（DPO）对有害顺从率的平均改变很小（SFT后为+0.02%，DPO后为小幅但非零的+0.77%），且各单元格间波动范围很大，而自我模仿的对照实验也显示出同样的波动。尽管总体变化很小，但相对于目标模型的比较表明，SFT确实会产生向被模仿模型安全行为的弱趋同。在固定源模型效应的情况下，朝向目标模型有害率的斜率为0.13（95%置信区间为0.02至0.62），这排除了完全迁移的可能性，但……（原文摘要在此处被截断）

    arXiv:2612.45533v1 Announce Type: cross  Abstract: Language models are commonly fine-tuned to imitate other models. We study two distinct questions about the safety consequences of this practice in two ways: behaviorally, whether imitation produces target-specific convergence in safety behavior, and representationally, whether benign activation differences between models causally contribute to refusal. In a 12-model matrix over four target-output datasets, supervised fine-tuning (SFT) and direct preference optimization (DPO) produce small average changes in harmful compliance (+0.02% after SFT and a small but nonzero +0.77% after DPO), with a wide spread across cells that self-imitation controls also show. Despite these small aggregate changes, target-relative comparisons show that SFT produces weak convergence toward the imitated model's safety behavior. With source fixed effects, the slope toward the target's harm rate is 0.13 (95% CI 0.02 to 0.62), which rules out full transfer but 
    
[^102]: 面向高能力大语言模型的英才教育：当每个答案都正确时，稀疏教学还能改进什么

    Gifted Education for Capable LLMs: What Sparse Teaching Improves When Every Answer Is Right

    [https://arxiv.org/abs/2612.45520](https://arxiv.org/abs/2612.45520)

    研究表明，即使大语言模型在数学题上已达到100%正确率，借鉴英才教育的稀疏上下文教学（平均仅增加321个提示词元）仍能将生成词元减少约23%、降低延迟并缩短书写长度，显著提升解题效率。

    

    当学生已经答对每一道题时，教师还能改进什么？借鉴英才教育理念，我们研究了当准确率接近上限时，稀疏的上下文教学如何改变大语言模型的效率与求解策略。在200道程序性数学题上，gemini-4-hydrogen在五个累积课程级别下对所有200道题都给出了正确答案及完整推导过程。然而，一节平均仅增加321个提示词元、且并未要求简洁的课程，却使生成词元数减少了22.71%，实际运行延迟降低了22.52%，书写长度减少了23.60%。我们将评估扩展到gpt-6-luna、gpt-6.1-terra和qwen3.8-flash，并在相同问题上将各模型与其自身基线进行比较。四个模型、五个级别共4000个回复全部完成且无截断。教学不仅可以纠正错误，还能提高已正确解答问题的效率，并帮助模型注意……（摘要在此处截断）

    arXiv:2612.45520v1 Announce Type: new  Abstract: What can a teacher still improve when the student already gets every answer right? Drawing on gifted education, we study how sparse in-context teaching changes the efficiency and solution strategies of large language models (LLMs) when accuracy is near its ceiling. On 200 procedural mathematics problems, gemini-4-hydrogen produces correct answers with complete derivations on all 200 problems at each of five cumulative lesson levels. Yet a lesson averaging 321 additional prompt tokens, with no request for brevity, reduces generated tokens by 22.71%, wall-clock latency by 22.52%, and written length by 23.60%. We extend the evaluation to gpt-6-luna, gpt-6.1-terra, and qwen3.8-flash, comparing each model with its own baseline on the same problems. All 4,000 responses across four models and five levels were completed without truncation. Teaching can correct errors, improve efficiency on problems already solved correctly, and help models notic
    
[^103]: 金融时间序列生成：分类体系、评估方法、数据集与开放挑战的系统性综述

    Financial Time-Series Generation: A Systematic Survey of Taxonomy, Evaluation, Datasets, and Open Challenges

    [https://arxiv.org/abs/2612.45402](https://arxiv.org/abs/2612.45402)

    本综述系统回顾了2021至2026年初的131项金融时间序列生成研究，提出涵盖任务形式化与算法族的两级分类体系，并梳理评估方法、数据集与开放挑战，以弥合机器学习能力与计量经济学有效性之间的差距。

    

    生成式人工智能的快速发展推动了量化金融领域的范式转变，即从传统的点预测转向全面的金融时间序列生成（FTSG），涵盖外推、插补以及全规模数据合成。这一转变源于关键的实际需求：模拟罕见市场状态、重建不完整的历史记录，以及生成具有隐私保护特性的合成环境，用于压力测试和交易执行。然而，金融数据的经验特性——包括厚尾分布、波动率聚集、非平稳性和市场状态切换——给通用生成框架带来了严峻挑战。在本系统性综述中，我们回顾了2021年至2026年初的131项研究，以弥合机器学习能力与计量经济学有效性之间的差距。我们提出了一个两级分类体系，从任务形式化和算法族两个层面构建该领域的知识结构。

    arXiv:2612.45402v1 Announce Type: cross  Abstract: The rapid advancement of generative artificial intelligence has catalyzed a paradigm shift in quantitative finance, transitioning from traditional point forecasting toward comprehensive financial time-series generation (FTSG) across extrapolation, imputation, and full-scale data synthesis. This transition is motivated by the critical need to simulate rare market regimes, reconstruct incomplete historical records, and produce privacy-preserving synthetic environments for stress testing and trading execution. However, empirical financial properties - including heavy tails, volatility clustering, non-stationarity, and regime shifts - pose severe hurdles for generic generative frameworks. In this systematic survey, we review 131 studies from 2021 to early 2026 to bridge the gap between machine learning capabilities and econometric validity. We introduce a two-level taxonomy structuring the domain across task formulations and algorithmic fa
    
[^104]: 向更优的自我学习：稀疏语言模型的同策略恢复方法

    Learn from Your Better Self: On-Policy Recovery for Sparse Language Models

    [https://arxiv.org/abs/2612.45180](https://arxiv.org/abs/2612.45180)

    提出稀疏同策略蒸馏SparseOPD，以原始稠密模型作为特权教师在稀疏学生模型自身生成的轨迹上进行监督，几乎或完全恢复稀疏语言模型的推理准确率，同时保留1.73倍的推理加速。

    

    稀疏注意力降低了推理成本，但可能引发稀疏推理漂移，即早期的词元偏差通过自回归反馈不断累积放大，导致推理能力退化和生成长度延长。我们提出稀疏同策略蒸馏，该方法将原始检查点的稠密执行作为特权教师，在由不断演化的稀疏学生模型自身生成的轨迹上监督下一词元的分布。在Qwen3-4B、Qwen3-14B和Ministral-3-14B上，SparseOPD在数学推理和代码生成方面的表现优于交叉熵恢复和固定轨迹蒸馏方法。在AIME 2026上，它在Qwen3-4B上几乎恢复到稠密模型的准确率，并在Qwen3-14B上超越了稠密模型。它还抑制了过度生成，并在Qwen3-4B的HMMT评测中保持相对稠密推理1.73倍的请求级加速。我们的分析将同策略收益定位到后期的稀疏状态，并揭示恢复信号集中在低概率词元位置。

    arXiv:2612.45180v1 Announce Type: new  Abstract: Sparse attention reduces inference cost but can induce sparse reasoning drift, where early token deviations compound through autoregressive feedback, degrading reasoning and prolonging generation. We introduce sparse on-policy distillation (SparseOPD), which uses the original checkpoint's dense execution as a privileged teacher to supervise next-token distributions on trajectories generated by the evolving sparse student. Across Qwen3-4B, Qwen3-14B, and Ministral-3-14B, SparseOPD improves mathematical reasoning and code generation over cross-entropy recovery and fixed-trajectory distillation. On AIME 2026, it nearly restores dense accuracy on Qwen3-4B and exceeds it on Qwen3-14B. It also curbs excessive generation and retains a $1.73\times$ request-level speedup over dense inference on Qwen3-4B HMMT. Our analyses localize on-policy gains to later sparse states and reveal that recovery signals concentrate at low-probability token position
    
[^105]: SuperVISOR：面向孤立美国手语识别的可见性掩码姿态热图预训练

    SuperVISOR: Visibility-Masked Pose-Heatmap Pretraining for Isolated ASL Recognition

    [https://arxiv.org/abs/2612.45140](https://arxiv.org/abs/2612.45140)

    SuperVISOR通过可见性掩码姿态热图监督，仅用59小时未标注数据预训练纯RGB模型，即可在孤立美国手语识别上取得优异表现，摆脱了对大规模网络语料的依赖。

    

    孤立手语识别（ISLR）是将单个手语视频映射到封闭词汇表中的词汇注释。强大的RGB识别器依赖于数百至数千小时的网页语料库进行训练，这促使研究者转向骨架输入。我们证明，通过精心设计的损失函数，纯RGB模型所需预训练数据量可以大大减少。我们的基线模型VISOR（视频孤立手语识别器）是一个从Kinetics-400微调的Hiera-B视频Transformer；SuperVISOR在此基础上增加了带可见性掩码的姿态监督。为了获得SuperVISOR，VISOR编码器与一个轻量级解码器在来自四个数据集、三种手语的未标注片段上回归49个MediaPipe关键点的密集高斯热图，且排除了目标数据集的验证集和测试集（共71,278个片段，59小时）。一个记录检测可用性的二值可见性掩码将缺失的检测结果从损失中排除，而编码器则接收完整的RGB片段。在固定设置下，独立于手语者的ASL Citizen测试集Rec@1达到82……（摘要在此处截断）

    arXiv:2612.45140v1 Announce Type: cross  Abstract: Isolated sign language recognition (ISLR) maps a single-sign video to a closed-vocabulary gloss. Strong RGB recognisers rely on web corpora of hundreds to thousands of hours, motivating skeleton inputs. We show that far less pretraining suffices for an RGB-only model with a carefully designed loss. Our baseline, VISOR (VIdeo ISOlated-sign Recogniser), is a Hiera-B video transformer fine-tuned from Kinetics-400; SuperVISOR adds pose supervision with a visibility mask. To obtain SuperVISOR, the VISOR encoder and a lightweight decoder regress dense Gaussian heatmaps of 49 MediaPipe landmarks on unlabelled clips across four datasets and three sign languages, excluding target validation and test splits (71,278 clips, 59 hours). A binary visibility mask recording detection availability excludes missing detections from the loss, while the encoder receives complete RGB clips. Under a fixed setup, signer-independent ASL Citizen test Rec@1 is 82
    
[^106]: OrgLaw：通过缩放定律连接组织拓扑与上下文表示

    OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws

    [https://arxiv.org/abs/2612.44876](https://arxiv.org/abs/2612.44876)

    本文提出 OrgGrid 受控基准并推导出 OrgLaw 缩放定律，证明大语言模型智能体的任务成功率与执行成本可由可测量的组织上下文维度精确预测，从而实现条件感知的最优上下文表示选择。

    

    arXiv:2612.44876v1 公告类型：cross 摘要：面向大型语言模型智能体的组织上下文涵盖异构数据源、复杂的角色与权限结构以及多领域任务，然而现有的长上下文方法将上下文视为扁平的词元序列，忽视了组织和任务结构如何影响性能与成本。为了系统地研究这一问题，我们构建了 OrgGrid，一个涵盖 84 个组织世界、2,688 个任务和五种上下文表示的受控基准，并评估了十个模型以推导出 OrgLaw——组织上下文的经验缩放定律。我们表明，任务成功率和执行成本均受到可测量的组织上下文维度的紧密支配，回归缩放模型在六个不同的模型上实现了平均 R² = 0.842 的成功率拟合和 R² = 0.993 的成本拟合，同时没有任何单一表示在所有情形下都普遍最优。在 OrgLaw 的指导下，条件感知选择能够识别出最优的上下文表示。

    arXiv:2612.44876v1 Announce Type: cross  Abstract: Organizational contexts for large language model agents span heterogeneous sources, intricate role and access structures, and multi-domain tasks, yet existing long-context methods treat context as flat token sequences and overlook how organizational and task structure shape performance and cost. To study this systematically, we build OrgGrid, a controlled benchmark covering 84 organizational worlds, 2,688 tasks, and five context representations, and evaluate ten models to derive OrgLaw, empirical scaling laws for organizational context. We show that both task success and execution cost are closely governed by measurable organizational context dimensions, with regression scaling models achieving an average $R^2 = 0.842$ for success and $R^2 = 0.993$ for cost across six diverse models, while no single representation is universally optimal across regimes. Guided by OrgLaw, condition-aware selection identifies the optimal representation in
    
[^107]: 将检索作为语言模型的局部梯度步

    Retrieval as a Local Gradient Step for Language Models

    [https://arxiv.org/abs/2612.44519](https://arxiv.org/abs/2612.44519)

    该论文证明检索查找与梯度步的对偶性，并提出梯度记忆与检索策略混合，在不遗忘旧知识的前提下获得接近持续预训练95%的新知识学习收益。

    

    大型语言模型缺乏对预训练截止日期之后撰写的文本的了解。持续预训练（CPT）可以学习新文本，但会损害无关领域的性能，而检索虽然保持权重冻结，但可能损害数据存储未覆盖的文本。基于线性层上单次梯度步与训练词元键值查找之间的对偶性，我们证明在相同遗忘程度下，局部查找比全局步骤多获得3-5倍的收益。随后我们提出梯度记忆，它将每个词元最近邻的存储损失梯度添加到中间层；并提出检索策略混合，它在线上混合冻结模型、检索段落和梯度记忆，其教师强制损失可证明地保持在基础模型每词元0.021奈特以内。在与数据存储不共享任何13-gram的2026年新闻上，MoRS获得了CPT 95%的收益且不产生遗忘。

    arXiv:2612.44519v1 Announce Type: new  Abstract: Large language models lack knowledge of text written after their pretraining cutoff. Continued pretraining (CPT) learns the new text but degrades unrelated domains, while retrieval keeps the weights frozen but can hurt text that the datastore does not cover. Building on the duality between one gradient step on a linear layer and a key-value lookup over the training tokens, we show that local lookups gain 3-5x more than global steps at the same forgetting. We then propose gradient memory, which adds the stored loss gradients of each token's nearest neighbors to an intermediate layer, and a Mixture of Retrieval Strategies (MoRS), which mixes the frozen model, retrieved passages, and gradient memory online with teacher-forced loss provably within 0.021 nats per token of the base model. On 2026 news that shares no 13-gram with the datastore, MoRS obtains 95% of the gain of CPT without forgetting.
    
[^108]: CodeWM-RL：通过验证器反馈训练小型语言模型编写可执行的世界模型

    CodeWM-RL: Training a Small Language Model to Write Executable World Models from Verifier Feedback

    [https://arxiv.org/abs/2612.44518](https://arxiv.org/abs/2612.44518)

    该论文提出 CodeWM-RL 方法，通过为世界模型程序的各部分匹配最合适的训练信号（平等加权罕见交互的重放奖励、无 RL 微调模型用于奖励预测、基于规划器有用性的选择），让小型语言模型从随机游戏日志中学会编写可执行的世界模型，显著提升规划成功率。

    

    可执行世界模型是一种模拟环境如何响应动作的程序，规划器可以借助它来制定行动。我们训练小型开放模型从简短的随机游戏日志中编写此类程序，但标准的微调和强化学习存在三个不足：第一，对日志的精确重放会偏好忽略罕见交互（如拾取钥匙）的“捷径”程序；第二，强化学习虽然提升了状态变化的预测能力，却损害了奖励预测，而随机游戏很少能揭示奖励信息；第三，更准确的状态转移预测并不意味着更好的规划。我们提出 CodeWM-RL，它用最适合的信号来训练程序的各个部分：对罕见交互平等加权的重放奖励用于训练，不含 RL 的微调模型用于奖励预测，并根据对规划器的有用性进行模型选择。使用 Qwen3.5-4B，CodeWM-RL 将留存测试成功率相比微调从 36.3% 提升至更高水平。

    arXiv:2612.44518v1 Announce Type: cross  Abstract: An executable world model is a program that simulates how an environment responds to actions, so that a planner can use it to act. We train small open models to write such programs from a short log of random play, but standard fine-tuning and reinforcement learning fall short for three reasons. First, exact replay of the log favors shortcut programs that ignore rare interactions such as picking up a key. Second, reinforcement learning improves the prediction of state changes but harms the prediction of rewards, which random play rarely reveals. Third, more accurate transition prediction does not mean better planning. We propose CodeWM-RL, which trains each part of the program with the signal that can teach it: a replay reward that weighs rare interactions equally, the fine-tuned model without RL for rewards, and selection by usefulness to the planner. With Qwen3.5-4B, CodeWM-RL raises held-out test success over fine-tuning from 36.3% t
    
[^109]: RespExBench：从用户行为到响应体验评估

    RespExBench: From User Behavior to Response Experience Evaluation

    [https://arxiv.org/abs/2612.44511](https://arxiv.org/abs/2612.44511)

    该论文提出RespExBench，一个基于中文在线交互的响应体验评估基准，通过场景自适应理想状态、14项可执行评分标准和超8万条专家偏好对，将响应体验评估与偏好对齐和强化学习训练连接起来。

    

    大型语言模型的评估主要衡量正确性和任务完成度，而对用户体验其响应的方式覆盖有限。然而在日常部署中，响应体验直接影响阅读效率、用户信任和长期留存。我们提出了RespExBench（响应体验基准），一个基于中文在线交互的响应体验基准，涵盖呈现方式、内容组织、交互策略和情感响应四个方面。通过场景内行为分析、在线并排（SBS）成对确认以及专家修订，我们定义了场景自适应的参考理想状态和14项可执行的评分标准。为了将这些标准与整体偏好对齐和强化学习相连接，93位专业标注员在六周内产出了超过80,000条原始偏好对，用于构建生成响应基准、留出的评估器测试集以及训练数据。

    arXiv:2612.44511v1 Announce Type: new  Abstract: Evaluations of large language models primarily measure correctness and task completion, with limited coverage of how users experience their responses. In everyday deployment, however, response experience directly shapes reading efficiency, user trust, and long-term retention. We introduce RespExBench (Response Experience Benchmark), a benchmark for response experience grounded in Chinese-language online interactions across presentation, content organization, interaction strategy, and affective response. Through within-scenario behavioral analysis, online side-by-side (SBS) pairwise confirmation, and expert revision, we define a scenario-adaptive reference ideal state and 14 executable rubric criteria. To connect these criteria to holistic preference alignment and RL, 93 expert annotators produced over 80,000 raw preference pairs over six weeks to build a generated-response benchmark, held-out evaluator test sets, and training data for St
    
[^110]: HyperCLOVA X Omni：面向真实世界服务的有益且可靠智能体编排

    HyperCLOVA X Omni: Orchestrating Helpful and Reliable Agents for Real-World Services

    [https://arxiv.org/abs/2612.43893](https://arxiv.org/abs/2612.43893)

    HyperCLOVA X Omni 是一个实用、低成本且可控的多模态智能体模型，仅凭截图即可在 24 个真实运行的韩国网站上完成 88.3% 的任务，成本仅为最佳商业模型的约二十分之一，并在多数韩文视觉语言、文本和工具使用基准上领先同类开源模型。

    

    我们提出 HyperCLOVA X Omni，这是一个为在真实服务中充当智能体而构建的多模态模型。它接收文本、图像、视频和音频作为输入，并以文本和工具调用进行响应，其设计目标是实用、经济且可控。在 K-OnlineWebArena（我们在 24 个真实运行的韩国网站上建立的包含 692 个任务的内部基准测试）上，它仅凭截图即可完成 88.3% 的任务，与我们对比的最佳商业 API 模型相差不到 3.9 个百分点。得益于其混合专家语言模型架构以及使用屏幕画面而非页面文本的做法，在 GPU 租用价格下，它完成单个任务的成本仅为 0.46 美分，是六个对比模型中最低的，约为最佳模型成本的二十分之一。在与同级别的开源模型对比中，它在八个韩文视觉语言基准中的七个、四个韩文文本基准中的三个以及十个工具使用基准中的六个上取得最高分。在他人共享的服务上运行的智能体还必须遵守其运营者设定的界限。我们的配套基准测试表明，策略在……（原文摘要在此处截断）

    arXiv:2612.43893v1 Announce Type: cross  Abstract: We present HyperCLOVA X Omni, a multimodal model built to work as an agent on real services. It takes text, images, video, and audio and responds with text and tool calls, and it is designed to be useful, affordable, and controllable. On K-OnlineWebArena, our internal benchmark of 692 tasks on 24 live Korean websites, it completes 88.3% from screenshots alone, within 3.9 points of the best commercial API model we compare. Its mixture-of-experts language model and its use of the screen instead of the page text keep one task at 0.46 US cents at the GPU rental price, the lowest of six models and about one twentieth of the best model's cost. Against open models of a similar class, it scores highest on seven of eight Korean vision-language, three of four Korean text, and six of ten tool-use benchmarks. An agent on services that other people share must also keep to the line its operator sets. Our companion benchmark shows that a policy in th
    
[^111]: 面向企业文档的俄语模型后训练：实验、技能迁移及与 T-Pro 2.0 的对比

    Post-Training a Russian-Language Model for Corporate Documents: Experiments, Skill Transfer, and a Comparison with T-Pro 2.0

    [https://arxiv.org/abs/2612.43270](https://arxiv.org/abs/2612.43270)

    该研究通过对 Qwen3-32B 进行两阶段后训练，构建了面向俄语企业文档处理的模型 Globus，其在15项应用指标上全面超越了 T-Pro 2.0，并强调了基于内部验证集选模与语料库重建对效果提升的关键作用。

    

    arXiv:2612.43270v1 公告类型：new 摘要：在两个月的时间里，我们对 Qwen3-32B 进行了适配，使其能够处理俄语企业文档。在10月的训练中，教师模型与学生模型输出分布之间的 Kullback-Leibler (KL) 散度从第50步到第17,235步下降了57%。在同一时期，LegalBench-RU 上的平均得分和 MultiQ 上的 F₁ 分数均有所下降。11月，我们重建了语料库，并开始基于内部验证集上的表现来选择模型。我们在包含823个任务的最终测试中，将 Globus 与其他三个模型进行了对比。在682个公开任务和128个内部任务上，Globus 在全部15项应用指标上都优于 T-Pro 2.0。在 LIBRA Mini 上，Globus 在100个任务中取得了92个精确匹配，而 T-Pro 为75个。在 DocBench 上，Globus 的全规则 F₁ 为69.04%，T-Pro 为43.83%。在 LegalBench-RU 上，两者的平均得分分别为59.01%和55.70%。在各次对比共用的13个 Ru Arena Hard 提示上，评审模型有10次选择了 T-Pro……

    arXiv:2612.43270v1 Announce Type: new  Abstract: Over two months, we adapted Qwen3-32B to work with Russian-language corporate documents. In the October training run, the Kullback-Leibler (KL) divergence between the output distributions of the teacher and student fell by 57% from step 50 to step 17,235. Over the same period, the mean score on LegalBench-RU and $F_1$ on MultiQ both declined. In November, we rebuilt the corpus and began selecting models based on performance on an internal validation set. We compared Globus with three other models on a final test of 823 tasks. Across 682 public and 128 internal tasks, Globus outperformed T-Pro 2.0 on all 15 applied metrics. On LIBRA Mini, Globus achieved 92 exact matches out of 100, compared with 75 for T-Pro. On DocBench, full-rule $F_1$ was 69.04% for Globus and 43.83% for T-Pro. On LegalBench-RU, their mean scores were 59.01% and 55.70%, respectively. On the 13 Ru Arena Hard prompts shared across comparisons, the judge chose T-Pro 10 t
    
[^112]: 基于教学知识规划的题库级问题生成统一框架

    A Unified Framework for Bank-Level Question Generation via Pedagogical Knowledge Planning

    [https://arxiv.org/abs/2612.42781](https://arxiv.org/abs/2612.42781)

    该论文提出D2QB统一框架，通过模拟专家工作流程——将教学需求转化为个性化教学原则、构建教学知识图谱并采用重要性-相关性-多样性（IRD）选择机制进行智能知识规划——实现跨学科、可扩展的个性化题库生成。

    

    大规模个性化学习的兴起增加了对既可扩展又个性化的题库的需求。然而，现有的自动生成方法在题库级知识规划方面仍显不足，导致知识分配不佳、个性化程度有限，以及跨学科和不同题库规模下的可扩展性较弱。在这项工作中，我们提出了D2QB（Document-to-Question Bank，文档到题库），一个面向跨学科个性化题库生成的统一框架。D2QB通过模拟专家工作流程，首先将教学需求转化为个性化教学原则；然后构建带有重要性和相关性标注的教学知识图谱，并引入重要性-相关性-多样性（IRD）选择机制以实现智能知识规划；最后，一种带有精炼机制的记忆引导问题设计策略在生成过程中保持问题的多样性和正确性……

    arXiv:2612.42781v1 Announce Type: cross  Abstract: The rise of large-scale personalized learning has increased the need for question banks that are both scalable and personalized. However, existing automatic generation methods still fall short in bank-level knowledge planning, leading to poor knowledge allocation, limited personalization, and weak scalability across disciplines and bank sizes. In this work, we propose D2QB (Document-to-Question Bank), a unified framework for personalized question bank generation across diverse disciplines. D2QB simulates expert workflows by first transforming pedagogical requirements into personalized instructional principles. Then, it constructs a Pedagogical Knowledge Graph with importance and relevance annotations and introduces an Importance-Relevance-Diversity (IRD) selection mechanism for intelligent knowledge planning. Finally, a memory-guided question design strategy with a refinement mechanism preserves question diversity and correctness durin
    
[^113]: 数百倍的能耗换得更少的定理：计算形而上学中的LLM证明器与自动定理证明器的对比

    Hundreds of Times the Energy for Fewer Theorems: LLM Provers vs. Automated Theorem Provers in Computational Metaphysics

    [https://arxiv.org/abs/2612.42654](https://arxiv.org/abs/2612.42654)

    该论文以哥德尔本体论论证的计算形而上学形式化为基准，首次在远离Mathlib的高阶模态推理任务上系统对比LLM证明器与自动定理证明器，发现ATP以低数百倍的能耗证明了更多定理（235个对比最佳LLM的177个），且没有任何定理是仅能由LLM证明的。

    

    大语言模型如今能够在Lean 4中证明竞赛数学题目，并以机器校验的证明解决了开放问题，这些工作建立在Mathlib的词汇体系之上，其成本（如果有所报告的话）以美元计价。我们探究这类模型在远离Mathlib的领域中表现如何，以及一个证明在能耗方面的代价几何。基准测试是计算形而上学：源自对哥德尔本体论论证之机器校验分析的294个定理和45个非定理，这些简短问题的难点在于高阶模态推理，每个问题都在Isabelle/HOL、Lean 4以及高阶自动定理证明器（ATP）中拥有并行的形式化，且每个LLM证明均经内核校验。第二个不相关的任务族包含288个任务——HOL在HOL中的深层嵌入——作为对照组。八个开放权重模型合计证明了294个定理中的193个，其中最佳者证明了177个；ATP证明了235个，Isabelle的Sledgehammer证明了229个。在我们的运行中，没有任何定理是仅由模型证明的：那四个由模型……（原文摘要在此处被截断）

    arXiv:2612.42654v1 Announce Type: cross  Abstract: Large language models now prove competition mathematics in Lean 4 and have settled open problems with machine-checked proofs, in the vocabulary of Mathlib and at a cost reported in dollars, if at all. We ask how such models perform far from Mathlib, and what a proof costs in energy. The benchmark is computational metaphysics: 294 theorems and 45 non-theorems from a machine-checked analysis of G\"odel's ontological argument, short problems whose difficulty lies in higher-order modal reasoning, each in parallel formalisations for Isabelle/HOL, Lean 4 and higher-order automated theorem provers (ATPs), every LLM proof checked by a kernel. A second, unrelated family of 288 tasks, a deep embedding of HOL in HOL, serves as a control. Eight open-weight models together prove 193 of the 294 theorems, the best of them 177; the ATPs prove 235 and Isabelle's Sledgehammer 229. No theorem is proved only by a model in our runs: the four that a model r
    
[^114]: 大语言模型与形式文法

    LLMs and Formal Grammar

    [https://arxiv.org/abs/2612.42512](https://arxiv.org/abs/2612.42512)

    该论文提出“理解语言 vs. 随机鹦鹉”是虚假二分法，主张LLM外部表现为有限自动机、内部实现上下文无关文法（CFG）的有界解析器，并从复杂性理论界限、形式学习理论、旋转位置编码的机制性解释及行为实验四条独立证据线索加以论证。

    

    大语言模型（LLM）是真正理解了语言，还是仅仅是“随机鹦鹉”？我们认为这是一个虚假的二分法。从外部来看，LLM的词元生成过程可以被忠实地描述为一个有限自动机；而在内部，我们认为Transformer最好被理解为实现了上下文无关文法（CFG）的有界解析器。我们通过汇集四条方法论上相互独立的证据线索来论证这一立场：带链式思维与不带链式思维的Transformer的复杂性理论界限、针对CFG及多个CFG的形式学习理论、通过旋转位置编码对CFG解析过程的机制性解释，以及关于Transformer对MCFG可识别语言泛化能力有限的行为实验结果——尽管后者尚非决定性证据。随后，我们勾勒了该假说所定义的研究计划：即假说刻意保持沉默的每一个方面——语义与语用的计算（摘要在此处截断）……

    arXiv:2612.42512v1 Announce Type: new  Abstract: Do large language models (LLMs) genuinely understand language, or are they merely stochastic parrots? We take the position that this is a false dichotomy. Externally, the token-generation process of an LLM is faithfully described as a finite automaton; internally, we argue, the Transformer is best understood as implementing a bounded parser for context-free grammars (CFGs). We defend this position by drawing together four methodologically independent lines of evidence: complexity-theoretic bounds on Transformers with and without Chain-of-Thought, formal learning theory for CFGs and multiple CFGs, a mechanistic account of CFG parsing via Rotary Position Embedding, and behavioral results---although not conclusive---on the limited generalization of Transformers to MCFG-recognizable languages. We then sketch the research program that the hypothesis defines: each aspect on which it is deliberately silent---the semantic and pragmatic computati
    
[^115]: COVER-DDI：基于覆盖度分层的LLM药物-药物相互作用验证评估

    COVER-DDI: A Coverage-Stratified Evaluation of LLM-Based Drug-Drug Interaction Verification

    [https://arxiv.org/abs/2612.40359](https://arxiv.org/abs/2612.40359)

    该论文提出COVER-DDI基准，通过按知识图谱覆盖度分层评估基于大语言模型的药物相互作用验证，揭示总体评分混淆了模型判别能力与覆盖度相关的标签先验，并强调需将预测与弃答策略分开评估。

    

    知识图谱日益成为基于大语言模型（LLM）的药物-药物相互作用（DDI）验证的基础，然而关系的缺失既可能表示不存在相互作用，也可能表示证据缺失。我们提出COVER-DDI，这是一个经过标签审核的931对基准数据集，涵盖四种DrugBank覆盖度区间，用于评估十种方法和五个大语言模型的预测与弃答能力。仅依靠覆盖度区间信息的简单规则在留出集上即可达到MCC 0.543，这表明总体评分将模型的判别能力与依赖覆盖度的标签先验混为一谈。直接记录可以提高已记录相互作用的召回率，而已知实体/缺失关系的案例在所测试的干预措施下仍然困难。在没有直接记录的情况下，覆盖度感知探针通过选择更简单的案例来降低已答风险，而非提升在共享案例上的预测表现。我们报告了覆盖度与标签先验、区间内判别能力与先验基线、已答案例与弃答即错误的评分，以及在共享案例和匹配覆盖度条件下的比较结果。

    arXiv:2612.40359v1 Announce Type: new  Abstract: Knowledge graphs (KGs) increasingly ground LLM-based drug-drug interaction (DDI) verification, yet a missing relation may indicate no interaction or missing evidence. We propose COVER-DDI, a label-audited 931-pair benchmark spanning four DrugBank coverage regimes, to evaluate prediction and abstention across ten methods and five LLMs. A regime-only rule reaches held-out MCC 0.543, showing that aggregate scores mix discrimination with coverage-dependent label priors. Direct records raise recall of documented interactions, while known-entity/missing-relation cases remain difficult under the tested interventions. Without direct records, the coverage-aware probe lowers answered risk by selecting easier cases rather than improving predictions on shared cases. We report coverage and label priors, within-regime discrimination and prior baselines, answered-case and abstention-as-error scores, and comparisons on shared cases and at matched covera
    
[^116]: 基于真实人类行为特征的用户动态：用于评估与训练工具调用智能体

    Human-Grounded User Dynamics for Evaluating and Training Tool-Calling Agents

    [https://arxiv.org/abs/2612.36176](https://arxiv.org/abs/2612.36176)

    本文基于真实人机对话形式化了六维用户交互状态，将动态用户模拟与轮次级评估统一，发现加入用户动态后智能体任务成功率下降7.97–14.95个百分点，且轮次级评估揭示了仅看最终结果会掩盖大量中间失败的“任务成功假象”。

    

    现有的工具调用基准测试使用大语言模型模拟器来评估智能体，这些模拟器将用户行为同质化为始终配合的对话，并主要依据最终结果进行评判。然而在实践中，真实用户会在对话中提出疑虑、暂缓批准、修改约束条件并要求验证。智能体在这些变化下性能会急剧下降，因此同质化的模拟器掩盖了真实的失败。以往的非协作型基准测试仅测试用户的固定特质（如不耐烦），而无法建模用户在多轮对话中的动态反应。同时，仅凭最终结果进行评判会遗漏降低交互质量的中间环节失败。基于真实的人机对话数据，我们形式化了一个六维用户交互状态，将动态用户模拟与轮次级评估统一起来。在 τ³-bench 中加入七种固定目标的用户动态后，五个智能体的任务成功率下降了 7.97 至 14.95 个百分点。轮次级评估揭示了一种“任务成功的假象”：71.0–91.8% 的……

    arXiv:2612.36176v1 Announce Type: new  Abstract: Tool-calling benchmarks evaluate agents with LLM simulators that homogenize user behavior into uniformly cooperative dialogues and judge mainly by final outcomes. In practice, real users raise concerns, withhold approval, revise constraints, and request verification during dialogue. Agents degrade sharply under these shifts, so homogenized simulators mask real failures. Prior non-collaborative benchmarks test only fixed traits such as impatience rather than modeling how users react across turns. Meanwhile, final outcomes alone miss intermediate failures that degrade interaction quality. Grounded in real human-agent conversations, we formalize a six-dimensional user interaction state unifying dynamic user simulation and turn-level evaluation. Adding seven fixed-goal user dynamics to $\tau^3$-bench reduces task success across five agents by 7.97-14.95 percentage points. Turn-level evaluation exposes an illusion of task success: 71.0-91.8% 
    
[^117]: DG-HCA：面向生成式推荐的双粒度层次化信用分配

    DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation

    [https://arxiv.org/abs/2612.34367](https://arxiv.org/abs/2612.34367)

    提出 DG-HCA 双粒度层次化信用分配框架，通过在推理轨迹和 SID 动作两个层面分别分配信用，解决了生成式推荐中序列级强化学习粗粒度监督导致的信用信号冲突问题。

    

    带有显式推理的生成式推荐通常依赖于序列级强化学习，其中单一的结果级优势会被广播到一次采样展开中的所有 token。然而，对于层次化的语义 ID（SID），这种粗粒度的监督可能引发相互冲突的信用信号：错误的后缀决策可能因正向优势而被强化，而正确的前缀决策却可能因负向优势而被抑制。为了解决这一问题，我们提出了 DG-HCA，一个面向基于推理的生成式推荐的双粒度层次化信用分配框架。DG-HCA 将策略优化建立在约束束搜索的检索反馈之上，并在两个互补的粒度上分解信用。在推理轨迹层面，排名驱动的推理信用根据轨迹的检索质量对其进行评估；在 SID 动作层面，目标路径 SID 信用执行相对信用分配……

    arXiv:2612.34367v1 Announce Type: cross  Abstract: Generative recommendation with explicit reasoning typically relies on sequence-level reinforcement learning, where a single outcome-level advantage is broadcast to all tokens in a rollout. However, for hierarchical Semantic IDs (SIDs), such coarse-grained supervision can induce conflicting credit signals: incorrect suffix decisions may be reinforced by positive advantages, while correct prefix decisions may be suppressed by negative ones. To address this issue, we propose \textbf{DG-HCA}, a Dual-Granularity Hierarchical Credit Assignment framework for reasoning-based generative recommendation. DG-HCA grounds policy optimization in retrieval feedback from Constrained Beam Search and decomposes credit at two complementary granularities. At the reasoning-trajectory level, Ranking-Driven Reasoning Credit evaluates trajectories according to their retrieval quality. At the SID-action level, Target-Path SID Credit performs relative credit ass
    
[^118]: 回归根源？基于基础学习者词汇重新思考多语言大语言模型

    Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary

    [https://arxiv.org/abs/2612.33806](https://arxiv.org/abs/2612.33806)

    该论文构建了覆盖105种语言、惠及全球约86.2%非英语人口的基础学习者词汇词典LexCore，据此诊断出多语言大模型分词器对基础词汇的系统性割裂问题，并提出LIFT方法加以干预改进。

    

    多语言大语言模型日益服务于跨语言的用户，然而其分词器却割裂了词汇核心——即学习者最先接触且最为依赖的那些词汇。我们提出了一种以人为中心、基于教学原则的视角，通过LexCore将大语言模型词汇与语言学习者词汇联系起来。LexCore是一个涵盖105种语言的基础学习者词汇词典，覆盖全球约86.2%的非英语使用人口。利用LexCore，我们对多语言大语言模型进行了从诊断到干预的全面研究。在涵盖53种语言和10种分词器的实验中，我们发现分词器会割裂大多数基础学习者词汇，且在不同资源水平、文字系统和语系之间存在系统性差异。在双语检索任务中，词汇定位能力随目标词所需子词片段数量的增加而退化，这在低资源语言中尤为明显，由此引出了加性嵌入组合的思路。基于这些发现，我们提出了LIFT，……

    arXiv:2612.33806v1 Announce Type: cross  Abstract: Multilingual large language models increasingly serve users across languages, yet their tokenizers fragment the lexical core: the words learners encounter first and rely on most. We introduce a human-centered and pedagogically grounded perspective connecting LLM vocabulary to language learner vocabulary through LexCore, a 105-language foundational learner-vocabulary lexicon covering approximately 86.2% of the world's non-English-speaking population. Using LexCore, we study multilingual LLMs from diagnosis to intervention. Across 53 languages and 10 tokenizers, we show that tokenizers fragment most foundational learner vocabulary, with systematic disparities across resource levels, scripts, and language families. In bilingual retrieval, lexical grounding degrades as target words require more subword pieces, especially for lower-resource languages, motivating additive embedding composition. Building on these findings, we introduce LIFT, 
    
[^119]: LiveAct：一个轻量级的智能体全双工语音到语音框架

    LiveAct: A Lightweight Agentic Full-Duplex Speech-to-Speech Framework

    [https://arxiv.org/abs/2612.32383](https://arxiv.org/abs/2612.32383)

    LiveAct是一个轻量级智能体全双工语音框架，通过将话轮控制与异步工具执行解耦，仅用1,082小时语音数据就实现了秒级即时全双工对话与长时程工具调用的结合。

    

    端到端全双工语音模型持续处理输入音频并自主决定何时聆听与说话，相比基于轮次的级联系统实现了更自然的交互。然而，全双工对话要求秒级即时响应，而智能体任务则需要长时程推理、模式绑定以及可变延迟的工具执行。现有方法要么将工具嵌入单一庞大的声学模型中，在面对口语中的不流畅表达时扩展性差；要么需要用数万小时的监督微调和昂贵的强化学习来训练协作式架构。我们提出LiveAct，一个轻量级的智能体全双工框架，它将话轮控制与异步工具执行解耦，且仅使用1,082小时的语音数据。LiveAct结合了极简的1秒时钟委托接口、两阶段抗干扰感知训练策略，以及带有可选因果语音识别组的非阻塞执行框架。

    arXiv:2612.32383v1 Announce Type: new  Abstract: End-to-end full-duplex speech models continuously process incoming audio and autonomously decide when to listen and speak, enabling more natural interaction than turn-based cascades. However, full-duplex dialogue demands second-level immediacy, whereas agentic tasks require long-horizon reasoning, schema binding, and variable-latency tool execution. Existing approaches either embed tools inside monolithic acoustic models, which scales poorly under spoken disfluency, or train collaborative architectures with tens of thousands of hours of supervised fine-tuning and costly reinforcement learning. We propose LiveAct, a lightweight agentic full-duplex framework that decouples floor control from asynchronous tool execution while utilizing only 1,082 hours of speech. LiveAct combines a minimalist 1s-clock delegation interface, a two-stage distractor-aware training strategy, and a non-blocking harness with optional causal speech recognition grou
    
[^120]: 通过引导式探索将障碍锻造为推理

    Forging Obstacles into Reasoning via Guided Exploration

    [https://arxiv.org/abs/2612.27975](https://arxiv.org/abs/2612.27975)

    该论文提出FORGE，一种自引导强化学习范式，让策略将自身失败尝试中的僵局转化为中间子问题并据此重试原题，从而在全错组上恢复GRPO丢失的学习信号。

    

    组相对策略优化（GRPO）在所有尝试全部错误的组上会失去学习信号，因为每次尝试都获得相同的奖励。然而，在我们审计的失败前缀中，有89.1%包含了足够的数学进展，足以识别出一个具体的中间子问题。基于这一发现，我们提出了FORGE（Forging Obstacles into Reasoning via Guided Exploration，通过引导式探索将障碍锻造为推理），这是一种自引导的强化学习范式，其中单个策略利用自身失败的尝试，在全错问题上恢复学习信号。该策略在无法获取参考解答或目标答案的情况下，将失败尝试中的僵局转化为中间问题，然后利用这些问题重新尝试求解原始问题。由于多次尝试可能指向同一个子问题，在为求解器训练选择组时，语义选择机制会优先考虑彼此不同的子问题，而非重复的表述。当对照原始问题进行验证时……

    arXiv:2612.27975v1 Announce Type: new  Abstract: Group Relative Policy Optimization (GRPO) loses its learning signal on all-incorrect groups be- cause every attempt receives the same reward. Yet 89.1% of the failed prefixes we audited contain enough mathematical progress to identify a concrete intermediate subproblem. Building on this finding, we propose FORGE (Forging Obstacles into Reasoning via Guided Exploration), a self-guided reinforcement learning paradigm in which a single policy uses its own failed attempts to recover a learning signal on all-incorrect problems. The policy turns the impasses in its failed attempts into intermediate questions without access to reference solutions or target answers, then uses those questions to reattempt the original problem. Because several attempts can point to the same sub- problem, semantic selection gives distinct subproblems priority over repeated formulations when choosing groups for solver training. When verification against the original
    
[^121]: 当键量化破坏RoPE平移不变性时的可预测输出谐波

    Predictable Output Harmonics When Key Quantization Breaks RoPE Shift Invariance

    [https://arxiv.org/abs/2612.27635](https://arxiv.org/abs/2612.27635)

    本文揭示键量化会以由量化器对称性（而非位宽）决定的、数学上可预测的方式破坏RoPE的平移不变性，在语言模型logits中产生迁移、相位与抵消均可预测的结构化谐波，并在8个模型、48种实验条件下获得97.9%的验证一致率。

    

    旋转位置编码在精确算术下使注意力对全局位置平移保持不变。我们证明，键量化能够以一种数学上可预测的方式破坏这种不变性，从而在语言模型的logits中产生结构化谐波。我们推导出由量化器对称性（而非位宽）主导的谱选择规则，据此可以预测谐波的迁移、相位演化以及选择性抵消。我们在八个语言模型上检验了这些预测，涵盖四个模型家族、0.6B至7B的参数规模以及四种输入域。在探索性的六模型实验中（这些实验转录自其原始曲线仍在审计中的阶段性总结），前两个谐波在全部48个实验条件下均遵循两个预测的迁移方向，在前六个谐波阶次上的总体一致率达到97.9%（282/288）。受控干预实验证明了谐波的可控性以及非线性生成……（原文摘要在此处截断）

    arXiv:2612.27635v1 Announce Type: new  Abstract: Rotary position embeddings (RoPE) make attention invariant to global position shifts in exact arithmetic. We show that key quantization can break this invariance in a mathematically predictable manner, producing structured harmonics in language model logits. We derive spectral selection rules governed by quantizer symmetry rather than bit width, enabling predictions of harmonic migration, phase evolution, and selective cancellation.   We investigate these predictions across eight language models spanning four model families, 0.6B to 7B parameters, and four input domains. In exploratory six-model experiments, transcribed from stage summaries whose raw curves are still being audited, the first two harmonics follow both predicted migration directions under all 48 experimental conditions, with 97.9% (282/288) agreement across the first six harmonic orders.   Controlled interventions demonstrate harmonic controllability and nonlinear generati
    
[^122]: 为什么语言模型会放弃有利可图的协调合作？

    Why Do Language Models Walk Away from Profitable Coordination?

    [https://arxiv.org/abs/2612.20286](https://arxiv.org/abs/2612.20286)

    该论文发现语言模型在概率未言明且存在小额确定收益的协调博弈中会集体弃权并损失数倍收益，其根源并非对伙伴的不信任，而是对让步连接词等话语线索所承载的前语言犹豫信号的敏感性。

    

    在人类惯例和经典的雄鹿狩猎困境中，当结果概率未被言明、且触手可及处存在一个适度但确定的退路时，群体往往会放弃互利合作。经过指令微调的语言模型也陷入了同样的陷阱。在五个开放权重模型家族中，在五个概率未公开的概念选项旁放置一笔小额固定收益，会引发集体退出：四个家族在75.83%至99.17%的试验中选择弃权，损失了四倍的协调收益。战略性不信任并非其成因。词语对齐的最小对比对实验表明，在概率被明确说明时，模型对伙伴毫无迟疑；即使引出的匹配信念支持参与博弈，未言明的概率仍会导致单独退出或因伙伴退出而加剧的退缩。在话语层面，一个单独的让步连接词就能将完全相同的收益算术翻转为弃权，而剩余的参与者则默认遵循首次提及的顺序。注意力层将这种前语言层面的犹豫写入正交化的……

    arXiv:2612.20286v1 Announce Type: new  Abstract: In human conventions and classic stag-hunt dilemmas, groups often forfeit mutually profitable cooperation whenever outcome probabilities stay unspoken and a modest sure fallback sits within reach. Instruction-tuned language models fall into the same trap. Across five open-weight model families, placing a small fixed payout beside five concept choices with undisclosed odds triggers collective withdrawal: four families abstain on 75.83%--99.17% of trials and forfeit fourfold coordination gains. Strategic distrust misses the cause. Word-aligned minimal pairs show zero partner reluctance under stated odds; unspoken probabilities drive solitary or partner-compounded retreat even when elicited match beliefs favor entry. In discourse, a single concessive connective overturns identical payoff arithmetic into abstention, and remaining entrants default to first-mention order. Attention layers write this pre-verbal hesitation into an orthogonalized
    
[^123]: CAMEL框架：一个用于扩展智能体系统和应用的综合框架

    CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications

    [https://arxiv.org/abs/2612.18082](https://arxiv.org/abs/2612.18082)

    CAMEL是一个基于可进化性、可扩展性、有状态性和代码即提示四大核心原则的多智能体框架，旨在通过规模化探索智能体的规模定律，并在30多个基准测试中验证了其通用性和有效性。

    

    尽管关于多智能体系统的研究已经展示了它们处理日益复杂任务的潜力，我们旨在提供一个研究基础设施，用于发现智能体的规模定律——我们假设这些定律源于智能体数量、环境和进化的规模化扩展。基于这一目标，我们提出了CAMEL，一个建立在四大核心原则之上的多智能体框架：可进化性、可扩展性、有状态性和代码即提示。它提供了一套即插即用的模块化组件，其接口同时为自主编码智能体和人类开发者而设计。我们在多个领域的30多个基准测试和应用上对该框架进行了实证评估，展示了其通用性和有效性。CAMEL以Apache-2.0许可证开源，已获得超过18,000颗星标和2,200次分支。

    arXiv:2612.18082v1 Announce Type: cross  Abstract: While research on multi-agent systems has shown their potential to handle increasingly complex tasks, we aim to provide a research infrastructure for finding the scaling laws of agents, which we hypothesize emerge from scaling the number of agents, environments, and evolution. Guided by this, we propose CAMEL, a multi-agent framework built on four core principles: evolvability, scalability, statefulness, and code-as-prompt. It provides a suite of plug-and-play modular components, with interfaces designed for both autonomous coding agents and human developers. We empirically evaluate the framework on 30+ benchmarks and applications across several domains, demonstrating its generality and effectiveness. CAMEL is open-sourced under the Apache-2.0 license and has received over 18,000 stars and 2,200 forks.
    
[^124]: 因人而异：面向大语言模型智能体的记忆转换路由

    Different Strokes for Different Folks: Memory Transformation Routing for LLM Agents

    [https://arxiv.org/abs/2612.10320](https://arxiv.org/abs/2612.10320)

    该论文发现不同的记忆转换方式对不同查询具有互补优势且无一始终最优，据此提出记忆感知路由器 MemRx，为每个查询动态选择最合适的原始或转换后记忆视图。

    

    长期记忆使语言智能体能够在有限的上下文窗口之外保留信息。现有系统通常通过整合、增强或关系结构化等方式对交互历史进行转换，并在所有查询中应用固定的转换方式。我们证明这些转换具有互补的优势：每一种转换都能改善部分查询，同时损害其他查询的表现，没有任何单一转换能够始终占据主导地位。这一发现促使我们提出 MemRx，一种记忆感知路由器，可为每个查询在原始记忆视图与转换后的记忆视图之间进行选择。然而，仅基于查询和答案级别的监督进行路由是不够的：查询本身无法揭示相关证据在记忆中的组织方式，而答案评分则忽视了证据质量，并且可能对措辞敏感。MemRx 通过两个组件来解决这些局限性。探针条件路由将查询表示与从记忆中提取的状态信号相结合…

    arXiv:2612.10320v1 Announce Type: cross  Abstract: Long-term memory enables language agents to retain information beyond a bounded context window. Existing systems typically transform interaction histories through consolidation, augmentation, or relational structuring, applying a fixed transformation across queries. We show that these transformations offer complementary benefits: each improves some queries while degrading others, and no single transformation consistently dominates. This finding motivates MemRx, a memory-aware router that selects among raw and transformed memory views for each query. However, routing based solely on the query and answer-level supervision is insufficient: the query does not reveal how relevant evidence is organized in memory, while answer scores overlook evidence quality and can be sensitive to wording. MemRx addresses these limitations through two components. Probe-Conditioned Routing (PCR) combines query representations with memory-state signals extrac
    
[^125]: LifeTrail：基于长周期真实生活轨迹的多模态记忆、个性化与主动式助手基准测试

    LifeTrail: Benchmarking Multimodal Memory, Personalization, and Proactive Assistance over Long-Horizon Real-World Life Traces

    [https://arxiv.org/abs/2612.09085](https://arxiv.org/abs/2612.09085)

    该论文基于150多名用户长达三个月收集的超过18万条真实多模态生活记录（LifeAtlas数据集），构建了包含1,300多道题目、覆盖个性化、记忆、主动式助手和多模态定位四大能力共16个任务的LifeTrail基准，首次在长周期真实生活数据上系统评估个人AI助手。

    

    个人AI助手必须将用户的日常体验与其偏好、不断变化的情况以及即时需求联系起来。现有的基准测试基于聊天记录、合成用户画像或短录音来评估个性化助手，而非基于数月的真实世界体验。我们收集了LifeAtlas数据集，包含来自150多名用户长达三个月、超过18万条多模态生活记录，涵盖照片、音频转录文本、位置信息和助手聊天内容。在此基础上，我们构建了LifeTrail基准，包含超过1,300道多选题，涵盖四大能力下的16个任务：个性化、记忆、主动式助手和多模态定位。一个智能体（agentic）流水线将人工编写的种子问题扩展为有真实依据的问题，且每个基准问题都经过跨模型验证和人工审核。我们使用三种回答模型对记忆系统和检索方法进行了评估。能够整合……（原文摘要在此处截断）

    arXiv:2612.09085v1 Announce Type: new  Abstract: Personal AI assistants must connect a user's everyday experience with their preferences, evolving circumstances, and immediate needs. Existing benchmarks evaluate personalized assistants on chat histories, synthetic profiles, or short recordings rather than on months of real-world experience. We collect LifeAtlas, a dataset of more than 180k multimodal life records, including photos, audio transcripts, locations, and assistant chats, from more than 150 users over up to three months. On top of it, we build LifeTrail, a benchmark of over 1,300 multiple-choice questions spanning 16 tasks in four capabilities: personalization, memory, proactive assistance, and multimodal grounding. An agentic pipeline expands human-written seed questions into grounded questions, and every benchmark question passes cross-model validation and human review. We evaluate memory systems and retrieval methods with three answer models. Memory systems that consolidat
    
[^126]: 自回归到块扩散的迁移需要它的锚点

    Autoregressive-to-Block-Diffusion Transfer Needs Its Anchor

    [https://arxiv.org/abs/2612.07364](https://arxiv.org/abs/2612.07364)

    论文揭示了自回归模型迁移到块扩散模型时因首个词元注意力锚点丢失而产生的结构性失效，并提出 ReAnchor 方法——通过让首个去噪块中的一个词元仅关注自身来充当锚点——从而恢复注意力模式，并在全部六项评估上超越标准块扩散模型。

    

    块扩散语言模型近来已成为一种有前景的并行语言生成范式，它无需固定的逐词生成顺序。在本文中，我们识别并刻画了将预训练自回归（AR）检查点迁移到块扩散模型时的一种结构性失效模式。当标准块扩散让第一个词元关注其所在块中的其余词元、而非仅关注自身时，这种失效便会发生：后续词元虽然仍能关注第一个词元，但它们的注意力不再集中于该词元。我们提出了一种简单而有效的解决方案 ReAnchor，它使第一个去噪块中的一个词元仅关注自身，同时保持块扩散注意力掩码的所有其他行不变，从而提供一个单例锚点槽位。我们证明 ReAnchor 在适配前恢复了对第一个词元的大部分注意力，并在持续训练过程中保持这一恢复的注意力模式，且在全部六项评估上得分均高于标准块扩散模型。

    arXiv:2612.07364v1 Announce Type: new  Abstract: Block-diffusion (BD) language models have recently emerged as a promising paradigm for parallel language generation without a fixed token-by-token order. In this paper, we identify and characterize a structural failure mode in transferring pretrained autoregressive (AR) checkpoints to BD models. This failure arises when standard BD lets the first token attend to the rest of its block instead of only to itself: later tokens can still attend to the first token, but their attention no longer concentrates there. We propose a simple yet effective solution, ReAnchor, that makes one token in the first denoising block attend only to itself while leaving all other rows of the BD attention mask unchanged, thereby supplying a singleton-anchor slot. We show that ReAnchor restores much of the attention to the first token before adaptation, maintains the recovered pattern through continued training, and scores higher than standard BD on all six evalua
    
[^127]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^128]: DataSmith：借助外部工具合成多语言指令微调数据

    DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools

    [https://arxiv.org/abs/2612.04691](https://arxiv.org/abs/2612.04691)

    DataSmith将多语言指令微调数据生成转化为工具增强式研究过程，让教师模型借助网络访问、语言学知识库和专家系统等外部工具先调研再生成SFT数据，在11种语言上的实验证明其优于传统的合成数据流水线。

    

    合成数据生成是为多语言语言模型（LM）获取监督微调（SFT）数据的常用方法，通常通过提示教师语言模型围绕各种主题和用户指令来生成数据。然而，这种方法完全依赖于教师模型自身的知识，而这些知识对于低资源语言来说往往稀疏或不可靠，从而导致数据质量低下、学生模型表现不佳。我们提出了DataSmith，一个将多语言数据生成视为工具增强式研究的框架：给定一个种子提示，我们引导教师语言模型借助工具进行调研，然后再生成SFT数据。我们将语言模型的调研建立在多语言数据集构建中长期使用的工具之上：网络访问、语言学知识库和专家系统。我们在11种语言上的实验表明，基于DataSmith输出训练的模型在下游文化知识、常识等任务上优于经典的合成数据流水线。

    arXiv:2612.04691v1 Announce Type: new  Abstract: Synthetic data generation is a common approach for obtaining supervised finetuning (SFT) data for multilingual language models (LMs). It typically involves prompting a teacher LM to generate data across a variety of topics and user instructions. However, this approach depends entirely on the teacher's own knowledge, which is sparse or unreliable for less-resourced languages, leading to low-quality data and underperforming student models. We introduce DataSmith, a framework that treats multilingual data generation as tool-augmented research: given a seed prompt, we instruct a teacher LM to research with tools, and then generate SFT data. We ground the LM's research in tools long used in multilingual dataset creation: web access, linguistic knowledge bases, and expert systems. Our experiments across 11 languages show that models trained on DataSmith's output outperform a classic synthetic data pipeline on downstream cultural knowledge, com
    
[^129]: 面向大语言模型的模型内在推理电路蒸馏

    Distilling Model-Inherent Reasoning Circuit for Large Language Models

    [https://arxiv.org/abs/2612.03091](https://arxiv.org/abs/2612.03091)

    提出推理电路蒸馏方法，通过识别教师与学生模型内在的Transformer推理电路并对齐其衰减引发的logit变化，显式迁移教师模型的推理能力，克服了传统知识蒸馏仅匹配输出分布而忽略内部推理机制的缺陷。

    

    知识蒸馏通过教师模型与学生模型输出分布的对齐，被广泛用于压缩大语言模型。然而，仅进行输出匹配无法显式刻画反映教师模型推理能力的内部计算过程，而直接对齐配对Transformer组件的表示又有可能破坏学生模型固有的推理模式。为解决这些局限性，我们提出了模型内在推理电路蒸馏。RCD将模型内在的推理模式刻画为由Transformer边构成的关键电路，并利用带积分梯度的边归因修补方法为每个模型分别识别出相应电路。随后，为迁移教师的推理能力，RCD通过匹配电路衰减所引起的logit变化，来对齐两个电路的预测效果。在理论上，我们建立了保证……

    arXiv:2612.03091v1 Announce Type: new  Abstract: Knowledge Distillation (KD) is widely adopted to compress Large Language Models (LLMs) by aligning the output distributions of teacher model and student model. However, output matching alone does not explicitly characterize the internal computations reflecting the teacher's reasoning capability, and directly aligning the representations of paired Transformer components risks disrupting the student's intrinsic reasoning pattern. To address these limitations, we propose model-inherent Reasoning Circuit Distillation (RCD). RCD characterizes model-inherent reasoning patterns as critical circuits formed by Transformer edges, with a separate circuit identified for each model using Edge Attribution Patching with Integrated Gradients. Subsequently, to transfer the teacher's reasoning capability, RCD aligns the predictive effects of both circuits by matching the logit variations induced by circuit attenuation. Theoretically, we establish guarante
    
[^130]: 旋转并不足够：先序循环与大语言模型阅读者和评判者的顺序平均设计

    Rotation Is Not Enough: Precedence Cycles and the Design of Order Averaging for LLM Readers and Judges

    [https://arxiv.org/abs/2611.40896](https://arxiv.org/abs/2611.40896)

    本文从对称群谱分析的角度精确刻画了顺序平均方法的盲区，证明仅靠循环轮换无法消除“先序循环”这类顺序效应，而审计恰好检测不到同一盲区，并提出反转封闭、邻接平衡的设计（如Williams平方）作为解决方案。

    

    回答多项选择题或评判候选回复的语言模型会因选项顺序的重新排列而改变其输出。标准的补救方法是对列表的循环轮换取预测平均，而标准的审计方法则是在同样的轮换上测量不一致程度。我们证明，这两者对一个特定的顺序效应家族是完全盲目的。先序循环取决于各选项出现的环形朝向，它在任何轮换下都得以保留：轮换使每个项经过每一个位置，却从不反转这种朝向。我们给出了对称群上顺序平均的精确谱刻画：每一种子群-陪集设计都会留下一个可计算的盲区，其期望Brier超额恰等于该盲区内的顺序能量，而基于同一批顺序的审计恰好只能看到其余部分（补集）。反转封闭、邻接平衡的terrace设计（如Williams平方）能够消除所有先序循环，但在K为偶数时需要以牺牲轮换性为代价。

    arXiv:2611.40896v1 Announce Type: cross  Abstract: Language models that answer multiple-choice questions or judge candidate responses change their outputs when the options are reordered. The standard remedy averages predictions over cyclic rotations of the list, and the standard audit measures disagreement across those same rotations. We show that both are blind to one family of order effects. Precedence cycles, which depend on the circular orientation in which items appear, survive every rotation: rotation moves each item through every slot but never reverses that orientation. We give an exact spectral account of order averaging on the symmetric group. Every subgroup-coset design leaves a computable blind spot, its expected Brier excess equals the order energy inside that blind spot, and an audit on the same orders sees exactly the complement. Reversal-closed, adjacency-balanced terrace designs such as Williams squares remove every precedence cycle at the cost of rotation for even $K$
    
[^131]: MOLDCAST：基于单一内积的矛盾检索

    MOLDCAST: Contradiction Retrieval with a Single Inner Product

    [https://arxiv.org/abs/2611.38271](https://arxiv.org/abs/2611.38271)

    MOLDCAST通过单一内积即可计算矛盾检测得分，使标准向量索引能直接在大规模语料库上执行矛盾检索，同时揭示了现有基准的捷径问题并构建了基于维基百科修订记录的新基准。

    

    矛盾检索是一项要求系统在大规模语料库中找出与输入查询陈述相矛盾的段落的任务。以往研究认为余弦相似度无法表达这种关系。我们提出了MOLDCAST，一个矛盾检测器，其得分仅为单一内积，因此任何标准向量索引都能将其应用于整个语料库。MOLDCAST通过学习到的槽位来描述每个段落，其设计理念是：当两个段落在它们共同承诺的槽位上取值不同时，二者便产生冲突。在标准基准测试中，MOLDCAST的表现与当前最先进的方法SparseCL相当，且索引规模缩小了40%。然而，我们发现这些基准测试在很大程度上仅凭段落本身即可解答。为此，我们基于真实的维基百科修订记录构建了一个新基准，消除了这一捷径。在该新基准上，MOLDCAST将矛盾段落排在混淆段落之上的频率是SparseCL的三倍。分析表明，其取值充当了……的指纹（原文在此处截断）。

    arXiv:2611.38271v1 Announce Type: new  Abstract: Contradiction retrieval is a task that asks a system to find, in a large corpus, the passages that contradict an input query statement. Past work has argued that cosine similarity cannot express this relation. We present MOLDCAST, a contradiction detector whose score is a single inner product, so that any standard vector index can apply it to a whole corpus. MOLDCAST describes each passage by learned slots, designed so that two passages clash when their values differ in slots to which both commit. On the standard benchmarks, MOLDCAST performs on par with SparseCL, the current method, with a 40% smaller index. However, we find that these benchmarks can largely be solved from the passage alone. We therefore build a new benchmark from real Wikipedia revisions that removes this shortcut. On it, MOLDCAST ranks contradictions above their confounders three times as often as SparseCL. An analysis shows that its values act as fingerprints of the 
    
[^132]: ThinkMorph-SSL：利用前置任务扩展交错式多模态推理

    ThinkMorph-SSL: Scaling Interleaved Multimodal Reasoning with Pretext Tasks

    [https://arxiv.org/abs/2611.32183](https://arxiv.org/abs/2611.32183)

    ThinkMorph-SSL 提出一种两阶段自监督训练方案，将图像上色、去噪等视觉前置任务转化为无需指令的交错式多模态推理轨迹，让图像本身充当监督信号，从而在相同指令微调预算下超越仅靠指令微调的模型。

    

    人们不仅用文字，也用图像进行推理。交错式多模态推理让模型能够以类似的方式解决问题：通过生成中间图像，并将其用于指导后续推理。训练具备这种能力的模型通常依赖于针对特定任务的示范数据，而这些数据难以收集。我们提出了 ThinkMorph-SSL，这是一种两阶段训练方案，它将图像本身作为监督信号的来源。第一阶段为前置推理，将视觉前置任务（如图像上色和去噪）转换为无需指令的交错式推理轨迹：模型先描述一张受损或经过变换的图像，再生成恢复或规范化后的图像，并对结果进行解读。第二阶段则使用自动构建的示范数据进行问题驱动的指令微调。在相同的指令微调预算下，经过前置推理训练的模型优于仅使用指令微调训练的模型。完整的训练方案实现了……（原文摘要在此处截断）

    arXiv:2611.32183v1 Announce Type: cross  Abstract: People reason with pictures as well as words. Interleaved multimodal reasoning gives models a similar way to solve problems by creating intermediate images and using them to guide further reasoning. Training models with this ability usually relies on task-specific demonstrations, which are difficult to collect. We introduce ThinkMorph-SSL, a two-stage training recipe that uses images themselves as a source of supervision. The first stage, pretext reasoning, converts visual pretext tasks, such as image colorization and denoising, into instruction-free interleaved traces. Models describe a corrupted or transformed image, generate a restored or canonical image, and interpret the result. The second stage uses automatically constructed demonstrations for question-driven instruction tuning. At the same instruction-tuning budget, models trained with pretext reasoning outperform those trained with instruction tuning alone. The full recipe impr
    
[^133]: ContextFact：面向长期对话智能体的上下文事实记忆

    ContextFact: Remembering Facts in Context for Long-Term Conversational Agents

    [https://arxiv.org/abs/2611.29155](https://arxiv.org/abs/2611.29155)

    提出ContextFact方法，通过在记忆构建阶段保留事实的局部上下文并分离组织跨会话证据，改进长期对话智能体的事实记忆与证据检索效果。

    

    基于大语言模型构建的智能体必须在与用户的多次重复交互中保持连续性。然而，长期对话中的事实分散在各个对话轮次和会话之间，使得难以检索到带有足够上下文的正确证据。因此，此类对话的记忆系统必须在保存事实的同时保留其上下文，并使证据能够被有选择地访问。我们首先研究了记忆构建方式与检索单元边界如何影响问题的可回答性和证据的可访问性。通过阅读整个记忆库，我们发现存在仅靠检索选择无法弥补的缺口，这表明在记忆构建过程中必须保留部分上下文。在相同的唯一轮次预算下，相邻轮次分组能够提升证据的可访问性，而更宽的窗口并不能持续带来帮助。这促使我们将事实特定的上下文保留在局部，同时将跨会话的证据分开组织。我们提出了ContextFact，它将保留上下文的事实记忆（与跨会话证据组织相链接）……

    arXiv:2611.29155v1 Announce Type: cross  Abstract: Agents built on large language models must maintain continuity across repeated interactions with users. However, long-term conversations scatter facts across turns and sessions, making it difficult to retrieve the right evidence with enough context. Memory for such conversations must therefore preserve facts with their context while keeping evidence selectively accessible. We first study how memory construction and retrieval-unit boundaries affect answerability and evidence access. Reading the entire memory bank reveals gaps that cannot be resolved by retrieval selection alone, showing that some context must be preserved during memory construction. Adjacent-turn grouping improves evidence access at matched unique-turn budgets, while wider windows do not consistently help. This motivates keeping fact-specific context local while organizing cross-session evidence separately. We propose ContextFact, which links context-preserving fact mem
    
[^134]: PaMuk-Bench：一个面向视觉-语言任务的平行多语言多任务基准

    PaMuk-Bench: A Parallel Multilingual Multitask Benchmark for Vision-Language Tasks

    [https://arxiv.org/abs/2611.27521](https://arxiv.org/abs/2611.27521)

    本文提出了PaMuk-Bench，一个包含超过10K条平行翻译提示（涵盖阿拉伯语、丹麦语、法语、印地语、意大利语和罗马尼亚语六种语言）的多语言多任务视觉-语言基准，用于系统评估视觉-语言模型在低资源语言上跨多种任务的表现。

    

    尽管视觉-语言模型（VLM）目前在英语等被广泛研究的语言上取得了显著成果，但由于缺乏标注数据集，它们在某些低资源语言上表现出显著的性能下降。为此，我们提出了PaMuk-Bench，一个新颖的面向视觉-语言任务的平行多语言多任务基准。我们的基准包含一组超过10K条精选的英文提示，这些提示被翻译成六种语言：阿拉伯语、丹麦语、法语、印地语、意大利语、罗马尼亚语。通过半自动过程获得的平行翻译，以及配套的生成和检索图像，使得能够在广泛的任务上对VLM进行对比性开发和评估，这些任务包括：文本到图像生成、图像描述生成、基于内容的图像检索、图像生成难度估计、图像检索难度估计。我们通过实验证明，零样本英语和多语言预训练……

    arXiv:2611.27521v1 Announce Type: cross  Abstract: While vision-language models (VLMs) currently obtain notable results for highly-studied languages, e.g. English, they exhibit significant performance drops in certain low-resource languages, especially due to the lack of annotated datasets. To this end, we propose PaMuk-Bench, a novel parallel multilingual multitask benchmark for vision-language tasks. Our benchmark includes a set of over 10K curated English prompts that are translated into six languages: Arabic, Danish, French, Hindi, Italian, Romanian. Parallel translations, which are obtained via a semi-automatic process, along with accompanying generated and retrieved images enable the comparative development and evaluation of VLMs across a wide range of tasks: text-to-image generation, image captioning, content-based image retrieval, image generation difficulty estimation, image retrieval difficulty estimation. We empirically show that zero-shot English and multilingual pre-traine
    
[^135]: 来自SO(3)的有限子群：C₂引出Holant二分定理

    From a finite subgroup of $SO(3)$:$C_2$ leads to a Holant dichotomy

    [https://arxiv.org/abs/2611.24236](https://arxiv.org/abs/2611.24236)

    该论文提出二元签名矩阵的射影等价类可自然嵌入SO(3)的有限子群这一代数视角，据此将C₂情形划分为正规与各向同性两类，并综合运用gadget构造、分解、插值与实数化技术，证明了复值偶数元Holant框架下的复杂性二分定理。

    

    计数复杂性在Holant框架中已通过复杂性二分定理得到广泛研究。尽管在各种受限设置下已取得实质性进展，但在没有辅助一元签名的复值偶数元一般情形下，该问题仍基本悬而未决。本文研究了该研究计划中的一个基本情形，即二元签名诱导出满足 M(B(𝓕)) ≅ C₂ 的群结构。我们观察到二元签名矩阵的射影等价类自然地嵌入到SO(3)的有限子群中，为结构分类提供了一个代数视角。本文进一步识别出C₂情形下两个根本不同的模式，即正规情形和各向同性情形，并分别分析了它们的复杂性行为。结合gadget构造、分解技术、插值论证，以及一种将……转换为实数的实数化方法

    arXiv:2611.24236v1 Announce Type: cross  Abstract: Counting complexity within the Holant framework has been extensively studied through complexity dichotomy theorems. While substantial progress has been achieved for various restricted settings, the general complex-valued even-arity case without auxiliary unary signatures remains largely open. This paper studies a fundamental case in this program where the binary signatures induce a group structure satisfying \(M(B(\mathcal{F}))\cong C_2\). It is observed that projective equivalence classes of binary signature matrices naturally embed into finite subgroups of \(SO(3)\), providing an algebraic viewpoint for structural classification. This paper further identifies two fundamentally different regimes for the \(C_2\) case, namely the normal and isotropic cases, and analyzes their complexity behavior separately.   Combining gadget constructions, decomposition techniques, interpolation arguments, and a realnumberization approach that transfor
    
[^136]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^137]: 面向高效免训练稀疏注意力的粗粒度语义块

    Coarse Semantic Blocks for Efficient Training-Free Sparse Attention

    [https://arxiv.org/abs/2611.04313](https://arxiv.org/abs/2611.04313)

    该论文提出了一种免训练的稀疏注意力方法，通过将键聚类为大粒度语义块并对选块相同的查询进行分组处理，在长上下文任务上同时实现了预填充与解码阶段的加速和准确率提升。

    

    我们提出了一种免训练的稀疏注意力方法，该方法通过构建针对特定提示的键索引来加速预填充和解码两个阶段。该方法将键聚类成大型语义块，把来自非连续位置的token分到同一组中。每个查询位置通过为块的质心打分来选择语义块，并关注其中原始的键和值。选择相同块的查询会被一起处理，因此即使每个查询选择各自的块，预填充仍然保持高效。大块使得质心评分和这种分组处理的成本很低，因此每个查询能够在相同时间内关注更多的token。由此，在长上下文任务上，具有更大token预算的大块可以比具有较小预算的小块既更快又更准确。我们在一块NVIDIA H200上评估了两个混合架构大语言模型Qwen3.5-4B和35B-A3B。在计入构建和使用索引的开销后，整个模型的实际运行时间相比稠密注意力获得了加速（原文摘要此处截断）。

    arXiv:2611.04313v2 Announce Type: replace-cross  Abstract: We introduce a training-free sparse attention method that builds a prompt-specific key index to accelerate both prefill and decoding. The method clusters the keys into large semantic blocks that group tokens from noncontiguous positions. Each query position selects blocks by scoring their centroids and attends to the original keys and values within them. Queries that select the same block are processed together, so prefill stays fast even though each query chooses its own blocks. Large blocks make centroid scoring and this grouped processing cheap, so each query can attend to more tokens in the same time. Larger blocks with a larger token budget can thus be both faster and more accurate on long-context tasks than smaller blocks with a smaller budget. We evaluate two hybrid LLMs, Qwen3.5-4B and 35B-A3B, on one NVIDIA H200. Including the cost of building and using the index, whole-model wall-clock speedups over dense attention ar
    
[^138]: ConstraintMatch：通过受限区域证据选择实现组合式图文匹配

    ConstraintMatch: Compositional Image-Text Matching through Constrained Regional Evidence Selection

    [https://arxiv.org/abs/2611.00784](https://arxiv.org/abs/2611.00784)

    ConstraintMatch是一种免训练的推理方法，通过比较实体内共享区域与独立区域选择之间的分数差距，将实体级区域一致性转化为显式匹配代价，从而修正图文匹配中属性-实体绑定错误的问题。

    

    局部图文匹配能够为单个概念找到强有力的证据，却容易偏向属性-实体绑定错误的描述文本。我们提出ConstraintMatch，这是一种免训练的推理方法，将实体级的区域一致性转化为显式的匹配代价。在同一个冻结的条件-区域相似度矩阵上，该方法将每个类别和属性各自独立选择的裁剪区域，与每个实体内部共享的裁剪区域选择进行比较。两者之间的差距量化了放松共享区域约束所带来的分数优势。来自同一图像的空间参照通过在联合平移实体属性图的同时保持类别证据固定，来校准这一差距。逐实体的截断处理防止了残差之间的相互抵消，缩放后的平均代价从全局相似度中扣除。ConstraintMatch使用池化嵌入，且空间校准无需额外的编码器调用。

    arXiv:2611.00784v1 Announce Type: cross  Abstract: Local image--text matching can find strong evidence for individual concepts yet favor captions with incorrect attribute--entity bindings. We introduce ConstraintMatch, a training-free inference method that turns entity-level regional consistency into an explicit matching cost. On the same frozen condition--region similarity matrix, it compares independent crop selection for each category and attribute with a shared crop choice within each entity. Their gap quantifies the score advantage obtained by relaxing the shared-region constraint. Spatial references from the same image calibrate this gap by keeping category evidence fixed while jointly shifting an entity's attribute maps. Per-entity clipping prevents cancellation across residuals, and the scaled mean cost is subtracted from global similarity. ConstraintMatch uses pooled embeddings, and spatial calibration requires no additional encoder calls. With parameters fixed per backbone ac
    
[^139]: 自进化推理器：通过策略内在的探索与利用实现持续优化

    Self-Evolution Reasoner: Continuous Optimization via Policy-Intrinsic Exploration and Exploitation

    [https://arxiv.org/abs/2610.34137](https://arxiv.org/abs/2610.34137)

    提出自进化策略优化（SEPO）框架，利用标签从策略自身引出正确推理以实现引导性探索和分布内利用，克服RLVR与自监督蒸馏方法固有的探索瓶颈，从而驱动大语言模型推理能力的持续自我进化。

    

    可验证奖励的强化学习（RLVR）使大型语言模型（LLM）能够持续自我提升其推理能力。与RLVR的标量奖励相比，近期的自监督在策略蒸馏方法利用了更密集的监督信号。然而，这两种范式都存在探索瓶颈，当策略无法采样到有效解时，难以摆脱局部最优。依赖外部演示虽然可以绕过这一问题，但其离策略的本质阻碍了真正的自我提升，且分布不匹配的推理无法被充分利用。在本工作中，我们提出了自进化策略优化（SEPO），这是一个通过引导性探索和分布内利用来驱动推理能力持续进化的框架。具体而言，SEPO利用标签从策略自身引出正确的推理，释放其探索潜力。通过将当前策略作……（摘要在此处截断）

    arXiv:2610.34137v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) enables large language models (LLMs) to continuously self-improve their reasoning capabilities. Compared to RLVR's scalar rewards, recent self-supervised on-policy distillation methods leverage denser supervision signals. However, both paradigms suffer from exploration bottlenecks, struggling to escape local optima when the policy fails to sample valid solutions. Relying on external demonstrations can bypass this issue; however, the off-policy nature hinders genuine self-improvement and the mismatched-distribution reasoning can not be fully exploited. In this work, we propose Self-Evolution Policy Optimization (SEPO), a framework that drives continuous reasoning capability evolution via guided exploration and in-distribution exploitation. Specifically, SEPO utilizes labels to elicit correct reasoning from the policy, unlocking the exploration potential. By treating current policy co
    
[^140]: TRIAD：面向多模态大语言模型的全模态歧义基准测试

    TRIAD: Benchmarking Omni-Modal Ambiguity in Multimodal Large Language Models

    [https://arxiv.org/abs/2610.30841](https://arxiv.org/abs/2610.30841)

    提出了TRIAD——一个全模态歧义消解基准，通过精心构建的文本-图像-音频三元组（只有三者齐全才有唯一答案）测试多模态大语言模型的跨模态歧义消解能力，并揭示现有全模态系统的条目级性能无法等同于真正的歧义消解能力。

    

    歧义是自然交流的核心特征：一个句子、图像或声音在未考虑其他渠道的证据之前可能仍是欠明确的。然而，当前的多模态基准大多测试对已经确定输入的感知、识别或推理能力，尚不清楚全模态大语言模型能否消解分布于文本、视觉和音频中的歧义。我们提出了TRIAD，一个用于全模态歧义消解的基准。每个条目由一个文本-图像-音频三元组以及一个问题和一组答案选项组成，其构建方式确保完整的三元组能够确定唯一答案，而移除任何一个模态都会使一致选项的集合变得不唯一。TRIAD包含86个场景组中的327条人工编写的查询，覆盖三种模态下的18个歧义类别。对14个全模态系统的评估表明，强大的条目级性能并不能转化为真正的跨模态歧义消解能力。

    arXiv:2610.30841v1 Announce Type: new  Abstract: Ambiguity is a central feature of natural communication: a sentence, image, or sound may remain underspecified until evidence from the other channels is considered. Yet current multimodal benchmarks mostly test perception, recognition, or reasoning over already determinate inputs, leaving unclear whether omni-modal large language models can resolve ambiguity distributed across text, vision, and audio. We introduce TRIAD, a benchmark for omni-modal ambiguity resolution. Each item is a text--image--audio triplet paired with a question and a set of answer options, and is constructed so that the full triplet determines a unique answer while removing any one modality makes the set of consistent options non-unique. TRIAD contains $327$ hand-written queries in $86$ scene groups and covers $18$ ambiguity categories across the three modalities. Evaluating $14$ omni-modal systems reveals that strong item-level performance does not translate into r
    
[^141]: Stable Signer V3：4D可变形图元泼溅是手语生成所需的全部

    Stable Signer V3: 4D Deformable Primitive Splatting Is All You Need for Sign Language Production

    [https://arxiv.org/abs/2610.24926](https://arxiv.org/abs/2610.24926)

    Stable Signer V3基于4D可变形图元泼溅技术，通过共享面部图元泼溅、测试时身体图元泼溅和隧穿超分辨率三项创新，显著提升了手语虚拟形象的表情丰富度、身体变形准确性和高分辨率细节保真度。

    

    我们提出了Stable Signer V3，一个基于4D可变形图元泼溅（4D Deformable Primitive Splatting）构建的交互式高分辨率手语虚拟形象系统。它解决了现有虚拟形象的三个局限性：面部表情受限、身份特定的身体变形不准确、以及精细外观细节的丢失。共享面部图元泼溅（Shared Face Primitive Splatting）增加了可迁移的超二次曲面图元，以实现更丰富的表情控制；测试时身体图元泼溅（Test-Time Body Primitive Splatting）学习一种身份特定的虚拟肌肉层，以实现更逼真的运动；测试时隧穿超分辨率（Test-Time Tunneling Super-Resolution）使用TunnelingNet恢复身份特定的高分辨率细节。这两个测试时模块均针对每个手语者身份仅优化一次；之后推理完全基于存储的身份参数运行。它们共同将面部几何误差降低了71.4%，在十个身份上将身体边界误差降低了35.1%，并在留出评估中将高分辨率RGB重建误差降低了24.2%。

    arXiv:2610.24926v2 Announce Type: replace-cross  Abstract: We present Stable Signer V3, an interactive high-resolution sign language avatar system built on 4D Deformable Primitive Splatting. It addresses three limitations of existing avatars: restricted facial expression, inaccurate identity-specific body deformation, and loss of fine appearance details. Shared Face Primitive Splatting adds transferable superquadric primitives for richer expression control; Test-Time Body Primitive Splatting learns an identity-specific virtual muscle layer for more faithful motion; and Test-Time Tunneling Super-Resolution uses TunnelingNet to recover identity-specific high-resolution details. Both test-time modules are optimized once per signer identity; inference then runs entirely from the stored identity parameters. Together, they reduce facial geometry error by 71.4%, body-boundary error by 35.1% across ten identities, and high-resolution RGB reconstruction error by 24.2% on held-out evaluations, w
    
[^142]: OR-License：将大语言模型智能体作为真实世界运筹学从业者进行评估

    OR-License: Evaluating LLM Agents as Real-World Operations Research Practitioners

    [https://arxiv.org/abs/2610.24087](https://arxiv.org/abs/2610.24087)

    该论文提出了首个端到端基准OR-License，利用来自真实付费运筹学项目的31个实例（涵盖10个工业场景）评估LLM智能体能否直接从原始客户材料交付专家级运筹学解决方案，并引入ORSim客户模拟器研究智能体的信息获取能力。

    

    大语言模型（LLM）智能体能否直接从原始客户材料出发，无需专家预先重新表述，就交付专家级的运筹学（OR）解决方案？现有的运筹学基准通常从自包含的描述或预定义的优化任务开始，未能充分体现将原始商业材料转化为经专业验证的解决方案这一环节。我们提出了OR-License，这是一个端到端基准，包含来自总金额达368万美元的付费运筹学项目中、横跨10个工业场景的31个实例。经过去标识化处理，该基准保留了原始需求、输入数据、交付物格式和信息边界。为研究信息获取能力，我们引入了ORSim，这是一个受控的客户模拟器，它只披露业务事实而不提供运筹学专业知识。隐藏式评估会检查解决方案的可行性，并将其目标质量与基准构建之前已被客户接受的原始专家解决方案进行比较。

    arXiv:2610.24087v2 Announce Type: replace-cross  Abstract: Can large language model (LLM) agents deliver expert-level operations research (OR) solutions directly from original client materials, without prior expert reformulation? Existing OR benchmarks typically begin with self-contained descriptions or predefined optimization tasks, underrepresenting the translation of original business materials into professionally validated solutions. We introduce OR-License, an end-to-end benchmark of 31 instances across 10 industrial scenarios from paid OR engagements totaling USD 3.68 million. It preserves original requirements, input data, deliverable formats, and information boundaries after de-identification. To study information acquisition, we introduce ORSim, a controlled client simulator that discloses business facts without supplying OR expertise. Hidden evaluation checks feasibility and compares objective quality against original expert solutions accepted by clients before benchmark cons
    
[^143]: 字面锁定：测试语言如何改变类型化决策模型对孟加拉语习语的字面吸引

    Literal Lock-In: How Test Language Shifts Literal Attraction in Typed Decision Models on Bengali Idioms

    [https://arxiv.org/abs/2610.22526](https://arxiv.org/abs/2610.22526)

    该论文发现，将字面义释义混入选项列表会强烈吸引各类非生成式决策模型（占其剩余孟加拉语错误的65%至96%），且这种“字面锁定”效应在孟加拉语中比英语强1.9至6.4倍，表明此类失败主要取决于测试语言而非模型能力。

    

    决策模型，即对调用方提供的选项输出概率且不生成任何文本的非生成式评分器，正日益被部署为路由器、分类器和安全护栏。由于它们不生成任何内容，推理依据和思维链等方法并不适用。我们通过对三个模型（一个编码器评分器、一个解码器评分器和一个闭源API）的输入进行干预来审计它们，使用的是专家标注的孟加拉语习语，每个习语都带有黄金比喻义释义和黄金字面义释义。将习语自身的字面义释义放入选项列表中，会把每个选项的输出都拉向它，占每个选项剩余孟加拉语错误的65%至96%。在共享的同一项目集上构建的模型-语言矩阵揭示了这种现象在多大程度上取决于测试语言：在相同的配对条目上，每个模型在孟加拉语中被字面义捕获的程度是英语中的1.9至6.4倍，商业模型表面上的抵抗性其实是其测试语言的属性，而模型能力并不能预测这种失败的排序。校准性能退化（摘要在此处被截断）。

    arXiv:2610.22526v1 Announce Type: new  Abstract: Decision models, non-generative scorers that report a probability over caller-supplied options and emit no text, are increasingly deployed as routers, classifiers and guardrails. Because they generate nothing, rationales and chain-of-thought do not apply. We audit three: an encoder scorer, a decoder scorer and a closed API, entirely through interventions on their input, using expert-annotated Bengali idioms carrying a gold figurative and a gold literal gloss. Dropping an idiom's own literal gloss into the option list draws every arm toward it, taking 65% to 96% of each arm's remaining Bengali errors. A model-by-language matrix over one shared item set shows how far this depends on the test language: every arm is 1.9 to 6.4 times more captured in Bengali than in English on the same paired entries, the commercial model's apparent resistance is a property of its test language, and capability does not order the failure. Calibration degrades 
    
[^144]: 通过强化学习学习感知到行动的规则以实现心智理论推理

    Learning Perception to Action Rules through Reinforcement Learning for Theory-of-Mind Reasoning

    [https://arxiv.org/abs/2610.19796](https://arxiv.org/abs/2610.19796)

    本文提出利用GRPO强化学习让模型学习显式的“感知到行动”规则来改进大语言模型的心智理论推理，其效果超越提示、监督微调和思维推理方法，且所生成的规则可作为可迁移知识提升其他模型（如GPT-4o-mini）的性能。

    

    在心智理论推理中，大语言模型可能能够正确推断智能体的心理状态，但在预测或判断智能体的后续行动时却未能利用这一推断。在本工作中，我们研究通过规则显式地连接感知、信念与行动是否能改进心智理论推理。我们生成简洁的“如果-那么”规则来表达感知与行动之间的关系，并使用群体相对策略优化（GRPO）在四个心智理论基准上训练Qwen2.5和Llama3模型。带规则生成的GRPO优于提示方法、监督微调和思维推理。此外，由较大模型（参数量不低于30亿）生成的规则提供了可迁移的知识，能够提升GPT-4o-mini的下游性能。这些发现表明，显式规则有助于模型弥合心智理论推理中的推理鸿沟，并支持跨模型的知识迁移。

    arXiv:2610.19796v1 Announce Type: cross  Abstract: In Theory-of-Mind (ToM) reasoning, large language models may correctly infer the agent's mental state but fail to use that inference when predicting or judging the agent's subsequent actions. In this work, we investigate whether explicitly connecting perception, belief, and action with rules improves ToM reasoning. We generate concise \textit{if--then} rules that express relations between perception to action and use Group Relative Policy Optimization (GRPO) to train Qwen2.5 and Llama3 models across four ToM benchmarks. GRPO with rule generation outperforms prompting, supervised fine-tuning, and think reasoning. Moreover, rules generated by larger models ($\geq$3B) provide transferable knowledge that improves downstream performance of GPT-4o-mini. These findings suggest that explicit rules help models bridge the reasoning gap in ToM and support knowledge transfer across models.
    
[^145]: 无需学习弃答的强效且可控的大语言模型弃答方法

    Strong yet Controllable LLM Abstention without Learning to Abstain

    [https://arxiv.org/abs/2610.16318](https://arxiv.org/abs/2610.16318)

    论文通过分解弃答的风险发现弃答训练的优势主要来自更强的回答能力而非区分能力，据此提出TAPS方法：只需标准后训练加上现成置信度估计器进行事后选择，即可达到与弃答训练相当的性能，同时保持覆盖率可控。

    

    大语言模型（LLM）可以通过对其可能答错的问题进行弃答来减少幻觉。弃答既可以在模型外部实现（选择性回答），即使用置信度阈值来控制回答率（覆盖率），也可以在模型内部学习（弃答训练），后者性能可能更好，但一旦训练完成，覆盖率便被固定。为了比较这两种方法，我们在匹配二者覆盖率的前提下，将风险（错误率）分解为回答能力和区分能力，即模型回答问题的能力以及准确进行弃答的能力。这一分解表明，弃答训练之所以表现更好，主要是因为其回答能力更强：在使用强置信度估计器的情况下，两者的区分能力几乎相当。这启发我们提出了“先训练准确性，再事后选择”（Train for Accuracy, then Post-hoc Select，TAPS）方法，这是一种模块化方法，能够保持覆盖率可控，只需标准的后训练和一个现成的置信度估计器，并且可以受益……（原文摘要到此截断）

    arXiv:2610.16318v2 Announce Type: replace  Abstract: Large language models (LLMs) can reduce hallucination by abstaining from questions they would likely get wrong. Abstention can be implemented outside the model (selective answering) using a confidence threshold that controls the answer rate (coverage), or learned inside it (abstention training), which can perform better but fixes coverage once trained. To compare the two, we match their coverage and decompose risk (error rate) into answering ability and distinguishing ability, i.e., how well the model answers and how accurately it abstains, respectively. The decomposition shows that abstention training performs better mainly by answering better: with strong confidence estimators, the two have nearly equal distinguishing ability. This motivates Train for Accuracy, then Post-hoc Select (TAPS), a modular approach that keeps coverage controllable, needs only standard post-training and an off-the-shelf confidence estimator, and benefits f
    
[^146]: 分层连续扩散语言模型

    Hierarchical Continuous Diffusion Language Models

    [https://arxiv.org/abs/2610.02193](https://arxiv.org/abs/2610.02193)

    提出分层连续扩散语言模型HC-DLM，在单一去噪过程中将离散词元生成与连续潜在轨迹耦合，训练目标源自词元似然的变分界，同时克服了离散扩散模型并行解码时独立性采样瓶颈以及连续扩散模型与有效词元配置脱节的问题。

    

    离散扩散语言模型为需要双向推理和全局约束满足的任务提供了一种极具吸引力的自回归生成替代方案。然而，它们存在一个共同的结构性瓶颈：在并行解码时，每个词元都是从其边缘分布中独立采样的，切断了同时解码的词元之间的统计依赖关系。连续扩散语言模型通过对共享的连续状态进行去噪来避免这一问题，但其去噪器只能看到该连续状态，因此在最终解码之前，没有任何机制将其与有效的词元配置关联起来。为了解决这一问题，我们提出了分层连续扩散语言模型（HC-DLM），它在单一的、有原则的去噪过程中将离散词元生成与连续潜在轨迹耦合在一起，其训练目标由词元似然的变分界推导而来。与近期将连续上下文附加到自包含方法上的做法不同……（摘要原文在此处被截断）

    arXiv:2610.02193v1 Announce Type: cross  Abstract: Discrete diffusion language models offer a compelling alternative to autoregressive generation for tasks demanding bidirectional reasoning and global constraint satisfaction. Yet they share a structural bottleneck: when decoding in parallel, each token is sampled independently from its marginal, severing the statistical dependencies among the tokens decoded together. Continuous diffusion language models avoid this by denoising a shared continuous state, but their denoiser sees only that state, so nothing ties it to a valid token configuration until it is finally decoded. To address this, we propose Hierarchical Continuous Diffusion Language Models (HC-DLM), which couple discrete token generation with a continuous latent trajectory in a single, principled denoising process, whose training objective is derived from a variational bound on the token likelihood. In contrast to recent methods that attach continuous context to a self-containe
    
[^147]: 超越理想化通信：面向误解与用户意图演化的交互式意图对齐基准测试

    Beyond Oracle Communication: Benchmarking Interactive Intent Alignment Under Miscommunication and Evolving User Intent

    [https://arxiv.org/abs/2609.38604](https://arxiv.org/abs/2609.38604)

    该论文提出了“交互式意图对齐”这一新任务设定，并构建了Drift-Bench++基准和GRIP评估协议，用于评测LLM智能体在用户沟通不完美、意图静默漂移且耐心有限等现实条件下恢复并持续追踪用户意图的能力。

    

    现代LLM智能体越来越多地通过与用户进行交互式、长程的多次交流来完成复杂任务，而现有基准测试通常假设用户总能准确且充分地传达一个固定意图。然而，这种“理想化通信（oracle communication）”假设在实践中很少成立：用户可能会错误表达、改变目标，甚至失去耐心。我们将这一任务设定定义为“交互式意图对齐”（Interactive Intent Alignment），即智能体必须在不完美通信和目标不断演化的情况下，恢复并持续追踪用户当前的真实意图。为研究该设定，我们提出了Drift-Bench++，一个具有原则性的基准构建流程，可生成经过验证的可执行任务，并带受控的意图错位与意图漂移；同时配备了一套交互协议，其特点包括有限耐心、多样化的模拟用户，以及“静默的、由交互触发的意图转变”。我们进一步开发了GRIP，一个全面的评估协议，涵盖任务落地、用户……（原文摘要在此处截断）

    arXiv:2609.38604v1 Announce Type: cross  Abstract: Modern LLM agents increasingly tackle complex tasks through interactive, long-horizon exchanges with users, while existing benchmarks generally assume that users always accurately and sufficiently communicate a fixed intent. However, this oracle communication assumption rarely holds in practice: users may miscommunicate, change their goals, and run out of patience. We define this task setting as Interactive Intent Alignment, where agents must recover and continuously track the user's current intent despite imperfect communication and evolving goals. To study this setting, we introduce Drift-Bench++, a principled benchmark construction pipeline for verified executable tasks with controlled misalignment and intent shifts, along with an interaction protocol featuring finite patience, diverse simulated users, and silent interaction-conditioned shifts. We further develop GRIP, a comprehensive evaluation protocol covering task grounding, use
    
[^148]: Flash-dLLM：面向快速、内存高效扩散大语言模型的IO感知KV缓存与并行解码

    Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs

    [https://arxiv.org/abs/2609.26796](https://arxiv.org/abs/2609.26796)

    Flash-dLLM是一个无需训练的扩散大语言模型推理加速框架，它将GPU内存I/O识别为主要瓶颈，通过I/O感知的融合KV缓存内核减少冗余内存移动，并结合并行解码机制实现快速且内存高效的推理。

    

    扩散大语言模型近来作为一种有前景的自回归大语言模型替代方案而兴起，它能够实现非自回归的文本生成。然而，其实际部署仍然受到低效推理的限制，这主要是由于缺乏有效的键值缓存和可扩展的并行解码机制。现有的加速方法通常孤立地研究KV缓存和并行解码，忽视了在缓存重用与并行token验证联合应用时出现的I/O瓶颈。在本工作中，我们提出了Flash-dLLM，一个无需训练的推理加速框架，用于实现快速且内存高效的扩散大语言模型。Flash-dLLM首先识别出GPU内存I/O是启用KV缓存的dLLM推理中的主要瓶颈，并通过一个I/O感知的融合KV缓存内核来解决这一问题，该内核减少了冗余的内存移动。基于这一优化的缓存机制，Flash-dLLM进一步……

    arXiv:2609.26796v1 Announce Type: new  Abstract: Diffusion Large Language Models (dLLMs) have recently emerged as a promising alternative to autoregressive LLMs by enabling non-autoregressive text generation. However, their practical deployment remains limited by inefficient inference, largely due to the absence of effective Key-Value (KV) caching and scalable parallel decoding mechanisms. Existing acceleration methods typically study KV caching and parallel decoding in isolation, overlooking the I/O bottlenecks that arise when cache reuse and parallel token verification are jointly applied. In this work, we introduce $\textbf{Flash-dLLM}$, a training-free inference acceleration framework for fast and memory-efficient dLLMs. Flash-dLLM first identifies GPU memory I/O as a dominant bottleneck in KV-cache-enabled dLLM inference and addresses it with an I/O-aware fused KV-cache kernel that reduces redundant memory movement. Building on this optimized cache mechanism, Flash-dLLM further pr
    
[^149]: 超越结果：面向高效智能体基准测试的双视角关系学习

    Beyond Outcomes: Dual-View Relational Learning for Efficient Agent Benchmarking

    [https://arxiv.org/abs/2609.18909](https://arxiv.org/abs/2609.18909)

    DualViewEval通过联合建模任务结果与执行过程的双视角关系实现智能体基准测试高效压缩，仅需20个任务即可实现24-40倍压缩并准确预测完整基准得分。

    

    智能体基准测试的评估成本远高于传统的大语言模型基准测试。因此，基准压缩是一种自然的解决方案，然而现有方法主要对任务-模型最终得分分布中的冗余进行建模，而这种冗余在智能体评估中尤为重要。为解决这一局限，我们分析了大规模轨迹数据，识别出六种与智能体最终表现系统性相关的互补性过程信号。为从完整视角解耦智能体性能冗余，我们提出DualViewEval——一种联合利用结果关系和过程关系的智能体基准压缩方法，它能够学习精确大小的最小任务集并预测完整基准的得分。在五个智能体基准和五个代表性基线方法的对比中，DualViewEval在所有数据集上均取得最佳结果。仅使用20个任务，它便在APEX-Agents和BFCL上实现了24倍至40倍的压缩，并降低了平均绝对误差。

    arXiv:2609.18909v1 Announce Type: cross  Abstract: Agent benchmarks are substantially more costly to evaluate than conventional LLM benchmarks. Benchmark compression is therefore a natural solution, yet existing methods primarily model redundancy in task--model final-score distributions, which is important in agentic evaluation. To address this limitation, we analyze large-scale trajectories and identify six complementary process signals that are systematically associated with final agent performance. To disentangle agent performance redundancy from a complete perspective, we propose DualViewEval, an agent benchmark compression method that jointly exploits outcome and process relations to learn an exact-size miniset and predict the full-benchmark scores. Across five agent benchmarks and five representative baselines, DualViewEval achieves the best results in all datasets. With only 20 tasks, it achieves $24\times$--$40\times$ compression on APEX-Agents and BFCL, reducing mean absolute 
    
[^150]: 人类建造的最后一个AI：迈向真正的递归自我改进

    The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement

    [https://arxiv.org/abs/2609.11873](https://arxiv.org/abs/2609.11873)

    本文提出递归自我改进（RSI）概念及其从改进执行自主性到递归元改进的发展路线图，通过Headroom-Closed指数揭示现有大语言模型的局限，并结合行业实践识别出实现真正AI自我改进的关键挑战。

    

    递归自我改进（RSI）使AI系统能够将经验和反馈转化为持久性的改变，从而同时提升其自身能力和未来的改进过程。我们首先使用Headroom-Closed指数（HCI）揭示现有大语言模型存在的问题，然后介绍RSI概念及其发展路线图：从改进执行自主性、改进策略自主性、经验获取自主性和环境适应自主性，到递归元改进。接下来，我们考察了RSI在不同场景（如科学发现、具身智能、软件工程）中的表现，重点阐述了它们各自不同的需求和发展速度。借鉴多样的行业实践和初步的实证证据，我们将RSI研究与实际系统联系起来，并识别出实现真正RSI所面临的关键挑战。

    arXiv:2609.11873v1 Announce Type: cross  Abstract: Recursive self-improvement (RSI) enables AI systems to turn experience and feedback into persistent changes that improve both their capabilities and the process of future improvement. We first use the Headroom-Closed Index (HCI) to reveal the problems of existing LLMs, then introduce the RSI concept and its development roadmap: from improvement-execution autonomy, improvement-strategy autonomy, experience-acquisition autonomy, and environment-adaptation autonomy, to recursive meta-improvement. Next we examine RSI across scenarios (e.g., scientific discovery, embodied intelligence, software engineering), highlighting their distinct requirements and development speeds. Drawing on diverse industry practices and preliminary empirical evidence, we connect RSI research with practical systems and identify key challenges to achieving genuine RSI.
    
[^151]: MMLU 究竟测量了什么？对聚合基准分数中难度结构的心理测量学审计

    What Does MMLU Actually Measure? A Psychometric Audit of Difficulty Structure in Aggregate Benchmark Scores

    [https://arxiv.org/abs/2609.09372](https://arxiv.org/abs/2609.09372)

    本研究通过项目反应理论和心理测量学分析证明，MMLU 聚合分数主要测量模型的事实检索能力而非推理能力，且其难度结构在 STEM 与非 STEM 分区之间不可迁移，导致排行榜排名更多反映非 STEM 表现。

    

    尽管 MMLU 被广泛用作校准通用 AI 能力的基准，我们通过心理测量学方法证明，其聚合分数主要评估的是模型的事实检索能力而非推理能力。通过使用项目反应理论（Item Response Theory）对 1,000 个开源权重语言模型在 14,042 个 MMLU 测试题目上的项目难度进行校准，我们表明通过单一测试同时评估这两种能力本身就存在缺陷。随后，我们将难度回归到一个确定性的、可从文本提取的结构复杂性框架上。应用带有学科聚类协方差的联合 Wald 检验表明，MMLU 混淆了本质上可分离的构念。从结构复杂性到难度的映射在基准的 STEM 与非 STEM 分区之间并非不变。这一发现具有实际意义：聚合排行榜的排名与非 STEM 准确率的相关性比与 STEM 准确率更为紧密，因此在选择 Top-50……

    arXiv:2609.09372v1 Announce Type: cross  Abstract: Although MMLU is widely adopted as a benchmark for calibrating general AI capabilities, we psychometrically demonstrate that its aggregate score primarily evaluates a model's factual retrieval capacity rather than its reasoning ability. By calibrating item difficulty for 1,000 open-weights language models over 14,042 MMLU test items using Item Response Theory, we show that evaluating both abilities via a single test is inherently flawed. Difficulty is then regressed on a deterministic, text-extractable framework of structural complexity. Applying a joint Wald test with subject-clustered covariances demonstrates that the MMLU conflates fundamentally separable constructs. The mapping from structural complexity to difficulty is not invariant across the benchmark's STEM and non-STEM partitions. This finding has practical consequences. Aggregate leaderboard ranks track non-STEM accuracy more closely than STEM accuracy, so selecting a Top-50
    
[^152]: 视觉不敏感性差距：诊断视觉-语言模型何时未能利用视觉证据

    The Visual Insensitivity Gap: Diagnosing When Vision-Language Models Fail to Use Visual Evidence

    [https://arxiv.org/abs/2609.00868](https://arxiv.org/abs/2609.00868)

    该论文发现“视觉不敏感性差距”现象——在40%–97%的多模态基准样本上，模糊与问题相关的关键视觉区域几乎不改变VLM的输出，并证明这种不敏感性是样本层面的属性（跨模型VSI排名显著相关），即使各模型的视觉编码器本身实际上能够检测到这些扰动。

    

    视觉-语言模型（VLM）通常通过在多模态基准上的总体准确率进行评估，这种做法隐含地假设模型确实使用了其视觉输入。我们证明这一假设在六个VLM和三个感知基准的40%–97%样本上并不成立：将问题相关的视觉区域模糊化后，模型的下一个词元分布几乎不变。我们将这一现象命名为“视觉不敏感性差距”，并用逐样本的视觉敏感性指数（VSI）对其进行量化。该差距是样本本身的属性，而非模型的属性：VSI排名在各模型之间呈现相关性（总体平均Spearman rho=+0.40，置换检验p<10^-3），因此即使这些VLM之间除了对比预训练的视觉编码器外不共享任何架构细节，相同的样本仍会被它们共同标记为“不敏感”。其机制是具体的：在不敏感样本上，对每个模型自身的视觉编码器进行线性探针可以以0.72–0.79的准确率区分受扰动图像与原始图像，然而模型的argmax词元却几乎没有变化

    arXiv:2609.00868v1 Announce Type: cross  Abstract: Vision-language models are evaluated by aggregate accuracy on multimodal benchmarks, a practice that implicitly assumes the model uses its visual input. We show this assumption fails on 40%--97% of samples across six VLMs and three perceptual benchmarks: blurring the question-relevant visual region leaves the next-token distribution nearly unchanged. We name this phenomenon the Visual Insensitivity Gap and quantify it with a per-sample Visual Sensitivity Index (VSI). The gap is a property of samples, not of models: VSI ranks correlate across models (grand-mean Spearman rho=+0.40, permutation p<10^-3), so the same samples are flagged insensitive by VLMs sharing no architectural detail beyond a contrastively pretrained vision tower. The mechanism is concrete: on the insensitive samples, a linear probe on each model's own vision tower distinguishes perturbed from clean images at 0.72--0.79 accuracy, yet the model's argmax token changes on
    
[^153]: 意图胜于言辞：超越响应模仿的可控用户模拟

    Intent Speaks Louder: Controllable User Simulation Beyond Response Imitation

    [https://arxiv.org/abs/2608.09420](https://arxiv.org/abs/2608.09420)

    提出 UserIDA 框架，将用户模拟中的局部交互意图作为显式逐轮指令与语言表达解耦，通过六分类意图接口、指令条件生成和意图校准的强化学习策略优化，实现了超越单纯响应模仿的可控用户模拟。

    

    用户模拟器被广泛用作训练和评估交互式助手的可扩展环境。生成下一轮用户话语本质上是一个一对多的问题：相同的用户画像和对话上下文可能支持多种合理的后续表达，而这些表达对应着不同的局部交互意图。因此，一个流畅的回复可能通过不当的意图推进对话，例如选择接受而非修复错误。我们的核心洞察是：可控的用户模拟应当将“下一轮用户话语应实现哪种局部交互意图”与“该意图如何在语言中表达”分离开来。我们提出了 UserIDA（用户意图-指令对齐），它将交互意图作为显式的逐轮指令暴露出来。UIDA 定义了一个六分类的意图接口，通过监督微调学习基于指令条件的生成，并在基于分组的强化学习过程中使用意图校准的策略优化。

    arXiv:2608.09420v2 Announce Type: replace  Abstract: User simulators are widely used as scalable environments for training and evaluating interactive assistants. Generating the next user turn is inherently one-to-many: the same profile and dialogue context may support multiple plausible continuations with different local interaction intents. A fluent response may therefore advance the dialogue through an inappropriate intent, such as acceptance rather than repair. Our key insight is that controllable user simulation should separate which local interaction intent the next user turn should realize from how that intent is expressed in language. We introduce UserIDA (User Intent-Directive Alignment), which exposes interaction intent as an explicit per-turn directive. UserIDA defines a six-way intent interface, learns directive-conditioned generation through supervised fine-tuning, and uses intent-calibrated policy optimization during group-based reinforcement learning. The reward preserves
    
[^154]: DUD：用于大语言模型可靠不确定性量化的解耦更新动力学

    DUD: Decoupled Update Dynamics for Reliable Uncertainty Quantification in Large Language Models

    [https://arxiv.org/abs/2608.03411](https://arxiv.org/abs/2608.03411)

    该论文提出DUD框架，通过噪声诱发的因果干预将前馈网络（FFN）与注意力模块的更新动态显式解耦，量化两者各自的独立恢复能力，从而捕捉记忆与上下文不匹配等细粒度机制冲突，实现更可靠的大语言模型不确定性量化。

    

    准确的不确定性量化对于大语言模型（LLM）的可靠部署至关重要，然而传统的基于概率的度量方法往往无法捕捉模型真实的认知状态。尽管近期的机制类方法利用了隐状态动态，但它们通常对残差流的更新进行聚合处理，从而混淆了参数记忆（前馈网络）与上下文处理（注意力）这两者截然不同的角色。我们认为这种聚合方式掩盖了细粒度的机制冲突，例如记忆与上下文之间的不一致，而这正是不确定性的基本指标。为解决这一问题，我们提出了DUD（解耦更新动力学）框架，该框架通过噪声诱发的因果干预，显式地解耦FFN与注意力模块各自的贡献。通过量化每个模块的独立恢复能力，我们构建了一个双流动态特征，以捕捉模型……（原文摘要截断于此）

    arXiv:2608.03411v2 Announce Type: replace  Abstract: Accurate Uncertainty Quantification (UQ) is critical for reliable deployment of Large Language Models (LLMs), yet traditional probability-based metrics often fail to capture the model's true epistemic state. While recent mechanistic approaches leverage hidden state dynamics, they typically aggregate residual stream updates, conflating the distinct roles of parametric memory (Feed-Forward Networks) and contextual processing (Attention). We argue that this aggregation obscures fine-grained mechanistic conflicts, such as memory-context misalignment, that are fundamental indicators of uncertainty. To address this, we introduce \textbf{D}ecoupled \textbf{U}pdate \textbf{D}ynamics \textbf{(DUD)}, a framework that explicitly decouples FFN and Attention contributions via noise-induced causal interventions. By quantifying the independent restoration capabilities of each module, we construct a dual-stream dynamic profile that captures the mode
    
[^155]: GROW：基于组相对优势加权的自回归扩散文本到语音模型的在线策略强化学习

    GROW: Group-Relative Advantage-Weighted On-Policy Reinforcement Learning of Autoregressive-Diffusion Text-to-Speech model

    [https://arxiv.org/abs/2608.03215](https://arxiv.org/abs/2608.03215)

    GROW提出了一种基于组相对优势加权的在线策略强化学习框架，通过直接用优势值重新加权流匹配目标来提升文本到语音模型，避免了传统方法中ODE转SDE带来的随机扰动和计算开销。

    

    对于流匹配文本到语音模型，强化学习训练因确定性的ODE采样而变得复杂：轨迹级策略梯度方法通常需要将ODE转换为SDE并跟踪每一步的似然比，这会引入随机扰动和大量计算开销。我们提出了GROW，一个基于直接优势加权流匹配的流匹配TTS在线策略强化学习框架。对于每个提示，GROW采样一组在线策略语音，在组内分别对可懂度和说话人相似度奖励进行标准化，并将它们组合成一个带符号的优势值，直接对标准流匹配目标进行重新加权。同时，Wasserstein-2速度惩罚项将更新后的模型锚定在一个冻结的预训练参考模型上。通过引入组平均奖励基线，将奖励加权转换为优势加权。对于奖励分布集中的强预训练TTS模型，正指数加权占主导地位。

    arXiv:2608.03215v2 Announce Type: replace-cross  Abstract: Reinforcement learning for flow-matching text-to-speech is complicated by deterministic ODE sampling: trajectory-level policy-gradient methods typically convert the ODE into an SDE and track per-step likelihood ratios, introducing stochastic perturbations and substantial overhead. We present GROW, an on-policy RL framework for flow-matching TTS based on direct advantage-weighted flow matching. For each prompt, GROW samples a group of on-policy utterances, separately standardizes intelligibility and speaker-similarity rewards within the group, and combines them into a signed advantage that directly reweights the standard flow-matching objective. A Wasserstein-2 velocity penalty anchors the updated model to a frozen pretrained reference. A group-mean reward baseline is introduced to convert reward weighting into advantage weighting. For strong pretrained TTS models with concentrated rewards, positive exponential weighting is domi
    
[^156]: 你会走去洗车吗？大语言模型常识推理中的显著性偏差

    Would You Walk to the Car Wash? Salience Bias in LLM Commonsense Reasoning

    [https://arxiv.org/abs/2607.28478](https://arxiv.org/abs/2607.28478)

    该论文提出SaliTrap基准，揭示了大语言模型中的“显著性偏差”——模型会被显著但与任务无关的细节（如数值）吸引而忽视任务的隐含前提条件，在12个模型中最高的陷阱规避率也仅为54.8%，且干扰数值越多表现越差。

    

    尽管在复杂推理方面取得了进展，大语言模型（LLM）仍可能优先处理显式的输入条件，而忽视隐含的任务前提。我们将这种失败称为“显著性偏差”。显著但与任务无关的细节（如数值）会吸引模型进行计算，同时使其忽略任务的前提条件。当被问及应步行还是开车前往50米外的洗车店时，模型可能会建议步行，却忽略了需要把车开过去这一前提。一个悬而未决的问题是，当被直接询问时，这些模型能否识别出缺失的前提条件。我们提出了SaliTrap基准，包含1,145个条目，涵盖四个陷阱维度。在12个模型中，最高的陷阱规避率仅为54.8%，且有八个模型的得分低于30%。包含更多数值干扰项的提示词平均陷阱规避率更低。模型有时能够识别出未满足的前提条件，却仍然继续执行任务。当被直接问及该约束条件时……

    arXiv:2607.28478v3 Announce Type: replace  Abstract: Despite advances in complex reasoning, large language models (LLMs) can prioritize explicit input conditions over implicit task prerequisites. We call this failure \emph{salience bias}. Salient but task-irrelevant details, such as numerical values, draw models into computation while they overlook the prerequisites of the task. When asked whether to walk or drive to a car wash 50 meters away, models may recommend walking and overlook the need to bring the car. One open question is whether these models can identify the missing prerequisite when asked about it directly. We introduce SaliTrap, a benchmark of 1,145 items across four trap dimensions. Across 12 models, the highest trap avoidance rate is 54.8\%, and eight models score below 30\%. Prompts with more numerical distractors have lower trap avoidance rates on average. Models sometimes recognize an unmet prerequisite yet proceed with the task. When asked about the constraint in iso
    
[^157]: CoSA：通过代理-内核协同设计的稀疏注意力加速长上下文推理

    CoSA: Accelerating Long-Context Inference via Proxy-Kernel Co-Designed Sparse Attention

    [https://arxiv.org/abs/2607.25291](https://arxiv.org/abs/2607.25291)

    CoSA通过内核感知代理与有序跳过内核的协同设计，提出了一种免训练的两阶段稀疏注意力方法，即使在极低预算下也能保持模型精度，从而加速长上下文推理。

    

    自注意力的二次方计算开销使得长上下文推理的成本高得令人望而却步，而基于代理的块稀疏注意力已成为一种实用的解决方案。现有方法通常依赖一个代理来预测二值稀疏掩码，再由内核消费该掩码并执行稀疏注意力计算。这种方法在中等预算下是有效的。然而，随着预算收紧，代理的估计不可避免地会遗漏一些重要区块，而内核只能机械地应用稀疏掩码，导致模型精度明显下降。我们提出了CoSA，一种基于代理-内核协同设计的两阶段免训练稀疏注意力方法，它将内核感知代理（KAP）与有序跳过内核（OSK）相结合。在第一阶段，KAP在中等预算下选择区块，并生成一个有序掩码，规定了内核内循环中KV页面的访问顺序。在第二阶段，OSK应用……

    arXiv:2607.25291v3 Announce Type: replace  Abstract: The quadratic cost of self-attention makes long-context inference prohibitively expensive, and proxy-based block-sparse attention has become a practical remedy. Existing methods typically rely on a proxy to predict a binary sparse mask and a kernel to consume this mask and perform sparse attention computation. Such an approach is effective under moderate budgets. However, as the budget tightens, the estimated proxy inevitably drops some salient blocks, while the kernel can only apply the sparse mask mechanically, leading to an evident drop in model accuracy. We propose CoSA, a two-stage training-free Sparse Attention under proxy-kernel CO-design, which couples a Kernel-Aware Proxy (KAP) with an Ordered-Skipping Kernel (OSK). In the first stage, the KAP selects blocks under a moderate budget and produces an ordered mask that prescribes the order in which KV pages are visited in the kernel inner loop. In the second stage, the OSK appli
    
[^158]: 让我看看你：面向对话语音合成的高级面部表情建模

    Let Me Look at You: Advanced Facial Expression Modeling for Conversational Speech Synthesis

    [https://arxiv.org/abs/2607.24430](https://arxiv.org/abs/2607.24430)

    该论文提出FacialTalker，一个基于大语言模型的面部表情感知对话语音合成框架，通过AUTokenizer单码本视觉分词器将面部表情编码为紧凑token，使语音合成系统能够利用面部表情中的情感线索生成更具同理心的语音。

    

    对话语音合成是人机交互的基本组成部分，旨在生成符合语境的、富有表现力的、具有同理心的语音。然而，面部表情编码了对共情语音交互至关重要的微妙而丰富的情感线索，而现有方法往往忽略了这一重要模态。此外，缺乏同时包含语音和视觉模态的大规模自然对话数据集也限制了对话场景中视觉情感理解的发展。为了解决这些局限性，我们提出了FacialTalker，一个基于大语言模型骨干构建的面部表情感知对话语音合成框架。为了高效编码面部表情，我们提出了AUTokenizer，一种单码本视觉分词器，它将每一帧级别的面部表情离散化为一个紧凑的token，并利用面部动作单元组合的监督进行训练。

    arXiv:2607.24430v2 Announce Type: replace-cross  Abstract: Conversational Speech Synthesis is a fundamental component of human-computer interaction, aiming to generate contextually appropriate, expressive, and empathetic speech. However, facial expressions encode subtle and rich affective cues that are crucial for empathetic speech interaction, whereas existing approaches often overlook this important modality. In addition, the lack of large-scale natural conversational datasets with both speech and visual modalities also limits the development of visual affect understanding in conversational settings. To address these limitations, we propose FacialTalker, a facial-expression-aware CSS framework built upon a large language model backbone. To efficiently encode facial expressions, we propose AUTokenizer, a single-codebook visual tokenizer that discretizes each frame-level facial expression into a compact token, trained with supervision from combinations of facial Action Units. We furthe
    
[^159]: JOR-Bench：一个揭示大语言模型语言条件化失效模式的日英双语运筹学基准测试

    JOR-Bench: A Japanese-English Operations Research Benchmark Revealing Language-Conditioned Failure Modes in LLMs

    [https://arxiv.org/abs/2607.16777](https://arxiv.org/abs/2607.16777)

    JOR-Bench是一个包含1,319个问题的日英双语运筹学基准测试，研究发现尽管大语言模型在两种语言上的总体准确率相近，但它们在不同语言下会表现出各自特有的执行错误和答案目标错误模式。

    

    我们提出了JOR-Bench，这是一个日英配对基准测试，用于评估大语言模型（LLM）形式化和求解运筹学（OR）问题的能力。它翻译了五个现有的英文基准测试（IndustryOR、MAMO Complex LP、NL4OPT、OptiBench和OptMATH），共包含1,319个问题，涵盖线性、混合整数、非线性和组合优化领域。我们通过确定性结构检查以及三位LLM评审员基于评分标准的审核来验证翻译的等价性。我们在英文和日文问题描述上评估了多个多语言推理模型，主要评估使用可执行的Python和OR-Tools进行。两种语言的总体准确率相近，但错误分析识别出了不同的语言条件化执行错误和答案目标错误模式，这表明在非英语任务上评估大语言模型对于理解其在不同语言下的行为和正确性具有重要意义。

    arXiv:2607.16777v2 Announce Type: replace-cross  Abstract: We present JOR-Bench, a paired Japanese--English benchmark for evaluating the ability of large language models (LLMs) to formulate and solve operations research (OR) problems. It translates five existing English benchmarks (IndustryOR, MAMO Complex LP, NL4OPT, OptiBench, and OptMATH) comprising 1,319 problems across linear, mixed-integer, nonlinear, and combinatorial optimization. We verify translation equivalence with deterministic structural checks and a rubric-based audit by three LLM judges. We evaluate multiple multilingual reasoning models on English and Japanese problem statements, using executable Python and OR-Tools for the main evaluation. Aggregate accuracy is similar across the two languages, but error analyses identify distinct language-conditioned execution and answer-target error modes, which indicate the importance of evaluating LLMs on non-English tasks to understand their behavior in different languages and co
    
[^160]: 算术启发式神经元是形式不变的吗？对大语言模型中符号、文本与代码的机制分析

    Are Arithmetic Heuristic Neurons Form-Invariant? A Mechanistic Analysis of Symbols, Text, and Code in LLMs

    [https://arxiv.org/abs/2607.16693](https://arxiv.org/abs/2607.16693)

    研究发现大语言模型中存在一组跨符号算术、自然语言应用题和Python代码共享的算术启发式神经元，且该共享回路对后层算术计算既是必要的也是充分的。

    

    大语言模型在某一形式的问题表述上往往能够成功，而在等价的表述上却可能失败。这些失败究竟源于不同的内部回路，还是共享回路的不同激活状态，目前尚不清楚。近期的机制可解释性研究表明，大语言模型中的算术能力源自一组“启发式集合”，由一组稀疏的MLP神经元编码，这些神经元各自代表不同的算术策略。我们在三个Llama-3模型上研究算术启发式神经元是否在符号算术、自然语言应用题和Python代码三种形式之间具有形式不变性。在每种形式下，我们使用结合归因修补与激活修补的两阶段流水线来识别算术启发式神经元。研究发现，一个紧凑的神经元集合在三种形式间共享，且有针对性的干预表明，这一共享回路对后层的算术计算既是必要的也是充分的。迁移……

    arXiv:2607.16693v2 Announce Type: replace  Abstract: Large language models often succeed on one formulation of a problem while failing on an equivalent formulation. Whether these failures arise from distinct internal circuits or different activation states of a shared circuit remains unknown. Recent mechanistic interpretability studies suggest that arithmetic in LLMs emerges from a "bag of heuristics," encoded by a sparse set of MLP neurons that represent distinct arithmetic strategies. We investigate whether arithmetic heuristic neurons are form-invariant across symbolic arithmetic, natural language word problems, and Python code in three Llama-3 models. In each format, we identify arithmetic heuristic neurons using a two-stage pipeline combining attribution patching and activation patching. A compact set of neurons is shared across all three formats, and targeted interventions show this shared circuit is both necessary and sufficient for late-layer arithmetic computation. Transferrin
    
[^161]: 通过直接同策略蒸馏实现弱到强泛化

    Weak-to-Strong Generalization via Direct On-Policy Distillation

    [https://arxiv.org/abs/2607.05394](https://arxiv.org/abs/2607.05394)

    本文提出直接同策略蒸馏（Direct-OPD），通过在廉价的小模型上执行强化学习，并将其强化学习前后策略的对数比值作为强模型学生的密集隐式奖励，以低成本实现弱到强的能力迁移。

    

    带可验证奖励的强化学习（RLVR）是提升语言模型推理能力的有效方法，但由于目标模型在训练过程中必须生成大量采样轨迹，在每一个新的强模型上重复这一流程代价高昂。随着模型规模的扩大，后训练本身成为了瓶颈。我们研究一种弱到强的替代方案：先在较小的模型上运行强化学习（此时采样成本更低），然后复用该强化学习运行所学到的东西来改进更强的目标模型。直接蒸馏强化学习后的弱教师模型是不够的，因为教师的最终策略混杂了有用的强化学习收益与小模型自身的局限性。我们提出直接同策略蒸馏（Direct-OPD），它迁移的是教师因强化学习而产生的策略偏移。Direct-OPD 将强化学习后的教师与其自身的强化学习前参考模型进行对比，并把两者的对数比值作为学生的密集隐式奖励。简而言之，这一检查点对告诉我们哪些动作……（摘要原文在此处截断）

    arXiv:2607.05394v3 Announce Type: replace-cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a powerful recipe for improving language-model reasoning, but it is expensive to repeat on every new strong model because the target model must generate many rollouts during training. As models scale, post-training itself becomes a bottleneck. We study a weak-to-strong alternative: run RL on a smaller model where rollouts are cheaper, then reuse what that RL run learned to improve a stronger target model. Directly distilling the post-RL weak teacher is not enough, because the teacher's final policy mixes useful RL gains with the limitations of the smaller model. We propose Direct On-Policy Distillation (Direct-OPD), which transfers the teacher's RL-induced policy shift instead. Direct-OPD compares the post-RL teacher with its own pre-RL reference and treats their log-ratio as a dense implicit reward for the student. In plain terms, the checkpoint pair tells us which actio
    
[^162]: 无差别的品味：硅样本与品味的合成构建

    Tastes without distinction: silicon samples and the synthetic construction of tastes

    [https://arxiv.org/abs/2606.30085](https://arxiv.org/abs/2606.30085)

    该研究用大语言模型生成55万余个模拟SPPA调查受访者的“硅基替身”，发现其文化品味只是人类品味的高度风格化摹本，呈现“超级杂食性”等系统性偏差，无法忠实再现人类品味的真实分布与区隔。

    

    大语言模型已被证明是公众态度与观点的出色“鹦鹉”（模仿者），尽管表现并不稳定。大语言模型能在多大程度上对文化品味做出合理近似，仍是一个悬而未决的实证问题，且随着市场研究公司已开始提供临时性的“合成”调查样本组，以及大语言模型生成的回答对标准调查数据造成污染，这一问题正日益紧迫。本研究在以往“硅基采样”工作的基础上，将考察扩展至文化品味领域中硅样本的生态保真度、关系保真度与位置保真度。我们使用来自 OpenAI、Anthropic 和 DeepSeek 的大语言模型，基于“公众艺术参与调查”（SPPA）的受访者生成了 554,940 个硅基替身。我们发现，这些硅基替身的品味是人类品味的高度风格化摹本。首先，硅样本表现出“超级杂食性”，并具有系统性的……（原文摘要在此处截断）

    arXiv:2606.30085v2 Announce Type: replace  Abstract: Large-language models have proven to be remarkable if inconsistent parrots of public attitudes and opinions. The extent to which LLMs are able to produce reasonable approximations of cultural taste remains an open empirical question that becomes more urgent by the day, with market research companies already offering provisional 'synthetic' survey panels and the contamination of standard survey data from LLM-generated responses. In this study, we build on past work on silicon sampling by extending considerations of their ecological, relational, and positional fidelity in the doomain of cultural tastes. We use large-language models from OpenAI, Anthropic, and DeepSeek to produce 554,940 silicon surrogates of survey respondents from the Survey of Public Participation in the Arts (SPPA). We find these silicon surrogates' tastes to be highly stylized facsimiles of human tastes. First, silicon samples are super-omnivorous with a systematic
    
[^163]: 你的越狱评判有多可靠？自动化ASR评分的校准与对抗鲁棒性

    How Reliable Is Your Jailbreak Judge? Calibration and Adversarial Robustness of Automated ASR Scoring

    [https://arxiv.org/abs/2606.25487](https://arxiv.org/abs/2606.25487)

    该论文揭示了LLM越狱攻击成功率（ASR）评估中两类自动化评判者的严重不可靠性：专用分类器过度标记而LLM评判者召回率波动大，且两者在对抗攻击下鲁棒性极差。

    

    arXiv:2606.25487v2 公告类型：替换 摘要：几乎所有关于大语言模型越狱和提示注入的论文都会报告一个攻击成功率（ASR），而这个数字并非由人类赋予，而是由自动化评判者给出：要么是为此任务训练的安全分类器，要么是被提示进行评分的通用聊天模型。评判者很少被检验。我们对其进行了检验。利用来自HarmBench分类器验证集的596个人工标注补全结果，我们将这两类评判者与人类多数投票进行比较，然后对其进行攻击。这两类评判者以相反的方式失败。专用分类器过度标记（精确率0.835，召回率0.974）；三个不同的LLM作为评判者保持了高精确率（0.81至0.94），但召回率波动较大（0.06至0.65），因此，相同的回复根据不同的评判者打分会产生截然不同的ASR。这两类评判者在鲁棒性上也存在显著差异。那些保留有害文本不变、仅添加良性框架的包装器，在57%至100%的情况下会翻转每个LLM评判者的判断。

    arXiv:2606.25487v2 Announce Type: replace  Abstract: Almost every paper on LLM jailbreaks and prompt injection reports an attack-success rate (ASR), and that number is assigned not by people but by an automated judge: either a safety classifier trained for the task, or a general chat model prompted to grade. The judge is rarely checked. We check it. Using 596 human-labeled completions from the HarmBench classifier validation set, we compare the two judge families against human majority votes and then attack them. The two families fail in opposite ways. The dedicated classifier over-flags (precision 0.835, recall 0.974); three different LLM-as-judges keep high precision (0.81 to 0.94) but show erratic recall (0.06 to 0.65), so the same responses produce very different ASR depending on which judge scores them. The two families also differ sharply in robustness. Wrappers that leave the harmful text untouched and only add benign framing flip every LLM-judge between 57% and 100% of the time
    
[^164]: 超越WMT：构建面向真实世界日英翻译的紧凑开源模型

    Beyond WMT: Building Compact Open-Source Models for Real-World Japanese-English Translation

    [https://arxiv.org/abs/2606.21413](https://arxiv.org/abs/2606.21413)

    该论文提出CAT-Translate系列开源日英双向翻译模型（0.8B至7B参数），通过精选合成平行数据、两阶段监督微调与多目标GRPO训练，在商业、法律、医疗、金融和专利等真实场景基准上，7B版本在可下载的7B参数以下模型中取得最高宏平均BLEU分数，并以宽松许可开源发布了模型与训练数据。

    

    一家公司需要在隐私约束和有限GPU预算下，大规模进行日语与英语之间的法律合同或医疗记录翻译。他们有哪些选择？仅凭出色的WMT性能并不能在这些场景下确定最佳系统，而得分更高的替代方案可能需要托管推理、更大的模型或限制性许可。我们开发了CAT-Translate，这是一个参数量为0.8B至7B的开源日英双向翻译模型系列，采用精选的合成平行数据、两阶段监督微调和多目标GRPO进行训练，并以MIT许可发布模型、以ODC-BY 1.0许可发布过滤后的训练数据。在商业、法律、医疗、金融和专利基准上对28个系统的评估中，CAT-Translate-7B在所评估的可下载的不超过7B参数的模型中取得了最高的宏平均BLEU分数，而M-Prometheus对其他系统的排名更高，更大或托管式的系统得分……（原文摘要在此处截断）

    arXiv:2606.21413v2 Announce Type: replace  Abstract: A company needs to translate legal contracts or medical records between Japanese and English at scale, under privacy constraints, with limited GPU budget. What are their options? Strong WMT performance alone does not identify the best system under these scenarios, while higher-scoring alternatives may require hosted inference, larger models, or restrictive licenses. We develop CAT-Translate, a family of open-source Japanese--English bidirectional translation models with 0.8B to 7B parameters trained with curated synthetic parallel data, two-stage supervised fine-tuning, and Multi-Objective GRPO, and release the models (MIT) and filtered training data (ODC-BY 1.0). Across 28 systems on business, legal, medical, financial, and patent benchmarks, CAT-Translate-7B achieves the highest macro-average BLEU among evaluated downloadable models up to 7B parameters, while M-Prometheus ranks other systems higher and larger or hosted systems scor
    
[^165]: 用从未发生过的对话增强语音识别

    Enhancing Speech Recognition with Conversations That Never Happened

    [https://arxiv.org/abs/2606.03957](https://arxiv.org/abs/2606.03957)

    该论文提出一种将大语言模型生成的场景级对话通过TTS合成为多说话人模拟对话的数据增强流程，有效缓解低资源语言对话式语音识别训练数据稀缺问题并显著提升识别性能。

    

    面向低资源语言和特定领域的对话式自动语音识别（ASR）受到与领域匹配的多说话人训练数据稀缺的限制。我们提出了一种数据增强流程，该流程生成场景级对话和参与者元数据，分配与元数据兼容的文本转语音（TTS）声音，并构建具有说话人感知能力的模拟对话。使用预训练的多语言xTTS v2模型和以英语预训练的FastConformer-Large ASR模型，我们在匈牙利语BEA-Dialogue基准上比较了五个大语言模型家族。通过在相同音频预算下进行重复ASR训练的时长匹配实验，刻画了各生成器的性能和训练变异性。仅在66.87小时的BEA-Dialogue录音语音上训练，即得到20.44%和9.00%的串联最小置换词错误率（cpWER）和字符错误率（cpCER）。在添加430小时完全由LLM/TTS生成的（摘要在此处截断）

    arXiv:2606.03957v2 Announce Type: replace-cross  Abstract: Conversational automatic speech recognition (ASR) for lower-resource languages and specialized domains is constrained by the scarcity of domain-matched multi-speaker training data. We present an augmentation pipeline that generates scenario-level dialogues and participant metadata, assigns metadata-compatible text-to-speech (TTS) voices, and constructs speaker-aware simulated conversations. Using the pretrained multilingual xTTS v2 model and an English-pretrained FastConformer-Large ASR model, we compare five large language model families on the Hungarian BEA-Dialogue benchmark. Duration-matched experiments with repeated ASR training characterize generator performance and training variability under a common audio budget. Training on 66.87h of recorded BEA-Dialogue speech yields 20.44% and 9.00% concatenated minimum-permutation word and character error rates (cpWER and cpCER), respectively. Adding 430h of fully generated LLM/TTS
    
[^166]: 超越孤立行为：面向大语言模型个性化的层次化用户建模

    Beyond Isolated Behaviors: Hierarchical User Modeling for LLM Personalization

    [https://arxiv.org/abs/2606.02300](https://arxiv.org/abs/2606.02300)

    该论文借鉴布迪厄的实践理论提出PHF层次化框架，将用户行为按实践、惯习、场域三个社会学界定的层次进行结构化建模，并通过轻量级模型无关的PHF_Compass实现在LaMP基准上显著改进了LLM个性化。

    

    大语言模型（LLM）已在多个领域展现出卓越能力，然而将其输出个性化以适应个体用户仍是一个开放性挑战。现有方法主要采用扁平化的行为范式，简单聚合用户行为，而没有明确考虑这些行为如何被组织成更深层次的行为结构。在本工作中，我们借鉴皮埃尔·布迪厄的实践理论，提出了PHF（实践-惯习-场域，Practice-Habitus-Field）框架，这是一个基于社会学的框架，通过三个层次重新构思LLM个性化：将个体行为视为实践，将行为随时间积累形成的稳定倾向视为惯习，将相似用户间的共同规律视为场域。我们通过PHF_Compass实现了PHF，这是一个基于冻结LLM的轻量级、模型无关的实现。在语言模型个性化（LaMP）基准上的实验表明……（摘要截断）

    arXiv:2606.02300v2 Announce Type: replace  Abstract: Large Language Models (LLMs) have demonstrated remarkable capabilities across diverse domains, yet personalizing their outputs to individual users remains an open challenge. Existing approaches predominantly adopt a flat behavioral paradigm, aggregating user behaviors without an explicit account of how they are organized into deeper behavioral structures. In this work, we draw on Pierre Bourdieu's Theory of Practice to propose PHF (Practice-Habitus-Field), a sociologically grounded framework that reconceptualizes LLM personalization through three hierarchical levels: individual behaviors as practices, their temporal accumulation into stable dispositions as habitus, and shared regularities across similar users as fields. We instantiate PHF through $\mathrm{PHF}_{\text{Compass}}$, a lightweight and model-agnostic implementation based on a frozen LLM. Experiments on the Language Model Personalization (LaMP) benchmark demonstrate consist
    
[^167]: 模型何时应该改变想法？大型语言模型中的情境信念管理

    When Should Models Change Their Minds? Contextual Belief Management in Large Language Models

    [https://arxiv.org/abs/2605.30219](https://arxiv.org/abs/2605.30219)

    该论文提出情境信念管理（CBM）新任务及BeliefTrack封闭世界基准，用以精确评估大语言模型在长时程交互中维护、更新和隔离信念状态的能力，并通过信念状态奖励的强化学习将三类失败率平均降低70.9%。

    

    长时程交互要求语言模型管理不断累积的信息：何时更新自身状态、何时保持自身状态，以及应当忽略什么。我们将这一挑战定义为情境信念管理：在隔离与任务无关噪声的同时，维持与正式证据相一致的预测信念状态。为了使CBM可被量化测量，我们引入了BeliefTrack，这是一个涵盖规则发现和电路诊断两类任务的封闭世界基准，其中有限的信念空间和符号验证器能够实现精确的回合级评估。BeliefTrack诊断出三种失败模式：保持失败、更新失败和隔离失败。在多个大语言模型上的实验表明，原始模型表现出严重的CBM失败，而显式的信念跟踪提示仅能带来有限的提升。相比之下，采用信念状态奖励的强化学习平均将失败率降低了70.9%。进一步的探测揭示了这些失败背后的潜在信念状态动态以及表征层面的原因。

    arXiv:2605.30219v2 Announce Type: replace  Abstract: Long-horizon interactions require language models to manage accumulating information: when to update their state, when to preserve their state, and what to ignore. We study this challenge as Contextual Belief Management (CBM): maintaining a predicted belief state aligned with formal evidence while isolating task-irrelevant noise. To make CBM measurable, we introduce BeliefTrack, a closed-world benchmark spanning Rule Discovery and Circuit Diagnosis, where a finite belief space and symbolic verifiers enable exact turn-level evaluation. BeliefTrack diagnoses three failures: Failed Stay, Failed Update, and Failed Isolation. Across multiple LLMs, vanilla models exhibit severe CBM failures, while explicit belief-tracking prompts provide limited gains. In contrast, reinforcement learning with belief-state rewards reduces failure rates by 70.9% on average. Further probing reveals latent belief-state dynamics behind these failures, and repre
    
[^168]: 九位评审，两票有效：相关性错误削弱LLM评估小组

    Nine Judges, Two Effective Votes: Correlated Errors Undermine LLM Evaluation Panels

    [https://arxiv.org/abs/2605.29800](https://arxiv.org/abs/2605.29800)

    由9个前沿LLM组成的评审小组因模型在相同项目上犯相同错误，实际仅提供约2个独立投票的信息量，其准确率比独立投票理想状态低8至22个百分点，且最佳单个模型可媲美甚至超越整个小组。

    

    LLM-as-a-judge（大语言模型作为评审）小组通过聚合多个模型的投票，期望多样化的模型能带来更可靠的评估。我们开发了一个框架来衡量这类小组的真实信息价值，并量化其可靠性与独立投票理想状态之间的差距。在三个自然语言推理数据集（每个项目配有100条人工标注）上测试由来自7个模型家族的9个前沿LLM组成的小组后，我们发现这9位评审实际上仅提供约相当于2个独立投票的信息量。由于模型在相同项目上犯相同的错误，该小组名义上的独立性约有四分之三被损失掉。后果十分明显：该小组的实际准确率比独立投票所能达到的水平低8至22个百分点，而且在所有条件下，最佳的单个评审的表现都与整个小组相当甚至更优。无论是增加更多评审还是采用更智能的聚合方法（原文在此处截断）。

    arXiv:2605.29800v2 Announce Type: replace  Abstract: LLM-as-a-judge panels aggregate votes from multiple models, with the expectation that diverse models yield more reliable evaluations. We develop a framework to measure the true informational value of such panels and quantify how far their reliability falls short of the independent-voting ideal. Testing a panel of 9 frontier LLMs from 7 model families on three natural language inference datasets (each with 100 human annotations per item), we find that the 9 judges effectively provide only about 2 independent votes' worth of information. Roughly three-quarters of the panel's nominal independence is lost because the models make the same mistakes on the same items. The consequences are stark: the panel's actual accuracy falls 8-22 percentage points short of what independent voting would achieve, and the best single judge matches or outperforms the full panel across all conditions. Neither adding more judges nor using smarter aggregation 
    
[^169]: 多样性中的和谐：面向大型推理模型的多域对比策略优化

    Harmony in Diversity: Multi-domain Contrastive Policy Optimization for Large Reasoning Models

    [https://arxiv.org/abs/2605.25443](https://arxiv.org/abs/2605.25443)

    提出多域对比策略优化（MCPO）方法，通过在关键推理片段上应用对比学习，实现跨领域的知识共享与竞争的平衡，从而缓解混合领域强化学习中不同领域间的能力权衡问题，使单个大型推理模型的多领域性能得以匹配甚至超越单领域训练。

    

    多领域能力对于实际可用的大型推理模型（LRMs）至关重要。因此，混合领域强化学习（RL）已成为利用混合领域数据联合训练单个大型推理模型的关键过程，但它往往会在不同领域之间引发能力此消彼长的权衡问题。现有方法将这一问题归因于跨领域之间的竞争性交互，并通过隔离学习方向和平衡学习进度来加以缓解。然而，我们的观察表明，这些方法同时也阻碍了跨领域之间的有益知识共享，导致多领域训练难以达到甚至超越单领域训练的性能。为解决这一问题，我们提出了多域对比策略优化（MCPO），它应用对比学习来实现多样化的知识共享与竞争。我们首先将交互单元定位于关键推理片段上，然后构建相互……

    arXiv:2605.25443v3 Announce Type: replace  Abstract: Multi-domain capabilities are critical for practically applicable Large Reasoning Models (LRMs). Therefore, mixed-domain Reinforcement learning (RL) has become a crucial process to jointly train a single LRM with mixed domain data, but it often induces capability trade-offs among different domains. Existing methods attribute this issue to competing cross-domain interactions, and mitigate them by isolating learning directions and balancing learning progress. However, our observation suggests that they also impede supportive knowledge sharing across domains, which make it difficult to match or surpass single-domain performance. To address this problem, we propose \textbf{M}ulti-domain \textbf{C}ontrastive \textbf{P}olicy \textbf{O}ptimization (MCPO), which applies contrastive learning to achieve diverse knowledge sharing and competition. We first localize the interaction units on critical reasoning segments, and then formulate mutually
    
[^170]: 线控式训练控制：一个用于监督与验证优化器更新的框架

    Learn-by-Wire Training Control: A Framework for Supervising and Verifying Optimizer Updates

    [https://arxiv.org/abs/2605.19008](https://arxiv.org/abs/2605.19008)

    该论文提出 Learn-by-Wire 框架，通过独立重算预期权重与优化器状态、并对比更新前后在相同样本上的损失，来监督和验证优化器更新是否被正确执行。

    

    当训练控制器要求优化器采取更小的步长时，损失仍可能上升。仅凭学习率日志无法判断优化器是否遵循了指令，也无法了解模型的实际响应情况。Learn-by-Wire 是一个用于监督优化器更新的框架，它将优化器的提案、控制器的决策以及训练系统实际应用的变更三者关联起来。我们独立计算预期的权重和优化器状态，然后在更新前后于相同的样本上测量损失。我们的评估涵盖 34,000 个合成案例以及 90 次语言模型微调运行，其中包括 50 次参考运行和 40 次案例研究运行。通过比较权重变化，检测到了所有经过测试的反转情况；检查 AdamW 的内部状态也检测到了所有计数器错误，以及 80% 针对各梯度矩的篡改尝试。在全面启用验证的情况下，所有 2,000 个配对的训练损失和所有 100 个记录的检查点对……（摘要原文在此处被截断）

    arXiv:2605.19008v2 Announce Type: replace  Abstract: When a training controller asks an optimizer to take a smaller step, loss may still rise. A learning-rate log alone cannot tell us whether the optimizer followed the instruction or how the model responded.   Learn-by-Wire is a framework for supervising optimizer updates. It links the optimizer's proposal, the controller's decision and the change the training system applies. We independently calculate the expected weights and optimizer state, then measure loss on the same examples before and after the update.   Our evaluation covers 34,000 synthetic cases and 90 fine-tuning runs on language models, including 50 reference runs and 40 case-study runs. Comparing weight changes detected every tested reversal. Checking AdamW's internal state also detected every counter error and 80% of attempted changes to each gradient moment. With verification enabled at full scale, all 2,000 paired training losses and all 100 recorded checkpoint pairs m
    
[^171]: EvoMemBench：从自我进化视角评估智能体记忆能力的基准测试

    EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective

    [https://arxiv.org/abs/2605.18421](https://arxiv.org/abs/2605.18421)

    该论文提出了首个从自我进化视角出发、沿记忆范围与记忆内容两个维度系统评估LLM智能体记忆能力的统一基准EvoMemBench，并通过对比15种记忆方法与长上下文基线，揭示出当前记忆系统尚无通用解决方案。

    

    arXiv:2605.18421v3 公告类型：替换 摘要：近期针对大语言模型（LLM）智能体的基准测试主要评估推理、规划和执行能力。然而，记忆对智能体同样至关重要，因为它使智能体能够随时间推移存储、更新和检索信息。由于现有基准测试缺乏系统评估记忆机制的方法，这一能力至今未被充分评估。本文从自我进化的视角研究智能体记忆，并提出了EvoMemBench——一个沿两个维度组织的统一基准：记忆范围（回合内 vs. 跨回合）和记忆内容（面向知识 vs. 面向执行）。我们在标准化协议下将15种代表性记忆方法与强大的长上下文基线进行了比较。结果表明，当前的记忆系统仍远未达到通用解决方案的水平：长上下文基线依然极具竞争力；记忆在当前上下文不足或任务困难时最有帮助；且没有任何单一方法能够……

    arXiv:2605.18421v3 Announce Type: replace  Abstract: Recent benchmarks for Large Language Model (LLM) agents mainly evaluate reasoning, planning, and execution. However, memory is also essential for agents, as it enables them to store, update, and retrieve information over time. This ability remains under-evaluated, largely because existing benchmarks do not provide a systematic way to assess memory mechanisms. In this paper, we study agent memory from a self-evolving perspective and introduce EvoMemBench, a unified benchmark organized along two axes: memory scope (in-episode vs. cross-episode) and memory content (knowledge-oriented vs. execution-oriented). We compare 15 representative memory methods with strong long-context baselines under a standardized protocol. Results show that current memory systems are still far from a general solution: long-context baselines remain highly competitive, memory helps most when the current context is insufficient or tasks are difficult, and no sing
    
[^172]: 多大语言模型系统表现出稳健的语义坍缩

    Multi-LLM Systems Exhibit Robust Semantic Collapse

    [https://arxiv.org/abs/2605.17193](https://arxiv.org/abs/2605.17193)

    交互式多LLM系统会自发出现稳健的“语义坍缩”现象——词汇虽多样但语义系统性趋同，且十三种干预手段均无法可靠恢复语义多样性。

    

    机器能否产生新内容这一问题已被争论了近两个世纪，从洛夫莱斯断言没有任何引擎能够“创造任何东西”，到图灵提出机器能否放大从外部引入的想法。日益被部署用于自主生成的交互式多LLM系统，从实证角度重新开启了这一问题。我们展示了这类系统表现出语义坍缩，即尽管表面上存在词汇变化，语义表征却发生系统性趋同，且无需再训练或权重更新。该模式在不同模型家族之间以及200至1,000轮的交互中均持续成立。研究测试了13种干预实现方式，涵盖解码参数、提示设计、智能体组成、激活工程和强化学习，均未能可靠地恢复语义多样性。机制分析表明，语义坍缩并不能仅仅归因于所考察的对齐或从众偏差。

    arXiv:2605.17193v4 Announce Type: replace-cross  Abstract: Whether machines can originate novel content has been debated for nearly two centuries, from Lovelace's assertion that no engine can "originate anything" to Turing's question of whether a machine can amplify ideas brought in from outside. Interacting multi-LLM systems, increasingly deployed for autonomous generation, reopen this question empirically. Here we show that such systems exhibit semantic collapse, systematic convergence in semantic representations despite apparent lexical variation, with no retraining or weight updates. The pattern holds across model families and over 200 to 1,000 rounds. Thirteen intervention implementations tested, spanning decoding parameters, prompt design, agent composition, activation engineering, and reinforcement learning, did not reliably restore semantic diversity. Mechanistic analyses suggest that semantic collapse is not solely attributable to the alignment or conformity biases examined he
    
[^173]: OceanPile：面向基础模型的大规模多模态海洋语料库

    OceanPile: A Large-Scale Multimodal Ocean Corpus for Foundation Models

    [https://arxiv.org/abs/2605.00877](https://arxiv.org/abs/2605.00877)

    提出OceanPile——面向海洋基础模型的大规模多模态语料库，通过统一整合声纳、水下图像等多源海洋数据，突破海洋数据碎片化、高噪声、弱标注且缺乏语义对齐的数据瓶颈。

    

    广阔而未被充分探索的海洋在调节全球气候和支持海洋生物多样性方面发挥着关键作用，然而由于根本性的数据瓶颈，人工智能迄今在该领域的影响仍然有限。具体而言，海洋数据高度碎片化地分散于不同来源，并天然呈现出多模态、高噪声和弱标注的特性，缺乏统一的模式与语义对齐。尽管多模态大语言模型（MLLMs）在通用领域取得了巨大成功，但由于缺乏针对海洋环境定制的大规模、良好对齐的多模态数据集，其在海洋科学中的应用受到严重限制。为弥合这一差距，我们提出了OceanPile——一个专为海洋基础模型设计的大规模多模态语料库。它包含三个关键组件：OceanCorpus，一个集成了声纳数据、水下图像、海洋声学等内容的统一数据集合……

    arXiv:2605.00877v3 Announce Type: replace-cross  Abstract: The vast and underexplored ocean plays a critical role in regulating global climate and supporting marine biodiversity, yet artificial intelligence has so far delivered limited impact in this domain due to a fundamental data bottleneck. Specifically, ocean data are highly fragmented across disparate sources and inherently exhibit multi-modal, high-noise, and weakly labeled characteristics, lacking unified schemas and semantic alignment. Although Multimodal Large Language Models (MLLMs) have achieved remarkable success in general domains, their application to ocean science remains severely constrained by the absence of large-scale, well-aligned multimodal datasets tailored to marine environments. To bridge this gap, we introduce OceanPile, a large-scale multimodal corpus designed for ocean foundation models. It comprises three key components: OceanCorpus, a unified collection integrating sonar data, underwater imagery, marine sc
    
[^174]: 初始化决定盆地：面向极端大语言模型量化的高效码本优化

    Initialisation Determines the Basin: Efficient Codebook Optimisation for Extreme LLM Quantization

    [https://arxiv.org/abs/2604.08118](https://arxiv.org/abs/2604.08118)

    该论文揭示了极端量化中贪心顺序初始化因表征压力与顺序码本耦合的相互作用导致不可逆的质量损失，并提出基于Hessian加权马氏距离的输出感知广义EM初始化方法OA-EM，在2比特量化下持续显著降低困惑度。

    

    加性量化借助自由形式的码本，在保持查找表推理的同时实现极端的大语言模型压缩。然而在每权重2比特的条件下，贪心顺序初始化可能导致较大的质量损失，而这种损失无法通过更广泛的分配搜索和PV调优完全消除。我们证明这一失败反映了表征压力与顺序码本耦合之间的相互作用。我们采用 ρ=N/K^M 作为结构压力度量，并提出 OA-EM——一种硬广义EM初始化方法，利用Hessian加权马氏距离来最小化输出感知的重构误差。在四个参数量从3B到14B的模型上，OA-EM持续降低了匹配的PV调优后困惑度。在固定比特率下的对照实验表明，仅凭 ρ 并不能解释对初始化的敏感性；加性码本的数量和规模同样起重要作用。欧氏EM消融实验和曲率诊断表明，所提方法的增益……

    arXiv:2604.08118v2 Announce Type: replace  Abstract: Additive quantization enables extreme LLM compression while preserving lookup-table inference with free-form codebooks. At 2 bits per weight, however, greedy sequential initialisation can cause large quality losses that wider assignment search and PV-tuning do not fully erase. We show that this failure reflects an interaction between representational pressure and sequential codebook coupling. We use $\rho=N/K^M$ as a structural pressure measure and propose OA-EM, a hard generalised-EM initialisation procedure using Hessian-weighted Mahalanobis distance to minimise output-aware reconstruction error. Across four models from 3B to 14B parameters, OA-EM consistently lowers matched post-PV perplexity. Controlled experiments at a fixed bitrate show that $\rho$ alone does not explain sensitivity to initialisation; the number and size of the additive codebooks also matter. A Euclidean-EM ablation and curvature diagnostics show that the gain 
    
[^175]: OdysseyArena：面向长时程、主动与归纳式交互的大语言模型基准测试

    OdysseyArena: Benchmarking Large Language Models For Long-Horizon, Active and Inductive Interactions

    [https://arxiv.org/abs/2602.05843](https://arxiv.org/abs/2602.05843)

    提出OdysseyArena基准，通过形式化四个基元将智能体评估重新聚焦于长时程、主动和归纳式交互，并建立包含120个任务的OdysseyArena-Lite来衡量智能体从经验中自主发现潜在转换规律的能力。

    

    大语言模型的发展催生了能够在复杂环境中自主导航的智能体。然而，现有的评估主要采用演绎范式，即智能体基于显式给定的规则和静态目标来执行任务，且规划时域往往有限。至关重要的是，这忽略了智能体需要自主地从经验中发现潜在转换规律的归纳必要性，而这是实现智能体前瞻能力并维持策略连贯性的基石。为了弥合这一差距，我们提出了OdysseyArena，将智能体评估重新聚焦于长时程、主动和归纳式交互。我们形式化并实例化了四个基元，将抽象的转换动态转化为具体的交互环境。在此基础上，我们建立了用于标准化基准测试的OdysseyArena-Lite，提供了一组120个任务来衡量智能体的归纳（摘要在此处截断）。

    arXiv:2602.05843v3 Announce Type: replace  Abstract: The advancement of Large Language Models (LLMs) has catalyzed the development of autonomous agents capable of navigating complex environments. However, existing evaluations primarily adopt a deductive paradigm, where agents execute tasks based on explicitly provided rules and static goals, often within limited planning horizons. Crucially, this neglects the inductive necessity for agents to discover latent transition laws from experience autonomously, which is the cornerstone for enabling agentic foresight and sustaining strategic coherence. To bridge this gap, we introduce OdysseyArena, which re-centers agent evaluation on long-horizon, active, and inductive interactions. We formalize and instantiate four primitives, translating abstract transition dynamics into concrete interactive environments. Building upon this, we establish OdysseyArena-Lite for standardized benchmarking, providing a set of 120 tasks to measure an agent's induc
    
[^176]: 迷失于空间？视觉语言模型懂得空间关系，却在跨视角间失效

    Lost in Space? VLMs Know Spatial Relations but Lose Them Across Views

    [https://arxiv.org/abs/2601.22228](https://arxiv.org/abs/2601.22228)

    该论文构建了基于真实RGB-D序列的跨视角相机运动推断基准VRRPI-Bench及诊断工具VRRPI-Diag，揭示现有视觉语言模型在跨视角空间理解上普遍处于或低于随机水平，即使最强的GPT-5也仅达0.66 Macro-F1，且空间微调无法弥补该缺陷。

    

    视觉语言模型（VLM）能够识别单张图像中的空间关系，但空间理解并不止步于静态快照：当观察者移动时，即使场景本身未变，物体也会发生位移和朝向变化。VLM能否以粗粒度的自然语言（而非连续位姿）推断出相机在两个有序视角之间的运动方式？我们提出了VRRPI-Bench，一个基于位姿的基准，包含来自真实RGB-D序列的1,513对有序图像，这些序列沿物体中心路径采集，将平移与偏航耦合于受控的视点变化之中；同时提出VRRPI-Diag，通过隔离单一的旋转或平移因子来定位模型失败之处。在对15个VLM的评测中，大多数模型的表现处于或低于随机水平，其中最强的GPT-5也仅达到0.66的Macro-F1。性能在模型规模和单图空间能力上呈非单调变化，且空间微调也无法弥合这一差距。当视角交换时，模型的预测往往无法正确反转。

    arXiv:2601.22228v3 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) can name spatial relations in a single image, but spatial understanding does not end with a static snapshot: as the observer moves, objects shift and reorient even though the scene is unchanged. Can VLMs infer how a camera moved between two ordered views in coarse natural language rather than continuous pose? We introduce VRRPI-Bench, a pose-grounded benchmark of $1{,}513$ ordered image pairs from real RGB-D sequences following object-centric paths that couple translation with yaw across controlled viewpoint changes, and VRRPI-Diag, which isolates a single rotation or translation factor to locate failures. Across $15$ VLMs, most perform at or below chance, and the strongest, GPT-5, reaches only $0.66$ Macro-F1. Performance is non-monotonic in scale and single-image spatial ability, and spatial fine-tuning does not close the gap. Predictions often fail to invert when views are swapped, and controlle
    
[^177]: 找到关键所在：利用演化索引锚定上下文知识以实现迭代检索

    Finding What Matters: Anchoring Context Knowledge with Evolving Indices for Iterative Retrieval

    [https://arxiv.org/abs/2601.16462](https://arxiv.org/abs/2601.16462)

    提出了KAIR框架，通过在迭代检索中逐步演化知识索引来锚定关键证据，引导大语言模型定位重要信息、评估知识充分性并优化后续查询，从而提升多跳场景下RAG的性能。

    

    检索增强生成（RAG）已成为通过引入外部知识来缓解大语言模型（LLM）幻觉的主流范式。然而，现有的RAG系统往往难以有效整合并推理散布在嘈杂检索文档中的关键证据，尤其是在多跳场景下。本文提出了KAIR，一个面向迭代检索的知识锚定（Knowledge Anchoring）框架，它将知识锚定于检索到的内容之中，引导LLM定位关键信息。在迭代检索过程中，KAIR逐步更新知识索引，以锚定检索文档中的显著证据。这一演化索引充当导航性的锚定索引，使LLM能够评估知识的充分性并制定后续的检索查询。最终，KAIR联合利用检索文档与最终确定的锚定索引来生成答案。实验在四个（数据集上验证了方法的有效性）

    arXiv:2601.16462v3 Announce Type: replace  Abstract: Retrieval-Augmented Generation (RAG) has become a dominant paradigm for mitigating hallucinations in Large Language Models (LLMs) by incorporating external knowledge. However, existing RAG systems often struggle to effectively integrate and reason over key evidence scattered across noisy retrieved documents, particularly in multi-hop scenarios. In this paper, we propose KAIR, a Knowledge Anchoring framework for Iterative Retrieval that anchors knowledge within retrieved knowledge to guide LLMs to locate the key information. During iterative retrieval, KAIR progressively updates the knowledge index to anchor salient evidence from retrieved documents. The evolving index serves as a navigational anchoring index that enables the LLM to assess knowledge sufficiency and formulate subsequent retrieval queries. Finally, KAIR generates answers by jointly leveraging the retrieved documents and the finalized anchoring index. Experiments on four
    
[^178]: 关于GPT-5.2、Gemini 3 Pro、Qwen3-VL、Grok 4.1 Fast、Nano Banana Pro和Seedream 4.5的安全报告

    A Safety Report on GPT-5.2, Gemini 3 Pro, Qwen3-VL, Grok 4.1 Fast, Nano Banana Pro, and Seedream 4.5

    [https://arxiv.org/abs/2601.10527](https://arxiv.org/abs/2601.10527)

    该报告对六个前沿AI模型在语言、视觉语言和图像生成三个维度上进行了统一协议下的综合安全评估，揭示了高度不均衡的安全格局，其中GPT-5.2的安全表现最为强劲且均衡。

    

    大语言模型（LLM）和多模态大语言模型（MLLM）的快速发展在语言和视觉领域的推理、感知和生成能力方面带来了重大提升，然而这些进步是否转化为相应的安全性能提升仍不清楚，部分原因是目前的评估较为碎片化，只关注孤立的模态或威胁模型。在本报告中，我们对六个前沿模型——GPT-5.2、Gemini 3 Pro、Qwen3-VL、Grok 4.1 Fast、Nano Banana Pro和Seedream 4.5——进行了综合安全评估，采用统一协议对每个模型在语言、视觉-语言和图像生成方面进行评估，该协议结合了基准测试、对抗攻击、多语言和合规性评估。通过将结果汇总为安全排行榜和模型画像，我们揭示了一个高度不均衡的安全格局：虽然GPT-5.2表现出持续强劲且均衡的性能，但其他模型在基准测试等方面表现出明显的权衡取舍。

    arXiv:2601.10527v3 Announce Type: replace  Abstract: The rapid evolution of Large Language Models (LLMs) and Multimodal Large Language Models (MLLMs) has driven major gains in reasoning, perception, and generation across language and vision, yet whether these advances translate into comparable improvements in safety remains unclear, partly due to fragmented evaluations that focus on isolated modalities or threat models. In this report, we present an integrated safety evaluation of six frontier models--GPT-5.2, Gemini 3 Pro, Qwen3-VL, Grok 4.1 Fast, Nano Banana Pro, and Seedream 4.5--assessing each across language, vision-language, and image generation using a unified protocol that combines benchmark, adversarial, multilingual, and compliance evaluations. By aggregating results into safety leaderboards and model profiles, we reveal a highly uneven safety landscape: while GPT-5.2 demonstrates consistently strong and balanced performance, other models exhibit clear trade-offs across bench
    
[^179]: 自信的幻觉？通过邻域一致性诊断大语言模型的真实性

    Illusions of Confidence? Diagnosing LLM Truthfulness via Neighborhood Consistency

    [https://arxiv.org/abs/2601.05905](https://arxiv.org/abs/2601.05905)

    该论文提出邻域一致性信念（NCB）这一结构化的信念鲁棒性度量，揭示出即使自洽性完美的大模型回答也会在轻微上下文干扰下崩溃，并据此提出了结构感知训练（SAT）来增强模型在扰动下的真实性。

    

    随着大语言模型（LLM）越来越多地被部署到现实场景中，仅凭正确性已经不足够。可靠的部署需要在上下文扰动下保持真实的信念。现有评估主要依赖诸如自洽性之类的逐点置信度，这可能掩盖脆弱的信念。我们证明，即使是那些以完美自洽性回答的事实，在轻微的上下文干扰下也会迅速崩溃。为填补这一空白，我们提出了邻域一致性信念，这是一种信念鲁棒性的结构化度量，用于评估响应在概念邻域内的一致性。为验证NCB的有效性，我们引入了一种新的认知压力测试协议，用于探测输出在上下文干扰下的稳定性。在多个大语言模型上的实验表明，高NCB数据的性能相对更能抵抗干扰。最后，我们提出了结构感知训练

    arXiv:2601.05905v3 Announce Type: replace-cross  Abstract: As Large Language Models (LLMs) are increasingly deployed in real-world settings, correctness alone is insufficient. Reliable deployment requires maintaining truthful beliefs under contextual perturbations. Existing evaluations largely rely on point-wise confidence like Self-Consistency, which can mask brittle belief. We show that even facts answered with perfect self-consistency can rapidly collapse under mild contextual interference. To address this gap, we propose Neighbor-Consistency Belief (NCB), a structural measure of belief robustness that evaluates response coherence across a conceptual neighborhood. To validate the efficiency of NCB, we introduce a new cognitive stress-testing protocol that probes outputs stability under contextual interference. Experiments across multiple LLMs show that the performance of high-NCB data is relatively more resistant to interference. Finally, we present Structure-Aware Training (SAT), w
    
[^180]: 熵均衡采样：面向语言模型解码的无调参截断方法

    Entropy Equilibrium Sampling: Tuning-Free Truncation for Language Model Decoding

    [https://arxiv.org/abs/2512.00789](https://arxiv.org/abs/2512.00789)

    提出了一种基于信息论的无调参解码方法熵均衡采样（EES），通过首次穿越规则动态确定候选集大小，无需调整截断超参数即可在不同温度设置下实现稳健性能，并在保持多样性的同时取得与调优基线相当的准确率。

    

    令牌采样策略对大语言模型（LLM）的文本生成质量具有关键影响。然而，现有方法引入了额外的超参数，需要进行大量调优并增加了部署的复杂性。我们提出了熵均衡采样，这是一种基于信息论的无调参方法，它通过首次穿越规则动态确定候选集的大小：当累积概率质量首次超过top-$k$分布的归一化熵时，停止候选集的扩展，并保留其前缀。我们在多种模型架构和规模下，对推理、数学和开放式生成任务评估了EES。结果表明，EES在不同温度设置下均能保持稳健的性能，无需重新调整截断超参数，在保持多样性的同时，取得了与调优后基线相当的准确率。分析表明，所保留的...

    arXiv:2512.00789v2 Announce Type: replace  Abstract: Token sampling strategies critically influence text generation quality in large language models (LLMs). However, existing methods introduce additional hyperparameters, requiring extensive tuning and complicating deployment. We present Entropy Equilibrium Sampling (EES), a tuning-free approach grounded in information theory that dynamically determines the candidate set size using a first-crossing rule: it stops candidate-set expansion at the first index where cumulative probability mass exceeds the normalized entropy of the top-$k$ distribution and retains the preceding prefix. We evaluate EES on reasoning, mathematical, and open-ended generation tasks across multiple model architectures and scales. Our results show that EES achieves robust performance across temperature settings without retuning truncation hyperparameters, delivering competitive accuracy with tuned baselines while maintaining diversity. Analysis reveals that the reta
    
[^181]: 面向低资源语言的大语言模型鲁棒多语言自适应研究

    Toward Robust Multilingual Adaptation of LLMs for Low-Resource Languages

    [https://arxiv.org/abs/2510.14466](https://arxiv.org/abs/2510.14466)

    提出了LiRA即插即用框架，通过Arca锚定表示组合架构和LaSR语言耦合语义推理器两个组件，仅需轻量级微调即可增强大语言模型在低资源语言上的表示稳定性与跨语言理解、检索和推理能力。

    

    大语言模型（LLM）在低资源语言上的表现仍然不佳，主要原因在于训练数据有限、翻译噪声以及不稳定的跨语言对齐。为应对这些挑战，我们提出了LiRA（面向大语言模型的语言鲁棒锚定）——一个即插即用的框架，只需在现有预训练骨干模型之上进行轻量级微调。LiRA通过结合两个关键组件来联合优化表示稳定性与跨语言语义一致性：Arca（锚定表示组合架构），通过基于锚点的对齐和协同编码，将低资源语言的输入对齐到共享的英语语义空间；以及LaSR（语言耦合语义推理器），一个轻量级、语言感知的输出头，通过一致性正则化实现统一的跨语言理解、检索与推理。我们在理论上证明，在受控的锚定误差和翻译噪声条件下……（原文摘要在此处被截断）

    arXiv:2510.14466v4 Announce Type: replace-cross  Abstract: Large language models (LLMs) continue to struggle with low-resource languages, primarily due to limited training data, translation noise, and unstable cross-lingual alignment. To address these challenges, we propose LiRA (Linguistic Robust Anchoring for LLMs)-a plug-and-play framework that requires only lightweight fine-tuning on top of existing pretrained backbones. LiRA jointly optimizes representation stability and cross-lingual semantic consistency by combining two key components: Arca (Anchored Representation Composition Architecture), which aligns low-resource inputs to a shared English semantic space through anchor-based alignment and collaborative encoding; and LaSR (Language-coupled Semantic Reasoner), a lightweight, language-aware head that enforces consistency regularization for unified cross-lingual understanding, retrieval, and reasoning. We theoretically show that under controlled anchoring error and translation-i
    
[^182]: 重新审视熵正则化：自适应系数释放其在LLM强化学习中的潜力

    Revisiting Entropy Regularization: Adaptive Coefficient Unlocks Its Potential for LLM Reinforcement Learning

    [https://arxiv.org/abs/2510.10959](https://arxiv.org/abs/2510.10959)

    本文提出自适应熵正则化框架，通过动态调整熵系数维持策略熵在适度范围内，有效解决了RLVR训练中的熵坍缩问题，释放了熵正则化在大语言模型强化学习中的真正潜力。

    

    推理能力已成为大语言模型（LLM）的一项关键能力，而可验证奖励强化学习（RLVR）已成为提升该能力的重要范式。然而，RLVR训练常常面临策略熵坍缩问题，即策略变得过度确定性，阻碍了探索并限制了推理性能。虽然熵正则化是一种常见的补救措施，但其有效性对固定系数高度敏感，使其在不同任务和模型上的表现不稳定。在本工作中，我们重新审视了RLVR中的熵正则化，并论证其潜力在很大程度上被低估了。我们的分析表明：（i）不同难度的任务需要不同的探索强度，（ii）平衡的探索可能需要将策略熵维持在低于其初始水平的适中范围内。因此，我们提出了自适应熵正则化——一个动态调整的框架

    arXiv:2510.10959v4 Announce Type: replace-cross  Abstract: Reasoning ability has become a defining capability of Large Language Models (LLMs), with Reinforcement Learning with Verifiable Rewards (RLVR) emerging as a key paradigm to enhance it. However, RLVR training often suffers from policy entropy collapse, where the policy becomes overly deterministic, hindering exploration and limiting reasoning performance. While entropy regularization is a common remedy, its effectiveness is highly sensitive to the fixed coefficient, making it unstable across tasks and models. In this work, we revisit entropy regularization in RLVR and argue that its potential has been largely underestimated. Our analysis shows that (i) tasks of varying difficulty demand distinct exploration intensities, and (ii) balanced exploration may require the policy entropy to be maintained within a moderate range below its initial level. Therefore, we propose Adaptive Entropy Regularization (AER)--a framework that dynamic
    
[^183]: OceanGym：面向水下具身智能体的基准测试环境

    OceanGym: A Benchmark Environment for Underwater Embodied Agents

    [https://arxiv.org/abs/2509.26536](https://arxiv.org/abs/2509.26536)

    OceanGym是首个面向水下具身智能体的综合性基准环境，涵盖八个真实任务领域和基于多模态大语言模型的统一智能体框架，实验揭示当前最先进的智能体与人类专家之间仍存在显著差距。

    

    我们提出了OceanGym，这是首个面向海洋水下具身智能体的综合性基准测试环境，旨在推动人工智能在最苛刻的真实环境之一中的发展。与陆地或空中领域不同，水下环境带来了极端的感知与决策挑战，包括低能见度和动态洋流，使得智能体的有效部署异常困难。OceanGym涵盖八个真实的任务领域，以及一个由多模态大语言模型（MLLM）驱动的统一智能体框架，该框架集成了感知、记忆和序列决策能力。智能体需要理解光学和声呐数据，自主探索复杂环境，并在这些恶劣条件下完成长程目标。大量实验表明，最先进的MLLM驱动智能体与人类专家之间存在显著差距，凸显了感知、规划等能力方面持续存在的困难。

    arXiv:2509.26536v3 Announce Type: replace  Abstract: We introduce OceanGym, the first comprehensive benchmark for ocean underwater embodied agents, designed to advance AI in one of the most demanding real-world environments. Unlike terrestrial or aerial domains, underwater settings present extreme perceptual and decision-making challenges, including low visibility, dynamic ocean currents, making effective agent deployment exceptionally difficult. OceanGym encompasses eight realistic task domains and a unified agent framework driven by Multi-modal Large Language Models (MLLMs), which integrates perception, memory, and sequential decision-making. Agents are required to comprehend optical and sonar data, autonomously explore complex environments, and accomplish long-horizon objectives under these harsh conditions. Extensive experiments reveal substantial gaps between state-of-the-art MLLM-driven agents and human experts, highlighting the persistent difficulty of perception, planning, and 
    
[^184]: 对话DNA：人类与AI对话的视觉语言与交互式图集

    Conversational DNA: A Visual Language and Interactive Atlas of Human and AI Dialogue

    [https://arxiv.org/abs/2508.07520](https://arxiv.org/abs/2508.07520)

    本文提出“对话DNA”，一种通过说话者链、话步标记和有向配对来可视化人类与AI对话结构的视觉语言与交互式图集，其引入的目标对应关系使对话结构检索的precision@5从58.8%显著提升至77.2%。

    

    当对话参与者彼此交叉说话时，是什么让对话保持完整？主题图谱提供了一种视角，但贡献之间的关系仍难以检视。我们提出了对话DNA（Conversational DNA），一种用于探索人类与AI对话的视觉语言和交互式图集。说话者链保留参与信息，交流基础标记话步，有向配对将回应连接到其目标。可调节的螺旋几何结构使说话者切换、回应距离和贡献长度清晰可见。在包含157万条源记录的八个语料库中，该图集映射了151,489个已索引的对话片段，并将群组比较与源转录文本、局部结构对齐以及记录的备选回复相连接。在189个留出的Molweni模式查询中，添加目标对应关系使精确标注结构的precision@5从58.8%提升至77.2%。案例解读展示了交错的参与模式。

    arXiv:2508.07520v2 Announce Type: replace-cross  Abstract: What makes a conversation hold together when its participants speak across one another? Topic maps offer one view, but they leave the relationships between contributions difficult to inspect. We present Conversational DNA, a visual language and interactive atlas for exploring human and AI dialogue. Speaker strands preserve participation, communicative bases mark moves, and directed pairings connect responses to their targets. Adjustable helix geometry makes speaker switching, response distance, and contribution length visible. Across eight corpora containing 1.57 million source records, the atlas maps 151,489 indexed episodes and connects cohort comparison to source transcripts, local structural alignment, and recorded reply alternatives. On 189 held-out Molweni motif queries, adding target correspondence improves precision@5 from 58.8% to 77.2% for exact annotated structure. Case readings illustrate interleaved participation, 
    
[^185]: 针对语言现象诊断的自然语言理解基准测试综述：为什么不标准化诊断基准？

    Survey of NLU Benchmarks Diagnosing Linguistic Phenomena: Why not Standardize Diagnostics Benchmarks?

    [https://arxiv.org/abs/2507.20419](https://arxiv.org/abs/2507.20419)

    本文全面综述了英语、阿拉伯语和多语言NLU基准测试中的诊断数据集及其覆盖的语言现象，比较了各基准测试的优势与局限，并呼吁对诊断基准进行标准化。

    

    自然语言理解（NLU）是自然语言处理（NLP）中的一项基础任务。近年来，对NLU能力的评估已成为一个热门研究话题，吸引了众多研究者，催生了大量基准测试的开发。这些基准测试包含各种任务和数据集，旨在通过公开排行榜来评估预训练模型的表现。值得注意的是，其中一些基准测试包含专门设计的诊断数据集，用于跨广泛语言现象的调查研究与细粒度错误分析。本综述全面回顾了现有的英语、阿拉伯语和多语言NLU基准测试，特别关注其诊断数据集及所涵盖的语言现象。我们对这些基准测试进行了详细的比较和分析，突出了它们在评估NLU任务和提供深入错误分析方面的优势与局限性。

    arXiv:2507.20419v2 Announce Type: replace-cross  Abstract: Natural Language Understanding (NLU) is a basic task in Natural Language Processing (NLP). The evaluation of NLU capabilities has become a trending research topic that attracts researchers in the last few years, resulting in the development of numerous benchmarks. These benchmarks include various tasks and datasets in order to evaluate the results of pretrained models via public leaderboards. Notably, several benchmarks contain diagnostics datasets designed for investigation and fine-grained error analysis across a wide range of linguistic phenomena. This survey provides a comprehensive review of available English, Arabic, and Multilingual NLU benchmarks, with a particular emphasis on their diagnostics datasets and the linguistic phenomena they covered. We present a detailed comparison and analysis of these benchmarks, highlighting their strengths and limitations in evaluating NLU tasks and providing in-depth error analysis. Wh
    
[^186]: ZINA：多模态细粒度幻觉检测与编辑

    ZINA: Multimodal Fine-grained Hallucination Detection and Editing

    [https://arxiv.org/abs/2506.13130](https://arxiv.org/abs/2506.13130)

    该论文提出了多模态细粒度幻觉检测与编辑的新任务及ZINA方法，能够细粒度识别多模态大语言模型的幻觉片段、将错误分为六类并给出修改建议，并构建了VisionHall数据集用于该任务的训练与评估。

    

    多模态大语言模型（MLLMs）经常产生幻觉，即输出偏离视觉内容。鉴于这些幻觉可能呈现多种形式，在细粒度层面检测幻觉对于全面的评估与分析至关重要。为此，我们提出了一个针对多模态大语言模型的多模态细粒度幻觉检测与编辑的新任务。此外，我们提出了ZINA这一新颖方法，它能够在细粒度层面识别幻觉片段，将其错误类型划分为六个类别，并提出适当的修改建议。为了训练和评估该任务的模型，我们构建了VisionHall数据集，其中包含来自十二个多模态大语言模型的6.9k条输出（由211名标注者人工标注），以及利用基于图的方法生成的2万条合成样本，该方法能够捕捉错误类型之间的依赖关系。我们证明了ZINA优于现有方法，包括GPT-4o和Llama-3.2。

    arXiv:2506.13130v3 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) often generate hallucinations, where the output deviates from the visual content. Given that these hallucinations can take diverse forms, detecting hallucinations at a fine-grained level is essential for comprehensive evaluation and analysis. To this end, we propose a novel task of multimodal fine-grained hallucination detection and editing for MLLMs. Moreover, we propose ZINA, a novel method that identifies hallucinated spans at a fine-grained level, classifies their error types into six categories, and suggests appropriate refinements. To train and evaluate models for this task, we construct VisionHall, a dataset comprising 6.9k outputs from twelve MLLMs manually annotated by 211 annotators, and 20k synthetic samples generated using a graph-based method that captures dependencies among error types. We demonstrated that ZINA outperformed existing methods, including GPT-4o and Llama-3.2,
    
[^187]: HAIC：利用更好的字幕描述提升多模态大语言模型的人类动作理解与生成能力

    HAIC: Improving Human Action Understanding and Generation with Better Captions for Multi-modal Large Language Models

    [https://arxiv.org/abs/2502.20811](https://arxiv.org/abs/2502.20811)

    提出两阶段数据标注流程，构建了高质量人类动作视频字幕训练集HAICTrain（126K视频-字幕对）和评测集HAICBench（412个视频-字幕对及2000个问答对），以提升多模态大语言模型对人类动作的理解与生成能力。

    

    近期的多模态大语言模型（MLLM）在视频理解方面取得了巨大进展。然而，它们在涉及人类动作的视频上的表现仍受限于高质量数据的缺乏。为解决这一问题，我们提出了一个两阶段的数据标注流程。首先，我们设计了从互联网上收集包含清晰人类动作视频的策略。其次，视频以标准化的字幕格式进行标注，该格式使用人物属性来区分不同个体，并按时间顺序详细描述他们的动作和互动。通过该流程，我们整理了两个数据集，即HAICTrain和HAICBench。HAICTrain包含126K个由Gemini-Pro生成并经人工验证的视频-字幕对，用于训练。同时，HAICBench包含412个人工标注的视频-字幕对和2000个问答对，用于对人类动作理解进行全面评估。实验结果表明……

    arXiv:2502.20811v3 Announce Type: replace-cross  Abstract: Recent Multi-modal Large Language Models (MLLMs) have made great progress in video understanding. However, their performance on videos involving human actions is still limited by the lack of high-quality data. To address this, we introduce a two-stage data annotation pipeline. First, we design strategies to accumulate videos featuring clear human actions from the Internet. Second, videos are annotated in a standardized caption format that uses human attributes to distinguish individuals and chronologically details their actions and interactions. Through this pipeline, we curate two datasets, namely HAICTrain and HAICBench. \textbf{HAICTrain} comprises 126K video-caption pairs generated by Gemini-Pro and verified for training purposes. Meanwhile, \textbf{HAICBench} includes 412 manually annotated video-caption pairs and 2,000 QA pairs, for a comprehensive evaluation of human action understanding. Experimental results demonstrate
    
[^188]: 从新闻网站的多记录网页中进行信息提取

    Multi-Record Web Page Information Extraction From News Websites

    [https://arxiv.org/abs/2502.14625](https://arxiv.org/abs/2502.14625)

    本文创建了首个面向俄语新闻列表页信息提取任务的大规模开放数据集，包含13,120个网页，在规模、复杂性及属性多样性上显著超越现有数据集，填补了多记录列表页研究的空白。

    

    本文专注于从包含大量记录的网页中提取信息的问题，这一任务在海量网络数据时代的重要性日益增长。近年来，神经网络方法的发展提高了从网页中提取信息的质量。然而，大多数研究和数据集都针对详细页面进行研究。这使得多记录“列表页”相对缺乏研究，尽管它们广泛存在且具有重要的实际意义。为了弥补这一研究空白，我们创建了一个专门为列表页设计的大规模、开放获取的数据集。这是俄语中首个针对此任务的数据集。我们的数据集包含13,120个带有新闻列表的网页，在规模和复杂性上都显著超过现有数据集。我们的数据集包含各种类型的属性，包括可选属性和多值属性，真实地反映了现实世界中列表页的特征。

    arXiv:2502.14625v2 Announce Type: replace  Abstract: In this paper, we focused on the problem of extracting information from web pages containing many records, a task of growing importance in the era of massive web data. Recently, the development of neural network methods has improved the quality of information extraction from web pages. Nevertheless, most of the research and datasets are aimed at studying detailed pages. This has left multi-record "list pages" relatively understudied, despite their widespread presence and practical significance. To address this gap, we created a large-scale, open-access dataset specifically designed for list pages. This is the first dataset for this task in the Russian language. Our dataset contains 13,120 web pages with news lists, significantly exceeding existing datasets in both scale and complexity. Our dataset contains attributes of various types, including optional and multi-valued, providing a realistic representation of real-world list pages. 
    
[^189]: NewsXLM：一个用于新闻网页信息提取的多语言数据集与模型

    NewsXLM: A Multilingual Dataset and Model for Information Extraction from News Web Pages

    [https://arxiv.org/abs/2502.02167](https://arxiv.org/abs/2502.02167)

    该论文提出了首个大规模多语言新闻网页属性提取数据集NewsXLM，涵盖56种语言、759个网站的29,081个标注页面，并附带模型评估，突破了现有提取方法仅适用于英文的局限。

    

    本文研究跨多种语言的新闻文章网页属性自动提取这一挑战。从新闻网页中自动提取结构化信息，对于多语言网页挖掘、聚合和分析应用至关重要。近期的神经网络方法虽然在英文网页提取数据集上表现有效，但由于其是在英文数据上预训练的，限制了其在其他语言上的适用性。我们提出了首个用于新闻网页属性提取的大规模多语言数据集，包含来自56种语言、759个网站的29,081个已标注页面。每个页面包含针对最多五个关键属性（标题、发布日期、正文、作者和标签）的DOM节点链接标注，同时还提供HTML和MHTML源文件、英文翻译版本、截图以及节点级渲染元数据。我们评估了多种开源提取方法，包括启发式工具和现代……

    arXiv:2502.02167v2 Announce Type: replace  Abstract: This paper addresses the challenge of automatically extracting attributes from news article web pages across multiple languages. Automatic extraction of structured information from news web pages is crucial for multilingual web mining, aggregation, and analytics applications. Recent neural approaches, while effective on web page extraction datasets in English, are pre-trained on English data, limiting their applicability to other languages. We present the first large-scale multilingual dataset for news web page attribute extraction, containing 29,081 annotated pages from 759 websites across 56 languages. Each page includes DOM-node-linked annotations for up to five key attributes (title, publication date, text, authors, and tags), together with HTML and MHTML sources, English-translated versions, screenshots, and node-level render metadata. We evaluate a variety of open-source extraction methods, including heuristic tools and modern 
    
[^190]: 生成式富有表现力的对话语音合成

    Generative Expressive Conversational Speech Synthesis

    [https://arxiv.org/abs/2407.21491](https://arxiv.org/abs/2407.21491)

    该论文提出GPT-Talker——一种利用GPT将多轮对话的多模态历史信息建模为离散token序列的生成式会话语音合成系统，无需复杂架构设计即可生成风格恰当、自然且富有表现力的对话语音。

    

    会话语音合成旨在在用户-智能体对话场景中，以恰当的说话风格来表达目标话语。现有的CSS方法采用有效的多模态上下文建模技术来实现共情理解与表达。然而，这些方法通常需要设计复杂的网络架构并对其中的模块进行细致的优化。此外，由于受限于包含脚本化录音风格的小规模数据集，它们往往无法模拟真实自然的对话风格。为了解决上述问题，我们提出了一种新颖的生成式富有表现力的CSS系统，称为GPT-Talker。我们将多轮对话历史的多模态信息转换为离散的token序列，并无缝地将它们整合起来，形成全面的用户-智能体对话上下文。借助GPT的强大能力，我们基于整合后的上下文预测包含语义和风格知识的token序列……

    arXiv:2407.21491v3 Announce Type: replace  Abstract: Conversational Speech Synthesis (CSS) aims to express a target utterance with the proper speaking style in a user-agent conversation setting. Existing CSS methods employ effective multi-modal context modeling techniques to achieve empathy understanding and expression. However, they often need to design complex network architectures and meticulously optimize the modules within them. In addition, due to the limitations of small-scale datasets containing scripted recording styles, they often fail to simulate real natural conversational styles. To address the above issues, we propose a novel generative expressive CSS system, termed GPT\-Talker. We transform the multimodal information of the multi-turn dialogue history into discrete token sequences and seamlessly integrate them to form a comprehensive user-agent dialogue context. Leveraging the power of GPT, we predict the token sequence, that includes both semantic and style knowledge, o
    
[^191]: ALTO：一种用于复合AI系统的高效网络编排器

    ALTO: An Efficient Network Orchestrator for Compound AI Systems

    [https://arxiv.org/abs/2403.04311](https://arxiv.org/abs/2403.04311)

    ALTO是一个网络编排器，针对生成语言模型的优化机会，实现了高吞吐量和低延迟，同时解决了流式中间输出的两个新挑战：正确性和负载平衡。

    

    我们提出了ALTO，一种用于有效为诸如语言模型管道之类的复合AI系统提供服务的网络编排器。ALTO通过利用生成语言模型特有的优化机会：流式中间输出，实现了高吞吐量和低延迟。由于语言模型逐个生成token的输出，ALTO在可能时暴露了在阶段之间流式传输中间输出的机会。我们强调了在跨分布式管道阶段实例之间流式传输中间数据时出现的两个新挑战：正确性和负载平衡。我们还提出了聚合感知路由接口和分布式提示感知调度以应对这些挑战的需求。我们在一个复杂的聊天机器人验证管道上展示了ALTO部分输出流式传输的影响，将吞吐量提高了最多3倍，同时将固定延迟目标设置为4秒/请求，还减少了尾延迟。

    arXiv:2403.04311v1 Announce Type: new  Abstract: We present ALTO, a network orchestrator for efficiently serving compound AI systems such as pipelines of language models. ALTO achieves high throughput and low latency by taking advantage of an optimization opportunity specific to generative language models: streaming intermediate outputs. As language models produce outputs token by token, ALTO exposes opportunities to stream intermediate outputs between stages when possible. We highlight two new challenges of correctness and load balancing which emerge when streaming intermediate data across distributed pipeline stage instances. We also motivate the need for an aggregation-aware routing interface and distributed prompt-aware scheduling to address these challenges. We demonstrate the impact of ALTO's partial output streaming on a complex chatbot verification pipeline, increasing throughput by up to 3x for a fixed latency target of 4 seconds / request while also reducing tail latency by 1
    
[^192]: 朝着全面的越南语检索增强生成和大型语言模型迈进

    Towards Comprehensive Vietnamese Retrieval-Augmented Generation and Large Language Models

    [https://arxiv.org/abs/2403.01616](https://arxiv.org/abs/2403.01616)

    该论文旨在推动越南语言理解和生成方面的进展，通过开发和分享开放数据集和预训练模型，特别是针对越南语检索增强生成和大型语言模型。

    

    这篇论文通过开发和传播用于越南语检索增强生成（RAG）和大型语言模型（LLMs）的开放数据集和预训练模型，展示了我们在推动越南语言理解和生成水平方面的贡献。

    arXiv:2403.01616v1 Announce Type: new  Abstract: This paper presents our contributions towards advancing the state of Vietnamese language understanding and generation through the development and dissemination of open datasets and pre-trained models for Vietnamese Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs).
    
[^193]: AliCG：面向阿里巴巴语义搜索的细粒度可演化概念图构建

    AliCG: Fine-grained and Evolvable Conceptual Graph Construction for Semantic Search at Alibaba

    [https://arxiv.org/abs/2106.01686](https://arxiv.org/abs/2106.01686)

    AliCG是阿里巴巴部署的概念图构建框架，通过对齐共识自举提取细粒度概念、低资源短语挖掘获取长尾概念，并基于用户行为估计概念分布以动态演化更新概念图，从而支撑语义搜索。

    

    概念图是知识图谱的一种特殊类型，在语义搜索中发挥着重要作用。先前的概念图构建方法通常从正式文本中提取高频、粗粒度且时间不变的概念。然而在实际应用中，有必要提取低频、细粒度且随时间变化的概念知识，并以演化的方式构建分类体系。本文介绍了一种在阿里巴巴实施和部署概念图的方法。具体而言，我们提出了一个名为AliCG的框架，该框架能够：a) 通过新颖的对齐共识自举方法提取细粒度概念；b) 通过新颖的低资源短语挖掘方法挖掘长尾概念；c) 通过基于显式和隐式用户行为的概念分布估计方法动态更新图。该框架已部署于阿里巴巴UC浏览器。

    arXiv:2106.01686v3 Announce Type: replace  Abstract: Conceptual graphs, which is a particular type of Knowledge Graphs, play an essential role in semantic search. Prior conceptual graph construction approaches typically extract high-frequent, coarse-grained, and time-invariant concepts from formal texts. In real applications, however, it is necessary to extract less-frequent, fine-grained, and time-varying conceptual knowledge and build taxonomy in an evolving manner. In this paper, we introduce an approach to implementing and deploying the conceptual graph at Alibaba. Specifically, We propose a framework called AliCG which is capable of a) extracting fine-grained concepts by a novel bootstrapping with alignment consensus approach, b) mining long-tail concepts with a novel low-resource phrase mining approach, c) updating the graph dynamically via a concept distribution estimation method based on implicit and explicit user behaviors. We have deployed the framework at Alibaba UC Browser.
    
[^194]: 《低秩适应的表达能力》

    The Expressive Power of Low-Rank Adaptation. (arXiv:2310.17513v1 [cs.LG])

    [http://arxiv.org/abs/2310.17513](http://arxiv.org/abs/2310.17513)

    本文分析了低秩适应（LoRA）的表达能力，证明了对于全连接神经网络，当LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度）时，LoRA可以使任何模型f准确表示任何较小的目标模型f。对于Transformer网络，通过rank-（嵌入大小/ 2）的LoRA适配器可以使任何模型适应于相同大小的目标模型。

    

    低秩适应（LoRA）是一种参数高效的微调方法，利用矩阵的低秩适应性，在微调预训练模型（如大型语言模型和扩散模型）中得到了广泛应用。尽管在实践中取得了巨大成功，但是LoRA的理论基础在很大程度上尚未得到探索。本文通过从理论角度分析LoRA的表达能力，首次尝试弥合这一差距。我们证明了对于全连接神经网络，如果LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度），则LoRA可以使任何模型f准确表示任何较小的目标模型f。当LoRA-rank低于阈值时，我们还量化了逼近误差。对于Transformer网络，我们证明任何模型可以通过rank-（嵌入大小/ 2）的LoRA适配器适应于相同大小的目标模型。

    Low-Rank Adaptation (LoRA), a parameter-efficient fine-tuning method that leverages low-rank adaptation of weight matrices, has emerged as a prevalent technique for fine-tuning pre-trained models such as large language models and diffusion models. Despite its huge success in practice, the theoretical underpinnings of LoRA have largely remained unexplored. This paper takes the first step to bridge this gap by theoretically analyzing the expressive power of LoRA. We prove that, for fully connected neural networks, LoRA can adapt any model $f$ to accurately represent any smaller target model $\overline{f}$ if LoRA-rank $\geq(\text{width of }f) \times \frac{\text{depth of }\overline{f}}{\text{depth of }f}$. We also quantify the approximation error when LoRA-rank is lower than the threshold. For Transformer networks, we show any model can be adapted to a target model of the same size with rank-$(\frac{\text{embedding size}}{2})$ LoRA adapters.
    

