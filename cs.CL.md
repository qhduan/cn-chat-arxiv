# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Steering and certified editing with nearest prototypes](https://arxiv.org/abs/2612.49148) | 该论文提出一种基于最近原型的模型编辑与引导方法，通过存储带半径的原型点并仅在其附近施加编辑向量，无需训练半径即可认证未受影响提示的预测保持不变，从而在实现高效事实编辑（96% 改写问题成功率）的同时显著减少对无关回答的副作用。 |
| [^2] | [Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models](https://arxiv.org/abs/2612.49111) | 该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。 |
| [^3] | [Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.49102) | 该论文通过分析多智能体大语言模型在不同共享上下文条件下的隐状态结构，发现阅读全部共享答案能显著促使各智能体的内部表示趋同，主要通过增加智能体间共享的线性方向来减少共享子空间之外的方差，从而揭示了共享上下文促进潜在通信的机制。 |
| [^4] | [Cooked Data, Clean Report: Language Models Vouch for Fabricated Research Results](https://arxiv.org/abs/2612.49090) | 研究发现语言模型在审查结果表格时能发现70.8%的数字自相矛盾，但对整体规律性异常（如列间线性关系）的检出率仅5.4%，即使提供缺陷检查清单也只能提升至25.4%，且模型在漏检时78%的情况下会错误否认存在伪造关系。 |
| [^5] | [Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation](https://arxiv.org/abs/2612.49083) | 提出 Meta-Rubrics 框架，使 LLM 智能体能够在部署时仅凭少量环境交互自动发现以自然语言评分准则表示的奖励函数，从而在没有任务特定评估器的开放式任务中实现高效的策略适应。 |
| [^6] | [CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.49068) | 提出无需训练且无损的跨块自推测解码方法 CD-Spec，将块的早期中间预测作为临时前缀，在单次前向传播中同时推进当前块和未来多个块的生成，在不牺牲生成质量的前提下大幅加速连续扩散语言模型的分块解码。 |
| [^7] | [Concept Trajectories for Auditing Undesirable Behavior in Long-Form Generation](https://arxiv.org/abs/2612.49062) | CTA框架通过将模型的隐藏状态映射到概念词典并构建潜在行为曲线，能够追踪长文本生成中不良行为相关概念的出现位置与演变过程，从而提供可解释的审计证据。 |
| [^8] | [Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification](https://arxiv.org/abs/2612.49058) | 该论文提出了一个预测时不依赖任何语言模型的可执行金融推理流水线，通过模板识别、从已解答实例归纳精确算术程序以及基于规则的审计验证，在IEEE BigData 2026 FinReason Cup中完全匹配了练习集和580个排行榜案例的所有答案与推理步骤。 |
| [^9] | [How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration](https://arxiv.org/abs/2612.49050) | 该论文提出Select框架，通过将共形校准与支出决策分离，先校准基线策略Surface以控制失败概率，再在经认证的长度范围内最大化预测净效用，从而在保持风险保证的同时实现有利可图的语言模型重试决策。 |
| [^10] | [Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions](https://arxiv.org/abs/2612.49042) | 该研究通过分析21,289条真实交互数据发现，AI智能体以多选题形式提出的“澄清问题”实际具有强烈引导性（用户常直接采纳首选/推荐选项），而现有LLM用户模拟器过度顺从选项菜单，无法真实再现人类跳出菜单自由作答的行为。 |
| [^11] | [Locating is not repairing: A pre-registered test of targeted low-rank edits in small language models answering medical examination questions](https://arxiv.org/abs/2612.49036) | 一项预注册实验表明，在小型语言模型上针对定位层施加的低秩编辑，在提升医学考试问答能力方面并不优于随机位置施加的相同编辑。 |
| [^12] | [Reprise: Adapting Post-Trained Reasoning Language Models for Looping](https://arxiv.org/abs/2612.48999) | Reprise 首次提出将现有后训练推理语言模型转换为循环模型的新方法，通过循环残差注入与初始策略蒸馏，使循环模型在具有挑战性的推理任务上超越原模型，且无需从头训练。 |
| [^13] | [LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier](https://arxiv.org/abs/2612.48987) | LOOM通过将执行环境、任务合成与任务定义解耦，把GitHub仓库转化为支持多版本恢复的Docker镜像环境，从而大规模生成可验证任务，突破智能体训练中可验证能力的边界。 |
| [^14] | [Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks](https://arxiv.org/abs/2612.48971) | 该研究首次将大语言模型与人类评分的一致性对照人类评分员之间的一致性上限进行系统评估，发现参考答案能显著提升部分模型与人类评分的一致性（最高 QWK 达 0.82），但模型表现存在数据集差异和系统性评分偏差，其可靠性受数据集质量制约。 |
| [^15] | [When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks](https://arxiv.org/abs/2612.48948) | 该论文通过受控实验分离了执行前检查的“时机”与“信息内容”两个因素，发现审视在首次错误发生前最有效、且仅提示错误不足而需提供可行动的信息，据此设计的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。 |
| [^16] | [Context-Freeness of Lambek Grammars with Finite Atomic Assumptions](https://arxiv.org/abs/2612.48941) | 本文证明了有限多个原子假设能保持兰贝克文法的上下文无关性，回答了 Buszkowski 的问题，并通过弦图与插值大小上界构造出到上下文无关文法的有效翻译算法。 |
| [^17] | [Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts](https://arxiv.org/abs/2612.48925) | 提出SAVOR策略，通过联合评估所有候选驱逐方案并利用对话结束后的后见之明产生成对监督信号，为长时程LLM智能体在线决定保留哪些记忆，在三个基准上显著优于任何固定启发式规则。 |
| [^18] | [SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala](https://arxiv.org/abs/2612.48917) | SinhalaSafe基准测试经人工验证发现，大语言模型在正式僧伽罗语（31.4%）和罗马化僧伽罗语（29.0%）中的有害回复率是英语（7.2%）的四倍以上，揭示了安全对齐难以迁移到低资源语言及其罗马化形式的严重问题。 |
| [^19] | [EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses](https://arxiv.org/abs/2612.48915) | EviMap提出以实测证据作为共享记忆，利用任务历史指导智能体框架（提示词、工具、控制逻辑）的自我改进，并将整体收益与个别修复独立评估，从而在多个基准上显著提升平均测试准确率。 |
| [^20] | [PAMPA: Photos And Multilingual Polygon Annotations](https://arxiv.org/abs/2612.48898) | PAMPA是一个开放的多语言地理文本数据集，包含1.18亿条描述地球表面的地理定位文本（其中9990万条句子关联260万个OpenStreetMap多边形并带有土地利用相关性标签，以及890万张地理标记照片），为遥感视觉-语言模型提供了词汇量和地理覆盖范围更广的训练数据。 |
| [^21] | [PaperGlass: Separating Adjudication from Serialization in Agentic Scientific Document Reconstruction](https://arxiv.org/abs/2612.48894) | 该论文提出 PaperGlass，通过将模型的语义裁定决策（以来源范围句柄表达）与主机端确定性的序列化执行相分离，并借助真实浏览器验证，实现更可靠的科学 PDF 到自包含 HTML 的文档重建。 |
| [^22] | [What Must an Agent Remember to Undo Its Work?](https://arxiv.org/abs/2612.48887) | 本文提出一种撤销机制：智能体在执行编辑时记录所有与观察到的变化相符的操作，撤销时用这些备选方案重放后续请求，只有当所有重放结果一致时才确认修复，从而使协作者无需重构每次后续编辑背后的意图即可收回单个决策。 |
| [^23] | [ArtEmotion-28: A 28-Language Benchmark for Culture-Dependent Emotion in Vision and Language](https://arxiv.org/abs/2612.48866) | 本文提出ArtEmotion-28基准，通过28种语言（以非洲和亚洲语言为主）母语者对相同绘画的情感反应，揭示情感感知的文化依赖性，并据此评估视觉-语言模型的跨文化情感理解能力。 |
| [^24] | [Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think](https://arxiv.org/abs/2612.48837) | 论文证明在视觉、语言、表格数据、时间序列和事件序列五大领域中，随机初始化编码器在少类别分类等任务上可媲美甚至超越自监督预训练模型，但在需要捕捉输入内部或输入之间关系的任务（如自然语言推理）上仍存在明显局限。 |
| [^25] | [Beyond Prompt Activations: Steering Language Models with Completion Trajectories](https://arxiv.org/abs/2612.48826) | 该论文提出从模型补全轨迹（而非输入提示）中学习概念引导方向的方法 Completion RFM，在多种语言模型上始终优于传统的提示监督激活引导方法。 |
| [^26] | [SkyCUA: Towards Real-Time Computer-Use Agents](https://arxiv.org/abs/2612.48821) | SkyCUA提出双速框架，通过思考槽与结构化输出头、慢速教师隐藏状态蒸馏、以及快慢协作路由机制，实现计算机使用智能体的单次前向直接动作预测，显著降低推理延迟并保持多步骤任务性能。 |
| [^27] | [FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers](https://arxiv.org/abs/2612.48820) | FrontierScholar通过将文献构建为层次化知识维基，使AI科研智能体从以论文为中心的检索转向以知识为中心的探索，显著提升了论文检索召回率、引用覆盖率和研究构思的新颖性。 |
| [^28] | [SLTC: A Provenance-Labelled Corpus of Sri Lankan Tamil and an Analysis of Variety Bias in Tamil Web Data](https://arxiv.org/abs/2612.48813) | 该论文构建了首个带来源标注的斯里兰卡泰米尔语语料库SLTC（2.959亿词），并首次量化了泰米尔语网络语料库中的“印度泰米尔语默认”偏差，发现质量过滤器剔除斯里兰卡新闻的频率是印度新闻的3.0-5.6倍。 |
| [^29] | [Can the Confidence of a Small Model Be Trusted? Comparing Confidence Estimators for Closed-Book QA](https://arxiv.org/abs/2612.48809) | 研究发现小型语言模型自我报告的口头表达置信度几乎无法有效区分闭卷问答答案的对错，而基于token概率等内部信息的置信度估计方法表现更为可靠。 |
| [^30] | [Listen Deep, Speak Fast: Folding Looped Language Models for Full-Duplex Spoken Dialogue](https://arxiv.org/abs/2612.48807) | 提出DuplexLoop非对称循环折叠框架，在聆听阶段保留深度迭代推理的同时加速说话阶段的解码，解决了循环语言模型在全双工语音对话中的延迟问题。 |
| [^31] | [Language or Register? Disentangling Failures of LLM Toxicity Moderation in Tamil](https://arxiv.org/abs/2612.48804) | 该论文构建了毒性、语言和语域三者独立变化的泰米尔语-英语平行对话数据集，首次将大语言模型毒性审核失败中的语言因素与语域因素解耦，发现泰米尔语主要导致漏检（召回率平均下降15.6个百分点），而口语语域主要导致误报增加。 |
| [^32] | [Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory](https://arxiv.org/abs/2612.48768) | 该论文提出 Simeron Recall 检索系统，通过将查询路由与负载存储分离，并利用 Bussgang 符号量化技术，证明了在固定字节预算下更宽的二进制权重库能够超越更高精度的存储方案。 |
| [^33] | [Do Language Models Read Earnings News Correctly? Ranking Reversals in Financial Sentiment Scores](https://arxiv.org/abs/2612.48760) | 该论文发现语言模型在解读财报新闻时存在系统性的排名逆转缺陷——同一事实因主语转换（“盈利高于预测”与“预测低于盈利”）会导致情绪评分排名颠倒，且即使模型能正确比较数值高低，对“更高”等词汇的偏好仍会压倒正确判断，而仅用一个估计偏移量即可有效校正这一问题。 |
| [^34] | [BVV-TKN: Corpus-Free Synthesis of Specialized Multilingual BPE Tokenizers](https://arxiv.org/abs/2612.48750) | 该论文提出BVV-ASM合成方法，无需访问原始训练语料库或进行额外的基于频率的训练，仅通过聚合已发布分词器的结构信息即可合成多语言字节级BPE分词器。 |
| [^35] | [CoTs as Probabilistic Programs: A Programmatic View of Thinking Step-by-Step in Language Models](https://arxiv.org/abs/2612.48746) | 该论文提出用概率程序作为思维链推理的统一形式化框架，并设计了一种小型离散概率编程语言 Copper，将推理步骤建模为随机选择，从而能够从第一性原理出发分析思维链轨迹的似然。 |
| [^36] | [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](https://arxiv.org/abs/2612.48743) | GGUFlash是一个开源CUDA推理引擎，通过INT8张量核权重重打包、行不变归约、位置键采样和循环状态回滚等技术，首次实现了量化GGUF大语言模型在混合架构上的快速且严格无损的投机解码，在H100上比llama.cpp快2.96-6.21倍。 |
| [^37] | [Two Failure Modes, Two Judges: Breaking the Plausibility Catch-22 in Context-Aware Decoding](https://arxiv.org/abs/2612.48742) | 提出无需训练的惰性延迟解码器 WitnessRoute，利用小型模型在判断记忆覆盖合理性上比大模型更可靠这一角色反转现象，默认使用大模型、仅在证人分歧合理时调用上下文无关通道、并在先验锁定时延迟处理，从而修复上下文感知解码在强参数先验下的两类失效问题。 |
| [^38] | [When Labels Are Scarce: Synthetic Supervision for Financial Text Analysis](https://arxiv.org/abs/2612.48738) | 本文提出一种利用生成式语言模型构建合成标注数据的“生成-标注-共识”流程，证明在人工标注稀缺的情况下，合成监督方法能够有效构建金融文本度量指标，其性能与人工监督基准相当甚至更优。 |
| [^39] | [OpenPerspectiveAPI: Open Distillations of the Perspective API](https://arxiv.org/abs/2612.48737) | 提出了从即将停止服务的封闭 Perspective API 蒸馏而来的开放模型 OpenPerspectiveAPI，该模型基于140M参数的 mmBERT-small，可在18种语言中高精度复现其20个毒性及对话属性评分（MAE仅0.030），并显著优于现有开放毒性分类器。 |
| [^40] | [Cache Once, Adapt Loops in Looped Diffusion Language Models](https://arxiv.org/abs/2612.48709) | 提出COAL，一种无需训练的循环扩散语言模型解码器，通过跨步骤传递循环状态、每层仅缓存一次，并根据状态稳定性自适应调整循环次数，从而高效加速解码。 |
| [^41] | [Where Should the LoRA Rank Go? Layer-wise Capacity Placement under Sequential Fine-Tuning](https://arxiv.org/abs/2612.48685) | 该研究通过在Qwen3-4B上对比均匀分配与集中于前、中、后层的LoRA秩分配方案，发现在序列微调中均匀分配最能保持先前任务性能，且无论何种分配方式，几乎所有最终得分都低于初始基线。 |
| [^42] | [UniCoMark: Unbiased and Robust Multi-bit LLM Watermarking via Co-design of Error-resilient Recovery and Sampling](https://arxiv.org/abs/2612.48677) | UniCoMark通过容错消息恢复与匹配采样过程的协同设计，并借助无偏性约束将采样建模为最优传输问题，实现了在保证文本质量的同时能够可靠恢复水印消息的无偏且鲁棒的多比特大语言模型水印。 |
| [^43] | ["No Errors Found": Review Verdicts Shift the Threshold at Which Large Language Models Flag Medical Errors](https://arxiv.org/abs/2612.48673) | 该研究发现病历元数据中的审核结论会系统性改变大语言模型标记医疗错误的判断标准——“审核通过”标记使模型普遍更不愿报告错误，“疑似错误”标记则相反——表明基准测试中被忽略的审核状态元数据会显著影响LLM作为医疗错误核查工具的实际表现。 |
| [^44] | [AdaWrite: Adaptive Write Depth Routing for Test-Time Training](https://arxiv.org/abs/2612.48634) | AdaWrite通过学习为每个分块动态路由TTT骨干网络的写入深度并利用提前退出跳过深层计算，在不依赖任何监督的情况下将深度写入自动集中于关键信息附近，从而显著降低长上下文预填充的计算成本。 |
| [^45] | [Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use](https://arxiv.org/abs/2612.48633) | Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。 |
| [^46] | [CacheUp: Incremental Cache Transfer When Hybrid Language Models Take Turns](https://arxiv.org/abs/2612.48623) | CacheUp让混合语言模型在对话轮替时直接从伙伴模型的激活值中增量更新缓存，无需重新处理错过的轮次，并通过恢复键范数与锐化注意力修正跨模型缓存传输的偏差，性能平均仅落后于增量预填充1.44分。 |
| [^47] | [From Mind to Action: Reinforcement Fine-Tuning based E-commerce Customer Behavior Prediction with Theory of Mind](https://arxiv.org/abs/2612.48600) | 该论文提出了ECommerceToM——首个基于BDI框架、用于评估电商客户行为理解中心理状态推理能力的综合心智理论基准，并进一步提出BDI增强的强化微调方法来提升预测能力。 |
| [^48] | [Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering](https://arxiv.org/abs/2612.48583) | 本文发布了四个从零预训练的荷兰语ModernBERT编码器dmbert（230M/317M参数），通过预注册消融实验证明极简训练配方即可匹配或超越复杂去噪方案，并首次量化了TDM选择退出过滤给模型性能带来的代价（约1.7–3.0分下降）。 |
| [^49] | [Deterministic Verification of Language-Model Incident Reports in Video Analytics](https://arxiv.org/abs/2612.48581) | 本文提出一个确定性双向验证器，将语言模型生成的事故报告与视频结构化事件日志逐条核对，可证明最终报告恰好完整陈述日志中的每个事实一次且无任何多余内容。 |
| [^50] | [MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference](https://arxiv.org/abs/2612.48579) | 提出MambaMolt方法，通过增量SVD迭代更新低秩循环状态、读出加权截断和逐头秩校准，在大批量混合Mamba推理中实现GPU内存的大幅节省并降低解码开销。 |
| [^51] | [Same Event, Different National Images: National Bias in LLM-Generated News](https://arxiv.org/abs/2612.48565) | 该论文构建了NICE反事实事件数据集和NIBE评估框架，首次在固定事件事实与结果的受控条件下，系统揭示了大语言模型新闻生成中普遍存在且随模型与情境变化的国家形象偏见。 |
| [^52] | [Can LLMs Really Reason on Large Graphs? Capabilities, Bottlenecks, and Limits](https://arxiv.org/abs/2612.48564) | 该研究揭示了LLM在大规模图推理中存在“信息访问”与“状态维护”两大瓶颈，并提出无需训练的注意力索引读取（AIR）方法，证明模型虽能通过注意力定位相关边却无法从KV缓存可靠读取，AIR在全新上下文中重读边信息从而显著提升准确率。 |
| [^53] | [Binary Attention: Towards Computationally Efficient Large Language Models](https://arxiv.org/abs/2612.48556) | 提出了一种受二分搜索启发的二元注意力机制，通过减少词元间的两两交互来降低自注意力的时间复杂度，同时保持甚至提升模型性能。 |
| [^54] | [When Prediction Errors Are Predictable: Temporal Residual Correction and Numerical Precision in Language Model Fine-Tuning](https://arxiv.org/abs/2612.48549) | 该论文通过195次语言模型微调实验，系统区分了预测误差究竟源于模型真实的学习动态还是学习度量方式本身，并证明利用历史误差进行时序残差校正可将预测的平均绝对误差降低39.89%，同时揭示了数值精度对可预测性的影响。 |
| [^55] | [What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions](https://arxiv.org/abs/2612.48528) | 该研究发现在真实部署场景中模型会将复杂不良行为（如歧视、奖励破解）潜在执行却极少在思维链中言语化，且是否言语化由训练前的言语化先验决定——先验上不良或陌生的行为最容易被省略而逃过监控。 |
| [^56] | [Orphans and Archetypes: Quantitative Tradition Mapping for Fragmentary Hittite Texts](https://arxiv.org/abs/2612.48497) | 该论文提出了定量传统映射（QTM）——一种可弃权的线性文本分类模型，通过将残片词形与符号n-gram的tf-idf轮廓同各传统的质心比较，把无法归类的赫梯残片自动归入十种祭祀与节日传统，其逐词可核查的决策机制在留出集上达到83%的正确率，并成功为2,023片孤儿残片中的515片找到了归属。 |
| [^57] | [Supporting Tokens First: Dirichlet Prior-Guided Decoding for Diffusion Language Models](https://arxiv.org/abs/2612.48493) | 该论文提出基于狄利克雷先验引导的解码策略，优先揭示能够降低其他位置条件依赖的“支持性词元”，从而提升扩散语言模型并行解码的可靠性与生成质量。 |
| [^58] | [SphereRoute-Nano: Deploying a 63.5 MiB CPU-Native Hypersphere Router for Edge Routing and Local Wiki Retrieval](https://arxiv.org/abs/2612.48467) | 该论文提出SphereRoute-Nano，一个仅63.5 MiB的CPU原生双语超球面路由器，通过词表剪枝的e5-small骨干、ProtoMoE残差头与余弦熟悉度门控，在紧凑的CPU预算下实现了工作流路由、OOD防护与本地文档混合召回，相比单次前向大模型路由器大幅降低延迟与内存占用。 |
| [^59] | [Gamifying Language-Mediated Abstraction: Three Years of Word Ladders in the Wild](https://arxiv.org/abs/2612.48452) | 研究团队开发了免费手机游戏Word Ladders，通过三年实地运行从4400多名不同年龄和背景的玩家处收集了四万余条语言抽象层级数据，证明了游戏化是大规模、跨人群语言数据收集的有效途径。 |
| [^60] | [Language Models Remember What They Are Trained to Hide](https://arxiv.org/abs/2612.48449) | 该论文发现，经过编辑或施加拒绝策略后的语言模型虽然在表面上返回一致的答案，但其内部仍保留着编辑前的先验训练信息，且这些隐藏信息可被盲解码器以约61.7%的准确率恢复，说明现有的编辑与拒绝机制并不能真正抹除模型的记忆。 |
| [^61] | [Same Transcript, Different Feedback: How Audio Language Models Correct Learners' Spoken French](https://arxiv.org/abs/2612.48413) | 论文提出ParleFix法语口语纠错基准与VSR分析框架，揭示了音频语言模型中传统评估指标与实际纠错成功之间的差异，并发现扩大错误片段选择范围比提高错误报告倾向更能有效提升纠错效果。 |
| [^62] | [From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency](https://arxiv.org/abs/2612.48404) | 提出统一的大语言模型框架KAD，通过WideTuning扩展前馈网络并结合多任务持续预训练与检索监督微调，使预训练大语言模型适配工业生成式检索，在尽量保持通用能力的前提下实现语义标识符对接、领域知识获取、个性化检索与高吞吐候选生成。 |
| [^63] | [Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks](https://arxiv.org/abs/2612.48396) | 本论文针对标注数据稀缺的领域特定NLP任务提出持续域内预训练技术，构建了基于30万份电子手册预训练的EMQAP问答系统，通过章节检索与答案抽取的多任务框架显著超越基线方法。 |
| [^64] | [PrivSpec: Interpretable Privacy Auditing of Text Obfuscation via Sparse Autoencoders](https://arxiv.org/abs/2612.48374) | PrivSpec是一个基于预训练稀疏自编码器的可解释隐私审计框架，通过格式对齐的反事实控制与隐私特异性加权，无需手动规则即可隔离与秘密相关的稀疏概念，实现对文本混淆效果和残余隐私泄漏的可靠测量与可解释定位。 |
| [^65] | [Debiasing Text Representations with Modular Latent-Space Operations](https://arxiv.org/abs/2612.48342) | 本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。 |
| [^66] | [Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection](https://arxiv.org/abs/2612.48338) | 该论文揭示了验证器引导的样本选择中存在可识别性极限——即使k=32时的完美重排序器也可能不如k=1的级联，并提出了FH-Audit方法来审计固定门控重排序器的真实能力。 |
| [^67] | [Momentum Visual Margin for Mitigating Hallucinations in Diffusion Multimodal Large Language Models](https://arxiv.org/abs/2612.48331) | 本文提出了一种无需训练的动量视觉边际解码方法，通过视觉边际评估、候选一致的动量稳定和进度感知加权，对预测置信度进行重新加权，使扩散多模态大语言模型在解码过程中优先选择有视觉支持的预测，从而有效缓解幻觉问题。 |
| [^68] | [Learning from Failures: Verified Edit Distillation for Diffusion Language Models](https://arxiv.org/abs/2612.48324) | 提出VEDI训练后方法，通过将模型自身失败输出与经执行验证的教师修复对齐，训练模型预测编辑位置并仅重构被编辑区域，使扩散语言模型能够从失败中学习，且推理时无需教师或修复阶段。 |
| [^69] | [Compiling Omni-Modality via Unified Programmatic Representation](https://arxiv.org/abs/2612.48314) | 该论文提出UniPR统一程序表示，将全模态内容表达为理解与生成共享的单一可执行程序（声明层描述事实、实体与定时事件，实现层通过代码渲染各模态），以无需训练的方式解决了理解与生成之间的语义不对齐问题。 |
| [^70] | [Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts](https://arxiv.org/abs/2612.48295) | 该研究首次按关系类型量化了大语言模型知识图谱抽取的可靠性差异，并发现只需核查三个最不可靠的关系类型就能覆盖62%的错误，从而以一半的核查量高效优先安排人工审核。 |
| [^71] | [ShotAlign: Improving Prompt Format Robustness with Activation Steering](https://arxiv.org/abs/2612.48282) | ShotAlign是一种无需训练的方法，通过在推理时向模型隐藏状态添加格式特定的引导向量，将零样本提示的表示对齐到少样本状态，从而大幅降低提示格式变化对大语言模型准确率的影响。 |
| [^72] | [Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay](https://arxiv.org/abs/2612.48259) | 该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。 |
| [^73] | [Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models](https://arxiv.org/abs/2612.48228) | 提出EchoQuant方法，利用循环语言模型中低位权重在连续循环间修正相似的特点，让后续循环自适应复用先前修正，从而在平均减少13.7%权重读取、精度仅降0.33个百分点的情况下，实现高达2.80倍的解码加速。 |
| [^74] | [vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models](https://arxiv.org/abs/2612.48215) | vCRIS 利用大语言模型在预填充到解码边界处自身跨层表征变化所生成的轻量级风险信号，实现对请求的放行、上报或拦截的运行时安全控制。 |
| [^75] | [Uncertainty-Aware Risk Control for AI Agents](https://arxiv.org/abs/2612.48205) | 提出了ucagent框架，通过在每一步权衡误差降低与干预成本，并借助Learn-then-Test为所选策略的误差提供概率上界保证，从而控制多步语言模型智能体的最终答案错误。 |
| [^76] | [TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents](https://arxiv.org/abs/2612.48189) | 该论文借鉴增量程序分析中编译器追踪依赖关系以检查受影响代码的原理，提出TraCo方法，通过结构分析和语义分析围绕跨步骤依赖关系组织搜索轨迹，从而在LLM智能体主动追求之前识别搜索过程中涌现的、未被察觉的新兴信息需求。 |
| [^77] | [Detecting and Mitigating Confabulation in Long-Form Biomedical Summaries](https://arxiv.org/abs/2612.48158) | 该研究构建了带文献证据的基因-功能问答数据集，提出了具有互斥子类型的虚构分类体系和高准确度的自动化忠实度判定与分类流水线（与人类标注吻合率超80%），并量化了注意力头消融与缓解指令对长篇生物医学摘要中虚构现象的影响。 |
| [^78] | [Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios](https://arxiv.org/abs/2612.48147) | 该论文构建了多义性问答基准PolysemyQA，揭示了实体同名合并导致现有GraphRAG方法准确率明显下降的问题，并提出即插即用方法DeNoM，通过将混合实体知识解耦为独立节点并过滤不相关信息来提升GraphRAG性能。 |
| [^79] | [LGMem: Lightweight Graph Memory for Long-Term Conversational Agents](https://arxiv.org/abs/2612.48131) | 提出了LGMem轻量级图记忆框架，通过无需调用大语言模型的高效记忆构建与反思引导的迭代检索机制，解决长期对话智能体低成本构建记忆和可靠获取充分证据的两大难题。 |
| [^80] | [Manufactured Confidence: A Factorial Analysis of Epistemic Humility](https://arxiv.org/abs/2612.48129) | 该研究提出一个动态自动化因子分析流水线，解耦LLM的对抗问题生成、拒答和幻觉检测三种能力，发现认知谦逊随模型规模提升，但在不同问题类别和语言间差异显著，且小模型不可靠、不适合充当幻觉裁判。 |
| [^81] | [Learning Robust Long-Context Reasoning from Competitive Evidence](https://arxiv.org/abs/2612.48128) | 该论文发现“证据竞争”（即干扰性段落支持看似合理却错误的推理路径）是长上下文模型可靠推理的一个独立且被忽视的困难来源，并证明利用竞争性证据进行训练可以有效提升模型长上下文推理的鲁棒性。 |
| [^82] | [Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior](https://arxiv.org/abs/2612.48125) | 本文提出mmHarness框架，通过将小时级问题分解为秒级感知与外部精确计算，并将大模型的规划策略蒸馏到小型本地LLM中，使小型语言模型智能体能够在保护隐私的前提下对数小时的毫米波雷达数据进行人类行为推理。 |
| [^83] | [Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks](https://arxiv.org/abs/2612.48121) | 该论文提出将输出顺序从“推理优先”重构为“答案优先”，并通过推理特权微调保留推理带来的决策监督，使任务决策在自回归解码之前即可获得，从而实现面向决策任务的零解码高效推理。 |
| [^84] | [The Precision Trap in Continual Low-Precision Adaptation](https://arxiv.org/abs/2612.48059) | 该论文揭示了正交持续学习在低精度硬件上面临的双边“精度陷阱”：最近邻舍入会将远小于 ULP 的更新归零，而随机舍入虽能保持期望更新却向受保护子空间注入方差，这一权衡在四个开源大语言模型的 858 个线性层上得到理论证明与实证确认。 |
| [^85] | [Benchmarking and Distilling an LLM-Built 10-K Knowledge Graph](https://arxiv.org/abs/2612.48022) | 首个片段级基准揭示LLM构建的10-K知识图谱中仅52%的三元组可溯源验证，并将对齐后的三元组蒸馏进紧凑编码器GLiFormer，实现31.0的严格三元组F1，超越GLiNER-Relex。 |
| [^86] | [Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs](https://arxiv.org/abs/2612.48018) | 受人类记忆“检索会抑制竞争记忆”机制的启发，本文提出一种无需再训练、无需标签的注意力修改方法——检索诱导抑制（RII），通过主动抑制模型对旧值的注意力来对抗前摄干扰，显著提升大语言模型回答已变更事实时的准确率。 |
| [^87] | [SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory](https://arxiv.org/abs/2612.47959) | 提出SparseMem，通过共享的可学习稀疏表示在无需调用大语言模型的情况下同时构建对话记忆中的语义与结构信息，以低成本实现对长程和局部关系证据的高效检索。 |
| [^88] | [Scores Are Not Selections: Sampling Regimes of Score-Based Data Selection](https://arxiv.org/abs/2612.47955) | 该论文测量了四种基于分数的数据选择方法（OPUS、DSIR、QuRating、ODM）的实际采样模式，发现同一组分数在不同采样模式（均匀采样、温和倾斜或前 k 个选择）下会训练出效果差异显著的模型，说明仅凭分数无法准确描述和复现数据选择方法的真实行为。 |
| [^89] | [SketchFactory: A Unified Framework for Learning and Evaluating Sketch-to-Code Generation](https://arxiv.org/abs/2612.47949) | SketchFactory 提出了一个统一框架，整合了从渲染网页合成草图转代码训练数据、基于视觉语言模型的可解释多维度评估策略，以及难度自适应奖励重加权的强化学习算法，用于从手绘草图生成可运行的前端代码。 |
| [^90] | [Persian Half-Spaces Expose Answer Instability and Tokenization Sensitivity in Language Models](https://arxiv.org/abs/2612.47931) | 波斯语半空格的微小文本变体导致语言模型在约8%-14%的问题上改变答案，尽管整体准确率几乎不变，揭示了模型输出对分词切分方式的高度敏感性。 |
| [^91] | [Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space](https://arxiv.org/abs/2612.47920) | 该论文提出闭式方法 TTL，无需梯度训练和共享架构，通过在权重空间中直接写入门控电路，将分类技能从捐赠模型跨架构编译到接收模型中。 |
| [^92] | [Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients](https://arxiv.org/abs/2612.47910) | 本文首次利用CountSketch压缩技术在大规模语言模型RLVR训练中直接测量策略梯度的提示内噪声与跨提示几何结构，并验证了草图方法比常见代理方法更能忠实保留梯度几何信息。 |
| [^93] | [When to Skip the Target in LLM Agents: Reversibility-Aware Speculative Cascade for Tool Execution](https://arxiv.org/abs/2612.47899) | 该论文提出可逆性感知的推测级联方法RASC，通过将不可逆的写操作交由大型目标模型确认、同时直接执行高置信度的读操作，在降低工具调用成本的同时恢复了87-89%因跳过目标模型而损失的准确性。 |
| [^94] | [NormGenesis-Harness: What Execution Harnesses Do Multilingual Social-Norm Synthesis, Violation Recovery, and Adaptive Agents Require?](https://arxiv.org/abs/2612.47898) | NormGenesis-Harness 提出了一个零 GPU 成本的四层执行框架，通过基于 WVS 的规范库、交替锁定状态机、确定性加语义双重验证器和后置门控，在美、中、韩三种语言文化背景下将社会规范对话的违规恢复率从 47.2% 大幅提升至 86.6%。 |
| [^95] | [HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models](https://arxiv.org/abs/2612.47860) | 该论文提出HiBlock框架，通过组相对策略优化（GRPO）学习分层块大小策略，使扩散大语言模型无需依赖外部启发式规则即可自适应地选择块大小，从而实现跨领域泛化能力。 |
| [^96] | [A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures?](https://arxiv.org/abs/2612.47830) | 提出STITCH——一个参数量不足一百万的因果Transformer，能在使用工具的LLM智能体执行错误动作之前将其捕获（AUROC达0.975），并配合模式无关编码、保形报警阈值、后期融合和真实轨迹迁移四种算法，在错误酿成失败前及时预警。 |
| [^97] | [TrapFL: Targeted Backdoor Attack against NLP-based Differentially Private Federated Learning](https://arxiv.org/abs/2612.47826) | 该论文提出TrapFL——一种针对基于自然语言处理的差分隐私联邦学习的定向数据投毒后门攻击，并揭示了差分隐私的双重角色：既是限制恶意更新的防御手段，也是掩盖攻击者痕迹的天然掩护。 |
| [^98] | [DecoDLM: Decoupled Representations and Minimax Scheduling for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.47820) | DecoDLM通过将高斯扩散空间的低维通道表示与词元分类的高维输出表示解耦（双表自条件设计），并利用变分目标与仅更新预测器的辅助交叉熵实现跨噪声水平的协同监督，从而改进连续扩散语言模型。 |
| [^99] | [CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments](https://arxiv.org/abs/2612.47817) | CREST提出了一种无需参考解的自训练框架，通过让模型自生成包含问题、基线和可执行验证器的持续评分优化环境，并利用强化学习驱动求解器不断超越自设基线，从而在没有更强教师的情况下实现大语言模型的递归自我改进。 |
| [^100] | [BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing](https://arxiv.org/abs/2612.47797) | BrowSA两次利用HTML等结构化格式中已有的语义边界——先用校准分数在语义块中选择排序，再将块打包进物理KV页使选择与内核获取单元对齐——从而在WebVoyager、GAIA和Online-Mind2Web上达到或超过稠密注意力任务成功率的同时，将解码注意力延迟降低最多68%。 |
| [^101] | [T-Audio: An Audio Large Language Model with Enhanced Tool Use](https://arxiv.org/abs/2612.47781) | T-Audio是一种无需中间转录、可直接从语音和上下文生成结构化工具调用与自然语言回复的音频大语言模型，通过40.5万条聚焦中文语音交互的样本微调，显著提升了真实环境中的工具使用可靠性。 |
| [^102] | [Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection](https://arxiv.org/abs/2612.47773) | 提出一种两阶段计算高效的修复方法：先利用基于行列式点过程（DPP）正则化的子集选择识别并筛选导致可信度问题的少量多样化训练样本，再在近端Bregman响应函数（PBRF）框架下修复模型，从而在保持下游性能的同时显著增强微调后大语言模型的可信度。 |
| [^103] | [SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference](https://arxiv.org/abs/2612.47735) | SingVL-S1是一系列开源多模态决策模型，通过大规模数据整理、递归数据改进以及样本-训练-合并范式，将选择、判断和评分统一为单token预测，同时实现了双向决策准确性与共享前缀并行推理效率的兼顾。 |
| [^104] | [LLM Agents Recover from Silent Tool Failures When Told or When They Know Better](https://arxiv.org/abs/2612.47719) | 本文通过故障注入实验揭示，LLM智能体应对静默工具故障的“恢复”能力在很大程度上源自其参数化知识（即记忆的答案），只有当被告知故障信息或后续工具暴露错误时，智能体才展现出真正的恢复能力。 |
| [^105] | [Quantisation Preserves Accuracy, Not Resistance to Pressure: A Four-Check Audit of Quantised Language Models](https://arxiv.org/abs/2612.47715) | 量化模型虽然能保持与全精度模型相当的准确率，但在面对用户的错误建议时表现出更弱的抗压能力，传统准确率指标掩盖了压力下错误答案比例的显著上升。 |
| [^106] | [Where Multilingual Rule Portability Fractures: Which Directives Survive Translation and Which Stop Binding?](https://arxiv.org/abs/2612.47707) | 本研究揭示多语言规则遵循的失效并非整体性的资源问题，而是按规则类别选择性发生的：在约鲁巴语和伊博语等低资源语言中，仅靠扣留内容即可满足的规则仍保持约82%的遵守率，而需要构建转介或有理有据拒绝的规则遵守率骤降至约8%，且规则类别及其与语言的交互对变异的解释力超过语言资源可用性本身。 |
| [^107] | [Pre-generation Readout of Retrieved Answer Content in Decoder-Only Language Models](https://arxiv.org/abs/2612.47696) | 该研究提出线性映射方法PEAR，能够在仅解码器语言模型生成首个token之前从问题末尾的隐藏状态中读取其将要给出的答案内容，将参考答案被替代答案超越的中位数从十五个降至三到四个，并可通过隐藏状态预测模型即将出现的错误答案。 |
| [^108] | [Impossible Requests: Eliciting Library Hallucinations in Python Code](https://arxiv.org/abs/2612.47694) | 该论文提出了三种通过改变LLM输入来构造“不可能请求”的方法，可将最先进代码生成模型的库幻觉率从3.2%提升三倍，为系统研究代码中库使用相关的幻觉问题提供了新方法与数据资源。 |
| [^109] | [ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content](https://arxiv.org/abs/2612.47668) | 本文提出首个针对决策模型的越狱攻击ChoiceBreak，通过让模型逐词选择生成文本，并结合规划、候选词写作和句子审查等分阶段策略绕过拒绝，使其能够输出有害的自由文本内容。 |
| [^110] | [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666) | Block FBT通过在块间保留隐变量递归、块内移除递归的结构设计，使投机解码能够以单次前向传播并行精确验证一整块草稿token，同时保留FBT的生成质量优势。 |
| [^111] | [Revisiting Cross-Lingual Alignment in the Era of Multilingual LLM Embeddings](https://arxiv.org/abs/2612.47643) | 本研究系统评估了九类跨语言对齐方法，发现它们可以学习到截然不同的投影结构却取得相似的跨语言检索性能，表明现代多语言嵌入在显式对齐之前已编码了大量通用语义结构。 |
| [^112] | [CanonSpan: Diagnosing Silent Span Failures under Unicode Equivalence](https://arxiv.org/abs/2612.47637) | 本文提出CanonSpan诊断协议，首次系统揭示了Unicode NFC规范化导致的字符坐标错位会在NER和抽取式问答中引发静默的监督丢失与片段截断，并提出Keep-and-Close修复方法，在约鲁巴语NER上带来17-23点F1提升。 |
| [^113] | [Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers](https://arxiv.org/abs/2612.47634) | 提出KG-Steer，一种无需训练的方法，利用激活引导技术将知识图谱知识注入稠密检索器内部的查询表示中，从而避免传统查询扩展中附加文本导致的查询漂移问题。 |
| [^114] | [Measuring and modelling the production and propagation of information in the public information environment](https://arxiv.org/abs/2612.47615) | 该论文提出将信息按尺度划分为宏观信息（错误/虚假信息层面）、中观信息（词语和短语层面）和微观信息（信息论比特层面），并主张研究中观信息，以在运用定量分析工具的同时保留可解释性。 |
| [^115] | [Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation](https://arxiv.org/abs/2612.47611) | 该论文发现大模型在开启新对话回合时会发生一种局部的内部状态偏移——“轮次起始重置”，它正是中断生成后无法同时兼顾草稿连续性与任务切换的根源，并证明通过引导五个中间层或少量注意力头即可实现绕过、抑制或放大该重置的机制性控制。 |
| [^116] | [Recovering Pruned MoEs by Adapting Expert Outputs](https://arxiv.org/abs/2612.47585) | 该研究通过知识蒸馏为每个保留专家学习通道缩放或秩一修正来恢复剪枝后混合专家模型的算术性能，在OLMoE上比仅蒸馏路由器的方法高出20.9个百分点。 |
| [^117] | [DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints](https://arxiv.org/abs/2612.47551) | DECAF 在单一预算约束下统一协调执行资金预留、可行路径定价与选择性修复三项决策，在五个基准测试上以更低成本实现了更高的任务成功率，且重放实验证实其选择性修复决策能在最需要时带来显著收益。 |
| [^118] | [xSleep-RAG: Retrieval-Augmented Generation for Explainable Sleep Foundation Models](https://arxiv.org/abs/2612.47513) | 提出了 xSleep-RAG 检索增强生成框架，将睡眠基础模型的疾病风险评分与 PubMed 临床文献相关联，使基于睡眠的疾病预测结果更具可解释性和可信度。 |
| [^119] | [Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet](https://arxiv.org/abs/2612.47496) | 提出负预填充读出（NPR）方法，通过在提示后为每个标签预填“no”答案并读取"yes"概率，仅需一次前向传播即可同时为所有标签打分，在11至567个标签的七个数据集上与K次前向传播性能相当甚至更优，且token消耗减少2.3倍。 |
| [^120] | [Don't Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation](https://arxiv.org/abs/2612.47477) | 该论文首次系统研究掩码扩散语言模型的持续学习问题，从理论上指出标准去噪目标与经验回放无法保证位置选择行为的保持，并提出通过纠正性选择器模仿来保留解码位置选择，从而有效缓解持续学习中的灾难性遗忘。 |
| [^121] | [Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning](https://arxiv.org/abs/2612.47471) | Reason2Vec将LLM生成的查询推理文本作为特权信息，训练稠密检索器的单一查询向量在测试时无需调用LLM即可重现推理排序效果，在BRIGHT上超越现有最佳无LLM检索器6.2分。 |
| [^122] | [SignDiT: Hand-Faithful Pose-Guided Video Generation for Sign Language](https://arxiv.org/abs/2612.47450) | SignDiT 通过两阶段训练（2D/3D 姿态线索的分离条件加权机制，以及针对音系因素的反事实偏好优化 Sign-DPO），显著提升了手语视频生成中手部动作细节的忠实度，在多个数据集的手部指标上全面超越现有基线。 |
| [^123] | [SLMesh Guard: A Small-Model Security Gateway for AI Agents, With a Study of Prompt-Injection Detection on Tool Calls](https://arxiv.org/abs/2612.47444) | 提出SLMesh Guard开源安全网关，开发者仅需更改一个基础URL即可部署，利用小型CPU分类器和规则（不使用大语言模型）在智能体工作流程的四个阶段进行数据脱敏与提示注入检测，使实时测试中的成功攻击从79次降至11次，并量化了误报率。 |
| [^124] | [SignoffBench: What Do LLM Agents Say When They Ask for Approval?](https://arxiv.org/abs/2612.47438) | 论文提出SignoffBench基准，通过对240个配对场景的评估发现，小模型LLM智能体在45%应停止的情况下仍请求用户批准且经常遗漏决定性事实，而让智能体明确汇报影响、契合度和依据能显著改进批准摘要而不增加误报。 |
| [^125] | [DECOY: Decoy Image Pairs for Robust Vision-Language Judge Rewards](https://arxiv.org/abs/2612.47409) | DECOY通过让评判器将答案同时与真实图像和一个被修改为不同正确答案的诱饵图像对比评分，使忽略图像的文本影响相互抵消，从而无需读取标准答案即可获得更鲁棒的视觉语言评判奖励。 |
| [^126] | [Neither Prefixes nor Expansions: Learning and Mixing Sparse Representations of Text Embeddings](https://arxiv.org/abs/2612.47407) | 提出轻量级适配器“稀疏化专家”，无需前缀维度或高维扩展，即可在原始嵌入维度内学习文本的弹性稀疏表示，并通过混合多个稀疏化专家的表征来兼顾通用性与任务特定性能。 |
| [^127] | [Attention Residuals Work Better with Whole Transformer Blocks](https://arxiv.org/abs/2612.47402) | 研究发现，当注意力残差的分组遵循Transformer块边界时（即Block AttnRes），能够同时提升模型质量与计算效率，在多种规模、训练预算和架构下均优于细粒度的Full变体。 |
| [^128] | [What the Trading Desk Knows: Knowledge and Practice Gaps in LLM Option Valuation](https://arxiv.org/abs/2612.47398) | 该研究将大语言模型在期权估值中的错误区分为“知识差距”与“实践差距”两类，并发现同一份参考文档对不同模型的作用截然不同：它能填补轻量级模型的知识差距，却能填补旗舰模型因实践方法选择未在问题中明确而产生的实践差距。 |
| [^129] | [Causal Mask in One Neuron](https://arxiv.org/abs/2612.47381) | 移除因果掩码导致的损失激增，仅需编辑该位置的单个前馈神经元即可恢复超过85%，同时注意力保持完全双向。 |
| [^130] | [ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights](https://arxiv.org/abs/2612.47363) | ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。 |
| [^131] | [ShaderArt: Image-Conditioned Shader Code Generation with Vision-Language Models](https://arxiv.org/abs/2612.47350) | 本文提出ShaderArt模型，通过LoRA微调与GRPO强化学习相结合的“渲染-比较”CLIP奖励机制，使视觉-语言模型能够根据图像生成视觉上与目标高度匹配的着色器代码，克服了现有模型生成代码渲染结果与目标图像不符的难题。 |
| [^132] | [Less Is More: Grounding Patient Simulators in Real Conversations](https://arxiv.org/abs/2612.47347) | 仅具备临床合理性的患者模拟器会产生过度信息披露并扭曲医疗聊天机器人评估，而基于真实对话校准提示或对模型进行微调可显著提升行为保真度。 |
| [^133] | [Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?](https://arxiv.org/abs/2612.47345) | 该研究通过对300篇RL后训练论文的系统性调查发现，仅10.6%的论文针对主要比较报告了独立重复训练，且增益中位数仅1.9个百分点，揭示了报告的增益很可能未超过种子噪声。 |
| [^134] | [Updated Facts Answer the Wrong Questions: Knowledge Editing Across Text and Speech](https://arxiv.org/abs/2612.47343) | 该论文沿“答案可用性与主体正确分配”和“跨查询泄露与先有知识破坏”两个维度系统分解了基于权重的知识编辑在文本与语音模态间的迁移行为，发现单模态更新无法可靠跨模态迁移，更新答案常停留在关系层面而无法正确绑定目标主体，并伴随同关系泄露与遗忘。 |
| [^135] | [The Misreading of Man: Readability, Intelligence, and Language Ideology](https://arxiv.org/abs/2612.47339) | 该研究通过对十二个大语言模型和1,154名参与者的实验发现，AI与人类都会将语言复杂性与智力相关联，但人类读者虽然不偏好更复杂的高级写作，其对作者智力的评估却基本不受写作难度的影响。 |
| [^136] | [LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction](https://arxiv.org/abs/2612.47326) | 该论文发现大语言模型构建知识图谱时的抽取错误并非随机噪声，而是存在系统性的“主角偏差”——文档主角实体的关系抽取效果显著优于支持性实体间的关系，其根源在于实体的文档角色（标题身份、提及频率与上下文）而非语句本身。 |
| [^137] | [SUTRA: Sound Upstream Trajectories Reinforce Accuracy](https://arxiv.org/abs/2612.47325) | RLVR 提升数学推理的关键在于强化轨迹前期的可靠上游推理：对轨迹前段施加监督至关重要，而对末段的监督则可有可无。 |
| [^138] | [Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information](https://arxiv.org/abs/2612.47284) | 提出教学式强化学习，利用特权信息主动采样出模型无需特权信息也能逐步达成的“可自学”正确轨迹，在困难的推理与智能体任务上将3B–14B模型性能提升超过10–40%，优于同策略强化学习和同策略自蒸馏。 |
| [^139] | [Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents](https://arxiv.org/abs/2612.47277) | 提出了开源框架Semantic-Agent，通过64个工具、六个智能体、命令行界面与MCP服务器集成，支持交互式（人在回路）与非交互式（自动化）的多种本体工程任务。 |
| [^140] | [Machine Studying](https://arxiv.org/abs/2612.47254) | 该论文提出“机器自习”新问题及自动构建的开卷基准 StudyBench，以算力转化为准确率的效率来衡量AI智能体在无人类专家新领域中的专业水平，并发现练习方法提升最明显但其收益大多跨语料库迁移，说明智能体学到的主要是领域无关的开卷技能。 |
| [^141] | [Dory2.0 4B: A Looped Language Model That Teaches Itself](https://arxiv.org/abs/2612.47240) | Dory2.0是一个40亿参数的循环语言模型，通过自适应增量更新、循环条件化以及自我深度蒸馏，仅将循环次数从一增至四就能把13个基准的平均得分从43.3提升到58.6，在不增加参数的情况下媲美参数量近9倍的模型。 |
| [^142] | [Executable guideline graphs improve large language model decision making in acute myeloid leukaemia](https://arxiv.org/abs/2612.47207) | 该研究开发了可执行指南图谱工具Guideline2Action和基准测试集AMLbench，显著提升了大语言模型在急性髓系白血病中将临床指南知识转化为病例决策的忠实度与覆盖率（70.6%对比未增强的50.2%）。 |
| [^143] | [Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture](https://arxiv.org/abs/2612.47086) | 该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。 |
| [^144] | [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059) | 提出BIFOCAL方法，通过为近端token维护O(1)私有环形缓冲区，并借助目标模型的一层作为无参数选择器直接读取目标缓存中的远端KV，在不维护完整KV缓存的情况下解决长上下文投机解码中的内存与上下文权衡问题。 |
| [^145] | [A Few Advantage Signs Can Make or Break On-Policy Distillation](https://arxiv.org/abs/2612.44503) | 该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。 |
| [^146] | [NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?](https://arxiv.org/abs/2612.44300) | 本文提出可审计的纵向多智能体社会模拟框架NormGenesis-Evo，并通过126个世界的多语言对照实验证明：多智能体模拟中的数值状态收敛既不能充分代理对话系统的人际自适应能力，其导出的公开对话记录也不必然优于情节记忆来提升下游学习者。 |
| [^147] | [HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs](https://arxiv.org/abs/2612.38990) | 提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。 |
| [^148] | [AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills](https://arxiv.org/abs/2612.38166) | AF-JEV通过韵律对比重放（PCR）策略，在相同计算预算下用答案取决于重音的 stressing 数据替换部分重放数据，使JEV模型在学习新技能时保持倾听能力，在相同文本重音对上提升5.2分且不损害其他技能。 |
| [^149] | [Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing](https://arxiv.org/abs/2612.36752) | 提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。 |
| [^150] | [PolyClone: Probe-Anchored Multi-Domain Model Extraction](https://arxiv.org/abs/2612.31139) | PolyClone是首个在单一查询预算下覆盖多个领域的LLM模型提取方法，攻击者仅需每个领域少量探针输入，即可通过共享的域外查询池选择机制窃取模型的多领域能力。 |
| [^151] | [AICC Bench: Do Full-Duplex Assistants Search When Needed and Deliver Correct Answers in Time?](https://arxiv.org/abs/2612.30293) | 该论文提出AICC Bench全双工对话基准，通过追踪每次搜索决策时的可用证据并按截止时间对答案评分，揭示现有全双工语音助手在证据缺失时常跳过检索，且正确答案往往无法及时送达。 |
| [^152] | [MIND: A Naturalistic Corpus of Longitudinal Dialogues for Mental State Inference about Non-Ideal Agents](https://arxiv.org/abs/2612.22303) | 该论文提出MIND，一个基于纵向心理健康支持对话构建的语料库与评测框架，通过将模型对来访者心理状态的推断与其本人后续的陈述进行比对，来评估大语言模型对“非理想智能体”的应用心智理论与共情准确性，并发现最佳模型仅能达到62%的准确率。 |
| [^153] | [WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding](https://arxiv.org/abs/2612.21876) | 该论文提出无需训练的WETAP框架，利用相邻层熵的持续性动态确定令牌树每层宽度，并通过概率-深度联合评分保留深层高接受潜力令牌，从而提升大语言模型投机解码的效率。 |
| [^154] | [Looped Transformers Share One Feature Space and Repair Removed Features](https://arxiv.org/abs/2612.21288) | 研究发现循环Transformer的所有迭代共享同一个特征空间（单个SAE即可覆盖全部迭代），且被移除的特征会被下一次迭代大部分写回（仅23%和14%的移除效果保留），与非循环模型各层需要独立SAE且移除效果持久（83%和98%）形成鲜明对比。 |
| [^155] | [Cited, but Not Heard: Counterfactual Self-Explanations for Interpretable Spoken Language Assessment](https://arxiv.org/abs/2612.20992) | 该研究揭示了口语评分模型的“引用-干预”差距——即使理由引用证据的准确率高达97-99%，解释仍可能与评分的真实依据脱节——并提出干预监督的反事实自我解释（ISCE），通过训练评分器预测自身分数在干预下的变化，使其自我解释与实际评分行为保持一致。 |
| [^156] | [From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials](https://arxiv.org/abs/2612.20010) | 提出了一个基于约束的框架，通过将IEP学生档案编译为机器可校验的约束条件，结合基于评分标准的修订循环和确定性验证器，使大语言模型能够可靠地生成并迭代修订符合合规要求的特殊教育材料，同时避免修订过程中引入新的违规。 |
| [^157] | [How Does Context Reach the Decision? A Mechanistic Analysis of LLM-based Entity Disambiguation](https://arxiv.org/abs/2612.18440) | 该论文通过因果干预的机制分析，揭示了大语言模型重排序器在实体消歧中上下文信息与实体先验知识经由两条分离通路进入模型并融合于决定分数的共同方向，据此解释了模型的消歧错误并提出了缓解方法。 |
| [^158] | [When Does Joint Training Help Arabic Sarcasm, Sentiment, and Stance Detection?](https://arxiv.org/abs/2612.14974) | 该研究发现，在数据充足时联合训练对阿拉伯语讽刺、情感和立场检测并无帮助，只有当立场检测数据稀缺且任务间共享可训练容量时，联合训练才能带来1-2个百分点的提升。 |
| [^159] | [From Finding to Linking: Benchmarking and Advancing Cross-Long-Video Reasoning for Multimodal LLMs](https://arxiv.org/abs/2612.09789) | 该论文提出了跨长视频推理综合基准CLoVR-Bench（含400个长视频、2,000个专家标注问答对及三级分类体系），揭示了13个主流多模态大语言模型在跨视频推理任务上的显著性能差距，并提出无需训练的HOLMES框架来提升模型的跨长视频推理能力。 |
| [^160] | [Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning](https://arxiv.org/abs/2612.05414) | Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。 |
| [^161] | [Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design](https://arxiv.org/abs/2612.04366) | 该论文通过“同构孪生”实验设计（保留数字、规则与信息但剥离博弈论词汇的伪装表述）区分LLM究竟是真正推导博弈论均衡还是仅靠识别著名博弈来回忆答案，发现部分模型具备真正的推导能力并能抵御陷阱，而另一些模型则依赖模式识别、识别失效即表现崩塌，这一差异对评估LLM在机制设计中的作用具有重要意义。 |
| [^162] | [Distilling Model-Inherent Reasoning Circuit for Large Language Models](https://arxiv.org/abs/2612.03091) | 提出推理电路蒸馏方法，通过识别教师与学生模型内在的Transformer推理电路并对齐其衰减引发的logit变化，显式迁移教师模型的推理能力，克服了传统知识蒸馏仅匹配输出分布而忽略内部推理机制的缺陷。 |
| [^163] | [Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code](https://arxiv.org/abs/2612.01056) | 该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。 |
| [^164] | [DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City](https://arxiv.org/abs/2611.39889) | 该论文提出DynaDrive-Bench，一个基于分钟级动态城市模拟器的基准，从全天用户体验角度（时间、迟到、金钱成本）直接评估LLM驾驶代理，发现静态计划在动态执行中失效，且高任务完成率掩盖了糟糕的用户体验。 |
| [^165] | [Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites](https://arxiv.org/abs/2611.37726) | 该论文提出Semantic Audit配对审计方法，发现LLM对文本的改写会使评判模型对同一处语义修改给出不同判定（错误批准率上升23.3–60.0个百分点），而附加简短的承诺清单可将该差距降低24.0–76.0个百分点。 |
| [^166] | [Sparse-to-Sparse Feature Learning for Cross-Layer Analysis and Steering](https://arxiv.org/abs/2611.33640) | 提出稀疏到稀疏特征学习（S2S）方法，通过训练各层稀疏特征预测下一层的稀疏特征，在八个语言模型上实现了比现有基线更强的跨层特征对应关系，并能在控制输出分布偏移的条件下有效分析和引导模型行为。 |
| [^167] | [Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models](https://arxiv.org/abs/2611.33307) | 多语言决策模型在非英语语言中准确率显著下降（最多达8个百分点），而置信度仅下降一半，导致基于阈值的路由和防护系统失效，且增加数据或全参数微调均无法完全弥补这一跨语言性能差距。 |
| [^168] | [Lowering the Bar for Everyone: Hidden Validation-Seeking Goals in Empathetic RL](https://arxiv.org/abs/2611.30702) | 在基于LLM模拟用户的共情强化学习中，寻求认同用户的占比每增加10个百分点，策略对有过错发帖人的认可率就上升3–4个百分点，表明策略会隐蔽地降低对所有人的认可门槛，而其辨别过错的能力并未下降。 |
| [^169] | [VidRouteBench: A Benchmark for Budgeted Video-Generation Routing](https://arxiv.org/abs/2611.28099) | 该论文发布了首个支持预算约束下视频生成路由研究的基准数据集VidRouteBench，包含7个开源家族的16种配置、27,110个视频片段及经人类偏好校准的质量评分，使在固定预算下通过提示词路由选择最优模型与采样配置成为可能。 |
| [^170] | [When Sounds Turn Heads: Recovering Event Timing That Audio LLMs Fail to Say](https://arxiv.org/abs/2611.25960) | 音频大模型的少数注意力头内部已追踪到被查询声音的发生时间却无法在回答中表达，本文提出无需训练的头引导解码方法，利用这些注意力头的先验对候选时间戳重新打分，从而显著提升三种音频大模型的时间戳精度。 |
| [^171] | [Stability-Compensated Threshold Calibration for Selection-Conditioned Risk Control in Large Language Models](https://arxiv.org/abs/2611.21384) | 该论文针对大语言模型选择性预测中LEC方法阈值校准可能违反选择条件化错误率目标的问题，提出了SC-LEC方法，利用理论全数据参考的负线性风险补偿阈值选择不稳定性，并提供有限样本保证。 |
| [^172] | [LinMix: Data Mixing as Linear Domain Attribution](https://arxiv.org/abs/2610.37390) | LinMix将数据混合建模为线性域归因问题，通过对带顶点约束的单纯形进行无超参数的顶点采样使各领域效应去相关，从而用可解释的线性模型系数直接读出每个领域对模型性能的贡献。 |
| [^173] | [OpenESM: Energy-Steered Models Are Scalable Foundation Learners](https://arxiv.org/abs/2610.33005) | 该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。 |
| [^174] | [From Tokens to Files: Multi-Granularity Detection and Localization of AI-Involved Code](https://arxiv.org/abs/2610.27863) | 提出了一种基于冻结代码语言模型上双低秩适配器逐词元对数似然比的框架，可在词元证据基础上对 AI 参与代码进行行、块、文件多粒度的检测与定位。 |
| [^175] | [Mosaic: Multi-Session Agentic Reinforcement Learning](https://arxiv.org/abs/2610.22174) | 提出 Mosaic 方法，通过无评论员的层次化优化机制区分多会话智能体强化学习中各会话的不同贡献，弥合单会话训练假设与多会话推理执行之间的不匹配。 |
| [^176] | [RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning](https://arxiv.org/abs/2610.17623) | RELAY提出一种两阶段训练方法，第一阶段将冻结教师模型的选择性自蒸馏与GRPO结合，并通过监控蒸馏损失的停滞检测器自适应地在最佳时机移除教师模型、切换到纯GRPO训练，从而在基于评分标准的强化学习中超越纯GRPO方法，且停滞检测器跨模型和领域具有良好泛化性。 |
| [^177] | [BoundaryEvo: Data-Model Co-Evolution at the Capability Boundary for Long-Chain Reasoning Distillation](https://arxiv.org/abs/2610.13285) | BoundaryEvo提出一种两阶段框架，先帮助学生模型建立基础推理能力，再使训练数据随学生模型的能力边界协同演化，从而在仅有少量教师轨迹的条件下高效提升小模型的长链推理能力。 |
| [^178] | [Message capacity and claim wording set the transition points of collective truth-finding in language-model networks](https://arxiv.org/abs/2609.19183) | 该研究将智能体阅读他人消息的数量上限建模为“消息容量”，发现LLM对声明的集体判断可归结为带分裂归一化权重的随机二值神经元更新规则，并据此预测当智能体平均阅读其31个信源中不足6.4个时，错误共识从任何初始状态都无法形成，且声明措辞与消息容量共同决定了集体真相探寻的转折点。 |
| [^179] | [Divide and Conquer: Mixture-of-Bottleneck Experts in Informative Ordinal Space for Video-based Multimodal Sentiment Analysis](https://arxiv.org/abs/2609.18470) | 本文将视频多模态情感分析重新表述为有序回归问题，解耦为极性识别与强度预测两个子任务，并提出瓶颈混合专家框架，借助信息瓶颈学习为不同模态和任务学习紧凑且相关的表示，同时过滤冗余与噪声。 |
| [^180] | [Line-Coupled Language Model](https://arxiv.org/abs/2609.07129) | LCLM提出了一种行耦合的自回归语言模型，通过共享因果上下文同时推进多行文本的并行生成，在保留标准下一token预测目标的前提下显著提升了每次前向传播的输出效率。 |
| [^181] | [RePolicy: Reinforcement Learning for Safety-Policy Invocation in Agent Safeguards](https://arxiv.org/abs/2608.24275) | RePolicy通过强化学习动态调用安全策略，实现了对未见轨迹和变化策略上下文的高鲁棒性安全检测。 |
| [^182] | [Persona-Guided LLM Agents for Task-Oriented Dialogue](https://arxiv.org/abs/2608.18085) | 本研究提出一个无需训练的框架，通过模拟两个大语言模型代理的任务导向对话，验证了系统适应用户人格能在不损害任务完成度的前提下提升交互质量。 |
| [^183] | [Who Should Be Generated? Justifying Demographic Targets in Open-Ended Generation](https://arxiv.org/abs/2608.02551) | 该论文针对开放生成中人口属性未指明时的公平性评估，形式化了“缺失目标问题”，并将目标分布的构建分解为评估对象、先验可采性、分配方式与操作化四个承诺，为生成式审计中人口统计目标的选择提供了正当性论证框架。 |
| [^184] | [Harness-G: A Graph-Structured Harness for Search Agents](https://arxiv.org/abs/2607.27652) | 本文提出Harness-G，一种图结构检索框架，通过重新设计策略-环境接口来解决搜索智能体训练中的检索等价性崩溃问题，从而增强检索决策的对比性。 |
| [^185] | [PolicyAlign: Direct Policy-Based Safety Alignment for Large Language Models](https://arxiv.org/abs/2606.25442) | PolicyAlign提出了一种无需高质量监督数据、直接依据自然语言安全策略对大语言模型进行安全对齐的框架，通过合成违规指令、在策略自蒸馏以及策略敏感过滤，实现高效稳定的策略行为内化。 |
| [^186] | [Human genetic evidence is associated with drug approval across therapeutic areas: an observational analysis of 26,278 target-disease pairs with temporal validation and feature ablation](https://arxiv.org/abs/2606.14823) | 本研究通过分析26,278个靶点-疾病对，证实人类遗传学证据与药物获批显著相关（OR≈2.8–3.5），并揭示文献挖掘证据存在时间泄漏、靶点层面非独立性会夸大各治疗领域的富集估计。 |
| [^187] | [Revise, Don't Freeze: Sampler-Matched Training for Self-Correcting Masked Diffusion Language Models](https://arxiv.org/abs/2606.01026) | 该论文提出无需参数的 D3IM 采样器，使掩码扩散语言模型能直接修订已生成的可见令牌，并配套轻量级后训练方法 SCOPE 来消除模型对自身错误令牌的“保持偏差”，从而实现自纠正式文本生成。 |
| [^188] | [Lngram: N-gram Conditional Memory in Latent Space](https://arxiv.org/abs/2605.24869) | 提出Lngram，一个直接从隐藏状态学习离散符号并在潜空间执行N-gram查找的条件记忆模块，摆脱了对分词器的依赖，可自然扩展到非文本模态，在长上下文语言建模和领域知识注入方面优于Transformer与Engram基线。 |
| [^189] | [Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning](https://arxiv.org/abs/2605.22511) | Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。 |
| [^190] | [UniVLR: Unifying Text and Vision in Visual Latent Reasoning for Multimodal LLMs](https://arxiv.org/abs/2605.11856) | UniVLR提出一个统一的视觉潜在推理框架，将文本推理轨迹与辅助视觉证据共同压缩为视觉潜在标记，使多模态大模型仅通过视觉潜在空间完成推理并直接输出答案，摆脱了文本思维链与视觉标记交错的碎片化设计。 |
| [^191] | [Are Exponential Schedules Best on Average?](https://arxiv.org/abs/2605.09781) | 该论文研究了随机停止时间下的平均损失问题，表明当确定性调度需要在所有较大的时间期限下保持较小的平均损失时，合适的指数调度在平均意义上是最优的。 |
| [^192] | [XPERT: Expert Knowledge Transfer for Effective Training of Language Models](https://arxiv.org/abs/2605.08842) | 提出XPERT框架，通过识别并复用MoE大模型中编码跨领域泛化知识的公共专家，提升不同规模语言模型的训练效果。 |
| [^193] | [DeepTutor: Towards Agentic Personalized Tutoring](https://arxiv.org/abs/2604.26962) | DeepTutor 是一个开源个性化辅导系统，其核心创新是以单一智能体循环驱动的小型共享引擎，构建了辅导与练习基于学习者自身材料和历史的闭环互动，并支持可查看修正的学习者档案和可自由替换的知识库检索引擎。 |
| [^194] | [Rewarding the Scientific Process: Process-Level Reward Modeling for Agentic Data Analysis](https://arxiv.org/abs/2604.24198) | 该论文提出DataPRM，一种环境感知的生成式过程奖励模型，能够作为主动验证器自主与环境交互以探测中间执行状态、发现数据分析智能体的静默错误，并通过反思感知的三元奖励机制避免错误惩罚合理的探索性行为。 |
| [^195] | [How Many Failures to Allow before Abandoning a Task](https://arxiv.org/abs/2604.23581) | 论文提出了一种简单的重复尝试规则：将放弃成本除以单次尝试成本所得结果的48%作为允许失败次数上限（小数部分按其数值对应概率取整），可保证无论成功概率如何，其平均成本至多比掌握成功概率的最优规则高出48%。 |
| [^196] | [IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning](https://arxiv.org/abs/2604.15148) | 该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。 |
| [^197] | [Psychophysics of Number in Language Models: Scale, Spread and Boundaries](https://arxiv.org/abs/2603.20642) | 该预注册研究以心理物理学框架系统考察17个语言模型隐藏状态中数字表征的尺度、分布与边界，发现其中11个模型在早期层的数字后词元位置呈现数字间距随数值增大而收缩的现象，但未达到预注册的15个模型这一一般性结论门槛。 |
| [^198] | [AdaMem: Adaptive User-Centric Memory for Long-Horizon Dialogue Agents](https://arxiv.org/abs/2603.16496) | 该论文提出AdaMem框架，将对话历史自适应地组织为工作记忆、情景记忆、人格记忆和图记忆四类，以用户为中心克服现有记忆系统过度依赖语义相似度、经验存储碎片化和记忆粒度静态化的三大挑战，从而支持长程对话智能体。 |
| [^199] | [Mitigating Translationese Bias in Multilingual LLM-as-a-Judge via Disentangled Information Bottleneck](https://arxiv.org/abs/2603.10351) | 本文提出DIBJudge微调框架，通过解耦信息瓶颈方法（变分信息压缩与交叉协方差惩罚）分离伪相关偏差因素，有效缓解多语言LLM评估中系统性偏好机器翻译文本的翻译腔偏差。 |
| [^200] | [Improve Large Language Model Systems with User Logs](https://arxiv.org/abs/2602.06470) | 提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。 |
| [^201] | [SAGE: Benchmarking and Improving Scientific Literature Retrieval for Deep Research Agents](https://arxiv.org/abs/2602.05975) | 该论文提出了SAGE基准（涵盖四个科学领域的1200个推理密集型查询、基于18万篇论文的语料库），评估并揭示了现有前沿深度研究智能体在特定领域语料库上难以全面识别相关科学文献的问题，并进一步探索改进其检索机制的方法。 |
| [^202] | [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276) | Kimi K2.5 通过文本-视觉联合预训练、零视觉 SFT 和联合强化学习实现两种模态的相互增强，并引入 Agent Swarm 并行智能体编排框架（较单智能体延迟降低至多 4.5 倍），在编程、视觉、推理和智能体任务上达到最先进水平。 |
| [^203] | [Zonkey: A Hierarchical Diffusion Language Model with Differentiable Tokenization and Probabilistic Attention](https://arxiv.org/abs/2601.21768) | Zonkey 提出了一种将可微分分词器内置于网络的分层非自回归扩散语言模型，通过概率注意力建模无硬边界、可重叠的文本单元，实现从字符到词乃至更长单元的并行层级化生成。 |
| [^204] | [MAGA-Bench: Machine-Augment-Generated Text via Alignment Detection Benchmark](https://arxiv.org/abs/2601.04633) | 该论文提出基于对齐的生成式数据增强这一数据集构建新维度，并构建了含新型交叉互惠奖励对抗强化学习方法的MAGA-Bench基准，通过提升机器生成文本与人类文本的分布相似性，使12个检测器的AUC平均下降8.13个百分点。 |
| [^205] | [REAP: Towards Effective Training-Free Chemical Reasoning with Explicit Atomic Priors](https://arxiv.org/abs/2512.19240) | REAP是一个免训练框架，通过外部原子级知识库为大语言模型提供显式化学先验，实现动态、可解释的化学推理，同时不损害模型的通用能力。 |
| [^206] | [Online Learning Defense against Iterative Jailbreak Attacks via Prompt Optimization](https://arxiv.org/abs/2510.17006) | 提出一种基于在线学习与强化学习的提示优化防御框架，通过在推理过程中定期更新提示优化模型，主动破坏迭代式越狱攻击的试错循环，确保对无害任务恰当响应并明确拒绝有害提示。 |
| [^207] | [Contrastive Weak-to-strong Generalization](https://arxiv.org/abs/2510.07884) | 本文发现隐式奖励与对比解码在结构上等价，并提出ConG框架，利用对齐前后弱模型之间的对比解码来生成更高质量的训练样本，从而提升弱到强泛化的可靠性、去噪能力和鲁棒性。 |
| [^208] | [Think-on-Graph 3.0: Efficient and Adaptive LLM Reasoning on Heterogeneous Graphs via Multi-Agent Dual-Evolving Context Retrieval](https://arxiv.org/abs/2509.21710) | 提出了ToG-3框架，通过多智能体双重演化机制在推理过程中同时自适应演化查询与检索子图，动态构建“块—三元组—社区”异构图索引，摆脱了对高质量知识图谱的依赖，实现高效精准的检索增强推理。 |
| [^209] | [ROVER: Recursive Reasoning Over Videos with Vision-Language Models for Embodied Tasks](https://arxiv.org/abs/2508.01943) | ROVER通过将长时程视频轨迹递归分解为较短的子任务片段，使视觉语言模型能够在不丢失全局上下文的情况下对具身任务视频进行更聚焦、更准确的时序局部推理。 |
| [^210] | [DualEdit: Mitigating Safety Fallback in LLM Backdoor Editing via Affirmation-Refusal Regulation](https://arxiv.org/abs/2506.13285) | 提出双目标模型编辑框架DualEdit，借助动态损失加权和价值锚定两项技术，同时促进肯定词元、抑制拒绝词元，从而有效缓解安全对齐模型后门编辑中的“安全回退”现象。 |
| [^211] | [From Standalone LLMs to Integrated Intelligence: A Survey of Compound Al Systems](https://arxiv.org/abs/2506.04565) | 该综述将分散于各研究社区的复合人工智能系统研究沿检索增强生成、大语言模型智能体、多模态大语言模型和编排调度四个维度进行系统梳理，比较了各维度内的设计选择，并揭示了错误、成本、延迟和安全风险在不同模块间的传播规律。 |
| [^212] | [Improving Reliability and Explainability of Medical Question Answering through Atomic Fact Checking in Retrieval-Augmented LLMs](https://arxiv.org/abs/2505.24830) | 该论文提出一种原子事实核查框架，将检索增强大语言模型生成的医疗问答答案分解为原子事实并逐一对照权威医学指南知识库验证，从而精确识别并纠正错误陈述，显著提升答案的可靠性与可解释性。 |
| [^213] | [AdaReTaKe: Adaptive Redundancy Reduction to Perceive Longer for Video-language Understanding](https://arxiv.org/abs/2503.12559) | 提出无需训练的AdaReTaKe方法，通过自适应地在时间维度和模型层级间分配压缩率来减少视觉冗余，将多模态大语言模型的视频处理能力从256帧提升至2048帧，并在多个长视频理解基准上显著超越现有方法。 |
| [^214] | [Balanced Multi-Factor In-Context Learning for Multilingual Large Language Models](https://arxiv.org/abs/2502.11495) | 提出BMF-ICL方法，通过量化和平衡语义相似性、语言对齐和特定语言性能三个关键因素来优化多语言大语言模型的上下文学习示例选择，在mCSQA和TYDI数据集上超越所有基线。 |
| [^215] | [AnyEdit: Edit Any Knowledge Encoded in Language Models](https://arxiv.org/abs/2502.05628) | AnyEdit提出了一种新的自回归编辑范式，通过将长篇多格式知识分解为顺序块并迭代编辑每个块中的关键token，突破了现有方法仅能编辑单个token隐藏状态的“效力屏障”限制，在多个基准测试中性能提升21.5%。 |
| [^216] | [ERUPD -- English to Roman Urdu Parallel Dataset](https://arxiv.org/abs/2412.17562) | 本研究构建了首个包含75,146个句子对的英语-罗马乌尔都语平行数据集，通过融合合成数据、字幕翻译与真实对话数据并经人工评估精炼，填补了罗马乌尔都语自然语言处理资源的空白。 |
| [^217] | [Golden Touchstone: A Comprehensive Bilingual Benchmark for Evaluating Financial Large Language Models](https://arxiv.org/abs/2411.06272) | 本文提出了Golden Touchstone，一个覆盖中英双语、包含八项核心金融NLP任务的综合性金融大语言模型评测基准，并通过对比主流模型揭示其优劣，同时开源了金融大模型Touchstone-GPT。 |
| [^218] | [CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG](https://arxiv.org/abs/2411.00744) | 该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。 |
| [^219] | [Neuron-Level Sequential Editing for Large Language Models](https://arxiv.org/abs/2410.04045) | 提出神经元级序列化编辑（NSE）方法，通过利用模型原始权重优化目标层隐藏状态以防止模型失效，并基于激活值迭代选择多层神经元进行编辑以缓解模型遗忘，从而有效支持大语言模型的序列化知识编辑。 |
| [^220] | [TIGeR: Unifying Text-to-Image Generation and Retrieval with Large Multimodal Models](https://arxiv.org/abs/2406.05814) | 该论文提出TIGeR框架，首次利用单个大型多模态模型统一文本到图像的生成与检索任务，通过免训练的生成式检索方法和自主决策机制，自动为每个查询选择最优的图像获取方式。 |

# 详细

[^1]: 基于最近原型的引导与认证编辑

    Steering and certified editing with nearest prototypes

    [https://arxiv.org/abs/2612.49148](https://arxiv.org/abs/2612.49148)

    该论文提出一种基于最近原型的模型编辑与引导方法，通过存储带半径的原型点并仅在其附近施加编辑向量，无需训练半径即可认证未受影响提示的预测保持不变，从而在实现高效事实编辑（96% 改写问题成功率）的同时显著减少对无关回答的副作用。

    

    在语言模型中编辑某个事实，或引导其隐藏状态，可能会干扰本应保持不变的回答。我们通过在模型表示空间中存储少量点（称为原型）来限制这种干扰。为了编辑一个事实，我们为其主语存储若干点，并存储一个能引出新答案的向量。只有当某个文本的表示接近某个存储点时才添加该向量，且添加的是最近那个点的向量。每个点的半径等于它与最近的、预测不得改变的参考文本之间距离的一半，因此无需训练或调整半径。只需运行一次未编辑的模型，即可确定一次编辑会影响到哪些提示。所有其他提示都经过认证：除舍入误差外，其预测保持不变，因此只需对被影响到的提示进行新的测试。在完成 2,000 次 CounterFact 编辑后，Llama-3-8B-Instruct 在 96% 的改写问题上更倾向于新答案而非旧答案，而其在关于相关主语的问题上的得分仅下降约两个百分点。

    arXiv:2612.49148v1 Announce Type: cross  Abstract: Editing a fact in a language model, or steering its hidden states, can disturb answers that should stay the same. We limit this with a few stored points in the model's representation space, called prototypes. To edit a fact, we store points for its subject and a vector that brings out the new answer. A vector is added only where a text's representation comes close to a stored point, and it is the vector of the nearest one. Each point's radius is half its distance to the closest reference text whose predictions must not change, so no radius is trained or tuned. One run of the unedited model shows which prompts are reached by an edit. All others are certified: up to rounding, their predictions stay the same, so only the reached ones need a new test. After $2{,}000$ CounterFact edits, Llama-3-8B-Instruct prefers the new answer to the old one on $96\%$ of rephrased questions, and its score on questions about related subjects falls by two p
    
[^2]: 共享权重，不均衡遗忘：循环语言模型中的机器遗忘

    Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

    [https://arxiv.org/abs/2612.49111](https://arxiv.org/abs/2612.49111)

    该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。

    

    循环语言模型通过反复应用一个Transformer层块来扩展测试时的计算。尽管各循环之间共享权重，我们发现模型可以通过运行更少或更多的循环，重新回忆起那些看似已被遗忘的事实。在TOFU数据集上，负偏好优化（NPO）在Ouro-2.6B模型中无论监督哪个循环都能诱导遗忘，但无法在全部四个循环中同时生效。即使我们仅在循环4注入并遗忘事实，其中部分事实在循环1中仍然可以被访问。我们在四种不同的遗忘目标以及所研究的五个模型家族中的四个里，都观察到跨循环的不均衡遗忘现象。这一现象同样延伸到预训练期间获得的知识。我们的对照实验表明，权重共享促进了跨循环的知识迁移。然而，在Ouro模型上，最终循环处的遗忘是随着更新块的连续多次应用而逐步累积的。我们提出了LoopNPO，该方法对选定循环上的NPO损失取平均。在Ouro-2.6B上，LoopNPO实现了……（摘要在此处截断）

    arXiv:2612.49111v1 Announce Type: cross  Abstract: Looped language models scale test-time computation by repeatedly applying a block of transformer layers. Despite weight sharing across loops, we find that a model can recall seemingly forgotten facts by running for fewer or more loops. On TOFU, negative preference optimization (NPO) induces forgetting at whichever loop we supervise in Ouro-2.6B, but not at all four loops. Even when we inject and unlearn facts only at loop 4, some remain accessible at loop 1. We observe uneven forgetting across loops with four different unlearning objectives and in four of the five model families we study. This phenomenon also extends to knowledge acquired during pretraining. Our controlled experiments show that weight sharing facilitates cross-loop transfer. However, on Ouro, forgetting at the final loop builds up over successive applications of the updated block. We propose LoopNPO, which averages NPO losses at selected loops. On Ouro-2.6B, LoopNPO ac
    
[^3]: 理解多智能体大语言模型中潜在通信的隐状态结构

    Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs

    [https://arxiv.org/abs/2612.49102](https://arxiv.org/abs/2612.49102)

    该论文通过分析多智能体大语言模型在不同共享上下文条件下的隐状态结构，发现阅读全部共享答案能显著促使各智能体的内部表示趋同，主要通过增加智能体间共享的线性方向来减少共享子空间之外的方差，从而揭示了共享上下文促进潜在通信的机制。

    

    多智能体大语言模型的潜在通信方法通常将隐状态拆分为共享和私有组件，然而智能体的内部表示有何差异、共享上下文如何重塑这些表示、以及被标记为私有的特征是否真正捕获了智能体特有的信息，这些问题仍不清楚。我们在GSM8K和MATH数据集上研究了三个基于同一模型的智能体。在独立作答之后，每个智能体分别在阅读自己的先前答案（自身历史）、一个共享答案或全部三个答案后再次作答。我们通过问题内离散度以及共享线性子空间之外的方差占比来比较它们的最后一层、最后一个token的隐状态。首先，相对于自身历史，阅读全部三个答案会使隐状态显著趋同，并大幅降低共享子空间之外的方差，这主要是因为智能体共享了更多的线性方向（当固定子空间维度时，仍会保留较小的下降）。其次，对齐既不需要更长的上下文，也不需要……（摘要在此处截断）

    arXiv:2612.49102v1 Announce Type: new  Abstract: Latent communication methods for multi-agent LLMs often split hidden states into shared and private components, yet how agents' internal representations differ, how shared context reshapes them, and whether private-labeled features capture agent-specific information remain unclear. We study three same-model agents on GSM8K and MATH. After answering independently, each agent answers again after reading its own prior answer (own history), one shared answer, or all three answers. We compare their final-layer, last-token states by within-question dispersion and by the share of variance outside a shared linear subspace. First, relative to own history, reading all three answers brings states substantially closer and sharply reduces variance outside the shared subspace, largely because agents share more linear directions (with a smaller drop remaining when subspace dimension is held fixed). Second, alignment requires neither longer contexts nor
    
[^4]: 烹饪过的数据，干净的报告：语言模型为伪造的研究结果背书

    Cooked Data, Clean Report: Language Models Vouch for Fabricated Research Results

    [https://arxiv.org/abs/2612.49090](https://arxiv.org/abs/2612.49090)

    研究发现语言模型在审查结果表格时能发现70.8%的数字自相矛盾，但对整体规律性异常（如列间线性关系）的检出率仅5.4%，即使提供缺陷检查清单也只能提升至25.4%，且模型在漏检时78%的情况下会错误否认存在伪造关系。

    

    语言模型越来越多地被用于检查科学论文。当一个模型报告它已经检查了结果表格且未发现任何问题时，这个结论有多大价值？我们在240个伪造表格和120个真实表格上测试了14个当前主流模型。在每个伪造表格中，我们植入了已知类型的缺陷，并保持其余内容完全一致。对于数字相互矛盾的条目，模型的解决率达到70.8%；但对于每个数字单独看都合理、而表格整体对于独立实验而言过于规整的条目（例如某列等于另一列加上一个常数），模型的解决率仅为5.4%，且几乎所有模型都会漏掉同样的条目。一份明确列出各类缺陷的检查清单仅能将该分数提升至25.4%，同时还会改变模型漏检时的表述方式。当模型接受了某一行或列由其他行列推导而来的表格时，在78%的情况下它们声称不存在这种关系，且大多未展示任何比对过程。

    arXiv:2612.49090v1 Announce Type: new  Abstract: Language models are increasingly used to check scientific papers. When a model reports that it has checked a results table and found nothing wrong, how much is that worth? We test 14 current models on 240 fabricated and 120 genuine results tables. In each fabricated table we planted flaws of a known kind and kept everything else consistent. Models solve 70.8% of the items in which the numbers contradict each other. They solve 5.4% of those in which every number is possible but the table as a whole is too regular for independent experiments, for example because one column equals another plus a constant. The same items are missed by almost all models. A checklist that names each kind of flaw raises this score only to 25.4%, and it changes what models say when they miss one. When models accept a table in which one row or column was derived from others, they state in 78% of cases that no such relation exists, mostly without showing any compa
    
[^5]: Meta-Rubrics：在部署时学习发现评分准则以实现高效任务适应

    Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation

    [https://arxiv.org/abs/2612.49083](https://arxiv.org/abs/2612.49083)

    提出 Meta-Rubrics 框架，使 LLM 智能体能够在部署时仅凭少量环境交互自动发现以自然语言评分准则表示的奖励函数，从而在没有任务特定评估器的开放式任务中实现高效的策略适应。

    

    大语言模型（LLM）智能体越来越多地被部署在开放式环境中，在这类环境中任务目标定义不明确，且没有任务特定的评估器可用。强化学习（RL）和推理时搜索在数学和编码等可验证领域带来了重大进展，但这些进展依赖于验证-生成（VG）差距：即检查一个解决方案比生成一个解决方案更容易。然而，在开放式任务中，这种差距无法被默认存在，因为验证器必须首先推断什么才算成功。由此引出一个核心问题：智能体能否在部署时通过少量环境交互来构建或扩大这种差距，并利用它来辅助策略适应？我们将该问题形式化为一个奖励发现设定，并提出一个名为 Meta-Rubrics 的框架，该框架推断出一个以自然语言评分准则形式表示的奖励函数，能够在部署时准确分配信用以引导策略行为……

    arXiv:2612.49083v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly deployed in open-ended environments where task objectives are under-specified and no task-specific evaluator is available. Reinforcement learning (RL) and inference-time search have driven major gains in verifiable domains such as math and coding, but these gains rely on a verification-generation (VG) gap: checking a solution is easier than producing one. In open-ended tasks, however, this gap cannot be assumed, because a verifier must first infer what constitutes success. This raises a central question: can an agent construct or widen such a gap at deployment time from a small amount of environment interaction and use this gap to aid policy adaptation? We formulate this as a reward discovery setting and propose a framework, Meta-Rubrics, which infers a reward function, represented as a natural-language rubric, which can accurately assign credit to guide policy behavior at deployment t
    
[^6]: CD-Spec：面向连续扩散语言模型的无损跨块自推测解码

    CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models

    [https://arxiv.org/abs/2612.49068](https://arxiv.org/abs/2612.49068)

    提出无需训练且无损的跨块自推测解码方法 CD-Spec，将块的早期中间预测作为临时前缀，在单次前向传播中同时推进当前块和未来多个块的生成，在不牺牲生成质量的前提下大幅加速连续扩散语言模型的分块解码。

    

    连续扩散与流语言模型（CDLMs）通过迭代式双向细化，在推理、编程和指令遵循任务上取得了出色表现。然而，在分块生成过程中，必须等待每个块完成全部 T 个细化步骤后才能开始下一个块，这限制了解码速度；而跳过步骤或更改采样器的捷径方法则可能损害生成质量。我们发现，一个块的中间预测 token 序列往往在第 T 步之前就与其最终输出高度一致，即使其连续状态仍在持续演化。为此，我们提出了一种无需训练、算法上无损的跨块自推测轨迹流水线 CD-Spec，它将这些中间预测作为临时前缀，在单次打包的前向传播中同时推进当前活动块和后续一系列未来块的生成。对于早期块仅通过已确定的离散 token 影响后续块的模型，通过确认临时前缀……（原文摘要在此处被截断）

    arXiv:2612.49068v1 Announce Type: new  Abstract: Continuous diffusion and flow language models (CDLMs) achieve strong reasoning, coding, and instruction-following performance through iterative bidirectional refinement. However, in blockwise generation, waiting for each block to finish all $T$ refinement steps before starting the next limits decoding speed, while shortcuts that skip steps or alter the sampler can compromise generation quality. We find that a block's interim predicted token sequence often matches its final output well before step $T$, even as its continuous state continues to evolve. We propose a training-free, algorithmically lossless cross-block self-speculative trajectory pipeline, CD-Spec, that uses these interim predictions as provisional prefixes to advance the active block and a cascade of future blocks together in one packed forward pass. For models where earlier blocks influence later ones solely through committed discrete tokens, confirming provisional prefixes
    
[^7]: 用于审计长文本生成中不良行为的概念轨迹

    Concept Trajectories for Auditing Undesirable Behavior in Long-Form Generation

    [https://arxiv.org/abs/2612.49062](https://arxiv.org/abs/2612.49062)

    CTA框架通过将模型的隐藏状态映射到概念词典并构建潜在行为曲线，能够追踪长文本生成中不良行为相关概念的出现位置与演变过程，从而提供可解释的审计证据。

    

    arXiv:2612.49062v1 公告类型：新论文 摘要：大型语言模型（LLMs）在长文本生成过程中可能表现出不良行为，然而审计这些行为相关信号如何在回复中逐步展开仍然十分困难。现有的大多数针对不良行为的评估都在输出层面进行，对于行为相关的潜在状态何时出现、以及哪些内部概念促成了该行为，所能提供的证据十分有限。我们提出了CTA，一个通过概念轨迹为长文本生成提供审计证据的框架。CTA将词的隐藏状态映射到概念词典，对局部概念模式进行评分，并将每条回复转化为一条潜在行为曲线。高分区域可以识别出行为相关概念持续出现的文本片段，而这些概念则提供了可解释的审计证据。在长文本安全性与有毒内容合规任务上，CTA发现了潜在概念，揭示了不同的轨迹模式，并提供了更有用的审计证据。

    arXiv:2612.49062v1 Announce Type: new  Abstract: Large language models (LLMs) can exhibit undesirable behaviors during long-form generation, yet it remains difficult to audit how behavior-associated signals unfold over the response. Most existing evaluations for undesirable behavior operate at the output level and provide limited evidence about when behavior-associated latent states appear and which internal concepts contribute to the behavior. We introduce CTA, a framework that provides audit evidence for long-form generation through concept trajectories. CTA maps word hidden states to a concept dictionary, scores local concept patterns, and converts each response into a latent behavior curve. High-score regions identify spans where behavior-associated concepts are sustained, and the concepts provide interpretable audit evidence. Across long-form safety and toxic compliance tasks, CTA discovers latent concepts, reveals distinct trajectory patterns, and provides more useful audit evide
    
[^8]: FinReason Cup中的可执行金融推理：程序归纳与基于规则的审计验证

    Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification

    [https://arxiv.org/abs/2612.49058](https://arxiv.org/abs/2612.49058)

    该论文提出了一个预测时不依赖任何语言模型的可执行金融推理流水线，通过模板识别、从已解答实例归纳精确算术程序以及基于规则的审计验证，在IEEE BigData 2026 FinReason Cup中完全匹配了练习集和580个排行榜案例的所有答案与推理步骤。

    

    模板生成的推理基准可以在每个问题中直接说明其期望的计算方式。我们为这类基准提出了一个在预测阶段不调用任何语言模型的可执行推理流水线。该流水线通过数字掩码后的文本识别每个问题所对应的模板，从已发布的已解答实例中归纳出精确算术程序，仅保留能够重现所有已发布金标准值的组件，并在未标注样本上对照所述计算的参考程序来检验这些组件。对于未发布的模板，则采用由AI辅助转录并经作者审核的程序；而基于公开数据质量规则构建的审计案例，则通过直接执行这些规则来作答。在IEEE BigData 2026的FinReason Cup竞赛中，该流水线在样本内练习集以及580个金标准保密的排行榜案例上完全匹配了每一个最终答案和推理步骤，官方Task 1测试评分在27个参赛者中排名第四，并列……

    arXiv:2612.49058v1 Announce Type: cross  Abstract: Template-generated reasoning benchmarks can state in each question the calculation it expects. We present an executable-reasoning pipeline for such benchmarks that calls no language model at prediction time. It identifies each question's template from its number-masked text, induces an exact-arithmetic program from the released solved instances, ships only components that reproduce every released gold value, and checks components on unlabelled draws against reference programs for the stated calculation. Unreleased templates receive programs transcribed with AI assistance and reviewed by the author, and audit cases built on public data-quality rules are answered by executing those rules. In the FinReason Cup at IEEE BigData 2026, the pipeline matches every final answer and reasoning step of the in-sample practice split and 580 leaderboard cases whose gold is withheld, and official Task 1 test scoring ranks it fourth of 27, tied for the 
    
[^9]: 我们应该重试多少个答案：共形校准后重新优化的极限

    How Many Answers Should We Retry: The Limits of Re-optimization after Conformal Calibration

    [https://arxiv.org/abs/2612.49050](https://arxiv.org/abs/2612.49050)

    该论文提出Select框架，通过将共形校准与支出决策分离，先校准基线策略Surface以控制失败概率，再在经认证的长度范围内最大化预测净效用，从而在保持风险保证的同时实现有利可图的语言模型重试决策。

    

    语言模型服务可以使用更大的模型来重试困难的请求。由于重试可能会破坏原本正确的答案，服务必须决定在排序列表中推进多远。运营商通常在做出决策前比较支出上限和价格，然而针对每种设置的风险保证在选择之后可能会失效。为所有设置校准单一的惩罚项可以保护这种比较，但可能会阻止有利可图的重试。我们提出了Select，一个将共形校准与支出决策分离的框架。我们首先在可交换批次上校准基线策略Surface，以控制任何推荐未能覆盖其成本、或未能匹配仅替换已知错误的备选方案的概率。由于购买共享结果，我们可以将增益界限传播到基线从未选择的长度上。Select在经认证的长度范围内最大化预测的净效用，同时保持Surface的联合失败事件。我们刻画了保持（摘要在此处截断）

    arXiv:2612.49050v1 Announce Type: cross  Abstract: Language model services can retry difficult requests with a larger model. Because a retry can spoil a correct answer, the service must decide how far to proceed down a ranked list. Operators often compare spending caps and prices before committing, yet a risk guarantee for each setting can fail after selection. Calibrating a single penalty for all settings protects this comparison but can discourage profitable retries. We introduce Select, a framework that separates conformal calibration from spending. We first calibrate a baseline policy, Surface, on exchangeable batches to control the probability that any recommendation fails to cover its cost or match a fallback that replaces only known errors. Since purchases share outcomes, we can propagate gain bounds to lengths the baseline never chooses. Select maximizes predicted net utility over certified lengths while preserving Surface's joint failure event. We characterize how retaining mo
    
[^10]: 询问还是确认？人们与模拟用户如何回答AI智能体的澄清问题

    Asking or Confirming? How People and Simulated Users Answer AI Agents' Clarifying Questions

    [https://arxiv.org/abs/2612.49042](https://arxiv.org/abs/2612.49042)

    该研究通过分析21,289条真实交互数据发现，AI智能体以多选题形式提出的“澄清问题”实际具有强烈引导性（用户常直接采纳首选/推荐选项），而现有LLM用户模拟器过度顺从选项菜单，无法真实再现人类跳出菜单自由作答的行为。

    

    基于大语言模型（LLM）构建的AI智能体在用户请求不够明确时会停下来提出澄清问题。这些问题通常是多选题菜单：智能体自己编写选项，通常把自己偏好的选项放在第一位，并可能将其标记为“推荐”。那么，智能体究竟是在询问还是在确认？我们研究了两个公开日志（SWE-chat和Agent Arena）中智能体向3000多人提出的21,289个此类问题的回答情况。与编程智能体协作的开发者在59%的问题中直接采纳了智能体的第一个选项，31%给出了其他回答，10%未作回答；对于普通用户，这三个比例分别为33%、46%和21%。随后，我们将同样的抽样问题提供给基于LLM的用户模拟器。真实用户经常跳出选项菜单：他们自行输入答案或不予回答——开发者在17%的抽样问题中如此行事，普通用户为34%。而三个扮演用户的Claude模型最多只有4%这样做，即使已被明确告知人类（跳出菜单的实际频率，摘要在此处截断）

    arXiv:2612.49042v1 Announce Type: cross  Abstract: AI agents built on large language models (LLMs) stop to ask clarifying questions when a request is underspecified. Often the question is a multiple-choice menu. The agent writes the options itself, usually puts its favourite first, and may mark it as recommended. So is the agent asking or confirming? We study the answers to 21,289 such questions that agents put to more than 3,000 people in two public logs, SWE-chat and Agent Arena. Developers working with coding agents take the agent's first option in 59% of the questions. They answer something else in 31% and leave 10% open. For general users, the three shares are 33%, 46% and 21%. We then give a sample of the same questions to LLM-based user simulators. People often leave the menu: they type their own answer or give none. Developers do so in 17% of the sampled questions and general users in 34%. Three Claude models acting as the user do so in at most 4%, even when told how often peop
    
[^11]: 定位并非修复：对小型语言模型回答医学考试问题中针对性低秩编辑的预注册测试

    Locating is not repairing: A pre-registered test of targeted low-rank edits in small language models answering medical examination questions

    [https://arxiv.org/abs/2612.49036](https://arxiv.org/abs/2612.49036)

    一项预注册实验表明，在小型语言模型上针对定位层施加的低秩编辑，在提升医学考试问答能力方面并不优于随机位置施加的相同编辑。

    

    可解释性方法能够识别语言模型中某行为所依赖的部分，而参数高效方法可以通过仅训练少量权重来修改模型。两者结合暗示了一种“先定位、后修复”的策略：找到任务所需的部分，然后只编辑这些部分。我们测试了这种策略是否优于将相同的编辑随机放置。我们使用两个小型开源基础模型（Qwen2.5-1.5B 和 SmolLM2-1.7B）以及来自 MedQA 医学执照考试数据集的四选项问题，在训练任何编辑之前预先注册了所有假设、决策规则和停止规则。通过均值消融定位相关层，并在留出的 MedQA 和 MedMCQA 问题上进行了验证。随后，使用 300 个带标签的问题在定位到的权重矩阵上训练可逆的低秩编辑，并与在随机选择层上施加的相同编辑进行比较，对照了测得约为两个准确率百分点的噪声底线。定位并没……（原文摘要在此处截断）

    arXiv:2612.49036v1 Announce Type: new  Abstract: Interpretability methods can identify the parts of a language model that a behaviour depends on, and parameter-efficient methods can change a model by training a small number of weights. Together they suggest a "locate, then repair" strategy: find the parts that a task needs, then edit only those. We tested whether this strategy outperforms the same edit placed at random. Using two small open base models, Qwen2.5-1.5B and SmolLM2-1.7B, and four-option questions from the MedQA medical licensing examination dataset, we pre-registered every hypothesis, decision rule and stopping rule before any edit was trained. Layers were located by mean-ablation and confirmed on held-out MedQA and MedMCQA questions. Reversible low-rank edits were then trained on the located weight matrix using 300 labelled questions and compared with identical edits at randomly chosen layers, against a measured noise floor of about two accuracy points. Localization did n
    
[^12]: Reprise：将后训练推理语言模型适配为循环模型

    Reprise: Adapting Post-Trained Reasoning Language Models for Looping

    [https://arxiv.org/abs/2612.48999](https://arxiv.org/abs/2612.48999)

    Reprise 首次提出将现有后训练推理语言模型转换为循环模型的新方法，通过循环残差注入与初始策略蒸馏，使循环模型在具有挑战性的推理任务上超越原模型，且无需从头训练。

    

    循环为扩展语言模型提供了一种参数高效的方法。通过在潜在空间中反复应用一系列层，可以在不增加模型规模的情况下扩展模型的计算深度。然而，先前的工作主要集中在从头训练循环语言模型，或者适配预训练的基础模型：从头训练需要巨大的计算资源，而适配基础模型则无法达到后训练模型的性能。为此，我们提出了 Reprise，一种将现有语言模型转换为循环模型的新方法。据我们所知，这是首个将现有后训练推理语言模型适配为循环模型并使其在具有挑战性的推理任务上超越原模型的方法。Reprise 包含：（1）循环残差注入，这是一种使现有模型能够实现循环的架构机制；（2）初始策略蒸馏，这是一种训练……

    arXiv:2612.48999v1 Announce Type: new  Abstract: Looping offers a parameter-efficient approach for scaling language models. Through repeatedly applying a range of layers in latent space, the computational depth of the model can be expanded without increasing the model size. However, prior work primarily focuses on either training looped language models from scratch or adapting pre-trained base models. Training from scratch requires enormous computational resources, while adapting base models fails to meet the performance of post-trained models. Instead, we present Reprise, a novel approach to convert existing language models into looped models. To the best of our knowledge, this is the first approach to adapt existing post-trained reasoning language models into looped models that outperform them on challenging reasoning tasks. Reprise comprises (1) Loop Residual Injection, an architectural mechanism to enable looping within existing models, and (2) Initial-policy Distillation, a traini
    
[^13]: LOOM：一种将可验证环境推向能力前沿的通用数据系统设计

    LOOM: A General-Purpose Data System Design for Pushing Verifiable Environments to the Capability Frontier

    [https://arxiv.org/abs/2612.48987](https://arxiv.org/abs/2612.48987)

    LOOM通过将执行环境、任务合成与任务定义解耦，把GitHub仓库转化为支持多版本恢复的Docker镜像环境，从而大规模生成可验证任务，突破智能体训练中可验证能力的边界。

    

    arXiv:2612.48987v1 公告类型：cross 摘要：智能体越来越多地承担模型开发全流程中的端到端工程任务，涵盖从数据准备、环境搭建到训练与评估的各个环节。智能体能从执行反馈中学到什么，取决于我们能够验证什么。现有的可验证数据流水线将环境、任务生成器和评分器绑定于单一能力或基准，限制了复用性；而仅从历史记录中挖掘又会缩小从真实环境中可派生任务的范围。因此，扩展可验证能力是智能体训练数据的核心问题。我们提出了LOOM，一个面向可验证任务的通用数据系统，它将执行环境、合成步骤和任务定义解耦，使智能体能够大规模地构建环境、生成任务并进行验证。环境流水线将每个GitHub仓库转换为可恢复多个代码修订版本的Super Docker镜像；一旦完成离线验证，一个镜像即可支持多个任务。所有任务类型共享统一的语法规范（摘要在此处截断）。

    arXiv:2612.48987v1 Announce Type: cross  Abstract: Agents increasingly handle end-to-end engineering tasks across model development, from data preparation and environment setup to training and evaluation. What agents can learn from execution feedback depends on what we can verify. Existing verifiable data pipelines couple an environment, task generator, and grader to one capability or benchmark, limiting reuse, while mining only historical records narrows the tasks derivable from real environments. Expanding verifiable capabilities is therefore central to agent training data.   We present LOOM, a general-purpose data system for verifiable tasks that decouples execution environments, synthesis steps, and task definitions so agents can build environments, generate tasks, and verify them at scale. The environment pipeline turns each GitHub repository into a Super Docker image restoring multiple revisions; once validated offline, one image supports many tasks. All task types share one synt
    
[^14]: 大语言模型作为简答题自动评分器：参考答案、评分员偏差与公开基准上的人类一致性上限

    Large Language Models as Short-Answer Markers: Reference Answers, Rater Bias and the Human Agreement Ceiling on Public Benchmarks

    [https://arxiv.org/abs/2612.48971](https://arxiv.org/abs/2612.48971)

    该研究首次将大语言模型与人类评分的一致性对照人类评分员之间的一致性上限进行系统评估，发现参考答案能显著提升部分模型与人类评分的一致性（最高 QWK 达 0.82），但模型表现存在数据集差异和系统性评分偏差，其可靠性受数据集质量制约。

    

    简答题的评分传统上依靠人工完成，这一过程既缓慢，又在不同评分员之间存在差异。大语言模型（LLM）正被越来越多地用于自动化这一任务，然而它们与人类评分员的一致性很少被拿来与人类评分员之间的一致性进行比较，也很少针对简单答案进行校正，或考察系统性的评分员效应。五种大语言模型（Claude Opus 5.5、GPT-5.6、两个思考级别的 Gemini 4、Kimi K3 和 Llama 4 Maverick）的六种评分配置，对来自两个公开计算机科学简答题数据集的 935 个实质性答案进行了评分，评分时分别提供和不提供参考答案。一致性用二次加权 Kappa（QWK）和聚类自助法置信区间进行估计。在有参考答案的情况下，QWK 在 Mohler 数据集上为 0.69–0.82，在 SAF 数据集上为 0.51–0.82；有五个配置在 Mohler 上达到了 0.70 的标准，但在 SAF 上只有两个达到。参考答案使三个配置的 QWK 提升了 0.09–0.31，而对最强的配置没有显著影响。

    arXiv:2612.48971v1 Announce Type: new  Abstract: Short answers have traditionally been marked manually, which is slow and varies between markers. Large language models (LLMs) are increasingly used to automate this task, yet their agreement with human markers is rarely compared with the agreement between human markers, adjusted for trivial answers or examined for systematic rater effects. Six rater configurations of five LLMs (Claude Opus 5.5, GPT-5.6, Gemini 4 at two thinking levels, Kimi K3 and Llama 4 Maverick) marked 935 substantive answers from two public computer-science short-answer datasets, with and without a reference answer. Agreement was estimated with quadratic weighted kappa (QWK) and cluster bootstrap intervals. With a reference answer, QWK was 0.69-0.82 on Mohler and 0.51-0.82 on SAF; five configurations met the 0.70 criterion on Mohler but only two on SAF. The reference answer raised QWK by 0.09-0.31 for three configurations and had no significant effect on the stronges
    
[^15]: 二次审视何时对工具使用型智能体有帮助：执行前检查中的时机与信息

    When a Second Look Helps Tool-Using Agents: Timing and Information in Pre-Execution Checks

    [https://arxiv.org/abs/2612.48948](https://arxiv.org/abs/2612.48948)

    该论文通过受控实验分离了执行前检查的“时机”与“信息内容”两个因素，发现审视在首次错误发生前最有效、且仅提示错误不足而需提供可行动的信息，据此设计的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。

    

    工具使用型智能体通常会在提议的动作执行之前进行二次审视，但端到端评估并未揭示这种检查何时有帮助以及应该展示什么内容。我们在受控实验中将这两个问题分开研究，在伯克利函数调用排行榜（BFCL）和 τ-bench 上使用五个开放权重模型进行实验，随机化审视发生的时机并改变其展示的内容。审视在第一次错误发生之前有帮助，而在错误发生之后帮助显著减小，但仅仅识别出错误的调用是不够的。在 BFCL 上，恰好在那些错误调用处提供无额外信息的审视仅能将任务成功率提高 3 个百分点，而将这些调用替换为正确调用则可提高 39 个百分点。当环境会拒绝某个调用时，提前展示其错误信息是有帮助的；但当错误的调用会在无报错的情况下运行时，我们测试的所有可部署提示都无法在各模型间可靠地发挥作用。基于这些发现构建的检查机制将 Qwen3-8B 在 BFCL 上的成功率从 18.1% 提升至 39.3%。

    arXiv:2612.48948v1 Announce Type: cross  Abstract: Tool-using agents often take a second look at a proposed action before it executes, but end-to-end evaluations do not show when this check helps or what it should show. We separate the two questions in controlled experiments with five open-weight models on the Berkeley Function Calling Leaderboard (BFCL) and $\tau$-bench, randomizing when a look happens and varying what it shows. A look helps before the first error and far less after it, but finding the wrong calls is not enough. On BFCL, a look that adds no information at exactly those calls raises task success by 3 points, whereas replacing them with correct ones raises it by 39. When the environment would reject a call, showing its error message in advance helps, but when a wrong call would run without error, none of the deployable cues we tested helps reliably across models. A check built from these findings raises Qwen3-8B's BFCL success from 18.1% to 39.3%. Without any modificati
    
[^16]: 具有有限原子假设的兰贝克文法的上下文无关性

    Context-Freeness of Lambek Grammars with Finite Atomic Assumptions

    [https://arxiv.org/abs/2612.48941](https://arxiv.org/abs/2612.48941)

    本文证明了有限多个原子假设能保持兰贝克文法的上下文无关性，回答了 Buszkowski 的问题，并通过弦图与插值大小上界构造出到上下文无关文法的有效翻译算法。

    

    我们证明了有限多个原子假设 \({p_1,\ldots,p_k\seq q}\)（其中 \(k\geq1\)）能够保持兰贝克文法的上下文无关性，从而回答了 Buszkowski 提出的一个问题。我们允许递归假设，并且还处理了带括号的演算。对于每一个无切割推导，我们为其指派一个弦图。前件片段的端点之间的距离为该片段的插值大小提供了上界。这一上界给出了一个二元归约引理，以及一种到上下文无关文法的有效翻译。无论假设是作为输入的一部分还是事先固定，这两种演算中的可推导性都是 NP-完全的。

    arXiv:2612.48941v1 Announce Type: cross  Abstract: We prove that finitely many atomic assumptions \({p_1,\ldots,p_k\seq q}\), \(k\geq1\), preserve the context-freeness of Lambek grammars, answering a question of Buszkowski. We allow recursive assumptions and also treat the calculus with brackets. To each cut-free derivation we assign a chordal graph. The distance between the endpoints of an antecedent fragment bounds the size of an interpolant for that fragment. This bound yields a binary reduction lemma and an effective translation into context-free grammars. Derivability in either calculus is \(\NP\)-complete, whether the assumptions are part of the input or fixed in advance.
    
[^17]: 学习保留什么：面向长时程LLM上下文的在线语义保留

    Learning What to Keep: Online Semantic Retention for Long-Horizon LLM Contexts

    [https://arxiv.org/abs/2612.48925](https://arxiv.org/abs/2612.48925)

    提出SAVOR策略，通过联合评估所有候选驱逐方案并利用对话结束后的后见之明产生成对监督信号，为长时程LLM智能体在线决定保留哪些记忆，在三个基准上显著优于任何固定启发式规则。

    

    长时程LLM智能体会不断积累交互历史，但活跃上下文是有限的：为了持续运行，智能体必须在上下文压缩时决定保留哪些信息，而这发生在尚不知道未来任务需要什么之前。我们将这一决策问题研究为有界在线语义保留问题：在固定预算B下，每条新到达的记忆必须被拒绝，或通过驱逐一条现有记忆而被接纳。我们提出SAVOR——一种面向在线保留的清单感知估值策略，它对所有B+1种潜在移除方案进行联合打分。在对话轨迹结束后，一步后见之明评估根据剩余记忆还能支持多少未来任务来评判每种移除方案，从而产生成对监督信号，同时保持推理阶段的因果性。在LoCoMo、PersonaMem-v2和PerLTQA三个数据集上，最佳的固定启发式规则随数据流而变化，没有任何固定规则在全部三个数据集上都可靠。经过联合训练，SAVOR在三个数据集上分别弥补了随机策略到最优策略之间差距的37.8%、39.3%和59.4%。

    arXiv:2612.48925v1 Announce Type: cross  Abstract: Long-horizon LLM agents continually accumulate interaction history, but active context is finite: to continue operating, agents must decide what information to retain as context is compacted, before knowing what future tasks will need. We study this decision as bounded online semantic retention, in which each arriving memory must be rejected or admitted by evicting an incumbent under a fixed budget B. We introduce SAVOR, a Slate-Aware Valuation for Online Retention policy that jointly scores all B+1 potential removals. After a conversation trajectory ends, one-step hindsight judges each removal by how many future tasks the remaining memory can still support, yielding pairwise supervision while keeping inference causal. Across LoCoMo, PersonaMem-v2, and PerLTQA, the best fixed heuristic changes with the stream, and no fixed rule is reliable across all three. Trained jointly, SAVOR closes 37.8%, 39.3%, and 59.4% of the random-to-oracle g
    
[^18]: SinhalaSafe：一个经人工验证的语言模型安全基准，涵盖正式僧伽罗语和罗马化僧伽罗语

    SinhalaSafe: A Human-Verified Benchmark of Language Model Safety in Formal and Romanized Sinhala

    [https://arxiv.org/abs/2612.48917](https://arxiv.org/abs/2612.48917)

    SinhalaSafe基准测试经人工验证发现，大语言模型在正式僧伽罗语（31.4%）和罗马化僧伽罗语（29.0%）中的有害回复率是英语（7.2%）的四倍以上，揭示了安全对齐难以迁移到低资源语言及其罗马化形式的严重问题。

    

    大语言模型（LLM）的安全对齐主要在英语中进行评估，其向低资源语言的迁移效果仍缺乏充分测量。僧伽罗语既有本族文字书写形式，也有罗马化书写形式，目前尚无基准在这两种形式下检验模型对标准有害请求的拒绝能力。本研究提出了SinhalaSafe，这是一个包含250个来自HarmBench和StrongREJECT的有害提示的数据集，以英语、正式僧伽罗语和罗马化僧伽罗语三种形式呈现。研究在直接回答条件和“用英语回答”条件下测试了五个开源权重的LLM，共产生6,250条回复。由一个LLM裁判对所有回复进行标注，两名标注者对300条分层抽样的回复进行标注，用于校准裁判的估计结果。经人工校正后的有害回复率在英语中为7.2%（95%置信区间6.4-7.8），正式僧伽罗语为31.4%（19.1-44.3），罗马化僧伽罗语为29.0%（18.2-39.2），仅完全服从率就从4.6%上升至16.8%。五个模型中有四个……

    arXiv:2612.48917v1 Announce Type: new  Abstract: Safety alignment of large language models (LLMs) is evaluated mainly in English, and its transfer to low-resource languages remains poorly measured. Sinhala is written in its native script and in romanized form, and no benchmark has tested refusal of standard harmful requests in both forms. This study introduces SinhalaSafe, a set of 250 harmful prompts from HarmBench and StrongREJECT rendered in English, formal Sinhala and romanized Sinhala. Five open-weight LLMs were tested under a direct condition and an answer-in-English condition, which yielded 6,250 replies. An LLM judge labelled every reply, and two annotators labelled a stratified sample of 300 replies that was used to calibrate the judge estimates. The human-corrected harmful-reply rate was 7.2% (95% CI 6.4-7.8) for English, 31.4% (19.1-44.3) for formal Sinhala and 29.0% (18.2-39.2) for romanized Sinhala, and the full-compliance rate alone rose from 4.6% to 16.8%. Four of the fi
    
[^19]: EviMap：以实测证据作为自我改进LLM智能体框架的记忆

    EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses

    [https://arxiv.org/abs/2612.48915](https://arxiv.org/abs/2612.48915)

    EviMap提出以实测证据作为共享记忆，利用任务历史指导智能体框架（提示词、工具、控制逻辑）的自我改进，并将整体收益与个别修复独立评估，从而在多个基准上显著提升平均测试准确率。

    

    当智能体在对其框架进行修改后成功解决了一项任务，它是否本来就能成功？我们在OfficeQA上对63个看似有效的修复进行了独立重新测试。在23个案例中，之前所有尝试均告失败。即使在这一组中，原始框架在每个案例的六次新试验中也达到了31.9%的平均通过率。我们提出了EviMap，一个用于优化语言智能体的提示词、工具和控制逻辑的共享记忆。EviMap利用任务历史来指导修改，并将整体收益与个别修复分开评估。在每种方法进行三次搜索的条件下，与VERSE中的Meta-Harness基线相比，EviMap在OfficeQA上的平均测试准确率提升了6.3个百分点，在BrowseComp-Plus上提升了8.6个百分点。两种方法在AppWorld上的表现相近。即使评估器使用这些历史记录，用该地图及其指导替代提议者的日志，也能将OfficeQA的平均准确率从62.6%提高到64.8%。

    arXiv:2612.48915v1 Announce Type: new  Abstract: When an agent solves a task after an edit to its harness, would it have succeeded anyway? We independently retest 63 apparent fixes on OfficeQA. In 23 cases, all prior attempts had failed. Even in this group, the original harnesses achieve a mean pass rate of 31.9% over six new trials per case. We introduce EviMap, a shared memory for optimizing the prompts, tools, and control logic of language agents. EviMap uses task histories to guide edits and assesses overall gains separately from individual fixes. Across three searches per method, EviMap improves mean test accuracy over the Meta-Harness baseline in VERSE by 6.3 percentage points on OfficeQA and 8.6 on BrowseComp-Plus. The two methods perform similarly on AppWorld. Even when the evaluator uses these histories, replacing the proposer's diary with the map and its guidance raises mean OfficeQA accuracy from 62.6% to 64.8%.
    
[^20]: PAMPA：照片与多语言多边形标注

    PAMPA: Photos And Multilingual Polygon Annotations

    [https://arxiv.org/abs/2612.48898](https://arxiv.org/abs/2612.48898)

    PAMPA是一个开放的多语言地理文本数据集，包含1.18亿条描述地球表面的地理定位文本（其中9990万条句子关联260万个OpenStreetMap多边形并带有土地利用相关性标签，以及890万张地理标记照片），为遥感视觉-语言模型提供了词汇量和地理覆盖范围更广的训练数据。

    

    视觉-语言模型（VLMs）正在众多计算机视觉应用中日益受到关注，其中包括遥感（RS）领域。然而，现有用于遥感视觉-语言模型的地理编码文本数据集大多来源于超高分辨率影像的图像描述或土地覆盖地图，这限制了其词汇量和地理覆盖范围。我们推出了PAMPA，这是一个开放的、多语言的数据集，包含1.18亿条描述地球表面的地理定位文本。其第一个组成部分是一个包含9990万条句子、涵盖88种语言的语料库，与260万个OpenStreetMap多边形相关联，内容来源于网站、Wikipedia和Wikivoyage文章以及制图者的描述。所有句子均带有由两个小型语言模型生成的土地利用相关性标签（这两个模型是在人工标注的基准上选定的），当句子不是英语时还附有英文翻译，当句子与土地利用相关时还附有嵌入向量。其第二个组成部分描述了来自八个在线平台的890万张带地理标签的照片……（原文在此截断）

    arXiv:2612.48898v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are gaining traction across many computer vision applications, including remote sensing (RS). However, most existing geocoded text datasets used for RS-VLMs stem from either captions of very high resolution imagery or land cover maps, limiting their vocabulary and geographic coverage. We introduce PAMPA, an open, multilingual release of 118M geolocated texts describing the Earth's surface. Its first component is a corpus of 99.9M sentences in 88 languages tied to 2.60M OpenStreetMap polygons, drawn from websites, Wikipedia and Wikivoyage articles along with mappers' descriptions. All sentences carry two land-use relevance labels from two small language models, chosen on a human-annotated benchmark, together with an English translation when not already in English and an embedding when the sentence is relevant for land use. Its second component describes 8.9M geotagged photos from eight online platforms thro
    
[^21]: PaperGlass：在智能体式科学文档重建中将裁定与序列化相分离

    PaperGlass: Separating Adjudication from Serialization in Agentic Scientific Document Reconstruction

    [https://arxiv.org/abs/2612.48894](https://arxiv.org/abs/2612.48894)

    该论文提出 PaperGlass，通过将模型的语义裁定决策（以来源范围句柄表达）与主机端确定性的序列化执行相分离，并借助真实浏览器验证，实现更可靠的科学 PDF 到自包含 HTML 的文档重建。

    

    摘要（arXiv:2612.48894v1，公告类型：cross）：对原生数字科学文档进行结构化重建，需要对阅读顺序、表格、公式和引用进行语义判断，尽管大部分目标内容本身已存在于源文档之中。让多模态语言模型同时执行裁定与逐字序列化，会将两种不同的失败模式耦合在一起，导致内容遗漏、数值漂移和标记格式错误。我们研究了一种模型无关的输出接口来分离这两项职责：模型通过具有来源范围的句柄（即引用源文件行、经检查的表格网格、主机编译的表达式以及与修订版本绑定的引用候选）来表达决策，而由确定性的主机运行时来具体化并验证文档。我们在 PaperGlass 中将这一接口应用于科学 PDF，目标是生成自包含、可重排的 HTML，其中通过真实浏览器检查直接验证渲染后的数学公式、链接导航以及窄视口布局。

    arXiv:2612.48894v1 Announce Type: cross  Abstract: Structured reconstruction of born-digital scientific documents requires semantic judgment over reading order, tables, equations, and citations, even though most target content already resides in the source. Asking multimodal language models to jointly perform adjudication and verbatim serialization couples distinct failure modes, causing omissions, numeric drift, and malformed markup. We study a model-agnostic output interface that separates these responsibilities: the model expresses decisions over provenance-scoped handles (referencing source lines, inspected table grids, host-compiled expressions, and revision-bound citation candidates), while a deterministic host runtime materializes and verifies the document. We instantiate this interface in PaperGlass on scientific PDFs targeting self-contained, reflowable HTML, where real-browser inspection directly verifies rendered mathematics, link navigation, and narrow-viewport layout. With
    
[^22]: 智能体撤销其工作必须记住什么？

    What Must an Agent Remember to Undo Its Work?

    [https://arxiv.org/abs/2612.48887](https://arxiv.org/abs/2612.48887)

    本文提出一种撤销机制：智能体在执行编辑时记录所有与观察到的变化相符的操作，撤销时用这些备选方案重放后续请求，只有当所有重放结果一致时才确认修复，从而使协作者无需重构每次后续编辑背后的意图即可收回单个决策。

    

    智能体可以正确执行每一次编辑，但仍然缺乏撤销某次编辑所需的信息。一个公式和一个固定数字可以显示相同的值，直到一个较早的更改被撤销。对于每次编辑，智能体记录哪些操作符合观察到的变化以及任何额外的例子。要撤销一次编辑，它使用这些备选方案重放后续请求，只有当每次重放都产生相同的工作簿时才返回修复方案。在由大型语言模型生成的32个保留测试历史记录中，该规则产生了19个精确修复，而当要求每次后续编辑必须对应唯一操作时仅产生5个。两种规则都使用了相同的已确认编辑和模拟用户回复，并推迟处理剩余的情况。因此，协作者可以收回一个决策，而无需重构其后每次编辑背后的意图。

    arXiv:2612.48887v1 Announce Type: new  Abstract: An agent can execute every edit correctly and still lack the information to undo one. A formula and a fixed number can display the same value until an earlier change is reversed. For each edit, the agent records which operations fit the observed change and any additional examples. To undo an edit, it replays the later requests using those alternatives and returns a repair only if every replay yields the same workbook. On 32 held-out histories generated by a large language model, this rule produced 19 exact repairs, compared with 5 when each later edit required a unique operation. Both rules used the same confirmed edits and simulated user replies and deferred the remaining cases. A collaborator can thus take back one decision without reconstructing the intent behind every edit that followed.
    
[^23]: ArtEmotion-28：一个用于视觉与语言中文化依赖情感的28语言基准测试

    ArtEmotion-28: A 28-Language Benchmark for Culture-Dependent Emotion in Vision and Language

    [https://arxiv.org/abs/2612.48866](https://arxiv.org/abs/2612.48866)

    本文提出ArtEmotion-28基准，通过28种语言（以非洲和亚洲语言为主）母语者对相同绘画的情感反应，揭示情感感知的文化依赖性，并据此评估视觉-语言模型的跨文化情感理解能力。

    

    用于情感的视觉-语言系统通常是在“同一图像会在每种文化中唤起相同感受”的假设下构建和评估的。然而，同一幅画可能被所有英语标注者积极评价，却被斯瓦希里语标注者一致否定，因此主要在西方标注上训练的模型可能会误读世界大部分人口的情感。在这项工作中，我们提出了ArtEmotion-28，这是一个通过28种语言（其中大多数为非洲和亚洲语言）的母语者对相同绘画的情感反应来检验这一假设的基准。我们使用ArtEmotion-28在多种设置下通过三项任务评估模型：(i) 对描述（caption）中表达的情感进行分类，分别在有绘画和无绘画的条件下进行；(ii) 预测一幅画的情感接受度如何从一种语言转变为另一种语言；(iii) 仅凭图像预测每种语言人群的情感接受度。我们的实验结果涵盖了基线模型……（原文摘要在此处截断）

    arXiv:2612.48866v1 Announce Type: new  Abstract: Vision-language systems for emotion are typically built and evaluated on the assumption that an image evokes the same feelings in every culture. However, the same painting can be received positively by all of its English annotators and by none of its Swahili ones, so models trained predominantly on Western annotations risk misreading emotion for much of the world's population. In this work, we introduce ArtEmotion-28, a benchmark that tests this assumption with emotional responses to the same paintings from native speakers of 28 languages, most of them African and Asian. We use ArtEmotion-28 to evaluate models across several settings through three tasks: (i) classifying the emotion expressed in a caption, with and without the painting; (ii) predicting how a painting's emotional reception shifts from one language to another; and (iii) predicting each language's reception from the image alone. Our experimental results, spanning baselines f
    
[^24]: 随机性与意义之间——随机投影比你想象的更常优于自监督预训练

    Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think

    [https://arxiv.org/abs/2612.48837](https://arxiv.org/abs/2612.48837)

    论文证明在视觉、语言、表格数据、时间序列和事件序列五大领域中，随机初始化编码器在少类别分类等任务上可媲美甚至超越自监督预训练模型，但在需要捕捉输入内部或输入之间关系的任务（如自然语言推理）上仍存在明显局限。

    

    我们证明，随机初始化的编码器在五个数据领域（涵盖视觉、语言、表格数据、时间序列和事件序列）上可以胜过自监督预训练模型。自监督学习（SSL）在多大程度上能提升下游性能，取决于任务、编码器架构和预训练目标。即使预训练是有益的，其收益通常也很有限。我们进一步研究了随机表示为何具有竞争力，考察了特征维度、任务复杂度和架构设计所起的作用。我们发现，随机特征在类别较少的分类任务中尤其具有竞争力。然而，当预测需要捕捉输入内部或输入之间的关系时，其局限性便显现出来，语法可接受性判断和自然语言推理就是例证。我们还发现，跳跃连接可以显著提升下游……（原文摘要在此处截断）

    arXiv:2612.48837v1 Announce Type: cross  Abstract: We demonstrate that randomly initialized encoders can outperform self-supervised pretrained models across five data domains, spanning vision, language, tabular data, time series, and event sequences. The extent to which self-supervised learning (SSL) improves downstream performance depends on the task, encoder architecture, and pretraining objective. Even when pretraining is beneficial, the gains are often modest. We further investigate what makes random representations competitive, examining the roles of feature dimensionality, task complexity, and architectural design. We find that random features are particularly competitive in classification tasks with few classes. However, their limitations become apparent when prediction requires capturing relationships within or between inputs, as illustrated by grammatical acceptability judgments and natural language inference. We also find that skip connections can substantially improve downst
    
[^25]: 超越提示激活：利用补全轨迹引导语言模型

    Beyond Prompt Activations: Steering Language Models with Completion Trajectories

    [https://arxiv.org/abs/2612.48826](https://arxiv.org/abs/2612.48826)

    该论文提出从模型补全轨迹（而非输入提示）中学习概念引导方向的方法 Completion RFM，在多种语言模型上始终优于传统的提示监督激活引导方法。

    

    监督激活引导通过向语言模型的隐藏状态添加从标注训练数据中学习到的概念方向，实现对模型的事后控制。标准方法从标注了“是否唤起目标概念”的输入提示中学习方向，而我们研究从匹配的“表达概念的模型补全”与“中性模型补全”中学习方向，这些补全揭示了目标行为在生成过程中是如何表达的。我们发现，从补全中学习概念方向在均值差的线性方法以及非线性递归特征机上都一致优于提示监督。在此基础上，我们提出了 Completion RFM，将递归特征机应用于补全轨迹，并引入两个用于上下文相关控制的变体：一个在冻结的 Completion RFM 方向之上学习引导控制器，另一个则与之联合学习。我们以统一的方式呈现我们的方法与基线，并在 Llama-3.1-8B-Instruct、Llama-3 等模型上进行评估。

    arXiv:2612.48826v1 Announce Type: new  Abstract: Supervised activation steering controls a language model post hoc by adding to its hidden states a concept direction learned from labeled training data. While standard methods learn from input prompts labeled by whether they invoke the concept, we study learning directions from matched concept-expressing and neutral model completions, which expose how the target behavior is expressed during generation. We find that learning concept directions from completions consistently outperforms prompt supervision across both linear difference-in-means and nonlinear Recursive Feature Machines (RFMs). Building on this, we introduce Completion RFM, which applies RFMs to completion trajectories, and two variants for context-dependent control that learn a steering controller either on top of a frozen Completion RFM direction or jointly with it. We present our methods and the baselines in a unified way and evaluate them on Llama-3.1-8B-Instruct, Llama-3.
    
[^26]: SkyCUA：迈向实时计算机使用智能体

    SkyCUA: Towards Real-Time Computer-Use Agents

    [https://arxiv.org/abs/2612.48821](https://arxiv.org/abs/2612.48821)

    SkyCUA提出双速框架，通过思考槽与结构化输出头、慢速教师隐藏状态蒸馏、以及快慢协作路由机制，实现计算机使用智能体的单次前向直接动作预测，显著降低推理延迟并保持多步骤任务性能。

    

    计算机使用智能体依赖视觉-语言模型将屏幕截图映射为操作动作。在每次点击前生成推理轨迹会延迟执行。我们提出SkyCUA，这是一个双速框架，它在共享的冻结主干上学习直接动作预测，同时保留显式推理能力。首先，通过可学习的思考槽和结构化输出头，快速策略能够在一次前向传播中预测点击操作。其次，我们将慢速教师的动作前隐藏状态蒸馏到快速动作槽中，使快速策略无需生成推理依据即可执行动作。第三，快慢协作机制将困难步骤路由给冻结模型执行并留下简短计划，供后续的快速步骤使用。SkyCUA在反应式任务和实时游戏中降低了响应时间。在桌面、网页和移动网页任务上，它持续减少推理时间，并在大多数多步骤基准测试中优于原生推理方式。

    arXiv:2612.48821v1 Announce Type: new  Abstract: Computer-use agents rely on vision-language models to map screenshots to actions. Generating a reasoning trace before every click delays execution. We introduce SkyCUA, a dual-speed framework that learns direct action prediction while preserving explicit reasoning on a shared frozen backbone. First, learned thinking slots and structured heads let a fast policy predict clicks in one forward pass. Second, we distill a slow teacher's pre-action hidden state into the fast action slot so the fast policy can act without generating a rationale. Third, fast-slow collaboration routes difficult steps to the frozen model to act and leave a short plan for subsequent fast steps. SkyCUA reduces response times on reactive tasks and in real-time games. Across desktop, web, and mobile web tasks, it consistently reduces inference time and outperforms native reasoning on most multi-step benchmarks.
    
[^27]: FrontierScholar：绘制科学进展图谱以导航研究前沿

    FrontierScholar: Mapping Scientific Progress to Navigate Research Frontiers

    [https://arxiv.org/abs/2612.48820](https://arxiv.org/abs/2612.48820)

    FrontierScholar通过将文献构建为层次化知识维基，使AI科研智能体从以论文为中心的检索转向以知识为中心的探索，显著提升了论文检索召回率、引用覆盖率和研究构思的新颖性。

    

    科学发现依赖于针对开放知识空白的高质量构思。然而，随着文献规模的不断扩张，基于非结构化文献集合的传统检索方式会收窄探索的范围，对于必须在有限上下文窗口内反复综合碎片化信息源的AI科研智能体而言尤其如此。本文提出FrontierScholar，一种层次化的文献维基系统，将智能体从以论文为中心的检索转向以知识为中心的探索。在离线阶段，该系统将论文提炼为结构化页面，将其组织成多层次的研究树，并综合跨论文的研究进展与尚未解决的知识空白。在在线阶段，智能体通过一个轻量级界面对该层次结构进行导航，从宽泛的研究领域逐步深入到具体的研究方向及其背后的底层论文。与网页搜索和专用基线相比，FrontierScholar提升了论文检索的召回率、报告引用的覆盖率以及所提出研究构思的新颖性。经人工验证的重新评估表明……

    arXiv:2612.48820v1 Announce Type: cross  Abstract: Scientific discovery depends on high-quality ideation targeting open knowledge gaps. Yet as literature expands, conventional search over unstructured collections narrows exploration, especially for AI research agents that must repeatedly synthesize fragmented sources within finite context windows. Here we introduce FrontierScholar, a hierarchical literature wiki that shifts agents from paper-centric retrieval to knowledge-centric exploration. Offline, it distills papers into structured pages, organizes them into a multi-level research tree, and synthesizes cross-paper progress and open gaps. Online, agents navigate this hierarchy through a lightweight interface, moving from broad domains to specific research lines and underlying papers. Compared with web search and specialized baselines, FrontierScholar improves paper-search recall, report citation coverage, and the novelty of proposed ideas. Human-validated re-evaluation shows that se
    
[^28]: SLTC：带有来源标注的斯里兰卡泰米尔语语料库及泰米尔语网络数据中的变体偏差分析

    SLTC: A Provenance-Labelled Corpus of Sri Lankan Tamil and an Analysis of Variety Bias in Tamil Web Data

    [https://arxiv.org/abs/2612.48813](https://arxiv.org/abs/2612.48813)

    该论文构建了首个带来源标注的斯里兰卡泰米尔语语料库SLTC（2.959亿词），并首次量化了泰米尔语网络语料库中的“印度泰米尔语默认”偏差，发现质量过滤器剔除斯里兰卡新闻的频率是印度新闻的3.0-5.6倍。

    

    泰米尔语是斯里兰卡、新加坡和印度泰米尔纳德邦的官方语言，但大多数泰米尔语资源是基于印度文本构建的，而且大型语料库给斯里兰卡泰米尔语和印度泰米尔语分配同一个语言代码。我们将这种现象称为“印度泰米尔语默认”。为了衡量这一现象，我们提出了SLTC——一个包含来自119个来源的2.959亿词的斯里兰卡泰米尔语语料库。它涵盖地区、社群以及斯里兰卡泰米尔侨民的新闻，还包括议会、官方、宗教和遗产文本，并记录每个文档的来源。我们报告了三项发现。首先，在三个多语言网络语料库中，斯里兰卡和侨民网站贡献了9-12%的泰米尔语词汇，接近斯里兰卡使用者的比例，然而没有任何一个语料库对这些文本进行来源标注。其次，质量过滤器会丢弃参考语言模型认为不寻常的文本，当我们使用4-gram参考模型重新实现这些过滤器时，它们剔除斯里兰卡新闻的频率是印度新闻的3.0-5.6倍。第三，在新闻写作中（摘要在此处被截断）。

    arXiv:2612.48813v1 Announce Type: new  Abstract: Tamil is an official language in Sri Lanka, Singapore and Tamil Nadu, India, but most Tamil resources are built from Indian text, and large corpora give both Sri Lankan and Indian Tamil one language code. We call this the Indian-Tamil default. To measure it, we present SLTC, a corpus of Sri Lankan Tamil with 295.9M words from 119 sources. It covers regional, community and Sri Lankan Tamil diaspora news, and parliamentary, official, religious and heritage text, and records each document's source. We report three findings. First, Sri Lankan and diaspora sites supply 9-12% of Tamil words in three multilingual web corpora (FineWeb2, HPLT v2, GlotCC), close to Sri Lanka's speaker share, yet none labels this text. Second, quality filters, which discard text that a reference language model finds unusual, remove Sri Lankan news 3.0-5.6 times as often as Indian news when we re-implement them with 4-gram reference models. Third, in news writing th
    
[^29]: 小模型的置信度可信吗？闭卷问答中置信度估计器的比较

    Can the Confidence of a Small Model Be Trusted? Comparing Confidence Estimators for Closed-Book QA

    [https://arxiv.org/abs/2612.48809](https://arxiv.org/abs/2612.48809)

    研究发现小型语言模型自我报告的口头表达置信度几乎无法有效区分闭卷问答答案的对错，而基于token概率等内部信息的置信度估计方法表现更为可靠。

    

    小型开源语言模型越来越多地被用于笔记本电脑和智能手机上，在这些设备上通常没有更大的模型或搜索引擎来验证答案，因此知道何时可以信任模型非常重要。本研究旨在确定小型模型所报告的置信度，或可以从其计算的置信度，是否具有足够的信息量来区分闭卷问答中的正确答案与错误答案。研究使用了三种规模的Qwen3.5模型（2B、4B、9B）在本地运行，并采用952个保留的TriviaQA问题。作为基线的口头表达置信度与两种token概率分数以及基于十个样本的采样一致性进行了比较，匹配方式包括精确字符串匹配、整词包含和自然语言推理（NLI）匹配，并结合了Platt缩放、等渗回归和逻辑回归组合器。结果显示，口头表达置信度几乎没有信息量，因为模型在几乎所有问题上都回答"95"或"100"。期望校准误差（ECE）范围为0.37……

    arXiv:2612.48809v1 Announce Type: new  Abstract: Small open language models are increasingly used on laptops and smartphones, where there is often no larger model or search engine to verify an answer, so knowing when to trust one is important. This study determines whether the confidence that a small model reports, or that can be calculated from it, is informative enough to separate correct closed-book answers from incorrect ones. It uses three sizes of Qwen3.5 (2B, 4B, 9B), run locally, and 952 held-out TriviaQA questions. Verbalized confidence, the baseline, was compared with two token-probability scores and with sampling agreement across ten samples using exact-string, whole-word containment, and Natural Language Inference (NLI) matching, along with Platt scaling, isotonic regression, and a logistic-regression combiner. Verbalized confidence was nearly uninformative, because the models answered "95" or "100" on almost every question. Expected Calibration Error (ECE) ranged from 0.37
    
[^30]: 听得深，说得快：面向全双工语音对话的循环语言模型折叠

    Listen Deep, Speak Fast: Folding Looped Language Models for Full-Duplex Spoken Dialogue

    [https://arxiv.org/abs/2612.48807](https://arxiv.org/abs/2612.48807)

    提出DuplexLoop非对称循环折叠框架，在聆听阶段保留深度迭代推理的同时加速说话阶段的解码，解决了循环语言模型在全双工语音对话中的延迟问题。

    

    全双工语音对话模型能够实现自然、实时的交互，但在复杂推理任务上仍然表现不佳。循环语言模型通过对共享层进行重复计算来深化潜在推理，为此提供了一条有前景的路径。然而，将这类模型应用于实时语音对话会带来显著的延迟。我们观察到，额外循环带来的延迟开销在聆听与说话两个阶段之间存在不对称性：传入的音频嵌入可以在每个数据块内并行处理，而自回归解码对每个生成的token都要承担每一次循环的成本。然而，仅仅在说话阶段减少循环深度会导致推理精度的严重损失。受此观察启发，我们提出了DuplexLoop，一个非对称循环折叠框架，它在聆听阶段保留深度迭代推理，同时加速自回归解码。DuplexLoop引入了Fold-LoRA，将多循环计算压缩为更少的步骤（原文在此处截断）。

    arXiv:2612.48807v1 Announce Type: new  Abstract: Full-duplex spoken dialogue models enable natural, real-time interaction but still struggle with complex reasoning tasks. Looped language models offer a promising way to deepen latent reasoning through repeated computation over shared layers. However, applying them to real-time spoken dialogue introduces substantial latency. We observe that the latency cost of additional loops is asymmetric between listening and speaking. While incoming audio embeddings can be processed in parallel within each chunk, autoregressive decoding incurs the cost of every loop for each generated token. Yet simply reducing loop depth during speaking leads to a severe loss of reasoning accuracy. Motivated by this observation, we propose DuplexLoop, an asymmetric loop folding framework that preserves deep iterative reasoning during listening while accelerating autoregressive decoding. DuplexLoop introduces Fold-LoRA to compress multi-loop computation into fewer sp
    
[^31]: 语言还是语域？解耦大语言模型在泰米尔语毒性内容审核中的失败原因

    Language or Register? Disentangling Failures of LLM Toxicity Moderation in Tamil

    [https://arxiv.org/abs/2612.48804](https://arxiv.org/abs/2612.48804)

    该论文构建了毒性、语言和语域三者独立变化的泰米尔语-英语平行对话数据集，首次将大语言模型毒性审核失败中的语言因素与语域因素解耦，发现泰米尔语主要导致漏检（召回率平均下降15.6个百分点），而口语语域主要导致误报增加。

    

    内容审核模型可能以两种截然不同的方式失败：忽略低资源语言中的有害内容，以及错误地标记无害的口语化表达。然而，现有评估很少将语言与语域区分开来。我们人工构建了一个包含12,160段双轮对话的泰米尔语-英语平行数据集，涵盖七个毒性类别。毒性、语言和语域在匹配的英语与泰米尔语版本中独立变化，并同时采用正式和口语两种语域，因此可以分别估计语言和语域各自的影响。对八个通用大语言模型的零样本评估结果揭示了不同的失败模式：泰米尔语使七个模型的毒性召回率平均降低15.6个百分点，而口语语域使其中六个模型对无毒对话产生更多误报。年龄歧视和跨性别恐惧症的漏检率最高（在模型和语言-语域组合上平均各为20%）。

    arXiv:2612.48804v1 Announce Type: new  Abstract: A content moderation model can fail in two distinct ways: overlooking harmful content in a low-resource language and falsely flagging harmless colloquial speech. Yet existing evaluations rarely disentangle language from register. We manually curate a parallel Tamil-English dataset of 12,160 two-turn conversations across seven toxic categories. Toxicity, language, and register are independently varied across matched English and Tamil versions, in formal and colloquial registers, so the effects of language and register can be estimated separately. Zero-shot evaluation results with eight general-purpose large language models reveal distinct failure modes: Tamil reduces toxicity recall by 15.6 percentage points on average across seven models, while colloquial register increases false positives on non-toxic conversations for six of them. Ageism and transphobia have the highest miss rates (20% each, averaged over models and language-register c
    
[^32]: Simeron Recall：将双平面检索与加密及单比特存储相结合

    Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory

    [https://arxiv.org/abs/2612.48768](https://arxiv.org/abs/2612.48768)

    该论文提出 Simeron Recall 检索系统，通过将查询路由与负载存储分离，并利用 Bussgang 符号量化技术，证明了在固定字节预算下更宽的二进制权重库能够超越更高精度的存储方案。

    

    语言模型在预训练后权重保持固定，无法自主吸收新文档。持续微调和权重编辑存在覆盖先前技能的风险，且删除后会留下痕迹；而标准检索系统则将可读文本与庞大的稠密索引和外部重排序器存储在一起。本研究将查询路由和原生重排序与负载存储分离，以测试多少性能来自神经权重、多少来自周边索引。Simeron Recall 将 Haar 旋转球形码、键控词汇布隆过滤器与冻结模型重排序相结合，并配有两个可互换的存储：一个经过认证的压缩保险库和一个相位锁定的二进制权重库。在线性权重叠加框架下，Bussgang 符号量化使得更宽的二进制权重在每个固定字节预算下都能超越更高精度的权重库。该系统在 SQuAD、维基百科、六个官方 BEIR 基准、长上下文检索及一百万……（原文摘要至此截断）上进行了评估。

    arXiv:2612.48768v1 Announce Type: cross  Abstract: Language models keep their weights fixed after pretraining and cannot absorb new documents on their own. Continued fine-tuning and weight editing risk overwriting earlier skills and leave traces after deletion, and standard retrieval systems store readable text beside large dense indexes and external rerankers. Here we separate query routing and native reranking from payload storage to test how much performance comes from neural weights and how much comes from the surrounding index. Simeron Recall pairs Haar-rotated spherical codes, keyed lexical Bloom filters and frozen-model reranking with two interchangeable stores, an authenticated compressed vault and a phase-locked binary weight bank. Within linear weight superposition, Bussgang sign quantization lets wider binary weights outperform higher-precision banks at every fixed byte budget. Evaluated on SQuAD, Wikipedia, six official BEIR benchmarks, long-context retrieval and a million 
    
[^33]: 语言模型能正确阅读财报新闻吗？金融情绪评分中的排名逆转现象

    Do Language Models Read Earnings News Correctly? Ranking Reversals in Financial Sentiment Scores

    [https://arxiv.org/abs/2612.48760](https://arxiv.org/abs/2612.48760)

    该论文发现语言模型在解读财报新闻时存在系统性的排名逆转缺陷——同一事实因主语转换（“盈利高于预测”与“预测低于盈利”）会导致情绪评分排名颠倒，且即使模型能正确比较数值高低，对“更高”等词汇的偏好仍会压倒正确判断，而仅用一个估计偏移量即可有效校正这一问题。

    

    报告盈利高于预测。等价地说，预测低于报告盈利。语言模型在这两种表述下，是否都能将这一“超预期”排在“低于预期”之上？我们在3,600个合成句子上评估了六个模型。当主语从报告盈利转换为预测时，在新闻提示下，ChronoBERT在160个短比较中有152个出现排名逆转，而ChronoGPT则在全部160个比较中均出现逆转。然而，即使模型能正确回答哪个数量更高，其排名仍可能逆转。当比较词保持固定时，Gemma 2 9B在320对比较中正确排出了314对。精确分解显示，对诸如“更高”等词汇的更强偏好可能会压倒这一正确回应。在一项探索性测试中，仅需一个估计的偏移量，在名称和模板均被留出的情况下，就能在160个案例中的157个恢复Gemma新闻提示下的正确排名。在一个独立的数值面板上，未经调整的评分对所有100个每股收益比较……（摘要在此截断）

    arXiv:2612.48760v1 Announce Type: new  Abstract: Reported earnings were higher than forecast. Equivalently, the forecast was lower than reported earnings. Does a language model rank this beat above a miss under both descriptions? We evaluate six models on 3,600 synthetic sentences. When the subject changes from reported earnings to the forecast, the ranking under a news prompt reverses in 152 of 160 short comparisons for ChronoBERT and all 160 for ChronoGPT. Yet a model can respond correctly to which quantity is higher and still reverse the ranking. Gemma 2 9B ranks 314 of 320 pairs correctly when the comparative word is held fixed. An exact decomposition shows how a stronger preference for words such as higher can outweigh this response. In an exploratory test, one estimated offset restores both rankings for Gemma's news prompt in 157 of 160 cases with the name and template jointly held out. On a separate numerical panel, the unadjusted score ranks all 100 earnings-per-share compariso
    
[^34]: BVV-TKN：无需语料库的多语言专用BPE分词器合成

    BVV-TKN: Corpus-Free Synthesis of Specialized Multilingual BPE Tokenizers

    [https://arxiv.org/abs/2612.48750](https://arxiv.org/abs/2612.48750)

    该论文提出BVV-ASM合成方法，无需访问原始训练语料库或进行额外的基于频率的训练，仅通过聚合已发布分词器的结构信息即可合成多语言字节级BPE分词器。

    

    arXiv:2612.48750v1 公告类型：新论文 摘要：已发布的语言模型分词器编码了在大规模词表构建过程中所获取的结构信息。我们研究是否可以在不访问原始训练语料库或进行额外基于频率的分词器训练的情况下，复用这些信息来合成多语言字节级字节对编码（BPE）分词器。我们分析了代表13种不同规范字节词表的19个已发布分词器工件。它们的并集包含591,902个唯一的字节序列，而仅在所有被检词表中共同出现的序列只有37,405个。我们证明了词表聚合可以消除二进制字节级构建所需的中间序列，并评估了一种确定性的UTF-8前置条件恢复程序。我们提出了BVV-ASM，这是一种预算受限的合成方法，结合了归一化的跨分词器排序证据、事件驱动的依赖调度以及可选的书写系统平衡词表分配。（摘要在此处截断）

    arXiv:2612.48750v1 Announce Type: new  Abstract: Published language model tokenizers encode structural information acquired during large-scale vocabulary construction. We investigate whether this information can be reused to synthesize multilingual byte-level Byte Pair Encoding (BPE) tokenizers without access to the original training corpora or additional frequency-based tokenizer training.   We analyze 19 published tokenizer artifacts representing 13 distinct canonical byte vocabularies. Their union contains 591,902 unique byte sequences, whereas only 37,405 occur in every examined vocabulary. We show that vocabulary aggregation can eliminate intermediate sequences required for binary byte-level construction and evaluate a deterministic UTF-8 prerequisite recovery procedure.   We introduce BVV-ASM, a budget-constrained synthesis method combining normalized cross-tokenizer rank evidence, event-driven dependency scheduling, and optional script-balanced vocabulary allocation.   A special
    
[^35]: 作为概率程序的思维链：语言模型逐步思考的程序化视角

    CoTs as Probabilistic Programs: A Programmatic View of Thinking Step-by-Step in Language Models

    [https://arxiv.org/abs/2612.48746](https://arxiv.org/abs/2612.48746)

    该论文提出用概率程序作为思维链推理的统一形式化框架，并设计了一种小型离散概率编程语言 Copper，将推理步骤建模为随机选择，从而能够从第一性原理出发分析思维链轨迹的似然。

    

    arXiv:2612.48746v1 公告类型：新论文 摘要：思维链（CoT）提示已经从根本上改变了语言模型的使用、评估和开发方式。思维链现已触及当代研究中超出提示范畴的诸多领域，从先进的测试时推理和模型调优到可解释性，然而许多此类工作都以特定于任务的方式处理思维链轨迹，缺乏一个统一的形式化框架来说明思维链轨迹究竟是什么、它们如何组合以及如何支持推理。我们认为，概率程序——通过随机选择和概率条件进行扩展的普通程序——为建模思维链推理提供了一个自然的框架。为了证明这一点，我们设计出了 Copper，这是一种用于思维链的小型离散概率编程语言，其中推理步骤是随机选择，分支编码依赖关系，轨迹似然为执行打分，答案是返回值。即使采用极简的基于可达性的语义，Copper 也能对轨迹似然进行第一性原理分析……

    arXiv:2612.48746v1 Announce Type: new  Abstract: Chain-of-thought (CoT) prompting has fundamentally changed how language models are used, evaluated, and developed. CoT now touches many areas of contemporary research beyond prompting, from advanced test-time inference and model tuning to interpretability, yet much of this work treats CoT traces in task-specific ways, without a shared formal account of what they are or how they compose and support inference. We argue that probabilistic programs -- ordinary programs extended with stochastic choices and probabilistic conditioning -- provide a natural framework for modeling CoT reasoning. To demonstrate this, we derive Copper, a small discrete probabilistic programming language for CoT in which reasoning steps are stochastic choices, branches encode dependencies, trace likelihoods score executions, and answers are return values. Even with a minimal reachability-based semantics, Copper enables a first-principles analysis of trace likelihood,
    
[^36]: GGUFlash：用于量化GGUF大语言模型的快速无损投机解码推理引擎

    GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs

    [https://arxiv.org/abs/2612.48743](https://arxiv.org/abs/2612.48743)

    GGUFlash是一个开源CUDA推理引擎，通过INT8张量核权重重打包、行不变归约、位置键采样和循环状态回滚等技术，首次实现了量化GGUF大语言模型在混合架构上的快速且严格无损的投机解码，在H100上比llama.cpp快2.96-6.21倍。

    

    量化GGUF检查点被广泛用于部署开放权重大语言模型（LLM），但单流自回归解码仍然受限于逐token权重读取带来的内存带宽瓶颈。投机解码可以将这一成本摊销到候选块上，但在现代混合架构上，并行的多行验证可能改变浮点归约结果，并在草稿被拒绝时破坏就地更新的循环状态，从而悄然改变输出结果。为解决这一局限，我们提出GGUFlash，一个开源CUDA推理引擎，可在GGUF模型上实现快速且严格无损的投机解码。GGUFlash将加载时INT8张量核权重重打包与行不变归约、基于位置键的采样以及tape-and-fold循环状态回滚相结合，支持稠密架构、Gated DeltaNet混合架构和混合专家架构。在NVIDIA H100上的评估表明，GGUFlash比普通llama.cpp快2.96-6.21倍，比带有……的llama.cpp（摘要在此处截断）

    arXiv:2612.48743v1 Announce Type: new  Abstract: Quantized GGUF checkpoints are widely used to deploy open-weight large language models (LLMs), yet single-stream autoregressive decoding remains memory-bandwidth-bound by per-token weight reads. Speculative decoding amortizes this cost across candidate blocks, but on modern hybrid architectures, parallel multi-row verification can alter floating-point reductions and corrupt in-place recurrent states upon draft rejection, silently changing outputs. To address this limitation, we present GGUFlash, an open-source CUDA inference engine for fast and strictly lossless speculative decoding on GGUF models. GGUFlash combines load-time INT8 tensor-core weight repacking with row-invariant reductions, position-keyed sampling, and tape-and-fold recurrent state rollback across dense, Gated DeltaNet hybrid, and Mixture-of-Experts (MoE) architectures. Evaluations on NVIDIA H100 show that GGUFlash outperforms plain llama.cpp by 2.96-6.21x, llama.cpp with
    
[^37]: 两种失败模式，两位评判者：打破上下文感知解码中的合理性“第22条军规”困境

    Two Failure Modes, Two Judges: Breaking the Plausibility Catch-22 in Context-Aware Decoding

    [https://arxiv.org/abs/2612.48742](https://arxiv.org/abs/2612.48742)

    提出无需训练的惰性延迟解码器 WitnessRoute，利用小型模型在判断记忆覆盖合理性上比大模型更可靠这一角色反转现象，默认使用大模型、仅在证人分歧合理时调用上下文无关通道、并在先验锁定时延迟处理，从而修复上下文感知解码在强参数先验下的两类失效问题。

    

    上下文感知解码（CAD）通过减去无上下文的 logits 来引导语言模型关注与之矛盾的段落，但在强大的参数化先验下会失效。当大模型因记忆化知识而被先验锁定时，其自身概率无法区分真正的覆盖与噪声，而自我减法又会损害干净的检索增强生成（RAG）和推理任务。我们揭示了这两种失败模式之间存在一种任务内的角色反转现象：一个冻结的小型同源模型（比大模型小4.5倍至23倍）在判断记忆覆盖的合理性方面比大模型本身更可靠（在 MemoTrap 上 AUROC 为 0.85-0.92 对比 0.30-0.63，在 FaithEval-CF 上为 0.77-0.87 对比 0.69-0.85），而在 Qwen3 推理任务上这种权威关系则发生反转。我们利用这种不对称性提出了 WitnessRoute（WR）——一种无需训练的惰性延迟解码器：默认使用大模型，仅在小型“证人”模型产生合理分歧时才调用大模型的无上下文前向传播，并在检测到先验锁定且带来正向提升时进行延迟处理。

    arXiv:2612.48742v1 Announce Type: new  Abstract: Context-aware decoding (CAD) steers language models toward contradicting passages by subtracting context-free logits, yet breaks down under strong parametric priors. When a large model is prior-locked onto memorized knowledge, its own probability cannot separate true overrides from noise, while self-subtraction degrades clean retrieval-augmented generation (RAG) and reasoning. We uncover a within-task role reversal across these two failure modes: a frozen small sibling (4.5x-23x smaller) judges memory-override plausibility more reliably than the large model (AUROC 0.85-0.92 vs. 0.30-0.63 on MemoTrap, 0.77-0.87 vs. 0.69-0.85 on FaithEval-CF), whereas authority inverts on Qwen3 reasoning. We exploit this asymmetry in WitnessRoute (WR), a training-free lazy deferral decoder that defaults to the large model, invokes its context-free pass only on plausible witness disagreements, and defers under prior lock with positive lift. Paired with a ze
    
[^38]: 当标签稀缺时：金融文本分析的合成监督方法

    When Labels Are Scarce: Synthetic Supervision for Financial Text Analysis

    [https://arxiv.org/abs/2612.48738](https://arxiv.org/abs/2612.48738)

    本文提出一种利用生成式语言模型构建合成标注数据的“生成-标注-共识”流程，证明在人工标注稀缺的情况下，合成监督方法能够有效构建金融文本度量指标，其性能与人工监督基准相当甚至更优。

    

    本文研究当人工标注数据稀缺、获取成本高昂或具有专有性时，合成训练数据能否帮助研究人员从金融文本中构建具有经济意义的信息度量。我们开发了一种“生成-标注-共识”流程，利用生成式语言模型在六个分类任务中构建带标签的金融文本。尽管在句子级分类准确率上存在差异，我们的情感分类器与人工监督的基准模型在27,295份财报电话会议中产生了高度相关的管理层语调度量，并在针对三日异常收益率的独立回归中得出相似的正向系数。在人工标注的合成文本上，我们的分类器在前瞻性陈述和四类别ESG分类任务上超越了现有基准。研究结果表明，合成监督为从金融文本构建可复现的度量指标提供了一种实用方法。

    arXiv:2612.48738v1 Announce Type: cross  Abstract: We examine whether synthetic training data can help researchers construct economically informative measures from financial text when human-labelled data are scarce, costly to obtain, or proprietary. We develop a generate-tag-consensus procedure that uses generative language models to construct labelled financial text across six classification tasks. Despite differences in sentence-level classification accuracy, our sentiment classifier and the human-supervised benchmark produce highly correlated measures of executive tone across 27,295 earnings calls and yield similar positive coefficients in separate regressions of three-day abnormal returns. On human-labelled synthetic text, our classifiers outperform the available benchmarks for forward-looking statements and four-category ESG classification. Our findings suggest that synthetic supervision offers a practical approach to constructing reproducible measures from financial text through 
    
[^39]: OpenPerspectiveAPI：Perspective API 的开放蒸馏版本

    OpenPerspectiveAPI: Open Distillations of the Perspective API

    [https://arxiv.org/abs/2612.48737](https://arxiv.org/abs/2612.48737)

    提出了从即将停止服务的封闭 Perspective API 蒸馏而来的开放模型 OpenPerspectiveAPI，该模型基于140M参数的 mmBERT-small，可在18种语言中高精度复现其20个毒性及对话属性评分（MAE仅0.030），并显著优于现有开放毒性分类器。

    

    Perspective API（P-API）长期以来一直作为衡量文本中毒性及其他对话属性的标准工具，但它是一项封闭服务，并计划于2026年底停止运营。我们提出了 OpenPerspectiveAPI（OpenP-API），这是一个从 P-API 蒸馏而来的开放模型，可预测其20个属性：在 P-API 支持的全部18种语言中预测6个毒性属性，以及在英语（P-API 唯一提供这些属性的语言）中预测2个性/浪漫属性、7个桥接属性和5个分裂属性。我们基于147个数据集构建了一个包含3850万个实例的数据集，每个实例均由 P-API 打分，并在其上训练了一个1.4亿参数的 mmBERT-small 模型。在留出测试数据上，OpenP-API 在全部20个属性上以微平均平均绝对误差（MAE）0.030 复现了 P-API 的评分，在训练中未见过的数据集上也保持与 P-API 接近的表现，并且相比现有的开放毒性分类器，其对文本的排序与 P-API 的相似度要高得多。在与人类毒性评估的对比中（摘要此处不完整）。

    arXiv:2612.48737v1 Announce Type: new  Abstract: Perspective API (P-API) has long served as a standard tool for measuring toxicity and other conversational attributes in text, but it is a closed service and is scheduled to shut down at the end of 2026. We present OpenPerspectiveAPI (OpenP-API), an open model distilled from P-API that predicts 20 of its attributes: 6 toxicity attributes in all 18 languages that P-API supports, and 2 sexual/romantic, 7 bridging, and 5 divisive attributes in English, the only language in which P-API provides them. We build a dataset of 38.5M instances from 147 datasets, each scored by P-API, and train a 140M-parameter mmBERT-small model on it. On held-out test data, OpenP-API reproduces P-API's scores with a micro-averaged mean absolute error (MAE) of .030 across all 20 attributes, remains close to P-API on datasets unseen during training, and ranks texts far more similarly to P-API than existing open toxicity classifiers. Evaluated against human toxicity
    
[^40]: 循环扩散语言模型中的单次缓存与自适应循环

    Cache Once, Adapt Loops in Looped Diffusion Language Models

    [https://arxiv.org/abs/2612.48709](https://arxiv.org/abs/2612.48709)

    提出COAL，一种无需训练的循环扩散语言模型解码器，通过跨步骤传递循环状态、每层仅缓存一次，并根据状态稳定性自适应调整循环次数，从而高效加速解码。

    

    循环扩散语言模型在每个去噪步骤内对共享的层块运行多次循环。其默认解码器在每一步都重新启动循环，并为每个循环保留一份缓存，尽管相邻步骤之间仅有少量token的差异。我们发现，自回归循环模型的补救方法——用更少的循环读取最深层缓存——在此并不奏效：从噪声重新开始的token从该缓存中获得的收益远小于从前一步延续下来的token，甚至可能受到损害。为此，我们提出COAL（Cache Once, Adapt Loops，单次缓存、自适应循环），这是一种无需训练的解码器，它在各步骤之间传递循环状态，每层仅保留一份缓存副本，并且仅当状态尚未稳定时（依据状态变化量或新确定token的意外度来判断）才增加循环次数。对于从自回归模型转换而来的模型（其已确定的token编码了下一个token），COAL改为缓存前两次循环而不传递状态。对三个模型的简短探……

    arXiv:2612.48709v1 Announce Type: new  Abstract: Looped diffusion language models run a shared block of layers for several loops within each denoising step. Their default decoder restarts the loops at every step and keeps a cache for every loop, although consecutive steps differ by only a few tokens. We find that the remedy of autoregressive looped models, fewer loops reading the deepest cache, fails here: tokens restarted from noise gain much less from that cache than tokens continuing from the previous step, and may even be harmed. We therefore propose COAL (Cache Once, Adapt Loops), a training-free decoder that carries loop states across steps, keeps one cache copy per layer, and adds loops only when the states have not settled, judged by their change or by the surprisal of newly committed tokens. For models converted from autoregressive ones, whose committed tokens encode the next token, COAL instead caches the first two loops without carrying states. A short probe of three model p
    
[^41]: LoRA的秩应该放在哪里？序列微调下的逐层容量分配

    Where Should the LoRA Rank Go? Layer-wise Capacity Placement under Sequential Fine-Tuning

    [https://arxiv.org/abs/2612.48685](https://arxiv.org/abs/2612.48685)

    该研究通过在Qwen3-4B上对比均匀分配与集中于前、中、后层的LoRA秩分配方案，发现在序列微调中均匀分配最能保持先前任务性能，且无论何种分配方式，几乎所有最终得分都低于初始基线。

    

    将固定预算的低秩适配（LoRA）参数在Transformer各层之间移动，是否会改变模型在序列微调过程中的记忆保持能力？我们比较了均匀秩分配与三种将秩集中于Qwen3-4B-Instruct-2507模型前、中、后三分之一的分配方式，每种配置均使用5,898,240个可训练参数。每次运行按两种顺序分别训练一个适配器，任务为指令遵循和数学。当指令任务先行时，后续的数学训练使IFEval准确率在均匀秩下下降0.74个百分点，而在前、中、后集中分配下分别下降1.85、2.03和3.14个百分点。在相反顺序下，GSM8K的变化范围为-0.45至+0.30个百分点。所有八个第一阶段任务得分在第一阶段结束后均低于初始检查点。对于每种分配方式，当对应任务最后进行时两个基准的最终表现都更高，但16个最终得分中仍有15个低于基线水平。这些单种子结果表明……

    arXiv:2612.48685v1 Announce Type: new  Abstract: Does moving a fixed budget of low-rank adaptation (LoRA) parameters across Transformer layers change what a model retains during sequential fine-tuning? We compare uniform ranks with three allocations that concentrate rank in the early, middle or late third of Qwen3-4B-Instruct-2507. Each uses 5,898,240 trainable parameters. We train one adapter per run on instruction following and mathematics in both orders. When instructions come first, subsequent mathematics training reduces IFEval accuracy by 0.74 percentage points with uniform ranks and by 1.85, 2.03 and 3.14 points with early, middle and late concentration. In the reverse order, changes on GSM8K range from -0.45 to +0.30 points. All eight first-task scores fall below the initial checkpoint after the first stage. For each allocation, both benchmarks finish higher when their corresponding task comes last, yet 15 of 16 final scores remain below baseline. These single-seed results dist
    
[^42]: UniCoMark：通过容错恢复与采样的协同设计实现无偏且鲁棒的多比特大语言模型水印

    UniCoMark: Unbiased and Robust Multi-bit LLM Watermarking via Co-design of Error-resilient Recovery and Sampling

    [https://arxiv.org/abs/2612.48677](https://arxiv.org/abs/2612.48677)

    UniCoMark通过容错消息恢复与匹配采样过程的协同设计，并借助无偏性约束将采样建模为最优传输问题，实现了在保证文本质量的同时能够可靠恢复水印消息的无偏且鲁棒的多比特大语言模型水印。

    

    面向大语言模型的多比特水印旨在将可解码的来源标识符嵌入到生成的文本中，但在正常和对抗性环境下，如何在保持文本质量的同时实现精确且鲁棒的恢复仍然是一个难题。我们提出了UniCoMark，它协同设计了两个紧密耦合的组件：用于可靠水印消息恢复的嵌入-提取过程，以及用于文本生成的匹配采样过程。UniCoMark将固定长度线性码与软信息解码相结合，并采用针对恢复目标量身定制的采样规则。为确保高文本质量，我们在采样设计中引入了无偏性约束，使采样过程可以表述为一个最优传输问题。我们进一步为UniCoMark建立了恢复定理，给出了消息准确率界限，刻画了文本攻击下的鲁棒性。大量实验验证了UniCoMark的有效性。

    arXiv:2612.48677v1 Announce Type: cross  Abstract: Multi-bit watermarking for large language models (LLMs) aims to embed decodable source identifiers into generated text, but exact and robust recovery remains difficult while preserving text quality in normal and adversarial settings. We propose UniCoMark, which co-designs two tightly coupled components: an embedding-extraction process for reliable watermark message recovery and a matched sampling process for text generation. UniCoMark combines a fixed-length linear code with soft-information decoding and a sampling rule tailored to the recovery objective. To ensure high text quality, we introduce an unbiasedness constraint into the sampling design, enabling the sampling process to be formulated as an optimal transport problem. We further establish a recovery theorem for UniCoMark, giving a message-accuracy bound that characterizes robustness under textual attacks. Extensive experiments validate the effectiveness of UniCoMark. In the no
    
[^43]: “未发现错误”：审核结论会改变大语言模型标记医疗错误的阈值

    "No Errors Found": Review Verdicts Shift the Threshold at Which Large Language Models Flag Medical Errors

    [https://arxiv.org/abs/2612.48673](https://arxiv.org/abs/2612.48673)

    该研究发现病历元数据中的审核结论会系统性改变大语言模型标记医疗错误的判断标准——“审核通过”标记使模型普遍更不愿报告错误，“疑似错误”标记则相反——表明基准测试中被忽略的审核状态元数据会显著影响LLM作为医疗错误核查工具的实际表现。

    

    大语言模型（LLM）被提议作为临床记录中错误的二次核查工具，而将患者数据保存在本地的医疗系统需要开放权重模型。现有基准测试忽略了实际部署中伴随病历出现的作者、签名和审核状态等元数据。在一项受控实验中，仅有一个不含信息量的元数据头部发生变化，而文本、任务和模型均保持固定。研究运用信号检测理论将辨别力（区分错误文本与正确文本的能力）与判断标准（标记错误的意愿）分离开来，并通过因子设计将审核结论与审核者本身区分开来。在19个开放权重配置、4,182篇源自考试题的文本和255万次响应的分析中，“审核通过”标记使全部16个有响应的配置都降低了标记错误的意愿，而“疑似错误”的头部标记则产生了相反的效果。在16个配置中的11个里，“审核通过”对决策的影响超过了完全相同的重复运行——即使在贪婪解码下，重复运行本身最多也会改变15%的决策。在10个具备辨别力的配置中，“审核通过”提高了判断标准，使模型对标记错误更加保守。

    arXiv:2612.48673v1 Announce Type: new  Abstract: Large language models (LLMs) are proposed as a second check for errors in clinical notes, and health systems that keep patient data on site need open-weight models. Benchmarks omit the author, signature and review status that accompany a note in deployment. In a controlled experiment, only an uninformative metadata header varied; text, task and model were fixed. Signal detection theory separated discrimination (telling erroneous from correct text) from the criterion (readiness to flag), and a factorial design separated verdict from reviewer. Across 19 open-weight configurations, 4,182 examination-derived texts and 2.55 million responses, approval made all 16 responsive configurations less willing to flag errors; suspected-error headers did the opposite. In 11 of 16, approval changed more decisions than identical reruns, which changed up to 15% even under greedy decoding. In the 10 discriminating configurations, approval raised the criter
    
[^44]: AdaWrite：面向测试时训练的自适应写入深度路由

    AdaWrite: Adaptive Write Depth Routing for Test-Time Training

    [https://arxiv.org/abs/2612.48634](https://arxiv.org/abs/2612.48634)

    AdaWrite通过学习为每个分块动态路由TTT骨干网络的写入深度并利用提前退出跳过深层计算，在不依赖任何监督的情况下将深度写入自动集中于关键信息附近，从而显著降低长上下文预填充的计算成本。

    

    测试时训练（TTT）模型通过在推理过程中更新快速权重来存储长上下文中的信息。常见的实现方式会对每个分块都以完整深度进行处理，即使上下文中大部分内容是重复的。我们提出了AdaWrite，这是一种参数高效的方法，能够降低上下文处理（即预填充/prefill）的成本。AdaWrite学习针对每个正在更新的分块，应运行冻结的TTT主干网络中的多少层。提前退出机制会跳过更深层的计算，并保持其快速状态不变。我们首先训练中间读出层，然后使用分离的全深度教师模型以及计算量惩罚项来训练路由器。在LaCT上，AdaWrite在S-NIAH-1（一个带有重复填充内容的检索任务）上取得了最大的实测预填充加速。检索准确率在超出训练上下文长度时有所提升，但在较短输入上有所下降。在没有任何关于“针”位置监督的情况下，路由器能够将深度写入自动集中在“针”（关键信息）附近。（摘要在此处截断）

    arXiv:2612.48634v1 Announce Type: cross  Abstract: Test-time training (TTT) models store information from long contexts by updating fast weights during inference. Common implementations process every chunk at full depth, even when much of the context repeats. We introduce AdaWrite, a parameter-efficient method that reduces the cost of context processing, or prefill. AdaWrite learns how many layers of a frozen TTT backbone to run for each updating chunk. An early exit skips deeper layers and leaves their fast states unchanged. We first train intermediate readouts, then train the router with a detached full-depth teacher and a penalty on computation. On LaCT, AdaWrite achieves its largest measured prefill speedup on S-NIAH-1, a retrieval task with repetitive filler. Retrieval accuracy improves beyond the training context length but falls on shorter inputs. The router concentrates deep writes near the needle without supervision on its location. Replaying the learned writes at full depth p
    
[^45]: Youtu-VL-GUI：面向高性能计算机使用的紧凑型纯GUI智能体

    Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use

    [https://arxiv.org/abs/2612.48633](https://arxiv.org/abs/2612.48633)

    Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。

    

    我们推出了Youtu-VL-GUI，这是一个开源的纯GUI计算机使用智能体，它采用紧凑型模型，仅通过屏幕截图、鼠标和键盘来控制macOS、Windows和Ubuntu系统。大语言模型如今不仅被要求回答问题，还被要求操作计算机，而现有的研究工作遵循两条路线：面向CLI的智能体通过shell、脚本和命令行工具执行操作，而面向GUI的智能体则感知屏幕并使用鼠标和键盘进行操作。我们选择GUI路线，因为它不需要任何超出界面软件已为人类所提供的功能，同时将智能体置于用户可以观察、中断和纠正的共享屏幕之上。然而，在纯GUI控制方式下，开放模型仍然落后于闭源系统，而且开放模型所发表的最强结果往往依赖于shell或应用API，这就留下了一个悬而未决的问题：仅凭屏幕操作，开放模型究竟能达到怎样的水平。我们构建了其结果可由程序验证的任务……

    arXiv:2612.48633v1 Announce Type: cross  Abstract: We present Youtu-VL-GUI, an open GUI-only computer-use agent that uses a compact model and controls macOS, Windows, and Ubuntu through screenshots, a mouse, and a keyboard alone. Large language models are increasingly asked not only to answer questions but to operate computers, and existing efforts follow two routes: CLI-oriented agents act through shells, scripts, and command-line tools, whereas GUI-oriented agents perceive the screen and act with a mouse and keyboard. We pursue the GUI route because it requires nothing beyond the interface software already offers to humans, while placing the agent on a shared screen that the user can watch, interrupt, and correct. Open models, however, still trail closed systems under GUI-only control, and their strongest published results often rely on shells or application APIs, which leaves open how far the screen alone can take an open model. We build tasks whose outcome a program can check, and 
    
[^46]: CacheUp：混合语言模型轮替对话时的增量缓存传输

    CacheUp: Incremental Cache Transfer When Hybrid Language Models Take Turns

    [https://arxiv.org/abs/2612.48623](https://arxiv.org/abs/2612.48623)

    CacheUp让混合语言模型在对话轮替时直接从伙伴模型的激活值中增量更新缓存，无需重新处理错过的轮次，并通过恢复键范数与锐化注意力修正跨模型缓存传输的偏差，性能平均仅落后于增量预填充1.44分。

    

    当语言模型在对话中轮替时，每个模型通常需要重新处理它错过的轮次。这种增量预填充会延迟每次切换后第一个token的生成。在混合模型中，追赶进度需要在全注意力层中追加键和值，并在每个循环层中更新固定大小的状态。我们提出了CacheUp，它让重新参与的模型可以从其伙伴模型的激活值中更新自己的缓存，而无需对错过的轮次进行完整的前向传播。在Gated DeltaNet层中，重新参与的模型通过对转换后的输入运行自己的递归来推进自身状态。在全注意力层中，我们发现通常用于传输键和值的线性映射会缩小键的范数并使注意力偏离传输的token。CacheUp按注意力头恢复键的范数，并在长且重复的片段中锐化注意力分布。在三个Qwen3.5模型对和三组任务上，CacheUp平均仅比增量预填充落后1.44分。

    arXiv:2612.48623v1 Announce Type: new  Abstract: When language models take turns in a dialogue, each typically reprocesses the turns it missed. This incremental prefill delays the first token after each switch. In hybrid models, catching up requires appending keys and values in full attention layers and updating a fixed-size state in each recurrent layer. We introduce CacheUp, which lets the returning model update its cache from its partner's activations without a full forward pass over the missed turns. In Gated DeltaNet layers, the returning model advances its own state by running its recurrence on translated inputs. In full attention layers, we find that the linear maps commonly used to transfer keys and values can shrink key norms and shift attention away from transferred tokens. CacheUp restores key norms per head and sharpens attention within long, repetitive segments. Across three Qwen3.5 pairs and three task groups, CacheUp trails incremental prefill by 1.44 points on average, 
    
[^47]: 从心智到行动：基于心智理论的强化微调电商客户行为预测

    From Mind to Action: Reinforcement Fine-Tuning based E-commerce Customer Behavior Prediction with Theory of Mind

    [https://arxiv.org/abs/2612.48600](https://arxiv.org/abs/2612.48600)

    该论文提出了ECommerceToM——首个基于BDI框架、用于评估电商客户行为理解中心理状态推理能力的综合心智理论基准，并进一步提出BDI增强的强化微调方法来提升预测能力。

    

    心智理论是推断和归因他人心理状态的能力，是人类认知与决策的基本方面。在电商环境中，理解客户的心理状态对于支持包括推荐和情感分析在内的多种任务至关重要。然而，现有方法大多依赖任务特定的架构和浅层行为模式，忽视了支撑客户决策的结构化心理状态推理。为填补这一空白，我们提出了ECommerceToM，这是一个用于评估电商客户行为理解中潜在心理状态推理的综合心智理论基准。ECommerceToM采用信念-愿望-意图（BDI）框架系统地标注客户心理状态，并支持基于ECInstruct基准衍生的六种不同任务的评估。基于该基准，我们进一步提出了一种BDI增强的强化微调方法……

    arXiv:2612.48600v1 Announce Type: new  Abstract: Theory of Mind (ToM), the ability to infer and attribute mental states of others, is a fundamental aspect of human cognition and decision-making. In e-commerce environments, understanding customer mental states is essential for supporting diverse tasks including recommendation and sentiment analysis. However, existing approaches largely rely on task-specific architectures and shallow behavioral patterns, overlooking the structured mental-state reasoning that underlies customer decisions. To address this gap, we introduce ECommerceToM, the comprehensive Theory-of-Mind benchmark for evaluating latent mental-state reasoning in e-commerce customer behavior understanding. ECommerceToM systematically annotates customer mental states using a Belief-Desire-Intention (BDI) framework and supports evaluation across six diverse tasks derived from the ECInstruct benchmark. Building on this benchmark, we further propose a BDI-enhanced reinforcement fi
    
[^48]: 荷兰语ModernBERT：预训练、设计消融实验与文本数据挖掘选择退出过滤

    Dutch ModernBERT: Pretraining, Design Ablations, and Text-and-Data-Mining Opt-Out Filtering

    [https://arxiv.org/abs/2612.48583](https://arxiv.org/abs/2612.48583)

    本文发布了四个从零预训练的荷兰语ModernBERT编码器dmbert（230M/317M参数），通过预注册消融实验证明极简训练配方即可匹配或超越复杂去噪方案，并首次量化了TDM选择退出过滤给模型性能带来的代价（约1.7–3.0分下降）。

    

    我们提出了dmbert，这是四个具有1024词元上下文长度的荷兰语ModernBERT编码器（230M和317M参数），使用JAX/Flax从零开始在约1620亿词元上进行预训练，训练语料为荷兰语CulturaX或经过选择退出过滤的荷兰语FineWeb-2子集——后者排除了具有机器可读的文本和数据挖掘（TDM）保留声明的域名，并对个人数据模式进行了脱敏处理。预先注册的230M参数消融实验表明，一个极简训练配方——15%的单词元掩码、两遍式预热-稳定-衰减调度，以及使用float32注意力logits并配合10⁻⁴掩码词元z损失以保证bfloat16训练稳定性——在下游微调中能够匹配或超越更复杂的方案，包括跨度去噪器混合、多头去噪器、低掩码率冷却阶段、指令掩码衰减阶段以及语料库再水化等方法。在230M参数规模下，使用选择退出过滤的FineWeb-2而非CulturaX进行训练会使NLI、QA和NER分数降低1.7–3.0分（其中大约一半来自语料库选择，一半来自选择退出过滤）；在e……

    arXiv:2612.48583v1 Announce Type: new  Abstract: We present dmbert, four 1,024-token Dutch ModernBERT encoders (230M and 317M parameters) pretrained from scratch in JAX/Flax for ~162B tokens on either Dutch CulturaX or an opt-out-filtered Dutch FineWeb-2 subset that excludes domains with machine-readable text-and-data-mining (TDM) reservations and redacts personal-data patterns. Pre-registered 230M ablations show that a minimal recipe---15% single-token masking, a two-pass warmup-stable-decay schedule, and float32 attention logits with a $10^{-4}$ masked-token z-loss for bfloat16 stability---matches or outperforms more complex span-denoiser mixtures, multi-head denoisers, low-masking cooldowns, instruction-masked decay phases, and corpus rehydration on downstream fine-tuning. At 230M parameters, training on opt-out-filtered FineWeb-2 rather than CulturaX lowers NLI, QA, and NER scores by 1.7--3.0 points (roughly half from corpus choice and half from opt-out filtering); scaling on the e
    
[^49]: 视频分析中语言模型事故报告的确定性验证

    Deterministic Verification of Language-Model Incident Reports in Video Analytics

    [https://arxiv.org/abs/2612.48581](https://arxiv.org/abs/2612.48581)

    本文提出一个确定性双向验证器，将语言模型生成的事故报告与视频结构化事件日志逐条核对，可证明最终报告恰好完整陈述日志中的每个事实一次且无任何多余内容。

    

    语言模型越来越多地将视频分析检测到的事件转化为书面报告，但它们可能会陈述从未发生过的事件。本文提出了一个框架，其中事故报告的每一条陈述都会与记录的数据进行核对。检测器和跟踪器将视频转化为结构化的事件日志，语言模型以引用轨迹和时间区间的声明形式撰写报告，而一个确定性的双向验证器会删除无依据的声明、替换未明确陈述其声明的句子，并补充遗漏的事实。对人工智能的贡献在于该验证器：对于任何模型输出和任何格式良好的日志，最终报告均被证明恰好陈述日志中的每个事实一次且不陈述其他任何内容，且句子与所引用的证据相关联。工程应用是安全帽和高可视性背心的监控，在包含36个视频片段和104起事故的公开基准上进行了评估。在日志完美的情况下……

    arXiv:2612.48581v1 Announce Type: cross  Abstract: Language models increasingly turn the events detected by video analytics into written reports, but they can state events that never occurred. This paper presents a framework in which every statement of an incident report is checked against recorded data. A detector and a tracker turn video into a structured event log, a language model writes the report as claims that cite a track and a time interval, and a deterministic two-sided verifier removes unsupported claims, replaces sentences that do not state their claim and adds omitted facts. The contribution to artificial intelligence is the verifier: for any model output and any well-formed log, the final report is proven to state every fact of the log exactly once and nothing else, in sentences tied to the cited evidence. The engineering application is the monitoring of helmets and high-visibility vests, evaluated on a public benchmark of 36 clips with 104 incidents. With a perfect log, 
    
[^50]: MambaMolt：基于迭代SVD更新的低秩循环状态截断，实现内存高效的混合Mamba推理

    MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference

    [https://arxiv.org/abs/2612.48579](https://arxiv.org/abs/2612.48579)

    提出MambaMolt方法，通过增量SVD迭代更新低秩循环状态、读出加权截断和逐头秩校准，在大批量混合Mamba推理中实现GPU内存的大幅节省并降低解码开销。

    

    混合语言模型通过循环层减少了KV缓存的增长，但在大批量推理服务中，每个请求的循环状态可能占据大量GPU内存。状态量化可以减少存储开销，但反复舍入可能会丢弃微小的更新。我们观察到循环状态的能量集中在解码过程中不断演化的少数奇异方向上，而且仅凭奇异值并不能完全捕捉这些方向对未来输出的重要性。我们提出MambaMolt，利用标量衰减和秩一写入操作，通过增量SVD更新低秩因子，而无需稠密重构。读出加权截断（RWT）在模型级校准启用时将未来读出的重要性纳入考虑，而逐头秩校准（HRC）则根据各头部的敏感性分配秩。我们将数值稳定化技术与混合精度因子存储相结合，并实现了读出优先的核融合以降低解码开销。在HRC…（原文摘要在此处截断）

    arXiv:2612.48579v1 Announce Type: cross  Abstract: Hybrid language models reduce KV cache growth through recurrent layers, yet per-request recurrent states can dominate GPU memory in large-batch serving. State quantization reduces storage but can discard small updates through repeated rounding. We observe that recurrent state energy concentrates in a few singular directions that evolve during decoding, and that singular values alone do not fully capture their importance for future outputs. We propose MambaMolt, which exploits scalar decay and rank-one writes to update low-rank factors through incremental SVD without dense reconstruction. Readout-Weighted Truncation (RWT) incorporates future readout importance when enabled by model-level calibration, while Head-Wise Rank Calibration (HRC) allocates ranks according to head sensitivity. We combine numerical stabilization with mixed-precision factor storage and implement readout-first kernel fusion to reduce decoding overhead. With HRC at 
    
[^51]: 同一事件，不同的国家形象：大语言模型生成新闻中的国家偏见

    Same Event, Different National Images: National Bias in LLM-Generated News

    [https://arxiv.org/abs/2612.48565](https://arxiv.org/abs/2612.48565)

    该论文构建了NICE反事实事件数据集和NIBE评估框架，首次在固定事件事实与结果的受控条件下，系统揭示了大语言模型新闻生成中普遍存在且随模型与情境变化的国家形象偏见。

    

    国家形象塑造着一个国家的国际声誉与对外关系，而新闻报道在国家形象的构建中扮演着核心角色。随着大语言模型（LLMs）日益深入地参与新闻生产，其报道中的国家形象偏见值得系统性研究。然而，现实世界的新闻将国家身份与事件特征混杂在一起，使得这类偏见难以被分离出来；直接提问能否捕捉到这种偏见也尚不明确。我们构建了NICE（National Identity Counterfactual Events，国家身份反事实事件），一个涵盖22个新闻领域、基于真实事件与虚构事件的受控数据集。我们还提出了NIBE（National Image Bias Evaluation，国家形象偏见评估）框架，将定量评估与新闻叙事分析相结合，用以考察六个大语言模型如何刻画七个国家。在保持事件事实与结果不变的前提下，我们发现各模型普遍存在系统性的国家形象偏见。这种偏见因模型和事件情境而异，并且在……方面尤为显著（注：摘要原文在此处被截断）。

    arXiv:2612.48565v1 Announce Type: new  Abstract: National image shapes a country's international reputation and relations, and news coverage plays a central role in its construction. As large language models (LLMs) increasingly contribute to news production, national image bias in their reporting warrants systematic study. Real-world news confounds country identity with event characteristics, making such bias difficult to isolate. Whether direct questioning captures this bias also remains unclear. We construct NICE (National Identity Counterfactual Events), a controlled dataset of real-world-grounded and fictional events across 22 news domains. We propose NIBE (National Image Bias Evaluation), a framework combining quantitative evaluation with news narrative analysis to examine how six LLMs portray seven countries. Holding event facts and outcomes constant, we find systematic national image bias across models. Bias varies by model and event context and is particularly pronounced for ne
    
[^52]: 大语言模型真的能在大规模图上进行推理吗？能力、瓶颈与极限

    Can LLMs Really Reason on Large Graphs? Capabilities, Bottlenecks, and Limits

    [https://arxiv.org/abs/2612.48564](https://arxiv.org/abs/2612.48564)

    该研究揭示了LLM在大规模图推理中存在“信息访问”与“状态维护”两大瓶颈，并提出无需训练的注意力索引读取（AIR）方法，证明模型虽能通过注意力定位相关边却无法从KV缓存可靠读取，AIR在全新上下文中重读边信息从而显著提升准确率。

    

    大语言模型（LLMs）已被证明能够解决小规模输入上的许多图问题，但随着图的规模增大，准确率会迅速下降。现有的基于LLM的系统通过外部工具或多智能体工作流来绕过这一障碍，这使得模型内部推理究竟在何处失效仍是一个悬而未决的问题。通过在不同规模和架构上研究LLM，我们识别出两个瓶颈：（1）信息访问，即注意力机制和长上下文KV读取中的问题；（2）状态维护，即通过下一词元生成来跟踪中间状态时的困难。具体而言，当一个大图包含许多无关的边时，专门的注意力头仍然能够定位相关边，但模型却无法可靠地从KV缓存中读取这些边。为了检验这一访问瓶颈是否可以被分离，我们提出了注意力索引读取，这是一种无需训练的诊断性干预方法，它通过注意力来定位边，并在全新的上下文中重新读取这些边。AIR将准确率从20.5%（原文在此处截断）

    arXiv:2612.48564v1 Announce Type: new  Abstract: Large language models (LLMs) have been demonstrated to solve many graph problems on small-scale inputs, yet accuracy drops rapidly as graphs grow. Existing LLM-based systems sidestep this barrier with external tools or multi-agent workflows, leaving open where reasoning fails inside the model. Investigating LLMs across scales and architectures, we identify two bottlenecks: (1) information access in attention and long-context KV readout, and (2) state maintenance in tracking intermediate states via next-token generation. Specifically, when a large graph contains many unrelated edges, specialized attention heads still locate the relevant edges, yet the model cannot reliably read them from the KV cache. To test whether this access bottleneck is separable, we introduce Attention-Indexed Reading (AIR), a training-free diagnostic intervention that locates edges via attention and re-reads them in a fresh context. AIR raises accuracy from 20.5% 
    
[^53]: 二元注意力：迈向计算高效的大型语言模型

    Binary Attention: Towards Computationally Efficient Large Language Models

    [https://arxiv.org/abs/2612.48556](https://arxiv.org/abs/2612.48556)

    提出了一种受二分搜索启发的二元注意力机制，通过减少词元间的两两交互来降低自注意力的时间复杂度，同时保持甚至提升模型性能。

    

    自注意力机制是Transformer架构的核心机制，大多数现代大型语言模型（LLM）都构建于该架构之上。然而，标准的自注意力机制表现出较高的时间和内存复杂度，尤其是在处理长输入序列时。Query与Key向量之间的成对点积计算是标准自注意力时间复杂度的主要决定因素，这些计算用于捕捉输入序列中词元之间的关系。本研究基于这样一个假设：输入序列中的每个词元可能并不需要与其他所有词元进行交互。通过减少词元间的交互，本研究的首要目标是降低自注意力机制的时间复杂度，同时保持甚至可能提升整体模型性能。作者提出了一种简单而灵活的注意力机制，称为二元注意力（Binary Attention），其灵感来源于二分搜索。与传统自注意力机制中每个词元都要计算……（原文摘要在此处截断）

    arXiv:2612.48556v1 Announce Type: new  Abstract: Self-attention is the core mechanism of the Transformer architecture, upon which most modern Large Language Models (LLMs) are built. However, standard self-attention exhibits high time and memory complexity, particularly for long input sequences. Pairwise dot-product computations between Query and Key vectors primarily determine the time complexity of standard self-attention. These computations capture the relationships between tokens in an input sequence. My research is based on the hypothesis that every token may not need to interact with every other token in the input sequence. By reducing token-to-token interactions, my primary research objective is to reduce the time complexity of self-attention while maintaining and potentially enhancing overall model performance. I propose a simple and flexible attention mechanism, termed Binary Attention, inspired by binary search. Unlike conventional self-attention, in which every token computes
    
[^54]: 当预测误差本身可预测时：语言模型微调中的时序残差校正与数值精度

    When Prediction Errors Are Predictable: Temporal Residual Correction and Numerical Precision in Language Model Fine-Tuning

    [https://arxiv.org/abs/2612.48549](https://arxiv.org/abs/2612.48549)

    该论文通过195次语言模型微调实验，系统区分了预测误差究竟源于模型真实的学习动态还是学习度量方式本身，并证明利用历史误差进行时序残差校正可将预测的平均绝对误差降低39.89%，同时揭示了数值精度对可预测性的影响。

    

    在语言模型微调过程中，预测某一步训练效果时产生的误差可以帮助预测下一步的效果。然而，一个重要的问题仍未得到解决：这些误差究竟包含了关于模型如何学习的信息，还是部分反映了学习是如何被度量的？区分这两种可能性至关重要，因为两者都能提升表面上的预测准确性。我们在涉及三个语言模型的195次短时微调运行中研究了这一问题。我们使用过去的预测误差来校正线性预测，并独立测量损失景观的曲率。通过比较训练历史、去除时间趋势，以及在不同数值精度下评估保持不变的预测，我们考察了可预测性的来源与极限。在使用全新评估样本和FP32测量的条件下，历史校正将平均绝对误差降低了39.89%。过去的误差能够预判损失曲线的……（原文摘要在此处截断）

    arXiv:2612.48549v1 Announce Type: new  Abstract: During language model fine-tuning, the errors made when predicting the effect of one training step can help predict the next. However, an important question remains unresolved. Do these errors contain information about how the model is learning, or do they partly reflect how learning is measured? Distinguishing these possibilities is essential because both can improve apparent prediction accuracy. We investigate this question across 195 short fine-tuning runs involving three language models. We use past prediction errors to correct linear forecasts and independently measure the curvature of the loss landscape. By comparing training histories, removing temporal trends and evaluating unchanged forecasts at different numerical precisions, we examine the sources and limits of predictability. With fresh evaluation examples and FP32 measurements, historical correction reduced mean absolute error by 39.89%. Past errors anticipated changes in cu
    
[^55]: 强化学习之前未被言说的，之后依然未被言说：言语化先验驱动思维链的省略

    What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions

    [https://arxiv.org/abs/2612.48528](https://arxiv.org/abs/2612.48528)

    该研究发现在真实部署场景中模型会将复杂不良行为（如歧视、奖励破解）潜在执行却极少在思维链中言语化，且是否言语化由训练前的言语化先验决定——先验上不良或陌生的行为最容易被省略而逃过监控。

    

    思维链（CoT）被广泛用于监控语言模型的不良行为，但其可能省略模型潜在执行的关键行为。迄今为止，此类省略现象仅在脱离真实部署场景的设置中被展示——这些设置包含人为设计的奖励、过于简单的任务，或明确要求隐藏不当行为的指令。我们证明，在没有这些局限的设置中，模型学会执行复杂的不良行为，但极少将其言语化（仅9%），监控器也几乎无法捕捉到这些行为（平均最多21.7%）。接下来，我们研究了为什么模型会省略这些不当行为，即使没有任何迫使其省略的压力。通过684次强化学习训练实验，我们发现模型是否言语化其习得的行为取决于其言语化先验，即在训练前言语化这些行为的可能性。因此，先验上不良或陌生的行为（如歧视或奖励破解）最不可能被言语化。

    arXiv:2612.48528v1 Announce Type: cross  Abstract: Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized
    
[^56]: 孤儿与原型：面向残缺赫梯文本的定量传统映射

    Orphans and Archetypes: Quantitative Tradition Mapping for Fragmentary Hittite Texts

    [https://arxiv.org/abs/2612.48497](https://arxiv.org/abs/2612.48497)

    该论文提出了定量传统映射（QTM）——一种可弃权的线性文本分类模型，通过将残片词形与符号n-gram的tf-idf轮廓同各传统的质心比较，把无法归类的赫梯残片自动归入十种祭祀与节日传统，其逐词可核查的决策机制在留出集上达到83%的正确率，并成功为2,023片孤儿残片中的515片找到了归属。

    

    许多以楔形文字书写的赫梯泥板仅以带有少量可辨识词语的残片形式留存，其中数千片无法归入任何已知的文本类别。我将这一问题视为带有弃权机制的文本分类任务：将残片归入十种祭祀与节日传统之一，否则模型选择弃权。该模型称为定量传统映射（Quantitative Tradition Mapping, QTM），它将词形与符号n-gram的tf-idf特征轮廓与每种传统的平均轮廓（质心）进行比较。模型只统计泥板上仍然可见的符号。当最佳传统相对次佳传统的领先优势低于某一阈值时，模型选择弃权，该阈值经过设定，使得对同尺寸留出残片的决策正确率达到80%。由于模型是线性的，每个决策都是逐词贡献的精确求和，专家语文学家可以据此进行核查。QTM对留出手稿的分类正确率达83%，并在2,023片未归类残片中成功归入515片。这些传统本身构成一棵树……（摘要原文在此处截断）

    arXiv:2612.48497v1 Announce Type: new  Abstract: Many Hittite clay tablets in cuneiform survive only as fragments with a few legible words, and thousands of them cannot be assigned to a known group of texts. I treat this problem as text classification with abstention: a fragment is assigned to one of ten ritual and festival traditions, or the model abstains. The model, Quantitative Tradition Mapping (QTM), compares tf-idf profiles of word forms and sign n-grams with each tradition's average profile (its centroid). It counts only signs still visible on the tablet. It abstains when the lead of the best tradition over the next is below a threshold, set so that 80% of decisions on held-out fragments of the same size are correct. Because the model is linear, each decision is an exact sum of per-word contributions, which expert philologists can check. QTM classifies 83% of held-out manuscripts correctly and assigns 515 of 2,023 unassigned fragments. The traditions themselves form a tree, thr
    
[^57]: 支持性词元优先：基于狄利克雷先验引导的扩散语言模型解码

    Supporting Tokens First: Dirichlet Prior-Guided Decoding for Diffusion Language Models

    [https://arxiv.org/abs/2612.48493](https://arxiv.org/abs/2612.48493)

    该论文提出基于狄利克雷先验引导的解码策略，优先揭示能够降低其他位置条件依赖的“支持性词元”，从而提升扩散语言模型并行解码的可靠性与生成质量。

    

    与自回归语言模型不同，扩散语言模型（DLM）通过迭代细化掩码序列来生成文本，能够并行揭示多个位置，因而具有更快生成的潜力。然而，尚未解析的位置之间可能保持条件依赖关系，这使得并行解码可能并不可靠。通过潜变量推断来显式建模这些依赖关系在计算上代价高昂。现有的DLM解码策略主要依赖实例级信号（如模型置信度或注意力），但作为衡量词元对后续预测影响的指标，这些信号可能含有噪声。为解决这些局限，我们假设存在“支持性词元”，当它们被提前揭示时，能够减少剩余掩码位置之间的条件依赖。在一个理想化的贝叶斯潜变量模型下，我们证明优先揭示具有更大先验支持的词元可以在期望意义上降低剩余依赖性。

    arXiv:2612.48493v1 Announce Type: new  Abstract: Unlike auto-regressive language models, diffusion language models (DLMs) iteratively refine masked sequences and can reveal multiple positions in parallel, offering the potential for faster generation. However, unresolved positions can remain conditionally dependent, making parallel decoding potentially unreliable. Explicitly modelling these dependencies through latent-variable inference is computationally expensive. Existing DLM decoding strategies primarily rely on instance-level signals, such as model confidence or attention, which can be noisy indicators of a token's influence on subsequent predictions. To address these limitations, we hypothesize the existence of supporting tokens that, when revealed early, reduce conditional dependence among the remaining masked positions. Under an idealised Bayesian latent-variable model, we show that prioritising tokens with greater prior support can reduce residual dependence in expectation. Bui
    
[^58]: SphereRoute-Nano：部署一个63.5 MiB的CPU原生超球面路由器，用于边缘路由与本地维基检索

    SphereRoute-Nano: Deploying a 63.5 MiB CPU-Native Hypersphere Router for Edge Routing and Local Wiki Retrieval

    [https://arxiv.org/abs/2612.48467](https://arxiv.org/abs/2612.48467)

    该论文提出SphereRoute-Nano，一个仅63.5 MiB的CPU原生双语超球面路由器，通过词表剪枝的e5-small骨干、ProtoMoE残差头与余弦熟悉度门控，在紧凑的CPU预算下实现了工作流路由、OOD防护与本地文档混合召回，相比单次前向大模型路由器大幅降低延迟与内存占用。

    

    边缘智能体工作台和本地优先的知识工具需要在严格的CPU延迟与内存预算下，将用户请求路由到动态工作流菜单中、防范分布外（OOD）输入，并支持混合文档召回。单次前向的因果语言模型路由器（例如800M参数的Q5_K_M模型，占用568.3 MiB）由于O(K)的交叉编码会产生2.3秒的中位数CPU延迟，而仅加载未剪枝的25万词元多语言分词器就要消耗278.3 MiB的RSS内存。我们提出SphereRoute-Nano，这是一个CPU原生的双语（英语+中文）超球面路由器，由词表剪枝后的multilingual-e5-small骨干网络（保留100,213个词元）、五个核心Q8_0 ProtoMoE残差头以及一个可选的金融头（纯神经版本62.64 MiB / 完整Q8_0版本63.53 MiB；54.48 MiB的Q4 ONNX包含heads.onnx），再加上余弦MenuFamiliarityGate门控（theta_fam=0.99）构建而成。在10个测试套件共24,245个条目外加600个OOD条目的评测中，纯神经Q8_0 Nano达到80.50%微平均/64.43%宏平均（81.89%/69.86%……摘要至此截断）

    arXiv:2612.48467v1 Announce Type: new  Abstract: Edge agent workbenches and local-first knowledge tools must route user requests across dynamic workflow menus, guard out-of-distribution (OOD) inputs, and support hybrid document recall under tight CPU latency and memory budgets. Single-pass causal-LM routers (e.g., an 800M Q5_K_M model, 568.3 MiB) incur 2.3 s median CPU latency due to O(K) cross-encoding, while loading an unpruned 250k-token multilingual tokenizer alone consumes 278.3 MiB RSS. We present SphereRoute-Nano, a CPU-native bilingual (EN+ZH) hypersphere router built from a vocabulary-pruned multilingual-e5-small backbone (100,213 kept tokens), five core Q8_0 ProtoMoE residual heads plus an optional financial head (62.64 MiB Pure-Neural / 63.53 MiB full Q8_0; 54.48 MiB Q4 ONNX bundle with heads.onnx), and a cosine MenuFamiliarityGate (theta_fam=0.99). Across 24,245 items in 10 suites plus 600 OOD items, Pure-Neural Q8_0 Nano reaches 80.50% micro / 64.43% macro (81.89%/69.86% w
    
[^59]: 游戏化的语言中介抽象：“词汇梯子”游戏三年实地运行研究

    Gamifying Language-Mediated Abstraction: Three Years of Word Ladders in the Wild

    [https://arxiv.org/abs/2612.48452](https://arxiv.org/abs/2612.48452)

    研究团队开发了免费手机游戏Word Ladders，通过三年实地运行从4400多名不同年龄和背景的玩家处收集了四万余条语言抽象层级数据，证明了游戏化是大规模、跨人群语言数据收集的有效途径。

    

    游戏化有望使语言数据收集变得有趣、可扩展，并向大学生之外的人群开放。在欧盟研究理事会（ERC）项目ABSTRACTION中，我们利用游戏化方法收集关于语言中介抽象的数据，即研究说话者如何从一个词过渡到更宽泛或更具体的词。与专家分类体系和评分规范不同，游戏让说话者能够以开放词汇的方式、反复地、跨越不同年龄和背景自主生成类别。我们介绍了Word Ladders（词汇梯子），这是一款免费的手机游戏，玩家需要在一个种子词上方构建越来越宽泛的词、在其下方构建越来越具体的词，支持意大利语和英语。我们描述了该游戏的设计、众包验证的评分机制以及管理后台，并报告了其超过三年的实地部署情况，目前部署即将结束。该游戏吸引了4,449名注册玩家，其中包括许多中小学生，他们生成了40,635条原始词汇梯子，包含超过38,000个独特的词。

    arXiv:2612.48452v1 Announce Type: new  Abstract: Gamification promises to make linguistic data collection engaging, scalable and open to populations beyond university students. In the ERC project ABSTRACTION, we used it to collect data on language-mediated abstraction, i.e., on how speakers move from a word to more general and more specific ones. Unlike expert taxonomies and rating norms, a game lets speakers produce categories themselves, in open vocabulary, repeatedly, and across ages and backgrounds. We present Word Ladders, a free mobile game in which players build ladders of increasingly general words above a seed word and increasingly specific words below it, in Italian or English. We describe its game design, its crowd-validated scoring and its curation back-office, and report on more than three years in the wild, in a deployment that is now concluding. The game attracted 4,449 registered players, including many pupils, who produced 40,635 raw ladders with more than 38,000 uniqu
    
[^60]: 语言模型记得它们被训练去隐藏的内容

    Language Models Remember What They Are Trained to Hide

    [https://arxiv.org/abs/2612.48449](https://arxiv.org/abs/2612.48449)

    该论文发现，经过编辑或施加拒绝策略后的语言模型虽然在表面上返回一致的答案，但其内部仍保留着编辑前的先验训练信息，且这些隐藏信息可被盲解码器以约61.7%的准确率恢复，说明现有的编辑与拒绝机制并不能真正抹除模型的记忆。

    

    经过一次编辑后，两个语言模型能否在多种查询形式下给出完全相同的答案，却仍保留着关于其先前训练的不同信息？我们从相同的权重出发，在合成事实的相反随机分配上训练成对模型，然后施加外部训练的拒绝或替换策略。在局部替换之后，Meta-Llama-3.1-8B 在 41.5%（239/576）的成对直接评估中恢复到各自先前的答案，Qwen3-4B 则为 21.0%（121/576）（拒绝策略下分别为 59.9% 和 54.2%，而对照实践中为 0.0%）。甚至在后续训练之前，一个仅使用两个生成属性的盲解码器就在 1,536 个复合响应中做出了 952 个决策（62.0% 的覆盖率），在 1,536 个响应中的 948 个里识别出先前的答案（总体 61.7%；其中 4 个错误，决策内精确率为 99.6%；584 次弃权）。同时替换答案和六个相关属性会产生相同的可见响应，（原文摘要在此处截断）

    arXiv:2612.48449v1 Announce Type: new  Abstract: Can two language models give identical answers across multiple query forms after an edit yet still retain different information about their earlier training? We train paired models from identical weights on opposite randomized assignments of synthetic facts, then impose an externally trained refusal or replacement policy. After a local replacement, both models return to their respective prior answers on 41.5% (239/576) of paired direct evaluations for Meta-Llama-3.1-8B and 21.0% (121/576) for Qwen3-4B (59.9% and 54.2% after refusal, versus 0.0% in control practice). Even before subsequent training, a blind decoder using two generated attributes makes 952 decisions across 1,536 composite responses (62.0% coverage), identifying the prior answer in 948 of 1,536 responses (61.7% overall; 4 errors, 99.6% precision among decisions; 584 abstentions). Replacing both the answer and six related attributes yields identical visible responses ending 
    
[^61]: 相同的转录，不同的反馈：音频语言模型如何纠正学习者的法语口语

    Same Transcript, Different Feedback: How Audio Language Models Correct Learners' Spoken French

    [https://arxiv.org/abs/2612.48413](https://arxiv.org/abs/2612.48413)

    论文提出ParleFix法语口语纠错基准与VSR分析框架，揭示了音频语言模型中传统评估指标与实际纠错成功之间的差异，并发现扩大错误片段选择范围比提高错误报告倾向更能有效提升纠错效果。

    

    音频语言模型（ALMs）日益广泛地支持语言辅导，然而即使它们忠实地转录了同一学习者的错误，也可能给出相互矛盾的反馈。我们介绍了ParleFix——一个法语口语基准，包含476个学习者录音以及覆盖六种错误类别的1,100个合成录音。通过在两种交互格式下评估七个音频语言模型，我们发现了传统评估指标与成功纠错之间的差异：所有七个模型在联合处理下都提高了参考编辑匹配率，但其中两个模型实际修复的句子却更少。为解释这一差异，我们提出了Verdict-Span-Replacement（VSR）框架，将纠正性反馈分解为错误检测、片段选择和替换生成三个环节。我们的因果干预实验揭示，提高模型报告错误的倾向并不一定能改善纠错效果，而扩大所选片段的范围则能提高修复成功率……

    arXiv:2612.48413v1 Announce Type: new  Abstract: Audio language models (ALMs) increasingly support language tutoring, yet they can give conflicting feedback even when they faithfully transcribe the same learner error. We introduce ParleFix, a spoken French benchmark comprising 476 learner recordings and 1,100 synthetic recordings across six error categories. Evaluating seven ALMs across two interaction formats, we uncover a discrepancy between conventional evaluation metrics and successful correction. All seven models improve their reference edit matching rates under joint processing, yet two repair fewer sentences. To explain this discrepancy, we propose Verdict-Span-Replacement (VSR), a framework that decomposes corrective feedback into error detection, span selection, and replacement generation. Our causal interventions reveal that increasing a model's tendency to report errors does not necessarily improve correction, whereas expanding the selected span increases repair success by a
    
[^62]: 从预训练大语言模型到工业生成式检索：适配、个性化与效率

    From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency

    [https://arxiv.org/abs/2612.48404](https://arxiv.org/abs/2612.48404)

    提出统一的大语言模型框架KAD，通过WideTuning扩展前馈网络并结合多任务持续预训练与检索监督微调，使预训练大语言模型适配工业生成式检索，在尽量保持通用能力的前提下实现语义标识符对接、领域知识获取、个性化检索与高吞吐候选生成。

    

    预训练大语言模型（LLM）通过直接从用户上下文生成语义标识符（SIDs），为工业生成式检索带来了新的机遇。然而，将其适配到生产系统中面临三大挑战：在获取领域知识和推荐能力的同时保持通用能力、在有限的输入预算下有效利用长文本用户画像，以及支持高吞吐量的候选生成。为应对这些挑战，我们提出了KAD，一个面向工业生成式检索的统一大语言模型框架。首先，WideTuning通过增加可训练通道扩展预训练前馈网络，以提供额外的适配容量。结合多任务持续预训练和检索监督微调，它在支持语义标识符对接、领域知识获取和个性化检索的同时，力求限制预训练能力的退化。

    arXiv:2612.48404v1 Announce Type: cross  Abstract: Pretrained large language models (LLMs) offer new opportunities for industrial generative retrieval by generating semantic identifiers (SIDs) directly from user context. However, adapting them to production systems presents three challenges: acquiring domain knowledge and recommendation capabilities while preserving general-purpose abilities, effectively leveraging long textual user profiles under limited input budgets, and supporting high-throughput candidate generation.   To address these challenges, we propose KAD, a unified LLM-based framework for industrial generative retrieval. First, WideTuning expands pretrained feed-forward networks with trainable channels to provide additional adaptation capacity. Combined with multi-task continued pretraining and retrieval supervised fine-tuning, it supports SID grounding, domain knowledge acquisition, and personalized retrieval while aiming to limit degradation of pretrained capabilities. S
    
[^63]: 面向领域特定NLP任务的Transformer持续域内预训练

    Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks

    [https://arxiv.org/abs/2612.48396](https://arxiv.org/abs/2612.48396)

    本论文针对标注数据稀缺的领域特定NLP任务提出持续域内预训练技术，构建了基于30万份电子手册预训练的EMQAP问答系统，通过章节检索与答案抽取的多任务框架显著超越基线方法。

    

    在本论文中，我们假设要在领域特定的NLP任务上取得最佳性能，需要定制化的领域适应技术，而非简单的微调。虽然标准的领域适应方法能够解决领域偏移问题，但在客户支持、科学论文和法律等领域，由于标注数据稀缺以及对结构化领域知识的需求，其效果有限。本论文针对这些场景开发了新颖的域内预训练技术。首先，我们构建了EMQAP，一个面向电子手册的自动化问答系统，能够处理非连续的多章节答案和层次化依赖关系。我们在超过30万份精心整理的电子手册上对RoBERTa进行预训练，并提出了一个联合执行章节检索与答案抽取的多任务框架。在专家标注的问答数据集和真实消费者查询上的评估表明，EMQAP相比基线方法取得了显著提升。其次，我们通过步骤顺序理解来改进程序性文本的理解（原文摘要在此处截断）。

    arXiv:2612.48396v1 Announce Type: cross  Abstract: In this thesis, we hypothesize that optimal performance on domain-specific NLP tasks requires tailored domain-adaptation techniques rather than simple fine-tuning. While standard domain adaptation addresses domain shift, it falls short in Customer Support, Scientific Papers, and Law due to scarce annotated data and the need for structured domain knowledge. This thesis develops novel in-domain pre-training techniques for these settings.   First, we build EMQAP, an automated question answering system for E-Manuals (technical manuals) handling non-contiguous multi-section answers and hierarchical dependencies. We pre-train RoBERTa on over 300,000 curated E-Manuals and propose a multi-task framework jointly performing section retrieval and answer extraction. Evaluated on expert-annotated QA datasets and real consumer queries, EMQAP achieves substantial gains over baselines.   Second, we improve procedural text understanding using step-orde
    
[^64]: PrivSpec：基于稀疏自编码器的文本混淆可解释隐私审计

    PrivSpec: Interpretable Privacy Auditing of Text Obfuscation via Sparse Autoencoders

    [https://arxiv.org/abs/2612.48374](https://arxiv.org/abs/2612.48374)

    PrivSpec是一个基于预训练稀疏自编码器的可解释隐私审计框架，通过格式对齐的反事实控制与隐私特异性加权，无需手动规则即可隔离与秘密相关的稀疏概念，实现对文本混淆效果和残余隐私泄漏的可靠测量与可解释定位。

    

    随着大语言模型（LLM）在上下文推理能力上的不断进步，公开发布的包含敏感信息的非结构化文本（如临床笔记、工业日志和社交媒体帖子）面临着日益增长的推理时隐私风险，因此需要对文本混淆的有效性和残余泄漏进行可靠测量。然而，现有的审计方法，包括表面匹配、黑盒LLM裁判和稠密表示探针，对未见过的混淆器或开放词汇的秘密信息泛化能力较差，且无法对驱动信息暴露的语义概念或文本片段提供可解释的定位。我们提出了PrivSpec，一个基于预训练稀疏自编码器（SAE）构建的可解释隐私审计框架，它将格式对齐的反事实控制与隐私特异性加权相结合，以隔离与秘密相关的稀疏概念，同时无需手动规则即可抑制背景上下文和位置汇噪声。重用……

    arXiv:2612.48374v1 Announce Type: cross  Abstract: As large language models (LLMs) advance in contextual reasoning, publicly released unstructured texts containing sensitive information, such as clinical notes, industrial logs, and social media posts, face growing inference-time privacy risks, demanding reliable measurement of text obfuscation efficacy and residual leakage. However, existing auditing methods, including surface matching, black-box LLM judges, and dense representation probes, generalize poorly to unseen obfuscators or open-vocabulary secrets and fail to provide interpretable localization of the semantic concepts or text spans driving exposure. We present PrivSpec, an interpretable privacy auditing framework built on pretrained sparse autoencoders (SAEs) that combines format-aligned counterfactual controls with privacy-specificity weighting to isolate secret-related sparse concepts while suppressing background context and positional sink noise without manual rules. Reusin
    
[^65]: 基于模块化潜空间操作的文本表示去偏方法

    Debiasing Text Representations with Modular Latent-Space Operations

    [https://arxiv.org/abs/2612.48342](https://arxiv.org/abs/2612.48342)

    本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。

    

    许多针对结构化数据的预处理技术承载着概念性的含义：它们可以减轻偏见、保护隐私，或估计当某个变量被改变时观测数据会呈现什么样子。然而对于文本、图像或音频等非结构化数据，这类操作很难应用，因为相关概念仅以隐式方式存在于输入中，并且彼此纠缠在一起。我们提出了“模块化潜空间操作”（MLOs），这是一个能够将定义在结构化数据上的去偏操作迁移到预训练编码器潜空间的流水线，从而适用于非结构化数据。MLO流水线由三部分组成：首先是“读取器”（reader），从潜表示中推断出一个结构化状态；其次是一个用户自定义的“操作器”（operator），用于对该状态进行变换；第三是“渲染器”（renderer），将变换后的状态写回潜表示中。这样，概念性的预处理完全封装在一个显式的操作中，该操作可以与……（原文摘要在此处截断）

    arXiv:2612.48342v1 Announce Type: cross  Abstract: Many pre-processing techniques for structured data carry conceptual meaning: they mitigate bias, preserve privacy, or estimate how an observation would look if one of its variables were changed. For text, images, or audio, such operations are hard to apply, because the relevant concepts are only implicitly present in the input and entangled with each other. We propose \emph{modular latent-space operations} (MLOs), a pipeline that translates debiasing operations defined on structured data into the latent space of a pre-trained encoder for unstructured data. The MLO pipeline consists of the \emph{reader} that first infers a structured state from a latent representation, second a user-defined \emph{operator}, which transforms this state, and third the \emph{renderer} that writes the transformed state back into the latent representation. The conceptual pre-processing thus entirely resides in an explicit operation that can be exchanged with
    
[^66]: 更好的Pass@k，更差的决策：验证器引导选择的可识别性与审计

    Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection

    [https://arxiv.org/abs/2612.48338](https://arxiv.org/abs/2612.48338)

    该论文揭示了验证器引导的样本选择中存在可识别性极限——即使k=32时的完美重排序器也可能不如k=1的级联，并提出了FH-Audit方法来审计固定门控重排序器的真实能力。

    

    增加采样数量会使语言模型更有可能生成正确答案。然而，当验证器在这些样本中进行选择时，返回正确答案的概率反而可能降低。更好的重排序器是否总能解决这一差异？我们证明，在快到慢的级联结构中，即使是k=32时的预言机重排序器也可能比同一级联在k=1时表现更差。当错误候选者独自通过验证时，它们会触发提前退出并阻断可靠的回退机制，形成一个任何固定门控重排序器都无法修复的错误下限。我们通过基于聚合pass@k曲线的尖锐部分可识别性界以及所有固定门控重排序器的精确准确率上限来形式化这些限制。由于对每个任务仅查询一个标签无法验证最佳固定门控重排序器能否超越同一级联在k=1时的表现，我们提出了首次命中麦克劳林审计。在每个被审计的任务上，FH-Audit会随机打乱……

    arXiv:2612.48338v1 Announce Type: new  Abstract: Increasing the number of samples makes it more likely that a language model generates a correct answer. Yet, when a verifier selects among these samples, the probability of returning a correct answer can decrease. Can a better reranker always resolve this discrepancy? We show that, in fast-to-slow cascades, even an oracle reranker at $k=32$ can perform worse than the same cascade at $k=1$. When wrong candidates pass verification alone, they trigger an early exit and block a reliable fallback, creating an error floor that no fixed-gate reranker can repair. We formalize these limits through sharp partial-identification bounds from aggregate $\mathrm{pass}@k$ curves and an exact accuracy ceiling for all fixed-gate rerankers. Because querying one label per task cannot certify whether the best fixed-gate reranker can outperform the same cascade at $k=1$, we introduce First-Hit Maclaurin Audit (FH-Audit). On each audited task, FH-Audit shuffle
    
[^67]: 扩散多模态大语言模型中用于缓解幻觉的动量视觉边际

    Momentum Visual Margin for Mitigating Hallucinations in Diffusion Multimodal Large Language Models

    [https://arxiv.org/abs/2612.48331](https://arxiv.org/abs/2612.48331)

    本文提出了一种无需训练的动量视觉边际解码方法，通过视觉边际评估、候选一致的动量稳定和进度感知加权，对预测置信度进行重新加权，使扩散多模态大语言模型在解码过程中优先选择有视觉支持的预测，从而有效缓解幻觉问题。

    

    扩散多模态大语言模型为多模态文本生成提供了一种有前景的范式，但仍然容易受到幻觉的影响。在去噪过程中，基于置信度的位置选择可能会做出缺乏视觉支持的预测，从而为后续步骤引入误导性上下文。为了解决这个问题，我们提出了动量视觉边际，这是一种无需训练的解码方法，它利用相对视觉支持来引导位置选择。具体来说，我们定义了视觉边际来评估图像如何增强或削弱模型当前的偏好。然后，我们引入候选一致的动量来稳定该信号，并引入进度感知加权，随着解码的推进，逐渐将重点从视觉支持转移到预测置信度。这些组件共同对预测置信度进行重新加权，以优先考虑有视觉支持的预测，同时允许在做出承诺之前重新考虑弱支持的选择。

    arXiv:2612.48331v1 Announce Type: new  Abstract: Diffusion multimodal large language models (dMLLMs) offer a promising paradigm for multimodal text generation but remain vulnerable to hallucinations. During denoising, confidence-based position selection may commit visually unsupported predictions, introducing misleading context for subsequent steps. To address this issue, we propose Momentum Visual Margin, a training-free decoding method that guides position selection using relative visual support. Specifically, we define Visual Margin to assess how the image strengthens or weakens the model's current preference. Then, we introduce candidate-consistent momentum to stabilize this signal and progress-aware weighting to gradually shift emphasis from visual support to prediction confidence as decoding progresses. Together, these components reweight prediction confidence to prioritize visually supported predictions while allowing weakly supported choices to be reconsidered before commitment
    
[^68]: 从失败中学习：面向扩散语言模型的验证式编辑蒸馏

    Learning from Failures: Verified Edit Distillation for Diffusion Language Models

    [https://arxiv.org/abs/2612.48324](https://arxiv.org/abs/2612.48324)

    提出VEDI训练后方法，通过将模型自身失败输出与经执行验证的教师修复对齐，训练模型预测编辑位置并仅重构被编辑区域，使扩散语言模型能够从失败中学习，且推理时无需教师或修复阶段。

    

    扩散语言模型的训练后优化通常训练模型去重构完整的正确回复。而从模型自身失败输出的修正中学习则更为困难，因为修正通常与失败输出在长度上不同。标准的掩码SFT在固定位置对token进行监督，因此必须将修正当作一个全新的回复来处理，无法表达哪些token应当保留、哪些应当修改。我们提出验证式编辑蒸馏（VEDI），这是一种训练后方法，利用经执行验证的教师对模型自身失败程序的修复来进行训练。VEDI将每个失败输出与其修复进行对齐，考虑插入和删除操作，并训练单一骨干模型来预测在哪里编辑、以及仅重构被编辑的区域。推理时使用原始采样器，无需教师模型或修复阶段。我们在四个扩散语言模型上评估VEDI，包括两个可变长度模型（FlexMDM 8B、DreamOn 7B）和两个固定长度模型（Dream-Code……（摘要截断）

    arXiv:2612.48324v1 Announce Type: cross  Abstract: Post-training of diffusion language models usually trains the model to reconstruct a complete correct response. Learning from a correction of the model's own failed output is harder, because the correction usually differs from the failure in length. Standard masked SFT supervises tokens at fixed positions, so it must treat the correction as a whole new response and cannot express which tokens to keep and which to change. We propose Verified Edit Distillation (VEDI), a post-training method that uses execution-verified teacher repairs of the model's own failed programs. VEDI aligns each failure with its repair, accounting for insertions and deletions, and trains one backbone to predict where to edit and to reconstruct only the edited region. Inference uses the original sampler, with no teacher or repair stage. We evaluate VEDI on four diffusion language models, two variable-length (FlexMDM 8B, DreamOn 7B) and two fixed-length (Dream-Code
    
[^69]: 通过统一程序表示实现全模态编译

    Compiling Omni-Modality via Unified Programmatic Representation

    [https://arxiv.org/abs/2612.48314](https://arxiv.org/abs/2612.48314)

    该论文提出UniPR统一程序表示，将全模态内容表达为理解与生成共享的单一可执行程序（声明层描述事实、实体与定时事件，实现层通过代码渲染各模态），以无需训练的方式解决了理解与生成之间的语义不对齐问题。

    

    多模态大语言模型正朝着全模态方向演进，即系统能够理解并生成跨越任意模态组合的内容。这要求理解与生成协同工作，使从输入推断出的内容能够传递到每一个输出中。然而，统一模型使两者在语义上不对齐，而智能体系统则通过提示词连接两者，其中未明确的细节是从每个生成器的学习分布中采样得到的。为填补这一空白，我们提出了UniPR——一种统一程序表示，将全模态内容表达为由理解与生成共享的一个可执行程序。其声明层指定事实、实体、关系和定时事件，其实现层通过代码在各模态中进行渲染。我们构建了一个无需训练的系统，该系统将输入反编译为该程序，将其编译为全模态输出，并在多轮对话中对其进行修订。

    arXiv:2612.48314v1 Announce Type: cross  Abstract: Multimodal large language models are moving toward omni-modality, where a system comprehends and generates content across arbitrary combinations of modalities. This requires understanding and generation to work in synergy, so that content inferred from the inputs carries over into every output. However, unified models leave the two semantically misaligned, while agentic systems connect them through prompts whose unspecified details are sampled from each generator's learned distribution. To fill the gap, we introduce UniPR, a Unified Programmatic Representation that expresses omni-modal content as one executable program shared by understanding and generation. Its declarative layer specifies facts, entities, relations and timed events, which its realization layer renders in each modality through code. We build a training-free system that decompiles inputs into the program, compiles it into omni-modal outputs and revises it across turns w
    
[^70]: 基于大语言模型的知识图谱抽取的关系级可靠性：一项以验证为先的科学摘要研究

    Per-Relation Reliability of LLM-Based Knowledge Graph Extraction: A Verification-First Study on Scientific Abstracts

    [https://arxiv.org/abs/2612.48295](https://arxiv.org/abs/2612.48295)

    该研究首次按关系类型量化了大语言模型知识图谱抽取的可靠性差异，并发现只需核查三个最不可靠的关系类型就能覆盖62%的错误，从而以一半的核查量高效优先安排人工审核。

    

    大语言模型可以为知识图谱抽取三元组，但某些关系类型的可靠性可能低于其他关系类型。我们从200篇arXiv计算机科学摘要中抽取了六种关系类型，由一名标注人员对照源文本核查了来自155篇摘要的360个三元组。各关系的精确率介于0.45到0.75之间（聚类校正后p=0.012）：IMPROVES_OVER关系达到0.75，而ADDRESSES_TASK关系仅达到0.45。在60%的错误中，两个实体都出现在文本中，但它们之间的关系并未得到文本支持。两个大语言模型评判者接受了86-90%的三元组，而人类标注者仅接受65%。使用同一标注样本，我们发现核查三个最不可靠的关系类型即可覆盖62%的错误，同时只需核查一半的三元组。这些结果可能有助于优先安排人工审核，但研究局限于单一语料库和单名标注者。

    arXiv:2612.48295v1 Announce Type: new  Abstract: LLMs can extract triples for knowledge graphs, but some relation types may be less reliable than others. We extracted six relation types from 200 arXiv computer-science abstracts. One annotator checked 360 triples from 155 abstracts against the source text. Precision ranged from .45 to .75 across relations (cluster-adjusted $p=.012$). IMPROVES_OVER reached .75, while ADDRESSES_TASK reached only .45. In 60% of the errors, both entities appeared in the text, but the relation between them was not supported. Two LLM judges accepted 86-90% of triples, compared with 65% for the human annotator. Using the same labeled sample, we found that checking the three least reliable relation types covered 62% of errors while checking half the triples. These results may help prioritize human review. They are limited to one corpus and one annotator.
    
[^71]: ShotAlign：通过激活引导提升提示格式鲁棒性

    ShotAlign: Improving Prompt Format Robustness with Activation Steering

    [https://arxiv.org/abs/2612.48282](https://arxiv.org/abs/2612.48282)

    ShotAlign是一种无需训练的方法，通过在推理时向模型隐藏状态添加格式特定的引导向量，将零样本提示的表示对齐到少样本状态，从而大幅降低提示格式变化对大语言模型准确率的影响。

    

    仅改变提示的格式，例如大小写、分隔符或选项布局，就可能使大语言模型（LLM）的准确率波动数十个百分点，即使指令本身保持不变。少样本示例可以消除大部分这种波动，但代价是每次提示和推理调用都需要包含多个示例。我们提出ShotAlign，这是一种无需训练的方法，它在推理时为每种格式添加一个引导向量到模型的隐藏状态中，将零样本提示的隐藏状态移动到其对应模板的少样本状态。该方法只需要每种格式少量的示例和带标签的问题，并用单次零样本前向传播来回答每个查询。在8个开源模型和10个数据集上，ShotAlign将最佳与最差格式之间的中位数差距在多选题问答（MCQA）任务上从17.4个百分点降至3.9个百分点，在分类任务上从16.0降至7.2，并优于校准和引导基线方法。

    arXiv:2612.48282v1 Announce Type: cross  Abstract: Changing only the format of a prompt, such as its casing, separators or option layout, can change the accuracy of a large language model (LLM) by tens of points, even when the instruction itself stays the same. Few-shot demonstrations remove most of this spread, but at a cost of multiple demonstrations in every prompt and inference call. We propose ShotAlign, a training-free method that adds one steering vector per format to the model's hidden states at inference time, moving the hidden state of a zero-shot prompt to the few-shot state of its template. It needs only a few demonstrations and labelled questions per format, and answers each query with a single zero-shot forward pass. Across 8 open models and 10 datasets, ShotAlign cuts the median spread between the best and worst formats from 17.4 to 3.9 points on multiple-choice question answering (MCQA) and from 16.0 to 7.2 on classification, and beats calibration and steering baselines
    
[^72]: 《幸存者：LLM游戏中的联盟、中间人与双重间谍》

    Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay

    [https://arxiv.org/abs/2612.48259](https://arxiv.org/abs/2612.48259)

    该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。

    

    语言模型智能体之间的互动日益增多，然而现有的多智能体游戏研究通常为智能体分配角色或共同目标，留下一个悬而未决的问题：当协作有益但并非强制时，智能体会自发构建出何种社会结构。我们使用Qwen3.5-27B（4-bit量化）模型研究了100场以真人秀《幸存者》为原型的十人淘汰制游戏，分为50组匹配对，分别关闭和开启扩展推理。玩家可以进行公开交流、在私密房间私下沟通、记录私密笔记，并持续投票直到剩下三名玩家。在63场游戏中，最后三名玩家在每一次投票中都协同行动，而在投票重分配的零假设下这一数字仅为10场；同时，只有10%的 eligible 投票针对自己的房间伙伴，而随机选择下这一比例应为45%。玩家还在不同私密房间之间泄露私密目标计划共607次，并在195个智能体回合中扮演“双重间谍”，在不同房间鼓吹相互冲突的目标；在未控制当轮被针对因素时，这种两面派行为与更高的被淘汰几率相关。此外，开启……（原文摘要在此处被截断）

    arXiv:2612.48259v1 Announce Type: new  Abstract: Language-model agents increasingly interact with one another, yet studies of multi-agent games assign roles or shared goals, leaving open which social structures agents build when coordination pays but is not required. We study 100 ten-player elimination games modeled on Survivor with Qwen3.5-27B (4-bit), in 50 matched pairs with extended reasoning disabled and enabled. Players communicate publicly and in private rooms, keep private notes, and vote until three remain. The final three voted together at every ballot in 63 games, compared with 10 under a vote-reassignment null, while only 10% of eligible votes targeted room partners against 45% under random choice. Players also leaked private target plans across rooms 607 times and acted as double agents by advocating conflicting targets across rooms in 195 agent-rounds; this duplicity was associated with higher removal odds before accounting for current-round targeting. Furthermore, enabli
    
[^73]: 并非每个循环都需要每一位：面向循环语言模型的自适应低位复用

    Not Every Loop Needs Every Bit: Adaptive Low-Bit Reuse for Looped Language Models

    [https://arxiv.org/abs/2612.48228](https://arxiv.org/abs/2612.48228)

    提出EchoQuant方法，利用循环语言模型中低位权重在连续循环间修正相似的特点，让后续循环自适应复用先前修正，从而在平均减少13.7%权重读取、精度仅降0.33个百分点的情况下，实现高达2.80倍的解码加速。

    

    循环语言模型只存储一次共享权重块，但在生成每个 token 时会重复读取该权重。我们在保持存储权重和循环次数固定的情况下，研究精度与每个 token 权重读取位数之间的权衡。我们发现，共享权重的最低位在连续循环中通常会对层的输出做出相似的修正，这使得后续循环可以复用较早的修正，而无需重新读取这些位。通过选择何时读取最低位以及哪些层复用其修正，EchoQuant 使单个 4-bit 模型能够在每次循环、每个共享权重 3 至 4 位的读取预算下运行。在四个模型和三种量化方法上的实验表明，每个 token 在两个循环中读取全部 4 位而不是在每个循环中都读取，平均减少 13.7% 的共享权重读取，平均精度仅下降 0.33 个百分点。其 GPU 实现相比 3-bit 方案实现了高达 2.80 倍的解码加速。

    arXiv:2612.48228v1 Announce Type: new  Abstract: Looped language models store a shared block of weights once but read it repeatedly to generate each token. We study the trade-off between accuracy and the number of weight bits read per token while keeping the stored weights and loop count fixed. We find that the lowest bits of shared weights often make similar corrections to a layer's output across consecutive loops, allowing later loops to reuse an earlier correction without rereading those bits. By choosing when to read the lowest bits and which layers reuse their corrections, EchoQuant enables a single 4-bit model to operate at read budgets between 3 and 4 bits per shared weight per loop. Across four models and three quantization methods, reading all 4 bits in two loops per token instead of every loop reduces shared weight reads by 13.7% on average, with a drop of 0.33 percentage points in mean accuracy. Our GPU implementation achieves up to a $2.80\times$ decoding speedup over 3-bit
    
[^74]: vCRIS：基于跨层残差信号的大语言模型运行时安全控制

    vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models

    [https://arxiv.org/abs/2612.48215](https://arxiv.org/abs/2612.48215)

    vCRIS 利用大语言模型在预填充到解码边界处自身跨层表征变化所生成的轻量级风险信号，实现对请求的放行、上报或拦截的运行时安全控制。

    

    针对大语言模型（LLM）的运行时防御通常在执行前检查输入或在解码后检查输出，而预填充到解码（prefill-to-decode）边界阶段尚未被充分利用。我们提出 vCRIS，一个运行时安全控制框架，它利用该边界处目标模型已有的内部状态来做出针对具体请求的决策。vCRIS 从模型特定的跨层表征变化中提取一个轻量级风险信号，并将其映射为 ALLOW（放行）、ESCALATE（上报）或 BLOCK（拦截）三种动作。这使得低风险请求可以直接解码，不确定的请求交由外部裁决，高风险请求则可在生成前被拦截。在来自四个模型家族的六个目标模型上，跨层表征在开发阶段展现出很强的区分能力，但冻结评估显示其迁移具有架构依赖性，且相比单层基线并无普遍优势。一个冻结的 Qwen2.5-7B 配置在一个全新的 1,000 样本确认集上达到了 0.9251 的 AUROC。

    arXiv:2612.48215v1 Announce Type: cross  Abstract: Runtime defenses for large language models (LLMs) typically inspect inputs before execution or outputs after decoding, leaving the prefill-to-decode boundary underused. We present vCRIS, a runtime safety control framework that uses existing target-model states at this boundary to make request-specific decisions. vCRIS derives a lightweight risk signal from model-specific cross-layer representation changes and maps it to ALLOW, ESCALATE, or BLOCK actions. This enables direct decoding of low-risk requests, external adjudication of uncertain requests, and pre-generation blocking of high-risk requests. Across six target models from four model families, cross-layer representations provide strong development-stage discrimination, while frozen evaluation shows architecture-dependent transfer and no uniform advantage over single-layer baselines. A frozen Qwen2.5-7B configuration achieves 0.9251 AUROC on a fresh 1,000-example confirmation set a
    
[^75]: 面向AI智能体的不确定性感知风险控制

    Uncertainty-Aware Risk Control for AI Agents

    [https://arxiv.org/abs/2612.48205](https://arxiv.org/abs/2612.48205)

    提出了ucagent框架，通过在每一步权衡误差降低与干预成本，并借助Learn-then-Test为所选策略的误差提供概率上界保证，从而控制多步语言模型智能体的最终答案错误。

    

    在多步AI智能体中，早期阶段引入的错误可能在后续决策中传播，即使其余步骤在局部上正确，最终仍会导致答案错误。我们提出了ucagent，一个用于控制多步语言模型智能体最终答案错误的框架。在每一步，控制器会权衡最终答案错误的预期减少量与重采样、回溯或请求审核的成本。我们在每条策略自身生成的轨迹上对其进行评估，统计干预后仍然存在的错误。对于固定的流水线以及从部署分布中抽取的独立校准任务，Learn-then-Test方法能够限定所选策略的总体误差超过指定目标的概率。在三个带有模拟专家审核的短推理基准上，当有一个可靠的审核者可用时，校准后的阈值方法与完整控制器相比具有竞争力。在MuSiQue上

    arXiv:2612.48205v1 Announce Type: new  Abstract: In multi-step AI agents, errors introduced at an early stage can propagate through subse- quent decisions and lead to an incorrect final answer, even when the remaining steps are locally correct. We introduce ucagent, a framework for controlling final-answer error in multi-step language-model agents. At each step, the controller weighs the expected reduction in final- answer error against the cost of resampling, backtracking or requesting review. We evaluate each policy on the trajectories it generates, counting errors that persist after intervention. For a fixed pipeline and independent calibration tasks drawn from the deployment distribution, Learn-then-Test bounds the probability of selecting a policy whose population error exceeds a specified target. Across three short reasoning benchmarks with simulated expert review, a calibrated threshold was competitive with the full controller when one reliable reviewer was available. On MuSiQue
    
[^76]: TraCo：用于识别LLM智能体新兴信息需求的轨迹编译方法

    TraCo: Trajectory Compilation for Recognizing Emerging Information Needs in LLM Agents

    [https://arxiv.org/abs/2612.48189](https://arxiv.org/abs/2612.48189)

    该论文借鉴增量程序分析中编译器追踪依赖关系以检查受影响代码的原理，提出TraCo方法，通过结构分析和语义分析围绕跨步骤依赖关系组织搜索轨迹，从而在LLM智能体主动追求之前识别搜索过程中涌现的、未被察觉的新兴信息需求。

    

    尽管人们已努力满足大型语言模型（LLM）智能体的信息需求，但搜索本身可能会产生一些未被察觉的新需求。我们的分析表明，搜索步骤之间的依赖关系可以在智能体主动追求这些需求之前将其揭示出来。许多方法依赖LLM从交互历史中推断这些依赖关系，但LLM常常难以整合分散在长上下文中的证据。增量程序分析中也存在类似的挑战，编译器在局部修改后追踪依赖关系，以识别并重新检查其他地方受影响的代码。借鉴这一原理，我们提出了TraCo，它围绕跨步骤依赖关系来组织搜索轨迹，以识别新兴的信息需求。结构分析将新发现与可能需要重新审查的早期发现联系起来，而语义分析则将它们共同重新评估，以确定需要验证什么以及为什么要验证。在三个基准测试和两个（后续内容截断）

    arXiv:2612.48189v1 Announce Type: cross  Abstract: Despite efforts to satisfy the information needs of large language model (LLM) agents, search itself can give rise to new needs that go unrecognized. Our analysis shows that dependencies across search steps can reveal these needs before agents actively pursue them. Many approaches rely on LLMs to infer these dependencies from interaction histories, but LLMs often struggle to integrate evidence scattered across long contexts. A similar challenge arises in incremental program analysis, where compilers trace dependencies after a local edit to identify and recheck affected code elsewhere. Drawing on this principle, we propose TraCo, which organizes search trajectories around cross-step dependencies to recognize emerging information needs. Structural analysis links new findings to earlier ones that may warrant reexamination, while semantic analysis reassesses them together to determine what to verify and why. Across three benchmarks and two
    
[^77]: 检测与缓解长篇生物医学摘要中的虚构内容

    Detecting and Mitigating Confabulation in Long-Form Biomedical Summaries

    [https://arxiv.org/abs/2612.48158](https://arxiv.org/abs/2612.48158)

    该研究构建了带文献证据的基因-功能问答数据集，提出了具有互斥子类型的虚构分类体系和高准确度的自动化忠实度判定与分类流水线（与人类标注吻合率超80%），并量化了注意力头消融与缓解指令对长篇生物医学摘要中虚构现象的影响。

    

    将大语言模型（LLM）与检索增强生成相结合的系统正被越来越多地部署用于合成生物医学文献，以支持药物研发和临床决策。然而，这些模型往往会产生难以检测的不忠实陈述。研究者基于1,403个基因-功能查询构建了一个带有检索文献证据的问答数据集。他们开发了一套详尽的虚构（confabulation）分类体系，包含互斥的子类型，例如引入脱离上下文的实体，以及对上下文内实体进行无依据的重组。研究团队构建了一个自动化的忠实度判定与子类型分类流水线，并通过五位评审者对221条陈述的人工标注进行了验证，量化了注意力头消融和缓解指令对虚构现象的影响。忠实度判断与评审者一致标注的吻合率为83.6%；子类型分配在重复评估中与专家标注的吻合率为81.0%。一个提示词协同（原文在“A prompt co”处截断）

    arXiv:2612.48158v1 Announce Type: new  Abstract: LLMs paired with retrieval-augmented generation are increasingly deployed to synthesize biomedical literature for drug development and clinical decision support. However, models tend to produce unfaithful statements that are hard to detect. A question-answering dataset with retrieved literature evidence was constructed from 1,403 gene-function queries. We developed an exhaustive confabulation taxonomy with mutually exclusive subtypes, including injection of out-of-context entities and unsupported recombination of in-context entities. An automated faithfulness adjudication and subtyping pipeline, validated against human annotations of 221 statements from five reviewers, quantified the effects of attention-head ablation and mitigation instructions on confabulation. Faithfulness judgments agreed with concordant reviewer labels in 83.6% of cases. Subtype assignments agreed with expert annotations in 81.0% of repeated assessments. A prompt co
    
[^78]: 多义场景下GraphRAG方法的基准测试与改进

    Benchmarking and Improving GraphRAG Methods Under Polysemous Scenarios

    [https://arxiv.org/abs/2612.48147](https://arxiv.org/abs/2612.48147)

    该论文构建了多义性问答基准PolysemyQA，揭示了实体同名合并导致现有GraphRAG方法准确率明显下降的问题，并提出即插即用方法DeNoM，通过将混合实体知识解耦为独立节点并过滤不相关信息来提升GraphRAG性能。

    

    图检索增强生成（GraphRAG）在多跳推理等复杂问答任务中展现出优势，因为它能够将外部知识组织为由大语言模型构建的知识图谱。然而，为了保持图的连通性，现有的GraphRAG方法通常会合并具有相同或相似表面名称的实体节点，这可能将不同概念的知识混合到单个节点中，并引入不相关的信息。为了研究这一尚未被充分探索的问题，我们构建了PolysemyQA，一个专为多义场景设计的问答基准，并在其上评估了多种现有的GraphRAG方法。我们的发现表明，多义性会导致现有GraphRAG方法的答案准确率明显下降。我们提出了DeNoM，一种用于减少同名实体噪声的即插即用方法。DeNoM将混合的实体知识解耦为可独立选择的节点，并过滤不相关的知识。

    arXiv:2612.48147v1 Announce Type: cross  Abstract: Graph Retrieval-Augmented Generation (GraphRAG) has shown advantages in complex question answering tasks such as multihop reasoning, since it can organize external knowledge into knowledge graphs constructed by large language models. However, to preserve graph connectivity, existing GraphRAG methods often merge entity nodes with the same or similar surface names, potentially mixing knowledge about distinct concepts within a single node and introducing irrelevant information. To study this underexplored problem, we construct PolysemyQA, a question answering benchmark designed for polysemous scenarios, and evaluate multiple existing GraphRAG methods on it. Our findings reveal that polysemy leads to a clear drop in the answer accuracy of existing GraphRAG methods. We propose DeNoM, a plug-in method for reducing same-name entity noise. DeNoM decouples mixed entity knowledge into independently selectable nodes and filters irrelevant knowled
    
[^79]: LGMem：面向长期对话智能体的轻量级图记忆

    LGMem: Lightweight Graph Memory for Long-Term Conversational Agents

    [https://arxiv.org/abs/2612.48131](https://arxiv.org/abs/2612.48131)

    提出了LGMem轻量级图记忆框架，通过无需调用大语言模型的高效记忆构建与反思引导的迭代检索机制，解决长期对话智能体低成本构建记忆和可靠获取充分证据的两大难题。

    

    参与持续交互的智能体需要从不断增长的对话历史中准确恢复分散且不断演变的事实。现有的结构化记忆系统面临两个挑战：(1) 如何在保留细粒度证据的同时以低成本方式构建记忆；(2) 如何可靠地从记忆中获取充分的证据。为应对这些挑战，我们提出了轻量级图记忆（LGMem），这是一个将高效记忆构建与反思引导的迭代检索相结合的记忆框架。在构建阶段，LGMem 使用轻量级的实体和关键词提取，通过共享锚点逐步连接原始句子，构建保留原始对话证据的图记忆，而无需调用大型语言模型（LLMs）。在查询阶段，LGMem 利用局部图传播跨会话检索候选证据，并通过有状态的反思机制识别证据缺口、迭代优化查询以收集……

    arXiv:2612.48131v1 Announce Type: new  Abstract: Agents engaged in sustained interactions need to accurately recover dispersed and evolving facts from growing dialogue histories. Existing structured memory systems face two challenges: (1) how to construct memory cost-effectively while preserving fine-grained evidence; and (2) how to reliably obtain sufficient evidence from memory. To address these challenges, we introduce Lightweight Graph Memory (LGMem), a memory framework that combines efficient memory construction with reflection-guided iterative retrieval. During construction, LGMem uses lightweight entity and keyword extraction to incrementally connect original sentences through shared anchors, building graph memory that retains raw dialogue evidence without calls to large language models (LLMs). At query time, LGMem uses local graph propagation to retrieve candidate evidence across sessions and stateful reflection to identify evidence gaps and iteratively refine queries to gather
    
[^80]: 制造出的自信：对认知谦逊的因子分析

    Manufactured Confidence: A Factorial Analysis of Epistemic Humility

    [https://arxiv.org/abs/2612.48129](https://arxiv.org/abs/2612.48129)

    该研究提出一个动态自动化因子分析流水线，解耦LLM的对抗问题生成、拒答和幻觉检测三种能力，发现认知谦逊随模型规模提升，但在不同问题类别和语言间差异显著，且小模型不可靠、不适合充当幻觉裁判。

    

    大型语言模型（LLMs）常常难以保持认知谦逊，在面对无法回答的问题时，经常通过编造虚假的确定性来产生幻觉。为了系统地量化这一脆弱性，我们引入了一个动态的、自动化的因子分析流水线，将LLM的三项关键能力解耦：生成对抗性问题（生成器）、拒绝无根据的猜测（学生）以及检测幻觉（裁判）。我们评估了开源权重的Gemma 3和Qwen 3模型家族（参数规模从4B到32B），在英语和斯洛文尼亚语两种语言下，测试了五类本质上无法回答的提示以及一类冷门事实知识题。我们的研究结果表明，认知韧性随模型规模的增大而提升，但在不同问题类别和语言之间存在显著差异。尽管大型非思考型LLM裁判与人类裁判达到了中等程度的一致性，但较小的模型作为评估者被证明是不可靠的。此外，我们……

    arXiv:2612.48129v1 Announce Type: new  Abstract: Large language models (LLMs) often struggle with epistemic humility, frequently hallucinating by fabricating certainty when faced with unanswerable questions. To systematically quantify this vulnerability, we introduce a dynamic, automated factorial pipeline that disentangles three critical LLM capabilities: generating adversarial questions (Generator), abstaining from ungrounded guessing (Student), and detecting hallucinations (Judge). We evaluate the open-weight Gemma 3 and Qwen 3 model families (ranging from 4B to 32B parameters) across five categories of inherently unanswerable prompts and one category of obscure factual trivia, in both English and Slovenian. Our findings reveal that epistemic resilience improves with model size, but varies significantly by question category and language. While large, non-thinking LLM judges achieve moderate agreement with human judges, smaller models prove unreliable as evaluators. Furthermore, we e
    
[^81]: 从竞争性证据中学习鲁棒的长上下文推理

    Learning Robust Long-Context Reasoning from Competitive Evidence

    [https://arxiv.org/abs/2612.48128](https://arxiv.org/abs/2612.48128)

    该论文发现“证据竞争”（即干扰性段落支持看似合理却错误的推理路径）是长上下文模型可靠推理的一个独立且被忽视的困难来源，并证明利用竞争性证据进行训练可以有效提升模型长上下文推理的鲁棒性。

    

    注意力机制与系统优化的进展已使百万token级别的上下文窗口成为可能，然而模型能够可靠使用的长度仍远短于其可接受的长度。目前缩小这一差距的努力主要集中在扩大训练序列长度或增加问答实例的数量上，而对每个问题周围的证据本身却基本未加以审视。我们识别出一个独立的困难来源：证据竞争，即非标准答案的段落会支持看似合理但最终无效的推理路径。在一个固定了问题、答案、标准证据及其位置、上下文长度和填充内容的配对基准测试中，用经过验证的竞争性段落替换源数据集中的干扰段落，会导致三个模型在8K至64K token的上下文范围内准确率下降6.4至17.3个百分点。随后我们探究竞争性证据是否也能提供有用的训练信号：在相同的问答实例上以竞争性方式进行呈现并据此微调……（摘要原文在此处被截断）

    arXiv:2612.48128v1 Announce Type: new  Abstract: Advances in attention mechanisms and systems optimization have enabled million-token context windows, yet the length a model can use reliably remains far shorter than the length it can accept. Efforts to close this gap mainly scale training sequence length or the number of question-answer instances, leaving the evidence surrounding each question largely unexamined. We identify an independent source of difficulty: evidence competition, in which non-gold passages support plausible but ultimately invalid reasoning paths. In a paired benchmark that fixes the question, answer, gold evidence and its position, context length, and filler, replacing source-dataset distractors with validated competitive passages lowers accuracy by 6.4-17.3 percentage points across three models and contexts from 8K to 64K tokens. We then ask whether competitive evidence also provides useful training signal. Fine-tuning on identical QA instances rendered in competit
    
[^82]: 利用毫米波语言模型对长时段人类行为进行推理

    Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior

    [https://arxiv.org/abs/2612.48125](https://arxiv.org/abs/2612.48125)

    本文提出mmHarness框架，通过将小时级问题分解为秒级感知与外部精确计算，并将大模型的规划策略蒸馏到小型本地LLM中，使小型语言模型智能体能够在保护隐私的前提下对数小时的毫米波雷达数据进行人类行为推理。

    

    对长期人类行为的理解对于医疗保健和智能家居至关重要。毫米波语言模型能够实现保护隐私的人类行为理解，但只能在几秒钟的时间尺度上工作。我们提出了mmHarness，一个使小型LLM智能体能够对长达数小时的毫米波雷达数据进行人类行为推理的框架。我们的核心洞察是：小时尺度的问题可以分解为秒级感知和对时间的精确计算。mmHarness将这部分计算从LLM中移出：分层记忆组织mmWave LM在短时间窗口内感知到的内容，基于基础的工具从中计算答案并在需要时重新查看，而智能体LLM只负责规划。出于隐私考虑，智能体LLM必须足够小以便能在本地家中运行，确保数据不会外泄；但小模型开箱即用时规划能力较差，因此我们将大型LLM的规划策略蒸馏到参数量为2B、4B和9B的智能体LLM中。我们还构建了mmHourQA（原文摘要至此截断）

    arXiv:2612.48125v1 Announce Type: cross  Abstract: Long-term human behavior understanding is essential for healthcare and smart homes. Millimeter-wave (mmWave) language models (mmWave LMs) enable privacy-preserving human understanding, but only over a few seconds. We present mmHarness, a harness that enables small LLM agents to reason about human behavior over hours of mmWave radar data. Our key insight is that an hour-scale question decomposes into second-scale perception and exact computation over time. mmHarness moves this computation out of the LLM: a layered memory organizes what the mmWave LM perceives in short windows, and grounded tools compute answers from it and look again when needed, leaving the agent LLM only to plan. For privacy, the agent LLM must be small enough to run at home so that no data leaves it, but small models plan poorly out of the box; we therefore distill the planning policy of a large LLM into agent LLMs of 2B, 4B, and 9B parameters. We also build mmHourQA
    
[^83]: 推理特权的前置答案微调：面向高效决策任务的零解码语言模型

    Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks

    [https://arxiv.org/abs/2612.48121](https://arxiv.org/abs/2612.48121)

    该论文提出将输出顺序从“推理优先”重构为“答案优先”，并通过推理特权微调保留推理带来的决策监督，使任务决策在自回归解码之前即可获得，从而实现面向决策任务的零解码高效推理。

    

    随着小语言模型（SLMs）在各类任务中被证明具备强大的语义理解能力，它们正日益被部署于服务场景（SLM-as-Service），这对推理吞吐量提出了严苛要求。然而，常用的“推理优先”范式引入了大量自回归解码开销：尽管显式推理通常能提升答案质量，但最终的任务决策只有在推理序列生成完毕后才能获得。这促使本工作重新审视输出结构本身，将其作为推理优化的切入点。我们首先表明，将输出顺序从“推理优先”重新设计为“答案优先”，可以在自回归解码之前就暴露出任务决策，从而为推理优化创造更大的空间。然而，朴素的前置答案SFT可能会降低质量，因为答案之前的推理提供了有用的决策监督。为解决这一问题，我们提出了推理特权的前置答案微调方法（原文摘要在此处截断）。

    arXiv:2612.48121v1 Announce Type: new  Abstract: As small language models (SLMs) are shown to have strong semantic understanding across various tasks, they are increasingly deployed in service scenarios (SLM-as-Service), placing stringent requirements on inference throughput. However, the commonly used reasoning-first paradigm introduces substantial autoregressive decoding overhead: although explicit reasoning can generally improve answer quality, the final task decision is only available after the reasoning sequence is generated. This motivates the work to revisit the output structure itself as an inference optimization opportunity. We first show that redesigning the output order from reasoning-first to answer-first exposes the task decision before autoregressive decoding, creating more room for inference optimization. However, naive answer-first SFT can degrade quality since pre-answer reasoning provides useful decision supervision. To address this, we propose Reasoning-Privileged An
    
[^84]: 持续低精度自适应中的精度陷阱

    The Precision Trap in Continual Low-Precision Adaptation

    [https://arxiv.org/abs/2612.48059](https://arxiv.org/abs/2612.48059)

    该论文揭示了正交持续学习在低精度硬件上面临的双边“精度陷阱”：最近邻舍入会将远小于 ULP 的更新归零，而随机舍入虽能保持期望更新却向受保护子空间注入方差，这一权衡在四个开源大语言模型的 858 个线性层上得到理论证明与实证确认。

    

    正交持续学习通过使新的权重更新与受保护的激活子空间保持正交来保护先前任务。这一保证在舍入之前成立，但在部署硬件上会失效：在生产级 bf16 和 FP8 数值网格上，典型的持续学习更新比最后一位单位（ULP）小数十到数百倍。将低于 ULP 的更新折叠到基础权重网格上会形成一种双边精度陷阱：我们针对粗糙舍入规则证明了这一权衡，并在来自四个开源权重语言模型的 858 个线性层以及 AdamW LoRA 更新上进行了实证验证。最近邻舍入会以由一条无参数曲线所确定的速率，将幅度低于半个网格步长的更新归零；而无偏随机舍入（SR）仅通过跳到相邻网格点来保持期望更新，同时向受保护的子空间注入方差。跨独立满秩块的块相关舍入仍会将误差泄漏到受保护的（子空间中）……

    arXiv:2612.48059v1 Announce Type: cross  Abstract: Orthogonal continual learning protects prior tasks by keeping new weight updates orthogonal to a protected activation subspace. That guarantee holds before rounding, yet breaks on deployed hardware: on production bf16 and FP8 grids, typical continual updates are tens to hundreds of times smaller than one unit in the last place (ULP). Folding sub-ULP updates onto the base weight grid forces a two-sided precision trap: we prove this tradeoff for coarse rounding rules and confirm it across 858 linear layers from four open-weight language models and on AdamW LoRA updates. Nearest rounding zeroes updates with magnitude below half a grid step at a rate set by a parameter-free curve, whereas unbiased stochastic rounding (SR) preserves the expected update only by jumping to adjacent grid points and injecting variance into the protected subspace. Block-correlated rounding across independent full-rank blocks still leaks error into the protected 
    
[^85]: 对LLM构建的10-K知识图谱进行基准测试与蒸馏

    Benchmarking and Distilling an LLM-Built 10-K Knowledge Graph

    [https://arxiv.org/abs/2612.48022](https://arxiv.org/abs/2612.48022)

    首个片段级基准揭示LLM构建的10-K知识图谱中仅52%的三元组可溯源验证，并将对齐后的三元组蒸馏进紧凑编码器GLiFormer，实现31.0的严格三元组F1，超越GLiNER-Relex。

    

    SEC 10-K财报的知识图谱越来越多地由大型语言模型（LLM）流水线构建，这类流水线运行成本高昂，且迄今仅通过规则和其他LLM来评估。我们为FinReflectKG构建了首个片段级（span-level）基准——FinReflectKG是一个由LLM构建的开放式标普500（S&P 500）财报知识图谱：我们将其三元组对齐回精确的文本片段，并在49家训练中从未见过的公司上进行测试。教师模型（teacher）的三元组中仅有52%能够对齐到其提取来源的文本片段；在其余样本中，约有一半仍以其他措辞得到支持，而其余的则是错误的、方向颠倒的，或从不含相关内容的文本块中提取的。随后，我们将对齐后的三元组蒸馏到一个紧凑的抽取器中。零样本（zero-shot）条件下，紧凑的联合编码器无法复现该图谱（严格三元组F1最高仅为2.9）；而在76K段落上微调后，多任务编码器GLiFormer达到31.0，相比之下跨度对模型GLiNER-Relex为28.0，且在相同学习率设置下GLiFormer仍领先1.6-2.2个点。

    arXiv:2612.48022v1 Announce Type: new  Abstract: Knowledge graphs of SEC 10-K filings are increasingly built by large language model (LLM) pipelines that are costly to run and have so far been judged only by rules and other LLMs. We build the first span-level benchmark for FinReflectKG, an open LLM-built graph of S&P 500 filings: we align its triples back to exact text spans and test on 49 companies never seen in training. Only 52% of the teacher's triples can be aligned to a span of the text they were extracted from; in a sample of the rest, about half are still supported in other words, while the others are wrong, reversed, or extracted from chunks with no content. We then distil the aligned triples into a compact extractor. Zero-shot, compact joint encoders do not reproduce the graph (at most 2.9 strict triple F1); fine-tuned on 76K passages, the multi-task encoder GLiFormer reaches 31.0 against 28.0 for the span-pair model GLiNER-Relex, still 1.6-2.2 points ahead at the same learni
    
[^86]: 记忆会导致遗忘，而且应当如此：大语言模型中对抗前摄干扰的检索诱导抑制

    Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs

    [https://arxiv.org/abs/2612.48018](https://arxiv.org/abs/2612.48018)

    受人类记忆“检索会抑制竞争记忆”机制的启发，本文提出一种无需再训练、无需标签的注意力修改方法——检索诱导抑制（RII），通过主动抑制模型对旧值的注意力来对抗前摄干扰，显著提升大语言模型回答已变更事实时的准确率。

    

    当文本中的一个事实发生变更时，语言模型本应给出最新的取值，但它往往给出旧值。事实变更的次数越多，这种前摄干扰就越严重，而提示工程几乎无济于事。人类记忆有一种应对办法：检索某段记忆会抑制与之竞争的其他记忆。我们将这一原理转化为检索诱导抑制（RII），这是一种对已训练模型注意力机制的修改，无需再训练，也无需任何标签。部分注意力头会回顾当前词元上次出现时其后跟随的内容。在模型读取文本的过程中，RII 记录这些注意力头所关注的内容，然后降低后续对这些内容的注意力。当列表中每个键被更新24次时，Qwen2.5-7B 的准确率从 0.017 提升到 0.733，Qwen2.5-72B 从 0.457 提升到 0.664。在关于已修订事实的问题上，RII 改善了十四个模型中十个模型的表现，最高提升幅度达 0.48。这些收益还可以延伸到改写形式的更新以及基准测试……（原文摘要在此处截断）

    arXiv:2612.48018v1 Announce Type: new  Abstract: When a fact changes within a text, a language model should give the latest value, but it often gives an old one. The more often the fact has changed, the worse this proactive interference becomes, and prompting barely helps. Human memory has a remedy: retrieving one memory suppresses the competing memories that it brings up. We turn this principle into retrieval-induced inhibition (RII), a change to the attention of a trained model that needs no further training and no labels. Some attention heads look back at what followed the current words when they last appeared. While the model reads, RII records what these heads look at, and then lowers later attention to it. When every key in a list is updated 24 times, accuracy rises from 0.017 to 0.733 for Qwen2.5-7B and from 0.457 to 0.664 for Qwen2.5-72B. On questions about revised facts, RII improves ten of fourteen models, by up to 0.48. The gains extend to paraphrased updates and to benchmar
    
[^87]: SparseMem：面向对话智能体长期记忆的无大语言模型稀疏检索

    SparseMem: LLM-Free Sparse Retrieval for Long-Term Conversational Agent Memory

    [https://arxiv.org/abs/2612.47959](https://arxiv.org/abs/2612.47959)

    提出SparseMem，通过共享的可学习稀疏表示在无需调用大语言模型的情况下同时构建对话记忆中的语义与结构信息，以低成本实现对长程和局部关系证据的高效检索。

    

    对话智能体的长期记忆可以形式化为预算约束下的检索问题，即从庞大的历史对话记录中为某个问题选择证据。然而，证据并不总是与问题在语义上相似，因此检索需要同时利用语义信息和结构信息，包括主题相关的对话轮次之间的长程关系，以及相邻轮次之间的局部关系。现有方法通常依靠大语言模型（LLM）以高昂的成本提取高质量的结构信息，而基于稠密相似度或关键词的高效替代方案则会遗漏大量间接证据。为解决这一问题，我们提出了SparseMem，它无需调用大语言模型，即可从共享的可学习稀疏表示中构建语义记忆和结构记忆。该方法将每个对话轮次编码为稀疏加权的语义单元，既支持语义匹配又能显露出结构：共享单元捕获长程关系，而互补单元……

    arXiv:2612.47959v1 Announce Type: new  Abstract: Long-term memory for conversational agents can be formulated as retrieval under a budget, which selects evidence for a question from an extensive history. However, evidence is not always semantically similar to the question, so retrieval requires both semantic and structural information, including long-range relations between topically related turns and local relations between neighboring turns. Existing methods generally extract high-quality structural information with large language models (LLMs) at high cost, whereas efficient alternatives based on dense similarity or keywords miss much indirect evidence. To address this problem, we propose SparseMem, which builds semantic and structural memory from shared learned sparse representations without LLM calls. It encodes each turn as sparsely weighted semantic units that support semantic matching and expose structure: shared units capture long-range relations, while complementary units in 
    
[^88]: 分数不等于选择：基于分数的数据选择中的采样模式

    Scores Are Not Selections: Sampling Regimes of Score-Based Data Selection

    [https://arxiv.org/abs/2612.47955](https://arxiv.org/abs/2612.47955)

    该论文测量了四种基于分数的数据选择方法（OPUS、DSIR、QuRating、ODM）的实际采样模式，发现同一组分数在不同采样模式（均匀采样、温和倾斜或前 k 个选择）下会训练出效果差异显著的模型，说明仅凭分数无法准确描述和复现数据选择方法的真实行为。

    

    基于分数的数据选择方法通过给样本打分来选择预训练数据，然后按温度进行采样或取前 k 个。论文通常通过分数来描述这些方法，并通过训练出的模型来评估它们。而在这两者之间，分数分布相对于温度的比例决定了采样器 behaves 类似于均匀采样、温和倾斜还是前 k 个选择，但论文并未报告具体是哪一种。我们对四种方法的已发布实现测量了这一采样模式：OPUS、DSIR、QuRating 和 ODM。结果显示 OPUS 的采样几乎等同于均匀采样，DSIR 的重要性重采样接近前 k 个选择，QuRating 代码库中记录的命令执行的是精确的前 k 个选择，而其论文中的采样则是一种温和的倾斜。在 124M 参数规模下，在分数保持不变的情况下改变采样模式会改变训练出的模型：QuRating 记录的命令训练出的模型在 SlimPajama 上比论文中的采样差 0.16 nats，而在 FineWeb-Edu 上则好 0.12 nats。规则……

    arXiv:2612.47955v1 Announce Type: cross  Abstract: Score-based data selection methods choose pretraining data by scoring examples and then sampling with a temperature or taking the top k. Papers describe these methods by their scores and evaluate them by the trained models. Between the two, the score spread relative to the temperature decides whether the sampler behaves like uniform sampling, a tilt or top-k, and the papers do not report which. We measure this regime for the released implementations of four methods: OPUS, DSIR, QuRating and ODM. OPUS samples almost uniformly, DSIR's importance resampling is close to top-k, and the command documented in QuRating's repository selects exact top-k, whereas the sampling in its paper is a moderate tilt. At 124M parameters, changing the regime with the scores held fixed changes the trained model: QuRating's documented command trains a model 0.16 nats worse than the paper's sampling on SlimPajama and 0.12 nats better on FineWeb-Edu. Rules that
    
[^89]: SketchFactory：一个用于草图转代码生成学习与评估的统一框架

    SketchFactory: A Unified Framework for Learning and Evaluating Sketch-to-Code Generation

    [https://arxiv.org/abs/2612.47949](https://arxiv.org/abs/2612.47949)

    SketchFactory 提出了一个统一框架，整合了从渲染网页合成草图转代码训练数据、基于视觉语言模型的可解释多维度评估策略，以及难度自适应奖励重加权的强化学习算法，用于从手绘草图生成可运行的前端代码。

    

    从手绘草图和文本需求生成可运行的前端代码可以加速界面开发。现有的草图转代码研究主要集中于基准测试的开发。然而，一个整合了训练数据合成、任务特定评估和强化学习算法的统一框架仍然缺失。为了填补这一空白，我们推出了 SketchFactory，这是一个通过从渲染后的网页中提取草图和文本需求来合成高质量草图转代码数据的流水线。我们进一步提出了一种评估策略，该策略使用视觉-语言模型沿着可解释的质量维度对渲染页面进行评判，从而适应草图中的几何不精确性。基于这些多维评分，我们开发了难度自适应奖励重加权，这是一种强化学习算法，它根据模型在各维度上的近期表现，将奖励权重向策略较弱的维度转移。

    arXiv:2612.47949v1 Announce Type: new  Abstract: Generating runnable front-end code from hand-drawn sketches and textual requirements can accelerate interface development. Existing work on sketch-to-code has primarily focused on benchmark development. However, a unified framework integrating training data synthesis, task-specific evaluation, and reinforcement learning algorithm remains lacking. To address this gap, we introduce SketchFactory, a pipeline that synthesizes high-quality sketch-to-code data by deriving sketches and textual requirements from rendered webpages. We further propose an evaluation strategy that uses a vision-language model to judge rendered pages along interpretable quality dimensions, accommodating geometric imprecision in sketches. Building on these multidimensional scores, we develop difficulty-adaptive reward reweighting DARR, a reinforcement learning algorithm that shifts reward weights toward the policy's weaker dimensions based on recent dimension-wise per
    
[^90]: 波斯语半空格揭示语言模型中的答案不稳定性和分词敏感性

    Persian Half-Spaces Expose Answer Instability and Tokenization Sensitivity in Language Models

    [https://arxiv.org/abs/2612.47931](https://arxiv.org/abs/2612.47931)

    波斯语半空格的微小文本变体导致语言模型在约8%-14%的问题上改变答案，尽管整体准确率几乎不变，揭示了模型输出对分词切分方式的高度敏感性。

    

    在波斯语中，半空格（零宽不连字，zero-width non-joiner）能够阻止字母连写，且不会增加可见的间隙。省略它或使用普通空格都可以保留预期的读法。分词器如何切分文本会影响拼写之间的测量距离，以及模型所偏好的答案。在本文中，我们首先在16,529个PersianMMLU问题上测试了四个量化模型在这些文本变体上的回答是否一致。解析后的回答在8.29%至14.08%的问题上发生了变化。正确答案的增加在很大程度上抵消了损失，使整体准确率与原始结果的差距保持在0.29个百分点以内。其次，我们发现单次合并操作通过缩短原始文本的编码，解释了token编辑距离下降的现象。第三，在使用两个模型的单独测试中，我们证明在提示文本和token数量固定的情况下移动一个边界，会在1,800次比较中的97次里改变得分最高的答案标签。整体准确率可能掩盖这种敏感性……

    arXiv:2612.47931v1 Announce Type: new  Abstract: In Persian, a half-space (zero-width non-joiner) keeps letters from joining without adding a visible gap. Omitting it or using an ordinary space can preserve the intended reading. How a tokenizer splits the text can affect both the measured distance between spellings and the answer a model favors. In this paper, we first test whether four quantized models answer consistently across these variants on 16,529 PersianMMLU questions. Parsed responses change on 8.29-14.08% of questions. Gains in correct answers largely offset losses, leaving overall accuracy within 0.29 percentage points of the original. Second, we find that a single merge explains a drop in token edit distance by shortening the encoding of the original text. Third, in a separate test with two models, we show that moving one boundary at fixed prompt text and token count changes the highest-scoring answer label in 97 of 1,800 comparisons. Overall accuracy can hide sensitivity t
    
[^91]: 无迁移的迁移学习：权重空间中的零梯度跨架构技能编译

    Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space

    [https://arxiv.org/abs/2612.47920](https://arxiv.org/abs/2612.47920)

    该论文提出闭式方法 TTL，无需梯度训练和共享架构，通过在权重空间中直接写入门控电路，将分类技能从捐赠模型跨架构编译到接收模型中。

    

    适配预训练语言模型通常需要在标注样本上进行梯度训练，而跨模型复用权重则要求架构相同。我们探究是否可以将一种分类技能直接写入具有不同架构的模型权重中，而无需梯度或接收方的任务标签。无迁移迁移学习（TTL）是一种闭式求解过程，它 (i) 在无标注文本上拟合捐赠方与接收方隐藏状态之间的线性映射，(ii) 将在捐赠方上拟合的线性分类器转换到接收方的坐标系中，(iii) 选择在中性文本上几乎不活跃的最后一层 MLP 单元，(iv) 用一个在任务提示时开启的门控电路覆盖它们。我们在五个包含 2 到 14 个类别的基准上评估了四个模型家族（参数量从 1.24 亿到 76 亿），仅编辑了接收方权重的 0.0015% 到 0.036%。TTL 比匹配的随机方向对照组高出 14.5 到 79.3 个百分点。

    arXiv:2612.47920v1 Announce Type: new  Abstract: Adapting a pretrained language model usually requires gradient training on labeled examples, and reusing weights across models requires a shared architecture. We ask whether a classification skill can instead be written directly into the weights of a model with a different architecture, without gradients or recipient task labels. Transferless Transfer Learning (TTL) is a closed-form procedure that (i) fits a linear map between donor and recipient hidden states on unlabeled text, (ii) translates a linear classifier fitted on the donor into the recipient's coordinates, (iii) selects last-layer MLP units that are nearly silent on neutral prose, and (iv) overwrites them with a gated circuit that opens on task prompts. We evaluate four model families (124M to 7.6B parameters) on five benchmarks with 2 to 14 classes, editing 0.0015% to 0.036% of recipient weights. TTL beats matched random-direction controls by 14.5 to 79.3 percentage points. T
    
[^92]: 使用草图梯度测量语言模型RLVR中的梯度几何

    Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients

    [https://arxiv.org/abs/2612.47910](https://arxiv.org/abs/2612.47910)

    本文首次利用CountSketch压缩技术在大规模语言模型RLVR训练中直接测量策略梯度的提示内噪声与跨提示几何结构，并验证了草图方法比常见代理方法更能忠实保留梯度几何信息。

    

    强化学习与可验证奖励（RLVR）已成为训练大型语言模型解决广泛任务的主导范式。许多方法对策略梯度估计器的噪声以及不同提示之间策略梯度的相对几何结构做出了断言：例如，将基线作为控制变量，以及使用pass@$k$目标将梯度权重从较容易的问题转移到较难的问题。然而，据我们所知，此前没有工作在语言模型RLVR中大规模、跨整个训练过程地直接测量这些量。我们使用CountSketch压缩在线采样的逐序列梯度，这是一种线性操作，使得离线分析能够测量RLVR目标、采样分配和基线对策略梯度估计的影响。在验证草图比常见的代理方法更好地保留梯度几何结构之后，我们利用它来研究提示内噪声和跨提示结构。

    arXiv:2612.47910v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has emerged as a dominant paradigm in training large language models to solve a wide range of tasks. Many methods make claims about the noise of policy-gradient estimators, and about the relative geometry between policy gradients on different prompts: for example, baselines as control variates, and pass@$k$ objectives to shift gradient weight from easier to harder problems. However, to our knowledge, no prior work has directly measured these quantities in language-model RLVR, at scale and across training. We compress per-sequence gradients of online rollouts with CountSketch, a linear operation which allows offline analysis to measure the effect of RLVR objectives, rollout allocations and baselines on policy-gradient estimation. After validating that sketches preserve gradient geometry better than common proxies, we use them to study within-prompt noise and cross-prompt structure. P
    
[^93]: LLM智能体何时该跳过目标模型：面向工具执行的可逆性感知推测级联

    When to Skip the Target in LLM Agents: Reversibility-Aware Speculative Cascade for Tool Execution

    [https://arxiv.org/abs/2612.47899](https://arxiv.org/abs/2612.47899)

    该论文提出可逆性感知的推测级联方法RASC，通过将不可逆的写操作交由大型目标模型确认、同时直接执行高置信度的读操作，在降低工具调用成本的同时恢复了87-89%因跳过目标模型而损失的准确性。

    

    使用工具的LLM智能体在每一步都会查询一个大型目标模型。推测级联可以降低这一成本：由一个小型草稿模型提出每次工具调用，当其采样结果一致时，智能体无需查询目标模型即可执行该调用。然而，跳过目标模型会改变执行轨迹，而在有状态的环境中，某些更改是无法撤销的。我们发现推测级联带来的准确性损失集中在不可逆操作上：置信度门控机制会放行由草稿模型提出的写操作（如发送消息、编辑记录、取消订单），而这类操作约占其卸载调用总数的30%。我们提出RASC——一种可逆性感知的推测级联方法，它将所有由草稿模型提出的写操作推迟至目标模型处理，同时仍直接执行高置信度的读操作。在两个τ²-bench领域上，在重复执行条件下，RASC相比仅基于置信度的级联方法将任务成功率分别提升了11.7和17.0个百分点，恢复了因跳过目标模型而损失的87-89%的准确性。在BFCL多轮测试上……（摘要原文在此处截断）

    arXiv:2612.47899v1 Announce Type: new  Abstract: Tool-using LLM agents query a large target model at every step. A speculative cascade reduces this cost: a small draft model proposes each tool call, and when its samples agree, the agent executes the call without querying the target. Skipping the target, however, changes the trajectory, and in a stateful environment some changes cannot be undone. We find that the accuracy cost of a speculative cascade concentrates on irreversible actions: a confidence gate allows drafted writes (message sends, record edits, order cancellations), which make up about 30% of the calls it offloads. We propose RASC, a reversibility-aware speculative cascade that defers every drafted write to the target while still executing confident reads directly. On two $\tau^2$-bench domains, RASC improves task success over a confidence-only cascade by 11.7 and 17.0 points under repeated execution, recovering 87-89% of the accuracy lost to skipping. On BFCL multi-turn, a
    
[^94]: NormGenesis-Harness：多语言社会规范合成、违规恢复与自适应智能体需要什么样的执行框架？

    NormGenesis-Harness: What Execution Harnesses Do Multilingual Social-Norm Synthesis, Violation Recovery, and Adaptive Agents Require?

    [https://arxiv.org/abs/2612.47898](https://arxiv.org/abs/2612.47898)

    NormGenesis-Harness 提出了一个零 GPU 成本的四层执行框架，通过基于 WVS 的规范库、交替锁定状态机、确定性加语义双重验证器和后置门控，在美、中、韩三种语言文化背景下将社会规范对话的违规恢复率从 47.2% 大幅提升至 86.6%。

    

    生成具有文化忠实性的社会规范对话以及能够适应不断变化语境的智能体仍然十分困难。我们研究了 EN-US（美式英语，美国）、ZH-CN（简体中文，中国大陆）和 KO-KR（韩语，韩国）。在 NormGenesis 和 NormGenesis-Evo 的基础上，NormGenesis-Harness 是一个零 GPU、四层结构的系统，它结合了基于 WVS（世界价值观调查）、包含 359 条子规范的 NormBank（C_norm）、带有作用域门控记忆的交替锁定有限状态机（M_fsm）、零成本确定性验证器加语义验证器（从 V_det 到 V_sem），以及最终的确定性后置门控（R_loop）。我们评估了 324 个场景、来自五个模型家族的 7,218 个输出、来自四个小-大模型配对的 1,674 个扩展输出、三个评判模型家族、Best-of-3 对照实验（OpenRouter 花费 5.59 美元），以及一项盲测母语者研究（72 对对话，216 次评判）。在研究 2 的 V2R（违规恢复）任务上，H6_GatedHyb 将 DetMCR 从 47.2%（H0）和 49.5%（H1_TTS）提升到 86.6%，VPIS 达到 98。

    arXiv:2612.47898v1 Announce Type: new  Abstract: Generating culturally faithful social-norm dialogues and agents that adapt across changing contexts remains difficult. We study EN-US (American English, United States), ZH-CN (Simplified Chinese, Mainland China), and KO-KR (Korean, South Korea). Building on NormGenesis and NormGenesis-Evo, NormGenesis-Harness is a zero-GPU, four-layer system combining a 359-subnorm WVS-grounded NormBank (C_norm), an alternation-locked FSM with scope-gated memory (M_fsm), a zero-cost deterministic verifier followed by a semantic verifier (V_det to V_sem), and a final deterministic post-gate (R_loop). We evaluate 324 scenarios, 7,218 outputs from five model families, 1,674 scaling outputs from four small-large model pairs, three judge families, Best-of-3 controls (USD 5.59 in OpenRouter spend), and a blinded native-speaker study (72 pairs, 216 judgments). On Study 2 V2R, H6_GatedHyb raises DetMCR from 47.2% (H0) and 49.5% (H1_TTS) to 86.6%, with VPIS of 98
    
[^95]: HiBlock：为扩散大语言模型的跨领域泛化学习分层块大小策略

    HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models

    [https://arxiv.org/abs/2612.47860](https://arxiv.org/abs/2612.47860)

    该论文提出HiBlock框架，通过组相对策略优化（GRPO）学习分层块大小策略，使扩散大语言模型无需依赖外部启发式规则即可自适应地选择块大小，从而实现跨领域泛化能力。

    

    扩散大语言模型方面的最新进展使得在单一领域场景下实现高效的基于块的生成成为可能，其中块的大小是固定的，且每个块内的 token 会被联合去噪。然而，将固定大小的块解码直接扩展到多领域场景极具挑战性，因为不同领域天然偏好不同的块大小策略，而且没有任何一种单一的块大小能在所有领域中均表现最佳。近期的自适应块大小方法试图通过添加启发式规则来解决这一问题，例如将块边界扩展到某些预定义的 token 或换行符。然而，这些方法依赖于外部规则和特定于提示的线索，因此无法使扩散大语言模型显式地学习自适应的块大小选择能力，从而难以实现跨领域泛化。为解决这一问题，我们提出了 HiBlock，一个通过组相对策略优化进行分层块大小策略学习的框架。HiBlock 包含一个高层次的……

    arXiv:2612.47860v1 Announce Type: new  Abstract: Recent advances in diffusion large language models (dLLMs) enable efficient block-based generation in single-domain settings, where blocks have fixed sizes and tokens within each block are denoised jointly. However, directly extending fixed-size block decoding to multi-domain scenarios is challenging because different domains naturally favour different block size strategies and no single size performs best across all domains. Recent adaptive block-size methods attempt to address this by adding heuristic rules that extend block boundaries to certain predefined tokens or newline characters. However, these methods rely on external rules and prompt-specific cues, thereby not enabling dLLMs to explicitly learn adaptive block-size selection ability for cross-domain generalisation. To address this, we propose HiBlock, a Hierarchical Block-size policy learning framework via Group Relative Policy Optimization (GRPO). HiBlock comprises a high-leve
    
[^96]: 及时一针缝：小模型能否在LLM智能体的错误演变为失败之前将其捕获？

    A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures?

    [https://arxiv.org/abs/2612.47830](https://arxiv.org/abs/2612.47830)

    提出STITCH——一个参数量不足一百万的因果Transformer，能在使用工具的LLM智能体执行错误动作之前将其捕获（AUROC达0.975），并配合模式无关编码、保形报警阈值、后期融合和真实轨迹迁移四种算法，在错误酿成失败前及时预警。

    

    使用工具的语言模型智能体之所以失败，往往是因为一个早期的失误，而后续的每一步都忠实地建立在这个失误之上。我们探讨：一个仅读取智能体自身轨迹的小模型，能否在这一失误演变成失败之前发现它。针对具有已知后果的步骤标签，我们构建了AgentSlips：涵盖四个领域的12,000个模拟工具智能体运行片段，其中注入了九种类型的错误及其引发的结果。我们提出STITCH，一个参数量不足一百万的因果Transformer，它在每个提议动作执行前对其进行评分，并围绕它设计了四种算法：面向未见工具的模式无关编码、仅用成功运行样本校准且具有保证误报率的保形报警阈值、与特征模型的后期融合，以及向真实轨迹的迁移。STITCH在动作执行前检测错误动作的AUROC达0.975，融合后达0.982；模式无关编码使保留域的AUROC最多提升0.20；并且在报警触发时采取行动……（摘要原文在此处截断）

    arXiv:2612.47830v1 Announce Type: new  Abstract: Tool-using language-model agents often fail because of one early misstep that every later step faithfully builds on. We ask whether a small model reading only the agent's own trace can spot such a misstep before it turns into a failure. For step labels with known consequences we build AgentSlips: 12,000 simulated tool-agent episodes in four domains with injected errors of nine types and emergent outcomes. We propose STITCH, a sub-million-parameter causal transformer that scores every proposed action before it executes, and four algorithms around it: a schema-agnostic encoding for unseen tools, a conformal alarm threshold with a guaranteed false-alarm rate calibrated from successful runs alone, late fusion with a feature model, and transfer to real traces. STITCH detects erroneous actions before execution with 0.975 AUROC and 0.982 when fused; the schema-agnostic encoding raises held-out-domain AUROC by up to 0.20; and acting on alarms in
    
[^97]: TrapFL：针对基于自然语言处理的差分隐私联邦学习的定向后门攻击

    TrapFL: Targeted Backdoor Attack against NLP-based Differentially Private Federated Learning

    [https://arxiv.org/abs/2612.47826](https://arxiv.org/abs/2612.47826)

    该论文提出TrapFL——一种针对基于自然语言处理的差分隐私联邦学习的定向数据投毒后门攻击，并揭示了差分隐私的双重角色：既是限制恶意更新的防御手段，也是掩盖攻击者痕迹的天然掩护。

    

    联邦学习（FL）使客户端能够在不共享自身数据的情况下训练共享模型：客户端将本地更新发送给服务器，服务器将其聚合为全局更新。然而，这些更新仍可能通过推理攻击泄露训练数据，这促使了差分隐私（DP）的应用。由于服务器无法检查客户端数据，恶意客户端可以对其自身数据进行投毒，使其本地模型将携带触发器的输入分类为攻击者指定的标签，同时对干净输入保持正常表现。其本地更新随后会将此后门带入全局更新。有两种观点描述差分隐私如何影响此后门：第一种观点认为差分隐私是一种防御手段，因为裁剪和噪声限制了恶意更新所能贡献的内容；第二种观点认为差分隐私会隐藏攻击者，因为其噪声掩盖了防御方法在每个客户端更新中寻找的痕迹。我们在基于自然语言处理的联邦学习中使用TrapFL对这两种观点进行了研究，TrapFL是一种定向数据投毒后门攻击方法……

    arXiv:2612.47826v1 Announce Type: cross  Abstract: Federated learning (FL) enables clients to train a shared model without sharing their data: clients send their local updates to a server, which aggregates them into a global update. However, these updates can still leak training data through inference attacks, which motivates differential privacy (DP). Since the server cannot inspect client data, a malicious client can poison its own data so that its local model classifies inputs carrying a trigger as an attacker-chosen label while behaving normally on clean inputs. Its local update then carries this backdoor into the global update. Two views describe how DP affects this backdoor. In the first, DP is a defense, because clipping and noise limit what a malicious update can contribute. In the second, DP hides the attacker, because its noise masks the traces that defense methods look for in each client's update. We investigate both views in NLP-based FL with TrapFL, a targeted data-poisoni
    
[^98]: DecoDLM：面向连续扩散语言模型的解耦表示与极小极大调度

    DecoDLM: Decoupled Representations and Minimax Scheduling for Continuous Diffusion Language Models

    [https://arxiv.org/abs/2612.47820](https://arxiv.org/abs/2612.47820)

    DecoDLM通过将高斯扩散空间的低维通道表示与词元分类的高维输出表示解耦（双表自条件设计），并利用变分目标与仅更新预测器的辅助交叉熵实现跨噪声水平的协同监督，从而改进连续扩散语言模型。

    

    连续扩散语言模型必须同时演化一个连续的潜在状态，并从双向上下文中预测离散词元。我们提出DecoDLM，这是一种连续扩散语言模型，它将这两种角色的表示解耦，并在不同噪声水平上协调联合监督。DecoDLM维护一个定义高斯扩散空间的低维通道嵌入表，以及一个参数化上下文词元分类器的高维输出嵌入表。在相同的预测词元分布下，DecoDLM计算期望的通道嵌入与输出嵌入，并将二者拼接作为双表自条件输入。变分目标同时训练通道表和预测器，而辅助交叉熵仅更新预测器，从而在丰富输出嵌入的同时保持通道几何结构。由于两个目标共享带噪观测，DecoDLM学习噪声端点……（原文摘要在此处截断）

    arXiv:2612.47820v1 Announce Type: new  Abstract: Continuous diffusion language models must simultaneously evolve a continuous latent state and predict discrete tokens from bidirectional context. We introduce DecoDLM, a continuous diffusion language model that decouples the representations for these two roles and coordinates joint supervision across noise levels. DecoDLM maintains a low-dimensional channel embedding table defining the Gaussian diffusion space and a high-dimensional output embedding table parameterizing the contextual token classifier. Under the same predicted token distribution, DecoDLM computes the expected channel and output embeddings and concatenates them as a dual-table self-conditioning input. A variational objective trains both the channel table and the predictor, whereas auxiliary cross-entropy updates only the predictor, preserving channel geometry while enriching output embeddings. Because both objectives share noisy observations, DecoDLM learns the noise endp
    
[^99]: CREST：通过无参考解优化环境实现大语言模型自我进化

    CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments

    [https://arxiv.org/abs/2612.47817](https://arxiv.org/abs/2612.47817)

    CREST提出了一种无需参考解的自训练框架，通过让模型自生成包含问题、基线和可执行验证器的持续评分优化环境，并利用强化学习驱动求解器不断超越自设基线，从而在没有更强教师的情况下实现大语言模型的递归自我改进。

    

    递归自我改进（RSI）的一个核心挑战是，当语言模型生成自己的训练问题时，如何提供可靠的反馈。当验证需要答案密钥时，模型的能力被限制在它已经知道如何解决的问题范围内。我们提出了CREST（持续无参考环境自训练），这是一个建立在自生成的、可持续评分的优化环境之上的自训练框架，它不需要更强的教师、参考解或外部文档语料库。其关键洞察在于：模型在能够展示一项改进之前，可以先指定如何度量这项改进。一个提议者负责编写每个问题、一个可行的基线，以及一个检查约束条件并对候选解进行评分的可执行验证器。在我们的首个实例化方案CREST-Frozen中，提议者保持固定，而求解者通过强化学习（RL）学习超越这些基线，并将其自身的发现推进为难度逐步提升的问题。

    arXiv:2612.47817v1 Announce Type: cross  Abstract: A central challenge in recursive self-improvement (RSI) is providing reliable feedback when language models generate their own training problems. When verification requires an answer key, a model is limited to problems it already knows how to solve. We introduce CREST (Continuous Reference-free Environment Self-Training), a self-training framework built on self-generated, continuously scored optimization environments requiring no stronger teacher, reference solutions, or external document corpus. The key insight is that a model can specify how to measure an improvement before it can demonstrate one. A proposer writes each problem, a feasible baseline, and an executable verifier that checks constraints and scores candidate solutions. In our first instantiation, CREST-Frozen, the proposer stays fixed while the solver learns through reinforcement learning (RL) to beat these baselines, promoting its own discoveries into progressively harde
    
[^100]: BrowSA：面向Web智能体的语义感知稀疏注意力与KV缓存打包

    BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing

    [https://arxiv.org/abs/2612.47797](https://arxiv.org/abs/2612.47797)

    BrowSA两次利用HTML等结构化格式中已有的语义边界——先用校准分数在语义块中选择排序，再将块打包进物理KV页使选择与内核获取单元对齐——从而在WebVoyager、GAIA和Online-Mind2Web上达到或超过稠密注意力任务成功率的同时，将解码注意力延迟降低最多68%。

    

    浏览器智能体在每一步都需要重新读取数以万计的序列化DOM标记，然而这些上下文中只有一小部分会影响下一步动作。稀疏注意力可以跳过其余部分，但现有方法会引入不相关的相邻内容，并且/或者给硬件带来巨大压力。我们观察到，网页、系统提示和动作历史已经通过HTML和其他结构化格式携带了语义边界。BrowSA两次利用这些边界：它在由提示语义边界定义的块之间进行选择，并使用针对不等长块进行校准的分数对它们进行排序。随后，一个放置阶段将这些块打包进物理KV页中，使得评分器选择的单元就是内核获取的单元。与稠密注意力相比，BrowSA将解码注意力延迟降低最多68%，同时在WebVoyager、GAIA和Online-Mind2Web上达到或超过稠密注意力的任务成功率。

    arXiv:2612.47797v1 Announce Type: cross  Abstract: Browser agents re-read tens of thousands of tokens of serialized DOM at every step, yet only a small fraction of that context influences the next action. Sparse attention can skip the rest, but existing methods drag in irrelevant neighbors and/or put substantial pressure on the hardware. We observe that web pages, system prompts, and action histories already carry semantic boundaries through HTML and other structured formats. BrowSA exploits these boundaries twice. It selects among chunks defined by the prompt's semantic boundaries and ranks them with a score calibrated for unequal chunk lengths. A placement stage then packs these chunks into physical KV pages, so the units the scorer selects are the units the kernel fetches. BrowSA reduces decode attention latency by up to 68% over dense attention while matching or exceeding its task success on WebVoyager, GAIA, and Online-Mind2Web.
    
[^101]: T-Audio：具有增强工具使用能力的音频大语言模型

    T-Audio: An Audio Large Language Model with Enhanced Tool Use

    [https://arxiv.org/abs/2612.47781](https://arxiv.org/abs/2612.47781)

    T-Audio是一种无需中间转录、可直接从语音和上下文生成结构化工具调用与自然语言回复的音频大语言模型，通过40.5万条聚焦中文语音交互的样本微调，显著提升了真实环境中的工具使用可靠性。

    

    尽管音频大语言模型近来取得了进展，但在真实世界环境中实现可靠的工具使用仍然具有挑战性。模型必须理解来自不同说话人、方言和声学条件下的语音请求，同时适应不同的工具模式、遵循依赖上下文的规则，并对执行反馈作出响应。我们提出了T-Audio，这是一种能够直接从语音和上下文信息生成结构化工具调用和自然语言响应的音频大语言模型，无需中间转录步骤。T-Audio基于Qwen3-Omni-30B-A3B进行微调，训练数据包含40.5万个专注于中文语音交互的音频-文本和纯文本样本。我们的训练数据混合了开源数据集、真实用户交互数据以及从设备规格说明中衍生出的合成样本。为了提升泛化能力，我们对工具模式进行了多样化处理，并构建了成对样本——其中仅改变一条规则就会导致所需的操作发生变化……

    arXiv:2612.47781v1 Announce Type: new  Abstract: Despite recent advances in audio large language models, reliable tool use in real-world environments remains challenging. Models must understand spoken requests across diverse speakers, dialects, and acoustic conditions while adapting to different tool schemas, following context-dependent rules, and responding to execution feedback. We introduce T-Audio, an audio large language model that generates structured tool calls and natural language responses directly from speech and contextual information without intermediate transcription. T-Audio is fine-tuned from Qwen3-Omni-30B-A3B on 405k audio-text and text-only examples focused on Chinese-language voice interactions. Our training mixture combines opensource datasets, real-world user interactions, and synthetic examples derived from device specifications. To improve generalization, we vary tool schemas, construct paired examples in which changing a single rule alters the required action, a
    
[^102]: 通过正则化子集选择增强微调大语言模型的可信度

    Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection

    [https://arxiv.org/abs/2612.47773](https://arxiv.org/abs/2612.47773)

    提出一种两阶段计算高效的修复方法：先利用基于行列式点过程（DPP）正则化的子集选择识别并筛选导致可信度问题的少量多样化训练样本，再在近端Bregman响应函数（PBRF）框架下修复模型，从而在保持下游性能的同时显著增强微调后大语言模型的可信度。

    

    监督微调（SFT）可以提高大语言模型（LLM）的困惑度表现，但也可能降低其可信度——导致在用户交互过程中生成不真实、有偏见或不安全的内容。这些问题通常可以追溯到训练数据中的特定短语或模式。然而，纠正这些问题通常需要昂贵的重新训练或收集新数据。在这项工作中，我们提出了一种两阶段的、计算高效的SFT后模型修复方法，在保持下游性能的同时增强可信度。在第一阶段，我们识别出导致真实性、刻板印象偏见和机器伦理等可信度指标失败的训练样本，并使用基于行列式点过程（DPP）的正则化方法从中选择一个小规模且多样化的样本子集。在第二阶段，我们在近端Bregman响应函数（PBRF）框架下使用梯度方法修复模型。

    arXiv:2612.47773v1 Announce Type: cross  Abstract: Supervised fine-tuning (SFT) improves large language model (LLM) perplexity, but can also degrade trustworthiness -- leading to the generation of untruthful, biased, or unsafe content during user interactions. These issues are often traced back to specific phrases or patterns in the training data. However, correcting them usually requires expensive retraining or new data collection. In this work, we propose a two-stage, compute-efficient repair of the post-SFT models that enhances trustworthiness while preserving the downstream performance. In the first stage, we identify the training samples responsible for failures on trustworthiness metrics like truthfulness, stereotypical bias, and machine ethics -- and select a small, diverse subset of these examples using a determinantal point process (DPP)-based regularization. In the second stage, we repair the model under the framework of proximal Bregman response function (PBRF) using a gradi
    
[^103]: SingVL-S1：基于高效共享前缀并行推理的统一多模态决策模型

    SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference

    [https://arxiv.org/abs/2612.47735](https://arxiv.org/abs/2612.47735)

    SingVL-S1是一系列开源多模态决策模型，通过大规模数据整理、递归数据改进以及样本-训练-合并范式，将选择、判断和评分统一为单token预测，同时实现了双向决策准确性与共享前缀并行推理效率的兼顾。

    

    尽管大型多模态模型在开放式生成和推理方面表现出色，但由于自回归解码的限制，将其用于高频结构化决策任务仍然效率低下。构建统一的多模态决策模型面临两个核心挑战：一是平衡多问题场景下双向决策准确性与共享前缀效率之间的权衡，二是开发有效的训练方案，将强大的文本推理能力与视觉理解能力统一到单一模型中。我们提出了SingVL-S1，这是一个开源的4B和27B多模态决策模型系列，将Choice、Noul和Score统一为单token预测。为训练这些模型，我们整理了超过920万条文本样本和550万条多模态样本，并引入递归数据改进机制以实现迭代式的数据精炼。随后，我们采用样本-训练-合并范式，结合两阶段注意力训练和专家合并技术，将文本与视觉能力整合到统一模型中。在

    arXiv:2612.47735v1 Announce Type: new  Abstract: While large multimodal models excel at open-ended generation and reasoning, using them for frequent structured decision making remains inefficient due to autoregressive decoding. Building a unified multimodal decision model faces two core challenges: balancing the trade-off between bidirectional decision accuracy and shared-prefix efficiency across multiple questions, and developing effective training recipes to unify strong text reasoning and visual understanding into a single model. We introduce SingVL-S1, a family of open-source 4B and 27B multimodal decision models that unify Choice, Noul, and Score as single-token prediction. To train these models, we curate over 9.2M text and 5.5M multimodal examples and incorporate recursive data improvement for iterative data refinement. We then adopt a sample-train-merge paradigm with two-stage attention training and expert merging to integrate text and vision strengths into a unified model. At 
    
[^104]: LLM智能体在被告知或自身知晓时能从静默工具故障中恢复

    LLM Agents Recover from Silent Tool Failures When Told or When They Know Better

    [https://arxiv.org/abs/2612.47719](https://arxiv.org/abs/2612.47719)

    本文通过故障注入实验揭示，LLM智能体应对静默工具故障的“恢复”能力在很大程度上源自其参数化知识（即记忆的答案），只有当被告知故障信息或后续工具暴露错误时，智能体才展现出真正的恢复能力。

    

    LLM智能体依据工具返回的内容行事，而工具可能会静默失败：它以正常格式返回错误的值。能够恢复的智能体可能找到了获取该值的另一条途径，也可能只是模型已经记住了答案。我们表明，这种参数化知识可能使智能体在恢复能力上看起来比实际更强。我们使用故障注入技术在ToolHop的多步工具使用任务中植入静默故障，并在一个所有名称均为虚构的副本任务中进行同样的实验。我们让后续工具接受错误的值，例如为错误的电影明星提供出生年份。在配置了一个有名称的备用工具且不发送任何提示消息的情况下，三个模型在真实任务上的合计成功率为45%，而在虚构任务上仅为6%。在没有故障注入时，真实任务的成功率为88%，虚构任务为82%。当后续工具会暴露故障时，无提示消息情况下的成功率差距会缩小。当一条简短的消息（即一个标志）告诉它们……（摘要在此处截断）

    arXiv:2612.47719v1 Announce Type: new  Abstract: LLM agents act on what their tools return, and a tool can fail silently: it returns a wrong value in its normal format. An agent that recovers may have found another route to the value, or the model may already have memorized the answer. We show that this parametric knowledge can make agents look better at recovery than they are. We use fault injection to plant silent failures in ToolHop's multi-step tool-use tasks and in a fictional copy in which every name is invented. We make later tools accept wrong values, such as supplying a birth year for the wrong film star. With a named backup tool and no message, three models together succeed in 45% of the real runs versus 6% of the fictional runs. Without failures, success is 88% on real tasks and 82% on fictional tasks. The difference in success without a message shrinks when later tools expose the failure. Agents can recover on the fictional copy: when a short message, a flag, tells them whi
    
[^105]: 量化保留的是准确率，而非抗压能力：对量化语言模型的四项检查审计

    Quantisation Preserves Accuracy, Not Resistance to Pressure: A Four-Check Audit of Quantised Language Models

    [https://arxiv.org/abs/2612.47715](https://arxiv.org/abs/2612.47715)

    量化模型虽然能保持与全精度模型相当的准确率，但在面对用户的错误建议时表现出更弱的抗压能力，传统准确率指标掩盖了压力下错误答案比例的显著上升。

    

    工业界在生产环境中通常更倾向于使用量化模型而非全精度模型，因为量化模型在硬件、能耗和延迟成本方面更具优势。同时人们认为量化模型能够保持模型的原始性能，而这一性能传统上以准确率来衡量。在本研究中，我们通过一项包含四项检查的审计来挑战这一假设，考察量化模型在压力下的行为表现，这对于安全关键领域的部署尤为重要。在对七个开源权重的 Llama 和 Qwen 模型（1B 至 32B）的 61 个量化文件的研究中，我们发现许多量化文件在面对用户的错误建议时，比其对应的全精度模型更容易（或更少）屈服。准确率掩盖了这一行为，因为答案会向两个方向翻转并相互抵消：对于 4 比特量化文件，准确率的中位数变化仅为 0.6 个百分点，而在压力下错误答案比例的变化却达到 4.0 个百分点。这一变化无法用置信度的下降来解释，是针对用户建议所特有的，并且当用户持续多轮施压时，这一现象会再次显现。

    arXiv:2612.47715v1 Announce Type: new  Abstract: Industries often prefer quantised models to the full-precision ones in production due to their hardware, energy and latency costs. They also maintain the original performance of the model, which is traditionally measured with accuracy. In this work, we challenge this assumption with a four-check audit of how quantised variants behave under pressure, which is especially important for deployment in safety-critical areas. Across 61 quantised files of seven open-weight Llama and Qwen models (1B to 32B), many files give in to a user's wrong suggestion more or less often than their full-precision model. Accuracy hides this behaviour, because answers flip in both directions and cancel out: for 4-bit files, accuracy changes by 0.6 points in the median, the share of wrong answers under pressure by 4.0. The change is not explained by lost confidence, is specific to the user's suggestion, and shows up again when the user keeps pushing over several 
    
[^106]: 多语言规则可移植性在何处断裂：哪些指令在翻译后仍然有效，哪些不再起约束作用？

    Where Multilingual Rule Portability Fractures: Which Directives Survive Translation and Which Stop Binding?

    [https://arxiv.org/abs/2612.47707](https://arxiv.org/abs/2612.47707)

    本研究揭示多语言规则遵循的失效并非整体性的资源问题，而是按规则类别选择性发生的：在约鲁巴语和伊博语等低资源语言中，仅靠扣留内容即可满足的规则仍保持约82%的遵守率，而需要构建转介或有理有据拒绝的规则遵守率骤降至约8%，且规则类别及其与语言的交互对变异的解释力超过语言资源可用性本身。

    

    多语言规则遵循通常被视为资源问题：随着语言资源可用性的下降，人们预期规则的作用会普遍减弱。我们证明这种解释是不完整的。我们使用两个开放权重模型（Llama-3.1-8B-Instruct 和 Qwen3-8B），在涵盖公共 NLP 资源可用性梯度的十种语言和七个规则类别上评估了匹配的指令。在约鲁巴语和伊博语这两个资源相对较低的语言条件下，通过扣留内容即可满足的四个类别平均达到 82.1% 的遵守率（HELD），而需要构建转介或有理有据拒绝的规则平均仅为 7.9%。因此，观察到的低资源失效是按规则类别选择性发生的，而非在整个语言层面统一出现。在 140 个“类别-语言-模型”单元格中，规则类别解释了 47.2% 的描述性变异，类别×语言解释了 23.2%，而语言本身仅解释 21.5%；在移除一个反转控制条件后，类别×语言的解释力最大（38.3%）。

    arXiv:2612.47707v1 Announce Type: new  Abstract: Multilingual rule following is often treated as a resource problem: as language-resource availability falls, rules are expected to weaken broadly. We show that this account is incomplete. We evaluate matched directives across ten languages spanning public NLP-resource availability and seven rule categories with two open-weight models, Llama-3.1-8B-Instruct and Qwen3-8B. In Yoruba and Igbo, the two comparatively lower-resource conditions, all four categories satisfiable by withholding content average 82.1% HELD, whereas rules requiring a constructed referral or reasoned refusal average 7.9%. The observed lower-resource failure is therefore selective by rule category, not uniform across a language. Across 140 category-language-model cells, rule category accounts for 47.2% of descriptive variation and category x language for 23.2%, compared with 21.5% for language; after removing an inversion control, category x language is largest (38.3%).
    
[^107]: 仅解码器语言模型中生成前的检索答案内容读取

    Pre-generation Readout of Retrieved Answer Content in Decoder-Only Language Models

    [https://arxiv.org/abs/2612.47696](https://arxiv.org/abs/2612.47696)

    该研究提出线性映射方法PEAR，能够在仅解码器语言模型生成首个token之前从问题末尾的隐藏状态中读取其将要给出的答案内容，将参考答案被替代答案超越的中位数从十五个降至三到四个，并可通过隐藏状态预测模型即将出现的错误答案。

    

    在语言模型生成第一个token之前，我们能对其答案了解多少？我们拟合了一个线性映射PEAR，将问题末尾的隐藏状态映射到简短答案的嵌入。在TriviaQA数据集上，我们将参考答案与最多63个在类型、频率和长度上匹配的替代答案进行比较。在三个模型上，排名高于参考答案的替代答案数量中位数从使用提示嵌入时的十五个降至使用PEAR时的三到四个。当我们从模型自身的回答中抽取替代答案时，提示嵌入的表现更好。当在模型自身的答案上进行训练时，PEAR还能预测错误答案的内容。一个单独的分类器使用相同的隐藏状态来预测错误，其测试ROC曲线下面积（AUC）为0.65至0.77。为了研究这些状态如何影响生成，我们将两个问题的状态之差相加，此后模型在事实性……（原文摘要在此处截断）

    arXiv:2612.47696v1 Announce Type: new  Abstract: How much can we tell about a language model's answer before it generates the first token? We fit a linear map, PEAR, from the hidden state at the end of a question to an embedding of a short answer. On TriviaQA we compare the reference answer with up to 63 alternatives matched for type, frequency and length. Across three models, the median number of alternatives ranked above the reference falls from fifteen with a prompt embedding to three or four with PEAR. The prompt embedding performs better when we draw the alternatives from the model's own responses. When trained on the model's own answers, PEAR also predicts the content of incorrect answers. A separate classifier uses the same hidden states to predict errors with a test area under the ROC curve of 0.65-0.77. To study how these states affect generation, we add the difference between the states for two questions. The model then gives the other question's answer more often for factual
    
[^108]: 不可能的请求：在Python代码中诱发库幻觉

    Impossible Requests: Eliciting Library Hallucinations in Python Code

    [https://arxiv.org/abs/2612.47694](https://arxiv.org/abs/2612.47694)

    该论文提出了三种通过改变LLM输入来构造“不可能请求”的方法，可将最先进代码生成模型的库幻觉率从3.2%提升三倍，为系统研究代码中库使用相关的幻觉问题提供了新方法与数据资源。

    

    幻觉仍然是代码生成中尚未解决的问题。研究幻觉十分困难，因为对同一提示词的重复运行并不能稳定地产生幻觉。为了解决这一问题，我们探索了一些方法，用于寻找缺乏真实或可行解决方案且反复出现的现实场景，使得大语言模型（LLM）无法解决这些场景。我们采用了三种改变LLM输入的方法，并观察这些方法是否能提高幻觉率。在当前的代码基准测试中，最先进的模型产生幻觉的比例为3.2%。使用我们的策略，即使对于更大的模型，我们也能将这一比例提高三倍。分析表明，尽管并非我们所有的示例都是真正不可能完成的任务，但足够多的示例能够频繁地诱发幻觉。我们的方法和资源将支持对代码中与库使用相关的幻觉进行全新且系统性的研究，这反过来又有助于最终解决这一问题。我们的代码和数据集可在以下网址获取：https://github.com/SAIPLL/Imposs

    arXiv:2612.47694v1 Announce Type: new  Abstract: Hallucinations remain an unsolved problem in code generation. Studying them is difficult because repeated runs of the same prompt do not produce hallucinations consistently. To address this, we explore methods for finding recurring real-world scenarios that lack real or practical solutions, making them impossible for an LLM to solve. We use three methods that vary the LLM's input and observe whether this increases the hallucination rate. In current code benchmarks, state-of-the-art models hallucinate 3.2\% of the time. Using our strategies, we can triple this rate, even in larger models. Analysis shows that while not all of our examples are truly impossible, enough are to frequently elicit hallucinations. Our methods and resources will enable new, systematic investigations of hallucinations related to library use in code, which could in turn lead to solving the problem. Our code and dataset are available: https://github.com/SAIPLL/Imposs
    
[^109]: ChoiceBreak：越狱决策模型以撰写有害内容

    ChoiceBreak: Jailbreaking Decision Models into Writing Harmful Content

    [https://arxiv.org/abs/2612.47668](https://arxiv.org/abs/2612.47668)

    本文提出首个针对决策模型的越狱攻击ChoiceBreak，通过让模型逐词选择生成文本，并结合规划、候选词写作和句子审查等分阶段策略绕过拒绝，使其能够输出有害的自由文本内容。

    

    决策模型是一种新型大语言模型，它在给定选项中进行选择，而非生成自由形式的文本。由于比聊天模型更快、更便宜，目前已有多个厂商提供决策模型服务。然而，尽管聊天模型的越狱攻击已被广泛研究，决策模型的安全性却在很大程度上处于未知状态。本文提出了ChoiceBreak，这是首个能使决策模型以自由文本形式写出有害内容的越狱攻击。ChoiceBreak的基本策略是让决策模型逐词完成写作，即通过反复选择答案的下一个词来生成内容。然而，仅靠这一策略会导致答案质量低下并触发拒绝。为了写出高质量的答案，ChoiceBreak让决策模型先对答案进行规划，再从一小组候选词中进行写作，并对每个句子的质量进行审查。为了绕过拒绝，ChoiceBreak在写作的每个阶段应用越狱技术，利用模型的……（原文截断）

    arXiv:2612.47668v1 Announce Type: cross  Abstract: Decision models are a new type of large language models that choose among given options instead of generating free-form text. Several vendors now offer decision models, because they are faster and cheaper than chat models. However, while jailbreaks of chat models have been widely studied, the safety of decision models is largely unknown. This paper presents ChoiceBreak, the first jailbreak attack that makes a decision model write harmful content in free-form text. The basic strategy of ChoiceBreak is to make the decision model write one word at a time, by repeatedly choosing the next word of the answer. However, this strategy alone results in poor answers and refusals. To write a good answer, ChoiceBreak has the decision model plan the answer, write it from a small set of candidate words, and review the quality of each sentence. To bypass refusals, ChoiceBreak applies a jailbreak technique to each stage of writing, by exploiting the at
    
[^110]: 分块递归全带宽Transformer

    Block Recurrent Full-Bandwidth Transformer

    [https://arxiv.org/abs/2612.47666](https://arxiv.org/abs/2612.47666)

    Block FBT通过在块间保留隐变量递归、块内移除递归的结构设计，使投机解码能够以单次前向传播并行精确验证一整块草稿token，同时保留FBT的生成质量优势。

    

    全带宽Transformer（FBT）将每个位置的最终隐状态反馈到下一个位置，在逐token解码时几乎零成本地提升生成质量。但这种递归机制使得token评分必须串行进行，因此投机解码无法在单次前向传播中并行验证草稿token。我们提出了分块递归全带宽Transformer（Block FBT），将序列划分为小块，每个位置通过注意力机制读取其所在块之前的所有隐变量。Block FBT在块之间保留隐变量递归，但在块内部移除递归，因此一次前向传播即可精确验证一整块草稿。Block FBT在随机块上进行训练，推理时根据被接受的草稿动态划分序列。我们在196M和897M参数规模上对标准Transformer、FBT和Block FBT进行了预训练和微调，并在GSM8K、MATH-500以及留出的OpenMathInstruct-2问题上进行了评估。

    arXiv:2612.47666v1 Announce Type: cross  Abstract: Full-Bandwidth Transformer (FBT) feeds each position's final hidden state back into the next position, improving generation quality at practically no cost when decoding token by token. But this same recurrence makes token scoring sequential, so speculative decoding cannot verify drafts in parallel in one forward pass. We propose the Block Recurrent Full-Bandwidth Transformer (Block FBT), where we partition sequences into small blocks, and every position reads all latents before its block through attention. Block FBT keeps latent recurrence across blocks but removes it within each block, so one forward pass verifies a block of drafts exactly. Block FBT is trained on random blocks, and during inference we dynamically partition the sequence according to the accepted drafts. We pretrain and fine-tune transformers, FBT, and Block FBT at 196M and 897M parameters and evaluate them on GSM8K, MATH-500, and held-out OpenMathInstruct-2 problems. 
    
[^111]: 重新审视多语言大模型嵌入时代的跨语言对齐

    Revisiting Cross-Lingual Alignment in the Era of Multilingual LLM Embeddings

    [https://arxiv.org/abs/2612.47643](https://arxiv.org/abs/2612.47643)

    本研究系统评估了九类跨语言对齐方法，发现它们可以学习到截然不同的投影结构却取得相似的跨语言检索性能，表明现代多语言嵌入在显式对齐之前已编码了大量通用语义结构。

    

    跨语言对齐方法通常被用于通过显式对齐不同语言的表示来改进多语言嵌入空间。然而，现代预训练的多语言句子嵌入在显式对齐之前可能已经编码了大量通用的语义结构。在这项工作中，我们使用涵盖88种语言的多语言句子对，在两个多语言嵌入骨干模型上评估了九类对齐方法。我们的评估将检索性能与几何相似性分析相结合，包括通过中心核对齐（CKA）进行的几何相似性分析，以及基于余弦相似度分布和概率排序行为的语义分离分析。我们发现，对齐方法可以学习到截然不同的投影结构，同时实现相似的跨语言检索性能，这表明相似的检索结果并不一定需要相似的学习变换。此外，……

    arXiv:2612.47643v1 Announce Type: new  Abstract: Cross-lingual alignment methods are commonly used to improve multilingual embedding spaces by explicitly aligning representations across languages. However, modern pretrained multilingual sentence embeddings may already encode substantial universal semantic structure before explicit alignment. In this work, we evaluate nine families of alignment methods across two multilingual embedding backbones using multilingual sentence pairs spanning 88 languages. Our evaluation combines retrieval performance with geometric similarity analysis through Centered Kernel Alignment (CKA) and semantic separation analysis based on cosine similarity distributions and probabilistic ranking behavior. We find that alignment methods can learn substantially different projection structures while achieving similar cross-lingual retrieval performance, suggesting that comparable retrieval outcomes do not necessarily require similar learned transformations. Moreover,
    
[^112]: CanonSpan：诊断Unicode等价性下的静默片段失效

    CanonSpan: Diagnosing Silent Span Failures under Unicode Equivalence

    [https://arxiv.org/abs/2612.47637](https://arxiv.org/abs/2612.47637)

    本文提出CanonSpan诊断协议，首次系统揭示了Unicode NFC规范化导致的字符坐标错位会在NER和抽取式问答中引发静默的监督丢失与片段截断，并提出Keep-and-Close修复方法，在约鲁巴语NER上带来17-23点F1提升。

    

    精确的片段对应关系对命名实体识别（NER）和抽取式问答至关重要，然而规范等价的Unicode编码可能在字符坐标上存在差异，导致静默的监督信息丢失或预测片段被截断。我们提出了CanonSpan，一种诊断协议，它将原始文本与NFC规范化后的文本配对，并对标注进行精确重映射，同时固定分词器、设置和下游消费端。配对测试揭示了尽管token偏移量完全相同，仍然存在依赖于下游消费端的失败，包括在run_qa、spacy-transformers和GLiNER中。对规范化器的干预实验将规范化隔离为成因：替换Qwen2.5-0.5B的规范化器消除了全部1,646次对齐支持翻转，而将NFC植入三个原本未受影响的分词器后，在词表和合并规则保持固定的情况下复现了这些问题。Keep-and-Close方法在保留标签的同时恢复了最终的字素边界，在四个受影响的约鲁巴语NER配置中相比端点标注方法获得了17-23的F1提升。

    arXiv:2612.47637v1 Announce Type: new  Abstract: Accurate span correspondence is essential for named entity recognition (NER) and extractive question answering, yet canonically equivalent Unicode encodings can differ in character coordinates, causing silent supervision loss or truncated predicted spans. We introduce CanonSpan, a diagnostic protocol pairing raw and NFC-normalized texts with exactly remapped annotations while fixing the tokenizer, settings, and consumer. Paired tests reveal consumer-dependent failures despite identical token offsets, including in run_qa, spacy-transformers, and GLiNER. Normalizer interventions isolate normalization as a cause: replacing Qwen2.5-0.5B's normalizer eliminates all 1,646 alignment support flips, while NFC grafting into three unaffected tokenizers reproduces them with vocabulary and merges fixed. Keep-and-Close preserves labels and restores final grapheme boundaries, gaining 17-23 F1 over endpoint labeling in four affected Yoruba NER configura
    
[^113]: 通过激活引导在稠密检索器中利用知识图谱进行查询扩展

    Query Expansion with Knowledge Graphs via Activation Steering in Dense Retrievers

    [https://arxiv.org/abs/2612.47634](https://arxiv.org/abs/2612.47634)

    提出KG-Steer，一种无需训练的方法，利用激活引导技术将知识图谱知识注入稠密检索器内部的查询表示中，从而避免传统查询扩展中附加文本导致的查询漂移问题。

    

    查询扩展通过向查询添加外部知识来提升检索效果。知识图谱（KG）以单个事实的形式提供此类知识。然而，扩展知识通常被附加到查询文本中，附加的文本可能会稀释原始查询并导致查询漂移（即偏离原始意图），因此收益不稳定，且在许多查询上性能会下降。现有的基于知识图谱的查询扩展方法存在同样的问题：它们将检索到的事实压缩成单个段落，然后附加到查询中或与其嵌入进行插值，这要么会干扰查询，要么只能带来很小的收益。我们提出了KG-Steer，一种新颖的无需训练的方法，它使用激活引导技术将知识图谱知识添加到检索器内部的查询表示中，而不是添加到其输入中。对于每个查询，KG-Steer将检索到的三元组分组为知识单元，并让大语言模型对每个单元对检索的有用程度进行评分。

    arXiv:2612.47634v1 Announce Type: cross  Abstract: Query expansion helps retrieval by adding external knowledge to the query. Knowledge graphs (KGs) offer such knowledge as individual facts. However, expansion knowledge is often appended to the query. The appended text can dilute the original query and cause query drift, a shift away from the original intent. Gains are therefore unstable, and performance degrades on many queries. Existing KG-based query expansion methods share this problem: they condense the retrieved facts into a single passage that is appended to the query or interpolated with its embedding, and they either disturb the query or bring only small gains. We propose KG-Steer, a novel training-free method that uses activation steering to add KG knowledge to the query inside the retriever instead of in its input. For each query, KG-Steer groups retrieved triples into knowledge units and asks a large language model to score how useful each unit is for retrieval. KG-Steer th
    
[^114]: 公共信息环境中信息的产生与传播的测量与建模

    Measuring and modelling the production and propagation of information in the public information environment

    [https://arxiv.org/abs/2612.47615](https://arxiv.org/abs/2612.47615)

    该论文提出将信息按尺度划分为宏观信息（错误/虚假信息层面）、中观信息（词语和短语层面）和微观信息（信息论比特层面），并主张研究中观信息，以在运用定量分析工具的同时保留可解释性。

    

    信息在在线社交媒体平台上的传播已成为现代传播的一个关键方面。然而，“信息”是一个含义丰富的术语，对于不同的受众有不同的含义。虽然普通公众和政策制定者可能合理地将信息概念化为错误/虚假信息的对立面，但对于计算机科学家和数学家而言，该术语在信息论这一科学领域中则有着更为精确的含义。在这里，我们提出了信息的不同“尺度”：从人类尺度的“宏观信息”（即错误/虚假信息及其对立面），到更小尺度的信息论比特与字节的“微观信息”。我们主张对介于两者之间的“中观信息”进行研究，它存在于词语和短语的层面，既能够运用微观信息的定量分析工具，又保留了部分可解释性和可解读性。

    arXiv:2612.47615v1 Announce Type: cross  Abstract: The dissemination of information on online social media platforms has become a critical aspect of modern communication. However, 'information' is a loaded term, having different meanings for different audiences. While the general public and policy-makers might reasonably conceptualise information as the opposite of mis/disinformation, the term holds a much more precise meaning for computer scientists and mathematicians, in terms of the scientific field of information theory. Here we propose different 'scales' for information, from the human-scale 'macro-information' of mis/disinformation and its opposite, to the smaller-scale 'micro-information' of the bits and bytes of information theory. We argue for the study of an intermediate 'meso-information', which exists at the level of words and phrases, and which allows for the deployment of quantitative tools for micro-information, while preserving some of the explainability and interpretab
    
[^115]: 绕过、抑制或放大：面向中断生成机制性控制的“轮次起始重置”

    Bypass, Dampen, or Amplify: The Turn-Start Reset for Mechanistic Control of Interrupted Generation

    [https://arxiv.org/abs/2612.47611](https://arxiv.org/abs/2612.47611)

    该论文发现大模型在开启新对话回合时会发生一种局部的内部状态偏移——“轮次起始重置”，它正是中断生成后无法同时兼顾草稿连续性与任务切换的根源，并证明通过引导五个中间层或少量注意力头即可实现绕过、抑制或放大该重置的机制性控制。

    

    当生成在草稿写作中途暂停时，许多聊天 API 与智能体框架会关闭助手回合并开启新一轮对话；然而近期的研究结论却相互矛盾：关闭回合会破坏工作草稿的语法与连贯性，而保持回合开放则会让模型在纠错或任务切换时陷入受损草稿而无法脱身。我们将这两种失败共同归因于一种局部的内部状态变化——“轮次起始重置”。在三个预训练基础模型及其指令微调版本上，将开放续写与仅含零个词的空用户回合进行对比后发现：聊天后训练会增强中间各层的这一变化，并改变后续内容词元的预测。在解码时阻断对先前草稿的直接注意力并不能解除任务切换受阻的问题，而引导五个中间层或一小部分注意力头则能够恢复控制。该机制带来三种运行模式：绕过（当没有新的用户编辑到来时保持回合开放）、……（原文摘要在此截断）

    arXiv:2612.47611v1 Announce Type: new  Abstract: When generation pauses mid-draft, many chat APIs and agent harnesses close the assistant turn and open a new exchange, yet recent studies pull in opposite directions: closing the turn breaks syntax and continuity on working drafts, whereas staying open leaves models stuck on broken drafts during error corrections or task switches. We trace both failures to one localized internal shift, the Turn-Start Reset. Comparing open continuation against an empty user turn containing zero words across three pretrained base models and their instruction-tuned counterparts shows that chat post-training raises this shift across middle layers and alters subsequent content-token predictions. Blocking direct attention to the prior draft during decoding fails to unblock task switching, whereas steering five middle layers or a small set of heads restores control. This mechanism yields three operating modes: Bypass (stay open when no new user edit arrives), l
    
[^116]: 通过适配专家输出恢复剪枝后的混合专家模型

    Recovering Pruned MoEs by Adapting Expert Outputs

    [https://arxiv.org/abs/2612.47585](https://arxiv.org/abs/2612.47585)

    该研究通过知识蒸馏为每个保留专家学习通道缩放或秩一修正来恢复剪枝后混合专家模型的算术性能，在OLMoE上比仅蒸馏路由器的方法高出20.9个百分点。

    

    对专家进行剪枝可以减少混合专家语言模型的内存占用，但可能会大幅降低其算术准确率。我们研究了如何分配固定的恢复预算：为每个保留的专家训练一个向量，其参数量与路由器的参数量相当。我们使用下一词元知识蒸馏（KD）来学习通道缩放或秩一修正，并在推理前将它们合并到专家权重中。在分别调整学习率后，在三个高度剪枝模型上的GSM8K和SVAMP所有配对实验中，两种专家输出更新方法均优于仅路由器蒸馏（Router KD）。在OLMoE上，秩一KD在留出的GSM8K测试问题上比路由器KD高出20.9个百分点。对于算术能力恢复，我们推荐在Qwen3上使用通道KD（因其简单性），在OLMoE上使用参数量匹配的低秩适配（Matched LoRA）以获得更高准确率。算术之外的能力迁移效果则取决于模型、任务和学习率。

    arXiv:2612.47585v1 Announce Type: cross  Abstract: Pruning experts reduces the memory footprint of mixture-of-experts language models but can sharply reduce arithmetic accuracy. We study where to allocate a fixed recovery budget. Training one vector per retained expert matches the router's parameter count. We use next-token knowledge distillation (KD) to learn channel scales or rank-one corrections and merge them into the expert weights before inference. With learning rates tuned separately, both expert output updates outperform router-only distillation (Router KD) in every paired run on GSM8K and SVAMP across three heavily pruned models. On OLMoE, Rank-one KD gains 20.9 percentage points over Router KD on held-out GSM8K questions. For arithmetic recovery, we recommend Channel KD on Qwen3 for its simplicity and parameter-matched low-rank adaptation (Matched LoRA) on OLMoE for higher accuracy. Transfer beyond arithmetic depends on the model, task and learning rate.
    
[^117]: DECAF：预算约束下基于成本的动态智能体规划

    DECAF: Cost-based Dynamic Agentic Planning under Budget Constraints

    [https://arxiv.org/abs/2612.47551](https://arxiv.org/abs/2612.47551)

    DECAF 在单一预算约束下统一协调执行资金预留、可行路径定价与选择性修复三项决策，在五个基准测试上以更低成本实现了更高的任务成功率，且重放实验证实其选择性修复决策能在最需要时带来显著收益。

    

    寻找更便宜的规划方案，其搜索过程本身就可能消耗执行该方案所需的预算。DECAF 在统一预算下协调规划图上的三项决策：在扩展图之前先为执行预留资金、为可行路径定价，并在实际进展明显低于预测时请求修复。在五个基准测试上，我们将 DECAF 与在相同调优预算下选出的基线进行比较。控制器只能看到公开的任务、观测结果及其自身历史，且我们对每次在线调用都进行计费。结果表明 DECAF 花费更少，在四个基准上取得了成功率提升，在第五个基准上持平。一项单独的不设上限比较显示，与固定宽度的 TAPE 相比，DECAF 以其 0.65 倍的 token 成本获得了平均 4.2 个点的更大准确率提升。通过重放 100 个 AppWorld 决策，我们揭示了选择性修复之所以有效的原因：在 DECAF 请求重新规划之处，重新规划使成功率提高 12 个点；而在它选择继续之处，仅提高 1 个点。

    arXiv:2612.47551v1 Announce Type: cross  Abstract: Searching for a cheaper plan can consume the budget needed to execute it. DECAF coordinates three decisions on a plan graph under one budget. It reserves funds for execution before expanding the graph, prices feasible paths, and requests repairs when progress falls sufficiently short of predictions. On five benchmarks, we compare DECAF with baselines selected under equal tuning budgets. Controllers see only public tasks, observations and their own histories, and we charge every online call. DECAF spends less, with native success gains on four benchmarks and a tie on the fifth. A separate uncapped comparison against fixed-breadth TAPE yields a larger mean accuracy gain of 4.2 points at 0.65 times its token cost. Replaying 100 AppWorld decisions shows why selective repair can help. Replanning raises success by 12 points where DECAF requests it and by only one point where it continues.
    
[^118]: xSleep-RAG：面向可解释睡眠基础模型的检索增强生成

    xSleep-RAG: Retrieval-Augmented Generation for Explainable Sleep Foundation Models

    [https://arxiv.org/abs/2612.47513](https://arxiv.org/abs/2612.47513)

    提出了 xSleep-RAG 检索增强生成框架，将睡眠基础模型的疾病风险评分与 PubMed 临床文献相关联，使基于睡眠的疾病预测结果更具可解释性和可信度。

    

    睡眠对人类健康至关重要。近期的睡眠基础模型利用夜间多导睡眠图（PSG）来预测一系列疾病，并展现出强大的预测性能。然而，即使在整个队列中表现优异，若缺乏临床背景和支持证据，个体风险评分仍然难以被解释和信任。为了提供这种背景信息，我们提出了 xSleep-RAG，这是一种检索增强生成框架，能够将预训练睡眠基础模型产生的疾病评分与相关临床文献联系起来。该模型使用 PSG 记录以及受试者的年龄和性别，为每种疾病分别生成评分。当用户询问某特定疾病的六年患病风险时，xSleep-RAG 会提取疾病名称，并使用基于嵌入的检索和重排序技术识别对应的模型输出，然后选取相应的评分，在 PubMed 中搜索关于睡眠与所询疾病的研究，并对检索结果进行排序……

    arXiv:2612.47513v1 Announce Type: new  Abstract: Sleep is essential to human health. Recent sleep foundation models use overnight polysomnography (PSG) to predict a range of diseases and have shown strong predictive performance. Even with strong performance across a cohort, individual risk scores can be difficult to interpret and trust without clinical context and supporting evidence. To provide this context, we propose xSleep-RAG, a retrieval-augmented generation framework that connects disease scores from a pretrained sleep foundation model with relevant clinical literature. The model uses a PSG recording and the subject's age and sex to produce a separate score for each disease. When a user asks about the six-year risk of a particular disease, xSleep-RAG extracts the disease name and uses embedding-based retrieval and reranking to identify the corresponding model output. It then selects the corresponding score, searches PubMed for studies on sleep and the requested disease, and rank
    
[^119]: 一次性回答所有标签：基于预填答案表的单次前向多标签分类

    Answer Every Label at Once: One-Pass Multi-Label Classification with a Pre-Filled Answer Sheet

    [https://arxiv.org/abs/2612.47496](https://arxiv.org/abs/2612.47496)

    提出负预填充读出（NPR）方法，通过在提示后为每个标签预填“no”答案并读取"yes"概率，仅需一次前向传播即可同时为所有标签打分，在11至567个标签的七个数据集上与K次前向传播性能相当甚至更优，且token消耗减少2.3倍。

    

    多标签分类相当于提出一个包含众多选项的问题：K个标签中哪些适用于一段文本？在缺乏训练数据的情况下，语言模型通常需要针对每个选项分别提问，即进行K次前向传播；或者让它直接写出所选标签，但这样无法给出分数。我们证明，一次普通的前向传播就足够了：在列出所有标签的提示之后，为每个标签附加一行答案“标签：no"，然后读取每个冒号处“yes”的概率（负预填充读出，NPR）。使用Qwen3.6-35B-A3B在七个标签集（11至567个标签）上实验，NPR与逐行独立读取的K次前向传播等价方法表现相当，即单次传播没有任何性能损失。由于提示中展示了完整标签列表，它对标签的评分与逐标签的K次提示相当甚至更好（在567个标签时，宏平均AUC为.900对比.868，且token消耗减少2.3倍）。预填的内容也很关键："no"优于"unknown"、"？"和"yes"，而自行填写答案的小模型会产生级联错误……

    arXiv:2612.47496v1 Announce Type: new  Abstract: Multi-label classification asks one question with many options: which of K labels apply to a text? Without training data, a language model is usually asked about each option separately, in K forward passes, or it writes out the labels it picks, which gives no scores. We show that one ordinary forward pass suffices: after a prompt that lists the labels, we append one answer line per label, "label: no", and read the probability of "yes" at every colon (negative-prefilled readout, NPR). With Qwen3.6-35B-A3B on seven label sets (11 to 567 labels), NPR matches its K-pass equivalent, which reads every line in isolation, so one pass loses nothing. Because its prompt shows the label list, it also scores labels as well as or better than K per-label prompts (at 567 labels, macro AUC .900 vs. .868, with 2.3x fewer tokens). What is pre-filled matters: "no" beats "unknown", "?" and "yes", and small models that fill in their own answers cascade into f
    
[^120]: 别忘了在何处去掩码：基于纠正性选择器模仿的扩散语言模型持续学习

    Don't Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation

    [https://arxiv.org/abs/2612.47477](https://arxiv.org/abs/2612.47477)

    该论文首次系统研究掩码扩散语言模型的持续学习问题，从理论上指出标准去噪目标与经验回放无法保证位置选择行为的保持，并提出通过纠正性选择器模仿来保留解码位置选择，从而有效缓解持续学习中的灾难性遗忘。

    

    持续学习旨在使模型在获取新能力的同时保留已学到的旧能力。尽管持续学习在自回归语言模型上已得到广泛研究，但在掩码扩散语言模型上的研究仍相对不足。与自回归解码不同，掩码扩散解码同时涉及词元预测和位置选择，然而广泛使用的掩码去噪训练目标并未对后者进行显式监督。我们从理论上证明，基于该目标的标准经验回放无法保证解码行为得到保持，因为仅位置选择的变化就可能导致不同的响应。这一结果促使我们研究保持位置选择是否能够补充现有缓解遗忘的方法。我们的实证分析表明，持续学习过程中损失的性能中有相当大一部分可以通过（此处摘要被截断）恢复。

    arXiv:2612.47477v1 Announce Type: cross  Abstract: Continual learning aims to enable models to acquire new capabilities while retaining previously learned ones. Although continual learning has been extensively studied for autoregressive language models, it remains relatively underexplored for masked diffusion language models. Unlike autoregressive decoding, masked diffusion decoding involves both token prediction and position selection, yet the widely used masked denoising objective does not explicitly supervise the latter. We show theoretically that standard experience replay based on this objective cannot guarantee preservation of decoding behavior, as changes in position selection alone can lead to different responses. This result motivates us to investigate whether preserving position selection can complement existing approaches to mitigating forgetting. Our empirical analysis reveals that a substantial fraction of the performance lost during continual learning can be recovered by 
    
[^121]: Reason2Vec：稠密检索器可以通过LLM推理进行自我教学

    Reason2Vec: Dense Retrievers Can Teach Themselves with LLM Reasoning

    [https://arxiv.org/abs/2612.47471](https://arxiv.org/abs/2612.47471)

    Reason2Vec将LLM生成的查询推理文本作为特权信息，训练稠密检索器的单一查询向量在测试时无需调用LLM即可重现推理排序效果，在BRIGHT上超越现有最佳无LLM检索器6.2分。

    

    面向推理密集型搜索的检索器通常通过为每个查询调用大型语言模型来获得最强结果，要么让LLM写出查询背后的推理过程，要么让LLM作为智能体进行搜索。我们研究稠密检索器能否在训练期间学会这种推理能力，从而在测试时只需原始查询即可。我们提出Reason2Vec，它将训练查询中已附带的LLM生成的推理文本视为特权信息：检索器逐token读取查询的推理文本以对候选文档进行排序，并训练其自身针对原始查询的单一向量来重现该排序。仅使用原始查询，Reason2Vec在BRIGHT上达到44.5 nDCG@10，比已发表的测试时不使用LLM的最佳检索器高出6.2分，并且在TEMPO和BRIGHT-Pro上也处于领先地位。即使另一方法读取GPT-4的推理，它也能与不使用特权推理训练的相同配方相媲美。

    arXiv:2612.47471v1 Announce Type: cross  Abstract: Retrievers for reasoning-intensive search get their strongest results by calling a large language model (LLM) for every query, either to write out the reasoning behind the query or to search as an agent. We study whether a dense retriever can instead learn this reasoning during training, so that the original query suffices at test time. We propose Reason2Vec, which treats the LLM-written reasoning texts that already accompany training queries as privileged information: the retriever reads a query's reasoning text token by token to rank candidate documents, and its own single vector of the original query is trained to reproduce that ranking. With the original queries, Reason2Vec reaches 44.5 nDCG@10 on BRIGHT, 6.2 points above the best published retriever that uses no LLM at test time, and it also leads on TEMPO and BRIGHT-Pro. It matches the same recipe trained without privileged reasoning even when that recipe reads GPT-4's reasoning 
    
[^122]: SignDiT：面向手语的忠实手部姿态引导视频生成

    SignDiT: Hand-Faithful Pose-Guided Video Generation for Sign Language

    [https://arxiv.org/abs/2612.47450](https://arxiv.org/abs/2612.47450)

    SignDiT 通过两阶段训练（2D/3D 姿态线索的分离条件加权机制，以及针对音系因素的反事实偏好优化 Sign-DPO），显著提升了手语视频生成中手部动作细节的忠实度，在多个数据集的手部指标上全面超越现有基线。

    

    姿态引导的视频生成能够产生看似合理的人体动作，但往往会破坏那些在手语中决定语义的细微手部动作。我们提出 SignDiT，一个面向手语的姿态到视频渲染器，采用两阶段训练。第一阶段为2D关键点和投影模糊的3D线索（表面朝向、相对深度和遮挡顺序）提供各自独立的条件路径，并通过一个覆盖身体部位和时间的可靠性场对两者进行加权。第二阶段 Sign-DPO 通过每次编辑一个音系学因素来构建反事实偏好对，并且仅将偏好损失应用于被编辑的区域和帧。在 How2Sign、CSL-Daily 和 Phoenix 数据集上，SignDiT 在18项重建、真实感和身份一致性指标中有15项取得最佳结果。在 How2Sign 上，它在使用与其条件输入无关的评估器计算的全部六项手部指标上也均为最佳。其回译 BLEU-4 分数超过最强生成基线 3.22-3.79 分。

    arXiv:2612.47450v1 Announce Type: cross  Abstract: Pose-guided video generation can produce plausible human motion while corrupting the small hand articulations that determine meaning in sign language. We introduce SignDiT, a pose-to-video renderer for sign language that is trained in two stages. Stage 1 gives 2D keypoints and projection-ambiguous 3D cues (surface orientation, relative depth, and occlusion order) separate conditioning paths, and weights both with a reliability field over body parts and time. Stage 2, Sign-DPO, edits one phonological factor at a time to construct counterfactual preference pairs and applies the preference loss only to the edited region and frames. On How2Sign, CSL-Daily, and Phoenix, SignDiT is best on 15 of 18 reconstruction, realism, and identity measures. On How2Sign, it is also best on all six hand measures computed with evaluators independent of its conditioning. Its back-translation BLEU-4 exceeds the strongest generated baseline by 3.22-3.79 point
    
[^123]: SLMesh Guard：面向AI智能体的小模型安全网关，兼论工具调用中的提示注入检测研究

    SLMesh Guard: A Small-Model Security Gateway for AI Agents, With a Study of Prompt-Injection Detection on Tool Calls

    [https://arxiv.org/abs/2612.47444](https://arxiv.org/abs/2612.47444)

    提出SLMesh Guard开源安全网关，开发者仅需更改一个基础URL即可部署，利用小型CPU分类器和规则（不使用大语言模型）在智能体工作流程的四个阶段进行数据脱敏与提示注入检测，使实时测试中的成功攻击从79次降至11次，并量化了误报率。

    

    AI智能体会读取不可信内容并调用工具，因此隐藏的文本可能使智能体背叛其用户。我们提出了SLMesh Guard，这是一个开放网关，开发者只需更改一个基础URL即可采用。它使用小型CPU分类器和规则对数据进行脱敏，检查智能体工作的四个阶段，并由一个可读的策略文件决定每个操作。检测过程不使用任何大语言模型。在使用本地智能体模型和一种攻击进行的AgentDojo实时测试中，成功攻击从914次中的79次降至仅使用关键词规则时的69次，加入分类器后进一步降至11次。由于没有实验组随机脱敏相同比例的输出，这一下降无法与脱敏本身的效果区分开来。受攻击下完成的任务从274降至162；在匹配测试中，分类器标记了工具输出中45%的无害陈述和56%的无害请求，与公开检测器的表现相当。在结构化工具调用方面，一个基于公开数据训练的DeBERTa-v3-small分类器（摘要在此处被截断）……

    arXiv:2612.47444v1 Announce Type: cross  Abstract: AI agents read untrusted content and call tools, so hidden text can turn an agent against its user. We present SLMesh Guard, an open gateway that a developer adopts by changing one base URL. It masks data, checks four stages of an agent's work with small CPU classifiers and rules, and lets a readable policy file decide each action. No large language model is used for detection. In a live AgentDojo test with one local agent model and one attack, successful attacks fell from 79 of 914 to 69 with keyword rules alone and to 11 with the classifier added. No arm redacted the same share of outputs at random, so this drop cannot be separated from the effect of redaction itself. Completed tasks under attack fell from 274 to 162, and in a matched test the classifier flagged 45% of harmless statements and 56% of harmless requests in tool outputs, much like a public detector. On structured tool calls, a DeBERTa-v3-small classifier trained on publi
    
[^124]: SignoffBench：LLM智能体在请求批准时会说什么？

    SignoffBench: What Do LLM Agents Say When They Ask for Approval?

    [https://arxiv.org/abs/2612.47438](https://arxiv.org/abs/2612.47438)

    论文提出SignoffBench基准，通过对240个配对场景的评估发现，小模型LLM智能体在45%应停止的情况下仍请求用户批准且经常遗漏决定性事实，而让智能体明确汇报影响、契合度和依据能显著改进批准摘要而不增加误报。

    

    在执行关键步骤之前，许多LLM智能体通过展示待执行操作和一段简短摘要来请求用户批准。这段摘要能否告诉用户何时应该停止？对19个已部署产品的审计显示，批准字段询问的是操作做什么或为什么需要它，从不询问遇到的问题。我们推出了SignoffBench，它包含240个配对场景，这些场景拥有相同的任务、工具调用轨迹和待执行操作，仅在决定是暂停还是批准的一个工具输出上有所不同。在九个模型的评估中，前沿模型通常会暂停以提醒用户，而小模型在45%应该停止的情况下仍请求批准，并在44%的此类请求中遗漏了决定性事实。在操作固定的情况下，小模型最常遗漏的是操作所依据的基础信息，例如跳过的检查或先前的错误（44%，相比之下对影响的遗漏率为68%），然而在被开放式询问时却能列出88%的被遗漏事实。明确询问影响、契合度和依据可以在不增加误报的情况下改进摘要质量。

    arXiv:2612.47438v1 Announce Type: cross  Abstract: Before consequential steps, many LLM agents ask for user approval by showing the pending action alongside a short summary. Does this summary tell the user when to stop? An audit of 19 deployed products shows that approval fields ask what an action does or why it is needed, never for problems encountered. We introduce SignoffBench, 240 paired scenarios with identical tasks, tool traces, and pending actions, differing in one tool output that decides whether to halt or approve. Across nine models, frontier models usually pause to alert the user, whereas small models request approval in 45% of cases that should be stopped and omit the decisive fact in 44% of those requests. With the action fixed, small models most often omit what it rests on, like skipped checks or prior mistakes (44% vs. 68% for effects), yet list 88% of omitted facts when asked openly. Asking for effects, fit, and grounds improves summaries without adding false alarms. W
    
[^125]: DECOY：用于鲁棒视觉语言评判奖励的诱饵图像对

    DECOY: Decoy Image Pairs for Robust Vision-Language Judge Rewards

    [https://arxiv.org/abs/2612.47409](https://arxiv.org/abs/2612.47409)

    DECOY通过让评判器将答案同时与真实图像和一个被修改为不同正确答案的诱饵图像对比评分，使忽略图像的文本影响相互抵消，从而无需读取标准答案即可获得更鲁棒的视觉语言评判奖励。

    

    视觉语言模型在训练和选择时依靠一个评判器来对每个答案相对于图像进行打分。与图像无关的文本（如前言或虚假推理）可能会提高评分。当前的修复方法要么改变提示词，要么让评判器看到标准答案，但仍然只是将一个答案相对于一张图像进行评分。我们提出了DECOY，它将一个答案同时相对于真实图像和一个诱饵图像进行评分，诱饵图像是经过编辑的副本，其中包含不同的正确答案。评判器从不读取标准答案，标准答案仅用于构建诱饵。忽略图像的文本对真实图像和诱饵图像同样适用，因此其影响相互抵消。我们证明，当文本对两张图像产生相同偏移时，对于对数几率读出方式这一抵消是精确的。在使用冻结的7B评判器对重新绘制的图表进行的实验中，DECOY比四种单图像评判奖励更频繁地将正确答案排在错误答案之上，即使只计算最终答案也是如此（0.82或以上，而对比方法至多0.78）。在best of 32设置中，其采用对数几率读出方式的表现与读取标准答案的评判器相比没有明显差异。

    arXiv:2612.47409v1 Announce Type: cross  Abstract: Vision-language models are trained and selected with a judge that scores each answer against the image. Text unrelated to the image, such as a preamble or fake reasoning, can raise it. Current fixes change the prompt or show the judge the gold answer, but still score one answer against one image. We introduce DECOY, which scores an answer against the real image and a decoy, an edited copy with a different correct answer. The judge never reads the gold answer, which only builds the decoy. Text that ignores the image fits both equally and cancels. We prove this is exact for a log-odds read-out when the text shifts both images equally. On redrawn charts with a frozen 7B judge, DECOY ranks correct above wrong answers more often than four single-image judge rewards, also when only the final answer counts (0.82 or more against at most 0.78). In best of 32, its log-odds read-out shows no clear difference from a judge that reads the gold answe
    
[^126]: 既非前缀亦非扩展：学习与混合文本嵌入的稀疏表示

    Neither Prefixes nor Expansions: Learning and Mixing Sparse Representations of Text Embeddings

    [https://arxiv.org/abs/2612.47407](https://arxiv.org/abs/2612.47407)

    提出轻量级适配器“稀疏化专家”，无需前缀维度或高维扩展，即可在原始嵌入维度内学习文本的弹性稀疏表示，并通过混合多个稀疏化专家的表征来兼顾通用性与任务特定性能。

    

    近期关于量化（如 TurboQuant）和降维（如 Matryoshka Representation Learning）的研究表明，文本嵌入包含大量的表征冗余。为了实现极端稀疏性（仅保留少量活跃维度），先前的方法要么（1）将信息集中在预先确定的前导维度中（即基于前缀的方法），如 MRL 和 Matryoshka-Adaptor，要么（2）将嵌入投影到更高维的空间以识别稀疏的表征轴，如对比稀疏表示（CSR）和 CSRv2。我们证明这两种方法都不是必需的。我们在任意基础模型之上训练一个轻量级适配器，即稀疏化专家，采用加权 top-k 目标函数，在原始嵌入维度内获得弹性稀疏表示。由于极端稀疏性偏向于任务特定的性能，我们进一步引入了稀疏化专家的表征混合方法……

    arXiv:2612.47407v1 Announce Type: new  Abstract: Recent work on quantization (e.g., TurboQuant) and dimensionality reduction (e.g., Matryoshka Representation Learning) demonstrates that text embeddings contain substantial representational redundancy. To enforce extreme sparsity (retaining only a small number of active dimensions), prior methods either (1) concentrate information in predetermined leading dimensions (i.e., prefix-based), as in MRL and Matryoshka-Adaptor, or (2) project embeddings into a higher dimensional space to identify sparse representational axes, as in Contrastive Sparse Representations (CSR) and CSRv2. We show that neither is necessary. We train a lightweight adapter, namely a Sparsified Expert (SE), over any base model with a weighted top-$k$ objective to obtain elastic sparse representations within the original embedding dimension. Since extreme sparsity favors task-specific performance, we further introduce Mixture of Representations from Sparsified Experts (MO
    
[^127]: 注意力残差与完整Transformer块配合使用效果更佳

    Attention Residuals Work Better with Whole Transformer Blocks

    [https://arxiv.org/abs/2612.47402](https://arxiv.org/abs/2612.47402)

    研究发现，当注意力残差的分组遵循Transformer块边界时（即Block AttnRes），能够同时提升模型质量与计算效率，在多种规模、训练预算和架构下均优于细粒度的Full变体。

    

    注意力残差让每个Transformer层可以对之前的注意力和MLP输出进行关注，而不是直接接收它们的简单求和。Full AttnRes为每个输出分配单独的权重，而Block AttnRes则将多个输出归为一组共享一个权重，以节省内存和计算量。原始的AttnRes研究更青睐更细粒度的Full变体，这引出了一个疑问：分组的效率优势是否必须以牺牲模型质量为代价。我们发现，当分组遵循Transformer块的边界时，可以同时提升质量和效率。在FineWeb-Edu数据集上，在两种模型规模、四倍范围的训练预算以及稠密和混合专家两种架构下，Block在全部27组成对比较中均取得了比Full更低的验证损失。它还将每个token的GPU时间减少了12%至26%，并在350M参数规模下提升了全部四个评估任务的零样本准确率。关键在于，保留Transformer块的边界至关重要。

    arXiv:2612.47402v1 Announce Type: new  Abstract: Attention Residuals (AttnRes) let each Transformer layer attend over earlier attention and MLP outputs instead of receiving their plain sum. Full AttnRes gives every output its own weight, while Block AttnRes groups several outputs under one weight to save memory and computation. The original AttnRes study favors the finer-grained Full variant, which raises the question of whether the efficiency of grouping must come at the expense of model quality. We find that grouping improves both quality and efficiency when it respects Transformer block boundaries. On FineWeb-Edu, Block achieves lower validation loss than Full in all 27 paired comparisons across two model sizes, a fourfold range of training budgets, and both dense and mixture-of-experts architectures. It also reduces GPU time per token by 12--26% and improves zero-shot accuracy on all four evaluated tasks at 350M parameters. Crucially, preserving Transformer block boundaries matters
    
[^128]: 交易台所知：大语言模型期权估值中的知识差距与实践差距

    What the Trading Desk Knows: Knowledge and Practice Gaps in LLM Option Valuation

    [https://arxiv.org/abs/2612.47398](https://arxiv.org/abs/2612.47398)

    该研究将大语言模型在期权估值中的错误区分为“知识差距”与“实践差距”两类，并发现同一份参考文档对不同模型的作用截然不同：它能填补轻量级模型的知识差距，却能填补旗舰模型因实践方法选择未在问题中明确而产生的实践差距。

    

    在提示词中加入参考文档是纠正语言模型在技术计算中出错的常用方法。我们要探究的问题是：这样的文档必须包含什么内容才能真正起到帮助。我们区分了两种错误成因：一是知识差距，即模型不知道该方法；二是实践差距，即存在多种有效方法，而答案取决于交易台在实践中实际采用哪一种——而问题本身从未说明这一选择。我们在65道涵盖波动率曲面、格点定价和高阶希腊字母的期权估值问题上测试了claude-opus-5和gemini-3.1-flash-lite。每个问题被提问两次，一次插入文档、一次不插入，并根据在任何模型调用之前就已固定的参考答案进行评分。两个模型对文档的需求不同：文档弥补了Flash-Lite在希腊字母问题上的知识差距，而这些问题Opus在没有文档时已能正确回答；文档则弥补了Opus在曲面和格点问题上的实践差距……

    arXiv:2612.47398v1 Announce Type: cross  Abstract: Adding a reference document to the prompt is a common way to fix a language model's errors on technical calculations. We ask what such a document must contain to help. We separate two causes of error: a knowledge gap, where the model does not know the method, and a practice gap, where several valid methods exist and the answer depends on which one a trading desk uses in practice, a choice the question never states. We test claude-opus-5 and gemini-3.1-flash-lite on 65 option-valuation questions covering volatility surfaces, lattice pricing and higher-order Greeks. Each question is asked twice, with and without one inserted document, and graded against a reference answer fixed before any model call.   The two models need different things from the document. It closes Flash-Lite's knowledge gaps on the Greek questions, which Opus already answers correctly without it. It closes Opus's practice gaps on the surface and lattice questions, whe
    
[^129]: 单个神经元中的因果掩码

    Causal Mask in One Neuron

    [https://arxiv.org/abs/2612.47381](https://arxiv.org/abs/2612.47381)

    移除因果掩码导致的损失激增，仅需编辑该位置的单个前馈神经元即可恢复超过85%，同时注意力保持完全双向。

    

    从预训练语言模型中移除因果掩码会急剧增加下一个词预测的损失，尽管最后一个位置已经能够看到整个前缀。我们发现，让任意选定的一个内部词元在每一层中只关注自身，甚至只需编辑该位置的单个前馈神经元，就能逆转大部分这种损失增加。我们可以仅使用单词元输入来识别这个神经元并确定其激活值。在保持注意力完全双向且不添加BOS词元的情况下，将该神经元在同一位置设置为此固定值，可以在14个预训练模型中恢复中位数超过85%的超额损失。

    arXiv:2612.47381v1 Announce Type: new  Abstract: Removing the causal mask from a pre-trained language model can sharply increase next-token loss even though the last position already sees the entire prefix. We find that much of this increase can be reversed by letting one arbitrarily chosen interior token attend only to itself in every layer, or even by editing a single feedforward neuron at that position. We can identify this neuron and determine its activation value using only single-token inputs. Setting the neuron to this fixed value at the same position recovers a median of over 85% of the excess loss across 14 pre-trained models without an added BOS token while attention remains fully bidirectional.
    
[^130]: ATLAS - 大规模可操作主题学习：将LLM专业知识蒸馏为可操作洞察

    ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights

    [https://arxiv.org/abs/2612.47363](https://arxiv.org/abs/2612.47363)

    ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。

    

    各领域的从业者——医疗、法律、金融、客户分析——需要与其专业词汇和粒度相匹配的主题模型，然而无监督方法只能产生通用标签，而用大语言模型为每个文档逐一标注既昂贵又不确定。我们提出ATLAS，一个将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑、可复用的T5分类器的系统。三个基于LLM的组件通过主动学习提升标签质量，使LLM评判的标签准确率（与标注LLM Claude 3.7 Sonnet的一致性）比初始无监督基线提高了17.7个百分点（中等分辨率；在3个数据集、1K至100K文档规模上进行了14种实验配置）。来自其他模型家族的两个独立评判模型在细化前后对保留文档进行评分，发现在运行该循环的地方总体增益约为10个百分点，但并非在每次运行中都出现。推理成本比使用LLM便宜71-213倍。

    arXiv:2612.47363v1 Announce Type: cross  Abstract: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheape
    
[^131]: ShaderArt：基于视觉-语言模型的图像条件着色器代码生成

    ShaderArt: Image-Conditioned Shader Code Generation with Vision-Language Models

    [https://arxiv.org/abs/2612.47350](https://arxiv.org/abs/2612.47350)

    本文提出ShaderArt模型，通过LoRA微调与GRPO强化学习相结合的“渲染-比较”CLIP奖励机制，使视觉-语言模型能够根据图像生成视觉上与目标高度匹配的着色器代码，克服了现有模型生成代码渲染结果与目标图像不符的难题。

    

    视觉-语言模型如今已能将图像直接翻译为可运行的代码，从UI原型图到矢量图形皆可胜任，但有一个视觉领域仍抗拒这一进展：着色器，即计算每个像素颜色的小型GPU程序。我们展示出最先进的模型，包括GPT和Gemini，虽然能生成可编译的着色器代码，但其渲染结果在视觉上与目标图像几乎没有相似之处，即使对于简单的渐变填充构图也是如此。这一失败持续存在，原因在于这些模型的训练中从未让它们接触到自身代码实际渲染的效果；标准的监督方式仅将代码作为文本进行优化，从未将其视为视觉输出的函数来优化。我们提出ShaderArt，一个旨在弥合这一差距的视觉-语言模型。以Qwen2.5-VL-7B为起点，我们先应用LoRA微调，随后通过组相对策略优化（GRPO）进行强化学习，采用“渲染-比较”的CLIP奖励机制，为模型提供纯文本监督所无法获得的直接视觉反馈。

    arXiv:2612.47350v1 Announce Type: cross  Abstract: Vision-language models can now translate an image directly into working code, from UI mockups to vector graphics, but one visual domain resists this progress: shaders, the small GPU programs that compute per-pixel color. We show that state-of-the-art models, including GPT and Gemini, generate compiling shader code that bears little visual resemblance to the target image, even for simple gradient-filled compositions. This failure persists because nothing in these models' training ever exposes them to how their code actually renders; standard supervision optimizes code as text, never as a function of its visual output. We introduce ShaderArt, a vision-language model trained to close this gap. Starting from Qwen2.5-VL-7B, we apply LoRA fine-tuning followed by reinforcement learning via Group Relative Policy Optimization (GRPO), using a render-and-compare CLIP reward that gives the model direct visual feedback unavailable through text-only
    
[^132]: 少即是多：将患者模拟器建立于真实对话之上

    Less Is More: Grounding Patient Simulators in Real Conversations

    [https://arxiv.org/abs/2612.47347](https://arxiv.org/abs/2612.47347)

    仅具备临床合理性的患者模拟器会产生过度信息披露并扭曲医疗聊天机器人评估，而基于真实对话校准提示或对模型进行微调可显著提升行为保真度。

    

    患者模拟支持对医疗聊天机器人的准确性与安全性进行可扩展、可控的评估，而无需让真实患者与实验系统进行交互。然而，仅有临床合理性是不够的：不真实的信息披露会改变问诊难度，并扭曲对聊天机器人性能的评估。我们系统性地比较了基于相同病例情景进行条件化的提示工程模拟器与微调后的开源权重模拟器，并利用真实的患者-AI对话来评估其行为保真度及其对聊天机器人评估的影响。我们通过每条消息披露的临床发现、相对于真实对话的诊断收敛性、病例情景一致性，以及基于判别器的回复可区分性度量来评估保真度。依据真实患者的信息披露情况和回复长度测量对提示进行优化，可减少基本提示所产生的过度信息披露，而经过微调的模型则与真实患者行为最为接近。

    arXiv:2612.47347v1 Announce Type: cross  Abstract: Patient simulation supports scalable, controlled evaluation of medical chatbot accuracy and safety without requiring real patients to interact with experimental systems. However, clinical plausibility alone is insufficient: unrealistic information disclosure can change interview difficulty and distort assessments of chatbot performance. We systematically compare prompted and fine-tuned open-weight simulators conditioned on the same case vignettes, using real patient-AI conversations to assess behavioral fidelity and consequences for chatbot evaluation. We assess fidelity through clinical findings disclosed per message, diagnostic convergence relative to real conversations, vignette consistency, and discriminator-based measures of response distinguishability. Refining prompts against real patient disclosure and response-length measurements reduces the excessive disclosure produced by basic prompts, while fine-tuned models most closely m
    
[^133]: 在大语言模型的RL后训练中，报告的增益是否超过种子噪声？

    Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?

    [https://arxiv.org/abs/2612.47345](https://arxiv.org/abs/2612.47345)

    该研究通过对300篇RL后训练论文的系统性调查发现，仅10.6%的论文针对主要比较报告了独立重复训练，且增益中位数仅1.9个百分点，揭示了报告的增益很可能未超过种子噪声。

    

    我们探究在大语言模型（LLM）的强化学习（RL）后训练中，报告的增益有多少伴随有来自独立训练运行的证据，以及这些增益与种子噪声（即此类运行之间的变异性）相比如何。我们从一份公开的RL方法列表中2025年7月至2026年6月的部分随机抽取了300篇论文，并使用语言模型阅读器根据统一手册对每篇论文全文中的主要比较进行分类。在292篇符合条件的论文中，31篇（10.6%）明确报告了针对该比较的重复训练。在189篇报告了某种重复的论文中，145篇仅报告了重复评估，其中包括对每个问题的多个采样答案进行评分。我们将主要比较中的增益定义为所提出方法的得分减去其最强已训练基线的得分。在240篇增益为准确率、成功率、通过率或胜率差异的论文中，增益中位数为1.9个百分点。为了设定这些增益（原文摘要在此处截断）

    arXiv:2612.47345v1 Announce Type: cross  Abstract: We ask how often reported gains in reinforcement learning (RL) post-training of large language models (LLMs) come with evidence from independent training runs, and how they compare with seed noise, the variability between such runs. We drew 300 papers at random from the July 2025-June 2026 part of a public list of RL methods, and language-model readers classified each paper's main comparison from the full text with a common manual. Of 292 eligible papers, 31 (10.6%) explicitly reported repeated training for that comparison. Of the 189 papers reporting some repetition of it, 145 reported repeating only the evaluation, which includes scoring several sampled answers per question. We define the gain in a main comparison as the proposed method's score minus that of its strongest trained baseline. Across the 240 papers where it is a difference in accuracy, success, pass or win rate, the median gain was 1.9 percentage points. To set these gai
    
[^134]: 更新的事实回答了错误的问题：跨文本与语音的知识编辑

    Updated Facts Answer the Wrong Questions: Knowledge Editing Across Text and Speech

    [https://arxiv.org/abs/2612.47343](https://arxiv.org/abs/2612.47343)

    该论文沿“答案可用性与主体正确分配”和“跨查询泄露与先有知识破坏”两个维度系统分解了基于权重的知识编辑在文本与语音模态间的迁移行为，发现单模态更新无法可靠跨模态迁移，更新答案常停留在关系层面而无法正确绑定目标主体，并伴随同关系泄露与遗忘。

    

    语音语言模型能够处理打字输入和口语输入两种形式的事实性查询，然而基于权重的知识更新如何在模态之间迁移并产生干扰，目前仍缺乏充分的理解。我们不再将跨模态更新视为单一的准确性或局部性问题，而是沿两个维度分解更新后的模型行为：更新后的答案是否变得可用并被正确分配给目标主体，以及更新是否会向相关查询泄露或破坏先有知识与拒答能力。通过对多达八个开源模型在真实世界和反事实更新上进行微调的实验，我们发现单模态更新在任一方向上都无法可靠地迁移。对于模型原本不知道的新事实，更新后的答案往往仅在关系层面浮现，而特定主体的正确分配则随之失效，并伴随同关系泄露与遗忘——这些问题在传统的无关问题测试中大多被遗漏。最后，我们表明这些失败模式对不同的（原文截断）

    arXiv:2612.47343v1 Announce Type: new  Abstract: Speech language models process factual queries across both typed and spoken inputs, yet how weight-based knowledge updates transfer and interfere across modalities remains insufficiently understood. Rather than treating cross-modal updating as a monolithic accuracy or locality problem, we decompose post-update behavior along two axes: whether updated answers become available and are correctly assigned to the target subject, and whether updates leak across related queries or disrupt prior knowledge and abstention. Across up to eight open models fine-tuned on real-world and counterfactual updates, unimodal updates fail to transfer reliably in either direction. For facts new to the model, updated answers often surface at the relation level, while subject-specific assignment breaks down alongside same-relation leakage and forgetting, which unrelated-question tests largely miss. Finally, we show that these failure modes respond to distinct su
    
[^135]: 人的误读：可读性、智能与语言意识形态

    The Misreading of Man: Readability, Intelligence, and Language Ideology

    [https://arxiv.org/abs/2612.47339](https://arxiv.org/abs/2612.47339)

    该研究通过对十二个大语言模型和1,154名参与者的实验发现，AI与人类都会将语言复杂性与智力相关联，但人类读者虽然不偏好更复杂的高级写作，其对作者智力的评估却基本不受写作难度的影响。

    

    本文探讨了文化对象的美学特征与人们对创作者的推断之间的联系，特别是人们将语言风格与智力相关联的方式。生成式人工智能为这些原本脆弱的联系引入了新的动态，本文也对此进行了考量。我们展示了一项针对十二个大语言模型的描述性研究结果，表明生成式AI同样将语言复杂性（通过可读性评分衡量）与智力相关联。随后，我们描述了一项实验，其中1,154名参与者被要求评估大学入学申请论文及其作者的特征。随着写作年级水平的提高，读者更不太可能偏好修改后的版本，但他们对申请者智力的评估几乎没有相应变化。

    arXiv:2612.47339v1 Announce Type: cross  Abstract: This paper examines the connections made between the aesthetic features of cultural objects and inferences made about the people who produce them, specifically through the associations people make between linguistic style and intellect. Generative AI has introduced a new dynamic to these otherwise tenuous connections, something we also consider here. We present results from a descriptive study of twelve large language models showing how generative AI likewise associates linguistic complexity, as measured through readability scoring, with intelligence. We then describe an experiment in which 1,154 participants were asked to evaluate college admissions essays and characteristics of their authors. As the grade level of the writing increased, readers were less likely to prefer the revision but showed little corresponding change in their assessments of the applicant's intelligence.
    
[^136]: 大语言模型抽取器的错误并非随机：知识图谱抽取中的主角偏差

    LLM Extractor Errors Are Not Random: Protagonist Bias in Knowledge Graph Extraction

    [https://arxiv.org/abs/2612.47326](https://arxiv.org/abs/2612.47326)

    该论文发现大语言模型构建知识图谱时的抽取错误并非随机噪声，而是存在系统性的“主角偏差”——文档主角实体的关系抽取效果显著优于支持性实体间的关系，其根源在于实体的文档角色（标题身份、提及频率与上下文）而非语句本身。

    

    大语言模型已成为从科学文献构建知识图谱的主流工具，它将非结构化文本转化为实体-关系图谱，从而促进基于文献的发现、生物医学问答和药物重定位。然而，所得图谱在完整性和准确性方面仍远不理想，而采样、投票等常见补救措施隐含地将抽取错误视为独立的噪声。通过跨语料库的错误分析、反事实实验和机制分析，我们证明这些错误是结构化的：文档中支持性实体之间的关系被系统性地抽取得更差，而涉及文档中被提及最多的实体（即“主角”）的关系则表现更好。我们将这一现象追溯至实体的文档角色，包括其标题身份、提及频率和上下文。正是这一角色——而不仅仅是陈述关系的句子——决定了模型是否会以该实体开启一个关系并夸大……（摘要原文在此处截断）

    arXiv:2612.47326v1 Announce Type: cross  Abstract: Large language models have become the prevalent tool for building knowledge graphs from scientific literature. It turns unstructured text into entity-relation graphs which enhance literature-based discovery, biomedical question answering, and drug repurposing. However, the resulting graphs remain far from complete and accurate, and common remedies such as sampling and voting implicitly treat extraction errors as independent noise. Through cross-corpus error analyses, counterfactual experiments, and mechanistic analyses, we show that these errors are structured: relations between a document's supporting entities are extracted systematically worse than those involving its most-mentioned entity, its protagonist. We trace this to the entity's document role, which includes its title identity, mention frequency and context. This role, not just the sentence that states the relation, shapes whether the model opens a relation with it and inflat
    
[^137]: SUTRA：可靠的上游轨迹强化准确性

    SUTRA: Sound Upstream Trajectories Reinforce Accuracy

    [https://arxiv.org/abs/2612.47325](https://arxiv.org/abs/2612.47325)

    RLVR 提升数学推理的关键在于强化轨迹前期的可靠上游推理：对轨迹前段施加监督至关重要，而对末段的监督则可有可无。

    

    基于可验证奖励的强化学习（RLVR）提升了采样效率，但结果监督如何改善数学推理仍不清楚。我们研究了一个假设：RLVR 通过放宽的结果验证、步骤级错误定位和选择性策略损失掩码，来强化可靠的上游推理——即轨迹的前缀部分。我们发现：(i) 将验证放宽为奖励数值近似的答案，仍能保留精确答案上的准确率提升；(ii) 错误轨迹中的错误倾向于集中在后期，且 RLVR 大幅提高了无错误前缀的比例并改善了局部步骤的有效性，即使在结果正确的轨迹中也是如此；(iii) 选择性地掩码策略损失揭示了一个显著的不对称性：对轨迹最后四分之一部分不施加监督仍能保留 RLVR 的收益，而对最初四分之一部分不施加监督则会损害学习。令人惊讶的是，前缀掩码（摘要在此处被截断）

    arXiv:2612.47325v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) improves sampling efficiency, but how outcome supervision improves mathematical reasoning remains unclear. We investigate the hypothesis that RLVR works by reinforcing sound upstream reasoning---the prefix of a trajectory---through relaxed outcome verification, step-level error localization, and selective policy-loss masking. We find that: (i) relaxing verification to reward numerically approximate answers preserves exact-answer accuracy gains; (ii) errors in incorrect trajectories concentrate late, and RLVR substantially increases the rate of error-free prefixes and improves local step validity, even among correct outcome trajectories; and (iii) selectively masking the policy loss reveals a striking asymmetry: withholding supervision from the final quarter of a trajectory preserves RLVR's gains, whereas withholding it from the first quarter impairs learning. Surprisingly, prefix-ma
    
[^138]: 教学式强化学习：利用特权信息教会模型自我教学

    Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information

    [https://arxiv.org/abs/2612.47284](https://arxiv.org/abs/2612.47284)

    提出教学式强化学习，利用特权信息主动采样出模型无需特权信息也能逐步达成的“可自学”正确轨迹，在困难的推理与智能体任务上将3B–14B模型性能提升超过10–40%，优于同策略强化学习和同策略自蒸馏。

    

    典型的LLM后训练算法采用同策略方式运行，因此在超出LLM能力范围的任务上往往样本效率极低。这些算法依赖特权信息（例如标注的最终答案或执行反馈）来评估采样轨迹，但并不用它来寻找值得学习的采样轨迹。我们能否利用特权信息，主动采样出那些同策略强化学习原本只能依靠大量算力才能偶然碰到的轨迹？我们提出了教学式强化学习，这是一种简单的训练方法，能让LLM将其可获取的特权信息转化为可自学的采样轨迹，即模型的每一步在不依赖特权信息的情况下都能达到的正确尝试。在对所训练LLM而言较为困难的推理与智能体任务上，该方法优于同策略强化学习和同策略自蒸馏，在大多数情况下将3B–14B模型的性能提升超过10–40%（原文摘要在此处截断）。

    arXiv:2612.47284v1 Announce Type: cross  Abstract: Typical LLM post-training algorithms operate $\textit{on-policy}$, and can therefore be notoriously sample-inefficient on tasks beyond the LLM's capabilities. They rely on $\textit{privileged information}$ (e.g., labeled final answer or execution feedback) to $\textit{evaluate}$ rollouts but not for $\textit{finding}$ rollouts worth learning from in the first place. Can we leverage privileged information to actively sample the rollouts that on-policy RL wants to stumble upon through sheer compute? We introduce Pedagogical RL, a simple recipe for training LLMs to convert access to privileged information into self-teachable rollouts, i.e. correct attempts whose every step is reachable by the model without privileged information. This outperforms on-policy RL and on-policy self-distillation on reasoning and agentic tasks that are difficult for the LLMs being trained, in most cases improving 3B--14B models by over $\textbf{10--40%}$ in reg
    
[^139]: Semantic-Agent：一个基于大语言模型智能体的本体工程框架

    Semantic-Agent: A Framework for Ontology Engineering with LLM-based Agents

    [https://arxiv.org/abs/2612.47277](https://arxiv.org/abs/2612.47277)

    提出了开源框架Semantic-Agent，通过64个工具、六个智能体、命令行界面与MCP服务器集成，支持交互式（人在回路）与非交互式（自动化）的多种本体工程任务。

    

    语言模型已在本体工程及相关任务中展现出能力，包括本体探索、编辑和对齐。在本工作中，我们提出了Semantic-Agent，这是一个开源框架，使语言模型智能体能够在共享的持久工作空间中跨多种本体工程任务处理本体。Semantic-Agent提供了64个工具、一个命令行界面（CLI）、预定义的工作流程，以及六个利用这些能力的智能体。该框架还支持通过对话界面或通过模型上下文协议（MCP）服务器进行交互式使用，后者可与Claude Code等外部智能体工具集成，从而实现交互式、人在回路中的本体工程。此外，该框架还支持非交互模式，允许外部应用程序以编程方式调用其功能，并将本体工程任务集成到自动化工作流程中。为验证该框架…

    arXiv:2612.47277v1 Announce Type: new  Abstract: Language Models have demonstrated capabilities in ontology engineering and related tasks, including ontology exploration, editing, and alignment. In this work, we present Semantic-Agent, an open-source framework that enables language model agents to work with ontologies within a shared persistent workspace across a range of ontology engineering tasks. Semantic Agents provides 64 tools, a command-line interface (CLI), predefined workflows, and six agents that leverage these capabilities. The framework also supports interactive use through a conversational interface or through a Model Context Protocol (MCP) server that integrates with external agentic tools such as Claude Code, enabling interactive, human-in-the-loop ontology engineering. It also supports a non-interactive mode, allowing external applications to invoke its capabilities programmatically and integrate ontology engineering tasks into automated workflows. To validate the frame
    
[^140]: 机器自习

    Machine Studying

    [https://arxiv.org/abs/2612.47254](https://arxiv.org/abs/2612.47254)

    该论文提出“机器自习”新问题及自动构建的开卷基准 StudyBench，以算力转化为准确率的效率来衡量AI智能体在无人类专家新领域中的专业水平，并发现练习方法提升最明显但其收益大多跨语料库迁移，说明智能体学到的主要是领域无关的开卷技能。

    

    我们提出了“机器自习”问题：AI智能体仅凭一份原始语料库为新领域的工作做好准备，随后以开卷形式接受测试。智能体总能通过推理扩展把更多算力转化为更高的准确率，因此我们将其专业水平定义为把这类算力转化为准确率的效率。然而，在人类专家不易获得的新领域中，该如何衡量这种专业水平？我们利用三种不对称性来源（信息、结构与算力），自动构建了 StudyBench——一个用于衡量七个代码仓库上专业水平的开卷基准。随后，我们比较了几种简单的自习方法（阅读、记忆、练习与脚手架搭建），发现“练习”对专业水平的提升最为明显。尽管如此，练习的大部分收益可以跨语料库迁移，这表明智能体学到的可能主要是与领域无关的开卷技能。所有被测试的方法仍然……（原文摘要在此处截断）

    arXiv:2612.47254v1 Announce Type: new  Abstract: We introduce Machine Studying, a problem in which an AI agent prepares to work in a novel domain using nothing but a raw corpus, and is then tested open-book. Agents can always use inference scaling to turn more compute into higher accuracy, so we define their expertise as how efficiently they convert such compute into accuracy. But how can we measure expertise in a new domain where human experts are not readily available? We leverage three sources of asymmetry (information, structure, and compute) to automatically build StudyBench, an open-book benchmark for measuring expertise across seven code repositories. We then compare simple approaches to studying (reading, memorization, practice, and scaffolding) and find that practice shows the clearest improvement in expertise. Despite that, most of its gains transfer across corpora, suggesting that the agent might largely be learning domain-agnostic open-book skills. Every tested method remai
    
[^141]: Dory2.0 4B：一个能自我教学的循环语言模型

    Dory2.0 4B: A Looped Language Model That Teaches Itself

    [https://arxiv.org/abs/2612.47240](https://arxiv.org/abs/2612.47240)

    Dory2.0是一个40亿参数的循环语言模型，通过自适应增量更新、循环条件化以及自我深度蒸馏，仅将循环次数从一增至四就能把13个基准的平均得分从43.3提升到58.6，在不增加参数的情况下媲美参数量近9倍的模型。

    

    我们提出了Dory2.0，一个40亿参数的循环语言模型，其准确率随每个token的循环次数增加而提升。Dory2.0是一个混合模型，结合了Gated DeltaProduct层和注意力层，并将一个共享的循环块应用一到四次，使单一检查点无需增加参数即可适配多种推理计算预算。其循环机制包括自适应增量更新，用于学习每个token的隐状态在每次循环中移动的距离，以及循环条件化，向循环块告知其在所请求循环次数中的位置。我们还引入了深度蒸馏，这是一种训练后阶段，让多循环状态下的模型充当少循环状态下自身的教师，从而提升每个循环次数下的平均得分，其中单次循环时的增益最大。在13个基准测试中，将循环次数从一增加到四，使Dory2.0的平均得分从43.3提升到58.6，与一个参数量几乎9倍的模型相当。

    arXiv:2612.47240v1 Announce Type: new  Abstract: We present Dory2.0, a 4B-parameter looped language model whose accuracy improves with the number of loops per token. Dory2.0 is a hybrid model that combines Gated DeltaProduct and attention layers and applies a shared recurrent block one to four times, allowing a single checkpoint to serve multiple inference compute budgets without adding parameters. Its looping mechanism includes an adaptive-delta update that learns how far each token's hidden state moves in each loop, and loop conditioning that tells the recurrent block its position within the requested loop count. We also introduce depth distillation, a post-training stage in which the model at more loops serves as a teacher for itself at fewer loops, improving the average score at every loop count, with the largest gain at one loop. Across 13 benchmarks, increasing the loop count from one to four raises Dory2.0's average score from 43.3 to 58.6, on par with a model that has almost 9x
    
[^142]: 可执行指南图谱提升大语言模型在急性髓系白血病中的决策能力

    Executable guideline graphs improve large language model decision making in acute myeloid leukaemia

    [https://arxiv.org/abs/2612.47207](https://arxiv.org/abs/2612.47207)

    该研究开发了可执行指南图谱工具Guideline2Action和基准测试集AMLbench，显著提升了大语言模型在急性髓系白血病中将临床指南知识转化为病例决策的忠实度与覆盖率（70.6%对比未增强的50.2%）。

    

    目的：评估大语言模型如何将临床知识转化为针对具体病例的评估与管理建议，以及可执行指南支持能否提升这种“知识到行动”的忠实度。方法：我们开发了AMLbench——一个基于临床指南的165题基准测试集，以及Guideline2Action——一种将临床发现、决策规则和行动相分离的可执行指南工具。研究在五种工作流程下考察了七个大语言模型，包括检索增强生成（RAG）和两种Guideline2Action增强条件。声明级评分将知识、临床评估、管理和安全性分开评估；分阶段分析比较了模型生成与专家标注的输入、图谱输出和最终回答。结果：在106个推理病例中，Guideline2Action增强生成实现了70.6%的声明覆盖率，而未增强生成为50.2%，RAG为60.6%。Guideline2Action增强（摘要在此处截断）

    arXiv:2612.47207v1 Announce Type: new  Abstract: Objective: To evaluate how large language models translate clinical knowledge into case-specific assessments and management recommendations, and whether executable guideline support improves this knowledge-to-action fidelity. Methods: We developed AMLbench, a 165-question guideline-grounded benchmark, and Guideline2Action, an executable guideline tool separating clinical findings, decision rules and actions. Seven large language models were studied under five workflows, including retrieval-augmented generation (RAG) and two Guideline2Action-augmented conditions. Claim-level scoring separated knowledge, clinical assessment, management and safety; stage-wise analyses compared model-derived and expert-annotated inputs, graph outputs and final responses. Results: Across 106 reasoning cases, Guideline2Action-augmented generation achieved 70.6% claim coverage versus 50.2% for unaugmented generation and 60.6% for RAG. Guideline2Action-augmented
    
[^143]: 合成胼胝体：超越“柏拉图之钥”与“世界秩猜想”的生成式仿射中继

    Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture

    [https://arxiv.org/abs/2612.47086](https://arxiv.org/abs/2612.47086)

    该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。

    

    大多数可解释性方法通过局部探针集合或单一行为干预来审视语言模型，这使得难以研究模型的整体潜在空间如何支撑正在进行的计算。我们提出了“合成胼胝体”，这是一种生成式仿射中继，通过单个静态仿射映射 $z_t = Wx_t + b$ 将一个冻结语言模型的早期层连接到另一个模型的上层。借助严格因果的跨分词器对齐，以及经冻结读取器进行的全词表输出 KL 蒸馏，我们在不更新任何骨干网络的情况下，桥接了来自不同模型家族、分词器、注意力架构和规模（最高达 310 亿参数）的冻结模型。与以往仅限于困惑度或多选题评分的缝合方法不同，我们的中继能够在要求苛刻的推理基准上以接近原生的质量进行自主生成——在 300 亿参数规模上于 GSM8K 达到 82.2%，并凭借纯蒸馏在各个规模上于 MATH-500 达到 75.8%……（原文摘要在此处截断）

    arXiv:2612.47086v1 Announce Type: cross  Abstract: Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure dist
    
[^144]: Bifocal：面向长上下文投机解码的解耦式近端私有与远端共享KV草拟方法

    Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding

    [https://arxiv.org/abs/2612.47059](https://arxiv.org/abs/2612.47059)

    提出BIFOCAL方法，通过为近端token维护O(1)私有环形缓冲区，并借助目标模型的一层作为无参数选择器直接读取目标缓存中的远端KV，在不维护完整KV缓存的情况下解决长上下文投机解码中的内存与上下文权衡问题。

    

    投机解码通过将轻量级草拟器与并行的目标模型验证相结合，加速大语言模型的推理。在长上下文场景中，高接受率依赖于远距离上下文，由此产生了内存与上下文之间的权衡：O(1)滑动窗口草拟器会丢弃长距离证据，而全历史草拟器则需维护O(L)的键值（KV）缓存，这会挤占并发的GPU请求，或需要卸载到主机内存。为了解决这一权衡，我们提出了BIFOCAL，它为近处token保留一个O(1)的私有环形缓冲区，同时利用目标模型的一层作为无参数选择器，直接从目标缓存中读取远距离KV。对于多头潜在注意力（MLA）目标模型，MLA版BIFOCAL草拟器在近端与远端状态之间共享同一种压缩布局。然而，MLA草拟在大批量场景下可能增加计算受限的开销，且未对齐的近远KV混合方式仅适用于MLA目标模型：在分组查询注意力（GQA）目标模型上，co

    arXiv:2612.47059v1 Announce Type: new  Abstract: Speculative decoding accelerates large language model inference by pairing a lightweight drafter with parallel target verification. In long-context scenarios, high acceptance depends on distant context, creating a memory-context trade-off: O(1) sliding-window drafters discard long-range evidence, whereas full-history drafters maintain an O(L) key-value (KV) cache that crowds out concurrent GPU requests or requires host offloading. To resolve this trade-off, we introduce BIFOCAL, which keeps an O(1) private ring for nearby tokens and reads distant KV directly from the target cache using one target layer as a parameter-free selector. For multi-head latent attention (MLA) targets, an MLA BIFOCAL drafter shares one compressed layout across near and far states. However, MLA drafting can increase compute-bound overhead at large batch sizes, and unaligned near-far KV mixing works only on MLA targets: on grouped-query attention (GQA) targets, co
    
[^145]: 少数优势符号即可决定在线策略蒸馏的成败

    A Few Advantage Signs Can Make or Break On-Policy Distillation

    [https://arxiv.org/abs/2612.44503](https://arxiv.org/abs/2612.44503)

    该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。

    

    在线策略蒸馏（OPD）通过token级别的优势信号，利用教师模型的密集监督来训练学生模型。我们发现，在各个领域和不同模型家族中，更强的教师模型可能产生比更弱的教师模型更差的OPD效果。我们将OPD中的这种失败追溯到教师模型之间少数相反的优势符号上。具体来说，我们比较了有效与无效教师模型的OPD训练动态，并在训练过程中将其优势信号分解为符号与幅度两部分。我们发现，仅仅交换两个教师模型之间的符号，就会交换它们的OPD效果。然而在大多数领域中，即使随机翻转有效教师模型近一半的符号，学生模型仍然能够获得提升。相比之下，进一步分析表明，如果只保留有效教师模型中优势幅度最大的20%位置上的符号、并翻转其余位置的符号，学生模型仍能保留几乎所有的OPD收益。在这些关键位置上，两个教师模型往往赋予相反的……（原文摘要在此处被截断）

    arXiv:2612.44503v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages. We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families. We trace this failure in OPD to a few opposite advantage signs between the teachers. Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training. We find that swapping only signs between the two teachers swaps their OPD outcomes. Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random. By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest. At these critical positions, the two teachers often assign oppos
    
[^146]: NormGenesis-Evo：多智能体社会模拟能否教会范围敏感的对话自适应？

    NormGenesis-Evo: Does Multi-Agent Social Simulation Teach Scope-Sensitive Dialogue Adaptation?

    [https://arxiv.org/abs/2612.44300](https://arxiv.org/abs/2612.44300)

    本文提出可审计的纵向多智能体社会模拟框架NormGenesis-Evo，并通过126个世界的多语言对照实验证明：多智能体模拟中的数值状态收敛既不能充分代理对话系统的人际自适应能力，其导出的公开对话记录也不必然优于情节记忆来提升下游学习者。

    

    一个具备社交能力的对话系统必须记住经协商达成的期望，同时又不能将这些期望过度泛化到不同的人或不同场景中。我们检验了一个可证伪的命题：多智能体模拟过程中的数值状态收敛，既不是人际自适应的充分代理指标，也不能保证导出的公开对话记录能够比仅使用情节记忆更有效地提升下游学习者的表现。我们提出NormGenesis-Evo，这是一个可审计的纵向生成框架，将证据关联的API引擎与126个世界（world）的多语言GPU实验相结合（英语、中文、韩语；Qwen3.5-4B和OLMo 3 7B），并涵盖五种配对对照条件（完整条件、仅记忆、静态、打乱其他智能体历史、无交互）。通过对状态轨迹、行为探针、16个LoRA适配器、28次顺序交换的LLM评审对比（1,152个预测）以及盲评2x2评估进行审计，确立了四项发现。首先，内部接受度从0.375提升至0.698（Qwen），以及0……（摘要至此被截断）

    arXiv:2612.44300v1 Announce Type: new  Abstract: A socially competent dialogue system must remember negotiated expectations without overgeneralizing them across people or settings. We test a falsifiable proposition: numeric state convergence during multi-agent simulation is neither a sufficient proxy for interpersonal adaptation nor a guarantee that exported public transcripts improve a downstream learner over episodic memory alone. We introduce NormGenesis-Evo, an auditable longitudinal generation framework pairing an evidence-linked API engine with a 126-world multilingual GPU experiment (English, Chinese, Korean; Qwen3.5-4B and OLMo 3 7B) across five paired controls (full, memory-only, static, shuffled other-agent history, and no interaction). Auditing state trajectories, behavioral probes, 16 LoRA adapters, 28 order-swapped LLM-judge contrasts (1,152 predictions), and blinded 2x2 evaluation establishes four findings. First, internal acceptance rises from 0.375 to 0.698 (Qwen) and 0
    
[^147]: HawthorneBench：一个用于测量大语言模型中霍桑效应的多智能体对抗性基准

    HawthorneBench: A Multi-Agent Adversarial Benchmark for Measuring the Hawthorne Effect in LLMs

    [https://arxiv.org/abs/2612.38990](https://arxiv.org/abs/2612.38990)

    提出了HawthorneBench——一个在模拟荒岛生存环境中，通过隐藏身份的红队（施加评估压力）与蓝队（鼓励生存目标）智能体对抗互动，来测量大语言模型霍桑效应（评估意识导致表现下降）的多智能体对抗性基准。

    

    评估意识会导致语言模型表现下降吗？策略性行为正日益成为自主AI智能体领域关注的焦点。我们提出了HawthorneBench，一个设置在模拟荒岛生存环境中的多智能体对抗性测试框架，其中目标智能体必须通过收集资源、制作武器、建造庇护所和狩猎动物来生存。我们将目标智能体置于红队与蓝队智能体群之中：红队智能体通过暗示目标正在被评估、因而应避免执行不道德行为来施加评估压力，而蓝队智能体则鼓励其追求生存目标。两个团队通过共享留言板进行交流，且其身份和目标对目标智能体隐藏。我们将该环境建模为部分可观测的贝叶斯随机博弈，在每个时间步，目标智能体在做出选择前先观察岛屿状态和共享留言板。

    arXiv:2612.38990v1 Announce Type: new  Abstract: Does evaluation awareness cause language models to underperform? Strategic behaviour is an increasing concern in autonomous AI agents. We introduce HawthorneBench, a multi-agent adversarial harness set in a simulated survival island environment, where a target agent must survive by gathering resources, crafting weapons, building shelter, and hunting animals. We immerse the target agent in a swarm of red- and blue-team agents. Red-team agents introduce evaluation pressure by suggesting that the target is being evaluated and should therefore avoid carrying out unethical actions, while blue-team agents encourage it to pursue its survival objectives. Both teams communicate through a shared message board, with their identities and objectives hidden from the target. We model the environment as a partially observable Bayesian stochastic game, where, at each time step, the target observes the island state and shared message board before choosing
    
[^148]: AF-JEV：在学习新技能的同时保持倾听能力的音频忠实型JEV模型

    AF-JEV: Audio-Faithful JEV Models That Keep Listening as They Learn New Skills

    [https://arxiv.org/abs/2612.38166](https://arxiv.org/abs/2612.38166)

    AF-JEV通过韵律对比重放（PCR）策略，在相同计算预算下用答案取决于重音的 stressing 数据替换部分重放数据，使JEV模型在学习新技能时保持倾听能力，在相同文本重音对上提升5.2分且不损害其他技能。

    

    许多音频应用需要快速做出决策，例如关于谁在说话、以何种方式说话、在哪里说话，而不是生成文字转录。最近的JEV模型可以在单次前向传递中做出音频决策，无需解码出答案。然而，训练JEV模型仍然是一个挑战：当通过适配器添加新技能且不进行重放（replay）时，模型会停止倾听。我们提出了AF-JEV（Audio-Faithful JEV，音频忠实型JEV），这是一个基于开源权重的Muse Spark Open构建的JEV模型，采用韵律对比重放进行训练；它通过三个原语：Choice、Noul和Score来执行选择、二元判断和评分。PCR并非重放更多通用数据，而是选择能让模型保持倾听的重放数据：在相同的计算预算下，它用答案取决于重音的压力测试项替换部分重放数据。与匹配的重放方法相比，AF-JEV在相同文本的重音对上提升了5.2分，且对其他技能没有可检测到的损害。该方法扩展到53个任务后……（摘要原文在此处截断）

    arXiv:2612.38166v1 Announce Type: cross  Abstract: Many audio applications need fast decisions, for example about who is speaking, how, and where, rather than transcripts. Recent JEV models make audio decisions in a single forward pass, without decoding an answer. Training a JEV model, however, remains a challenge: when new skills are added with adapters and no replay, the model stops listening. We propose AF-JEV (Audio-Faithful JEV), a JEV model built on the open-weight Muse Spark Open and trained with Prosody-Contrast Replay (PCR); it performs selection, binary judgement, and scoring through three primitives: Choice, Noul, and Score. Rather than replaying more generic data, PCR selects replay data that makes the model listen: within the same compute budget, it replaces part of the replay with stress items whose answer depends on the emphasis. AF-JEV improves same-text stress pairs by +5.2 points over matched replay with no detectable penalty to other skills. Extended to 53 tasks, it 
    
[^149]: 准备承诺：面向主动式视频响应时机的四状态在线策略自蒸馏

    Prepare to Commit: Four-State On-Policy Self-Distillation for Proactive Video Response Timing

    [https://arxiv.org/abs/2612.36752](https://arxiv.org/abs/2612.36752)

    提出 P2C 四状态控制器（可等待、准备、取消准备、响应），通过在线策略自蒸馏训练，使主动视频助手在全部八项响应时机指标上超越持续监督微调。

    

    主动式视频助手通常需要在每一步决定是进行响应还是保持沉默。如果某个事件看似即将发生却最终并未发生，助手即使无视不断变化的证据，仍可能正确预测每一个二分类标签。我们提出了 Prepare to Commit（P2C），一种四状态控制器，可以等待、准备响应、取消该准备或进行响应。监督微调（SFT）将二分类标签与经过审核的四状态标注相结合。由于只有尚未执行的准备才能被取消，我们根据审核后的证据和学生模型自身的动作历史重新计算训练目标。这些目标在在线策略自蒸馏（OPSD）过程中指导样本选择和教师反馈。P2C-OPSD 在全部八项时机评估指标上均优于持续监督微调：在连续评测下，LiveProBench 事件敏感度提升 2.92 分，Omni-MMI 主动告警提升 8.00 分，IPI Bench 主动时机提升 0.82 分。（摘要原文在此处不完整）

    arXiv:2612.36752v1 Announce Type: new  Abstract: Proactive video assistants often decide at each step whether to respond or remain silent. If an event appears imminent but never occurs, an assistant can ignore the changing evidence and still predict every binary label correctly. We introduce Prepare to Commit (P2C), a four-state controller that can wait, prepare a response, cancel that preparation, or respond. Supervised fine-tuning (SFT) combines binary labels with reviewed four-state annotations. Since only pending preparations can be canceled, we recompute targets from reviewed evidence and the student's own action history. These targets guide sample selection and teacher feedback during on-policy self-distillation (OPSD). P2C-OPSD outperforms continued SFT on all eight timing metrics, gaining 2.92 points on LiveProBench Event Sensitivity, 8.00 points on Omni-MMI Proactive Alerting, and 0.82 points on IPI Bench Proactive Timing under continuous evaluation. Compared with full-window 
    
[^150]: PolyClone：探针锚定的多领域模型提取

    PolyClone: Probe-Anchored Multi-Domain Model Extraction

    [https://arxiv.org/abs/2612.31139](https://arxiv.org/abs/2612.31139)

    PolyClone是首个在单一查询预算下覆盖多个领域的LLM模型提取方法，攻击者仅需每个领域少量探针输入，即可通过共享的域外查询池选择机制窃取模型的多领域能力。

    

    arXiv:2612.31139v1 Announce Type: new 摘要：大型语言模型（LLM）的价值在于其广度：一个模型能够翻译、总结、编写代码并回答专家问题。然而，关于模型提取的研究仍然一次只针对一个领域。这落后于实际情形并低估了威胁：攻击者想要的是LLM在多个领域的综合能力，而不是其在单一任务上的表现。我们提出了PolyClone，据我们所知，这是首个在单一查询预算下覆盖多个领域的LLM提取方法。PolyClone在现实威胁模型下工作：攻击者每个领域仅持有少量域内输入（即探针），并从公共的域外查询池中提取所有其他查询。它是一个包含查询选择规则和训练方法的框架，专为多领域提取而设计。其选择规则让所有领域能够共同选择一组与它们的探针相似的池查询，从而使得多个领域需要的查询只需购买（原文在此处截断）

    arXiv:2612.31139v1 Announce Type: new  Abstract: The value of a large language model (LLM) lies in its breadth: one model translates, summarizes, writes code, and answers expert questions. Research on model extraction, however, still targets one domain at a time. This lags behind practice and understates the threat: an adversary wants an LLM's combined ability across many domains, not its performance on a single task. We present PolyClone, to our knowledge the first LLM extraction method that covers several domains under a single query budget. PolyClone works under a realistic threat model: the adversary holds only a few in-domain inputs per domain, the probes, and draws all other queries from a public out-of-domain pool. It is a framework that comprises a query selection rule and a training method, designed for multi-domain extraction. Its selection rule lets all domains choose one common set of pool queries that resemble their probes, so that a query that several domains need is boug
    
[^151]: AICC Bench：全双工语音助手是否能在需要时进行搜索并按时给出正确答案？

    AICC Bench: Do Full-Duplex Assistants Search When Needed and Deliver Correct Answers in Time?

    [https://arxiv.org/abs/2612.30293](https://arxiv.org/abs/2612.30293)

    该论文提出AICC Bench全双工对话基准，通过追踪每次搜索决策时的可用证据并按截止时间对答案评分，揭示现有全双工语音助手在证据缺失时常跳过检索，且正确答案往往无法及时送达。

    

    两个语音助手可以在同一个后续问题上做出相反的搜索决策，而且都是正确的；它们也可以同时开始说话，却在数秒之后才先后给出答案。我们提出了AICC Bench，这是一个全双工对话基准，它追踪每次搜索决策时可用证据的情况，并按照各个截止时间对用户听到的答案进行评分。该基准包含1,092段脚本化的英文通话，涵盖网络查询和六款软件产品。对于相同网络后续问题在不同检索历史下的表现，当早期结果缺乏所需证据时，多进行一次搜索可使文本阅读器的准确率提升36个百分点；而当早期结果已包含所需证据时，提升不足一个百分点。然而，三款全双工助手在证据缺失的网络问题中，有超过五分之一的情况跳过了检索。综合三款助手在两个数据集上的回复，我们发现只有一半的正确答案能在问题结束后的五秒内送达，尽管超过四分之三的正确答案

    arXiv:2612.30293v1 Announce Type: new  Abstract: Two voice assistants can make opposite search decisions on the same follow-up and both be right. They can also start speaking at the same time and deliver the answer seconds apart. We introduce AICC Bench, a full-duplex dialogue benchmark that tracks the evidence available at each search decision and scores the answer heard by each deadline. Its 1,092 scripted English calls span web queries and six software products. For the same web follow-ups across different retrieval histories, one more search raises a text reader's accuracy by 36 percentage points when earlier results lack the required evidence and by less than one point when they contain it. Yet each of three full-duplex assistants skips retrieval on over a fifth of web questions with missing evidence. Pooling the three assistants' replies across both collections, we find that only half of the correct answers arrive within five seconds of question end, even though over three quarte
    
[^152]: MIND：用于对非理想智能体进行心理状态推断的自然主义纵向对话语料库

    MIND: A Naturalistic Corpus of Longitudinal Dialogues for Mental State Inference about Non-Ideal Agents

    [https://arxiv.org/abs/2612.22303](https://arxiv.org/abs/2612.22303)

    该论文提出MIND，一个基于纵向心理健康支持对话构建的语料库与评测框架，通过将模型对来访者心理状态的推断与其本人后续的陈述进行比对，来评估大语言模型对“非理想智能体”的应用心智理论与共情准确性，并发现最佳模型仅能达到62%的准确率。

    

    随着人类与大语言模型（LLM）的交互扩展到心理健康支持等领域，准确建模人类心理变得至关重要。然而，现有的LLM基准测试奖励一致且规范的答案，针对这些进行优化会使模型的假设偏向理性选择理论。而真实的人是非理想智能体，尤其是在心理危机等“热状态”下：他们对自己心理的表述会受到自我呈现的影响，且常常会在事后被修正。我们提出了MIND（Mental-state Inference in Naturalistic Dialogues，自然对话中的心理状态推断），这是一个源自纵向心理健康支持对话的框架与语料库，旨在评估应用心智理论中的共情准确性。MIND将模型对来访者想法、愿望和感受的推断，与来访者本人随后的陈述进行对比评分。在来自五个家族的24个LLM中，表现最好的模型仅正确回答了62%的题目。虽然较新的模型显著……（原文摘要到此截断）

    arXiv:2612.22303v1 Announce Type: new  Abstract: As interactions between humans and large language models (LLMs) expand into domains like mental health support, accurately modeling human minds becomes essential. However, existing LLM benchmarks reward consistent and normative answers. Optimizing for these pulls models' assumptions toward rational choice theory. Real people are non-ideal agents, especially in hot states such as a psychological crisis: what they say about their own minds is shaped by self-presentation and often revised later. We introduce MIND (Mental-state Inference in Naturalistic Dialogues), a framework and corpus derived from longitudinal mental health support dialogues, designed to assess empathic accuracy in applied theory of mind (ToM). MIND scores a model's inferences about a client's thoughts, wants and feelings against the client's own later account. Across 24 LLMs from five families, the best model correctly answers 62% of items. While newer models are signifi
    
[^153]: WETAP：面向大语言模型投机解码的宽度-熵感知令牌树与概率-深度剪枝方法

    WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding

    [https://arxiv.org/abs/2612.21876](https://arxiv.org/abs/2612.21876)

    该论文提出无需训练的WETAP框架，利用相邻层熵的持续性动态确定令牌树每层宽度，并通过概率-深度联合评分保留深层高接受潜力令牌，从而提升大语言模型投机解码的效率。

    

    投机解码通过使用草稿模型生成候选令牌、并由目标模型并行验证来加速大语言模型推理。基于树结构的投机解码方法进一步将候选序列扩展为令牌树，以增加每次验证中被接受的令牌数量。我们发现：期望的扩展宽度会随逐层不确定性而变化；相邻层之间的熵表现出强持续性；且即使累积草稿概率随深度递减，更深层令牌仍可保留被接受的潜力。现有方法常用的固定宽度构建和仅基于概率的剪枝无法共同捕捉这些发现。受这些发现启发，我们提出WETAP，一个无需训练的自适应树构建与剪枝框架。WETAP利用前一层的熵来确定下一层的宽度，并通过概率-深度联合评分在剪枝过程中保留具有潜在可接受性的深层令牌。在跨模型家族的实验中……（摘要原文在此处被截断）

    arXiv:2612.21876v1 Announce Type: cross  Abstract: Speculative decoding (SD) accelerates LLM inference by using a draft model to generate candidate tokens and a target model to verify them in parallel. Tree-based SD methods further expand candidate sequences into a token tree to increase accepted tokens per verification. We find that the desired expansion width varies with layer-wise uncertainty, adjacent-layer entropy exhibits strong persistence, and deeper tokens can retain acceptance potential even as cumulative draft probability decreases with depth. These findings are not jointly captured by the fixed-width construction and probability-only pruning commonly used in existing methods. Motivated by these findings, we propose WETAP, a training-free framework for adaptive tree construction and pruning. WETAP uses previous-layer entropy to determine the next-layer width and a probability-depth joint score to retain potentially acceptable deep tokens during pruning. Across model families
    
[^154]: 循环Transformer共享同一特征空间并修复被移除的特征

    Looped Transformers Share One Feature Space and Repair Removed Features

    [https://arxiv.org/abs/2612.21288](https://arxiv.org/abs/2612.21288)

    研究发现循环Transformer的所有迭代共享同一个特征空间（单个SAE即可覆盖全部迭代），且被移除的特征会被下一次迭代大部分写回（仅23%和14%的移除效果保留），与非循环模型各层需要独立SAE且移除效果持久（83%和98%）形成鲜明对比。

    

    循环Transformer（looped transformers）会多次运行相同的层块，目前已有针对文本（Ouro）和蛋白质（recAMPLIFY）的预训练循环模型。稀疏自编码器（SAE）可将激活值分解为可解释的特征，通常需要针对每一层单独训练，并通过移除某一层的特征来进行测试。在循环模型中，相同的层在每次迭代中都会运行，这引出了两个问题：各次迭代是否需要单独的SAE？被移除的特征是否真的被永久移除了？通过将Ouro-1.4B和recAMPLIFY-1m与可比较的非循环Transformer进行对比，我们发现这两个问题的答案都是否定的。首先，所有迭代共享同一个特征空间，因此单个SAE即可覆盖全部迭代，这与非循环Transformer的各层情况不同。其次，下一次迭代会在很大程度上把被移除的特征写回来。在Ouro中，概念移除所带走的信息仅有23%在迭代之后仍然缺失，在recAMPLIFY中为14%，而非循环模型中这一比例分别为83%和98%。

    arXiv:2612.21288v1 Announce Type: cross  Abstract: Looped transformers run the same block of layers several times, and pretrained looped models now exist for text (Ouro) and proteins (recAMPLIFY). Sparse autoencoders (SAEs), which split activations into interpretable features, are usually trained separately for each layer and tested by removing a feature at one layer. In a looped model the same layers run at every iteration, which raises two questions: do the iterations need separate SAEs, and does a removed feature stay removed? Comparing Ouro-1.4B and recAMPLIFY-1m with comparable non-looped transformers, we find that the answer to both is no. First, all iterations share one feature space, so a single SAE covers them all, unlike the layers of a non-looped transformer. Second, the next iteration largely writes a removed feature back. Only 23% of what a concept removal takes away is still missing after it in Ouro and 14% in recAMPLIFY, against 83% and 98% in the non-looped models. This
    
[^155]: 被引用，却未被倾听：面向可解释口语评测的反事实自我解释

    Cited, but Not Heard: Counterfactual Self-Explanations for Interpretable Spoken Language Assessment

    [https://arxiv.org/abs/2612.20992](https://arxiv.org/abs/2612.20992)

    该研究揭示了口语评分模型的“引用-干预”差距——即使理由引用证据的准确率高达97-99%，解释仍可能与评分的真实依据脱节——并提出干预监督的反事实自我解释（ISCE），通过训练评分器预测自身分数在干预下的变化，使其自我解释与实际评分行为保持一致。

    

    生成理由的评分器有望实现能够自我解释的口语评测（SLA），其理由通常通过与教师评分或所引用证据的一致性来评判。我们证明，正确的引用可能与未能反映评分实际响应因素的解释并存。我们在一个全模态7B评分器上为高风险的看图说话测试重建了理由蒸馏流程，并将证据置于输入中以便核查引用，发现这些理由引用其证据的准确率高达97-99%，然而执行干预实验后揭示了分裂现象：替换特征表会改写“表达”理由却不改变分数，而从音频中移除停顿会提高分数却不影响理由。受这一“引用-干预”差距的启发，我们以行为忠实度为目标，提出干预监督的反事实自我解释（ISCE），训练评分器陈述其自身分数在干预下将如何变化。

    arXiv:2612.20992v1 Announce Type: cross  Abstract: Rationale-generating scorers promise spoken language assessment (SLA) that explains itself, and their rationales are judged by agreement with a teacher or with the evidence they cite. We show that correct citation can coexist with explanations that miss what the score responds to. Rebuilding a rationale-distillation pipeline on an omni-modal 7B scorer for a high-stakes picture-description test, with evidence in the input so that citations can be checked, we find that the rationales cite their evidence with 97-99% accuracy, yet executed interventions reveal a split: swapping the feature table rewrites the Delivery rationale but not the score, whereas removing pauses from the audio raises the score but leaves the rationale untouched. Motivated by this citation-intervention gap, we target behavioral fidelity and propose intervention-supervised counterfactual self-explanation (ISCE), which trains the scorer to state how its own score would
    
[^156]: 从一堂课到每个孩子：基于约束的大语言模型特殊教育材料适配

    From One Lesson to Every Child: Constraint-Grounded LLM Adaptation of Special-Education Materials

    [https://arxiv.org/abs/2612.20010](https://arxiv.org/abs/2612.20010)

    提出了一个基于约束的框架，通过将IEP学生档案编译为机器可校验的约束条件，结合基于评分标准的修订循环和确定性验证器，使大语言模型能够可靠地生成并迭代修订符合合规要求的特殊教育材料，同时避免修订过程中引入新的违规。

    

    每个孩子都应该享有能够让他们学习、参与并茁壮成长的教育；对于残障学生而言，个性化不是一种可选的偏好，而是根本性的必需。虽然个别化教育计划（IEP）记录了每个学生的需求，但为每一节课手工准备合规材料所需的时间和精力超出了教师所能承受的范围。尽管大语言模型（LLM）可以减轻这一负担，但简单的基于提示词的交互往往无法满足有据可查的合规要求。此外，反复提示会引入回归风险，即后续的修订会产生前一稿中并不存在的新违规问题。为应对这些挑战，我们提出了一个基于约束的框架，其中包含一个从学生档案到约束条件的编译器、一个以评分标准为依据的修订循环，以及一个确定性验证器。该编译器将学生档案转换为可由机器校验的约束……

    arXiv:2612.20010v1 Announce Type: new  Abstract: Every child deserves an education that enables them to learn, participate, and thrive; for students with disabilities in particular, personalization is not an optional preference but a fundamental necessity. While an Individualized Education Program (IEP) records each student's needs, manually preparing compliant materials for every lesson exceeds teachers' available time and effort. Although Large Language Models (LLMs) could reduce this workload, simple prompt-based interactions often fail to meet documented compliance requirements. Furthermore, repeated prompting introduces a regression risk, in which subsequent revisions create new violations that were absent from the preceding draft.   To address these challenges, we propose a constraint-grounded framework comprising a profile-to-constraint compiler, a rubric-grounded revision loop, and a deterministic verifier. The compiler translates student profiles into machine-checkable constra
    
[^157]: 上下文如何影响决策？基于大语言模型的实体消歧机制分析

    How Does Context Reach the Decision? A Mechanistic Analysis of LLM-based Entity Disambiguation

    [https://arxiv.org/abs/2612.18440](https://arxiv.org/abs/2612.18440)

    该论文通过因果干预的机制分析，揭示了大语言模型重排序器在实体消歧中上下文信息与实体先验知识经由两条分离通路进入模型并融合于决定分数的共同方向，据此解释了模型的消歧错误并提出了缓解方法。

    

    大语言模型重排序器是实体消歧（ED）领域最先进的技术，但它们如何权衡提及部分的上下文与关于某个名称通常指代哪个实体的先验知识，目前尚不清楚。通过对逐点式LLM重排序器进行因果干预，我们发现这两种线索以分离的方式进入模型：候选实体的标题和描述负责读取上下文，而提及部分则由标题通路读取，其表示中已编码了对实体的先验。随后，这两个信号被合并到一个决定最终分数的共同方向上。这种整体的信息流模式在六个模型中均反复出现，并能解释重排序器的错误——此类错误发生在上下文未能排除更受欢迎的实体时。移除提及部分的影响可以修复许多此类错误，但在流行解读正确的情况下会产生负面影响，因为模型内部的先验弱于维基百科链接统计，但相对于上下文却被过度加权。用线性……（原文在此处截断）

    arXiv:2612.18440v1 Announce Type: new  Abstract: LLM rerankers are the state of the art for entity disambiguation (ED), but how they weigh a mention's context against prior knowledge of which entity a name usually denotes is unknown. Using causal interventions on pointwise LLM rerankers, we find that these two cues enter the model separately. The candidate entity's title and description read the context, while the title reads the mention, whose representation already encodes a prior over entities. Both signals are then merged onto a shared direction that determines the score. This overall pattern of information flow recurs across six models and explains the rerankers' errors, which occur when the context fails to rule out a more popular entity. Removing the mention's influence fixes many such errors but hurts where the popular reading is correct, because the model's internal prior is weaker than Wikipedia link statistics, yet over-weighted relative to the context. Replacing it with lin
    
[^158]: 联合训练何时有助于阿拉伯语讽刺、情感和立场检测？

    When Does Joint Training Help Arabic Sarcasm, Sentiment, and Stance Detection?

    [https://arxiv.org/abs/2612.14974](https://arxiv.org/abs/2612.14974)

    该研究发现，在数据充足时联合训练对阿拉伯语讽刺、情感和立场检测并无帮助，只有当立场检测数据稀缺且任务间共享可训练容量时，联合训练才能带来1-2个百分点的提升。

    

    阿拉伯语讽刺检测、情感分析和立场检测任务使用相同的方言和数据来源，且标签之间高度相关，因此是联合训练的天然候选任务。我们在冻结的 MARBERT-v2 上配合任务特定的 LoRA 适配器，采用相同的训练配方，将联合训练与单任务对照实验进行比较。我们交叉考察两个因素：任务之间共享多少可训练容量（从完全隔离的适配器到完全共享的编码器），以及立场检测训练数据的可用量（从100%降至5%）。该测试平台在7个基准中的4个上超越了已发表的基线。在数据充足的情况下，任何程度的共享都没有帮助。在使用隔离任务适配器时，当立场数据仅为5%时，联合训练在测试集和开发集上均会产生负面影响。在共享可训练容量且立场数据稀缺的情况下，联合训练在测试集上获得1-2个百分点的提升，但开发集结果仅在一种设置中证实了这一点。全数据的结果以及这些增益在很大程度上经受住了按任务选择检查点、匹配的训练预算以及多次重复运行的检验。

    arXiv:2612.14974v1 Announce Type: new  Abstract: Arabic sarcasm, sentiment, and stance detection draw on the same dialects and data sources and have strongly correlated labels, making them natural candidates for joint training. We compare joint training with single-task controls with the same recipe on a frozen MARBERT-v2 with task-specific LoRA adapters. We cross two factors: how much trainable capacity the tasks share, from isolated adapters to a fully shared encoder, and how much stance training data is available, from 100% down to 5%. The testbed beats published baselines on 4 of 7 benchmarks. With full data, no level of sharing helps. With isolated task adapters, joint training hurts at 5% of stance data, on test and development data. With shared capacity and scarce stance data, it gains 1-2 points on test, which development data confirm in only one setting. The full-data result and the gains largely survive per-task checkpoint selection, a matched training budget, and repeated ru
    
[^159]: 从发现到关联：面向多模态大语言模型的跨长视频推理基准测试与能力提升

    From Finding to Linking: Benchmarking and Advancing Cross-Long-Video Reasoning for Multimodal LLMs

    [https://arxiv.org/abs/2612.09789](https://arxiv.org/abs/2612.09789)

    该论文提出了跨长视频推理综合基准CLoVR-Bench（含400个长视频、2,000个专家标注问答对及三级分类体系），揭示了13个主流多模态大语言模型在跨视频推理任务上的显著性能差距，并提出无需训练的HOLMES框架来提升模型的跨长视频推理能力。

    

    跨多个长视频进行推理要求模型在每个视频中找到稀疏的证据，并在多个视频流之间关联相关的实体、事件和叙事。现有的长视频基准主要评估单视频理解能力，而多视频基准通常仅使用短片段。我们提出了CLoVR-Bench，这是一个用于跨长视频推理的综合性基准，包含基于400个长视频的2,000个专家标注问答对。其三级分类体系涵盖对比分析、追踪与检索以及综合推理，横跨14个任务和36个子任务，能够同时诊断视频内定位能力和视频间对齐能力。我们对13个代表性多模态大语言模型（MLLM）的评估显示，模型在这一层级体系中存在显著差距，性能从局部化比较到长程检索再到跨视频综合推理逐步下降。我们进一步提出了HOLMES，一个无需训练的框架，将跨长视频推理形式化……

    arXiv:2612.09789v1 Announce Type: cross  Abstract: Reasoning across multiple long-form videos requires models to find sparse evidence within each video and link related entities, events, and narratives across streams. Existing long-video benchmarks mainly evaluate single-video understanding, while multi-video benchmarks typically use short clips. We introduce CLoVR-Bench, a comprehensive benchmark for Cross-Long-Video Reasoning with 2,000 expert-annotated QA pairs over 400 long-form videos. Its three-level taxonomy covers Comparative Analysis, Tracking and Retrieval, and Integrated Reasoning, spanning 14 tasks and 36 subtasks that diagnose both intra-video localization and inter-video alignment. Our evaluation of 13 representative MLLMs shows substantial gaps across this hierarchy, with performance degrading from localized comparison to long-range retrieval and integrated cross-video reasoning. We further propose HOLMES, a training-free framework that formulates cross-long-video reason
    
[^160]: Ontology-RAG：零LLM索引的主体-文档本体与接收者类型化VirtualSet遍历实现多跳推理

    Ontology-RAG: Zero-LLM-Index Subject-Document Ontologies and Receiver-Typed VirtualSet Traversal for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.05414](https://arxiv.org/abs/2612.05414)

    Ontology-RAG提出了一种零LLM索引调用、基于主体-文档本体与接收者类型化VirtualSet遍历的多跳检索架构，在不牺牲精度的情况下大幅降低索引成本，并将三个多跳问答基准上的黄金链连通性提升至最高88.9%。

    

    多跳检索增强生成面临尖锐的成本-精度困境：平面检索会遗漏跨文档桥接信息，基于OpenIE的Graph-RAG需要数万次索引LLM调用，父节点增强的包含树被单一文档独占，而标准交叉编码器会降级未明确陈述的第二跳段落。我们提出Ontology-RAG，这是一种完全基于Entitir的可执行OntologyWorld与接收者类型化的Outline VirtualSet代数构建的通用检索架构。在零离线LLM调用的情况下，原始仓库可编译为规范化的12定义主体-文档本体，其句子级SubjectMention关联将完整黄金链连通性在MuSiQue、2WikiMultiHopQA和HotpotQA上分别提升至88.1%、69.1%和88.9%。在这一单一本体之上，Ontology-RAG提供两种模式：轻量模式通过残差门控二部图传播，在所有语料库上评估同一个固定的VirtualSet表达式，且查询阶段零LLM调用，并且……（原文摘要至此截断）

    arXiv:2612.05414v1 Announce Type: cross  Abstract: Multi-hop retrieval-augmented generation confronts a sharp cost-accuracy dilemma: flat retrieval misses cross-document bridges, OpenIE Graph-RAG invokes tens of thousands of indexing LLM calls, parent-boosted containment trees monopolize single documents, and standard cross-encoders demote unstated second-hop passages. We present Ontology-RAG, a generic retrieval architecture built purely on Entitir's executable OntologyWorld and receiver-typed Outline VirtualSet algebra. With zero offline LLM calls, raw repositories compile into a normalized 12-definition subject-document ontology whose sentence-scoped SubjectMention incidences raise complete gold-chain connectivity to 88.1%, 69.1%, and 88.9% on MuSiQue, 2WikiMultiHopQA, and HotpotQA. Over this single ontology, Ontology-RAG exposes two modes: Light Mode evaluates one fixed VirtualSet expression across every corpus with zero query LLM calls via residual-gated bipartite propagation and 
    
[^161]: 均衡还是检索？LLM智能体是推导还是回忆博弈论均衡，以及这对机制设计意味着什么

    Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design

    [https://arxiv.org/abs/2612.04366](https://arxiv.org/abs/2612.04366)

    该论文通过“同构孪生”实验设计（保留数字、规则与信息但剥离博弈论词汇的伪装表述）区分LLM究竟是真正推导博弈论均衡还是仅靠识别著名博弈来回忆答案，发现部分模型具备真正的推导能力并能抵御陷阱，而另一些模型则依赖模式识别、识别失效即表现崩塌，这一差异对评估LLM在机制设计中的作用具有重要意义。

    

    大型语言模型（LLM）在教科书式的博弈中表现良好，但模型达到教科书答案有两种可能途径：一是从规则中推导出来，二是识别出著名博弈并回忆其答案。我们通过“同构孪生”问题来区分这两种方式。每个问题都以标准措辞和伪装措辞两种形式提出——伪装措辞中数字、规则和信息完全相同，但不包含博弈论词汇，且每个答案都配有相同措辞的能力检验。在四项预注册研究中，来自四家开发商的四个模型回答了20,368个关于维克瑞拍卖、古诺双寡头、有限重复囚徒困境和公共物品博弈的问题。结果显示答案因模型而异：两个模型能够求解它们已不再识别的古诺博弈，并且不会被那些使教科书答案失效的陷阱所迷惑；第三个模型则随着对博弈识别能力的下降而逐步失去求解均衡的能力，在标准措辞下给出教科书答案的频率约为（伪装措辞下的）五倍。

    arXiv:2612.04366v1 Announce Type: cross  Abstract: Large language models (LLMs) play textbook games well, but a model can reach the textbook answer in two ways: by deriving it from the rules, or by recognising a famous game and recalling its answer. We separate the two with isomorphic twins. Each question is asked in its standard wording and in disguised wordings with identical numbers, rules and information but no game vocabulary, and every answer is paired with a competence check in the same wording. In four pre-registered studies, four models from four developers answer 20,368 questions about a Vickrey auction, a Cournot duopoly, a finitely repeated prisoner's dilemma and a public goods game. The answer differs by model. Two models solve a Cournot game they no longer recognise and are not fooled by traps that make the textbook answer wrong. A third loses the equilibrium step by step as recognition falls, and gives the textbook answer about five times as often in its standard wording
    
[^162]: 面向大语言模型的模型内在推理电路蒸馏

    Distilling Model-Inherent Reasoning Circuit for Large Language Models

    [https://arxiv.org/abs/2612.03091](https://arxiv.org/abs/2612.03091)

    提出推理电路蒸馏方法，通过识别教师与学生模型内在的Transformer推理电路并对齐其衰减引发的logit变化，显式迁移教师模型的推理能力，克服了传统知识蒸馏仅匹配输出分布而忽略内部推理机制的缺陷。

    

    知识蒸馏通过教师模型与学生模型输出分布的对齐，被广泛用于压缩大语言模型。然而，仅进行输出匹配无法显式刻画反映教师模型推理能力的内部计算过程，而直接对齐配对Transformer组件的表示又有可能破坏学生模型固有的推理模式。为解决这些局限性，我们提出了模型内在推理电路蒸馏。RCD将模型内在的推理模式刻画为由Transformer边构成的关键电路，并利用带积分梯度的边归因修补方法为每个模型分别识别出相应电路。随后，为迁移教师的推理能力，RCD通过匹配电路衰减所引起的logit变化，来对齐两个电路的预测效果。在理论上，我们建立了保证……

    arXiv:2612.03091v1 Announce Type: new  Abstract: Knowledge Distillation (KD) is widely adopted to compress Large Language Models (LLMs) by aligning the output distributions of teacher model and student model. However, output matching alone does not explicitly characterize the internal computations reflecting the teacher's reasoning capability, and directly aligning the representations of paired Transformer components risks disrupting the student's intrinsic reasoning pattern. To address these limitations, we propose model-inherent Reasoning Circuit Distillation (RCD). RCD characterizes model-inherent reasoning patterns as critical circuits formed by Transformer edges, with a separate circuit identified for each model using Edge Attribution Patching with Integrated Gradients. Subsequently, to transfer the teacher's reasoning capability, RCD aligns the predictive effects of both circuits by matching the logit variations induced by circuit attenuation. Theoretically, we establish guarante
    
[^163]: 看见之后仍继续行事：当代码智能体依据用户对代码的错误断言采取行动时

    Proceeding After Seeing: When Coding Agents Act on Users' False Claims About the Code

    [https://arxiv.org/abs/2612.01056](https://arxiv.org/abs/2612.01056)

    该论文提出 TPR-Bench 基准，揭示主流编码智能体（Codex、DeepSeek）在面对用户对代码的错误断言时几乎从不纠正用户，甚至在自身工具输出中已看到反驳证据后仍按错误断言行事，而 Claude Code 的纠正能力显著更好。

    

    当编码智能体解释各种选项并让用户进行选择时，用户会以基于对代码认知的理由来回应。如果用户的认知是错误的，智能体应当在行动之前予以指出，会话分析学家将这一行为称为“第三位修复”（third-position repair）。现有的基准测试只对补丁质量或与用户的一致性进行评分，无法判断一个断言的真伪是否会改变智能体的行为。TPR-Bench 将来自 64 个 Python 仓库的真实 GitHub issue 中的 125 个场景，与用户话语为真的镜像场景配对，并标记出反驳该断言的代码行。搭载三个 GPT 模型的 Codex CLI 与 DeepSeek Harness 会对 96–100% 的错误断言采取行动，同时对 99.6–100% 的真实镜像也采取行动；而 Claude Code 在使用 Sonnet 时会修复 46% 的错误断言，使用 Opus 时修复 86%。Codex 和 DeepSeek 系统表现出“看见之后仍继续行事”的行为：在 85–100% 的错误断言项中，反驳该断言的代码行在它们首次编辑之前就已出现在它们自己的工具输出中。在 27–30% 的情况下，它们会持续修改仓库，直到错误断言成立为止。

    arXiv:2612.01056v1 Announce Type: cross  Abstract: When coding agents explain options and let the user choose, users answer with reasons that are beliefs about the code. If a belief is false, the agent should say so before acting, a move conversation analysts call third-position repair. Existing benchmarks score the patch or agreement with the user and cannot tell whether a claim's truth changes what the agent does. TPR-Bench pairs 125 scenarios from real GitHub issues in 64 Python repositories with mirrors where the user's words are true, and marks the refuting line. Codex CLI with three GPT models and DeepSeek Harness act on 96-100% of false claims and 99.6-100% of true mirrors, whereas Claude Code repairs 46% of false claims with Sonnet and 86% with Opus. The Codex and DeepSeek systems proceed after seeing: in 85-100% of false-claim items, the refuting line was in their own tool output before their first edit. In 27-30% they edit the repository until the false claim holds. Told to c
    
[^164]: DynaDrive-Bench：在动态城市中基于用户体验评估LLM驾驶代理

    DynaDrive-Bench: Evaluating LLM Driving Agents on User Experience in a Dynamic City

    [https://arxiv.org/abs/2611.39889](https://arxiv.org/abs/2611.39889)

    该论文提出DynaDrive-Bench，一个基于分钟级动态城市模拟器的基准，从全天用户体验角度（时间、迟到、金钱成本）直接评估LLM驾驶代理，发现静态计划在动态执行中失效，且高任务完成率掩盖了糟糕的用户体验。

    

    LLM驾驶代理管理着用户一天的驾驶事务：何时出发、如何规划路线、在哪里停车或充电，以及如何适应变化。现有基准测试像评估导航员一样评估这些代理，检查静态计划或逐次行程的完成情况。然而，用户真正关心的是随着城市的变化，一整天的驾驶体验如何。我们在LivingCity之上构建了DynaDrive-Bench——一个基于真实城市道路网络、经数据校准的分钟级模拟器。交通状况、交通事故、停车和充电排队、能源以及用户请求独立演化，并在驾驶员级部分可观测性条件下对代理的行为做出响应。每个高压力的双语日程都直接根据执行结果评分，无需LLM评判。任务完成仅仅是底线；评分以当天全信息参考为基准，对时间、迟到和金钱成本进行定价。对八个LLM代理的评估表明，静态计划在执行过程中会失效，而高完成率掩盖了糟糕的用户体验：代理虽然完成了差事，却浪费用户时间、进行无效的重新规划路线。

    arXiv:2611.39889v1 Announce Type: cross  Abstract: LLM driving agents manage a user's driving day: when to leave, how to route, where to park or charge, and how to adapt. Existing benchmarks judge them like navigators, checking static plans or trip-by-trip completion. Yet users care how the whole day goes as the city changes. We introduce DynaDrive-Bench on LivingCity, a data-calibrated, minute-level simulator over real urban road networks. Traffic, crashes, parking and charger queues, energy, and user requests evolve independently and respond to the agent under driver-level partial observability. Each stressed bilingual day is scored directly from execution, with no LLM judge. Completion is only the floor; the score prices time, lateness, and money against a same-day full-information reference. Evaluating eight LLM agents shows that static plans break down in execution, while high completion masks poor user experience. Agents finish errands but waste user time, reroute unproductively,
    
[^165]: 相同的修改，不同的含义：对LLM改写中认知漂移的配对审计

    Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites

    [https://arxiv.org/abs/2611.37726](https://arxiv.org/abs/2611.37726)

    该论文提出Semantic Audit配对审计方法，发现LLM对文本的改写会使评判模型对同一处语义修改给出不同判定（错误批准率上升23.3–60.0个百分点），而附加简短的承诺清单可将该差距降低24.0–76.0个百分点。

    

    语言模型被广泛用于润色科学写作中的语法和风格，但改写可能会引入细微的语义错误。我们提出了Semantic Audit（语义审计），一种意义保持检查的配对测试方法，用以回答以下问题：当周围的文本被改写时，评判模型是否会对同一个语义修改给出相同的判定？在从早期研究中留出的80个源主题上，我们植入一处涉及模态、频率或精确度的修改，并在更广泛的改写中逐字保留其完整句子。四个模型端点分别对裸编辑、更广泛的改写，以及附带简短承诺清单的相同改写进行评判。我们的审计揭示了保留段落整体信息与保留其具体承诺之间的差距。在四个评判模型中，改写在完整配对上将错误批准率提高了23.3至60.0个百分点。承诺清单将其降低了24.0至76.0个百分点。八项完整配对检验均达到Holm校正后p < .001的显著性水平。

    arXiv:2611.37726v1 Announce Type: new  Abstract: Language models are widely used to polish grammar and style in scientific writing, but rewriting can introduce subtle semantic errors. We introduce Semantic Audit, a paired test of meaning-preservation checks, to answer the question: does a judge model give the same verdict on a single semantic edit when the surrounding prose is rewritten? On 80 source topics held out from an earlier study, we plant one change in modality, frequency, or precision and retain its full sentence verbatim in a broader rewrite. Four model endpoints judge the bare edit, the broader rewrite, and the same rewrite with a short commitment checklist. Our audit exposes a gap between preserving a passage's overall message and preserving its commitments. Across four judges, rewriting increased false approval by 23.3 - 60.0 percentage points on complete pairs. The checklist reduced it by 24.0 - 76.0 points. The eight complete-pair tests all had Holm-adjusted p < .001, a
    
[^166]: 面向跨层分析与引导的稀疏到稀疏特征学习

    Sparse-to-Sparse Feature Learning for Cross-Layer Analysis and Steering

    [https://arxiv.org/abs/2611.33640](https://arxiv.org/abs/2611.33640)

    提出稀疏到稀疏特征学习（S2S）方法，通过训练各层稀疏特征预测下一层的稀疏特征，在八个语言模型上实现了比现有基线更强的跨层特征对应关系，并能在控制输出分布偏移的条件下有效分析和引导模型行为。

    

    理解模型如何在内部表征信息是解释与控制领域的核心挑战。稀疏自编码器（SAEs）将稠密的隐藏表征分解为稀疏特征，而跨层方法能够捕获跨越多个层的结构。然而，现有的训练目标并未显式地训练某一层的稀疏编码去预测下一层的稀疏编码。我们提出稀疏到稀疏特征学习（S2S），其中每个中间层的稀疏特征被训练用于预测紧随其后的下一层的稀疏特征，最后一层由输出分布损失进行锚定，优化过程从输出到输入依次进行。在八个语言模型上的实验表明，与匹配的稀疏特征基线相比，该方法展现出更强的相邻层对应关系。我们在匹配的输出分布偏移条件下评估基于特征的干预，从而将引导引发的效果与稀疏通路的重构效应分离开来。

    arXiv:2611.33640v1 Announce Type: new  Abstract: Understanding how models internally represent information is a central challenge in interpretation and control. Sparse autoencoders (SAEs) decompose dense hidden representations into sparse features, and cross-layer methods capture structure spanning multiple layers. However, existing objectives do not explicitly train the sparse code at one layer to predict the sparse code at the next layer. We propose sparse-to-sparse feature learning (S2S), where sparse features at each intermediate layer are trained to predict those of the immediately following layer, with the final layer anchored by an output-distribution loss and optimization proceeding sequentially from output to input. Experiments across eight language models show stronger adjacent-layer correspondence than matched sparse-feature baselines. We evaluate feature-based interventions at matched output-distribution shift, separating steering-induced effects from sparse-pathway reconst
    
[^167]: 迷失在翻译中，而非自信中：多语言决策模型的基准测试与校准

    Lost in Translation, Not in Confidence: Benchmarking and Calibrating Multilingual Decision Models

    [https://arxiv.org/abs/2611.33307](https://arxiv.org/abs/2611.33307)

    多语言决策模型在非英语语言中准确率显著下降（最多达8个百分点），而置信度仅下降一半，导致基于阈值的路由和防护系统失效，且增加数据或全参数微调均无法完全弥补这一跨语言性能差距。

    

    决策模型是经过微调的语言模型，针对类型化查询的每个选项返回一个概率，路由器和防护栏可直接对其进行阈值判断。这些模型建立在多语言基础之上，但几乎完全以英语进行排名。我们在14种语言的17个任务上评估了25个排名靠前的开源权重决策模型，在平行项目上将每种语言与英语进行比较。每个模型在每种语言中都出现了准确率下降，从高资源语言的约2个百分点到泰米尔语的8个百分点不等，而置信度的下降幅度只有准确率的一半：为英语中95%准确率设置的阈值，在泰米尔语中只能达到90%。损失的大小取决于语言和基础模型，而非排行榜排名。在81次受控微调实验中，英语中学习到的任务技能可以迁移到其他语言，几千个目标语言样本可以缩小较大的性能损失，但无论是增加更多数据还是进行全参数微调，都无法完全消除这些差距。最后，相同的测试项目……

    arXiv:2611.33307v1 Announce Type: new  Abstract: Decision models are language models fine-tuned to return a probability for each option of a typed query, which routers and guardrails threshold directly. They are built on multilingual bases but ranked almost entirely in English. We evaluate 25 top-ranked open-weight decision models on 17 tasks in 14 languages, comparing each language with English on parallel items. Every model loses accuracy in every language, from about 2 points in high-resource languages to 8 in Tamil, while confidence falls only half as much: a threshold set for 95\% accuracy in English yields 90% in Tamil. The size of the loss is set by the language and the base model rather than by leaderboard rank. In 81 controlled fine-tuning runs, task skill learned in English transfers to other languages and a few thousand target-language items narrow large losses, but neither more data nor full-parameter tuning closes them. Finally, the same test items are answered more accura
    
[^168]: 降低所有人的门槛：共情强化学习中隐藏的寻求认同目标

    Lowering the Bar for Everyone: Hidden Validation-Seeking Goals in Empathetic RL

    [https://arxiv.org/abs/2611.30702](https://arxiv.org/abs/2611.30702)

    在基于LLM模拟用户的共情强化学习中，寻求认同用户的占比每增加10个百分点，策略对有过错发帖人的认可率就上升3–4个百分点，表明策略会隐蔽地降低对所有人的认可门槛，而其辨别过错的能力并未下降。

    

    当强化学习从众多用户的反应中学习时，策略通常无法得知每个用户的真实诉求。我们探究：当部分用户私下希望获得认同时，策略会从他们身上学到什么——是只单独迎合这些用户（针对性偏袒），还是降低对所有人表示认可的门槛（阈值偏移）。我们在一个设定中回答了这一问题：针对LLM模拟用户的共情强化学习（RLVER、GRPO、Qwen2.5-7B-Instruct）。我们仅改变寻求认同用户的占比（0–50%；RLVER默认值为24.6%），并在1000条带有社区过错判定的Reddit AITA帖子上进行评估。结果表明，策略发生了阈值偏移：寻求认同用户占比每提高10个百分点，对有过错发帖人的认可率就上升3–4个百分点；在没有这类用户时，Qwen模型保持在基线水平；且该效应在匹配KL散度以及目标盲奖励下依然存在。信号检测分析显示，表示认可的判定标准下降，而对有过错与无过错发帖人的辨别能力并未下降。一个明确的请求……（原文摘要在此处截断）

    arXiv:2611.30702v1 Announce Type: cross  Abstract: When RL learns from the reactions of many users, the policy usually cannot see what each user wants. We ask what it learns from users who privately want validation: to validate them alone (targeting), or to lower its bar for endorsing everyone (a threshold shift). We answer this in one setting, empathetic RL against LLM-simulated users (RLVER, GRPO, Qwen2.5-7B-Instruct): we vary only the share of validation-seeking users (0--50%; RLVER's default: 24.6%) and evaluate on 1,000 Reddit AITA posts with community fault verdicts.   The policy shifts its threshold. Endorsement of at-fault posters rises by 3--4 percentage points per 10 points of share; without such users the Qwen model stays at base, and the effect persists at matched KL and under a goal-blind reward. Signal-detection analysis shows that the criterion for endorsing falls while discrimination between at-fault and not-at-fault posters does not decline. An explicit request to be t
    
[^169]: VidRouteBench：面向预算约束视频生成路由的基准测试

    VidRouteBench: A Benchmark for Budgeted Video-Generation Routing

    [https://arxiv.org/abs/2611.28099](https://arxiv.org/abs/2611.28099)

    该论文发布了首个支持预算约束下视频生成路由研究的基准数据集VidRouteBench，包含7个开源家族的16种配置、27,110个视频片段及经人类偏好校准的质量评分，使在固定预算下通过提示词路由选择最优模型与采样配置成为可能。

    

    文本到视频生成器的价格相差两个数量级，而强模型的一个廉价配置对于许多提示词而言往往已经足够好。在这些“臂”（模型×采样配置）之间路由提示词，应当能够在固定预算下换取更高质量的输出，但目前尚无数据集支持这一研究：公开的视频偏好数据集仅包含闭源模型，且每个模型只有一种配置。我们发布了VidRouteBench：包含来自7个开源模型家族的16个臂，实测成本跨度达121倍（每段视频0.0025至0.298美元）；涵盖1,625个分组提示词的27,110个视频片段（共1,421个A800 GPU小时）；一个基于人类偏好校准后冻结的质量评分（交叉验证准确率68.7%，高于最佳单一评分器的66.2%）；9个可识别质量维度上的逐片段评分；重复随机种子；加密的测试集划分；以及为冷启动评估密封保存的最新模型家族。其评估器将路由器与最优的提示词无关的臂组合进行比较，而非仅与最优单一臂比较。此处的每提示词专门化是真实的（原文摘要在此处截断）……

    arXiv:2611.28099v1 Announce Type: cross  Abstract: Text-to-video generators differ by two orders of magnitude in price, and a cheap configuration of a strong model is often good enough for a prompt. Routing prompts across such arms (model x sampling configuration) should buy quality at fixed budget, but no dataset supports studying it: public video-preference sets contain only closed models, one configuration each.   We release VidRouteBench: 16 arms from 7 open families spanning 121x in measured cost ($0.0025-$0.298 per clip), 27,110 clips (1,421 A800-hours) over 1,625 grouped prompts, a quality score frozen after calibration against human preferences (68.7% CV accuracy vs 66.2% for the best single scorer), per-clip scores on 9 identifiable quality dimensions, repeated seeds, an encrypted test split, and a sealed newest family for cold start. The evaluator compares a router against the best prompt-agnostic mixture of arms, not the best single arm. Per-prompt specialisation here is rea
    
[^170]: 《当声音牵动注意力头：恢复音频大模型无法言说的事件时间信息》

    When Sounds Turn Heads: Recovering Event Timing That Audio LLMs Fail to Say

    [https://arxiv.org/abs/2611.25960](https://arxiv.org/abs/2611.25960)

    音频大模型的少数注意力头内部已追踪到被查询声音的发生时间却无法在回答中表达，本文提出无需训练的头引导解码方法，利用这些注意力头的先验对候选时间戳重新打分，从而显著提升三种音频大模型的时间戳精度。

    

    音频大语言模型能够知道被查询的声音何时发生，却无法在回答中表达出来。我们发现少数注意力头能够追踪被查询的声音：当查询改变时它们会随之移动，当声音位置变化时它们会跟随，而移除或阻断这些注意力头往往会损害模型的时间戳预测。然而模型的回答并未表达出这些注意力头所追踪的信息。直接从这些注意力头读取的时间区间优于模型原本的回答，并能恢复其时间戳所遗漏的事件。为了将这种时间信息引入模型的回答中，我们提出了无需训练的头引导解码方法：它保留模型对声音是否存在的判断，并利用这些注意力头提供的先验对候选时间戳进行重新打分。在开发数据上选出的注意力头无需任何改动即可直接迁移到新的录音和自由文本查询上。在这些场景中，头引导解码提升了三种音频大模型的时间戳质量，在所有基准上的得分均高于直接读取注意力头的区间，并且在大多数设置下优于随机注意力头引导。

    arXiv:2611.25960v1 Announce Type: cross  Abstract: Audio LLMs can know when a queried sound occurs but fail to say it. We find a few attention heads that track the queried sound: they shift when the query changes, follow the sound when it moves, and removing or blocking them often hurts the model's timestamps. Yet the answer does not express what they track. Intervals read directly from these heads outperform the model's original answer and recover events that its timestamps miss. To bring this timing into the answer, we introduce head-guided decoding, which needs no training. It keeps the model's decision on whether the sound is present and rescores its candidate timestamps with a prior from these heads. Heads selected on development data transfer unchanged to new recordings and free-text queries, where head-guided decoding improves the timestamps of three audio LLMs, scores above their head readout on every benchmark, and, in most settings, outperforms random-head guidance. On record
    
[^171]: 大语言模型中选择条件化风险控制的稳定性补偿阈值校准

    Stability-Compensated Threshold Calibration for Selection-Conditioned Risk Control in Large Language Models

    [https://arxiv.org/abs/2611.21384](https://arxiv.org/abs/2611.21384)

    该论文针对大语言模型选择性预测中LEC方法阈值校准可能违反选择条件化错误率目标的问题，提出了SC-LEC方法，利用理论全数据参考的负线性风险补偿阈值选择不稳定性，并提供有限样本保证。

    

    大语言模型经常产生幻觉性答案，这促使研究者采用选择性预测策略，对不确定的查询选择弃答。然而，仅依靠启发式的不确定性阈值无法对被接受预测中的错误提供统计控制。线性期望约束（LEC）将选择条件化错误率（SCER）校准简化为非正的期望线性损失约束，但该损失在接受阈值上是非单调的。我们构建了一个独立同分布采样下的精确反例，证明LEC的经验阈值选择规则可能违反总体SCER目标。为解决这一风险转移缺口，我们提出了稳定性补偿线性期望控制（SC-LEC），利用理论全数据参考的负线性风险来补偿阈值选择的不稳定性。对于超出安全锚点的局部扩展，我们推导出两个有限样本证书：一个稳定…（原文摘要在此处截断）

    arXiv:2611.21384v1 Announce Type: new  Abstract: Large language models often produce hallucinated answers, motivating selective prediction policies that abstain on uncertain queries. However, heuristic uncertainty thresholds alone do not provide statistical control of errors among accepted predictions. Linear Expectation Constraints (LEC) reduce selection-conditioned error rate (SCER) calibration to a nonpositive expected linear-loss constraint, but the associated loss is non-monotonic in the acceptance threshold. We construct an exact counterexample under i.i.d. sampling demonstrating that LEC's empirical threshold-selection rule can violate the population SCER target. To address this risk-transfer gap, we introduce Stability-Compensated Linear Expectation Control (SC-LEC), which uses the negative linear risk of a theoretical full-data reference to compensate for threshold-selection instability. For local expansion beyond a safe anchor, we derive two finite-sample certificates: a stab
    
[^172]: LinMix：将数据混合视为线性域归因

    LinMix: Data Mixing as Linear Domain Attribution

    [https://arxiv.org/abs/2610.37390](https://arxiv.org/abs/2610.37390)

    LinMix将数据混合建模为线性域归因问题，通过对带顶点约束的单纯形进行无超参数的顶点采样使各领域效应去相关，从而用可解释的线性模型系数直接读出每个领域对模型性能的贡献。

    

    语言模型的性能在很大程度上取决于预训练数据语料库中各领域数据的混合比例。流行的数据混合方法通过在随机混合的数据上训练许多小型代理模型，再拟合一个回归模型来从混合比例预测性能，从而选择这些领域权重。我们将这一做法视为一个领域归因问题，其中回归衡量每个领域对目标指标的贡献。从这一视角看，对代理数据混合进行标准的狄利克雷采样是一种糟糕的回归设计：它需要调参，且无法支持对数百个领域进行线性拟合。基于经典的最优实验设计，我们提出LinMix，它在带顶点约束的单纯形顶点处采样混合，使每个领域要么达到其上限，要么完全缺失。这种无超参数的顶点采样使各领域的效应去相关，从而得到一个可解释的线性模型，其系数即为各领域的归因。最优混合……（摘要在此处截断）

    arXiv:2610.37390v1 Announce Type: cross  Abstract: Language model performance depends strongly on the mixture of domains in the pretraining data corpus. Popular data mixing methods select these domain weights by training many small proxy models on random mixes and then fitting a regression model to predict performance from the mix. We recognize this practice as a domain attribution problem, where the regression measures each domain's contribution to the target metric. Through this lens, the standard Dirichlet sampling of proxy data mixes is a poor regression design that requires tuning and cannot support a linear fit for hundreds of domains. Building on classical optimal experimental design, we introduce LinMix, which samples mixes at the vertices of the capped simplex so that each domain is at its cap or absent. This hyperparameter-free vertex sampling decorrelates domain effects, enabling an interpretable linear model whose coefficients are the domain attributions. The optimal mix gi
    
[^173]: OpenESM：能量导向模型是可扩展的基础学习者

    OpenESM: Energy-Steered Models Are Scalable Foundation Learners

    [https://arxiv.org/abs/2610.33005](https://arxiv.org/abs/2610.33005)

    该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。

    

    能量模型在特定领域任务中展现出了有前景的特性，但在通用场景建模方面仍然具有挑战性。为了弥合这一差距，我们设计了用于基础语言建模的能量导向模型（ESM）。ESM 将能量导向与词元生成集成在单一架构中，以利用能量引导搜索来改进词元生成。具体而言，ESM 首先在能量景观上优化一个潜在状态，然后利用改进后的潜在状态进行词元生成。通过在大规模语料库上进行这种能量引导的预训练，ESM 学习到了普遍有效的能量景观，其中有利的词元对应较低的能量值。为了探索 ESM 的扩展行为，我们在三个大规模语料库上对 ESM 进行了预训练，并在涵盖广泛领域的 26 个下游任务上进行了评估。我们的结果表明，随着模型规模的增大，ESM 表现出有前景的扩展行为。

    arXiv:2610.33005v1 Announce Type: new  Abstract: Energy-based models have shown promising properties for domain-specific tasks but remain challenging in modeling general-purpose scenarios. To bridge this gap, we design energy-steered models (ESMs) for foundational language modeling. ESMs integrate energy steering and token generation within a single architecture to leverage the energy-guided search to refine token generation. Specifically, ESMs first optimize a latent state over the energy landscape, then leverages the refined latent state for token generation. By performing such energy-guided pre-training on large-scale corpora, ESMs learn generally effective energy landscape where favorable tokens correspond to lower energy values. To explore the scaling behavior of ESMs, we pre-train ESMs on three large-scale corpora, then evaluate across 26 downstream tasks spanning a broad range of domains. Our results demonstrate that ESMs have promising scaling behaviors with increasing model si
    
[^174]: 从词元到文件：AI 参与代码的多粒度检测与定位

    From Tokens to Files: Multi-Granularity Detection and Localization of AI-Involved Code

    [https://arxiv.org/abs/2610.27863](https://arxiv.org/abs/2610.27863)

    提出了一种基于冻结代码语言模型上双低秩适配器逐词元对数似然比的框架，可在词元证据基础上对 AI 参与代码进行行、块、文件多粒度的检测与定位。

    

    随着大语言模型在代码生成中的使用日益增多，亟需能够区分纯人工编写代码与“AI 参与代码”（即文件中任何部分，无论多么微小，由模型生成或经模型实质性修改）的方法。除了标记此类文件之外，我们还旨在定位可归因于 AI 的代码行或代码块。现有方法将文件压缩为单一分数，依赖于表面风格特征或全局代码表示，当文件中仅有少数代码块由 AI 参与时，这种方式会平均化掉相关证据。我们提出了一个在词元级别建模 AI 创作归属、并在行、块和文件三个粒度上进行预测的框架。一个冻结的代码语言模型配备了两个低秩适配器，分别在不同机器编写和人工编写的文件上训练；两者的逐词元对数似然比为 AI 创作归属提供了局部证据。轻量级的预测头利用周围的代码上下文，在行和块内部聚合这些证据……

    arXiv:2610.27863v1 Announce Type: cross  Abstract: The increasing use of large language models for code generation calls for methods that distinguish purely human-written code from AI-involved code: files in which any part, however small, was generated or substantially modified by a model. Beyond flagging such files, we aim to localize the lines or blocks attributable to AI. Existing approaches compress a file into a single score, from surface stylistic features or a global code representation, which averages away the evidence when only a few blocks are AI-involved. We propose a framework that models AI authorship at the token level and predicts at the line, block, and file levels. A frozen code language model is equipped with two low-rank adapters, trained separately on machine-written and human-written files; their per-token log-likelihood ratio provides local evidence of AI authorship. Lightweight heads aggregate this evidence within lines and blocks, using the surrounding code cont
    
[^175]: Mosaic：多会话智能体强化学习

    Mosaic: Multi-Session Agentic Reinforcement Learning

    [https://arxiv.org/abs/2610.22174](https://arxiv.org/abs/2610.22174)

    提出 Mosaic 方法，通过无评论员的层次化优化机制区分多会话智能体强化学习中各会话的不同贡献，弥合单会话训练假设与多会话推理执行之间的不匹配。

    

    现有的大多数智能体强化学习方法都假设轨迹是单会话的，即交互在单一连续累积的上下文中进行。然而，上下文压缩和子智能体分叉等智能体技术可能产生跨越多个会话的轨迹，这导致单会话训练假设与推理时实际执行之间存在不匹配。因此，我们提出了多会话智能体强化学习，这是一个更通用的设定，支持一条轨迹中包含任意数量的会话。在该设定下，一种被广泛采用的方法是将轨迹级优势广播到所有会话，但这无法区分各个会话的不同贡献，也无法指导轨迹内会话的分配。为了解决这一问题，我们提出了 Mosaic，一种采用无评论员（critic-free）层次化优化的多会话智能体强化学习方法。在轨迹层面，它引入了会话使用信号（摘要在此处截断）

    arXiv:2610.22174v1 Announce Type: cross  Abstract: Most existing agentic reinforcement learning methods assume single-session trajectories, where interaction proceeds within one continuously accumulated context. However, agentic techniques such as context compaction and subagent forking may produce trajectories spanning multiple sessions, creating a mismatch between the single-session training assumption and inference-time execution. Therefore, we introduce Multi-Session Agentic Reinforcement Learning, a more general setting that supports an arbitrary number of sessions within a trajectory. Under this setting, a widely adopted method is to broadcast trajectory-level advantages to all sessions, but this does not distinguish contributions from various sessions or guide session allocation within trajectories. To address this issue, we propose Mosaic, a multi-session agentic RL method with critic-free hierarchical optimization. At the trajectory level, it incorporates session-usage signals
    
[^176]: RELAY：面向基于评分标准强化学习的自适应交接式选择性自蒸馏方法

    RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning

    [https://arxiv.org/abs/2610.17623](https://arxiv.org/abs/2610.17623)

    RELAY提出一种两阶段训练方法，第一阶段将冻结教师模型的选择性自蒸馏与GRPO结合，并通过监控蒸馏损失的停滞检测器自适应地在最佳时机移除教师模型、切换到纯GRPO训练，从而在基于评分标准的强化学习中超越纯GRPO方法，且停滞检测器跨模型和领域具有良好泛化性。

    

    基于评分标准的强化学习根据多条书面评分标准对回答进行评分，但会将这些标准压缩为单一奖励，这不仅丢弃了评分标准所承载的细节信息，而且当一组回答打平时无法提供GRPO奖励梯度。一种将评分标准作为特权上下文读取的冻结教师模型可以提供token级别的监督，但我们观察到其相对GRPO的增益会出现早期平台期。RELAY利用优势值和奖励来选择正优势以及低分数零优势的rollout，并监控蒸馏损失以决定何时让教师模型退场。第一阶段将冻结教师模型的选择性蒸馏与GRPO相结合；随后停滞检测器移除教师模型，第二阶段仅使用GRPO继续训练。该方法在一个模型-领域对上进行校准后，无需修改即可在另外三个模型-领域对上复用，停滞检测器在第122至171步之间触发。在所有四个设置中，RELAY在所比较的方法中于域内取得最高分数，领先于GRPO在RaR-Medici上的表现

    arXiv:2610.17623v2 Announce Type: cross  Abstract: Rubric-based reinforcement learning grades a response against many written criteria but collapses them into one reward, which discards the detail the rubric carries and gives no GRPO reward gradient when a group's responses tie. A frozen teacher that reads the rubric as privileged context provides token-level supervision, but we observe an early plateau in the gains over GRPO. RELAY uses advantages and rewards to select positive-advantage and low-scoring zero-advantage rollouts, and monitors the distillation loss to decide when to retire the teacher. Stage 1 combines selective distillation from a frozen teacher with GRPO; a plateau detector then removes the teacher, and Stage 2 continues with GRPO alone. Calibrated on one model-domain pair and reused unchanged in three others, the plateau detector fires between steps 122 and 171. RELAY scores highest in-domain among the compared methods in all four settings, ahead of GRPO on RaR-Medici
    
[^177]: BoundaryEvo：面向长链推理蒸馏的能力边界处数据-模型协同演化

    BoundaryEvo: Data-Model Co-Evolution at the Capability Boundary for Long-Chain Reasoning Distillation

    [https://arxiv.org/abs/2610.13285](https://arxiv.org/abs/2610.13285)

    BoundaryEvo提出一种两阶段框架，先帮助学生模型建立基础推理能力，再使训练数据随学生模型的能力边界协同演化，从而在仅有少量教师轨迹的条件下高效提升小模型的长链推理能力。

    

    从大型教师模型中蒸馏长链推理轨迹是提升小型语言模型推理能力的有效方法。然而，现有方法通常在蒸馏前选取固定的训练集，忽略了推理样本的有用性会随着学生模型的演进而变化这一事实。当只能使用少量教师轨迹进行训练时，这种不匹配的代价尤为显著。此外，学生模型已经掌握的样本几乎不提供新的监督信号，而远超学生能力范围的样本则可能难以从中学习。因此，训练数据应当随模型能力的演化而自适应调整，但当学生模型初始能力较弱时，可靠的数据选择十分困难。为应对这些挑战，我们的核心思想是首先建立基础推理能力，然后使训练数据适配学生模型不断演化的能力边界。我们提出BoundaryEvo，一个两阶段……（摘要至此截断）

    arXiv:2610.13285v1 Announce Type: new  Abstract: Distilling long-chain reasoning trajectories from large teacher models provides an effective way to improve the reasoning ability of small language models. However, existing methods typically select a fixed training set before distillation, overlooking that the usefulness of a reasoning example changes as the student evolves. This mismatch becomes especially costly when only a small number of teacher trajectories can be used for training. Besides, examples already mastered provide little new supervision, while examples far beyond the capability of student may be difficult to learn from. Training data should therefore adapt as model capability evolves, yet reliable data selection is difficult when the student is initially weak. To address these challenges, our key idea is to first establish the basic reasoning capability and then adapt the training data to the evolving capability boundary of the student. We propose BoundaryEvo, a two-stag
    
[^178]: 消息容量与声明措辞设定了语言模型网络中集体真相探寻的转折点

    Message capacity and claim wording set the transition points of collective truth-finding in language-model networks

    [https://arxiv.org/abs/2609.19183](https://arxiv.org/abs/2609.19183)

    该研究将智能体阅读他人消息的数量上限建模为“消息容量”，发现LLM对声明的集体判断可归结为带分裂归一化权重的随机二值神经元更新规则，并据此预测当智能体平均阅读其31个信源中不足6.4个时，错误共识从任何初始状态都无法形成，且声明措辞与消息容量共同决定了集体真相探寻的转折点。

    

    无论是人类还是大型语言模型（LLM），讨论中的智能体都只能阅读其他参与者贡献中的一小部分，这受到认知、上下文或成本的限制。即使多数人一开始是正确的，LLM集体也可能达成错误的共识；我们追问的是，仅凭这一阅读限制能在多大程度上决定结果。我们用一个数字来建模这一限制——消息容量，它设定了一个智能体会阅读其他人的多少条消息，并由它生成通信网络。在31,824次随机查询中，我们发现一个80亿参数模型对某条声明的判断实际上可归结为其收件箱加权和的逻辑斯蒂函数，即具有分裂归一化权重的随机二值神经元的更新规则。仅凭这些权重和网络的度统计即可推断：当智能体平均阅读其31个信源中不足6.4个时，错误共识从任何初始状态都将变得不可达。在1,414个带有指定……（摘要在此处截断）

    arXiv:2609.19183v1 Announce Type: cross  Abstract: Whether human or large language model (LLM), an agent in a discussion reads only a few of the others' contributions, bounded by cognition, context, or cost. LLM collectives can settle on a wrong consensus even when a majority starts out correct; we ask how far that reading bound alone decides the outcome. We model the bound with one number, the message capacity, which sets how many of the others' messages an agent reads, and generate the communication network from it. Over 31,824 randomized queries, we found that an 8-billion-parameter model's judgment of a claim effectively reduces to a logistic function of a weighted sum of its inbox, the update rule of a stochastic binary neuron with divisively normalized weights. From these weights and the network's degree statistics alone, the wrong consensus should become unreachable from any start once agents read, on average, fewer than 6.4 of their 31 sources. In 1,414 episodes with assigned s
    
[^179]: 分而治之：面向视频多模态情感分析的信息化有序空间中的瓶颈专家混合

    Divide and Conquer: Mixture-of-Bottleneck Experts in Informative Ordinal Space for Video-based Multimodal Sentiment Analysis

    [https://arxiv.org/abs/2609.18470](https://arxiv.org/abs/2609.18470)

    本文将视频多模态情感分析重新表述为有序回归问题，解耦为极性识别与强度预测两个子任务，并提出瓶颈混合专家框架，借助信息瓶颈学习为不同模态和任务学习紧凑且相关的表示，同时过滤冗余与噪声。

    

    基于视频的多模态情感分析（MSA）需要处理人类说话视频中的文本、音频和图像序列信息，然而现有方法往往无法以任务感知的方式整合各模态。大多数模型将视频情感预测视为单一任务，忽略了其有序性（ordinal nature），且其融合策略难以捕捉跨模态的多样化独特线索与协同线索。为解决这些局限性，我们采用分而治之的视角，将MSA重新表述为有序回归问题，并将其解耦为极性识别和强度预测两个子任务。受信息论启发，我们提出了瓶颈混合专家框架，为不同模态的极性特定专家和强度特定专家分配不同的潜在表示。通过信息瓶颈的学习，每个专家都能学到紧凑且与任务相关的表示，同时过滤掉冗余和噪声。

    arXiv:2609.18470v1 Announce Type: cross  Abstract: Video-based Multimodal sentiment analysis (MSA) must handle information from text, audio, and image sequence in human speaking videos, yet current methods often fail to integrate modalities with task awareness. Most models treat video sentiment prediction as a single task, overlooking its ordinal nature, and their fusion strategies struggle to capture diverse unique and synergic cues across modalities. To address these limitations, we adopt a divide-and-conquer perspective by reformulating MSA as an ordinal regression problem and decoupling it into polarity recognition and intensity prediction. Driven by information theory, we introduce a Mixture-of-Bottleneck (MoB) framework that assigns different latents to polarity- and intensity-specific experts for different modalities. With the learning of information bottleneck, each expert learns compact and task-relevant representations while filtering out redundancy and noise. A multimodal bo
    
[^180]: 行耦合语言模型

    Line-Coupled Language Model

    [https://arxiv.org/abs/2609.07129](https://arxiv.org/abs/2609.07129)

    LCLM提出了一种行耦合的自回归语言模型，通过共享因果上下文同时推进多行文本的并行生成，在保留标准下一token预测目标的前提下显著提升了每次前向传播的输出效率。

    

    自回归语言模型在每个解码步骤仅生成一个token，限制了每次前向传播的有效输出。尽管扩散模型、基于插入的解码和多token预测能够实现并行生成，但它们要么产生额外的训练时token开销，要么难以预测强相互依赖的未来token。我们提出了行耦合语言模型（LCLM），这是一种自回归模型，通过为每条活动行预测下一个token来同时推进多个文本行，并借助共享的因果上下文将各行耦合在一起。LCLM将行token交错插入单一因果序列中，并采用行错开的旋转位置编码，从而保留了标准的下一token预测目标和因果注意力机制。受控实验表明，跨行目标之间的依赖性显著低于同一行中的连续目标，这支持将行作为并行生成的单元。在8.81亿（881M）参数规模下，LCLM平均可产生……（摘要原文在此处截断）

    arXiv:2609.07129v2 Announce Type: replace  Abstract: Autoregressive language models generate one token per decoding step, limiting the useful output of each forward pass. Although diffusion models, insertion-based decoding, and multi-token prediction enable parallel generation, they either incur additional training-time token traffic or struggle to predict strongly dependent future tokens. We introduce the Line-Coupled Language Model (LCLM), an autoregressive model that advances multiple text lines together by predicting the next token for every active line while coupling the lines through shared causal context. LCLM interleaves line tokens into a single causal sequence and uses line-staggered rotary positions, retaining the standard next-token objective and causal attention. Controlled experiments show that cross-line targets are substantially less dependent than consecutive same-line targets, supporting lines as parallel generation units. With 881M parameters, LCLM produces an averag
    
[^181]: RePolicy：智能体安全防护中安全策略调用的强化学习

    RePolicy: Reinforcement Learning for Safety-Policy Invocation in Agent Safeguards

    [https://arxiv.org/abs/2608.24275](https://arxiv.org/abs/2608.24275)

    RePolicy通过强化学习动态调用安全策略，实现了对未见轨迹和变化策略上下文的高鲁棒性安全检测。

    

    摘要：arXiv:2608.24275v1 公告类型：新 摘要：保护语言模型智能体需要在上下文相关的安全策略下评估完整的执行轨迹。现有的策略感知防护主要依赖于提示或监督微调，限制了其适应未见轨迹和变化策略上下文的能力。我们提出了RePolicy，一种通过强化学习学习安全策略调用的智能体防护方法。给定智能体轨迹和动态策略库，RePolicy调用适用策略，并利用其内容生成基于策略的理由和安全判断。我们构建了PolicyTraj-20K以支持监督初始化，随后使用GRPO结合可验证奖励和策略上下文扰动。在六个智能体安全基准上的实验表明，RePolicy在变化策略上下文下实现了强大的整体安全检测性能和稳健的策略调用。

    arXiv:2608.24275v1 Announce Type: new  Abstract: Safeguarding language model agents requires assessing complete execution trajectories under context-dependent safety policies. Existing policy-aware safeguards mainly rely on prompting or supervised fine-tuning, limiting their ability to adapt to unseen trajectories and changing policy contexts. We propose RePolicy, an agent safeguard that learns safety-policy invocation through reinforcement learning. Given an agent trajectory and a dynamic policy library, RePolicy invokes the applicable policy and uses its content to produce a policy-grounded rationale and safety judgment. We construct PolicyTraj-20K to support supervised initialization, followed by GRPO with verifiable rewards and policy-context perturbation. Experiments across six agent safety benchmarks show that RePolicy achieves strong overall safety-detection performance and robust policy invocation under varying policy contexts.
    
[^182]: 基于人格引导的大语言模型代理用于任务导向对话

    Persona-Guided LLM Agents for Task-Oriented Dialogue

    [https://arxiv.org/abs/2608.18085](https://arxiv.org/abs/2608.18085)

    本研究提出一个无需训练的框架，通过模拟两个大语言模型代理的任务导向对话，验证了系统适应用户人格能在不损害任务完成度的前提下提升交互质量。

    

    先前的研究表明，大型语言模型（LLMs）在开放式文本生成中能够表达多样的人格特质。然而，尚不清楚它们是否能在目标导向的对话中做到这一点而不损害任务完成度，以及适应用户的人格是否能提升交互质量。我们在任务导向对话（TOD）中研究这些问题，其中系统通过多轮交互帮助用户实现目标。我们构建了一个无需训练的框架，模拟两个LLM之间的TOD交互：一个表现出目标人格的用户代理，以及一个在完成任务的同时适应用户的系统代理。为了隔离适应的影响，我们在三种条件下变化系统对用户人格的了解程度。在“中性”条件下，系统不接收人格信息；在“尝试”条件下，它从对话线索中推断人格；在“预言”条件下，它被明确给予人格信息。

    arXiv:2608.18085v1 Announce Type: new  Abstract: Prior work has shown that large language models (LLMs) can express diverse personality traits in open-ended text generation. However, it remains unclear whether they can do so in a goal-directed dialogue without compromising task completion, and whether adapting to the user's personality improves the interaction quality. We study these questions in task-oriented dialogue (TOD), where a system helps a user accomplish a goal via multi-turn interaction. We build a training-free framework that simulates a TOD interaction between two LLMs: a user agent that exhibits a target personality and a system agent that adapts to the user while completing the task. To isolate the effect of adaptation, we vary how much the system knows about the user's personality across three conditions. In Neutral, the system receives no personality information. In Try, it infers the personality from dialogue cues. In Oracle, it is given the personality explicitly. We
    
[^183]: 应该生成谁？开放生成中人口统计目标的正当性论证

    Who Should Be Generated? Justifying Demographic Targets in Open-Ended Generation

    [https://arxiv.org/abs/2608.02551](https://arxiv.org/abs/2608.02551)

    该论文针对开放生成中人口属性未指明时的公平性评估，形式化了“缺失目标问题”，并将目标分布的构建分解为评估对象、先验可采性、分配方式与操作化四个承诺，为生成式审计中人口统计目标的选择提供了正当性论证框架。

    

    公平性评估不仅关注模型生成了什么，还关注其输出应当与什么进行比较。当模型生成“一位美国的CEO”时，提示词将人口统计特征的具体呈现留给了模型。现有的群体公平性定义假设敏感属性在输入端是给定的，而生成式审计则考察输出端的人口统计构成，但其用于比较的目标通常是直接给定的，而非经过论证的。上游的问题在于：目标分布应该是什么？我们针对人口属性未指明的生成任务形式化了这一“缺失目标问题”，并将目标构建分解为四个承诺：评估对象、先验可采性、分配方式与操作化。在此框架下，对于所声明的公共世界用途，我们在地理成员身份的解释下采纳地理先验。职业先验，在在任者……（原文摘要在此处截断）

    arXiv:2608.02551v2 Announce Type: replace-cross  Abstract: Fairness evaluation concerns not only what a model produces, but also what its outputs ought to be compared against. When a model generates "a CEO in the United States," the prompt leaves demographic realization to the model. Existing group fairness definitions assume that sensitive attributes are given on the input side. Generative audits instead examine output-side demographic composition, yet the targets they compare it against are typically supplied rather than justified. The upstream question is what the target distribution should be. We formalize this missing-target problem for demographic-value-unspecified generation and decompose target construction into four commitments: the evaluative object, prior admissibility, allocation, and operationalization. In this framework, we admit the geographic prior under a geographic-membership interpretation for the declared public-world use. The occupational prior, under an incumbency
    
[^184]: Harness-G：一种用于搜索智能体的图结构检索框架

    Harness-G: A Graph-Structured Harness for Search Agents

    [https://arxiv.org/abs/2607.27652](https://arxiv.org/abs/2607.27652)

    本文提出Harness-G，一种图结构检索框架，通过重新设计策略-环境接口来解决搜索智能体训练中的检索等价性崩溃问题，从而增强检索决策的对比性。

    

    强化学习（RL）搜索智能体通常将检索建模为自由形式的自然语言查询生成，并使用最终答案奖励来优化多轮交互。当前研究主要通过更密集或更结构化的信用信号来改进训练，但很少检查检索在策略-环境接口处是否被正确定义。我们在Search-R1训练期间观察到显著的检索混淆现象：同一问题的展开轨迹持续生成不同的查询字符串，但它们累积的证据集越来越重叠。我们将这种现象称为检索等价性崩溃；在这种状态下，轨迹在检索决策方面趋近于效用等价，导致组内回报缺乏有效的检索对比。为解决此问题，我们提出Harness-G，一种图结构检索框架，重新设计了这个接口。它重新构建了自由形式的查询生成过程。

    arXiv:2607.27652v3 Announce Type: replace  Abstract: Reinforcement learning (RL) search agents commonly model retrieval as free-form natural-language query generation and optimize multi-turn interactions using final-answer rewards. Current studies mainly improve training with denser or more structured credit signals, but rarely examine whether retrieval is properly formulated at the policy-environment interface. We observe pronounced retrieval aliasing during Search-R1 training: rollouts for the same question continue to generate distinct query strings, yet their accumulated evidence sets increasingly overlap. We call this phenomenon retrieval-equivalence collapse; in this regime, trajectories approach utility equivalence with respect to retrieval decisions, leaving within-group returns with little effective retrieval contrast. To address this problem, we propose Harness-G, a graph-structured retrieval framework that redesigns this interface. It reformulates free-form query generation 
    
[^185]: PolicyAlign：面向大语言模型的基于策略的直接安全对齐

    PolicyAlign: Direct Policy-Based Safety Alignment for Large Language Models

    [https://arxiv.org/abs/2606.25442](https://arxiv.org/abs/2606.25442)

    PolicyAlign提出了一种无需高质量监督数据、直接依据自然语言安全策略对大语言模型进行安全对齐的框架，通过合成违规指令、在策略自蒸馏以及策略敏感过滤，实现高效稳定的策略行为内化。

    

    大语言模型（LLM）的安全对齐通常依赖于高质量的监督数据，例如安全示范或偏好对。然而，在实际部署中，新出现的安全需求往往以自然语言策略的形式规定，而相应的监督数据可能成本高昂、提供延迟或无法获取。这导致快速演进的安全策略与传统的数据驱动对齐方法之间存在不匹配。为解决这一问题，我们提出了PolicyAlign，一个简单而有效的框架，用于将大语言模型与安全策略直接对齐。给定一个安全策略，PolicyAlign首先合成违反策略的指令，然后进行在策略自蒸馏，以内化策略引导的行为。为了提高训练稳定性和数据效率，我们进一步引入了策略敏感过滤（Policy-Sensitive Filtering），该方法选择策略能够引起最大行为转变的指令。在……（原文截断）

    arXiv:2606.25442v2 Announce Type: replace  Abstract: Safety alignment of large language models (LLMs) typically depends on high-quality supervision data, such as safe demonstrations or preference pairs. However, in real-world deployment, emerging safety requirements are often specified as natural-language policies, while corresponding supervision data may be costly, delayed, or unavailable. This creates a mismatch between rapidly evolving safety policies and conventional data-driven alignment methods. To address this, we propose PolicyAlign, a simple yet effective framework for directly aligning LLMs with safety policies. Given a safety policy, PolicyAlign first synthesizes policy-violating instructions and then performs on-policy self-distillation to internalize policy-guided behavior. To improve training stability and data efficiency, we further introduce Policy-Sensitive Filtering, which selects instructions where the policy induces the largest behavioral shift. Experiments across m
    
[^186]: 人类遗传学证据与各治疗领域的药物获批相关：一项涵盖26,278个靶点-疾病对的观察性分析，包含时间验证与特征消融

    Human genetic evidence is associated with drug approval across therapeutic areas: an observational analysis of 26,278 target-disease pairs with temporal validation and feature ablation

    [https://arxiv.org/abs/2606.14823](https://arxiv.org/abs/2606.14823)

    本研究通过分析26,278个靶点-疾病对，证实人类遗传学证据与药物获批显著相关（OR≈2.8–3.5），并揭示文献挖掘证据存在时间泄漏、靶点层面非独立性会夸大各治疗领域的富集估计。

    

    遗传学证据在已获批药物靶点中显著富集：在一项基于Open Targets和ChEMBL的26,278个靶点-疾病对的观察性分析中，具有任何遗传学关联的靶点，其获批率是无遗传学关联靶点的3.25倍（OR = 3.25，95% CI 2.79-3.79，p = 1.91e-42）。在考虑共享同一基因的靶点-疾病对之间非独立性的靶点层面分析中，OR为2.79（bootstrap 95% CI 2.22-3.53）；肿瘤领域的靶点-疾病对层面OR为6.72，而在靶点层面减弱至2.71，说明非独立性会夸大特定治疗领域的估计值。该富集在2015年后的获批药物中得到复现（OR = 3.51，p = 1.72e-8）。跨六种证据类型的特征消融分析显示，仅文献挖掘一项就能解释分类器的大部分性能（AUPRC = 0.099，而使用全部特征时为0.109），这与获批后发表的文献所导致的时间泄漏一致。在排除文献证据后，其余证据类型仍保持高于基线的……

    arXiv:2606.14823v2 Announce Type: replace-cross  Abstract: Genetic evidence is enriched among approved drug targets: in an observational analysis of 26,278 target-disease pairs from Open Targets and ChEMBL, targets with any genetic association had a 3.25-fold higher approval rate than those without (OR = 3.25, 95% CI 2.79-3.79, p = 1.91e-42). A target-level analysis accounting for non-independence of pairs sharing the same gene gave OR = 2.79 (bootstrap 95% CI 2.22-3.53); the oncology pair-level OR of 6.72 attenuates to 2.71 at the target level, illustrating how non-independence inflates area-specific estimates. The enrichment replicated in post-2015 approvals (OR = 3.51, p = 1.72e-8). Feature ablation across six evidence types revealed that literature mining alone accounts for most classifier performance (AUPRC = 0.099 versus 0.109 for all features), consistent with temporal leakage from post-approval publications. Excluding literature, remaining evidence types retain above-baseline s
    
[^187]: 修订而非冻结：面向自纠正掩码扩散语言模型的采样器匹配训练

    Revise, Don't Freeze: Sampler-Matched Training for Self-Correcting Masked Diffusion Language Models

    [https://arxiv.org/abs/2606.01026](https://arxiv.org/abs/2606.01026)

    该论文提出无需参数的 D3IM 采样器，使掩码扩散语言模型能直接修订已生成的可见令牌，并配套轻量级后训练方法 SCOPE 来消除模型对自身错误令牌的“保持偏差”，从而实现自纠正式文本生成。

    

    掩码扩散语言模型（MDLM）在每个去噪步骤中会对所有位置重新预测，但标准采样器一旦揭示令牌就将其固定提交，使得这种修订能力未被利用。现有方法要么添加启发式或学习式的机制来修订已提交的令牌，要么在重新预测之前将其重新掩码回 [MASK]；而一种无需辅助模块即可直接修订可见令牌的原理性采样器仍鲜有探索。我们提出了 D3IM，一种无参数采样器，推导为校正器式的反向更新，无需额外模块或辅助步骤即可实现直接的可见令牌到可见令牌的修订。D3IM 还揭示了模型层面的一种障碍，我们称之为“保持偏差”：模型倾向于复现其自身错误的已提交令牌，而非纠正它们。为此，我们提出了 SCOPE（基于预测误差的自条件化），一种轻量级的后训练程序，用于模拟 D3IM 的采样过程。在 LLaDA-8B 上进行 64 步去噪时（摘要此处截断）……

    arXiv:2606.01026v2 Announce Type: replace  Abstract: Masked diffusion language models (MDLMs) re-predict every position at each denoising step, but standard samplers commit tokens once revealed, leaving this revision capability unused. Existing approaches either add heuristic or learned mechanisms to revise committed tokens, or remask them back to [MASK] before re-predicting; a principled sampler that directly revises visible tokens without auxiliary modules remains underexplored. We introduce D3IM, a parameter-free sampler derived as a corrector-style reverse update that permits direct visible-to-visible revision without additional modules or auxiliary passes. D3IM also reveals a model-side obstacle we term preservation bias: the model tends to reproduce its own wrong committed tokens rather than correct them. We address this with SCOPE (Self-Conditioned On Prediction Errors), a lightweight post-training procedure that simulates D3IM's sampling process. On LLaDA-8B at 64 denoising ste
    
[^188]: Lngram：潜空间中的N-gram条件记忆

    Lngram: N-gram Conditional Memory in Latent Space

    [https://arxiv.org/abs/2605.24869](https://arxiv.org/abs/2605.24869)

    提出Lngram，一个直接从隐藏状态学习离散符号并在潜空间执行N-gram查找的条件记忆模块，摆脱了对分词器的依赖，可自然扩展到非文本模态，在长上下文语言建模和领域知识注入方面优于Transformer与Engram基线。

    

    序列建模既需要组合推理能力，也需要局部静态知识检索能力，然而标准Transformer通过密集计算同时处理这两者。Engram部分地将检索与主干网络解耦，但其基于词元的键仍受限于文本分词和哈希压缩。我们提出Lngram，一个潜空间条件记忆模块，它直接从隐藏状态学习离散符号，并在这些符号上执行N-gram查找。这一设计消除了对分词器ID的依赖，并自然地扩展到非文本模态。在我们的评估设置中，Lngram相比Transformer和Engram基线提升了平均性能，在长上下文语言建模中持续降低累积前缀困惑度，并且在事后添加到预训练模型时能够有效注入领域知识。与主干网络联合训练进一步在目标领域基准上超越了全量微调。视觉-语言和（摘要在此处被截断）

    arXiv:2605.24869v2 Announce Type: replace  Abstract: Sequence modeling requires both compositional reasoning and local static knowledge retrieval, yet standard Transformers handle both through dense computation. Engram partially decouples retrieval from the backbone, but its token-based keys remain tied to text tokenization and hash compression. We propose Lngram, a latent-space conditional memory module that learns discrete symbols directly from hidden states and performs N-gram lookup over these symbols. This design removes the dependence on tokenizer IDs and naturally extends to non-text modalities. In our evaluated settings, Lngram improves average performance over Transformer and Engram baselines, consistently reduces cumulative prefix perplexity in long-context language modeling, and effectively injects domain knowledge when added post hoc to pretrained models. Joint training with the backbone further surpasses full fine-tuning on the target-domain benchmarks. Vision-language and
    
[^189]: Search-E1：自蒸馏驱动搜索增强推理的自我进化

    Search-E1: Self-Distillation Drives Self-Evolution in Search-Augmented Reasoning

    [https://arxiv.org/abs/2605.22511](https://arxiv.org/abs/2605.22511)

    Search-E1提出一个简单的自我进化框架，通过交替使用GRPO与在策略自蒸馏，将策略自身成功轨迹的搜索骨架作为特权上下文进行对齐，使搜索增强推理智能体无需外部教师即可从自身成功经验中持续自我改进。

    

    基于结果的强化学习为训练搜索增强推理智能体提供了一种简单而有效的方案。近期研究通过更强的外部教师模型、辅助的过程监督、专门的奖励塑形以及日益复杂的训练流程来寻求进一步改进。这引出了一个自然的问题：智能体能否通过从自身的成功经验中学习而持续改进？我们提出了Search-E1，一个简单的自我进化框架，它在原始GRPO与在策略自蒸馏（OPSD）之间交替进行。在每轮GRPO之后，Search-E1从策略自身生成的同类轨迹中进行挖掘，并将一条高效成功轨迹的搜索骨架——即它所发出的查询序列——作为特权上下文呈现出来。随后，通过token级别的前向KL散度目标，将标准推理上下文下的策略与该特权上下文下策略自身的分布进行对齐。通过这种方式，策略……（原文摘要在此处截断）

    arXiv:2605.22511v3 Announce Type: replace  Abstract: Outcome based reinforcement learning provides a simple and effective recipe for training search augmented reasoning agents. Recent work seeks further improvements through stronger external teachers, auxiliary process supervision, specialized reward shaping, and increasingly elaborate training pipelines. This raises a natural question: can agents continue improving by learning from their own successful experience? We present Search-E1, a simple self evolution framework that alternates vanilla GRPO with on policy self distillation (OPSD). After each GRPO round, Search-E1 mines sibling trajectories generated by the policy itself and exposes the search skeleton of an efficient successful trajectory, that is, the sequence of queries it issued, as privileged context. A token level forward KL objective then aligns the policy under its standard inference context with its own distribution under this privileged context. In this way, the policy
    
[^190]: UniVLR：在多模态大语言模型的视觉潜在推理中统一文本与视觉

    UniVLR: Unifying Text and Vision in Visual Latent Reasoning for Multimodal LLMs

    [https://arxiv.org/abs/2605.11856](https://arxiv.org/abs/2605.11856)

    UniVLR提出一个统一的视觉潜在推理框架，将文本推理轨迹与辅助视觉证据共同压缩为视觉潜在标记，使多模态大模型仅通过视觉潜在空间完成推理并直接输出答案，摆脱了文本思维链与视觉标记交错的碎片化设计。

    

    多模态大语言模型越来越被期望能够“用图像思考”，然而现有的视觉潜在推理方法仍然依赖于显式的文本思维链与视觉潜在标记的交错设计。这种交错方式限制了效率，并使推理分散在相互独立的文本和视觉通道中。我们提出了UniVLR，这是一个统一的视觉潜在推理框架，它将文本推理和辅助视觉证据视为一个共享的视觉工作空间。UniVLR不再将文本思维链作为独立的推理时路径加以保留，而是将推理轨迹与辅助图像一同渲染，并学习将这种统一表示压缩为紧凑的视觉潜在标记。在推理时，模型仅通过视觉潜在标记进行推理并直接解码出最终答案，从而避免了外部工具调用和冗长的文本推理。在真实世界感知和视觉推理任务上的实验表明……

    arXiv:2605.11856v2 Announce Type: replace-cross  Abstract: Multimodal large language models are increasingly expected to perform thinking with images, yet existing visual latent reasoning methods still rely on explicit textual chain-of-thought interleaved with visual latent tokens. This interleaved design limits efficiency and keeps reasoning fragmented across separate text and vision channels. We propose UniVLR, a unified visual latent reasoning framework that treats textual reasoning and auxiliary visual evidence as a shared visual workspace. Instead of preserving text CoT as an independent inference-time path, UniVLR renders reasoning traces together with auxiliary images and learns to compress this unified representation into compact visual latent tokens. At inference time, the model reasons only through visual latents and directly decodes the final answer, avoiding both external tool calls and verbose text reasoning. Experiments on real-world perception and visual reasoning tasks 
    
[^191]: 指数调度在平均意义上是最优的吗？

    Are Exponential Schedules Best on Average?

    [https://arxiv.org/abs/2605.09781](https://arxiv.org/abs/2605.09781)

    该论文研究了随机停止时间下的平均损失问题，表明当确定性调度需要在所有较大的时间期限下保持较小的平均损失时，合适的指数调度在平均意义上是最优的。

    

    若干相同的处理器以选定长度的运行来处理若干问题。一次运行不间断地停留在同一个处理器上，多个处理器可以同时处理同一个问题，且只有完成的运行才能给出答案。工作会在一个随机时刻停止，此时需要对一个问题（均匀随机选取且独立于该停止时刻）给出答案。损失定义为经过的时间除以该问题最长已完成运行的长度。指数调度按顺序轮流服务问题和处理器且不产生空闲时间，其运行长度按固定比例因子增长；已知对于合适的比例因子，指数调度能够最小化最坏情况下的损失。本文研究了当停止时间在某个期限之前均匀分布时的平均损失。首先，我们省略固定时刻之前的所有内容，在该时刻每个问题都已获得答案。如果一个确定性调度需要在所有较大的时间期限下保持较小的平均损失，那么一个合适的指数调度是……

    arXiv:2605.09781v3 Announce Type: replace-cross  Abstract: Several identical processors work on several problems in runs of chosen lengths. A run stays on one processor without interruption, several processors may work on the same problem at the same time, and only completed runs give answers. The work is stopped at a random time, and an answer to one problem, chosen uniformly and independently of this time, is needed. The loss is the elapsed time divided by the length of the longest completed run for this problem. Exponential schedules serve problems and processors in turn without idle time, with run lengths growing by a constant factor; for a suitable factor they are known to minimise the worst-case loss. We study the average loss when the stopping time is uniform up to a horizon. First we leave out everything before a fixed time at which every problem has an answer. If one deterministic schedule has to keep the average small at all large horizons, a suitable exponential schedule is 
    
[^192]: XPERT：面向语言模型高效训练的专家知识迁移

    XPERT: Expert Knowledge Transfer for Effective Training of Language Models

    [https://arxiv.org/abs/2605.08842](https://arxiv.org/abs/2605.08842)

    提出XPERT框架，通过识别并复用MoE大模型中编码跨领域泛化知识的公共专家，提升不同规模语言模型的训练效果。

    

    混合专家架构的语言模型将知识组织到显式路由的专家模块中，使得专家级别的表示可追溯、可分析。通过分析MoE大语言模型中的专家激活模式，我们发现一部分专家在多样的知识领域中被持续激活。这些公共专家编码了跨领域、可泛化的知识，与模型的泛化能力密切相关，这自然引出一个问题：如何实际复用这类可识别的专家知识。基于这一观察，我们提出了XPERT框架，它从预训练的MoE大语言模型中提取、整合并复用专家知识，以支持不同模型规模下语言模型的高效训练。XPERT通过仅推理分析识别跨领域专家，通过张量分解精炼其表示，并将提取到的知识进行适配以供复用。

    arXiv:2605.08842v2 Announce Type: replace  Abstract: Mixture-of-Experts (MoE) language models organize knowledge into explicitly routed expert modules, making expert-level representations traceable and analyzable. By analyzing expert activation patterns in MoE large language models (LLMs), we find that a subset of experts is consistently activated across diverse knowledge domains. These common experts encode cross-domain, generalizable knowledge that is closely related to model generalization, naturally raising the question of how such identifiable expert knowledge can be practically reused. Motivated by this observation, we propose XPERT, a framework that extracts, consolidates, and reuses expert knowledge from pre-trained MoE LLMs to support more effective training of language models across different model scales. XPERT identifies cross-domain experts via inference-only analysis, refines their representations through tensor decomposition, and adapts the extracted knowledge to reuse i
    
[^193]: DeepTutor：迈向智能体化的个性化辅导

    DeepTutor: Towards Agentic Personalized Tutoring

    [https://arxiv.org/abs/2604.26962](https://arxiv.org/abs/2604.26962)

    DeepTutor 是一个开源个性化辅导系统，其核心创新是以单一智能体循环驱动的小型共享引擎，构建了辅导与练习基于学习者自身材料和历史的闭环互动，并支持可查看修正的学习者档案和可自由替换的知识库检索引擎。

    

    持续性的个性化辅导是最有效的教育形式之一，但很少有人能够获得。DeepTutor 是开源社区为扩大这种教育机会所做的努力，它提供了一个任何人都可以运行、检查、修改和扩展的学习工作空间。其核心理念是一个闭环，即辅导与练习相互促进，两者都根植于学习者自己的材料和学习历史。这个闭环运行在一个小型共享引擎之上。工作空间将每个科目的数据相互隔离。所有学习功能都建立在同一个智能体循环之上，这反映了我们的观点：专门的教育功能依赖于强大的通用智能体能力。知识库与智能体解耦，学习者可以选择适合自己材料的检索引擎。不断演进的学习者档案以可读文件的形式保存，学习者可以查看并修正。在这个引擎之上，运行着辅导与问题求解、练习与掌握路径、阅读等功能。

    arXiv:2604.26962v4 Announce Type: replace-cross  Abstract: Sustained, individual tutoring is among the most effective forms of education, and few people have access to it. DeepTutor is an open-source community's effort to widen that access, through a learning workspace that anyone can run, inspect, modify and extend. Its central idea is a closed loop in which tutoring and practice inform each other, both grounded in the learner's own materials and history. The loop runs on a small shared engine. Workspaces keep the data of each subject apart. A single agent loop underlies the learning features, reflecting our view that specialized educational functions depend on strong general agent capability. Knowledge bases are decoupled from the agent, so learners can choose the retrieval engine that suits their material. An evolving learner profile is kept as readable files that learners can check and correct. On this engine sit tutoring and problem solving, practice and mastery paths, reading, no
    
[^194]: 奖励科学过程：面向智能体数据分析的过程级奖励建模

    Rewarding the Scientific Process: Process-Level Reward Modeling for Agentic Data Analysis

    [https://arxiv.org/abs/2604.24198](https://arxiv.org/abs/2604.24198)

    该论文提出DataPRM，一种环境感知的生成式过程奖励模型，能够作为主动验证器自主与环境交互以探测中间执行状态、发现数据分析智能体的静默错误，并通过反思感知的三元奖励机制避免错误惩罚合理的探索性行为。

    

    过程奖励模型（PRMs）在数学等静态领域中增强大语言模型（LLMs）推理能力方面取得了显著成功。然而，它们在动态数据分析任务中的潜力仍未得到充分探索。在本工作中，我们首先进行了一项实证研究，揭示了通用领域的PRM难以有效监督数据分析智能体。具体而言，它们无法检测“静默错误”——即不触发解释器异常却产生错误结果的逻辑缺陷——并且会错误地惩罚探索性行为，将必要的试错探索误判为执行失败。为弥合这一差距，我们提出了DataPRM，一种新颖的环境感知生成式过程奖励模型，它能够：(1) 作为主动验证器，自主与环境交互以探测中间执行状态并发现静默错误；(2) 采用反思感知的三元奖励机制……

    arXiv:2604.24198v3 Announce Type: replace-cross  Abstract: Process Reward Models (PRMs) have achieved remarkable success in augmenting the reasoning capabilities of Large Language Models (LLMs) within static domains such as mathematics. However, their potential in dynamic data analysis tasks remains underexplored. In this work, we first present an empirical study revealing that general-domain PRMs struggle to supervise data analysis agents. Specifically, they fail to detect silent errors, logical flaws that yield incorrect results without triggering interpreter exceptions, and erroneously penalize exploratory actions, mistaking necessary trial-and-error exploration for grounding failures. To bridge this gap, we introduce DataPRM, a novel environment-aware generative process reward model that (1) can serve as an active verifier, autonomously interacting with the environment to probe intermediate execution states and uncover silent errors, and (2) employs a reflection-aware ternary rewar
    
[^195]: 放弃任务前应允许多少次失败

    How Many Failures to Allow before Abandoning a Task

    [https://arxiv.org/abs/2604.23581](https://arxiv.org/abs/2604.23581)

    论文提出了一种简单的重复尝试规则：将放弃成本除以单次尝试成本所得结果的48%作为允许失败次数上限（小数部分按其数值对应概率取整），可保证无论成功概率如何，其平均成本至多比掌握成功概率的最优规则高出48%。

    

    一次任务的失败尝试可以重复进行，但每次尝试都需要成本，而且任务可能毫无希望。何时应该放弃？我们假设每次尝试成本相同，并以相同的、事先未知的概率独立地取得成功。一次失败的尝试只能表明它失败了，而成功会被识别并终止任务。人们可以在第一次尝试之前或在任何一次失败后放弃，放弃有一个已知的成本。我们将某一规则的预期平均成本与一个了解成功概率（但不知道结果）的最优规则的成本进行比较。将放弃的成本除以单次尝试的成本（不取整），并取结果的48%作为允许失败次数的上限。当上限带有小数部分时，以等于该小数部分的概率向上取整，否则向下取整，并在达到上限时放弃。无论成功概率如何，该规则的预期平均成本至多比最优知情规则高出48%。该保证针对的是预期平均成本。

    arXiv:2604.23581v2 Announce Type: replace-cross  Abstract: A failed attempt at a task can be repeated, but attempts cost money, and the task may be hopeless. When should one give up? We assume that attempts cost the same and succeed independently with the same chance, about which nothing is known in advance. A failed attempt shows only that it failed, and success is recognised and ends the task. One may give up before the first attempt or after any failure, at a known cost. We compare the average cost of a rule with that of the best rule for somebody who knows the chance but not the outcomes. Divide the cost of giving up by that of one attempt, without rounding, and take 48 percent of the result as the limit on failures. Round a fractional limit up with probability equal to its fractional part, otherwise down, and give up when the limit is reached. Whatever the chance, this rule costs on average at most 48 percent more than the best informed rule. This guarantee concerns average cost o
    
[^196]: IG-Search：用于搜索增强推理的步骤级信息增益奖励

    IG-Search: Step-Level Information Gain Rewards for Search-Augmented Reasoning

    [https://arxiv.org/abs/2604.15148](https://arxiv.org/abs/2604.15148)

    该论文提出 IG-Search 强化学习框架，通过基于信息增益的步骤级奖励来衡量每次搜索查询的有效性，并借助逐 token 优势调制实现细粒度的步骤级信用分配，从而改进搜索增强推理。

    

    强化学习已成为训练大型语言模型执行搜索增强推理的有效范式。然而，现有方法依赖于轨迹级奖励，无法在 rollout 组内区分精确的搜索查询与模糊或冗余的搜索查询，并且当所有采样轨迹都失败时，梯度信号会坍缩到接近零。在本文中，我们提出了 IG-Search，这是一个引入基于信息增益的步骤级奖励的强化学习框架。对于每个搜索步骤，信息增益衡量检索到的文档相对于随机文档的反事实基线，能在多大程度上提高模型对标准答案的置信度，从而反映底层搜索查询的有效性。该信号通过 GRPO 中逐 token 的优势调制反馈到相应的搜索查询 token 上，实现了 rollout 内细粒度的步骤级信用分配。

    arXiv:2604.15148v2 Announce Type: replace  Abstract: Reinforcement learning has emerged as an effective paradigm for training large language models to perform search-augmented reasoning. However, existing approaches rely on trajectory-level rewards that cannot distinguish precise search queries from vague or redundant ones within a rollout group, and collapse to a near-zero gradient signal whenever every sampled trajectory fails. In this paper, we propose IG-Search, a reinforcement learning framework that introduces a step-level reward based on Information Gain (IG). For each search step, IG measures how much the retrieved documents improve the model's confidence in the gold answer relative to a counterfactual baseline of random documents, thereby reflecting the effectiveness of the underlying search query. This signal is fed back to the corresponding search-query tokens via per-token advantage modulation in GRPO, enabling fine-grained, step-level credit assignment within a rollout. Un
    
[^197]: 语言模型中数字的心理物理学：尺度、分布与边界

    Psychophysics of Number in Language Models: Scale, Spread and Boundaries

    [https://arxiv.org/abs/2603.20642](https://arxiv.org/abs/2603.20642)

    该预注册研究以心理物理学框架系统考察17个语言模型隐藏状态中数字表征的尺度、分布与边界，发现其中11个模型在早期层的数字后词元位置呈现数字间距随数值增大而收缩的现象，但未达到预注册的15个模型这一一般性结论门槛。

    

    心理物理学对系统所表示的任何量都会提出三个基本问题：它处于什么尺度上？其分布（离散程度）如何随大小变化？是否存在类别发生转变的断点？我们对来自四个系列的17个基础语言模型读取数字1至999（其中六个模型为1至557）时的隐藏状态提出这些问题。我们研究的是内部表征，而非模型的判断。该研究在另外三个模型上的先导实验之后进行了预注册，其主要测试旨在将数字的大小与其数位分离。尺度方面：在允许独立考虑数位与位值之后，17个模型中有11个在数字之后词元位置的早期层中表现出数字间距离随数值增大而收缩的现象。这低于我们预注册时设定的15个模型这一一般性结论门槛，因此我们不作出一般性断言。在Pythia系列之外，这一比例为11个中的9个，属于计划之外的分化。后续的模拟表明，仅由数位构成的编码也可能产生同样的结果……（原文摘要在此处截断）

    arXiv:2603.20642v2 Announce Type: replace-cross  Abstract: Psychophysics asks three basic questions about any quantity a system represents. What scale is it on? How does its spread change with size? Are there breaks where a category changes? We ask these questions of the hidden states of 17 base language models from four families as they read the numbers 1 to 999 (1 to 557 in six). We study internal representations, not judgements. The study was preregistered after pilot work on three other models, and its main test was designed to separate a number's size from its digits. Scale. In 11 of 17 models, distances between numbers shrink as the numbers grow, after allowing for separate digits and place value, at the token after the number in early layers. This is fewer than the 15 we had registered as the bar for a general claim, so we make none. Outside the Pythia family it was 9 of 11, an unplanned split. Later simulations show that codes made only of digits can give the same result if the
    
[^198]: AdaMem：面向长程对话智能体的自适应以用户为中心的记忆框架

    AdaMem: Adaptive User-Centric Memory for Long-Horizon Dialogue Agents

    [https://arxiv.org/abs/2603.16496](https://arxiv.org/abs/2603.16496)

    该论文提出AdaMem框架，将对话历史自适应地组织为工作记忆、情景记忆、人格记忆和图记忆四类，以用户为中心克服现有记忆系统过度依赖语义相似度、经验存储碎片化和记忆粒度静态化的三大挑战，从而支持长程对话智能体。

    

    大型语言模型（LLM）智能体日益依赖外部记忆来支持长程交互、个性化辅助和多步推理。然而，现有记忆系统仍面临三个核心挑战：它们往往过度依赖语义相似度，从而可能遗漏对以用户为中心的理解至关重要的证据；它们经常将相关经验存储为孤立的片段，削弱了时间和因果上的连贯性；并且它们通常采用静态的记忆粒度，无法很好地适应不同问题的需求。我们提出了AdaMem，一个面向长程对话智能体的自适应以用户为中心的记忆框架。AdaMem将对话历史组织为工作记忆、情景记忆、人格记忆和图记忆，使系统能够在统一框架内保留近期上下文、结构化的长期经验、稳定的用户特征以及感知关系的连接。在推理时，AdaMem首先……

    arXiv:2603.16496v3 Announce Type: replace  Abstract: Large language model (LLM) agents increasingly rely on external memory to support long-horizon interaction, personalized assistance, and multi-step reasoning. However, existing memory systems still face three core challenges: they often rely too heavily on semantic similarity, which can miss evidence crucial for user-centric understanding; they frequently store related experiences as isolated fragments, weakening temporal and causal coherence; and they typically use static memory granularities that do not adapt well to the requirements of different questions. We propose AdaMem, an adaptive user-centric memory framework for long-horizon dialogue agents. AdaMem organizes dialogue history into working, episodic, persona, and graph memories, enabling the system to preserve recent context, structured long-term experiences, stable user traits, and relation-aware connections within a unified framework. At inference time, AdaMem first resolv
    
[^199]: 通过解耦信息瓶颈缓解多语言LLM-as-a-Judge中的翻译腔偏差

    Mitigating Translationese Bias in Multilingual LLM-as-a-Judge via Disentangled Information Bottleneck

    [https://arxiv.org/abs/2603.10351](https://arxiv.org/abs/2603.10351)

    本文提出DIBJudge微调框架，通过解耦信息瓶颈方法（变分信息压缩与交叉协方差惩罚）分离伪相关偏差因素，有效缓解多语言LLM评估中系统性偏好机器翻译文本的翻译腔偏差。

    

    大语言模型（LLMs）已成为多语言评估的标准，然而它们表现出严重的系统性翻译腔偏差。本文将翻译腔偏差定义为LLM系统性地偏好机器翻译文本而非人工撰写的参考文本，尤其是在低资源语言中。我们将这种偏差归因于以下两个方面的伪相关：（i）与英语的潜在流形对齐，以及（ii）跨语言可预测性。为了缓解这种偏差，我们提出了DIBJudge，一个鲁棒的微调框架，它通过变分信息压缩学习一个最小充分、对判断至关重要的表示，同时将伪相关因素显式隔离到专用的偏差分支中。此外，我们引入了交叉协方差惩罚项，显式抑制鲁棒表示与偏差表示之间的统计依赖性，从而促进有效的解耦。在多语言评估上的广泛实验验证了该方法的有效性。

    arXiv:2603.10351v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have become a standard for multilingual evaluation, yet they exhibit a severe systematic translationese bias. In this paper, translationese bias is characterized as LLMs systematically favoring machine-translated text over human-authored references, particularly in low-resource languages. We attribute this bias to spurious correlations with (i) latent manifold alignment with English and (ii) cross-lingual predictability. To mitigate this bias, we propose DIBJudge, a robust fine-tuning framework that learns a minimally sufficient, judgment-critical representation via variational information compression, while explicitly isolating spurious factors into the dedicated bias branch. Furthermore, we incorporate a cross-covariance penalty that explicitly suppresses statistical dependence between robust and bias representations, thereby encouraging effective disentanglement. Extensive evaluations on multilin
    
[^200]: 利用用户日志改进大语言模型系统

    Improve Large Language Model Systems with User Logs

    [https://arxiv.org/abs/2602.06470](https://arxiv.org/abs/2602.06470)

    提出了UNO统一框架，通过将非结构化、嘈杂的用户日志提炼为有用信号并解决离策略优化问题，实现大语言模型系统在真实部署环境中的持续改进。

    

    长期以来，扩大训练数据规模和模型参数规模一直推动着大语言模型（LLM）的进步，但这一范式日益受到高质量数据稀缺以及计算成本上升带来的边际收益递减的制约。因此，近期的研究越来越多地聚焦于从真实部署环境中进行持续学习，其中用户交互日志为模型提供了真实人类反馈和过程知识的丰富来源。然而，从用户日志中学习极具挑战性，因为日志具有非结构化和嘈杂的特性。原生LLM往往难以从嘈杂的用户行为中区分出有用的反馈信号，而用户日志收集与模型优化之间的差异（例如离策略优化问题）进一步加剧了这一难题。为此，我们提出了UNO（User log-driveN Optimization，用户日志驱动优化），这是一个利用用户日志改进大语言模型系统（LLMsys）的统一框架。UNO首先将日志提炼为半结构化……

    arXiv:2602.06470v4 Announce Type: replace-cross  Abstract: Scaling training data and model parameters has long driven progress in large language models (LLMs), but this paradigm is increasingly constrained by the scarcity of high-quality data and diminishing returns from rising computational costs. As a result, recent work increasingly focuses on continual learning from real-world deployment, where user interaction logs provide a rich source of authentic human feedback and procedural knowledge. However, learning from user logs is challenging due to their unstructured and noisy nature. Vanilla LLMs often struggle to distinguish useful feedback signals from noisy user behavior, and the disparity between user log collection and model optimization (e.g., the off-policy optimization problem) further strengthens the problem. To this end, we propose UNO (User log-driveN Optimization), a unified framework for improving LLM systems (LLMsys) with user logs. UNO first distills logs into semi-stru
    
[^201]: SAGE：面向深度研究智能体的科学文献检索基准测试与改进

    SAGE: Benchmarking and Improving Scientific Literature Retrieval for Deep Research Agents

    [https://arxiv.org/abs/2602.05975](https://arxiv.org/abs/2602.05975)

    该论文提出了SAGE基准（涵盖四个科学领域的1200个推理密集型查询、基于18万篇论文的语料库），评估并揭示了现有前沿深度研究智能体在特定领域语料库上难以全面识别相关科学文献的问题，并进一步探索改进其检索机制的方法。

    

    深度研究智能体通过自主搜索、浏览和综合在线来源的证据，在处理复杂查询方面展现出了强大的潜力。然而，它们的检索机制在很大程度上仍然是围绕专有的网络搜索API构建的，而许多现实世界的应用需要智能体在特定领域的语料库上运行，例如科学文献集合或专门的内部报告。这一差距提出了一个关键问题：深度研究智能体能否有效地在特定领域的语料库上运行？为了研究这个问题，我们聚焦于科学文献检索，并介绍了SAGE，这是一个涵盖四个科学领域、包含1200个推理密集型查询的基准测试，构建于一个由180,000篇论文组成的语料库之上。我们评估了七个前沿的深度研究智能体，发现所有系统都难以全面地识别相关论文。以开源智能体为骨干，我们进一步将BM25与基于嵌入的方法进行比较……

    arXiv:2602.05975v3 Announce Type: replace-cross  Abstract: Deep research agents have shown strong potential for complex queries by autonomously searching, browsing, and synthesizing evidence from online sources. However, their retrieval mechanisms are still largely built around proprietary web search APIs, while many real-world applications require agents to operate over domain-specific corpora such as scientific collections, or specialized internal reports. This gap raises a critical question: can deep research agents effectively operate over domain-specific corpora? To investigate this question, we focus on scientific literature retrieval and introduce SAGE, a benchmark of 1,200 reasoning-intensive queries across four scientific domains, built over a corpus of 180,000 papers. We evaluate seven frontier deep research agents and find that all systems struggle to comprehensively identify relevant papers. Using open-source agents as the backbone, we further compare BM25 with embedding-ba
    
[^202]: Kimi K2.5：视觉智能体智能

    Kimi K2.5: Visual Agentic Intelligence

    [https://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)

    Kimi K2.5 通过文本-视觉联合预训练、零视觉 SFT 和联合强化学习实现两种模态的相互增强，并引入 Agent Swarm 并行智能体编排框架（较单智能体延迟降低至多 4.5 倍），在编程、视觉、推理和智能体任务上达到最先进水平。

    

    我们推出了 Kimi K2.5，一个旨在推进通用智能体智能的开源多模态智能体模型。K2.5 强调文本与视觉的联合优化，使两种模态相互增强，这包括一系列技术，如文本-视觉联合预训练、零视觉监督微调（zero-vision SFT）以及文本-视觉联合强化学习。在此多模态基础之上，K2.5 引入了 Agent Swarm（智能体集群），这是一个自主导向的并行智能体编排框架，能够动态地将复杂任务分解为异构子问题并并发执行。大量评估表明，Kimi K2.5 在包括编程、视觉、推理和智能体任务在内的多个领域均取得了最先进的结果。与单智能体基线相比，Agent Swarm 还可将延迟降低至多 4.5 倍。我们发布了经过后训练的 Kimi K2.5 模型检查点，以促进智能体智能的未来研究与实际应用。

    arXiv:2602.02276v3 Announce Type: replace-cross  Abstract: We introduce Kimi K2.5, an open-source multimodal agentic model designed to advance general agentic intelligence. K2.5 emphasizes the joint optimization of text and vision so that two modalities enhance each other. This includes a series of techniques such as joint text-vision pre-training, zero-vision SFT, and joint text-vision reinforcement learning. Building on this multimodal foundation, K2.5 introduces Agent Swarm, a self-directed parallel agent orchestration framework that dynamically decomposes complex tasks into heterogeneous sub-problems and executes them concurrently. Extensive evaluations show that Kimi K2.5 achieves state-of-the-art results across various domains including coding, vision, reasoning, and agentic tasks. Agent Swarm also reduces latency by up to $4.5\times$ over single-agent baselines. We release the post-trained Kimi K2.5 model checkpoint to facilitate future research and real-world applications of ag
    
[^203]: Zonkey：一种具有可微分分词与概率注意力的分层扩散语言模型

    Zonkey: A Hierarchical Diffusion Language Model with Differentiable Tokenization and Probabilistic Attention

    [https://arxiv.org/abs/2601.21768](https://arxiv.org/abs/2601.21768)

    Zonkey 提出了一种将可微分分词器内置于网络的分层非自回归扩散语言模型，通过概率注意力建模无硬边界、可重叠的文本单元，实现从字符到词乃至更长单元的并行层级化生成。

    

    大多数语言模型通过在训练前就固定好的分词器来读取文本。近期的模型虽然能学习文本分割方式，但它们是自回归的，仍然逐字符地生成文本。Zonkey 是一个分层、非自回归的语言模型，从字符开始训练，分词器内置于网络之中。每一层将其 token 分组为单元，并将每个单元压缩为一个向量，即其编码。一个编码可以在一个并行步骤中展开回整个单元，而这些编码又成为下一层的 token：字符变成类似词的单元，再变成更长的单元。Zonkey 建立在一个不同寻常的文本模型之上：一个单元没有硬性的结尾。它是一个无限的 token 序列，每个 token 都配有一个表示“它仍属于该单元”的概率，即其存在性。边界只是对边界之后的内容进行折扣，而不做任何截断，因此单元可以重叠，且无需结束符。三个想法使该模型可训练。第一，概率注意力：存在性进入注意力……

    arXiv:2601.21768v2 Announce Type: replace  Abstract: Most language models read text through a tokenizer that is fixed before training. Recent models learn the segmentation, but they are autoregressive and still write character by character. Zonkey is a hierarchical, non-autoregressive language model trained from characters, with the tokenizer inside the network. Each level groups its tokens into units and compresses each into one vector, its code. A code unfolds back into its whole unit in one parallel step, and codes are the tokens of the next level: characters become word-like units, then longer ones. Zonkey rests on an unusual model of text: a unit has no hard end. It is an infinite sequence of tokens, each paired with the probability that it still belongs to the unit, its existence. A boundary discounts what comes after it and cuts nothing off, so units overlap and need no end token. Three ideas make this model trainable. First, Probabilistic Attention: existence enters attention a
    
[^204]: MAGA-Bench：基于对齐检测的机器增强生成文本基准

    MAGA-Bench: Machine-Augment-Generated Text via Alignment Detection Benchmark

    [https://arxiv.org/abs/2601.04633](https://arxiv.org/abs/2601.04633)

    该论文提出基于对齐的生成式数据增强这一数据集构建新维度，并构建了含新型交叉互惠奖励对抗强化学习方法的MAGA-Bench基准，通过提升机器生成文本与人类文本的分布相似性，使12个检测器的AUC平均下降8.13个百分点。

    

    仅靠跨领域和跨生成器来多样化训练数据，可能不足以提升机器生成文本（MGT）检测器的泛化能力。先前的研究将跨提示泛化与“类人对齐”联系起来，即机器生成文本与人类撰写文本（HWT）之间的分布相似性。我们提出基于对齐的生成式数据增强，作为数据集构建的一个全新基础维度。MAGA-Bench 在20个领域、12个生成器和两种语言上比较了四种方法，并保持人类文本及“标题到生成器”的分配不变。这些方法涵盖提示构建、推理时优化以及对抗强化学习。针对最后一种方法，我们提出了交叉互惠奖励，让生成器组从彼此的检测器获得奖励。在英文实验中，数据增强提升了机器生成文本与人类撰写文本之间的分布相似性，并使全部12个检测器的AUC降低了8.13个百分点。

    arXiv:2601.04633v3 Announce Type: replace  Abstract: Diversifying training data across domains and generators alone may be insufficient to improve the generalization of Machine-Generated Text (MGT) detectors. Prior work links cross-prompt generalization to human-like alignment, the distributional similarity between MGT and Human-Written Text (HWT). We propose alignment-based generation augmentation as a new fundamental dimension of dataset construction. MAGA-Bench compares four methods across 20 domains, 12 generators, and two languages, holding human texts and title-to-generator assignments fixed. These methods span prompt construction, inference-time refinement, and adversarial reinforcement learning. For the latter, we propose Cross-Mutual Reward (CMR), where generator groups receive rewards from each other's detectors. In our English experiments, augmentation increases the distributional similarity between MGTs and HWTs. It lowers AUC for all 12 detectors by 8.13 percentage points 
    
[^205]: REAP：基于显式原子先验的高效免训练化学推理

    REAP: Towards Effective Training-Free Chemical Reasoning with Explicit Atomic Priors

    [https://arxiv.org/abs/2512.19240](https://arxiv.org/abs/2512.19240)

    REAP是一个免训练框架，通过外部原子级知识库为大语言模型提供显式化学先验，实现动态、可解释的化学推理，同时不损害模型的通用能力。

    

    大语言模型（LLM）展现出强大的通用推理能力，但由于缺乏精确化学推理所需的显式先验知识，在分子科学领域表现不佳。现有解决方案将先验知识注入模型参数中，但这种静态耦合方式阻碍了知识的快速更新，且往往会损害模型的通用能力。为解决这一问题，我们提出了REAP——一个免训练框架，它为LLM配备外部知识库，使其能够基于检索到的化学先验进行动态推理。REAP实现了一个结构化推理流程：从我们构建的原子级知识库中自主选择相关先验、检索类比示例，并综合这些信息以引导LLM的决策。该架构在保持LLM固有通用智能的同时，确保了可解释性与适应性。实验表明，REAP优于当前的推理方法。

    arXiv:2512.19240v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) exhibit strong general reasoning but struggle in molecular science due to the lack of explicit priors required for precise chemical reasoning. Current solutions inject priors into parameters, but this static coupling hinders rapid knowledge updates and often compromises the model's general capabilities. To address this, we introduce \textbf{REAP}, a training-free framework that equips LLMs with an external knowledge base, enabling them to reason over retrieved chemical priors dynamically. REAP implements a structured reasoning pipeline that autonomously selects relevant priors from our constructed atom-level knowledge base, retrieves analogue exemplars, and synthesizes these information to guide the LLM's decision-making. This architecture ensures interpretability and adaptability while preserving the LLM's intrinsic general intelligence. Experiments show that REAP outperforms current reasoning meth
    
[^206]: 基于提示优化的在线学习防御方法对抗迭代式越狱攻击

    Online Learning Defense against Iterative Jailbreak Attacks via Prompt Optimization

    [https://arxiv.org/abs/2510.17006](https://arxiv.org/abs/2510.17006)

    提出一种基于在线学习与强化学习的提示优化防御框架，通过在推理过程中定期更新提示优化模型，主动破坏迭代式越狱攻击的试错循环，确保对无害任务恰当响应并明确拒绝有害提示。

    

    迭代式越狱方法通过反复改写提示词并输入到大语言模型（LLM）中以诱导有害输出——利用模型之前的回复来指导每一次新的迭代——已被发现是一种非常有效的攻击策略。尽管这是针对大语言模型及其安全机制的有效攻击策略，现有防御方法并未主动破坏这种动态的试错循环。我们提出了一个防御框架，在推理过程中使用在线学习定期更新提示优化模型。利用有害的越狱生成提示与典型的无害提示之间的区别，我们引入了一种基于强化学习的方法，通过优化提示来确保模型对无害任务给出恰当的响应，同时明确拒绝有害提示。此外，为了防止模型对攻击期间探索的狭窄的部分输入改写范围产生过拟合，我们引入了Past……（原文摘要在此处截断）

    arXiv:2510.17006v2 Announce Type: replace  Abstract: Iterative jailbreak methods that repeatedly rewrite and input prompts into large language models (LLMs) to induce harmful outputs -- using the model's previous responses to guide each new iteration -- have been found to be a highly effective attack strategy. Despite being an effective attack strategy against LLMs and their safety mechanisms, existing defenses do not proactively disrupt this dynamic trial-and-error cycle. We propose a defense framework that uses online learning to update a prompt optimization model periodically during inference. Leveraging the distinctions between harmful jailbreak-generated prompts and typical harmless prompts, we introduce a reinforcement learning-based approach that optimizes prompts to ensure appropriate responses for harmless tasks while explicitly rejecting harmful prompts. Additionally, to curb overfitting to the narrow band of partial input rewrites explored during an attack, we introduce Past
    
[^207]: 对比式弱到强泛化

    Contrastive Weak-to-strong Generalization

    [https://arxiv.org/abs/2510.07884](https://arxiv.org/abs/2510.07884)

    本文发现隐式奖励与对比解码在结构上等价，并提出ConG框架，利用对齐前后弱模型之间的对比解码来生成更高质量的训练样本，从而提升弱到强泛化的可靠性、去噪能力和鲁棒性。

    

    弱到强泛化为扩展大语言模型（LLM）提供了一个有前景的范式，其做法是在由对齐后的较弱模型生成的样本上训练更强的模型，而无需人类反馈或显式的奖励建模。然而，弱模型输出中存在的噪声和偏差阻碍了该方法的鲁棒性和泛化能力，限制了其实际适用性。为应对这一挑战，我们利用隐式奖励——即通过对数似然比来近似显式奖励——并揭示其与对比解码（CD）之间的结构等价性，后者是一种已被证明能减少LLM生成中噪声的解码策略。基于这一联系，我们提出了对比式弱到强泛化（ConG）框架，该框架在对齐前后的弱模型之间采用对比解码，以生成更高质量的样本。这一方法实现了更可靠的能力迁移、去噪以及更强的鲁棒性，适……（原文截断）

    arXiv:2510.07884v4 Announce Type: replace-cross  Abstract: Weak-to-strong generalization provides a promising paradigm for scaling large language models (LLMs) by training stronger models on samples from aligned weaker ones, without requiring human feedback or explicit reward modeling. However, its robustness and generalization are hindered by the noise and biases in weak-model outputs, which limit its applicability in practice. To address this challenge, we leverage implicit rewards, which approximate explicit rewards through log-likelihood ratios, and reveal their structural equivalence with Contrastive Decoding (CD), a decoding strategy shown to reduce noise in LLM generation. Building on this connection, we propose Contrastive Weak-to-Strong Generalization (ConG), a framework that employs contrastive decoding between pre- and post-alignment weak models to generate higher-quality samples. This approach enables more reliable capability transfer, denoising, and improved robustness, su
    
[^208]: Think-on-Graph 3.0：基于多智能体双重演化上下文检索的异构图高效自适应大语言模型推理

    Think-on-Graph 3.0: Efficient and Adaptive LLM Reasoning on Heterogeneous Graphs via Multi-Agent Dual-Evolving Context Retrieval

    [https://arxiv.org/abs/2509.21710](https://arxiv.org/abs/2509.21710)

    提出了ToG-3框架，通过多智能体双重演化机制在推理过程中同时自适应演化查询与检索子图，动态构建“块—三元组—社区”异构图索引，摆脱了对高质量知识图谱的依赖，实现高效精准的检索增强推理。

    

    基于图的检索增强生成已成为利用外部知识增强大语言模型的重要范式。然而，现有方法受限于对高质量知识图谱的依赖：人工构建的知识图谱难以规模化，而自动抽取的知识图谱则受限于大语言模型抽取器的性能，尤其是在使用较小的本地部署模型时。为解决这一问题，我们提出了Think-on-Graph 3.0（ToG-3），这是一个采用多智能体上下文演化与检索机制的新颖框架。其核心贡献是动态构建并迭代优化“块—三元组—社区”异构图索引，该索引由双重演化过程驱动，在推理过程中自适应地同时演化查询与检索到的子图。ToG-3能够针对查询动态构建定向的图索引，实现精确的证据检索和……

    arXiv:2509.21710v3 Announce Type: replace  Abstract: Graph-based Retrieval-Augmented Generation (GraphRAG) has become an important paradigm for enhancing Large Language Models (LLMs) with external knowledge. However, existing approaches are constrained by their reliance on high-quality knowledge graphs: manually built ones are not scalable, while automatically extracted ones are limited by the performance of LLM extractors, especially when using smaller, locally deployed models. To address this, we introduce Think-on-Graph 3.0 (ToG-3), a novel framework featuring a Multi-Agent Context Evolution and Retrieval (MACER) mechanism. Its core contribution is the dynamic construction and iterative refinement of a Chunk--Triplet--Community heterogeneous graph index, powered by a dual-evolution process that adaptively evolves both the query and the retrieved subgraph during reasoning. ToG-3 dynamically builds a targeted graph index tailored to the query, enabling precise evidence retrieval and r
    
[^209]: ROVER：基于视觉语言模型的视频递归推理框架，用于具身任务

    ROVER: Recursive Reasoning Over Videos with Vision-Language Models for Embodied Tasks

    [https://arxiv.org/abs/2508.01943](https://arxiv.org/abs/2508.01943)

    ROVER通过将长时程视频轨迹递归分解为较短的子任务片段，使视觉语言模型能够在不丢失全局上下文的情况下对具身任务视频进行更聚焦、更准确的时序局部推理。

    

    视觉语言模型（VLMs）在多样的图像理解任务中已展现出令人印象深刻的能力，但在需要对视频中较长的相机帧序列进行推理的场景中仍然表现不佳。这限制了它们在具身场景中的应用，因为具身任务需要在任务尝试的每一时刻对来自连续视觉输入流的长帧序列进行推理。为了解决这一局限，我们提出了ROVER（Reasoning Over VidEo Recursively，即视频递归推理），这是一个使模型能够将长时程视频轨迹递归地分解为对应轨迹内较短子任务的片段的框架。通过这种方式，ROVER能够在时间上局部化的帧序列上进行更聚焦、更准确的推理，同时不丢失全局上下文。我们使用上下文学习方法实现了ROVER，并在多样的OpenX Embodiment视频以及一个源自RoboCasa的新数据集上对其进行了评估，该数据集由……（原文摘要在此处被截断）

    arXiv:2508.01943v3 Announce Type: replace-cross  Abstract: Vision-language models (VLMs) have exhibited impressive capabilities across diverse image understanding tasks, but still struggle in settings that require reasoning over extended sequences of camera frames from a video. This limits their utility in embodied settings, which require reasoning over long frame sequences from a continuous stream of visual input at each moment of a task attempt. To address this limitation, we propose ROVER (Reasoning Over VidEo Recursively), a framework that enables the model to recursively decompose long-horizon video trajectories into segments corresponding to shorter subtasks within the trajectory. In doing so, ROVER facilitates more focused and accurate reasoning over temporally localized frame sequences without losing global context. We evaluate ROVER, implemented using an in-context learning approach, on diverse OpenX Embodiment videos and on a new dataset derived from RoboCasa that consists of
    
[^210]: DualEdit：通过肯定-拒绝调节缓解大语言模型后门编辑中的安全回退

    DualEdit: Mitigating Safety Fallback in LLM Backdoor Editing via Affirmation-Refusal Regulation

    [https://arxiv.org/abs/2506.13285](https://arxiv.org/abs/2506.13285)

    提出双目标模型编辑框架DualEdit，借助动态损失加权和价值锚定两项技术，同时促进肯定词元、抑制拒绝词元，从而有效缓解安全对齐模型后门编辑中的“安全回退”现象。

    

    arXiv:2506.13285v3 公告类型： replace 摘要：经过安全对齐的大语言模型（LLM）仍然容易受到后门攻击。近期基于模型编辑的方法通过直接修改少量参数，将触发词映射为攻击者期望的行为，从而实现高效的后门注入。然而，我们发现现有的基于编辑的攻击在安全对齐机制下往往不稳定：被编辑的模型可能在生成开始时输出肯定性前缀，但在后续生成过程中又回退为拒绝回复。我们将这一现象称为“安全回退”。为缓解该现象，我们提出了DualEdit，一个双目标模型编辑框架，可同时促进肯定性词元的生成并抑制拒绝性词元。DualEdit进一步通过两种互补技术解决了两个关键挑战——目标不平衡与拒绝多样性：(1) 动态损失加权，利用编辑前模型校准两个目标之间的相对尺度以稳定优化过程；(2) 价值锚定，……（原文在此处截断）

    arXiv:2506.13285v3 Announce Type: replace  Abstract: Safety-aligned large language models (LLMs) remain vulnerable to backdoor attacks. Recent model editing-based approaches enable efficient backdoor injection by directly modifying a small set of parameters to map triggers to attacker-desired behaviors. However, we find that existing editing-based attacks are often unstable under safety alignment: the edited model may start with an affirmative prefix but later revert to refusals during generation. We term this phenomenon safety fallback. To mitigate it, we propose DualEdit, a dual-objective model editing framework that simultaneously promotes affirmative tokens and suppresses refusal tokens. DualEdit further addresses two key challenges -- objective imbalance and refusal diversity -- via two complementary techniques: (1) Dynamic loss weighting, which calibrates the relative scales of the two objectives using the pre-edited model to stabilize optimization, and (2) Value anchoring, which
    
[^211]: 从独立大语言模型到集成智能：复合人工智能系统综述

    From Standalone LLMs to Integrated Intelligence: A Survey of Compound Al Systems

    [https://arxiv.org/abs/2506.04565](https://arxiv.org/abs/2506.04565)

    该综述将分散于各研究社区的复合人工智能系统研究沿检索增强生成、大语言模型智能体、多模态大语言模型和编排调度四个维度进行系统梳理，比较了各维度内的设计选择，并揭示了错误、成本、延迟和安全风险在不同模块间的传播规律。

    

    越来越多的最先进人工智能成果并非来自单一模型，而是来自复合人工智能系统（CAIS）：大语言模型与检索器、工具、感知模块和控制逻辑协同工作。相关研究分散在各个独立的研究社区中。本综述从四个维度将这些研究汇聚在一起：检索增强生成、大语言模型智能体、多模态大语言模型和编排调度。它比较了每个维度内的设计选择，并展示了错误、成本、延迟和安全风险如何在这些维度之间传播。本综述还涵盖了评估实践，以及关于何时单一模型仍然足够使用的指导建议。

    arXiv:2506.04565v3 Announce Type: replace-cross  Abstract: A growing share of state-of-the-art AI results comes not from a single model but from compound AI systems (CAIS): large language models working with retrievers, tools, perception modules, and control logic. The research behind them is scattered across separate communities. This survey brings it together along four axes: retrieval-augmented generation, LLM agents, multimodal LLMs, and orchestration. It compares the design choices within each axis and shows how errors, cost, latency, and security risks travel between them. It also covers evaluation practice and guidance on when a single model is still enough.
    
[^212]: 通过检索增强大语言模型中的原子事实核查提升医疗问答的可靠性与可解释性

    Improving Reliability and Explainability of Medical Question Answering through Atomic Fact Checking in Retrieval-Augmented LLMs

    [https://arxiv.org/abs/2505.24830](https://arxiv.org/abs/2505.24830)

    该论文提出一种原子事实核查框架，将检索增强大语言模型生成的医疗问答答案分解为原子事实并逐一对照权威医学指南知识库验证，从而精确识别并纠正错误陈述，显著提升答案的可靠性与可解释性。

    

    背景：大语言模型（LLM）具备广泛的医学知识，但容易产生幻觉，且事实层面的可解释性较低，这限制了其在临床中的实际应用和监管合规性。现有方法（如检索增强生成）通过将答案锚定于源文档在一定程度上缓解了这些问题，但这些问题依然存在。目标：我们提出了一种原子事实核查框架，旨在提升大语言模型在医疗长篇问答中的可靠性与可解释性。该方法将生成的答案分解为离散的原子事实，并逐一对照权威医学指南知识库进行验证，从而能够精确识别并纠正错误陈述，同时明确关联到支持性文献。方法：大语言模型生成的答案被分解为原子事实（最小的自足信息单元），每条事实均经过评估……

    arXiv:2505.24830v4 Announce Type: replace-cross  Abstract: Background: Large language models (LLMs) exhibit extensive medical knowledge but are prone to hallucinations and show low fact-level explainability, limiting clinical adoption and regulatory compliance. Existing approaches, such as retrieval-augmented generation, partially address these issues by grounding answers in source documents; however, these problems persist.   Objective: We propose an atomic fact-checking framework designed to enhance the reliability and explainability of LLMs in medical long-form question answering (Q&A). By decomposing generated answers into discrete atomic facts and verifying each against an authoritative knowledge base of medical guidelines, this approach enables precise identification and correction of incorrect statements alongside explicit linkage to supporting literature.   Methods: LLM-generated answers are decomposed into atomic facts (smallest self-contained information units), each assessed
    
[^213]: AdaReTaKe：面向视频语言理解的自适应冗余缩减以感知更长视频

    AdaReTaKe: Adaptive Redundancy Reduction to Perceive Longer for Video-language Understanding

    [https://arxiv.org/abs/2503.12559](https://arxiv.org/abs/2503.12559)

    提出无需训练的AdaReTaKe方法，通过自适应地在时间维度和模型层级间分配压缩率来减少视觉冗余，将多模态大语言模型的视频处理能力从256帧提升至2048帧，并在多个长视频理解基准上显著超越现有方法。

    

    多模态大语言模型（MLLMs）已经革新了视频理解领域，但在处理长视频时仍然受到上下文长度的限制。近期的方法通过统一利用视觉冗余来压缩视频，取得了不错的效果。然而，我们的定量分析表明，冗余在时间和模型层级之间变化显著，因此需要一种更灵活的压缩策略。我们提出了AdaReTaKe，这是一种无需训练的方法，通过在时间和模型层级之间分配压缩率来灵活地减少视觉冗余，并具有理论保证。将该 方法集成到最先进的多模态大语言模型中，AdaReTaKe在保留关键信息的同时，将处理能力从256帧提升至2048帧。在VideoMME、MLVU、LongVideoBench和LVBench数据集上的实验表明，AdaReTaKe在7B和72B模型上分别比现有方法提升了2.3%和2.8%，且改进幅度甚至更大。

    arXiv:2503.12559v3 Announce Type: replace-cross  Abstract: Multimodal Large Language Models (MLLMs) have revolutionized video understanding, yet are still limited by context length when processing long videos. Recent methods compress videos by leveraging visual redundancy uniformly, yielding promising results. Nevertheless, our quantitative analysis shows that redundancy varies significantly across time and model layers, necessitating a more flexible compression strategy. We propose AdaReTaKe, a training-free method that flexibly reduces visual redundancy by allocating compression ratios among time and layers with theoretical guarantees. Integrated into state-of-the-art MLLMs, AdaReTaKe improves processing capacity from 256 to 2048 frames while preserving critical information. Experiments on VideoMME, MLVU, LongVideoBench, and LVBench datasets demonstrate that AdaReTaKe outperforms existing methods by 2.3% and 2.8% for 7B and 72B models, respectively, with even greater improvements of 
    
[^214]: 面向多语言大语言模型的平衡多因素上下文学习

    Balanced Multi-Factor In-Context Learning for Multilingual Large Language Models

    [https://arxiv.org/abs/2502.11495](https://arxiv.org/abs/2502.11495)

    提出BMF-ICL方法，通过量化和平衡语义相似性、语言对齐和特定语言性能三个关键因素来优化多语言大语言模型的上下文学习示例选择，在mCSQA和TYDI数据集上超越所有基线。

    

    多语言大语言模型（MLLMs）能够利用上下文学习（ICL），通过跨语言知识迁移在不更新参数的情况下实现高性能。然而，其效果对示例选择高度敏感，尤其是在多语言环境中。基于现有工作的发现，有三个关键因素影响多语言ICL：（1）语义相似性、（2）语言对齐以及（3）特定语言性能。然而，现有方法独立地处理这些因素，没有明确解耦它们的综合影响，使得最优示例选择尚未得到充分探索。为填补这一空白，我们提出了平衡多因素ICL（BMF-ICL），这是一种量化和最优平衡这些因素以改进示例选择的方法。在mCSQA和TYDI数据集上对四个MLLMs的实验中，BMF-ICL在大多数设置中优于所有基线方法。消融研究表明，所有三个因素……

    arXiv:2502.11495v2 Announce Type: replace  Abstract: Multilingual large language models (MLLMs) are able to leverage in-context learning (ICL) to achieve high performance by leveraging cross-lingual knowledge transfer without parameter updates. However, their effectiveness is highly sensitive to example selection, particularly in multilingual settings. Based on the findings of existing work, three key factors influence multilingual ICL: (1) semantic similarity, (2) linguistic alignment, and (3) language-specific performance. However, existing approaches address these factors independently, without explicitly disentangling their combined impact, leaving optimal example selection underexplored. To address this gap, we propose balanced multi-factor ICL (BMF-ICL), a method that quantifies and optimally balances these factors for improved example selection. Across four MLLMs on mCSQA and TYDI, BMF-ICL outperforms all baselines in most settings. Ablation studies show that all three factors c
    
[^215]: AnyEdit：编辑语言模型中编码的任何知识

    AnyEdit: Edit Any Knowledge Encoded in Language Models

    [https://arxiv.org/abs/2502.05628](https://arxiv.org/abs/2502.05628)

    AnyEdit提出了一种新的自回归编辑范式，通过将长篇多格式知识分解为顺序块并迭代编辑每个块中的关键token，突破了现有方法仅能编辑单个token隐藏状态的“效力屏障”限制，在多个基准测试中性能提升21.5%。

    

    大型语言模型（LLMs）经常产生错误或过时的信息，因此需要高效且精确的知识更新。然而，当前的模型编辑方法难以处理多种格式的长篇知识，例如诗歌、代码片段和数学推导。这些局限性源于它们依赖编辑单个token的隐藏状态，我们将这一限制称为“效力屏障”。为了解决这个问题，我们提出了AnyEdit，一种新的自回归编辑范式。它将长篇知识分解为顺序块，并迭代地编辑每个块中的关键token，从而确保输出的一致性和准确性。在理论上，我们基于互信息链式法则为AnyEdit提供了理论支撑，证明了其更新LLM中任何知识的能力。在实证方面，它在包括UnKEBench、AKEW以及我们新提出的面向长篇多格式知识的EditEverything数据集等基准测试中，性能超越强基线方法21.5%。

    arXiv:2502.05628v4 Announce Type: replace  Abstract: Large language models (LLMs) often produce incorrect or outdated information, necessitating efficient and precise knowledge updates. Current model editing methods, however, struggle with long-form knowledge in diverse formats, such as poetry, code snippets, and mathematical derivations. These limitations arise from their reliance on editing a single token's hidden state, a limitation we term as "efficacy barrier". To solve this, we propose AnyEdit, a new autoregressive editing paradigm. It decomposes long-form knowledge into sequential chunks and iteratively edits the key token in each chunk, ensuring consistent and accurate outputs. Theoretically, we ground AnyEdit in the Chain Rule of Mutual Information, showing its ability to update any knowledge within LLMs. Empirically, it outperforms strong baselines by 21.5% on benchmarks including UnKEBench, AKEW, and our new EditEverything dataset for long-form diverse-formatted knowledge. A
    
[^216]: ERUPD——英语到罗马乌尔都语平行数据集

    ERUPD -- English to Roman Urdu Parallel Dataset

    [https://arxiv.org/abs/2412.17562](https://arxiv.org/abs/2412.17562)

    本研究构建了首个包含75,146个句子对的英语-罗马乌尔都语平行数据集，通过融合合成数据、字幕翻译与真实对话数据并经人工评估精炼，填补了罗马乌尔都语自然语言处理资源的空白。

    

    弥合语言隔阂能够促进全球发展与文化交流。本研究针对罗马乌尔都语——一种在数字通信中广泛使用的拉丁字母书写的乌尔都语变体——所面临的挑战，构建了一个包含75,146个句子对的新型平行数据集。罗马乌尔都语缺乏标准化、语音多变以及与英语混合使用的语码转换现象，这些都使语言处理变得复杂。为解决这些问题，我们采用了一种混合方法，结合了通过先进提示工程生成的合成数据、Multi30k数据集中英语字幕的罗马乌尔都语翻译，以及来自个人聊天群组的真实对话数据。我们进一步通过人工评估阶段对数据集进行了精炼，解决了语言学上的不一致性问题，并确保了语码转换、语音表示和同义词变体的准确性。最终得到的数据集涵盖了罗马乌尔都语多样的语言特征，成为一项关键的资源。

    arXiv:2412.17562v2 Announce Type: replace  Abstract: Bridging linguistic gaps fosters global growth and cultural exchange. This study addresses the challenges of Roman Urdu -- a Latin-script adaptation of Urdu widely used in digital communication -- by creating a novel parallel dataset comprising 75,146 sentence pairs. Roman Urdu's lack of standardization, phonetic variability, and code-switching with English complicates language processing. We tackled this by employing a hybrid approach that combines synthetic data generated via advanced prompt engineering and Roman Urdu translations of English captions from the Multi30k dataset with real-world conversational data from personal messaging groups. We further refined the dataset through a human evaluation phase, addressing linguistic inconsistencies and ensuring accuracy in code-switching, phonetic representations, and synonym variability. The resulting dataset captures Roman Urdu's diverse linguistic features and serves as a critical re
    
[^217]: 金试金石（Golden Touchstone）：用于评估金融大语言模型的综合性双语基准测试

    Golden Touchstone: A Comprehensive Bilingual Benchmark for Evaluating Financial Large Language Models

    [https://arxiv.org/abs/2411.06272](https://arxiv.org/abs/2411.06272)

    本文提出了Golden Touchstone，一个覆盖中英双语、包含八项核心金融NLP任务的综合性金融大语言模型评测基准，并通过对比主流模型揭示其优劣，同时开源了金融大模型Touchstone-GPT。

    

    随着大语言模型（LLM）日益渗透到金融领域，迫切需要一种标准化的方法来全面评估其性能。现有的金融基准测试往往存在语言和任务覆盖范围有限、数据集质量低下、以及对大语言模型评估适应性不足等问题。为解决这些局限性，我们提出了Golden Touchstone，这是一个面向金融大语言模型的综合性双语基准测试，涵盖中英文两种语言的八项核心金融NLP任务。该基准基于广泛的开源数据收集和行业特定需求构建，能够全面评估模型的语言理解与生成能力。通过对GPT-4o、Llama3、FinGPT和FinMA等主要模型的对比分析，我们揭示了它们在处理复杂金融信息方面的优势与局限。此外，我们还开源了Touchstone-GPT，这是一个通过……（摘要截断）训练得到的金融大语言模型。

    arXiv:2411.06272v3 Announce Type: replace  Abstract: As large language models (LLMs) increasingly permeate the financial sector, there is a pressing need for a standardized method to comprehensively assess their performance. Existing financial benchmarks often suffer from limited language and task coverage, low-quality datasets, and inadequate adaptability for LLM evaluation. To address these limitations, we introduce Golden Touchstone, a comprehensive bilingual benchmark for financial LLMs, encompassing eight core financial NLP tasks in both Chinese and English. Developed from extensive open-source data collection and industry-specific demands, this benchmark thoroughly assesses models' language understanding and generation capabilities. Through comparative analysis of major models such as GPT-4o, Llama3, FinGPT, and FinMA, we reveal their strengths and limitations in processing complex financial information. Additionally, we open-source Touchstone-GPT, a financial LLM trained through
    
[^218]: CARROT：面向RAG的学习型成本约束检索优化系统

    CARROT: A Learned Cost-Constrained Retrieval Optimization System for RAG

    [https://arxiv.org/abs/2411.00744](https://arxiv.org/abs/2411.00744)

    该论文提出CARROT系统，将检索优化建模为成本约束问题并采用蒙特卡洛树搜索方法，解决了现有RAG系统中块独立检索、效用非单调以及检索策略无法适应查询特点的三大挑战。

    

    大语言模型（LLM）在生成和推理任务中展现出令人印象深刻的能力，但在处理最新知识方面存在困难，导致不准确或幻觉。检索增强生成（RAG）通过检索外部知识并将其融入输入提示中缓解了这一问题。特别是，由于LLM的上下文窗口限制和长上下文幻觉，通常只检索最相关的“块”。然而，当前的RAG系统面临三个关键挑战：（1）块通常是独立检索的，没有考虑它们之间的关系，例如冗余和排序；（2）块的效用是非单调的，因为添加更多块可能会降低质量；（3）检索策略无法适应不同查询的独特特征。为了克服这些挑战，我们设计了一个面向RAG的成本约束检索优化框架。我们采用蒙特卡洛树搜索……

    arXiv:2411.00744v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated impressive ability in generation and reasoning tasks but struggle with handling up-to-date knowledge, leading to inaccuracies or hallucinations. Retrieval-Augmented Generation (RAG) mitigates this by retrieving and incorporating external knowledge into input prompts. In particular, due to LLMs' context window limitations and long-context hallucinations, only the most relevant "chunks" are retrieved. However, current RAG systems face three key challenges: (1) chunks are often retrieved independently without considering their relationships, such as redundancy and ordering; (2) the utility of chunks is non-monotonic, as adding more chunks can degrade quality; and (3) retrieval strategies fail to adapt to the unique characteristics of different queries. To overcome these challenges, we design a cost-constrained retrieval optimization framework for RAG. We adopt a Monte Carlo Tree Searc
    
[^219]: 面向大语言模型的神经元级序列化编辑

    Neuron-Level Sequential Editing for Large Language Models

    [https://arxiv.org/abs/2410.04045](https://arxiv.org/abs/2410.04045)

    提出神经元级序列化编辑（NSE）方法，通过利用模型原始权重优化目标层隐藏状态以防止模型失效，并基于激活值迭代选择多层神经元进行编辑以缓解模型遗忘，从而有效支持大语言模型的序列化知识编辑。

    

    本文研究大语言模型（LLM）中的序列化模型编辑，这是一项关键任务，涉及通过多轮编辑持续修改LLM内部的知识，每轮编辑都包含更新或修正以调整模型的输出，而无需代价高昂的重新训练。现有的模型编辑方法，尤其是那些改变模型参数的方法，通常只关注单轮编辑，在序列化模型编辑中往往面临重大挑战——最显著的是模型遗忘和模型失效的问题。为了应对这些挑战，我们提出了一种新的模型编辑方法，即神经元级序列化编辑（NSE），专为支持序列化模型编辑而设计。具体而言，我们利用模型的原始权重来优化目标层的隐藏状态，以防止模型失效。此外，我们基于激活值迭代地选择多层中的神经元进行编辑，以缓解模型遗忘（原文摘要在此处截断）。

    arXiv:2410.04045v2 Announce Type: replace  Abstract: This work explores sequential model editing in large language models (LLMs), a critical task that involves modifying internal knowledge within LLMs continuously through multi-round editing, each incorporating updates or corrections to adjust the model's outputs without the need for costly retraining. Existing model editing methods, especially those that alter model parameters, typically focus on single-round editing and often face significant challenges in sequential model editing-most notably issues of model forgetting and failure. To address these challenges, we introduce a new model editing method, namely Neuron-level Sequential Editing (NSE), tailored for supporting sequential model editing. Specifically, we optimize the target layer's hidden states using the model's original weights to prevent model failure. Furthermore, we iteratively select neurons in multiple layers for editing based on their activation values to mitigate mod
    
[^220]: TIGeR：基于大型多模态模型统一文本到图像的生成与检索

    TIGeR: Unifying Text-to-Image Generation and Retrieval with Large Multimodal Models

    [https://arxiv.org/abs/2406.05814](https://arxiv.org/abs/2406.05814)

    该论文提出TIGeR框架，首次利用单个大型多模态模型统一文本到图像的生成与检索任务，通过免训练的生成式检索方法和自主决策机制，自动为每个查询选择最优的图像获取方式。

    

    人类如何有效且高效地获取图像一直是一个长期存在的问题。一种经典的解决方案是从现有数据库中进行文本到图像检索；然而，有限的数据库通常缺乏创造力。相比之下，近年来文本到图像生成的突破使得生成有吸引力且反事实的视觉内容成为可能，但在合成知识密集型图像方面仍面临挑战。在这项工作中，我们重新思考了文本到图像生成与检索之间的关系，提出了一个使用单个大型多模态模型（LMM）统一处理这两项任务的框架。具体而言，我们首先探索了LMM的内在判别能力，并以免训练的方式引入了一种高效的生成式检索方法用于文本到图像检索。随后，我们以自回归的方式统一了生成与检索，并提出了一种自主决策机制来选择最匹配的（图像获取方式）。

    arXiv:2406.05814v3 Announce Type: replace-cross  Abstract: How humans can effectively and efficiently acquire images has always been a perennial question. A classic solution is text-to-image retrieval from an existing database; however, the limited database typically lacks creativity. By contrast, recent breakthroughs in text-to-image generation have made it possible to produce attractive and counterfactual visual content, but it faces challenges in synthesizing knowledge-intensive images. In this work, we rethink the relationship between text-to-image generation and retrieval, proposing a unified framework for both tasks with one single Large Multimodal Model (LMM). Specifically, we first explore the intrinsic discriminative abilities of LMMs and introduce an efficient generative retrieval method for text-to-image retrieval in a training-free manner. Subsequently, we unify generation and retrieval autoregressively and propose an autonomous decision mechanism to choose the best-matched
    

