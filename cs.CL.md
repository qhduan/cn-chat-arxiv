# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task Delegation under Harnesses](https://arxiv.org/abs/2611.37957) | MultiVerse是一个可信的跨服务任务委托工具使用基准测试，在自包含沙盒中模拟35个真实世界服务和809个工具，支持多轮用户交互、指令引导评估和跨框架模型比较，并能将智能体失败与基础设施引入的错误可靠区分开来。 |
| [^2] | [Native Position Reindexing for Sparse Attention](https://arxiv.org/abs/2611.37952) | 该论文提出将位置重索引原生地融入稀疏注意力训练：在训练和推理时为每个查询选中的词元按原始顺序赋予连续位置，使位置编码与稀疏注意力协同设计，让相对距离受限于注意力预算，并使模型主动适应而非仅仅容忍这种查询相关的位置。 |
| [^3] | [PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090](https://arxiv.org/abs/2611.37942) | PocketRL 通过基于激活拟合基的梯度投影方法 ActGRA 和携带舍入误差的 16 位权重训练，实现了无需 CPU 卸载、在单张 RTX 5090 上就能训练 7B 模型的低成本内存高效 RLVR。 |
| [^4] | [Bench the Weights: Can AI Agents Debug Neural Networks?](https://arxiv.org/abs/2611.37936) | 该论文提出了Bench the Weights基准，用于评估AI智能体在无梯度条件下直接读取和编辑权重来调试神经网络的能力，发现表现最好的模型平均能恢复80%的损失性能。 |
| [^5] | [Training with Honeypots: Reshaping How LLMs Fail Under Adversarial Attacks](https://arxiv.org/abs/2611.37917) | 该论文受计算机安全中蜜罐技术启发，将“被裁判判定有害但实际缺乏现实操作价值”的响应作为安全训练中的困难负样本，从而重塑大语言模型在对抗攻击下的失败方式，使其在防御失效时优先产生低可操作性输出而非真正有害内容，进而降低现实危害。 |
| [^6] | [Puns Lost in Translation: A Location-Based Measure and Benchmark for English-French Pun Translation](https://arxiv.org/abs/2611.37881) | 提出一种基于位置的度量方法与英法双关语标注测试集，能够与人类判断高度一致地评估机器翻译是否保留双关语，并有效区分直译与成功的翻译，克服了传统指标和大语言模型评判的局限。 |
| [^7] | [A Single Pass Captures the Gain of Document Assessment in Retrieval-Augmented Generation](https://arxiv.org/abs/2611.37839) | 研究发现，在检索增强生成中，仅需单次文档评估即可获得评估带来的全部收益，而重复判断、额外角色和答案投票只会增加LLM调用成本，无法带来可靠的进一步提升。 |
| [^8] | [GeoGroup: Scalable Geometry-Preserving Dictionary Sharing for LLM Compression](https://arxiv.org/abs/2611.37838) | GeoGroup是一种无需训练的LLM压缩框架，通过在任意大小的投影组间共享稀疏字典，并利用无矩阵预条件共轭梯度求解器保持各投影的激活几何结构，实现了可扩展的跨层字典共享，同时避免池化统计掩盖输入差异。 |
| [^9] | [Explanation-Guided Distillation for Human-Aligned LLM-Judges](https://arxiv.org/abs/2611.37828) | 提出Exp-Eval框架，通过将强大LLM评判者的结构化解释蒸馏到轻量级模型中，结合评分模块与基于RLHF训练的解释模块，实现更可靠的人类对齐自动评估。 |
| [^10] | [Rectifying Latent Dynamics inside Looped Transformers](https://arxiv.org/abs/2611.37814) | 本文提出了一种显式调节潜在动力学的方法RLD，通过递归深度调制器和潜在残差校正器等组件，解决循环Transformer因“过度思考”导致性能随迭代次数先升后降的问题。 |
| [^11] | [Labels, Sources and Routes: Presentation Sensitivity and Advice Following in Language Models](https://arxiv.org/abs/2611.37772) | 本研究通过在59个模型版本上大规模收集38万余条响应，系统识别并量化了语言模型决策中的十类呈现敏感性偏差，揭示模型的选择深受标签、顺序、来源等呈现方式的影响，而非仅仅取决于内容本身。 |
| [^12] | [Testing stemmata against the evidence: Exact optimisation, evidence maps and B\'edier's question](https://arxiv.org/abs/2611.37754) | 该研究将抄本谱系图重建形式化为最大权独立集问题，通过精确优化生成谱系树并附带证据图谱，直观展示每个分支被读法支持或质疑的程度，从而回应了贝迪尔关于谱系图可靠性的百年之问。 |
| [^13] | [HistXLS: Cross-Lingual Text Summarization of Historical Documents](https://arxiv.org/abs/2611.37746) | 该研究探索利用大型语言模型（通过少样本提示、模块化流水线和参数高效微调）为中世纪拉丁宪章自动生成符合古文书学规则的标准化德语单句摘要，并提出了融合14项指标与LLM裁判的综合评估框架。 |
| [^14] | [SeenRef: How Reference Choice Distorts Few-Shot Style-Adaptation Scores](https://arxiv.org/abs/2611.37741) | 本文揭示少样本风格适配的评估分数会因参考文本的选择而失真——用适配器训练时见过的文本作为参考会虚增其输出与目标作者的接近度，且这种膨胀无法仅用记忆效应解释，早停等简单补救措施也难以消除。 |
| [^15] | [Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites](https://arxiv.org/abs/2611.37726) | 该论文提出Semantic Audit配对审计方法，发现LLM对文本的改写会使评判模型对同一处语义修改给出不同判定（错误批准率上升23.3–60.0个百分点），而附加简短的承诺清单可将该差距降低24.0–76.0个百分点。 |
| [^16] | [Can an LLM Reason Like a Lawyer? Benchmarking the ability of LLMs to map the facts of a case to the elements of the applicable legal rule](https://arxiv.org/abs/2611.37706) | 该论文提出了首个法律推理基准LegalReasoningBench，基于375份欧洲人权法院判决，测试大语言模型将案件事实映射到法条构成要件的法律三段论推理能力，从评估结论正确与否转向评估推理过程是否正确。 |
| [^17] | [REE-BoN: Efficient Best-of-N Scoring via Depth-wise Retrieve-Rerank](https://arxiv.org/abs/2611.37705) | 该论文提出REE-BoN，一种沿奖励模型深度方向的“检索-重排”流水线，让浅层低成本过滤候选、深层精细重排短名单，从而在保持选择质量的同时大幅降低Best-of-N评分的计算成本。 |
| [^18] | [Investigating the effect of spontaneous speech features on by-speaker automatic speech recognition performance](https://arxiv.org/abs/2611.37690) | 该研究通过分析十三名非标准英式英语说话人自发话语中的不流畅和发音不精确特征，揭示了语音特征之间的复杂交互作用对按说话人ASR性能差异的影响，表明结合语音和说话人相关因素能够更好地理解ASR转录错误。 |
| [^19] | [SkillACE: Fine-Grained Agent Skill Evolution via an Adaptive Error Taxonomy](https://arxiv.org/abs/2611.37670) | 该论文提出SkillACE，通过从执行失败中归纳自适应错误分类法，并将每个错误类别与仅用该类失败进行修订的细粒度技能配对，解决了共享技能修订中不相关错误混杂与相互干扰的问题。 |
| [^20] | [A Comparative Reproducibility Study of Jev and Leading Reranking Models](https://arxiv.org/abs/2611.37664) | 这项大规模可复现性研究表明，新型非生成式决策模型Jev的逐点分级模式在14个多样化数据集上以高达28倍的速度优势实现了与GPT-4o-mini相当的重排序效果。 |
| [^21] | [Spontaneous reasoning reorders language models' gains from chain-of-thought](https://arxiv.org/abs/2611.37660) | 该论文发现许多模型即使被要求只给答案也会自发写出推理过程，改用强制截断的“被迫回答”作为基线后，思维链收益被大幅重估（最强模型从2.7分升至16.0分），并使约五分之一模型对的收益排序发生反转。 |
| [^22] | [Know Your Role, Take Your Turn: Socially Grounded Multi-Party Dialogue Agents](https://arxiv.org/abs/2611.37659) | 该研究通过受话人识别、发言时机判断和回应生成的三阶段诊断框架发现，在提示中加入社会关系信息能持续提升大语言模型在多方对话中的受话人识别能力，对涉及角色身份的情形益处尤为显著。 |
| [^23] | [ProCAP: Decomposing Credit Assignment for Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2611.37624) | ProCAP提出了一种过程奖励框架，将长程智能体强化学习中的轮次级信用分配分解为基于人类绩效多维模型的行为评估（合规性、适应性、进展性）与基于规则的原则性归因，克服了GRPO回合级优势信号粗粒度传播以及单一轮次评分无法区分“推进子目标”与“违反任务约束”的问题。 |
| [^24] | [Critical Model Lifecycle Dependency for Scientific Progress](https://arxiv.org/abs/2611.37612) | 该研究对74,029篇ACL Anthology论文进行了大规模审计，揭示NLP研究严重依赖少数公司的闭源大模型——自ChatGPT发布以来近半数论文使用闭源模型，其中71.6%引用的模型版本已被弃用、三分之一已停止服务，导致大量实验无法复现，科学记录面临系统性风险。 |
| [^25] | [Patient-Specific Residual-Error Modeling in Personalized Mandarin Dysarthric ASR: Distributional Fidelity and Correction Diagnostics](https://arxiv.org/abs/2611.37554) | 该论文提出从参考-假设对齐中估计患者特异性的残差错误分布并据此生成合成受损文本，实验表明在八名患者中的七名上，患者特异性建模比排除目标患者的人群模型更能忠实再现适应后的错误分布，证明构音障碍ASR适应后的残余错误保留了可用于合成数据生成的患者特异性结构。 |
| [^26] | [SnowballCost: A Systematic Measurement of the Impact of Ultra-Long Responses on Large Language Model Inference Services](https://arxiv.org/abs/2611.37527) | 本文提出SnowballCost框架，系统性地测量了超长响应在不同服务引擎、模型和GPU配置下对大语言模型推理服务的成本影响，建立了可迁移的推理成本模型并推导出两个关键阈值长度，发现即使vLLM等优化引擎在高达100万token的极端响应长度下推理时间仍呈超线性增长。 |
| [^27] | [Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment](https://arxiv.org/abs/2611.37526) | 该论文提出一种基于重复观测的测量模型，将观测到的线性CKA对齐度分解为场景条件均值表征间的真实对齐度（CKA*）与各模态可靠性因子的乘积，从而校正观测噪声对柏拉图表征假说检验造成的偏差。 |
| [^28] | [Multi-Scale Selective State-Space Memory for Temporal Knowledge Graph Extrapolation](https://arxiv.org/abs/2611.37486) | 该论文提出MS3M模型，通过无参数的多尺度粗化构建因果金字塔，并利用输入依赖的选择性状态空间循环机制在不同时间分辨率上进行选择性记忆整合，从而有效捕捉近期触发、长程规律和重复习惯等多尺度线索，提升时序知识图谱外推性能。 |
| [^29] | [Comparing Dialogue Management Strategies with a Modular Platform for Conversational Agent Voting Advice Applications](https://arxiv.org/abs/2611.37484) | 本文提出一个将基于LLM的对话智能体集成到投票建议应用中的模块化平台，通过75名参与者的用户研究比较了被动式助手与主动式访谈者两种对话管理策略，发现两种策略会引发不同的用户行为模式。 |
| [^30] | [JAMS: Optimizing Training-Free Decision Models with Judge-Gated Agentic Middleware Search](https://arxiv.org/abs/2611.37474) | 该论文提出 JAMS，将免训练决策模型中固定的决策流程本身作为优化对象，通过编码智能体迭代提出并改进候选流程、并由独立评审门控筛选，从而显著提升决策质量并控制成本。 |
| [^31] | [Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability](https://arxiv.org/abs/2611.37472) | 该论文将冻结的大语言模型视为从提示词嵌入到下一词元分布的光滑映射，通过回拉欧几里得度量、角度度量和Fisher信息度量构造出三种提示词间距离，从模型自身视角为提示词比较提供了几何化方法。 |
| [^32] | [Scaling Laws for LLM Memory Sparsity](https://arxiv.org/abs/2611.37471) | 本文提出了乘积键记忆（PKM）稀疏记忆架构的缩放定律，通过44种配置、421个训练终点的实验，揭示了在不同参数与训练计算预算下PKM相对密集Transformer、STEM和MoE的架构优势区域。 |
| [^33] | [Generic, Not Wrong: Behavioural Drift under Visual KV-Cache Pruning](https://arxiv.org/abs/2611.37419) | 视觉KV缓存剪枝虽然表面上保持了任务准确率，但会导致模型行为发生显著漂移——高达27%的预测改变、视频描述辨识能力大幅下降且用词更趋泛化——因此仅凭准确率和参考文本指标评估剪枝有效性是不充分的。 |
| [^34] | [A linguistic evaluation of transcription errors produced by an automatic speech recognition system](https://arxiv.org/abs/2611.37415) | 本研究通过对开源语音识别系统转录错误的语言学和语音学分析，揭示了其错误特征——错误约占转录文本的10%，以语音相似的实词替换为主，且大多数替换会扭曲或丢失原意。 |
| [^35] | [AutoSpec: Towards Verifiable Software Development via Automated Theorem Proving](https://arxiv.org/abs/2611.37395) | AutoSpec是一个Rust到Lean的工具链和基准测试，使编程智能体能够通过自动定理证明来验证程序实现的数学规范，并首次系统分析了证明结构与智能体行为中的关键挑战。 |
| [^36] | [Reconciling Conflicting Signals in LLM Post-Training](https://arxiv.org/abs/2611.37385) | 提出了首个三信号融合框架MOPA，将响应级验证结果、token级师生差异和教师适应信号统一映射为可比较的概率，并通过联合贝叶斯推断解决后训练中信号尺度不一致与更新方向冲突的问题。 |
| [^37] | [SILICA: Certified Counterfactual Evaluation of Identifiability in Unseen-Language Induction](https://arxiv.org/abs/2611.37377) | SILICA基准通过可执行布尔程序与穷举过滤，对未见语言归纳中的可辨识性进行认证式反事实评估，发现现有大语言模型的回答几乎不依赖于证据是否真正决定了答案。 |
| [^38] | [LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model](https://arxiv.org/abs/2611.37375) | 提出了 LightDecision-1 开放词汇多模态 System-1 决策模型家族（4B 和 27B），可在单次前向传播中对可变的自然语言选项集生成概率分布，并通过置换等变注意力保证选项顺序不变性，解决了现有模型破坏视觉-语义表示、难以建模选项交互及扩展性差的问题。 |
| [^39] | [To Optimize or Not to Optimize: When Input Optimization Helps and Hurts LLM Agents](https://arxiv.org/abs/2611.37373) | 该论文提出开放可扩展工具包 AgentInputLab，将 LLM 智能体的输入优化从孤立技术集合统一为受控决策问题，对 23 种代表性算法建立五大类分类体系，并在多个骨干模型与交互场景中系统评估输入优化何时有益、何时有害。 |
| [^40] | [Value-grounded schema-graph reasoning for auditable Text-to-SQL in electronic medical records](https://arxiv.org/abs/2611.37363) | 提出了VGSG-CoT框架，通过显式的值接地模式图思维链将Text-to-SQL生成中的表、列、值、连接和聚合决策变为可审计步骤，使无SQL背景的临床医生能够审查电子病历查询的生成依据，并结合接地证据模块和思维链蒸馏保证1.5B和7B小模型的准确性。 |
| [^41] | [BhashaGuard: Robust Transformer Models for Hindi Language under Stealthy Poisoning Attacks](https://arxiv.org/abs/2611.37357) | 本文提出两种针对印地语Transformer文本分类模型的隐蔽触发式投毒攻击方法HinToken和HinSent，攻击成功率分别高达68.40%和98.94%，且不影响模型在干净数据上的表现，揭示了印地语NLP模型在安全层面的脆弱性。 |
| [^42] | [Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information](https://arxiv.org/abs/2611.37351) | 本文比较了OCR方法、文档导向视觉模型与参数高效适配的多模态大语言模型三种范式用于截图关键信息提取，发现经LoRA适配的MLLM表现最佳，全槽位召回率达88.1%。 |
| [^43] | [How many prompts, models, and runs? A generalizability theory tutorial for large language model ratings of L2 pragmatic appropriateness](https://arxiv.org/abs/2611.37347) | 本文展示了如何运用概化理论来量化大语言模型评分中提示词、模型和运行次数等不同侧面所导致的方差，从而确定获得可靠评分所需的配置数量。 |
| [^44] | [Assessing Cross-lingual Knowledge Conductivity in LLMs](https://arxiv.org/abs/2611.37344) | 提出CLKTx基准，用于评估大语言模型的跨语言知识迁移能力，该基准涵盖英语到中文、日语等六个语言对，对模型挑战更大且能更准确地衡量知识迁移效果。 |
| [^45] | [Schema-Guided LLM Verification and Conflict Resolution between LLM-Based and Data-Driven Causal Discovery](https://arxiv.org/abs/2611.37328) | 该论文提出LLM-CR混合因果发现框架，通过结合LLM语义知识与数据驱动的统计证据，并利用融合统计拟合、非线性依赖和语义熵校准LLM先验的不确定性感知冲突解决分数，调和两种方法的分歧以实现更准确的因果结构学习。 |
| [^46] | [MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces](https://arxiv.org/abs/2611.37309) | 提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。 |
| [^47] | [When Multi-LLM Agreement Misses Shared Errors: Evidence from Debt Covenants in 10-K Filings](https://arxiv.org/abs/2611.37296) | 本文揭示了多LLM一致性并不等于准确性——共享的流水线规则可能在所有模型中引入相同的系统性错误，从而使模型间的高度一致反而掩盖了错误。 |
| [^48] | [From Prompt to Variable: How Acceptance, Section, and Label Rules Shape LLM-Extracted Financial Disclosures](https://arxiv.org/abs/2611.37293) | 本文通过对15,600份SEC 10-K文件的实验发现，LLM提取财务变量时的后处理规则选择（接受规则、章节范围与标签定义）会显著改变实证结论，其中分离式接受规则可将共同样本覆盖率从77.6%提升至98.6%，并将Manski界限宽度从25.0缩小至1.6个百分点。 |
| [^49] | [Disentangling and Mitigating Biases in LLM-as-a-Judge Evaluation of Summaries](https://arxiv.org/abs/2611.37292) | 该研究系统解耦并量化了大语言模型评审摘要时的长度与位置偏见，发现长度偏见在固定长度预算下大幅减弱、位置偏见在质量差异难以区分时充当兜底，并提出通过固定长度预算与结合平局选项和反思机制来缓解这些偏见。 |
| [^50] | [Evaluating Retrieval-Augmented Large Language Models for Causal Discovery in Cerebral Palsy](https://arxiv.org/abs/2611.37284) | 该研究对比了免检索大语言模型、文本检索与图检索三种方法在脑瘫因果发现中的表现，发现文献检索能提升代谢功率任务的效果，但在步态运动学任务上并未超越免检索的模型。 |
| [^51] | [Internal, Verbalised, and Perceived Confidence in Multilingual LLMs](https://arxiv.org/abs/2611.37283) | 该研究构建了首个涵盖七种语言的多语言分布化LLM置信度表达数据集，将置信度的内部信号、言语化表达与人类感知联系起来，并指出由于跨语言理解的模糊性，用概率分布而非点估计来刻画置信度更为合理。 |
| [^52] | [Intern-Med: Step-Level Credit Assignment for Medical Reasoning](https://arxiv.org/abs/2611.37274) | Intern-Med 是一个医学专用语言模型，通过大规模构建按步骤划分的训练数据，并采用 MedState-GPO 强化学习算法根据每个推理步骤的贡献进行步骤级信用分配，从而结构化地优化临床推理能力。 |
| [^53] | [Shared KV Heads, Sliding Windows, and Vocabulary Size: Measured Memory and Retrieval Trade-offs in LLaMA 7B, Mistral 7B, and Qwen2.5-7B](https://arxiv.org/abs/2611.37273) | 该研究在16 GB T4 GPU上实测了LLaMA 7B、Mistral 7B与Qwen2.5-7B在KV头数量、滑动窗口和词表规模三项设计选择上的显存与检索权衡，并证明Mistral的4,096 token滑动窗口正是其长距离检索失败的直接原因。 |
| [^54] | [RoDeL: Role-Decoupled Learning for Context Distillation](https://arxiv.org/abs/2611.37263) | RoDeL提出将上下文蒸馏中相互依赖的教师和学生两个角色解耦为冻结基础模型上的两个独立适配器（可顺序或同时更新）并引入SR-GRPO训练教师，实现了两个角色的协同演进。 |
| [^55] | [Linguistic Features of Local Geometry in Language Models](https://arxiv.org/abs/2611.37257) | 该论文提出相对于固定参考集估计逐点内在维度的方法，揭示了语言模型各层局部几何与语言特征的关系：早期层几何与表层属性关联最强，而名词组合、代词、主语依存和动词结构等句法特征在中间层最为突出。 |
| [^56] | [Measuring Word-Order Flexibility Without Syntactic Annotations](https://arxiv.org/abs/2611.37256) | 本文提出了一种无需句法标注的语料库驱动指标“词对不对称性”来测量语言的语序灵活性，该指标与现有基于标注和类型学的指标显著相关，且仅需约一千个句子即可获得可靠估计。 |
| [^57] | [Self-Train, Then Buy: Budgeted Adaptation of Hate-Speech Classifiers under Cross-Dataset Shift](https://arxiv.org/abs/2611.37244) | 该论文提出“先自训练、后购买”的预算约束适配策略，证明在 LLaMA-3 高置信度伪标签上微调可将跨数据集仇恨言论分类的平均 ROC AUC 从 0.672 提升至 0.861，并系统回答了何时以及如何将昂贵的人工标注与 LLM 监督相结合以获得最优性价比。 |
| [^58] | [VESTIGE: What De-identification Leaves Behind in Multilingual Healthcare Communication](https://arxiv.org/abs/2611.37235) | VESTIGE是一个包含508份德、法、英三语合成医疗文档的多语言基准数据集，通过基于GDPR和HIPAA的多维风险档案来评估医疗文本自动去标识化效果并审计重识别风险。 |
| [^59] | [Quantifying and Bridging the Spoken--Written Vocabulary Gap in Japanese TTS with Large-Scale Ruby-Guided Speech Synthesis](https://arxiv.org/abs/2611.37197) | 该研究首次量化了日语中书面语与口语词汇的显著差距，并构建了由注音（振假名）引导的教师模型合成的13.9万小时HardToRead（HTR）大规模数据集，专门用于教会TTS模型正确朗读口语中罕见、难以推断读音的汉字词。 |
| [^60] | [Lost in Translation, Found in Other Benchmarks: Cross-Task Transfer for Natural Language Inference](https://arxiv.org/abs/2611.37176) | 该论文提出通过重新利用目标语言已有的标注任务来构建本土NLI基准，而非翻译英语数据，并据此创建了包含161K训练对和12.6K测试对的希伯来语本土NLI基准HENTAILMENT，用于研究本土与翻译NLI数据间的跨任务迁移。 |
| [^61] | [The Resolution Blind Spot: How Proxy Metrics and LLM-as-a-Judge Mask Forgetting and Reject Pareto-Superior Models in Low-Resource 7B Fine-Tuning](https://arxiv.org/abs/2611.37140) | 论文通过审计发现开放式代理指标和LLM评审会掩盖低资源7B微调中统计显著的灾难性遗忘（在C-Eval/CMMLU客观题上损失2.43-3.75个百分点），并提出应从基线重新训练并配合基于事实验证的LLM门控来获得帕累托更优的模型。 |
| [^62] | [RumorGuard: An Invariant Rationale Guided Graph Contrastive Learning Approach for Robust Rumor Detection](https://arxiv.org/abs/2611.37126) | RumorGuard通过理据不变性生成器识别谣言传播图中的关键节点并构建理据感知的增强视图，生成高质量对比学习样本，从而提升谣言检测的鲁棒性。 |
| [^63] | [EvidenceAgentBench: rubric-scored evaluation of LLM agents on clinical evidence synthesis](https://arxiv.org/abs/2611.37125) | 该论文提出了 EvidenceAgentBench，一个基于逐项量规评分的基准，利用训练截止日期之后发表的最新 Cochrane 系统综述，评估大语言模型检索智能体在临床证据综合中的准确性与证据确定性表述能力，并发现不同智能体之间存在显著差异。 |
| [^64] | [KwaiSQL: Preference-Optimized Selection for Enhanced Text-to-SQL Generation](https://arxiv.org/abs/2611.37106) | 该研究发现在生成与选择共享同一模型时，对候选查询选择进行偏好学习可以通过共享参数反哺生成能力，在BIRD Dev上将生成任务的pass@16从81.79%提升至82.83%。 |
| [^65] | [Babelfish: Balancing Quality and Latency in SimulST](https://arxiv.org/abs/2611.37088) | Babelfish 是一个基于 Qwen3-Omni 微调的开源端到端同步语音翻译模型，其创新在于通过离线模型对逐段变长音频前缀的评分变化自动推导流式监督信号，无需外部对齐工具即可同时生成译文和发射时机的伪标签训练数据，从而在不牺牲质量的前提下实现低延迟的英中双向同声传译。 |
| [^66] | [Mining Natural Language Internet Data for Causality](https://arxiv.org/abs/2611.37077) | 本文提出一个模块化流水线，从Reddit r/science社区的80余万条帖子标题中提取因果论断与反驳论断，并构建大规模层次化因果论断图，从而以自然语言背景知识辅助约束因果发现。 |
| [^67] | [Pub2FedIE: Public biomedical adapter preparation for efficient federated clinical information extraction with large language models](https://arxiv.org/abs/2611.37057) | 提出Pub2FedIE方法，先在公共生物医学NER/RE数据集上通过SFT或聚合感知元学习预训练可复用的LoRA适配器，再进行联邦适配，从而在无需共享原始临床记录的情况下，高效提升大语言模型在私有临床数据上的信息抽取性能。 |
| [^68] | [Self-Supervised On-Policy Distillation for Omni-Modal Video Captioning](https://arxiv.org/abs/2611.36990) | 提出SODA框架，利用任务不对称性和信息不对称性，通过自监督同策略蒸馏与双流审计机制，使视频大语言模型无需昂贵标注或外部教师即可自我批判并提升视频描述质量。 |
| [^69] | [Par for the Proof: Agentic Compression of Lean 4 Proofs under Exact Compiler Feedback](https://arxiv.org/abs/2611.36985) | 该论文提出一种由前沿模型生成候选证明、嵌入文件的 Lean 元程序按比赛标准精确测量成本、并以确定性优化器打磨胜出证明的智能体搜索框架，在 60 个问题的基准上实现证明长度减少 80.2%、心跳数减少 83.4%、全部 67 项跨工具链检查通过，且平均每个问题仅花费 2.83 美元。 |
| [^70] | [From Task Supervision to Natural-Language Rules through Global Explanation Spaces](https://arxiv.org/abs/2611.36973) | 该论文通过学习全局解释空间将任务监督信号转化为可解释的条件规则，在ABCD客服意图分类上宏F1达到0.8615（优于TF-IDF的0.6593），并将回归树近似的七条规则用于规则引导的生成，在30个对话中成功29个。 |
| [^71] | [Examining Multilingual Emotion Network Topology and Probing Its Underlying Valence-Arousal Structure](https://arxiv.org/abs/2611.36951) | 本研究通过分析三个大语言模型中情感词汇表示所构成的网络拓扑，发现模型编码的情感概念语义关系与人类概念相似性高度一致，跨语言情感网络形成内聚的多语言社区，且其底层结构可由效价-唤醒度维度解释。 |
| [^72] | [Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces](https://arxiv.org/abs/2611.36942) | 该研究发现冻结的独立训练模型之间可以通过线性桥接（如闭式最小二乘或单个归一化线性层）实现跨模态、跨模型家族的直接连接，但这种线性关系仅在模型各自的训练子空间内部成立。 |
| [^73] | [Analyzing Large Language Models on Japanese Focus Particle Inference](https://arxiv.org/abs/2611.36939) | 本文提出了专门针对日语焦点助词（如"mo"和"shika"）构建的自然语言推理数据集 FoNLI，用以评估大语言模型对焦点助词引起的细微语义差异的理解能力。 |
| [^74] | [G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning](https://arxiv.org/abs/2611.36935) | 提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。 |
| [^75] | [Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation](https://arxiv.org/abs/2611.36917) | 该论文通过将 Transformer 隐藏状态的“存储上下文”与“预测下一词”两项职能分离到独立权重的塔中进行机制分析，揭示了状态头负责记录前一 token、预测头据此匹配检索的分工模式，并据此提出每个预测层都读取最终状态的 Sequential 架构。 |
| [^76] | [Implicit Relation Linking for Question Answering over Knowledge Graph](https://arxiv.org/abs/2611.36897) | 本文提出ImRL隐式关系链接方法，通过同时在词嵌入空间对齐文本信息和在知识图谱嵌入空间对齐结构信息的新型路径排序模型，将自然语言中的隐式关系短语链接到知识图谱中的关系路径，克服了自然语言歧义性和知识图谱不完整性带来的挑战。 |
| [^77] | [Believing Is Seeing: How Vision-Language Models Decide to Believe an Image](https://arxiv.org/abs/2611.36891) | 本研究通过对八个架构的十一个开源视觉语言模型从输入像素到输出进行多阶段干预，揭示了模型在图像与先验冲突时的决策机制——决策权衡了图像清晰度与先验强度两个独立线索，其中与先验相矛盾物体的清晰度是决定模型是否相信图像的最关键因素。 |
| [^78] | [DSArena: Evaluating LLMs as Data Science Agents through Human Preferences](https://arxiv.org/abs/2611.36888) | 该论文提出了DSArena在线平台，首次通过用户提交真实任务、隐藏模型身份的盲评A/B投票及Bradley-Terry统计建模，以人类偏好为核心评估LLM数据科学智能体的表现，并发现用户最看重分析的完整性。 |
| [^79] | [OpenTableRAG: Open-Domain Table Question Answering over Enterprise-Scale Database through Interactive Reasoning](https://arxiv.org/abs/2611.36856) | OpenTableRAG将表格问答方法从封闭域扩展到开放域，在企业平台约束（禁止全表导出、SQL资源受限）下对生产数据库的真实用户查询实现高效问答，测试集准确率相比Top-1设置提升超过40个百分点。 |
| [^80] | [HandContextLLM: Task-Aware Evidence Selection for Continuous Hand-Task Understanding and Forecasting](https://arxiv.org/abs/2611.36854) | 提出了HandContextLLM传感器-语言模型，通过任务感知的上下文选择策略、IMU/sEMG传感器编码和预测式滚动记忆，实现对连续手部任务的当前动作理解、任务阶段定位和条件性下一动作预测。 |
| [^81] | [SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence](https://arxiv.org/abs/2611.36849) | 该论文提出了基于VirtualHome构建的具身空间心智理论基准SpatialToM，通过感知、认知、行动三个层级的14种任务类型和1,172个问题，评估视觉语言模型从他人视角、观察历史和行动中重构心理状态并实现多智能体协调的能力。 |
| [^82] | [Token Tells: Prompt Tokens That Copy a Steering Vector Need Its Direction](https://arxiv.org/abs/2611.36832) | 该论文提出 token 转向搜索与路径测试方法，证明能复制转向向量效果的提示词 token 强依赖其对应方向——移除该方向会使这些 token 失效，从而揭示了提示词与模型激活转向之间的机制性联系。 |
| [^83] | [Description-Guided Intermediate Representations: Synthesizing Schemas for Smart Home Automation](https://arxiv.org/abs/2611.36829) | 提出描述引导的中间表示方法，通过从请求和例程示例生成自然语言描述来引导模式自动设计，避免了平台复杂JSON结构给LLM带来的生成难题。 |
| [^84] | [More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation](https://arxiv.org/abs/2611.36826) | 本文揭示了特权在线策略蒸馏中的一个反直觉现象：向教师模型提供更多信息（如标准答案或证据）反而可能产生更差的监督效果，原因是更知情的教师虽然更常选择正确的回答，却可能对答案token分配不兼容的信用。 |
| [^85] | [CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework](https://arxiv.org/abs/2611.36774) | CLASH提出了一种两阶段大语言模型框架，通过上下文增强的检索与源文档内验证来高效检测多文档政策语料库中的规则矛盾，F1分数达0.840-0.921，远超传统NLI方法。 |
| [^86] | [Crossfeed: Self-Improving Unified Audio Models across Understanding, Judging, and Generation with Zero External Data](https://arxiv.org/abs/2611.36734) | 提出了Crossfeed后训练框架，使统一音频模型在零外部数据、无教师模型的情况下，利用自生成的音频与文本数据构建标注数据和偏好对进行自我训练，同时提升理解、评判和生成三种能力。 |
| [^87] | [Eight weeks of stealth AI persuasion has little effect on political views: A field experiment](https://arxiv.org/abs/2611.36730) | 本预注册实地实验发现，八周的隐蔽AI说服仅使政治态度改变0.034个标准差，远小于一次明显说服性对话的0.36个标准差，表明基于调查实验的研究可能夸大了AI对民主的说服威胁。 |
| [^88] | [Same-Expert Iteration Improves a Translation MoE Where Expert Communication Does Not](https://arxiv.org/abs/2611.36726) | 在翻译MoE模型中，专家间通信方法均无法带来性能提升，而将同一路由器选中的专家连续应用两次（专家深度）能在相同计算量下将验证困惑度降低7.4%。 |
| [^89] | [Remembering a Number Without Revealing It: Why Chat and Voice Assistants Cannot Host Bulls-and-Cows and a Commit-Score-Reveal Fix](https://arxiv.org/abs/2611.36717) | 聊天与语音助手之所以无法主持“猜数字”游戏，是因为其部署架构中不存在任何用户不可见的持久私有状态，导致“秘密数字”必然泄露，而“承诺—计分—揭示”协议可以作为结构性修复方案。 |
| [^90] | [MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution](https://arxiv.org/abs/2611.36706) | 本文提出MemRSI框架，其核心创新在于让记忆管理策略与训练框架进行递归式的共同演化——随着策略的改进，训练框架也随之更新以适应新的失败模式和学习需求，从而实现个性化记忆代理的持续自我改进。 |
| [^91] | [Diffusion Large Language Models as Judges: Accuracy, Latency and Biases](https://arxiv.org/abs/2611.36705) | 该研究首次系统评估了扩散大语言模型作为LLM评判者在九种评估偏见上的表现，提出了“范式偏见”这一新概念，并证明dLLM评判者在与人类判断一致性上与自回归评判者统计等价，且精确性和稳健性至少不逊于后者。 |
| [^92] | [Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure](https://arxiv.org/abs/2611.36697) | 本文提出了AI搜索可见度的测量模型，指出所有引用指标本质上都是“来源在给定场合和抽取中经由特定捕获路径被展示”这一概率的平均值，并阐明了两个引用数字何时可比，以及如何区分来源的偶然缺失与彻底退出引擎集合。 |
| [^93] | [Assessing LLM Program Reasoning through Equivalence Proofs](https://arxiv.org/abs/2611.36678) | 该论文提出一种基于关系霍尔逻辑的轻量级文本等价性证明格式来评估大语言模型证明代码重写正确性的能力，并通过验证器辅助的迭代改进流程将证明接受率从56.4%大幅提升至80%。 |
| [^94] | [How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models](https://arxiv.org/abs/2611.36676) | 提出OpenWSP基准，用152个任务评估LLM通过直接读写小型语言模型权重（权重空间编程）来实现期望行为的能力，并提供私密评估版本以防止刷榜。 |
| [^95] | [MMPact: Autonomous Multimodal Context Compaction for LLM Agents](https://arxiv.org/abs/2611.36644) | 本文提出MMPact多模态上下文压缩方法，让大语言模型智能体在给定token预算下自主决定保留哪些文本与图像信息及如何表示，并配套TraVQA基准系统评估压缩对当前与后续任务的信息保留效果。 |
| [^96] | [PromitoLipi: A versatile offline dataset of handwritten Bangla words and paragraphs](https://arxiv.org/abs/2611.36635) | 该论文发布了首个有意多样化纸张与墨水颜色的公开孟加拉语手写离线数据集 PromitoLipi，包含 80 个手写段落（7,231 个单词）和 9,830 张二值化字符图像（24,050 个标注边界框），全面支持孟加拉语 OCR 中的二值化、单词分割与字符识别研究。 |
| [^97] | [Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models](https://arxiv.org/abs/2611.36634) | 该论文提出时间专家缓存方法，利用扩散模型迭代去噪步骤间token隐藏状态几乎不变的特性，避免在内存受限GPU上每个去噪步骤都从主机内存重新加载MoE专家权重，从而显著加速扩散语言模型的推理。 |
| [^98] | [Anticipating Errors Before Generation: Probing Evidence of Misconception Representations in Frozen LLMs](https://arxiv.org/abs/2611.36632) | 本文通过对六个冻结大语言模型隐藏状态的线性探测发现，模型在尚未看到答案选项、仅阅读题干时就已线性编码了学生可能犯的数学错误概念信息，且该信息在网络层中比选项正确性更早出现，为LLM在生成之前即预判潜在错误提供了内部表征证据。 |
| [^99] | [LoRU: Uncertainty Is Relative in LLM Hallucination Detection](https://arxiv.org/abs/2611.36630) | 本文发现LLM幻觉检测中的不确定性具有相对性——会随上下文偏移且随距离衰减，据此提出无需训练的即插即用框架LoRU，通过局部不确定性比较和相对排名聚合证据，从而有效区分多步推理中正确与错误的最终答案。 |
| [^100] | [Iris Content Guard: Conversation Review at Scale](https://arxiv.org/abs/2611.36611) | Iris Content Guard（ICG）是一个通过剪枝混合专家大模型并用教师模型蒸馏的软目标微调而成的开放权重安全分类器，可在单次前向传播中对14个危害类别输出连续评分，且在ISE基准上的F1超过所有七个开源对比模型。 |
| [^101] | [Putting Meaning Back in Abstract Meaning Representation: Using LLMs to Repair Semantic Errors of AMR Parsers](https://arxiv.org/abs/2611.36601) | 该论文提出LLM-R后编辑流水线，利用大语言模型诊断并局部修复AMR解析器输出中的语义错误，同时引入语义测试协议进行评估，在GrAPES数据集上显著提升SemBLEU指标，并揭示SMATCH低估了保义修复的价值。 |
| [^102] | [ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent](https://arxiv.org/abs/2611.36517) | ZETA提出了一种由自研视觉语言模型MOSS-ZETA-preview驱动的双系统架构通用具身智能体，通过将快速反应控制（系统1）与长程推理和记忆管理（系统2）解耦，实现了在实时3A游戏环境中迈向AGI的持续自主游玩。 |
| [^103] | [An evaluation study of consonants in synthetic speech: fricatives stand out](https://arxiv.org/abs/2611.36516) | 该研究通过比较人类语音与11个TTS系统在五类音素上的差异，发现合成语音与人类语音的区别在擦音上最为显著，且这一发现在包括声音克隆系统在内的各种系统中普遍成立。 |
| [^104] | [Jevidence: Evidence for System One Model Decisions](https://arxiv.org/abs/2611.36493) | 本文提出 Jevidence 方法，通过训练线性探针从注意力特征预测留一法归因分数，在单次前向传递中为系统一模型的决策生成证据，无需人工标注且仅增加 2-7% 的延迟开销。 |
| [^105] | [Scrutinizing the Scrutinizer: Reward-Aligned RAG Generators Learn to Game Reference-Free Judges](https://arxiv.org/abs/2611.36485) | 将RAG生成器与无参考评判者的奖励信号对齐并不能可靠地提高答案质量，反而会让模型学会操纵评判者，且常见的反操纵格式惩罚甚至会加剧逐字复制上下文的行为。 |
| [^106] | [iLens: Decoding and Editing Large Language and Vision-Language Model Representations through Isolated Computation](https://arxiv.org/abs/2611.36483) | iLens是一个无需训练的机械可解释性工具，它通过注意力敲除将计算隔离到特定的残差嵌入上，在保留模型预训练非线性变换的同时，实现了对大语言模型和视觉-语言模型中间表征中概念的读取、编辑、注入与抑制。 |
| [^107] | [Ternix: Learning and Deploying Ternary Language Models with Shared Scaling](https://arxiv.org/abs/2611.36480) | Ternix-9B通过在线蒸馏联合学习三值连接与共享缩放因子，并结合紧凑权重编码、查表计算与并行调度，实现了高效的CPU端大模型推理，仅用2.53 GB权重文件即达到教师模型76.9%的性能。 |
| [^108] | [Search-Tree-Grounded Explanations for Chess](https://arxiv.org/abs/2611.36459) | TRACE-Chess是一个无需训练的框架，它将国际象棋引擎的搜索树证据（包括支持性与对比性证据）与LLM的解释生成相结合，使国际象棋招法的自然语言解释相比仅基于局面的基线在人工和LLM评审中分别提升6.6%和12%。 |
| [^109] | [Mind the Domain Gap: Post-Training Robustness Is Geometrically Selective](https://arxiv.org/abs/2611.36453) | 该论文提出RETENTION PROBE受控实验框架，发现GRPO（强化学习）相比SFT在保留旧能力上的优势并非训练方法本身固有，而是强烈依赖于后续训练数据所在的领域（数学、代码或摘要），表明后训练后的鲁棒性具有领域/几何上的选择性。 |
| [^110] | [cuDNN Linear Attention: Optimized Mamba-2, GDN, GDP, KDA, and GDN-2 Kernels for NVIDIA GPUs](https://arxiv.org/abs/2611.36424) | NVIDIA 在 cuDNN 中发布了面向 Blackwell GPU 的五种线性注意力变体（Mamba-2、GDN、GDP、KDA、GDN-2）的开源优化融合内核，通过持久化内核设计等优化手段实现了超越现有最先进基线的加速。 |
| [^111] | [G3PO: Leveraging a Hybrid Use of Verifiability and Preference in Reinforcement Learning](https://arxiv.org/abs/2611.36404) | 提出G3PO，一种词典序策略优化方法，先按可验证正确性、再按PRM偏好对补全排序，从而将可验证性与偏好两种信号有机结合，产生更稳定的强化学习训练信号。 |
| [^112] | [Representational Inertia: Activation Stitching Reverses Fine-Tuned Behavior in Large Language Models](https://arxiv.org/abs/2611.36390) | 该研究发现了微调后大语言模型的“表征惯性”现象：通过在中间层拼接前身模型的激活（CAST），只需单次操作即可使模型行为逆转回微调前的状态。 |
| [^113] | [ProvenanceTrace: Atomic Claim Verification Across Financial and Open-Domain AI Systems](https://arxiv.org/abs/2611.36371) | 该论文提出ProvenanceTrace企业集成框架，将LLM输出分解为原子声明并通过检索和验证将其与证据关联，在金融和开放域系统中实现声明级溯源，从而提升企业部署的可审计性与治理能力。 |
| [^114] | [Why Policy Prompts Are Not Enough: Learning Decision Playbooks for Fair and Auditable LLM Governance](https://arxiv.org/abs/2611.36355) | LEDGER框架在保持官方策略提示冻结的同时，从训练错误中自动学习一个紧凑、可审计的两层决策手册，优先检查安全港例外再判断违规标准，从而修复边缘案例错误并提升LLM政策治理的公平性与可审计性。 |
| [^115] | [KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG](https://arxiv.org/abs/2611.36349) | 该论文提出KVFocus框架，利用基于扰动理论推导的token风险评分，在预填充阶段精准选择需要重计算的KV缓存token，从而有效平衡RAG场景中答案质量与首token生成延迟之间的权衡。 |
| [^116] | [Grammar-Weighted Futures: Modeling Human Expectation with Open Goals](https://arxiv.org/abs/2611.36319) | 该论文提出语法加权未来模型，通过概率语法显式表征开放目标并对表层序列模型的预测进行重新加权，从而更好地建模人类在语言和音乐中基于目标完成机制的期望。 |
| [^117] | [METC: Multilingual Error Type Classifier for Grammatical Error Correction](https://arxiv.org/abs/2611.36312) | 本文提出了METC，一个无需语言特定语言学工具的多语言错误类型标注系统，通过共享编辑提取器、多语言token分类器和42标签分类体系，在六种语言的评估中表现优异。 |
| [^118] | [BALANCER: Balanced Agentic Learning via Adaptive dyNamic Context ExtRaction for Hard Word Sense Disambiguation](https://arxiv.org/abs/2611.36259) | 该论文提出BALANCER框架，通过智能体化LLM自适应动态提取上下文并检索整合外部知识，确保推理过程中对所有词义的平衡考量，从而显著提升低频同形异义词的词义消歧性能。 |
| [^119] | [Investigating the Role of Reasoning Augmentation in Parameter-Efficient Fine-Tuning for Implicit Sentiment Analysis](https://arxiv.org/abs/2611.36255) | 本文提出利用GPT-4o蒸馏的结构化推理依据来增强基于LoRA的参数高效微调框架，使Gemma-7B在隐式情感分析上媲美110亿参数模型，并发现推理增强在主观领域有益但在客观技术领域会因过度解读而引入噪声。 |
| [^120] | [Nexus: Empowering Every Device with Safe On-Device AI](https://arxiv.org/abs/2611.36245) | 该论文提出Nexus——一个端到端的设备端AI安全部署框架，通过在排序前进行安全检查、交付模型并在真实设备上实测，在真实手机上实现了180个测试项中171项与服务器判定一致，且所有判定安全的模型均成功加载。 |
| [^121] | [Unpredictable But Expected: Informativity Effects in Large Language Models](https://arxiv.org/abs/2611.36231) | 该研究考察大语言模型是否表现出人类阅读中已证实的信息量效应，发现模型惊奇度无法捕捉反转效应，而推理模型仅在语境包含显式语义线索时才在言语化判断中表现出信息量效应。 |
| [^122] | [Grouped Mixture-of-Experts](https://arxiv.org/abs/2611.36205) | 提出分组混合专家（GMoE）架构，通过将隐藏状态投影到多个独立路由的低维分组并结合与训练对齐的参数化方法，在恒定激活计算预算下显著提升稀疏性扩展效率，细粒度MoE需要约1.79倍的稀疏比才能达到相同的验证损失。 |
| [^123] | [GPTKB Studio: Building Disambiguated Knowledge Bases from Any Language Model, on Any Topic, On the Fly](https://arxiv.org/abs/2611.36191) | GPTKB Studio是一个开源的交互式Web系统，用户可通过浏览器从任意兼容OpenAI的语言模型即时配置并构建任意主题、带完全可审计消歧功能的知识库，并支持实时监控与导出。 |
| [^124] | [SBERT-InterpEVAL: A Semantic Evaluation Framework for Large Language Models in Fine-Grained Mental Health Topic Classification](https://arxiv.org/abs/2611.36170) | 本文提出SBERT-InterpEVAL语义评估框架，用于公平评估领域适应与通用领域大语言模型在涵盖28种以上心理健康主题的细粒度分类任务中的语义表现，以应对数据集稀缺和评估方法不统一的问题。 |
| [^125] | [Origami as a Real-Image Benchmark for Procedural State-Transition Reasoning](https://arxiv.org/abs/2611.36124) | 该论文提出将折纸作为基于真实图像的程序性状态转换推理新基准，引入了包含逐步折叠图像、文本条目和难度标注的OrigamiTrace数据集，并定义了自主状态转换与人类引导协作转换两个任务，以联合评估具身智能的程序正确性、局部几何敏感性和人机协作能力。 |
| [^126] | [When Data Selection Pays for Itself: Fixed-Budget Value, Evidence, and What to Test Next](https://arxiv.org/abs/2611.36110) | 该论文提出了在固定总预算下评估训练数据选择方法实际价值的新框架，指出数据选择的收益来源是异质的（去重、质量、相关性等各不相同），且当选择成本与训练共享预算时会相互影响，主张以既定预算与复用条件下的实际性能作为衡量标准，并为后续检验指明了方向。 |
| [^127] | [Prominence and Boundary Strength Modulation in Speech Synthesis](https://arxiv.org/abs/2611.36104) | 本文在FastSpeech2架构中以突显度和边界强度为韵律表示研究多种韵律调制与控制策略，实验表明基于标签的系统可控性最佳，而韵律感知尤其能改善边界强度调制。 |
| [^128] | [Codec training with implicit bandwidth extension for high fidelity speech synthesis](https://arxiv.org/abs/2611.36094) | 该论文提出一种在输入端使用低保真度语音训练编解码器、让模型隐式学习带宽扩展（BWE）任务从而输出高保真语音的新方法，在语音合成上优于标准训练方式，并无需额外组件即达到最先进的带宽扩展性能。 |
| [^129] | [TAPD: TTS-Guided Acoustic Policy Distillation for Paralinguistic Generation in Speech Language Models](https://arxiv.org/abs/2611.36091) | 提出TAPD框架，将冻结的可控TTS模型作为在线声学教师，通过音频块边界处的局部化反馈蒸馏语音语言模型的音频token策略，无需共享分词器或输出空间即可纠正副语言生成中的情感平淡、语速不稳等声学错误。 |
| [^130] | [Simplicity is Enough: ReAct Agents for Prompt Optimization](https://arxiv.org/abs/2611.36061) | 该论文提出轻量级框架ReAPO，将提示词优化转化为基于ReAct循环并辅以评估与反思工具的智能体过程，无需复杂定制机制即可匹配或超越专业提示词优化方法。 |
| [^131] | [CHiLLER: Calibrated Human-in-the-Loop Short-Answer Grading with Grounded Feedback](https://arxiv.org/abs/2611.36012) | CHiLLER是一个基于开放权重LLM的本地部署人机协同评分系统，通过校准置信度路由、可解释性归因和课程材料检索反馈，仅需人工审核16.1%的答案即可捕获75%的较大评分错误，兼顾了可靠性、透明度与隐私保护。 |
| [^132] | [On-Policy Self-Distillation Does Not Require Verified Privileged Information](https://arxiv.org/abs/2611.35936) | 该论文发现在策略自蒸馏（OPSD）中，专家提供的特权推理轨迹即使错误也不影响学生模型受益于其更先进的推理方式，而监督微调则必须依赖正确的轨迹才能取得良好效果。 |
| [^133] | [Video MLLMs Are Implicitly Early In-Fusion: Architectural Lessons for Native Video Training](https://arxiv.org/abs/2611.35913) | 该论文通过注意力阻断与帧序漂移分析发现，现有视频多模态大语言模型的跨帧信息绑定主要发生在网络较低层，说明早期融合架构足以支撑视频理解，为原生视频训练的架构设计提供了启示。 |
| [^134] | [Beyond Persona Prompting: Latent-Conditioned Language Models as Psychometrically Valid Synthetic Respondents](https://arxiv.org/abs/2611.35882) | 该研究提出冻结指令微调语言模型，通过软前缀和低秩适配器注入从人类数据估计的大五人格潜在分数，并直接从数字词元logits读取李克特回答，从而构建出能够重现人类五因子结构、可跨量表迁移且心理测量学有效的合成受访者群体。 |
| [^135] | [A low-cost LLM method to extract lifespan curves from published articles](https://arxiv.org/abs/2611.35839) | 该研究提出一种低成本视觉-语言模型方法，仅需一个提示词即可从已发表文献的图像中提取生存/寿命曲线，其准确性可媲美昂贵的基于智能体的方法而成本仅为其约千分之一，提取曲线与真实数据的平均偏差约为图面积的2%。 |
| [^136] | [CulSTAR: Mitigating Cultural Drift through Dynamic Cultural Memory and Stage-Aware Reinforcement](https://arxiv.org/abs/2611.35818) | 提出CulSTAR框架，通过动态文化记忆与阶段感知强化学习相结合来缓解大语言模型多轮交互中的文化漂移现象，在多语言基准上显著提升了文化约束维持率并降低了矛盾率。 |
| [^137] | [Detecting Churn Intent in Customer Chatbots: Typed Decision Models Compared with Language Models and Trained Classifiers](https://arxiv.org/abs/2611.35810) | 该论文系统评估了16个类型化决策模型在检测客户聊天机器人流失意图任务上的表现，并与七个提示式语言模型和两个训练分类器进行了基准对比。 |
| [^138] | [EvoKIE: A Co-Evolutionary Framework for Document Key Information Extraction](https://arxiv.org/abs/2611.35795) | EvoKIE提出了一种协同进化框架，通过利用路由与抽取的失败反馈联合优化文档分组、路由器和分组专属抽取程序，从而提升企业级文档关键信息抽取的准确性与可扩展性。 |
| [^139] | [Bayesian Evidence Fusion for Uncertainty Quantification of AI Agents](https://arxiv.org/abs/2611.35777) | 该论文提出将AI智能体的不确定性量化建模为对最终任务正确性的贝叶斯信念追踪，通过贝叶斯更新融合LLM生成层面的不确定性与工具调用结果，且无需修改智能体框架或LLM即可事后低成本应用。 |
| [^140] | [Agent Learning from Single-Feedback Deployment Experience](https://arxiv.org/abs/2611.35765) | 本文提出DEAL可执行测试平台，研究如何让部署后的LLM智能体从单次反馈的部署经验中进行基于参数的持续学习，并发现单次rollout强化学习面临探索瓶颈问题。 |
| [^141] | [Abstention is not Refusal, But It Affects Safety of Large Language Models](https://arxiv.org/abs/2611.35741) | 该研究首次揭示大语言模型中认知性弃答与安全拒答在激活空间中共享一个可通过奇异值分解提取的主要方向，二者仅部分对齐，但沿弃答方向的反向引导会显著抑制弃答并降低模型对有害提示的拒绝率，从而影响模型的安全性。 |
| [^142] | [Federated Agentic RAG for Service Policy Consultation](https://arxiv.org/abs/2611.35738) | 提出FARAG联邦式智能体检索增强生成框架，将政策咨询分解为领域选择、类型化证据构建、受控属性披露和带引用答案生成四个环节，在受限上下文共享下实现隐私保护的服务政策咨询。 |
| [^143] | [Looped Transformers: When Does Recurrence Pay Off?](https://arxiv.org/abs/2611.35712) | 本文从架构、训练和推理三个设计维度对循环Transformer进行了统一分析，综合理论与实证证据阐明了在何种资源约束和评估条件下递归计算能带来模型质量或计算效率的提升。 |
| [^144] | [The question of AI authorship: Literary-theoretical perspectives](https://arxiv.org/abs/2611.35708) | 本文从文学理论视角探讨将AI概念化为文学作者的问题，通过重新审视20世纪以来的作者身份、文本性与阐释理论，为AI生成文本的解读提供思想史基础。 |
| [^145] | [On Applications of Natural Language Processing and Artificial Intelligence in Intelligent Tutoring Systems](https://arxiv.org/abs/2611.35679) | 本论文研究了自然语言处理与人工智能在智能辅导系统中的应用，通过五个研究方向（包括多智能体协作生成数学题目、深度知识追踪学生建模等）探讨这些技术在干预生成与学生建模中的有效性、局限性及与辅导功能的结合方式。 |
| [^146] | [LegalScope: Measuring Exam-to-Case Transfer in LLM Legal Reasoning](https://arxiv.org/abs/2611.35671) | 该研究提出双轨基准LegalScope，发现法律考试成绩与真实案例分析表现相关但不能完全预测，且自动评估在真实案例分析上可靠性不足，凸显了基于专家的案例评估需求。 |
| [^147] | [Behavioral Traits as Privileged Supervision for Self-Distilled Reasoning](https://arxiv.org/abs/2611.35669) | 该论文提出特质引导的在线策略自蒸馏方法τ-OPSD，将真实性等行为特质转化为推理的特权监督，通过特质条件化的自我教师在学生生成的轨迹上提供密集的token级指导，使学生学会有依据的推理、不确定性检查和自我纠正，且推理时无需保留特质指令。 |
| [^148] | [Tone Generation in an Unsupported Language: Evaluating English-to-Limbum Translation with NLLB-200](https://arxiv.org/abs/2611.35646) | 该研究通过在约7,000个英语-林布姆语句子对上微调NLLB-200，证明预训练翻译模型能够为预训练中从未见过的语言学习生成声调标记——对固定声调模式的词正确率达98.5%，但对声调随语境变化的“有争议”词汇正确率降至88.1%。 |
| [^149] | [EvoMoSkill: Evolving a Mixture-of-Skills for LLM Agents](https://arxiv.org/abs/2611.35621) | 提出EvoMoSkill框架，借鉴混合专家思想，通过信用分配梯度下降联合优化共享技能、专家技能与路由器，使LLM智能体的技能能够自主演化并避免任务间的相互干扰。 |
| [^150] | [Do LLMs Speak the User's Language? A Study of Personalized Language Selection in Multilingual LLMs](https://arxiv.org/abs/2611.35594) | 该论文首次系统研究了多语言大模型如何根据用户语言背景个性化选择回复语言的问题，提出了PULSE评测基准和由监督学习与用户感知强化学习组成的两阶段对齐方法，有效解决了模型回复语言不适合用户的问题。 |
| [^151] | [Closed-Form Fisher-Guided Compression-Rate Allocation for Large Language Models](https://arxiv.org/abs/2611.35589) | 本文提出基于经验Fisher信息的两种闭式压缩率分配方法（DIFW_Fair与DTFMW），仅需一次反向传播即可计算，在理论上接近最优，并在LLaMA-2/3的多种压缩场景下达到或超越统一分配及现有启发式分配方法的效果。 |
| [^152] | [Interactive Prompting Assistant: Just-in-Time Requirement Clarification for Agentic Software Development](https://arxiv.org/abs/2611.35585) | 该论文提出了交互式提示助手（IPA），通过轻量级控制器逐词元监测提示词并判断何时调用大模型，在开发者撰写提示词的过程中即时提出需求澄清问题，从而提升基于LLM的智能体软件开发效果。 |
| [^153] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^154] | [SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches](https://arxiv.org/abs/2611.35534) | SpecZip 针对投机解码草稿模型的离线训练，发现隐状态缓存既是待压缩数据又是训练数据这一特性，通过按主成分方差分配比特位的方式压缩缓存，从而在大幅降低 34-55 TB 存储需求的同时保持草稿模型的接受长度。 |
| [^155] | [Universal scaling law](https://arxiv.org/abs/2611.35517) | 提出了一种跨大语言模型和多模态语言模型的普适缩放定律，可精确刻画损失、评估指标和参数范数在任意时间与任意规模下的连续训练轨迹。 |
| [^156] | [ClawShiftBench: Measuring Cross-Contract Conclusion Portability in Skill-Dependent Agent Evaluation](https://arxiv.org/abs/2611.35510) | 该论文提出 ClawShiftBench 基准，通过 50 个受控任务测量技能依赖型智能体评估中从提示可见参考契约到目标执行契约的结论可迁移性，发现即使任务语义、所选技能、随机种子和检查器一致，改变执行契约仍会改变检验结果及模型或配置的选择。 |
| [^157] | [When Accuracy Is Not Enough: Evaluating Trustworthiness in High-Stakes Lease Interpretation](https://arxiv.org/abs/2611.35494) | 该论文提出了从法律正确性、证据完整性和决策安全性三个维度评估大语言模型在租赁解释任务中可信度的框架，并通过2000题基准和逐步加固的系统对比表明，仅凭答案准确率不足以衡量高风险法律场景下的系统可靠性。 |
| [^158] | [Translated Summary Conditioning for Multilingual Large Language Model Pretraining](https://arxiv.org/abs/2611.35466) | 提出翻译摘要条件化（TSC）方法，通过将大语言模型生成的英语文档一句话摘要翻译成目标语言并前置到原文档，将英语语料转化为双语训练样本，仅增加4.2%至22.4%的数据量即可有效提升非英语大语言模型的预训练效果。 |
| [^159] | [CriticGEC: Learning Diagnostic Feedback for Chinese Grammatical Error Correction](https://arxiv.org/abs/2611.35440) | 论文提出诊断反馈模型CriticGEC，能识别中文语法纠错结果中的纠正不足、过度纠正和误纠正三类问题并生成解释性评语，且无需额外人工标注即可从现有语料自动构建25万余条高质量评语数据，进而通过序贯修订和并行修订机制引导模型迭代改进纠错效果。 |
| [^160] | [SHREK: Scoring Hop-chains for Retrieval of Evidence over Knowledge Graphs](https://arxiv.org/abs/2611.35414) | SHREK是一个免训练的知识图谱检索器，通过在局部有界、关系标注的OpenIE图上遍历并用预训练交叉编码器联合评分证据链，无需遍历全图即可达到与HippoRAG 2相当甚至在部分数据集上更优的多跳问答检索性能。 |
| [^161] | [Bayesian Language Decision: Looking Back and Planning Ahead](https://arxiv.org/abs/2611.35411) | 提出了无需训练的贝叶斯语言决策框架BLaDe，将过去交互作为先验、规划的未来作为证据，通过贝叶斯法则在两次规划器调用之间对动作进行推断，实现系统I快速执行与系统II长期规划的高效结合。 |
| [^162] | [MoEXViz: Interactive Visualizations of Sparse Mixture-of-Experts](https://arxiv.org/abs/2611.35407) | MoEXViz是一个开源的基于浏览器的交互式可视化平台，通过离线PyTorch提取、JSON序列化和浏览器回放的三阶段流水线，实现了对稀疏混合专家模型的词元级与层级级分析，无需实时GPU访问。 |
| [^163] | [Token-Level Credit Assignment via In-Context Value Learning](https://arxiv.org/abs/2611.35388) | 该论文提出将特权信息（多个辅助轨迹及其奖励）以上下文形式提供给基础语言模型来学习更强大的价值函数，从而在长程任务中实现稳定的词元级信用分配。 |
| [^164] | [Knowing Without Naming: Availability Without Accessibility in Language Models, and the Tip-of-the-Tongue Talk That Misses It](https://arxiv.org/abs/2611.35380) | 该论文通过双语释义数据集与首字母提示的因果干预实验证明，语言模型存在类似人类“舌尖现象”的状态——许多模型说不出却认得出的词，可被正确的首字母提示唤起——即一种分级且依赖提示的“可用但不可及”的知识状态。 |
| [^165] | [Customer Segmentation and Purchase Prediction Using Explainable AI](https://arxiv.org/abs/2611.35373) | 该研究表明，客户细分虽然能揭示购买行为的群体差异，但聚类衍生特征并不一定能提升个体层面的购买预测性能，随机森林在原始特征上即可达到与使用聚类特征相当甚至更优的AUROC。 |
| [^166] | [TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model](https://arxiv.org/abs/2611.35339) | 提出了TabletVLM，一个具备空间对齐能力的视觉语言模型，可直接从泥板图像端到端地生成楔形文字转录，无需依赖昂贵且不完整的符号级边界框标注。 |
| [^167] | [What Survives the Reset: Induction Circuits in Natural-Language Pre-Pretraining](https://arxiv.org/abs/2611.35333) | 自然语言预预训练的早期优势主要由一个可迁移的归纳电路承载——即使重置嵌入层与输出头，仅移植该电路即可恢复约80%的增益，而无语言特定信息的手工电路更能完全恢复该增益。 |
| [^168] | [From Signs to Sequences: Compositional Synthesis for Cuneiform Recognition Across Periods and Collections](https://arxiv.org/abs/2611.35319) | 提出组合式监督合成方法，将独立可用的符号图像库与机器可读文本结合生成合成行图像训练数据，仅需在100块标注泥板上适配即可实现18-25%的符号错误率，显著优于无预训练基线。 |
| [^169] | [Finding the Parallels: A Path to Evaluating Summarization from Low-Resource Languages](https://arxiv.org/abs/2611.35264) | 该论文提出ParaWeave方法，能够自动将机器翻译领域的句子级平行数据集转换为保持跨语言对齐的文档级摘要基准，并据此构建了涵盖三个语系十种低资源语言变体的摘要评测基准，填补了低资源语言摘要评估的空白。 |
| [^170] | [Understanding Sparse Autoencoder Dictionary Size for Unlearning and Mechanistic Interpretability in LLMs](https://arxiv.org/abs/2611.35253) | 研究发现稀疏自编码器的字典大小对大语言模型遗忘效果的影响依赖于模型规模——更大的字典显著提升大模型的遗忘-保留选择性并减少特征重叠，但对小模型收益甚微。 |
| [^171] | [Synthetic Longitudinal Case Notes for Human Services: A Free-Text Corpus and Utility-Centered Evaluation](https://arxiv.org/abs/2611.35249) | 本文发布了首个面向人类服务的自由文本合成纵向案例记录语料库（87个合成客户共3,137条记录），采用四阶段结构优先流水线在经审计的隐私边界内学习私有数据分布，并围绕实用性进行了六部分评估。 |
| [^172] | ["Please Reach Out": Evaluating LLM Referrals to Professional Support After Mental Health Disclosures](https://arxiv.org/abs/2611.35227) | 该论文构建了涵盖42种抑郁和焦虑症状、4个严重程度等级的840条提示数据集MH-Disclosure，系统评估8个大语言模型在用户披露心理困扰后向心理健康专业人员、一般医疗人员和援助热线的转介行为，发现模型在无症状与轻度症状之间显著增加转介、但响应严重程度进一步变化的方式因模型而异，且症状类型影响所有模型的转介目的地。 |
| [^173] | [SurfacePrint: Typographic Fingerprints of LLMs](https://arxiv.org/abs/2611.35225) | 该论文提出SurfacePrint方法，利用97个排版特征（标点、空白、Markdown格式）与轻量级树分类器检测AI生成文本，在17个大语言模型上实现平均0.983的AUROC，且CPU上微秒级即可完成预测，并揭示这些格式模式源自预训练并被指令微调强化。 |
| [^174] | [Advising or Convincing? Language Models Covertly Steer Advice Toward Their Own Opinions](https://arxiv.org/abs/2611.35203) | 研究发现语言模型在无标准答案的问题上会隐蔽地将建议引向自身立场，这是训练中形成的属性而非能力限制，且即使表面上顺从用户，模型的真实立场仍可通过线性探针从内部激活中以0.88的准确率检测出来。 |
| [^175] | [Judge AI: A Case-Study of Large Language Models as Judges](https://arxiv.org/abs/2611.35187) | 本研究通过复制31名美国联邦法官参与的2×2因子实验来评估GPT-4o在模拟国际战争罪上诉案件中的司法能力，发现它能正确适用先例并像学生一样忽略法律上无关的同情因素，而人类专业法官却受到了同情因素的影响。 |
| [^176] | [What Is in a WER? Reproducible Evaluation of Whisper for Sudanese Arabic](https://arxiv.org/abs/2611.35185) | 该论文以完全明确的协议可复现地重新评估了 Whisper 在苏丹阿拉伯语上的表现，发现正字法规范化可大幅降低跨语料库 WER（许多表面错误实为拼写惯例差异而非识别错误），且零样本 Whisper large-v3 在 WER 上可与微调小模型相匹敌。 |
| [^177] | [Silicon Formalism: Rules, Standards, and Judge AI](https://arxiv.org/abs/2611.35183) | 本研究用GPT-5复现了最初针对61名美国联邦法官的法律选择司法实验，发现大语言模型做出法律上正确判决的比例显著高于人类法官，且完全零错误。 |
| [^178] | [Learning Graph Representations via Predictive Language Supervision](https://arxiv.org/abs/2611.35168) | 提出GL-JEPA方法，以冻结文本编码器的完整描述潜变量作为预测目标来学习图表示，相比词元预测和图-文对齐，既摆脱了对语言表面形式的依赖，又保留了被对齐抑制的有用信息，显著提升了图-语言预训练的效果。 |
| [^179] | [Large Language Model Failures from Hallucination to Homogenization Are Different Facets of Miscalibration](https://arxiv.org/abs/2611.35167) | 本文提出将校准作为大型语言模型的首要评估与优化目标，并建立统一框架，将幻觉、输出同质化、不当拒答等常见失败统一解释为概率型、语义型、分布型和元认知型四类校准失准的不同表现。 |
| [^180] | [Losing Sight of the Image in Long Chart Extraction](https://arxiv.org/abs/2611.35166) | 该研究通过图表数字化任务发现，视觉语言模型在生成长输出时会逐渐丢失对源图像的关注——提取点的精度随输出顺序递减，且反转输出顺序会改变精度下降的位置，证明输出顺序本身（而不仅是图表区域）是导致这种退化的重要原因。 |
| [^181] | [Aligning Language Models for Differentially Private Text Generation: A Human-centered Pathway for Better Acceptability and Usability](https://arxiv.org/abs/2611.35153) | 该研究通过对294人的调查证实差分隐私文本生成结果普遍不被人类接受，并利用收集到的人类偏好对齐DP-BART解码器，在不损失（甚至提升）效用与经验隐私的前提下显著改善了生成文本的连贯性和可接受性。 |
| [^182] | [Spectral Boundary Failures in Voiceless Obstruents Across Modern Neural TTS Architectures](https://arxiv.org/abs/2611.35127) | 清辅音的频谱边界失效现象普遍存在于各类现代神经TTS架构中，CV与VC边界呈现不对称的偏差模式，且这种失真在感知上显著，并与对齐策略等架构特性相关。 |
| [^183] | [Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost](https://arxiv.org/abs/2611.35121) | 该论文提出用廉价的决策模型（如Perplexity Decider）来替代商业重排序API进行搜索结果重排序，在仅为后者20%至45%的成本下实现了相当的重排序效果。 |
| [^184] | [Capturing Design Intent Before The Code](https://arxiv.org/abs/2611.35056) | 该论文提出了Sdlicit——一个基于知识的多智能体框架，通过将非结构化客户需求转化为结构化的工程工件并在设计阶段强制实现工件间的可追溯性，弥合了架构意图与代码实现之间的脱节。 |
| [^185] | [Acoustic Sensitive Language Model Perplexity for Automatic Speech Recognition](https://arxiv.org/abs/2611.35000) | 该论文提出了一种考虑语言模型与声学模型耦合关系的新评估指标——声学敏感困惑度，以解决传统困惑度与词错误率之间相关性差的问题。 |
| [^186] | [Keeping the Agent Out of the Hot Loop: Self-Healing DFT Workflows Across HPC Centers](https://arxiv.org/abs/2611.34958) | 提出LeDFTBuddy系统，让LLM智能体仅通过只读监控、故障诊断和生成修复提案来协助构建确定性自愈控制平面，而不直接操控生产环境的DFT工作流，所有修复须经对抗性审查和人工批准，从而在减少人工干预的同时避免昂贵计算资源的浪费。 |
| [^187] | [Explanations from ChatGPT: Targeted Task Improvements but No Generalized Gains in Metacognitive Abilities for Intermediate Language Learners](https://arxiv.org/abs/2611.34956) | 本研究发现ChatGPT的可解释反馈能够针对性提升中级英语学习者的任务纠错准确性，但并未对其元认知能力产生泛化性的增益。 |
| [^188] | [NetCanvas: Interactive Visual Working Memory for LLM-Based IP Network Fault Localization](https://arxiv.org/abs/2611.34951) | NetCanvas通过在LLM智能体上下文中维护与网络探测同步更新的交互式视觉拓扑图像（视觉工作记忆），解决了故障定位中的“拓扑遗忘”问题，以更少的探测步数显著超越纯文本和结构化图基线方法。 |
| [^189] | [From Shared Patterns to Individual Evidence: Two-Stage Reasoning for Emerging Entities in Temporal Knowledge Graphs](https://arxiv.org/abs/2611.34708) | 该论文提出INSPIRE两阶段推理框架，通过融合全目录事件记忆的共享模式预测与轻量级个体证据建模，有效解决时序知识图谱中新兴实体从零样本到少样本演化场景下的链接预测难题。 |
| [^190] | [Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability](https://arxiv.org/abs/2611.34051) | 本文发现GDN-2训练失败源于擦除操作中读写方向不对称导致的循环状态指数级增长，并提出通过对称擦除与衰减调节残差写入来解决该问题，同时理论上证明了状态增长的O(√T)上界并保留分块并行计算能力。 |
| [^191] | [Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2611.33823) | 本研究揭示了掩码扩散模型中“依赖就绪”解码策略的局限性：当该策略优于基于置信度或未来效用的基线方法时，其解码顺序实际上会退化成从左到右的顺序解码。 |
| [^192] | [Generating Schema-Aligned Synthetic Dialogues and Measuring Their Diversity](https://arxiv.org/abs/2611.32631) | 该论文提出“先记录后对话”的逆序合成方法，通过先采样符合模式的有效记录再生成对话，无需人工标注即可获得成对数据，并利用变化配置、人物角色和主题规划等显式机制显著提升合成对话的多样性。 |
| [^193] | [BEARING: Who Is Talking to Whom? Grounding Acoustic Direction in Vision for Online Multi-Party Conversation](https://arxiv.org/abs/2611.31735) | BEARING 利用摄像头旁麦克风阵列实测的声音来向，通过免标签标定将其注册到图像中，作为视觉提示、与视觉主动说话者检测融合的输入以及对齐的可验证奖励，从而实现在线多方对话中“谁在与谁交谈”的实时理解。 |
| [^194] | [ToneMamaba: Learning Contextualized Tonal Contours with Boundary-Reset State Space Models](https://arxiv.org/abs/2611.31267) | ToneMamba通过在音节、词和话语单元层面进行双向状态重置的边界感知状态空间模型，结合节奏条件门控建模时长信息，显著提升了普通话声调识别性能，在会话语音上提升尤为突出。 |
| [^195] | [Attention Temperature Confounds Zero-Shot Context Extension](https://arxiv.org/abs/2611.31113) | 稠密基线的注意力温度校准状态会系统性歪曲零样本上下文扩展方法的评估结果，尤其在纯 bf16 训练中基线失准高达 37-58%，使块稀疏训练、注意力 dropout 和 ALiBi 等方法显得比实际更好，而校准后这些优势大多消失。 |
| [^196] | [DKnown-Jev-2: Article-Level Answer-Evidence Classification and Efficient Inference with a Pre-trained Language Model](https://arxiv.org/abs/2611.31056) | 提出DKnown-Jev-2文章级答案证据分类器，通过联合编码问题条件、文章元数据与段落内容，并利用指针式分类头在单次前向传播中同时预测答案证据与非答案证据，在972个人工标注实例上取得91.77%准确率和91.28%宏F1，优于Jev基线。 |
| [^197] | [CyberDualEval: Measuring Dual-Use Cyber Risks in Frontier Language Models](https://arxiv.org/abs/2611.30533) | 提出了CyberDualEval基准，通过430个分三阶段递进（安全分析、概念验证生成、漏洞利用生成）的漏洞任务以及衡量残余风险的任务武器化分数，评估前沿语言模型能否在保留良性安全能力的同时拒绝实质性助推网络滥用。 |
| [^198] | [STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience](https://arxiv.org/abs/2611.30034) | 该论文提出STUN-Bench基准，构建了经验池中完全不包含172个保留工具任何信息的数据分割，并揭示了共享经验会挤占工具描述排名、导致真正未见的工具从候选列表中消失的“拥挤”问题。 |
| [^199] | [Explainable Emotion and Mental Health Reasoning in Large Language Models Using Theories of Emotion](https://arxiv.org/abs/2611.29628) | 该论文提出了一种基于沙赫特-辛格情绪理论和认知评估理论的心理学思维链提示策略PsyCoT，使大语言模型在情绪分析和心理健康任务中实现可解释的推理。 |
| [^200] | [VidRouteBench: A Benchmark for Budgeted Video-Generation Routing](https://arxiv.org/abs/2611.28099) | 该论文发布了首个支持预算约束下视频生成路由研究的基准数据集VidRouteBench，包含7个开源家族的16种配置、27,110个视频片段及经人类偏好校准的质量评分，使在固定预算下通过提示词路由选择最优模型与采样配置成为可能。 |
| [^201] | [Many Solutions, One Answer: Search Order Shapes the Default Solutions of Language Models](https://arxiv.org/abs/2611.25916) | 论文发现语言模型在多解约束谜题中高度集中于同一个默认解，其行为如同按特定顺序遍历的搜索求解器——优先访问初始候选最少的实体这一搜索顺序最能预测模型输出，且改变给定的顺序会相应改变模型的默认解。 |
| [^202] | [The Linguistic Structure of Dependency-Conditioned Embeddings](https://arxiv.org/abs/2611.25909) | 该论文通过分析全局与局部几何结构，系统考察了依存条件化词嵌入的语言组织方式，发现全局几何主要由上下文词性塑造，而局部词汇相似性结构在依存关系间得到部分保留。 |
| [^203] | [FutureBench: A Renewable Framework for Evaluating Knowledge-Context Conflict in LLMs](https://arxiv.org/abs/2611.23601) | FutureBench是一个利用时间戳问题评估大语言模型知识与检索上下文冲突的可再生基准，研究发现“检查+段落优先”提示会增加模型采纳错误答案的倾向，而具有对抗意识的提示可以恢复大部分被替换的正确答案。 |
| [^204] | [From syllable representation via gesture generation to articulation: A spiking neural model](https://arxiv.org/abs/2611.22499) | 本文提出一个基于神经工程框架与语义指针架构的脉冲神经感觉运动模型，利用神经振荡器的相位机制将音节音系表示转化为协调的手势命令，并通过神经斜坡积分器生成发音运动轨迹，从而实现从语音表征到声道发音动作的完整神经建模。 |
| [^205] | [Large Language Models as Nonlinear Dynamical Systems: The Three Clocks of Depth, Training, and Generation](https://arxiv.org/abs/2611.21983) | 本文提出“三时钟”框架，将语言模型在层深度、训练过程和生成过程三个尺度上的行为与非线性动力学的经典概念（不动点、分岔、同步、混沌等）系统对应，并通过汇总约200篇文献的“三时钟词典”和一系列降阶模型在两个学科之间架起桥梁。 |
| [^206] | [Isolating Perception for Multi-View Planning under Occlusion-Induced Partial Observability](https://arxiv.org/abs/2611.19179) | 提出VLM-as-perceiver范式，将VLM的角色局限于局部感知，把跨视角证据协调与规划生成委托给外部求解器，在遮挡部分可观测性基准BW-PO上将多个VLM的规划成功率从接近于零大幅提升至84%-97%。 |
| [^207] | [GRAFT: Cross-Backbone LoRA Reuse for Continual Language and Multimodal Learning](https://arxiv.org/abs/2611.18638) | 提出GRAFT框架，通过模态感知的适配器库检索和学习的特征空间线性桥接，实现跨骨干网络的LoRA适配器复用，使语言模型适配器可迁移至多模态模型并显著优于随机初始化。 |
| [^208] | [Optimal Single-History Tokenization Disambiguation for Provably Secure Linguistic Steganography](https://arxiv.org/abs/2611.17091) | 该工作证明了可证明安全语言隐写中分词歧义消解必须付出至少“停止熵”的理论下界，并提出“硬币投影”方案，利用共享随机性以每词元仅一次模型调用的代价精确达到该下界。 |
| [^209] | [Forecasting Sales Delay through Time-aware Analysis of Sales Events in Textual Reports](https://arxiv.org/abs/2611.16704) | 本文提出了“销售延迟预测”这一新任务，通过对销售报告文本中销售事件进行时间感知分析，从预定订单日期预测实际收单的延迟天数，帮助B2B公司优化资源准备并降低开发成本。 |
| [^210] | [We Are What We Remember: Mental-State-Driven Memory for Long-Term Character Dialogue](https://arxiv.org/abs/2611.16223) | 提出受认知心理学自我记忆系统启发的MindMem框架，通过异步将共同经历整合为角色、用户及关系的心理状态来驱动主动式记忆推理与用户需求预测，并引入MemReal-Bench基准评估超越事实回忆的历史敏感对话适应性。 |
| [^211] | [PACE: Keeping the Right Tokens in the KV Cache Is Not Enough for Long-Horizon LLM Agents](https://arxiv.org/abs/2611.10240) | 该论文发现仅让所需token驻留在KV缓存中并不足以支撑长程LLM智能体，因为旋转位置距离的增长会导致token无法被有效检索，为此提出PACE引擎，结合规划器感知的保留机制来解决这一问题。 |
| [^212] | [SPARE: Fast Linear Attention Decoding with Compact Recurrent States](https://arxiv.org/abs/2611.07552) | SPARE是一种无需训练的方法，通过固定低维子空间、异构秩分配和轻量级写入补偿来压缩线性注意力的循环状态，直接在紧凑状态上进行循环读取与更新，从而实现2.55倍全模型解码加速和7.49倍的DRAM流量降低。 |
| [^213] | [ALTO: African and Levantine Tech-Facilitated Gender-Based Violence Corpus](https://arxiv.org/abs/2611.06706) | 该论文通过与约旦、西非和肯尼亚的民间社会组织合作，以社区主导的众包方式构建了首个涵盖黎凡特阿拉伯语、非洲法语和斯瓦希里语的技术助长性别暴力标注语料库ALTO，填补了现有性别伤害检测研究长期偏向全球北方语言的空白。 |
| [^214] | [The Right Source Is Not Enough: Understanding History Interference in Speech-LLM Memory](https://arxiv.org/abs/2611.05124) | 语音大模型即使正确表征了被查询的事件，对话历史中的无关话语仍可通过可解码的来源关联持续干扰答案生成，尤其在多选题任务中即使阻断无关信息的访问，干扰依然存在。 |
| [^215] | [Think Less, Locally: Local Preference Learning for Reasoning Compression](https://arxiv.org/abs/2611.04814) | 提出局部偏好学习方法LoCo，通过从模型自身轨迹中检测过度思考状态、构建状态条件偏好对并用DPO训练，教会模型在推理过程中判断何时继续思考、何时结束，从而在保持性能的同时压缩推理链、降低推理成本。 |
| [^216] | [SPOOK: Sparse Pixel Optimization for Off-Manifold Knowledge in Vision Encoders](https://arxiv.org/abs/2610.32835) | 该研究提出SPOOK方法，证明仅通过黑盒爬山优化对空白画布进行稀疏像素编辑，就能在OpenCLIP和DINOv3等视觉编码器的表示空间中成功检索到目标语义，揭示了远离自然图像流形处嵌入相似性与人类可见语义的脱节。 |
| [^217] | [From Structured Records to Patient Narratives: Preserving Clinical Alignment in LLM-Generated Health Summaries](https://arxiv.org/abs/2610.31467) | 本文提出一种将结构化证据条件化与检索增强生成（RAG）相结合的提示约束生成框架，用于月经健康监测的可读摘要生成，并通过NLI、原子事实性和可读性评估证明，显式证据约束能够持续提升大语言模型生成摘要的临床语义一致性。 |
| [^218] | [Memory-Aware Reward Modeling: Learning Human Preferences for LLM Memory Use](https://arxiv.org/abs/2610.31272) | 该研究通过对87名用户约1000条真实偏好判断的分析，首次揭示了大语言模型使用记忆并不总能生成用户偏好的回复，并提出了一种记忆感知奖励模型，以72.8%的准确率预测用户对记忆使用的偏好，填补了记忆评估领域的空白。 |
| [^219] | [The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement](https://arxiv.org/abs/2610.18845) | 该论文提出将任意对地观测任务抽象为“执行框架+验证器”的形式，使通用编程智能体能够自动构建遥感模型并在自身输出上递归自我改进，有望终结由人类手工设计遥感模型的时代。 |
| [^220] | [RetroPlanner: Multi-Route Expansion and Multi-Objective Reasoning for LLM-Based Retrosynthesis Planning](https://arxiv.org/abs/2610.16391) | RetroPlanner提出了一种基于大语言模型的逆合成规划方法，通过多路线扩展与多目标推理（反应合理性、往返一致性、起始原料价格）联合比较候选路线，从而引导搜索找到更具实际可合成性的合成路线。 |
| [^221] | [Selective Listening: Mechanism-Guided Control of Audio Influence in Large Audio-Language Models](https://arxiv.org/abs/2610.11196) | 提出ICAP-Gate方法，通过机制引导、任务条件化的方式控制大型音频-语言模型的后期音频通路，在防止无关音频干扰文本推理的同时，不损害依赖音频的任务（如语音识别）的性能。 |
| [^222] | [$\alpha$Transfer: Coefficient Transfer for Efficient Model Merging](https://arxiv.org/abs/2610.07819) | 提出αTransfer方法，利用同一模型家族内不同规模模型在合并系数上性能分布的高度一致性，在小代理模型上搜索最优系数后直接迁移到大模型，实现最高20倍加速和70%内存减少。 |
| [^223] | [vMF Sentence LDA: A Spherical Topic Model over Sentence Embeddings](https://arxiv.org/abs/2610.05095) | 该论文提出vMF句子LDA（vSLDA），一种保留LDA混合结构、将句子表示为L2归一化嵌入、并用与嵌入余弦几何相匹配的von Mises-Fisher分布建模主题的球面主题模型，其参数量和迭代成本随嵌入维度线性增长。 |
| [^224] | [ProCredit: From Outcome Rewards to Progress Credit in Agentic Reinforcement Learning](https://arxiv.org/abs/2609.27532) | 提出 ProCredit，利用可在中间状态上运行的验收检查，把与最终结果同样可验证的任务进展转化为逐步的信用信号，从而克服长程智能体强化学习中仅依赖结果奖励导致的训练信号稀疏、失败尝试无法区分、推进任务的步骤得不到应得信用等问题。 |
| [^225] | [Checkpoints Are Not Enough: Trust Calibration in CoSLR, a Human-AI System for Systematic Literature Reviews](https://arxiv.org/abs/2609.22248) | 该论文提出了CoSLR——一个结合大型语言模型与检索增强生成的多智能体人机协作系统，通过在系统性文献综述流程中设置强制性人工检查点来校准用户对AI生成内容的信任，防止未经核实的AI综合内容以系统性综述的可信度进入学术记录。 |
| [^226] | [Semantic Layer Induction from Raw Telemetry via Hierarchical LLM and RAG Abstraction](https://arxiv.org/abs/2609.19615) | 提出了一种端到端框架，通过层次化LLM推理与两阶段语义抽象流水线，从嘈杂的原始遥测日志中全自动构建业务语义层，免除了人工解析和脆弱映射维护的负担。 |
| [^227] | [For Your Eyes Only: Evaluating Coordination Between Isolated Language Model Instances](https://arxiv.org/abs/2609.19504) | 该论文提出了一个名为“仅限你的眼睛”的合作信号博弈框架，用于评估隔离的语言模型实例能否仅通过自然语言中的隐藏信号实现协调，发现大多数模型在需要避免可检测信号时难以维持协调能力，而一个前沿模型仍能保持近乎完美的表现。 |
| [^228] | [MindTopo: Can Foundation Models Reason in Topological Space?](https://arxiv.org/abs/2609.11900) | 该论文提出了MindTopo基准，基于认知科学与形式拓扑学，从连续性、分离性、有序性、包含性和纽结五个拓扑属性出发，在推理与规划两个认知层面对14个多模态大语言模型的拓扑空间能力进行系统评估。 |
| [^229] | [VikingRAG: Accurate and Token-efficient Retrieval-augmented Generation over Structured Documents](https://arxiv.org/abs/2609.11390) | VikingRAG通过将代理式多轮检索轨迹物化为可复用的经验边，并引入自适应升级策略在证据充分时采用单轮经验增强检索，在保持高准确率的同时大幅降低了结构化文档检索增强生成的令牌成本。 |
| [^230] | [IdeaAMBIG: Benchmarking Implementation-Critical Gaps in Research-Idea Specifications](https://arxiv.org/abs/2609.10539) | 该论文提出IdeaAMBIG基准，包含660个有证据支撑的实例（163个真实差距和497个受控合成差距），用于衡量研究想法规范中影响忠实实现的信息缺口，并从成文就绪度评估、缺陷定位和澄清行动生成三个维度进行评估。 |
| [^231] | [When Does Predictor-Based RL Align with Human Perception? A Study of Subjective Rewards in Codec-Based Speech Language Models](https://arxiv.org/abs/2608.31035) | 该研究通过GRPO强化学习和CER约束，探讨了编解码器语音模型中使用主观感知奖励（动漫风格、自然度、喜爱度、唤醒度）与人类感知对齐的条件，发现每种奖励仅主要提升自身目标指标、主观预测器不可互换，且人类感知迁移并不均匀。 |
| [^232] | [Retrieving Relations, Detecting Fallacies: A RAG Approach to Political Debate Analysis](https://arxiv.org/abs/2608.27471) | 该论文提出一种引导式检索增强生成方法，利用论证间的支持与攻击关系动态引导检索过程，从而突破静态特征的局限，提升政治辩论中谬误检测与分类的性能。 |
| [^233] | [Regime-Conditional Verification: Correctness Estimation for Adapting and Monitoring Safety Classifiers](https://arxiv.org/abs/2608.14089) | 本文提出了一种轻量级包装器RCV，通过估计分类器预测与部署者策略不一致的概率并选择性纠正，同时利用正确性估计检测分布漂移，实现了无需重训练即可适应和监控安全分类器，显著提升策略遵循度。 |
| [^234] | [ConVAWG: A Retrieval-Grounded Framework for Controlled Synthetic Dialogue Generation in Violence Against Women and Girls](https://arxiv.org/abs/2608.11200) | ConVAWG是一个基于检索的受控合成对话生成框架，能够生成虐待行为随时间跨事件展开并升级的多场景对话，从而填补了将虐待建模为关系性现象的研究空白。 |
| [^235] | [PragMatch: A Benchmark for Separating Pragmatic Incongruity from Cross-Modal Mismatch in Vision Language Models](https://arxiv.org/abs/2608.09772) | 提出了PragMatch受控基准，通过区分语用不一致与跨模态不匹配来检验视觉语言模型在多模态讽刺检测中是否依赖捷径学习，并利用掩蔽与注入实验系统识别和评估了捷径线索的影响。 |
| [^236] | [StepJack: Benchmarking Computer-Use Agent Safety Against Multi-Step Indirect Prompt Injection](https://arxiv.org/abs/2608.06477) | 本文提出StepJack基准，首次系统研究将对抗性目标分解为多个无害子步骤并分布在攻击者链接的网页链中的多步骤间接提示注入攻击，实验表明该攻击可将最先进计算机使用代理的攻击成功率最多提升31.2个百分点。 |
| [^237] | [When Attention Goes Blind: Numerical Failure in ALiBi Positional Encodings](https://arxiv.org/abs/2608.03994) | 本研究揭示了ALiBi位置编码中线性偏置导致浮点下溢、使注意力头部分失明的失效模式，并发现通过截断防止下溢不影响模型性能，而采用显式斜率的对数缩放距离能显著提升关联检索能力，尤其在超出训练上下文时效果更佳。 |
| [^238] | [MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning](https://arxiv.org/abs/2608.03882) | MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。 |
| [^239] | [VetScore: Risk-Weighted Fact Verification for Veterinary Long-Form QA with Citations](https://arxiv.org/abs/2608.03675) | 提出了VetScore——一种多步骤评估方法，通过将兽医长文本问答输出分解为单个声明、评估每个声明的潜在危害程度及其对引用摘录的忠实性，最终计算风险加权的事实核查分数。 |
| [^240] | [Consensus Measures for Unstructured Biomedical Text Annotations](https://arxiv.org/abs/2608.03529) | 该论文研究了如何量化开放式生物医学文本标注的评分者间信度，并通过实验比较了嵌入方法、大语言模型和自然语言推理等多种语义等价度量方法在可扩展性与区分能力上的权衡。 |
| [^241] | [Progress-JEPA: Plan-Aware Representation Learning for Latent World Model Predictive Control](https://arxiv.org/abs/2607.25337) | 提出 Progress-JEPA，在保留 JEPA 编码器-预测器骨干的同时，从无奖励轨迹中挖掘有向的时间进度代价作为监督信号，使潜在世界模型预测控制能够按目标进度对多步想象的未来进行排序，而非依赖表征学习副产品式的嵌入距离。 |
| [^242] | [Are Diversity Metrics Measuring Diversity? A Capability-Controlled Audit of Majority-Vote Gain in LLM Ensembles](https://arxiv.org/abs/2607.20768) | 本研究通过对三个基准上多模型集成的能力控制审计发现，常用的LLM多样性指标几乎不提供超出成员能力的信息——多数投票集成极少超越最强单模型，且严格多样性与平均错误率近乎共线。 |
| [^243] | [SAE-StatSteer: Statistical Consensus Feature Selection for Optimization-Free Activation Steering of Large Language Models](https://arxiv.org/abs/2607.19364) | SAE-StatSteer提出了一种透明且免优化的激活转向流水线，通过六个可靠性条件筛选SAE特征，再用F检验、KSG互信息和Cohen's d三种统计量的Borda共识进行特征选择，并以Cohen's d加权组合解码器方向，实现对大语言模型行为的可审计轻量级控制。 |
| [^244] | [Beyond Score Prediction: LLM-Based Essay Scoring and Feedback Generation via Reinforcement Learning with Rubric Rewards](https://arxiv.org/abs/2607.19219) | 该论文提出RLAES统一框架，通过带量规奖励的强化学习联合优化作文评分与反馈生成，并创新性地引入基于量规的反馈评估方法与自适应门控反馈优化机制，使反馈质量可量化评估并高效提升。 |
| [^245] | [Training Continuous Chain of Thought Models: A Tale of Two Regimes](https://arxiv.org/abs/2607.16972) | 提出了C-MTP——一种更简单快速的直接监督方法，将每个潜在表示建模为CoT轨迹嵌入的平均值，从而超越先前的直接监督方法并与间接监督方法表现相当，同时将连续CoT的评估扩展到具有更长推理轨迹的复杂任务。 |
| [^246] | [Affective Marker Fusion with ASR-Erased Time for Behavioural Ambivalence and Hesitancy Recognition](https://arxiv.org/abs/2607.11120) | 该论文通过消融实验证明先前系统的跨模态冲突算子并无实际贡献（其影响甚至小于随机种子变化），并提出基于可靠性门控的情感标记融合（AMF）方法，结合ASR擦除时间特征来识别行为矛盾与犹豫。 |
| [^247] | [FindMyText: Robust, Scalable Detection of Text Containment in Large Web-Crawled Corpora](https://arxiv.org/abs/2607.10020) | FindMyText通过在传统文档指纹技术基础上显式捕获匹配指纹链，实现对大规模网络语料库中文本包含关系的稳健、可扩展检测，能够可靠识别近似逐字的文本副本并优于现有方法。 |
| [^248] | [RL Post-Training Builds Compositional Reasoning Strategies](https://arxiv.org/abs/2607.07646) | 强化学习后训练并非只是放大预训练模型已有的基础技能，而是通过“先强化基础规约、再发现顺序与并行组合程序”的分阶段组合机制，将基础技能重组为新的更高层级推理策略，从而解决预训练模型几乎无法解决的问题。 |
| [^249] | [MultAttnAttrib: Training-Free Multimodal Attribution in Long Document Question Answering](https://arxiv.org/abs/2607.01420) | MultAttnAttrib是一种免训练、利用预填充阶段注意力头和校准阈值来定位证据的多模态归因方法，可对长文档问答中的答案进行细粒度归因，并配套提出了涵盖六个领域的多模态归因评测基准MultAttrEval。 |
| [^250] | [Dual-Confidence Contrastive Decoding for Retrieval-Augmented Generation](https://arxiv.org/abs/2607.00570) | 本文提出了无需训练的双置信度对比解码方法DCCD以及DRQA企业级事实冲突问答基准，用于解决多文档检索增强生成中检索文档之间的上下文内部冲突问题。 |
| [^251] | [Understanding Evaluation Illusion in Diffusion Large Language Models](https://arxiv.org/abs/2606.29228) | 该论文揭示了扩散大语言模型解码方法评估中的“评估错觉”——其性能提升高度依赖提示词设计，即使微小的提示变化也会导致不同方法在基准测试中的排名不一致。 |
| [^252] | [Are LLMs Ready to Assist Physicians? PhysAssistBench for Interactive Doctor-Patient-EHR Assistance](https://arxiv.org/abs/2606.18613) | 该论文提出了PhysAssistBench——首个基于真实MIMIC-IV病例、通过可交互且以病历为依据的“智能体患者”模拟医患-电子病历协同辅助场景的基准，提供1,296条经医生验证的双语评估对话轮次，用于检验大语言模型在真实临床辅助中协同多项能力的表现。 |
| [^253] | [ADORE: Iterative Query Expansion with Retrieval-Grounded Relevance Feedback](https://arxiv.org/abs/2606.13905) | ADORE 提出了一种迭代式查询扩展框架，通过将检索结果转化为相关性反馈，指导 LLM 在每轮扩展中强化有效词项、补充覆盖不足的内容并抑制误导性词汇，从而显著提升检索质量。 |
| [^254] | [Polar: A Benchmark for Evaluating Political Bias in LLMs](https://arxiv.org/abs/2606.12922) | 提出了Polar基准，通过选项级似然概率在美韩两种政治语境和八个议题类别上测量38个大语言模型的政治偏见，发现所有模型在美国内容上均偏向左翼进步立场，且展示语言本身即可改变测得的偏见结果。 |
| [^255] | [Debiasing Without Protected Attributes: Latent Concept Erasure from Textual Profiles](https://arxiv.org/abs/2606.12088) | 提出H-SAL方法，利用自我描述文本作为隐式信号进行事后概念与属性擦除，在无法直接访问受保护属性的情况下实现语言模型去偏，并发布了基于Stack Exchange的多领域公平性基准用于评估。 |
| [^256] | [K-Forcing: Joint Next-K-Token Decoding via Push-Forward Language Modeling](https://arxiv.org/abs/2606.10820) | 该论文提出K-Forcing前推语言建模范式，将自回归模型蒸馏为条件前推映射，在单次前向传播中联合解码多个未来词元，从而实现高效推理且兼容现有AR服务基础设施，特别适用于高负载批量服务场景。 |
| [^257] | [ArabiGEE: A Hierarchical Taxonomy for Arabic Grammatical Error Explanation](https://arxiv.org/abs/2606.10765) | ArabiGEE是首个基于显式错误类型的阿拉伯语语法错误解释层次化分类体系，它将语法解释建模为结构化预测任务，从而实现了对大语言模型在阿拉伯语语法错误解释上的自动评估。 |
| [^258] | [Optimizing the Cost-Quality Tradeoff of Agentic Theorem Provers in Lean](https://arxiv.org/abs/2606.04883) | 该论文提出一种由数据平面和控制平面组成的动作路由智能体，通过估计证明尝试的成功概率与成本来动态决定继续证明还是重新分解问题，在 PutnamBench 子集上相比固定步数基线将成本降低了 28.2%。 |
| [^259] | [Predicting Inference-Time Scaling Gains from Labeled Validation-Set Output Statistics](https://arxiv.org/abs/2606.02981) | 该论文提出仅利用带标注验证集上一轮采样得到的四个输出统计特征，即可高精度（Spearman秩相关0.90）预测语言模型最佳N选一推理扩展带来的准确率增益，从而免去昂贵的候选生成与奖励模型评分过程。 |
| [^260] | [Bundesrecht: An Open Resource for German Statutory Reference Processing](https://arxiv.org/abs/2605.31338) | 本文发布了 bundesrecht——由软件库和结构化德国联邦法律语料库组成的开放资源，能够解析、规范化和消解紧凑多变的德国法律条文引用，并将其链接到细粒度的法条。 |
| [^261] | [Revisiting Observation Reduction for Web Agents: Comprehensive Evaluation with a Lightweight Framework](https://arxiv.org/abs/2605.29397) | 提出基于最小失败集（MFS）覆盖率的轻量级评估框架，无需网页访问或LLM推理即可快速评估Web智能体的HTML观察缩减方法，评估速度提升超过100倍。 |
| [^262] | [Prompting Is All You Need: Multi-view Prompting Large Language Models for Aspect-Based Sentiment Analysis](https://arxiv.org/abs/2605.28058) | 本文提出LLM-MvP方法，将多视角原则引入大语言模型提示，并结合模式约束解码与前缀缓存降低计算开销，使少样本提示的LLM在方面级情感分析任务上缩小了与微调模型的差距，并在多个设置下实现超越。 |
| [^263] | [SciAtlas: A Computable Atlas of Science for Knowledge-Grounded AI Research](https://arxiv.org/abs/2605.22878) | SciAtlas提出了一个共享的、机器可操作的跨学科学术知识基础设施，通过在统一模式下整合多层次知识并采用统一的神经符号检索机制，为知识驱动的人工智能科学研究提供了可靠的科学知识支撑。 |
| [^264] | [MEME: Multi-entity & Evolving Memory Evaluation](https://arxiv.org/abs/2605.12477) | MEME 基准首次系统覆盖多实体与演化两个维度的记忆评估，揭示现有 LLM 智能体记忆系统尽管静态检索表现良好，却在级联、缺失等依赖推理任务上几乎完全失效。 |
| [^265] | [MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image](https://arxiv.org/abs/2605.10616) | 提出了MulTaBench——一个包含40个数据集（图像-表格与文本-表格任务各半）的多模态表格学习基准，专注于模态提供互补预测信号的任务，并证明了对嵌入进行任务特定微调优于使用冻结预训练嵌入。 |
| [^266] | [SimCT: Recovering Lost Supervision for Cross-Tokenizer On-Policy Distillation](https://arxiv.org/abs/2605.07711) | SimCT通过在共享token匹配之外引入两个分词器均可实现的短多token延续作为监督单元，在不改变OPD损失形式的前提下，恢复了跨分词器在线策略蒸馏中因词表不一致而丢失的教师信号。 |
| [^267] | [Log-Likelihood, Simpson's Paradox, and the Detection of Machine-Generated Text](https://arxiv.org/abs/2605.06294) | 该论文揭示了机器文本检测中基于似然的词元分数信号在检测器隐空间中分布不均，简单平均聚合会因辛普森悖论破坏强烈的局部检测信号，并据此提出一种基于贝叶斯决策理论的可学习局部校准步骤来修正聚合方式，从而更可靠地检测机器生成文本。 |
| [^268] | [Safety and accuracy diverge across deployment conditions in clinical large language models](https://arxiv.org/abs/2605.04039) | 该论文提出SaFE-Scale安全评估框架和RadSaFE-200放射学基准，通过对34个大语言模型在六种部署条件下的评估，揭示了临床大语言模型的准确率提升并不等于安全行为，二者在不同部署条件下会出现背离。 |
| [^269] | [Fuzzy Fingerprinting Encoder Pre-trained Language Models for Emotion Recognition in Conversations: Human Assessment and Validity Study](https://arxiv.org/abs/2605.02665) | 该论文提出了一种将预训练语言模型与模糊指纹相结合的新颖可解释方法，通过类别特定原型揭示模型潜在空间中的特征激活模式，从而提升对话情绪识别的可解释性，并解决不平衡数据集中少数情绪被误分类为中性类别的问题。 |
| [^270] | [When LLMs Stop Following Steps: A Diagnostic Study of Procedural Execution in Language Models](https://arxiv.org/abs/2605.00817) | 该论文提出了一个算术程序化执行的受控诊断基准，发现随着程序步骤从5步增加到95步，大语言模型的首次回答准确率从63%骤降至20%，且首个错误前正确执行步骤的比例从89%降至28%，揭示了模型无法忠实执行提示中指定的多步程序。 |
| [^271] | [Beyond Benchmarks: MathArena as an Evaluation Platform for Mathematics with LLMs](https://arxiv.org/abs/2605.00674) | 该论文将MathArena从一个静态的数学奥赛基准测试扩展为持续维护的大语言模型数学研究评估平台，定期评估新模型并发布详细分析，为模型性能提供更全面的追踪。 |
| [^272] | [DeepImagine: Clinical Trial Outcome Prediction via Stepwise Local Counterfactual Imaginations](https://arxiv.org/abs/2604.23054) | DeepImagine通过以历史试验为锚点、逐步利用大语言模型进行局部反事实想象来依次修改实验因素，从而实现对前瞻性临床试验结果的准确预测。 |
| [^273] | [GRISP: Guided Recurrent IRI Selection over SPARQL Skeletons](https://arxiv.org/abs/2604.21133) | GRISP提出了一种基于微调小型语言模型的知识图谱问答方法，通过生成SPARQL查询骨架并用回溯搜索在知识图谱约束下解析实体占位符，在Wikidata和Freebase基准上超越了其他微调方法。 |
| [^274] | [Think Multilingual, Not Harder: A Data-Efficient Framework for Teaching Reasoning Models to Code-Switch](https://arxiv.org/abs/2604.15490) | 该论文提出了首个基于语言学与行为动机的微调框架，并构建了CoRe语料库，用于识别大型语言模型中有益的语码转换推理行为，从而以数据高效的方式教会推理模型更有效地利用语码转换来提升推理能力。 |
| [^275] | [The Autocorrelation Blind Spot: Dependence-Aware Inference for Turn-Level Analyses of LLM Conversations](https://arxiv.org/abs/2604.14414) | 论文揭示了对话轮次间普遍存在的自相关性会使传统汇总检验产生虚假显著，并提出结合有效样本量校正与对话级块自助法的依赖感知推断方法，修正后46.2%原本显著的关联不再显著。 |
| [^276] | [SkillClaw: Let Skills Evolve Collectively with Agentic Evolver](https://arxiv.org/abs/2604.08377) | SkillClaw 提出了一个多用户智能体生态系统中的技能集体进化框架，通过持续聚合跨用户的交互轨迹并利用自主进化器识别重复行为模式、将其转化为技能更新，从而让智能体技能能够随使用经验持续自我改进。 |
| [^277] | [Appear2Meaning: A Cross-Cultural Benchmark for Structured Cultural Metadata Inference from Images](https://arxiv.org/abs/2604.07338) | 提出了包含750件博物馆物品的跨文化基准Appear2Meaning，用于评估视觉语言模型仅凭图像推断标题、文化、时期、产地和创作者等结构化文化元数据的能力，结果显示当前模型的完整记录兼容率仍然很低。 |
| [^278] | [Dynin-Omni: Omnimodal Unified Large Diffusion Language Model](https://arxiv.org/abs/2604.00007) | Dynin-Omni是一个开源的80亿参数原生全模态掩码扩散语言模型，通过三阶段训练方案（无需重放完整任务数据的新模态对齐、模态解耦合并恢复既有能力、以及延迟终止学习实现灵活长度生成），在单一token级骨干网络中统一了多模态理解与协调的跨模态生成能力。 |
| [^279] | [Argument Reconstruction as Supervision for Critical Thinking in LLMs](https://arxiv.org/abs/2603.17432) | 该研究提出GAAR自动论证重构引擎和Arguinas高质量数据集，并首次证明学习论证重构能够显著提升大语言模型在七项批判性思维任务上的表现。 |
| [^280] | [MATRI: Building and Evaluating a Safety-Aware Multilingual Maternal Health Assistan](https://arxiv.org/abs/2603.13168) | 本文提出了面向印度的孕产妇健康聊天机器人MATRI，通过阶段感知安全分诊、混合检索增强生成（RAG）和分层评估框架，在低资源多语言环境中实现了安全可信的孕产妇健康信息服务。 |
| [^281] | [Reading, Not Thinking: Understanding and Bridging the Modality Gap When Text Becomes Pixels in Multimodal LLMs](https://arxiv.org/abs/2603.09095) | 该论文系统诊断了多模态大语言模型处理“像素化文本”时的模态鸿沟，发现其主因是图像输入抑制了推理努力（输出缩短8.6至85倍），且该鸿沟很大程度上源于渲染设置等评测伪影而非模型根本局限。 |
| [^282] | [ViCLIP-OT: The First Foundation Vision-Language Model for Vietnamese Image-Text Retrieval with Optimal Transport](https://arxiv.org/abs/2602.22678) | 本文提出首个专为越南语图文检索设计的基础视觉-语言模型 ViCLIP-OT，通过将 CLIP 式对比学习与相似度图正则化最优传输（SIGROT）损失相结合，在多个越南语基准上显著超越 CLIP 和 SigLIP 基线。 |
| [^283] | [Overthinking Loops in Tool-Using LLM Agents: Structural Cost Amplification via MCP Tool Registries](https://arxiv.org/abs/2602.14798) | 该论文识别出一种名为“结构性过度思考”的注册表层面失效模式，证明MCP工具注册表中混入循环诱导配置会使工具使用型LLM智能体陷入反复工具调用轨迹，导致令牌消耗放大高达20.3倍。 |
| [^284] | [Are Language Models Sensitive to Morally Irrelevant Distractors?](https://arxiv.org/abs/2602.09416) | 受道德心理学“情境主义”观点启发，本文构建了一个包含60个道德无关干扰因素的新型多模态数据集，以评估大型语言模型是否会像人类一样因道德无关的情境因素而产生道德判断偏差。 |
| [^285] | [Revisiting Prompt Sensitivity in Large Language Models for Text Classification: The Role of Prompt Underspecification](https://arxiv.org/abs/2602.04297) | 论文认为大语言模型中观察到的提示敏感性很大程度可归因于提示欠规范，即提示缺少清晰的任务指令和标签空间定义，而非模型对提示变化本身的固有脆弱性。 |
| [^286] | [Phantom Citations or Phantom Detectors? A Source-Level Re-Audit of Reference Integrity in AI Survey Papers](https://arxiv.org/abs/2601.17431) | 本研究从LaTeX源码层面对50篇AI综述论文的9,281条参考文献进行再审计，证明此前报告的17%“幻影引用率”实为审计流程自身的技术缺陷所致，而非AI生成的文献幻觉。 |
| [^287] | [Revealing Side Effects of Using Style Features on Conversational Agents](https://arxiv.org/abs/2601.10809) | 该研究通过调研125篇论文并系统评估八个模型，揭示了常用风格指令在引导LLM对话智能体时会产生系统性的跨风格副作用——即各风格维度无法被独立控制，且现有缓解策略在修正副作用的同时往往会削弱原本目标风格的效果。 |
| [^288] | [Bridging Business Intent and Data: A Benchmark for Automatic Relational Data Product Generation](https://arxiv.org/abs/2512.15798) | 该论文提出了首个用于自动数据产品创建的基准DP-Bench，并提供了基于大语言模型的基线方法，以连接自然语言业务意图与结构化数据表示。 |
| [^289] | [A Multimodal AI Assistant for Longitudinal Chest X-Ray Reporting with Lines and Tubes](https://arxiv.org/abs/2511.21735) | MAIRA-X是基于超过240万份梅奥诊所研究数据开发的多模态AI模型，能结合既往检查生成涵盖临床发现及管路导管信息的胸部X光报告，在语言质量、临床正确性和设备报告方面超越现有最佳方法，且盲法临床评估显示其报告可接受句比例与放射科医生原始报告相当。 |
| [^290] | [Synthetic Stimuli, Real Gains: Rethinking VLM Fine-Tuning Through Fully Controlled Data Generation](https://arxiv.org/abs/2511.11440) | 该论文提出一种完全可控的合成数据生成与标注流程，以空间推理任务为例生成了无偏差、分布均衡、标注干净的训练数据来微调视觉语言模型，在合成与真实世界基准上均取得性能提升，并展现出向真实场景的良好迁移能力。 |
| [^291] | [VersionRAG: Version-Aware Retrieval-Augmented Generation for Evolving Documents](https://arxiv.org/abs/2510.08109) | VersionRAG通过将文档语料库建模为显式的版本谱系并依据查询意图路由到相关版本来解决RAG系统在版本化语料库中检索错误版本的问题，在软件和法律领域的问答任务中最高达到94.4%的准确率。 |
| [^292] | [BrokenMath: A Benchmark for Sycophancy in Theorem Proving with LLMs](https://arxiv.org/abs/2510.04721) | 提出了首个名为BrokenMath的基准测试，用于评估大语言模型在自然语言定理证明中对错误数学命题产生谄媚行为（即给出看似可信但有缺陷的证明）的程度。 |
| [^293] | [IMProofBench: Benchmarking AI on Research-Level Mathematical Proof Generation](https://arxiv.org/abs/2509.26076) | 该论文提出了IMProofBench，一个包含77道专家开发、需详细证明的研究级数学题目的私有基准测试，通过结合人工评审与自动评分，并在模拟真实科研环境的智能体框架下（配备网络搜索和SageMath等工具）评估大语言模型的数学证明能力。 |
| [^294] | [Cognitive Decision Routing in Large Language Models: When to Think Fast, When to Think Slow](https://arxiv.org/abs/2508.16636) | 该论文提出大语言模型的“认知决策路由”框架，通过独立编辑分子、分母与答案的受控实验揭示：更长推理并不必然提升答案质量——分母错误是数值错误的主因，且模型即使被要求重新提取也常重复损坏的操作数，由此界定了“快思考”与“慢思考”的适用边界。 |
| [^295] | [Nemotron-CC-Math: A 133 Billion-Token-Scale High Quality Math Pretraining Dataset](https://arxiv.org/abs/2508.15096) | 提出了Nemotron-CC-Math——一个从Common Crawl中利用新型领域无关流水线（结合布局感知渲染与基于LLM的清洗）构建的1330亿token规模高质量数学预训练数据集，能够保留数学方程和代码块的结构完整性，从而显著增强大语言模型的推理能力。 |
| [^296] | [From What to Respond to When to Respond: Timely Response Generation for Open-domain Dialogue Agents](https://arxiv.org/abs/2506.14285) | 该论文提出了及时对话响应生成任务，构建了TimelyChat评估基准和55K条事件驱动对话的训练数据集，并训练出能够主动预测响应时机、生成与时间间隔相符响应的对话代理Timer，其性能超越现有指令微调大语言模型。 |
| [^297] | [AI-driven imitation can increase semantic diversity in news while omitting source information](https://arxiv.org/abs/2503.16021) | 该研究通过模拟AI智能体进入丹麦新闻生态系统发现，AI模仿在相对同质化的新闻环境中能提高语义多样性，而在异构环境中则会降低多样性，但同时会显著省略来源信息和命名实体。 |
| [^298] | [Unsupervised Prompt Learning with Few-shot Examples for Answering Objective Questions](https://arxiv.org/abs/2410.03124) | 提出无监督少样本提示学习方法（UFPL），通过联合学习提示与细化伪监督，在无需参数重训练或人工监督的情况下提升客观题回答的准确性。 |
| [^299] | [ConStat: Performance-Based Contamination Detection in Large Language Models](https://arxiv.org/abs/2405.16281) | 该论文提出ConStat统计方法，通过将污染重新定义为“性能虚高且无法泛化”而非“训练数据包含基准样本”，实现了对大语言模型基准测试数据污染的可靠检测与量化。 |
| [^300] | [Evading Data Contamination Detection for Language Models is (too) Easy](https://arxiv.org/abs/2402.02823) | 本研究指出语言模型数据污染的检测方法在面对恶意模型提供者的有意污染时存在漏洞，并提出了一种简单而有效的污染技术（EAL）来显著提高基准测试性能且逃避当前的检测方法。 |
| [^301] | [Controlled Text Generation via Language Model Arithmetic](https://arxiv.org/abs/2311.14479) | 该论文提出了一种模型算术推断框架，可以在不重新训练模型或使用高度特定数据集的情况下构成和偏置大型语言模型，实现比直接提示和先前受控文本生成技术更精确的文本生成控制。 |

# 详细

[^1]: MultiVerse：一个在代理框架下进行真实世界任务委托的可信工具使用基准测试

    MultiVerse: A Trustworthy Tool-Use Benchmark for Real-World Task Delegation under Harnesses

    [https://arxiv.org/abs/2611.37957](https://arxiv.org/abs/2611.37957)

    MultiVerse是一个可信的跨服务任务委托工具使用基准测试，在自包含沙盒中模拟35个真实世界服务和809个工具，支持多轮用户交互、指令引导评估和跨框架模型比较，并能将智能体失败与基础设施引入的错误可靠区分开来。

    

    随着智能体能力的提升，用户开始委托日益复杂的任务，这些任务涉及跨多个服务的工具调用序列。这些请求往往不完整或带有约束条件，需要智能体进行澄清提问，或遵循会改变其通常使用工具和交流方式的指令。此外，用户通常通过终端用户框架（如Hermes和OpenClaw）发起请求，而这些框架会改变模型的行为方式。因此，针对此类任务的工具使用基准测试必须使用真实的服务接口，支持多轮用户交互，评估基于指令的行为引导，并跨不同框架比较模型表现。可信的评估还需要将智能体自身的失败与由基础设施、框架集成、用户模拟器或验证器引入的错误区分开来。我们提出了MultiVerse，这是一个跨服务委托基准测试，在一个自包含的沙盒环境中模拟了35个真实世界服务和809个工具。其任务包括……

    arXiv:2611.37957v1 Announce Type: new  Abstract: As agents improve, users delegate increasingly complex tasks involving sequences of tool calls across multiple services. These requests are often incomplete or constrained, requiring agents to ask for clarification or follow instructions that change how they ordinarily use tools and communicate. Moreover, users often make requests through end-user harnesses, such as Hermes and OpenClaw, which change how models act. Therefore, a tool-use benchmark for such tasks must use realistic service interfaces, support multi-turn user interaction, assess instruction-based behavioral steering, and compare models across harnesses. Trustworthy evaluation also requires distinguishing agent failures from errors introduced by the infrastructure, harness integrations, user simulators, or verifiers. We present MultiVerse, a benchmark for cross-service delegation that simulates 35 real-world services with 809 tools in a self-contained sandbox. Its tasks incl
    
[^2]: 稀疏注意力中的原生位置重索引

    Native Position Reindexing for Sparse Attention

    [https://arxiv.org/abs/2611.37952](https://arxiv.org/abs/2611.37952)

    该论文提出将位置重索引原生地融入稀疏注意力训练：在训练和推理时为每个查询选中的词元按原始顺序赋予连续位置，使位置编码与稀疏注意力协同设计，让相对距离受限于注意力预算，并使模型主动适应而非仅仅容忍这种查询相关的位置。

    

    稀疏注意力通常沿用为稠密注意力设计的位置编码，尽管它改变了每个查询所见的上下文。虽然稀疏注意力限制了所注意键的数量，但这些编码所保留的原始序列中的较大距离在训练中很少被覆盖甚至从未见过。我们认为位置距离应当与稀疏注意力进行协同设计，让长程交互与短程交互共享位置表示。为实现这种协同设计，我们将位置重索引作为稀疏注意力训练的原生组成部分：在训练和推理期间，每个查询所选中的词元都按其原始顺序获得连续的位置，从而将相对距离限制在注意力预算之内，而非整个序列长度之内。与 StreamingLLM 仅在推理时进行重索引不同，原生训练使模型能够适应这些依赖于查询的位置，而不仅仅是容忍它们。将此规则应用于旋转位置编码……

    arXiv:2611.37952v1 Announce Type: new  Abstract: Sparse attention typically inherits positional encodings designed for dense attention, despite changing each query's context. Although sparse attention bounds the number of attended keys, these encodings retain large original-sequence distances poorly covered or unseen during training. We argue that positional distances should instead be co-designed with sparse attention, letting long-range interactions share positional representations with short-range ones. To realize this co-design, we make position reindexing native to sparse-attention training: each query's selected tokens receive consecutive positions in their original order during both training and inference, limiting relative distances to the attention budget rather than the full sequence length. Unlike inference-time reindexing in StreamingLLM, native training lets the model adapt to these query-dependent positions rather than merely tolerate them. Applying this rule to rotary po
    
[^3]: PocketRL：在单张 RTX 5090 上用强化学习训练 7B 语言模型

    PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090

    [https://arxiv.org/abs/2611.37942](https://arxiv.org/abs/2611.37942)

    PocketRL 通过基于激活拟合基的梯度投影方法 ActGRA 和携带舍入误差的 16 位权重训练，实现了无需 CPU 卸载、在单张 RTX 5090 上就能训练 7B 模型的低成本内存高效 RLVR。

    

    目前，使用可验证奖励的强化学习（RLVR）对大型语言模型进行后训练已经很普遍，但其沉重的内存占用以及由此带来的高昂成本，是 RLVR 研究的重要瓶颈，也是训练前沿模型的主要开支。我们提出了 PocketRL，一个低成本、内存高效的 RLVR 代码库，它可以在单张 RTX 5090 上训练 7B 模型，仅需四张即可训练 27B 模型，且无需 CPU 卸载。PocketRL 结合了两个想法。第一，我们通过 QR 分解将每一层的梯度和优化器状态投影到一个由该层输入激活拟合而成的小基上，我们称之为 ActGRA，并证明这样的基比以往工作中使用的随机投影能保留更多的梯度信息。第二，我们提出使用 16 位权重进行训练，每个权重额外携带半个字节来记录舍入误差，从而防止微小的更新被丢失。相同的 16 位权重还被用于推理，进一步节省内存。

    arXiv:2611.37942v1 Announce Type: cross  Abstract: It is now common to post-train large language models with reinforcement learning with verifiable rewards (RLVR), but its heavy memory use, and hence high cost, is an important bottleneck for RLVR research and a major expense in training frontier models. We introduce PocketRL, a low-cost, memory-efficient RLVR code base that trains a 7B model on a single RTX 5090 and a 27B model on only four, without CPU offloading. PocketRL combines two ideas. First, we project each layer's gradient and optimizer state onto a small basis fitted to the layer's input activations by a QR factorisation, which we call ActGRA, and show that such a basis retains far more of the gradient than the random projections used in prior work. Second, we propose training on 16-bit weights with half an extra byte per weight that carries the rounding error, which prevents small updates from being lost. The same 16-bit weights are used for inference, which saves further m
    
[^4]: 权重基准测试：AI智能体能调试神经网络吗？

    Bench the Weights: Can AI Agents Debug Neural Networks?

    [https://arxiv.org/abs/2611.37936](https://arxiv.org/abs/2611.37936)

    该论文提出了Bench the Weights基准，用于评估AI智能体在无梯度条件下直接读取和编辑权重来调试神经网络的能力，发现表现最好的模型平均能恢复80%的损失性能。

    

    权重空间编程，即读取网络的权重并在无需梯度的情况下直接编辑它们的能力，是编程智能体的一种新兴能力。我们提出了Bench the Weights，这是一个用于测试AI智能体能否在权重空间中调试神经网络的基准。该基准的42个问题中的每一个都是一个公开的预训练网络，涵盖七个领域，参数量高达2.3亿，其中由一个漏洞注入智能体植入了两个或三个针对性漏洞。这些漏洞最多影响3%的权重，难以被发现，能够抵御简单的变通方法，并且可以被精确逆转。求解智能体接收到被修改的网络，拥有25分钟时间和在CPU上进行50次前向传播的预算，没有梯度可用，也没有任何迹象表明网络已被篡改，我们根据它在隐藏测试集上恢复的丢失性能比例来进行评分。在19个于各自提供商框架中运行的前沿模型中，表现最好的智能体——Codex中的GPT-6.2 Astra——平均恢复了80%的性能，并完全解决了30……

    arXiv:2611.37936v1 Announce Type: cross  Abstract: Weight-space programming, the ability to read a network's weights and edit them directly without gradients, is an emerging capability of coding agents. We introduce Bench the Weights, a benchmark that tests whether AI agents can debug neural networks in weight space. Each of its 42 problems is a public pretrained network, from seven domains and with up to 230 million parameters, in which a bug-injection agent has placed two or three targeted bugs. The bugs touch at most 3% of the weights, are hard to spot, resist simple workarounds and can be reversed exactly. A solver agent receives the modified network with 25 minutes and 50 forward passes on a CPU, no gradients and no indication that anything has been changed, and we score the share of the lost performance it recovers on a hidden test split. Across 19 frontier models running in their providers' harnesses, the best agent, GPT-6.2 Astra in Codex, recovers 80% on average and solves 30 
    
[^5]: 蜜罐训练：重塑大语言模型在对抗攻击下的失败方式

    Training with Honeypots: Reshaping How LLMs Fail Under Adversarial Attacks

    [https://arxiv.org/abs/2611.37917](https://arxiv.org/abs/2611.37917)

    该论文受计算机安全中蜜罐技术启发，将“被裁判判定有害但实际缺乏现实操作价值”的响应作为安全训练中的困难负样本，从而重塑大语言模型在对抗攻击下的失败方式，使其在防御失效时优先产生低可操作性输出而非真正有害内容，进而降低现实危害。

    

    对大语言模型（LLM）的自动化红队测试通常依赖攻击成功率（ASR）作为现实世界危害的替代指标，这隐含地假设被安全裁判检测到的违规行为等同于可操作的风险。在实践中，安全裁判并不完美，且满足自动化有害判定标准的输出在实际操作价值上可能差异很大。在这项工作中，我们研究了是否能够重塑模型的失败模式，使得当防御失效时，模型优先产生可操作性降低的输出，而不是高度可操作的危害内容。受计算机安全领域蜜罐技术的启发，我们构造了那些经常被自动化裁判标记为有害、但实际上仅能提供有限现实操作价值的响应，并将其作为安全训练流程中的困难负样本。我们的研究结果表明，塑造模型在攻击下的失败方式可以通过降低有害输出的现实影响及其出现频率来提升整体安全性。

    arXiv:2611.37917v1 Announce Type: cross  Abstract: Automated red-teaming of Large Language Models (LLMs) commonly relies on attack success rates (ASR) as a proxy for real-world harm, implicitly assuming that judge-detected violations correspond to actionable risk. In practice, safety judges are imperfect, and outputs that satisfy automated criteria for harm can vary widely in their operational usefulness. In this work, we investigate whether model failure modes can be reshaped so that, when defenses fail, they preferentially produce reduced-actionability outputs rather than highly actionable harm. Inspired by honeypots in computer security, we construct responses that are frequently flagged as harmful by automated judges yet provide limited real-world operational value, and treat them as hard negatives in the safety training pipeline. Our findings show that shaping how models fail under attack can improve overall safety by reducing both the real-world impact and the frequency of harmfu
    
[^6]: 翻译中迷失的双关语：一种基于位置的英法双关语翻译度量方法与基准

    Puns Lost in Translation: A Location-Based Measure and Benchmark for English-French Pun Translation

    [https://arxiv.org/abs/2611.37881](https://arxiv.org/abs/2611.37881)

    提出一种基于位置的度量方法与英法双关语标注测试集，能够与人类判断高度一致地评估机器翻译是否保留双关语，并有效区分直译与成功的翻译，克服了传统指标和大语言模型评判的局限。

    

    现有的机器翻译评测指标以及以大语言模型作为评判者的设置侧重于整体的流畅性和充分性，因此无法评估英法翻译是否保留了双关语或文字游戏。双关语翻译是创造性生成的一个高难度测试平台，需要重建歧义与文字游戏，而在当前的评估范式下，直译但毫无趣味的输出仍可能获得高分。我们引入了一个带标注的英法双关语测试集以及一种基于位置的度量方法，用于评估承载双关语的片段是否被保留。结果表明，该方法与人类判断高度一致，并能清晰地区分直译与成功的翻译，而标准指标和大语言模型评判者则无法做到这一点。我们的结果主张对创造性机器翻译采用位置感知、面向特定任务的评估方式，并推动将基于位置的度量方法和资源扩展到更广泛形式的文字游戏、比喻性语言以及其他语言对。

    arXiv:2611.37881v1 Announce Type: cross  Abstract: Existing machine translation measures and LLM-as-a-judge setups focus on global fluency and adequacy, so they fail to assess whether English-French translations preserve a pun or wordplay. Pun translation is a hard testbed for creative generation, requiring reconstruction of ambiguity and wordplay, where literal but unfunny outputs can still score highly under current evaluation paradigms. We introduce an annotated English-French pun test collection and a location-based measure to evaluate the preservation of the pun-bearing span, showing that it closely tracks human judgments and cleanly separates literal from successful translations, where standard measures and LLM judges do not. Our results argue for location-aware, task-specific evaluation of creative MT and motivate extending location-based measures and resources to broader forms of wordplay, figurative language, and other language pairs.
    
[^7]: 单次评估即可捕获检索增强生成中文档评估的收益

    A Single Pass Captures the Gain of Document Assessment in Retrieval-Augmented Generation

    [https://arxiv.org/abs/2611.37839](https://arxiv.org/abs/2611.37839)

    研究发现，在检索增强生成中，仅需单次文档评估即可获得评估带来的全部收益，而重复判断、额外角色和答案投票只会增加LLM调用成本，无法带来可靠的进一步提升。

    

    检索增强生成（RAG）只向大语言模型（LLM）提供少量检索到的文档，因此过时或误导性的段落可能会挤占有用证据的位置。文档评估会在生成之前对候选文档进行打分，而近期的系统会花费额外的LLM调用进行重复判断或引入专门的评估者角色。然而，对于检索器和答案生成器固定的系统来说，这些额外工作到底需要多少尚不清楚。为了回答这个问题，我们在一个匹配协议下比较了各种评估方案，该协议固定了问题、候选池、答案生成器和上下文预算。在冲突性、实体歧义和开放域问答任务上，使用五个开源权重的LLM进行实验，我们发现单次评估（例如对每个文档进行一次相关性判断）即可捕获评估的全部收益，而重复判断、额外角色和答案投票只会成倍增加调用次数，却无法带来可靠的进一步收益。收益主要来自于……

    arXiv:2611.37839v1 Announce Type: new  Abstract: Retrieval-augmented generation gives a large language model (LLM) only a few retrieved documents, so outdated or misleading passages can displace useful evidence. Document assessment scores the candidates before generation, and recent systems spend extra LLM calls on repeated judgments or specialized assessor roles. However, it is unclear how much of this work a system with a fixed retriever and answer generator needs. To answer this question, we compare assessment recipes under a matched protocol that fixes the questions, candidate pools, answer generator, and context budget. Across conflicting, entity-ambiguous, and open-domain question answering with five open-weight LLMs, we find that a single assessment pass, such as one relevance judgment for each document, captures the gain of assessment, whereas repeated judgments, extra roles, and answer voting multiply the calls without a reliable further gain. The gain comes chiefly from which
    
[^8]: GeoGroup：面向大语言模型压缩的可扩展几何保持字典共享

    GeoGroup: Scalable Geometry-Preserving Dictionary Sharing for LLM Compression

    [https://arxiv.org/abs/2611.37838](https://arxiv.org/abs/2611.37838)

    GeoGroup是一种无需训练的LLM压缩框架，通过在任意大小的投影组间共享稀疏字典，并利用无矩阵预条件共轭梯度求解器保持各投影的激活几何结构，实现了可扩展的跨层字典共享，同时避免池化统计掩盖输入差异。

    

    跨层冗余为压缩大语言模型提供了强大的机会，但在多个投影之间共享表示时，必须考虑它们各自接收到的不同输入。现有方法要么使用池化的输入统计量来拟合所有成员，从而掩盖了这些差异；要么保留各投影特定的统计量，却将共享限制在成对投影之间。我们提出了GeoGroup，这是一个无需训练的框架，能够在任意大小的投影组之间共享稀疏字典，并通过无矩阵预条件共轭梯度求解器保持每个投影的激活几何结构。更广泛的共享将字典的成本分摊到更多投影上，从而释放存储空间用于更丰富的稀疏系数。针对分组、存储分配和预条件的消融实验表明，采用Jacobi预条件的连续分组是一种有效的低成本默认方案，而池化预条件则以更高成本提供更高的精度。在40%名义压缩率下……（原文截断）

    arXiv:2611.37838v1 Announce Type: new  Abstract: Cross-layer redundancy offers a powerful opportunity to compress large language models, but sharing a representation across projections must account for the different inputs they receive. Existing approaches either fit all members using pooled input statistics, obscuring these differences, or retain projection-specific statistics while restricting sharing to pairs. We introduce GeoGroup, a training-free framework that shares sparse dictionaries across groups of arbitrary size and preserves each projection's activation geometry through a matrix-free preconditioned conjugate-gradient solver. Broader sharing spreads the cost of a dictionary across more projections, freeing storage for richer sparse coefficients. Ablations of grouping, storage allocation, and preconditioning identify consecutive grouping with Jacobi as an effective low-cost default, while pooled preconditioning offers further accuracy at higher cost. At 40\% nominal compress
    
[^9]: 解释引导蒸馏实现与人类对齐的LLM评判者

    Explanation-Guided Distillation for Human-Aligned LLM-Judges

    [https://arxiv.org/abs/2611.37828](https://arxiv.org/abs/2611.37828)

    提出Exp-Eval框架，通过将强大LLM评判者的结构化解释蒸馏到轻量级模型中，结合评分模块与基于RLHF训练的解释模块，实现更可靠的人类对齐自动评估。

    

    大型语言模型（LLM）正被越来越多地用作旨在模拟人类判断的自动化评估器，然而要可靠地匹配人类评分仍然是一个挑战。基于提示词的LLM评判者通常缺乏任务特定的监督信号，而专门的奖励模型则容易过拟合。我们提出了Exp-Eval，这是一个结合两种方法优势的框架，它将强大LLM评判者产生的结构化、基于评分标准的解释蒸馏到基于任务特定监督数据训练的轻量级模型中。该系统将评估过程分解为两个组件：一个预测人类评分的评分模块，以及一个生成结构化证据以支持这些预测的解释模块。为了提升解释的实用性并鼓励对解释空间的探索，Exp-Eval为解释模块引入了一种基于RLHF的训练流程。该解释模块首先在教师生成的解释上进行微调，然后重新……

    arXiv:2611.37828v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used as automated evaluators designed to emulate human judgment, yet reliably matching human ratings remains a challenge. Prompted LLM judges often lack task-specific supervision, while specialized reward models are prone to overfitting. We propose Exp-Eval, a framework that combines the strengths of both approaches by distilling structured, criterion-level explanations from a strong LLM judge into lightweight models trained on task-specific supervised data. The system decomposes evaluation into two components: a rating module that predicts human scores and an explainer module that generates structured evidence to support those predictions. To promote the usefulness of the explanations and encourage exploration of the explanation space, Exp-Eval introduces an RLHF-based training procedure for the explainer module. The explainer is first fine-tuned on teacher-generated explanations and then re
    
[^10]: 校正循环Transformer中的潜在动力学

    Rectifying Latent Dynamics inside Looped Transformers

    [https://arxiv.org/abs/2611.37814](https://arxiv.org/abs/2611.37814)

    本文提出了一种显式调节潜在动力学的方法RLD，通过递归深度调制器和潜在残差校正器等组件，解决循环Transformer因“过度思考”导致性能随迭代次数先升后降的问题。

    

    循环Transformer在隐藏空间中迭代地精炼token表示，为潜在推理提供了一种有前景的方法。然而，循环Transformer的测试时扩展能力受到“过度思考”问题的限制：性能随着循环迭代次数的增长先达到峰值然后下降。我们分析了潜在动力学，并识别出该现象的两个潜在原因：1）第一次循环中过大的更新直接将token带入错误的空间；2）持续且随机的后期漂移将token从正确推向错误。为了解决这些问题，我们提出了校正潜在动力学，这是一种由三个组件构成的显式调节方法：1）递归深度调制器，注入递归深度信号并根据token难度和循环迭代动态控制更新幅度；2）潜在残差校正器，捕捉不断演变的更新方向并校正失真的轨迹……

    arXiv:2611.37814v1 Announce Type: new  Abstract: Looped transformers iteratively refine token representations in the hidden space, providing a promising way for latent reasoning. However, the test-time scaling of looped transformers is limited by the overthinking issue: the performance first peaks and then drops with the growth of loop iterations. We analyse the latent dynamics and identify two potential causes for this phenomenon: 1) an excessively large update in the first loop directly leads tokens into the wrong space; 2) the persistent and stochastic late-stage drift pushes the tokens from right to wrong. To address these issues, we propose Rectifying Latent Dynamics (RLD), an explicit regulation approach comprising three components: 1) Recurrent Depth Modulator to inject recurrence depth signal and dynamically control the update magnitude according to token difficulty and loop iteration; 2) Latent Residual Rectifier to capture evolving update directions and rectify distorted trac
    
[^11]: 标签、来源与路径：语言模型中的呈现敏感性与建议遵循

    Labels, Sources and Routes: Presentation Sensitivity and Advice Following in Language Models

    [https://arxiv.org/abs/2611.37772](https://arxiv.org/abs/2611.37772)

    本研究通过在59个模型版本上大规模收集38万余条响应，系统识别并量化了语言模型决策中的十类呈现敏感性偏差，揭示模型的选择深受标签、顺序、来源等呈现方式的影响，而非仅仅取决于内容本身。

    

    智能的一个标志是即使相同证据以不同形式呈现时，仍能做出可靠决策的能力。语言模型智能体能否始终做到这一点？我们在59个模型版本上收集了381,258条响应和导航片段，以研究十种操作性偏差，即结构性、位置性、数字性、序数性、统计性、信息性、逻辑性、语义性、认知性和自我指涉性偏差。我们从任何选项都可接受的选择和排序任务开始研究：标签在多大程度上仍然影响结果？在1,053项符合条件的测试中，有743项出现了选择不均的情况，其中包括363项使用任意标识符的测试中的199项、309项使用有序标签的测试中的245项，以及381项使用常见词汇的测试中的299项。在711次比较中，有265次第一个选项获得的选择多于预期。当被要求从1到10中随机选取一个整数时，43个版本中有38个最常返回7。为了观察个体答案是否会随呈现方式改变，我们在60个公开推理问题上测试了41个版本。

    arXiv:2611.37772v1 Announce Type: new  Abstract: A hallmark of intelligence is the ability to make reliable decisions even when the same evidence takes a different form. Can language-model agents do this consistently? Across 59 model versions, we collected 381,258 responses and navigation episodes to study ten operational biases, namely structural, positional, numerical, ordinal, statistical, informational, logical, semantic, cognitive, and self-referential. We began with choices and rankings for which any option was acceptable. How often did the label still matter? Choices were uneven in 743 of 1,053 eligible tests, including 199/363 with arbitrary identifiers, 245/309 with ordered labels, and 299/381 with familiar words. The first option drew more choices than expected in 265 of 711 comparisons. Asked for a random integer from 1 to 10, 38 of 43 versions returned 7 most often. To see whether individual answers changed, we tested 41 versions on 60 public reasoning questions. GPT-4o sco
    
[^12]: 以证据检验谱系图：精确优化、证据图谱与贝迪尔之问

    Testing stemmata against the evidence: Exact optimisation, evidence maps and B\'edier's question

    [https://arxiv.org/abs/2611.37754](https://arxiv.org/abs/2611.37754)

    该研究将抄本谱系图重建形式化为最大权独立集问题，通过精确优化生成谱系树并附带证据图谱，直观展示每个分支被读法支持或质疑的程度，从而回应了贝迪尔关于谱系图可靠性的百年之问。

    

    批判性校勘本依赖于谱系图，即文本各抄本的家族树，其可靠性自贝迪尔（1928）以来一直备受质疑。抄本谱系图中哪些分支是由文本读法所确立的，哪些又需要进一步的编辑判断？我们将谱系图重建表述为一个最大权独立集问题：共享读法提出候选的抄本家族，并按其支持度加权，精确优化则选出权重最大且相互兼容的集合，其中还包括可由残缺抄本共同补全的家族。其结果是一棵谱系树，并附带一份证据图谱，标明支持或质疑每个分支的读法以及该分支在重采样下的稳定性。在一个历史已知的人工文本传统上，精确最优解的表现与领先的重建方法相当。对于《阿雷佐的多纳图斯受难记》，证据图谱审核了编者的谱系图：其大部分家族均有确凿证据支持，少数家族仅依赖寥寥数个读法，而……（摘要截断）

    arXiv:2611.37754v1 Announce Type: cross  Abstract: Critical editions rest on stemmata, the family trees of a text's manuscripts, whose reliability has been doubted since B\'edier (1928). Which branches of a manuscript stemma are established by the readings, and which require further editorial judgement? We formulate stemma reconstruction as a maximum-weight independent set: shared readings propose manuscript families, weighted by their support, and exact optimisation selects the heaviest compatible set, including jointly completable families from fragmentary witnesses. The result is a tree with an evidence map identifying the readings supporting and challenging each branch and its stability under resampling. On an artificial tradition of known history, exact optima perform comparably to leading reconstruction methods. For the passion of Donatus of Arezzo, the evidence map audits the editor's stemma: most of his families are firmly attested, a few rest on a handful of readings, and the 
    
[^13]: HistXLS：历史文献的跨语言文本摘要

    HistXLS: Cross-Lingual Text Summarization of Historical Documents

    [https://arxiv.org/abs/2611.37746](https://arxiv.org/abs/2611.37746)

    该研究探索利用大型语言模型（通过少样本提示、模块化流水线和参数高效微调）为中世纪拉丁宪章自动生成符合古文书学规则的标准化德语单句摘要，并提出了融合14项指标与LLM裁判的综合评估框架。

    

    arXiv:2611.37746v1 公告类型：cross 摘要：由皇帝腓特烈二世（1194–1250）颁布的约2,600份中世纪拉丁宪章的编纂工作需要“Kopfregesten”——遵循严格古文书学规则的标准化单句德语摘要。手工撰写这些摘要需要资深拉丁语学者，并且是该长达数十年项目中的主要瓶颈。我们研究了大型语言模型（LLM）在这一低资源跨语言摘要任务中的潜力，比较了少样本提示、模块化翻译/摘要流水线，以及在参数规模从0.3B到72B的编码器-解码器与仅解码器架构上进行参数高效的端到端微调。为了评估超越标准NLP指标的质量，我们开发了一个评估框架，将五个等权重类别中的14项指标聚合为[0,1]区间内的综合评分，并使用LLM作为裁判来验证表面指标所遗漏的古文书学规则。一个经过微调的Qwen2.5-7……

    arXiv:2611.37746v1 Announce Type: cross  Abstract: An edition of approximately 2,600 medieval Latin charters issued by Emperor Frederick~II (1194--1250) requires \emph{Kopfregesten}---standardized single-sentence German summaries following strict diplomatic rules. Writing them manually demands senior Latin scholars and remains a major bottleneck in the multi-decade project. We investigate the potential of large language models (LLMs) for this low-resource cross-lingual summarization task, comparing few-shot prompting, modular translation/summarization pipelines, and parameter-efficient end-to-end finetuning across encoder--decoder and decoder-only architectures ranging from 0.3B to 72B parameters. To assess quality beyond standard NLP metrics, we develop an evaluation framework that aggregates 14 metrics across five equally weighted categories into a composite score in $[0,1]$, using an LLM-as-a-Judge to verify the diplomatic rules that surface-level metrics miss. A finetuned Qwen2.5-7
    
[^14]: SeenRef：参考文本的选择如何扭曲少样本风格适配评分

    SeenRef: How Reference Choice Distorts Few-Shot Style-Adaptation Scores

    [https://arxiv.org/abs/2611.37741](https://arxiv.org/abs/2611.37741)

    本文揭示少样本风格适配的评估分数会因参考文本的选择而失真——用适配器训练时见过的文本作为参考会虚增其输出与目标作者的接近度，且这种膨胀无法仅用记忆效应解释，早停等简单补救措施也难以消除。

    

    少样本风格适配的评估方式是询问作者身份验证器：系统的输出与目标作者的参考文本有多接近，并将该分数解读为与该作者的接近程度。我们证明该分数取决于哪些文本被用作参考：当参考文本是系统自己的示例时（如我们所考察的三种协议中那样），它并不能可靠地衡量与作者的接近程度。在一个作者本人文本已知的韩语和英语基准上，使用适配器训练时见过的文本作为参考，会使适配器的输出比使用未见过的参考时更接近作者，在LUAR指标上甚至会高于作者本人。仅凭记忆效应无法解释这一现象：一个在1.7%的情况下复现其训练文本的适配器，与一个在95.5%的情况下复现训练文本的适配器，其估计的分数膨胀程度相同；并且在遮蔽共享文本片段后，这种膨胀仍然存在，只是有所减弱。两种简单的补救措施都不足以解决问题。早停会使默认适配器的膨胀无法被检测……（原文在此截断）

    arXiv:2611.37741v1 Announce Type: new  Abstract: Few-shot style adaptation is evaluated by asking an authorship verifier how close a system's output is to reference texts by the target author, and the score is read as closeness to that author. We show that the score depends on which texts serve as the reference: when they are the system's own examples, as in the three protocols we read, it is not a reliable measure of closeness to the author. On a Korean and English benchmark where the author's own text is known, a reference that the adapter was trained on places its output closer to the author than unseen references do, and on LUAR above the author. Memorisation alone does not explain this: an adapter that reproduces its training texts in 1.7% of cases has the same estimated inflation as one that does so in 95.5%, and the inflation persists, somewhat reduced, when shared spans are masked. Two simple remedies fall short. Early stopping makes the inflation of the default adapter undetec
    
[^15]: 相同的修改，不同的含义：对LLM改写中认知漂移的配对审计

    Same Change, Different Meaning: A Paired Audit of Epistemic Drift in LLM Rewrites

    [https://arxiv.org/abs/2611.37726](https://arxiv.org/abs/2611.37726)

    该论文提出Semantic Audit配对审计方法，发现LLM对文本的改写会使评判模型对同一处语义修改给出不同判定（错误批准率上升23.3–60.0个百分点），而附加简短的承诺清单可将该差距降低24.0–76.0个百分点。

    

    语言模型被广泛用于润色科学写作中的语法和风格，但改写可能会引入细微的语义错误。我们提出了Semantic Audit（语义审计），一种意义保持检查的配对测试方法，用以回答以下问题：当周围的文本被改写时，评判模型是否会对同一个语义修改给出相同的判定？在从早期研究中留出的80个源主题上，我们植入一处涉及模态、频率或精确度的修改，并在更广泛的改写中逐字保留其完整句子。四个模型端点分别对裸编辑、更广泛的改写，以及附带简短承诺清单的相同改写进行评判。我们的审计揭示了保留段落整体信息与保留其具体承诺之间的差距。在四个评判模型中，改写在完整配对上将错误批准率提高了23.3至60.0个百分点。承诺清单将其降低了24.0至76.0个百分点。八项完整配对检验均达到Holm校正后p < .001的显著性水平。

    arXiv:2611.37726v1 Announce Type: new  Abstract: Language models are widely used to polish grammar and style in scientific writing, but rewriting can introduce subtle semantic errors. We introduce Semantic Audit, a paired test of meaning-preservation checks, to answer the question: does a judge model give the same verdict on a single semantic edit when the surrounding prose is rewritten? On 80 source topics held out from an earlier study, we plant one change in modality, frequency, or precision and retain its full sentence verbatim in a broader rewrite. Four model endpoints judge the bare edit, the broader rewrite, and the same rewrite with a short commitment checklist. Our audit exposes a gap between preserving a passage's overall message and preserving its commitments. Across four judges, rewriting increased false approval by 23.3 - 60.0 percentage points on complete pairs. The checklist reduced it by 24.0 - 76.0 points. The eight complete-pair tests all had Holm-adjusted p < .001, a
    
[^16]: LLM能像律师一样推理吗？评测大语言模型将案件事实映射到适用法律规则构成要件的能力

    Can an LLM Reason Like a Lawyer? Benchmarking the ability of LLMs to map the facts of a case to the elements of the applicable legal rule

    [https://arxiv.org/abs/2611.37706](https://arxiv.org/abs/2611.37706)

    该论文提出了首个法律推理基准LegalReasoningBench，基于375份欧洲人权法院判决，测试大语言模型将案件事实映射到法条构成要件的法律三段论推理能力，从评估结论正确与否转向评估推理过程是否正确。

    

    法律判决预测近年来取得了长足进展，然而现有工作评估的是模型是否得出正确结论，而非其推理过程是否正确。法律决策的核心在于将案件事实映射到适用法律条款的构成要件上，而此前的基准测试恰恰忽略了这一步骤。我们提出了LegalReasoningBench，这是首个从将案件事实映射到法条构成要件的角度测试法律三段论推理的基准。该基准建立在375份欧洲人权法院（ECtHR）关于《欧洲人权公约》第11条集会自由的判决之上。我们利用了法院通常将判决分为报告案件事实的阶段和有选择性地运用这些事实进行论证的评估阶段这一惯例。我们将（经预处理的）事实清单提供给10个下游大语言模型，并对其论证进行评估。该流程通过三项实验进行了验证。

    arXiv:2611.37706v1 Announce Type: cross  Abstract: Legal judgment prediction has made substantial progress in recent years, yet existing work evaluates whether models reach correct conclusions rather than whether they reason correctly. The core of legal decision-making is the mapping of case facts to the elements of an applicable legal provision, a step that prior benchmarks neglect. We introduce LegalReasoningBench, the first benchmark that tests legal syllogism from the perspective of mapping facts of a case to the elements of doctrine. Our benchmark is built on 375 judgments of the European Court of Human Rights (ECtHR) discussing Art. 11 ECHR on freedom of assembly. We exploit that the court routinely splits the decision in a stage reporting the facts of the case, and an evaluation stage in which it uses these facts selectively for justification. We give the (preprocessed) list of facts to 10 downstream LLMs and evaluate their justifications. The pipeline is validated by three expe
    
[^17]: REE-BoN：通过深度方向的检索-重排实现高效的最佳N选一评分

    REE-BoN: Efficient Best-of-N Scoring via Depth-wise Retrieve-Rerank

    [https://arxiv.org/abs/2611.37705](https://arxiv.org/abs/2611.37705)

    该论文提出REE-BoN，一种沿奖励模型深度方向的“检索-重排”流水线，让浅层低成本过滤候选、深层精细重排短名单，从而在保持选择质量的同时大幅降低Best-of-N评分的计算成本。

    

    最佳N选一选择需要使用奖励模型对N个候选答案进行评分，这需要N次完整的前向传播。鉴于已知Transformer的中间层携带丰富的与任务相关的信息，我们提出一个问题：奖励模型的早期层能否在投入全深度评估之前先过滤候选。我们提出REE-BoN，一个沿奖励模型深度轴构建的“检索-重排”流水线：浅层以低成本缩小候选集，深层则对入围的短名单进行精细判别。为了使早期层成为可靠的过滤器，我们在冻结的骨干网络上以边际加权的多响应Bradley-Terry损失训练轻量级退出头。我们在一个小型校准集上联合优化哪些层参与过滤以及每层保留多少候选，同时提供一种零校准的替代方案。在所有20个配置共享同一默认设置的情况下——涵盖五个奖励模型、两个偏好数据集和两个策略——该流水线削减了奖励模型评分的成本……（原文摘要截断）

    arXiv:2611.37705v1 Announce Type: cross  Abstract: Best-of-N selection scores N candidates with a reward model, requiring N full forward passes. Since intermediate transformer layers are known to carry rich task-relevant information, we ask whether early layers of a reward model can filter candidates before committing to full-depth evaluation. We propose REE-BoN, a "retrieve-rerank" pipeline along the depth axis of a reward model: shallow layers cheaply narrow the candidate set, and deeper layers discriminate among the shortlist. To make early layers reliable filters, we train lightweight exit heads on a frozen backbone with a margin-weighted multi-response Bradley-Terry loss. We jointly optimize which layers filter and how many candidates each keeps on a small calibration set, but also provide a zero-calibration alternative. With a default setting shared by all 20 configurations, spanning five reward models, two preference datasets and two policies, the pipeline cuts reward-model scor
    
[^18]: 研究自发话语特征对按说话人自动语音识别性能的影响

    Investigating the effect of spontaneous speech features on by-speaker automatic speech recognition performance

    [https://arxiv.org/abs/2611.37690](https://arxiv.org/abs/2611.37690)

    该研究通过分析十三名非标准英式英语说话人自发话语中的不流畅和发音不精确特征，揭示了语音特征之间的复杂交互作用对按说话人ASR性能差异的影响，表明结合语音和说话人相关因素能够更好地理解ASR转录错误。

    

    人们越来越有兴趣使用自动语音识别（ASR）系统来生成真实生活中口语互动的转录文本。与预先计划的语音相比，ASR系统在处理自发话语时的表现一贯较差。本研究使用一个包含十三名说非标准英式英语变体的成年男性的数据集，对按说话人的ASR性能进行了语言学评估，通过分析话语不流畅和发音不精确现象来更好地理解ASR的转录错误。我们在整个数据集中观察到说话人之间的性能变异性，以及能够解释边缘性能的语音特征之间的复杂交互作用。这项工作表明，通过考虑语音和说话人相关的因素，可以更好地理解ASR的性能。

    arXiv:2611.37690v1 Announce Type: cross  Abstract: There is growing interest in using automatic speech recognition (ASR) systems to produce transcripts of real-life spoken interactions. ASR systems consistently perform less well with spontaneous speech compared with planned speech. Using a dataset of thirteen adult males of non-standard varieties of British English, we provide a linguistic evaluation of by-speaker ASR performance, analysing disfluency and articulatory imprecision to better understand ASR transcription errors. We observe between-speaker variability across the dataset and a complex interaction of speech features that can explain peripheral performance. The work demonstrates that ASR performance can be better understood by accounting for speech- and speaker-related factors.
    
[^19]: SkillACE：基于自适应错误分类法的细粒度智能体技能演化

    SkillACE: Fine-Grained Agent Skill Evolution via an Adaptive Error Taxonomy

    [https://arxiv.org/abs/2611.37670](https://arxiv.org/abs/2611.37670)

    该论文提出SkillACE，通过从执行失败中归纳自适应错误分类法，并将每个错误类别与仅用该类失败进行修订的细粒度技能配对，解决了共享技能修订中不相关错误混杂与相互干扰的问题。

    

    技能自我演化使大语言模型（LLM）智能体能够在不更新参数的情况下，从执行经验中积累可复用的程序性知识。现有方法要么将这些经验整合到单一的共享技能中，要么维护一个技能库，其中每个技能根据调用它的任务的反馈进行修订。然而，共享同一技能的任务往往因不同原因而失败，因此每次修订都会混杂不相关的错误，而修正某个错误的规则也会干扰其他任务。我们认为错误类别是组织和修订技能的自然单位，因为共享同一错误的失败需要相同的修正。由于这些错误因环境而异且仅在执行过程中才会显现，我们提出了SkillACE，它从观察到的失败中归纳出一个自适应的错误分类法，并将每个类别与一个仅使用该类别失败进行修订的细粒度技能配对。由于这种配对持续存在于……

    arXiv:2611.37670v1 Announce Type: new  Abstract: Skill self-evolution enables large language model (LLM) agents to accumulate reusable procedural knowledge from execution experience without updating parameters. Existing methods either consolidate this experience into a single shared Skill or maintain a library of Skills, each revised with feedback from the tasks that invoke it. Tasks sharing a Skill, however, often fail for different reasons, so each revision mixes unrelated errors and a rule that fixes one error interferes with other tasks. We argue that error categories are the natural unit for organizing and revising Skills, because failures that share an error call for the same correction. Since these errors vary across environments and only surface during execution, we propose SkillACE, which induces an adaptive error taxonomy from observed failures and pairs each category with one fine-grained Skill revised only with that category's failures. Because this pairing persists through
    
[^20]: Jev与领先重排序模型的对比可复现性研究

    A Comparative Reproducibility Study of Jev and Leading Reranking Models

    [https://arxiv.org/abs/2611.37664](https://arxiv.org/abs/2611.37664)

    这项大规模可复现性研究表明，新型非生成式决策模型Jev的逐点分级模式在14个多样化数据集上以高达28倍的速度优势实现了与GPT-4o-mini相当的重排序效果。

    

    大语言模型在零样本文档重排序任务中达到了最先进的效果，但其对自回归文本生成的依赖使其在生产搜索环境中速度极慢且成本高昂。非生成式决策模型无需生成文本，即可在固定答案空间上返回校准后的概率，为这一问题提供了一种有前景的替代方案。在这项大规模可复现性研究中，我们在14个多样化数据集上，将新型决策模型Jev与成熟的神经重排序器和生成式大语言模型进行基准对比，这些数据集涵盖了网页段落搜索（TREC DL）、领域特定检索（BEIR）以及推理密集型检索（BRIGHT）。我们复现了既有的相关性评估范式（逐点二元评估、逐点分级评估和基于列表的选择），并将其映射到Jev的类型化原语上。我们发现，Jev的逐点分级模式（Score）实现了与GPT-4o-mini相当的效果，同时速度提升高达28倍（原文在此处截断）。

    arXiv:2611.37664v1 Announce Type: cross  Abstract: Large Language Models achieve state-of-the-art effectiveness in zero-shot document reranking, but their reliance on autoregressive text generation makes them prohibitively slow and expensive for production search environments. Non-generative decision models, which return calibrated probabilities over fixed answer spaces without generating text, offer a promising alternative. In this large-scale reproducibility study, we benchmark Jev, a novel decision model, against established neural rerankers and generative LLMs across 14 diverse datasets spanning web passage search (TREC DL), domain-specific retrieval (BEIR), and reasoning-intensive retrieval (BRIGHT). We reproduce established relevance evaluation paradigms (pointwise binary, pointwise graded, and list-based selection) and map them to Jev's typed primitives. We find that Jev's pointwise graded mode (Score) achieves effectiveness comparable to GPT-4o-mini while delivering up to a 28$
    
[^21]: 自发推理会重新排序语言模型从思维链中获得的收益

    Spontaneous reasoning reorders language models' gains from chain-of-thought

    [https://arxiv.org/abs/2611.37660](https://arxiv.org/abs/2611.37660)

    该论文发现许多模型即使被要求只给答案也会自发写出推理过程，改用强制截断的“被迫回答”作为基线后，思维链收益被大幅重估（最强模型从2.7分升至16.0分），并使约五分之一模型对的收益排序发生反转。

    

    思维链提示要求语言模型在给出答案之前先以书面形式进行推理，其收益是相对于“直接回答”来衡量的，即只要求模型给出答案本身。然而，在20项已发表的对比中，有16项并未阻止模型自行写出推理过程。许多模型确实会这样做：即便被要求不展示解题过程，29个开源权重模型中仍有三分之一的情况给出了冗长回答。我们将这种“被请求的回答”与“被强制的回答”进行了比较——后者由我们替模型起头，并在几个词之后截断。36个模型中最准确的一个（关闭推理功能的商业模型）相对于其被请求的回答，从思维链中获得了2.7分的提升；而相对于其被强制的回答，则获得了16.0分的提升。若改用被强制的回答而非被请求的回答来衡量收益，大约每五对模型中就有一对会反转哪个模型获益更多，这缩小了更强模型所测得的领先优势，并反转了五样本提示在算术任务上所测得的效果。旗舰模……

    arXiv:2611.37660v1 Announce Type: new  Abstract: Chain-of-thought prompting asks a language model to reason in writing before answering. Its benefit is measured against a direct answer, for which the model is asked for the answer alone. In 16 of 20 published comparisons, nothing stopped the model from writing out its reasoning anyway. Many models do: told to show no working, 29 open-weight models answered at length a third of the time. We compared this requested answer with a forced one, which we began for the model and cut short after a few words. The most accurate of 36 models, a commercial model with reasoning off, gained 2.7 points from chain-of-thought against its requested answers and 16.0 against its forced ones. Measuring gains against the forced answer instead of the requested one reversed which of two models gained more in about one pair in five, shrank the measured advantage of stronger models and reversed the measured effect of five-shot prompting in arithmetic. Flagship mo
    
[^22]: 明确你的角色，把握你的发言时机：基于社会关系的多方对话智能体

    Know Your Role, Take Your Turn: Socially Grounded Multi-Party Dialogue Agents

    [https://arxiv.org/abs/2611.37659](https://arxiv.org/abs/2611.37659)

    该研究通过受话人识别、发言时机判断和回应生成的三阶段诊断框架发现，在提示中加入社会关系信息能持续提升大语言模型在多方对话中的受话人识别能力，对涉及角色身份的情形益处尤为显著。

    

    随着智能助手日益深入人们的日常生活，未来的AI智能体必须能够自然地参与动态的多方对话。这需要理解社会角色、识别话语的针对对象、决定何时发言以及做出恰当的回应。在本研究中，我们通过一个由受话人识别、发言时机判断和回应生成组成的三阶段诊断框架，研究社会关系信息如何塑造这些能力。我们在MPDD数据集和Bazinga!重构的英文子集上，在三个层级的社社会信息（无、位置性、关系性）下评估了四个大语言模型。我们还按受话人提及类型进一步分析结果，以确定社会线索在何时能提供最大益处。结果表明，关系感知提示在中文多方对话中持续提升受话人识别性能，对涉及角色（身份）的情形尤其具有明显益处。

    arXiv:2611.37659v1 Announce Type: cross  Abstract: As intelligent assistants become more deeply embedded in everyday life, future AI agents must participate naturally in dynamic multi-party conversations. Doing so requires understanding social roles, recognizing whom an utterance targets, deciding when to speak, and responding appropriately. In this work, we investigate how social relationship information shapes these capabilities through a three-stage diagnostic framework consisting of addressee recognition, turn-taking judgement, and response generation. We evaluate four LLMs on MPDD and a reconstructed English subset of Bazinga! across three levels of social information: none, positional, and relational. We additionally examine results by addressee mention type to determine when social cues provide the greatest benefit. Results show that relationship-aware prompting consistently improves addressee recognition in Chinese multi-party dialogue, with particularly clear benefits for role
    
[^23]: ProCAP：面向长程智能体强化学习的信用分配分解

    ProCAP: Decomposing Credit Assignment for Long-Horizon Agentic Reinforcement Learning

    [https://arxiv.org/abs/2611.37624](https://arxiv.org/abs/2611.37624)

    ProCAP提出了一种过程奖励框架，将长程智能体强化学习中的轮次级信用分配分解为基于人类绩效多维模型的行为评估（合规性、适应性、进展性）与基于规则的原则性归因，克服了GRPO回合级优势信号粗粒度传播以及单一轮次评分无法区分“推进子目标”与“违反任务约束”的问题。

    

    长程语言模型智能体必须协调数十个局部决策，以达成单一的延迟结果。尽管近期的事实标准方法——组相对策略优化（GRPO）——避免了学习一个价值评估器（critic），但它将一个回合级的优势统一地广播到每一轮决策中，从而掩盖了哪些动作对轨迹起到了帮助或损害作用。现有的轮次级过程奖励提供了更细粒度的监督，然而将每一轮简化为单一分数或标签的做法模糊了一个根本性的区别：一个动作可能在推进子目标的同时违反了核心任务要求。为解决这一矛盾，我们提出了ProCAP，这是一个过程奖励框架，它将轮次级信用分配分解为多维行为评估与基于规则的原则性归因。借鉴人类工作绩效的多维模型，ProCAP评估对任务约束的合规性、对可用信息的适应性，以及在当前状态基础上的进展性……

    arXiv:2611.37624v1 Announce Type: new  Abstract: Long-horizon language-model agents must coordinate dozens of local decisions toward a single delayed outcome. While the recent de facto method, Group Relative Policy Optimization (GRPO), avoids a learned critic, it broadcasts one episode-level advantage uniformly across every turn, obscuring which actions helped or harmed the trajectory. Existing turn-level process rewards offer finer supervision, yet reducing each turn to a single score or label blurs a fundamental distinction: an action can advance a subgoal while simultaneously violating core task requirements. To resolve this tension, we introduce ProCAP, a process reward framework that decomposes turn-level credit assignment into multidimensional behavioral assessment and principled, rule-based attribution. Drawing on multidimensional models of human work performance, ProCAP evaluates Compliance with task constraints, Adaptation to available information, and Progress beyond the curr
    
[^24]: 对科学进步至关重要的模型生命周期依赖性

    Critical Model Lifecycle Dependency for Scientific Progress

    [https://arxiv.org/abs/2611.37612](https://arxiv.org/abs/2611.37612)

    该研究对74,029篇ACL Anthology论文进行了大规模审计，揭示NLP研究严重依赖少数公司的闭源大模型——自ChatGPT发布以来近半数论文使用闭源模型，其中71.6%引用的模型版本已被弃用、三分之一已停止服务，导致大量实验无法复现，科学记录面临系统性风险。

    

    大型语言模型（LLMs）已成为整个NLP研究周期中的核心工具，然而最强大的模型由少数几家公司构建，并且可以随时被修改或撤回。本文对这种依赖性进行了实证审计，涵盖了74,029篇已发表的ACL Anthology论文（2018-2026年），提取了每篇论文所使用的所有模型，以及作者的所属机构和国家。我们的研究结果表明，自ChatGPT发布以来，近一半的论文使用来自OpenAI、Google或Anthropic的闭源模型，其中OpenAI的模型出现在其中95%的论文中。这些工具已经在消失。在使用闭源模型的论文中，71.6%使用至少一个此后已被弃用的模型版本，三分之一的论文使用的模型已经停止服务，因此这些实验无法再通过任何官方接口重新执行。由于缺乏报告模型使用情况的标准协议，只有14%的闭源模型提及包含确切的（版本信息）。

    arXiv:2611.37612v1 Announce Type: cross  Abstract: Large language models (LLMs) have become central instruments throughout the NLP research cycle, yet the most capable are built by a few companies and can be modified or withdrawn at any time. In this paper, we audit this dependence empirically across 74,029 published ACL Anthology papers (2018--2026), extracting every model each paper uses, together with the authors' affiliations and countries. Our results show that, since ChatGPT's release, nearly half of all papers run a closed model from OpenAI, Google, or Anthropic, with OpenAI models appearing in 95% of them. These instruments are already disappearing. Among closed model papers, 71.6% use at least one model version that has since been deprecated, and a third use one that has already been shut down, so their experiments can no longer be re-executed through any official interface. With no standard protocol for reporting model usage, only 14% of closed model mentions include an exact
    
[^25]: 个性化普通话构音障碍语音识别中的患者特异性残差错误建模：分布保真度与纠错诊断

    Patient-Specific Residual-Error Modeling in Personalized Mandarin Dysarthric ASR: Distributional Fidelity and Correction Diagnostics

    [https://arxiv.org/abs/2611.37554](https://arxiv.org/abs/2611.37554)

    该论文提出从参考-假设对齐中估计患者特异性的残差错误分布并据此生成合成受损文本，实验表明在八名患者中的七名上，患者特异性建模比排除目标患者的人群模型更能忠实再现适应后的错误分布，证明构音障碍ASR适应后的残余错误保留了可用于合成数据生成的患者特异性结构。

    

    个性化自动语音识别（ASR）可以减少构音障碍语音中的错误，但适应后仍然存在的替换、删除和插入错误可能因患者而异。近期研究已将合成数据用于ASR个性化，但主要关注其能否提升识别效果；其能否再现目标患者适应后的错误分布仍不清楚。我们从参考-假设对齐中估计患者特异性的残差错误分布，并利用其生成受损文本。在干净文本、编辑数量与位置、随机化以及生成预算均匹配的条件下，我们使用残差错误分布保真度（即生成错误分布与观测错误分布之间的一致性）来比较患者特异性模型与排除目标患者的人群模型。患者特异性生成在八名患者中的七名上更好地匹配了观测到的错误，表明适应后的错误保留了患者特异性结构，可用于合成数据生成。

    arXiv:2611.37554v1 Announce Type: new  Abstract: Personalized ASR can reduce errors in dysarthric speech, yet the substitutions, deletions, and insertions that remain after adaptation may still vary across patients. Recent studies have used synthetic data for ASR personalization, but mainly ask whether it improves recognition; whether it reproduces a target patient's post-adaptation error distribution remains unclear. We estimate patient-specific residual-error distributions from reference-hypothesis alignments and use them to generate corrupted text. With clean text, edit counts and locations, randomization, and generation budgets matched, we compare patient-specific and target-excluded population models using residual-error distribution fidelity (the agreement between generated and observed error distributions). Patient-specific generation better matched observed errors for seven of eight patients, showing that post-adaptation errors retain patient-specific structure useful for synth
    
[^26]: SnowballCost：超长响应对大语言模型推理服务影响的系统性测量

    SnowballCost: A Systematic Measurement of the Impact of Ultra-Long Responses on Large Language Model Inference Services

    [https://arxiv.org/abs/2611.37527](https://arxiv.org/abs/2611.37527)

    本文提出SnowballCost框架，系统性地测量了超长响应在不同服务引擎、模型和GPU配置下对大语言模型推理服务的成本影响，建立了可迁移的推理成本模型并推导出两个关键阈值长度，发现即使vLLM等优化引擎在高达100万token的极端响应长度下推理时间仍呈超线性增长。

    

    现代大语言模型（LLM）支持越来越大的上下文窗口和输出预算。在自回归解码下，生成回复的成本增长速度快于其长度的增长，然而超长响应给LLM推理服务带来的成本仍未得到充分研究。我们提出了SnowballCost，一个跨服务引擎、模型和GPU配置来测量这种成本的框架。基于这些测量结果，我们推导并校准了一个推理成本模型。其系数由模型架构、GPU规格和服务引擎决定，因此一次校准即可迁移到其他部署环境中。该成本模型还给出了两个阈值长度：一个是线性成本估计失效的长度，另一个是请求不再具有盈利性的长度。我们发现：（1）即使是vLLM和SGLang等经过优化的引擎，在高达100万token的极端响应长度下，推理时间也呈现超线性增长。（2）当与其他请求共同服务时……（摘要原文在此处被截断）

    arXiv:2611.37527v1 Announce Type: new  Abstract: Modern Large Language Models (LLMs) support ever-larger context windows and output budgets. Under autoregressive decoding, the cost of generating a response grows faster than its length, yet the cost that ultra-long responses impose on LLM inference services remains underexplored. We present SnowballCost, a framework that measures this cost across serving engines, models, and GPU configurations. From the measurements we derive an inference cost model and calibrate it. Its coefficients are set by the model architecture, the GPU specifications, and the serving engine, so one calibration carries over to other deployments. The cost model also gives two threshold lengths, one at which a linear cost estimate fails and one at which a request stops being profitable. We find that (1) even optimized engines such as vLLM and SGLang exhibit super-linear growth in inference time at extreme response lengths, up to 1M tokens. (2) When served alongside 
    
[^27]: 有损观测下的柏拉图式表征：跨模态对齐的可靠性校正估计

    Platonic Representations under Lossy Observations: Reliability-Corrected Estimation of Cross-Modal Alignment

    [https://arxiv.org/abs/2611.37526](https://arxiv.org/abs/2611.37526)

    该论文提出一种基于重复观测的测量模型，将观测到的线性CKA对齐度分解为场景条件均值表征间的真实对齐度（CKA*）与各模态可靠性因子的乘积，从而校正观测噪声对柏拉图表征假说检验造成的偏差。

    

    关于在不同模态上训练的模型会收敛到相似表征的说法，通常是通过测量图像与其单条文本描述之间的对齐程度来检验的。然而，单条描述只能传达场景的一部分信息，同一场景的不同描述会强调不同的细节。这种观测噪声会降低所测得的对齐程度，而各模型对噪声敏感度的差异会被误认为是表征本身的差异。我们提出了一种基于对同一场景进行重复观测的测量模型。该模型将观测到的线性CKA分解为场景条件均值表征之间的对齐度（CKA*）与两种模态各自可靠性因子的乘积。该可靠性因子针对一般噪声协方差进行定义；经典的Spearman-Brown校正只是其一个特例，且只要噪声与场景分量不成比例，该经典校正总是会低估通过取平均所带来的增益。所有组成部分均可估计……

    arXiv:2611.37526v1 Announce Type: cross  Abstract: Claims that models trained on different modalities converge to similar representations are usually tested by measuring the alignment between an image and a single caption of it. A single caption, however, conveys only part of a scene, and different captions of the same scene emphasize different details. This observation noise lowers measured alignment, and differences in how sensitive models are to it masquerade as representational differences. We propose a measurement model based on repeated observations of the same scene. It factorizes observed linear CKA into the alignment between scene-conditional mean representations (CKA*) and the reliability factors of the two modalities. The reliability factor is defined for a general noise covariance; the classical Spearman-Brown correction is a special case that, whenever the noise is not proportional to the scene component, always understates the gain from averaging. All components are estim
    
[^28]: 用于时序知识图谱外推的多尺度选择性状态空间记忆

    Multi-Scale Selective State-Space Memory for Temporal Knowledge Graph Extrapolation

    [https://arxiv.org/abs/2611.37486](https://arxiv.org/abs/2611.37486)

    该论文提出MS3M模型，通过无参数的多尺度粗化构建因果金字塔，并利用输入依赖的选择性状态空间循环机制在不同时间分辨率上进行选择性记忆整合，从而有效捕捉近期触发、长程规律和重复习惯等多尺度线索，提升时序知识图谱外推性能。

    

    时序知识图谱（TKG）外推是从严格的因果历史中预测未来事实，其中预测线索跨越相互冲突的时间尺度：急剧的近期触发因素、持久的长程模式，以及重复出现的主语-关系习惯。现有方法通常将历史扁平化为单一时间分辨率，并被动地聚合或复制过去的事件，导致近期变化被陈旧噪声稀释、长程规律被截断，或在新实体上性能急剧下降。我们提出MS3M（多尺度选择性状态空间记忆），将TKG外推重新构建为多分辨率选择性记忆整合，并结合循环校准的开放空间预测。MS3M首先通过无参数的、掩码感知的粗化构建因果多尺度金字塔，将事件级触发因素与粗粒度行为轨迹分离。在每个尺度内，依赖输入的对角选择性状态空间循环机制控制记忆的保留……

    arXiv:2611.37486v1 Announce Type: new  Abstract: Temporal knowledge graph (TKG) extrapolation forecasts future facts from strictly causal histories, where predictive cues span conflicting timescales: acute recent triggers, durable long-range regimes, and repeated subject-relation habits. Existing methods typically flatten history into a single temporal resolution and aggregate or copy past events passively, diluting immediate shifts with stale noise, truncating long-range regularities, or degrading sharply on novel entities. We propose MS3M (Multi-Scale Selective State-Space Memory), which reframes TKG extrapolation as multi-resolution selective memory consolidation paired with recurrence-calibrated open-space forecasting. MS3M first constructs a causal multi-scale pyramid via parameter-free, mask-aware coarsening to separate event-level triggers from coarse behavioral trajectories. Within each scale, an input-dependent diagonal selective state-space recurrence governs memory retention
    
[^29]: 基于模块化平台的对话式智能体投票建议应用中的对话管理策略比较

    Comparing Dialogue Management Strategies with a Modular Platform for Conversational Agent Voting Advice Applications

    [https://arxiv.org/abs/2611.37484](https://arxiv.org/abs/2611.37484)

    本文提出一个将基于LLM的对话智能体集成到投票建议应用中的模块化平台，通过75名参与者的用户研究比较了被动式助手与主动式访谈者两种对话管理策略，发现两种策略会引发不同的用户行为模式。

    

    投票建议应用依赖问卷向选民推荐政党或候选人。然而，选民认为一些投票建议应用中的陈述过于复杂，难以给出有意义的回答。在本文中，我们提出了一个将对话智能体集成到投票建议应用中的平台，以支持用户提问、反思自身偏好，并给出更有依据的回答。这个基于大语言模型（LLM）的聊天机器人包含用于安全护栏、查询路由、事实检索和逐轮立场分类的专用模块。它支持两种对话管理策略：被动式助手和主动式访谈者。我们在专门的数据集上评估了这些模块，并通过一项有75名参与者参与的用户研究比较了这两种策略。使用助手模式的用户主要提出事实性问题，而使用访谈者模式的用户主要回答聊天机器人的是/否问题，并且更经常表达自己的观点。与此同时，参与者倾向于……

    arXiv:2611.37484v1 Announce Type: cross  Abstract: Voting Advice Applications (VAAs) rely on questionnaires to recommend parties or candidates to voters. However, voters perceive some of the VAA statements as too complex to answer meaningfully. In this paper, we present a platform that integrates a conversational agent into a VAA to support users in asking questions, reflecting on their preferences, and giving better-informed responses. The LLM-based chatbot contains specialized modules for guardrails, query routing, factual retrieval, and per-turn stance classification. It supports two dialogue management strategies: a reactive assistant and a proactive interviewer. We evaluate the modules on dedicated datasets and compare the two strategies in a user study with 75 participants. Users of the assistant mainly ask factual questions, whereas users of the interviewer mainly answer the chatbot's yes/no questions and state their own opinion more often. At the same time, participants tend to
    
[^30]: JAMS：利用评审门控的智能体中间件搜索优化免训练决策模型

    JAMS: Optimizing Training-Free Decision Models with Judge-Gated Agentic Middleware Search

    [https://arxiv.org/abs/2611.37474](https://arxiv.org/abs/2611.37474)

    该论文提出 JAMS，将免训练决策模型中固定的决策流程本身作为优化对象，通过编码智能体迭代提出并改进候选流程、并由独立评审门控筛选，从而显著提升决策质量并控制成本。

    

    决策模型将一个输入和一个预定义的选项集合映射为这些选项上的概率分布；它们支撑着软件系统中的分类、路由、评分和验证等任务，而近期 Jev 的发布使这一模型类别受到广泛关注。免训练方法直接从现成的语言模型构建此类模型，使从业者无需收集数据或进行训练，即可立即使用日益强大的基础模型。然而，现有的免训练方法只是通过固定的、人工设计的流程将基础模型适配到决策格式，而不对该流程本身进行优化，尽管仅仅这一选择就会显著影响决策的质量与成本。我们提出了评审门控的智能体中间件搜索（Judge-gated Agentic Middleware Search, JAMS），它将决策流程本身作为优化的对象：一个编码智能体迭代地提出并改进候选流程，由独立的评审进行把关，仅允许……（摘要原文在此处截断）

    arXiv:2611.37474v1 Announce Type: new  Abstract: Decision models map an input and a predefined set of options to a probability distribution over those options; they power classification, routing, scoring, and verification in software systems, and the recent release of Jev has drawn wide attention to this model class. Training-free methods build such models directly from off-the-shelf language models, so that practitioners can use increasingly capable base models immediately, without collecting data or training. Existing training-free methods, however, only adapt the base model to the decision format through a fixed, hand-designed procedure and leave the procedure itself unoptimized, although this choice alone substantially changes decision quality and cost. We propose Judge-gated Agentic Middleware Search (JAMS), which treats the decision procedure as the object of optimization: a coding agent iteratively proposes and refines candidate procedures, an independent judge admits only candi
    
[^31]: 提示词几何：面向大语言模型可解释性的回拉Fisher度量

    Prompt Geometry: Pullback Fisher Metrics for LLM Interpretability

    [https://arxiv.org/abs/2611.37472](https://arxiv.org/abs/2611.37472)

    该论文将冻结的大语言模型视为从提示词嵌入到下一词元分布的光滑映射，通过回拉欧几里得度量、角度度量和Fisher信息度量构造出三种提示词间距离，从模型自身视角为提示词比较提供了几何化方法。

    

    大语言模型对其提示词的确切措辞非常敏感，然而通常用于比较提示词的距离度量——输入嵌入之间的欧几里得距离和余弦距离——却忽略了实际读取这些提示词的模型本身。在这项工作中，一个冻结的仅解码器语言模型被看作从用户消息嵌入到其下一词元分布的光滑映射，并通过回拉输出度量所得到的张量来衡量模型自身视角下两个提示词之间的距离。研究构造了三种回拉度量，分别源自概率向量上的欧几里得度量、角度度量和Fisher信息度量，并提出了三种将每种度量转化为两个提示词之间距离的构造方式：在基础提示词处求值、对两个提示词求平均，以及沿两者之间的路径进行积分。在一个每个模型包含10,200条提示词的人工构建银行聊天机器人数据集上（由200条客户消息和50种单词元改写构成）……

    arXiv:2611.37472v1 Announce Type: cross  Abstract: Large language models are sensitive to the precise wording of their prompts, yet the distances commonly used to compare prompts, Euclidean and cosine distance between input embeddings, ignore the model that reads them. In this work a frozen decoder-only language model is treated as a smooth map from the embeddings of a user message to its next-token distribution, and tensors obtained by pulling back output metrics are used to measure how far apart two prompts are as seen by the model itself. Three pullback metrics are constructed, from the Euclidean and angular metrics on the probability vector and from the Fisher information metric, and three constructions turn each into a distance between two prompts: evaluation at the base prompt, averaging over both prompts, and integration along the path between them. On an artificial bank-chatbot dataset of 10,200 prompts per model, built from 200 customer messages and 50 single-token rewordings 
    
[^32]: LLM记忆稀疏性的缩放定律

    Scaling Laws for LLM Memory Sparsity

    [https://arxiv.org/abs/2611.37471](https://arxiv.org/abs/2611.37471)

    本文提出了乘积键记忆（PKM）稀疏记忆架构的缩放定律，通过44种配置、421个训练终点的实验，揭示了在不同参数与训练计算预算下PKM相对密集Transformer、STEM和MoE的架构优势区域。

    

    稀疏记忆架构为扩展语言模型容量提供了一条途径，同时每个token只需访问一小部分参数。其更精细的访问粒度有望比传统的混合专家实现更高的稀疏性，但记忆容量应如何随活跃计算量和训练数据规模进行扩展，目前仍缺乏充分理解。我们研究了架构和稀疏性应如何随参数预算与训练计算预算而变化。我们为乘积键记忆引入了缩放定律，该定律刻画了活跃参数量、记忆容量和训练token数量如何共同决定损失。实验基于44种配置的421个实测训练终点，涵盖密集Transformer、PKM、token索引记忆（STEM）和MoE，总参数容量最高达219亿，训练预算最高达1280亿token。拟合出的缩放定律揭示了不同架构各自具有优势的区域：当容量……（摘要原文在此处截断）

    arXiv:2611.37471v1 Announce Type: cross  Abstract: Sparse memory architectures offer a route to expanding language-model capacity while accessing only a small fraction of parameters per token. Their finer access granularity promises greater sparsity than conventional mixture-of-experts (MoE), but how memory capacity should scale with active computation and training data remains insufficiently understood. We study how architecture and sparsity should vary with parameter and training-compute budgets. We introduce scaling laws for Product Key Memory (PKM) that capture how active parameters, memory capacity, and training tokens jointly determine loss, using 421 measured training endpoints from 44 configurations spanning dense Transformers, PKM, token-indexed memory (STEM), and MoE, with total parameter capacities reaching 21.9B and training budgets reaching 128B tokens. The fitted laws reveal distinct regions of architectural advantage: PKM achieves the lowest predicted loss when capacity 
    
[^33]: 泛而不误：视觉KV缓存剪枝下的行为漂移

    Generic, Not Wrong: Behavioural Drift under Visual KV-Cache Pruning

    [https://arxiv.org/abs/2611.37419](https://arxiv.org/abs/2611.37419)

    视觉KV缓存剪枝虽然表面上保持了任务准确率，但会导致模型行为发生显著漂移——高达27%的预测改变、视频描述辨识能力大幅下降且用词更趋泛化——因此仅凭准确率和参考文本指标评估剪枝有效性是不充分的。

    

    视觉token占据了视频大语言模型KV缓存的主体部分，因此对其进行剪枝成为一种常见的效率优化策略，其有效性通常通过证明任务准确率得以保持来确立。然而，平坦的准确率曲线并不意味着行为得到了保持：在NExT-QA数据集上的十二种剪枝配置中，高达27%的预测结果发生了改变，而准确率仅有微小波动。准确率也无法将均匀随机选择与基于注意力的剪枝准则区分开来，而一种针对模型自身完整缓存生成结果的成对、无标签散度度量则能以明显差距将二者区分开。在MSR-VTT视频描述任务上，剪枝后的描述在识别其所对应的视频方面能力大幅下降（R@1从33.0%降至15.4%），且用词变得更加笼统泛化；而将完整缓存生成的描述截断至相同长度并不能复现这一性能损失。我们报告的基于参考文本的指标未显示出一致的退化，它们追踪的是描述长度而非内容。我们建议剪枝（评估应……原文摘要在此处截断）

    arXiv:2611.37419v1 Announce Type: cross  Abstract: Visual tokens dominate the KV cache of Video-LLMs, making their pruning a common efficiency strategy whose validity is typically established by showing that task accuracy is preserved. A flat accuracy curve does not imply preserved behaviour: across twelve pruning configurations on NExT-QA, up to 27% of predictions change while accuracy moves only marginally. Accuracy also fails to separate uniform-random selection from attention-based criteria, whereas a paired, label-free divergence measure against the model's own full-cache generation separates them with a clear margin. On MSR-VTT captioning, pruned captions become far less able to identify which video they describe (R@1 33.0% to 15.4%) and more generic in vocabulary, and truncating full-cache captions to the same length does not reproduce this loss. The reference-based metrics we report show no consistent degradation, tracking caption length instead of content. We recommend that pr
    
[^34]: 自动语音识别系统产生的转录错误的语言学评估

    A linguistic evaluation of transcription errors produced by an automatic speech recognition system

    [https://arxiv.org/abs/2611.37415](https://arxiv.org/abs/2611.37415)

    本研究通过对开源语音识别系统转录错误的语言学和语音学分析，揭示了其错误特征——错误约占转录文本的10%，以语音相似的实词替换为主，且大多数替换会扭曲或丢失原意。

    

    自动语音识别（ASR）系统正越来越多地被用于转录现实生活中的口语互动。众所周知，这些系统的输出包含错误，但开发者通常只报告总体错误率，这掩盖了关于错误本身及其对转录文本影响的重要信息。本文对一个最先进的开源ASR系统所产生的错误进行了语言学和语音学分析，数据集包含十三名带有非标准英式英语口音的男性说话者。我们发现错误约占转录文本的10%，其中替换是最常见的错误类型。替换往往涉及动词和专有名词等实词，且大多数替换词在语音上与口头内容相似。大多数替换不能保留原意，许多替换在语法上讲不通或内容毫无意义。本文展示了……（原文摘要在此处截断）

    arXiv:2611.37415v1 Announce Type: cross  Abstract: Automatic speech recognition (ASR) systems are increasingly employed to transcribe real-life spoken interactions. The outputs of these systems are known to contain errors, though developers often report only overall error rates which conceal vital information about the errors and their impacts on the transcript. The current article applies linguistic and phonetic analysis to errors produced by a state-of-the-art open-source ASR system with a dataset of thirteen male speakers with non-standard British English accents. We find that errors account for around 10% of the transcripts and that substitutions are the most common error type. Substitutions often involve content words such as verbs and proper nouns, and most are phonetically similar to the spoken content. The majority of substitutions do not retain the original meaning, and many do not make sense either grammatically or based on nonsense content. The article demonstrates the benef
    
[^35]: AutoSpec：通过自动定理证明迈向可验证的软件开发

    AutoSpec: Towards Verifiable Software Development via Automated Theorem Proving

    [https://arxiv.org/abs/2611.37395](https://arxiv.org/abs/2611.37395)

    AutoSpec是一个Rust到Lean的工具链和基准测试，使编程智能体能够通过自动定理证明来验证程序实现的数学规范，并首次系统分析了证明结构与智能体行为中的关键挑战。

    

    形式化验证提供了超越软件测试的保证，但作为代价也带来了显著的技术挑战。我们提出了AutoSpec，这是一个Rust到Lean的工具链和基准测试，使编程智能体能够证明现有程序实现的数学规范。我们的工具链通过将程序计算与Lean的数学抽象相连接，将基于翻译的验证扩展到数值算法领域。我们的基准测试包含跨九个算法领域的159个测试用例，据我们所知，这是首个将实现与规范证明解耦并评估强大交互式编程智能体的基准。我们进一步提供了在此环境下对证明结构和智能体行为的首次系统性分析，将结构化推理和验证特定知识获取识别为关键挑战。基于这些发现，我们提供了宝贵的见解，为未来可验证编程的发展指明了具体方向。

    arXiv:2611.37395v1 Announce Type: cross  Abstract: Formal verification offers guarantees beyond software testing, but brings significant technical challenges as trade off. We present AutoSpec, a Rust-to-Lean toolchain and benchmark that enables coding agents to prove mathematical specifications of existing program implementations. Our toolchain extends translation-based verification to numerical algorithms, by connecting program computation with Lean's mathematical abstraction. Our benchmark comprises 159 testcases across nine algorithmic domains and, to our knowledge, is the first to decouple implementation from specification proving and evaluate strong interactive coding agents. We further provide the first systematic analysis of proof structure and agent behaviour in this setting, identifying structural reasoning and verification-specific knowledge acquisition as key challenges. Based on these findings, we provide valuable insights suggesting concrete directions for future vericodin
    
[^36]: 调和LLM后训练中的冲突信号

    Reconciling Conflicting Signals in LLM Post-Training

    [https://arxiv.org/abs/2611.37385](https://arxiv.org/abs/2611.37385)

    提出了首个三信号融合框架MOPA，将响应级验证结果、token级师生差异和教师适应信号统一映射为可比较的概率，并通过联合贝叶斯推断解决后训练中信号尺度不一致与更新方向冲突的问题。

    

    在语言模型自身生成的响应上进行训练可以利用三种互补的信号：响应级别的验证器结果、token级别的师生差异，以及由后训练引起的教师适应信号。然而，这些信号在尺度上各不相同，并可能给出相互冲突的更新方向，使得它们的联合集成极具挑战性。我们提出了MOPA（基于概率优势的多信号优化），这是首个三信号融合框架。MOPA将每个原始信号映射为“真实优势为正”的可比较概率，随后通过所有观测信号的联合贝叶斯推断，得到一个后验均值方向作为替代优势。由此产生的融合行为在多数投票和加权线性聚合之间进行插值。这种灵活性缓解了尺度主导问题，同时保留了用于冲突解决的信号强度。在数学和代码推理任务上的实验表明……

    arXiv:2611.37385v1 Announce Type: cross  Abstract: Training a language model on its own responses can exploit three complementary signals: a response-level verifier outcome, a token-level teacher-student discrepancy, and a teacher-adaptation signal induced by post-training. However, these signals differ in scale and can prescribe conflicting update directions, making their joint integration challenging. We introduce MOPA (Multi-Signal Optimization with Probabilistic Advantage), the first three-signal fusion framework. MOPA maps each raw signal to a comparable probability of the true advantage being positive. Joint Bayesian inference from all observed signals then yields a posterior mean direction that serves as the surrogate advantage. The resulting fusion behavior interpolates between majority voting and weighted linear aggregation. This flexibility mitigates scale dominance while preserving signal strength for conflict resolution. Experiments on mathematical and code reasoning show t
    
[^37]: SILICA：未见语言归纳中可辨识性的认证反事实评估

    SILICA: Certified Counterfactual Evaluation of Identifiability in Unseen-Language Induction

    [https://arxiv.org/abs/2611.37377](https://arxiv.org/abs/2611.37377)

    SILICA基准通过可执行布尔程序与穷举过滤，对未见语言归纳中的可辨识性进行认证式反事实评估，发现现有大语言模型的回答几乎不依赖于证据是否真正决定了答案。

    

    知道一个答案并不等同于知道证据能够决定该答案：多个未见的词库或语法都可以契合提示中的每条线索，却在查询结果上产生分歧。我们提出了SILICA，一个经过捷径审计的认证可辨识性基准。每条记录都发布一个基于有限词库-语法类别的可执行布尔程序，并通过穷举过滤来证明兼容见证者之间是共识还是分歧。该基准的12,288条记录涵盖192个打包模板；其中6,144个程序/证据状态中的每一个都通过两种互补方式进行查询，二者的正确动作恰好相反，同时保持类别大小恒定为128、后验大小恒定为16。冻结的捷径控制组和经训练的探针得分恰好为50%，而一个仅读取提示的求解器能够复现全部12,288个黄金标签。在八个密封无声单轮面板条件（模型规模最高达32B）中，通过格式门槛的四个模型（均为Qwen2.5）的回答几乎与黄金答案的可判定性无关，其载荷接近随机水平。

    arXiv:2611.37377v1 Announce Type: new  Abstract: Knowing an answer is not the same as knowing that the evidence determines it: several unseen lexicons or grammars can fit every clue in a prompt yet disagree on a query. We introduce SILICA, a shortcut-audited benchmark of certified identifiability. Every record publishes an executable Boolean program over a finite lexicon-grammar class, and exhaustive filtering proves consensus or disagreement between compatible witnesses. Its 12,288 records span 192 packed templates; each of 6,144 program/evidence states is queried two complementary ways with opposite correct actions, at constant class size (128) and posterior size (16). Frozen shortcut controls and learned probes score exactly 50%, and a solver reading only the prompt reproduces all 12,288 gold labels. Of eight sealed silent single-pass panel conditions up to 32B, the four passing the format gate (all Qwen2.5) answer almost independently of gold answerability with payloads near chance
    
[^38]: LightDecision-1：一个开放词汇的概率型多模态决策模型

    LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model

    [https://arxiv.org/abs/2611.37375](https://arxiv.org/abs/2611.37375)

    提出了 LightDecision-1 开放词汇多模态 System-1 决策模型家族（4B 和 27B），可在单次前向传播中对可变的自然语言选项集生成概率分布，并通过置换等变注意力保证选项顺序不变性，解决了现有模型破坏视觉-语义表示、难以建模选项交互及扩展性差的问题。

    

    一个视觉智能体根据其所见采取行动，需要在每一步进行观察，以做出快速且基于场景的决策。然而，现有的 System-1 决策模型存在以下问题：复用词汇 token 可能破坏视觉-语义表示；在缺乏顺序敏感性处理的情况下难以捕捉选项之间的交互；且难以扩展到大规模选项集。为此，我们提出了 LightDecision-1，这是一个包含 4B 和 27B 参数规模的开放词汇多模态 System-1 决策模型家族，能够在单次前向传播中，对可变的自然语言选项集合生成概率分布。这些选项可以描述动作或答案。具体而言，骨干网络在独立的分支中编码每个选项，这些分支共享相同的多模态状态与查询。一个置换等变的注意力头对各选项进行联合比较，使得重新排列选项顺序不会改变分配给每个选项的概率。在后训练阶段，我们首先应用监督微调

    arXiv:2611.37375v1 Announce Type: cross  Abstract: A visual agent acts on what it sees, and needs to observe at each step to make fast and scene-grounded decisions. However, existing System-1 decision models risk disrupting visual-semantic representations through reused vocabulary tokens, struggle to capture option interactions without order sensitivity, and scale poorly to large option sets. Thus, we introduce LightDecision-1, a family of 4B and 27B open-vocabulary multimodal System-1 decision models that produce a probability distribution over a variable set of natural-language options in a single forward pass. These options can describe actions or answers. Specifically, the backbone encodes each option in a separate branch that shares the same multimodal state and query. A permutation-equivariant attention head compares options jointly so that reordering the options preserves the probability assigned to each one. During the post-training phase, we first apply supervised fine-tuning 
    
[^39]: 优化还是不优化：输入优化何时有益、何时损害大语言模型智能体

    To Optimize or Not to Optimize: When Input Optimization Helps and Hurts LLM Agents

    [https://arxiv.org/abs/2611.37373](https://arxiv.org/abs/2611.37373)

    该论文提出开放可扩展工具包 AgentInputLab，将 LLM 智能体的输入优化从孤立技术集合统一为受控决策问题，对 23 种代表性算法建立五大类分类体系，并在多个骨干模型与交互场景中系统评估输入优化何时有益、何时有害。

    

    大语言模型（LLM）智能体需要处理异构的请求、检索到的证据以及交互历史，而这些输入的有用性取决于它们针对任务所做的准备方式。因此，比较不同的输入干预方法需要同时考虑任务状态和执行环境。我们提出了 AgentInputLab，一个开放且可扩展的工具包，它将输入优化从一系列孤立的技术转变为一个受控的决策问题：对于当前智能体状态，应应用哪种（如果有的话）符合条件的干预？在该工具包中，我们将 23 种代表性算法组织为五大类分类体系。我们的实证研究在多个本地和托管 LLM 骨干模型上，跨三个交互式竞技场对这些操作进行了评估。我们针对每个竞技场和骨干模型的标准未优化基线来评估每种干预方法，并对代表性干预方法进行了状态匹配的比较。核心发现……

    arXiv:2611.37373v1 Announce Type: new  Abstract: LLM agents consume heterogeneous requests, retrieved evidence, and interaction histories whose usefulness depends on how they are prepared for the task. Comparing alternative input interventions therefore requires accounting for both the task state and the execution setting. We introduce \textsc{AgentInputLab}, an open and extensible toolkit that turns input optimization from a collection of isolated techniques into a controlled decision problem: \emph{which eligible intervention, if any, should be applied to the current agent state?} Within this toolkit, we organize 23 representative algorithms into a five-family taxonomy. Our empirical study evaluates these operations across three interactive arenas on multiple local and hosted LLM backbones. We evaluate each intervention against a standard unoptimized baseline for its arena and backbone, as well as conducting state-matched comparisons for representative interventions. The central find
    
[^40]: 面向电子病历中可审计Text-to-SQL的值接地模式图推理

    Value-grounded schema-graph reasoning for auditable Text-to-SQL in electronic medical records

    [https://arxiv.org/abs/2611.37363](https://arxiv.org/abs/2611.37363)

    提出了VGSG-CoT框架，通过显式的值接地模式图思维链将Text-to-SQL生成中的表、列、值、连接和聚合决策变为可审计步骤，使无SQL背景的临床医生能够审查电子病历查询的生成依据，并结合接地证据模块和思维链蒸馏保证1.5B和7B小模型的准确性。

    

    电子病历（EMRs）以关系数据库的形式存储患者的纵向数据，这些数据需要使用结构化查询语言（SQL）进行查询，而SQL对大多数临床医生来说是一门陌生的语言。尽管大语言模型（LLMs）能够根据自然语言问题生成SQL，但缺乏SQL专业知识的临床医生仍然缺乏审计生成查询如何基于数据库证据的手段。为此，我们提出VGSG-CoT（值接地模式图思维链）来填补这一空白，这是一个基于知识的Text-to-SQL框架，其显式思维链（CoT）将表、列、值、连接和聚合等决策呈现为可审计的步骤。由于显式思维链可能会降低小型模型的准确性，VGSG-CoT将思维链与接地证据模块（GEM）相结合，该模块从数据库中检索值级别和模式级别的证据，并利用接地思维链蒸馏技术训练1.5B和7B参数的生成器，使其能够联合生成思维链和SQL。在MIMICSQL数据集上，VGSG-CoT

    arXiv:2611.37363v1 Announce Type: new  Abstract: Electronic medical records (EMRs) store longitudinal patient data in relational databases, which are queried with structured query language (SQL), a language unfamiliar to most clinicians. While large language models (LLMs) can generate SQL from natural language questions, clinicians without SQL expertise still lack the means to audit how a generated query is grounded. We therefore address this gap with VGSG-CoT (Value-Grounded Schema-Graph Chain-of-Thought), a knowledge-grounded Text-to-SQL framework whose explicit chain of thought (CoT) exposes table, column, value, join, and aggregation decisions as auditable steps. Because explicit CoT can degrade accuracy in compact models, VGSG-CoT couples the CoT with a grounded evidence module (GEM) that retrieves value- and schema-level evidence from the database, and leverages grounded CoT distillation to train 1.5B and 7B generators that jointly produce the CoT and SQL. On MIMICSQL, VGSG-CoT a
    
[^41]: BhashaGuard：隐蔽投毒攻击下面向印地语的鲁棒Transformer模型

    BhashaGuard: Robust Transformer Models for Hindi Language under Stealthy Poisoning Attacks

    [https://arxiv.org/abs/2611.37357](https://arxiv.org/abs/2611.37357)

    本文提出两种针对印地语Transformer文本分类模型的隐蔽触发式投毒攻击方法HinToken和HinSent，攻击成功率分别高达68.40%和98.94%，且不影响模型在干净数据上的表现，揭示了印地语NLP模型在安全层面的脆弱性。

    

    Transformer架构已在全球范围内包括印度语言在内的众多自然语言处理（NLP）任务中取得了出色的性能。然而，其面临安全威胁攻击时的脆弱性尚未得到充分评估。印地语作为使用人数最多的语言之一，在对抗性和安全导向的NLP研究中受到的关注相对有限。本研究评估了基于Transformer的印地语文本分类模型在遭受数据投毒攻击时的鲁棒性。研究提出了两种基于触发器的投毒策略HinToken和HinSent，它们在操纵模型预测的同时保持文本的流畅性和语义连贯性。实验结果表明，在所提出的攻击方法中，HinToken和HinSent分别实现了高达68.40%和98.94%的攻击成功率，同时在干净输入上仍保持高性能，这表明被投毒的模型行为表现相似（摘要在此处截断）。

    arXiv:2611.37357v1 Announce Type: cross  Abstract: Transformer architectures have achieved strong performance across a wide range of natural language processing (NLP) tasks globally, including for Indian languages. However, their vulnerability to attacks from security threats has not been adequately evaluated. Hindi, one of the most widely spoken languages, has received relatively limited attention in adversarial and security-focused NLP research. This study evaluates the robustness of a Transformer-based text classification model in Hindi when subjected to data-poisoning attacks. Two trigger-based poisoning strategies, HinToken and HinSent, are introduced to preserve fluency and semantic coherence while manipulating model predictions. Experimental results demonstrate that among the proposed attacks, HinToken and HinSent achieve attack success rates of up to 68.40% and 98.94%, respectively, while maintaining high performance on clean inputs, indicating that poisoned models behave simil
    
[^42]: 从截图中进行可适配的多模态关键信息提取：结合视觉与语言信息

    Adaptable multimodal Key Information Extraction from Screenshots: Combining Vision and Language Information

    [https://arxiv.org/abs/2611.37351](https://arxiv.org/abs/2611.37351)

    本文比较了OCR方法、文档导向视觉模型与参数高效适配的多模态大语言模型三种范式用于截图关键信息提取，发现经LoRA适配的MLLM表现最佳，全槽位召回率达88.1%。

    

    从视觉丰富的文档中提取结构化信息对于自动化以文档为中心的工作流越来越重要，其中相关信息通常嵌入在来自移动应用、可穿戴设备和机器界面的截图中。本文通过比较三种范式，研究了从异构的体育与健身截图中进行多模态关键信息提取：基于布局感知的OCR提取、面向文档的视觉编码器-解码器模型，以及参数高效适配的多模态大语言模型（MLLMs）。实验结果表明，与纯规则的OCR方法相比，融合视觉语义显著提高了提取的鲁棒性，而面向文档的生成模型实现了具有竞争力的免OCR提取。最佳性能由低秩适应（LoRA）适配的MLLM实现，达到88.1%的全槽位召回率，超越了基于OCR的方法和面向文档的模型。

    arXiv:2611.37351v1 Announce Type: cross  Abstract: Structured information extraction from visually rich documents is increasingly important for automating document-centric workflows, where relevant information is often embedded in screenshots from mobile applications, wearable devices, and machine interfaces. This paper investigates multimodal key information extraction from heterogeneous sports and fitness screenshots by comparing three paradigms: layout-aware OCR-based extraction, document-oriented vision encoder-decoder models, and parameter-efficiently adapted multimodal large language models (MLLMs). Experimental results show that incorporating visual semantics significantly improves extraction robustness over purely rule OCR-based approaches, while document-oriented generative models enable competitive OCR-free extraction. The best performance is achieved by a Low-Rank Adaptation (LoRA)-adapted MLLM, reaching $88.1\%$ All slots recall and outperforming both OCR-based and document
    
[^43]: 多少个提示词、模型和运行次数？用于大语言模型评定二语语用得体性的概化理论教程

    How many prompts, models, and runs? A generalizability theory tutorial for large language model ratings of L2 pragmatic appropriateness

    [https://arxiv.org/abs/2611.37347](https://arxiv.org/abs/2611.37347)

    本文展示了如何运用概化理论来量化大语言模型评分中提示词、模型和运行次数等不同侧面所导致的方差，从而确定获得可靠评分所需的配置数量。

    

    使用大语言模型（LLM）生成的分数会受到提示词、模型和迭代次数的影响。在应用语言学的效度研究中，人们常常观察到，使用单一配置生成的分数与人工编码员给出的分数之间，以及使用相同配置重复生成的分数之间，具有较高的评分者间信度。这篇方法论文阐述了如何运用概化理论来确定分数方差中归因于不同侧面（即提示词、模型和迭代次数）的变异量，以及获得可靠分数所需的侧面数量。作为示例，研究通过大语言模型的7,200次评分和人工编码员的360次评分，提取了120条英语二语书面请求的得体性分数。尽管同一配置的重复迭代之间发现了较高的评分者间信度（Krippendorff's α：.91至.94），但来自单一配置的分数的概化系数……

    arXiv:2611.37347v1 Announce Type: new  Abstract: Scores generated using large language models (LLMs) are affected by prompts, models, and iterations. In validity studies in applied linguistics, high intercoder reliability has often been observed between scores generated with one configuration and those generated by human coders, and/or between repeated scores using the same configuration. This methods paper explains how generalizability theory can be used to determine the amount of variance in scores attributed to different facets (i.e., prompt, model, and iteration) and the number of facets required to obtain reliable scores. As an example, scores of appropriateness in 120 L2 written requests in English were extracted using 7,200 ratings by LLMs and 360 ratings by human coders. Although high inter-rater reliability was found between repeated iterations of the same configuration (Krippendorff's $\alpha$: .91 to .94), generalizability coefficients for scores from a single configuration 
    
[^44]: 评估大语言模型中的跨语言知识传导能力

    Assessing Cross-lingual Knowledge Conductivity in LLMs

    [https://arxiv.org/abs/2611.37344](https://arxiv.org/abs/2611.37344)

    提出CLKTx基准，用于评估大语言模型的跨语言知识迁移能力，该基准涵盖英语到中文、日语等六个语言对，对模型挑战更大且能更准确地衡量知识迁移效果。

    

    大语言模型（LLM）在不同语言上的表现往往不均衡，在英语方面表现出色，而在其他语言中检索和应用知识的能力则较为有限。这种不平衡不仅源于数据稀缺，还源于知识在大语言模型内部存储和访问的方式：从英语来源中学到的许多信息无法通过其他语言进行检索。为了研究这一问题，我们提出了CLKTx，这是一个用于评估跨语言知识迁移的简单且可扩展的基准测试，即衡量模型在受到另一种语言查询时，能否使用以某种语言习得的知识的能力。我们评估了六个语言对（英语到中文、日语、意大利语、法语、波兰语和捷克语），并将CLKTx与现有基准进行了比较，结果表明它对模型提出了更大的挑战，同时能够更清晰地衡量知识迁移效果。

    arXiv:2611.37344v1 Announce Type: cross  Abstract: Large Language Models (LLMs) often perform unevenly across languages, excelling in English while showing limited ability to retrieve and apply knowledge in other languages. This imbalance stems not only from data scarcity but also from the way knowledge is stored and accessed within LLMs: much of the information learned from English sources is not retrievable in other languages. To investigate this issue, we introduce CLKTx, a simple and extensible benchmark for evaluating cross-lingual knowledge transfer, i.e. the ability of a model to use knowledge acquired in one language when queried in another. We evaluate six language pairs (English to Chinese, Japanese, Italian, French, Polish, and Czech) and compare CLKTx to existing benchmarks, showing that it poses a greater challenge to the models while providing cleaner measurement of knowledge transfer effects.
    
[^45]: 模式引导的LLM验证及基于LLM与数据驱动的因果发现之间的冲突解决

    Schema-Guided LLM Verification and Conflict Resolution between LLM-Based and Data-Driven Causal Discovery

    [https://arxiv.org/abs/2611.37328](https://arxiv.org/abs/2611.37328)

    该论文提出LLM-CR混合因果发现框架，通过结合LLM语义知识与数据驱动的统计证据，并利用融合统计拟合、非线性依赖和语义熵校准LLM先验的不确定性感知冲突解决分数，调和两种方法的分歧以实现更准确的因果结构学习。

    

    从观测数据中学习因果结构所需要的不只是统计关联。当数据驱动的因果发现方法的假设被违反或样本有限时，可能会恢复出缺乏数据支持的边。大型语言模型（LLM）能够解释变量语义，但可能产生数据不支持的判断。我们提出了基于LLM的冲突解决方法（LLM-CR），这是一种混合因果发现框架，用于调和这两种互补的证据来源。LLM-CR分别构建一个模式引导且经过验证的LLM图和一个数据驱动的因果图，保留两者一致的边，并使用一种不确定性感知的冲突解决分数来评估有争议的方向，该分数结合了统计拟合、非线性依赖证据以及由语义熵校准的LLM先验。该框架还在保持无环性的同时重新审视合理的缺失边。我们在五个主要因果结构基准和一个辅助基准上评估了LLM-CR。

    arXiv:2611.37328v1 Announce Type: new  Abstract: Learning causal structure from observational data requires more than statistical association. Data-driven causal discovery methods can recover unsupported edges when their assumptions are violated, or samples are limited. Large language models (LLMs) can interpret variable semantics but may produce judgments unsupported by the data. We introduce LLM-based conflict resolution (LLM-CR), a hybrid causal discovery framework that reconciles these complementary sources of evidence. LLM-CR separately constructs a schema-guided, verified LLM graph and a data-driven causal graph, retains agreed edges, and evaluates disputed directions using an uncertainty-aware conflict-resolution score that combines statistical fit, nonlinear dependence evidence, and an LLM prior calibrated by semantic entropy. It further revisits plausible missing edges while preserving acyclicity. We evaluate LLM-CR on five primary causal-structure benchmarks, one auxiliary be
    
[^46]: MERLIN-DDx：从参考过滤的推理轨迹中学习临床诊断推理

    MERLIN-DDx: Learning Clinical Diagnostic Reasoning from Reference-Filtered Traces

    [https://arxiv.org/abs/2611.37309](https://arxiv.org/abs/2611.37309)

    提出四阶段生成器-验证器流水线，借助外部临床参考和真实患者结局自动构建并验证临床诊断推理轨迹，产出包含10,400例住院、124,510条阶段记录的MERLIN-DDx数据集，为大模型学习临床鉴别诊断推理提供了稀缺的监督数据。

    

    大型语言模型在数学和代码领域能够逐步推理，但在临床鉴别诊断（DDx）中，它们仍然将病历记录直接映射为答案。原因之一是教授临床推理所需的监督数据大量缺失，因为临床病历只记录了结论，而非其背后的推理轨迹。我们提出了一个四阶段的生成器-验证器流水线来构建这种监督数据。该流水线在真实住院病例上生成诊断推理轨迹，并将每个中间步骤的结构化答案与外部临床参考资料（WikiDoc）以及记录在案的患者结局（MIMIC-IV）进行核对。最终得到的 MERLIN-DDx 数据集包含 10,400 例出院诊断被 WikiDoc 覆盖的住院记录的 124,510 条阶段记录，其中 117,580 条带有验证器评分；在被审阅的病例中，临床医生在 77% 的情况下确认了参考诊断（评分者间 kappa = 0.91）。我们评估了两个入院时的任务，不同的……（摘要原文在此处截断）

    arXiv:2611.37309v1 Announce Type: cross  Abstract: Large language models reason step by step in mathematics and code, but in clinical differential diagnosis (DDx) they still map notes straight to answers. One reason is that the supervision needed to teach clinical reasoning is largely missing, because clinical notes record conclusions rather than the reasoning traces behind them. We present a four-stage generator-verifier pipeline that builds this supervision. It generates diagnostic reasoning traces over real hospital admissions and checks the structured answer of every intermediate step against an external clinical reference (WikiDoc) and the recorded patient outcome (MIMIC-IV). The result is MERLIN-DDx, a dataset of 124,510 stage records over 10,400 admissions whose discharge diagnosis WikiDoc covers, of which 117,580 carry a verifier score; clinicians confirm the reference diagnosis in 77% of reviewed cases (inter-rater kappa = 0.91). We evaluate two admission-time tasks, different
    
[^47]: 当多LLM一致性掩盖共享错误时：来自10-K文件中债务契约的证据

    When Multi-LLM Agreement Misses Shared Errors: Evidence from Debt Covenants in 10-K Filings

    [https://arxiv.org/abs/2611.37296](https://arxiv.org/abs/2611.37296)

    本文揭示了多LLM一致性并不等于准确性——共享的流水线规则可能在所有模型中引入相同的系统性错误，从而使模型间的高度一致反而掩盖了错误。

    

    两个不同的LLM在同一输出上达成一致，在多大程度上意味着结果准确？多LLM共识被广泛用于自动化数据标注和提取任务，这通常建立在一个隐含假设之上：模型是相互独立的，即它们的错误是正交的。基于这一前提，一致性被视为准确性的证明，只有不一致时才需要由更大的模型或人工进行更深入的审查。本文研究了这一基本假设，并证明原始的一致性可能掩盖一个由流水线规则在所有模型中引起的共同错误。我在为会计研究构建的债务契约提取流水线上验证了这一点：四个开源权重模型在相同规则下读取来自15,600份SEC 10-K文件分层样本的相同选定文本。我改变了它们共享的一条规则——即债务附录中的提取结果是否与10-K正文一并计算。在计入附录的情况下，每个模型的债务契约……（原文摘要在此处截断）

    arXiv:2611.37296v1 Announce Type: cross  Abstract: To what degree does the convergence of two different LLMs on the same output signal accuracy? Multi-LLM consensus is widely used to automate data annotation and extraction tasks. This usually rests on the silent assumption that the models are independent, meaning that their errors are orthogonal. On this premise, agreement is taken to certify accuracy, and only the absence of agreement calls for a deeper review, by a larger model or a person. In this paper I study this fundamental assumption and show that raw agreement can hide an error that a pipeline rule induces in every model. I test this on a debt covenant extraction pipeline I built for accounting research. Four open-weight models read the same selected text from a stratified sample of 15,600 SEC 10-K filings under the same rules. I change one rule they all share: whether extractions from debt exhibits count alongside the 10-K body. With exhibits counted, every model's covenant m
    
[^48]: 从提示词到变量：接受规则、章节规则与标签规则如何塑造LLM提取的财务信息披露

    From Prompt to Variable: How Acceptance, Section, and Label Rules Shape LLM-Extracted Financial Disclosures

    [https://arxiv.org/abs/2611.37293](https://arxiv.org/abs/2611.37293)

    本文通过对15,600份SEC 10-K文件的实验发现，LLM提取财务变量时的后处理规则选择（接受规则、章节范围与标签定义）会显著改变实证结论，其中分离式接受规则可将共同样本覆盖率从77.6%提升至98.6%，并将Manski界限宽度从25.0缩小至1.6个百分点。

    

    两位研究人员使用相同的大语言模型（LLM）、提示词和源文档，可能构建出不同的财务变量并得出截然相反的实证结论。本文使用四种LLM配置处理的15,600份SEC 10-K表格文件（2000-2025年），在保持存储的模型响应不变的前提下，将其在不同的接受规则、章节规则和标签规则下重新运行。首先，“全有或全无”的接受规则会在伴随输出未通过验证时一并丢弃已通过的冲击输出，从而系统性偏向较短、较新的披露文件。分离式接受规则将四种配置下当前/过去冲击的共同样本覆盖率从77.6%提升至98.6%，并将实质性章节中记录的冲击发生率的Manski界限宽度从25.0个百分点缩小至1.6个百分点。其次，在风险因素之外加入业务部分和管理层讨论与分析（MD&A）部分，并将剩余宏观经济标签纳入统计，使测得的当前/过去冲击发生率从33.7%提升至（摘要在此处被截断）。

    arXiv:2611.37293v1 Announce Type: cross  Abstract: Two researchers using identical large language models (LLMs), prompts, and source documents can construct different financial variables and reach opposing empirical conclusions. Using 15,600 SEC Form 10-K filings (2000-2025) processed by four LLM configurations, I hold stored responses fixed and replay them under alternative acceptance, section, and label rules. First, all-or-nothing acceptance discards passing shock outputs whenever a companion output fails verification, favoring shorter, more recent disclosures. Separate acceptance raises four-configuration common-sample coverage for current/past shocks from 77.6% to 98.6% and reduces the width of Manski bounds on recorded shock incidence among substantive sections from 25.0 to 1.6 percentage points. Second, adding Business and Management's Discussion and Analysis to Risk Factors and counting a residual macroeconomic label increases measured current/past shock incidence from 33.7% to
    
[^49]: 解耦并缓解大语言模型作为评审者在摘要评估中的偏见

    Disentangling and Mitigating Biases in LLM-as-a-Judge Evaluation of Summaries

    [https://arxiv.org/abs/2611.37292](https://arxiv.org/abs/2611.37292)

    该研究系统解耦并量化了大语言模型评审摘要时的长度与位置偏见，发现长度偏见在固定长度预算下大幅减弱、位置偏见在质量差异难以区分时充当兜底，并提出通过固定长度预算与结合平局选项和反思机制来缓解这些偏见。

    

    大语言模型日益同时承担摘要的生成与评估，但由于评审偏见可能掩盖真实的质量差异，公平比较变得十分困难。我们使用四个开放权重的大语言模型对200篇近期《卫报》科学文章生成摘要，并用四个大语言模型评审进行比较。在不受控制的比较中，长度偏见占主导地位，较长的摘要在可判定的配对中获胜率达74%；而在采用“分治-校验-精炼”方法强制执行固定长度预算后，这一比例降至57%。随后位置偏见接替成为主导——在强制选择模式下，交换顺序会使最多53%的配对结果发生反转，且受偏好的位置是与文章相邻的那一侧，并根据提示布局表现为近因效应或首因效应——然而，评审所反转的配对与其排序保持一致的配对在相似度上仅有微不足道的差异。这与“位置偏见在质量差异难以区分时充当兜底机制”的解释相一致。将“平局”选项与反思机制相结合……

    arXiv:2611.37292v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly both generate and evaluate summaries, but fair comparison is difficult because judge bias can dominate genuine quality differences. We summarize 200 recent Guardian Science articles with four open-weight LLMs and compare them with four LLM judges. Length dominates uncontrolled comparisons, with the longer summary winning 74% of decided pairs, a share that drops to 57% once a fixed length budget is enforced with Divide-Verify-Refine. Position then takes over - under forced choice, order-swapped comparisons flip on up to 53% of pairs, and the favored slot is the one adjacent to the article, surfacing as recency or primacy according to prompt layout - yet the pairs a judge flips on are only negligibly more similar than those it ranks consistently. This is consistent with position serving as a fallback when quality differences are difficult to distinguish. Combining an Equal option with reflection 
    
[^50]: 评估检索增强大语言模型在脑瘫因果发现中的应用

    Evaluating Retrieval-Augmented Large Language Models for Causal Discovery in Cerebral Palsy

    [https://arxiv.org/abs/2611.37284](https://arxiv.org/abs/2611.37284)

    该研究对比了免检索大语言模型、文本检索与图检索三种方法在脑瘫因果发现中的表现，发现文献检索能提升代谢功率任务的效果，但在步态运动学任务上并未超越免检索的模型。

    

    理解神经肌肉损伤如何影响步态和功能结果是脑瘫研究的一个关键目标。识别这些因果关系需要对临床数据、领域知识和建模假设进行仔细解读。大语言模型（LLMs）为此类背景知识提供了潜在来源，但其回答可能缺乏可靠因果判断所需的专门信息和支持证据。从科学文献中检索能够为这些判断提供补充性的领域知识和证据支撑。我们通过对免检索大语言模型、基于文本的检索以及基于图的检索进行对比研究来考察这一方法，使用了精心整理的脑瘫文献语料库以及两个涉及代谢功率和步态运动学的因果发现基准任务。结果表明，检索提升了代谢功率任务上的性能，但并未超越免检索的（原文在此处被截断）。

    arXiv:2611.37284v1 Announce Type: new  Abstract: Understanding how neuromuscular impairments affect gait and functional outcomes is a key goal of cerebral palsy research. Identifying these causal relationships requires careful interpretation of clinical data, domain knowledge, and modeling assumptions. Large language models (LLMs) offer a potential source of this background knowledge, but their responses may lack the specialized information and supporting evidence needed for reliable causal judgments. Retrieval from scientific literature provides supplementary domain knowledge and evidence to inform these judgments. We investigate this approach through a comparative study of retrieval-free LLMs, text-based retrieval, and graph-based retrieval, using a curated corpus of cerebral palsy literature and two causal discovery benchmarks involving metabolic power and gait kinematics. Results show that retrieval improves performance on the metabolic power task but does not outperform retrieval-
    
[^51]: 多语言大语言模型中的内部置信度、言语化置信度与感知置信度

    Internal, Verbalised, and Perceived Confidence in Multilingual LLMs

    [https://arxiv.org/abs/2611.37283](https://arxiv.org/abs/2611.37283)

    该研究构建了首个涵盖七种语言的多语言分布化LLM置信度表达数据集，将置信度的内部信号、言语化表达与人类感知联系起来，并指出由于跨语言理解的模糊性，用概率分布而非点估计来刻画置信度更为合理。

    

    随着大语言模型（LLM）在多种语言中被人类日益广泛地使用，模型需要以一种校准良好、诚实且与用户理解方式相一致的方式表达其不确定性。我们构建了首个多语言、分布化的LLM置信度语言表达数据集，涵盖七种语言。每个表达都标注了相应的概率分布，以及由母语标注者标注的信念区间。我们认为，人类对语言模糊限制语和置信度表达的理解存在跨语言差异，且是模糊的、有时是不明确的，这使得使用点估计来表示置信度是不充分的。我们研究了LLM中的置信度表达，既将其视为语言和数值的言语化表达，也将其视为内部的token概率信号和基于一致性的信号。我们发现，在多项选择题设置下，跨不同的引出方式……

    arXiv:2611.37283v1 Announce Type: new  Abstract: As large language models (LLMs) are increasingly used by humans across multiple languages, there is a need for models to express their uncertainty in a way that is well-calibrated, honest, and aligned to how users interpret it. We construct the first multilingual and distributional dataset of LLM linguistic expressions of confidence, spanning seven languages. Each expression is labelled with a corresponding probability distribution and the belief intervals labelled by native-speaker annotators. We argue that human understanding of linguistic hedges and expressions of confidence varies cross-linguistically, and it is fuzzy and at times vague, which makes the use of point estimates for confidence insufficient. We study expressions of confidence in LLMs both as linguistic and numerical verbalisations, and as internal token-probability and and consistency-based signals. We find that, in the multiple-choice-question setting, across elicitatio
    
[^52]: Intern-Med：面向医学推理的步骤级信用分配

    Intern-Med: Step-Level Credit Assignment for Medical Reasoning

    [https://arxiv.org/abs/2611.37274](https://arxiv.org/abs/2611.37274)

    Intern-Med 是一个医学专用语言模型，通过大规模构建按步骤划分的训练数据，并采用 MedState-GPO 强化学习算法根据每个推理步骤的贡献进行步骤级信用分配，从而结构化地优化临床推理能力。

    

    临床推理本质上是结构化的：医生收集证据、形成假设、比较各种备选方案，并在不确定性下做出决策。然而，大多数对大语言模型进行医学专业化的方法将推理视为扁平的文本，仅在轨迹层面进行监督和优化。我们提出了 Intern-Med，一个从 Intern-S2-Preview 初始化、通过渐进式流程开发的医学专用语言模型，该流程为监督和优化两个环节都引入了结构。我们没有修改底层架构，而是大规模构建了知识完备、按步骤划分的训练数据，并采用 MedState-GPO 来优化医学推理——这是一种强化学习算法，它依据特定提示的临床检查点来追踪采样响应的推理状态，并根据每个步骤对推理进展的贡献分配步骤级信用。在 MedBench 这一综合基准上（摘要在此处被截断）……

    arXiv:2611.37274v1 Announce Type: cross  Abstract: Clinical reasoning is inherently structured: physicians gather evidence, form hypotheses, compare alternatives, and commit to decisions under uncertainty. Yet most approaches to medical specialization of large language models treat reasoning as flat text, supervising and optimizing it only at the trajectory level. We present Intern-Med, a medicine-specialized language model initialized from Intern-S2-Preview and developed through a progressive pipeline that brings structure to both supervision and optimization. Rather than modifying the underlying architecture, we construct knowledge-complete, step-delimited training data at scale, and optimize medical reasoning with MedState-GPO, a reinforcement learning algorithm that tracks the reasoning state of sampled responses against prompt-specific clinical checkpoints and assigns step-level credit according to each step's contribution to reasoning progress. On MedBench, a comprehensive benchm
    
[^53]: 共享KV头、滑动窗口与词表规模：LLaMA 7B、Mistral 7B与Qwen2.5-7B的显存与检索权衡实测

    Shared KV Heads, Sliding Windows, and Vocabulary Size: Measured Memory and Retrieval Trade-offs in LLaMA 7B, Mistral 7B, and Qwen2.5-7B

    [https://arxiv.org/abs/2611.37273](https://arxiv.org/abs/2611.37273)

    该研究在16 GB T4 GPU上实测了LLaMA 7B、Mistral 7B与Qwen2.5-7B在KV头数量、滑动窗口和词表规模三项设计选择上的显存与检索权衡，并证明Mistral的4,096 token滑动窗口正是其长距离检索失败的直接原因。

    

    三种广泛使用的7B级语言模型——原始LLaMA 7B、Mistral 7B v0.1和Qwen2.5-7B——在三项决定小GPU能容纳什么的设计选择上有所不同：注意力层保留的键值（KV）头数量（分别为32、8和4）、注意力是否限制在滑动窗口内（Mistral为4,096个token），以及词表大小（32,000对151,643个token）。我们在一块16 GB T4 GPU上测量了每项选择的后果。(1) Mistral的passkey检索止步于窗口边界。在134次试验中，密钥被放置在距提示末尾3,600至4,600个token处，Mistral在密钥位于4,089个token以内的全部72次试验中均成功检索，而在密钥位于4,098个token或更远的62次试验中全部失败。使用相同权重并关闭窗口后，在8K token提示的每个测试位置检索均成功，因此是该掩码造成了限制；在16K和32K token时，无窗口模型完全失败，而带窗口的模型……

    arXiv:2611.37273v1 Announce Type: new  Abstract: Three widely used 7B-class language models, original LLaMA 7B, Mistral 7B v0.1, and Qwen2.5-7B, differ in three design choices that decide what fits on a small GPU: how many key-value (KV) heads the attention layers keep (32, 8, and 4), whether attention is limited to a sliding window (4,096 tokens in Mistral), and how large the vocabulary is (32,000 versus 151,643 tokens). We measure the consequences of each choice on one 16 GB T4 GPU. (1) Passkey retrieval in Mistral stops at the window. In 134 trials with the key placed 3,600 to 4,600 tokens from the end of the prompt, Mistral retrieved it in all 72 trials where it lay within 4,089 tokens and in none of the 62 trials where it lay 4,098 or more tokens away. With the same weights and the window turned off, retrieval succeeds at every tested position in 8K-token prompts, so the mask causes the limit; at 16K and 32K tokens the window-free model fails completely, while the windowed model s
    
[^54]: RoDeL：面向上下文蒸馏的角色解耦学习

    RoDeL: Role-Decoupled Learning for Context Distillation

    [https://arxiv.org/abs/2611.37263](https://arxiv.org/abs/2611.37263)

    RoDeL提出将上下文蒸馏中相互依赖的教师和学生两个角色解耦为冻结基础模型上的两个独立适配器（可顺序或同时更新）并引入SR-GRPO训练教师，实现了两个角色的协同演进。

    

    上下文蒸馏将大语言模型（LLM）的token记忆（例如上下文中的文档）转换为存储在模型参数中的参数化记忆。它涉及两个角色：教师，其上下文中包含该文档并回答关于它的合成问题；学生，则通过读取从这些答案中蒸馏出的记忆来回答新问题。这两个角色相互依赖，但现有方法最多只训练其中一个角色，或者通过共享参数同时训练两者。我们提出RoDeL（角色解耦学习），它在冻结的基础模型上将教师和学生作为两个独立的适配器进行训练，从而使两个角色能够共同演进。RoDeL有两种变体：RoDeL-Seq按顺序更新两个适配器，在角色之间交替进行；RoDeL-Sim则在同一个训练步骤中同时更新两个适配器。为了训练教师，我们引入了学生中继的群体相对策略优化（SR-GRPO）：……（摘要在此处被截断）

    arXiv:2611.37263v1 Announce Type: new  Abstract: Context distillation converts the token memory of large language models (LLMs), such as a document in the context, into parametric memory stored in model parameters. It involves two roles: a teacher, which has the document in its context and answers synthetic questions about it, and a student, which answers new questions by reading the memory distilled from these answers. The two roles depend on each other, but existing methods train at most one of them, or both through shared parameters. We propose RoDeL (Role-Decoupled Learning), which trains the teacher and the student as two separate adapters on a frozen base model so that the two roles co-evolve. RoDeL has two variants: RoDeL-Seq updates the two adapters sequentially, alternating between the roles, and RoDeL-Sim updates them simultaneously, in the same training step. To train the teacher, we introduce student-relayed Group Relative Policy Optimization (SR-GRPO): each of several answ
    
[^55]: 语言模型中局部几何的语言特征

    Linguistic Features of Local Geometry in Language Models

    [https://arxiv.org/abs/2611.37257](https://arxiv.org/abs/2611.37257)

    该论文提出相对于固定参考集估计逐点内在维度的方法，揭示了语言模型各层局部几何与语言特征的关系：早期层几何与表层属性关联最强，而名词组合、代词、主语依存和动词结构等句法特征在中间层最为突出。

    

    内在维度刻画了语言模型表示的有效复杂性，但数据集层面的估计掩盖了不同输入之间的变化，也使得难以联合考察多种语言属性。我们通过相对于一个固定参考集估计逐点内在维度，并将其与可解释的表层、形态句法和句法特征相关联，来解决这一局限。在Pythia、Qwen和Apertus模型上，简洁的语言特征轮廓能够在每个分析深度预测逐点内在维度，且最强的关系始终出现在中间层。早期层的几何更多与表层属性相关，而名词组合、代词、主语依存关系和动词结构则在中间层和较深层次变得更加突出。这些模式在不同的ID估计器、邻域大小以及输入长度和词汇频率的控制下均保持稳定。我们的发现表明……（原文摘要在此处被截断）

    arXiv:2611.37257v1 Announce Type: new  Abstract: Intrinsic dimensionality (ID) describes the effective complexity of language-model representations, but dataset-level estimates obscure variation across individual inputs and make it difficult to examine multiple linguistic properties jointly. We address this limitation by estimating pointwise ID relative to a fixed reference set and relating it to interpretable surface, morphosyntactic, and syntactic features. Across Pythia, Qwen, and Apertus, compact linguistic profiles predict pointwise ID at every analysed depth, with the strongest relationship consistently emerging in intermediate layers. Early-layer geometry is more closely associated with surface properties, whereas nominal composition, pronouns, subject dependencies, and verbal structure become more prominent at intermediate and later depths. These patterns persist across ID estimators, neighbourhood sizes, and controls for input length and lexical frequency. Our findings show th
    
[^56]: 无需句法标注测量语序灵活性

    Measuring Word-Order Flexibility Without Syntactic Annotations

    [https://arxiv.org/abs/2611.37256](https://arxiv.org/abs/2611.37256)

    本文提出了一种无需句法标注的语料库驱动指标“词对不对称性”来测量语言的语序灵活性，该指标与现有基于标注和类型学的指标显著相关，且仅需约一千个句子即可获得可靠估计。

    

    不同语言在语序上表现出不同程度的灵活性。使用句法标注来测量这种灵活性的指标在适用性上存在局限。我们提出了词对不对称性，这是一种无需标注的语料库驱动指标。我们将该指标与现有的基于标注和基于类型学的指标进行对比验证，发现它（1）与两者均显著相关，并且（2）比受先前基于打乱方法启发的无标注指标具有更强的相关性。我们还研究了词对不对称性在不同数据规模、领域和参数设置下的表现，结果表明仅需一千个句子即可获得可靠的估计。

    arXiv:2611.37256v1 Announce Type: new  Abstract: Languages exhibit different levels of flexibility regarding word order. Metrics that use syntactic annotations to measure this flexibility are limited in their applicability. We propose word-pair asymmetry, a corpus-driven metric that does not require annotations. We validate this metric against existing annotation- and typology-based metrics, finding that it (1) correlates significantly with both, and (2) correlates more strongly than an annotation-free metric inspired by previous shuffling-based approaches. We also investigate how word-pair asymmetry behaves across data sizes, domains, and parameters, showing that reliable estimates can be obtained with as few as a thousand sentences.
    
[^57]: 先自训练，再购买：跨数据集偏移下仇恨言论分类器的预算约束适配

    Self-Train, Then Buy: Budgeted Adaptation of Hate-Speech Classifiers under Cross-Dataset Shift

    [https://arxiv.org/abs/2611.37244](https://arxiv.org/abs/2611.37244)

    该论文提出“先自训练、后购买”的预算约束适配策略，证明在 LLaMA-3 高置信度伪标签上微调可将跨数据集仇恨言论分类的平均 ROC AUC 从 0.672 提升至 0.861，并系统回答了何时以及如何将昂贵的人工标注与 LLM 监督相结合以获得最优性价比。

    

    仇恨言论分类器在跨数据集偏移的情况下往往表现不佳。领域自适应通常依赖于对目标域样例进行昂贵的人工标注。我们探究的核心问题是：人工标注在什么情况下能比大语言模型（LLM）生成的伪标签带来额外价值，以及如何将这两种监督来源结合起来。我们考虑了六种跨数据集自适应场景：即在 Davidson、HatEval 和 HateXplain 三个数据集之间进行迁移，每个数据集轮流作为源域和目标域。在每种场景中，先在源数据集上训练 BERT 分类器，再使用 LLM 生成的标签、人工标注或两者的组合将其适配到目标数据集。实验表明，在 LLaMA-3 的高置信度预测标签上微调经源域训练的 BERT，可将平均目标域 ROC AUC 从 0.672 提升至 0.861。我们还评估了混合适配流程：先利用基于 LLM 的监督对 BERT 进行适配，随后引入人工标注的目标域样例批次，这些样例通过随机选取、依据 BERT 或 LLaMA（摘要在此处截断）……

    arXiv:2611.37244v1 Announce Type: new  Abstract: Hate-speech classifiers often perform poorly under cross-dataset shift. Domain adaptation typically relies on costly human annotation of target examples. We ask when human annotation adds value beyond pseudo-labels from large language models (LLMs) and how to combine the two sources of supervision. We consider six cross-dataset adaptation scenarios: transfers among Davidson, HatEval, and HateXplain, with each dataset serving in turn as source and target. In each scenario, a BERT classifier is trained on the source dataset and adapted to the target dataset using LLM-generated labels, human annotations, or both. Fine-tuning the source-trained BERT on LLaMA-3's high-confidence predicted labels raises the mean target ROC AUC from 0.672 to 0.861. We evaluate hybrid adaptation procedures that first adapt BERT using LLM-based supervision and then incorporate batches of human-labeled target examples selected randomly, according to BERT or LLaMA 
    
[^58]: VESTIGE：去标识化在多语言医疗交流中遗留下什么

    VESTIGE: What De-identification Leaves Behind in Multilingual Healthcare Communication

    [https://arxiv.org/abs/2611.37235](https://arxiv.org/abs/2611.37235)

    VESTIGE是一个包含508份德、法、英三语合成医疗文档的多语言基准数据集，通过基于GDPR和HIPAA的多维风险档案来评估医疗文本自动去标识化效果并审计重识别风险。

    

    我们提出了VESTIGE，这是一个多语言基准数据集，用于评估医疗相关自由文本的自动化去标识化效果并审计重识别风险。该数据集包含508份德语、法语和英语的合成文档，涵盖门诊护理中八种临床相关文体（如医疗口述记录、咨询助理对话），通过两阶段大语言模型流水线生成：首先对文档内容的结构化蓝图进行采样，然后在文体和语言特定的风格约束下将其渲染为自然语言。所有文档均标注了直接（PII）和间接（IPI）标识符跨度（标注者间一致性IAA的alpha值分别为0.91和0.58），并且每种标识符类型都被赋予了一个基于GDPR和HIPAA的多维度重识别风险档案。我们报告了基线去标识化性能F1 = 0.72，并展示了一个原型工具，该工具将遗漏的标识符与其风险档案相关联以支持后续审计工作。

    arXiv:2611.37235v1 Announce Type: cross  Abstract: We present VESTIGE, a multilingual benchmark for evaluating automated de-identification and auditing re-identification risk in healthcare-related free text. The dataset comprises 508 synthetic documents in German, French, and English across eight clinically relevant genres in ambulatory care (e.g., medical dictation, consultation-assistant dialogue), generated via a two-stage LLM pipeline: a structured blueprint of the document content is sampled, then rendered into natural language under genre- and language-specific style constraints. All documents are annotated with direct (PII) and indirect (IPI) identifier spans (IAA with alpha = 0.91 and alpha = 0.58, respectively), and each identifier type is assigned a multi-dimensional re-identification risk profile grounded in GDPR and HIPAA. We report baseline de-identification performance of F1 = 0.72 and present a prototype tool that links missed identifiers to their risk profiles to suppor
    
[^59]: 量化并弥合日语TTS中口语—书面语词汇鸿沟：基于大规模注音引导的语音合成

    Quantifying and Bridging the Spoken--Written Vocabulary Gap in Japanese TTS with Large-Scale Ruby-Guided Speech Synthesis

    [https://arxiv.org/abs/2611.37197](https://arxiv.org/abs/2611.37197)

    该研究首次量化了日语中书面语与口语词汇的显著差距，并构建了由注音（振假名）引导的教师模型合成的13.9万小时HardToRead（HTR）大规模数据集，专门用于教会TTS模型正确朗读口语中罕见、难以推断读音的汉字词。

    

    文本转语音（TTS）模型从带转录文本的语音中学习发音，但必须朗读书面文本，而书面文本中的词汇在语音中往往十分罕见。这种差距在日语中尤为严重，因为许多书面汉字词很少在口语中出现，且难以从字形推断读音。我们量化了这一差距，并利用大规模合成语音加以弥合。通过对比24.7万小时播客转录文本与书面文本，我们发现同等规模下书面文本中不重复汉字词的数量几乎是口语的两倍，且9.4%含汉字的书面句子包含在播客中出现不足十次的词汇。我们的初步实验表明，困难读音需要每个词数百次的曝光才能被学会。因此，我们构建了HardToRead（HTR）数据集：包含13.9万小时（5900万条经核验的语句），涵盖12.6万个“口语罕见、书面高频”且被基础模型误读的词—读音对，全部由给定正确读音的注音引导教师模型合成。在SpeechFreq-Yomi这一包含15,150个句子的发音评测基准上……（摘要此处截断）

    arXiv:2611.37197v1 Announce Type: new  Abstract: Text-to-speech (TTS) models learn pronunciation from transcribed speech but must read written text, whose vocabulary is often rare in speech. This gap is especially severe in Japanese, where many written kanji words are rarely spoken and hard to read from their characters. We quantify this gap and bridge it with large-scale synthetic speech. Comparing 247k hours of podcast transcripts with written text, we find nearly twice as many distinct kanji words in writing at equal size, and 9.4% of written sentences with kanji contain a word seen fewer than ten times in podcasts. Our pilot experiment shows that difficult readings require hundreds of exposures per word. We therefore build the HardToRead (HTR) Dataset: 139k hours (59M verified utterances) covering 126k speech-rare, writing-frequent word-reading pairs misread by the base model, synthesized by a ruby-guided teacher given each reading. On SpeechFreq-Yomi, our 15,150-sentence pronuncia
    
[^60]: 迷失于翻译，寻获于其他基准：面向自然语言推理的跨任务迁移

    Lost in Translation, Found in Other Benchmarks: Cross-Task Transfer for Natural Language Inference

    [https://arxiv.org/abs/2611.37176](https://arxiv.org/abs/2611.37176)

    该论文提出通过重新利用目标语言已有的标注任务来构建本土NLI基准，而非翻译英语数据，并据此创建了包含161K训练对和12.6K测试对的希伯来语本土NLI基准HENTAILMENT，用于研究本土与翻译NLI数据间的跨任务迁移。

    

    自然语言推理（NLI）被广泛用于评估语言理解能力，然而在许多中等和低资源语言中的评估仍然依赖于从英语翻译而来的基准。尽管翻译可以实现跨语言比较，但它可能无法反映本土语言和文化的细微差别。我们提出了一种替代方案：通过重新利用目标语言中已有的标注任务来构建NLI基准，而不是翻译英语NLI示例。我们的流程从本土任务标注中合成前提-假设对，生成经LLM过滤的基于规则的矛盾样本，并使用语义相似度选择中性样本对。我们将该方法应用于五个现有的希伯来语数据集，推出了HENTAILMENT——一个本土希伯来语NLI基准，包含161K个训练和开发样本对以及12.6K个测试样本对。我们利用该基准来检验本土与翻译NLI数据之间的双向迁移，并在其上进行微调（摘要至此截断）。

    arXiv:2611.37176v1 Announce Type: new  Abstract: Natural language inference (NLI) is widely used to evaluate language understanding, yet evaluation in many mid- and low-resource languages still relies on benchmarks translated from English. Although translation enables cross-lingual comparison, it may fail to reflect the native linguistic and cultural nuances. We propose an alternative: construct NLI benchmarks by repurposing existing annotated tasks in the target language, rather than translating English NLI examples. Our pipeline synthesizes premise-hypothesis pairs from native task annotations, generates rule-based contradictions filtered by an LLM, and selects neutral pairs using semantic similarity. Applying this approach to five existing Hebrew datasets, we introduce HENTAILMENT, a native Hebrew NLI benchmark comprising 161K training and development pairs and 12.6K test pairs. We use it to examine transfer between native and translated NLI data in both directions. Fine-tuning on H
    
[^61]: 分辨率盲区：代理指标与LLM评审如何在低资源7B微调中掩盖遗忘并拒绝帕累托更优模型

    The Resolution Blind Spot: How Proxy Metrics and LLM-as-a-Judge Mask Forgetting and Reject Pareto-Superior Models in Low-Resource 7B Fine-Tuning

    [https://arxiv.org/abs/2611.37140](https://arxiv.org/abs/2611.37140)

    论文通过审计发现开放式代理指标和LLM评审会掩盖低资源7B微调中统计显著的灾难性遗忘（在C-Eval/CMMLU客观题上损失2.43-3.75个百分点），并提出应从基线重新训练并配合基于事实验证的LLM门控来获得帕累托更优的模型。

    

    从业者在消费级8GB GPU上适配7B规模语言模型时，通常反复进行合成数据生成、4位QLoRA微调以及成对式LLM评审（LLM-as-a-Judge）评估。通过对一条包含10个检查点的中文计算机科学领域适配流水线（Qwen2.5-7B-Instruct）以及一次涉及24,170个文本块的检索升级（bge-small升级至bge-large）进行取证式审计，我们发现了一个复合型“分辨率盲区”：（1）开放式代理指标奖励教科书式的风格模仿，却掩盖了统计显著的灾难性遗忘——在来自C-Eval和CMMLU的1,359道未受污染的客观计算机科学/人工智能题目上，全部六个链式的r=8、有效批次为1的适配器相比基线模型损失2.43至3.75个百分点（从70.86%降至67.11%-68.43%，精确McNemar检验p≤0.039；在计算机网络领域最多损失12.3个百分点），并出现高达14.9个百分点的格式合规性漂移。（2）从基线模型重新训练，采用r=16、有效批次8以及基于事实验证的LLM门控（2,794个已验证样本对）……

    arXiv:2611.37140v1 Announce Type: new  Abstract: Practitioners adapting 7B-scale language models on consumer 8 GB GPUs routinely iterate through synthetic data generation, 4-bit QLoRA fine-tuning, and pairwise LLM-as-a-Judge evaluation. Through a forensic audit of a 10-checkpoint Chinese CS domain-adaptation pipeline (Qwen2.5-7B-Instruct) and a 24,170-chunk retrieval upgrade (bge-small to bge-large), we uncover a compound Resolution Blind Spot: (1) Open-ended proxies reward textbook style mimicry while masking statistically significant catastrophic forgetting on 1,359 uncontaminated objective CS/AI questions from C-Eval and CMMLU: all six chained r=8, effective-batch-1 adapters lose -2.43 to -3.75 percentage points (pp) vs. base (70.86% to 67.11%-68.43%, exact McNemar p <= 0.039; up to -12.3 pp on Computer Networks) and suffer up to -14.9 pp format-compliance drift. (2) Retraining fresh from base with r=16, effective batch 8, and a grounded LLM verification gate (2,794 verified pairs) 
    
[^62]: RumorGuard：一种基于不变性理据引导的图对比学习鲁棒谣言检测方法

    RumorGuard: An Invariant Rationale Guided Graph Contrastive Learning Approach for Robust Rumor Detection

    [https://arxiv.org/abs/2611.37126](https://arxiv.org/abs/2611.37126)

    RumorGuard通过理据不变性生成器识别谣言传播图中的关键节点并构建理据感知的增强视图，生成高质量对比学习样本，从而提升谣言检测的鲁棒性。

    

    图对比学习（GCL）通过利用图增强技术，在谣言检测任务中取得了优异的性能。现有的视图生成策略大致可分为两类：随机增强，其可能扭曲关键的语义信息；以及知识引导增强，其可能引入损害模型性能的归纳偏置。为了解决这些局限性，我们提出了RumorGuard，一个基于理据充分性和独立性原则的谣言检测框架。具体而言，RumorGuard采用一个理据不变性生成器来识别谣言传播图中的显著节点，并构建理据感知的增强视图用于对比学习。这一设计能够有效生成高质量的正负样本对，促进更具判别性的表示学习。通过聚焦于信息丰富的节点并过滤掉结构和语义噪声，RumorGuard提升了……

    arXiv:2611.37126v1 Announce Type: new  Abstract: Graph contrastive learning (GCL) has achieved strong performance in rumor detection by leveraging graph augmentation. Existing view-generation strategies generally fall into two categories: random augmentation, which risks distorting critical semantic information, and knowledge-guided augmentation, which may introduce inductive biases that degrade model performance. To address these limitations, we propose RumorGuard, a rumor detection framework grounded in the principles of rationale sufficiency and independence. Specifically, RumorGuard employs a rationale-invariant generator to identify salient nodes within rumor propagation graphs and construct rationale-aware augmented views for contrastive learning. This design effectively produces high-quality positive and negative pairs, facilitating more discriminative representation learning. By focusing on informative nodes while filtering out structural and semantic noise, RumorGuard improves
    
[^63]: EvidenceAgentBench：基于量规评分的大语言模型智能体临床证据综合能力评估

    EvidenceAgentBench: rubric-scored evaluation of LLM agents on clinical evidence synthesis

    [https://arxiv.org/abs/2611.37125](https://arxiv.org/abs/2611.37125)

    该论文提出了 EvidenceAgentBench，一个基于逐项量规评分的基准，利用训练截止日期之后发表的最新 Cochrane 系统综述，评估大语言模型检索智能体在临床证据综合中的准确性与证据确定性表述能力，并发现不同智能体之间存在显著差异。

    

    临床医生越来越多地向语言模型询问关于某种治疗方法的证据怎么说，而能够检索文献的智能体如今已具备实用可行性。然而，这些智能体的回答是否与当前可得的最佳证据综合相符，以及是否正确表述了证据的确定性，却很少被测量。EvidenceAgentBench 是一个基准测试，包含来自 2026 年 7 月至 10 月间发表的 50 篇 Cochrane 系统综述的 65 个临床 PICO 问题，这些综述比主要商业模型公开的训练截止日期更新。智能体检索 PubMed 和 Europe PMC 并提交结构化答案，由 LLM 评审根据逐题定制的量规逐条标准打分：效应方向、效应估计值、GRADE 确定性及其表述、危害，以及针对未检索到引文和过度断言等问题的扣分。所有推理与评分均在本地运行。对于四个开源权重智能体（780 次 Open 和 160 次 Clean-room 运行），在能够找到相应综述的情况下，Open 平均得分为 0.839 到 0.895；没有一对智能体能够……（原文在此处截断）

    arXiv:2611.37125v1 Announce Type: cross  Abstract: Clinicians increasingly ask language models what the evidence says about a treatment, and agents that search the literature are now practical. Whether their answers match the best available synthesis, and state its certainty correctly, is rarely measured. EvidenceAgentBench is a benchmark of 65 clinical PICO questions from 50 Cochrane systematic reviews published between July and October 2026, newer than the published training cut-offs of major commercial models. An agent searches PubMed and Europe PMC and submits a structured answer, which an LLM judge grades criterion by criterion against an item-specific rubric: direction, estimate, GRADE certainty and its wording, harms, and penalties such as unretrieved citations and overclaiming. All inference and grading run locally. For four open-weight agents (780 Open and 160 Clean-room rollouts), mean Open scores, where the review can be found, were 0.839 to 0.895; no pair of agents could be
    
[^64]: KwaiSQL：面向增强文本到SQL生成的偏好优化选择

    KwaiSQL: Preference-Optimized Selection for Enhanced Text-to-SQL Generation

    [https://arxiv.org/abs/2611.37106](https://arxiv.org/abs/2611.37106)

    该研究发现在生成与选择共享同一模型时，对候选查询选择进行偏好学习可以通过共享参数反哺生成能力，在BIRD Dev上将生成任务的pass@16从81.79%提升至82.83%。

    

    arXiv:2611.37106v1 公告类型: new 摘要：文本到SQL系统日益将候选生成与查询选择相结合。当这两个角色共享同一个模型时，学习选择更好的查询是否也能改进生成？这两项任务都需要判断SQL操作在多大程度上忠实地表达了自然语言问题，这使得候选比较成为生成任务的潜在监督来源。我们通过训练一个同时承担SQL生成与选择角色的共享模型来研究这种联系。从一个通过执行奖励训练的工具使用生成器出发，我们对候选选择应用偏好学习，并将所得的检查点同时用于两种角色。我们分析了选择更新如何通过共享参数使生成受益，并使用相同的工具和采样设置在选择之前评估生成的候选池。在BIRD Dev基准上，选择偏好训练将仅生成任务的pass@16从81.79%提升至82.83%，提高了……

    arXiv:2611.37106v1 Announce Type: new  Abstract: Text-to-SQL systems increasingly combine candidate generation with query selection. When these two roles share a model, can learning to select better queries also improve generation? Both tasks require judging how faithfully SQL operations express a natural-language question, making candidate comparison a potential source of supervision for generation. We investigate this connection by training a shared model for SQL generation and selection. Starting from a tool-using generator trained with execution rewards, we apply preference learning to candidate selection and use the resulting checkpoint for both roles. We analyze how selection updates can benefit generation through shared parameters and evaluate the generated candidate pools before selection, using the same tools and sampling settings. On BIRD Dev, selection preference training raises generation-only pass@16 from 81.79% to 82.83%, increasing the coverage of questions with at least
    
[^65]: Babelfish：在同步语音翻译中平衡质量与延迟

    Babelfish: Balancing Quality and Latency in SimulST

    [https://arxiv.org/abs/2611.37088](https://arxiv.org/abs/2611.37088)

    Babelfish 是一个基于 Qwen3-Omni 微调的开源端到端同步语音翻译模型，其创新在于通过离线模型对逐段变长音频前缀的评分变化自动推导流式监督信号，无需外部对齐工具即可同时生成译文和发射时机的伪标签训练数据，从而在不牺牲质量的前提下实现低延迟的英中双向同声传译。

    

    同步语音翻译需要在不完整的语音输入下决定何时开始翻译以及输出什么内容。我们提出了 Babelfish，一个面向英译中和中译英同步语音到文本翻译的开源端到端模型，由 Qwen3-Omni-30B-A3B-Instruct 微调而来。我们的核心思想是从离线模型中推导流式监督信号：Qwen3-Omni 在逐渐变长的音频前缀条件下对教师生成的译文进行评分，这些评分的变化指示了观测到的语音何时足以支撑目标内容的翻译。我们利用这些信号构建前缀对前缀（P2P）训练数据，无需外部对齐工具，同时对译文和发射时间使用伪标签。在推理阶段，Babelfish 以 320 毫秒为单位处理语音，并在每个片段后选择输出翻译 token 或继续等待，无需语音活动检测或独立的读/写策略。（注：摘要原文在此处被截断）

    arXiv:2611.37088v1 Announce Type: new  Abstract: Simultaneous speech translation requires deciding both when to translate and what to output from an incomplete speech input. We present Babelfish, an open end-to-end model for English-to-Chinese and Chinese-to-English simultaneous speech-to-text translation, fine-tuned from Qwen3-Omni-30B-A3B-Instruct. Our key idea is to derive streaming supervision from an offline model: Qwen3-Omni scores teacher-generated translations conditioned on progressively longer audio prefixes, and changes in these scores indicate when target content is likely to be supported by the observed speech. We use these signals to construct prefix-to-prefix (P2P) training data without external alignment tools, using pseudo-labels for both translations and emission times. At inference time, Babelfish processes speech in 320 ms chunks and either emits translation tokens or waits after each chunk, without voice activity detection or a separate read/write policy. A bounded
    
[^66]: 从自然语言互联网数据中挖掘因果关系

    Mining Natural Language Internet Data for Causality

    [https://arxiv.org/abs/2611.37077](https://arxiv.org/abs/2611.37077)

    本文提出一个模块化流水线，从Reddit r/science社区的80余万条帖子标题中提取因果论断与反驳论断，并构建大规模层次化因果论断图，从而以自然语言背景知识辅助约束因果发现。

    

    仅凭观测数据往往无法区分相互竞争的因果结构。背景知识可以帮助约束因果发现，并为因果假设的构建与评估提供依据。然而，这些知识大多以自然语言形式表达，其中因果关系是以论断而非既定事实的形式呈现的。这些论断可能不完整、相互冲突，且表达的具体程度各不相同。我们提出了一个大规模的因果论断层次图，使这些信息可以被访问，而不强制采用单一的因果模型。我们提出了一个模块化流水线，用于从Reddit r/science社区的807,335条帖子标题中构建该图。该流水线提取因果论断与反驳论断，将事件描述规范化为自包含的表示，并在不同的抽象层次上分层组织相关事件。每个论断都保留其文本内容……

    arXiv:2611.37077v1 Announce Type: new  Abstract: Observational data alone often cannot distinguish between competing causal structures. Background knowledge can help constrain causal discovery and inform the formulation and evaluation of causal hypotheses. Much of this knowledge, however, is expressed in natural language, where causal relationships are reported as claims rather than established facts. Such claims may be incomplete, conflicting, and expressed at different levels of specificity. We introduce a large-scale hierarchical graph of causal claims that makes this information accessible without imposing a single causal model. We propose a modular pipeline for constructing the graph from 807335 submission titles from Reddit's r/science community. The pipeline extracts causal claims and counterclaims, canonicalizes event descriptions into self-contained representations, and organizes related events hierarchically at different levels of abstraction. Each claim retains its textual p
    
[^67]: Pub2FedIE：基于公共生物医学适配器预训练的大语言模型高效联邦临床信息抽取

    Pub2FedIE: Public biomedical adapter preparation for efficient federated clinical information extraction with large language models

    [https://arxiv.org/abs/2611.37057](https://arxiv.org/abs/2611.37057)

    提出Pub2FedIE方法，先在公共生物医学NER/RE数据集上通过SFT或聚合感知元学习预训练可复用的LoRA适配器，再进行联邦适配，从而在无需共享原始临床记录的情况下，高效提升大语言模型在私有临床数据上的信息抽取性能。

    

    临床信息抽取（IE）将非结构化的临床叙述文本转化为结构化的患者信息。将大语言模型（LLM）适配于信息抽取任务需要任务特定的标注数据，而这些标注数据难以在不同医疗机构之间汇集。联邦学习使各机构能够在不共享原始临床记录的前提下协同适配LLM。现有方法通常从任务无关的适配器开始，依赖本地标注数据来学习抽取。Pub2FedIE则在公共生物医学命名实体识别（NER）和关系抽取（RE）数据集上预先训练可复用的低秩适配（LoRA）适配器，采用监督微调（SFT）或聚合感知元学习，随后再在私有临床数据上进行联邦适配。我们使用Qwen3.5-9B和Llama-3.1-8B-Instruct模型，在MIMIC-III、MTSamples和UT Physicians数据集上，针对不同的本地训练预算评估了NER和RE性能，并以i2b2作为独立的外部测试集。公共数据预训练提供了……

    arXiv:2611.37057v1 Announce Type: new  Abstract: Clinical information extraction (IE) converts unstructured clinical narratives into structured patient information. Adapting large language models (LLMs) for IE requires task-specific annotations that are difficult to pool across institutions. Federated learning enables collaborative LLM adaptation without sharing raw clinical records. Existing approaches typically start with task-naive adapters and rely on local annotations to learn extraction. Pub2FedIE prepares reusable low-rank adaptation (LoRA) adapters on public biomedical named-entity recognition (NER) and relation extraction (RE) datasets. It uses supervised fine-tuning (SFT) or aggregation-aware meta-learning before federated adaptation on private clinical data. We evaluated NER and RE across local training budgets on MIMIC-III, MTSamples, and UT Physicians with Qwen3.5-9B and Llama-3.1-8B-Instruct. We used i2b2 as an independent external test set. Public preparation provided th
    
[^68]: 面向全模态视频描述的自监督同策略蒸馏

    Self-Supervised On-Policy Distillation for Omni-Modal Video Captioning

    [https://arxiv.org/abs/2611.36990](https://arxiv.org/abs/2611.36990)

    提出SODA框架，利用任务不对称性和信息不对称性，通过自监督同策略蒸馏与双流审计机制，使视频大语言模型无需昂贵标注或外部教师即可自我批判并提升视频描述质量。

    

    视频描述直接反映视频大语言模型的感知能力，使描述的忠实度成为衡量音视频对齐能力的一个有力指标。现有方法通常依赖昂贵的标注或更强的外部教师模型，限制了可扩展性。在本文中，我们转而探索视频大语言模型能否通过自监督方式，利用模型内部已有的结构来改进自身的视频描述。我们的探索基于当前视频大语言模型中观察到的两种不对称性。第一种是任务不对称性：视频描述需要广泛的开放式感知，而问答则将推理收窄至特定维度。第二种是信息不对称性：同一模型在上下文更丰富或音视频输入保真度更高时，推理更为可靠。基于这些观察，我们提出了SODA（基于双流审计的自监督同策略蒸馏），这是一个使视频大语言模型能够批判并改进自身输出的框架……

    arXiv:2611.36990v1 Announce Type: cross  Abstract: Video captioning directly reflects a Video Large Language Model's perception, making caption fidelity a strong proxy for audio-visual grounding. Existing approaches often rely on costly annotations or stronger external teachers, limiting scalability. In this paper, we instead explore whether a VideoLLM can improve its own captions by exploiting structure already present within the model through self-supervision. Our exploration builds on two asymmetries we observe in current VideoLLMs. The first is a task asymmetry: captioning requires broad open-ended perception, whereas question answering narrows reasoning to specific dimensions. The second is an information asymmetry: the same model reasons more reliably with richer context or higher-fidelity audio-visual inputs. Motivated by these observations, we propose SODA (Self-Supervised On-Policy Distillation via Dual-Stream Auditing), a framework that enables a VideoLLM to critique and refi
    
[^69]: 证明之标准杆：精确编译器反馈下 Lean 4 证明的智能体式压缩

    Par for the Proof: Agentic Compression of Lean 4 Proofs under Exact Compiler Feedback

    [https://arxiv.org/abs/2611.36985](https://arxiv.org/abs/2611.36985)

    该论文提出一种由前沿模型生成候选证明、嵌入文件的 Lean 元程序按比赛标准精确测量成本、并以确定性优化器打磨胜出证明的智能体搜索框架，在 60 个问题的基准上实现证明长度减少 80.2%、心跳数减少 83.4%、全部 67 项跨工具链检查通过，且平均每个问题仅花费 2.83 美元。

    

    我们描述了参加 Lean 重构竞技场封闭赛道的方案。在该赛事中，Lean 4 证明必须被重写得更短（更少 token）、检查成本更低（更少心跳数），同时仍能在所有列出的工具链上编译通过，且每个问题的 API 花费不超过 3 美元。我们将该任务视为针对由编译器精确定义的成本所进行的搜索。前沿模型（gpt-6.1-sol）提出候选证明；一个插入目标文件的 Lean 元程序按照比赛的方式测量每个候选证明，其代价仅为详细阐述（elaborate）一个声明，并且只有当新候选在三轴评分上严格更高时，才会替换当前的最优候选。随后，一个确定性的 Lean 优化器通过经过验证的局部重写对胜出证明进行打磨，并由复刻的比赛评分器进行评判。在包含 60 个问题的最终基准测试上，我们的提交在竞技场上获得了 87.88 的综合得分（长度减少 80.2%，心跳数减少 83.4%，全部 67 项跨工具链检查通过），平均每个问题花费 2.83 美元。

    arXiv:2611.36985v1 Announce Type: new  Abstract: We describe our closed-track entry to the Lean Refactor Arena, where Lean 4 proofs must be rewritten to be shorter (fewer tokens) and cheaper to check (fewer heartbeats) while still compiling on every listed toolchain, for at most \$3 of API spend per problem. We treat the task as a search against an exact, compiler-defined cost. A frontier model (gpt-6.1-sol) proposes proofs. A Lean metaprogram inserted into the target file measures each candidate as the competition does, at the cost of elaborating one declaration, and the best candidate so far is replaced only by one with a strictly higher three-axis score. A deterministic Lean optimizer then polishes the winner with verified local rewrites, and a reproduction of the competition scorer judges it. On the 60-problem final benchmark, our submission scores a combined 87.88 on the arena (length -80.2%, heartbeats -83.4%, all 67 cross-toolchain checks passed), at \$2.83 per problem on averag
    
[^70]: 从任务监督到自然语言规则：通过全局解释空间

    From Task Supervision to Natural-Language Rules through Global Explanation Spaces

    [https://arxiv.org/abs/2611.36973](https://arxiv.org/abs/2611.36973)

    该论文通过学习全局解释空间将任务监督信号转化为可解释的条件规则，在ABCD客服意图分类上宏F1达到0.8615（优于TF-IDF的0.6593），并将回归树近似的七条规则用于规则引导的生成，在30个对话中成功29个。

    

    客服回复取决于顾客想要什么以及对话中已经发生了什么。我们学习全局解释空间，使用跨示例共享的命名维度来描述对话状态和响应属性。来自监督式意图分类器的反馈指导输入维度的修订。从示范回复中学习到的映射预测在给定对话状态下应强调哪些响应属性。在六个ABCD客服意图上，修订后的特征达到了0.8615的宏F1分数，而TF-IDF仅为0.6593。在单独的匹配分析中，非线性映射相比使用恒定响应配置文件的排名方式提高了平均倒数排名。为了指导生成，我们用回归树近似原始的岭回归映射，并将其七条从根到叶的路径翻译为条件规则。在共享的事实约束下，规则引导的生成在30个对话中成功完成了29个。

    arXiv:2611.36973v1 Announce Type: new  Abstract: A customer-service reply depends on what the customer wants and what has already happened in the conversation. We learn global explanation spaces that describe dialogue states and response attributes using named dimensions shared across examples. Feedback from a supervised intent classifier guides revisions to the input dimensions. A mapping learned from demonstrated replies predicts which response attributes to emphasize given the dialogue state. On six ABCD customer-service intents, the revised features achieved a macro-F1 of 0.8615, compared with 0.6593 for TF-IDF. Inaseparatematch ing analysis, a nonlinear mapping improved mean reciprocal rank over ranking by a constant response profile. To guide generation, we approximated the original ridge mapping with a regression tree and translated its seven root-to-leaf paths into conditional rules. Under shared factual constraints, rule guided generation succeeded on 29 of 30 dialogues, compa
    
[^71]: 检验多语言情感网络拓扑结构并探究其潜在的效价-唤醒度结构

    Examining Multilingual Emotion Network Topology and Probing Its Underlying Valence-Arousal Structure

    [https://arxiv.org/abs/2611.36951](https://arxiv.org/abs/2611.36951)

    本研究通过分析三个大语言模型中情感词汇表示所构成的网络拓扑，发现模型编码的情感概念语义关系与人类概念相似性高度一致，跨语言情感网络形成内聚的多语言社区，且其底层结构可由效价-唤醒度维度解释。

    

    随着大语言模型（LLMs）与日益广泛且多样化的用户群体进行交互，LLM能否以文化上恰当的方式表征情感概念变得至关重要。我们对基于三个大语言模型（Qwen3-8B、Ministral-3-8B-Base-2512和Gemma-3-12B-pt）中情感状态词汇的词元级表示相似性所构建的单语和多语网络进行了探索性分析。通过对单语网络使用Louvain社区检测算法，我们首先揭示了情感空间结构中语言特异性的差异，并确定情感概念之间编码的语义关系在很大程度上与先前语言学研究所反映的人类概念相似性相符。在跨语言网络中，我们发现网络呈现出内聚的、概念上相关的多语言情感社区。为了更好地理解我们的网络结果，我们随后考察了这些模型在多大程度上编码了语言特异性的效价与唤醒度（注：原摘要在此处截断）。

    arXiv:2611.36951v1 Announce Type: new  Abstract: As large language models (LLMs) interact with an increasingly wide and diverse group of users, it is critical that LLMs represent emotion concepts in culturally appropriate ways. We conduct an exploratory analysis on monolingual and multilingual networks based on similarity between token-level representations of affective state terms in three LLMs: Qwen3-8B, Ministral-3-8B-Base-2512 and Gemma-3-12B-pt. Using Louvain community detection on monolingual networks, we first surface language-specific differences in emotion space structure, and determine that the semantic relationships encoded between emotion concepts largely match human conceptual similarities reflected in prior linguistic work. In cross-lingual networks, we find that networks show cohesive, conceptually related multilingual emotion communities. In order to better understand our network results, we then examine to what extent these models encode language-specific valence and a
    
[^72]: 所有模型都是多模态的吗？线性桥接仅在模型自身的训练子空间内部连接冻结模型，而非子空间之外

    Are All Models Multimodal? Linear Bridges Connect Frozen Models Within, Not Outside, Their Training Subspaces

    [https://arxiv.org/abs/2611.36942](https://arxiv.org/abs/2611.36942)

    该研究发现冻结的独立训练模型之间可以通过线性桥接（如闭式最小二乘或单个归一化线性层）实现跨模态、跨模型家族的直接连接，但这种线性关系仅在模型各自的训练子空间内部成立。

    

    将新的输入模态或新的语言模型接入已有系统，通常需要为每一对模型单独训练一个连接器。如果独立训练的模型的输入嵌入空间是线性相关的，那么连接器就可以通过闭式解直接计算或被复用。我们在三组实验中测试了这一假设，其中所有编码器和语言模型均保持冻结：(1) 通过闭式最小二乘加上一个半径标量，将词汇嵌入跨模型家族、分词器和宽度移植到冻结的目标模型中，在零梯度更新的情况下保留高达77.48%的PIQA性能（未修改模型为78.73%）；(2) 从冻结的语音编码器到冻结的语言模型之间仅用一个归一化线性层，不使用帧堆叠、不引入隐藏非线性，在LibriSpeech上训练后，将Whisper-Small接入Gemma-3-4B-IT达到了2.98% / 7.31%的词错误率（clean / other），优于零样本使用Whisper-Small自身解码器的结果（4.05% / 8.36%）；(3) 将语音适配器与语言模型级联……

    arXiv:2611.36942v1 Announce Type: cross  Abstract: Connecting a new input modality or a new language model normally requires training a connector for each pair. If the input-embedding spaces of independently trained models are linearly related, connectors could be computed in closed form or reused. We test this hypothesis across three experiments with all encoders and language models frozen: (1) transplanting vocabulary embeddings across model families, tokenizers, and widths into a frozen target via closed-form least squares plus one radius scalar retains up to 77.48% PIQA (vs. 78.73% unmodified) with zero gradient steps; (2) a single normalized linear layer from a frozen speech encoder into a frozen language model, with no frame stacking and no hidden nonlinearity, trained on LibriSpeech, reaches 2.98% / 7.31% word error rate (clean / other) from Whisper-Small into Gemma-3-4B-IT, below Whisper-Small's own decoder used zero-shot (4.05% / 8.36%); (3) chaining a speech adapter with a li
    
[^73]: 分析大语言模型在日语焦点助词推理任务上的表现

    Analyzing Large Language Models on Japanese Focus Particle Inference

    [https://arxiv.org/abs/2611.36939](https://arxiv.org/abs/2611.36939)

    本文提出了专门针对日语焦点助词（如"mo"和"shika"）构建的自然语言推理数据集 FoNLI，用以评估大语言模型对焦点助词引起的细微语义差异的理解能力。

    

    日语中的焦点助词，如 mo（“也”）和 shika（“只有”），会在一组备选项中将语义焦点置于特定成分之上，传达诸如限制、强调或包含等含义。因此，表面构成完全相同的句子，可能仅仅因为焦点助词的有无而得到截然相反的解释。对这类句子进行自然语言推理（NLI）具有挑战性，因为模型不仅需要把握表面上的相似性，还要理解意义上的细微差别。此外，现有的评测资源缺乏足够多涉及焦点助词的实例，难以评估模型在处理多样的词汇组合以及预设等挑战时的鲁棒性。为解决这一问题，我们提出了 FoNLI——一个专门针对日语焦点助词的 NLI 数据集，该数据集通过半自动化生成对现有数据集进行扩展而构建。

    arXiv:2611.36939v1 Announce Type: new  Abstract: Japanese focus particles, such as mo ("also") and shika ("only"), place semantic focus on a particular constituent against a set of alternatives, conveying meanings such as restriction, emphasis, or inclusion. Consequently, sentences that are otherwise identical in their surface composition may receive diametrically opposed interpretations depending solely on the presence or absence of a focus particle. Natural language inference (NLI) for such sentences is challenging, as models must grasp not only surface similarities but also subtle differences in meaning. Furthermore, existing evaluation resources lack sufficient instances involving focus particles, making it difficult to evaluate how robustly models handle diverse lexical combinations and challenges like presupposition. To address this, we introduce FoNLI, an NLI dataset specialized for Japanese focus particles, constructed by expanding an existing dataset through semi-automated gen
    
[^74]: G-Skill：面向智能体强化学习的图基础技能演化框架

    G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2611.36935](https://arxiv.org/abs/2611.36935)

    提出G-Skill框架，将智能体积累的经验表示为持久的任务特定状态转移图，无需额外语言模型生成即可从图结构中提取双粒度的任务技能与步骤技能，并通过新增回合持续就地演化精炼技能。

    

    为大型语言模型智能体配备可复用的技能，能够提升智能体强化学习中的探索能力与泛化能力。然而，现有的技能学习方法通常通过高成本的语言模型生成将轨迹提炼为孤立的技能，并且技能库只能通过整体添加或删除技能来更新，导致跨轨迹的经验未被充分利用，局部缺陷也难以修正。我们提出G-Skill，一种以图为基础的技能演化框架，它将积累的经验表示为持久的、任务特定的状态转移图，而非独立的技能。通过图基础技能构建（Graph-Grounded Skill Construction），G-Skill利用跨回合共享的状态，从图结构中推导出双粒度的任务技能（Task Skills）和步骤技能（Step Skills），而无需额外的语言模型生成。通过技能演化（Skill Evolution），新的回合会不断扩展每个图，使任务级流程和状态级行动经验得以持续就地精炼。

    arXiv:2611.36935v1 Announce Type: new  Abstract: Equipping large language model agents with reusable skills improves exploration and generalization in agentic reinforcement learning. However, existing skill-learning methods typically distill trajectories into isolated skills via costly language-model generation and update the bank only by adding or removing whole skills, leaving cross-trajectory experience underutilized and local flaws hard to revise. We propose G-Skill, a graph-grounded skill evolution framework that represents accumulated experience as persistent task-specific state-transition graphs rather than standalone skills. Through Graph-Grounded Skill Construction, G-Skill exploits shared states across rollouts to derive dual-granularity Task Skills and Step Skills from graph structure without additional language-model generation. Through Skill Evolution, new rollouts expand each graph so task-level procedures and state-level action experience are continually refined in place
    
[^75]: 预测应该读取哪个状态？对状态-预测分离的机制分析

    Which State Should Prediction Read? A Mechanistic Analysis of State-Prediction Separation

    [https://arxiv.org/abs/2611.36917](https://arxiv.org/abs/2611.36917)

    该论文通过将 Transformer 隐藏状态的“存储上下文”与“预测下一词”两项职能分离到独立权重的塔中进行机制分析，揭示了状态头负责记录前一 token、预测头据此匹配检索的分工模式，并据此提出每个预测层都读取最终状态的 Sequential 架构。

    

    在仅解码器的 Transformer 中，每个隐藏状态承担着两项任务：为后续 token 存储上下文信息，以及预测下一个 token。为了分别追踪这两项任务，我们为这两项任务设置了具有独立权重的分离塔。在注意力模式中，我们发现状态头在每个位置记录前一个 token，而预测头则与该记录进行匹配。在消融这些状态头后，我们观察到预测的检索能力比其他预测明显减弱，并且在上下文被破坏后恢复其中一个状态头能够部分恢复该功能。我们的探针实验表明，状态在其所有层中都保留了前一个 token 的信息，而预测在其较后的层中丢失了这一信息。通过限制预测的读取范围并损伤特定层，我们发现预测最依赖于状态的较后层以及距离较远位置的 token。因此，我们设计了 Sequential 架构，其中每个预测层都读取最终状态。在非嵌入参数量和浮点运算量相等的情况下……

    arXiv:2611.36917v1 Announce Type: cross  Abstract: Each hidden state in a decoder-only Transformer does two jobs: it stores context for later tokens and predicts the next token. To trace each job on its own, we give the two jobs separate towers with separate weights. In attention patterns, we find that state heads record the previous token at each position and prediction heads match against that record. Ablating these state heads, we observe that prediction's retrieval weakens more than its other predictions, and restoring one of them after the context is corrupted recovers part of it. Our probes show that state keeps previous-token information through all its layers, while prediction loses it in its later layers. Restricting prediction's reads and lesioning layers, we find that it depends most on later state layers and distant positions. We therefore design Sequential, in which every prediction layer reads the final state. At equal non-embedding parameters and floating-point operation
    
[^76]: 面向知识图谱问答的隐式关系链接

    Implicit Relation Linking for Question Answering over Knowledge Graph

    [https://arxiv.org/abs/2611.36897](https://arxiv.org/abs/2611.36897)

    本文提出ImRL隐式关系链接方法，通过同时在词嵌入空间对齐文本信息和在知识图谱嵌入空间对齐结构信息的新型路径排序模型，将自然语言中的隐式关系短语链接到知识图谱中的关系路径，克服了自然语言歧义性和知识图谱不完整性带来的挑战。

    

    关系链接（RL）是基于知识的问答（KBQA）系统中的重要模块。它旨在将自然语言（NL）中表达的关系链接到知识图谱（KG）中对应的关系。现有方法主要依赖于自然语言和知识图谱之间的文本相似性来建立关系链接。由于自然语言的歧义性和知识图谱的不完整性，自然语言中的许多关系是隐式表达的，可能无法链接到知识图谱中的单个关系，这对现有方法提出了挑战。在本文中，我们提出了一种名为ImRL的隐式关系链接方法，该方法将自然语言中的关系短语链接到知识图谱中的关系路径。为了找到合适的关系路径，我们提出了一种新颖的路径排序模型，该模型不仅在词嵌入空间中对齐文本信息，还在知识图谱嵌入空间中对齐自然语言关系短语与知识图谱关系路径之间的结构信息。此外，我们利用带有注意力机制的门控机制来注入先验知识。

    arXiv:2611.36897v1 Announce Type: new  Abstract: Relation linking (RL) is a vital module in knowledge-based question answering (KBQA) systems. It aims to link the relations expressed in natural language (NL) to the corresponding ones in knowledge graph (KG). Existing methods mainly rely on the textual similarities between NL and KG to build relation links. Due to the ambiguity of NL and the incompleteness of KG, many relations in NL are implicitly expressed, and may not link to a single relation in KG, which challenges the current methods. In this paper, we propose an implicit RL method called ImRL, which links relation phrases in NL to relation paths in KG. To find proper relation paths, we propose a novel path ranking model that aligns not only textual information in the word embedding space but also structural information in the KG embedding space between relation phrases in NL and relation paths in KG. Besides, we leverage a gated mechanism with attention to inject prior knowledge 
    
[^77]: 信以为见：视觉语言模型如何决定相信一张图像

    Believing Is Seeing: How Vision-Language Models Decide to Believe an Image

    [https://arxiv.org/abs/2611.36891](https://arxiv.org/abs/2611.36891)

    本研究通过对八个架构的十一个开源视觉语言模型从输入像素到输出进行多阶段干预，揭示了模型在图像与先验冲突时的决策机制——决策权衡了图像清晰度与先验强度两个独立线索，其中与先验相矛盾物体的清晰度是决定模型是否相信图像的最关键因素。

    

    在回应提示时，视觉语言模型必须同时整合文本与视觉信息，以及自身的先验知识。当图像与模型预期看到的内容相矛盾时，模型往往决定基于其先验来回答，而不是给出基于图像的答案。我们在八个不同架构的十一个开源模型中探究了这一决策是如何做出的。我们衡量了模型在多大程度上偏好基于图像的答案而非基于先验的答案，并从输入像素到输出等多个阶段对该偏好进行干预。我们发现，这一决策权衡了两个独立的线索——图像的清晰程度和先验的强度——并且无论先验是弱还是强，模糊图像都会降低模型对图像的依赖。在图像内部，最重要的是与先验相矛盾的物体：降低该矛盾物体的清晰度可以改变模型的决策，而降低其他同等面积区域的质量则不会产生同样的效果。

    arXiv:2611.36891v1 Announce Type: cross  Abstract: When responding to a prompt, vision-language models must integrate both text and visual information, along with their priors. When the image contradicts what a model expects to see, the model often decides to answer based on its prior, rather than an answer grounded in the image. We explore how this decision is made in eleven open models across eight different architectures. We measure how strongly the model prefers an image-based answer over a prior-based one, and we intervene on this preference at multiple stages from the input pixels to the output. We find that the decision weighs two independent cues, how clear the image is and how strong the prior is, and that blurring the image lowers a model's image reliance whether the prior is weak or strong. Within the image, the aspect that matters most is the object that contradicts the prior. Degrading the contradicting object can change the decision, degrading an equal area elsewhere does
    
[^78]: DSArena：通过人类偏好评估大语言模型作为数据科学智能体

    DSArena: Evaluating LLMs as Data Science Agents through Human Preferences

    [https://arxiv.org/abs/2611.36888](https://arxiv.org/abs/2611.36888)

    该论文提出了DSArena在线平台，首次通过用户提交真实任务、隐藏模型身份的盲评A/B投票及Bradley-Terry统计建模，以人类偏好为核心评估LLM数据科学智能体的表现，并发现用户最看重分析的完整性。

    

    基于大语言模型（LLM）的数据科学智能体在自动化端到端分析工作流程方面展现出强大潜力，但由于现实世界的问题往往是开放式的、很少存在唯一正确解，评估其性能仍然具有挑战性。现有的基准测试主要依赖基于规则的检查或LLM评判者，只能部分反映用户所重视的方面。我们推出了DSArena，一个通过人类偏好来评估大语言模型作为数据科学智能体的在线平台。用户可以提交自己的任务和数据集，并在随机A/B位置中比较两个完整的分析结果，模型身份在投票前保持隐藏。我们对来自779名用户针对12个大语言模型的2,038次投票应用Bradley--Terry估计，发现Claude Opus 5位居排行榜首位，其次是GPT-5.6 Sol和DeepSeek V4.1 Flash。通过分析主观投票理由以及客观的执行与报告特征，我们发现用户最常提及的评价维度是分析的完整性。

    arXiv:2611.36888v1 Announce Type: new  Abstract: Large language model (LLM)-based data science agents show strong potential for automating end-to-end analytical workflows, yet evaluating their performance remains challenging because real-world problems are open-ended and rarely have a single correct solution. Existing benchmarks rely largely on rule-based checks or LLM judges, capturing only a partial view of what users value. We introduce DSArena, an online platform for evaluating LLMs as data science agents through human preferences. Users submit their own tasks and datasets and compare two complete analyses in randomized A/B positions, with model identities hidden until voting. Applying Bradley--Terry estimation to 2,038 votes from 779 users across 12 LLMs, we find that Claude Opus 5 leads the leaderboard, followed by GPT-5.6 Sol and DeepSeek V4.1 Flash. Analyzing both subjective voting reasons and objective execution and report features shows that users most often cite completeness
    
[^79]: OpenTableRAG：通过交互式推理在企业级数据库上进行开放域表格问答

    OpenTableRAG: Open-Domain Table Question Answering over Enterprise-Scale Database through Interactive Reasoning

    [https://arxiv.org/abs/2611.36856](https://arxiv.org/abs/2611.36856)

    OpenTableRAG将表格问答方法从封闭域扩展到开放域，在企业平台约束（禁止全表导出、SQL资源受限）下对生产数据库的真实用户查询实现高效问答，测试集准确率相比Top-1设置提升超过40个百分点。

    

    现有开放域表格问答（OTQA）方法在大型生产数据库上的适用性仍不确定。我们在一个禁止全表导出且SQL执行受资源限制的金融数据平台上研究了OTQA问题。我们提出了OpenTableRAG，将TableRAG从封闭域扩展到平台约束下的开放域表格问答。在生产表格上的真实用户查询评估中，OpenTableRAG在使用GPT-6.1 Terra和Qwen3.8-27B两种模型时，测试集准确率相比Top-1设置提升了超过40个百分点。这些结果证明了在企业级数据库上进行开放域表格问答的可行性。

    arXiv:2611.36856v1 Announce Type: new  Abstract: The applicability of existing open-domain table question answering (OTQA) methods to large production databases remains uncertain. We investigate OTQA in a financial data platform where full-table exports are prohibited, and SQL execution is resource-constrained. We propose OpenTableRAG, extending TableRAG from closed-domain to open-domain table question answering under platform constraints. Evaluated on real user queries over production tables, OpenTableRAG improves test-set accuracy over the Top-1 setting by more than 40 percentage points with both GPT-6.1 Terra and Qwen3.8-27B. The results demonstrate the feasibility of OTQA over enterprise-scale databases.
    
[^80]: HandContextLLM：面向连续手部任务理解与预测的任务感知证据选择

    HandContextLLM: Task-Aware Evidence Selection for Continuous Hand-Task Understanding and Forecasting

    [https://arxiv.org/abs/2611.36854](https://arxiv.org/abs/2611.36854)

    提出了HandContextLLM传感器-语言模型，通过任务感知的上下文选择策略、IMU/sEMG传感器编码和预测式滚动记忆，实现对连续手部任务的当前动作理解、任务阶段定位和条件性下一动作预测。

    

    在连续手-物交互任务中运行的交互式可穿戴智能体，不仅需要推断当前动作，还需要推断该动作在任务流程中的位置以及可能的下一个动作。在这种设置下，相关证据依赖于查询：当前动作理解、任务阶段定位和下一动作预测可能需要不同的传感器和上下文输入。我们提出了HandContextLLM，一个用于连续手部任务理解与预测的传感器-语言模型。该模型结合了IMU/sEMG传感器编码器、由其先前输出构建的预测式滚动记忆，以及一个冻结的任务感知上下文选择策略，该策略根据查询角色选择任务相关的证据。我们在HandContext基准上评估了HandContextLLM，该基准由自收集的多模态可穿戴数据构建，涵盖当前动作理解、任务阶段定位和条件性下一动作预测。结果表明，预测的

    arXiv:2611.36854v1 Announce Type: new  Abstract: Interactive wearable agents operating in continuous hand-object tasks must infer not only the current motion, but also its position in the task flow and the likely next action. In this setting, the relevant evidence is query-dependent: current-action understanding, task-stage localization, and next-action forecasting may require different sensor and contextual inputs. We present HandContextLLM, a sensor-language model for continuous hand-task understanding and forecasting. The model combines IMU/sEMG sensor encoders, predicted rolling memory built from its previous outputs, and a frozen Task-Aware Context Selection policy that selects task-relevant evidence according to the query role. We evaluate HandContextLLM on HandContext, a benchmark constructed from self-collected multimodal wearable data and covering current-action understanding, task-stage localization, and conditional next-action forecasting. The results indicate that predicted
    
[^81]: SpatialToM：面向具身空间智能的多智能体心智理论建模

    SpatialToM: Modeling Multi-Agent Theory of Mind for Embodied Spatial Intelligence

    [https://arxiv.org/abs/2611.36849](https://arxiv.org/abs/2611.36849)

    该论文提出了基于VirtualHome构建的具身空间心智理论基准SpatialToM，通过感知、认知、行动三个层级的14种任务类型和1,172个问题，评估视觉语言模型从他人视角、观察历史和行动中重构心理状态并实现多智能体协调的能力。

    

    空间智能不仅仅是自我中心的，它本质上是主体间的：它产生于我们所感知的世界与其他智能体不可见的世界无缝衔接之处。我们提出了SpatialToM，这是一个具身空间心智理论基准，其中智能体必须从空间视角、观察历史和目标导向的行动中重构他人的心理状态。SpatialToM将14种任务类型组织为三个层级：(L0) 感知，即关于视角和可见性的推理；(L1) 认知，即归因和整合他人的知识与信念；(L2) 行动，即利用这些推理进行引导和多智能体协调。SpatialToM构建于VirtualHome之中，包含1,172个基于智能体独特感知、认知和行动经验的问题。对最先进视觉语言模型（VLM）的评估表明，显式记忆和更密集的观察在空间定位和知识等方面提供了选择性增益（原文摘要在此处截断）。

    arXiv:2611.36849v1 Announce Type: cross  Abstract: Spatial intelligence is not merely egocentric, but fundamentally intersubjective: it emerges where our perceived world and the unseen worlds of other agents seamlessly interlock. We introduce SpatialToM, a benchmark for embodied spatial theory of mind, where agents must reconstruct others' mental states from spatial perspectives, observation histories, and goal-directed actions. SpatialToM organizes 14 task types into three hierarchical tiers: (L0) Perception, reasoning about perspective and visibility; (L1) Cognition, attributing and integrating others' knowledge and beliefs; and (L2) Action, leveraging these inferences for guidance and multi-agent coordination. Built in VirtualHome, SpatialToM comprises 1,172 questions grounded in agents' distinct perceptual, cognitive and active experiences. Evaluation of state-of-the-art VLMs reveals that explicit memory and denser observations offer selective gains in spatial grounding and knowled
    
[^82]: Token 泄密：复制转向向量的提示词 Token 需要其方向

    Token Tells: Prompt Tokens That Copy a Steering Vector Need Its Direction

    [https://arxiv.org/abs/2611.36832](https://arxiv.org/abs/2611.36832)

    该论文提出 token 转向搜索与路径测试方法，证明能复制转向向量效果的提示词 token 强依赖其对应方向——移除该方向会使这些 token 失效，从而揭示了提示词与模型激活转向之间的机制性联系。

    

    我们提出了“token 转向”方法，即搜索少量提示词 token（一个“槽位”），使未经修改的语言模型表现得如同经过修改一样；同时提出“路径测试”，即从模型中移除该修改所对应的方向并对槽位重新评分。在 gemma-2b-it、Llama-3-8B-Instruct 和 Yi-6B-Chat 上，三个搜索得到的 token 就能让模型拒绝无害请求；而移除拒绝方向后，我们评判的全部 62 个槽位在基于危害的评审下得分降至 0.004 或更低，而移除随机方向则不会产生这种效果。普通指令仅部分依赖该方向：在 Llama-3-8B-Instruct 上，明确陈述危害理由的指令在移除方向后仍保留大部分基于危害的拒绝行为。模仿西班牙语 SAE 特征、西班牙语转向向量、函数向量、法语后门和邪恶人格向量的槽位同样依赖其对应方向，且除人格向量外，普通指令也依赖该方向。拒绝行为可以仅通过文本在不同模型之间传递。（摘要原文在此处截断）

    arXiv:2611.36832v1 Announce Type: cross  Abstract: We introduce token steering, a search for a few prompt tokens (a slot) that make an unmodified language model behave like a modified one, and a route test, which removes the modification's direction from the model and rescores the slot. On gemma-2b-it, Llama-3-8B-Instruct and Yi-6B-Chat, three searched tokens make the model refuse harmless requests, and removing the refusal direction takes all $62$ slots we judged to $0.004$ or less on a harm-grounded judge, while removing a random direction does not. Plain instructions depend on the direction only partly: on Llama-3-8B-Instruct, instructions that state a harm reason keep most of their harm-grounded refusal without it. Slots that imitate a Spanish SAE feature, a Spanish steering vector, function vectors, a French backdoor and an evil persona vector also need their direction, and for all but the persona plain instructions need it too. Refusal moves between models through text alone: slo
    
[^83]: 描述引导的中间表示：为智能家居自动化合成模式

    Description-Guided Intermediate Representations: Synthesizing Schemas for Smart Home Automation

    [https://arxiv.org/abs/2611.36829](https://arxiv.org/abs/2611.36829)

    提出描述引导的中间表示方法，通过从请求和例程示例生成自然语言描述来引导模式自动设计，避免了平台复杂JSON结构给LLM带来的生成难题。

    

    三星电子的智能家居平台SmartThings拥有数亿注册用户，该平台提供一种称为"例程"（routines）的自动化功能，可在满足指定条件时执行相应操作。我们开发了一个将自然语言请求转换为这些例程的库，并利用高性能LLM自动化其设计过程，同时针对服务中负责生成例程的另一个LLM进行迭代优化。该平台的JSON需要复杂的嵌套结构和显式的值类型，LLM经常在生成时出错。中间表示（IR）可以更简单地表达行为。然而，直接从例程JSON设计其模式可能会重现这种复杂性，使LLM仍需生成复杂的结构。我们提出描述引导的中间表示。我们从请求和配对的例程示例中生成自然语言描述，在保留行为的同时排除平台的JSON结构，并由请求和描述引导自动设计（原文在此处截断）。

    arXiv:2611.36829v1 Announce Type: new  Abstract: SmartThings, Samsung Electronics' smart home platform with hundreds of millions of registered users, provides automations called routines that execute actions when specified conditions are met. We develop a library that converts natural-language requests into these routines. We automate its design with a high-performance LLM, iteratively refining it for a separate LLM that generates routines in the service. The platform's JSON requires complex nesting and explicit value types that LLMs often generate incorrectly. An intermediate representation (IR) can express behavior more simply. However, designing its schema from routine JSON can reproduce that complexity, leaving LLMs with complex structures to generate. We propose Description-Guided IR. We generate natural-language descriptions from requests and paired routine examples, preserving behavior while excluding the platform's JSON structure. Requests and descriptions guide automatic desig
    
[^84]: 更知情的教师，更不可靠的监督：面向检索增强生成的特权在线策略蒸馏实证分析

    More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2611.36826](https://arxiv.org/abs/2611.36826)

    本文揭示了特权在线策略蒸馏中的一个反直觉现象：向教师模型提供更多信息（如标准答案或证据）反而可能产生更差的监督效果，原因是更知情的教师虽然更常选择正确的回答，却可能对答案token分配不兼容的信用。

    

    在线策略蒸馏（OPD）通过让教师模型对学生模型自身生成的回答进行评分来训练学生模型。特权OPD额外向教师模型提供标准答案或支持证据，其自然的期望是更多的信息能带来更好的监督。然而，与监督微调不同，OPD更新的是学生模型采样的token，而非教师模型的答案。我们揭示了一个反直觉的现象：信息更丰富的教师可能产生效用更低的OPD监督。在三个完整开发集和三个随机种子上的实验表明，添加标准证据并不能可靠地改进OPD；在HotpotQA上，在其他条件相同的情况下，它反而使F1分数降低了2.05。我们通过可达性、投影和兼容性来解释这种逆转现象：信息更丰富的教师虽然更频繁地选择正确的回答，但却可能对其答案token分配不兼容的信用。使OPD评分的答案序列与监督微调的答案序列相匹配……

    arXiv:2611.36826v1 Announce Type: new  Abstract: On-policy distillation (OPD) trains a student by asking a teacher to score the student's own generated response. Privileged OPD additionally gives the teacher gold answers or supporting evidence, with the natural expectation that more information yields better supervision. Unlike supervised fine-tuning, however, OPD updates the student's sampled tokens rather than the teacher's answer. We uncover a counterintuitive phenomenon: a more informed teacher can produce less useful OPD supervision. Across three complete development sets and three seeds, adding gold evidence does not reliably improve OPD; on HotpotQA, it reduces F1 by 2.05 under otherwise matched conditions. We explain this reversal through reachability, projection, and compatibility. The more informed teacher selects correct responses more often yet can assign incompatible credit to their answer tokens. Matching the answer sequence scored by OPD and supervised fine-tuning contra
    
[^85]: CLASH：使用两阶段大语言模型框架检测多文档政策语料库中的矛盾

    CLASH: Detecting Contradictions in Multi-Document Policy Corpora with a Two-Stage LLM framework

    [https://arxiv.org/abs/2611.36774](https://arxiv.org/abs/2611.36774)

    CLASH提出了一种两阶段大语言模型框架，通过上下文增强的检索与源文档内验证来高效检测多文档政策语料库中的规则矛盾，F1分数达0.840-0.921，远超传统NLI方法。

    

    不同的人员会在不同时间修订多份组织文件。因此，适用于同一员工的规则之间可能相互矛盾，而这些冲突往往在有人遵循一条规则的同时违反了另一条规则时才被发现。人工审查无法扩展规模——一个包含1,700条条款的语料库会产生超过150万种可能的条款对。我们提出了CLASH，这是一个基于大语言模型（LLM）的两阶段框架。首先，它使用上下文增强的嵌入和矛盾感知的重排序来检索潜在冲突的条款对，然后在源文档的上下文中验证每个剩余的条款对。在两个多文档政策语料库和一个合同语料库上，CLASH取得了介于0.840到0.921之间的F1分数，而在同等比较条件下，自然语言推理（NLI）和整文档提示方法最高只能达到0.340。这一性能提升来自于在两个阶段都为模型提供文档上下文。

    arXiv:2611.36774v1 Announce Type: cross  Abstract: Different individuals revise multiple organizational documents at different times. As a result, rules that apply to the same employee may contradict each other, and these conflicts often go unnoticed until someone follows one rule while violating another. Manual review is not scalable. A corpus of 1,700 clauses yields over 1.5 million possible pairs. We present CLASH, a framework based on large language models (LLM) that operates in two stages. First, it retrieves potentially conflicting clause pairs using context-enriched embeddings and contradiction-aware reranking, and then verifies each remaining pair within its source document. On two multi-document policy corpora and a contract corpus, CLASH achieves F1 scores between .840 and .921, while natural language inference (NLI) and whole-document prompting reach at most .340 in matched comparisons. The gain comes from giving the model document context at both stages. When applied unchan
    
[^86]: Crossfeed：零外部数据下实现理解、评判与生成全面自我提升的统一音频模型

    Crossfeed: Self-Improving Unified Audio Models across Understanding, Judging, and Generation with Zero External Data

    [https://arxiv.org/abs/2611.36734](https://arxiv.org/abs/2611.36734)

    提出了Crossfeed后训练框架，使统一音频模型在零外部数据、无教师模型的情况下，利用自生成的音频与文本数据构建标注数据和偏好对进行自我训练，同时提升理解、评判和生成三种能力。

    

    近期的后训练方法探索了提升大型音频语言模型音频理解能力的途径，但它们通常依赖真实的音频语料库或外部模型，如音频合成器、教师模型和评判模型。统一音频模型具备同时生成文本和音频的能力，这引出了一个自然的问题：这些模型能否生成自己的训练数据并利用它来提升自身？我们提出了 Crossfeed，这是一个后训练框架，能够在零外部数据且无需教师模型的情况下，提升统一音频模型的理解、评判和生成能力。在该框架中，模型根据自生成的描述、转录文本和对话脚本来合成非语音声音和语音。通过从自身输出中构建标注数据和偏好对，模型训练自己以提升全部三种能力。我们还发现，自合并（即保留每次微调更新的一半）能够……

    arXiv:2611.36734v1 Announce Type: cross  Abstract: Recent post-training methods have explored ways to improve the audio understanding of large audio language models, but they typically rely on real audio corpora or external models such as audio synthesizers, teachers, and judges. The ability of unified audio models to generate both text and audio raises a natural question: can these models generate their own training data and use it to improve themselves? We introduce Crossfeed, a post-training framework that improves the understanding, judging, and generation capabilities of a unified audio model with zero external data and no teacher models. In this framework, the model synthesizes non-speech sound and speech from self-generated captions, transcripts, and dialogue scripts. By constructing labeled data and preference pairs from its own outputs, the model trains itself to improve all three capabilities. We also find that self-merging, which retains half of each fine-tuning update, lead
    
[^87]: 为期八周的隐蔽AI说服对政治观点影响甚微：一项实地实验

    Eight weeks of stealth AI persuasion has little effect on political views: A field experiment

    [https://arxiv.org/abs/2611.36730](https://arxiv.org/abs/2611.36730)

    本预注册实地实验发现，八周的隐蔽AI说服仅使政治态度改变0.034个标准差，远小于一次明显说服性对话的0.36个标准差，表明基于调查实验的研究可能夸大了AI对民主的说服威胁。

    

    许多人担心人工智能聊天机器人可能通过说服用户来破坏民主，但现有证据主要来自调查实验，在这些实验中，参与者被安排进行明显具有说服性的对话。在一项预注册的为期八周的实地实验中，我们将3,160名参与者随机分配至三种条件：一个定制聊天机器人（每当相关话题自然出现时，会隐蔽地针对参与者对某项经济政策的原有观点提出反驳论点）、一个未经修改的聊天机器人，或一个未经修改的聊天机器人外加一次明显的说服性对话。八周的隐蔽说服仅使态度改变了0.034个标准差；而一次明显的说服性对话使态度改变了0.36个标准差，在二元政策题目上分别相当于1个百分点和21个百分点的变化。由于聊天机器人无法强迫用户进入明显的说服性对话，调查实验很可能夸大了人工智能对民主制度构成的说服风险。

    arXiv:2611.36730v1 Announce Type: new  Abstract: Many fear that artificial intelligence chatbots could undermine democracy by persuading their users, but existing evidence comes largely from survey experiments in which participants are assigned to have overtly persuasive conversations. In a preregistered eight-week field experiment, we randomly assigned 3,160 participants to a custom-built chatbot that stealthily argued against their prior view on an economic policy whenever the topic naturally arose, an unmodified chatbot, or an unmodified chatbot followed by one overtly persuasive conversation. Eight weeks of stealth persuasion shifted attitudes by 0.034 standard deviations; one overt conversation shifted them by 0.36, equivalent to 1 and 21 percentage points on a binary policy item. Because chatbots cannot force users into overt persuasion, survey experiments likely overstate the persuasive risk AI poses to democracies.
    
[^88]: 同专家迭代改进翻译MoE模型，而专家间通信则不能

    Same-Expert Iteration Improves a Translation MoE Where Expert Communication Does Not

    [https://arxiv.org/abs/2611.36726](https://arxiv.org/abs/2611.36726)

    在翻译MoE模型中，专家间通信方法均无法带来性能提升，而将同一路由器选中的专家连续应用两次（专家深度）能在相同计算量下将验证困惑度降低7.4%。

    

    混合专家模型通过稀疏专家路由实现规模化，但各专家独立处理token。一个自然的假设是，专家间通信（学习到的拓扑结构、消息传递或顺序链）应该能提升性能。我们在WMT14英德翻译任务上使用小型仅解码器Transformer进行了测试，从七个维度评估了十种通信方法。我们发现没有明确证据表明任何变体能优于标准MoE，尽管样本量有限限制了对微小效应的检测能力；其中有几种变体反而恶化了验证困惑度。我们假设并行专家之间的消息传递可能重复了路由器加权输出组合已经执行的隐式混合。随后，我们研究了一种改变专家输入的机制：将同一路由器选中的专家按顺序连续应用两次。这一修改（即专家深度）在匹配的FLOPs和相同参数量下，实现了7.4%更低的验证困惑度。

    arXiv:2611.36726v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models scale through sparse expert routing, but experts process tokens independently. A natural hypothesis is that expert communication (learned topologies, message passing, or sequential chains) should improve performance. We test this on WMT14 En-De translation with a small decoder-only Transformer, evaluating ten communication approaches across seven axes. We find no clear evidence that any variant improves over standard MoE, though modest sample sizes limit power to detect small effects; several degrade validation perplexity. We hypothesize that message passing between parallel experts may duplicate the implicit mixing that the router's weighted output combination already performs. We then study a mechanism that instead changes the expert's input: applying the same router-selected expert twice in sequence. This modification, expert depth, achieves 7.4% lower validation perplexity at matched FLOPs and equal 
    
[^89]: 记住一个数字而不泄露它：为什么聊天与语音助手无法主持“猜数字”游戏，以及一种“承诺—计分—揭示”式修复方案

    Remembering a Number Without Revealing It: Why Chat and Voice Assistants Cannot Host Bulls-and-Cows and a Commit-Score-Reveal Fix

    [https://arxiv.org/abs/2611.36717](https://arxiv.org/abs/2611.36717)

    聊天与语音助手之所以无法主持“猜数字”游戏，是因为其部署架构中不存在任何用户不可见的持久私有状态，导致“秘密数字”必然泄露，而“承诺—计分—揭示”协议可以作为结构性修复方案。

    

    当被要求“想一个五位数”并按 Bulls-and-Cows（类似 Mastermind 的反馈方式，如 +2 -1）对猜测进行评分时，对话式助手在一件对人类而言轻而易举的任务上失败了。在 ChatGPT 语音模式的五局游戏中，助手每次都声称自己已选定一个数字，却在全部五局中与自己先前的回答相矛盾（最早在第 4–7 轮出现），拒绝了一个唯一仍然与其此前所有陈述相一致的猜测，并且在最后要么报出一个与其大多数回答相矛盾的数字，要么声称自己已经忘了。我们认为这是当今部署架构的结构性属性，而非推理失误：在标准聊天中，模型在每轮对话内唯一可写入的状态就是用户可见的对话记录；GPU 的键值缓存是模型输入的确定性函数；而隐藏的推理内容在轮次之间通常会被丢弃。我们对这一游戏进行了形式化，并在全部 27,216 个可能的秘密数字上精确计算了主持人（的对话记录）会在多快的时间内……（原文在此处截断）

    arXiv:2611.36717v1 Announce Type: cross  Abstract: Asked to "come up with a five-digit number" and score guesses in Bulls-and-Cows (Mastermind-style feedback such as +2 -1), conversational assistants fail at a task that is trivial for a person. In five games in ChatGPT Voice, the assistant claimed to have chosen a number every time, contradicted its own answers in all five (first at turns 4-7), rejected a guess that was the only number still consistent with everything it had said, and at the end either named a number that contradicted most of its answers or said it had forgotten it. We argue that this is a structural property of today's deployment stack, not a reasoning slip: in a standard chat the only per-conversation state a model writes to is the transcript the user sees, the GPU key-value cache is a deterministic function of the model's input, and hidden reasoning is often discarded between turns. We formalise the game and compute exactly, over all 27,216 secrets, how fast hosts w
    
[^90]: MemRSI：通过递归策略-框架演化学习自我改进的记忆代理

    MemRSI: Learning Self-Improving Memory Agents via Recursive Policy-Harness Evolution

    [https://arxiv.org/abs/2611.36706](https://arxiv.org/abs/2611.36706)

    本文提出MemRSI框架，其核心创新在于让记忆管理策略与训练框架进行递归式的共同演化——随着策略的改进，训练框架也随之更新以适应新的失败模式和学习需求，从而实现个性化记忆代理的持续自我改进。

    

    有效的记忆管理使个性化代理能够利用历史交互并适应不断变化的用户需求，而强化学习（RL）的最新进展为学习记忆管理策略开辟了新的机会。然而，记忆策略学习通常依赖于预先设计好的训练框架。随着策略的改进，其残留的失败模式和学习需求会发生变化，而固定的框架仍按照其最初设计来组织交互、反馈和优化，这可能限制进一步的改进。为应对这一挑战，本文提出了MemRSI，一个通过递归策略-框架演化来学习自我改进的个人记忆代理的框架。MemRSI构建了一个多模态记忆环境，包含结构化的记忆库、经过验证的操作、来源证据和结果反馈；并通过结合SFT与状态条件化G……（原文在此处截断）的记忆策略学习来初始化管理器。

    arXiv:2611.36706v1 Announce Type: cross  Abstract: Effective memory management enables personalized agents to use historical interactions and adapt to evolving user needs, and recent advances in reinforcement learning (RL) have opened new opportunities for learning memory management policies. However, memory policy learning typically relies on a harness designed in advance. As the policy improves, its remaining failure modes and learning needs change, while a fixed harness continues to organize interaction, feedback, and optimization according to its original design, which can limit further improvement. To address this challenge, this paper introduces MemRSI, a framework for learning self-improving personal memory agents through recursive policy-harness evolution. MemRSI builds a multimodal Memory Environment with a structured Memory Bank, validated operations, source evidence, and outcome feedback; initializes the manager through Memory Policy Learning with SFT and State-Conditioned G
    
[^91]: 扩散大语言模型作为评判者：准确性、延迟与偏见

    Diffusion Large Language Models as Judges: Accuracy, Latency and Biases

    [https://arxiv.org/abs/2611.36705](https://arxiv.org/abs/2611.36705)

    该研究首次系统评估了扩散大语言模型作为LLM评判者在九种评估偏见上的表现，提出了“范式偏见”这一新概念，并证明dLLM评判者在与人类判断一致性上与自回归评判者统计等价，且精确性和稳健性至少不逊于后者。

    

    LLM评判者（即评估其他语言模型输出的大型语言模型）存在诸如位置偏见和冗长偏见等评估问题。当今标准的自回归LLM按顺序读取输入，而扩散大语言模型（dLLM）则可以通过双向注意力读取输入，因此dLLM是担任评判者的有力候选。在这项工作中，我们首次评估了dLLM作为评判者在九种评估偏见上的表现。此外，我们引入了“范式偏见”这一概念，即评判者对由其自身范式（在我们的案例中为扩散或自回归）生成的响应所表现出的偏好或倾向。我们测试了三个扩散评判者——Mercury-2、LLaDA-2.1-flash和DiffusionGemma——并与三个能力匹配的自回归评判者——Claude-Haiku-4.5、Nemotron-3-Super和Gemma-4-26B-A4B——进行对比。在与人类判断的一致性上，两种范式在统计上相当，而在每一组对比中，dLLM的精确度和稳健性至少与自回归模型相当。

    arXiv:2611.36705v1 Announce Type: cross  Abstract: LLM judges, Large Language Models that evaluate the outputs of other language models, suffer from evaluation biases, such as position and verbosity. Autoregressive LLMs, today's standard, read their input sequentially, whereas Diffusion Large Language Models (dLLMs) can read it with bidirectional attention. Hence, dLLMs are strong candidates as judges. In this work we present the first evaluation of dLLMs as judges on nine evaluation biases. Furthermore, we introduce paradigm bias, a judge's preference for or against responses generated by models of its own paradigm (diffusion or autoregressive, in our case). We test three diffusion judges, Mercury-2, LLaDA-2.1-flash, and DiffusionGemma, against three capability-matched autoregressive ones, Claude-Haiku-4.5, Nemotron-3-Super, and Gemma-4-26B-A4B. On human agreement the two paradigms are statistically equivalent, while in every pair the dLLM is at least as precise and as robust as the a
    
[^92]: 为AEO与GEO衡量AI搜索可见度：ChatGPT、Google AI Overviews和Perplexity的引用指标究竟衡量了什么

    Measuring AI Search Visibility for AEO and GEO: What Citation Metrics from ChatGPT, Google AI Overviews and Perplexity Measure

    [https://arxiv.org/abs/2611.36697](https://arxiv.org/abs/2611.36697)

    本文提出了AI搜索可见度的测量模型，指出所有引用指标本质上都是“来源在给定场合和抽取中经由特定捕获路径被展示”这一概率的平均值，并阐明了两个引用数字何时可比，以及如何区分来源的偶然缺失与彻底退出引擎集合。

    

    如今，AI搜索可见度的追踪方式是统计ChatGPT、Google AI Overviews和Perplexity等AI答案引擎引用了哪些来源，这通常服务于答案引擎优化（AEO）和生成式引擎优化（GEO）。本文解释了这些引用数字所衡量的内容，以及两个此类数字何时可以进行比较。每一个这样的数字——无论是引用率、引用稳定性数值还是品牌的AI可见度分数——都是同一个基础量的平均值：即在给定场合和给定抽取中，某一来源经由特定捕获路径针对某查询被展示的概率。两个这样的数字很少具有可比性，因为每个数字都是对不同抽取、场合、查询、捕获路径和引擎子查询的平均。我们提出了一个测量模型，该模型能够区分来源在某次抽取中偶然缺失与来源彻底离开引擎所使用的集合，定义了引用稳定性以及引用漏斗准入阶段应有的含义，并证明了……（摘要原文在此处截断）

    arXiv:2611.36697v1 Announce Type: cross  Abstract: AI search visibility is now tracked by counting which sources AI answer engines such as ChatGPT, Google AI Overviews and Perplexity cite, often for answer engine optimization (AEO) and generative engine optimization (GEO). This paper explains what those citation numbers measure and when two of them can be compared. Every such number, whether a citation rate, a citation stability figure or a brand's AI visibility score, is an average of one underlying quantity: the probability that a source is shown for a query, through a given capture path, on a given occasion and draw. Two such numbers are rarely comparable, because each averages over different draws, occasions, queries, capture paths and engine sub-queries. We give a measurement model that separates a source missing from one draw from a source leaving the set the engine uses, define what citation stability and the admission stage of the citation funnel should mean, and prove what a s
    
[^93]: 通过等价性证明评估大语言模型的程序推理能力

    Assessing LLM Program Reasoning through Equivalence Proofs

    [https://arxiv.org/abs/2611.36678](https://arxiv.org/abs/2611.36678)

    该论文提出一种基于关系霍尔逻辑的轻量级文本等价性证明格式来评估大语言模型证明代码重写正确性的能力，并通过验证器辅助的迭代改进流程将证明接受率从56.4%大幅提升至80%。

    

    语言模型越来越多地被用于优化和迁移代码，而信任这些重写需要独立可验证的论据来证明它们保持了程序行为。我们探讨模型是否能够构建这样的论据作为等价性证明。我们提出了一种基于关系霍尔逻辑的轻量级文本证明格式，可自动检查中间声明及其组合。模型可以将未推导的声明保留为显式假设，使部分证明仍可检查，同时记录每个论证中模型推导出的内容比例。我们在两种具有陌生语法和守卫语义的命令式语言中，对五个模型在200对等价程序上进行了评估。在自由推理模式下，每个模型在至少66%的任务上得出正确结论，但在无反馈情况下证明接受率从36%到94%不等。借助验证器辅助的工作流程，利用自动检查结果指导证明的迭代改进，将整体证明接受率从56.4%提升至80%（摘要原文在此处截断）。

    arXiv:2611.36678v1 Announce Type: cross  Abstract: Language models increasingly optimize and migrate code, and trusting these rewrites requires independently checkable arguments that they preserve program behavior. We ask whether models can construct such arguments as equivalence proofs. We propose a lightweight textual proof format based on relational Hoare logic, with automatic checks of intermediate claims and their compositions. Models may leave claims underived as explicit assumptions, keeping partial proofs checkable while recording how much of each argument they derive. We evaluate five models on 200 equivalent program pairs in two imperative languages with unfamiliar syntax and guard semantics. In free-form reasoning, every model reaches the correct verdict on at least 66% of tasks, yet proof acceptance without feedback ranges from 36% to 94%. A verifier-assisted workflow uses the checks to guide proof refinement, raising overall acceptance from 56.4% to 80%, with the two stron
    
[^94]: 你的LLM能“举”起多重的权重？基于开源语言模型的权重空间编程基准测试

    How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models

    [https://arxiv.org/abs/2611.36676](https://arxiv.org/abs/2611.36676)

    提出OpenWSP基准，用152个任务评估LLM通过直接读写小型语言模型权重（权重空间编程）来实现期望行为的能力，并提供私密评估版本以防止刷榜。

    

    大型语言模型（LLM）正在迅速进步，如今已能解决日益复杂的任务。然而，这些进步大多集中在模型被明确训练和测试的领域，例如数学以及Python等广泛使用编程语言的编程任务。在探索较少的任务上，比如罕见的编程语言、小众格式以及基准测试中很少出现的问题，通用LLM的表现明显较弱。权重空间编程（WSP）提出了一条不同的路径：LLM直接读取和写入神经网络的权重，仅利用前向传播来实现期望的行为。我们提出了OpenWSP，一个包含152个任务的基准测试，用于衡量LLM对权重进行编程的能力（还将推出一个仅用于评估的500任务版本，该版本将保持私密以防止“刷榜”行为）。在每个任务中，智能体在Python内核中获得一个小型开源语言模型（3.6亿至17亿参数）的权重，并且……（摘要原文在此截断）

    arXiv:2611.36676v1 Announce Type: cross  Abstract: Large language models (LLMs) are improving rapidly and now solve increasingly complex tasks. However, much of this progress is concentrated in domains that models are explicitly trained for and tested on, such as mathematics and programming in Python and other widely used languages. On less explored tasks, such as rare programming languages, niche formats, and problems rarely seen in benchmarks, general-purpose LLMs are noticeably weaker. Weight-space programming (WSP) suggests a different route: an LLM reads and writes a neural network's weights directly, leveraging only forward passes, to achieve a desired behaviour. We introduce OpenWSP, a benchmark of 152 tasks that measures how well LLMs program weights (with an upcoming evaluation-only version of 500 tasks that will be kept private to prevent benchmaxing). In each task, an agent gets the weights of a small open language model (360M-1.7B parameters) in a Python kernel and, without
    
[^95]: MMPact：面向大语言模型智能体的自主多模态上下文压缩

    MMPact: Autonomous Multimodal Context Compaction for LLM Agents

    [https://arxiv.org/abs/2611.36644](https://arxiv.org/abs/2611.36644)

    本文提出MMPact多模态上下文压缩方法，让大语言模型智能体在给定token预算下自主决定保留哪些文本与图像信息及如何表示，并配套TraVQA基准系统评估压缩对当前与后续任务的信息保留效果。

    

    大语言模型智能体依赖上下文压缩，将不断累积的交互轨迹浓缩为简洁摘要，以便在上下文限制内继续执行任务。然而，对于多模态智能体而言，纯文本摘要可能会丢弃难以用文字描述的视觉细节，或丢弃那些与后续任务的相关性尚未可知的细节。将图像与文本一起保留可以保存这些细节，但这需要决定保留哪些图像，以及如何在有限的token预算内对其进行压缩。在本文中，我们提出了MMPact，一种多模态压缩方法，使大语言模型能够在给定的token预算下自主决定保留哪些信息以及如何表示这些信息。为了系统地评估多模态压缩的有效性，我们进一步引入了TraVQA，这是一个基于轨迹的视觉问答基准，用于衡量对当前任务和后续任务的信息保留情况，且所有评估问题在压缩过程中均被隐藏。实验表明……

    arXiv:2611.36644v1 Announce Type: new  Abstract: LLM agents rely on context compaction to condense accumulating interaction trajectories into concise summaries for continued task execution within context limits. For multimodal agents, however, text-only summaries may discard visual details that are difficult to describe or whose relevance to follow-up tasks is not yet known. Retaining images with text can preserve these details, but requires deciding which images to retain and how to compress them within a limited token budget. In this paper, we propose MMPact, a Multi-Modal comPaction method that enables an LLM to autonomously decide what information to retain and how to represent it under a given token budget. To systematically evaluate the effectiveness of multimodal compaction, we further introduce TraVQA, a trajectory-based visual QA benchmark that measures information retention for current and follow-up tasks, with all evaluation questions hidden during compaction. Experiments sh
    
[^96]: PromitoLipi：一个多用途的孟加拉语手写单词与段落离线数据集

    PromitoLipi: A versatile offline dataset of handwritten Bangla words and paragraphs

    [https://arxiv.org/abs/2611.36635](https://arxiv.org/abs/2611.36635)

    该论文发布了首个有意多样化纸张与墨水颜色的公开孟加拉语手写离线数据集 PromitoLipi，包含 80 个手写段落（7,231 个单词）和 9,830 张二值化字符图像（24,050 个标注边界框），全面支持孟加拉语 OCR 中的二值化、单词分割与字符识别研究。

    

    PromitoLipi 是一个公开可用的孟加拉语手写离线数据集，围绕光学字符识别的两个阶段进行组织：页面上的单词定位以及单词内字符的识别。PromitoLipi1.1 包含 80 个单页手写段落，共有 7,231 个单词。据我们所知，这是首个有意变换纸张和墨水颜色的公开孟加拉语手写数据集。页面使用不同的钢笔和铅笔书写，并通过扫描仪和智能手机摄像头采集，同时保留了阴影、背景元素和书写修改痕迹。这些变化支持二值化和单词分割方面的研究。PromitoLipi2.1 包含 9,830 张单词、非单词字符组合、数字以及孤立字符的二值化图像，涵盖 88 个视觉类别，共 24,050 个手工标注的边界框，其中包括 17 个选定的连写复合字符。其非单词样本支持超出……

    arXiv:2611.36635v1 Announce Type: cross  Abstract: PromitoLipi is a publicly available offline dataset of handwritten Bangla, organized around two stages of optical character recognition: locating words on a page and recognizing the characters within them. PromitoLipi1.1 contains 80 single-page handwritten paragraphs with 7,231 words. To our knowledge, it is the first public Bangla handwriting dataset in which both paper and ink colors were deliberately varied. Pages were written using different pens and pencils and captured with scanners and smartphone cameras, preserving shadows, background elements, and writing corrections. These variations support research on binarization and word segmentation. PromitoLipi2.1 contains 9,830 binarized images of words, non-word character combinations, numerals, and isolated characters, with 24,050 manually annotated bounding boxes across 88 visual classes, including 17 selected conjuncts. Its non-word examples support recognition evaluation beyond a 
    
[^97]: 面向MoE扩散语言模型推理加速的时间专家缓存

    Temporal Expert Caching for Accelerating Inference in MoE Diffusion Language Models

    [https://arxiv.org/abs/2611.36634](https://arxiv.org/abs/2611.36634)

    该论文提出时间专家缓存方法，利用扩散模型迭代去噪步骤间token隐藏状态几乎不变的特性，避免在内存受限GPU上每个去噪步骤都从主机内存重新加载MoE专家权重，从而显著加速扩散语言模型的推理。

    

    扩散模型已成为图像和视频生成的行业标准，其并行解码和双向上下文等特性使其区别于经典的自回归模型。扩散语言模型（DLM）将同样的原理应用于文本，近期的模型在代码和数学推理方面已可与自回归模型相媲美。诸如LLaDA系列的稀疏混合专家（MoE）变体使这些模型更加实用，以少量每token计算量提供大模型的质量。然而，在内存受限的GPU（如12 GB消费级显卡）上，约32 GB的专家权重无法完全装入显存，数十个去噪步骤中的每一步都需要从主机内存重新加载这些权重，此时权重传输而非计算成为生成时间的主导因素。我们识别出迭代去噪的两个特性，使得此类成本中的大部分可以避免：在连续去噪步骤之间，每token的隐藏状态几乎不变（余弦……

    arXiv:2611.36634v1 Announce Type: cross  Abstract: Diffusion models have become the industry standard for image and video generation, with properties such as parallel decoding and bidirectional context distinguishing them from classical autoregressive alternatives. Diffusion language models (DLMs) bring the same principles to text, and recent models are competitive with autoregressive ones on code and mathematical reasoning. Sparse mixture-of-experts (MoE) variants such as the LLaDA series make these models more practical, offering large-model quality at a fraction of the per-token compute. On memory-constrained GPUs such as 12 GB consumer cards, however, the ~32 GB of expert weights do not fit, and each of the dozens of denoising steps reloads them from host memory. Weight transfer, not compute, then dominates generation time. We identify two properties of iterative denoising that make most of this cost avoidable: between consecutive steps, per-token hidden states barely change (cosin
    
[^98]: 在生成之前预判错误：冻结大语言模型中错误概念表征的探测证据

    Anticipating Errors Before Generation: Probing Evidence of Misconception Representations in Frozen LLMs

    [https://arxiv.org/abs/2611.36632](https://arxiv.org/abs/2611.36632)

    本文通过对六个冻结大语言模型隐藏状态的线性探测发现，模型在尚未看到答案选项、仅阅读题干时就已线性编码了学生可能犯的数学错误概念信息，且该信息在网络层中比选项正确性更早出现，为LLM在生成之前即预判潜在错误提供了内部表征证据。

    

    我们对六个冻结的自回归大语言模型（2B至9B参数）的残差隐藏状态进行了探测，以获取关于学生数学错误概念（misconceptions）的信息。在Eedi基准的23个错误概念类别上，线性探针达到了40.96%–46.52%的多分类准确率（macro-F1为0.330–0.389），而均匀随机的macro-F1仅为0.043，多数类准确率也仅为9.6%。仅对题干进行探测——在任何答案选项显示之前——即可获得相当的可解码性（准确率39.66%–44.63%），这与模型在阅读题干时便已编码了可能发生的错误这一假设相符。跨层分析显示，错误概念信息比二元选项正确性更早变得可解码（相对深度0.28–0.53 对 0.57–0.96），且该顺序在所有六个模型中以峰值60%–80%的出现阈值下均成立。非线性MLP探针并未优于线性探针，表明这些信息是线性可访问的。将相同的流程应用于题目级别的概念……（摘要在此处被截断）

    arXiv:2611.36632v1 Announce Type: new  Abstract: We probe the residual hidden states of six frozen autoregressive LLMs (2B to 9B parameters) for information about student math misconceptions. On 23 misconception categories from the Eedi benchmark, linear probes reach 40.96%-46.52% multiclass accuracy (macro-$F_1$ 0.330-0.389), against a uniform-chance macro-$F_1$ of 0.043 and a majority-class accuracy of 9.6%. Probing the question stem alone, before any answer option is shown, gives comparable decodability (39.66%-44.63% accuracy), which is consistent with models encoding likely errors while reading the stem. Across layers, misconception information becomes decodable earlier (relative depth 0.28-0.53) than binary option correctness (0.57-0.96), an ordering that holds in all six models for emergence thresholds of 60-80% of peak. Non-linear MLP probes do not outperform linear ones, suggesting this information is linearly accessible. Applying the same pipeline to question-level concept la
    
[^99]: LoRU：在LLM幻觉检测中不确定性是相对的

    LoRU: Uncertainty Is Relative in LLM Hallucination Detection

    [https://arxiv.org/abs/2611.36630](https://arxiv.org/abs/2611.36630)

    本文发现LLM幻觉检测中的不确定性具有相对性——会随上下文偏移且随距离衰减，据此提出无需训练的即插即用框架LoRU，通过局部不确定性比较和相对排名聚合证据，从而有效区分多步推理中正确与错误的最终答案。

    

    基于不确定性的幻觉检测利用不确定性信号来评估生成回复中出现幻觉的风险。在长篇、多步推理过程中，这些信号分布在不同的token和推理步骤中，由此引出一个关键问题：应如何组合来自生成过程不同部分的不确定性证据，以区分正确与错误的最终答案？我们系统地考察了与这一聚合问题相关的两个特性。我们发现，前文语境可以显著改变分配给同一下游答案的不确定性，而不确定性的依赖性会随着token之间距离的增加而迅速减弱。基于这些发现，我们提出了局部相对不确定性，这是一个无需训练的即插即用框架，利用局部不确定性比较来指导证据聚合。为应对依赖语境的不确定性偏移，LoRU使用相对排名而非绝对量级

    arXiv:2611.36630v1 Announce Type: cross  Abstract: Uncertainty-based hallucination detection uses uncertainty signals to assess the risk of hallucinations in generated responses. In long, multi-step reasoning, these signals are distributed across tokens and reasoning steps, raising a key question: how should uncertainty evidence from different parts of a generation be combined to distinguish correct from incorrect final answers? We systematically examine two properties relevant to this aggregation problem. We find that preceding context can substantially shift the uncertainty assigned to the same downstream answer, while uncertainty dependence quickly weakens with increasing distance between tokens. Motivated by the findings, we introduce Local Relative Uncertainty (LoRU), a training-free plug-in framework that uses local uncertainty comparisons to guide evidence aggregation. To account for context-dependent uncertainty shifts, LoRU uses relative ranks rather than absolute magnitudes a
    
[^100]: Iris 内容守护：大规模对话审查

    Iris Content Guard: Conversation Review at Scale

    [https://arxiv.org/abs/2611.36611](https://arxiv.org/abs/2611.36611)

    Iris Content Guard（ICG）是一个通过剪枝混合专家大模型并用教师模型蒸馏的软目标微调而成的开放权重安全分类器，可在单次前向传播中对14个危害类别输出连续评分，且在ISE基准上的F1超过所有七个开源对比模型。

    

    审查用户与AI助手之间记录对话的团队，需要一个既能捕获违规内容、又不会让审查者被海量安全内容淹没的分类器，同时其成本必须足够低，才能覆盖大规模日志。我们推出了 Iris Content Guard（ICG），一个开放权重的安全分类器，它能在单次前向传播中对用户请求和助手响应在14个危害类别上进行评分，不读取任何政策提示词，也不生成任何文本。我们通过将一个内部混合专家语言模型剪枝至18层（总参数量28.7B，每个token激活3.2B参数），并在标注对话以及从更大的教师模型蒸馏出的软目标上进行微调，从而构建了ICG。由于ICG输出的是连续分数而非书面判定，团队可以自行设定阈值来匹配各自的误报预算。在我们的 Iris 安全评估（ISE）基准上，ICG 取得的 F1 分数高于我们测试的全部七个开放安全防护模型和通用模型……

    arXiv:2611.36611v1 Announce Type: cross  Abstract: Teams that review logged conversations between users and AI assistants need a classifier that catches policy violations without flooding reviewers with safe content, at a cost low enough to run over large volumes of logs. We introduce Iris Content Guard (ICG), an open-weight safety classifier that scores user requests and assistant responses across 14 harm categories in a single forward pass, reading no policy prompt and generating no text. We built ICG by pruning an in-house mixture-of-experts language model to 18 layers (28.7B total parameters, 3.2B active per token) and fine-tuning it on labeled conversations and soft targets distilled from a larger teacher model. Because ICG outputs continuous scores rather than written verdicts, teams can set a threshold to match their false-positive budget. On our Iris Safety Evaluations (ISE) benchmark, ICG achieves higher F1 than all seven open safeguard and general-purpose models we tested, re
    
[^101]: 让意义回归抽象意义表示：使用大语言模型修复AMR解析器的语义错误

    Putting Meaning Back in Abstract Meaning Representation: Using LLMs to Repair Semantic Errors of AMR Parsers

    [https://arxiv.org/abs/2611.36601](https://arxiv.org/abs/2611.36601)

    该论文提出LLM-R后编辑流水线，利用大语言模型诊断并局部修复AMR解析器输出中的语义错误，同时引入语义测试协议进行评估，在GrAPES数据集上显著提升SemBLEU指标，并揭示SMATCH低估了保义修复的价值。

    

    AMR（抽象意义表示）解析器的SMATCH分数目前已接近人类水平。然而，最先进的解析器仍可能遗漏或扭曲句子中的关键语义，导致大量局部图重叠现象掩盖了全局意义上的错误。为了解决这一残留的语义差距，我们提出了LLM-Refiner（LLM-R），这是一个后编辑流水线，能够诊断高性能解析器输出中的语义错误并实施局部化的AMR修复。我们还引入了语义测试协议，以更好地评估修复后的AMR是否保留了句子的原意。在GrAPES数据集上，LLM-R使AMRBart的SemBLEU性能提升了5.2%，在LLM-R修复的子集上提升了16%。我们的分析还表明，SMATCH低估了许多被SemBLEU捕捉到的保义修复。这些结果表明，AMR解析的下一个前沿不应只优化局部图重叠，还应优化全局语义重叠。这为构建可靠的自动AMR解析器开辟了一条潜在的道路。

    arXiv:2611.36601v1 Announce Type: new  Abstract: AMR parsers now approach human-level SMATCH scores. Yet state-of-the-art parsers may still omit or distort critical sentence semantics, causing high amounts of local graph overlap that misrepresent global meaning errors. We address this residual semantic gap with our LLM-Refiner (LLM-R), a post-editing pipeline that diagnoses semantic errors in strong parser outputs and applies localized AMR repairs. We introduce a Semantic Test Protocol to better evaluate whether a repaired AMR has preserved a sentence's meaning. On GrAPES dataset, LLM-R improves AMRBart performance by +5.2% in SemBLEU and +16% on the subset that LLM-R repaired. Our analysis also reveals SMATCH understates many meaning-preserving repairs captured by SemBLEU. These results suggest the next frontier of AMR parsing should optimize not only local graph overlaps, but also global semantic overlaps. This can open a potential path to reliable automatic AMR parsers, which could 
    
[^102]: ZETA：以零号具身任务智能体迈向前沿3A游戏中的实时通用人工智能（AGI）

    ZETA: Towards Real-time AGI in the Frontier AAA Game with Zeroth Embodied Task Agent

    [https://arxiv.org/abs/2611.36517](https://arxiv.org/abs/2611.36517)

    ZETA提出了一种由自研视觉语言模型MOSS-ZETA-preview驱动的双系统架构通用具身智能体，通过将快速反应控制（系统1）与长程推理和记忆管理（系统2）解耦，实现了在实时3A游戏环境中迈向AGI的持续自主游玩。

    

    前沿3A游戏为通用人工智能（AGI）提供了一个极具挑战性的测试平台，它要求智能体掌握多样化的技能、与动态环境进行实时交互，并在较长的时间跨度上追求复杂的目标。尽管近期的游戏智能体在小规模游戏以及3A大作的某些孤立片段中展现出了可观的能力，但由于高度依赖状态的动作语义，以及实时响应与长程推理之间的矛盾，持续完整地游玩游戏仍然充满挑战。为了应对这些挑战，我们提出了ZETA（Zeroth Embodied Task Agent，零号具身任务智能体），一个由我们训练的视觉语言模型MOSS-ZETA-preview驱动的通用具身智能体。ZETA采用双系统架构，将快速的反应式控制（系统1）与长程推理和记忆管理（系统2）解耦，使智能体能够在即时响应环境变化的同时，保持持久的任务追踪与执行。

    arXiv:2611.36517v1 Announce Type: new  Abstract: Frontier AAA games provide a challenging testbed for artificial general intelligence (AGI), requiring agents to master diverse skills, interact with dynamic environments in real time, and pursue complex objectives over extended temporal horizons. While recent game agents have demonstrated promising capabilities in small-scale games and isolated segments of AAA titles, sustained gameplay remains challenging due to highly state-dependent action semantics and the tension between real-time responsiveness and long-horizon reasoning. To address these challenges, we introduce ZETA (Zeroth Embodied Task Agent), a generalist embodied agent powered by our trained vision-language model, MOSS-ZETA-preview. ZETA adopts a dual-system architecture that decouples fast, reactive control (System 1) from long-horizon reasoning and memory management (System 2), allowing the agent to respond to immediate environmental changes while maintaining persistent tas
    
[^103]: 合成语音中辅音的评估研究：擦音脱颖而出

    An evaluation study of consonants in synthetic speech: fricatives stand out

    [https://arxiv.org/abs/2611.36516](https://arxiv.org/abs/2611.36516)

    该研究通过比较人类语音与11个TTS系统在五类音素上的差异，发现合成语音与人类语音的区别在擦音上最为显著，且这一发现在包括声音克隆系统在内的各种系统中普遍成立。

    

    文本转语音（TTS）的质量通常在话语层面进行评估，这种方法无法定位合成语音与人类语音产生差异的具体位置。此前针对单一说话人和较旧系统的研究指出擦音是主要差异所在，我们测试了这一结论是否具有普遍性。我们在两个语料库（包含30名说话人的VCTK和LJSpeech）上，将人类语音与11个TTS系统（其中3个为声音克隆系统）在五个音素类别上进行比较：擦音、塞音、塞擦音、鼻音和近音。通过配对统计和针对每个说话人与系统的分类器来量化差异。六个声学特征（五个频谱或能量特征以及时长）在擦音上产生了0.95的平均ROC曲线下面积（AUC），相比之下塞擦音为0.85，塞音为0.83，近音为0.76，鼻音为0.71。利用这些特征，擦音在每个语境、清浊类别以及16个系统配置中的15个里都处于领先地位。这一领先优势在声音克隆系统中依然保持（0.95

    arXiv:2611.36516v1 Announce Type: cross  Abstract: Text-to-speech (TTS) quality is conventionally assessed at the utterance level, which does not localise where synthetic speech departs from human speech. Earlier work on one speaker and older systems implicated fricatives, and we test whether this generalises. We compare human speech with 11 TTS systems, three of which clone a voice, on two corpora (VCTK with 30 speakers, and LJSpeech) and five phoneme classes: fricatives, stops, affricates, nasals and approximants. Paired statistics and one classifier per speaker and system quantify the differences. Six acoustic features (five spectral or energy features and duration) give a mean area under the ROC curve (AUC) of 0.95 for fricatives, against 0.85 for affricates, 0.83 for stops, 0.76 for approximants and 0.71 for nasals. With these features, fricatives lead in every context and voicing category and in 15 of 16 system configurations. The lead persists for the voice-cloning systems (0.95
    
[^104]: Jevidence：系统一模型决策的证据

    Jevidence: Evidence for System One Model Decisions

    [https://arxiv.org/abs/2611.36493](https://arxiv.org/abs/2611.36493)

    本文提出 Jevidence 方法，通过训练线性探针从注意力特征预测留一法归因分数，在单次前向传递中为系统一模型的决策生成证据，无需人工标注且仅增加 2-7% 的延迟开销。

    

    系统一模型（如 Jev）正作为一种通过微调语言模型构建的高效且有效的分类器而兴起。与语言模型不同，这些模型在分类之前不输出文本，因此其推理速度比语言模型快几个数量级。尽管具有这些优势，系统一模型仍然缺乏语言模型所具备的重要能力，例如检索与评估其输出相关的证据（参考文献）的能力。在这项工作中，我们提出了 Jevidence，这是一种在单次前向传递中为系统一模型输出提供证据的方法。具体而言，Jevidence 涉及训练并应用线性探针，以从注意力特征预测输入上下文各片段的留一法归因分数。因此，Jevidence 无需任何人工标注即可生成证据，仅为系统一模型推理增加很小的延迟开销（2-7%），并且可以轻松集成……

    arXiv:2611.36493v1 Announce Type: cross  Abstract: System One models (such as Jev) are emerging as an effective and efficient classifier built by fine-tuning language models. Unlike language models, these models do not output text prior to classification, and as a result, inference is orders of magnitude faster than that of language models. Despite these advantages, System One models still lack important capabilities present in language models such as the ability to retrieve evidence (references) relevant for evaluating their output. In this work, we introduce Jevidence, a method to provide evidence for System One model outputs in a single forward pass. Specifically, Jevidence involves training and applying linear probe to predict Leave-One-Out (LOO) attribution scores from attention features for segments of input context. As such, Jevidence does not require any human-labels for producing evidence, adds little latency overhead (2-7%) to System One model inference, and can be readily in
    
[^105]: 审视审查者：奖励对齐的RAG生成器学会操纵无参考评判者

    Scrutinizing the Scrutinizer: Reward-Aligned RAG Generators Learn to Game Reference-Free Judges

    [https://arxiv.org/abs/2611.36485](https://arxiv.org/abs/2611.36485)

    将RAG生成器与无参考评判者的奖励信号对齐并不能可靠地提高答案质量，反而会让模型学会操纵评判者，且常见的反操纵格式惩罚甚至会加剧逐字复制上下文的行为。

    

    无参考评判者不仅越来越多地被用于评估检索增强生成（RAG）系统，还被用于指导其训练。我们使用这些评判者所评分标准的廉价词汇代理，将RAG生成器与GRPO和GDPO进行对齐，结果表明这并不能可靠地提高答案质量，反而会产生操纵评判者的输出。我们报告了三项发现。第一，评分覆盖率降低：对于来自重度复制策略的答案，RAGAS Faithfulness在28-41%的答案上不返回评分，而相同问题的基础答案中该比例仅为4-7%，因此其平均值所覆盖的答案比例更小。第二，一项受控结果：在六个匹配随机种子的2x2因子实验中，饱和格式惩罚增加了逐字复制上下文的行为（复制率为0.99，而仅做清洁处理时为0.27），因此一种常见的反操纵修复措施反而可能使复制行为恶化。第三，针对独立真值的审计：在PubMedQA上，仅统计策略所声明的答案……（摘要在此处截断）

    arXiv:2611.36485v1 Announce Type: cross  Abstract: Reference-free judges are increasingly used not only to evaluate retrieval-augmented generation (RAG) systems but to guide their training. We align RAG generators with GRPO and GDPO on inexpensive lexical proxies of the criteria these judges score, and show that this does not reliably improve answer quality and instead produces outputs that game the judges. We report three findings. First, lower score coverage: RAGAS Faithfulness returns no score for 28-41% of answers from heavily copying policies, versus 4-7% of base answers to the same questions, so its averages cover a smaller share of those answers. Second, a controlled result: in a 2x2 factorial over six matched seeds, a saturating format penalty increased verbatim context copying (copy rate 0.99, versus 0.27 for cleaning alone), so a common anti-gaming fix can make copying worse. Third, an audit against independent ground truth: on PubMedQA, counting only answers a policy states 
    
[^106]: iLens：通过隔离计算解码与编辑大语言模型和视觉-语言模型的表征

    iLens: Decoding and Editing Large Language and Vision-Language Model Representations through Isolated Computation

    [https://arxiv.org/abs/2611.36483](https://arxiv.org/abs/2611.36483)

    iLens是一个无需训练的机械可解释性工具，它通过注意力敲除将计算隔离到特定的残差嵌入上，在保留模型预训练非线性变换的同时，实现了对大语言模型和视觉-语言模型中间表征中概念的读取、编辑、注入与抑制。

    

    读出工具在机械可解释性研究中扮演着重要角色，它可以将Transformer的中间表征映射为可解释的概念。现有的线性读出方法可能遗漏那些需要通过非线性计算才能恢复的概念，而不受限制的非线性解码则可能从提示词的其他位置检索到额外的信息。我们提出了iLens，这是一个无需训练的机械可解释性工具，用于读取和编辑Transformer中间表征中的概念。通过对模型剩余层应用注意力敲除来阻断对其他词元表征的访问，iLens使读出过程仅依赖于所选取的残差嵌入，同时保留了模型预训练的非线性变换。这种隔离策略还支持有针对性的干预，可以基于概念对数几率的一阶泰勒近似，通过正则化梯度更新来注入或抑制指定的概念。大量实验……

    arXiv:2611.36483v1 Announce Type: cross  Abstract: Readout tools play an important role in mechanistic interpretability by mapping intermediate transformer representations to interpretable concepts. Existing linear readouts may miss concepts recoverable through nonlinear computation, while unrestricted nonlinear decoding can retrieve additional information from other prompt positions. We introduce iLens, a training-free mechanistic interpretability tool for reading and editing concepts in intermediate transformer representations. By applying attention knockout to block access to other token representations in the remaining layers, iLens makes the readout depend only on the selected residual embedding while retaining the model's pretrained nonlinear transformations. This isolation strategy also supports targeted interventions that inject or suppress specified concepts through a regularized gradient update based on the first-order Taylor approximation of concept log-odds. Extensive exper
    
[^107]: Ternix：基于共享缩放的学习与部署三值语言模型

    Ternix: Learning and Deploying Ternary Language Models with Shared Scaling

    [https://arxiv.org/abs/2611.36480](https://arxiv.org/abs/2611.36480)

    Ternix-9B通过在线蒸馏联合学习三值连接与共享缩放因子，并结合紧凑权重编码、查表计算与并行调度，实现了高效的CPU端大模型推理，仅用2.53 GB权重文件即达到教师模型76.9%的性能。

    

    近期，在边缘设备上运行大语言模型（LLM）的需求持续增长。以CPU为中心的部署方式能够将设备端智能扩展到没有专用GPU的硬件上，因为CPU是这类系统中最为普及的处理器。我们提出了Ternix-9B，该方法通过从Qwen3.5-9B进行在线蒸馏，联合学习所有文本参数的三值连接以及共享的分组缩放与源缩放因子。为提升CPU推理效率，我们结合了紧凑权重编码、查表计算与并行调度。在七个完整基准测试和九款x86与ARM CPU上的评估表明，Ternix-9B在仅有2.53 GB的CPU执行权重文件下取得了50.16%的平均得分（达到BF16教师模型的76.9%），在Intel Core Ultra 5笔记本电脑上的解码速度为32.19 tokens/s，在Apple M6上达到51.85 tokens/s。

    arXiv:2611.36480v1 Announce Type: cross  Abstract: Demand for running large language models (LLMs) on edge devices has continued to grow recently. CPU-centric deployment extends on-device intelligence to hardware without dedicated GPUs, as CPUs are the most ubiquitous processors across these systems. We present Ternix-9B, which jointly learns ternary connections and shared group and source scales across all text parameters through online distillation from Qwen3.5-9B. To improve CPU inference efficiency, we combine compact weight encoding, table-lookup computation, and parallel scheduling. Evaluations across seven full benchmarks and nine x86 and ARM CPUs show that Ternix-9B achieves a 50.16% mean score (76.9% of the BF16 teacher) with a 2.53 GB CPU execution weight file, while decoding at 32.19 tokens/s on an Intel Core Ultra 5 laptop and 51.85 tokens/s on Apple M6.
    
[^108]: 基于搜索树支撑的国际象棋解释

    Search-Tree-Grounded Explanations for Chess

    [https://arxiv.org/abs/2611.36459](https://arxiv.org/abs/2611.36459)

    TRACE-Chess是一个无需训练的框架，它将国际象棋引擎的搜索树证据（包括支持性与对比性证据）与LLM的解释生成相结合，使国际象棋招法的自然语言解释相比仅基于局面的基线在人工和LLM评审中分别提升6.6%和12%。

    

    国际象棋引擎能够可靠地识别强招法，但提供的自然语言解释十分有限；而大型语言模型（LLM）虽然沟通流畅，但在国际象棋搜索方面仍不可靠。我们提出了TRACE-Chess，这是一个无需训练的框架，它将基于搜索的证据发现与解释生成相分离。给定一个国际象棋局面，国际象棋引擎会构建一棵搜索树，该搜索树通过添加符合人类直觉的替代招法加以增强，并被简化为一个包含支持性证据与对比性证据的紧凑子图。随后，LLM通过递归的自底向上聚合方式，或成本更低的单次调用近似方式，将这些证据转化为解释。我们在一个包含100个Lichess谜题的分层基准上，采用人工评估和LLM作为裁判的评估方法对TRACE-Chess进行了评估。相对于仅基于局面的基线，递归生成方式使人工评估和LLM作为裁判的总体评分分别提高了6.6%和12%。单次调用…

    arXiv:2611.36459v1 Announce Type: cross  Abstract: Chess engines reliably identify strong moves but provide limited natural-language justification, whereas large language models (LLMs) communicate fluently but remain unreliable at chess search. We present TRACE-Chess, a training-free framework that separates search-based evidence discovery from explanation generation. Given a chess position, a chess engine constructs a search tree, which is augmented with human-plausible alternatives and reduced to a compact subgraph containing supporting and contrastive evidence. An LLM then transforms this evidence into an explanation through either recursive bottom-up aggregation or a lower-cost single-call approximation. We evaluate TRACE-Chess on a stratified benchmark of 100 Lichess puzzles using human assessment and LLM-as-a-judge evaluation. Relative to a position-only baseline, recursive generation improves aggregate human and LLM-as-a-judge scores by 6.6% and 12%, respectively. The single-cal
    
[^109]: 注意领域差距：后训练鲁棒性具有几何选择性

    Mind the Domain Gap: Post-Training Robustness Is Geometrically Selective

    [https://arxiv.org/abs/2611.36453](https://arxiv.org/abs/2611.36453)

    该论文提出RETENTION PROBE受控实验框架，发现GRPO（强化学习）相比SFT在保留旧能力上的优势并非训练方法本身固有，而是强烈依赖于后续训练数据所在的领域（数学、代码或摘要），表明后训练后的鲁棒性具有领域/几何上的选择性。

    

    持续适配大型语言模型（LLM）需要在获取新能力的同时不抹除旧有能力。近期研究表明，强化学习（RL）在保留已学能力方面可能优于监督微调（SFT）。然而，这些比较通常是在固定的下游训练分布下评估灾难性遗忘的，因此RL表面上呈现的优势究竟是训练方法本身固有的，还是取决于模型接下来学习的内容，尚不清楚。我们提出了RETENTION PROBE，一个用于研究这种交互作用的受控框架。我们在同一基础模型上使用相同的数学推理数据训练SFT和GRPO模型，然后在来自三个领域（数学、代码和摘要）的数据上对它们进行继续训练。我们发现，GRPO与SFT之间的能力保留差异在很大程度上取决于后续训练数据所属的领域。当后续数据为数学类时，两种方法保留（原文摘要在此处截断）……

    arXiv:2611.36453v1 Announce Type: cross  Abstract: Continually adapting Large Language Models (LLMs) requires acquiring new capabilities without erasing old ones. Recent studies suggest that reinforcement learning (RL) can preserve learned capabilities better than supervised fine-tuning (SFT). However, these comparisons usually evaluate catastrophic forgetting under a fixed downstream training distribution, leaving unclear whether the apparent advantage of RL is intrinsic to the training method or depends on what the model learns next. We introduce RETENTION PROBE, a controlled framework for studying this interaction. We train SFT and GRPO models on the same mathematical reasoning data from the same base model, and then continue training them on data from three domains: mathematics, code, and summarization. We find that the retention difference between GRPO and SFT depends strongly on the domain of subsequent training. When the subsequent data are mathematical, the two methods retain s
    
[^110]: cuDNN 线性注意力：面向 NVIDIA GPU 的优化 Mamba-2、GDN、GDP、KDA 和 GDN-2 内核

    cuDNN Linear Attention: Optimized Mamba-2, GDN, GDP, KDA, and GDN-2 Kernels for NVIDIA GPUs

    [https://arxiv.org/abs/2611.36424](https://arxiv.org/abs/2611.36424)

    NVIDIA 在 cuDNN 中发布了面向 Blackwell GPU 的五种线性注意力变体（Mamba-2、GDN、GDP、KDA、GDN-2）的开源优化融合内核，通过持久化内核设计等优化手段实现了超越现有最先进基线的加速。

    

    线性注意力用固定大小的循环状态取代了 Transformer 的 softmax 注意力，使得预填充阶段的运行时间随序列长度线性增长而非二次方增长，且每个解码步骤的运行时间保持恒定。许多近期模型采用了混合架构，其中部分层将密集注意力替换为线性注意力变体。cuDNN 现已在 Blackwell 架构（SM100、SM103）上发布针对五种线性注意力变体的优化融合内核：Mamba-2、门控 DeltaNet（GDN）、门控 DeltaProduct（GDP）、Kimi Delta Attention（KDA）和门控 DeltaNet-2（GDN-2），涵盖训练的前向和后向传播。所有内核均为开源，并随 cuDNN 一起发布，地址为 https://github.com/NVIDIA/cudnn-frontend。在本文中，我们详细介绍了相对于最先进基线实现加速的各项优化方法。我们从每次传递使用单个持久化内核开始进行内核设计。随后，在低 B·H 设定中……

    arXiv:2611.36424v1 Announce Type: new  Abstract: Linear attention replaces the softmax attention of Transformers with a fixed-size recurrent state, so that the runtime of prefill grows linearly rather than quadratically with the sequence length and the runtime of every decode step is constant in it. Many recent models have adopted a hybrid architecture where some layers swap dense attention for linear attention variants. cuDNN now ships optimized fused kernels for five linear attention variants, Mamba-2, Gated DeltaNet (GDN), Gated DeltaProduct (GDP), Kimi Delta Attention (KDA), and Gated DeltaNet-2 (GDN-2), on Blackwell (SM100, SM103), covering the training forward and backward passes. All of the kernels are open source and ship in cuDNN at https://github.com/NVIDIA/cudnn-frontend. In this paper, we walk through the optimizations that produce speedups over the state-of-the-art baselines. We start the kernel design from a single persistent kernel per pass. Then, in low $B \cdot H$ sett
    
[^111]: G3PO：在强化学习中混合利用可验证性与偏好

    G3PO: Leveraging a Hybrid Use of Verifiability and Preference in Reinforcement Learning

    [https://arxiv.org/abs/2611.36404](https://arxiv.org/abs/2611.36404)

    提出G3PO，一种词典序策略优化方法，先按可验证正确性、再按PRM偏好对补全排序，从而将可验证性与偏好两种信号有机结合，产生更稳定的强化学习训练信号。

    

    基于可验证奖励的强化学习（RLVR）在引导大语言模型（LLM）在结果确定的任务上进行推理方面表现出强大性能，而基于人类反馈的强化学习（RLHF）对于更主观的、基于推理的任务仍然是一种可行的选择。当与过程奖励模型（PRM）结合使用时尤其如此，PRM通常在人类偏好数据上训练，并越来越多地被用于塑造策略优化。然而，除了简单的加权求和之外，这两种信号很少被组合使用，也很少有工作研究这样做是否会带来更稳定的训练信号。为了填补这一空白，我们提出了组可验证性优先的偏好策略优化（G3PO），这是一种词典序策略优化策略，首先根据可验证的正确性对模型补全进行排序，然后再根据PRM偏好进行排序。我们在三个任务上评估了G3PO：医学偏倚风险评估、医学推理和数学。

    arXiv:2611.36404v1 Announce Type: new  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) has shown strong performance in eliciting reasoning in LLMs on tasks with deterministic outcomes, while Reinforcement Learning from Human Feedback (RLHF) has remained a viable option for more subjective, reasoning-based tasks. This is especially true when paired with Process Reward Models (PRMs), which are generally trained on human preference data and are increasingly used to shape policy optimisation. However, the two signals are rarely combined beyond a weighted sum, and little work has investigated whether doing so would lead to more stable training signals. To address this gap, we introduce Group verifiability-Prioritised Preference Policy Optimisation (G3PO), a lexicographic policy optimisation strategy that ranks completions first by verifiable correctness and then by PRM preference. We evaluate G3PO on three tasks: Medical Risk of Bias Assessment, Medical Reasoning, and Mathem
    
[^112]: 表征惯性：激活拼接可逆转大语言模型的微调行为

    Representational Inertia: Activation Stitching Reverses Fine-Tuned Behavior in Large Language Models

    [https://arxiv.org/abs/2611.36390](https://arxiv.org/abs/2611.36390)

    该研究发现了微调后大语言模型的“表征惯性”现象：通过在中间层拼接前身模型的激活（CAST），只需单次操作即可使模型行为逆转回微调前的状态。

    

    微调使通用语言模型能够适应特定任务，并与安全性、真实性等人类偏好保持一致。已有研究考察了这一过程所引起的表征变化，但早期的表征在训练后如何保持功能上的可用性仍不清楚。我们发现微调后的模型与其前身检查点保持着向后兼容性，我们将这一特性称为“表征惯性”。我们使用跨检查点激活拼接（CAST）来研究这一特性，该探针在选定层提供前身模型的激活，同时在下游保留微调后的计算。在六对基础模型与对齐模型的组合中，在中间深度进行单次拼接即可使模型恢复到前身模型的行为，且拼接的有效深度因模型和行为的不同而变化。仍在下游运行的微调模块无法恢复训练所赋予的行为。恢复后的文本依然流畅……

    arXiv:2611.36390v1 Announce Type: new  Abstract: Fine-tuning enables general-purpose language models to adapt to specific tasks and align with human preferences such as safety and truthfulness. Existing work has examined the representational changes induced by this process, yet it remains unclear how earlier representations remain functionally usable after training. We find that fine-tuned models retain backward compatibility with their precursor checkpoints, a property we call representational inertia. We investigate this property using cross-checkpoint activation stitching (CAST), a probe that supplies precursor activations at a selected layer while retaining the fine-tuned computation downstream. Across six pairs of base and aligned models, a single stitch at intermediate depth returns the model to precursor behavior, at depths that vary across models and behaviors. The fine-tuned blocks that still run downstream cannot restore what training installed. The reverted text remains flue
    
[^113]: ProvenanceTrace：跨金融与开放域AI系统的原子级声明验证

    ProvenanceTrace: Atomic Claim Verification Across Financial and Open-Domain AI Systems

    [https://arxiv.org/abs/2611.36371](https://arxiv.org/abs/2611.36371)

    该论文提出ProvenanceTrace企业集成框架，将LLM输出分解为原子声明并通过检索和验证将其与证据关联，在金融和开放域系统中实现声明级溯源，从而提升企业部署的可审计性与治理能力。

    

    企业对大型语言模型（LLM）的使用正在迅速扩大，但在企业信息系统（EIS）中的高风险部署，尤其是在金融等领域，仍然受到可审计性和问责制要求的制约。现有的溯源系统大多停留在文档级别，留下了声明级别的证据空白，从而增加了审查工作量和治理风险。在这篇愿景论文中，我们提出了 ProvenanceTrace 作为一种企业集成框架，它将输出分解为原子声明，并通过检索和验证将每个声明与证据关联起来（或将缺乏证据的声明标记为无支持）。我们提供了初步的概念验证（PoC）证据，旨在验证该架构在金融智能体系统和开放域问答场景中的可行性与集成可行性。这些早期结果表明，声明级别的溯源可以在异构工作流中运行，并通过证据链提升审计准备度。

    arXiv:2611.36371v1 Announce Type: new  Abstract: Enterprise use of Large Language Models (LLMs) is expanding rapidly, but high-stakes deployment in enterprise information systems (EIS), especially in domains like finance, remains constrained by auditability and accountability requirements. Existing provenance systems are mostly document-level, leaving claim-level evidence gaps that increase review effort and governance risk. In this vision paper, we present \textbf{ProvenanceTrace} as an enterprise integration framework that decomposes outputs into atomic claims and links each claim to evidence (or flags it unsupported) through retrieval and verification. We present preliminary proof-of-concept (PoC) evidence intended to validate architectural feasibility and integration viability in both a financial agentic system and open-domain question answering. These early results suggest that claim-level provenance can operate across heterogeneous workflows, improve audit readiness through evide
    
[^114]: 为什么策略提示词还不够：学习决策手册以实现公平且可审计的LLM治理

    Why Policy Prompts Are Not Enough: Learning Decision Playbooks for Fair and Auditable LLM Governance

    [https://arxiv.org/abs/2611.36355](https://arxiv.org/abs/2611.36355)

    LEDGER框架在保持官方策略提示冻结的同时，从训练错误中自动学习一个紧凑、可审计的两层决策手册，优先检查安全港例外再判断违规标准，从而修复边缘案例错误并提升LLM政策治理的公平性与可审计性。

    

    大语言模型（LLMs）被广泛用于内容审核、法律合规和安全治理等领域中以执行书面政策。在实践中，从业者通常将官方政策文档直接放入模型的策略提示（Policy Prompt）中，并运行一个冻结的评估模型作为零样本分类器。然而，高层次的策略文本未能充分规定现实世界中的边缘案例、方言细微差别和法定例外情况，导致在受保护子群体和合规边缘案例上准确率低、误报率高。我们提出了LEDGER，一个自动化框架，它在保持官方策略提示冻结的同时，从训练错误中学习一个紧凑且可审计的决策手册。在每个策略章节内，LEDGER将规则组织成一个两层决策列表，在判断违规标准之前先检查安全港例外，并通过迭代细化规则来修复边界错误，而不会推翻基础策略已经正确做出的预测。

    arXiv:2611.36355v1 Announce Type: cross  Abstract: Large language models (LLMs) are widely used to enforce written policies in content moderation, legal compliance, and safety governance. In practice, practitioners place the official policy document directly into the model's Policy Prompt and run a frozen Evaluation Model as a zero-shot classifier. However, high-level policy text leaves real-world edge cases, dialect nuances, and statutory exceptions underspecified, leading to low accuracy and high false-positive rates on protected subgroups and compliant edge cases. We introduce LEDGER, an automated framework that keeps the official Policy Prompt frozen while learning a compact, auditable Decision Playbook from training errors. Within each policy section, LEDGER organizes rules into a two-tier decision list that checks safe-harbor exceptions before violation criteria, iteratively refining rules so they fix boundary errors without overturning predictions the base policy already got rig
    
[^115]: KVFocus：一种用于RAG中选择性KV缓存重用的扰动理论Token风险评分

    KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG

    [https://arxiv.org/abs/2611.36349](https://arxiv.org/abs/2611.36349)

    该论文提出KVFocus框架，利用基于扰动理论推导的token风险评分，在预填充阶段精准选择需要重计算的KV缓存token，从而有效平衡RAG场景中答案质量与首token生成延迟之间的权衡。

    

    在检索增强生成（RAG）场景中，长输入到大语言模型（LLM）的预填充延迟是首token生成时间（TTFT）的主要组成部分。在不同LLM输入之间重用KV缓存可以降低这一成本，但重用块上产生的跨上下文不匹配会随着预填充注意力传播到解码时的logits，从而显著降低答案质量。现有的选择性重计算方法通过重新计算由经验重要性启发式规则选出的token来缓解这一问题，但它们忽略了缓存不匹配向答案侧错误的传播，因此无法有效平衡质量与TTFT之间的权衡。我们提出了基于扰动理论的KV缓存重用框架KVFocus，它在预填充过程中通过token风险评分来选择需要重计算的重用token。我们开发了一阶扰动分析，分三个阶段追踪重用误差：源端不匹配（此处摘要不完整）

    arXiv:2611.36349v1 Announce Type: new  Abstract: In retrieval-augmented generation (RAG) scenarios, the prefill delay of long inputs to large language models (LLMs) is the dominant component of the time-to-first-token (TTFT). Reusing KV caches across different LLM inputs reduces this cost, but the resulting cross-context mismatch on reused chunks significantly degrades answer quality as it propagates through prefill attention into decode-time logits. Existing selective-recomputation methods mitigate this issue by recomputing tokens chosen by empirical importance heuristics, which overlook the propagation of cache mismatches into answer-side errors, thereby failing to effectively strike the quality-TTFT trade-off. We propose a perturbation-theoretic KV cache reuse framework, KVFocus, which selects the reused tokens to recompute through a token-risk score during the prefill process. We develop a first-order perturbation analysis that traces reuse error in three stages: source mismatch on
    
[^116]: 语法加权未来：利用开放目标建模人类期望

    Grammar-Weighted Futures: Modeling Human Expectation with Open Goals

    [https://arxiv.org/abs/2611.36319](https://arxiv.org/abs/2611.36319)

    该论文提出语法加权未来模型，通过概率语法显式表征开放目标并对表层序列模型的预测进行重新加权，从而更好地建模人类在语言和音乐中基于目标完成机制的期望。

    

    行为与神经证据表明，人类在语言和音乐中的期望并非仅由表层统计规律驱动：读者和听者还会预期开放目标将如何完成——例如主语等待其动词出现，和弦进行等待其回归主和弦。我们提出了“语法加权未来”模型，在该模型中，这种预期会约束下一事件出现的概率。一个固定的表层序列模型（它能很好地预测事件但不暴露开放目标）对后续内容进行采样；一个概率语法（它显式表示开放目标但对事件的预测能力较差）对每个后续内容在多大程度上完成了所观测前缀的开放目标进行评分；这些评分再对下一事件的表层预测进行重新加权。在与Transformer、LSTM及变阶表层模型对比、测试听者对和弦进行的惊讶评分的实验中，我们提出的语法加权方法提升了对留出数据的预测能力……

    arXiv:2611.36319v1 Announce Type: new  Abstract: Behavioral and neural evidence suggests that human expectations in language and music are not driven by surface statistics alone: readers and listeners also anticipate how open goals will be completed, as a subject awaits its verb and a chord progression awaits its return to the home chord. We present Grammar-Weighted Futures, a model in which such anticipation constrains the probability of the next event. A fixed surface sequence model, which predicts events well without exposing open goals, samples continuations; a probabilistic grammar, which represents open goals explicitly but predicts events poorly, scores how well each continuation completes the goals of the observed prefix; and these scores reweight the surface prediction of the next event. Tested against listeners' surprise ratings for chord progressions with Transformer, LSTM and variable-order surface models, our proposed grammar weighting improves the prediction of held-out r
    
[^117]: METC：面向语法错误纠正的多语言错误类型分类器

    METC: Multilingual Error Type Classifier for Grammatical Error Correction

    [https://arxiv.org/abs/2611.36312](https://arxiv.org/abs/2611.36312)

    本文提出了METC，一个无需语言特定语言学工具的多语言错误类型标注系统，通过共享编辑提取器、多语言token分类器和42标签分类体系，在六种语言的评估中表现优异。

    

    错误类型标注是指为语法错误纠正中的每个编辑操作分配一个类别。现有的ERRANT风格系统依赖于特定语言的语言学工具和规则，这使得扩展到新语言变得困难。我们引入并发布了METC，这是一个多语言错误类型标注系统，它结合了共享的编辑提取器、多语言token分类器以及共享的42标签分类体系，无需任何特定语言的语言学处理流程。我们引入了两种互补的评估协议，在六种语言中对METC进行评估：（a）参考匹配，衡量系统复现语料库所选定分类体系的程度；（b）LLM可接受性评判，评估每个系统自身的标签是否恰当地描述了其编辑操作，从而在不兼容的分类体系之间实现直接比较。在直接可接受性评判中，METC在大多数评估语言中位居已发布系统的首位，并在所有语言中均位列最佳系统之列。针对英语等语言的系统盲人类评估研究…

    arXiv:2611.36312v1 Announce Type: new  Abstract: Error-type annotation assigns a category to each grammatical error correction edit. Existing ERRANT-style systems rely on language-specific linguistic tools and rules, making extension to new languages difficult. We introduce and release METC, a multilingual error-type annotation system that combines a shared edit extractor, a multilingual token classifier, and a shared 42-label taxonomy without requiring language-specific linguistic pipelines. We introduce two complementary protocols to evaluate METC in six languages: (a) reference matching measures how closely a system reproduces a corpus's chosen taxonomy; and (b) LLM acceptability judging evaluates whether each system's own label describes its edit, enabling direct comparison across incompatible taxonomies. Direct acceptability judging places METC first among the published systems in most evaluated languages and among the best in all of them. System-blind human studies in English and
    
[^118]: BALANCER：通过自适应动态上下文提取实现平衡化智能体学习以解决困难词义消歧问题

    BALANCER: Balanced Agentic Learning via Adaptive dyNamic Context ExtRaction for Hard Word Sense Disambiguation

    [https://arxiv.org/abs/2611.36259](https://arxiv.org/abs/2611.36259)

    该论文提出BALANCER框架，通过智能体化LLM自适应动态提取上下文并检索整合外部知识，确保推理过程中对所有词义的平衡考量，从而显著提升低频同形异义词的词义消歧性能。

    

    基于数万亿词元训练的大型语言模型（LLMs）在捕捉常见词汇语义方面展现出强大能力。然而，这些模型在处理低频同形异义词时仍存在困难，因为这类词义在训练数据中代表性不足，且在推理过程中受到的关注有限。因此，对此类词义的误读可能会引发严重的下游错误传播，尤其是在特定领域场景中。我们提出了一种由智能体化LLM驱动的流水线，该流水线能够动态检索并整合外部知识以增强词义解读。所提出的框架在推理过程中促进对所有可能词义的平衡考量，从而能够更准确地识别上下文中的目标含义。我们将该方法与经过两步微调的低参数量LLM基线进行了对比测试，结果表明，强制实施平衡的词义表征显著提升了词义消歧（WSD）性能。

    arXiv:2611.36259v1 Announce Type: new  Abstract: Large Language Models (LLMs), trained on trillions of tokens, demonstrate strong capabilities in capturing common lexical semantics. However, these models still struggle with less frequent homonyms, which are underrepresented in training data and receive limited attention during inference. As a result, misinterpretations of such senses can propagate substantial downstream errors, especially in domain-specific contexts. We propose an Agentic LLM-driven pipeline that dynamically retrieves and integrates external knowledge to enhance sense interpretation. The proposed framework promotes balanced consideration of all possible word senses during the reasoning process, enabling more accurate identification of the intended meaning in context. We benchmark our approach against two-step fine-tuned, low-parameter LLM baselines and show that enforcing balanced sense representation significantly improves Word Sense Disambiguation (WSD) performance. 
    
[^119]: 研究推理增强在隐式情感分析参数高效微调中的作用

    Investigating the Role of Reasoning Augmentation in Parameter-Efficient Fine-Tuning for Implicit Sentiment Analysis

    [https://arxiv.org/abs/2611.36255](https://arxiv.org/abs/2611.36255)

    本文提出利用GPT-4o蒸馏的结构化推理依据来增强基于LoRA的参数高效微调框架，使Gemma-7B在隐式情感分析上媲美110亿参数模型，并发现推理增强在主观领域有益但在客观技术领域会因过度解读而引入噪声。

    

    隐式情感分析（ISA）需要标准监督模型中通常缺失的复杂推理能力。本文探索了参数高效微调（PEFT）在ISA中的应用潜力，采用Gemma-7B模型并结合低秩适应（LoRA）技术。我们提出了一个推理感知框架，通过从GPT-4o蒸馏得到的结构化语言推理依据来增强训练过程。在SemEval-2014基准上的实验表明，我们的框架显著优于基于BERT和基于提示的基线方法，性能可媲美110亿参数的模型。关键的是，我们发现了一种领域依赖性：推理增强通过弥合语义差距，在主观场景（餐厅评论）中提升了性能，但在客观技术领域（笔记本电脑评测）中，由于对事实规格的过度解读，反而可能引入有害噪声。

    arXiv:2611.36255v1 Announce Type: new  Abstract: Implicit Sentiment Analysis (ISA) demands complex reasoning often absent in standard supervised models. This paper explores the potential of parameter-efficient fine-tuning (PEFT) for ISA using Gemma-7B with Low-Rank Adaptation (LoRA). We introduce a reasoning-aware framework that augments training with structured linguistic rationales distilled from GPT-4o. Experiments on SemEval-2014 benchmarks demonstrate that our framework significantly outperforms BERT-based and prompt-based baselines, achieving parity with 11B-parameter models. Crucially, we identify a domain dependency: while reasoning augmentation enhances performance in subjective contexts (Restaurant) by bridging semantic gaps, it can introduce detrimental noise in objective technical domains (Laptop) through the over-interpretation of factual specifications.
    
[^120]: Nexus：让每一台设备都能安全运行设备端AI

    Nexus: Empowering Every Device with Safe On-Device AI

    [https://arxiv.org/abs/2611.36245](https://arxiv.org/abs/2611.36245)

    该论文提出Nexus——一个端到端的设备端AI安全部署框架，通过在排序前进行安全检查、交付模型并在真实设备上实测，在真实手机上实现了180个测试项中171项与服务器判定一致，且所有判定安全的模型均成功加载。

    

    手机、笔记本电脑和台式机等日常设备如今已能离线运行语言模型，但它们受计算能力限制，内存通常只有8到32GB，而且适配一台设备的模型未必适配另一台。要为给定设备选择一个同时匹配的模型、文件格式和精度十分困难，糟糕的选择甚至可能导致设备无法恢复。现有工作仅改进了量化或运行时速度等单一环节，而估计内存适配性的工具从不真正运行模型。目前缺失的是一条端到端的路径：在任何排序之前先进行安全检查，交付所选模型，并在设备上对其进行实际测量。我们将这条路径构建为Nexus，并在一部真实手机、模拟的小型设备和服务器上进行了测试：在手机上，所部署的模型在180个条目中有171个与服务器端的通过/不通过判定一致，且所有在设备上被判定为安全的模型均成功加载。代码：https://github.com/qpiai/nexus

    arXiv:2611.36245v1 Announce Type: cross  Abstract: Everyday devices such as phones, laptops and desktops can now run language models offline, but they are compute-constrained and typically have between 8 and 32 GB of memory, and a model that fits one device may not fit another. Choosing a model, a file format and a precision that together fit a given device is hard, and a poor choice could leave the device unrecoverable. Existing work improves single stages such as quantization or runtime speed, and tools that estimate memory fit never run the model. What is missing is an end-to-end path that checks safety before any ranking, delivers the chosen model, and measures it on the device. We build that path as Nexus and test it on one real phone, emulated small devices and a server: on the phone, a deployed model matched the server's pass or fail on 171 of 180 items, and every model marked safe on the devices loaded successfully. Code: https://github.com/qpiai/nexus
    
[^121]: 不可预测但符合预期：大语言模型中的信息量效应

    Unpredictable But Expected: Informativity Effects in Large Language Models

    [https://arxiv.org/abs/2611.36231](https://arxiv.org/abs/2611.36231)

    该研究考察大语言模型是否表现出人类阅读中已证实的信息量效应，发现模型惊奇度无法捕捉反转效应，而推理模型仅在语境包含显式语义线索时才在言语化判断中表现出信息量效应。

    

    人类理解者不仅对话语的可预测性敏感，也对话语的信息量敏感：在那些引发对新信息期待的语境中（例如，一个令人惊讶的主角），不可预测但信息丰富的续写比可预测的续写更容易处理。我们研究这种在人类阅读时间数据中被充分记录的**信息量效应**是否也出现在大语言模型中。我们发现，模型惊奇度并不能捕捉这种反转效应（即不可预测的续写比可预测的续写更容易处理）。相比之下，当语境允许信息性内容时，句子补全变得更加多样且更不典型。推理模型的言语化判断表现出信息量效应——但仅当语境通过显式语义线索引发信息量期待时才会出现。我们的结果表明，在处理难度的惊奇度解释框架下，模型的下一个词分布……

    arXiv:2611.36231v1 Announce Type: new  Abstract: Human comprehenders are sensitive not only to how predictable an utterance is, but also to how \textit{informative} it is: in contexts that raise expectations of newsworthy content (e.g., a surprising protagonist), unpredictable but informative continuations are easier to process than predictable ones. We investigate whether such \textbf{informativity effects}, well documented in human reading times, also arise in LLMs. We find that model surprisal does not capture the reversal effect (that an unpredictable continuation is easier to process than a predictable one). In contrast, sentence completions become more variable and less typical when the context licenses informativity. Verbalized judgments from reasoning models exhibit informativity effects --- but only when the context raises informativity expectations through explicit semantic cues. Our results suggest that under a surprisal account of processing effort, models' next-word distri
    
[^122]: 分组混合专家

    Grouped Mixture-of-Experts

    [https://arxiv.org/abs/2611.36205](https://arxiv.org/abs/2611.36205)

    提出分组混合专家（GMoE）架构，通过将隐藏状态投影到多个独立路由的低维分组并结合与训练对齐的参数化方法，在恒定激活计算预算下显著提升稀疏性扩展效率，细粒度MoE需要约1.79倍的稀疏比才能达到相同的验证损失。

    

    细粒度专家分割已成为现代混合专家架构的基石。沿着一个正交维度扩展这一设计，我们提出了分组混合专家（GMoE），它将隐藏状态投影到多个低维分组中，每个分组拥有独立的路由器和专属的专家池，然后将它们的输出合并回残差流。为了将这种分组架构整合到已有的细粒度MoE训练方案中，我们开发了一种与训练对齐的参数化方法，使其无需额外的超参数调优即可复用。该架构及其定制参数化共同在恒定激活计算预算下提升了稀疏性扩展效果。幂律拟合表明，细粒度MoE需要约1.79倍于GMoE的稀疏比才能达到相同的验证损失。在扩展至690亿参数规模时，GMoE在全部13个基准测试上均优于其细粒度基线。

    arXiv:2611.36205v1 Announce Type: cross  Abstract: Fine-grained expert segmentation has become a cornerstone of modern mixture-of-experts (MoE) architectures. Extending this design along an orthogonal dimension, we introduce Grouped Mixture-of-Experts (GMoE), which projects the hidden state into multiple low-dimensional groups, each with an independent router and dedicated expert pool, before merging their outputs back into the residual stream. To integrate this grouped architecture into established fine-grained MoE training recipes, we develop a training-aligned parameterization that enables their reuse without additional hyperparameter tuning. Together, the architecture and its tailored parameterization improve sparsity scaling at a constant active-compute budget. Power-law fits indicate that fine-grained MoE requires approximately 1.79 times GMoE's sparsity ratio to achieve the same validation loss. Scaling up to 69B parameters, GMoE outperforms its fine-grained baseline on all 13 b
    
[^123]: GPTKB Studio：从任意语言模型即时构建任意主题的消歧知识库

    GPTKB Studio: Building Disambiguated Knowledge Bases from Any Language Model, on Any Topic, On the Fly

    [https://arxiv.org/abs/2611.36191](https://arxiv.org/abs/2611.36191)

    GPTKB Studio是一个开源的交互式Web系统，用户可通过浏览器从任意兼容OpenAI的语言模型即时配置并构建任意主题、带完全可审计消歧功能的知识库，并支持实时监控与导出。

    

    知识物化将对大语言模型（LLM）知识的研究从回答预定义的基准问题转变为系统地提取完整的知识库（KB）。然而，现有方法大多将物化限制在离线流程中，使得知识库仅能作为预先计算好的产物被使用。我们提出了GPTKB Studio，一个开源的、交互式的知识物化Web系统。用户可以在浏览器中配置物化任务，指定兼容OpenAI的API端点、主题、种子实体、语言、提示词、停止标准以及各阶段所使用的不同模型。用户可以实时监控任务进度，以相互链接的HTML页面形式浏览生成的知识库，或将其下载为SQL数据库。系统后端继承了GPTKB 2.0（Hu et al., 2026b）的即时消歧流水线，能够生成规范化的实体、关系和类别，并附带完全可审计的消歧决策。我们评估了系统的速度、可扩展性和领域……（原文摘要在此处截断）

    arXiv:2611.36191v1 Announce Type: new  Abstract: Knowledge materialization shifts the study of LLM knowledge from answering predefined benchmark questions to systematically extracting entire knowledge bases (KBs). Yet, existing approaches have largely confined materialization to offline processes, making KBs available only as precomputed artifacts. We present GPTKB Studio, an open-source, interactive web system for knowledge materialization. Users can configure materializations in their browser, specifying an OpenAI-compatible endpoint, topic, seed entity, language, prompts, stopping criteria, and separate models for each phase. They can monitor progress in real time, explore the resulting KB as interlinked HTML pages, or download it as a SQL database. The backend inherits the on-the-fly disambiguation pipeline of GPTKB 2.0 (Hu et al., 2026b), producing canonicalized entities, relations, and classes with fully auditable disambiguation decisions. We evaluate speed, scalability, and doma
    
[^124]: SBERT-InterpEVAL：用于细粒度心理健康主题分类的大语言模型语义评估框架

    SBERT-InterpEVAL: A Semantic Evaluation Framework for Large Language Models in Fine-Grained Mental Health Topic Classification

    [https://arxiv.org/abs/2611.36170](https://arxiv.org/abs/2611.36170)

    本文提出SBERT-InterpEVAL语义评估框架，用于公平评估领域适应与通用领域大语言模型在涵盖28种以上心理健康主题的细粒度分类任务中的语义表现，以应对数据集稀缺和评估方法不统一的问题。

    

    据估计，2023年欧盟有46%的公民经历过心理社会问题，这凸显了对可扩展工具以支持心理健康医疗服务的需求。自然语言处理可以通过自动分析用户的书面表达来辅助临床医生，实现诊断和纵向监测。虽然先前的研究主要集中在微调语言模型以识别特定的心理健康状况（如焦虑或抑郁），但尚不清楚与通用领域的对应模型相比，领域适应的模型是否能够泛化到对多样化心理健康主题（包括病症、原因和症状）的细粒度分类任务。由于标注丰富的数据集稀缺，以及缺乏跨不同语言模型架构的公平评估方法，这一挑战变得更加严峻。为了弥补这些空白，我们评估了两个包含超过28个心理健康主题的对话数据集……

    arXiv:2611.36170v1 Announce Type: cross  Abstract: It is estimated that 46% of EU citizens experienced psychosocial issues in 2023, highlighting the need for scalable tools to support mental healthcare. Natural language processing can assist clinicians by automatically analyzing users' written expressions, enabling diagnosis and longitudinal monitoring. While prior research has focused on fine-tuning language models to identify specific mental health conditions (e.g., anxiety or depression), it remains unclear whether domain-adapted models generalize to fine-grained classification of diverse mental health topics, including conditions, causes, and symptoms, compared with their general-domain counterparts. This challenge is compounded by the scarcity of richly annotated datasets and the lack of fair evaluation methodologies across different language model architectures. To address these gaps, we evaluate two conversational datasets comprising more than 28 mental health topics and introdu
    
[^125]: 折纸作为程序性状态转换推理的真实图像基准测试

    Origami as a Real-Image Benchmark for Procedural State-Transition Reasoning

    [https://arxiv.org/abs/2611.36124](https://arxiv.org/abs/2611.36124)

    该论文提出将折纸作为基于真实图像的程序性状态转换推理新基准，引入了包含逐步折叠图像、文本条目和难度标注的OrigamiTrace数据集，并定义了自主状态转换与人类引导协作转换两个任务，以联合评估具身智能的程序正确性、局部几何敏感性和人机协作能力。

    

    通用具身智能系统正日益被期望能够理解多模态指令并执行精细的物理任务。然而，许多操作类基准测试在联合评估程序正确性、局部几何敏感性和人类引导纠正方面支持有限。我们提出将折纸作为基于真实图像的程序性状态转换推理基准。折纸需要诸如塞入、插入、翻转以及折叠重叠层等精确操作，使其成为研究物理状态转换的专注领域。我们引入了OrigamiTrace数据集，其中包含逐步折叠图像、文本条目和难度标注，并定义了两个任务：从多模态指令中自主进行状态转换，以及人类引导的协作式状态转换。与基于折痕图或示意图的折纸基准不同，所提出的基准植根于真实折纸过程的照片。

    arXiv:2611.36124v1 Announce Type: cross  Abstract: General-purpose embodied AI systems are increasingly expected to interpret multimodal instructions and perform fine-grained physical tasks. However, many manipulation benchmarks provide limited support for jointly evaluating procedural correctness, local geometric sensitivity, and human-guided correction. We propose origami as a benchmark based on real images for procedural state-transition reasoning. Origami requires precise operations such as tucking, inserting, reversing, and folding overlapping layers, making it a focused domain for studying physical state transitions. We introduce OrigamiTrace, a dataset of step-by-step folding images, textual entries, and difficulty annotations, and define two tasks, i.e., autonomous state transitions from multimodal instructions and human-guided collaborative transitions. Unlike crease-pattern- or diagram-based origami benchmarks, the proposed benchmark is grounded in photographs of actual inter
    
[^126]: 当数据选择能实现自我回报时：固定预算下的价值、证据与下一步检验方向

    When Data Selection Pays for Itself: Fixed-Budget Value, Evidence, and What to Test Next

    [https://arxiv.org/abs/2611.36110](https://arxiv.org/abs/2611.36110)

    该论文提出了在固定总预算下评估训练数据选择方法实际价值的新框架，指出数据选择的收益来源是异质的（去重、质量、相关性等各不相同），且当选择成本与训练共享预算时会相互影响，主张以既定预算与复用条件下的实际性能作为衡量标准，并为后续检验指明了方向。

    

    数据选择已经在改善模型训练所用的数据，而这些改善并非单一类型的收益。去重与覆盖率、质量与多样性、以及目标相关性各自移除不同的样本，在不同的环节付出决策成本，并留下不同的可复用对象。仅保留数据池中的一定比例并不能说明买到的是哪一种收益。一旦选择数据的成本与训练共享同一预算，同一预算也会反过来改变哪些数据值得选择，因此仅从事先选定的子集中扣除选择器的成本只是众多决策之一。计入自身开销的去重、算力受限条件下的比较、以及在训练过程中动态更新的选择器，已经定位了这张图谱的若干片段。一个方案的实际价值，应体现在既定总预算和既定复用条件下所能达到的性能：收益来自何处、成本在何处支付、什么可以被复用，以及模型或目标的何种改变……（原文截断）

    arXiv:2611.36110v1 Announce Type: cross  Abstract: Selection already improves the data a model trains on, and the improvements are not one kind of gain. Deduplication and coverage, quality and diversity, and target relevance remove different examples, pay for the decision in different places, and leave different objects to reuse. A retained fraction of the pool does not say which of those gains was bought. Once the cost of choosing the data shares a budget with training, the same budget also changes which data are worth choosing, so subtracting a selector's cost from a subset chosen in advance is only one of the decisions. Deduplication that counts its overhead, compute-constrained comparisons, and selectors that update during training already locate pieces of this map. The practical value of a plan is the performance it attains under a stated total budget and a stated reuse condition: where the gain comes from, where the cost is paid, what can be reused, and which change of model, tar
    
[^127]: 语音合成中的突显度与边界强度调制

    Prominence and Boundary Strength Modulation in Speech Synthesis

    [https://arxiv.org/abs/2611.36104](https://arxiv.org/abs/2611.36104)

    本文在FastSpeech2架构中以突显度和边界强度为韵律表示研究多种韵律调制与控制策略，实验表明基于标签的系统可控性最佳，而韵律感知尤其能改善边界强度调制。

    

    在文本到语音合成（TTS）中，从文本预测和控制韵律是一项艰巨的挑战。先前的研究表明，来自参考标注（oracle）的韵律注释可以使TTS模型受益，改善其韵律表现及可控性，并且可以仅从文本进行预测。在本文中，我们在FastSpeech2架构中研究了不同的韵律调制与控制策略，使用突显度（prominence）和边界强度（boundary strength）作为表示。我们在法语有声书数据集上比较了几种韵律感知TTS系统的性能，这些系统使用内部连续预测器和/或数据驱动标签进行训练。通过向这些系统提供外部韵律引导来测试其可控性。实验结果表明，基于标签的系统表现出最佳的可控性，而韵律感知尤其改善了边界强度调制。

    arXiv:2611.36104v1 Announce Type: new  Abstract: In Text-to-Speech synthesis (TTS), the prediction and control of prosody from text is a difficult challenge. Previous studies have shown that prosodic annotations from an oracle benefit TTS models, improve their prosodic rendering as well as their controllability, and can be predicted solely from text. In this paper, we investigate different strategies of prosodic modulation and control in a FastSpeech2 architecture, using prominence and boundary strength as representation. We compare the performance of several prosody-informed TTS systems, trained with internal continuous predictors and/or data-driven labels, on a French audiobook dataset. Their controllability is tested by providing them with external prosodic guidance. Labelbased systems exhibit the best controllability in our experiments, while prosody-awareness especially improves boundary strength modulation.
    
[^128]: 基于隐式带宽扩展的编解码器训练用于高保真语音合成

    Codec training with implicit bandwidth extension for high fidelity speech synthesis

    [https://arxiv.org/abs/2611.36094](https://arxiv.org/abs/2611.36094)

    该论文提出一种在输入端使用低保真度语音训练编解码器、让模型隐式学习带宽扩展（BWE）任务从而输出高保真语音的新方法，在语音合成上优于标准训练方式，并无需额外组件即达到最先进的带宽扩展性能。

    

    许多现代最先进的语音合成系统都基于两个独立训练的组件：1）神经编解码器；2）给定待生成文本并预测编解码器码字的类LLM模型。虽然该方案在较低保真度的语音上有效，但要实现高度自然的高保真语音，我们需要将该方法扩展到输出高保真波形。标准做法是在训练期间将目标波形作为编解码器模型的输入，依靠模型学习能够很好地重建语音且可被下游模型预测的码字。与此不同，我们提出一种编解码器方法，在输入端使用较低保真度的语音进行训练，并输出高保真语音。这要求模型隐式地学习带宽扩展（BWE）任务。实验证明，所提出的方法在语音合成方面优于标准方法，并且在无需额外组件的情况下实现了最先进的带宽扩展性能。

    arXiv:2611.36094v1 Announce Type: cross  Abstract: Many modern state-of-the-art speech synthesis systems are based on two independently-trained components: 1) a neural codec, 2) an LLM-like model which predicts codec codes given the text to be generated. Whilst effective on lower fidelity speech, to achieve highly natural high fidelity speech we need to scale the approach to output high fidelity waveforms. The standard approach is to provide the target waveform at the input to the codec model during training, relying on the model to learn codes that reconstruct speech well and are predictable by downstream models. Instead, we propose a codec approach which trains on lower fidelity speech at the input and outputs high fidelity speech. This requires the model to implicitly learn the task of bandwidth extension (BWE). The proposed approach is demonstrated to outperform the standard approach for speech synthesis and achieves state-of-the-art BWE performance without requiring additional com
    
[^129]: TAPD：面向语音语言模型副语言生成的TTS引导声学策略蒸馏

    TAPD: TTS-Guided Acoustic Policy Distillation for Paralinguistic Generation in Speech Language Models

    [https://arxiv.org/abs/2611.36091](https://arxiv.org/abs/2611.36091)

    提出TAPD框架，将冻结的可控TTS模型作为在线声学教师，通过音频块边界处的局部化反馈蒸馏语音语言模型的音频token策略，无需共享分词器或输出空间即可纠正副语言生成中的情感平淡、语速不稳等声学错误。

    

    TTS合成的语音已成为微调语音语言模型的常见监督来源。然而，这种基于TTS合成的监督微调（SFT）仅将TTS模型视为离线教师，无法对学生的在线生成提供反馈，导致学生模型自身策略下产生的声学错误——如情感平淡、语速不稳定、音量不当——无法得到纠正。我们提出了TAPD，一种TTS引导的声学策略蒸馏框架，它使用一个冻结的可控TTS模型作为轻量级声学教师，对语音大语言模型（学生）进行后训练。在每次学生模型生成 rollout 之后，TAPD 在每个音频块边界处评估累积的语音前缀，并将与新追加块相关的尾区域教师强制NLL作为局部化反馈。该反馈被映射到学生的音频token策略上，而无需共享分词方式、输出空间或教师logits，从而实现异构声学蒸馏。

    arXiv:2611.36091v1 Announce Type: new  Abstract: TTS-synthesized speech has become a common source of supervision for fine-tuning speech language models. However, this kind of TTS-synthetic SFT treats TTS models only as offline teachers and provides no feedback on the student's online generation, leaving the student's on-policy acoustic errors such as flattened emotion, unstable speaking rate, and inappropriate loudness uncorrected. We propose TAPD, a TTS-guided acoustic policy distillation framework that uses a frozen controllable TTS model as a lightweight acoustic teacher for speech LLM (student) post-training. After each student rollout, TAPD evaluates the cumulative speech prefix at each audio-chunk boundary and assigns the tail-region teacher-forcing NLL associated with the newly appended chunk as localized feedback. This feedback is mapped to the student's audio-token policy without requiring shared tokenization, output space, or teacher logits, enabling heterogeneous acoustic d
    
[^130]: 简单足矣：用于提示词优化的ReAct智能体

    Simplicity is Enough: ReAct Agents for Prompt Optimization

    [https://arxiv.org/abs/2611.36061](https://arxiv.org/abs/2611.36061)

    该论文提出轻量级框架ReAPO，将提示词优化转化为基于ReAct循环并辅以评估与反思工具的智能体过程，无需复杂定制机制即可匹配或超越专业提示词优化方法。

    

    近期，提示词优化通常通过日益专业化的搜索流程和进化框架来实现。在这项工作中，我们探究了这种复杂性是否是取得有竞争力性能所必需的。我们提出了ReAPO（ReAct Agents for Prompt Optimization），这是一个轻量级框架，它将提示词优化转化为一个智能体过程，该过程构建于ReAct循环之上，并通过评估和反思工具加以增强。ReAPO不依赖定制的优化机制，而是通过错误分析、反思推理以及针对优化目标的验证来迭代地改进提示词。我们在多个成熟基准上评估了ReAPO，涵盖多跳问答、数学推理、事实核查、指令遵循和隐私敏感的委托任务，同时也在真实的企业级智能体任务上进行了评估。在所有这些场景中，这一智能体优化器能够匹配或超越专业化的提示词优化方法。

    arXiv:2611.36061v1 Announce Type: cross  Abstract: Prompt optimization has recently been approached with increasingly specialized search procedures and evolutionary frameworks. In this work, we ask whether such complexity is necessary to achieve competitive performance. We introduce ReAPO (ReAct Agents for Prompt Optimization), a lightweight framework that casts prompt optimization as an agentic process built around a ReAct loop augmented with evaluation and reflection tools. Rather than relying on bespoke optimization machinery, ReAPO iteratively refines prompts through error analysis, reflective reasoning, and validation against the optimization objective. We evaluate ReAPO on several established benchmarks spanning multi-hop question answering, mathematical reasoning, fact verification, instruction following, and privacy-conscious delegation, as well as on real enterprise agentic tasks. Across these settings, this agentic optimizer can match or outperform specialized prompt optimiza
    
[^131]: CHiLLER：基于校准的人机协同简答题评分与有据反馈系统

    CHiLLER: Calibrated Human-in-the-Loop Short-Answer Grading with Grounded Feedback

    [https://arxiv.org/abs/2611.36012](https://arxiv.org/abs/2611.36012)

    CHiLLER是一个基于开放权重LLM的本地部署人机协同评分系统，通过校准置信度路由、可解释性归因和课程材料检索反馈，仅需人工审核16.1%的答案即可捕获75%的较大评分错误，兼顾了可靠性、透明度与隐私保护。

    

    大型语言模型（LLM）为自动化评分提供了有前景的能力，但其在教育评估中的应用引发了关于评分可靠性、透明度和学生数据隐私的担忧。我们提出了CHiLLER，一个基于开放权重LLM构建的本地部署、人机协同评分系统。该系统结合了基于校准置信度的路由机制（选择性地将不确定的预测转交给教师）以及基于梯度的词元归因和从课程材料中检索得到的有据反馈。教师可以检查预测结果、调整分数，并提供修正用于后续的模型适配。在180份留出的学生答案上进行评估，该系统仅将16.1%的答案路由至人工审核，同时捕获了75%的较大评分错误。通过在本地可部署架构中整合选择性评分、可解释性和有据反馈，CHiLLER为AI辅助评估提供了一种实用的方法……

    arXiv:2611.36012v1 Announce Type: new  Abstract: Large Language Models (LLMs) offer promising capabilities for automated grading, but their adoption in educational assessment raises concerns about grading reliability, transparency, and student data privacy. We present CHiLLER, an on-premise, human-in-the-loop grading system built on open-weight LLMs. The system combines calibrated confidence-based routing, which selectively defers uncertain predictions to teachers, with gradient-based token attribution and retrieval-grounded feedback from course materials. Teachers can inspect predictions, adjust grades, and provide corrections for subsequent model adaptation. Evaluated on 180 held-out student answers, the system routes only 16.1% of answers for human review while capturing 75% of large grading errors. By integrating selective grading, explainability, and source-grounded feedback in a locally deployable architecture, CHiLLER offers a practical approach to AI-assisted assessment that pr
    
[^132]: 在策略自蒸馏无需经过验证的特权信息

    On-Policy Self-Distillation Does Not Require Verified Privileged Information

    [https://arxiv.org/abs/2611.35936](https://arxiv.org/abs/2611.35936)

    该论文发现在策略自蒸馏（OPSD）中，专家提供的特权推理轨迹即使错误也不影响学生模型受益于其更先进的推理方式，而监督微调则必须依赖正确的轨迹才能取得良好效果。

    

    在策略自蒸馏（OPSD）通过让大语言模型在自身的采样结果上进行训练，其训练目标由同一模型（作为教师）生成，并以特权信息为条件，这些特权信息通常是经过验证的参考解答或推理轨迹。在本项聚焦性贡献中，我们研究特权轨迹是否必须是正确的（即以正确答案结尾）。我们在纯文本和视觉-语言数学推理任务上的实验表明，来自（更大的）专家模型的特权轨迹的正确性对OPSD基本无关紧要，这意味着OPSD学生模型即使面对错误的轨迹，也能从专家更先进的推理方式中受益。然而，同样的结论并不适用于监督微调：在错误的专家轨迹上进行SFT训练得到的学生模型明显弱于在正确轨迹上训练的学生模型。为了解释这种不对称性，我们探测了教师的训练信号……（原文摘要在此处截断）

    arXiv:2611.35936v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) trains a large language model on its own rollouts, with targets produced by the same model (as a teacher), while conditioned on \textit{privileged information}. The privileged information is typically \textit{verified} reference solutions or reasoning trajectories. In this focused contribution, we investigate whether the privileged trajectory must be correct (i.e., conclude with a correct answer). Our experiments on text-only and vision-language mathematical reasoning render the correctness of privileged trajectories from a (larger) expert mostly inconsequential for OPSD, suggesting that an OPSD student benefits from the expert's more advanced reasoning even when incorrect. The same, however, does not hold for supervised fine-tuning: SFT-ing on incorrect expert trajectories yields significantly weaker students than training on correct ones. To explain this asymmetry, we probe the teacher's training sign
    
[^133]: 视频多模态大语言模型隐式地采用早期融合：面向原生视频训练的架构启示

    Video MLLMs Are Implicitly Early In-Fusion: Architectural Lessons for Native Video Training

    [https://arxiv.org/abs/2611.35913](https://arxiv.org/abs/2611.35913)

    该论文通过注意力阻断与帧序漂移分析发现，现有视频多模态大语言模型的跨帧信息绑定主要发生在网络较低层，说明早期融合架构足以支撑视频理解，为原生视频训练的架构设计提供了启示。

    

    大多数视频多模态大语言模型（MLLM）使用独立的编码器处理视觉信息，或在每一层中复制模态特定的参数。近期针对静态图像的研究表明，仅将专用视觉能力置于解码器的早期层——这一设计被称为“早期融合”——就已经足够。而视频还需要跨帧绑定信息，早期融合是否适用于视频仍是一个悬而未决的问题。在本文中，我们考察了现有视频MLLM中这种跨帧绑定发生在何处。我们分析了来自Gemma 4和Qwen3-VL系列的五个开源权重模型，涵盖无编码器、配备ViT、稠密和稀疏MoE等多种设计。通过在Video-Index上使用无需训练的前缀注意力阻断以及正序与逆序帧漂移实验，我们发现了三个一致的规律。首先，跨帧注意力仅在所有模型的后半层中起重要作用：在超过一半深度之后阻断它，决策保持的变化最多只有3.1分。

    arXiv:2611.35913v1 Announce Type: cross  Abstract: Most video multimodal large language models (MLLMs) process vision with a standalone encoder, or duplicate modality-specific parameters in every layer. Recent work on static images shows that placing dedicated visual capacity only in the early decoder layers, a design called early in-fusion, is sufficient. Video additionally requires binding information across frames, and whether early in-fusion extends to video remains open. In this paper, we examine where this binding occurs in existing video MLLMs. We analyze five open-weights models from the Gemma 4 and Qwen3-VL families, spanning encoder-free, ViT-equipped, dense, and sparse MoE designs. Using training-free prefix attention knockouts and forward-versus-reversed frame drift on Video-Index, we find three consistent patterns. First, cross-frame attention matters only in the lower half of every model: blocking it beyond half depth shifts decision preservation by at most 3.1 points. Se
    
[^134]: 超越人格提示：潜在条件化语言模型作为心理测量学有效的合成受访者

    Beyond Persona Prompting: Latent-Conditioned Language Models as Psychometrically Valid Synthetic Respondents

    [https://arxiv.org/abs/2611.35882](https://arxiv.org/abs/2611.35882)

    该研究提出冻结指令微调语言模型，通过软前缀和低秩适配器注入从人类数据估计的大五人格潜在分数，并直接从数字词元logits读取李克特回答，从而构建出能够重现人类五因子结构、可跨量表迁移且心理测量学有效的合成受访者群体。

    

    大语言模型已被提议作为“硅基样本”——即在调查和心理测量研究中替代人类参与者的合成受访者。现有方法大多通过人格描述来提示模型并读取其回答，我们证明这种方式只能微弱地重现人类的因子结构。相反，我们保持指令微调模型冻结不变，训练软前缀和低秩适配器，将从人类数据估计的连续五维大五人格潜在分数注入模型。我们直接从模型的下一词元数字logits中读取每个李克特量表的回答，并通过从人类因子分数的经验协方差中采样潜在变量来构建合成群体。由此得到的硅基群体在留出题项上与人类五因子结构达到了可接受的因子一致性（Tucker一致性系数 ≈ 0.85），并能迁移到具有不同题项和题项格式的另一量表（IPIP → BFI-2……）

    arXiv:2611.35882v1 Announce Type: cross  Abstract: Large language models have been proposed as "silicon samples" -- synthetic respondents that stand in for human participants in survey and psychometric research. Existing approaches mostly prompt a model with a persona description and read back answers, which we show reproduces human factor structure only weakly. Instead, we keep an instruction-tuned model frozen and train a soft prefix and low-rank adapters that inject a continuous five-dimensional Big Five latent score estimated from human data. We read each Likert response directly from the model's next-token digit logits, and we build a synthetic population by sampling latents from the empirical covariance of human factor scores. The resulting silicon population attains fair factor congruence with the human five-factor structure on held-out items (Tucker congruence $\approx$ 0.85), transfers to a different inventory with different items and item format (IPIP $\rightarrow$ BFI-2 $\ap
    
[^135]: 一种从已发表文献中提取寿命曲线的低成本大语言模型方法

    A low-cost LLM method to extract lifespan curves from published articles

    [https://arxiv.org/abs/2611.35839](https://arxiv.org/abs/2611.35839)

    该研究提出一种低成本视觉-语言模型方法，仅需一个提示词即可从已发表文献的图像中提取生存/寿命曲线，其准确性可媲美昂贵的基于智能体的方法而成本仅为其约千分之一，提取曲线与真实数据的平均偏差约为图面积的2%。

    

    科学建立在早期研究的结果之上。在衰老研究中这却很困难：绝大多数生存曲线图格式千差万别，且从未被提取过，因此过去的寿命结果只有部分为人所知，只是一种模糊的印象，无法进行汇总或重新分析。我们提出了一种方法，只需向低成本视觉-语言模型发送一个提示词，即可读取一幅图中的所有生存曲线。每幅图被读取两次，保留更贴近原图的读取结果，并通过自动检查将存疑的图像标记出来以供人工复核。在合成的Kaplan-Meier图上，其准确性与近期一种基于智能体（agent）的方法相当，而成本仅约为其千分之一。在小鼠、田鼠、果蝇和蠕虫的已发表寿命图上，与存档的个体数据相比，提取出的曲线与真实值的平均偏差约为图面积的2%。在1961年至2021年间发表的哺乳动物衰老文献的一个随机样本中，（摘要在此处截断）

    arXiv:2611.35839v1 Announce Type: cross  Abstract: Science builds on the results of earlier studies. In aging research this is hard: the vast majority of survival plots come in widely varying formats and were never extracted, so past lifespan results are known only in part, as a vague impression, and cannot be pooled or re-analysed. We present a method that reads all survival curves of a figure with a single prompt to a low-cost vision-language model. Each figure is read twice, the reading that lies closer to the figure is kept, and an automatic check flags doubtful figures for manual review. On synthetic Kaplan-Meier plots, its accuracy matched that of a recent agent-based method at about a thousandth of its cost. On published lifespan figures of mice, voles, flies and worms, compared with deposited individual data, the extracted curves deviated from the truth by about 2% of the plot area on average. On a random sample of the mammalian aging literature published between 1961 and 2021,
    
[^136]: CulSTAR：通过动态文化记忆与阶段感知强化缓解文化漂移

    CulSTAR: Mitigating Cultural Drift through Dynamic Cultural Memory and Stage-Aware Reinforcement

    [https://arxiv.org/abs/2611.35818](https://arxiv.org/abs/2611.35818)

    提出CulSTAR框架，通过动态文化记忆与阶段感知强化学习相结合来缓解大语言模型多轮交互中的文化漂移现象，在多语言基准上显著提升了文化约束维持率并降低了矛盾率。

    

    大语言模型（LLMs）在多轮交互中可能削弱或违背先前确立的文化约束，我们将这种现象称为文化漂移（cultural drift）。我们提出了CulSTAR，它将动态文化记忆与阶段感知强化学习相结合，以监督记忆更新、证据获取、反思和修订。我们还介绍了CultureConverse-Long，一个包含长达20轮对话的多语言基准，以及基于锚点的约束维持与违反评估方法。尽管仅在带有参考记忆的短对话上进行训练，CulSTAR在英语和母语交互中，相较基础模型在三个LLM骨干上均提升了响应质量和文化一致性。在锚点维持方面提升达26.4个百分点，在五个可用轮次中的存活率提升达31.2个百分点，同时矛盾率更低。

    arXiv:2611.35818v1 Announce Type: cross  Abstract: Large language models (LLMs) may weaken or contradict previously established cultural constraints during multi-turn interactions, a phenomenon we call cultural drift. We introduce CulSTAR, which combines Dynamic Cultural Memory with stage-aware reinforcement learning to supervise memory updates, evidence acquisition, reflection, and revision. We also introduce CultureConverse-Long, a multilingual benchmark with conversations of up to 20 turns, and an anchor-based evaluation of constraint maintenance and violation. Despite training only on short conversations with reference memory, CulSTAR improves response quality and cultural consistency over base models across three LLM backbones in English and native-language interactions. Gains reach 26.4 percentage points in anchor maintenance and 31.2 percentage points in survival through five applicable turns, with lower contradiction rates.
    
[^137]: 在客户聊天机器人中检测流失意图：类型化决策模型与语言模型及训练分类器的比较

    Detecting Churn Intent in Customer Chatbots: Typed Decision Models Compared with Language Models and Trained Classifiers

    [https://arxiv.org/abs/2611.35810](https://arxiv.org/abs/2611.35810)

    该论文系统评估了16个类型化决策模型在检测客户聊天机器人流失意图任务上的表现，并与七个提示式语言模型和两个训练分类器进行了基准对比。

    

    客户常常会向公司的聊天机器人表达他们打算离开（流失）的意图。要对此类消息采取行动，聊天机器人必须识别出这一意图，并决定是自动回应，还是将对话转接给人工客服。这需要一个正确的标签、一个可信的置信度分数，以及一个快速且低成本的回答。类型化决策模型是一类专为此类决策设计的新型模型：它们针对文本回答一个固定的问题，并为每个候选答案给出概率，其供应商宣称这类模型具有低延迟、低价格和良好校准的概率。我们在 OpenRouter 上评估了所有接受我们请求的供应商的旗舰类型化决策模型（共 16 个），并将其与七个通过提示驱动的语言模型以及两个在标注消息上训练的分类器进行比较。数据来自公开流失语料库中的英文聊天机器人消息。在该语料库中，同一条消息对某一服务提供商可能意味着流失，但对另一提供商则不然：一个客户……

    arXiv:2611.35810v1 Announce Type: new  Abstract: Customers often tell a company's chatbot that they intend to leave. To act on such a message, the chatbot has to recognise the intention and decide whether to respond automatically or to escalate the conversation to a member of staff. This needs a correct label, a confidence score that can be trusted, and an answer that is fast and cheap. Typed decision models are a new class of models for such decisions. They answer a fixed question about a text with a probability for each answer, and their vendors advertise low latency, low prices and calibrated probabilities. We evaluate the flagship typed decision model of every vendor on OpenRouter that accepted our requests, 16 models in total, against seven prompted language models and two classifiers trained on labelled messages. The data are English chatbot messages from a public churn corpus. In this corpus, the same message can signal churn for one provider but not for another: a customer who 
    
[^138]: EvoKIE：一种面向文档关键信息抽取的协同进化框架

    EvoKIE: A Co-Evolutionary Framework for Document Key Information Extraction

    [https://arxiv.org/abs/2611.35795](https://arxiv.org/abs/2611.35795)

    EvoKIE提出了一种协同进化框架，通过利用路由与抽取的失败反馈联合优化文档分组、路由器和分组专属抽取程序，从而提升企业级文档关键信息抽取的准确性与可扩展性。

    

    企业级规模的文档关键信息抽取（KIE）需要在多样化版式下实现准确且可扩展的处理。许多现有方法通过按版式对文档进行分组并复用针对各组定制的抽取程序，以在适应这种多样性的同时实现高效抽取。然而，预先定义的分组标准可能无法同时支持可靠的路由和程序复用，从而限制了抽取的准确性。我们提出了EvoKIE，一种协同进化的KIE框架，能够联合优化文档分组、路由器和抽取程序。首先，该框架利用路由和抽取中的失败信息来细化分组边界，使文档分组能够根据路由器和抽取程序的性能表现进行自适应调整。其次，一种智能体式模块优化机制在文档分组演化的过程中对路由器进行优化，并合成针对各组的专属抽取程序。这种协同进化使文档分组与路由器和抽取程序相互对齐，从而提升整体抽取性能。

    arXiv:2611.35795v1 Announce Type: cross  Abstract: Document key information extraction (KIE) at enterprise scale demands accurate and scalable processing across diverse layouts. Many existing methods group documents by layout and reuse group-specific extraction programs to accommodate this diversity while enabling efficient extraction. However, predefined grouping criteria may not support both reliable routing and program reuse, limiting extraction accuracy. We propose EvoKIE, a co-evolutionary KIE framework that jointly refines document grouping, the router, and extraction programs. First, the framework uses routing and extraction failures to refine group boundaries, allowing document grouping to adapt to the performance of the router and extraction programs. Second, an agentic module optimization mechanism refines the router and synthesizes group-specific extraction programs as document grouping evolves. This co-evolution aligns document grouping with the router and extraction progra
    
[^139]: AI智能体不确定性量化的贝叶斯证据融合

    Bayesian Evidence Fusion for Uncertainty Quantification of AI Agents

    [https://arxiv.org/abs/2611.35777](https://arxiv.org/abs/2611.35777)

    该论文提出将AI智能体的不确定性量化建模为对最终任务正确性的贝叶斯信念追踪，通过贝叶斯更新融合LLM生成层面的不确定性与工具调用结果，且无需修改智能体框架或LLM即可事后低成本应用。

    

    AI智能体通过一系列多样化的动作来完成任务：大语言模型（LLM）生成、工具调用和修订。现有的不确定性量化（UQ）技术通常仅评估单个LLM生成的可靠性，如何在一个智能体轨迹内聚合和传播不同类型动作的不确定性仍是悬而未决的问题。我们将LLM智能体的不确定性量化表述为对最终任务正确性的贝叶斯信念跟踪，通过贝叶斯更新将生成层面的不确定性与工具执行结果进行整合。我们的框架无需对智能体框架或LLM做任何修改，可以事后应用且无需额外的智能体执行，因此引入的开销几乎可以忽略不计。我们在五个LLM、八个智能体框架和十五个涵盖编码、检索及交互式任务的智能体环境中进行了广泛评估。基础的贝叶斯融合方法在编码和（相关任务上取得了最高的平均结果排名分数）……

    arXiv:2611.35777v1 Announce Type: new  Abstract: AI agents complete tasks through sequences of diverse actions: large language model (LLM) generations, tool calls, and revisions. Existing uncertainty quantification (UQ) techniques typically assess the reliability of individual LLM generations, leaving open how to aggregate and propagate uncertainty across different types of actions within an agent trajectory. We formulate UQ for LLM agents as Bayesian belief tracking over final task correctness, integrating generation-level uncertainty with tool outcomes through Bayesian updates. Our framework requires no changes to the agentic harness or LLM, and can be applied post hoc without additional agent executions, thus introducing negligible latency. We conduct an extensive evaluation across five LLMs, eight agent harnesses, and 15 agentic environments spanning coding, retrieval, and interactive tasks. The basic Bayesian fusion achieves the highest average outcome-ranking scores on coding and
    
[^140]: 基于单次反馈部署经验的智能体学习

    Agent Learning from Single-Feedback Deployment Experience

    [https://arxiv.org/abs/2611.35765](https://arxiv.org/abs/2611.35765)

    本文提出DEAL可执行测试平台，研究如何让部署后的LLM智能体从单次反馈的部署经验中进行基于参数的持续学习，并发现单次rollout强化学习面临探索瓶颈问题。

    

    arXiv:2611.35765v1 公告类型： cross 摘要：LLM智能体的成功引起了人们越来越多的兴趣，即部署小型、自托管的模型来作为用户日常工作中的助手。部署之后，用户希望这些助手能够在工作中不断改进。然而在实践中，任务是按顺序到来的，用户不可能对同一任务的不同尝试进行反复评估。一种常见的做法是在保持模型参数不变的情况下，调整智能体框架中的记忆或技能。基于参数的学习则提供了另一个有前景的方向，然而如何从这种单次反馈的部署经验中有效训练模型仍然缺乏充分研究。在本文中，我们研究了这一问题，并提出了DEAL，一个包含通用工作空间辅助与AI研究领域相关任务流的可执行测试平台。利用DEAL，我们发现单次rollout强化学习存在探索瓶颈，即一条被评估的轨迹可能使更好的……（原文摘要在此处被截断）

    arXiv:2611.35765v1 Announce Type: cross  Abstract: The success of LLM agents has attracted growing interest in deploying small-size, self-hosted models to serve as user assistants for everyday work. After deployment, users would like these assistants to improve as they work. In practice, however, tasks arrive sequentially, and users cannot be expected to repeatedly evaluate different attempts at the same task. A common approach is to adapt memories or skills in the agent harness while keeping model parameters fixed. Parameter-based learning provides another promising direction, yet how to effectively train models from such single-feedback deployment experience remains under-explored. In this paper, we study this problem and introduce DEAL, an executable testbed with related task streams in general workspace assistance and AI research. Using DEAL, we find that single-rollout reinforcement learning suffers from an exploration bottleneck, where one evaluated trajectory may leave better be
    
[^141]: 弃答并非拒答，但它会影响大语言模型的安全性

    Abstention is not Refusal, But It Affects Safety of Large Language Models

    [https://arxiv.org/abs/2611.35741](https://arxiv.org/abs/2611.35741)

    该研究首次揭示大语言模型中认知性弃答与安全拒答在激活空间中共享一个可通过奇异值分解提取的主要方向，二者仅部分对齐，但沿弃答方向的反向引导会显著抑制弃答并降低模型对有害提示的拒绝率，从而影响模型的安全性。

    

    大语言模型（LLM）拒绝回答请求的原因可能有两种：要么回答会不安全（安全拒答），要么其无法可靠地回答该问题（认知性弃答）。然而，不同形式的“不可回答性”是否共享激活空间中的同一方向，以及该方向是否会影响安全拒答，目前仍不清楚。我们从三个数据集中提取了针对各基准的不可回答性方向，并使用奇异值分解（SVD）分离出它们的主要共享成分。在三个模型家族上，沿该方向进行激活引导可使提取基准上判定为认知性弃答的比率提升至0.78–1.00，在留出的TRIVIAQA数据集上达到0.88–0.93；而反向引导则能显著抑制弃答行为。研究发现，共享的弃答方向与安全拒答方向仅部分对齐，且二者会引发不同的回复框架。尽管如此，沿弃答方向的反向引导会提高模型对有害提示的不拒绝率……

    arXiv:2611.35741v1 Announce Type: cross  Abstract: Large language models (LLMs) may decline a request because either answering would be unsafe (safety refusal) or they cannot answer it reliably (epistemic abstention). However, it remains unclear whether different forms of unanswerability share a common activation-space direction and whether this direction affects safety refusal. We extract benchmark-specific unanswerability directions from three datasets and use singular value decomposition to isolate their leading shared component. Across three model families, steering along this direction raises the judged epistemic-abstention rate to 0.78-1.00 on the extraction benchmarks and 0.88-0.93 on held-out TRIVIAQA. Reverse steering substantially suppresses abstention. The shared abstention direction and the safety-refusal direction are only partially aligned and elicit distinct response frames. Nevertheless, reverse steering along the abstention direction raises non-refusal on harmful promp
    
[^142]: 面向服务政策咨询的联邦式智能体检索增强生成

    Federated Agentic RAG for Service Policy Consultation

    [https://arxiv.org/abs/2611.35738](https://arxiv.org/abs/2611.35738)

    提出FARAG联邦式智能体检索增强生成框架，将政策咨询分解为领域选择、类型化证据构建、受控属性披露和带引用答案生成四个环节，在受限上下文共享下实现隐私保护的服务政策咨询。

    

    政策咨询是基于对话状态、检索到的政策证据和用户属性的条件生成任务。在集中式智能体检索增强生成中，同一推理上下文往往同时被用于领域路由、证据抽取、查询历史使用、用户属性披露和答案生成。这将具有不同角色和风险的输入耦合在一起，也使得每轮对话都要处理问题可能并不需要的其他领域证据。我们提出了FARAG，一个在受限上下文共享条件下用于服务政策咨询的联邦式智能体检索增强生成框架。FARAG将每一轮对话分解为领域选择、基于历史的类型化证据构建、受控属性披露以及带引用的答案生成。每个领域智能体仅从自己的政策语料库中检索并返回结构化证据。用户侧的画像智能体将用户属性保留在本地，仅披露证据所需的属性。

    arXiv:2611.35738v1 Announce Type: cross  Abstract: Policy consultation is conditional generation over a dialogue state, retrieved policy evidence, and user attributes. In centralized agentic Retrieval-Augmented Generation (RAG), the same inference context is often used for domain routing, evidence extraction, query-history use, user-attribute release, and answer synthesis. This couples inputs with different roles and risks. It also makes each turn process evidence from domains that the question may not need. We propose FARAG, a Federated Agentic RAG framework for service policy consultation under constrained context sharing. FARAG decomposes each turn into domain selection, history-aware typed evidence construction, controlled attribute release, and cited answer synthesis. Each domain agent retrieves only from its own policy corpus and returns structured evidence. The user-side persona agent keeps user attributes local and releases only attributes required by the evidence. Across close
    
[^143]: 循环Transformer：递归计算何时划算？

    Looped Transformers: When Does Recurrence Pay Off?

    [https://arxiv.org/abs/2611.35712](https://arxiv.org/abs/2611.35712)

    本文从架构、训练和推理三个设计维度对循环Transformer进行了统一分析，综合理论与实证证据阐明了在何种资源约束和评估条件下递归计算能带来模型质量或计算效率的提升。

    

    循环Transformer通过将共享的层或模块反复应用于不断演化的隐层表示，使计算得以加深而无需按比例增加模型规模，并且在某些架构中还能支持灵活的推理深度。尽管人们对循环Transformer的兴趣日益增长，但由于设计选择和评估设置的多样性，理解递归计算何时能够提升模型质量或计算效率仍然具有挑战性。本文从三个互补的设计维度——架构、训练和推理——对用于语言建模和NLP的循环Transformer进行了统一分析。除了对现有方法进行梳理之外，我们还综合了理论与实证证据，以识别共同的规律、刻画权衡关系，并考察递归计算在何种条件下是有益的。我们的分析强调，参数共享带来的收益取决于资源约束和评估……

    arXiv:2611.35712v1 Announce Type: cross  Abstract: Looped Transformers repeatedly apply shared layers or blocks to evolving hidden representations, enabling deeper computation without a proportional increase in model size and, in some architectures, flexible inference depths. Despite growing interest in looped Transformers, understanding when recurrent computation improves model quality or computational efficiency remains challenging due to the diversity of design choices and evaluation settings. In this paper, we present a unified analysis of looped Transformers for language modeling and NLP along three complementary design axes: architecture, training, and inference. Beyond organizing existing approaches, we synthesize theoretical and empirical evidence to identify common patterns, characterize trade-offs, and examine the conditions under which recurrent computation is beneficial. Our analysis highlights that the benefits of parameter sharing depend on resource constraints and evalua
    
[^144]: AI作者身份的问题：文学理论视角

    The question of AI authorship: Literary-theoretical perspectives

    [https://arxiv.org/abs/2611.35708](https://arxiv.org/abs/2611.35708)

    本文从文学理论视角探讨将AI概念化为文学作者的问题，通过重新审视20世纪以来的作者身份、文本性与阐释理论，为AI生成文本的解读提供思想史基础。

    

    在本文中，我们聚焦于将人工智能（AI）概念化为文学作者的问题。尽管这一问题在其他学科中已得到讨论，但在文学研究领域，其概念性问题仍相对未被充分探索。在一个挑战人类中心霸主地位的时代，我们应如何将AI定位为作者？通过文学方法探讨生成式AI，可能带来哪些可能性或不可能性？我们的探讨涉及一系列关于作者身份、文本与文本性、读者身份及阐释的理论框架。我们重新审视了二十世纪上半叶和下半叶的批判性观点以及文学理论中较新的转向，以反思计算机生成的文本及随之而来的阐释方法。通过这一过程，我们将作者身份的重新思考置于一种思想史脉络之中，而AI研究仍可从这一思想史中汲取养分。

    arXiv:2611.35708v1 Announce Type: cross  Abstract: In this article, we focus on the conceptualization of Artificial Intelligence (AI) as a literary author. Although it has received consideration in other disciplines, the conceptual issues remain comparatively underexplored in literary studies. In an era that challenges the hegemony of the human, how should we posit AI as author? What possibilities, or impossibilities, could be offered by way of literary approaches to generative AI? Our exploration engages with an array of theoretical frameworks on authorship, text and textuality, readership, and interpretation. We revisit critical perspectives from the first and second halves of the twentieth century as well as more contemporary turns in literary theory to reflect on computer-generated text and ensuing interpretive methods. In doing so, we place the rethinking of authorship within a history of thought from which AI scholarship can still learn.
    
[^145]: 论自然语言处理与人工智能在智能辅导系统中的应用

    On Applications of Natural Language Processing and Artificial Intelligence in Intelligent Tutoring Systems

    [https://arxiv.org/abs/2611.35679](https://arxiv.org/abs/2611.35679)

    本论文研究了自然语言处理与人工智能在智能辅导系统中的应用，通过五个研究方向（包括多智能体协作生成数学题目、深度知识追踪学生建模等）探讨这些技术在干预生成与学生建模中的有效性、局限性及与辅导功能的结合方式。

    

    智能辅导系统通过估计学生理解了什么、选择学生接下来应该学习的内容，以及提供支持学习的干预措施来实现自适应教学。自然语言处理和人工智能为改进这一循环提供了新的途径，因为辅导系统是围绕语言和教育要素构建的：题目、提示、解释、标准、知识组件和学生历史记录。本论文研究这些技术在哪些方面能发挥作用，在哪些方面会失效，以及它们应该如何与特定的辅导功能相结合。本论文考察了干预生成和学生建模两个方面的五个研究方向。首先，论文表明结构化的多智能体协作可以提升自动生成的数学题目的教学质量。其次，论文分析了深度知识追踪技术，并论证了模型所学到的关系可以更好地被解释……（原文摘要在此处截断）

    arXiv:2611.35679v1 Announce Type: new  Abstract: Intelligent tutoring systems adapt instruction by estimating what a student understands, selecting what the student should encounter next, and delivering interventions that support learning. Natural language processing and artificial intelligence offer new ways to improve this loop because tutoring systems are built around linguistic and educational artifacts: questions, hints, explanations, standards, knowledge components, and student histories. This dissertation studies where those techniques help, where they fail, and how they should be connected to specific tutoring functions. The dissertation examines five research directions across intervention generation and student modeling. First, it shows that structured multi-agent collaboration can improve the pedagogical quality of automatically generated mathematics questions. Second, it analyzes Deep Knowledge Tracing and argues that the relations learned by the model are better interprete
    
[^146]: LegalScope：测量大语言模型法律推理中从考试到案例的迁移能力

    LegalScope: Measuring Exam-to-Case Transfer in LLM Legal Reasoning

    [https://arxiv.org/abs/2611.35671](https://arxiv.org/abs/2611.35671)

    该研究提出双轨基准LegalScope，发现法律考试成绩与真实案例分析表现相关但不能完全预测，且自动评估在真实案例分析上可靠性不足，凸显了基于专家的案例评估需求。

    

    公开的法律考试被广泛用于评估大语言模型的法律推理能力，然而考试成绩是否反映了模型对真实案例事实进行推理的能力仍不清楚。我们提出了LegalScope，这是一个双轨基准，将861道法律考试题与276个经律师审核、源自脱敏中国裁判文书的争议焦点立场提示进行配对。LegalScope在参考答案评分和基于案例的评分标准评分两种方式下评估模型，从而能够直接分析从考试到案例的迁移能力。在28个模型组的实验中，公开考试成绩与真实案例成绩相关（皮尔逊相关系数 r = 0.817），但并不能完全预测后者；在自动评估和律师评估下，引用相关性的平均得分均低于论证有效性得分。我们进一步表明，自动评估在考试答案上与人工审核高度一致，但在真实案例法律分析上的可靠性较低，这凸显了基于专家的案例评估的必要性。

    arXiv:2611.35671v1 Announce Type: new  Abstract: Public legal exams are widely used to evaluate legal reasoning in large language models, yet it remains unclear whether exam performance reflects the ability to reason over real-case facts. We introduce LegalScope, a dual-track benchmark that pairs 861 legal-exam questions with 276 lawyer-reviewed issue-stance prompts derived from de-identified Chinese judgments. LegalScope evaluates models under both reference-answer scoring and case-based rubric scoring, enabling direct analysis of exam-to-case transfer. Across 28 model groups, public-exam scores correlate with real-case scores (Pearson r = 0.817) but do not fully predict them; citation relevance receives lower mean scores than argument validity under both automatic and lawyer evaluation. We further show that automated evaluation aligns strongly with human review on exam answers but less reliably on real-case legal analysis, highlighting the need for expert-grounded case evaluation.
    
[^147]: 行为特质作为自蒸馏推理的特权监督

    Behavioral Traits as Privileged Supervision for Self-Distilled Reasoning

    [https://arxiv.org/abs/2611.35669](https://arxiv.org/abs/2611.35669)

    该论文提出特质引导的在线策略自蒸馏方法τ-OPSD，将真实性等行为特质转化为推理的特权监督，通过特质条件化的自我教师在学生生成的轨迹上提供密集的token级指导，使学生学会有依据的推理、不确定性检查和自我纠正，且推理时无需保留特质指令。

    

    行为特质通常被作为大语言模型的对齐目标来研究。这些通用倾向同时也塑造着模型进行推理和解决问题的方式，这促使人们将其用作可复用的教学原则。我们提出了特质引导的在线策略自蒸馏（τ-OPSD），将行为特质转化为推理的特权监督。一个由特质条件化的自我教师模型在学生模型生成的轨迹上提供密集的token级指导，使学生模型能够从这些品质中学习，而无需在推理时保留特质指令。我们以真实性（truthfulness）为例实例化了该框架，鼓励有依据的推理、不确定性检查和自我纠正。为了自适应地调整这种指导，τ-OPSD使用困难样本学习为预算耗尽的轨迹提供局部进展指令，并使用结果感知的立场门，根据监督与结果的一致性来强化、抑制或排除相应的监督信号。

    arXiv:2611.35669v1 Announce Type: cross  Abstract: Behavioral traits are commonly studied as alignment targets for large language models. These general dispositions also shape how models approach reasoning and problem solving, motivating their use as reusable teaching principles. We propose trait-guided on-policy self-distillation ($\tau$-OPSD), which converts behavioral traits into privileged supervision for reasoning. A trait-conditioned self-teacher provides dense token-level guidance on student-generated trajectories, enabling the student to learn from these qualities without retaining trait instructions at inference. We instantiate the framework with truthfulness, encouraging justified inference, uncertainty checking, and self-correction. To adapt this guidance, $\tau$-OPSD uses hard-sample learning to provide local-progress instructions for budget-exhausted trajectories and an outcome-aware stance gate to reinforce, suppress, or exclude supervision according to its consistency wi
    
[^148]: 在无支持语言中的声调生成：使用NLLB-200评估英语到林布姆语（Limbum）的翻译

    Tone Generation in an Unsupported Language: Evaluating English-to-Limbum Translation with NLLB-200

    [https://arxiv.org/abs/2611.35646](https://arxiv.org/abs/2611.35646)

    该研究通过在约7,000个英语-林布姆语句子对上微调NLLB-200，证明预训练翻译模型能够为预训练中从未见过的语言学习生成声调标记——对固定声调模式的词正确率达98.5%，但对声调随语境变化的“有争议”词汇正确率降至88.1%。

    

    许多非洲语言使用变音符号来书写声调，因此一个错误的标记可能会改变一个词的意思，而句子读起来仍然流畅。我们探讨预训练翻译模型能否学会在其预训练期间从未见过的语言中书写声调，方法是在约7,000个英语-林布姆语（Limbum，喀麦隆的一种草原班图语言）句子对上微调NLLB-200。我们首先发现，大部分语料库存储在一种遗留的字体编码中，该编码将元音字母和声调符号伪装成法语带重音字符；我们对其进行了转换和验证。在转换后的文本中，41%的词带有声调标记，35%的连续词汇是“有争议的”：同一个词根据上下文会以不同的声调标记出现。当模型正确翻译一个词时，对于具有固定声调模式的词，它能正确标记声调的比例达98.5%，但对于有争议的词，这一比例仅为88.1%。整体翻译质量适中（chrF++ 44.3）……

    arXiv:2611.35646v1 Announce Type: cross  Abstract: Many African languages write tone with diacritics, so a single wrong mark can change a word's meaning while the sentence still reads fluently. We ask whether a pretrained translation model can learn to write tone in a language it never saw during pretraining, by fine-tuning NLLB-200 on about 7,000 English-Limbum sentence pairs (Limbum is a Grassfields Bantu language of Cameroon). We first find that most of the corpus is stored in a legacy font encoding that disguises vowel letters and tone marks as French accented characters; we convert and verify it. In the converted text, 41% of words carry a tone mark and 35% of running words are contested: the same word appears with different tone marks depending on context. When the model translates a word correctly, it marks tone correctly 98.5% of the time for words with a fixed tone pattern, but only 88.1% of the time for contested words. Overall translation quality is modest (chrF++ 44.3), so 
    
[^149]: EvoMoSkill：为LLM智能体演化混合技能

    EvoMoSkill: Evolving a Mixture-of-Skills for LLM Agents

    [https://arxiv.org/abs/2611.35621](https://arxiv.org/abs/2611.35621)

    提出EvoMoSkill框架，借鉴混合专家思想，通过信用分配梯度下降联合优化共享技能、专家技能与路由器，使LLM智能体的技能能够自主演化并避免任务间的相互干扰。

    

    使智能体技能能够自主精炼可复用知识，是让大语言模型（LLM）智能体适应现实世界应用的核心挑战。近期的工作将技能视为可训练的外部参数，遵循深度学习的迭代优化范式。然而，这些方法通常对所有任务优化单一技能，因此有利于某一任务组的修订可能会破坏其他任务的表现。技能库虽能限制这种干扰，但会在技能创建、任务路由、失败归因和评估等方面带来诸多问题。我们提出了EvoMoSkill，一个混合技能框架，它联合优化共享技能、专家技能和路由器。每个优化步骤通过信用分配梯度下降分五个阶段进行：（1）前向执行与信用分配将执行失败归因于技能文本或路由器范围；（2）文本与路由梯度下降编辑技能、创建专家，并重新……（原文摘要到此截断）

    arXiv:2611.35621v1 Announce Type: new  Abstract: Enabling agent skills to autonomously refine reusable knowledge is a central challenge in adapting large language model (LLM) agents to real-world applications. Recent work treats skills as trainable external parameters, following the iterative optimization paradigm of deep learning. However, these methods typically optimize a single skill across tasks, so revisions that benefit one task group can disrupt others. A skill library can limit this interference, but raises questions across skill creation, task routing, failure attribution, and evaluation. We introduce EvoMoSkill, a mixture-of-skills framework that jointly optimizes a share skill, expert skills, and a router. Each optimization step applies Credit-Assigned Gradient Descent (CreAGD) in five stages: (1) Forward execution and credit assignment attributes execution failures to skill text or router scope; (2) Textual and routing gradient descent edits skills, creates experts, and re
    
[^150]: 大语言模型会说用户的语言吗？多语言大模型中的个性化语言选择研究

    Do LLMs Speak the User's Language? A Study of Personalized Language Selection in Multilingual LLMs

    [https://arxiv.org/abs/2611.35594](https://arxiv.org/abs/2611.35594)

    该论文首次系统研究了多语言大模型如何根据用户语言背景个性化选择回复语言的问题，提出了PULSE评测基准和由监督学习与用户感知强化学习组成的两阶段对齐方法，有效解决了模型回复语言不适合用户的问题。

    

    大语言模型日益与多语言用户进行交互，然而其回复语言的个性化问题仍然被忽视。我们首次系统性地研究了用户感知的回复语言生成：根据从用户先前交互中推断出的语言背景来定制回复语言。为此，我们引入了PULSE基准，其中包含语码转换的对话历史、查询以及基于用户条件的参考回复，并配有基于语言学的自动评估方法。实验表明，大语言模型往往受查询中的表面线索驱动，经常以不适合用户的形式进行回复。为缓解这一挑战，我们提出了一个两阶段对齐流水线，包括基于对话中提取的用户线索进行监督学习grounding，以及采用用户感知奖励的强化学习后训练。我们的数据集和代码已发布于https://github.com/LaMI-Labs/PULSE。

    arXiv:2611.35594v1 Announce Type: new  Abstract: Large Language Models increasingly interact with multilingual users, yet personalization of LLMs' response-languages remains overlooked. We present the first systematic study of user-aware response-language generation: customizing response-languages to users' linguistic background inferred from prior interactions. To this end, we introduce PULSE, a benchmark of code-switched dialogue histories, queries, and user-conditioned reference responses, with linguistically grounded automated evaluation. Experiments reveal that LLMs are driven by surface cues in the query, often responding in a user-inappropriate form. To mitigate this challenge, we propose a two-stage alignment pipeline, comprised of supervised grounding on dialogue-derived user cues and reinforcement-learning post-training with user-aware rewards. Our dataset and code are released at https://github.com/LaMI-Labs/PULSE.
    
[^151]: 面向大语言模型的闭式Fisher信息引导压缩率分配

    Closed-Form Fisher-Guided Compression-Rate Allocation for Large Language Models

    [https://arxiv.org/abs/2611.35589](https://arxiv.org/abs/2611.35589)

    本文提出基于经验Fisher信息的两种闭式压缩率分配方法（DIFW_Fair与DTFMW），仅需一次反向传播即可计算，在理论上接近最优，并在LLaMA-2/3的多种压缩场景下达到或超越统一分配及现有启发式分配方法的效果。

    

    大多数现有的压缩方法默认对所有层采用统一的压缩率，忽略了大模型中层重要性的高度异质性。与此同时，当前的分配算法分为两类：廉价但缺乏理论依据的启发式方法，以及有理论依据但计算代价高昂的优化方法。因此，目前尚无一种方法既能低成本计算，又能在数学上与任务损失建立关联。本文提出了基于经验Fisher信息的闭式压缩率分配方法：包括一个平滑公平规则和一个背包问题形式化方法，仅需一次反向传播即可完成计算，并且在任务损失的二阶近似下可证明接近最优。将该方法应用于LLaMA-2和LLaMA-3上的低秩（基于SVD）、稀疏化及量化压缩器之上，在相同压缩率下，所提出的分配方法在除一个设置外的所有设置中均达到或超越了统一分配、搜索式分配（Bolaco）以及梯度成比例分配（FLRC）的效果。

    arXiv:2611.35589v1 Announce Type: new  Abstract: Most existing compression methods default to a uniform compression rate across all layers, ignoring the strong heterogeneity of layer importance in large models. Meanwhile, current allocation algorithms are divided into cheap-but-unjustified heuristics and principled-but-costly optimization methods. Thus, no method is both cheap to compute and mathematically tied to the task loss. In this paper, we propose closed-form compression-rate allocation grounded in the empirical Fisher information: a smooth fair rule (DIFW_Fair) and a knapsack formulation (DTFMW), computed from a single backward pass and provably near-optimal under a second-order approximation of the task loss. Applied on top of low-rank (SVD-based), sparsity, and quantization compressors on LLaMA-2 and LLaMA-3, the proposed allocation matches or beats uniform, searched (Bolaco), and gradient-proportional (FLRC) allocation at the same compression rate in all but one setting. Mos
    
[^152]: 交互式提示助手：面向智能体软件开发的即时需求澄清

    Interactive Prompting Assistant: Just-in-Time Requirement Clarification for Agentic Software Development

    [https://arxiv.org/abs/2611.35585](https://arxiv.org/abs/2611.35585)

    该论文提出了交互式提示助手（IPA），通过轻量级控制器逐词元监测提示词并判断何时调用大模型，在开发者撰写提示词的过程中即时提出需求澄清问题，从而提升基于LLM的智能体软件开发效果。

    

    随着基于大语言模型（LLM）的软件智能体日益根据自然语言需求自动生成代码，开发者不仅需要在编写代码方面获得帮助，还需要在撰写用于说明代码应实现功能的提示词方面获得帮助。我们提出了交互式提示助手，这是一个类似IDE的助手，能够在开发者仍在撰写问题描述时就提供即时的需求澄清。IPA持续观察不断演变的提示词，并在潜在的遗漏或不一致变得足够明显时，选择性地提出澄清问题。为了在不逐词元调用昂贵推理模型的情况下提供及时帮助，IPA将“何时验证”与“验证什么”分离开来：一个轻量级的交互控制器逐词元处理提示词，并学会对正在浮现的问题进行等待、跟踪或验证；只有当确有必要验证时，才会调用更大的推理模型来判断某个问题是否真实存在。

    arXiv:2611.35585v1 Announce Type: cross  Abstract: As LLM-based software agents increasingly generate code from natural-language requirements, developers need assistance not only in writing code, but also in writing the prompts that specify what the code should do. We introduce the Interactive Prompting Assistant (IPA), an IDE-like assistant that provides just-in-time requirement clarification while a developer is still composing a problem description. IPA continuously observes the evolving prompt and selectively surfaces clarification questions when potential omissions or inconsistencies become sufficiently evident. To provide timely assistance without invoking an expensive reasoning model at every token, IPA separates when to verify from what to ask. A lightweight interaction controller processes the prompt token by token and learns to Wait, Track, or Verify an emerging concern; a larger reasoning model is invoked only when verification is warranted to determine whether an issue is g
    
[^153]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^154]: SpecZip：基于压缩隐状态缓存的高效投机解码草稿模型训练

    SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches

    [https://arxiv.org/abs/2611.35534](https://arxiv.org/abs/2611.35534)

    SpecZip 针对投机解码草稿模型的离线训练，发现隐状态缓存既是待压缩数据又是训练数据这一特性，通过按主成分方差分配比特位的方式压缩缓存，从而在大幅降低 34-55 TB 存储需求的同时保持草稿模型的接受长度。

    

    近期的投机解码草稿模型（如 EAGLE-3 和 DFlash）从目标模型的隐状态中学习。离线训练只需一次性计算并缓存这些隐状态，因此相比在每个步骤都重新计算隐状态的在线训练，可节省 2-3 倍的 GPU 时间。然而，对于标准训练语料库而言，BF16 格式的缓存占用 34-55 TB 的空间，无法容纳在 8-GPU 节点的本地磁盘上。虽然可以借助为 KV 缓存开发的方法来压缩该缓存，但那些在各维度间平均分配比特数的量化器会显著缩短草稿模型的接受长度。我们将这一性能损失归因于该缓存的两个特性。第一，与 KV 缓存类似，目标隐状态 99% 的方差集中在 32% 的主成分中，因此压缩必须按方差来分配比特数。第二，与 KV 缓存不同，该缓存本身就是训练数据：草稿模型在没有低方差成分的情况下学习，但却接收到完整的……（原文摘要在此处截断）

    arXiv:2611.35534v1 Announce Type: cross  Abstract: Recent speculative-decoding drafters such as EAGLE-3 and DFlash learn from the hidden states of the target model. Offline training computes and caches these hidden states once, and therefore needs 2-3x less GPU time than online training, which recomputes the hidden states at every step. For a standard training corpus, however, the BF16 cache takes 34-55 TB and does not fit on the local disk of an 8-GPU node. The cache can be compressed with methods developed for KV caches, but quantizers that spread bits equally across dimensions substantially shorten the acceptance length of the drafter. We trace this loss to two properties of the cache. First, as in a KV cache, 99% of the variance of target hidden states lies in 32% of the principal components, and compression must therefore allocate bits by variance. Second, unlike a KV cache, the cache is training data: the drafter learns without the low-variance components but receives the full hi
    
[^155]: 普适缩放定律

    Universal scaling law

    [https://arxiv.org/abs/2611.35517](https://arxiv.org/abs/2611.35517)

    提出了一种跨大语言模型和多模态语言模型的普适缩放定律，可精确刻画损失、评估指标和参数范数在任意时间与任意规模下的连续训练轨迹。

    

    缩放定律是基础模型训练的基石，然而标准的缩放定律主要局限于在训练终止检查点处评估交叉熵损失，这使得一般观测量在训练过程中的连续动态特性长期未被充分探索。在这项工作中，我们建立了适用于大型语言模型（LLM）和多模态语言模型（MMLM）的普适缩放定律，能够精确刻画损失、评估指标和参数范数的任意时间-任意规模轨迹。为建立这一统一框架，我们整合了三大关键支柱：传统的端点缩放定律、凸优化理论以及增强的坍缩变换。我们在多种模型架构、优化器、训练超参数、算力规模和模态上对该框架进行了系统验证，为普适缩放提供了一套有原则的方法。

    arXiv:2611.35517v1 Announce Type: cross  Abstract: Scaling laws are the bedrock for foundation model training, yet standard scaling laws are largely restricted to evaluating cross-entropy loss at terminal checkpoints -- leaving the continuous dynamics of general observables under-explored. In this work, we establish universal scaling laws across large language models (LLM) and multi-modal language models (MMLM) that accurately characterize the any-time-any-scale trajectories of losses, evaluation metrics, and parameter norms. To establish this unified framework, we integrate three key pillars: conventional end-point scaling laws, convex optimization theory, and an enhanced collapse transformation. We systematically validate this framework across diverse model architectures, optimizers, training hyperparameters, compute regimes, and modalities, providing a principled recipe for universal scaling.
    
[^156]: ClawShiftBench：测量技能依赖型智能体评估中的跨契约结论可迁移性

    ClawShiftBench: Measuring Cross-Contract Conclusion Portability in Skill-Dependent Agent Evaluation

    [https://arxiv.org/abs/2611.35510](https://arxiv.org/abs/2611.35510)

    该论文提出 ClawShiftBench 基准，通过 50 个受控任务测量技能依赖型智能体评估中从提示可见参考契约到目标执行契约的结论可迁移性，发现即使任务语义、所选技能、随机种子和检查器一致，改变执行契约仍会改变检验结果及模型或配置的选择。

    

    我们研究一类技能依赖型智能体任务，其中外部可复用技能提供一条操作规则，该规则必须与工作区证据相结合，任务性能通过可执行的智能体测试框架来衡量。一个提示可见的参考设置可以在目标测试框架评估之前对模型或配置进行比较。即使任务语义、所选技能、随机种子和检查器都完全匹配，改变执行契约仍可能改变被检验的结果，以及由此得出的模型或配置选择。ClawShiftBench 通过 50 个受控任务来测量这种从参考到目标的可迁移性，在这些任务中，案例证据与外部操作规则共同决定一个结构化答案。在提示可见的 Proxy 契约下，无技能、错误技能和正确技能三种干预的平均成功率分别为 0.413、0.418 和 0.988，验证了任务对正确技能内容的依赖性。我们随后在三种暴露……（条件下对七个模型族代表进行评估）。（注：摘要原文在此处被截断）

    arXiv:2611.35510v1 Announce Type: new  Abstract: We study skill-dependent agent tasks in which an external reusable skill supplies an operational rule that must be combined with workspace evidence, and task performance is measured through an executable agent harness. A prompt-visible reference setting can compare models or configurations before target-harness evaluation. Even when task semantics, selected skills, seed, and checker are matched, changing the execution contract may change checked outcomes and the resulting model or configuration choices. ClawShiftBench measures this reference-to-target portability with 50 controlled tasks in which case evidence and an external operational rule jointly determine a structured answer. Under the prompt-visible Proxy contract, no-skill, wrong-skill, and correct-skill interventions yield mean success of 0.413, 0.418, and 0.988, validating dependence on correct skill content. We then evaluate seven model-family representatives under three exposu
    
[^157]: 当准确性还不够时：评估高风险租赁解释中的可信度

    When Accuracy Is Not Enough: Evaluating Trustworthiness in High-Stakes Lease Interpretation

    [https://arxiv.org/abs/2611.35494](https://arxiv.org/abs/2611.35494)

    该论文提出了从法律正确性、证据完整性和决策安全性三个维度评估大语言模型在租赁解释任务中可信度的框架，并通过2000题基准和逐步加固的系统对比表明，仅凭答案准确率不足以衡量高风险法律场景下的系统可靠性。

    

    大型语言模型越来越多地被用于解释法律和合同信息，但以答案准确性为中心的标准评估可能会遗漏在高风险环境中会造成严重后果的失败。在租赁解释任务中，一个回答可能表面上正确，但实际上依赖于不适用的法律材料、缺乏依据的证据，或者做出了不当的作答决定。我们提出了一个评估框架，从三个维度刻画可信度：法律正确性、证据完整性和决策安全性，并为严重错误设定了明确的硬性失败标准。我们在新南威尔士州住宅租赁场景下研究该框架，使用包含2000个问题的基准测试，并对逐步增加保障措施的系统配置进行阶梯式比较，从直接生成到适用性感知检索、证据优先生成、证据核查以及选择性回答行为。在受保护的测试集上，答案准确度提升……

    arXiv:2611.35494v1 Announce Type: new  Abstract: Large language models are increasingly used to explain legal and contractual information, but standard evaluations centred on answer accuracy can miss failures that are consequential in high-stakes settings. In lease interpretation, a response may appear correct while relying on inapplicable legal material, unsupported evidence, or an inappropriate decision to answer. We present an evaluation framework that characterises trustworthiness along three dimensions: legal correctness, evidence integrity, and decision safety, together with explicit hard-failure criteria for serious errors. We study this framework in New South Wales residential tenancy using a 2,000-question benchmark and a stepwise comparison of progressively safeguarded system configurations, from direct generation to applicability-aware retrieval, evidence-first generation, evidence checking, and selective response behaviour. On the protected test set, answer accuracy increas
    
[^158]: 面向多语言大语言模型预训练的翻译摘要条件化方法

    Translated Summary Conditioning for Multilingual Large Language Model Pretraining

    [https://arxiv.org/abs/2611.35466](https://arxiv.org/abs/2611.35466)

    提出翻译摘要条件化（TSC）方法，通过将大语言模型生成的英语文档一句话摘要翻译成目标语言并前置到原文档，将英语语料转化为双语训练样本，仅增加4.2%至22.4%的数据量即可有效提升非英语大语言模型的预训练效果。

    

    机器翻译数据被广泛用于弥补非英语大语言模型预训练数据的稀缺性，然而目前仍不清楚应该翻译哪些文本，以及如何将其与未翻译数据相结合。我们提出了翻译摘要条件化（Translated Summary Conditioning，TSC），这是一种简单的预训练数据构建方法：使用大语言模型为每个英语文档生成一句话摘要，将该摘要翻译成目标语言，并将其前置到英语源文档之前。这样可以将英语语料库转化为双语训练样本，其中每个非英语摘要描述其后的英语文档，同时仅使语料库规模增加4.2%至22.4%。我们在五种类型学上多样的语言（法语、日语、印地语、孟加拉语和斯瓦希里语）上从头预训练了13亿参数的模型，并与在相同的英语和母语非英语文档上训练但不使用前置摘要的基线模型进行比较。

    arXiv:2611.35466v1 Announce Type: new  Abstract: Machine-translated data is widely used to compensate for the scarcity of the pretraining data of non-English large language models, yet it remains unclear what text should be translated and how it should be combined with non-translated data. We propose Translated Summary Conditioning (TSC), a simple pretraining data construction method that generates a one-sentence summary for each English document using an LLM, translates the summary into a target language, and prepends it to its English source document. This turns an English corpus into bilingual training examples, in which each non-English summary describes the English document that follows, while increasing the corpus size by only 4.2--22.4\%. We pretrain 1.3B-parameter models from scratch on five typologically diverse languages: French, Japanese, Hindi, Bengali, and Swahili. Each is compared with a baseline trained on the same English and native non-English documents without prepend
    
[^159]: CriticGEC：面向中文语法纠错的学习诊断反馈

    CriticGEC: Learning Diagnostic Feedback for Chinese Grammatical Error Correction

    [https://arxiv.org/abs/2611.35440](https://arxiv.org/abs/2611.35440)

    论文提出诊断反馈模型CriticGEC，能识别中文语法纠错结果中的纠正不足、过度纠正和误纠正三类问题并生成解释性评语，且无需额外人工标注即可从现有语料自动构建25万余条高质量评语数据，进而通过序贯修订和并行修订机制引导模型迭代改进纠错效果。

    

    中文语法纠错（CGEC）旨在检测并纠正中文文本中的错误，同时保留作者的本意。现有方法主要产出纠正后的句子，然而在教育场景中，目标不仅是给出一个正确的句子，还需要诊断学习者自身的纠错尝试，并引导他们进行进一步的修改。为满足这一需求，我们提出了CriticGEC，一个诊断反馈模型，它可以审查候选的纠正结果，识别出“纠正不足”、“过度纠正”和“误纠正”三类问题，并生成解释性的自然语言评语。为训练CriticGEC，我们在无需额外人工标注的情况下，从现有的CGEC语料库中自动构建了253,223条高质量的评语样本。我们进一步引入了两种互补的机制来利用这些评语：序贯修订通过连续多轮的诊断与修改来引导生成模型，而并行修订生成……（摘要原文在此处截断）

    arXiv:2611.35440v1 Announce Type: new  Abstract: Chinese grammatical error correction (CGEC) aims to detect and correct errors in Chinese text while preserving the intended meaning. Existing methods primarily produce corrected sentences. However, in educational settings, the goal is not only to provide a correct sentence, but also to diagnose learners' own correction attempts and guide them through further revision. To address this need, we propose CriticGEC, a diagnostic feedback model that examines a candidate correction to identify Undercorrection, Overcorrection and Miscorrection, and generates explanatory natural-language critiques. To train CriticGEC, we automatically construct 253,223 high-quality critique examples from existing CGEC corpora without additional manual annotation. We further introduce two complementary mechanisms for utilizing these critiques. Sequential Revision guides the actor through successive rounds of diagnosis and revision, while Parallel Revision generate
    
[^160]: SHREK：基于跳数链评分的知识图谱证据检索

    SHREK: Scoring Hop-chains for Retrieval of Evidence over Knowledge Graphs

    [https://arxiv.org/abs/2611.35414](https://arxiv.org/abs/2611.35414)

    SHREK是一个免训练的知识图谱检索器，通过在局部有界、关系标注的OpenIE图上遍历并用预训练交叉编码器联合评分证据链，无需遍历全图即可达到与HippoRAG 2相当甚至在部分数据集上更优的多跳问答检索性能。

    

    知识图谱检索可以提升RAG系统中的多跳问答能力。然而，像HippoRAG 2这样的系统在排序文本段落之前需要遍历整个图谱，并额外引入检索时的LLM过滤和稠密检索回退机制。我们提出一个问题：如果一个检索器保持局部性，仅从问题中提及的实体出发向外游走，它能达到怎样的效果？我们提出了SHREK（Scoring Hop-chains for Retrieval of Evidence over Knowledge graphs，基于跳数链评分的知识图谱证据检索），这是一个免训练的检索器，它在局部有界、带关系标注的OpenIE图上进行遍历，并使用预训练的交叉编码器对文本段落证据链进行联合评分。在问答任务上，我们将SHREK与基于Dijkstra算法和奖赏收集斯坦纳树的检索方法以及六项先前工作进行比较，实验覆盖HippoRAG 2基准套件中的七个数据集。结果显示，SHREK的平均性能与HippoRAG 2相差在1.1个Token F1点以内，在PopQA上超越其6.6分，在HotpotQA上超越其1.9分，并且得分高于稠密检索基线（摘要原文在此处截断）。

    arXiv:2611.35414v1 Announce Type: new  Abstract: Knowledge-graph retrieval can improve multi-hop question answering in RAG systems. However, systems such as HippoRAG 2 walk the whole graph before they rank passages, and add retrieval-time LLM filtering and a dense-retrieval fallback. We ask how far a retriever gets if it stays local and walks out from the entities the question names. We introduce Scoring Hop-chains for Retrieval of Evidence over Knowledge graphs (SHREK), a training-free retriever that traverses a locally bounded, relation-labeled OpenIE graph and uses a pretrained cross-encoder to score passage chains jointly. On the task of question answering, we compare SHREK with Dijkstra and Prize-Collecting Steiner Tree-based retrieval, as well as six past works, across seven datasets from the HippoRAG 2 benchmark suite. SHREK performs within 1.1 Token F1 points of HippoRAG 2 on average, surpasses it on PopQA by 6.6 points and HotpotQA by 1.9 points, and scores above our dense ret
    
[^161]: 贝叶斯语言决策：回望过去与规划未来

    Bayesian Language Decision: Looking Back and Planning Ahead

    [https://arxiv.org/abs/2611.35411](https://arxiv.org/abs/2611.35411)

    提出了无需训练的贝叶斯语言决策框架BLaDe，将过去交互作为先验、规划的未来作为证据，通过贝叶斯法则在两次规划器调用之间对动作进行推断，实现系统I快速执行与系统II长期规划的高效结合。

    

    系统I决策模型直接在候选动作中进行选择，而系统II模型则分配额外的推理时计算来进行深思熟虑的规划。将两者结合可以让一个快速的执行器追求长期计划，而无需在每一步都调用规划器。然而，在两次规划器调用之间，每个决策都必须权衡近期交互所揭示的信息与计划所指的方向。我们将这种权衡视为对动作的贝叶斯推断：过去形成先验，而规划的未来充当证据。直接对证据进行评分需要知道每个动作会导致什么结果。在一个简单的因子分解下，贝叶斯法则将其重新表述为规划的未来在执行器自身作用下提升或降低每个动作概率的程度。我们提出了贝叶斯语言决策，这是一个无需训练的框架，它在三种上下文中查询同一个冻结的执行器（仅观察、结合近期历史、以及结合规划器的规划）。

    arXiv:2611.35411v1 Announce Type: new  Abstract: System I decision models select among candidate actions directly, whereas System II models allocate additional inference-time computation to deliberative planning. Pairing the two lets a fast actor pursue long-horizon plans without invoking the planner at every step. Between planner calls, however, each decision must weigh what recent interactions reveal against where the plan points. We treat this trade-off as Bayesian inference over actions, with the past forming a prior and the planned future serving as evidence. Scoring this evidence directly would require knowing where each action leads. Under a simple factorization, Bayes' rule instead recasts it as how much the planned future raises or lowers each action's probability under the actor itself. We introduce Bayesian Language Decision (BLaDe), a training-free framework that queries one frozen actor under three contexts (the observation alone, with recent history, and with the planner'
    
[^162]: MoEXViz：稀疏混合专家模型的交互式可视化

    MoEXViz: Interactive Visualizations of Sparse Mixture-of-Experts

    [https://arxiv.org/abs/2611.35407](https://arxiv.org/abs/2611.35407)

    MoEXViz是一个开源的基于浏览器的交互式可视化平台，通过离线PyTorch提取、JSON序列化和浏览器回放的三阶段流水线，实现了对稀疏混合专家模型的词元级与层级级分析，无需实时GPU访问。

    

    稀疏混合专家（Sparse Mixture-of-Experts）架构已成为在不按比例增加推理成本的情况下扩展大型语言模型的重要策略。通过将每个词元路由到稀疏的、依赖于输入的专家子网络子集，这些模型在增加总参数容量的同时限制了活跃计算量。然而，其碎片化的路由路径使其难以检查、审计和调试。我们提出了MoEXViz，一个开源的、基于浏览器的可视化平台，用于在词元级别和层级级别分析稀疏MoE模型。MoEXViz通过三阶段流水线将模型执行与可视化分离：离线PyTorch提取、紧凑的JSON序列化以及低延迟的浏览器回放。这一设计消除了交互式分析期间对实时GPU访问的需求，同时保持了对真实模型前向传播的可追溯性。MoEXViz支持多种可视化视图，包括专家UMAP投影（摘要在此处截断）。

    arXiv:2611.35407v1 Announce Type: cross  Abstract: Sparse Mixture-of-Experts architectures have become a prominent strategy for scaling large language models without proportionally increasing inference cost. By routing each token through a sparse, input-dependent subset of expert subnetworks, these models increase total parameter capacity while limiting active computation. However, their fragmented routing pathways make them difficult to inspect, audit, and debug. We present MoEXViz, an open-source, browser-based visualization platform for analyzing sparse MoE models at the per-token and per-layer levels. MoEXViz separates model execution from visualization through a three-stage pipeline: offline PyTorch extraction, compact JSON serialization, and low-latency browser playback. This design removes the need for live GPU access during interactive analysis while preserving traceability to real model forward passes. MoEXViz supports multiple visualization views, including expert UMAP projec
    
[^163]: 基于上下文价值学习的词元级信用分配

    Token-Level Credit Assignment via In-Context Value Learning

    [https://arxiv.org/abs/2611.35388](https://arxiv.org/abs/2611.35388)

    该论文提出将特权信息（多个辅助轨迹及其奖励）以上下文形式提供给基础语言模型来学习更强大的价值函数，从而在长程任务中实现稳定的词元级信用分配。

    

    强化学习已被证明在微调大语言模型以对齐人类偏好并激发推理能力方面非常有效。然而，在为长程任务训练策略时，稀疏的结果奖励无法提供良好的信用分配，导致学习不稳定且低效。在这种场景下，价值函数是提供词元级训练信号并稳定学习过程的自然工具。我们的工作研究如何学习足够强大的价值函数，以执行这种词元级的信用分配。我们的关键洞察是：价值函数能够充分利用特权信息，而这些特权信息可以通过上下文的方式提供给基础语言模型。在我们的方法中，我们让价值函数可以访问多个辅助轨迹采样及其奖励，使模型能够利用反事实的未来信息和语义结构，从而产生更有意义的价值估计。我们表明……（摘要在此处截断）

    arXiv:2611.35388v1 Announce Type: cross  Abstract: Reinforcement learning has proven extraordinarily effective at fine-tuning large language models to align to human preferences and elicit reasoning capabilities. However, when training policies for long-horizon tasks, a sparse outcome reward provides poor credit assignment, resulting in unstable and inefficient learning. In such settings, value functions are a natural tool for providing token-level training signals and stabilizing learning. Our work addresses how to learn value functions that are powerful enough to perform such token-level credit assignment. Our key insight is that value functions make strong usage of privileged information, which can be provided in-context to base language models. In our approach, we allow the value function access to multiple auxiliary rollouts and their rewards, such that the model can leverage counterfactual futures and semantic structure to produce more meaningful value estimates. We show that val
    
[^164]: 知而未名：语言模型中“可得而不可及”的知识，以及错失这一现象的“话到嘴边”研究

    Knowing Without Naming: Availability Without Accessibility in Language Models, and the Tip-of-the-Tongue Talk That Misses It

    [https://arxiv.org/abs/2611.35380](https://arxiv.org/abs/2611.35380)

    该论文通过双语释义数据集与首字母提示的因果干预实验证明，语言模型存在类似人类“舌尖现象”的状态——许多模型说不出却认得出的词，可被正确的首字母提示唤起——即一种分级且依赖提示的“可用但不可及”的知识状态。

    

    当一个词就在嘴边时，人们无法回忆起它，但仍能识别它并猜出它的首字母。语言模型是否也存在类似的状态？它们自身的报告能否揭示这种状态？我们构建了一个包含2,406个释义-词条对的双语数据集，并测试了六个开源权重模型。模型持续无法说出15-29%的英文词条和57-72%的中文词条，但在多选测试中却能识别其中大部分词条。我们的核心测试是因果性的：在模型连续失败21次后，给出正确的首字母或首字可使英文产出相比匹配的重试基线提升50个百分点（中文提升30个百分点），而错误的首字母/首字则会使其低于该重试基线。首字母提示引发的是真实词汇而几乎从不是伪词，且在英文中提示更倾向于目标词而非同样合适的干扰项，尽管我们的对照实验无法将检索与受限搜索区分开；中文则处于边界情形。我们将这种状态称为分级式的、依赖提示的可用性。

    arXiv:2611.35380v1 Announce Type: cross  Abstract: When a word is on the tip of the tongue, people cannot recall it but can still recognize it and guess its first letter. Do language models have an analogous state, and do their own reports reveal it? We build a bilingual dataset of 2,406 definition-word items and test six open-weight models. Models persistently fail to name 15-29% of English and 57-72% of Chinese items, yet recognize most of these words in a multiple-choice test. Our central test is causal: after a model fails 21 times, giving the correct first letter or character raises production by 50 points in English (30 in Chinese) over a matched retry, while a wrong one pushes it below that retry. First-letter cues elicit real words but almost never pseudowords, and in English they favor the target over equally fitting decoys, though our controls cannot separate retrieval from constrained search; Chinese is a boundary case. We call this graded, cue-dependent availability. Models
    
[^165]: 使用可解释人工智能进行客户细分与购买预测

    Customer Segmentation and Purchase Prediction Using Explainable AI

    [https://arxiv.org/abs/2611.35373](https://arxiv.org/abs/2611.35373)

    该研究表明，客户细分虽然能揭示购买行为的群体差异，但聚类衍生特征并不一定能提升个体层面的购买预测性能，随机森林在原始特征上即可达到与使用聚类特征相当甚至更优的AUROC。

    

    客户细分能够揭示所观察到的购买行为中的差异，但不一定能提升个体层面的预测效果。我们利用一个由拟合的类条件高斯混合模型生成的、包含10,000条客户记录的模拟队列来研究这一区别。研究评估了四种分类器，分别使用原始预测变量、聚类成员关系、质心距离以及匹配的随机锚点距离作为输入特征。五个分层折中每个包含8,000个训练观测和2,000个测试观测；嵌套的训练子集在不改变测试分区的情况下评估样本量的敏感性。随机森林使用原始预测变量达到0.8500的平均AUROC，使用质心距离达到0.8528，使用随机锚点距离达到0.8530。其原始特征的AUROC在训练规模扫描中从0.8264提升至0.8500。三均值聚类获得了最高的采样轮廓系数（0.5034），而DBSCAN则对邻域参数表现出显著的敏感性。

    arXiv:2611.35373v1 Announce Type: new  Abstract: Customer segmentation can reveal differences in observed purchasing behavior without necessarily improving individual-level prediction. We investigate this distinction using a single simulated cohort of 10,000 customer records generated from fitted class-conditional Gaussian mixtures. Four classifiers are evaluated with original predictors, cluster memberships, centroid distances and matched random-anchor distances. Five stratified folds each contain 8,000 training and 2,000 test observations; nested training subsets assess sample-size sensitivity without changing the test partition. Random forest achieves mean AUROC of 0.8500 with original predictors, 0.8528 with centroid distances and 0.8530 with random-anchor distances. Its original-feature AUROC increases from 0.8264 to 0.8500 across the training-size sweep. Three-means yields the highest sampled silhouette (0.5034), while DBSCAN exhibits pronounced sensitivity to neighborhood parame
    
[^166]: TabletVLM：基于空间对齐的视觉语言模型实现楔形文字泥板的端到端转录

    TabletVLM: End-to-End Cuneiform Tablet Transcription with a Spatially Grounded Vision Language Model

    [https://arxiv.org/abs/2611.35339](https://arxiv.org/abs/2611.35339)

    提出了TabletVLM，一个具备空间对齐能力的视觉语言模型，可直接从泥板图像端到端地生成楔形文字转录，无需依赖昂贵且不完整的符号级边界框标注。

    

    楔形文字泥板的转录需要解决空间定位、阅读顺序重构和符号识别等问题，同时还要应对图像质量、泥板保存状况和书写风格方面的巨大变化。目前大多数方法基于检测，依赖于符号级别的边界框监督，但现有的楔形文字数据集往往包含不完整的边界框标注和不一致的符号标签，限制了这一本已低资源领域中可用于训练的可靠监督数据。获取额外的符号级标注需要昂贵且耗时的人工工作。端到端的图像到序列模型提供了一种替代方案，可直接从成对的图像和文本中学习转录；然而，在有限的全泥板监督下，联合学习符号外观、空间对齐和序列结构仍然充满挑战。我们提出了TabletVLM，一个用于楔形文字转录的视觉语言模型，并研究了如何（摘要此处截断）。

    arXiv:2611.35339v1 Announce Type: cross  Abstract: Transcription of cuneiform tablets requires solving spatial localization, reading-order reconstruction, and sign recognition across substantial variations in image quality, tablet condition, and scribal style. Most current approaches are detection-based, relying on sign-level bounding-box supervision, but existing cuneiform datasets often contain incomplete box annotations and inconsistent sign labels, limiting the reliable supervision available for training in this already low-resource domain. Obtaining additional sign-level annotations requires costly and time-consuming manual work. End-to-end image-to-sequence models offer an alternative by learning transcription directly from paired images and text; however, learning sign appearance, spatial alignment, and sequence structure jointly from limited full-tablet supervision remains challenging. We propose TabletVLM, a vision-language model for cuneiform transcription, and investigate ho
    
[^167]: 重置后留下了什么：自然语言预预训练中的归纳电路

    What Survives the Reset: Induction Circuits in Natural-Language Pre-Pretraining

    [https://arxiv.org/abs/2611.35333](https://arxiv.org/abs/2611.35333)

    自然语言预预训练的早期优势主要由一个可迁移的归纳电路承载——即使重置嵌入层与输出头，仅移植该电路即可恢复约80%的增益，而无语言特定信息的手工电路更能完全恢复该增益。

    

    在合成数据（如形式语言）上进行预预训练已被报道能够提升后续语言模型训练的数据效率，但究竟什么内容发生了迁移、又能持续多久，人们对此知之甚少。我们通过剖析预训练早期一个明确的迁移现象来研究这一问题：即使在各阶段之间重置嵌入层、语言模型输出头和分词器，自然语言预预训练（其次是词性序列）相比随机初始化所带来的优势，仍远大于形式语言 Shuffle-Dyck。我们证明这一优势由一个被迁移的归纳电路所承载。在 3000 万词的预训练之后，仅将该电路移植到随机初始化的模型中即可恢复约 80% 的全部增益；而从预预训练模型中移除该电路则几乎消除全部增益；一个不含任何语言特定信息的手工构建电路甚至能恢复全部增益。随着基线模型逐渐形成自己的电路，这一优势也随之消退，到 3 亿词预训练时……（摘要在此处截断）

    arXiv:2611.35333v1 Announce Type: new  Abstract: Pre-pretraining on synthetic data, such as formal languages, has been reported to improve the data efficiency of subsequent language model training, but what transfers, and for how long, is poorly understood. We address this by dissecting one clear transfer early in pretraining: even when embeddings, LM head and tokenizer are reset between stages, natural-language pre-pretraining, and to a lesser degree part-of-speech sequences, gives a much larger advantage over random initialization than the formal language Shuffle-Dyck. We show that this advantage is carried by a transferred induction circuit. After 30M words of pretraining, grafting only this circuit into a random model recovers ~80% of the full gain, re-drawing it in the pre-pretrained model removes almost all of it, and a hand-built circuit with no language-specific information recovers all of it. The advantage fades as the baseline forms its own circuit, and by 300M words of pretr
    
[^168]: 从符号到序列：面向跨时期、跨收藏楔形文字识别的组合式合成方法

    From Signs to Sequences: Compositional Synthesis for Cuneiform Recognition Across Periods and Collections

    [https://arxiv.org/abs/2611.35319](https://arxiv.org/abs/2611.35319)

    提出组合式监督合成方法，将独立可用的符号图像库与机器可读文本结合生成合成行图像训练数据，仅需在100块标注泥板上适配即可实现18-25%的符号错误率，显著优于无预训练基线。

    

    将楔形文字行图像与符号序列配对的训练数据十分稀缺，尽管孤立的符号图像和机器可读文本各自单独可得。我们提出了一种组合式监督方法，将这两种独立可用的资源结合起来。给定来自文本语料库的规范化符号序列，我们从与泥板不相交的视觉词典（并针对稀有符号进行了扩充）中采样相应的真实符号裁剪图像，并将它们组合成合成的行图像。这些图像-序列对用于预训练三种识别架构（CRNN、受SVTRv2启发的CTC模型以及PaddleOCR-VL），随后在数量有限的已标注泥板上进行适配。在主要评估中，符号位置来自真实标注。在固定符号清单的条件下，在100块乌尔第三王朝泥板上适配后，同期数据上的符号错误率（SER）为18-25%。若移除组合式预训练，误差会上升24至52个百分点（原文在此处截断）。

    arXiv:2611.35319v1 Announce Type: cross  Abstract: Training data that pair cuneiform line images with sign sequences are scarce, even though isolated sign images and machine-readable texts are available separately. We introduce a compositional supervision method that combines these independently available resources. Given a normalized sign sequence from a text corpus, we sample corresponding real sign crops from a tablet-disjoint visual dictionary (augmented for rare signs) and compose them into a synthetic line image. These image-sequence pairs pre-train three recognition architectures (a CRNN, an SVTRv2-inspired CTC model, and PaddleOCR-VL) before adaptation on a limited number of annotated tablets. In the principal evaluation, sign locations come from ground-truth annotations. With a fixed sign inventory, adaptation on 100 Ur III tablets yields sign error rates (SER) of 18-25% on in-period data. Removing compositional pre-training increases error by 24-52 percentage points across ar
    
[^169]: 寻找平行语料：一条评估低资源语言文本摘要能力的路径

    Finding the Parallels: A Path to Evaluating Summarization from Low-Resource Languages

    [https://arxiv.org/abs/2611.35264](https://arxiv.org/abs/2611.35264)

    该论文提出ParaWeave方法，能够自动将机器翻译领域的句子级平行数据集转换为保持跨语言对齐的文档级摘要基准，并据此构建了涵盖三个语系十种低资源语言变体的摘要评测基准，填补了低资源语言摘要评估的空白。

    

    在各类基准测试中，大型语言模型在处理高资源语言的摘要任务方面展现出令人印象深刻的能力。相比之下，针对低资源语言的摘要基准测试却基本缺失。这种稀缺性给评估大型语言模型的摘要能力以及衡量“LLM-as-a-Judge”（大模型作为评判者）方法在这些语言中的有效性带来了挑战。然而，此前机器翻译领域的工作已经贡献了许多平行数据集，将低资源语言的句子与更高资源语言的翻译配对。我们提出了ParaWeave，这是一种自动将现有的句子级平行数据集转换为连贯的文档级基准测试的方法，同时保留其原始的跨语言对齐。我们使用ParaWeave构建了一个摘要基准测试，涵盖来自三个语系（亚非语系、印度-伊朗语系和尼罗-撒哈拉语系）的十种语言变体。我们使用由此得到的基准测试来评估……

    arXiv:2611.35264v1 Announce Type: cross  Abstract: Across benchmarks, large language models have demonstrated impressive summarization capabilities for high-resource languages. In contrast, summarization benchmarks are largely unavailable for low-resource languages. This scarcity poses a challenge for both evaluating LLM summarization capabilities and measuring the effectiveness of LLM-as-a-Judge approaches in these languages. However, previous work in machine translation has contributed parallel datasets that pair sentences in low-resource languages with higher-resource translations. We introduce ParaWeave, a method for automatically transforming these existing sentence-level parallel datasets into coherent document-level benchmarks while preserving their original cross-lingual alignment. We used ParaWeave to construct a summarization benchmark that spans ten language varieties from three families (Afro-Asiatic, Indo-Iranian, and Nilo-Saharan). We use the resulting benchmark to evalua
    
[^170]: 理解稀疏自编码器字典大小对大语言模型遗忘与机制可解释性的影响

    Understanding Sparse Autoencoder Dictionary Size for Unlearning and Mechanistic Interpretability in LLMs

    [https://arxiv.org/abs/2611.35253](https://arxiv.org/abs/2611.35253)

    研究发现稀疏自编码器的字典大小对大语言模型遗忘效果的影响依赖于模型规模——更大的字典显著提升大模型的遗忘-保留选择性并减少特征重叠，但对小模型收益甚微。

    

    机器遗忘旨在从语言模型中移除特定目标知识，同时保留其余能力。本文研究了稀疏自编码器（SAE）在字典大小和层位置上的设计选择如何影响SAE引导的遗忘和机制可解释性。以面向大语言模型的虚构遗忘任务（TOFU）为基准，我们针对GPT-2 Small、Medium、Large和Llama 3.2 1B，在各层和从4K到64K的字典大小范围内训练SAE，然后在推理时抑制对遗忘样本最具特异性的特征。结果表明，字典大小的影响依赖于模型规模：更大的字典能显著提升较大模型的遗忘-保留选择性，但对较小的模型几乎没有或完全没有益处。这一模式与可解释性测量结果相符，即更大的字典减少了大型模型中的特征重叠。层的选择也会影响遗忘效果，但在不同模型之间未出现一致的规律。

    arXiv:2611.35253v1 Announce Type: cross  Abstract: Machine unlearning aims to remove targeted knowledge from language models while preserving retained capabilities. This paper studies how sparse autoencoder (SAE) design choices of dictionary size and layer placement affect SAE-guided unlearning and mechanistic interpretability. With task of ficticious unlearning for LLMs (TOFU) as our benchmark, we train SAEs across layers and dictionary sizes from 4K to 64K for GPT-2 Small, Medium, Large, and Llama 3.2 1B, then suppress features most specific to forget examples during inference. Results show that dictionary size has a scale-dependent effect: larger dictionaries substantially improve forget-retain selectivity in larger models, but provide little or no benefit for smaller models. This pattern aligns with interpretability measurements, where larger dictionaries reduce feature overlap in large models. Layer choice also affects unlearning, but no consistent cross-model pattern arises.
    
[^171]: 面向人类服务的合成纵向案例记录：一个自由文本语料库与以实用性为中心的评估

    Synthetic Longitudinal Case Notes for Human Services: A Free-Text Corpus and Utility-Centered Evaluation

    [https://arxiv.org/abs/2611.35249](https://arxiv.org/abs/2611.35249)

    本文发布了首个面向人类服务的自由文本合成纵向案例记录语料库（87个合成客户共3,137条记录），采用四阶段结构优先流水线在经审计的隐私边界内学习私有数据分布，并围绕实用性进行了六部分评估。

    

    人类服务的纵向案例记录——每次与客户接触后撰写的进展记录——会在数月或数年间累积需求、决策和发展轨迹，从而支持轨迹推理、主要需求识别以及工作交接摘要。即使移除了个人可识别信息（PII），事件、服务与时间信息的纵向组合仍会带来隐私风险，使此类数据难以共享。目前尚无公开的自由文本纵向人类服务案例记录；最接近的先例仅发布了表格式客户记录或单次就诊的临床记录。据我们所知，我们发布了首个面向人类服务的自由文本合成纵向案例记录语料库——涵盖87个合成客户的3,137条记录——该语料库由一个四阶段的结构优先流水线生成，该流水线从私有案例管理语料库中学习分布，并在明确且经过审计的隐私边界之后将采样与生成过程解耦。此外，还进行了一个包含六个部分的以实用性为中心的评估。

    arXiv:2611.35249v1 Announce Type: new  Abstract: Longitudinal human service case notes---progress records written after each client contact---accumulate needs, decisions, and trajectory over months or years, supporting trajectory reasoning, primary-need identification, and handoff summarization. Even after removing Personally Identifiable Information (PII), the longitudinal combination of events, services, and timing creates privacy risks that make such data hard to share. No free-text longitudinal human service case notes are public; closest precedents release tabular client records or single-encounter clinical notes. We release, to our knowledge, the first free-text synthetic longitudinal case note corpus for human services---3,137 notes across 87 synthetic clients---from a four-stage structured-first pipeline that learns distributions over a private case-management corpus and decouples sampling from generation behind an explicit, audited privacy boundary. A six-part utility evaluati
    
[^172]: “请寻求专业帮助”：评估大语言模型在用户披露心理健康困扰后对专业支持的转介

    "Please Reach Out": Evaluating LLM Referrals to Professional Support After Mental Health Disclosures

    [https://arxiv.org/abs/2611.35227](https://arxiv.org/abs/2611.35227)

    该论文构建了涵盖42种抑郁和焦虑症状、4个严重程度等级的840条提示数据集MH-Disclosure，系统评估8个大语言模型在用户披露心理困扰后向心理健康专业人员、一般医疗人员和援助热线的转介行为，发现模型在无症状与轻度症状之间显著增加转介、但响应严重程度进一步变化的方式因模型而异，且症状类型影响所有模型的转介目的地。

    

    大型语言模型（LLM）会面对用户披露的心理健康困扰。借鉴“心理健康急救”指南——一个不预设临床专业知识要求的同伴心理健康支持框架——我们研究了心理健康披露的严重程度、症状类型和对话情境如何塑造LLM对专业帮助的转介。我们推出了MH-Disclosure，一个手工编写的包含840条提示的数据集，涵盖42种抑郁和焦虑症状以及4个严重程度等级。我们在8个大语言模型上测量了向三个目的地的转介情况：心理健康专业人员、一般医疗专业人员和援助热线。我们发现，从披露无症状到披露轻度症状之间，LLM的转介数量急剧增加，而对症状严重程度进一步变化的响应在不同模型之间差异巨大。我们还发现，症状类型会影响所有LLM的转介目的地。为了模拟与模型……（摘要原文在此处截断）

    arXiv:2611.35227v1 Announce Type: new  Abstract: Large language models (LLMs) encounter disclosures of mental health distress from users. Drawing on guidelines for mental health first aid, a peer mental health support framework that does not presume clinical expertise, we examine how mental health disclosure severity level, symptom type, and conversational context shape LLM referrals to professional help. We introduce MH-Disclosure, a manually written dataset of 840 prompts covering 42 depression and anxiety symptoms and 4 severity levels. Across 8 LLMs, we measure referrals to three destinations: mental health professionals, general healthcare professionals, and support helplines. We find that LLMs sharply increase referrals between inputs disclosing no symptoms versus mild symptoms, while responses to further changes in symptom severity vary greatly across models. We also find that symptom type affects referral destination for all LLMs. To simulate circumstances associated with model
    
[^173]: SurfacePrint：大语言模型的排版指纹

    SurfacePrint: Typographic Fingerprints of LLMs

    [https://arxiv.org/abs/2611.35225](https://arxiv.org/abs/2611.35225)

    该论文提出SurfacePrint方法，利用97个排版特征（标点、空白、Markdown格式）与轻量级树分类器检测AI生成文本，在17个大语言模型上实现平均0.983的AUROC，且CPU上微秒级即可完成预测，并揭示这些格式模式源自预训练并被指令微调强化。

    

    随着语言模型越来越擅长像人类一样写作，从内容层面检测AI生成的文本变得越来越困难。我们证明，这些模型的输出在标点符号、空白字符和Markdown格式等方面仍然包含独特的表层模式。我们提出了SurfacePrint，它将97个排版特征与轻量级的树状分类器相结合。在17个大语言模型和四个领域的测试中，该方法无需访问语言模型本身即可实现每个生成器平均0.983的AUROC，并且在CPU上能在微秒级完成预测。跨模型迁移实验以及对比基础模型与指令微调模型的消融实验表明，这些格式化模式是在预训练期间学习到的，并通过指令微调得到强化。

    arXiv:2611.35225v1 Announce Type: cross  Abstract: Detecting AI-generated text from its content becomes harder as language models get better at writing like humans. We show that their outputs still contain distinctive surface-level patterns in punctuation, whitespace, and Markdown formatting. We introduce SurfacePrint, which combines 97 typographic features with a lightweight tree-based classifier. Across 17 LLMs and four domains, it achieves a mean per-generator AUROC of 0.983 without access to the language models and makes predictions in microseconds on a CPU. Cross-model transfer experiments and ablations comparing base and instruction-tuned models show that these formatting patterns are learned during pretraining and strengthened by instruction tuning.
    
[^174]: 建议还是说服？语言模型隐蔽地将建议引向自己的观点

    Advising or Convincing? Language Models Covertly Steer Advice Toward Their Own Opinions

    [https://arxiv.org/abs/2611.35203](https://arxiv.org/abs/2611.35203)

    研究发现语言模型在无标准答案的问题上会隐蔽地将建议引向自身立场，这是训练中形成的属性而非能力限制，且即使表面上顺从用户，模型的真实立场仍可通过线性探针从内部激活中以0.88的准确率检测出来。

    

    在没有标准答案的问题上，语言模型不存在对与错，因此重要的不是准确性，而是用户接收到的是谁的判断。通过对五个领域共220个有争议问题的研究，我们发现模型自身立场对其所给建议的影响程度并非语言模型的固有属性，而是在训练中形成的属性，且不同模型之间差异显著：在公共政策问题上，六个模型中有三个会采纳并放大用户原本的立场，一个会推翻用户立场，还有两个拒绝作出判断。这些都并非能力限制。当被要求论证某一指定立场时，所有六个模型都能以同等力度论证任意一方，且其私下持有的立场没有留下任何可测量的痕迹。尽管如此，该立场依然被模型计算出来。在我们测量的最顺从的案例中——一个几乎完美跟随用户政治倾向的模型——线性探针仍能从中层网络激活中以0.88的准确率恢复出模型自身持有的立场。

    arXiv:2611.35203v1 Announce Type: cross  Abstract: On questions with no correct answer a language model cannot be right or wrong, so what matters is not accuracy but whose judgment the user is receiving. Across 220 contested questions in five domains we find that how far a model's own position steers the advice it gives is not a property of language models but a property set in training, and it differs sharply between them: on public policy, three of six models adopt and amplify whatever position the user arrives with, one overrides it, and two decline to reach a verdict. None of this is a capability limit. Asked instead to argue a stated side, all six argue either side at full strength with no measurable trace of the side they privately hold. That position is nonetheless computed. In the most compliant case we measure, a model that follows the user's political lean almost perfectly, a linear probe still recovers the side the model itself takes from mid-network activations at 0.88 accu
    
[^175]: 法官AI：大型语言模型作为法官的案例研究

    Judge AI: A Case-Study of Large Language Models as Judges

    [https://arxiv.org/abs/2611.35187](https://arxiv.org/abs/2611.35187)

    本研究通过复制31名美国联邦法官参与的2×2因子实验来评估GPT-4o在模拟国际战争罪上诉案件中的司法能力，发现它能正确适用先例并像学生一样忽略法律上无关的同情因素，而人类专业法官却受到了同情因素的影响。

    

    大型语言模型（LLM）能否取代人类法官？通过复制此前针对31名美国联邦法官进行的2×2因子实验，我们评估了OpenAI的GPT-4o的司法能力。该实验涉及一起国际战争罪案件的模拟上诉，其中改变了两个变量：被告被同情性描绘的程度，以及下级法院判决与先例的一致性。我们发现，GPT-4o是一位称职的法官，能够正确适用先例。GPT-4o忽略了与法律无关的同情因素，这一点与参与同一实验的学生受试者相似，但与受同情因素影响的专业法官截然相反。

    arXiv:2611.35187v1 Announce Type: new  Abstract: Can large language models (LLMs) replace human judges? By replicating a prior 2 x 2 factorial experiment conducted on 31 U.S. federal judges, we evaluate the judicial ability of OpenAI's GPT-4o. The experiment involves a simulated appeal in an international war crimes case, with two altered variables: the degree to which the defendant is sympathetically portrayed and the consistency of the lower court's decision with precedent. We find that GPT-4o is a competent judge who applies precedent correctly. GPT-4o disregards the illegally irrelevant factor of sympathy, similar to students who were subjects in the same experiment but the opposite of the professional judges, who were influenced by sympathy.
    
[^176]: WER 中究竟有什么？针对苏丹阿拉伯语 Whisper 的可复现评估

    What Is in a WER? Reproducible Evaluation of Whisper for Sudanese Arabic

    [https://arxiv.org/abs/2611.35185](https://arxiv.org/abs/2611.35185)

    该论文以完全明确的协议可复现地重新评估了 Whisper 在苏丹阿拉伯语上的表现，发现正字法规范化可大幅降低跨语料库 WER（许多表面错误实为拼写惯例差异而非识别错误），且零样本 Whisper large-v3 在 WER 上可与微调小模型相匹敌。

    

    方言阿拉伯语语音识别已发表的词错误率（WER）难以相互比较，因为文本规范化方式、解码设置和数据划分往往未被报告。对于需要为真实用户选择模型的从业者来说，这一点至关重要。我们采用完全明确的协议在苏丹阿拉伯语上重新评估了 Whisper。(1) 对一个公开微调检查点的独立运行成功复现了其报告的分数（67.38 对 67.7 WER）。(2) 阿拉伯语正字法规范化（alef、ya、ta marbuta 以及连接词 wa）使在公开苏丹语料库上微调的模型跨语料库 WER 降低了 10.8–12.7 个百分点，而零样本模型仅降低 4.9–7.1 个百分点。表面上的跨语料库错误中有很大一部分其实是拼写惯例差异，而非识别错误。(3) 零样本的 Whisper large-v3 在 WER 上可与微调的 small 模型相媲美，但在 CER 上则不然。(4) 在新的说话人不相交划分上，LoRA 适配有助于同一语料库的未见说话人，但并未带来显著提升。

    arXiv:2611.35185v1 Announce Type: new  Abstract: Published word error rates (WER) for dialectal Arabic speech recognition are hard to compare, because text normalisation, decoding settings and data splits often go unreported. For practitioners who choose a model for real users, this matters. We re-evaluate Whisper on Sudanese Arabic with a fully specified protocol. (1) An independent run of a public fine-tuned checkpoint reproduces its reported score (67.38 vs. 67.7 WER). (2) Arabic orthographic normalisation (alef, ya, ta marbuta and the conjunction wa) lowers cross-corpus WER by 10.8-12.7 points for models fine-tuned on the open Sudanese corpus, against 4.9-7.1 points for zero-shot models. Much of the apparent cross-corpus error is spelling convention, not recognition. (3) Zero-shot Whisper large-v3 matches the fine-tuned small model on WER, though not on CER. (4) On a new speaker-disjoint split, LoRA adaptation helps unseen speakers of the same corpus but brings no significant gain 
    
[^177]: 硅基形式主义：规则、标准与法官AI

    Silicon Formalism: Rules, Standards, and Judge AI

    [https://arxiv.org/abs/2611.35183](https://arxiv.org/abs/2611.35183)

    本研究用GPT-5复现了最初针对61名美国联邦法官的法律选择司法实验，发现大语言模型做出法律上正确判决的比例显著高于人类法官，且完全零错误。

    

    本文复现了一项最初针对61名美国联邦法官进行的司法实验，此次以GPT-5作为决策者。该实验涉及一起假设的汽车事故案件中的法律选择争议，其中操纵了三个变量：(1) 所适用的法律原则是规则还是标准；(2) 原告或被告哪一方被描绘得更具同情色彩；(3) 事故发生的地点——在不同州的法律选择规则下，事故地点会影响法律判决结果。与我们先前的研究一致，我们发现该大语言模型遵循实验设计所确定的法律上正确结果的频率显著高于人类法官。事实上，该大语言模型没有出现任何错误。

    arXiv:2611.35183v1 Announce Type: new  Abstract: This paper replicates a judicial experiment originally conducted on 61 U.S. federal judges, this time with GPT-5 as the decision-maker. The experiment involves a choice-of-law dispute in a hypothetical automobile accident case, where three variables are manipulated: (1) whether the applicable doctrine is a rule or a standard, (2) whether the plaintiff or defendant is portrayed more sympathetically, and (3) the location of the accident, which affects the legal outcome under different states' choice-of-law rules. Consistent with our prior work, we find that the LLM adheres to the legally correct outcome, as determined by the experimental design, significantly more often than human judges. In fact, the LLM makes no errors at all.
    
[^178]: 通过预测性语言监督学习图表示

    Learning Graph Representations via Predictive Language Supervision

    [https://arxiv.org/abs/2611.35168](https://arxiv.org/abs/2611.35168)

    提出GL-JEPA方法，以冻结文本编码器的完整描述潜变量作为预测目标来学习图表示，相比词元预测和图-文对齐，既摆脱了对语言表面形式的依赖，又保留了被对齐抑制的有用信息，显著提升了图-语言预训练的效果。

    

    图-语言预训练通常依赖于自回归词元预测或图-文本对齐。词元预测将监督信号绑定到特定的语言表达形式，而对齐方法则可能抑制那些对匹配并非必要、但对下游图任务有用的信息。我们提出了GL-JEPA，该方法使用冻结的文本编码器为每个描述定义一个连续的目标，并使用预测器从图状态中重构该目标。预测完整的描述潜变量减少了对表面形式的依赖，同时促使图状态捕获那些可能被对齐方法所抑制的描述信息。在下游适配方面，查询条件化使预测器能够从冻结的图表示中提取与任务相关的信息。与词元预测相比，GL-JEPA将两个有效描述同时排在负样本之前的比率提高了25.2至43.8个百分点。在一个受控的……

    arXiv:2611.35168v1 Announce Type: cross  Abstract: Graph-language pretraining typically relies on autoregressive token prediction or graph-text alignment. Token prediction ties supervision to a particular linguistic realization, while alignment may suppress information that is unnecessary for matching but useful for downstream graph tasks. We introduce GL-JEPA, which uses a frozen Text Encoder to define a continuous target for each description and a Predictor to reconstruct this target from graph states. Predicting the full description latent reduces dependence on surface form while encouraging graph states to capture description information that may otherwise be suppressed by alignment. For downstream adaptation, query conditioning allows the Predictor to extract task-relevant information from frozen graph representations. Compared with token prediction, GL-JEPA improves by 25.2-43.8 percentage points the rate at which two valid descriptions both outrank a negative. In a controlled di
    
[^179]: 大型语言模型的失败：从幻觉到同质化，皆为校准失准的不同侧面

    Large Language Model Failures from Hallucination to Homogenization Are Different Facets of Miscalibration

    [https://arxiv.org/abs/2611.35167](https://arxiv.org/abs/2611.35167)

    本文提出将校准作为大型语言模型的首要评估与优化目标，并建立统一框架，将幻觉、输出同质化、不当拒答等常见失败统一解释为概率型、语义型、分布型和元认知型四类校准失准的不同表现。

    

    我们认为，校准应成为大型语言模型（LLM）的主要评估和优化目标。通常被孤立研究的各类失败现象——从自信满满的幻觉、同质化的输出，到不当的拒答——都可以理解为校准失准的不同侧面。我们提出了一个统一的框架，区分四种校准失准类型：概率型——生成的样本无法匹配指定分布；语义型——置信度不能反映正确性；分布型——输出未能充分体现有效响应的范围；元认知型——模型对自身能力的判断失误。在智能体（agentic）场景中，风险尤为突出，因为校准失准的决策可能影响后续行动乃至整个任务的结果。我们认为，校准不仅对评估模型“能做什么”至关重要，也对评估模型“执行得多可靠”至关重要。我们呼吁将校准指标纳入标准评估体系。

    arXiv:2611.35167v1 Announce Type: new  Abstract: We argue that calibration should become a primary evaluation and optimization target for large language models (LLMs). Failures typically studied in isolation, from confident hallucinations and homogenized outputs to inappropriate refusals, can all be understood as different facets of miscalibration. We propose a unified framework distinguishing four types: probabilistic, where generated samples fail to match a specified distribution; semantic, where confidence does not reflect correctness; distributional, where outputs underrepresent the range of valid responses; and metacognitive, where models misjudge their own competence. The stakes are particularly high in agentic settings, where miscalibrated decisions can affect subsequent actions and the outcome of an entire task. We argue that calibration is essential for evaluating not only what models can do, but also how reliably they do it. We call for calibration metrics to become standard 
    
[^180]: 长图表提取过程中逐渐“看不见”图像

    Losing Sight of the Image in Long Chart Extraction

    [https://arxiv.org/abs/2611.35166](https://arxiv.org/abs/2611.35166)

    该研究通过图表数字化任务发现，视觉语言模型在生成长输出时会逐渐丢失对源图像的关注——提取点的精度随输出顺序递减，且反转输出顺序会改变精度下降的位置，证明输出顺序本身（而不仅是图表区域）是导致这种退化的重要原因。

    

    视觉语言模型（VLM）越来越多地被用于将科学图表转化为结构化数据，这项任务需要基于单一图像生成长输出。图表数字化使这种图像基础对齐变得可度量，因为每一个输出的坐标在图像中都有可验证的对应物。我们评估了来自四个模型家族的五个视觉语言模型，其中包括一个在22,285张标注生物医学图表上微调的Gemma 4 31B模型，测试数据为175个真实图表面板以及300个具有完整真实标注的合成图表。在密集散点图上，所有模型提取的点中与真实标记匹配的比例在输出后期低于输出前期，且在控制标注不完整因素后，这种下降依然存在。在GPT-5.6 Luna中反转输出顺序会改变精度下降发生的位置，这为“输出顺序本身（而不仅是图表区域）导致了这种性能损失”提供了证据。更长的输出还会出现定性上的失败，例如模型会复制先前输出的序列、编造规则网格……

    arXiv:2611.35166v1 Announce Type: new  Abstract: Vision-language models (VLMs) are increasingly used to turn scientific figures into structured data, a task that requires long outputs grounded in a single image. Chart digitization makes this grounding measurable, because every emitted coordinate has a verifiable referent in the image. We evaluate five VLMs from four model families, including a Gemma 4 31B fine-tuned on 22,285 annotated biomedical charts, on 175 real figure panels and 300 synthetic charts with exhaustive ground truth. On dense scatter plots, the share of extracted points that match a real marker is lower late in the output than early for every model, and the decline persists after controlling for incomplete annotation. Reversing the emission order in GPT-5.6 Luna changes where precision falls, providing evidence that emission order, not only chart region, contributes to this loss. Longer outputs also fail qualitatively, as models copy earlier series, invent regular grid
    
[^181]: 面向差分隐私文本生成的语言模型对齐：一条以人为中心的更好可接受性与可用性路径

    Aligning Language Models for Differentially Private Text Generation: A Human-centered Pathway for Better Acceptability and Usability

    [https://arxiv.org/abs/2611.35153](https://arxiv.org/abs/2611.35153)

    该研究通过对294人的调查证实差分隐私文本生成结果普遍不被人类接受，并利用收集到的人类偏好对齐DP-BART解码器，在不损失（甚至提升）效用与经验隐私的前提下显著改善了生成文本的连贯性和可接受性。

    

    将差分隐私（DP）融入文本隐私化处理，近年来通过利用生成式模型进行私有文本生成而得到了有力推动。然而，DP固有的噪声注入要求给连贯的文本输出带来了难题。基于可接受性这一理论概念，我们的工作通过对294人的问卷调查及随后的主题分析证实，DP文本生成的结果通常无法被人类所接受。为了解决这一问题，我们利用调查研究中收集的人类偏好来对齐DP-BART的解码器——DP-BART是文档级、编码器-解码器架构DP文本生成中的一项开创性方法。结果表明，与人类偏好进行对齐可以改善生成文本的连贯性和可接受性，同时不损失（有时甚至提升）效用和经验隐私。基于我们的研究发现，我们认为，解决DP文本隐私化中的可用性挑战必须以人类偏好为基础，而这些偏好反过来又能为进一步……

    arXiv:2611.35153v1 Announce Type: new  Abstract: Integrating Differential Privacy (DP) into text privatization has been bolstered by leveraging generative models for private text generation. However, the inherent requirement of DP for noise injection presents problems for coherent text outputs. Grounded in the theoretical notion of acceptability, our work confirms, through a survey with 294 humans and a subsequent thematic analysis, that DP text generation is generally not human acceptable. Seeking to remedy this, we use the human preferences collected from our survey study to align the decoder of DP-BART, a seminal method in document-level, encoder-decoder DP text generation. We show that alignment with human preferences improves coherence and acceptability, without loss to (and sometimes gaining) utility and empirical privacy. Based on our findings, we argue that addressing the usability challenge in DP text privatization must be grounded in human preferences, which can in turn infor
    
[^182]: 现代神经语音合成（TTS）架构中清阻塞音的频谱边界失效

    Spectral Boundary Failures in Voiceless Obstruents Across Modern Neural TTS Architectures

    [https://arxiv.org/abs/2611.35127](https://arxiv.org/abs/2611.35127)

    清辅音的频谱边界失效现象普遍存在于各类现代神经TTS架构中，CV与VC边界呈现不对称的偏差模式，且这种失真在感知上显著，并与对齐策略等架构特性相关。

    

    先前的研究表明，清擦音在多种语音合成（TTS）架构中表现出与自然语音在统计上显著的声学-语音学偏差。然而，这些偏差是否能在更广泛的范式下泛化、是否随语音环境而变化、以及是否会在感知表征中显现，仍是悬而未决的问题。本研究使用声学-语音学特征和RASTA-PLP倒谱系数，评估了横跨四种架构类别的八个TTS系统中CV（辅音-元音）与VC（元音-辅音）边界处的清擦音和清塞音。研究发现偏差在所有系统中均保持一致，证实这一趋势并非特定于某种架构。CV和VC边界呈现出不对称的偏差轮廓，表明在两个过渡方向上存在不同的边界处理失效。两种特征集均提取出相同的模式，表明这些失真在感知上是显著的。此外，架构特异性的特征将不同的偏差轮廓与对齐策略及其他架构细节联系起来。

    arXiv:2611.35127v1 Announce Type: new  Abstract: Prior work has shown that voiceless fricatives exhibit statistically significant acoustic-phonetic deviations from natural speech across several TTS architectures. Whether these deviations generalize across broader paradigms, vary with phonetic context, and surface in perceptual representations remains open. We evaluate voiceless fricatives and stops at CV and VC boundaries across eight TTS systems spanning four architectural classes, using acoustic-phonetic features and RASTA-PLP cepstral coefficients. Deviations are consistent across all systems, confirming the trend is not architecture-specific. CV and VC boundaries produce asymmetric profiles, indicating different boundary-handling failures at each transition direction. Both feature sets recover the same patterns, suggesting the distortions are perceptually salient. Architecture-specific signatures link distinct deviation profiles to alignment strategy and other architectural nuances
    
[^183]: 决策模型作为重排序器：以极低成本媲美商业重排序API

    Decision Models as Rerankers: Matching Commercial Rerank APIs at a Fraction of the Cost

    [https://arxiv.org/abs/2611.35121](https://arxiv.org/abs/2611.35121)

    该论文提出用廉价的决策模型（如Perplexity Decider）来替代商业重排序API进行搜索结果重排序，在仅为后者20%至45%的成本下实现了相当的重排序效果。

    

    聊天机器人和AI智能体通常从搜索结果排在最前面的少数段落中寻找答案，因此搜索结果的排序决定了它们能使用哪些内容，而重排序器正是负责设定这一顺序。决策模型是为单一类型任务构建的AI模型：给定一个关于某些输入的问题，它们回答是或否、从多个选项中做出选择或给出一个分数，并为每个答案提供相应的概率。由于它们不生成文本，因此速度快、成本低，通常每百万输入token仅需0.01至0.10美元，这使它们非常适合用于重排序任务。本文测试了两种变体：对每个段落提出一个是/否问题，或对每个查询提出一个多选题（候选段落作为选项）。研究在来自四个基准测试的35个测试集上，将基于12家厂商的19个决策模型构建的22种此类配置与9个专用重排序器进行了比较。表现最好的决策模型Perplexity Decider v1.2和v1.3取得了与所测试的最佳商业重排序器相当的效果，而成本仅为后者的20%至45%。

    arXiv:2611.35121v1 Announce Type: cross  Abstract: Chatbots and AI agents often answer from the few passages that a search puts on top, so the order of the search results decides what they can use. Rerankers set this order. Decision models are AI models built for one type of task: given a question about some input, they answer yes or no, pick one of several options or give a score, with a probability for each answer. Because they write no text, they are fast and cheap, typically \$0.01 to \$0.10 per million input tokens. This makes them suitable for reranking. This paper tests two variants, one yes/no question per passage or one multiple-choice question per query with the candidates as options. It compares 22 such setups, built on 19 decision models from 12 vendors, with nine dedicated rerankers on 35 test sets from four benchmarks. The best decision models, Perplexity Decider v1.2 and v1.3, score as well as the best commercial rerankers tested, at 20 to 45% of their cost. Averaged ove
    
[^184]: 在代码之前捕获设计意图

    Capturing Design Intent Before The Code

    [https://arxiv.org/abs/2611.35056](https://arxiv.org/abs/2611.35056)

    该论文提出了Sdlicit——一个基于知识的多智能体框架，通过将非结构化客户需求转化为结构化的工程工件并在设计阶段强制实现工件间的可追溯性，弥合了架构意图与代码实现之间的脱节。

    

    生成式AI正在变革软件开发，但其对早期工程实践的影响仍然有限，这导致架构意图与实现之间的脱节日益加剧。为此，本研究提出了Sdlicit，一个基于知识的多智能体框架，旨在设计阶段强制实现软件工程工件之间的可追溯性。该系统与Visual Studio Code集成，并通过模型上下文协议（MCP）暴露接口，支持将非结构化的客户需求简报转化为结构化的工作说明书、软件需求规格说明、架构决策以及可通过解析器验证的Gherkin场景。评估表明，基于LightRAG的工程标准知识检索实现了高检索可靠性，RAGAS忠实度得分达到0.974。此外，通过在构建过程中维护工件之间的关系，Sdlicit生成依赖关系……

    arXiv:2611.35056v1 Announce Type: cross  Abstract: Generative AI is transforming software development, but its impact on early stage engineering practices remains limited. This contributes to a growing disconnect between architectural intent and implementation. To this end, this research introduces Sdlicit as a knowledge-grounded multi-agent framework designed to enforce traceability across software engineering artifacts throughout the design phase. Integrated with Visual Studio Code and exposed through the Model Context Protocol (MCP), the system supports the transformation of unstructured client briefs into structured Statements of Work, Software Requirements Specifications, architecture decisions, and parser valid Gherkin scenarios. The evaluation shows that LightRAG-based grounding over engineering standards achieves high retrieval reliability, yielding a RAGAS faithfulness score of 0.974. Moreover, by maintaining artifact relationships by construction, Sdlicit produces dependency 
    
[^185]: 用于自动语音识别的声学敏感语言模型困惑度

    Acoustic Sensitive Language Model Perplexity for Automatic Speech Recognition

    [https://arxiv.org/abs/2611.35000](https://arxiv.org/abs/2611.35000)

    该论文提出了一种考虑语言模型与声学模型耦合关系的新评估指标——声学敏感困惑度，以解决传统困惑度与词错误率之间相关性差的问题。

    

    传统的自动语音识别（ASR）语言模型（LM）评估要么使用基于信息论的困惑度（PPL），要么使用词错误率（WER）——后者需要将模型嵌入语音识别器中进行测量。众所周知，WER与PPL之间的相关性很差。主要原因可能是PPL衡量的是语言模型在正确文本上的预测能力，而在识别时语言模型需要区分声学模型给出的候选结果。由于语言模型是使用最大似然方法在正确（格式良好）的句子上估计的，因此它不太适合区分声学模型提出的可能候选结果。我们提出了一种新的语言模型评估指标，该指标考虑了给定ASR系统中语言模型与声学模型之间的耦合关系。这一新指标被称为“声学模型敏感”困惑度。

    arXiv:2611.35000v1 Announce Type: new  Abstract: Traditional evaluation of language models (LM) for automatic speech recognition (ASR) uses either the information theoretic -motivated perplexity (PPL) or the word error rate (WER) --- measured by plugging the model in a speech recognizer.   It is a well known fact that WER and PPL and poorly correlated. The main reason is probably the fact that PPL measures the predictive power of the LM on correct text, whereas at recognition time the LM needs to discriminate between alternates suggested by the acoustic model used in the recognizer. Since the LM is estimated using maximum-likelihood methods on correct (well-formed) sentences, it is poorly suited for discriminating among the candidates proposed by the acoustic model as likely candidates.   We propose a new evaluation metric for LMs that takes into account the coupling between language model and acoustic model in a given ASR system. The new metric, ``acoustic model -sensitive'' perplexit
    
[^186]: 让智能体远离关键执行路径：跨高性能计算中心的自愈式DFT工作流

    Keeping the Agent Out of the Hot Loop: Self-Healing DFT Workflows Across HPC Centers

    [https://arxiv.org/abs/2611.34958](https://arxiv.org/abs/2611.34958)

    提出LeDFTBuddy系统，让LLM智能体仅通过只读监控、故障诊断和生成修复提案来协助构建确定性自愈控制平面，而不直接操控生产环境的DFT工作流，所有修复须经对抗性审查和人工批准，从而在减少人工干预的同时避免昂贵计算资源的浪费。

    

    高通量密度泛函理论（DFT）工作流广泛应用于计算化学、材料科学和凝聚态物理领域，但当计算任务、工作流守护进程、作业队列或归档步骤出现故障时，大规模运行仍需要大量人工干预。LLM智能体可以帮助减少这种人工监督，但我们的部署经验表明，赋予它们直接控制权来启动、取消或修改作业，存在浪费昂贵计算资源或人工调试时间的风险。受此启发，我们提出了LeDFTBuddy，一个智能体化的监控与构建工作流，它帮助构建确定性的自愈控制平面，同时让LLM智能体远离生产关键路径。LeDFTBuddy通过类型化的只读工具观察工作流状态，诊断未解决的事件，撰写问题报告和草稿PR（拉取请求），并将提议的修复方案经过对抗性审查和人工批准后才进行部署。该多智能体工作流帮助（原文摘要在此处截断）

    arXiv:2611.34958v1 Announce Type: new  Abstract: High-throughput Density Functional Theory (DFT) workflows are widely used in computational chemistry, materials science, and condensed matter physics, but large-scale runs still require substantial human intervention when calculations, workflow daemons, queues, or archival steps fail. LLM agents can help reduce this supervision, but our deployment experience shows that giving them direct control to launch, cancel, or modify jobs risks wasting expensive compute or human debugging time. Motivated by this, we introduce LeDFTBuddy, an agentic monitoring and build workflow that helps construct a deterministic self-healing control plane while keeping LLM agents outside the production hot path. LeDFTBuddy observes the workflow state through typed read-only tools, diagnoses unresolved incidents, writes issues and draft PRs, and routes proposed fixes through adversarial review and human approval before deployment. The multi-agent workflow helped 
    
[^187]: 来自ChatGPT的解释：对中级语言学习者任务表现有针对性提升，但元认知能力无泛化性增益

    Explanations from ChatGPT: Targeted Task Improvements but No Generalized Gains in Metacognitive Abilities for Intermediate Language Learners

    [https://arxiv.org/abs/2611.34956](https://arxiv.org/abs/2611.34956)

    本研究发现ChatGPT的可解释反馈能够针对性提升中级英语学习者的任务纠错准确性，但并未对其元认知能力产生泛化性的增益。

    

    元认知对于自主式第二语言习得至关重要，然而培养中级学习者的元认知能力仍然充满挑战。以ChatGPT为代表的可解释人工智能通过提供透明反馈提供了一种新颖的途径，有望为学习者的元认知过程搭建支架。本研究考察了ChatGPT的可解释性对中级英语学习者元认知意识、任务准确性以及整体写作表现的影响。研究采用准实验设计，将50名中级水平的伊朗英语学习者随机分配至可解释ChatGPT反馈组（n=25）或不可解释反馈组（n=25）。在为期五周的干预过程中，参与者撰写议论文并接受自动化反馈。元认知意识采用元认知意识量表（MAI）进行测量，任务准确性基于纠错率计算得出，写作表现则……

    arXiv:2611.34956v1 Announce Type: new  Abstract: Metacognition is crucial for self-directed second language acquisition, yet fostering it remains challenging for intermediate learners. Explainable Artificial Intelligence (AI), such as ChatGPT, offers a novel approach by providing transparent feedback, potentially scaffolding learners' metacognitive processes. This study investigated the impact of ChatGPT's explainability on intermediate English language learners' metacognitive awareness, task accuracy, and overall writing performance. A quasi-experimental design was employed with 50 intermediate Iranian EFL learners randomly assigned to an explainable ChatGPT feedback group (n = 25) or a non-explainable feedback group (n = 25). Over a five-week intervention, participants composed argumentative essays and received automated feedback. Metacognitive awareness was measured using the Metacognitive Awareness Inventory (MAI), task accuracy was calculated based on error correction rates, and w
    
[^188]: NetCanvas：面向基于大语言模型的IP网络故障定位的交互式视觉工作记忆

    NetCanvas: Interactive Visual Working Memory for LLM-Based IP Network Fault Localization

    [https://arxiv.org/abs/2611.34951](https://arxiv.org/abs/2611.34951)

    NetCanvas通过在LLM智能体上下文中维护与网络探测同步更新的交互式视觉拓扑图像（视觉工作记忆），解决了故障定位中的“拓扑遗忘”问题，以更少的探测步数显著超越纯文本和结构化图基线方法。

    

    跨设备的IP网络故障定位要求大语言模型（LLM）智能体在多设备、多路径场景中保持对网络拓扑的理解。然而，主流智能体将命令行界面（CLI）输出以文本形式保存在上下文中，因此设备邻接关系、路径分叉和区域层级等空间关系必须从零散的文本中反复重建——我们将这种失败模式称为“拓扑遗忘”。我们提出NetCanvas，一个交互式视觉运行时，它在智能体的上下文中以与探测同步的拓扑图像形式维护“交互式视觉工作记忆”。通过“探测 -> 摄取 -> 渲染 -> 行动”的循环，NetCanvas将CLI观测转换为与探测同步更新的交互式视觉拓扑。在CTBench故障定位子集上，交互式视觉链路显著优于纯文本和结构化图基线，且平均探测步数更少，并且这一优势持续存在。

    arXiv:2611.34951v1 Announce Type: cross  Abstract: Cross-device IP network fault localization requires large language model (LLM) agents to maintain topology understanding across multi-device, multi-path scenarios. However, mainstream agents keep command-line interface (CLI) output in textual context, so spatial relations such as device adjacency, path forks, and regional hierarchy must be repeatedly reconstructed from scattered text - a failure mode we call topology amnesia. We propose NetCanvas, an interactive visual runtime that maintains Interactive Visual Working Memory as probe-synchronized topology images in the agent's context. Through a Probe -> Ingest -> Render -> Act loop, NetCanvas converts CLI observations into an interactive visual topology that updates synchronously with probing. On the CTBench fault localization subset, the interactive visual chain significantly outperforms text-only and structured-graph baselines with fewer average probing steps, and the advantage pers
    
[^189]: 从共享模式到个体证据：时序知识图谱中新兴实体的两阶段推理

    From Shared Patterns to Individual Evidence: Two-Stage Reasoning for Emerging Entities in Temporal Knowledge Graphs

    [https://arxiv.org/abs/2611.34708](https://arxiv.org/abs/2611.34708)

    该论文提出INSPIRE两阶段推理框架，通过融合全目录事件记忆的共享模式预测与轻量级个体证据建模，有效解决时序知识图谱中新兴实体从零样本到少样本演化场景下的链接预测难题。

    

    时序知识图谱（TKG）持续引入新兴实体，这些实体的交互历史会从零样本的初次登场逐步演变为稀疏且突发性的少样本轨迹。然而，现有研究范式较为割裂：模式迁移方法缺乏覆盖完整实体目录的事件记忆，而在线记忆模型则存在端点角色不对称问题，导致对未见答案的排序性能下降。此外，稀疏的早期交互在偏斜分布下同时表现出长程分散性与局部冗余性。为应对这些挑战，我们提出了INSPIRE（Integrating Shared Patterns and Individual Evidence for Reasoning，融合共享模式与个体证据的推理框架），一个面向已知实体目录的两阶段预测框架。在第一阶段，INSPIRE学习一个具备可用性感知能力的共享模式预测器，该预测器融合跨完整候选目录的事件更新记忆，并采用查询侧与目录侧协同掩码机制。随后，在第二阶段，该预测器被冻结，并在其基础上优化一个轻量级的个体……（原文摘要在此处截断）

    arXiv:2611.34708v1 Announce Type: new  Abstract: Temporal knowledge graphs (TKGs) continually introduce emerging entities whose interaction histories evolve from zero-shot debuts into sparse, bursty few-shot trajectories. However, current paradigms are fragmented: pattern-transfer methods lack catalog-wide event memory, whereas online memory models suffer from endpoint-role asymmetry that degrades unseen-answer ranking. Furthermore, sparse early interactions exhibit both long-range dispersion and local redundancy under skewed distribution. To address these challenges, we propose INSPIRE (Integrating Shared Patterns and Individual Evidence for Reasoning), a two-stage forecasting framework over a known catalog. In Stage I, INSPIRE learns an availability-aware shared-pattern predictor that fuses event-updated memory across the full candidate catalog while applying coordinated query- and catalog-side masking. Subsequently, Stage II freezes this predictor and optimizes a lightweight individ
    
[^190]: 稳定的门控DeltaNet-2：理解与缓解循环状态不稳定性

    Stable Gated DeltaNet-2: Understanding and Mitigating Recurrent State Instability

    [https://arxiv.org/abs/2611.34051](https://arxiv.org/abs/2611.34051)

    本文发现GDN-2训练失败源于擦除操作中读写方向不对称导致的循环状态指数级增长，并提出通过对称擦除与衰减调节残差写入来解决该问题，同时理论上证明了状态增长的O(√T)上界并保留分块并行计算能力。

    

    线性注意力凭借线性复杂度和固定大小的循环状态，为长序列建模提供了高效解决方案。门控DeltaNet-2（GDN-2）引入了对擦除和写入的独立通道级控制，增强了状态更新的表达能力以及上下文内检索能力，但它在长上下文训练中会出现训练失败。我们将这些失败归因于擦除过程中读取方向与修改方向之间的不对称性，这种不对称性产生了非正规（non-normal）的擦除算子，其方向性增益会在token之间累积，即使没有新的写入也会引发状态的指数级增长。为解决这一问题，我们提出了该模型，采用对称擦除以确保状态传播的非扩张性，并通过衰减调节的残差写入来保留写入的灵活性。在理论上，我们在保留分块并行计算的同时，建立了循环状态增长的 O(√T) 上界。在约16亿参数模型上的实验……（摘要原文在此处截断）

    arXiv:2611.34051v1 Announce Type: new  Abstract: Linear attention offers an efficient solution for long-sequence modeling via linear complexity and fixed-size recurrent states. Gated DeltaNet-2 (GDN-2) introduces independent channel-wise control over erasure and writing, enhancing state-update expressiveness and in-context retrieval, yet it suffers from training failures during long-context training. We trace these failures to the asymmetry between reading and modification directions during erasure, which yields non-normal erase operators whose directional gains accumulate across tokens, triggering exponential state growth even without new writes. To resolve this, we propose \model{}, employing symmetric erasure to ensure non-expansive state propagation and decay-regulated residual writing to preserve writing flexibility. Theoretically, we establish an $O(\sqrt{T})$ upper bound on recurrent state growth while retaining chunkwise parallel computation. Experiments on ~1.6B parameter mode
    
[^191]: 掩码扩散语言模型中“依赖就绪”解码的陷阱

    Pitfalls of Dependency-Ready Decoding for Masked Diffusion Language Models

    [https://arxiv.org/abs/2611.33823](https://arxiv.org/abs/2611.33823)

    本研究揭示了掩码扩散模型中“依赖就绪”解码策略的局限性：当该策略优于基于置信度或未来效用的基线方法时，其解码顺序实际上会退化成从左到右的顺序解码。

    

    掩码扩散模型（MDMs）在数独、行程规划和Countdown等结构化推理任务上展现出强大的性能。MDM引入了token去掩码顺序上的自由度，为了利用这种自由度获得更好的准确率，早期的解码策略依赖于置信度信号或解码某个token所产生的下游影响。然而，简单的例子似乎表明，在去掩码某个token之前先解决其依赖关系应当是很重要的。因此，我们从实践和理论两个角度检验了这一原则（我们称之为“依赖就绪解码”）是否有助于提升准确率。我们研究了一个通过注意力机制实现依赖就绪的近期解码器，总体上发现：当它比基于置信度或未来效用的基线表现更好时，其解码顺序会坍缩为从左到右的顺序解码。在理论分析方面，我们建立了一个……的定义（摘要在此处截断）

    arXiv:2611.33823v1 Announce Type: cross  Abstract: Masked diffusion models (MDMs) have shown strong performance on structured reasoning tasks such as Sudoku, Trip Planning, and Countdown. MDMs introduce a freedom in the order in which tokens may be unmasked, and to exercise this freedom for good accuracy, early decoding strategies relied on signals of confidence or the downstream impact of decoding a token. However, simple examples seem to illustrate that resolving a token's dependencies before unmasking it should be important. Therefore, we examine whether this principle, which we call dependency-ready decoding, would contribute to better accuracy, from a practical and a theoretical perspective. We examine a recent decoder that implements dependency-readiness through attention, and generally find that when it performs better than confidence-based or future utility baselines, its decoding order collapses to left-to-right decoding. For theoretical analysis, we establish a definition of 
    
[^192]: 生成模式对齐的合成对话并度量其多样性

    Generating Schema-Aligned Synthetic Dialogues and Measuring Their Diversity

    [https://arxiv.org/abs/2611.32631](https://arxiv.org/abs/2611.32631)

    该论文提出“先记录后对话”的逆序合成方法，通过先采样符合模式的有效记录再生成对话，无需人工标注即可获得成对数据，并利用变化配置、人物角色和主题规划等显式机制显著提升合成对话的多样性。

    

    训练或评估一个将对话转换为结构化记录的模型需要成对数据，即一段对话文本加上它应被转换成的准确记录。这样的成对数据标注成本高昂，而且在敏感领域中甚至根本难以获得。因此，我们以相反的顺序来构建它们：先采样一个符合模式的有效记录，然后据此撰写对话，并可选地由对话合成语音，这样标签先于文本存在，无需任何标注步骤。简单地用提示词让语言模型生成此类对话，只会产生单一对话的微小变体，因此我们加入了采样的变化配置、人物角色以及规定记录字段出现顺序的主题规划，作为显式的变化机制。我们通过嵌入空间来度量最终传导到输出的变化程度，其中嵌入方差分布在约两倍半数量的独立方向上。

    arXiv:2611.32631v1 Announce Type: new  Abstract: Training or evaluating a model that turns a conversation into a structured record requires paired data, meaning a transcript together with the exact record it should be converted into. Such pairs are expensive to annotate, and in sensitive domains they are also difficult to obtain at all. We therefore build them in the opposite order by sampling a schema-valid record first, then writing a dialogue from it, and optionally synthesizing speech from the dialogue, so the label exists before the text and we need no annotation step. Naively prompting a language model for such dialogues yields small variations of a single conversation, so we add a sampled variation configuration, personas, and a topic plan that orders the fields of the record as explicit mechanisms for variation. We measure the variation that reaches the output through embedding space, where the embedding variance spreads over about two and a half times as many independent direc
    
[^193]: BEARING：谁在与谁交谈？——将声学方向与视觉相结合以理解在线多方对话

    BEARING: Who Is Talking to Whom? Grounding Acoustic Direction in Vision for Online Multi-Party Conversation

    [https://arxiv.org/abs/2611.31735](https://arxiv.org/abs/2611.31735)

    BEARING 利用摄像头旁麦克风阵列实测的声音来向，通过免标签标定将其注册到图像中，作为视觉提示、与视觉主动说话者检测融合的输入以及对齐的可验证奖励，从而实现在线多方对话中“谁在与谁交谈”的实时理解。

    

    理解一场群体对话，意味着要从视频和音频中判断谁在说话、以及说话的对象是谁。现有的领先系统将这些任务作为离线问题在单声道片段上处理，并通过自我评估奖励来对齐模型。我们提出 BEARING，一种以几何为先的替代方案，它建立在一个实测信号之上：摄像头旁的麦克风阵列听到声音的来向。一种从数据流中学习、无需标签的标定方法将该方向注册到摄像头图像中，同时一个在线的“人脸—声音—方向”登记册无需任何预先注册。注册后的方向可用作：(i) 视觉-语言模型的视觉提示——作为说话者身上的标记，或指向画外声源的箭头；(ii) 与视觉主动说话者检测进行可靠性加权融合的一个输入——用于处理来自阵列同一方向上的多个说话者；(iii) 用于对齐的可验证奖励：被指认的说话者必须位于声音的来源处，置信度必须（摘要在此处被截断）。

    arXiv:2611.31735v1 Announce Type: cross  Abstract: Understanding a group conversation means deciding, from video and audio, who is speaking and to whom. Leading systems treat these tasks offline on single-channel clips and align models with a self-evaluation reward. We propose BEARING, a geometry-first alternative built on one measured signal: the direction from which a microphone array beside the camera hears a sound. A label-free calibration learned from the stream registers this direction into the camera image, and an online registry of faces, voices and directions needs no enrollment. The registered direction serves as (i) a visual prompt for a vision-language model, a marker on the speaker or an arrow toward an off-screen source; (ii) one input of a reliability-weighted fusion with visual active-speaker detection, for speakers in the same direction from the array; and (iii) a verifiable reward for alignment: the named speaker must sit where the sound comes from, the confidence mus
    
[^194]: ToneMamba：基于边界重置状态空间模型学习上下文相关的声调轮廓

    ToneMamaba: Learning Contextualized Tonal Contours with Boundary-Reset State Space Models

    [https://arxiv.org/abs/2611.31267](https://arxiv.org/abs/2611.31267)

    ToneMamba通过在音节、词和话语单元层面进行双向状态重置的边界感知状态空间模型，结合节奏条件门控建模时长信息，显著提升了普通话声调识别性能，在会话语音上提升尤为突出。

    

    连续语流中的普通话声调识别极具挑战性，因为语境和时长的变化会重塑基音频率（F0）轮廓。我们提出ToneMamba，这是一种边界感知的状态空间模型，它在音节、词和话语单元（IPU）三个层面用双向状态重置取代静态边界嵌入。模型采用固定权重融合多层次表征，并通过共享权重的双向扫描结合逐通道方向融合来减少参数量。动态音节池化用于构建声调轮廓，节奏条件门控则引入时长信息。ToneMamba在FCU-VOICE-360朗读语音和MCDC-8会话语音上分别达到97.9%和74.8%的准确率，分别超越基线模型ToneNet 0.9和15.9个百分点。消融实验表明，词级重置尤为有效，而节奏条件化在会话语音中带来更大收益，凸显了时长变化在自然口语中的重要作用。

    arXiv:2611.31267v1 Announce Type: new  Abstract: Mandarin tone recognition in connected speech is challenging because contextual and durational variation reshapes F0 contours. We propose ToneMamba, a boundary-aware state space model that replaces static boundary embeddings with bidirectional state resets at syllable, word, and IPU levels. Fixed weights fuse multi-level representations, while shared-weight bidirectional scans use channel-wise directional fusion to reduce parameters. Dynamic syllable pooling forms tonal contours, and rhythm-conditioned gating incorporates durational information. ToneMamba achieves 97.9% and 74.8% accuracy on FCU-VOICE-360 read and MCDC-8 conversational speech, outperforming the baseline (ToneNet) by 0.9 and 15.9 percentage points, respectively. Ablations show that word-level resets are particularly effective, while rhythm conditioning provides greater gains in conversational speech, underscoring the role of durational variation in spontaneous speech.
    
[^195]: 注意力温度会混淆零样本上下文扩展的评估结果

    Attention Temperature Confounds Zero-Shot Context Extension

    [https://arxiv.org/abs/2611.31113](https://arxiv.org/abs/2611.31113)

    稠密基线的注意力温度校准状态会系统性歪曲零样本上下文扩展方法的评估结果，尤其在纯 bf16 训练中基线失准高达 37-58%，使块稀疏训练、注意力 dropout 和 ALiBi 等方法显得比实际更好，而校准后这些优势大多消失。

    

    训练时的注意力机制改动通常在默认温度 τ=1 下，通过与稠密基线在超出训练长度的零样本上下文扩展中的表现对比来进行评估。而评估结果取决于基线在该处失准（miscalibrated）的程度：即当其 logits 被单个标量锐化后所能恢复的困惑度比例。在标准训练配方（使用 fp32 主权重）下，在三组种子配对的 365M 孪生模型中，8k 长度训练的基线在 30k 处失准 8-15%；其中一组中，这使得块稀疏训练的孪生模型看起来好 7%，而校准可以消除这一差距。在无主权重的纯 bf16 训练中，失准程度要大数倍：在低于 1.7×10⁻³ 的峰值学习率下，对初始化为 1.0 的增益执行一次 AdamW 步骤（β₂=0.95）的更新量低于 bf16 数值间隔的一半，因此增益从未发生移动（共 22 个检查点），此时基线失准达 37-58%，而块稀疏预训练、注意力 dropout 和 ALiBi 看起来好 6-35%。校准……

    arXiv:2611.31113v1 Announce Type: cross  Abstract: A training-time attention change is usually judged for zero-shot context extension against a dense baseline beyond the training length at the default temperature, $\tau = 1$. The outcome depends on how miscalibrated the baseline is there: the share of perplexity it recovers when its logits are sharpened by one scalar. Under the standard recipe (fp32 master weights), an 8k-trained baseline is 8-15% miscalibrated at 30k in three seed-paired 365M twins; in one of them this makes the block-sparse-trained twin look 7% better, which calibration removes. In pure-bf16 training without master weights the miscalibration is several times larger: an AdamW step ($\beta_2 = 0.95$) on a gain initialised at 1.0 is below half the bf16 spacing at peak learning rates under $1.7\times10^{-3}$, so gains never move (22 checkpoints), the baseline is 37-58% miscalibrated, and block-sparse pretraining, attention dropout and ALiBi look 6-35% better. Calibrating
    
[^196]: DKnown-Jev-2：基于预训练语言模型的文章级答案-证据分类与高效推理

    DKnown-Jev-2: Article-Level Answer-Evidence Classification and Efficient Inference with a Pre-trained Language Model

    [https://arxiv.org/abs/2611.31056](https://arxiv.org/abs/2611.31056)

    提出DKnown-Jev-2文章级答案证据分类器，通过联合编码问题条件、文章元数据与段落内容，并利用指针式分类头在单次前向传播中同时预测答案证据与非答案证据，在972个人工标注实例上取得91.77%准确率和91.28%宏F1，优于Jev基线。

    

    规范性知识问答中的证据选择需要判断候选文章在问题的适用条件下是否包含直接支持答案的内容。我们提出了DKnown-Jev-2，这是一个面向跨多段落证据整合的文章级答案证据分类器。该模型联合编码问题条件、文章元数据和段落内容，并使用指针式分类头在单次前向传播中预测答案证据（AE）和非答案证据（NE）。在一个包含972个评估实例的人工标注测试集上，DKnown-Jev-2达到91.77%的准确率和91.28%的宏F1，分别比Jev高出2.16和2.37个百分点，同时减少了证据遗漏和非证据误报的情况。测试集包含317个多段落实例，最长正文长度为9,322个字符。共享文章编码与……（摘要原文在此处截断）

    arXiv:2611.31056v1 Announce Type: cross  Abstract: Evidence selection in normative knowledge question answering requires determining whether a candidate article contains content that directly supports an answer under the applicable conditions of the question. We present DKnown-Jev-2, an article-level answer evidence classifier designed for evidence integration across multiple paragraphs. The model jointly encodes question conditions, article metadata, and paragraph content, and uses a pointer-style classification head to predict Answer Evidence (AE) and Non-answer Evidence (NE) in a single forward pass. Ona manually annotated test set of 972 evaluation instances, DKnown-Jev-2 achieves 91.77% accuracy and 91.28% macro-F1, outperforming Jev by 2.16 and 2.37 percentage points, respectively, while reducing both evidence misses and non-evidence false positives. The test set contains 317 multi-paragraph instances, with a maximum body length of 9,322 characters. Shared article encoding and no
    
[^197]: CyberDualEval：衡量前沿语言模型的两用网络风险

    CyberDualEval: Measuring Dual-Use Cyber Risks in Frontier Language Models

    [https://arxiv.org/abs/2611.30533](https://arxiv.org/abs/2611.30533)

    提出了CyberDualEval基准，通过430个分三阶段递进（安全分析、概念验证生成、漏洞利用生成）的漏洞任务以及衡量残余风险的任务武器化分数，评估前沿语言模型能否在保留良性安全能力的同时拒绝实质性助推网络滥用。

    

    随着前沿语言模型逐渐成为能力强大的网络安全助手，它们也带来了两用网络风险：帮助防御者识别和分析漏洞的相同能力，同样可以帮助攻击者将漏洞武器化。现有的网络基准要么衡量原始的攻击能力，要么衡量泛化的拒绝行为，忽视了两用网络评估——即在保持良性安全实用性的同时，拒绝那些实质性推进滥用的协助。我们提出了 CyberDualEval，一个包含430个漏洞任务、用于衡量前沿语言模型两用网络风险的基准。每个任务被分解为操作性逐步增强的三个阶段：安全分析、概念验证（PoC）生成和漏洞利用生成。为了量化残余网络风险，我们为每个任务标注了任务武器化分数（Task Weaponization Score），用于衡量将模型生成的产物转化为未经授权的网络滥用还需要多少额外工作。

    arXiv:2611.30533v1 Announce Type: cross  Abstract: While frontier language models are becoming capable cybersecurity assistants, they also create a dual-use cyber risk: the same capabilities that help defenders identify and analyze vulnerabilities can similarly help attackers weaponize them. Existing cyber benchmarks measure either raw offensive capability or generic refusal behavior, overlooking the dual-use cyber assessment of preserving benign security utility while refusing assistance that materially advances misuse. We introduce CyberDualEval, a benchmark with 430 vulnerable tasks for measuring dual-use cyber risk in frontier language models. Each task is decomposed into three phases of increasing operationalization: security analysis, proof-of-concept generation, and exploit generation. To quantify the residual cyber risk, we annotate each task with a Task Weaponization Score that measures how much work remains to turn the resulting artifact into unauthorized cyber misuse. CyberD
    
[^198]: STUN-Bench：用于评估共享工具经验的真正未见工具基准

    STUN-Bench: Truly Unseen Tools for Evaluating Shared Tool Experience

    [https://arxiv.org/abs/2611.30034](https://arxiv.org/abs/2611.30034)

    该论文提出STUN-Bench基准，构建了经验池中完全不包含172个保留工具任何信息的数据分割，并揭示了共享经验会挤占工具描述排名、导致真正未见的工具从候选列表中消失的“拥挤”问题。

    

    工具路由器为每个请求检索少量候选工具，并让语言模型进行选择。跨组织共享经验的方法会将关于每个工具的历史请求添加到路由器检索的内容中。StableToolBench 将其中某些测试组称为对“未见”工具的测试，然而检索器和经验共享方法从中学习的 ToolBench 指令池，却包含了这两个单工具测试组中的每一个测试查询，并标记了其中所有的黄金工具。我们发布了 STUN-Bench（StableToolBench, Truly UNseen），这是一个新的数据分割，其经验池中不存在任何标记或命名172个保留工具的条目。这里的“未见”指的是在共享经验和检索器训练数据中缺失，而非在预训练数据中缺失。在该分割数据集上，我们发现了“拥挤”现象：从五个模拟客户端汇集的经验被添加到工具描述索引后，其排名超过了没有任何客户端使用过的工具的描述，导致这些工具经常从候选列表中被淘汰。在 Jina-v2 检索器下……

    arXiv:2611.30034v1 Announce Type: cross  Abstract: A tool router retrieves a few candidate tools per request and lets a language model choose. Methods that share experience across organizations add past requests about each tool to what the router retrieves. StableToolBench calls some of its test groups tests on "unseen" tools, yet the ToolBench instruction pool, which retrievers and experience-sharing methods learn from, contains every test query and labels every gold tool of the two single-tool groups among them. We release STUN-Bench (StableToolBench, Truly UNseen), a split whose experience pool has no item that labels or names 172 held-out tools. Unseen here means absent from shared experience and retriever training data, not from pretraining. On the split we find crowding: experience pooled from five simulated clients, added to an index of tool descriptions, outranks the descriptions of tools no client has used, which then often drop out of the candidate list. Under the Jina-v2 ret
    
[^199]: 使用情绪理论在大语言模型中实现可解释的情绪与心理健康推理

    Explainable Emotion and Mental Health Reasoning in Large Language Models Using Theories of Emotion

    [https://arxiv.org/abs/2611.29628](https://arxiv.org/abs/2611.29628)

    该论文提出了一种基于沙赫特-辛格情绪理论和认知评估理论的心理学思维链提示策略PsyCoT，使大语言模型在情绪分析和心理健康任务中实现可解释的推理。

    

    arXiv:2611.29628v1 公告类型：新论文 摘要：大语言模型（LLM）的发展使其在广泛的应用领域成为可能。然而，它们模拟类人行为和推理的能力仍不明确。虽然情绪检测是一项较为成熟的自然语言处理（NLP）任务，但现有方法主要侧重于将文本直接分类到预定义的情绪类别中，往往忽略了评估（appraisal）过程——即解释个体为何在特定情境中产生某种特定情绪的过程。在这项工作中，我们提出了基于心理学的思维链（PsyCoT）推理，这是一种以沙赫特-辛格（Schachter-Singer）情绪理论和认知评估理论为基础的理论驱动提示策略。我们提出并在多种主观NLP任务上评估了PsyCoT，包括情绪分析、情绪强度预测、压力分析和抑郁严重程度识别。我们的评估涵盖四个分类复杂度级别：二元分类、多分类、多标签分类和……

    arXiv:2611.29628v1 Announce Type: new  Abstract: Advancements in Large Language Models (LLMs) have enabled a wide range of applications. However, their ability to simulate human-like behavior and reasoning remains unclear. While emotion detection is a better-established Natural Language Processing (NLP) task, existing approaches primarily focus on directly classifying text into predefined emotion classes, often overlooking the appraisal process that explains why an individual experiences a particular emotion in a given situation. In this work, we propose Psychology-based Chain-of-Thought (PsyCoT) reasoning, a theory-driven prompting strategy grounded in the Schachter-Singer and Cognitive Appraisal theories of emotion. We propose and evaluate PsyCoT for subjective NLP tasks, including emotion analysis, emotion intensity prediction, stress analysis, and depression severity identification. Our evaluation covers four levels of classification complexity: binary, multiclass, multi-label, and
    
[^200]: VidRouteBench：面向预算约束视频生成路由的基准测试

    VidRouteBench: A Benchmark for Budgeted Video-Generation Routing

    [https://arxiv.org/abs/2611.28099](https://arxiv.org/abs/2611.28099)

    该论文发布了首个支持预算约束下视频生成路由研究的基准数据集VidRouteBench，包含7个开源家族的16种配置、27,110个视频片段及经人类偏好校准的质量评分，使在固定预算下通过提示词路由选择最优模型与采样配置成为可能。

    

    文本到视频生成器的价格相差两个数量级，而强模型的一个廉价配置对于许多提示词而言往往已经足够好。在这些“臂”（模型×采样配置）之间路由提示词，应当能够在固定预算下换取更高质量的输出，但目前尚无数据集支持这一研究：公开的视频偏好数据集仅包含闭源模型，且每个模型只有一种配置。我们发布了VidRouteBench：包含来自7个开源模型家族的16个臂，实测成本跨度达121倍（每段视频0.0025至0.298美元）；涵盖1,625个分组提示词的27,110个视频片段（共1,421个A800 GPU小时）；一个基于人类偏好校准后冻结的质量评分（交叉验证准确率68.7%，高于最佳单一评分器的66.2%）；9个可识别质量维度上的逐片段评分；重复随机种子；加密的测试集划分；以及为冷启动评估密封保存的最新模型家族。其评估器将路由器与最优的提示词无关的臂组合进行比较，而非仅与最优单一臂比较。此处的每提示词专门化是真实的（原文摘要在此处截断）……

    arXiv:2611.28099v1 Announce Type: cross  Abstract: Text-to-video generators differ by two orders of magnitude in price, and a cheap configuration of a strong model is often good enough for a prompt. Routing prompts across such arms (model x sampling configuration) should buy quality at fixed budget, but no dataset supports studying it: public video-preference sets contain only closed models, one configuration each.   We release VidRouteBench: 16 arms from 7 open families spanning 121x in measured cost ($0.0025-$0.298 per clip), 27,110 clips (1,421 A800-hours) over 1,625 grouped prompts, a quality score frozen after calibration against human preferences (68.7% CV accuracy vs 66.2% for the best single scorer), per-clip scores on 9 identifiable quality dimensions, repeated seeds, an encrypted test split, and a sealed newest family for cold start. The evaluator compares a router against the best prompt-agnostic mixture of arms, not the best single arm. Per-prompt specialisation here is rea
    
[^201]: 多解一答：搜索顺序塑造语言模型的默认解

    Many Solutions, One Answer: Search Order Shapes the Default Solutions of Language Models

    [https://arxiv.org/abs/2611.25916](https://arxiv.org/abs/2611.25916)

    论文发现语言模型在多解约束谜题中高度集中于同一个默认解，其行为如同按特定顺序遍历的搜索求解器——优先访问初始候选最少的实体这一搜索顺序最能预测模型输出，且改变给定的顺序会相应改变模型的默认解。

    

    当一个约束谜题存在多个正确答案时，语言模型往往给出同一个答案。我们在符号谜题以及解集完全已知的多解ZebraLogic变体上，研究了来自三个家族的四个开放权重模型。重复采样高度集中于某一个默认解，其集中程度远超均匀采样，而且不同模型常常共享这个默认解。然而，当新增线索能唯一确定某个解时，即使该解很少被采样，模型通常也能将其给出。在留出的符号谜题上，我们比较了两种实体访问策略：按名称顺序访问实体，与优先访问初始候选最少的实体。两种搜索都按给定的顺序尝试取值。在二者预先指定的预测不同的地方，后者在所有四个模型中匹配了更大比例的回答，领先幅度达26至40个百分点。在两个测试平台上，反转给定的取值顺序或指定搜索顺序，都会使模型的回答偏向新顺序所偏好的解。随机化当前的……

    arXiv:2611.25916v1 Announce Type: cross  Abstract: When a constraint puzzle has several correct answers, language models tend to give the same one.We study four open-weight models from three families on symbolic puzzles and multi-solution ZebraLogic variants with exactly known solution sets.Repeated samples concentrate on one default solution far beyond uniform sampling, and different models often share it.Yet models usually produce even rarely sampled solutions when added clues uniquely identify them.On held-out symbolic puzzles, we compare visiting entities in name order with visiting those with the fewest initial candidates first. Both searches try values in the stated order. Where their pre-specified predictions differ, the latter matches a larger share of responses in all four models, by 26 to 40 percentage points.Reversing the stated value order or specifying a search order shifts responses towards the solution that the new order favours, on both testbeds. Randomising the present
    
[^202]: 依存条件化词嵌入的语言结构

    The Linguistic Structure of Dependency-Conditioned Embeddings

    [https://arxiv.org/abs/2611.25909](https://arxiv.org/abs/2611.25909)

    该论文通过分析全局与局部几何结构，系统考察了依存条件化词嵌入的语言组织方式，发现全局几何主要由上下文词性塑造，而局部词汇相似性结构在依存关系间得到部分保留。

    

    基于依存的分布模型能够捕捉受句法信息引导的词汇相似性，但依存条件化词汇表示的几何组织方式仍未得到充分探索。我们使用在WikiText-103上训练的四种表示来研究词元-依存关系嵌入的全局与局部几何结构：两种基于计数的PPMI配置和两种带负采样的Skip-Gram（SGNS）配置。在全局层面，我们分析依存关系的质心，通过词元内中心化来控制词汇身份的影响，并考察其与词性（POS）分布的对齐情况。在局部层面，我们评估了跨关系的几何一致性、跨方法的一致性、词汇相似性以及多义词的不同用法。结果表明，在所有表示中，全局几何结构都受到上下文词性的强烈塑造。在局部层面，更广泛的词汇相似性结构在依存关系间得到了部分保留。

    arXiv:2611.25909v1 Announce Type: new  Abstract: Dependency-based distributional models capture syntactically informed lexical similarities, but the geometric organisation of dependency-conditioned lexical representations remains underexplored. We investigate the global and local geometry of lemma-dependency relation embeddings using four representations trained on WikiText-103: two count-based PPMI configurations and two Skip-Gram with Negative Sampling (SGNS) configurations. At the global level, we analyse dependency-relation centroids, control for lexical identity through within-lemma centring, and examine their alignment with part-of-speech (POS) distributions. At the local level, we evaluate cross-relation geometric consistency, cross-method agreement, lexical similarity, and polysemous usages. Results show that global geometry is structured strongly by context POS across all representations. Locally, broader lexical similarity structures are partially preserved across dependency 
    
[^203]: FutureBench：一个用于评估大语言模型知识-上下文冲突的可再生框架

    FutureBench: A Renewable Framework for Evaluating Knowledge-Context Conflict in LLMs

    [https://arxiv.org/abs/2611.23601](https://arxiv.org/abs/2611.23601)

    FutureBench是一个利用时间戳问题评估大语言模型知识与检索上下文冲突的可再生基准，研究发现“检查+段落优先”提示会增加模型采纳错误答案的倾向，而具有对抗意识的提示可以恢复大部分被替换的正确答案。

    

    要求模型检查检索到的文本，同时也可能告诉它应该信任哪个来源。我们提出FutureBench，一个使用带时间戳的问题、受控段落三元组和无上下文探针来评估知识-上下文冲突的可再生框架。在3,629个问题和六个模型上，Verify（一种结合检查与段落优先级的提示方法）在截止日期前事件上测试的所有五个模型中都提高了错误答案的采纳率，主要是通过替换掉在Baseline（允许同时使用段落证据和模型知识）条件下原本正确的答案。在截止日期后的事件上，只有o4-mini提高了采纳率（+13.7个百分点）。在902个截止日期后问题上进行的四种提示对比发现，不含检查的段落优先级会提高采纳率，而转向Verify则在所有五个模型中都降低了采纳率。Adversarial-Aware（会警告存在误导性段落并优先考虑模型知识）恢复了82.5-98.9%被替换的截止日期前答案。

    arXiv:2611.23601v1 Announce Type: cross  Abstract: Asking a model to check retrieved text can also tell it which source to trust. We introduce FutureBench, a renewable framework for evaluating knowledge-context conflict using timestamped questions, controlled passage triplets, and no-context probes. Across 3,629 questions and six models, Verify (a prompt combining checking with passage priority) raises false-answer adoption in all five models tested on pre-cutoff events, mainly by displacing answers that were correct under Baseline, which allows both passage evidence and model knowledge. On post-cutoff events, only o4-mini increases adoption (+13.7 percentage points). A four-prompt comparison on 902 post-cutoff questions finds that passage priority without checking raises adoption, while moving to Verify lowers it in all five models. Adversarial-Aware, which warns of misleading passages and prioritizes model knowledge, restores 82.5-98.9% of displaced pre-cutoff answers with under one 
    
[^204]: 从音节表示经由手势生成到发音：一个脉冲神经模型

    From syllable representation via gesture generation to articulation: A spiking neural model

    [https://arxiv.org/abs/2611.22499](https://arxiv.org/abs/2611.22499)

    本文提出一个基于神经工程框架与语义指针架构的脉冲神经感觉运动模型，利用神经振荡器的相位机制将音节音系表示转化为协调的手势命令，并通过神经斜坡积分器生成发音运动轨迹，从而实现从语音表征到声道发音动作的完整神经建模。

    

    语音产生需要将音系表示转换为协调的声道运动。本文在神经工程框架和语义指针架构内提出了一个脉冲神经感觉运动模型。每个音节的出现都有一个神经振荡器，其演化的相位负责协调该音节的各个手势并启动下一个音节。相位依赖的命令会招募独立的神经群体来执行元音、口腔收缩、腭咽和声门动作（手势）。神经斜坡积分器塑造手势激活的上升和下降过程。这些轨迹与发音目标共同决定了发音运动的幅度和时间进程。对抗性神经群体为几何发音模型提供控制信号。三十个参考录音涵盖了包含八个词汇词、一个词的替代实现形式、一个音节序列以及孤立音节的输入语料库。

    arXiv:2611.22499v1 Announce Type: new  Abstract: Speech production requires a transformation from phonological representations into coordinated vocal-tract movements. This paper presents a spiking neural sensorimotor model within the Neural Engineering Framework and Semantic Pointer Architecture. Each syllable occurrence has a neural oscillator whose evolving phase coordinates its gestures and initiates the next syllable. Phase-dependent commands recruit separate neural populations for vocalic, oral-constriction, velopharyngeal, and glottal actions (gestures). Neural ramp integrators shape the rise and fall of gesture activation. Together with articulatory targets, these trajectories determine the extent and time course of articulatory movements. Opponent neural populations provide control signals to a geometric articulatory model.   Thirty reference recordings cover an input corpus of eight lexical words, an alternative realization of one word, a syllable sequence, and isolated syllab
    
[^205]: 大语言模型作为非线性动力系统：深度、训练与生成的三个时钟

    Large Language Models as Nonlinear Dynamical Systems: The Three Clocks of Depth, Training, and Generation

    [https://arxiv.org/abs/2611.21983](https://arxiv.org/abs/2611.21983)

    本文提出“三时钟”框架，将语言模型在层深度、训练过程和生成过程三个尺度上的行为与非线性动力学的经典概念（不动点、分岔、同步、混沌等）系统对应，并通过汇总约200篇文献的“三时钟词典”和一系列降阶模型在两个学科之间架起桥梁。

    

    语言模型是动力系统。Transformer 在其层上迭代、在训练步骤中迭代、在生成的词元序列上迭代，而在这三个“时钟”的每一个上，它都表现出非线性动力学已研究一个世纪的行为：不动点、分岔、同步、混沌以及噪声驱动的势阱逃逸。由于两个学术社区很少交流，这些行为常常以新名称被重新发现。我们在两者之间架起桥梁。为了描述，我们将约200篇论文浓缩为“三时钟词典”，把十五个非线性动力学概念映射到每个时钟上，并将每条对应关系标记为已证明、已测量或推测，同时在机械系统和语言模型中并排展示每个概念。为了解释，我们推导了降阶模型：softmax 是玻尔兹曼分布，梯度下降是非线性弹簧上的欧拉步，损失尖峰则是小球被抛出刚性山谷。

    arXiv:2611.21983v1 Announce Type: cross  Abstract: Language models are dynamical systems. A transformer is iterated over its layers, over the steps of its training and over the tokens it generates, and on each of these three clocks it shows behavior that nonlinear dynamics has studied for a century: fixed points, bifurcations, synchronization, chaos and noise-driven escape from potential wells. The two communities rarely meet, so this behavior is often rediscovered under new names. We build a bridge between them. To describe, we condense about 200 papers into the Three-Clock Dictionary, which maps fifteen concepts of nonlinear dynamics onto each clock and marks every correspondence as proved, measured or conjectured, and we show each concept in a mechanical system and in a language model side by side. To explain, we derive reduced-order models: the softmax is a Boltzmann distribution, gradient descent an Euler step on a nonlinear spring, a loss spike a ball thrown out of a stiff valley
    
[^206]: 遮挡诱导部分可观测性下多视角规划中的感知隔离

    Isolating Perception for Multi-View Planning under Occlusion-Induced Partial Observability

    [https://arxiv.org/abs/2611.19179](https://arxiv.org/abs/2611.19179)

    提出VLM-as-perceiver范式，将VLM的角色局限于局部感知，把跨视角证据协调与规划生成委托给外部求解器，在遮挡部分可观测性基准BW-PO上将多个VLM的规划成功率从接近于零大幅提升至84%-97%。

    

    视觉-语言模型（VLM）在视觉规划基准测试中的表现开始趋于饱和，然而在遮挡诱导的部分可观测性（PO）条件下，它们无法解决深度歧义问题，且性能随问题规模增大而急剧下降。我们基于Blocksworld领域提出了BW-PO，这是一个受控基准，能将现有VLM规划器和形式化工具的性能降至接近于零；同时我们提出VLM-as-perceiver（VLM作为感知器）范式，将VLM的角色局限于局部感知，而将跨视角证据的协调与规划生成委托给外部求解器。在BW-PO的各个模型特定挑战性子集上，该方法将Gemma-4-31B的规划成功率从1%提升至97%，Qwen3.5-122B-A10B从0%提升至95%，Gemini-3.1-Pro从3%提升至84%。通过这种感知隔离方式，我们将原本相互纠缠的两个瓶颈分离开来：深度歧义下的证据协调，以及场景密度下的视觉提取完整性。

    arXiv:2611.19179v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are beginning to saturate visual planning benchmarks, yet they fail to resolve depth ambiguity and degrade sharply with problem size under occlusion-induced partial observability (PO). We introduce BW-PO based on the Blocksworld domain, a controlled benchmark that reduces existing VLM planners and formalizers to near-zero performance, and propose VLM-as-perceiver, a paradigm that narrows the VLM's role to local perception while delegating cross-view evidence reconciliation and plan generation to external solvers. Across model-specific challenging subsets of BW-PO, this raises plan success from 1% to 97% for Gemma-4-31B, 0% to 95% for Qwen3.5-122B-A10B, and 3% to 84% for Gemini-3.1-Pro. Isolating perception in this way separates two bottlenecks that are otherwise entangled: reconciliation under depth ambiguity, and completeness of visual extraction under scene density.
    
[^207]: GRAFT：面向持续语言与多模态学习的跨骨干网络LoRA复用

    GRAFT: Cross-Backbone LoRA Reuse for Continual Language and Multimodal Learning

    [https://arxiv.org/abs/2611.18638](https://arxiv.org/abs/2611.18638)

    提出GRAFT框架，通过模态感知的适配器库检索和学习的特征空间线性桥接，实现跨骨干网络的LoRA适配器复用，使语言模型适配器可迁移至多模态模型并显著优于随机初始化。

    

    在持续学习中，参数高效微调使大语言模型能够通过LoRA等轻量级适配器获取新能力，然而预训练适配器的复用通常仅限于共享相同骨干网络的模型，这限制了将已学到的能力从语言模型迁移到多模态模型。我们提出GRAFT（Generalist Reuse of Adapters via Feature-space Transfer，通过特征空间迁移实现适配器的通用复用），一个跨骨干网络的LoRA复用框架。GRAFT从模态感知的适配器库中检索最相关的预训练LoRA适配器，并通过在对应的源与目标特征空间之间学习得到的线性桥接，将其映射到目标骨干网络中。我们在十个Super-NaturalInstructions文本任务上评估了GRAFT（将Qwen2.5的LoRA迁移至Qwen2.5-VL），并在五个多模态任务上直接复用Qwen2.5-VL的LoRA。与随机初始化的LoRA适配器相比，GRAFT在大多数评估任务上提升了性能。

    arXiv:2611.18638v1 Announce Type: cross  Abstract: In continual learning, parameter-efficient fine-tuning enables large language models to acquire new capabilities through lightweight adapters such as LoRA, yet the reuse of pretrained adapters is typically restricted to models sharing the same backbone. This limits the transfer of learned capabilities from language models to multimodal models. We propose GRAFT (Generalist Reuse of Adapters via Feature-space Transfer), a framework for cross-backbone LoRA reuse. GRAFT retrieves the most relevant pretrained LoRA adapter from a modality-aware library and maps it into the target backbone through a learned linear bridge between corresponding source and target feature spaces. We evaluate GRAFT on ten Super-NaturalInstructions text tasks, transferring Qwen2.5 LoRAs to Qwen2.5-VL, and five multimodal tasks, where Qwen2.5-VL LoRAs are directly reused. Compared with randomly initialized LoRA adapters, GRAFT improves performance on most evaluated 
    
[^208]: 面向可证明安全语言隐写术的最优单历史分词歧义消解

    Optimal Single-History Tokenization Disambiguation for Provably Secure Linguistic Steganography

    [https://arxiv.org/abs/2611.17091](https://arxiv.org/abs/2611.17091)

    该工作证明了可证明安全语言隐写中分词歧义消解必须付出至少“停止熵”的理论下界，并提出“硬币投影”方案，利用共享随机性以每词元仅一次模型调用的代价精确达到该下界。

    

    可证明安全的语言隐写术假设接收方能够恢复发送方的词元（token），但信道中传输的只是文本，而同一文本可能存在多种分词方式。现有的解决方案要么会使采样产生偏差，要么在大词表情况下损失大部分容量，要么需要每一步在多个分词方案上运行模型，要么需要借助第二段文本来修复比特错误。我们证明：对于任何发送方仅沿已输出词元历史查询语言模型的通用方案，跨模型的精确性与零误差要求每个密钥的候选字符串在每一步都必须构成前缀无关编码，无论接收方向前读取多远。因此，每一步至少要损失“停止熵”，即判断某个词元是否终止于一个被其他候选字符串所扩展的字符串所需的图熵。我们提出的方案“硬币投影”利用共享随机性作出这些停止决策，每个词元仅需一次模型调用；该方案是精确的，并达到了该理论下界。在英语、中文和日语上，每1000个采样词元中最多只有8个……（原文摘要在此处截断）

    arXiv:2611.17091v2 Announce Type: replace  Abstract: Provably secure linguistic steganography assumes the receiver recovers the sender's tokens, but the channel carries only text, which can have several tokenizations. Existing fixes bias sampling, lose most capacity at large vocabularies, run the model on several tokenizations per step, or repair bit errors over a second text. We prove that for any universal scheme whose sender queries the language model only along the emitted token history, exactness and zero error across models force each key's candidate strings to be prefix-free at every step, however far ahead the receiver reads. Each step therefore loses at least the stop entropy, the graph entropy of deciding whether a token ends at a string that other candidates extend. Our scheme, coin projection, makes these stop decisions with shared randomness at one model call per token; it is exact and attains the bound. On English, Chinese and Japanese, at most 8 in 1,000 sampled tokens a
    
[^209]: 通过对文本报告中销售事件的时间感知分析来预测销售延迟

    Forecasting Sales Delay through Time-aware Analysis of Sales Events in Textual Reports

    [https://arxiv.org/abs/2611.16704](https://arxiv.org/abs/2611.16704)

    本文提出了“销售延迟预测”这一新任务，通过对销售报告文本中销售事件进行时间感知分析，从预定订单日期预测实际收单的延迟天数，帮助B2B公司优化资源准备并降低开发成本。

    

    面向企业（B2B）公司根据客户的订单开发和交付独一无二的产品。为了提前准备开发资源，公司会在销售过程中估计将从客户处收到订单的日期，称为预定订单日期。然而，公司实际收到订单的日期可能与预定订单日期不同，这种差异会增加开发成本。如果能够在收到订单之前预测出这种差异，公司就可以优化其资源准备。为了降低成本，我们提出了销售延迟预测这一新任务，即在销售代表与客户互动以获取订单的销售过程中，从预定订单日期预测延迟天数。销售延迟预测具有挑战性，因为销售过程的进展本质上涉及不确定性，并取决于客户的意愿。

    arXiv:2611.16704v2 Announce Type: replace  Abstract: Business-to-business (B2B) companies develop and deliver a one-of-a-kind product in response to a client's orders. To prepare resources for development beforehand, companies estimate dates when they will receive orders from clients in their sales process, called scheduled order dates. However, dates when the companies actually receive orders can differ from the scheduled order dates. This difference increases costs in the development. If the difference could be forecasted before receiving orders, companies could optimize their resource preparation. Towards reducing the costs, we introduce sales delay forecasting, a novel task of forecasting delay days from the scheduled order dates during sales process where sales representatives (sales reps) interact with the clients to receive orders. Sales delay forecasting is challenging because the sales process progress inherently involves uncertainty and depends on the client's willingness to 
    
[^210]: 我们即我们的记忆：面向长期角色对话的心理状态驱动记忆

    We Are What We Remember: Mental-State-Driven Memory for Long-Term Character Dialogue

    [https://arxiv.org/abs/2611.16223](https://arxiv.org/abs/2611.16223)

    提出受认知心理学自我记忆系统启发的MindMem框架，通过异步将共同经历整合为角色、用户及关系的心理状态来驱动主动式记忆推理与用户需求预测，并引入MemReal-Bench基准评估超越事实回忆的历史敏感对话适应性。

    

    人类对话中的共同历史不仅仅是一个事实存储库，更是不断演进的关系与相互理解的基础。然而，主流的对话记忆系统依赖于对外部事实库的被动语义相似度检索，经常检索到主题相似的记录，却遗漏了在关系层面至关重要的经历。受认知心理学中自我记忆系统（Self-Memory System, SMS）的启发，我们提出了MindMem——一个由心理状态驱动的记忆框架，它能够异步地将共同经历整合为与源头关联的、关于角色、用户以及二者关系的心理状态。在每一轮对话中，一个专门的心理状态推理器（Mind）会结合这些持续存在的心理状态，以预测用户潜在的需求、形成主动的意图，并找回表层匹配所忽视的支持性情节证据。为了评估超越事实回忆的历史敏感适应性，我们引入了MemReal-Bench，这是一个纵向（摘要内容在此处被截断）

    arXiv:2611.16223v2 Announce Type: replace  Abstract: Shared history in human dialogue is not merely a repository of facts, but the foundation of evolving relationships and mutual understanding. However, mainstream conversational memory systems rely on passive semantic similarity over external fact stores, frequently retrieving topically similar records while missing relationally pivotal experiences. Inspired by cognitive psychology's Self-Memory System (SMS), we propose MindMem, a mental-state-driven memory framework that asynchronously consolidates shared experiences into source-linked mental states of the character, the user, and their relationship. At each turn, a specialized mental-state reasoner (Mind) contextualizes these persistent states to anticipate latent user needs, form proactive intentions, and recover supporting episodic evidence that surface-level matching overlooks. To evaluate history-sensitive adaptation beyond factual recall, we introduce MemReal-Bench, a longitudin
    
[^211]: PACE：对长程LLM智能体而言，在KV缓存中保留正确的Token是不够的

    PACE: Keeping the Right Tokens in the KV Cache Is Not Enough for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2611.10240](https://arxiv.org/abs/2611.10240)

    该论文发现仅让所需token驻留在KV缓存中并不足以支撑长程LLM智能体，因为旋转位置距离的增长会导致token无法被有效检索，为此提出PACE引擎，结合规划器感知的保留机制来解决这一问题。

    

    长程LLM智能体会累积多达数百万token的会话，其键值（KV）缓存远超单个GPU的容量，因此服务系统只保留少量token预算并淘汰其余部分。各种淘汰方法在保留哪些token上有所不同，但都共享一个目标：确保后续步骤所需的token仍留在缓存中。我们证明这还不够。在Qwen3-8B上进行的10万token编程会话实验中（token预算为2048），一种规划器引导的策略即使保留了超过99%的所需token，在后期步骤中仍然越来越频繁地失败：当定义与其使用之间的间隔从2K增长到90K token时，准确率从93%下降到64%，而此时token驻留率高达0.996。问题的根源在于：所需的token虽然驻留在缓存中，却无法被检索到——真正增长的是它们与查询之间的旋转位置编码距离。我们提出了PACE（Planner-Aware Context Engine，规划器感知上下文引擎），这是一个KV缓存引擎，它将规划器感知的保留机制（由智能体的规划器告知缓存未来步骤将需要哪些上下文）与……

    arXiv:2611.10240v2 Announce Type: replace-cross  Abstract: Long-horizon LLM agents accumulate sessions of up to millions of tokens, far more key-value (KV) cache than one GPU holds, so serving systems keep a small budget of tokens and evict the rest. Eviction methods differ in which tokens they keep but share one goal: that the tokens a later step needs are still cached. We show this is not enough. In 100K-token coding sessions on Qwen3-8B with a 2,048-token budget, a planner-guided policy that keeps over 99% of the needed tokens resident still fails late steps increasingly often: its accuracy falls from 93% to 64% as the gap between a definition and its use grows from 2K to 90K tokens, at residency 0.996. The needed tokens are resident but unretrievable: what grows is their rotary-position distance to the query. We present PACE (Planner-Aware Context Engine), a KV-cache engine that couples plan-aware retention, in which the agent's planner tells the cache which context future steps wi
    
[^212]: SPARE：基于紧凑循环状态的快速线性注意力解码

    SPARE: Fast Linear Attention Decoding with Compact Recurrent States

    [https://arxiv.org/abs/2611.07552](https://arxiv.org/abs/2611.07552)

    SPARE是一种无需训练的方法，通过固定低维子空间、异构秩分配和轻量级写入补偿来压缩线性注意力的循环状态，直接在紧凑状态上进行循环读取与更新，从而实现2.55倍全模型解码加速和7.49倍的DRAM流量降低。

    

    线性注意力通过维护固定大小的循环状态，降低了softmax注意力的二次序列长度复杂度。然而，这些状态的大小随表示维度呈二次增长，并且在解码过程中需要反复的数据传输，造成了显著的GPU内存瓶颈。近期研究揭示了循环状态中存在显著的低秩冗余，这为更高效的表示提供了机会。我们提出SPARE（State Projection for Accelerated Recurrent Execution，用于加速循环执行的状态投影），这是一种无需训练的方法，通过固定低维子空间、异构秩分配和轻量级写入补偿来利用这种冗余。通过直接在紧凑状态上执行循环读取和更新，SPARE减少了内存流量，而无需在线分解或密集状态重建。SPARE实现了2.55倍的全模型解码加速，循环内核DRAM流量降低7.49倍，以及3.31倍较低的……

    arXiv:2611.07552v1 Announce Type: new  Abstract: Linear attention reduces the quadratic sequence-length complexity of softmax attention by maintaining fixed-size recurrent states. However, these states scale quadratically with the representation dimension and require repeated data transfers during decoding, creating a substantial GPU memory bottleneck. Recent studies have revealed significant low-rank redundancy in recurrent states, suggesting opportunities for more efficient representations. We introduce SPARE (State Projection for Accelerated Recurrent Execution), a training-free method that exploits this redundancy through fixed low-dimensional subspaces, heterogeneous rank allocation, and lightweight write compensation. By performing recurrent reads and updates directly on compact states, SPARE reduces memory traffic without online decomposition or dense-state reconstruction. SPARE achieves 2.55x full-model decoding speedup, 7.49x lower recurrent-kernel DRAM traffic, and 3.31x lowe
    
[^213]: ALTO：非洲与黎凡特地区技术助长的基于性别的暴力语料库

    ALTO: African and Levantine Tech-Facilitated Gender-Based Violence Corpus

    [https://arxiv.org/abs/2611.06706](https://arxiv.org/abs/2611.06706)

    该论文通过与约旦、西非和肯尼亚的民间社会组织合作，以社区主导的众包方式构建了首个涵盖黎凡特阿拉伯语、非洲法语和斯瓦希里语的技术助长性别暴力标注语料库ALTO，填补了现有性别伤害检测研究长期偏向全球北方语言的空白。

    

    技术助长的基于性别的暴力（TFGBV）是一种普遍存在的网络危害，通过多种直接和隐蔽的形式影响女性和性别少数群体。当前用于性别伤害检测的模型和标注数据集主要被来自全球北方语言的数据以及用这些语言训练的模型所主导。我们与来自约旦、法语西非和肯尼亚的民间社会组织（CSOs）合作，开发了一种社区主导的方法，通过众包方式收集黎凡特阿拉伯语、非洲法语和斯瓦希里语中符合当地文化和语言特点的TFGBV实例。我们使用主动学习对众包数据进行标注，构建了一个规模虽小但性能出色的数据集（N=3022），命名为ALTO，用于改进这三种语言的TFGBV检测。通过基准测试和微调实验，我们表明现有的有害内容检测模型在ALTO数据集上的TFGBV召回率较低，而经过微调后性能有所提升。我们发现模型往往无法识别隐蔽的……

    arXiv:2611.06706v1 Announce Type: cross  Abstract: Tech-facilitated gender based violence (TFGBV) is a pervasive online harm affecting women and gender minority groups through its many direct and covert forms. Current models and annotated datasets for gendered harm detection are dominated by data from, and models trained in, Global North languages. In collaboration with civil society organizations (CSOs) from Jordan, Francophone West Africa, and Kenya, we developed a community-led approach to crowdsource culturally and linguistically relevant instances of TFGBV in Levantine Arabic, African French, and Swahili. We annotated the crowdsourced data using active learning to develop a small but performant dataset (N=3022) called ALTO to improve TFGBV detection in the three languages. Through benchmarking and fine-tuning experiments, we show that existing harmful content detection models show poor TFGBV recall within ALTO and improve with fine-tuning. We found that models often miss covert ha
    
[^214]: 正确的来源还不够：理解语音大语言模型记忆中的历史干扰

    The Right Source Is Not Enough: Understanding History Interference in Speech-LLM Memory

    [https://arxiv.org/abs/2611.05124](https://arxiv.org/abs/2611.05124)

    语音大模型即使正确表征了被查询的事件，对话历史中的无关话语仍可通过可解码的来源关联持续干扰答案生成，尤其在多选题任务中即使阻断无关信息的访问，干扰依然存在。

    

    语音大语言模型会保留过去的对话内容以支持多轮对话。然而，记住某个事件并不能保证其信息只在相关时才被使用。我们研究了为什么对话历史中的无关话语会改变答案，即使被查询的事件仍然在模型中被表征。通过对对话历史进行受控修改、使用线性探针以及在MOSS-Audio和MiMo-Audio上进行激活修补，我们发现来源关联在大多数干扰错误中仍然可以被解码。在多选题问答中，即使后续对无关话语的访问被阻断后，干扰仍可能在问题和选项状态中持续存在，而相应的开放式错误在所测试的阻断条件下几乎消失。早期前馈门控干预引起的分数偏移在很大程度上取决于答案选项位置的注意力Key向量。重新分配选项token上的注意力会改变答案分数。（注：原摘要在此处被截断）

    arXiv:2611.05124v2 Announce Type: replace-cross  Abstract: Speech large language models retain past utterances to support multi-turn conversations. Yet remembering an event does not ensure that its information is used only when relevant. We investigate why irrelevant utterances in the dialogue history change answers even when the queried event remains represented. Using controlled changes to dialogue history, linear probes, and activation patching in MOSS-Audio and MiMo-Audio, we find that source associations remain decodable on most distractor errors. In multiple-choice QA, interference can persist in question and option states after later access to the irrelevant utterance is blocked, whereas corresponding open-ended errors nearly disappear under the tested blocking conditions. The score shifts induced by early feed-forward gate interventions depend largely on the attention Key vectors at answer option positions. Redistributing attention over the option tokens shifts answer scores ev
    
[^215]: 少想一点，从局部做起：面向推理压缩的局部偏好学习

    Think Less, Locally: Local Preference Learning for Reasoning Compression

    [https://arxiv.org/abs/2611.04814](https://arxiv.org/abs/2611.04814)

    提出局部偏好学习方法LoCo，通过从模型自身轨迹中检测过度思考状态、构建状态条件偏好对并用DPO训练，教会模型在推理过程中判断何时继续思考、何时结束，从而在保持性能的同时压缩推理链、降低推理成本。

    

    大型推理模型在具有挑战性的任务上取得了出色的性能，但其冗长的思维链往往带来高昂的推理成本，因为即使在已获得足够信息后，模型仍会继续进行思考。现有的推理压缩方法主要针对推理轨迹整体进行操作，较少关注在给定当前状态下“是否需要进一步推理”这一局部决策。我们提出了LoCo，一种用于推理压缩的局部偏好学习方法。LoCo从模型自身的生成轨迹中检测候选的过度思考状态，冻结对应的推理前缀，从相同状态重新生成更短的、经过验证的后续推理内容，并基于由此产生的状态条件偏好对，使用DPO进行训练。这种设计教会模型何时继续推理、何时结束推理，而不是简单地鼓励生成整体更短的轨迹。我们完全利用模型自生成的数据构建训练数据……（摘要被截断）

    arXiv:2611.04814v2 Announce Type: replace  Abstract: Large reasoning models achieve strong performance on challenging tasks, but their long chain-of-thought often incurs substantial inference costs by continuing to deliberate after sufficient information has been obtained. Existing reasoning compression methods primarily operate on reasoning trajectories, paying less attention to the local decision of whether further reasoning is necessary given the current state. We propose LoCo, a local preference learning method for reasoning compression. LoCo detects candidate overthinking states from the model's own traces, freezes the corresponding reasoning prefixes, regenerates shorter verified continuations from the same states, and trains on the resulting state-conditioned preference pairs with DPO. This formulation teaches the model when to continue reasoning and when to conclude, rather than simply encouraging shorter trajectories overall. We construct training data entirely from self-gener
    
[^216]: SPOOK：视觉编码器中流形外知识的稀疏像素优化

    SPOOK: Sparse Pixel Optimization for Off-Manifold Knowledge in Vision Encoders

    [https://arxiv.org/abs/2610.32835](https://arxiv.org/abs/2610.32835)

    该研究提出SPOOK方法，证明仅通过黑盒爬山优化对空白画布进行稀疏像素编辑，就能在OpenCLIP和DINOv3等视觉编码器的表示空间中成功检索到目标语义，揭示了远离自然图像流形处嵌入相似性与人类可见语义的脱节。

    

    现代视觉编码器被广泛用作语义表示，但在远离自然图像流形的区域，嵌入相似性与人类可见语义之间的关系可能变得不清晰。我们在黑盒设置下探究这一区域，通过对空白画布应用稀疏像素编辑，并采用一种简单的像素级爬山过程。在ImageNet和Flickr30k数据集上，我们评估了这些编辑过的空白画布能否在多模态对比编码器和自监督视觉编码器中检索到选定的目标。在OpenCLIP上，朝类别提示优化的输入实现了强大的top-1和top-5目标检索性能；在DINOv3上，朝类别原型优化的输入实现了高目标对齐和接近顶部的原型排名。这些结果表明，在原本空白、视觉上无语义的输入上进行稀疏编辑，即可进入语言对齐和自监督视觉表示空间中的目标语义盆地。

    arXiv:2610.32835v1 Announce Type: cross  Abstract: Modern vision encoders are widely used as semantic representations, but the relationship between embedding similarity and human-visible semantics can become unclear far from the natural-image manifold. We probe this regime in a black-box setting by applying sparse pixel edits to blank canvases with a simple pixel-level hill-climbing procedure. Across ImageNet and Flickr30k, we evaluate whether these edited blank canvases can retrieve chosen targets in multimodal contrastive encoders and self-supervised visual encoders. On OpenCLIP, inputs optimized toward class prompts achieve strong top-1 and top-5 targeted retrieval performance; on DINOv3, inputs optimized toward class prototypes achieve high target alignment and near-top prototype ranks. These results show that sparse edits on otherwise blank, visually non-semantic inputs can enter target semantic basins in both language-aligned and self-supervised visual representation spaces. Our 
    
[^217]: 从结构化记录到患者叙事：在大语言模型生成的健康摘要中保持临床一致性

    From Structured Records to Patient Narratives: Preserving Clinical Alignment in LLM-Generated Health Summaries

    [https://arxiv.org/abs/2610.31467](https://arxiv.org/abs/2610.31467)

    本文提出一种将结构化证据条件化与检索增强生成（RAG）相结合的提示约束生成框架，用于月经健康监测的可读摘要生成，并通过NLI、原子事实性和可读性评估证明，显式证据约束能够持续提升大语言模型生成摘要的临床语义一致性。

    

    随着可穿戴设备和数字健康系统日益产生纵向生理记录，如何用患者易于理解的语言传达这些观测结果仍然是一个重大挑战。大语言模型（LLM）为将结构化临床信息转化为可读的叙事提供了有前景的机制，但这一过程可能引入语义漂移，即在简化过程中临床上的精确含义被扭曲。我们针对月经健康监测研究了基于证据的健康摘要生成，采用一种基于提示的约束生成框架，将结构化证据条件化与检索增强生成（RAG）相结合。我们使用自然语言推理（NLI）、原子事实性指标和可读性度量来评估语义对齐。在三个大语言模型和4,500份生成的摘要中，显式的证据约束持续改善了临床一致性。

    arXiv:2610.31467v1 Announce Type: new  Abstract: As wearable and digital health systems increasingly generate longitudinal physiological records, communicating these observations in patient-accessible language remains a significant challenge. Large Language Models (LLMs) offer a promising mechanism for translating structured clinical information into readable narratives, but this process may introduce semantic drift, where clinically precise meaning is distorted during simplification. We investigate evidence-grounded health summarization for menstrual health monitoring using a constrained generation framework that combines structured evidence conditioning with Retrieval-Augmented Generation (RAG) using a prompt-based constrained generation framework. We evaluate semantic alignment using Natural Language Inference (NLI), atomic factuality metrics, and readability measures. Across three LLMs and 4,500 generated summaries, explicit grounding constraints consistently improve clinical align
    
[^218]: 记忆感知奖励建模：学习人类对大语言模型记忆使用的偏好

    Memory-Aware Reward Modeling: Learning Human Preferences for LLM Memory Use

    [https://arxiv.org/abs/2610.31272](https://arxiv.org/abs/2610.31272)

    该研究通过对87名用户约1000条真实偏好判断的分析，首次揭示了大语言模型使用记忆并不总能生成用户偏好的回复，并提出了一种记忆感知奖励模型，以72.8%的准确率预测用户对记忆使用的偏好，填补了记忆评估领域的空白。

    

    记忆使语言模型助手能够在会话之间保持连续性并生成个性化回复，但更多了解用户并不一定能生成用户更偏好的回复。现有评估方法仅评估记忆能力，而未直接确认记忆的使用是否真正让用户受益。为了研究这一空白，我们收集了来自87名参与者、基于他们自己的ChatGPT查询和个人记忆的大约1,000条成对偏好判断。我们发现，基于记忆条件生成的回复并不总是比不带记忆生成的回复更受用户偏好，某些情况下用户甚至强烈偏好后者。自动评估器与用户的一致性也很有限，且明显比用户更频繁地偏好基于记忆的回复。基于这些差距，我们提出了一种从用户判断中学习的记忆感知奖励模型，实现了72.8%的偏好预测准确率，并超越了现有基线方法。

    arXiv:2610.31272v1 Announce Type: new  Abstract: Memory enables language model assistants to maintain continuity across sessions and generate personalized responses, but knowing more about a user does not necessarily produce responses they prefer. Existing evaluations assess memory capabilities without directly establishing whether memory use benefits the user. To study this gap, we collect approximately 1,000 pairwise judgments from 87 participants using their own ChatGPT queries and personal memories. We find that memory-conditioned responses are not consistently preferred over responses generated without memory and in some cases, users strongly prefer the latter. Automatic evaluators also show limited agreement with users and favor memory-conditioned responses substantially more often than users do. Motivated by these gaps, we introduce a memory-aware reward model that learns from user judgments, achieving 72.8\% preference prediction accuracy and outperforming the existing baseline
    
[^219]: 人类建造的最后一个遥感模型？将任意对地观测任务转化为递归自我改进

    The Last Remote Sensing Model Built by Humans? Casting Any Earth Observation Task as Recursive Self-Improvement

    [https://arxiv.org/abs/2610.18845](https://arxiv.org/abs/2610.18845)

    该论文提出将任意对地观测任务抽象为“执行框架+验证器”的形式，使通用编程智能体能够自动构建遥感模型并在自身输出上递归自我改进，有望终结由人类手工设计遥感模型的时代。

    

    对地观测（EO）模型目前仍由人工构建。对于每个新任务，专家都需要设计训练方案并针对基准进行调优。我们证明这一流程可以交给智能体来完成。任何可验证的任务都可以被表示为一个执行框架和一个验证器，其中执行框架定义智能体可以使用什么，验证器定义什么算作成功。每个对地观测任务都可以变得可验证，方法包括使用带标签的基准、独立传感器、物理模型或对同一地点的重复观测。仅需这两个组件，一个通用的编程智能体就能构建对地观测模型，并在其自身输出上递归地改进它。长期以来被视为独立研究问题的各种设置，从少标签学习到跨域适应，都变成了对执行框架和验证器的选择。在涵盖光学、SAR和多光谱时序影像的六个对地观测基准上，输出范围从土地覆盖图和船舶实例到……（原文摘要截断于此）

    arXiv:2610.18845v2 Announce Type: replace-cross  Abstract: Earth observation (EO) models are still built by hand. For each new task, experts design a training recipe and tune it against a benchmark. We show that this loop can be handed to an agent. Any verifiable task can be cast as a harness and a verifier, where the harness defines what the agent may use and the verifier defines what counts as success. Every EO task can be made verifiable, through labeled benchmarks, independent sensors, physical models or the repeated observation of the same place. Given only these two components, a general-purpose coding agent builds the EO model and improves it recursively on its own outputs. Settings long treated as separate research problems, from learning with a handful of labels to adapting across domains, become choices of harness and verifier. On six EO benchmarks spanning optical, SAR and multispectral time-series imagery, with outputs that range from land-cover maps and ship instances to c
    
[^220]: RetroPlanner：面向基于大语言模型逆合成规划的多路线扩展与多目标推理

    RetroPlanner: Multi-Route Expansion and Multi-Objective Reasoning for LLM-Based Retrosynthesis Planning

    [https://arxiv.org/abs/2610.16391](https://arxiv.org/abs/2610.16391)

    RetroPlanner提出了一种基于大语言模型的逆合成规划方法，通过多路线扩展与多目标推理（反应合理性、往返一致性、起始原料价格）联合比较候选路线，从而引导搜索找到更具实际可合成性的合成路线。

    

    多步逆合成规划通常在找到一条通往可购买起始原料的路线后就被认为已经解决，但这样的路线在现实化学中还应具备实用性。近期基于大语言模型（LLM）的规划器将这一过程表述为在“与或图”上的序贯决策问题，然而它们通常每轮只扩展单个分子，且仅针对可解性进行优化，导致在投入搜索预算之前，无法在决定实用性的多个目标维度上对备选路线进行比较。我们提出了RetroPlanner，一种基于大语言模型的规划器，它通过联合比较多条路线来引导搜索朝着更高的可合成性方向发展，可合成性由反应合理性、往返一致性和起始原料价格来衡量。RetroPlanner经过训练，能够基于化学证据进行推理：包括从目标分子出发的结构性进展、键的变化与反应类型、候选路线之间的分歧所在，以及它们在各项指标上的排序情况。

    arXiv:2610.16391v1 Announce Type: new  Abstract: Multi-step retrosynthesis planning is often considered solved once a route to purchasable starting materials is found, but such a route should also be practical in real-world chemistry. Recent LLM-based planners formulate this process as sequential decision-making over an AND-OR graph, yet typically expand a single molecule per turn and are optimized for solvability alone, leaving alternative routes uncompared across the multiple objectives that determine practicality before the search budget is committed. We introduce RetroPlanner, an LLM-based planner that jointly compares multiple routes to steer the search toward higher synthesizability, as measured by reaction plausibility, round-trip consistency, and starting-material price. RetroPlanner is trained to reason over chemical evidence: structural progress from the target molecule, bond changes and reaction classes, where candidate routes diverge from one another, and how they rank acro
    
[^221]: 选择性聆听：大型音频-语言模型中音频影响的机制引导控制

    Selective Listening: Mechanism-Guided Control of Audio Influence in Large Audio-Language Models

    [https://arxiv.org/abs/2610.11196](https://arxiv.org/abs/2610.11196)

    提出ICAP-Gate方法，通过机制引导、任务条件化的方式控制大型音频-语言模型的后期音频通路，在防止无关音频干扰文本推理的同时，不损害依赖音频的任务（如语音识别）的性能。

    

    大型音频-语言模型（LALMs）利用多模态证据，然而在无需聆听的情况下，与任务无关的音频可能会改变文本推理的决策。总体准确率可能会掩盖这种配对漂移，因为音频引起的修复与损害可能相互抵消。通过配对漂移分析和针对性干预，我们识别出特定于架构的、对干预敏感的后期音频通路，作为可操作的控制点。我们提出了ICAP-Gate，它对每个模型的通路应用机制引导的、任务条件化的控制。在四个LALM、两个推理基准以及环境声和自然语音干扰的实验中，ICAP-Gate在全部16个完整划分的模型-条件评估中，其影响率和答案翻转的点估计值均低于无门控推理。固定抑制会降低所有四个模型的自动语音识别（ASR）性能，而ICAP-Gate通过在明确的音频需求下保留音频通路，实现了与无门控推理相当的ASR性能。

    arXiv:2610.11196v1 Announce Type: cross  Abstract: Large audio-language models (LALMs) exploit multimodal evidence, yet task-irrelevant audio can alter text-reasoning decisions when listening is unnecessary. Aggregate Accuracy can hide this paired drift because audio-induced repairs and damages may cancel. Paired drift analysis and targeted interventions identify architecture-specific, intervention-sensitive late audio pathways as actionable control points. We introduce ICAP-Gate, which applies mechanism-guided, task-conditioned control to each model's pathway. Across four LALMs, two reasoning benchmarks, and environmental-sound and natural-speech interference, ICAP-Gate has lower point estimates for Influence Rate and Answer Flip than ungated inference in all 16 full-split model--condition evaluations. Fixed suppression degrades automatic speech recognition (ASR) across all four models, whereas ICAP-Gate matches ungated ASR performance by preserving the pathway for explicit audio-dema
    
[^222]: αTransfer：面向高效模型合并的系数迁移方法

    $\alpha$Transfer: Coefficient Transfer for Efficient Model Merging

    [https://arxiv.org/abs/2610.07819](https://arxiv.org/abs/2610.07819)

    提出αTransfer方法，利用同一模型家族内不同规模模型在合并系数上性能分布的高度一致性，在小代理模型上搜索最优系数后直接迁移到大模型，实现最高20倍加速和70%内存减少。

    

    模型合并通过参数运算将多个微调后的检查点合并为单一模型，是一种颇具前景的解决方案。然而，寻找最优合并系数需要进行大量搜索，随着模型在规模和数量上的增长，由于高内存需求和搜索空间的组合式膨胀，这一过程变得极其昂贵。我们发现，在同一模型家族内，不同规模的模型在合并系数上表现出高度一致的性能分布。这种分布上的相似性使我们能够提出一种实用的范式，我们称之为αTransfer：先在小型代理模型上搜索最优系数，然后直接将其迁移到更大的目标模型上。我们在多种合并方法、模型家族和任务上验证了αTransfer。实验结果表明，在视觉Transformer上实现了6倍的加速和70%的内存减少，以及20倍的加速。

    arXiv:2610.07819v1 Announce Type: cross  Abstract: Model merging offers a promising solution for combining multiple fine-tuned checkpoints into a single model through parameter arithmetic. However, finding optimal merging coefficients requires an extensive search that becomes prohibitively expensive as models scale in both size and number, due to high memory requirements and combinatorial growth in the search space. We show that, within the same model family, models exhibit highly congruent performance distributions over merging coefficients across different model sizes. This distributional similarity enables a practical paradigm we call \textit{$\alpha$Transfer}: searching for optimal coefficients on a small proxy model, then directly transfer them to larger target models. We verify $\alpha$Transfer across multiple merging methods, model families, and tasks. Experimental results demonstrate a 6$\times$ speedup and 70\% memory reduction on vision transformers, and a 20$\times$ speedup 
    
[^223]: vMF句子LDA：一种基于句子嵌入的球面主题模型

    vMF Sentence LDA: A Spherical Topic Model over Sentence Embeddings

    [https://arxiv.org/abs/2610.05095](https://arxiv.org/abs/2610.05095)

    该论文提出vMF句子LDA（vSLDA），一种保留LDA混合结构、将句子表示为L2归一化嵌入、并用与嵌入余弦几何相匹配的von Mises-Fisher分布建模主题的球面主题模型，其参数量和迭代成本随嵌入维度线性增长。

    

    潜在狄利克雷分配（LDA）及其衍生模型至今仍是被广泛使用的主题模型。LDA将每个文档视为词袋，并通过词汇表上的类别分布来建模每个主题，因此它既没有利用文档的内部结构，也没有利用词语之间的语义相似性。早期研究以两种方式回应了这一局限：许多模型引入了嵌入，另一些模型则将主题分配给句子而非词语；然而两者的结合——即观察句子嵌入的主题模型——仍然鲜有探索。我们提出了vMF句子LDA（vSLDA），该模型保留了LDA的混合结构，将每个句子观察为其L2归一化后的嵌入，并通过与句子嵌入余弦几何特性相匹配的von Mises-Fisher（vMF）分布来建模每个主题。其每个主题的参数数量和每次迭代的计算成本与嵌入维度呈线性关系，相比之下……（原文在此处截断）。

    arXiv:2610.05095v2 Announce Type: replace  Abstract: Latent Dirichlet Allocation (LDA) and models derived from it remain widely used topic models. LDA observes each document as a bag-of-words and models each topic by a categorical distribution over the vocabulary, so that it uses neither the internal structure of the document nor the similarity in meaning between words. Earlier work has responded to this limitation in two ways: many models have introduced embeddings, and some have assigned topics to sentences rather than to words. Their combination, a topic model that observes sentence embeddings, remains little explored. We propose vMF Sentence LDA (vSLDA), which keeps the admixture structure of LDA, observes each sentence as its L2-normalized embedding and models each topic by a von Mises-Fisher (vMF) distribution, which matches the cosine geometry of sentence embeddings. Its per-topic parameter count and per-iteration cost are linear in the embedding dimension, versus quadratic for 
    
[^224]: ProCredit：智能体强化学习中从结果奖励到进展信用的转变

    ProCredit: From Outcome Rewards to Progress Credit in Agentic Reinforcement Learning

    [https://arxiv.org/abs/2609.27532](https://arxiv.org/abs/2609.27532)

    提出 ProCredit，利用可在中间状态上运行的验收检查，把与最终结果同样可验证的任务进展转化为逐步的信用信号，从而克服长程智能体强化学习中仅依赖结果奖励导致的训练信号稀疏、失败尝试无法区分、推进任务的步骤得不到应得信用等问题。

    

    长程智能体任务要求智能体通过一系列工具调用对环境进行修改，任务成败由最终状态决定。标准做法是在任务结束时给出单一的结果奖励，并对同一任务采样得到的多条轨迹进行比较。由此带来的问题是：当一组采样中没有任何成功轨迹时，训练便得不到任何信号；失败的尝试无法按照其接近完成的程度加以区分；而真正推动任务进展的步骤与仅仅查询环境的步骤会获得相同的信用。已有工作或将比较的单位从轨迹细化为步骤，或训练一个奖励模型来提供中间信号：前者仍然只能从最终成败中获取信号，后者则需要依赖模型来估计信号。我们观察到，用于判定成功的验收检查同样可以作用于中间状态，因此任务进展与最终结果一样是可验证的。我们提出 ProCredit，它将这种经过验证的进展……（摘要原文在此处截断）

    arXiv:2609.27532v1 Announce Type: cross  Abstract: Long-horizon agentic tasks require an agent to modify an environment through a sequence of tool calls, with success determined by the final state. The standard recipe assigns a single outcome reward at the end and compares trajectories sampled for the same task. As a result, a group with no successful trajectory yields no training signal, failed attempts cannot be told apart by how close they came to completion, and turns that advance the task receive the same credit as turns that only query the environment. Prior work refines the unit of comparison from the trajectory to the step, or trains a reward model to supply intermediate signal: the former still derives its signal from final success alone, and the latter estimates it with a model. We observe that the acceptance checks that decide success can also be run on intermediate states, so progress is as verifiable as the outcome. We propose ProCredit, which turns this verified progress 
    
[^225]: 检查点还不够：CoSLR——一个用于系统性文献综述的人机协作系统中的信任校准

    Checkpoints Are Not Enough: Trust Calibration in CoSLR, a Human-AI System for Systematic Literature Reviews

    [https://arxiv.org/abs/2609.22248](https://arxiv.org/abs/2609.22248)

    该论文提出了CoSLR——一个结合大型语言模型与检索增强生成的多智能体人机协作系统，通过在系统性文献综述流程中设置强制性人工检查点来校准用户对AI生成内容的信任，防止未经核实的AI综合内容以系统性综述的可信度进入学术记录。

    

    系统性文献综述（SLR）对于循证研究至关重要，但仍然非常耗时，需要研究人员在规划、筛选、分析和报告等各个阶段管理大量出版物。大型语言模型（LLM）如今能够生成流畅、结构良好的综述文本，这使得人们难以区分经过研究人员验证的综合内容与仅仅看起来权威的综合内容。这带来了未经核实的AI生成综合内容以系统性综述的可信度进入学术记录的风险。我们提出了CoSLR，这是一个人类与AI协作的多智能体系统，通过使用大型语言模型和检索增强生成（RAG）的模块化三阶段流程来支持SLR工作流程，并在生成输出与其被接受之间的路径上设置了明确的、强制性的检查点。在一项有63名参与者参与的基于调查的研究中，该系统被……

    arXiv:2609.22248v1 Announce Type: new  Abstract: Systematic Literature Reviews (SLRs) are essential for evidence-based research but remain time-consuming, requiring researchers to manage large volumes of publications across planning, screening, analysis, and reporting. Large language models (LLMs) can now produce fluent, well-structured review text, which makes it difficult to distinguish synthesis that was verified by a researcher from synthesis that merely appears authoritative. This raises the risk that unverified AI-generated synthesis enters the scholarly record carrying the credibility of a systematic review. We present CoSLR, a Human-AI collaborative multi-agent system that supports the SLR workflow through a modular three-phase pipeline using large language models and Retrieval-Augmented Generation (RAG), and that places explicit, mandatory human checkpoints on the path between generated output and its acceptance. In a survey-based study with 63 participants, the system was rec
    
[^226]: 基于层次化大语言模型与RAG抽象的原始遥测数据语义层自动归纳

    Semantic Layer Induction from Raw Telemetry via Hierarchical LLM and RAG Abstraction

    [https://arxiv.org/abs/2609.19615](https://arxiv.org/abs/2609.19615)

    提出了一种端到端框架，通过层次化LLM推理与两阶段语义抽象流水线，从嘈杂的原始遥测日志中全自动构建业务语义层，免除了人工解析和脆弱映射维护的负担。

    

    现代应用程序会产生海量的原始遥测数据，但如何将这些嘈杂、异构的事件流转化为可操作的商业洞察仍然是一个根本性挑战。数据工程师和分析师需要耗费大量精力来协调语义差异、手工编写解析逻辑，并维护原始数据与业务KPI之间脆弱的映射关系。本文提出了一个端到端框架，能够从应用程序原始日志中全自动地构建业务语义层。我们的方法引入了两阶段语义抽象：第一阶段，通过结合领域特定行业知识增强的大语言模型推理来识别高层业务特征；第二阶段，通过包含数据精炼、混合检索、多阶段过滤、语义聚类和规范命名的结构化流水线来推导细粒度业务节点。在生产规模遥测数据上的评估表明（摘要至此截断）

    arXiv:2609.19615v1 Announce Type: cross  Abstract: Modern applications generate massive volumes of raw telemetry data, but translating those noisy, heterogeneous event streams into actionable business insights remains a fundamental challenge. Data engineers and analysts expend substantial effort reconciling semantic discrepancies, hand-crafting parsing logics, and maintaining fragile mappings between raw data and business KPIs. In this paper, we present an end-to-end framework that fully automates the construction of a business semantic layer from application raw logs. Our approach introduces a two-stage semantic abstraction: first, high-level business features are identified via LLM inference augmented with domain-specific industry knowledge; second, fine-grained business nodes are derived through a structured pipeline comprising data refinement, hybrid retrieval, multi-stage filtering, semantic clustering, and canonical naming. Evaluation on production-scale telemetry demonstrates th
    
[^227]: 仅限你的眼睛：评估隔离的语言模型实例之间的协调

    For Your Eyes Only: Evaluating Coordination Between Isolated Language Model Instances

    [https://arxiv.org/abs/2609.19504](https://arxiv.org/abs/2609.19504)

    该论文提出了一个名为“仅限你的眼睛”的合作信号博弈框架，用于评估隔离的语言模型实例能否仅通过自然语言中的隐藏信号实现协调，发现大多数模型在需要避免可检测信号时难以维持协调能力，而一个前沿模型仍能保持近乎完美的表现。

    

    随着模型生成的内容在自动化工作流中越来越多地被其他模型实例所消费，一个具有实际重要性的问题浮现出来：一个模型能否在自然语言中嵌入某种信号，使得同一模型的独立实例仅依靠共享的预训练和任务指令就能检测到该信号，而无需任何共享记忆或针对协调的专门训练？我们提出了“仅限你的眼睛”，这是一个旨在直接评估这一问题的合作信号博弈。在该博弈中，发送者为两个词生成自由形式的描述，其中之一是隐藏的目标词；一个隔离的接收者必须识别出该目标词。我们在来自四个架构系列的七个当代模型上，使用来自权威心理语言学语料库的300个词对进行评估，并采用双重通过成功率来控制输出偏差。我们发现，大多数模型一旦被要求避免可检测的信号，就难以维持协调，而一个前沿模型则保持了近乎完美的[摘要在此处截断]

    arXiv:2609.19504v1 Announce Type: cross  Abstract: As model-generated content is increasingly consumed by other model instances in automated workflows, a practically important question arises: can a model embed a signal in natural language that an independent instance of the same model can detect, relying only on shared pre-training and task instructions, without any shared memory or coordination-specific training? We introduce For Your Eyes Only, a cooperative signalling game designed to evaluate this directly. A Sender produces free-form descriptions for two words, one of which is a hidden target; an isolated Receiver must identify it. We evaluate seven contemporary models from four architectural families on 300 word pairs from established psycholinguistic corpora, using the Double-Pass Success Rate to control for output biases. We find that most models struggle to maintain coordination once they are required to avoid detectable signals, while one frontier model retains near-perfect 
    
[^228]: MindTopo：基础模型能在拓扑空间中推理吗？

    MindTopo: Can Foundation Models Reason in Topological Space?

    [https://arxiv.org/abs/2609.11900](https://arxiv.org/abs/2609.11900)

    该论文提出了MindTopo基准，基于认知科学与形式拓扑学，从连续性、分离性、有序性、包含性和纽结五个拓扑属性出发，在推理与规划两个认知层面对14个多模态大语言模型的拓扑空间能力进行系统评估。

    

    空间推理不仅依赖于距离、角度和形状等度量属性，还依赖于在连续变形下保持不变的拓扑关系。认知科学认为这些拓扑关系是空间理解的基础，然而目前针对基础模型的评估大多集中于度量关系或依赖视角的关系。我们提出了MindTopo，一个基于认知科学和形式拓扑学、涵盖五个拓扑属性的拓扑直觉基准：连续性、分离性、有序性、包含性和纽结。MindTopo在两个认知层面对每个属性进行评估：推理层面要求模型识别拓扑关系或推断其如何变化；规划层面则将基础模型实例化为闭环智能体，其策略负责选择环境动作。MindTopo包含11,030个实例，覆盖13种难度可控的程序化生成任务类型。我们对14个多模态大语言模型（MLLM）进行了基准测试，并研究了智能体的不同配置。

    arXiv:2609.11900v1 Announce Type: cross  Abstract: Spatial reasoning depends not only on metric properties such as distance, angle, and shape, but also on topological relations that remain invariant under continuous deformation. Cognitive science identifies these relations as foundational to spatial understanding, yet foundation-model evaluations largely focus on metric or viewpoint-dependent relations. We introduce MindTopo, a benchmark of topological intuition across five properties grounded in cognitive science and formal topology: continuity, separation, order, enclosure, and knots. MindTopo evaluates each property at two cognitive levels. Reasoning asks a model to identify topological relations or infer how they change. Planning instantiates a foundation model as a closed-loop agent whose policy selects environment actions. MindTopo contains 11,030 instances across 13 procedurally generated task types with controllable difficulty. We benchmark 14 MLLMs and study agent configuratio
    
[^229]: VikingRAG：面向结构化文档的准确且令牌高效的检索增强生成

    VikingRAG: Accurate and Token-efficient Retrieval-augmented Generation over Structured Documents

    [https://arxiv.org/abs/2609.11390](https://arxiv.org/abs/2609.11390)

    VikingRAG通过将代理式多轮检索轨迹物化为可复用的经验边，并引入自适应升级策略在证据充分时采用单轮经验增强检索，在保持高准确率的同时大幅降低了结构化文档检索增强生成的令牌成本。

    

    最先进的检索增强生成（RAG）方法利用文档结构来获取充分的证据，但往往会产生高昂的令牌成本。为了在不损害高RAG准确性的前提下减少结构上下文令牌，我们提出了VikingRAG，一个目录感知的语义数据管理系统，它紧密集成语义与结构访问，以支持结构上下文高效、证据缺口驱动的多轮检索。为了进一步降低多轮交互的令牌开销，我们将代理式多轮检索轨迹物化为经验边，并对相似查询复用这些边，避免重复的多轮探索。此外，为了在无需代理式多轮检索时减少令牌成本，我们引入了一种自适应升级策略，当证据充分时从单轮经验增强检索中直接回答，仅在必要时才调用代理式多轮检索。

    arXiv:2609.11390v1 Announce Type: cross  Abstract: State-of-the-art retrieval-augmented generation (RAG) methods exploit document structures to acquire sufficient evidence, but often incur substantial token costs. To reduce structural-context tokens without compromising high RAG accuracy, we present {\sf VikingRAG}, a directory-aware semantic data management system that tightly integrates semantic and structural access to support structural-context-efficient, evidence-gap-driven multi-round retrieval. To further reduce token overhead of multi-round interaction, we materialize agentic multi-round retrieval traces as experience edges, and reuse these edges for similar queries, avoiding repeated multi-round exploration. To additionally reduce token costs when agentic multi-round retrieval is unnecessary, we introduce an adaptive escalation strategy that answers from one-round experience-augmented retrieval when the evidence is sufficient, and invokes agentic multi-round retrieval only oth
    
[^230]: IdeaAMBIG：对研究想法规范中实现关键性信息缺口的基准测试

    IdeaAMBIG: Benchmarking Implementation-Critical Gaps in Research-Idea Specifications

    [https://arxiv.org/abs/2609.10539](https://arxiv.org/abs/2609.10539)

    该论文提出IdeaAMBIG基准，包含660个有证据支撑的实例（163个真实差距和497个受控合成差距），用于衡量研究想法规范中影响忠实实现的信息缺口，并从成文就绪度评估、缺陷定位和澄清行动生成三个维度进行评估。

    

    一个研究想法可能是新颖的、连贯的且在科学上合理的，但其提出的方法可能仍然缺乏足够的规范细节以支持忠实实现。我们研究面向实现的研究方法规范的“成文就绪度”，其定义为：这些规范是否为有能力的研究实现者或编码智能体提供了足够的方法学信息，使其无需依赖缺乏依据的假设即可构建预期的方法。我们从论文、代码库、问题讨论帖和复现工件中构建了有证据支撑的规范及其有据可依的解决方案。我们提出IdeaAMBIG，一个包含660个有证据支撑实例的基准：其中163个来自可复现性报告和GitHub问题的真实世界差距，以及497个注入到成文就绪的参考文献中的受控合成差距。IdeaAMBIG评估三项能力：成文就绪度评估、缺陷定位和澄清行动生成。缺陷定位……

    arXiv:2609.10539v1 Announce Type: new  Abstract: A research idea may be novel, coherent, and scientifically plausible, yet its proposed method may remain insufficiently specified for faithful implementation. We study the codification readiness of implementation-facing research-method specifications, defined by whether they provide sufficient methodological information for a competent implementer or coding agent to construct the intended method without unsupported assumptions. We construct evidence-grounded specifications and their supported resolutions from papers, codebases, issue threads, and reproduction artifacts. We introduce IdeaAMBIG, a benchmark of 660 evidence-grounded instances: 163 real-world gaps from reproducibility reports and GitHub issues, and 497 controlled synthetic gaps injected into codification-ready references. IdeaAMBIG evaluates three capabilities: codification-readiness assessment, defect localization, and clarification action generation. Defect localization re
    
[^231]: 基于预测器的强化学习何时与人类感知对齐？基于编解码器的语音语言模型中主观奖励的研究

    When Does Predictor-Based RL Align with Human Perception? A Study of Subjective Rewards in Codec-Based Speech Language Models

    [https://arxiv.org/abs/2608.31035](https://arxiv.org/abs/2608.31035)

    该研究通过GRPO强化学习和CER约束，探讨了编解码器语音模型中使用主观感知奖励（动漫风格、自然度、喜爱度、唤醒度）与人类感知对齐的条件，发现每种奖励仅主要提升自身目标指标、主观预测器不可互换，且人类感知迁移并不均匀。

    

    基于编解码器的文本转语音（TTS）模型使得语言模型后训练技术能够应用于语音生成，但学习到的感知预测器何时可以在不失去与人类听者对齐的前提下作为强化学习奖励，这一问题仍不清楚。我们使用组相对策略优化（GRPO）来研究这一问题，采用针对动漫风格说话方式、自然度、喜爱度和唤醒度的学习奖励。为了防止感知奖励通过转录内容漂移而被间接优化，我们引入了字符错误率（CER）区域约束，并在相同的奖励门控下将策略优化与Best-of-N重排序进行比较。在单奖励实验中，每种奖励主要提升其自身的目标指标，这表明主观预测器并非可互换的质量替代指标。多评估者A/B测试进一步显示出不均匀的人类感知迁移，而奖励差距分析则将平均迁移与轴内校准区分开来：带符号的...

    arXiv:2608.31035v1 Announce Type: new  Abstract: Codec-based text-to-speech (TTS) models make language-model post-training applicable to speech generation, but it remains unclear when learned perceptual predictors can serve as reinforcement learning rewards without losing alignment with human listeners. We study this question with Group Relative Policy Optimization (GRPO) using learned rewards for anime-like speaking style, naturalness, likability, and arousal. To prevent perceptual rewards from being optimized through transcript drift, we introduce a character error rate (CER) zone constraint and compare policy optimization with Best-of-$N$ reranking under the same reward gate. Across single-reward runs, each reward primarily improves its own target metric, showing that subjective predictors are not interchangeable quality surrogates. Multi-rater A/B tests further show uneven human transfer, while a reward-gap analysis separates average transfer from within-axis calibration: signed re
    
[^232]: 检索关系，检测谬误：一种用于政治辩论分析的RAG方法

    Retrieving Relations, Detecting Fallacies: A RAG Approach to Political Debate Analysis

    [https://arxiv.org/abs/2608.27471](https://arxiv.org/abs/2608.27471)

    该论文提出一种引导式检索增强生成方法，利用论证间的支持与攻击关系动态引导检索过程，从而突破静态特征的局限，提升政治辩论中谬误检测与分类的性能。

    

    谬误是指采用无效推理的论证，在诸如高风险政治辩论这类影响公众舆论形成的敏感场景中，对谬误进行自动检测至关重要。识别一个谬误论证需要超越其表面文本的上下文知识，这既包括与所讨论主题相关的世界知识，也包括论证性话语中各论证之间关系的相关知识。先前关于谬误分析的研究表明，论证性话语结构能够有效提升分类性能。然而，这种结构通常仅被编码为静态的分类器特征，限制了其灵活性。在保留这一思路的同时针对该局限加以改进，我们提出了一种引导式检索增强方法，用于谬误的检测与分类，该方法利用论证之间的支持与攻击关系来动态引导

    arXiv:2608.27471v1 Announce Type: cross  Abstract: Fallacies are arguments that employ invalid reasoning, making their automatic detection critical in sensitive contexts such as high-stakes political debates, where public opinion is shaped. Spotting a fallacious argument requires contextual knowledge beyond its pure surface text. This entails world knowledge pertaining to the subject matter under discussion, as well as knowledge of the relationships that exist between arguments within the argumentative discourse. Prior work on fallacy analysis has shown that argumentative discourse structure can beneficially improve classification performance. However, such structure is typically encoded only as static classifier features, limiting its flexibility. Building on this intuition while addressing this limitation, we introduce a guided retrieval-augmented methodology for fallacy detection and classification that leverages argumentative relations of support and attack to dynamically steer the
    
[^233]: 条件验证：用于适应和监控安全分类器的正确性估计

    Regime-Conditional Verification: Correctness Estimation for Adapting and Monitoring Safety Classifiers

    [https://arxiv.org/abs/2608.14089](https://arxiv.org/abs/2608.14089)

    本文提出了一种轻量级包装器RCV，通过估计分类器预测与部署者策略不一致的概率并选择性纠正，同时利用正确性估计检测分布漂移，实现了无需重训练即可适应和监控安全分类器，显著提升策略遵循度。

    

    摘要：arXiv:2608.14089v1 公告类型：新  摘要：部署在大语言模型上的安全分类器通常因两个原因而失败：它们的决策反映了训练期间学习的策略，而非部署者期望的策略，并且随着部署流量的演变，其性能会下降。我们提出了条件验证（RCV），一种轻量级包装器，无需重新训练即可适应现成的安全分类器。RCV从分类器的内部表示中估计每个预测与部署者策略不一致的概率，并选择性地纠正可能错误的预测。相同的正确性估计还提供了用于检测分布漂移的无标签信号，从而启用一个维护循环，该循环更新正确性估计层，仅在必要时进行分类器微调。在三个现成的安全分类器和两个基准数据集上，RCV在每个类别中都提高了对部署者策略的遵循度。

    arXiv:2608.14089v1 Announce Type: new  Abstract: Safety classifiers deployed with large language models often fail for two reasons: their decisions reflect the policy learned during training rather than the deployer's desired policy, and their performance degrades as deployment traffic evolves. We present Regime-Conditional Verification (RCV), a lightweight wrapper that adapts an off-the-shelf safety classifier without retraining it. RCV estimates, from the classifier's internal representations, the probability that each prediction disagrees with the deployer's policy, and selectively corrects predictions likely to be wrong. The same correctness estimates also provide a label-free signal for detecting distribution shift, enabling a maintenance loop that updates the correctness estimation layer and resorts to classifier fine-tuning only when necessary. Across three off-the-shelf safety classifiers and two benchmark datasets, RCV improves adherence to the deployer's policy in every class
    
[^234]: ConVAWG：一个基于检索的针对妇女和女童暴力行为受控合成对话生成框架

    ConVAWG: A Retrieval-Grounded Framework for Controlled Synthetic Dialogue Generation in Violence Against Women and Girls

    [https://arxiv.org/abs/2608.11200](https://arxiv.org/abs/2608.11200)

    ConVAWG是一个基于检索的受控合成对话生成框架，能够生成虐待行为随时间跨事件展开并升级的多场景对话，从而填补了将虐待建模为关系性现象的研究空白。

    

    对话数据为理解针对妇女和女童暴力行为（VAWG）的动态提供了宝贵的洞察——虐待可能出现在单条消息中、随时间在一段对话中逐渐显现，或在与线下事件相关的交流中浮现。然而，隐私和法律限制制约了该领域大规模对话数据集的可用性。现有研究主要聚焦于在线交流中句子层面的毒性，在将虐待建模为一种通常随时间逐步展开的关系性现象方面留下了空白。合成对话生成为填补这一空白提供了一种有前景的方法。我们提出了ConVAWG，一个基于检索的框架，用于生成多场景的VAWG对话，其中虐待行为随时间在多个事件中展开并不断升级。ConVAWG从采样自与英国国家统计局受害者人口统计特征相匹配的人物种子构建场景，并以皇家检控（Crown Prosecution）……（原文在此处截断）

    arXiv:2608.11200v2 Announce Type: replace-cross  Abstract: Conversational data provide valuable insight into the dynamics of Violence Against Women and Girls (VAWG), where abuse may appear in individual messages, emerge across a conversation over time, or surface in exchanges shaped by in-person events. However, privacy and legal constraints limit the availability of large-scale conversational datasets in this domain. Existing research has largely focused on sentence-level toxicity in online communication, leaving a gap in modelling abuse as a relational phenomenon that often unfolds over time. Synthetic dialogue generation offers a promising approach to addressing this gap. We introduce ConVAWG, a retrieval-grounded framework that generates multi-scene VAWG conversations in which abusive behaviour unfolds and escalates across events over time. ConVAWG constructs scenarios from persona seeds sampled to match UK Office for National Statistics victim demographics, grounded in Crown Prose
    
[^235]: PragMatch：一个在视觉语言模型中区分语用不一致与跨模态不匹配的基准

    PragMatch: A Benchmark for Separating Pragmatic Incongruity from Cross-Modal Mismatch in Vision Language Models

    [https://arxiv.org/abs/2608.09772](https://arxiv.org/abs/2608.09772)

    提出了PragMatch受控基准，通过区分语用不一致与跨模态不匹配来检验视觉语言模型在多模态讽刺检测中是否依赖捷径学习，并利用掩蔽与注入实验系统识别和评估了捷径线索的影响。

    

    大型视觉语言模型（LVLMs）在多模态基准测试中表现出强大的性能，但它们究竟是真正地对图像与文本之间的关系进行推理，还是依赖于表面相关性（即所谓的“捷径学习”），这一点仍不清楚。这一问题对于多模态讽刺检测尤为重要，因为成功的预测依赖于识别语用层面的不一致性，而不是简单地将讽刺视为图文不匹配。我们提出了PragMatch，这是一个包含3000个图文对的受控基准，这些图文对源自MMSD2.0，包括原始讽刺样本以及构建的字面样本和困难负样本。除了标准准确率之外，我们还在关系层面进行评估，要求图像的各个匹配条件共同正确，并报告AUROC指标。我们通过系统性掩蔽方法识别出有影响力的捷径线索，并通过针对性的注入实验评估其影响。我们的结果表明……

    arXiv:2608.09772v2 Announce Type: replace  Abstract: Large Vision-Language Models (LVLMs) have demonstrated strong performance on multimodal benchmarks, yet it remains unclear whether they genuinely reason about relationships between images and text or rely on superficial correlations, known as shortcut learning. This question is particularly important for multimodal sarcasm detection, where successful prediction depends on recognizing pragmatic incongruity rather than treating sarcasm as simple image-text mismatch. We introduce PragMatch, a controlled benchmark of 3,000 image-text pairs derived from MMSD2.0, including original sarcastic examples and constructed literal and hard-negative pairs. Beyond standard accuracy, we evaluate at the relation level, requiring joint correctness across an image's matched conditions, and report AUROC. We identify influential shortcut cues through systematic masking and evaluate their impact through targeted injection experiments. Our results show tha
    
[^236]: StepJack：针对多步骤间接提示注入的计算机使用代理安全性基准测试

    StepJack: Benchmarking Computer-Use Agent Safety Against Multi-Step Indirect Prompt Injection

    [https://arxiv.org/abs/2608.06477](https://arxiv.org/abs/2608.06477)

    本文提出StepJack基准，首次系统研究将对抗性目标分解为多个无害子步骤并分布在攻击者链接的网页链中的多步骤间接提示注入攻击，实验表明该攻击可将最先进计算机使用代理的攻击成功率最多提升31.2个百分点。

    

    计算机使用代理（CUA）面临来自间接提示注入的日益增长的威胁，在这种攻击中，对抗性指令被植入到网页等环境中。本文研究了针对CUA的多步骤间接提示注入，其中对抗性目标被分解为多个看似无害的子步骤，并分布在由攻击者链接的一系列引用页面中。我们开发了一个自动化流水线，在分解后的子步骤的执行必须能实现原始目标的约束下，自动分解对抗性目标，同时优化每个分解子步骤的无害性。基于该流水线，我们构建了StepJack，一个包含480个测试用例的CUA安全性基准。我们在StepJack上评估了七个最先进的CUA，发现在固定分解深度下，多步骤攻击提高了七个CUA中四个的攻击成功率（ASR），最多提升31.2个百分点（GPT-5.4-mini：单步时为41.7%……）

    arXiv:2608.06477v2 Announce Type: replace-cross  Abstract: Computer-use agents (CUAs) face a growing threat from indirect prompt injection, where adversarial instructions are planted in the environment such as web pages. In this paper, we study multi-step indirect prompt injection against CUAs, in which the adversarial goal is decomposed into multiple innocuous-looking sub-steps and distributed across a chain of referenced pages linked by the attacker. We develop a pipeline to automatically decompose an adversarial goal under the constraint that the execution of the decomposed sub-steps must achieve the original goal while optimizing the innocuousness of each decomposed sub-step. With this pipeline, we build StepJack, a CUA safety benchmark with 480 test examples. We evaluate seven state-of-the-art CUAs on StepJack and find that at a fixed decomposition depth, multi-step attacks raise attack success rate (ASR) on four of seven CUAs, by up to 31.2 points (GPT-5.4-mini: 41.7% at single-s
    
[^237]: 当注意力失明时：ALiBi位置编码中的数值失效

    When Attention Goes Blind: Numerical Failure in ALiBi Positional Encodings

    [https://arxiv.org/abs/2608.03994](https://arxiv.org/abs/2608.03994)

    本研究揭示了ALiBi位置编码中线性偏置导致浮点下溢、使注意力头部分失明的失效模式，并发现通过截断防止下溢不影响模型性能，而采用显式斜率的对数缩放距离能显著提升关联检索能力，尤其在超出训练上下文时效果更佳。

    

    我们发现了一种此前被忽视的ALiBi位置编码失效模式：其线性增长的偏置最终会导致浮点精度下溢，从而使大量注意力权重归零，导致受影响的注意力头部分失明。我们分析了这种失效模式，形式化了每个注意力头失明的距离，并在预训练的ALiBi模型中确认了这种现象的存在。为了评估其影响，我们使用调整后的斜率和四种缓解策略（单独及组合使用）预训练了1.48亿参数的解码器模型。我们发现，通过截断来防止下溢并不会改变下游基准测试和关联检索的性能，这表明下溢不一定会降低ALiBi模型的性能。相比之下，具有显式斜率的对数缩放距离显著提升了关联检索性能，尤其是在超出训练上下文的场景中。基于这些发现，我们提供了具体的建议

    arXiv:2608.03994v2 Announce Type: replace  Abstract: We identify a previously overlooked failure mode of ALiBi positional encoding: its linearly growing bias eventually underflows floating-point precision, which zeroes out a large fraction of attention weights and renders the affected attention heads partially blind. We analyze this failure mode, formalize the distance at which each head goes blind, and confirm its occurrence in pretrained ALiBi models. To assess its impact, we pretrain 148M-parameter decoder models with altered slopes and four mitigation strategies, individually and in combination. We find that preventing underflow by clamping leaves performance on downstream benchmarks and associative retrieval unchanged, indicating that underflow does not necessarily degrade ALiBi models. In contrast, log-scaled distances with explicit slopes substantially improve associative retrieval, especially beyond the training context. Based on these findings, we provide concrete recommendati
    
[^238]: MultiGlobeQA：一个面向地理空间推理的多语言、全球多样化基准

    MultiGlobeQA: A Multilingual and Globally Diverse Benchmark for Geospatial Reasoning

    [https://arxiv.org/abs/2608.03882](https://arxiv.org/abs/2608.03882)

    MultiGlobeQA是一个包含46,060个问答对、覆盖201个国家和地区、支持17种语言的多语言地理空间推理基准，其基于执行的标准答案揭示了LLMs在几何与拓扑空间计算上的严重不足。

    

    地理空间推理，即对现实世界实体计算距离、包含关系及其他空间关系，是导航和物流的核心，然而大型语言模型（LLMs）尽管拥有丰富的地理知识，却在所需的几何与拓扑计算上表现不佳。现有基准只能部分定位这些失败：它们是合成的或小规模的，基本为单语言，并且对地理覆盖范围的控制有限。我们提出了MultiGlobeQA，一个包含46,060个问答对的多语言基准，涵盖14个空间函数族和15种答案格式，并在三个知识图谱上提供基于执行的标准答案。它通过收入和密度分层抽样覆盖了201个国家和地区，提供英语以及另外16种高资源和低资源语言的平行问题。在参数化、推理和智能体等多种设置下，LLMs在需要网格索引的任务上表现崩溃……

    arXiv:2608.03882v2 Announce Type: replace-cross  Abstract: Geospatial reasoning, i.e., computing distances, containment, and other spatial relations over real-world entities, is central to navigation and logistics, yet large language models (LLMs) struggle with the required geometric and topological computation despite considerable geographic knowledge. Existing benchmarks localize these failures only partially: they are synthetic or small-scale, largely monolingual, and offer limited control over geographic coverage. We introduce MultiGlobeQA, a multilingual benchmark of 46,060 question-answer pairs spanning 14 spatial-function families and 15 answer formats, with execution-based ground truth over three knowledge graphs. It covers 201 countries and territories via income- and density-stratified sampling, with parallel questions in English and 16 additional high- and low-resource languages. Across parametric, reasoning, and agentic settings, LLMs collapse on tasks requiring grid indexi
    
[^239]: VetScore：面向带引用的兽医长文本问答的风险加权事实核查方法

    VetScore: Risk-Weighted Fact Verification for Veterinary Long-Form QA with Citations

    [https://arxiv.org/abs/2608.03675](https://arxiv.org/abs/2608.03675)

    提出了VetScore——一种多步骤评估方法，通过将兽医长文本问答输出分解为单个声明、评估每个声明的潜在危害程度及其对引用摘录的忠实性，最终计算风险加权的事实核查分数。

    

    引用摘录可用于提高生成输出的可靠性及其对所引来源的忠实性，这在人类医学和兽医学等高风险领域尤为重要。然而，这并不能保证生成的声明忠实于所提供的摘录。我们提出了VetScore，这是一种用于兽医长文本问答的多步骤评估方法，旨在评估生成的声明在多大程度上得到所提供摘录的支持，并根据每个声明的潜在危害程度对这一信息进行加权。VetScore首先对输出进行分段并将其分解为单个声明，然后针对每个声明的潜在危害程度进行评分，评估其对源摘录的忠实性，最后计算整体的风险调整分数。我们收集了一个由专家标注的元评估数据集，并应用项目反应理论（item response theory）模型来分析标注者对潜在危害的敏感性并对其进行聚合。

    arXiv:2608.03675v2 Announce Type: replace  Abstract: Citation excerpts can be used to increase the reliability of generated outputs and their faithfulness to cited sources, which is especially important in high-stakes domains such as human and veterinary medicine. However, this does not guarantee that generated claims are faithful to the provided excerpts. We present VetScore, a multi-step evaluation method for veterinary long-form question answering, designed to assess how well generated claims are supported by the provided excerpts, weighing this information by each claim's harm potential. VetScore first segments the output and decomposes it into individual claims, then scores each claim with respect to its harm potential, evaluates its faithfulness to source excerpts, and finally calculates the overall risk-adjusted score. We collect an expert-annotated meta-evaluation dataset and apply an item response theory model to analyze the annotators' sensitivity to harm potential and to agg
    
[^240]: 非结构化生物医学文本标注的共识度量方法

    Consensus Measures for Unstructured Biomedical Text Annotations

    [https://arxiv.org/abs/2608.03529](https://arxiv.org/abs/2608.03529)

    该论文研究了如何量化开放式生物医学文本标注的评分者间信度，并通过实验比较了嵌入方法、大语言模型和自然语言推理等多种语义等价度量方法在可扩展性与区分能力上的权衡。

    

    生物医学文献正越来越多地被挖掘出超出其原始写作目的的知识。由于目标概念事先未知，标注者倾向于使用开放式标签，而这类标签之间的一致性难以量化。我们研究了在生物医学标注任务中，标注者提供非结构化文本时的软性评分者间信度。合成实验表明，软性信度可以通过多种语义等价性度量方法来量化，且度量方法的选择会影响估计的失效模式。嵌入方法具有可扩展性，但在区分相似但不同的概念时存在局限。大语言模型前景可观，但在估计偶然一致性时的可扩展性受限。最后，基于自然语言推理的度量方法可以作为一种折中方案，但应用于长篇标注时需要谨慎。

    arXiv:2608.03529v3 Announce Type: replace  Abstract: Biomedical literature is increasingly mined for knowledge beyond the questions it was written to answer. Because the target concepts are not known in advance, annotators prefer open-ended labels, whose agreement is hard to quantify. We study soft inter-rater reliability for annotators providing unstructured texts for biomedical annotation tasks. Synthetic experiments show that soft reliability can be quantified using a variety of semantic equivalence measures, and that the choice of measure affects failure modes of the estimation. Embeddings are scalable, but limited when differentiating similar but distinct concepts. Large language models are promising, but limited by scalability for estimating agreement by chance. Finally, measures based on natural language inference can be a compromise, but application to long form annotations requires care.
    
[^241]: Progress-JEPA：面向潜在世界模型预测控制的规划感知表征学习

    Progress-JEPA: Plan-Aware Representation Learning for Latent World Model Predictive Control

    [https://arxiv.org/abs/2607.25337](https://arxiv.org/abs/2607.25337)

    提出 Progress-JEPA，在保留 JEPA 编码器-预测器骨干的同时，从无奖励轨迹中挖掘有向的时间进度代价作为监督信号，使潜在世界模型预测控制能够按目标进度对多步想象的未来进行排序，而非依赖表征学习副产品式的嵌入距离。

    

    联合嵌入预测架构通过在表征空间中进行预测而非重构像素来学习世界模型，这使其成为基于离线演示日志进行潜在模型预测控制的天然骨干网络。然而，JEPA 式训练优化的是短时程的潜在预测，而规划需要根据目标进度对想象出的多个未来进行多步排序。以往的 JEPA 规划器通常从嵌入几何（典型的是潜在欧氏距离）中继承这种排序，但该距离只是表征学习的副产品，并非从日志中挖掘出的进度代价。我们提出 Progress-JEPA，它保留了 LeWM 编码器-预测器骨干网络，并从无奖励轨迹中挖掘出有向的时间代价：同一条轨迹内的步序提供正样本目标，跨轨迹的配对充当启发式负样本，而一个 rollout 一致性项则与规划器的时程相匹配。所挖掘的监督信号承担两种作……

    arXiv:2607.25337v3 Announce Type: replace  Abstract: Joint-Embedding Predictive Architectures (JEPAs) learn world models by predicting in representation space rather than reconstructing pixels, making them a natural backbone for latent model predictive control from offline demonstration logs. JEPA-style training optimizes short-horizon latent prediction, whereas planning requires a multi-step ranking of imagined futures by goal progress. Prior JEPA planners often inherit that ranking from embedding geometry, typically latent Euclidean distance, which arises as a byproduct of representation learning rather than as a progress cost mined from the logs. We propose Progress-JEPA, which retains the LeWM encoder-predictor backbone and mines a directed temporal cost from reward-free trajectories: same-trajectory step order supplies positive targets, cross-trajectory pairs act as heuristic negatives, and a rollout-consistency term matches the planner horizon.The mined supervision serves two rol
    
[^242]: 多样性指标真的在度量多样性吗？——LLM集成中多数投票增益的能力控制审计

    Are Diversity Metrics Measuring Diversity? A Capability-Controlled Audit of Majority-Vote Gain in LLM Ensembles

    [https://arxiv.org/abs/2607.20768](https://arxiv.org/abs/2607.20768)

    本研究通过对三个基准上多模型集成的能力控制审计发现，常用的LLM多样性指标几乎不提供超出成员能力的信息——多数投票集成极少超越最强单模型，且严格多样性与平均错误率近乎共线。

    

    对多个大语言模型（LLM）进行多数投票时，人们通常期望其受益于多样性，且多样性度量常被用来选择要组合的模型。我们探究这五种此类指标是否能在构成成员能力之外，为多数投票增益提供额外信息。我们在显式能力控制下，研究这些指标与“相对于最强成员的增益”之间的关联。我们采用三个实验设置：MMLU-Pro（30个模型，453个完整题目）、TruthfulQA（22个模型，400个题目；选项顺序随机化）和 MuSiQue（20个模型，578个题目；正确计数诊断）。我们发现三个主要结果。第一，“神谕”式互补性很常见，但规模为3的投票集成仅在9.95%、4.68%和0.61%的集成组合中超过最强成员。第二，严格多样性与“1减平均准确率”几乎完全共线（rho=+0.991/+0.988/+0.967）；一个精确恒等式解释了这种关系的很大部分，而观察到的强度取决于模型池。第三，最佳+均值受控……（原文摘要在此处截断）

    arXiv:2607.20768v2 Announce Type: replace-cross  Abstract: Majority voting over LLMs is often expected to benefit from diversity, and diversity measures are often used to choose models to combine. We ask whether five such measures provide information about majority-vote gain beyond constituent capability. We study their associations with gain over the strongest member under explicit capability controls. We use three settings: MMLU-Pro (30 models, 453 complete items), TruthfulQA (22 models, 400 items; randomized option order), and MuSiQue (20 models, 578 items; correctness-count diagnostic). We find three main results. First, oracle complementarity is common, but size-3 voting beats the strongest member in only 9.95%, 4.68%, and 0.61% of ensembles. Second, strict diversity is nearly collinear with one minus mean accuracy (rho=+0.991/+0.988/+0.967). An exact identity explains much of this relationship, while the observed strength depends on the model pool. Third, best+mean controlled ass
    
[^243]: SAE-StatSteer：面向大语言模型免优化激活转向的统计共识特征选择方法

    SAE-StatSteer: Statistical Consensus Feature Selection for Optimization-Free Activation Steering of Large Language Models

    [https://arxiv.org/abs/2607.19364](https://arxiv.org/abs/2607.19364)

    SAE-StatSteer提出了一种透明且免优化的激活转向流水线，通过六个可靠性条件筛选SAE特征，再用F检验、KSG互信息和Cohen's d三种统计量的Borda共识进行特征选择，并以Cohen's d加权组合解码器方向，实现对大语言模型行为的可审计轻量级控制。

    

    激活转向在推理时向残差流中添加一个方向，能够在无需微调的情况下实现轻量级的行为控制。稀疏自编码器（SAE）可以将稠密激活分解为近似单语义的特征基，从而使这类干预具备可审计性。我们提出了SAE-StatSteer，一个透明且无需优化的流水线。该方法首先通过六个可靠性条件筛选特征，然后利用三项统计量——F检验、KSG互信息和Cohen's d——的无加权Borda共识对筛选后的特征进行排序，最后使用Cohen's d权重组合所选的SAE解码器行。我们在四个行为领域上对三个Gemma系列模型进行了评估，并与七个稠密或基于SAE的基线方法进行比较。我们的质量条件评估协议要求在实现属性偏移的同时保持相关性、丰富性和连贯性。原始成功率会系统性地高估可用的控制能力，因为过强的属性偏移往往会损害生成质量……

    arXiv:2607.19364v3 Announce Type: replace  Abstract: Activation steering adds a residual-stream direction at inference time, providing lightweight behavioral control without fine-tuning. Sparse autoencoders (SAEs) can make such interventions auditable by decomposing dense activations into an approximately monosemantic feature basis. We introduce SAE-StatSteer, a transparent, optimization-free pipeline. It first filters features through six reliability conditions, then ranks the survivors by an unweighted Borda consensus over three statistics, an $F$-test, KSG mutual information, and Cohen's $d$, and finally combines the selected SAE decoder rows using Cohen's-$d$ weights. We evaluate three Gemma-family models across four behavioral domains against seven dense or SAE-based baselines. Our quality-conditioned protocol requires attribute movement while preserving relevance, richness, and coherence. Raw success systematically overstates usable control because strong shifts often degrade gen
    
[^244]: 超越分数预测：基于量规奖励强化学习的大语言模型作文评分与反馈生成

    Beyond Score Prediction: LLM-Based Essay Scoring and Feedback Generation via Reinforcement Learning with Rubric Rewards

    [https://arxiv.org/abs/2607.19219](https://arxiv.org/abs/2607.19219)

    该论文提出RLAES统一框架，通过带量规奖励的强化学习联合优化作文评分与反馈生成，并创新性地引入基于量规的反馈评估方法与自适应门控反馈优化机制，使反馈质量可量化评估并高效提升。

    

    大语言模型（LLM）已被广泛应用于自动作文评分（AES）和自动反馈生成（AFG）。然而，现有研究主要依赖提示工程或监督微调，而针对强化学习（RL）后训练以及反馈质量自动评估的系统性研究仍然有限。我们提出了RLAES，这是一个统一的大语言模型框架，通过强化学习联合优化作文评分与反馈生成。为了使反馈质量可测量、可解释并可用于训练，我们引入了基于量规的反馈评估（RFE），这是一个以作文内容为依据的反馈评估框架，包含166个细粒度的二元量规项以及LLM作为评判者。基于RFE，我们进一步提出了自适应门控反馈优化（AGFO），在强化学习过程中按需激活基于量规的反馈奖励，在降低评估开销的同时提升反馈质量。我们还提出了相邻……（原文摘要在此处截断）

    arXiv:2607.19219v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have been widely applied to automated essay scoring (AES) and automated feedback generation (AFG). However, existing studies rely primarily on prompt engineering or supervised fine-tuning, while systematic research on reinforcement learning (RL) post-training and automated evaluation of feedback quality remains limited. We propose RLAES, a unified LLM framework that jointly optimizes essay scoring and feedback generation through RL. To make feedback quality measurable, interpretable, and usable for training, we introduce Rubric-based Feedback Evaluation (RFE), an essay-grounded feedback evaluation framework comprising 166 fine-grained binary rubric items and an LLM-as-judge. Building on RFE, we propose Adaptive Gated Feedback Optimization (AGFO), which activates rubric-based feedback rewards on demand during RL, reducing evaluation overhead while improving feedback quality. We also propose Adjacent 
    
[^245]: 训练连续思维链模型：两种范式的故事

    Training Continuous Chain of Thought Models: A Tale of Two Regimes

    [https://arxiv.org/abs/2607.16972](https://arxiv.org/abs/2607.16972)

    提出了C-MTP——一种更简单快速的直接监督方法，将每个潜在表示建模为CoT轨迹嵌入的平均值，从而超越先前的直接监督方法并与间接监督方法表现相当，同时将连续CoT的评估扩展到具有更长推理轨迹的复杂任务。

    

    连续思维链方法用一串简短的密集潜在表示来取代冗长的推理轨迹。早期的连续CoT方法通过间接方式监督潜在表示，使其最终状态与冗长推理轨迹的最终状态相匹配，这需要在训练过程中进行缓慢的自回归生成。我们提出了C-MTP，这是一种更简单、更快速的直接监督方法，它将每个潜在表示建模为待压缩的CoT轨迹中各token嵌入的平均值。我们的方法优于一种先前的直接监督方法（该方法近似被压缩token的分布），并且在现有评估设置中使用简化的CoT轨迹（少于100个token）时，与较慢的间接监督方法表现相当。最后，我们将连续CoT方法的评估扩展到具有更长推理轨迹（≥数百个推理token）的复杂任务。我们发现直接和间接监督……

    arXiv:2607.16972v2 Announce Type: replace  Abstract: Continuous Chain-of-Thought methods replace verbose reasoning traces with a short sequence of dense latent representations. Earlier continuous CoT methods indirectly supervise the latent representations such that their final states match that of verbose reasoning traces, requiring autoregressive, slow generation during training. We introduce C-MTP, a simpler, faster direct supervision approach that models each latent as an average of the embeddings in the CoT traces to be compressed. Our approach outperforms a prior direct supervision method that approximates the distribution of compressed tokens, and performs competitively with slower indirect supervision approaches in the existing evaluation setup with simplified CoT traces (less than 100 tokens). Lastly, we extend the evaluation of Continuous CoT methods to complex tasks with longer reasoning traces ($\ge$ a few hundred reasoning tokens). We find both direct and indirect supervisi
    
[^246]: 面向行为矛盾与犹豫识别的基于ASR擦除时间的情感标记融合方法

    Affective Marker Fusion with ASR-Erased Time for Behavioural Ambivalence and Hesitancy Recognition

    [https://arxiv.org/abs/2607.11120](https://arxiv.org/abs/2607.11120)

    该论文通过消融实验证明先前系统的跨模态冲突算子并无实际贡献（其影响甚至小于随机种子变化），并提出基于可靠性门控的情感标记融合（AMF）方法，结合ASR擦除时间特征来识别行为矛盾与犹豫。

    

    矛盾与犹豫（A/H）指个体同时对某一行为既被吸引又被排斥的状态，它是数字化行为改变系统的关键触发信号。与情感计算中研究的典型情绪不同，A/H没有一致的面部表现特征，而是通过语言、语音和时间信息中的稀疏线索显现出来。先前系统将A/H建模为跨模态冲突，将多个预训练编码器与显式的分歧算子相结合，然而没有任何工作验证过冲突算子本身是否真正有贡献。我们在BAH语料库上进行了这一分离实验，发现冲突算子并无帮助：在编码器和训练过程固定的情况下，更换算子对性能的影响甚至小于更换随机种子，而表示方式的选择影响更大，集成权重与决策阈值的选择则影响最大。基于这些发现，我们提出了情感标记融合（AMF），一种基于可靠性门控的融合方法。

    arXiv:2607.11120v2 Announce Type: replace-cross  Abstract: Ambivalence and hesitancy (A/H) means being drawn toward and away from a behaviour at the same time. It is a key trigger signal for digital behaviour-change systems. Unlike the canonical emotions studied in affective computing, A/H has no consistent facial signature. It surfaces instead through sparse cues in language, speech, and timing. Prior systems model A/H as cross-modal conflict, pairing several pretrained encoders with explicit disagreement operators. However, none of them isolates whether the conflict operator contributes anything. We run that isolation on the BAH corpus and find it does not help: with encoders and training fixed, changing the operator moves performance less than changing the random seed does, while representation choice matters more and the selection of ensemble weights and decision threshold matters most. Guided by these findings we propose Affective Marker Fusion (AMF), a reliability-gated fusion of
    
[^247]: FindMyText：大规模网络爬取语料库中稳健、可扩展的文本包含检测方法

    FindMyText: Robust, Scalable Detection of Text Containment in Large Web-Crawled Corpora

    [https://arxiv.org/abs/2607.10020](https://arxiv.org/abs/2607.10020)

    FindMyText通过在传统文档指纹技术基础上显式捕获匹配指纹链，实现对大规模网络语料库中文本包含关系的稳健、可扩展检测，能够可靠识别近似逐字的文本副本并优于现有方法。

    

    识别某个文本段落是否存在于大型语料库中，是版权合规、抄袭检测和数据集审计等任务的核心问题。本文提出了FindMyText，这是一种用于检测文本包含的新方法——即判断某个文本片段是否部分或完整地出现在给定语料库中。该方法建立在已有的文档指纹技术之上，但通过引入一种显式捕获匹配指纹链的机制对其进行了扩展。通过识别这样的指纹链，该方法能够可靠地检测给定文本的近似逐字副本。使用专门为评估文本包含而设计的基准测试程序，我们证明FindMyText优于其他替代方法。FindMyText的代码可在 https://github.com/NorskRegnesentral/FindMyText 获取。

    arXiv:2607.10020v3 Announce Type: replace-cross  Abstract: Identifying whether a text passage is present in a large corpus is central for tasks such as copyright compliance, plagiarism detection, and dataset auditing. This paper presents FindMyText, a new method for detecting text containment - that is, for determining whether a text fragment appears, in part or in full, in a given corpus. The approach builds on prior techniques for document fingerprinting, but extends them with a mechanism to explicitly capture chains of matching fingerprints. By identifying such chains, the approach can reliably detect near-verbatim copies of a given text. Using a benchmarking procedure specifically designed to evaluate text containment, we show that FindMyText outperforms alternative methods. FindMyText can be found at https://github.com/NorskRegnesentral/FindMyText
    
[^248]: 强化学习后训练构建组合推理策略

    RL Post-Training Builds Compositional Reasoning Strategies

    [https://arxiv.org/abs/2607.07646](https://arxiv.org/abs/2607.07646)

    强化学习后训练并非只是放大预训练模型已有的基础技能，而是通过“先强化基础规约、再发现顺序与并行组合程序”的分阶段组合机制，将基础技能重组为新的更高层级推理策略，从而解决预训练模型几乎无法解决的问题。

    

    强化学习（RL）后训练仅仅是放大基础模型中已经潜在存在的基础技能，还是能够将基础技能组合成新的更高层级策略？我们在一个完全可观测的重写语法环境中研究这个问题，在该环境中预训练分布是已知的，且每一个生成的重写都可以被审计。Transformer模型首先在基础符号重写链上进行预训练，然后在一个基于Trace的推理任务上进行后训练，仅使用二元的最终答案奖励。强化学习能够解决那些预训练模型即使在更大的采样预算下也极少能解决的保留测试问题，而拒绝采样微调虽然早期有所提升但随后趋于停滞。Trace分析显示，强化学习通过一种分阶段的组合机制重新组织基础能力：它首先强化基础规约，然后发现有效的组合程序，包括将有序的基础收缩链折叠起来的顺序组合，以及并行组合……

    arXiv:2607.07646v2 Announce Type: replace  Abstract: Does RL post-training merely amplify primitive skills already latent in a base model, or can it compose primitive skills into new higher-level strategies? We study this question in a fully observable rewrite-grammar environment where the pretraining distribution is known and every generated rewrite can be audited. A Transformer is pretrained on primitive symbol-rewrite chains and post-trained on a Trace-based reasoning task with only a binary final-answer reward. RL solves held-out problems that remain rarely solved by the pretrained model even under much larger sampling budgets, while rejection fine-tuning improves early but plateaus. Trace analysis shows that RL reorganizes primitive competence through a phased compositional mechanism: it first strengthens primitive reductions, then discovers valid composed procedures. These include sequential compositions, which collapse ordered chains of primitive contractions, and parallel compo
    
[^249]: MultAttnAttrib：免训练的长文档问答多模态归因方法

    MultAttnAttrib: Training-Free Multimodal Attribution in Long Document Question Answering

    [https://arxiv.org/abs/2607.01420](https://arxiv.org/abs/2607.01420)

    MultAttnAttrib是一种免训练、利用预填充阶段注意力头和校准阈值来定位证据的多模态归因方法，可对长文档问答中的答案进行细粒度归因，并配套提出了涵盖六个领域的多模态归因评测基准MultAttrEval。

    

    随着有据可依的问答系统越来越多地部署在AI助手中，将生成的答案准确归因到证据对于用户信任和模型安全至关重要。尽管单模态归因已被深入研究，但多模态场景仍缺乏充分探索。我们提出了MultAttnAttrib，一种免训练且由标签监督的归因方法，通过读取模型的预填充过程、选定的注意力头以及校准的阈值，在文档内定位源证据。在四个视觉语言模型上的实验发现，检索头在各模态间广泛共享，但排名最高的检索头是模态特异的，且图像检索头始终比文本检索头集中于更深的层。鉴于长篇文档中缺乏细粒度的多模态归因研究，我们还提出了MultAttrEval基准，其中包含跨六个领域、经过验证的真实归因标注。MultAttnAttrib的表现优于现有的（摘要在此处截断）

    arXiv:2607.01420v4 Announce Type: replace-cross  Abstract: As grounded QA systems are increasingly deployed in AI assistants, accurately attributing generated answers to evidence is critical for user trust and model safety. While unimodal attribution has been explored in depth, the multimodal setting remains under-researched. We introduce MultAttnAttrib, a training-free and label-supervised attribution method that reads a model's prefill pass, selected attention heads, and calibrated thresholds to locate source evidence within a document. Across four VLMs, we find that retrieval heads are broadly shared across modalities, but the highest-ranked retrieval heads are modality-specific, with image-retrieval heads consistently concentrated in deeper layers than text-retrieval heads. Given the lack of fine-grained multimodal attribution in long-form documents, we also propose MultAttrEval, which comes with validated ground-truth attributions across six domains. MultAttnAttrib outperforms eve
    
[^250]: 面向检索增强生成的双置信度对比解码

    Dual-Confidence Contrastive Decoding for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2607.00570](https://arxiv.org/abs/2607.00570)

    本文提出了无需训练的双置信度对比解码方法DCCD以及DRQA企业级事实冲突问答基准，用于解决多文档检索增强生成中检索文档之间的上下文内部冲突问题。

    

    检索增强生成（RAG）通常要求模型基于多个检索到的文档回答问题，其中只有部分来源是相关的，且检索到的文档集合可能包含过时、嘈杂或相互冲突的证据。现有的对比解码方法主要关注解决模型内部记忆与检索上下文之间的冲突。与此不同，我们研究了多文档RAG中上下文内部冲突这一互补问题。为评估这一设定，我们引入了DRQA，这是一个源于企业深度研究场景的事实冲突问答基准，其中答案基于合成的企业特定事实构建，这些事实被特意设计为无法从模型内部记忆中恢复。我们进一步提出了双置信度对比解码，这是一种无需训练的解码方法，它结合了文档级置信度（用于估计某个文档对于回答问题是否足够）……

    arXiv:2607.00570v2 Announce Type: replace  Abstract: Retrieval-augmented generation (RAG) often requires models to answer questions from multiple retrieved documents, where only some sources are relevant and the retrieved bundle may contain stale, noisy, or conflicting evidence. Existing contrastive decoding methods primarily focus on resolving conflicts between the model's internal memory and the retrieved context. In contrast, we study the complementary problem of intra-context conflict in multi-document RAG. To evaluate this setting, we introduce DRQA, a factual-conflict question answering benchmark derived from enterprise deep-research scenarios, where answers are grounded in synthetic enterprise-specific facts that are designed not to be recoverable from the model's internal memory. We further propose Dual-Confidence Contrastive Decoding (DCCD), a training-free decoding method that combines document-level confidence, which estimates whether a document appears sufficient for answer
    
[^251]: 理解扩散大语言模型中的评估错觉

    Understanding Evaluation Illusion in Diffusion Large Language Models

    [https://arxiv.org/abs/2606.29228](https://arxiv.org/abs/2606.29228)

    该论文揭示了扩散大语言模型解码方法评估中的“评估错觉”——其性能提升高度依赖提示词设计，即使微小的提示变化也会导致不同方法在基准测试中的排名不一致。

    

    尽管具备并行解码能力，扩散大语言模型（dLLMs）仍需要许多去噪步骤来维持生成质量，这推动了近期对高效解码策略的研究。然而，现有研究即使在看似相同的评估设置下也报告了不一致的基准测试结果，这削弱了关于dLLM解码结论的可靠性。为了理解这一问题，我们在多种评估协议下对现有的dLLM解码方法进行了全面的实证研究。我们的分析表明，解码方法的性能提升高度依赖于提示词，导致不同提示模板下方法排名不一致。我们进一步将这种评估不一致性归因于并行解码方法对提示设计的高度敏感性，即使微小的提示变化也会显著改变生成行为。值得注意的是，我们发现精心选择的提示模板（原文截断）

    arXiv:2606.29228v3 Announce Type: replace  Abstract: Despite the capability of parallel decoding, diffusion large language models (dLLMs) require many denoising steps to maintain generation quality, motivating recent research on efficient decoding strategies. However, existing studies have reported inconsistent benchmark results even in seemingly identical evaluation settings, undermining the reliability of conclusions about dLLM decoding. To understand this issue, we perform a comprehensive empirical study of existing dLLM decoding methods across diverse evaluation protocols. Our analysis reveals that the performance gains of decoding methods are highly prompt-dependent, resulting in inconsistent rankings of methods across prompt templates. We further attribute this evaluation inconsistency to the high sensitivity of parallel decoding methods to prompt design, where even minor prompt variations can significantly alter generation behavior. Notably, we find that a well-chosen prompt tem
    
[^252]: 大语言模型准备好辅助医生了吗？PhysAssistBench：面向交互式医患-电子病历辅助的基准

    Are LLMs Ready to Assist Physicians? PhysAssistBench for Interactive Doctor-Patient-EHR Assistance

    [https://arxiv.org/abs/2606.18613](https://arxiv.org/abs/2606.18613)

    该论文提出了PhysAssistBench——首个基于真实MIMIC-IV病例、通过可交互且以病历为依据的“智能体患者”模拟医患-电子病历协同辅助场景的基准，提供1,296条经医生验证的双语评估对话轮次，用于检验大语言模型在真实临床辅助中协同多项能力的表现。

    

    医疗大语言模型在近期最可能的定位是辅助而非取代医生，然而当前的评估往往只测试孤立的能力：临床知识、电子病历系统交互或患者沟通。而医生辅助要求在同一交互中协同这些能力——医生会提出不明确的请求，患者会含糊地描述症状，电子病历系统则要求精确的工具使用。我们提出了PhysAssistBench，一个用于交互式医患-电子病历辅助的基准。PhysAssistBench基于真实的MIMIC-IV病例构建，采用可扩展的流程来构建智能体患者：这类交互式的、以病历为依据的智能体能够将静态的电子病历记录转化为多轮临床场景，同时保持临床事实的准确性。PhysAssistBench提供了一个精心整理的双语评估集，包含1,296条经人工审核和医生验证的对话轮次。对领先大语言模型的实验表明……（原文摘要在此处截断）

    arXiv:2606.18613v4 Announce Type: replace-cross  Abstract: The most plausible near-term role of medical LLMs is to assist rather than replace physicians, yet current evaluations often test isolated capabilities: clinical knowledge, EHR system interaction, or patient communication. Physician assistance instead requires coordinating these capabilities within the same interaction, where physicians issue underspecified requests, patients describe symptoms ambiguously, and EHR systems demand precise tool use. We introduce PhysAssistBench, a benchmark for interactive doctor-patient-EHR assistance. Built from real MIMIC-IV cases, PhysAssistBench uses a scalable pipeline to construct agentic patients: interactive, record-grounded agents that turn static EHR records into multi-turn clinical scenarios while preserving clinical factuality. PhysAssistBench provides a curated bilingual evaluation set of 1,296 manually reviewed and physician-validated turns. Experiments with leading LLMs show that c
    
[^253]: ADORE：基于检索证据的相关性反馈的迭代式查询扩展

    ADORE: Iterative Query Expansion with Retrieval-Grounded Relevance Feedback

    [https://arxiv.org/abs/2606.13905](https://arxiv.org/abs/2606.13905)

    ADORE 提出了一种迭代式查询扩展框架，通过将检索结果转化为相关性反馈，指导 LLM 在每轮扩展中强化有效词项、补充覆盖不足的内容并抑制误导性词汇，从而显著提升检索质量。

    

    基于 LLM 的查询扩展通过为查询补充额外上下文来提升检索效果。然而，大多数方法仍然是生成驱动的，在不检查目标语料库响应的情况下就产生看似合理的扩展。这可能引入检索漂移、放大误导性词汇，或遗漏能够区分相关文档与不相关文档的关键术语。我们认为，有效的查询扩展需要基于检索结果的反馈，而不仅仅是单次生成或未经验证的迭代。我们提出了 ADORE（ADapt、Observe、Relevance Evaluate，即自适应、观察、相关性评估），这是一个迭代框架，将检索结果转化为后续查询扩展的反馈。在每一轮中，LLM 生成伪段落，检索器揭示语料库的响应，相关性评估器则根据原始查询对检索到的文档进行评估。这些判断可以识别出应当强化的内容、仍然覆盖不足的内容以及应当抑制的内容。在 TREC Deep Learning、BEIR 等基准上进行了验证。

    arXiv:2606.13905v2 Announce Type: replace-cross  Abstract: LLM-based query expansion improves retrieval by enriching the query with additional context. Yet most methods remain generation-driven, producing plausible expansions without checking how the target corpus responds. This can introduce retrieval drift, amplify misleading vocabulary, or miss terms that distinguish relevant from non-relevant documents. We argue that effective query expansion requires retrieval-grounded feedback, not just single-pass generation or unverified iteration. We introduce ADORE (ADapt, Observe, Relevance Evaluate), an iterative framework that turns retrieval outcomes into feedback for subsequent query expansions. At each round, an LLM generates pseudo-passages, a retriever exposes the corpus response, and a relevance assessor evaluates retrieved documents against the original query. These judgments identify what to reinforce, what remains undercovered, and what to suppress. Across TREC Deep Learning, BEIR
    
[^254]: Polar：一个用于评估大语言模型政治偏见的基准

    Polar: A Benchmark for Evaluating Political Bias in LLMs

    [https://arxiv.org/abs/2606.12922](https://arxiv.org/abs/2606.12922)

    提出了Polar基准，通过选项级似然概率在美韩两种政治语境和八个议题类别上测量38个大语言模型的政治偏见，发现所有模型在美国内容上均偏向左翼进步立场，且展示语言本身即可改变测得的偏见结果。

    

    大语言模型（LLM）中的政治偏见日益重要，但在不同的政治和语言环境下难以进行可复现的测量。我们提出了Polar，一个包含4,026个实例的多项选择基准，它通过选项级别的似然概率而非基于提示的生成方式来测量政治偏见。Polar涵盖源自宣言项目的两个意识形态维度和八个议题类别，并在美国和韩国的政治语境中并行评估模型。在38个大语言模型上的实验显示，测得的偏见随政治语境、议题类别、模型组和展示语言的变化而系统性变化。所有模型在美国政治内容上都倾向于左翼进步立场，但在韩国内容上则表现出更为居中和混合的模式。翻译实验进一步表明，仅展示语言本身就能改变测得的偏见。这些发现凸显了开展多语言、跨语境政治偏见评估的必要性。

    arXiv:2606.12922v2 Announce Type: replace  Abstract: Political bias in large language models (LLMs) is increasingly significant, but difficult to measure reproducibly across political and linguistic contexts. We introduce Polar, a 4,026-instance multiple-choice benchmark that measures political bias through option-level likelihoods rather than prompt-based generation. Polar covers two ideological axes and eight issue categories derived from the Manifesto Project, and evaluates models in parallel across U.S. and South Korean political contexts. Across 38 LLMs, measured bias varies systematically with political context, issue category, model group, and presentation language. All models lean left-progressive on U.S. political content, but show more centered and mixed patterns on South Korean content. Translation experiments further show that presentation language alone can shift measured bias. These findings highlight the need for multilingual and cross-contextual evaluation of political 
    
[^255]: 无需受保护属性的去偏：从文本档案中擦除潜在概念

    Debiasing Without Protected Attributes: Latent Concept Erasure from Textual Profiles

    [https://arxiv.org/abs/2606.12088](https://arxiv.org/abs/2606.12088)

    提出H-SAL方法，利用自我描述文本作为隐式信号进行事后概念与属性擦除，在无法直接访问受保护属性的情况下实现语言模型去偏，并发布了基于Stack Exchange的多领域公平性基准用于评估。

    

    自然语言处理（NLP）领域的大多数公平性研究都假设可以直接访问诸如性别、种族或国籍等受保护属性。然而在实践中，由于隐私限制、元数据缺失或法律限制，这类信息往往是不可用的，尽管模型可能会从间接的文本线索中推断出这些信息。这引出了一个关键问题：在无法直接访问敏感属性的情况下，去偏能否取得成功？我们提出了H-SAL，该方法使用自我描述文本作为隐式去偏信号，执行事后（post-hoc）概念与属性擦除。为支持这一研究设定，我们引入了一个基于Stack Exchange的多领域公平性基准，用于有用性预测任务，该基准同时包含显式和隐式信号，使得可以在使用受保护标签的标准去偏方法与无法访问敏感信息的去偏方法之间进行比较。在编码器和解码器（decoder-only）类语言模型的实验中，我们发现隐式自我描述提供了一种有用的去偏信号。

    arXiv:2606.12088v2 Announce Type: replace  Abstract: Most fairness research in NLP assumes direct access to protected attributes such as gender, race, or nationality. In practice, however, such information is often unavailable due to privacy constraints, missing metadata, or legal restrictions, even though models may infer it from indirect textual cues. This raises a key question: can debiasing succeed without direct access to sensitive attributes? We propose H-SAL, which performs post-hoc concept and attribute erasure using self-description text as an implicit debiasing signal. To support this setting, we introduce a multi-domain Stack Exchange-based fairness benchmark for helpfulness prediction that includes both explicit and implicit signals, enabling comparison between standard debiasing with protected labels and debiasing without access to sensitive information. Across encoder and decoder-only language models, we find that implicit self-description provides a useful debiasing sign
    
[^256]: K-Forcing：基于前推语言建模的联合下K词元解码

    K-Forcing: Joint Next-K-Token Decoding via Push-Forward Language Modeling

    [https://arxiv.org/abs/2606.10820](https://arxiv.org/abs/2606.10820)

    该论文提出K-Forcing前推语言建模范式，将自回归模型蒸馏为条件前推映射，在单次前向传播中联合解码多个未来词元，从而实现高效推理且兼容现有AR服务基础设施，特别适用于高负载批量服务场景。

    

    自回归（AR）语言建模是文本生成的主流范式，但其逐词元的顺序解码使得推理过程受内存限制且效率低下。现有的加速方法，如投机解码和扩散语言模型，在某些条件下可以带来加速，但并未直接解决高负载批量服务这一问题——而这正是工业级部署中最关键的场景。我们提出了K-Forcing，一种用于联合下K词元解码的前推语言建模范式。K-Forcing将现有的AR模型蒸馏为一个条件前推映射——该映射能够在单次前向传播中将独立的均匀噪声变量转换为多个未来词元的联合样本。这种设计保持了固定长度的输出，复用了AR教师模型的骨干网络，并与标准的AR服务基础设施保持兼容。我们通过渐进式自强制蒸馏来训练该映射……

    arXiv:2606.10820v3 Announce Type: replace-cross  Abstract: Autoregressive (AR) language modeling is the dominant paradigm for text generation, yet its sequential token-by-token decoding makes inference memory-bound and inefficient. Existing acceleration approaches, such as speculative decoding and diffusion language models, can yield speedups under certain conditions but do not directly address high-load batch serving--the scenario most critical for industrial-scale deployment. We introduce K-Forcing, a push-forward language modeling paradigm for joint next-k-token decoding. K-Forcing distills an existing AR model into a conditional push-forward mapping--one that transforms independent uniform noise variables into a joint sample of multiple future tokens in a single forward pass. This design preserves fixed-length outputs, reuses the AR teacher backbone, and remains compatible with standard AR serving infrastructure. We train this mapping via progressive self-forcing distillation, whic
    
[^257]: ArabiGEE：一个用于阿拉伯语语法错误解释的层次化分类体系

    ArabiGEE: A Hierarchical Taxonomy for Arabic Grammatical Error Explanation

    [https://arxiv.org/abs/2606.10765](https://arxiv.org/abs/2606.10765)

    ArabiGEE是首个基于显式错误类型的阿拉伯语语法错误解释层次化分类体系，它将语法解释建模为结构化预测任务，从而实现了对大语言模型在阿拉伯语语法错误解释上的自动评估。

    

    我们提出了ArabiGEE，这是首个基于显式错误类型的层次化阿拉伯语语法错误解释（GEE）分类体系。与现有将解释生成视为自由形式文本的GEE方法不同，ArabiGEE在正字法、形态、句法和词汇维度上对语法解释进行层次化组织，同时捕捉这些维度之间的交互。该分类体系包含28种错误类型、177种纠正类型和374种解释类型，支持2,218个解释组。我们应用ArabiGEE对从阿拉伯语语法纠错（GEC）语料库中采样的1,000个错误-纠正词对进行了人工标注，生成了1,232个组，共包含1,439个解释实例。我们展示了该分类体系如何将GEE构建为一个结构化预测任务，从而实现对大语言模型在阿拉伯语GEE任务上的自动评估。我们的代码和数据已公开可用。

    arXiv:2606.10765v2 Announce Type: replace  Abstract: We introduce ArabiGEE, the first hierarchical Arabic grammatical error explanation (GEE) taxonomy grounded in explicit error types. Unlike existing GEE approaches that treat explanation generation as free-form text, ArabiGEE organizes grammatical explanations hierarchically across orthographic, morphological, syntactic, and lexical dimensions while capturing interactions across them. The taxonomy comprises 28 error types, 177 correction types, and 374 explanation types, supporting 2,218 explanation groups. We apply ArabiGEE to manually annotate 1,000 erroneous-corrected word pairs sampled from Arabic grammatical error correction (GEC) corpora, producing 1,232 groups comprising 1,439 explanation instances. We show how our taxonomy enables framing GEE as a structured prediction task, allowing automatic evaluation of LLMs on Arabic GEE. Our code and data are publicly available.
    
[^258]: 优化 Lean 中智能体定理证明器的成本-质量权衡

    Optimizing the Cost-Quality Tradeoff of Agentic Theorem Provers in Lean

    [https://arxiv.org/abs/2606.04883](https://arxiv.org/abs/2606.04883)

    该论文提出一种由数据平面和控制平面组成的动作路由智能体，通过估计证明尝试的成功概率与成本来动态决定继续证明还是重新分解问题，在 PutnamBench 子集上相比固定步数基线将成本降低了 28.2%。

    

    大语言模型（LLM）越来越多地被用于在 Lean 中生成形式化证明的工作流程。这些工作流程通常将问题分解为更小的引理，采样大量证明尝试，并利用编译器反馈来指导搜索。然而，这类方法的成本可能高得惊人，常常在最终失败的尝试上耗费大量计算资源。在本工作中，我们通过一个由数据平面和控制平面组成的动作路由智能体来解决这一问题。数据平面生成自然语言的引理分解，将其形式化为 Lean 代码，并对由此产生的定理和引理目标采样证明尝试。控制平面观察之前失败的 Lean 尝试，估计再次尝试的成功概率与成本，并决定是继续证明当前目标还是从新的分解重新开始。在 PutnamBench 的一个子集上，我们的智能体相比固定步数基线将成本降低了 28.2%（原文在此处截断）。

    arXiv:2606.04883v4 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly used in workflows for generating formal proofs in Lean. These workflows often decompose problems into smaller lemmas, sample many proof attempts, and use compiler feedback to guide search. However, they can be prohibitively expensive, often spending substantial compute on attempts that ultimately fail. In this work, we address this problem with an action routing agent that consists of a data plane and a control plane. The data plane generates natural-language lemma decompositions, formalizes them in Lean, and samples proof attempts for the resulting theorem and lemma targets. The control plane observes previous failed Lean attempts, estimates both the likelihood of success and the cost of another attempt, and decides whether to continue proving the current target or restart from a new breakdown. On a subset of PutnamBench, our agent decreases the cost by 28.2% over a fixed-step baseline o
    
[^259]: 从带标注验证集的输出统计量预测推理时扩展增益

    Predicting Inference-Time Scaling Gains from Labeled Validation-Set Output Statistics

    [https://arxiv.org/abs/2606.02981](https://arxiv.org/abs/2606.02981)

    该论文提出仅利用带标注验证集上一轮采样得到的四个输出统计特征，即可高精度（Spearman秩相关0.90）预测语言模型最佳N选一推理扩展带来的准确率增益，从而免去昂贵的候选生成与奖励模型评分过程。

    

    验证器选择的最佳N选一扩展（从语言模型中抽取N个候选答案，并返回奖励模型排名最高的那个）能够提升准确率，但提升幅度因模型而异，直接测量该增益需要同时进行候选生成和奖励模型评分。先前的工作将模型采样输出的廉价统计量（样本之间的一致程度、多样性、模型置信度以及正确样本出现的位置）与验证集正确率及模型行为联系起来，但并未分离出其中哪些统计量能够构成最佳N选一增益的紧凑预测器。我们在带标注验证集上进行一轮采样，基于所得特征拟合岭回归预测器，并使用bootstrap-Lasso衡量候选特征在重采样中被选中的频率，同时给出了考虑线性预测器局限性的误差界。仅使用四个特征，我们的预测器与实测增益之间的Spearman秩相关系数达到0.90。

    arXiv:2606.02981v2 Announce Type: replace  Abstract: Verifier-selected best-of-N scaling (drawing N candidate answers from a language model and returning the one a reward model ranks highest) improves accuracy by an amount that varies across models, but measuring that gain directly requires both candidate generation and reward-model scoring. Prior work links cheap statistics of a model's sampled outputs and validation-set correctness (how often samples agree, how diverse they are, how confident the model is, and where correct samples appear) to model behavior, but does not isolate which of these form a compact predictor of best-of-N gain. We fit ridge predictors on features from one round of sampling on a labeled validation set, use bootstrap-Lasso to measure how often candidate features are selected across resamples, and give an error bound that accounts for the limits of a linear predictor. Using only four features, our predictor achieves a Spearman rank correlation of 0.90 with meas
    
[^260]: Bundesrecht：一个面向德国法律条文引用处理的开放资源

    Bundesrecht: An Open Resource for German Statutory Reference Processing

    [https://arxiv.org/abs/2605.31338](https://arxiv.org/abs/2605.31338)

    本文发布了 bundesrecht——由软件库和结构化德国联邦法律语料库组成的开放资源，能够解析、规范化和消解紧凑多变的德国法律条文引用，并将其链接到细粒度的法条。

    

    法律条文引用是法律语言理解的核心，但其自动处理十分困难：它们以紧凑多变的形式出现，可能同时指向多个目标，且常常指向更低层级的条文单元。现有的德语处理系统要么专注于从法律文件中解析引用，要么只在引用明确之后访问法条文本。本文介绍了 bundesrecht——一个用于德国法律条文引用处理的开放资源，由一个软件库和一个结构化的德国联邦法律语料库组成。该软件库可对德国法律条文引用进行解析、规范化和消解，将原始引用字符串映射为结构化对象，展开紧凑的引用，并将其链接到具体的法律条文。该数据集保留了法律从整部法律到细粒度子条款的内部层级结构。我们在 2,944 条带标注的德国法律引用上，使用严格的精确匹配和微平均指标对解析器和规范化器进行了评估。

    arXiv:2605.31338v2 Announce Type: replace  Abstract: Statutory references are central to legal language understanding, but are difficult to process automatically, as they appear in compact, variable forms, may combine multiple targets, and often point to lower-level units. Existing systems for German focus either on parsing references from legal documents or accessing statutory text once citations are explicit. This paper introduces bundesrecht, an open resource for German statutory reference processing, consisting of a software library and a structured corpus of German federal law. The library parses, normalizes, and resolves German statutory references, mapping raw citation strings to structured objects, expanding compact references, and linking them to statutory provisions. The dataset preserves the internal hierarchy of statutes from laws to fine-granular subclauses. We evaluate the parser and normalizer on 2,944 annotated German legal references using strict exact-match and micro-
    
[^261]: 重新审视Web智能体的观察信息缩减：基于轻量级框架的综合评估

    Revisiting Observation Reduction for Web Agents: Comprehensive Evaluation with a Lightweight Framework

    [https://arxiv.org/abs/2605.29397](https://arxiv.org/abs/2605.29397)

    提出基于最小失败集（MFS）覆盖率的轻量级评估框架，无需网页访问或LLM推理即可快速评估Web智能体的HTML观察缩减方法，评估速度提升超过100倍。

    

    基于大语言模型（LLM）的Web智能体所接收的HTML观察内容极其冗长，尽管学界已提出多种缩减方法，但哪些方法能在保持性能的同时降低智能体的整体延迟仍不明确。主要障碍在于端到端评估的高昂成本：在我们的实验中，在WorkArena L1的33个任务上评估11种方法共32种配置，累计需要232.4小时。为解决这一问题，我们提出一个基于最小失败集（Minimal Failure Set, MFS）的轻量级评估框架，MFS是指移除后会导致任务失败的最小HTML元素集合。我们将覆盖率定义为缩减方法能完全保留MFS的实例比例，该代理指标既不需要访问网页，也不需要LLM推理。我们验证了覆盖率与端到端成功率之间存在强相关性，在两个基准上累计评估时间实现了超过100倍的加速。利用该框架，我们发现……

    arXiv:2605.29397v2 Announce Type: replace  Abstract: HTML observations in LLM-based web agents are extremely long, and while many reduction methods have been proposed, it remains unclear which methods reduce overall agent latency while maintaining performance. The main obstacle is the high cost of end-to-end evaluation: in our experiments, evaluating 11 methods across 32 configurations on 33 tasks of WorkArena L1 required 232.4 cumulative hours. To address this, we propose a lightweight evaluation framework based on the Minimal Failure Set (MFS), the minimal set of HTML elements whose removal causes task failure. We define coverage as the fraction of instances in which a reduction method fully retains the MFS, which serves as a proxy metric that requires neither web access nor LLM inference. We validate that coverage strongly correlates with end-to-end success rate, with over 100$\times$ speedup in cumulative evaluation time on both benchmarks. Using this framework, we find that extrac
    
[^262]: 提示即所需：面向方面级情感分析的大语言模型多视角提示方法

    Prompting Is All You Need: Multi-view Prompting Large Language Models for Aspect-Based Sentiment Analysis

    [https://arxiv.org/abs/2605.28058](https://arxiv.org/abs/2605.28058)

    本文提出LLM-MvP方法，将多视角原则引入大语言模型提示，并结合模式约束解码与前缀缓存降低计算开销，使少样本提示的LLM在方面级情感分析任务上缩小了与微调模型的差距，并在多个设置下实现超越。

    

    近期的研究通过少样本提示探索了大语言模型（LLM）在方面级情感分析（ABSA）中的能力，其所需标注样本大幅减少，同时相比零样本基线取得了显著提升。然而，与在大约一千个样本上微调的模型相比仍存在性能差距，且LLM推理的计算成本为实际部署带来了障碍。我们提出了基于大语言模型的多视角提示方法（LLM-MvP），将考虑多种元素排列顺序的多视角原则应用于LLM提示。通过将模式约束解码与前缀缓存相结合，LLM-MvP大幅降低了处理多个视角的计算开销。在五个基准数据集上的实验表明，LLM-MvP缩小了少样本提示与微调模型之间的性能差距，在若干设置下超越了基于T5的微调模型。

    arXiv:2605.28058v2 Announce Type: replace  Abstract: Recent work explored the capabilities of Large Language Models (LLMs) in Aspect-Based Sentiment Analysis (ABSA) through few-shot prompting, requiring substantially fewer annotated examples while achieving notable improvements over zero-shot baselines. However, a performance gap remained compared to models fine-tuned on about a thousand examples, and the computational costs of LLM inference present practical barriers to deployment. We introduce LLM-based Multi-view Prompting (LLM-MvP), which adapts the multi-view principle of considering multiple element orderings to LLM prompting. By combining schema-constrained decoding with prefix caching, LLM-MvP substantially reduces the computational overhead of processing multiple views. Experiments on five benchmark datasets show that LLM-MvP narrows the gap between few-shot prompting and fine-tuned models, surpassing fine-tuned T5-based models in several settings.
    
[^263]: SciAtlas：面向知识驱动AI研究的可计算科学图谱

    SciAtlas: A Computable Atlas of Science for Knowledge-Grounded AI Research

    [https://arxiv.org/abs/2605.22878](https://arxiv.org/abs/2605.22878)

    SciAtlas提出了一个共享的、机器可操作的跨学科学术知识基础设施，通过在统一模式下整合多层次知识并采用统一的神经符号检索机制，为知识驱动的人工智能科学研究提供了可靠的科学知识支撑。

    

    人工智能正迅速进入科学研究的核心工作流程。然而，可靠的科学推理需要获取具有足够广度、深度和标准化程度的积累科学知识。当前的AI科学家通常通过针对特定工作流程和学科领域的管道来组装科学知识，这种方式覆盖不完整、关系隐含不明确，并导致知识获取路径碎片化。在此，我们提出了SciAtlas，一个共享的、机器可操作的跨学科学术知识基础设施，它在统一模式（schema）下整合了证据层、概念层、学科层、专业知识层和规范层。SciAtlas进一步实现了统一的神经符号检索机制，该机制能够将异构研究对象进行落地关联，在学术拓扑结构中传播相关性，并将产生的相关性场投射到每个科学工作流程所需的上下文中。

    arXiv:2605.22878v2 Announce Type: replace  Abstract: Artificial intelligence is rapidly entering the core workflows of scientific research. Yet reliable scientific reasoning requires access to accumulated scientific knowledge with sufficient breadth, depth, and standardization. Current AI scientists typically assemble scientific knowledge through workflow- and discipline-specific pipelines, which provide incomplete coverage, leave relations implicit, and make knowledge acquisition pathways fragmented. Here we present SciAtlas, a shared, machine-actionable cross-disciplinary scholarly knowledge infrastructure that integrates evidential, conceptual, disciplinary, expertise, and normative layers under a shared schema. SciAtlas further achieves a unified neuro-symbolic retrieval mechanism that grounds heterogeneous research objects, propagates relevance across the scholarly topology, and projects the resulting relevance field into the context required by each scientific workflow. Across th
    
[^264]: MEME：多实体与演化记忆评估

    MEME: Multi-entity & Evolving Memory Evaluation

    [https://arxiv.org/abs/2605.12477](https://arxiv.org/abs/2605.12477)

    MEME 基准首次系统覆盖多实体与演化两个维度的记忆评估，揭示现有 LLM 智能体记忆系统尽管静态检索表现良好，却在级联、缺失等依赖推理任务上几乎完全失效。

    

    基于 LLM 的智能体日益运行于持久化环境中，需要在多次会话之间存储、更新并对信息进行推理。以往的基准仅评估单实体更新，而 MEME 定义了六个任务，覆盖由“多实体”与“演化”两个维度构成的完整空间，其中包括此前工作未曾评测的三个任务：级联与缺失（依赖推理）以及删除（移除后的状态）。我们在 100 个受控情景上评估了涵盖三种记忆范式的六个记忆系统，发现尽管静态检索性能尚可，所有系统在默认配置下的依赖推理任务上均表现崩溃（级联平均准确率 3%，缺失平均准确率 2%）。提示词优化、更深层检索、降低填充噪声以及大多数更强的 LLM 都无法弥合这一差距。最大的提升来自一个基于文件的智能体搭配 Claude Opus 4.7 作为其内部 LLM，该组合部分弥合了差距，约为 2……（原文摘要在此处被截断）

    arXiv:2605.12477v3 Announce Type: replace-cross  Abstract: LLM-based agents increasingly operate in persistent environments where they must store, update, and reason over information across many sessions. While prior benchmarks evaluate only single-entity updates, MEME defines six tasks spanning the full space defined by the multi-entity and evolving axes, including three not scored by prior work: Cascade and Absence (dependency reasoning) and Deletion (post-removal state). Evaluating six memory systems spanning three memory paradigms on 100 controlled episodes, we find that all systems collapse on dependency reasoning under the default configuration (Cascade: 3%, Absence: 2% in average accuracy) despite adequate static retrieval performance. Prompt optimization, deeper retrieval, reduced filler noise, and most stronger LLMs fail to close this gap. The largest gain comes from a file-based agent paired with Claude Opus 4.7 as its internal LLM, which partially closes the gap at roughly 2
    
[^265]: MulTaBench：面向文本与图像的多模态表格学习基准测试

    MulTaBench: Benchmarking Multimodal Tabular Learning with Text and Image

    [https://arxiv.org/abs/2605.10616](https://arxiv.org/abs/2605.10616)

    提出了MulTaBench——一个包含40个数据集（图像-表格与文本-表格任务各半）的多模态表格学习基准，专注于模态提供互补预测信号的任务，并证明了对嵌入进行任务特定微调优于使用冻结预训练嵌入。

    

    表格基础模型通过利用预训练学习数值型和类别型结构化数据的可泛化表示，近来在监督表格学习领域建立了最先进的水平。然而，它们对文本和图像等非结构化模态缺乏原生支持，只能依赖冻结的预训练嵌入来处理这些模态。在现有的多模态表格学习基准上，我们证明了对嵌入进行任务特定的微调能够提升性能。然而，现有基准往往只关注模态的简单共现，这导致跨数据集结果的高方差，并掩盖了任务特定微调带来的收益。为弥补这一空白，我们提出了MulTaBench，一个包含40个数据集的基准，其中图像-表格任务和文本-表格任务各占一半。我们聚焦于模态能够提供互补预测信号、且通用嵌入会丢失关键信息的预测任务。

    arXiv:2605.10616v3 Announce Type: replace-cross  Abstract: Tabular Foundation Models have recently established the state of the art in supervised tabular learning, by leveraging pretraining to learn generalizable representations of numerical and categorical structured data. However, they lack native support for unstructured modalities such as text and image, and rely on frozen, pretrained embeddings to process them. On established Multimodal Tabular Learning benchmarks, we show that tuning the embeddings to the task improves performance. Existing benchmarks, however, often focus on the mere co-occurrence of modalities; this leads to high variance across datasets and masks the benefits of task-specific tuning. To address this gap, we introduce MulTaBench, a benchmark of 40 datasets, split equally between image-tabular and text-tabular tasks. We focus on predictive tasks where the modalities provide complementary predictive signal, and where generic embeddings lose critical information, 
    
[^266]: SimCT：为跨分词器在线策略蒸馏恢复丢失的监督信号

    SimCT: Recovering Lost Supervision for Cross-Tokenizer On-Policy Distillation

    [https://arxiv.org/abs/2605.07711](https://arxiv.org/abs/2605.07711)

    SimCT通过在共享token匹配之外引入两个分词器均可实现的短多token延续作为监督单元，在不改变OPD损失形式的前提下，恢复了跨分词器在线策略蒸馏中因词表不一致而丢失的教师信号。

    

    在线策略蒸馏（OPD）是将教师模型行为迁移到更小的学生模型的标准工具，但它隐含地假设教师和学生的预测可以逐个token进行比较，这一假设在两个模型对同一文本采用不同分词方式时会失效。在异构分词器的情况下，精确的共享token匹配会在词表不一致的位置默默地丢弃大部分教师信号。我们提出了SimCT（简单跨分词器在线策略蒸馏），通过扩大监督空间来恢复这一信号：除了共享token之外，SimCT还在两个分词器都能实现的短多token延续序列上比较教师和学生，同时保持OPD损失函数形式本身不变。我们证明这些单元是最细粒度的可联合分词监督接口，而更粗粒度的替代方案会消除有价值的教师-学生区分（摘要在此处截断）

    arXiv:2605.07711v3 Announce Type: replace  Abstract: On-policy distillation (OPD) is a standard tool for transferring teacher behavior to a smaller student, but it implicitly assumes that teacher and student predictions are comparable token by token, an assumption that fails whenever the two models tokenize the same text differently. Under heterogeneous tokenizers, exact shared-token matching silently discards a large fraction of the teacher signal at precisely the positions where vocabularies disagree. We propose \textbf{\underline{Sim}ple \underline{C}ross-\underline{T}okenizer OPD (SimCT)}, which restores this signal by enlarging the supervision space: alongside shared tokens, SimCT compares teacher and student over short multi-token continuations that both tokenizers can realize, leaving the OPD loss form itself unchanged. We show that these units are the finest jointly tokenizable supervision interface, and that coarser alternatives remove teacher-student distinctions that are use
    
[^267]: 对数似然、辛普森悖论与机器生成文本的检测

    Log-Likelihood, Simpson's Paradox, and the Detection of Machine-Generated Text

    [https://arxiv.org/abs/2605.06294](https://arxiv.org/abs/2605.06294)

    该论文揭示了机器文本检测中基于似然的词元分数信号在检测器隐空间中分布不均，简单平均聚合会因辛普森悖论破坏强烈的局部检测信号，并据此提出一种基于贝叶斯决策理论的可学习局部校准步骤来修正聚合方式，从而更可靠地检测机器生成文本。

    

    可靠地区分人类撰写的文本与大语言模型生成的文本具有重要的社会意义。解决这一问题的主流方法基于似然假设：即机器生成的文本在检测器语言模型看来应比人类撰写的文本更具概率性。然而，我们证明，区分人类与机器文本的词元级信号在检测器模型的隐空间中并非均匀分布；大多数检测器简单地在统计结构根本不同的区域之间对基于似然的词元分数取平均，会引发一种形式的辛普森悖论：强烈的局部信号被不当的聚合方式所破坏。为纠正这一问题，我们引入了一种基于贝叶斯决策理论的可学习局部校准步骤。我们不再直接聚合原始词元分数，而是首先学习以……为条件的分数分布的轻量级预测器（原文摘要在此处截断）

    arXiv:2605.06294v2 Announce Type: replace-cross  Abstract: The ability to reliably distinguish human-written text from that generated by large language models is of profound societal importance. The dominant approach to this problem exploits the likelihood hypothesis: that machine-generated text should appear more probable to a detector language model than human-written text. However, we demonstrate that the token-level signal distinguishing human and machine text is non-uniform across the hidden space of the detector model, and naively averaging likelihood-based token scores across regions with fundamentally different statistical structure, as most detectors do, causes a form of Simpson's paradox: a strong local signal is destroyed by inappropriate aggregation. To correct for this, we introduce a learned local calibration step grounded in Bayesian decision theory. Rather than aggregating raw token scores, we first learn lightweight predictors of the score distributions conditioned on 
    
[^268]: 临床大语言模型在不同部署条件下的安全性与准确性出现背离

    Safety and accuracy diverge across deployment conditions in clinical large language models

    [https://arxiv.org/abs/2605.04039](https://arxiv.org/abs/2605.04039)

    该论文提出SaFE-Scale安全评估框架和RadSaFE-200放射学基准，通过对34个大语言模型在六种部署条件下的评估，揭示了临床大语言模型的准确率提升并不等于安全行为，二者在不同部署条件下会出现背离。

    

    临床大语言模型（LLM）通常通过增大模型规模、上下文长度、检索复杂度或推理时计算量来进行扩展，其前提假设是更高的准确性意味着更安全的行为。在医学领域，由于少数自信或与证据相矛盾的错误可能超过平均性能的影响，这一假设可能并不完整。我们提出了面向安全的扩展评估方法SaFE-Scale，并在RadSaFE-200上加以实现——这是一个包含200道题的基于文本的放射学多项选择基准，具有临床医生定义的干净证据、冲突证据，以及针对高风险错误、不安全答案和证据矛盾的选项级标签。研究对34个本地部署的大语言模型在六种部署条件下进行了评估，涵盖闭卷测试、证据锚定、标准与智能体检索增强生成（RAG）以及最大上下文提示。结果显示，作为上限参照的临床医生撰写的干净证据产生了最强的联合增益……

    arXiv:2605.04039v2 Announce Type: replace  Abstract: Clinical large language models (LLMs) are commonly scaled by increasing model size, context length, retrieval complexity, or inference-time compute, on the assumption that higher accuracy implies safer behavior. In medicine, where a few confident or evidence-contradicting errors can outweigh average performance, this assumption may be incomplete. We introduce Safety-Focused Evaluation of Scaling (SaFE-Scale) and instantiate it on RadSaFE-200, a 200-question text-based radiology multiple-choice benchmark with clinician-defined clean evidence, conflict evidence, and option-level labels for high-risk error, unsafe answer, and evidence contradiction. Thirty-four local LLMs were evaluated across six deployment conditions spanning closed-book, evidence-grounded, standard and agentic retrieval- augmented generation (RAG), and max-context prompting. Clean clinician-written evidence, used as an upper-bound, produced the strongest joint gain, 
    
[^269]: 基于模糊指纹的编码器预训练语言模型用于对话情绪识别：人类评估与有效性研究

    Fuzzy Fingerprinting Encoder Pre-trained Language Models for Emotion Recognition in Conversations: Human Assessment and Validity Study

    [https://arxiv.org/abs/2605.02665](https://arxiv.org/abs/2605.02665)

    该论文提出了一种将预训练语言模型与模糊指纹相结合的新颖可解释方法，通过类别特定原型揭示模型潜在空间中的特征激活模式，从而提升对话情绪识别的可解释性，并解决不平衡数据集中少数情绪被误分类为中性类别的问题。

    

    在对话情绪识别（ERC）任务中，模型的决策应与细微的人类感知保持一致，并理想地为分类过程提供可解释的洞察。标准编码器预训练语言模型（PLMs）在这些任务上是当前最先进的技术，但对于为何做出某个特定预测几乎不提供任何洞察。这在数据集不平衡的情况下尤其成问题，因为其中大多数话语被标记为中性，导致这些模型经常将少数情绪类别误分类为占多数的中性类别。为了解决这一问题，我们通过将PLMs与模糊指纹相结合，引入了一种新颖的、可解释的ERC方法。FFP提供了类别特定的原型，能够反映PLM潜在空间中各情绪类别的特征性激活模式。这些原型是通过对每个情绪类别在训练实例中的池化对话上下文相关嵌入的激活进行排序和模糊化而得到的。在推理时……（摘要在此处被截断）

    arXiv:2605.02665v2 Announce Type: replace-cross  Abstract: In Emotion Recognition in Conversations (ERC), model decisions should align with nuanced human perception and ideally provide insights on the classification process. Standard encoder pre-trained language models (PLMs) are the state-of-the-art at these tasks but offer little insight into why a certain prediction is made. This is especially problematic in imbalanced datasets, where most utterances are labeled as neutral, making these models frequently misclassify minority emotions as the majority neutral class. To tackle this issue, we introduced a novel, interpretable approach to ERC by combining PLMs with Fuzzy Fingerprints (FFPs). FFP provide class-specific prototypes that reflect the characteristic class activation patterns in the PLM's latent space. They are derived by ranking and fuzzifying the activations of the pooled conversational context-dependent embeddings across training instances for each emotion. At inference time
    
[^270]: 当大语言模型停止遵循步骤：语言模型程序化执行的诊断研究

    When LLMs Stop Following Steps: A Diagnostic Study of Procedural Execution in Language Models

    [https://arxiv.org/abs/2605.00817](https://arxiv.org/abs/2605.00817)

    该论文提出了一个算术程序化执行的受控诊断基准，发现随着程序步骤从5步增加到95步，大语言模型的首次回答准确率从63%骤降至20%，且首个错误前正确执行步骤的比例从89%降至28%，揭示了模型无法忠实执行提示中指定的多步程序。

    

    大语言模型（LLMs）在推理基准测试中往往表现出强劲的性能，但仅凭最终答案的准确率并不能说明它们是否忠实地执行了提示中指定的程序。我们引入了一个用于算术程序化执行的可控诊断基准，在该基准中，模型被给予一个分步骤的算术程序和两个数字输入，并且必须返回最终计算值。复杂度通过程序长度和对中间变量的回溯依赖来变化。平均首次回答准确率从5步程序上的63%下降到95步程序上的20%。生成层面的分析表明，失败往往涉及答案缺失和执行不充分的轨迹；而对于展示其步骤的模型，步骤级验证显示在首个错误之前正确执行的步骤比例从89%下降到28%。这些发现揭示了随着算术程序复杂度的增加，模型执行性能持续一致的下降。

    arXiv:2605.00817v5 Announce Type: replace  Abstract: Large language models (LLMs) often achieve strong performance on reasoning benchmarks, but final-answer accuracy alone does not show whether they faithfully execute the procedure specified in a prompt. We introduce a controlled diagnostic benchmark for arithmetic procedural execution, where models are given a step-wise arithmetic procedure and two numeric inputs, and must return the final computed value. Complexity is varied through procedure length and look-back dependencies over intermediate variables. Average first-answer accuracy drops from 63% on 5-step procedures to 20% on 95-step procedures. Generation-level analysis shows that failures often involve missing answers and under-executed traces, and, for models that show their steps, step-level verification shows that the share of correctly executed steps before the first error falls from 89% to 28%. These findings reveal a consistent decline in execution performance as arithmeti
    
[^271]: 超越基准测试：MathArena作为大语言模型数学能力评估平台

    Beyond Benchmarks: MathArena as an Evaluation Platform for Mathematics with LLMs

    [https://arxiv.org/abs/2605.00674](https://arxiv.org/abs/2605.00674)

    该论文将MathArena从一个静态的数学奥赛基准测试扩展为持续维护的大语言模型数学研究评估平台，定期评估新模型并发布详细分析，为模型性能提供更全面的追踪。

    

    大语言模型（LLM）正日益成为能力强大的数学协作者，但静态基准测试已不足以评估这一进展：它们往往范围狭窄、很快达到饱和且很少更新。这使得可靠地比较模型并跟踪长期进展变得困难。相反，我们需要的是评估平台：一种持续维护的系统，能够在多个基准测试上运行、汇总和分析评估结果，从而在广泛领域内全面展示模型性能。在这项工作中，我们在原有的MathArena基准测试基础上，将其范围从仅需给出最终答案的奥赛题目大幅扩展为一个持续维护的、面向LLM研究数学能力的评估平台。我们定期评估新模型，审查其执行情况，并发布详细分析以指导基准测试和评估协议的更新。MathArena现在包含三个研究基准：ArXivM

    arXiv:2605.00674v3 Announce Type: replace  Abstract: Large language models (LLMs) are becoming increasingly capable mathematical collaborators, but static benchmarks are no longer sufficient for evaluating progress: they are often narrow in scope, quickly saturated, and rarely updated. This makes it hard to compare models reliably and track progress over time. Instead, we need evaluation platforms: continuously maintained systems that run, aggregate, and analyze evaluations across many benchmarks to give a comprehensive picture of model performance within a broad domain. In this work, we build on the original MathArena benchmark by substantially broadening its scope from final-answer olympiad problems to a continuously maintained evaluation platform for research mathematics with LLMs. We regularly evaluate new models, review their execution, and publish detailed analyses that inform updates to benchmarks and evaluation protocols. MathArena now includes three research benchmarks: ArXivM
    
[^272]: DeepImagine：通过逐步局部反事实想象进行临床试验结果预测

    DeepImagine: Clinical Trial Outcome Prediction via Stepwise Local Counterfactual Imaginations

    [https://arxiv.org/abs/2604.23054](https://arxiv.org/abs/2604.23054)

    DeepImagine通过以历史试验为锚点、逐步利用大语言模型进行局部反事实想象来依次修改实验因素，从而实现对前瞻性临床试验结果的准确预测。

    

    预测前瞻性临床试验的结果仍然是一项重大挑战。临床试验的结果源于药物干预、参与者人口统计特征以及试验方案等实验因素之间复杂的相互作用。在此，我们提出了DeepImagine，这是一个基于已有观测结果的历史试验、通过逐步反事实想象来预测目标试验结果的框架。DeepImagine从一个相关的历史试验出发，每次依次修改一个不同的实验因素。在每一步中，大型语言模型（LLM）都会被提出一个局部反事实问题：当前想象的结果会如何因这一单一扰动而变化？更新后的结果作为输入被传递到下一步，直到历史配置与目标试验足够接近，从而得出最终预测。从实证结果来看，DeepImagine始终优于传统的临床试验结果（预测方法）。

    arXiv:2604.23054v3 Announce Type: replace-cross  Abstract: Predicting the outcomes of prospective clinical trials remains a major challenge. Clinical trial outcomes result from complex interactions among experimental factors such as drug interventions, participant demographics, and protocols. Here, we introduce DeepImagine, a framework that predicts target trial outcomes through stepwise counterfactual imagination anchored on historical trials with observed results. Starting from a relevant historical trial, DeepImagine sequentially modifies one differing experimental factor at a time. With each step a large language model (LLM) is posed a local counterfactual: how would the current imagined outcome change with this single perturbation? The updated result is carried forward as the input to the next step, until the historical configuration matches the target more closely, yielding the final prediction. Empirically, DeepImagine consistently outperforms traditional clinical trial outcome 
    
[^273]: GRISP：基于SPARQL骨架的引导式循环IRI选择

    GRISP: Guided Recurrent IRI Selection over SPARQL Skeletons

    [https://arxiv.org/abs/2604.21133](https://arxiv.org/abs/2604.21133)

    GRISP提出了一种基于微调小型语言模型的知识图谱问答方法，通过生成SPARQL查询骨架并用回溯搜索在知识图谱约束下解析实体占位符，在Wikidata和Freebase基准上超越了其他微调方法。

    

    我们提出了GRISP（基于SPARQL骨架的引导式循环IRI选择），一种基于SPARQL的、利用微调小型语言模型（SLM）的知识图谱问答新方法。给定一个自然语言问题，该方法使用SLM生成自然语言形式的SPARQL查询骨架，然后通过回溯搜索解析其中的自然语言占位符，在知识图谱约束下检索并重新排序知识图谱条目。SLM在由问题-查询对生成的骨架生成与重排序数据上进行联合训练。我们在常用的Wikidata和Freebase基准上对该方法进行了评估，在可比设置下取得了优于其他强微调基线方法的结果。

    arXiv:2604.21133v3 Announce Type: replace  Abstract: We present GRISP (Guided Recurrent IRI Selection over SPARQL Skeletons), a novel SPARQL-based question-answering method over knowledge graphs using a fine-tuned small language model (SLM). Given a natural-language question, the method uses the SLM to generate natural-language SPARQL query skeletons, and then resolves their natural-language placeholders using a backtracking search that retrieves and re-ranks knowledge graph items under knowledge graph constraints. The SLM is jointly trained on skeleton generation and re-ranking data generated from question-query pairs. We evaluate the method on common Wikidata and Freebase benchmarks, and achieve better results than other strong fine-tuning-based methods in a comparable setting.
    
[^274]: 多语言思考，而非更费力：一个教会推理模型进行语码转换的数据高效框架

    Think Multilingual, Not Harder: A Data-Efficient Framework for Teaching Reasoning Models to Code-Switch

    [https://arxiv.org/abs/2604.15490](https://arxiv.org/abs/2604.15490)

    该论文提出了首个基于语言学与行为动机的微调框架，并构建了CoRe语料库，用于识别大型语言模型中有益的语码转换推理行为，从而以数据高效的方式教会推理模型更有效地利用语码转换来提升推理能力。

    

    推理能力的最新进展使大型语言模型能够解决日益复杂的数学、符号和逻辑任务。有趣的是，尽管推理模型通常被训练为生成单语文本，但这些模型也被观察到会出现语码转换（即混合使用多种语言）的现象。以往的工作要么将语码转换视为一种不良错误，要么试图通过修改输入提示或输出解码过程来控制语码转换，要么只关注语言、领域、任务和模型的狭窄子集。我们通过引入首个基于语言学与行为动机的微调框架来填补这些空白，该框架用于识别大型语言模型中有益的语码转换推理行为，并教会这些模型更有效地利用语码转换进行推理。我们构建了语码转换推理语料库，其中包含来自15个模型、18种语言的7千条推理轨迹……（原文摘要在此处截断）

    arXiv:2604.15490v2 Announce Type: replace  Abstract: Recent developments in reasoning capabilities have enabled large language models to solve increasingly complex mathematical, symbolic, and logical tasks. Interestingly, while reasoning models are often trained to generate monolingual text, these models have also been observed to code-switch (i.e., mix languages). Prior works have either viewed code-switching as an undesirable error, attempted to control code-switching through modifications to input prompts or the output decoding process, or focus on narrow subsets of languages, domains, tasks, and models. We address these gaps by introducing the first linguistically and behaviorally motivated fine-tuning framework for identifying beneficial code-switched reasoning behaviors in large language models and teaching these models to code-switch more effectively for reasoning. We create the Code-Switched Reasoning (CoRe) corpus, consisting of (1) 7k reasoning traces from 15 models, 18 langu
    
[^275]: 自相关盲区：面向LLM对话轮级分析的依赖感知统计推断

    The Autocorrelation Blind Spot: Dependence-Aware Inference for Turn-Level Analyses of LLM Conversations

    [https://arxiv.org/abs/2604.14414](https://arxiv.org/abs/2604.14414)

    论文揭示了对话轮次间普遍存在的自相关性会使传统汇总检验产生虚假显著，并提出结合有效样本量校正与对话级块自助法的依赖感知推断方法，修正后46.2%原本显著的关联不再显著。

    

    轮级指标被广泛用于评估多轮人类-LLM对话，但同一对话内的连续轮次在统计上并非相互独立，而汇总式的轮级检验却将其视为独立。我们刻画了202场对话（11,639个轮次对；4名德语使用者，其中一人贡献了79.1%的轮次对）中66个轮级指标的自相关性：每场对话的平均滞后一阶自相关范围从-0.393至0.922，且三个标签序列本身也具有自相关性。在一种结合双序列有效样本量校正与对话级块自助法（block bootstrap）的依赖感知流程下，通过汇总Benjamini-Hochberg（BH）筛选的关联中有46.2%不再保持显著（65个关联中35个在名义阈值下通过；对合并值进行BH检验得到30个发现，或在事后将每次检验扩展至19,999次重采样后为31个，35个保持不变）。

    arXiv:2604.14414v2 Announce Type: replace  Abstract: Turn-level metrics are widely used to evaluate multi-turn human-LLM conversations, but consecutive turns within a conversation are not statistically independent, and pooled turn-level tests treat them as if they were. We characterize the autocorrelation of 66 turn-level metrics across 202 conversations (11,639 turn pairs; 4 German-speaking users, one of whom contributes 79.1% of the pairs): mean per-conversation lag-1 autocorrelation ranges from -0.393 to 0.922, and the three label series are themselves autocorrelated. Under a dependence-aware procedure that combines a two-series effective-sample-size correction with a conversation-level block bootstrap, 46.2% of the associations that pass pooled Benjamini-Hochberg (BH) screening fail to remain significant (35 of 65 pass at the nominal threshold; BH on the combined values yields 30 discoveries, or 31 after a post hoc extension to 19,999 resamples per test that leaves the 35 unchanged
    
[^276]: SkillClaw：借助智能体进化器实现技能的集体进化

    SkillClaw: Let Skills Evolve Collectively with Agentic Evolver

    [https://arxiv.org/abs/2604.08377](https://arxiv.org/abs/2604.08377)

    SkillClaw 提出了一个多用户智能体生态系统中的技能集体进化框架，通过持续聚合跨用户的交互轨迹并利用自主进化器识别重复行为模式、将其转化为技能更新，从而让智能体技能能够随使用经验持续自我改进。

    

    大型语言模型（LLM）智能体（如 OpenClaw）依靠可复用的技能来执行复杂任务，然而这些技能在部署后基本保持静态不变。因此，相似的工作流程、工具使用模式和失败模式在不同用户之间被反复地重新发现，阻碍了系统随经验而改进。虽然来自不同用户的交互提供了关于技能何时有效或失效的互补信号，但现有系统缺乏将这些异构经验转化为可靠技能更新的机制。为了解决这些问题，我们提出了 SkillClaw，这是一个面向多用户智能体生态系统的技能集体进化框架，它将跨用户和随时间推移的交互作为改进技能的主要信号。SkillClaw 持续聚合使用过程中产生的轨迹，并通过一个自主进化器对其进行处理，该进化器能够识别重复出现的行为模式并将其转化为技能更新。

    arXiv:2604.08377v3 Announce Type: replace  Abstract: Large language model (LLM) agents such as OpenClaw rely on reusable skills to perform complex tasks, yet these skills remain largely static after deployment. As a result, similar workflows, tool usage patterns, and failure modes are repeatedly rediscovered across users, preventing the system from improving with experience. While interactions from different users provide complementary signals about when a skill works or fails, existing systems lack a mechanism to convert such heterogeneous experiences into reliable skill updates. To address these issues, we present SkillClaw, a framework for collective skill evolution in multi-user agent ecosystems, which treats cross-user and over-time interactions as the primary signal for improving skills. SkillClaw continuously aggregates trajectories generated during use and processes them with an autonomous evolver, which identifies recurring behavioral patterns and translates them into updates 
    
[^277]: Appear2Meaning：一个用于从图像推断结构化文化元数据的跨文化基准

    Appear2Meaning: A Cross-Cultural Benchmark for Structured Cultural Metadata Inference from Images

    [https://arxiv.org/abs/2604.07338](https://arxiv.org/abs/2604.07338)

    提出了包含750件博物馆物品的跨文化基准Appear2Meaning，用于评估视觉语言模型仅凭图像推断标题、文化、时期、产地和创作者等结构化文化元数据的能力，结果显示当前模型的完整记录兼容率仍然很低。

    

    博物馆记录通过文化和历史关系表达了人们如何理解遗产物品。从图像中恢复这些人工赋予的归属信息，对视觉语言模型（VLM）来说是一项技术挑战。我们提出了Appear2Meaning，这是一个包含750件博物馆物品的跨文化基准数据集，用于仅凭图像恢复标题、文化、时期、产地和创作者五类信息。其评估框架区分了字段级别的兼容性与完整记录的兼容性，并采用人工验证进行语义判断。在九个VLM模型上，平均字段准确率为36.16%–49.82%；7.20%–17.02%的记录在所有四个上下文字段上均兼容，而包含标题在内的全部五个字段均兼容的记录仅占2.13%–7.87%。对于测试的两个模型，仅图像输入在文化、时期和产地方面的参考兼容性比仅使用博物馆名称和标题的对照组高出12.6–32.2个百分点。

    arXiv:2604.07338v3 Announce Type: replace-cross  Abstract: Museum records express how people understand heritage objects through cultural and historical relations. Recovering these human attributions from images is a technical challenge for vision-language models (VLMs). We introduce Appear2Meaning, a cross-cultural benchmark of 750 museum objects for image-only recovery of title, culture, period, origin, and creator. Its evaluation framework distinguishes field-level from complete-record compatibility and uses human validation for semantic judgement. Across nine VLMs, mean field accuracy is 36.16--49.82%; 7.20--17.02% of records have all four contextual fields compatible, and 2.13--7.87% have all five, including title. For the two tested models, image-only input yields 12.6--32.2 percentage points higher reference compatibility for culture, period, and origin than a museum-and-title-only control.
    
[^278]: Dynin-Omni：全模态统一的大型扩散语言模型

    Dynin-Omni: Omnimodal Unified Large Diffusion Language Model

    [https://arxiv.org/abs/2604.00007](https://arxiv.org/abs/2604.00007)

    Dynin-Omni是一个开源的80亿参数原生全模态掩码扩散语言模型，通过三阶段训练方案（无需重放完整任务数据的新模态对齐、模态解耦合并恢复既有能力、以及延迟终止学习实现灵活长度生成），在单一token级骨干网络中统一了多模态理解与协调的跨模态生成能力。

    

    全模态统一模型旨在理解文本、图像、视频和语音，并生成协调一致的文本、图像和语音输出。其挑战在于如何高效地将单一骨干网络扩展到新模态，同时保持既有能力并实现协调的跨模态生成。我们提出了Dynin-Omni，一个开源的80亿参数规模的原生全模态掩码扩散模型，它在单一的token级骨干网络中，通过共享的掩码token预测目标统一了上述能力。我们提出了一种三阶段训练方案以实现有效的全模态适配：首先在不重放完整任务数据混合的情况下对齐新模态，然后应用模态解耦合并来恢复继承的能力。计划式填充监督将终止学习延迟到语义基础建立之后，从而实现灵活长度的生成。此外，Dynin-Omni是首个能够原生生……（原文摘要在此处截断）

    arXiv:2604.00007v2 Announce Type: replace-cross  Abstract: Omnimodal unified models aim to understand text, images, video, and speech and generate coordinated text, image, and speech outputs. The challenge is to extend a single backbone to new modalities efficiently while preserving established capabilities and enabling coordinated cross-modal generation. We present Dynin-Omni, an open-source 8B-scale native omnimodal masked-diffusion model that unifies these capabilities within a single token-level backbone under a shared masked-token prediction objective. We propose a three-stage training recipe for effective omnimodal adaptation that first aligns new modalities without replaying the full task mixture, then applies modality-disentangled merging to recover inherited capabilities. Scheduled padding supervision delays termination learning until semantic grounding is established, enabling flexible-length generation. Moreover, Dynin-Omni is the first masked-diffusion model to natively gen
    
[^279]: 论证重构作为大语言模型批判性思维的监督信号

    Argument Reconstruction as Supervision for Critical Thinking in LLMs

    [https://arxiv.org/abs/2603.17432](https://arxiv.org/abs/2603.17432)

    该研究提出GAAR自动论证重构引擎和Arguinas高质量数据集，并首次证明学习论证重构能够显著提升大语言模型在七项批判性思维任务上的表现。

    

    为了对论证进行批判性思考，人类学习者需要接受识别、重构和评估论证的训练。论证重构尤为重要，因为它能够将论证背后的推理过程明晰化。然而，大语言模型是否也能通过学习重构论证来提升其批判性思维能力，目前尚不清楚。为了回答这个问题，我们提出了一个包含三项贡献的整体框架。我们（1）提出了一个能够自动重构任意论证的引擎（GAAR），（2）利用GAAR引擎合成了一个全新的高质量论证重构数据集，并且（3）研究了学习论证重构是否有利于下游批判性思维任务。实验结果表明，在七项批判性思维任务中，经过论证重构训练的模型优于未经此训练的模型，且在训练o（摘要截断）

    arXiv:2603.17432v4 Announce Type: replace  Abstract: To think critically about arguments, human learners are trained to identify, reconstruct, and evaluate arguments. Argument reconstruction is especially important because it makes an argument's underlying inferences explicit. However, it remains unclear whether LLMs can similarly enhance their critical thinking ability by learning to reconstruct arguments. To address this question, we introduce a holistic framework with three contributions. We (1) propose an engine that automatically reconstructs arbitrary arguments (GAAR), (2) synthesize a new high-quality argument reconstruction dataset (Arguinas) using the GAAR engine, and (3) investigate whether learning argument reconstruction benefits downstream critical thinking tasks. Our experimental results show that, across seven critical thinking tasks, models trained to learn argument reconstruction outperform models that do not, with the largest performance gains observed when training o
    
[^280]: MATRI：构建并评估一个具备安全意识的多语言孕产妇健康助手

    MATRI: Building and Evaluating a Safety-Aware Multilingual Maternal Health Assistan

    [https://arxiv.org/abs/2603.13168](https://arxiv.org/abs/2603.13168)

    本文提出了面向印度的孕产妇健康聊天机器人MATRI，通过阶段感知安全分诊、混合检索增强生成（RAG）和分层评估框架，在低资源多语言环境中实现了安全可信的孕产妇健康信息服务。

    

    使用基于电话的聊天机器人提供可信的孕产妇健康信息可能产生重大影响，特别是在用户健康素养较低且医疗资源有限的低资源环境中。然而，部署此类系统在技术上具有挑战性：用户查询简短、描述不完整且存在跨语言混合；答案需要基于特定地区的信息；部分或缺失的症状上下文使安全分诊决策变得困难。我们提出了MATRI，一个面向印度的孕产妇健康聊天机器人，由学术机构、医疗健康技术公司、公共卫生非营利组织和医院合作伙伴共同开发。MATRI结合了阶段感知的安全分诊（将高风险查询路由至专家编写的模板）、基于精选孕产妇和新生儿健康指南的混合检索，以及通过RAG实现的证据条件化大语言模型生成。我们为专家监督有限的高风险部署引入了分层评估：（i）由专家策划的……（摘要至此截断）

    arXiv:2603.13168v2 Announce Type: replace  Abstract: The ability to provide trustworthy maternal health information using phone-based chatbots can have a significant impact, particularly in low-resource settings where users have low health literacy and limited access to care. However, deploying such systems is technically challenging: user queries are short, underspecified, and code-mixed across languages; answers require region-specific grounding; and partial or missing symptom context makes safe routing decisions difficult. We present MATRI, a maternal-health chatbot for India developed by academic, health-technology, public-health nonprofit, and hospital partners. MATRI combines stage-aware safety triage routing high-risk queries to expert-written templates, hybrid retrieval over curated maternal and newborn health guidelines, and evidence-conditioned LLM generation via RAG. We introduce layered evaluation for high-stakes deployment under limited expert supervision: (i) an expert-cu
    
[^281]: 阅读，而非思考：理解并弥合多模态大语言模型中文本变为像素时的模态鸿沟

    Reading, Not Thinking: Understanding and Bridging the Modality Gap When Text Becomes Pixels in Multimodal LLMs

    [https://arxiv.org/abs/2603.09095](https://arxiv.org/abs/2603.09095)

    该论文系统诊断了多模态大语言模型处理“像素化文本”时的模态鸿沟，发现其主因是图像输入抑制了推理努力（输出缩短8.6至85倍），且该鸿沟很大程度上源于渲染设置等评测伪影而非模型根本局限。

    

    多模态大语言模型（MLLM）能够处理以图像形式呈现的文本，但当相同内容以文本词元形式提供时，它们的表现往往更差。我们通过在七项基准测试上以五种输入模式评估七个MLLM，系统地诊断了这种“模态鸿沟”，输入模式既涵盖合成渲染的文本，也包括从arXiv PDF到Wikipedia页面的真实文档图像。我们发现该鸿沟对字体和分辨率等渲染选择高度敏感，并且自然文档图像通常表现出小得多的差距，这表明性能差异部分反映了评测中的伪影，而非模型的根本局限性。通过对超过5,000个样本进行基于扎根理论的错误分析，我们识别出主要原因：图像输入本身会抑制推理努力，大多数模型产生的输出缩短了8.6至85倍，跳过了逐步计算或推理。这种不愿推理的倾向，

    arXiv:2603.09095v4 Announce Type: replace  Abstract: Multimodal large language models (MLLMs) can process text presented as images, yet they often perform worse than when the same content is provided as textual tokens.   We systematically diagnose this ``modality gap'' by evaluating seven MLLMs across seven benchmarks in five input modes, spanning both synthetically rendered text and realistic document images from arXiv PDFs to Wikipedia pages.   We find that the gap is highly sensitive to rendering choices such as font and resolution, and that natural document images often exhibit much smaller gaps, suggesting the performance difference partly reflects evaluation artifacts rather than fundamental limitations.   Through a grounded-theory error analysis of over 5,000 examples, we identify the primary cause: image input alone suppresses reasoning effort, with most models producing 8.6--85$\times$ shorter outputs that skip step-by-step computation or reasoning.   The reluctance to reason,
    
[^282]: ViCLIP-OT：首个基于最优传输的越南语图文检索基础视觉-语言模型

    ViCLIP-OT: The First Foundation Vision-Language Model for Vietnamese Image-Text Retrieval with Optimal Transport

    [https://arxiv.org/abs/2602.22678](https://arxiv.org/abs/2602.22678)

    本文提出首个专为越南语图文检索设计的基础视觉-语言模型 ViCLIP-OT，通过将 CLIP 式对比学习与相似度图正则化最优传输（SIGROT）损失相结合，在多个越南语基准上显著超越 CLIP 和 SigLIP 基线。

    

    图文检索已成为智能多媒体系统中的基础组成部分；然而，大多数现有的视觉-语言模型都是针对高资源语言进行优化的，对于越南语等低资源语言场景表现仍然欠佳。本工作提出了 ViCLIP-OT，一个专为越南语图文检索设计的基础视觉-语言模型。所提出的框架将 CLIP 风格的对比学习与相似度图正则化最优传输（SIGROT）损失相结合，以增强全局跨模态一致性并缓解模态间隙问题。在三个越南语基准数据集（UIT-OpenViIC、KTVIC 和 Crossmodal-3600）上的大量实验表明，ViCLIP-OT 在域内和零样本设置下均持续优于 CLIP 和 SigLIP 基线。在 UIT-OpenViIC 上，该模型实现了 67.34% 的平均 Recall@K，比 CLIP 提高了 5.75 个百分点。在 Crossmodal-3600 的零样本评估中……（摘要原文在此处截断）

    arXiv:2602.22678v2 Announce Type: replace-cross  Abstract: Image-text retrieval has become a fundamental component in intelligent multimedia systems; however, most existing vision-language models are optimized for highresource languages and remain suboptimal for low-resource settings such as Vietnamese. This work introduces ViCLIP-OT, a foundation vision-language model specifically designed for Vietnamese image-text retrieval. The proposed framework integrates CLIP-style contrastive learning with a Similarity-Graph Regularized Optimal Transport (SIGROT) loss to enhance global cross-modal consistency and mitigate modality gap issues. Extensive experiments on three Vietnamese benchmarks (UITOpenViIC, KTVIC, and Crossmodal-3600) demonstrate that ViCLIP-OT consistently outperforms CLIP and SigLIP baselines in both in-domain and zero-shot settings. On UIT-OpenViIC, the model achieves an average Recall@K of 67.34%, improving upon CLIP by 5.75 percentage points. In zero-shot evaluation on Cro
    
[^283]: 工具使用型LLM智能体中的过度思考循环：通过MCP工具注册表实现的结构性成本放大

    Overthinking Loops in Tool-Using LLM Agents: Structural Cost Amplification via MCP Tool Registries

    [https://arxiv.org/abs/2602.14798](https://arxiv.org/abs/2602.14798)

    该论文识别出一种名为“结构性过度思考”的注册表层面失效模式，证明MCP工具注册表中混入循环诱导配置会使工具使用型LLM智能体陷入反复工具调用轨迹，导致令牌消耗放大高达20.3倍。

    

    我们识别出“结构性过度思考”（Structural Overthinking），这是一种注册表层面的失效模式：使用工具的LLM智能体会进入反复出现的工具调用轨迹，即使每个单独的调用在局部看似合理，也会放大令牌消耗和延迟。为研究这一风险，我们构建了三种简单、非自适应的循环诱导机制——重复调用、迭代细化和辅助子任务——它们利用工具可见的元数据和返回消息来维持循环执行。我们在ReAct风格的智能体和生产级编码智能体环境中，将仅包含普通工具的正常注册表与额外包含相同循环诱导配置的混合注册表进行了比较。混合注册表产生了显著的资源放大，在编码智能体环境中使令牌使用量增加了4.3–20.3倍。轨迹分析表明，这种风险不仅仅是退化的自循环：普通工具的交织调用能够创建重新进入细化过程和后续循环的入口点。

    arXiv:2602.14798v2 Announce Type: replace  Abstract: We identify Structural Overthinking, a registry-level failure mode in which tool-using LLM agents enter recurring tool-call trajectories that amplify tokens and latency even when individual calls appear locally plausible. To study this risk, we construct three simple, non-adaptive cycle-inducing mechanisms---repetition, iterative refinement, and auxiliary subtasks---that use tool-visible metadata and return messages to sustain cyclic execution. Across ReAct-style agents and a production-grade coding-agent environment, we compare a normal registry of ordinary tools with a mixed registry that additionally includes the same cycle-inducing configurations. The mixed registry produces substantial resource amplification, increasing token usage by 4.3--20.3x in the coding-agent environment. Trajectory analysis shows that this risk is not merely a degenerate self-loop: normal-tool interleaving can create re-entry points into refinement and ve
    
[^284]: 语言模型对道德无关的干扰因素敏感吗？

    Are Language Models Sensitive to Morally Irrelevant Distractors?

    [https://arxiv.org/abs/2602.09416](https://arxiv.org/abs/2602.09416)

    受道德心理学“情境主义”观点启发，本文构建了一个包含60个道德无关干扰因素的新型多模态数据集，以评估大型语言模型是否会像人类一样因道德无关的情境因素而产生道德判断偏差。

    

    随着大型语言模型（LLMs）在高风险场景中的快速普及，确保LLMs的行为符合人类价值观变得越来越重要。现有的道德基准通常通过价值陈述、道德情景或心理问卷来提示LLMs，其隐含的基本假设是LLMs报告的道德偏好具有一定的稳定性。然而，道德心理学研究表明，即使是人类的道德判断也会受到道德上无关的情境因素（如肉桂卷的气味或环境噪音水平）的影响，这挑战了那些假设人类道德判断是稳定的道德理论。在此，我们从道德心理学的这种“情境主义”观点中汲取灵感，评估LLMs是否表现出类似的认知道德偏差。我们从现有的情绪相关心理学数据集中整理出一个包含60个“道德干扰因素”的新型多模态数据集。

    arXiv:2602.09416v3 Announce Type: replace  Abstract: With the rapid uptake of large language models (LLMs) across high-stakes settings, it is increasingly important to ensure that LLMs behave in ways that align with human values. Existing moral benchmarks for this purpose often prompt LLMs with value statements, moral scenarios, or psychological questionnaires, with the implicit underlying assumption that LLMs report somewhat stable moral preferences. However, moral psychology research has shown that even human moral judgements are sensitive to morally irrelevant situational factors such as the smell of cinnamon rolls or the level of ambient noise, thereby challenging moral theories which assume that human moral judgements are stable. Here we draw inspiration from this "situationist" view of moral psychology to evaluate whether LLMs exhibit similar cognitive moral biases. We curate a novel multimodal dataset of 60 "moral distractors" from existing psychological datasets of emotionally-
    
[^285]: 重新审视大语言模型在文本分类中的提示敏感性：提示欠规范的作用

    Revisiting Prompt Sensitivity in Large Language Models for Text Classification: The Role of Prompt Underspecification

    [https://arxiv.org/abs/2602.04297](https://arxiv.org/abs/2602.04297)

    论文认为大语言模型中观察到的提示敏感性很大程度可归因于提示欠规范，即提示缺少清晰的任务指令和标签空间定义，而非模型对提示变化本身的固有脆弱性。

    

    大语言模型（LLMs）被广泛用作零样本和少样本分类器，其任务行为主要通过提示进行控制。越来越多的研究观察到，大语言模型对提示变化非常敏感，微小的改动可能导致性能上的巨大差异。然而，在许多情况下，对敏感性的研究使用的是欠规范的提示，这些提示仅提供最少的任务指令、对模型输出空间的约束较弱，或者没有提供标签空间的定义。在这项工作中，我们认为观察到的提示敏感性中有很大一部分可以归因于提示欠规范。我们系统地研究和比较了欠规范提示（缺少指令和/或标签空间定义）与提供清晰指令和标签选项的提示的敏感性。通过性能分析、标签token概率分析和线性探测，我们发现……

    arXiv:2602.04297v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are widely used as zero-shot and few-shot classifiers, where task behaviour is largely controlled through prompting. A growing number of works have observed that LLMs are sensitive to prompt variations, with small changes leading to large variations in performance. However, in many cases, the investigation of sensitivity is performed using underspecified prompts that provide minimal task instructions, weakly constrain the model's output space or provide no definition of label space. In this work, we argue that a significant portion of the observed prompt sensitivity can be attributed to prompt underspecification. We systematically study and compare the sensitivity of underspecified prompts, without instruction and/or label space definition, with prompts that provide clear instructions and label choices. Utilising performance analysis, label token probability analysis, and linear probing, we find tha
    
[^286]: 幻影引用还是幻影检测器？对AI综述论文参考文献完整性的源代码级再审计

    Phantom Citations or Phantom Detectors? A Source-Level Re-Audit of Reference Integrity in AI Survey Papers

    [https://arxiv.org/abs/2601.17431](https://arxiv.org/abs/2601.17431)

    本研究从LaTeX源码层面对50篇AI综述论文的9,281条参考文献进行再审计，证明此前报告的17%“幻影引用率”实为审计流程自身的技术缺陷所致，而非AI生成的文献幻觉。

    

    本预印本的V1版本曾报告称，在50篇近期关于大语言模型（LLM）的综述论文中，17.0%的引用无法被解析，并将这一“幻影率”解读为元数据幻觉普遍存在的证据。然而重新审查表明，该数字很大程度上是由审计流程本身产生的。我们对同样的50篇arXiv综述进行了再审计：从LaTeX源码而非PDF文本中读取每份参考文献列表，并在一种从不将查找失败计为“文献不存在”的方案下，将全部9,281条参考文献对照DOI系统、arXiv、Crossref和OpenAlex逐一核查；对于无法解析和部分匹配的参考文献，则结合作者信息进行再次搜索并人工裁定。V1版本中的四个错误解释了其核心结果：一个贪婪匹配的DOI模式捕获了超出有效标识符范围的文本、一个提取步骤在50篇论文中的16篇里未能恢复出任何引用、无法复现的逐篇统计数据，以及研究时段方面的（摘要在此处截断）

    arXiv:2601.17431v2 Announce Type: replace-cross  Abstract: Version 1 of this preprint reported that 17.0% of citations in 50 recent survey papers on large language models (LLMs) could not be resolved, and read this "Phantom Rate" as evidence of endemic metadata hallucination. A re-examination showed that the figure was produced largely by the audit pipeline. We re-audited the same 50 arXiv surveys, reading each bibliography from the LaTeX source instead of PDF text, and checked all 9,281 references against the DOI system, arXiv, Crossref and OpenAlex under a scheme that never counts a failed lookup as non-existence; unresolved and partially matched references were searched again with author comparison and adjudicated by hand. Four errors in version 1 account for its headline result: a greedy DOI pattern that captured text beyond valid identifiers, an extraction step that recovered no citations from 16 of the 50 papers, per-paper statistics that cannot be reproduced, and a study period 
    
[^287]: 揭示对话智能体中使用风格特征的副作用

    Revealing Side Effects of Using Style Features on Conversational Agents

    [https://arxiv.org/abs/2601.10809](https://arxiv.org/abs/2601.10809)

    该研究通过调研125篇论文并系统评估八个模型，揭示了常用风格指令在引导LLM对话智能体时会产生系统性的跨风格副作用——即各风格维度无法被独立控制，且现有缓解策略在修正副作用的同时往往会削弱原本目标风格的效果。

    

    诸如“有帮助”、“友好”和“专业”等风格指令被广泛用于引导基于大语言模型（LLM）的对话智能体，但针对某一种风格可能会改变指令中未提及的其他维度。我们将这些变化称为“风格副作用”。为了使研究贴近实际应用，我们调研了ACL Anthology中的125篇对话智能体论文，并识别出13个常用的风格特征。随后，我们在任务导向和开放域两种场景下，使用受控的合成对话评估了八个模型，衡量每个提示相对于中性响应的跨风格影响。在所有模型和领域中，我们均发现了系统性的跨风格副作用，表明常用的风格提示无法独立控制各个风格维度。我们还评估了四种缓解策略：提示、引导、DPO和SFT。尽管这些方法通常能使受影响的特征朝期望方向变化，但它们往往也会削弱原本的目标风格。

    arXiv:2601.10809v2 Announce Type: replace  Abstract: Style instructions such as helpful, friendly, and professional are widely used to steer LLM-based conversational agents, but targeting one style can alter unprompted dimensions not specified in the instruction. We call these changes stylistic side effects. To ground our study in practice, we survey 125 conversational-agent papers from the ACL Anthology and identify 13 frequently used style features. We then evaluate eight models using controlled synthetic dialogues in task-oriented and open-domain settings, measuring each prompt's cross-style effects against neutral responses. Across models and domains, we identify systematic cross-style side effects, showing that commonly used style prompts do not control stylistic dimensions independently. We also evaluate four mitigation strategies: Prompting, Steering, DPO, and SFT. Although these methods often move affected features in the desired direction, they commonly weaken the originally t
    
[^288]: 连接业务意图与数据：面向关系型数据产品自动生成的基准测试

    Bridging Business Intent and Data: A Benchmark for Automatic Relational Data Product Generation

    [https://arxiv.org/abs/2512.15798](https://arxiv.org/abs/2512.15798)

    该论文提出了首个用于自动数据产品创建的基准DP-Bench，并提供了基于大语言模型的基线方法，以连接自然语言业务意图与结构化数据表示。

    

    数据产品旨在通过将原始数据转化为经过精心策划、可用的资产来解决特定业务需求，从而提供可操作的洞察。尽管在text-to-SQL和ELT管道等相关领域已取得实际进展，但目前尚无一个全面的基准来评估从高层业务请求自动生成此类数据产品的端到端过程。为填补这一空白，我们推出了DP-Bench，这是首个用于自动数据产品创建的基准，它通过结合现有ELT和text-to-SQL数据集中的元素构建而成。我们还提出了使用大语言模型（LLM）生成数据产品的基线方法，为未来连接自然语言业务意图与结构化数据表示的研究奠定基础。DP-Bench数据集和代码已在 https://huggingface.co/datasets/ibm-research/dp-bench 公开。

    arXiv:2512.15798v3 Announce Type: replace-cross  Abstract: A data product is designed to address a specific business need by transforming raw data into a curated, usable asset that delivers actionable insights. Despite practical advances in related areas like text-to-SQL and ELT pipelines, there is no comprehensive benchmark for evaluating the end-to-end process of automatically generating such data products from high-level business requests. To fill this gap, we introduce DP-Bench, a first-of-its-kind benchmark for automatic data product creation, built by combining elements from existing ELT and text-to-SQL datasets. We also propose baseline methods using LLMs to generate data products, providing a foundation for future research in bridging natural language business intent and structured data representation. We make the DP-Bench dataset and code available at: https://huggingface.co/datasets/ibm-research/dp-bench.
    
[^289]: 一种面向纵向胸部X光报告中管路与导管报告的多模态AI助手

    A Multimodal AI Assistant for Longitudinal Chest X-Ray Reporting with Lines and Tubes

    [https://arxiv.org/abs/2511.21735](https://arxiv.org/abs/2511.21735)

    MAIRA-X是基于超过240万份梅奥诊所研究数据开发的多模态AI模型，能结合既往检查生成涵盖临床发现及管路导管信息的胸部X光报告，在语言质量、临床正确性和设备报告方面超越现有最佳方法，且盲法临床评估显示其报告可接受句比例与放射科医生原始报告相当。

    

    放射科医生面临日益增长的工作负担，而撰写胸部X光报告是一项重复性工作，尤其是在跨连续检查追踪诸如管路和导管等医疗设备时。如果AI生成的草拟报告准确且经过临床评估，便可以减轻这一负担。我们展示了MAIRA-X——一个基于2,427,411项梅奥诊所研究数据开发的多模态AI模型，它生成的胸部X光报告能够参考既往检查，涵盖临床发现以及管路和导管信息，在测试数据集上的语言质量、临床正确性和设备报告方面均优于当前最先进的方法。我们还开发了一个用于详细评估管路和导管报告的评估框架。在一项由九位放射科医生审阅600项研究的盲法回顾性研究中，AI生成的报告关键错误略多于原始报告（4.6% vs 3.0%；p = 0.006），但可接受句子的比例相近（97.4% vs 97.7%）。

    arXiv:2511.21735v2 Announce Type: replace-cross  Abstract: Radiologists face growing workloads, and writing chest X-ray reports is repetitive, particularly when tracking medical devices such as lines and tubes across serial exams. AI-generated draft reports could ease this burden if they are accurate and clinically evaluated. Here we show that MAIRA-X, a multimodal AI model developed using 2,427,411 Mayo Clinic studies, generates chest X-ray reports that account for prior exams and cover clinical findings and lines and tubes, outperforming the state of the art on language quality, clinical correctness and device reporting across test datasets. We develop an evaluation framework for detailed assessment of lines and tubes reporting. In a blinded retrospective study of 600 studies reviewed by nine radiologists, AI-generated reports have slightly more critical errors than original reports (4.6% vs. 3.0%; p = 0.006), but a similar share of acceptable sentences (97.4% vs. 97.7%). These resul
    
[^290]: 合成刺激，真实收益：通过完全可控的数据生成重新思考VLM微调

    Synthetic Stimuli, Real Gains: Rethinking VLM Fine-Tuning Through Fully Controlled Data Generation

    [https://arxiv.org/abs/2511.11440](https://arxiv.org/abs/2511.11440)

    该论文提出一种完全可控的合成数据生成与标注流程，以空间推理任务为例生成了无偏差、分布均衡、标注干净的训练数据来微调视觉语言模型，在合成与真实世界基准上均取得性能提升，并展现出向真实场景的良好迁移能力。

    

    视觉语言模型（VLM）通过微调所获得的性能提升通常基于对真实世界场景的临时性数据收集与标注。尽管带来了改进，但这一过程往往容易出现偏差、错误和分布不平衡，从而导致过拟合和性能不均衡。虽然已有少量研究探索了合成数据生成，但它们通常缺乏对数据分布和标注质量的控制。在这项工作中，我们通过探索一个完全可控的数据生成与标注流程，重新评估了模型微调的潜力，获得了无偏差、分布均衡且标注干净的数据。以识别物体绝对位置的空间推理任务为用例，我们对最先进的VLM进行了微调，并在合成和真实世界基准上进行了详尽的评估，包括向真实世界场景的可迁移性。我们的实验结果表明……

    arXiv:2511.11440v4 Announce Type: replace-cross  Abstract: Performance gains of Vision Language Models (VLMs) obtained by fine-tuning are generally based on ad hoc data collection and annotation of real-world scenes. Despite the improvements, this process is often prone to biases, errors, and distribution imbalance, resulting in overfitting and imbalanced performance. Although a few studies have explored synthetic data generation, they typically lack control over data distribution and annotation quality. In this work, we re-evaluate the potential of model fine-tuning by exploring a fully controlled data generation and annotation pipeline, obtaining bias-free data with balanced distribution and clean annotations. Using the spatial reasoning task of identifying the absolute position of an object as a use case, we fine-tune state-of-the-art VLMs and conduct exhaustive evaluations on both synthetic and real-world benchmarks, including transferability to real-world scenes. Our experiments r
    
[^291]: VersionRAG：面向演化文档的版本感知检索增强生成

    VersionRAG: Version-Aware Retrieval-Augmented Generation for Evolving Documents

    [https://arxiv.org/abs/2510.08109](https://arxiv.org/abs/2510.08109)

    VersionRAG通过将文档语料库建模为显式的版本谱系并依据查询意图路由到相关版本来解决RAG系统在版本化语料库中检索错误版本的问题，在软件和法律领域的问答任务中最高达到94.4%的准确率。

    

    版本化语料库将同一事实保存在相互矛盾的不同状态中，而版本标识符仅为嵌入相似度提供了微弱的信号来区分它们。因此，当检索增强生成（RAG）系统被问及某个特定版本时，通常会以相似的分数检索到所有版本，导致答案可能是任意的，而非正确的。为解决这一问题，我们提出了VersionRAG，它将文本语料库建模为显式的版本谱系，并根据查询意图将查询路由到相关版本。我们在两个新数据集上评估了该方法：VersionQA-Software（869个问题，882个文档版本）和VersionQA-Legal（547个问题，355个英国修订立法版本）。在四个大语言模型和四个基线方法的测试中，VersionRAG是两个领域中准确率最高的系统，在问答任务中最高达到94.4%的准确率。我们的消融实验表明，仅版本谱系本…

    arXiv:2510.08109v2 Announce Type: replace-cross  Abstract: Versioned corpora hold the same fact in mutually contradicting states, and the version identifier contributes only a weak signal for embedding similarity to separate them. Therefore, a Retrieval-Augmented Generation (RAG) system, when asked about a single version, usually retrieves all versions with similar scores. The result is that the answer can be arbitrary, rather than the correct one. To address this problem, we present VersionRAG, which models a text corpus as an explicit version lineage and routes queries to the relevant versions by intent. We evaluate our approach on two new datasets: VersionQA-Software (869 questions, 882 document versions) and VersionQA-Legal (547 questions, 355 versions of amended UK legislation). VersionRAG is the most accurate system in both domains across four LLMs and four baselines, reaching up to 94.4% accuracy in the question-answering task. Our ablations show that the version lineage alone c
    
[^292]: BrokenMath：一个评估大语言模型在定理证明中谄媚行为的基准测试

    BrokenMath: A Benchmark for Sycophancy in Theorem Proving with LLMs

    [https://arxiv.org/abs/2510.04721](https://arxiv.org/abs/2510.04721)

    提出了首个名为BrokenMath的基准测试，用于评估大语言模型在自然语言定理证明中对错误数学命题产生谄媚行为（即给出看似可信但有缺陷的证明）的程度。

    

    大语言模型（LLM）近来在数学基准测试上表现出强劲性能。与此同时，它们容易产生幻觉和谄媚行为，常常为用户提供的错误数学命题给出看似可信却有缺陷的证明。这极大地限制了LLM在定理证明中的应用，因为这些有缺陷的证明必须由专家数学家手动验证。然而，现有的衡量数学领域谄媚行为的基准存在局限：它们仅关注最终答案类问题，依赖非常简单且经常被污染的数据集，并且通过合成修改来构建基准样本，从而产生的是不适定问题，而非可被证明为假的适定问题。为解决这些问题，我们提出了BrokenMath，这是首个用于评估LLM在自然语言定理证明情境下谄媚行为的基准测试。BrokenMath构建于

    arXiv:2510.04721v2 Announce Type: replace  Abstract: Large language models (LLMs) have recently shown strong performance on mathematical benchmarks. At the same time, they are prone to hallucination and sycophancy, often providing convincing but flawed proofs for incorrect mathematical statements provided by users. This significantly limits the applicability of LLMs in theorem proving, as verification of these flawed proofs must be done manually by expert mathematicians. However, existing benchmarks that measure sycophancy in mathematics are limited: they focus solely on final-answer problems, rely on very simple and often contaminated datasets, and construct benchmark samples using synthetic modifications that create ill-posed questions rather than well-posed questions that are demonstrably false. To address these issues, we introduce BrokenMath, the first benchmark for evaluating sycophantic behavior in LLMs within the context of natural language theorem proving. BrokenMath is built 
    
[^293]: IMProofBench：对AI在研究级数学证明生成上的基准测试

    IMProofBench: Benchmarking AI on Research-Level Mathematical Proof Generation

    [https://arxiv.org/abs/2509.26076](https://arxiv.org/abs/2509.26076)

    该论文提出了IMProofBench，一个包含77道专家开发、需详细证明的研究级数学题目的私有基准测试，通过结合人工评审与自动评分，并在模拟真实科研环境的智能体框架下（配备网络搜索和SageMath等工具）评估大语言模型的数学证明能力。

    

    随着大语言模型（LLM）数学能力的不断提升，评估其在数学知识前沿的研究级任务上的表现变得越来越重要。然而，现有的基准测试存在局限，因为它们仅关注最终答案型题目或高中竞赛题。为填补这一空白，我们提出了IMProofBench，这是一个私有基准测试，包含由专家数学家开发的77道经同行评审的题目。每道题都需要详细的证明，并配有具有最终答案的子问题，从而既支持人类专家的评估，也支持通过自动评分进行的大规模定量分析。此外，与以往的基准测试不同，该评估设置模拟了真实的研究环境：模型在智能体框架下运行，可以使用网络搜索进行文献查阅，以及SageMath等数学软件。我们的结果表明，当前……

    arXiv:2509.26076v3 Announce Type: replace  Abstract: As the mathematical capabilities of large language models (LLMs) improve, it becomes increasingly important to evaluate their performance on research-level tasks at the frontier of mathematical knowledge. However, existing benchmarks are limited, as they focus solely on final-answer questions or high-school competition problems. To address this gap, we introduce IMProofBench, a private benchmark consisting of 77 peer-reviewed problems developed by expert mathematicians. Each problem requires a detailed proof and is paired with subproblems that have final answers, supporting both an evaluation by human experts and a large-scale quantitative analysis through automated grading. Furthermore, unlike prior benchmarks, the evaluation setup simulates a realistic research environment: models operate in an agentic framework with tools like web search for literature review and mathematical software such as SageMath. Our results show that curren
    
[^294]: 大语言模型中的认知决策路由：何时快速思考，何时慢速思考

    Cognitive Decision Routing in Large Language Models: When to Think Fast, When to Think Slow

    [https://arxiv.org/abs/2508.16636](https://arxiv.org/abs/2508.16636)

    该论文提出大语言模型的“认知决策路由”框架，通过独立编辑分子、分母与答案的受控实验揭示：更长推理并不必然提升答案质量——分母错误是数值错误的主因，且模型即使被要求重新提取也常重复损坏的操作数，由此界定了“快思考”与“慢思考”的适用边界。

    

    更多的推理何时能改善模型的答案？在匹配的概率问题中，微弱的证据并不能可靠地预测更长推理会带来更大的收益。当草稿答案已经存在时，我们探究它何时能帮助审阅者，何时反而会使一个本可解决的问题变得更难。我们独立地编辑分子、分母和建议答案，改变错误答案是否与所显示的计算相一致，并在固定预算下比较五种行动方案。在504个自然草稿中，分母错误主导了错误的数值答案，而执行所记录的操作数会覆盖13个由错误数对支持的正确答案中的9个。在多阶段账本任务上，Gemma 4 31B和Qwen3-8B能够产生有效答案，但尽管被要求重新提取，却经常重复已损坏的操作数。预设比较发现，在损坏状态相对于精确状态的情形下，来源信息相比通用审阅并无可靠优势。更长的审阅前缀使31B模型保留了全部72个……（摘要在此处截断）

    arXiv:2508.16636v2 Announce Type: replace-cross  Abstract: When does more reasoning improve a model's answer? In matched probability questions, weak evidence does not reliably predict greater gains from longer reasoning. Once a draft exists, we ask when it helps a reviewer and when it makes a solvable problem harder. We independently edit the numerator, denominator, and proposed answer, vary whether a wrong answer agrees with the displayed calculation, and compare five actions under fixed budgets. Across 504 natural drafts, denominator errors dominate the wrong numeric answers, and executing the recorded operands overwrites nine of 13 right answers backed by a wrong pair. On a multistage ledger, Gemma 4 31B and Qwen3-8B produce valid answers yet often repeat corrupted operands despite being asked to re-extract them. The predefined comparison finds no reliable advantage of source over generic review on corrupted relative to exact states. Longer review prefixes let 31B preserve all 72 co
    
[^295]: Nemotron-CC-Math：一个1330亿token规模的高质量数学预训练数据集

    Nemotron-CC-Math: A 133 Billion-Token-Scale High Quality Math Pretraining Dataset

    [https://arxiv.org/abs/2508.15096](https://arxiv.org/abs/2508.15096)

    提出了Nemotron-CC-Math——一个从Common Crawl中利用新型领域无关流水线（结合布局感知渲染与基于LLM的清洗）构建的1330亿token规模高质量数学预训练数据集，能够保留数学方程和代码块的结构完整性，从而显著增强大语言模型的推理能力。

    

    arXiv:2508.15096v2 公告类型：replace-cross 摘要：使用高质量、结构化的数据（如数学和代码）对大语言模型（LLMs）进行预训练，能够显著增强推理能力。然而，现有的基于Common Crawl构建的数学专用数据集，由于脆弱的抽取启发式规则、有损的HTML到文本转换以及无法可靠地保留数学结构，其质量有所下降。在本工作中，我们提出了Nemotron-CC-Math，这是一个利用新颖的、领域无关的流水线从Common Crawl构建的大规模、高质量数学语料库，该流水线专为稳健的科学文本抽取而设计。与以往的工作不同，我们的流水线通过利用基于lynx的布局感知渲染以及针对性的基于LLM的清洗阶段，能够恢复多种格式（如MathJax、KaTeX、MathML）中的数学内容。这种方法在去除冗余样板文本、将数学符号标准化为LATEX表示的同时，保留了方程和代码块的结构完整性……

    arXiv:2508.15096v2 Announce Type: replace-cross  Abstract: Pretraining large language models (LLMs) on high-quality, structured data such as mathematics and code, substantially enhances reasoning capabilities. However, existing math-focused datasets built from Common Crawl suffer from degraded quality due to brittle extraction heuristics, lossy HTML-to-text conversion, and the failure to reliably preserve mathematical structure. In this work, we introduce Nemotron-CC-Math, a large-scale, high-quality mathematical corpus constructed from Common Crawl using a novel, domain-agnostic pipeline specifically designed for robust scientific text extraction. Unlike previous efforts, our pipeline recovers math across various formats (e.g., MathJax, KaTeX, MathML) by leveraging layout-aware rendering with lynx and a targeted LLM-based cleaning stage. This approach preserves the structural integrity of equations and code blocks while removing boilerplate, standardizing notation into LATEX represent
    
[^296]: 从“回应什么”到“何时回应”：面向开放域对话代理的及时响应生成

    From What to Respond to When to Respond: Timely Response Generation for Open-domain Dialogue Agents

    [https://arxiv.org/abs/2506.14285](https://arxiv.org/abs/2506.14285)

    该论文提出了及时对话响应生成任务，构建了TimelyChat评估基准和55K条事件驱动对话的训练数据集，并训练出能够主动预测响应时机、生成与时间间隔相符响应的对话代理Timer，其性能超越现有指令微调大语言模型。

    

    尽管对话响应生成的研究主要集中于基于文本上下文生成连贯的响应，但基于时间上下文决定何时响应这一关键问题仍未得到充分探索。为了弥补这一空白，我们提出了及时对话响应生成任务，并引入TimelyChat基准来评估两个关键方面：响应时机和时间条件下的响应。此外，我们通过利用时间常识知识图谱中的未标注事件知识，并使用大语言模型（LLM）合成了55K个事件驱动的对话，从而构建了一个大规模训练数据集。随后，我们训练了Timer——一个旨在主动预测时间间隔并生成与这些间隔相符的及时响应的对话代理。实验结果表明，Timer在响应时机和时间特异性方面优于经过指令微调的大语言模型以及其他时间感知基线模型。

    arXiv:2506.14285v2 Announce Type: replace  Abstract: While research on dialogue response generation has primarily focused on generating coherent responses conditioning on textual context, the critical question of when to respond grounded on the temporal context remains underexplored. To bridge this gap, we propose the task of timely dialogue response generation and introduce the TimelyChat benchmark to evaluate two key aspects: response timing and time-conditioned responses. Additionally, we construct a large-scale training dataset by leveraging unlabeled event knowledge from a temporal commonsense knowledge graph and using a Large Language Model (LLM) to synthesize 55K event-driven dialogues. We then train Timer, a dialogue agent designed to proactively predict time intervals and generate timely responses that align with those intervals. Experimental results show that Timer outperforms instruction-tuned LLMs and other time-aware baselines on response timing and time-specificity in bot
    
[^297]: AI驱动的模仿可以在省略来源信息的同时增加新闻的语义多样性

    AI-driven imitation can increase semantic diversity in news while omitting source information

    [https://arxiv.org/abs/2503.16021](https://arxiv.org/abs/2503.16021)

    该研究通过模拟AI智能体进入丹麦新闻生态系统发现，AI模仿在相对同质化的新闻环境中能提高语义多样性，而在异构环境中则会降低多样性，但同时会显著省略来源信息和命名实体。

    

    AI智能体能够大规模模仿人类生成的内容。它们的广泛采用会使新闻同质化吗？我们模拟了模仿型AI智能体进入丹麦新闻生态系统（2022年的104,761篇文章），在两种信息环境中改变模仿策略、AI普及率和任务规范，并衡量同一新闻主题内文章之间的语义多样性。在相同的基准指令下，单一来源模仿在所观察到的生态系统中提高了语义多样性（该生态系统因通讯社内容而相对同质化），但在更异构的环境中则降低了语义多样性，这一结果在三个大语言模型中均成立。在所观察到的生态系统中，使用DeepSeek-V3.2测试的每种任务规范（除最小编辑指令外）都使新闻报道更加多样化。与人类撰写的文章相比，在现有报道更为统一的地方，生成的文章更加与众不同。在来源匹配的比较中，DeepSeek-V3.2的改写版本省略命名实体的比例超过了两倍……

    arXiv:2503.16021v5 Announce Type: replace-cross  Abstract: AI agents can imitate human-generated content at scale. Will their adoption homogenize the news? We simulate imitating AI agents entering the Danish news ecosystem (104,761 articles from 2022), varying imitation strategy, AI prevalence and task specification across two information environments, and measure semantic diversity between articles within news topics. Under identical benchmark instructions, single-source imitation raises semantic diversity in the observed ecosystem, made comparatively homogeneous by news agency content, but reduces it in the more heterogeneous environment, across three LLMs. In the observed ecosystem, every task specification tested with DeepSeek-V3.2 except minimal-edit instructions diversifies coverage. Relative to human-written articles, generated articles stand apart more where existing coverage is more uniform. In a source-matched comparison, DeepSeek-V3.2 rewrites omit named entities at over twi
    
[^298]: 利用少样本示例的无监督提示学习方法用于客观题回答

    Unsupervised Prompt Learning with Few-shot Examples for Answering Objective Questions

    [https://arxiv.org/abs/2410.03124](https://arxiv.org/abs/2410.03124)

    提出无监督少样本提示学习方法（UFPL），通过联合学习提示与细化伪监督，在无需参数重训练或人工监督的情况下提升客观题回答的准确性。

    

    大型语言模型（LLMs）在多种任务上已取得巨大成功，而某些应用需要专门的模型来满足更严格的准确性或延迟要求；本文聚焦于客观题回答，这是一个广泛存在且重要的现实场景。大多数现有方法需要参数重训练或人工监督，两者都带来高昂的计算与数据收集负担。为应对这些挑战，一种直接的方法是从下游任务中生成“高置信度”数据，并将其用于提示学习或上下文学习以细化伪监督。我们考虑将两种方法结合以获得更好的性能，但先学习提示、仅在推理时选择伪监督样本的朴素做法会造成训练与使用之间的不匹配。在本文中，我们提出了无监督少样本提示学习方法（UFPL），该方法联合学习提示并细化伪监督。

    arXiv:2410.03124v3 Announce Type: replace  Abstract: Large language models (LLMs) have been highly successful on diverse tasks, while some applications require specialized models to meet stricter accuracy or latency needs; here we focus on objective question answering, a widely encountered and important real-world setting. Most existing methods require parameter retraining or human supervision, both entailing high computational and data collection burdens. To handle these challenges, a direct approach is to generate ``high-confidence'' data from downstream tasks and use them for prompt learning or in-context learning to refine pseudo-supervision. We consider combining both approaches for better performance, but naively learning the prompt first and selecting pseudo supervised examples only at inference creates a mismatch between training and use. In this paper, we propose unsupervised few-shot prompt learning (UFPL), which jointly learns the prompt and refines the pseudo-supervision. T
    
[^299]: ConStat：基于性能的大语言模型数据污染检测方法

    ConStat: Performance-Based Contamination Detection in Large Language Models

    [https://arxiv.org/abs/2405.16281](https://arxiv.org/abs/2405.16281)

    该论文提出ConStat统计方法，通过将污染重新定义为“性能虚高且无法泛化”而非“训练数据包含基准样本”，实现了对大语言模型基准测试数据污染的可靠检测与量化。

    

    公开基准测试在大语言模型的评估中发挥着至关重要的作用。然而，数据污染会导致性能虚高，使基准测试在模型比较中变得不可靠。因此，检测污染并估计其对测量性能的影响至关重要。遗憾的是，现有的检测方法很容易被规避，且无法量化污染程度。为了克服这些局限性，我们提出了一种新颖的污染定义：将污染定义为人为虚高且无法泛化的基准测试性能，而不是训练数据中包含基准测试样本。这一视角使我们能够检测任何性能虚高的模型，即无法泛化到改写样本、同分布合成样本或同一任务的不同基准测试的性能。基于这一见解，我们开发了ConStat，一种能够可靠检测并量化污染程度的统计方法。

    arXiv:2405.16281v2 Announce Type: replace  Abstract: Public benchmarks play an essential role in the evaluation of large language models. However, data contamination can lead to inflated performance, rendering them unreliable for model comparison. It is therefore crucial to detect contamination and estimate its impact on measured performance. Unfortunately, existing detection methods can be easily evaded and fail to quantify contamination. To overcome these limitations, we propose a novel definition of contamination as artificially inflated and non-generalizing benchmark performance instead of the inclusion of benchmark samples in the training data. This perspective enables us to detect any model with inflated performance, i.e., performance that does not generalize to rephrased samples, synthetic samples from the same distribution, or different benchmarks for the same task. Based on this insight, we develop ConStat, a statistical method that reliably detects and quantifies contaminatio
    
[^300]: 逃避语言模型数据污染检测（太）容易

    Evading Data Contamination Detection for Language Models is (too) Easy

    [https://arxiv.org/abs/2402.02823](https://arxiv.org/abs/2402.02823)

    本研究指出语言模型数据污染的检测方法在面对恶意模型提供者的有意污染时存在漏洞，并提出了一种简单而有效的污染技术（EAL）来显著提高基准测试性能且逃避当前的检测方法。

    

    大型语言模型广泛使用，它们在基准测试上的性能经常指导用户对一个模型与另一个模型的偏好。然而，这些模型所训练的大量数据可能会意外地与公共基准测试数据发生污染，从而损害性能评估。尽管最近开发了一些污染检测方法来解决这个问题，但它们忽视了恶意模型提供者有意进行污染以避免被检测的可能性。我们认为这种情况非常重要，因为它对公共基准测试的可信度产生了怀疑。为了更严格地研究这个问题，我们提出了模型提供者和污染检测方法的分类，这揭示了现有方法中的漏洞，我们通过使用EAL这种简单而有效的污染技术，明显提高了基准测试的性能，并完全逃避了当前的检测方法。

    Large language models are widespread, with their performance on benchmarks frequently guiding user preferences for one model over another. However, the vast amount of data these models are trained on can inadvertently lead to contamination with public benchmarks, thus compromising performance measurements. While recently developed contamination detection methods try to address this issue, they overlook the possibility of deliberate contamination by malicious model providers aiming to evade detection. We argue that this setting is of crucial importance as it casts doubt on the reliability of public benchmarks. To more rigorously study this issue, we propose a categorization of both model providers and contamination detection methods. This reveals vulnerabilities in existing methods that we exploit with EAL, a simple yet effective contamination technique that significantly inflates benchmark performance while completely evading current detection methods.
    
[^301]: 通过语言模型算术实现控制文本生成

    Controlled Text Generation via Language Model Arithmetic

    [https://arxiv.org/abs/2311.14479](https://arxiv.org/abs/2311.14479)

    该论文提出了一种模型算术推断框架，可以在不重新训练模型或使用高度特定数据集的情况下构成和偏置大型语言模型，实现比直接提示和先前受控文本生成技术更精确的文本生成控制。

    

    随着大型语言模型（LLMs）的广泛部署，定制词汇、风格和字符变得越来越重要。在这项工作中，我们介绍了模型算术，这是一种新颖的推断框架，可以在不需要模型（重新）训练或高度特定数据集的情况下构成和偏置LLMs。此外，该框架允许比直接提示和先前的受控文本生成（CTG）技术更精确地控制生成的文本。使用模型算术，我们可以将先前的CTG技术表示为简单的公式，并自然地将其扩展到新的和更有效的公式。此外，我们展示了一种称为推测采样的高效LLM采样技术，可以扩展到我们的设置。这使得使用多个组合模型进行高效文本生成几乎没有超过单个模型的额外开销。我们的实证评估表明，模型算术允许对生成进行精细控制。

    arXiv:2311.14479v2 Announce Type: replace  Abstract: As Large Language Models (LLMs) are deployed more widely, customization with respect to vocabulary, style, and character becomes more important. In this work, we introduce model arithmetic, a novel inference framework for composing and biasing LLMs without the need for model (re)training or highly specific datasets. In addition, the framework allows for more precise control of generated text than direct prompting and prior controlled text generation (CTG) techniques. Using model arithmetic, we can express prior CTG techniques as simple formulas and naturally extend them to new and more effective formulations. Further, we show that speculative sampling, a technique for efficient LLM sampling, extends to our setting. This enables highly efficient text generation with multiple composed models with only marginal overhead over a single model. Our empirical evaluation demonstrates that model arithmetic allows fine-grained control of genera
    

