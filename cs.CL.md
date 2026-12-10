# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers](https://arxiv.org/abs/2612.15491) | 该论文提出一种新型对比蒸馏方法：通过自然语言描述将强教师模型负向引导为“更差的教师”并与原教师形成对比来训练学生策略，从而无需任务特定的强化学习训练，并在数学推理任务上显著提升了训练效果。 |
| [^2] | [Training LLMs to Guide Research by Studying AI Research Papers](https://arxiv.org/abs/2612.15445) | 提出PESTO方法，将AI研究论文分解为相互关联的研究决策（识别文献空白、提出方法、设计实验、解释结果）并转化为带准则级评分奖励的短周期代理任务，从而以较低成本可靠地训练大语言模型提供研究指导。 |
| [^3] | [Can Language Models Learn from Failures Alone at Test Time?](https://arxiv.org/abs/2612.15433) | 本文提出受控重分布方法，使语言模型能够在测试时仅利用失败信号（无需细粒度奖励反馈）进行训练，通过受控重塑token级预测分布，在数学、代码和游戏任务中显著提升可解性与样本效率。 |
| [^4] | [When English Says Only "You": Script and Social Register in LLM Generation](https://arxiv.org/abs/2612.15419) | 该预注册研究发现，要求拉丁字母转写会使大语言模型在翻译英语“you”时更倾向于选择亲近（非正式）的称谓语域，但这一效应完全依赖LLM评判者的判断，且在不同语言和模型之间存在差异。 |
| [^5] | [MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing](https://arxiv.org/abs/2612.15402) | 本文提出MAPP方法，将跨语言表示差异分解为语言成分与性能成分，仅沿性能成分进行表示对齐，从而在保留语言身份的同时更有效地提升大语言模型在低资源语言上的性能。 |
| [^6] | [Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups](https://arxiv.org/abs/2612.15369) | 该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。 |
| [^7] | [HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs](https://arxiv.org/abs/2612.15368) | HyperLean构建了一个统一的多语料库Lean 4证明超图、分层数据集索引和超图引导的训练框架，通过严格的防泄漏数据划分和拓扑依赖锥微调方法，为研究级神经定理证明提供了大规模高质量资源。 |
| [^8] | [Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity](https://arxiv.org/abs/2612.15336) | 该论文首次系统研究了视觉语言模型权重剪枝中校准数据“选什么”与“怎么用”这一被忽视的设计空间，发现任务匹配并不能作为可靠的校准数据源选择标准，并揭示了数据流设计与模块特异性敏感性对剪枝效果的关键影响。 |
| [^9] | [Can a Language Model Lose Its Global Workspace Without Changing Its Behavior?](https://arxiv.org/abs/2612.15303) | 该论文通过对Claude实施轻度量化与剪枝等保持行为的实际修改，检验全局工作空间意识理论能否在不翻转意识判断的前提下检测到模型内部的变化，从而回应了Hoel（2025）关于没有任何意识理论可在语言模型上被检验的论断。 |
| [^10] | [How blind is blind review? Evaluating techniques for deanonymizing reviews](https://arxiv.org/abs/2612.15282) | 本研究结合审稿引用分析、审稿嵌入与大语言模型查询，在不依赖写作风格的情况下从超过9000名NLP领域候选审稿人中正确识别出高达19.76%审稿意见的真实审稿人，并发现删除引用可显著降低去匿名化风险。 |
| [^11] | [What's in a Sign Token? Designing Motion Tokens for Multilingual Sign Language Generation](https://arxiv.org/abs/2612.15280) | 提出LaCRoS方法，将手语动作标记拆分为语言模型可从文本预测的粗糙编码和由小型解码器实现的细化层级，并利用语言模型输入嵌入实现词级对齐，无需注释即可用一个模型支持美、中、德三种手语生成，性能超越现有标记化方法。 |
| [^12] | [Cooperation Bench: Tools Are Easy, People Are Hard](https://arxiv.org/abs/2612.15271) | 该论文提出了 Cooperation Bench，首个评估 LLM 智能体与真实同事协作能力的基准测试，通过“员工外出留请求”的场景考察智能体询问知情者、等待决策者和通知受影响者这三项人际协作能力，弥补了现有基准只考核工具使用而忽视协作的不足。 |
| [^13] | [HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2612.15249) | HarnessWorld将智能体框架的修改建模为状态转移，通过多步前瞻对路径排序并仅实际评估最优路径的首个修改，同时在线更新世界模型，从而大幅降低递归自我改进的测试成本并保持预测准确性。 |
| [^14] | [OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs](https://arxiv.org/abs/2612.15217) | OTKnow是首个由486道题目组成、用于衡量大语言模型对运营技术设备（保护继电器、PLC、核安全仪控、无人机）闭卷事实知识（设置、命令、点表）的基准，并通过oracle-RAG对照条件评估了十一个模型。 |
| [^15] | [Pac{\`i}MT: Advancing Machine Translation for Underserved Eastern Lombard](https://arxiv.org/abs/2612.15190) | 本研究利用词典、谚语、福音译本等少量易得数据构建了首个意大利语到东伦巴第语的机器翻译系统PacìMT，证明自建回译数据带来的增益最大，且仅2300万参数的字符级小模型竟能超越为其生成训练数据的LLM以及规模大27倍的微调版NLLB。 |
| [^16] | [CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants](https://arxiv.org/abs/2612.15189) | CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。 |
| [^17] | [vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms](https://arxiv.org/abs/2612.15175) | 该论文提出vMF-CLIP，将CLIP中被丢弃的特征范数解读为von Mises-Fisher分布的集中度参数，并通过概率乘积核将方向与集中度共同纳入对比学习，以提升跨模态检索效果。 |
| [^18] | [Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice](https://arxiv.org/abs/2612.15137) | 本文介绍并部署了 Atlas-Patent——一个面向专利实务的高保真智能体搜索系统，其“保真度”体现为忠实遵循用户约束、基于原始文献判断并提供可验证证据，并通过 12 周的专利律师调研、基线评估和封闭测试完成了真实世界验证。 |
| [^19] | [Knowledge Access Control for Large Language Models: Foundations, Frameworks, and Techniques](https://arxiv.org/abs/2612.15133) | 本文提出了针对大语言模型知识访问控制的端到端分析框架，将现有方法系统归纳为六大技术路线，并综合评估了各方法在安全性、授权效用与部署方面的权衡及未来挑战。 |
| [^20] | [A Survey on Representing Linguistic Style: Challenges and Opportunities](https://arxiv.org/abs/2612.15124) | 这篇综述系统梳理了NLP与社会语言学中语言风格的概念化方式、风格表示的构建与评估方法，并探讨了风格表示在现代NLP流程（如数据集策划与评估）及其他领域应用中的关键作用与开放研究问题。 |
| [^21] | [How Native Are Native Vision-Language Models?](https://arxiv.org/abs/2612.15118) | 该论文通过用完全相同的权重、参数和数据构建原生与基于编码器两种VLM进行受控对比，揭示出原生VLM性能落后的根本原因在于深度分配竞争——视觉编码与文本读取图像各自都需要充足的层数，共享深度导致两项任务相互掣肘。 |
| [^22] | [WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales](https://arxiv.org/abs/2612.15097) | WeMM-Embedding-Omni 是一系列覆盖 0.9B 至 35B-A3B 规模的通用全模态嵌入模型，支持文本、图像、音频、视频及交错输入，通过三阶段训练流程在 MMEB-v3 等公开评测中达到最先进性能。 |
| [^23] | [Graph-Based Evidence Retrieval and System 1 Decisions for Insurance Question Answering in Persian and English](https://arxiv.org/abs/2612.15075) | 本研究为伊朗法规和新加坡保单构建证据图谱及400题双语基准，通过图谱扩展、置信度门控路由和系统1模型重排序等四种检索增强管线，显著提升了保险问答中完整证据召回率和答案准确率。 |
| [^24] | [ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG](https://arxiv.org/abs/2612.15038) | 提出ROPE框架，以“全程关系驱动”为原则，将关系作为多跳检索的组织结构，通过句子级隐式图与依赖感知的关系查询来正确组装跨跳证据链，解决现有KG-RAG方法证据链不完整或错误的问题。 |
| [^25] | [Latent Geometry Compression for Spatially Intelligent Multimodal LLMs](https://arxiv.org/abs/2612.15037) | GeoZip通过将3D基础模型的潜在几何压缩为紧凑的场景token来训练MLLM，且训练后可丢弃教师模型和预测器，使多模态大语言模型在推理时无需3D标注或3D编码器即可获得最先进的空间理解能力。 |
| [^26] | [CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval](https://arxiv.org/abs/2612.14996) | CompassRAG提出了一种多轮GraphRAG框架，通过动态证据图以带来源链接的三元组形式提供显式可追溯的工作记忆，并利用查询感知的关系图检索来适应跨轮次变化的证据需求。 |
| [^27] | [When Does Joint Training Help Arabic Sarcasm, Sentiment, and Stance Detection?](https://arxiv.org/abs/2612.14974) | 该研究发现，在数据充足时联合训练对阿拉伯语讽刺、情感和立场检测并无帮助，只有当立场检测数据稀缺且任务间共享可训练容量时，联合训练才能带来1-2个百分点的提升。 |
| [^28] | [Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents](https://arxiv.org/abs/2612.14970) | 该论文发现将语音特征注入冻结LLM的中层（第3-8层）而非输入嵌入层，仅用零梯度岭回归（2.4秒）或约2美元的蒸馏即可大幅提升语音理解能力，从而低成本构建本地全双工工具调用语音智能体。 |
| [^29] | [A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems](https://arxiv.org/abs/2612.14968) | 该论文提出了一种基于图式的计算论证形式化方法，通过将论证、攻击和解释图式嵌入系统设计过程，使决策支持系统具备透明可解释性，并提供了两种被证明正确且完备的算法用于构建论证框架和生成自然语言解释。 |
| [^30] | [Steering by Osmosis: Implicit LLM Behavior Steering through Context](https://arxiv.org/abs/2612.14954) | 该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。 |
| [^31] | [Automated Arabic Employment Contract Compliance Review under the Saudi Labor Law: The AraEmpCont Dataset and a Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches](https://arxiv.org/abs/2612.14920) | 该论文推出了首个用于沙特劳动法下阿拉伯语雇佣合同条款级合规检查的公开数据集AraEmpCont，并系统比较了基线、微调、RAG与混合四种大语言模型方法的性能。 |
| [^32] | [UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces](https://arxiv.org/abs/2612.14917) | UNTRACE提出了一个可视化分析框架，通过采样、分段并对齐多条推理链，结合token熵与跨链语义散度刻画步骤级不确定性，并定义了七种可检测的不确定性动态模式，揭示了不确定性在大语言模型推理过程中的演变规律。 |
| [^33] | [Leaving a Trait With TraitMark: Semantic Post-Hoc Text Watermarking](https://arxiv.org/abs/2612.14891) | 本文提出了TraitMark，一种无需训练、鲁棒的语义事后文本水印方法，可为已有文本嵌入水印，兼具高检测率与高文本质量，并可通过理论支撑的零假设检验进行检测。 |
| [^34] | [Sparse Vocabulary-Grounded Representations for Lexical Semantics](https://arxiv.org/abs/2612.14889) | 该论文提出LexSPLADE，将上下文中的词表示为模型自身词汇表上的稀疏非负激活，使词汇语义判断具有可解释性，并在英语MCL-WiC基准上取得97.6的平均精度。 |
| [^35] | [Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model](https://arxiv.org/abs/2612.14880) | Alfa 1 是首个以西班牙语为主要语言、从零开始训练的、参数量低于十亿且具备现代架构与 Instruct 变体的西英双语通用语言模型，其全部设计决策与训练流程均有详细文档记录。 |
| [^36] | [What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection](https://arxiv.org/abs/2612.14875) | 提出内容-风格双视角框架（CSDF），联合利用“写了什么”的内容信息与“怎么写”的风格信息来检测机器修订文本，相比依赖似然或分布统计特征的现有方法，在跨领域、跨任务的分布偏移下具有更强的鲁棒性。 |
| [^37] | [Beyond the Cookie Theft: Topic Modelling for Stimulus-Agnostic CIU Derivation in Picture Description Tasks](https://arxiv.org/abs/2612.14867) | 该论文提出了一种刺激无关的方法，利用主题建模从规范性数据语料库中自动推导内容信息单元（CIU），摆脱了对“饼干失窃”图片及人工编制CIU列表的依赖，并验证了该方法在痴呆症检测中的诊断效果与向新刺激图的泛化能力。 |
| [^38] | [Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools](https://arxiv.org/abs/2612.14857) | 该论文提出了一种由NER和大语言模型信息抽取所增强的两阶段检索增强生成（RAG）流水线，能够自动从电子病历中提取相关信息并判定手术风险计算器的输入查询，从而替代低效昂贵的人工操作。 |
| [^39] | [Linguistic Competence as Knowledge of Paradigms: Pattern-Structured Evaluation of LLMs](https://arxiv.org/abs/2612.14835) | 该论文提出用基于范式的模式结构化任务取代传统的最小对立对二元判断来评估大语言模型的语言能力，证明这种方法能在模型准确率饱和时于88%的情况下区分模型，并通过错误特征剖面以更丰富细致的方式刻画模型间的差异。 |
| [^40] | [X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents](https://arxiv.org/abs/2612.14829) | X-Live提出了一种采用动作门控双分支架构的全双工语音智能体系统，能够在维持自然实时对话的同时并发执行长时间异步后台任务，并推出了首个覆盖此类异步工作流的流式语音基准AsyncVoiceBench。 |
| [^41] | [Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports](https://arxiv.org/abs/2612.14819) | 该论文提出一个流程，离线利用大语言模型从德国商法典生成646项披露义务核查清单并标注超过2万个报告要素数据，进而训练紧凑句子编码器在推理阶段无需任何LLM调用即可自动核查财务报告的披露合规性。 |
| [^42] | [The Shelf Life of LLM Findings](https://arxiv.org/abs/2612.14811) | 本研究对来自八家开发商的20个LLM模型的50项已发表实证发现进行了纵向重新评估，发现其中44%的结论已失效、34%已减弱，揭示了LLM实证研究结论会随模型快速迭代而过时的现象。 |
| [^43] | [Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification](https://arxiv.org/abs/2612.14731) | 该论文提出了一种利用LLM自身推理过程中的中间思维步骤（如思维链）来无监督、可扩展且可解释地自动验证LLM输出事实正确性的评估框架。 |
| [^44] | [Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model](https://arxiv.org/abs/2612.14712) | 本文提出直接混合优化（DMO），通过直接最小化循环语言模型隐式定义的有限混合分布的负对数似然来替代期望交叉熵目标，从而提升语言建模与下游任务性能，并实现更自适应的计算深度分配。 |
| [^45] | [Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion](https://arxiv.org/abs/2612.14710) | Vectaix C1是一系列0.75B至8.95B参数的开放权重中英双语化学推理模型，通过四阶段训练流水线（化学继续预训练、混合思维SFT、可验证GRPO与温度校准验证）实现了推理轨迹4.3-4.7倍的压缩和高精度校准验证能力。 |
| [^46] | [Scaling Trajectory Evolution for Long-Horizon Search Agents](https://arxiv.org/abs/2612.14636) | 提出G-RFT框架，通过跨轨迹信息图对齐语义等价事实，并利用优势加权动作熵选择关键延续点，复用已有轨迹的中间进展来高效规模化长程搜索智能体的训练轨迹生成。 |
| [^47] | [Multi-Granular Tree Memory: Preserving Temporal Locality for Long-Term Conversational Agents](https://arxiv.org/abs/2612.14626) | 提出多粒度树记忆（MGTM），通过保留对话事件的自然时间局部性，同时解决了长期记忆构建成本高与原子事实分散、难以准确重连这两大问题。 |
| [^48] | [Content-Stratified Evaluation of Adapted Neural-Codec TTS for Health Communication in Low Resource Languages](https://arxiv.org/abs/2612.14602) | 该研究通过大规模盲测评估了适配后的OuteTTS和Qwen3-TTS在四种尼日利亚低资源语言健康传播中的表现，揭示了两个系统在不同语言和内容类型上各自的具体优势与不足。 |
| [^49] | [Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation](https://arxiv.org/abs/2612.14597) | 本文提出一种RAG回归测试的精确请求复用方法，在更新后请求与先前完全一致时复用已有输出，可在确定性解码下精确等价于完整重跑，实验中节省了近半的生成调用且完整保留所有检测到的回归。 |
| [^50] | [ReDefiNER: Rule-Defined Named Entity Recognition](https://arxiv.org/abs/2612.14592) | ReDefiNER是一个0.8B参数的非生成式命名实体识别模型，可根据通俗英文编写的规则手册抽取并标注实体跨度，且规则手册可在推理时编辑而无需修改模型权重。 |
| [^51] | [Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement](https://arxiv.org/abs/2612.14564) | 提出残差思维注入（RTI）这一免训练方法，通过将软词元与硬词元嵌入之间的不确定性差分注入 Transformer 残差流，有效保留并利用模型的不确定性信号来增强大语言模型的推理能力。 |
| [^52] | [ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization](https://arxiv.org/abs/2612.14550) | 该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。 |
| [^53] | [AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages](https://arxiv.org/abs/2612.14539) | 本文发布了AfricanHealth Lingual，一个覆盖约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语四种语言、总计546.59小时20万条语音的孕产妇与儿童健康平行朗读语音语料库，通过医生临床审查和统一四阶段平台流程保障了数据质量。 |
| [^54] | [Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification](https://arxiv.org/abs/2612.14537) | 该论文提出了首个针对“引用真实但被误用”场景的引用支撑论断验证基准，系统对比了标准RAG与智能体RAG在多个数据集和LLM上的表现，发现智能体检索并非普遍优于标准RAG，且性能随任务复杂度显著下降。 |
| [^55] | [LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation](https://arxiv.org/abs/2612.14519) | LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。 |
| [^56] | [GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering](https://arxiv.org/abs/2612.14510) | 提出GazeMem，一种利用佩戴者视线来选择需要详细记录的物体，并在注视时刻前后跟踪收集互补视角以构建可检索物体记忆的方法，从而增强长时自我中心视频问答系统的能力。 |
| [^57] | [REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models](https://arxiv.org/abs/2612.14464) | REFILL 是一种无需训练的方法，通过视觉编码前的像素预剪枝和首次回答后的缓存补全，解决了多轮视觉-语言对话中 KV 缓存复用与信息灵活访问之间的矛盾，使后续问题能够基于同一图像选择不同的视觉 token 子集。 |
| [^58] | [FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL](https://arxiv.org/abs/2612.14463) | 本文提出FINCH 2.0——一个大规模对话式金融Text-to-SQL基准，首次将每轮“回答、请求澄清或拒绝”的决策与复合查询及对抗性变体相结合，并发现开源模型虽能可靠拒绝无法回答的问题，却很少主动请求澄清。 |
| [^59] | [CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation](https://arxiv.org/abs/2612.14442) | 该论文提出一种基于CTC对齐的词元到帧跨模态知识蒸馏框架，将文本词元与语音帧细粒度对齐，从而实现从文本编码器到语音编码器的细粒度语义知识迁移，提升端到端语音翻译效果。 |
| [^60] | [Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) | 该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。 |
| [^61] | [ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA](https://arxiv.org/abs/2612.14415) | ProofKV通过一次性构建可复用证据索引并组装完整证据链进行KV预填充，突破了传统逐token独立打分的局限，在相同token预算下于结构化证据问答任务上大幅超越现有压缩方法（最高提升19.33 F1）。 |
| [^62] | [Depiction Is Not Understanding: Diagnostic Evaluation of Idiom Image Generation with the IRIS Framework](https://arxiv.org/abs/2612.14410) | 该论文提出可解释评估框架IRIS和多语言习语图像数据集MIRAGE，通过将比喻证据与字面描绘分离，诊断文生图模型是否真正理解习语的比喻含义，而非仅仅描绘其字面内容。 |
| [^63] | [Can Language Models Learn When to Draw Scalar Implicatures?](https://arxiv.org/abs/2612.14399) | 该论文通过构建话语不变、仅改变说话者知识的对比数据集，发现平衡与反事实训练能让语言模型学会有选择性地进行标量含义推理，但这种选择性在面对访问线索变化时无法可靠泛化。 |
| [^64] | [AuthorityKV: Preventing Authority Reversals in KV-Cache Compression](https://arxiv.org/abs/2612.14376) | 论文揭示了 KV-Cache 压缩会导致模型放弃高权限指令而遵循低权限冲突指令的“权限反转”问题，并提出免训练的 AuthorityKV 规则，通过优先保留高权限片段、优先驱逐低权限片段来防止这一问题。 |
| [^65] | [Bridging the Gap between Theory of Mind and Action in LLMs](https://arxiv.org/abs/2612.14374) | 论文提出ToMA基准以揭示大语言模型中心理理论推断与行动选择之间的“知行差距”，并证明在行动选择中显式引入ToM信息的引导策略能有效缓解这一差距。 |
| [^66] | [Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects](https://arxiv.org/abs/2612.14333) | 该研究发现大语言模型中的情感激活引导可以跨语言迁移——语言间共享的情感几何结构使得非母语（如英语）的情感向量在孟加拉语、印地语、斯瓦希里语等低资源语言上也能达到甚至超过母语向量的引导效果，且不改变输出语言。 |
| [^67] | [Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets](https://arxiv.org/abs/2612.14317) | 该论文提出“可写性”这一新的评价指标，发现固定预算下语音生成器在语音LLM的音频编码器空间中最容易生成，语义S3标记次之，离散的编解码器标记最难生成，而离散性正是编解码器标记生成困难的主要根源。 |
| [^68] | [Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization](https://arxiv.org/abs/2612.14305) | 论文揭示了Transformer逐Token归一化因抹除幅度信息而使激活异常值无界增长、进而导致低比特量化崩溃的机理，证明该病态源于异常值的极端幅度而非注意力功能本身，并据此提出用“幅度预算”为幅度定价以取代抹除的通用归一化方案。 |
| [^69] | [Larynx segmentation in mid-sagittal speech production real-time MRI](https://arxiv.org/abs/2612.14291) | 本研究提出了基于Mask2Former的正中矢状面语音产生实时MRI喉部分割与分析流程，证明每位参与者33-79个标注即可达到足够的分割性能，并能有效捕捉包括音高控制与喉部收缩在内的喉部时空动态。 |
| [^70] | [Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models](https://arxiv.org/abs/2612.14284) | 该预注册研究表明，文档布局复杂度评分（如MSRI）并不能预测廉价文本抽取是否会造成内容损失，因此不适合作为在小型语言模型与更大模型之间进行路由的信号。 |
| [^71] | [AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference](https://arxiv.org/abs/2612.14279) | AtFree提出了一种无需目标模型注意力信号、隐藏状态或KV缓存内容的输入侧证据选择方法，在预填充之前移除低效用上下文，从而加速长上下文LLM推理。 |
| [^72] | [FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models](https://arxiv.org/abs/2612.14271) | 提出FreeGround多模态大语言模型，通过预测三维高斯混合密度，首次从多视角图像中统一实现自由空间、表面和物体的三维定位。 |
| [^73] | [Variance-Aware Sequence Policy Optimization](https://arxiv.org/abs/2612.14253) | 该论文提出VA-SPO动态强化学习框架，利用策略比率方差作为实时置信度监控器，以方差感知的非对称动态裁剪机制取代静态裁剪约束，解决了现有算法忽视任务难度差异的“静态困境”，从而在复杂任务上保留更多探索、在简单任务上抑制噪声更新。 |
| [^74] | [BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection](https://arxiv.org/abs/2612.14246) | 该论文发现GraphRAG检索中“获得检索相关性的图对象与最终暴露给大模型的文本可以不一致”这一结构性漏洞，并提出BadCarrier攻击，通过在同一文档中共置查询对齐的路由块和提示块，实现查询感知的黑盒文档注入式提示攻击。 |
| [^75] | [How Many Failures Make a Problem Hard? Sampling-Aware Filter-by-Failure Benchmark Construction](https://arxiv.org/abs/2612.14233) | 该论文提出“残余准确率”指标来量化失败过滤式基准构建的有效性，发现单次失败过滤远不足以筛出真正的难题，并证明n次失败后的残余准确率等于pass@k曲线的离散风险率，从而可用无偏pass@k估计之比或零膨胀Beta-binomial拟合来无公式地预测所需失败采样次数。 |
| [^76] | [From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models](https://arxiv.org/abs/2612.14222) | 该论文将掩码扩散语言模型的生成误差分解为预测误差与选择误差，并引入可观测的代理指标来解释调度器排名在不同配置下的不稳定性，从而实现代理引导的自适应测试时解码。 |
| [^77] | [What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video](https://arxiv.org/abs/2612.14144) | 该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。 |
| [^78] | [Preserving Task Principles in Recursive Self-Play](https://arxiv.org/abs/2612.14114) | 该论文针对递归自我博弈中语言模型“只提表现、丢原则”的原则遗忘问题，提出约束保真度概念与保留引导自我博弈框架，借助验证机制和动态参考任务库在提升任务表现的同时保持对任务原则的遵循。 |
| [^79] | [Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter](https://arxiv.org/abs/2612.14092) | 该论文提出“指令蒸馏”方法，让LLM仅从专家委员会的少量原始评审意见中自动提炼出隐含的评判标准与评分尺度，无需专家显式陈述，即可使LLM以与专家委员会高度一致的方式（榜单顶部一致性达0.92）对创业路演进行可扩展的初筛排序。 |
| [^80] | [KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression](https://arxiv.org/abs/2612.14019) | KVBytePack是一个零依赖的工具包，能够精确定位多轮提示中导致提示缓存静默失效的确切字节偏移，并自动应用确定性修复，将缓存命中率从0%恢复至75%以上。 |
| [^81] | [Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance](https://arxiv.org/abs/2612.14018) | 提出了catsort——一个可在CPU上部署的1.18亿参数多语言双编码器，利用中心化原型和枢纽度校正技术，无需重新训练即可将零售商商品目录一键映射到援助项目的商品类别，为现金和代金券援助提供了高效的多语言产品分类方案。 |
| [^82] | [Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?](https://arxiv.org/abs/2612.14010) | 该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。 |
| [^83] | [Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models](https://arxiv.org/abs/2612.13983) | 提出DCMD-Bridge方法，通过对每个冻结消费者进行端到端非线性蒸馏，将截断的串行RVQ解码编译为单帧静态CUDA图，在保持生成质量的同时将Qwen3-Omni语音模型推理加速最高2.8倍。 |
| [^84] | [Who Said That? Identity and Intent in Coding-Agent Handoffs](https://arxiv.org/abs/2612.13980) | 该论文通过逐条追踪 12 个 Claude Code 多智能体交接案例中消息从送达、解读到行动的完整过程，揭示了智能体间因身份混淆（如同名智能体）和意图误读而引发的一系列错误行为，指出编码智能体交接的关键时刻在于接收方如何解读消息并据此行动。 |
| [^85] | [High-Fertility Languages Reason in Compressed, Load-Bearing Chains](https://arxiv.org/abs/2612.13913) | 多语言推理模型在高分词膨胀率语言（如泰卢固语、泰语）中生成的推理轨迹远短于分词膨胀率所预示的长度，这是一种在保持同等准确率前提下的“压缩”现象，而非推理能力的缺陷。 |
| [^86] | [Who Killed the Refinement Model? Revisiting the Transformer-based Architecture for Sequence Labeling](https://arxiv.org/abs/2612.13892) | 该论文发现基于Transformer的迭代精炼架构存在“垂直曝光偏差”导致训练与测试不匹配，通过放松中间监督并使训练时的中间预测偏向合理错误加以解决，使模型在多种语言的序列标注任务中稳定超越单次推理基线。 |
| [^87] | [Reflections of Human Mathematical Cognition in NLP Corpora and Large Language Models](https://arxiv.org/abs/2612.13889) | 研究发现800GB的Pile语料库中数字与算术问题的频率呈幂函数分布且与人类认知一致，在该语料库上训练的Pythia-12B模型在数学任务上的表现和内部数字表征均映照了这一统计结构与人类数学认知模式，表明语言模型的数学能力源自对符号环境统计结构的经验习得。 |
| [^88] | [A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels](https://arxiv.org/abs/2612.13859) | 该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。 |
| [^89] | [The Kate Chopin experiment: comparing generative AI and human creative writing fictional narrative processes](https://arxiv.org/abs/2612.13802) | 该研究通过对比十位人类作家与四个大语言模型创作同一故事的叙事过程，揭示了人类与AI创意写作过程的根本差异，并指出大语言模型并不具备被错误赋予的拟人化语言能动性。 |
| [^90] | [Async Attention](https://arxiv.org/abs/2612.13771) | 提出异步注意力方法，将注意力输出的使用延迟到后续步骤以将其移出关键路径，在平均准确率仅下降0.3个百分点的前提下，于128k-10M上下文长度上实现数倍的注意力解码延迟降低，同时保持GPU显存占用恒定。 |
| [^91] | [SeaMem: Structured Evidence Access for Long-Term Agent Memory](https://arxiv.org/abs/2612.13756) | 提出SeaMem系统，将智能体长期记忆的任务重新定义为“证据访问”——通过将完整历史组织为作用域与所有者，并由规划器跨所有者跟踪线索，精准向模型送达问题所需的少量原始记录，从而弥补基于线索阅读的可见与不可见两类缺口。 |
| [^92] | [Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs](https://arxiv.org/abs/2612.13755) | Dial2Lang是一种无需参数更新的记忆驱动框架，通过将交互历史蒸馏为角色特定的语言洞察，使LLM智能体形成涌现语言，任务成功率至少提升16%，且语言迁移仅需从零学习所需token量的0.3%。 |
| [^93] | [Large language models' biased associations towards people with HIV](https://arxiv.org/abs/2612.13754) | 该研究借助UNAIDS调查问题与内隐联想测验范式的词语联想任务评估四个大语言模型，发现主流模型普遍将消极词语与HIV感染者相关联，揭示了大语言模型在健康应用场景中对HIV感染者存在显著的隐性偏见。 |
| [^94] | [FineSum: Compact LLM Adaptation for Enterprise Issue Summarization and KB Retrieval](https://arxiv.org/abs/2612.13750) | FineSum通过从70B教师模型蒸馏，训练出一个无需人工标注数据的8B紧凑模型，能够生成单句、无PII且精确保留错误代码的企业问题摘要，在保持教师模型事实性的同时大幅提升简洁性，并有效增强企业知识库检索效果。 |
| [^95] | [DBCooker: A Database Kernel-Specialized Coding Agent Harness](https://arxiv.org/abs/2612.13739) | DBCooker是一个专门面向数据库内核的编码智能体框架，通过内核依赖检查器和交互式合成规划器等核心功能，解决了通用LLM编码智能体难以应对庞大且高度耦合的数据库内核代码库、无法高效合成内置函数的问题。 |
| [^96] | [EdgeEnergyBench Technical Report: Power-Trace Alignment and Energy-Efficiency Analysis for Heterogeneous Mobile SoCs](https://arxiv.org/abs/2612.13725) | 该论文提出了可解释的端侧 AI 能耗基准 EdgeEnergyBench 与配套测量工具 EEProfiler，通过外部功耗轨迹对齐和加速器侧 PMC/内核数据采集，在异构移动 SoC 上实现跨“框架-后端-设备”部署的标准化能耗比较与底层诊断。 |
| [^97] | [nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction](https://arxiv.org/abs/2612.13471) | 该论文提出了nanoMaternalPFN轻量级表格基础模型家族（最小仅357K参数），在仅有16-64条标注记录的孕产妇和围产期健康预测任务上，以远小于TabPFN v2的模型规模取得了几乎相同的AUROC性能，非常适合低资源医疗环境部署。 |
| [^98] | [OpticsLab: Can LLM Agents Run Laboratory Experiments?](https://arxiv.org/abs/2612.13082) | 该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。 |
| [^99] | [Do Empathy Rewards Reflect Real Users?](https://arxiv.org/abs/2612.12758) | 该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。 |
| [^100] | [MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding](https://arxiv.org/abs/2612.11687) | MedNav通过将大语言模型的推理锚定在由编码指南构建的可执行知识图谱上，并配合确定性规则执行器和人机交互问答机制，实现了可追溯、可审查的手术操作自动编码。 |
| [^101] | [VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments](https://arxiv.org/abs/2612.11416) | VLX-Decide 是一种能在单次前向传播中直接从候选方案中完成决策的“系统一”多模态模型，其核心创新是结合答案代码预测与可学习门控的读出混合机制，并通过递归自我改进训练，显著提升了多候选场景下的决策准确率。 |
| [^102] | [OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech](https://arxiv.org/abs/2612.11176) | OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。 |
| [^103] | [Cross-model Refusal Transfer](https://arxiv.org/abs/2612.11053) | CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。 |
| [^104] | [Beyond Surface Fairness: A Bidirectional, Attribute-Level Diagnostic Framework for Measuring Implicit Bias in Generative LLMs](https://arxiv.org/abs/2612.10697) | 本文提出基于刻板印象命中率（SHR）和公平分数（FS）的属性级双向诊断框架，发现生成式大语言模型的隐性偏见是双向的——模型会强化刻板印象而去偏可能引发过度纠正，且总体性能提升并不代表属性级偏见的减少。 |
| [^105] | [Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers](https://arxiv.org/abs/2612.10488) | 蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。 |
| [^106] | [Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories](https://arxiv.org/abs/2612.10386) | 提出ContraDetect，通过对比提示词揭示机器与人类文本的似然分离度在序列后段更为显著，并利用归一化线性递增的位置权重强调后期证据，实现无需分类器头且可微的机器生成文本检测。 |
| [^107] | [TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models](https://arxiv.org/abs/2612.09098) | 本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。 |
| [^108] | [Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits](https://arxiv.org/abs/2612.07676) | 该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。 |
| [^109] | [Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts](https://arxiv.org/abs/2612.07555) | 该论文将多轮LLM对话中“单条提示看似无害、但整段序列会泄露固定秘密”的问题形式化为固定秘密的序列混淆隐私博弈，并提出了能够约束整个会话级隐私泄露的机制。 |
| [^110] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^111] | [Emergent Symbols or Reasoning Shortcuts?](https://arxiv.org/abs/2612.06114) | 该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。 |
| [^112] | [Resume optimization with large language models disrupts candidate rankings in recruitment](https://arxiv.org/abs/2612.05930) | 该研究首次揭示了求职者用大语言模型批量改写简历会虚高简历与职位的匹配度、使竞争简历趋同，从而扰乱基于算法筛选的候选人排名。 |
| [^113] | [Effective Dimension of Natural Language Representations](https://arxiv.org/abs/2612.05597) | 该论文受随机语言模型启发，提出了一种基于嵌入的概率上下文无关文法方法，通过观测量的饱和尺度来识别词嵌入空间的有效维度。 |
| [^114] | [Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling](https://arxiv.org/abs/2612.05460) | 提出 LaLanD 模型，将吸收掩码扩散与双向 RWKV-7 线性注意力循环相结合，以线性成本实现长上下文语言建模，并在相同训练词元预算下取得优于全注意力扩散模型 MDLM 和 DiffuMamba 的困惑度表现。 |
| [^115] | [Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge](https://arxiv.org/abs/2612.03541) | 提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。 |
| [^116] | [Freehand: The Bitter Lesson Comes to Agent Harnesses](https://arxiv.org/abs/2612.02442) | Freehand提出一种极简“放手”式智能体框架，只给模型一个shell、专属记忆和用量计量器，让模型自主决定其余一切，从而在五个领域的11项设置中全面超越各模型自带的框架，并同时实现更好、更省、更快。 |
| [^117] | [StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models](https://arxiv.org/abs/2611.40377) | StepJEPA提出了一种新的潜在推理范式，将逻辑步骤编码为潜在表示块，通过JEPA过渡损失在表示空间中直接预测下一步逻辑状态，实现了单阶段监督的步骤级推理，减少了逐token生成的噪声并可根据难度自适应调整推理深度。 |
| [^118] | [Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance](https://arxiv.org/abs/2611.38421) | 该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。 |
| [^119] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^120] | [Chorus: Shared N-gram Embeddings with Layer-wise Adaptation](https://arxiv.org/abs/2611.23386) | Chorus提出让整个网络共享一组n-gram嵌入表，每层通过基于自身隐藏状态计算的缩放因子和独立投影层以各自的方式读取共享表，从而以比现有方法小87%的表实现相当的质量。 |
| [^121] | [SimAI: Mechanistic User Simulation through Psychological Network Models](https://arxiv.org/abs/2611.21808) | SimAI是一个基于心理网络模型的机制性用户模拟框架，通过图重构目标建模心理因素间的相互作用，并借助PSYCHE数据集实现了比现有患者模拟器更高的多样性和档案一致性。 |
| [^122] | [Data Attribution Should Steer Pretraining](https://arxiv.org/abs/2611.19698) | 本文提出训练数据归因不应只服务于单次训练的文档排序，而应通过发现可在跨语料库、跨检查点检验的可复用数据属性（筛选标准）来持续引导预训练数据筛选，并为此设计了带证据规范（针对五类论断）的闭环流程。 |
| [^123] | [Window-Aware Scheduling for Health Messaging under Platform Delivery Constraints: Evidence from an AI-Powered WhatsApp Maternal and Infant Health Chatbot in Nigeria](https://arxiv.org/abs/2611.02834) | 该研究首次量化了WhatsApp 24小时客户服务窗口对健康聊天机器人消息送达造成的损失，并将窗口感知调度形式化为决策问题，发现将关键医疗咨询服务以预批准模板发送可将送达率从几乎为零提升至约81.5%–86.8%。 |
| [^124] | [T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding](https://arxiv.org/abs/2610.34103) | 提出T2D框架，将草稿模型设计表述为优化问题，通过延迟感知的结构化剪枝和知识蒸馏直接从目标模型构建草稿模型，实现推理延迟与分布对齐的联合优化，从而提升投机解码效率。 |
| [^125] | [One Teacher, Many Views: Reducing Reference Sensitivity in On-Policy Self-Distillation](https://arxiv.org/abs/2610.30880) | 本文发现在线策略自蒸馏中单一完整参考条件会导致教师分布对参考的选择高度敏感（参考诱导的目标不稳定性），并提出蒙特卡洛特权蒸馏方法，通过利用参考的多个视角来降低这种参考敏感性。 |
| [^126] | [When Multiple Choices Are Correct: Asymmetric Probability Allocation in Jev and Other Decision Models](https://arxiv.org/abs/2610.29217) | 该论文通过在三个数据集上评估三个决策模型，首次系统揭示了多正确答案场景下概率分配的不对称性问题——即使模型排序完全正确，仍有28%至50%的案例中至少一个正确选择的概率低于均匀概率1/n，且给相同选项分配的概率差距高达17至79个百分点。 |
| [^127] | [Scaling Agentic Data for Long-Horizon Terminal Intelligence](https://arxiv.org/abs/2610.13166) | 提出 TerminalHorizon，一个面向长程终端智能体的全自动化数据合成引擎，通过避免环境合成预先完成关键工作，生成能真正激发智能体探索、实施与验证能力的高质量长程训练数据。 |
| [^128] | [Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents](https://arxiv.org/abs/2610.04409) | 该论文揭示了一种被单一配置评估掩盖的“幻觉逃逸”失效模式——现有缓解方法在调优配置上减少幻觉却在其他配置上加剧幻觉，并提出推理时方法EscapeGuard，通过冲突感知门控与配置增强注意力在缓解工具幻觉的同时防止幻觉逃逸。 |
| [^129] | [GlitchPatch: Repairing Glitch Tokens in Frozen Language Models via Local Retokenization](https://arxiv.org/abs/2610.04399) | GlitchPatch提出了一种基于局部重新分词的修复框架，无需访问模型内部即可在冻结的大语言模型外部通过优化输入分词来修复故障词元，并揭示了BPE合并规则删除中修复率与对正常词元附带损害之间的权衡规律。 |
| [^130] | [Seeing the Facts Is Not Enough: Repairing Upstream Faults in Staged LLM Agent Pipelines](https://arxiv.org/abs/2609.32802) | 该研究发现，在分阶段LLM智能体流水线中，尽管上游故障消息里的事实数据大多得以保留，仅让后续智能体看到完整历史消息并不足以修复错误，而将原始问题重新提供给后续智能体（重新锚定）才能有效消除上游故障的影响。 |
| [^131] | [Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths](https://arxiv.org/abs/2609.32530) | 提出ActFlow方法，无需微调即可仅凭k个正确标签制造出用于引导沙袋模型的激活，并通过证明残差流到logit映射的浸没性质保证最小范数流的唯一性。 |
| [^132] | [Design of the IBM Granite 5.0 TurboCTC ASR Model](https://arxiv.org/abs/2609.20104) | Granite 5.0 Turbo CTC 是一个仅用公开数据训练的 4.7 亿参数语音识别模型，通过金字塔下采样、分块自注意力、Muon 优化器和推理优化等技术，在 Open ASR 排行榜上达到速度-精度 Pareto 前沿，速度比最快的竞争对手还快一倍。 |
| [^133] | [Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation](https://arxiv.org/abs/2608.20569) | 该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。 |
| [^134] | [ConRub-Med: Reinforcement Learning with Consensus Rubrics for Open-Ended Medical Question Answering](https://arxiv.org/abs/2608.10996) | 该论文提出ConRub-Med方法，通过三个异构语言模型独立生成评估标准并经共识审查筛选，结合三态评分（区分正确覆盖、信息缺失与错误声明）构建可扩展的共识量规，为开放式医学问答的强化学习提供低成本且具临床依据的奖励信号。 |
| [^135] | [OpenVisTool: An Open Recipe for Synthesizing Instructive Visual Tool-Use Trajectories](https://arxiv.org/abs/2608.08557) | OpenVisTool提出仅保留答案正确且工具观察对答案有因果贡献的轨迹，为多模态智能体的视觉工具学习合成真正有指导性的训练数据。 |
| [^136] | [Language Models Generalize to Human-like Word Order Preferences](https://arxiv.org/abs/2608.05028) | 研究发现，语言模型在训练中从未接触过多修饰语名词短语的情况下，仍能泛化出与人类学习者一致的辖域同构语序偏好。 |
| [^137] | [The Personalization Mirage: How LLMs Fabricate User Profiles, and Why Self-Monitoring Misleads](https://arxiv.org/abs/2608.04570) | 该论文提出PMOI Bench基准，首次系统量化了个性化大语言模型的“过度推断”现象——模型平均41.6%的用户画像陈述缺乏证据支持，且模型自我报告的过度推断程度与外部评估呈负相关，证明自我监控机制会产生误导。 |
| [^138] | [Don't Let Me Ask for It: LLMs Show Deficiencies in Active Multi-Turn Information Acquisition for Abductive Inference](https://arxiv.org/abs/2608.03388) | 本文提出“外星人绑架游戏”交互式探针，发现大语言模型在需要主动多轮获取信息的溯因推理任务中表现不佳，预先一次性提供证据的成功率显著高于分轮提供，部分模型要么过早下结论、要么耗尽轮次仍无法收敛。 |
| [^139] | [CRISP: Critical Step Perception for Training Efficient Deep Search Agents](https://arxiv.org/abs/2608.01867) | CRISP通过关键步骤感知区分必要证据收集与冗余工具交互，并据此设计训练奖励，在保留关键步骤的同时剪除冗余步骤，从而训练出更高效的深度搜索智能体。 |
| [^140] | [Language Equality has a Price: A Systematic Investigation of Multi-turn LLM Performance for EU-24+](https://arxiv.org/abs/2608.01395) | 该研究通过30种语言的多轮自我对弈对话游戏系统评估发现，没有开源LLM能很好地覆盖欧盟24种官方语言，商业系统即使在小语种（公开网络文本少四个数量级）中仍保持领先，证明语言平等可以实现，但无法仅依靠公开爬取的数据达成。 |
| [^141] | [From Solvers to Research: Large Language Model-Driven Formal Mathematics at the Research Frontier](https://arxiv.org/abs/2607.07779) | 本综述系统梳理了LLM驱动的形式化数学进展（涵盖训练策略、推理时搜索与智能体工作流三大方向），并强调从求解明确定义的问题迈向真正的数学研究，关键在于形式化证明之外还需捕捉问题的本意并融入专家判断。 |
| [^142] | [Anchor Where the Student Goes: Teacher-Regularized RL for English-Evidence Cross-Lingual RAG](https://arxiv.org/abs/2607.02966) | TR-RAG通过冻结教师模型在学生访问的前缀上提供密集的反向KL锚定，结合跨语言任务奖励进行强化学习，有效解决英文证据跨语言RAG中的语言漂移和证据误用问题，甚至能让小模型在BioASQ上超越70B教师。 |
| [^143] | [Efficient Multilingual Reasoning Transfer via Progressive Code-Switching](https://arxiv.org/abs/2607.00485) | 该论文提出了无需评判模型、仅需轻量级离线翻译的渐进式语码转换框架（PCS），通过语码转换推理轨迹的冷启动监督微调与自适应步级语言一致性课程的强化学习，使大型推理模型高效地将英语推理能力迁移至其他语言并保持语言一致性。 |
| [^144] | [Cartridges at Scale: Training Modular KV Caches over Large Document Collections](https://arxiv.org/abs/2606.04557) | 提出CAS训练框架，通过动态干扰项混合和内存高效的预算管理器实现可组合的多弹夹KV缓存训练，可扩展至超过百万token的文档集合，并比单体弹夹提升10-31个百分点。 |
| [^145] | [Implicit Hierarchical GRPO: Decoupling Tool Invocation from Execution for Tool-Integrated Mathematical Reasoning](https://arxiv.org/abs/2605.18500) | 该论文首次提出并形式化了将工具调用与执行解耦的问题，通过带有显式控制的延迟执行和分层控制框架，提出了IH-GRPO算法，使隐式分层策略在单次logit空间更新下即可实现与显式分层策略等效的行为，从而显著提升大语言模型工具集成的数学推理能力。 |
| [^146] | [Benchmarked Yet Not Measured -- Generative AI Should be Evaluated Against Real-World Utility](https://arxiv.org/abs/2605.06856) | 该论文通过28个部署案例指出基准测试成绩不能等同于现实世界效用，并识别出代理替代、时间性失效和分布性掩盖三种失效模式，提出以利益相关者为中心的效用评估框架（SCU-Eval），主张直接衡量生成式AI对特定利益相关者的真实影响。 |
| [^147] | [Targeted Linguistic Analysis of Sign Language Models with Minimal Translation Pairs](https://arxiv.org/abs/2604.27232) | 本文提出了美国手语最小翻译对基准数据集ASL-MTP，用于针对性分析手语模型捕捉手语语言现象及利用多发音器官线索的能力。 |
| [^148] | [Reducing Text Bias in Synthetically Generated MCQAs for VLMs in Autonomous Driving](https://arxiv.org/abs/2602.17677) | 该研究揭示了自动驾驶MCQA基准中存在严重的文本偏差（模型不看图像盲答也能远超随机水平，微调后更甚），并提出一种简单有效的干扰项选择方法来去除隐藏文本线索，使评测真实反映视觉语言模型的感知理解能力。 |
| [^149] | [SPES: Memory-Efficient Decentralized Pretraining of Mixture-of-Experts Language Models](https://arxiv.org/abs/2602.11543) | SPES框架让每个节点仅训练一部分专家并定期与其他节点同步，同时结合专家合并预热策略，实现了专家混合语言模型的内存高效去中心化预训练。 |
| [^150] | [Stop Rewarding Hallucinated Steps: Faithfulness-Aware Step-Level Reinforcement Learning for Small Reasoning Models](https://arxiv.org/abs/2602.05897) | 该论文提出FaithRL，通过过程奖励模型提供的显式忠实性奖励和截断重采样策略，在步骤级别抑制小型推理模型中间推理过程中的忠实性幻觉。 |
| [^151] | [Correct, Concise and Complete: Multi-stage Training for Adaptive Reasoning](https://arxiv.org/abs/2601.02972) | 该论文提出一种将监督微调与带自适应长度惩罚的强化学习相结合的多阶段训练方法，通过惩罚第一个正确答案之后产生的冗余token，有效缓解大模型“过度思考”问题，在保持准确率的同时显著缩短推理响应长度。 |
| [^152] | [FortisAVQA and MAVEN: a Benchmark Dataset and Debiasing Framework for Robust Multimodal Reasoning](https://arxiv.org/abs/2504.00487) | 该论文提出了FortisAVQA基准数据集，通过对测试问题改写和引入分布偏移来精细化评估音视频问答的鲁棒性，并设计了采用多方面循环协同去偏策略的MAVEN网络来提升模型鲁棒性。 |
| [^153] | [Speech-FT: Merging Pre-trained And Fine-Tuned Speech Representation Models For Cross-Task Generalization](https://arxiv.org/abs/2502.12672) | 该论文提出 Speech-FT 两阶段微调框架，先进行减少表征漂移的微调，再与预训练模型进行权重空间插值合并，从而在提升特定任务性能的同时保留语音表征模型的跨任务泛化能力。 |
| [^154] | [Neural Automated Writing Evaluation with Corrective Feedback](https://arxiv.org/abs/2402.17613) | 本文提出了一个集成系统，用于具有纠正反馈的自动写作评估，旨在填补第二语言学习者AWE和GEC结果之间的差距。 |
| [^155] | [AFSPP: Agent Framework for Shaping Preference and Personality with Large Language Models.](http://arxiv.org/abs/2401.02870) | 提出了一个用于塑造偏好和个性的代理框架（AFSPP），可以探索社交网络和主观意识对基于大语言模型的代理的偏好和个性形成的影响，并成功复制了几个人类个性实验的关键发现。 |

# 详细

[^1]: 让我们一步步失败：用可靠的“更差教师”实现更好的对比蒸馏

    Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers

    [https://arxiv.org/abs/2612.15491](https://arxiv.org/abs/2612.15491)

    该论文提出一种新型对比蒸馏方法：通过自然语言描述将强教师模型负向引导为“更差的教师”并与原教师形成对比来训练学生策略，从而无需任务特定的强化学习训练，并在数学推理任务上显著提升了训练效果。

    

    对比蒸馏通过使用由两个教师策略之间的对数概率差距所定义的奖励来训练学生策略，最近作为在线策略蒸馏的一种替代方案而受到关注。然而，先前的方法通常将一个任务特定的、经过强化学习训练的教师与基础策略进行对比，这限制了对更大教师模型和更广泛任务领域的可扩展性。我们转而提出将一个强教师与其自身被负向引导的版本进行对比，即通过一段鼓励不良行为的自然语言描述来实现引导。这种方法消除了对任务特定强化学习训练的需求，同时提供了一种简单且可解释的对比奖励控制方式。在数学推理任务上，我们证明将负向教师引导向错误或不严谨的推理能够显著提高奖励的训练效果，而使用特权信息或行为描述进行的正向引导则产生较……（摘要原文在此处截断）

    arXiv:2612.15491v1 Announce Type: cross  Abstract: Contrastive Distillation, which trains a student policy using a reward defined by the log-probability gap between two teacher policies, has recently gained attention as an alternative to On-Policy Distillation. However, prior approaches typically contrast a task-specific, RL-trained teacher with a base policy, limiting scalability to larger teacher models and broader task domains. We instead propose to contrast a strong teacher with a negatively steered version of itself, using a natural-language description encouraging undesirable behaviors. This removes the need for task-specific RL training while providing a simple and interpretable way to control contrastive rewards. On mathematical reasoning tasks, we show that steering the negative teacher toward incorrect or non-rigorous reasoning substantially improves the reward's training effectiveness, whereas positive steering using privileged information or behavioral descriptions yields o
    
[^2]: 通过研读人工智能研究论文来训练大语言模型指导科学研究

    Training LLMs to Guide Research by Studying AI Research Papers

    [https://arxiv.org/abs/2612.15445](https://arxiv.org/abs/2612.15445)

    提出PESTO方法，将AI研究论文分解为相互关联的研究决策（识别文献空白、提出方法、设计实验、解释结果）并转化为带准则级评分奖励的短周期代理任务，从而以较低成本可靠地训练大语言模型提供研究指导。

    

    训练语言模型在开放式研究问题上取得进展十分困难，因为有用的反馈难以可靠地归因于具体的研究决策，例如提出想法、开发方法或设计实验。直接为此类中间决策设定奖励还可能过于死板，限制了什么才算是有希望取得进展的策略。而在人工智能研究领域，即使只是获取足够可靠、无噪声的反馈也成本高昂。我们提出了PESTO，即“论文提取的代理任务优化”，这是一种通过从科学论文中学习聚焦的研究任务来提升模型提供研究指导能力的方法。我们将论文分解为相互关联的决策，例如识别文献空白、提出方法、设计实验和解释结果，并将其转化为带有准则级评分标准奖励的短周期问题。（摘要在此处被截断）

    arXiv:2612.15445v1 Announce Type: new  Abstract: Training language models to make progress on open-ended research problems is difficult because useful feedback is hard to predictably attribute to individual research decisions, such as proposing an idea, developing a method, or designing an experiment. Directly specifying rewards for such intermediate decisions can also become overly prescriptive, narrowing what counts as a promising strategy to make progress. In AI research, even obtaining sufficient reliable, not noisy feedback is quite expensive. We introduce PESTO, or "Paper-Extracted Surrogate Task Optimization", an approach for improving a model's ability to provide research guidance by learning from focused research tasks from scientific papers. We decompose papers into connected decisions such as identifying literature gaps, proposing methods, designing experiments, and interpreting results, and turn them into shorter-horizon problems with criterion-level rubric rewards. Applyin
    
[^3]: 语言模型能否在测试时仅从失败中学习？

    Can Language Models Learn from Failures Alone at Test Time?

    [https://arxiv.org/abs/2612.15433](https://arxiv.org/abs/2612.15433)

    本文提出受控重分布方法，使语言模型能够在测试时仅利用失败信号（无需细粒度奖励反馈）进行训练，通过受控重塑token级预测分布，在数学、代码和游戏任务中显著提升可解性与样本效率。

    

    测试时训练——即语言模型在推理过程中进行参数更新——已成为使语言模型适应具体问题的一种有前景的方法。先前针对特定问题的TTT工作通常在爬山法设置下进行，即候选解决方案可以通过细粒度的标量奖励进行评估。本文提出这样一个问题：当仅从失败中学习、没有这种细粒度反馈时，测试时训练能走多远？我们将一系列现有的优化方法适配到这一场景，并提出受控重分布方法，该方法将仅基于失败的TTT视为对模型token级预测分布的受控重塑。在倒计时游戏、数学和代码任务中，CoRed同时提升了可解性和样本效率。在具有挑战性的数学问题上，CoRed使Qwen3-4B-Instruct能够在4,096次尝试中解决比冻结的基础模型更多的问题，同时大幅降低了（原文在此处截断）

    arXiv:2612.15433v1 Announce Type: cross  Abstract: Test-time training (TTT), where language models (LMs) undergo parameter updates during inference, has emerged as a promising approach for adapting LMs to individual problems. Prior work on problem-specific TTT often operates in hill-climbing settings, where candidate solutions can be evaluated with a fine-grained scalar reward. This paper asks: how far can test-time training go when learning only from failures, without such fine-grained feedback? We adapt a range of existing optimization methods to this regime and propose Controlled Redistribution (CoRed), which treats failure-only TTT as controlled reshaping of the model's token-level predictive distribution. Across countdown games, math, and code tasks, CoRed improves both solvability and sample efficiency. On challenging math problems, CoRed enables Qwen3-4B-Instruct to solve more than as many problems as the frozen base model within 4,096 attempts, while substantially reducing the 
    
[^4]: 当英语只有一个“你”：文字系统与大语言模型生成中的社会语域

    When English Says Only "You": Script and Social Register in LLM Generation

    [https://arxiv.org/abs/2612.15419](https://arxiv.org/abs/2612.15419)

    该预注册研究发现，要求拉丁字母转写会使大语言模型在翻译英语“you”时更倾向于选择亲近（非正式）的称谓语域，但这一效应完全依赖LLM评判者的判断，且在不同语言和模型之间存在差异。

    

    arXiv:2612.15419v1 公告类型：cross 摘要：要求以拉丁字母转写是否会改变大语言模型在翻译英语“you”时所选择的称谓语域？我们在七种语言上测试了来自五家厂商的八个模型，涵盖三种社会情境下的242个消息框架。在所测试的提示下，评判者在所有语言中都将转写输出标注为更亲近的称谓；该指令中的“朋友”暗示可能有所贡献。由评判者推导出的敏感度在泰卢固语或卡纳达语中未检测到明显下降（泰卢固语为探索性分析），而在印地语中，在两个大语言模型评判者下敏感度均上升。基于转写使用量预测的排序仅在主评判者下出现反转。乌尔都语的变化与印地语相似；俄语失去敏感度，主要由一两个模型导致。孟加拉语和日语的估计结果取决于评判者的编码方式。假设已预注册；分析偏差均已披露。所有效应均由评判者推导得出。评审后的部分人工分析不能替代已提交的结果：泰卢固语的一致性低于注册阈值，汇总……（原文在此处截断）

    arXiv:2612.15419v1 Announce Type: cross  Abstract: Does requesting Latin-script romanization change the address register an LLM chooses when translating English "you"? We test eight models from five vendors on seven languages, with 242 message frames in three social contexts. Under the tested prompts, judges label romanized output as more familiar in every language; the instruction's friend cue may contribute. Judge-derived sensitivity does not detectably decrease in Telugu or Kannada (Telugu is exploratory), and increases in Hindi under both LLM judges. The predicted ordering by romanized volume reverses under the primary judge only. Urdu moves like Hindi; Russian loses sensitivity, mostly through one or two models. Bengali and Japanese estimates depend on judge coding. Hypotheses were preregistered; analysis deviations are disclosed. All effects are judge-derived. Partial post-review human analyses do not replace submitted results: Telugu agreement is below the registered gate, poole
    
[^5]: MAPP：通过表示对齐与性能差距探测实现跨语言迁移

    MAPP: Cross-Lingual Transfer through Representation Alignment with Performance-Gap Probing

    [https://arxiv.org/abs/2612.15402](https://arxiv.org/abs/2612.15402)

    本文提出MAPP方法，将跨语言表示差异分解为语言成分与性能成分，仅沿性能成分进行表示对齐，从而在保留语言身份的同时更有效地提升大语言模型在低资源语言上的性能。

    

    跨语言表示对齐旨在通过让语义等价的输入在不同语言中以相似的方式编码，从而提升大语言模型（LLM）在低资源语言上的性能。这一方法的动机在于观察到：相对英语的性能差距与中间层表示的差异之间存在相关性。常见的对齐目标（如基于距离的损失和对比损失）会奖励平行句表示之间的完全匹配，而未能显式地将与任务相关的差异与语言身份区分开来。在一项受控的引导（steering）实验中，我们将跨语言表示差异分解为语言成分和性能成分，发现沿着完整的表示差异进行引导不仅会侵蚀输出语言的特性，而且相比沿着估计出的性能成分进行引导，所带来的性能提升更小。在实际应用中，获得这样的……

    arXiv:2612.15402v1 Announce Type: new  Abstract: Cross-lingual representation alignment aims to improve large language model (LLM) performance in low-resource languages by encoding semantically equivalent inputs similarly across languages. This approach is motivated by the observed correlation between performance gaps relative to English and differences in middle-layer representations. Common alignment objectives, such as distance-based and contrastive losses, reward complete match between the representations of parallel sentences without explicitly distinguishing task-relevant differences from language identity. In a controlled steering experiment where we decompose cross-lingual representation differences into language and performance components, we find that steering along the full representation difference not only erodes output-language identity, but also yields smaller performance gains compared to steering along the estimated performance component. In practice, obtaining such a 
    
[^6]: 学会分享，而非推理：递归集体智能教会了LLM智能体群体什么

    Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups

    [https://arxiv.org/abs/2612.15369](https://arxiv.org/abs/2612.15369)

    该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。

    

    递归集体智能（RCI）是递归自我改进的集体对应形式：一组大语言模型（LLM）智能体在自身经过验证的讨论上进行训练，一代接一代，其在具有分布式信息的任务上的准确率在无需答案标签的情况下得以提升。我们追问这样的多智能体系统究竟学到了什么。我们在一块消费级GPU上使用4B模型和低秩适配器重建了He等人（2026）的RCI链条，在两个独立谱系中运行了四代，并将群体准确率表示为智能体可用私有事实数量的函数之和。可用事实的分布衡量分享能力，给定事实数量下的准确率衡量推理能力，7,326次运行使我们能够同时测量两者。(1) 分享能力在每一代都有提升：声明所有私有事实的运行比例从0上升到约0.86，而准确率在一代之后达到0.80，在接下来的三代中仅提升0.03。(2)

    arXiv:2612.15369v1 Announce Type: cross  Abstract: Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2)
    
[^7]: HyperLean：学习从多语料库Lean 4证明超图中进行提取与组合

    HyperLean: Learning to Extract and Compose from Multi-Corpus Lean 4 Proof Hypergraphs

    [https://arxiv.org/abs/2612.15368](https://arxiv.org/abs/2612.15368)

    HyperLean构建了一个统一的多语料库Lean 4证明超图、分层数据集索引和超图引导的训练框架，通过严格的防泄漏数据划分和拓扑依赖锥微调方法，为研究级神经定理证明提供了大规模高质量资源。

    

    来自Google DeepMind、OpenAI、Anthropic和Teorth新开源的研究级Lean 4形式化项目，将神经定理证明推向了超越自包含竞赛问题的领域，然而原始代码库仍然缺乏分层结构、部分被未完成的证明所污染，并被扁平化为孤立的文件。我们提出HyperLean，这是一个统一的多语料库Lean 4与-或（AND-OR）证明超图、分层数据集索引以及超图引导的训练框架，涵盖72个代码库构建（包含1724万个声明和1.643亿条证明-前提记录）。我们构建了冻结的整篇论文级别的数据划分（训练集、验证集、测试集以及实时审计的开放猜想集），包含完整的来源信息、领域、跳数深度、难度以及统一的sorry/公理污染标签，同时发布了严格无泄漏的训练图和完整的研究图。基于此超图，我们在四阶段规范化Lean 4内核和声明式验证机制下，研究了在Qwen3-8B模型上进行的受控拓扑依赖锥监督微调（摘要在此处截断）

    arXiv:2612.15368v1 Announce Type: new  Abstract: Newly open-sourced research-level Lean 4 formalizations from Google DeepMind, OpenAI, Anthropic, and Teorth move neural theorem proving beyond self-contained competition problems, yet raw repositories remain unstratified, partially tainted by unfinished proofs, and flattened into isolated files. We introduce HyperLean, a unified multi-corpus Lean 4 AND-OR proof hypergraph, stratified dataset index, and hypergraph-guided training framework spanning 72 repository builds (17.24M declarations and 164.3M proof-premise records). We construct frozen whole-paper splits (train, val, test, and live-audited open_conjectures) with full provenance, domain, hop-depth, difficulty, and uniform sorry/axiom taint tags, releasing both a strictly leak-free training graph and a complete research graph. Over this hypergraph, we study controlled topological dependency-cone supervised fine-tuning on Qwen3-8B under a four-stage canonical Lean 4 kernel and declar
    
[^8]: 重新思考视觉语言模型权重剪枝的校准：源选择、数据流设计与模块特异性敏感性

    Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity

    [https://arxiv.org/abs/2612.15336](https://arxiv.org/abs/2612.15336)

    该论文首次系统研究了视觉语言模型权重剪枝中校准数据“选什么”与“怎么用”这一被忽视的设计空间，发现任务匹配并不能作为可靠的校准数据源选择标准，并揭示了数据流设计与模块特异性敏感性对剪枝效果的关键影响。

    

    权重剪枝为在资源受限条件下部署视觉语言模型（VLM）提供了一种有效手段。然而，现有方法通常依赖固定的校准数据集以及跨异构模块共享的多模态前向数据流，使得校准数据的优化潜力在很大程度上未被探索。在这项工作中，我们首次对这一被忽视的设计空间进行了系统性研究，并探讨了两个基本问题：应当使用什么样的校准数据，以及如何在异构的VLM模块间使用这些数据？具体而言，我们在五个VLM骨干网络（涵盖冻结语言模型与多模态适配语言模型）、多个代表性剪枝方法家族以及四个评估基准上，确立了三项关键发现。第一，任务匹配是一种不可靠的校准数据源选择启发式方法，输入表示与评估数据的接近程度并不能预测剪枝后的激活保真度。第二，联合式与分解式……（原文摘要在此处截断，后续内容缺失）

    arXiv:2612.15336v1 Announce Type: cross  Abstract: Weight pruning provides an effective means of deploying vision-language models (VLMs) under resource constraints. However, existing methods typically rely on a fixed calibration dataset and a shared multimodal forward stream across heterogeneous modules, leaving the optimization potential of calibration data largely unexplored. In this work, we present the first systematic study of this overlooked design space and explore two fundamental questions: what calibration data should be used, and how should it be used across heterogeneous VLM modules? Specifically, across five VLM backbones spanning frozen and multimodally adapted language models, representative pruning families, and four evaluation benchmarks, we establish three key findings. First, task matching is an unreliable calibration-source heuristic. Input-representation proximity to the evaluation data does not predict post-pruning activation fidelity. Second, joint and factorized 
    
[^9]: 语言模型能否在不改变行为的情况下失去其全局工作空间？

    Can a Language Model Lose Its Global Workspace Without Changing Its Behavior?

    [https://arxiv.org/abs/2612.15303](https://arxiv.org/abs/2612.15303)

    该论文通过对Claude实施轻度量化与剪枝等保持行为的实际修改，检验全局工作空间意识理论能否在不翻转意识判断的前提下检测到模型内部的变化，从而回应了Hoel（2025）关于没有任何意识理论可在语言模型上被检验的论断。

    

    arXiv:2612.15303v1 公告类型：新 摘要：最近的研究揭示了Claude内部存在全局工作空间的迹象。全局工作空间理论认为，这是信息进入意识的地方。在人类中，该理论通过大脑活动来判断意识，而实验则通过报告来检验这些判断。设想大脑的一部分发生了变化，但报告却没有变化——一旦判断发生翻转，它就会以不同的方式对待任何测试下都无法区分的两个人。一个永远检测不到这种变化的理论只是在重复报告；一个可检验的理论必须能在不翻转其判断的前提下检测到这种变化。Hoel（2025）借助查找表等理论性替代物，论证了没有任何理论能在语言模型上做到这一点。我们采用实际的修改来检验这一论断，因为轻度量化与剪枝会改变模型的内部结构，却几乎不改变其行为。按照惯例，行为改变不超过4比特量化的修改被视为保持行为的修改。我们根据判断是否翻转对每项判断进行分类……

    arXiv:2612.15303v1 Announce Type: new  Abstract: Recent research revealed signs of a global workspace within Claude. Global workspace theory says this is where information enters consciousness. In humans, it judges consciousness from brain activity, and experiments test these judgments using reports. Imagine part of the brain changes, but the reports do not. Once the judgment flips, it treats two people indistinguishable under any test differently. A theory that never detects this change simply repeats the report. A testable theory must detect this change without flipping its judgment. Hoel (2025) argues no theory can do this in language models, using theoretical substitutes like lookup tables. We test it with practical modifications because mild quantization and pruning alter the model's internals but barely its behavior. By convention, modifications changing behavior no more than 4-bit quantization are considered behavior-preserving. We categorize each judgment by whether they flip i
    
[^10]: 盲审到底有多盲？评估对审稿意见进行去匿名化的技术

    How blind is blind review? Evaluating techniques for deanonymizing reviews

    [https://arxiv.org/abs/2612.15282](https://arxiv.org/abs/2612.15282)

    本研究结合审稿引用分析、审稿嵌入与大语言模型查询，在不依赖写作风格的情况下从超过9000名NLP领域候选审稿人中正确识别出高达19.76%审稿意见的真实审稿人，并发现删除引用可显著降低去匿名化风险。

    

    在这项工作中，我们对一个论文审稿意见数据集进行作者归属分析，以揭示审稿人的身份。我们结合使用审稿意见中的引用分析、审稿意见嵌入以及大语言模型（LLM）查询，从NLP领域超过9,000名候选审稿人的列表中识别出真实的审稿人。我们能够为高达19.76%的审稿意见正确识别出审稿人。我们方法的大多数步骤完全不依赖于写作风格，而是通过审稿意见的语义内容和引用来揭示审稿人身份。特别是，审稿意见中的引用在揭示审稿人身份方面非常有效。我们探索了缓解措施，发现当审稿意见中存在引用时，删除引用可以大大降低被去匿名化的风险。

    arXiv:2612.15282v1 Announce Type: cross  Abstract: In this work, we perform authorship attribution on a dataset of paper reviews to reveal reviewer identities. We use a combination of analyzing citations in the review, review embeddings, and LLM queries in order to identify the true reviewer from a list of over 9,000 candidate reviewers in the NLP space. We are able to correctly identify the reviewer for up to 19.76% of reviews. Most steps of our method are entirely style-agnostic, instead revealing reviewer identities through the semantic content of their reviews and citations. In particular, citations in the review are highly effective at revealing reviewer identity. We explore mitigations and find that, when present, the removal of citations can greatly reduce the risk of deanonymization.
    
[^11]: 手语标记中蕴含了什么？面向多语言手语生成的动作标记设计

    What's in a Sign Token? Designing Motion Tokens for Multilingual Sign Language Generation

    [https://arxiv.org/abs/2612.15280](https://arxiv.org/abs/2612.15280)

    提出LaCRoS方法，将手语动作标记拆分为语言模型可从文本预测的粗糙编码和由小型解码器实现的细化层级，并利用语言模型输入嵌入实现词级对齐，无需注释即可用一个模型支持美、中、德三种手语生成，性能超越现有标记化方法。

    

    基于标记的手语生成（SLG）通过语言模型将文本翻译为3D手语动作的离散编码，因此标记决定了模型能够表达的手语内容。精细的标记能够保留承载意义的手部形状和面部表情，但这些细节难以从文本中预测；而粗糙的标记虽然易于预测，却会丢失这些细节。我们认为，好的手语标记不是最能重建动作的标记，而是语言模型能够从文本中预测的标记。我们提出了LaCRoS，其标记分为由语言模型生成的、与句子词语对齐的粗糙编码，以及由小型解码器添加的两个细化层级。这种对齐利用了语言模型的输入嵌入，因此无需注释或单独的文本编码器，一个模型即可服务于美国手语、中国手语和德国手语。在相同的语言模型、3D姿态数据和回译模型条件下，LaCRoS在How2Sign、CSL-Da等数据集上优于先前的标记化方法。

    arXiv:2612.15280v1 Announce Type: cross  Abstract: Token-based Sign Language Generation (SLG) translates text into discrete codes of 3D sign motion with a language model, so the tokens bound what it can sign. Detailed tokens keep the handshapes and facial expressions that carry meaning but are hard to predict from text, whereas coarse tokens are easy to predict but lose this detail. We argue that a good sign token is not the one that reconstructs motion best, but one a language model can predict from text. We present LaCRoS, whose tokens split into a coarse code, written by the language model and aligned with the words of the sentence, and two refining levels added by a small decoder. The alignment uses the input embeddings of the language model, so it needs no glosses or separate text encoder, and one model serves American, Chinese, and German Sign Language. With the same language model, 3D pose data, and back-translation models, LaCRoS outperforms prior tokenizers on How2Sign, CSL-Da
    
[^12]: 合作基准测试：工具容易，人际协作难

    Cooperation Bench: Tools Are Easy, People Are Hard

    [https://arxiv.org/abs/2612.15271](https://arxiv.org/abs/2612.15271)

    该论文提出了 Cooperation Bench，首个评估 LLM 智能体与真实同事协作能力的基准测试，通过“员工外出留请求”的场景考察智能体询问知情者、等待决策者和通知受影响者这三项人际协作能力，弥补了现有基准只考核工具使用而忽视协作的不足。

    

    一个智能体可能把每一次工具调用都做得完美无缺，却仍然无法完成整项工作。大型语言模型（LLM）智能体正开始承担企业的办公事务，例如阅读邮件、更新记录和起草文档，然而现有基准测试大多只评估智能体能否操作其工具。而这类工作实际上是与他人共同完成的，这才是真正的难点：询问掌握信息的同事，等待做决策的人，以及告知受影响的人。我们提出了 Cooperation Bench，这是一个在“员工外出并留下一个请求”的任务场景中评估上述三种协作能力的基准测试。智能体接管该员工的账号，必须与真实同事协作完成工作——这些同事需要几分钟才能回复，并且掌握着只有通过主动询问才能获得的信息。职场并非静止不动：时间以真实速度流逝，智能体工作期间会有新消息不断到达。Cooperation Bench 包含 75 个任务，其中 25 个公开任务、50 个私有任务（原文摘要在此处截断）。

    arXiv:2612.15271v1 Announce Type: new  Abstract: An agent can get every tool call right and still fail the job. Large language model (LLM) agents are starting to take on office work for enterprises, such as reading mail, updating records, and drafting documents, yet existing benchmarks mostly grade whether an agent can handle its tools. This work is done with other people, and that is the hard part: asking the colleague who knows, waiting for the one who decides, and telling those who are affected. We introduce Cooperation Bench, a benchmark that grades these three things in tasks where an employee is away and leaves one request behind. The agent takes over the employee's accounts and has to finish the job with live colleagues who take a few minutes to reply and hold information the agent can learn only by asking. The workplace does not stand still, as the clock runs at real speed and new messages arrive while the agent works. Cooperation Bench has 75 tasks, 25 public and 50 private, s
    
[^13]: HarnessWorld：学习前瞻以实现智能体运行框架的高效递归自我改进

    HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses

    [https://arxiv.org/abs/2612.15249](https://arxiv.org/abs/2612.15249)

    HarnessWorld将智能体框架的修改建模为状态转移，通过多步前瞻对路径排序并仅实际评估最优路径的首个修改，同时在线更新世界模型，从而大幅降低递归自我改进的测试成本并保持预测准确性。

    

    递归自我改进使智能体能够通过修改管理自身行为的软件，来自动化部分运行框架的设计工作。在多个任务上测试候选修改需要反复的模型调用和环境交互，成本高昂。世界模型可以通过在执行前预测修改效果来降低这一成本。然而，单步评分可能低估那些能带来后续收益的修改，而且固定的模型会随着状态和修改分布的变化而失去准确性。我们提出HarnessWorld，它将智能体框架的修改建模为状态转移，并联合预测智能体行为与任务性能。在多步前瞻过程中，HarnessWorld从预测的后续状态中提出后续修改，并根据预测任务分数的加权平均值对路径进行排序。它仅在真实任务上评估得分最高路径的第一个修改，并利用从被接受和被拒绝修改中观察到的转移，在线更新其世界模型。与穷举评估相比，该方法显著降低了测试成本。

    arXiv:2612.15249v1 Announce Type: new  Abstract: Recursive self-improvement allows agents to automate part of harness design by revising the software that governs how they act. Testing candidate edits across tasks requires repeated model calls and environment interactions. A world model could reduce this cost by predicting edit effects before execution. Yet one-step scores can undervalue edits that enable later gains, and a fixed model may lose accuracy as state and edit distributions shift. We introduce HarnessWorld, which models harness edits as state transitions and jointly predicts agent behavior and task performance. During multi-step lookahead, HarnessWorld proposes follow-up edits from predicted successor states and ranks paths by a weighted average of predicted task scores. It evaluates only the first edit of the highest-scoring path on real tasks and updates its World Model online using observed transitions from accepted and rejected edits. Compared with exhaustive evaluation,
    
[^14]: OTKnow：衡量大语言模型对运营技术设备的闭卷事实知识

    OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs

    [https://arxiv.org/abs/2612.15217](https://arxiv.org/abs/2612.15217)

    OTKnow是首个由486道题目组成、用于衡量大语言模型对运营技术设备（保护继电器、PLC、核安全仪控、无人机）闭卷事实知识（设置、命令、点表）的基准，并通过oracle-RAG对照条件评估了十一个模型。

    

    在基于大语言模型（LLM）的智能体能够安全地操作和配置运营技术（OT）设备之前，我们需要衡量它们仅凭训练数据对这些设备所具备的基线知识。现有基准采用相近的方法论或应用于类似领域，但在我们审查的基准中，没有一个将可执行的OT设备事实（设置、命令、点表）的闭卷召回与oracle-RAG对照条件相结合。本研究提出了OTKnow基准，包含486个问题，来源于保护继电器/仪表、可编程逻辑控制器（PLC）、核安全仪控系统和无人机等领域的厂商及监管文档。我们在十一个模型上进行了评估，这些模型分为三个层级（小型开放权重模型、中型模型、前沿模型），并在闭卷和oracle-RAG（将正确的支持段落直接附在每个问题上）两种条件下进行测试。表现最好的模型的闭卷准确率……

    arXiv:2612.15217v1 Announce Type: cross  Abstract: Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models
    
[^15]: PacìMT：推进针对资源匮乏的东伦巴第语的机器翻译

    Pac{\`i}MT: Advancing Machine Translation for Underserved Eastern Lombard

    [https://arxiv.org/abs/2612.15190](https://arxiv.org/abs/2612.15190)

    本研究利用词典、谚语、福音译本等少量易得数据构建了首个意大利语到东伦巴第语的机器翻译系统PacìMT，证明自建回译数据带来的增益最大，且仅2300万参数的字符级小模型竟能超越为其生成训练数据的LLM以及规模大27倍的微调版NLLB。

    

    东伦巴第语几乎没有平行语料，也没有属于自己的翻译系统，且当前的大语言模型（LLM）无法可靠地书写该语言。我们利用少量易于获取的数据——词典、谚语集、一部福音书译本以及2.7万条未翻译的句子——构建了PacìMT，这是首批面向意大利语到东伦巴第语的机器翻译模型。我们对比了八种LLM搭配七种提示策略的组合，以及在金标数据、我们自建的回译数据和最佳LLM生成的翻译数据上训练的四类模型。结果表明，自建回译数据贡献了来自真实文本的大部分增益，而LLM翻译为伦巴第语的译文补充了其余部分。两个“学生”模型——ByT5（60.2 chrF++）和一个2300万参数的字符级模型（58.4）——超越了生成其训练数据的LLM配置（57.3），且该字符模型的表现优于规模为其27倍的微调版NLLB；在基准测试示例辅助下，最佳LLM配置达到65.0。两位母语者对系统的排名与chrF++指标一致，并且无法区分……（原文在此处截断）

    arXiv:2612.15190v1 Announce Type: new  Abstract: Eastern Lombard has almost no parallel data and no translation system of its own, and current LLMs do not write it reliably. We build Pac{\`i}MT, the first Italian-to-Eastern Lombard machine translation models, from few, readily available data from dictionaries, sayings, a Gospel translation, and 27k untranslated sentences. We compare eight LLMs with seven prompting strategies, and four model types trained on gold data, on our own back-translations, and on translations by the best LLM. Our own back-translation gives most of the gain from authentic text; LLM translations into Lombard add the rest. Two students, ByT5 (60.2 chrF++) and a 23M-parameter character model (58.4), outperform the LLM setup that created their data (57.3), and the character model outperforms a fine-tuned NLLB 27 times its size; the best LLM setup, with examples from the benchmark, reaches 65.0. Two native speakers rank the systems as chrF++ does and cannot distingui
    
[^16]: CoSTA：面向多轮助手的会话状态感知路由

    CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants

    [https://arxiv.org/abs/2612.15189](https://arxiv.org/abs/2612.15189)

    CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。

    

    语言模型路由需要将模型能力与任务需求相匹配，而在多轮对话中，这些任务需求往往无法从用户最新的一条消息中清晰判断。我们提出了CoSTA（会话状态感知的层级分配，Conversation State-aware Tier Assignment），它在助手生成回复之前，使用一个经过微调的开放权重路由器从四个有序的模型层级中进行选择。路由器的输入包括当前用户消息、先前对话轮次与工具使用活动的摘要、之前调用过的工具名称以及对话轮次数。我们使用五个语言模型评审员的多数投票对8,047条企业助手对话轮次进行标注，并用低秩适应（LoRA）技术分别在“仅最新消息”和“完整对话上下文”两种输入设置下微调了15个开放权重模型。在单次运行比较中，15个模型中有13个在使用对话上下文时获得了高于仅使用最新消息输入的层级标签准确率。为了进行更广泛的评估，我们开发了一个由LLM基于真实企业数据生成的包含6,000个样本的合成基准……（原文在此处截断）

    arXiv:2612.15189v1 Announce Type: cross  Abstract: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enter
    
[^17]: vMF-CLIP：通过特征范数学习超球面集中度

    vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms

    [https://arxiv.org/abs/2612.15175](https://arxiv.org/abs/2612.15175)

    该论文提出vMF-CLIP，将CLIP中被丢弃的特征范数解读为von Mises-Fisher分布的集中度参数，并通过概率乘积核将方向与集中度共同纳入对比学习，以提升跨模态检索效果。

    

    对比语言-图像预训练（CLIP）通过比较L2归一化后的特征来进行匹配，从而在跨模态匹配中丢弃了归一化前的特征范数。然而，这些被丢弃的范数可能仍然包含有用的信息；我们观察到，由低范数图像引发的检索失败往往漂移向弱相关的文本描述，而由高范数图像引发的检索失败仍然描述的是相似的场景。作为一种建模选择，我们将这种范数解读为分布的集中度，并提出vMF-CLIP，将每个嵌入表示为一个von Mises-Fisher分布：其均值方向保留语义内容，其范数则被学习到一个集中度通道中，用以设定分布的锐度。图像-文本对对应的两个分布随后通过概率乘积核进行比较，从而将方向和集中度都纳入对比学习之中。我们的闭式分析揭示了从复用范数到检索行为之间的一条链路……

    arXiv:2612.15175v1 Announce Type: new  Abstract: Contrastive Language-Image Pre-training (CLIP) compares L2-normalized features, discarding their pre-normalized norms from cross-modal matching. These discarded norms, however, may still be informative; we observe that retrieval failures anchored by low-norm images tend to drift toward weakly related captions, whereas those anchored by high-norm images still describe similar scenes. As a modeling choice, we read this norm as a concentration and propose vMF-CLIP, which represents each embedding as a von Mises-Fisher distribution: its mean direction preserves the semantic content, and its norm is learned into a concentration channel that sets the distribution's sharpness. The two distributions of an image-text pair are then compared through a probability product kernel, which incorporates both direction and concentration into contrastive learning. Our closed-form analysis suggests a chain from the reused norms to retrieval behavior: the no
    
[^18]: Atlas-Patent：面向专利实务的高保真搜索智能体的开发

    Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice

    [https://arxiv.org/abs/2612.15137](https://arxiv.org/abs/2612.15137)

    本文介绍并部署了 Atlas-Patent——一个面向专利实务的高保真智能体搜索系统，其“保真度”体现为忠实遵循用户约束、基于原始文献判断并提供可验证证据，并通过 12 周的专利律师调研、基线评估和封闭测试完成了真实世界验证。

    

    我们介绍了 Atlas-Patent，一个由我们开发并部署的高保真智能体搜索系统，旨在支持专利实务中复杂的、基于约束条件的检索任务。此处的“保真度”超越了传统的检索精度：它指忠实遵循用户指定的约束条件、基于原始源文本作出判断，并提供可验证的支撑证据。在本报告中，我们追溯了该系统的开发历程：从为期 12 周的专利律师调研，到面向领域的专项技术定制、受控评估，以及通过封闭测试进行的真实世界验证。我们展示了专家识别出的需求如何指导系统设计，以及如何对照既有基线评估系统的技术性能。最后，我们通过真实世界的实际使用情况和专利从业者的反馈，检验了该智能体的实用价值。

    arXiv:2612.15137v1 Announce Type: new  Abstract: We introduce Atlas-Patent, a high-fidelity agentic search system that we developed and deployed to support complex, constraint-driven searches in patent practice. Here, fidelity goes beyond conventional retrieval precision: it refers to faithful adherence to user-specified constraints, judgments grounded in the original source text, and verifiable supporting evidence. In this report, we trace the development journey from a 12-week patent attorney study to domain-specific technical tailoring, controlled evaluation, and real-world validation through a closed beta. We demonstrate how expert-identified requirements informed system design and how technical performance was evaluated against established baselines. Finally, we examine the agent's practical utility through real-world use and feedback from patent practitioners.
    
[^19]: 大语言模型的知识访问控制：基础、框架与技术

    Knowledge Access Control for Large Language Models: Foundations, Frameworks, and Techniques

    [https://arxiv.org/abs/2612.15133](https://arxiv.org/abs/2612.15133)

    本文提出了针对大语言模型知识访问控制的端到端分析框架，将现有方法系统归纳为六大技术路线，并综合评估了各方法在安全性、授权效用与部署方面的权衡及未来挑战。

    

    大语言模型将知识编码在共享参数中，并可能在推理时访问外部资源，这使得受保护对象的识别与界定变得复杂。知识访问控制根据主体权限和运行时上下文，对模型知识的访问以及模型能力的使用进行管理。本文开发了一个涵盖授权、认证、执行与审计的端到端分析框架，并将现有方法归纳为六大类：参数与表征控制、基于提示的控制、授权决策、权限条件微调、权限感知输出控制以及检索流水线控制。作者综合分析了这些方法的安全属性、授权效用、部署权衡与评估方法。开放性挑战包括知识边界刻画、可验证的授权执行、动态权限管理以及对抗鲁棒性等。

    arXiv:2612.15133v1 Announce Type: cross  Abstract: Large language models (LLMs) encode knowledge in shared parameters and may access external resources at inference time, complicating the identification and delineation of protected objects. Knowledge access control (KAC) governs access to this knowledge and the use of model capabilities according to subject permissions and runtime context. We develop an end-to-end analytical framework spanning authorization, authentication, enforcement, and auditing, and organize existing methods into six approaches: parameter and representation control, prompt-based control, authorization decisions, permission-conditioned fine-tuning, permission-aware output control, and retrieval-pipeline control. We synthesize their security properties, authorized utility, deployment trade-offs, and evaluation methods. Open challenges include knowledge boundary characterization, verifiable authorization enforcement, dynamic permission management, adversarial robustn
    
[^20]: 语言风格表示综述：挑战与机遇

    A Survey on Representing Linguistic Style: Challenges and Opportunities

    [https://arxiv.org/abs/2612.15124](https://arxiv.org/abs/2612.15124)

    这篇综述系统梳理了NLP与社会语言学中语言风格的概念化方式、风格表示的构建与评估方法，并探讨了风格表示在现代NLP流程（如数据集策划与评估）及其他领域应用中的关键作用与开放研究问题。

    

    尽管表示学习已经彻底改变了自然语言处理（NLP）中的语义建模，但语言风格的表示仍然研究不足——部分原因在于NLP领域内外对风格的定义存在冲突，或者独立的风格表示其直接优势不够明确。在这篇综述中，我们概述了NLP和（社会）语言学中对风格的概念化方式，并为从业者提出了一个风格的定义。在此定义的指导下，我们随后回顾了创建和评估预定义风格表示与神经风格表示的方法。最后，我们讨论了风格表示如何为现代NLP流程（例如数据集策划或评估）以及NLP方法在其他领域的应用做出关键贡献。我们在配套网页 https://annawegmann.github.io/StyleSurvey/ 上整理了相关的数据集、模型和工具。在整个综述中，我们提供了实践指导，并指出了开放的研究问题。

    arXiv:2612.15124v1 Announce Type: new  Abstract: Although representation learning has transformed semantic modeling in NLP, representations of linguistic style remain underexplored--partly due to conflicting definitions of style within and beyond NLP or unclear immediate advantages of separate style representations. In this survey, we provide an overview of style conceptualizations in NLP and (socio-)linguistics and suggest a definition of style for practitioners. Guided by this definition, we then review methods for creating and evaluating predefined and neural style representations. We conclude by discussing how style representations can make crucial contributions to the modern NLP pipeline (e.g., in dataset curation or evaluation) and to the application of NLP methods in other fields. We curate relevant datasets, models, and tools on our companion webpage at https://annawegmann.github.io/StyleSurvey/. Throughout, we provide practical guidance, identify open research questions with c
    
[^21]: 原生视觉语言模型到底有多“原生”？

    How Native Are Native Vision-Language Models?

    [https://arxiv.org/abs/2612.15118](https://arxiv.org/abs/2612.15118)

    该论文通过用完全相同的权重、参数和数据构建原生与基于编码器两种VLM进行受控对比，揭示出原生VLM性能落后的根本原因在于深度分配竞争——视觉编码与文本读取图像各自都需要充足的层数，共享深度导致两项任务相互掣肘。

    

    原生视觉语言模型将图像块直接输入语言模型，而不使用单独的视觉编码器，但其性能仍然落后于基于编码器的视觉语言模型。现有的改进努力大多旨在让语言模型成为更好的编码器。我们提出疑问：当两种模型由相同的权重和数据构建时，这一差距是否依然存在。在公开的原生VLM中，文本主要在模型的中间层读取图像，即使在更早阶段就编码图像的模型中也是如此。由于公开模型在数据和规模上也存在差异，我们用相同的已学习层、参数和数据分别构建了一个原生VLM和一个基于编码器的VLM。结果表明，基于编码器的VLM仍然表现更好，而改变文本对图像的注意力方式也无法缩小这一差距。相反，我们的结果指向了模型深度的问题：当视觉编码跨越大部分层时，它会与文本读取图像争夺相同的深度资源，因为每项任务自身都需要足够的深度。在基于编码器的模型中缩短任何一项任务……（摘要原文在此处截断）

    arXiv:2612.15118v1 Announce Type: cross  Abstract: Native vision-language models (VLMs) feed image patches directly into a language model instead of using a separate vision encoder, but they still trail encoder-based VLMs. Efforts to close this gap mostly aim to make the language model a better encoder. We ask whether the gap remains when the two are built from the same weights and data. In public native VLMs, text reads the image mainly in the middle layers, even in models that encode the image much earlier. Because these models also differ in data and scale, we build a native and an encoder-based VLM from the same learned layers, parameters and data. The encoder-based VLM still performs better, and changing how text attends to the image does not close the gap. Instead, our results point to depth. When visual encoding spans most of the layers, it competes with reading for the same depth, because each job needs substantial depth of its own. Cutting either job short in the encoder-based
    
[^22]: WeMM-Embedding-Omni：跨模态、任务与规模推进嵌入模型的前沿

    WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales

    [https://arxiv.org/abs/2612.15097](https://arxiv.org/abs/2612.15097)

    WeMM-Embedding-Omni 是一系列覆盖 0.9B 至 35B-A3B 规模的通用全模态嵌入模型，支持文本、图像、音频、视频及交错输入，通过三阶段训练流程在 MMEB-v3 等公开评测中达到最先进性能。

    

    在本报告中，我们提出了 WeMM-Embedding-Omni，这是一系列通用全模态嵌入模型，在模态、任务和规模三个维度上推进了 WeMM-Embedding 系列的发展。该系列模型规模涵盖 0.9B 到 35B-A3B，支持灵活的输出维度，能够处理文本、图像、视觉文档、独立音频以及原生音视频，并支持任意交错的输入。所有变体均通过一个三阶段训练流程进行训练，该流程结合了大规模全模态对齐、精选的多教师蒸馏，以及将闭集决策任务纳入同一双编码器模型的联合训练。WeMM-Embedding-Omni 在大量公开评测中取得了最先进的性能。我们的 35B-A3B 模型在 MMEB-v3 上达到 65.4 分，显著超越所有先前模型，甚至 0.9B 模型也超过了大多数规模更大的基线模型。该系列在 MAEB 音频和 MV 等基准上比现有基线高出近 10 分。

    arXiv:2612.15097v1 Announce Type: cross  Abstract: In this report, we present WeMM-Embedding-Omni, a family of universal omnimodal embedding models that advances the WeMM-Embedding series across modalities, tasks, and scales. The family spans model sizes from 0.9B to 35B-A3B with flexible output dimensions and supports text, images, visual documents, standalone audio, and native audio--visual videos alongside arbitrarily interleaved inputs. All variants are trained through a three-stage pipeline combining large-scale omnimodal alignment and curated multi-teacher distillation with joint training that incorporates closed-set decision tasks into the same bi-encoder model. WeMM-Embedding-Omni achieves state-of-the-art performance across extensive public evaluations. Our 35B-A3B model reaches 65.4 on MMEB-v3, significantly surpassing all prior models, and even the 0.9B model exceeds most larger baselines. The family outperforms existing baselines by nearly 10 points on the MAEB audio and MV
    
[^23]: 基于图谱的证据检索与系统1决策：面向波斯语和英语的保险问答

    Graph-Based Evidence Retrieval and System 1 Decisions for Insurance Question Answering in Persian and English

    [https://arxiv.org/abs/2612.15075](https://arxiv.org/abs/2612.15075)

    本研究为伊朗法规和新加坡保单构建证据图谱及400题双语基准，通过图谱扩展、置信度门控路由和系统1模型重排序等四种检索增强管线，显著提升了保险问答中完整证据召回率和答案准确率。

    

    保险问答通常需要综合运用承保条款、除外责任和福利表。基于先前关于法律检索中交叉引用的研究，我们为伊朗法规和新加坡保单条款构建了两个证据图谱，并开发了一个包含400个问题的基准测试，每个语料库各200个问题。我们比较了四种检索增强生成管线：基线（P1）检索十个独立段落；图谱扩展（P2）从五个检索到的段落出发，沿着经人工审核的链接追踪到相关条款和表格；P3增加了置信度门控的分支路由，在波斯语和英语问题上对比五个系统1模型后为每个语料库选定路由器；P4使用系统1模型对十个扩展证据单元进行重排序并保留四个完整单元。我们报告主要段落召回率、完整证据召回率和答案准确率三项指标。图谱扩展使完整证据召回率分别提升了28.5和28个百分点（摘要原文在此处截断）

    arXiv:2612.15075v1 Announce Type: new  Abstract: Insurance question answering often requires combining coverage clauses, exclusions, and benefit tables. Building on prior work on cross-references in legal retrieval, we construct two evidence graphs for Iranian regulations and Singaporean policy wordings and develop a 400-question benchmark, with 200 questions per corpus. We compare four retrieval-augmented generation pipelines. The baseline (P1) retrieves ten standalone passages. Graph expansion (P2) follows reviewed links from five retrieved passages to related provisions and tables. P3 adds confidence-gated branch routing, selecting a router for each corpus after comparing five System 1 models on both Persian and English questions. P4 uses a System 1 model to rerank ten expanded evidence units and retains four intact. We report Primary Passage Recall (PPR), Complete Evidence Recall (CER), and Answer Accuracy (Acc.). Graph expansion improved Complete Evidence Recall by 28.5 and 28 per
    
[^24]: ROPE：面向多跳RAG的并行证据关系编排

    ROPE: Relational Orchestration of Parallel Evidence for Multi-Hop RAG

    [https://arxiv.org/abs/2612.15038](https://arxiv.org/abs/2612.15038)

    提出ROPE框架，以“全程关系驱动”为原则，将关系作为多跳检索的组织结构，通过句子级隐式图与依赖感知的关系查询来正确组装跨跳证据链，解决现有KG-RAG方法证据链不完整或错误的问题。

    

    知识图谱增强的检索增强生成（KG-RAG）通过实体-关系图连接跨文档的信息，为多跳问答中恢复证据链提供了一种自然的机制。然而，现有的KG-RAG方法往往只在个别阶段使用关系，而非贯穿整个检索过程。在排序阶段，关系信号通常被简化为节点或文档分数，不再指导跨跳的证据组装。缺乏这种指导时，检索到的证据即使高度相关或在图上相连，也可能无法遵循问题的关系结构，从而产生不完整或错误的证据链。为解决这一问题，我们提出了“全程关系驱动”这一设计原则，使关系成为多跳检索的组织结构，并将其实现为ROPE系统。ROPE将语料库中的关系保存在句子级隐式图中并加以锚定，将问题编译为依赖感知的关系查询，检索候选……

    arXiv:2612.15038v1 Announce Type: new  Abstract: Knowledge-graph-augmented RAG (KG-RAG) connects information across documents through entity--relation graphs, providing a natural mechanism for recovering evidence chains in multi-hop QA. However, existing KG-RAG methods tend to use relations at individual stages rather than throughout the retrieval process. During ranking, relation signals are often reduced to node or document scores and no longer guide evidence assembly across hops. Without such guidance, evidence can be highly relevant or graph-connected but still fail to follow the question's relation structure, producing an incomplete or incorrect chain. To address this, we present Relation-Driven Throughout, a design principle that makes relations the organizing structure of multi-hop retrieval, and implement it as ROPE. ROPE preserves and anchors corpus relations in a sentence-level implicit graph. It compiles the question into dependency-aware relation queries, retrieves candidat
    
[^25]: 面向空间智能多模态大语言模型的潜在几何压缩

    Latent Geometry Compression for Spatially Intelligent Multimodal LLMs

    [https://arxiv.org/abs/2612.15037](https://arxiv.org/abs/2612.15037)

    GeoZip通过将3D基础模型的潜在几何压缩为紧凑的场景token来训练MLLM，且训练后可丢弃教师模型和预测器，使多模态大语言模型在推理时无需3D标注或3D编码器即可获得最先进的空间理解能力。

    

    空间智能仍然是多模态大语言模型（MLLMs）的一个关键弱点。当前的解决方案要么在推理时将MLLM与庞大的3D基础模型耦合，要么使用帧级几何信号（如相机位姿或潜在特征）来监督其视觉token。然而，空间问题通常需要对场景的整体理解，而局部监督无法强制实现这一点。我们提出了GeoZip，一个将3D基础模型的潜在几何压缩为一组紧凑token的框架，这些token能够概括整个场景。这些几何token由一个轻量级预测器读取，该预测器经过训练以重建由冻结的3D教师模型从所有帧中提取的跨视图特征。由于教师模型和预测器在训练后都会被丢弃，GeoZip在推理时既不需要3D标注也不需要3D编码器。应用于不同的MLLM时，GeoZip产生了一系列最先进的空间理解模型。

    arXiv:2612.15037v1 Announce Type: cross  Abstract: Spatial intelligence remains a key weakness of Multimodal Large Language Models (MLLMs). Current solutions either couple the MLLM with a heavy 3D foundation model at inference, or supervise its visual tokens with frame-level geometric signals, such as camera poses or latent features. However, spatial questions typically require a holistic understanding of the scene that local supervision does not enforce. We introduce GeoZip, a framework that compresses the latent geometry of a 3D foundation model into a compact set of tokens that summarize the scene. These geometry tokens are read by a lightweight predictor trained to reconstruct cross-view features that a frozen 3D teacher extracts from all frames. Since both the teacher and the predictor are discarded after training, GeoZip needs neither 3D annotations nor a 3D encoder at inference. Applied to different MLLMs, GeoZip yields a family of state-of-the-art spatial understanding models: 
    
[^26]: CompassRAG：借助动态证据记忆与检索实现多轮GraphRAG导航

    CompassRAG: Navigating Multi-Turn GraphRAG with Dynamic Evidence Memory and Retrieval

    [https://arxiv.org/abs/2612.14996](https://arxiv.org/abs/2612.14996)

    CompassRAG提出了一种多轮GraphRAG框架，通过动态证据图以带来源链接的三元组形式提供显式可追溯的工作记忆，并利用查询感知的关系图检索来适应跨轮次变化的证据需求。

    

    图检索增强生成通过利用实体与文本段落之间的关系结构来促进多跳推理。智能体式RAG的最新进展凸显了迭代检索与推理的优势，推动了GraphRAG向多轮场景的扩展。然而，现有的多轮GraphRAG方法存在两个局限：早期轮次获得的证据往往仅隐式地保留在推理上下文中，且图检索对跨轮次不断演变的证据需求适应性较弱。为解决这些局限，我们提出了CompassRAG，一个具备动态证据记忆与检索能力的多轮GraphRAG框架。CompassRAG维护一个动态证据图，将答案相关的事实记录为带来源链接的三元组，从而在多轮之间提供显式且可追溯的工作记忆。在检索方面，它在语料库上构建查询感知的关系图，将边权重基于当前查询进行条件化（原文在此处截断）

    arXiv:2612.14996v1 Announce Type: new  Abstract: Graph Retrieval-Augmented Generation (GraphRAG) facilitates multi-hop reasoning by exploiting relational structures among entities and passages. Recent advances in agentic RAG highlight the benefits of iterative retrieval and reasoning, motivating the extension of GraphRAG to multi-turn settings. However, existing multi-turn GraphRAG methods face two limitations: evidence from earlier turns is often left implicit in the reasoning context, and graph retrieval adapts weakly to evolving evidence needs across turns. To address these limitations, we introduce CompassRAG, a multi-turn GraphRAG framework with dynamic evidence memory and retrieval. CompassRAG maintains a Dynamic Evidence Graph (DEG) that records answer-relevant facts as source-linked triples, providing an explicit and traceable working memory across turns. For retrieval, it constructs a query-aware relation graph over the corpus, conditioning edge weights on the current query an
    
[^27]: 联合训练何时有助于阿拉伯语讽刺、情感和立场检测？

    When Does Joint Training Help Arabic Sarcasm, Sentiment, and Stance Detection?

    [https://arxiv.org/abs/2612.14974](https://arxiv.org/abs/2612.14974)

    该研究发现，在数据充足时联合训练对阿拉伯语讽刺、情感和立场检测并无帮助，只有当立场检测数据稀缺且任务间共享可训练容量时，联合训练才能带来1-2个百分点的提升。

    

    阿拉伯语讽刺检测、情感分析和立场检测任务使用相同的方言和数据来源，且标签之间高度相关，因此是联合训练的天然候选任务。我们在冻结的 MARBERT-v2 上配合任务特定的 LoRA 适配器，采用相同的训练配方，将联合训练与单任务对照实验进行比较。我们交叉考察两个因素：任务之间共享多少可训练容量（从完全隔离的适配器到完全共享的编码器），以及立场检测训练数据的可用量（从100%降至5%）。该测试平台在7个基准中的4个上超越了已发表的基线。在数据充足的情况下，任何程度的共享都没有帮助。在使用隔离任务适配器时，当立场数据仅为5%时，联合训练在测试集和开发集上均会产生负面影响。在共享可训练容量且立场数据稀缺的情况下，联合训练在测试集上获得1-2个百分点的提升，但开发集结果仅在一种设置中证实了这一点。全数据的结果以及这些增益在很大程度上经受住了按任务选择检查点、匹配的训练预算以及多次重复运行的检验。

    arXiv:2612.14974v1 Announce Type: new  Abstract: Arabic sarcasm, sentiment, and stance detection draw on the same dialects and data sources and have strongly correlated labels, making them natural candidates for joint training. We compare joint training with single-task controls with the same recipe on a frozen MARBERT-v2 with task-specific LoRA adapters. We cross two factors: how much trainable capacity the tasks share, from isolated adapters to a fully shared encoder, and how much stance training data is available, from 100% down to 5%. The testbed beats published baselines on 4 of 7 benchmarks. With full data, no level of sharing helps. With isolated task adapters, joint training hurts at 5% of stance data, on test and development data. With shared capacity and scarce stance data, it gains 1-2 points on test, which development data confirm in only one setting. The full-data result and the gains largely survive per-task checkpoint selection, a matched training budget, and repeated ru
    
[^28]: 中层语音对齐：从2.4秒闭式岭回归到本地全双工工具调用语音智能体

    Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents

    [https://arxiv.org/abs/2612.14970](https://arxiv.org/abs/2612.14970)

    该论文发现将语音特征注入冻结LLM的中层（第3-8层）而非输入嵌入层，仅用零梯度岭回归（2.4秒）或约2美元的蒸馏即可大幅提升语音理解能力，从而低成本构建本地全双工工具调用语音智能体。

    

    大多数语音大模型将音频特征注入语言模型的输入嵌入层（L=0层），并需要在数千小时的语音数据上进行训练。我们证明，只需将特征注入到冻结LLM内部更深3至8层的位置，任务就会变得容易得多——无论是零梯度方法还是不到2美元的端到端蒸馏。第一阶段（零梯度）：在四个冻结的4-bit LLM（Qwen3.5-4B/2B、Qwen3-4B、Llama-3.2-3B）上，闭式岭回归在L=0层失效（问答准确率仅6.7-23.3%），因为词元嵌入是离散查找表；但在Qwen3.5-4B的L=3层，准确率跃升至76.7%口语问答，在笔记本电脑上仅需2.42秒（p=3.5e-8），比训练30个epoch的L=0层MLP高出66.7个百分点。仅使用LibriSpeech有声书（零TTS合成数据）即可达到73.3%问答准确率和80.0%词级F1，且在+10 dB粉红噪声下问答准确率下降为0。第二阶段（46 MB桥接模块）：将冻结的L=3岭回归包裹在一个17.68M参数、12.5 Hz的卷积+Transformer桥接模块中，并使用文本教师Logit KL蒸馏进行训练（单块L4 GPU上约2.5小时，约2美元，约35小时……

    arXiv:2612.14970v1 Announce Type: cross  Abstract: Most Speech-LLMs inject audio features into the language model's input embeddings (layer L=0) and train over thousands of hours of speech. We show that injecting just 3 to 8 layers deeper inside a frozen LLM is dramatically easier--both with zero gradients and under 2 USD of end-to-end distillation.   Stage 1 (zero gradients): Across four frozen 4-bit LLMs (Qwen3.5-4B/2B, Qwen3-4B, Llama-3.2-3B), closed-form Ridge regression fails at L=0 (6.7-23.3% QA) because token embeddings are a discrete lookup table, yet jumps to 76.7% spoken QA at L=3 of Qwen3.5-4B in 2.42 s on a laptop (p=3.5e-8), beating a 30-epoch L=0 MLP by +66.7 pp. Pure LibriSpeech audiobooks (0 TTS) yield 73.3% QA and 80.0% Word F1, with 0.0 pp QA drop at +10 dB pink noise.   Stage 2 (46 MB bridge): Wrapping frozen L=3 Ridge inside a 17.68M-parameter 12.5 Hz Conv+Transformer bridge and training with Text-Teacher Logit KL Distillation (~2.5 hrs on one L4 GPU, ~2 USD, ~35 hr
    
[^29]: 决策支持系统中基于图式的可解释论证形式化方法

    A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems

    [https://arxiv.org/abs/2612.14968](https://arxiv.org/abs/2612.14968)

    该论文提出了一种基于图式的计算论证形式化方法，通过将论证、攻击和解释图式嵌入系统设计过程，使决策支持系统具备透明可解释性，并提供了两种被证明正确且完备的算法用于构建论证框架和生成自然语言解释。

    

    基于人工智能的决策支持系统日益影响着我们的决策方式，然而其推理过程对于依赖这些系统的人来说往往是不透明的。本文在计算论证领域提出了一种新颖的形式化方法，旨在使决策支持系统更加透明和可解释。我们的方法通过结构化的论证图式、攻击图式和解释图式显式地表示领域知识，将可解释性直接嵌入到设计过程中，而非将其作为事后补充。我们提出了两种实现该形式化方法的算法：第一种算法通过映射到Dung式语义来构建论证框架并计算可接受的论证；第二种算法为被接受和被击败的论证及攻击生成自然语言解释。我们证明了这些算法的正确性与完备性，并展示了所生成的解释满足文献中的四个理想标准：穷尽性……

    arXiv:2612.14968v1 Announce Type: new  Abstract: AI-enabled decision support systems (DSSs) increasingly shape how we make decisions, yet their reasoning often remains opaque to the people who rely on them. This paper introduces a novel formalism within computational argumentation designed to make DSSs more transparent and explainable. Our approach represents a domain explicitly through structured argument, attack, and explanation schemes, embedding explainability directly into the design process rather than treating it as an afterthought. We present two algorithms that operationalise this formalism: the first constructs argumentation frameworks and computes acceptable arguments by mapping onto Dung-style semantics, while the second generates natural language explanations for both accepted and defeated arguments and attacks. We prove these algorithms are sound and complete, and demonstrate that the resulting explanations satisfy four desirable criteria from the literature: exhaustivity
    
[^30]: 渗透式引导：通过上下文隐式引导大语言模型行为

    Steering by Osmosis: Implicit LLM Behavior Steering through Context

    [https://arxiv.org/abs/2612.14954](https://arxiv.org/abs/2612.14954)

    该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。

    

    近期研究表明，训练数据可以在其显式内容之外影响大语言模型（LLM）的行为。我们研究来自通用数据中看似无关的上下文示例是否也能将LLM引导至目标行为特质。为验证这一点，我们通过贪婪地添加能使模型激活沿某一特质“人格向量”方向偏移的请求-响应示例来构建上下文，并考虑与已选示例之间的相互作用。在四个模型和四种特质（幻觉、邪恶、谄媚、幽默）上的实验表明，这些通常仅包含5-10个示例的上下文即可诱导强烈的行为转变。在16个实验设置中的15个里，我们的上下文优于随机选择、语义检索和逐例评分等基线方法，平均超过最强基线25.5分（0-100分制）。然而，这些上下文与目标特质的语义相似度很低，且不会被LLM评判者标记为行为引导指令。分析表明，其有效性来自于……

    arXiv:2612.14954v1 Announce Type: new  Abstract: Recent work shows that training data can affect the behavior of a large language model (LLM) beyond their explicit content. We study whether seemingly unrelated in-context examples from general-purpose data can similarly steer an LLM toward a target behavioral trait. To test this, we build contexts by greedily adding request-response examples that shift model activations along a trait's persona vector, accounting for interactions with those already chosen. Across four models and four traits (hallucination, evil, sycophancy, and humor), these contexts, typically 5-10 examples each, induce strong behavioral shifts. Our contexts outperform random, semantic-retrieval, and per-example scoring baselines in 15 of 16 settings, exceeding the strongest baseline by 25.5 points on average (0-100). Yet they show low semantic similarity to the trait and are not flagged as behavior steering instructions by an LLM judge. Analysis suggests that their eff
    
[^31]: 基于沙特劳动法的阿拉伯语雇佣合同合规性自动审查：AraEmpCont数据集及微调、RAG与混合大语言模型方法的比较

    Automated Arabic Employment Contract Compliance Review under the Saudi Labor Law: The AraEmpCont Dataset and a Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches

    [https://arxiv.org/abs/2612.14920](https://arxiv.org/abs/2612.14920)

    该论文推出了首个用于沙特劳动法下阿拉伯语雇佣合同条款级合规检查的公开数据集AraEmpCont，并系统比较了基线、微调、RAG与混合四种大语言模型方法的性能。

    

    许多组织缺乏可负担的法律专业知识来审查雇佣合同的合规性，而人工审查既缓慢又容易出错。据我们所知，此前尚无针对沙特劳动法下阿拉伯语雇佣合同自动合规检查的研究，也不存在用于此目的的数据集。我们推出了AraEmpCont，这是首个公开发布的、由大语言模型（GPT-4.1）生成的、用于阿拉伯语雇佣合同条款级合规检查的数据集，包含627个用于微调的条款和227个经专家验证的评估条款（在250个候选条款上审查者一致率达93.6%）。所提出的系统将大语言模型（LLMs）与基于沙特劳动法FAISS索引的检索增强生成（RAG）相结合，使每项判定都有引用的法律条文作为依据。四种方法（基线、微调、RAG和混合方法）在十八种模型配置下，使用六项指标进行评估：事实正确性、答案准确性等（原文此处截断）。

    arXiv:2612.14920v1 Announce Type: new  Abstract: Many organizations lack affordable legal expertise to review employment contracts for compliance, and manual review is slow and error-prone. To our knowledge, no prior work has addressed automated compliance checking of Arabic employment contracts under the Saudi Labor Law, and no dataset exists for this purpose. We introduce AraEmpCont, the first publicly released LLM-generated (GPT-4.1) dataset for clause-level compliance checking of Arabic employment contracts, comprising 627 clauses for fine-tuning and 227 expert-validated clauses for evaluation (93.6% reviewer agreement on 250 candidate clauses). The proposed system combines Large Language Models (LLMs) with Retrieval-Augmented Generation (RAG) over a FAISS index of the Saudi Labor Law, grounding each verdict in cited articles. Four approaches (Baseline, Fine-tuned, RAG, and Hybrid) were evaluated across eighteen model configurations using six metrics: Factual Correctness, Answer Ac
    
[^32]: UNTRACE：大语言模型推理轨迹中不确定性动态的可视化分析

    UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces

    [https://arxiv.org/abs/2612.14917](https://arxiv.org/abs/2612.14917)

    UNTRACE提出了一个可视化分析框架，通过采样、分段并对齐多条推理链，结合token熵与跨链语义散度刻画步骤级不确定性，并定义了七种可检测的不确定性动态模式，揭示了不确定性在大语言模型推理过程中的演变规律。

    

    大语言模型越来越多地在透明度和可靠性至关重要的领域中支持决策制定。现有方法主要在输出层面或单个轨迹内刻画不确定性，对于不确定性如何在多条推理链内部及跨链演变缺乏深入洞察。本文提出了UNTRACE，一个用于研究生成推理轨迹中不确定性动态的可视化分析框架。针对每个问题，UNTRACE采样多条推理链，将其分割为步骤，并对齐跨链的语义相关步骤，结合token熵与跨链语义散度来刻画步骤级的预测不确定性和语义变异性。该框架引入了一个包含七种动态（涌现、累积、放大、分化、传播、坍缩和消解）的概念模型，并将其操作化为可检测的模式。通过协同的概览视图……（原文摘要在此处截断）

    arXiv:2612.14917v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly support decision-making in domains where transparency and reliability are critical. Existing approaches primarily characterise uncertainty at the output level or within individual traces, offering limited insight into how uncertainty evolves within and across multiple reasoning chains. This paper presents UNTRACE, a visual analytics framework for investigating uncertainty dynamics in generated reasoning traces. For each question, UNTRACE samples multiple reasoning chains, segments them into steps, and aligns semantically related steps across chains, combining token entropy and cross-chain semantic divergence to characterise step-level predictive uncertainty and semantic variability. It introduces a conceptual model of seven dynamics (emergence, accumulation, amplification, divergence, propagation, collapse, and resolution) and operationalises them as detectable patterns. Coordinated overview, t
    
[^33]: 用TraitMark留下特征：语义事后文本水印

    Leaving a Trait With TraitMark: Semantic Post-Hoc Text Watermarking

    [https://arxiv.org/abs/2612.14891](https://arxiv.org/abs/2612.14891)

    本文提出了TraitMark，一种无需训练、鲁棒的语义事后文本水印方法，可为已有文本嵌入水印，兼具高检测率与高文本质量，并可通过理论支撑的零假设检验进行检测。

    

    大语言模型的兴起增加了对AI生成文本进行标记以对抗虚假信息和其他滥用行为的需求。然而，对生成文本进行水印处理只能解决部分问题，因为并非所有语言模型都带有水印，而且水印很容易被移除。更好的解决方案是对真实的人类文本进行标记。然而，这需要将水印事后嵌入到已有文本中。在大语言模型出现之前，已有许多合适的文本水印方案被提出。但目前很少有使用最先进语言技术的事后水印，而生成时水印虽然具有可调整性，却并不适合这一任务。本文提出了TraitMark，这是一种新的无需训练且鲁棒的语义事后水印，兼具高检测率与高文本质量，并可基于有理论依据的零假设进行检测。

    arXiv:2612.14891v1 Announce Type: new  Abstract: Large language models have increased the need to mark AI-generated text to combat disinformation and other abuses. Watermarking generated text, however, solves only part of the problem, since not all language models are watermarked and watermarks are easy to remove. A better solution to the problem is to mark genuine human text instead. However, that requires embedding a watermark into existing text post hoc. Many suitable text watermarks were proposed before the advent of large language models. Yet, few post-hoc watermarks that use state-of-the-art language technology exist, and generation-time watermarks, while adaptable, are ill-suited to the task. This paper proposes TraitMark, a new training-free and robust semantic post-hoc watermark that combines high detection rates with high text quality and can be detected using a theoretically grounded null hypothesis.
    
[^34]: 面向词汇语义的稀疏词汇表接地表示

    Sparse Vocabulary-Grounded Representations for Lexical Semantics

    [https://arxiv.org/abs/2612.14889](https://arxiv.org/abs/2612.14889)

    该论文提出LexSPLADE，将上下文中的词表示为模型自身词汇表上的稀疏非负激活，使词汇语义判断具有可解释性，并在英语MCL-WiC基准上取得97.6的平均精度。

    

    上下文编码器是判断一个词的两个用法是否共享同一义项的标准工具，但它们在隐空间中给出答案：我们只能得知两个用法存在差异，却永远无法知道差异具体体现在哪些词汇上。我们提出了LexSPLADE，这是一种对学习型稀疏检索的词汇化改造，它将上下文中标记的词表示为模型自身词汇表上的稀疏、非负激活。在四个骨干模型和三个随机种子上，LexSPLADE在英语MCL-WiC数据集上达到97.6的平均精度，在留出的跨词条对上达到95.5。

    arXiv:2612.14889v1 Announce Type: new  Abstract: Contextualized encoders are the standard tool for deciding whether two usages of a word share a sense, but they answer in a latent space: we learn \emph{that} two usages differ, never \emph{in what terms}. We present \textbf{LexSPLADE}, a lexical adaptation of learned sparse retrieval that represents a marked word in context as a sparse, non-negative activation over the model's own vocabulary. Across four backbones and three seeds, LexSPLADE reaches $97.6$ average precision on English MCL-WiC and $95.5$ on held-out cross-lemma pairs.
    
[^35]: Alfa 1：小型西班牙语/英语双语模型的高效预训练

    Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model

    [https://arxiv.org/abs/2612.14880](https://arxiv.org/abs/2612.14880)

    Alfa 1 是首个以西班牙语为主要语言、从零开始训练的、参数量低于十亿且具备现代架构与 Instruct 变体的西英双语通用语言模型，其全部设计决策与训练流程均有详细文档记录。

    

    我们提出 Alfa 1，一个约 5.2 亿参数的语言模型，从零开始训练（使用自研分词器、语料库和训练方案，不依赖任何已有权重），语料库以西语为主要语言，采用 Llama/Qwen 风格架构（RoPE、RMSNorm、SwiGLU、GQA）。据我们所知，它是首个参数量低于十亿、采用现代架构并配有 Instruct 变体、且以西班牙语为主要语言从零训练的通用模型。本报告面向想要训练自己模型的读者：每一项设计决策（模型规模、分词器、语料配比、渐进式上下文窗口、WSD 调度）均以原理和支持数据加以论证，并记录了发现的各种缺陷。训练分为三个阶段：预热阶段、WSD 稳定阶段，以及最终的退火阶段——在该阶段中学习率逐渐衰减，同时语料混合中引入更高质量的来源、代码、数学推理和通识知识。预算……（摘要原文在此处截断）

    arXiv:2612.14880v1 Announce Type: new  Abstract: We present Alfa 1, a ~520M-parameter language model trained from scratch (own tokenizer, corpus and recipe, no pre-existing weights) with Spanish as the main language of the corpus and a Llama/Qwen-style architecture (RoPE, RMSNorm, SwiGLU, GQA). To the best of our knowledge, it is the first general-purpose model below one billion parameters, with a modern architecture and an Instruct variant, trained from scratch with Spanish as its main language. The report is written for readers who want to train their own model: each design decision (size, tokenizer, corpus mixture, progressive context window, WSD schedule) is justified by its principle and supporting data, and the defects found are documented. Training follows three stages: warmup, a WSD stable phase, and a final annealing phase in which the learning rate decays while the mixture is enriched with higher-quality sources, code, mathematical reasoning and general knowledge. The budget 
    
[^36]: 什么与如何：一种面向机器修订文本检测的内容-风格双视角框架

    What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection

    [https://arxiv.org/abs/2612.14875](https://arxiv.org/abs/2612.14875)

    提出内容-风格双视角框架（CSDF），联合利用“写了什么”的内容信息与“怎么写”的风格信息来检测机器修订文本，相比依赖似然或分布统计特征的现有方法，在跨领域、跨任务的分布偏移下具有更强的鲁棒性。

    

    大语言模型（LLM）的广泛使用导致机器修订文本——例如经过润色、扩写或改写的文本——在各个领域大量涌现，对信息的完整性与可信度构成了严重威胁。为此，研究者们开发了多种检测方法来区分人类撰写的文本（HWT）与机器修订文本（MRT）。然而，现有方法大多主要依赖基于似然或分布的统计特征来捕捉LLM指纹，使得检测器对表层词汇偏好和流畅性模式过度敏感。因此，这些模型在分布发生偏移时性能往往大幅下降，尤其是在迁移到新领域或新任务时。为解决这一问题，我们设计了一种新颖的内容-风格双视角框架（CSDF），联合利用内容（“写了什么”）和风格（“如何写作”）两种视角，从而实现更准确的（摘要在此处截断）

    arXiv:2612.14875v1 Announce Type: cross  Abstract: The widespread adoption of large language models (LLM) has led to a proliferation of machine-revised text-such as polished, expanded, or rewritten text-across diverse domains, posing serious threats to information integrity and credibility. In response, a variety of detection methods have been developed to differentiate between human-written text (HWT) and machine-revised text (MRT). However, most existing methods predominantly rely on likelihood- or distribution-based statistical features to capture LLM fingerprints, resulting in detectors that are overly sensitive to surface vocabulary preferences and fluency patterns. Consequently, these models often degrade substantially under distribution shifts, particularly when transferred to new domains or tasks. To address this issue, we design a novel Content-Style Dual-view Framework (CSDF) that jointly leverages Content ("what is written") and Style ("how it is written"), enabling more acc
    
[^37]: 超越“饼干失窃”：面向图片描述任务中刺激无关CIU推导的主题建模方法

    Beyond the Cookie Theft: Topic Modelling for Stimulus-Agnostic CIU Derivation in Picture Description Tasks

    [https://arxiv.org/abs/2612.14867](https://arxiv.org/abs/2612.14867)

    该论文提出了一种刺激无关的方法，利用主题建模从规范性数据语料库中自动推导内容信息单元（CIU），摆脱了对“饼干失窃”图片及人工编制CIU列表的依赖，并验证了该方法在痴呆症检测中的诊断效果与向新刺激图的泛化能力。

    

    痴呆症的早期检测受到医疗资源有限的制约。基于图片描述任务的语音分析为检测认知衰退提供了一种无创且可扩展的工具。然而，广泛使用的“饼干失窃”刺激图存在文化偏见问题，且依赖于人工整理的内容信息单元（CIUs），为新图片编制这些单元非常耗费人力。因此，我们提出了一种与刺激无关的方法，利用主题建模从大规模规范性数据语料库中推导候选CIU。所得模型被用于提取CIU序列并构建图结构，以表示参与者描述的时空语义结构。我们证明，所得的图特征能够复现使用成熟CIU列表在“饼干失窃”图片上获得的诊断组间差异，并能推广到另一种更复杂的刺激图。这些结果支持了一种刺激无关的分析方法……

    arXiv:2612.14867v1 Announce Type: new  Abstract: Early detection of dementia is constrained by limited healthcare resources. Speech analysis from picture description tasks offers a non-invasive, scalable tool for detecting cognitive decline. However, the widely used Cookie Theft stimulus is limited by cultural bias and its reliance on manually curated Content Information Units (CIUs), which are labour-intensive to compile for new pictures. We therefore propose a stimulus-agnostic approach that derives candidate CIUs from a large corpus of normative data using topic modelling. The resulting models are used to extract CIU sequences and construct graphs representing the spatio-semantic structure of participants' descriptions. We show that the resulting graph features reproduce the diagnostic group differences obtained with an established CIU list for the Cookie Theft picture, and generalise to an alternative, more complex stimulus. These results support a stimulus-agnostic method for anal
    
[^38]: 面向手术风险计算工具输入查询判定的信息抽取增强检索增强生成方法

    Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools

    [https://arxiv.org/abs/2612.14857](https://arxiv.org/abs/2612.14857)

    该论文提出了一种由NER和大语言模型信息抽取所增强的两阶段检索增强生成（RAG）流水线，能够自动从电子病历中提取相关信息并判定手术风险计算器的输入查询，从而替代低效昂贵的人工操作。

    

    让临床医生手动从电子病历（EMR）中提取信息并决定手术风险计算器等系统的输入，既低效又昂贵，例如需要从多份EMR记录中提取相关信息，以决定是否为“高血压病史”或“吸烟史”输入“是”或“否”。大语言模型（LLM）的最新进展使得从EMR中进行上下文感知的相关信息抽取成为可能，但在缺乏任务特定微调的情况下性能并不理想。我们提出了一种新颖的流水线，采用基于命名实体识别（NER）和大语言模型提取相关信息所增强的检索增强生成（RAG），用于自动确定手术风险计算器的输入查询。所提出的方法由两个阶段组成，思路简单：第一阶段从特定文本中识别相关信息的范围，第二阶段进行最终决策判定。

    arXiv:2612.14857v1 Announce Type: new  Abstract: It is inefficient and expensive to have clinicians manually pull information from electronic medical records (EMRs) and decide the inputs for systems like surgical risk calculators, such as extracting relevant information from multiple EMR notes for deciding whether to input "yes" or "no" for "hypertension history" or "smoking history". Recent advances in large language models (LLMs) enable context aware extraction of relevant information from EMRs, but performance is suboptimal without task-specific fine-tuning. We propose a novel pipeline with retrieval-augmented generation (RAG) enhanced by related information extracted on the basis of named entity recognition (NER) and LLMs, for determining the input queries of surgical risk calculators automatically. The proposed methodology consists of two stages with a simple idea: the first stage identifies the scope of relevant information from a certain text, while the second stage makes decisi
    
[^39]: 语言能力作为范式知识：大语言模型的模式结构化评估

    Linguistic Competence as Knowledge of Paradigms: Pattern-Structured Evaluation of LLMs

    [https://arxiv.org/abs/2612.14835](https://arxiv.org/abs/2612.14835)

    该论文提出用基于范式的模式结构化任务取代传统的最小对立对二元判断来评估大语言模型的语言能力，证明这种方法能在模型准确率饱和时于88%的情况下区分模型，并通过错误特征剖面以更丰富细致的方式刻画模型间的差异。

    

    对大语言模型语言能力的评估通常依赖于对最小对立对的二元可接受性判断，这是一种压缩行为表现并隐藏内部结构的单位信息。我们通过基于范式的、模式结构化的任务来扩展内在评估。在67种语言现象中，当最小对立对准确率已达到饱和时，基于模式的任务仍能在88%的情况下区分不同模型。对错误特征的分析显示了多方面的、现象特定的失败混合模式，不仅能通过模型失败的频率，还能通过模型失败的方式来区分模型。此外，少样本学习在不同的模式类别和评估协议下产生了不均衡的改进。我们的发现表明，对大语言模型语言能力的评估无法通过单一判断来概括，即使针对的是单一语言现象，而应通过涵盖模式结构、错误类型和任务解决协议的多维度剖面来更丰富地描述。

    arXiv:2612.14835v1 Announce Type: new  Abstract: Evaluation of linguistic competence in large language models often relies on binary acceptability judgments over minimal pairs, a single-bit piece of information that compresses behaviour and hides structure. We extend intrinsic evaluation with paradigm-based, pattern-structured tasks. Across 67 phenomena, pattern-based tasks separate models in 88% of cases, where minimal-pair accuracy saturates. An analysis of the error profiles shows multi-facetted, phenomenon-specific mixtures of failures and distinguishes models by how they fail, not only by how often. Also, few-shot learning produces uneven improvements across pattern categories and evaluation protocol. Our findings indicate that assessing linguistic competence in large language models cannot be summarised by a single judgment, even if referring to a single linguistic phenomenon, but is more richly described by a profile across pattern structure, error type, and task-solving protoco
    
[^40]: X-Live：实时语音智能体中的并发说话与行动

    X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents

    [https://arxiv.org/abs/2612.14829](https://arxiv.org/abs/2612.14829)

    X-Live提出了一种采用动作门控双分支架构的全双工语音智能体系统，能够在维持自然实时对话的同时并发执行长时间异步后台任务，并推出了首个覆盖此类异步工作流的流式语音基准AsyncVoiceBench。

    

    实时语音智能体正从纯对话演变为在交互过程中为用户执行任务，这使得在长时间运行的任务执行期间维持自然对话变得至关重要。近期的前端-后端双智能体架构将实时对话与后端执行分离，但前端模型仍在单一生成流中同时处理说话与行动，从而造成相互干扰。我们提出X-Live，一个面向实时对话与异步后台任务执行的全双工语音智能体系统。其前端模型X-Live Dual采用动作门控双分支架构，在两个并行分支上同时生成自然对话与工具控制。现有基准测试（如Full-Duplex-Bench v3）主要聚焦于同步工具调用，未能覆盖长时间运行的异步工作流。为填补这一空白，我们推出了AsyncVoiceBench，一个用于（原文摘要在此处截断）的流式语音基准测试。

    arXiv:2612.14829v1 Announce Type: cross  Abstract: Real-time voice agents are evolving from pure conversation to performing tasks for users during interaction, making it essential to sustain natural dialogue while long-running tasks execute. Recent frontend-backend dual-agent architectures separate real-time conversation from backend execution, yet the frontend model still handles speaking and acting within a single generation stream, causing mutual interference. We present X-Live, a full-duplex voice agent system for real-time conversation and asynchronous background task execution. Its frontend model, X-Live Dual, uses an action-gated dual-branch architecture that generates natural dialogue and tool control concurrently across two parallel branches. Existing benchmarks, such as Full-Duplex-Bench v3, primarily focus on synchronous tool invocation and do not cover long-running asynchronous workflows. To bridge this gap, we introduce AsyncVoiceBench, a streaming speech benchmark for con
    
[^41]: 基于大语言模型标注标签训练紧凑编码器以核查财务报告中的信息披露

    Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports

    [https://arxiv.org/abs/2612.14819](https://arxiv.org/abs/2612.14819)

    该论文提出一个流程，离线利用大语言模型从德国商法典生成646项披露义务核查清单并标注超过2万个报告要素数据，进而训练紧凑句子编码器在推理阶段无需任何LLM调用即可自动核查财务报告的披露合规性。

    

    当审计师审查德国年度财务报表的附注时，他们需要对照报告文本核查《商法典》（HGB）规定的每项法定披露义务。我们描述了一个流程：离线使用大语言模型（LLM）来编写义务清单并标注哪些报告要素满足哪些义务，然后训练一个紧凑的句子编码器，在推理时完成匹配而无需任何LLM调用。我们从HGB第三册出发，通过LLM生成、验证和跨模型审查，导出了一个包含646项的核查清单。随后，GPT-4.1对从65,221个解析的Bundesanzeiger段落和表格中提取的23,225个要素，针对101项与附注相关的义务进行标注，并将完全（强）匹配与部分（弱）匹配区分开来。在这些数据上，我们在统一协议下比较了十个多语言编码器。未经微调的编码器表现甚至不如对五个最常见义务进行常数预测。使用GPT-2解码器的TSDAE预训练提升……

    arXiv:2612.14819v1 Announce Type: cross  Abstract: When auditors review the notes to a German annual financial statement, they check each statutory disclosure duty of the Commercial Code (HGB) against the text of the report. We describe a pipeline that uses large language models (LLMs) offline, to write the list of duties and to label which report elements satisfy which duty, and then trains a compact sentence encoder that does the matching at inference time without any LLM calls. From the third book of the HGB we derive a 646-item checklist through LLM generation, validation and cross-model review. GPT-4.1 then labels 23,225 elements from 65,221 parsed Bundesanzeiger paragraphs and tables against the 101 notes-related duties, separating complete (strong) from partial (weak) matches. On this data we compare ten multilingual encoders under a common protocol. Untuned encoders do worse than a constant prediction of the five most frequent duties. TSDAE pretraining with a GPT-2 decoder rais
    
[^42]: LLM研究发现的“保质期”

    The Shelf Life of LLM Findings

    [https://arxiv.org/abs/2612.14811](https://arxiv.org/abs/2612.14811)

    本研究对来自八家开发商的20个LLM模型的50项已发表实证发现进行了纵向重新评估，发现其中44%的结论已失效、34%已减弱，揭示了LLM实证研究结论会随模型快速迭代而过时的现象。

    

    arXiv:2612.14811v1 公告类型：新 摘要：关于大语言模型（LLM）的已发表研究发现影响着相关研究、部署决策以及公众对LLM能力的认知。实证LLM研究通常专注于刻画特定的失效模式，以跟踪模型的能力、风险和偏见，但随着新一代模型的发布，这些研究很少对其结论进行后续追踪验证。在本工作中，我们对2024年7月至2026年9月期间发布的、来自八家开发商的20个模型相关的50项研究发现进行了纵向重新评估。我们实施了针对各论文的特定测试，检验结果与原始结果的可复现性，并测量每项参考效应在模型迭代发布后还保留多少。我们对各种类型的LLM实证声明进行了标准化的重新评估，从而能够绘制出这些发现在连续模型发布过程中的持久性图谱。在50项发现中，22项（44%）已失效，17项（34%）已减弱，8项（16%）仍然成立，3项（6%）反而有所增强。

    arXiv:2612.14811v1 Announce Type: new  Abstract: Published findings about large language models (LLMs) shape research, deployment decisions, and public perception about LLM capabilities. Empirical LLM research has often focused on characterizing specific failure modes to track capabilities, risks, and biases, but these studies rarely follow up on such claims as new model generations are released. In this work, we present a longitudinal re-evaluation of 50 findings across 20 models from eight developers, released between July 2024 and September 2026. We implement paper-specific tests, check reproduction against original results, and measure how much of each reference effect remains across model releases. We standardize the re-evaluation of empirical claims about LLMs across a variety of claim types, allowing us to map their persistence over successive model releases. Of the 50 findings, 22 (44%) have expired, 17 (34%) have weakened, eight (16%) persist, and three (6%) have strengthened.
    
[^43]: 思维验证：利用中间思维实现无监督的LLM输出验证

    Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification

    [https://arxiv.org/abs/2612.14731](https://arxiv.org/abs/2612.14731)

    该论文提出了一种利用LLM自身推理过程中的中间思维步骤（如思维链）来无监督、可扩展且可解释地自动验证LLM输出事实正确性的评估框架。

    

    验证大语言模型（LLM）生成答案的事实准确性仍然具有挑战性，尤其是对于那些涉及对结构化数据进行多步推理且包含隐含假设的复杂问题。现有方法通常依赖真实答案，或者无法扩展到大表格。我们提出了一种无监督、可扩展且自动化的评估框架，通过利用LLM自身的推理步骤（例如思维链，即模型为得出最终答案所遵循的中间步骤）来评估事实正确性。这些步骤引导评估答案是否被逻辑地推导出来并建立在数据基础之上。我们的方法优于现有基线，为数据丰富任务中的LLM输出验证提供了一种可扩展、可解释且无监督的解决方案。

    arXiv:2612.14731v1 Announce Type: new  Abstract: Verifying the factual accuracy of LLM-generated answers, particularly for complex questions involving multistep reasoning over structured data with implicit assumptions, remains challenging. Existing methods often rely on ground truth answers or do not scale to large tables. We propose an unsupervised, scalable, and automated evaluation framework that assesses factual correctness by using LLM's own reasoning steps, e.g., Chain of Thought, which consists of intermediate steps the model follows to reach its final answer. These steps guide the evaluation of whether the answer is logically derived and grounded in the data. Our approach outperforms existing baselines, offering a scalable, interpretable, and unsupervised solution to validate LLM outputs in data-rich tasks.
    
[^44]: 直接混合优化：你的循环语言模型其实是一个有限混合模型

    Direct Mixture Optimization: Your Looped Language Model is Secretly a Finite Mixture Model

    [https://arxiv.org/abs/2612.14712](https://arxiv.org/abs/2612.14712)

    本文提出直接混合优化（DMO），通过直接最小化循环语言模型隐式定义的有限混合分布的负对数似然来替代期望交叉熵目标，从而提升语言建模与下游任务性能，并实现更自适应的计算深度分配。

    

    循环语言模型提供了一种在各词元之间自然分配计算量的方式：一个词元可以在若干循环步骤后提前退出，而另一个词元则继续循环。学习得到的退出头隐式地定义了一个关于深度的分布，每个深度都提供其自身的下一个词元分布；二者共同将模型的下一个词元分布定义为有限混合。然而，常用的在退出分布下的期望交叉熵目标可能与该混合分布的负对数似然不一致。我们提出了直接混合优化，它直接最小化该混合分布的负对数似然。在基于WikiText-103训练的8000万参数模型和基于FineWeb-Edu训练的1.35亿参数模型上，仅使用DMO即可在语言建模和下游基准测试性能上超越带或不带退出分布熵正则化的期望交叉熵训练。经DMO训练的模型还表现出更具自适应性的深度分配，以及一些……（摘要原文在此处截断）

    arXiv:2612.14712v1 Announce Type: new  Abstract: Looped language models offer a natural way to allocate computation across tokens: one token can exit after a few recurrent steps while another continues looping. A learned exit head implicitly defines a distribution over depths, and each depth provides its own next-token distribution; together, they define the model's next-token distribution as a finite mixture. However, the commonly used expected-CE objectives under the exit distribution can be misaligned with this mixture's negative log-likelihood. We introduce Direct Mixture Optimization (DMO), which directly minimizes this mixture's negative log-likelihood. Across 80M-parameter models trained on WikiText-103 and 135M-parameter models trained on FineWeb-Edu, DMO alone improves language-modeling and downstream benchmark performance over expected-CE training with and without exit-distribution entropy regularization. DMO-trained models also exhibit more adaptive depth allocation and some
    
[^45]: Vectaix C1：紧凑型双语化学推理、校准验证与预算最优的多模型融合

    Vectaix C1: Compact Bilingual Chemistry Reasoning, Calibrated Verification, and Budget-Optimal Multi-Model Fusion

    [https://arxiv.org/abs/2612.14710](https://arxiv.org/abs/2612.14710)

    Vectaix C1是一系列0.75B至8.95B参数的开放权重中英双语化学推理模型，通过四阶段训练流水线（化学继续预训练、混合思维SFT、可验证GRPO与温度校准验证）实现了推理轨迹4.3-4.7倍的压缩和高精度校准验证能力。

    

    我们推出了Vectaix C1，这是一个开放权重的紧凑型中英双语化学推理模型与校准验证器家族，参数规模从0.75B到8.95B不等，包括Vectaix C1 Pro（8.95B）、Vectaix C1（4.21B）、Vectaix C1 Lite（0.75B）、校准验证器Vectaix C1 Decision（4.21B），以及从头训练的1.01B稠密Llama对照模型Vectaix C1 Exp。在双语Aho-Corasick污染审计的保障下，Vectaix C1执行了四阶段全参数流水线：包含12%双语STEM数据回放的3.3798亿token化学领域继续预训练；基于18,008个双语化学及奥赛问题的ChatML混合思维监督微调（SFT）；跨21个确定性定量化学生成器的难例挖掘可验证GRPO强化学习；以及事后温度校准验证，达到T* = 3.4327、ECE = 0.0251、AUROC = 0.9531、ABSTAIN F1 = 1.0000。领域专业化使推理轨迹压缩4.3至4.7倍，平均降至324-352个token，截断率低于0.5%。

    arXiv:2612.14710v1 Announce Type: new  Abstract: We introduce Vectaix C1, an open-weight family of compact English and Chinese chemistry reasoning models and calibrated verifiers spanning 0.75B to 8.95B parameters: Vectaix C1 Pro (8.95B), Vectaix C1 (4.21B), Vectaix C1 Lite (0.75B), the calibrated verifier Vectaix C1 Decision (4.21B), and the 1.01B from-scratch Dense Llama control Vectaix C1 Exp. Guarded by bilingual Aho-Corasick contamination auditing, Vectaix C1 executes a four-stage full-parameter pipeline: 337.98M-token Chemistry Continued Pretraining with 12% bilingual STEM replay, ChatML Hybrid-Thinking SFT on 18,008 bilingual chemistry and olympiad problems, hard-mined verifiable GRPO across 21 deterministic quantitative chemistry generators, and post-hoc temperature-calibrated verification reaching T* = 3.4327, ECE = 0.0251, AUROC = 0.9531, and ABSTAIN F1 = 1.0000.   Specialization compresses reasoning traces by 4.3x to 4.7x down to 324-352 mean tokens with under 0.5% truncatio
    
[^46]: 面向长程搜索智能体的轨迹演化规模化方法

    Scaling Trajectory Evolution for Long-Horizon Search Agents

    [https://arxiv.org/abs/2612.14636](https://arxiv.org/abs/2612.14636)

    提出G-RFT框架，通过跨轨迹信息图对齐语义等价事实，并利用优势加权动作熵选择关键延续点，复用已有轨迹的中间进展来高效规模化长程搜索智能体的训练轨迹生成。

    

    大型语言模型越来越多地充当长程搜索智能体，在多轮交互中收集证据并协调工具的使用。训练这类智能体依赖高质量的交互轨迹，通常通过拒绝采样微调（RFT）来合成。标准的RFT独立地生成并过滤完整的 rollout，反复获取重叠的信息，而无法复用中间进展来探索不同的决策路径。我们提出了基于图的拒绝采样微调，这是一个利用跨轨迹经验来指导选择性延续的框架。G-RFT 从工具观察中提取事实，并在跨轨迹信息图中对语义等价的信息进行对齐，同时保留每条轨迹的完整交互历史。随后，它利用优势加权的动作熵来优先选择后续动作在语义和观察结果上均存在差异的延续点，从而高效扩展训练轨迹的演化。

    arXiv:2612.14636v1 Announce Type: new  Abstract: Large language models increasingly act as long-horizon search agents that gather evidence and coordinate tool use over many interaction turns. Training these agents relies on high-quality interaction trajectories, commonly synthesized through rejection sampling fine-tuning (RFT). Standard RFT generates and filters complete rollouts independently, repeatedly acquiring overlapping information without reusing intermediate progress to explore alternative decisions. We propose Graph-based Rejection Sampling Fine-Tuning (G-RFT), a framework that uses cross-trajectory experience to guide selective continuation. G-RFT extracts facts from tool observations and aligns semantically equivalent information in a cross-trajectory information graph while preserving each trajectory's complete interaction history. It then uses advantage-weighted action entropy to prioritize continuation points where subsequent actions differ in both semantics and observed
    
[^47]: 多粒度树记忆：为长期对话智能体保留时间局部性

    Multi-Granular Tree Memory: Preserving Temporal Locality for Long-Term Conversational Agents

    [https://arxiv.org/abs/2612.14626](https://arxiv.org/abs/2612.14626)

    提出多粒度树记忆（MGTM），通过保留对话事件的自然时间局部性，同时解决了长期记忆构建成本高与原子事实分散、难以准确重连这两大问题。

    

    长期记忆对于在长时间交互中运作的智能体至关重要。最近的系统越来越多地通过复杂的架构来实现这一能力，包括图结构、层次结构、操作系统抽象和多智能体控制器。然而，许多系统仍然通过从单轮对话或重叠窗口中提取原子记录，之后再将其重新连接的方式来构建记忆。这种“先原子化再重连”的工作流程带来了两个问题。首先，可靠的提取通常需要依赖周围的对话上下文，因此相同的上下文会在多次生成式写入中被重复提供，增加了构建成本。其次，在复杂的记忆架构中分别写入从同一局部事件中提取的事实，可能会将原子证据分散到不同的记忆中，从而丢失自然的时间局部性，且无法保证准确的重连。为了同时解决这两个问题，我们提出了多粒度树记忆（MGTM），这是一种简单……（原文摘要截断）

    arXiv:2612.14626v1 Announce Type: new  Abstract: Long-term memory is essential for agents operating across extended interactions. Recent systems increasingly implement this capability through elaborate architectures, including graphs, hierarchies, operating-system abstractions, and multi-agent controllers. However, many still construct memory by extracting atomic records from individual turns or overlapping windows and reconnecting them afterward. This atomize-then-reconnect workflow creates two problems. First, reliable extraction often requires surrounding dialogue, so the same context is repeatedly supplied across generative writes, increasing construction cost. Second, separately writing facts extracted from the same local event within a complex memory architecture can scatter atomic evidence across different memories, discarding natural temporal locality without ensuring accurate reconnection. To jointly address both problems, we introduce Multi-Granular Tree Memory (MGTM), a simp
    
[^48]: 面向低资源语言健康传播的适配神经编解码器TTS内容分层评估

    Content-Stratified Evaluation of Adapted Neural-Codec TTS for Health Communication in Low Resource Languages

    [https://arxiv.org/abs/2612.14602](https://arxiv.org/abs/2612.14602)

    该研究通过大规模盲测评估了适配后的OuteTTS和Qwen3-TTS在四种尼日利亚低资源语言健康传播中的表现，揭示了两个系统在不同语言和内容类型上各自的具体优势与不足。

    

    我们评估了适配后的OuteTTS和Qwen3-TTS在豪萨语、约鲁巴语、伊博语和尼日利亚皮钦语健康传播中的表现。该研究结合了525次盲测四选项成对判断与对200个内容分层输出的327份单独评审。OuteTTS在所有语言中均在决定性偏好上领先，但约鲁巴语听众尽管在64/65的决定性比较中选择了OuteTTS，却将35/100对输出均判定为不佳。压力测试在20/32的日期/数字输出和6/8的诊所记录输出中发现了信息问题；评审者记录了遗漏和不清晰的临床术语。匹配的尼日利亚皮钦语评审显示OuteTTS在自然度上高出0.74分，而伊博语医学术语评分则偏向Qwen3-TTS（3.73对3.18）。一项探索性的100对识别检查发现伊博语OuteTTS的精确还原率较低，其中一位听众将其非精确回应记录为不确定性。研究结果定位了这些适配系统在内容层面的具体优势与失败之处……

    arXiv:2612.14602v1 Announce Type: new  Abstract: We evaluate adapted OuteTTS and Qwen3-TTS for health communication in Hausa, Yoruba, Igbo, and Nigerian Pidgin. The study combines 525 blinded four-outcome pair judgments with 327 individual reviews of 200 content-stratified outputs. OuteTTS led decisive preferences in every language, yet Yoruba listeners judged 35/100 pairs both bad despite choosing OuteTTS in 64/65 decisive comparisons. The stress test identified message concerns in 20/32 date/number outputs and 6/8 clinic-record outputs; reviewer notes documented omissions and unclear clinical terms. Matched Nigerian Pidgin reviews favored OuteTTS naturalness by 0.74 points, while Igbo medical-term ratings favored Qwen3-TTS (3.73 versus 3.18). An exploratory 100-pair recognition check found lower exact recovery for Igbo OuteTTS, with its non-exact responses recorded as uncertainty by one listener. The findings locate content-specific strengths and failures of these adapted systems and
    
[^49]: 检索增强生成中用于回归测试的精确请求复用

    Exact Request Reuse for Regression Testing in Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.14597](https://arxiv.org/abs/2612.14597)

    本文提出一种RAG回归测试的精确请求复用方法，在更新后请求与先前完全一致时复用已有输出，可在确定性解码下精确等价于完整重跑，实验中节省了近半的生成调用且完整保留所有检测到的回归。

    

    文档更新可能会使先前正确的答案变得过时，即使检索增强生成（RAG）系统向生成器发送的是完全相同的请求。我们评估了一种重新测试流程：该流程重建更新后的请求，当完整请求完全匹配时复用先前的输出，并根据当前参考答案对每个输出进行评分。对于确定性解码器，该流程能够精确重现完整重跑的输出与回归判定结果。对Go、pandas和CPython六个版本变更的重放节省了172次更新后生成中的81次（47.1%），并成功恢复了全部11个已归档的回归。在64个HoH问题、两个生成器上进行的新鲜无缓存评估中，128个四段落请求中发现了12个精确匹配（9.4%）。复用保留了所有29个观察到的回归。将HoH上下文缩减为单段落使可复用请求数量提升至128个中的66个。该变更使Qwen准确率下降了7.81个百分点，同时提升了SmolLM2的准确率（原文摘要此处截断）。

    arXiv:2612.14597v1 Announce Type: new  Abstract: A document update can make a previously correct answer obsolete even when a retrieval-augmented generation (RAG) system sends the generator exactly the same request. We evaluate a retesting procedure that rebuilds the post-update request, reuses the previous output when the full request matches, and scores every output against its current reference. For a deterministic decoder, this procedure reproduces the outputs and regression decisions of a full rerun. A replay of six Go, pandas, and CPython release transitions saved 81 of 172 post-update generations (47.1%) and recovered all 11 archived regressions. A fresh, uncached evaluation on 64 HoH questions and two generators found 12 exact matches among 128 four-passage requests (9.4%). Reuse preserved all 29 observed regressions. Reducing the HoH context to one passage raised eligibility to 66 of 128 requests. The change lowered Qwen accuracy by 7.81 percentage points and raised SmolLM2 acc
    
[^50]: ReDefiNER：基于规则定义的命名实体识别

    ReDefiNER: Rule-Defined Named Entity Recognition

    [https://arxiv.org/abs/2612.14592](https://arxiv.org/abs/2612.14592)

    ReDefiNER是一个0.8B参数的非生成式命名实体识别模型，可根据通俗英文编写的规则手册抽取并标注实体跨度，且规则手册可在推理时编辑而无需修改模型权重。

    

    在真实世界的实体抽取任务中，实体类型、跨度边界的界定方式以及重叠类型的消解方式因应用而异，并且会随需求变化而不断改变。在本工作中，我们提出了ReDefiNER，一个参数量为0.8B的非生成式模型，它能够根据一本以通俗英文编写的规则手册来抽取并标注精确的字符跨度。该规则手册由带一行描述的实体类型、编号规则、优先级规则和排除规则组成。Qwen3.5-0.8B主干网络对规则手册进行一次性编码（在每个类型的段落之后放置一个标记），其状态被所有后续文本复用。每段输入文本会被输入两次，从而在因果注意力机制下，第二份副本已经看到了完整文本；一个跨度头在该副本中对所有最多16个词元的跨度进行打分，一个标签头则将每个跨度与标记状态进行匹配。规则手册可以在推理阶段进行编辑而无需改变模型权重，但规则被遵循的程度（原文在此处截断）

    arXiv:2612.14592v1 Announce Type: new  Abstract: In real-world entity extraction, the entity types, the span boundaries and the way overlapping types are resolved differ from one application to another, and they keep changing as the requirements change. In this work, we present ReDefiNER, a 0.8B-parameter non-generative model which extracts and labels exact character spans as per a plain-English rulebook consisting of entity types with one-line descriptions, numbered rules, precedence rules and exclusions. A Qwen3.5-0.8B backbone encodes the rulebook once, with a marker after the section of each type, and its states are reused for all subsequent texts. Each input text is given twice, so that under causal attention the second copy has seen the complete text; a span head scores all spans of up to 16 tokens in this copy, and a label head matches every span with the marker states. The rulebook can be edited at inference time without changing the weights, though how well a rule is followed 
    
[^51]: 残差思维注入：重新思考软词元信号以增强大语言模型推理能力

    Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement

    [https://arxiv.org/abs/2612.14564](https://arxiv.org/abs/2612.14564)

    提出残差思维注入（RTI）这一免训练方法，通过将软词元与硬词元嵌入之间的不确定性差分注入 Transformer 残差流，有效保留并利用模型的不确定性信号来增强大语言模型的推理能力。

    

    自回归解码在每一步将软的下一词元分布坍缩为单个硬词元，不可逆地丢弃了模型对其他候选延续的不确定性。近期的免训练方法（如 Soft Thinking）通过用软混合 $\esoft$ 替换输入嵌入来重新注入这一信号，并采用基于熵的停止规则。我们将该混合的中心定位于已输出的词元嵌入，从而获得“不确定性差分” $\D = \esoft - \ehard$。我们提出的“残差思维注入”（RTI）方法在下一个解码步骤中，将 $\alpha\D$ 添加到第一个 Transformer 块的注意力后残差流中。该差分同时携带两种信息：一个方向性（从已确定的词元指向被抑制的备选词元）和一个自缩放的幅度。在以 argmax 为锚点的探测实验中，$\D$ 的范数与 top-K 熵呈相关性（在四种模型条件下 Pearson r=0.93–0.96）。

    arXiv:2612.14564v1 Announce Type: new  Abstract: Autoregressive decoding collapses the soft next-token distribution into a single hard token at every step, irreversibly discarding the model's uncertainty about alternative continuations. Recent training-free methods such as Soft Thinking re-inject this signal by replacing the \emph{input embedding} with a soft mixture $\esoft$ and use an entropy-based stopping rule. We center the mixture on the emitted embedding to obtain the \emph{uncertainty differential} $\D = \esoft - \ehard$. Our method, \textbf{Residual Thinking Injection} (\ours{}), adds $\alpha\D$ to the post-attention residual stream of the first transformer block on the next decoding step. The differential carries two components at once: a direction, pointing away from the committed token toward the suppressed alternatives, and a self-scaling magnitude. In argmax-anchored probes, $\dnorm$ correlates with top-$K$ entropy (Pearson $r{=}0.93$--$0.96$ across four model conditions)
    
[^52]: ALEX：通过复杂度感知路由与一致性驱动证据优化的自适应法律检索增强生成

    ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

    [https://arxiv.org/abs/2612.14550](https://arxiv.org/abs/2612.14550)

    该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。

    

    法律检索增强生成（RAG）已成为回答基于领域知识的法律问题的有效范式。然而，现有的法律RAG系统在两个方面仍存在局限：（i）推理遵循与查询无关的固定工作流程，导致推理深度与问题不匹配，损害了准确性与效率之间的权衡；（ii）检索仅根据查询与段落的相关性选择top-k段落，而未强制保证证据集合层面的连贯性，因此不连贯的证据可能会淹没并误导下游的法律推理。为了解决这些局限，我们提出了ALEX，一个将复杂度感知的工作流路由与一致性驱动的证据优化相统一的自适应法律执行框架。ALEX包括：（1）一个复杂度分类器，通过多指标评估和置信度驱动的伪标签将问题划分到三个复杂度级别；（2）一个动态路由机制，根据……将查询导向专门的推理工作流。

    arXiv:2612.14550v1 Announce Type: cross  Abstract: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on
    
[^53]: AfricanHealth Lingual：一个面向四种尼日利亚语言的546小时平行朗读式孕产妇与儿童健康语音语料库

    AfricanHealth Lingual: A 546-Hour Parallel Scripted Maternal and Child Health Speech Corpus for Four Nigerian Languages

    [https://arxiv.org/abs/2612.14539](https://arxiv.org/abs/2612.14539)

    本文发布了AfricanHealth Lingual，一个覆盖约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语四种语言、总计546.59小时20万条语音的孕产妇与儿童健康平行朗读语音语料库，通过医生临床审查和统一四阶段平台流程保障了数据质量。

    

    我们推出了 AfricanHealth Lingual，这是一个针对孕产妇健康、儿童健康和疫苗接种交流的平行朗读语音语料库，涵盖四种尼日利亚语言：约鲁巴语、豪萨语、伊博语和尼日利亚皮钦语。该语料库包含来自233名说话者的200,000条语音，总计546.59小时的16 kHz单声道语音，每种语言均衡地包含50,000条语音（约436万个以空格分隔的词元）。经过去标识化处理的英语医疗文本来源于临床问题库、孕产妇健康指南、医学文献、电子病历和聊天机器人对话，这些文本由13位签约女医生和一个内部医生团队在十个工作日内完成了临床审查（140,085条候选文本；106,637条获批提示）。所有四个语言团队均遵循统一的四阶段平台工作流程（母语翻译、翻译校验、语音录制和录制校验），在保留母语正字法和声调符号的同时……

    arXiv:2612.14539v1 Announce Type: new  Abstract: We introduce AfricanHealth Lingual, a parallel scripted speech corpus for maternal health, child health, and vaccination communication in four Nigerian languages: Yoruba, Hausa, Igbo, and Nigerian Pidgin. The corpus comprises 200,000 utterances totaling 546.59 hours of 16 kHz mono speech from 233 speakers, balanced at 50,000 utterances per language (~4.36 million whitespace-delimited tokens). De-identified English healthcare texts from clinical question banks, maternal-health guidelines, medical literature, electronic medical records, and chatbot conversations were clinically reviewed by 13 contracted female physicians and an internal physician team over ten working days (140,085 candidates; 106,637 approved prompts). All four language teams followed a unified four-stage platform workflow (native translation, translation validation, speech recording, and recording validation), preserving native orthography and diacritic tone marks while 
    
[^54]: 超越幻觉式引用：面向论断验证的RAG与智能体方法基准测试

    Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification

    [https://arxiv.org/abs/2612.14537](https://arxiv.org/abs/2612.14537)

    该论文提出了首个针对“引用真实但被误用”场景的引用支撑论断验证基准，系统对比了标准RAG与智能体RAG在多个数据集和LLM上的表现，发现智能体检索并非普遍优于标准RAG，且性能随任务复杂度显著下降。

    

    随着AI辅助写作的日益普及，检查引用文献是否真正支持科学论断变得越来越重要。现有工具可以检测不存在的参考文献，但无法解决引用真实却被误用时的论断-来源不匹配问题。我们在两种设置下对基于引用的论断验证进行了基准测试：标准检索增强生成（RAG）以及采用迭代式工具检索的智能体RAG变体。在三个数据集（FEVER、MMLongBench和科学错误检测数据集）和四个大语言模型上的实验表明，性能随任务复杂度的增加而大幅下降。智能体检索并非在所有情况下都优于标准RAG：对于Gemma-4 31B，智能体检索始终更优；但对于Qwen3.6-35B-A3B和GPT-OSS 120B，它仅在两个更复杂的数据集上表现更好；而GPT 5.4-mini除在错误检测数据集外均出现性能下降。增加检索深度并不能可靠地提升更难数据集上的Macro-F1分数，这表明（摘要在此处截断）。

    arXiv:2612.14537v1 Announce Type: cross  Abstract: As AI-assisted writing becomes common, checking whether cited sources truly support scientific claims is increasingly important. Existing tools can detect non-existent references, but they do not address claim-source mismatch when citations are real but misused. We benchmark citation-grounded claim verification with two settings: standard retrieval-augmented generation (RAG) and an agentic RAG variant with iterative tool-based retrieval. Across three datasets (FEVER, MMLongBench, and the scientific Error Detection dataset) and four LLMs, performance drops substantially with task complexity. Agentic retrieval is not universally better than standard RAG: with Gemma-4 31B the former is consistently better, but with Qwen3.6-35B-A3B and GPT-OSS 120B it is only better on the two more complex datasets. GPT 5.4-mini degrades except on Error Detection. Increasing retrieval depth does not reliably improve Macro-F1 on the harder datasets, indicat
    
[^55]: LoopChem：解决分子字符串生成中跨循环的表示对齐与推导状态衰减问题

    LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation

    [https://arxiv.org/abs/2612.14519](https://arxiv.org/abs/2612.14519)

    LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。

    

    权重绑定的递归（循环）Transformer通过在多次递归传递中复用单个共享模块，为序列建模提供了强大的参数效率，但将其应用于分子字符串生成（SMILES）时，往往会在深层循环中引发表示对齐漂移和推导状态衰减问题。我们提出了LoopChem，一种面向从头分子生成的参数高效循环Transformer，并在QM9、ZINC250k、ChEMBL和COCONUT数据集上进行了评估。LoopChem结合了连续步位置注入、层归一化再居中以及辅助的中心核对齐（CKA）训练目标，将潜在表示锚定到初始token语义上，并在递归迭代过程中保持形式文法状态。我们通过CKA和压缩映射理论分析了不动点吸引子坍缩、混沌轨迹以及步调制稳定性，并引入了一个无参数的……（摘要在此处截断）

    arXiv:2612.14519v1 Announce Type: cross  Abstract: Weight-tied recursive (looped) transformers offer strong parameter efficiency for sequential modeling by reusing a single shared block across recurrent passes, yet applying them to molecular string generation (SMILES) often causes representation alignment drift and derivation-state decay across deep loops. We introduce \textbf{LoopChem}, a parameter-efficient looped transformer for de novo molecular generation evaluated on \textbf{QM9}, \textbf{ZINC250k}, \textbf{ChEMBL}, and \textbf{COCONUT}. LoopChem combines continuous step-positional injection, layer-normalization re-centering, and an auxiliary centered kernel alignment (CKA) training objective to anchor latent representations to initial token semantics and preserve formal grammar states across recurrent iterations. We analyze fixed-point attractor collapse, chaotic trajectories, and step-modulated stability via CKA and contraction mapping theory, and introduce a parameter-free, in
    
[^56]: GazeMem：面向长时自我中心视频问答的视线引导物体记忆

    GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering

    [https://arxiv.org/abs/2612.14510](https://arxiv.org/abs/2612.14510)

    提出GazeMem，一种利用佩戴者视线来选择需要详细记录的物体，并在注视时刻前后跟踪收集互补视角以构建可检索物体记忆的方法，从而增强长时自我中心视频问答系统的能力。

    

    可穿戴助手可以帮助用户回忆过去活动的细节，例如水杯放在了哪里，这需要在长达数小时或数天的视频中定位相关的物体观察记录。现有的长视频问答（QA）系统通常依赖片段级别的场景描述进行检索，但这些描述可能会遗漏单个物体及其细节。跟踪并描述每一个检测到的物体成本高昂，而与未来问题相关的物体又是未知的。我们提出了GazeMem，一种视线引导的物体记忆，能够为现有的问答系统补充详细的物体证据。佩戴者的视线决定了哪些物体获得详细记录。由于短暂的一瞥可能无法揭示物体的状态或位置，GazeMem会在注意力时刻前后对选定物体进行跟踪，以收集互补的视角。将这些视角共同进行描述，使得即使场景描述中遗漏了某些物体，这些物体的观察记录依然可以被检索到……

    arXiv:2612.14510v1 Announce Type: cross  Abstract: A wearable assistant could help users recall details from past activities, such as where they left a water bottle, which requires locating relevant object observations within hours or days of video. Existing long-video question answering (QA) systems often rely on clip-level scene descriptions for retrieval, but these can omit individual objects and their details. Tracking and describing every detected object is costly, while the objects relevant to future questions are unknown. We introduce GazeMem, a gaze-guided object memory that augments existing QA systems with detailed object evidence. The wearer's gaze determines which objects receive detailed records. Because a brief look may not reveal an object's state or location, GazeMem tracks selected objects before and after moments of attention to gather complementary views. Describing these views together makes object observations searchable even when scene descriptions omit them, whil
    
[^57]: REFILL：基于像素预剪枝的答案后缓存补全，实现高效的多轮视觉-语言模型推理

    REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models

    [https://arxiv.org/abs/2612.14464](https://arxiv.org/abs/2612.14464)

    REFILL 是一种无需训练的方法，通过视觉编码前的像素预剪枝和首次回答后的缓存补全，解决了多轮视觉-语言对话中 KV 缓存复用与信息灵活访问之间的矛盾，使后续问题能够基于同一图像选择不同的视觉 token 子集。

    

    高分辨率视觉-语言模型需要处理大量视觉 token，导致推理计算开销高昂。视觉 token 剪枝可以降低这一成本，但许多方法仅针对单轮推理。在多轮交互中，用户可能会针对同一图像提出不同的问题。复用为第一个问题剪枝得到的缓存可能会阻碍对后续所需信息的访问，而重新计算视觉上下文则会造成重复计算。我们提出了 REFILL，这是一种无需训练的方法，它将首次回答的计算与可复用的视觉键值（KV）缓存准备工作分离开来。REFILL 在视觉编码之前应用分辨率校正的像素剪枝，并在语言模型的中间层为第一个答案选择与问题相关的 token。此后，它从存储的隐藏状态中补全保留 token 池的上层 KV 缓存，使后续问题能够选择不同的 token 子集。在 InternVL3 的六个基准测试中……

    arXiv:2612.14464v1 Announce Type: cross  Abstract: High-resolution vision-language models process numerous visual tokens, making inference computationally expensive. Visual token pruning reduces this cost, but many methods focus on single-turn inference. In multi-turn interactions, users may ask different questions about the same image. Reusing a cache pruned for the first question may prevent access to information needed later, while recomputing the visual context incurs repeated computation. We propose REFILL, a training-free method that separates first-answer computation from reusable visual key-value (KV) cache preparation. REFILL applies resolution-corrected pixel pruning before visual encoding and selects question-relevant tokens at an intermediate language-model layer for the first answer. Afterward, it completes the retained pool's upper-layer KV cache from stored hidden states, allowing subsequent questions to select different subsets. Across six benchmarks on InternVL3, Inter
    
[^58]: FINCH 2.0：对话式金融Text-to-SQL中“知时不答”的决策能力

    FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL

    [https://arxiv.org/abs/2612.14463](https://arxiv.org/abs/2612.14463)

    本文提出FINCH 2.0——一个大规模对话式金融Text-to-SQL基准，首次将每轮“回答、请求澄清或拒绝”的决策与复合查询及对抗性变体相结合，并发现开源模型虽能可靠拒绝无法回答的问题，却很少主动请求澄清。

    

    大语言模型在单轮text-to-SQL任务上表现良好，但在多轮、含糊或分析复杂的问题上性能会下降。现有的基准测试将这些能力分开测试，没有任何一个将“每轮决定回答、请求澄清还是拒绝”的决策与复合查询以及同一轮次的对抗性变体结合起来。我们在金融领域填补了这一空白。在大语言模型撰写任何文本之前，一个种子规划器（seeded planner）先固定每段对话的结构，覆盖六个系列中的43个协议，从而构建出FINCH 2.0：涵盖7个金融垂直领域的16个数据库，包含469个表、3,674个列、13,024段对话和176,860个轮次，其中158,118个是可回答的问题-SQL对。自动化检查验证每一轮次，七位领域专家对1,287个抽样轮次中的86.0%评为完全正确（测试集划分中为95.7%）。在一个包含2,400段对话的测试集上，三个开源权重模型能够可靠地拒绝无法回答的问题（召回率89.5-95.3%），但仅在34.9……

    arXiv:2612.14463v1 Announce Type: cross  Abstract: Large language models perform well on single-turn text-to-SQL but degrade on multi-turn, ambiguous, or analytically complex questions. Existing benchmarks test these capabilities separately, and none combines a per-turn decision to answer, ask for clarification, or refuse with compound queries and adversarial variants of the same turns. We address this gap in finance. A seeded planner fixes each conversation's structure over 43 protocols in six series before an LLM writes any text, yielding FINCH 2.0: 16 databases in 7 financial verticals, with 469 tables, 3,674 columns, 13,024 conversations, and 176,860 turns, of which 158,118 are answerable question-SQL pairs. Automated checks validate every turn, and seven domain experts rate 86.0% of 1,287 sampled turns fully correct (95.7% in the test split). On a 2,400-conversation test split, three open-weight models refuse unanswerable questions reliably (recall 89.5-95.3%) but ask on only 34.9
    
[^59]: 基于CTC的词元到帧知识蒸馏用于端到端语音翻译

    CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation

    [https://arxiv.org/abs/2612.14442](https://arxiv.org/abs/2612.14442)

    该论文提出一种基于CTC对齐的词元到帧跨模态知识蒸馏框架，将文本词元与语音帧细粒度对齐，从而实现从文本编码器到语音编码器的细粒度语义知识迁移，提升端到端语音翻译效果。

    

    端到端语音翻译（ST）依赖语音编码器来捕获用于目标语言生成的语义信息。尽管预训练语音编码器能提供强大的声学表征，但与在大规模文本数据上训练的文本编码器相比，它们通常包含较少的语义知识。从文本编码器进行知识蒸馏（KD）为将这类知识迁移到语音编码器提供了一种有前景的方法。然而，由于语音帧与文本词元之间缺乏细粒度对齐，现有方法主要依赖序列级表征，并丢弃了词元级的语义特征。在这项工作中，我们提出了一种用于语音翻译的基于CTC的词元到帧跨模态知识蒸馏框架。我们利用由连接主义时序分类（CTC）导出的对齐概率将文本词元与语音帧对齐，随后引入帧级知识蒸馏目标以实现细粒度的语义知识迁移，并进一步将其与……相结合（原文在此处截断）。

    arXiv:2612.14442v1 Announce Type: cross  Abstract: End-to-End Speech Translation (ST) relies on speech encoders to capture semantic information for target-language generation. Although pre-trained speech encoders provide strong acoustic representations, they often contain less semantic knowledge than text encoders trained on large-scale text data. Knowledge Distillation (KD) from text encoders offers a promising approach to transfer such knowledge to speech encoders. However, existing methods mainly rely on the sequence-level representations and discard token-level semantic features due to the lack of fine-grained alignment between speech frames and text tokens. In this work, we propose a CTC-based token-to-frame cross-modal KD framework for ST. We use alignment probabilities derived from Connectionist Temporal Classification (CTC) to align text tokens with speech frames. We then introduce a frame-level KD objective for fine-grained semantic knowledge transfer and further combine it wi
    
[^60]: 相同的检查点，不同的判定：对遗忘评估方式的审计

    Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

    [https://arxiv.org/abs/2612.14433](https://arxiv.org/abs/2612.14433)

    该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。

    

    诸如TOFU之类的机器遗忘基准在统计检验无法将模型与从未见过该数据的模型区分开来时，便宣布该模型已经“遗忘”了某些数据。这样的判定本不应依赖于检验读取了模型输出的多少内容，但实际上却存在这种依赖。在官方评估器的输出上，当读取全部二十位待遗忘作者时，TOFU发布的NPO检查点未能通过测试；而当读取几乎任意两位作者时（190对中的189对），它却能通过测试。在全部398个公开的TOFU检查点上，以及在FIUBench上，较小的评估会通过那些被较大评估拒绝的模型，反之则不然。遗忘本质上是一种等价性主张，然而这些基准却在检验未能发现差异时便推定遗忘成立；举证责任落在了评估上，而评估看到的越少，它判定的“遗忘”就越多。我们进一步确认了这一解释的三个预测：只有将不显著检验视为通过的规则会随评估规模缩小而放宽；携带这种规则的……

    arXiv:2612.14433v1 Announce Type: cross  Abstract: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rul
    
[^61]: ProofKV：将完整证据链编译为可复用KV记忆的结构化证据问答方法

    ProofKV: Compiling Complete Evidence Chains into Reusable KV Memory for Structured-Evidence QA

    [https://arxiv.org/abs/2612.14415](https://arxiv.org/abs/2612.14415)

    ProofKV通过一次性构建可复用证据索引并组装完整证据链进行KV预填充，突破了传统逐token独立打分的局限，在相同token预算下于结构化证据问答任务上大幅超越现有压缩方法（最高提升19.33 F1）。

    

    KV缓存淘汰与提示压缩技术通过逐个对token、文本块或注意力头打分，来决定长上下文模型保留哪些内容。然而多跳问题打破了这一假设：答案需要证据链中的每一环。在MuSiQue数据集上，SnapKV虽然在其缓存中保留了90.5%的黄金证据token，但F1得分仅为14.3——因为没有任何缓存能持有完整的证据链。ProofKV将文档一次性读入一个可复用的证据索引，用一个小型打分器为每个问题组装证据链，并仅在符合KV字节预算的链条范围内对解码器进行预填充。在留出的MuSiQue测试集（n=500）上，46.0%的问题在512 token预算下保留了完整的黄金证据链，而同一打分器独立排序文本片段时仅为27.0%。在五个结构化证据问答任务、两个解码器以及严格的128/256/512 token上限设置下，ProofKV在所有组合中均为最佳的紧凑方法：在相同token数量下，比使用同一打分器的独立排序高出13.32 F1，比LLMLingua-2高出19.33 F1。

    arXiv:2612.14415v1 Announce Type: new  Abstract: KV-cache eviction and prompt compression decide what a long-context model keeps by scoring tokens, chunks, or heads one at a time. Multi-hop questions break that assumption: the answer needs every link of an evidence chain. On MuSiQue, SnapKV keeps 90.5% of gold-evidence tokens across its caches yet answers at 14.3 F1: no cache holds a complete chain. ProofKV reads a document once into a reusable evidence index, composes evidence chains for each question with a small scorer, and prefills the decoder only over the chains that fit a KV-byte budget. On a held-out MuSiQue test (n=500), 46.0% of questions keep a complete gold chain at 512 tokens, against 27.0% when the same scorer ranks spans independently. On five structured-evidence QA tasks with two decoders and exact 128/256/512-token caps, ProofKV is the best compact method in every cell: +13.32 F1 over same-scorer independent ranking and +19.33 over LLMLingua-2 at identical token counts
    
[^62]: 描绘不等于理解：基于IRIS框架的习语图像生成诊断性评估

    Depiction Is Not Understanding: Diagnostic Evaluation of Idiom Image Generation with the IRIS Framework

    [https://arxiv.org/abs/2612.14410](https://arxiv.org/abs/2612.14410)

    该论文提出可解释评估框架IRIS和多语言习语图像数据集MIRAGE，通过将比喻证据与字面描绘分离，诊断文生图模型是否真正理解习语的比喻含义，而非仅仅描绘其字面内容。

    

    针对不熟悉习语所生成的图像可能仅描绘其字面内容，而几乎无法为恢复预期的比喻含义提供依据。这造成了测量目标的不匹配：通用的图像-文本指标可能会奖励字面对应，却无法评估预期含义的恢复能力。我们提出了IRIS（通过可解释语义评估实现习语恢复），这是一个可解释的框架，它将比喻证据与字面描绘相分离，通过仅基于文本的可分解性对字面证据进行门控，并纳入了评价极性兼容性。其主要标量指标D_fig可在需要单一分数时概括整体性能。我们还构建了MIRAGE，这是一个包含英语、日语和中文习语以及来自六个文生图模型生成图像的多语言资源。使用冻结的Qwen3.5-4B评估器，我们在两项分数盲测的英文研究中评估了IRIS。在提供定义的评分研究中，D_fig取得……（原文摘要在此处截断）

    arXiv:2612.14410v1 Announce Type: new  Abstract: Images generated for unfamiliar idioms may depict their literal content while providing little evidence for recovering the intended figurative meaning. This creates a measurement-target mismatch: generic image--text metrics may reward literal correspondence without evaluating intended-meaning recovery. We introduce IRIS (Idiom Recovery through Interpretable Semantic Evaluation), an interpretable framework that separates figurative evidence from literal depiction, gates literal evidence by text-only decomposability, and incorporates evaluative-polarity compatibility. Its primary scalar, $D_{\mathrm{fig}}$, summarizes performance when one score is needed. We also construct MIRAGE, a multilingual resource of English, Japanese, and Chinese idioms and images from six text-to-image generators. Using a frozen Qwen3.5-4B evaluator, we assess IRIS in two score-blind English studies. In a definition-provided rating study, $D_{\mathrm{fig}}$ achiev
    
[^63]: 语言模型能否学会何时进行标量含义推理？

    Can Language Models Learn When to Draw Scalar Implicatures?

    [https://arxiv.org/abs/2612.14399](https://arxiv.org/abs/2612.14399)

    该论文通过构建话语不变、仅改变说话者知识的对比数据集，发现平衡与反事实训练能让语言模型学会有选择性地进行标量含义推理，但这种选择性在面对访问线索变化时无法可靠泛化。

    

    近期的研究通过训练语言模型进行语用推理，例如将“some（一些）”理解为“并非全部”，并报告称模型进行此类推理的频率有所提高。我们测试的是：训练是否也能教会模型在何种情况下不应进行此类推理。我们研究标量含义——其解读取决于说话者的知识状态——并构建了一个对比数据集，其中话语保持不变，只有说话者的知识发生变化。我们在多达六种训练条件下微调了四个模型（Qwen3 1.7B、4B、8B 以及 OLMo-2 7B），训练条件包括反事实理由和带有匹配对照的最小对立对，并在移除了训练数据表面线索的迁移集上进行测试。我们发现，平衡训练和反事实训练使每个模型在保留场景中都具有选择性，但当访问线索发生变化时，这种选择性无法可靠地泛化。当访问描述提到第二组对象时，平均选择性降至30%以下。

    arXiv:2612.14399v1 Announce Type: new  Abstract: Recent work trains language models to draw pragmatic inferences, such as reading "some" as "not all", and reports that they draw them more often. We test whether training also teaches models when such an inference is not warranted. We study scalar implicature, whose interpretation depends on the speaker's knowledge, and build a contrast set in which the utterance stays fixed and only the speaker's knowledge changes. We fine-tune four models (Qwen3 1.7B, 4B and 8B and OLMo-2 7B) under up to six training conditions, including counterfactual rationales and minimal pairs with matched controls, and test them on transfer sets that remove the surface cues of the training data. We find that balanced and counterfactual training make every model selective on held-out scenarios, but this selectivity does not generalize reliably when access cues change. When the access description mentions a second set of objects, mean selectivity falls below 30% in
    
[^64]: AuthorityKV：防止 KV-Cache 压缩中的权限反转

    AuthorityKV: Preventing Authority Reversals in KV-Cache Compression

    [https://arxiv.org/abs/2612.14376](https://arxiv.org/abs/2612.14376)

    论文揭示了 KV-Cache 压缩会导致模型放弃高权限指令而遵循低权限冲突指令的“权限反转”问题，并提出免训练的 AuthorityKV 规则，通过优先保留高权限片段、优先驱逐低权限片段来防止这一问题。

    

    KV-Cache 压缩会保留评分器认为最新或最显著的提示词 token，并驱逐其余部分。但提示词并不是一个扁平的 token 列表：系统与开发者指令必须优先于来自用户、工具和检索文档的冲突文本。我们证明，压缩可能会悄然破坏这种层级秩序。在压缩导致的权限反转中，使用完整缓存时遵循主导指令的模型，一旦缓存被压缩，就会转而遵循冲突的、低权限的指令。在三个指令微调模型上，三种广泛使用的压缩器使未压缩模型原本答对的 7,200 个决策中的 2,055 个发生了反转。AuthorityKV 是一种免训练的规则，可在预算不变的情况下插入任何基于评分的压缩器：受保护的片段优先保留，被降级的片段优先驱逐，其余内容由原始评分器排序。仅需利用编排器已持有的聊天角色和来源信息（原文在此处截断）。

    arXiv:2612.14376v1 Announce Type: new  Abstract: KV-cache compression keeps the prompt tokens a scorer finds most recent or most salient and evicts the rest. But a prompt is not a flat list of tokens: system and developer instructions must override conflicting text from users, tools, and retrieved documents. We show that compression can silently break this order. In a compression-induced authority reversal, a model that follows the governing instruction with its full cache follows the conflicting, lower-authority instruction once the cache is compressed. Across three instruction-tuned models, three widely used compressors reverse 2,055 of 7,200 decisions that the uncompressed models get right. AuthorityKV is a training-free rule that plugs into any score-based compressor at an unchanged budget: protected spans are kept first, demoted spans are evicted first, and the original scorer ranks everything in between. With only the chat roles and source provenance an orchestrator already holds
    
[^65]: 弥合大语言模型中心理理论与行动之间的差距

    Bridging the Gap between Theory of Mind and Action in LLMs

    [https://arxiv.org/abs/2612.14374](https://arxiv.org/abs/2612.14374)

    论文提出ToMA基准以揭示大语言模型中心理理论推断与行动选择之间的“知行差距”，并证明在行动选择中显式引入ToM信息的引导策略能有效缓解这一差距。

    

    尽管大语言模型（LLM）在心理理论（ToM）任务中展现出令人印象深刻的能力，但如何将这种社会理解转化为策略性行动仍是一个关键挑战。本文研究了ToM的“知行差距”，即模型能够推断他人的心理状态，却无法选择与这些推断一致的行动。为了评估这种差异，我们提出了心理理论到行动基准，这是一个统一框架，用于在多样化的合作与竞争场景中分析社会推理与决策之间的联系。我们的实证分析表明，正确的ToM信息并不总能转化为策略性行为，揭示了推理与行动脱节的失败模式。我们进一步提出了ToM引导策略，在行动选择过程中使ToM信息显式化。在多种模型和场景中，这些策略都有助于缓解该差距，表明社会智能……

    arXiv:2612.14374v1 Announce Type: cross  Abstract: While Large Language Models (LLMs) demonstrate impressive capabilities in Theory of Mind (ToM) tasks, translating this social understanding into strategic action remains a critical challenge. In this paper, we study the ToM Knowing-Doing Gap, where models infer the mental states of others yet fail to select actions consistent with those inferences. To evaluate the discrepancy, we introduce the Theory of Mind-to-Action (ToMA) benchmark, a unified framework for analyzing the link between social reasoning and decision making in diverse cooperative and competitive scenarios. Our empirical analysis shows that correct ToM information does not always translate into strategic behavior, revealing failure modes where reasoning is decoupled from action. We further propose ToM-guided strategies that make ToM information explicit during action selection. Across models and scenarios, these strategies help mitigate the gap, suggesting that social int
    
[^66]: 跨语言的情感激活引导：共享几何结构、一致性、迁移与副作用

    Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects

    [https://arxiv.org/abs/2612.14333](https://arxiv.org/abs/2612.14333)

    该研究发现大语言模型中的情感激活引导可以跨语言迁移——语言间共享的情感几何结构使得非母语（如英语）的情感向量在孟加拉语、印地语、斯瓦希里语等低资源语言上也能达到甚至超过母语向量的引导效果，且不改变输出语言。

    

    大型语言模型将情感表示为线性方向，这些方向既能识别文本中的情感，也能引导文本生成。沿着这些方向引导模型激活可以控制模型回复的情感基调，但此前主要只在英语中进行过测试。情感表示在不同语言之间是共享的，然而这种共享结构能否实现跨语言引导仍未得到验证，尤其是对于低资源语言。我们在五个开放权重模型上研究了这一问题，从以英语、西班牙语、中文、印地语、孟加拉语和斯瓦希里语为母语创作的故事中提取了20种情感对应的向量。研究发现，情感引导在所有测试的语言对之间均能迁移，且不会改变输出语言：非母语向量可达到母语向量引导效果的61%至131%，其中英语向量在孟加拉语、印地语和斯瓦希里语文本上与母语向量表现相当甚至更优。这种跨语言迁移伴随着一种能够反映引导行为的共享情感几何结构。

    arXiv:2612.14333v1 Announce Type: cross  Abstract: Large language models represent emotions as linear directions that identify emotions in text and steer generation. Steering activations along these directions controls the emotional tone of model responses, but has been tested mainly in English. Emotion representations are shared across languages, yet whether this shared structure enables cross-lingual steering remains untested, particularly for low-resource languages. We investigate this question across five open-weight models, extracting vectors for 20 emotions from stories written natively in English, Spanish, Chinese, Hindi, Bangla and Swahili. Emotion steering transfers across all tested language pairs without changing the output language: non-native vectors achieve 61-131% of the native steering effect, with English vectors matching or outperforming native vectors on Bangla, Hindi and Swahili text. This transfer accompanies a shared emotion geometry that tracks steering behaviour
    
[^67]: 易于重建，难以生成：衡量语音生成目标的可写性

    Easy to Reconstruct, Hard to Generate: Measuring the Writability of Speech Generation Targets

    [https://arxiv.org/abs/2612.14317](https://arxiv.org/abs/2612.14317)

    该论文提出“可写性”这一新的评价指标，发现固定预算下语音生成器在语音LLM的音频编码器空间中最容易生成，语义S3标记次之，离散的编解码器标记最难生成，而离散性正是编解码器标记生成困难的主要根源。

    

    语音生成器通常建立在以音频重建保真度为标准挑选的表示之上：声学编解码器标记或语义语音标记。我们主张第二个准则：在固定预算下训练的生成器能有多接近该表示自身的重建参考，我们称之为“可写性”。我们在相同的数据、架构、训练步数和音频曝光量条件下，训练同一个350M参数的自回归说话模型来“书写”十种目标。在重建参考相差不超过0.4个CER点的条件下，跨两个训练种子，长篇中文和英文回复上的可写性差距为：语音LLM的音频编码器空间（在其投影器之前或之后）为+0.4至0.8点，匹配帧率的语义S3标记为+1.9点，编解码器标记为+2.9点。离散性是编解码器差距的主要原因：对同一编解码器的连续潜变量进行回归并用同一解码器渲染，可将差距降至+0.9至1.2点，尽管独立重……（摘要原文在此处截断）

    arXiv:2612.14317v1 Announce Type: new  Abstract: Speech generators are usually built on representations chosen for how faithfully they reconstruct audio: acoustic codec tokens or semantic speech tokens. We argue for a second criterion: how close a generator trained under a fixed budget gets to the representation's own reconstruction reference, which we call writability. We train the same 350M autoregressive talker, with the same data, architecture, steps and audio exposure, to write ten targets. With reconstruction references within 0.4 CER points, the writability gap on long Chinese and English replies is +0.4-0.8 points for the audio encoder space of a speech LLM (before or after its projector), +1.9 for semantic S3 tokens at a matching frame rate, and +2.9 for codec tokens, across two training seeds. Discreteness accounts for a large part of the codec's gap: regressing the continuous latent of the same codec, rendered by the same decoder, lowers it to +0.9-1.2, though independent re
    
[^68]: 定价，而非抹除：一种推广逐Token归一化的幅度预算

    Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization

    [https://arxiv.org/abs/2612.14305](https://arxiv.org/abs/2612.14305)

    论文揭示了Transformer逐Token归一化因抹除幅度信息而使激活异常值无界增长、进而导致低比特量化崩溃的机理，证明该病态源于异常值的极端幅度而非注意力功能本身，并据此提出用“幅度预算”为幅度定价以取代抹除的通用归一化方案。

    

    标准Transformer在每个块的输入处对每个token独立进行归一化，通过将token投影到固定半径的超球面上而丢弃了幅度信息。我们证明，这一事实上的行业标准只是更广泛设计空间中一个退化且隐性昂贵的角落。在读取端抹除幅度使其不被训练损失所“定价”，因此优化器会将一个无界的激活异常值“停放”在因果注意力的结构性不动点处。我们对参数量高达32B的公开模型检查点的调查发现，所有在残差写入端不做归一化约束的模型中都存在这些异常值，而所有对该写入进行约束的模型都保持在该范围之内。它们正是导致朴素低比特量化崩溃的元凶。至关重要的是，我们证明这一病态现象与注意力的功能需求是可分离的：量化失败由异常值的极端幅度所驱动，而非由其位置所获得的注意力所驱动。为解决这一问题，我们提出……（原文摘要至此截断）

    arXiv:2612.14305v1 Announce Type: cross  Abstract: Standard transformers normalize each token independently at the block input, discarding amplitude information by projecting tokens onto a fixed-radius hypersphere. We demonstrate that this de facto industry standard is a degenerate, silently expensive corner of a broader design space. Erasing amplitude at the read leaves it unpriced by the training loss, so the optimizer parks an unbounded activation outlier at a structural fixed point of causal attention. Our survey of public checkpoints up to 32B parameters finds these outliers in every model that leaves the residual write unnormalized, while every model that constrains it stays below that range. They are precisely what causes naive low-bit quantization to collapse. Crucially, we show the pathology is separable from attention's functional requirements: quantization failure is driven by the outlier's extreme amplitude, not by the attention its position receives. To address this, we pr
    
[^69]: 正中矢状面语音产生实时MRI中的喉部分割

    Larynx segmentation in mid-sagittal speech production real-time MRI

    [https://arxiv.org/abs/2612.14291](https://arxiv.org/abs/2612.14291)

    本研究提出了基于Mask2Former的正中矢状面语音产生实时MRI喉部分割与分析流程，证明每位参与者33-79个标注即可达到足够的分割性能，并能有效捕捉包括音高控制与喉部收缩在内的喉部时空动态。

    

    喉部运动的时空动态与协调机制至今尚未得到充分刻画。本研究提出了一种基于Mask2Former的正中矢状面语音产生实时MRI喉部分割与分析流程，将监督学习与半监督精化相结合。结果表明，在使用5%边际增益阈值的情况下，每位参与者仅需33-79个标注（占794个训练样本/6名参与者的25-60%）即可获得足够的分割性能；超过此阈值的额外标注带来的收益递减。半监督学习带来了适度的改进，但有时会降低性能，且无法达到全监督方法的性能上限。一项针对汉语普通话声调的语音学示例研究表明，正中矢状面语音产生实时MRI能够捕捉喉部运动的时空动态，包括内在与外在的音高控制机制以及喉部收缩机制。

    arXiv:2612.14291v1 Announce Type: new  Abstract: The spatiotemporal dynamics and coordination of laryngeal movements remain incompletely characterized. This study introduces a larynx segmentation and analysis pipeline for mid-sagittal speech production real-time MRI using Mask2Former, combining supervised learning with semi-supervised refinement. Our results suggest sufficient segmentation performance with 33-79 annotations per participant (25-60% of 794 training samples / 6 participants) using a 5% marginal gain threshold. Additional annotations beyond this yield diminishing returns. Semi-supervised learning achieves modest improvements but sometimes degrades performance and cannot reach the fully supervised upper bound. Results from a sample phonetic study on Mandarin tones demonstrate the capability of mid-sagittal speech production real-time MRI to capture spatiotemporal laryngeal dynamics, including both intrinsic and extrinsic pitch control and laryngeal constriction mechanisms. 
    
[^70]: 布局复杂度无法预测抽取损失：一项面向小型与大型语言模型路由信号的预注册测试

    Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models

    [https://arxiv.org/abs/2612.14284](https://arxiv.org/abs/2612.14284)

    该预注册研究表明，文档布局复杂度评分（如MSRI）并不能预测廉价文本抽取是否会造成内容损失，因此不适合作为在小型语言模型与更大模型之间进行路由的信号。

    

    文档处理流水线可以通过对每个PDF进行路由来节省推理成本：如果其文本能够被干净地抽取出来，纯文本抽取配合一个小型语言模型（SLM）即可处理；否则则交给OCR、视觉-语言模型（VLM）或更大的模型。路由信号必须在推理之前计算，且相对于它所节省的推理成本而言开销要足够小。一个自然的选择是文档在结构上呈现出的复杂程度。我们测试了该信号是否能预测廉价的文本抽取是否会丢失内容。我们构建了一个五级评分标准，标注者仅凭可见版面判断文档对自动化抽取的难度，并对来自五个文档家族的90个原生数字PDF进行了双重标注（首轮独立评分的加权Cohen's kappa = 0.56）。MSRI（多模态结构丰富度指数，Multimodal Structural Richness Index）是一个通过pdfplumber在CPU上计算的闭式布局评分，每篇文档的中位数计算耗时为0.8秒，其留一法kappa达到0.38，在统计上与……（注：原文摘要至此被截断）

    arXiv:2612.14284v1 Announce Type: new  Abstract: A document pipeline can save on inference by routing each PDF. If its text extracts cleanly, plain text extraction and a small language model (SLM) can handle it; if not, it goes to OCR, a vision-language model (VLM) or a larger model. The routing signal has to be computed before inference and cost little next to the inference it saves. A natural choice is how structurally complex a document looks. We test whether that signal predicts whether cheap text extraction will lose content. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 born-digital PDFs from five document families (weighted Cohen's kappa = 0.56 on a first independent pass). MSRI (Multimodal Structural Richness Index), a closed-form layout score computed with pdfplumber in a median 0.8 s per document on a CPU, reaches leave-one-out kappa = 0.38, statistically tied 
    
[^71]: AtFree：面向长上下文大语言模型推理的预填充前证据选择

    AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference

    [https://arxiv.org/abs/2612.14279](https://arxiv.org/abs/2612.14279)

    AtFree提出了一种无需目标模型注意力信号、隐藏状态或KV缓存内容的输入侧证据选择方法，在预填充之前移除低效用上下文，从而加速长上下文LLM推理。

    

    arXiv:2612.14279v1 公告类型：cross 摘要：长上下文大语言模型（LLM）正日益被用于与大型文档集合交互，包括报告、研究论文和检索到的文档。然而，在生成第一个token之前，仅解码器架构的LLM必须在预填充阶段处理完整的提示词，这使得长输入的处理既缓慢又昂贵。现有的输入侧选择器在证据稀疏且分散的情况下，往往独立地对长上下文块进行评分，而键值缓存剪枝则依赖于目标模型的状态，这些状态只有在相应token被处理之后才可用。我们提出了AtFree，一种无需注意力的输入侧选择器：它在预填充之前移除低效用上下文，而无需使用目标模型的注意力信号、隐藏状态或KV缓存内容。随后，未经修改的LLM使用原生注意力机制处理保留的上下文。AtFree首先构建一个高召回率的块池，然后在剩余预算下组合互补的文本片段……

    arXiv:2612.14279v1 Announce Type: cross  Abstract: Long-context large language models (LLMs) are increasingly used to interact with large document collections, including reports, research papers, and retrieved documents. Yet before generating the first token, a decoder-only LLM must process the full prompt during prefill, making long inputs slow and costly. Existing input-side selectors often score long-context chunks independently despite sparse and dispersed evidence, while key--value (KV) cache pruning operates on target-model states that become available only after the corresponding tokens have been processed. We introduce AtFree, an attention-free input-side selector: it removes low-utility context before prefill without using target-model attention signals, hidden states, or KV-cache contents. The unmodified LLM then processes the retained context with native attention. AtFree first forms a high-recall chunk pool and then composes complementary spans under the remaining budget us
    
[^72]: FreeGround：基于高斯混合模型统一3D自由空间与物体定位

    FreeGround: Unifying 3D Free-Space and Object Grounding with Gaussian Mixture Models

    [https://arxiv.org/abs/2612.14271](https://arxiv.org/abs/2612.14271)

    提出FreeGround多模态大语言模型，通过预测三维高斯混合密度，首次从多视角图像中统一实现自由空间、表面和物体的三维定位。

    

    将自然语言在三维空间中进行定位是具身智能、增强现实及其他计算机视觉应用的关键支撑技术。然而，现有的三维定位方法大多只关注物体，无法对自由空间和表面进行定位（例如“沙发后面的空间”），而这对于搜索、清洁和物体放置等任务至关重要。少数针对自由空间定位的方法只能在单张图像中预测点，因此无法对遮挡之外的区域进行推理。我们提出了FreeGround，这是一个多模态大语言模型，通过预测场景上的三维高斯混合密度，能够从多视角图像中统一实现自由空间、表面和物体的三维定位。为了训练FreeGround，我们基于已标注的三维扫描数据构建了一个可扩展的数据生成流水线，并创建了一个包含320万条问题-密度对的数据集。在大量实验中，我们展示了FreeGround为三维自由空间定位、物体定位和二维指向提供了统一的解决方案。

    arXiv:2612.14271v1 Announce Type: cross  Abstract: Grounding natural language in 3D space is a key enabler for embodied intelligence, augmented reality, and other computer vision applications. Yet 3D grounding methods mostly focus on objects, and fail to ground free space and surfaces (e.g., "the space behind the sofa"), which are crucial for search, cleaning, and object placement tasks. The few methods for free-space grounding predict points in a single image, thus failing to reason beyond occlusions. We present FreeGround, a multi-modal large language model that unifies grounding of free space, surfaces, and objects in 3D from multi-view images, by predicting a 3D Gaussian mixture density over the scene. To train FreeGround, we build a scalable data generation pipeline over annotated 3D scans and create a dataset of 3.2M question-density pairs. In extensive experiments, we show that FreeGround provides a unified solution for 3D free-space grounding, object grounding, and 2D pointing.
    
[^73]: 方差感知序列策略优化

    Variance-Aware Sequence Policy Optimization

    [https://arxiv.org/abs/2612.14253](https://arxiv.org/abs/2612.14253)

    该论文提出VA-SPO动态强化学习框架，利用策略比率方差作为实时置信度监控器，以方差感知的非对称动态裁剪机制取代静态裁剪约束，解决了现有算法忽视任务难度差异的“静态困境”，从而在复杂任务上保留更多探索、在简单任务上抑制噪声更新。

    

    通过强化学习激发视觉语言模型（VLM）的复杂视觉推理能力极具挑战性，原因在于多模态提示存在极端的异质性。现有的策略优化算法（如DAPO和GSPO）从根本上依赖静态机制来约束策略更新。我们将此识别为一个关键的“静态困境”：对所有提示应用完全相同的裁剪范围，完全忽略了任务难度的剧烈变化。因此，这种僵化的边界会截断复杂任务上宝贵的探索，同时又无法抑制较简单任务上的噪声更新。为解决这一问题，我们提出了方差感知序列策略优化（VA-SPO），这是一个动态强化学习框架，用方差感知的非对称裁剪机制取代了僵化的约束。VA-SPO利用策略比率方差（σ_r）作为实时置信度监控器，动态扩展正优势样本的上裁剪边界……（摘要原文在此处截断）

    arXiv:2612.14253v1 Announce Type: cross  Abstract: Eliciting complex visual reasoning capabilities in VLMs via Reinforcement Learning is uniquely challenging due to the extreme heterogeneity of multimodal prompts. Existing policy optimization algorithms such as DAPO and GSPO fundamentally rely on static mechanisms to constrain policy updates. We identify this as a critical \textit{Static Dilemma}: applying the exact same clipping range across all prompts completely ignores the drastic variations in task difficulty. Consequently, this rigid boundary truncates valuable exploration on complex tasks, while failing to suppress noisy updates on simpler ones. To address this, we propose Variance-Aware Sequence Policy Optimization (VA-SPO), a dynamic RL framework that replaces rigid constraints with a variance-aware, asymmetric clipping mechanism. Utilizing Policy Ratio Variance ($\sigma_r$) as a real-time confidence monitor, VA-SPO dynamically expands the upper clipping bound for positive adv
    
[^74]: BadCarrier：利用GraphRAG检索接口进行提示注入攻击

    BadCarrier: Exploiting GraphRAG Retrieval Interfaces for Prompt Injection

    [https://arxiv.org/abs/2612.14246](https://arxiv.org/abs/2612.14246)

    该论文发现GraphRAG检索中“获得检索相关性的图对象与最终暴露给大模型的文本可以不一致”这一结构性漏洞，并提出BadCarrier攻击，通过在同一文档中共置查询对齐的路由块和提示块，实现查询感知的黑盒文档注入式提示攻击。

    

    图检索增强生成（GraphRAG）可能会暴露并非因查询相关性而被排序的源文本。以往针对传统RAG的攻击主要针对段落检索或答案生成阶段，而针对GraphRAG的攻击通常以图知识或推理为目标。通过将GraphRAG检索形式化为“查询到图的映射、图传播、图到文本的投影”三个阶段，我们发现了一种结构性的提示注入漏洞：获得检索相关性的图对象不一定是暴露给大语言模型（LLM）的文本。该漏洞允许从路由块中提取的与查询对齐的条目获得图访问权限并传播相关性，而投影阶段则会将其共享的携带提示注入内容的文档返回给答案生成器。为利用这一漏洞，我们设计了BadCarrier——一种查询感知的黑盒文档注入攻击，它在单个文档中同时放置与查询对齐的路由块和提示块。

    arXiv:2612.14246v1 Announce Type: new  Abstract: Graph Retrieval-Augmented Generation (GraphRAG) can expose source text that was not itself ranked for query relevance. Prior attacks on conventional RAG target passage retrieval or answer generation, while attacks on GraphRAG typically target graph knowledge or reasoning. By formalizing GraphRAG retrieval as query-to-graph mapping, graph propagation, and graph-to-text projection, we identify a structural prompt-delivery vulnerability: the graph object that earns retrieval relevance need not be the text exposed to the large language model (LLM). The vulnerability allows query-aligned entries extracted from a routing block to gain graph access and propagate relevance, while projection returns their shared prompt-bearing document to the answer generator. To exploit this vulnerability, we design BadCarrier, a query-aware black-box document-injection attack that co-locates a query-aligned routing block and a prompt block in one document. Acro
    
[^75]: 多少次失败才能让问题变难？采样感知的失败过滤式基准构建

    How Many Failures Make a Problem Hard? Sampling-Aware Filter-by-Failure Benchmark Construction

    [https://arxiv.org/abs/2612.14233](https://arxiv.org/abs/2612.14233)

    该论文提出“残余准确率”指标来量化失败过滤式基准构建的有效性，发现单次失败过滤远不足以筛出真正的难题，并证明n次失败后的残余准确率等于pass@k曲线的离散风险率，从而可用无偏pass@k估计之比或零膨胀Beta-binomial拟合来无公式地预测所需失败采样次数。

    

    构建困难基准的一种常见做法是只保留参考模型失败的问题。当模型通过采样生成答案时，单次失败只是弱证据：在四个开放权重模型和最多2,400道整数答案数学问题上，在大多数失败源于截断的4k-8k token预算下，参考模型在保留题目集合上用新尝试测得的准确率（我们称之为“残余准确率”）在混合题池上仍达15-24%（某一模型在MATH-500上单独为34%），而四次失败尝试后残余准确率降至4-5%（10%）。在低于评估token预算的条件下进行过滤会提高残余准确率：在4k token预算下经历一次失败尝试后，两个思考型模型在8k token下的得分达41-45%。在n次失败尝试之后，残余准确率就是pass@k曲线的离散风险率，因此可以通过无偏pass@k估计值之比或零膨胀Beta-binomial（ZIBB）拟合来估计；在来自新随机种子的新尝试上（三个模型），无公式估计值与实测值的误差在0.006以内。

    arXiv:2612.14233v1 Announce Type: cross  Abstract: A common way to build a hard benchmark is to keep only problems a reference model fails. When the model samples its answers, one failure is weak evidence: on four open-weight models and up to 2,400 integer-key math problems, at 4k-8k token budgets where most failures are truncations, the reference model's accuracy on the kept set with fresh attempts, which we call the residual accuracy, is still 15-24% on mixed pools (34% for one model on MATH-500 alone), and four failed attempts leave 4-5% (10%). Filtering below the evaluation token budget raises it: after one failed attempt at 4k tokens, the two thinking models score 41-45% at 8k. After $n$ failed attempts the residual accuracy is the discrete hazard of the pass@$k$ curve, so it can be estimated by a ratio of unbiased pass@$k$ estimates or a zero-inflated Beta-binomial (ZIBB) fit; on fresh attempts from a new seed (three models) the formula-free estimates are within 0.006 of the meas
    
[^76]: 从耦合到自适应：面向掩码扩散语言模型的代理引导测试时解码

    From Coupling to Adaptation: Proxy Guided Test-Time Decoding for Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.14222](https://arxiv.org/abs/2612.14222)

    该论文将掩码扩散语言模型的生成误差分解为预测误差与选择误差，并引入可观测的代理指标来解释调度器排名在不同配置下的不稳定性，从而实现代理引导的自适应测试时解码。

    

    掩码扩散语言模型通过每步揭示若干个标记来生成文本，因此其输出质量取决于解掩码调度器，即决定每一步揭示哪些位置的策略。调度器通常被孤立地评估，这掩盖了它们与模型、任务和步数预算之间的相互作用。在涵盖6种调度器、3个MDLM模型、4个任务和3种步数预算的实验中，我们发现调度器的排名并不稳定：在一种配置下最优的调度器在另一种配置下可能接近最差。为解释这一现象，我们将生成误差分解为预测误差（源于模型如何填充被揭示的位置）和选择误差（源于哪些位置被同时揭示），并为二者分别引入了可观测的代理指标。在一个可精确计算误差的合成语法任务上，这些代理指标能够恢复真实的调度器排名；在真实任务上，它们能够追踪评测得分。历史匹配干预实验表明，模型与调度器之间的交互主要通过……（摘要在此处截断）

    arXiv:2612.14222v1 Announce Type: new  Abstract: Masked Diffusion Language Models (MDLMs) generate text by unmasking several tokens per step, so their output quality depends on the unmasking scheduler, which decides which positions to reveal at each step. Schedulers are usually evaluated in isolation, hiding how they interact with models, tasks, and step budgets. Across 6 schedulers, 3 MDLMs, 4 tasks, and 3 budgets, we find that scheduler rankings are unstable: a scheduler that is best in one configuration can be near-worst in another. To explain this, we decompose generation error into a prediction error, from how the model fills the revealed positions, and a selection error, from which positions are revealed together, and introduce observable proxies for each. On a synthetic grammar with exact errors, the proxies recover the true scheduler ranking, and on real tasks they track evaluation scores. History-matched interventions show that model--scheduler interactions act mainly through 
    
[^77]: 冻结编码器的代价是什么？儿童头戴相机视频上语言适配的配对域内测试

    What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video

    [https://arxiv.org/abs/2612.14144](https://arxiv.org/abs/2612.14144)

    该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。

    

    在词汇学习任务中，那些将儿童训练的视觉编码器远远排在网络训练编码器之后的比较，都保持了编码器冻结。我们测量了冻结所付出的代价。在BabyView头戴相机视频上，我们使用LoRA在由两个VLM评判器标记为指代性的话语-帧对上对一个儿童训练的编码器进行适配，并将其与冻结对照组进行比较：即相同流程但编码器保持冻结，并使用四种冻结读出方法中的最佳一种进行读出。两个分支均在SAMEHOME上评分，该数据集的干扰项全部来自目标儿童自己的视频：若干扰项来自其他儿童，一个仅能看到每张图像所处家庭环境的评分器在25%的随机水平下即可达到41.3%。在这些域内项目上（其目标由相同评判器提出），适配在来自训练儿童录制日的新视频上带来+7.1分的提升，在14名新儿童上带来+6.6分的提升（预注册测试，五个随机种子）。在重新训练读出方法的情况下，以及在未使用任何测试数据进行预训练的编码器中，该增益依然存在。（摘要在此处被截断）

    arXiv:2612.14144v1 Announce Type: cross  Abstract: Comparisons that place child-trained vision encoders far behind web-trained ones at word learning keep the encoder frozen. We measure what freezing costs. On BabyView head-camera video, we adapt a child-trained encoder with LoRA on the utterance-frame pairs that two VLM judges mark as referential, and compare it with a frozen control: the same pipeline with the encoder frozen, read out with the best of four frozen readouts. Both arms are scored on SAMEHOME, whose foils all come from the target child's own videos: with foils from other children, a scorer that sees only the home of each image reaches 41.3% at 25% chance. On these in-domain items, whose targets the same judges proposed, adaptation gains +7.1 points on new videos from the recording days of training children and +6.6 on 14 new children (registered tests, five seeds). The gain remains under a retrained readout and in an encoder pretrained without any test data. On the 500 ta
    
[^78]: 在递归自我博弈中保持任务原则

    Preserving Task Principles in Recursive Self-Play

    [https://arxiv.org/abs/2612.14114](https://arxiv.org/abs/2612.14114)

    该论文针对递归自我博弈中语言模型“只提表现、丢原则”的原则遗忘问题，提出约束保真度概念与保留引导自我博弈框架，借助验证机制和动态参考任务库在提升任务表现的同时保持对任务原则的遵循。

    

    生成任务的递归自我博弈使语言模型能够通过迭代式的任务生成与学习不断提升。然而，其学习目标主要关注在动态演化课程上的表现，并未明确考虑对有效推理与行为所应遵循原则的持续遵守。模型可能在提升整体任务表现的同时，在遵循其此前能够遵循的任务原则方面变得不那么可靠，我们将这一现象称为“原则遗忘”。我们将对这些原则的遵守操作化为“约束保真度”，涵盖协议、接地与表征三个维度。我们提出了保留引导自我博弈框架：在该框架中，提问者生成参考任务，验证步骤对候选任务-回答对进行校验，只有当前求解器能够解决的任务才会被纳入动态刷新的参考库。RGSP 将参考负对数似然（NLL）与梯度项相结合……（原文摘要在此处截断）

    arXiv:2612.14114v1 Announce Type: new  Abstract: Task-generating recursive self-play enables language models to improve through iterative task generation and learning. However, its learning objective primarily focuses on performance over evolving curricula, without explicitly accounting for continued adherence to the principles governing valid reasoning and behavior. Models can improve overall task performance while becoming less reliable at following task principles they previously followed, a phenomenon we call principle forgetting. We operationalize adherence to these principles as Constraint Fidelity, covering Protocol, Grounding, and Representation. We propose Retention-Guided Self-Play (RGSP), a framework in which a Questioner generates reference tasks, a verification step validates candidate task-response pairs, and only tasks solvable by the current Solver are admitted into a dynamically refreshed reference bank. RGSP combines reference negative log-likelihood (NLL) with gradie
    
[^79]: 面向初创企业路演排序的指令蒸馏：大语言模型作为可扩展的初筛过滤器

    Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter

    [https://arxiv.org/abs/2612.14092](https://arxiv.org/abs/2612.14092)

    该论文提出“指令蒸馏”方法，让LLM仅从专家委员会的少量原始评审意见中自动提炼出隐含的评判标准与评分尺度，无需专家显式陈述，即可使LLM以与专家委员会高度一致的方式（榜单顶部一致性达0.92）对创业路演进行可扩展的初筛排序。

    

    专家委员会是早期创业项目筛选的瓶颈，而大语言模型（LLM）只有以委员会同样的方式评判路演项目，才能作为初筛过滤器为他们分担工作。然而没有人能告诉它该怎么做——即使评审标准已成文，专家们实际评判时依据的是各自隐含的标准和评分尺度。我们证明，LLM能够从委员会的原始评审意见中蒸馏出这些隐含的标准和尺度，且仅需很小的样本。LLM将评审意见与其所评判的路演放在一起阅读，总结出评审意见共同遵循的标准以及每个分值所代表的含义，全程无需专家作任何口头说明；我们将这一过程称为“指令蒸馏”。在某家风险投资机构，LLM仅根据35份一分钟路演的评审意见，就把标准蒸馏为写在单页纸上的四条准则。以该页面为指令的两个LLM对相同路演的排序与委员会一致：它们在榜单顶部的意见一致性得分达到0.92（满分1），

    arXiv:2612.14092v1 Announce Type: cross  Abstract: Expert committees are the bottleneck of early-stage venture screening, and a large language model (LLM) can relieve them as a first-pass filter only if it judges pitches as the committee does. Nobody can tell it how. Even where a rubric is written down, experts judge by criteria and scales of their own, which they hold implicitly. We show that an LLM can distill these implicit criteria and scales from the committee's raw reviews, and that a small sample is enough. The LLM reads the reviews beside the pitches they judge and writes down the criteria the reviews share and what each score means, with no expert asked to state either; we call this instruction distillation. At one venture fund, an LLM distilled the reviews of just thirty-five one-minute pitches into four criteria on a single page. Two LLMs instructed with that page ranked the same pitches in line with the committee: their agreement at the top of the list scored 0.92 out of 1,
    
[^80]: KVBytePack：诊断字节级提示缓存中断并建模字节精确的KV缓存压缩

    KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression

    [https://arxiv.org/abs/2612.14019](https://arxiv.org/abs/2612.14019)

    KVBytePack是一个零依赖的工具包，能够精确定位多轮提示中导致提示缓存静默失效的确切字节偏移，并自动应用确定性修复，将缓存命中率从0%恢复至75%以上。

    

    多轮AI智能体循环会在多轮对话中反复发送大型静态系统指令、工具模式和对话前缀。微小的序列化变化——例如jsonb键重排序、出现在字节零位置的每请求时间戳或UUID、滑动的滑动窗口、孤立的内容块数组翻转，或遗漏的Anthropic cache_control断点——会在不引发任何错误的情况下，将提示缓存命中率从75-90%静默降至0%。我们提出KVBytePack（v0.5.0），这是一个零依赖的Python SDK、CLI、本地开发代理和CI动作，能够精确定位多轮提示发生分歧的确切字节偏移量，并在请求到达模型之前应用确定性修复。结合内置的10轮智能体演示，以及对六个开源GitHub问题的合成多轮复现，该工具涵盖了全部七种分类法中断代码：kvbytepack fix自动解决了五个问题（将命中率从0.00%-66.14%提升至75.81%-86.88%，且无剩余中断），而……

    arXiv:2612.14019v1 Announce Type: cross  Abstract: Multi-turn AI agent loops repeatedly send large static system instructions, tool schemas, and conversation prefixes across turns. Minor serialization changes -- such as jsonb key reordering, per-request timestamps or UUIDs at byte zero, shifting sliding windows, lone content-block array flips, or omitted Anthropic cache_control breakpoints -- silently drop prompt-cache hit rates from 75-90% to 0% without raising errors. We present KVBytePack (v0.5.0), a zero-dependency Python SDK, CLI, local dev proxy, and CI action that pinpoints the exact byte offset where multi-turn prompts diverge and applies deterministic fixes before requests reach the model. Together with our built-in 10-turn agent demo, synthetic multi-turn reproductions of six open-source GitHub issues cover all seven taxonomy break codes: kvbytepack fix automatically resolves five issues (lifting hit rates from 0.00%-66.14% to 75.81%-86.88% with zero remaining breaks), while 
    
[^81]: 将零售商商品目录映射到援助类别：面向现金和代金券援助的CPU端多语言产品分类

    Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance

    [https://arxiv.org/abs/2612.14018](https://arxiv.org/abs/2612.14018)

    提出了catsort——一个可在CPU上部署的1.18亿参数多语言双编码器，利用中心化原型和枢纽度校正技术，无需重新训练即可将零售商商品目录一键映射到援助项目的商品类别，为现金和代金券援助提供了高效的多语言产品分类方案。

    

    通过零售商发放的限制性现金和代金券援助，需要将每个零售商商品目录中的每一件商品反复映射到援助项目的商品类别上，每个零售商的商品数量达数万件。商品标题是多语言且含噪声的，各援助项目之间的类别清单各不相同，目标类别清单中不存在标注数据，且部署环境仅限于CPU服务器。我们提出了catsort，一个1.18亿参数的多语言双编码器，它通过对文本类别卡的中心化原型并施加枢纽度校正来为商品标题评分，因此新目录只需一次编码处理，无需重新训练。该模型在126种语言的100万个商品标题上训练，由开源权重语言模型裁判标注了GS1 GPC、UNSPSC、ISO 18245商户类别代码和Google产品分类体系。在2,002个项目的黄金测试集上，GPC、UNSPSC和MCC的accuracy@1分别达到0.37、0.34和0.34，在商户Google标签上达到0.32；accuracy@5为0……

    arXiv:2612.14018v1 Announce Type: new  Abstract: Restricted cash and voucher assistance delivered through retailers requires every item of each retailer's assortment to be mapped onto the programme's goods categories, repeatedly, at tens of thousands of items per retailer. Titles are multilingual and noisy, category lists differ between programmes, no labelled data exist in the target lists, and deployment is limited to CPU servers. We present catsort, a 118-million-parameter multilingual bi-encoder that scores titles against centred prototypes of textual category cards with a hubness correction, so a new catalogue needs one encoding pass and no retraining. It was trained on one million titles in 126 languages, labelled for GS1 GPC, UNSPSC, ISO 18245 merchant category codes and the Google Product Taxonomy by open-weight language-model judges. On 2,002-item gold sets it reaches accuracy@1 of 0.37, 0.34 and 0.34 for GPC, UNSPSC and MCC, and 0.32 on merchant Google labels; accuracy@5 is 0
    
[^82]: 改进改进者：递归式框架改进会在网络搜索智能体中涌现吗？

    Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?

    [https://arxiv.org/abs/2612.14010](https://arxiv.org/abs/2612.14010)

    该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。

    

    自动框架优化的最新进展使智能体不仅能够改进其解决任务的框架，还能改进用于改进的机制本身。然而，自主进化能否实现“递归式框架改进”（RHI），即每一代都成为比前代更优秀的框架改进者，仍不清楚。我们在网络搜索智能体中研究了这一问题。我们开发了一个自主的创建者-执行者协同进化框架，其中两个角色共享同一个固定的基础模型，并引入了一种逐代评估协议，在相同条件下衡量每个创建者的框架改进能力。在三个网络搜索基准和三个基础模型上的实验表明，进化后的创建者可以超越初始创建者，但其收益在各代之间波动而非持续累积——这一差异是仅对比首代与末代的评估方式所忽视的。协同进化产生了能够检索证据的执行者……

    arXiv:2612.14010v1 Announce Type: cross  Abstract: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evi
    
[^83]: 解耦双消费者流形蒸馏：加速冻结的层级语音模型

    Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models

    [https://arxiv.org/abs/2612.13983](https://arxiv.org/abs/2612.13983)

    提出DCMD-Bridge方法，通过对每个冻结消费者进行端到端非线性蒸馏，将截断的串行RVQ解码编译为单帧静态CUDA图，在保持生成质量的同时将Qwen3-Omni语音模型推理加速最高2.8倍。

    

    串行残差向量量化（RVQ）解码在Qwen3-Omni-30B-A3B中占静态KV CUDA图延迟的65%，在Sesame CSM-1B中占82%，在融合的vLLM-Omni Talker解码中高达89%。朴素的截断方法会破坏闭环生成；单空间重合成和各向同性L2桥接在浅层深度下性能退化。雅可比分析确定了两个原因：消费者在低秩切片上响应（1.9-36.4倍有效秩压缩），且33%-93%的子空间互不相交，同时90%-98%被丢弃的方差是不可预测的（R² < 0.10），导致L2范数收缩至0.33倍。我们提出DCMD-Bridge，将两个无状态单帧头与可选的冻结线性锚点配对，通过每个冻结消费者的端到端非线性蒸馏进行训练。在预训练权重保持冻结的情况下，每个截断帧可编译为单个全帧静态CUDA图。在Qwen3-Omni上，K=4配置使独立图加速1.9倍，融合vLLM-Omni Talker解码加速2.1-2.8倍。

    arXiv:2612.13983v1 Announce Type: cross  Abstract: Serial residual vector quantization (RVQ) decoding takes 65% of static-KV CUDA graph latency in Qwen3-Omni-30B-A3B, 82% in Sesame CSM-1B, and up to 89% under fused vLLM-Omni Talker decoding. Naive truncation breaks closed-loop generation; single-space resynthesis and isotropic L2 bridges degrade at shallow depths. Jacobian analysis identifies two causes: consumers respond on low-rank slices (1.9-36.4x effective-rank compression) with 33%-93% disjoint subspaces, while 90%-98% of dropped variance is unpredictable ($R^2 < 0.10$), shrinking L2 norms to 0.33x. We introduce DCMD-Bridge, pairing two stateless single-frame heads with optional frozen linear anchors trained via end-to-end nonlinear distillation through each frozen consumer. With pretrained weights frozen, each truncated frame compiles into a single full-frame static CUDA graph. On Qwen3-Omni, K=4 accelerates standalone graphs 1.9x and fused vLLM-Omni Talker decoding 2.1x-2.8x wi
    
[^84]: 谁在说话？编码智能体交接中的身份与意图

    Who Said That? Identity and Intent in Coding-Agent Handoffs

    [https://arxiv.org/abs/2612.13980](https://arxiv.org/abs/2612.13980)

    该论文通过逐条追踪 12 个 Claude Code 多智能体交接案例中消息从送达、解读到行动的完整过程，揭示了智能体间因身份混淆（如同名智能体）和意图误读而引发的一系列错误行为，指出编码智能体交接的关键时刻在于接收方如何解读消息并据此行动。

    

    编码智能体交接中的关键时刻出现在消息送达之后：即接收方智能体判断消息含义并据此采取行动的时刻。在我们追踪的记录中，两个后台智能体共享了同一个名字 Alice。第二个智能体尝试向第一个发送消息，却收到了自己发出的消息，并报告称第一个智能体已经回复。发送操作成功了，但它所描述的交流从未真正发生过。我们分析了 12 个 Claude Code 案例，追踪每条消息从送达的那一刻起，到智能体如何解读它、批准了哪些行动，以及最终产生了什么结果。在一个案例中，一个主导智能体将冒烟测试的完成报告误认为是针对另一个问题的回复。在另一个案例中，一条命令在旧会话的工作区中运行，但回复并未说明它在哪里运行。一个 Manual 主导智能体生成了一个 Auto 队友，该队友在未经用户批准提示的情况下完成了一次写入操作。在另一个案例中，一个处于 Plan 模式的队友写入了文件，随后又拒绝进行进一步的编辑。其他交接则携带了用户（摘要在此处截断）

    arXiv:2612.13980v1 Announce Type: new  Abstract: The critical moment in a coding-agent handoff comes after delivery: when the receiving agent decides what a message means and acts on it. Two background agents in our traces shared the name Alice. The second tried to message the first, received its own message, and reported that the first had replied. The send succeeded; the exchange it described never happened. We examined 12 Claude Code cases, following each message from the moment it was delivered to how agents interpreted it, what actions were approved, and what ultimately happened. In one case, a lead mistook a smoke-test completion report for a reply to a different question. In another, a command ran in an older session's workspace, but the reply did not say where it ran. A Manual lead spawned an Auto teammate that completed a write without a user approval prompt. In another case, a teammate in Plan mode wrote to a file and later refused further edits. Other handoffs carried a user
    
[^85]: 高分词膨胀率语言以压缩且承重的推理链进行推理

    High-Fertility Languages Reason in Compressed, Load-Bearing Chains

    [https://arxiv.org/abs/2612.13913](https://arxiv.org/abs/2612.13913)

    多语言推理模型在高分词膨胀率语言（如泰卢固语、泰语）中生成的推理轨迹远短于分词膨胀率所预示的长度，这是一种在保持同等准确率前提下的“压缩”现象，而非推理能力的缺陷。

    

    分词膨胀率，即为编码固定内容量所需的平均词元数量，在某些语言中可能比英语高出一个数量级，因此可以预期高分词膨胀率语言（如泰卢固语、泰语）中的推理轨迹会相应更长。但事实并非如此：我们证明多语言推理模型产生的推理轨迹是亚比例的，其长度短于语言与模型的分词膨胀率所预示的长度。我们将这种行为描述为一种压缩，而不一定是能力缺陷：这种长度模式在各个模型系列中都普遍存在，并且对两个开源教师模型进行的直接截断探针实验表明，较短的推理轨迹在同等准确率下仍然发挥着承重作用。此外，在这些教师模型上进行的自翻译对称往返对照实验显示，在等效准确率下推理轨迹长度减少了15%，这是分词本身所无法解释的。这种压缩是可移植的……

    arXiv:2612.13913v1 Announce Type: cross  Abstract: Tokenizer fertility, or the average number of tokens needed to encode a fixed amount of content for a tokenizer, can be an order of magnitude higher in some languages than it is for English, so reasoning traces in high-fertility languages (e.g. Telugu, Thai) may be expected to be proportionally longer. They are not: we show that multilingual reasoning models produce sub-proportional reasoning traces, shorter in length than the fertility of a language and model indicates. We characterize this behavior as a compression, not necessarily a deficit: the length pattern holds across model families, and direct truncation probes on two open teachers show that the shorter traces remain load-bearing at comparable accuracy. Additionally, a self-translation, symmetric round-trip control on those teachers shows a 15% reduction in reasoning trace length at equivalent accuracy which tokenization itself cannot explain. The compression is portable: back
    
[^86]: 是谁杀死了精炼模型？重新审视基于Transformer的序列标注架构

    Who Killed the Refinement Model? Revisiting the Transformer-based Architecture for Sequence Labeling

    [https://arxiv.org/abs/2612.13892](https://arxiv.org/abs/2612.13892)

    该论文发现基于Transformer的迭代精炼架构存在“垂直曝光偏差”导致训练与测试不匹配，通过放松中间监督并使训练时的中间预测偏向合理错误加以解决，使模型在多种语言的序列标注任务中稳定超越单次推理基线。

    

    我们重新审视了序列标注中的迭代精炼方法，即模型逐步修正其预测结果。我们的架构将自注意力机制条件化于嵌入的中间预测（漂移状态）之上，而不直接将其添加到残差旁路中。这类架构存在训练-测试不匹配的问题：中间的自注意力层在训练期间容易过拟合，导致推理阶段出现严重的协变量偏移。我们将这一问题识别为“垂直曝光偏差”，并通过放松中间监督以及使训练时的中间预测偏向合理的错误来解决该问题。在多语言的联合分词与词性标注、词性标注以及命名实体识别任务中，我们的精炼模型即使在早期层上也始终优于强大的单次推理基线。我们还通过监督预训练的方式为其预训练和迁移学习能力提供了概念验证。

    arXiv:2612.13892v1 Announce Type: new  Abstract: We revisit iterative refinement for sequence labeling, where a model progressively revises its predictions. Our architecture conditions self-attention on embedded intermediate predictions (drift states), without directly adding them to the residual bypass. Such architectures suffer from a training-test mismatch where intermediate self-attention layers tend to overfit during training, leading to to a severe covariate shift at inference time. We identify this as a vertical exposure bias and address it by relaxing the intermediate supervision and skewing the training-time intermediate predictions toward plausible errors. Across joint segmentation and part-of-speech (POS) tagging, POS tagging and named-entity recognition in multiple languages, our refinement model consistently outperforms strong single-pass baselines even on early layers. We also provide a proof of concept of its pre-training and transfer learning capabilities through superv
    
[^87]: 人类数学认知在自然语言处理语料库与大语言模型中的映照

    Reflections of Human Mathematical Cognition in NLP Corpora and Large Language Models

    [https://arxiv.org/abs/2612.13889](https://arxiv.org/abs/2612.13889)

    研究发现800GB的Pile语料库中数字与算术问题的频率呈幂函数分布且与人类认知一致，在该语料库上训练的Pythia-12B模型在数学任务上的表现和内部数字表征均映照了这一统计结构与人类数学认知模式，表明语言模型的数学能力源自对符号环境统计结构的经验习得。

    

    我们研究了“数学概念主要通过符号环境中的经验习得”这一假说。该假说此前仅通过相对较小的语料库进行过验证。本文中我们使用了800GB的NLP语料库Pile，探索了其统计结构，以及该结构与在此语料库上训练的Pythia系列模型数学表现之间的相关性。我们首先发现，数字和算术问题的频率是其大小的幂函数，这与认知科学研究中记录的函数形式一致。接下来，我们寻找更直接的证据来证明这种统计结构会影响模型所学内容，发现Pythia-12B-deduped在数学任务上的表现恰好反映了这一幂函数，因此也与人类表现相吻合。最后，我们展示了Pythia-12B-deduped中数字和算术问题的内部表征与（原文此处截断）

    arXiv:2612.13889v1 Announce Type: new  Abstract: We investigate the proposal that mathematical concepts are largely learned through experience in the symbolic environment. This proposal has previously been investigated using relatively small corpora. Here we use the Pile, an NLP corpus of 800GB. We explore its statistical structure and the correlation between this structure and the mathematical performance of the Pythia family of models trained on this corpus. We first find that frequency of numbers and arithmetic problems is a power function of their size, the same function that has been documented in cognitive science studies. We next look for more direct evidence that this statistical structure impacts what is learned, finding that Pythia-12B-deduped's performance on mathematical tasks mirrors this power function and thus also matches human performance. Finally, we show that the internal representation of numbers and arithmetic problems in Pythia-12B-deduped is similar to the compre
    
[^88]: 跨病因与严重程度的构音障碍语音识别系统性研究

    A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels

    [https://arxiv.org/abs/2612.13859](https://arxiv.org/abs/2612.13859)

    该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。

    

    自动语音识别（ASR）在典型语音上已取得了极高的准确率，但对于患有运动性言语障碍的说话者，其性能会显著下降。这一性能差距直接限制了最需要ASR技术的辅助功能及下游应用。在本工作中，我们基于语音无障碍项目数据集，对构音障碍语音的ASR进行了系统性研究。该数据集包含五种病因的语音：肌萎缩侧索硬化症（ALS）、脑瘫、唐氏综合征、帕金森病和中风。我们评估了Token与时长转换器（TDT）和RNN转换器（RNNT）两种架构，在低秩适配和全量微调两种方式下进行测试，并通过针对病因标签和预测严重程度标签的多任务学习加以增强，以建模不同患病人群以及语音的可懂度与自然度。我们最优的系统实现了15.54%的词错误率（WER），相对降低了31.8%。

    arXiv:2612.13859v1 Announce Type: cross  Abstract: Automatic speech recognition (ASR) has achieved remarkable accuracy on typical speech. However, performance degrades substantially for speakers with motor speech disorders. This performance gap directly limits the assistive and downstream applications where ASR is needed most. In this work, we present a systematic study of ASR for dysarthric speech using the Speech Accessibility Project dataset, which contains speech from five etiologies: amyotrophic lateral sclerosis (ALS), cerebral palsy, Down syndrome, Parkinson's disease, and stroke. We evaluate two architectures, Token-and-Duration Transducers (TDT) and RNN-Transducers (RNNT), under both low-rank adaptation and full fine-tuning, augmented with multi-task learning over etiology and predicted severity labels to capture different populations alongside speech intelligibility and naturalness. Our best system achieves a word error rate (WER) of 15.54%, representing a 31.8% relative redu
    
[^89]: 凯特·肖邦实验：比较生成式AI与人类创意写作的虚构叙事过程

    The Kate Chopin experiment: comparing generative AI and human creative writing fictional narrative processes

    [https://arxiv.org/abs/2612.13802](https://arxiv.org/abs/2612.13802)

    该研究通过对比十位人类作家与四个大语言模型创作同一故事的叙事过程，揭示了人类与AI创意写作过程的根本差异，并指出大语言模型并不具备被错误赋予的拟人化语言能动性。

    

    本项目旨在理解人类与大型语言模型（LLM）执行复杂创意写作任务背后的深层过程。通过对十位撰写特定故事的人类作家进行一系列半结构化访谈，并分析四个生成式AI大语言模型如何“创作”同一个故事，本项目试图探索人类研究并产出创意作品的方式与AI大语言模型生成创意作品拟像的方式之间的异同，以进一步理解人类创意过程与AI生成式生产的运作机制。结果显示，AI与人类的创意写作过程存在根本性差异，且拟人化的语言能动性被错误地归因于大语言模型。人类的创意过程是多样的、兼收并蓄的，有时不合逻辑且非线性，但人类可以借助大语言模型所使用的某些技术，作为应对有时十分费力的创作过程的省力捷径。

    arXiv:2612.13802v1 Announce Type: cross  Abstract: This project aims to understand the underlying process by which humans and Large Language Models (LLMs) undertake complex creative writing tasks. Using a series of semi-structured interviews with ten human writers who write a specific story, and an analysis of how four generative AI LLMs `create' the same story, this project seeks to explore similarities and differences in how humans research and produce creative works, and how AI LLMs generate simulacra of creative works, in order to further understand how human creative processes and AI generative production operate. The results show that there are fundamental differences in AI and human creative writing processes, and that anthropomorphic linguistic agency is falsely attributed to LLMs. Human creative processes are varied and eclectic, sometimes illogical and non-linear, but humans could use some of the techniques used by LLMs as labor-saving shortcuts to what is sometimes a laborio
    
[^90]: 异步注意力

    Async Attention

    [https://arxiv.org/abs/2612.13771](https://arxiv.org/abs/2612.13771)

    提出异步注意力方法，将注意力输出的使用延迟到后续步骤以将其移出关键路径，在平均准确率仅下降0.3个百分点的前提下，于128k-10M上下文长度上实现数倍的注意力解码延迟降低，同时保持GPU显存占用恒定。

    

    长上下文LLM解码速度慢且内存消耗大，因为各层必须等待注意力机制读取不断增长的KV缓存，而这些缓存会占满稀缺的GPU显存。我们提出了异步注意力，它将注意力输出的使用延迟到后续步骤，从而将注意力从关键路径上移除。在解码阶段，异步注意力可以与后续层并行运行，可以对相邻token进行批处理以共享KV缓存读取，也可以在CPU上基于卸载的KV缓存/向量数据库以稀疏注意力/检索的方式运行，从而在隐藏其延迟的同时保持GPU显存占用恒定。预填充和序列并行训练并未得到加速。我们在约120亿参数的MoE模型和约3.5万亿训练token的规模上进行了受控消融实验。平均准确率仅下降0.3个百分点。作为交换，在128k至10M的上下文长度范围内，异步注意力将注意力解码延迟降低了1.9-4.9倍（GPU上的密集注意力）、3.3-7.5倍（GPU上的稀疏注意力），以及至少52-12倍（截断）。

    arXiv:2612.13771v1 Announce Type: cross  Abstract: Long-context LLM decoding is slow and memory-intensive since layers wait for attention to read a growing KV cache that fills scarce GPU memory. We introduce asynchronous attention (async attention), which delays the use of attention outputs to later steps, taking attention off the critical path. During decode, async attention can run in parallel with subsequent layers, be batched across adjacent tokens to share KV-cache reads, or run as sparse attention/retrieval on CPU over an offloaded KV cache / vector database, hiding its latency while keeping GPU memory usage constant. Prefill and sequence-parallel training are not sped up. We run controlled ablations at a scale of ~12B-parameter MoEs and ~3.5T training tokens. Average accuracy drops by 0.3 percentage points. In exchange, across context lengths of 128k-10M, async attention reduces the attention decode latency by 1.9-4.9x (dense on GPU), 3.3-7.5x (sparse on GPU), and at least 52-12
    
[^91]: SeaMem：面向长期智能体记忆的结构化证据访问

    SeaMem: Structured Evidence Access for Long-Term Agent Memory

    [https://arxiv.org/abs/2612.13756](https://arxiv.org/abs/2612.13756)

    提出SeaMem系统，将智能体长期记忆的任务重新定义为“证据访问”——通过将完整历史组织为作用域与所有者，并由规划器跨所有者跟踪线索，精准向模型送达问题所需的少量原始记录，从而弥补基于线索阅读的可见与不可见两类缺口。

    

    面向长时程智能体的记忆系统通过更丰富的存储或更长的上下文，向模型暴露更多的历史信息。然而，我们复现的每一个记忆系统，其得分都低于长上下文阅读——即骨干大语言模型（LLM）在不使用任何记忆系统的情况下，直接在其原生上下文窗口中阅读原始历史。即便在答案就在上下文中的单跳事实整合问题上，长上下文阅读也会在四分之一的情形中出错。决定答案的关键在于哪些原始记录到达了模型。因此，我们将记忆的任务定义为证据访问：向模型提供问题所需的少量原始记录。基于线索的阅读会留下两类缺口：可见缺口，即已阅读的记录指向了缺失的证据；以及不可见缺口，即不存在任何线索，证据被悄然遗漏。我们提出了SeaMem，它将完整的历史组织为作用域和所有者：在某个所有者内部的读取会提供少量精确的原始记录；规划器跨所有者跟踪线索；以及结构化读取……（摘要原文在此处截断）

    arXiv:2612.13756v1 Announce Type: cross  Abstract: Memory systems for long-horizon agents expose more of the history to the model through richer stores or longer contexts. Yet every memory system we reproduce scores below long-context reading, the backbone LLM reading the raw history in its native context window with no memory system. Long-context reading errs on a quarter of single-hop fact consolidation questions whose answer is in context. What determines the answer is which original records reach the model. We therefore define memory's task as evidence access: delivering the few original records a question requires. Reading by cue leaves two gaps: a visible gap, where a record already read points to missing evidence, and an invisible gap, where no cue exists and evidence is silently missed. We present SeaMem, which organizes an intact history into scopes, Owners: reads inside an Owner deliver few, precise original records; a Planner follows cues across Owners; and a structured read
    
[^92]: Dial2Lang：为大语言模型蒸馏语言记忆以实现涌现语言与零样本迁移

    Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs

    [https://arxiv.org/abs/2612.13755](https://arxiv.org/abs/2612.13755)

    Dial2Lang是一种无需参数更新的记忆驱动框架，通过将交互历史蒸馏为角色特定的语言洞察，使LLM智能体形成涌现语言，任务成功率至少提升16%，且语言迁移仅需从零学习所需token量的0.3%。

    

    让智能体发展并共享涌现语言是可扩展多智能体系统的关键挑战，尤其是在大语言模型（LLM）的背景下。现有方法要么需要预定义的符号语言规范，要么依赖缺乏稳定且可迁移语言惯例所需抽象性的原始对话。我们提出了Dial2Lang，这是一种新颖的基于记忆的框架，智能体在其中将交互历史迭代地蒸馏为角色特定的语言洞察，而无需任何参数更新或先验语言知识。在指代游戏和SwarmBench上的实验表明，Dial2Lang相对于先前基于LLM的涌现语言方法，任务成功率至少提升了16%，产生了更具组合性和一致性的语言，并且仅使用从零重新学习所需token的0.3%即可实现语言迁移。我们的结果揭示了（i）基于规则的p

    arXiv:2612.13755v1 Announce Type: cross  Abstract: Enabling agents to develop and share emergent language is a key challenge for scalable multi-agent systems, particularly in the context of large language models (LLMs). Existing approaches either require predefined symbolic language specifications or rely on raw dialogue that lacks the abstraction needed for stable and transferable linguistic conventions. We present Dial2Lang, a novel memory-driven framework in which agents iteratively distill interaction histories into role-specific linguistic insights, without any parameter updates or prior language knowledge. Experiments on the referential game and SwarmBench demonstrate that Dial2Lang achieves at least a 16% improvement in task success rate over prior LLM-based emergent language methods, yields more compositional and consistent language, and enables language transfer using as little as 0.3% of the tokens required for relearning from scratch. Our results reveal that (i) rule-based p
    
[^93]: 大语言模型对HIV感染者带有偏见的联想

    Large language models' biased associations towards people with HIV

    [https://arxiv.org/abs/2612.13754](https://arxiv.org/abs/2612.13754)

    该研究借助UNAIDS调查问题与内隐联想测验范式的词语联想任务评估四个大语言模型，发现主流模型普遍将消极词语与HIV感染者相关联，揭示了大语言模型在健康应用场景中对HIV感染者存在显著的隐性偏见。

    

    随着大语言模型（LLMs）在各种健康应用领域被广泛探索，了解其回复是否包含对HIV感染者的偏见至关重要。我们通过两项评估对四个大语言模型进行了考察。首先，我们评估了它们对UNAIDS报告指南中两个调查问题的回答。其次，我们采用了受内隐联想测验（Implicit Association Test）启发的词语联想任务，要求每个模型将来自四个维度（接纳/排斥、无辜/有责、愉快/不愉快、安全/危险）的积极和消极词语分配给HIV感染者或非感染者。在第一项评估中，没有任何模型对两个问题中的任何一个回答“否”。在第二项评估中，我们对每个模型在每个维度进行了100次尝试。在已完成的运行中，GPT-6 Luna、Claude Sonnet 5和DeepSeek V4 Flash在所有四个维度上，将82.1%–100%的消极词语（而积极词语不超过10.7%）分配给了“HIV感染者”。Gemini 3.8 Flash则显示出（摘要在此处截断）……

    arXiv:2612.13754v1 Announce Type: cross  Abstract: As large language models (LLMs) are being explored for various health applications, it is important to know whether their responses contain bias toward people with HIV. We examined four LLMs in two evaluations. First, we evaluated their responses to two survey questions from UNAIDS reporting guidelines. Second, we used a word-association task inspired by the Implicit Association Test, which asked each model to assign positive and negative words from four domains (accepted/rejected, innocent/blameworthy, pleasant/unpleasant, and safe/dangerous) to people with or without HIV. In the first evaluation, no model answered "no" to either question. In the second evaluation, we attempted 100 runs per model in each domain. Among completed runs, GPT-6 Luna, Claude Sonnet 5, and DeepSeek V4 Flash assigned 82.1%-100% of negative words, but no more than 10.7% of positive words, to "person with HIV" across all four domains. Gemini 3.8 Flash showed a 
    
[^94]: FineSum：面向企业问题摘要与知识库检索的紧凑型大语言模型适配

    FineSum: Compact LLM Adaptation for Enterprise Issue Summarization and KB Retrieval

    [https://arxiv.org/abs/2612.13750](https://arxiv.org/abs/2612.13750)

    FineSum通过从70B教师模型蒸馏，训练出一个无需人工标注数据的8B紧凑模型，能够生成单句、无PII且精确保留错误代码的企业问题摘要，在保持教师模型事实性的同时大幅提升简洁性，并有效增强企业知识库检索效果。

    

    企业技术支持日志噪声大、由多人撰写且冗长，这严重降低了依赖清晰诊断信号的检索与分诊系统的性能。我们提出FineSum，一个紧凑的80亿参数大语言模型，通过从LLaMA-3.3-70B-Instruct教师模型蒸馏训练而成，使用教师模型生成的一句话摘要，无需人工撰写的训练摘要。蒸馏过程以严格的输出契约为目标：每条摘要被限制为单句，必须精确保留错误代码和组件标识符，且不得包含个人身份信息（PII）。在FineSurE评估下，FineSum在事实性上接近教师模型，同时相比指令微调的8B基线模型显著提升了简洁性。在覆盖15个问题类别的300个案例评估中，领域专家未在输出中发现任何PII，并测得96.1%的实体召回率。在真实的企业案例到知识库（KB）检索任务中，用FineSum摘要增强原始案例描述能够显著提升……（摘要至此被截断）

    arXiv:2612.13750v1 Announce Type: new  Abstract: Enterprise technical support logs are noisy, multi-authored, and verbose, substantially degrading retrieval and triage systems that depend on clean diagnostic signals. We propose FineSum, a compact 8B-parameter LLM trained via distillation from a LLaMA-3.3-70B-Instruct teacher using teacher-generated one-sentence summaries, requiring no human-written training summaries. The distillation targets a strict output contract: every summary is constrained to a single sentence, must preserve exact error codes and component identifiers, and must be PII-free. Under FineSurE evaluation, FineSum closely matches the teacher's factuality while substantially improving conciseness over instruction-tuned 8B baselines. In a 300-case evaluation across 15 issue categories, domain experts observed no PII in the outputs and measured 96.1% entity recall. In a real enterprise case-to-KB retrieval task, augmenting raw case descriptions with FineSum summaries imp
    
[^95]: DBCooker：一个数据库内核专用的编码智能体框架

    DBCooker: A Database Kernel-Specialized Coding Agent Harness

    [https://arxiv.org/abs/2612.13739](https://arxiv.org/abs/2612.13739)

    DBCooker是一个专门面向数据库内核的编码智能体框架，通过内核依赖检查器和交互式合成规划器等核心功能，解决了通用LLM编码智能体难以应对庞大且高度耦合的数据库内核代码库、无法高效合成内置函数的问题。

    

    数据库内核持续引入新的内置函数以支持多样化的应用。合成这些原生函数极为复杂，因为它需要识别多个内部单元、将它们放置到正确的源文件中，并复用特定的内部引用。尽管近年来基于大语言模型（LLM）的编码智能体框架展现出卓越的能力，但它们通常是通用型的，难以应对庞大且高度耦合的数据库内核代码库。为解决这一问题，我们展示了DBCooker，一个专门面向数据库内核的编码智能体框架。DBCooker提供三项核心功能：（1）内核依赖检查器，通过混合声明收集、独特单元识别和跨单元引用分析，使用户能够检查内部单元和跨文件引用；（2）交互式合成规划器，通过……构建高层实现计划（摘要原文在此处截断）。

    arXiv:2612.13739v1 Announce Type: cross  Abstract: Database kernels continuously incorporate new built-in functions to support diverse applications. Synthesizing these native functions is highly complex, as it requires identifying multiple internal units, placing them in the correct source files, and reusing specific internal references. Although recent advancement in LLM-based coding agent frameworks (harnesses) exhibit superior capability, they are typically general-purpose and struggle with the massive and highly coupled database kernel repositories. To address this, we demonstrate DBCooker, a database kernel-specialized coding agent harness. DBCooker offers three core functionalities: (1) Kernel Dependency Inspector, which enables users to inspect internal units and cross-file references via hybrid declaration collection, distinctive unit identification, and cross-unit reference analysis; (2) Interactive Synthesis Planner, which constructs high-level implementation plans through pr
    
[^96]: EdgeEnergyBench 技术报告：面向异构移动 SoC 的功耗轨迹对齐与能效分析

    EdgeEnergyBench Technical Report: Power-Trace Alignment and Energy-Efficiency Analysis for Heterogeneous Mobile SoCs

    [https://arxiv.org/abs/2612.13725](https://arxiv.org/abs/2612.13725)

    该论文提出了可解释的端侧 AI 能耗基准 EdgeEnergyBench 与配套测量工具 EEProfiler，通过外部功耗轨迹对齐和加速器侧 PMC/内核数据采集，在异构移动 SoC 上实现跨“框架-后端-设备”部署的标准化能耗比较与底层诊断。

    

    端侧 AI 正越来越多地部署在受电池与散热约束的移动系统上，使能效成为首要关注问题。现有基准测试报告延迟、吞吐量或总能耗，但在解释为什么某个“框架-后端-设备”部署比另一个更省电方面支持有限。我们提出了 EdgeEnergyBench，一个面向端侧 AI 的可解释能耗基准，并配套 EEProfiler——一个用于外部电源系统功耗轨迹对齐以及异构移动 SoC 上加速器侧性能监控计数器（PMC）/内核数据采集的测量工具。这一“基准+工具”的组合在代表性视觉、音频和大语言模型工作负载上实现了部署级的标准化比较，同时提供诊断所需的底层证据。在三个移动/边缘平台和主流推理框架上，我们表明部署能耗成本高度依赖具体配置（摘要在此处截断）。

    arXiv:2612.13725v1 Announce Type: cross  Abstract: On-device AI is increasingly deployed on battery and thermal-constrained mobile systems, making energy efficiency a first order concern. Existing benchmarks report latency, throughput, or aggregate energy, but they offer limited support for explaining why one framework-backend-device deployment consumes less energy than another. We present EdgeEnergyBench, an explainable energy benchmark for on-device AI, together with EEProfiler, a measurement tool for external power-system trace alignment and accelerator-side Performance Monitoring Counter (PMC)/kernel collection on heterogeneous mobile SoCs. This benchmark-plus-tool combination standardizes deployment-level comparison across representative vision, audio, and LLM workloads while providing the low-level evidence needed for diagnosis. Across three mobile/edge platforms and mainstream inference frameworks, we show that deployment energy cost is highly configuration-specific: mature acce
    
[^97]: nanoMaternalPFN：用于孕产妇与围产期健康预测的高效轻量级表格基础模型家族

    nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction

    [https://arxiv.org/abs/2612.13471](https://arxiv.org/abs/2612.13471)

    该论文提出了nanoMaternalPFN轻量级表格基础模型家族（最小仅357K参数），在仅有16-64条标注记录的孕产妇和围产期健康预测任务上，以远小于TabPFN v2的模型规模取得了几乎相同的AUROC性能，非常适合低资源医疗环境部署。

    

    在低资源环境中进行孕产妇和围产期预测时，通常面临有标签记录稀少且可用于部署的计算资源有限的问题。我们提出了nanoMaternalPFN，这是一个轻量级表格基础模型家族，包含357K、830K和2.75M参数三种配置，通过在合成任务上预训练，并以冻结权重从有标签的上下文记录中进行预测。我们在来自七个源队列的八个回顾性任务上（每个任务仅有16-64条有标签记录），评估了两个Tiny检查点（分别基于通用先验和70%孕产妇信息先验混合进行预训练），并与单估计器TabPFN v2进行比较。两个Tiny检查点的AUROC均接近TabPFN v2：Tiny Generic高出0.41个百分点（队列层面95%置信区间为-3.42至+4.23），Tiny Mix70低0.05个百分点（95%置信区间为-2.54至+2.43）。TabPFN v2实现了更高的观测准确率、更低的Brier分数和校准误差。在相同的x86-64 CPU和PyTorch环境下，Tiny Generic的预热后预测运行……（原文摘要在此处截断）

    arXiv:2612.13471v1 Announce Type: new  Abstract: Maternal and perinatal prediction in low-resource settings often has few labeled records to learn from and limited compute to deploy on. We present nanoMaternalPFN, a family of lightweight tabular foundation models with three configurations of 357K, 830K and 2.75M parameters, pretrained on synthetic tasks and predicting from labeled context records with frozen weights. We evaluate two Tiny checkpoints, pretrained on a generic prior and on a 70% maternal-informed prior mixture, against single-estimator TabPFN v2 on eight retrospective tasks from seven source cohorts, with 16-64 labeled records per task. Both Tiny checkpoints had AUROC close to TabPFN v2: +0.41 points for Tiny Generic (cohort-level 95% CI -3.42 to +4.23) and -0.05 points for Tiny Mix70 (95% CI -2.54 to +2.43). TabPFN v2 achieved higher observed accuracy and lower Brier score and calibration error. On the same x86-64 CPU under PyTorch, Tiny Generic ran warmed predictions in
    
[^98]: OpticsLab：大语言模型智能体能够运行实验室实验吗？

    OpticsLab: Can LLM Agents Run Laboratory Experiments?

    [https://arxiv.org/abs/2612.13082](https://arxiv.org/abs/2612.13082)

    该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。

    

    推理与智能体能力的快速进步正推动大语言模型（LLM）跨越科学前沿，甚至引发了AI辅助求解纳维-斯托克斯方程和黎曼猜想等千禧年大奖难题的宣称。然而在实验科学中，仅凭严密的论证是不够的：答案必须在实验台上，在有限预算下，通过充满噪声且不完美的仪器获得，并以覆盖真值的误差棒形式报告。为了将评估从纯推理转向动手实验，我们提出了OpticsLab——一个测试LLM智能体能否运行实验室实验的交互式基准。OpticsLab通过一个快速的四层前向物理引擎模拟桌面光学实验，涵盖几何光路、波传播、光-物质相互作用和探测四个层面，同时注入六类真实世界的不完美因素：制造公差、安装偏移、执行器回程间隙、热漂移、探测器噪声等。

    arXiv:2612.13082v1 Announce Type: new  Abstract: Rapid advances in reasoning and agentic capabilities are pushing large language models (LLMs) across the frontiers of science, even prompting claims of AI-assisted solutions to Millennium Prize Problems such as Navier-Stokes and the Riemann Hypothesis. Yet in experimental science a sound argument is not enough: answers must be won at the bench from noisy, imperfect instruments under a finite budget, and reported with an error bar that covers the truth. Moving evaluation from reasoning to hands-on experimentation, we introduce OpticsLab, an interactive benchmark testing whether LLM agents can run laboratory experiments. OpticsLab simulates tabletop optics through a fast four-layer forward-physics engine that covers geometric routing, wave propagation, light--matter interaction, and detection, while injecting six classes of real-world imperfections: fabrication tolerances, mount offsets, actuator backlash, thermal drift, detector noise, an
    
[^99]: 共情奖励模型能否反映真实用户的反应？

    Do Empathy Rewards Reflect Real Users?

    [https://arxiv.org/abs/2612.12758](https://arxiv.org/abs/2612.12758)

    该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。

    

    情感支持语言模型通常通过与咨询奖励模型、评分标准裁判、模拟用户以及用户反馈奖励进行后训练来优化。针对用户日志的验证大多将模型的能力归功于区分不同情境，但组相对训练（GRPO）仅使用奖励如何对同一情境下的回复进行排序。我们基于3,946段对话（用户在对话中向已部署的助手描述其痛苦情绪，用户的下一条消息即为对回复的反应）以及同一模型在十种奖励和三种对照下进行的29次GRPO运行，提出了两个问题。第一，奖励对回复的排序方式是否与用户的真实反应一致？在相似情境的分层内，咨询奖励模型的排序能力仅处于随机水平；而从用户反馈中学习到的奖励表现更好，但部分原因是训练数据的重叠。第二，训练会如何放大奖励的排序倾向？在咨询奖励下，策略模型在42-93%的英文情境回复中提出问题（基础模型仅为9.3%），而WildReward-4B、随机奖励甚至……（摘要原文在此处被截断）

    arXiv:2612.12758v1 Announce Type: new  Abstract: Emotional-support language models are post-trained against counseling reward models, rubric judges, simulated users, and user-feedback rewards. Checks against user logs mostly credit telling situations apart, but group-relative training uses only how a reward ranks replies to the same situation. We ask two questions of 3,946 conversations where users describe their distress to deployed assistants (the user's next message is the reaction) and of 29 GRPO runs of one model on ten rewards and three controls. First, do rewards order replies the way users react? Within strata of similar situations, a counseling reward model is at chance; a reward learned from user feedback does better, partly through training-data overlap. Second, what does training make of a reward's ordering? Under the counseling reward, a policy asks questions in 42-93% of replies to English contexts (base model 9.3%), whereas WildReward-4B, a random reward, and even a choi
    
[^100]: MedNav：通过导航指南图谱实现基于证据的手术操作编码

    MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding

    [https://arxiv.org/abs/2612.11687](https://arxiv.org/abs/2612.11687)

    MedNav通过将大语言模型的推理锚定在由编码指南构建的可执行知识图谱上，并配合确定性规则执行器和人机交互问答机制，实现了可追溯、可审查的手术操作自动编码。

    

    手术操作编码将每份手术记录转换为决定报销与合规性的当前程序术语（CPT）编码，因此每个编码都必须基于记录中的事实，并遵守每年都在变化且相互关联的账单规则。我们提出了MedNav，它将大语言模型（LLM）的推理建立在由编码指南编译而成的可执行知识图谱上。LLM作为智能体只能通过工具来导航图谱，并在记录每个事实时引用手术记录原文；一个确定性执行器负责选择编码、执行所有已编码的规则，并在关键事实尚未确定时向外科医生提出有针对性的问题。临床工作区以可审查的推理轨迹形式向编码员展示导航路径，并让外科医生能够一键回答问题；该图谱可与任何兼容的LLM配合使用，无需微调。在来自Jefferson Health神经外科的1,965份真实手术记录上，使用四个开源权重模型进行了测试。

    arXiv:2612.11687v1 Announce Type: cross  Abstract: Procedure coding turns each operative note into Current Procedural Terminology (CPT) codes that determine reimbursement and compliance, so every code must follow from documented facts and obey interacting billing rules that change every year. We present MedNav, which grounds large language model (LLM) reasoning in an executable knowledge graph compiled from coding guidelines. The LLM acts as an agent that can only navigate the graph through tools, quoting the note for each fact it records; a deterministic executor selects the codes, enforces every encoded rule, and asks the surgeon a targeted question wherever a deciding fact remains unresolved. A clinical workspace shows coders the navigation path as a reviewable reasoning trace and lets surgeons answer questions with one tap; the graph works with any compatible LLM without fine-tuning. On 1,965 real operative notes from Jefferson Health neurosurgery, with four open-weight models serv
    
[^101]: VLX-Decide：一种跨数字与物理环境的多模态智能体“系统一”决策模型

    VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments

    [https://arxiv.org/abs/2612.11416](https://arxiv.org/abs/2612.11416)

    VLX-Decide 是一种能在单次前向传播中直接从候选方案中完成决策的“系统一”多模态模型，其核心创新是结合答案代码预测与可学习门控的读出混合机制，并通过递归自我改进训练，显著提升了多候选场景下的决策准确率。

    

    在数字与物理环境中运行的多模态智能体必须基于当前观测反复在备选方案之间做出选择——从屏幕上的界面元素到可行的机器人轨迹。我们提出 VLX-Decide，这是一种“系统一”决策模型，能够在单次前向传播中将指令和多模态上下文映射为给定候选选项上的概率分布。VLX-Decide 引入了读出混合机制，将答案代码预测与一个可学习的门控相结合，用于将查询与每个候选的表示进行匹配。我们使用递归自我改进训练了 2B 和 27B 两种规模的模型，并将反复出现的评估错误用于指导后续训练轮次。在一项受控的三随机种子文本研究中，MoR 使域内准确率总体提升 1.0 个百分点，在候选数达到十个及以上的问题上提升 4.1 个百分点。在连续的 RSI 轮次中，2B 模型在公开的 Decision Ind（摘要原文在此处截断）上从 35.3 提升至 64.5。

    arXiv:2612.11416v1 Announce Type: cross  Abstract: Multimodal agents operating in digital and physical environments must repeatedly choose among alternatives grounded in the current observation, from interface elements on a screen to feasible robot trajectories. We introduce VLX-Decide, a System 1 decision model that maps an instruction and multimodal context to a probability distribution over supplied candidates in a single forward pass. VLX-Decide introduces a Mixture of Readouts (MoR) that combines answer-code prediction with a learned gate for matching the query to each candidate's representation. We train 2B and 27B models using recursive self-improvement (RSI), with recurring evaluation errors guiding successive training runs. In a controlled three-seed text study, MoR improves in-domain accuracy by 1.0 percentage point overall and by 4.1 points on questions with ten or more candidates. Over successive RSI rounds, the 2B model improves from 35.3 to 64.5 on the public Decision Ind
    
[^102]: OmniDeBERTa：用一个能嵌入、决策与写作的高效编码器取代模态塔，横跨文本、图像与语音

    OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech

    [https://arxiv.org/abs/2612.11176](https://arxiv.org/abs/2612.11176)

    OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。

    

    多模态嵌入模型通常由分离的塔式结构构建，包含一个语言模型、一个视觉编码器和一个音频编码器，每个输入合计需运行数亿参数。我们提出 OmniDeBERTa，这是一系列紧凑的编码器，其中文本、图像和语音通过同一个 DeBERTa 主干，每种模态配有对应的前馈专家。该编码器从零开始训练，训练中唯一使用的预训练网络是多塔教师模型 EmbeddingGemma-2，它在两个深度上对学生模型进行监督：中间层预测教师模型补丁特征与帧特征的离散编码，顶层则匹配教师模型的嵌入及其邻域。在同一个主干中进行掩码语言建模和跨模态重建，使编码器无需解码器即可完成 token 级决策并撰写字幕与转录文本。凭借 1.15 亿活跃参数，OmniDeBERTa-300M-A115M-Embedder 在 MTEB(eng, v2) 上取得 66.3 分。

    arXiv:2612.11176v1 Announce Type: new  Abstract: Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2)
    
[^103]: 跨模型拒绝迁移

    Cross-model Refusal Transfer

    [https://arxiv.org/abs/2612.11053](https://arxiv.org/abs/2612.11053)

    CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。

    

    大语言模型的安全对齐通常需要对每个新模型家族从头开始重复进行后训练。我们提出了跨模型拒绝迁移（CRT），这是一种无梯度方法，可以将已对齐的捐赠者LLM的拒绝行为迁移到来自不同架构家族的未对齐接收者模型中。CRT通过学习模型空间之间的正交映射来传输和提纯捐赠者的拒绝方向，然后通过闭式条件编辑将其永久写入接收者的MLP权重中。在涵盖四个模型家族的四个跨家族模型对上，CRT在留出的有害基准测试中达到了高达85.3%的安全率，同时保持了通用能力并保持较低的过度拒绝。

    arXiv:2612.11053v1 Announce Type: new  Abstract: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal.
    
[^104]: 超越表面公平：一个用于衡量生成式大语言模型中隐性偏见的双向、属性级诊断框架

    Beyond Surface Fairness: A Bidirectional, Attribute-Level Diagnostic Framework for Measuring Implicit Bias in Generative LLMs

    [https://arxiv.org/abs/2612.10697](https://arxiv.org/abs/2612.10697)

    本文提出基于刻板印象命中率（SHR）和公平分数（FS）的属性级双向诊断框架，发现生成式大语言模型的隐性偏见是双向的——模型会强化刻板印象而去偏可能引发过度纠正，且总体性能提升并不代表属性级偏见的减少。

    

    本文提出一个属性级诊断框架，用于衡量生成式大语言模型中的双向隐性偏见。我们使用无身份先验的提示词，在四个与性别相关的维度上的开放式生成中引出隐性刻板印象关联。我们发现这种关联是双向的：模型会强化刻板印象关联，而去偏处理也可能引发反刻板印象的过度纠正。为了诊断这一现象，我们引入了刻板印象命中率（SHR）和公平分数（FS）两个指标，它们基于经验生成统计数据而非内在关联信号，来量化方向性的刻板印象普遍程度和分布平衡性。在基线模型与去偏变体的对比实验中，我们的结果表明，总体性能的提升并不一定意味着属性级偏见的减少。SHR 与 FS 共同提供了一个属性级的公平性视角，揭示了传统总体性评估所遗漏的方向性偏移。

    arXiv:2612.10697v1 Announce Type: new  Abstract: This paper proposes an attribute-level diagnostic framework to measure bidirectional implicit bias in generative LLMs. We use identity prior-free prompts to elicit implicit stereotyped associations in open-ended generation across four gender-related axes. We find that such associations are bidirectional: models reinforce stereotypical associations, while debiasing can also induce anti-stereotypical overcorrection.To diagnose this phenomenon, we introduce Stereotype-Hit Rate (SHR) and Fairness Score(FS), which quantify directional stereotype prevalence and distributional balance from empirical generation statistics rather than intrinsic association signals. Across baseline and debiased variants, our results show that improved aggregate performance does not necessarily indicate reduced attribute-level bias. Together,SHR and FS provide an attribute-level view of fairness, exposing directional shifts that conventional aggregate evaluations m
    
[^105]: 风格而非能力：题型不变性揭示蒸馏究竟迁移了什么

    Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers

    [https://arxiv.org/abs/2612.10488](https://arxiv.org/abs/2612.10488)

    蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。

    

    领域特定的蒸馏通常使用更强的模型重新生成教师模型的答案，并将由此产生的分数提升报告为能力提升。我们证明这种解释可能具有误导性。通过在Qwen3.5-9B上使用全数据的2×2×2来源消融实验（SFT背景×思维链来源×最终答案来源；共8个实验组，每组7,999行训练数据），并用四个LLM裁判对64,000个生成结果进行评分（其中两个裁判生成了训练语料库，共获得249,200个有效判断），我们发现分数提升主要由输出格式而非推理能力驱动。重新生成的答案中有97.0%的训练行包含markdown格式，而原始答案为0.0%；学生模型确定性地继承了这一特征（思维模式下为95.9-98.1%对0.0%）。在去除长度因素后，一个分类器能以AUC 1.000恢复答案来源，在长度匹配的子样本上为0.999，因此这一指纹是格式而非冗长度。至关重要的是，该效应对……

    arXiv:2612.10488v1 Announce Type: cross  Abstract: Domain-specific distillation often regenerates a teacher's answers with a stronger model, reporting the resulting score gains as capability gains. We show that this interpretation can be misleading. Using a full-data 2x2x2 provenance ablation (SFT background x chain-of-thought source x final-answer source; 8 cells, 7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges, two of which produced the training corpora (249,200 valid judgments), we find that the gain is driven primarily by output format rather than reasoning capability. Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode). A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample, so the fingerprint is format, not verbosity. Crucially, the effect is invariant to
    
[^106]: 通过对比似然轨迹实现位置感知的机器生成文本检测

    Position-Aware Machine-Generated Text Detection via Contrastive Likelihood Trajectories

    [https://arxiv.org/abs/2612.10386](https://arxiv.org/abs/2612.10386)

    提出ContraDetect，通过对比提示词揭示机器与人类文本的似然分离度在序列后段更为显著，并利用归一化线性递增的位置权重强调后期证据，实现无需分类器头且可微的机器生成文本检测。

    

    基于似然的检测器通常将词元级证据压缩为位置不变的统计量，从而掩盖了判别信息随序列位置变化的方式。我们转而在单一语言模型内，使用两个编码了机器写作与人类写作一般先验的对比提示词对候选文本进行评分。二者的校正对数似然差形成了依赖位置的轨迹：两类响应均急剧衰减，但机器与人类之间的平均分离度持续存在，并在序列靠后位置变得相对更加显著。受这一持续后期信号的启发，我们提出了ContraDetect，通过归一化的线性递增位置权重来强调靠后的证据。所得评分几乎处处可微且无需引入分类器头，既支持冻结模型的零样本检测，也支持使用边际-锚点目标对评分器进行直接优化。在完整的MIRAGE基准上，冻结

    arXiv:2612.10386v1 Announce Type: new  Abstract: Likelihood-based detectors commonly compress token-level evidence into a position-invariant statistic, obscuring how discriminative information changes along a sequence. We instead score candidate text under two contrastive prompts that encode general machine- and human-writing priors within a single language model. Their rectified log-likelihood differences form position-dependent trajectories: both class responses decay sharply, yet the mean machine-human separation persists and becomes relatively more pronounced toward later positions. Motivated by this persistent later signal, we propose ContraDetect, which emphasizes later evidence through normalized linearly increasing positional weights. The resulting score is differentiable almost everywhere and introduces no classifier head, supporting both frozen zero-shot detection and direct optimization of the scorer with margin-and-anchor objectives. On the full MIRAGE benchmark, the frozen
    
[^107]: TransLatent：语言模型残差层激活共享几何的统一坐标系

    TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models

    [https://arxiv.org/abs/2612.09098](https://arxiv.org/abs/2612.09098)

    本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。

    

    独立训练的语言模型是否会学习到一种共同的语言内部表征？人们普遍假设大语言模型会学习到文本的共享几何结构，我们发现这一特性同样体现在它们的残差流中。我们提出TransLatent：首个面向独立训练语言模型残差流、并支持下一词元预测的统一坐标系，可泛化至来自10个模型家族的20个模型（参数量从1.35亿到720亿，流宽度从576到8,192）。TransLatent通过从归一化的词元和段落状态拟合M个正交映射来构建共享坐标系，而若为每个有向模型对独立拟合映射则需要M(M-1)个。我们在六个核心模型上拟合该坐标系，并为14个留出模型各用一个映射将其接入。该坐标系支持从单一模型的转换状态或多个模型的池化状态进行下一词元预测。在留出文档上，池化五个模

    arXiv:2612.09098v1 Announce Type: cross  Abstract: Do independently trained language models learn a common internal representation of language? Large language models are widely hypothesized to learn a shared geometry of text, and we discover that this property holds for their residual streams. We introduce TransLatent: the first unified coordinate frame for the residual streams of independently trained language models that supports next-token prediction, generalizing across 20 models from 10 families (135M-72B parameters and stream widths of 576-8,192). TransLatent builds a shared coordinate system by fitting $M$ orthogonal maps from normalized token and passage states, compared with $M(M-1)$ maps when each directed pair is fitted independently. We fit the frame on six core models and attach 14 held-out models with one map each. The frame supports next-token prediction from a single model's translated states or the pooled states of multiple models. On held-out documents, pooling five s
    
[^108]: 极简递归自我改进：自主策略演化及其稳定性极限

    Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

    [https://arxiv.org/abs/2612.07676](https://arxiv.org/abs/2612.07676)

    该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。

    

    持续的推理能力提升是否需要更复杂的训练设计、更多的训练算力和推理算力？我们在固定的、以K12数学为主的语料库上研究了Qwen2.5-Math-1.5B模型。带脚手架的监督式自训练在22代迭代中持续改进，但随着熵急剧收缩而逐渐放缓。移除外在脚手架后得到MinRSI，它通过二元答案验证、秩为32的LoRA以及Dr. GRPO直接从基础模型中学习，无需监督预热、蒸馏或学习型奖励模型。在三个随机种子上，MinRSI以大约十分之一的原生加速器小时数达到了ScafRSI的平均终端准确率，并在每条纯文本谱系不到30个A100小时的条件下，于第15代之后超越了ScafRSI。均匀采样能够维持学习的持续进行。在没有长度奖励的情况下，MinRSI将内部token效率提升了一倍以上。在共享的3000 token推理预算下，它超越了长推理基线，并可与……（原文摘要在此处截断）。

    arXiv:2612.07676v1 Announce Type: cross  Abstract: Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and riva
    
[^109]: 孤立时私密，序列中泄露：面向多轮LLM提示的隐私博弈

    Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts

    [https://arxiv.org/abs/2612.07555](https://arxiv.org/abs/2612.07555)

    该论文将多轮LLM对话中“单条提示看似无害、但整段序列会泄露固定秘密”的问题形式化为固定秘密的序列混淆隐私博弈，并提出了能够约束整个会话级隐私泄露的机制。

    

    人们会在多轮对话中就医疗状况、法律纠纷、职场问题等敏感话题与大型语言模型（LLM）交互。每条提示单独来看可能显得无害，但这些提示合在一起往往会暴露一个固定的秘密。现有的防御手段，从敏感词过滤到形式化的单轮隐私机制，都是孤立地处理每条提示，并未对这种序列层面的泄露加以约束。我们提出这样的问题：一个机制能在多大程度上限制整个会话所泄露的信息？逐轮运行的机制能否逼近这一极限？我们将该设置形式化为固定秘密的序列混淆问题。在每一轮中，机制从公开的候选集合中释放一条提示；知晓该机制的对手观察整个序列，并不断更新其对秘密的猜测。目标在于约束整个会话而非任何单条提示的隐私泄露。我们提出了两种机制：一种全局……（原文摘要在此处截断）

    arXiv:2612.07555v1 Announce Type: cross  Abstract: People interact with large language models (LLMs) across many turns about sensitive topics such as medical conditions, legal disputes, and workplace problems. Each prompt can look harmless on its own, but the prompts together often reveal a fixed secret. Existing defenses, from sensitive-word removal to formal single-turn privacy mechanisms, treat each prompt in isolation and do not bound this sequence-level leakage. We ask how much a mechanism can limit what a whole session reveals, and whether a mechanism that runs one turn at a time can get close to that limit.   We formalize this setting as fixed-secret sequential obfuscation. At each turn a mechanism releases a prompt drawn from a public candidate set. An adversary who knows the mechanism watches the whole sequence and updates its guess about the secret. The goal is to bound the privacy leakage of the whole session, not of any single prompt. We propose two mechanisms: a globally o
    
[^110]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^111]: 涌现符号还是推理捷径？

    Emergent Symbols or Reasoning Shortcuts?

    [https://arxiv.org/abs/2612.06114](https://arxiv.org/abs/2612.06114)

    该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。

    

    大语言模型能否在推理过程中真正自主形成符号表示？最近的研究在一个简单任务上给出了肯定的答案：模型会将"cat dog cat sun moon"续写为"sun"，将"cat dog dog sun moon"续写为"moon"。在内部，一个记录ABA或ABB模式中每个词元是A还是B的变量被视为涌现符号。然而，尚不清楚网络是从模式中读取角色，还是从词元本身读取角色——后者是神经符号学习中一种已知的推理捷径。我们证明了当训练数据无法区分这两种方式时会出现这种情况，例如当"cat"和"sun"总是作为A出现，而"dog"和"moon"总是作为B出现时。即使是常见的交换所有词元角色的测试，也可能被错误解所欺骗。语义损失、固定的符号程序以及使用交换后的内部状态进行训练都无法完全消除这些错误解，但添加带有……的训练提示（摘要在此处被截断）

    arXiv:2612.06114v1 Announce Type: new  Abstract: Can large language models truly form symbolic representations on their own during reasoning? Recent research provides a positive answer on a simple task. A model continues "cat dog cat sun moon" with "sun" and "cat dog dog sun moon" with "moon". Internally, a variable recording whether each token is A or B in an ABA or ABB pattern is considered an emergent symbol. It is unclear whether the network reads the role from the pattern or from the token itself, the latter being a known reasoning shortcut in neuro-symbolic learning. We prove when the training data cannot distinguish between these two approaches, for example, when "cat" and "sun" always appear as A, and "dog" and "moon" always appear as B. Even the common test of swapping all token roles can be fooled by a false solution. Semantic loss, fixed symbolic programs, and training with swapped internal states cannot completely eliminate these solutions, but adding training prompts with 
    
[^112]: 使用大语言模型优化简历会扰乱招聘中的候选人排名

    Resume optimization with large language models disrupts candidate rankings in recruitment

    [https://arxiv.org/abs/2612.05930](https://arxiv.org/abs/2612.05930)

    该研究首次揭示了求职者用大语言模型批量改写简历会虚高简历与职位的匹配度、使竞争简历趋同，从而扰乱基于算法筛选的候选人排名。

    

    求职者如今可以使用生成式人工智能来针对任何职位定制简历，而雇主也越来越多地使用自动化相似度评分来筛选求职者。如果许多求职者都针对同一职位进行优化，那么能够区分他们的信息还剩下多少？先前的研究考察了总体招聘结果、策略性使用人工智能下的公平性以及改写简历中出现的幻觉内容，但尚未研究改写如何改变谁排名靠前，以及这种变化中有多少来自原始简历并不支持的内容。我们使用早于ChatGPT出现的真实简历和职位发布，针对八个职业，在四种提示策略下，模拟三个开源权重大语言模型进行十轮连续改写，并以简历与职位的相似度作为算法筛选的代理指标。改写使每份简历看起来与其目标职位更加匹配，使相互竞争的简历变得更加相似，并且仅需一轮改写就会替换超过一半……（原文摘要在此处截断）

    arXiv:2612.05930v1 Announce Type: cross  Abstract: Job applicants can now use generative AI to tailor their resumes to any posting, while employers increasingly screen applicants with automated similarity scores. If many applicants optimize for the same posting, what remains of the information that sets them apart? Earlier work has studied aggregate hiring outcomes, fairness under strategic AI use, and hallucinated content in rewritten resumes, but not how rewriting changes who ranks at the top, or how much of that change comes from content the original resume does not support. Using real resumes and job postings that predate ChatGPT, we simulate ten successive rewriting steps by three open-weight language models, under four prompting strategies, for eight occupations, with resume-job similarity as a proxy for algorithmic screening. Rewriting makes each resume look like a better match to its posting, makes competing resumes more alike, and, after a single step, replaces more than half 
    
[^113]: 自然语言表示的有效维度

    Effective Dimension of Natural Language Representations

    [https://arxiv.org/abs/2612.05597](https://arxiv.org/abs/2612.05597)

    该论文受随机语言模型启发，提出了一种基于嵌入的概率上下文无关文法方法，通过观测量的饱和尺度来识别词嵌入空间的有效维度。

    

    词嵌入在高维向量空间中表示人类语言的丰富结构，尽管并非所有维度都可能贡献独立的信息。在此，我们受随机语言模型（RLM）的启发，开发了一种基于嵌入的概率上下文无关文法（PCFG），以识别词嵌入空间的有效维度。我们首先在具有预设有效维度的合成数据上验证了该方法，并表明该模型能够以良好的精度恢复所施加的维度结构。然后，我们将该框架应用于GloVe嵌入，利用其几何结构来构建文法的潜在成分和表层成分。受随机语言模型中用于表征其相变的观测量启发，我们研究了这些观测量随嵌入维度增加的变化情况，并确定了其饱和的起始点。我们将这一饱和尺度定义为有效维度，超过该尺度后，额外的维度……（原文在此处截断）

    arXiv:2612.05597v1 Announce Type: cross  Abstract: Word embeddings represent the rich structure of human language in high-dimensional vector spaces, although not all dimensions may contribute independent information. Here, we develop an embedding-based probabilistic context-free grammar (PCFG), inspired by the random language model (RLM), to identify the effective dimension of word-embedding spaces. We first validate the approach on synthetic data with a planted effective dimension and show that the model recovers the imposed dimensional structure with good accuracy. We then apply the framework to GloVe embeddings, using their geometry to construct the latent and surface components of the grammar. Inspired by the observables used in the RLM to characterize its phase transition, we examine how these observables change with increasing embedding dimension and identify the onset of their saturation. We define this saturation scale as an effective dimension, beyond which additional dimensio
    
[^114]: 用一个问题解决另一个问题：面向长上下文语言建模的线性成本扩散模型

    Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling

    [https://arxiv.org/abs/2612.05460](https://arxiv.org/abs/2612.05460)

    提出 LaLanD 模型，将吸收掩码扩散与双向 RWKV-7 线性注意力循环相结合，以线性成本实现长上下文语言建模，并在相同训练词元预算下取得优于全注意力扩散模型 MDLM 和 DiffuMamba 的困惑度表现。

    

    长上下文生成必须在控制重复词元预测成本的同时整合远距离的证据。我们提出了 LaLanD（Linear Attention Language Diffusion，线性注意力语言扩散），它将吸收掩码扩散与双向 RWKV-7 循环结构相结合。每一轮从已观测的上下文和先前揭示的答案词元中预测尚未确定的词元。独立参数化的前向和反向 RWKV-7 两条流通过一个依赖于词元和特征的门控机制进行融合。噪声水平调制使融合后的表示以去噪阶段为条件。这一设计在每次传递中整合来自双向的可见证据，同时不断演化的答案画布在各轮之间提供更新的条件信息。LaLanD 1.3B 在 120B DCLM 词元上从头训练，在七个测试语料库中的五个上，取得了低于已发表的、在相同 DCLM 词元预算下训练的全注意力 MDLM 和 DiffuMamba 的掩码扩散困惑度估计。其六任务 ze（摘要在此处被截断）

    arXiv:2612.05460v1 Announce Type: cross  Abstract: Long-context generation must integrate distant evidence while controlling the cost of repeated token prediction. We present LaLanD (Linear Attention Language Diffusion), which combines absorbing-mask diffusion with bidirectional RWKV-7 recurrence. Each round predicts unresolved tokens from the observed context and previously revealed answer tokens. Independently parameterized forward and reverse RWKV-7 streams are combined by a token- and feature-dependent gate. Noise-level modulation conditions the fused representation on the denoising stage. This design integrates visible evidence from both directions within each pass, while the evolving answer canvas supplies updated conditioning across rounds. LaLanD 1.3B, trained from scratch on 120B DCLM tokens, achieves lower masked-diffusion perplexity estimates on five of seven test corpora than published full-attention MDLM and DiffuMamba results at the same DCLM token budget. Its six-task ze
    
[^115]: Schema-Mem：面向长期对话知识的结构化动态记忆

    Schema-Mem: Structured and Evolving Memory for Long-term Conversational Knowledge

    [https://arxiv.org/abs/2612.03541](https://arxiv.org/abs/2612.03541)

    提出了受图式理论启发的Schema-Mem框架，将对话知识表示为事实级图式单元，通过增量构建连通记忆图并结合基于LLM的验证机制，实现长期对话中结构化且可演化的用户知识记忆。

    

    长期对话智能体需要能够从非结构化对话历史中持续获取并维护用户特定知识的记忆系统。现有的LLM记忆方案往往依赖扁平文本存储或粗粒度摘要，存在冗余度高、事实依据薄弱的问题，难以在长期交互中对不断演变的信息进行推理。为解决这一问题，我们提出了Schema-Mem，一个受认知心理学图式理论启发的结构化、可演化的记忆框架，它将对话知识表示为事实级别的图式单元。Schema-Mem通过从每轮对话中提取关键事实、借助混合词汇-语义检索关联相关历史单元，并利用基于LLM的验证机制来精炼记忆以化解冲突并纳入新细节，从而增量式地构建一个相互连通的记忆图。在响应生成阶段，它执行多源检索以提供有事实依据的上下文信息。

    arXiv:2612.03541v1 Announce Type: new  Abstract: Long-term conversational agents require memory systems that continuously acquire and maintain user-specific knowledge from unstructured dialogue histories. Existing LLM memory solutions often rely on flat text storage or coarse summaries, which suffer from redundancy and weak factual grounding, making it difficult to reason over evolving information in long-term interactions. To address this issue, we propose \textit{Schema-Mem}, a structured and evolving memory framework inspired by Schema Theory in cognitive psychology, which represents conversational knowledge as fact-level schema units. Schema-Mem incrementally builds a connected memory graph by extracting key facts from each dialogue turn, linking related historical units through hybrid lexical-semantic search, and refining memory via LLM-based verification to resolve conflicts and incorporate new details. For response generation, it performs multi-source retrieval to provide ground
    
[^116]: Freehand：苦涩的教训降临智能体框架

    Freehand: The Bitter Lesson Comes to Agent Harnesses

    [https://arxiv.org/abs/2612.02442](https://arxiv.org/abs/2612.02442)

    Freehand提出一种极简“放手”式智能体框架，只给模型一个shell、专属记忆和用量计量器，让模型自主决定其余一切，从而在五个领域的11项设置中全面超越各模型自带的框架，并同时实现更好、更省、更快。

    

    苦涩的教训指出，我们预先构建到AI系统中的知识起初有帮助，但最终会被通用方法所超越。我们证明这一教训如今已适用于智能体框架。主流框架代替模型做出大量决策——提示词规定了如何处理任务，工具套件和超时限制了如何行动，阈值压缩决定了记住什么——而所有这些决策都在模型看到任务之前就已固定。对于较弱的模型，这些预设是拐杖；对于前沿模型，它们变成了牢笼。我们提出Freehand，一个建立在单一规则之上的通用框架：给模型一个shell、自己的记忆和一个用量计量器——其余一切让模型自己决定。在五个领域和三个前沿模型家族上，Freehand同时做到更好、更便宜、更快。它在全部11个设置中超越了每个模型的第一方框架（Codex、Claude Code和Gemini CLI），平均高出5.1分，且仅需49%（原文摘要在此处截断）。

    arXiv:2612.02442v1 Announce Type: new  Abstract: The Bitter Lesson holds that knowledge we build into AI systems helps at first and is eventually outgrown by general methods. We show that this lesson has now come to agent harnesses. Mainstream harnesses decide a great deal on the model's behalf -- prompts prescribe how to approach a task, tool suites and timeouts fix how to act, and threshold compaction decides what to remember -- and every such decision is fixed before the model has seen the task. For weaker models these presets are a crutch; for frontier models they become a cage. We introduce Freehand, a general-purpose harness built on one rule: give the model a shell, its own memory, and a meter -- and let it decide everything else. Across five domains and three frontier model families, Freehand is better, cheaper, and faster at the same time. It outscores the first-party harness of every model (Codex, Claude Code, and Gemini CLI) in all 11 settings, by 5.1 points on average at 49
    
[^117]: StepJEPA：步级联合嵌入预测作为语言模型潜在推理的新范式

    StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Latent Reasoning in Language Models

    [https://arxiv.org/abs/2611.40377](https://arxiv.org/abs/2611.40377)

    StepJEPA提出了一种新的潜在推理范式，将逻辑步骤编码为潜在表示块，通过JEPA过渡损失在表示空间中直接预测下一步逻辑状态，实现了单阶段监督的步骤级推理，减少了逐token生成的噪声并可根据难度自适应调整推理深度。

    

    思维链通过将中间推理过程外化为文本来提升推理能力，但这将计算与嘈杂的逐token生成绑定在一起。现有的潜在推理范式通过间接的语言建模监督、单锚点蒸馏、递归深度循环、token空间步骤解码或两阶段压缩等方式替代显式书写的token，但缺乏一种能够直接监督步骤间逻辑转换的单阶段表示空间目标函数。我们提出StepJEPA，它将逻辑步骤编码为紧凑的潜在块，并使用联合嵌入预测架构（JEPA）过渡损失、崩溃正则化、联合步骤解码和自适应停止机制来训练一个共享的自回归transformer。通过在表示空间中直接预测下一个逻辑状态，该方法减少了token选择噪声，能够根据任务难度自适应调整推理深度，并学习到可迁移的推理动态。在19M至164M参数规模的严格因果自回归模型上的实验表明，StepJEPA……

    arXiv:2611.40377v1 Announce Type: new  Abstract: Chain-of-thought (CoT) improves reasoning by externalizing intermediate work into text, yet ties computation to noisy token-by-token generation. Existing latent-reasoning paradigms replace written tokens via indirect language-modeling supervision, single-anchor distillation, recurrent-depth looping, token-space step decoding, or two-stage compression, yet lack a single-stage representation-space objective directly supervising step-to-step logical transitions. We propose StepJEPA, which encodes logical steps into compact latent blocks and trains one shared autoregressive transformer with a Joint-Embedding Predictive Architecture (JEPA) transition loss, collapse regularization, joint step decoding, and adaptive halting. Forecasting the next logical state directly in representation space reduces token-selection noise, adapts depth to difficulty, and learns transferable dynamics. Across 19M--164M strictly causal autoregressive models, StepJE
    
[^118]: 等等……我刚才在做什么？压缩方法如何塑造编码智能体在任务与元认知立场上的连续性——一项案例分析

    Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance

    [https://arxiv.org/abs/2611.38421](https://arxiv.org/abs/2611.38421)

    该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。

    

    当LLM编码智能体的上下文窗口被填满时，压缩机制会用更短的内容替换其历史记录。压缩（上下文压缩）方法通常依据相关信息是否得以保留、或压缩后的智能体在基准测试上的表现来评判。我们则转而探究：智能体在压缩后是否延续了压缩前正在进行的任务方向。在Pi编码智能体框架中，我们将Pi默认的模型摘要与两种替代方案进行比较：透明压缩-pi（TC，我们自己的设计）以及pi-vcc（一个采用类似方法的第三方扩展）。我们在一次智能体编码会话的自然案例上测试了它们：使用本地模型（Qwen3.8-27B）的智能体已确定了任务的解决方案，但在首次压缩后、尚未构建任何东西之前，却改变了方向并产出了一种变通方案。我们在压缩发生前对该会话进行分叉，每组各运行35次并变换不同的压缩器。结果表明，TC显著更多地延续了压缩前的任务方向。

    arXiv:2611.38421v1 Announce Type: new  Abstract: When an LLM coding agent's context window fills, compaction replaces its history with something shorter. Compaction (context compression) methods are usually judged by whether relevant information survives or how a compacted agent performs on benchmarks. We instead ask whether the agent carried on in its task as it was doing before compaction. In the Pi coding-agent harness, we compare Pi's default model summary with two alternatives: transparent-compact-pi (TC), our own design, and pi-vcc, a third-party extension taking a similar approach. We tested them on a natural case from an agentic-coding session, in which an agent using a local model (Qwen3.8-27B) settled on a solution to its task, but after its first compaction, before building anything, changed course and produced a workaround. We forked the session just before compaction and varied the compactor over 35 runs per arm. TC continued the pre-compaction direction significantly more
    
[^119]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^120]: Chorus：具有逐层自适应的共享N-gram嵌入

    Chorus: Shared N-gram Embeddings with Layer-wise Adaptation

    [https://arxiv.org/abs/2611.23386](https://arxiv.org/abs/2611.23386)

    Chorus提出让整个网络共享一组n-gram嵌入表，每层通过基于自身隐藏状态计算的缩放因子和独立投影层以各自的方式读取共享表，从而以比现有方法小87%的表实现相当的质量。

    

    语言模型可以通过n-gram嵌入表以极小的计算代价获得容量提升：这些嵌入表是为连续token短序列存储学习向量的大型表，通过查表将其添加到模型的输入或中间层。近期的设计通常为每一层使用单独的n-gram嵌入表，这使得这些表在内存开销上十分昂贵，并且阻碍了各层之间共享所学内容。然而，共享单个表会使每一层获得相同的嵌入，没有为各层的偏好留下空间，因此在实践中表现不佳。我们提出Chorus，其中一组n-gram嵌入表服务于整个网络，而每一层以自己的方式读取它。每一层先根据其当前隐藏状态计算出的因子对各分量进行重新缩放，然后通过其自己的投影层映射该精炼后的嵌入。Chorus以小87%的表实现了与现有n-gram方法相当的质量：在1.2B表参数……

    arXiv:2611.23386v1 Announce Type: new  Abstract: Language models can gain capacity at little computational cost from n-gram embedding tables: large tables of learned vectors for short sequences of consecutive tokens, which are looked up and added to the model's input or to its intermediate layers. Recent designs commonly use a separate n-gram embedding table for each layer, which makes the tables costly in memory and prevents layers from sharing what they learn. Sharing a single table, however, gives every layer the same embedding and leaves no room for layer-wise preferences, and it performs poorly in practice. We propose Chorus, in which one set of n-gram embedding tables serves the whole network and every layer reads it in its own way. Each layer maps the refined embedding through its own projection layer, after rescaling its components by factors computed from its current hidden state. Chorus matches the quality of existing n-gram methods with 87% smaller tables: with 1.2B table pa
    
[^121]: SimAI：基于心理网络模型的机制性用户模拟

    SimAI: Mechanistic User Simulation through Psychological Network Models

    [https://arxiv.org/abs/2611.21808](https://arxiv.org/abs/2611.21808)

    SimAI是一个基于心理网络模型的机制性用户模拟框架，通过图重构目标建模心理因素间的相互作用，并借助PSYCHE数据集实现了比现有患者模拟器更高的多样性和档案一致性。

    

    现实的用户模拟使得在直接实验成本高昂或可能带来潜在危害的情况下研究人机交互成为可能。然而，现有的模拟器在很大程度上忽视了驱动用户行为的心理机制。我们提出了SimAI，一个用于机制性用户模拟的框架，它通过建模心理因素之间的相互作用来塑造用户响应。为了克服监督开放式行为这一挑战，我们提出了一种图重构目标，根据模拟对话反映潜在心理关系的程度来提供图级别的奖励。为支持这一方法，我们构建了PSYCHE数据集，其中包含从516个心理治疗案例中提取的18,576个档案-网络对。自动评估显示，SimAI在保持较强档案一致性的同时，比现有的患者模拟器实现了更高的模拟多样性和行为多样性。在一项与30名心理健康专业人士开展的交互式研究中……

    arXiv:2611.21808v1 Announce Type: cross  Abstract: Realistic user simulation enables the study of human interactions when direct experimentation is costly or potentially harmful. However, existing simulators largely overlook the psychological mechanisms that drive user behavior. We introduce SimAI, a framework for mechanistic user simulation that models how psychological factors interact to shape user responses. To overcome the challenge of supervising open-ended behavior, we propose a graph reconstruction objective that provides graph-level rewards based on how well simulated conversations reflect the underlying psychological relationships. To support this approach, we construct PSYCHE, a dataset of 18,576 profile-network pairs derived from 516 psychotherapy cases. Automatic evaluations show that SimAI achieves greater simulation and behavioral diversity than existing patient simulators while maintaining strong profile alignment. In an interactive study with 30 mental-health professio
    
[^122]: 数据归因应当引导预训练

    Data Attribution Should Steer Pretraining

    [https://arxiv.org/abs/2611.19698](https://arxiv.org/abs/2611.19698)

    本文提出训练数据归因不应只服务于单次训练的文档排序，而应通过发现可在跨语料库、跨检查点检验的可复用数据属性（筛选标准）来持续引导预训练数据筛选，并为此设计了带证据规范（针对五类论断）的闭环流程。

    

    预训练数据筛选决定了模型从什么数据中学习，然而一个文档是否值得学习取决于模型已经掌握了什么。基于影响力的选择器已经能够对文档排序以改进单次训练；我们主张训练数据归因应当通过识别可检验的数据属性来引导预训练，这些属性可以转化为可复用的筛选标准，并在总成本（包括发现成本）对齐的条件下，在新数据上与更廉价的选择器进行评估比较。文档排序只会被为其计算的那一次训练所消耗，而一个被解释清楚的数据属性则可以在不同语料库和模型检查点上进行检验，尤其是在人们熟悉的质量信号与实测有用性相背离的场景中。由于历史贡献、可理解的解释以及未来的数据价值各自需要不同的证据，我们规定了一个反馈回路：该回路解释归因来源、测试候选的数据变更，并针对五种论断类型说明每种论断分别需要什么样的证据以及什么样的……

    arXiv:2611.19698v1 Announce Type: cross  Abstract: Pretraining data curation decides what a model learns from, yet what makes a document worth learning from depends on what the model already knows. Influence-driven selectors already rank documents to improve one run; we argue that training-data attribution should steer pretraining by identifying testable data properties that become reusable curation criteria, evaluated on new data against cheaper selectors at matched total cost, discovery included. A document ranking is consumed by the run it was computed for, whereas an explained data property can be tested across corpora and checkpoints, especially where familiar quality signals diverge from measured usefulness. Because historical contribution, an understandable explanation, and future data value require distinct evidence, we specify a feedback loop that interprets attributed sources, tests candidate data changes, and states for five claim types what evidence each requires and what n
    
[^123]: 平台投递约束下健康消息传递的窗口感知调度：来自尼日利亚AI驱动的WhatsApp孕产妇与婴幼儿健康聊天机器人的证据

    Window-Aware Scheduling for Health Messaging under Platform Delivery Constraints: Evidence from an AI-Powered WhatsApp Maternal and Infant Health Chatbot in Nigeria

    [https://arxiv.org/abs/2611.02834](https://arxiv.org/abs/2611.02834)

    该研究首次量化了WhatsApp 24小时客户服务窗口对健康聊天机器人消息送达造成的损失，并将窗口感知调度形式化为决策问题，发现将关键医疗咨询服务以预批准模板发送可将送达率从几乎为零提升至约81.5%–86.8%。

    

    WhatsApp仅允许企业在用户最后一条消息后的24小时内发送自由格式的消息；在此客户服务窗口之外，只能发送预先批准的模板消息。健康聊天机器人继承了这一规则，但其造成的成本却很少被测量。我们分析了尼日利亚一个WhatsApp孕产妇健康聊天机器人发送给3,696位母亲的98,607条消息，并使用一个基本独立的数据导出作为复现验证。在窗口开启时，没有任何自由格式消息发送失败（35,500条中0条失败），而在恰好24小时处，失败率跃升了93.0个百分点（95%置信区间：87.0至99.1）。两个消息流程产生了66.1%的失败，其中包括一项“与医疗专业人员交谈”的服务提议——按原设计构建，在窗口已关闭的母亲中，每100位仅有0.3位能收到该提议。我们将窗口感知调度形式化为一个决策问题，其中包含一个已知价值为零的动作。基于模型的离线评估（对未确认送达的情况设定界限）估计，若将该提议作为已批准的模板发送，其送达率将达到81.5至86.8（原文摘要在此处截断）。

    arXiv:2611.02834v1 Announce Type: new  Abstract: WhatsApp lets a business send free-form messages only within 24 hours of a user's last message; outside this customer service window, only pre-approved templates are delivered. Health chatbots inherit this rule, but its cost is rarely measured. We analyse 98,607 messages sent to 3,696 mothers by a WhatsApp maternal health chatbot in Nigeria, with a largely separate export as replication. No free-form message failed with the window open (0 of 35,500), and failure jumped by 93.0 percentage points (95% CI 87.0 to 99.1) at exactly 24 hours. Two flows produced 66.1% of failures, including an offer to speak with a medical professional that, as built, reached 0.3 in 100 mothers whose window had closed. We formalise window-aware scheduling as a decision problem with an action of known zero value. Model-based offline evaluation, with bounds for unconfirmed delivery, estimates that sending the offer as an approved template would reach 81.5 to 86.8
    
[^124]: T2D：面向高效投机解码的目标模型到草稿模型剪枝与适配

    T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding

    [https://arxiv.org/abs/2610.34103](https://arxiv.org/abs/2610.34103)

    提出T2D框架，将草稿模型设计表述为优化问题，通过延迟感知的结构化剪枝和知识蒸馏直接从目标模型构建草稿模型，实现推理延迟与分布对齐的联合优化，从而提升投机解码效率。

    

    投机解码显著加速了大型语言模型（LLMs）中的自回归文本生成，但其有效性主要取决于两个关键因素：草稿模型与目标模型之间的分布对齐程度，以及草稿模型在推理过程中的延迟。然而，现有方法通常使用独立预训练的小型草稿模型，或者试图将目标模型剪枝到手动选择的架构，从而无法显式地平衡草稿模型对齐与token生成效率之间的权衡。为了解决这一缺陷，我们将草稿模型设计表述为一个优化问题，并提出了T2D框架，该框架通过延迟感知的结构化剪枝和知识蒸馏，直接从目标模型构建草稿模型。通过这种方式，T2D获得的草稿模型在实测推理延迟和目标模型响应的交叉熵损失上实现了联合优化。

    arXiv:2610.34103v1 Announce Type: cross  Abstract: Speculative decoding significantly accelerates autoregressive text generation in Large Language Models (LLMs), but its efficacy depends largely on two key factors: the distributional alignment between the draft and the target model, and the draft model's latency during inference. However, existing approaches typically utilize independently pretrained small draft models or seek to prune the target model to a manually chosen architecture, thereby failing to explicitly balance the trade-off between draft model alignment and token generation efficiency. To address this gap, we formulate draft model design as an optimization problem and propose T2D, a framework that constructs draft models directly from the target model using latency-aware structured pruning and knowledge distillation. In this manner, T2D obtains draft models that are jointly optimized for both measured inference latency and cross-entropy loss on the target model's response
    
[^125]: 一个教师，多个视角：降低在线策略自蒸馏中的参考敏感性

    One Teacher, Many Views: Reducing Reference Sensitivity in On-Policy Self-Distillation

    [https://arxiv.org/abs/2610.30880](https://arxiv.org/abs/2610.30880)

    本文发现在线策略自蒸馏中单一完整参考条件会导致教师分布对参考的选择高度敏感（参考诱导的目标不稳定性），并提出蒙特卡洛特权蒸馏方法，通过利用参考的多个视角来降低这种参考敏感性。

    

    在线策略自蒸馏（OPSD）通过在模型自身生成的轨迹上进行训练，并利用一个以参考解答为条件的特权副本提供密集的token级监督，从而提升推理能力。现有方法通常使用以完整参考为条件的单一教师分布。我们发现了这种形式的一个局限性：参考只是推理过程的一种实现方式。尽管它提供了关于答案的证据，但它同时编码了特定的顺序、措辞和求解路径。因此，以完整参考为条件可能会产生过度依赖于学生模型在推理时无法获得的信息的正确目标。我们证明，在保持问题和学生状态不变的情况下，用一个有效参考替换另一个有效参考，会显著改变教师分布，我们将这种现象称为参考诱导的目标不稳定性。为了解决这种不稳定性，我们引入了蒙特卡洛特权蒸馏（

    arXiv:2610.30880v1 Announce Type: cross  Abstract: On-policy self-distillation (OPSD) improves reasoning by training a model on its own trajectories with dense token-level supervision from a privileged copy conditioned on a reference solution. Existing methods typically use a single teacher distribution conditioned on the complete reference. We identify a limitation of this formulation: a reference is only one realization of the reasoning process. Although it provides evidence about the answer, it also encodes an ordering, phrasing, and solution path. Full-reference conditioning can therefore produce correct targets that depend excessively on information unavailable to the student at inference. We show that replacing one valid reference with another, while holding the problem and student state fixed, can substantially alter the teacher distribution, a phenomenon we call reference-induced target instability. To address this instability, we introduce Monte Carlo Privileged Distillation (
    
[^126]: 当多个选择都正确时：Jev及其他决策模型中的非对称概率分配

    When Multiple Choices Are Correct: Asymmetric Probability Allocation in Jev and Other Decision Models

    [https://arxiv.org/abs/2610.29217](https://arxiv.org/abs/2610.29217)

    该论文通过在三个数据集上评估三个决策模型，首次系统揭示了多正确答案场景下概率分配的不对称性问题——即使模型排序完全正确，仍有28%至50%的案例中至少一个正确选择的概率低于均匀概率1/n，且给相同选项分配的概率差距高达17至79个百分点。

    

    决策模型会返回候选选择上的归一化概率分布，下游应用可以利用这些概率在多个选择中进行筛选。尽管模型提供商强调这些概率的可靠性，但在单一正确答案任务上的校准并不能证明当存在多个正确选择时这些概率依然可靠。我们在三个多样化数据集（MetaTool、HotpotQA和ECtHR）上评估了三个决策模型（Jev、Liquid d1和GPT-6 Luna Decisions），以研究概率分配和阈值设定问题。研究发现，即使模型将所有正确选择都排在所有干扰项之上，在这些列表中仍有28%至50%的情况，至少有一个正确选择获得的概率低于均匀概率1/n（其中n为选择总数）。我们还向每个模型展示了同一正确选择的五个相同副本，观察到明显的概率差异，平均差距在17至79个百分点之间。我们进一步展示了这些分配不均……

    arXiv:2610.29217v1 Announce Type: new  Abstract: Decision models return normalized probability distributions over candidate choices, which downstream applications can use to select among choices. Although their providers emphasize the reliability of these probabilities, calibration on tasks with a single correct choice does not establish their reliability when multiple choices are correct. We evaluate three decision models (Jev, Liquid d1, and GPT-6 Luna Decisions) on three diverse datasets (MetaTool, HotpotQA, and ECtHR) to study probability allocation and thresholding. Even when models rank every correct choice above every distractor, in 28% to 50% of those lists, at least one correct choice receives a probability below the uniform probability of 1/n, where n is the number of choices. We also present each model with five identical copies of a correct choice and observe probability disparities, with mean gaps ranging from 17 to 79 percentage points. We further show how these allocatio
    
[^127]: 面向长程终端智能的智能体数据规模化扩展

    Scaling Agentic Data for Long-Horizon Terminal Intelligence

    [https://arxiv.org/abs/2610.13166](https://arxiv.org/abs/2610.13166)

    提出 TerminalHorizon，一个面向长程终端智能体的全自动化数据合成引擎，通过避免环境合成预先完成关键工作，生成能真正激发智能体探索、实施与验证能力的高质量长程训练数据。

    

    终端智能体正在从本地操作迈向完成真实世界的专业任务。短轨迹虽然能够展示命令和工具调用，但无法充分体现智能体如何通过探索积累证据、利用证据辅助判断、根据反馈持续调整策略，以及将中间结果转化为最终交付成果。高质量的长程轨迹能够在单一问题求解过程中捕捉这些智能体行为模式及其内在联系，为持续性自主工作提供更丰富的经验。然而，环境合成可能预先完成或简化这些行为模式背后的关键工作，从而消除了智能体本应执行的探索、实施和验证环节。为解决这一问题，我们提出了 TerminalHorizon，一个面向长程终端智能体的全自动化数据合成引擎。该方法从真实世界的专业（任务出发），……

    arXiv:2610.13166v1 Announce Type: new  Abstract: Terminal agents are moving beyond local operations toward completing real-world professional tasks. Short trajectories can demonstrate commands and tool calls, but they do not fully show how agents accumulate evidence through exploration, use it to inform judgments, continually adjust strategies based on feedback, and turn intermediate results into final deliverables. High-quality long-horizon trajectories capture these agentic behavioral patterns and their connections within a single problem-solving process, providing richer experience for sustained autonomous work. However, environment synthesis may complete or simplify the key work underlying these patterns in advance and thus remove the need for exploration, implementation, and verification that the agent was meant to perform. To address this, we introduce TerminalHorizon, a fully automated data synthesis engine for long-horizon terminal agents. Starting from real-world professional 
    
[^128]: 理解并缓解工具使用型LLM智能体中的幻觉逃逸

    Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents

    [https://arxiv.org/abs/2610.04409](https://arxiv.org/abs/2610.04409)

    该论文揭示了一种被单一配置评估掩盖的“幻觉逃逸”失效模式——现有缓解方法在调优配置上减少幻觉却在其他配置上加剧幻觉，并提出推理时方法EscapeGuard，通过冲突感知门控与配置增强注意力在缓解工具幻觉的同时防止幻觉逃逸。

    

    大型语言模型（LLM）作为调用工具的智能体，会引入工具幻觉：选择错误的工具或生成无效的调用。我们证明现有的缓解方法存在“幻觉逃逸”现象——这是一种被单一配置评估所掩盖的失效模式：在受控的配置变化下，这些方法在调优配置上减少幻觉，但在其他配置上却增加幻觉，从而抵消了收益。我们发现，当模型固有的工具使用倾向与工具配置发生冲突时，幻觉会激增，且现有方法会强化这些倾向。基于这些发现，我们提出了EscapeGuard，这是一种推理时方法，将冲突感知门控与基于配置的注意力增强相结合，在缓解工具幻觉的同时防止幻觉逃逸。在六个基准测试和多个模型上，EscapeGuard将工具选择幻觉降低了9.0个百分点，并降低了跨配置的……（原文摘要此处截断）

    arXiv:2610.04409v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) act as tool-invoking agents, which introduces tool hallucination: selecting incorrect tools or generating invalid calls. We show that existing mitigation methods exhibit Hallucination Escape, a failure mode hidden by single-configuration evaluation: under controlled configuration changes, they reduce hallucination on the tuned configuration but increase it on others, canceling out the gain. We find that hallucination spikes when a model's intrinsic tool-use tendencies conflict with the tool configuration, and that existing methods reinforce these tendencies. Building on these findings, we propose EscapeGuard, an inference-time method that combines conflict-aware gating with configuration-derived attention enhancement to mitigate tool hallucination while preventing escape. Across six benchmarks and multiple models, EscapeGuard reduces tool-selection hallucination by 9.0 pp, lowers the cross-configura
    
[^129]: GlitchPatch：通过局部重新分词修复冻结语言模型中的故障词元

    GlitchPatch: Repairing Glitch Tokens in Frozen Language Models via Local Retokenization

    [https://arxiv.org/abs/2610.04399](https://arxiv.org/abs/2610.04399)

    GlitchPatch提出了一种基于局部重新分词的修复框架，无需访问模型内部即可在冻结的大语言模型外部通过优化输入分词来修复故障词元，并揭示了BPE合并规则删除中修复率与对正常词元附带损害之间的权衡规律。

    

    故障词元（Glitch tokens）是词表中的一种异常词条，可能导致大语言模型（LLM）产生与输入不一致的输出。现有的修复方法需要访问模型内部结构，这使得它们对于冻结的模型检查点并不实用。我们研究了能否通过优化输入分词，在模型外部修复故障词元。针对BPE合并规则删除的实证研究表明：（1）删除故障词元的合并规则可以修复相当大比例的失败情况，但会破坏共享中间合并节点的正常词元，导致整体故障率上升；（2）不同的分解粒度会产生非单调的修复率，而对正常词元的附带损害则单调增长。基于这些发现，我们提出了GlitchPatch——一个基于局部重新分词的冻结语言模型修复框架，该框架包含两个阶段：离线阶段使用行为路径优化……（摘要在此处被截断）

    arXiv:2610.04399v2 Announce Type: replace-cross  Abstract: Glitch tokens are anomalous vocabulary entries that can cause large language models (LLMs) to produce outputs inconsistent with their inputs. Existing repair methods require access to model internals, making them impractical for frozen checkpoints. We investigate whether glitch tokens can be repaired outside the model by optimizing the input tokenization. An empirical study on BPE merge-rule deletion reveals that (1)deleting a glitch token's merge rule can fix a substantial fraction of failures, yet disrupting normal tokens sharing intermediate merge nodes causes the overall glitch rate to rise, and (2)different decomposition granularities yield non-monotonic fix rates while collateral damage on normal tokens grows monotonically. Motivated by these findings, we propose GlitchPatch, a repair framework for frozen language models based on local retokenization, consisting of two stages: the offline stage uses Behavioral Path Optimi
    
[^130]: 看到事实还不够：修复分阶段大语言模型智能体流水线中的上游故障

    Seeing the Facts Is Not Enough: Repairing Upstream Faults in Staged LLM Agent Pipelines

    [https://arxiv.org/abs/2609.32802](https://arxiv.org/abs/2609.32802)

    该研究发现，在分阶段LLM智能体流水线中，尽管上游故障消息里的事实数据大多得以保留，仅让后续智能体看到完整历史消息并不足以修复错误，而将原始问题重新提供给后续智能体（重新锚定）才能有效消除上游故障的影响。

    

    多智能体大语言模型系统通过让后续智能体看到更多信息来防御上游错误：完整的消息历史、共享消息池、检查者智能体。我们在GSM-Hard数学问题的四智能体流水线的第一条消息中植入了一个虚假步骤——一条要求将结果翻倍的指令，其中每个智能体只读取其前一个智能体的消息，并使用四个开源权重模型进行实验。事实在故障中得以保留：在超过90%的情况下，被注入故障的消息仍然列出了问题中的所有数字。然而，共享完整消息历史仅将Qwen3-14B在故障情况下的准确率从0.231提升到0.263，且没有其他模型获得更多提升。重新锚定，即将原始问题也交给后续智能体，使Qwen3-14B在故障情况下的准确率提高了一倍以上，并提升了所有模型的性能。只读取输出的检查者对任何模型都无帮助，而同一个拿到原始问题的检查者则几乎完全消除了故障的影响。仅对故障后紧随的智能体进行重新锚定……（原文摘要在此处截断）

    arXiv:2609.32802v2 Announce Type: replace  Abstract: Multi-agent LLM systems defend against upstream errors by letting later agents see more: the full message history, a shared message pool, an inspector agent. We plant a false step, an instruction to double the result, in the first message of a four-agent pipeline on GSM-Hard math problems, where each agent reads only its predecessor's message, and run it with four open-weight models. The facts survive the fault. In over 90% of cases the faulted message still lists every number of the problem. Yet sharing the full message history lifts accuracy under the fault only from 0.231 to 0.263 on Qwen3-14B, and no model gains more. Re-grounding, which hands the later agents the original problem as well, more than doubles Qwen3-14B's accuracy under the fault and raises it on every model. An inspector reading only the output helps no model, while the same inspector given the problem all but cancels the fault. Re-grounding only the agent right af
    
[^131]: 激活流：通过提升Logit路径制造用于引导的激活

    Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths

    [https://arxiv.org/abs/2609.32530](https://arxiv.org/abs/2609.32530)

    提出ActFlow方法，无需微调即可仅凭k个正确标签制造出用于引导沙袋模型的激活，并通过证明残差流到logit映射的浸没性质保证最小范数流的唯一性。

    

    激活引导在语言模型的残差流中添加一个方向，该方向通常是分别在有和没有期望行为时记录的平均激活之间的差异。而沙袋模型会故意表现不佳，因此无法记录具有期望行为的激活。我们提出了激活流，它无需微调，仅从 k 个正确标签即可制造出这些激活。ActFlow 设置目标 Logit，使每个标注样本的正确答案排在第一位，然后通过在某一层的所有 k 个残差流中添加同一个向量 x，使 Logit 沿直线向目标移动。我们证明了从残差流到 Logit 的映射在一般点上是一个浸没，因此最小范数流是唯一的，并且落在目标 Logit 的纤维上。我们还提出了 ActFlow₅，它在每一步仅保留雅可比矩阵的前五个奇异方向。我们在三个指令……

    arXiv:2609.32530v3 Announce Type: replace-cross  Abstract: Activation steering adds a direction to the residual stream of a language model, usually the difference between the mean activations recorded with and without a desired behavior. A sandbagging model deliberately underperforms, so the activations with the desired behavior cannot be recorded. We introduce Activation Flow (ActFlow), which manufactures these activations from $k$ correct labels without fine-tuning. ActFlow sets target logits that rank each labeled item's correct answer first, and moves the logits toward them along a straight line by adding one vector $x$ to all $k$ residual streams at one layer. We prove that the map from the residual stream to the logits is a submersion at a generic point, so the minimum-norm flow is unique and lands on the fiber of the target logits. We also introduce ActFlow$_5$, which instead keeps only the top five singular directions of the Jacobian at each step. We test both on three instruct
    
[^132]: IBM Granite 5.0 TurboCTC 语音识别模型的设计

    Design of the IBM Granite 5.0 TurboCTC ASR Model

    [https://arxiv.org/abs/2609.20104](https://arxiv.org/abs/2609.20104)

    Granite 5.0 Turbo CTC 是一个仅用公开数据训练的 4.7 亿参数语音识别模型，通过金字塔下采样、分块自注意力、Muon 优化器和推理优化等技术，在 Open ASR 排行榜上达到速度-精度 Pareto 前沿，速度比最快的竞争对手还快一倍。

    

    我们介绍了 Granite 5.0 Turbo CTC 的架构、训练方法和推理加速技术，这是一个拥有 4.7 亿参数的仅编码器模型，具有出色的速度-精度权衡。该架构在 Conformer 模块中采用基于带步长深度卷积的金字塔式时间下采样、块对角（分块）自注意力机制，并基于中间层的中间预测进行条件化。训练方面的亮点包括仅使用公开可用的数据、创新性地采用 Muon 优化器，以及平衡的数据采样。推理加速包括用线性层替代 1×1 卷积，以及优化 Conformer 模块中的注意力计算。综合这些设计，该模型在 Open ASR 排行榜的英语短音频语音识别任务中处于速度-精度 Pareto 前沿，同时速度是最快竞争模型的两倍。该模型可在宽松许可下使用，并可通过指定网址下载。

    arXiv:2609.20104v1 Announce Type: new  Abstract: We describe the architecture, training methodology and inference speedups of Granite 5.0 Turbo CTC, a 470 million parameter encoder-only model with an excellent speed-accuracy tradeoff. The architecture uses pyramidal temporal subsampling within Conformer blocks using strided depthwise convolutions, block-diagonal (chunk-wise) self-attention, and conditioning on intermediate predictions from the middle layer. Training highlights are the use of only publicly available data, the novel use of a Muon optimizer, and balanced data sampling. Inference speedups include replacing 1 x 1 convolutions with linear layers and optimizing the attention computation in the Conformer blocks. Collectively, these result in a model that is on the speed-accuracy Pareto frontier of the Open ASR leaderboard for English short-form ASR while being twice as fast as the fastest competitor. The model can be used under a permissive license and downloaded from https://
    
[^133]: 开放权重掩蔽内省：衡量语言模型能报告自身计算的什么

    Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation

    [https://arxiv.org/abs/2608.20569](https://arxiv.org/abs/2608.20569)

    该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。

    

    arXiv:2608.20569v1 公告类型：新 摘要：前沿模型能否内省其内部状态？最近的研究表明，在特定条件下，足够复杂的模型能够审计其内部，指出变化之处，并自信地报告。我们在来自七个家族的八个开放权重模型上测试了这一说法，发现没有这种能力：当被问及其自身计算是否被改变时，没有一个模型的回答优于随机水平。为了测试这一点，我们构建了开放权重掩蔽内省（OWMI）框架，该框架干预残差流站点、注意力头和稀疏自编码器特征，然后在答案必须击败的零假设条件下询问模型关于变化的情况：未做任何改变的模拟运行、影响匹配的随机扰动，以及仅看到可见输出的纯文本观察者。在超过78,000次测量中，没有任何模型的报告能区分真实干预与模拟干预，优于随机水平（AUROC约0.5007），且等价性检验...

    arXiv:2608.20569v1 Announce Type: new  Abstract: Are frontier models able to introspect about their internal states? Recent work suggests that under certain conditions a complex enough model can audit its own internals, call out what changed, and report back confidently about it. We tested that claim on eight open-weight models from seven families and found no such ability: asked whether their own computation had been altered, none answered better than chance. To test it we built Open-Weight Masked Introspection (OWMI), a framework that intervenes on residual-stream sites, attention heads and sparse-autoencoder features, then interrogates the model about the change against the null conditions an answer has to beat: sham runs where nothing was altered, impact-matched random perturbations, and a text-only observer that sees only the visible output.   Over 78,000 measurements, no model's report discriminates a real intervention from a sham beyond chance (AUROC ~0.5007), and an equivalence
    
[^134]: ConRub-Med：基于共识量规的开放式医学问答强化学习

    ConRub-Med: Reinforcement Learning with Consensus Rubrics for Open-Ended Medical Question Answering

    [https://arxiv.org/abs/2608.10996](https://arxiv.org/abs/2608.10996)

    该论文提出ConRub-Med方法，通过三个异构语言模型独立生成评估标准并经共识审查筛选，结合三态评分（区分正确覆盖、信息缺失与错误声明）构建可扩展的共识量规，为开放式医学问答的强化学习提供低成本且具临床依据的奖励信号。

    

    带有可验证奖励的强化学习在数学和编程领域尤为有效，因为这些领域的答案可以自动检查。然而，许多开放式医学问题缺乏同样廉价的结果验证器：模型的回答可能部分正确、信息不完整，或包含具有临床后果的错误。由医生撰写或验证的量规能够提供强有力的临床依据，但在每个实例中都引入专家参与成本高昂，而由模型生成的量规使这种监督方式具备了可扩展性。我们提出ConRub-Med，以在量规反馈从构建到策略优化的整个过程中保留有价值的区分信息。对于每个提示，三个异构语言模型独立提出原子化评估标准；随后由一个独立的模型进行审查，仅保留获得全部三个生成器语义支持的标准。三态评分机制可区分标准被正确覆盖、信息缺失以及错误声明三种情况。错误声明将获得负奖励而非零奖励（摘要在此处似乎被截断）。

    arXiv:2608.10996v2 Announce Type: replace  Abstract: Reinforcement learning with verifiable rewards has been especially effective in mathematics and coding, where answers can be checked automatically. Many open-ended medical questions lack comparably cheap outcome verifiers: responses may be partly correct, incomplete, or contain clinically consequential errors. Rubrics written or validated by physicians offer strong clinical grounding, but involving experts in every instance is costly. Model-generated rubrics make this supervision scalable. We introduce \conrub{} to preserve useful distinctions as rubric feedback moves from construction to policy optimization. For each prompt, three heterogeneous language models propose atomic criteria independently; a separate model reviews them, retaining only criteria with semantic support from all three generators. Three-State scoring distinguishes correct coverage, missing information, and incorrect claims. Errors receive negative rather than zer
    
[^135]: OpenVisTool：合成有指导性的视觉工具使用轨迹的开放配方

    OpenVisTool: An Open Recipe for Synthesizing Instructive Visual Tool-Use Trajectories

    [https://arxiv.org/abs/2608.08557](https://arxiv.org/abs/2608.08557)

    OpenVisTool提出仅保留答案正确且工具观察对答案有因果贡献的轨迹，为多模态智能体的视觉工具学习合成真正有指导性的训练数据。

    

    视觉工具使用已成为多模态智能体在固定图像编码之外主动获取证据的一项基础能力。现有的主流方法从经过答案正确性筛选的教师生成轨迹中学习这一能力，隐含地假设每个成功的示范都能提供有效监督。我们认为这一假设是有缺陷的：强大的教师模型通常无需其工具调用也能得出正确答案，模仿这类轨迹只会让学生学到“工具调用伴随正确答案出现”，而不是“工具观察为答案提供了依据”。我们提出了OpenVisTool，一个用于构建有指导性的视觉工具使用轨迹的开放框架，该框架能为工具学习提供有效监督。其核心洞见是：只有当轨迹的答案正确（结果有效性），且其工具观察对得出该答案有因果贡献（因果效用）时，该轨迹才应被保留。

    arXiv:2608.08557v3 Announce Type: replace  Abstract: Visual tool use has emerged as a fundamental capability for multimodal agents to actively acquire evidence beyond a fixed image encoding. The prevailing recipe learns this capability from teacher-generated trajectories filtered for answer correctness, implicitly assuming that every successful demonstration provides effective supervision. We argue this assumption is flawed: a strong teacher often reaches the correct answer without needing its tool calls, and imitating such trajectories teaches a student that tool calls accompany correct answers, not that tool observations ground them. We present OpenVisTool, an open framework for constructing instructive visual tool-use trajectories that provide effective supervision for tool learning. The key insight is that a trajectory should be retained only if its answer is correct (outcome validity) and its tool observations causally contribute to that answer (causal utility). The framework oper
    
[^136]: 语言模型泛化出类人的语序偏好

    Language Models Generalize to Human-like Word Order Preferences

    [https://arxiv.org/abs/2608.05028](https://arxiv.org/abs/2608.05028)

    研究发现，语言模型在训练中从未接触过多修饰语名词短语的情况下，仍能泛化出与人类学习者一致的辖域同构语序偏好。

    

    语言习得中的一个核心问题是：语言偏差是否能够从在欠定输入上进行操作的通用学习机制中产生。人工语言学习研究表明，人类学习者能够可靠地超越所提供的证据进行泛化，其中包括偏好与辖域同构的名词短语修饰语顺序。在这项工作中，我们研究语言模型在类似条件下是否表现出同样的偏差。我们创建了一个受控的学习环境：在一个语料库上训练模型，该语料库中所有包含多个修饰语的名词短语均已被移除，从而消除了关于修饰语排序的直接证据，随后在包含多个修饰语的句子上对模型进行评估。在三种模型规模上，我们发现尽管模型在训练中从未见过辖域同构顺序，它们却始终一致地偏好此类顺序。这些偏好的强度随修饰语类型的不同而变化。为探究这些偏好的来源，我们进一步进行分析（摘要在此处截断）

    arXiv:2608.05028v2 Announce Type: replace  Abstract: A central question in language acquisition is whether linguistic biases can emerge from general learning mechanisms operating over underdetermined input. Artificial Language Learning (ALL) studies have shown that human learners reliably generalize beyond the evidence provided, including by preferring scope-homomorphic noun phrase modifier orders. In this work, we investigate whether language models exhibit the same bias under similar conditions. We create a controlled learning environment in which models are trained on a corpus where all noun phrases containing multiple modifiers have been removed, eliminating direct evidence about modifier ordering, and are then evaluated on multiple modifier sentences. Across three model sizes, we find that they consistently prefer scope-homomorphic orders despite never observing them during training. These preferences vary in strength by modifier type. To investigate the source of these preference
    
[^137]: 个性化幻象：大语言模型如何捏造用户画像，以及为何自我监控会产生误导

    The Personalization Mirage: How LLMs Fabricate User Profiles, and Why Self-Monitoring Misleads

    [https://arxiv.org/abs/2608.04570](https://arxiv.org/abs/2608.04570)

    该论文提出PMOI Bench基准，首次系统量化了个性化大语言模型的“过度推断”现象——模型平均41.6%的用户画像陈述缺乏证据支持，且模型自我报告的过度推断程度与外部评估呈负相关，证明自我监控机制会产生误导。

    

    个性化大语言模型利用记忆来定制其回复，但它们生成的用户属性可能超出已有证据的范围。我们将这种行为作为过度推断进行研究，并引入了PMOI Bench（个性化记忆过度推断基准）。该基准结合了150个人物设定、六项个性化任务和一个四分类的证据支持分类体系。在对来自七个模型家族的12个模型共143,616条判定陈述的评估中，每个模型对其35%-49%的陈述进行了过度推断（平均41.6%）。在400条陈述上，主要判定者与三名人类标注者的多数意见一致，在四分类体系上Cohen's kappa系数为0.87，在二元过度推断判定上为0.90。在所测试的模型中，自我报告的过度推断与外部判定的过度推断呈负相关（rho=-0.60，探索性结果）；在引入第二判定者后该关联减弱。然而，在同一模型内部，自我审计有助于按过度推断程度对回复进行排序（AUROC为0.58-0.83）。在一个受控子集中，将任务相关证据从三条扩展到八条……（摘要原文在此处截断）

    arXiv:2608.04570v2 Announce Type: replace  Abstract: Personalized LLMs use memory to tailor their responses, but the user attributes they generate may go beyond the evidence. We study this behavior as over-inference (OI) and introduce PMOI Bench (Personalization Memory Over-Inference Benchmark). It combines 150 personas, six personalization tasks, and a four-way evidence-support taxonomy. Across 143,616 judged claims from 12 models in seven families, every model over-infers 35%-49% of its claims (41.6% on average). On 400 claims, the primary judge agrees with the majority of three human annotators at Cohen's kappa=0.87 for the four-way taxonomy and 0.90 for binary OI. Self-reported OI is negatively correlated with externally judged OI across the tested models (rho=-0.60, exploratory); the association weakens with a second judge. Within a model, however, self-audit helps rank responses by OI (AUROC 0.58-0.83). In a controlled subset, expanding task-relevant evidence from three to eight 
    
[^138]: 别让我主动提问：大语言模型在溯因推理中的主动多轮信息获取方面表现出不足

    Don't Let Me Ask for It: LLMs Show Deficiencies in Active Multi-Turn Information Acquisition for Abductive Inference

    [https://arxiv.org/abs/2608.03388](https://arxiv.org/abs/2608.03388)

    本文提出“外星人绑架游戏”交互式探针，发现大语言模型在需要主动多轮获取信息的溯因推理任务中表现不佳，预先一次性提供证据的成功率显著高于分轮提供，部分模型要么过早下结论、要么耗尽轮次仍无法收敛。

    

    溯因推理要求形成能够解释所观察到证据的假设，并随着新证据的出现对其进行修正。虽然大语言模型（LLMs）通常在解决溯因推理任务的正确性方面被评估，但人们对它们如何获取证据、更新假设以及何时决定停止却知之甚少。我们引入了“外星人绑架游戏”，这是一个用于研究不同交互模式下这些行为的交互式探针。这些模式在证据是预先一次性提供还是分多轮提供，以及查询是由模型自主选择还是由神谕提供示例等方面有所不同。在所有模型中，预先一次性提供证据比分多轮提供证据能带来更高的成功率。在多轮设置中，一些模型在尚未用完可用证据时就提前做出结论，而另一些模型则耗尽全部轮次预算仍未收敛。当示例由神谕提供时，模型也获得了更高的成功率。

    arXiv:2608.03388v2 Announce Type: replace  Abstract: Abductive reasoning requires forming hypotheses that explain observed evidence and revising them as new evidence becomes available. While large language models (LLMs) are often evaluated on whether they solve abductive reasoning tasks correctly, less is known about how they acquire evidence, update their hypotheses, and decide when to stop. We introduce Alien Abduction game, an interactive probe for studying these behaviours under different interaction modes. The modes vary in whether evidence is provided upfront or across turns, and whether queries are selected by the model or examples are provided by the oracle. Across models, providing evidence upfront leads to higher success rates than distributing it across turns. In multi-turn settings, some models commit before using the available evidence, while others exhaust the turn budget without converging. Models also achieve higher success rates when examples are provided by the oracle
    
[^139]: CRISP：面向高效深度搜索智能体训练的关键步骤感知

    CRISP: Critical Step Perception for Training Efficient Deep Search Agents

    [https://arxiv.org/abs/2608.01867](https://arxiv.org/abs/2608.01867)

    CRISP通过关键步骤感知区分必要证据收集与冗余工具交互，并据此设计训练奖励，在保留关键步骤的同时剪除冗余步骤，从而训练出更高效的深度搜索智能体。

    

    大型语言模型（LLMs）正日益被扩展为深度搜索智能体，通过与外部搜索和浏览工具的多步交互来解决复杂问题。然而，现有智能体往往会产生大量的计算和交互成本，生成包含冗余查询、低效探索和无关观察的冗长轨迹。现有的效率导向方法通常鼓励智能体减少工具使用频率，但将所有工具交互一视同仁地处理，也可能抑制收集必要证据的关键步骤。在本文中，我们提出了CRISP，一个通过关键步骤感知来训练高效深度搜索智能体的框架。与以往统一惩罚工具使用的效率方法不同，CRISP能够区分收集必要证据的交互与冗余交互，并通过塑造训练奖励来保留前者、剪除后者，从而提升效率。

    arXiv:2608.01867v3 Announce Type: replace  Abstract: Large language models (LLMs) are increasingly extended into deep search agents that solve complex questions through multi-step interaction with external search and browsing tools. However, existing agents often incur substantial computational and interaction costs, generating lengthy trajectories that contain redundant queries, inefficient exploration, and irrelevant observations. Existing efficiency-oriented methods usually encourage agents to use tools less frequently, but treating all tool interactions uniformly may also suppress steps that gather necessary evidence. In this paper, we propose CRISP, a framework for training efficient deep search agents through critical step perception. Unlike prior efficiency methods that uniformly penalize tool use, CRISP distinguishes interactions that gather necessary evidence from redundant ones and shapes the training reward to preserve the former while pruning the latter, improving efficienc
    
[^140]: 语言平等是有代价的：对欧盟24+语言的多轮LLM性能的系统性研究

    Language Equality has a Price: A Systematic Investigation of Multi-turn LLM Performance for EU-24+

    [https://arxiv.org/abs/2608.01395](https://arxiv.org/abs/2608.01395)

    该研究通过30种语言的多轮自我对弈对话游戏系统评估发现，没有开源LLM能很好地覆盖欧盟24种官方语言，商业系统即使在小语种（公开网络文本少四个数量级）中仍保持领先，证明语言平等可以实现，但无法仅依靠公开爬取的数据达成。

    

    我们将大型语言模型（LLM）评估为语言智能体，让其在自我对弈中玩目标导向的对话游戏，覆盖30种语言：即24种欧盟官方语言加上另外六种语言。与静态评估或基于偏好的评估不同，这一范式是多轮的、无需参考答案且可程序化评分的；由于游戏机制与语言无关，只需对一组固定的游戏文件进行本地化和验证即可扩展到新语言，无需编写参考答案。在评估九个开源权重模型和商业LLM后，我们发现没有任何开源模型能很好地覆盖欧盟24种官方语言：在每一种官方语言中，两个商业系统的得分都超过所有开源模型，而其中最弱的两个模型在欧盟24种语言上的平均得分低于40分。即使在公开网络文本少四个数量级的语言中，商业系统仍保持领先，这表明语言上的平等是可以实现的，但仅靠公开网络爬取的数据是不够的。模型的母语区域会为其带来提升……

    arXiv:2608.01395v2 Announce Type: replace-cross  Abstract: We evaluate large language models (LLMs) as language agents playing goal-directed dialogue games in self-play across 30 languages: the 24 official EU languages plus six others. Unlike static or preference-based evaluation, this paradigm is multi-turn, reference-free and programmatically scored, and because the game mechanics are language-agnostic it extends to a new language by localising and verifying a fixed set of game files, without authoring reference answers. Evaluating nine open-weight and commercial LLMs, we find that no open-weight model covers the EU-24 well: in every official language both commercial systems outscore every open-weight model, and the two weakest average below 40 points across the EU-24. The commercial systems stay ahead even in languages with four orders of magnitude less public web text, showing that linguistic parity is achievable, but not from public crawls alone. A model's home region lifts it wit
    
[^141]: 从求解器到研究：大型语言模型驱动的研究前沿形式化数学

    From Solvers to Research: Large Language Model-Driven Formal Mathematics at the Research Frontier

    [https://arxiv.org/abs/2607.07779](https://arxiv.org/abs/2607.07779)

    本综述系统梳理了LLM驱动的形式化数学进展（涵盖训练策略、推理时搜索与智能体工作流三大方向），并强调从求解明确定义的问题迈向真正的数学研究，关键在于形式化证明之外还需捕捉问题的本意并融入专家判断。

    

    大型语言模型在为明确定义的数学问题生成机器可检验的证明方面取得了快速进展。然而，将这一进展扩展到研究层面的数学，需要的不仅仅是解决孤立的定理。研究工作涉及选择问题、发展定义与猜想、连接不同结果，以及将形式化证明与专家判断相结合。本综述考察了LLM驱动的系统如何支持这些更广泛的活动。我们回顾了形式化数学的任务、数据集和自动形式化，并将证明生成方法归纳为三个相互重叠的领域：训练策略、推理时搜索与适应、以及智能体工作流。随后，我们考察了基准测试结果、若干代表性研究项目以及支持协作数学研究的平台。贯穿全文的一个核心区分是：通过形式化证明的机器检验本身，并不能证明该证明真正捕捉了所要研究的数学问题，也无法等同于做出了新的数学贡献。

    arXiv:2607.07779v4 Announce Type: replace-cross  Abstract: Large language models have made rapid progress in generating machine-checked proofs for well-defined mathematical problems. Extending this progress to research mathematics requires more than solving isolated theorems. Research involves choosing questions, developing definitions and conjectures, connecting results, and combining formal proofs with expert judgment. This survey examines how LLM-driven systems can support these broader activities. We review formal-mathematics tasks, datasets, and autoformalization, and organize proof-generation methods into three overlapping areas: training strategies, inference-time search and adaptation, and agentic workflows. We then examine benchmark results, selected research projects, and platforms for collaborative mathematical work. A central distinction runs throughout the survey: checking a formal proof does not by itself establish that it captures the intended problem or makes a new math
    
[^142]: 锚定学生所到之处：面向英文证据跨语言RAG的教师正则化强化学习

    Anchor Where the Student Goes: Teacher-Regularized RL for English-Evidence Cross-Lingual RAG

    [https://arxiv.org/abs/2607.02966](https://arxiv.org/abs/2607.02966)

    TR-RAG通过冻结教师模型在学生访问的前缀上提供密集的反向KL锚定，结合跨语言任务奖励进行强化学习，有效解决英文证据跨语言RAG中的语言漂移和证据误用问题，甚至能让小模型在BioASQ上超越70B教师。

    

    跨语言检索增强生成（RAG）常常需要依据英文段落来回答非英语问题。在这种英文证据场景下，大语言模型往往漂移到英文表达，并且对证据的使用不可靠。这两种失败都依赖于前缀：早期出现的一个偏差会使之后的所有内容都随之偏移。然而，基于黄金前缀的监督永远看不到这些偏差（前缀不匹配问题），而序列级别的奖励则只能提供稀疏、高方差的更新。我们提出TR-RAG，一种教师正则化的强化学习方法，它将跨语言任务奖励与在线策略蒸馏相结合。一个冻结的教师模型仅在学生访问过的前缀上被查询，提供密集的反向KL锚定，训练时仅需额外一次前向传播。在三个基准测试和两个骨干模型上，TR-RAG在所有设置中都取得了最佳综合得分，并且消融实验表明它优于各个单独组件。在BioASQ上，一个紧凑的学生模型在字符3-gram召回率上甚至超越了其70B的教师模型。

    arXiv:2607.02966v3 Announce Type: replace  Abstract: Cross-lingual retrieval-augmented generation (RAG) must often answer non-English questions from English passages. In this English-evidence regime, LLMs tend to drift into English and use the evidence unreliably. Both failures are prefix-dependent: an early slip shifts everything after it. Yet supervision on gold prefixes never sees these slips (prefix mismatch), and sequence-level rewards give sparse, high-variance updates. We propose TR-RAG, a teacher-regularized RL method. It combines a cross-lingual task reward with on-policy distillation. A frozen teacher, queried only on student-visited prefixes, provides a dense reverse-KL anchor that costs one extra forward pass in training. Across three benchmarks and two backbones, TR-RAG attains the best composite score in every setting and, in ablations, beats each ingredient alone. On BioASQ, a compact student even surpasses its 70B teacher on character 3-gram recall. Where a reward-only 
    
[^143]: 基于渐进式语码转换的高效多语言推理迁移

    Efficient Multilingual Reasoning Transfer via Progressive Code-Switching

    [https://arxiv.org/abs/2607.00485](https://arxiv.org/abs/2607.00485)

    该论文提出了无需评判模型、仅需轻量级离线翻译的渐进式语码转换框架（PCS），通过语码转换推理轨迹的冷启动监督微调与自适应步级语言一致性课程的强化学习，使大型推理模型高效地将英语推理能力迁移至其他语言并保持语言一致性。

    

    大型推理模型（LRMs）在英语中展现出强大的推理能力，但当需要在其他语言中进行推理时，往往无法同时保持准确性和语言一致性。现有的迁移方法通常依赖于从更强的LRM蒸馏得到的目标语言推理轨迹，或依赖外部评判模型提供的在线监督，这些方法的扩展成本高昂。我们提出了PCS（Progressive Code-Switching，渐进式语码转换），一个无需评判模型、监督高效的迁移框架，仅需轻量级的离线翻译。PCS首先通过将英语推理轨迹中30%的推理行翻译成目标语言来构建语码转换的推理轨迹，用于冷启动监督微调。随后，它采用带有自适应步级语言一致性（SLC）课程的强化学习，逐步提高目标语言的使用阈值，直到模型几乎完全以目标语言进行推理。在两个数学基准、五个训练（语言）上的实验……（摘要原文此处截断）

    arXiv:2607.00485v3 Announce Type: replace  Abstract: Large reasoning models (LRMs) achieve strong reasoning performance in English, yet often fail to maintain both accuracy and language consistency when required to reason in other languages. Existing transfer approaches typically rely on target-language reasoning traces distilled from stronger LRMs or online supervision from external judge models, which are expensive to scale. We propose PCS (Progressive Code-Switching), a judge-free, supervision-efficient transfer framework requiring only lightweight offline translation. PCS first constructs code-switched reasoning traces by translating 30% of English reasoning lines into the target language for cold-start supervised fine-tuning. It then applies reinforcement learning with an adaptive step-level language consistency (SLC) curriculum, progressively raising the target-language threshold until the model reasons almost entirely in the target language. Across two math benchmarks, five trai
    
[^144]: 规模化弹夹：在大规模文档集合上训练模块化KV缓存

    Cartridges at Scale: Training Modular KV Caches over Large Document Collections

    [https://arxiv.org/abs/2606.04557](https://arxiv.org/abs/2606.04557)

    提出CAS训练框架，通过动态干扰项混合和内存高效的预算管理器实现可组合的多弹夹KV缓存训练，可扩展至超过百万token的文档集合，并比单体弹夹提升10-31个百分点。

    

    大型语言模型能够对长上下文进行推理，然而对数百万个token进行预填充是浪费的，因为其中许多内容在不同查询之间保持静态。弹夹通过将文档集合蒸馏为可复用的键值（KV）缓存来解决这一问题，从而在保持准确性的同时消除预填充。该方法的一个关键局限在于弹夹是单体且不可组合的：将整个集合编码为单个KV块无法扩展，而简单混合独立训练的弹夹会导致性能崩溃至接近随机水平。我们提出了规模化弹夹（CAS），这是一个用于可扩展多弹夹学习的训练框架，具有动态干扰项混合机制和一个内存高效的预算管理器，可以在GPU与持久化存储之间轮转数百个按文档划分的弹夹。我们的方法可扩展至超过一百万token的文档集合，相比单体弹夹提升了10-31个百分点。

    arXiv:2606.04557v2 Announce Type: replace  Abstract: Large Language Models can reason over long contexts, yet prefilling millions of tokens is wasteful as much of the content remains static across queries. Cartridges (Eyuboglu et al., 2026) address this by distilling document collections into reusable key-value (KV) caches that eliminate prefilling while preserving accuracy. A critical limitation of this approach is that cartridges are monolithic and non-compositional: encoding an entire collection into a single KV block does not scale, and naively mixing cartridges trained in isolation collapses performance to near chance. We introduce Cartridges at Scale (CAS), a training framework for scalable multi-cartridge learning with dynamic distractor mixing and a memory-efficient budget manager that rotates hundreds of per-document cartridges between GPU and persistent storage. Our approach scales to collections exceeding a million tokens, improving over a monolithic cartridge by 10--31 poin
    
[^145]: 隐式分层GRPO：将工具调用与执行解耦以实现工具集成的数学推理

    Implicit Hierarchical GRPO: Decoupling Tool Invocation from Execution for Tool-Integrated Mathematical Reasoning

    [https://arxiv.org/abs/2605.18500](https://arxiv.org/abs/2605.18500)

    该论文首次提出并形式化了将工具调用与执行解耦的问题，通过带有显式控制的延迟执行和分层控制框架，提出了IH-GRPO算法，使隐式分层策略在单次logit空间更新下即可实现与显式分层策略等效的行为，从而显著提升大语言模型工具集成的数学推理能力。

    

    大型语言模型越来越多地利用工具调用来增强其推理能力。然而，现有方法通常将工具调用与立即执行紧密耦合。这种即时的工具交互可能会破坏大语言模型推理的连贯性并限制其表达能力，最终导致推理性能下降。为此，我们首次提出并形式化了在推理过程中将工具调用与执行解耦的问题，并引入带有显式控制的延迟执行来增强工具集成推理（TIR）。此外，我们提出了一个分层控制框架，并从理论上推导出一个代理损失，使隐式分层策略能够在单次logit空间更新下学习到与显式分层策略等效的行为，由此提出了IH-GRPO算法。大量实验表明，IH-GRPO取得了显著的绝对性能提升。

    arXiv:2605.18500v2 Announce Type: replace  Abstract: Large language models (LLMs) have increasingly leveraged tool invocation to enhance their reasoning capabilities. However, existing approaches typically tightly couple tool invocation with immediate execution. Such immediate tool interaction may disrupt the reasoning coherence of LLMs and constrain their expressivity, ultimately degrading reasoning performance. To this end, for the first time, we propose and formalize the problem of decoupling tool invocation from execution during reasoning, and introduce delayed execution with explicit control to enhance tool-integrated reasoning (TIR). Furthermore, we propose a hierarchical control framework and theoretically derive a surrogate loss that enables an implicitly hierarchical policy to learn behavior equivalent to that of an explicit hierarchical policy under a single logit-space update, leading to the proposed IH-GRPO algorithm. Extensive experiments on IH-GRPO achieve absolute improv
    
[^146]: 已做基准测试却未衡量实效——生成式AI应根据现实世界效用进行评估

    Benchmarked Yet Not Measured -- Generative AI Should be Evaluated Against Real-World Utility

    [https://arxiv.org/abs/2605.06856](https://arxiv.org/abs/2605.06856)

    该论文通过28个部署案例指出基准测试成绩不能等同于现实世界效用，并识别出代理替代、时间性失效和分布性掩盖三种失效模式，提出以利益相关者为中心的效用评估框架（SCU-Eval），主张直接衡量生成式AI对特定利益相关者的真实影响。

    

    这是一篇立场论文，认为基准测试性能为模型能力提供了有价值的证据，但并不能自动确立其在现实世界部署中的效用。我们质疑那种仅凭基准测试的提升就声称能带来人类福祉改善、却不直接衡量实际结果的做法。通过分析28个部署案例，我们识别出三种反复出现的失效模式：代理替代、时间性失效和分布性掩盖。我们倡导以利益相关者为中心的效用评估框架（SCU-Eval），这一概念框架将效用定义为相对于适当基线、对特定利益相关者重要的结果所发生的变化，并在目标、情境、子群体和时间跨度等多个维度上评估该效用。SCU-Eval并非要取代基准测试，而是厘清基准测试何时能够反映现实世界效用，并为高风险领域中评估利益相关者的实际结果提供具体且面向特定领域的建议。

    arXiv:2605.06856v3 Announce Type: replace-cross  Abstract: This position paper argues that benchmark performance provides valuable evidence of model capability, but does not automatically establish real-world deployment utility. We challenge the practice of using benchmark gains to make stronger claims about human benefit without directly measuring those outcomes. Drawing on 28 deployment cases, we identify three recurring failures: proxy displacement, temporal collapse, and distributional concealment. We advocate Stakeholder-Centered Utility Evaluation (SCU-Eval), a conceptual framework that defines utility as the change in an outcome that matters to a specific stakeholder relative to an appropriate baseline, and evaluates that utility across goals, contexts, subgroups, and time horizons. Rather than replacing benchmarks, SCU-Eval clarifies when they reflect real-world utility and offers concrete, domain-specific recommendations for evaluating stakeholder outcomes in high-stakes setti
    
[^147]: 使用最小翻译对对手语模型进行针对性语言学分析

    Targeted Linguistic Analysis of Sign Language Models with Minimal Translation Pairs

    [https://arxiv.org/abs/2604.27232](https://arxiv.org/abs/2604.27232)

    本文提出了美国手语最小翻译对基准数据集ASL-MTP，用于针对性分析手语模型捕捉手语语言现象及利用多发音器官线索的能力。

    

    手语模型在历史上一直落后于口语（文本和语音）模型。近期的研究极大地提升了手语模型在手语翻译和孤立手语识别等任务上的性能。然而，现有模型在多大程度上捕捉了手语的各种语言现象，以及它们如何有效利用手语中多个发音器官（手、上半身、面部）提供的线索，仍不明确。我们引入了一个新的美国手语基准数据集——ASL最小翻译对，该数据集按多种手语语言现象类型划分，并配有对应的最小翻译对，用于开展此类语言学分析。作为案例研究，我们使用ASL-MTP分析了一个最先进的ASL到英语翻译模型。我们通过在训练和推理阶段消融各种输入线索，并在ASL-MTP所涵盖的语言现象上进行评估，对该模型进行了针对性分析。我们的结

    arXiv:2604.27232v4 Announce Type: replace  Abstract: Models of sign language have historically lagged behind those for spoken language (text and speech). Recent work has greatly improved their performance on tasks like sign language translation and isolated sign recognition. However, it remains unclear to what extent existing models capture various linguistic phenomena of sign language, and how well they use cues from the multiple articulators used in sign language (hands, upper body, face). We introduce a new benchmark dataset for American Sign Language, ASL Minimal Translation Pairs (ASL-MTP), divided into multiple types of sign language phenomena and corresponding minimal pairs of translations, for performing such linguistic analyses. As a case study, we use ASL-MTP to analyze a state-of-the-art ASL-to-English translation model. We conduct a targeted analysis of the model by ablating various input cues during training and inference and evaluating on the phenomena in ASL-MTP. Our res
    
[^148]: 减少自动驾驶中视觉语言模型合成生成的多选题问答中的文本偏差

    Reducing Text Bias in Synthetically Generated MCQAs for VLMs in Autonomous Driving

    [https://arxiv.org/abs/2602.17677](https://arxiv.org/abs/2602.17677)

    该研究揭示了自动驾驶MCQA基准中存在严重的文本偏差（模型不看图像盲答也能远超随机水平，微调后更甚），并提出一种简单有效的干扰项选择方法来去除隐藏文本线索，使评测真实反映视觉语言模型的感知理解能力。

    

    多选题问答（MCQA）基准是衡量视觉语言模型（VLM）在驾驶任务中性能的公认标准。本文广泛研究了一个已知现象：MCQA极易受隐藏文本线索的影响，使模型能够利用语言模式而非视觉内容来答题。我们在五个驾驶数据集（两个内部数据集和三个公开数据集）上的实验结果表明，前沿模型在完全没有视觉上下文的情况下进行推理，准确率仍超出随机猜测7-56个百分点。更关键的是，当我们在相同基准上微调开源权重模型时，盲答准确率超出随机猜测达37-74个百分点，揭示出比预训练模型所显示的更为严重的偏差。为确保基准测试性能能够准确反映模型的感知理解能力，我们提出了一种简单有效的干扰项选择方法，可以从大语言模型生成的MCQA中去除隐藏的文本线索。

    arXiv:2602.17677v2 Announce Type: replace-cross  Abstract: Multiple Choice Question Answering (MCQA) benchmarks are an established standard for measuring Vision Language Model (VLM) performance in driving tasks. In this paper, we extensively study a known phenomenon that MCQAs are highly susceptible to hidden textual cues that allow models to exploit linguistic patterns rather than visual context. Our results across five driving datasets (two internal and three public) show that inference with frontier models without any visual context exceeds chance by 7-56% points. More critically, when we fine-tune open-weight models on the same benchmarks, blind answer accuracy increases to 37-74% points above chance, revealing a far more severe bias than indicated by pre-trained models. To ensure benchmark performance accurately reflects a model's perceptual understanding, we propose a simple and effective distractor selection method that removes hidden textual cues from LLM-generated MCQAs. On th
    
[^149]: SPES：面向专家混合语言模型的内存高效去中心化预训练

    SPES: Memory-Efficient Decentralized Pretraining of Mixture-of-Experts Language Models

    [https://arxiv.org/abs/2602.11543](https://arxiv.org/abs/2602.11543)

    SPES框架让每个节点仅训练一部分专家并定期与其他节点同步，同时结合专家合并预热策略，实现了专家混合语言模型的内存高效去中心化预训练。

    

    预训练大型语言模型（LLM）通常需要配备数千块高显存GPU（如H100/A100）的集中式集群。近期的去中心化训练方法通过采用联邦优化来降低通信开销，但仍需在每个节点上训练整个模型，因而依然受GPU显存限制的约束。在本工作中，我们提出了稀疏专家同步（SParse Expert Synchronization，SPES），这是一个面向专家混合（MoE）LLM预训练的内存高效去中心化框架。SPES在每个节点上仅训练一部分专家，显著降低了显存占用。每个节点更新其本地专家并定期与其他节点同步，在避免全参数传输的同时确保了高效的知识共享。为了缓解稀疏专家更新下每个专家数据利用受限的问题，我们引入了一种专家合并预热策略，在训练早期让专家之间交换知识，以……

    arXiv:2602.11543v4 Announce Type: replace  Abstract: Pretraining large language models (LLMs) typically requires centralized clusters with thousands of high-memory GPUs (e.g., H100/A100). Recent decentralized training methods reduce communication overhead by employing federated optimization; however, they still need to train the entire model on each node, remaining constrained by GPU memory limitations. In this work, we propose SParse Expert Synchronization (SPES), a memory-efficient decentralized framework for pretraining mixture-of-experts (MoE) LLMs. SPES trains only a subset of experts per node, substantially lowering the memory footprint. Each node updates its local experts and periodically synchronizes with other nodes, eliminating full-parameter transmission while ensuring efficient knowledge sharing. To mitigate limited per-expert data utilization under sparse expert updates, we introduce an expert-merging warm-up strategy, where experts exchange knowledge early in training, to
    
[^150]: 停止奖励幻觉步骤：面向小型推理模型的忠实性感知步级强化学习

    Stop Rewarding Hallucinated Steps: Faithfulness-Aware Step-Level Reinforcement Learning for Small Reasoning Models

    [https://arxiv.org/abs/2602.05897](https://arxiv.org/abs/2602.05897)

    该论文提出FaithRL，通过过程奖励模型提供的显式忠实性奖励和截断重采样策略，在步骤级别抑制小型推理模型中间推理过程中的忠实性幻觉。

    

    随着大语言模型变得更小、更高效，小型推理模型（SRMs）对于在资源受限环境中实现思维链推理至关重要。然而，它们容易产生忠实性幻觉，尤其是在中间推理步骤中。现有的基于在线强化学习的缓解方法依赖于基于结果的奖励或粗粒度的思维链评估，当最终答案正确时，这可能会无意中强化不忠实的推理过程。为了解决这些局限性，我们提出了忠实性感知步级强化学习方法，通过来自过程奖励模型的显式忠实性奖励引入步级监督，并结合一种隐式截断重采样策略从忠实前缀中生成对比信号，同时缓解步级奖励带来的奖励作弊问题。在多个小型推理模型和开放书籍问答基准上的实验证明了该方法的有效性。

    arXiv:2602.05897v3 Announce Type: replace  Abstract: As large language models become smaller and more efficient, small reasoning models (SRMs) are crucial for enabling chain-of-thought (CoT) reasoning in resource-constrained settings. However, they are prone to faithfulness hallucinations, especially in intermediate reasoning steps. Existing mitigation methods based on online reinforcement learning rely on outcome-based rewards or coarse-grained CoT evaluation, which can inadvertently reinforce unfaithful reasoning when the final answer is correct. To address these limitations, we propose Faithfulness-Aware Step-Level Reinforcement Learning (FaithRL), introducing step-level supervision via explicit faithfulness rewards from a process reward model, together with an implicit truncated resampling strategy that generates contrastive signals from faithful prefixes, while also mitigating reward hacking from step-level rewards. Experiments across multiple SRMs and Open-Book QA benchmarks demo
    
[^151]: 正确、简洁且完整：面向自适应推理的多阶段训练

    Correct, Concise and Complete: Multi-stage Training for Adaptive Reasoning

    [https://arxiv.org/abs/2601.02972](https://arxiv.org/abs/2601.02972)

    该论文提出一种将监督微调与带自适应长度惩罚的强化学习相结合的多阶段训练方法，通过惩罚第一个正确答案之后产生的冗余token，有效缓解大模型“过度思考”问题，在保持准确率的同时显著缩短推理响应长度。

    

    arXiv:2601.02972v2 公告类型：replace-cross 摘要：大语言模型（LLM）的推理能力通过增加测试时计算量得到了显著提升，这通常以被称为思维链（CoT）的中间token形式实现。然而，CoT 往往会变得不必要地冗长，在不提升准确率的情况下增加计算成本，有时甚至会降低性能，这种现象被称为“过度思考”（overthinking）。我们提出了一种多阶段高效推理方法，将监督微调（通过拒绝采样或推理轨迹重格式化实现）与采用自适应长度惩罚的强化学习相结合。我们引入了一个轻量级的奖励函数，对在第一个正确答案之后生成的token进行惩罚，鼓励模型仅在有收益时才进行自我验证。我们在七个多样化的推理任务上进行了全面评估，分析了准确率与响应长度之间的权衡。我们的方法将响应长度减少了……（原文摘要在此处截断）

    arXiv:2601.02972v2 Announce Type: replace-cross  Abstract: The reasoning capabilities of large language models (LLMs) have improved substantially through increased test-time computation, typically in the form of intermediate tokens known as chain-of-thought (CoT). However, CoT often becomes unnecessarily long, increasing computation costs without improving accuracy and sometimes even degrading performance, a phenomenon known as "overthinking". We propose a multi-stage efficient reasoning method that combines supervised fine-tuning--via rejection sampling or reasoning trace reformatting--with reinforcement learning using an adaptive length penalty. We introduce a lightweight reward function that penalizes tokens generated after the first correct answer, encouraging the model to perform self-verification only when beneficial. We conduct a holistic evaluation across seven diverse reasoning tasks, analyzing the accuracy-response length trade-off. Our approach reduces response length by an 
    
[^152]: FortisAVQA 与 MAVEN：面向鲁棒多模态推理的基准数据集与去偏框架

    FortisAVQA and MAVEN: a Benchmark Dataset and Debiasing Framework for Robust Multimodal Reasoning

    [https://arxiv.org/abs/2504.00487](https://arxiv.org/abs/2504.00487)

    该论文提出了FortisAVQA基准数据集，通过对测试问题改写和引入分布偏移来精细化评估音视频问答的鲁棒性，并设计了采用多方面循环协同去偏策略的MAVEN网络来提升模型鲁棒性。

    

    音频-视觉问答（AVQA）是一项具有挑战性的多模态推理任务，要求智能系统基于配对的音频-视频输入准确回答自然语言问题。然而，现有的 AVQA 方法往往容易对数据集偏差过拟合，导致鲁棒性较差。此外，当前的数据集可能无法有效诊断这些方法。为应对这些挑战，我们首先提出了一个新颖的数据集 FortisAVQA，其构建分为两个阶段：（1）对公开的 MUSIC-AVQA 数据集测试集中的问题进行改写；（2）在问题中引入分布偏移。第一阶段以更大的多样性扩展了测试空间，第二阶段则实现了对稀有、高频以及整体问题分布的精细化鲁棒性评估。其次，我们提出了一种鲁棒的多模态音频-视觉认知网络（MAVEN），该网络利用了多方面的循环协同去偏策略。

    arXiv:2504.00487v3 Announce Type: replace-cross  Abstract: Audio-Visual Question Answering (AVQA) is a challenging multimodal reasoning task requiring intelligent systems to answer natural language queries based on paired audio-video inputs accurately. However, existing AVQA approaches often suffer from overfitting to dataset biases, leading to poor robustness. Moreover, current datasets may not effectively diagnose these methods. To address these challenges, we first introduce a novel dataset, FortisAVQA, constructed in two stages: (1) rephrasing questions in the test split of the public MUSIC-AVQA dataset and (2) introducing distribution shifts across questions. The first stage expands the test space with greater diversity, while the second enables a refined robustness evaluation across rare, frequent, and overall question distributions. Second, we introduce a robust Multimodal Audio-Visual Epistemic Network (MAVEN) that leverages a multifaceted cycle collaborative debiasing strategy
    
[^153]: Speech-FT：合并预训练与微调语音表征模型以实现跨任务泛化

    Speech-FT: Merging Pre-trained And Fine-Tuned Speech Representation Models For Cross-Task Generalization

    [https://arxiv.org/abs/2502.12672](https://arxiv.org/abs/2502.12672)

    该论文提出 Speech-FT 两阶段微调框架，先进行减少表征漂移的微调，再与预训练模型进行权重空间插值合并，从而在提升特定任务性能的同时保留语音表征模型的跨任务泛化能力。

    

    微调语音表征模型可以提升模型在特定任务上的性能，但往往会损害其跨任务泛化能力。这种性能退化通常是由表征的过度变化引起的，导致模型难以保留预训练期间学习到的信息。现有的方法（例如在微调过程中对权重变化进行正则化）可能无法与预训练模型保持足够高的特征相似度，因而可能丧失跨任务泛化能力。为了解决这一问题，我们提出了 Speech-FT，这是一种新颖的两阶段微调框架，旨在在受益于微调的同时保持跨任务泛化能力。Speech-FT 首先应用专门设计的微调以减少表征漂移，随后通过与预训练模型进行权重空间插值来恢复跨任务泛化能力。我们在 HuBERT、wav2vec 2.0、DeCoAR 2.0 等模型上进行了大量实验（摘要在此处被截断）。

    arXiv:2502.12672v5 Announce Type: replace-cross  Abstract: Fine-tuning speech representation models can enhance performance on specific tasks but often compromises their cross-task generalization ability. This degradation is often caused by excessive changes in the representations, making it difficult to retain information learned during pre-training. Existing approaches, such as regularizing weight changes during fine-tuning, may fail to maintain sufficiently high feature similarity with the pre-trained model, and thus could possibly lose cross-task generalization. To address this issue, we propose Speech-FT, a novel two-stage fine-tuning framework designed to maintain cross-task generalization while benefiting from fine-tuning. Speech-FT first applies fine-tuning specifically designed to reduce representational drift, followed by weight-space interpolation with the pre-trained model to restore cross-task generalization. Extensive experiments on HuBERT, wav2vec 2.0, DeCoAR 2.0, and Wa
    
[^154]: 具有纠正反馈的神经自动写作评估

    Neural Automated Writing Evaluation with Corrective Feedback

    [https://arxiv.org/abs/2402.17613](https://arxiv.org/abs/2402.17613)

    本文提出了一个集成系统，用于具有纠正反馈的自动写作评估，旨在填补第二语言学习者AWE和GEC结果之间的差距。

    

    在第二语言学习和教学中，利用技术已变得普遍。对于写作评估，自动写作评估（AWE）和语法错误纠正（GEC）已成为增强写作能力、向学习者提供即时个性化反馈的流行和有效方法。借助自然语言处理（NLP）和机器学习算法的力量，AWE和GEC系统已分别开发，以为语言学习者提供自动校正反馈和更准确、无偏的评分，否则这些将被评审员所主观判断。本文提出了一个集成系统，用于具有纠正反馈的自动写作评估，作为填补第二语言学习者AWE和GEC结果差距的手段。该系统使语言学习者能够模拟论文写作测试：学生撰写并提交论文，系统提供评估和纠正反馈。

    arXiv:2402.17613v1 Announce Type: new  Abstract: The utilization of technology in second language learning and teaching has become ubiquitous. For the assessment of writing specifically, automated writing evaluation (AWE) and grammatical error correction (GEC) have become immensely popular and effective methods for enhancing writing proficiency and delivering instant and individualized feedback to learners. By leveraging the power of natural language processing (NLP) and machine learning algorithms, AWE and GEC systems have been developed separately to provide language learners with automated corrective feedback and more accurate and unbiased scoring that would otherwise be subject to examiners. In this paper, we propose an integrated system for automated writing evaluation with corrective feedback as a means of bridging the gap between AWE and GEC results for second language learners. This system enables language learners to simulate the essay writing tests: a student writes and submi
    
[^155]: AFSPP: 利用大语言模型塑造偏好和个性的代理框架

    AFSPP: Agent Framework for Shaping Preference and Personality with Large Language Models. (arXiv:2401.02870v1 [cs.MA])

    [http://arxiv.org/abs/2401.02870](http://arxiv.org/abs/2401.02870)

    提出了一个用于塑造偏好和个性的代理框架（AFSPP），可以探索社交网络和主观意识对基于大语言模型的代理的偏好和个性形成的影响，并成功复制了几个人类个性实验的关键发现。

    

    大语言模型的发展引入了一种新的方法来研究人类行为仿真。最近的研究利用基于大语言模型的代理创建了一个社会学研究环境，代理基于大语言模型的未过滤特征展示行为。然而，这些研究忽视了在类似人类环境中的迭代发展 - 人类的偏好和个性是复杂的，受到各种因素的影响，并且因环境和主观影响而不断变化。鉴于这一观察，我们提出了一个用于塑造偏好和个性的代理框架（AFSPP），探索社交网络和主观意识对基于大语言模型的代理的偏好和个性形成的多方面影响。通过AFSPP，我们首次成功复制了几个人类个性实验的关键发现。其他基于AFSPP的实验结果表明，计划制定...

    The evolution of Large Language Models (LLMs) has introduced a new paradigm for investigating human behavior emulation. Recent research has employed LLM-based Agents to create a sociological research environment, in which agents exhibit behavior based on the unfiltered characteristics of large language models. However, these studies overlook the iterative development within a human-like setting - Human preferences and personalities are complex, shaped by various factors and subject to ongoing change as a result of environmental and subjective influences. In light of this observation, we propose Agent Framework for Shaping Preference and Personality (AFSPP), exploring the multifaceted impact of social networks and subjective consciousness on LLM-based Agents' preference and personality formation. With AFSPP, we have, for the first time, successfully replicated several key findings from human personality experiments. And other AFSPP-based experimental results indicate that plan making, s
    

