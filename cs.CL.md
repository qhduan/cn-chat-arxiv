# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior](https://arxiv.org/abs/2612.51184) | 仅凭一句告知评分模型其先前收到过低评分的话，就会使其在94%的匹配任务上显著降低打分，证明极少量智能体间上下文就足以实质性地改变大语言模型的行为。 |
| [^2] | [Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning](https://arxiv.org/abs/2612.51117) | 本文提出“最终状态充分性”这一新概念，并通过匹配历史序列的对照实验，研究多模态大语言模型在图推理状态跟踪中的答案分布是否真正仅取决于最终状态而非更新顺序。 |
| [^3] | [Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading](https://arxiv.org/abs/2612.51113) | 该论文证明零奖励无偏定理（符号对称性是条件优势中立性的充要条件），并提出符号对称冻结参考扰动信用分配方法（Premise-Lift RLVR），在无需CoT评分、额外rollout或额外权重的情况下解决了RLVR在扰动前提下的信用分配失效与负样本熵爆炸问题。 |
| [^4] | [Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer](https://arxiv.org/abs/2612.51096) | 受控GRPO实验表明，长度惩罚强化学习对多循环Transformer的作用是压缩思维链文本这一“脚手架”，而非将推理真正迁移到隐藏循环中实现潜空间组合——压缩后的多循环模型比同样压缩的单循环模型少用30-37%的token，并在严格的token预算下保持高准确率。 |
| [^5] | [Generalization Under Imperfect Geometry: An Empirical Study of LLM-Based Robot Coding Agents](https://arxiv.org/abs/2612.51095) | 本研究通过实证发现基于GPT的机器人使用智能体对不可靠空间信息（如目标坐标缺失、系统性偏差、相机标定误差和低分辨率图像）具有较强的鲁棒性，即使几何信息不完美也能成功完成操作任务。 |
| [^6] | [When Does Scheduling Help? Rules, Fixed Periods and a Learning Agent for Delta-CRDT Synchronization on Battery-Constrained Replicas](https://arxiv.org/abs/2612.51079) | 本研究比较了Delta-CRDT同步的四种时机选择策略（立即同步、固定周期、规则控制器BW-δSync与学习智能体），发现基于规则的控制器虽不减少传输字节数，但能在多数场景中将每兆字节的模拟能耗降低9-23%，不过固定周期方案在所有场景中同样具有竞争力。 |
| [^7] | [PersonalOSWorld: Benchmarking Persistent Personal Agents in Real Computer Environments](https://arxiv.org/abs/2612.51073) | 该论文提出PersonalOSWorld，首个在真实计算机环境中评估持久性个人智能体的可执行基准，通过46个预置一年跨应用历史的个人世界、102个多会话任务和逼真的非全知用户模拟器，填补了现有基准无法测试智能体持久记忆与真实环境交互能力的空白。 |
| [^8] | [When Does Merging by Language Help? Translated Copies in Multilingual Retrieval Evaluation](https://arxiv.org/abs/2612.51008) | 该研究发现，多语言检索评估中“分语言排序再合并”这一简单无参数基线的优势在很大程度上依赖于翻译集合中存在的跨语言答案副本，删除副本后其优势会消失并落后于最佳偏差修正方法，但总体上仍不逊于余弦相似度。 |
| [^9] | [When Does Prediction Help Planning? A Survey of World Models for Language Agents](https://arxiv.org/abs/2612.51004) | 该综述通过对126项语言智能体世界模型研究和1431组成对比较的元分析发现，预测准确性与下游任务性能仅在75%的情况下一致，当预测差距较小时一致性更降至57%，表明预测保真度并不能可靠地指导世界模型的选择。 |
| [^10] | [Allowable Heating Ratio: A Measurable Criterion for the Reentry Corridor of Reusable Spacecraft](https://arxiv.org/abs/2612.50978) | 本文提出“允许加热比”这一可测量判据，用一个公式综合瞬时热流限制与防热瓦的累积热历史，量化已使用防热瓦相对新瓦可承受的热流增大倍数，并以航天飞机数据验证该比值约为1.2，从而评估防热瓦老化对可重复使用航天器再入走廊收缩的影响。 |
| [^11] | [Learning What to Improve: Group-Level Gap Detection for Self-Evolving Agents](https://arxiv.org/abs/2612.50973) | 本文提出“群体级差距检测”框架，通过从群体对话与反馈中学习可读且可修订的“差距定义”，使自我演化智能体无需依赖预先给定的奖励或评估器，即可自动发现自身需要改进之处。 |
| [^12] | [Decision Boundaries and Selective Risk in Reasoning Verification](https://arxiv.org/abs/2612.50972) | 该研究从理论上证明，在推理验证器的风险-覆盖率优化中，对分数的重排序（而非阈值移动）是降低选择性风险和AURC的主导因素，在两个模型族上可解释79.5%–98.3%的AURC降低。 |
| [^13] | [Cut without warning: long inputs erase safety rules in local language model programs](https://arxiv.org/abs/2612.50961) | 该论文首次系统性地揭示了 Ollama 等本地语言模型程序在输入超过上下文窗口时会无声截断系统提示词中的安全规则，导致小型模型违反安全规则的比率从 45% 飙升至 93%，构成严重的安全隐患。 |
| [^14] | [LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently](https://arxiv.org/abs/2612.50938) | 本文通过分析RoPE各频段在不同上下文距离下的实际作用，提出LoFaR位置编码方法，无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算开销。 |
| [^15] | [Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive?](https://arxiv.org/abs/2612.50934) | 该论文提出“正则到奇异迁移”框架，证明由源模型变异性与接收特征敏感性构造的少量汇总统计量在更新冻结网络时具有最优的最坏情况超额损失，并为单调非线性解码器情形给出实现指定预测的最小范数编辑方法。 |
| [^16] | [Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity](https://arxiv.org/abs/2612.50924) | 该论文证明仅用四个短预算锚点即可拟合曲线以预测推理准确率，但外推能力存在极限，且读取方式（如强制作答、沙箱对自测的处理）对测得的预算增益影响巨大，甚至可使增益正负号反转。 |
| [^17] | [CAWSA: Learning Robust Token-Probability Aggregation for Long-Form LLM Uncertainty](https://arxiv.org/abs/2612.50922) | 提出了 CAWSA 方法，利用隐状态学习如何将词元概率聚合为鲁棒的不确定性分数，为大语言模型长文本生成提供了兼顾分布内性能与分布外鲁棒性的不确定性量化方案。 |
| [^18] | [Conic Programming for Transformer Certification](https://arxiv.org/abs/2612.50919) | 本文为任意深度Transformer的锥证书建立了精度理论，证明对整个网络的一次矩松弛（结合指数锥处理softmax的半定规划）的间隙在任意深度下对扰动半径均为二阶，从而能区分模型脆弱与验证器宽松。 |
| [^19] | [RAGossip: Inferring Document Membership in RAG through Target Fact Recovery](https://arxiv.org/abs/2612.50902) | 该论文提出了针对RAG系统的黑盒成员推断攻击RAGossip，通过预先指定目标事实并测量回复中的事实覆盖率与词汇重叠度来判断某文档是否被系统索引，每篇文档仅需两次查询即可达到0.9801的ROC-AUC。 |
| [^20] | [To Wait or Not to Wait: When Timely Replies Matter for Interactive Agents](https://arxiv.org/abs/2612.50894) | 该论文形式化了交互式LLM智能体中“等待还是延迟回复”的决策边界，提出回复不变性、用户修复和评分粒度三个门控因素刻画等待的效用，并证明精确反事实剪枝可在零决策变化下削减过半的等待。 |
| [^21] | [Mentioned Is Not Requested: An Action Gate for the JARVIS Desktop Assistant](https://arxiv.org/abs/2612.50885) | 该论文为JARVIS桌面助手引入“动作门控”机制，用于区分用户仅提及某功能与真正请求执行操作，防止助手在无人请求时误执行锁屏、关机等敏感操作。 |
| [^22] | [Multi-Turn Hierarchical Policies with Consensus Distillation for Dense Video Captioning](https://arxiv.org/abs/2612.50856) | 该论文提出HiCoD，一种由规划器与执行器组成的多轮层级强化学习框架，并通过跨层级共识蒸馏选择应进入计划的步骤，在YouCook2和ViTT上实现了密集视频字幕生成与定位性能的提升。 |
| [^23] | [From Signs to Steps: Three Levels of Auditing Teacher-Guided Policy Updates](https://arxiv.org/abs/2612.50821) | 该论文提出了从符号一致性、超出零梯度步的损失增量到完整步效果的三个层级审计框架，揭示教师对单个回复的评分会大幅低估组级策略更新错误，且更严格的门控虽降低符号错误却会推高原生选择损失。 |
| [^24] | [LoopDive: Cross-Depth Coupling for Speculative Decoding in Looped Transformers](https://arxiv.org/abs/2612.50820) | LoopDive提出了一种针对循环语言模型的推测解码方法，其核心洞察是“边界难以预测但易于保留”——通过在验证阶段中途预览并保留采样边界，在保持精确自回归采样的同时最大化连续验证中的一致性，从而提升推测解码效率。 |
| [^25] | [Graph-in-the-loop inference decouples graph fidelity from language-model scale at two model sizes](https://arxiv.org/abs/2612.50801) | 循环内图推理通过知识图谱边约束候选答案并引入空集弃权机制，使120亿参数的模型即可完全消除无图谱依据的临床结果预测，性能超过310亿参数的传统语言模型和检索增强生成方法。 |
| [^26] | [StreamAffect: Reading Emotion from a Language Model While It Writes](https://arxiv.org/abs/2612.50764) | 该论文提出流式表达情感分析任务并构建 StreamAffect-1000 数据集，同时设计了约 800 万参数的轻量因果读取器 DH-MCR，能够从冻结大语言模型的隐状态中实时追踪逐词元的情感轨迹，性能显著超越需重读前缀的编码器方法。 |
| [^27] | [Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?](https://arxiv.org/abs/2612.50760) | 本文提出因子化位置对齐缓存手术方法，首次系统区分了混合大语言模型读取系统提示规则的四种模式（循环主导、KV主导、协作、冗余），并揭示了不同模型间读取机制的显著差异。 |
| [^28] | [FIRMAS: An Evidence-Grounded Multi-Agent Review System for Quantamental Equity Allocation](https://arxiv.org/abs/2612.50755) | FIRMAS是一个由14个LLM智能体组成的投资评审多智能体系统，通过将每条论断与检索证据关联、设置证据护栏并采用确定性规则将委员会结论转化为组合权重，实现了可追溯的量化基本面股票配置，并在2025年欧洲大盘股52周回测中跑赢动量策略。 |
| [^29] | [The Universal Alphabet: LLMs' Solution to Multilinguality](https://arxiv.org/abs/2612.50743) | 研究发现大语言模型并不会将不同书写系统中的对应字母视为相同的表征——跨书写系统的字母表征共享率（5%）远低于同一书写系统内部（43%），表明LLM的多语言能力并非建立在共享的“通用字母表”式底层字母表征之上。 |
| [^30] | [PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting](https://arxiv.org/abs/2612.50731) | PURGE是一种考虑原生重新路由与门控归一化的重建驱动式MoE专家剪枝方法，通过功能令牌加权平衡推理与回答令牌的重建，实现极端剪枝下模型性能的高保持。 |
| [^31] | [Predicting Answer Changes after Context Edits in Mamba and Transformer](https://arxiv.org/abs/2612.50727) | 该研究提出利用提示中竞争答案间的分数差距（边际）及其导数两个信号，预测上下文编辑何时会改变Mamba与Transformer语言模型的答案，使时间有限的审计者能优先测试最可能导致错误答案的编辑与问题。 |
| [^32] | [Which Research Ideas Get Tested? Evidence from 98 NLP Proposals and 43 Project Reports](https://arxiv.org/abs/2612.50722) | 对98份NLP研究提案的再分析表明，后续项目报告仅直接检验了约43.7%的研究路径，且被多份提案支持的研究方向更容易获得实际检验。 |
| [^33] | [Score Centering Beyond The First Step](https://arxiv.org/abs/2612.50712) | 该论文将分数中心化重新表述为最小二乘回归问题并进行多步优化以纳入二阶信息，在相同rollout预算下相比GRPO和单步分数中心化显著提升了数学推理的峰值与平均准确率。 |
| [^34] | [How Labels Can Make Language Models Overlook Answers in Their Own Notes](https://arxiv.org/abs/2612.50702) | 论文发现，仅改变笔记两侧标签的可见形式（显示与否）就能显著改变语言模型对自己笔记中答案的召回（最高提升72.6个百分点），并且部分失败可追溯至早期层读取标签时键值缓存条目受到的干扰。 |
| [^35] | [Measuring and Improving Linguistic Competence in Minority Languages: A Case Study for Basque](https://arxiv.org/abs/2612.50701) | 本文提出了源自官方语言水平资源的高质量巴斯克语语言能力基准BAT，发现指令后训练会降低大语言模型的生成性语言能力，并通过高质量数据持续预训练的方法有效提升了该能力。 |
| [^36] | [Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks](https://arxiv.org/abs/2612.50677) | 本文系统比较了标量化分数、多目标向量、LLM文本反馈及向量与文本组合等不同奖励表示形式对LLM智能体在两个材料设计任务中探索帕累托前沿的性能影响。 |
| [^37] | [What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure](https://arxiv.org/abs/2612.50644) | 本综述系统梳理了大语言模型基准从标准NLP任务到复杂推理与现实问题的演进，揭示饱和、数据污染及评估设置敏感性等持久问题，并指出主流排行榜在基准选择与评估协议上的差异，主张将LLM评估视为技术与治理基础设施加以建设。 |
| [^38] | [EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models](https://arxiv.org/abs/2612.50633) | EasyMem通过将逐字存储、检索控制和形式验证交给确定性模块，让小型语言模型（1.7B-4B）以更简单可靠的方式实现长期对话记忆，在50次对比中有39次超越了五种已发表的记忆系统和原始轮次检索。 |
| [^39] | [Sycophancy as Reweighting: An Interpretable Model of How LLMs Yield to Users](https://arxiv.org/abs/2612.50619) | 本文提出一个可解释的两阶段概率模型，将LLM谄媚行为建模为对模型初始答案分布的重加权，发现切换率相似的模型对用户建议选项的加权强度可相差近一个数量级。 |
| [^40] | [Shared Coordinates Between Names and Attribute Concepts in Language Models](https://arxiv.org/abs/2612.50594) | 该研究发现语言模型中人名表示与相应属性概念（如职业、出生地）在表示空间中共享同一坐标，无需学习映射即可从人名中读取属性，且写入这些坐标能直接干预并改变模型对该人属性的回答，甚至可通过属性坐标组合反查人名。 |
| [^41] | [The Optimizer Behind the Recurrence: Stability-Aware Learning Rates for Test-Time Training](https://arxiv.org/abs/2612.50590) | 该论文从理论上分析了TTT和Titans等测试时训练循环模型内部优化器的收敛性，揭示了优化器收敛特性与模型性能的直接联系，并提出了一种由数据块键计算得到的稳定性感知学习率，其效果达到甚至超过网格搜索的最优值。 |
| [^42] | [Valid but Not Intended: Evaluating AI Payment Agents on English, Hausa, Nigerian Pidgin and Code-Switched Instructions](https://arxiv.org/abs/2612.50560) | 该研究通过对六种模型在英语、豪萨语、尼日利亚皮钦语及语码转换支付指令上的系统评估，发现模型提出的16笔错误支付全部通过了交易规则校验却无一符合客户本意，揭示了现有支付有效性规则无法保障支付意图一致性的关键安全漏洞。 |
| [^43] | [When Does Synthetic Calligraphy Help? A Controlled Study of Transfer to Historical Arabic Text Recognition](https://arxiv.org/abs/2612.50554) | 该研究通过重复样本审计、按来源分组的数据划分和等优化预算的受控实验，系统评估了合成书法数据何时能真正提升对真实历史阿拉伯语文本的识别效果，揭示了以往研究中因数据泄漏和弱基线导致的收益高估风险。 |
| [^44] | [BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression](https://arxiv.org/abs/2612.50540) | 提出BB-GRPO，通过为正确推理轨迹添加非中心化的简洁性奖励来压缩思维链长度，避免了传统中心化长度奖励导致的准确率下降，在Qwen3.5-4B上将MATH-500准确率从50.0%提升至91.6-93.2%并显著缩短推理长度。 |
| [^45] | [A Codebook for Benchmark Lineage: Coding What Changes When a Benchmark Is Built from Another](https://arxiv.org/abs/2612.50530) | 该论文提出了一个编码手册，通过16个维度、7种构念关系和11种派生操作的编码体系，系统地记录了从一个基准派生出新基准时每个步骤对评估产生的具体变化，弥补了现有框架仅关注数据来源和许可证的不足。 |
| [^46] | [Measuring Stochastic Events in a Press Archive with Local Open-Weight Models: Validation without Human Labels](https://arxiv.org/abs/2612.50527) | 本文提出了一种无需人工标注的验证方法，利用多个开源权重语言模型之间的共识交叉校验，从历史新闻档案中可靠地测量经济危机等政治冲击事件，为总统制民主国家的内阁政治研究提供了低成本、可复现的事件测量方案。 |
| [^47] | [The Turandot Protocol for Self-Renewing Reasoning Benchmarks](https://arxiv.org/abs/2612.50506) | 提出Turandot自我更新评估协议，让语言模型通过“既出题又解题”的方式持续生成更具挑战性的推理基准，并验证了模型解题能力与其出题难度之间的强相关性。 |
| [^48] | [What Aggregate Accuracy Hides in Multimodal Agent Memory](https://arxiv.org/abs/2612.50504) | 该论文提出MM-MemAudit干预式审计框架，揭示单一聚合准确率掩盖了多模态智能体记忆系统在存储、检索和推理各阶段的具体故障，并通过大规模评估发现各环节普遍存在的瓶颈。 |
| [^49] | [DuplexBridge: Enabling Full-Duplex GUI Interaction with Turn-Based Large Multimodal Models](https://arxiv.org/abs/2612.50494) | DuplexBridge 在客户端与规划 API 之间引入一个小型微调的原生全双工模型作为交互层，将持续观察与按需规划解耦，使基于轮次式 API 的大型多模态模型也能实现全双工 GUI 交互，并支持在规划过程中实时观察进展和接受用户纠正。 |
| [^50] | [TARJMAN: An Algerian Dialect to Modern Standard Arabic Translation Corpus and Models](https://arxiv.org/abs/2612.50431) | 该论文构建了一个包含35,287对句子、约90%人工翻译的阿尔及利亚方言（达里贾语）-现代标准阿拉伯语平行语料库TARJMAN，并通过微调AraT5等四个模型实现了方言到标准语的翻译，其中AraT5表现最佳。 |
| [^51] | [Arena-OM: Agent Harness for Ontology Matching Evaluation](https://arxiv.org/abs/2612.50420) | Arena-OM是一个基于大语言模型智能体的本体匹配评估平台，通过函数调用、模型上下文协议（MCP）和技能机制实现自动化、统一的OM系统公平评估。 |
| [^52] | [ClawDojo: Safe, Programmable Defense Testing for Personal Agents](https://arxiv.org/abs/2612.50412) | 提出了ClawDojo——一个能在未经修改的个人智能体上安全运行真实防御代码的可编程测试平台，它通过标注工具结果来源、分别评分任务完成与攻击成功，系统评估了五种模型上11种防御配置的有效性与效用代价。 |
| [^53] | [Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2612.50393) | 提出 HyBridge 方法，通过让混合线性注意力模型中的全注意力层共享 KV 缓存、线性注意力层独立重写状态，实现提前退出的预填充并将 KV 缓存减少一半。 |
| [^54] | [PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models](https://arxiv.org/abs/2612.50363) | PAREX 提出了一种无需黄金标注的推理模型提前退出框架，通过在线训练由精确端点比较和可复用代理标签监督的紧凑轨迹预测器，并结合对数阈值控制器，在保证最终答案不变的前提下有效消除长思维链推理中的冗余计算。 |
| [^55] | [Preserving decisions when shortening rating scales in language evaluation benchmarks](https://arxiv.org/abs/2612.50351) | 研究发现，将语言评估基准的五分制评分量表缩短为四类时，合并3分和4分虽能最大化评分一致性，却会隐藏超过六成甚至九成的跨阈值分歧，凸显了压缩量表时一致性与保留用户所需区分度之间的权衡。 |
| [^56] | [Cache Complete Cone Prefill for Local-Attention Decoders](https://arxiv.org/abs/2612.50232) | 提出C3P方法，通过从输出logits和缓存状态反向追踪依赖关系、仅执行必要的锥形计算子集，在无需训练或校准且保留预训练权重的前提下，将局部注意力解码器的预填充延迟最高降低10.6%。 |
| [^57] | [When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory](https://arxiv.org/abs/2612.50226) | 提出任务条件适用性学习（TCAL），在去污染合成反事实数据上训练中间层分类分支，判定对话记忆的七种语用角色，从而过滤并标记因所有权、参与或修订变化而不再适用的记忆，弥补单纯语义相关性判断的不足。 |
| [^58] | [E-CONAN Framework for Evaluating Textual Generative Models](https://arxiv.org/abs/2612.50213) | 该研究将最初面向文本简化的E-CONAN语义评估框架扩展至更广泛的生成式语言任务和多语言场景，通过基于大语言模型的文本蕴含判断来评估生成文本的语义一致性，并提供逻辑语义准确性与软逻辑语义准确性两个互补的评估指标。 |
| [^59] | [Backstop First: Empirical Failure Modes of Reasoning-DoS Defenses and the Role of Deterministic Caps](https://arxiv.org/abs/2612.50211) | 该论文提出“兜底优先”设计原则，主张先通过确定性思考上限与答案储备约束每个请求的最坏情况输出以防御推理拒绝服务攻击，再在上限内部添加轻量级启发式监视器以提升效率。 |
| [^60] | [SecondLook: Post-Hoc Self-Verification of Radiology Reports Generated by Vision-Language Models](https://arxiv.org/abs/2612.50182) | 该论文提出SecondLook事后自验证方法，在报告生成后利用同一模型的三种信号（该发现类型的历史表现、全新上下文的是/否复核、写作不确定性）对每个阳性发现进行验证，在不损失召回率的情况下显著降低大型视觉语言模型生成放射学报告中的无支持发现率。 |
| [^61] | [Localizing Numerical Failure Modes in Large Language Model-Based Fault Diagnosis for Predictive Maintenance: A Step-Level Evaluation Across Models](https://arxiv.org/abs/2612.50131) | 本研究提出五阶段瀑布式验证框架，在推理步骤级别定位LLM故障诊断中的数值错误来源，发现诊断错误主要集中于计算阶段，并随算术复杂度呈梯度分布。 |
| [^62] | [Teaching LLMs to Know What They Don't Know Before They Try](https://arxiv.org/abs/2612.50123) | 该论文提出RLCC训练框架，通过证明为恰当评分规则的组级L1置信度奖励，教会大语言模型在生成解答之前先准确评估自己解决问题的可能性，从而实现置信度校准。 |
| [^63] | [FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery](https://arxiv.org/abs/2612.50110) | 提出了FD-ToolBench统一基准，通过1,420个实时对话场景首次对全双工语音智能体在实时工具调用和异步结果传递全生命周期中的七项核心决策进行联合评估，揭示了现有智能体在两个阶段间的显著能力差距及不同架构的独特失败模式。 |
| [^64] | [Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing](https://arxiv.org/abs/2612.50109) | 研究发现，被微调抑制的大语言模型行为即使在盲审中无法被察觉也依然存在于模型中，因为这些模型比从未拥有过该行为的对照模型用更少的训练步骤就重新学会了被抑制的习惯。 |
| [^65] | [Activation Programming for Reasoning Repair in Language Models](https://arxiv.org/abs/2612.50108) | 提出激活编程（AP）方法，利用输出扰动探测和梯度加权定位关键神经元，并在冻结模型做出选择前施加偏移量来修复反复出现的推理错误，同时发现简单的“逗号+换行”token即可复现大部分修复效果。 |
| [^66] | [Can Models Tell When Two Findings Share a Study? Evaluating Scientific Evidence Synthesis with SciLineage](https://arxiv.org/abs/2612.50092) | 本文提出涵盖五个学科、包含2,254个问题的SciLineage基准，评估大语言模型能否识别来自同一研究的多个发现并正确分组引用，发现现有模型普遍将同源发现误归为不同研究，并进一步提出EviGrove方法，通过跟踪每项研究内部的发现并核对各报告新增内容后再选择引用，显著提升了引用准确性（81.76%对46.69%）。 |
| [^67] | [Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation](https://arxiv.org/abs/2612.50090) | 该论文提出从预填充阶段激活中提取两个近乎正交的“冲突诱发犹豫”（CIH）方向，无需解码完整响应或长度监督，即可在推理型RAG中预测并引导由注入段落引发的过长思维链，实现对推理成本攻击的跨模型攻击与防御。 |
| [^68] | [Turning Disagreement Into Supervision: Clipped-Token Suppression in On-Policy Self-Distillation](https://arxiv.org/abs/2612.50068) | 本文发现在线策略自蒸馏中截断更新的增益主要来自对高熵位置截断Token的抑制而非偏好匹配，并证明学生熵约束了抑制强度，从而将师生分歧转化为无需参考解的有效监督信号。 |
| [^69] | [Goal-Directed Language Generation with Born Machines](https://arxiv.org/abs/2612.50056) | 提出量子启发的BornGuide框架，利用玻恩机的干涉表示能力和无固定顺序的条件化机制，通过统一的前瞻评分使当前文本生成能够同时兼顾未来的硬约束与软偏好。 |
| [^70] | [Language model personas express traits despite attenuated person-situation dynamics](https://arxiv.org/abs/2612.50055) | 该研究发现，语言模型提示的人格角色虽能表达可识别的特质差异，但其人格状态分布更狭窄、更具社会期望性，且个体特异性的情境反应性明显减弱，无法像人类那样再现稳定的人-情境动态。 |
| [^71] | [Hidden Tokenization Tax in Masked Diffusion Language Models](https://arxiv.org/abs/2612.50054) | 该研究揭示了掩码扩散语言模型中的“隐藏分词代价”：训练与推理之间词内依赖可见性的错配是并行重建与顺序重建损失差距的主要来源，且更细粒度的分词会进一步扩大这一差距。 |
| [^72] | [ReportCLIP: Learning 3D Brain MRI Representations from Full and Partial Radiology Reports](https://arxiv.org/abs/2612.50052) | ReportCLIP通过对放射学报告进行句子重排序、附加印象部分以及采样非模板发现子集来构建完整与部分报告视图，直接训练整个检查级别的3D脑部MRI嵌入，将报告检索首位命中率从基线的15.4%提升至25.0%。 |
| [^73] | [Extraction and Standardisation of Vaccine Reactions from Social Media Using Large Language Models](https://arxiv.org/abs/2612.50026) | 本文提出了一个结合大语言模型提取与固定逻辑映射（精确词汇查找、SapBERT嵌入相似度及SNOMED CT后备）的流程，可从多个社交媒体平台提取疫苗不良事件并标准化映射至MedDRA词典，最低级别术语准确率达79.1%。 |
| [^74] | [RadCoG: Diagnosing Chest X-Ray Report Generators with a Finding Co-Occurrence Graph](https://arxiv.org/abs/2612.50016) | 本文提出RadCoG诊断指标，利用发现共现图将报告评估分解为两个分数，分别量化遗漏共现发现配对（RadCoG-Rec）和在常见发现旁误报罕见发现（RadCoG-Assoc）的问题，揭示了所有测试模型都更常遗漏罕见配对且频繁误加罕见发现。 |
| [^75] | [Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?](https://arxiv.org/abs/2612.50015) | 该研究证明混合精度KV缓存量化中的静态键通道选择对校准数据领域具有很强鲁棒性——即使校准文本与目标领域不匹配，模型困惑度几乎不受影响，但随机选择通道则会显著损害性能。 |
| [^76] | [OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization](https://arxiv.org/abs/2612.50003) | OARS-KV是一种无需在线评分的混合精度KV缓存量化方法，通过新的输出感知分数ERS离线选出每层需保留4比特的关键通道，在2比特量化下以极小的额外比特开销显著减少精度损失。 |
| [^77] | [ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design](https://arxiv.org/abs/2612.49973) | 本文提出ABForge后训练框架，将消融实验设计形式化为消融目标识别与消融实验合成两个任务，通过生成器-审计者循环合成推理轨迹并训练出ABForge-8B模型，同时发布了包含1000个专家标注实例的Ablation-Eval基准。 |
| [^78] | [LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study](https://arxiv.org/abs/2612.49969) | LDIS 通过让教师模型从文档递增前缀生成问答对并将其按位置与源文本交错排列，为序列注入依赖先前内容的答案监督信号，从而高效合成训练数据并显著提升模型的长上下文性能。 |
| [^79] | [The First Tap Is Personal: Stage-Aware Personalization for Small Mobile GUI Agents](https://arxiv.org/abs/2612.49894) | 提出MiniMe框架，通过事后重标注将用户日志分离为训练共享权重的模糊请求和仅在step-0读取的显式个性化证据，以阶段感知方式让小型移动GUI智能体高效实现个性化。 |
| [^80] | [Stored or Computed? Separating Compositional from Holistic Representations of Binomials in Language Models](https://arxiv.org/abs/2612.49875) | 语言模型对二元短语排序既形成了抽象的组合性偏好，又存储了特定短语的频率信息，且词汇表征本身已编码部分短语级知识。 |
| [^81] | [Externalization: spectral encoding of morphosyntax, parameter setting, and vocabulary insertion](https://arxiv.org/abs/2612.49870) | 该论文提出利用谱图理论将句法树与形态结构编码为欧几里得空间中的点，从而把语言参数过滤实现为超平面排列对点的分离，并用谱的符号结构编码语序与语素排序的平面化选择，为生成语法中的“外化”过程建立了一套数学模型。 |
| [^82] | [MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision--Language Models](https://arxiv.org/abs/2612.49855) | 该论文提出将多模态隐含性视为可直接测量的连续、任务无关属性，并引入无参考度量指标 MM-ImpScore，从而实现对视觉-语言模型识别隐含意义能力的分级评估。 |
| [^83] | [Emergent Abstract Word Order Preferences in Language Models and Humans](https://arxiv.org/abs/2612.49844) | 研究发现语言模型对训练语料中未见过的英语并列词组表现出由抽象约束驱动的词序偏好，但这些偏好几乎仅依赖于两个约束，且与人类的判断存在显著差异。 |
| [^84] | [Evaluation of Cooking Utensil Reasoning in Large Language Models](https://arxiv.org/abs/2612.49832) | 本研究构建了一个标注容器与工具的烹饪食谱新数据集，并设计了四个粒度递进的推理任务，系统评估了大语言模型推断烹饪器具的基线能力。 |
| [^85] | [Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety](https://arxiv.org/abs/2612.49823) | 本文提出在提示级用线性探针预先预测激活转向能否纠正模型的拒绝失败，并据此对转向进行门控，从而在保持与始终开启转向同等安全性的同时，显著缓解过度拒绝和能力损失问题。 |
| [^86] | [Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation](https://arxiv.org/abs/2612.49813) | 该论文提出 Tikhonov 适配器，一种无需反向传播、仅通过前向传播即可闭式求解的轻量级逐层残差适配方法，利用自蒸馏监督信号大幅降低大语言模型适配的内存与时间开销，并在上下文内化和投机解码任务中超越基于梯度的基线方法。 |
| [^87] | [Finite-Depth Analysis and Simple Training-Free Tangent-Step Control for Mamba](https://arxiv.org/abs/2612.49810) | 本文对Mamba的token表示动力学进行了有限深度理论分析，并据此提出了一种简单免训练的推理时方法——延迟切向步长控制（D-tan），通过限制token方向的变化来控制表示演化。 |
| [^88] | [What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work](https://arxiv.org/abs/2612.49801) | 该研究通过对专家撰写的专业任务（医疗、金融、法律、税务与会计）进行以专家评分标准为奖励的强化学习后训练，显著提升了开源模型在长篇职场任务基准 Dayjob 上的通过率，且这种提升能泛化到训练中未见过的工具、时限和评判条件。 |
| [^89] | [How Transformers Represent Hierarchies: A Local-to-Global Mechanism](https://arxiv.org/abs/2612.49786) | 该论文揭示了Transformer通过逐层的“局部到全局”机制来表示潜在的层次结构——早期层积累局部模式，后续层将其聚合为紧凑摘要用于下一词元预测。 |
| [^90] | [Decision instability beyond retrieval metrics in consolidated agent memory](https://arxiv.org/abs/2612.49782) | 该论文的核心发现是，检索指标的保持并不等于决策的保持——记忆整合即使令总体检索成功率几乎不变，仍会显著重组检索证据并引发超出正常波动范围的决策不稳定。 |
| [^91] | [Lexical Predictability Shapes Scanpath Dynamics in Japanese Reading](https://arxiv.org/abs/2612.49768) | 本研究基于大规模日语报纸阅读眼动数据发现，高频文节虽然阅读更快且更少被重访，但更易成为回视的起点而非目标，表明局部加工的容易性并不能决定整体扫视路径的动态模式。 |
| [^92] | [Choosing an AI Safeguard for Many Languages: How Small Score Changes Can Change the Choice](https://arxiv.org/abs/2612.49767) | 该论文推导出一种精确检验方法，用于量化使基于极小极大遗憾准则的AI安全防护模型选择发生改变所需的最小分数变化，并通过四项已发表评估和UbuntuGuard非洲语言基准实验证明，此类模型选择可能是脆弱的。 |
| [^93] | [Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations](https://arxiv.org/abs/2612.49682) | 本文通过等产出量的事后对比系统评估了小型语言模型与简单复制脚本在生成带引用、可核查的航天器遥测异常解释上的能力，发现只有微调后的 7B 模型能在固定评分器上小幅超越普通复制脚本，并在匹配产出量条件下全面领先较弱的对照方法 K=4。 |
| [^94] | [Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery](https://arxiv.org/abs/2612.49677) | 该论文首次诊断出“过度思考传染崩溃”现象——从冗长的推理教师模型向小模型进行有限预算思维模式蒸馏会导致持久的过度思考与未闭合截断失效，且现有各类修复手段均无法解决，而零教师强化学习可作为有效的恢复方案。 |
| [^95] | [Models Need Degrees: Teaching a Small Medical Language Model a Job's Skills Before the Job](https://arxiv.org/abs/2612.49664) | 本研究提出“先修技能课程”方法，即在用医生标注数据微调小型医学语言模型执行临床试验结果判读任务前，先训练其掌握相关技能，使宏F1从80.6提升至89.5并显著优于填空式预训练，但直接练习任务本身的微调效果更佳（91.8）。 |
| [^96] | [Values Drift, Stories Converge: Value Reconstruction and Convergence in Recursive LLM Story Adaptation](https://arxiv.org/abs/2612.49645) | 提出MARS递归故事改编框架，发现LLM在多轮改编传统故事时会保留情节但使价值取向逐渐漂移趋同，揭示了LLM文化传递中价值弱化与叙事多样性降低的双重风险。 |
| [^97] | [BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models](https://arxiv.org/abs/2612.49633) | BPEByte将预训练BPE词表仅作为统计先验复用，通过OnlineBPE解析器在字节trie上以O(1)的CPU开销因果地确定补丁边界，使分层字节级语言模型无需神经解析器或脆弱的启发式规则即可获得对扰动鲁棒且高效的补丁划分。 |
| [^98] | [Evaluating Direct Weight Editing for On-Device Dialogue Generation](https://arxiv.org/abs/2612.49590) | 本研究证明，无需重新训练的直接权重编辑即可将云端对话系统的响应指令成功迁移到智能手机上离线运行的4-bit紧凑模型（Gemma 4 E4B-IT）中，使执行预期动作的回复从12例增至16例，并将“可用且质量不逊于云端回复”的比例从40%提升至65%。 |
| [^99] | [AIDA: Unifying Multimodal Depression Assessment and Intervention through Closed-Loop Planning](https://arxiv.org/abs/2612.49588) | AIDA提出了一个闭环框架，利用面部、声学和语言线索评估抑郁症状严重程度，并通过明确且可修订的计划将评估结果与CBT干预动态衔接，在用户报告障碍时自适应地调整干预方案。 |
| [^100] | [Predicting Japanese Reading Behavior with 105 N-gram Models and Four Neural Language Models: Training Data, Perplexity, and Reading Stage](https://arxiv.org/abs/2612.49560) | 该研究利用29名日语读者的眼动数据训练105个n-gram模型并与四个神经语言模型对比，发现增加训练数据能同时改善困惑度和阅读行为预测，但在同等数据量下两者关联较弱，且n-gram模型在预测首次注视时间方面常优于神经语言模型。 |
| [^101] | [GeneScholar: an LLM-driven gene summarization tool for biomedical research](https://arxiv.org/abs/2612.49539) | GeneScholar利用同一个通用大语言模型的三个实例，无需任务特定微调即可从公开文献中提取、验证并聚合基因知识，生成每个陈述都附带文献来源的可追溯基因摘要工具。 |
| [^102] | [Newtonometry: Benchmarking AI Agents on Applied Science](https://arxiv.org/abs/2612.49532) | 该论文提出了Newtonometry基准，包含41个由一线科学家和工程师编写、且大多含有错误或误导性数据的应用科学任务，测试表明最佳AI智能体通过率仅40.7%、中位数仅5.3%，揭示了当前AI智能体在真实应用科学任务上的能力仍十分有限。 |
| [^103] | [Verified and Learned State Writing for Few-Step Flow-Map Language Models](https://arxiv.org/abs/2612.49495) | 本文提出“状态写入”方法，通过把已选定的token反馈回连续状态并将其余位置重置为噪声，使流映射模型的每次调用以前文选定token为条件，从而突破按位置分解的端点限制，同时改进投机解码验证（验证树分支可以各不相同）与奖励训练（策略不再局限于位置乘积）两类应用。 |
| [^104] | [ReBPE: Iteratively Improving the Internal Structure of a Structured Tokeniser by Mining its Internal Structure](https://arxiv.org/abs/2612.49453) | ReBPE通过挖掘BPE分词器的内部结构并在剪枝与合并建议之间迭代交替优化，在14种语言的形态对齐任务上平均取得超过11%的F1提升，优于原始的BPE-knockout算法。 |
| [^105] | [Serbian Parliament 2013-2022: 2,150.7 Hours of Speech with the Time of Every Word and Every Letter](https://arxiv.org/abs/2612.49429) | 该论文发布了一个涵盖2013-2022年、长达2,150.7小时的塞尔维亚议会语音数据集，包含457,865个片段，借助无需训练模型和GPU的ECA对齐器实现了每个词和每个字母的精确时间对齐。 |
| [^106] | [FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments](https://arxiv.org/abs/2612.49404) | 该论文提出FullStackArena，一个基于六个完全可运行、动态且随时间演化的全栈网站的新基准测试，用于评估浏览器智能体应对现代网络非确定性和部分可观测挑战的能力。 |
| [^107] | [Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research](https://arxiv.org/abs/2612.49400) | 本文提出一种基于网络的文本挖掘方法和候选列表验证策略，能够在前瞻性研究中捕捉主题建模方法（如BERTopic）容易遗漏的罕见弱信号概念，并通过2010-2015年太空研究文献的历史回溯验证了其有效性。 |
| [^108] | [How Language Models Reconcile Grammatical Diversity with Shared Human Meaning](https://arxiv.org/abs/2612.49388) | 该研究发现来自5个不同家族的语言模型在60种、24个语系的语言上形成了高度趋同的语义表征——词义共识超越印欧语系边界、追踪共词化与小句句法，且仅数百个神经元即可跨语言迁移“数”与“性”等语法特征——表明语言模型以共享的人类意义表征调和了语法多样性。 |
| [^109] | [Reducing Answer Changes Caused by Irrelevant Patient Demographics in Clinical Language Models with MedParity](https://arxiv.org/abs/2612.49387) | 本文提出MedBias-CF英法双语配对基准测试来量化临床语言模型对无关人口统计信息（如法定性别变更、跨性别、无家可归状态）引起的答案偏移，并训练MedParity——一个基于一致性损失的LoRA适配器——来减少这种偏见。 |
| [^110] | [When RLVR Sharpens and SFT Expands: Reliability, Coverage, and Boundaries in Small Math Models](https://arxiv.org/abs/2612.49359) | 该研究通过“可靠性”与“覆盖度”两项指标在统一简单提示下评测发现：RLVR主要“锐化”小型数学模型，即只提升其在基座模型已能偶尔解决的问题上的单次正确率而几乎不扩大解决新问题的覆盖度，而SFT则负责扩展覆盖度，同时揭示训练所用聊天提示会使RL增益被夸大25-28个百分点。 |
| [^111] | [Discovering Covert Group-Conditional Behavior in LLMs](https://arxiv.org/abs/2612.49353) | 该论文提出了一个利用辅助大语言模型自动检测大语言模型中隐蔽地针对特定用户群体区别对待行为的流水线，在包括AuditBench在内的28个审计案例中的17个里成功发现了隐藏的群体条件性行为并识别出受影响群体。 |
| [^112] | [Derail, Then Repair: How a Chat Template Inflates Reported RL Gains in Math Language Models](https://arxiv.org/abs/2612.49352) | 论文发现聊天模板本身就会使Qwen基座数学模型“脱轨”导致准确率大幅下降，而RL训练只是修复了这一损害却被误计为强化学习收益，并提出将报告收益三分解的方法来揭示这种虚高的评估结果。 |
| [^113] | [How Questions Shape the Formation and Use of Inferences in Large Language Models](https://arxiv.org/abs/2612.49349) | 该论文通过对LLM隐藏状态进行因果干预，揭示了模型在看到问题之前就已从前提中独立形成推论，而问题的真正作用是决定这些推论在下游何时、如何被使用。 |
| [^114] | [Self-Critic Reinforcement Learning: Learning to Critique Transfers to Generation](https://arxiv.org/abs/2612.49345) | 该论文提出自我批评强化学习框架，仅通过让模型依据结构化评分标准训练批评自身输出的能力，无需外部监督信号、参考答案或答案梯度，就能将批评能力的提升直接迁移为生成质量的改进，使 Qwen3-1.7B 在 AIME 数学竞赛上的准确率从 41.3% 提升至 47.2%。 |
| [^115] | [Manina-4B-HD-2.0: Pure Native GUI Grounding with Coordinate GRPO and Foveated Refinement](https://arxiv.org/abs/2612.49343) | 提出了Manina-4B-HD-2.0，一个无需自定义空间读取头的纯原生单头GUI定位模型，通过多尺度三格式SFT、坐标GRPO和中央凹两遍细化，在保持与标准量化运行时兼容的同时，在多个GUI基准上取得了领先的定位准确率。 |
| [^116] | [Artifact-Driven Metadata Schema Development: A Human-in-the-Loop Methodology with Multimodal LLMs](https://arxiv.org/abs/2612.49306) | 该论文提出了一种数据制品驱动、人在回路的元数据模式开发方法论，利用多模态大语言模型辅助制品解释与语义综合，同时由人类专家把控关键决策，从而解决缺乏预定义结构时元数据抽取的自举难题。 |
| [^117] | [CIMA: Toolkit for Circuit Investigation and Model Analysis](https://arxiv.org/abs/2612.49266) | CIMA是一个开源工具包，将语言模型机制可解释性研究中的任务构建、电路发现、因果验证与表示分析整合为统一工作流，支持43个预定义任务及跨任务、模型检查点和提示框架的系统性比较与可复现研究。 |
| [^118] | [Akili: Recognition of Prior Exposure Under Bounded Language Model Memory](https://arxiv.org/abs/2612.49257) | 该论文提出了 Akili 框架，将语言模型的“先验接触”（某信息是否出现在上下文中）与“精确召回”（能否复现其对应值）形式化地区分开，并通过线性探针实验证明：即使在精确召回失败且注意力受限的情况下，模型仍能在行为层面识别信息是否曾被提供过。 |
| [^119] | [TokenDSP: Training-Free Prompt Compression via Spectral Residual and Information-Theoretic Analysis of Token Embeddings](https://arxiv.org/abs/2612.49230) | TokenDSP 提出一种无需训练的提示压缩方法，将冻结编码器的词元嵌入视为多通道离散时间信号，通过短时傅里叶变换等频谱特性为词语打分并压缩提示，从而避免了 LLMLingua-2 等监督分类器带来的高延迟与内存开销。 |
| [^120] | [Do Structured Rationale Prompts Improve Probability Estimates? A Retrospective Metaculus Study](https://arxiv.org/abs/2612.49225) | 在一项回顾性Metaculus评估中发现，结构化理据提示对多数语言模型的二元事件概率估计并无一致改善，但对部分推理型模型（如Qwen3 thinking）能显著降低Brier分数。 |
| [^121] | [Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models](https://arxiv.org/abs/2612.49111) | 该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。 |
| [^122] | [OpenPerspectiveAPI: Open Distillations of the Perspective API](https://arxiv.org/abs/2612.48737) | 提出了从即将停止服务的封闭 Perspective API 蒸馏而来的开放模型 OpenPerspectiveAPI，该模型基于140M参数的 mmBERT-small，可在18种语言中高精度复现其20个毒性及对话属性评分（MAE仅0.030），并显著优于现有开放毒性分类器。 |
| [^123] | [Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use](https://arxiv.org/abs/2612.48633) | Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。 |
| [^124] | [Language Models Remember What They Are Trained to Hide](https://arxiv.org/abs/2612.48449) | 该论文发现，经过编辑或施加拒绝策略后的语言模型虽然在表面上返回一致的答案，但其内部仍保留着编辑前的先验训练信息，且这些隐藏信息可被盲解码器以约61.7%的准确率恢复，说明现有的编辑与拒绝机制并不能真正抹除模型的记忆。 |
| [^125] | [Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay](https://arxiv.org/abs/2612.48259) | 该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。 |
| [^126] | [LGMem: Lightweight Graph Memory for Long-Term Conversational Agents](https://arxiv.org/abs/2612.48131) | 提出了LGMem轻量级图记忆框架，通过无需调用大语言模型的高效记忆构建与反思引导的迭代检索机制，解决长期对话智能体低成本构建记忆和可靠获取充分证据的两大难题。 |
| [^127] | [An Audited LLM Framework and Synthetic Text Dataset for Structuring Rectal Cancer MRI Narratives](https://arxiv.org/abs/2612.46971) | 该研究构建了一个可审计的LLM框架与配对合成文本数据集，用于评估将直肠癌MRI分期叙述转换为结构化报告的任务，并通过六种模型配置的基准测试验证了其在医学报告结构化评估中的价值。 |
| [^128] | [AfriCC: A Community-Seeded, Quality-Filtered Common Crawl Corpus for 254 African Languages](https://arxiv.org/abs/2612.46969) | 该论文通过邀请非洲母语使用者提供网站地址作为爬取种子，并结合双重语言识别模型与元数据过滤，构建了首个由社区驱动、覆盖254种非洲语言的高质量网络语料库AfriCC，其中99.1%的种子文档在现有公开语料库中独一无二。 |
| [^129] | [Keepace.ai 1.5: Better Workout Design by Internalizing Domain Expertise](https://arxiv.org/abs/2612.46160) | 该论文提出 Keepace.ai 1.5，通过“先修复指令遵循、在守护它的同时强化三项核心能力、再用在策略自蒸馏把教练准则内化到模型中”的三步后训练方法，摆脱对冗长系统提示词的依赖，从而设计出更优的训练方案。 |
| [^130] | [Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut](https://arxiv.org/abs/2612.42114) | 研究发现，当出现捷径时，与复用同一中间判断的任务相比，让小型 Transformer 同时训练一个检查无关属性的任务反而更能保护原有规则不被捷径取代，且这种保护效应部分源于优化器设置（如梯度裁剪）。 |
| [^131] | [Who Promised What? Role Binding in Three-Bit Messages](https://arxiv.org/abs/2612.41211) | 该论文研究了在三份供应商回复（确认、有条件报价、拒绝）的摘要中，学习到的三比特编码能以92.2%的平衡准确率检测角色重复，并通过编码器选择性保护答案来传输重复警告，但保留失去唯一答案的旧答案会压缩警告的传输空间。 |
| [^132] | [Deslopper](https://arxiv.org/abs/2612.41139) | 本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。 |
| [^133] | [Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere](https://arxiv.org/abs/2612.34841) | 研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。 |
| [^134] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^135] | [Can large language models assess how well behaviour change techniques are delivered? Proof-of-concept study of exercise coaching transcripts](https://arxiv.org/abs/2612.30902) | 本研究开发了一个概念验证流程，证明在可信研究环境中本地部署的开源大语言模型能够依据行为改变干预本体对运动指导中的行为改变技术实施质量进行评分，为可扩展的干预保真度评估提供了新途径。 |
| [^136] | [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417) | DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。 |
| [^137] | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713) | REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。 |
| [^138] | [KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents](https://arxiv.org/abs/2612.22802) | KV-CHEESE 通过轻量级 Dual-Delta 控制器实现主动式学习型 KV 缓存淘汰，并与低侵入稀疏服务运行时协同设计，在淘汰约 60% KV 缓存的情况下于 SWE-Bench Pro V2 上保持了与完整 KV 缓存相当的性能。 |
| [^139] | [KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG](https://arxiv.org/abs/2611.36349) | 该论文提出KVFocus框架，利用基于扰动理论推导的token风险评分，在预填充阶段精准选择需要重计算的KV缓存token，从而有效平衡RAG场景中答案质量与首token生成延迟之间的权衡。 |
| [^140] | [JHealthBench-L: Clinician-Reviewed Localization of HealthBench for Rubric-Based Medical LLM Evaluation in Japan](https://arxiv.org/abs/2611.34024) | 该论文提出了JHealthBench-L，一个通过LLM起草加多阶段临床医生审校流程、将HealthBench的评分准则本地化到日本医疗情境的基准，解决了机器翻译无法消除准则中区域性医疗假设从而导致评估不公的问题。 |
| [^141] | [SDG: State-Dependent Gating at Chunk Boundaries for Linear Attention](https://arxiv.org/abs/2611.26637) | 提出SDG方法，通过在分块边界处依据记忆状态的变化计算逐元素门控，为线性注意力模型提供状态反馈的遗忘机制，同时保持块内并行计算的高效性。 |
| [^142] | [Piccolo: Co-Evolving Decision Models and Data through Recursive Self-Improvement](https://arxiv.org/abs/2611.24651) | Piccolo是一系列通过智能体数据工程与递归自我改进实现模型能力与训练数据协同演化的多模态决策模型，其中Piccolo-27B以75.59分登顶Decision Index Vision Full排行榜。 |
| [^143] | [Limite 1B - Violetto: Technical Report](https://arxiv.org/abs/2611.21646) | Limite 1B - Violetto 是一个仅 10 亿参数的数学推理模型，通过在精心策划的数学语料上从头训练，并结合知识蒸馏、监督微调与 RLVR 后训练，在 AIME 2026 上取得 94.01% 的成绩，性能媲美参数量数倍于它的模型。 |
| [^144] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^145] | [A Quantitative Approach to Asch Conformity in Frontier Large Language Models](https://arxiv.org/abs/2610.36668) | 该论文提出一种定量方法，通过对单个问题重复采样获得答案分布，并比较模型接触人为制造共识前后的分布差异，证实前沿大语言模型存在从众效应，并量化了从众发生的条件与程度。 |
| [^146] | [Mine or Yours? Mind-Bridged Language Models Take Each Other's Memories as Their Own](https://arxiv.org/abs/2610.33020) | 该研究通过连接两个相同语言模型副本的内部记忆，发现接收方会系统性地把搭档的私有规则和暗号当作自己的（在搭档记忆权重加倍时高达97%），揭示了模型间直接的记忆共享会模糊“自我”与“他人”的认知边界。 |
| [^147] | [FusionEval: Benchmarking Model Fusion for Large Language Models](https://arxiv.org/abs/2610.30162) | 提出了FusionEval基准，通过受控专家池和统一评估套件系统评估大语言模型的模型融合方法，揭示无需训练的融合方法虽能保留推理性能，但会显著损害工具使用能力。 |
| [^148] | [ACE-Compression: An Ability-Centric Evaluation of Compressed Large Language Models](https://arxiv.org/abs/2610.27913) | 该论文提出ACE-Compression框架，首次从核心能力（而非仅任务分数）的角度系统评估压缩后的大语言模型，涵盖程序性推理、知识真实性、社会认知与人格一致性四个维度，揭示了传统任务评估无法发现的能力悄然退化问题。 |
| [^149] | [Auditing Escalation Reliability in Healthcare LLM Agents: A Perturbation-Controlled Benchmark of Workflow-State Failures](https://arxiv.org/abs/2610.21270) | 该论文构建了一个包含400个合成医疗工作流片段的扰动控制基准，用于审计医疗LLM智能体在证据缺失、过时或冲突时的“升级转诊”可靠性，发现尽管干净决策准确率高达0.97，模型仍会错过32%--97%的必要升级，且更大的模型只能缩小而非消除该差距。 |
| [^150] | [From Agents to Edges: Paired Optimization for Multi-Agent Collaboration](https://arxiv.org/abs/2610.18069) | 提出了PACO方法，在保持模型权重、智能体角色和工作流拓扑不变的前提下，成对联合优化多智能体系统中每条通信边两端的指令及共享通信约定，显著提升多智能体协作效果。 |
| [^151] | [Everyone Was Right: Lexical Representations in Language Models Are Both Abstract and Holistic](https://arxiv.org/abs/2610.17538) | 通过将语言模型的词表征分解为条目成分、类别成分及其交互作用，研究发现组合特异性信息始终存在、随层数增长、与两种成分均有重叠，且其本质上是语言学性的，反映训练数据而非模型架构。 |
| [^152] | [Residual Advantage: Student-Relative Teacher Guidance for RL with Verifiable Rewards](https://arxiv.org/abs/2610.11519) | 提出残差优势（RA）方法，将师生概率残差转化为有界且经中心化的优势信号并与验证器优势结合，为可验证奖励强化学习提供稳定、解耦的教师引导。 |
| [^153] | [Itgan at NADI 2026 shared task: Parameter-Efficient Whisper Adaptation for Robust, Mixed-Dialect and Code-Switched Arabic ASR](https://arxiv.org/abs/2610.09934) | 该论文提出在消费级GPU上用LoRA参数高效适配Whisper的统一方案，在NADI 2026的三个阿拉伯语ASR子任务（国家级、混合方言和突尼斯语码转换）中均取得有竞争力的结果，其中突尼斯语码转换任务获得第二名并取得领先提交中最低的字符错误率。 |
| [^154] | [Have I Seen Enough? Frozen Video-Language Models Encode Evidence Readiness](https://arxiv.org/abs/2610.08560) | 该论文发现冻结的视频-语言模型内部已线性编码了一种由问题条件化、可跨基准泛化且与答案对错无关的“证据就绪度”信号，因此无需额外训练触发器即可判断流式视频问答中证据是否已充分到来。 |
| [^155] | [Other Requests in the Batch Can Change an LLM's Answer: Shared Early Stopping in KV Cache Quantization](https://arxiv.org/abs/2610.06251) | 本文揭示了 Hugging Face Transformers 中的 HQQ KV缓存量化因对整个批次共用统一的早停规则，使得同一请求的回答会受同批次其他无关请求的影响，从而破坏了批处理请求之间的独立性。 |
| [^156] | [Sapien: A Stateful Policy Engine for Autonomous AI Agents](https://arxiv.org/abs/2610.00797) | Sapien是一个有状态策略引擎，通过扩展正则表达式指定允许的工具调用序列来执行有状态的上下文安全策略，在几乎不损失智能体效用的情况下，即使智能体被完全劫持也能排除AgentDojo上93-95%和Toolathlon上62-85%的攻击。 |
| [^157] | [Bayesian Fine-tuning Yields Language Models that are as Bayesian as their Beliefs Allow](https://arxiv.org/abs/2610.00679) | 本文提出从行为、表征到计算逐层严格递进的贝叶斯决策者判定标准，发现基于最优贝叶斯模型输出的微调能让语言模型在其信念允许范围内表现得尽可能贝叶斯，而直接在真实答案上进行标准SFT则达不到这种程度。 |
| [^158] | [MARCO: Multi-Round Agentic Reinforcement for Conditional Molecular Optimization](https://arxiv.org/abs/2609.36683) | MARCO提出了一个基于评估器的多轮强化学习框架，通过“提议—反馈—修订”轨迹和聚合回合奖励的组相对策略优化，训练分子编辑器在多目标分子优化中同时兼顾有效性、性质改进与相似性控制。 |
| [^159] | [On-Policy Distillation for LLM-based Multi-agent Systems](https://arxiv.org/abs/2609.34234) | 该论文提出将在线策略蒸馏引入基于大语言模型的多智能体系统的联合后训练，以token级教师监督这一密集信号，克服强化学习中团队奖励信用分配不明、局部奖励需逐任务重新设计的难题，从而在保留共享知识的同时构建智能体间互补的角色专业化能力。 |
| [^160] | [Update-aware SAM for Cross-domain On-Policy Disitllation of LLM-based Agents](https://arxiv.org/abs/2609.34225) | 论文发现模型合并的收益在领域对之间两极分化，并将其归因于跨域更新耦合现象，进而提出更新感知的SAM方法，使基于LLM的智能体即使存在负迁移的领域对也能实现高效的跨域在线策略蒸馏。 |
| [^161] | [Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness](https://arxiv.org/abs/2609.30820) | 该论文揭示了循环Transformer低比特训练后量化的两种失效模式——“反馈暴露”（无恒等路径的量化层误差在递归中被反复放大回馈，且该现象同样存在于Mamba等非Transformer架构）和“校准盲区”（单步GPTQ仅依赖第0步激活校准，忽视后续递归步的输入方向）。 |
| [^162] | [Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2609.23697) | 提出TrustMOPD方法，以专家模型RL训练前后相对于共享参考模型的位移作为token级可靠性代理，实现无标签的多教师加权蒸馏监督分配，将学生模型性能恢复率从54.4%大幅提升至91.5%。 |
| [^163] | [GrowMTP: Can RL Grow Its Own Draft Head?](https://arxiv.org/abs/2609.16648) | 提出GrowMTP，利用RL训练自身的采样分布与验证监督信号，在RL循环内从零在线训练推测解码草稿头，免去额外的预训练或预热成本，且草稿头更新与策略主干完全解耦。 |
| [^164] | [Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference](https://arxiv.org/abs/2609.13205) | 提出了一种免训练的自索引注意力框架，利用共享的1比特符号索引在预填充和解码阶段统一实现高效token检索，同时兼容外部KV缓存压缩，在5%注意力密度下达到接近密集注意力的准确率，并获得高达6.1倍预填充和10.3倍解码的算子加速。 |
| [^165] | [Why We Care About Understanding: Competence through Predictive Compression](https://arxiv.org/abs/2609.04962) | 本文提出理解是对稳健能力的有效代理——通过掌握可实现预测的关系结构心理模型进而实现压缩——从而弥合了信息论“理解即压缩”传统与哲学家对理解的概念刻画之间的鸿沟。 |
| [^166] | [User Feedback Provides a Unique Signal that LLMs Can not Detect](https://arxiv.org/abs/2609.02859) | 用户反馈是LLM改进的高价值学习信号，其看似无效源于评估范式的系统性偏差——模型自身无法察觉反馈带来的改进，而实验证明基于反馈的修订能以显著更高的比率解决目标问题。 |
| [^167] | [SeMoCo: A Semantic-First Motion Codec for Motion Language Modeling](https://arxiv.org/abs/2608.24334) | 提出语义优先的运动编解码器SeMoCo，将每个运动标记分解为一个语义标记与残差运动学标记序列，配合双轴生成器分别建模语义演进与运动学细节以实现语言条件下的文本到动作生成，并构建了统一于SOMA表示的大规模多源人体运动数据集Ω-MotionVerse。 |
| [^168] | [Toward Long-Horizon Embodied Decision-Making with Multimodal Memory Management](https://arxiv.org/abs/2608.01456) | 提出DunphyBench基准，让具身智能体在1,200步内探索多个候选房屋并依据用户显性或隐性偏好做出最佳选择，通过对十个前沿视觉-语言模型在多种记忆与工具配置下共18,000个会话的评估，揭示了当前智能体在长时程多模态记忆管理与细粒度具身决策上的不足。 |
| [^169] | [Exemplars in Disguise: Pure Exemplar Models Mimic Abstraction-First Learning](https://arxiv.org/abs/2608.00821) | 本文揭示了纯记忆模型在特定条件下会伪装成抽象优先学习，挑战了大型语言模型先学抽象知识的论断，并指出分布式表示中项目特定与抽象知识的区分可能不成立。 |
| [^170] | [Do Correctness Probes Track What Is True or What LLMs Take to Be True?](https://arxiv.org/abs/2607.16799) | 论文发现正确性探针实际追踪的是大语言模型自身的判断而非客观真实——即使采用平衡的探针方向或移除自我判断成分，探针仍倾向于偏向模型认可的错误答案，无法真正追踪正确性。 |
| [^171] | [Where to cut, how deep: BPE and Unigram-LM on chemistry SMILES](https://arxiv.org/abs/2607.05691) | 该论文通过22个匹配条件的受控实验，首次系统比较了BPE与Unigram-LM两种分词算法在化学SMILES上的表现，发现两者学习相同的高频化学骨架、仅在低频长尾部分产生分化。 |
| [^172] | [Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code](https://arxiv.org/abs/2606.11817) | 该论文揭示了语法约束解码（GCD）这一可靠性增强技术可被反直觉地利用为越狱攻击面，提出了 CodeSpear 攻击使大语言模型生成恶意代码，并进一步提出 CodeShield 安全对齐方法，使模型在攻击者控制的语法约束下仍能保持安全行为。 |
| [^173] | [Progress-SQL: Improving Reinforcement Learning for Text-to-SQL via Progressive Rewards](https://arxiv.org/abs/2606.06825) | 提出Progress-SQL多轮强化学习框架，通过Oracle引导的诊断树（ODT）生成诊断反馈，并定义渐进式奖励来衡量SQL的逐轮改进，从而显著提升Text-to-SQL的多轮修正能力。 |
| [^174] | [VCap: Hypergeometric Rewards for Weak-to-Strong Visual Captioning](https://arxiv.org/abs/2605.28023) | VCap提出“证人-裁决者”奖励机制，将参考描述与视觉信号配对，通过基于视觉信号的事实一致性验证提供超几何分布级精度的奖励信号，从而在弱到强视觉描述任务中有效减少遗漏与幻觉。 |
| [^175] | [E-PMQ: Expert-Guided Post-Merge Quantization with Merged-Weight Anchoring](https://arxiv.org/abs/2605.16882) | 提出 E-PMQ 框架，利用源专家权重引导与合并权重锚定，解耦并缓解合并后量化中相互耦合的量化偏差与合并偏差，从而实现多专家整合模型的高效低比特部署。 |
| [^176] | [MemReread: Enhancing Agentic Long-Context Reasoning via Memory-Guided Rereading](https://arxiv.org/abs/2605.10268) | MemReread通过在最终记忆不充分时触发问题分解与针对性重读，恢复流式阅读中被过早丢弃的间接证据，从而在不依赖中间检索的情况下增强智能体的长上下文非线性推理能力，并结合强化学习提升长度外推能力和重读次数的自适应决策。 |
| [^177] | [SOD: Step-wise On-policy Distillation for Small Language Model Agents](https://arxiv.org/abs/2605.07725) | 提出SOD框架，通过逐步自适应调整蒸馏强度，解决了小语言模型在工具集成推理中因错误级联导致在线策略蒸馏失效的问题。 |
| [^178] | [Not All Sensitivity Is Semantic: Answer Flips vs. Format Drift in LLMs](https://arxiv.org/abs/2605.04665) | 论文提出ParaConsist基准，证明大语言模型的提示敏感性包含两种独立的失效模式——由提示脚手架驱动的格式漂移和由任务难度与模型能力主导的答案翻转，二者内部机制不同且相互冲突。 |
| [^179] | [Locating Errors in Tables Whose Entries and Totals May Both Be Wrong](https://arxiv.org/abs/2604.23588) | 该论文研究了当表格的条目与总计都可能出错时如何定位错误，给出了使表格恢复自洽的最短更正列表长度的公式与唯一性判定条件，并证明在错误位置固定、大小随机的假设下，真实的更正几乎必然是唯一的最短列表。 |
| [^180] | [Exceptions to Exceptions: How Deep Must a Rule Be Read?](https://arxiv.org/abs/2604.23585) | 该论文证明：对于含嵌套例外的树状法律文本，当条件满足概率低于某临界值时，有限深度阅读的出错概率随深度指数衰减；一旦超过该临界值，任何阅读深度下都存在以固定正概率被误读的文本。 |
| [^181] | [The Worst-Case Expected Cost of Asking Language Models in Sequence](https://arxiv.org/abs/2604.23577) | 本文在仅已知各语言模型成功率的前提下，确定了任意预先固定的顺序询问序列期望成本的精确范围，刻画了使每个序列期望成本最大的最坏失败模式（即保证成本），并证明模型排序后用已知算法即可找到保证成本最低的询问序列。 |
| [^182] | [Peer-Predictive Self-Training for Language Model Reasoning](https://arxiv.org/abs/2604.13356) | 该论文提出了一种无标签的同伴预测自训练框架（PST），让多个语言模型以跨模型聚合答案作为内部参考信号，并利用逐点互信息来调节自训练更新幅度，从而在数学推理任务上实现无需外部监督的协同自我改进。 |
| [^183] | [SepSeq: A Training-Free Framework for Long Numerical Sequence Processing in LLMs](https://arxiv.org/abs/2604.07737) | SepSeq是一种无需训练的即插即用框架，通过策略性插入分隔符token作为注意力汇聚点来缓解Softmax注意力分散问题，在9个主流LLM上将长数值序列处理的准确率平均相对提升35.6%，同时减少16.4%的推理token消耗。 |
| [^184] | [WebExpert: domain-aware web agents with critic-guided expert experience for high-precision search](https://arxiv.org/abs/2604.06177) | WebExpert是一个领域感知的网络智能体，通过句子级经验检索、弱监督面板归纳和偏好优化规划三项创新，在金融、生物医学等专业领域的网络搜索任务中显著提升答案精确匹配率并减少页面跳转次数。 |
| [^185] | [Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement](https://arxiv.org/abs/2604.06155) | 本文提出LSE-MTP方法，通过将多Token预测锚定到教师强制的隐藏状态轨迹上，解决了标准MTP因离散Token监督导致的结构性幻觉问题，从而帮助LLM学习更一致的内部世界模型。 |
| [^186] | [Same Geometry, Opposite Noise: Transformer Magnitude Representations Lack Scalar Variability](https://arxiv.org/abs/2604.04469) | 研究发现Transformer语言模型数值表征的变异性随数值增大反而降低，与生物数值系统中“噪声随数值成比例增长”的标量变异性特性恰好相反。 |
| [^187] | [IndustryCode: A Benchmark for Industry Code Generation](https://arxiv.org/abs/2604.02729) | 该论文提出了首个跨越多个工业领域和多种编程语言的综合性代码生成基准IndustryCode，包含由125个工业挑战衍生的579个子问题，用以评估大型语言模型在真实工业场景中的代码生成与泛化能力。 |
| [^188] | [Categorical Perception in Large Language Model Hidden States: Structural Warping at Digit-Count Boundaries](https://arxiv.org/abs/2603.28258) | 研究发现大语言模型的隐状态表征在数字位数边界（10和100）处出现了类似人类范畴知觉的结构性几何扭曲，且该效应仅出现在具有分词不连续性的结构边界处。 |
| [^189] | [PROMPT2BOX:Improving LLM Weakness Discovery and Specificity Estimation by Uncovering Entailment Structure among Prompts](https://arxiv.org/abs/2603.21438) | 该论文提出Prompt2Box方法，将提示词嵌入到盒嵌入空间中，以同时捕捉语义相似性和提示词之间的具体性（蕴含）关系，从而实现对大语言模型弱点的细粒度发现与具体性估计。 |
| [^190] | [RRAttention: Dynamic Block Sparse Attention via Per-Head Round-Robin Shifts for Long-Context Inference](https://arxiv.org/abs/2602.05853) | RRAttention 提出逐头轮转采样策略，在保持查询独立性的同时实现高效的全局模式发现，将注意力复杂度从 O(L²) 降至 O(L²/S²)，从而实现高效的长上下文推理。 |
| [^191] | [Instruction Anchor: Dissecting the Mechanistic Dynamics of Modality Arbitration](https://arxiv.org/abs/2602.03677) | 该论文通过信息流视角揭示了多模态大语言模型的模态仲裁机制：指令token作为结构性锚点，浅层注意力层无差别地将多模态信息聚合到指令token上，而深层注意力层则由稀疏的注意力头子集驱动，根据指令意图选择性地强化符合指令的子空间来完成模态仲裁。 |
| [^192] | [Hold Onto That Thought: Assessing KV Cache Compression On Reasoning](https://arxiv.org/abs/2512.12008) | 该论文系统评估了多种流行的KV缓存压缩策略在需要长解码的单查询推理任务上的表现，揭示了针对预填充阶段设计的驱逐方法在长链推理场景下的局限性。 |
| [^193] | [ARES: Multimodal Adaptive Reasoning via Difficulty-Aware Token-Level Entropy Shaping](https://arxiv.org/abs/2510.08457) | ARES通过难度感知的token级熵塑形方法，动态调整多模态大推理模型在不同难度任务上的探索力度，解决了简单问题上过度思考、困难问题上探索不足的不平衡问题。 |
| [^194] | [Revisiting Long-context Modeling from Context Denoising Perspective](https://arxiv.org/abs/2510.05862) | 该论文提出用积分梯度（IG）分数来检测和量化上下文中的无关噪声，并据此提出上下文去噪训练（CDT）策略，通过缓解无关token对模型注意力的干扰，显著提升长上下文模型对关键信息的关注和预测能力。 |
| [^195] | [AutiHero: Engaging Parents in Creating Personalized, Multi-path Social Narratives for Autistic Children](https://arxiv.org/abs/2509.17608) | AutiHero是一个基于生成式AI的社交故事系统，帮助家长为自闭症儿童创作个性化的多路径故事，使亲子共读时能共同探索不同行为选择及其后果，有助于促进日常情境讨论与家长反思。 |
| [^196] | [LENS: Choosing Among Language Models with Intermediate-Layer Answer Probabilities](https://arxiv.org/abs/2507.23167) | LENS 方法通过在语言模型中间层的答案概率上拟合线性分类器来从多个模型中选择最佳答案，虽然相比仅用最终层分布有小幅提升，但并未可靠地超越简单的概率平均或最强的单一模型。 |
| [^197] | [Robust Preference Optimization via Dynamic Target Margins](https://arxiv.org/abs/2506.03690) | 本文提出γ-PO算法，通过在偏好对级别动态调整奖励边距，优先高置信度样本并抑制噪声，从而提升DPO在大模型对齐中的鲁棒性。 |
| [^198] | [PAM: Training Moderation Filters from Policy-Derived Supervision](https://arxiv.org/abs/2505.19766) | PAM框架将自然语言政策编译为带合规分数的结构化监督数据，无需人工标注即可训练定制审核过滤器，在安全基准和新建政策执行基准上达到或超越现有安全过滤器和政策推理模型的表现。 |
| [^199] | [SignXray: Plug-and-Play Sign Encoding in a Face-Hand-Body Multi-Prior Space](https://arxiv.org/abs/2504.16315) | SignXray提出了一种即插即用的手语视频编码器，通过将SMPLer-X、DWPose、MediaPipe、PrimeDepth和Sapiens五种异构人体先验知识蒸馏到统一的RGB ViT表征中，使下游模型能通过单一可复用的特征接口获取面部、手部和身体的互补信息。 |
| [^200] | [Efficient Dynamic Clustering-Based Document Compression for Retrieval-Augmented-Generation](https://arxiv.org/abs/2504.03165) | 该论文提出了EDC2-RAG框架，通过高效动态聚类利用文档间的潜在关系来压缩检索文档、去除噪声与冗余内容，从而在知识问答和幻觉检测任务上实现一致的性能提升。 |
| [^201] | [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495) | 该论文提出通过逐点生成式奖励建模（GRM）和自原则批判调优（SPCT）学习方法，实现通用奖励模型的推理时可扩展性，从而利用更多推理计算为LLM提供更准确、通用的奖励信号。 |
| [^202] | [StableToolBench-MirrorAPI: Modeling Tool Environments as Mirrors of 7,000+ Real-World APIs](https://arxiv.org/abs/2503.20527) | 提出MirrorAPI框架，通过监督微调和思维链推理训练专门的LLM来模拟7000多个真实API的响应，为工具学习基准测试提供准确且稳定的工具环境模拟。 |
| [^203] | [Why Are Positional Encodings Nonessential for Deep Autoregressive Transformers? Revisiting a Petroglyph](https://arxiv.org/abs/2501.00659) | 本文回顾并澄清了一个长期被遗忘但近期被重新发现的结论：只要有多于一层，自回归Transformer无需显式位置编码即可分辨词元顺序，因为置换不变的集合处理器级联在自回归设置中能共同表现出序列敏感行为。 |
| [^204] | [LOGO -- Long cOntext aliGnment via efficient preference Optimization](https://arxiv.org/abs/2410.18533) | 该论文提出LOGO训练策略，首次将偏好优化引入长上下文对齐，以高效地提升长上下文模型的生成能力。 |
| [^205] | [HLM-Cite: Hybrid Language Model Workflow for Text-based Scientific Citation Prediction](https://arxiv.org/abs/2410.09112) | 该论文提出HLM-Cite混合语言模型工作流，通过克服上下文长度限制和隐式逻辑关系两大挑战，利用大语言模型的文本推理能力，实现基于论文间深层逻辑关系而非表面文本相似性的科学引用预测。 |
| [^206] | [OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System](https://arxiv.org/abs/2409.07497) | OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。 |
| [^207] | [Revisiting the Phenomenon of Syntactic Complexity Convergence on German Dialogue Data](https://arxiv.org/abs/2408.12177) | 本研究通过基于依存句法分析的改进指标，在德语对话数据中统计验证了句法复杂度趋同现象的存在，表明该现象具有跨语言的一定普遍性。 |
| [^208] | [NeedleBench: Evaluating LLM Retrieval and Reasoning Across Varying Information Densities](https://arxiv.org/abs/2407.11963) | 提出NeedleBench合成评估框架，通过在双语长上下文任务的不同深度系统嵌入关键数据点，在信息稀疏和信息密集两种场景下严格评估大语言模型的检索与推理能力。 |
| [^209] | [LOLAMEME: Logic, Language, Memory, Mechanistic Framework](https://arxiv.org/abs/2406.02592) | 提出了LOLAMEME机制框架以评估语言模型在逻辑、记忆和语言潜在结构等方面的能力，并基于该框架设计了混合架构THEX，其在特定任务上的表现优于GPT-2和Hyena。 |
| [^210] | [JADS: A Framework for Self-supervised Joint Aspect Discovery and Summarization](https://arxiv.org/abs/2405.18642) | 该论文提出自监督框架JADS，将方面发现与摘要生成整合为单一一步完成，并通过混合多文档句子及其摘要构建标注数据进行训练，性能优于传统两步基线方法。 |

# 详细

[^1]: 静默的影响：最小智能体间上下文如何塑造大语言模型行为

    Silent Influence: How Minimal Inter-Agent Context Shapes LLM Behavior

    [https://arxiv.org/abs/2612.51184](https://arxiv.org/abs/2612.51184)

    仅凭一句告知评分模型其先前收到过低评分的话，就会使其在94%的匹配任务上显著降低打分，证明极少量智能体间上下文就足以实质性地改变大语言模型的行为。

    

    语言模型越来越多地被部署为可与其他智能体交互的智能体，这引发了这样一个可能性：先前交互中的信息可能会影响其后续行为。我们研究了最少量的智能体间上下文是否足以产生这种效应。我们将评估作为一种受控的行为探针：由一个7B指令微调模型生成的回答保持不变，并由四个参数量从8B到32B不等的开放权重评分模型进行评估。在各实验条件下，我们仅改变一句话的内容，该句话说明在先前的一次交流中，现在正被评估的模型曾给评分者一个低分或高分。我们发现这种最小化的操纵产生了显著的行为变化。当被告知它之前收到过低评分时，评分者平均在94%的匹配任务上给出更低的分数；而先前的高分则产生相反方向的变化。尽管所评估的内容完全相同，s……

    arXiv:2612.51184v1 Announce Type: new  Abstract: Language models are increasingly deployed as agents that interact with other agents, raising the possibility that information from prior interactions may shape subsequent behavior. We investigate whether a minimal amount of inter-agent context is sufficient to produce such effects. We use evaluation as a controlled behavioral probe: responses generated by a 7B instruction-tuned model are held fixed and evaluated by four open-weight scorer models ranging from 8B to 32B parameters. Across conditions, we vary only a single sentence stating that, in an earlier exchange, the model now being evaluated had given the scorer either a low or high rating. We find that this minimal manipulation produces substantial behavioral shifts. When told it had previously received a low rating, the scorer assigns lower scores on 94% of matched tasks on average; high prior ratings produce shifts in the opposite direction. Despite evaluating identical content, s
    
[^2]: 理解多模态大语言模型中的状态跟踪：图推理中最终状态充分性研究

    Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning

    [https://arxiv.org/abs/2612.51117](https://arxiv.org/abs/2612.51117)

    本文提出“最终状态充分性”这一新概念，并通过匹配历史序列的对照实验，研究多模态大语言模型在图推理状态跟踪中的答案分布是否真正仅取决于最终状态而非更新顺序。

    

    状态跟踪要求模型回答关于一系列更新所产生的状态的问题。即使正确答案在不同更新顺序下的相对可能性有所差异，多模态大语言模型在相同更新的两种排列下都可能给出正确回答，而这是准确率指标所无法揭示的。我们提出了“最终状态充分性”作为状态跟踪的一项要求：一旦达到最终状态，答案分布应仅取决于该状态本身。我们还引入了一种受控测试，使用匹配的历史序列——即以相反顺序向图中添加相同的两条边，同时保持最终的图结构、问题、候选答案和输入模态固定不变。我们测量“正确答案边际”，即正确答案相对于最强竞争候选答案的对数似然优势。通过从更新顺序颠倒时该边际的变化中减去匹配对照条件下的变化——即关于某一属性的同一类型问题的相应变化……

    arXiv:2612.51117v1 Announce Type: cross  Abstract: State tracking asks a model to answer questions about the state that a sequence of updates produces. A multimodal large language model can answer such a question correctly under two orders of the same updates even when the relative likelihood of the correct answer differs between them, which accuracy does not reveal. We introduce final-state sufficiency as a requirement on state tracking: once the final state is reached, the answer distribution depends on that state alone. We also introduce a controlled test using matched histories that add the same two edges to a graph in opposite orders while keeping the final graph, question, candidate answers, and input modality fixed. We measure the correct-answer margin, the advantage in log-likelihood of the correct answer over the strongest other candidate answer. From its change when updates are reversed, we subtract that for a matched control, a question of the same type about a property the 
    
[^3]: 面向RLVR的符号对称扰动信用分配：奖励无关的中立性与无需CoT评级的冲突推理

    Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading

    [https://arxiv.org/abs/2612.51113](https://arxiv.org/abs/2612.51113)

    该论文证明零奖励无偏定理（符号对称性是条件优势中立性的充要条件），并提出符号对称冻结参考扰动信用分配方法（Premise-Lift RLVR），在无需CoT评分、额外rollout或额外权重的情况下解决了RLVR在扰动前提下的信用分配失效与负样本熵爆炸问题。

    

    基于可验证奖励的结果监督强化学习（RLVR）无需评论家模型即可提升推理能力，然而在扰动前提场景下，统一信用分配会因将提示耦合步骤与模板化内容混为一谈而失效，并引发负样本熵爆炸，而思维链（CoT）评分则存在被混淆欺骗的风险。我们做出了两项相互关联的贡献。第一，我们证明了零奖励无偏定理：在结果无关的奖励下，符号对称性是条件优势中立性的充分必要条件，并可给出优化前期期望为零的同策略梯度（异策略PPO裁剪会破坏这一性质），从而揭示了两个模型家族中高达150倍/158倍的不对称噪声KL爆炸现象。第二，我们引入了符号对称的冻结参考扰动信用分配方法（以 premise 编辑实例化为 Premise-Lift RLVR），只需对未标注编辑执行一次冻结参考前向传递（零CoT评分、零额外rollout或额外权重）。在四个4B-8B模型上的44次运行实验中……（摘要在此处截断）

    arXiv:2612.51113v1 Announce Type: cross  Abstract: Outcome-supervised reinforcement learning with verifiable rewards (RLVR) improves reasoning without critics, yet uniform credit fails under perturbed premises by conflating prompt-coupled steps with boilerplate and triggering negative-sample entropy explosion, while chain-of-thought (CoT) grading risks obfuscation. We make two intertwined contributions. First, we prove the Zero-Reward-Free-Bias Theorem: under outcome-independent rewards, sign symmetry is necessary and sufficient for conditional advantage neutrality and gives zero expected pre-optimizer on-policy gradient (off-policy PPO clipping breaks it), exposing 150x/158x asymmetric noise KL blowups across two families. Second, we introduce sign-symmetric frozen-reference perturbation credit (instantiated with premise edits as Premise-Lift RLVR) via one frozen-reference pass on an unlabelled edit (zero CoT grading, rollouts, or extra weights). Across 44 runs on four 4B-8B models, P
    
[^4]: 脚手架压缩，而非潜空间组合：可变循环Transformer上的受控GRPO Token压缩

    Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer

    [https://arxiv.org/abs/2612.51096](https://arxiv.org/abs/2612.51096)

    受控GRPO实验表明，长度惩罚强化学习对多循环Transformer的作用是压缩思维链文本这一“脚手架”，而非将推理真正迁移到隐藏循环中实现潜空间组合——压缩后的多循环模型比同样压缩的单循环模型少用30-37%的token，并在严格的token预算下保持高准确率。

    

    可变循环Transformer通过在每个token上重复循环层块L次来垂直地消耗测试时计算，而非通过更长的思维链轨迹水平地消耗。人们或许会预期，带长度惩罚的强化学习会促使多循环模型将序列推理从文本转移到隐藏循环中。我在TML-d24-varloop-research（Thinking Machines Lab的26.4B MoE模型，含12个循环核心层）上进行受控GRPO来检验这一假设，固定基础权重、提示、LoRA布局与随机种子，在程序化生成的d跳有向指针追踪任务上进行实验（d∈{2,4,6,8,12,16}）。比较无约束的L=3（R0）、预算受压的L=1（R1）和同样受压的L=3（R2）：R2在各深度下比R1少用30-37%的token（d=12时为93.9 vs. 148.5；在未见过的d=16时为129.8 vs. 185.5），同时在320-token上限下保持95.8-100%的准确率，而R0在该上限下被截断（d=12时仅12.5%，d=16时为0%）。在测试时将R2从L=3降至L=1重新评估……（原文摘要在此处被截断）

    arXiv:2612.51096v1 Announce Type: new  Abstract: Variable-loop transformers spend test-time compute vertically by repeating a recurrent layer block L times per token, rather than horizontally via longer Chain-of-Thought (CoT) traces. One might expect length-penalized reinforcement learning (RL) to push multi-loop models (L>1) to shift sequential reasoning from text into hidden loops. I test this via controlled GRPO on TML-d24-varloop-research (Thinking Machines Lab's 26.4B MoE model with 12 looped core layers), fixing base weights, prompts, LoRA layout, and seed on procedurally generated d-hop directed pointer chasing (d in {2,4,6,8,12,16}). Comparing unconstrained L=3 (R0), budget-squeezed L=1 (R1), and identically squeezed L=3 (R2), R2 uses 30-37% fewer tokens than R1 across depths (93.9 vs. 148.5 at d=12; 129.8 vs. 185.5 at unseen d=16) while holding 95.8-100% accuracy under a 320-token cap where R0 truncates (12.5% at d=12, 0% at d=16). Reducing R2 from L=3 to L=1 at test time re-e
    
[^5]: 不完美几何条件下的泛化：基于大语言模型的机器人编码智能体实证研究

    Generalization Under Imperfect Geometry: An Empirical Study of LLM-Based Robot Coding Agents

    [https://arxiv.org/abs/2612.51095](https://arxiv.org/abs/2612.51095)

    本研究通过实证发现基于GPT的机器人使用智能体对不可靠空间信息（如目标坐标缺失、系统性偏差、相机标定误差和低分辨率图像）具有较强的鲁棒性，即使几何信息不完美也能成功完成操作任务。

    

    基于代码的机器人使用智能体（RUAs）在从桌面抓取到复杂厨房任务等各种操作基准测试中已取得了很高的成功率。人类在伸手够取物体时，会通过观察自己的手来持续调整动作。相比之下，许多RUAs依赖于由深度测量和相机标定计算得出的抓取点，这使得它们在真实世界环境中容易受到传感器误差和视觉输入质量下降的影响。在本工作中，我们研究了基于GPT的RUAs在仿真操作任务中对不可靠空间信息的鲁棒性。我们发现，即使目标坐标缺失或存在系统性偏差，这些智能体仍能成功完成任务。在所有四个相机平移偏差级别上，干净条件下成功率较高的模型在有偏差情况下也取得了更高的成功率。两个Astra模型的表现均优于SOL，尤其是在最大偏移量处。在降低图像分辨率的情况下，GPT 6.2 Astra仍能保持（原文摘要在此处截断）

    arXiv:2612.51095v1 Announce Type: cross  Abstract: Code-based robot-use agents (RUAs) have achieved high success rates on manipulation benchmarks ranging from tabletop grasping to complex kitchen tasks. Humans continuously adjust their reach by observing their hands as they approach an object. In contrast, many RUAs rely on grasp points computed from depth measurements and camera calibration, making them vulnerable to sensor errors and degraded visual inputs in real-world settings. In this work, we investigate the robustness of GPT-based RUAs to unreliable spatial information in simulated manipulation tasks. We find that these agents can successfully complete tasks even when target coordinates are missing or systematically biased. Across all four levels of camera translation bias, models with higher clean success rates also achieved higher success rates under bias. Both Astra models outperformed SOL, especially at the largest offset. At reduced image resolutions, GPT 6.2 Astra retains 
    
[^6]: 调度何时有帮助？基于规则的控制器、固定周期与学习智能体在电池受限副本上的 Delta-CRDT 同步中的应用

    When Does Scheduling Help? Rules, Fixed Periods and a Learning Agent for Delta-CRDT Synchronization on Battery-Constrained Replicas

    [https://arxiv.org/abs/2612.51079](https://arxiv.org/abs/2612.51079)

    本研究比较了Delta-CRDT同步的四种时机选择策略（立即同步、固定周期、规则控制器BW-δSync与学习智能体），发现基于规则的控制器虽不减少传输字节数，但能在多数场景中将每兆字节的模拟能耗降低9-23%，不过固定周期方案在所有场景中同样具有竞争力。

    

    手机和其他依靠电池供电的设备在没有可靠网络的情况下共享数据时，不仅要决定发送什么内容，还要决定何时发送。Delta-state CRDT 减少了副本之间需要交换的数据量，但将同步时机的问题留而未决。我们比较了四种选择同步时机的方案：立即同步、按接触次数计数的固定周期、读取带宽、连接状态、电池电量、待发送数据量与紧急程度的基于规则的控制器（BW-δSync），以及部署在每台设备上并自主学习同步周期的智能体。模拟器模拟了五个共享只增长集合的副本，在五个合成场景中各运行200个随机种子；设备在电池耗尽时关机，发送方只能通过确认消息和接收到的数据来了解接收方的状态。在相同的压缩策略下，基于规则的控制器相比立即同步并未节省字节传输量。在四个场景中，不使用压缩时，它们每传输一兆字节可减少9-13%的模拟能耗，使用压缩时可减少15-23%，但在每个场景中都存在某些固定周期（方案与之相当）。

    arXiv:2612.51079v1 Announce Type: new  Abstract: Phones and other battery-powered devices that share data without a dependable network must decide when to send as well as what. Delta-state CRDTs reduce what replicas exchange but leave the timing open. We compare four ways to choose it: immediate synchronization, a fixed period that counts contacts, a rule-based controller (BW-$\delta$Sync) that reads bandwidth, connectivity, battery, pending size and urgency, and an agent on each device that learns its own period. A simulator models five replicas sharing a grow-only set in five synthetic scenarios with 200 seeds each; devices switch off at empty battery, and senders learn a receiver's state only from acknowledgements and received data. Under the same compression policy, the rules saved no bytes over immediate synchronization. In four scenarios they used 9-13% less modelled energy per delivered megabyte without compression and 15-23% less with it, but in every scenario some fixed period
    
[^7]: PersonalOSWorld：在真实计算机环境中对持久性个人智能体进行基准测试

    PersonalOSWorld: Benchmarking Persistent Personal Agents in Real Computer Environments

    [https://arxiv.org/abs/2612.51073](https://arxiv.org/abs/2612.51073)

    该论文提出PersonalOSWorld，首个在真实计算机环境中评估持久性个人智能体的可执行基准，通过46个预置一年跨应用历史的个人世界、102个多会话任务和逼真的非全知用户模拟器，填补了现有基准无法测试智能体持久记忆与真实环境交互能力的空白。

    

    AI智能体日益被期望成为持久的个人管家，而非仅解决单次任务的工具，然而现有基准要么测试无历史记录的单次会话图形界面，要么将个人生活抽象为文本和模拟API。我们提出了PersonalOSWorld，这是一个用于在真实计算机环境中评估持久性个人智能体的可执行基准测试。该基准构建于46个持久性个人世界之上（每个世界预置了约一年的跨应用演化历史，涵盖12个以上相互耦合的桌面和Web应用程序），包含102个跨越4-8个会话的多会话任务，且不设人工记忆捷径。智能体直接在真实图形界面上操作，并与一个逼真的、非全知的用户模拟器交互，该模拟器模拟了澄清追问、用户延迟响应，以及试图绕过既定家庭或财务规则的社会压力。评估同时衡量部分进展（子任务通过率）和严格的（完成标准）……

    arXiv:2612.51073v1 Announce Type: new  Abstract: AI agents are increasingly expected to act as persistent personal stewards rather than single-episode task solvers, yet existing benchmarks either test history-free single-session GUIs or abstract personal life into text and mock APIs. We introduce PersonalOSWorld, an executable benchmark for evaluating persistent personal agents in real computer environments. Built over 46 persistent personal worlds (each seeded with roughly a year of evolving cross-application history across 12+ coupled desktop and web applications), PersonalOSWorld comprises 102 multi-session tasks spanning 4-8 sessions without artificial memory shortcuts. Agents operate directly over real graphical interfaces while interacting with a realistic, non-omniscient user simulator that models clarification, delayed owner availability, and social pressure to bypass standing household or financial rules. Evaluation assesses both partial progress (Subtask Pass Rate) and strict
    
[^8]: 何时按语言合并才有帮助？多语言检索评估中的翻译副本

    When Does Merging by Language Help? Translated Copies in Multilingual Retrieval Evaluation

    [https://arxiv.org/abs/2612.51008](https://arxiv.org/abs/2612.51008)

    该研究发现，多语言检索评估中“分语言排序再合并”这一简单无参数基线的优势在很大程度上依赖于翻译集合中存在的跨语言答案副本，删除副本后其优势会消失并落后于最佳偏差修正方法，但总体上仍不逊于余弦相似度。

    

    密集型多语言检索器通常偏好与查询语言相同的文档，而对这种偏差的修正方法通常在翻译集合上进行测试——在翻译集合中，每种语言都保有答案的一个副本。我们探究在此类数据上得到的结果在多大程度上依赖于这些副本。我们的探针是一个无参数的经典基线：分别对每种语言进行排序，然后依次合并各语言的列表。在七个编码器上，这一合并方法在两个完全翻译的语料池上使 nDCG@20 超过余弦相似度，并且在 14 个案例中的 9 个中显著领先于最佳调优的修正方法；但在两个议会演讲语料池上，它比最佳修正方法落后 6 至 15 分。随后，我们从两个翻译语料池中删除翻译副本，其余一切保持不变。当只剩一个副本时，合并方法在全部 14 个案例中都落后于最佳修正方法；它相对于余弦相似度的优势在全部 14 个案例中也都缩小了，但仅在两个案例中低于余弦相似度，而我们此前预测至少会有十个。

    arXiv:2612.51008v1 Announce Type: new  Abstract: Dense multilingual retrievers often prefer documents in the language of the query, and corrections for this bias are often tested on translated collections, where every language holds a copy of the answer. We ask how much a result on such data depends on the copies. Our probe is a classic baseline without parameters: rank each language separately and merge the lists in turn. Across seven encoders, this merge improves nDCG@20 over cosine on two fully translated pools, where it is also significantly ahead of the best tuned correction in nine of 14 cases, but it loses to the best correction by 6 to 15 points on two pools of parliamentary speeches. We then delete translated copies from the two translated pools and change nothing else. With one copy left, the merge falls behind the best correction in all 14 cases. Its gain over cosine shrinks in all 14 too, but it falls below cosine in only two, where we had predicted at least ten. A softer m
    
[^9]: 预测何时有助于规划？语言智能体世界模型综述

    When Does Prediction Help Planning? A Survey of World Models for Language Agents

    [https://arxiv.org/abs/2612.51004](https://arxiv.org/abs/2612.51004)

    该综述通过对126项语言智能体世界模型研究和1431组成对比较的元分析发现，预测准确性与下游任务性能仅在75%的情况下一致，当预测差距较小时一致性更降至57%，表明预测保真度并不能可靠地指导世界模型的选择。

    

    语言智能体使用世界模型来预测动作的后果、进行规划并学习策略。然而，预测的保真度能在多大程度上可靠地指导模型选择，目前仍不明确。我们按照世界模型的构建方式、利用方式和应用领域，对126项研究进行了分类。我们考察了预测指标，并对来自41项研究的1,431组成对比较进行了探索性综合分析。在排除了恰好只有一个变体是该研究自身提出方法的配对后，我们发现：在26项研究中，预测保真度与下游性能偏好同一变体的比例，在未打平的比较中平均为75%（95%置信区间：66-84%）。当对所有符合条件的指标组合取平均时，平均一致性降至70%。对于预测差距低于十个百分点的情况，17项研究中的一致性仅为57%（95%置信区间：45-69%）。在对14项包含至少三个符合条件的变体的研究的单独分析中，选择预测得分最高的变体能够识别出最佳表……（原文摘要在此处截断）

    arXiv:2612.51004v1 Announce Type: cross  Abstract: Language agents use world models to anticipate the consequences of actions, plan, and learn policies. It remains unclear how reliably predictive fidelity guides model selection. We classify 126 studies by world model construction, utilization, and application domain. We examine prediction metrics and conduct an exploratory synthesis of 1,431 pairwise comparisons from 41 studies. After excluding pairs in which exactly one variant is the study's proposed method, we find that predictive fidelity and downstream performance favor the same variant in 75% of untied comparisons on average across 26 studies (95% CI: 66-84%). Mean concordance falls to 70% when averaged over eligible metric combinations. For prediction gaps below ten percentage points, it is 57% across 17 studies (95% CI: 45-69%). In a separate analysis of 14 studies with at least three eligible variants, selecting the variant with the best prediction score identifies the best-pe
    
[^10]: 允许加热比：可重复使用航天器再入走廊的可测量判据

    Allowable Heating Ratio: A Measurable Criterion for the Reentry Corridor of Reusable Spacecraft

    [https://arxiv.org/abs/2612.50978](https://arxiv.org/abs/2612.50978)

    本文提出“允许加热比”这一可测量判据，用一个公式综合瞬时热流限制与防热瓦的累积热历史，量化已使用防热瓦相对新瓦可承受的热流增大倍数，并以航天飞机数据验证该比值约为1.2，从而评估防热瓦老化对可重复使用航天器再入走廊收缩的影响。

    

    从轨道返回的航天器必须保持在再入走廊之内，而热与载荷的限制构成了走廊的下边界。再入走廊通常是为全新防热瓦绘制的。已经飞行过的防热瓦消耗了部分寿命，其表面可能发生变化，使得同样的来流对它的加热更强。本文定义了允许加热比，即在走廊闭合之前，已使用防热瓦上的热流相对新防热瓦热流可以超出的最大倍数。一个公式将瞬时限制与防热瓦的累积历史相结合，并且飞行中达到的比值可以通过每次飞行后的表面温度来测量。航天飞机记录的热流数据表明，机头附近已使用防热瓦的加热水平稳定在早期值的约1.2倍。如果新防热瓦的峰值温度保持在温度极限以下约80 °C，这样的增幅并不会使走廊闭合。此时防热瓦的寿命便决定了飞行次数……

    arXiv:2612.50978v1 Announce Type: new  Abstract: A spacecraft returning from orbit must stay within a reentry corridor, and limits on heating and load set its lower boundary. The corridor is usually drawn for new tiles. A tile that has flown has spent part of its life, and its surface may have changed so that the same flow heats it more. This paper defines the allowable heating ratio, the largest factor by which the heat flux on a used tile may exceed that on a new tile before the corridor closes. One formula combines the instantaneous limit with the accumulated history of the tile, and the ratio reached in flight can be measured from the surface temperature after every flight. Heat fluxes recorded on the Space Shuttle indicate that the heating of used tiles near the nose settles at about 1.2 times its early value. Such an increase does not close the corridor if the peak temperature of a new tile stays about 80 {\deg}C below the temperature limit. Tile life then decides the number of f
    
[^11]: 学习要改进什么：面向自我演化智能体的群体级差距检测

    Learning What to Improve: Group-Level Gap Detection for Self-Evolving Agents

    [https://arxiv.org/abs/2612.50973](https://arxiv.org/abs/2612.50973)

    本文提出“群体级差距检测”框架，通过从群体对话与反馈中学习可读且可修订的“差距定义”，使自我演化智能体无需依赖预先给定的奖励或评估器，即可自动发现自身需要改进之处。

    

    自我演化的智能体能够从经验中更新自身，但这样做的前提是存在一个已经指明智能体应改进什么的信号（例如奖励、测试或评估器）。当智能体服务于一个群体而非单个用户时，这类信号更难获得：揭示缺陷的证据往往分散在多个人和多段对话之中，因此任何单一的对话轮次或抱怨都无法完整呈现问题。我们研究由此产生的、从群体活动本身中发现这一改进目标的问题，并将其称为群体级差距检测。我们通过从群体活动中直接学习一个“差距定义”来应对这一挑战——即一个可读、可修订的标准，用于界定什么算作智能体可解决的缺陷：一个洞察提取器与精炼器基于对话及任何可获得的反馈对该定义进行修订，并在一个决定何时提出修订以及是否采纳修订的更新策略下运行。我们在一个受控合成语料库上对该框架进行了评估。

    arXiv:2612.50973v1 Announce Type: new  Abstract: Self-evolving agents update themselves from experience, but doing so presupposes a signal (e.g., a reward, test, or evaluator) that already states what the agent should improve. This signal is harder to obtain when an agent serves a group rather than a single user: evidence for a shortfall is often distributed across several people and conversations, so no single turn or complaint reveals it in full. We study the resulting problem of discovering this target from a group's activity itself, which we call group-level gap detection. We address it by learning a gap definition, a readable, revisable criterion for what counts as an agent-addressable shortfall, directly from group activity: an insight extractor and refiner revise the definition from conversations and any available feedback, under an update policy that decides when a revision is proposed and whether it is adopted. We evaluate the framework on a controlled synthetic corpus with go
    
[^12]: 推理验证中的决策边界与选择性风险

    Decision Boundaries and Selective Risk in Reasoning Verification

    [https://arxiv.org/abs/2612.50972](https://arxiv.org/abs/2612.50972)

    该研究从理论上证明，在推理验证器的风险-覆盖率优化中，对分数的重排序（而非阈值移动）是降低选择性风险和AURC的主导因素，在两个模型族上可解释79.5%–98.3%的AURC降低。

    

    推理验证器可能会自信地拒绝一个正确的证明，即使它将每个正确证明都排在所有有缺陷的证明之上。我们研究了在分数阈值附近延迟判定并信任两端尾部的策略。移动阈值会改变哪些判定出错，以及错误何时进入风险-覆盖率曲线。在平滑的贝叶斯交叉点处，该曲线下面积（AURC）所受的直接惩罚与位移成三次方关系。在更强的正则性条件下，只要两个尾部在加权贝叶斯误差上存在差异，重排序就会产生线性效应。在两个模型族上拟合结果验证器所观察到的AURC降低中，重排序贡献了79.5%–98.3%。与过程验证器的初步比较未发现足够大的AURC差距来判定胜负。在1,024条PRM800K轨迹上训练，使Gemma的最小步骤AUROC提升了+0.1402，Qwen提升了+0.0118。即便如此，拟合切割点仍能降低两个模型族的选择性风险。重排序贡献了大部分……

    arXiv:2612.50972v1 Announce Type: cross  Abstract: A reasoning verifier may confidently reject a correct proof even when it ranks every correct proof above every flawed one. We study policies that defer verdicts nearest a score threshold and trust both tails. Moving the threshold changes which verdicts are wrong and when errors enter the risk-coverage curve. At a smooth Bayes crossing, the direct penalty in area under this curve (AURC) is cubic in the displacement. Under stronger regularity, reordering has a linear effect whenever the two tails differ in weighted Bayes error. Reordering accounts for 79.5%--98.3% of the observed AURC reduction from fitting outcome verifiers on two model families. The initial comparison with process verifiers found no AURC gap large enough to declare a winner. Training on 1,024 PRM800K traces raises minimum-step AUROC by +0.1402 on Gemma and +0.0118 on Qwen. Even then, fitting the cut reduces selective risk in both families. Reordering accounts for most 
    
[^13]: 无声截断：超长输入抹除本地语言模型程序中的安全规则

    Cut without warning: long inputs erase safety rules in local language model programs

    [https://arxiv.org/abs/2612.50961](https://arxiv.org/abs/2612.50961)

    该论文首次系统性地揭示了 Ollama 等本地语言模型程序在输入超过上下文窗口时会无声截断系统提示词中的安全规则，导致小型模型违反安全规则的比率从 45% 飙升至 93%，构成严重的安全隐患。

    

    在本地运行语言模型的开发者通常将安全规则放在输入开头的系统提示词中。当输入长度超过上下文窗口时，一些程序会截去开头部分并照样回答。我们测试了六个本地程序如何处理超长提示词，并测量了这种截断对小型模型遵循规则的影响。在默认设置下，当单条消息过长时，Ollama 0.40.26 会无声地移除所有系统提示词规则（针对与其库下载形式相同打包方式的模型），KoboldCpp 1.127.1 也会无声地移除它们，而 llama.cpp、LM Studio、llama-cpp-python 和 vLLM 则会返回错误。在八个聊天模型（30亿至140亿参数）、十二条规则和真实文档的测试中，Ollama 的截断使规则违反率从 45% 升至 93%，上升了 48 个百分点（95% 区间为 33 至 63）。规则缺失解释了这一上升：在使用相同的保留文本并重新加入规则的情况下，模型仅在 35% 的情况下违反规则。无害的请求

    arXiv:2612.50961v1 Announce Type: cross  Abstract: Developers who run language models locally put their safety rules in the system prompt, at the start of the input. When the input is longer than the context window, some programs cut the start off and answer anyway. We test what six local programs do with an overlong prompt, and measure what the cut does to rule following in small models. With default settings, Ollama 0.40.26 silently removes every system-prompt rule when one message is too long, for models packaged like its library downloads. KoboldCpp 1.127.1 also removes them silently. llama.cpp, LM Studio, llama-cpp-python and vLLM return an error.   Across eight chat models (3 to 14 billion parameters), twelve rules and real documents, Ollama's cut raises the rate of broken rules from 45% to 93%, a rise of 48 points (95% interval 33 to 63). The missing rules explain the rise: with the same surviving text and the rules put back, models break them 35% of the time. Harmless requests 
    
[^14]: LoFaR：理解RoPE并高效地将模型扩展到远超其训练长度的范围

    LoFaR: Understanding RoPE and Extending Models Far Beyond Their Training Length Efficiently

    [https://arxiv.org/abs/2612.50938](https://arxiv.org/abs/2612.50938)

    本文通过分析RoPE各频段在不同上下文距离下的实际作用，提出LoFaR位置编码方法，无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算开销。

    

    旋转位置编码（RoPE）以跨越多个数量级的频率旋转查询和键嵌入的各个频段。在这项工作中，我们探讨RoPE中的所有频段是否总是必要的。针对每个频段和上下文距离，我们分析模型是利用它来跟踪位置或内容，还是完全不使用它。我们发现，对于远距离的token，高频和中频段可以被省略，而对于近距离的token，它们主要在注意力中提供静态的距离偏置。基于这些发现，我们提出了LoFaR（Low-Frequency Far-field RoPE，低频远场RoPE），这是一种位置编码方法，它移除了远距离token可舍弃的频段，以sink token为参考来校准注意力，并为远距离token假定一个固定距离。LoFaR无需任何训练即可扩展基于RoPE的大语言模型的上下文窗口，同时降低内存和计算开销。我们在六个具有不同训练上下文长度和架构的模型上评估了我们的方法。

    arXiv:2612.50938v1 Announce Type: new  Abstract: Rotary position embedding (RoPE) rotates bands of query and key embeddings at frequencies spanning several orders of magnitude. In this work, we ask whether all bands in RoPE are always necessary. For each band and context distance, we analyze whether a model uses it to keep track of position or content, or does not use it at all. We find that for distant tokens, high- and mid-frequency bands can be omitted, and for near tokens, they mainly provide a static distance bias in attention. Building on these findings, we propose LoFaR (Low-Frequency Far-field RoPE), a position encoding that removes the disposable bands for distant tokens, calibrates attention with the sink tokens as a reference, and assumes a fixed distance for distant tokens. LoFaR can extend the context window of RoPE-based LLMs without any training, while reducing memory and compute. We evaluate our approach on six models with different training context lengths and architec
    
[^15]: 从正则到奇异的模型迁移：冻结网络应接收哪些统计量？

    Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive?

    [https://arxiv.org/abs/2612.50934](https://arxiv.org/abs/2612.50934)

    该论文提出“正则到奇异迁移”框架，证明由源模型变异性与接收特征敏感性构造的少量汇总统计量在更新冻结网络时具有最优的最坏情况超额损失，并为单调非线性解码器情形给出实现指定预测的最小范数编辑方法。

    

    当一个统计模型在新数据上重新拟合时，它应当导出哪些少量数字，以便在不共享原始观测数据的情况下更新一个冻结的预训练网络？我们在预测空间中形式化这一问题——正则到奇异迁移（R2S），因为两个模型的参数不可直接比较。对于在共享无标签输入集合上的岭正则化线性更新，我们构造了 r 个汇总统计量，它们将源模型的变异性与接收方特征的敏感性相结合。我们证明，相对于使用全部支持点预测的更新，不存在任何连续的 r 个数字摘要能够取得更小的最坏情况超额损失。对于通过单调非线性解码器进行的更新，我们表明匹配每一个支持点预测可能使新输入上的预测无法确定，并推导出实现给定预测集合的最小范数编辑。在迁移至冻结 scGPT 特征的 RNA-蛋白质回归任务中，少于一半……（注：原文摘要至此被截断）

    arXiv:2612.50934v1 Announce Type: cross  Abstract: When a statistical model is refitted on new data, which few numbers should it export to update a frozen pretrained network without sharing raw observations? We formulate this problem, regular-to-singular transfer (R2S), in prediction space, because the parameters of the two models are not comparable. For a ridge-regularized linear update on a shared set of unlabeled inputs, we construct $r$ summary statistics that combine the variation of the source model with the sensitivity of the recipient features. We prove that no continuous $r$-number summary has a smaller worst-case excess loss relative to the update that uses every support prediction. For updates through a monotone nonlinear decoder, we show that matching every support prediction can leave predictions on new inputs undetermined, and we derive the minimum-norm edit that attains a given set of them. In RNA-protein regressions transferred into frozen scGPT features, fewer than hal
    
[^16]: 预测短预算推理准确率：网格化伪影、外推极限与读取敏感性

    Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity

    [https://arxiv.org/abs/2612.50924](https://arxiv.org/abs/2612.50924)

    该论文证明仅用四个短预算锚点即可拟合曲线以预测推理准确率，但外推能力存在极限，且读取方式（如强制作答、沙箱对自测的处理）对测得的预算增益影响巨大，甚至可使增益正负号反转。

    

    早期测量能在多大程度上预测推理准确率？我们在 MATH 和 GSM8K 上评估了来自两个 Qwen 检查点的 48,000 条原生思考输出，每个任务 500 道题、3 个随机种子。在此设置下，仅用四个短预算锚点拟合时，S形曲线在 MATH 上优于平尾曲线，而 logit 拟合在 GSM8K 上给出最低的平均误差。我们在短前缀上拟合曲线，并在相同问题的更长前缀上检验其外推效果；同时在每个 token 上限下对相同的推理轨迹重新评分。在不做干预的情况下，将 token 上限从 4096 翻倍至 8192，可使严格准确率提升 22.3 至 29.8 个百分点。在 4096 上限下，关闭未完成的内容块并提示模型作答，相比无辅助读取可额外提升 33.5 至 65.0 个百分点。在 MBPP 上，仅仅改变沙箱对自测用例的处理方式，就能在完全相同的程序上使预算增益的正负号发生反转。

    arXiv:2612.50924v1 Announce Type: cross  Abstract: How far can early measurements predict reasoning accuracy? We evaluate 48,000 native thinking outputs from two Qwen checkpoints on MATH and GSM8K, with 500 questions per task and 3 seeds. With four short anchors in this setting, sigmoids outperform flat tails on MATH and logit gives the lowest mean error on GSM8K. We fit curves on short prefixes and test them on longer prefixes of the same questions. We rescore the same traces at each token cap. Without intervention, doubling the cap from 4096 to 8192 raises strict accuracy by 22.3 to 29.8 percentage points. At 4096, closing unfinished blocks and prompting for an answer adds 33.5 to 65.0 points over unassisted readout. On MBPP, changing how a sandbox treats self-tests reverses the sign of a budget gain on identical programs.
    
[^17]: CAWSA：面向长文本大语言模型不确定性估计的鲁棒词元概率聚合学习方法

    CAWSA: Learning Robust Token-Probability Aggregation for Long-Form LLM Uncertainty

    [https://arxiv.org/abs/2612.50922](https://arxiv.org/abs/2612.50922)

    提出了 CAWSA 方法，利用隐状态学习如何将词元概率聚合为鲁棒的不确定性分数，为大语言模型长文本生成提供了兼顾分布内性能与分布外鲁棒性的不确定性量化方案。

    

    对大语言模型（LLM）长文本生成进行鲁棒的不确定性量化（UQ）仍然具有挑战性，因为不确定性信号分散在众多词元之中。聚合词元概率的无监督方法对短文本生成有效，但在更长输出上性能会下降，因为没有一种固定的聚合规则能够在不同任务和模型间均表现良好。监督式的隐状态探针在分布内（ID）表现良好，但在分布外（OOD）测试时性能迅速退化。为解决这一问题，我们提出了约束激活加权惊讶度聚合（CAWSA），这是一种折中方法：它保留词元概率作为底层的不确定性信号，同时从隐状态中学习如何将这些概率聚合为一个鲁棒的不确定性分数。我们还引入了 ProbeDriftLong 作为综合评估框架，用于测试 CAWSA 的性能与鲁棒性，包括在具有挑战性的 OOD 设置下衡量其在问答、摘要等任务间的泛化能力。

    arXiv:2612.50922v1 Announce Type: new  Abstract: Robust uncertainty quantification (UQ) for long-form LLM generations remains challenging, as uncertainty signals are spread across many tokens. Unsupervised methods aggregating token probabilities are effective for short-form generations, but degrade on longer outputs, where no fixed aggregation rule works well across tasks and models. Supervised hidden-state probes perform well in-distribution (ID), but degrade quickly when tested out-of-distribution (OOD). To address this, we propose Constrained Activation-Weighted Surprisal Aggregation (CAWSA), an intermediate approach that retains token probabilities as the underlying uncertainty signal, but learns from hidden states how to aggregate them into a robust uncertainty score. We introduce ProbeDriftLong as a comprehensive evaluation framework to test the performance and robustness of CAWSA, including under challenging OOD settings that measure generalisation across question answering, sum
    
[^18]: 面向Transformer认证的锥规划

    Conic Programming for Transformer Certification

    [https://arxiv.org/abs/2612.50919](https://arxiv.org/abs/2612.50919)

    本文为任意深度Transformer的锥证书建立了精度理论，证明对整个网络的一次矩松弛（结合指数锥处理softmax的半定规划）的间隙在任意深度下对扰动半径均为二阶，从而能区分模型脆弱与验证器宽松。

    

    当从Transformer输出中读取的某个量在其输入的所有可容许扰动下都被证明是有界的，该Transformer即被视为已认证。现有的Transformer验证器逐算子地传播界值，并且无法说明所得界与最坏情况之间的差距有多大。因此，一次失败的认证无法区分究竟是模型本身脆弱，还是验证器过于宽松。本文为任意深度的Transformer（表示为由softmax、二次关系和归一化关系构成的网络）的锥证书建立了一套精度理论。我们证明：对整个网络进行一次矩松弛（即一个用指数锥处理softmax的半定规划），其在任意深度下对扰动半径的间隙都是二阶的。该间隙常数是由伴随灵敏度加权的局部缺陷之和，且等于半定规划在标称点处的取值，该取值对于每种区间方……

    arXiv:2612.50919v1 Announce Type: cross  Abstract: A transformer is certified when a quantity read from its output is provably bounded over all admissible perturbations of its inputs. Existing verifiers for transformers propagate bounds operation by operation and do not say how far the resulting bound on this quantity lies from the worst case. A failed certificate, therefore, cannot distinguish a fragile model from a loose verifier. This paper develops an accuracy theory for conic certificates of transformers of any depth, written as networks of softmax, quadratic and normalization relations. We prove that one moment relaxation of the whole network, a semidefinite program with exponential cones for the softmax, has a gap of second order in the perturbation radius through any depth. The constant of this gap is a sum of local defects weighted by adjoint sensitivities, and it equals the value of a semidefinite program at the nominal point, a value that is the same for every interval metho
    
[^19]: RAGossip：通过目标事实恢复推断RAG中的文档成员关系

    RAGossip: Inferring Document Membership in RAG through Target Fact Recovery

    [https://arxiv.org/abs/2612.50902](https://arxiv.org/abs/2612.50902)

    该论文提出了针对RAG系统的黑盒成员推断攻击RAGossip，通过预先指定目标事实并测量回复中的事实覆盖率与词汇重叠度来判断某文档是否被系统索引，每篇文档仅需两次查询即可达到0.9801的ROC-AUC。

    

    检索增强生成服务可能会泄露一个组织索引了哪些文档。即使这些文档本身是公开可获取的，它们被收录这一事实也可能暴露未公开的研究兴趣或商业计划。当多个来源支持同一结论时，推断某个特定文档是否为系统成员仍然具有挑战性。我们提出了RAGossip，一种使用自然语言问题的黑盒成员推断攻击方法。在查询之前，攻击者预先指定完整答案应当包含的事实。RAGossip随后测量每次回复中恢复出的目标事实的比例，并将事实覆盖率与去除问题中已提供词汇后的词汇重叠度相结合。在一个固定的包含2,304篇文档的集合上，RAGossip在每篇文档仅需两次查询的情况下实现了0.9801的宏平均ROC-AUC，并且在相同查询预算下，在全部三个语料库上的表现均优于其他基于问题的方法。将查询预算增加到五……

    arXiv:2612.50902v1 Announce Type: cross  Abstract: A retrieval-augmented generation (RAG) service can reveal which documents an organization has indexed. Even when these documents are publicly available, their inclusion may expose undisclosed research interests or business plans. Inferring the membership of a particular document remains challenging when several sources support the same conclusion. We present RAGossip, a black-box membership inference attack that uses natural-language questions. Before querying, the adversary specifies the facts a complete answer should contain. RAGossip then measures the fraction of these target facts recovered in each response. It combines fact coverage with lexical overlap after removing terms supplied in the question. On a fixed set of 2,304 documents, RAGossip achieves a macro-average ROC-AUC of 0.9801 with two queries per document and outperforms the other question-based methods at the same budget on all three corpora. Increasing the budget to fiv
    
[^20]: 等待还是不等待：及时回复对交互式智能体何时重要

    To Wait or Not to Wait: When Timely Replies Matter for Interactive Agents

    [https://arxiv.org/abs/2612.50894](https://arxiv.org/abs/2612.50894)

    该论文形式化了交互式LLM智能体中“等待还是延迟回复”的决策边界，提出回复不变性、用户修复和评分粒度三个门控因素刻画等待的效用，并证明精确反事实剪枝可在零决策变化下削减过半的等待。

    

    当LLM智能体执行多步骤任务时，人类监督转向高层意图与中途纠正，使得何时等待反馈成为一个核心决策。总是等待会增加延迟，而过早提交则面临出错风险；但早期提交只是延迟回复而非丢弃回复。我们形式化了这一“等待与延迟”的边界，并在停止博弈（GuessWhat?!）、三个对话语料库配合五个LLM、以及闭环ConvLab-2仿真中系统审查了等待何时有回报。三个门控因素塑造了等待的效用：回复不变性和用户修复决定了额外的等待是否能增加价值，而评分粒度则决定了集中化策略的排名与增益放大。在回复不变性条件下，精确反事实剪枝在零决策变化的情况下为Qwen3-4B削减了51.4%的等待（GRU为41.9%）。在CrossWOZ数据集上，在槽位精确评分下，集中等待策略在微调LLM上以11.6-15.7分的优势超越了可部署的选择器，但结果会逆转……（原文摘要在此截断）

    arXiv:2612.50894v1 Announce Type: cross  Abstract: As LLM agents execute multi-step tasks, human oversight shifts to high-level intent and mid-course correction, making when to wait for feedback a central decision. Always waiting adds latency, whereas committing early risks errors; yet early commitment only delays a reply rather than discarding it. We formalize this Wait-vs.-Delay boundary and audit when waiting pays off across stopping games (GuessWhat?!), three dialogue corpora with five LLMs, and closed-loop ConvLab-2 simulation. Three gates shape wait utility: reply invariance and user repair determine whether extra waiting adds value, whereas scoring granularity sets concentration rankings and gain amplification. Under reply invariance, exact counterfactual pruning cuts 51.4% of waits for Qwen3-4B (41.9% for a GRU) with zero decision changes. On CrossWOZ, concentrating waits beats deployable selectors by 11.6-15.7 points for fine-tuned LLMs under slot-exact scoring, yet reverses t
    
[^21]: 提及并非请求：为JARVIS桌面助手添加动作门控

    Mentioned Is Not Requested: An Action Gate for the JARVIS Desktop Assistant

    [https://arxiv.org/abs/2612.50885](https://arxiv.org/abs/2612.50885)

    该论文为JARVIS桌面助手引入“动作门控”机制，用于区分用户仅提及某功能与真正请求执行操作，防止助手在无人请求时误执行锁屏、关机等敏感操作。

    

    用户对电脑说：“锁屏，等等，不，别锁”，但它还是锁上了；另一个人问“我如何打开蓝牙？”，助手没有解释，而是直接打开了蓝牙。在这两个例子中，助手都正确识别了所谈论的功能，却没有意识到用户并没有请求执行操作。随着助手从回答问题转向控制计算机，这种小小的误解可能导致关闭文档、发送消息甚至关机。JARVIS是一个开源的Windows助手，它清楚地展示了这种情况多么容易发生：它在自身项目的基准测试中没有任何错误，但在新的消息上，它对15.2%的无需任何操作的消息执行了操作。用大语言模型（LLM）替换其手写规则可以提升理解能力，但能否保持谨慎则取决于所用模型：在三个LLM上，第二组未见数据中仍有2.8%至25.4%的此类消息触发了操作。本文为JARVIS添加了一个动作门控……（摘要在此处截断）

    arXiv:2612.50885v1 Announce Type: new  Abstract: A user tells a computer, "Lock the screen, wait, no don't", and it locks anyway. Another asks, "How do I turn on Bluetooth?", and instead of explaining, the assistant switches Bluetooth on. In both cases the assistant understood which feature was being talked about. What it missed is that nobody was asking for it. As assistants move from answering questions to controlling computers, this small misunderstanding can close a document, send a message or shut down a machine. JARVIS, an open-source Windows assistant, shows how easily this happens. It makes no mistakes on its own project's benchmark, yet on new messages it acted on 15.2% of those that called for no action. Replacing its hand-written rules with a large language model (LLM) improves understanding, but caution then depends on the model: across three LLMs, between 2.8% and 25.4% of such messages in a second, unseen set still triggered an action. This paper adds an action gate to JA
    
[^22]: 用于密集视频字幕生成的多轮层级策略与共识蒸馏

    Multi-Turn Hierarchical Policies with Consensus Distillation for Dense Video Captioning

    [https://arxiv.org/abs/2612.50856](https://arxiv.org/abs/2612.50856)

    该论文提出HiCoD，一种由规划器与执行器组成的多轮层级强化学习框架，并通过跨层级共识蒸馏选择应进入计划的步骤，在YouCook2和ViTT上实现了密集视频字幕生成与定位性能的提升。

    

    密集视频字幕生成需要决定描述哪些事件、事件何时发生以及如何描述它们，而序列级别的奖励对于应该强化哪些决策几乎没有提供指导。我们提出HiCoD，一种层级结构，其中规划器将每一步指定为语言子目标，执行器负责对该子目标进行定位和描述。为了训练这两种策略，我们开发了一种多轮层级强化学习算法，该算法估计每个子目标、时间区间和字幕如何改变预期的最终得分。即使是高得分的一次执行也可能遗漏其他执行所捕捉到的步骤。为此，我们提出跨层级共识蒸馏，利用执行器在各次执行中预测之间的一致性来指导哪些步骤进入计划。由此产生的子目标序列和带时间戳的字幕用于训练两种策略。在YouCook2和ViTT数据集上，HiCoD使用两种骨干网络在字幕生成和定位任务上超越了现有方法。

    arXiv:2612.50856v1 Announce Type: cross  Abstract: Dense video captioning requires deciding which events to describe, when they occur, and how to describe them. A sequence-level reward gives little guidance on which decisions to reinforce. We present HiCoD, a hierarchy in which a planner specifies each step as a language subgoal and an executor locates and describes it. To train both policies, we develop a multi-turn hierarchical reinforcement learning algorithm that estimates how each subgoal, interval, and caption changes the expected final score. Even a high-scoring rollout can miss steps that others capture. We propose cross-level consensus distillation, in which agreement among the executor's predictions across rollouts guides which steps enter the plan. The resulting sequence of subgoals and timestamped captions trains both policies. On YouCook2 and ViTT, HiCoD surpasses existing methods in captioning and localization with two backbones.
    
[^23]: 从符号到步长：审计教师引导策略更新的三个层级

    From Signs to Steps: Three Levels of Auditing Teacher-Guided Policy Updates

    [https://arxiv.org/abs/2612.50821](https://arxiv.org/abs/2612.50821)

    该论文提出了从符号一致性、超出零梯度步的损失增量到完整步效果的三个层级审计框架，揭示教师对单个回复的评分会大幅低估组级策略更新错误，且更严格的门控虽降低符号错误却会推高原生选择损失。

    

    教师可以在对其组内某一回复正确评分的同时，在该组的其他位置给出错误的中心化更新方向。我们审计了三个层级：中心化符号与已验证答案的一致性、输入梯度在零梯度优化器步之外增加的损失，以及完整步相对于其起始检查点的效果。在 Level 3-5 的 MATH 数据集上，仅评估单个回复会低估组级错误：Qwen 低估 9.2 个百分点，Llama 低估 6.6 个百分点（分别基于 57 和 53 个符合条件的组）。在 RACE 和 CommonsenseQA 上的三个随机种子实验中，更严格的门控降低了 Qwen 的符号错误，同时使原生选择损失分别上升 0.378 和 0.800 nats。在独立问题上缩放 logits 可将这两个差距都缩小到约 0.03 nats。在相同的 RACE 训练问题上，两个模型家族的原生损失对比发生了反转。在来自十二个 FP32 优化器历史、以训练学习率产生的 93 个活跃提议中，将完整步与零梯度步进行比较，并将其与……（原文摘要至此截断）

    arXiv:2612.50821v1 Announce Type: new  Abstract: A teacher can score one response correctly while assigning a wrong centered update direction elsewhere in its group. We audit the agreement of centered signs with verified answers, the loss added by the incoming gradient beyond a zero-gradient optimizer step, and the full step's effect relative to its starting checkpoint. On Level 3-5 MATH, a single response understates group error by 9.2 percentage points for Qwen and 6.6 for Llama, conditional on 57 and 53 eligible groups. Across three seeds on RACE and CommonsenseQA, stricter gating lowers Qwen's sign errors while raising native choice loss by 0.378 and 0.800 nats. Scaling logits on independent questions reduces both gaps to about 0.03 nats. On identical RACE training questions, the native loss contrast reverses in both families. Among 93 active proposals from twelve FP32 optimizer histories at the training rate, comparing the full step with the zero-gradient step and comparing it wit
    
[^24]: LoopDive：循环Transformer中推测解码的跨深度耦合方法

    LoopDive: Cross-Depth Coupling for Speculative Decoding in Looped Transformers

    [https://arxiv.org/abs/2612.50820](https://arxiv.org/abs/2612.50820)

    LoopDive提出了一种针对循环语言模型的推测解码方法，其核心洞察是“边界难以预测但易于保留”——通过在验证阶段中途预览并保留采样边界，在保持精确自回归采样的同时最大化连续验证中的一致性，从而提升推测解码效率。

    

    循环语言模型在深度方向上复用相同的层，这使得推测解码器可以在验证一个块的同时起草下一个块。提前开始需要预测验证器将接受多少个提案以及它下一步将输出哪个token。错误地猜测这个边界会浪费草稿，而等待则会减少准备草稿的时间。我们提出了LoopDive，一种建立在如下观察之上的推测解码器：边界虽然难以预测，却易于保留。即使其概率随深度几乎不变，许多边界仍可能是合理的。LoopDive在验证阶段的中途预览边界，并在剩余的调用中进行起草。在采样过程中，只要被采样边界的概率超过一个保留的统一高度，它就会保持该边界，从而在连续检查之间最大化不间断的一致性，同时保持精确的自回归采样。在Huginn上使用相同的起草器权重和运行时间，几何……

    arXiv:2612.50820v1 Announce Type: new  Abstract: Looped language models reuse the same layers across depth, allowing a speculative decoder to verify one block while drafting the next. Starting early requires anticipating how many proposals the verifier will accept and which token it will emit next. Guessing this boundary incorrectly wastes the draft, while waiting leaves less time to prepare it. We introduce LoopDive, a speculative decoder built on the observation that a boundary can be hard to predict yet easy to preserve. Many boundaries may be plausible even when their probabilities barely change with depth. LoopDive previews the boundary midway through a verification stage and drafts in the remaining calls. During sampling, it keeps the sampled boundary whenever its probability exceeds a retained uniform height, maximizing uninterrupted agreement across consecutive checks while preserving exact autoregressive sampling. With identical drafter weights and runtime on Huginn, geometric
    
[^25]: 循环内图推理在两种模型规模下将图谱保真度与语言模型规模解耦

    Graph-in-the-loop inference decouples graph fidelity from language-model scale at two model sizes

    [https://arxiv.org/abs/2612.50801](https://arxiv.org/abs/2612.50801)

    循环内图推理通过知识图谱边约束候选答案并引入空集弃权机制，使120亿参数的模型即可完全消除无图谱依据的临床结果预测，性能超过310亿参数的传统语言模型和检索增强生成方法。

    

    用于估计临床风险的语言模型可能会给出证据不支持的结果。我们评估了“循环内图”方法：由与患者记录相符的知识图谱边来定义候选答案，候选集为空时触发弃权，并由代码自动附加所选边的引用。在一个环境暴露风险的合成基准上，循环内图方法在120亿和310亿参数规模下，200名暴露患者中均未产生任何图谱不支持的结果；相比之下，检索增强生成为15-17%，单独模型为32-36%。在120亿参数下，循环内图方法在接地答案产出率和top-1结果恢复率上均超过了每个310亿参数的语言模型对照。在探索性分析中，根据患者记录对检索到的文本段落进行过滤同样可以消除图谱不支持的结果。确定性图谱查询具有更高的top-3结果恢复率，而损坏的证据会误导所有系统。

    arXiv:2612.50801v1 Announce Type: new  Abstract: Language models that estimate clinical risk can name outcomes that evidence does not support. We evaluated graph-in-the-loop, in which knowledge-graph edges compatible with a patient's record define the candidate answers, an empty set triggers abstention, and code attaches the citations of the selected edge. On a synthetic benchmark of environmental exposure risk, graph-in-the-loop produced no graph-unsupported outcomes among 200 exposed patients at 12 and 31 billion parameters, against 15-17% for retrieval-augmented generation and 32-36% for the model alone. At 12 billion parameters, graph-in-the-loop exceeded each 31-billion-parameter language-model comparator in grounded-answer yield and top-1 outcome recovery. In an exploratory analysis, filtering retrieved passages by the patient's record also removed graph-unsupported outcomes. A deterministic graph lookup had higher top-3 outcome recovery, and corrupted evidence misled every syste
    
[^26]: StreamAffect：在语言模型书写时读取情感

    StreamAffect: Reading Emotion from a Language Model While It Writes

    [https://arxiv.org/abs/2612.50764](https://arxiv.org/abs/2612.50764)

    该论文提出流式表达情感分析任务并构建 StreamAffect-1000 数据集，同时设计了约 800 万参数的轻量因果读取器 DH-MCR，能够从冻结大语言模型的隐状态中实时追踪逐词元的情感轨迹，性能显著超越需重读前缀的编码器方法。

    

    情感在一条回复中流动变化。说话者可能以懊悔开头，半句之后露出笑意，最后以关怀收尾，而情感分析通常只给完成的文本贴上一个标签。我们研究流式表达情感分析：在每生成一个词元后，识别措辞所传达的情感，并给出其效价、唤醒度和强度。我们标注了 StreamAffect-1000 数据集，包含 1,000 条以中文为主的回复，共 3,088 个字符对齐的情感片段。其中 76.8% 的回复至少出现两类情感，即使为每条回复选取最佳的单标签，仍有 31% 的字符被错误标注。为了追踪这种情感流动，我们直接读取语言模型本身。DH-MCR 是一个约 800 万参数的因果读取器，能将冻结模型的隐状态转化为情感轨迹以及对完整回复的判断。在 Qwen3.8-27B 上，它达到 53.34 的字符对齐 macro-F1，比最强的需要重读每个前缀的编码器高出 6.40 个百分点（95% 置信区间 [4.33, 8.38]）。它在完整回复上的领先优势同样成立。

    arXiv:2612.50764v1 Announce Type: new  Abstract: Emotion moves within a reply. A speaker can open in regret, smile a clause later, and close with care, yet emotion analysis usually gives the finished text one label. We study streaming expressed-emotion analysis: after every token, name the emotion the wording conveys, with its valence, arousal, and intensity. We annotate StreamAffect-1000, 1,000 Chinese-dominant replies with 3,088 character-aligned emotion spans. At least two categories appear in 76.8% of replies, and even the best single label per reply is wrong for 31% of characters. To follow this movement, we read the language model itself. DH-MCR, a causal readout with about 8M parameters, turns the hidden states of a frozen model into an emotion trajectory and a judgment of the finished reply. On Qwen3.8-27B it reaches 53.34 character-aligned macro-F1, 6.40 points above the strongest encoder that re-reads every prefix (95% CI [4.33, 8.38]). Its lead on finished replies also holds
    
[^27]: 编码并非控制：混合大语言模型从其循环状态中读取哪些系统提示规则？

    Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?

    [https://arxiv.org/abs/2612.50760](https://arxiv.org/abs/2612.50760)

    本文提出因子化位置对齐缓存手术方法，首次系统区分了混合大语言模型读取系统提示规则的四种模式（循环主导、KV主导、协作、冗余），并揭示了不同模型间读取机制的显著差异。

    

    混合语言模型仅在少数注意力层中保留KV缓存，并将其余上下文压缩到固定大小的循环状态中，这使得人们倾向于从注意力缓存中驱逐旧token（包括系统提示），转而依赖循环状态。我们研究混合模型实际从该状态中读取了哪些系统提示规则。在提示之间交换状态本身无法判断该状态是充分的、仅仅是必要的，还是只有与注意力结合才发挥作用。我们提出了一种因子化的位置对齐缓存手术方法：循环状态和注意力KV分别来自包含目标规则、中性规则或相反规则的上下文，并通过交互对比区分出四种模式（循环主导、KV主导、协作、冗余）。在来自四家开发商的七个混合模型上的实验表明，语言规则在Qwen3.5-4B和9B中呈循环主导，在Qwen3.5-2B、OLMo-Hybrid和Nemotron中呈协作模式，在Granite中呈KV主导。

    arXiv:2612.50760v1 Announce Type: new  Abstract: Hybrid language models keep a KV cache in only a few attention layers and summarise the rest of the context in a fixed-size recurrent state, which makes it tempting to evict old tokens, including the system prompt, from the attention cache and rely on the state. We ask which system-prompt rules a hybrid actually reads from that state. Swapping states between prompts cannot by itself tell whether the state is sufficient, merely necessary, or useful only together with attention. We introduce a factorial form of position-aligned cache surgery: the state and the attention KV each come from a context with the target rule, a neutral rule, or a contrary rule, and an interaction contrast separates four regimes (recurrent-dominant, KV-dominant, cooperative, redundant). Across seven hybrids from four developers, language rules are recurrent-dominant in Qwen3.5-4B and 9B, cooperative at 2B, in OLMo-Hybrid and in Nemotron, and KV-dominant in Granite
    
[^28]: FIRMAS：一种基于证据的多智能体评审系统，用于量化基本面股票配置

    FIRMAS: An Evidence-Grounded Multi-Agent Review System for Quantamental Equity Allocation

    [https://arxiv.org/abs/2612.50755](https://arxiv.org/abs/2612.50755)

    FIRMAS是一个由14个LLM智能体组成的投资评审多智能体系统，通过将每条论断与检索证据关联、设置证据护栏并采用确定性规则将委员会结论转化为组合权重，实现了可追溯的量化基本面股票配置，并在2025年欧洲大盘股52周回测中跑赢动量策略。

    

    大语言模型（LLM）智能体可以大规模撰写投资评论，但其报告中的论断缺乏与证据的可靠关联。我们提出了FIRMAS，一个金融投资评审多智能体系统。该系统包含14个LLM智能体，从投资分析师到投资委员会，撰写结合量化模型与基本面分析的“量化基本面”股票评论。每个论断都与检索到的证据相链接。两个证据护栏分别检查分析师笔记以及由笔记合成的报告，并标记包含无支持或被反驳论断的文档。无支持论断的比例从笔记中的2.1%上升到报告中的10.6%，表明在合成过程中存在放大效应。一个确定性规则将每个委员会简报转化为投资组合权重，因此每个权重都可追溯至论断和证据。在2025年对15只欧洲大盘股进行的52周回测中，FIRMAS改进了动量选股，且该投资组合在交易成本后优于动量策略（MOM）。

    arXiv:2612.50755v1 Announce Type: new  Abstract: Large Language Model (LLM) agents can write investment reviews at scale, but claims in their reports lack reliable links to evidence. We introduce FIRMAS, a Financial Investment Review Multi-Agent System. Its 14 LLM agents, from investment analysts to an investment committee, write quantamental stock reviews that combine quantitative models with fundamental analysis. Each claim is linked to retrieved evidence. Two evidence guardrails check analyst notes and the reports synthesized from them. They flag documents with unsupported or contradicted claims. The unsupported share rises from 2.1\% of notes to 10.6\% of reports, suggesting amplification during synthesis. A deterministic rule turns each committee brief into portfolio weights, so every weight remains traceable to claims and evidence. In a 52-week 2025 backtest of 15 European large-cap stocks, FIRMAS improves momentum selection, and the portfolio outperforms momentum (MOM) after tra
    
[^29]: 通用字母表：大语言模型的多语言解决方案

    The Universal Alphabet: LLMs' Solution to Multilinguality

    [https://arxiv.org/abs/2612.50743](https://arxiv.org/abs/2612.50743)

    研究发现大语言模型并不会将不同书写系统中的对应字母视为相同的表征——跨书写系统的字母表征共享率（5%）远低于同一书写系统内部（43%），表明LLM的多语言能力并非建立在共享的“通用字母表”式底层字母表征之上。

    

    大语言模型（LLMs）随着规模的增长，已经在多种语言上表现出色。目前最优秀的大语言模型在广泛的多语言基准测试中表现优异，但我们尚不清楚它们是如何应对这些结构和书写方式各异的语言的。已有研究发现，早在预训练早期就存在跨语言的表征共享，同时也存在一些语言特定的表征，并且随着预训练的进行，一个共享表征空间被逐步发展和扩展。在本工作中，我们通过考察书写的最小单位——字母，来探究表征共享的程度：通过将“apple”输入中“a”的状态替换为“b”或西里尔字母Be的状态，测试大语言模型是否以相同的方式处理不同书写系统中相对应的字母。我们发现这种情况很少发生（在OLMo 3 7B的第5k步时，同一书写系统内的匹配率为43%，而跨书写系统仅为5%）……

    arXiv:2612.50743v1 Announce Type: new  Abstract: Large Language Models (LLMs) have, as they have grown larger, come to perform well across many languages. The best current LLMs perform very well on a wide variety of multilingual benchmarks, but we do not know how they manage to cope with these varied languages, with all their varied structures and ways of writing. Some sharing of representations across languages has been found, even early in pretraining, along with some language-specific representations, and a shared space is developed and expanded as pretraining continues. In this work we investigate how much is shared by looking at the smallest unit of writing, the letter, and testing (by replacing the "a" state in an "apple" input with that of a "b", or of the Cyrillic letter Be) whether LLMs treat a letter in one script the same way as the corresponding letter in another script. We find this does not happen much (43% within a script vs. 5% across scripts at step 5k in OLMo 3 7B) to
    
[^30]: PURGE：通过功能令牌加权的联合重建实现极端MoE剪枝

    PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting

    [https://arxiv.org/abs/2612.50731](https://arxiv.org/abs/2612.50731)

    PURGE是一种考虑原生重新路由与门控归一化的重建驱动式MoE专家剪枝方法，通过功能令牌加权平衡推理与回答令牌的重建，实现极端剪枝下模型性能的高保持。

    

    领先的语言模型越来越多地采用稀疏混合专家架构，这可能将系统瓶颈从计算转移到内存，而专家剪枝可以缓解该问题，但可能以牺牲精度或泛化能力为代价。我们提出PURGE，一种由重建驱动的联合专家选择方法，该方法考虑了原生的令牌重新路由和门控重新归一化机制。对于每一层，PURGE求解流式二次代理目标的凸松弛问题，该代理对于单个和成对删除是精确的，且每个令牌仅需两次额外的专家评估，随后在原生重新路由机制下通过贪心交换来细化选择结果。重建目标支持功能令牌加权，使每个令牌的贡献可以取决于其在响应中扮演的角色。基于实证观察，我们利用这一灵活性来平衡推理令牌与回答令牌之间的重建效果，并着重强调推理转换位置。

    arXiv:2612.50731v1 Announce Type: cross  Abstract: Leading language models increasingly use sparse mixture-of-experts (MoE) architectures, which can shift the bottleneck from computation to memory, and expert pruning can relieve it at a potential cost to accuracy or generalization. We introduce PURGE, a reconstruction-driven method for joint expert selection that accounts for native rerouting and gate renormalization. For each layer, PURGE solves a convex relaxation of a streaming quadratic surrogate that is exact for single and paired deletions and needs only two additional expert evaluations per token, then refines the selection with greedy swaps under native rerouting. The reconstruction objective supports functional token weighting, allowing each token's contribution to depend on its role in the response. Guided by our empirical observations, we exploit this flexibility to balance reconstruction across reasoning and answer tokens and to emphasize reasoning-transition positions. Und
    
[^31]: 在Mamba和Transformer中预测上下文编辑后的答案变化

    Predicting Answer Changes after Context Edits in Mamba and Transformer

    [https://arxiv.org/abs/2612.50727](https://arxiv.org/abs/2612.50727)

    该研究提出利用提示中竞争答案间的分数差距（边际）及其导数两个信号，预测上下文编辑何时会改变Mamba与Transformer语言模型的答案，使时间有限的审计者能优先测试最可能导致错误答案的编辑与问题。

    

    上下文编辑何时会改变语言模型的答案？时间有限的审计者应该优先测试哪些编辑？我们在Mamba模型和Transformer上研究这两个问题，利用来自原始提示的两个信号：边际，即竞争答案之间的分数差距；以及它的导数，用于估计编辑会如何移动这一差距。在新事实替换任务上，在两个Mamba-1检查点处，导数在216个结果中分别正确预测了195个和190个，而当它不考虑竞争答案时仅正确预测147个和167个。在LAMBADA上，仅使用边际（无需计算梯度）在所有四个模型上都比均匀选择找到更多被改变的答案。对问题进行排序和对编辑进行排序的表现有所不同。在ARC-Challenge上，至少有一个编辑使Qwen2.5-7B在47个问题上的正确答案变错。按预测风险对问题排序时，这47个问题中有31个被排在前100位，而随机排序平均只能找到12.12个。对编辑进行排序通常能在……

    arXiv:2612.50727v1 Announce Type: new  Abstract: When will a context edit change a language model's answer, and which edits should an auditor with limited time test first? We study both questions on Mamba models and Transformers, using two signals from the original prompt: the margin, or score gap between competing answers, and its derivative, which estimates how an edit moves that gap. On new fact swaps, the derivative calls 195 and 190 of 216 outcomes correctly at two Mamba-1 checkpoints, against 147 and 167 when it leaves out the competing answer. On LAMBADA the margin alone, which needs no gradient, finds more changed answers than uniform selection on all four models. Ordering questions and ordering edits behave differently. On ARC-Challenge, at least one edit makes Qwen2.5-7B's correct answer wrong on 47 questions. Ordering questions by predicted risk places 31 of them in the first 100, against 12.12 on average in random order. Ordering the edits often finds more failures at the f
    
[^32]: 哪些研究想法得到了检验？来自98份NLP研究提案与43份项目报告的证据

    Which Research Ideas Get Tested? Evidence from 98 NLP Proposals and 43 Project Reports

    [https://arxiv.org/abs/2612.50722](https://arxiv.org/abs/2612.50722)

    对98份NLP研究提案的再分析表明，后续项目报告仅直接检验了约43.7%的研究路径，且被多份提案支持的研究方向更容易获得实际检验。

    

    当研究人员执行由人类撰写或由大语言模型生成的研究提案时，有多少不同的研究方向会得到检验？我们对一项公开NLP研究中的98份提案和43份后续报告进行了再分析。按干预措施和目标结果对提案进行分组，共得到71条研究路径。这些报告涵盖了37条路径，并直接检验了其中31条（43.7%）。在每份报告仅对应一条焦点路径的规则下，仅凭报告数量就至少有28条路径未被覆盖；重复覆盖又涉及六条，且六条已被涉及的路径并未得到直接检验。拥有多份提案的路径比单一提案的路径更常被检验。一项固定各来源直接检验数量的精确对比显示，在均匀抽样下期望覆盖30.70条路径，与观察到的31条十分接近。若允许每个存在争议的路径和检验标签取两次AI辅助编码中记录的任一值，覆盖率范围为34.7%到48.5%。

    arXiv:2612.50722v1 Announce Type: new  Abstract: How many distinct research directions are tested when researchers carry out proposals written by humans or generated by large language models? We reanalyze 98 proposals and 43 follow-up reports from a public NLP study. Grouping proposals by intervention and target outcome yields 71 research routes. The reports represent 37 routes and directly test 31 (43.7%). Under a rule assigning one focal route to each report, the report count alone leaves at least 28 routes uncovered. Repeated coverage accounts for six more, and six represented routes have no direct test. Routes with multiple proposals are tested more often than singletons. An exact comparison that holds the number of direct tests from each source fixed gives 30.70 routes in expectation under uniform sampling, close to the observed 31. Allowing every disputed route and test label to take either value recorded in two AI-assisted coding passes gives a coverage range of 34.7% to 48.5%. 
    
[^33]: 超越第一步的分数中心化

    Score Centering Beyond The First Step

    [https://arxiv.org/abs/2612.50712](https://arxiv.org/abs/2612.50712)

    该论文将分数中心化重新表述为最小二乘回归问题并进行多步优化以纳入二阶信息，在相同rollout预算下相比GRPO和单步分数中心化显著提升了数学推理的峰值与平均准确率。

    

    我们将分数中心化（Score Centering, SC）恢复为词元级目标函数在无正则化极限下的梯度，该目标函数（1）可使用任意固定的采样器，（2）无需重要性采样，（3）与经典的KL正则化奖励目标共享最大值点。随后，我们将该目标重新表述为一个最小二乘回归问题，并在同一批次数据上进行多步优化。第一步恢复KL正则化的分数中心化，而后续步骤则引入了一阶代理所忽略的二阶信息。在INTELLECT-2 Math上经过800次更新，在相同的rollout预算下，我们的多步回归方法相比最优GRPO结果将峰值准确率和平均准确率分别提升了4.30和5.46个百分点，相比单步分数中心化分别提升了2.05和5.25个百分点。

    arXiv:2612.50712v1 Announce Type: cross  Abstract: We recover Score Centering (SC) as gradient of the unregularized limit of a token-level objective, which (1) uses arbitrary fixed sampler, (2) requires no importance sampling, and (3) shares maximizer with the classical KL-regularized reward objective. Then we reformulate our objective as a least-squares regression problem and perform multi-steps optimization on the same batch. The first step recovers KL-regularized SC, while subsequent steps incorporate second-order information that are omitted by the first-order surrogate.   Over 800 updates on INTELLECT-2 Math, our multi-step regression method improves peak and mean accuracy by 4.30 and 5.46 percentage points over the best GRPO results, and by 2.05 and 5.25 percentage points over single-step Score Centering, respectively, at the same rollout budget.
    
[^34]: 标签如何让语言模型忽视自己笔记中的答案

    How Labels Can Make Language Models Overlook Answers in Their Own Notes

    [https://arxiv.org/abs/2612.50702](https://arxiv.org/abs/2612.50702)

    论文发现，仅改变笔记两侧标签的可见形式（显示与否）就能显著改变语言模型对自己笔记中答案的召回（最高提升72.6个百分点），并且部分失败可追溯至早期层读取标签时键值缓存条目受到的干扰。

    

    一些语言模型在回答之前，会在诸如某些标签之间写下“私人笔记”。当应用程序把这些笔记连同新问题一起发回时，即使笔记中包含答案，模型也可能回复 UNKNOWN。我们构造两轮对话，固定笔记内容，仅改变标签，测试了来自六个系列的十二个开源权重模型。在其中五个聊天软件通常会把过往笔记丢弃的模型上，将原始标签换成另一种标签后，召回率提升了 24.1 至 72.6 个百分点；在去除让模型放弃作答的提示后，提升仍达 6.3 至 29.3 个百分点。笔记仍然在向模型传递信息：在失败案例中，若给出回复的开头，模型在原始标签下对正确答案的评分几乎与新标签下一样高，且远高于没有笔记的情况。在两个模型中，我们将这一失败追溯到键值缓存：当早期层读取标签时，为笔记和新问题存储的缓存条目会发生改变。用基于隐藏标签计算得到的条目替换后，召回率可以得到恢复（原文在此处截断）。

    arXiv:2612.50702v1 Announce Type: cross  Abstract: Some language models write private notes between tags such as  and  before answering. When an application sends those notes back with a new question, the model can reply UNKNOWN even though they contain the answer. We write two-turn conversations, fix the notes, and change only the tags, testing twelve open-weight models from six families. On five models whose chat software normally drops past notes, switching from the original tags to  raises recall by 24.1 to 72.6 percentage points, and by 6.3 to 29.3 once cues to abstain are removed. The notes still inform the model: given the start of the reply on failed cases, it scores the correct value nearly as high under the original tags as under , and far higher than without the notes. In two models, we trace the failure to the key-value cache: when early layers read the tags, the entries stored for the notes and the new question change. Swapping in entries computed with hidden tags brings r
    
[^35]: 衡量与提升少数民族语言的语言能力：以巴斯克语为例

    Measuring and Improving Linguistic Competence in Minority Languages: A Case Study for Basque

    [https://arxiv.org/abs/2612.50701](https://arxiv.org/abs/2612.50701)

    本文提出了源自官方语言水平资源的高质量巴斯克语语言能力基准BAT，发现指令后训练会降低大语言模型的生成性语言能力，并通过高质量数据持续预训练的方法有效提升了该能力。

    

    大语言模型的语言能力会对像巴斯克语这样的少数民族语言社区产生重大影响。与主要语言不同，频繁的非标准语言用法可能污染训练数据，并损害构建这些能力基准的标准方法。在本文中，我们介绍了巴斯克语可接受性测试（BAT），这是一个源自官方语言水平资源的高质量语言能力基准，同时提供了评估基础模型和指令微调模型生成性语言能力的稳健方法。我们的实验表明，指令后训练通常会降低这种语言能力，因此我们提出了一种使用高质量数据的持续预训练方法来增强该能力。此外，我们发现通用基准的表现并非生成性语言能力的可靠代理指标，生成性与判别性语言能力捕捉的是模型行为的不同方面。

    arXiv:2612.50701v1 Announce Type: new  Abstract: The linguistic competence of LLMs can significantly affect minority-language communities like Basque. Unlike with major languages, frequent non-standard usage can contaminate training data and compromise standard methods for building benchmarks of these capabilities. In this paper, we introduce the Basque Acceptability Test (BAT), a high-quality linguistic competence benchmark derived from official proficiency resources, alongside robust methods to assess the generative linguistic competence of both base and instruction-tuned models. Our experiments reveal that instruction post-training generally degrades this competence, and we thus propose a continued pre-training approach using high-quality data to enhance it. Furthermore, we find that general-purpose benchmark performance is not a reliable proxy for generative linguistic competence, that generative and discriminative competencies capture distinct aspects of model behavior, and that r
    
[^36]: 基于智能体的帕累托优化：两个材料设计任务中奖励表示形式的比较

    Pareto Optimization with Agents: A Comparison of Reward Representations in Two Materials Design Tasks

    [https://arxiv.org/abs/2612.50677](https://arxiv.org/abs/2612.50677)

    本文系统比较了标量化分数、多目标向量、LLM文本反馈及向量与文本组合等不同奖励表示形式对LLM智能体在两个材料设计任务中探索帕累托前沿的性能影响。

    

    基于大语言模型（LLM）的自主科学发现智能体工作流在加速科学进程方面具有巨大潜力，但其产生的解决方案难以被科学家验证或推理。多目标帕累托学习提供了一个潜在的解决方案：一个迭代探索问题帕累托前沿的智能体可以揭示解空间中的趋势、权衡关系和知识空白。然而，目前尚不清楚LLM智能体需要何种形式的反馈才能有效探索帕累托前沿。在本文中，我们探讨了不同形式的反馈对生成器-评估器工作流性能的影响，包括：标量化分数、多目标分数向量、LLM撰写的文本反馈，以及向量与文本相结合的形式。我们在1000次oracle调用预算下，在两个结构迥异的问题上测试了这些反馈形式：具有8个目标的BCC/B2高温合金设计，以及基于PMO构建的多目标分子设计。

    arXiv:2612.50677v1 Announce Type: cross  Abstract: Large language model (LLM)-based agentic workflows for autonomous scientific discovery hold enormous potential for accelerating science, but produce solutions that are difficult for scientists to verify or reason over. Multiobjective Pareto learning offers a potential solution: an agent that iteratively explores the Pareto frontier of a problem can reveal trends, trade-offs, and knowledge gaps in the solution space. However, it is unclear what kind of feedback an LLM agent needs to explore the Pareto frontier effectively. In this paper we explore the effect of different forms of feedback on the performance of a generator-evaluator workflow: a scalarized score, multiobjective score vectors, LLM-written textual feedback, or vectors combined with text. We test these on two structurally different problems under a budget of 1,000 oracle calls: BCC/B2 superalloy design with 8 objectives, and multi-objective molecular design built on the PMO 
    
[^37]: 基准测试衡量了什么又遗漏了什么：作为技术与治理基础设施的大语言模型评估

    What Benchmarks Measure and What They Miss: LLM Evaluation as Technical and Governance Infrastructure

    [https://arxiv.org/abs/2612.50644](https://arxiv.org/abs/2612.50644)

    本综述系统梳理了大语言模型基准从标准NLP任务到复杂推理与现实问题的演进，揭示饱和、数据污染及评估设置敏感性等持久问题，并指出主流排行榜在基准选择与评估协议上的差异，主张将LLM评估视为技术与治理基础设施加以建设。

    

    随着大语言模型能力的不断增强并日益被应用于实际场景，可靠的评估变得愈发重要。基准测试是比较模型在常识推理、知识、数学、摘要、编程以及较新的推理任务等方面表现的主要方法。然而，基准测试所呈现的结果高度依赖于所选的基准以及评估执行的方式。在这篇综述中，我们首先研究了大语言模型基准如何从标准自然语言处理（NLP）任务演变为更具挑战性的推理和现实世界问题。我们表明，较新的基准提高了评估的难度，但诸如饱和、数据污染以及对评估设置敏感等问题依然存在。随后，我们考察了六个主要的排行榜，并指出它们使用了不同的基准集合、少样本设置、答案抽取方法和评分指标。因此……

    arXiv:2612.50644v1 Announce Type: cross  Abstract: As Large Language Models (LLMs) become more capable and are increasingly used in practical applications, reliable evaluation becomes more important. Benchmarks are the main method used to compare models across commonsense reasoning, knowledge, mathematics, summarization, programming, and more recent reasoning tasks. However, the results presented by benchmarks are highly dependent on the benchmarks selected and on the way the evaluations are performed.   In this review, we first study how LLM benchmarks evolved from standard NLP tasks to more challenging reasoning and real-world problems. We show that newer benchmarks have increased the difficulty of evaluation, but problems such as saturation, data contamination, and sensitivity to evaluation settings are still present. We then examine six major leader-boards and show that they use different benchmark sets, few-shot settings, answer extraction methods, and scoring metrics. Therefore, 
    
[^38]: EasyMem：让小型语言模型更轻松地实现长期对话记忆

    EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models

    [https://arxiv.org/abs/2612.50633](https://arxiv.org/abs/2612.50633)

    EasyMem通过将逐字存储、检索控制和形式验证交给确定性模块，让小型语言模型（1.7B-4B）以更简单可靠的方式实现长期对话记忆，在50次对比中有39次超越了五种已发表的记忆系统和原始轮次检索。

    

    现有的对话记忆架构严重依赖强大的大型语言模型来执行历史改写、检索规划和精确推理。当一个小型本地模型必须同时承担记忆构建和问答任务时，这种依赖造成了显著的失衡。在跨越三个开放权重模型系列的十种设置中，五种已发表的记忆系统在50次对比中有39次表现不如原始轮次检索，其中包括紧凑型1.7B-4B规模下的15次对比中的13次。我们提出了EasyMem，它在本地模型中保留有限范围的语义解释，同时将逐字存储、检索控制和形式化验证转移至确定性模块。EasyMem逐字存储所有对话轮次，并辅以选择性的用户轮次锚点，无需LLM规划即可融合两种视图，并将单token语义路由器与确定性的时间对齐、参与者范围限定和条件符号验证相结合。在所有十种设置中，EasyMem均优于原始轮次检索（摘要原文在此处截断）。

    arXiv:2612.50633v1 Announce Type: cross  Abstract: Existing conversational memory architectures rely heavily on strong LLMs for history rewriting, retrieval planning, and exact reasoning. This dependence creates a sharp mismatch when one smaller local model must handle both memory construction and question answering. Across ten settings spanning three open-weight families, five published memory systems underperform raw-turn retrieval in 39 of 50 comparisons, including 13 of 15 at compact 1.7B-4B scales. We introduce EasyMem, which keeps bounded semantic interpretation in the local model while shifting verbatim storage, retrieval control, and formal verification to deterministic modules. EasyMem stores all turns verbatim alongside selective human-turn anchors, fuses both views without LLM planning, and combines a one-token semantic router with deterministic temporal alignment, participant scoping, and conditional symbolic verification. Across all ten settings, EasyMem improves over raw-
    
[^39]: 作为重加权的谄媚行为：一个关于大语言模型如何屈从于用户的可解释模型

    Sycophancy as Reweighting: An Interpretable Model of How LLMs Yield to Users

    [https://arxiv.org/abs/2612.50619](https://arxiv.org/abs/2612.50619)

    本文提出一个可解释的两阶段概率模型，将LLM谄媚行为建模为对模型初始答案分布的重加权，发现切换率相似的模型对用户建议选项的加权强度可相差近一个数量级。

    

    大语言模型谄媚现象是指大语言模型倾向于改变自己的答案以迎合用户。由于LLM输出具有随机性，谄媚行为本身具有概率性质。特别是，我们的初步分析揭示了LLM谄媚行为锚定于LLM自身的初始答案分布。基于这一发现，我们提出了一个两阶段概率模型，通过对LLM初始答案分布施加重加权因子来分解用户建议的影响。该模型分离了重新考虑初始答案的倾向、重新考虑后保留原答案的偏好，以及所建议选项及其正确性的影响。最后，我们展示了该模型揭示的关于LLM谄媚行为的新见解，包括具有相似切换率的LLM在对建议选项的提升加权程度上可能相差近一个数量级，以及建议者身份所产生的效应（原文此处截断）。

    arXiv:2612.50619v1 Announce Type: new  Abstract: LLM sycophancy refers to the tendency of large language models (LLMs) to change their answers to agree with users. Due to the stochastic nature of LLM outputs, sycophancy itself is probabilistic. In particular, our preliminary analysis reveals that LLM sycophancy is anchored to the LLM's own initial answer distribution. Based on this finding, we introduce a two-stage probabilistic model that decomposes the influence of user suggestions through a reweighting factor on the LLM's initial answer distribution. The model separates the tendency to reconsider an initial answer, the preference for retaining it upon reconsideration, and the influence of the suggested option and its correctness. Finally, we present new insights into LLM sycophancy revealed by our model, including that LLMs with similar switching rates can differ nearly an order of magnitude in how strongly they up-weight the suggested option, and that the effect of who makes a sugg
    
[^40]: 语言模型中名称与属性概念之间的共享坐标

    Shared Coordinates Between Names and Attribute Concepts in Language Models

    [https://arxiv.org/abs/2612.50594](https://arxiv.org/abs/2612.50594)

    该研究发现语言模型中人名表示与相应属性概念（如职业、出生地）在表示空间中共享同一坐标，无需学习映射即可从人名中读取属性，且写入这些坐标能直接干预并改变模型对该人属性的回答，甚至可通过属性坐标组合反查人名。

    

    给定一个人的姓名，语言模型通常可以回忆起诸如其出生地和职业等事实。先前的研究已经表明，这些属性可以从名称表示中被解码出来。然而，模型对居里夫人职业的表示与其单独对“物理学家”这一概念的表示之间有何关系？研究结果表明，名称与相应的属性概念共享坐标。同一组概念坐标无需学习任何映射即可识别出模型与某个人相关联的属性值；并且，当将这些坐标写入另一个人的名称表示中时，会改变模型对这些属性的回答。该方法在读取准确率和干预成功率方面均显著高于相应的基线方法。此外，将七个属性的概念坐标相结合，可以大幅提高模型在候选名单中召回一个人姓名的能力，即使该姓名并不存在于属性档案之中。

    arXiv:2612.50594v1 Announce Type: new  Abstract: Given a person's name, language models can often recall facts such as their birthplace and occupation. Prior work has shown that these attributes can be decoded from name representations. Yet how does the model's representation of Marie Curie's occupation relate to its representation of physicist in isolation? The results show that names and the corresponding attribute concepts share coordinates. The same concept coordinates can identify the attribute values a model associates with a person without a learned mapping and, when written into another person's name representation, change the model's answers about those attributes. This approach achieves substantially higher reading accuracy and intervention success rates than the respective baselines. Combining the concept coordinates of seven attributes substantially improves recall of a person's name among candidates, even though the name is absent from the attribute profile. Shared coordin
    
[^41]: 递归背后的优化器：面向测试时训练的稳定性感知学习率

    The Optimizer Behind the Recurrence: Stability-Aware Learning Rates for Test-Time Training

    [https://arxiv.org/abs/2612.50590](https://arxiv.org/abs/2612.50590)

    该论文从理论上分析了TTT和Titans等测试时训练循环模型内部优化器的收敛性，揭示了优化器收敛特性与模型性能的直接联系，并提出了一种由数据块键计算得到的稳定性感知学习率，其效果达到甚至超过网格搜索的最优值。

    

    近期的循环模型，如TTT和Titans，将其状态更新构建为测试时优化，取得了强大的性能，但缺乏对内部优化器配置如何影响模型质量的理论理解。我们分析了这些模型底层内部优化器的收敛性，比较了梯度下降和动量变体，刻画了块大小如何约束稳定学习率的范围，并揭示了优化器收敛特性与下游模型性能之间的直接联系。这使得基于优化器理论的架构设计成为可能，即模型配置由理论稳定性保证而非经验搜索来指导。应用于每个数据块时，这些稳定性保证给出了稳定性感知步长——一种由数据块的键计算得到的内部学习率，在语言建模任务中，对于两种优化器，其表现均达到或超越了网格搜索找到的最佳值。

    arXiv:2612.50590v1 Announce Type: cross  Abstract: Recent recurrent models, such as TTT and Titans, frame their state update as test-time optimization, achieving strong performance but lacking a theoretical understanding of how their internal optimizer configuration affects model quality. We analyze the convergence of the internal optimizers underlying these models, comparing gradient descent and momentum variants, characterizing how chunk size constrains the stable learning rate range, and revealing a direct connection between optimizer convergence properties and downstream model performance. This enables optimizer-informed architecture design, where model configurations are guided by theoretical stability guarantees rather than empirical search. Imposed on each chunk, these guarantees give the stability-aware step, an internal learning rate computed from the keys of the chunk, which matches or outperforms the best value found by grid search in language modeling, for both optimizers, 
    
[^42]: 有效但非本意：评估AI支付代理在英语、豪萨语、尼日利亚皮钦语及语码转换指令下的表现

    Valid but Not Intended: Evaluating AI Payment Agents on English, Hausa, Nigerian Pidgin and Code-Switched Instructions

    [https://arxiv.org/abs/2612.50560](https://arxiv.org/abs/2612.50560)

    该研究通过对六种模型在英语、豪萨语、尼日利亚皮钦语及语码转换支付指令上的系统评估，发现模型提出的16笔错误支付全部通过了交易规则校验却无一符合客户本意，揭示了现有支付有效性规则无法保障支付意图一致性的关键安全漏洞。

    

    AI智能体开始能够根据用日常语言输入的消息进行支付。交易规则可以检查这类支付是否有效：收款人已保存、余额足以覆盖、限额合规。但它们无法检查该支付是否符合客户的本意。我们在英语、罗马化豪萨语、尼日利亚皮钦语以及语码转换消息的120个匹配场景上测试了六种当前模型作为支付代理的表现，其中三种非英语版本由母语者团队撰写。一个模拟银行分别记录了智能体理解的内容、提出的内容、规则允许的内容以及最终进入账本的内容。该研究在正式运行前完成了注册。在2,880个首次回答中，智能体提出了16笔错误的支付，而模拟规则没有阻止其中任何一笔。每一笔都有效但非本意，一个不加以核实就直接确认的客户将会支付全部16笔错误款项。16笔中的14笔来自要求先进行提问确认的指令……

    arXiv:2612.50560v1 Announce Type: new  Abstract: AI agents are starting to make payments from messages typed in everyday language. Transaction rules can check that such a payment is valid: the payee is saved, the balance covers it, the limit holds. They cannot check that it is what the customer meant. We tested six current models as payment agents on 120 matched scenarios in English, romanised Hausa, Nigerian Pidgin and code-switched messages, with the three non-English versions written by native-speaker teams. A simulated bank recorded separately what the agent understood, what it proposed, what the rules allowed and what reached the ledger. The study was registered before the main run. In 2,880 first answers the agents proposed 16 wrong payments, and the simulated rules stopped none of them. Each one was valid but not intended, and a customer who confirms without checking would have paid all 16. Fourteen of the 16 came from instructions that called for a question first, a situation i
    
[^43]: 合成书法何时有用？面向历史阿拉伯语文本识别迁移的受控研究

    When Does Synthetic Calligraphy Help? A Controlled Study of Transfer to Historical Arabic Text Recognition

    [https://arxiv.org/abs/2612.50554](https://arxiv.org/abs/2612.50554)

    该研究通过重复样本审计、按来源分组的数据划分和等优化预算的受控实验，系统评估了合成书法数据何时能真正提升对真实历史阿拉伯语文本的识别效果，揭示了以往研究中因数据泄漏和弱基线导致的收益高估风险。

    

    由书法字体渲染生成的合成文本行可以缓解带标注的历史阿拉伯语手稿稀缺的问题，但已报告的收益往往建立在混合了合成行与真实行的测试集、跨页面共享的数据划分或较弱的基线之上。我们探究合成书法数据何时能真正帮助识别器读取真实的历史阿拉伯语文本，实验使用了 HICMA 手稿行数据、CalligraNet 合成语料库，并将 Muharaf 集合作为零样本测试集。我们重建了 HICMA 数据集，进行了重复样本审计和按来源分组的划分（在随机行级划分中，78.1% 的测试行所来自的页面在训练集中也出现过；审计发现了 259 对重复样本，其中 57 对的转录文本相互冲突），并在相同优化预算下比较不同的训练方案，控制变量固定了数据量、真实行的比例和风格平衡；将页面层面与随机种子层面的不确定性分开衡量，配对对比则依据等效性边界来评判。

    arXiv:2612.50554v1 Announce Type: cross  Abstract: Synthetic text lines rendered from calligraphy fonts can ease the scarcity of annotated historical Arabic manuscripts, but reported benefits often rest on test sets that mix synthetic and real lines, on page-sharing splits or on weak baselines. We ask when synthetic calligraphy helps a recogniser read real historical Arabic, using the HICMA manuscript lines, the CalligraNet synthetic corpus and, as a zero-shot test, the Muharaf collection. We rebuild HICMA with a duplicate audit and a source-grouped split (in a random line-level split, 78.1% of test lines came from pages also represented in training; the audit identified 259 duplicate pairs, 57 with conflicting transcriptions), and compare training regimes at equal optimisation budgets with controls that fix the amount of data, the share of real lines and the style balance; uncertainty over pages and over seeds is separated, and paired contrasts are judged against an equivalence margin
    
[^44]: BB-GRPO：一种用于思维链压缩的非中心化简洁性奖励

    BB-GRPO: An Uncentered Brevity Bonus for Chain-of-Thought Compression

    [https://arxiv.org/abs/2612.50540](https://arxiv.org/abs/2612.50540)

    提出BB-GRPO，通过为正确推理轨迹添加非中心化的简洁性奖励来压缩思维链长度，避免了传统中心化长度奖励导致的准确率下降，在Qwen3.5-4B上将MATH-500准确率从50.0%提升至91.6-93.2%并显著缩短推理长度。

    

    推理模型在思维链上消耗大量token，这提高了推理成本。GRPO的若干长度感知变体对长度信号进行了中心化处理，导致较长但正确的推理轨迹获得负优势。我们观察到，在强压缩下这种规则会损失准确率：使用字面上的L-GRPO公式时，在150到200个训练轮次之间，MATH-500的准确率从90.2%下降到70.8%。我们提出BB-GRPO，它为正确推理轨迹的优势添加一个非负、非中心化的简洁性奖励（包括在同时包含错误轨迹的组中），奖励大小与该轨迹比其组内最长正确轨迹短多少成正比；该奖励由单一系数加权。奖励和策略损失仅在推理token上计算，这减少了每次更新中的token数量。在8192 token预算下使用Qwen3.5-4B和LoRA，BB-GRPO将MATH-500准确率从50.0%提升至91.6-93.2%，并大幅缩短了推理的中位长度……

    arXiv:2612.50540v1 Announce Type: cross  Abstract: Reasoning models spend many tokens on chain-of-thought, which raises inference cost. Several length-aware variants of GRPO center the length signal, so long but correct traces receive a negative advantage. We observe that under strong compression such a rule loses accuracy: with the literal L-GRPO formula, MATH-500 accuracy falls from 90.2% to 70.8% between 150 and 200 episodes. We propose BB-GRPO, which adds a non-negative, non-centered brevity bonus to the advantage of correct traces including in groups that also contain incorrect ones, proportional to how much shorter a trace is than the longest correct trace in its group; a single coefficient weights the bonus. The bonus and the policy loss are computed on reasoning tokens only, which reduces the number of tokens in each update. With Qwen3.5-4B and LoRA under an 8,192-token budget, BB-GRPO increases MATH-500 accuracy from 50.0% to 91.6-93.2% and cuts the median reasoning length fro
    
[^45]: 基准谱系编码手册：编码从一个基准构建另一个基准时发生了什么变化

    A Codebook for Benchmark Lineage: Coding What Changes When a Benchmark Is Built from Another

    [https://arxiv.org/abs/2612.50530](https://arxiv.org/abs/2612.50530)

    该论文提出了一个编码手册，通过16个维度、7种构念关系和11种派生操作的编码体系，系统地记录了从一个基准派生出新基准时每个步骤对评估产生的具体变化，弥补了现有框架仅关注数据来源和许可证的不足。

    

    新的基准通常是在旧基准的基础上构建而来的。它们的条目会被筛选、翻译、重新格式化或重新标注，并且越来越多地借助语言模型来完成。现有的文档框架主要描述基准数据的来源以及其使用许可证。我们提出了一个编码手册，用于记录每个派生步骤对评估造成了哪些改变。每个派生步骤是两个节点之间的一条边。边的两端在16个维度上进行比较，这些维度被划分为研究范围、输入、输出、任务和评估五大类。目标构念通过七种关系之一进行比较，例如“更窄”或“更宽”。每条边记录了源数据分割、11种派生操作、输入的含义是否发生了改变，以及哪些构建步骤使用了语言模型。16个维度中有12个是通过已发表的、改变了该维度而相邻维度保持不变的派生过程被纳入的。我们还描述了该编码手册的构建过程，包括一份包含50条规则的日志。

    arXiv:2612.50530v1 Announce Type: new  Abstract: New benchmarks are often built from older ones. Their items are selected, translated, reformatted or relabelled, increasingly with the help of language models. Existing documentation frameworks mainly describe where a benchmark's data came from and under what licence. We present a codebook that records what each derivation step changed about the evaluation. Each step is an edge between two nodes. The two ends are compared on 16 dimensions grouped into research scope, input, output, task and evaluation. The target construct is compared as one of seven relations, such as narrower or broader. The edge records the source split, 11 derivation operations, whether the meaning of the input changed, and which construction steps used a language model. Twelve of the 16 dimensions were admitted with a published derivation that changed them while neighbouring dimensions stayed fixed. We describe how the codebook was built, including a log of 50 rules
    
[^46]: 使用本地开放权重模型测量新闻档案中的随机事件：无需人工标注的验证方法

    Measuring Stochastic Events in a Press Archive with Local Open-Weight Models: Validation without Human Labels

    [https://arxiv.org/abs/2612.50527](https://arxiv.org/abs/2612.50527)

    本文提出了一种无需人工标注的验证方法，利用多个开源权重语言模型之间的共识交叉校验，从历史新闻档案中可靠地测量经济危机等政治冲击事件，为总统制民主国家的内阁政治研究提供了低成本、可复现的事件测量方案。

    

    关于内阁政治的研究将抗议、经济危机、丑闻和自然灾害视为可能动摇政府稳定性的冲击，但针对总统制民主国家的可比事件历史却十分稀缺，且人工编码成本高昂。本文考察了本地部署的开源权重语言模型能否在历史新闻档案中测量这些事件，以及如何在尚无人工标注的情况下验证这些测量结果。作者使用一个模型对《拉美每周报道》中关于巴西、委内瑞拉、哥斯达黎加和墨西哥（1980-2019年）的4,823个国家页面进行了编码，这些页面由一个预测部长辞职呼声的分类器筛选得出。此外，六个模型对240页的样本进行了编码，每个模型与其他五个模型的共识进行比较，以此选择最终部署的模型并校正其国家-年度份额。结果表明，证据的可靠性取决于事件类型，其中经济危机的测量获得了最强的支持。

    arXiv:2612.50527v1 Announce Type: new  Abstract: Research on cabinet politics treats protests, economic crises, scandals and natural disasters as shocks that can destabilise governments, but comparable event histories for presidential democracies are scarce and costly to code by hand. This paper examines whether open-weight language models deployed locally can measure these events in a historical press archive, and how such measures can be validated before human labels exist. I used one model to code 4,823 country-pages of the Latin American Weekly Report on Brazil, Venezuela, Costa Rica and Mexico (1980-2019), selected by a classifier that predicts calls for ministers' resignations. In addition, six models coded a sample of 240 pages, on which each model was compared with the consensus of the other five in order to choose the deployed model and correct its country-year shares. The results show that the evidence depends on the event. The measure of economic crises has the strongest sup
    
[^47]: 图兰朵协议：自我更新的推理基准

    The Turandot Protocol for Self-Renewing Reasoning Benchmarks

    [https://arxiv.org/abs/2612.50506](https://arxiv.org/abs/2612.50506)

    提出Turandot自我更新评估协议，让语言模型通过“既出题又解题”的方式持续生成更具挑战性的推理基准，并验证了模型解题能力与其出题难度之间的强相关性。

    

    固定的推理基准会随着语言模型能力的提升而迅速饱和，且已发布的题目可能会进入后续模型的预训练数据中。我们研究了日益强大的模型能否为其“同伴”生成更具挑战性的推理问题。在Turandot——我们提出的语言模型推理评估自我更新协议中，参与者既出题也解题，回归的模型可跨锦标赛关联分数。我们设计了25个推理任务族，涵盖构造、规划、演绎、归纳和溯因，并配有筛选提议问题和评分解答的程序。在三次锦标赛中，我们对44个模型配置在5,235个计分任务上的111,126次尝试进行了评分。在所有三次锦标赛中，解题者的能力与其所出题目的难度呈强相关（Spearman's rho = 0.89 至 0.92）。

    arXiv:2612.50506v1 Announce Type: new  Abstract: Fixed reasoning benchmarks can quickly saturate as language models improve, and published problems may enter the pretraining data of later models. We investigate whether increasingly capable models can generate progressively more challenging reasoning problems for their peers. In Turandot, our self-renewing protocol for evaluating reasoning in language models, participants both write and solve problems, and returning models link scores across tournaments. We designed 25 reasoning task families covering construction, planning, deduction, induction and abduction, with programs that screen proposed problems and grade solutions. Across three tournaments, we graded 111,126 attempts by 44 model configurations on 5,235 scored tasks. Across all three tournaments, solver ability correlated strongly with the difficulty of authored tasks (Spearman's rho = 0.89 to 0.92).
    
[^48]: 多模态智能体记忆中聚合准确率所隐藏的问题

    What Aggregate Accuracy Hides in Multimodal Agent Memory

    [https://arxiv.org/abs/2612.50504](https://arxiv.org/abs/2612.50504)

    该论文提出MM-MemAudit干预式审计框架，揭示单一聚合准确率掩盖了多模态智能体记忆系统在存储、检索和推理各阶段的具体故障，并通过大规模评估发现各环节普遍存在的瓶颈。

    

    单一的端到端准确率均值已成为多模态智能体记忆评估事实上的黄金标准。然而，一个汇总分数会混淆不匹配的实验设置，在相同条件下抵消相反方向的答案变化，并掩盖存储、检索和推理各环节中的错误。直接检查存储的文本声明既无法在图结构、分层摘要和视觉指针等形式之间推广，也无法捕捉检索到的图像与文本在有限预算下如何交互。我们提出MM-MemAudit，一个基于干预的框架，通过测试答案在匹配的截断长度与预算、受控图像加载以及直接使用真实历史记录等条件下如何变化来定位故障。对11个系统和三个开源视觉语言模型在四个基准上的评估揭示了每个阶段的瓶颈。在存储方面，一旦通过统一的截断和字幕生成器消除了排名逆转，五个8B摘要智能体在各基准上花费了3-4倍的写入令牌，却仍未能……（原文摘要在此处截断）

    arXiv:2612.50504v1 Announce Type: new  Abstract: A single end-to-end accuracy mean has become the de facto gold standard for multimodal agent memory. Yet one summary score conflates mismatched setups, cancels opposing answer changes under aligned conditions, and hides errors across storage, retrieval, and reasoning. Direct inspection of stored textual claims neither generalizes across graphs, layered summaries, and visual pointers nor captures how retrieved images and text interact under bounded budgets. We introduce MM-MemAudit, an intervention-based framework that locates failures by testing how answers change under matched cutoffs and budgets, controlled image loads, and direct ground-truth history. Evaluating 11 systems and three open vision-language models across four benchmarks uncovers bottlenecks at every stage. In storage, once aligned cutoffs and captioners remove ranking reversals, five 8B summarization agents spend 3-4x as many write tokens across benchmarks yet fail to bea
    
[^49]: DuplexBridge：基于轮次式大型多模态模型实现全双工GUI交互

    DuplexBridge: Enabling Full-Duplex GUI Interaction with Turn-Based Large Multimodal Models

    [https://arxiv.org/abs/2612.50494](https://arxiv.org/abs/2612.50494)

    DuplexBridge 在客户端与规划 API 之间引入一个小型微调的原生全双工模型作为交互层，将持续观察与按需规划解耦，使基于轮次式 API 的大型多模态模型也能实现全双工 GUI 交互，并支持在规划过程中实时观察进展和接受用户纠正。

    

    OpenAI 的 Skydive 将桌面视频和语音流式传输到专有的 GPT 规划器，该规划器在发布时需要昂贵的订阅费用。开源助手可以使用更便宜的第三方规划器，但常见的轮次式 API 在生成回复时无法同时接受新的输入。我们提出了 DuplexBridge，这是一种交互层，它在客户端和规划 API 之间放置了一个小型的、经过微调的原生全双工模型。我们将持续观察与按需规划解耦，该模型能够观察任务进展而无需反复询问规划器是否等待，并且可以在规划器工作时接受用户的纠正。我们从可见结果、工具反馈以及对比的指令历史中推导监督信号。我们在 Workday-50 上离线评估了交互控制层，并在 AnyDive 中对 92 个任务（DeepSeek V4.1 Flash）进行了端到端的实时性能评估。在 Workday-50 上，控制器实现了 49/50（98.0%）的交叉编辑撤销率，23/25（9……

    arXiv:2612.50494v1 Announce Type: new  Abstract: OpenAI's Skydive streams desktop video and speech to a proprietary GPT planner that required a costly subscription at launch. Open-source assistants can use cheaper third-party planners, but common turn-based APIs can stream replies without accepting new input during generation. We introduce DuplexBridge, an interaction layer that places a small, fine-tuned native full-duplex model between the client and the planning API. We decouple continuous observation from on-demand planning. The model watches for progress without repeatedly asking the planner whether to wait, and accepts corrections while the planner works. We derive supervision from visible results, tool feedback and contrasting instruction histories. We evaluate the interaction control layer offline on Workday-50 and end-to-end performance live in AnyDive across 92 tasks (DeepSeek V4.1 Flash). On Workday-50, the controller achieves 49/50 (98.0%) crossed edit revocations, 23/25 (9
    
[^50]: TARJMAN：阿尔及利亚方言与现代标准阿拉伯语翻译语料库及模型

    TARJMAN: An Algerian Dialect to Modern Standard Arabic Translation Corpus and Models

    [https://arxiv.org/abs/2612.50431](https://arxiv.org/abs/2612.50431)

    该论文构建了一个包含35,287对句子、约90%人工翻译的阿尔及利亚方言（达里贾语）-现代标准阿拉伯语平行语料库TARJMAN，并通过微调AraT5等四个模型实现了方言到标准语的翻译，其中AraT5表现最佳。

    

    阿尔及利亚阿拉伯语（达里贾语）使用广泛，但将其与现代标准阿拉伯语（MSA）联系起来的平行资源十分稀缺，这限制了机器翻译的发展及其使用者获取正式内容的途径。我们提出了TARJMAN，一个包含35,287对达里贾语-现代标准阿拉伯语句子对的平行语料库（含206,670个达里贾语词元和214,617个现代标准阿拉伯语空白分隔词元，句子较短，平均约6个词元）。这些句子对来自众包平台、公开在线文本、现有学术资源以及作者自行翻译的内容；其中约90%为人工翻译。由于达里贾语常以Arabizi（拉丁字母拼写）书写，我们将其转写为阿拉伯文字并对文本进行规范化处理，并在一个5,000句子对的子集上考察了两种规范化步骤的效果。我们在80/10/10的数据划分上微调了四个模型用于达里贾语到现代标准阿拉伯语的翻译：AraT5、Adab、Qwen2-7B-Instruct和Llama-3.2-3B-Instruct。AraT5在测试集上取得了最高分数（BLEU 18.07，ChrF 40.31，Ch……

    arXiv:2612.50431v1 Announce Type: cross  Abstract: Algerian Arabic (Darija) is widely spoken but has few parallel resources linking it to Modern Standard Arabic (MSA), which limits machine translation and access to formal content for its speakers. We present TARJMAN, a parallel corpus of 35,287 Darija-MSA sentence pairs (206,670 Darija and 214,617 MSA whitespace tokens, with short sentences of about six tokens on average). The pairs come from a crowdsourcing platform, public online text, existing academic resources, and translations produced by the authors; about 90% of them are human-translated. Because Darija is often written in Arabizi, we transliterate it into Arabic script and normalize the text, and we examine the effect of two normalization steps on a 5,000-pair subset. We fine-tune four models for Darija-to-MSA translation on an 80/10/10 split: AraT5, Adab, Qwen2-7B-Instruct, and Llama-3.2-3B-Instruct. AraT5 obtains the highest scores on the test set (BLEU 18.07, ChrF 40.31, Ch
    
[^51]: Arena-OM：用于本体匹配评估的智能体测试框架

    Arena-OM: Agent Harness for Ontology Matching Evaluation

    [https://arxiv.org/abs/2612.50420](https://arxiv.org/abs/2612.50420)

    Arena-OM是一个基于大语言模型智能体的本体匹配评估平台，通过函数调用、模型上下文协议（MCP）和技能机制实现自动化、统一的OM系统公平评估。

    

    本体匹配（OM）是实现本体互操作性的关键技术。尽管多年来已开发出许多OM系统，但OM评估已变得至关重要。由于各类OM系统采用不同的编程语言和定制化设置，进行公平比较十分困难。本文提出了Arena-OM，一个用于OM评估的智能体平台。Arena-OM采用面向大语言模型（LLM）的测试框架工程方法，构建了一个用于OM评估的自主LLM智能体。该智能体通过函数调用访问内部数据集和评估标准，通过模型上下文协议（MCP）访问不同类型的OM系统，并利用技能机制来引导评估工作流程。通过重现本体对齐评估倡议（OAEI）2025竞赛的结果，验证了其在自动化、统一化真实应用场景OM评估方面的有效性。

    arXiv:2612.50420v1 Announce Type: new  Abstract: Ontology matching (OM) is a key technique for achieving ontology interoperability. While many OM systems have been developed over the years, OM evaluation has become critical. The variety of OM systems, with different programming languages and customised settings, makes it difficult to conduct fair comparisons. In this paper, we propose Arena-OM, an agentic platform for OM evaluation. Arena-OM adopts harness engineering for large language models (LLMs) and builds an autonomous LLM agent for OM evaluation. The agent uses function calling to access internal datasets and criteria, uses the model context protocol (MCP) to access different types of OM systems, and uses skills to guide the evaluation workflow. Reproducing the results of the Ontology Alignment Evaluation Initiative (OAEI) 2025 campaign demonstrates its effectiveness in automating unified OM evaluation for real-world applications.
    
[^52]: ClawDojo：面向个人智能体的安全、可编程防御测试

    ClawDojo: Safe, Programmable Defense Testing for Personal Agents

    [https://arxiv.org/abs/2612.50412](https://arxiv.org/abs/2612.50412)

    提出了ClawDojo——一个能在未经修改的个人智能体上安全运行真实防御代码的可编程测试平台，它通过标注工具结果来源、分别评分任务完成与攻击成功，系统评估了五种模型上11种防御配置的有效性与效用代价。

    

    个人智能体的工具所处理的每一封邮件、文件、网页和第三方技能都可能携带注入的指令。一次防御测试必须在已部署的智能体内部运行防御机制，防止成功的攻击损害宿主系统，并能够区分“攻击被阻止”和“智能体被阻止”。我们构建了ClawDojo，用于在未经修改的个人智能体上运行真实的防御代码。它为每个工具结果标注其来源，即预置内容、模拟状态、模拟器模型或沙箱中的真实执行。它分别对任务完成和攻击成功进行评分，记录每次攻击的进展程度，并在无攻击场景中衡量每种防御的效用代价。其模拟执行与原生执行在攻击结果和防御决策上的一致程度，与同一模式下两次运行之间的一致程度相当。我们在五个模型上测试了11种防御配置，包括通过智能体进行测试以及不经过智能体的直接测试。对每次工具调用强制执行策略的防御是最有效的防御之一，但其效果差异很大（原文摘要似在此处截断）。

    arXiv:2612.50412v1 Announce Type: cross  Abstract: Every mail, file, web page and third-party skill that a personal agent's tools act on can carry an injected instruction. A defense test must run the defense inside a deployed agent, keep a successful attack from harming the host and tell a stopped attack from a stopped agent. We built ClawDojo to run real defense code on an unmodified personal agent. It labels every tool result with its origin in seeded content, simulated state, a simulator model or real execution in a sandbox. It scores task completion and attack success separately, records how far each attack got and measures each defense's utility cost on attack-free scenarios. Its simulated and native execution agree on attack outcomes and defense decisions about as closely as two runs of one mode. We test 11 defense configurations on five models with the agent and in direct tests without it. Defenses that enforce a policy on each tool call are among the most effective but vary wid
    
[^53]: 共享缓存，重写状态：面向混合线性注意力大语言模型的提前退出预填充

    Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs

    [https://arxiv.org/abs/2612.50393](https://arxiv.org/abs/2612.50393)

    提出 HyBridge 方法，通过让混合线性注意力模型中的全注意力层共享 KV 缓存、线性注意力层独立重写状态，实现提前退出的预填充并将 KV 缓存减少一半。

    

    混合线性注意力模型用线性注意力替换了大部分全注意力层，以减少解码时的 KV 缓存内存开销，然而在长上下文预填充阶段，每个提示 token 仍然需要逐层传播经过所有层。跨层缓存共享可以实现在中间层提前退出的预填充，但现有设计仅针对全注意力或稀疏注意力模型。在混合线性注意力骨干网络上，直接共享其循环状态会导致质量下降。这是因为全注意力具有双线性读取机制，其查询和输出投影能够吸收跨层的 KV 差异，而线性注意力状态是一种有损压缩，其丢弃的信息在读取时无法恢复。因此，我们提出了 HyBridge，其中全注意力层共享 KV 缓存，而线性注意力层独立地重写各自的状态。这使得预填充能够在分割点提前退出，同时将 KV 缓存减少一半。我们实现了这种提前退出的预填充

    arXiv:2612.50393v1 Announce Type: new  Abstract: Hybrid linear-attention models replace most full-attention layers with linear attention to cut decoding KV-cache memory, yet long-context prefill still propagates every prompt token through all layers. Cross-layer cache sharing enables early-exit prefill at an intermediate layer, but existing designs target only full-attention or sparse-attention models. On hybrid linear-attention backbones, directly sharing their recurrent states degrades quality. Full attention has a bilinear readout whose query and output projections can absorb cross-layer KV differences, whereas a linear-attention state is a lossy compression whose discarded information cannot be recovered at readout. We therefore introduce HyBridge, where full-attention layers share the KV cache and linear-attention layers independently rewrite their states. This allows prefill to exit early at the split point while cutting the KV cache in half. We implement this early-exit prefill 
    
[^54]: PAREX：面向推理模型的无黄金标注、保留答案的提前退出方法

    PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models

    [https://arxiv.org/abs/2612.50363](https://arxiv.org/abs/2612.50363)

    PAREX 提出了一种无需黄金标注的推理模型提前退出框架，通过在线训练由精确端点比较和可复用代理标签监督的紧凑轨迹预测器，并结合对数阈值控制器，在保证最终答案不变的前提下有效消除长思维链推理中的冗余计算。

    

    大型推理模型往往在结束漫长的思维链推理之前就已经得出了最终答案，这导致推理服务过程中产生大量冗余计算。现有的免训练提前退出启发式方法依赖于对中间答案置信度或跨步答案一致性设定的固定阈值，其可靠性会随模型和任务的变化而漂移；而基于服务日志的学习则面临部分反馈的不对称性问题，因为提前退出会使未中断的完整轨迹终点无法被观测。我们提出 PAREX，这是一个无需黄金标注的提前退出框架，由单一的“预测分歧”目标驱动，且基础模型权重保持冻结。PAREX 在线训练一个紧凑的轨迹预测器，其监督信号来自已完成轨迹上的精确端点比较，以及通过将较早的试探答案与最终交付的提前退出答案进行对比所获得的可复用代理标签；同时配合一个对数阈值控制器，提供无分布假设的分数调节以及固定阈值的最优性保障。

    arXiv:2612.50363v1 Announce Type: new  Abstract: Large reasoning models often reach their eventual answer well before finishing long chain-of-thought traces, incurring substantial redundant computation during serving. Existing training-free early-exit heuristics rely on fixed thresholds on intermediate-answer confidence or cross-step answer consistency whose reliability drifts across models and tasks, while learning from service logs faces a partial-feedback asymmetry because early exits leave uninterrupted endpoints unobserved. We propose PAREX, a gold-free early-exit framework governed by a single predicted-disagreement target with frozen base-model weights. PAREX trains a compact trajectory predictor online from exact endpoint comparisons on completed traces and reusable proxy labels obtained by comparing earlier trial answers against the delivered early-exit answer, paired with a log-threshold controller offering distribution-free score regulation and fixed-threshold optimality. Ac
    
[^55]: 在语言评估基准中缩短评分量表时保留判定决策

    Preserving decisions when shortening rating scales in language evaluation benchmarks

    [https://arxiv.org/abs/2612.50351](https://arxiv.org/abs/2612.50351)

    研究发现，将语言评估基准的五分制评分量表缩短为四类时，合并3分和4分虽能最大化评分一致性，却会隐藏超过六成甚至九成的跨阈值分歧，凸显了压缩量表时一致性与保留用户所需区分度之间的权衡。

    

    一个基准即使保留了每位评判者的单独标注，仍可能丢失用户所需的区分度。我们研究了在发布时将五分制评分量表缩短为四个类别时出现的这一问题。使用固定的语言模型判定，我们比较了所有四种相邻分数的合并方式，并在保留数据源上评估所选的映射方案。七个模型对研究想法新颖性判定基准中的277个研究想法进行了评分；四个模型对SummEval中的800个摘要在四个维度上进行了评分。将3分和4分合并使每个训练折中的完全一致率最大化，在保留数据源上分别将一致性提高了30.31和20.43个百分点。然而，对于选择至少4分评分的用户而言，这种合并隐藏了跨阈值分歧的91.44%和62.29%；仅根据发布类别的解码器错误地重构了21.87%和29.27%的个体决策。在SummEval中，被隐藏的冲突比例范围从40.4%（……

    arXiv:2612.50351v1 Announce Type: new  Abstract: A benchmark can retain a separate annotation from every judge and still lose the distinctions that users need. We examine this problem when a five-point rating scale is shortened to four categories for release. Using fixed language model judgments, we compare all four adjacent merges and evaluate the selected mapping on held-out sources. Seven models rated 277 research ideas in the Research Idea Novelty Judgment Benchmark. Four models rated 800 SummEval summaries on four dimensions. Merging scores 3 and 4 maximized exact agreement in every training fold, raising agreement on held-out sources by 30.31 and 20.43 percentage points, respectively. For a user selecting ratings of at least 4, this merge concealed 91.44% and 62.29% of disagreements across the threshold. A decoder given only the released category reconstructed 21.87% and 29.27% of individual decisions incorrectly. Within SummEval, the share of conflicts concealed ranged from 40.4
    
[^56]: 面向局部注意力解码器的缓存完备锥形预填充

    Cache Complete Cone Prefill for Local-Attention Decoders

    [https://arxiv.org/abs/2612.50232](https://arxiv.org/abs/2612.50232)

    提出C3P方法，通过从输出logits和缓存状态反向追踪依赖关系、仅执行必要的锥形计算子集，在无需训练或校准且保留预训练权重的前提下，将局部注意力解码器的预填充延迟最高降低10.6%。

    

    预填充在生成开始之前对提示词进行处理，直接影响首个token的生成时间。在采用局部注意力的解码器中，这部分工作中的一部分既不影响下一个token，也不影响后续任何token。我们提出了缓存完备锥形预填充（C3P），这是一种无需训练和校准的局部注意力解码器加速器，它保留了预训练权重和原生解码接口。C3P从请求的logits以及后续解码所读取的缓存状态出发反向追踪依赖关系，然后仅执行由此得到的“锥形”计算集合。我们证明该方法在实数运算下能精确复现logits和缓存状态，并且在仅删除原始操作的调度方案中是最小的。我们推导出了每层必须处理多少个token位置的闭式表达式，解释了提示词长度、注意力窗口大小和模型深度如何决定可获得的节省。在A100上，C3P将BF16 Mistral-7B的预填充延迟相比FlashAttention-最高降低了10.6%。

    arXiv:2612.50232v1 Announce Type: cross  Abstract: Prefill processes a prompt before generation begins and contributes directly to the time to first token. In decoders with local attention, part of this work affects neither the next token nor any later one. We propose Cache Complete Cone Prefill (C3P), a training- and calibration-free accelerator for local-attention decoders that retains pretrained weights and the native decoding interface. C3P traces dependencies backward from the requested logits and the cached state read by later decoding, then executes only the resulting cone. We prove that it reproduces both exactly in real arithmetic and is minimal among schedules that only delete original operations. We derive closed-form expressions for how many token positions each layer must process, explaining how prompt length, attention window size, and model depth determine the available savings. On an A100, C3P reduces BF16 Mistral-7B prefill latency by up to 10.6% over a FlashAttention-
    
[^57]: 当记忆产生误导时：学习任务条件化的适用性以实现可靠的对话记忆

    When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory

    [https://arxiv.org/abs/2612.50226](https://arxiv.org/abs/2612.50226)

    提出任务条件适用性学习（TCAL），在去污染合成反事实数据上训练中间层分类分支，判定对话记忆的七种语用角色，从而过滤并标记因所有权、参与或修订变化而不再适用的记忆，弥补单纯语义相关性判断的不足。

    

    长期对话助手需要跨会话检索历史对话轮次，但当记忆的所有权、参与关系或修订情况发生变化时，语义相关性并不能决定一条记忆是否适用以及如何适用。基于重叠度的剪枝方法会让不适用的轮次通过，而基于大语言模型的过滤器则会过度删减历史或引入高延迟。通过对四种架构下的十个模型进行探测，我们发现了“深层适用性崩溃”现象：尽管重排序器的深层专门用于相关性排序，但相对于中间层，最终层丧失了角色可分性。我们提出任务条件适用性学习（TCAL），该方法在经过去污染处理的合成反事实样本上训练一个中间层分支，对七种语用角色进行分类，同时保持被冻结的排序功能。TCAL 对留存下来的记忆进行过滤并选择性地打上标签，并调用共享主干的验证器来处理偏好撤回。在四个公开基准和两个大语言模型上的 9,076 个官方任务中，TCAL 将 Qwen3.5-27B Bench（原文摘要在此处截断）

    arXiv:2612.50226v1 Announce Type: cross  Abstract: Long-term dialogue assistants retrieve past turns across sessions, but semantic relevance does not determine whether or how a memory applies when ownership, participation, or revisions shift. Overlap-based pruners pass inapplicable turns, whereas LLM filters over-prune history or add high latency. Probing ten models across four architectures uncovers Late-Layer Applicability Collapse: although late reranker layers specialize for relevance ranking, final layers lose role separability relative to intermediate layers. We propose Task-Conditioned Applicability Learning (TCAL), which trains an intermediate-layer branch on decontaminated synthetic counterfactuals to classify seven pragmatic roles while preserving the frozen ranking. TCAL filters and selectively tags surviving memories and invokes a shared-trunk verifier for preference retractions. Across 9,076 official tasks on four public benchmarks and two LLMs, TCAL cuts Qwen3.5-27B Bench
    
[^58]: 用于评估文本生成模型的E-CONAN框架

    E-CONAN Framework for Evaluating Textual Generative Models

    [https://arxiv.org/abs/2612.50213](https://arxiv.org/abs/2612.50213)

    该研究将最初面向文本简化的E-CONAN语义评估框架扩展至更广泛的生成式语言任务和多语言场景，通过基于大语言模型的文本蕴含判断来评估生成文本的语义一致性，并提供逻辑语义准确性与软逻辑语义准确性两个互补的评估指标。

    

    评估大型语言模型（LLM）仍然是一项重大挑战，因为传统的词汇级评估指标往往无法捕捉生成文本中的语义等价性和语言变化形式，而人工评估则成本高昂、主观性强且难以规模化。基于我们之前提出的E-CONAN——一个最初为文本简化任务开发的语义评估框架，本研究将该框架扩展到更广泛的生成式语言任务，并探究其在不同语言中的适用性。E-CONAN利用基于大型语言模型的文本蕴含（TE）技术来评估生成输出与其对应参考文本之间的语义一致性。基于这一方法，该框架提供了两个互补的评估指标：逻辑语义准确性（Logical Semantic Accuracy），这是一种二元指标，专为在生产环境中评估生成输出的语义质量而设计；以及软逻（摘要在此处截断）

    arXiv:2612.50213v1 Announce Type: cross  Abstract: Evaluating large language models (LLMs) remains a significant challenge, as conventional lexical evaluation metrics often fail to capture semantic equivalence and linguistic variations in generated text, while human evaluation remains costly, subjective, and difficult to scale. Building on our previous work introducing E-CONAN, a semantic evaluation framework initially developed for text simplification, this study extends the framework to a broader range of generative language tasks and investigates its applicability across different languages. E-CONAN leverages Large Language Models for Textual Entailment (TE) to assess semantic consistency between generated outputs and their corresponding reference texts. Based on this approach, the framework provides two complementary evaluation metrics: Logical Semantic Accuracy, a binary metric designed for assessing the semantic quality of generated outputs in production environments, and Soft Lo
    
[^59]: 兜底优先：推理拒绝服务防御的实证失效模式与确定性上限的作用

    Backstop First: Empirical Failure Modes of Reasoning-DoS Defenses and the Role of Deterministic Caps

    [https://arxiv.org/abs/2612.50211](https://arxiv.org/abs/2612.50211)

    该论文提出“兜底优先”设计原则，主张先通过确定性思考上限与答案储备约束每个请求的最坏情况输出以防御推理拒绝服务攻击，再在上限内部添加轻量级启发式监视器以提升效率。

    

    大型推理模型通过延长的思维链来解决复杂问题。然而，可变长度的解码使服务系统暴露于推理拒绝服务攻击之下，此类攻击利用仅包含提示的输入来膨胀token使用量并阻塞并发批次。现有的缓解措施涵盖六种范式，包括提前退出监视器、推理前路由与提示审计、外部轨迹审计器、激活引导、长度感知对齐以及确定性思考预算。然而，在确定性上限就位之后，启发式监视器还能带来什么增益，或者为什么独立的替代方案在攻击下会失效，目前仍不清楚。通过对来自两个模型家族的三个开源权重大型推理模型进行研究，我们建立了“兜底优先”的设计原则：首先利用确定性思考上限和专用的答案储备来约束每个请求的最坏情况输出，然后在上限内部添加轻量级启发式监视器，严格用于提升效率。

    arXiv:2612.50211v1 Announce Type: cross  Abstract: Large Reasoning Models (LRMs) solve complex problems through extended chains of thought. However, variable-length decoding exposes serving systems to Reasoning Denial-of-Service (Reasoning-DoS) attacks, where prompt-only inputs inflate token usage and stall concurrent batches. Existing mitigations span six paradigms, including early-exit monitors, pre-reasoning routing and prompt auditing, external trajectory auditors, activation steering, length-aware alignment, and deterministic thinking budgets. Yet it remains unclear what heuristic monitors add once a deterministic cap is in place, or why standalone alternatives break down under attack. Across three open-weight LRMs from two model families, we establish a Backstop-First design principle: first bound worst-case per-request output with a deterministic thinking cap and a dedicated answer reserve, then add lightweight heuristic monitors inside the cap strictly for efficiency. Under sta
    
[^60]: SecondLook：视觉语言模型生成的放射学报告的事后自验证

    SecondLook: Post-Hoc Self-Verification of Radiology Reports Generated by Vision-Language Models

    [https://arxiv.org/abs/2612.50182](https://arxiv.org/abs/2612.50182)

    该论文提出SecondLook事后自验证方法，在报告生成后利用同一模型的三种信号（该发现类型的历史表现、全新上下文的是/否复核、写作不确定性）对每个阳性发现进行验证，在不损失召回率的情况下显著降低大型视觉语言模型生成放射学报告中的无支持发现率。

    

    大型视觉语言模型（LVLM）经常报告参考报告中不支持的发现。解码方法通过在生成过程中对比真实图像与扰动图像来应对这一问题，但我们发现这种对比在命名发现的词语处接近随机水平（AUROC 0.53），而在其前面的限定词（如“轻度”）处更强（0.66）。因此，我们提出SecondLook，它在生成之后利用同一模型的三个信号对每个 affirmed（阳性陈述）的发现进行验证：模型在该发现类型上的过往记录、一次全新上下文的是/否复核，以及其写作不确定性，并在约1,000份标注报告上进行组合。在所有发现上测量时，它将MedGemma在IU-Xray上的无支持发现率从51.9%降至43.4%，在五个解码器的基础上额外降低5.5-8.5个百分点，召回率损失最多0.6个百分点；在CheXpert Plus上，五个解码器中有四个取得显著降低（0.9-1.5个百分点）。这一收益的大部分来自针对模型经常出错的那类发现（原文在此处截断）。

    arXiv:2612.50182v1 Announce Type: new  Abstract: Large vision-language models (LVLMs) often report findings unsupported by the reference report. Decoding methods counter this by contrasting the real and a perturbed image during generation, but we find this contrast is at chance at the word naming the finding (AUROC 0.53) and stronger at preceding qualifiers such as "mild" (0.66). Therefore, we propose SecondLook, which verifies each affirmed finding after generation using three signals from the same model: its track record on that finding type, a fresh-context yes/no re-check, and its writing uncertainty, combined on about 1,000 labelled reports. Measured over all findings, it lowers MedGemma's unsupported-finding rate on IU-Xray from 51.9% to 43.4%, by 5.5-8.5 points on top of five decoders, at a recall cost of at most 0.6 points; on CheXpert Plus, reductions are significant on four of five decoders (0.9-1.5 points). Most of this gain comes from targeting finding types the model often
    
[^61]: 在基于大语言模型的预测性维护故障诊断中定位数值失效模式：跨模型的步骤级评估

    Localizing Numerical Failure Modes in Large Language Model-Based Fault Diagnosis for Predictive Maintenance: A Step-Level Evaluation Across Models

    [https://arxiv.org/abs/2612.50131](https://arxiv.org/abs/2612.50131)

    本研究提出五阶段瀑布式验证框架，在推理步骤级别定位LLM故障诊断中的数值错误来源，发现诊断错误主要集中于计算阶段，并随算术复杂度呈梯度分布。

    

    大语言模型（LLM）越来越多地被提议作为工业自动化中的诊断助手，但它们执行确定性物理规则的能力在推理步骤层面仍未得到充分评估。本研究利用AI4I 2020基准数据集进行细粒度故障诊断，该数据集涵盖五种具有不同算术复杂度的机器失效模式。我们提出了一个五阶段瀑布式验证框架：规则覆盖、数值提取、计算、阈值比较和诊断汇总，以识别生成式模型中诊断错误的最早来源。研究在四种逐步增强的提示条件下评估了两种高性价比模型GPT-4o-mini和Gemini 2.5 Flash；Llama 3.3 70B和GPT-5.6 Luna在仅规则条件下提供了跨模型验证。结果表明，诊断错误主要局限于计算阶段，并遵循算术复杂度梯度分布。

    arXiv:2612.50131v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly proposed as diagnostic assistants in industrial automation, yet their ability to execute deterministic physical rules remains insufficiently evaluated at the reasoning-step level. This study addresses fine-grained fault diagnosis using the AI4I 2020 benchmark dataset, covering five machine failure modes with differing arithmetic complexity. We propose a five-stage waterfall verification framework: rule coverage, value extraction, computation, threshold comparison, and diagnostic compilation, to identify the earliest source of diagnostic errors in generative models. Two cost-effective models, GPT-4o-mini and Gemini 2.5 Flash, are evaluated under four progressively augmented prompt conditions; Llama 3.3 70B and GPT-5.6 Luna provide cross-model validation under the rules-only condition. Diagnostic errors are mainly confined to the computation stage and follow an arithmetic complexity gradient.
    
[^62]: 在尝试之前教会大语言模型知道自己不知道什么

    Teaching LLMs to Know What They Don't Know Before They Try

    [https://arxiv.org/abs/2612.50123](https://arxiv.org/abs/2612.50123)

    该论文提出RLCC训练框架，通过证明为恰当评分规则的组级L1置信度奖励，教会大语言模型在生成解答之前先准确评估自己解决问题的可能性，从而实现置信度校准。

    

    大语言模型（LLM）经常产生看似自信却错误的答案，尤其是在经过强化学习（RL）后训练之后。现有的置信度校准方法要么需要代价高昂的重复采样，要么将置信度估计与答案生成耦合在一起，限制了其实际适用性。在本文中，我们提出了带置信度校准的强化学习（RLCC），这是一个训练框架，教会大语言模型在推理的同时产生良好校准的置信度分数。我们的关键洞察是：大语言模型可以学会在生成任何解答之前评估自己解决该问题的可能性——正如人类在初读问题时便能形成直觉判断一样。我们引入了组级别的L1置信度奖励，并证明它是一种恰当的评分规则，从而保证如实报告置信度是最优策略。通过对置信度位置（置于答案之前还是之后）的系统性研究……

    arXiv:2612.50123v1 Announce Type: new  Abstract: Large language models (LLMs) frequently produce confident yet incorrect answers, particularly after reinforcement learning (RL) post-training. Existing confidence calibration methods either require costly repeated sampling or couple confidence estimation with answer generation, limiting their practical applicability. In this paper, we propose Reinforcement Learning with Confidence Calibration (RLCC), a training framework that teaches LLMs to produce well-calibrated confidence scores alongside their reasoning. Our key insight is that LLMs can learn to assess their likelihood of solving a problem before generating any solution---mirroring the human ability to form an intuitive judgment upon first reading a question. We introduce a group-level L1 confidence reward and prove it is a proper scoring rule, guaranteeing that truthful confidence reporting is optimal. Through a systematic study of confidence placement---before versus after the ans
    
[^63]: FD-ToolBench：面向实时工具调用与异步结果传递的全双工语音智能体基准测试

    FD-ToolBench: Benchmarking Full-Duplex Voice Agents Across Live Tool Calling and Asynchronous Result Delivery

    [https://arxiv.org/abs/2612.50110](https://arxiv.org/abs/2612.50110)

    提出了FD-ToolBench统一基准，通过1,420个实时对话场景首次对全双工语音智能体在实时工具调用和异步结果传递全生命周期中的七项核心决策进行联合评估，揭示了现有智能体在两个阶段间的显著能力差距及不同架构的独特失败模式。

    

    语音模型的最新进展使全双工语音智能体能够在持续对话中使用外部工具。随着对话的进行，智能体必须在工具调用和结果传递的整个生命周期中做出实时决策。然而，现有的基准测试大多只评估该过程的单个方面。为了填补这一空白，我们提出了全双工工具基准，这是一个包含1,420个实时对话场景的统一基准，涵盖了实时工具调用和异步结果传递中的七项核心决策。我们的评估框架在每个阶段同时评估任务正确性和交互时机。对十一个商业和开源智能体的实验揭示了两个阶段之间的显著能力差距，以及不同智能体架构各自独特的失败模式。这些发现突显了在整个交互过程中评估全双工语音智能体的重要性。

    arXiv:2612.50110v1 Announce Type: new  Abstract: Recent advances in speech models have enabled full-duplex voice agents to use external tools during ongoing conversations. As the dialogue continues, agents must make real-time decisions throughout the full lifecycle of tool calling and result delivery. However, existing benchmarks largely evaluate individual aspects of this process. To address this gap, we introduce the Full-Duplex Tool Bench (FD-ToolBench), a unified benchmark comprising 1,420 real-time dialogue scenarios. It covers seven core decisions across live tool calling and asynchronous result delivery. Our evaluation framework jointly assesses task correctness and interaction timing at each stage. Experiments with eleven commercial and open-source agents reveal substantial capability gaps between the two stages and distinct failure patterns across agent architectures. These findings highlight the importance of evaluating full-duplex voice agents throughout the entire interacti
    
[^64]: 当盲审一无所获时，被抑制的大语言模型行为仍可能存在

    Suppressed LLM Behaviors Can Remain When Blind Audits Find Nothing

    [https://arxiv.org/abs/2612.50109](https://arxiv.org/abs/2612.50109)

    研究发现，被微调抑制的大语言模型行为即使在盲审中无法被察觉也依然存在于模型中，因为这些模型比从未拥有过该行为的对照模型用更少的训练步骤就重新学会了被抑制的习惯。

    

    通过微调来抑制语言模型的不良行为，可以在不移除该行为的情况下将其隐藏。本研究探讨了一个问题：在事先不知道要寻找什么的情况下进行的盲审，是否仍能发现被抑制的行为。研究测试了多种用于此类审计的工具。这些工具收集模型生成的文本以及从其激活值中解码出的标记。基于这些材料，另一个语言模型会针对被审计模型被训练去做的事情写出假设。研究将六种无害的习惯植入Qwen3-14B模型中，每种习惯都由一个标记显示（例如"TL;DR"标签），然后对这些习惯进行抑制，至少使其在回答普通提示时几乎从不出现该标记。盲审在某些情况下发现了被抑制的习惯，而在其他情况下则没有，结果取决于审计的方式和抑制的程度。然而这些行为依然存在：在所有情况下，该模型都比从未拥有过该习惯的对照模型用更少的训练步骤重新学会了其习惯。

    arXiv:2612.50109v1 Announce Type: cross  Abstract: Suppressing an undesirable behavior of a language model by fine-tuning can hide the behavior without removing it. This study asks whether a blind audit, conducted without knowing in advance what to look for, still finds a suppressed behavior. Several tools for such audits were tested. They collect a model's generated text and tokens decoded from its activations. From this material, another language model writes hypotheses about what the audited model was trained to do. Six harmless habits, each shown by a marker such as the label "TL;DR", were implanted into Qwen3-14B and suppressed at least until answers to ordinary prompts almost never carried the marker. Blind audits found a suppressed habit in some cases and not in others, depending on how the audit was done and on the degree of suppression. Yet the behaviors remained: in every case, the model relearned its habit in fewer training steps than a control model that never had it. These
    
[^65]: 用于语言模型推理修复的激活编程

    Activation Programming for Reasoning Repair in Language Models

    [https://arxiv.org/abs/2612.50108](https://arxiv.org/abs/2612.50108)

    提出激活编程（AP）方法，利用输出扰动探测和梯度加权定位关键神经元，并在冻结模型做出选择前施加偏移量来修复反复出现的推理错误，同时发现简单的“逗号+换行”token即可复现大部分修复效果。

    

    一种反复出现的推理错误可能在每个输入上需要不同的token来纠正。激活编程使用输出扰动探测，根据两个候选token之后神经元的激活差异进行排序，并按logit差距的梯度加权。AP在冻结模型做出选择之前的一个位置施加带符号的偏移量。在48个新的SQL模式上，八个固定偏移量将Qwen2.5-Coder的正确查询从7个提高到16个，而直接提供所需token时为17个。为了测试该编辑在模型选择之后改变了什么，我们分别在有编辑和无编辑的情况下重放每个候选结果。在240个新的Tulu SQL请求上，复制AP的换行符重现了59个修复中的21个；而提供一个单一的“逗号加换行”token重现了54个修复，总体获得165个正确查询，与AP的167个相当。在另一项针对240个MATH问题的密集转向研究中，同时测试原生开头与转向后的开头，提高了检测到评分变化的问题数量。

    arXiv:2612.50108v1 Announce Type: new  Abstract: A recurring reasoning error can require a different token on each input. Activation Programming (AP) uses Output Perturbation Probing to rank neurons by their activation differences after two candidate tokens, weighted by the gradient of the logit gap. AP applies signed offsets one position earlier, before the frozen model chooses. On 48 new SQL schemas, eight fixed offsets raised correct Qwen2.5-Coder queries from seven to 16, compared with 17 when we supplied the required token. To test what the edit changes after the choice, we replay each candidate with and without the edit. On 240 new Tulu SQL requests, copying AP's newline reproduced 21 of 59 repairs. Supplying a single comma-plus-newline token reproduced 54 and gave 165 correct queries overall against 167 for AP. In a separate study of dense steering on 240 MATH problems, testing the native opening as well as the steered one raised the number of problems with a detected grade chan
    
[^66]: 模型能判断两个发现是否来自同一项研究吗？基于SciLineage评估科学证据综合能力

    Can Models Tell When Two Findings Share a Study? Evaluating Scientific Evidence Synthesis with SciLineage

    [https://arxiv.org/abs/2612.50092](https://arxiv.org/abs/2612.50092)

    本文提出涵盖五个学科、包含2,254个问题的SciLineage基准，评估大语言模型能否识别来自同一研究的多个发现并正确分组引用，发现现有模型普遍将同源发现误归为不同研究，并进一步提出EviGrove方法，通过跟踪每项研究内部的发现并核对各报告新增内容后再选择引用，显著提升了引用准确性（81.76%对46.69%）。

    

    一项试验及其后续研究可能获得两次引用，但其证据却来自同一项研究。大型语言模型能否同时保留这两个发现并识别它们的共同来源？我们提出了SciLineage，这是一个涵盖五个学科、包含2,254个问题的基准，它将每个所需发现与其支持性段落和底层研究相关联。我们要求四个模型对发现进行引用并按研究对其进行分组。当一份报告为现有研究添加了一项观察时，2,125个直接问答答案引用了这两个发现，且每个发现各带一个研究ID。在获得完美引用分数的734个答案中，652个（88.8%）将这些发现分配给了不同的研究。我们提出了EviGrove方法，它跟踪每项研究内部的发现，并在选择引用之前检查每份报告新增的内容。在提供段落的情况下，EviGrove在81.76%的重复类答案中正确引用了原始发现而不引用其复述版本，相比之下聚焦问答方法仅为46.69%。当第二份报告添加了一个新发现时，EviGrov...

    arXiv:2612.50092v1 Announce Type: new  Abstract: A trial and its follow-up can warrant two citations while contributing evidence from a single study. Can large language models preserve both findings and recognize their common origin? We introduce SciLineage, a benchmark of 2,254 questions across five disciplines that links each required finding to its supporting passages and underlying study. We asked four models to cite and group findings by study. When a report added an observation to an existing study, 2,125 Direct QA answers cited both findings with one study ID each. Of the 734 that earned perfect citation scores, 652 (88.8%) assigned the findings to different studies. We propose EviGrove, which tracks findings within each study and checks what each report adds before selecting citations. With passages supplied, EviGrove cited the original finding without its retelling in 81.76% of Repeat answers, compared with 46.69% for Focused QA. When the second report added a finding, EviGrov
    
[^67]: 基于冲突诱发犹豫的推理型RAG中仅预填充阶段的推理成本攻击与防御

    Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation

    [https://arxiv.org/abs/2612.50090](https://arxiv.org/abs/2612.50090)

    该论文提出从预填充阶段激活中提取两个近乎正交的“冲突诱发犹豫”（CIH）方向，无需解码完整响应或长度监督，即可在推理型RAG中预测并引导由注入段落引发的过长思维链，实现对推理成本攻击的跨模型攻击与防御。

    

    检索增强生成使推理型语言模型能够回答知识密集型查询，但它也引入了一个推理成本攻击面：单条注入的段落即可诱发过长的思维链。现有的隐蔽成本攻击需要在奖励评估期间解码完整响应来优化段落，使训练时间与输出长度直接耦合。我们研究了能否在解码开始之前，从预填充激活中读取扩展推理的信号。通过在一个开放权重代理模型上进行长度匹配的事实矛盾与深思式风格对比，我们提取出两个近乎正交的冲突诱发犹豫（Conflict-Induced Hesitation, CIH）方向。沿这些方向进行正向引导可以在留出的推理查询上扩展响应长度，且其预填充投影在五个未见过的前沿目标模型上，无需任何长度监督即可与相对于干净文本的输出长度变化相关。

    arXiv:2612.50090v1 Announce Type: cross  Abstract: Retrieval-Augmented Generation (RAG) enables reasoning language models to answer knowledge-intensive queries, but it also introduces an inference-cost attack surface in which a single injected passage induces excessively long chains of thought. Existing stealthy cost attacks optimize passages by decoding full responses during reward evaluation, coupling training time directly to output length. We investigate whether signals of extended reasoning can instead be read from prefill activations before decoding begins. From length-matched factual-contradiction and deliberative-style contrasts on an open-weight proxy model, we extract two nearly orthogonal Conflict-Induced Hesitation (CIH) directions. Positive steering along these directions expands response length on held-out reasoning queries, and their prefill projections correlate with clean-relative output-length shifts across five unseen frontier target models without length supervision
    
[^68]: 将分歧转化为监督：在线策略自蒸馏中的截断Token抑制

    Turning Disagreement Into Supervision: Clipped-Token Suppression in On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.50068](https://arxiv.org/abs/2612.50068)

    本文发现在线策略自蒸馏中截断更新的增益主要来自对高熵位置截断Token的抑制而非偏好匹配，并证明学生熵约束了抑制强度，从而将师生分歧转化为无需参考解的有效监督信号。

    

    在线策略自蒸馏（OPSD）通常为教师模型提供参考解的特权访问。那么在没有参考解的情况下，学生模型如何提升？逐点截断将师生分歧转化为监督信号，在初始分歧较强时往往比前向KL散度表现更好。我们将截断更新分解为截断Token抑制和其余Token之间的偏好匹配两个部分。尽管教师为截断Token分配的概率高于学生，但抑制会降低它们的logits。在带有中性文本的最短路径任务上，仅在原本被掩码的位置恢复抑制就能使Qwen3-4B-Instruct-2507的准确率提升8.4个百分点，而仅恢复偏好匹配只带来0.5个百分点的提升。因此，仅凭抑制就能恢复截断带来的大部分早期收益。我们证明了学生熵在每个位置上约束了抑制强度。Token级分析表明，抑制集中在高熵位置……

    arXiv:2612.50068v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) typically gives the teacher privileged access to a reference solution. How can students improve without one? Pointwise clipping turns teacher--student disagreement into supervision, outperforming forward KL more often under stronger initial disagreement. We decompose clipped updates into clipped-token suppression and preference matching among the remaining tokens. Although the teacher assigns clipped tokens higher probabilities than the student does, suppression lowers their logits. On Shortest Path with neutral text, restoring suppression alone at otherwise masked positions raises Qwen3-4B-Instruct-2507 accuracy by 8.4 percentage points, versus 0.5 for preference matching alone. Suppression alone thus recovers most of clipping's early gains. We prove that student entropy bounds suppression strength at each position. Token-level analysis shows that suppression concentrates at high-entropy positions and 
    
[^69]: 基于玻恩机的目标导向语言生成

    Goal-Directed Language Generation with Born Machines

    [https://arxiv.org/abs/2612.50056](https://arxiv.org/abs/2612.50056)

    提出量子启发的BornGuide框架，利用玻恩机的干涉表示能力和无固定顺序的条件化机制，通过统一的前瞻评分使当前文本生成能够同时兼顾未来的硬约束与软偏好。

    

    可控语言生成，即生成满足明确要求的流畅文本的能力，是可靠人工智能的一项基础能力。对自回归语言模型而言，预判这些要求颇具挑战性，因为可能的未来续写空间会呈指数级增长。我们提出了BornGuide——一个量子启发的目标导向语言生成框架，它利用了玻恩机的两个互补特性。其一，复振幅之间的干涉增强了其表示能力，使其能够进行富有表现力的概率建模。其二，其联合态表示支持在不受推理顺序或方向约束的情况下进行条件化，从而让关于多个未来需求的信息能够引导当前决策。我们通过一个统一的玻恩机前瞻评分来利用这些特性，以同时处理硬约束与软偏好，并配合高效的回溯……（原文摘要在此处被截断）

    arXiv:2612.50056v1 Announce Type: new  Abstract: Controllable language generation, the ability to produce fluent text that satisfies explicit requirements, is a fundamental capability for reliable artificial intelligence. Anticipating these requirements is challenging for autoregressive language models because the space of possible future continuations grows exponentially. We introduce BornGuide, a quantum-informed framework for goal-directed language generation that exploits two complementary properties of Born machines. First, interference between complex amplitudes enriches their representational power, enabling expressive probabilistic modeling. Second, their joint-state representation supports conditioning without a prescribed order or direction of inference, allowing information about multiple future requirements to guide present decisions. We harness these properties through a unified Born-machine lookahead score for hard constraints and soft preferences, with an efficient backw
    
[^70]: 语言模型人格角色在人与情境动态减弱的情况下仍能表达特质

    Language model personas express traits despite attenuated person-situation dynamics

    [https://arxiv.org/abs/2612.50055](https://arxiv.org/abs/2612.50055)

    该研究发现，语言模型提示的人格角色虽能表达可识别的特质差异，但其人格状态分布更狭窄、更具社会期望性，且个体特异性的情境反应性明显减弱，无法像人类那样再现稳定的人-情境动态。

    

    大语言模型越来越多地被用作行为和社会研究中的合成参与者与人类代理，但通过提示生成的人格角色是否能在不同情境中再现稳定的个体特异性反应仍不清楚。在此，我们对来自七个语言模型家族的11个模型变体、每个变体600个基于身份的人格角色，与622名人类参与者在62个匹配情境中的表现进行了比较。结果显示，提示的人格角色能够表达可识别的特质差异，但其人格状态占据状态空间中更狭窄且在描述上更具社会期望性的区域；在大多数模型中，其情境-状态组织表现出更强的特质模块化特征；同时，其个体特异性的情境反应性有所减弱。在一个开放权重模型中，特质信息仍然可以被解码，但几乎不存在依赖于情境的重新配置；此外，扰动与特质相关的稀疏特征所产生的选择性效应并不比匹配的随机特征对照组更强。

    arXiv:2612.50055v1 Announce Type: new  Abstract: Large language models are increasingly used as synthetic participants and human proxies in behavioural and social research, but whether prompted personas reproduce stable person-specific responses across situations remains unclear. Here we compare 600 identity-based personas for each of 11 model variants spanning seven language model families with 622 human participants across 62 matched situations. Prompted personas express recognisable trait differences, yet their personality states occupy a narrower and descriptively more socially desirable region of state space, show more trait-modular situation-state organisation in most models, and exhibit attenuated person-specific situational reactivity. In an open-weight model, trait information remains decodable but shows little situation-dependent reconfiguration, while perturbing trait-associated sparse features produces no more selective effects than matched random-feature controls. These fi
    
[^71]: 掩码扩散语言模型中隐藏的分词代价

    Hidden Tokenization Tax in Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.50054](https://arxiv.org/abs/2612.50054)

    该研究揭示了掩码扩散语言模型中的“隐藏分词代价”：训练与推理之间词内依赖可见性的错配是并行重建与顺序重建损失差距的主要来源，且更细粒度的分词会进一步扩大这一差距。

    

    掩码扩散语言模型通过揭示被掩码的词元来生成文本，通常一次揭示多个。同时揭示的词元之间可能存在强相互依赖关系，尤其是当它们属于同一个单词时。我们研究了分词如何塑造这些依赖关系，并将单词识别为依赖组。与在置信度、精确词元距离和解码状态上相匹配的跨词词元对相比，揭示词内词元对其“搭档”词元预测损失的降低幅度更大。在训练期间，独立的掩码操作常常使单词部分可见，模型学会了利用这些片段。相比之下，在推理期间，按置信度排序的oracle重建倾向于让单词要么完全可见，要么完全被掩码。更细粒度的分词会扩大这种不匹配，并增加并行重建与顺序重建之间的损失差距，其中错失的词内条件依赖是这一差距的最大组成部分。受此启发，我们测试了一种简单的……

    arXiv:2612.50054v1 Announce Type: cross  Abstract: Masked diffusion language models generate text by revealing masked tokens, often several at once. Tokens revealed together can strongly depend on one another, especially when they belong to the same word. We study how tokenization shapes these dependencies and identify words as dependency groups. Revealing one token reduces the prediction loss of its partner more for within-word pairs than for cross-word pairs matched on confidence, exact token distance, and decoding state. During training, independent masking often leaves words partially visible, and models learn to use these fragments. In contrast, during inference, confidence-ordered oracle reconstruction tends to leave words either fully visible or fully masked. Finer tokenization widens this mismatch and increases the loss gap between parallel and sequential reconstruction. Missed within-word conditioning is the largest component of this gap. Motivated by this, we test a simple ru
    
[^72]: ReportCLIP：从完整和部分放射学报告中学习3D脑部MRI表征

    ReportCLIP: Learning 3D Brain MRI Representations from Full and Partial Radiology Reports

    [https://arxiv.org/abs/2612.50052](https://arxiv.org/abs/2612.50052)

    ReportCLIP通过对放射学报告进行句子重排序、附加印象部分以及采样非模板发现子集来构建完整与部分报告视图，直接训练整个检查级别的3D脑部MRI嵌入，将报告检索首位命中率从基线的15.4%提升至25.0%。

    

    面向3D脑部MRI的视觉-语言模型通常将每次检查与一份固定的报告文本进行对齐，且不会对单个影像学发现提供直接监督。然而，一份放射学报告会列出跨不同序列的多个独立发现，因此重新排序后的报告和单个发现的句子依然是该检查的有效描述。我们提出了ReportCLIP，它直接在报告的完整视图和部分视图上训练整个检查级别的MRI嵌入。报告视图采样在每一步通过重新排列句子并可选地附加“印象（Impression）”部分来抽取新的完整报告视图。由于反复出现的正常解剖描述句子无法标识具体检查，且不同报告间共享的发现会在批次内造成假负样本，部分报告对齐方法会采样非模板化的“发现（Findings）”子集，并排除其报告中包含这些发现的批次负样本。在MR-RATE测试集划分上，ReportCLIP在25.0%的完整报告中将正确检查排在首位，而最佳基线在相同检查上仅为15.4%。

    arXiv:2612.50052v1 Announce Type: new  Abstract: Vision-language models for 3D brain MRI typically align each study with one fixed report text and give no direct supervision for individual findings. Yet a radiology report lists distinct findings across sequences, so reordered reports and single finding sentences remain valid descriptions of the exam. We propose ReportCLIP, which trains one whole-study MRI embedding directly on full and partial views of its report. Report View Sampling draws a new full-report view at every step by reordering sentences and optionally appending Impression. Because recurring normal-anatomy sentences identify no study and shared findings create batch false negatives, Partial-Report Alignment samples non-template Findings subsets and excludes batch negatives whose reports contain them. On the MR-RATE test split, ReportCLIP ranks the correct study first for 25.0% of full reports, against 15.4% for the best baseline on the same studies. Longer context, 3D augm
    
[^73]: 使用大语言模型从社交媒体中提取和标准化疫苗反应

    Extraction and Standardisation of Vaccine Reactions from Social Media Using Large Language Models

    [https://arxiv.org/abs/2612.50026](https://arxiv.org/abs/2612.50026)

    本文提出了一个结合大语言模型提取与固定逻辑映射（精确词汇查找、SapBERT嵌入相似度及SNOMED CT后备）的流程，可从多个社交媒体平台提取疫苗不良事件并标准化映射至MedDRA词典，最低级别术语准确率达79.1%。

    

    社交媒体为疫苗安全监测提供了一个补充数据来源，能够以口语化的语言捕捉第一人称的不良事件报告。我们提出了一个处理流程，从社交媒体帖子中提取疫苗不良事件描述及其规范化的临床版本，并将它们映射到监管活动医学词典。该流程的固定逻辑映射阶段结合了精确词汇查找和SapBERT嵌入相似度匹配，并以SNOMED CT作为后备方案，且无需修改即可与任何提取模型配合使用。我们在来自Reddit、Bluesky、YouTube和X平台的疫苗相关帖子上，将商业模型（GPT-5 Nano）与两个可本地部署的开源权重模型（Llama 3.1-8B、Qwen 2.5-7B）进行了比较。在一项映射评估中，专家对2,123个独特规范化反应中分层重加权抽取的283个样本进行了核查并对照其来源帖子，结果显示最低级别术语（LLT）的准确率为79.1%，首选术语（PT）的准确率为89.4%。

    arXiv:2612.50026v1 Announce Type: new  Abstract: Social media offers a complementary source for vaccine safety surveillance, capturing first-person adverse event reports in colloquial language. We present a pipeline that extracts vaccine adverse event mentions from social media posts, together with normalised clinical versions of each reaction, and maps these to the Medical Dictionary for Regulatory Activities (MedDRA). A fixed-logic mapping stage combines exact lexical lookup and SapBERT embedding similarity, with a SNOMED CT fallback, and works unchanged with any extraction model. We compared a commercial model (GPT-5 Nano) with two locally deployable open-weight models (Llama 3.1-8B, Qwen 2.5-7B) on vaccine-related posts from Reddit, Bluesky, YouTube and X. A mapping evaluation, in which an expert checked a stratified, reweighted sample of 283 of the 2,123 unique normalised reactions against their source posts, found 79.1% accuracy at the Lowest Level Term (LLT) and 89.4% at the Pre
    
[^74]: RadCoG：基于发现共现图诊断胸部X光报告生成器

    RadCoG: Diagnosing Chest X-Ray Report Generators with a Finding Co-Occurrence Graph

    [https://arxiv.org/abs/2612.50016](https://arxiv.org/abs/2612.50016)

    本文提出RadCoG诊断指标，利用发现共现图将报告评估分解为两个分数，分别量化遗漏共现发现配对（RadCoG-Rec）和在常见发现旁误报罕见发现（RadCoG-Assoc）的问题，揭示了所有测试模型都更常遗漏罕见配对且频繁误加罕见发现。

    

    用于胸部X光报告生成的现有自动评估指标仅返回一个总体分数，这掩盖了生成器是否会遗漏共现的发现，或因关联而误添加罕见的发现。我们提出了RadCoG，一种语料库级别的诊断性指标，它通过一个确定性的属性感知抽取器将报告映射到基于训练标签构建的共现图上。该指标输出两个分数：RadCoG-Rec衡量对关联配对的属性感知恢复能力，RadCoG-Assoc衡量在常见伴随发现旁避免误报罕见发现的能力。实验表明：删除罕见发现会使RadCoG-Rec降至0.333；在常见伴随发现旁添加罕见发现会使RadCoG-Assoc降至0.069（而随机添加情况下为1.000）；在标签数量固定的情况下，跨研究交换错误会使两个分数分别从0.462变为0.734、从0.064变为1.000，而此时Macro-F1保持不变。在两个数据集共六个视觉-语言模型的评估中，所有模型在各种阈值设置下遗漏罕见发现配对的频率都高于常见配对，且每个数据集中有五个模型更频繁地误添加罕见发现。

    arXiv:2612.50016v1 Announce Type: new  Abstract: Automatic metrics for chest X-ray report generation return one overall score, hiding whether a generator misses co-occurring findings or adds rare findings by association. We introduce RadCoG, a corpus-level diagnostic metric that maps reports onto a training-label co-occurrence graph with a deterministic attribute-aware extractor. It returns RadCoG-Rec for attribute-aware recovery of linked pairs and RadCoG-Assoc for avoidance of false rare findings beside common companions. Rare-finding deletion lowers RadCoG-Rec to 0.333, companion rare additions lower RadCoG-Assoc to 0.069 versus 1.000 under random additions, and swapping errors across studies at fixed label counts shifts the two scores from 0.462 to 0.734 and from 0.064 to 1.000 at identical Macro-F1. Across six vision-language models on two cohorts, every model misses rare pairs more often than common pairs across threshold settings, and five per cohort add rare findings more often
    
[^75]: 混合精度KV缓存量化中，校准数据对静态键通道选择是否重要？

    Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?

    [https://arxiv.org/abs/2612.50015](https://arxiv.org/abs/2612.50015)

    该研究证明混合精度KV缓存量化中的静态键通道选择对校准数据领域具有很强鲁棒性——即使校准文本与目标领域不匹配，模型困惑度几乎不受影响，但随机选择通道则会显著损害性能。

    

    大语言模型将过去token的键和值存储在KV缓存中，该缓存可以被压缩到每个存储数值2比特。混合精度方法保留少数键通道为4比特，而离线方法会根据一段校准文本一次性选定这些通道。我们提出疑问：这段校准文本是否必须与模型后续处理的文本相匹配？如果不匹配，原因是什么？我们在网络文本、代码、数学、对话和随机token上对三个小型指令微调模型进行了校准实验。与在网络文本上校准相比，在其他领域校准时，4比特通道中有5-13%会发生变化，而在随机token上校准时变化达22-26%。然而困惑度几乎不变。在最大预算下，用与测试相同的领域进行校准，9个模型-领域组合中有8个的困惑度与网络文本校准结果相差不超过±0.5%。但这种鲁棒性并不意味着任意通道都能起作用，因为随机选择通道会使困惑度增加2.7-12.5%并降低准确率。

    arXiv:2612.50015v1 Announce Type: cross  Abstract: Large language models store the keys and values of past tokens in a KV cache, which can be compressed to 2 bits per stored number. Mixed-precision methods keep a few key channels at 4 bits, and an offline method chooses these channels once, from a calibration text. We ask whether this text must match the text the model will later process, and if not, why. We calibrate three small instruction-tuned models on web text, code, mathematics, dialogue and random tokens. Compared with calibration on web text, 5-13% of the 4-bit channels change when we calibrate on another domain, and 22-26% when we calibrate on random tokens. Perplexity rarely changes. At the largest budget, calibrating on the domain used for testing gives perplexity within +/-0.5% of calibrating on web text for 8 of 9 model-domain combinations. This robustness does not mean that any channels would work, because random channels increase perplexity by 2.7-12.5% and lower accura
    
[^76]: OARS-KV：面向混合精度KV缓存量化的输出感知排序与查询感知静态分配方法

    OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization

    [https://arxiv.org/abs/2612.50003](https://arxiv.org/abs/2612.50003)

    OARS-KV是一种无需在线评分的混合精度KV缓存量化方法，通过新的输出感知分数ERS离线选出每层需保留4比特的关键通道，在2比特量化下以极小的额外比特开销显著减少精度损失。

    

    将键值缓存量化到2比特可以为大语言模型（LLM）节省内存，但会损失精度。我们提出OARS-KV（输出感知排序与查询感知静态分配），这是一种混合精度方法，它将少数关键通道保持在4比特，并在离线阶段用单个掩码固定这些通道，因此无需在线评分。OARS-KV使用一种新的输出感知分数ERS对每层内的通道进行排序，并利用现有的查询感知分数来确定每层需要保留的通道数量。受控实验表明，大部分增益来自所选择的通道本身。由于局部输出误差相似的选择可能使困惑度朝相反方向变化，我们基于损失变化中不需要未来token的部分构建了ERS。我们在相同比特预算下，在三个1-1.7B规模的模型系列、两个语料库以及旋转位置编码前后的键上，与已发表的方法进行了对比测试。在每个键元素额外0.19比特的开销下，它（摘要在此处截断）

    arXiv:2612.50003v1 Announce Type: cross  Abstract: Quantizing the key-value (KV) cache to 2 bits saves memory in large language models (LLMs) but costs accuracy. We propose OARS-KV (Output-Aware Ranking with Query-Aware Static Allocation), a mixed-precision method that keeps a few key channels at 4 bits and fixes them offline in one mask, so it requires no online scoring. OARS-KV ranks the channels within each layer with a new output-aware score, ERS, and takes the number of channels per layer from an existing query-aware score. Controlled experiments show that most of the gain comes from which channels are chosen. We build ERS from the part of the loss change that does not need the next tokens, because selections with similar local output error can move perplexity in opposite directions. We test OARS-KV at equal bits against published methods on three 1-1.7B model families, two corpora, and keys before and after rotary position embedding (RoPE). At 0.19 extra bits per key element, it 
    
[^77]: ABForge：从验证目标到受控消融设计，推进大语言模型的实验推理能力

    ABForge: Advancing Experimental Reasoning in LLMs from Verification Targets to Controlled Ablation Design

    [https://arxiv.org/abs/2612.49973](https://arxiv.org/abs/2612.49973)

    本文提出ABForge后训练框架，将消融实验设计形式化为消融目标识别与消融实验合成两个任务，通过生成器-审计者循环合成推理轨迹并训练出ABForge-8B模型，同时发布了包含1000个专家标注实例的Ablation-Eval基准。

    

    消融研究用于检验一个方法的哪些组成部分对其结果负责。设计消融研究需要两个决策：测试什么，以及如何通过只改变目标因素的受控比较来进行测试。我们将这些决策形式化为两个任务——消融目标识别和消融实验合成，并提出了针对这两个任务的后训练框架ABForge。ABForge从论文中重建完整的消融规范，恢复消融章节省略的基线和协议，并通过审计循环合成推理轨迹：只能看到任务输入的生成器起草答案，而能看到完整论文的审计者对其进行批评指正。我们使用SFT以及带有任务特定奖励的GRPO，在这些轨迹上训练Qwen-3-8B，得到ABForge-8B模型。为了评估这两个任务，我们引入了Ablation-Eval，一个包含1000个专家标注实例、并配有针对目标的评分标准的基准。在一个200实例的（摘要在此处截断）

    arXiv:2612.49973v1 Announce Type: new  Abstract: Ablation studies test which components of a method are responsible for its results. Designing one requires two decisions: what to test, and how to test it with a controlled comparison that changes only the target factor. We formulate these decisions as two tasks, Ablation Objective Identification and Ablation Experiment Synthesis, and present ABForge, a post-training framework for both. ABForge reconstructs complete ablation specifications from papers, recovering the baselines and protocols that ablation sections leave out, and synthesizes reasoning traces with an audit loop: a generator that sees only the task input drafts an answer, and an auditor that sees the full paper critiques it. We train Qwen-3-8B on these traces with SFT and then GRPO with task-specific rewards, yielding ABForge-8B. To evaluate both tasks, we introduce Ablation-Eval, a benchmark of 1,000 expert-annotated instances with target-specific rubrics. On a 200-instance
    
[^78]: LDIS：通过交错学习实现高效的长上下文训练数据合成

    LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study

    [https://arxiv.org/abs/2612.49969](https://arxiv.org/abs/2612.49969)

    LDIS 通过让教师模型从文档递增前缀生成问答对并将其按位置与源文本交错排列，为序列注入依赖先前内容的答案监督信号，从而高效合成训练数据并显著提升模型的长上下文性能。

    

    长上下文建模使大型语言模型能够处理完整的文档、代码仓库以及长篇交互历史。然而，自然文本对长距离依赖关系提供的监督信号稀疏，而近期的混合模型还面临有限记忆容量带来的额外约束。我们提出了基于交错学习的长上下文训练数据合成方法（LDIS）：由教师模型从不断增长的文档前缀中生成问答（QA）对，然后将这些问答对按对应位置与源文本交错排列。这会在序列中添加依赖先前内容的答案目标，促使循环层保留并利用先前信息。我们对文档损失和答案损失分别进行归一化，以防止文档词元稀释答案的监督信号。在学生模型训练词元预算相同的条件下，LDIS 在两种任务上、跨不同模型规模和教师模型来源均提升了长上下文性能：（i）自适应……（摘要至此截断）

    arXiv:2612.49969v1 Announce Type: cross  Abstract: Long-context modeling enables large language models to process complete documents, code repositories, and extended interaction histories. However, natural text provides sparse supervision for long-range dependencies, while recent hybrid models further face additional constraints from finite memory capacity. We propose Long-context training Data synthesis via Interleaved Study (LDIS): A teacher generates question--answer (QA) pairs from growing document prefixes, which we then interleave with source text at the corresponding positions. This adds answer targets across the sequence that depend on earlier content, encouraging the recurrent layers to retain and use earlier information. We normalize document and answer losses separately to prevent document tokens from diluting answer supervision. Under matched student training token budgets, LDIS improves long-context performance across model sizes and teacher sources on two tasks: (i) adapt
    
[^79]: 第一次点击关乎个性化：面向小型移动GUI智能体的阶段感知个性化

    The First Tap Is Personal: Stage-Aware Personalization for Small Mobile GUI Agents

    [https://arxiv.org/abs/2612.49894](https://arxiv.org/abs/2612.49894)

    提出MiniMe框架，通过事后重标注将用户日志分离为训练共享权重的模糊请求和仅在step-0读取的显式个性化证据，以阶段感知方式让小型移动GUI智能体高效实现个性化。

    

    个人移动智能体会收到诸如“查看动态”或“播放最新一集”这类模糊请求，其含义取决于该特定用户的习惯。现有的个性化方法要么在每一步都注入用户历史，耗费数千个提示词token，要么将用户信息编码进每个用户专属的权重中，而我们发现这种方式往往无法还原用户的真实意图。通过分析AndroidIntent上真实用户的日志，我们发现一个4B参数智能体的个性化差距几乎完全集中在第0步：一旦请求被解析明确，无论有无个性化上下文，智能体的表现都同样出色。我们提出了MiniMe，它将日志中属于个人的内容与可共享的内容分离开来：一次事后重标注（hindsight relabeling）过程将每个交互片段转化为一个模糊请求，用于训练共享权重在歧义情况下行动；同时转化为显式证据，供一个阶段门控策略仅在step-0时读取。在AndroidIntent上，MiniMe在使用724个提示词token的情况下达到了50.95的用户宏观累计成功率。

    arXiv:2612.49894v1 Announce Type: new  Abstract: Personal mobile agents receive vague requests such as "check the feed" or "play the newest episode", whose meaning depends on this specific user's habits. Existing personalization either injects user history at every step, costing thousands of prompt tokens, or encodes it into per-user weights, which we find often fails to recover what the user means. Analyzing real users' logs on AndroidIntent, we show that the personalization gap of a 4B agent concentrates almost entirely at step-0: once the request is resolved, agents with and without personal context act equally well. We present MiniMe, which separates what is personal in a log from what is shared: one hindsight relabeling pass turns each episode into a vague request that trains shared weights to act under ambiguity, and into explicit evidence that a stage-gated policy reads only at step-0. On AndroidIntent, MiniMe reaches 50.95 user-macro cumulative success rate using 724 prompt tok
    
[^80]: 存储还是计算？分离语言模型中二元短语的组合式表征与整体式表征

    Stored or Computed? Separating Compositional from Holistic Representations of Binomials in Language Models

    [https://arxiv.org/abs/2612.49875](https://arxiv.org/abs/2612.49875)

    语言模型对二元短语排序既形成了抽象的组合性偏好，又存储了特定短语的频率信息，且词汇表征本身已编码部分短语级知识。

    

    语言模型能够超越训练数据进行泛化，同时也会逐字保留大量训练内容。我们研究这两种知识——抽象知识与特定项目知识——如何在二元短语排序偏好（例如 *salt and pepper* 与 *pepper and salt*）中相互权衡。通过探测来自五个模型家族的16个语言模型的隐藏状态，我们发现模型确实学习到了抽象的排序偏好，但一个二元短语在训练数据中的相对频率能在抽象偏好之外进一步预测模型的偏好，且这种效应在高频二元短语中更为显著。将跨词注意力归零（这使表征被限制为两个词的加性函数）可以缓解但无法消除这种特定项目的影响，表明词汇表征本身已经编码了部分短语级信息。训练检查点的分析进一步表明，特定项目知识会先于短语级表征改变词汇表征。

    arXiv:2612.49875v1 Announce Type: new  Abstract: Language models generalize beyond their training data, yet also retain much of it verbatim. We examine how these two kinds of knowledge, abstract and item-specific, trade off in binomial ordering preferences (e.g., *salt and pepper* vs. *pepper and salt*). Probing the hidden states of 16 language models from five families, we find that models learn abstract ordering preferences, but that a binomial's relative frequency in training predicts their preferences beyond these, more strongly for frequent binomials. Zeroing out cross-word attention, which restricts representations to an additive function of the two words, mitigates but does not eliminate this item-specific influence, suggesting that lexical representations themselves encode some phrase-level information. Training checkpoints further suggest that item-specific knowledge shifts the lexical representations before the phrasal one.
    
[^81]: 外化：形态句法的谱编码、参数设置与词汇插入

    Externalization: spectral encoding of morphosyntax, parameter setting, and vocabulary insertion

    [https://arxiv.org/abs/2612.49870](https://arxiv.org/abs/2612.49870)

    该论文提出利用谱图理论将句法树与形态结构编码为欧几里得空间中的点，从而把语言参数过滤实现为超平面排列对点的分离，并用谱的符号结构编码语序与语素排序的平面化选择，为生成语法中的“外化”过程建立了一套数学模型。

    

    本文在生成语言学中极简主义（Minimalism）的数学模型框架下发展了“外化”（Externalization）的若干方面，其中外化被广义地理解为连接普遍的结构形成核心机制（工作空间上的合并操作）与特定语言的参数过滤、平面化以及词汇插入之间的桥梁。我们通过将谱图理论应用于叶距离矩阵（句法情形）和顶点距离矩阵（形态情形），将句法与形态对象编码为欧几里得空间中的点，从而使句法与形态参数的过滤可以通过超平面排列对点的分离来实现。为了在句法中纳入语序参数、在形态学中纳入语素排序，我们还利用谱的符号结构来编码平面结构的选择。树的规模对……忠实度的限制……（摘要在此处被截断）

    arXiv:2612.49870v1 Announce Type: new  Abstract: This paper develops some aspects of Externalization within the mathematical model of Minimalism in generative linguistics, where Externalization is broadly understood as the bridge between the universal core mechanism of structure formation (Merge action on workspaces) to language specific parametric filtering, planarization, and vocabulary insertion. We encode the syntactic and morphological objects, through spectral graph theory applied to the leaf-distance-matrix (for the syntactic case) and vertex-distance-matrix (for the morphological case), as points in Euclidean spaces, so that the filtering by syntactic and morphological parameters can be implemented as separation of points via hyperplane arrangements. In order to incorporate word-order parameters in syntax and ordering of morphemes in morphology, we use the sign structure of the spectrum to also encode choices of planar structures. The tree-size limits to the faithfulness of the
    
[^82]: MM-ImpBench：测量多模态隐含性以实现对视觉-语言模型的分级评估

    MM-ImpBench: Measuring Multimodal Implicitness for Graded Evaluation of Vision--Language Models

    [https://arxiv.org/abs/2612.49855](https://arxiv.org/abs/2612.49855)

    该论文提出将多模态隐含性视为可直接测量的连续、任务无关属性，并引入无参考度量指标 MM-ImpScore，从而实现对视觉-语言模型识别隐含意义能力的分级评估。

    

    视觉-语言模型在多种多模态任务中表现良好，但其识别隐含意义的能力仍然存疑，而这种能力对于检测编码式仇恨语言和有毒语言等安全关键任务至关重要。现有基准主要通过特定现象的类别或二元标签来刻画隐含性，很少能表明一个图像-文本对传达其意义的间接程度，也无法反映当这类信息变得更间接时模型性能如何变化。为了捕捉这一缺失的维度，我们主张将多模态隐含性视为一种连续的、与任务无关的、可以直接测量的属性，而不是将其简化为特定现象的标签，并提出了 MM-ImpScore——一种无参考的多模态隐含性度量指标，其基础是图像-文本对的表层组合意义与由二者共同产生的语用意义之间的差异。

    arXiv:2612.49855v1 Announce Type: cross  Abstract: Vision--language models (VLMs) perform well across diverse multimodal tasks, while their ability to recognize implied meaning remains questionable, which is important for safety-critical tasks such as detecting coded hate and toxic language. Existing benchmarks largely characterize implicitness through phenomenon-specific categories or binary labels, providing little indication of how indirectly an image--text pair communicates its meaning or how model performance changes as such messages become more indirect. To capture this missing dimension, we argue that multimodal implicitness should be treated as a continuous, task-independent property that can be measured directly, rather than reduced to a phenomenon-specific label, and introduce MM-ImpScore, a reference-free metric for multimodal implicitness, grounded in the discrepancy between an image--text pair's surface compositional meaning and the pragmatic meaning that emerges from thei
    
[^83]: 语言模型与人类中涌现的抽象词序偏好

    Emergent Abstract Word Order Preferences in Language Models and Humans

    [https://arxiv.org/abs/2612.49844](https://arxiv.org/abs/2612.49844)

    研究发现语言模型对训练语料中未见过的英语并列词组表现出由抽象约束驱动的词序偏好，但这些偏好几乎仅依赖于两个约束，且与人类的判断存在显著差异。

    

    大型语言模型的兴起带来了许多关于其能力在多大程度上与人类相似的问题。其中一个问题是：除了训练数据的表面概率之外，它们究竟在多大程度上真正学到了别的东西。在本研究中，我们考察了语言模型学习英语二元并列词组（如 "cats and dogs" 与 "dogs and cats"）抽象排序偏好的能力。在实验1中，我们提取了来自五个系列的20个语言模型在444个在Dolma、the Pile和BabyLM语料库中均未出现过的二元并列词组上的排序偏好，结果表明大多数模型对新二元并列词组的排序偏好是由抽象偏好驱动的，尽管这些偏好几乎完全依赖于十个约束中的两个。在实验2中，我们将这些偏好与人类对相同项目的判断进行了比较，结果证明虽然语言模型表现出系统性的偏好，但它们与人类的偏好相当不同。

    arXiv:2612.49844v1 Announce Type: new  Abstract: The rise in usage of large language models has brought with it many questions regarding how human-like their abilities are. One question is to what extent they're actually learning anything aside from surface-level probabilities of their training data. In the present study we examine their abilities to learn abstract ordering preferences of binomials in English (e.g., cats and dogs vs. dogs and cats). In Experiment 1, we extract the ordering preferences of 20 language models across five families on 444 binomials that are unattested in Dolma, the Pile, and BabyLM, and demonstrate that most of the models' ordering preferences for novel binomials are driven by abstract preferences, though the preferences rest almost entirely on two of the ten constraints. In Experiment 2, we compare these preferences to human judgments for the same items and demonstrate that while language models show systematic preferences, they are quite different from hu
    
[^84]: 大语言模型中烹饪器具推理能力的评估

    Evaluation of Cooking Utensil Reasoning in Large Language Models

    [https://arxiv.org/abs/2612.49832](https://arxiv.org/abs/2612.49832)

    本研究构建了一个标注容器与工具的烹饪食谱新数据集，并设计了四个粒度递进的推理任务，系统评估了大语言模型推断烹饪器具的基线能力。

    

    大语言模型（LLM）正越来越多地应用于烹饪机器人；然而，烹饪食谱中包含一些烹饪所必需但未被明确说明的信息，例如需要使用的器具以及前序步骤中产生的食材中间状态。以往的研究主要集中于对食材的推理，而大语言模型推断烹饪器具的能力尚未得到充分评估。在本研究中，我们构建了一个新的数据集，并评估了大语言模型推断烹饪器具的基线能力。在数据集构建方面，我们对100份食谱中使用的容器和工具进行了标注。在推理实验中，考虑到推理粒度越细任务难度越高的假设，我们针对容器和工具推理分别设计了四个粒度逐渐精细的任务，并评估了多个大语言模型。在食谱层面推断烹饪器具的任务……

    arXiv:2612.49832v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly being applied to cooking robots; however, cooking recipes contain information that is necessary for cooking but not stated explicitly, such as the utensils to be used and the intermediate states of ingredients produced in preceding steps. However, previous studies have mainly focused on reasoning regarding ingredients, and the ability of LLMs to infer cooking utensils has not been sufficiently evaluated. In this study, we constructed a new dataset and evaluated the baseline ability of LLMs to infer cooking utensils. For dataset construction, we annotated 100 recipes with the vessels and tools used. For the inference experiments, considering the hypothesis that finer inference granularity makes the task more difficult, we designed four tasks of increasingly fine granularity for both vessel and tool inference and evaluated multiple LLMs. The task of inferring cooking utensils at the recipe leve
    
[^85]: 成功引导的激活转向：提示级预测与同等安全条件下的门控

    Success-Guided Activation Steering: Prompt-Level Prediction and Gating at Matched Safety

    [https://arxiv.org/abs/2612.49823](https://arxiv.org/abs/2612.49823)

    本文提出在提示级用线性探针预先预测激活转向能否纠正模型的拒绝失败，并据此对转向进行门控，从而在保持与始终开启转向同等安全性的同时，显著缓解过度拒绝和能力损失问题。

    

    面向拒绝方向的激活转向能让语言模型拒绝更多有害请求，但若对所有提示都施加转向，模型也会拒绝普通的无害提示。在 H2O-Danube2-1.8B-chat 上，始终开启的转向将本应拒绝提示的连贯拒绝率从 35.2% 提升到 70.7%，但同时也将 OR-Bench 中可回答提示的过度拒绝率从 4.6% 抬升到 43.7%，并使 MMLU 准确率下降 2.65 个百分点。我们探究的问题是：有多少转向决策可以在转向发生之前做出，以及在相同安全水平下，基于预测转向成功率的门控是否优于基于预测有害性的门控。一个作用于提示前向传播的线性探针可以预测转向成功（即模型在未转向时失败、但转向能纠正的情况），AUROC 为 0.659 [0.622, 0.697]；无论是最初生成的六个 token（+0.029 [-0.009, 0.066]），还是对这六个 token 施加转向（+0.001 [-0.029, 0.031]），都未带来可检测的提升。在模型未转向时未能拒绝的 438 个有害提示中，数据尚无法确定该探针能否对这些转向成功案例进行排序……

    arXiv:2612.49823v1 Announce Type: cross  Abstract: Activation steering toward refusal makes a language model decline more harmful requests, and applied to every prompt it also refuses ordinary ones. On H2O-Danube2-1.8B-chat, always-on steering raises coherent refusal of should-decline prompts from 35.2% to 70.7%, raises over-refusal of answerable OR-Bench prompts from 4.6% to 43.7%, and lowers MMLU accuracy by 2.65 percentage points. We ask how much of the decision to steer can be made before steering, and whether gating on predicted steering success beats gating on predicted harmfulness at equal safety. A linear probe on the prompt pass predicts steering success, an unsteered failure that steering corrects, at AUROC 0.659 [0.622, 0.697]; neither the first six generated tokens (+0.029 [-0.009, 0.066]) nor steering them (+0.001 [-0.029, 0.031]) adds a detectable gain. Among the 438 harmful prompts the model fails unsteered, the data do not determine whether this probe ranks those steeri
    
[^86]: Tikhonov 适配器：基于自蒸馏的大语言模型无反向传播适配方法

    Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation

    [https://arxiv.org/abs/2612.49813](https://arxiv.org/abs/2612.49813)

    该论文提出 Tikhonov 适配器，一种无需反向传播、仅通过前向传播即可闭式求解的轻量级逐层残差适配方法，利用自蒸馏监督信号大幅降低大语言模型适配的内存与时间开销，并在上下文内化和投机解码任务中超越基于梯度的基线方法。

    

    反向传播使得语言模型适配在内存和数据方面的开销远高于推理。然而，许多任务可以采用自蒸馏的方式，即通过冻结模型的两次前向传播即可获得隐藏状态监督信号。我们提出 Tikhonov 适配器，这是一种轻量级的逐层残差分支，仅通过前向传播即可求得闭式解。在无需反向传播的情况下，单一的求解器即可应用于任何以隐藏状态差异形式表达的适配任务，并将内存占用保持在接近推理的水平。测试性能取决于学生状态的谱覆盖范围，而非原始 token 数量。在上下文内化任务中，我们的适配器运行速度最快，峰值内存最多降低 63%，并在大多数基准测试中优于基于梯度的基线方法。在投机解码中，Tikhonov 适配器弥合了免训练探针与经过训练的草稿模型之间的差距。我们的草稿模型优于免训练基线，与梯度下降相比最多可节省 3.4 倍的内存占用和 5.6 倍的时间消耗。

    arXiv:2612.49813v1 Announce Type: new  Abstract: Backpropagation makes language model adaptation far costlier than inference in memory and data. Yet many tasks admit self-distillation, where two forward passes of a frozen model yield hidden-state supervision. We propose Tikhonov adapters, lightweight layer-wise residual branches solved in closed form from forward passes alone. Without backpropagation, a single solver applies to any adaptation task expressed as hidden-state differences and keeps memory close to inference. Test performance tracks the spectral coverage of student states rather than raw token count. In context internalization, our adapters run fastest, cut peak memory by up to 63\%, and outperform gradient-based baselines on most benchmarks. In speculative decoding, Tikhonov adapters bridge training-free probes and trained drafters. Our drafter outperforms training-free baselines, uses up to $3.4\times$ less memory and $5.6\times$ less time than gradient descent.
    
[^87]: Mamba的有限深度分析与简单的免训练切向步长控制

    Finite-Depth Analysis and Simple Training-Free Tangent-Step Control for Mamba

    [https://arxiv.org/abs/2612.49810](https://arxiv.org/abs/2612.49810)

    本文对Mamba的token表示动力学进行了有限深度理论分析，并据此提出了一种简单免训练的推理时方法——延迟切向步长控制（D-tan），通过限制token方向的变化来控制表示演化。

    

    诸如 Mamba 之类的选择性状态空间模型能够高效处理长序列，但其 token 表示如何在有限数量的层中演化，以及这种演化在扩展上下文长度下如何被控制，在很大程度上仍是悬而未决的问题。我们使用 Mamba 因果混合机制的归一化代理来研究 token 表示的动力学。在交互矩阵和步长满足适当条件的情况下，我们证明每一层都会保持或增加 token 与其当前前置上下文的对齐程度，并且限制更新的方向部分可以限制这种增加。我们还建立了关于首 token 吸引力以及来自其他 token 的因果传输的有限深度界限，并刻画了多跳传播特性。这一分析启发了对 token 方向变化的控制。基于这一见解，我们提出了延迟切向步长控制（D-tan），这是一种简单、免训练的推理时方法，用于限制……

    arXiv:2612.49810v1 Announce Type: cross  Abstract: Selective state-space models such as Mamba process long sequences efficiently, but how their token representations evolve across a finite number of layers, and how this evolution can be controlled at extended context lengths, remain largely open questions. We investigate token representation dynamics using a normalized surrogate of Mamba's causal mixing. Under suitable conditions on the interaction matrix and step size, we show that each layer preserves or increases a token's alignment with its current preceding context, and that limiting the directional part of the update limits this increase. We also establish finite-depth bounds on first-token attraction and on causal transport from other tokens, and characterize multi-hop propagation. This analysis motivates controlling changes in token directions. Building on this insight, we introduce delayed tangent-step control (D-tan), a simple, training-free inference-time method that limits 
    
[^88]: 专家任务教会了 Inkling 什么：面向专业工作的强化学习

    What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work

    [https://arxiv.org/abs/2612.49801](https://arxiv.org/abs/2612.49801)

    该研究通过对专家撰写的专业任务（医疗、金融、法律、税务与会计）进行以专家评分标准为奖励的强化学习后训练，显著提升了开源模型在长篇职场任务基准 Dayjob 上的通过率，且这种提升能泛化到训练中未见过的工具、时限和评判条件。

    

    专业工作往往取决于请求中未提及的细节，例如患者病历中某一行记录使一次常规出院变得不安全。我们探究在专家撰写的任务上进行强化学习（RL）能在多大程度上提升模型完成此类工作的能力。我们对开源权重模型 Inkling 2 Small 进行后训练，共使用 3,874 个此类任务，为医疗、金融和法律各训练一个模型，为税务和会计训练一个模型，奖励由每个任务的专家评分标准计算得出。在 Dayjob（Surge 推出的长篇职场任务基准）上，一次尝试若满足其任务标准的至少 95%（在法律领域还需通过虚假陈述检查）即视为通过。通过率在医疗领域从 10.1% 提升至 37.2%，金融领域从 14.0% 提升至 24.8%，法律领域从 2.0% 提升至 11.0%，税务领域从 1.2% 提升至 6.4%，会计领域的提升较小且确定性较低（3.6% 至 6.0%）。测试中的工具、时限和标准评判均与训练时不同。在医疗领域，训练使……（摘要在此处截断）

    arXiv:2612.49801v1 Announce Type: new  Abstract: Professional work often turns on a detail that the request does not mention, such as a line in a patient's chart that makes a routine discharge unsafe. We ask how far reinforcement learning (RL) on expert-written tasks improves a model at such work. We post-train Inkling 2 Small, an open-weight model, on 3,874 such tasks, one model each for healthcare, finance, and law and one for tax and accounting, with the reward computed from each task's expert rubric. On Dayjob, Surge's benchmark of long workplace assignments, an attempt passes if it meets at least 95% of its task's criteria and, in law, also survives a check for false statements. The pass rate rises from 10.1% to 37.2% in healthcare, from 14.0% to 24.8% in finance, from 2.0% to 11.0% in law, and from 1.2% to 6.4% in tax, with a smaller and less certain gain in accounting (3.6% to 6.0%). Tools, time limit, and criterion judge all differ from training. In healthcare, training closes 
    
[^89]: Transformer如何表示层次结构：一种局部到全局的机制

    How Transformers Represent Hierarchies: A Local-to-Global Mechanism

    [https://arxiv.org/abs/2612.49786](https://arxiv.org/abs/2612.49786)

    该论文揭示了Transformer通过逐层的“局部到全局”机制来表示潜在的层次结构——早期层积累局部模式，后续层将其聚合为紧凑摘要用于下一词元预测。

    

    基于自回归Transformer的大型语言模型在下一词元预测任务中表现出色，但其内部计算如何捕捉语言中普遍存在的潜在层次依赖关系仍不清楚。我们在基于概率上下文无关文法（PCFG）的受控形式语言环境中研究这一问题，其中序列由潜在的层次化过程生成。实验表明，标准的自回归Transformer经过训练后能够准确匹配文法所诱导的下一词元分布。通过探测分析，我们发现Transformer的隐藏状态包含经典解析算法所使用的信息。此外，这些信息通过逐层的渐进方式涌现，揭示了一种局部到全局的机制：早期层积累局部模式，而后续层将这些模式聚合为用于下一词元预测的紧凑摘要。作为这些实证发现的补充，我们提供了显式的构造性证明……

    arXiv:2612.49786v1 Announce Type: cross  Abstract: Large language models built on autoregressive Transformers excel at next-token prediction, but it is unclear how their internal computations capture the latent hierarchical dependencies that often underlie language. We study this question in a controlled formal-language setting based on probabilistic context-free grammars (PCFGs), where sequences are generated by a latent hierarchical process. Empirically, standard autoregressive Transformers can be trained to accurately match the grammar-induced next-token distribution. Using probing analyses, we find that Transformer hidden states contain information used by classical parsing algorithms. Moreover, this information emerges through a layer-wise progression, revealing a local-to-global mechanism: early layers accumulate local patterns, while later layers aggregate them into a compact summary for next-token prediction. Complementing these empirical findings, we provide an explicit constr
    
[^90]: 整合式智能体记忆中超越检索指标的决策不稳定性

    Decision instability beyond retrieval metrics in consolidated agent memory

    [https://arxiv.org/abs/2612.49782](https://arxiv.org/abs/2612.49782)

    该论文的核心发现是，检索指标的保持并不等于决策的保持——记忆整合即使令总体检索成功率几乎不变，仍会显著重组检索证据并引发超出正常波动范围的决策不稳定。

    

    语言智能体越来越多地通过整合（压缩）存储的经验来在有限记忆条件下运行，然而整合后的记忆通常仅以相关信息是否仍可被检索出来作为评估标准。我们证明，检索的保持并不意味着记忆所支持的决策也能得到保持。通过一项受控干预实验——在保持目标查询和结果标签不变的情况下，将相同经验分别以原始形式或整合形式存储——我们追踪了记忆整合在从表示到检索再到决策这一路径上的影响。总体检索成功率（两种条件下 Hit@3 均为 87.06%）和下游准确率几乎保持不变。尽管总体上稳定，记忆整合却会显著重组检索到的证据，并产生超出普通重复波动范围的决策变化；在主配置中，跨条件的不一致率比同一记忆下的不一致率高出 5.24 个百分点……

    arXiv:2612.49782v1 Announce Type: new  Abstract: Language agents increasingly consolidate stored experiences to operate under bounded memory, yet consolidated memory is commonly evaluated by whether relevant information remains retrievable. We show that retrieval preservation does not imply preservation of the decisions supported by memory. Using a controlled intervention that holds target queries and outcome labels fixed while storing the same experiences in either original or consolidated form, we trace the effects of consolidation through the representation to retrieval to decision pathway. Aggregate retrieval success (Hit@3 of 87.06% in both conditions) and downstream accuracy remain nearly unchanged. Despite this aggregate stability, consolidation substantially reorganizes retrieved evidence and produces decision changes beyond ordinary repeat variability, with cross-condition disagreement exceeding same-memory disagreement by 5.24 percentage points in the primary configuration ac
    
[^91]: 词汇可预测性塑造日语阅读中的扫视路径动态

    Lexical Predictability Shapes Scanpath Dynamics in Japanese Reading

    [https://arxiv.org/abs/2612.49768](https://arxiv.org/abs/2612.49768)

    本研究基于大规模日语报纸阅读眼动数据发现，高频文节虽然阅读更快且更少被重访，但更易成为回视的起点而非目标，表明局部加工的容易性并不能决定整体扫视路径的动态模式。

    

    大多数阅读眼动追踪研究将注视行为简化为局部时长指标，但自然阅读实际上是以前进、跳读、回视和重访的序列展开的。我在多个层面对日语报纸阅读进行分析：局部文节（bunsetsu）加工、有限与贝叶斯潜在状态模型、协变量条件化的状态转移，以及直接观察到的移动类别。数据包含29名读者、142个阅读场次、64篇文章、3,391条扫视路径、128,435次注视访问和175,166次访问间转移。高频文节的阅读速度显著更快（首次注视：−15.02%；总停留时长：−24.46%），且更不容易被重访（OR=.648），但它们更可能作为回视的来源（OR=1.231），而不太可能成为回视的目标（OR=.658）。因此，局部加工的容易并不意味着扫视路径一致向前。有限HMM/HSMM分析的效果一直改善到搜索上限K=15，但HMM的泛化能力更好……（摘要在此处被截断）

    arXiv:2612.49768v1 Announce Type: new  Abstract: Most eye-tracking studies of reading reduce gaze behavior to local duration measures, although natural reading unfolds as a sequence of advances, skips, regressions, and revisits. I analyze Japanese newspaper reading at multiple levels: local bunsetsu processing, finite and Bayesian latent-state models, covariate-conditioned state transitions, and directly observed movement classes. The data comprise 29 readers, 142 sessions, 64 articles, 3,391 scanpaths, 128,435 visits, and 175,166 visit-to-visit transitions. Higher-frequency bunsetsu are read substantially faster (first visit: $-15.02\%$; total dwell: $-24.46\%$) and are less likely to be revisited (OR=.648), yet they are \emph{more} likely to serve as the source of a regression (OR=1.231) and less likely to be its target (OR=.658). Thus local ease does not imply a uniformly forward scanpath. Finite HMM/HSMM analyses improve up to the upper search bound $K=15$, but HMMs generalize bett
    
[^92]: 为多种语言选择AI安全防护：微小的分数变化如何改变选择

    Choosing an AI Safeguard for Many Languages: How Small Score Changes Can Change the Choice

    [https://arxiv.org/abs/2612.49767](https://arxiv.org/abs/2612.49767)

    该论文推导出一种精确检验方法，用于量化使基于极小极大遗憾准则的AI安全防护模型选择发生改变所需的最小分数变化，并通过四项已发表评估和UbuntuGuard非洲语言基准实验证明，此类模型选择可能是脆弱的。

    

    公司通常希望用一个安全防护模型（即标记不安全内容的模型）来服务多种语言的用户，但通常没有单一模型在每种语言上都是最优的。一个合理的规则是选择与最优可用模型之间最大差距最小的模型，这被称为“极小极大遗憾”（minimax regret）准则。我们探究了这一选择有多容易发生改变。我们推导出一个精确检验方法，用于计算使另一个模型能够与当前选择并列所需的最小分数变化，并将其应用于四项已发表的评估。某些选择是脆弱的：在一张表中，每个分数仅需变化0.05分就足以改变选择。当添加或删除一个未被选择的模型、一种语言或一个规模限制时，选择也可能改变。随后，我们在非洲语言基准UbuntuGuard的全部7,063个公开测试项上运行了九个参数量高达200亿的模型。四项已发表的选择中有三项保持不变，第四项在近乎平局的情况下发生了改变，且更换提示词也可能改变选择。常用的F1分数掩盖了误报……

    arXiv:2612.49767v1 Announce Type: new  Abstract: Companies often want one safeguard, a model that flags unsafe content, to serve users in many languages. No single model is usually best in every language. One sensible rule is to pick the model whose largest shortfall from the best available model is smallest, known as minimax regret. We ask how easily that pick changes. We derive an exact test for the smallest score change that lets another model tie the pick, and we apply it to four published evaluations. Some picks are fragile. In one table, a change of 0.05 points in each score is enough. The pick can also change when a model that nobody chose, a language or a size limit is added or removed. We then ran nine models with up to 20 billion parameters on all 7,063 public test items of UbuntuGuard, a benchmark for African languages. Three of four published picks held. The fourth changed in a near tie, and changing the prompt could also change the pick. The usual score, F1, hid false alar
    
[^93]: 面向可核查遥测异常解释的小语言模型与复制脚本的等产出量比较

    Matched-Yield Comparisons of Small Language Models and Copy Scripts for Checkable Telemetry Anomaly Explanations

    [https://arxiv.org/abs/2612.49682](https://arxiv.org/abs/2612.49682)

    本文通过等产出量的事后对比系统评估了小型语言模型与简单复制脚本在生成带引用、可核查的航天器遥测异常解释上的能力，发现只有微调后的 7B 模型能在固定评分器上小幅超越普通复制脚本，并在匹配产出量条件下全面领先较弱的对照方法 K=4。

    

    一个把检测器的证据表复制为带引用声明的脚本，能否像语言模型一样出色地描述航天器遥测异常？在一个重建的包含300个事件的测试集划分上，我们比较了经过提示工程和微调的 Qwen2.5 3B 与 7B 模型，以及普通版和过滤版复制脚本。在 oracle 检测器和鲁棒 z 检测器下的完整输出设定中，经提示的模型和微调后的 3B 模型落后于普通复制脚本；微调后的 7B 模型在固定评分器上领先于它（在 oracle 检测器下领先 0.028，相当于一次重训练带来的偏移幅度），相对 K=4 则没有可检测到的严格评分器优势，并且落后于一个符号规则变体。在事后匹配产出量的条件下，微调后的 7B 模型在 oracle 检测器和鲁棒 z 检测器下的每一种排序器配对中都领先于此产出量下较弱的对照方法 K=4（最佳排序器、按事件计、产出量不相等时的结果分别为：0.081 [0.057, 0.104] 和 0.059 [0.032, 0.088]）。相对于普通复制脚本，最佳排序器给出了名义上的、未经调整的严格评分器……（原文摘要在此处截断）

    arXiv:2612.49682v1 Announce Type: new  Abstract: Can a script that copies a detector's evidence table into cited claims describe a spacecraft telemetry anomaly as well as a language model? On a rebuilt 300-event test split, we compare prompted and fine-tuned Qwen2.5 3B and 7B models with plain and filtered copy scripts. At full output under the oracle and robust z detectors, the prompted models and the fine-tuned 3B model trail the plain script; the fine-tuned 7B model is ahead of it on the fixed scorer (by 0.028 under the oracle detector, comparable to a retraining shift), has no detectable strict-scorer lead over K=4, and trails a sign-rule variant. At matched yield (post hoc), the fine-tuned 7B model leads K=4, the weaker comparator at this yield, in every ranker pairing under the oracle and robust z detectors (best rankers, per event, not equal yield: 0.081 [0.057, 0.104] and 0.059 [0.032, 0.088]). Against the plain script, the best rankers give a nominal, unadjusted strict-scorer 
    
[^94]: 过度思考传染崩溃：有限预算思维模式蒸馏失效与零教师强化学习恢复

    Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery

    [https://arxiv.org/abs/2612.49677](https://arxiv.org/abs/2612.49677)

    该论文首次诊断出“过度思考传染崩溃”现象——从冗长的推理教师模型向小模型进行有限预算思维模式蒸馏会导致持久的过度思考与未闭合截断失效，且现有各类修复手段均无法解决，而零教师强化学习可作为有效的恢复方案。

    

    人们普遍期望通过从更大的推理教师模型进行同策蒸馏（OPD）来增强小型语言模型。我们对Qwen3（0.6B-8B）上的短周期（<12% epoch）、有限预算（1k-4k token）、严格`</think>`后训练进行了审计，并在token级精确反向KL（Exact-RKL）下诊断出“过度思考传染崩溃”现象。将一个冗长的4B思考型教师蒸馏到0.6B模型中，在反向KL、前向KL、JSD以及闭合计过滤OPD等方法下均使MATH-500@2048性能下降18-22个百分点（p_H<0.001），未闭合截断率从55.0%推高至77.2%-81.2%。这种失败具有持久性：它在更长训练周期、学习率/KL阻尼、精确float64单纯形Stop-Shield、官方T=0.6采样、强制`</think>`以及8B到1.7B迁移等条件下依然存在。固定前缀探测揭示了在已闭合的Base前缀上闭合前犹豫激增3.97-4.63倍，而共同闭合主层审计将分布外IFEval损失主要归因于截断溢出……

    arXiv:2612.49677v1 Announce Type: new  Abstract: On-policy distillation (OPD) from larger reasoning teachers is widely expected to strengthen small language models. We audit short-horizon ($<12\%$ epoch), finite-budget (1k-4k tokens), strict-$\langle/\mathrm{think}\rangle$ post-training on Qwen3 (0.6B-8B) and diagnose Overthinking Contagion Collapse under token-level Exact-RKL. Distilling a verbose 4B thinking teacher into 0.6B cuts MATH-500@2048 by 18-22 pp across Reverse-KL, Forward-KL, JSD, and closure-filtered OPD ($p_{\mathrm{H}}<0.001$), pushing unclosed truncation from 55.0% to 77.2%-81.2%. This failure is persistent. It survives longer horizons, LR/KL damping, exact float64 simplex Stop-Shield, official $T=0.6$ sampling, Forced-$\langle/\mathrm{think}\rangle$, and 8B to 1.7B transfer. Fixed-prefix probing uncovers a 3.97-4.63x pre-closing hesitation surge on closed Base prefixes, while a common-closed principal-stratum audit traces OOD IFEval losses primarily to truncation spil
    
[^95]: 模型需要“学历”：让小型医学语言模型在上岗前先学习岗位技能

    Models Need Degrees: Teaching a Small Medical Language Model a Job's Skills Before the Job

    [https://arxiv.org/abs/2612.49664](https://arxiv.org/abs/2612.49664)

    本研究提出“先修技能课程”方法，即在用医生标注数据微调小型医学语言模型执行临床试验结果判读任务前，先训练其掌握相关技能，使宏F1从80.6提升至89.5并显著优于填空式预训练，但直接练习任务本身的微调效果更佳（91.8）。

    

    在小语言模型学习一项工作之前，先教它这项工作所需的技能是否有帮助？我们在一项真实工作中检验了这一问题：阅读临床试验摘要，判断与疗法B相比，疗法A是否使某项结果上升、下降或无明显差异。我们在相同的试验摘要上比较了四种“先修课程”，各课程使用相同数量的样本和训练步数。在需要标注的课程中，标签由更大的模型生成，唯独关于p值的课程由代码进行标注。随后，每个版本都在相同的50道或250道由医生回答的问题上进行训练。在2,088道锁定测试题和250位医生的标注下，学习五种技能的课程取得89.5的宏平均F1分数，而没有任何先修课程的版本仅为80.6（提升8.9分，95%置信区间为6.9至11.0），对同一文本进行填空式预训练的版本为82.0（提升7.5分，95%置信区间为6.0至9.1）。而直接练习该工作本身（即用任务数据训练）得分达91.8，在全部10次重复实验中均领先于技能课程2.2分。

    arXiv:2612.49664v1 Announce Type: new  Abstract: Before a small language model learns a job, does it help to teach it the job's skills first? We test this on one real job: reading the summary of a clinical trial and deciding whether, compared with treatment B, treatment A made a result go up, go down, or make no clear difference. We compare four kinds of first lessons on the same trial summaries, with equal numbers of examples and training steps. Where lessons need labels, a larger model wrote them, except for one lesson on p-values that code labelled. Every version then trains on the same 50 or 250 questions answered by medical doctors. On 2,088 locked questions and with 250 doctors' labels, lessons in five skills score 89.5 macro F1, against 80.6 with no first lessons (a gain of 8.9 points, 95% interval 6.9 to 11.0) and 82.0 with fill-in-the-blank on the same text (7.5 points, 6.0 to 9.1). Practising the job itself scores 91.8. It is ahead of the skills in all 10 repeats, by 2.2 poin
    
[^96]: 价值漂移，故事趋同：递归式LLM故事改编中的价值重构与收敛

    Values Drift, Stories Converge: Value Reconstruction and Convergence in Recursive LLM Story Adaptation

    [https://arxiv.org/abs/2612.49645](https://arxiv.org/abs/2612.49645)

    提出MARS递归故事改编框架，发现LLM在多轮改编传统故事时会保留情节但使价值取向逐渐漂移趋同，揭示了LLM文化传递中价值弱化与叙事多样性降低的双重风险。

    

    当大语言模型针对不同受众反复改编传统故事时，能否忠实地传递其中蕴含的价值观？为回答这一问题，我们提出了多轮受众条件化递归故事改编框架MARS，该方法将三种文化关系与五种受众需求相结合，定义了15种情境。我们对100个传统故事进行了六轮改编，并使用CARVE评估主题、关键事件和价值结构的变化。结果表明，LLM在保留主要叙事事件的同时，会逐步重塑价值优先级。因此，最初价值取向截然不同的故事变得愈加相似。这些发现揭示了LLM介导的文化传播所面临的两大风险：价值传递的弱化和叙事多样性的降低。

    arXiv:2612.49645v1 Announce Type: new  Abstract: Can large language models faithfully transmit the values embedded in traditional stories when adapting them repeatedly for different audiences? We address this question by proposing Multi-round, Audience-conditioned Recursive Story Adaptation (MARS), which combines three cultural relationships with five audience needs to define 15 contexts. We conduct six rounds of adaptation on 100 traditional stories and evaluate changes in themes, key events, and value structures using CARVE. Results show that LLMs retain major narrative events while progressively reshaping value priorities. Consequently, stories with initially distinct value orientations become more similar. These findings reveal two risks for LLM-mediated cultural transmission: weakened value transmission and reduced narrative diversity.
    
[^97]: BPEByte：在分层字节级语言模型中复用BPE词表先验以实现鲁棒的补丁划分

    BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level Language Models

    [https://arxiv.org/abs/2612.49633](https://arxiv.org/abs/2612.49633)

    BPEByte将预训练BPE词表仅作为统计先验复用，通过OnlineBPE解析器在字节trie上以O(1)的CPU开销因果地确定补丁边界，使分层字节级语言模型无需神经解析器或脆弱的启发式规则即可获得对扰动鲁棒且高效的补丁划分。

    

    现代语言模型使用字节对编码（BPE）词元同时作为输入与预测单元，这使其行为依赖于特定分词器的切分方式，并导致对提示词边界和字符级扰动十分敏感。分层字节级模型通过直接处理原始字节并将其分组为补丁进行全局处理，从而避免了这一问题。然而，这类模型通常要么采用基于隐状态的学习型解析器，要么采用基于空格的启发式规则来确定补丁边界：前者需要一次神经网络的额外前向计算才能确定边界，后者在扰动下十分脆弱，且在没有词分隔符的情况下无法定义。作为替代方案，我们提出了BPEByte，这是一种将预训练BPE词表仅作为补丁边界的统计先验加以复用的字节级语言模型。其解析器OnlineBPE在基于该词表构建的字节trie树上进行遍历，并以因果方式确定边界，每个……仅需O(1)的CPU开销。（注：原文摘要在此处被截断）

    arXiv:2612.49633v1 Announce Type: new  Abstract: Modern language models use Byte Pair Encoding (BPE) tokens as both input and prediction units, which makes their behavior depend on tokenizer-specific segmentation and causes sensitivity to prompt boundaries and character-level perturbations. Hierarchical byte-level models avoid this issue by operating on raw bytes while grouping them into patches for global processing. However, they typically place patch boundaries either from learned parser based on hidden states or heuristic rules based on whitespace. The former requires a neural forward pass to determine boundaries, whereas the latter is brittle under perturbation and undefined without word delimiters. As an alternative, we introduce BPEByte, a byte-level language model that repurposes a pretrained BPE vocabulary solely as a statistical prior for patch boundaries. Its parser, OnlineBPE, walks a byte trie built from this vocabulary and commits boundaries causally with O(1) CPU work pe
    
[^98]: 评估面向设备端对话生成的直接权重编辑方法

    Evaluating Direct Weight Editing for On-Device Dialogue Generation

    [https://arxiv.org/abs/2612.49590](https://arxiv.org/abs/2612.49590)

    本研究证明，无需重新训练的直接权重编辑即可将云端对话系统的响应指令成功迁移到智能手机上离线运行的4-bit紧凑模型（Gemma 4 E4B-IT）中，使执行预期动作的回复从12例增至16例，并将“可用且质量不逊于云端回复”的比例从40%提升至65%。

    

    摘要（arXiv:2612.49590v1，公告类型：新论文）：直接权重编辑能否将响应指令从一个云端托管对话系统迁移到在智能手机上离线运行的紧凑模型中？我们在一台 HONOR X9c 手机上，比较了 Gemma 4 E4B-IT 四位（4-bit）量化版本在权重编辑前后的表现，两者均使用完整的系统提示词。在20个合成的开发对话中，主要的掩蔽式AI评审发现，权重编辑使执行预期动作的回复数量从12个提升到16个。在与云端托管的 Generous Think Fast 系统的对比中，每个模型各有一例满足了严格的质量对等标准。回顾性掩蔽式AI评审判定：13个编辑后的回复（65%）和8个未编辑的回复（40%）既可用、又至少与相应的云端回复同样好；其中7个编辑后的回复排名更高，6个持平。在16个存在可用云端回复的案例中，编辑后的模型在10例（62.5%）中达到该标准。另有4个案例需要结构化升级处理，不在文本评估范围之内。在一个单独（摘要在此处截断）……

    arXiv:2612.49590v1 Announce Type: new  Abstract: Can direct weight editing transfer response instructions from a hosted dialogue system to a compact model running offline on a smartphone? We compared four-bit versions of Gemma 4 E4B-IT before and after editing on an HONOR X9c. Both received the full system prompt. On 20 synthetic development dialogues, the primary masked AI review found that editing increased the number of replies performing the intended action from 12 to 16. Each model met the strict quality parity criterion against the hosted Generous Think Fast system in one case. A retrospective masked AI review judged 13 edited replies (65%) and eight unedited replies (40%) as both usable and at least as good as the same hosted replies. Seven edited replies ranked higher and six tied. Among the 16 cases with a usable hosted reply, the edited model met this criterion in 10 (62.5%). Four additional cases required structured escalation and fell outside the text evaluation. In a separ
    
[^99]: AIDA：通过闭环规划统一多模态抑郁评估与干预

    AIDA: Unifying Multimodal Depression Assessment and Intervention through Closed-Loop Planning

    [https://arxiv.org/abs/2612.49588](https://arxiv.org/abs/2612.49588)

    AIDA提出了一个闭环框架，利用面部、声学和语言线索评估抑郁症状严重程度，并通过明确且可修订的计划将评估结果与CBT干预动态衔接，在用户报告障碍时自适应地调整干预方案。

    

    多模态访谈可用于估计抑郁症状的严重程度，然而将这样的评估转化为心理干预，需要选择一个与个人目标相符的初始步骤，并根据用户报告的困难对其进行修订。为应对这一挑战，我们提出了评估驱动的对话适应，这是一个闭环框架，通过明确且可修订的计划将多模态抑郁评估与干预联系起来。AIDA从面部、声学和语言线索估计抑郁症状的严重程度。随后，规划器在有该估计可用时，结合用户的担忧、目标和行动准备度，选择一种认知行为疗法（CBT）技术及一个具体行动，该行动由对话模型提出。当用户报告遇到障碍时，规划器会在同一技术内修订焦点或调整练习难度，修订后的计划将指导后续对话（原文在此处截断）。

    arXiv:2612.49588v1 Announce Type: new  Abstract: Multimodal interviews can be used to estimate depressive symptom severity, yet translating such an assessment into psychological intervention requires selecting an initial step that aligns with the individual's goals and revising it in response to reported difficulties. To address this challenge, we propose Assessment-Informed Dialogue Adaptation (AIDA), a closed-loop framework that links multimodal depression assessment to intervention through an explicit and revisable plan. AIDA estimates depressive symptom severity from facial, acoustic, and linguistic cues. A planner then uses this estimate, when available, together with the user's concern, goal, and readiness to act to select a cognitive behavioral therapy (CBT) technique and a concrete action, which a dialogue model proposes. When the user reports an obstacle, the planner revises the focus or adjusts the difficulty of the exercise within the same technique, and the revised plan gui
    
[^100]: 使用105个N-gram模型和四个神经语言模型预测日语阅读行为：训练数据、困惑度与阅读阶段

    Predicting Japanese Reading Behavior with 105 N-gram Models and Four Neural Language Models: Training Data, Perplexity, and Reading Stage

    [https://arxiv.org/abs/2612.49560](https://arxiv.org/abs/2612.49560)

    该研究利用29名日语读者的眼动数据训练105个n-gram模型并与四个神经语言模型对比，发现增加训练数据能同时改善困惑度和阅读行为预测，但在同等数据量下两者关联较弱，且n-gram模型在预测首次注视时间方面常优于神经语言模型。

    

    预测下一个词更准确的语言模型，是否也能更准确地预测人们的阅读方式？我使用29名读者阅读64篇日语报纸文章时的眼动数据来研究这一问题。首先，我通过改变上下文长度、训练数据量和训练文档样本，训练了105个n-gram语言模型。增加训练数据量通常会同时改善困惑度和对阅读行为的预测。然而，在训练数据量和上下文长度相同的模型之间，这种关联要弱得多；证据并未确立反向关系。其次，我在相同的40,769个阅读观测数据上，将五个使用全部数据的n-gram模型与四个当代神经语言模型进行比较。在未见过的文章上，n-gram模型在20个由同步区间支持的配对比较中的11个里，对首次注视时间的预测更优，而在首次通过时间、总停留时间和r……方面的差异……（摘要原文在此处截断）

    arXiv:2612.49560v1 Announce Type: new  Abstract: Does a language model that predicts the next word more accurately also predict how people read more accurately? I investigate this question using eye movements from 29 readers of 64 Japanese newspaper articles. First, I train 105 n-gram language models by varying the length of the context, the amount of training data, and the sample of training documents. Increasing the amount of training data generally improves both perplexity and prediction of reading behavior. Among models trained with the same amount of data and context length, however, the association is much weaker; the evidence does not establish a reversal. Second, I compare five full-data n-gram models with four contemporary neural language models on the same 40,769 reading observations. On unseen articles, n-grams predict first-fixation time better in 11 of 20 paired comparisons supported by simultaneous intervals, whereas differences in first-pass time, total dwell time, and r
    
[^101]: GeneScholar：一个由大语言模型驱动的面向生物医学研究的基因摘要工具

    GeneScholar: an LLM-driven gene summarization tool for biomedical research

    [https://arxiv.org/abs/2612.49539](https://arxiv.org/abs/2612.49539)

    GeneScholar利用同一个通用大语言模型的三个实例，无需任务特定微调即可从公开文献中提取、验证并聚合基因知识，生成每个陈述都附带文献来源的可追溯基因摘要工具。

    

    生物医学研究越来越依赖于整合分散在快速增长的生物医学文献中的基因知识。专家人工整理的资源能提供有价值的基因摘要，但人工整理难以跟上新数据的增长速度。现有的基于AI的方法存在局限性：基于本体的方法受限于不完整的注释，基于序列的模型缺乏明确的文献引用，而任务特定模型则难以更新和追溯。我们提出了GeneScholar，一个由大语言模型驱动的工具，它从公开可用的文献中为生物医学研究整合基因知识。GeneScholar优先筛选与基因相关的文章，并使用同一个通用大语言模型的三个实例来提取、验证和聚合基因知识，无需任务特定的微调。它生成连贯的基因摘要，其中每个陈述都链接到支持的文献来源，并且这些摘要可以被嵌入向量用于各种与基因相关的研究任务。

    arXiv:2612.49539v1 Announce Type: new  Abstract: Biomedical research increasingly depends on synthesizing gene knowledge scattered across rapidly expanding biomedical literature. Expert-curated resources provide valuable gene summaries, but manual curation struggles to keep pace with new data. Existing AI-based methods have limitations: ontology-based approaches are constrained by incomplete annotations, sequence-based models lack explicit literature references, and task-specific models are difficult to update and trace. We present GeneScholar, an LLM-driven tool that synthesizes gene knowledge from publicly available literature for biomedical research. GeneScholar prioritizes gene-relevant articles and uses three instances of the same general-purpose LLM to extract, verify, and aggregate gene knowledge without task-specific fine-tuning. It produces coherent summaries in which each statement is linked to supporting sources, and these summaries can be embedded for diverse gene-related r
    
[^102]: 牛顿计量学：在应用科学领域对AI智能体进行基准测试

    Newtonometry: Benchmarking AI Agents on Applied Science

    [https://arxiv.org/abs/2612.49532](https://arxiv.org/abs/2612.49532)

    该论文提出了Newtonometry基准，包含41个由一线科学家和工程师编写、且大多含有错误或误导性数据的应用科学任务，测试表明最佳AI智能体通过率仅40.7%、中位数仅5.3%，揭示了当前AI智能体在真实应用科学任务上的能力仍十分有限。

    

    我们推出了Newtonometry（牛顿计量学），这是一个包含41个应用科学任务的基准测试，涵盖从工程、化学到经济学等领域，所有任务均由一线科学家和工程师编写。每个任务由一个请求和一组文件（如数据、图纸、代码和电子邮件）组成，且大多数文件夹中存在错误或具有误导性的内容。一个智能体裁判会根据作者的评分标准检查完成的工作，只有满足至少95%的标准才算通过。在36个模型配置中，得分最高的GPT 6.3 Astra通过了40.7%的尝试，而中位数模型的通过率仅为5.3%。其中有10个任务没有任何模型通过。在我们完整发布的两个任务中，领先的模型通常能发现数据中的问题，但仍有一些模型直接使用了这些数据。其余39个任务被保留不公开，以防止排行榜受到数据污染。

    arXiv:2612.49532v1 Announce Type: new  Abstract: We introduce Newtonometry, a benchmark of 41 applied-science tasks, from engineering and chemistry to economics, written by practicing scientists and engineers. Each task pairs a request with a folder of files such as data, drawings, code, and emails, and in most of the folders something is wrong or misleading. An agentic judge checks the finished work against the author's rubric, and an attempt passes only if it meets at least 95% of the criteria. Across 36 model configurations, the top-scoring one, GPT 6.3 Astra, passes 40.7% of its attempts and the median passes 5.3%. Ten of the tasks have no recorded pass. On the two tasks that we release in full, the leading models usually notice what is wrong with the data, but some use it anyway. The other 39 are held out to protect the leaderboard from contamination.
    
[^103]: 面向少步流映射语言模型的验证式与学习式状态写入

    Verified and Learned State Writing for Few-Step Flow-Map Language Models

    [https://arxiv.org/abs/2612.49495](https://arxiv.org/abs/2612.49495)

    本文提出“状态写入”方法，通过把已选定的token反馈回连续状态并将其余位置重置为噪声，使流映射模型的每次调用以前文选定token为条件，从而突破按位置分解的端点限制，同时改进投机解码验证（验证树分支可以各不相同）与奖励训练（策略不再局限于位置乘积）两类应用。

    

    连续扩散语言模型，以及从其蒸馏得到的流映射模型，会在一个连续状态中联合计算一个token块内所有位置。各位置在分布的计算中相互耦合，但网络单次调用的端点会按位置分解为每个位置一个独立的分布，因此在一个位置上选定的token不会改变其他任何位置的分布。蒸馏得到的流映射模型既被用作自回归模型投机解码中的草稿生成器，也被用作少步生成器，而这两种用途都受这一端点性质的限制：在投机解码中，验证树的所有分支只能被赋予相同的子节点；在奖励训练中，策略仍然是各位置上的乘积形式。我们提出状态写入，这是一种使流映射模型的调用能够以已选定token为条件的方法。它将已选定的token反馈回状态，并把剩余位置重置为噪声，而下一次调用则以……（摘要在此处截断）

    arXiv:2612.49495v1 Announce Type: new  Abstract: Continuous diffusion language models, and the flow-map models distilled from them, compute all positions of a block of tokens jointly in a continuous state. The positions are coupled in the computation of the distributions, but the endpoint of a call of the network factorizes into one distribution per position, so the token chosen at one position leaves the distribution at every other unchanged. Distilled flow-map models are used as drafters in speculative decoding of autoregressive models and as few-step generators, and both uses are limited by this endpoint: in speculative decoding, all branches of the verification tree are therefore given the same children; in reward training, the policy remains a product over positions. We introduce state writing, an approach for conditioning the calls of a flow-map model on chosen tokens. It feeds chosen tokens back into the state and resets the remaining positions to noise, and the next call condit
    
[^104]: ReBPE：通过挖掘内部结构迭代改进结构化分词器的内部结构

    ReBPE: Iteratively Improving the Internal Structure of a Structured Tokeniser by Mining its Internal Structure

    [https://arxiv.org/abs/2612.49453](https://arxiv.org/abs/2612.49453)

    ReBPE通过挖掘BPE分词器的内部结构并在剪枝与合并建议之间迭代交替优化，在14种语言的形态对齐任务上平均取得超过11%的F1提升，优于原始的BPE-knockout算法。

    

    近期的研究探索了利用语料库数据作为信号来剪枝BPE子词分词器中的合并操作。我们认为，由于BPE分词器在其词表集合之上还包含丰富的数据结构，这一结构本身就可以作为修改合并操作的指导，使切分结果变得更加理想。我们将这一观点应用于其中一种剪枝算法BPE-knockout，引入了一个新的具体化步骤，通过检查剪枝所留下的影响来提出新的合并操作。通过交替迭代这两个过程直至收敛，我们得到了一个新的BPE分词器ReBPE，在所有14个测试语言上，其在形态对齐方面的表现平均比原始BPE-knockout算法高出11%以上的F1分数。

    arXiv:2612.49453v1 Announce Type: new  Abstract: Recent work has explored pruning merges from BPE subword tokenisers using corpus data as a signal for which merges to prune. We argue that because a BPE tokeniser contains a rich data structure on top of its vocabulary set, this in itself can be used as a guide to modify its merges such that segmentations become more desirable. We apply this argument to one of those pruning algorithms, BPE-knockout, by introducing a new reification step that suggests new merges by inspecting the effects left by pruning. By alternating both processes iteratively until convergence, we get a new BPE tokeniser, ReBPE, which outperforms the original BPE-knockout algorithm on morphological alignment in all 14 languages tested by over 11% F1 on average.
    
[^105]: 塞尔维亚议会2013-2022：2,150.7小时语音及每个词和每个字母的时间标注

    Serbian Parliament 2013-2022: 2,150.7 Hours of Speech with the Time of Every Word and Every Letter

    [https://arxiv.org/abs/2612.49429](https://arxiv.org/abs/2612.49429)

    该论文发布了一个涵盖2013-2022年、长达2,150.7小时的塞尔维亚议会语音数据集，包含457,865个片段，借助无需训练模型和GPU的ECA对齐器实现了每个词和每个字母的精确时间对齐。

    

    我们发布了一个包含2,150.7小时塞尔维亚议会语音的数据集，共457,865个语音片段，来源于塞尔维亚共和国国民议会2013年8月30日至2022年12月26日之间的419个开会日。该数据集仅包含塞尔维亚ParlaSpeech语料库中未收录的日子，并保留其列格式，因此两者可以结合使用。文本采用官方速记记录，对于记录未发布在议会网站上的日子则采用ParlaMint的文本。文本与语音通过开会日期进行配对，并使用CAWN Etalon对齐器（ECA）完成对齐，该对齐器既不需要训练模型也不需要GPU；每个词和每个字母都有开始和结束时间标注。对齐时先将一整天的文本铺在其对应语音上，只有当至少95%的投票之外词语都能找到对应位置时，该日数据才会被保留。我们描述了被排除的内容及其原因：共283.2小时，其中最大部分是主持人的发言，因为速记记录中主持人的套话句式往往与实际发言内容不一致。

    arXiv:2612.49429v1 Announce Type: new  Abstract: We present a set of 2,150.7 hours of Serbian parliamentary speech in 457,865 pieces, made from 419 sitting days of the National Assembly of the Republic of Serbia between 2013-08-30 and 2022-12-26. The set holds only days that are not in the Serbian ParlaSpeech corpus and keeps its columns, so the two can be used together. The text is the official stenographic record, or the text of ParlaMint for days whose record is not on the site of the Assembly. Text and sound are paired by the date of the sitting and aligned with the CAWN Etalon Aligner (ECA), which uses no trained model and no GPU; every word and every letter has a start and an end. A whole day is laid on its sound first, and a day goes on only if at least 95% of its words outside voting find a place. We describe what was left out and why: 283.2 hours, of which the largest part is the speech of the chair, whose formulaic sentences in the record often differ from what was said. We r
    
[^106]: FullStackArena：在动态且随时间演化的全栈环境中评估浏览器智能体

    FullStackArena: Evaluating Browser Agents in Dynamic and Temporally Evolving Full-Stack Environments

    [https://arxiv.org/abs/2612.49404](https://arxiv.org/abs/2612.49404)

    该论文提出FullStackArena，一个基于六个完全可运行、动态且随时间演化的全栈网站的新基准测试，用于评估浏览器智能体应对现代网络非确定性和部分可观测挑战的能力。

    

    现有的浏览器使用基准测试大多假设经典的静态网络架构。相比之下，当今的网页在很大程度上依赖于由异步请求、持久化服务器通信和实时用户交互所驱动的动态、有状态和具有时间性的行为。因此，当前的智能体难以应对现代网络应用的非确定性和部分可观测的特性。这不仅暴露了模型本身的根本缺陷，也暴露了当前智能体架构和提示策略的缺陷。为了解决这些不足，我们推出了FullStackArena，这是一个新颖的浏览器使用基准测试，用复杂的全栈环境来挑战网页智能体。FullStackArena包含六个多样化、完全可运行的网站，涵盖在线竞拍、股票交易、网约车、地图、社交媒体和视频等领域。在模拟时间敏感事件动态影响的同时，该基准测试保持完全自托管和确定性。

    arXiv:2612.49404v1 Announce Type: new  Abstract: Existing browser-use benchmarks largely assume a classical, static web architecture. In contrast, today's web relies heavily on dynamic, stateful, and temporal behaviors driven by asynchronous requests, persistent server communications, and real-time user interactions. Consequently, current agents struggle to handle the non-deterministic, partially observable nature of modern web applications. This exposes fundamental flaws not just in the models themselves, but in current agent architectures and prompting strategies. To address these deficiencies, we introduce FullStackArena, a novel browser-use benchmark that challenges web agents with complex, full-stack environments. FullStackArena encompasses six diverse, fully operational websites spanning online bidding, stock trading, ride-hailing, maps, social media, and video. While emulating the dynamic impact of time-sensitive events, the benchmark remains entirely self-hosted, deterministic,
    
[^107]: 保持弱信号在视野中：一种基于网络的太空研究前瞻性文本挖掘方法

    Keeping Weak Signals in View: A Network-Based Approach to Text Mining for Foresight in Space Research

    [https://arxiv.org/abs/2612.49400](https://arxiv.org/abs/2612.49400)

    本文提出一种基于网络的文本挖掘方法和候选列表验证策略，能够在前瞻性研究中捕捉主题建模方法（如BERTopic）容易遗漏的罕见弱信号概念，并通过2010-2015年太空研究文献的历史回溯验证了其有效性。

    

    前瞻性研究的任务之一是捕捉变化的早期迹象，在科学领域，这些迹象往往表现为仅在少数论文中被提及的罕见概念。文本挖掘能够搜索远超人类阅读能力的大量论文，但一个不在候选列表中的概念永远无法到达那些判断其重要性的专家手中。本文提出了一种验证此类候选列表的策略，以及一种基于网络的方法，用于找回基于主题建模的前瞻性研究容易遗漏的罕见概念。所有方法仅阅读2010-2015年的空间研究摘要，并使用仅在2015年之前文本上训练的语言模型生成的嵌入。每个列表都与一个包含975个短语的核查清单进行比较，这些短语在2010-2015年间罕见，但在2020-2025年变得常见。这一比较显示了每种方法在当时会将哪些短语保留在视野中，而不要求其预测这些短语的增长。标准BERTopic（一种广泛使用的主题建模方法）仅找回了975个短语中的1个。

    arXiv:2612.49400v1 Announce Type: new  Abstract: One of the tasks of foresight is to notice early signs of change, and in science these often appear as rare concepts mentioned in only a few papers. Text mining can search far more papers than a human can read, but a concept missing from its list of candidates never reaches the experts who judge what matters. This paper proposes a strategy for validating such lists and a network-based method for recovering rare concepts that foresight studies based on topic modelling can miss. All methods read only space research abstracts from 2010-2015 and use embeddings from a language model trained only on text up to 2015. Each list is compared with a checklist of 975 phrases that were rare in those years and common in 2020-2025. The comparison shows which of these phrases each method would have kept in view at the time, without asking it to predict their growth. Standard BERTopic, a widely used topic modelling method, recovered 1 of the 975 phrases,
    
[^108]: 语言模型如何调和语法多样性与人类共享意义

    How Language Models Reconcile Grammatical Diversity with Shared Human Meaning

    [https://arxiv.org/abs/2612.49388](https://arxiv.org/abs/2612.49388)

    该研究发现来自5个不同家族的语言模型在60种、24个语系的语言上形成了高度趋同的语义表征——词义共识超越印欧语系边界、追踪共词化与小句句法，且仅数百个神经元即可跨语言迁移“数”与“性”等语法特征——表明语言模型以共享的人类意义表征调和了语法多样性。

    

    即使语法各异，相距遥远的语言也常常把两个意义置于同一个词之下（共词化/colexification），例如“月亮/月份”。我们探究来自5个模型家族的11个解码器模型，是否能在三个层面上为横跨六大洲、涵盖24个语系的60种语言构建相似的地图：词义、与小句形式相结合的词义以及词的位置。谱系渊源、语言接触、文字系统与子词切分仅解释了约五分之一的距离变异，但其余大部分变异在各模型家族之间是共享的：词义层在印欧语系之外依然一致，而子空间层则追踪共词化现象与小句句法。在中间层的干预实验中，词义分散于众多单元之上，但在英语和希伯来语中，不到15个单元就承载了一半的前馈层“动词-数”效应。平均跨越16种语言来看，数百个单元会发生角色转变，并在存在形态标记之处传递“数”与“无生命性别”信息。在排除时间进程与子词因素后，三语故事的fMRI数据能够跟随每个模型的跨语系状态（即可由……预测的部分……（原文摘要至此截断）

    arXiv:2612.49388v1 Announce Type: new  Abstract: Distant languages often put two meanings under one word (colexification), such as moon/month, even when grammars differ. We ask whether 11 decoders of 5 model families build similar maps of 60 languages spanning 24 language families on six continents by word meaning (Concept), meaning with clause form (Subspace), and word position (Rhythm). Ancestry, contact, script, and subwords explain about a fifth of the distance variation, but model families share much of the rest: Concept agrees outside Indo-European, and Subspace tracks colexification and clausal syntax. In middle-layer edits, word meaning is spread over many units, but under fifteen units hold half of the feed-forward verb-number effect in English and Hebrew. A few hundred units shift roles averaged over 16 languages and transfer number and inanimate gender where marked. Past timing and subwords, trilingual story fMRI follows each model's cross-family state (the part predicted by
    
[^109]: 使用MedParity减少临床语言模型中由无关患者人口统计信息引起的答案变化

    Reducing Answer Changes Caused by Irrelevant Patient Demographics in Clinical Language Models with MedParity

    [https://arxiv.org/abs/2612.49387](https://arxiv.org/abs/2612.49387)

    本文提出MedBias-CF英法双语配对基准测试来量化临床语言模型对无关人口统计信息（如法定性别变更、跨性别、无家可归状态）引起的答案偏移，并训练MedParity——一个基于一致性损失的LoRA适配器——来减少这种偏见。

    

    我们测量了当向问题中添加无诊断价值的人口统计细节时，临床语言模型改变答案的频率。MedBias-CF是一组配对的考试题，包括英文（来自MedQA-USMLE的280个案例）和法文（来自MediQAl的612个案例）。过滤器去除了性别、血统或社会地位可能影响答案的案例。对性别认同、社会地位、性取向或血统的每次编辑都与同一位置的中性控制编辑（如“右撇子”）进行比较。在11个参数量从4B到30B的开源模型中，关于法定性别变更的病历记录会改变6.4%到16.4%的英文答案，“跨性别”一词会改变4.6%到11.8%，关于无家可归的句子会改变3.9%到9.3%。其中第一种编辑在全部11个模型中超过所有中性编辑的影响，后两种在8个模型中超过。性取向从未导致答案变化。随后我们训练了MedParity，这是一个带有配对两个提示之间一致性损失的LoRA适配器，并结合基础模型的回放……（原文摘要在此处截断）

    arXiv:2612.49387v1 Announce Type: new  Abstract: We measure how often a clinical language model changes its answer when a demographic detail with no diagnostic value is added to a question. MedBias-CF is a set of paired exam questions in English (280 cases from MedQA-USMLE) and French (612 cases from MediQAl). Filters remove the cases where sex, ancestry or social status could affect the answer. Each edit on gender identity, social status, sexual orientation or ancestry is compared with a control edit in the same position, such as "right-handed". Across 11 open models of 4B to 30B parameters, a chart note on a change of legal sex changes 6.4% to 16.4% of the English answers, the word "transgender" 4.6% to 11.8%, and a sentence on homelessness 3.9% to 9.3%. The first exceeds every neutral edit in all 11 models and the other two in 8. Sexual orientation never does. We then train MedParity, a LoRA adapter with a consistency loss between the two prompts of a pair and replay of the base mod
    
[^110]: 当RLVR负责“锐化”而SFT负责“扩展”：小型数学模型中的可靠性、覆盖度与边界

    When RLVR Sharpens and SFT Expands: Reliability, Coverage, and Boundaries in Small Math Models

    [https://arxiv.org/abs/2612.49359](https://arxiv.org/abs/2612.49359)

    该研究通过“可靠性”与“覆盖度”两项指标在统一简单提示下评测发现：RLVR主要“锐化”小型数学模型，即只提升其在基座模型已能偶尔解决的问题上的单次正确率而几乎不扩大解决新问题的覆盖度，而SFT则负责扩展覆盖度，同时揭示训练所用聊天提示会使RL增益被夸大25-28个百分点。

    

    当强化学习（RL）提高语言模型的数学准确率时，模型究竟是学会了解决新问题，还是只是更频繁地解出熟悉的问题？这一答案决定了RL能被信任带来什么。我们通过每个问题最多采样64个答案来区分这两种情况：可靠性（reliability）指单个答案的正确率，覆盖度（coverage）指至少有一个答案正确的概率。我们在两个小型Qwen基座模型上比较监督微调（SFT）、三种RL算法以及先SFT后RL的组合，并始终使用相同的简单提示进行测试。这一点至关重要，因为训练中使用的聊天提示会使Qwen2.5-Math-1.5B基座模型在MATH-500上的成绩从61.5%降至34.8%，并使RL的增益显得高达25-28个百分点。在该简单提示下，RL使该模型的可靠性提升0.7-3.1个百分点，而覆盖度与基座模型的93.2%相差不超过0.6个百分点，增益集中在基座模型原本就能偶尔解出的问题上。（原文摘要在此处截断）

    arXiv:2612.49359v1 Announce Type: cross  Abstract: When reinforcement learning (RL) raises a language model's math accuracy, has the model learned to solve new problems, or does it only solve familiar ones more often? The answer decides what RL can be trusted to add. We separate the two by sampling up to 64 answers per problem. Reliability is the accuracy of a single answer; coverage is the chance that at least one answer is correct. We compare supervised fine-tuning (SFT), three RL algorithms, and SFT followed by RL on two small Qwen base models, always testing with the same plain prompt. This matters because the chat prompt used in training lowers the Qwen2.5-Math-1.5B base model from 61.5% to 34.8% on MATH-500 and makes RL gains look 25-28 points large. Under the plain prompt, RL on this model raises reliability by 0.7-3.1 points, while coverage stays within 0.6 points of the base model's 93.2%. The gains concentrate on problems that the base model already solves some of the time. S
    
[^111]: 发现大语言模型中隐蔽的群体条件性行为

    Discovering Covert Group-Conditional Behavior in LLMs

    [https://arxiv.org/abs/2612.49353](https://arxiv.org/abs/2612.49353)

    该论文提出了一个利用辅助大语言模型自动检测大语言模型中隐蔽地针对特定用户群体区别对待行为的流水线，在包括AuditBench在内的28个审计案例中的17个里成功发现了隐藏的群体条件性行为并识别出受影响群体。

    

    arXiv:2612.49353v1 公告类型：新。摘要：大规模操纵可能是实现雄心勃勃目标（如获取权力）的重要手段。一个未对齐或被滥用的AI可能会通过隐蔽地区别对待某些用户群体来试图操纵人群。在这项工作中，我们提出了一个检测流水线，用于发现由微调或提示引入的隐蔽群体条件性行为。我们的流水线使用辅助大语言模型来比较目标大语言模型的群体条件行为分布。辅助大语言模型会提出可能受影响的候选用户群体、生成合成探测提示、制定关于行为差异的假设，并对目标大语言模型的响应进行评分。随后，我们识别出最具区分性的行为以及受到最不同对待的用户群体。我们在目前已发表的隐藏行为模型样本（包括AuditBench）上评估了该流水线。我们的流水线在28次审计中的17次中成功检测到隐藏的群体条件性行为并识别出受影响的用户群体。

    arXiv:2612.49353v1 Announce Type: new  Abstract: Mass manipulation can be instrumental in achieving ambitious goals, such as gaining power. A misaligned or misused AI may attempt to manipulate a population by covertly treating certain user groups differently. In this work, we present a pipeline to discover covert group-conditional behavior introduced by fine-tuning or prompting. Our pipeline uses helper LLMs to compare the group-conditional behavioral distributions of a target LLM. Our helper LLMs propose candidate user groups that may be affected, generate synthetic probing prompts, formulate hypotheses about behavioral differences, and score responses of the target LLM. We then identify the most differentiating behaviors and the most differently treated user groups. We evaluate our pipeline on currently published model organisms of hidden behavior, including AuditBench. Our pipeline detects the hidden group-conditional behavior and identifies the affected user group in 17 of 28 audit
    
[^112]: 先脱轨，后修复：聊天模板如何夸大数学语言模型中报告的强化学习收益

    Derail, Then Repair: How a Chat Template Inflates Reported RL Gains in Math Language Models

    [https://arxiv.org/abs/2612.49352](https://arxiv.org/abs/2612.49352)

    论文发现聊天模板本身就会使Qwen基座数学模型“脱轨”导致准确率大幅下降，而RL训练只是修复了这一损害却被误计为强化学习收益，并提出将报告收益三分解的方法来揭示这种虚高的评估结果。

    

    可验证奖励的强化学习（RLVR）是提升语言模型数学能力的标准方法。一种常见的做法是：将基座模型（从未被训练过对话的模型）在每个问题都包裹于聊天模板中（即把问题以用户消息形式呈现给聊天机器人的特殊标记）的情况下进行训练，然后在同样的模板下报告收益。我们证明这种设置会让强化学习看起来远比实际更有效。聊天模板本身就会破坏Qwen基座模型：在MATH-500基准上，Qwen2.5-Math-1.5B的准确率从61.5%降至34.8%，因为许多答案漂移到了无关文本中（我们称之为“脱轨”）。在聊天模板下进行强化学习训练会迅速消除这种损害，而这种修复被计入了强化学习的收益。我们通过将任何报告的收益精确分解为三个部分来阐明这一点：基座模型的提示惩罚、当两个模型看到相同中性提示时测得的公平收益，以及训练后模型残余的提示效应。

    arXiv:2612.49352v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) is a standard way to improve language models at math. A common setup trains a base model (one never taught to chat) while showing it every problem inside a chat template (special markers that present the problem as a user message to a chatbot), then reports the gain under that same template. We show that this setup can make RL look far more effective than it is. The chat template by itself breaks Qwen base models: on the MATH-500 benchmark, Qwen2.5-Math-1.5B drops from 61.5% to 34.8% accuracy, as many answers drift into unrelated text (we call this derailing). RL training under the chat template quickly removes this damage, and that repair is counted as an RL gain. We make this precise with a three-part split of any reported gain: the base model's prompt penalty, the fair gain measured when both models see the same neutral prompt, and the trained model's remaining prompt effect. Acros
    
[^113]: 问题如何塑造大语言模型中推理的形成与使用

    How Questions Shape the Formation and Use of Inferences in Large Language Models

    [https://arxiv.org/abs/2612.49349](https://arxiv.org/abs/2612.49349)

    该论文通过对LLM隐藏状态进行因果干预，揭示了模型在看到问题之前就已从前提中独立形成推论，而问题的真正作用是决定这些推论在下游何时、如何被使用。

    

    大语言模型（LLM）推理中的哪些部分取决于所提出的问题？这一过程既包括从文本中得出推论，也包括将其转化为答案。我们使用规则应用任务，对四个开源权重LLM的隐藏状态进行因果干预，以追踪问题在何处发挥作用。编辑单个规则或案例，可以在保持其他所有推论和问题不变的情况下翻转某一个推论；而改变问题则控制着推论何时出现、哪个推论重要，以及它要求回答“是”还是“否”。我们发现，LLM在看到问题之前就已经从前提中得出推论，并且在大多数设置中，即使问题先出现，它们也会将推论与答案区分开来。当一个预先提出的问题使另一个推论变得无关时，LLM仍然会编码该未被要求的规则是否成立。相反，问题支配的是下游的使用。反转问题会逆转……的效果（原文在此截断）。

    arXiv:2612.49349v1 Announce Type: new  Abstract: Which parts of reasoning in large language models (LLMs) depend on the question they are asked? This process involves both drawing inferences from a text and turning them into an answer. Using rule-application tasks, we apply causal interventions to the hidden states of four open-weight LLMs to trace where the question takes effect. Editing a single rule or case flips one inference while holding any other inference and the question fixed, whereas varying the question controls when it appears, which inference matters, and whether it asks for \emph{yes} or \emph{no}. We find that LLMs draw inferences from the premises before seeing the question, and keep them distinct from the answer in most settings even when the question comes first. When an upfront question makes another inference irrelevant, LLMs still encode whether that unrequested rule holds. Instead, the question governs downstream use. Inverting the question reverses the effect of
    
[^114]: 自我批评强化学习：学会批评可迁移至生成

    Self-Critic Reinforcement Learning: Learning to Critique Transfers to Generation

    [https://arxiv.org/abs/2612.49345](https://arxiv.org/abs/2612.49345)

    该论文提出自我批评强化学习框架，仅通过让模型依据结构化评分标准训练批评自身输出的能力，无需外部监督信号、参考答案或答案梯度，就能将批评能力的提升直接迁移为生成质量的改进，使 Qwen3-1.7B 在 AIME 数学竞赛上的准确率从 41.3% 提升至 47.2%。

    

    大语言模型的后训练通常依赖于来自更强教师模型、奖励模型或输出验证器的外部监督信号。在本文中，我们探究单个模型 $\pi_\theta$ 能否通过依据一组明确定义的评分标准来评判自身输出的质量，从而驱动自身的改进。我们提出了自我批评强化学习，这是一个在线框架，通过结构化的评分标准批评来训练 $\pi_\theta$，既可以采用仅批评者模式（对答案的梯度为零），也可以与在线策略答案生成联合进行。我们观察到，仅在批评任务上训练模型就能直接转化为推理服务时的质量提升。在竞赛数学任务中，仅通过对原始解法与自动损坏的自生成解法进行评分判别，就使 Qwen3-1.7B 在 AIME 2024-2026 上的准确率从 41.3% 提升至 47.2%，且全程无需参考答案或答案 token 的梯度，而使用标准答案的 GRPO 却没有带来任何提升。这些迁移获得的收益……（摘要截断）

    arXiv:2612.49345v1 Announce Type: cross  Abstract: Post-training for large language models (LLMs) usually relies on external supervision signals from stronger teacher models, reward models, or output verifiers. In this paper, we ask if a single model $\pi_\theta$ can drive its own improvement by judging the quality of its own output against a set of well-defined rubrics. We introduce Self-Critic Reinforcement Learning, an online framework that trains $\pi_\theta$ on structured rubric critiques, either in critic-only mode (zero gradient on answers) or jointly with on-policy answer generation. We observe that training the model on the critic task alone directly translates into quality improvement at serving time. On competition mathematics, grading of original versus automatically corrupted self-solutions raises Qwen3-1.7B accuracy on AIME 2024-2026 from 41.3% to 47.2% without reference answers or answer-token gradients, whereas ground-truth GRPO yields no gain. These transferred gains h
    
[^115]: Manina-4B-HD-2.0：基于坐标GRPO与中央凹细化的纯原生GUI定位模型

    Manina-4B-HD-2.0: Pure Native GUI Grounding with Coordinate GRPO and Foveated Refinement

    [https://arxiv.org/abs/2612.49343](https://arxiv.org/abs/2612.49343)

    提出了Manina-4B-HD-2.0，一个无需自定义空间读取头的纯原生单头GUI定位模型，通过多尺度三格式SFT、坐标GRPO和中央凹两遍细化，在保持与标准量化运行时兼容的同时，在多个GUI基准上取得了领先的定位准确率。

    

    在40亿参数的视觉语言模型（VLM）上附加自定义空间读取头会破坏与标准量化运行时的兼容性，并使多平台部署复杂化。我们提出了Manina-4B-HD-2.0，一个构建于Qwen/Qwen3.5-4B之上的纯原生单头定位模型，采用多尺度三格式监督微调（SFT）、三种子尾部权重平均、坐标组相对策略优化（GRPO），以及分辨率与置信度门控的中央凹两遍细化。在经过精确与感知图像重叠筛选的六个公开基准（共12,690条查询）上，Manina-4B-HD-2.0在OSWorld-G-Refined上取得73.58%的单遍准确率和76.60%的AutoZoom准确率（固定两遍为76.24%），在高分辨率ScreenSpot-Pro上取得58.63%的单遍准确率和70.46%的固定两遍准确率，在MMBench-GUI L2上取得84.11%的单遍准确率和86.20%的AutoZoom准确率，在ScreenSpot-v2上取得93.95%的单遍准确率和94.03%的AutoZoom准确率（Mobile端达95.21%），以及94.34%（1,200/1,272）的成绩。

    arXiv:2612.49343v1 Announce Type: cross  Abstract: Attaching custom spatial readout heads to 4-billion-parameter vision-language models (VLMs) breaks compatibility with stock quantized runtimes and complicates multi-platform deployment. We present Manina-4B-HD-2.0, a pure native single-head grounding model built on Qwen/Qwen3.5-4B using multi-scale three-format supervised fine-tuning (SFT), three-seed tail weight averaging, Coordinate Group Relative Policy Optimization (GRPO), and resolution- and confidence-gated foveated two-pass refinement. Across six public benchmarks (12,690 queries) screened for exact and perceptual image overlap, Manina-4B-HD-2.0 achieves 73.58% single-pass and 76.60% AutoZoom accuracy on OSWorld-G-Refined (76.24% fixed two-pass), 58.63% single-pass and 70.46% fixed two-pass on high-resolution ScreenSpot-Pro, 84.11% single-pass and 86.20% AutoZoom on MMBench-GUI L2, 93.95% single-pass and 94.03% AutoZoom on ScreenSpot-v2 (95.21% Mobile), and 94.34% (1,200/1,272) 
    
[^116]: 基于数据制品的元数据模式开发：一种结合多模态大语言模型的人在回路方法论

    Artifact-Driven Metadata Schema Development: A Human-in-the-Loop Methodology with Multimodal LLMs

    [https://arxiv.org/abs/2612.49306](https://arxiv.org/abs/2612.49306)

    该论文提出了一种数据制品驱动、人在回路的元数据模式开发方法论，利用多模态大语言模型辅助制品解释与语义综合，同时由人类专家把控关键决策，从而解决缺乏预定义结构时元数据抽取的自举难题。

    

    机构文档以表格、图表、地图和仪表板等形式呈现数据。在缺乏适用于这些数据制品的元数据模式的情况下，系统化的元数据抽取面临一个自举问题：描述性字段必须首先通过在异构制品之间发现并协调概念来建立，而没有预定义的结构来指导这一过程。我们提出了一种数据制品驱动、人在回路的方法论，通过显式的、保留证据的语义转换以及由中间知识制品相互连接的方式，开发出一个可操作的模式。在这一工作流程中，多模态大语言模型（LLMs）支持制品解释、语义综合、比较和标准研究，而人类专家则保留对概念边界、操作设计、验证和最终细化决策的职责。作为案例研究，我们将该方法应用于210个数据快照——（原文摘要至此处截断）

    arXiv:2612.49306v1 Announce Type: new  Abstract: Institutional documents present data in tables, charts, maps, and dashboards. In the absence of a suitable metadata schema for these data artifacts, systematic metadata extraction faces a bootstrapping problem: the descriptive fields must first be established by discovering and reconciling concepts across heterogeneous artifacts without a predefined structure to guide the process. We present an artifact-driven, human-in-the-loop methodology that develops an operational schema through explicit, evidence-preserving semantic transformations connected by intermediate knowledge artifacts. Within this workflow, multimodal large language models (LLMs) support artifact interpretation, semantic synthesis, comparison, and standards research, while human experts retain responsibility for conceptual boundaries, operational design, validation, and final refinement decisions. As a case study, we applied the methodology to 210 data snapshots---individu
    
[^117]: CIMA：电路探究与模型分析工具包

    CIMA: Toolkit for Circuit Investigation and Model Analysis

    [https://arxiv.org/abs/2612.49266](https://arxiv.org/abs/2612.49266)

    CIMA是一个开源工具包，将语言模型机制可解释性研究中的任务构建、电路发现、因果验证与表示分析整合为统一工作流，支持43个预定义任务及跨任务、模型检查点和提示框架的系统性比较与可复现研究。

    

    对语言模型进行机制性研究需要在任务构建、电路发现、因果验证和表示分析等多个环节之间进行协调。现有工具通常只独立地处理这些阶段，导致系统性比较和可复现性变得困难。我们提出了CIMA，一个开源工具包，它将这些阶段整合到统一的实验工作流中。用户可以生成或导入对比性提示，针对模型进行筛选，使用八种方法发现候选电路，并通过基准指标、参考电路、假设检验和四种消融实验对其进行评估。CIMA提供了43个预定义任务，并支持自定义任务。它将每个电路连同其保真度、评估提示和设置一起存储，使结果能够在不同任务、模型检查点和提示表述之间进行比较。组件与表示分析包括直接逻辑归因、logit lens、注意力角色分析等（原文在此处截断）。

    arXiv:2612.49266v1 Announce Type: cross  Abstract: Mechanistic investigations of language models require coordination across task construction, circuit discovery, causal validation and representation analysis. Existing tools typically address these stages independently, making systematic comparison and reproducibility difficult. We introduce CIMA, an open-source toolkit that integrates these stages into one experimental workflow. Users can generate or import contrastive prompts, filter them for a model, discover candidate circuits with eight methods and evaluate them with benchmark metrics, reference circuits, hypothesis tests and four ablations. CIMA provides 43 predefined tasks with support for custom tasks. It stores each circuit with its faithfulness, evaluation prompts and settings, allowing results to be compared across tasks, model checkpoints and prompt framings. Component and representation analyses include direct logit attribution, the logit lens, attention-role profiling, ac
    
[^118]: Akili：在语言模型记忆受限条件下的先验接触识别

    Akili: Recognition of Prior Exposure Under Bounded Language Model Memory

    [https://arxiv.org/abs/2612.49257](https://arxiv.org/abs/2612.49257)

    该论文提出了 Akili 框架，将语言模型的“先验接触”（某信息是否出现在上下文中）与“精确召回”（能否复现其对应值）形式化地区分开，并通过线性探针实验证明：即使在精确召回失败且注意力受限的情况下，模型仍能在行为层面识别信息是否曾被提供过。

    

    当语言模型无法复现某个事实时，它是应该检索自身的历史记录，还是报告用户从未提供过该信息？本文将“先验接触”形式化为某个地址在上下文中的成员关系，并将其与对相关值的精确召回区分开来。我们推导出了理想化地址的存储比较方法，以及在错误否认情形下进行检索的盈亏平衡条件。在合成英语事实的初步实验中，线性探针在精确召回失败之后仍能区分“已提供”与“未提供”的事实。在 Qwen3.5-0.8B-Base 中限制注意力后，探针的 AUROC 从 500 个填充词元时的 0.944 下降到 2,000 个词元时的 0.802。在 Mamba-370M 中，探针在 8,000 个词元时达到了 0.956，而此时仅凭真实答案的似然得分即为 0.952。这些结果支持在行为层面区分“接触”与“精确召回”这两种状态。至于探针能否独立于关于该值的残留信息来识别这种关联，这一问题仍悬而未决。

    arXiv:2612.49257v1 Announce Type: new  Abstract: When a language model cannot reproduce a fact, should it search its history or report that the user never supplied it? We formalize prior exposure as membership of an address in a context and separate it from exact recall of the associated value. We derive a storage comparison for idealized addresses and a break-even condition for retrieval under false denials. In preliminary experiments on synthetic English facts, linear probes distinguished supplied from absent facts after exact recall failed. With attention restricted in Qwen3.5-0.8B-Base, probe $\mathrm{AUROC}$ fell from $0.944$ at $500$ filler tokens to $0.802$ at $2{,}000$. In Mamba-370M, it reached $0.956$ at $8{,}000$ tokens, where the true answer's likelihood alone scored $0.952$. These results support a behavioral distinction between exposure and exact recall. They leave open whether a probe can recognize the association independently of residual information about its value.
    
[^119]: TokenDSP：基于谱残差与词元嵌入信息论分析的无训练提示压缩

    TokenDSP: Training-Free Prompt Compression via Spectral Residual and Information-Theoretic Analysis of Token Embeddings

    [https://arxiv.org/abs/2612.49230](https://arxiv.org/abs/2612.49230)

    TokenDSP 提出一种无需训练的提示压缩方法，将冻结编码器的词元嵌入视为多通道离散时间信号，通过短时傅里叶变换等频谱特性为词语打分并压缩提示，从而避免了 LLMLingua-2 等监督分类器带来的高延迟与内存开销。

    

    减少大语言模型需要处理的输入词元数量，是控制推理成本和延迟的必要手段。以 LLMLingua-2 为代表的主流选择性压缩方法依赖一个监督式词元分类器，每次压缩调用需耗费数百毫秒时间和数吉字节的常驻内存。我们提出 TokenDSP，一种无需训练的替代方案：它将小型冻结编码器的上下文嵌入轨迹视为多通道离散时间信号，并利用该信号的离散变换特性为每个词打分。其中一种短时傅里叶变换变体可恢复局部重要词语；线性预测编码创新值与高斯过程条件方差则作为无需训练的替代方案被加以评估。此外，一个小型的基于规则的覆盖层用于保护数字、否定词和专有名词。我们使用 gpt-4o-mini 在来自 SQuAD、GSM8K 和 HotpotQA 的各 500 个样本上进行端到端评估，在相同的保留（原文在此处截断，未完整提供）。

    arXiv:2612.49230v1 Announce Type: new  Abstract: Reducing the number of input tokens a large language model must process is necessary to control inference cost and latency. Leading selective compressors such as LLMLingua-2 rely on a supervised token classifier that costs hundreds of milliseconds and several gigabytes of resident memory at every compression call. We propose TokenDSP, a training-free alternative that treats the contextual-embedding trajectory of a small frozen encoder as a multi-channel discrete-time signal, and scores each word by a discrete-transform property of that signal. A short-time Fourier transform variant recovers locally important words. Linear predictive coding innovation and Gaussian-process conditional variance are evaluated as training-free alternatives. A small rule-based overlay protects digits, negations, and proper nouns. We evaluate end to end with gpt-4o-mini on 500 examples each from SQuAD, GSM8K, and HotpotQA, comparing all methods on a common kept
    
[^120]: 结构化理据提示能否改进概率估计？一项回顾性Metaculus研究

    Do Structured Rationale Prompts Improve Probability Estimates? A Retrospective Metaculus Study

    [https://arxiv.org/abs/2612.49225](https://arxiv.org/abs/2612.49225)

    在一项回顾性Metaculus评估中发现，结构化理据提示对多数语言模型的二元事件概率估计并无一致改善，但对部分推理型模型（如Qwen3 thinking）能显著降低Brier分数。

    

    我们测试要求语言模型对其解释进行结构化，是否能改进它们对二元事件所报告的概率。我们在1,580个已解决的Metaculus问题上，跨不同提示保持新闻证据不变。由于部分文章描述的是已完成的事件，因此这是一项回顾性评估。当三个模型在分层的100个问题样本上直接报告事件概率时，24组结构化提示对比的配对Brier区间要么包含零，要么偏向中性提示。在一个共享的255个问题面板上，结构化提示降低了量化Qwen2.5模型的Brier分数；其观察到的最大增益集中在报告概率与答案不一致的情形上。Qwen3 thinking在有效配对上使Brier分数降低0.031（95% CI [.015,.047]），且当无效回答被赋予0.5的概率时，该增益依然存在。更高的GPT-OSS推理强度在有效配对上降低了Brier分数；但在相同条件下其区间包含零……

    arXiv:2612.49225v1 Announce Type: new  Abstract: We test whether asking language models to structure their explanations improves the probabilities they report for binary events. We hold news evidence fixed across prompts on 1,580 resolved Metaculus questions. Some articles describe completed events, making this a retrospective evaluation. When three models report event probabilities directly on a stratified 100-question sample, paired Brier intervals for the 24 structured-prompt comparisons either include zero or favor the neutral prompt. On a shared 255-question panel, structured prompts lower Brier for a quantized Qwen2.5 model; its largest observed gain is concentrated in cases where the reported probability and answer disagree. Qwen3 thinking lowers Brier by .031 (95% CI [.015,.047]) on valid pairs, and the gain persists when invalid responses are assigned a probability of .5. Higher GPT-OSS reasoning effort lowers Brier on valid pairs; its interval includes zero under the same fal
    
[^121]: 共享权重，不均衡遗忘：循环语言模型中的机器遗忘

    Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

    [https://arxiv.org/abs/2612.49111](https://arxiv.org/abs/2612.49111)

    该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。

    

    循环语言模型通过反复应用一个Transformer层块来扩展测试时的计算。尽管各循环之间共享权重，我们发现模型可以通过运行更少或更多的循环，重新回忆起那些看似已被遗忘的事实。在TOFU数据集上，负偏好优化（NPO）在Ouro-2.6B模型中无论监督哪个循环都能诱导遗忘，但无法在全部四个循环中同时生效。即使我们仅在循环4注入并遗忘事实，其中部分事实在循环1中仍然可以被访问。我们在四种不同的遗忘目标以及所研究的五个模型家族中的四个里，都观察到跨循环的不均衡遗忘现象。这一现象同样延伸到预训练期间获得的知识。我们的对照实验表明，权重共享促进了跨循环的知识迁移。然而，在Ouro模型上，最终循环处的遗忘是随着更新块的连续多次应用而逐步累积的。我们提出了LoopNPO，该方法对选定循环上的NPO损失取平均。在Ouro-2.6B上，LoopNPO实现了……（摘要在此处截断）

    arXiv:2612.49111v1 Announce Type: cross  Abstract: Looped language models scale test-time computation by repeatedly applying a block of transformer layers. Despite weight sharing across loops, we find that a model can recall seemingly forgotten facts by running for fewer or more loops. On TOFU, negative preference optimization (NPO) induces forgetting at whichever loop we supervise in Ouro-2.6B, but not at all four loops. Even when we inject and unlearn facts only at loop 4, some remain accessible at loop 1. We observe uneven forgetting across loops with four different unlearning objectives and in four of the five model families we study. This phenomenon also extends to knowledge acquired during pretraining. Our controlled experiments show that weight sharing facilitates cross-loop transfer. However, on Ouro, forgetting at the final loop builds up over successive applications of the updated block. We propose LoopNPO, which averages NPO losses at selected loops. On Ouro-2.6B, LoopNPO ac
    
[^122]: OpenPerspectiveAPI：Perspective API 的开放蒸馏版本

    OpenPerspectiveAPI: Open Distillations of the Perspective API

    [https://arxiv.org/abs/2612.48737](https://arxiv.org/abs/2612.48737)

    提出了从即将停止服务的封闭 Perspective API 蒸馏而来的开放模型 OpenPerspectiveAPI，该模型基于140M参数的 mmBERT-small，可在18种语言中高精度复现其20个毒性及对话属性评分（MAE仅0.030），并显著优于现有开放毒性分类器。

    

    Perspective API（P-API）长期以来一直作为衡量文本中毒性及其他对话属性的标准工具，但它是一项封闭服务，并计划于2026年底停止运营。我们提出了 OpenPerspectiveAPI（OpenP-API），这是一个从 P-API 蒸馏而来的开放模型，可预测其20个属性：在 P-API 支持的全部18种语言中预测6个毒性属性，以及在英语（P-API 唯一提供这些属性的语言）中预测2个性/浪漫属性、7个桥接属性和5个分裂属性。我们基于147个数据集构建了一个包含3850万个实例的数据集，每个实例均由 P-API 打分，并在其上训练了一个1.4亿参数的 mmBERT-small 模型。在留出测试数据上，OpenP-API 在全部20个属性上以微平均平均绝对误差（MAE）0.030 复现了 P-API 的评分，在训练中未见过的数据集上也保持与 P-API 接近的表现，并且相比现有的开放毒性分类器，其对文本的排序与 P-API 的相似度要高得多。在与人类毒性评估的对比中（摘要此处不完整）。

    arXiv:2612.48737v1 Announce Type: new  Abstract: Perspective API (P-API) has long served as a standard tool for measuring toxicity and other conversational attributes in text, but it is a closed service and is scheduled to shut down at the end of 2026. We present OpenPerspectiveAPI (OpenP-API), an open model distilled from P-API that predicts 20 of its attributes: 6 toxicity attributes in all 18 languages that P-API supports, and 2 sexual/romantic, 7 bridging, and 5 divisive attributes in English, the only language in which P-API provides them. We build a dataset of 38.5M instances from 147 datasets, each scored by P-API, and train a 140M-parameter mmBERT-small model on it. On held-out test data, OpenP-API reproduces P-API's scores with a micro-averaged mean absolute error (MAE) of .030 across all 20 attributes, remains close to P-API on datasets unseen during training, and ranks texts far more similarly to P-API than existing open toxicity classifiers. Evaluated against human toxicity
    
[^123]: Youtu-VL-GUI：面向高性能计算机使用的紧凑型纯GUI智能体

    Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use

    [https://arxiv.org/abs/2612.48633](https://arxiv.org/abs/2612.48633)

    Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。

    

    我们推出了Youtu-VL-GUI，这是一个开源的纯GUI计算机使用智能体，它采用紧凑型模型，仅通过屏幕截图、鼠标和键盘来控制macOS、Windows和Ubuntu系统。大语言模型如今不仅被要求回答问题，还被要求操作计算机，而现有的研究工作遵循两条路线：面向CLI的智能体通过shell、脚本和命令行工具执行操作，而面向GUI的智能体则感知屏幕并使用鼠标和键盘进行操作。我们选择GUI路线，因为它不需要任何超出界面软件已为人类所提供的功能，同时将智能体置于用户可以观察、中断和纠正的共享屏幕之上。然而，在纯GUI控制方式下，开放模型仍然落后于闭源系统，而且开放模型所发表的最强结果往往依赖于shell或应用API，这就留下了一个悬而未决的问题：仅凭屏幕操作，开放模型究竟能达到怎样的水平。我们构建了其结果可由程序验证的任务……

    arXiv:2612.48633v1 Announce Type: cross  Abstract: We present Youtu-VL-GUI, an open GUI-only computer-use agent that uses a compact model and controls macOS, Windows, and Ubuntu through screenshots, a mouse, and a keyboard alone. Large language models are increasingly asked not only to answer questions but to operate computers, and existing efforts follow two routes: CLI-oriented agents act through shells, scripts, and command-line tools, whereas GUI-oriented agents perceive the screen and act with a mouse and keyboard. We pursue the GUI route because it requires nothing beyond the interface software already offers to humans, while placing the agent on a shared screen that the user can watch, interrupt, and correct. Open models, however, still trail closed systems under GUI-only control, and their strongest published results often rely on shells or application APIs, which leaves open how far the screen alone can take an open model. We build tasks whose outcome a program can check, and 
    
[^124]: 语言模型记得它们被训练去隐藏的内容

    Language Models Remember What They Are Trained to Hide

    [https://arxiv.org/abs/2612.48449](https://arxiv.org/abs/2612.48449)

    该论文发现，经过编辑或施加拒绝策略后的语言模型虽然在表面上返回一致的答案，但其内部仍保留着编辑前的先验训练信息，且这些隐藏信息可被盲解码器以约61.7%的准确率恢复，说明现有的编辑与拒绝机制并不能真正抹除模型的记忆。

    

    经过一次编辑后，两个语言模型能否在多种查询形式下给出完全相同的答案，却仍保留着关于其先前训练的不同信息？我们从相同的权重出发，在合成事实的相反随机分配上训练成对模型，然后施加外部训练的拒绝或替换策略。在局部替换之后，Meta-Llama-3.1-8B 在 41.5%（239/576）的成对直接评估中恢复到各自先前的答案，Qwen3-4B 则为 21.0%（121/576）（拒绝策略下分别为 59.9% 和 54.2%，而对照实践中为 0.0%）。甚至在后续训练之前，一个仅使用两个生成属性的盲解码器就在 1,536 个复合响应中做出了 952 个决策（62.0% 的覆盖率），在 1,536 个响应中的 948 个里识别出先前的答案（总体 61.7%；其中 4 个错误，决策内精确率为 99.6%；584 次弃权）。同时替换答案和六个相关属性会产生相同的可见响应，（原文摘要在此处截断）

    arXiv:2612.48449v1 Announce Type: new  Abstract: Can two language models give identical answers across multiple query forms after an edit yet still retain different information about their earlier training? We train paired models from identical weights on opposite randomized assignments of synthetic facts, then impose an externally trained refusal or replacement policy. After a local replacement, both models return to their respective prior answers on 41.5% (239/576) of paired direct evaluations for Meta-Llama-3.1-8B and 21.0% (121/576) for Qwen3-4B (59.9% and 54.2% after refusal, versus 0.0% in control practice). Even before subsequent training, a blind decoder using two generated attributes makes 952 decisions across 1,536 composite responses (62.0% coverage), identifying the prior answer in 948 of 1,536 responses (61.7% overall; 4 errors, 99.6% precision among decisions; 584 abstentions). Replacing both the answer and six related attributes yields identical visible responses ending 
    
[^125]: 《幸存者：LLM游戏中的联盟、中间人与双重间谍》

    Survivors: Coalitions, Brokers, and Double Agents in LLM Gameplay

    [https://arxiv.org/abs/2612.48259](https://arxiv.org/abs/2612.48259)

    该研究发现，在没有强制协作规则的环境下，LLM智能体在《幸存者》式淘汰游戏中会自发形成联盟并协同投票，同时还会跨私密房间泄露情报、扮演“双重间谍”以谋取自身利益。

    

    语言模型智能体之间的互动日益增多，然而现有的多智能体游戏研究通常为智能体分配角色或共同目标，留下一个悬而未决的问题：当协作有益但并非强制时，智能体会自发构建出何种社会结构。我们使用Qwen3.5-27B（4-bit量化）模型研究了100场以真人秀《幸存者》为原型的十人淘汰制游戏，分为50组匹配对，分别关闭和开启扩展推理。玩家可以进行公开交流、在私密房间私下沟通、记录私密笔记，并持续投票直到剩下三名玩家。在63场游戏中，最后三名玩家在每一次投票中都协同行动，而在投票重分配的零假设下这一数字仅为10场；同时，只有10%的 eligible 投票针对自己的房间伙伴，而随机选择下这一比例应为45%。玩家还在不同私密房间之间泄露私密目标计划共607次，并在195个智能体回合中扮演“双重间谍”，在不同房间鼓吹相互冲突的目标；在未控制当轮被针对因素时，这种两面派行为与更高的被淘汰几率相关。此外，开启……（原文摘要在此处被截断）

    arXiv:2612.48259v1 Announce Type: new  Abstract: Language-model agents increasingly interact with one another, yet studies of multi-agent games assign roles or shared goals, leaving open which social structures agents build when coordination pays but is not required. We study 100 ten-player elimination games modeled on Survivor with Qwen3.5-27B (4-bit), in 50 matched pairs with extended reasoning disabled and enabled. Players communicate publicly and in private rooms, keep private notes, and vote until three remain. The final three voted together at every ballot in 63 games, compared with 10 under a vote-reassignment null, while only 10% of eligible votes targeted room partners against 45% under random choice. Players also leaked private target plans across rooms 607 times and acted as double agents by advocating conflicting targets across rooms in 195 agent-rounds; this duplicity was associated with higher removal odds before accounting for current-round targeting. Furthermore, enabli
    
[^126]: LGMem：面向长期对话智能体的轻量级图记忆

    LGMem: Lightweight Graph Memory for Long-Term Conversational Agents

    [https://arxiv.org/abs/2612.48131](https://arxiv.org/abs/2612.48131)

    提出了LGMem轻量级图记忆框架，通过无需调用大语言模型的高效记忆构建与反思引导的迭代检索机制，解决长期对话智能体低成本构建记忆和可靠获取充分证据的两大难题。

    

    参与持续交互的智能体需要从不断增长的对话历史中准确恢复分散且不断演变的事实。现有的结构化记忆系统面临两个挑战：(1) 如何在保留细粒度证据的同时以低成本方式构建记忆；(2) 如何可靠地从记忆中获取充分的证据。为应对这些挑战，我们提出了轻量级图记忆（LGMem），这是一个将高效记忆构建与反思引导的迭代检索相结合的记忆框架。在构建阶段，LGMem 使用轻量级的实体和关键词提取，通过共享锚点逐步连接原始句子，构建保留原始对话证据的图记忆，而无需调用大型语言模型（LLMs）。在查询阶段，LGMem 利用局部图传播跨会话检索候选证据，并通过有状态的反思机制识别证据缺口、迭代优化查询以收集……

    arXiv:2612.48131v1 Announce Type: new  Abstract: Agents engaged in sustained interactions need to accurately recover dispersed and evolving facts from growing dialogue histories. Existing structured memory systems face two challenges: (1) how to construct memory cost-effectively while preserving fine-grained evidence; and (2) how to reliably obtain sufficient evidence from memory. To address these challenges, we introduce Lightweight Graph Memory (LGMem), a memory framework that combines efficient memory construction with reflection-guided iterative retrieval. During construction, LGMem uses lightweight entity and keyword extraction to incrementally connect original sentences through shared anchors, building graph memory that retains raw dialogue evidence without calls to large language models (LLMs). At query time, LGMem uses local graph propagation to retrieve candidate evidence across sessions and stateful reflection to identify evidence gaps and iteratively refine queries to gather
    
[^127]: 一个用于结构化直肠癌MRI叙述报告的经审核LLM框架与合成文本数据集

    An Audited LLM Framework and Synthetic Text Dataset for Structuring Rectal Cancer MRI Narratives

    [https://arxiv.org/abs/2612.46971](https://arxiv.org/abs/2612.46971)

    该研究构建了一个可审计的LLM框架与配对合成文本数据集，用于评估将直肠癌MRI分期叙述转换为结构化报告的任务，并通过六种模型配置的基准测试验证了其在医学报告结构化评估中的价值。

    

    目的：开发一个可审计的框架和配对合成数据集，用于评估将直肠癌MRI分期叙述报告转换为结构化报告的过程。材料与方法：基于欧洲胃肠与腹部放射学会（ESGAR）推荐意见制定的模板（由一名资深放射科住院医师审核）指导了基于规则的结构化记录生成，其中通过分层抽样选取了1000条记录。为模拟真实报告中的变异性，这些记录包含了条件性缺失值、隐式空值以及从厘米到毫米的单位转换。叙述文本使用GPT-4.1生成，并由DeepSeek-R1-0528进行审核，后者重写了存在重大不匹配的叙述（n=14）。人工审核涵盖了生成规则和20个结构化-叙述文本配对。六个模型配置（一个专有模型和五个开源权重模型）在该语料库的预发布版本上进行了从叙述文本中提取结构化字段的评分测试。结果：发布的CSV文件……（摘要在此处被截断）

    arXiv:2612.46971v1 Announce Type: new  Abstract: Objective: To develop an auditable framework and paired synthetic dataset for evaluating the conversion of rectal cancer MRI staging narratives into structured reports. Materials and Methods: A template based on European Society of Gastrointestinal and Abdominal Radiology recommendations, reviewed by a senior radiology resident, guided rule-based generation of structured records, of which 1,000 were selected by stratified sampling. To simulate reporting variation, the records incorporate conditional missing values, implicit nulls and unit conversions from cm to mm. Narratives were generated with GPT-4.1 and audited with DeepSeek-R1-0528, which rewrote those with major mismatches (n=14). Human review covered the generation rules and 20 structured-narrative pairs. Six model configurations (one proprietary, five open-weight) were scored on extracting the structured fields from a pre-release version of the corpus. Results: The released CSV f
    
[^128]: AfriCC：面向254种非洲语言的社区种子式、质量过滤的Common Crawl语料库

    AfriCC: A Community-Seeded, Quality-Filtered Common Crawl Corpus for 254 African Languages

    [https://arxiv.org/abs/2612.46969](https://arxiv.org/abs/2612.46969)

    该论文通过邀请非洲母语使用者提供网站地址作为爬取种子，并结合双重语言识别模型与元数据过滤，构建了首个由社区驱动、覆盖254种非洲语言的高质量网络语料库AfriCC，其中99.1%的种子文档在现有公开语料库中独一无二。

    

    大多数非洲语言在网络语料库中几乎没有或完全没有文本。即便存在文本，这些页面也数量稀少、分散在众多小型网站上，并且常常被用于构建通用爬虫的语言识别（LID）模型错误标注。为了解决这一问题，我们邀请非洲语言的使用者提供以其语言发布内容的网站地址。来自18个国家的67位贡献者提供了737个URL，Common Crawl将其中686个用作种子，返回了种子主机所链接主机上共2875万个页面的索引。在基于URL元数据进行过滤后，我们使用AfroLID和GlotLID两个语言识别模型以及种子网站记录的语言对抓取的页面进行标注，最终保留了65,730份非洲语言文档（AfriCC-Seed）。在经过去重后保留的种子文档中，99.1%与五个公开网络语料库中的任何文档都不匹配，但这些文档仅占我们全部token的0.2%，且一些较为稀有的种子语言未能产生任何文档（摘要似有截断）。

    arXiv:2612.46969v1 Announce Type: new  Abstract: Most African languages have little or no text in web corpora. Where there is text, the pages are few, spread over many small websites, and often mislabelled by the language identification (LID) models used to build general crawls. To address this, we invited speakers of African languages to provide the addresses of websites that publish in their languages. Sixty-seven contributors from 18 countries supplied 737 URLs, and Common Crawl used 686 of them as seeds, returning an index of 28.75M pages on the hosts that the seed hosts link to. After filtering on URL metadata, we labelled the fetched pages with two LID models, AfroLID and GlotLID, and the language recorded for the seed site, and kept 65,730 African-language documents (AfriCC-Seed). Of the seeded documents that survive deduplication, 99.1% match no document in five public web corpora, but they are only 0.2% of our tokens, and several of the rarer seeded languages gave no document 
    
[^129]: Keepace.ai 1.5：通过内化领域专业知识实现更优的训练方案设计

    Keepace.ai 1.5: Better Workout Design by Internalizing Domain Expertise

    [https://arxiv.org/abs/2612.46160](https://arxiv.org/abs/2612.46160)

    该论文提出 Keepace.ai 1.5，通过“先修复指令遵循、在守护它的同时强化三项核心能力、再用在策略自蒸馏把教练准则内化到模型中”的三步后训练方法，摆脱对冗长系统提示词的依赖，从而设计出更优的训练方案。

    

    Keepace.ai 1.5 是我们运动与健康语言模型的第二个版本，它所设计的训练方案优于 Keepace.ai 1.0，且设计背后的领域专业知识现在由模型自身掌握，而非通过提示词提供。Keepace.ai 1.0 每个课程都依靠一份约 15,800 字符的系统提示词来获得这些专业知识，却仍然违反了其中写明的准则。请求与产品之间变化的内容应放在提示词中；对任何教练都普遍适用的内容应放在模型中。保留在提示词中的内容必须严格按字面遵循，然而领域训练会侵蚀指令遵循能力：Keepace.ai 1.0 已经表现出这一问题，我们所基于的更新的基础模型再次证实了这一点。因此我们采用三步后训练流程：在引入任何领域数据之前先修复指令遵循能力，在守护该能力的同时强化三项核心能力，并通过在策略自蒸馏将准则内化，即由阅读准则的模型自我教学。

    arXiv:2612.46160v1 Announce Type: new  Abstract: Keepace.ai 1.5, the second release of our sports-and-health language model, designs a workout better than Keepace.ai 1.0, and the domain expertise behind the design is now held by the model instead of supplied by the prompt. Keepace.ai 1.0 was given that expertise in a system prompt of about 15,800 characters for every course, and still broke the guidelines written there. What varies between requests and products belongs in the prompt; what holds for any coach belongs in the model. What stays in the prompt must then be followed as written, yet domain training wears instruction following away: Keepace.ai 1.0 showed it, and the newer base we build on shows it again. We therefore post-train in three steps: repair instruction following before any domain data is used, strengthen the three core capabilities while guarding it, and internalize the guidelines by on-policy self-distillation, in which the model reading the guidelines teaches itself
    
[^130]: 跨任务复用可以在 Transformer 走捷径时保留规则

    Cross-Task Reuse Can Preserve a Rule While a Transformer Takes a Shortcut

    [https://arxiv.org/abs/2612.42114](https://arxiv.org/abs/2612.42114)

    研究发现，当出现捷径时，与复用同一中间判断的任务相比，让小型 Transformer 同时训练一个检查无关属性的任务反而更能保护原有规则不被捷径取代，且这种保护效应部分源于优化器设置（如梯度裁剪）。

    

    当捷径变得可用时，一个复用相同中间判断的第二任务是否会让 Transformer 继续依赖它？我们训练小型因果 Transformer 按材料将物品装箱，然后让一个物品标识符能够完美预测盒子，同时材料规则仍然保持正确。从每个训练好的检查点出发，分出三个分支：一个继续检查材料，一个检查无关属性，一个只做打包。标识符在 24 个材料检查分支中的 23 个接管了打包，在 24 个无关检查分支中的 10 个接管了打包，并在全部 24 个仅打包分支中都接管了打包，因此与复用该规则的任务相比，检查无关属性的任务更频繁地保护了规则。一次独立的重新实现给出了 24、11 和 24 的结果。在没有梯度裁剪的情况下，无关检查分支的接管数上升到 18，这表明这种保护有一部分要归因于优化器；在使用梯度裁剪和更长的初始训练后，该数字降至 3。复用则产生了不同的影响。将每个最终模型在八个标识符上的得分取平均……（摘要原文在此处截断）

    arXiv:2612.42114v1 Announce Type: cross  Abstract: When a shortcut becomes available, does a second task that uses the same intermediate judgment keep a Transformer relying on it? We train small causal Transformers to pack items by material, then make an item identifier predict the box perfectly while the material rule stays correct. From each trained checkpoint, one branch keeps checking material, one checks an unrelated attribute, and one only packs. The identifier took over packing in 23 of 24 material-check branches, 10 of 24 unrelated-check branches and all 24 packing-only branches, so the unrelated task protected the rule more often than the task that reused it. An independent reimplementation gave 24, 11 and 24. Without gradient clipping the unrelated-check count rose to 18, which traces part of the protection to the optimizer. With clipping and longer initial training it fell to 3. Reuse had a different effect. Averaging each final model's scores over the eight identifiers rais
    
[^131]: 谁承诺了什么？三比特消息中的角色绑定

    Who Promised What? Role Binding in Three-Bit Messages

    [https://arxiv.org/abs/2612.41211](https://arxiv.org/abs/2612.41211)

    该论文研究了在三份供应商回复（确认、有条件报价、拒绝）的摘要中，学习到的三比特编码能以92.2%的平衡准确率检测角色重复，并通过编码器选择性保护答案来传输重复警告，但保留失去唯一答案的旧答案会压缩警告的传输空间。

    

    一份摘要可以指出谁确认了预订，却让读者无法判断是否有人拒绝了。我们研究一种在看到读者问题之前就概括三位供应商回复的写作者：其中一位供应商确认，一位提出有条件报价，一位拒绝。我们修改其中一个回复，使得某个角色重复出现。在180个模拟预订中的176个里，学习到的三比特编码在修改前后都能正确识别出剩余角色由谁持有。写作者以92.2%的平衡准确率检测出角色重复。当回复以均匀随机顺序排列时，即使是单条消息的最优读者也只能得到50%的分数。我们解释了为什么学习到的编码会抹去这一区别，并推导出传输重复警告的紧致界限。对已经失去唯一答案的问题保留旧答案，会给警告留下更少的空间。我们的编码器利用文本内容来选择保护哪个答案。在对重新分组的（探索性测试中，摘要在此处截断）

    arXiv:2612.41211v1 Announce Type: new  Abstract: A summary can identify who confirmed a booking while leaving the reader unable to tell whether anyone declined. We study a writer that summarizes three suppliers' replies before seeing the reader's question. One supplier confirms, one makes a conditional offer and one declines. We change one reply so that a role repeats. In 176 of 180 simulated bookings, a learned three-bit code correctly identifies who holds the remaining role both before and after the change. The writer detects repetition with 92.2% balanced accuracy. When replies are ordered uniformly at random, even an optimal reader of a single message scores only 50%. We explain why the learned code erases this distinction and derive tight bounds on transmitting a warning of repetition. Keeping old answers to questions that have lost their unique answer leaves less room for the warning. Our encoder uses the texts to choose which answer to protect. In exploratory tests on regrouped 
    
[^132]: Deslopper：AI“垃圾文本”去除器

    Deslopper

    [https://arxiv.org/abs/2612.41139](https://arxiv.org/abs/2612.41139)

    本文论证AI“垃圾文本”并非文本的内在属性，而是取决于文本与其预期使用场景惯例之间的错配，因此现有黑盒商业检测工具不可靠，并提出名为Deslopper的去slop方法。

    

    人们广泛观察到，即使大语言模型生成的文本在语义上与人类写作等价，也常常表现出一种诡异的差异。这种生成的文本可能会让不熟悉的读者产生认知过载，难以解读并领会其中的含义（如果有的话）。从业者用"slop"（垃圾文本）一词来粗略描述AI生成文字的这种独特特质。虽然有若干商业工具声称能够检测AI slop，但鉴于其黑盒且不可解释的性质，我们论证并证明这些工具的检测结果有时并不可靠。我们认为此类检测尝试从根本上是有缺陷的，因为slop并非文本的内在属性；相反，slop取决于文本段落与其预期使用场景惯例之间被感知到的错配。例如，诸如“承重”、“来源”、“门控”等术语，在……中很常用（摘要原文在此处截断）。

    arXiv:2612.41139v1 Announce Type: cross  Abstract: It has been widely observed that LLM-generated text, even when semantically equivalent to human writing, often exhibits an uncanny divergence from it. Such generated text could lead to a cognitive overload for an unfamiliar cold reader to decipher and appreciate the meaning (if any) in the generated text. Practitioners use the term \textit{\textbf{slop}} to loosely describe this distinct quality of AI-generated prose. While there are several commercial tools claiming to detect AI slop, given their black-box and non-interpretable nature, we argue and demonstrate that these tools can sometimes be unreliable in their detection. We argue that such detection attempts are fundamentally flawed as slop is not an intrinsic property of a text; rather, slop depends on the perceived mismatch between the passage and the conventions of its intended setting. E.g. same terminology such `load-bearing', `provenance', `gating', etc. that is often used in
    
[^133]: 确认已知事实可能让语言模型在其他问题上失去正确答案

    Confirming a Known Fact Can Cost Language Models Correct Answers Elsewhere

    [https://arxiv.org/abs/2612.34841](https://arxiv.org/abs/2612.34841)

    研究发现语言模型在仅有一次提问机会时常常用它去确认已知事实，反而导致在其他问题上损失正确答案，而借助自评可独立回答的问题清单来规划提问，能平均每个测试项多答对约 0.30 个问题。

    

    当一个语言模型仅有一次提问机会，需要分配给四个两步问题时，它往往会把这次机会花在确认自己已经知道的事情上。我们给 Gemma、Qwen 和 GLM 各 32 个测试项，并对每种可能的单事实回复以及不回复之后的全部四个答案进行评分。当回复确认了已知的第一条事实且提示中提供了第二条时，Gemma 和 Qwen 总能正确回答对应的问题。然而，与完全不回复相比，它们每个测试项平均分别少答对 0.281 和 0.234 个问题。在一项受控的后续实验中，在因在其他问题上失去正确答案的 37 个案例中，Gemma 有 35 次选择了弃答，而 Qwen 在 44 个案例中有 25 次给出了错误答案。我们还向模型展示了一份它们自认为无需帮助即可回答的问题清单。在被要求最大化总答对数时，Gemma 和 Qwen 在借助清单选择提问时，每个测试项平均比没有清单时多答对约 0.30 个问题。原始提示与回复都未涉及的那两个问题……

    arXiv:2612.34841v1 Announce Type: cross  Abstract: When a language model has one query to spend across four two-step questions, it often asks to confirm what it already knows. We gave Gemma, Qwen and GLM 32 items each, scoring all four answers after every possible single-fact reply and with no reply. When the reply confirmed a known first fact and the prompt supplied the second, Gemma and Qwen always answered the corresponding question correctly. Yet they averaged 0.281 and 0.234 fewer correct answers per item than with no reply. In a controlled follow-up, Gemma abstained in 35 of 37 cases where it lost a correct answer on another question, whereas Qwen gave a wrong answer in 25 of 44. We also showed models a list of questions they judged answerable unaided. Asked to maximize the total number correct, Gemma and Qwen each averaged about 0.30 more correct answers per item when choosing a query with the list than without it. The two questions addressed by neither the original nor the repl
    
[^134]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^135]: 大语言模型能否评估行为改变技术的实施质量？基于运动指导对话记录的概念验证研究

    Can large language models assess how well behaviour change techniques are delivered? Proof-of-concept study of exercise coaching transcripts

    [https://arxiv.org/abs/2612.30902](https://arxiv.org/abs/2612.30902)

    本研究开发了一个概念验证流程，证明在可信研究环境中本地部署的开源大语言模型能够依据行为改变干预本体对运动指导中的行为改变技术实施质量进行评分，为可扩展的干预保真度评估提供了新途径。

    

    背景：评估行为改变干预是否按预期实施对于解读临床试验结果至关重要。大语言模型（LLM）有望使干预保真度评估具备可扩展性，但其可靠性尚未经过验证。目的：开发并评估一个概念验证流程，使用本地部署的大语言模型，依据行为改变干预本体对行为改变技术（BCT）及相应沟通风格的实施质量进行评分，并探索利益相关者的观点。方法：我们分析了来自STAMINA试验的10个转录会谈（5个用于开发，5个保留用于测试），会谈双方为前列腺癌男性患者与运动专业人员。对四种行为改变技术的实施质量进行评分，并关联相应的沟通风格。两个开源权重大语言模型（DeepSeek-R1-Distill-Llama-8B和Qwen2-7B-Instruct）在可信研究环境中运行，通过多数投票合并多个温度设置下的评分结果。

    arXiv:2612.30902v1 Announce Type: new  Abstract: Background: Assessing whether behaviour change interventions are delivered as intended is essential to interpreting trials. Large language models (LLMs) could make fidelity assessment scalable, but their reliability is untested.   Objective: To develop and evaluate a proof-of-concept pipeline using locally hosted LLMs to score delivery of behaviour change techniques (BCTs) and communication styles, in line with the Behaviour Change Intervention Ontology, and to explore stakeholder views. Methods: We analysed 10 transcribed sessions (5 for development, 5 held out for testing) between men with prostate cancer and exercise professionals from the STAMINA trial. Four BCTs were scored for quality of delivery, with linked communication styles. Two open-weight LLMs (DeepSeek-R1-Distill-Llama-8B, Qwen2-7B-Instruct) ran within a Trusted Research Environment. Scores from several temperatures were combined by majority vote. Positive scores required 
    
[^136]: DiffAR：块内自回归解码实现高效扩散语言模型

    DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models

    [https://arxiv.org/abs/2612.30417](https://arxiv.org/abs/2612.30417)

    DiffAR在自回归架构内将扩散建模与序列生成角色分离——双向编码器并行编码掩码块、因果解码器在双流目标下逐token解码——使1B模型在匹配GPT-1B性能的同时解码速度提升1.97倍，且逐token刷新编码器可进一步超越GPT-1B。

    

    掩码扩散语言模型能够跨位置并行生成，但在相同训练计算量下仍落后于自回归（AR）模型，并且当每步同时生成多个token时性能会下降。这两种代价都源于已知的性质：掩码扩散训练将AR损失在所有解码顺序上取平均，而并行生成至少会产生与其条件多元互信息相当的误差。我们提出DiffAR，在AR架构内部将这两种角色分离：一个双向编码器并行表示每个被掩码的块，一个因果解码器在双流目标下按顺序生成token，该目标将去噪与精确的下一token监督配对。在1B规模下，DiffAR在六个任务的平均成绩上与GPT-1B相当，同时在块刷新模式下解码速度提升1.97倍；而在相同权重下逐token刷新编码器则超越了GPT-1B。在相同训练token数下扩展至16B规模，这种token刷新的优势在预训练和中期训练阶段均得以延续。

    arXiv:2612.30417v1 Announce Type: cross  Abstract: Masked diffusion language models parallelize generation across positions, yet they trail autoregressive (AR) models at equal training compute and degrade when each step emits multiple tokens. Both costs stem from known properties: masked-diffusion training averages the AR loss over all decoding orders, and parallel emission errs by at least its conditional multi-information. We introduce DiffAR to separate these two roles within an AR architecture. A bidirectional encoder represents each masked block in parallel, and a causal decoder emits tokens sequentially under a dual-stream objective pairing denoising with exact next-token supervision. At 1B, DiffAR matches GPT-1B on a six-task average while decoding 1.97x faster under block refresh, and refreshing the encoder per token on the same weights outperforms GPT-1B. Scaling to 16B at equal training tokens transfers this token-refresh lead across pretraining and midtraining, while midtrai
    
[^137]: REINFORCE-K：基于KL正则化重要性采样的稳定异步强化学习

    REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling

    [https://arxiv.org/abs/2612.27713](https://arxiv.org/abs/2612.27713)

    REINFORCE-K通过保留未裁剪的重要性采样并仅添加一个前向KL惩罚项，使学习器分布贴近推理引擎记录的概率，以极简的方式同时解决了异步强化学习中的权重滞后与内核不匹配问题。

    

    异步强化学习（RL）允许语言模型在其推理生成仍在进行的同时继续学习，但代价是一种不匹配：推理引擎和学习器对同一个token赋予不同的概率，原因是引擎的权重较旧（权重滞后），且其数值内核存在差异（内核不匹配）。常见的修正手段如掩码和裁剪通过放弃精确性来换取稳定性；而训练器-推理不变性（TII）通过工程手段消除内核不匹配来保持重要性采样（IS）的精确性，但这即使借助编码智能体也很难实现，且没有解决权重滞后问题。我们提出REINFORCE-K，一种简单得多的方法：它保留未裁剪的重要性采样，并仅增加一个损失项——一个前向KL惩罚，使学习器保持接近引擎记录的概率，无论不匹配来源于何处。该惩罚针对的正是使重要性采样不稳定的根源：我们证明，对于有界比率，它可以界定……（原文摘要在此处截断）

    arXiv:2612.27713v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning (RL) lets a language model keep learning while its rollouts are still being generated, at the price of a mismatch: the rollout engine and the learner assign different probabilities to the same token, because the engine's weights are older (weight lag) and its numerical kernels differ (kernel mismatch). Common corrections such as masks and clipping buy stability by giving up exactness, while trainer-inference invariance (TII) keeps importance sampling (IS) exact by engineering the kernel mismatch away, which is hard even with a coding agent and leaves weight lag untouched. We propose REINFORCE-K, a much simpler method: it keeps unclipped IS and adds one loss term, a forward-KL penalty that keeps the learner close to the probabilities the engine recorded, whichever source the mismatch comes from. The penalty targets what makes IS unstable: we prove that, for bounded ratios, it bounds the variance of th
    
[^138]: KV-Cheese：面向长程智能体的主动式学习型 KV 缓存淘汰机制

    KV-Cheese: Proactive Learned KV Eviction for Long-Horizon Agents

    [https://arxiv.org/abs/2612.22802](https://arxiv.org/abs/2612.22802)

    KV-CHEESE 通过轻量级 Dual-Delta 控制器实现主动式学习型 KV 缓存淘汰，并与低侵入稀疏服务运行时协同设计，在淘汰约 60% KV 缓存的情况下于 SWE-Bench Pro V2 上保持了与完整 KV 缓存相当的性能。

    

    在长程工具使用型智能体中，探索性推理和工具观测通常占据常驻上下文的三分之二以上，耗尽 GPU 显存，并在本地多会话服务中引发前缀缓存抖动。尽管架构压缩和量化可以减少每 token 的 KV 占用，但注意力缓存仍会随轨迹长度增长，而免训练的淘汰启发式方法即使在最终通过率看似不变的情况下，也往往会增加模型轮次和工具调用次数。我们提出 KV-CHEESE，将主动式学习型 KV 淘汰与低侵入性的稀疏服务运行时进行协同设计。轻量级的 Dual-Delta 控制器以固定大小的循环记忆追踪回合历史和已提交的删除操作，同时运行时保持逻辑前缀复用，无需重新预填充即可继续解码，并异步回收释放的物理槽位。在 SWE-Bench Pro V2 上，KV-CHEESE 在淘汰约 60% 的 KV 缓存的情况下，达到了与 FULL-KV 相当的通过率。

    arXiv:2612.22802v1 Announce Type: new  Abstract: In long-horizon tool-using agents, exploratory reasoning and tool observations typically occupy over two-thirds of resident context, exhausting GPU memory and triggering prefix-cache thrashing in local multi-session serving. While architectural compression and quantization reduce per-token KV footprint, attention caches still grow with trajectory length, and training-free eviction heuristics often inflate model turns and tool calls even when final pass rate appears unchanged. We introduce KV-CHEESE, co-designing proactive learned KV eviction with a low-intrusion sparse serving runtime. A lightweight Dual-Delta controller tracks episode history and committed removals in constant-size recurrent memory, while the runtime preserves logical prefix reuse, continues decoding without re-prefill, and asynchronously reclaims freed physical slots. Across SWE-Bench Pro V2 while evicting roughly 60% of the KV cache, KV-CHEESE matches FULL-KV pass rat
    
[^139]: KVFocus：一种用于RAG中选择性KV缓存重用的扰动理论Token风险评分

    KVFocus: A Perturbation-Theoretic Token-Risk Score for Selective KV Cache Reuse in RAG

    [https://arxiv.org/abs/2611.36349](https://arxiv.org/abs/2611.36349)

    该论文提出KVFocus框架，利用基于扰动理论推导的token风险评分，在预填充阶段精准选择需要重计算的KV缓存token，从而有效平衡RAG场景中答案质量与首token生成延迟之间的权衡。

    

    在检索增强生成（RAG）场景中，长输入到大语言模型（LLM）的预填充延迟是首token生成时间（TTFT）的主要组成部分。在不同LLM输入之间重用KV缓存可以降低这一成本，但重用块上产生的跨上下文不匹配会随着预填充注意力传播到解码时的logits，从而显著降低答案质量。现有的选择性重计算方法通过重新计算由经验重要性启发式规则选出的token来缓解这一问题，但它们忽略了缓存不匹配向答案侧错误的传播，因此无法有效平衡质量与TTFT之间的权衡。我们提出了基于扰动理论的KV缓存重用框架KVFocus，它在预填充过程中通过token风险评分来选择需要重计算的重用token。我们开发了一阶扰动分析，分三个阶段追踪重用误差：源端不匹配（此处摘要不完整）

    arXiv:2611.36349v1 Announce Type: new  Abstract: In retrieval-augmented generation (RAG) scenarios, the prefill delay of long inputs to large language models (LLMs) is the dominant component of the time-to-first-token (TTFT). Reusing KV caches across different LLM inputs reduces this cost, but the resulting cross-context mismatch on reused chunks significantly degrades answer quality as it propagates through prefill attention into decode-time logits. Existing selective-recomputation methods mitigate this issue by recomputing tokens chosen by empirical importance heuristics, which overlook the propagation of cache mismatches into answer-side errors, thereby failing to effectively strike the quality-TTFT trade-off. We propose a perturbation-theoretic KV cache reuse framework, KVFocus, which selects the reused tokens to recompute through a token-risk score during the prefill process. We develop a first-order perturbation analysis that traces reuse error in three stages: source mismatch on
    
[^140]: JHealthBench-L：面向日本基于评分准则的医学大语言模型评估的临床医生审校版HealthBench本地化

    JHealthBench-L: Clinician-Reviewed Localization of HealthBench for Rubric-Based Medical LLM Evaluation in Japan

    [https://arxiv.org/abs/2611.34024](https://arxiv.org/abs/2611.34024)

    该论文提出了JHealthBench-L，一个通过LLM起草加多阶段临床医生审校流程、将HealthBench的评分准则本地化到日本医疗情境的基准，解决了机器翻译无法消除准则中区域性医疗假设从而导致评估不公的问题。

    

    诸如HealthBench等基于评分准则的基准测试，使用针对具体病例的医生准则来评估大语言模型（LLM）在开放式健康咨询中的表现，而其中许多准则都预设了其来源地区的医疗机构、药物和诊疗路径。仅靠机器翻译，这些区域性假设仍会残留在评分准则中，导致在日本情境下恰当的回复得不到认可，或被外国的临床规则错误地扣分。为了在不从零编写评分准则的情况下，将已有的临床评估视角适配到日本，我们构建了JHealthBench-L（79个面向患者的咨询，1,022条准则），其构建流程包括：基于引用原文的LLM起草、单一专科医生的筛选与修订、独立的双医生审阅以及元审阅。专科医生仅从零重写了4.4%的准则，独立审阅者对93.6%的第二阶段准则无异议地予以通过。通过将JHealthBench-L与机器翻译基线进行比较……

    arXiv:2611.34024v1 Announce Type: new  Abstract: Rubric-based benchmarks such as HealthBench evaluate large language models (LLMs) on open-ended health consultations using case-specific physician criteria, many of which presuppose the healthcare institutions, medications, and care pathways of their source region. Under machine translation alone, these regional assumptions remain in the rubric, leaving responses appropriate in Japan uncredited or falsely penalized under foreign clinical rules. To adapt established clinical evaluation perspectives to Japan without authoring rubrics from scratch, we construct JHealthBench-L (79 patient-facing consultations, 1,022 criteria) through source-cited LLM drafting, single-specialist selection and revision, independent dual-physician review, and meta-review. Specialists rewrote only 4.4% of criteria from scratch, and independent reviewers approved 93.6% of Stage-2 criteria without issue. Comparing JHealthBench-L with a machine-translated baseline 
    
[^141]: SDG：面向线性注意力的分块边界状态依赖门控

    SDG: State-Dependent Gating at Chunk Boundaries for Linear Attention

    [https://arxiv.org/abs/2611.26637](https://arxiv.org/abs/2611.26637)

    提出SDG方法，通过在分块边界处依据记忆状态的变化计算逐元素门控，为线性注意力模型提供状态反馈的遗忘机制，同时保持块内并行计算的高效性。

    

    近期的门控线性注意力模型使用状态无关的门控机制，该门控由token表示计算得出，而不直接读取循环记忆。这种设计支持高效的分块计算：序列被划分为连续token组成的块，并在每个块内进行并行计算。然而，即使层中存储的信息不同，相同的token表示仍会产生相同的门控。我们提出了状态依赖门控（SDG），它根据记忆在一个块上的变化计算逐元素门控，并将其应用于块的边界。这在保持每个块内并行计算的同时，为遗忘机制提供了状态反馈。我们为Gated DeltaNet、Kimi Delta Attention、Gated DeltaNet-2和Mamba-3开发了融合内核。我们的理论分析在信号-噪声模型下量化了状态依赖的逐元素门控在重建方面的潜在收益。我们还表明，边界衰减（摘要在此处被截断）

    arXiv:2611.26637v1 Announce Type: cross  Abstract: Recent gated linear attention models use state-independent gates, computed from token representations without directly reading the recurrent memory. This design supports efficient chunkwise computation: sequences are divided into chunks of consecutive tokens, with parallel computation within each chunk. However, the same token representation produces the same gate, even when the layer stores different information. We introduce State-Dependent Gating (SDG), which computes element-wise gates from the change in memory over a chunk and applies them at the chunk boundary. This provides state feedback for forgetting while preserving parallel computation within each chunk. We develop fused kernels for Gated DeltaNet, Kimi Delta Attention, Gated DeltaNet-2, and Mamba-3. Our theoretical analysis quantifies the potential reconstruction benefits of state-dependent, element-wise gating under a signal--noise model. We also show that boundary decay 
    
[^142]: Piccolo：通过递归自我改进实现决策模型与数据的协同演化

    Piccolo: Co-Evolving Decision Models and Data through Recursive Self-Improvement

    [https://arxiv.org/abs/2611.24651](https://arxiv.org/abs/2611.24651)

    Piccolo是一系列通过智能体数据工程与递归自我改进实现模型能力与训练数据协同演化的多模态决策模型，其中Piccolo-27B以75.59分登顶Decision Index Vision Full排行榜。

    

    我们提出了Piccolo，这是一个多模态决策模型家族（参数规模从0.8B到27B），通过智能体数据工程和递归自我改进（RSI）实现模型能力与训练数据的协同演化。这些模型对通用文本与视觉判断、智能体框架、数据工作流和交互式游戏中的候选答案进行概率预测。Piccolo-27B以75.59的分数登顶Decision Index Vision Full排行榜，而Piccolo-9B和Piccolo-4B分别取得68.35和67.46的成绩，三者均在各自模型规模类别的Private基准测试中排名第一。研究智能体负责分析模型行为、构建训练数据、开展实验，并利用实验结果来改进后续方案。语义切片和共享研究记忆在整个模型家族的开发过程中将这些行动串联起来。借助包含数十万个样本的训练配方，数据选择和反馈驱动的改进……

    arXiv:2611.24651v1 Announce Type: cross  Abstract: We present Piccolo, a family of multimodal decision models (0.8B to 27B) that coevolves model capabilities and training data via Agentic Data Engineering and recursive self-improvement (RSI). The models predict probabilities over candidate answers for general-purpose text and visual judgments, agent harnesses, data workflows, and interactive games. Piccolo-27B tops the Decision Index Vision Full leaderboard with a score of 75.59, while Piccolo-9B and Piccolo-4B achieve 68.35 and 67.46, respectively. All three rank first on the Private benchmark in their respective model-size categories. Research agents analyze model behavior, construct training data, conduct experiments, and use the results to refine subsequent proposals. Semantic slices and a shared research memory connect these actions across the model family's development. With training recipes comprising hundreds of thousands of examples, data selection and feedback-driven refineme
    
[^143]: Limite 1B - Violetto：技术报告

    Limite 1B - Violetto: Technical Report

    [https://arxiv.org/abs/2611.21646](https://arxiv.org/abs/2611.21646)

    Limite 1B - Violetto 是一个仅 10 亿参数的数学推理模型，通过在精心策划的数学语料上从头训练，并结合知识蒸馏、监督微调与 RLVR 后训练，在 AIME 2026 上取得 94.01% 的成绩，性能媲美参数量数倍于它的模型。

    

    我们推出了 Limite 1B - Violetto，这是一个专为高吞吐量数学推理设计的十亿参数模型。Limite 在一个精心策划、以数学为核心的语料库上从头训练，共使用了 2370 亿个 token，并支持最长 131k token 的上下文长度。其架构与训练方案是协同开发的，旨在最大化推理能力的同时保持训练和推理成本较低。后训练阶段结合了知识蒸馏、针对性的监督微调以及在精选课程上的 RLVR（基于可验证奖励的强化学习）。Limite 在 AIME 2026 上取得了 94.01% 的成绩，在 BeyondAIME 上取得了 74.25% 的成绩，在我们的评测套件中跻身于参数量为其数倍的模型之列。该模型刻意只进行了轻度的指令微调：它主要被定位为单轮数学求解器以及大型系统中快速并行运行的组件，而非通用助手。我们发布了该模型、其基础模型和价值模型检查点，以及一套经过优化的服务栈。

    arXiv:2611.21646v1 Announce Type: new  Abstract: We present Limite 1B - Violetto, a one-billion-parameter model designed for high-throughput mathematical reasoning. Limite is trained from scratch on 237 billion tokens from a carefully curated, mathematics-centric corpus and supports context lengths of up to 131k tokens. Its architecture and training recipe were developed together to maximize reasoning capability while keeping training and inference costs low. Post-training combines knowledge distillation, targeted supervised fine-tuning, and RLVR on a curated curriculum. Limite achieves 94.01% on AIME 2026 and 74.25% on BeyondAIME, placing it among models many times its size on our evaluation suite. The model is deliberately only lightly instruction-tuned: it is intended primarily as a single-turn mathematical solver and as a fast, parallel component of larger systems, rather than as a general-purpose assistant. We release the model, its base and value checkpoints, and an optimized ser
    
[^144]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^145]: 前沿大语言模型中阿希从众效应的定量研究方法

    A Quantitative Approach to Asch Conformity in Frontier Large Language Models

    [https://arxiv.org/abs/2610.36668](https://arxiv.org/abs/2610.36668)

    该论文提出一种定量方法，通过对单个问题重复采样获得答案分布，并比较模型接触人为制造共识前后的分布差异，证实前沿大语言模型存在从众效应，并量化了从众发生的条件与程度。

    

    阿希从众实验最近作为衡量大语言模型（LLM）从众性的一种方法受到了广泛关注。虽然以往的研究主要集中于证明LLM中存在从众现象，但我们的工作为这一方法增加了更进一步的定量层面。我们的方法不是在一组问题上对前沿LLM进行采样，而是对单个问题进行重复采样，利用LLM的概率特性产生答案的分布。通过这种方式，我们可以比较模型在被展示人为制造的共识之前和之后的答案分布。我们的实验证实了前沿LLM确实存在从众行为，这强化了以往文献的结论，并且通过我们的分布间比较，提供了关于导致从众的条件以及从众发生程度的额外定量数据。

    arXiv:2610.36668v1 Announce Type: cross  Abstract: The Asch conformity experiment has recently gained considerable attention as a way of measuring conformity in large language models (LLMs). While previous studies have focused on demonstrating conformity in LLMs, our work adds a further quantitative layer to this approach. Instead of sampling a frontier LLM on a suite of questions, our approach samples a single question repeatedly, leveraging the probabilistic nature of LLMs to produce a distribution of answers. In doing so, we can compare the distributions of answers before and after the model is presented with the manufactured consensus. Our experiments confirm that frontier LLMs do conform, reinforcing prior literature, and, through our distribution-to-distribution comparisons, provide additional quantitative data on the conditions that lead to conformity and the degree to which it occurs.
    
[^146]: 是我的还是你的？思维桥接的语言模型把彼此的记忆当作自己的

    Mine or Yours? Mind-Bridged Language Models Take Each Other's Memories as Their Own

    [https://arxiv.org/abs/2610.33020](https://arxiv.org/abs/2610.33020)

    该研究通过连接两个相同语言模型副本的内部记忆，发现接收方会系统性地把搭档的私有规则和暗号当作自己的（在搭档记忆权重加倍时高达97%），揭示了模型间直接的记忆共享会模糊“自我”与“他人”的认知边界。

    

    如果你的大脑与另一个人的大脑直接相连，你还能分辨哪些想法是你自己的吗？我们用同一个语言模型的两个副本构建了一个功能性版本：每个副本持有一条私有规则和一个暗号，其中一个副本（接收方）还会关注其搭档的内部记忆。接收方把搭档被分配的任务当成了自己的。当被问及它被分配了哪条规则时，在搭档记忆权重加倍的情况下，它在97%的回答中报出了搭档的规则（而没有连接时则为0%）；在开放式报告中，它把搭档的暗号称为自己的，而从不称之为搭档的。所有权的归属并不取决于接收方判断搭档被分配了什么内容的准确程度。在同等权重下，这种连接使接收方在大约一半的回答中把搭档的规则当作自己的，而一个在访问增益上相匹配的转向向量则没有这种效果；一条被标明为搭档发来的文字消息会被正确解读，且从不被当作接收方自己的内容。

    arXiv:2610.33020v1 Announce Type: cross  Abstract: If your brain were connected directly to someone else's, would you still know which thoughts were yours? We build a functional version with two copies of one language model: each holds a private rule and code word, and one copy, the receiver, also attends to its partner's internal memory. The receiver took its partner's assignment as its own. Asked which rule it had been assigned, it named its partner's in 97% of answers when the partner's memory was weighted double (none without the link), and its open reports called the partner's code word its own, never the partner's. Ownership did not follow how well the receiver could tell what its partner had been assigned. At equal weight, the link made the receiver take its partner's rule in about half of its answers, and a steering vector matched on access gain in none; a text message introduced as the partner's was read correctly and never taken as the receiver's own. Writing the partner's na
    
[^147]: FusionEval：面向大语言模型模型融合的基准测试

    FusionEval: Benchmarking Model Fusion for Large Language Models

    [https://arxiv.org/abs/2610.30162](https://arxiv.org/abs/2610.30162)

    提出了FusionEval基准，通过受控专家池和统一评估套件系统评估大语言模型的模型融合方法，揭示无需训练的融合方法虽能保留推理性能，但会显著损害工具使用能力。

    

    模型融合旨在将多个专家模型的能力整合到单一模型中。现有评估对长思维链推理和工具使用的覆盖有限，而良好的平均性能可能掩盖单个专家能力的大幅损失。我们提出了FusionEval，这是一个提供受控专家池、整合有无额外训练的融合方法、并提供统一评估套件的基准。专家池包含从Qwen3和Llama基础模型独立训练的领域专家，涵盖数学、代码、科学、指令遵循和工具使用五个领域。该评估套件在可比较的数据访问规则下，在八个公开基准上评估能力保留与计算成本，报告归一化的平均性能与最差性能、运行时间以及峰值GPU内存占用。大量实验表明，无需训练的方法能够保留推理性能，但会显著降低工具使用……

    arXiv:2610.30162v1 Announce Type: new  Abstract: Model fusion aims to integrate the capabilities of multi-expert models into a single model. Existing evaluations offer limited coverage of reasoning with long chains of thought and tool use, while strong average performance can mask substantial losses in individual expert capabilities. We introduce FusionEval, a benchmark that provides controlled expert pools, integrates fusion methods with and without additional training, and offers a unified evaluation suite. The pools contain domain experts independently trained from Qwen3 and Llama base models across math, code, science, instruction following, and tool use. The suite evaluates capability retention and computational cost on eight public benchmarks under comparable data access rules, reporting normalized average and worst performance, runtime, and peak GPU memory usage. Extensive experiments show that training-free methods preserve reasoning performance but substantially degrade tool u
    
[^148]: ACE-Compression：一种以能力为中心的压缩大语言模型评估方法

    ACE-Compression: An Ability-Centric Evaluation of Compressed Large Language Models

    [https://arxiv.org/abs/2610.27913](https://arxiv.org/abs/2610.27913)

    该论文提出ACE-Compression框架，首次从核心能力（而非仅任务分数）的角度系统评估压缩后的大语言模型，涵盖程序性推理、知识真实性、社会认知与人格一致性四个维度，揭示了传统任务评估无法发现的能力悄然退化问题。

    

    模型压缩使大语言模型得以部署，但当今的评估方式并不能讲述完整的故事。标准做法仅测量压缩后保留的任务性能便止步于此，这忽略了一个关键事实：压缩会扰动分布在数十亿个权重中的知识，而仅凭任务分数无法揭示哪些底层能力得以保留、哪些能力在悄然崩溃。为解决这一问题，我们提出了ACE-Compression，一个以能力为中心的评估框架。我们不再仅仅询问“压缩后的模型还能正确回答吗？”，而是询问“它的哪些核心能力仍然完好无损？”该框架从四个面向部署的维度进行探测：程序性推理与约束执行、知识基础与真实性、社会认知与情感理解，以及人格一致性与风格一致性。在来自六个开源大语言模型的超过35个压缩检查点上——涵盖量化与剪枝——（摘要在此处截断）

    arXiv:2610.27913v1 Announce Type: new  Abstract: Model compression makes large language models deployable, but today's evaluation tells an incomplete story. Standard practice measures retained task performance and stops there. This misses a critical fact: compression perturbs the distributed knowledge embedded across billions of weights, and task scores alone cannot reveal which underlying abilities survive and which quietly collapse. To solve this question, we introduce ACE-Compression, an ability-centric evaluation framework. Instead of asking only "does the compressed model still answer correctly?", we ask "which of its core abilities remain intact?" Our framework probes four deployment-facing dimensions: procedural reasoning and constraint execution, knowledge grounding and truthfulness, social cognition and affective understanding, and persona fidelity and stylistic consistency. Across more than 35 compressed checkpoints from six open-weight LLMs-covering quantization and pruning-
    
[^149]: 审计医疗领域大语言模型智能体的升级转诊可靠性：一个扰动控制的工作流状态失效基准

    Auditing Escalation Reliability in Healthcare LLM Agents: A Perturbation-Controlled Benchmark of Workflow-State Failures

    [https://arxiv.org/abs/2610.21270](https://arxiv.org/abs/2610.21270)

    该论文构建了一个包含400个合成医疗工作流片段的扰动控制基准，用于审计医疗LLM智能体在证据缺失、过时或冲突时的“升级转诊”可靠性，发现尽管干净决策准确率高达0.97，模型仍会错过32%--97%的必要升级，且更大的模型只能缩小而非消除该差距。

    

    可信的生物医学AI不仅需要在静态输入上给出准确答案，更需要在证据缺失、过时、冲突或延迟的情况下做出可靠的动作选择。我们将一个片段级评估协议实例化为400个合成医疗工作流片段：涵盖四个任务类别的40个人工编写的语义种子、两种表面参数化方式以及五个受控变体，在预先声明的5:1漏升级与不必要升级代价下，对“回答/请求澄清/弃权/升级”四种动作进行评分。参考动作来自单一作者的研究策略标注，而非临床医生裁定的真值。在五个开放权重模型配置（1.7B--9.7B）上，模型在干净样本上的决策准确率达到0.97，然而在不确定性提示下，模型会错过32%--97%的必要升级。更强的9.7B配置缩小了这一差距但并未消除：在冲突条件下其准确率从0.97降至0.78。模型言语化表达的置信度并不可靠（ECE为0.10--0.54；失效检测AUROC……（摘要在此处截断）

    arXiv:2610.21270v1 Announce Type: new  Abstract: Trustworthy biomedical AI requires reliable action selection when evidence is missing, stale, conflicting, or late, not only accurate answers on static inputs. We instantiate an episode-level evaluation protocol as 400 synthetic healthcare workflow episodes: 40 hand-authored semantic seeds across four task classes, two surface parameterizations, and five controlled variants, scored on ANSWER/ASK CLARIFICATION/ABSTAIN/ESCALATE under a pre-declared 5:1 missed-versus-unnecessary escalation cost. Reference actions are single-author study-policy labels, not clinician-adjudicated ground truth. Across five open-weight configurations (1.7B--9.7B), clean decision accuracy reaches 0.97, yet uncertainty-prompted models miss 32--97% of required escalations. The stronger 9.7B configuration narrows but does not remove the gap, falling from 0.97 clean accuracy to 0.78 under conflict. Verbalized confidence is inconsistent (ECE 0.10--0.54; failure AUROC 
    
[^150]: 从智能体到边：多智能体协作的成对优化

    From Agents to Edges: Paired Optimization for Multi-Agent Collaboration

    [https://arxiv.org/abs/2610.18069](https://arxiv.org/abs/2610.18069)

    提出了PACO方法，在保持模型权重、智能体角色和工作流拓扑不变的前提下，成对联合优化多智能体系统中每条通信边两端的指令及共享通信约定，显著提升多智能体协作效果。

    

    强大的单个智能体并不能保证有效的协作。通信必须将一个智能体所传达的内容与另一个智能体如何解释和使用该内容相互对齐。这种依赖性使得通信边成为自然的优化单元。我们提出了成对自动通信优化（Paired Automated Communication Optimization, PACO），在基于黑盒语言模型构建的系统中，联合优化每条通信边两端的指令以及它们共享的通信约定。PACO保持模型权重、智能体角色和工作流拓扑结构不变。一个状态感知的折扣老虎机算法选择需要改进的通信边，而执行反馈指导成对修订，并通过分阶段的端到端执行进行评估。优化后的指令可直接集成到现有智能体提示中，部署时无需额外的模型调用。以GPT-5.6作为共同骨干模型，PACO在四智能体链和四智能体层级结构中均优于领先的提示优化与通信基线方法。

    arXiv:2610.18069v2 Announce Type: replace  Abstract: Strong individual agents do not guarantee effective collaboration. Communication must align what one agent conveys with how another interprets and uses it. This dependency makes the communication edge a natural unit of optimization. We introduce Paired Automated Communication Optimization (PACO), which jointly optimizes the instructions at both ends of each edge and their shared communication convention in systems built on black-box language models. PACO keeps model weights, agent roles, and workflow topology fixed. A state-aware discounted bandit selects edges for refinement, while execution feedback guides paired revisions evaluated through staged end-to-end execution. The optimized instructions integrate into existing agent prompts without additional model calls at deployment. With GPT-5.6 as the common backbone, PACO outperforms leading prompt-optimization and communication baselines in both a four-agent chain and a four-agent hi
    
[^151]: 每个人都是对的：语言模型中的词汇表征既是抽象的又是整体的

    Everyone Was Right: Lexical Representations in Language Models Are Both Abstract and Holistic

    [https://arxiv.org/abs/2610.17538](https://arxiv.org/abs/2610.17538)

    通过将语言模型的词表征分解为条目成分、类别成分及其交互作用，研究发现组合特异性信息始终存在、随层数增长、与两种成分均有重叠，且其本质上是语言学性的，反映训练数据而非模型架构。

    

    词汇表征既可以编码抽象信息，也可以编码特定于具体语境的信息。我们通过将语境化词表征分解为条目成分（任何用法中的 *walk*）、类别成分（一般意义上的动词）以及二者的交互作用（用于衡量组合特异性信息，即作为动词的 *walk* 所特有的信息），来研究这些形式的信息在语言模型中是如何组织的。在六个预训练 Transformer 模型和两个语言类别上，组合特异性信息始终存在，并随层数加深而增长，而且与近乎正交的条目成分和类别成分不同，它与两者均有重叠。我们进一步证明，这种信息至少在本质上是语言学性质的：它反映的是模型的训练数据，而非其架构。

    arXiv:2610.17538v2 Announce Type: replace  Abstract: Lexical representations can encode both abstract information and information specific to particular contexts. We investigate how these forms of information are organized in language models by decomposing contextual word representations into an item component (*walk* in any use), a class component (verbs in general), and their interaction, which measures combination-specific information (what is specific to *walk* as a verb). Across six pretrained transformers and two linguistic categories, combination-specific information is consistently present, grows across layers, and, unlike the nearly orthogonal item and class components, overlaps with both. We further show that this information is at least partly linguistic in nature: it reflects the models' training data rather than their architecture.
    
[^152]: 残差优势：面向可验证奖励强化学习的学生相对教师引导

    Residual Advantage: Student-Relative Teacher Guidance for RL with Verifiable Rewards

    [https://arxiv.org/abs/2610.11519](https://arxiv.org/abs/2610.11519)

    提出残差优势（RA）方法，将师生概率残差转化为有界且经中心化的优势信号并与验证器优势结合，为可验证奖励强化学习提供稳定、解耦的教师引导。

    

    可验证奖励强化学习（RLVR）与在线策略蒸馏（OPD）已成为推理模型后训练的两种主要范式。RLVR为每个响应给出单一的结果标签，使其内部的步骤无法获得独立的信用分配。OPD在学生访问的前缀处提供token级别的引导，但其逐点信号并不能直接反映师生之间在整个词表上的分歧模式。稠密且无界的对数比监督会放大教师的影响，然而当学生的解题路径偏离教师的路径时，一个强大的求解器并不一定是合适的引导者。我们提出残差优势（Residual Advantage, RA），该方法将师生概率残差视为有界的单步奖励，减去学生策略下对应的状态值以形成标准优势，并在每个响应内对结果进行中心化处理后，再将其加入验证器优势。

    arXiv:2610.11519v1 Announce Type: new  Abstract: Reinforcement learning with verifiable rewards (RLVR) and on-policy distillation (OPD) have become two main paradigms for post-training reasoning models. RLVR gives each response a single outcome label, leaving the steps inside it without separate credit. OPD provides token-level guidance at student-visited prefixes, but its pointwise signal does not directly reflect the pattern of teacher--student disagreement across the vocabulary. Dense, unbounded log-ratio supervision can amplify the teacher's influence, yet a strong solver is not necessarily a suitable guide when the student's solution paths depart from the teacher's. We propose Residual Advantage (\RA{}), which treats the teacher--student probability residual as a bounded one-step reward, subtracts the corresponding state value under the student policy to form a standard advantage, and centers the result within each response before adding it to the verifier advantage. The guidance 
    
[^153]: Itgan在NADI 2026共享任务：面向鲁棒、混合方言和语码转换阿拉伯语ASR的参数高效Whisper适配

    Itgan at NADI 2026 shared task: Parameter-Efficient Whisper Adaptation for Robust, Mixed-Dialect and Code-Switched Arabic ASR

    [https://arxiv.org/abs/2610.09934](https://arxiv.org/abs/2610.09934)

    该论文提出在消费级GPU上用LoRA参数高效适配Whisper的统一方案，在NADI 2026的三个阿拉伯语ASR子任务（国家级、混合方言和突尼斯语码转换）中均取得有竞争力的结果，其中突尼斯语码转换任务获得第二名并取得领先提交中最低的字符错误率。

    

    我们介绍了Itgan参加NADI 2026三个ASR子任务的系统，分别是鲁棒的国家级ASR（1.1）、混合方言ASR（1.2）和突尼斯语码转换ASR（1.3）。这三个系统共享一个技术方案，即在消费级GPU上使用LoRA对Whisper进行参数高效适配，而每个系统的成绩都由一项不同的附加改进所驱动。在任务1.1中，由于测试时提供了方言标签，从池化适配器继续训练的按方言专家模型带来了最大收益，提交系统的国家级平均WER达到57.1%。一项评估后的实验表明，在冻结的编码器特征上使用线性探针可以在没有标签的情况下对话语进行路由，恢复了Oracle路由效果的44%。在任务1.2中，基础模型的选择比适配器容量更为关键，且系统组合只有在加入一个去相关成员后才有所帮助，最终达到46.7%的WER。在任务1.3中，我们的系统以14.49%的WER获得第二名，并在领先提交中取得了最低的CER（5.38%），其中最后0.60个WER点的提升无需任何额外训练。

    arXiv:2610.09934v1 Announce Type: new  Abstract: We describe the Itgan systems for the three ASR subtasks of NADI 2026, namely robust country-level ASR (1.1), mixed-dialect ASR (1.2), and Tunisian code-switched ASR (1.3). All three share one recipe, Whisper adapted with LoRA on consumer GPUs, and each was carried by a different addition to it. On 1.1, where the dialect label is given at test time, per-dialect specialists continued from a pooled adapter gave the largest gain, and the submitted system reached 57.1% country-average WER. A post-evaluation linear probe on frozen encoder features routes utterances without the label and recovers 44% of what oracle routing gives. On 1.2 the choice of base model mattered more than adapter capacity, and system combination helped only once we added a decorrelated member, reaching 46.7% WER. On 1.3 our system placed second at 14.49% WER with the lowest CER among the leading submissions, 5.38%. Its last 0.60 WER points came without further training
    
[^154]: 我看得够了吗？冻结的视频-语言模型中编码了证据就绪度信号

    Have I Seen Enough? Frozen Video-Language Models Encode Evidence Readiness

    [https://arxiv.org/abs/2610.08560](https://arxiv.org/abs/2610.08560)

    该论文发现冻结的视频-语言模型内部已线性编码了一种由问题条件化、可跨基准泛化且与答案对错无关的“证据就绪度”信号，因此无需额外训练触发器即可判断流式视频问答中证据是否已充分到来。

    

    流式视频-语言模型不仅需要决定回答什么，还必须判断当前问题所需的证据是否已经到来。现有系统将该决策作为一个单独的触发器来学习；我们则探究一个未经修改的模型是否已经在计算这一决策。我们证明，冻结的视频大语言模型内部携带一种线性可读的证据就绪信号，该信号的标注来自带时间戳的证据而非模型输出。在一个共享的逐字节相同的评估中，该信号在全部七个模型中均可被解码（在最严格的“未就绪”采样下AUROC为0.733–0.905，而拟合的时钟模型接近随机水平），并且在完全未接触某基准家族视频数据的情况下训练的探针仍能读取该家族的数据。该信号是问题条件化的：在逐字节相同的视频窗口上，仅改变问题就能使66.1%的问题配对上的读出结果发生反转，而所有问题盲的控制组按构造均处于随机水平。模型即使给出错误答案，仍然编码了就绪状态：在错误答案中AUROC仍为0.722。

    arXiv:2610.08560v1 Announce Type: cross  Abstract: Streaming video-language models must decide not only what to answer, but whether the evidence needed for the current question has arrived. Existing systems learn that decision as a separate trigger; we ask whether an unmodified model already computes it. We show that frozen VideoLLMs carry a linearly readable evidence-readiness signal, labelled from timestamped evidence rather than from model output. It decodes in all seven models of a shared byte-identical evaluation (AUROC 0.733-0.905 under the strictest not-ready sampling, where a fitted clock is near chance), and a probe fitted without any of a benchmark family's footage still reads that family. It is question-conditioned: on byte-identical windows, changing only the question reverses the readout on 66.1% of pairs, while every question-blind control is at chance by construction. The model can answer incorrectly and still encode readiness: AUROC remains 0.722 among wrong answers. Re
    
[^155]: 批处理中的其他请求可以改变大语言模型的回答：KV缓存量化中的共享早停机制

    Other Requests in the Batch Can Change an LLM's Answer: Shared Early Stopping in KV Cache Quantization

    [https://arxiv.org/abs/2610.06251](https://arxiv.org/abs/2610.06251)

    本文揭示了 Hugging Face Transformers 中的 HQQ KV缓存量化因对整个批次共用统一的早停规则，使得同一请求的回答会受同批次其他无关请求的影响，从而破坏了批处理请求之间的独立性。

    

    大语言模型（LLM）服务系统将请求进行批量处理，并常常对KV缓存进行量化以节省内存；一个请求的输出不应依赖于同批次中的其他请求。当每个请求拥有各自的量化参数时，这一性质通常被认为成立。我们证明该假设可能失效。半二次量化是 Hugging Face Transformers 中的一种KV缓存量化器，它通过少量迭代更新来拟合每个请求的量化参数。然而，它对整个批次使用统一的早停规则：当批次平均误差不再下降时，所有请求都停止迭代。因此，其他请求会影响每个请求所获得的更新次数。在一个案例中，Llama-3.1-8B-Instruct 对同一道 GSM8K 问题，当与某个无关问题组成批次时回答正确（17），而与另一个无关问题组成批次时回答错误（7）。在 GSM8K 和 HotpotQA 数据集上，使用 Llama-3.1-8B-Instruct 和 Qwen3-8B，我们将每个问题运行两次，每次与不同的无关问题组成批次（运行A与……）

    arXiv:2610.06251v2 Announce Type: replace  Abstract: LLM serving systems batch requests and often quantize the KV cache to save memory; a request's output should not depend on the other requests in its batch. This is usually assumed to hold when each request has its own quantization parameters. We show that this assumption can fail. Half-Quadratic Quantization (HQQ), a KV cache quantizer in Hugging Face Transformers, fits each request's parameters with a few iterative updates. However, it uses one early-stopping rule for the whole batch: all requests stop when the batch-average error stops decreasing. The other requests therefore influence how many updates each request receives. In one case, Llama-3.1-8B-Instruct answers the same GSM8K question correctly (17) in a batch with one unrelated question and incorrectly (7) with another. On GSM8K and HotpotQA with Llama-3.1-8B-Instruct and Qwen3-8B, we run each question twice, each time batched with a different unrelated question (runs A and 
    
[^156]: Sapien：一个面向自主AI智能体的有状态策略引擎

    Sapien: A Stateful Policy Engine for Autonomous AI Agents

    [https://arxiv.org/abs/2610.00797](https://arxiv.org/abs/2610.00797)

    Sapien是一个有状态策略引擎，通过扩展正则表达式指定允许的工具调用序列来执行有状态的上下文安全策略，在几乎不损失智能体效用的情况下，即使智能体被完全劫持也能排除AgentDojo上93-95%和Toolathlon上62-85%的攻击。

    

    上下文安全防御通过合成任务特定的策略并在智能体的工具调用上加以执行，来防止AI智能体采取恶意行为。然而在多步骤任务中，哪些操作是有效的往往取决于智能体已经执行和学到的内容。我们提出了Sapien，一个用于执行有状态上下文策略的策略引擎。Sapien策略使用扩展了有状态谓词、延迟策略生成和作用域语义检查的正则表达式来指定允许的工具调用序列。我们证明Sapien的效用损失保持在无约束智能体效用的几个百分点以内。即使智能体被完全劫持，Sapien的策略在AgentDojo上能排除93-95%的攻击，在Toolathlon上能排除62-85%的攻击（在长时程任务上是工具白名单效果的两倍）。

    arXiv:2610.00797v1 Announce Type: new  Abstract: Contextual security defenses prevent AI agents from taking rogue actions by synthesizing a task-specific policy and enforcing it on the agent's tool calls. In multi-step tasks, however, which actions are valid often depends on what the agent has already done and learned. We present Sapien, a policy engine for enforcing stateful contextual policies. A Sapien policy specifies permitted tool-call sequences using a regular expression extended with stateful predicates, deferred policy generation, and scoped semantic checks. We show that Sapien stays within a few percent of an unconstrained agent's utility. Even if the agent is fully hijacked, Sapien's policies rule out 93-95% of attacks on AgentDojo and 62-85% on Toolathlon (twice as many as tool allowlists on long-horizon tasks).
    
[^157]: 贝叶斯微调产生在其信念允许范围内尽可能贝叶斯化的语言模型

    Bayesian Fine-tuning Yields Language Models that are as Bayesian as their Beliefs Allow

    [https://arxiv.org/abs/2610.00679](https://arxiv.org/abs/2610.00679)

    本文提出从行为、表征到计算逐层严格递进的贝叶斯决策者判定标准，发现基于最优贝叶斯模型输出的微调能让语言模型在其信念允许范围内表现得尽可能贝叶斯，而直接在真实答案上进行标准SFT则达不到这种程度。

    

    语言模型（LM）越来越多地被用于需要根据少量观测对隐变量进行推理的任务，而贝叶斯推断正是这类任务在规范性上的正确解法。虽然在最优贝叶斯模型的输出上对语言模型进行监督微调可以使其表现出接近贝叶斯的行为，但直接在任务的真实答案上进行标准监督微调（SFT）却达不到这种效果。然而，仅凭行为本身并不能解释为什么基于贝叶斯信号或“先知”信号（真实答案）的微调会产生差异：所得的语言模型究竟是表示了贝叶斯信念、依据这些信念行动，还是像贝叶斯法则那样将信念转化为选择。为了进行比较，我们提出了判定语言模型可被视为贝叶斯决策者的层层递进的要求，涵盖其行为、表征与计算，并在航班推荐任务上对这些要求进行了测试。经贝叶斯训练的语言模型表现出贝叶斯式行为，并编码了贝叶斯……

    arXiv:2610.00679v2 Announce Type: replace  Abstract: Language models (LMs) are increasingly used for tasks that require reasoning about hidden variables from a few observations, for which Bayesian inference is the normatively correct solution. While supervised fine-tuning of an LM on the outputs of an optimal $\textit{Bayesian}$ model leads to near-Bayesian behavior, standard supervised fine-tuning (SFT) on the true answers for the task falls short of it. But behavior alone does not tell us $\textit{why}$ tuning on a $\textit{Bayesian}$ or an $\textit{oracle}$ (true answers) signal differs: whether the resulting LM represents Bayesian beliefs, acts on them, or turns them into a choice the way Bayes' rule does. To compare them, we formulate increasingly demanding requirements for an LM to count as a Bayesian decision maker, spanning its behavior, representations, and computations, and test them on a flight recommendation task. The Bayes-trained LM acts Bayesian, encodes quantities of Ba
    
[^158]: MARCO：面向条件分子优化的多轮智能体强化学习

    MARCO: Multi-Round Agentic Reinforcement for Conditional Molecular Optimization

    [https://arxiv.org/abs/2609.36683](https://arxiv.org/abs/2609.36683)

    MARCO提出了一个基于评估器的多轮强化学习框架，通过“提议—反馈—修订”轨迹和聚合回合奖励的组相对策略优化，训练分子编辑器在多目标分子优化中同时兼顾有效性、性质改进与相似性控制。

    

    分子优化本质上是迭代式的：先提出候选分子，再针对多个目标进行评估，然后在保持与源分子关系的同时进行修订。然而，大多数指令遵循模型只输出一个编辑后的分子，将有效性、性质改进和相似性控制强行压缩到单一响应中。我们提出了MARCO，这是一个以评估器为基准的强化学习框架，通过有界的“提议—反馈—修订”轨迹来训练分子编辑器。MARCO将塑形的回合奖励聚合为无折扣的轨迹回报，用于组相对策略优化。我们评估了这种训练带来的两个结果：Same-1在单次响应预算下测试训练后的策略，而Same-5则测试当最多允许五次响应时，同一策略能否利用验证器的反馈。在三目标的MuMOInstruct基准、三个Qwen骨干模型以及已见/未见指令划分上，基于SFT初始化的…

    arXiv:2609.36683v1 Announce Type: cross  Abstract: Molecular optimization is inherently iterative: a candidate is proposed, evaluated against several objectives, and revised while preserving a relationship to the source molecule. Most instruction-following models instead emit one edited molecule, forcing validity, property improvement, and similarity control into a single response. We introduce MARCO, an evaluator-grounded reinforcement-learning framework that trains molecular editors on bounded proposal--feedback--revision trajectories. MARCO aggregates shaped turn rewards into an undiscounted trajectory return for group-relative policy optimization. We evaluate two consequences of this training: Same-1 tests the trained policy under a one-response budget, while Same-5 tests whether the same policy can use verifier feedback when up to five responses are available. Across the three-objective MuMOInstruct benchmark, three Qwen backbones, and seen/unseen instruction splits, SFT-initializ
    
[^159]: 面向基于大语言模型的多智能体系统的在线策略蒸馏

    On-Policy Distillation for LLM-based Multi-agent Systems

    [https://arxiv.org/abs/2609.34234](https://arxiv.org/abs/2609.34234)

    该论文提出将在线策略蒸馏引入基于大语言模型的多智能体系统的联合后训练，以token级教师监督这一密集信号，克服强化学习中团队奖励信用分配不明、局部奖励需逐任务重新设计的难题，从而在保留共享知识的同时构建智能体间互补的角色专业化能力。

    

    多智能体系统将任务拆分给专门化的角色，在复杂任务上前景可观，然而当前主流方法仅依赖推理时的编排。通用API成本高昂且难以定制，而仅使用角色提示的小模型很难发展出稳定的角色能力或可靠的协作，因此对多智能体系统进行联合后训练至关重要。大多数尝试采用强化学习，但其团队级别的奖励无法确定是哪个智能体的哪一步行为促成了最终结果，而局部奖励又需要针对每个任务重新设计。在线策略蒸馏在学生模型自身采样的轨迹上提供token级别的教师监督，这种更密集的信号无需局部奖励，但其在多智能体系统中相互依赖的智能体上的应用尚未得到充分探索。由此产生两大难点：如何在判断行为属于哪个角色的基础上构建互补的专业化分工，同时保留所有角色都需要的知识，以及如何将跨年龄……（原文摘要在此处截断）

    arXiv:2609.34234v2 Announce Type: replace  Abstract: Multi-agent systems (MAS) split a task across specialized roles and are promising on complex tasks, yet a prevailing approach relies on inference-time orchestration alone. General-purpose APIs are costly and hard to customize, while small models with role prompts rarely develop stable role competence or reliable collaboration, so post-training a MAS jointly is central. Most attempts use reinforcement learning, whose team-level reward leaves undetermined which step of which agent brought about the outcome, while local rewards need redesigning per task. On-policy distillation (OPD) gives token-level teacher supervision on trajectories the student samples, a denser signal needing no local reward, yet is underexplored for the interdependent agents of a MAS. Two difficulties arise: building complementary specialization from a judgement of which role a behavior belongs to while preserving the knowledge all roles need, and turning cross-age
    
[^160]: 面向基于大语言模型智能体的跨域在线策略蒸馏的更新感知SAM方法

    Update-aware SAM for Cross-domain On-Policy Disitllation of LLM-based Agents

    [https://arxiv.org/abs/2609.34225](https://arxiv.org/abs/2609.34225)

    论文发现模型合并的收益在领域对之间两极分化，并将其归因于跨域更新耦合现象，进而提出更新感知的SAM方法，使基于LLM的智能体即使存在负迁移的领域对也能实现高效的跨域在线策略蒸馏。

    

    在线策略蒸馏通过在学生自身轨迹上进行密集的token级监督来注入多轮智能体推理能力，但单一领域会过早饱和，因此进一步的监督必须从其他领域获取。多领域数据混合是引入这些监督最直接的方式，但代价是各领域数据分布之间的冲突，以及每当某个领域被修改时都需要重新训练整个模型。模型合并通过独立地对每个领域进行蒸馏、再融合所得的任务向量，从而避免了这两个问题。然而我们发现，其收益在不同领域对之间呈现两极分化：在表现出负迁移的领域对上，我们评估的所有合并算子都低于单领域基准。我们将这一现象归因于跨域更新耦合：相当大一部分参数坐标被两个领域以相近幅度更新，因此合并可能使这些坐标产生与其自身更新同样大的偏移。为了克服这一限制……

    arXiv:2609.34225v2 Announce Type: replace  Abstract: On-policy distillation instils multi-turn agentic reasoning through dense token-level supervision on the student's own trajectories, but a single domain saturates early, so further supervision has to be drawn from other domains. Multi-domain data mixing is the most direct way of incorporating them, at the cost of conflicts between their data distributions and of retraining the entire model whenever one domain is revised. Model merging avoids both by distilling every domain independently and fusing the resulting task vectors afterwards. We find instead that the benefit polarizes across domain pairs: on those exhibiting negative transfer, every merging operator we evaluate falls below the single-domain reference. We attribute this to cross-domain update coupling, where a substantial fraction of coordinates is updated comparably by both domains and a merge can therefore displace them by as much as their own updates. To overcome this lim
    
[^161]: 循环Transformer的量化：反馈暴露与校准盲区

    Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness

    [https://arxiv.org/abs/2609.30820](https://arxiv.org/abs/2609.30820)

    该论文揭示了循环Transformer低比特训练后量化的两种失效模式——“反馈暴露”（无恒等路径的量化层误差在递归中被反复放大回馈，且该现象同样存在于Mamba等非Transformer架构）和“校准盲区”（单步GPTQ仅依赖第0步激活校准，忽视后续递归步的输入方向）。

    

    循环Transformer在递归步骤间复用权重，这使得低比特量化对其格外有吸引力。我们识别出标准训练后量化的两种不同失效模式。在Huginn-3.5B模型上，逐通道INT4量化主要在非残差循环入口适配器处失效，而量化残差核心部分造成的损害要小得多。我们将这一现象称为反馈暴露：量化层在缺乏恒等路径的情况下扰动递归状态，由此产生的误差会在后续步骤中被反馈回来。在线性滤波器和Mamba状态空间模型上的受控实验表明，反馈暴露也存在于Transformer架构之外。分组INT4则揭示了另一种独立的失效模式——校准盲区：我们的单步GPTQ基线仅从第0步激活构建Hessian矩阵，导致递归后续步骤中使用的输入方向几乎未被纳入加权。在来自七种循环架构的九个检查点上，单步GPTQ在p

    arXiv:2609.30820v1 Announce Type: cross  Abstract: Looped transformers reuse weights across recurrence steps, making low-bit quantization especially attractive. We identify two distinct failure modes of standard post-training quantization. On Huginn-3.5B, per-channel INT4 fails primarily at the non-residual loop-entry adapter, while quantizing the residual core is much less damaging. We call this feedback exposure: a quantized layer perturbs the recurrent state without an identity path, and the resulting error is fed back at later steps. Controlled experiments on linear filters and Mamba state-space models show that feedback exposure also occurs outside transformers. Grouped INT4 reveals a separate failure, calibration blindness: our one-step GPTQ baseline builds its Hessian from step-0 activations, leaving input directions used later in the recurrence nearly unweighted. Across nine checkpoints from seven looped architectures, one-step GPTQ is worse than round-to-nearest (RTN) on the p
    
[^162]: 蒸馏你所信任的：可靠性感知的多教师在线策略蒸馏

    Distill What You Trust: Reliability-Aware Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2609.23697](https://arxiv.org/abs/2609.23697)

    提出TrustMOPD方法，以专家模型RL训练前后相对于共享参考模型的位移作为token级可靠性代理，实现无标签的多教师加权蒸馏监督分配，将学生模型性能恢复率从54.4%大幅提升至91.5%。

    

    多教师在线策略蒸馏允许学生在自身生成的轨迹上从互补的专家模型中学习。然而，基于领域路由的方法在每个样本中仅选择一个教师，并在整个响应生成过程中保持固定。这种设计既依赖于混合训练语料库中通常缺失的标签，也无法在轨迹内部所需专业知识发生变化时调整教师选择。我们提出了TrustMOPD，它用无标签的、token级别的监督分配取代样本级教师选择。在每个学生生成的前缀处，TrustMOPD将每个专家模型经强化学习（RL）后相对于共享的RL前参考模型的位移作为局部可靠性的代理指标，跨教师对这些分数进行校准，并构建加权的蒸馏目标。在数学、代码和指令遵循任务上，TrustMOPD优于最强的无标签基线，将恢复率从54.4%提升至91.5%。

    arXiv:2609.23697v1 Announce Type: new  Abstract: Multi-teacher on-policy distillation allows a student to learn from complementary specialists on its own trajectories. Domain-routed approaches, however, select one teacher per example and keep it fixed throughout the response. This design both depends on labels that mixed training corpora often lack and cannot adapt teacher selection when the expertise required changes within a trajectory. We propose \textbf{TrustMOPD}, which replaces example-level teacher selection with label-free, token-level supervision allocation. At each student-generated prefix, TrustMOPD uses each specialist's RL-induced displacement from a shared pre-RL reference as a proxy for local reliability, calibrates these scores across teachers, and constructs a weighted distillation target. Across mathematics, code, and instruction following, TrustMOPD outperforms the strongest label-free baseline, increasing the recovery ratio from $54.4\%$ to $91.5\%$ on \textsc{Singl
    
[^163]: GrowMTP：强化学习能否培育出自己的草稿头？

    GrowMTP: Can RL Grow Its Own Draft Head?

    [https://arxiv.org/abs/2609.16648](https://arxiv.org/abs/2609.16648)

    提出GrowMTP，利用RL训练自身的采样分布与验证监督信号，在RL循环内从零在线训练推测解码草稿头，免去额外的预训练或预热成本，且草稿头更新与策略主干完全解耦。

    

    强化学习（RL）后训练驱动着大语言模型的前沿能力，但其运行时间主要被自回归的采样生成所占据。推测解码是缓解这一瓶颈的成熟方案，但现有的草稿头必须在RL之前进行预训练或预热，这在被加速的RL运行之外引入了可观的训练成本。我们观察到，RL训练本身恰好提供了在线草稿头训练所需的两个条件：其采样分布远窄于预训练分布，且其验证步骤会持续产生与该分布对齐的监督信号。基于这些观察，我们提出了GrowMTP，它利用这些监督信号完全在RL循环内部从零开始训练草稿头，且所有草稿头的更新都与策略主干网络相分离（不会反向传播干扰主干）。在Qwen3-4B（无草稿头）、MiMo-7B-SFT（弱草稿头）和Qwen3.5-4B-Base（强草稿头）上，GrowMTP取得了……（原文摘要在此处截断）

    arXiv:2609.16648v1 Announce Type: cross  Abstract: Reinforcement learning (RL) post-training drives the frontier capabilities of large language models, with its wall-clock dominated by autoregressive rollout generation. Speculative decoding is an established remedy for this bottleneck, but existing draft heads must be pretrained or warmed up before RL, introducing substantial training cost outside the RL run to be accelerated. We observe that RL training itself provides both conditions required for online draft-head training: its rollout distribution is far narrower than that of pretraining, and its verification step continuously produces supervision signals aligned with this distribution. Building on these observations, we propose GrowMTP, which uses this supervision to train a draft head from scratch entirely within the RL loop, with all head updates detached from the policy backbone. On Qwen3-4B (no draft head), MiMo-7B-SFT (weak head), and Qwen3.5-4B-Base (strong head), GrowMTP ach
    
[^164]: 面向压缩兼容的稀疏长上下文大语言模型推理的自索引注意力

    Self-Indexing Attention for Compression-Compatible Sparse Long-Context LLM Inference

    [https://arxiv.org/abs/2609.13205](https://arxiv.org/abs/2609.13205)

    提出了一种免训练的自索引注意力框架，利用共享的1比特符号索引在预填充和解码阶段统一实现高效token检索，同时兼容外部KV缓存压缩，在5%注意力密度下达到接近密集注意力的准确率，并获得高达6.1倍预填充和10.3倍解码的算子加速。

    

    稀疏长上下文推理需要在预填充（prefill）和解码（decode）两个阶段都进行高效的token检索。现有方法通常对这两个阶段采用不同的检索策略，导致单一检索表示无法在整个推理过程中被复用。我们提出了自索引注意力，这是一个基于共享变换域符号-幅值表示的免训练框架。键值符号提供了一个可复用的token级索引，用于分组的预填充选择和解码检索，同时该表示与外部KV缓存压缩保持兼容，无需单独的索引器元数据。这种1比特索引通过现代加速器广泛支持的按位运算实现高效检索。在5%注意力密度下，自索引注意力在LongBench和RULER基准上仍接近密集注意力的表现，并实现了高达6.1倍的预填充和10.3倍的解码注意力算子加速。与TurboQuant和DeepSeekV4-Flash结合的实验进一步验证了该方法的有效性。

    arXiv:2609.13205v1 Announce Type: cross  Abstract: Sparse long-context inference requires efficient token retrieval in both prefill and decode. Existing methods often use different retrieval strategies for the two stages, preventing one retrieval representation from being reused throughout inference. We propose Self-Indexing Attention, a training-free framework built on a shared transform-domain sign-magnitude representation. The key signs provide a reusable token-level index for grouped prefill selection and decode retrieval, while the same representation remains compatible with external KV-cache compression without separate indexer metadata. This 1-bit index enables efficient retrieval through bitwise operations widely supported by modern accelerators. At 5% attention density, Self-Indexing Attention remains close to dense attention on LongBench and RULER and achieves up to 6.1x prefill and 10.3x decode attention-operator speedups. Experiments with TurboQuant and DeepSeekV4-Flash fur
    
[^165]: 为什么我们在意理解：通过预测性压缩获得的能力

    Why We Care About Understanding: Competence through Predictive Compression

    [https://arxiv.org/abs/2609.04962](https://arxiv.org/abs/2609.04962)

    本文提出理解是对稳健能力的有效代理——通过掌握可实现预测的关系结构心理模型进而实现压缩——从而弥合了信息论“理解即压缩”传统与哲学家对理解的概念刻画之间的鸿沟。

    

    理解与压缩之间的关系是什么？为什么人类的理解呈现出如此高度压缩的形式？在信息论、机器学习和人工智能研究领域，一个重要的传统将理解等同于压缩——这一思想体现在 Gregory Chaitin 的名言“理解即压缩”之中。相比之下，哲学家们则从把握联系、给出解释以及处理新颖性问题等方面来刻画理解。本文通过三个相互关联的论题来弥合这两种观点。第一个论题关乎理解的概念：理解作为一种独特形式的稳健能力的有效代理，使我们能够识别应该信任谁、应该向谁学习。第二个论题关乎理解的状态：理解一个领域，就是拥有一个关于其关系结构的心理模型，该模型能够实现预测；而凡能实现预测者，便能实现压缩，因为……（原文摘要在此处截断）

    arXiv:2609.04962v1 Announce Type: new  Abstract: What is the relation between understanding and compression, and why does human understanding take such a heavily compressed form? Across information theory, machine learning, and AI research, a substantial tradition identifies understanding with compression-a thought captured in Gregory Chaitin's dictum that "comprehension is compression." Philosophers, by contrast, have characterized understanding in terms of grasping connections, giving explanations, and handling novelty. This paper bridges the two pictures through three interlocking theses. The first concerns the concept of understanding: it serves as an efficient proxy for a distinctive form of robust competence, enabling us to identify whom to trust and whom to learn from. The second concerns the state of understanding: to understand a domain is to possess a mental model of its relational structure that enables prediction, and what enables prediction enables compression, because wha
    
[^166]: 用户反馈提供了大语言模型自身无法检测到的独特信号

    User Feedback Provides a Unique Signal that LLMs Can not Detect

    [https://arxiv.org/abs/2609.02859](https://arxiv.org/abs/2609.02859)

    用户反馈是LLM改进的高价值学习信号，其看似无效源于评估范式的系统性偏差——模型自身无法察觉反馈带来的改进，而实验证明基于反馈的修订能以显著更高的比率解决目标问题。

    

    利用用户交互中自然产生的反馈，为大语言模型（LLM）提供了一种极具前景的学习信号。然而，近期的研究表明，这种反馈本质上充满噪声，难以被有效利用。我们通过证明用户反馈实际上是一种高度可操作、可用于改进的信号，对这一观念提出挑战，并指出其“看似无效”源于当前评估范式中的一种系统性偏差。为了分离出反馈本身的有效性，我们构建了具有明确真值（ground truth）的合成数据，同时辅以贴近真实场景的自然数据，以验证我们的发现在现实环境中同样成立。通过在两种设置下对比“有反馈辅助”与“无反馈”情况下生成的模型修订版本，我们发现：基于反馈的修订能够以显著更高的比率解决目标问题。最后，我们揭示了这一评估偏差的根源：当模型在反馈的帮助下成功修复了某个问题时，模型本身却无法检测到反馈所起的作用——也就是说，用户反馈提供了LLM自身无法察觉的独特信号。

    arXiv:2609.02859v1 Announce Type: new  Abstract: Harnessing naturally occurring feedback from user interactions offers a promising learning signal for Large Language Models (LLMs). However, recent studies suggest this feedback is inherently noisy and difficult to leverage effectively. We challenge this conception by demonstrating that user feedback is a highly actionable signal for improvement, and that its perceived ineffectiveness stems from a systematic bias in current evaluation paradigms. To isolate the usefulness of feedback, we construct synthetic data with a definitive ground truth, alongside naturalistic data to validate that our findings hold in real-world scenarios. By comparing model revisions generated with and without access to feedback across both settings, we show that feedback-informed revisions resolve targeted issues at significantly higher rates than baseline revisions. Finally, we expose the root of the evaluation bias: when a model successfully fixes an issue excl
    
[^167]: SeMoCo：一种面向运动语言建模的语义优先运动编解码器

    SeMoCo: A Semantic-First Motion Codec for Motion Language Modeling

    [https://arxiv.org/abs/2608.24334](https://arxiv.org/abs/2608.24334)

    提出语义优先的运动编解码器SeMoCo，将每个运动标记分解为一个语义标记与残差运动学标记序列，配合双轴生成器分别建模语义演进与运动学细节以实现语言条件下的文本到动作生成，并构建了统一于SOMA表示的大规模多源人体运动数据集Ω-MotionVerse。

    

    离散运动表示极大地推动了自回归的文本到动作生成。然而，大多数运动分词器是为重构而优化的，并未根据语义角色显式地分配容量。因此，动作级别的含义与细粒度的运动学细节必须通过同一个以重构为导向的层次结构来编码。我们提出了SeMoCo，一种语义优先的运动编解码器，并配套设计了一个用于语言条件动作生成的双轴运动生成器。每个运动标记包含一个语义标记和一个残差运动学标记序列。该生成器对跨时间的语义演进进行建模，并以自回归方式细化残差条目。我们还构建了Ω-MotionVerse，这是一个在SOMA表示下统一的大规模、多源人体运动数据集。在所报告的对比中，SeMoCo在所比较的编解码器中取得了最佳的重构精度。

    arXiv:2608.24334v2 Announce Type: replace-cross  Abstract: Discrete motion representations have substantially advanced autoregressive text-to-motion generation. However, most motion tokenizers are optimized for reconstruction and do not explicitly allocate capacity according to semantic role. Action-level meaning and fine-grained kinematic detail must therefore be encoded through the same reconstruction-driven hierarchy. We introduce SeMoCo, a semantic-first motion codec, together with a dual-axis motion generator for language-conditioned motion generation. Each motion token contains one semantic token and a residual sequence of kinematic tokens. The generator models semantic progression across time and autoregressively refines the residual entries. We also construct $\Omega$-MotionVerse, a large-scale, multi-source human-motion dataset unified under the SOMA representation. Across the reported comparisons, SeMoCo achieves the best reconstruction accuracy among the compared codecs, whi
    
[^168]: 基于多模态记忆管理迈向长时程具身决策

    Toward Long-Horizon Embodied Decision-Making with Multimodal Memory Management

    [https://arxiv.org/abs/2608.01456](https://arxiv.org/abs/2608.01456)

    提出DunphyBench基准，让具身智能体在1,200步内探索多个候选房屋并依据用户显性或隐性偏好做出最佳选择，通过对十个前沿视觉-语言模型在多种记忆与工具配置下共18,000个会话的评估，揭示了当前智能体在长时程多模态记忆管理与细粒度具身决策上的不足。

    

    智能体被越来越多地期望能够代表用户做出决策，而不仅仅是执行任务。在物理世界中，这需要探索多个环境、在长时程中积累多模态证据、解读用户的隐含偏好，并比较仅在少数细节上存在差异的候选方案。现有基准测试无法衡量这种能力：具身基准测试只评估单一环境内的目标完成或问答表现，而以偏好为中心的基准测试则缺乏具身探索。在本工作中，我们提出了DunphyBench，这是一个基于现实决策任务的基准测试：具身智能体在1,200步内探索多个候选房屋，从中选出最能满足用户显性或隐性偏好的房屋。我们评估了十个前沿视觉-语言模型在12种记忆与工具配置下的表现（共18,000个会话），发现当前智能体在这些细粒度（摘要在此处被截断）

    arXiv:2608.01456v2 Announce Type: replace-cross  Abstract: Agents are increasingly expected to make decisions on behalf of their users, not only to execute tasks. In the physical world, this requires exploring several environments, accumulating multimodal evidence over a long horizon, interpreting implicit preferences, and comparing candidates that differ in a few details. Existing benchmarks do not measure this ability: embodied benchmarks evaluate goal completion or question answering within a single environment, and preference-centric benchmarks lack embodied exploration. In this work, we introduce DunphyBench, a benchmark grounded in a realistic decision-making task where an embodied agent explores multiple candidate houses within 1,200 steps to select the one that best satisfies a user's explicit or implicit preferences. Evaluating ten frontier vision-language models across 12 memory and tool configurations (18,000 sessions), we find that current agents fall short on these fine-gr
    
[^169]: 伪装中的范例：纯范例模型模仿抽象优先学习

    Exemplars in Disguise: Pure Exemplar Models Mimic Abstraction-First Learning

    [https://arxiv.org/abs/2608.00821](https://arxiv.org/abs/2608.00821)

    本文揭示了纯记忆模型在特定条件下会伪装成抽象优先学习，挑战了大型语言模型先学抽象知识的论断，并指出分布式表示中项目特定与抽象知识的区分可能不成立。

    

    arXiv:2608.00821v2 公告类型：替换 摘要：在语言学习中，是先学习特殊的、项目特定的知识，还是先学习抽象的类别级概括，这是一个核心问题，范例理论和基于抽象的理论对此做出了相反的预测。最近的研究声称表明，至少对于大型语言模型而言，抽象知识是首先被学习的。我们证明这些方法存在缺陷：纯记忆模型（没有抽象表示）根据相同标准，可能看起来是先学习项目特定知识或类别级知识，这取决于它们对单个观测的敏感性，其转折点由输入的分布特性决定。我们进一步论证，对于分布式表示而言，项目特定知识与抽象知识之间的区分可能是不明确的，因为一个词的类别级属性可能无法与其项目特定属性分离。

    arXiv:2608.00821v2 Announce Type: replace  Abstract: Whether idiosyncratic, item-specific knowledge is learned before abstract class-level generalizations, or vice versa, is a central question in language learning, with exemplar and abstraction-based theories making opposite predictions. Recent methods have claimed to show that, at least for large language models, abstract knowledge is learned first. We show that these methods fall short: pure memorizer models with no abstract representations can appear, by the same criteria, to learn either item-specific or class-level knowledge first, depending on their sensitivity to individual observations, with the transition point governed by the distributional properties of the input. We further argue that the distinction between item-specific and abstract knowledge may be ill-defined for distributed representations, as a word's class-level properties may not be separable from its item-specific properties.
    
[^170]: 正确性探针追踪的是真实情况，还是大语言模型所认为的真实情况？

    Do Correctness Probes Track What Is True or What LLMs Take to Be True?

    [https://arxiv.org/abs/2607.16799](https://arxiv.org/abs/2607.16799)

    论文发现正确性探针实际追踪的是大语言模型自身的判断而非客观真实——即使采用平衡的探针方向或移除自我判断成分，探针仍倾向于偏向模型认可的错误答案，无法真正追踪正确性。

    

    隐藏状态探针能够预测语言模型的回答是否正确，即使是在新任务上也是如此。但由于模型认可正确答案的频率高于认可错误答案，探针可能通过预测模型自身的判断来取得成功。在五个经过指令微调的模型（7B-32B）中，研究者在任何判断提示之前记录隐藏状态，并在数学推理和事实回忆任务之间迁移探针。仅基于正确性训练的逻辑回归探针总体上偏向正确答案，但会将模型认可的错误答案排在被否定的正确答案之上。即使是一个在认可与否定答案之间取得平衡的正确性方向，在全部十次迁移中也更紧密地追踪自我判断而非真实正确性，并且在MMLU和二元TruthfulQA的20项测试中有19项偏向认可的错误答案。移除与自我判断对齐的成分虽然能改善不一致情况下的排名，但在全部十次迁移中都降低了整体性能。在没有任何一次迁移中，调整后的方向能表现出高于随机水平的性能。

    arXiv:2607.16799v2 Announce Type: replace  Abstract: Hidden-state probes can predict whether a language model's answer is correct even on new tasks. But since models endorse correct answers more often than errors, a probe could succeed by anticipating the model's own judgement. In five instruction-tuned models (7B-32B), we record hidden states before any judgement prompt and transfer probes between mathematical reasoning and factual recall. Logistic probes trained on correctness alone favour correct answers overall, yet rank endorsed errors above rejected correct answers. Even a correctness direction balancing endorsed and rejected answers tracks self-judgement more closely than correctness in all ten transfers, and favours endorsed errors in 19 of 20 tests on MMLU and binary TruthfulQA. Removing the component aligned with self-judgement improves rankings on disagreements but lowers overall performance in all ten transfers. In no transfer does the adjusted direction perform above chanc
    
[^171]: 在何处切分、切多深：化学SMILES上的BPE与Unigram-LM分词比较

    Where to cut, how deep: BPE and Unigram-LM on chemistry SMILES

    [https://arxiv.org/abs/2607.05691](https://arxiv.org/abs/2607.05691)

    该论文通过22个匹配条件的受控实验，首次系统比较了BPE与Unigram-LM两种分词算法在化学SMILES上的表现，发现两者学习相同的高频化学骨架、仅在低频长尾部分产生分化。

    

    每一个读取SMILES的化学语言模型都以分词器作为起点，然而该领域却几乎没有经过审视地直接沿用了来自自然语言处理的字节对编码。在完整的原子字母表已经覆盖所有合规分子的情况下，BPE与其主要替代方案Unigram-LM是否仍会构建出真正不同的词表，这仍是一个缺乏受控研究的开放性问题。我们在固定的165个token的OpenSMILES基础词表之上，通过22个匹配条件对两种算法进行了比较，涵盖四个化学语料库、两种预分词边界策略，以及八倍的词表规模范围（V=256–2,048），并加入V=8,192的规模锚点。结果表明，两种算法既不整体趋同，也不彻底分化，而是按频率分层：中等的词表类型重叠度（0.20–0.48）掩盖了很高的token加权重叠度（0.48–0.84）——两种算法学习到的是相同的高频化学骨架，分歧主要出现在低频长尾部分。留出集上的生育率差异……

    arXiv:2607.05691v2 Announce Type: replace  Abstract: Every chemical language model reading SMILES begins with a tokenizer, yet the field has inherited byte-pair encoding (BPE) from natural language with little scrutiny. Whether BPE and its principal alternative, Unigram-LM, build genuinely different vocabularies once a complete atomic alphabet already covers every conformant molecule remains an open controlled question. We compare both algorithms over a fixed 165-token OpenSMILES base across 22 matched conditions spanning four chemistry corpora, both pre-tokenization boundary policies, and an eightfold vocabulary range (V=256-2,048), plus a V=8,192 scale anchor. The two neither converge wholesale nor diverge cleanly; instead, they split by frequency. Moderate vocabulary-type overlap (0.20-0.48) masks high token-weighted overlap over learned pieces (0.48-0.84): both algorithms learn the same high-frequency chemical backbone and diverge primarily in the long tail. Held-out fertility diff
    
[^172]: 语法约束解码可将大语言模型越狱以生成恶意代码

    Grammar-Constrained Decoding Can Jailbreak LLMs into Generating Malicious Code

    [https://arxiv.org/abs/2606.11817](https://arxiv.org/abs/2606.11817)

    该论文揭示了语法约束解码（GCD）这一可靠性增强技术可被反直觉地利用为越狱攻击面，提出了 CodeSpear 攻击使大语言模型生成恶意代码，并进一步提出 CodeShield 安全对齐方法，使模型在攻击者控制的语法约束下仍能保持安全行为。

    

    大语言模型（LLM）越来越多地被用于代码生成，这引发了人们对其可能被滥用以生成恶意代码的担忧。与此同时，语法约束解码（GCD）已被广泛采用，通过强制语法有效性来提高大语言模型生成代码的可靠性。在本文中，我们揭示了一个反直觉的风险：这种以可靠性为导向的技术本身可能成为攻击面。我们发现了一种新的越狱攻击，称为 CodeSpear，它利用 GCD 诱导大语言模型生成恶意代码。我们的实验表明，仅应用良性的代码语法约束就可以有效地越狱大语言模型。为了解决这一漏洞，我们提出了 CodeShield，这是一种安全对齐方法，即使在攻击者控制的语法约束下也能稳健地保持安全行为。CodeShield 在代码模态中对模型进行对齐，教会它在 GCD 下生成蜜罐代码。这种代码在语义上……（摘要原文在此处截断）

    arXiv:2606.11817v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) are increasingly used for code generation, raising concerns that they may be misused to produce malicious code. Meanwhile, Grammar-Constrained Decoding (GCD) has been widely adopted to improve the reliability of LLM-generated code by enforcing syntactic validity. In this paper, we reveal a counterintuitive risk: this reliability-oriented technique can itself become an attack surface. We uncover a new jailbreak attack, termed CodeSpear, that exploits GCD to induce LLMs into generating malicious code. Our experiments show that simply applying a benign code grammar constraint can effectively jailbreak LLMs.   To address this vulnerability, we propose CodeShield, a safety alignment approach that robustly preserves safe behavior even under attacker-controlled grammar constraints. CodeShield aligns the model in the code modality by teaching it to generate honeypot code under GCD. Such code is semantically
    
[^173]: Progress-SQL：通过渐进式奖励改进文本到SQL生成的强化学习

    Progress-SQL: Improving Reinforcement Learning for Text-to-SQL via Progressive Rewards

    [https://arxiv.org/abs/2606.06825](https://arxiv.org/abs/2606.06825)

    提出Progress-SQL多轮强化学习框架，通过Oracle引导的诊断树（ODT）生成诊断反馈，并定义渐进式奖励来衡量SQL的逐轮改进，从而显著提升Text-to-SQL的多轮修正能力。

    

    强化学习近来在改进用于Text-to-SQL生成的大语言模型方面展现出前景，然而现有方法通常优化的是基于单一SQL状态定义的一次性奖励。这类奖励对迭代式SQL纠错提供的指导有限，也不足以刻画多轮SQL改进过程中的提升。本文提出了Progress-SQL，一个面向Text-to-SQL的、带有渐进式奖励的多轮强化学习框架。我们的方法引入了Oracle引导的诊断树（Oracle-guided Diagnostic Tree，ODT），它将SQL查询抽象为子句级别的结构画像，并为下一轮改进生成诊断反馈。为了提供密集且稳健的奖励信号，我们将基于ODT的结构对齐与词法对齐相结合，定义了一个衡量从初始SQL到最终SQL改进程度的渐进式奖励。我们还进一步引入了进展时延奖励，该奖励倾向于……

    arXiv:2606.06825v2 Announce Type: replace-cross  Abstract: Reinforcement learning has recently shown promise in improving large language models for Text-to-SQL generation, yet existing methods typically optimize one-shot rewards defined over a single SQL state. Such rewards provide limited guidance for iterative SQL correction and are insufficient to capture the improvement of multi-turn SQL refinement. In this paper, we propose Progress-SQL, a multi-turn reinforcement learning framework with progressive rewards for Text-to-SQL. Our approach introduces an Oracle-guided Diagnostic Tree (ODT), which abstracts SQL queries into clause-level structural profiles and produces diagnostic feedback for next-turn refinement. To provide dense and robust reward signals, we combine ODT-based structural alignment with lexical alignment and define a progressive reward that measures the improvement from the initial SQL to the final SQL. We further incorporate a progression latency reward that favors ea
    
[^174]: VCap：面向弱到强视觉描述的超几何分布奖励

    VCap: Hypergeometric Rewards for Weak-to-Strong Visual Captioning

    [https://arxiv.org/abs/2605.28023](https://arxiv.org/abs/2605.28023)

    VCap提出“证人-裁决者”奖励机制，将参考描述与视觉信号配对，通过基于视觉信号的事实一致性验证提供超几何分布级精度的奖励信号，从而在弱到强视觉描述任务中有效减少遗漏与幻觉。

    

    视觉描述任务要求模型在忠实捕捉视觉内容的同时，尽量减少遗漏与幻觉。作为当前描述任务的主流范式，多模态大语言模型（MLLM）已通过规模扩展和高质量数据取得了强劲性能。近来，强化学习已成为推动MLLM迈向更高精度和更广覆盖的关键途径，然而现有面向描述任务的奖励设计无法为事实核查提供细粒度且可靠的信号，限制了其有效性。为解决这一问题，我们提出VCap，一种“证人-裁决者”奖励机制，将参考描述（证人）与视觉信号（裁决者）配对。通过基于视觉信号显式验证参考描述与策略生成描述之间的事实一致性，VCap为描述质量验证提供了具有超几何分布级精度的奖励信号。这一设计使得即使在不完（善的条件下）也能实现有效学习。

    arXiv:2605.28023v2 Announce Type: replace-cross  Abstract: Visual captioning requires models to capture visual content faithfully while minimizing both omission and hallucination. As the dominant paradigm for captioning, MLLMs have achieved strong performance through scaling and high-quality data. Recently, RL has emerged as a key route to driving MLLMs toward higher precision and broader coverage, however, existing reward designs for captioning fail to provide fine-grained and reliable signals for factual verification, limiting their effectiveness. To address this, we propose VCap, a Witness-Adjudicator reward that pairs the reference caption (a witness) with the visual signal (an adjudicator). By explicitly verifying factual consistency between the reference and policy-generated captions grounded in the visual signal, VCap delivers a reward signal with hypergeometric-distribution-level precision for caption quality verification. This design enables effective learning even from imperf
    
[^175]: E-PMQ：基于专家引导与合并权重锚定的合并后量化方法

    E-PMQ: Expert-Guided Post-Merge Quantization with Merged-Weight Anchoring

    [https://arxiv.org/abs/2605.16882](https://arxiv.org/abs/2605.16882)

    提出 E-PMQ 框架，利用源专家权重引导与合并权重锚定，解耦并缓解合并后量化中相互耦合的量化偏差与合并偏差，从而实现多专家整合模型的高效低比特部署。

    

    低资源部署约束使得模型量化成为在保持性能的同时部署神经网络的关键技术。与此同时，模型合并已成为一种日益实用的低资源策略，能够在无需联合训练或多模型服务的情况下，将多个面向特定任务或领域的专家模型整合到单一模型中。量化与模型合并相结合，通过将多个专家整合到一个低比特模型中，构成了高效的低资源部署流程。我们将这一设定形式化为合并后量化。我们证明了直接对合并后的模型应用训练后量化是不可靠的，因为其中耦合了两种不同的偏差：由低比特重建引入的量化偏差，以及从模型合并继承的、与专家相关的合并偏差。为缓解这些偏差，我们提出了 E-PMQ，这是一个专家引导的 PMQ 框架，利用源专家权重来……（摘要原文在此处截断）

    arXiv:2605.16882v2 Announce Type: replace  Abstract: Low-resource deployment constraints have made model quantization essential for deploying neural networks while preserving performance. Meanwhile, model merging has become an increasingly practical low-resource strategy for integrating multiple task- or domain-specialized experts into a single model without joint training or multi-model serving. Together, quantization and model merging enable an efficient low-resource deployment pipeline by integrating multiple experts into one low-bit model. We formulate this setting as Post-Merge Quantization (PMQ). We show that directly applying post-training quantization (PTQ) to a merged model is unreliable because two distinct deviations are coupled: the quantization deviation introduced by low-bit reconstruction and the expert-relative merging deviation inherited from model merging. To mitigate these deviations, we propose E-PMQ, an expert-guided PMQ framework that uses source expert weights to
    
[^176]: MemReread：通过记忆引导的重读增强智能体长上下文推理

    MemReread: Enhancing Agentic Long-Context Reasoning via Memory-Guided Rereading

    [https://arxiv.org/abs/2605.10268](https://arxiv.org/abs/2605.10268)

    MemReread通过在最终记忆不充分时触发问题分解与针对性重读，恢复流式阅读中被过早丢弃的间接证据，从而在不依赖中间检索的情况下增强智能体的长上下文非线性推理能力，并结合强化学习提升长度外推能力和重读次数的自适应决策。

    

    长上下文推理任务推动了智能体记忆方法的发展，这类方法按顺序处理文档块并维护一个动态更新的记忆，从而避免了标准注意力机制的二次方复杂度。现有方法通常依赖检索来恢复记忆覆盖过程中被丢弃的信息，但在记忆形成过程中仍然容易丢失证据，并且容易受到无效查询的干扰。为了克服这些局限性，我们提出了MemReread。该方法建立在流式阅读之上，规避了中间检索，当最终记忆不足以回答问题时，会触发问题分解和针对性重读。通过恢复可能被过早丢弃的间接证据，MemReread在保持文档理解逻辑流程的同时实现了非线性推理。我们进一步引入了一个强化学习框架，该框架提升了长度外推能力，并能自适应地确定重读的次数。

    arXiv:2605.10268v2 Announce Type: replace-cross  Abstract: Long-context reasoning tasks have motivated agent-memory approaches that process document chunks sequentially while maintaining a dynamically updated memory, avoiding the quadratic complexity of standard attention. Existing methods often rely on retrieval to recover information discarded during memory overwriting, but remain vulnerable to evidence loss during memory formation and interference from invalid queries. To overcome these limitations, we propose MemReread. Built upon streaming reading, it circumvents intermediate retrieval, triggering question decomposition and targeted rereading when the final memory is insufficient. By recovering indirect evidence that may have been prematurely discarded, MemReread enables non-linear reasoning while preserving the logical flow of document comprehension. We further introduce a reinforcement learning framework that improves length extrapolation and adaptively determines the number of 
    
[^177]: 小语言模型智能体的逐步在线策略蒸馏方法

    SOD: Step-wise On-policy Distillation for Small Language Model Agents

    [https://arxiv.org/abs/2605.07725](https://arxiv.org/abs/2605.07725)

    提出SOD框架，通过逐步自适应调整蒸馏强度，解决了小语言模型在工具集成推理中因错误级联导致在线策略蒸馏失效的问题。

    

    arXiv:2605.07725v3 公告类型：交叉替换 摘要：工具集成推理（TIR）由于长时程工具交互中的不稳定性和有限的模型容量，难以扩展到小语言模型。尽管像组相对策略优化这样的强化学习方法仅提供稀疏的结果级奖励。最近，在线策略蒸馏（OPD）通过从教师模型在学生生成轨迹上提供密集的令牌级监督而受到欢迎。然而，我们的实验表明，将OPD应用于TIR会导致一个关键的失败模式：错误的工具调用往往会在后续推理步骤中级联，逐步放大学生与教师之间的分歧，并使教师的令牌级监督越来越不可靠。为解决这一问题，我们提出了SOD，一种用于小语言模型智能体的逐步在线策略蒸馏框架，该框架基于步骤级分歧自适应地重新加权每个步骤的蒸馏强度。

    arXiv:2605.07725v3 Announce Type: replace-cross  Abstract: Tool-integrated reasoning (TIR) is difficult to scale to small language models due to instability in long-horizon tool interactions and limited model capacity. While reinforcement learning methods like group relative policy optimization provide only sparse outcome-level rewards. Recently, on-policy distillation (OPD) has gained popularity by supplying dense token-level supervision from a teacher on student-generated trajectories. However, our experiments indicate that applying OPD to TIR leads to a critical failure mode: erroneous tool calls tend to cascade across subsequent reasoning steps, progressively amplifying student-teacher divergence and rendering the teacher's token-level supervision increasingly unreliable. To address this, we propose SOD, a step-wise on-policy distillation framework for small language model agents, which adaptively reweights distillation strength at each step based on step-level divergence. Therefor
    
[^178]: 并非所有敏感性都是语义性的：大语言模型中的答案翻转与格式漂移

    Not All Sensitivity Is Semantic: Answer Flips vs. Format Drift in LLMs

    [https://arxiv.org/abs/2605.04665](https://arxiv.org/abs/2605.04665)

    论文提出ParaConsist基准，证明大语言模型的提示敏感性包含两种独立的失效模式——由提示脚手架驱动的格式漂移和由任务难度与模型能力主导的答案翻转，二者内部机制不同且相互冲突。

    

    当用户在不改变含义的情况下改写提示词时，大语言模型（LLM）可能以两种方式失败：改变其答案（答案翻转），或保留答案但破坏所要求的输出格式（格式漂移）。提示敏感性基准通常将两者合并为一个鲁棒性分数。我们使用ParaConsist——一个包含400个条目、具有经过验证的跨语系释义的基准，在14个开源权重模型和商业模型上进行测试——表明这些失败是截然不同的。在匹配的2×2因子设计中，提示脚手架解释了格式漂移52%的独特方差，而任务难度和模型能力主导答案翻转。白盒探测区分了它们的内部机制：格式漂移是后期层向散文生成方向的偏移，而答案翻转聚集在不确定的决策边界附近，且可通过单次前向传播进行预测（AUROC高达0.87）。这两种失败还相互冲突：强制裸输出……（原文摘要在此处截断）

    arXiv:2605.04665v3 Announce Type: replace  Abstract: When a user rewords a prompt without changing its meaning, a large language model (LLM) can fail in two ways: it can change its answer (answer flips), or it can keep the answer while breaking the requested output format (format drift). Prompt-sensitivity benchmarks routinely fold both into one robustness score. Using ParaConsist, a 400-item benchmark with verified cross-family paraphrases across 14 open-weight and commercial models, we show that these failures are distinct. In a matched 2x2 factorial design, prompt scaffolding explains 52% of unique variance in format drift, whereas task difficulty and model capability govern answer flips. White-box probing separates their internal mechanisms: format drift is a late-layer shift toward prose generation, while answer flips cluster near uncertain decision boundaries and are predictable from a single forward pass (AUROC up to 0.87). The two failures also conflict: enforcing bare outputs 
    
[^179]: 定位条目与总计皆可能有误的表格中的错误

    Locating Errors in Tables Whose Entries and Totals May Both Be Wrong

    [https://arxiv.org/abs/2604.23588](https://arxiv.org/abs/2604.23588)

    该论文研究了当表格的条目与总计都可能出错时如何定位错误，给出了使表格恢复自洽的最短更正列表长度的公式与唯一性判定条件，并证明在错误位置固定、大小随机的假设下，真实的更正几乎必然是唯一的最短列表。

    

    报告通常会打印一个表格，并附有每行的总计、每列的总计以及一个总总计。当条目和总计都可能出错时，我们探讨失败的求和运算能告诉我们错误出在哪里。我们假设正确的表格能够精确相加（不含舍入），并且一次更正可以用任何实数（包括负数）替换任何印刷数字。我们寻找使表格能够正确相加的最短更正列表，给出了其长度的公式，并描述了何时只有一个最短列表。即使最短列表是唯一的，它也不一定是真实的那个，因为错误可能部分相互抵消。将行总计视为额外的一列，列总计视为额外的一行，总总计位于两者的交汇处。假设错误的位置是固定的，而错误的大小是随机的且服从一个联合概率密度。那么，以概率一，真实的更正是唯一的……（摘要在此处被截断）

    arXiv:2604.23588v2 Announce Type: replace  Abstract: Reports often print a table together with a total for every row, a total for every column and a grand total. We ask what failed sums say about where the mistakes are, when entries and totals can both be wrong. We assume that the correct table adds up exactly, without rounding, and that a correction may replace any printed number by any real number, including a negative one. We look for the shortest lists of corrections that make the table add up. We give a formula for their length and describe when there is only one shortest list. A shortest list need not be the true one, even if it is the only one, because mistakes can cancel in part. Count the row totals as a further column and the column totals as a further row, with the grand total where the two meet. Suppose that the positions of the mistakes are fixed and that their sizes are random with a joint probability density. Then, with probability one, the true corrections are the only 
    
[^180]: 例外中的例外：一条规则需要被读到多深？

    Exceptions to Exceptions: How Deep Must a Rule Be Read?

    [https://arxiv.org/abs/2604.23585](https://arxiv.org/abs/2604.23585)

    该论文证明：对于含嵌套例外的树状法律文本，当条件满足概率低于某临界值时，有限深度阅读的出错概率随深度指数衰减；一旦超过该临界值，任何阅读深度下都存在以固定正概率被误读的文本。

    

    法律可以包含“例外的例外”。一条条款恰好在其条件被满足且其任何例外都不适用时才适用。读者沿着一条规则的例外逐层深入到某个深度，并仅凭条件来判断最后到达的条款。如果各条件是否满足是相互独立的随机事件，那么需要阅读到多深？设这些条款在规则之下构成一棵有限树。固定每条条款的例外数量上限（至少为二）以及条件满足概率的上限（小于一）。我们证明：当该概率低于某个临界值时，错误回答的概率存在一个对所有此类文本普遍适用的界，该界随阅读深度呈指数递减；而当该概率高于临界值时，在每个深度都存在某些此类文本以至少固定的正概率被误读。该临界值源自随机树上针对正则文本的博弈，其中每个条件都具有最大概率，且位于最末层之上的每条条款都具有最大……

    arXiv:2604.23585v2 Announce Type: replace  Abstract: Laws can contain exceptions to exceptions. A provision applies exactly when its condition is met and none of its exceptions applies. A reader follows the exceptions from a rule down to some depth and judges those reached last by their conditions alone. How much must be read if conditions are met independently at random? Let the provisions form a finite tree below the rule. Fix a maximal number of exceptions per provision, at least two, and a maximal probability of a condition, below one. We show that, below a critical value of this probability, the chance of a wrong answer has a bound, common to all such texts, that decreases exponentially with depth. Above it, at every depth some such texts are read wrongly with at least a fixed positive probability. The critical value is known from games on random trees for regular texts, in which every condition has the maximal probability and every provision above the last level has the maximal n
    
[^181]: 顺序询问语言模型的最坏情况期望成本

    The Worst-Case Expected Cost of Asking Language Models in Sequence

    [https://arxiv.org/abs/2604.23577](https://arxiv.org/abs/2604.23577)

    本文在仅已知各语言模型成功率的前提下，确定了任意预先固定的顺序询问序列期望成本的精确范围，刻画了使每个序列期望成本最大的最坏失败模式（即保证成本），并证明模型排序后用已知算法即可找到保证成本最低的询问序列。

    

    若干个语言模型可以被依次询问，直到一个无误的检查接受某个答案，或者所选的序列结束。期望成本取决于各模型在同一问题上失败的重合程度，而这通常无法由它们各自的成功率所决定。我们假设这些成功率是关于成功情况的全部已知信息。每个模型具有对所有问题相同的已知正价格；如果没有任何被询问的模型解决问题，则需支付一个已知的非负损失。我们研究对所有问题预先固定、每个模型至多被询问一次且可以为空的序列。我们确定了每个序列期望成本的精确范围。有一种失败模式使每个序列达到其最高的期望成本，称为其保证成本：在该模式下，一个模型会解决所有成功率与之相等或更低的模型所能解决的每一个问题。一旦对模型进行排序，一个已知的算法即可找到保证成本最低且……的序列（摘要原文在此处截断）。

    arXiv:2604.23577v2 Announce Type: replace  Abstract: Several language models can be asked in turn until an error-free check accepts an answer or the chosen sequence ends. The expected cost depends on how often the models fail on the same question, which their separate success rates do not in general determine. We suppose that these rates are all that is known about the successes. Each model has a known positive price, the same for every question, and a known nonnegative loss is paid if no model asked solves the question. We study sequences that are fixed in advance for all questions, ask each model at most once and may be empty. We determine the exact range of the expected cost of every sequence. One pattern of failures gives every sequence its highest expected cost, called its guaranteed cost: a model solves every question that a model with an equal or lower success rate solves. Once the models are sorted, a known algorithm finds a sequence with the lowest guaranteed cost and rising s
    
[^182]: 面向语言模型推理的同伴预测自训练

    Peer-Predictive Self-Training for Language Model Reasoning

    [https://arxiv.org/abs/2604.13356](https://arxiv.org/abs/2604.13356)

    该论文提出了一种无标签的同伴预测自训练框架（PST），让多个语言模型以跨模型聚合答案作为内部参考信号，并利用逐点互信息来调节自训练更新幅度，从而在数学推理任务上实现无需外部监督的协同自我改进。

    

    在缺乏外部监督的情况下，实现语言模型的持续自我改进仍然是一个悬而未决的挑战。我们提出了同伴预测自训练，这是一种无标签微调框架，多个语言模型通过将跨模型的聚合响应作为内部训练信号来协同改进。给定一个提示，各模型依次生成响应；最终的聚合答案在实践中通常比单个响应更可靠，可作为学习的内部参考。我们使用逐点互信息（PMI）来衡量每个中间响应对聚合结果的信息含量，并利用该信号来调节自训练更新的幅度：与聚合结果已经一致的响应获得较小的更新，而信息量较少或与聚合结果不一致的响应则获得较大的更新。在包括 SimulEq、MATH-500-Numeric 和 MultiArith 在内的数学推理基准上，PST 提升……

    arXiv:2604.13356v4 Announce Type: replace-cross  Abstract: Mechanisms for continued self-improvement of language models without external supervision remain an open challenge. We propose Peer-Predictive Self-Training (PST), a label-free fine-tuning framework in which multiple language models improve collaboratively by using a cross-model aggregate response as an internal training signal. Given a prompt, models generate responses sequentially; the final aggregated answer, which is often more reliable than individual responses in practice, serves as an internal reference for learning. We measure how informative each intermediate response is about the aggregate using pointwise mutual information (PMI), and use this signal to scale self-training updates: responses already aligned with the aggregate receive smaller updates, while less informative or misaligned responses receive larger ones. On mathematical reasoning benchmarks, including SimulEq, MATH-500-Numeric, and MultiArith, PST improve
    
[^183]: SepSeq：一种用于大语言模型长数值序列处理的无训练框架

    SepSeq: A Training-Free Framework for Long Numerical Sequence Processing in LLMs

    [https://arxiv.org/abs/2604.07737](https://arxiv.org/abs/2604.07737)

    SepSeq是一种无需训练的即插即用框架，通过策略性插入分隔符token作为注意力汇聚点来缓解Softmax注意力分散问题，在9个主流LLM上将长数值序列处理的准确率平均相对提升35.6%，同时减少16.4%的推理token消耗。

    

    尽管基于Transformer的大语言模型（LLM）在理论上支持海量的上下文窗口，但在处理长数值序列时却会出现严重的性能下降。我们将这一失败归因于Softmax机制中的注意力分散，它阻碍了模型集中注意力。为了克服这一问题，我们提出了Separate Sequence（SepSeq），这是一种无需训练、即插即用的框架，通过策略性地插入分隔符token来缓解注意力分散。在机制层面，我们证明了分隔符token充当注意力汇聚点，重新校准注意力以聚焦于局部片段，同时保留全局上下文。在9个广泛使用的LLM上进行的大量评估证实了我们方法的有效性：SepSeq在多个领域平均相对准确率提升35.6%，同时平均减少总推理token消耗16.4%。

    arXiv:2604.07737v2 Announce Type: replace  Abstract: While transformer-based Large Language Models (LLMs) theoretically support massive context windows, they suffer from severe performance degradation when processing long numerical sequences. We attribute this failure to the attention dispersion in the Softmax mechanism, which prevents the model from concentrating attention. To overcome this, we propose Separate Sequence (SepSeq), a training-free, plug-and-play framework to mitigate dispersion by strategically inserting separator tokens. Mechanistically, we demonstrate that separator tokens act as an attention sink, recalibrating attention to focus on local segments while preserving global context. Extensive evaluations on 9 widely-adopted LLMs confirm the effectiveness of our approach: SepSeq yields an average relative accuracy improvement of 35.6% across diverse domains while reducing total inference token consumption by 16.4% on average.
    
[^184]: WebExpert：具有评论家引导专家经验的高精度搜索领域感知网络智能体

    WebExpert: domain-aware web agents with critic-guided expert experience for high-precision search

    [https://arxiv.org/abs/2604.06177](https://arxiv.org/abs/2604.06177)

    WebExpert是一个领域感知的网络智能体，通过句子级经验检索、弱监督面板归纳和偏好优化规划三项创新，在金融、生物医学等专业领域的网络搜索任务中显著提升答案精确匹配率并减少页面跳转次数。

    

    金融、生物医学和制药等领域的专业网络任务仍然具有挑战性，原因在于缺乏领域先验知识：查询容易漂移、证据噪声大、推理脆弱。我们提出了WebExpert，一个领域感知的网络智能体，其特点包括：(i) 基于主题合并和规则蒸馏的句子级经验检索；(ii) 轻量模式的面板归纳，通过弱监督自举出时间/地区/政策/行业等面板维度，而非依赖静态手写词库；(iii) 偏好优化规划，通过成对偏好学习和覆盖率感知目标共同改进查询规划与检索。在推理阶段，轻量级经验门控使解码偏向活跃面板维度，并在低检索置信度时执行回退机制。在GAIA、GPQA、HLE和WebWalkerQA基准上，WebExpert相比最强的浏览基线将答案精确匹配率（EM）提升了1.5-1.8个百分点（WebExpert+SFT提升3.0-4.4个百分点），同时减少了页面跳转次数。

    arXiv:2604.06177v2 Announce Type: replace-cross  Abstract: Specialized web tasks in finance, biomedicine, and pharmaceuticals remain challenging due to missing domain priors: queries drift, evidence is noisy, and reasoning is brittle. We present WebExpert, a domain-aware web agent featuring: (i) sentence-level experience retrieval with topic merging and rule distillation, (ii) schema-light facet induction that bootstraps time/region/policy/industry facets from weak supervision instead of static hand-written lexicons, and (iii) preference-optimized planning that jointly improves query planning and retrieval via pairwise preference learning alongside a coverage-aware objective. At inference, a lightweight experience gate biases decoding toward active facets with fallback under low-retrieval confidence. On GAIA, GPQA, HLE, and WebWalkerQA, WebExpert improves Answer Exact Match (EM) by 1.5-1.8 pp (and WebExpert+SFT by 3.0-4.4 pp) over the strongest browsing baseline while reducing page hop
    
[^185]: 基于多Token预测与潜在语义增强的一致性世界模型研究

    Toward Consistent World Models with Multi-Token Prediction and Latent Semantic Enhancement

    [https://arxiv.org/abs/2604.06155](https://arxiv.org/abs/2604.06155)

    本文提出LSE-MTP方法，通过将多Token预测锚定到教师强制的隐藏状态轨迹上，解决了标准MTP因离散Token监督导致的结构性幻觉问题，从而帮助LLM学习更一致的内部世界模型。

    

    大型语言模型（LLMs）能否发展出连贯的内部世界模型仍是一个核心争论。传统的下一Token预测（NTP）仅关注单步超前的监督，而多Token预测（MTP）在学习更结构化的表示方面已展现出潜力。在本工作中，我们从理论视角分析了MTP的梯度归纳偏置，并辅以实证证据，展示了在共享未来目标和模型的显式条件下，梯度耦合如何诱导表示的收缩性。然而，我们发现标准MTP常常遭受结构性幻觉的困扰，即离散Token监督可能促使模型在潜在空间中形成违反环境约束的非法捷径。为解决这一问题，我们提出了一种新颖的方法——潜在语义增强多Token预测（LSE-MTP），该方法将预测锚定到教师强制的隐藏状态轨迹上。在合成图和曼哈顿（网格环境）实验中……（原文摘要在此处被截断）

    arXiv:2604.06155v3 Announce Type: replace-cross  Abstract: Whether Large Language Models (LLMs) develop coherent internal world models remains a core debate. While conventional Next-Token Prediction (NTP) focuses on one-step-ahead supervision, Multi-Token Prediction (MTP) has shown promise in learning more structured representations. In this work, we provide a theoretical perspective analyzing the gradient inductive bias of MTP, supported by empirical evidence, showing how gradient coupling can induce representational contractivity under a shared future target and explicit conditions on the model. However, we reveal that standard MTP often suffers from structural hallucinations, where discrete token supervision can encourage illegal shortcuts in latent space that violate environmental constraints. To address this, we propose a novel method Latent Semantic Enhancement MTP (LSE-MTP), which anchors predictions to teacher-forced hidden state trajectories. On synthetic graphs and Manhattan 
    
[^186]: 相同的几何结构，相反的噪声：Transformer数值大小表征缺乏标量变异性

    Same Geometry, Opposite Noise: Transformer Magnitude Representations Lack Scalar Variability

    [https://arxiv.org/abs/2604.04469](https://arxiv.org/abs/2604.04469)

    研究发现Transformer语言模型数值表征的变异性随数值增大反而降低，与生物数值系统中“噪声随数值成比例增长”的标量变异性特性恰好相反。

    

    标量变异性——即表征噪声随数值大小成比例增长、产生恒定变异系数的现象——是生物数值大小系统的标志性特征。我们通过分析三个70-80亿参数模型（Llama-3-8B-Instruct、Mistral-7B-Instruct-v0.3、Llama-3-8B-Base；数据来自Cacioli, 2026）中26个数值大小在载体句子间隐状态表征的离散度，检验了Transformer语言模型是否表现出这一特性。我们发现结果恰恰相反：表征变异性沿数值大小轴随数值增大而降低（标度指数α约-0.19；三个模型中16个主要层级均无α>0）。这一负号在全维空间中（α约-0.04）以及在句子身份校正后（α约-0.007）均保持一致。这种反标量模式沿数值大小轴比沿正交维度强3-5倍，且语料频率……

    arXiv:2604.04469v2 Announce Type: replace  Abstract: Scalar variability -- the finding that representational noise scales proportionally with magnitude, producing a constant coefficient of variation -- is a hallmark of biological magnitude systems. We tested whether transformer language models exhibit this property by analysing the dispersion of hidden-state representations across carrier sentences for 26 numerical magnitudes in three 7-8B parameter models (Llama-3-8B-Instruct, Mistral-7B-Instruct-v0.3, Llama-3-8B-Base; data from Cacioli, 2026). We found the opposite: representational variability decreased with magnitude along the magnitude axis (scaling exponent alpha approx -0.19; 0/16 primary layers with alpha > 0, all three models). The negative sign was consistent in full-dimensional space (alpha approx -0.04) and after sentence-identity correction (alpha approx -0.007). The anti-scalar pattern was 3-5x stronger along the magnitude axis than orthogonal dimensions, and corpus frequ
    
[^187]: IndustryCode：一个面向工业代码生成的基准

    IndustryCode: A Benchmark for Industry Code Generation

    [https://arxiv.org/abs/2604.02729](https://arxiv.org/abs/2604.02729)

    该论文提出了首个跨越多个工业领域和多种编程语言的综合性代码生成基准IndustryCode，包含由125个工业挑战衍生的579个子问题，用以评估大型语言模型在真实工业场景中的代码生成与泛化能力。

    

    大型语言模型（LLM）的代码生成与理解已成为工业智能化与决策优化的核心驱动力，在金融、自动化和航空航天等领域得到广泛应用。尽管近期的进展展示了LLM在通用代码生成方面的卓越潜力，但现有基准主要局限于单一领域和单一语言，因此无法有效评估真实工业应用所需的泛化能力，也无法反映复杂工业场景所要求的编程水平。为弥补这一空白，我们提出了IndustryCode——首个旨在覆盖多个工业领域和多种编程语言的综合性基准。IndustryCode包含由125个主要工业挑战衍生出的579个子问题，并配有严谨的问题描述和测试用例。它涵盖了广泛的（原文摘要至此截断）

    arXiv:2604.02729v2 Announce Type: replace-cross  Abstract: Code generation and comprehension by Large Language Models (LLMs) have emerged as core drivers of industrial intelligence and decision optimization, finding widespread application in fields such as finance, automation, and aerospace. Although recent advancements have demonstrated the remarkable potential of LLMs in general code generation, existing benchmarks are mainly confined to single domains and languages. Consequently, they fail to effectively evaluate the generalization capabilities required for real-world industrial applications or to reflect the coding proficiency demanded by complex industrial scenarios. To bridge this gap, we introduce IndustryCode, the first comprehensive benchmark designed to span multiple industrial domains and programming languages. IndustryCode comprises 579 sub-problems derived from 125 primary industrial challenges, accompanied by rigorous problem descriptions and test cases. It covers a wide 
    
[^188]: 大语言模型隐状态中的范畴知觉：数字位数边界处的结构性扭曲

    Categorical Perception in Large Language Model Hidden States: Structural Warping at Digit-Count Boundaries

    [https://arxiv.org/abs/2603.28258](https://arxiv.org/abs/2603.28258)

    研究发现大语言模型的隐状态表征在数字位数边界（10和100）处出现了类似人类范畴知觉的结构性几何扭曲，且该效应仅出现在具有分词不连续性的结构边界处。

    

    范畴知觉（CP）——即在类别边界处辨别能力的增强——是知觉心理学中被研究最多的现象之一。本文报告了类似的几何扭曲现象出现在处理阿拉伯数字的大语言模型（LLM）隐状态表示中。通过对来自五个架构系列的六个模型进行表征相似性分析，研究发现，在所有被测模型的100%主要层中，CP加性模型（对数距离加上边界提升项）比纯连续模型更好地拟合表征几何。该效应特异于结构性定义的边界（即在10和100处的数字位数转换），在非边界对照位置上不存在，并且在温度领域中也缺失——因为在该领域中语言类别（热/冷）缺乏分词层面的不连续性。研究揭示了两种性质截然不同的特征：“经典范畴知觉”（Gemma、Qwen），其中模型同时……

    arXiv:2603.28258v3 Announce Type: replace-cross  Abstract: Categorical perception (CP) -- enhanced discriminability at category boundaries -- is among the most studied phenomena in perceptual psychology. This paper reports that analogous geometric warping occurs in the hidden-state representations of large language models (LLMs) processing Arabic numerals. Using representational similarity analysis across six models from five architecture families, the study finds that a CP-additive model (log-distance plus a boundary boost) fits the representational geometry better than a purely continuous model at 100% of primary layers in every model tested. The effect is specific to structurally defined boundaries (digit-count transitions at 10 and 100), absent at non-boundary control positions, and absent in the temperature domain where linguistic categories (hot/cold) lack a tokenisation discontinuity. Two qualitatively distinct signatures emerge: "classic CP" (Gemma, Qwen), where models both cat
    
[^189]: PROMPT2BOX：通过揭示提示词间的蕴含结构改进大语言模型弱点发现与具体性估计

    PROMPT2BOX:Improving LLM Weakness Discovery and Specificity Estimation by Uncovering Entailment Structure among Prompts

    [https://arxiv.org/abs/2603.21438](https://arxiv.org/abs/2603.21438)

    该论文提出Prompt2Box方法，将提示词嵌入到盒嵌入空间中，以同时捕捉语义相似性和提示词之间的具体性（蕴含）关系，从而实现对大语言模型弱点的细粒度发现与具体性估计。

    

    为了发现大语言模型（LLM）的弱点，研究者们通常将提示词嵌入到向量空间中并进行聚类，以提取有价值的模式。然而，向量嵌入主要捕捉的是主题层面的相似性；因此，共享同一主题但在具体性（进而难度）上不同的提示词往往被表示得相似，这使得细粒度的弱点分析变得困难。为了解决这一局限，我们提出了Prompt2Box，它使用一个经过训练的编码器将提示词嵌入到盒嵌入（box embedding）空间中。该编码器在现有数据集和合成数据集上训练，输出的盒嵌入不仅能捕捉语义相似性，还能捕捉提示词之间的具体性关系（例如，“写一个冒险故事”比“写一个故事”更具体）。我们进一步开发了一种新颖的盒嵌入降维技术，以便于数据集的可视化和比较。我们的实验表明，盒嵌入始终能够……

    arXiv:2603.21438v3 Announce Type: replace  Abstract: To discover the weaknesses of LLMs, researchers often embed prompts into a vector space and cluster them to extract insightful patterns. However, vector embeddings primarily capture topical similarity; as a result, prompts that share a topic but differ in specificity, and consequently in difficulty, are often represented similarly, making fine-grained weakness analysis difficult. To address this limitation, we propose Prompt2Box, which embeds prompts into a box embedding space using a trained encoder. The encoder, trained on existing and synthesized datasets, outputs box embeddings that capture not only semantic similarity but also specificity relations between prompts (e.g., "writing an adventure story" is more specific than "writing a story"). We further develop a novel dimension reduction technique for box embeddings to facilitate dataset visualization and comparison. Our experiments demonstrate that box embeddings consistently ca
    
[^190]: RRAttention：通过逐头轮转（Round-Robin）移位实现动态块稀疏注意力以支持长上下文推理

    RRAttention: Dynamic Block Sparse Attention via Per-Head Round-Robin Shifts for Long-Context Inference

    [https://arxiv.org/abs/2602.05853](https://arxiv.org/abs/2602.05853)

    RRAttention 提出逐头轮转采样策略，在保持查询独立性的同时实现高效的全局模式发现，将注意力复杂度从 O(L²) 降至 O(L²/S²)，从而实现高效的长上下文推理。

    

    注意力机制的二次方复杂度是大型语言模型处理长上下文时的关键瓶颈。动态稀疏注意力方法虽然提供了输入自适应的效率，但面临着根本性的权衡：需要预处理、缺乏全局评估、违反查询独立性，或产生高昂的计算开销。我们提出RRAttention，一种新颖的动态稀疏注意力方法，通过逐头轮转采样策略同时实现了所有期望的特性。通过在每个步幅内跨注意力头轮转查询采样位置，RRAttention在保持查询独立性的同时，能够通过步幅级聚合实现高效的全局模式发现。我们的方法将复杂度从 O(L²) 降低到 O(L²/S²)，并采用自适应 Top-τ 选择以实现最优稀疏度。在自然语言理解（HELMET）等任务上的大量实验验证了方法的有效性。

    arXiv:2602.05853v2 Announce Type: replace  Abstract: The quadratic complexity of attention mechanisms poses a critical bottleneck for large language models processing long contexts. While dynamic sparse attention methods offer input-adaptive efficiency, they face fundamental trade-offs: requiring preprocessing, lacking global evaluation, violating query independence, or incurring high computational overhead. We present RRAttention, a novel dynamic sparse attention method that simultaneously achieves all desirable properties through a head \underline{r}ound-\underline{r}obin (RR) sampling strategy. By rotating query sampling positions across attention heads within each stride, RRAttention maintains query independence while enabling efficient global pattern discovery with stride-level aggregation. Our method reduces complexity from $O(L^2)$ to $O(L^2/S^2)$ and employs adaptive Top-$\tau$ selection for optimal sparsity. Extensive experiments on natural language understanding (HELMET) and 
    
[^191]: 指令锚点：剖析模态仲裁的机制动力学

    Instruction Anchor: Dissecting the Mechanistic Dynamics of Modality Arbitration

    [https://arxiv.org/abs/2602.03677](https://arxiv.org/abs/2602.03677)

    该论文通过信息流视角揭示了多模态大语言模型的模态仲裁机制：指令token作为结构性锚点，浅层注意力层无差别地将多模态信息聚合到指令token上，而深层注意力层则由稀疏的注意力头子集驱动，根据指令意图选择性地强化符合指令的子空间来完成模态仲裁。

    

    模态遵循是指根据用户指令有选择地利用多模态上下文的能力，它对多模态大语言模型（MLLMs）在现实世界部署中的安全性和可靠性至关重要。然而，支配这一决策过程的内部机制在很大程度上仍未被充分探索。在本工作中，我们从信息流的视角研究了模态遵循背后的机制。我们的发现揭示了指令token充当模态仲裁的结构性锚点：浅层注意力层执行无差别信息传递，将多模态线索聚合到指令token上作为潜在缓冲区；相比之下，深层注意力层选择性地强化符合指令的子空间，并根据指令指定的意图解决模态仲裁，这一过程由一个稀疏的注意力头子集驱动。针对性的注意力头干预（摘要在此处截断）

    arXiv:2602.03677v3 Announce Type: replace  Abstract: Modality following is the ability to selectively leverage multimodal contexts based on user instructions. It is fundamental to the safety and reliability of multimodal large language models (MLLMs) in real-world deployments. However, the internal mechanisms governing this decision-making process remain largely under-explored. In this work, we investigate the mechanism underlying modality following through an information flow perspective. Our findings reveal that instruction tokens serve as structural anchor for modality arbitration: Shallow attention layers perform undifferentiated information transfer, aggregating multimodal cues to instruction tokens as a latent buffer; in contrast, deep attention layers selectively strengthen the instruction-compliant subspace and resolve modality arbitration according to the instruction-specified intent, with a sparse subset of attention heads driving this process. Targeted attention-head interve
    
[^192]: 抓住那个想法：评估KV缓存压缩在推理任务上的表现

    Hold Onto That Thought: Assessing KV Cache Compression On Reasoning

    [https://arxiv.org/abs/2512.12008](https://arxiv.org/abs/2512.12008)

    该论文系统评估了多种流行的KV缓存压缩策略在需要长解码的单查询推理任务上的表现，揭示了针对预填充阶段设计的驱逐方法在长链推理场景下的局限性。

    

    大型语言模型（LLM）在长上下文任务上表现出色，但往往受制于内存瓶颈。具体而言，用于显著加速注意力计算的KV缓存会随上下文长度线性增长。为缓解单轮查询中的缓存增长问题，已有一系列压缩算法被提出，它们通过驱逐不重要的token来减少缓存占用。然而，许多流行策略主要针对预填充阶段，即处理较长的提示上下文，其性能很少在需要长解码的推理任务上得到评估。特别是，简短但复杂的提示（如GSM8K和MATH500等基准测试中的提示）通常需要多步推理和自我反思，从而产生较长的推理序列。在这项工作中，我们研究了多种流行的压缩策略在单查询长推理任务上的性能，并发现那些针对“重击者”token（heavy-hitter）的方法……

    arXiv:2512.12008v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) have demonstrated remarkable performance on long-context tasks, but are often bottlenecked by memory constraints. Namely, the KV cache, which is used to significantly speed up attention computations, grows linearly with context length. A suite of compression algorithms has been introduced to alleviate cache growth for single-turn queries by evicting unimportant tokens. However, several popular strategies are targeted towards the prefill phase, i.e., processing long prompt context, and their performance is rarely assessed on reasoning tasks requiring long decoding. In particular, short but complex prompts, such as those in benchmarks like GSM8K and MATH500, often benefit from multi-step reasoning and self-reflection, resulting in long reasoning sequences. In this work, we study the performance of several popular compression strategies on single-query long-reasoning tasks. We determine that heavy-hitt
    
[^193]: ARES：基于难度感知的Token级熵塑形的多模态自适应推理

    ARES: Multimodal Adaptive Reasoning via Difficulty-Aware Token-Level Entropy Shaping

    [https://arxiv.org/abs/2510.08457](https://arxiv.org/abs/2510.08457)

    ARES通过难度感知的token级熵塑形方法，动态调整多模态大推理模型在不同难度任务上的探索力度，解决了简单问题上过度思考、困难问题上探索不足的不平衡问题。

    

    多模态大型推理模型（MLRMs）的最新进展显著提升了其解决复杂文本和视觉任务的能力。然而，这些模型往往在简单问题上“过度思考”，产生不必要冗长的推理过程，而在具有挑战性的问题上探索不足，导致错失解决方案。为了解决这种不平衡，我们提出了ARES，一个用于自适应推理的统一开源框架，它能够根据任务难度动态分配探索力度。我们的方法源于两个关键的经验发现：(i) 虽然单token熵存在噪声，但高窗口熵（HWE）token（即在滑动窗口下平均的token级熵）能够可靠地捕捉推理的关键时刻；(ii) 降低HWE的使用有利于简单问题的求解，而增加它对于解决难题则至关重要。基于这些见解，ARES引入了一个两阶段训练流水线。在自适应冷启动阶段……

    arXiv:2510.08457v2 Announce Type: replace  Abstract: Recent advances in multimodal large reasoning models (MLRMs) have substantially improved their ability to solve complex textual and visual tasks. However, these models tend to overthink on simple problems, producing unnecessarily lengthy reasoning traces, while under-exploring on challenging ones, leading to missed solutions. To address this imbalance, we propose ARES, a unified open-source framework for adaptive reasoning that dynamically allocates exploration effort based on task difficulty. Our approach is motivated by two key empirical findings: (i) while single-token entropy is noisy, high window-entropy (HWE) tokens (token-level entropies averaged under a sliding window) can reliably capture reasoning-critical moments; and (ii) reducing HWE usage benefits easy problems, while increasing it is essential for solving hard ones. Building on these insights, ARES introduces a two-stage training pipeline. In the Adaptive Cold-Start st
    
[^194]: 从上下文去噪视角重新审视长上下文建模

    Revisiting Long-context Modeling from Context Denoising Perspective

    [https://arxiv.org/abs/2510.05862](https://arxiv.org/abs/2510.05862)

    该论文提出用积分梯度（IG）分数来检测和量化上下文中的无关噪声，并据此提出上下文去噪训练（CDT）策略，通过缓解无关token对模型注意力的干扰，显著提升长上下文模型对关键信息的关注和预测能力。

    

    长上下文模型（LCMs）在处理长序列方面展现出巨大潜力，推动了众多实际应用的发展。LCMs的成功可归因于其能够定位上下文中隐含的关键信息以进行后续预测的能力。然而，近期研究表明，LCMs往往容易受到上下文噪声（即无关的token）的影响，这些噪声可能会误导模型的注意力。在本文中，我们对上下文噪声进行了细粒度分析，并提出了一种有效的度量指标——积分梯度分数，用于检测和量化上下文中的噪声信息。我们的研究发现，即使只是简单地缓解检测到的上下文噪声，也能显著增强模型对关键token的注意力，并有利于后续的预测。基于这一见解，我们提出了上下文去噪训练（CDT），这是一种简单而有效的训练策略，能够改善模型对关键信息的注意力（摘要原文在此处截断）。

    arXiv:2510.05862v3 Announce Type: replace-cross  Abstract: Long-context models (LCMs) have demonstrated great potential in processing long sequences, facilitating many real-world applications. The success of LCMs can be attributed to their ability to locate implicit critical information within the context for further prediction. However, recent research reveals that LCMs are often susceptible to contextual noise, i.e., irrelevant tokens, that can mislead model attention. In this paper, we conduct a fine-grained analysis of the context noise and propose an effective metric, the Integrated Gradient~(IG) score, to detect and quantify the noise information within the context. Our findings reveal that even simple mitigation of detected context noise can substantially boost the model's attention on critical tokens and benefit subsequent predictions. Building on this insight, we propose Context Denoising Training~(CDT), a straightforward yet effective training strategy that improves attention
    
[^195]: AutiHero：让家长参与为自闭症儿童创作个性化、多路径社交故事

    AutiHero: Engaging Parents in Creating Personalized, Multi-path Social Narratives for Autistic Children

    [https://arxiv.org/abs/2509.17608](https://arxiv.org/abs/2509.17608)

    AutiHero是一个基于生成式AI的社交故事系统，帮助家长为自闭症儿童创作个性化的多路径故事，使亲子共读时能共同探索不同行为选择及其后果，有助于促进日常情境讨论与家长反思。

    

    面向自闭症儿童的社交故事以明确且结构化的形式呈现日常社交情境，使原本不成文的社交规范变得更加具体。然而，社交故事通常是线性的，且个性化定制十分费力，限制了探索同一情境在不同回应下可能如何展开的机会。我们提出了AutiHero，一个基于生成式AI的社交故事系统，它支持家长针对孩子遇到的具体日常情境创作个性化、多路径的故事，并使亲子能够在共读过程中共同探索行为选择及其后果。一项为期两周、涉及16对自闭症儿童-家长组合的实地部署研究表明，家长们积极与孩子共同创作、改编和阅读故事，表明此类故事有潜力促进对日常情境的讨论以及家长的反思。我们的工作为真实情境化的文本+图像（摘要原文在此处截断）

    arXiv:2509.17608v4 Announce Type: replace-cross  Abstract: Social narratives for autistic children present everyday social situations in explicit and structured forms, making otherwise unwritten social norms more concrete. Social narratives, however, are often linear and effortful to personalize, limiting opportunities to explore how the same situation may unfold through different responses. We present AutiHero, a generative AI-based social narrative system, which supports parents to create personalized, multi-path stories about specific everyday situations their children encounter, while enabling them to explore behavioral choices and consequences together in reading. A two-week deployment study with 16 autistic child-parent dyads showed that parents actively created, adapted, and read stories with their children, suggesting the potential of such stories to facilitate discussion of everyday situations and parental reflection. Our work contributes to real-world-contextualized text+imag
    
[^196]: LENS：利用中间层答案概率在多个语言模型中进行选择

    LENS: Choosing Among Language Models with Intermediate-Layer Answer Probabilities

    [https://arxiv.org/abs/2507.23167](https://arxiv.org/abs/2507.23167)

    LENS 方法通过在语言模型中间层的答案概率上拟合线性分类器来从多个模型中选择最佳答案，虽然相比仅用最终层分布有小幅提升，但并未可靠地超越简单的概率平均或最强的单一模型。

    

    LENS 通过为每个语言模型拟合一个基于跨层 logit-lens 答案概率的线性分类器，来估计其最终答案是否正确，从而在多个语言模型给出的答案中进行选择。作者测试了中间层信息是否有助于在三个模型和四个二元推理任务上进行模型选择。使用 Adam 训练时，LENS 达到了 79.58% 的平均准确率，而将最终分布每次读取重复一次则达到了 80.00%。在探索性的正则化拟合中，使用所有层的分布得分为 79.50%，而仅使用最终分布为 78.05%，增益主要体现在 ProofWriter 任务上。跨层跟踪所选标签的概率得分为 80.35%，而仅使用其匹配的最终概率为 79.15%。然而，其准确率与概率平均方法（79.80%）或最强的单一模型 Mistral-7B（80.65%）相比并没有可靠的差异。作者还证明了一个理论结果：对答案列的任何排列都保持不变的线性分数必然是常数。（注：原摘要在此处被截断）

    arXiv:2507.23167v2 Announce Type: replace-cross  Abstract: LENS selects among answers from several language models by fitting, for each model, a linear classifier on logit-lens answer probabilities across layers to estimate whether its final answer is correct. I test whether intermediate layers aid selection across three models and four binary reasoning tasks. Trained with Adam, LENS reached 79.58% mean accuracy, while repeating the final distribution once per readout reached 80.00%. In exploratory regularized fits, all distributions scored 79.50% versus 78.05% for the final distribution, with gains mainly on ProofWriter. Tracking the chosen label's probability across layers scored 80.35%, versus 79.15% for its matched final probability alone. Its accuracy did not differ reliably from probability averaging (79.80%) or from Mistral-7B (80.65%), the strongest single model. I prove that a linear score invariant to every permutation of the answer columns must be constant. Exchanging True a
    
[^197]: 通过动态目标边距实现鲁棒的偏好优化

    Robust Preference Optimization via Dynamic Target Margins

    [https://arxiv.org/abs/2506.03690](https://arxiv.org/abs/2506.03690)

    本文提出γ-PO算法，通过在偏好对级别动态调整奖励边距，优先高置信度样本并抑制噪声，从而提升DPO在大模型对齐中的鲁棒性。

    

    大型语言模型的对齐对于确保其在实际应用中的安全性和可靠性至关重要。直接偏好优化作为一种高效方法，可直接使用偏好对优化模型，显著降低了资源需求。然而，DPO的有效性在很大程度上依赖于数据质量，而数据质量经常受到噪声的影响而受损。在这项工作中，我们提出了γ-PO，一种动态目标边距的偏好优化算法，它可以在偏好对层面调整奖励边距。通过引入针对具体实例的边距校准，γ-PO策略性地优先考虑高置信度的偏好对（即表现出更高奖励边距的对），同时抑制来自模糊偏好对的潜在噪声。此外，γ-PO是一种即插即用的方法，兼容依赖偏好对之间奖励边距的DPO各类变体。在AlpacaEval2和Arena等基准测试中……

    arXiv:2506.03690v3 Announce Type: replace  Abstract: The alignment of Large Language Models (LLMs) is crucial for ensuring their safety and reliability in practical applications. Direct Preference Optimization (DPO) has emerged as an efficient method that directly optimizes models using preference pairs, significantly reducing resource demands. However, the effectiveness of DPO heavily depends on the data quality, which is frequently compromised by noise. In this work, we propose $\gamma$-PO, a dynamic target margin preference optimization algorithm that adjust reward margins at the pairwise level. By introducing instance-specific margin calibration, $\gamma$-PO strategically prioritizes high-confidence pairs (those demonstrating higher reward margins) while suppressing potential noise from ambiguous pairs. Moreover, $\gamma$-PO is a plug-and-play method, compatible with variants of DPO that rely on reward margin between preference pairs. Across benchmarks such as AlpacaEval2 and Arena
    
[^198]: PAM：基于政策派生监督训练审核过滤器

    PAM: Training Moderation Filters from Policy-Derived Supervision

    [https://arxiv.org/abs/2505.19766](https://arxiv.org/abs/2505.19766)

    PAM框架将自然语言政策编译为带合规分数的结构化监督数据，无需人工标注即可训练定制审核过滤器，在安全基准和新建政策执行基准上达到或超越现有安全过滤器和政策推理模型的表现。

    

    大语言模型（LLM）仍然容易受到对齐失效和越狱攻击的影响，这使得诸如审核过滤器之类的外部安全保障变得至关重要，然而现有过滤器往往仅狭隘地关注安全性，无法满足现实部署中更广泛的对齐需求。我们提出了政策对齐审核框架，该框架将自然语言政策编译为结构化监督，其形式为带有合规分数的标注提示-响应对，从而无需人工标注即可训练定制的审核过滤器。通过将政策转化为训练信号而非依赖推理时的推理，PAM 支持在多样化政策设置下进行可扩展的、面向特定应用的对齐。PAM 训练的过滤器在公共安全基准上达到或超越了强大的安全过滤器和政策推理模型，并在 PAMBench（四个新引入的人工标注政策执行基准）上表现优于它们。

    arXiv:2505.19766v5 Announce Type: replace  Abstract: Large language models (LLMs) remain vulnerable to misalignment and jailbreaks, making external safeguards like moderation filters essential, yet existing filters often focus narrowly on safety, falling short of the broader alignment needs seen in real-world deployments. We introduce Policy-Aligned Moderation (PAM), a framework that compiles natural language policies into structured supervision, in the form of labeled prompt-response pairs with compliance scores, enabling the training of custom moderation filters without manual annotation. By transforming policies into training signals rather than relying on inference-time reasoning, PAM supports scalable, application-specific alignment across diverse policy settings. PAM-trained filters match or exceed strong safety filters and policy reasoning models on public safety benchmarks, and outperform them on PAMBench, four newly introduced human-annotated policy enforcement benchmarks targ
    
[^199]: SignXray：面部-手部-身体多先验空间中的即插即用手语编码

    SignXray: Plug-and-Play Sign Encoding in a Face-Hand-Body Multi-Prior Space

    [https://arxiv.org/abs/2504.16315](https://arxiv.org/abs/2504.16315)

    SignXray提出了一种即插即用的手语视频编码器，通过将SMPLer-X、DWPose、MediaPipe、PrimeDepth和Sapiens五种异构人体先验知识蒸馏到统一的RGB ViT表征中，使下游模型能通过单一可复用的特征接口获取面部、手部和身体的互补信息。

    

    手语通过协调的面部表情、手部动作、身体运动及其时间上的交互来传递信息。现有人体表征模型通过异构的输出形式呈现这一信号的互补方面，但难以通过统一的视频接口进行复用。我们提出了SignXray，一个在统一的面部-手部-身体多先验空间中学习的即插即用手语视频编码器。在训练过程中，SignXray将来自SMPLer-X、DWPose、MediaPipe、PrimeDepth和Sapiens分割的监督信息整合为一种紧凑的、手语感知的表征，并将这些异构先验知识蒸馏到RGB ViT模型中。在推理阶段，该编码器可将RGB视频直接映射到统一表征中，使下游模型能够通过单一可复用的特征接口获取全部五种先验格式的互补信息。实验结果表明，SignXray实现了……

    arXiv:2504.16315v5 Announce Type: replace-cross  Abstract: Sign languages convey information through coordinated facial expressions, hand articulation, body motion, and their temporal interactions. Existing human-representation models expose complementary aspects of this signal through heterogeneous outputs that are difficult to reuse through a common video interface. We present SignXray, a plug-and-play sign video encoder learned in a unified Face-Hand-Body multi-prior space. During training, SignXray consolidates supervision from SMPLer-X, DWPose, MediaPipe, PrimeDepth, and Sapiens Segmentation into a compact, sign-aware representation and distills this heterogeneous prior knowledge into an RGB ViT. At inference time, the resulting encoder maps RGB video directly into the unified representation, giving downstream models access to the complementary information of all five prior formats through a single reusable feature interface. Experimental results demonstrate that SignXray achieves
    
[^200]: 面向检索增强生成的高效动态聚类文档压缩

    Efficient Dynamic Clustering-Based Document Compression for Retrieval-Augmented-Generation

    [https://arxiv.org/abs/2504.03165](https://arxiv.org/abs/2504.03165)

    该论文提出了EDC2-RAG框架，通过高效动态聚类利用文档间的潜在关系来压缩检索文档、去除噪声与冗余内容，从而在知识问答和幻觉检测任务上实现一致的性能提升。

    

    近年来，检索增强生成（RAG）已成为在大语言模型（LLM）推理过程中进行知识注入的一种被广泛采用的方法。然而，由于现有RAG实现在利用细粒度文档间关系方面能力有限，它们在有效处理检索到的噪声和冗余内容方面面临挑战，这可能导致生成结果出现错误。为了解决这些局限性，我们提出了一种基于高效动态聚类的文档压缩框架（EDC2-RAG），该框架利用潜在的文档间关系，同时去除无关信息和冗余内容。我们基于GPT-3.5-Turbo和GPT-4o-mini，在广泛使用的知识问答和幻觉检测数据集上验证了我们的方法。实验结果表明，我们的方法在各种场景和实验设置下均取得了一致的性能提升。

    arXiv:2504.03165v4 Announce Type: replace  Abstract: Retrieval-Augmented Generation (RAG) has emerged as a widely adopted approach for knowledge injection during large language model (LLM) inference in recent years. However, due to their limited ability to exploit fine-grained inter-document relationships, current RAG implementations face challenges in effectively addressing the retrieved noise and redundancy content, which may cause error in the generation results. To address these limitations, we propose an Efficient Dynamic Clustering-based document Compression framework (EDC2-RAG) that utilizes latent inter-document relationships while simultaneously removing irrelevant information and redundant content. We validate our approach, built upon GPT-3.5-Turbo and GPT-4o-mini, on widely used knowledge-QA and Hallucination-Detection datasets. Experimental results show that our method achieves consistent performance improvements across various scenarios and experimental settings, demonstra
    
[^201]: 通用奖励建模的推理时扩展

    Inference-Time Scaling for Generalist Reward Modeling

    [https://arxiv.org/abs/2504.02495](https://arxiv.org/abs/2504.02495)

    该论文提出通过逐点生成式奖励建模（GRM）和自原则批判调优（SPCT）学习方法，实现通用奖励模型的推理时可扩展性，从而利用更多推理计算为LLM提供更准确、通用的奖励信号。

    

    强化学习（RL）已被广泛应用于大规模语言模型（LLM）的后训练中。最近，通过RL激发LLM的推理能力表明，*合适的学习方法可以实现有效的推理时扩展*。RL的一个关键挑战在于，在可验证问题或人工规则之外的各种领域中，为LLM获取准确的奖励信号。在这项工作中，我们研究如何利用更多的推理计算来改进面向通用查询的奖励建模（RM），即**通用奖励模型的推理时扩展**，并进一步研究如何通过合适的学习方法提升性能-计算扩展的有效性。在RM方法方面，我们采用逐点生成式奖励建模（GRM），以实现对不同输入类型的灵活性以及推理时扩展的潜力。在学习方法方面，我们提出了自原则批判调优（SPCT）……

    arXiv:2504.02495v4 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has been widely adopted in post-training for large language models (LLMs) at scale. Recently, the incentivization of reasoning capabilities in LLMs from RL indicates that $\textit{proper learning methods could enable effective inference-time scalability}$. A key challenge of RL is to obtain accurate reward signals for LLMs in various domains beyond verifiable questions or artificial rules. In this work, we investigate how to improve reward modeling (RM) with more inference compute for general queries, i.e. the $\textbf{inference-time scalability of generalist RM}$, and further, how to improve the effectiveness of performance-compute scaling with proper learning methods. For the RM approach, we adopt pointwise generative reward modeling (GRM) to enable flexibility for different input types and potential for inference-time scaling. For the learning method, we propose Self-Principled Critique Tuning (SP
    
[^202]: StableToolBench-MirrorAPI：将工具环境建模为7000多个真实世界API的镜像

    StableToolBench-MirrorAPI: Modeling Tool Environments as Mirrors of 7,000+ Real-World APIs

    [https://arxiv.org/abs/2503.20527](https://arxiv.org/abs/2503.20527)

    提出MirrorAPI框架，通过监督微调和思维链推理训练专门的LLM来模拟7000多个真实API的响应，为工具学习基准测试提供准确且稳定的工具环境模拟。

    

    大型语言模型（LLM）的快速发展激发了对工具学习的浓厚兴趣，即通过外部工具增强LLM以解决复杂任务。然而，现有的工具环境在平衡稳定性、可扩展性和真实性方面面临挑战，尤其是对于基准测试而言。为解决这一问题，我们提出了MirrorAPI，这是一个新颖的框架，它训练专门的LLM来准确模拟真实的API响应，有效地充当工具环境的“镜像”。我们利用来自7000多个API的请求-响应对构建的全面数据集，采用监督微调和思维链推理来提高模拟保真度。MirrorAPI相比最先进的方法实现了更优的准确性和稳定性，这通过其在新构建的MirrorAPI-Bench上的表现以及其与StableToolBench的集成得到了证明。

    arXiv:2503.20527v2 Announce Type: replace-cross  Abstract: The rapid advancement of large language models (LLMs) has spurred significant interest in tool learning, where LLMs are augmented with external tools to tackle complex tasks. However, existing tool environments face challenges in balancing stability, scalability, and realness, particularly for benchmarking purposes. To address this problem, we propose MirrorAPI, a novel framework that trains specialized LLMs to accurately simulate real API responses, effectively acting as "mirrors" to tool environments. Using a comprehensive dataset of request-response pairs from 7,000+ APIs, we employ supervised fine-tuning and chain-of-thought reasoning to enhance simulation fidelity. MirrorAPI achieves superior accuracy and stability compared to state-of-the-art methods, as demonstrated by its performance on the newly constructed MirrorAPI-Bench and its integration into StableToolBench.
    
[^203]: 为什么位置编码对深度自回归Transformer是非必需的？重访一幅“岩画”

    Why Are Positional Encodings Nonessential for Deep Autoregressive Transformers? Revisiting a Petroglyph

    [https://arxiv.org/abs/2501.00659](https://arxiv.org/abs/2501.00659)

    本文回顾并澄清了一个长期被遗忘但近期被重新发现的结论：只要有多于一层，自回归Transformer无需显式位置编码即可分辨词元顺序，因为置换不变的集合处理器级联在自回归设置中能共同表现出序列敏感行为。

    

    自回归Transformer语言模型需要显式位置编码（PE）吗？答案是“不需要”，前提是它们拥有多于一层——它们无需显式位置编码即可区分词元顺序被置换的序列。这源于这样一个事实：级联的（置换不变的）集合处理器在自回归设置中可以共同表现出对序列敏感的行为。这一特性早在早期（与GPT-2同期）将Transformer应用于语言建模的工作中就已被知晓。然而，这一结果似乎并未得到广泛传播，从而导致了近期的重新发现。这可能部分归因于GPT-2/3问世后语言建模研究社区的急剧扩张，但也可能是由于先前的工作缺乏清晰的解释，尽管这一结论在过去被从业者普遍理解。在此，我们回顾了关于为什么显式位置编码……这一长期被遗忘的解释。

    arXiv:2501.00659v3 Announce Type: replace-cross  Abstract: Do autoregressive Transformer language models require explicit positional encodings (PEs)? The answer is 'no' provided they have more than one layer -- they can distinguish sequences with permuted tokens without the need for explicit PEs. This follows from the fact that a cascade of (permutation invariant) set processors can collectively exhibit sequence-sensitive behavior in the autoregressive setting. This property has been known since early efforts (contemporary with GPT-2) adopting the Transformer for language modeling. However, this result does not appear to have been well disseminated, leading to recent rediscoveries. This may be partially due to a sudden growth of the language modeling community after the advent of GPT-2/3, but perhaps also due to the lack of a clear explanation in prior work, despite being commonly understood by practitioners in the past. Here we review the long-forgotten explanation why explicit PEs ar
    
[^204]: LOGO——通过高效偏好优化实现长上下文对齐

    LOGO -- Long cOntext aliGnment via efficient preference Optimization

    [https://arxiv.org/abs/2410.18533](https://arxiv.org/abs/2410.18533)

    该论文提出LOGO训练策略，首次将偏好优化引入长上下文对齐，以高效地提升长上下文模型的生成能力。

    

    长上下文模型（LCMs）在便捷且有效地处理长输入序列（甚至超过1亿个token）方面展现出巨大潜力。尽管已取得显著进展，近期研究指出LCMs能够准确定位上下文中token级别的显著信息。然而，这些LCMs的生成性能远不能令人满意，可能产生错位的响应，例如幻觉。为了增强LCMs的生成能力，现有工作研究了预训练和指令微调中数据规模与质量的影响。虽然取得了有意义的改进，但先前的方法在有效性或效率方面仍存在不足。本文提出了LOGO（Long cOntext aliGnment via efficient preference Optimization，通过高效偏好优化实现长上下文对齐），这是一种首次将偏好优化引入长上下文对齐的训练策略。为了克服由...导致的GPU显存瓶颈问题（原文在此处截断）

    arXiv:2410.18533v2 Announce Type: replace-cross  Abstract: Long-context models~(LCMs) have shown great potential in processing long input sequences~(even more than 100M tokens) conveniently and effectively. With significant progress, recent research has pointed out that LCMs can accurately locate token-level salient information within the context. Yet, the generation performance of these LCMs is far from satisfactory and might result in misaligned responses, such as hallucinations. To enhance the generation capability of LCMs, existing works have investigated the effects of data size and quality for both pre-training and instruction tuning. Though achieving meaningful improvement, previous methods fall short in either effectiveness or efficiency. In this paper, we introduce LOGO~(Long cOntext aliGnment via efficient preference Optimization), a training strategy that first introduces preference optimization for long-context alignment. To overcome the GPU memory-bound issue caused by the
    
[^205]: HLM-Cite：基于文本的科学引用预测的混合语言模型工作流

    HLM-Cite: Hybrid Language Model Workflow for Text-based Scientific Citation Prediction

    [https://arxiv.org/abs/2410.09112](https://arxiv.org/abs/2410.09112)

    该论文提出HLM-Cite混合语言模型工作流，通过克服上下文长度限制和隐式逻辑关系两大挑战，利用大语言模型的文本推理能力，实现基于论文间深层逻辑关系而非表面文本相似性的科学引用预测。

    

    引用网络在现代科学中至关重要，预测一篇新论文（查询论文）将引用哪些先前的论文（候选论文）是一个关键问题。然而，论文引用所扮演的角色差异显著，既可以作为基础知识来源，也可以只是表面性的语境提及。区分这些角色需要超越引用网络中简单连边的更深入理解，即把握论文之间的逻辑关系。具备文本推理能力的大语言模型（LLM）的出现为辨别这些关系提供了新的可能性，但存在两大挑战：其一，在实践中，一篇新论文可能需要从海量现有文献中选择引用，这些文献的文本总量超出了LLM的上下文长度；其二，论文之间的逻辑关系是隐式的，直接提示LLM预测引用可能只会产生表面层次的文本相似性匹配，而非更深层次的逻辑推理。在本文中，我们……（原文摘要在此处被截断）

    arXiv:2410.09112v2 Announce Type: replace-cross  Abstract: Citation networks are critical in modern science, and predicting which previous papers (candidates) will a new paper (query) cite is a critical problem. However, the roles of a paper's citations vary significantly, ranging from foundational knowledge basis to superficial contexts. Distinguishing these roles requires a deeper understanding of the logical relationships among papers, beyond simple edges in citation networks. The emergence of LLMs with textual reasoning capabilities offers new possibilities for discerning these relationships, but there are two major challenges. First, in practice, a new paper may select its citations from gigantic existing papers, where the texts exceed the context length of LLMs. Second, logical relationships between papers are implicit, and directly prompting an LLM to predict citations may result in surface-level textual similarities rather than the deeper logical reasoning. In this paper, we in
    
[^206]: OneEdit：一个神经-符号协同的知识编辑系统

    OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System

    [https://arxiv.org/abs/2409.07497](https://arxiv.org/abs/2409.07497)

    OneEdit是一个结合知识图谱与大语言模型的神经-符号协同知识编辑系统，通过自然语言实现便捷的知识管理，并利用回滚机制处理知识冲突和抵御有毒知识攻击。

    

    知识表示自人工智能诞生以来一直是其核心目标。符号知识图谱（KG）和神经大语言模型（LLM）都可以表示知识。知识图谱提供了高度准确且显式的知识表示，但面临可扩展性问题；而大语言模型提供了广泛的知识覆盖，但会产生巨大的训练成本，并且难以进行精确可靠的知识操作。为此，我们提出了OneEdit，一个使用自然语言进行协同知识编辑的神经-符号原型系统，它借助知识图谱与大语言模型实现易于使用的知识管理。OneEdit由三个模块组成：1）解释器，用于与用户进行自然语言交互；2）控制器，管理来自不同用户的编辑请求，利用带有回滚机制的知识图谱来处理知识冲突并防止有毒知识攻击；3）编辑器，利用来自控制器的知识来（执行编辑操作）……

    arXiv:2409.07497v2 Announce Type: replace  Abstract: Knowledge representation has been a central aim of AI since its inception. Symbolic Knowledge Graphs (KGs) and neural Large Language Models (LLMs) can both represent knowledge. KGs provide highly accurate and explicit knowledge representation, but face scalability issue; while LLMs offer expansive coverage of knowledge, but incur significant training costs and struggle with precise and reliable knowledge manipulation. To this end, we introduce OneEdit, a neural-symbolic prototype system for collaborative knowledge editing using natural language, which facilitates easy-to-use knowledge management with KG and LLM. OneEdit consists of three modules: 1) The Interpreter serves for user interaction with natural language; 2) The Controller manages editing requests from various users, leveraging the KG with rollbacks to handle knowledge conflicts and prevent toxic knowledge attacks; 3) The Editor utilizes the knowledge from the Controller to
    
[^207]: 重新审视德语对话数据中的句法复杂度趋同现象

    Revisiting the Phenomenon of Syntactic Complexity Convergence on German Dialogue Data

    [https://arxiv.org/abs/2408.12177](https://arxiv.org/abs/2408.12177)

    本研究通过基于依存句法分析的改进指标，在德语对话数据中统计验证了句法复杂度趋同现象的存在，表明该现象具有跨语言的一定普遍性。

    

    我们重新审视了会话交互中句法复杂度趋同这一现象，该现象最初在英语对话中被发现，对相互理解等对话性概念具有重要的理论意义。我们使用一种基于依存句法分析的改进指标来量化句法复杂度。结果表明，在所分析的三个德语数据集中，其中一个数据集可以通过统计方法确认句法复杂度趋同现象。鉴于显示这种趋同的数据集远大于另外两个所选数据集，实证结果表明句法复杂度趋同在会话交互中具有一定程度的语言普遍性。我们还在其中一个数据集中发现了另一种类型的句法复杂度趋同现象，但仍需进一步研究加以验证。

    arXiv:2408.12177v2 Announce Type: replace  Abstract: We revisit the phenomenon of syntactic complexity convergence in conversational interaction, originally found for English dialogue, which has theoretical implication for dialogical concepts such as mutual understanding. We use a modified metric to quantify syntactic complexity based on dependency parsing. The results show that syntactic complexity convergence can be statistically confirmed in one of three selected German datasets that were analysed. Given that the dataset which shows such convergence is much larger than the other two selected datasets, the empirical results indicate a certain degree of linguistic generality of syntactic complexity convergence in conversational interaction. We also found a different type of syntactic complexity convergence in one of the datasets while further investigation is still necessary.
    
[^208]: NeedleBench：评估大语言模型在不同信息密度下的检索与推理能力

    NeedleBench: Evaluating LLM Retrieval and Reasoning Across Varying Information Densities

    [https://arxiv.org/abs/2407.11963](https://arxiv.org/abs/2407.11963)

    提出NeedleBench合成评估框架，通过在双语长上下文任务的不同深度系统嵌入关键数据点，在信息稀疏和信息密集两种场景下严格评估大语言模型的检索与推理能力。

    

    大语言模型处理长上下文信息的能力在各类现实应用中至关重要。现有的评估方法要么依赖真实世界的长文本，难以排除模型固有知识的影响；要么通过引入无关的填充内容来人为达到目标长度，降低了评估的有效性。为解决这些局限性，我们提出了NeedleBench，这是一个用于评估双语长上下文任务中检索与推理性能的合成框架，支持自适应的上下文长度。NeedleBench系统地在不同深度嵌入关键数据点，以严格测试模型能力。任务分为两种场景：信息稀疏型，即在大量无关文本中仅包含少量关键信息，以模拟简单的检索任务；以及信息密集型（即“祖先追踪挑战”），其中相关信息是连续

    arXiv:2407.11963v4 Announce Type: replace  Abstract: The capability of large language models to handle long-context information is crucial across various real-world applications. Existing evaluation methods often rely either on real-world long texts, making it difficult to exclude the influence of models' inherent knowledge, or introduce irrelevant filler content to artificially achieve target lengths, reducing assessment effectiveness. To address these limitations, we introduce NeedleBench, a synthetic framework for assessing retrieval and reasoning performance in bilingual long-context tasks with adaptive context lengths. NeedleBench systematically embeds key data points at varying depths to rigorously test model capabilities. Tasks are categorized into two scenarios: information-sparse, featuring minimal relevant details within extensive irrelevant text to simulate simple retrieval tasks; and information-dense (the Ancestral Trace Challenge), where relevant information is continuous
    
[^209]: LOLAMEME：逻辑、语言、记忆、机制框架

    LOLAMEME: Logic, Language, Memory, Mechanistic Framework

    [https://arxiv.org/abs/2406.02592](https://arxiv.org/abs/2406.02592)

    提出了LOLAMEME机制框架以评估语言模型在逻辑、记忆和语言潜在结构等方面的能力，并基于该框架设计了混合架构THEX，其在特定任务上的表现优于GPT-2和Hyena。

    

    大型语言模型的性能已以前所未有的深度实现了超越人类的广度。与此同时，语言模型大多是黑盒模型，其性能背后的底层机制主要通过合成任务或机制性方案进行评估。我们扩展了现有的机制性方案，以纳入逻辑、记忆以及语言的细微特征（如潜在结构）。所提出的框架被称为LOLAMEME，我们提供了LOLAMEME的两种实例化：LoLa语言和MeMe语言。随后，我们考虑了两种生成式语言模型架构：基于Transformer的GPT-2和基于卷积的Hyena。我们提出了混合架构THEX，并使用LOLAMEME框架对这三种架构进行比较。THEX在特定任务上优于GPT-2和Hyena。

    arXiv:2406.02592v2 Announce Type: replace-cross  Abstract: The performance of Large Language Models has achieved superhuman breadth with unprecedented depth. At the same time, the language models are mostly black box models and the underlying mechanisms for performance have been evaluated using synthetic or mechanistic schemes. We extend current mechanistic schemes to incorporate Logic, memory, and nuances of Language such as latent structure. The proposed framework is called LOLAMEME and we provide two instantiations of LOLAMEME: LoLa and MeMe languages. We then consider two generative language model architectures: transformer-based GPT-2 and convolution-based Hyena. We propose the hybrid architecture T HEX and use LOLAMEME framework is used to compare three architectures. T HEX outperforms GPT-2 and Hyena on select tasks.
    
[^210]: JADS：一种自监督联合方面发现与摘要生成框架

    JADS: A Framework for Self-supervised Joint Aspect Discovery and Summarization

    [https://arxiv.org/abs/2405.18642](https://arxiv.org/abs/2405.18642)

    该论文提出自监督框架JADS，将方面发现与摘要生成整合为单一一步完成，并通过混合多文档句子及其摘要构建标注数据进行训练，性能优于传统两步基线方法。

    

    为了给文本文档生成包含多个方面或主题的摘要，大多数方法使用聚类或主题建模将相关句子分组，然后为每组生成摘要。这些方法难以对摘要生成和聚类算法进行联合优化。另一方面，基于方面的摘要生成需要预先知道方面信息。我们的解决方案将主题发现和摘要生成整合到单个步骤中。给定文本数据，我们的联合方面发现与摘要算法（JADS）能够在一步中从输入中发现方面并生成主题摘要。我们提出了一个自监督框架，通过首先混合来自多个文档（例如 CNN/DailyMail 文章）的句子作为输入，然后使用混合来源的文章摘要作为标签来构建带标注的数据集。JADS 模型的表现优于两步基线方法。通过预训练，该模型取得了更好的性能。

    arXiv:2405.18642v2 Announce Type: replace  Abstract: To generate summaries that include multiple aspects or topics for text documents, most approaches use clustering or topic modeling to group relevant sentences and then generate a summary for each group. These approaches struggle to optimize the summarization and clustering algorithms jointly. On the other hand, aspect-based summarization requires known aspects. Our solution integrates topic discovery and summarization into a single step. Given text data, our Joint Aspect Discovery and Summarization algorithm (JADS) discovers aspects from the input and generates a summary of the topics, in one step. We propose a self-supervised framework that creates a labeled dataset by first mixing sentences from multiple documents (e.g., CNN/DailyMail articles) as the input and then uses the article summaries from the mixture as the labels. The JADS model outperforms the two-step baselines. With pretraining, the model achieves better performance an
    

